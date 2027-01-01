use std::collections::{BTreeMap, HashMap};
use std::path::Path;

use anyhow::{Result, bail};
use dubu_tokenizer::tokenizer::ChatMessage;
use serde::{Deserialize, Serialize};

use crate::bench::behavioral::{
    DegeneracyReport, ReasoningLengthComparison, ReasoningLengthMetrics, analyze_degeneracy,
    analyze_reasoning_length, compare_reasoning_items,
};
use crate::bench::corpora::{EvalCorpus, GreedyPromptSpec, prepare_corpus_text};
use crate::bench::logits::{
    LogitChunkMeta, LogitSnapshotHeader, LogitSnapshotReader, LogitSnapshotWriter,
    LogitStorageMode, RefStepRecord, compute_max_top1_lse,
};
use crate::bench::schema::{SloConfig, finite_or_zero};
use crate::bench::stats::{LatencySummary, PairedBootstrapCi, paired_bootstrap_ci, standard_error};
use crate::bench::target::{GenRequest, NativeEngineTarget, Target};

const NLL_CAP: f64 = 30.0;

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct QuantEvalConfig {
    pub chunks_per_domain: usize,
    pub chunk_size: usize,
    pub stride: usize,
    pub greedy_max_tokens: usize,
    pub storage_mode: LogitStorageMode,
}

impl Default for QuantEvalConfig {
    fn default() -> Self {
        Self {
            chunks_per_domain: 4,
            chunk_size: 512,
            stride: 256,
            greedy_max_tokens: 32,
            storage_mode: LogitStorageMode::TopKTail { k: 64 },
        }
    }
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ReferenceLogitComparison {
    pub kld_mean: f64,
    pub kld_se: f64,
    pub kld_p50: f64,
    pub kld_p95: f64,
    pub kld_p99: f64,
    pub kld_max: f64,
    pub reverse_kld_mean: f64,
    pub jsd_mean: f64,
    pub jsd_p95: f64,
    pub tvd_mean: f64,
    pub top1_flip_rate: f64,
    pub top1_agreement: f64,
    pub top5_rank_overlap: f64,
    pub top10_rank_overlap: f64,
    pub target_prob_abs_drift: f64,
    pub target_prob_signed_delta: f64,
    pub chunk_klds: Vec<f64>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct DomainQuantMetrics {
    pub domain: String,
    pub corpus_sha256: String,
    pub chunks_scored: usize,
    pub tokens_scored: usize,
    pub ppl: f64,
    pub ppl_se: f64,
    pub mean_nll: f64,
    pub nll_se: f64,
    pub mean_entropy_nats: f64,
    pub chunk_nlls: Vec<f64>,
    pub ref_cmp: Option<ReferenceLogitComparison>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct GreedyTrajectory {
    pub prompt_id: String,
    pub domain: String,
    pub prompt: String,
    pub token_ids: Option<Vec<u32>>,
    pub text: String,
    pub degeneracy: DegeneracyReport,
    #[serde(default)]
    pub reasoning: Option<ReasoningLengthMetrics>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct GreedyAgreementSummary {
    pub n_prompts: usize,
    pub exact_match_rate: f64,
    pub mean_prefix_match_tokens: f64,
    pub token_level_agreement: f64,
    pub first_divergence_p10: f64,
    pub first_divergence_p50: f64,
    pub used_token_ids: bool,
    #[serde(default)]
    pub reasoning_comparison: Option<ReasoningLengthComparison>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct QuantFidelityResult {
    pub ref_logits_path: Option<String>,
    pub ref_model_id: Option<String>,
    pub total_tokens_scored: usize,
    pub overall_ppl: f64,
    pub overall_ppl_se: f64,
    pub overall_mean_nll: f64,
    pub overall_nll_se: f64,
    pub overall_entropy_nats: f64,
    pub all_chunk_nlls: Vec<f64>,
    pub overall_ref_cmp: Option<ReferenceLogitComparison>,
    pub domains: BTreeMap<String, DomainQuantMetrics>,
    pub greedy_trajectories: Vec<GreedyTrajectory>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct StepDivergenceMetrics {
    pub cand_nll: f64,
    pub cand_entropy: f64,
    pub forward_kld: f64,
    pub reverse_kld: f64,
    pub jsd: f64,
    pub tvd: f64,
    pub top1_flipped: bool,
    pub top5_overlap: f64,
    pub top10_overlap: f64,
    pub target_prob_abs_drift: f64,
    pub target_prob_signed_delta: f64,
}

/// Tokenize corpora into deterministic chunks respecting `stride` and `max_ctx`.
pub fn build_eval_chunks(
    nat: &NativeEngineTarget,
    corpora: &[EvalCorpus],
    cfg: &QuantEvalConfig,
) -> Vec<(EvalCorpus, usize, Vec<u32>, usize)> {
    if cfg.chunks_per_domain == 0 {
        return Vec::new();
    }
    let max_ctx = nat.engine.max_context_len().max(16);
    let chunk_size = cfg.chunk_size.min(max_ctx).max(8);
    let stride = cfg.stride.clamp(1, chunk_size - 1);
    let max_needed = stride
        .checked_mul(cfg.chunks_per_domain.saturating_sub(1))
        .and_then(|v| chunk_size.checked_add(v))
        .unwrap_or(usize::MAX);
    let target_len = chunk_size.min(max_needed);
    let mut chunks = Vec::new();

    for corpus in corpora {
        let prepared = prepare_corpus_text(corpus, |msgs| nat.format_chat(msgs));
        let mut ids = nat.encode(&prepared);
        if ids.len() < 4 {
            continue;
        }
        let bos_len = usize::from(
            nat.engine.tokenizer.add_bos_token
                && ids
                    .first()
                    .is_some_and(|&t| Some(t) == nat.engine.tokenizer.bos_token_id),
        );
        extend_body_to_len(&mut ids, bos_len, target_len);
        let mut start = 0usize;
        let mut c_idx = 0usize;
        while c_idx < cfg.chunks_per_domain && start.checked_add(4).is_some_and(|v| v <= ids.len())
        {
            let end = start
                .checked_add(chunk_size)
                .map_or(ids.len(), |v| v.min(ids.len()));
            let slice = ids[start..end].to_vec();
            let eval_start = if c_idx == 0 {
                0
            } else {
                chunk_size
                    .saturating_sub(stride)
                    .min(slice.len().saturating_sub(2))
            };
            chunks.push((corpus.clone(), c_idx, slice, eval_start));
            c_idx += 1;
            if end == ids.len() {
                break;
            }
            let Some(next) = start.checked_add(stride) else {
                break;
            };
            start = next;
        }
    }
    chunks
}

fn extend_body_to_len(ids: &mut Vec<u32>, body_start: usize, target_len: usize) {
    if body_start >= ids.len() || ids.len() >= target_len {
        return;
    }
    let body = ids[body_start..].to_vec();
    while ids.len() < target_len {
        let take = (target_len - ids.len()).min(body.len());
        if take == 0 {
            break;
        }
        ids.extend_from_slice(&body[..take]);
    }
}

/// Generate a portable `.dubu-log` reference snapshot from a baseline native model.
pub fn snapshot_reference_logits(
    nat: &NativeEngineTarget,
    corpora: &[EvalCorpus],
    cfg: &QuantEvalConfig,
    out_path: &Path,
) -> Result<LogitSnapshotHeader> {
    let chunks = build_eval_chunks(nat, corpora, cfg);
    if chunks.is_empty() {
        bail!("no evaluation chunks produced from configured corpora");
    }
    let header = LogitSnapshotHeader {
        version: crate::bench::logits::LOGIT_FORMAT_VERSION,
        mode: cfg.storage_mode,
        vocab_size: nat.engine.model.config.vocab_size,
        model_id: nat.label.clone(),
        model_sha256: nat.model_sha256.clone(),
        tokenizer_sha256: Some(nat.tokenizer_sha256()),
        kv_dtype: Some(format!("{:?}", nat.engine.kv_dtype())),
        ctx_len: nat.engine.max_context_len(),
        chunks: Vec::new(),
    };
    let mut writer = LogitSnapshotWriter::create(out_path, header)?;
    for (corpus, chunk_idx, token_ids, eval_start) in &chunks {
        let n_scored = token_ids.len().saturating_sub(1 + *eval_start);
        writer.begin_chunk(LogitChunkMeta {
            domain: corpus.domain.clone(),
            chunk_idx: *chunk_idx,
            corpus_sha256: corpus.sha256.clone(),
            token_ids: token_ids.clone(),
            eval_start: *eval_start,
            n_scored,
        });
        let mut write_err: Option<anyhow::Error> = None;
        nat.engine
            .eval_chunk_logits(token_ids, *eval_start, |_pos, target, logits| {
                if write_err.is_none()
                    && let Err(e) = writer.write_step(target, logits)
                {
                    write_err = Some(e);
                }
            })?;
        if let Some(e) = write_err {
            return Err(e);
        }
    }
    writer.finish()
}

/// Evaluate Tier-2 quantization fidelity (PPL, KLD/JSD/TVD/Flip-Rate vs snapshot, and 32-tok greedy).
pub async fn run_quant_suite(
    target: &Target<'_>,
    corpora: &[EvalCorpus],
    greedy_prompts: &[GreedyPromptSpec],
    cfg: &QuantEvalConfig,
    ref_logits_path: Option<&Path>,
    slo: &SloConfig,
) -> Result<QuantFidelityResult> {
    let mut greedy_trajectories = Vec::with_capacity(greedy_prompts.len());
    for gp in greedy_prompts {
        let req = GenRequest {
            messages: Some(gp.messages.clone()),
            max_tokens: cfg.greedy_max_tokens.max(1),
            temperature: 0.0,
            seed: 42,
            ..GenRequest::default()
        };
        let resp = target.generate_async(&req, slo).await?;
        let token_ids = if resp.token_ids.is_some() {
            resp.token_ids
        } else if let Target::Http(http) = target {
            if matches!(http.kind, crate::bench::target::HttpEndpointKind::LlamaCpp) {
                let prompt_txt = format_plain_chat(&gp.messages);
                http.generate_llama_tokens_async(&prompt_txt, cfg.greedy_max_tokens.max(1), 42)
                    .await
                    .ok()
                    .and_then(|(_, ids)| ids)
            } else {
                None
            }
        } else {
            None
        };
        let degen = analyze_degeneracy(&resp.text, resp.hit_max_tokens);
        let lower = resp.text.to_ascii_lowercase();
        let reasoning = if gp.domain == "reasoning"
            || lower.contains("<think>")
            || lower.contains("</think>")
        {
            Some(analyze_reasoning_length(&resp.text, token_ids.as_deref()))
        } else {
            None
        };
        greedy_trajectories.push(GreedyTrajectory {
            prompt_id: gp.id.clone(),
            domain: gp.domain.clone(),
            prompt: gp.prompt.clone(),
            token_ids,
            text: resp.text,
            degeneracy: degen,
            reasoning,
        });
    }

    let Target::Native(nat) = target else {
        return Ok(QuantFidelityResult {
            ref_logits_path: ref_logits_path.map(|p| p.display().to_string()),
            ref_model_id: None,
            total_tokens_scored: 0,
            overall_ppl: 0.0,
            overall_ppl_se: 0.0,
            overall_mean_nll: 0.0,
            overall_nll_se: 0.0,
            overall_entropy_nats: 0.0,
            all_chunk_nlls: Vec::new(),
            overall_ref_cmp: None,
            domains: BTreeMap::new(),
            greedy_trajectories,
        });
    };

    if let Some(ref_path) = ref_logits_path {
        evaluate_native_against_snapshot(nat, ref_path, greedy_trajectories)
    } else {
        evaluate_native_standalone(nat, corpora, cfg, greedy_trajectories)
    }
}

fn evaluate_native_standalone(
    nat: &NativeEngineTarget,
    corpora: &[EvalCorpus],
    cfg: &QuantEvalConfig,
    greedy_trajectories: Vec<GreedyTrajectory>,
) -> Result<QuantFidelityResult> {
    let chunks = build_eval_chunks(nat, corpora, cfg);
    let mut domain_accum: BTreeMap<String, DomainAccum> = BTreeMap::new();

    for (corpus, _c_idx, token_ids, eval_start) in &chunks {
        let acc = domain_accum
            .entry(corpus.domain.clone())
            .or_insert_with(|| DomainAccum::new(&corpus.domain, &corpus.sha256));
        let mut chunk_nll_sum = 0.0f64;
        let mut chunk_toks = 0usize;
        nat.engine
            .eval_chunk_logits(token_ids, *eval_start, |_pos, target, logits| {
                let (nll, ent) = single_step_nll_entropy(target, logits);
                chunk_nll_sum += nll;
                chunk_toks += 1;
                acc.total_nll += nll;
                acc.total_entropy += ent;
                acc.tokens_scored += 1;
            })?;
        if chunk_toks > 0 {
            acc.chunk_nlls.push(chunk_nll_sum / chunk_toks as f64);
            acc.chunk_tokens.push(chunk_toks);
        }
    }

    Ok(finalize_quant_result(
        None,
        None,
        domain_accum,
        greedy_trajectories,
    ))
}

fn evaluate_native_against_snapshot(
    nat: &NativeEngineTarget,
    ref_path: &Path,
    greedy_trajectories: Vec<GreedyTrajectory>,
) -> Result<QuantFidelityResult> {
    let mut reader = LogitSnapshotReader::open(ref_path)?;
    let cand_vocab = nat.engine.model.config.vocab_size;
    if reader.header.vocab_size != cand_vocab {
        bail!(
            "vocab_size mismatch: reference snapshot has {}, candidate has {}",
            reader.header.vocab_size,
            cand_vocab
        );
    }
    if let Some(ref ref_tok) = reader.header.tokenizer_sha256 {
        let cand_tok = nat.tokenizer_sha256();
        if ref_tok != &cand_tok {
            bail!(
                "tokenizer mismatch between reference snapshot ({}) and candidate ({})",
                ref_tok,
                cand_tok
            );
        }
    }

    let chunks = reader.header.chunks.clone();
    let ref_model_id = reader.header.model_id.clone();
    let mut domain_accum: BTreeMap<String, DomainAccum> = BTreeMap::new();

    for chunk in &chunks {
        let acc = domain_accum
            .entry(chunk.domain.clone())
            .or_insert_with(|| DomainAccum::new(&chunk.domain, &chunk.corpus_sha256));

        let mut step_records = Vec::with_capacity(chunk.n_scored);
        for _ in 0..chunk.n_scored {
            step_records.push(reader.read_step()?);
        }
        let mut step_idx = 0usize;
        let mut chunk_nll_sum = 0.0f64;
        let mut chunk_kld_sum = 0.0f64;
        let mut chunk_toks = 0usize;

        nat.engine.eval_chunk_logits(
            &chunk.token_ids,
            chunk.eval_start,
            |_pos, target, logits| {
                if let Some(ref_rec) = step_records.get(step_idx) {
                    let m = compare_step_distributions(ref_rec, target, logits);
                    chunk_nll_sum += m.cand_nll;
                    chunk_kld_sum += m.forward_kld;
                    chunk_toks += 1;
                    acc.record_step(&m);
                }
                step_idx += 1;
            },
        )?;

        if chunk_toks > 0 {
            acc.chunk_nlls.push(chunk_nll_sum / chunk_toks as f64);
            acc.chunk_tokens.push(chunk_toks);
            acc.chunk_klds.push(chunk_kld_sum / chunk_toks as f64);
        }
    }

    Ok(finalize_quant_result(
        Some(ref_path.display().to_string()),
        Some(ref_model_id),
        domain_accum,
        greedy_trajectories,
    ))
}

struct DomainAccum {
    domain: String,
    corpus_sha256: String,
    tokens_scored: usize,
    total_nll: f64,
    total_entropy: f64,
    chunk_nlls: Vec<f64>,
    chunk_tokens: Vec<usize>,
    chunk_klds: Vec<f64>,
    klds: Vec<f64>,
    jsds: Vec<f64>,
    rev_kld_sum: f64,
    tvd_sum: f64,
    top1_flips: usize,
    top5_sum: f64,
    top10_sum: f64,
    target_abs_drift_sum: f64,
    target_signed_delta_sum: f64,
    has_ref: bool,
}

impl DomainAccum {
    fn new(domain: &str, corpus_sha256: &str) -> Self {
        Self {
            domain: domain.to_owned(),
            corpus_sha256: corpus_sha256.to_owned(),
            tokens_scored: 0,
            total_nll: 0.0,
            total_entropy: 0.0,
            chunk_nlls: Vec::new(),
            chunk_tokens: Vec::new(),
            chunk_klds: Vec::new(),
            klds: Vec::new(),
            jsds: Vec::new(),
            rev_kld_sum: 0.0,
            tvd_sum: 0.0,
            top1_flips: 0,
            top5_sum: 0.0,
            top10_sum: 0.0,
            target_abs_drift_sum: 0.0,
            target_signed_delta_sum: 0.0,
            has_ref: false,
        }
    }

    fn record_step(&mut self, m: &StepDivergenceMetrics) {
        self.has_ref = true;
        self.tokens_scored += 1;
        self.total_nll += m.cand_nll;
        self.total_entropy += m.cand_entropy;
        self.klds.push(m.forward_kld);
        self.jsds.push(m.jsd);
        self.rev_kld_sum += m.reverse_kld;
        self.tvd_sum += m.tvd;
        if m.top1_flipped {
            self.top1_flips += 1;
        }
        self.top5_sum += m.top5_overlap;
        self.top10_sum += m.top10_overlap;
        self.target_abs_drift_sum += m.target_prob_abs_drift;
        self.target_signed_delta_sum += m.target_prob_signed_delta;
    }
}

fn token_weighted_nll_se(chunk_means: &[f64], chunk_tokens: &[usize]) -> f64 {
    debug_assert_eq!(chunk_means.len(), chunk_tokens.len());
    let mut weighted_sum = 0.0f64;
    let mut total_tokens = 0usize;
    let mut count = 0usize;
    for (&mean, &n) in chunk_means.iter().zip(chunk_tokens.iter()) {
        if mean.is_finite() && n > 0 {
            weighted_sum += mean * n as f64;
            total_tokens += n;
            count += 1;
        }
    }
    if count <= 1 || total_tokens == 0 {
        return 0.0;
    }
    let mean = weighted_sum / total_tokens as f64;
    let mut acc = 0.0f64;
    for (&m, &n) in chunk_means.iter().zip(chunk_tokens.iter()) {
        if m.is_finite() && n > 0 {
            let w = n as f64 / total_tokens as f64;
            let d = m - mean;
            acc += w * w * d * d;
        }
    }
    let var = (count as f64 / (count as f64 - 1.0)) * acc;
    finite_or_zero(var.max(0.0).sqrt())
}

fn finalize_quant_result(
    ref_logits_path: Option<String>,
    ref_model_id: Option<String>,
    domain_accum: BTreeMap<String, DomainAccum>,
    greedy_trajectories: Vec<GreedyTrajectory>,
) -> QuantFidelityResult {
    let mut domains = BTreeMap::new();
    let mut total_tokens_scored = 0usize;
    let mut total_nll = 0.0f64;
    let mut total_entropy = 0.0f64;
    let mut all_chunk_nlls = Vec::new();
    let mut all_chunk_token_counts = Vec::new();
    let mut all_chunk_klds = Vec::new();
    let mut all_klds = Vec::new();
    let mut all_jsds = Vec::new();
    let mut total_rev_kld = 0.0f64;
    let mut total_tvd = 0.0f64;
    let mut total_flips = 0usize;
    let mut total_top5 = 0.0f64;
    let mut total_top10 = 0.0f64;
    let mut total_abs_drift = 0.0f64;
    let mut total_signed_delta = 0.0f64;
    let mut any_ref = false;

    for (name, acc) in domain_accum {
        let n = acc.tokens_scored.max(1);
        let mean_nll = acc.total_nll / n as f64;
        let ppl = mean_nll.min(NLL_CAP).exp();
        let nll_se = token_weighted_nll_se(&acc.chunk_nlls, &acc.chunk_tokens);
        let ppl_se = ppl * nll_se;
        let mean_entropy_nats = acc.total_entropy / n as f64;

        let ref_cmp = if acc.has_ref && acc.tokens_scored > 0 {
            any_ref = true;
            all_klds.extend_from_slice(&acc.klds);
            all_jsds.extend_from_slice(&acc.jsds);
            all_chunk_klds.extend_from_slice(&acc.chunk_klds);
            total_rev_kld += acc.rev_kld_sum;
            total_tvd += acc.tvd_sum;
            total_flips += acc.top1_flips;
            total_top5 += acc.top5_sum;
            total_top10 += acc.top10_sum;
            total_abs_drift += acc.target_abs_drift_sum;
            total_signed_delta += acc.target_signed_delta_sum;
            Some(build_ref_cmp(
                &acc.klds,
                &acc.jsds,
                &acc.chunk_klds,
                acc.rev_kld_sum,
                acc.tvd_sum,
                acc.top1_flips,
                acc.top5_sum,
                acc.top10_sum,
                acc.target_abs_drift_sum,
                acc.target_signed_delta_sum,
                acc.tokens_scored,
            ))
        } else {
            None
        };

        total_tokens_scored += acc.tokens_scored;
        total_nll += acc.total_nll;
        total_entropy += acc.total_entropy;
        all_chunk_nlls.extend_from_slice(&acc.chunk_nlls);
        all_chunk_token_counts.extend_from_slice(&acc.chunk_tokens);

        domains.insert(
            name,
            DomainQuantMetrics {
                domain: acc.domain,
                corpus_sha256: acc.corpus_sha256,
                chunks_scored: acc.chunk_nlls.len(),
                tokens_scored: acc.tokens_scored,
                ppl: finite_or_zero(ppl),
                ppl_se: finite_or_zero(ppl_se),
                mean_nll: finite_or_zero(mean_nll),
                nll_se: finite_or_zero(nll_se),
                mean_entropy_nats: finite_or_zero(mean_entropy_nats),
                chunk_nlls: acc.chunk_nlls,
                ref_cmp,
            },
        );
    }

    let overall_mean_nll = if total_tokens_scored > 0 {
        total_nll / total_tokens_scored as f64
    } else {
        0.0
    };
    let overall_ppl = if total_tokens_scored > 0 {
        overall_mean_nll.min(NLL_CAP).exp()
    } else {
        0.0
    };
    let overall_nll_se = token_weighted_nll_se(&all_chunk_nlls, &all_chunk_token_counts);
    let overall_ppl_se = overall_ppl * overall_nll_se;
    let overall_entropy_nats = if total_tokens_scored > 0 {
        total_entropy / total_tokens_scored as f64
    } else {
        0.0
    };
    let overall_ref_cmp = if any_ref && total_tokens_scored > 0 {
        Some(build_ref_cmp(
            &all_klds,
            &all_jsds,
            &all_chunk_klds,
            total_rev_kld,
            total_tvd,
            total_flips,
            total_top5,
            total_top10,
            total_abs_drift,
            total_signed_delta,
            total_tokens_scored,
        ))
    } else {
        None
    };

    QuantFidelityResult {
        ref_logits_path,
        ref_model_id,
        total_tokens_scored,
        overall_ppl: finite_or_zero(overall_ppl),
        overall_ppl_se: finite_or_zero(overall_ppl_se),
        overall_mean_nll: finite_or_zero(overall_mean_nll),
        overall_nll_se: finite_or_zero(overall_nll_se),
        overall_entropy_nats: finite_or_zero(overall_entropy_nats),
        all_chunk_nlls,
        overall_ref_cmp,
        domains,
        greedy_trajectories,
    }
}

#[allow(clippy::too_many_arguments)]
fn build_ref_cmp(
    klds: &[f64],
    jsds: &[f64],
    chunk_klds: &[f64],
    rev_kld_sum: f64,
    tvd_sum: f64,
    top1_flips: usize,
    top5_sum: f64,
    top10_sum: f64,
    target_abs_drift_sum: f64,
    target_signed_delta_sum: f64,
    n_toks: usize,
) -> ReferenceLogitComparison {
    let ks = LatencySummary::from_samples(klds);
    let js = LatencySummary::from_samples(jsds);
    let n = n_toks.max(1) as f64;
    let flip_rate = (top1_flips as f64) / n;
    ReferenceLogitComparison {
        kld_mean: ks.mean,
        kld_se: standard_error(chunk_klds),
        kld_p50: ks.p50,
        kld_p95: ks.p95,
        kld_p99: ks.p99,
        kld_max: ks.max,
        reverse_kld_mean: finite_or_zero(rev_kld_sum / n),
        jsd_mean: js.mean,
        jsd_p95: js.p95,
        tvd_mean: finite_or_zero(tvd_sum / n),
        top1_flip_rate: finite_or_zero(flip_rate),
        top1_agreement: finite_or_zero(1.0 - flip_rate),
        top5_rank_overlap: finite_or_zero(top5_sum / n),
        top10_rank_overlap: finite_or_zero(top10_sum / n),
        target_prob_abs_drift: finite_or_zero(target_abs_drift_sum / n),
        target_prob_signed_delta: finite_or_zero(target_signed_delta_sum / n),
        chunk_klds: chunk_klds.to_vec(),
    }
}

fn single_step_nll_entropy(target: u32, logits: &[f32]) -> (f64, f64) {
    let (max_v, _top1, lse) = compute_max_top1_lse(logits);
    let log_norm = (max_v as f64) + (lse as f64);
    let tgt = target as usize;
    let tgt_logit = logits.get(tgt).copied().unwrap_or(f32::NEG_INFINITY) as f64;
    let nll = if tgt_logit.is_finite() {
        (log_norm - tgt_logit).clamp(0.0, NLL_CAP)
    } else {
        NLL_CAP
    };
    let mut ent = 0.0f64;
    for &v in logits {
        if v.is_finite() {
            let lp = (v as f64) - log_norm;
            let p = lp.exp();
            if p > 1e-18 {
                ent -= p * lp;
            }
        }
    }
    (nll, ent.max(0.0))
}

/// Compare candidate raw logits against a reference snapshot record (`FullF16` or `TopKTail`).
pub fn compare_step_distributions(
    ref_rec: &RefStepRecord,
    target: u32,
    cand_logits: &[f32],
) -> StepDivergenceMetrics {
    let (cand_max, cand_top1, cand_lse) = compute_max_top1_lse(cand_logits);
    let cand_log_norm = (cand_max as f64) + (cand_lse as f64);
    let tgt_idx = target as usize;
    let cand_tgt_lp =
        ((cand_logits.get(tgt_idx).copied().unwrap_or(-1e9) as f64) - cand_log_norm).max(-NLL_CAP);
    let cand_nll = (-cand_tgt_lp).max(0.0);

    let mut cand_lps = Vec::with_capacity(cand_logits.len());
    let mut cand_probs = Vec::with_capacity(cand_logits.len());
    let mut cand_entropy = 0.0f64;
    for &v in cand_logits {
        let lp = if v.is_finite() {
            ((v as f64) - cand_log_norm).max(-45.0)
        } else {
            -45.0
        };
        let p = lp.exp();
        if p > 1e-18 {
            cand_entropy -= p * lp;
        }
        cand_lps.push(lp);
        cand_probs.push(p);
    }

    let cand_top10 = top_k_indices(&cand_lps, 10);
    let cand_top5 = &cand_top10[..cand_top10.len().min(5)];

    match ref_rec {
        RefStepRecord::FullF16 {
            top1_token,
            lse,
            shifted_f16,
            ..
        } => {
            let ref_lse = *lse as f64;
            let mut ref_lps = Vec::with_capacity(shifted_f16.len());
            let mut fwd_kld = 0.0f64;
            let mut rev_kld = 0.0f64;
            let mut jsd = 0.0f64;
            let mut l1 = 0.0f64;

            for (i, sh) in shifted_f16.iter().enumerate() {
                let r_lp = ((sh.to_f32() as f64) - ref_lse).max(-45.0);
                let r_p = r_lp.exp();
                let c_lp = cand_lps.get(i).copied().unwrap_or(-45.0);
                let c_p = cand_probs.get(i).copied().unwrap_or(0.0);
                ref_lps.push(r_lp);

                if r_p > 1e-18 {
                    fwd_kld += r_p * (r_lp - c_lp);
                }
                if c_p > 1e-18 {
                    rev_kld += c_p * (c_lp - r_lp);
                }
                let m_p = 0.5 * (r_p + c_p);
                if m_p > 1e-18 {
                    let m_lp = m_p.ln();
                    if r_p > 1e-18 {
                        jsd += 0.5 * r_p * (r_lp - m_lp);
                    }
                    if c_p > 1e-18 {
                        jsd += 0.5 * c_p * (c_lp - m_lp);
                    }
                }
                l1 += (r_p - c_p).abs();
            }

            let ref_top10 = top_k_indices(&ref_lps, 10);
            let ref_top5 = &ref_top10[..ref_top10.len().min(5)];
            let ref_tgt_p = ref_lps.get(tgt_idx).copied().unwrap_or(-45.0).exp();
            let cand_tgt_p = cand_probs.get(tgt_idx).copied().unwrap_or(0.0);

            StepDivergenceMetrics {
                cand_nll,
                cand_entropy: cand_entropy.max(0.0),
                forward_kld: fwd_kld.max(0.0),
                reverse_kld: rev_kld.max(0.0),
                jsd: jsd.max(0.0),
                tvd: (0.5 * l1).clamp(0.0, 1.0),
                top1_flipped: cand_top1 != (*top1_token as usize),
                top5_overlap: recall_at_k(ref_top5, cand_top5),
                top10_overlap: recall_at_k(&ref_top10, &cand_top10),
                target_prob_abs_drift: (ref_tgt_p - cand_tgt_p).abs(),
                target_prob_signed_delta: cand_tgt_p - ref_tgt_p,
            }
        }
        RefStepRecord::TopKTail {
            ref_target_logp,
            tail_prob,
            top_k,
            ..
        } => {
            let ref_top1 = top_k.first().map(|(id, _)| *id as usize).unwrap_or(0);
            let ref_top10_ids: Vec<usize> =
                top_k.iter().take(10).map(|(id, _)| *id as usize).collect();
            let ref_top5_ids = &ref_top10_ids[..ref_top10_ids.len().min(5)];

            let mut fwd_kld = 0.0f64;
            let mut rev_kld = 0.0f64;
            let mut jsd = 0.0f64;
            let mut cand_head_prob = 0.0f64;
            let mut l1_head = 0.0f64;
            let mut seen_top = vec![false; cand_probs.len()];

            for &(tok_id, r_lp_f32) in top_k {
                let idx = tok_id as usize;
                if idx < seen_top.len() {
                    seen_top[idx] = true;
                }
                let r_lp = (r_lp_f32 as f64).max(-45.0);
                let r_p = r_lp.exp();
                let c_lp = cand_lps.get(idx).copied().unwrap_or(-45.0);
                let c_p = cand_probs.get(idx).copied().unwrap_or(0.0);
                cand_head_prob += c_p;

                if r_p > 1e-18 {
                    fwd_kld += r_p * (r_lp - c_lp);
                }
                if c_p > 1e-18 {
                    rev_kld += c_p * (c_lp - r_lp);
                }
                let m_p = 0.5 * (r_p + c_p);
                if m_p > 1e-18 {
                    let m_lp = m_p.ln();
                    if r_p > 1e-18 {
                        jsd += 0.5 * r_p * (r_lp - m_lp);
                    }
                    if c_p > 1e-18 {
                        jsd += 0.5 * c_p * (c_lp - m_lp);
                    }
                }
                l1_head += (r_p - c_p).abs();
            }

            // Coarse tail bucket (mass outside reference top-K).
            let r_tail = (*tail_prob as f64).max(0.0);
            let c_tail = (1.0 - cand_head_prob).max(0.0);
            if r_tail > 1e-12 && c_tail > 1e-12 {
                fwd_kld += r_tail * (r_tail.ln() - c_tail.ln());
                rev_kld += c_tail * (c_tail.ln() - r_tail.ln());
            } else if r_tail > 1e-12 {
                fwd_kld += r_tail * (r_tail.ln() - (-30.0));
            }
            let m_tail = 0.5 * (r_tail + c_tail);
            if m_tail > 1e-12 {
                if r_tail > 1e-12 {
                    jsd += 0.5 * r_tail * (r_tail.ln() - m_tail.ln());
                }
                if c_tail > 1e-12 {
                    jsd += 0.5 * c_tail * (c_tail.ln() - m_tail.ln());
                }
            }
            let tvd = (0.5 * (l1_head + (r_tail - c_tail).abs())).clamp(0.0, 1.0);

            let ref_tgt_p = (*ref_target_logp as f64).max(-45.0).exp();
            let cand_tgt_p = cand_probs.get(tgt_idx).copied().unwrap_or(0.0);

            StepDivergenceMetrics {
                cand_nll,
                cand_entropy: cand_entropy.max(0.0),
                forward_kld: fwd_kld.max(0.0),
                reverse_kld: rev_kld.max(0.0),
                jsd: jsd.max(0.0),
                tvd,
                top1_flipped: cand_top1 != ref_top1,
                top5_overlap: recall_at_k(ref_top5_ids, cand_top5),
                top10_overlap: recall_at_k(&ref_top10_ids, &cand_top10),
                target_prob_abs_drift: (ref_tgt_p - cand_tgt_p).abs(),
                target_prob_signed_delta: cand_tgt_p - ref_tgt_p,
            }
        }
    }
}

fn top_k_indices(scores: &[f64], k: usize) -> Vec<usize> {
    let k = k.min(scores.len());
    if k == 0 {
        return Vec::new();
    }
    let mut pairs: Vec<(usize, f64)> = scores.iter().copied().enumerate().collect();
    if k < pairs.len() {
        pairs.select_nth_unstable_by(k, |a, b| b.1.total_cmp(&a.1));
        pairs.truncate(k);
    }
    pairs.sort_by(|a, b| b.1.total_cmp(&a.1));
    pairs.into_iter().map(|(i, _)| i).collect()
}

fn recall_at_k(ref_top: &[usize], cand_top: &[usize]) -> f64 {
    if ref_top.is_empty() {
        return 1.0;
    }
    let hits = ref_top.iter().filter(|id| cand_top.contains(id)).count();
    (hits as f64) / (ref_top.len() as f64)
}

/// Compare 32-token greedy rollout trajectories (token-ID exact prefix when available, else UTF-8/word fallback).
pub fn compare_greedy_trajectories(
    baseline: &[GreedyTrajectory],
    candidate: &[GreedyTrajectory],
) -> Option<GreedyAgreementSummary> {
    let base_map: HashMap<&str, &GreedyTrajectory> =
        baseline.iter().map(|t| (t.prompt_id.as_str(), t)).collect();
    let mut n_prompts = 0usize;
    let mut exact_matches = 0usize;
    let mut total_prefix = 0usize;
    let mut total_agreed_positions = 0usize;
    let mut total_positions = 0usize;
    let mut divergences = Vec::new();
    let mut used_token_ids = true;
    let mut reasoning_pairs = Vec::new();

    for cand in candidate {
        let Some(base) = base_map.get(cand.prompt_id.as_str()) else {
            continue;
        };
        if let (Some(br), Some(cr)) = (&base.reasoning, &cand.reasoning) {
            reasoning_pairs.push((
                cand.prompt_id.as_str(),
                base.text.as_str(),
                br,
                cand.text.as_str(),
                cr,
            ));
        }
        n_prompts += 1;
        if let (Some(b_ids), Some(c_ids)) = (&base.token_ids, &cand.token_ids) {
            let max_len = b_ids.len().max(c_ids.len());
            let min_len = b_ids.len().min(c_ids.len());
            let mut prefix = 0usize;
            while prefix < min_len && b_ids[prefix] == c_ids[prefix] {
                prefix += 1;
            }
            let exact = b_ids == c_ids;
            if exact {
                exact_matches += 1;
            }
            total_prefix += prefix;
            divergences.push((prefix + usize::from(!exact)) as f64);
            let agreed = (0..min_len).filter(|&i| b_ids[i] == c_ids[i]).count();
            total_agreed_positions += agreed;
            total_positions += max_len.max(1);
        } else {
            used_token_ids = false;
            let b_words: Vec<&str> = base.text.split_whitespace().collect();
            let c_words: Vec<&str> = cand.text.split_whitespace().collect();
            let max_len = b_words.len().max(c_words.len());
            let min_len = b_words.len().min(c_words.len());
            let mut prefix = 0usize;
            while prefix < min_len && b_words[prefix] == c_words[prefix] {
                prefix += 1;
            }
            let exact = base.text.trim() == cand.text.trim();
            if exact {
                exact_matches += 1;
            }
            total_prefix += prefix;
            divergences.push((prefix + usize::from(!exact)) as f64);
            let agreed = (0..min_len).filter(|&i| b_words[i] == c_words[i]).count();
            total_agreed_positions += agreed;
            total_positions += max_len.max(1);
        }
    }

    if n_prompts == 0 {
        return None;
    }
    let div_summary = LatencySummary::from_samples(&divergences);
    let reasoning_comparison = compare_reasoning_items(reasoning_pairs);
    Some(GreedyAgreementSummary {
        n_prompts,
        exact_match_rate: finite_or_zero(exact_matches as f64 / n_prompts as f64),
        mean_prefix_match_tokens: finite_or_zero(total_prefix as f64 / n_prompts as f64),
        token_level_agreement: finite_or_zero(
            total_agreed_positions as f64 / total_positions.max(1) as f64,
        ),
        first_divergence_p10: finite_or_zero(crate::bench::stats::percentile_sorted(
            &sorted_copy(&divergences),
            0.10,
        )),
        first_divergence_p50: div_summary.p50,
        used_token_ids,
        reasoning_comparison,
    })
}

fn sorted_copy(xs: &[f64]) -> Vec<f64> {
    let mut v: Vec<f64> = xs.iter().copied().filter(|x| x.is_finite()).collect();
    v.sort_by(f64::total_cmp);
    v
}

pub fn paired_nll_bootstrap(
    baseline: &QuantFidelityResult,
    candidate: &QuantFidelityResult,
) -> Option<PairedBootstrapCi> {
    paired_bootstrap_ci(
        &baseline.all_chunk_nlls,
        &candidate.all_chunk_nlls,
        2000,
        42,
    )
}

fn format_plain_chat(msgs: &[ChatMessage]) -> String {
    msgs.iter()
        .map(|m| format!("{}: {}", m.role, m.content))
        .collect::<Vec<_>>()
        .join("\n")
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn extend_body_to_len_never_repeats_bos_mid_stream() {
        let bos = 1u32;
        let mut ids = vec![bos, 10, 11, 12];
        extend_body_to_len(&mut ids, 1, 12);
        assert_eq!(ids.len(), 12);
        assert_eq!(ids[0], bos);
        assert_eq!(ids.iter().filter(|&&t| t == bos).count(), 1);
        assert_eq!(&ids[4..8], &[10, 11, 12, 10]);
        assert_eq!(&ids[8..12], &[11, 12, 10, 11]);

        let mut untouched = vec![bos, 20, 21, 22];
        extend_body_to_len(&mut untouched, 1, 4);
        assert_eq!(untouched, vec![bos, 20, 21, 22]);
    }

    #[test]
    fn weighted_se_matches_standard_error_when_weights_equal() {
        let equal = token_weighted_nll_se(&[1.0, 2.0, 3.0], &[10, 10, 10]);
        let std = standard_error(&[1.0, 2.0, 3.0]);
        assert!((equal - std).abs() < 1e-12, "equal={equal} std={std}");

        let weighted = token_weighted_nll_se(&[1.0, 2.0, 5.0], &[10, 10, 1]);
        assert!(
            (weighted - 10.0 / 21.0).abs() < 1e-12,
            "weighted={weighted}"
        );
        let unweighted = standard_error(&[1.0, 2.0, 5.0]);
        assert!((weighted - unweighted).abs() > 0.1);

        assert_eq!(token_weighted_nll_se(&[1.0], &[10]), 0.0);
        assert_eq!(token_weighted_nll_se(&[], &[]), 0.0);
        assert_eq!(token_weighted_nll_se(&[1.0, 2.0], &[0, 0]), 0.0);
        assert_eq!(token_weighted_nll_se(&[f64::NAN, 1.0], &[10, 10]), 0.0);
        assert_eq!(
            token_weighted_nll_se(&[f64::NAN, f64::INFINITY], &[10, 10]),
            0.0
        );
    }

    #[test]
    fn finalize_quant_result_uses_token_weighted_se() {
        let mut acc = DomainAccum::new("d", "sha");
        acc.tokens_scored = 21;
        acc.total_nll = 35.0;
        acc.chunk_nlls = vec![1.0, 2.0, 5.0];
        acc.chunk_tokens = vec![10, 10, 1];

        let mut domains = BTreeMap::new();
        domains.insert("d".to_owned(), acc);
        let res = finalize_quant_result(None, None, domains, Vec::new());
        let d = res.domains.get("d").unwrap();
        assert!((d.nll_se - 10.0 / 21.0).abs() < 1e-12);
        let expected_ppl = (35.0_f64 / 21.0).exp();
        assert!((d.ppl - expected_ppl).abs() < 1e-12);
        assert!((d.ppl_se - expected_ppl * (10.0 / 21.0)).abs() < 1e-12);
        assert!((res.overall_nll_se - 10.0 / 21.0).abs() < 1e-12);
        assert!((res.overall_ppl_se - expected_ppl * (10.0 / 21.0)).abs() < 1e-12);
    }

    #[test]
    fn nll_cap_unified_between_standalone_and_snapshot() {
        let logits = [0.0f32, -100.0];
        let (standalone, _) = single_step_nll_entropy(1, &logits);
        assert_eq!(standalone, NLL_CAP);
        let rec = RefStepRecord::FullF16 {
            target_token: 1,
            top1_token: 0,
            max_logit: 0.0,
            lse: 0.0,
            shifted_f16: vec![half::f16::from_f32(0.0); 2],
        };
        let snap = compare_step_distributions(&rec, 1, &logits).cand_nll;
        assert_eq!(snap, NLL_CAP);

        let finite_logits = [0.0f32, 0.0];
        let (standalone_finite, _) = single_step_nll_entropy(1, &finite_logits);
        let rec_finite = RefStepRecord::FullF16 {
            target_token: 1,
            top1_token: 0,
            max_logit: 0.0,
            lse: 0.0,
            shifted_f16: vec![half::f16::from_f32(0.0); 2],
        };
        let snap_finite = compare_step_distributions(&rec_finite, 1, &finite_logits).cand_nll;
        assert!((standalone_finite - snap_finite).abs() < 1e-9);
        assert!((standalone_finite - 2.0_f64.ln()).abs() < 1e-6);
    }
}
