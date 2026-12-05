use std::collections::BTreeMap;

use anyhow::{Result, bail};
use serde::{Deserialize, Serialize};

use crate::behavioral::{BehavioralComparison, compare_behavioral};
use crate::layer_bench::{LayerComparison, compare_layer_suites};
use crate::quant_metrics::{
    GreedyAgreementSummary, compare_greedy_trajectories, paired_nll_bootstrap,
};
use crate::schema::{BenchmarkRun, finite_or_zero};
use crate::stats::{McNemarResult, PairedBootstrapCi, mcnemar_exact};

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "kebab-case")]
pub enum GatePreset {
    StrictQuant,
    Sub4BitQuant,
    KvQuant,
    EngineParity,
}

impl GatePreset {
    pub fn parse(s: &str) -> Result<Self> {
        match s.to_ascii_lowercase().as_str() {
            "strict" | "strict-quant" => Ok(Self::StrictQuant),
            "sub4" | "sub4bit" | "sub4bit-quant" => Ok(Self::Sub4BitQuant),
            "kv" | "kv-quant" => Ok(Self::KvQuant),
            "parity" | "engine-parity" => Ok(Self::EngineParity),
            other => bail!(
                "unknown gate preset '{other}' (expected strict-quant, sub4bit-quant, kv-quant, engine-parity)"
            ),
        }
    }
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct GatePolicy {
    pub name: String,
    pub max_ppl_rel_increase: Option<f64>,
    pub max_kld_mean: Option<f64>,
    pub max_kld_p99: Option<f64>,
    pub max_top1_flip_rate: Option<f64>,
    pub min_greedy_exact_match: Option<f64>,
    pub max_ruler_drop_pp: Option<f64>,
    pub max_behavioral_drop_pp: Option<f64>,
    pub max_json_schema_drop_pp: Option<f64>,
    pub max_degeneracy_rate: Option<f64>,
    pub max_external_drop_pp: Option<f64>,
    pub min_slo_attainment_pct: Option<f64>,
    #[serde(default)]
    pub max_layer_rel_l2: Option<f64>,
    #[serde(default)]
    pub min_layer_sqnr_db: Option<f64>,
    pub allow_kv_change: bool,
    pub allow_engine_change: bool,
    pub allow_backend_change: bool,
}

impl GatePolicy {
    pub fn from_preset(preset: GatePreset) -> Self {
        match preset {
            GatePreset::StrictQuant => Self {
                name: "strict-quant".to_owned(),
                max_ppl_rel_increase: Some(0.01),
                max_kld_mean: Some(0.015),
                max_kld_p99: Some(0.15),
                max_top1_flip_rate: Some(0.05),
                min_greedy_exact_match: Some(0.50),
                max_ruler_drop_pp: Some(2.0),
                max_behavioral_drop_pp: Some(2.0),
                max_json_schema_drop_pp: Some(0.0),
                max_degeneracy_rate: Some(0.02),
                max_external_drop_pp: Some(0.5),
                min_slo_attainment_pct: Some(95.0),
                max_layer_rel_l2: Some(0.05),
                min_layer_sqnr_db: Some(26.0),
                allow_kv_change: false,
                allow_engine_change: false,
                allow_backend_change: false,
            },
            GatePreset::Sub4BitQuant => Self {
                name: "sub4bit-quant".to_owned(),
                max_ppl_rel_increase: Some(0.05),
                max_kld_mean: Some(0.06),
                max_kld_p99: Some(0.45),
                max_top1_flip_rate: Some(0.15),
                min_greedy_exact_match: Some(0.25),
                max_ruler_drop_pp: Some(5.0),
                max_behavioral_drop_pp: Some(5.0),
                max_json_schema_drop_pp: Some(5.0),
                max_degeneracy_rate: Some(0.05),
                max_external_drop_pp: Some(2.0),
                min_slo_attainment_pct: Some(90.0),
                max_layer_rel_l2: Some(0.15),
                min_layer_sqnr_db: Some(16.0),
                allow_kv_change: false,
                allow_engine_change: false,
                allow_backend_change: false,
            },
            GatePreset::KvQuant => Self {
                name: "kv-quant".to_owned(),
                max_ppl_rel_increase: Some(0.01),
                max_kld_mean: Some(0.01),
                max_kld_p99: Some(0.12),
                max_top1_flip_rate: Some(0.04),
                min_greedy_exact_match: Some(0.50),
                max_ruler_drop_pp: Some(1.5),
                max_behavioral_drop_pp: Some(2.0),
                max_json_schema_drop_pp: Some(0.0),
                max_degeneracy_rate: Some(0.02),
                max_external_drop_pp: Some(0.5),
                min_slo_attainment_pct: Some(95.0),
                max_layer_rel_l2: Some(0.05),
                min_layer_sqnr_db: Some(26.0),
                allow_kv_change: true,
                allow_engine_change: false,
                allow_backend_change: false,
            },
            GatePreset::EngineParity => Self {
                name: "engine-parity".to_owned(),
                max_ppl_rel_increase: Some(0.005),
                max_kld_mean: Some(0.005),
                max_kld_p99: Some(0.08),
                max_top1_flip_rate: Some(0.02),
                min_greedy_exact_match: Some(0.75),
                max_ruler_drop_pp: Some(1.0),
                max_behavioral_drop_pp: Some(1.0),
                max_json_schema_drop_pp: Some(0.0),
                max_degeneracy_rate: Some(0.02),
                max_external_drop_pp: Some(0.5),
                min_slo_attainment_pct: Some(95.0),
                max_layer_rel_l2: Some(0.02),
                min_layer_sqnr_db: Some(34.0),
                allow_kv_change: false,
                allow_engine_change: true,
                allow_backend_change: true,
            },
        }
    }
}

#[derive(Debug, Clone, Default)]
pub struct ProvenanceCheckOptions {
    pub allow_kv_change: bool,
    pub allow_engine_change: bool,
    pub allow_backend_change: bool,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct PerfDelta {
    pub decode_speedup: f64,
    pub prefill_speedup: f64,
    pub ttft_p50_ratio: f64,
    pub itl_p95_ratio: f64,
    pub goodput_ratio: f64,
    pub memory_ratio: Option<f64>,
    pub candidate_min_slo_attainment_pct: f64,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct QuantDelta {
    pub baseline_ppl: f64,
    pub candidate_ppl: f64,
    pub ppl_rel_increase: f64,
    pub nll_bootstrap_ci: Option<PairedBootstrapCi>,
    pub per_domain_ppl_rel: BTreeMap<String, f64>,
    pub kld_mean: Option<f64>,
    pub kld_p99: Option<f64>,
    pub jsd_mean: Option<f64>,
    pub top1_flip_rate: Option<f64>,
    pub greedy_agreement: Option<GreedyAgreementSummary>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ExternalMetricDelta {
    pub suite_name: String,
    pub metric_name: String,
    pub baseline: f64,
    pub candidate: f64,
    pub delta_pp: f64,
    pub mcnemar: Option<McNemarResult>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct GateCheckResult {
    pub name: String,
    pub measured: String,
    pub threshold: String,
    pub passed: bool,
    pub detail: String,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ComparisonReport {
    pub policy_name: String,
    pub baseline_label: String,
    pub baseline_run_id: String,
    pub candidate_label: String,
    pub candidate_run_id: String,
    pub provenance_ok: bool,
    pub provenance_issues: Vec<String>,
    pub perf_delta: Option<PerfDelta>,
    pub quant_delta: Option<QuantDelta>,
    pub behavioral_delta: Option<BehavioralComparison>,
    #[serde(default)]
    pub layer_delta: Option<LayerComparison>,
    pub external_deltas: Vec<ExternalMetricDelta>,
    pub gate_checks: Vec<GateCheckResult>,
    pub passed: bool,
}

/// Validate matched provenance and evaluate all applicable quality/performance gates.
pub fn compare_runs(
    baseline: &BenchmarkRun,
    candidate: &BenchmarkRun,
    policy: &GatePolicy,
    prov_opts: &ProvenanceCheckOptions,
) -> ComparisonReport {
    let allow_kv = policy.allow_kv_change || prov_opts.allow_kv_change;
    let allow_engine = policy.allow_engine_change || prov_opts.allow_engine_change;
    let allow_backend = policy.allow_backend_change || prov_opts.allow_backend_change;

    let provenance_issues =
        check_provenance(baseline, candidate, allow_kv, allow_engine, allow_backend);
    let provenance_ok = provenance_issues.is_empty();

    let mut gate_checks = Vec::new();
    gate_checks.push(GateCheckResult {
        name: "provenance_match".to_owned(),
        measured: if provenance_ok {
            "matched".to_owned()
        } else {
            format!("{} mismatch(es)", provenance_issues.len())
        },
        threshold: "exact match on corpus/tokenizer/context".to_owned(),
        passed: provenance_ok,
        detail: if provenance_ok {
            "all invariant evaluation settings match".to_owned()
        } else {
            provenance_issues.join("; ")
        },
    });

    let perf_delta = compute_perf_delta(baseline, candidate);
    if let (Some(pd), Some(min_slo)) = (&perf_delta, policy.min_slo_attainment_pct) {
        let ok = pd.candidate_min_slo_attainment_pct >= min_slo;
        gate_checks.push(GateCheckResult {
            name: "perf_slo_attainment".to_owned(),
            measured: format!("{:.2}%", pd.candidate_min_slo_attainment_pct),
            threshold: format!(">= {:.2}%", min_slo),
            passed: ok,
            detail: "minimum SLO attainment across candidate performance cells".to_owned(),
        });
    }

    let quant_delta = compute_quant_delta(baseline, candidate);
    if let Some(qd) = &quant_delta {
        if let Some(max_ppl) = policy.max_ppl_rel_increase
            && qd.baseline_ppl > 0.0
            && qd.candidate_ppl > 0.0
        {
            let ok = qd.ppl_rel_increase <= max_ppl;
            gate_checks.push(GateCheckResult {
                name: "quant_ppl_rel_increase".to_owned(),
                measured: format!("{:+.3}%", qd.ppl_rel_increase * 100.0),
                threshold: format!("<= +{:.2}%", max_ppl * 100.0),
                passed: ok,
                detail: format!(
                    "overall PPL {:.4} -> {:.4}",
                    qd.baseline_ppl, qd.candidate_ppl
                ),
            });
        }
        if let (Some(kld), Some(max_kld)) = (qd.kld_mean, policy.max_kld_mean) {
            gate_checks.push(GateCheckResult {
                name: "quant_kld_mean".to_owned(),
                measured: format!("{kld:.6}"),
                threshold: format!("<= {max_kld:.6}"),
                passed: kld <= max_kld,
                detail: "mean forward KL divergence vs reference logits".to_owned(),
            });
        }
        if let (Some(kld99), Some(max_kld99)) = (qd.kld_p99, policy.max_kld_p99) {
            gate_checks.push(GateCheckResult {
                name: "quant_kld_p99".to_owned(),
                measured: format!("{kld99:.6}"),
                threshold: format!("<= {max_kld99:.6}"),
                passed: kld99 <= max_kld99,
                detail: "99th percentile tail KL divergence".to_owned(),
            });
        }
        if let (Some(flip), Some(max_flip)) = (qd.top1_flip_rate, policy.max_top1_flip_rate) {
            gate_checks.push(GateCheckResult {
                name: "quant_top1_flip_rate".to_owned(),
                measured: format!("{:.2}%", flip * 100.0),
                threshold: format!("<= {:.2}%", max_flip * 100.0),
                passed: flip <= max_flip,
                detail: "fraction of tokens whose argmax decision flipped".to_owned(),
            });
        }
        if let (Some(ga), Some(min_exact)) = (&qd.greedy_agreement, policy.min_greedy_exact_match) {
            gate_checks.push(GateCheckResult {
                name: "quant_greedy_exact_match".to_owned(),
                measured: format!("{:.2}%", ga.exact_match_rate * 100.0),
                threshold: format!(">= {:.2}%", min_exact * 100.0),
                passed: ga.exact_match_rate >= min_exact,
                detail: format!(
                    "mean prefix {:.1} tok, token agreement {:.1}%",
                    ga.mean_prefix_match_tokens,
                    ga.token_level_agreement * 100.0
                ),
            });
        }
    }

    let behavioral_delta = match (&baseline.behavioral, &candidate.behavioral) {
        (Some(b), Some(c)) => {
            let cmp = compare_behavioral(b, c);
            if let Some(max_drop) = policy.max_behavioral_drop_pp {
                let drop = (-cmp.overall.net_delta_pp).max(0.0);
                gate_checks.push(GateCheckResult {
                    name: "behavioral_overall_drop".to_owned(),
                    measured: format!("{:+.2} pp", cmp.overall.net_delta_pp),
                    threshold: format!("drop <= {max_drop:.2} pp"),
                    passed: drop <= max_drop,
                    detail: format!(
                        "McNemar p={:.4}, pass->fail={}, fail->pass={}",
                        cmp.overall.exact_p_value,
                        cmp.overall.pass_to_fail,
                        cmp.overall.fail_to_pass
                    ),
                });
            }
            if let (Some(ruler_m), Some(max_r_drop)) =
                (cmp.per_category.get("ruler"), policy.max_ruler_drop_pp)
            {
                let drop = (-ruler_m.net_delta_pp).max(0.0);
                gate_checks.push(GateCheckResult {
                    name: "behavioral_ruler_drop".to_owned(),
                    measured: format!("{:+.2} pp", ruler_m.net_delta_pp),
                    threshold: format!("drop <= {max_r_drop:.2} pp"),
                    passed: drop <= max_r_drop,
                    detail: format!(
                        "RULER long-context flip rate {:.2}%",
                        ruler_m.flip_rate * 100.0
                    ),
                });
            }
            if let (Some(json_m), Some(max_j_drop)) = (
                cmp.per_category.get("json_schema"),
                policy.max_json_schema_drop_pp,
            ) {
                let drop = (-json_m.net_delta_pp).max(0.0);
                gate_checks.push(GateCheckResult {
                    name: "behavioral_json_schema_drop".to_owned(),
                    measured: format!("{:+.2} pp", json_m.net_delta_pp),
                    threshold: format!("drop <= {max_j_drop:.2} pp"),
                    passed: drop <= max_j_drop,
                    detail: "strict raw JSON schema adherence".to_owned(),
                });
            }
            if let Some(max_degen) = policy.max_degeneracy_rate {
                gate_checks.push(GateCheckResult {
                    name: "behavioral_degeneracy_rate".to_owned(),
                    measured: format!("{:.2}%", c.degeneracy_rate * 100.0),
                    threshold: format!("<= {:.2}%", max_degen * 100.0),
                    passed: c.degeneracy_rate <= max_degen,
                    detail: format!(
                        "{}/{} candidate behavioral outputs flagged degenerate",
                        c.degeneracy_count, c.total_tasks
                    ),
                });
            }
            Some(cmp)
        }
        _ => None,
    };

    let external_deltas = compute_external_deltas(baseline, candidate);
    if let Some(max_ext_drop) = policy.max_external_drop_pp {
        for ext in &external_deltas {
            if ext.metric_name.starts_with("ppl_") {
                if ext.baseline > 0.0 {
                    let rel = (ext.candidate / ext.baseline) - 1.0;
                    let limit = policy.max_ppl_rel_increase.unwrap_or(0.01);
                    gate_checks.push(GateCheckResult {
                        name: format!("ext_{}_{}", ext.suite_name, ext.metric_name),
                        measured: format!("{:+.3}%", rel * 100.0),
                        threshold: format!("<= +{:.2}%", limit * 100.0),
                        passed: rel <= limit,
                        detail: format!("{:.4} -> {:.4}", ext.baseline, ext.candidate),
                    });
                }
            } else {
                let drop = (-ext.delta_pp).max(0.0);
                gate_checks.push(GateCheckResult {
                    name: format!("ext_{}_{}", ext.suite_name, ext.metric_name),
                    measured: format!("{:+.2} pp", ext.delta_pp),
                    threshold: format!("drop <= {max_ext_drop:.2} pp"),
                    passed: drop <= max_ext_drop,
                    detail: format!("{:.4} -> {:.4}", ext.baseline, ext.candidate),
                });
            }
        }
    }

    let layer_delta = match (&baseline.layers, &candidate.layers) {
        (Some(b), Some(c)) => Some(compare_layer_suites(b, c)),
        _ => None,
    };
    if let Some(ref c_layers) = candidate.layers {
        if let (Some(worst), Some(max_rel)) = (c_layers.worst_layer_rel_l2, policy.max_layer_rel_l2)
        {
            gate_checks.push(GateCheckResult {
                name: "layer_worst_rel_l2".to_owned(),
                measured: format!("{worst:.5}"),
                threshold: format!("<= {max_rel:.5}"),
                passed: worst <= max_rel,
                detail: format!(
                    "worst relative L2 drift across {} captured layers",
                    c_layers.layer_drift.len()
                ),
            });
        }
        if let (Some(min_sqnr), Some(req_sqnr)) =
            (c_layers.min_layer_sqnr_db, policy.min_layer_sqnr_db)
        {
            gate_checks.push(GateCheckResult {
                name: "layer_min_sqnr_db".to_owned(),
                measured: format!("{min_sqnr:.2} dB"),
                threshold: format!(">= {req_sqnr:.2} dB"),
                passed: min_sqnr >= req_sqnr,
                detail: format!(
                    "minimum layer SQNR across {} captured layers",
                    c_layers.layer_drift.len()
                ),
            });
        }
    }

    let passed = provenance_ok && gate_checks.iter().all(|g| g.passed);

    ComparisonReport {
        policy_name: policy.name.clone(),
        baseline_label: baseline.label.clone(),
        baseline_run_id: baseline.run_id.clone(),
        candidate_label: candidate.label.clone(),
        candidate_run_id: candidate.run_id.clone(),
        provenance_ok,
        provenance_issues,
        perf_delta,
        quant_delta,
        behavioral_delta,
        layer_delta,
        external_deltas,
        gate_checks,
        passed,
    }
}

fn check_provenance(
    base: &BenchmarkRun,
    cand: &BenchmarkRun,
    allow_kv: bool,
    allow_engine: bool,
    allow_backend: bool,
) -> Vec<String> {
    let mut issues = Vec::new();
    let bp = &base.provenance;
    let cp = &cand.provenance;

    if !bp.corpus_sha256.is_empty()
        && !cp.corpus_sha256.is_empty()
        && bp.corpus_sha256 != cp.corpus_sha256
    {
        issues.push("evaluation corpus SHA-256 maps differ".to_owned());
    }
    if let (Some(bt), Some(ct)) = (&bp.tokenizer_sha256, &cp.tokenizer_sha256)
        && bt != ct
    {
        issues.push(format!("tokenizer SHA-256 differs ({bt} vs {ct})"));
    }
    if let (Some(bct), Some(cct)) = (&bp.chat_template_sha256, &cp.chat_template_sha256)
        && bct != cct
    {
        issues.push("chat_template SHA-256 differs".to_owned());
    }
    if let (Some(bctx), Some(cctx)) = (bp.max_context_len, cp.max_context_len)
        && bctx != cctx
    {
        issues.push(format!("max_context_len differs ({bctx} vs {cctx})"));
    }
    if !allow_kv
        && let (Some(bk), Some(ck)) = (&bp.kv_dtype, &cp.kv_dtype)
        && bk != ck
    {
        issues.push(format!(
            "kv_dtype differs ({bk} vs {ck}); pass --allow-kv-change if intentional"
        ));
    }
    if !allow_engine && bp.engine_kind != cp.engine_kind {
        issues.push(format!(
            "engine_kind differs ({} vs {}); pass --allow-engine-change if intentional",
            bp.engine_kind, cp.engine_kind
        ));
    }
    if !allow_backend && bp.backend != cp.backend {
        issues.push(format!(
            "backend differs ({} vs {}); pass --allow-backend-change if intentional",
            bp.backend, cp.backend
        ));
    }
    if let (Some(bs), Some(cs)) = (&base.scope, &cand.scope)
        && bs.loaded_n_layers != cs.loaded_n_layers
    {
        issues.push(format!(
            "loaded_n_layers differs ({} vs {})",
            bs.loaded_n_layers, cs.loaded_n_layers
        ));
    }
    issues
}

fn compute_perf_delta(base: &BenchmarkRun, cand: &BenchmarkRun) -> Option<PerfDelta> {
    let (Some(bp), Some(cp)) = (&base.perf, &cand.perf) else {
        return None;
    };
    let ratio = |num: f64, den: f64| -> f64 {
        if den > 0.0 && num.is_finite() {
            finite_or_zero(num / den)
        } else {
            1.0
        }
    };
    let memory_ratio = match (&base.memory, &cand.memory) {
        (Some(bm), Some(cm)) if bm.gpu_weight_bytes > 0 => Some(finite_or_zero(
            cm.gpu_weight_bytes as f64 / bm.gpu_weight_bytes as f64,
        )),
        _ => None,
    };
    let candidate_min_slo_attainment_pct = cp
        .cells
        .iter()
        .map(|c| c.slo_attainment_pct)
        .fold(100.0f64, f64::min);
    Some(PerfDelta {
        decode_speedup: ratio(cp.headline_decode_tok_s, bp.headline_decode_tok_s),
        prefill_speedup: ratio(cp.headline_prefill_tok_s, bp.headline_prefill_tok_s),
        ttft_p50_ratio: ratio(cp.headline_ttft_p50_ms, bp.headline_ttft_p50_ms),
        itl_p95_ratio: ratio(cp.headline_itl_p95_ms, bp.headline_itl_p95_ms),
        goodput_ratio: ratio(cp.headline_goodput_req_s, bp.headline_goodput_req_s),
        memory_ratio,
        candidate_min_slo_attainment_pct: finite_or_zero(candidate_min_slo_attainment_pct),
    })
}

fn compute_quant_delta(base: &BenchmarkRun, cand: &BenchmarkRun) -> Option<QuantDelta> {
    let (Some(bq), Some(cq)) = (&base.quant, &cand.quant) else {
        return None;
    };
    let ppl_rel_increase = if bq.overall_ppl > 0.0 && cq.overall_ppl > 0.0 {
        finite_or_zero((cq.overall_ppl / bq.overall_ppl) - 1.0)
    } else {
        0.0
    };
    let mut per_domain_ppl_rel = BTreeMap::new();
    for (dom, cm) in &cq.domains {
        if let Some(bm) = bq.domains.get(dom)
            && bm.ppl > 0.0
        {
            per_domain_ppl_rel.insert(dom.clone(), finite_or_zero((cm.ppl / bm.ppl) - 1.0));
        }
    }
    let greedy_agreement =
        compare_greedy_trajectories(&bq.greedy_trajectories, &cq.greedy_trajectories);

    Some(QuantDelta {
        baseline_ppl: bq.overall_ppl,
        candidate_ppl: cq.overall_ppl,
        ppl_rel_increase,
        nll_bootstrap_ci: paired_nll_bootstrap(bq, cq),
        per_domain_ppl_rel,
        kld_mean: cq.overall_ref_cmp.as_ref().map(|r| r.kld_mean),
        kld_p99: cq.overall_ref_cmp.as_ref().map(|r| r.kld_p99),
        jsd_mean: cq.overall_ref_cmp.as_ref().map(|r| r.jsd_mean),
        top1_flip_rate: cq.overall_ref_cmp.as_ref().map(|r| r.top1_flip_rate),
        greedy_agreement,
    })
}

fn compute_external_deltas(base: &BenchmarkRun, cand: &BenchmarkRun) -> Vec<ExternalMetricDelta> {
    let mut out = Vec::new();
    for ce in &cand.external {
        let Some(be) = base
            .external
            .iter()
            .find(|e| e.suite_name == ce.suite_name && e.kind == ce.kind)
        else {
            continue;
        };
        let mcnemar = if !be.task_outcomes.is_empty() && !ce.task_outcomes.is_empty() {
            let pairs: Vec<(bool, bool)> = ce
                .task_outcomes
                .iter()
                .filter_map(|(k, &c_ok)| be.task_outcomes.get(k).map(|&b_ok| (b_ok, c_ok)))
                .collect();
            (!pairs.is_empty()).then(|| mcnemar_exact(&pairs))
        } else {
            None
        };
        for (metric_name, &c_val) in &ce.headline_metrics {
            if let Some(&b_val) = be.headline_metrics.get(metric_name) {
                let scale = if b_val <= 1.0 && c_val <= 1.0 {
                    100.0
                } else {
                    1.0
                };
                out.push(ExternalMetricDelta {
                    suite_name: ce.suite_name.clone(),
                    metric_name: metric_name.clone(),
                    baseline: b_val,
                    candidate: c_val,
                    delta_pp: finite_or_zero((c_val - b_val) * scale),
                    mcnemar: mcnemar.clone(),
                });
            }
        }
    }
    out
}
