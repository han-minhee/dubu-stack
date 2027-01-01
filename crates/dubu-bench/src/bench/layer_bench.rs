use std::collections::BTreeMap;
use std::path::{Path, PathBuf};

use anyhow::{Context, Result, bail};
use dubu_models::models::{LayerSpec, ScopedForwardOptions, ScopedForwardProfile};
use serde::{Deserialize, Serialize};

use crate::bench::acts::{
    ActSnapshotHeader, ActSnapshotReader, ActSnapshotWriter, LayerDriftMetrics,
    compute_vector_drift,
};
use crate::bench::schema::finite_or_zero;
use crate::bench::stats::LatencySummary;
use crate::bench::target::NativeEngineTarget;

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "kebab-case")]
pub enum EvalScope {
    Full,
    Partial,
    Layer,
}

impl EvalScope {
    pub fn parse(s: &str) -> Result<Self> {
        match s.trim().to_ascii_lowercase().as_str() {
            "full" => Ok(Self::Full),
            "partial" | "slice" => Ok(Self::Partial),
            "layer" | "layers" | "per-layer" => Ok(Self::Layer),
            other => bail!("unknown scope '{other}' (expected: full, partial, layer)"),
        }
    }

    pub fn as_str(self) -> &'static str {
        match self {
            Self::Full => "full",
            Self::Partial => "partial",
            Self::Layer => "layer",
        }
    }
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "kebab-case")]
pub enum LayerSelection {
    All,
    Explicit(Vec<usize>),
}

const MAX_LAYER_SPAN: usize = 1_000_000;

impl LayerSelection {
    /// Parse `"all"`, `"5"`, `"0,1,15"`, `"0..4"`, `"0..=3"`, or mixed comma-separated spans.
    pub fn parse(spec: &str) -> Result<Self> {
        let trimmed = spec.trim();
        if trimmed.is_empty() || trimmed.eq_ignore_ascii_case("all") {
            return Ok(Self::All);
        }
        let mut selected = Vec::new();
        for part in trimmed.split(',') {
            let p = part.trim();
            if p.is_empty() {
                bail!("empty segment in layer selection '{spec}'");
            }
            if let Some((start_s, end_s)) = p.split_once("..=") {
                let start: usize = start_s
                    .trim()
                    .parse()
                    .with_context(|| format!("invalid range start in '{p}'"))?;
                let end: usize = end_s
                    .trim()
                    .parse()
                    .with_context(|| format!("invalid inclusive range end in '{p}'"))?;
                if start > end {
                    bail!("descending layer range '{p}' is invalid");
                }
                let span = end.checked_sub(start).and_then(|d| d.checked_add(1));
                if !matches!(span, Some(s) if s <= MAX_LAYER_SPAN - selected.len()) {
                    bail!("layer selection '{p}' spans too many layers");
                }
                for idx in start..=end {
                    selected.push(idx);
                }
            } else if let Some((start_s, end_s)) = p.split_once("..") {
                let start: usize = start_s
                    .trim()
                    .parse()
                    .with_context(|| format!("invalid range start in '{p}'"))?;
                let end: usize = end_s
                    .trim()
                    .parse()
                    .with_context(|| format!("invalid exclusive range end in '{p}'"))?;
                if start >= end {
                    bail!("empty or descending layer range '{p}'");
                }
                let span = end.checked_sub(start);
                if !matches!(span, Some(s) if s <= MAX_LAYER_SPAN - selected.len()) {
                    bail!("layer selection '{p}' spans too many layers");
                }
                for idx in start..end {
                    selected.push(idx);
                }
            } else {
                if selected.len() >= MAX_LAYER_SPAN {
                    bail!("layer selection '{p}' selects too many layers");
                }
                let idx: usize = p
                    .parse()
                    .with_context(|| format!("invalid layer index '{p}'"))?;
                selected.push(idx);
            }
        }
        selected.sort_unstable();
        selected.dedup();
        if selected.is_empty() {
            bail!("layer selection '{spec}' matched zero layers");
        }
        Ok(Self::Explicit(selected))
    }

    pub fn resolve(&self, loaded_n_layers: usize) -> Result<Vec<usize>> {
        if loaded_n_layers == 0 {
            bail!("model has 0 loaded layers");
        }
        match self {
            Self::All => Ok((0..loaded_n_layers).collect()),
            Self::Explicit(indices) => {
                for &idx in indices {
                    if idx >= loaded_n_layers {
                        bail!(
                            "selected layer {} is out of bounds for model with {} loaded layers (0..{})",
                            idx,
                            loaded_n_layers,
                            loaded_n_layers
                        );
                    }
                }
                Ok(indices.clone())
            }
        }
    }
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct LayerBenchConfig {
    pub scope: EvalScope,
    pub layer_selection: LayerSelection,
    pub load_layers: Option<usize>,
    pub batch_sizes: Vec<usize>,
    pub kv_positions: Vec<usize>,
    pub warmup_iters: usize,
    pub iters: usize,
    pub include_embed: Option<bool>,
    pub include_lm_head: Option<bool>,
    pub sync_profile: bool,
    pub save_acts_path: Option<PathBuf>,
    pub ref_acts_path: Option<PathBuf>,
    pub act_prompt_tokens: Option<Vec<u32>>,
}

impl Default for LayerBenchConfig {
    fn default() -> Self {
        Self {
            scope: EvalScope::Full,
            layer_selection: LayerSelection::All,
            load_layers: None,
            batch_sizes: vec![1],
            kv_positions: vec![0, 512, 2048],
            warmup_iters: 3,
            iters: 20,
            include_embed: None,
            include_lm_head: None,
            sync_profile: false,
            save_acts_path: None,
            ref_acts_path: None,
            act_prompt_tokens: None,
        }
    }
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct LayerBenchCell {
    pub mode: String,
    pub target_layers: Vec<usize>,
    pub batch_size: usize,
    pub kv_pos: usize,
    pub run_embed: bool,
    pub run_lm_head: bool,
    pub latency_ms: LatencySummary,
    pub tok_s: f64,
    pub active_bytes: u64,
    pub effective_bandwidth_gbs: f64,
    pub peak_bandwidth_pct: f64,
    pub total_kernel_launches: u64,
    pub synced_profile: Option<ScopedForwardProfile>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ProjectedFullModel {
    pub original_n_layers: usize,
    pub measured_n_layers: usize,
    pub batch_size: usize,
    pub kv_pos: usize,
    pub estimated_step_ms: f64,
    pub estimated_tok_s: f64,
    pub method: String,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct LayerBenchSuiteResult {
    pub scope: EvalScope,
    pub original_n_layers: usize,
    pub loaded_n_layers: usize,
    pub selected_layers: Vec<usize>,
    pub layer_specs: Vec<LayerSpec>,
    pub cells: Vec<LayerBenchCell>,
    pub projected_full_model: Vec<ProjectedFullModel>,
    pub layer_drift: Vec<LayerDriftMetrics>,
    pub ref_acts_path: Option<String>,
    pub saved_acts_path: Option<String>,
    pub worst_layer_rel_l2: Option<f64>,
    pub min_layer_sqnr_db: Option<f64>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct LayerCellDelta {
    pub mode: String,
    pub target_layers: Vec<usize>,
    pub batch_size: usize,
    pub kv_pos: usize,
    pub base_p50_ms: f64,
    pub cand_p50_ms: f64,
    pub speedup: f64,
    pub base_tok_s: f64,
    pub cand_tok_s: f64,
    pub base_bw_gbs: f64,
    pub cand_bw_gbs: f64,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct OperatorDelta {
    pub operator: String,
    pub base_ms: f64,
    pub cand_ms: f64,
    pub speedup: f64,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct LayerComparison {
    pub cells: Vec<LayerCellDelta>,
    pub operator_deltas: Vec<OperatorDelta>,
    pub geomean_speedup: Option<f64>,
    pub projected_speedup: Option<f64>,
    pub worst_layer_rel_l2: Option<f64>,
    pub min_layer_sqnr_db: Option<f64>,
}

/// Run scoped timing/operator profiling (`layer`, `partial`, or `full`) and optional
/// per-layer `.dubu-act` capture or drift comparison on a native engine target.
pub fn run_layer_bench_suite(
    native: &NativeEngineTarget,
    cfg: &LayerBenchConfig,
) -> Result<LayerBenchSuiteResult> {
    let loaded_n_layers = native.engine.loaded_n_layers();
    let original_n_layers = native.engine.original_n_layers();
    let layer_specs = native.engine.layer_specs();
    let selected_layers = cfg.layer_selection.resolve(loaded_n_layers)?;

    if cfg.batch_sizes.is_empty() {
        bail!("batch_sizes must not be empty");
    }
    if cfg.kv_positions.is_empty() {
        bail!("kv_positions must not be empty");
    }
    if cfg.iters == 0 {
        bail!("layer benchmark iterations (--layer-iters) must be >= 1");
    }

    let max_ctx = native.engine.max_context_len();
    let max_batch = native.engine.max_batch();
    for &b in &cfg.batch_sizes {
        if b == 0 || b > max_batch {
            bail!(
                "requested batch_size {} is out of engine bounds 1..={}",
                b,
                max_batch
            );
        }
        for &kv_pos in &cfg.kv_positions {
            let Some(limit_pos) = kv_pos.checked_add(b) else {
                bail!("requested kv_pos ({kv_pos}) + batch_size ({b}) overflows usize");
            };
            if limit_pos > max_ctx {
                bail!(
                    "requested kv_pos ({}) + batch_size ({}) = {} exceeds engine max_context_len ({})",
                    kv_pos,
                    b,
                    limit_pos,
                    max_ctx
                );
            }
        }
    }

    let default_embed_head = !matches!(cfg.scope, EvalScope::Layer);
    let run_embed = cfg.include_embed.unwrap_or(default_embed_head);
    let run_lm_head = cfg.include_lm_head.unwrap_or(default_embed_head);
    let peak_bw_gbs = native.engine.profile().estimated_bandwidth_gbs;
    let vocab_size = native.engine.tokenizer.vocab_size().max(1);

    let layer_groups: Vec<(String, Vec<usize>)> = match cfg.scope {
        EvalScope::Layer => selected_layers
            .iter()
            .map(|&idx| ("layer".to_owned(), vec![idx]))
            .collect(),
        EvalScope::Partial => vec![("partial".to_owned(), selected_layers.clone())],
        EvalScope::Full => {
            let mode = if loaded_n_layers < original_n_layers
                || selected_layers.len() < original_n_layers
            {
                "partial".to_owned()
            } else {
                "full".to_owned()
            };
            vec![(mode, selected_layers.clone())]
        }
    };

    let mut cells = Vec::new();
    for (mode, target_layers) in &layer_groups {
        for &batch_size in &cfg.batch_sizes {
            let tokens: Vec<u32> = (0..batch_size)
                .map(|i| ((i + 1) % vocab_size) as u32)
                .collect();
            for &kv_pos in &cfg.kv_positions {
                let fast_opts = ScopedForwardOptions {
                    layer_indices: Some(target_layers.clone()),
                    run_embed,
                    run_lm_head,
                    sync_profile: false,
                    capture_layer_hidden: false,
                    capture_embed_hidden: false,
                    capture_module_io: false,
                };
                let (samples, base_profile) = native.engine.bench_scoped_forward(
                    &tokens,
                    kv_pos,
                    &fast_opts,
                    cfg.warmup_iters,
                    cfg.iters,
                )?;
                let latency_ms = LatencySummary::from_samples(&samples);
                let p50_ms = latency_ms.p50;
                let tok_s = if p50_ms > 0.0 {
                    (batch_size as f64) * 1000.0 / p50_ms
                } else {
                    0.0
                };
                let active_bytes = base_profile.active_bytes;
                let effective_bandwidth_gbs = if p50_ms > 0.0 && active_bytes > 0 {
                    (active_bytes as f64) / (p50_ms / 1000.0) / 1e9
                } else {
                    0.0
                };
                let peak_bandwidth_pct = if peak_bw_gbs > 0.0 {
                    (effective_bandwidth_gbs / peak_bw_gbs) * 100.0
                } else {
                    0.0
                };

                let synced_profile = if cfg.sync_profile {
                    let prof_opts = ScopedForwardOptions {
                        layer_indices: Some(target_layers.clone()),
                        run_embed,
                        run_lm_head,
                        sync_profile: true,
                        capture_layer_hidden: false,
                        capture_embed_hidden: false,
                        capture_module_io: false,
                    };
                    let (_sync_samples, prof) = native
                        .engine
                        .bench_scoped_forward(&tokens, kv_pos, &prof_opts, 0, 1)?;
                    Some(prof)
                } else {
                    None
                };

                cells.push(LayerBenchCell {
                    mode: mode.clone(),
                    target_layers: target_layers.clone(),
                    batch_size,
                    kv_pos,
                    run_embed,
                    run_lm_head,
                    latency_ms,
                    tok_s: finite_or_zero(tok_s),
                    active_bytes,
                    effective_bandwidth_gbs: finite_or_zero(effective_bandwidth_gbs),
                    peak_bandwidth_pct: finite_or_zero(peak_bandwidth_pct),
                    total_kernel_launches: base_profile.total_kernel_launches,
                    synced_profile,
                });
            }
        }
    }

    let projected_full_model = compute_projected_full_model(
        cfg.scope,
        original_n_layers,
        &layer_specs,
        &cells,
        &cfg.batch_sizes,
        &cfg.kv_positions,
    );

    let mut saved_acts_path = None;
    if let Some(save_path) = &cfg.save_acts_path {
        let prompt_tokens = resolve_act_prompt_tokens(native, cfg.act_prompt_tokens.as_deref());
        snapshot_layer_activations(native, &prompt_tokens, &selected_layers, save_path)?;
        saved_acts_path = Some(save_path.display().to_string());
    }

    let mut layer_drift = Vec::new();
    let mut ref_acts_path_str = None;
    if let Some(ref_path) = &cfg.ref_acts_path {
        ref_acts_path_str = Some(ref_path.display().to_string());
        layer_drift = compare_against_ref_acts(native, ref_path, &selected_layers)?;
    }

    let worst_layer_rel_l2 = layer_drift
        .iter()
        .map(|d| d.rel_l2_error)
        .reduce(f64::max)
        .map(finite_or_zero);
    let min_layer_sqnr_db = layer_drift
        .iter()
        .map(|d| d.sqnr_db)
        .reduce(f64::min)
        .map(finite_or_zero);

    Ok(LayerBenchSuiteResult {
        scope: cfg.scope,
        original_n_layers,
        loaded_n_layers,
        selected_layers,
        layer_specs,
        cells,
        projected_full_model,
        layer_drift,
        ref_acts_path: ref_acts_path_str,
        saved_acts_path,
        worst_layer_rel_l2,
        min_layer_sqnr_db,
    })
}

/// Capture per-layer hidden states from a native model into a `.dubu-act` snapshot file.
pub fn snapshot_layer_activations(
    native: &NativeEngineTarget,
    prompt_tokens: &[u32],
    selected_layers: &[usize],
    output_path: &Path,
) -> Result<ActSnapshotHeader> {
    if prompt_tokens.is_empty() {
        bail!("prompt_tokens must not be empty for activation snapshot");
    }
    let loaded = native.engine.loaded_n_layers();
    let layer_indices = if selected_layers.is_empty() {
        (0..loaded).collect::<Vec<_>>()
    } else {
        selected_layers.to_vec()
    };
    let opts = ScopedForwardOptions {
        layer_indices: Some(layer_indices.clone()),
        run_embed: true,
        run_lm_head: false,
        sync_profile: false,
        capture_layer_hidden: true,
        capture_embed_hidden: false,
        capture_module_io: false,
    };
    let out = native
        .engine
        .capture_scoped_activations(prompt_tokens, &opts)?;
    let specs = native.engine.layer_specs();
    let kind_map: BTreeMap<usize, String> = specs
        .into_iter()
        .map(|s| (s.layer_idx, s.layer_kind))
        .collect();
    let prov = native.provenance(BTreeMap::new());
    let header = ActSnapshotHeader {
        version: crate::bench::acts::ACT_FORMAT_VERSION,
        model_id: prov.model_id,
        model_sha256: prov.model_sha256,
        hidden_dim: native.engine.model.config.hidden_size,
        prompt_tokens: prompt_tokens.to_vec(),
        layer_indices,
        records: Vec::new(),
    };
    let mut writer = ActSnapshotWriter::create(output_path, header)?;
    for (layer_idx, hidden) in out.layer_hidden {
        let kind = kind_map
            .get(&layer_idx)
            .cloned()
            .unwrap_or_else(|| "unknown".to_owned());
        writer.write_record(layer_idx, kind, &hidden)?;
    }
    writer.finish()
}

/// Compare candidate model layer activations against a reference `.dubu-act` snapshot.
pub fn compare_against_ref_acts(
    native: &NativeEngineTarget,
    ref_path: &Path,
    selected_layers: &[usize],
) -> Result<Vec<LayerDriftMetrics>> {
    let reader = ActSnapshotReader::open(ref_path)?;
    let prompt_tokens = reader.header.prompt_tokens.clone();
    if prompt_tokens.is_empty() {
        bail!(
            "reference activation snapshot {} has empty prompt_tokens",
            ref_path.display()
        );
    }
    let hidden_dim = native.engine.model.config.hidden_size;
    if reader.header.hidden_dim != hidden_dim {
        bail!(
            "hidden_dim mismatch: reference {} vs candidate {}",
            reader.header.hidden_dim,
            hidden_dim
        );
    }
    let loaded = native.engine.loaded_n_layers();
    let filter_set: Option<Vec<usize>> = if selected_layers.is_empty() {
        None
    } else {
        Some(selected_layers.to_vec())
    };
    let ref_records = reader.read_all()?;
    let mut compare_layers: Vec<usize> = ref_records
        .iter()
        .map(|(m, _)| m.layer_idx)
        .filter(|idx| *idx < loaded)
        .filter(|idx| filter_set.as_ref().is_none_or(|f| f.contains(idx)))
        .collect();
    compare_layers.sort_unstable();
    compare_layers.dedup();
    if compare_layers.is_empty() {
        bail!(
            "no overlapping layers between reference {} and candidate loaded_n_layers={}",
            ref_path.display(),
            loaded
        );
    }

    let opts = ScopedForwardOptions {
        layer_indices: Some(compare_layers.clone()),
        run_embed: true,
        run_lm_head: false,
        sync_profile: false,
        capture_layer_hidden: true,
        capture_embed_hidden: false,
        capture_module_io: false,
    };
    let cand_out = native
        .engine
        .capture_scoped_activations(&prompt_tokens, &opts)?;
    let cand_map: BTreeMap<usize, Vec<f32>> = cand_out.layer_hidden.into_iter().collect();

    let mut drift = Vec::new();
    for (meta, ref_vec) in ref_records {
        if !compare_layers.contains(&meta.layer_idx) {
            continue;
        }
        let Some(cand_vec) = cand_map.get(&meta.layer_idx) else {
            bail!(
                "candidate did not emit activations for layer {}",
                meta.layer_idx
            );
        };
        drift.push(compute_vector_drift(
            meta.layer_idx,
            meta.layer_kind,
            &ref_vec,
            cand_vec,
        )?);
    }
    Ok(drift)
}

pub fn resolve_act_prompt_tokens(
    native: &NativeEngineTarget,
    explicit: Option<&[u32]>,
) -> Vec<u32> {
    if let Some(toks) = explicit
        && !toks.is_empty()
    {
        return toks.to_vec();
    }
    let encoded = native.encode("The quick brown fox jumps over the lazy dog.");
    if !encoded.is_empty() {
        return encoded;
    }
    let vocab = native.engine.tokenizer.vocab_size().max(2);
    vec![1 % vocab as u32, 2 % vocab as u32, 3 % vocab as u32]
}

fn compute_projected_full_model(
    scope: EvalScope,
    original_n_layers: usize,
    layer_specs: &[LayerSpec],
    cells: &[LayerBenchCell],
    batch_sizes: &[usize],
    kv_positions: &[usize],
) -> Vec<ProjectedFullModel> {
    let mut out = Vec::new();
    if original_n_layers == 0 || cells.is_empty() {
        return out;
    }

    // Only project when not already benchmarking the complete original layer stack.
    let need_projection = match scope {
        EvalScope::Full => layer_specs.len() < original_n_layers,
        EvalScope::Partial | EvalScope::Layer => true,
    };
    if !need_projection {
        return out;
    }

    for &batch_size in batch_sizes {
        for &kv_pos in kv_positions {
            let matching: Vec<&LayerBenchCell> = cells
                .iter()
                .filter(|c| c.batch_size == batch_size && c.kv_pos == kv_pos)
                .collect();
            if matching.is_empty() {
                continue;
            }

            // If we have per-layer synced profiles, aggregate per layer_kind!
            let mut kind_sums: BTreeMap<String, (f64, usize)> = BTreeMap::new();
            let mut embed_sum = 0.0f64;
            let mut embed_cnt = 0usize;
            let mut head_sum = 0.0f64;
            let mut head_cnt = 0usize;
            let mut measured_layer_indices = Vec::new();

            for cell in &matching {
                if let Some(prof) = &cell.synced_profile {
                    if cell.run_embed && prof.embed_ms > 0.0 {
                        embed_sum += prof.embed_ms;
                        embed_cnt += 1;
                    }
                    if cell.run_lm_head && prof.lm_head_ms > 0.0 {
                        head_sum += prof.lm_head_ms;
                        head_cnt += 1;
                    }
                    for lb in &prof.layers {
                        let entry = kind_sums.entry(lb.layer_kind.clone()).or_insert((0.0, 0));
                        entry.0 += lb.total_ms;
                        entry.1 += 1;
                        measured_layer_indices.push(lb.layer_idx);
                    }
                }
            }
            measured_layer_indices.sort_unstable();
            measured_layer_indices.dedup();

            if !kind_sums.is_empty() {
                let avg_all_layers = {
                    let tot_ms: f64 = kind_sums.values().map(|v| v.0).sum();
                    let tot_cnt: usize = kind_sums.values().map(|v| v.1).sum();
                    if tot_cnt > 0 {
                        tot_ms / (tot_cnt as f64)
                    } else {
                        0.0
                    }
                };
                let embed_ms = if embed_cnt > 0 {
                    embed_sum / (embed_cnt as f64)
                } else {
                    0.0
                };
                let head_ms = if head_cnt > 0 {
                    head_sum / (head_cnt as f64)
                } else {
                    0.0
                };

                // Count layer kinds across full model if all layers were loaded, else scale loaded distribution.
                let mut layers_est_ms = 0.0f64;
                let method;
                if layer_specs.len() >= original_n_layers {
                    method = "per-layer-kind-exact".to_owned();
                    for spec in layer_specs.iter().take(original_n_layers) {
                        let kind_avg = kind_sums
                            .get(&spec.layer_kind)
                            .and_then(|&(s, c)| if c > 0 { Some(s / c as f64) } else { None })
                            .unwrap_or(avg_all_layers);
                        layers_est_ms += kind_avg;
                    }
                } else {
                    method = "per-layer-kind-scaled".to_owned();
                    let loaded_total: f64 = layer_specs
                        .iter()
                        .map(|spec| {
                            kind_sums
                                .get(&spec.layer_kind)
                                .and_then(|&(s, c)| if c > 0 { Some(s / c as f64) } else { None })
                                .unwrap_or(avg_all_layers)
                        })
                        .sum();
                    let loaded_cnt = layer_specs.len().max(1) as f64;
                    layers_est_ms = loaded_total * (original_n_layers as f64 / loaded_cnt);
                }

                let estimated_step_ms = finite_or_zero(embed_ms + layers_est_ms + head_ms);
                let estimated_tok_s = if estimated_step_ms > 0.0 {
                    finite_or_zero((batch_size as f64) * 1000.0 / estimated_step_ms)
                } else {
                    0.0
                };
                out.push(ProjectedFullModel {
                    original_n_layers,
                    measured_n_layers: measured_layer_indices.len(),
                    batch_size,
                    kv_pos,
                    estimated_step_ms,
                    estimated_tok_s,
                    method,
                });
            } else {
                // Uniform layer scale from pipelined p50
                let total_measured_ms: f64 = matching.iter().map(|c| c.latency_ms.p50).sum();
                let measured_layer_count: usize =
                    matching.iter().map(|c| c.target_layers.len()).sum();
                if measured_layer_count > 0 && total_measured_ms > 0.0 {
                    let per_layer_ms = total_measured_ms / (measured_layer_count as f64);
                    let estimated_step_ms =
                        finite_or_zero(per_layer_ms * (original_n_layers as f64));
                    let estimated_tok_s = if estimated_step_ms > 0.0 {
                        finite_or_zero((batch_size as f64) * 1000.0 / estimated_step_ms)
                    } else {
                        0.0
                    };
                    out.push(ProjectedFullModel {
                        original_n_layers,
                        measured_n_layers: measured_layer_count,
                        batch_size,
                        kv_pos,
                        estimated_step_ms,
                        estimated_tok_s,
                        method: "uniform-pipelined-p50".to_owned(),
                    });
                }
            }
        }
    }

    out
}

pub fn compare_layer_suites(
    baseline: &LayerBenchSuiteResult,
    candidate: &LayerBenchSuiteResult,
) -> LayerComparison {
    let mut cells = Vec::new();
    let mut speedups = Vec::new();
    let mut base_ops: BTreeMap<&'static str, f64> = BTreeMap::new();
    let mut cand_ops: BTreeMap<&'static str, f64> = BTreeMap::new();

    for base in &baseline.cells {
        let Some(cand) = candidate.cells.iter().find(|c| {
            c.mode == base.mode
                && c.target_layers == base.target_layers
                && c.batch_size == base.batch_size
                && c.kv_pos == base.kv_pos
        }) else {
            continue;
        };
        let speedup = if cand.latency_ms.p50 > 0.0 {
            base.latency_ms.p50 / cand.latency_ms.p50
        } else {
            0.0
        };
        if speedup > 0.0 && speedup.is_finite() {
            speedups.push(speedup);
        }
        cells.push(LayerCellDelta {
            mode: base.mode.clone(),
            target_layers: base.target_layers.clone(),
            batch_size: base.batch_size,
            kv_pos: base.kv_pos,
            base_p50_ms: finite_or_zero(base.latency_ms.p50),
            cand_p50_ms: finite_or_zero(cand.latency_ms.p50),
            speedup: finite_or_zero(speedup),
            base_tok_s: finite_or_zero(base.tok_s),
            cand_tok_s: finite_or_zero(cand.tok_s),
            base_bw_gbs: finite_or_zero(base.effective_bandwidth_gbs),
            cand_bw_gbs: finite_or_zero(cand.effective_bandwidth_gbs),
        });

        if let (Some(bp), Some(cp)) = (&base.synced_profile, &cand.synced_profile) {
            accumulate_ops(&mut base_ops, bp);
            accumulate_ops(&mut cand_ops, cp);
        }
    }

    let geomean_speedup = if !speedups.is_empty() {
        let log_sum: f64 = speedups.iter().map(|s| s.ln()).sum();
        Some(finite_or_zero((log_sum / (speedups.len() as f64)).exp()))
    } else {
        None
    };

    let operator_deltas = base_ops
        .into_iter()
        .filter_map(|(op, b_ms)| {
            let c_ms = *cand_ops.get(op)?;
            if b_ms <= 0.0 && c_ms <= 0.0 {
                return None;
            }
            let sp = if c_ms > 0.0 { b_ms / c_ms } else { 0.0 };
            Some(OperatorDelta {
                operator: op.to_owned(),
                base_ms: finite_or_zero(b_ms),
                cand_ms: finite_or_zero(c_ms),
                speedup: finite_or_zero(sp),
            })
        })
        .collect();

    let projected_speedup = baseline.projected_full_model.iter().find_map(|b| {
        candidate
            .projected_full_model
            .iter()
            .find(|c| {
                c.batch_size == b.batch_size
                    && c.kv_pos == b.kv_pos
                    && c.original_n_layers == b.original_n_layers
            })
            .filter(|c| c.estimated_step_ms > 0.0 && b.estimated_step_ms > 0.0)
            .map(|c| finite_or_zero(b.estimated_step_ms / c.estimated_step_ms))
    });

    LayerComparison {
        cells,
        operator_deltas,
        geomean_speedup,
        projected_speedup,
        worst_layer_rel_l2: candidate.worst_layer_rel_l2,
        min_layer_sqnr_db: candidate.min_layer_sqnr_db,
    }
}

fn accumulate_ops(map: &mut BTreeMap<&'static str, f64>, prof: &ScopedForwardProfile) {
    *map.entry("embed").or_insert(0.0) += prof.embed_ms;
    *map.entry("lm_head").or_insert(0.0) += prof.lm_head_ms;
    for l in &prof.layers {
        *map.entry("attn_norm_qkv").or_insert(0.0) += l.attn_norm_qkv_ms;
        *map.entry("rope_kv").or_insert(0.0) += l.rope_kv_ms;
        *map.entry("indexer").or_insert(0.0) += l.indexer_ms;
        *map.entry("attn").or_insert(0.0) += l.attn_ms;
        *map.entry("o_proj").or_insert(0.0) += l.o_proj_ms;
        *map.entry("ffn_norm").or_insert(0.0) += l.ffn_norm_ms;
        *map.entry("ffn_or_moe").or_insert(0.0) += l.ffn_or_moe_ms;
        *map.entry("comm").or_insert(0.0) += l.comm_ms;
        *map.entry("other").or_insert(0.0) += l.other_ms;
    }
}
