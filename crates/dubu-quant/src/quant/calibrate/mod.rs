//! Native pure-Rust auto-calibration profiler.
//!
//! Runs adaptive multi-domain forward passes via [`NativeEngineTarget`] / [`Engine`] to collect:
//! 1. Activation `imatrix` (`*.in_sum2` + MoE router `*.counts`) saved as a GGUF-compatible
//!    `imatrix.gguf` sidecar.
//! 2. RAM-safe block-32 Walsh-Hadamard rotated input Hessians (`DUBUHB32`,
//!    `block32_hessians.dubu-b32`) with `O(cols)` memory footprint even at `cols = 21504`, plus
//!    optional dense `DUBUHES1` Hessians (`hessians.dubu-hes`) for smaller layers (`cols <= 4096`).
//! 3. Fast per-tensor and per-layer KLD / Max-KLD perturbation probes against captured reference
//!    logits plus activation-based super-weight detection, saved as `sensitivity.json`
//!    ([`SensitivityProfile`]).

use std::collections::{BTreeMap, BTreeSet, HashMap};
use std::io::{Read, Write};
use std::path::{Path, PathBuf};
use std::sync::Arc;

use anyhow::{Context, Result, bail};

use dubu_bench::bench::corpora::{EvalCorpus, prepare_corpus_text, resolve_calibration_corpora};
use dubu_bench::bench::logits::compute_max_top1_lse;
use dubu_bench::bench::stats::percentile_sorted;
use dubu_bench::bench::target::NativeEngineTarget;
use dubu_core::core::budget::TensorKldMetrics;
use dubu_core::core::{
    DType, HessianArchive, HessianMatrix, TensorRole, WorkloadClass, classify_tensor_role,
    dequantize_row, dequantize_u2_i8_row, dequantize_u3_sliced_row, dequantize_uprog24_row,
    dequantize_uprog45_row, dequantize_uprog46_row, dequantize_uspq3_ldlq_row, f16_bits_to_f32,
    fwht_block32_inplace, quantize_q8_0_row, quantize_u2_i8_with_imatrix,
    quantize_u3_sliced_with_imatrix, quantize_uprog24_with_imatrix, quantize_uprog45_with_imatrix,
    quantize_uprog46_with_imatrix, quantize_uspq3_ldlq_with_imatrix,
};
use dubu_core::gguf::{GgmlType, GgufFile, GgufWriter};
use dubu_engine::engine::{Engine, EngineConfig};
use dubu_kernels::kernels::{BackendPreference, Device};
use dubu_kv::kv::{KvDType, PagedKvCache};
use dubu_models::models::{
    ExecutionScratch, ModelConfig, ScopedForwardOptions, ScopedForwardOutput,
};

use super::empirical::{SUPER_WEIGHT_PEAK_TO_RMS_THRESHOLD, SensitivityProfile};

/// Persistent median activation output peak-to-RMS threshold on output-side `module_io`
/// projections (`ffn_down`, `attn_output`, `ssm_out`, `linear_attn.out_proj`) for super-weight
/// detection. Evaluated on the per-tensor median across all captured tokens and capped to the
/// top `max(4, n_layers / 10)` projections so occasional single-token spikes cannot over-flag
/// dozens of layers and starve bulk FFN budget into 3-bit formats.
const SUPER_WEIGHT_MODULE_OUT_MEDIAN_PEAK_THRESHOLD: f64 = 36.0;

/// Default number of calibration chunks sampled across the built-in calibration domains.
pub const DEFAULT_CALIBRATE_CHUNKS: usize = 6;

/// Target number of KV-reused token positions captured per calibration chunk.
const TOKENS_PER_CHUNK_CAPTURE: usize = 32;

/// Maximum contiguous token length per calibration chunk.
const CALIBRATE_CHUNK_TOKENS: usize = 1024;

/// Number of logit anchor snapshots recorded per calibration chunk for Stage B KLD probing.
const ANCHORS_PER_CHUNK: usize = 4;

/// Number of top reference logits kept per probe point for fast exact first-order KLD evaluation.
const TOP_K_REF_LOGITS: usize = 64;

/// Maximum input dimension for full dense `cols x cols` rotated Hessian collection.
/// Wider layers still receive `Block32RotatedHessian` (`DUBUHB32`) and diagonal `imatrix`.
const MAX_DENSE_HESSIAN_COLS: usize = 4096;

/// Maximum sampled weight rows per tensor during fast quantization perturbation probing.
const PROBE_SAMPLE_ROWS: usize = 16;

/// Magic header for RAM-safe block-32 rotated Hessian archives (`block32_hessians.dubu-b32`).
mod block32_archive;
mod capture;
mod helpers;
mod probe;
#[cfg(test)]
mod tests;

pub use block32_archive::Block32HessianAccum;
pub use block32_archive::{
    BLOCK32_HESSIAN_MAGIC, BLOCK32_UPPER_ELEMS, Block32HessianArchive, Block32RotatedHessian,
};
use capture::*;
use helpers::*;
#[cfg(test)]
pub use probe::load_sampled_gguf_weights;
use probe::*;

/// Options controlling native auto-calibration (`--auto-calibrate`).
#[derive(Debug, Clone)]
pub struct CalibrationOptions {
    pub model_path: PathBuf,
    pub out_dir: PathBuf,
    pub chunks: usize,
    pub custom_corpora: Vec<(String, PathBuf)>,
    pub workload: WorkloadClass,
    pub collect_hessians: bool,
}

impl Default for CalibrationOptions {
    fn default() -> Self {
        Self {
            model_path: PathBuf::new(),
            out_dir: PathBuf::from("calibration-out"),
            chunks: DEFAULT_CALIBRATE_CHUNKS,
            custom_corpora: Vec::new(),
            workload: WorkloadClass::General,
            collect_hessians: false,
        }
    }
}

/// Artifact paths and populated [`SensitivityProfile`] produced by [`run_auto_calibration`].
#[derive(Debug, Clone)]
pub struct CalibrationArtifacts {
    pub imatrix_path: Option<PathBuf>,
    pub hessian_path: Option<PathBuf>,
    pub block32_hessian_path: Option<PathBuf>,
    pub sensitivity_path: PathBuf,
    pub sensitivity: SensitivityProfile,
}

#[derive(Debug, Clone)]
pub(super) struct RefLogitAnchor {
    top_ids: Vec<usize>,
    top_logits: Vec<f64>,
    ref_probs: Vec<f64>,
    ref_log_probs: Vec<f64>,
    top1_slot: usize,
    logit_rms: f64,
}

#[derive(Debug, Clone)]
pub(super) struct ImatrixAccum {
    in_sum2: Vec<f64>,
    counts: Vec<f64>,
    cols: usize,
    n_experts: usize,
}

impl ImatrixAccum {
    fn new(cols: usize, n_experts: usize) -> Self {
        let n_exp = n_experts.max(1);
        Self {
            in_sum2: vec![0.0f64; n_exp * cols],
            counts: vec![0.0f64; n_exp],
            cols,
            n_experts: n_exp,
        }
    }

    fn add_dense(&mut self, x: &[f32]) {
        if x.len() != self.cols {
            return;
        }
        for (dst, &v) in self.in_sum2[..self.cols].iter_mut().zip(x.iter()) {
            let vf = v as f64;
            if vf.is_finite() {
                *dst += vf * vf;
            }
        }
        self.counts[0] += 1.0;
    }

    fn add_expert(&mut self, expert_idx: usize, weight: f64, x: &[f32]) {
        if expert_idx >= self.n_experts || x.len() != self.cols || weight <= 0.0 {
            return;
        }
        let off = expert_idx * self.cols;
        for (dst, &v) in self.in_sum2[off..off + self.cols].iter_mut().zip(x.iter()) {
            let vf = v as f64;
            if vf.is_finite() {
                *dst += weight * vf * vf;
            }
        }
        self.counts[expert_idx] += weight;
    }

    fn importance_f32(&self) -> Vec<f32> {
        let mut out = vec![0.0f32; self.cols];
        let mut total_count = 0.0f64;
        for e in 0..self.n_experts {
            let c = self.counts[e];
            if c <= 0.0 {
                continue;
            }
            total_count += c;
            let off = e * self.cols;
            for i in 0..self.cols {
                out[i] += self.in_sum2[off + i] as f32;
            }
        }
        let inv = if total_count > 0.0 {
            1.0 / (total_count as f32)
        } else {
            1.0
        };
        for v in &mut out {
            *v = if v.is_finite() {
                (*v * inv).max(0.0)
            } else {
                0.0
            };
        }
        sanitize_in_sum2_slice(&mut out);
        out
    }
}

/// Load a model on the active backend and execute the full auto-calibration pass.
pub fn run_auto_calibration(opts: &CalibrationOptions) -> Result<CalibrationArtifacts> {
    if !opts.model_path.exists() {
        bail!(
            "calibration model path does not exist: {}",
            opts.model_path.display()
        );
    }
    let dev = Device::init(BackendPreference::Auto)
        .context("failed to initialize compute device for auto-calibration")?;
    let engine_cfg_q8 = EngineConfig {
        max_context_len: 2048,
        kv_dtype: KvDType::Q8,
        ..EngineConfig::default()
    };
    let engine = match Engine::load(dev.clone(), &opts.model_path, engine_cfg_q8) {
        Ok(e) => Arc::new(e),
        Err(first_err) => {
            let engine_cfg_f16 = EngineConfig {
                max_context_len: 2048,
                kv_dtype: KvDType::F16,
                kv_dtype_explicit: true,
                ..EngineConfig::default()
            };
            Arc::new(
                Engine::load(dev, &opts.model_path, engine_cfg_f16).with_context(|| {
                    format!(
                        "failed to load model {} for auto-calibration (Q8 err: {first_err})",
                        opts.model_path.display()
                    )
                })?,
            )
        }
    };
    let label = opts
        .model_path
        .file_name()
        .and_then(|s| s.to_str())
        .unwrap_or("calib-model");
    let nat = NativeEngineTarget::new(
        engine,
        label,
        opts.model_path.clone(),
        true,
        "None",
        1,
        None,
        false,
    )?;
    run_auto_calibration_with_target(&nat, opts)
}

/// Run native auto-calibration against an already-loaded [`NativeEngineTarget`].
pub fn run_auto_calibration_with_target(
    nat: &NativeEngineTarget,
    opts: &CalibrationOptions,
) -> Result<CalibrationArtifacts> {
    std::fs::create_dir_all(&opts.out_dir).with_context(|| {
        format!(
            "failed to create calibration output directory {}",
            opts.out_dir.display()
        )
    })?;

    let corpora = resolve_calibration_corpora(&opts.custom_corpora)?;
    let n_chunks = if opts.chunks == 0 {
        DEFAULT_CALIBRATE_CHUNKS
    } else {
        opts.chunks.clamp(1, 32)
    };
    let probe_slices = build_calibration_probe_slices(nat, &corpora, n_chunks);
    if probe_slices.is_empty() {
        bail!("calibration corpora produced zero token slices");
    }

    let config = &nat.engine.model.config;
    let n_layers = nat.engine.loaded_n_layers();
    let gguf_opt = GgufFile::open(&opts.model_path).ok();
    let norm_weights = load_rms_norm_weights(gguf_opt.as_ref(), n_layers, config.hidden_size);
    let rms_eps = if config.rms_norm_eps > 0.0 {
        config.rms_norm_eps
    } else {
        1e-6
    };

    // Stage A: Capture multi-token residual hidden states, module I/O, MoE router counts,
    // block-32 rotated Hessians, and reference logits across chunks.
    let mut imatrix_accums: BTreeMap<String, ImatrixAccum> = BTreeMap::new();
    let mut block32_accums: BTreeMap<String, Block32HessianAccum> = BTreeMap::new();
    let mut hessian_samples: BTreeMap<String, (usize, Vec<f32>)> = BTreeMap::new();
    let mut module_samples: BTreeMap<String, Vec<(Vec<f32>, Vec<f32>)>> = BTreeMap::new();
    let mut layer_res_stats: BTreeMap<usize, (f64, f64, usize)> = BTreeMap::new();
    let mut final_hidden_norms: Vec<f64> = Vec::new();
    let mut ref_anchors: Vec<RefLogitAnchor> = Vec::new();
    let mut module_out_peaks: BTreeMap<String, Vec<f64>> = BTreeMap::new();
    let mut layer_hidden_samples: BTreeMap<usize, Vec<Vec<f32>>> = BTreeMap::new();

    let max_chunk_len = probe_slices.iter().map(Vec::len).max().unwrap_or(64);
    let mut local_kv_scratch = build_local_calib_kv_scratch(&nat.engine, max_chunk_len);
    let mut captured_steps = 0usize;

    for tokens in &probe_slices {
        let mut used_multitoken = false;
        if let Some((ref mut kv, ref mut scratch)) = local_kv_scratch {
            match capture_chunk_multitoken(
                &nat.engine,
                kv,
                scratch,
                tokens,
                TOKENS_PER_CHUNK_CAPTURE,
                ANCHORS_PER_CHUNK,
            ) {
                Ok(steps) if !steps.is_empty() => {
                    used_multitoken = true;
                    for (io, logits_opt) in steps {
                        captured_steps += 1;
                        ingest_capture_step(
                            io,
                            logits_opt.as_deref(),
                            config,
                            gguf_opt.as_ref(),
                            &norm_weights,
                            rms_eps,
                            opts.collect_hessians,
                            &mut imatrix_accums,
                            &mut block32_accums,
                            &mut hessian_samples,
                            &mut module_samples,
                            &mut layer_res_stats,
                            &mut final_hidden_norms,
                            &mut ref_anchors,
                            &mut module_out_peaks,
                            &mut layer_hidden_samples,
                        );
                    }
                }
                Ok(_) => {}
                Err(err) => {
                    tracing::warn!(
                        error = %err,
                        "multi-token KV-reused calibration capture fell back to single-step engine capture"
                    );
                }
            }
        }
        if !used_multitoken {
            let io = nat
                .engine
                .capture_heretic_io(tokens, true, true)
                .context("auto-calibration forward activation capture failed")?;
            let logits = nat
                .engine
                .eval_prompt_first_logits(tokens)
                .context("auto-calibration reference logit capture failed")?;
            captured_steps += 1;
            ingest_capture_step(
                io,
                Some(&logits),
                config,
                gguf_opt.as_ref(),
                &norm_weights,
                rms_eps,
                opts.collect_hessians,
                &mut imatrix_accums,
                &mut block32_accums,
                &mut hessian_samples,
                &mut module_samples,
                &mut layer_res_stats,
                &mut final_hidden_norms,
                &mut ref_anchors,
                &mut module_out_peaks,
                &mut layer_hidden_samples,
            );
        }
    }

    let max_super_weights = (n_layers / 10).max(4);
    let super_weights = select_persistent_super_weights(
        &module_out_peaks,
        SUPER_WEIGHT_MODULE_OUT_MEDIAN_PEAK_THRESHOLD,
        max_super_weights,
    );

    tracing::info!(
        chunks = probe_slices.len(),
        captured_steps,
        ref_anchors = ref_anchors.len(),
        block32_hessians = block32_accums.len(),
        persistent_super_weights = super_weights.len(),
        "completed Stage A multi-token calibration capture"
    );

    // Write GGUF-compatible imatrix.gguf (`*.in_sum2` + `*.counts`).
    let imatrix_path = if !imatrix_accums.is_empty() {
        let p = opts.out_dir.join("imatrix.gguf");
        write_imatrix_gguf(&p, &imatrix_accums)?;
        Some(p)
    } else {
        None
    };

    // Build & write RAM-safe `DUBUHB32` block-32 rotated Hessian archive (covers all widths,
    // including cols = 5376 and cols = 21504, in O(cols) memory).
    let block32_hessian_path = if opts.collect_hessians && !block32_accums.is_empty() {
        let mut archive = Block32HessianArchive::new();
        for (name, acc) in &block32_accums {
            if acc.token_count > 0.0 && acc.cols >= 32 && acc.cols.is_multiple_of(32) {
                archive.insert(name.clone(), acc.finalize_conditioned())?;
            }
        }
        if !archive.is_empty() {
            let p = opts.out_dir.join("block32_hessians.dubu-b32");
            archive.write_to(&p)?;
            Some(p)
        } else {
            None
        }
    } else {
        None
    };

    // Optionally build & write `DUBUHES1` dense rotated Hessian archive for narrower layers.
    let hessian_path = if opts.collect_hessians && !hessian_samples.is_empty() {
        let mut archive = HessianArchive::new();
        for (name, (cols, flat_x)) in &hessian_samples {
            let n_tok = flat_x.len() / (*cols).max(1);
            if n_tok == 0 {
                continue;
            }
            let mut h = HessianMatrix::zeros(*cols);
            h.accumulate_activations(flat_x, n_tok)?;
            let h_rot = h.rotate_fwht32()?;
            archive.insert(name.clone(), &h_rot, true)?;
        }
        if !archive.is_empty() {
            let p = opts.out_dir.join("hessians.dubu-hes");
            archive.write_to(&p)?;
            Some(p)
        } else {
            None
        }
    } else {
        None
    };

    // Stage B: Fast KLD + Max-KLD perturbation probe against captured reference logits.
    let lm_head_rows = extract_lm_head_topk_rows(gguf_opt.as_ref(), &ref_anchors, config);
    let sensitivity = run_kld_perturbation_probe(
        nat,
        gguf_opt.as_ref(),
        config,
        n_layers,
        opts.workload,
        &imatrix_accums,
        &module_samples,
        &layer_hidden_samples,
        &layer_res_stats,
        &final_hidden_norms,
        &ref_anchors,
        lm_head_rows.as_ref(),
        super_weights,
    )?;

    let sensitivity_path = opts.out_dir.join("sensitivity.json");
    sensitivity.save_json(&sensitivity_path)?;

    Ok(CalibrationArtifacts {
        imatrix_path,
        hessian_path,
        block32_hessian_path,
        sensitivity_path,
        sensitivity,
    })
}
