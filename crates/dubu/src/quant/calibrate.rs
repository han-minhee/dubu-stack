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

use crate::bench::corpora::{EvalCorpus, prepare_corpus_text, resolve_calibration_corpora};
use crate::bench::logits::compute_max_top1_lse;
use crate::bench::stats::percentile_sorted;
use crate::bench::target::NativeEngineTarget;
use crate::core::budget::TensorKldMetrics;
use crate::core::{
    DType, HessianArchive, HessianMatrix, TensorRole, WorkloadClass, classify_tensor_role,
    dequantize_row, dequantize_u2_i8_row, dequantize_u3_sliced_row, dequantize_uprog24_row,
    dequantize_uprog45_row, dequantize_uprog46_row, dequantize_uspq3_ldlq_row, f16_bits_to_f32,
    fwht_block32_inplace, quantize_q8_0_row, quantize_u2_i8_with_imatrix,
    quantize_u3_sliced_with_imatrix, quantize_uprog24_with_imatrix, quantize_uprog45_with_imatrix,
    quantize_uprog46_with_imatrix, quantize_uspq3_ldlq_with_imatrix,
};
use crate::engine::{Engine, EngineConfig};
use crate::gguf::{GgmlType, GgufFile, GgufWriter};
use crate::kernels::{BackendPreference, Device};
use crate::kv::{KvDType, PagedKvCache};
use crate::models::{ExecutionScratch, ModelConfig, ScopedForwardOptions, ScopedForwardOutput};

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
pub const BLOCK32_HESSIAN_MAGIC: &[u8; 8] = b"DUBUHB32";

/// Number of upper-triangular entries in a symmetric `32 x 32` matrix (`32 * 33 / 2`).
pub const BLOCK32_UPPER_ELEMS: usize = 528;

/// Conditioned block-diagonal `32 x 32` FWHT-rotated input Hessian for a linear projection.
///
/// Stores `cols / 32` independent symmetric `32 x 32` upper-triangular blocks in `f32`
/// (`528` floats = `2112` bytes per block): only `355 KiB` for `cols = 5376` and `1.42 MiB` for
/// `cols = 21504`, vs `1.8–3.7 GiB` for a dense `cols x cols` matrix.
#[derive(Debug, Clone)]
pub struct Block32RotatedHessian {
    pub cols: usize,
    pub token_count: f32,
    /// Packed upper-triangular `32 x 32` symmetric blocks (`(cols / 32) * 528` entries).
    pub upper_blocks: Vec<f32>,
}

impl Block32RotatedHessian {
    pub fn n_blocks(&self) -> usize {
        self.cols / 32
    }

    pub fn byte_len(&self) -> usize {
        self.upper_blocks.len() * std::mem::size_of::<f32>()
    }

    /// Expand block `b` into a dense row-major `32 x 32` symmetric matrix.
    pub fn expand_block_f32(&self, b: usize) -> [f32; 1024] {
        let mut out = [0.0f32; 1024];
        let src = &self.upper_blocks[b * BLOCK32_UPPER_ELEMS..(b + 1) * BLOCK32_UPPER_ELEMS];
        let mut idx = 0usize;
        for i in 0..32 {
            for j in i..32 {
                let v = src[idx];
                out[i * 32 + j] = v;
                out[j * 32 + i] = v;
                idx += 1;
            }
        }
        out
    }

    /// Slice a column-sharded sub-range `[col_start .. col_start + shard_cols]` (both multiples of 32).
    pub fn slice_col_blocks(&self, col_start: usize, shard_cols: usize) -> Option<Self> {
        if !col_start.is_multiple_of(32)
            || !shard_cols.is_multiple_of(32)
            || col_start + shard_cols > self.cols
        {
            return None;
        }
        let b0 = col_start / 32;
        let nb = shard_cols / 32;
        let off = b0 * BLOCK32_UPPER_ELEMS;
        let len = nb * BLOCK32_UPPER_ELEMS;
        Some(Self {
            cols: shard_cols,
            token_count: self.token_count,
            upper_blocks: self.upper_blocks[off..off + len].to_vec(),
        })
    }
}

/// On-disk & in-memory archive of conditioned [`Block32RotatedHessian`] entries (`DUBUHB32`).
#[derive(Debug, Clone, Default)]
pub struct Block32HessianArchive {
    entries: BTreeMap<String, Block32RotatedHessian>,
}

impl Block32HessianArchive {
    pub fn new() -> Self {
        Self::default()
    }

    pub fn is_empty(&self) -> bool {
        self.entries.is_empty()
    }

    pub fn len(&self) -> usize {
        self.entries.len()
    }

    pub fn insert(&mut self, name: String, hessian: Block32RotatedHessian) -> Result<()> {
        if hessian.cols == 0
            || !hessian.cols.is_multiple_of(32)
            || hessian.upper_blocks.len() != (hessian.cols / 32) * BLOCK32_UPPER_ELEMS
        {
            bail!(
                "invalid Block32RotatedHessian shape for {name}: cols={}, upper_len={}",
                hessian.cols,
                hessian.upper_blocks.len()
            );
        }
        self.entries.insert(name, hessian);
        Ok(())
    }

    /// Resolve a block-32 rotated Hessian for tensor `name` with input dimension `cols`.
    ///
    /// Checks exact name (`name` / base without `.weight`), then shared pre-projection norm keys
    /// (`blk.{l}.attn_in` for `attn_q/k/v/qkv`, `blk.{l}.ffn_in` for `ffn_gate/up`).
    pub fn get_for_tensor(&self, name: &str, cols: usize) -> Option<&Block32RotatedHessian> {
        let base = normalize_base_name(name);
        if let Some(h) = self
            .entries
            .get(name)
            .or_else(|| self.entries.get(&base))
            .filter(|h| h.cols == cols)
        {
            return Some(h);
        }
        let layer_idx = parse_layer_idx(&base)?;
        let shared_key = if base.ends_with(".attn_q")
            || base.ends_with(".attn_k")
            || base.ends_with(".attn_v")
            || base.ends_with(".attn_qkv")
        {
            format!("blk.{layer_idx}.attn_in")
        } else if base.ends_with(".ffn_gate")
            || base.ends_with(".ffn_up")
            || base.ends_with(".ffn_gate_exps")
            || base.ends_with(".ffn_up_exps")
            || base.ends_with(".ffn_gate_up_exps")
        {
            format!("blk.{layer_idx}.ffn_in")
        } else {
            return None;
        };
        self.entries.get(&shared_key).filter(|h| h.cols == cols)
    }

    pub fn write_to(&self, path: &Path) -> Result<()> {
        let mut f = std::fs::File::create(path).with_context(|| {
            format!(
                "failed to create block-32 Hessian archive {}",
                path.display()
            )
        })?;
        f.write_all(BLOCK32_HESSIAN_MAGIC)?;
        f.write_all(&1u32.to_le_bytes())?;
        f.write_all(&(self.entries.len() as u32).to_le_bytes())?;
        for (name, h) in &self.entries {
            let nb = name.as_bytes();
            f.write_all(&(nb.len() as u32).to_le_bytes())?;
            f.write_all(nb)?;
            f.write_all(&(h.cols as u32).to_le_bytes())?;
            f.write_all(&h.token_count.to_le_bytes())?;
            f.write_all(bytemuck::cast_slice(&h.upper_blocks))?;
        }
        Ok(())
    }

    pub fn load(path: &Path) -> Result<Self> {
        let mut f = std::fs::File::open(path).with_context(|| {
            format!("failed to open block-32 Hessian archive {}", path.display())
        })?;
        let mut magic = [0u8; 8];
        f.read_exact(&mut magic)?;
        if &magic != BLOCK32_HESSIAN_MAGIC {
            bail!("invalid block-32 Hessian magic in {}", path.display());
        }
        let mut u32_buf = [0u8; 4];
        f.read_exact(&mut u32_buf)?;
        let version = u32::from_le_bytes(u32_buf);
        if version != 1 {
            bail!(
                "unsupported block-32 Hessian archive version {version} in {}",
                path.display()
            );
        }
        f.read_exact(&mut u32_buf)?;
        let count = u32::from_le_bytes(u32_buf) as usize;
        let mut entries = BTreeMap::new();
        for _ in 0..count {
            f.read_exact(&mut u32_buf)?;
            let name_len = u32::from_le_bytes(u32_buf) as usize;
            let mut name_bytes = vec![0u8; name_len];
            f.read_exact(&mut name_bytes)?;
            let name = String::from_utf8(name_bytes)
                .context("invalid UTF-8 tensor name in block-32 Hessian archive")?;
            f.read_exact(&mut u32_buf)?;
            let cols = u32::from_le_bytes(u32_buf) as usize;
            if cols == 0 || !cols.is_multiple_of(32) {
                bail!("invalid cols {cols} for {name} in {}", path.display());
            }
            f.read_exact(&mut u32_buf)?;
            let token_count = f32::from_le_bytes(u32_buf);
            let n_floats = (cols / 32) * BLOCK32_UPPER_ELEMS;
            let mut raw = vec![0u8; n_floats * 4];
            f.read_exact(&mut raw)?;
            let upper_blocks: Vec<f32> = raw
                .chunks_exact(4)
                .map(|c| f32::from_le_bytes([c[0], c[1], c[2], c[3]]))
                .collect();
            entries.insert(
                name,
                Block32RotatedHessian {
                    cols,
                    token_count,
                    upper_blocks,
                },
            );
        }
        Ok(Self { entries })
    }

    /// Return true if `path` starts with [`BLOCK32_HESSIAN_MAGIC`].
    pub fn has_magic(path: &Path) -> bool {
        let Ok(mut f) = std::fs::File::open(path) else {
            return false;
        };
        let mut magic = [0u8; 8];
        f.read_exact(&mut magic).is_ok() && &magic == BLOCK32_HESSIAN_MAGIC
    }
}

/// Online `f64` accumulator for block-diagonal `32 x 32` FWHT-rotated covariances.
#[derive(Debug, Clone)]
pub(crate) struct Block32HessianAccum {
    cols: usize,
    token_count: f64,
    upper_sum: Vec<f64>,
}

impl Block32HessianAccum {
    pub(crate) fn new(cols: usize) -> Self {
        let n_blocks = cols / 32;
        Self {
            cols,
            token_count: 0.0,
            upper_sum: vec![0.0f64; n_blocks * BLOCK32_UPPER_ELEMS],
        }
    }

    /// Rotate `x` per 32-element block via `FWHT_32` and accumulate `z_b * z_b^T`.
    pub(crate) fn accumulate_vector_spatial(&mut self, x: &[f32]) {
        if x.len() != self.cols || !self.cols.is_multiple_of(32) {
            return;
        }
        let n_blocks = self.cols / 32;
        let mut z = [0.0f32; 32];
        for b in 0..n_blocks {
            let src = &x[b * 32..(b + 1) * 32];
            for k in 0..32 {
                let v = src[k];
                z[k] = if v.is_finite() { v } else { 0.0 };
            }
            fwht_block32_inplace(&mut z);
            let dst = &mut self.upper_sum[b * BLOCK32_UPPER_ELEMS..(b + 1) * BLOCK32_UPPER_ELEMS];
            let mut idx = 0usize;
            for i in 0..32 {
                let zi = z[i] as f64;
                for &zj in &z[i..32] {
                    dst[idx] += zi * (zj as f64);
                    idx += 1;
                }
            }
        }
        self.token_count += 1.0;
    }

    /// Normalize, adaptively shrink toward identity for low sample counts, clamp diagonal
    /// ratios via PSD-preserving congruence to `[0.1, 32.0]`, and apply a small ridge `+0.02 I`.
    pub(crate) fn finalize_conditioned(&self) -> Block32RotatedHessian {
        let n_blocks = self.cols / 32;
        let mut upper_blocks = vec![0.0f32; n_blocks * BLOCK32_UPPER_ELEMS];
        let n_tok = self.token_count.max(1.0);
        // Smoothly shrink toward I_32 when sample count is small relative to block size 32,
        // preserving sharp off-diagonal covariance once multi-token counts reach ~128-192+.
        let shrink = (12.0 / (n_tok + 12.0)).clamp(0.03, 0.92);

        for b in 0..n_blocks {
            let src = &self.upper_sum[b * BLOCK32_UPPER_ELEMS..(b + 1) * BLOCK32_UPPER_ELEMS];
            let dst = &mut upper_blocks[b * BLOCK32_UPPER_ELEMS..(b + 1) * BLOCK32_UPPER_ELEMS];

            let mut mat = [0.0f64; 1024];
            let mut idx = 0usize;
            let mut trace = 0.0f64;
            for i in 0..32 {
                for j in i..32 {
                    let v = src[idx] / n_tok;
                    let vf = if v.is_finite() { v } else { 0.0 };
                    mat[i * 32 + j] = vf;
                    mat[j * 32 + i] = vf;
                    if i == j {
                        trace += vf.max(0.0);
                    }
                    idx += 1;
                }
            }

            let mean_diag = trace / 32.0;
            if !mean_diag.is_finite() || mean_diag <= 1e-12 {
                // Degenerate zero block -> isotropic identity.
                let mut w = 0usize;
                for i in 0..32 {
                    for j in i..32 {
                        dst[w] = if i == j { 1.0 } else { 0.0 };
                        w += 1;
                    }
                }
                continue;
            }

            // Rescale to unit mean diagonal and apply sample-count-adaptive shrinkage toward I_32.
            let inv_mean = 1.0 / mean_diag;
            for i in 0..32 {
                for j in 0..32 {
                    let scaled = mat[i * 32 + j] * inv_mean;
                    mat[i * 32 + j] = (1.0 - shrink) * scaled + if i == j { shrink } else { 0.0 };
                }
            }

            // PSD-preserving diagonal congruence clamping diagonal entries into [0.1, 32.0].
            let mut scale_diag = [1.0f64; 32];
            for i in 0..32 {
                let d = mat[i * 32 + i].max(1e-6);
                let d_clamped = d.clamp(0.1, 32.0);
                scale_diag[i] = (d_clamped / d).sqrt();
            }

            let mut w = 0usize;
            for i in 0..32 {
                for j in i..32 {
                    let mut val = mat[i * 32 + j] * scale_diag[i] * scale_diag[j];
                    if i == j {
                        val += 0.01;
                    }
                    dst[w] = if val.is_finite() { val as f32 } else { 0.0 };
                    w += 1;
                }
            }
        }

        Block32RotatedHessian {
            cols: self.cols,
            token_count: self.token_count as f32,
            upper_blocks,
        }
    }
}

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
struct RefLogitAnchor {
    top_ids: Vec<usize>,
    top_logits: Vec<f64>,
    ref_probs: Vec<f64>,
    ref_log_probs: Vec<f64>,
    top1_slot: usize,
    logit_rms: f64,
}

#[derive(Debug, Clone)]
struct ImatrixAccum {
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

fn build_local_calib_kv_scratch(
    engine: &Engine,
    max_seq_len: usize,
) -> Option<(PagedKvCache, ExecutionScratch)> {
    if engine.model.dist.is_some() {
        return None;
    }
    let ctx_len = max_seq_len.max(64);
    let kv_cfg = engine
        .model
        .config
        .kv_cache_config_dist(&engine.dev.profile, ctx_len, KvDType::Q8, None)
        .or_else(|_| {
            engine.model.config.kv_cache_config_dist(
                &engine.dev.profile,
                ctx_len,
                KvDType::F16,
                None,
            )
        })
        .ok()?;
    let kv = PagedKvCache::new(&engine.dev, kv_cfg).ok()?;
    let step_batch = 32usize.min(ctx_len).max(1);
    let scratch = ExecutionScratch::new(&engine.dev, &engine.model.config, step_batch);
    Some((kv, scratch))
}

/// Walk `tokens` incrementally while reusing a single KV sequence, capturing post-layer hidden
/// states and modifiable `module_io` at `max_steps` evenly-spaced positions and running the LM
/// head directly on `max_anchors` anchor positions (avoiding redundant prompt prefills).
fn capture_chunk_multitoken(
    engine: &Engine,
    kv: &mut PagedKvCache,
    scratch: &mut ExecutionScratch,
    tokens: &[u32],
    max_steps: usize,
    max_anchors: usize,
) -> Result<Vec<(ScopedForwardOutput, Option<Vec<f32>>)>> {
    if tokens.is_empty() {
        return Ok(Vec::new());
    }
    let n_tok = tokens.len();
    let n_steps = n_tok.min(max_steps.max(1));
    let mut boundaries = Vec::with_capacity(n_steps);
    let mut prev_b = 0usize;
    for s in 0..n_steps {
        let mut b = ((s + 1) * n_tok).div_ceil(n_steps).min(n_tok);
        if b <= prev_b {
            b = (prev_b + 1).min(n_tok);
        }
        if b > prev_b {
            boundaries.push(b);
            prev_b = b;
        }
        if prev_b == n_tok {
            break;
        }
    }
    let actual_steps = boundaries.len();
    let n_anchors = actual_steps.min(max_anchors.max(1));
    let mut anchor_steps = vec![false; actual_steps];
    for a in 0..n_anchors {
        let idx = ((a + 1) * actual_steps) / n_anchors;
        anchor_steps[idx.saturating_sub(1).min(actual_steps - 1)] = true;
    }
    anchor_steps[actual_steps - 1] = true;

    let vocab_size = engine.model.config.vocab_size;
    let step_batch = scratch.max_batch.max(1);
    let mut seq = kv.new_sequence(&engine.dev);
    let res = (|| -> Result<Vec<(ScopedForwardOutput, Option<Vec<f32>>)>> {
        kv.ensure_capacity(&engine.dev, &mut seq, n_tok)?;
        let mut out = Vec::with_capacity(actual_steps);
        let mut pos = 0usize;
        for (step_idx, &end) in boundaries.iter().enumerate() {
            while end.saturating_sub(pos) > step_batch {
                let mid = pos + step_batch;
                engine.model.forward_tokens_gpu_with_lora(
                    &tokens[pos..mid],
                    kv,
                    &mut seq,
                    pos,
                    scratch,
                    false,
                    None,
                )?;
                pos = mid;
            }
            let is_anchor = anchor_steps[step_idx];
            let opts = ScopedForwardOptions {
                layer_indices: None,
                run_embed: true,
                run_lm_head: is_anchor,
                sync_profile: false,
                capture_layer_hidden: true,
                capture_embed_hidden: true,
                capture_module_io: true,
            };
            let io = engine.model.forward_scoped(
                &tokens[pos..end],
                kv,
                &mut seq,
                pos,
                scratch,
                &opts,
            )?;
            pos = end;
            let logits_opt = if is_anchor {
                let mut logits = engine.model.read_logits(scratch)?;
                if vocab_size > 0 && logits.len() > vocab_size {
                    logits.truncate(vocab_size);
                }
                Some(logits)
            } else {
                None
            };
            out.push((io, logits_opt));
        }
        Ok(out)
    })();
    kv.free_sequence(&mut seq);
    res
}

#[allow(clippy::too_many_arguments)]
fn ingest_capture_step(
    io: ScopedForwardOutput,
    logits_opt: Option<&[f32]>,
    config: &ModelConfig,
    gguf_opt: Option<&GgufFile>,
    norm_weights: &HashMap<String, Vec<f32>>,
    rms_eps: f32,
    collect_hessians: bool,
    imatrix_accums: &mut BTreeMap<String, ImatrixAccum>,
    block32_accums: &mut BTreeMap<String, Block32HessianAccum>,
    hessian_samples: &mut BTreeMap<String, (usize, Vec<f32>)>,
    module_samples: &mut BTreeMap<String, Vec<(Vec<f32>, Vec<f32>)>>,
    layer_res_stats: &mut BTreeMap<usize, (f64, f64, usize)>,
    final_hidden_norms: &mut Vec<f64>,
    ref_anchors: &mut Vec<RefLogitAnchor>,
    module_out_peaks: &mut BTreeMap<String, Vec<f64>>,
    layer_hidden_samples: &mut BTreeMap<usize, Vec<Vec<f32>>>,
) {
    let is_anchor = logits_opt.is_some();
    if let Some(logits) = logits_opt {
        ref_anchors.push(build_ref_anchor(logits, TOP_K_REF_LOGITS));
    }

    // Track layer-to-layer residual delta magnitude & peak-to-RMS outlier spikes.
    let mut prev_hidden = io.embed_hidden.as_deref();
    let mut last_hidden_norm = 1.0f64;
    for (layer_idx, hidden) in &io.layer_hidden {
        let h_norm = l2_norm_f32(hidden);
        last_hidden_norm = h_norm.max(1e-6);
        let layer_input = prev_hidden
            .filter(|p| p.len() == hidden.len())
            .or(Some(hidden.as_slice()));
        if let Some(prev) = prev_hidden
            && prev.len() == hidden.len()
        {
            let (delta_norm, delta_peak_rms) = delta_norm_and_peak_rms(prev, hidden);
            let entry = layer_res_stats.entry(*layer_idx).or_insert((0.0, 0.0, 0));
            entry.0 += delta_norm;
            entry.1 = entry.1.max(delta_peak_rms);
            entry.2 += 1;
        }
        if let Some(h_in) = layer_input {
            // Record post-RMSNorm input variance & block-32 rotated Hessians for layer entry
            // projections (attn_q/k/v, ffn_gate/up). Falls back to `hidden` on layer 0 for
            // architectures that do not populate `embed_hidden`.
            record_layer_input_imatrix(
                imatrix_accums,
                if collect_hessians {
                    Some(block32_accums)
                } else {
                    None
                },
                *layer_idx,
                h_in,
                config,
                gguf_opt,
                norm_weights,
                rms_eps,
            );
            if is_anchor {
                layer_hidden_samples
                    .entry(*layer_idx)
                    .or_default()
                    .push(h_in.to_vec());
            }
        }
        prev_hidden = Some(hidden.as_slice());
    }
    if is_anchor {
        final_hidden_norms.push(last_hidden_norm);
    }

    // Record LM head (`output`) imatrix & block-32 rotated Hessian from post-output_norm hidden.
    if let Some(final_h) = prev_hidden {
        let normed_final = apply_rms_norm(
            final_h,
            norm_weights.get("output_norm.weight").map(Vec::as_slice),
            rms_eps,
        );
        let entry = imatrix_accums
            .entry("output".to_owned())
            .or_insert_with(|| ImatrixAccum::new(normed_final.len(), 1));
        entry.add_dense(&normed_final);
        if collect_hessians && !normed_final.is_empty() && normed_final.len().is_multiple_of(32) {
            let h_acc = block32_accums
                .entry("output".to_owned())
                .or_insert_with(|| Block32HessianAccum::new(normed_final.len()));
            h_acc.accumulate_vector_spatial(&normed_final);
        }
    }

    // Record exact captured module_io `(x_in, y_out)` for modifiable linear targets
    // (`attn_output`, `ffn_down`, `ssm_out`, etc.).
    for (target_name, x_in, y_out) in io.module_io {
        let base = normalize_base_name(&target_name);
        let entry = imatrix_accums
            .entry(base.clone())
            .or_insert_with(|| ImatrixAccum::new(x_in.len(), 1));
        entry.add_dense(&x_in);

        let y_peak_rms = peak_to_rms_f32(&y_out);
        if is_super_weight_candidate_name(&target_name) && y_peak_rms.is_finite() {
            module_out_peaks
                .entry(target_name.clone())
                .or_default()
                .push(y_peak_rms);
        }

        if collect_hessians && !x_in.is_empty() && x_in.len().is_multiple_of(32) {
            let b32 = block32_accums
                .entry(base.clone())
                .or_insert_with(|| Block32HessianAccum::new(x_in.len()));
            b32.accumulate_vector_spatial(&x_in);

            if x_in.len() <= MAX_DENSE_HESSIAN_COLS {
                let hs = hessian_samples
                    .entry(target_name.clone())
                    .or_insert_with(|| (x_in.len(), Vec::new()));
                if hs.0 == x_in.len() {
                    hs.1.extend_from_slice(&x_in);
                }
            }
        }

        if is_anchor {
            module_samples
                .entry(target_name)
                .or_default()
                .push((x_in, y_out));
        }
    }
}

/// Select persistent activation super-weight projections whose per-token median output
/// peak-to-RMS exceeds `median_threshold`, capped to the strongest `max_count` tensors so rare
/// single-token spikes cannot over-flag dozens of layers and starve bulk FFN budget.
fn select_persistent_super_weights(
    module_out_peaks: &BTreeMap<String, Vec<f64>>,
    median_threshold: f64,
    max_count: usize,
) -> BTreeSet<String> {
    if max_count == 0 {
        return BTreeSet::new();
    }
    let mut ranked: Vec<(f64, &String)> = Vec::new();
    for (name, peaks) in module_out_peaks {
        if peaks.is_empty() {
            continue;
        }
        let mut sorted: Vec<f64> = peaks.iter().copied().filter(|v| v.is_finite()).collect();
        if sorted.is_empty() {
            continue;
        }
        sorted.sort_by(f64::total_cmp);
        let median = sorted[sorted.len() / 2];
        if median >= median_threshold {
            ranked.push((median, name));
        }
    }
    ranked.sort_by(|a, b| b.0.total_cmp(&a.0).then_with(|| a.1.cmp(b.1)));
    ranked
        .into_iter()
        .take(max_count)
        .map(|(_, name)| name.clone())
        .collect()
}

fn build_calibration_probe_slices(
    nat: &NativeEngineTarget,
    corpora: &[EvalCorpus],
    n_chunks: usize,
) -> Vec<Vec<u32>> {
    let max_ctx = nat.engine.max_context_len().max(16);
    let chunk_size = max_ctx.clamp(16, CALIBRATE_CHUNK_TOKENS);
    let mut encoded_domains: Vec<Vec<u32>> = Vec::new();
    for corpus in corpora {
        let prepared = prepare_corpus_text(corpus, |msgs| nat.format_chat(msgs));
        let ids = nat.encode(&prepared);
        if ids.len() >= 4 {
            encoded_domains.push(ids);
        }
    }
    if encoded_domains.is_empty() {
        return Vec::new();
    }

    // Round-robin across all domains so every chunk count (2, 6, 12, ...) stays domain-balanced.
    let stride = (chunk_size / 2).max(8);
    let mut cursors = vec![0usize; encoded_domains.len()];
    let mut exhausted = vec![false; encoded_domains.len()];
    let mut slices = Vec::with_capacity(n_chunks);
    while slices.len() < n_chunks && exhausted.iter().any(|&e| !e) {
        for (d_idx, ids) in encoded_domains.iter().enumerate() {
            if slices.len() >= n_chunks {
                break;
            }
            if exhausted[d_idx] {
                continue;
            }
            let start = cursors[d_idx];
            let end = (start + chunk_size).min(ids.len());
            if end.saturating_sub(start) >= 4 {
                slices.push(ids[start..end].to_vec());
            }
            if end == ids.len() {
                exhausted[d_idx] = true;
            } else {
                cursors[d_idx] = start + stride;
            }
        }
    }
    slices
}

fn build_ref_anchor(logits: &[f32], top_k: usize) -> RefLogitAnchor {
    let (max_l, _, lse) = compute_max_top1_lse(logits);
    let log_norm = (max_l as f64) + (lse as f64);
    let k = top_k.min(logits.len()).max(1);

    let mut pairs: Vec<(usize, f64)> = logits
        .iter()
        .enumerate()
        .map(|(i, &v)| (i, if v.is_finite() { v as f64 } else { -1e9 }))
        .collect();
    if k < pairs.len() {
        pairs.select_nth_unstable_by(k, |a, b| b.1.total_cmp(&a.1));
        pairs.truncate(k);
    }
    pairs.sort_by(|a, b| b.1.total_cmp(&a.1));

    let mut top_ids = Vec::with_capacity(k);
    let mut top_logits = Vec::with_capacity(k);
    let mut ref_log_probs = Vec::with_capacity(k);
    let mut ref_probs = Vec::with_capacity(k);
    let mut prob_sum = 0.0f64;
    for &(id, val) in &pairs {
        let lp = (val - log_norm).max(-45.0);
        let p = lp.exp();
        top_ids.push(id);
        top_logits.push(val);
        ref_log_probs.push(lp);
        ref_probs.push(p);
        prob_sum += p;
    }
    if prob_sum > 0.0 {
        let inv = 1.0 / prob_sum;
        for (p, lp) in ref_probs.iter_mut().zip(ref_log_probs.iter_mut()) {
            *p *= inv;
            *lp = (*p).max(1e-18).ln();
        }
    }

    let mut sq_sum = 0.0f64;
    let mut n_fin = 0usize;
    for &v in logits {
        if v.is_finite() {
            let vf = v as f64;
            sq_sum += vf * vf;
            n_fin += 1;
        }
    }
    let logit_rms = (sq_sum / n_fin.max(1) as f64).sqrt().max(1e-3);

    RefLogitAnchor {
        top_ids,
        top_logits,
        ref_probs,
        ref_log_probs,
        top1_slot: 0,
        logit_rms,
    }
}

fn load_rms_norm_weights(
    gguf_opt: Option<&GgufFile>,
    n_layers: usize,
    hidden_size: usize,
) -> HashMap<String, Vec<f32>> {
    let mut out = HashMap::new();
    let Some(gguf) = gguf_opt else {
        return out;
    };
    let mut names = Vec::with_capacity(n_layers * 2 + 1);
    names.push("output_norm.weight".to_owned());
    for l in 0..n_layers {
        names.push(format!("blk.{l}.attn_norm.weight"));
        names.push(format!("blk.{l}.ffn_norm.weight"));
    }
    for name in names {
        if let Ok(info) = gguf.tensor_info(&name)
            && info.dims.len() == 1
            && info.dims[0] == hidden_size
            && let Ok(src_dt) = info.ggml_type.to_dtype()
            && let Ok(raw) = gguf.tensor_bytes(&name)
        {
            let mut w = vec![0.0f32; hidden_size];
            if dequantize_row(src_dt, raw, &mut w).is_ok() {
                out.insert(name, w);
            }
        }
    }
    out
}

fn apply_rms_norm(x: &[f32], weight: Option<&[f32]>, eps: f32) -> Vec<f32> {
    if x.is_empty() {
        return Vec::new();
    }
    let mut sq = 0.0f64;
    for &v in x {
        let vf = v as f64;
        if vf.is_finite() {
            sq += vf * vf;
        }
    }
    let mean_sq = sq / (x.len() as f64);
    let inv_rms = 1.0 / (mean_sq + (eps as f64).max(1e-12)).sqrt();
    let mut out = Vec::with_capacity(x.len());
    for (i, &v) in x.iter().enumerate() {
        let w = weight
            .and_then(|ws| ws.get(i).copied())
            .filter(|wf| wf.is_finite())
            .unwrap_or(1.0);
        let val = (v as f64) * inv_rms * (w as f64);
        out.push(if val.is_finite() { val as f32 } else { 0.0 });
    }
    out
}

/// Clamp extreme per-channel `in_sum2` outliers to `[0.05 * median, 64.0 * median]` so short
/// calibration runs never produce singular `10^8` diagonal ratios in block-32 FWHT Hessians.
fn sanitize_in_sum2_slice(slice: &mut [f32]) {
    let mut pos: Vec<f32> = slice
        .iter()
        .copied()
        .filter(|v| v.is_finite() && *v > 0.0)
        .collect();
    if pos.is_empty() {
        return;
    }
    pos.sort_by(f32::total_cmp);
    let median = pos[pos.len() / 2];
    if !median.is_finite() || median <= 0.0 {
        return;
    }
    let lo = median * 0.05;
    let hi = median * 64.0;
    for v in slice.iter_mut() {
        if !v.is_finite() || *v <= 0.0 {
            *v = lo;
        } else {
            *v = v.clamp(lo, hi);
        }
    }
}

#[allow(clippy::too_many_arguments)]
fn record_layer_input_imatrix(
    accums: &mut BTreeMap<String, ImatrixAccum>,
    mut block32_accums: Option<&mut BTreeMap<String, Block32HessianAccum>>,
    layer_idx: usize,
    h_in: &[f32],
    config: &ModelConfig,
    gguf_opt: Option<&GgufFile>,
    norm_weights: &HashMap<String, Vec<f32>>,
    rms_eps: f32,
) {
    let cols = h_in.len();
    let attn_norm_key = format!("blk.{layer_idx}.attn_norm.weight");
    let ffn_norm_key = format!("blk.{layer_idx}.ffn_norm.weight");
    let h_attn = apply_rms_norm(
        h_in,
        norm_weights.get(&attn_norm_key).map(Vec::as_slice),
        rms_eps,
    );
    let h_ffn = apply_rms_norm(
        h_in,
        norm_weights.get(&ffn_norm_key).map(Vec::as_slice),
        rms_eps,
    );

    if let Some(b32) = block32_accums.as_deref_mut()
        && cols >= 32
        && cols.is_multiple_of(32)
    {
        b32.entry(format!("blk.{layer_idx}.attn_in"))
            .or_insert_with(|| Block32HessianAccum::new(cols))
            .accumulate_vector_spatial(&h_attn);
        b32.entry(format!("blk.{layer_idx}.ffn_in"))
            .or_insert_with(|| Block32HessianAccum::new(cols))
            .accumulate_vector_spatial(&h_ffn);
    }

    for suffix in ["attn_q", "attn_k", "attn_v"] {
        let key = format!("blk.{layer_idx}.{suffix}");
        let entry = accums
            .entry(key)
            .or_insert_with(|| ImatrixAccum::new(cols, 1));
        entry.add_dense(&h_attn);
    }
    for suffix in ["ffn_gate", "ffn_up"] {
        let key = format!("blk.{layer_idx}.{suffix}");
        let entry = accums
            .entry(key)
            .or_insert_with(|| ImatrixAccum::new(cols, 1));
        entry.add_dense(&h_ffn);
    }

    // For MoE architectures, accumulate routed per-expert counts & weighted activation variance.
    let n_experts = config.n_experts;
    if n_experts > 1 {
        let top_k = config.n_experts_used.clamp(1, n_experts);
        let active_routes = compute_moe_router_topk(gguf_opt, layer_idx, &h_ffn, n_experts, top_k);
        for suffix in ["ffn_gate_exps", "ffn_up_exps"] {
            let key = format!("blk.{layer_idx}.{suffix}");
            let entry = accums
                .entry(key)
                .or_insert_with(|| ImatrixAccum::new(cols, n_experts));
            for &(exp_idx, prob) in &active_routes {
                entry.add_expert(exp_idx, prob, &h_ffn);
            }
        }
    }
}

fn compute_moe_router_topk(
    gguf_opt: Option<&GgufFile>,
    layer_idx: usize,
    h_in: &[f32],
    n_experts: usize,
    top_k: usize,
) -> Vec<(usize, f64)> {
    let gate_name = format!("blk.{layer_idx}.ffn_gate_inp.weight");
    if let Some(gguf) = gguf_opt
        && let Ok(info) = gguf.tensor_info(&gate_name)
        && info.dims.len() == 2
        && info.dims[0] == h_in.len()
        && info.dims[1] == n_experts
        && let Ok(src_dt) = info.ggml_type.to_dtype()
        && let Ok(rb) = src_dt.row_bytes(h_in.len())
        && let Ok(raw) = gguf.tensor_bytes(&gate_name)
    {
        let mut row = vec![0.0f32; h_in.len()];
        let mut scores = Vec::with_capacity(n_experts);
        for e in 0..n_experts {
            if dequantize_row(src_dt, &raw[e * rb..(e + 1) * rb], &mut row).is_ok() {
                let dot: f64 = row
                    .iter()
                    .zip(h_in.iter())
                    .map(|(&w, &x)| (w as f64) * (x as f64))
                    .sum();
                scores.push((e, dot));
            }
        }
        if scores.len() == n_experts {
            let max_s = scores
                .iter()
                .map(|&(_, s)| s)
                .fold(f64::NEG_INFINITY, f64::max);
            let mut exps: Vec<(usize, f64)> = scores
                .into_iter()
                .map(|(e, s)| (e, (s - max_s).exp()))
                .collect();
            let sum: f64 = exps.iter().map(|&(_, v)| v).sum();
            if sum > 0.0 {
                for (_, v) in &mut exps {
                    *v /= sum;
                }
            }
            exps.sort_by(|a, b| b.1.total_cmp(&a.1));
            exps.truncate(top_k);
            return exps;
        }
    }

    // Fallback when gate weights are not in a GGUF file: uniform fractional routing across experts.
    let w = (top_k as f64) / (n_experts.max(1) as f64);
    (0..n_experts).map(|e| (e, w)).collect()
}

/// Write accumulated activation `in_sum2` and `counts` into a GGUF v3 imatrix file
/// loadable via [`crate::gguf::ImatrixFile::load`].
fn write_imatrix_gguf(path: &Path, accums: &BTreeMap<String, ImatrixAccum>) -> Result<()> {
    let mut buffers: Vec<(String, Vec<usize>, Vec<u8>)> = Vec::with_capacity(accums.len() * 2);
    for (base, acc) in accums {
        if acc.cols == 0 || acc.counts.is_empty() {
            continue;
        }
        let mut sum2_f32: Vec<f32> = acc.in_sum2.iter().map(|&v| v as f32).collect();
        for e in 0..acc.n_experts {
            let off = e * acc.cols;
            sanitize_in_sum2_slice(&mut sum2_f32[off..off + acc.cols]);
        }
        let counts_f32: Vec<f32> = acc.counts.iter().map(|&v| v.max(1e-6) as f32).collect();

        let sum2_dims = if acc.n_experts > 1 {
            vec![acc.cols, acc.n_experts]
        } else {
            vec![acc.cols]
        };
        let counts_dims = vec![acc.n_experts];

        let mut sum2_bytes = Vec::with_capacity(sum2_f32.len() * 4);
        for v in sum2_f32 {
            sum2_bytes.extend_from_slice(&v.to_le_bytes());
        }
        let mut counts_bytes = Vec::with_capacity(counts_f32.len() * 4);
        for v in counts_f32 {
            counts_bytes.extend_from_slice(&v.to_le_bytes());
        }
        buffers.push((format!("{base}.in_sum2"), sum2_dims, sum2_bytes));
        buffers.push((format!("{base}.counts"), counts_dims, counts_bytes));
    }

    let mut writer = GgufWriter::new();
    writer.add_str("general.type", "imatrix");
    writer.add_str("general.architecture", "dubu-imatrix");
    writer.add_u32("imatrix.version", 1);
    for (name, dims, data) in &buffers {
        writer.add_tensor(name.clone(), dims.clone(), GgmlType::F32, data);
    }
    writer
        .write_to(path)
        .with_context(|| format!("failed to write imatrix GGUF {}", path.display()))?;
    Ok(())
}

/// Extract the union of top-K LM head rows referenced across all calibration anchors so we can
/// project hidden-state quantization error `Δh` directly into logit space in microseconds.
fn extract_lm_head_topk_rows(
    gguf_opt: Option<&GgufFile>,
    anchors: &[RefLogitAnchor],
    config: &ModelConfig,
) -> Option<HashMap<usize, Vec<f32>>> {
    let gguf = gguf_opt?;
    let head_name = if gguf.tensors.contains_key("output.weight") {
        "output.weight"
    } else if gguf.tensors.contains_key("token_embd.weight") {
        "token_embd.weight"
    } else {
        return None;
    };
    let info = gguf.tensor_info(head_name).ok()?;
    if info.dims.len() != 2 || info.dims[0] != config.hidden_size {
        return None;
    }
    let cols = info.dims[0];
    let rows = info.dims[1];
    let src_dt = info.ggml_type.to_dtype().ok()?;
    let rb = src_dt.row_bytes(cols).ok()?;
    let raw = gguf.tensor_bytes(head_name).ok()?;

    let mut needed = BTreeSet::new();
    for a in anchors {
        for &id in &a.top_ids {
            if id < rows {
                needed.insert(id);
            }
        }
    }
    let mut out = HashMap::with_capacity(needed.len());
    for id in needed {
        let mut buf = vec![0.0f32; cols];
        if dequantize_row(src_dt, &raw[id * rb..(id + 1) * rb], &mut buf).is_ok() {
            out.insert(id, buf);
        }
    }
    (!out.is_empty()).then_some(out)
}

#[allow(clippy::too_many_arguments)]
fn run_kld_perturbation_probe(
    nat: &NativeEngineTarget,
    gguf_opt: Option<&GgufFile>,
    config: &ModelConfig,
    n_layers: usize,
    workload: WorkloadClass,
    imatrix_accums: &BTreeMap<String, ImatrixAccum>,
    module_samples: &BTreeMap<String, Vec<(Vec<f32>, Vec<f32>)>>,
    layer_hidden_samples: &BTreeMap<usize, Vec<Vec<f32>>>,
    layer_res_stats: &BTreeMap<usize, (f64, f64, usize)>,
    final_hidden_norms: &[f64],
    ref_anchors: &[RefLogitAnchor],
    lm_head_rows: Option<&HashMap<usize, Vec<f32>>>,
    mut super_weights: BTreeSet<String>,
) -> Result<SensitivityProfile> {
    let mut profile = SensitivityProfile::default();
    let n_dense_lead = config.frontier.n_layer_dense_lead;
    let workload_scale = if workload.is_precision_sensitive() {
        1.15
    } else {
        1.0
    };

    // Collect candidate tensor names from captured module_io + GGUF 2D/3D layer tensors.
    let mut tensor_names: BTreeSet<String> = module_samples.keys().cloned().collect();
    if let Some(gguf) = gguf_opt {
        for (name, info) in &gguf.tensors {
            let layer_idx = parse_layer_idx(name);
            if layer_idx.is_some_and(|l| l >= n_layers) {
                continue;
            }
            if info.dims.len() == 2 && info.dims[0].is_multiple_of(32) {
                tensor_names.insert(name.clone());
            } else if info.dims.len() == 3
                && name.ends_with("_exps.weight")
                && info.dims[0].is_multiple_of(32)
            {
                if name.contains("ffn_gate_up_exps") {
                    tensor_names.insert(name.replace("ffn_gate_up_exps", "ffn_gate_exps"));
                    tensor_names.insert(name.replace("ffn_gate_up_exps", "ffn_up_exps"));
                } else {
                    tensor_names.insert(name.clone());
                }
            }
        }
    } else {
        for l in 0..n_layers {
            for s in [
                "attn_q.weight",
                "attn_k.weight",
                "attn_v.weight",
                "attn_output.weight",
                "ffn_gate.weight",
                "ffn_up.weight",
                "ffn_down.weight",
            ] {
                tensor_names.insert(format!("blk.{l}.{s}"));
            }
        }
    }

    let mean_final_norm = if final_hidden_norms.is_empty() {
        1.0
    } else {
        (final_hidden_norms.iter().sum::<f64>() / final_hidden_norms.len() as f64).max(1e-4)
    };

    let mut raw_tensor_scores: BTreeMap<String, f64> = BTreeMap::new();
    let mut layer_score_lists: BTreeMap<usize, Vec<f64>> = BTreeMap::new();

    for name in &tensor_names {
        let layer_idx = parse_layer_idx(name);
        let role = classify_tensor_role(name, layer_idx, n_layers, n_dense_lead);
        let is_moe = name.contains("_exps.");
        let cands = probe_candidate_dtypes(role, is_moe);
        if cands.is_empty() {
            continue;
        }

        let base = normalize_base_name(name);
        let imp = imatrix_accums.get(&base).map(ImatrixAccum::importance_f32);

        // Compute layer residual amplification factor from captured forward activations.
        let layer_delta_ratio = layer_idx
            .and_then(|l| layer_res_stats.get(&l))
            .map(|&(sum_delta, _max_peak, cnt)| {
                let avg_delta = sum_delta / cnt.max(1) as f64;
                (avg_delta / mean_final_norm).clamp(0.05, 4.0)
            })
            .unwrap_or(0.35);

        // Sample weight rows from GGUF or Heretic target when available to measure exact distortion
        // and output-side weight peak-to-RMS super-weight signature.
        let sampled_weights = load_sampled_weights(nat, gguf_opt, name, PROBE_SAMPLE_ROWS);
        if is_super_weight_candidate_name(name)
            && let Some((_, _, ref w_sample)) = sampled_weights
        {
            let w_peak = peak_to_rms_f32(w_sample);
            if w_peak >= SUPER_WEIGHT_PEAK_TO_RMS_THRESHOLD {
                super_weights.insert(name.clone());
            }
        }

        let is_sw = super_weights.contains(name);
        let role_gain = role_logit_gain(role, is_sw) * workload_scale;
        let mod_io = module_samples.get(name);
        let lay_h = layer_idx.and_then(|l| layer_hidden_samples.get(&l));
        let probe_gain = 0.20 * layer_delta_ratio * role_gain;
        let probe_dirs = build_tensor_probe_directions(
            ref_anchors,
            lm_head_rows,
            mod_io.map(Vec::as_slice),
            lay_h.map(Vec::as_slice),
            config.hidden_size,
        );

        let mut dt_kld_map = HashMap::with_capacity(cands.len());
        let mut dt_dist_map = HashMap::with_capacity(cands.len());

        for &dt in cands {
            let rel_dist = if let Some((rows_s, cols_s, ref w_sample)) = sampled_weights {
                if dt == DType::DQ3X && cols_s > 65535 {
                    continue;
                }
                let imp_slice = imp.as_deref().filter(|v| v.len() == cols_s);
                measure_weight_distortion(w_sample, rows_s, cols_s, dt, imp_slice)?
            } else {
                fallback_dtype_distortion(dt)
            };
            dt_dist_map.insert(dt, rel_dist);

            let metrics =
                compute_perturbed_kld_metrics(ref_anchors, &probe_dirs, rel_dist, probe_gain);
            dt_kld_map.insert(dt, metrics);
        }

        // Use DQ4 (or lowest-precision evaluated candidate) composite KLD as tensor sensitivity score.
        let ref_kld_score = dt_kld_map
            .get(&DType::DQ4)
            .or_else(|| dt_kld_map.values().next())
            .map(|m| m.kld_mean + 0.25 * m.kld_p99 + 0.10 * m.kld_max)
            .unwrap_or(0.0);
        if ref_kld_score > 0.0 {
            raw_tensor_scores.insert(name.clone(), ref_kld_score);
            if let Some(l) = layer_idx {
                layer_score_lists.entry(l).or_default().push(ref_kld_score);
            }
        }
        if !dt_dist_map.is_empty() {
            profile
                .empirical_distortions
                .insert(name.clone(), dt_dist_map);
        }
        if !dt_kld_map.is_empty() {
            profile.empirical_kld.insert(name.clone(), dt_kld_map);
        }
    }

    // Normalize tensor_kld_sensitivity and layer_kld_sensitivity around median (= 1.0), clamped >= 0.5.
    if !raw_tensor_scores.is_empty() {
        let mut vals: Vec<f64> = raw_tensor_scores.values().copied().collect();
        vals.sort_by(f64::total_cmp);
        let median = vals[vals.len() / 2].max(1e-9);
        for (name, score) in &raw_tensor_scores {
            let mult = (score / median).clamp(0.5, 64.0);
            profile.tensor_kld_sensitivity.insert(name.clone(), mult);
        }
    }
    if !layer_score_lists.is_empty() {
        let mut layer_avgs: BTreeMap<usize, f64> = BTreeMap::new();
        for (l, scores) in &layer_score_lists {
            let avg = scores.iter().sum::<f64>() / scores.len().max(1) as f64;
            layer_avgs.insert(*l, avg);
        }
        let mut vals: Vec<f64> = layer_avgs.values().copied().collect();
        vals.sort_by(f64::total_cmp);
        let median = vals[vals.len() / 2].max(1e-9);
        for (l, avg) in layer_avgs {
            let mult = (avg / median).clamp(0.5, 64.0);
            profile.layer_kld_sensitivity.insert(l, mult);
        }
    }

    profile.merge_super_weights(super_weights);
    Ok(profile)
}

#[derive(Debug, Clone)]
struct ProbeDirection {
    /// Zero-mean, unit-RMS direction in top-K logit space (fixed across dtypes so KLD is
    /// strictly monotonic with `rel_dist`).
    unit_dir: Vec<f64>,
    /// Normalized activation energy ratio (`||act_t|| / mean(||act||)`, clamped to `[0.5, 3.0]`),
    /// ensuring `module_io` (e.g. un-normalized GeGLU intermediates) and non-`module_io` tensors
    /// share the exact same physical KLD scale.
    energy_ratio: f64,
}

fn build_tensor_probe_directions(
    anchors: &[RefLogitAnchor],
    lm_head_rows: Option<&HashMap<usize, Vec<f32>>>,
    module_io: Option<&[(Vec<f32>, Vec<f32>)]>,
    layer_hidden: Option<&[Vec<f32>]>,
    hidden_size: usize,
) -> Vec<ProbeDirection> {
    // Compute normalized per-token activation energy ratios (mean = 1.0) so un-normalized
    // GeGLU/SwiGLU intermediates never create 1,000x scale mismatches vs post-RMSNorm tensors.
    let raw_norms: Vec<f64> = (0..anchors.len())
        .map(|t| {
            if let Some(s) = module_io.and_then(|v| v.get(t)) {
                l2_norm_f32(&s.1).max(1e-6)
            } else if let Some(h) = layer_hidden.and_then(|v| v.get(t)) {
                l2_norm_f32(h).max(1e-6)
            } else {
                1.0
            }
        })
        .collect();
    let mean_norm = if raw_norms.is_empty() {
        1.0
    } else {
        (raw_norms.iter().sum::<f64>() / raw_norms.len() as f64).max(1e-6)
    };

    let mut dirs = Vec::with_capacity(anchors.len());
    for (t, anchor) in anchors.iter().enumerate() {
        let k = anchor.top_ids.len();
        let energy_ratio = (raw_norms[t] / mean_norm).clamp(0.5, 3.0);
        if k == 0 {
            dirs.push(ProbeDirection {
                unit_dir: Vec::new(),
                energy_ratio,
            });
            continue;
        }

        let mut dir = vec![0.0f64; k];
        let mut used_lm = false;
        if let Some(lm_rows) = lm_head_rows
            && hidden_size > 0
        {
            // Prefer the residual-space vector (`y_out` when `out_dim == hidden_size`, else
            // `layer_hidden[t]`) to orient the top-K logit perturbation along real LM-head rows.
            let h_opt = module_io
                .and_then(|v| v.get(t).map(|(_, y)| y.as_slice()))
                .filter(|y| y.len() == hidden_size)
                .or_else(|| {
                    layer_hidden
                        .and_then(|v| v.get(t).map(Vec::as_slice))
                        .filter(|h| h.len() == hidden_size)
                });
            if let Some(h_vec) = h_opt {
                let mut any_row = false;
                for (slot, &tok_id) in anchor.top_ids.iter().enumerate() {
                    if let Some(w_lm) = lm_rows.get(&tok_id)
                        && w_lm.len() == hidden_size
                    {
                        any_row = true;
                        let mut dot = 0.0f64;
                        for c in 0..hidden_size {
                            dot += (w_lm[c] as f64) * (h_vec[c] as f64);
                        }
                        dir[slot] = dot;
                    }
                }
                if any_row {
                    used_lm = normalize_zero_mean_unit_rms(&mut dir);
                }
            }
        }

        if !used_lm {
            for (slot, d) in dir.iter_mut().enumerate() {
                let phase = (((t * 31 + slot * 17) & 3) as f64) - 1.5;
                *d = phase / 1.118_033_988_7;
            }
            let _ = normalize_zero_mean_unit_rms(&mut dir);
        }

        dirs.push(ProbeDirection {
            unit_dir: dir,
            energy_ratio,
        });
    }
    dirs
}

fn normalize_zero_mean_unit_rms(v: &mut [f64]) -> bool {
    if v.is_empty() {
        return false;
    }
    let n = v.len() as f64;
    let mean = v.iter().sum::<f64>() / n;
    let mut sq = 0.0f64;
    for x in v.iter_mut() {
        *x -= mean;
        sq += (*x) * (*x);
    }
    let rms = (sq / n).sqrt();
    if !rms.is_finite() || rms <= 1e-12 {
        return false;
    }
    let inv = 1.0 / rms;
    for x in v.iter_mut() {
        *x *= inv;
    }
    true
}

fn compute_perturbed_kld_metrics(
    anchors: &[RefLogitAnchor],
    probe_dirs: &[ProbeDirection],
    rel_dist: f64,
    gain: f64,
) -> TensorKldMetrics {
    if anchors.is_empty() || rel_dist <= 0.0 || gain <= 0.0 {
        return TensorKldMetrics::default();
    }

    let mut step_klds = Vec::with_capacity(anchors.len());
    let mut flips = 0usize;
    let base_amp = rel_dist.max(0.0).sqrt() * gain;

    for (t, anchor) in anchors.iter().enumerate() {
        let k = anchor.top_ids.len();
        let Some(pdir) = probe_dirs.get(t) else {
            continue;
        };
        if k == 0 || pdir.unit_dir.len() != k {
            continue;
        }
        // Physical logit-space noise amplitude: strictly proportional to sqrt(rel_dist) along a
        // dtype-invariant unit-RMS direction `pdir.unit_dir`. Since KL(p_ref || softmax(z + s*u))
        // is convex with minimum 0 at s=0, kld_mean / kld_p99 / kld_max are mathematically
        // guaranteed non-decreasing in `rel_dist`.
        let sigma = base_amp * pdir.energy_ratio * anchor.logit_rms;
        let delta_z: Vec<f64> = pdir.unit_dir.iter().map(|&u| sigma * u).collect();

        let (kld, flipped) = exact_topk_kld_and_flip(anchor, &delta_z);
        step_klds.push(kld);
        if flipped {
            flips += 1;
        }
    }

    if step_klds.is_empty() {
        return TensorKldMetrics::default();
    }
    let n = step_klds.len() as f64;
    let kld_mean = step_klds.iter().sum::<f64>() / n;
    let mut sorted = step_klds;
    sorted.sort_by(f64::total_cmp);
    let kld_p99 = percentile_sorted(&sorted, 0.99);
    let kld_max = *sorted.last().unwrap_or(&0.0);
    let top1_flip_rate = (flips as f64) / n;

    TensorKldMetrics {
        kld_mean: kld_mean.max(0.0),
        kld_p99: kld_p99.max(0.0),
        kld_max: kld_max.max(0.0),
        top1_flip_rate: top1_flip_rate.clamp(0.0, 1.0),
    }
}

fn exact_topk_kld_and_flip(anchor: &RefLogitAnchor, delta_z: &[f64]) -> (f64, bool) {
    let k = anchor.top_logits.len();
    let mut cand_logits = Vec::with_capacity(k);
    let mut max_c = f64::NEG_INFINITY;
    let mut best_slot = 0usize;
    for i in 0..k {
        let v = anchor.top_logits[i] + delta_z[i];
        if v > max_c {
            max_c = v;
            best_slot = i;
        }
        cand_logits.push(v);
    }
    let sum_exp: f64 = cand_logits.iter().map(|&v| (v - max_c).exp()).sum();
    let log_norm = max_c + sum_exp.max(1e-30).ln();

    let mut kld = 0.0f64;
    for i in 0..k {
        let r_p = anchor.ref_probs[i];
        if r_p > 1e-18 {
            let c_lp = (cand_logits[i] - log_norm).max(-45.0);
            kld += r_p * (anchor.ref_log_probs[i] - c_lp);
        }
    }
    (kld.max(0.0), best_slot != anchor.top1_slot)
}

fn load_sampled_weights(
    nat: &NativeEngineTarget,
    gguf_opt: Option<&GgufFile>,
    name: &str,
    max_rows: usize,
) -> Option<(usize, usize, Vec<f32>)> {
    if let Some(gguf) = gguf_opt {
        if let Some(sampled) = load_sampled_gguf_weights(gguf, name, max_rows) {
            return Some(sampled);
        }
    }

    // Fallback for `.dubu` models: sample modifiable Heretic targets directly from the engine.
    if let Ok((rows, cols, full)) = nat.engine.dequantize_heretic_target(name)
        && rows >= 4
        && cols.is_multiple_of(32)
    {
        let idxs = pick_row_indices(rows, max_rows);
        if !idxs.is_empty() {
            let mut sample = vec![0.0f32; idxs.len() * cols];
            for (si, &ri) in idxs.iter().enumerate() {
                sample[si * cols..(si + 1) * cols]
                    .copy_from_slice(&full[ri * cols..(ri + 1) * cols]);
            }
            return Some((idxs.len(), cols, sample));
        }
    }
    None
}

/// Sample rows from a 2D linear or 3D MoE expert (`*_exps.weight`, including split halves of
/// fused `ffn_gate_up_exps.weight`) tensor inside a GGUF checkpoint.
pub(crate) fn load_sampled_gguf_weights(
    gguf: &GgufFile,
    name: &str,
    max_rows: usize,
) -> Option<(usize, usize, Vec<f32>)> {
    if let Ok(info) = gguf.tensor_info(name) {
        if info.dims.len() == 2 {
            let cols = info.dims[0];
            let rows = info.dims[1];
            if rows >= 4 && cols.is_multiple_of(32) {
                let idxs = pick_row_indices(rows, max_rows);
                if !idxs.is_empty()
                    && let Ok(src_dt) = info.ggml_type.to_dtype()
                    && let Ok(rb) = src_dt.row_bytes(cols)
                    && let Ok(raw) = gguf.tensor_bytes(name)
                {
                    let mut sample = vec![0.0f32; idxs.len() * cols];
                    for (si, &ri) in idxs.iter().enumerate() {
                        if dequantize_row(
                            src_dt,
                            &raw[ri * rb..(ri + 1) * rb],
                            &mut sample[si * cols..(si + 1) * cols],
                        )
                        .is_err()
                        {
                            return None;
                        }
                    }
                    return Some((idxs.len(), cols, sample));
                }
            }
            return None;
        }
        if info.dims.len() == 3 && name.ends_with("_exps.weight") {
            return sample_gguf_3d_experts(gguf, name, 0, info.dims[1], max_rows);
        }
    }

    // Handle virtual split names (`ffn_gate_exps.weight` / `ffn_up_exps.weight`) backed by a
    // fused 3D `ffn_gate_up_exps.weight` tensor.
    if name.contains("ffn_gate_exps.weight") || name.contains("ffn_up_exps.weight") {
        let is_up = name.contains("ffn_up_exps.weight");
        let fused_name = if is_up {
            name.replace("ffn_up_exps.weight", "ffn_gate_up_exps.weight")
        } else {
            name.replace("ffn_gate_exps.weight", "ffn_gate_up_exps.weight")
        };
        if let Ok(info) = gguf.tensor_info(&fused_name)
            && info.dims.len() == 3
            && info.dims[1] >= 8
        {
            let half = info.dims[1] / 2;
            let row_off = if is_up { half } else { 0 };
            return sample_gguf_3d_experts(gguf, &fused_name, row_off, half, max_rows);
        }
    }
    None
}

fn sample_gguf_3d_experts(
    gguf: &GgufFile,
    tensor_name: &str,
    row_off: usize,
    span_rows: usize,
    max_rows: usize,
) -> Option<(usize, usize, Vec<f32>)> {
    let info = gguf.tensor_info(tensor_name).ok()?;
    if info.dims.len() != 3 {
        return None;
    }
    let cols = info.dims[0];
    let erows = info.dims[1];
    let n_exp = info.dims[2];
    if span_rows < 4 || row_off + span_rows > erows || !cols.is_multiple_of(32) || n_exp == 0 {
        return None;
    }
    let src_dt = info.ggml_type.to_dtype().ok()?;
    let rb = src_dt.row_bytes(cols).ok()?;
    let raw = gguf.tensor_bytes(tensor_name).ok()?;
    let exp_bytes = erows * rb;

    let exp_scales: Option<Vec<f32>> = {
        let scale_name = tensor_name.replace(".weight", ".scale");
        if gguf.tensors.contains_key(&scale_name) {
            let sinfo = gguf.tensor_info(&scale_name).ok()?;
            let sdt = sinfo.ggml_type.to_dtype().ok()?;
            let sbytes = gguf.tensor_bytes(&scale_name).ok()?;
            let mut sv = vec![0.0f32; n_exp];
            dequantize_row(sdt, sbytes, &mut sv).ok()?;
            Some(sv)
        } else {
            None
        }
    };

    let sample_exps: Vec<usize> = if n_exp <= 4 {
        (0..n_exp).collect()
    } else {
        (0..4).map(|i| (i * (n_exp - 1)) / 3).collect()
    };
    let rows_per_exp = (max_rows / sample_exps.len().max(1)).max(4);
    let idxs = pick_row_indices(span_rows, rows_per_exp);
    if idxs.is_empty() {
        return None;
    }

    let total_rows = sample_exps.len() * idxs.len();
    let mut sample = vec![0.0f32; total_rows * cols];
    let mut dst_row = 0usize;
    for &e in &sample_exps {
        let eraw = &raw[e * exp_bytes..(e + 1) * exp_bytes];
        let scale = exp_scales.as_ref().map_or(1.0f32, |sv| sv[e]);
        for &ri in &idxs {
            let r_abs = row_off + ri;
            let dst = &mut sample[dst_row * cols..(dst_row + 1) * cols];
            dequantize_row(src_dt, &eraw[r_abs * rb..(r_abs + 1) * rb], dst).ok()?;
            if scale != 1.0 {
                for v in dst.iter_mut() {
                    *v *= scale;
                }
            }
            dst_row += 1;
        }
    }
    Some((total_rows, cols, sample))
}

fn measure_weight_distortion(
    sample: &[f32],
    rows: usize,
    cols: usize,
    dt: DType,
    imp: Option<&[f32]>,
) -> Result<f64> {
    let mut rec = vec![0.0f32; rows * cols];
    match dt {
        DType::Q8_0 => {
            for r in 0..rows {
                let q = quantize_q8_0_row(&sample[r * cols..(r + 1) * cols])?;
                dequant_q8_0_row(&q, &mut rec[r * cols..(r + 1) * cols]);
            }
        }
        DType::DQ2 => {
            let q = quantize_u2_i8_with_imatrix(sample, rows, cols, imp)?;
            for r in 0..rows {
                dequantize_u2_i8_row(&q, r, &mut rec[r * cols..(r + 1) * cols])?;
            }
        }
        DType::DQ3 => {
            let q = quantize_u3_sliced_with_imatrix(sample, rows, cols, imp)?;
            for r in 0..rows {
                dequantize_u3_sliced_row(&q, r, &mut rec[r * cols..(r + 1) * cols], false)?;
            }
        }
        DType::DQ3X => {
            let q = quantize_uspq3_ldlq_with_imatrix(sample, rows, cols, imp)?;
            for r in 0..rows {
                dequantize_uspq3_ldlq_row(&q, r, &mut rec[r * cols..(r + 1) * cols])?;
            }
        }
        DType::DQ4 => {
            let q = quantize_uprog24_with_imatrix(sample, rows, cols, imp)?;
            for r in 0..rows {
                dequantize_uprog24_row(&q, r, &mut rec[r * cols..(r + 1) * cols], false)?;
            }
        }
        DType::DQ5 => {
            let q = quantize_uprog45_with_imatrix(sample, rows, cols, imp)?;
            for r in 0..rows {
                dequantize_uprog45_row(&q, r, &mut rec[r * cols..(r + 1) * cols], false)?;
            }
        }
        DType::DQ6 => {
            let q = quantize_uprog46_with_imatrix(sample, rows, cols, imp)?;
            for r in 0..rows {
                dequantize_uprog46_row(&q, r, &mut rec[r * cols..(r + 1) * cols], 6)?;
            }
        }
        _ => return Ok(fallback_dtype_distortion(dt)),
    }

    let mut err_sum = 0.0f64;
    let mut ref_sum = 0.0f64;
    for r in 0..rows {
        let wo = &sample[r * cols..(r + 1) * cols];
        let wr = &rec[r * cols..(r + 1) * cols];
        for c in 0..cols {
            let w_c = imp.map_or(1.0f64, |v| (v[c] as f64).max(0.0));
            let diff = (wo[c] - wr[c]) as f64;
            let orig = wo[c] as f64;
            err_sum += w_c * diff * diff;
            ref_sum += w_c * orig * orig;
        }
    }
    Ok((err_sum / (ref_sum + 1e-15)).max(1e-7))
}

fn dequant_q8_0_row(src: &[u8], dst: &mut [f32]) {
    let blocks = dst.len() / 32;
    for b in 0..blocks {
        let off = b * 34;
        let d = f16_bits_to_f32(u16::from_le_bytes([src[off], src[off + 1]]));
        for i in 0..32 {
            dst[b * 32 + i] = (src[off + 2 + i] as i8) as f32 * d;
        }
    }
}

fn probe_candidate_dtypes(role: TensorRole, is_moe: bool) -> &'static [DType] {
    if is_moe {
        match role {
            TensorRole::LockedF32 => &[],
            TensorRole::SharedExpertOrDenseLead
            | TensorRole::SuperWeightDownProj
            | TensorRole::EdgeLayerFfn => &[DType::Q8_0, DType::DQ4, DType::DQ3],
            _ => &[DType::Q8_0, DType::DQ4, DType::DQ3, DType::DQ2],
        }
    } else {
        match role {
            TensorRole::LockedF32 | TensorRole::TokenEmbedding => &[],
            TensorRole::LmHead | TensorRole::Indexer | TensorRole::AttnValueOrOutput => {
                &[DType::Q8_0, DType::DQ6, DType::DQ5, DType::DQ4]
            }
            _ => &[
                DType::Q8_0,
                DType::DQ6,
                DType::DQ5,
                DType::DQ4,
                DType::DQ3X,
                DType::DQ3,
            ],
        }
    }
}

fn role_logit_gain(role: TensorRole, is_super_weight: bool) -> f64 {
    let base = match role {
        TensorRole::LmHead | TensorRole::Indexer => 2.0,
        TensorRole::AttnValueOrOutput => 1.6,
        TensorRole::SuperWeightDownProj => 1.5,
        TensorRole::SharedExpertOrDenseLead => 1.3,
        TensorRole::AttnQuery | TensorRole::EdgeLayerFfn => 1.1,
        _ => 0.85,
    };
    if is_super_weight { base * 1.5 } else { base }
}

fn fallback_dtype_distortion(dt: DType) -> f64 {
    match dt {
        DType::Q8_0 => 0.0005,
        DType::DQ6 => 0.0018,
        DType::DQ5 => 0.0045,
        DType::DQ4 => 0.011,
        DType::DQ3X => 0.022,
        DType::DQ3 => 0.036,
        DType::DQ2 => 0.095,
        _ => 0.001,
    }
}

fn pick_row_indices(total_rows: usize, max_rows: usize) -> Vec<usize> {
    let target = total_rows.min(max_rows);
    let rounded = (target / 4) * 4;
    if rounded < 4 {
        return Vec::new();
    }
    if total_rows <= rounded {
        return (0..rounded).collect();
    }
    (0..rounded)
        .map(|i| (i * (total_rows - 1)) / (rounded - 1))
        .collect()
}

fn normalize_base_name(name: &str) -> String {
    name.trim()
        .strip_suffix(".weight")
        .unwrap_or(name.trim())
        .to_owned()
}

fn parse_layer_idx(name: &str) -> Option<usize> {
    name.strip_prefix("blk.")
        .and_then(|s| s.split('.').next())
        .and_then(|s| s.parse::<usize>().ok())
}

fn is_super_weight_candidate_name(name: &str) -> bool {
    name.contains("ffn_down")
        || name.contains("attn_output")
        || name.contains("ssm_out")
        || name.contains("linear_attn.out_proj")
}

fn l2_norm_f32(v: &[f32]) -> f64 {
    v.iter()
        .map(|&x| {
            let xf = x as f64;
            if xf.is_finite() { xf * xf } else { 0.0 }
        })
        .sum::<f64>()
        .sqrt()
}

fn peak_to_rms_f32(v: &[f32]) -> f64 {
    if v.is_empty() {
        return 0.0;
    }
    let mut sq = 0.0f64;
    let mut peak = 0.0f64;
    for &x in v {
        if x.is_finite() {
            let a = (x as f64).abs();
            sq += a * a;
            if a > peak {
                peak = a;
            }
        }
    }
    let rms = (sq / v.len() as f64).sqrt();
    if rms <= 1e-12 { 0.0 } else { peak / rms }
}

fn delta_norm_and_peak_rms(prev: &[f32], cur: &[f32]) -> (f64, f64) {
    let n = prev.len().min(cur.len());
    if n == 0 {
        return (0.0, 0.0);
    }
    let mut sq = 0.0f64;
    let mut peak = 0.0f64;
    for i in 0..n {
        let d = ((cur[i] - prev[i]) as f64).abs();
        if d.is_finite() {
            sq += d * d;
            if d > peak {
                peak = d;
            }
        }
    }
    let norm = sq.sqrt();
    let rms = (sq / n as f64).sqrt();
    let peak_rms = if rms <= 1e-12 { 0.0 } else { peak / rms };
    (norm, peak_rms)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::gguf::ImatrixFile;
    use std::time::{SystemTime, UNIX_EPOCH};

    fn temp_calib_dir(tag: &str) -> PathBuf {
        let nanos = SystemTime::now()
            .duration_since(UNIX_EPOCH)
            .unwrap_or_default()
            .as_nanos();
        let dir =
            std::env::temp_dir().join(format!("dubu_calib_{tag}_{}_{}", std::process::id(), nanos));
        std::fs::create_dir_all(&dir).unwrap();
        dir
    }

    #[test]
    fn imatrix_gguf_roundtrip_dense_and_moe() {
        let dir = temp_calib_dir("imatrix");
        let path = dir.join("imatrix.gguf");

        let mut accums = BTreeMap::new();
        let mut dense = ImatrixAccum::new(64, 1);
        let x: Vec<f32> = (0..64).map(|i| (i as f32 + 1.0) * 0.1).collect();
        dense.add_dense(&x);
        dense.add_dense(&x);
        accums.insert("blk.0.ffn_down".to_owned(), dense);

        let mut moe = ImatrixAccum::new(64, 4);
        moe.add_expert(1, 0.75, &x);
        moe.add_expert(3, 0.25, &x);
        accums.insert("blk.0.ffn_gate_exps".to_owned(), moe);

        write_imatrix_gguf(&path, &accums).unwrap();
        let loaded = ImatrixFile::load(&path).unwrap();
        assert_eq!(loaded.len(), 2);

        let imp_dense = loaded
            .row_importance("blk.0.ffn_down.weight", 64, None)
            .unwrap();
        assert_eq!(imp_dense.len(), 64);

        // Verify extreme 10^8 diagonal outlier is clamped to [0.05 * median, 64.0 * median].
        let mut spike_acc = ImatrixAccum::new(64, 1);
        let mut spiky = vec![1.0f32; 64];
        spiky[0] = 1e4; // in_sum2[0] = 1e8 vs median = 1.0
        spiky[1] = 1e-4; // in_sum2[1] = 1e-8 vs median = 1.0
        spike_acc.add_dense(&spiky);
        let mut spike_map = BTreeMap::new();
        spike_map.insert("blk.10.attn_k".to_owned(), spike_acc);
        let spike_path = dir.join("imatrix_spike.gguf");
        write_imatrix_gguf(&spike_path, &spike_map).unwrap();
        let spike_loaded = ImatrixFile::load(&spike_path).unwrap();
        let imp_spike = spike_loaded
            .row_importance("blk.10.attn_k.weight", 64, None)
            .unwrap();
        let max_v = imp_spike.iter().copied().fold(0.0f32, f32::max);
        let min_v = imp_spike.iter().copied().fold(f32::INFINITY, f32::min);
        assert!(max_v <= 64.01, "outlier not clamped: max={max_v}");
        assert!(min_v >= 0.049, "floor not applied: min={min_v}");

        // Verify RMSNorm normalizes raw residual sink spikes cleanly.
        let mut raw_res = vec![0.1f32; 64];
        raw_res[0] = 500.0;
        let norm_w = vec![0.5f32; 64];
        let normed = apply_rms_norm(&raw_res, Some(&norm_w), 1e-6);
        assert!(
            normed[0].abs() < 5.0,
            "RMSNorm failed to bound spike: {}",
            normed[0]
        );

        let imp_e1 = loaded.row_importance("blk.0.ffn_gate_exps.weight", 64, Some(1));
        assert!(imp_e1.is_some());
        let imp_e3 = loaded.row_importance("blk.0.ffn_gate_exps.weight", 64, Some(3));
        assert!(imp_e3.is_some());

        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn perturbed_kld_metrics_monotonic_and_scale_consistent() {
        let logits_a = vec![5.0f32, 3.2, 1.0, 0.1, -1.5, -3.0, 2.0, -0.5];
        let logits_b = vec![4.2f32, 4.0, 1.5, 0.0, -2.0, -2.5, 0.8, 0.2];
        let anchors = vec![
            build_ref_anchor(&logits_a, 8),
            build_ref_anchor(&logits_b, 8),
        ];

        // Build synthetic LM head rows + 100x scaled GeGLU module_io vs unit-scale layer_hidden.
        let hidden = 32usize;
        let mut lm_rows = HashMap::new();
        for tok in 0..8usize {
            let row: Vec<f32> = (0..hidden)
                .map(|c| (((tok * 7 + c * 3) as f32) * 0.13).sin())
                .collect();
            lm_rows.insert(tok, row);
        }
        let h0: Vec<f32> = (0..hidden).map(|c| ((c as f32) * 0.21).cos()).collect();
        let h1: Vec<f32> = (0..hidden).map(|c| ((c as f32) * 0.17).sin()).collect();
        let huge_y0: Vec<f32> = h0.iter().map(|&v| v * 100.0).collect();
        let huge_y1: Vec<f32> = h1.iter().map(|&v| v * 100.0).collect();

        let mod_io = vec![(huge_y0.clone(), huge_y0), (huge_y1.clone(), huge_y1)];
        let lay_h = vec![h0, h1];

        let dirs_mod =
            build_tensor_probe_directions(&anchors, Some(&lm_rows), Some(&mod_io), None, hidden);
        let dirs_lay =
            build_tensor_probe_directions(&anchors, Some(&lm_rows), None, Some(&lay_h), hidden);

        // 1. Scale consistency: 100x larger GeGLU module_io must match layer_hidden KLD identically.
        let m_mod = compute_perturbed_kld_metrics(&anchors, &dirs_mod, 0.01, 0.2);
        let m_lay = compute_perturbed_kld_metrics(&anchors, &dirs_lay, 0.01, 0.2);
        assert!(
            (m_mod.kld_mean - m_lay.kld_mean).abs() < 1e-9,
            "module_io vs layer_hidden scale mismatch: {} vs {}",
            m_mod.kld_mean,
            m_lay.kld_mean
        );

        // 2. Zero distortion -> zero KLD.
        let m_zero = compute_perturbed_kld_metrics(&anchors, &dirs_mod, 0.0, 0.2);
        assert_eq!(m_zero.kld_mean, 0.0);
        assert_eq!(m_zero.kld_max, 0.0);
        assert_eq!(m_zero.top1_flip_rate, 0.0);

        // 3. Strict monotonicity across the entire quantization ladder with LM-head projection.
        let dists = [0.0005, 0.0018, 0.0045, 0.011, 0.022, 0.036, 0.095];
        let mut prev = TensorKldMetrics::default();
        for d in dists {
            let cur = compute_perturbed_kld_metrics(&anchors, &dirs_mod, d, 0.2);
            assert!(
                cur.kld_mean >= prev.kld_mean,
                "non-monotonic kld_mean at {d}"
            );
            assert!(cur.kld_p99 >= prev.kld_p99, "non-monotonic kld_p99 at {d}");
            assert!(cur.kld_max >= prev.kld_max, "non-monotonic kld_max at {d}");
            assert!(cur.kld_max >= cur.kld_p99 && cur.kld_p99 >= cur.kld_mean);
            prev = cur;
        }
        assert!(prev.kld_mean > 0.0);

        // 4. Super-weight name gating only includes output-side projections, never attn_q/k/v or ffn_gate/up.
        assert!(is_super_weight_candidate_name("blk.1.ffn_down.weight"));
        assert!(is_super_weight_candidate_name("blk.1.attn_output.weight"));
        assert!(is_super_weight_candidate_name("blk.1.ssm_out.weight"));
        assert!(!is_super_weight_candidate_name("blk.1.attn_q.weight"));
        assert!(!is_super_weight_candidate_name("blk.1.attn_k.weight"));
        assert!(!is_super_weight_candidate_name("blk.1.ffn_up.weight"));
        assert!(!is_super_weight_candidate_name("blk.1.ffn_gate.weight"));
    }

    #[test]
    fn auto_calibration_end_to_end_on_synthetic_model() {
        let dir = temp_calib_dir("e2e");
        let model_path = dir.join("synthetic.gguf");
        let out_dir = dir.join("calib-out");

        // Build a tiny deterministic MiniMax synthetic GGUF via test_support (h=32, hd=32 for block-32 FWHT).
        crate::gguf::test_support::write_synthetic_minimax_gguf(
            &model_path,
            32,
            32,
            1,
            32,
            0.0,
            true,
        );

        let dev = Device::init(BackendPreference::Cpu)
            .or_else(|_| Device::init(BackendPreference::Auto))
            .unwrap();
        let engine = Arc::new(
            Engine::load(
                dev,
                &model_path,
                EngineConfig {
                    max_context_len: 64,
                    kv_dtype: KvDType::F16,
                    kv_dtype_explicit: true,
                    ..EngineConfig::default()
                },
            )
            .unwrap(),
        );
        let nat = NativeEngineTarget::new(
            engine,
            "synthetic-calib",
            model_path.clone(),
            true,
            "None",
            1,
            None,
            false,
        )
        .unwrap();

        let opts = CalibrationOptions {
            model_path,
            out_dir: out_dir.clone(),
            chunks: 2,
            custom_corpora: Vec::new(),
            workload: WorkloadClass::Reasoning,
            collect_hessians: true,
        };
        let artifacts = run_auto_calibration_with_target(&nat, &opts).unwrap();

        assert!(artifacts.sensitivity_path.is_file());
        let reloaded_sens = SensitivityProfile::load_json(&artifacts.sensitivity_path).unwrap();
        assert!(!reloaded_sens.layer_kld_sensitivity.is_empty());
        assert!(!reloaded_sens.tensor_kld_sensitivity.is_empty());
        assert!(!reloaded_sens.empirical_kld.is_empty());

        let im_path = artifacts
            .imatrix_path
            .as_ref()
            .expect("imatrix.gguf written");
        assert!(im_path.is_file());
        let reloaded_im = ImatrixFile::load(im_path).unwrap();
        assert!(!reloaded_im.is_empty());

        // Multi-token KV-reused capture must accumulate strictly more than n_chunks (=2) samples.
        let im_gguf = GgufFile::open(im_path).unwrap();
        let mut max_count = 0.0f32;
        for (name, _) in &im_gguf.tensors {
            if name.ends_with(".counts")
                && let Ok(raw) = im_gguf.tensor_bytes(name)
                && raw.len() >= 4
            {
                let c = f32::from_le_bytes([raw[0], raw[1], raw[2], raw[3]]);
                max_count = max_count.max(c);
            }
        }
        assert!(
            max_count > opts.chunks as f32,
            "expected multi-token counts > chunks ({}), got {max_count}",
            opts.chunks
        );

        let b32_path = artifacts
            .block32_hessian_path
            .as_ref()
            .expect("block32_hessians.dubu-b32 written");
        assert!(b32_path.is_file());
        assert!(Block32HessianArchive::has_magic(b32_path));
        let reloaded_b32 = Block32HessianArchive::load(b32_path).unwrap();
        assert!(!reloaded_b32.is_empty());
        assert!(
            reloaded_b32
                .get_for_tensor("blk.0.attn_q.weight", 32)
                .is_some(),
            "shared attn_in block-32 Hessian lookup should resolve attn_q.weight"
        );
        assert!(
            reloaded_b32
                .get_for_tensor("blk.0.ffn_gate.weight", 32)
                .is_some(),
            "shared ffn_in block-32 Hessian lookup should resolve ffn_gate.weight"
        );

        if let Some(ref hes_path) = artifacts.hessian_path {
            assert!(hes_path.is_file());
            let reloaded_hes = HessianArchive::load(hes_path).unwrap();
            assert!(!reloaded_hes.is_empty());
        }

        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn block32_hessian_archive_roundtrip_conditioning_and_ram_bound() {
        let dir = temp_calib_dir("b32");
        let path = dir.join("block32_hessians.dubu-b32");

        // Verify O(cols) RAM at cols = 21504 (Gemma 4 31B ffn_down width): < 2 MiB serialized!
        let cols_wide = 21504usize;
        let mut acc_wide = Block32HessianAccum::new(cols_wide);
        let x_wide: Vec<f32> = (0..cols_wide).map(|i| ((i as f32) * 0.03).sin()).collect();
        acc_wide.accumulate_vector_spatial(&x_wide);
        let h_wide = acc_wide.finalize_conditioned();
        assert_eq!(h_wide.cols, cols_wide);
        assert!(
            h_wide.byte_len() < 2 * 1024 * 1024,
            "block-32 Hessian for cols=21504 must stay < 2 MiB, got {} bytes",
            h_wide.byte_len()
        );

        // Verify SPD conditioning & archive roundtrip with extreme outlier spike.
        let mut acc = Block32HessianAccum::new(64);
        for t in 0..48usize {
            let mut x = vec![0.0f32; 64];
            for (c, v) in x.iter_mut().enumerate() {
                *v = (((t * 13 + c * 7) as f32) * 0.11).sin();
            }
            x[0] *= 500.0; // extreme outlier channel
            acc.accumulate_vector_spatial(&x);
        }
        let h_cond = acc.finalize_conditioned();
        let blk0 = h_cond.expand_block_f32(0);
        for i in 0..32 {
            let d = blk0[i * 32 + i];
            assert!(
                (0.11..=32.05).contains(&d),
                "conditioned diagonal[{i}]={d} out of [0.11, 32.05]"
            );
            for j in 0..32 {
                assert!((blk0[i * 32 + j] - blk0[j * 32 + i]).abs() < 1e-6);
            }
        }

        let mut archive = Block32HessianArchive::new();
        archive.insert("blk.2.attn_in".to_owned(), h_cond).unwrap();
        archive.write_to(&path).unwrap();
        assert!(Block32HessianArchive::has_magic(&path));

        let loaded = Block32HessianArchive::load(&path).unwrap();
        assert_eq!(loaded.len(), 1);
        let q_h = loaded
            .get_for_tensor("blk.2.attn_q.weight", 64)
            .expect("attn_q resolves shared attn_in");
        let sliced = q_h.slice_col_blocks(32, 32).expect("col slice works");
        assert_eq!(sliced.cols, 32);
        assert_eq!(sliced.upper_blocks.len(), BLOCK32_UPPER_ELEMS);

        // Verify persistent super-weight filtering ignores single-token spikes and caps count.
        let mut peaks: BTreeMap<String, Vec<f64>> = BTreeMap::new();
        // Single rare spike out of 10 tokens (median = 8.0 < 36.0) -> must NOT be flagged.
        peaks.insert(
            "blk.10.attn_output.weight".to_owned(),
            vec![7.0, 8.0, 8.0, 9.0, 8.0, 7.5, 8.2, 8.1, 7.9, 120.0],
        );
        // Persistent super-weights across tokens -> ranked and capped to top 2.
        peaks.insert("blk.1.ffn_down.weight".to_owned(), vec![58.0, 62.0, 60.0]);
        peaks.insert("blk.2.ffn_down.weight".to_owned(), vec![44.0, 48.0, 46.0]);
        peaks.insert(
            "blk.3.attn_output.weight".to_owned(),
            vec![39.0, 41.0, 40.0],
        );
        let selected = select_persistent_super_weights(
            &peaks,
            SUPER_WEIGHT_MODULE_OUT_MEDIAN_PEAK_THRESHOLD,
            2,
        );
        assert_eq!(selected.len(), 2);
        assert!(selected.contains("blk.1.ffn_down.weight"));
        assert!(selected.contains("blk.2.ffn_down.weight"));
        assert!(!selected.contains("blk.10.attn_output.weight"));
        assert!(!selected.contains("blk.3.attn_output.weight"));

        let _ = std::fs::remove_dir_all(&dir);
    }
}
