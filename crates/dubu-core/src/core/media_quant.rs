//! Speed-first compute-native quantization for diffusion transformers (DiTs) and text encoders.
//!
//! Diffusion models are heavily compute-bound (18x-207x arithmetic intensity on UMA GPUs such as
//! Strix Halo gfx1151). Rather than optimizing for minimal disk footprint with low-bit
//! dequantize-to-FP16 paths, this module targets hardware-accelerated W8A8 INT8 (with regular
//! Hadamard `convrot` outlier rotation) and scaled FP8 E4M3FN safetensors checkpoints compatible
//! with ComfyUI / `comfy-kitchen` (`comfy_quant` per-module JSON metadata) and native `dubu`
//! inference.

use anyhow::{Context, Result, bail, ensure};
use half::{bf16, f16};
use rayon::prelude::*;
use serde::{Deserialize, Serialize};
use serde_json::{Map, Value, json};
use sha2::{Digest, Sha256};
use std::collections::BTreeMap;
use std::fs::File;
use std::io::{BufWriter, Read, Seek, SeekFrom, Write};
use std::path::{Path, PathBuf};

/// Convert an OCP FP8 E4M3FN byte to `f32` (NaN encoding `0x7F` maps to `0.0`).
pub fn fp8_e4m3fn_to_f32(b: u8) -> f32 {
    if (b & 0x7F) == 0x7F {
        return 0.0;
    }
    let sign = if (b & 0x80) != 0 { -1.0f32 } else { 1.0f32 };
    let exp = ((b >> 3) & 0xF) as i32;
    let man = (b & 7) as f32;
    let val = if exp == 0 {
        man * (-9.0f32).exp2()
    } else {
        (1.0 + man * 0.125) * ((exp - 7) as f32).exp2()
    };
    sign * val
}

/// Default ConvRot regular Hadamard block size matching `comfy-kitchen` HIP WMMA kernels.
pub const DEFAULT_CONVROT_GROUP_SIZE: usize = 256;

/// Maximum finite magnitude representable in OCP FP8 E4M3FN (`0x7E` = `448.0`).
pub const FP8_E4M3FN_MAX: f32 = 448.0;

/// Supported low-rank branch ranks for SVDQuant W4A4.
pub const SVDQUANT_RANKS: [usize; 3] = [16, 32, 64];

const SVDQUANT_PRNG_SEED: u64 = 0x5356_4451_5741_3441;
const SVDQUANT_OVERSAMPLE: usize = 8;
const SVDQUANT_POWER_ITERS: usize = 2;

/// Validate that an SVDQuant low-rank branch rank is one of `{16, 32, 64}`.
pub fn validate_svdquant_rank(rank: usize) -> Result<()> {
    ensure!(
        SVDQUANT_RANKS.contains(&rank),
        "invalid SVDQuant rank {rank} (expected one of 16, 32, 64)"
    );
    Ok(())
}

/// Compute-native media quantization format.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "kebab-case")]
pub enum MediaQuantFormat {
    /// W8A8 INT8 (`int8_tensorwise`) with per-row FP32 scales and regular Hadamard `convrot`
    /// rotation (power-of-4 group size: 256 -> 64 -> 16).
    W8A8Int8ConvRot { group_size: usize },
    /// Scaled FP8 E4M3FN (`float8_e4m3fn`) with per-tensor FP32 scale.
    Fp8E4M3Scaled,
    /// SVDQuant W4A4: symmetric signed INT4 residual quantized with per-row FP32 scales plus
    /// an FP16 low-rank branch (`rank in {16, 32, 64}`).
    SvdQuantW4A4 { rank: usize },
}

impl MediaQuantFormat {
    /// Construct an SVDQuant W4A4 format, validating `rank in {16, 32, 64}`.
    pub fn svdquant_w4a4(rank: usize) -> Result<Self> {
        validate_svdquant_rank(rank)?;
        Ok(Self::SvdQuantW4A4 { rank })
    }

    pub fn parse(s: &str) -> Result<Self> {
        let lower = s.to_ascii_lowercase();
        match lower.as_str() {
            "w8a8-int8-convrot" | "int8-convrot" | "media-speed" | "media-speed-int8" => {
                Ok(Self::W8A8Int8ConvRot {
                    group_size: DEFAULT_CONVROT_GROUP_SIZE,
                })
            }
            "fp8-e4m3" | "fp8-e4m3fn" | "fp8" | "media-speed-fp8" => Ok(Self::Fp8E4M3Scaled),
            other => {
                if let Some(rank_str) = other.strip_prefix("svdquant-w4a4-r") {
                    let Ok(rank) = rank_str.parse::<usize>() else {
                        bail!("invalid SVDQuant rank '{rank_str}' (expected r16, r32, or r64)");
                    };
                    validate_svdquant_rank(rank)?;
                    return Ok(Self::SvdQuantW4A4 { rank });
                }
                bail!(
                    "unknown media quant format '{other}' (expected w8a8-int8-convrot, fp8-e4m3, or svdquant-w4a4-r16|r32|r64)"
                )
            }
        }
    }

    pub fn id(self) -> &'static str {
        match self {
            Self::W8A8Int8ConvRot { .. } => "w8a8-int8-convrot",
            Self::Fp8E4M3Scaled => "fp8-e4m3",
            Self::SvdQuantW4A4 { rank } => match rank {
                16 => "svdquant-w4a4-r16",
                32 => "svdquant-w4a4-r32",
                64 => "svdquant-w4a4-r64",
                _ => "svdquant-w4a4",
            },
        }
    }

    pub fn filename_suffix(self) -> &'static str {
        match self {
            Self::W8A8Int8ConvRot { .. } => "int8_convrot",
            Self::Fp8E4M3Scaled => "fp8_e4m3fn_scaled",
            Self::SvdQuantW4A4 { rank } => match rank {
                16 => "svdquant_w4a4_r16",
                32 => "svdquant_w4a4_r32",
                64 => "svdquant_w4a4_r64",
                _ => "svdquant_w4a4",
            },
        }
    }
}

/// Configuration for speed-first media safetensors quantization.
#[derive(Debug, Clone)]
pub struct MediaQuantConfig {
    pub format: MediaQuantFormat,
    /// Minimum elements for a 2D linear weight to be quantized (smaller projections stay in BF16/F16).
    pub min_elements: usize,
    /// Minimum row/column dimension for a 2D linear weight to be quantized.
    pub min_dim: usize,
    /// Emit a sibling `<output>.receipt.json` with SHA-256 and PSNR metrics.
    pub write_receipt: bool,
}

impl Default for MediaQuantConfig {
    fn default() -> Self {
        Self {
            format: MediaQuantFormat::W8A8Int8ConvRot {
                group_size: DEFAULT_CONVROT_GROUP_SIZE,
            },
            min_elements: 65_536,
            min_dim: 256,
            write_receipt: true,
        }
    }
}

/// Per-tensor distortion telemetry captured during quantization.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct MediaTensorStat {
    pub name: String,
    pub shape: Vec<usize>,
    pub src_dtype: String,
    pub dst_format: String,
    pub group_size: Option<usize>,
    pub psnr_db: f64,
    pub sqnr_db: f64,
    pub max_abs_err: f32,
}

/// Summary report and cryptographic receipt for a quantized media checkpoint.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct MediaQuantReport {
    pub recipe: String,
    pub format: String,
    pub input_path: String,
    pub output_path: String,
    pub input_bytes: u64,
    pub output_bytes: u64,
    pub output_sha256: String,
    pub total_tensors: usize,
    pub quantized_tensors: usize,
    pub preserved_tensors: usize,
    pub aggregate_psnr_db: f64,
    pub aggregate_sqnr_db: f64,
    pub worst_tensor_psnr_db: f64,
    pub max_abs_err: f32,
    pub sample_tensors: Vec<MediaTensorStat>,
}

/// Dry-run analysis of a media safetensors checkpoint before quantization.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct MediaQuantPlan {
    pub input_path: String,
    pub format: String,
    pub total_tensors: usize,
    pub quantized_tensors: usize,
    pub preserved_tensors: usize,
    pub input_payload_bytes: u64,
    pub estimated_output_payload_bytes: u64,
}

/// Choose the largest valid ConvRot regular Hadamard power-of-4 group size (`<= requested`)
/// dividing `cols`. ComfyUI `comfy-kitchen` HIP kernels support `256`, `64`, and `16`.
pub fn select_convrot_group_size(cols: usize, requested: usize) -> Option<usize> {
    let cap = requested.clamp(16, 256);
    [256usize, 64, 16]
        .into_iter()
        .find(|&g| g <= cap && cols.is_multiple_of(g))
}

/// Speed-first selective quantization policy for DiT and text-encoder weights.
///
/// Only large compute-bound 2D linear projections and 3D MoE expert weight stacks
/// (`W_gate_up`, `W_down`: `[num_experts, out_dim, in_dim]`) are quantized; norms, biases,
/// positional / timestep / modulation / patch / final output layers, embeddings, mHC hyper-
/// connections, routers, attention sinks, adapters, and 3D/4D/5D convolutions are preserved
/// verbatim in high precision to protect image/video PSNR.
pub fn should_quantize_media_tensor(
    name: &str,
    dtype: &str,
    shape: &[usize],
    cfg: &MediaQuantConfig,
) -> bool {
    if !matches!(dtype, "BF16" | "F16" | "F32") {
        return false;
    }
    let is_magi2_expert = shape.len() == 3
        && (name.ends_with(".W_gate_up")
            || name.ends_with(".W_down")
            || name.ends_with(".W_gate")
            || name.ends_with(".W_up"));
    let (rows, cols) = if is_magi2_expert {
        (shape[0].saturating_mul(shape[1]), shape[2])
    } else if shape.len() == 2 {
        (shape[0], shape[1])
    } else {
        return false;
    };
    if rows < cfg.min_dim || cols < cfg.min_dim {
        return false;
    }
    if rows.saturating_mul(cols) < cfg.min_elements {
        return false;
    }
    if !is_magi2_expert && !name.ends_with(".weight") {
        return false;
    }

    let lower = name.to_ascii_lowercase();
    const PRESERVE_SUBSTRINGS: &[&str] = &[
        "norm",
        ".bias",
        "embed",
        "embd",
        "patch_emb",
        "pos_emb",
        "time_",
        "timestep",
        "text_embedding",
        "label_emb",
        "vector_in",
        "guidance_in",
        "img_in",
        "txt_in",
        "final_layer",
        "final_linear",
        "proj_out",
        "head.",
        "lm_head",
        "modulation",
        "ada_ln",
        "adaln",
        "scale_shift",
        "comfy_quant",
        "comfy_attention",
        "weight_scale",
        "scale_weight",
        "conv",
        // MAGI-2 sensitive components (mHC, routers, sinks, adapters, output gate)
        "mhc_",
        "router.",
        "router_",
        "expert_bias",
        "sinks",
        "pre_adapter",
        "post_adapter",
        "linear_g",
        "moe_mlp.gate",
    ];
    if PRESERVE_SUBSTRINGS.iter().any(|pat| lower.contains(pat)) {
        return false;
    }

    match cfg.format {
        MediaQuantFormat::W8A8Int8ConvRot { group_size } => {
            select_convrot_group_size(cols, group_size).is_some()
        }
        MediaQuantFormat::Fp8E4M3Scaled => true,
        MediaQuantFormat::SvdQuantW4A4 { rank } => validate_svdquant_rank(rank).is_ok(),
    }
}

/// Effective `(rows, cols)` view of a quantizable 2D linear or 3D MoE expert tensor.
#[inline]
fn effective_matrix_dims(shape: &[usize]) -> (usize, usize) {
    if shape.len() == 3 {
        (shape[0] * shape[1], shape[2])
    } else {
        (shape[0], shape[1])
    }
}

/// Apply the normalized regular Hadamard transform `H_G = kron(H4, ..., H4) / sqrt(G)` in-place
/// to a single block of length `G` (`G` must be a power of 4: `4`, `16`, `64`, `256`).
///
/// Matches `comfy_kitchen.tensor.int8_utils._build_hadamard` bit-for-bit:
/// `H4 = [[1, 1, 1, -1], [1, 1, -1, 1], [1, -1, 1, 1], [-1, 1, 1, 1]]`.
/// Because `H4` is symmetric and orthogonal (`H_G^T = H_G`, `H_G^2 = I`), the same routine
/// performs both forward weight rotation (`W @ H_G^T`) and inverse rotation (`W_rot @ H_G`).
pub fn apply_regular_hadamard_block_inplace(block: &mut [f32]) -> Result<()> {
    let n = block.len();
    ensure!(
        n >= 4 && n.is_power_of_two() && n.trailing_zeros().is_multiple_of(2),
        "regular Hadamard block size must be a power of 4, got {n}"
    );
    let mut stride = 1usize;
    while stride < n {
        let step = stride * 4;
        let mut base = 0usize;
        while base < n {
            for offset in 0..stride {
                let i0 = base + offset;
                let i1 = i0 + stride;
                let i2 = i1 + stride;
                let i3 = i2 + stride;
                let a = block[i0];
                let b = block[i1];
                let c = block[i2];
                let d = block[i3];
                let sum = a + b + c + d;
                block[i0] = sum - 2.0 * d;
                block[i1] = sum - 2.0 * c;
                block[i2] = sum - 2.0 * b;
                block[i3] = sum - 2.0 * a;
            }
            base += step;
        }
        stride = step;
    }
    let inv_sqrt_n = 1.0 / (n as f32).sqrt();
    for v in block.iter_mut() {
        *v *= inv_sqrt_n;
    }
    Ok(())
}

/// Quantize a 2D weight matrix `[rows, cols]` to ComfyUI-compatible W8A8 INT8 ConvRot.
///
/// Returns `(q_i8_row_major, row_scales_f32)`.
pub fn quantize_w8a8_int8_convrot(
    weights: &[f32],
    rows: usize,
    cols: usize,
    group_size: usize,
) -> Result<(Vec<i8>, Vec<f32>)> {
    ensure!(
        weights.len() == rows * cols,
        "weight length {} != rows({rows}) * cols({cols})",
        weights.len()
    );
    ensure!(
        group_size >= 4
            && group_size.is_power_of_two()
            && group_size.trailing_zeros().is_multiple_of(2)
            && cols.is_multiple_of(group_size),
        "invalid ConvRot group_size={group_size} for cols={cols}"
    );

    let mut q_out = vec![0i8; rows * cols];
    let mut scales = vec![0.0f32; rows];

    q_out
        .par_chunks_mut(cols)
        .zip(scales.par_iter_mut())
        .enumerate()
        .try_for_each(|(r, (q_row, scale_slot))| -> Result<()> {
            let mut buf = weights[r * cols..(r + 1) * cols].to_vec();
            for grp in buf.chunks_exact_mut(group_size) {
                apply_regular_hadamard_block_inplace(grp)?;
            }
            let max_abs = buf.iter().fold(0.0f32, |acc, &v| acc.max(v.abs()));
            let scale = (max_abs / 127.0).max(1e-12);
            let inv_scale = 1.0 / scale;
            *scale_slot = scale;
            for (dst, &val) in q_row.iter_mut().zip(buf.iter()) {
                let q = (val * inv_scale).round().clamp(-127.0, 127.0);
                *dst = q as i8;
            }
            Ok(())
        })?;

    Ok((q_out, scales))
}

/// Dequantize a W8A8 INT8 ConvRot matrix back to FP32 for verification / PSNR checks.
pub fn dequantize_w8a8_int8_convrot(
    q_weights: &[i8],
    scales: &[f32],
    rows: usize,
    cols: usize,
    group_size: usize,
) -> Result<Vec<f32>> {
    ensure!(q_weights.len() == rows * cols);
    ensure!(scales.len() == rows);
    ensure!(cols.is_multiple_of(group_size));

    let mut out = vec![0.0f32; rows * cols];
    out.par_chunks_mut(cols)
        .enumerate()
        .try_for_each(|(r, dst)| -> Result<()> {
            let s = scales[r];
            let q_row = &q_weights[r * cols..(r + 1) * cols];
            for (d, &q) in dst.iter_mut().zip(q_row.iter()) {
                *d = (q as f32) * s;
            }
            for grp in dst.chunks_exact_mut(group_size) {
                apply_regular_hadamard_block_inplace(grp)?;
            }
            Ok(())
        })?;
    Ok(out)
}

/// Convert an FP32 value to OCP FP8 E4M3FN (`F8_E4M3`: 1 sign, 4 exp bias 7, 3 mantissa, no Inf,
/// max finite = `448.0`, NaN = `0x7F`/`0xFF`) using round-to-nearest-even.
#[inline]
pub fn f32_to_fp8_e4m3fn(x: f32) -> u8 {
    if x.is_nan() {
        return 0x7F;
    }
    let sign = if x.is_sign_negative() { 0x80u8 } else { 0x00u8 };
    let ax = x.abs();
    if ax == 0.0 {
        return sign;
    }
    if ax >= FP8_E4M3FN_MAX {
        return sign | 0x7E;
    }
    // Smallest positive normal in E4M3FN is 2^(1 - 7) = 2^-6 = 0.015625.
    // Subnormals are m * 2^-9 for m in 1..=7.
    let bits = ax.to_bits();
    let f_exp = ((bits >> 23) & 0xFF) as i32 - 127;
    let f_man = bits & 0x007F_FFFF;

    if f_exp < -6 {
        // Subnormal or underflow to zero: scale by 2^9 and round-to-nearest-even.
        let scaled = ax * 512.0; // 2^9
        let m = scaled.round_ties_even() as u32;
        if m == 0 {
            return sign;
        }
        if m >= 8 {
            // Rounded up into smallest normal (exp=1, man=0).
            return sign | (1 << 3);
        }
        return sign | (m as u8);
    }

    // Normal number: biased exponent in 1..=15.
    let mut exp = (f_exp + 7) as u32;
    // Top 3 mantissa bits are bits 22..20; remaining 20 bits determine tie-to-even rounding.
    let mut man = f_man >> 20;
    let rem = f_man & 0x000F_FFFF;
    let half = 0x0008_0000;
    if rem > half || (rem == half && (man & 1) != 0) {
        man += 1;
        if man == 8 {
            man = 0;
            exp += 1;
        }
    }
    if exp >= 15 && man >= 7 {
        return sign | 0x7E;
    }
    sign | ((exp as u8) << 3) | (man as u8)
}

/// Quantize a weight matrix to per-tensor scaled OCP FP8 E4M3FN matching ComfyUI `float8_e4m3fn`.
pub fn quantize_fp8_e4m3_scaled(weights: &[f32]) -> (Vec<u8>, f32) {
    let max_abs = weights
        .par_iter()
        .fold(|| 0.0f32, |acc, &v| acc.max(v.abs()))
        .reduce(|| 0.0f32, f32::max);
    let scale = (max_abs / FP8_E4M3FN_MAX).max(1e-12);
    let inv_scale = 1.0 / scale;
    let q: Vec<u8> = weights
        .par_iter()
        .map(|&v| f32_to_fp8_e4m3fn((v * inv_scale).clamp(-FP8_E4M3FN_MAX, FP8_E4M3FN_MAX)))
        .collect();
    (q, scale)
}

/// Dequantize a per-tensor scaled OCP FP8 E4M3FN matrix back to FP32.
pub fn dequantize_fp8_e4m3_scaled(q: &[u8], scale: f32) -> Vec<f32> {
    q.par_iter()
        .map(|&b| fp8_e4m3fn_to_f32(b) * scale)
        .collect()
}

/// Aggregate distortion sums over a reference/reconstructed FP32 pair.
#[derive(Debug, Clone, Copy, Default)]
pub struct DistortionStats {
    pub sum_err2: f64,
    pub sum_sig2: f64,
    pub max_ref: f64,
    pub max_abs_err: f32,
}

/// Compute distortion sums with one parallel fold over reference/reconstructed FP32 tensors.
pub fn distortion_stats(reference: &[f32], reconstructed: &[f32]) -> Result<DistortionStats> {
    ensure!(
        reference.len() == reconstructed.len(),
        "distortion inputs differ in length: {} vs {}",
        reference.len(),
        reconstructed.len()
    );
    if reference.is_empty() {
        return Ok(DistortionStats::default());
    }
    let (sum_err2, sum_sig2, max_ref, max_err) = reference
        .par_iter()
        .zip(reconstructed.par_iter())
        .fold(
            || (0.0f64, 0.0f64, 0.0f64, 0.0f32),
            |(e2, s2, mr, me), (&r, &q)| {
                let diff = (r - q) as f64;
                let rf = r as f64;
                (
                    e2 + diff * diff,
                    s2 + rf * rf,
                    mr.max(rf.abs()),
                    me.max((r - q).abs()),
                )
            },
        )
        .reduce(
            || (0.0, 0.0, 0.0, 0.0),
            |a, b| (a.0 + b.0, a.1 + b.1, a.2.max(b.2), a.3.max(b.3)),
        );
    Ok(DistortionStats {
        sum_err2,
        sum_sig2,
        max_ref,
        max_abs_err: max_err,
    })
}

/// Derive `(psnr_db, sqnr_db, max_abs_err)` from aggregate distortion sums.
pub fn distortion_metrics_from_stats(stats: &DistortionStats, len: usize) -> (f64, f64, f32) {
    if len == 0 {
        return (f64::INFINITY, f64::INFINITY, 0.0);
    }
    let mse = stats.sum_err2 / (len as f64);
    let psnr = if mse <= 1e-30 {
        120.0
    } else {
        let peak = stats.max_ref.max(1e-12);
        20.0 * peak.log10() - 10.0 * mse.log10()
    };
    let sqnr = if stats.sum_err2 <= 1e-30 {
        120.0
    } else {
        10.0 * (stats.sum_sig2.max(1e-30) / stats.sum_err2).log10()
    };
    (psnr, sqnr, stats.max_abs_err)
}

/// Compute `(psnr_db, sqnr_db, max_abs_err)` between reference and reconstructed FP32 tensors.
pub fn distortion_metrics(reference: &[f32], reconstructed: &[f32]) -> Result<(f64, f64, f32)> {
    let stats = distortion_stats(reference, reconstructed)?;
    Ok(distortion_metrics_from_stats(&stats, reference.len()))
}

/// Quantize a matrix to symmetric signed INT4 (`[-7, 7]`), packed two nibbles per byte with
/// per-row FP32 scales. Even columns occupy the low nibble and odd columns the high nibble;
/// an odd final column pads the high nibble with zero.
pub fn quantize_w4_symmetric_per_row(
    residual: &[f32],
    rows: usize,
    cols: usize,
) -> Result<(Vec<u8>, Vec<f32>)> {
    ensure!(cols > 0, "W4 quantization requires cols > 0");
    let expected = rows
        .checked_mul(cols)
        .ok_or_else(|| anyhow::anyhow!("W4 shape {rows}x{cols} overflow"))?;
    ensure!(
        residual.len() == expected,
        "W4 residual length {} != rows({rows}) * cols({cols})",
        residual.len()
    );
    ensure!(
        residual.iter().all(|v| v.is_finite()),
        "W4 residual contains NaN/Inf"
    );
    let packed_cols = cols.div_ceil(2);
    let packed_len = rows
        .checked_mul(packed_cols)
        .ok_or_else(|| anyhow::anyhow!("W4 packed shape overflow"))?;
    let mut packed = vec![0u8; packed_len];
    let mut scales = vec![0.0f32; rows];

    packed
        .par_chunks_mut(packed_cols)
        .zip(scales.par_iter_mut())
        .enumerate()
        .try_for_each(|(r, (packed_row, scale_slot))| -> Result<()> {
            let row = &residual[r * cols..(r + 1) * cols];
            let max_abs = row.iter().fold(0.0f32, |acc, &v| acc.max(v.abs()));
            let scale = (max_abs / 7.0).max(1e-12);
            let inv_scale = 1.0 / scale;
            *scale_slot = scale;
            for (c, &value) in row.iter().enumerate() {
                let q = (value * inv_scale).round().clamp(-7.0, 7.0) as i8;
                let nibble = (q & 0x0F) as u8;
                let byte = &mut packed_row[c / 2];
                if c.is_multiple_of(2) {
                    *byte |= nibble;
                } else {
                    *byte |= nibble << 4;
                }
            }
            Ok(())
        })?;
    Ok((packed, scales))
}

/// Dequantize symmetric signed INT4 (`[-7, 7]`, two nibbles per byte) with per-row FP32 scales.
pub fn dequantize_w4_symmetric_per_row(
    packed: &[u8],
    scales: &[f32],
    rows: usize,
    cols: usize,
) -> Result<Vec<f32>> {
    ensure!(cols > 0, "W4 dequantization requires cols > 0");
    let packed_cols = cols.div_ceil(2);
    let expected_packed = rows
        .checked_mul(packed_cols)
        .ok_or_else(|| anyhow::anyhow!("W4 packed shape overflow"))?;
    let expected = rows
        .checked_mul(cols)
        .ok_or_else(|| anyhow::anyhow!("W4 shape {rows}x{cols} overflow"))?;
    ensure!(
        packed.len() == expected_packed,
        "W4 packed length {} != rows({rows}) * packed_cols({packed_cols})",
        packed.len()
    );
    ensure!(
        scales.len() == rows,
        "W4 scale length {} != rows({rows})",
        scales.len()
    );
    ensure!(
        scales.iter().all(|s| s.is_finite()),
        "W4 scales contain NaN/Inf"
    );
    let mut out = vec![0.0f32; expected];
    out.par_chunks_mut(cols)
        .enumerate()
        .for_each(|(r, row_out)| {
            let scale = scales[r];
            let packed_row = &packed[r * packed_cols..(r + 1) * packed_cols];
            for (c, dst) in row_out.iter_mut().enumerate() {
                let byte = packed_row[c / 2];
                let nibble = if c.is_multiple_of(2) {
                    byte & 0x0F
                } else {
                    (byte >> 4) & 0x0F
                };
                let q = ((nibble << 4) as i8) >> 4;
                *dst = (q as f32) * scale;
            }
        });
    ensure!(
        out.iter().all(|v| v.is_finite()),
        "W4 dequantization overflowed to non-finite values"
    );
    Ok(out)
}

/// Quantized SVDQuant W4A4 tensor: packed INT4 residual, per-row scales, and FP16 low-rank
/// factors `L (rows x rank)` and `R (rank x cols)`.
#[derive(Debug, Clone)]
pub struct SvdQuantW4A4Result {
    pub rows: usize,
    pub cols: usize,
    pub rank: usize,
    pub packed_cols: usize,
    pub packed_q: Vec<u8>,
    pub scales: Vec<f32>,
    pub l_f16: Vec<f16>,
    pub r_f16: Vec<f16>,
    pub psnr_db: f64,
    pub sqnr_db: f64,
    pub max_abs_err: f32,
}

fn add_low_rank_f16_product_scaled(
    l_f16: &[f16],
    r_f16: &[f16],
    rows: usize,
    cols: usize,
    rank: usize,
    scale: f32,
    out: &mut [f32],
) -> Result<()> {
    ensure!(
        scale.is_finite(),
        "low-rank composition scale must be finite (got {scale})"
    );
    let expected = rows
        .checked_mul(cols)
        .ok_or_else(|| anyhow::anyhow!("low-rank output shape overflow"))?;
    ensure!(out.len() == expected, "low-rank output length mismatch");
    ensure!(
        l_f16.len() == rows.checked_mul(rank).unwrap_or(0),
        "low-rank L length {} != rows({rows}) * rank({rank})",
        l_f16.len()
    );
    ensure!(
        r_f16.len() == rank.checked_mul(cols).unwrap_or(0),
        "low-rank R length {} != rank({rank}) * cols({cols})",
        r_f16.len()
    );
    ensure!(
        l_f16.iter().all(|v| v.to_f32().is_finite()),
        "SVDQuant L factor contains NaN/Inf"
    );
    ensure!(
        r_f16.iter().all(|v| v.to_f32().is_finite()),
        "SVDQuant R factor contains NaN/Inf"
    );
    out.par_chunks_mut(cols)
        .enumerate()
        .try_for_each(|(i, out_row)| -> Result<()> {
            let l_row = &l_f16[i * rank..(i + 1) * rank];
            for (a, &lv) in l_row.iter().enumerate() {
                let lf = lv.to_f32() * scale;
                if lf == 0.0 {
                    continue;
                }
                if !lf.is_finite() {
                    return Err(anyhow::anyhow!(
                        "low-rank factor scaling overflowed to non-finite value"
                    ));
                }
                let r_row = &r_f16[a * cols..(a + 1) * cols];
                for (dst, &rv) in out_row.iter_mut().zip(r_row.iter()) {
                    *dst += lf * rv.to_f32();
                }
            }
            Ok(())
        })?;
    ensure!(
        out.iter().all(|v| v.is_finite()),
        "low-rank reconstruction overflowed to non-finite values"
    );
    Ok(())
}

fn add_low_rank_f16_product(
    l_f16: &[f16],
    r_f16: &[f16],
    rows: usize,
    cols: usize,
    rank: usize,
    out: &mut [f32],
) -> Result<()> {
    add_low_rank_f16_product_scaled(l_f16, r_f16, rows, cols, rank, 1.0, out)
}

/// Optional FP16 LoRA delta composed additively on top of an SVDQuant W4A4 tensor.
///
/// `delta = scale * L_f16 * R_f16` is merged in the exact same low-rank basis as the
/// SVDQuant branch (subtracted before W4 residual quantization), so base row scales apply
/// only to the INT4 residual and are never double-counted on the low-rank or LoRA terms.
#[derive(Debug, Clone, PartialEq)]
pub struct SvdQuantLoraDelta {
    pub rows: usize,
    pub cols: usize,
    pub rank: usize,
    pub scale: f32,
    pub l_f16: Vec<f16>,
    pub r_f16: Vec<f16>,
}

impl SvdQuantLoraDelta {
    /// Validate FP16 LoRA factors and alpha/rank scale before composition.
    pub fn new(
        rows: usize,
        cols: usize,
        rank: usize,
        l_f16: Vec<f16>,
        r_f16: Vec<f16>,
        scale: f32,
    ) -> Result<Self> {
        ensure!(rows > 0 && cols > 0, "LoRA rows/cols must be > 0");
        ensure!(rank > 0, "LoRA rank must be > 0");
        ensure!(scale.is_finite(), "LoRA scale must be finite (got {scale})");
        let expected_l = rows
            .checked_mul(rank)
            .ok_or_else(|| anyhow::anyhow!("LoRA L shape overflow"))?;
        let expected_r = rank
            .checked_mul(cols)
            .ok_or_else(|| anyhow::anyhow!("LoRA R shape overflow"))?;
        ensure!(
            l_f16.len() == expected_l,
            "LoRA L length {} != rows({rows}) * rank({rank})",
            l_f16.len()
        );
        ensure!(
            r_f16.len() == expected_r,
            "LoRA R length {} != rank({rank}) * cols({cols})",
            r_f16.len()
        );
        ensure!(
            l_f16.iter().all(|v| v.to_f32().is_finite()),
            "LoRA L factor contains NaN/Inf"
        );
        ensure!(
            r_f16.iter().all(|v| v.to_f32().is_finite()),
            "LoRA R factor contains NaN/Inf"
        );
        Ok(Self {
            rows,
            cols,
            rank,
            scale,
            l_f16,
            r_f16,
        })
    }

    fn validate_against(&self, result: &SvdQuantW4A4Result) -> Result<()> {
        ensure!(self.rows > 0 && self.cols > 0, "LoRA rows/cols must be > 0");
        ensure!(self.rank > 0, "LoRA rank must be > 0");
        ensure!(
            self.rows == result.rows && self.cols == result.cols,
            "LoRA shape {}x{} != SVDQuant shape {}x{}",
            self.rows,
            self.cols,
            result.rows,
            result.cols
        );
        ensure!(
            self.scale.is_finite(),
            "LoRA scale must be finite (got {})",
            self.scale
        );
        ensure!(
            self.l_f16.len() == self.rows.saturating_mul(self.rank),
            "LoRA L length mismatch"
        );
        ensure!(
            self.r_f16.len() == self.rank.saturating_mul(self.cols),
            "LoRA R length mismatch"
        );
        ensure!(
            self.l_f16.iter().all(|v| v.to_f32().is_finite()),
            "LoRA L factor contains NaN/Inf"
        );
        ensure!(
            self.r_f16.iter().all(|v| v.to_f32().is_finite()),
            "LoRA R factor contains NaN/Inf"
        );
        Ok(())
    }
}

/// Inspection report from [`svdquant_lora_compat_check`].
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct SvdQuantLoraCompatReport {
    pub rows: usize,
    pub cols: usize,
    pub base_rank: usize,
    pub lora_rank: Option<usize>,
    pub lora_scale: f32,
    pub effective_low_rank_rank: usize,
    pub low_rank_branch_bytes: u64,
    pub lora_delta_bytes: u64,
    pub composition_max_abs_diff: f32,
    pub finite: bool,
}

/// Reconstruct `dequant_w4(packed_q) + L_base * R_base + optional LoRA delta`.
///
/// The W4 dequantization is applied exactly once; low-rank base and LoRA delta are
/// additive terms outside the per-row W4 residual scales.
pub fn reconstruct_svdquant_w4a4_with_lora(
    result: &SvdQuantW4A4Result,
    lora: Option<&SvdQuantLoraDelta>,
) -> Result<Vec<f32>> {
    let mut out = reconstruct_svdquant_w4a4(result)?;
    if let Some(lora) = lora {
        lora.validate_against(result)?;
        add_low_rank_f16_product_scaled(
            &lora.l_f16,
            &lora.r_f16,
            lora.rows,
            lora.cols,
            lora.rank,
            lora.scale,
            &mut out,
        )?;
    }
    ensure!(
        out.iter().all(|v| v.is_finite()),
        "SVDQuant reconstruction with LoRA contains non-finite values"
    );
    Ok(out)
}

/// Validate SVDQuant rank metadata and optional FP16 LoRA delta composition, returning
/// an inspection report with finite-value guards.
pub fn svdquant_lora_compat_check(
    result: &SvdQuantW4A4Result,
    lora: Option<&SvdQuantLoraDelta>,
) -> Result<SvdQuantLoraCompatReport> {
    validate_svdquant_rank(result.rank)?;
    ensure!(
        result.rows > 0 && result.cols > 0,
        "SVDQuant rows/cols must be > 0"
    );
    if let Some(lora) = lora {
        lora.validate_against(result)?;
    }
    let composed = reconstruct_svdquant_w4a4_with_lora(result, lora)?;
    let base = reconstruct_svdquant_w4a4(result)?;
    let mut composition_max_abs_diff = 0.0f32;
    if let Some(lora) = lora {
        let mut reference = base;
        add_low_rank_f16_product_scaled(
            &lora.l_f16,
            &lora.r_f16,
            lora.rows,
            lora.cols,
            lora.rank,
            lora.scale,
            &mut reference,
        )?;
        for (a, b) in composed.iter().zip(reference.iter()) {
            composition_max_abs_diff = composition_max_abs_diff.max((a - b).abs());
        }
    }
    let max_abs = composed.iter().fold(0.0f32, |m, &v| m.max(v.abs()));
    Ok(SvdQuantLoraCompatReport {
        rows: result.rows,
        cols: result.cols,
        base_rank: result.rank,
        lora_rank: lora.map(|d| d.rank),
        lora_scale: lora.map_or(1.0, |d| d.scale),
        effective_low_rank_rank: result.rank + lora.map_or(0, |d| d.rank),
        low_rank_branch_bytes: (result.l_f16.len() + result.r_f16.len()) as u64 * 2,
        lora_delta_bytes: lora.map_or(0, |d| (d.l_f16.len() + d.r_f16.len()) as u64 * 2),
        composition_max_abs_diff,
        finite: max_abs.is_finite() && composition_max_abs_diff.is_finite(),
    })
}

/// Reconstruct `L_f16 * R_f16 + dequant_w4(packed_q)` for a quantized SVDQuant tensor.
pub fn reconstruct_svdquant_w4a4(result: &SvdQuantW4A4Result) -> Result<Vec<f32>> {
    validate_svdquant_rank(result.rank)?;
    ensure!(
        result.scales.iter().all(|s| s.is_finite()),
        "SVDQuant scales contain NaN/Inf"
    );
    ensure!(
        result.l_f16.iter().all(|v| v.to_f32().is_finite()),
        "SVDQuant L factor contains NaN/Inf"
    );
    ensure!(
        result.r_f16.iter().all(|v| v.to_f32().is_finite()),
        "SVDQuant R factor contains NaN/Inf"
    );
    let mut out = dequantize_w4_symmetric_per_row(
        &result.packed_q,
        &result.scales,
        result.rows,
        result.cols,
    )?;
    add_low_rank_f16_product(
        &result.l_f16,
        &result.r_f16,
        result.rows,
        result.cols,
        result.rank,
        &mut out,
    )?;
    ensure!(
        out.iter().all(|v| v.is_finite()),
        "SVDQuant reconstruction contains non-finite values"
    );
    Ok(out)
}

/// Deterministic SplitMix64 PRNG for the randomized SVD range finder.
struct SplitMix64 {
    state: u64,
}

impl SplitMix64 {
    fn new(seed: u64) -> Self {
        Self { state: seed }
    }

    fn next_u64(&mut self) -> u64 {
        self.state = self.state.wrapping_add(0x9E37_79B9_7F4A_7C15);
        let mut z = self.state;
        z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
        z ^ (z >> 31)
    }

    fn next_signed_unit(&mut self) -> f32 {
        let unit = |bits: u64| -> f32 {
            let u = ((bits >> 40) as f32) / ((1u64 << 24) as f32);
            u * 2.0 - 1.0
        };
        let a = self.next_u64();
        let b = self.next_u64();
        0.5 * (unit(a) + unit(b))
    }
}

fn dot_f32(a: &[f32], b: &[f32]) -> f32 {
    let mut acc = 0.0f64;
    for (&x, &y) in a.iter().zip(b.iter()) {
        acc += (x as f64) * (y as f64);
    }
    acc as f32
}

/// Column-major modified Gram-Schmidt with one reorthogonalization pass.
fn orthonormalize_columns(data: &mut [f32], rows: usize, cols: usize) -> Result<()> {
    let expected = rows
        .checked_mul(cols)
        .ok_or_else(|| anyhow::anyhow!("orthonormalize shape overflow"))?;
    ensure!(
        data.len() == expected,
        "orthonormalize buffer length mismatch"
    );
    for j in 0..cols {
        let (prefix, rest) = data.split_at_mut(j * rows);
        let col_j = &mut rest[..rows];
        for _pass in 0..2 {
            for col_i in prefix.chunks_exact(rows) {
                let dot = dot_f32(col_j, col_i);
                if dot != 0.0 {
                    for (a, &b) in col_j.iter_mut().zip(col_i.iter()) {
                        *a -= dot * b;
                    }
                }
            }
        }
        let norm = col_j
            .iter()
            .fold(0.0f64, |acc, &v| acc + (v as f64) * (v as f64))
            .sqrt();
        ensure!(
            norm.is_finite(),
            "orthonormalization produced non-finite norm"
        );
        if norm > 1e-15 {
            let inv = (1.0 / norm) as f32;
            for v in col_j.iter_mut() {
                *v *= inv;
            }
        } else {
            for v in col_j.iter_mut() {
                *v = 0.0;
            }
        }
    }
    Ok(())
}

/// Jacobi eigendecomposition of a real symmetric matrix, returning eigenvalues sorted
/// descending and eigenvectors as columns (row-major `n x n`).
fn jacobi_symmetric_eigen(matrix: &[f64], n: usize) -> Result<(Vec<f64>, Vec<f64>)> {
    ensure!(
        matrix.len() == n.checked_mul(n).unwrap_or(0),
        "jacobi matrix length mismatch"
    );
    if n == 0 {
        return Ok((Vec::new(), Vec::new()));
    }
    let mut a = matrix.to_vec();
    let mut v = vec![0.0f64; n * n];
    for i in 0..n {
        v[i * n + i] = 1.0;
    }
    const MAX_SWEEPS: usize = 64;
    for _sweep in 0..MAX_SWEEPS {
        let mut off = 0.0f64;
        let mut diag_max = 0.0f64;
        for i in 0..n {
            let diag = a[i * n + i].abs();
            diag_max = diag_max.max(diag);
            for j in (i + 1)..n {
                let val = a[i * n + j];
                off += val * val;
            }
        }
        if off <= 1e-28 * n as f64 * (1.0 + diag_max * diag_max) {
            break;
        }
        for p in 0..n {
            for q in (p + 1)..n {
                let apq = a[p * n + q];
                let app = a[p * n + p];
                let aqq = a[q * n + q];
                if apq.abs() <= f64::EPSILON * (1.0 + app.abs() + aqq.abs()) {
                    continue;
                }
                let tau = (aqq - app) / (2.0 * apq);
                let t = if tau >= 0.0 {
                    1.0 / (tau + (1.0 + tau * tau).sqrt())
                } else {
                    -1.0 / (-tau + (1.0 + tau * tau).sqrt())
                };
                let c = 1.0 / (1.0 + t * t).sqrt();
                let s = t * c;
                for k in 0..n {
                    if k == p || k == q {
                        continue;
                    }
                    let akp = a[k * n + p];
                    let akq = a[k * n + q];
                    let new_kp = c * akp - s * akq;
                    let new_kq = s * akp + c * akq;
                    a[k * n + p] = new_kp;
                    a[p * n + k] = new_kp;
                    a[k * n + q] = new_kq;
                    a[q * n + k] = new_kq;
                }
                let new_app = c * c * app - 2.0 * s * c * apq + s * s * aqq;
                let new_aqq = s * s * app + 2.0 * s * c * apq + c * c * aqq;
                a[p * n + p] = new_app;
                a[q * n + q] = new_aqq;
                a[p * n + q] = 0.0;
                a[q * n + p] = 0.0;
                for k in 0..n {
                    let vkp = v[k * n + p];
                    let vkq = v[k * n + q];
                    v[k * n + p] = c * vkp - s * vkq;
                    v[k * n + q] = s * vkp + c * vkq;
                }
            }
        }
    }
    let mut pairs: Vec<(f64, usize)> = (0..n).map(|i| (a[i * n + i], i)).collect();
    ensure!(
        pairs.iter().all(|(val, _)| val.is_finite()),
        "jacobi eigen decomposition produced non-finite eigenvalue"
    );
    pairs.sort_by(|x, y| y.0.total_cmp(&x.0));
    let values = pairs.iter().map(|(val, _)| *val).collect();
    let mut vectors = vec![0.0f64; n * n];
    for (out_col, &(_val, src_col)) in pairs.iter().enumerate() {
        for row in 0..n {
            vectors[row * n + out_col] = v[row * n + src_col];
        }
    }
    Ok((values, vectors))
}

/// Deterministic randomized truncated SVD returning `L (rows x rank)` and
/// `R (rank x cols)` factors such that `W ~= L * R`. Extra rank slots are zero-padded
/// when `rank` exceeds the smaller matrix dimension.
fn randomized_truncated_svd(
    weights: &[f32],
    rows: usize,
    cols: usize,
    rank: usize,
) -> Result<(Vec<f32>, Vec<f32>)> {
    let l_out_len = rows
        .checked_mul(rank)
        .ok_or_else(|| anyhow::anyhow!("SVDQuant L shape overflow"))?;
    let r_out_len = rank
        .checked_mul(cols)
        .ok_or_else(|| anyhow::anyhow!("SVDQuant R shape overflow"))?;
    let mut l_out = vec![0.0f32; l_out_len];
    let mut r_out = vec![0.0f32; r_out_len];
    let k = rank.min(rows).min(cols);
    if k == 0 || weights.iter().all(|&v| v == 0.0) {
        return Ok((l_out, r_out));
    }
    let min_dim = rows.min(cols);
    let l_dim = k
        .checked_add(SVDQUANT_OVERSAMPLE)
        .unwrap_or(min_dim)
        .min(min_dim);
    ensure!(l_dim > 0, "randomized SVD subspace must be non-empty");

    let mut prng = SplitMix64::new(SVDQUANT_PRNG_SEED);
    let mut omega = vec![0.0f32; l_dim * cols];
    for slot in omega.iter_mut() {
        *slot = prng.next_signed_unit();
    }

    // Y = W * Omega (rows x l_dim, column-major).
    let mut y = vec![0.0f32; l_dim * rows];
    y.par_chunks_mut(rows).enumerate().for_each(|(j, y_col)| {
        let o_col = &omega[j * cols..(j + 1) * cols];
        for i in 0..rows {
            y_col[i] = dot_f32(&weights[i * cols..(i + 1) * cols], o_col);
        }
    });

    for _ in 0..SVDQUANT_POWER_ITERS {
        orthonormalize_columns(&mut y, rows, l_dim)?;
        // Z = W^T * Y (cols x l_dim, column-major).
        let mut z = vec![0.0f32; l_dim * cols];
        z.par_chunks_mut(cols).enumerate().for_each(|(j, z_col)| {
            let q_col = &y[j * rows..(j + 1) * rows];
            for r in 0..rows {
                let coeff = q_col[r];
                if coeff != 0.0 {
                    let w_row = &weights[r * cols..(r + 1) * cols];
                    for (dst, &wv) in z_col.iter_mut().zip(w_row.iter()) {
                        *dst += coeff * wv;
                    }
                }
            }
        });
        orthonormalize_columns(&mut z, cols, l_dim)?;
        // Y = W * Z (rows x l_dim, column-major).
        let mut y_next = vec![0.0f32; l_dim * rows];
        y_next
            .par_chunks_mut(rows)
            .enumerate()
            .for_each(|(j, y_col)| {
                let z_col = &z[j * cols..(j + 1) * cols];
                for i in 0..rows {
                    y_col[i] = dot_f32(&weights[i * cols..(i + 1) * cols], z_col);
                }
            });
        y = y_next;
    }
    orthonormalize_columns(&mut y, rows, l_dim)?;
    let q = y;

    // B = Q^T * W (l_dim x cols, row-major).
    let mut b = vec![0.0f32; l_dim * cols];
    b.par_chunks_mut(cols).enumerate().for_each(|(j, b_row)| {
        let q_col = &q[j * rows..(j + 1) * rows];
        for r in 0..rows {
            let coeff = q_col[r];
            if coeff != 0.0 {
                let w_row = &weights[r * cols..(r + 1) * cols];
                for (dst, &wv) in b_row.iter_mut().zip(w_row.iter()) {
                    *dst += coeff * wv;
                }
            }
        }
    });

    // C = B * B^T (l_dim x l_dim, f64).
    let mut c = vec![0.0f64; l_dim * l_dim];
    for i in 0..l_dim {
        let bi = &b[i * cols..(i + 1) * cols];
        for j in i..l_dim {
            let bj = &b[j * cols..(j + 1) * cols];
            let mut sum = 0.0f64;
            for (&x, &y_val) in bi.iter().zip(bj.iter()) {
                sum += (x as f64) * (y_val as f64);
            }
            c[i * l_dim + j] = sum;
            c[j * l_dim + i] = sum;
        }
    }
    let (eigvals, eigvecs) = jacobi_symmetric_eigen(&c, l_dim)?;

    let mut u_cols = vec![0.0f32; k * rows];
    u_cols
        .par_chunks_mut(rows)
        .enumerate()
        .for_each(|(a, u_col)| {
            for j in 0..l_dim {
                let coeff = eigvecs[j * l_dim + a] as f32;
                if coeff != 0.0 {
                    let q_col = &q[j * rows..(j + 1) * rows];
                    for (dst, &qv) in u_col.iter_mut().zip(q_col.iter()) {
                        *dst += coeff * qv;
                    }
                }
            }
        });
    let mut v_cols = vec![0.0f32; k * cols];
    let sigmas: Vec<f64> = eigvals[..k].iter().map(|eig| eig.max(0.0).sqrt()).collect();
    v_cols
        .par_chunks_mut(cols)
        .enumerate()
        .for_each(|(a, v_col)| {
            let sigma = sigmas[a];
            if !sigma.is_finite() || sigma <= 1e-30 {
                return;
            }
            let inv_sigma = (1.0 / sigma) as f32;
            for j in 0..l_dim {
                let coeff = (eigvecs[j * l_dim + a] as f32) * inv_sigma;
                if coeff != 0.0 {
                    let b_row = &b[j * cols..(j + 1) * cols];
                    for (dst, &bv) in v_col.iter_mut().zip(b_row.iter()) {
                        *dst += coeff * bv;
                    }
                }
            }
        });

    // Split each singular value sigma across L and R as sqrt(sigma) * U and
    // sqrt(sigma) * V^T for balanced FP16 dynamic range.
    for a in 0..k {
        let sigma = sigmas[a];
        let split = if sigma.is_finite() && sigma > 0.0 {
            sigma.sqrt() as f32
        } else {
            0.0
        };
        for i in 0..rows {
            l_out[i * rank + a] = u_cols[a * rows + i] * split;
        }
        for c_idx in 0..cols {
            r_out[a * cols + c_idx] = v_cols[a * cols + c_idx] * split;
        }
    }
    Ok((l_out, r_out))
}

/// Quantize a 2D weight matrix `[rows, cols]` with SVDQuant W4A4: a deterministic FP16
/// rank-`r` low-rank branch plus a symmetric signed INT4 residual quantized with per-row
/// FP32 scales.
pub fn quantize_svdquant_w4a4(
    weights: &[f32],
    rows: usize,
    cols: usize,
    rank: usize,
) -> Result<SvdQuantW4A4Result> {
    validate_svdquant_rank(rank)?;
    ensure!(rows > 0, "SVDQuant rows must be > 0");
    ensure!(cols > 0, "SVDQuant cols must be > 0");
    let expected = rows
        .checked_mul(cols)
        .ok_or_else(|| anyhow::anyhow!("SVDQuant shape {rows}x{cols} overflow"))?;
    ensure!(
        weights.len() == expected,
        "SVDQuant weight length {} != rows({rows}) * cols({cols})",
        weights.len()
    );
    ensure!(
        weights.iter().all(|v| v.is_finite()),
        "SVDQuant weight contains NaN/Inf"
    );

    let (l_f32, r_f32) = randomized_truncated_svd(weights, rows, cols, rank)?;
    let l_f16: Vec<f16> = l_f32.iter().map(|&v| f16::from_f32(v)).collect();
    let r_f16: Vec<f16> = r_f32.iter().map(|&v| f16::from_f32(v)).collect();
    ensure!(
        l_f16.iter().all(|v| v.to_f32().is_finite()),
        "SVDQuant L factor overflowed FP16"
    );
    ensure!(
        r_f16.iter().all(|v| v.to_f32().is_finite()),
        "SVDQuant R factor overflowed FP16"
    );

    let mut low_rank = vec![0.0f32; expected];
    add_low_rank_f16_product(&l_f16, &r_f16, rows, cols, rank, &mut low_rank)?;
    let mut residual = vec![0.0f32; expected];
    for ((dst, &w), &lr) in residual.iter_mut().zip(weights.iter()).zip(low_rank.iter()) {
        *dst = w - lr;
        ensure!(
            dst.is_finite(),
            "SVDQuant residual overflowed FP32 during low-rank subtraction"
        );
    }
    let (packed_q, scales) = quantize_w4_symmetric_per_row(&residual, rows, cols)?;
    let mut result = SvdQuantW4A4Result {
        rows,
        cols,
        rank,
        packed_cols: cols.div_ceil(2),
        packed_q,
        scales,
        l_f16,
        r_f16,
        psnr_db: 0.0,
        sqnr_db: 0.0,
        max_abs_err: 0.0,
    };
    let reconstructed = reconstruct_svdquant_w4a4(&result)?;
    let (psnr_db, sqnr_db, max_abs_err) = distortion_metrics(weights, &reconstructed)?;
    result.psnr_db = psnr_db;
    result.sqnr_db = sqnr_db;
    result.max_abs_err = max_abs_err;
    Ok(result)
}

fn f16_slice_to_le_bytes(values: &[f16]) -> Vec<u8> {
    values
        .iter()
        .flat_map(|v| v.to_le_bytes())
        .collect::<Vec<u8>>()
}

#[derive(Debug, Clone)]
struct InputTensorEntry {
    name: String,
    dtype: String,
    shape: Vec<usize>,
    start: usize,
    end: usize,
}

fn read_single_safetensors_header(
    path: &Path,
) -> Result<(u64, BTreeMap<String, String>, Vec<InputTensorEntry>)> {
    let mut file = File::open(path).with_context(|| format!("open {}", path.display()))?;
    let mut hlen_buf = [0u8; 8];
    file.read_exact(&mut hlen_buf)
        .with_context(|| format!("read safetensors header length {}", path.display()))?;
    let hlen = u64::from_le_bytes(hlen_buf) as usize;
    ensure!(
        hlen > 0 && hlen < 128 * 1024 * 1024,
        "invalid header length {hlen}"
    );
    let mut hdr_bytes = vec![0u8; hlen];
    file.read_exact(&mut hdr_bytes)?;
    let header: Value = serde_json::from_slice(&hdr_bytes)?;
    let obj = header
        .as_object()
        .context("safetensors header is not a JSON object")?;

    let mut metadata = BTreeMap::new();
    if let Some(meta_obj) = obj.get("__metadata__").and_then(Value::as_object) {
        for (k, v) in meta_obj {
            if let Some(s) = v.as_str() {
                metadata.insert(k.clone(), s.to_owned());
            }
        }
    }

    let mut entries = Vec::with_capacity(obj.len());
    for (k, v) in obj {
        if k == "__metadata__" {
            continue;
        }
        let dtype = v
            .get("dtype")
            .and_then(Value::as_str)
            .context("missing tensor dtype")?
            .to_owned();
        let shape: Vec<usize> = v
            .get("shape")
            .and_then(Value::as_array)
            .context("missing tensor shape")?
            .iter()
            .map(|x| x.as_u64().unwrap_or(0) as usize)
            .collect();
        let offs = v
            .get("data_offsets")
            .and_then(Value::as_array)
            .context("missing data_offsets")?;
        ensure!(offs.len() == 2, "invalid data_offsets for {k}");
        let start = offs[0].as_u64().unwrap_or(0) as usize;
        let end = offs[1].as_u64().unwrap_or(0) as usize;
        entries.push(InputTensorEntry {
            name: k.clone(),
            dtype,
            shape,
            start,
            end,
        });
    }
    entries.sort_by(|a, b| a.start.cmp(&b.start).then_with(|| a.name.cmp(&b.name)));
    Ok((8 + hlen as u64, metadata, entries))
}

fn decode_to_f32(dtype: &str, bytes: &[u8], name: &str) -> Result<Vec<f32>> {
    match dtype {
        "F32" => {
            ensure!(bytes.len().is_multiple_of(4), "unaligned F32 tensor {name}");
            Ok(bytes
                .par_chunks_exact(4)
                .map(|c| f32::from_le_bytes([c[0], c[1], c[2], c[3]]))
                .collect())
        }
        "BF16" => {
            ensure!(
                bytes.len().is_multiple_of(2),
                "unaligned BF16 tensor {name}"
            );
            Ok(bytes
                .par_chunks_exact(2)
                .map(|c| bf16::from_le_bytes([c[0], c[1]]).to_f32())
                .collect())
        }
        "F16" => {
            ensure!(bytes.len().is_multiple_of(2), "unaligned F16 tensor {name}");
            Ok(bytes
                .par_chunks_exact(2)
                .map(|c| f16::from_le_bytes([c[0], c[1]]).to_f32())
                .collect())
        }
        other => bail!("unsupported floating dtype {other} for media tensor {name}"),
    }
}

fn validate_media_quant_config(cfg: &MediaQuantConfig) -> Result<()> {
    if let MediaQuantFormat::SvdQuantW4A4 { rank } = cfg.format {
        validate_svdquant_rank(rank)?;
    }
    Ok(())
}

/// Analyze a single `.safetensors` DiT or text-encoder file without writing output.
pub fn analyze_media_safetensors(input: &Path, cfg: &MediaQuantConfig) -> Result<MediaQuantPlan> {
    validate_media_quant_config(cfg)?;
    let (_data_base, _meta, entries) = read_single_safetensors_header(input)?;
    let mut quantized_tensors = 0usize;
    let mut preserved_tensors = 0usize;
    let mut input_payload_bytes = 0u64;
    let mut estimated_output_payload_bytes = 0u64;

    for e in &entries {
        let len = (e.end - e.start) as u64;
        input_payload_bytes += len;
        if should_quantize_media_tensor(&e.name, &e.dtype, &e.shape, cfg) {
            quantized_tensors += 1;
            let (rows_u, cols_u) = effective_matrix_dims(&e.shape);
            let rows = rows_u as u64;
            let cols = cols_u as u64;
            // 1 byte per weight + FP32 scale(s) + ~72 bytes comfy_quant JSON
            match cfg.format {
                MediaQuantFormat::W8A8Int8ConvRot { .. } => {
                    estimated_output_payload_bytes += rows
                        .saturating_mul(cols)
                        .saturating_add(rows.saturating_mul(4) + 72);
                }
                MediaQuantFormat::Fp8E4M3Scaled => {
                    estimated_output_payload_bytes +=
                        rows.saturating_mul(cols).saturating_add(4 + 32);
                }
                MediaQuantFormat::SvdQuantW4A4 { rank } => {
                    let packed_cols = cols_u.div_ceil(2) as u64;
                    let rank_u = rank as u64;
                    let residual_bytes = rows.saturating_mul(packed_cols);
                    let scale_bytes = rows.saturating_mul(4);
                    let l_bytes = rows.saturating_mul(rank_u.saturating_mul(2));
                    let r_bytes = cols.saturating_mul(rank_u.saturating_mul(2));
                    estimated_output_payload_bytes += residual_bytes
                        .saturating_add(scale_bytes)
                        .saturating_add(l_bytes)
                        .saturating_add(r_bytes)
                        .saturating_add(120);
                }
            }
        } else {
            preserved_tensors += 1;
            estimated_output_payload_bytes += len;
        }
    }

    Ok(MediaQuantPlan {
        input_path: input.display().to_string(),
        format: cfg.format.id().to_owned(),
        total_tensors: entries.len(),
        quantized_tensors,
        preserved_tensors,
        input_payload_bytes,
        estimated_output_payload_bytes,
    })
}

struct OutTensorSpec {
    name: String,
    dtype: &'static str,
    shape: Vec<usize>,
    byte_len: usize,
    comfy_quant_json: Option<Vec<u8>>,
}

struct HashingWriter<W: Write> {
    inner: W,
    hasher: Sha256,
    written: u64,
}

impl<W: Write> HashingWriter<W> {
    fn new(inner: W) -> Self {
        Self {
            inner,
            hasher: Sha256::new(),
            written: 0,
        }
    }

    fn write_all_hashed(&mut self, buf: &[u8]) -> Result<()> {
        self.inner.write_all(buf)?;
        self.hasher.update(buf);
        self.written += buf.len() as u64;
        Ok(())
    }

    fn finish(mut self) -> Result<(u64, String)> {
        self.inner.flush()?;
        Ok((self.written, hex::encode(self.hasher.finalize())))
    }
}

/// Resolve output `.safetensors` path from `--output` (either a direct `.safetensors` file path
/// or an output directory).
pub fn resolve_media_output_path(input: &Path, output: &Path, format: MediaQuantFormat) -> PathBuf {
    if output
        .extension()
        .and_then(|s| s.to_str())
        .is_some_and(|e| e.eq_ignore_ascii_case("safetensors"))
    {
        return output.to_path_buf();
    }
    let stem = input
        .file_stem()
        .and_then(|s| s.to_str())
        .unwrap_or("model");
    let clean_stem = stem
        .trim_end_matches("_bf16")
        .trim_end_matches("_fp16")
        .trim_end_matches("-bf16")
        .trim_end_matches("-fp16");
    output.join(format!(
        "{clean_stem}_{}.safetensors",
        format.filename_suffix()
    ))
}

/// Stream-quantize a single `.safetensors` DiT or text-encoder checkpoint into a ComfyUI- and
/// `dubu`-compatible speed-first `W8A8 INT8 (convrot)` or `FP8 E4M3FN` safetensors file.
///
/// Writes atomically via a temporary sibling `.tmp` file, computes the exact output SHA-256 while
/// streaming (no second read pass), and measures weight reconstruction PSNR / SQNR.
pub fn quantize_media_safetensors(
    input: &Path,
    output: &Path,
    cfg: &MediaQuantConfig,
) -> Result<MediaQuantReport> {
    validate_media_quant_config(cfg)?;
    let input_bytes = std::fs::metadata(input)
        .with_context(|| format!("stat {}", input.display()))?
        .len();
    let (data_base, mut metadata, entries) = read_single_safetensors_header(input)?;

    if let Some(parent) = output.parent()
        && !parent.as_os_str().is_empty()
    {
        std::fs::create_dir_all(parent)?;
    }

    // Pass 1: Build exact deterministic output safetensors header so we can stream payloads in
    // one sequential pass without holding the whole model in RAM.
    let mut out_specs: Vec<OutTensorSpec> = Vec::with_capacity(entries.len() * 2);
    let mut plan_is_quant: Vec<Option<usize>> = Vec::with_capacity(entries.len());

    for e in &entries {
        if should_quantize_media_tensor(&e.name, &e.dtype, &e.shape, cfg) {
            let (rows, cols) = effective_matrix_dims(&e.shape);
            let scale_shape = if e.shape.len() == 3 {
                vec![e.shape[0], e.shape[1], 1]
            } else {
                vec![rows, 1]
            };
            let prefix = e.name.strip_suffix(".weight").unwrap_or(&e.name);
            match cfg.format {
                MediaQuantFormat::W8A8Int8ConvRot { group_size } => {
                    let g = select_convrot_group_size(cols, group_size)
                        .context("selected tensor must have valid convrot group size")?;
                    plan_is_quant.push(Some(g));
                    let cq_json = json!({
                        "format": "int8_tensorwise",
                        "convrot": true,
                        "convrot_groupsize": g,
                    })
                    .to_string()
                    .into_bytes();
                    out_specs.push(OutTensorSpec {
                        name: e.name.clone(),
                        dtype: "I8",
                        shape: e.shape.clone(),
                        byte_len: rows * cols,
                        comfy_quant_json: None,
                    });
                    out_specs.push(OutTensorSpec {
                        name: format!("{prefix}.weight_scale"),
                        dtype: "F32",
                        shape: scale_shape,
                        byte_len: rows * 4,
                        comfy_quant_json: None,
                    });
                    out_specs.push(OutTensorSpec {
                        name: format!("{prefix}.comfy_quant"),
                        dtype: "U8",
                        shape: vec![cq_json.len()],
                        byte_len: cq_json.len(),
                        comfy_quant_json: Some(cq_json),
                    });
                }
                MediaQuantFormat::Fp8E4M3Scaled => {
                    plan_is_quant.push(Some(0));
                    let cq_json = json!({
                        "format": "float8_e4m3fn",
                    })
                    .to_string()
                    .into_bytes();
                    out_specs.push(OutTensorSpec {
                        name: e.name.clone(),
                        dtype: "F8_E4M3",
                        shape: e.shape.clone(),
                        byte_len: rows * cols,
                        comfy_quant_json: None,
                    });
                    out_specs.push(OutTensorSpec {
                        name: format!("{prefix}.weight_scale"),
                        dtype: "F32",
                        shape: vec![],
                        byte_len: 4,
                        comfy_quant_json: None,
                    });
                    out_specs.push(OutTensorSpec {
                        name: format!("{prefix}.comfy_quant"),
                        dtype: "U8",
                        shape: vec![cq_json.len()],
                        byte_len: cq_json.len(),
                        comfy_quant_json: Some(cq_json),
                    });
                }
                MediaQuantFormat::SvdQuantW4A4 { rank } => {
                    validate_svdquant_rank(rank)?;
                    plan_is_quant.push(Some(rank));
                    let packed_cols = cols.div_ceil(2);
                    let packed_shape = if e.shape.len() == 3 {
                        vec![e.shape[0], e.shape[1], packed_cols]
                    } else {
                        vec![rows, packed_cols]
                    };
                    let cq_json = json!({
                        "format": "svdquant_w4a4",
                        "rank": rank,
                        "weight_bits": 4,
                        "symmetric": true,
                        "weight_scale": "per_row_f32",
                        "low_rank_dtype": "f16",
                    })
                    .to_string()
                    .into_bytes();
                    out_specs.push(OutTensorSpec {
                        name: e.name.clone(),
                        dtype: "U8",
                        shape: packed_shape,
                        byte_len: rows * packed_cols,
                        comfy_quant_json: None,
                    });
                    out_specs.push(OutTensorSpec {
                        name: format!("{prefix}.weight_scale"),
                        dtype: "F32",
                        shape: scale_shape,
                        byte_len: rows * 4,
                        comfy_quant_json: None,
                    });
                    out_specs.push(OutTensorSpec {
                        name: format!("{prefix}.svd_l"),
                        dtype: "F16",
                        shape: vec![rows, rank],
                        byte_len: rows * rank * 2,
                        comfy_quant_json: None,
                    });
                    out_specs.push(OutTensorSpec {
                        name: format!("{prefix}.svd_r"),
                        dtype: "F16",
                        shape: vec![rank, cols],
                        byte_len: rank * cols * 2,
                        comfy_quant_json: None,
                    });
                    out_specs.push(OutTensorSpec {
                        name: format!("{prefix}.comfy_quant"),
                        dtype: "U8",
                        shape: vec![cq_json.len()],
                        byte_len: cq_json.len(),
                        comfy_quant_json: Some(cq_json),
                    });
                }
            }
        } else {
            plan_is_quant.push(None);
            let static_dtype: &'static str = match e.dtype.as_str() {
                "F32" => "F32",
                "F16" => "F16",
                "BF16" => "BF16",
                "I8" => "I8",
                "U8" => "U8",
                "I16" => "I16",
                "U16" => "U16",
                "I32" => "I32",
                "U32" => "U32",
                "I64" => "I64",
                "U64" => "U64",
                "F64" => "F64",
                "F8_E4M3" => "F8_E4M3",
                "F8_E5M2" => "F8_E5M2",
                "BOOL" => "BOOL",
                other => bail!(
                    "unsupported passthrough safetensors dtype {other} for {}",
                    e.name
                ),
            };
            out_specs.push(OutTensorSpec {
                name: e.name.clone(),
                dtype: static_dtype,
                shape: e.shape.clone(),
                byte_len: e.end - e.start,
                comfy_quant_json: None,
            });
        }
    }

    metadata.insert("dubu.quant_recipe".into(), "media-speed".into());
    metadata.insert("dubu.quant_format".into(), cfg.format.id().into());
    if let MediaQuantFormat::SvdQuantW4A4 { rank } = cfg.format {
        metadata.insert("dubu.svdquant_rank".into(), rank.to_string());
    }

    let mut header_map = Map::new();
    let mut meta_map = Map::new();
    for (k, v) in &metadata {
        meta_map.insert(k.clone(), Value::String(v.clone()));
    }
    header_map.insert("__metadata__".into(), Value::Object(meta_map));

    let mut offset = 0usize;
    for spec in &out_specs {
        let next = offset + spec.byte_len;
        header_map.insert(
            spec.name.clone(),
            json!({
                "dtype": spec.dtype,
                "shape": spec.shape,
                "data_offsets": [offset, next],
            }),
        );
        offset = next;
    }
    let header_bytes = serde_json::to_vec(&Value::Object(header_map))?;
    let header_len_bytes = (header_bytes.len() as u64).to_le_bytes();

    // Pass 2: Stream tensor payloads through quantizer into atomic tmp file while hashing.
    let tmp_path = output.with_extension("safetensors.tmp");
    let out_file =
        File::create(&tmp_path).with_context(|| format!("create {}", tmp_path.display()))?;
    let mut writer = HashingWriter::new(BufWriter::with_capacity(8 * 1024 * 1024, out_file));
    writer.write_all_hashed(&header_len_bytes)?;
    writer.write_all_hashed(&header_bytes)?;

    let mut in_file = File::open(input)?;
    let mut spec_cursor = 0usize;
    let mut quantized_tensors = 0usize;
    let mut preserved_tensors = 0usize;
    let mut total_elems = 0u64;
    let mut total_err2 = 0.0f64;
    let mut total_sig2 = 0.0f64;
    let mut global_peak = 0.0f64;
    let mut worst_psnr = f64::INFINITY;
    let mut global_max_err = 0.0f32;
    let mut sample_tensors = Vec::new();

    for (entry, quant_opt) in entries.iter().zip(plan_is_quant.iter()) {
        in_file.seek(SeekFrom::Start(data_base + entry.start as u64))?;
        let mut raw = vec![0u8; entry.end - entry.start];
        in_file.read_exact(&mut raw)?;

        if let Some(group_size) = *quant_opt {
            quantized_tensors += 1;
            let (rows, cols) = effective_matrix_dims(&entry.shape);
            let f32_vals = decode_to_f32(&entry.dtype, &raw, &entry.name)?;

            let (reconstructed, used_group) = match cfg.format {
                MediaQuantFormat::W8A8Int8ConvRot { .. } => {
                    let (q_i8, scales) =
                        quantize_w8a8_int8_convrot(&f32_vals, rows, cols, group_size)?;
                    let q_bytes: &[u8] = bytemuck::cast_slice(&q_i8);
                    let scale_bytes: &[u8] = bytemuck::cast_slice(&scales);
                    writer.write_all_hashed(q_bytes)?;
                    writer.write_all_hashed(scale_bytes)?;
                    let cq = out_specs[spec_cursor + 2]
                        .comfy_quant_json
                        .as_deref()
                        .context("missing comfy_quant payload")?;
                    writer.write_all_hashed(cq)?;
                    spec_cursor += 3;
                    let recon =
                        dequantize_w8a8_int8_convrot(&q_i8, &scales, rows, cols, group_size)?;
                    (recon, Some(group_size))
                }
                MediaQuantFormat::Fp8E4M3Scaled => {
                    let (q_fp8, scale) = quantize_fp8_e4m3_scaled(&f32_vals);
                    writer.write_all_hashed(&q_fp8)?;
                    writer.write_all_hashed(&scale.to_le_bytes())?;
                    let cq = out_specs[spec_cursor + 2]
                        .comfy_quant_json
                        .as_deref()
                        .context("missing comfy_quant payload")?;
                    writer.write_all_hashed(cq)?;
                    spec_cursor += 3;
                    let recon = dequantize_fp8_e4m3_scaled(&q_fp8, scale);
                    (recon, None)
                }
                MediaQuantFormat::SvdQuantW4A4 { rank } => {
                    let result = quantize_svdquant_w4a4(&f32_vals, rows, cols, rank)?;
                    writer.write_all_hashed(&result.packed_q)?;
                    writer.write_all_hashed(bytemuck::cast_slice(&result.scales))?;
                    let l_bytes = f16_slice_to_le_bytes(&result.l_f16);
                    let r_bytes = f16_slice_to_le_bytes(&result.r_f16);
                    writer.write_all_hashed(&l_bytes)?;
                    writer.write_all_hashed(&r_bytes)?;
                    let cq = out_specs[spec_cursor + 4]
                        .comfy_quant_json
                        .as_deref()
                        .context("missing svdquant comfy_quant payload")?;
                    writer.write_all_hashed(cq)?;
                    spec_cursor += 5;
                    let recon = reconstruct_svdquant_w4a4(&result)?;
                    (recon, Some(rank))
                }
            };

            let stats = distortion_stats(&f32_vals, &reconstructed)?;
            let (psnr_db, sqnr_db, max_abs_err) =
                distortion_metrics_from_stats(&stats, f32_vals.len());
            total_elems += f32_vals.len() as u64;
            total_err2 += stats.sum_err2;
            total_sig2 += stats.sum_sig2;
            global_peak = global_peak.max(stats.max_ref);
            worst_psnr = worst_psnr.min(psnr_db);
            global_max_err = global_max_err.max(max_abs_err);

            if sample_tensors.len() < 12 {
                sample_tensors.push(MediaTensorStat {
                    name: entry.name.clone(),
                    shape: entry.shape.clone(),
                    src_dtype: entry.dtype.clone(),
                    dst_format: cfg.format.id().to_owned(),
                    group_size: used_group,
                    psnr_db,
                    sqnr_db,
                    max_abs_err,
                });
            }
        } else {
            preserved_tensors += 1;
            writer.write_all_hashed(&raw)?;
            spec_cursor += 1;
        }
    }

    ensure!(
        spec_cursor == out_specs.len(),
        "internal safetensors stream mismatch: wrote {spec_cursor} of {} specs",
        out_specs.len()
    );

    let (output_bytes, output_sha256) = writer.finish()?;
    std::fs::rename(&tmp_path, output)
        .with_context(|| format!("rename {} -> {}", tmp_path.display(), output.display()))?;

    let aggregate_psnr_db = if total_elems == 0 || total_err2 <= 1e-30 {
        120.0
    } else {
        let mse = total_err2 / (total_elems as f64);
        20.0 * global_peak.max(1e-12).log10() - 10.0 * mse.log10()
    };
    let aggregate_sqnr_db = if total_elems == 0 || total_err2 <= 1e-30 {
        120.0
    } else {
        10.0 * (total_sig2.max(1e-30) / total_err2).log10()
    };

    let report = MediaQuantReport {
        recipe: "media-speed".to_owned(),
        format: cfg.format.id().to_owned(),
        input_path: input.display().to_string(),
        output_path: output.display().to_string(),
        input_bytes,
        output_bytes,
        output_sha256,
        total_tensors: entries.len(),
        quantized_tensors,
        preserved_tensors,
        aggregate_psnr_db,
        aggregate_sqnr_db,
        worst_tensor_psnr_db: if worst_psnr.is_finite() {
            worst_psnr
        } else {
            120.0
        },
        max_abs_err: global_max_err,
        sample_tensors,
    };

    if cfg.write_receipt {
        let receipt_path = output.with_extension("receipt.json");
        let receipt_bytes = serde_json::to_vec_pretty(&report)?;
        std::fs::write(&receipt_path, receipt_bytes)?;
    }

    Ok(report)
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Reference dense `H_G = kron(H4, ...) / sqrt(G)` matching `comfy_kitchen.tensor.int8_utils`.
    fn dense_regular_hadamard(size: usize) -> Vec<Vec<f32>> {
        let h4: Vec<Vec<f32>> = vec![
            vec![1.0, 1.0, 1.0, -1.0],
            vec![1.0, 1.0, -1.0, 1.0],
            vec![1.0, -1.0, 1.0, 1.0],
            vec![-1.0, 1.0, 1.0, 1.0],
        ];
        let mut h = h4.clone();
        let mut cur = 4usize;
        while cur < size {
            let next = cur * 4;
            let mut out = vec![vec![0.0f32; next]; next];
            for i in 0..cur {
                for j in 0..cur {
                    for a in 0..4 {
                        for b in 0..4 {
                            out[i * 4 + a][j * 4 + b] = h[i][j] * h4[a][b];
                        }
                    }
                }
            }
            h = out;
            cur = next;
        }
        let inv = 1.0 / (size as f32).sqrt();
        for row in &mut h {
            for v in row.iter_mut() {
                *v *= inv;
            }
        }
        h
    }

    fn lcg_gaussianish(n: usize, seed: u64) -> Vec<f32> {
        let mut st = seed;
        let mut next_u = || -> f32 {
            st = st
                .wrapping_mul(6364136223846793005)
                .wrapping_add(1442695040888963407);
            (((st >> 40) as f32) / ((1u32 << 24) as f32)) - 0.5
        };
        (0..n)
            .map(|_| (next_u() + next_u() + next_u() + next_u()) * 0.5)
            .collect()
    }

    #[test]
    fn regular_hadamard_butterfly_matches_dense_comfy_kitchen_matrix() {
        for g in [4usize, 16, 64, 256] {
            let h = dense_regular_hadamard(g);
            let x = lcg_gaussianish(g, 0xCAFE_0000 + g as u64);
            let mut y_fast = x.clone();
            apply_regular_hadamard_block_inplace(&mut y_fast).unwrap();

            let mut y_dense = vec![0.0f32; g];
            for (col, dst) in y_dense.iter_mut().enumerate() {
                let mut acc = 0.0f32;
                for (row, &xv) in x.iter().enumerate() {
                    acc += xv * h[row][col];
                }
                *dst = acc;
            }
            for i in 0..g {
                assert!(
                    (y_fast[i] - y_dense[i]).abs() < 1e-4,
                    "G={g} idx={i}: fast={} dense={}",
                    y_fast[i],
                    y_dense[i]
                );
            }
            // Self-inverse check: H_G @ H_G = I
            apply_regular_hadamard_block_inplace(&mut y_fast).unwrap();
            for i in 0..g {
                assert!(
                    (y_fast[i] - x[i]).abs() < 1e-4,
                    "G={g} roundtrip idx={i}: {} vs {}",
                    y_fast[i],
                    x[i]
                );
            }
        }
    }

    #[test]
    fn w8a8_int8_convrot_preserves_high_psnr_and_tames_outliers() {
        let (rows, cols) = (256usize, 512usize);
        let mut weights = lcg_gaussianish(rows * cols, 42);
        // Inject heavy DiT channel outliers (25x normal magnitude)
        for r in 0..rows {
            weights[r * cols + 7] = if r % 2 == 0 { 12.5 } else { -12.5 };
        }
        let (q, scales) = quantize_w8a8_int8_convrot(&weights, rows, cols, 256).unwrap();
        let recon = dequantize_w8a8_int8_convrot(&q, &scales, rows, cols, 256).unwrap();
        let (psnr, sqnr, max_err) = distortion_metrics(&weights, &recon).unwrap();
        assert!(
            psnr > 42.0,
            "expected PSNR > 42 dB with convrot, got {psnr:.2}"
        );
        assert!(
            sqnr > 34.0,
            "expected SQNR > 34 dB with convrot, got {sqnr:.2}"
        );
        assert!(max_err < 0.15, "max_err too high: {max_err}");
    }

    #[test]
    fn fp8_e4m3fn_encoding_and_quantization_roundtrip() {
        assert_eq!(f32_to_fp8_e4m3fn(0.0), 0x00);
        assert_eq!(f32_to_fp8_e4m3fn(-0.0), 0x80);
        assert_eq!(f32_to_fp8_e4m3fn(1.0), 0x38);
        assert_eq!(f32_to_fp8_e4m3fn(-1.0), 0xB8);
        assert_eq!(f32_to_fp8_e4m3fn(448.0), 0x7E);
        assert_eq!(f32_to_fp8_e4m3fn(1000.0), 0x7E);
        assert_eq!(f32_to_fp8_e4m3fn(-1000.0), 0xFE);
        assert!((fp8_e4m3fn_to_f32(f32_to_fp8_e4m3fn(3.5)) - 3.5).abs() < 1e-6);

        let weights = lcg_gaussianish(256 * 256, 77);
        let (q, scale) = quantize_fp8_e4m3_scaled(&weights);
        let recon = dequantize_fp8_e4m3_scaled(&q, scale);
        let (psnr, sqnr, _) = distortion_metrics(&weights, &recon).unwrap();
        assert!(psnr > 32.0, "FP8 PSNR too low: {psnr:.2}");
        assert!(sqnr > 24.0, "FP8 SQNR too low: {sqnr:.2}");
    }

    #[test]
    fn selective_policy_quantizes_dit_linears_and_preserves_sensitive_layers() {
        let cfg = MediaQuantConfig::default();
        assert!(should_quantize_media_tensor(
            "blocks.0.self_attn.q.weight",
            "BF16",
            &[3072, 3072],
            &cfg
        ));
        assert!(should_quantize_media_tensor(
            "blocks.0.ffn.0.weight",
            "F16",
            &[14336, 3072],
            &cfg
        ));
        // Norms, biases, embeddings, time/final/conv/1D must stay unquantized
        assert!(!should_quantize_media_tensor(
            "blocks.0.norm1.weight",
            "BF16",
            &[3072],
            &cfg
        ));
        assert!(!should_quantize_media_tensor(
            "blocks.0.self_attn.q.bias",
            "BF16",
            &[3072],
            &cfg
        ));
        assert!(!should_quantize_media_tensor(
            "time_embedding.0.weight",
            "BF16",
            &[3072, 256],
            &cfg
        ));
        assert!(!should_quantize_media_tensor(
            "final_layer.linear.weight",
            "BF16",
            &[512, 3072],
            &cfg
        ));
        assert!(!should_quantize_media_tensor(
            "patch_embedding.weight",
            "BF16",
            &[3072, 48, 1, 2, 2],
            &cfg
        ));
    }

    #[test]
    fn streaming_safetensors_roundtrip_emits_comfy_quant_and_receipt() {
        let tmp = tempfile::tempdir().unwrap();
        let in_path = tmp.path().join("mini_dit_bf16.safetensors");
        let out_int8 = tmp.path().join("mini_dit_int8_convrot.safetensors");
        let out_fp8 = tmp.path().join("mini_dit_fp8_e4m3fn_scaled.safetensors");

        let linear_f32 = lcg_gaussianish(256 * 512, 99);
        let linear_bf16: Vec<u8> = linear_f32
            .iter()
            .flat_map(|&v| bf16::from_f32(v).to_le_bytes())
            .collect();
        let norm_bf16: Vec<u8> = vec![1.0f32; 256]
            .into_iter()
            .flat_map(|v| bf16::from_f32(v).to_le_bytes())
            .collect();
        let time_bf16: Vec<u8> = vec![0.25f32; 256 * 256]
            .into_iter()
            .flat_map(|v| bf16::from_f32(v).to_le_bytes())
            .collect();

        let off0 = 0usize;
        let off1 = linear_bf16.len();
        let off2 = off1 + norm_bf16.len();
        let off3 = off2 + time_bf16.len();
        let hdr = serde_json::to_vec(&json!({
            "__metadata__": { "format": "pt" },
            "blocks.0.attn.to_q.weight": { "dtype": "BF16", "shape": [256, 512], "data_offsets": [off0, off1] },
            "blocks.0.norm1.weight": { "dtype": "BF16", "shape": [256], "data_offsets": [off1, off2] },
            "time_embed.0.weight": { "dtype": "BF16", "shape": [256, 256], "data_offsets": [off2, off3] }
        }))
        .unwrap();
        let mut raw_file = Vec::new();
        raw_file.extend_from_slice(&(hdr.len() as u64).to_le_bytes());
        raw_file.extend_from_slice(&hdr);
        raw_file.extend_from_slice(&linear_bf16);
        raw_file.extend_from_slice(&norm_bf16);
        raw_file.extend_from_slice(&time_bf16);
        std::fs::write(&in_path, &raw_file).unwrap();

        // 1) W8A8 INT8 ConvRot
        let cfg_int8 = MediaQuantConfig::default();
        let plan = analyze_media_safetensors(&in_path, &cfg_int8).unwrap();
        assert_eq!(plan.quantized_tensors, 1);
        assert_eq!(plan.preserved_tensors, 2);

        let rep = quantize_media_safetensors(&in_path, &out_int8, &cfg_int8).unwrap();
        assert_eq!(rep.quantized_tensors, 1);
        assert_eq!(rep.preserved_tensors, 2);
        assert_eq!(rep.output_sha256.len(), 64);
        assert!(
            rep.aggregate_psnr_db > 45.0,
            "psnr={}",
            rep.aggregate_psnr_db
        );
        assert!(out_int8.with_extension("receipt.json").is_file());

        // Inspect emitted safetensors header matches ComfyUI `int8_tensorwise` + `convrot` contract
        let (base, meta, entries) = read_single_safetensors_header(&out_int8).unwrap();
        assert_eq!(
            meta.get("dubu.quant_recipe").map(String::as_str),
            Some("media-speed")
        );
        assert_eq!(
            meta.get("dubu.quant_format").map(String::as_str),
            Some("w8a8-int8-convrot")
        );
        let w = entries
            .iter()
            .find(|e| e.name == "blocks.0.attn.to_q.weight")
            .unwrap();
        assert_eq!(w.dtype, "I8");
        assert_eq!(w.shape, vec![256, 512]);
        let ws = entries
            .iter()
            .find(|e| e.name == "blocks.0.attn.to_q.weight_scale")
            .unwrap();
        assert_eq!(ws.dtype, "F32");
        assert_eq!(ws.shape, vec![256, 1]);
        let cq = entries
            .iter()
            .find(|e| e.name == "blocks.0.attn.to_q.comfy_quant")
            .unwrap();
        assert_eq!(cq.dtype, "U8");
        let mut f = File::open(&out_int8).unwrap();
        f.seek(SeekFrom::Start(base + cq.start as u64)).unwrap();
        let mut cq_bytes = vec![0u8; cq.end - cq.start];
        f.read_exact(&mut cq_bytes).unwrap();
        let cq_val: Value = serde_json::from_slice(&cq_bytes).unwrap();
        assert_eq!(cq_val["format"], "int8_tensorwise");
        assert_eq!(cq_val["convrot"], true);
        assert_eq!(cq_val["convrot_groupsize"], 256);

        // 2) FP8 E4M3FN Scaled
        let cfg_fp8 = MediaQuantConfig {
            format: MediaQuantFormat::Fp8E4M3Scaled,
            ..MediaQuantConfig::default()
        };
        let rep_fp8 = quantize_media_safetensors(&in_path, &out_fp8, &cfg_fp8).unwrap();
        assert_eq!(rep_fp8.quantized_tensors, 1);
        assert!(rep_fp8.aggregate_psnr_db > 32.0);
        let (_, _, entries_fp8) = read_single_safetensors_header(&out_fp8).unwrap();
        let w_fp8 = entries_fp8
            .iter()
            .find(|e| e.name == "blocks.0.attn.to_q.weight")
            .unwrap();
        assert_eq!(w_fp8.dtype, "F8_E4M3");
        let ws_fp8 = entries_fp8
            .iter()
            .find(|e| e.name == "blocks.0.attn.to_q.weight_scale")
            .unwrap();
        assert_eq!(ws_fp8.dtype, "F32");
        assert!(ws_fp8.shape.is_empty());
    }

    #[test]
    fn magi2_moe_expert_policy_skip_list_and_3d_roundtrip() {
        let cfg = MediaQuantConfig::default();
        // 3D MoE experts and DiT linears must be quantized
        assert!(should_quantize_media_tensor(
            "block.layers.2.mlp.moe_mlp.W_gate_up",
            "BF16",
            &[4, 512, 256],
            &cfg
        ));
        assert!(should_quantize_media_tensor(
            "block.layers.2.mlp.moe_mlp.W_down",
            "BF16",
            &[4, 256, 512],
            &cfg
        ));
        assert!(should_quantize_media_tensor(
            "block.layers.0.attention.linear_qkv.weight",
            "BF16",
            &[1024, 512],
            &cfg
        ));
        // Skip-list: mHC, router, expert_bias, sinks, norms, linear_g, pre/post adapters
        for skip in [
            "block.layers.2.mhc_attn.proj.weight",
            "block.layers.2.mhc_mlp.bias",
            "block.layers.2.mlp.moe_mlp.router.weight",
            "block.layers.2.mlp.moe_mlp.router.expert_bias",
            "block.layers.2.attention.sinks",
            "block.layers.2.attention.linear_g.weight",
            "block.layers.2.attention.q_norm.weight",
            "block.layers.2.attention.k_norm.weight",
            "block.layers.2.mlp.pre_norm.weight",
            "pre_adapter.video_embedder.weight",
            "pre_adapter.audio_embedder.weight",
            "pre_adapter.text_embedder.weight",
            "post_adapter.final_linear_video.weight",
            "post_adapter.final_linear_audio.weight",
            "block.layers.2.mlp.moe_mlp.gate",
        ] {
            assert!(
                !should_quantize_media_tensor(skip, "F32", &[512, 512], &cfg),
                "MAGI-2 tensor must stay unquantized: {skip}"
            );
        }

        // Streaming roundtrip on synthetic 3D W_gate_up + W_down + skipped router/mHC
        let tmp = tempfile::tempdir().unwrap();
        let in_path = tmp.path().join("magi2_mini.safetensors");
        let out_i8 = tmp.path().join("magi2_mini_int8.safetensors");
        let out_fp8 = tmp.path().join("magi2_mini_fp8.safetensors");

        let e_gu = lcg_gaussianish(2 * 256 * 256, 101);
        let e_dn = lcg_gaussianish(2 * 256 * 256, 202);
        let mhc = lcg_gaussianish(256 * 256, 303);
        let router = lcg_gaussianish(256 * 256, 404);
        let to_bf16 = |v: &[f32]| -> Vec<u8> {
            v.iter()
                .flat_map(|&x| bf16::from_f32(x).to_le_bytes())
                .collect()
        };
        let b_gu = to_bf16(&e_gu);
        let b_dn = to_bf16(&e_dn);
        let b_mhc = to_bf16(&mhc);
        let b_rt = to_bf16(&router);
        let o1 = b_gu.len();
        let o2 = o1 + b_dn.len();
        let o3 = o2 + b_mhc.len();
        let o4 = o3 + b_rt.len();
        let hdr = serde_json::to_vec(&json!({
            "block.layers.2.mlp.moe_mlp.W_gate_up": { "dtype": "BF16", "shape": [2, 256, 256], "data_offsets": [0, o1] },
            "block.layers.2.mlp.moe_mlp.W_down": { "dtype": "BF16", "shape": [2, 256, 256], "data_offsets": [o1, o2] },
            "block.layers.2.mhc_attn.proj.weight": { "dtype": "BF16", "shape": [256, 256], "data_offsets": [o2, o3] },
            "block.layers.2.mlp.moe_mlp.router.weight": { "dtype": "BF16", "shape": [256, 256], "data_offsets": [o3, o4] }
        }))
        .unwrap();
        let mut raw = Vec::new();
        raw.extend_from_slice(&(hdr.len() as u64).to_le_bytes());
        raw.extend_from_slice(&hdr);
        raw.extend_from_slice(&b_gu);
        raw.extend_from_slice(&b_dn);
        raw.extend_from_slice(&b_mhc);
        raw.extend_from_slice(&b_rt);
        std::fs::write(&in_path, &raw).unwrap();

        let rep_i8 = quantize_media_safetensors(&in_path, &out_i8, &cfg).unwrap();
        assert_eq!(rep_i8.quantized_tensors, 2);
        assert_eq!(rep_i8.preserved_tensors, 2);
        assert!(rep_i8.aggregate_psnr_db > 45.0);
        let (_, _, entries_i8) = read_single_safetensors_header(&out_i8).unwrap();
        let w_gu = entries_i8
            .iter()
            .find(|e| e.name == "block.layers.2.mlp.moe_mlp.W_gate_up")
            .unwrap();
        assert_eq!(w_gu.dtype, "I8");
        assert_eq!(w_gu.shape, vec![2, 256, 256]);
        let ws_gu = entries_i8
            .iter()
            .find(|e| e.name == "block.layers.2.mlp.moe_mlp.W_gate_up.weight_scale")
            .unwrap();
        assert_eq!(ws_gu.dtype, "F32");
        assert_eq!(ws_gu.shape, vec![2, 256, 1]);

        let cfg_fp8 = MediaQuantConfig {
            format: MediaQuantFormat::Fp8E4M3Scaled,
            ..MediaQuantConfig::default()
        };
        let rep_fp8 = quantize_media_safetensors(&in_path, &out_fp8, &cfg_fp8).unwrap();
        assert_eq!(rep_fp8.quantized_tensors, 2);
        assert_eq!(rep_fp8.preserved_tensors, 2);
        assert!(rep_fp8.aggregate_psnr_db > 32.0);
    }

    #[test]
    fn svdquant_parse_rank_validation_and_ids() {
        for rank in [16usize, 32, 64] {
            let fmt = MediaQuantFormat::parse(&format!("svdquant-w4a4-r{rank}")).unwrap();
            assert_eq!(fmt, MediaQuantFormat::SvdQuantW4A4 { rank });
            assert_eq!(fmt, MediaQuantFormat::svdquant_w4a4(rank).unwrap());
            assert_eq!(fmt.id(), format!("svdquant-w4a4-r{rank}"));
            assert_eq!(fmt.filename_suffix(), format!("svdquant_w4a4_r{rank}"));
        }
        assert!(MediaQuantFormat::parse("svdquant-w4a4-r8").is_err());
        assert!(MediaQuantFormat::parse("svdquant-w4a4-r128").is_err());
        assert!(MediaQuantFormat::parse("svdquant-w4a4").is_err());
        assert!(MediaQuantFormat::parse("SVDQUANT-W4A4-R64").is_ok());
        assert!(MediaQuantFormat::svdquant_w4a4(0).is_err());
        assert!(MediaQuantFormat::svdquant_w4a4(24).is_err());
        assert!(validate_svdquant_rank(32).is_ok());
        assert!(validate_svdquant_rank(48).is_err());
    }

    #[test]
    fn w4_symmetric_packing_handles_odd_cols_and_zero_rows() {
        let rows = 3usize;
        let cols = 7usize;
        let mut mat = vec![0.0f32; rows * cols];
        for r in 0..rows {
            for c in 0..cols {
                mat[r * cols + c] = ((r * cols + c) as f32 - 7.0) * 0.4;
            }
        }
        // Row 1 is all zero to exercise zero-division-safe scaling.
        for c in 0..cols {
            mat[cols + c] = 0.0;
        }
        let (packed, scales) = quantize_w4_symmetric_per_row(&mat, rows, cols).unwrap();
        assert_eq!(packed.len(), rows * cols.div_ceil(2));
        assert_eq!(scales.len(), rows);
        assert!(scales.iter().all(|s| s.is_finite() && *s > 0.0));
        // Odd column count pads the high nibble of each row's final byte with zero.
        for r in 0..rows {
            assert_eq!(packed[(r + 1) * cols.div_ceil(2) - 1] & 0xF0, 0);
        }
        assert_eq!(scales[1], 1e-12);
        let recon = dequantize_w4_symmetric_per_row(&packed, &scales, rows, cols).unwrap();
        assert!(recon[cols..2 * cols].iter().all(|&v| v == 0.0));
        let (_, _, max_err) = distortion_metrics(&mat, &recon).unwrap();
        assert!(max_err < 0.4, "max_err={max_err}");

        // All-zero matrix stays zero and finite.
        let zeros = vec![0.0f32; 4 * 5];
        let (zp, zs) = quantize_w4_symmetric_per_row(&zeros, 4, 5).unwrap();
        assert!(zp.iter().all(|&b| b == 0));
        assert!(zs.iter().all(|&s| s == 1e-12));
        let zr = dequantize_w4_symmetric_per_row(&zp, &zs, 4, 5).unwrap();
        assert!(zr.iter().all(|&v| v == 0.0));
    }

    fn hadamard_basis(n: usize) -> Vec<f32> {
        debug_assert!(n.is_power_of_two());
        let inv = 1.0 / (n as f32).sqrt();
        let mut out = vec![0.0f32; n * n];
        for i in 0..n {
            for j in 0..n {
                let sign = if (i & j).count_ones() % 2 == 0 {
                    1.0
                } else {
                    -1.0
                };
                out[i * n + j] = sign * inv;
            }
        }
        out
    }

    #[test]
    fn svdquant_beats_naive_w4_and_improves_with_rank_on_outliers() {
        let n = 64usize;
        let had = hadamard_basis(n);
        let base = lcg_gaussianish(n * n, 0x5D_A4);
        let mut w: Vec<f32> = base.iter().map(|&v| v * 0.1).collect();
        // Dense rank-48 exponentially decaying spike stack (an outlier-spiked spectrum).
        for k in 0..48usize {
            let amp = 20.0f32 * 0.85f32.powi(k as i32);
            let u = &had[k * n..(k + 1) * n];
            for i in 0..n {
                let ui = u[i];
                let row = &mut w[i * n..(i + 1) * n];
                for (j, cell) in row.iter_mut().enumerate() {
                    *cell += amp * ui * u[j];
                }
            }
        }

        // Naive W4 without the low-rank branch.
        let (naive_q, naive_scales) = quantize_w4_symmetric_per_row(&w, n, n).unwrap();
        let naive_recon = dequantize_w4_symmetric_per_row(&naive_q, &naive_scales, n, n).unwrap();
        let (naive_psnr, _naive_sqnr, _) = distortion_metrics(&w, &naive_recon).unwrap();

        let r16 = quantize_svdquant_w4a4(&w, n, n, 16).unwrap();
        let r32 = quantize_svdquant_w4a4(&w, n, n, 32).unwrap();
        let r64 = quantize_svdquant_w4a4(&w, n, n, 64).unwrap();
        for (result, rank) in [(&r16, 16), (&r32, 32), (&r64, 64)] {
            assert_eq!(result.rows, n);
            assert_eq!(result.cols, n);
            assert_eq!(result.rank, rank);
            assert_eq!(result.packed_cols, n / 2);
            assert_eq!(result.packed_q.len(), n * result.packed_cols);
            assert_eq!(result.scales.len(), n);
            assert_eq!(result.l_f16.len(), n * rank);
            assert_eq!(result.r_f16.len(), rank * n);
            let recon = reconstruct_svdquant_w4a4(result).unwrap();
            let (psnr, sqnr, max_err) = distortion_metrics(&w, &recon).unwrap();
            assert!((psnr - result.psnr_db).abs() < 1e-9);
            assert!((sqnr - result.sqnr_db).abs() < 1e-9);
            assert!((max_err - result.max_abs_err).abs() < 1e-9);
        }
        assert!(
            r64.psnr_db >= r32.psnr_db && r32.psnr_db >= r16.psnr_db,
            "PSNR must be monotonic with rank: r16={:.2}, r32={:.2}, r64={:.2}",
            r16.psnr_db,
            r32.psnr_db,
            r64.psnr_db
        );
        assert!(
            r16.psnr_db > naive_psnr + 3.0,
            "SVDQuant r16 ({:.2} dB) must beat naive W4 ({naive_psnr:.2} dB)",
            r16.psnr_db
        );
        assert!(r16.sqnr_db > 10.0 && r64.sqnr_db > r16.sqnr_db);

        // Determinism: identical inputs reproduce identical packed/f16 factors.
        let repeat = quantize_svdquant_w4a4(&w, n, n, 16).unwrap();
        assert_eq!(repeat.packed_q, r16.packed_q);
        assert_eq!(repeat.scales, r16.scales);
        assert_eq!(repeat.l_f16, r16.l_f16);
        assert_eq!(repeat.r_f16, r16.r_f16);
    }

    #[test]
    fn svdquant_guards_invalid_inputs_odd_dims_and_zero_matrices() {
        let small = lcg_gaussianish(8 * 17, 17);
        assert!(quantize_svdquant_w4a4(&small, 8, 17, 8).is_err());
        assert!(quantize_svdquant_w4a4(&small, 8, 17, 128).is_err());
        assert!(quantize_svdquant_w4a4(&small, 8, 16, 16).is_err());

        // Odd in_dim packing.
        let odd = quantize_svdquant_w4a4(&small, 8, 17, 16).unwrap();
        assert_eq!(odd.packed_cols, 9);
        assert_eq!(odd.packed_q.len(), 8 * 9);
        for r in 0..8 {
            assert_eq!(odd.packed_q[(r + 1) * 9 - 1] & 0xF0, 0);
        }
        let odd_recon = reconstruct_svdquant_w4a4(&odd).unwrap();
        assert_eq!(odd_recon.len(), 8 * 17);
        assert!(odd_recon.iter().all(|v| v.is_finite()));

        // NaN / Inf rejection.
        let mut nan_w = small.clone();
        nan_w[3] = f32::NAN;
        assert!(quantize_svdquant_w4a4(&nan_w, 8, 17, 16).is_err());
        let mut inf_w = small.clone();
        inf_w[5] = f32::INFINITY;
        assert!(quantize_svdquant_w4a4(&inf_w, 8, 17, 16).is_err());

        // All-zero matrix is safe and reports perfect reconstruction.
        let zeros = vec![0.0f32; 8 * 17];
        let z = quantize_svdquant_w4a4(&zeros, 8, 17, 16).unwrap();
        assert!(z.psnr_db >= 120.0);
        assert!(z.sqnr_db >= 120.0);
        assert_eq!(z.max_abs_err, 0.0);
        assert!(z.packed_q.iter().all(|&b| b == 0));
        assert!(z.scales.iter().all(|s| s.is_finite() && *s > 0.0));
        assert!(
            reconstruct_svdquant_w4a4(&z)
                .unwrap()
                .iter()
                .all(|v| *v == 0.0)
        );

        // Rank larger than the matrix rank zero-pads extra factor slots.
        let tiny = lcg_gaussianish(4 * 4, 7);
        let padded = quantize_svdquant_w4a4(&tiny, 4, 4, 16).unwrap();
        for i in 0..4 {
            for a in 4..16 {
                assert_eq!(padded.l_f16[i * 16 + a], f16::from_f32(0.0));
            }
        }
        for (idx, &v) in padded.r_f16.iter().enumerate() {
            if idx / 4 >= 4 {
                assert_eq!(v, f16::from_f32(0.0));
            }
        }
    }

    #[test]
    fn svdquant_entrypoints_reject_invalid_direct_rank_before_output() {
        let tmp = tempfile::tempdir().unwrap();
        let in_path = tmp.path().join("invalid_rank_input.safetensors");
        let out_path = tmp.path().join("invalid_rank_output.safetensors");
        let payload = vec![0u8; 16 * 16 * 4];
        let hdr = serde_json::to_vec(&json!({
            "__metadata__": { "format": "pt" },
            "blocks.0.attn.to_q.weight": {
                "dtype": "F32",
                "shape": [16, 16],
                "data_offsets": [0, payload.len()]
            }
        }))
        .unwrap();
        let mut raw = Vec::new();
        raw.extend_from_slice(&(hdr.len() as u64).to_le_bytes());
        raw.extend_from_slice(&hdr);
        raw.extend_from_slice(&payload);
        std::fs::write(&in_path, &raw).unwrap();

        let cfg = MediaQuantConfig {
            format: MediaQuantFormat::SvdQuantW4A4 { rank: 8 },
            min_elements: 16,
            min_dim: 16,
            write_receipt: true,
        };
        assert!(analyze_media_safetensors(&in_path, &cfg).is_err());
        let err = quantize_media_safetensors(&in_path, &out_path, &cfg).unwrap_err();
        assert!(
            err.to_string().contains("invalid SVDQuant rank"),
            "unexpected error: {err}"
        );
        assert!(!out_path.exists());
        assert!(!out_path.with_extension("receipt.json").exists());
        assert!(!out_path.with_extension("safetensors.tmp").exists());
    }

    #[test]
    fn svdquant_reconstruction_rejects_non_finite_factors_and_overflow() {
        let w = lcg_gaussianish(8 * 16, 99);
        let base = quantize_svdquant_w4a4(&w, 8, 16, 16).unwrap();
        assert!(
            reconstruct_svdquant_w4a4(&base)
                .unwrap()
                .iter()
                .all(|v| v.is_finite())
        );

        let mut nan_l = base.clone();
        nan_l.l_f16[0] = f16::from_f32(f32::NAN);
        assert!(reconstruct_svdquant_w4a4(&nan_l).is_err());
        let mut inf_l = base.clone();
        inf_l.l_f16[3] = f16::from_f32(f32::INFINITY);
        assert!(reconstruct_svdquant_w4a4(&inf_l).is_err());
        let mut nan_r = base.clone();
        nan_r.r_f16[1] = f16::from_f32(f32::NAN);
        assert!(reconstruct_svdquant_w4a4(&nan_r).is_err());
        let mut inf_r = base.clone();
        inf_r.r_f16[2] = f16::from_f32(f32::INFINITY);
        assert!(reconstruct_svdquant_w4a4(&inf_r).is_err());
        let mut nan_scale = base.clone();
        nan_scale.scales[0] = f32::NAN;
        assert!(reconstruct_svdquant_w4a4(&nan_scale).is_err());
        let mut inf_scale = base.clone();
        inf_scale.scales[0] = f32::INFINITY;
        assert!(reconstruct_svdquant_w4a4(&inf_scale).is_err());

        let mut overflow = base.clone();
        for b in overflow.packed_q[..overflow.packed_cols].iter_mut() {
            *b = 0x77;
        }
        overflow.scales[0] = f32::MAX;
        assert!(overflow.scales[0].is_finite());
        assert!(reconstruct_svdquant_w4a4(&overflow).is_err());
    }

    #[test]
    fn svdquant_safetensors_roundtrip_emits_metadata_and_receipt() {
        let tmp = tempfile::tempdir().unwrap();
        let in_path = tmp.path().join("mini_dit_bf16.safetensors");
        let out_path = tmp.path().join("mini_dit_svdquant.safetensors");

        let linear_f32 = lcg_gaussianish(128 * 256, 5150);
        let linear_bf16: Vec<u8> = linear_f32
            .iter()
            .flat_map(|&v| bf16::from_f32(v).to_le_bytes())
            .collect();
        let norm_bf16: Vec<u8> = vec![1.0f32; 128]
            .into_iter()
            .flat_map(|v| bf16::from_f32(v).to_le_bytes())
            .collect();
        let time_bf16: Vec<u8> = vec![0.25f32; 128 * 128]
            .into_iter()
            .flat_map(|v| bf16::from_f32(v).to_le_bytes())
            .collect();

        let off0 = 0usize;
        let off1 = linear_bf16.len();
        let off2 = off1 + norm_bf16.len();
        let off3 = off2 + time_bf16.len();
        let hdr = serde_json::to_vec(&json!({
            "__metadata__": { "format": "pt" },
            "blocks.0.attn.to_q.weight": { "dtype": "BF16", "shape": [128, 256], "data_offsets": [off0, off1] },
            "blocks.0.norm1.weight": { "dtype": "BF16", "shape": [128], "data_offsets": [off1, off2] },
            "time_embed.0.weight": { "dtype": "BF16", "shape": [128, 128], "data_offsets": [off2, off3] }
        }))
        .unwrap();
        let mut raw_file = Vec::new();
        raw_file.extend_from_slice(&(hdr.len() as u64).to_le_bytes());
        raw_file.extend_from_slice(&hdr);
        raw_file.extend_from_slice(&linear_bf16);
        raw_file.extend_from_slice(&norm_bf16);
        raw_file.extend_from_slice(&time_bf16);
        std::fs::write(&in_path, &raw_file).unwrap();

        let cfg = MediaQuantConfig {
            format: MediaQuantFormat::svdquant_w4a4(16).unwrap(),
            min_elements: 16_384,
            min_dim: 128,
            write_receipt: true,
        };
        let plan = analyze_media_safetensors(&in_path, &cfg).unwrap();
        assert_eq!(plan.quantized_tensors, 1);
        assert_eq!(plan.preserved_tensors, 2);
        assert!(plan.estimated_output_payload_bytes > 0);
        assert_eq!(plan.format, "svdquant-w4a4-r16");

        let rep = quantize_media_safetensors(&in_path, &out_path, &cfg).unwrap();
        assert_eq!(rep.format, "svdquant-w4a4-r16");
        assert_eq!(rep.quantized_tensors, 1);
        assert_eq!(rep.preserved_tensors, 2);
        assert_eq!(rep.output_sha256.len(), 64);
        assert!(
            rep.aggregate_psnr_db > 20.0,
            "psnr={}",
            rep.aggregate_psnr_db
        );
        assert!(rep.aggregate_sqnr_db.is_finite());
        assert_eq!(rep.sample_tensors.len(), 1);
        assert_eq!(rep.sample_tensors[0].dst_format, "svdquant-w4a4-r16");
        assert_eq!(rep.sample_tensors[0].group_size, Some(16));

        let receipt_path = out_path.with_extension("receipt.json");
        assert!(receipt_path.is_file());
        let receipt_val: Value =
            serde_json::from_slice(&std::fs::read(&receipt_path).unwrap()).unwrap();
        let disk_bytes = std::fs::read(&out_path).unwrap();
        let disk_sha256 = hex::encode(Sha256::digest(&disk_bytes));
        assert_eq!(disk_sha256, rep.output_sha256);
        assert_eq!(disk_sha256, receipt_val["output_sha256"].as_str().unwrap());
        assert_eq!(disk_bytes.len() as u64, rep.output_bytes);
        assert_eq!(receipt_val["format"], "svdquant-w4a4-r16");
        assert!(
            (receipt_val["aggregate_psnr_db"].as_f64().unwrap() - rep.aggregate_psnr_db).abs()
                < 1e-9
        );
        assert!(
            (receipt_val["aggregate_sqnr_db"].as_f64().unwrap() - rep.aggregate_sqnr_db).abs()
                < 1e-9
        );

        let (base, meta, entries) = read_single_safetensors_header(&out_path).unwrap();
        assert_eq!(
            meta.get("dubu.quant_format").map(String::as_str),
            Some("svdquant-w4a4-r16")
        );
        assert_eq!(
            meta.get("dubu.svdquant_rank").map(String::as_str),
            Some("16")
        );
        let w = entries
            .iter()
            .find(|e| e.name == "blocks.0.attn.to_q.weight")
            .unwrap();
        assert_eq!(w.dtype, "U8");
        assert_eq!(w.shape, vec![128, 128]);
        let ws = entries
            .iter()
            .find(|e| e.name == "blocks.0.attn.to_q.weight_scale")
            .unwrap();
        assert_eq!(ws.dtype, "F32");
        assert_eq!(ws.shape, vec![128, 1]);
        let svd_l = entries
            .iter()
            .find(|e| e.name == "blocks.0.attn.to_q.svd_l")
            .unwrap();
        assert_eq!(svd_l.dtype, "F16");
        assert_eq!(svd_l.shape, vec![128, 16]);
        let svd_r = entries
            .iter()
            .find(|e| e.name == "blocks.0.attn.to_q.svd_r")
            .unwrap();
        assert_eq!(svd_r.dtype, "F16");
        assert_eq!(svd_r.shape, vec![16, 256]);
        let cq = entries
            .iter()
            .find(|e| e.name == "blocks.0.attn.to_q.comfy_quant")
            .unwrap();
        assert_eq!(cq.dtype, "U8");
        let mut f = File::open(&out_path).unwrap();
        f.seek(SeekFrom::Start(base + cq.start as u64)).unwrap();
        let mut cq_bytes = vec![0u8; cq.end - cq.start];
        f.read_exact(&mut cq_bytes).unwrap();
        let cq_val: Value = serde_json::from_slice(&cq_bytes).unwrap();
        assert_eq!(cq_val["format"], "svdquant_w4a4");
        assert_eq!(cq_val["rank"], 16);
        assert_eq!(cq_val["weight_bits"], 4);
        assert_eq!(cq_val["symmetric"], true);
        assert_eq!(cq_val["low_rank_dtype"], "f16");
        // Packed low-rank factors decode as finite FP16 values.
        assert_eq!(svd_l.end - svd_l.start, 128 * 16 * 2);
        assert_eq!(svd_r.end - svd_r.start, 16 * 256 * 2);

        let read_entry = |e: &InputTensorEntry| -> Vec<u8> {
            let mut f = File::open(&out_path).unwrap();
            f.seek(SeekFrom::Start(base + e.start as u64)).unwrap();
            let mut buf = vec![0u8; e.end - e.start];
            f.read_exact(&mut buf).unwrap();
            buf
        };
        let packed_q = read_entry(w);
        let scale_bytes = read_entry(ws);
        let l_bytes = read_entry(svd_l);
        let r_bytes = read_entry(svd_r);
        assert_eq!(packed_q.len(), 128 * 128);
        assert_eq!(scale_bytes.len(), 128 * 4);
        assert_eq!(l_bytes.len(), 128 * 16 * 2);
        assert_eq!(r_bytes.len(), 16 * 256 * 2);
        let scales: Vec<f32> = scale_bytes
            .as_chunks::<4>()
            .0
            .iter()
            .map(|c| f32::from_le_bytes(*c))
            .collect();
        let l_f16: Vec<f16> = l_bytes
            .as_chunks::<2>()
            .0
            .iter()
            .map(|c| f16::from_le_bytes(*c))
            .collect();
        let r_f16: Vec<f16> = r_bytes
            .as_chunks::<2>()
            .0
            .iter()
            .map(|c| f16::from_le_bytes(*c))
            .collect();
        let disk_result = SvdQuantW4A4Result {
            rows: 128,
            cols: 256,
            rank: 16,
            packed_cols: 128,
            packed_q,
            scales,
            l_f16,
            r_f16,
            psnr_db: 0.0,
            sqnr_db: 0.0,
            max_abs_err: 0.0,
        };
        let reconstructed = reconstruct_svdquant_w4a4(&disk_result).unwrap();
        assert_eq!(reconstructed.len(), 128 * 256);
        assert!(reconstructed.iter().all(|v| v.is_finite()));
        let reference: Vec<f32> = linear_bf16
            .as_chunks::<2>()
            .0
            .iter()
            .map(|c| bf16::from_le_bytes(*c).to_f32())
            .collect();
        let (psnr_db, sqnr_db, max_abs_err) =
            distortion_metrics(&reference, &reconstructed).unwrap();
        assert!(psnr_db.is_finite() && sqnr_db.is_finite());
        assert!(
            (receipt_val["aggregate_psnr_db"].as_f64().unwrap() - psnr_db).abs() < 1e-9,
            "receipt PSNR mismatch: {} vs {psnr_db}",
            receipt_val["aggregate_psnr_db"]
        );
        assert!(
            (receipt_val["aggregate_sqnr_db"].as_f64().unwrap() - sqnr_db).abs() < 1e-9,
            "receipt SQNR mismatch: {} vs {sqnr_db}",
            receipt_val["aggregate_sqnr_db"]
        );
        assert_eq!(
            receipt_val["max_abs_err"].as_f64().unwrap() as f32,
            max_abs_err
        );
        let sample = &receipt_val["sample_tensors"][0];
        assert!((sample["psnr_db"].as_f64().unwrap() - psnr_db).abs() < 1e-9);
        assert!((sample["sqnr_db"].as_f64().unwrap() - sqnr_db).abs() < 1e-9);
    }

    #[test]
    fn svdquant_lora_compat_composes_without_double_counting_scales() {
        let rows = 16usize;
        let cols = 32usize;
        let base_rank = 16usize;
        let lora_rank = 4usize;
        let lora_scale = 0.75f32;
        let w = lcg_gaussianish(rows * cols, 4242);
        let result = quantize_svdquant_w4a4(&w, rows, cols, base_rank).unwrap();
        let base_recon = reconstruct_svdquant_w4a4(&result).unwrap();

        let l_f16: Vec<f16> = (0..rows * lora_rank)
            .map(|i| f16::from_f32(((i % 13) as f32 - 6.0) * 0.03))
            .collect();
        let r_f16: Vec<f16> = (0..lora_rank * cols)
            .map(|i| f16::from_f32(((i % 17) as f32 - 8.0) * 0.02))
            .collect();
        let lora = SvdQuantLoraDelta::new(
            rows,
            cols,
            lora_rank,
            l_f16.clone(),
            r_f16.clone(),
            lora_scale,
        )
        .unwrap();

        let composed = reconstruct_svdquant_w4a4_with_lora(&result, Some(&lora)).unwrap();
        assert_eq!(composed.len(), rows * cols);
        assert!(composed.iter().all(|v| v.is_finite()));
        // Each element is exactly base + scale * L * R; base W4 row scales do not touch LoRA.
        for i in 0..rows {
            for j in 0..cols {
                let mut delta = 0.0f64;
                for a in 0..lora_rank {
                    let lv = f64::from(l_f16[i * lora_rank + a].to_f32());
                    let rv = f64::from(r_f16[a * cols + j].to_f32());
                    delta += lv * rv * f64::from(lora_scale);
                }
                let idx = i * cols + j;
                let expected = f64::from(base_recon[idx]) + delta;
                assert!(
                    (f64::from(composed[idx]) - expected).abs() < 1e-4,
                    "LoRA composition mismatch at {idx}: {expected} vs {}",
                    composed[idx]
                );
            }
        }

        let report = svdquant_lora_compat_check(&result, Some(&lora)).unwrap();
        assert!(report.finite);
        assert_eq!(report.base_rank, base_rank);
        assert_eq!(report.lora_rank, Some(lora_rank));
        assert_eq!(report.effective_low_rank_rank, base_rank + lora_rank);
        assert!((report.lora_scale - lora_scale).abs() < 1e-6);
        assert!(report.composition_max_abs_diff < 1e-6);
        assert!(report.lora_delta_bytes > 0);

        let no_lora = svdquant_lora_compat_check(&result, None).unwrap();
        assert!(no_lora.finite);
        assert_eq!(no_lora.lora_rank, None);
        assert_eq!(no_lora.effective_low_rank_rank, base_rank);
        assert_eq!(no_lora.lora_delta_bytes, 0);

        // Rank metadata and finite-value guards.
        let mut bad_rank = result.clone();
        bad_rank.rank = 8;
        assert!(svdquant_lora_compat_check(&bad_rank, None).is_err());
        let bad_dims = SvdQuantLoraDelta {
            rows: rows - 1,
            ..lora.clone()
        };
        assert!(svdquant_lora_compat_check(&result, Some(&bad_dims)).is_err());
        let mut bad_scale = lora.clone();
        bad_scale.scale = f32::NAN;
        assert!(svdquant_lora_compat_check(&result, Some(&bad_scale)).is_err());
        let mut nan_lora = lora.clone();
        nan_lora.l_f16[0] = f16::from_f32(f32::NAN);
        assert!(svdquant_lora_compat_check(&result, Some(&nan_lora)).is_err());
        let mut inf_lora = lora.clone();
        inf_lora.r_f16[0] = f16::from_f32(f32::INFINITY);
        assert!(svdquant_lora_compat_check(&result, Some(&inf_lora)).is_err());
        assert!(
            SvdQuantLoraDelta::new(
                rows,
                cols,
                lora_rank,
                l_f16.clone(),
                r_f16.clone(),
                f32::INFINITY
            )
            .is_err()
        );
        assert!(
            SvdQuantLoraDelta::new(rows, cols, 0, vec![], r_f16, lora_scale).is_err(),
            "zero LoRA rank must be rejected"
        );
    }
}
