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

use super::safetensors::fp8_e4m3fn_to_f32;

/// Default ConvRot regular Hadamard block size matching `comfy-kitchen` HIP WMMA kernels.
pub const DEFAULT_CONVROT_GROUP_SIZE: usize = 256;

/// Maximum finite magnitude representable in OCP FP8 E4M3FN (`0x7E` = `448.0`).
pub const FP8_E4M3FN_MAX: f32 = 448.0;

/// Compute-native media quantization format.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "kebab-case")]
pub enum MediaQuantFormat {
    /// W8A8 INT8 (`int8_tensorwise`) with per-row FP32 scales and regular Hadamard `convrot`
    /// rotation (power-of-4 group size: 256 -> 64 -> 16).
    W8A8Int8ConvRot { group_size: usize },
    /// Scaled FP8 E4M3FN (`float8_e4m3fn`) with per-tensor FP32 scale.
    Fp8E4M3Scaled,
}

impl MediaQuantFormat {
    pub fn parse(s: &str) -> Result<Self> {
        match s.to_ascii_lowercase().as_str() {
            "w8a8-int8-convrot" | "int8-convrot" | "media-speed" | "media-speed-int8" => {
                Ok(Self::W8A8Int8ConvRot {
                    group_size: DEFAULT_CONVROT_GROUP_SIZE,
                })
            }
            "fp8-e4m3" | "fp8-e4m3fn" | "fp8" | "media-speed-fp8" => Ok(Self::Fp8E4M3Scaled),
            other => bail!(
                "unknown media quant format '{other}' (expected w8a8-int8-convrot or fp8-e4m3)"
            ),
        }
    }

    pub fn id(self) -> &'static str {
        match self {
            Self::W8A8Int8ConvRot { .. } => "w8a8-int8-convrot",
            Self::Fp8E4M3Scaled => "fp8-e4m3",
        }
    }

    pub fn filename_suffix(self) -> &'static str {
        match self {
            Self::W8A8Int8ConvRot { .. } => "int8_convrot",
            Self::Fp8E4M3Scaled => "fp8_e4m3fn_scaled",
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

/// Analyze a single `.safetensors` DiT or text-encoder file without writing output.
pub fn analyze_media_safetensors(input: &Path, cfg: &MediaQuantConfig) -> Result<MediaQuantPlan> {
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
            let scale_bytes = match cfg.format {
                MediaQuantFormat::W8A8Int8ConvRot { .. } => rows * 4 + 72,
                MediaQuantFormat::Fp8E4M3Scaled => 4 + 32,
            };
            estimated_output_payload_bytes += rows * cols + scale_bytes;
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
}
