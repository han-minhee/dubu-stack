//! Speed-first compute-native quantization for diffusion transformers (DiTs) and text encoders.
//!
//! Diffusion models are heavily compute-bound (18x-207x arithmetic intensity on UMA GPUs such as
//! Strix Halo gfx1151). Rather than optimizing for minimal disk footprint with low-bit
//! dequantize-to-FP16 paths, this module targets hardware-accelerated W8A8 INT8 (with regular
//! Hadamard `convrot` outlier rotation) and scaled FP8 E4M3FN safetensors checkpoints compatible
//! with ComfyUI / `comfy-kitchen` (`comfy_quant` per-module JSON metadata) and native `dubu`
//! inference.

use crate::core::dtype::QuantFormatTier;
use anyhow::{Context, Result, bail, ensure};
use serde::{Deserialize, Serialize};

mod fp8_convrot;
mod metrics;
mod safetensors_io;
mod svdquant;
#[cfg(test)]
mod tests;

pub use fp8_convrot::{
    apply_lora_delta_f32, apply_regular_hadamard_block_inplace, dequantize_fp8_e4m3_scaled,
    dequantize_w8a8_int8_convrot, f32_to_fp8_e4m3fn, fp8_e4m3fn_to_f32, quantize_fp8_e4m3_scaled,
    quantize_w8a8_int8_convrot, quantize_w8a8_int8_convrot_with_lora,
};
pub use metrics::{
    DistortionStats, dequantize_w4_symmetric_per_row, distortion_metrics,
    distortion_metrics_from_stats, distortion_stats, quantize_w4_symmetric_per_row,
};
pub use safetensors_io::{
    analyze_media_safetensors, quantize_media_safetensors, resolve_media_output_path,
};
pub use svdquant::{
    SvdQuantLoraCompatReport, SvdQuantLoraDelta, SvdQuantW4A4Result, quantize_svdquant_w4a4,
    reconstruct_svdquant_w4a4, reconstruct_svdquant_w4a4_with_lora, svdquant_lora_compat_check,
};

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

/// Canonical metadata parsed from a `<layer>.comfy_quant` JSON tensor.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct ComfyQuantMeta {
    #[serde(default)]
    pub format: String,
    #[serde(default)]
    pub convrot: bool,
    #[serde(default)]
    pub convrot_groupsize: Option<usize>,
    #[serde(default)]
    pub schema_version: Option<u32>,
    #[serde(default)]
    pub rank: Option<usize>,
}

/// Parse and strictly validate a `<layer>.comfy_quant` JSON payload.
pub fn parse_and_validate_comfy_quant(raw: &[u8], key: &str) -> Result<ComfyQuantMeta> {
    let meta: ComfyQuantMeta = serde_json::from_slice(raw)
        .with_context(|| format!("parse comfy_quant JSON for '{key}'"))?;
    match meta.format.as_str() {
        "int8_tensorwise" | "float8_e4m3fn" | "svdquant_w4a4" => {}
        other => bail!(
            "unsupported comfy_quant format '{other}' for '{key}' (expected int8_tensorwise, float8_e4m3fn, or svdquant_w4a4)"
        ),
    }
    if let Some(version) = meta.schema_version {
        ensure!(
            version == 1,
            "unsupported comfy_quant schema_version {version} for '{key}' (expected 1)"
        );
    }
    if meta.convrot
        && let Some(group_size) = meta.convrot_groupsize
    {
        ensure!(
            matches!(group_size, 16 | 64 | 256),
            "invalid comfy_quant convrot_groupsize {group_size} for '{key}' (expected 16, 64, or 256)"
        );
    }
    if meta.format == "svdquant_w4a4"
        && let Some(rank) = meta.rank
    {
        validate_svdquant_rank(rank)
            .with_context(|| format!("invalid comfy_quant rank for '{key}'"))?;
    }
    Ok(meta)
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

    /// Canonical lifecycle tier for this media quantization format.
    pub const fn tier(self) -> QuantFormatTier {
        match self {
            Self::W8A8Int8ConvRot { .. } | Self::Fp8E4M3Scaled => QuantFormatTier::Production,
            Self::SvdQuantW4A4 { .. } => QuantFormatTier::Experimental,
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
pub(super) fn effective_matrix_dims(shape: &[usize]) -> (usize, usize) {
    if shape.len() == 3 {
        (shape[0] * shape[1], shape[2])
    } else {
        (shape[0], shape[1])
    }
}
