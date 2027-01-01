use crate::models::config::ModelError;
use dubu_kernels::kernels::lora::LoraGpuDtype;
use rayon::prelude::*;
use serde::{Deserialize, Serialize};
use std::str::FromStr;

mod adapter;
mod codec;
mod host;
mod merge;
mod synthetic;
#[cfg(test)]
mod tests;

pub use adapter::LoraAdapter;
pub use adapter::LoraPackedGroup;
pub use adapter::LoraPackedSlice;
pub use adapter::LoraPair;
pub use host::HostLoraPair;
pub use host::load_lora_host_f32;
pub use host::map_gguf_lora_key_to_hf_for_arch;
pub use host::save_lora_gguf;
pub use host::save_lora_peft;
pub use merge::LoraBgmvTargetPool;
pub use merge::LoraRegistry;
pub use merge::LoraRuntimeContext;
pub use merge::merge_moe_proj_q8_0;
pub use merge::merge_weight_matrix_bf16;
pub use merge::merge_weight_matrix_q8_0;
pub use synthetic::generate_synthetic_lora_gguf;
pub use synthetic::generate_synthetic_lora_peft;
pub use synthetic::inspect_gguf_target_shapes;

use codec::decode_raw_slice_to_f32;
use codec::decode_words_to_f32;
use codec::encode_f32_to_words;
use codec::transpose_2d;
use dubu_kernels::kernels::{Device, GpuBuffer};

#[inline]
pub fn has_lora_target(lora: Option<LoraRuntimeContext<'_>>, target: &str) -> bool {
    lora.is_some_and(|ctx| ctx.has_target(target))
}

#[inline]
pub fn lora_pair_single<'a>(
    lora: Option<LoraRuntimeContext<'a>>,
    target: &str,
) -> Option<(&'a LoraAdapter, &'a LoraPair)> {
    match lora {
        Some(LoraRuntimeContext::Single(adapter)) if !adapter.exec_mode.is_merged() => {
            adapter.pairs.get(target).map(|p| (adapter, p))
        }
        _ => None,
    }
}

#[allow(clippy::too_many_arguments)]
pub fn apply_lora_2d(
    dev: &Device,
    lora: Option<LoraRuntimeContext<'_>>,
    target: &str,
    x: &GpuBuffer,
    y: &GpuBuffer,
    h_scratch: &GpuBuffer,
    batch: usize,
    y_stride: usize,
) {
    let Some(ctx) = lora else {
        return;
    };
    match ctx {
        LoraRuntimeContext::Single(adapter) => {
            if adapter.exec_mode.is_merged() {
                return;
            }
            if let Some(pair) = adapter.pairs.get(target) {
                pair.apply_single(
                    dev,
                    x,
                    y,
                    h_scratch,
                    batch,
                    y_stride,
                    adapter.exec_mode,
                    adapter.user_scale,
                );
            }
        }
        LoraRuntimeContext::BatchBgmv {
            registry,
            slot_adapters,
        } => {
            registry.apply_bgmv(dev, target, x, y, slot_adapters, y_stride);
        }
    }
}

/// LoRA storage precision on GPU (`>= 16-bit` F16/BF16/F32).
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "lowercase")]
pub enum LoraDtype {
    F32,
    F16,
    Bf16,
}

impl LoraDtype {
    pub const fn to_gpu(self) -> LoraGpuDtype {
        match self {
            Self::F32 => LoraGpuDtype::F32,
            Self::F16 => LoraGpuDtype::F16,
            Self::Bf16 => LoraGpuDtype::Bf16,
        }
    }
}

impl FromStr for LoraDtype {
    type Err = ModelError;

    fn from_str(s: &str) -> std::result::Result<Self, Self::Err> {
        match s.trim().to_ascii_lowercase().as_str() {
            "f32" | "fp32" => Ok(Self::F32),
            "f16" | "fp16" => Ok(Self::F16),
            "bf16" => Ok(Self::Bf16),
            other => Err(ModelError::Unsupported(format!(
                "unsupported LoRA dtype '{other}' (expected f16, bf16, or f32)"
            ))),
        }
    }
}

/// Execution strategy for LoRA evaluation.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, Serialize, Deserialize, Default)]
#[serde(rename_all = "kebab-case")]
pub enum LoraExecMode {
    #[default]
    Auto,
    Naive,
    ScaleFolded,
    FusedWave32,
    PackedMultiTarget,
    MultiLoraBgmv,
    MoeLoraFused,
    MergedQ8,
    MergedBf16,
}

impl LoraExecMode {
    pub fn is_merged(self) -> bool {
        matches!(self, Self::MergedQ8 | Self::MergedBf16)
    }

    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Auto => "auto",
            Self::Naive => "naive",
            Self::ScaleFolded => "scale-folded",
            Self::FusedWave32 => "fused-w32",
            Self::PackedMultiTarget => "packed",
            Self::MultiLoraBgmv => "bgmv",
            Self::MoeLoraFused => "moe-fused",
            Self::MergedQ8 => "merged-q8",
            Self::MergedBf16 => "merged-bf16",
        }
    }
}

impl FromStr for LoraExecMode {
    type Err = ModelError;

    fn from_str(s: &str) -> std::result::Result<Self, Self::Err> {
        match s.trim().to_ascii_lowercase().as_str() {
            "auto" => Ok(Self::Auto),
            "naive" => Ok(Self::Naive),
            "scale-folded" | "scale_folded" => Ok(Self::ScaleFolded),
            "fused-w32" | "fused_w32" | "fused" => Ok(Self::FusedWave32),
            "packed" | "packed-multi" | "packed_multi_target" => Ok(Self::PackedMultiTarget),
            "bgmv" | "multi-lora-bgmv" | "multi_lora_bgmv" => Ok(Self::MultiLoraBgmv),
            "moe-fused" | "moe_fused" | "moe-lora-fused" => Ok(Self::MoeLoraFused),
            "merged-q8" | "merged_q8" | "merge-q8" => Ok(Self::MergedQ8),
            "merged-bf16" | "merged_bf16" | "merge-bf16" => Ok(Self::MergedBf16),
            other => Err(ModelError::Unsupported(format!(
                "unsupported LoRA mode '{other}'"
            ))),
        }
    }
}

/// Target module preset for synthetic LoRA generation and benchmarks.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize, Default)]
#[serde(rename_all = "kebab-case")]
pub enum LoraTargetPreset {
    Attn,
    AttnDn,
    #[default]
    AttnDnShared,
    FullMoe,
}

impl FromStr for LoraTargetPreset {
    type Err = ModelError;

    fn from_str(s: &str) -> std::result::Result<Self, Self::Err> {
        match s.trim().to_ascii_lowercase().as_str() {
            "attn" => Ok(Self::Attn),
            "attn-dn" | "attn_dn" => Ok(Self::AttnDn),
            "attn-dn-shared" | "attn_dn_shared" => Ok(Self::AttnDnShared),
            "full-moe" | "full_moe" | "full" => Ok(Self::FullMoe),
            other => Err(ModelError::Unsupported(format!(
                "unsupported synthetic LoRA target preset '{other}'"
            ))),
        }
    }
}

impl<'a> LoraRuntimeContext<'a> {
    pub fn has_target(&self, target: &str) -> bool {
        match self {
            Self::Single(adapter) => {
                !adapter.exec_mode.is_merged() && adapter.pairs.contains_key(target)
            }
            Self::BatchBgmv {
                registry,
                slot_adapters,
            } => registry.bgmv_pools.get(target).is_some_and(|pool| {
                slot_adapters
                    .iter()
                    .any(|s| s.as_ref().is_some_and(|n| pool.entries.contains_key(n)))
            }),
        }
    }
}
