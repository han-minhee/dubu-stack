use crate::config::ModelError;
use dubu_kernels::lora::LoraGpuDtype;
use rayon::prelude::*;
use serde::{Deserialize, Serialize};
use std::str::FromStr;

mod adapter;
mod codec;
mod merge;
mod synthetic;
#[cfg(test)]
mod tests;

pub use adapter::LoraAdapter;
pub use adapter::LoraPackedGroup;
pub use adapter::LoraPackedSlice;
pub use adapter::LoraPair;
pub use merge::LoraBgmvTargetPool;
pub use merge::LoraRegistry;
pub use merge::LoraRuntimeContext;
pub use merge::merge_moe_proj_q8_0;
pub use merge::merge_weight_matrix_bf16;
pub use merge::merge_weight_matrix_q8_0;
pub use synthetic::generate_synthetic_lora_gguf;
pub use synthetic::generate_synthetic_lora_peft;
pub use synthetic::inspect_gguf_target_shapes;

#[allow(unused_imports)]
use adapter::MappedTarget;
#[allow(unused_imports)]
use adapter::map_hf_lora_key_to_gguf;
#[allow(unused_imports)]
use codec::decode_raw_slice_to_f32;
#[allow(unused_imports)]
use codec::decode_words_to_f32;
#[allow(unused_imports)]
use codec::encode_f32_to_words;
#[allow(unused_imports)]
use codec::transpose_2d;
#[allow(unused_imports)]
use synthetic::collect_synthetic_lora_entries;
#[allow(unused_imports)]
use synthetic::map_gguf_lora_key_to_hf;
#[allow(unused_imports)]
use synthetic::match_preset;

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
