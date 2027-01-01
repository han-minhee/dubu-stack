use serde::{Deserialize, Serialize};
use thiserror::Error;

mod frontier;
mod parse;
#[cfg(test)]
mod tests;

pub use frontier::DeepSeekV41Config;
pub use frontier::Ernie55Config;
pub use frontier::FfnActivation;
pub use frontier::FishOmniConfig;
pub use frontier::FrontierConfig;
pub use frontier::Gemma4Config;
pub use frontier::Hy4FlashConfig;
pub use frontier::Inkling2Config;
pub use frontier::Ling3Config;
pub use frontier::Llada3LiveConfig;
pub use frontier::MiniMaxM3Config;
pub use frontier::ModelConfig;
pub use frontier::NemoChonkConfig;
pub use frontier::Qwen4Config;

#[derive(Debug, Error)]
pub enum ModelError {
    #[error("GGUF error: {0}")]
    Gguf(#[from] dubu_core::gguf::GgufError),
    #[error("core error: {0}")]
    Core(#[from] dubu_core::core::CoreError),
    #[error("kernel error: {0}")]
    Kernel(#[from] dubu_kernels::kernels::KernelError),
    #[error("KV error: {0}")]
    Kv(#[from] dubu_kv::kv::KvError),
    #[error("unsupported or invalid model: {0}")]
    Unsupported(String),
}

pub type Result<T> = std::result::Result<T, ModelError>;

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub enum ModelArch {
    Llama,
    Qwen2,
    Qwen3,
    Qwen3Moe,
    Mixtral,
    Qwen4,
    Gemma4,
    DeepSeekV41,
    Inkling2,
    Inkling2Loop,
    MiniMaxM3,
    Hy4Flash,
    Ernie55,
    NemoChonk,
    MuseGlimmer,
    Ling3,
    Llada3Live,
    FishOmni,
}

impl ModelArch {
    pub fn from_gguf_arch(arch: &str, has_experts: bool) -> Result<Self> {
        match arch.to_ascii_lowercase().as_str() {
            "llama" => Ok(if has_experts {
                Self::Mixtral
            } else {
                Self::Llama
            }),
            "qwen2" => Ok(Self::Qwen2),
            "qwen3" => Ok(if has_experts {
                Self::Qwen3Moe
            } else {
                Self::Qwen3
            }),
            "qwen3moe" => Ok(Self::Qwen3Moe),
            "mixtral" => Ok(Self::Mixtral),
            "qwen4exp" | "qwen4" => Ok(Self::Qwen4),
            "gemma4" => Ok(Self::Gemma4),
            "deepseek41" | "deepseek-v4.1" | "deepseek_v4.1" | "deepseek4" => Ok(Self::DeepSeekV41),
            "inkling2" => Ok(Self::Inkling2),
            "inkling2_loop" | "inkling2-loop" => Ok(Self::Inkling2Loop),
            "minimax-m3" | "minimax_m3" | "minimaxm3" => Ok(Self::MiniMaxM3),
            "hy_v4_flash" | "hy-v4-flash" | "hy4_flash" => Ok(Self::Hy4Flash),
            "ernie5_5" | "ernie55" | "ernie-5.5" | "ernie5_5_moe" => Ok(Self::Ernie55),
            "nemochonk" | "mistral5" | "mistral-5" => Ok(Self::NemoChonk),
            "muse-glimmer" | "muse_glimmer" | "museglimmer" => Ok(Self::MuseGlimmer),
            "ling3" | "bailing_moe_v3" | "bailing_moe_v3_vl" | "bailing_hybrid" => Ok(Self::Ling3),
            "llada3_live" | "llada3_live_text" | "llada3-live" | "llada_live" => {
                Ok(Self::Llada3Live)
            }
            "fish_omni" | "fish_omni_text" | "drama3" | "drama-3" => Ok(Self::FishOmni),
            other => Err(ModelError::Unsupported(format!(
                "architecture {other} is not supported yet"
            ))),
        }
    }

    pub const fn prefix(self) -> &'static str {
        match self {
            Self::Llama | Self::Mixtral => "llama",
            Self::Qwen2 => "qwen2",
            Self::Qwen3 => "qwen3",
            Self::Qwen3Moe => "qwen3moe",
            Self::Qwen4 => "qwen4exp",
            Self::Gemma4 => "gemma4",
            Self::DeepSeekV41 => "deepseek41",
            Self::Inkling2 => "inkling2",
            Self::Inkling2Loop => "inkling2_loop",
            Self::MiniMaxM3 => "minimax-m3",
            Self::Hy4Flash => "hy_v4_flash",
            Self::Ernie55 => "ernie5_5",
            Self::NemoChonk => "nemochonk",
            Self::MuseGlimmer => "muse-glimmer",
            Self::Ling3 => "ling3",
            Self::Llada3Live => "llada3_live",
            Self::FishOmni => "fish_omni",
        }
    }

    /// Whether RoPE uses NeoX split-half (`[0..d/2, d/2..d]`) vs interleaved pairs.
    pub const fn uses_neox_rope(self) -> bool {
        matches!(
            self,
            Self::Qwen2
                | Self::Qwen3
                | Self::Qwen3Moe
                | Self::Qwen4
                | Self::Gemma4
                | Self::MiniMaxM3
        )
    }

    pub const fn is_frontier(self) -> bool {
        matches!(
            self,
            Self::Qwen4
                | Self::Gemma4
                | Self::DeepSeekV41
                | Self::Inkling2
                | Self::Inkling2Loop
                | Self::MiniMaxM3
                | Self::Hy4Flash
                | Self::Ernie55
                | Self::NemoChonk
                | Self::MuseGlimmer
                | Self::Ling3
                | Self::Llada3Live
                | Self::FishOmni
        )
    }
}
