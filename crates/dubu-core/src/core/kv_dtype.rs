use serde::{Deserialize, Serialize};
use thiserror::Error;

/// Error returned when parsing an invalid KV cache dtype string.
#[derive(Debug, Error)]
#[error("invalid KV cache config: {0}")]
pub struct KvDTypeParseError(pub String);

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "lowercase")]
pub enum KvDType {
    /// Packed IEEE-754 F16 (2 elements per `u32`).
    F16,
    /// Per-32-element Q8 blocks (9 `u32` words per 32 elements: 1 scale + 8 i8x4).
    Q8,
    /// Block-32 Hadamard 4-bit + UE5M3 scales (`17 u32` = `68 B` per 128 elements).
    Q4,
    /// Asymmetric KV: Keys in `Q4` (`17 u32` / 128 elems), Values in fixed Lloyd-Max 3-bit (`13 u32` = `52 B` / 128 elems).
    K4V3,
    /// Asymmetric KV: Keys in `Q4` (`17 u32` / 128 elems), Values in fixed Lloyd-Max 2-bit (`9 u32` = `36 B` / 128 elems).
    K4V2,
}

impl KvDType {
    pub const fn name(self) -> &'static str {
        match self {
            Self::F16 => "f16",
            Self::Q8 => "q8",
            Self::Q4 => "q4",
            Self::K4V3 => "k4v3",
            Self::K4V2 => "k4v2",
        }
    }

    pub fn parse(s: &str) -> std::result::Result<Self, KvDTypeParseError> {
        match s.trim().to_ascii_lowercase().as_str() {
            "f16" => Ok(Self::F16),
            "q8" => Ok(Self::Q8),
            "q4" => Ok(Self::Q4),
            "k4v3" => Ok(Self::K4V3),
            "k4v2" => Ok(Self::K4V2),
            other => Err(KvDTypeParseError(format!(
                "unsupported kv-dtype '{other}' (expected f16, q8, q4, k4v3, or k4v2)"
            ))),
        }
    }

    pub const fn is_q8(self) -> bool {
        matches!(self, Self::Q8)
    }

    pub const fn is_q4(self) -> bool {
        matches!(self, Self::Q4)
    }

    pub const fn is_asymmetric_v3(self) -> bool {
        matches!(self, Self::K4V3 | Self::K4V2)
    }

    pub const fn uses_fwht(self) -> bool {
        matches!(self, Self::Q4 | Self::K4V3 | Self::K4V2)
    }

    pub const fn v_q_bits(self) -> u32 {
        match self {
            Self::K4V3 => 3,
            Self::K4V2 => 2,
            _ => 4,
        }
    }

    pub const fn min_words_per_head(self, head_dim: usize) -> usize {
        match self {
            Self::F16 => head_dim / 2,
            Self::Q8 => (head_dim / 32) * 9,
            Self::Q4 | Self::K4V3 | Self::K4V2 => {
                let nb = head_dim.div_ceil(32);
                nb.div_ceil(4) + nb * 4
            }
        }
    }

    pub const fn v_min_words_per_head(self, head_dim: usize) -> usize {
        let nb = head_dim.div_ceil(32);
        match self {
            Self::F16 | Self::Q8 | Self::Q4 => self.min_words_per_head(head_dim),
            // 3b = 96 bits = 3 u32/blk + packed UE5M3 scales (`13 u32` / 128 elems).
            Self::K4V3 => nb.div_ceil(4) + nb * 3,
            // 2b = 64 bits = 2 u32/blk + packed UE5M3 scales (`9 u32` / 128 elems).
            Self::K4V2 => nb.div_ceil(4) + nb * 2,
        }
    }
}
