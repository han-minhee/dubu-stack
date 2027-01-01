use crate::core::DType;

pub const LOW_BIT_MIN_K: usize = 1;
pub const LOW_BIT_MAX_K: usize = 8;
pub const Q8_MIN_K: usize = 1;
pub const Q8_MAX_K: usize = 16;

/// Weight quantization class used to bound the draft horizon.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum QuantTier {
    /// 4-5-bit (and smaller) quantized weight tiers.
    #[default]
    LowBit,
    /// 8-bit `Q8_0` weight tiers.
    Q8_0,
    /// Dense F16/F32/BF16 or unrecognized layouts.
    Other,
}

impl QuantTier {
    /// Inclusive `(min_k, max_k)` horizon bounds for this tier.
    pub const fn bounds(self) -> (usize, usize) {
        match self {
            Self::LowBit => (LOW_BIT_MIN_K, LOW_BIT_MAX_K),
            Self::Q8_0 => (Q8_MIN_K, Q8_MAX_K),
            Self::Other => (LOW_BIT_MIN_K, LOW_BIT_MAX_K),
        }
    }
}

/// Classify a weight quantization tier from byte-weighted `(DType, bytes)` entries.
pub fn quant_tier_from_dtype_bytes<I>(entries: I) -> QuantTier
where
    I: IntoIterator<Item = (DType, u64)>,
{
    let mut low_bit_bytes = 0u64;
    let mut q8_bytes = 0u64;
    for (dtype, bytes) in entries {
        match dtype {
            DType::Q8_0 | DType::DQ8 => q8_bytes = q8_bytes.saturating_add(bytes),
            DType::Q4_0
            | DType::Q4_K
            | DType::Q5_K
            | DType::Q5_0
            | DType::Q5_1
            | DType::Q6_K
            | DType::Q3_K
            | DType::Q2_K
            | DType::IQ3_XXS
            | DType::IQ3_S
            | DType::IQ4_NL
            | DType::IQ4_XS
            | DType::MXFP4
            | DType::NVFP4
            | DType::DQ2
            | DType::DQ2_64
            | DType::DQ3
            | DType::DQ3X
            | DType::DQ4
            | DType::DQ4R
            | DType::DQ5
            | DType::DQ6 => low_bit_bytes = low_bit_bytes.saturating_add(bytes),
            DType::F32 | DType::F16 | DType::BF16 | DType::F8_E4M3 => {}
        }
    }
    if low_bit_bytes > q8_bytes && low_bit_bytes > 0 {
        QuantTier::LowBit
    } else if q8_bytes > 0 {
        QuantTier::Q8_0
    } else {
        QuantTier::Other
    }
}
