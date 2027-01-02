use serde::{Deserialize, Serialize};
use thiserror::Error;

#[derive(Debug, Error)]
pub enum CoreError {
    #[error("unsupported or invalid dtype: {0}")]
    UnsupportedDType(String),
    #[error("shape mismatch: {0}")]
    ShapeMismatch(String),
    #[error("quantization error: {0}")]
    QuantError(String),
    #[error("UMA memory admission failed: {0}")]
    OutOfUmaMemory(String),
    #[error("cache I/O error: {0}")]
    CacheError(String),
}

pub type Result<T> = std::result::Result<T, CoreError>;

/// Lifecycle and support tier for tensor and quantization formats.
///
/// Defaults to [`Self::Experimental`] so unspecified custom or legacy codec entries
/// are never implicitly promoted to [`Self::Production`].
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub enum QuantFormatTier {
    Floating,
    Production,
    #[default]
    Experimental,
    LegacyGguf,
}

/// Tensor element / block storage data types supported by dubu-engine.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[allow(non_camel_case_types)]
#[repr(u32)]
pub enum DType {
    F32 = 0,
    F16 = 1,
    BF16 = 2,
    Q4_0 = 3,
    Q8_0 = 4,
    Q4_K = 5,
    Q6_K = 6,
    Q3_K = 7,
    Q5_K = 8,
    NVFP4 = 9,
    MXFP4 = 10,
    Q5_0 = 17,
    Q5_1 = 18,
    F8_E4M3 = 19,
    IQ3_XXS = 20,
    IQ4_NL = 21,
    DQ4 = 12,
    DQ2 = 22,
    DQ3 = 23,
    DQ3X = 24,
    DQ4R = 25,
    DQ5 = 26,
    DQ6 = 27,
    DQ8 = 28,
    DQ2_64 = 29,
    Q2_K = 30,
    IQ4_XS = 31,
    IQ3_S = 32,
}

impl DType {
    /// Number of scalar elements per quantization block (1 for unquantized).
    pub const fn block_size(self) -> usize {
        match self {
            Self::F32 | Self::F16 | Self::BF16 | Self::F8_E4M3 => 1,
            Self::Q4_0
            | Self::IQ4_NL
            | Self::Q5_0
            | Self::Q5_1
            | Self::Q8_0
            | Self::MXFP4
            | Self::DQ4
            | Self::DQ2
            | Self::DQ3
            | Self::DQ3X
            | Self::DQ4R
            | Self::DQ5
            | Self::DQ6
            | Self::DQ8 => 32,
            Self::NVFP4 | Self::DQ2_64 => 64,
            Self::Q2_K
            | Self::Q3_K
            | Self::Q4_K
            | Self::Q5_K
            | Self::Q6_K
            | Self::IQ3_XXS
            | Self::IQ3_S
            | Self::IQ4_XS => 256,
        }
    }

    /// Raw byte size of a single block.
    pub const fn block_bytes(self) -> usize {
        match self {
            Self::F32 => 4,
            Self::F16 | Self::BF16 => 2,
            Self::F8_E4M3 => 1,
            Self::IQ3_XXS => 98,
            Self::IQ3_S => 110, // 2B f16 d + 72B grid + 32B signs + 4B scales
            Self::Q4_0 | Self::IQ4_NL => 18, // 2B f16 scale + 16B nibbles
            Self::Q5_0 => 22,   // 2B f16 scale + 4B qh + 16B nibbles
            Self::Q5_1 => 24,   // 2B f16 scale + 2B f16 min + 4B qh + 16B nibbles
            Self::Q8_0 => 34,   // 2B f16 scale + 32B i8
            Self::Q2_K => 84,   // 16B scales + 64B qs + 2B d + 2B dmin
            Self::Q3_K => 110,  // 32B hmask + 64B qs + 12B scales + 2B f16 d
            Self::Q4_K => 144,  // 2B d + 2B dmin + 12B scales + 128B qs
            Self::Q5_K => 176,  // 2B d + 2B dmin + 12B scales + 32B qh + 128B qs
            Self::Q6_K => 210,  // 128B ql + 64B qh + 16B scales + 2B d
            Self::IQ4_XS => 136, // 2B d + 2B scales_h + 4B scales_l + 128B qs
            Self::NVFP4 => 36,  // 4B ue4m3[4] + 32B nibbles
            Self::MXFP4 => 17,  // 1B e8m0 + 16B nibbles
            Self::DQ4 => 17,    // 8B plane_hi + 8B plane_lo + 1B Row-Quad UE5M3 scale
            Self::DQ2 => 9,     // 8B plane_b2 + 1B Row-Quad UE5M3 scale
            Self::DQ3 => 13,    // 8B plane_b2 + 4B plane_b1 + 1B Row-Quad UE5M3 scale
            Self::DQ3X => 13,   // 12B DQ3 + 1B UE5M3 (+ 16/row rotated outliers)
            Self::DQ4R => 18,   // 8B base + 1B s_base + 8B res + 1B s_res
            Self::DQ5 => 21,    // 16B plane_b4 + 4B plane_b1 + 1B Row-Quad UE5M3 scale
            Self::DQ6 => 25,    // 16B plane_b4 + 8B plane_b2 + 1B Row-Quad UE5M3 scale
            Self::DQ8 => 33,    // 32B i8 + 1B Row-Quad UE5M3 scale
            Self::DQ2_64 => 17, // 16B plane_b2 + 1B Row-Quad UE5M3 scale (G=64)
        }
    }

    /// Approximate bits per weight (for bandwidth / memory telemetry).
    pub const fn bits_per_weight(self) -> f64 {
        (self.block_bytes() as f64 * 8.0) / (self.block_size() as f64)
    }

    /// Raw GGML byte count for `n_elements`.
    pub fn row_bytes(self, cols: usize) -> Result<usize> {
        let bs = self.block_size();
        if !cols.is_multiple_of(bs) {
            return Err(CoreError::ShapeMismatch(format!(
                "column count {cols} is not divisible by block size {bs} for {self:?}"
            )));
        }
        Ok((cols / bs) * self.block_bytes())
    }

    /// Total raw GGML byte count for a matrix `[rows, cols]`.
    pub fn matrix_bytes(self, rows: usize, cols: usize) -> Result<usize> {
        Ok(rows * self.row_bytes(cols)?)
    }

    /// Packed SoA byte count per row after UMA alignment repacking.
    pub fn soa_row_bytes(self, cols: usize) -> Result<usize> {
        let bs = self.block_size();
        if !cols.is_multiple_of(bs) {
            return Err(CoreError::ShapeMismatch(format!(
                "column count {cols} is not divisible by block size {bs} for {self:?}"
            )));
        }
        let n_blocks = cols / bs;
        Ok(match self {
            Self::F32 => cols * 4,
            Self::F16 | Self::BF16 => cols * 2,
            Self::F8_E4M3 => cols,
            // Q4_0 SoA: 16B qs + 2B scale (padded to 4B pairs across row)
            Self::Q4_0 => n_blocks * 16 + n_blocks.div_ceil(2) * 4,
            Self::IQ3_XXS | Self::IQ3_S | Self::IQ4_NL | Self::IQ4_XS => {
                n_blocks * self.block_bytes()
            }
            Self::Q5_0 => n_blocks * 22,
            Self::Q5_1 => n_blocks * 24,
            // Q8_0 SoA: 32B qs + 2B scale (padded to 4B pairs across row)
            Self::Q8_0 => n_blocks * 32 + n_blocks.div_ceil(2) * 4,
            Self::Q2_K => n_blocks * 84,
            Self::Q3_K => n_blocks * 110,
            // Q4_K SoA: 128B qs + 32B (8 x u32 packed f16 scale/min pairs) = 160B (16B aligned)
            Self::Q4_K => n_blocks * 160,
            Self::Q5_K => n_blocks * 176,
            Self::Q6_K => n_blocks * self.block_bytes(),
            Self::NVFP4 => n_blocks * 36,
            Self::MXFP4 => n_blocks * 17,
            Self::DQ4 => n_blocks * 17,
            Self::DQ2 => n_blocks * 9,
            Self::DQ3 => n_blocks * 13,
            Self::DQ3X => n_blocks * 13 + crate::core::rowquad::SPQ3_LDLQ_OUTLIERS_PER_ROW * 4,
            Self::DQ4R => n_blocks * 18,
            Self::DQ5 => n_blocks * 21,
            Self::DQ6 => n_blocks * 25,
            Self::DQ8 => n_blocks * 33,
            Self::DQ2_64 => n_blocks * 17,
        })
    }

    pub const fn is_quantized(self) -> bool {
        !matches!(self, Self::F32 | Self::F16 | Self::BF16)
    }

    /// Canonical lifecycle tier for this data type.
    pub const fn quant_tier(self) -> QuantFormatTier {
        match self {
            Self::F32 | Self::F16 | Self::BF16 | Self::F8_E4M3 => QuantFormatTier::Floating,
            Self::DQ2 | Self::DQ4 | Self::DQ6 | Self::DQ8 | Self::Q8_0 => {
                QuantFormatTier::Production
            }
            Self::DQ2_64
            | Self::DQ3
            | Self::DQ3X
            | Self::DQ4R
            | Self::DQ5
            | Self::MXFP4
            | Self::NVFP4 => QuantFormatTier::Experimental,
            Self::Q4_0
            | Self::Q5_0
            | Self::Q5_1
            | Self::Q2_K
            | Self::Q3_K
            | Self::Q4_K
            | Self::Q5_K
            | Self::Q6_K
            | Self::IQ3_XXS
            | Self::IQ3_S
            | Self::IQ4_NL
            | Self::IQ4_XS => QuantFormatTier::LegacyGguf,
        }
    }

    pub const fn name(self) -> &'static str {
        match self {
            Self::F32 => "f32",
            Self::F16 => "f16",
            Self::BF16 => "bf16",
            Self::F8_E4M3 => "f8_e4m3",
            Self::Q4_0 => "q4_0",
            Self::IQ3_XXS => "iq3_xxs",
            Self::IQ3_S => "iq3_s",
            Self::IQ4_NL => "iq4_nl",
            Self::IQ4_XS => "iq4_xs",
            Self::Q5_0 => "q5_0",
            Self::Q5_1 => "q5_1",
            Self::Q8_0 => "q8_0",
            Self::Q2_K => "q2_k",
            Self::Q3_K => "q3_k",
            Self::Q4_K => "q4_k",
            Self::Q5_K => "q5_k",
            Self::Q6_K => "q6_k",
            Self::NVFP4 => "nvfp4",
            Self::MXFP4 => "mxfp4",
            Self::DQ4 => "dq4",
            Self::DQ2 => "dq2",
            Self::DQ3 => "dq3",
            Self::DQ3X => "dq3x",
            Self::DQ4R => "dq4r",
            Self::DQ5 => "dq5",
            Self::DQ6 => "dq6",
            Self::DQ8 => "dq8",
            Self::DQ2_64 => "dq2_64",
        }
    }

    pub fn from_u32(v: u32) -> Result<Self> {
        match v {
            0 => Ok(Self::F32),
            1 => Ok(Self::F16),
            2 => Ok(Self::BF16),
            3 => Ok(Self::Q4_0),
            4 => Ok(Self::Q8_0),
            5 => Ok(Self::Q4_K),
            6 => Ok(Self::Q6_K),
            7 => Ok(Self::Q3_K),
            8 => Ok(Self::Q5_K),
            9 => Ok(Self::NVFP4),
            10 => Ok(Self::MXFP4),
            12 => Ok(Self::DQ4),
            17 => Ok(Self::Q5_0),
            18 => Ok(Self::Q5_1),
            19 => Ok(Self::F8_E4M3),
            20 => Ok(Self::IQ3_XXS),
            21 => Ok(Self::IQ4_NL),
            22 => Ok(Self::DQ2),
            23 => Ok(Self::DQ3),
            24 => Ok(Self::DQ3X),
            25 => Ok(Self::DQ4R),
            26 => Ok(Self::DQ5),
            27 => Ok(Self::DQ6),
            28 => Ok(Self::DQ8),
            29 => Ok(Self::DQ2_64),
            30 => Ok(Self::Q2_K),
            31 => Ok(Self::IQ4_XS),
            32 => Ok(Self::IQ3_S),
            other => Err(CoreError::UnsupportedDType(format!("dtype id {other}"))),
        }
    }
}

/// Align `val` up to `align` (safe for `align == 0`, non-power-of-two, and overflow).
#[inline]
pub const fn align_up(val: usize, align: usize) -> usize {
    if align <= 1 {
        return val;
    }
    let rem = if align.is_power_of_two() {
        val & (align - 1)
    } else {
        val % align
    };
    if rem == 0 {
        val
    } else {
        val.saturating_add(align - rem)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn dtype_names_ids_and_canonical_serde_roundtrip() {
        let cases = [
            (DType::DQ2_64, 29, "dq2_64", "U2_I8_64", "DQ2_64"),
            (DType::DQ2, 22, "dq2", "U2_I8", "DQ2"),
            (DType::DQ3, 23, "dq3", "U3_SLICED", "DQ3"),
            (DType::DQ3X, 24, "dq3x", "U_SPQ3_LDLQ", "DQ3X"),
            (DType::DQ4, 12, "dq4", "U_PROG24", "DQ4"),
            (DType::DQ4R, 25, "dq4r", "U_RES24", "DQ4R"),
            (DType::DQ5, 26, "dq5", "U_PROG45", "DQ5"),
            (DType::DQ6, 27, "dq6", "U_PROG46", "DQ6"),
            (DType::DQ8, 28, "dq8", "U8_H", "DQ8"),
        ];
        for (dt, id, name, legacy_json, canonical_json) in cases {
            assert_eq!(dt as u32, id);
            assert_eq!(DType::from_u32(id).unwrap(), dt);
            assert_eq!(dt.name(), name);
            let encoded = serde_json::to_string(&dt).unwrap();
            assert_eq!(encoded, format!("\"{canonical_json}\""));
            let decoded_canonical: DType = serde_json::from_str(&encoded).unwrap();
            assert_eq!(decoded_canonical, dt);
            assert!(
                serde_json::from_str::<DType>(&format!("\"{legacy_json}\"")).is_err(),
                "legacy alias {legacy_json} must be rejected"
            );
        }
    }

    #[test]
    fn iq3_s_geometry_and_dtype_id() {
        assert_eq!(DType::IQ3_S as u32, 32);
        assert_eq!(DType::from_u32(32).unwrap(), DType::IQ3_S);
        assert_eq!(DType::IQ3_S.block_size(), 256);
        assert_eq!(DType::IQ3_S.block_bytes(), 110);
        assert_eq!(DType::IQ3_S.bits_per_weight(), 3.4375);
        assert_eq!(DType::IQ3_S.name(), "iq3_s");
        assert_eq!(DType::IQ3_S.row_bytes(512).unwrap(), 220);
        assert_eq!(DType::IQ3_S.soa_row_bytes(512).unwrap(), 220);
        assert!(DType::IQ3_S.row_bytes(255).is_err());
    }

    #[test]
    fn quant_format_tier_classification() {
        for dt in [DType::F32, DType::F16, DType::BF16, DType::F8_E4M3] {
            assert_eq!(dt.quant_tier(), QuantFormatTier::Floating);
        }
        for dt in [DType::DQ2, DType::DQ4, DType::DQ6, DType::DQ8, DType::Q8_0] {
            assert_eq!(dt.quant_tier(), QuantFormatTier::Production);
        }
        for dt in [
            DType::DQ2_64,
            DType::DQ3,
            DType::DQ3X,
            DType::DQ4R,
            DType::DQ5,
            DType::MXFP4,
            DType::NVFP4,
        ] {
            assert_eq!(dt.quant_tier(), QuantFormatTier::Experimental);
        }
        for dt in [
            DType::Q4_0,
            DType::Q5_0,
            DType::Q5_1,
            DType::Q2_K,
            DType::Q3_K,
            DType::Q4_K,
            DType::Q5_K,
            DType::Q6_K,
            DType::IQ3_XXS,
            DType::IQ3_S,
            DType::IQ4_NL,
            DType::IQ4_XS,
        ] {
            assert_eq!(dt.quant_tier(), QuantFormatTier::LegacyGguf);
        }
    }
}
