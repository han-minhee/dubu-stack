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
    UQ4_BF = 11,
    U_PROG24 = 12,
    U_SPQ3 = 13,
    U3_TMAC = 14,
    U3_TMAC_64 = 15,
    U2_TMAC = 16,
    Q5_0 = 17,
    Q5_1 = 18,
    F8_E4M3 = 19,
    IQ3_XXS = 20,
    IQ4_NL = 21,
    U2_I8 = 22,
    U3_SLICED = 23,
    U_SPQ3_LDLQ = 24,
    U_RES24 = 25,
    U_PROG45 = 26,
    U_PROG46 = 27,
    U8_H = 28,
    U2_I8_64 = 29,
    U_XSH_TCQ = 30,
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
            | Self::U_PROG24
            | Self::U_SPQ3
            | Self::U3_TMAC
            | Self::U2_TMAC
            | Self::U2_I8
            | Self::U3_SLICED
            | Self::U_SPQ3_LDLQ
            | Self::U_RES24
            | Self::U_PROG45
            | Self::U_PROG46
            | Self::U8_H
            | Self::U_XSH_TCQ => 32,
            Self::NVFP4 | Self::UQ4_BF | Self::U3_TMAC_64 | Self::U2_I8_64 => 64,
            Self::Q3_K | Self::Q4_K | Self::Q5_K | Self::Q6_K | Self::IQ3_XXS => 256,
        }
    }

    /// Raw byte size of a single block.
    pub const fn block_bytes(self) -> usize {
        match self {
            Self::F32 => 4,
            Self::F16 | Self::BF16 => 2,
            Self::F8_E4M3 => 1,
            Self::IQ3_XXS => 98,
            Self::Q4_0 | Self::IQ4_NL => 18, // 2B f16 scale + 16B nibbles
            Self::Q5_0 => 22,                // 2B f16 scale + 4B qh + 16B nibbles
            Self::Q5_1 => 24,                // 2B f16 scale + 2B f16 min + 4B qh + 16B nibbles
            Self::Q8_0 => 34,                // 2B f16 scale + 32B i8
            Self::Q3_K => 110,               // 32B hmask + 64B qs + 12B scales + 2B f16 d
            Self::Q4_K => 144,               // 2B d + 2B dmin + 12B scales + 128B qs
            Self::Q5_K => 176,               // 2B d + 2B dmin + 12B scales + 32B qh + 128B qs
            Self::Q6_K => 210,               // 128B ql + 64B qh + 16B scales + 2B d
            Self::NVFP4 => 36,               // 4B ue4m3[4] + 32B nibbles
            Self::MXFP4 => 17,               // 1B e8m0 + 16B nibbles
            Self::UQ4_BF => 36,              // 32B nibbles + 4B bf16 (scale, min)
            Self::U_PROG24 => 17,            // 8B plane_hi + 8B plane_lo + 1B Row-Quad UE5M3 scale
            Self::U_SPQ3 => 13,              // 12B bitplanes + 1B UE5M3 scale (+ row outlier list)
            Self::U3_TMAC => 13,             // 12B bitplanes + 1B Row-Quad UE5M3 scale
            Self::U3_TMAC_64 => 25,          // 24B bitplanes + 1B Row-Quad UE5M3 scale
            Self::U2_TMAC => 9,              // 8B bitplanes + 1B Row-Quad UE5M3 scale
            Self::U2_I8 => 9,                // 8B plane_b2 + 1B Row-Quad UE5M3 scale
            Self::U3_SLICED => 13,           // 8B plane_b2 + 4B plane_b1 + 1B Row-Quad UE5M3 scale
            Self::U_SPQ3_LDLQ => 13,         // 12B U3_SLICED + 1B UE5M3 (+ 16/row rotated outliers)
            Self::U_RES24 => 18,             // 8B base + 1B s_base + 8B res + 1B s_res
            Self::U_PROG45 => 21,            // 16B plane_b4 + 4B plane_b1 + 1B Row-Quad UE5M3 scale
            Self::U_PROG46 => 25,            // 16B plane_b4 + 8B plane_b2 + 1B Row-Quad UE5M3 scale
            Self::U8_H => 33,                // 32B i8 + 1B Row-Quad UE5M3 scale
            Self::U2_I8_64 => 17,            // 16B plane_b2 + 1B Row-Quad UE5M3 scale (G=64)
            Self::U_XSH_TCQ => 13,           // 12B trellis bit-window + 1B Row-Quad UE5M3 scale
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
            Self::IQ3_XXS | Self::IQ4_NL => n_blocks * self.block_bytes(),
            Self::Q5_0 => n_blocks * 22,
            Self::Q5_1 => n_blocks * 24,
            // Q8_0 SoA: 32B qs + 2B scale (padded to 4B pairs across row)
            Self::Q8_0 => n_blocks * 32 + n_blocks.div_ceil(2) * 4,
            Self::Q3_K => n_blocks * 110,
            // Q4_K SoA: 128B qs + 32B (8 x u32 packed f16 scale/min pairs) = 160B (16B aligned)
            Self::Q4_K => n_blocks * 160,
            Self::Q5_K => n_blocks * 176,
            Self::Q6_K => n_blocks * self.block_bytes(),
            Self::NVFP4 => n_blocks * 36,
            Self::MXFP4 => n_blocks * 17,
            Self::UQ4_BF => n_blocks * 36,
            Self::U_PROG24 => n_blocks * 17,
            Self::U_SPQ3 => n_blocks * 13 + crate::uma_quant::SPQ3_OUTLIERS_PER_ROW * 4,
            Self::U3_TMAC => n_blocks * 13,
            Self::U3_TMAC_64 => n_blocks * 25,
            Self::U2_TMAC => n_blocks * 9,
            Self::U2_I8 => n_blocks * 9,
            Self::U3_SLICED => n_blocks * 13,
            Self::U_SPQ3_LDLQ => {
                n_blocks * 13 + crate::uma_quant_v3::SPQ3_LDLQ_OUTLIERS_PER_ROW * 4
            }
            Self::U_RES24 => n_blocks * 18,
            Self::U_PROG45 => n_blocks * 21,
            Self::U_PROG46 => n_blocks * 25,
            Self::U8_H => n_blocks * 33,
            Self::U2_I8_64 => n_blocks * 17,
            Self::U_XSH_TCQ => n_blocks * 13,
        })
    }

    pub const fn is_quantized(self) -> bool {
        !matches!(self, Self::F32 | Self::F16 | Self::BF16)
    }

    pub const fn name(self) -> &'static str {
        match self {
            Self::F32 => "f32",
            Self::F16 => "f16",
            Self::BF16 => "bf16",
            Self::F8_E4M3 => "f8_e4m3",
            Self::Q4_0 => "q4_0",
            Self::IQ3_XXS => "iq3_xxs",
            Self::IQ4_NL => "iq4_nl",
            Self::Q5_0 => "q5_0",
            Self::Q5_1 => "q5_1",
            Self::Q8_0 => "q8_0",
            Self::Q3_K => "q3_k",
            Self::Q4_K => "q4_k",
            Self::Q5_K => "q5_k",
            Self::Q6_K => "q6_k",
            Self::NVFP4 => "nvfp4",
            Self::MXFP4 => "mxfp4",
            Self::UQ4_BF => "uq4_bf",
            Self::U_PROG24 => "u_prog24",
            Self::U_SPQ3 => "u_spq3",
            Self::U3_TMAC => "u3_tmac",
            Self::U3_TMAC_64 => "u3_tmac_64",
            Self::U2_TMAC => "u2_tmac",
            Self::U2_I8 => "u2_i8",
            Self::U3_SLICED => "u3_sliced",
            Self::U_SPQ3_LDLQ => "u_spq3_ldlq",
            Self::U_RES24 => "u_res24",
            Self::U_PROG45 => "u_prog45",
            Self::U_PROG46 => "u_prog46",
            Self::U8_H => "u8_h",
            Self::U2_I8_64 => "u2_i8_64",
            Self::U_XSH_TCQ => "u_xsh_tcq",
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
            11 => Ok(Self::UQ4_BF),
            12 => Ok(Self::U_PROG24),
            13 => Ok(Self::U_SPQ3),
            14 => Ok(Self::U3_TMAC),
            15 => Ok(Self::U3_TMAC_64),
            16 => Ok(Self::U2_TMAC),
            17 => Ok(Self::Q5_0),
            18 => Ok(Self::Q5_1),
            19 => Ok(Self::F8_E4M3),
            20 => Ok(Self::IQ3_XXS),
            21 => Ok(Self::IQ4_NL),
            22 => Ok(Self::U2_I8),
            23 => Ok(Self::U3_SLICED),
            24 => Ok(Self::U_SPQ3_LDLQ),
            25 => Ok(Self::U_RES24),
            26 => Ok(Self::U_PROG45),
            27 => Ok(Self::U_PROG46),
            28 => Ok(Self::U8_H),
            29 => Ok(Self::U2_I8_64),
            30 => Ok(Self::U_XSH_TCQ),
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
