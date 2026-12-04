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

/// Tensor element / block storage data types supported by uma-engine.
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
}

impl DType {
    /// Number of scalar elements per quantization block (1 for unquantized).
    pub const fn block_size(self) -> usize {
        match self {
            Self::F32 | Self::F16 | Self::BF16 => 1,
            Self::Q4_0 | Self::Q8_0 => 32,
            Self::Q4_K | Self::Q6_K => 256,
        }
    }

    /// Raw GGML byte size of a single block.
    pub const fn block_bytes(self) -> usize {
        match self {
            Self::F32 => 4,
            Self::F16 | Self::BF16 => 2,
            Self::Q4_0 => 18,  // 2B f16 scale + 16B nibbles
            Self::Q8_0 => 34,  // 2B f16 scale + 32B i8
            Self::Q4_K => 144, // 2B d + 2B dmin + 12B scales + 128B qs
            Self::Q6_K => 210, // 128B ql + 64B qh + 16B scales + 2B d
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
            // Q4_0 SoA: 16B qs + 2B scale (padded to 4B pairs across row)
            Self::Q4_0 => n_blocks * 16 + n_blocks.div_ceil(2) * 4,
            // Q8_0 SoA: 32B qs + 2B scale (padded to 4B pairs across row)
            Self::Q8_0 => n_blocks * 32 + n_blocks.div_ceil(2) * 4,
            // Q4_K SoA: 128B qs + 32B (8 x u32 packed f16 scale/min pairs) = 160B (16B aligned)
            Self::Q4_K => n_blocks * 160,
            Self::Q6_K => n_blocks * self.block_bytes(),
        })
    }

    pub const fn is_quantized(self) -> bool {
        matches!(self, Self::Q4_0 | Self::Q8_0 | Self::Q4_K | Self::Q6_K)
    }

    pub const fn name(self) -> &'static str {
        match self {
            Self::F32 => "f32",
            Self::F16 => "f16",
            Self::BF16 => "bf16",
            Self::Q4_0 => "q4_0",
            Self::Q8_0 => "q8_0",
            Self::Q4_K => "q4_k",
            Self::Q6_K => "q6_k",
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
            other => Err(CoreError::UnsupportedDType(format!("dtype id {other}"))),
        }
    }
}

/// Align `val` up to `align` (must be power of two).
#[inline]
pub const fn align_up(val: usize, align: usize) -> usize {
    (val + align - 1) & !(align - 1)
}
