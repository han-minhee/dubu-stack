use std::collections::BTreeMap;

use crate::core::DType;
use serde::{Deserialize, Serialize};
use thiserror::Error;

#[derive(Debug, Error)]
pub enum GgufError {
    #[error("I/O error: {0}")]
    Io(#[from] std::io::Error),
    #[error("invalid GGUF file: {0}")]
    InvalidFormat(String),
    #[error("unsupported GGUF type: {0}")]
    Unsupported(String),
    #[error("missing required key or tensor: {0}")]
    Missing(String),
    #[error("core error: {0}")]
    Core(#[from] crate::core::CoreError),
}

pub type Result<T> = std::result::Result<T, GgufError>;

/// GGML tensor storage type codes defined by the GGUF specification.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[allow(non_camel_case_types)]
#[repr(u32)]
pub enum GgmlType {
    F32 = 0,
    F16 = 1,
    Q4_0 = 2,
    Q4_1 = 3,
    Q5_0 = 6,
    Q5_1 = 7,
    Q8_0 = 8,
    Q8_1 = 9,
    Q2_K = 10,
    Q3_K = 11,
    Q4_K = 12,
    Q5_K = 13,
    Q6_K = 14,
    Q8_K = 15,
    IQ3_XXS = 18,
    IQ4_NL = 20,
    IQ3_S = 21,
    IQ4_XS = 23,
    BF16 = 30,
    MXFP4 = 39,
    NVFP4 = 40,
    F8_E4M3 = 43,
}

impl GgmlType {
    pub fn from_u32(v: u32) -> Result<Self> {
        match v {
            0 => Ok(Self::F32),
            1 => Ok(Self::F16),
            2 => Ok(Self::Q4_0),
            3 => Ok(Self::Q4_1),
            6 => Ok(Self::Q5_0),
            7 => Ok(Self::Q5_1),
            8 => Ok(Self::Q8_0),
            9 => Ok(Self::Q8_1),
            10 => Ok(Self::Q2_K),
            11 => Ok(Self::Q3_K),
            12 => Ok(Self::Q4_K),
            13 => Ok(Self::Q5_K),
            14 => Ok(Self::Q6_K),
            15 => Ok(Self::Q8_K),
            18 => Ok(Self::IQ3_XXS),
            20 => Ok(Self::IQ4_NL),
            21 => Ok(Self::IQ3_S),
            23 => Ok(Self::IQ4_XS),
            30 => Ok(Self::BF16),
            39 => Ok(Self::MXFP4),
            40 => Ok(Self::NVFP4),
            43 => Ok(Self::F8_E4M3),
            other => Err(GgufError::Unsupported(format!("ggml_type={other}"))),
        }
    }

    pub fn to_dtype(self) -> Result<DType> {
        match self {
            Self::F32 => Ok(DType::F32),
            Self::F16 => Ok(DType::F16),
            Self::BF16 => Ok(DType::BF16),
            Self::Q4_0 => Ok(DType::Q4_0),
            Self::IQ3_XXS => Ok(DType::IQ3_XXS),
            Self::IQ4_NL => Ok(DType::IQ4_NL),
            Self::IQ3_S => Ok(DType::IQ3_S),
            Self::IQ4_XS => Ok(DType::IQ4_XS),
            Self::Q5_0 => Ok(DType::Q5_0),
            Self::Q5_1 => Ok(DType::Q5_1),
            Self::Q8_0 => Ok(DType::Q8_0),
            Self::Q2_K => Ok(DType::Q2_K),
            Self::Q3_K => Ok(DType::Q3_K),
            Self::Q4_K => Ok(DType::Q4_K),
            Self::Q5_K => Ok(DType::Q5_K),
            Self::Q6_K => Ok(DType::Q6_K),
            Self::MXFP4 => Ok(DType::MXFP4),
            Self::NVFP4 => Ok(DType::NVFP4),
            Self::F8_E4M3 => Ok(DType::F8_E4M3),
            other => Err(GgufError::Unsupported(format!(
                "ggml_type {other:?} is not yet mapped to dubu-core DType"
            ))),
        }
    }

    pub fn from_dtype(dt: DType) -> Result<Self> {
        match dt {
            DType::F32 => Ok(Self::F32),
            DType::F16 => Ok(Self::F16),
            DType::BF16 => Ok(Self::BF16),
            DType::Q4_0 => Ok(Self::Q4_0),
            DType::IQ3_XXS => Ok(Self::IQ3_XXS),
            DType::IQ4_NL => Ok(Self::IQ4_NL),
            DType::IQ3_S => Ok(Self::IQ3_S),
            DType::IQ4_XS => Ok(Self::IQ4_XS),
            DType::Q5_0 => Ok(Self::Q5_0),
            DType::Q5_1 => Ok(Self::Q5_1),
            DType::Q8_0 => Ok(Self::Q8_0),
            DType::Q2_K => Ok(Self::Q2_K),
            DType::Q3_K => Ok(Self::Q3_K),
            DType::Q4_K => Ok(Self::Q4_K),
            DType::Q5_K => Ok(Self::Q5_K),
            DType::Q6_K => Ok(Self::Q6_K),
            DType::MXFP4 => Ok(Self::MXFP4),
            DType::NVFP4 => Ok(Self::NVFP4),
            DType::F8_E4M3 => Ok(Self::F8_E4M3),
            other => Err(GgufError::Unsupported(format!(
                "DType {other:?} has no GgmlType representation"
            ))),
        }
    }
}

#[derive(Debug, Clone, PartialEq)]
pub enum GgufValue {
    U8(u8),
    I8(i8),
    U16(u16),
    I16(i16),
    U32(u32),
    I32(i32),
    F32(f32),
    Bool(bool),
    String(String),
    Array(Vec<GgufValue>),
    U64(u64),
    I64(i64),
    F64(f64),
}

impl GgufValue {
    pub fn as_u32(&self) -> Option<u32> {
        match *self {
            Self::U32(v) => Some(v),
            Self::I32(v) if v >= 0 => Some(v as u32),
            Self::U64(v) => u32::try_from(v).ok(),
            Self::I64(v) if v >= 0 => u32::try_from(v).ok(),
            Self::U16(v) => Some(v as u32),
            Self::U8(v) => Some(v as u32),
            _ => None,
        }
    }

    pub fn as_i32(&self) -> Option<i32> {
        match *self {
            Self::I32(v) => Some(v),
            Self::I16(v) => Some(v as i32),
            Self::I8(v) => Some(v as i32),
            Self::U32(v) => i32::try_from(v).ok(),
            Self::I64(v) => i32::try_from(v).ok(),
            Self::U64(v) => i32::try_from(v).ok(),
            _ => None,
        }
    }

    pub fn as_u64(&self) -> Option<u64> {
        match *self {
            Self::U64(v) => Some(v),
            Self::I64(v) if v >= 0 => Some(v as u64),
            Self::U32(v) => Some(v as u64),
            Self::I32(v) if v >= 0 => Some(v as u64),
            _ => None,
        }
    }

    pub fn as_f32(&self) -> Option<f32> {
        match *self {
            Self::F32(v) => Some(v),
            Self::F64(v) => Some(v as f32),
            Self::U32(v) => Some(v as f32),
            Self::I32(v) => Some(v as f32),
            _ => None,
        }
    }

    pub fn as_bool(&self) -> Option<bool> {
        match *self {
            Self::Bool(b) => Some(b),
            Self::U8(v) => Some(v != 0),
            Self::U32(v) => Some(v != 0),
            Self::I32(v) => Some(v != 0),
            _ => None,
        }
    }

    pub fn as_str(&self) -> Option<&str> {
        match self {
            Self::String(s) => Some(s.as_str()),
            _ => None,
        }
    }

    pub fn as_array(&self) -> Option<&[GgufValue]> {
        match self {
            Self::Array(arr) => Some(arr.as_slice()),
            _ => None,
        }
    }
}

#[derive(Debug, Clone)]
pub struct GgufMetadata {
    pub version: u32,
    pub alignment: usize,
    pub kv: BTreeMap<String, GgufValue>,
}

impl GgufMetadata {
    pub fn get(&self, key: &str) -> Option<&GgufValue> {
        self.kv.get(key)
    }

    pub fn get_str(&self, key: &str) -> Option<&str> {
        self.kv.get(key).and_then(GgufValue::as_str)
    }

    pub fn get_u32(&self, key: &str) -> Option<u32> {
        self.kv.get(key).and_then(GgufValue::as_u32)
    }

    pub fn get_i32(&self, key: &str) -> Option<i32> {
        self.kv.get(key).and_then(GgufValue::as_i32)
    }

    pub fn get_u64(&self, key: &str) -> Option<u64> {
        self.kv.get(key).and_then(GgufValue::as_u64)
    }

    pub fn get_f32(&self, key: &str) -> Option<f32> {
        self.kv.get(key).and_then(GgufValue::as_f32)
    }

    pub fn get_bool(&self, key: &str) -> Option<bool> {
        self.kv.get(key).and_then(GgufValue::as_bool)
    }

    pub fn get_str_array(&self, key: &str) -> Option<Vec<String>> {
        self.kv.get(key)?.as_array().map(|arr| {
            arr.iter()
                .filter_map(|v| v.as_str().map(ToOwned::to_owned))
                .collect()
        })
    }

    pub fn get_u32_array(&self, key: &str) -> Option<Vec<u32>> {
        self.kv
            .get(key)?
            .as_array()
            .map(|arr| arr.iter().filter_map(GgufValue::as_u32).collect())
    }

    pub fn get_i32_array(&self, key: &str) -> Option<Vec<i32>> {
        self.kv
            .get(key)?
            .as_array()
            .map(|arr| arr.iter().filter_map(GgufValue::as_i32).collect())
    }

    pub fn get_u64_array(&self, key: &str) -> Option<Vec<u64>> {
        self.kv
            .get(key)?
            .as_array()
            .map(|arr| arr.iter().filter_map(GgufValue::as_u64).collect())
    }

    pub fn get_f32_array(&self, key: &str) -> Option<Vec<f32>> {
        self.kv
            .get(key)?
            .as_array()
            .map(|arr| arr.iter().filter_map(GgufValue::as_f32).collect())
    }

    pub fn get_bool_array(&self, key: &str) -> Option<Vec<bool>> {
        self.kv
            .get(key)?
            .as_array()
            .map(|arr| arr.iter().filter_map(GgufValue::as_bool).collect())
    }
}

#[derive(Debug, Clone)]
pub struct GgufTensorInfo {
    pub name: String,
    /// Dimensions in GGUF order (`dims[0]` is fastest-varying / inner columns `K`, `dims[1]` is rows `M`).
    pub dims: Vec<usize>,
    pub ggml_type: GgmlType,
    pub offset: usize,
    pub shard_index: usize,
    pub byte_len: usize,
}

impl GgufTensorInfo {
    pub fn n_elements(&self) -> usize {
        if self.dims.is_empty() {
            return 1;
        }
        self.dims
            .iter()
            .copied()
            .try_fold(1usize, usize::checked_mul)
            .unwrap_or(0)
    }

    /// For 2D weight matrices in GGUF (`[cols, rows]` in GGML order), return `(rows, cols)`.
    pub fn matrix_shape(&self) -> Result<(usize, usize)> {
        let mut dims = self.dims.as_slice();
        while dims.len() > 2 && dims.last() == Some(&1) {
            dims = &dims[..dims.len() - 1];
        }
        match dims {
            [cols, rows] => Ok((*rows, *cols)),
            [len] => Ok((1, *len)),
            other => Err(GgufError::InvalidFormat(format!(
                "tensor {} has unexpected rank {:?}",
                self.name, other
            ))),
        }
    }

    /// For 3D packed weight tensors in GGUF (`[cols, rows, slices]` in GGML order), return `(slices, rows, cols)`.
    pub fn shape_3d(&self) -> Result<(usize, usize, usize)> {
        let mut dims = self.dims.as_slice();
        while dims.len() > 3 && dims.last() == Some(&1) {
            dims = &dims[..dims.len() - 1];
        }
        match dims {
            [cols, rows, slices] => Ok((*slices, *rows, *cols)),
            [cols, rows] => Ok((1, *rows, *cols)),
            other => Err(GgufError::InvalidFormat(format!(
                "tensor {} expected 3D shape, got {:?}",
                self.name, other
            ))),
        }
    }

    /// Byte length of one 2D `[rows, cols]` slice inside a 3D packed tensor.
    pub fn slice_byte_size(&self) -> Result<usize> {
        let (_slices, rows, cols) = self.shape_3d()?;
        let dtype = self.ggml_type.to_dtype()?;
        let bs = dtype.block_size();
        if !cols.is_multiple_of(bs) {
            return Err(GgufError::InvalidFormat(format!(
                "tensor {} cols {cols} not divisible by block size {bs}",
                self.name
            )));
        }
        rows.checked_mul(cols / bs)
            .and_then(|v| v.checked_mul(dtype.block_bytes()))
            .ok_or_else(|| {
                GgufError::InvalidFormat(format!("tensor {} slice byte size overflow", self.name))
            })
    }
}
