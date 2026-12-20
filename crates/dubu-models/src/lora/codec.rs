#[allow(unused_imports)]
use super::*;

#[allow(unused_imports)]
use crate::arch::PackedMoeProj;
#[allow(unused_imports)]
use crate::config::{ModelConfig, ModelError, Result};
#[allow(unused_imports)]
use crate::scratch::WeightMatrix;
#[allow(unused_imports)]
use dubu_core::{
    DType, dequantize_row, quantize_q8_0_row, repack_q8_0_bytes, repack_q8_0_multi_bytes,
};
#[allow(unused_imports)]
use dubu_gguf::{GgmlType, GgufFile, GgufWriter};
#[allow(unused_imports)]
use dubu_kernels::lora::{
    LoraGpuDtype, lora_bgmv_batch_y_strided, lora_expand_add_strided, lora_fused_apply_y_strided,
    lora_moe_topk_fused, lora_packed_expand_2, lora_packed_expand_3, lora_shrink,
};
#[allow(unused_imports)]
use dubu_kernels::{GpuBuffer, UmaDevice};
#[allow(unused_imports)]
use half::{bf16, f16};
#[allow(unused_imports)]
use rayon::prelude::*;
#[allow(unused_imports)]
use serde::{Deserialize, Serialize};
#[allow(unused_imports)]
use serde_json::Value;
#[allow(unused_imports)]
use std::collections::{BTreeMap, HashMap};
#[allow(unused_imports)]
use std::path::{Path, PathBuf};
#[allow(unused_imports)]
use std::str::FromStr;

pub(super) fn encode_f32_to_words(data: &[f32], dtype: LoraDtype) -> Vec<u32> {
    match dtype {
        LoraDtype::F32 => data.iter().map(|v| v.to_bits()).collect(),
        LoraDtype::F16 => {
            let mut words = vec![0u32; data.len().div_ceil(2).max(1)];
            for (i, &v) in data.iter().enumerate() {
                let bits = f16::from_f32(v).to_bits() as u32;
                if (i & 1) == 0 {
                    words[i / 2] |= bits;
                } else {
                    words[i / 2] |= bits << 16;
                }
            }
            words
        }
        LoraDtype::Bf16 => {
            let mut words = vec![0u32; data.len().div_ceil(2).max(1)];
            for (i, &v) in data.iter().enumerate() {
                let bits = bf16::from_f32(v).to_bits() as u32;
                if (i & 1) == 0 {
                    words[i / 2] |= bits;
                } else {
                    words[i / 2] |= bits << 16;
                }
            }
            words
        }
    }
}

pub(super) fn decode_words_to_f32(words: &[u32], len: usize, dtype: LoraDtype) -> Vec<f32> {
    match dtype {
        LoraDtype::F32 => words[..len].iter().map(|&w| f32::from_bits(w)).collect(),
        LoraDtype::F16 => (0..len)
            .map(|i| {
                let w = words[i / 2];
                let bits = if (i & 1) == 0 {
                    (w & 0xFFFF) as u16
                } else {
                    (w >> 16) as u16
                };
                f16::from_bits(bits).to_f32()
            })
            .collect(),
        LoraDtype::Bf16 => (0..len)
            .map(|i| {
                let w = words[i / 2];
                let bits = if (i & 1) == 0 {
                    (w & 0xFFFF) as u16
                } else {
                    (w >> 16) as u16
                };
                bf16::from_bits(bits).to_f32()
            })
            .collect(),
    }
}

pub(super) fn decode_raw_slice_to_f32(raw: &[u8], dtype: LoraDtype) -> Result<Vec<f32>> {
    let f32s = match dtype {
        LoraDtype::F32 => raw
            .as_chunks::<4>()
            .0
            .iter()
            .map(|c| f32::from_le_bytes(*c))
            .collect(),
        LoraDtype::F16 => raw
            .as_chunks::<2>()
            .0
            .iter()
            .map(|c| f16::from_le_bytes(*c).to_f32())
            .collect(),
        LoraDtype::Bf16 => raw
            .as_chunks::<2>()
            .0
            .iter()
            .map(|c| bf16::from_le_bytes(*c).to_f32())
            .collect(),
    };
    Ok(f32s)
}

pub(super) fn transpose_2d(src: &[f32], rows: usize, cols: usize) -> Vec<f32> {
    let mut dst = vec![0.0f32; rows * cols];
    for r in 0..rows {
        for c in 0..cols {
            dst[c * rows + r] = src[r * cols + c];
        }
    }
    dst
}
