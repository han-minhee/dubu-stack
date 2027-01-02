use std::collections::{BTreeMap, BTreeSet};
use std::path::Path;

use anyhow::{Result, ensure};
use serde::{Deserialize, Serialize};

use crate::models::audio::gunzip;
use crate::models::diffusion::gpu_ops::read_safetensors_header;

/// Header report for a `.tzf` / `.tzf.gz` packed TinyASR runtime binary.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct TinyAsrTzfReport {
    pub magic: String,
    pub version: u32,
    pub total_bytes: usize,
    pub tensor_count_hint: u32,
}

/// Inspect raw uncompressed `.tzf` bytes (`TZF3` / `TZF2` / `TZF1` magic header).
pub fn inspect_tinyasr_tzf(bytes: &[u8]) -> Result<TinyAsrTzfReport> {
    ensure!(
        bytes.len() >= 12,
        "TZF file too short ({} bytes)",
        bytes.len()
    );
    let magic = String::from_utf8_lossy(&bytes[0..4]).into_owned();
    ensure!(
        magic.starts_with("TZF"),
        "unexpected TinyASR magic {magic:?} (expected TZF*)"
    );
    let version = magic
        .as_bytes()
        .get(3)
        .copied()
        .and_then(|b| (b as char).to_digit(10))
        .unwrap_or(0);
    let tensor_count_hint = u32::from_le_bytes([bytes[4], bytes[5], bytes[6], bytes[7]]);
    Ok(TinyAsrTzfReport {
        magic,
        version,
        total_bytes: bytes.len(),
        tensor_count_hint,
    })
}

/// Decompress and inspect a `.tzf.gz` runtime model using the pure-Rust gzip decoder.
pub fn inspect_tinyasr_tzf_gz(gz_bytes: &[u8]) -> Result<TinyAsrTzfReport> {
    let raw = gunzip(gz_bytes)?;
    inspect_tinyasr_tzf(&raw)
}

/// Header report for a float32 TinyASR `.safetensors` checkpoint.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct TinyAsrSafetensorsReport {
    pub path: String,
    pub total_tensors: usize,
    pub encoder_stacks: usize,
    pub has_decoder: bool,
    pub has_joiner: bool,
    pub dtype_counts: BTreeMap<String, usize>,
}

/// Inspect a float32 TinyASR `.safetensors` header without loading payload weights.
pub fn inspect_tinyasr_safetensors(path: &Path) -> Result<TinyAsrSafetensorsReport> {
    let (_data_start, tensors) = read_safetensors_header(path)?;
    let mut stacks = BTreeSet::new();
    let mut dtypes: BTreeMap<String, usize> = BTreeMap::new();
    let mut has_dec = false;
    let mut has_join = false;
    for (k, meta) in &tensors {
        *dtypes.entry(meta.dtype.clone()).or_insert(0) += 1;
        if let Some(rest) = k.strip_prefix("encoder.encoders.")
            && let Some((idx_s, _)) = rest.split_once('.')
            && let Ok(idx) = idx_s.parse::<usize>()
        {
            stacks.insert(idx);
        }
        if k.starts_with("decoder.") {
            has_dec = true;
        }
        if k.starts_with("joiner.") {
            has_join = true;
        }
    }
    Ok(TinyAsrSafetensorsReport {
        path: path.display().to_string(),
        total_tensors: tensors.len(),
        encoder_stacks: stacks.len(),
        has_decoder: has_dec,
        has_joiner: has_join,
        dtype_counts: dtypes,
    })
}

/// Symmetric blockwise INT4 packed matrix (2 signed nibbles in `[-7, 7]` per byte + `f32` scale
/// per block of `block_size` weights along `cols`).
#[derive(Debug, Clone)]
pub struct Int4BlockMatrix {
    pub rows: usize,
    pub cols: usize,
    pub block_size: usize,
    /// Packed low nibble = even col, high nibble = odd col (stored biased by +8 in `1..=15`).
    pub packed: Vec<u8>,
    pub scales: Vec<f32>,
}

/// Quantize a row-major FP32 matrix `[rows, cols]` into blockwise symmetric INT4.
pub fn quantize_int4_blockwise(
    w: &[f32],
    rows: usize,
    cols: usize,
    block_size: usize,
) -> Int4BlockMatrix {
    let bs = block_size.max(2).next_multiple_of(2);
    let blocks_per_row = cols.div_ceil(bs);
    let row_bytes = cols.div_ceil(2);
    let mut packed = vec![0x88u8; rows * row_bytes];
    let mut scales = vec![0.0f32; rows * blocks_per_row];

    for r in 0..rows {
        let wr = &w[r * cols..(r + 1) * cols];
        let pr = &mut packed[r * row_bytes..(r + 1) * row_bytes];
        let sr = &mut scales[r * blocks_per_row..(r + 1) * blocks_per_row];
        for (b, scale_slot) in sr.iter_mut().enumerate() {
            let c0 = b * bs;
            let c1 = (c0 + bs).min(cols);
            let mut max_abs = 0.0f32;
            for &v in &wr[c0..c1] {
                let a = v.abs();
                if a > max_abs {
                    max_abs = a;
                }
            }
            let sc = if max_abs == 0.0 { 1.0 } else { max_abs / 7.0 };
            let inv = sc.recip();
            *scale_slot = sc;
            for c in c0..c1 {
                let q = (wr[c] * inv).round().clamp(-7.0, 7.0) as i8;
                let u = (q + 8) as u8;
                let byte = &mut pr[c / 2];
                if c & 1 == 0 {
                    *byte = (*byte & 0xF0) | (u & 0x0F);
                } else {
                    *byte = (*byte & 0x0F) | ((u & 0x0F) << 4);
                }
            }
        }
    }
    Int4BlockMatrix {
        rows,
        cols,
        block_size: bs,
        packed,
        scales,
    }
}

#[inline]
fn dot_int4_block_scalar(x: &[f32], packed: &[u8], c0: usize, c1: usize) -> f32 {
    let mut acc = 0.0f32;
    let mut c = c0;
    while c + 1 < c1 {
        let b = packed[c / 2];
        let q0 = ((b & 0x0F) as i32) - 8;
        let q1 = ((b >> 4) as i32) - 8;
        acc += x[c] * (q0 as f32) + x[c + 1] * (q1 as f32);
        c += 2;
    }
    if c < c1 {
        let b = packed[c / 2];
        let q0 = ((b & 0x0F) as i32) - 8;
        acc += x[c] * (q0 as f32);
    }
    acc
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma")]
unsafe fn dot_int4_block_avx2(x: &[f32], packed: &[u8], c0: usize, c1: usize) -> f32 {
    use std::arch::x86_64::*;
    let mut acc = _mm256_setzero_ps();
    let bias = _mm256_set1_epi32(8);
    let mask = _mm256_set1_epi32(0x0F);
    let mut c = c0;
    while c + 8 <= c1 {
        let b0 = unsafe { *packed.get_unchecked(c / 2) } as i32;
        let b1 = unsafe { *packed.get_unchecked(c / 2 + 1) } as i32;
        let b2 = unsafe { *packed.get_unchecked(c / 2 + 2) } as i32;
        let b3 = unsafe { *packed.get_unchecked(c / 2 + 3) } as i32;
        let nibs = _mm256_setr_epi32(
            b0 & 0x0F,
            (b0 >> 4) & 0x0F,
            b1 & 0x0F,
            (b1 >> 4) & 0x0F,
            b2 & 0x0F,
            (b2 >> 4) & 0x0F,
            b3 & 0x0F,
            (b3 >> 4) & 0x0F,
        );
        let q_i32 = _mm256_sub_epi32(_mm256_and_si256(nibs, mask), bias);
        let q_f32 = _mm256_cvtepi32_ps(q_i32);
        let xv = unsafe { _mm256_loadu_ps(x.as_ptr().add(c)) };
        acc = _mm256_fmadd_ps(xv, q_f32, acc);
        c += 8;
    }
    let mut tmp = [0.0f32; 8];
    unsafe { _mm256_storeu_ps(tmp.as_mut_ptr(), acc) };
    let mut sum: f32 = tmp.iter().sum();
    if c < c1 {
        sum += dot_int4_block_scalar(x, packed, c, c1);
    }
    sum
}

#[cfg(target_arch = "aarch64")]
#[target_feature(enable = "neon")]
unsafe fn dot_int4_block_neon(x: &[f32], packed: &[u8], c0: usize, c1: usize) -> f32 {
    use std::arch::aarch64::*;
    let mut acc = vdupq_n_f32(0.0);
    let mut c = c0;
    while c + 8 <= c1 {
        let b0 = unsafe { *packed.get_unchecked(c / 2) } as i32;
        let b1 = unsafe { *packed.get_unchecked(c / 2 + 1) } as i32;
        let b2 = unsafe { *packed.get_unchecked(c / 2 + 2) } as i32;
        let b3 = unsafe { *packed.get_unchecked(c / 2 + 3) } as i32;
        let lo_q = [
            ((b0 & 0x0F) - 8) as f32,
            (((b0 >> 4) & 0x0F) - 8) as f32,
            ((b1 & 0x0F) - 8) as f32,
            (((b1 >> 4) & 0x0F) - 8) as f32,
        ];
        let hi_q = [
            ((b2 & 0x0F) - 8) as f32,
            (((b2 >> 4) & 0x0F) - 8) as f32,
            ((b3 & 0x0F) - 8) as f32,
            (((b3 >> 4) & 0x0F) - 8) as f32,
        ];
        let q0 = unsafe { vld1q_f32(lo_q.as_ptr()) };
        let q1 = unsafe { vld1q_f32(hi_q.as_ptr()) };
        let x0 = unsafe { vld1q_f32(x.as_ptr().add(c)) };
        let x1 = unsafe { vld1q_f32(x.as_ptr().add(c + 4)) };
        acc = vfmaq_f32(acc, x0, q0);
        acc = vfmaq_f32(acc, x1, q1);
        c += 8;
    }
    let mut sum = vaddvq_f32(acc);
    if c < c1 {
        sum += dot_int4_block_scalar(x, packed, c, c1);
    }
    sum
}

/// Runtime-dispatched SIMD INT4 GEMM (`out[batch, rows] = x[batch, cols] * W^T`).
///
/// Uses `AVX2+FMA` on x86_64, `NEON` on aarch64, and clean scalar fallback elsewhere.
pub fn int4_gemm_simd(x: &[f32], w: &Int4BlockMatrix, batch: usize) -> Vec<f32> {
    let cols = w.cols;
    let rows = w.rows;
    let bs = w.block_size;
    let bpr = cols.div_ceil(bs);
    let row_bytes = cols.div_ceil(2);
    let mut out = vec![0.0f32; batch * rows];
    #[cfg(target_arch = "x86_64")]
    let use_avx2 = std::is_x86_feature_detected!("avx2") && std::is_x86_feature_detected!("fma");
    for bt in 0..batch {
        let xb = &x[bt * cols..(bt + 1) * cols];
        let ob = &mut out[bt * rows..(bt + 1) * rows];
        for (r, slot) in ob.iter_mut().enumerate() {
            let pr = &w.packed[r * row_bytes..(r + 1) * row_bytes];
            let sr = &w.scales[r * bpr..(r + 1) * bpr];
            let mut acc = 0.0f32;
            for (b, &sc) in sr.iter().enumerate() {
                let c0 = b * bs;
                let c1 = (c0 + bs).min(cols);
                #[cfg(target_arch = "x86_64")]
                let block_dot = if use_avx2 {
                    unsafe { dot_int4_block_avx2(xb, pr, c0, c1) }
                } else {
                    dot_int4_block_scalar(xb, pr, c0, c1)
                };
                #[cfg(target_arch = "aarch64")]
                let block_dot = unsafe { dot_int4_block_neon(xb, pr, c0, c1) };
                #[cfg(not(any(target_arch = "x86_64", target_arch = "aarch64")))]
                let block_dot = dot_int4_block_scalar(xb, pr, c0, c1);
                acc += block_dot * sc;
            }
            *slot = acc;
        }
    }
    out
}
