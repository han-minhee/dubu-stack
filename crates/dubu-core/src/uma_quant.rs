use std::sync::OnceLock;

use half::bf16;
use rayon::prelude::*;

use crate::dtype::{CoreError, Result};

/// Convert an `f32` to IEEE-754 `bf16` raw bits (round-to-nearest-even).
#[inline]
pub fn f32_to_bf16_bits(val: f32) -> u16 {
    bf16::from_f32(val).to_bits()
}

/// Convert raw IEEE-754 `bf16` bits to `f32`.
#[inline]
pub fn bf16_bits_to_f32(bits: u16) -> f32 {
    f32::from_bits((bits as u32) << 16)
}

/// Pack two `f32` values as a `(lo_bf16 | (hi_bf16 << 16))` `u32` word.
#[inline]
pub fn pack_bf16_pair(lo: f32, hi: f32) -> u32 {
    (f32_to_bf16_bits(lo) as u32) | ((f32_to_bf16_bits(hi) as u32) << 16)
}

/// Encode a non-negative `f32` scale into **UE5M3** (8-bit unsigned float: 5-bit exp bias 17, 3-bit mantissa).
///
/// Value `0` encodes exact `0.0`. Non-zero values use normal exponents `1..=31` covering
/// `[2^-16 ≈ 1.526e-5, 2^14 * 1.875 = 30720.0]`, giving 8x finer scale granularity than OCP E8M0
/// at the exact same 1 byte per block while decoding branchlessly into IEEE-754 `f32`:
/// `((e + 110) << 23) | (m << 20)`.
#[inline]
pub fn f32_to_ue5m3(val: f32) -> u8 {
    if !val.is_finite() || val <= 0.0 {
        return 0;
    }
    let min_val = f32::from_bits(111u32 << 23); // e=1, m=0 -> 2^-16
    if val < min_val * 0.5 {
        return 0;
    }
    if val <= min_val {
        return 0x08; // e=1, m=0
    }
    let max_val = f32::from_bits((141u32 << 23) | (7u32 << 20)); // e=31, m=7 -> 30720.0
    if val >= max_val {
        return 0xFF;
    }
    let bits = val.to_bits();
    let exp_f32 = ((bits >> 23) & 0xFF) as i32;
    let mant_f32 = bits & 0x007F_FFFF;
    let mut e = exp_f32 - 110;
    // Round 23-bit mantissa to top 3 bits (round-to-nearest-even).
    let rem = mant_f32 & ((1 << 20) - 1);
    let half_ulp = 1 << 19;
    let lsb = (mant_f32 >> 20) & 1;
    let mut m = (mant_f32 >> 20) + u32::from(rem > half_ulp || (rem == half_ulp && lsb == 1));
    if m >= 8 {
        m = 0;
        e += 1;
    }
    if e <= 0 {
        return 0x08;
    }
    if e >= 31 && m > 7 {
        return 0xFF;
    }
    if e > 31 {
        return 0xFF;
    }
    (((e as u32) << 3) | (m & 7)) as u8
}

/// Decode a **UE5M3** byte into `f32` (matches GPU branchless bitcast exactly).
#[inline]
pub fn ue5m3_to_f32(byte: u8) -> f32 {
    if byte == 0 {
        0.0
    } else {
        let b = byte as u32;
        let bits = (((b >> 3) + 110) << 23) | ((b & 7) << 20);
        f32::from_bits(bits)
    }
}

/// Apply an orthogonal, self-inverse normalized 32-point Fast Walsh-Hadamard Transform (`H_32 / sqrt(32)`).
#[inline]
pub fn fwht_block32_inplace(buf: &mut [f32]) {
    debug_assert_eq!(buf.len(), 32);
    let mut h = 1usize;
    while h < 32 {
        let mut i = 0usize;
        while i < 32 {
            for j in i..(i + h) {
                let x = buf[j];
                let y = buf[j + h];
                buf[j] = x + y;
                buf[j + h] = x - y;
            }
            i += h * 2;
        }
        h *= 2;
    }
    const INV_SQRT32: f32 = 0.176_776_7_f32;
    for v in buf.iter_mut() {
        *v *= INV_SQRT32;
    }
}

/// Apply block-32 FWHT across every 32-element chunk of a buffer whose length is divisible by 32.
pub fn fwht_blocks32(data: &mut [f32]) -> Result<()> {
    if !data.len().is_multiple_of(32) {
        return Err(CoreError::ShapeMismatch(format!(
            "fwht_blocks32 length {} not divisible by 32",
            data.len()
        )));
    }
    for chunk in data.as_chunks_mut::<32>().0 {
        fwht_block32_inplace(chunk);
    }
    Ok(())
}

/// Pack 4 rows' UE5M3 scales per block into `[row_quad][blk]` `u32` words.
pub(crate) fn pack_rowquad_ue5m3_scales(
    scales_row_major: &[u8],
    rows: usize,
    blocks_per_row: usize,
) -> Vec<u32> {
    let row_quads = rows.div_ceil(4);
    let mut out = vec![0u32; row_quads * blocks_per_row];
    for rq in 0..row_quads {
        for b in 0..blocks_per_row {
            let mut packed = 0u32;
            for r in 0..4 {
                let row = rq * 4 + r;
                if row < rows {
                    let s = scales_row_major[row * blocks_per_row + b] as u32;
                    packed |= s << (r * 8);
                }
            }
            out[rq * blocks_per_row + b] = packed;
        }
    }
    out
}

/// Unpack one row's UE5M3 scale for block `b` from Row-Quad packed `scales`.
#[inline]
pub(crate) fn unpack_rowquad_ue5m3(
    scales: &[u32],
    blocks_per_row: usize,
    row: usize,
    b: usize,
) -> f32 {
    let rq = row / 4;
    let r = row % 4;
    let word = scales[rq * blocks_per_row + b];
    ue5m3_to_f32(((word >> (r * 8)) & 0xFF) as u8)
}

// ============================================================================
// Hack 1: UQ4_BF (UMA-Aligned Block-64 4-bit + BF16 (scale, min), 4.50 bpw)
// ============================================================================

/// UMA-native block-64 asymmetric 4-bit quantization with BF16 `(scale, min)` packed per block.
///
/// Storage per 64 weights:
/// - `qs`: 8 `u32` words (32 bytes, 2 x 128-bit coalesced loads per block). Rows padded to multiple of 4.
/// - `scales_mins`: 1 `u32` word (4 bytes) packing `(scale_bf16 | (min_bf16 << 16))` per block.
///   Total = 36 bytes / 64 weights = **4.50 bpw** (10% smaller than `Q4_K SoA`'s 5.00 bpw, zero branchy f16 decode).
#[derive(Debug, Clone)]
pub struct RepackedUQ4Bf {
    pub rows: usize,
    pub cols: usize,
    pub padded_rows: usize,
    pub qs: Vec<u32>,
    pub scales_mins: Vec<u32>,
}

impl RepackedUQ4Bf {
    pub fn bits_per_weight(&self) -> f64 {
        let bytes = (self.qs.len() + self.scales_mins.len()) * 4;
        (bytes as f64 * 8.0) / (self.rows * self.cols) as f64
    }

    pub fn byte_len(&self) -> usize {
        (self.qs.len() + self.scales_mins.len()) * 4
    }
}

pub(crate) fn validate_quant_shape(
    name: &str,
    weights: &[f32],
    rows: usize,
    cols: usize,
    col_align: usize,
) -> Result<()> {
    if rows == 0 || cols == 0 {
        return Err(CoreError::ShapeMismatch(format!(
            "{name} requires non-zero rows ({rows}) and cols ({cols})"
        )));
    }
    if col_align > 1 && !cols.is_multiple_of(col_align) {
        return Err(CoreError::ShapeMismatch(format!(
            "{name} cols {cols} must be divisible by {col_align}"
        )));
    }
    let expected = rows.checked_mul(cols).ok_or_else(|| {
        CoreError::ShapeMismatch(format!("{name} shape {rows}x{cols} overflows usize"))
    })?;
    if weights.len() != expected {
        return Err(CoreError::ShapeMismatch(format!(
            "{name} weights length mismatch"
        )));
    }
    Ok(())
}

pub(crate) fn validate_imatrix(name: &str, cols: usize, imp: Option<&[f32]>) -> Result<()> {
    if let Some(im) = imp
        && im.len() != cols
    {
        return Err(CoreError::ShapeMismatch(format!(
            "{name} imatrix length {} != cols {cols}",
            im.len()
        )));
    }
    Ok(())
}

pub fn quantize_uq4_bf(weights: &[f32], rows: usize, cols: usize) -> Result<RepackedUQ4Bf> {
    quantize_uq4_bf_with_imatrix(weights, rows, cols, None)
}

/// Quantize into `UQ4_BF` (`4.50 bpw`) with importance-aware range clipping and WLS `(scale, min)` fit.
pub fn quantize_uq4_bf_with_imatrix(
    weights: &[f32],
    rows: usize,
    cols: usize,
    imp: Option<&[f32]>,
) -> Result<RepackedUQ4Bf> {
    validate_quant_shape("uq4_bf", weights, rows, cols, 64)?;
    validate_imatrix("uq4_bf", cols, imp)?;
    let padded_rows = rows.div_ceil(4) * 4;
    let blocks_per_row = cols / 64;
    let mut qs = vec![0u32; padded_rows * blocks_per_row * 8];
    let mut scales_mins = vec![0u32; padded_rows * blocks_per_row];

    const CLIP_RATIOS: [f32; 6] = [1.00, 0.96, 0.92, 0.88, 0.84, 0.78];

    qs[..rows * blocks_per_row * 8]
        .par_chunks_mut(blocks_per_row * 8)
        .zip(scales_mins[..rows * blocks_per_row].par_chunks_mut(blocks_per_row))
        .enumerate()
        .for_each(|(row, (qs_row, sm_row))| {
            let src_row = &weights[row * cols..(row + 1) * cols];
            for b in 0..blocks_per_row {
                let blk = &src_row[b * 64..(b + 1) * 64];
                let imp_blk = imp.map(|im| &im[b * 64..(b + 1) * 64]);

                let mut vmin = f32::INFINITY;
                let mut vmax = f32::NEG_INFINITY;
                let mut w_sum = 0.0f64;
                let mut wx_sum = 0.0f64;
                for i in 0..64 {
                    let v = blk[i];
                    vmin = vmin.min(v);
                    vmax = vmax.max(v);
                    let wi = imp_blk.map_or(1.0f64, |im| im[i] as f64);
                    w_sum += wi;
                    wx_sum += wi * (v as f64);
                }

                let full_span = (vmax - vmin).max(0.0);
                if full_span <= 0.0 || w_sum <= 0.0 {
                    let sm_word = pack_bf16_pair(0.0, -vmin);
                    sm_row[b] = sm_word;
                    continue;
                }

                let w_mean = (wx_sum / w_sum) as f32;
                let mut best_err = f64::INFINITY;
                let mut best_sm = pack_bf16_pair(full_span / 15.0, -vmin);
                let mut best_q = [0u32; 64];

                for &ratio in &CLIP_RATIOS {
                    let lo = if ratio >= 1.0 {
                        vmin
                    } else {
                        w_mean + ratio * (vmin - w_mean)
                    };
                    let hi = if ratio >= 1.0 {
                        vmax
                    } else {
                        w_mean + ratio * (vmax - w_mean)
                    };
                    let span = (hi - lo).max(1e-12);
                    let init_scale = span / 15.0;
                    let init_inv = 1.0 / init_scale;
                    let init_neg_min = -lo;

                    let mut q1 = 0.0f64;
                    let mut q2 = 0.0f64;
                    let mut qx = 0.0f64;
                    for i in 0..64 {
                        let wi = imp_blk.map_or(1.0f64, |im| im[i] as f64);
                        let qi = ((blk[i] + init_neg_min) * init_inv)
                            .round()
                            .clamp(0.0, 15.0) as f64;
                        q1 += wi * qi;
                        q2 += wi * qi * qi;
                        qx += wi * qi * (blk[i] as f64);
                    }

                    // 2x2 weighted least squares refinement: fit a*q + b ~= x -> scale=a, neg_min=-b.
                    let det = q2 * w_sum - q1 * q1;
                    let (cand_scale, cand_neg_min) = if det > 1e-12 * w_sum * w_sum {
                        let a = (qx * w_sum - q1 * wx_sum) / det;
                        let offset = (q2 * wx_sum - q1 * qx) / det;
                        if a.is_finite() && offset.is_finite() && a > 0.0 {
                            (a as f32, (-offset) as f32)
                        } else {
                            (init_scale, init_neg_min)
                        }
                    } else {
                        (init_scale, init_neg_min)
                    };

                    let sm_word = pack_bf16_pair(cand_scale, cand_neg_min);
                    let scale_eff = bf16_bits_to_f32((sm_word & 0xFFFF) as u16);
                    let neg_min_eff = bf16_bits_to_f32((sm_word >> 16) as u16);
                    let inv_eff = if scale_eff > 0.0 {
                        1.0 / scale_eff
                    } else {
                        0.0
                    };

                    let mut err = 0.0f64;
                    let mut q_curr = [0u32; 64];
                    for i in 0..64 {
                        let wi = imp_blk.map_or(1.0f64, |im| im[i] as f64);
                        let q = ((blk[i] + neg_min_eff) * inv_eff).round().clamp(0.0, 15.0) as u32;
                        q_curr[i] = q;
                        let rec = (scale_eff * (q as f32) - neg_min_eff) as f64;
                        let diff = rec - (blk[i] as f64);
                        err += wi * diff * diff;
                    }

                    if err < best_err {
                        best_err = err;
                        best_sm = sm_word;
                        best_q = q_curr;
                    }
                }

                sm_row[b] = best_sm;
                let q_base = b * 8;
                for w in 0..8 {
                    let mut word = 0u32;
                    for bi in 0..4 {
                        let i0 = w * 4 + bi;
                        let i1 = i0 + 32;
                        let byte = best_q[i0] | (best_q[i1] << 4);
                        word |= byte << (bi * 8);
                    }
                    qs_row[q_base + w] = word;
                }
            }
        });

    Ok(RepackedUQ4Bf {
        rows,
        cols,
        padded_rows,
        qs,
        scales_mins,
    })
}

pub fn dequantize_uq4_bf_row(q: &RepackedUQ4Bf, row: usize, dst: &mut [f32]) -> Result<()> {
    if row >= q.rows || dst.len() != q.cols {
        return Err(CoreError::ShapeMismatch("uq4_bf row/col mismatch".into()));
    }
    let blocks_per_row = q.cols / 64;
    for b in 0..blocks_per_row {
        let sm = q.scales_mins[row * blocks_per_row + b];
        let scale = bf16_bits_to_f32((sm & 0xFFFF) as u16);
        let neg_min = bf16_bits_to_f32((sm >> 16) as u16);
        let q_base = (row * blocks_per_row + b) * 8;
        let out = &mut dst[b * 64..(b + 1) * 64];
        for w in 0..8 {
            let word = q.qs[q_base + w];
            for bi in 0..4 {
                let byte = (word >> (bi * 8)) & 0xFF;
                let idx = w * 4 + bi;
                out[idx] = scale * (byte & 0x0F) as f32 - neg_min;
                out[idx + 32] = scale * (byte >> 4) as f32 - neg_min;
            }
        }
    }
    Ok(())
}

// ============================================================================
// Hack 2: UMx4H (Hadamard-Rotated Microscaled FP4 E2M1 + UE5M3 + 4/6, 4.25 bpw)
// ============================================================================

/// IEEE/OCP FP4 E2M1 codebook (`[0..8]` positive, `[8..16]` negative).
pub const FP4_E2M1_TABLE: [f32; 16] = [
    0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0, -0.0, -0.5, -1.0, -1.5, -2.0, -3.0, -4.0, -6.0,
];

#[inline]
fn quantize_e2m1_nearest(val: f32) -> u8 {
    let sign = if val < 0.0 { 8u8 } else { 0u8 };
    let av = val.abs();
    let code = if av < 0.25 {
        0
    } else if av < 0.75 {
        1
    } else if av < 1.25 {
        2
    } else if av < 1.75 {
        3
    } else if av < 2.5 {
        4
    } else if av < 3.5 {
        5
    } else if av < 5.0 {
        6
    } else {
        7
    };
    sign | code
}

/// Hadamard-rotated Microscaled FP4 (`E2M1` + `UE5M3` + Four-Over-Six adaptive block scaling).
///
/// Storage per 32 weights:
/// - `qs`: 4 `u32` words (16 bytes = exact 128-bit `Vector4<u32>` load!). Rows padded to multiple of 4.
/// - `scales`: Row-Quad packed UE5M3 (`4 rows x 1 byte` in 1 `u32` per block).
///   Total = 17 bytes / 32 weights = **4.25 bpw**.
#[derive(Debug, Clone)]
pub struct RepackedUMx4H {
    pub rows: usize,
    pub cols: usize,
    pub padded_rows: usize,
    pub qs: Vec<u32>,
    pub scales: Vec<u32>,
}

impl RepackedUMx4H {
    pub fn bits_per_weight(&self) -> f64 {
        let bytes = (self.qs.len() + self.scales.len()) * 4;
        (bytes as f64 * 8.0) / (self.rows * self.cols) as f64
    }

    pub fn byte_len(&self) -> usize {
        (self.qs.len() + self.scales.len()) * 4
    }
}

pub fn quantize_umx4_h(weights: &[f32], rows: usize, cols: usize) -> Result<RepackedUMx4H> {
    quantize_umx4_h_with_imatrix(weights, rows, cols, None)
}

/// Quantize into `UMX4_H` (`4.25 bpw`) using expanded Four-Over-Six + FOCUS UE5M3 scale search.
pub fn quantize_umx4_h_with_imatrix(
    weights: &[f32],
    rows: usize,
    cols: usize,
    imp: Option<&[f32]>,
) -> Result<RepackedUMx4H> {
    validate_quant_shape("umx4_h", weights, rows, cols, 32)?;
    validate_imatrix("umx4_h", cols, imp)?;
    let padded_rows = rows.div_ceil(4) * 4;
    let blocks_per_row = cols / 32;
    let mut qs = vec![0u32; padded_rows * blocks_per_row * 4];
    let mut raw_scales = vec![0u8; rows * blocks_per_row];

    const DENOMS: [f32; 6] = [6.0, 5.5, 5.0, 4.5, 4.0, 3.5];

    qs[..rows * blocks_per_row * 4]
        .par_chunks_mut(blocks_per_row * 4)
        .zip(raw_scales.par_chunks_mut(blocks_per_row))
        .enumerate()
        .for_each(|(row, (qs_row, sc_row))| {
            let src_row = &weights[row * cols..(row + 1) * cols];
            let mut rotated = [0.0f32; 32];
            for b in 0..blocks_per_row {
                let orig = &src_row[b * 32..(b + 1) * 32];
                let imp_blk = imp.map(|im| &im[b * 32..(b + 1) * 32]);
                rotated.copy_from_slice(orig);
                fwht_block32_inplace(&mut rotated);

                let amax = rotated.iter().fold(0.0f32, |m, &v| m.max(v.abs()));
                let mut best_scale_byte = 0u8;
                let mut best_codes = [0u8; 32];
                if amax > 0.0 {
                    let mut best_mse = f32::INFINITY;
                    let mut cands = [0u8; 8];
                    let mut n_cands = 0usize;
                    for &denom in &DENOMS {
                        let sb = f32_to_ue5m3(amax / denom);
                        if !cands[..n_cands].contains(&sb) {
                            cands[n_cands] = sb;
                            n_cands += 1;
                        }
                    }

                    let eval_one = |s_byte: u8| -> Option<(f32, [u8; 32])> {
                        let s_eff = ue5m3_to_f32(s_byte);
                        if s_eff <= 0.0 {
                            return None;
                        }
                        let inv_s = 1.0 / s_eff;
                        let mut codes = [0u8; 32];
                        let mse = if let Some(im32) = imp_blk {
                            let mut rec = [0.0f32; 32];
                            for i in 0..32 {
                                let c = quantize_e2m1_nearest(rotated[i] * inv_s);
                                codes[i] = c;
                                rec[i] = FP4_E2M1_TABLE[c as usize] * s_eff;
                            }
                            fwht_block32_inplace(&mut rec);
                            let mut e = 0.0f32;
                            for i in 0..32 {
                                let d = rec[i] - orig[i];
                                e += im32[i] * d * d;
                            }
                            e
                        } else {
                            let mut e = 0.0f32;
                            for i in 0..32 {
                                let c = quantize_e2m1_nearest(rotated[i] * inv_s);
                                codes[i] = c;
                                let rec = FP4_E2M1_TABLE[c as usize] * s_eff;
                                let diff = rotated[i] - rec;
                                e += diff * diff;
                            }
                            e
                        };
                        Some((mse, codes))
                    };

                    for &sb in &cands[..n_cands] {
                        if let Some((mse, codes)) = eval_one(sb)
                            && mse < best_mse
                        {
                            best_mse = mse;
                            best_scale_byte = sb;
                            best_codes = codes;
                        }
                    }
                    let center = best_scale_byte as usize;
                    for nb in [center.saturating_sub(1).max(8), (center + 1).min(255)] {
                        let sb = nb as u8;
                        if !cands[..n_cands].contains(&sb)
                            && let Some((mse, codes)) = eval_one(sb)
                            && mse < best_mse
                        {
                            best_mse = mse;
                            best_scale_byte = sb;
                            best_codes = codes;
                        }
                    }
                }

                sc_row[b] = best_scale_byte;
                let q_base = b * 4;
                for w in 0..4 {
                    let mut word = 0u32;
                    for bi in 0..4 {
                        let i0 = w * 4 + bi;
                        let i1 = i0 + 16;
                        let byte = (best_codes[i0] as u32) | ((best_codes[i1] as u32) << 4);
                        word |= byte << (bi * 8);
                    }
                    qs_row[q_base + w] = word;
                }
            }
        });

    let scales = pack_rowquad_ue5m3_scales(&raw_scales, rows, blocks_per_row);
    Ok(RepackedUMx4H {
        rows,
        cols,
        padded_rows,
        qs,
        scales,
    })
}

/// Dequantize into original (un-rotated) weight domain by applying inverse FWHT per block.
pub fn dequantize_umx4_h_row(q: &RepackedUMx4H, row: usize, dst: &mut [f32]) -> Result<()> {
    if row >= q.rows || dst.len() != q.cols {
        return Err(CoreError::ShapeMismatch("umx4_h row/col mismatch".into()));
    }
    let blocks_per_row = q.cols / 32;
    for b in 0..blocks_per_row {
        let scale = unpack_rowquad_ue5m3(&q.scales, blocks_per_row, row, b);
        let q_base = (row * blocks_per_row + b) * 4;
        let out = &mut dst[b * 32..(b + 1) * 32];
        for w in 0..4 {
            let word = q.qs[q_base + w];
            for bi in 0..4 {
                let byte = (word >> (bi * 8)) & 0xFF;
                let idx = w * 4 + bi;
                out[idx] = scale * FP4_E2M1_TABLE[(byte & 0x0F) as usize];
                out[idx + 16] = scale * FP4_E2M1_TABLE[(byte >> 4) as usize];
            }
        }
        fwht_block32_inplace(out);
    }
    Ok(())
}

// ============================================================================
// Hack 3: U3_BP (Hadamard-Rotated 3-Bit Bit-Plane Gaussian Lloyd-Max, 3.25 bpw)
// ============================================================================

/// Optimal 8-level symmetric Gaussian Lloyd-Max positive magnitudes (unit variance).
pub const GAUSS_3BIT_MAGS: [f32; 4] = [0.2451, 0.7560, 1.3440, 2.1519];
const GAUSS_3BIT_THRESH: [f32; 3] = [
    (0.2451 + 0.7560) * 0.5,
    (0.7560 + 1.3440) * 0.5,
    (1.3440 + 2.1519) * 0.5,
];

/// Hadamard-rotated 3-bit Bit-Plane Gaussian Lloyd-Max format.
///
/// Per 32-weight block:
/// - 3 `u32` bit-planes (`bp_sign`, `bp_lo`, `bp_hi`) = 12 bytes
/// - 1 UE5M3 block RMS scale (Row-Quad packed) = 1 byte
///   Total = 13 bytes / 32 weights = **3.25 bpw**.
#[derive(Debug, Clone)]
pub struct RepackedU3Bp {
    pub rows: usize,
    pub cols: usize,
    pub padded_rows: usize,
    /// Interleaved per block `[bp_sign, bp_lo, bp_hi]` (`3 u32` per 32 weights).
    pub bitplanes: Vec<u32>,
    pub scales: Vec<u32>,
}

impl RepackedU3Bp {
    pub fn bits_per_weight(&self) -> f64 {
        let bytes = (self.bitplanes.len() + self.scales.len()) * 4;
        (bytes as f64 * 8.0) / (self.rows * self.cols) as f64
    }

    pub fn byte_len(&self) -> usize {
        (self.bitplanes.len() + self.scales.len()) * 4
    }
}

#[inline]
fn block32_u3_bp_err(
    orig: &[f32],
    buf: &[f32; 32],
    scale: f32,
    apply_fwht: bool,
    imp: Option<&[f32]>,
) -> f32 {
    let inv_s = if scale > 0.0 { 1.0 / scale } else { 0.0 };
    if apply_fwht && let Some(im32) = imp {
        let mut rec = [0.0f32; 32];
        for i in 0..32 {
            let av = buf[i].abs() * inv_s;
            let mag_idx = if av < GAUSS_3BIT_THRESH[0] {
                0
            } else if av < GAUSS_3BIT_THRESH[1] {
                1
            } else if av < GAUSS_3BIT_THRESH[2] {
                2
            } else {
                3
            };
            let mag = GAUSS_3BIT_MAGS[mag_idx] * scale;
            rec[i] = if buf[i] < 0.0 { -mag } else { mag };
        }
        fwht_block32_inplace(&mut rec);
        let mut err = 0.0f32;
        for i in 0..32 {
            let d = rec[i] - orig[i];
            err += im32[i] * d * d;
        }
        err
    } else {
        let mut err = 0.0f32;
        for i in 0..32 {
            let av = buf[i].abs() * inv_s;
            let mag_idx = if av < GAUSS_3BIT_THRESH[0] {
                0
            } else if av < GAUSS_3BIT_THRESH[1] {
                1
            } else if av < GAUSS_3BIT_THRESH[2] {
                2
            } else {
                3
            };
            let mag = GAUSS_3BIT_MAGS[mag_idx] * scale;
            let qv = if buf[i] < 0.0 { -mag } else { mag };
            let d = qv - buf[i];
            let w = imp.map_or(1.0f32, |im| im[i]);
            err += w * d * d;
        }
        err
    }
}

pub fn quantize_u3_bp_internal(
    weights: &[f32],
    rows: usize,
    cols: usize,
    apply_fwht: bool,
) -> Result<RepackedU3Bp> {
    quantize_u3_bp_with_imatrix(weights, rows, cols, apply_fwht, None)
}

/// Quantize into `U3_BP` (`3.25 bpw`) with UE5M3 scale search and optional imatrix weighting.
pub fn quantize_u3_bp_with_imatrix(
    weights: &[f32],
    rows: usize,
    cols: usize,
    apply_fwht: bool,
    imp: Option<&[f32]>,
) -> Result<RepackedU3Bp> {
    validate_quant_shape("u3_bp", weights, rows, cols, 32)?;
    validate_imatrix("u3_bp", cols, imp)?;
    let padded_rows = rows.div_ceil(4) * 4;
    let blocks_per_row = cols / 32;
    let mut bitplanes = vec![0u32; padded_rows * blocks_per_row * 3];
    let mut raw_scales = vec![0u8; rows * blocks_per_row];

    bitplanes[..rows * blocks_per_row * 3]
        .par_chunks_mut(blocks_per_row * 3)
        .zip(raw_scales.par_chunks_mut(blocks_per_row))
        .enumerate()
        .for_each(|(row, (bp_row, sc_row))| {
            let src_row = &weights[row * cols..(row + 1) * cols];
            let mut buf = [0.0f32; 32];
            for b in 0..blocks_per_row {
                let orig = &src_row[b * 32..(b + 1) * 32];
                buf.copy_from_slice(orig);
                if apply_fwht {
                    fwht_block32_inplace(&mut buf);
                }
                let mut sum_sq = 0.0f32;
                let mut amax = 0.0f32;
                for &v in &buf {
                    sum_sq += v * v;
                    amax = amax.max(v.abs());
                }
                let rms = (sum_sq / 32.0).sqrt();
                let imp_blk = imp.map(|im| &im[b * 32..(b + 1) * 32]);
                let s_byte = search_best_ue5m3_byte(rms, amax / GAUSS_3BIT_MAGS[3], |s| {
                    block32_u3_bp_err(orig, &buf, s, apply_fwht, imp_blk)
                });
                let s_eff = ue5m3_to_f32(s_byte);
                sc_row[b] = s_byte;

                let inv_s = if s_eff > 0.0 { 1.0 / s_eff } else { 0.0 };
                let mut bp_s = 0u32;
                let mut bp_lo = 0u32;
                let mut bp_hi = 0u32;
                for (i, &v) in buf.iter().enumerate() {
                    if v < 0.0 {
                        bp_s |= 1u32 << i;
                    }
                    let av = v.abs() * inv_s;
                    let mag_idx = if av < GAUSS_3BIT_THRESH[0] {
                        0u32
                    } else if av < GAUSS_3BIT_THRESH[1] {
                        1u32
                    } else if av < GAUSS_3BIT_THRESH[2] {
                        2u32
                    } else {
                        3u32
                    };
                    bp_lo |= (mag_idx & 1) << i;
                    bp_hi |= ((mag_idx >> 1) & 1) << i;
                }
                let base = b * 3;
                bp_row[base] = bp_s;
                bp_row[base + 1] = bp_lo;
                bp_row[base + 2] = bp_hi;
            }
        });

    let scales = pack_rowquad_ue5m3_scales(&raw_scales, rows, blocks_per_row);
    Ok(RepackedU3Bp {
        rows,
        cols,
        padded_rows,
        bitplanes,
        scales,
    })
}

pub fn quantize_u3_bp(weights: &[f32], rows: usize, cols: usize) -> Result<RepackedU3Bp> {
    quantize_u3_bp_internal(weights, rows, cols, true)
}

pub fn dequantize_u3_bp_row_internal(
    q: &RepackedU3Bp,
    row: usize,
    dst: &mut [f32],
    apply_inv_fwht: bool,
) -> Result<()> {
    if row >= q.rows || dst.len() != q.cols {
        return Err(CoreError::ShapeMismatch("u3_bp row/col mismatch".into()));
    }
    let blocks_per_row = q.cols / 32;
    for b in 0..blocks_per_row {
        let scale = unpack_rowquad_ue5m3(&q.scales, blocks_per_row, row, b);
        let base = (row * blocks_per_row + b) * 3;
        let bp_s = q.bitplanes[base];
        let bp_lo = q.bitplanes[base + 1];
        let bp_hi = q.bitplanes[base + 2];
        let out = &mut dst[b * 32..(b + 1) * 32];
        for (i, dst_v) in out.iter_mut().enumerate() {
            let mag_idx = (((bp_hi >> i) & 1) << 1) | ((bp_lo >> i) & 1);
            let mag = GAUSS_3BIT_MAGS[mag_idx as usize] * scale;
            *dst_v = if ((bp_s >> i) & 1) != 0 { -mag } else { mag };
        }
        if apply_inv_fwht {
            fwht_block32_inplace(out);
        }
    }
    Ok(())
}

pub fn dequantize_u3_bp_row(q: &RepackedU3Bp, row: usize, dst: &mut [f32]) -> Result<()> {
    dequantize_u3_bp_row_internal(q, row, dst, true)
}

// ============================================================================
// Hack 3B: U3_TMAC (Hadamard-Rotated Linear Signed 3-Bit Bit-Plane for GPU T-MAC, 3.25 bpw)
// ============================================================================

/// Quantize into Hadamard-rotated signed 3-bit bit-planes (`w = scale * (2*s2 + 1*s1 + 0.5*s0)`,
/// `s_k in {-1, +1}`, yielding 8 uniform mid-riser levels `{-3.5, -2.5, -1.5, -0.5, +0.5, +1.5, +2.5, +3.5}`).
/// Uses the exact same `RepackedU3Bp` 3.25 bpw storage (`[bp_s2, bp_s1, bp_s0]` + UE5M3 scale).
pub fn quantize_u3_tmac(weights: &[f32], rows: usize, cols: usize) -> Result<RepackedU3Bp> {
    quantize_u3_tmac_with_imatrix(weights, rows, cols, None)
}

pub fn dequantize_u3_tmac_row(q: &RepackedU3Bp, row: usize, dst: &mut [f32]) -> Result<()> {
    if row >= q.rows || dst.len() != q.cols {
        return Err(CoreError::ShapeMismatch("u3_tmac row/col mismatch".into()));
    }
    let blocks_per_row = q.cols / 32;
    for b in 0..blocks_per_row {
        let scale = unpack_rowquad_ue5m3(&q.scales, blocks_per_row, row, b);
        let base = (row * blocks_per_row + b) * 3;
        let bp2 = q.bitplanes[base];
        let bp1 = q.bitplanes[base + 1];
        let bp0 = q.bitplanes[base + 2];
        let out = &mut dst[b * 32..(b + 1) * 32];
        for (i, dst_v) in out.iter_mut().enumerate() {
            let s2 = if ((bp2 >> i) & 1) != 0 {
                1.0f32
            } else {
                -1.0f32
            };
            let s1 = if ((bp1 >> i) & 1) != 0 {
                1.0f32
            } else {
                -1.0f32
            };
            let s0 = if ((bp0 >> i) & 1) != 0 {
                1.0f32
            } else {
                -1.0f32
            };
            *dst_v = scale * (2.0 * s2 + s1 + 0.5 * s0);
        }
        fwht_block32_inplace(out);
    }
    Ok(())
}

const INV_SQRT32: f32 = 0.176_776_7_f32;
const U3_TMAC_LEVELS: [f32; 8] = [-3.5, -2.5, -1.5, -0.5, 0.5, 1.5, 2.5, 3.5];
const U2_TMAC_LEVELS: [f32; 4] = [
    -GAUSS_2BIT_MAGS[1],
    -GAUSS_2BIT_MAGS[0],
    GAUSS_2BIT_MAGS[0],
    GAUSS_2BIT_MAGS[1],
];
const UPROG24_LEVELS: [f32; 16] = [
    -7.5, -6.5, -5.5, -4.5, -3.5, -2.5, -1.5, -0.5, 0.5, 1.5, 2.5, 3.5, 4.5, 5.5, 6.5, 7.5,
];

#[inline]
fn encode_u3_tmac_from_indices(q_idx: &[u8; 32]) -> (u32, u32, u32) {
    let mut bp2 = 0u32;
    let mut bp1 = 0u32;
    let mut bp0 = 0u32;
    for (i, &q) in q_idx.iter().enumerate() {
        let qu = q as u32;
        bp2 |= ((qu >> 2) & 1) << i;
        bp1 |= ((qu >> 1) & 1) << i;
        bp0 |= (qu & 1) << i;
    }
    (bp2, bp1, bp0)
}

#[inline]
fn init_u3_tmac_indices(buf: &[f32; 32], scale: f32) -> [u8; 32] {
    let inv_s = if scale > 0.0 { 1.0 / scale } else { 0.0 };
    let mut q_idx = [0u8; 32];
    for i in 0..32 {
        q_idx[i] = (buf[i] * inv_s + 3.5).round().clamp(0.0, 7.0) as u8;
    }
    q_idx
}

/// Exact diagonal-Hessian coordinate descent in the FWHT-32 domain.
///
/// Since normalized `H_32` has `H_{jk} = ±1/sqrt(32)` and `H_{jk}^2 = 1/32` identically,
/// shifting rotated coordinate `k` by `delta` changes `sum_j d_j (r_j - w_j)^2` by
/// `2 * delta * (H_32 * (d ⊙ e))[k] + delta^2 * mean(d)`.
pub(crate) fn refine_fwht_block32_with_imatrix(
    orig: &[f32],
    imp32: &[f32],
    scale: f32,
    levels: &[f32],
    q_idx: &mut [u8; 32],
) {
    if scale <= 0.0 || levels.len() < 2 {
        return;
    }
    let mut min_d = f32::INFINITY;
    let mut max_d = 0.0f32;
    let mut d_sum = 0.0f32;
    for &d in &imp32[..32] {
        min_d = min_d.min(d);
        max_d = max_d.max(d);
        d_sum += d;
    }
    if max_d <= min_d * 1.25 || d_sum <= 0.0 {
        return;
    }
    let d_mean = d_sum / 32.0;

    let mut rec = [0.0f32; 32];
    for i in 0..32 {
        rec[i] = levels[q_idx[i] as usize] * scale;
    }
    fwht_block32_inplace(&mut rec);
    let mut err = [0.0f32; 32];
    for i in 0..32 {
        err[i] = rec[i] - orig[i];
    }

    let max_idx = (levels.len() - 1) as u8;
    let stop_thresh = -1e-12 * d_mean * scale * scale;
    for _iter in 0..8 {
        let mut grad = [0.0f32; 32];
        for i in 0..32 {
            grad[i] = imp32[i] * err[i];
        }
        fwht_block32_inplace(&mut grad);

        let mut best_k = 0usize;
        let mut best_q = q_idx[0];
        let mut best_delta = 0.0f32;
        let mut best_de = 0.0f32;

        for (k, &gk) in grad.iter().enumerate() {
            let cur_q = q_idx[k];
            let cur_val = levels[cur_q as usize];

            if cur_q > 0 {
                let nq = cur_q - 1;
                let delta = (levels[nq as usize] - cur_val) * scale;
                let de = 2.0 * delta * gk + delta * delta * d_mean;
                if de < best_de {
                    best_de = de;
                    best_k = k;
                    best_q = nq;
                    best_delta = delta;
                }
            }
            if cur_q < max_idx {
                let nq = cur_q + 1;
                let delta = (levels[nq as usize] - cur_val) * scale;
                let de = 2.0 * delta * gk + delta * delta * d_mean;
                if de < best_de {
                    best_de = de;
                    best_k = k;
                    best_q = nq;
                    best_delta = delta;
                }
            }
        }

        if best_de >= stop_thresh {
            break;
        }
        q_idx[best_k] = best_q;
        let step = best_delta * INV_SQRT32;
        for (j, ej) in err.iter_mut().enumerate() {
            let sgn = if ((j & best_k).count_ones() & 1) == 0 {
                1.0f32
            } else {
                -1.0f32
            };
            *ej += step * sgn;
        }
    }
}

#[inline]
pub(crate) fn block32_symmetric_q_err(
    orig: &[f32],
    fwht_buf: &[f32; 32],
    scale: f32,
    half_offset: f32,
    max_code: f32,
    imp: Option<&[f32]>,
) -> f32 {
    let inv_s = if scale > 0.0 { 1.0 / scale } else { 0.0 };
    if let Some(imp32) = imp {
        let mut rec = [0.0f32; 32];
        for i in 0..32 {
            let q = (fwht_buf[i] * inv_s + half_offset)
                .round()
                .clamp(0.0, max_code)
                - half_offset;
            rec[i] = q * scale;
        }
        fwht_block32_inplace(&mut rec);
        let mut err = 0.0f32;
        for i in 0..32 {
            let d = rec[i] - orig[i];
            err += imp32[i] * d * d;
        }
        err
    } else {
        // Orthogonal FWHT preserves unweighted L2 error exactly without inverse transform.
        let mut err = 0.0f32;
        for &v in fwht_buf.iter() {
            let q = (v * inv_s + half_offset).round().clamp(0.0, max_code) - half_offset;
            let d = q * scale - v;
            err += d * d;
        }
        err
    }
}

fn block32_u3_tmac_err(orig: &[f32], fwht_buf: &[f32; 32], scale: f32, imp: Option<&[f32]>) -> f32 {
    block32_symmetric_q_err(orig, fwht_buf, scale, 3.5, 7.0, imp)
}

#[inline]
pub(crate) fn search_best_ue5m3_byte<F: Fn(f32) -> f32>(
    rms_scale: f32,
    amax_scale: f32,
    eval_err: F,
) -> u8 {
    let center = f32_to_ue5m3(rms_scale);
    let max_b = f32_to_ue5m3(amax_scale);
    if center == 0 && max_b == 0 {
        return 0;
    }
    let lo = center.min(max_b).max(8) as usize;
    let hi = center.max(max_b).max(8) as usize;
    let start = lo.saturating_sub(2).max(8);
    let end = (hi + 2).min(255);

    let mut best_byte = start as u8;
    let mut best_err = f32::INFINITY;

    if end - start <= 20 {
        for cand in start..=end {
            let err = eval_err(ue5m3_to_f32(cand as u8));
            if err < best_err {
                best_err = err;
                best_byte = cand as u8;
            }
        }
    } else {
        let mut last_cand = usize::MAX;
        for i in 0..=16 {
            let cand = start + (end - start) * i / 16;
            if cand == last_cand {
                continue;
            }
            last_cand = cand;
            let err = eval_err(ue5m3_to_f32(cand as u8));
            if err < best_err {
                best_err = err;
                best_byte = cand as u8;
            }
        }
        let p_start = (best_byte as usize).saturating_sub(2).max(8);
        let p_end = (best_byte as usize + 2).min(255);
        for cand in p_start..=p_end {
            if cand == best_byte as usize {
                continue;
            }
            let err = eval_err(ue5m3_to_f32(cand as u8));
            if err < best_err {
                best_err = err;
                best_byte = cand as u8;
            }
        }
    }
    best_byte
}

/// Quantize into `U3_TMAC` (`3.25 bpw`) using dense UE5M3 scale search and optional imatrix coordinate descent.
pub fn quantize_u3_tmac_with_imatrix(
    weights: &[f32],
    rows: usize,
    cols: usize,
    imp: Option<&[f32]>,
) -> Result<RepackedU3Bp> {
    validate_quant_shape("u3_tmac", weights, rows, cols, 32)?;
    if let Some(im) = imp
        && im.len() != cols
    {
        return Err(CoreError::ShapeMismatch(format!(
            "u3_tmac imatrix length {} != cols {cols}",
            im.len()
        )));
    }
    let padded_rows = rows.div_ceil(4) * 4;
    let blocks_per_row = cols / 32;
    let mut bitplanes = vec![0u32; padded_rows * blocks_per_row * 3];
    let mut raw_scales = vec![0u8; rows * blocks_per_row];

    bitplanes[..rows * blocks_per_row * 3]
        .par_chunks_mut(blocks_per_row * 3)
        .zip(raw_scales.par_chunks_mut(blocks_per_row))
        .enumerate()
        .for_each(|(row, (bp_row, sc_row))| {
            let src_row = &weights[row * cols..(row + 1) * cols];
            let mut buf = [0.0f32; 32];
            for b in 0..blocks_per_row {
                let orig = &src_row[b * 32..(b + 1) * 32];
                buf.copy_from_slice(orig);
                fwht_block32_inplace(&mut buf);
                let mut sum_sq = 0.0f32;
                let mut amax = 0.0f32;
                for &v in &buf {
                    sum_sq += v * v;
                    amax = amax.max(v.abs());
                }
                let rms = (sum_sq / 32.0).sqrt();
                let imp_blk = imp.map(|im| &im[b * 32..(b + 1) * 32]);
                let s_byte = search_best_ue5m3_byte(rms * 0.586, amax / 3.5, |s| {
                    block32_u3_tmac_err(orig, &buf, s, imp_blk)
                });
                let s_eff = ue5m3_to_f32(s_byte);
                sc_row[b] = s_byte;
                let mut q_idx = init_u3_tmac_indices(&buf, s_eff);
                if let Some(im32) = imp_blk {
                    refine_fwht_block32_with_imatrix(
                        orig,
                        im32,
                        s_eff,
                        &U3_TMAC_LEVELS,
                        &mut q_idx,
                    );
                }
                let (bp2, bp1, bp0) = encode_u3_tmac_from_indices(&q_idx);
                let base = b * 3;
                bp_row[base] = bp2;
                bp_row[base + 1] = bp1;
                bp_row[base + 2] = bp0;
            }
        });

    let scales = pack_rowquad_ue5m3_scales(&raw_scales, rows, blocks_per_row);
    Ok(RepackedU3Bp {
        rows,
        cols,
        padded_rows,
        bitplanes,
        scales,
    })
}

// ============================================================================
// U3_TMAC_64 (64-weight paired FWHT-32 T-MAC with shared UE5M3 scale, 3.125 bpw)
// ============================================================================

/// Per 64-weight block (2 consecutive 32-weight FWHT blocks sharing one UE5M3 scale):
/// - 6 `u32` bitplanes `[bp2_lo, bp1_lo, bp0_lo, bp2_hi, bp1_hi, bp0_hi]` = 24 bytes
/// - 1 UE5M3 block scale (Row-Quad packed) = 1 byte
///   Total = 25 bytes / 64 weights = **3.125 bpw**.
#[derive(Debug, Clone)]
pub struct RepackedU3Tmac64 {
    pub rows: usize,
    pub cols: usize,
    pub padded_rows: usize,
    pub bitplanes: Vec<u32>,
    pub scales: Vec<u32>,
}

impl RepackedU3Tmac64 {
    pub fn bits_per_weight(&self) -> f64 {
        let bytes = (self.bitplanes.len() + self.scales.len()) * 4;
        (bytes as f64 * 8.0) / (self.rows * self.cols) as f64
    }

    pub fn byte_len(&self) -> usize {
        (self.bitplanes.len() + self.scales.len()) * 4
    }
}

pub fn quantize_u3_tmac_64(weights: &[f32], rows: usize, cols: usize) -> Result<RepackedU3Tmac64> {
    quantize_u3_tmac_64_with_imatrix(weights, rows, cols, None)
}

pub fn quantize_u3_tmac_64_with_imatrix(
    weights: &[f32],
    rows: usize,
    cols: usize,
    imp: Option<&[f32]>,
) -> Result<RepackedU3Tmac64> {
    validate_quant_shape("u3_tmac_64", weights, rows, cols, 64)?;
    if let Some(im) = imp
        && im.len() != cols
    {
        return Err(CoreError::ShapeMismatch(format!(
            "u3_tmac_64 imatrix length {} != cols {cols}",
            im.len()
        )));
    }
    let padded_rows = rows.div_ceil(4) * 4;
    let blocks_per_row = cols / 64;
    let mut bitplanes = vec![0u32; padded_rows * blocks_per_row * 6];
    let mut raw_scales = vec![0u8; rows * blocks_per_row];

    bitplanes[..rows * blocks_per_row * 6]
        .par_chunks_mut(blocks_per_row * 6)
        .zip(raw_scales.par_chunks_mut(blocks_per_row))
        .enumerate()
        .for_each(|(row, (bp_row, sc_row))| {
            let src_row = &weights[row * cols..(row + 1) * cols];
            let mut buf_lo = [0.0f32; 32];
            let mut buf_hi = [0.0f32; 32];
            for b in 0..blocks_per_row {
                let orig_lo = &src_row[b * 64..b * 64 + 32];
                let orig_hi = &src_row[b * 64 + 32..(b + 1) * 64];
                buf_lo.copy_from_slice(orig_lo);
                buf_hi.copy_from_slice(orig_hi);
                fwht_block32_inplace(&mut buf_lo);
                fwht_block32_inplace(&mut buf_hi);

                let mut sum_sq = 0.0f32;
                let mut amax = 0.0f32;
                for &v in buf_lo.iter().chain(buf_hi.iter()) {
                    sum_sq += v * v;
                    amax = amax.max(v.abs());
                }
                let rms = (sum_sq / 64.0).sqrt();
                let imp_lo = imp.map(|im| &im[b * 64..b * 64 + 32]);
                let imp_hi = imp.map(|im| &im[b * 64 + 32..(b + 1) * 64]);
                let s_byte = search_best_ue5m3_byte(rms * 0.586, amax / 3.5, |s| {
                    block32_u3_tmac_err(orig_lo, &buf_lo, s, imp_lo)
                        + block32_u3_tmac_err(orig_hi, &buf_hi, s, imp_hi)
                });
                let s_eff = ue5m3_to_f32(s_byte);
                sc_row[b] = s_byte;

                let mut q_lo = init_u3_tmac_indices(&buf_lo, s_eff);
                let mut q_hi = init_u3_tmac_indices(&buf_hi, s_eff);
                if let Some(im32) = imp_lo {
                    refine_fwht_block32_with_imatrix(
                        orig_lo,
                        im32,
                        s_eff,
                        &U3_TMAC_LEVELS,
                        &mut q_lo,
                    );
                }
                if let Some(im32) = imp_hi {
                    refine_fwht_block32_with_imatrix(
                        orig_hi,
                        im32,
                        s_eff,
                        &U3_TMAC_LEVELS,
                        &mut q_hi,
                    );
                }
                let (bp2_lo, bp1_lo, bp0_lo) = encode_u3_tmac_from_indices(&q_lo);
                let (bp2_hi, bp1_hi, bp0_hi) = encode_u3_tmac_from_indices(&q_hi);
                let base = b * 6;
                bp_row[base] = bp2_lo;
                bp_row[base + 1] = bp1_lo;
                bp_row[base + 2] = bp0_lo;
                bp_row[base + 3] = bp2_hi;
                bp_row[base + 4] = bp1_hi;
                bp_row[base + 5] = bp0_hi;
            }
        });

    let scales = pack_rowquad_ue5m3_scales(&raw_scales, rows, blocks_per_row);
    Ok(RepackedU3Tmac64 {
        rows,
        cols,
        padded_rows,
        bitplanes,
        scales,
    })
}

pub fn dequantize_u3_tmac_64_row(q: &RepackedU3Tmac64, row: usize, dst: &mut [f32]) -> Result<()> {
    if row >= q.rows || dst.len() != q.cols {
        return Err(CoreError::ShapeMismatch(
            "u3_tmac_64 row/col mismatch".into(),
        ));
    }
    let blocks_per_row = q.cols / 64;
    for b in 0..blocks_per_row {
        let scale = unpack_rowquad_ue5m3(&q.scales, blocks_per_row, row, b);
        let base = (row * blocks_per_row + b) * 6;
        for half in 0..2 {
            let bp2 = q.bitplanes[base + half * 3];
            let bp1 = q.bitplanes[base + half * 3 + 1];
            let bp0 = q.bitplanes[base + half * 3 + 2];
            let out = &mut dst[b * 64 + half * 32..b * 64 + (half + 1) * 32];
            for (i, dst_v) in out.iter_mut().enumerate() {
                let s2 = if ((bp2 >> i) & 1) != 0 {
                    1.0f32
                } else {
                    -1.0f32
                };
                let s1 = if ((bp1 >> i) & 1) != 0 {
                    1.0f32
                } else {
                    -1.0f32
                };
                let s0 = if ((bp0 >> i) & 1) != 0 {
                    1.0f32
                } else {
                    -1.0f32
                };
                *dst_v = scale * (2.0 * s2 + s1 + 0.5 * s0);
            }
            fwht_block32_inplace(out);
        }
    }
    Ok(())
}

// ============================================================================
// U2_TMAC (32-weight FWHT Gaussian 2-bit bitplanes + UE5M3 scale, 2.25 bpw)
// ============================================================================

/// Optimal 2-bit symmetric Gaussian Lloyd-Max magnitudes for `N(0, 1)`.
pub const GAUSS_2BIT_MAGS: [f32; 2] = [0.4528, 1.5104];
/// Decision boundary between `GAUSS_2BIT_MAGS[0]` and `GAUSS_2BIT_MAGS[1]`.
pub const GAUSS_2BIT_THRESH: f32 = 0.9816;

/// Per 32-weight block:
/// - 2 `u32` bitplanes `[bp_sign, bp_mag]` = 8 bytes
/// - 1 UE5M3 block scale (Row-Quad packed) = 1 byte
///   Total = 9 bytes / 32 weights = **2.25 bpw**.
#[derive(Debug, Clone)]
pub struct RepackedU2Tmac {
    pub rows: usize,
    pub cols: usize,
    pub padded_rows: usize,
    pub bitplanes: Vec<u32>,
    pub scales: Vec<u32>,
}

impl RepackedU2Tmac {
    pub fn bits_per_weight(&self) -> f64 {
        let bytes = (self.bitplanes.len() + self.scales.len()) * 4;
        (bytes as f64 * 8.0) / (self.rows * self.cols) as f64
    }

    pub fn byte_len(&self) -> usize {
        (self.bitplanes.len() + self.scales.len()) * 4
    }
}

#[inline]
fn block32_u2_tmac_err(orig: &[f32], fwht_buf: &[f32; 32], scale: f32, imp: Option<&[f32]>) -> f32 {
    let inv_s = if scale > 0.0 { 1.0 / scale } else { 0.0 };
    if let Some(imp32) = imp {
        let mut rec = [0.0f32; 32];
        for i in 0..32 {
            let v = fwht_buf[i];
            let m = GAUSS_2BIT_MAGS[usize::from(v.abs() * inv_s >= GAUSS_2BIT_THRESH)] * scale;
            rec[i] = if v < 0.0 { -m } else { m };
        }
        fwht_block32_inplace(&mut rec);
        let mut err = 0.0f32;
        for i in 0..32 {
            let d = rec[i] - orig[i];
            err += imp32[i] * d * d;
        }
        err
    } else {
        let mut err = 0.0f32;
        for &v in fwht_buf.iter() {
            let m = GAUSS_2BIT_MAGS[usize::from(v.abs() * inv_s >= GAUSS_2BIT_THRESH)] * scale;
            let qv = if v < 0.0 { -m } else { m };
            let d = qv - v;
            err += d * d;
        }
        err
    }
}

pub fn quantize_u2_tmac(weights: &[f32], rows: usize, cols: usize) -> Result<RepackedU2Tmac> {
    quantize_u2_tmac_with_imatrix(weights, rows, cols, None)
}

pub fn quantize_u2_tmac_with_imatrix(
    weights: &[f32],
    rows: usize,
    cols: usize,
    imp: Option<&[f32]>,
) -> Result<RepackedU2Tmac> {
    validate_quant_shape("u2_tmac", weights, rows, cols, 32)?;
    if let Some(im) = imp
        && im.len() != cols
    {
        return Err(CoreError::ShapeMismatch(format!(
            "u2_tmac imatrix length {} != cols {cols}",
            im.len()
        )));
    }
    let padded_rows = rows.div_ceil(4) * 4;
    let blocks_per_row = cols / 32;
    let mut bitplanes = vec![0u32; padded_rows * blocks_per_row * 2];
    let mut raw_scales = vec![0u8; rows * blocks_per_row];

    bitplanes[..rows * blocks_per_row * 2]
        .par_chunks_mut(blocks_per_row * 2)
        .zip(raw_scales.par_chunks_mut(blocks_per_row))
        .enumerate()
        .for_each(|(row, (bp_row, sc_row))| {
            let src_row = &weights[row * cols..(row + 1) * cols];
            let mut buf = [0.0f32; 32];
            for b in 0..blocks_per_row {
                let orig = &src_row[b * 32..(b + 1) * 32];
                buf.copy_from_slice(orig);
                fwht_block32_inplace(&mut buf);
                let mut sum_sq = 0.0f32;
                let mut amax = 0.0f32;
                for &v in &buf {
                    sum_sq += v * v;
                    amax = amax.max(v.abs());
                }
                let rms = (sum_sq / 32.0).sqrt();
                let imp_blk = imp.map(|im| &im[b * 32..(b + 1) * 32]);
                let s_byte = search_best_ue5m3_byte(rms, amax / GAUSS_2BIT_MAGS[1], |s| {
                    block32_u2_tmac_err(orig, &buf, s, imp_blk)
                });
                let s_eff = ue5m3_to_f32(s_byte);
                sc_row[b] = s_byte;

                let inv_s = if s_eff > 0.0 { 1.0 / s_eff } else { 0.0 };
                let mut q_idx = [0u8; 32];
                for (i, &v) in buf.iter().enumerate() {
                    let is_pos = v >= 0.0;
                    let is_outer = v.abs() * inv_s >= GAUSS_2BIT_THRESH;
                    q_idx[i] = match (is_pos, is_outer) {
                        (false, true) => 0,
                        (false, false) => 1,
                        (true, false) => 2,
                        (true, true) => 3,
                    };
                }
                if let Some(im32) = imp_blk {
                    refine_fwht_block32_with_imatrix(
                        orig,
                        im32,
                        s_eff,
                        &U2_TMAC_LEVELS,
                        &mut q_idx,
                    );
                }
                let mut bp_sign = 0u32;
                let mut bp_mag = 0u32;
                for (i, &q) in q_idx.iter().enumerate() {
                    if q < 2 {
                        bp_sign |= 1u32 << i;
                    }
                    if q == 0 || q == 3 {
                        bp_mag |= 1u32 << i;
                    }
                }
                let base = b * 2;
                bp_row[base] = bp_sign;
                bp_row[base + 1] = bp_mag;
            }
        });

    let scales = pack_rowquad_ue5m3_scales(&raw_scales, rows, blocks_per_row);
    Ok(RepackedU2Tmac {
        rows,
        cols,
        padded_rows,
        bitplanes,
        scales,
    })
}

pub fn dequantize_u2_tmac_row(q: &RepackedU2Tmac, row: usize, dst: &mut [f32]) -> Result<()> {
    if row >= q.rows || dst.len() != q.cols {
        return Err(CoreError::ShapeMismatch("u2_tmac row/col mismatch".into()));
    }
    let blocks_per_row = q.cols / 32;
    for b in 0..blocks_per_row {
        let scale = unpack_rowquad_ue5m3(&q.scales, blocks_per_row, row, b);
        let base = (row * blocks_per_row + b) * 2;
        let bp_sign = q.bitplanes[base];
        let bp_mag = q.bitplanes[base + 1];
        let out = &mut dst[b * 32..(b + 1) * 32];
        for (i, dst_v) in out.iter_mut().enumerate() {
            let mag = GAUSS_2BIT_MAGS[((bp_mag >> i) & 1) as usize] * scale;
            *dst_v = if ((bp_sign >> i) & 1) != 0 { -mag } else { mag };
        }
        fwht_block32_inplace(out);
    }
    Ok(())
}

// ============================================================================
// Hack 4: U4D_LAT (Sign-Factored 4D Spherical/D4 Vector Quantization, 2.25 bpw)
// ============================================================================

/// Deterministic 16-entry 4D unsigned shape codebook trained once on `|N(0, I_4)|`
/// (256 bytes total — fits in 64 `f32` registers / GPU shared memory).
pub fn codebook_4d() -> &'static [[f32; 4]; 16] {
    static CB: OnceLock<[[f32; 4]; 16]> = OnceLock::new();
    CB.get_or_init(|| {
        // Generate 4096 deterministic 4D |N(0,1)| samples via Box-Muller + SplitMix64.
        let mut state: u64 = 0x9E37_79B9_7F4A_7C15;
        let mut next_u01 = || -> f32 {
            state = state.wrapping_add(0x9E37_79B9_7F4A_7C15);
            let mut z = state;
            z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
            z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
            z ^= z >> 31;
            let u = ((z >> 40) as f32 + 0.5) / 16_777_216.0f32;
            u.clamp(1e-6, 1.0 - 1e-6)
        };
        let mut samples = Vec::with_capacity(4096);
        for _ in 0..4096 {
            let mut v = [0.0f32; 4];
            for pair in 0..2 {
                let u1 = next_u01();
                let u2 = next_u01();
                let r = (-2.0 * u1.ln()).sqrt();
                let theta = std::f32::consts::TAU * u2;
                v[pair * 2] = (r * theta.cos()).abs();
                v[pair * 2 + 1] = (r * theta.sin()).abs();
            }
            samples.push(v);
        }

        // Structured spherical + D4-inspired initialization covering axes, pairs, triples, diagonals.
        let mut centroids: [[f32; 4]; 16] = [
            [0.35, 0.35, 0.35, 0.35],
            [0.85, 0.85, 0.85, 0.85],
            [1.45, 1.45, 1.45, 1.45],
            [1.60, 0.25, 0.25, 0.25],
            [0.25, 1.60, 0.25, 0.25],
            [0.25, 0.25, 1.60, 0.25],
            [0.25, 0.25, 0.25, 1.60],
            [1.25, 1.25, 0.25, 0.25],
            [1.25, 0.25, 1.25, 0.25],
            [1.25, 0.25, 0.25, 1.25],
            [0.25, 1.25, 1.25, 0.25],
            [0.25, 1.25, 0.25, 1.25],
            [0.25, 0.25, 1.25, 1.25],
            [1.15, 1.15, 1.15, 0.25],
            [1.15, 1.15, 0.25, 1.15],
            [0.25, 1.15, 1.15, 1.15],
        ];

        for _iter in 0..25 {
            let mut sums = [[0.0f32; 4]; 16];
            let mut counts = [0u32; 16];
            for s in &samples {
                let mut best_c = 0usize;
                let mut best_d = f32::INFINITY;
                for (ci, c) in centroids.iter().enumerate() {
                    let d = (s[0] - c[0]).powi(2)
                        + (s[1] - c[1]).powi(2)
                        + (s[2] - c[2]).powi(2)
                        + (s[3] - c[3]).powi(2);
                    if d < best_d {
                        best_d = d;
                        best_c = ci;
                    }
                }
                for k in 0..4 {
                    sums[best_c][k] += s[k];
                }
                counts[best_c] += 1;
            }
            for ci in 0..16 {
                if counts[ci] > 0 {
                    let inv = 1.0 / counts[ci] as f32;
                    for k in 0..4 {
                        centroids[ci][k] = sums[ci][k] * inv;
                    }
                }
            }
        }
        centroids
    })
}

/// Flattened 64-float codebook `[16][4]` ready to upload to GPU once.
pub fn codebook_4d_flat() -> [f32; 64] {
    let cb = codebook_4d();
    let mut flat = [0.0f32; 64];
    for i in 0..16 {
        flat[i * 4..i * 4 + 4].copy_from_slice(&cb[i]);
    }
    flat
}

/// Sign-factored 4D Spherical/D4 Vector Quantization (`U4D_LAT`).
///
/// Per 32 weights (= 8 x 4D vectors):
/// - `codes`: 2 `u32` words (8 bytes, 1 byte per 4D vector: low nibble = shape `0..16`, high nibble = 4 sign bits)
/// - `scales`: Row-Quad packed UE5M3 block RMS scale (1 byte/block)
///   Total = 9 bytes / 32 weights = **2.25 bpw** (2.22x smaller than `Q4_K SoA`!).
#[derive(Debug, Clone)]
pub struct RepackedU4dLat {
    pub rows: usize,
    pub cols: usize,
    pub padded_rows: usize,
    pub codes: Vec<u32>,
    pub scales: Vec<u32>,
}

impl RepackedU4dLat {
    pub fn bits_per_weight(&self) -> f64 {
        let bytes = (self.codes.len() + self.scales.len()) * 4;
        (bytes as f64 * 8.0) / (self.rows * self.cols) as f64
    }

    pub fn byte_len(&self) -> usize {
        (self.codes.len() + self.scales.len()) * 4
    }
}

pub fn quantize_u4d_lat(weights: &[f32], rows: usize, cols: usize) -> Result<RepackedU4dLat> {
    validate_quant_shape("u4d_lat", weights, rows, cols, 32)?;
    let cb = codebook_4d();
    let padded_rows = rows.div_ceil(4) * 4;
    let blocks_per_row = cols / 32;
    let mut codes = vec![0u32; padded_rows * blocks_per_row * 2];
    let mut raw_scales = vec![0u8; rows * blocks_per_row];
    let mut buf = [0.0f32; 32];

    for row in 0..rows {
        let src_row = &weights[row * cols..(row + 1) * cols];
        for b in 0..blocks_per_row {
            buf.copy_from_slice(&src_row[b * 32..(b + 1) * 32]);
            fwht_block32_inplace(&mut buf);

            let rms = (buf.iter().map(|&v| v * v).sum::<f32>() / 32.0).sqrt();
            let s_byte = f32_to_ue5m3(rms);
            let s_eff = ue5m3_to_f32(s_byte);
            raw_scales[row * blocks_per_row + b] = s_byte;
            let inv_s = if s_eff > 0.0 { 1.0 / s_eff } else { 0.0 };

            let base = (row * blocks_per_row + b) * 2;
            for w in 0..2 {
                let mut word = 0u32;
                for g in 0..4 {
                    let idx0 = (w * 4 + g) * 4;
                    let mut signs = 0u32;
                    let mut av = [0.0f32; 4];
                    for k in 0..4 {
                        let v = buf[idx0 + k] * inv_s;
                        if v < 0.0 {
                            signs |= 1u32 << k;
                        }
                        av[k] = v.abs();
                    }
                    let mut best_c = 0u32;
                    let mut best_d = f32::INFINITY;
                    for (ci, c) in cb.iter().enumerate() {
                        let d = (av[0] - c[0]).powi(2)
                            + (av[1] - c[1]).powi(2)
                            + (av[2] - c[2]).powi(2)
                            + (av[3] - c[3]).powi(2);
                        if d < best_d {
                            best_d = d;
                            best_c = ci as u32;
                        }
                    }
                    let byte = best_c | (signs << 4);
                    word |= byte << (g * 8);
                }
                codes[base + w] = word;
            }
        }
    }

    let scales = pack_rowquad_ue5m3_scales(&raw_scales, rows, blocks_per_row);
    Ok(RepackedU4dLat {
        rows,
        cols,
        padded_rows,
        codes,
        scales,
    })
}

pub fn dequantize_u4d_lat_row(q: &RepackedU4dLat, row: usize, dst: &mut [f32]) -> Result<()> {
    if row >= q.rows || dst.len() != q.cols {
        return Err(CoreError::ShapeMismatch("u4d_lat row/col mismatch".into()));
    }
    let cb = codebook_4d();
    let blocks_per_row = q.cols / 32;
    for b in 0..blocks_per_row {
        let scale = unpack_rowquad_ue5m3(&q.scales, blocks_per_row, row, b);
        let base = (row * blocks_per_row + b) * 2;
        let out = &mut dst[b * 32..(b + 1) * 32];
        for w in 0..2 {
            let word = q.codes[base + w];
            for g in 0..4 {
                let byte = (word >> (g * 8)) & 0xFF;
                let c_idx = (byte & 0x0F) as usize;
                let signs = byte >> 4;
                let c = &cb[c_idx];
                let idx0 = (w * 4 + g) * 4;
                for k in 0..4 {
                    let v = c[k] * scale;
                    out[idx0 + k] = if ((signs >> k) & 1) != 0 { -v } else { v };
                }
            }
        }
        fwht_block32_inplace(out);
    }
    Ok(())
}

// ============================================================================
// Hack 5: U_PROG24 (Self-Speculative Progressive 2+2-Bit Quantization)
// ============================================================================

/// Progressive 2+2-bit Hadamard quantization (`U_PROG24`).
///
/// - **Plane A (`plane_hi` + `scales`)**: 2-bit MSBs + UE5M3 scale = **2.25 bpw** (fast draft path!).
/// - **Plane B (`plane_lo`)**: 2-bit LSBs = **2.00 bpw** (refinement path!).
/// - **Combined**: Exact 4-bit mid-riser symmetric quantization `(q - 7.5) * scale` = **4.25 bpw**!
#[derive(Debug, Clone)]
pub struct RepackedUProg24 {
    pub rows: usize,
    pub cols: usize,
    pub padded_rows: usize,
    /// `2 u32` words per 32-weight block holding 2-bit MSBs (`q_hi in 0..4`).
    pub plane_hi: Vec<u32>,
    /// `2 u32` words per 32-weight block holding 2-bit LSBs (`q_lo in 0..4`).
    pub plane_lo: Vec<u32>,
    pub scales: Vec<u32>,
}

impl RepackedUProg24 {
    pub fn draft_bits_per_weight(&self) -> f64 {
        let bytes = (self.plane_hi.len() + self.scales.len()) * 4;
        (bytes as f64 * 8.0) / (self.rows * self.cols) as f64
    }

    pub fn full_bits_per_weight(&self) -> f64 {
        let bytes = (self.plane_hi.len() + self.plane_lo.len() + self.scales.len()) * 4;
        (bytes as f64 * 8.0) / (self.rows * self.cols) as f64
    }

    pub fn draft_byte_len(&self) -> usize {
        (self.plane_hi.len() + self.scales.len()) * 4
    }

    pub fn full_byte_len(&self) -> usize {
        (self.plane_hi.len() + self.plane_lo.len() + self.scales.len()) * 4
    }
}

pub fn quantize_uprog24(weights: &[f32], rows: usize, cols: usize) -> Result<RepackedUProg24> {
    quantize_uprog24_with_imatrix(weights, rows, cols, None)
}

/// Quantize weights into progressive 4-bit FWHT planes (`plane_hi` + `plane_lo`),
/// optionally weighting block-scale selection by column importance `imp`.
pub fn quantize_uprog24_with_imatrix(
    weights: &[f32],
    rows: usize,
    cols: usize,
    imp: Option<&[f32]>,
) -> Result<RepackedUProg24> {
    validate_quant_shape("uprog24", weights, rows, cols, 32)?;
    if let Some(im) = imp
        && im.len() != cols
    {
        return Err(CoreError::ShapeMismatch(format!(
            "uprog24 imatrix length {} != cols {cols}",
            im.len()
        )));
    }
    let padded_rows = rows.div_ceil(4) * 4;
    let blocks_per_row = cols / 32;
    let mut plane_hi = vec![0u32; padded_rows * blocks_per_row * 2];
    let mut plane_lo = vec![0u32; padded_rows * blocks_per_row * 2];
    let mut raw_scales = vec![0u8; rows * blocks_per_row];

    plane_hi[..rows * blocks_per_row * 2]
        .par_chunks_mut(blocks_per_row * 2)
        .zip(plane_lo[..rows * blocks_per_row * 2].par_chunks_mut(blocks_per_row * 2))
        .zip(raw_scales.par_chunks_mut(blocks_per_row))
        .enumerate()
        .for_each(|(row, ((hi_row, lo_row), sc_row))| {
            let src_row = &weights[row * cols..(row + 1) * cols];
            let mut buf = [0.0f32; 32];
            for b in 0..blocks_per_row {
                let orig = &src_row[b * 32..(b + 1) * 32];
                buf.copy_from_slice(orig);
                fwht_block32_inplace(&mut buf);

                let mut sum_sq = 0.0f32;
                let mut amax = 0.0f32;
                for &v in &buf {
                    sum_sq += v * v;
                    amax = amax.max(v.abs());
                }
                let rms = (sum_sq / 32.0).sqrt();
                let imp_blk = imp.map(|im| &im[b * 32..(b + 1) * 32]);
                let best_s = search_best_ue5m3_byte(rms * 0.29, amax / 7.5, |s| {
                    block32_symmetric_q_err(orig, &buf, s, 7.5, 15.0, imp_blk)
                });
                let s_eff = ue5m3_to_f32(best_s);
                sc_row[b] = best_s;
                let inv = if s_eff > 0.0 { 1.0 / s_eff } else { 0.0 };

                let mut q_idx = [0u8; 32];
                for i in 0..32 {
                    q_idx[i] = (buf[i] * inv + 7.5).round().clamp(0.0, 15.0) as u8;
                }
                if let Some(im32) = imp_blk {
                    refine_fwht_block32_with_imatrix(
                        orig,
                        im32,
                        s_eff,
                        &UPROG24_LEVELS,
                        &mut q_idx,
                    );
                }

                let mut w_hi0 = 0u32;
                let mut w_hi1 = 0u32;
                let mut w_lo0 = 0u32;
                let mut w_lo1 = 0u32;
                for i in 0..16 {
                    let q0 = q_idx[i] as u32;
                    let q1 = q_idx[i + 16] as u32;
                    w_hi0 |= (q0 >> 2) << (i * 2);
                    w_hi1 |= (q1 >> 2) << (i * 2);
                    w_lo0 |= (q0 & 3) << (i * 2);
                    w_lo1 |= (q1 & 3) << (i * 2);
                }
                hi_row[b * 2] = w_hi0;
                hi_row[b * 2 + 1] = w_hi1;
                lo_row[b * 2] = w_lo0;
                lo_row[b * 2 + 1] = w_lo1;
            }
        });

    let scales = pack_rowquad_ue5m3_scales(&raw_scales, rows, blocks_per_row);
    Ok(RepackedUProg24 {
        rows,
        cols,
        padded_rows,
        plane_hi,
        plane_lo,
        scales,
    })
}

pub fn dequantize_uprog24_row(
    q: &RepackedUProg24,
    row: usize,
    dst: &mut [f32],
    draft_only: bool,
) -> Result<()> {
    if row >= q.rows || dst.len() != q.cols {
        return Err(CoreError::ShapeMismatch("uprog24 row/col mismatch".into()));
    }
    let blocks_per_row = q.cols / 32;
    for b in 0..blocks_per_row {
        let scale = unpack_rowquad_ue5m3(&q.scales, blocks_per_row, row, b);
        let base = (row * blocks_per_row + b) * 2;
        let hi0 = q.plane_hi[base];
        let hi1 = q.plane_hi[base + 1];
        let lo0 = q.plane_lo[base];
        let lo1 = q.plane_lo[base + 1];
        let out = &mut dst[b * 32..(b + 1) * 32];
        for i in 0..16 {
            let h0 = (hi0 >> (i * 2)) & 3;
            let h1 = (hi1 >> (i * 2)) & 3;
            if draft_only {
                // Conditional expectation of the 4 sub-levels inside each 2-bit bin: (4*h + 1.5) - 7.5 = 4*h - 6.0
                out[i] = ((h0 as f32) * 4.0 - 6.0) * scale;
                out[i + 16] = ((h1 as f32) * 4.0 - 6.0) * scale;
            } else {
                let q0 = (h0 << 2) | ((lo0 >> (i * 2)) & 3);
                let q1 = (h1 << 2) | ((lo1 >> (i * 2)) & 3);
                out[i] = (q0 as f32 - 7.5) * scale;
                out[i + 16] = (q1 as f32 - 7.5) * scale;
            }
        }
        fwht_block32_inplace(out);
    }
    Ok(())
}

// ============================================================================
// Hack 6: U_TQ16 (5-Trits/Byte Base-3 Ternary, 1.80 bpw) &
//         U_DTQ34 (Dual-Scale Residual Additive Ternary, 3.60 bpw)
// ============================================================================

/// Precomputed 256-entry LUT unpacking 1 base-3 byte (`0..242`) into 5 x 2-bit trit codes:
/// `code = 0 -> -1, 1 -> 0, 2 -> +1`, packed at bits `[2*k .. 2*k+2]`.
pub fn ternary_lut_256() -> [u32; 256] {
    let mut lut = [0u32; 256];
    for (byte, slot) in lut.iter_mut().enumerate() {
        let mut v = if byte < 243 { byte } else { 121 }; // 121 = all zeros
        let mut packed = 0u32;
        for k in 0..5 {
            let t = (v % 3) as u32;
            v /= 3;
            packed |= t << (k * 2);
        }
        *slot = packed;
    }
    lut
}

/// Encode 5 ternary values `{0->-1, 1->0, 2->+1}` into 1 base-3 byte (`0..242`).
#[inline]
fn encode_5trits(t: [u8; 5]) -> u8 {
    t[0] + t[1] * 3 + t[2] * 9 + t[3] * 27 + t[4] * 81
}

/// Quantize a 40-element slice to optimal symmetric ternary `alpha * {-1, 0, +1}` using 2 iterations of optimal threshold.
fn fit_ternary_40(slice: &[f32]) -> (u8, [u8; 40]) {
    let mut alpha = slice.iter().map(|v| v.abs()).sum::<f32>() / slice.len() as f32;
    let mut codes = [1u8; 40]; // 1 -> 0
    if alpha <= 0.0 {
        return (0, codes);
    }
    for _ in 0..2 {
        let thresh = 0.5 * alpha;
        let mut sum_abs = 0.0f32;
        let mut count = 0usize;
        for (i, &v) in slice.iter().enumerate() {
            if v > thresh {
                codes[i] = 2;
                sum_abs += v;
                count += 1;
            } else if v < -thresh {
                codes[i] = 0;
                sum_abs += -v;
                count += 1;
            } else {
                codes[i] = 1;
            }
        }
        if count > 0 {
            alpha = sum_abs / count as f32;
        }
    }
    let s_byte = f32_to_ue5m3(alpha);
    let s_eff = ue5m3_to_f32(s_byte);
    let thresh = 0.5 * s_eff;
    for (i, &v) in slice.iter().enumerate() {
        codes[i] = if s_eff > 0.0 && v > thresh {
            2
        } else if s_eff > 0.0 && v < -thresh {
            0
        } else {
            1
        };
    }
    (s_byte, codes)
}

/// Pack 40 ternary codes (`0/1/2`) into 2 `u32` words (8 bytes, 5 trits/byte).
fn pack_40trits_to_2u32(codes: &[u8; 40]) -> [u32; 2] {
    let mut words = [0u32; 2];
    for (w, slot) in words.iter_mut().enumerate() {
        let mut word = 0u32;
        for bi in 0..4 {
            let base = (w * 4 + bi) * 5;
            let byte = encode_5trits([
                codes[base],
                codes[base + 1],
                codes[base + 2],
                codes[base + 3],
                codes[base + 4],
            ]) as u32;
            word |= byte << (bi * 8);
        }
        *slot = word;
    }
    words
}

/// 5-Trits/Byte Base-3 Ternary (`U_TQ16`).
///
/// Each block of 40 weights stores `2 u32` (8 bytes = 40 trits at 1.60 bpw) + 1 UE5M3 scale
/// (Row-Quad packed = 0.20 bpw) -> **1.80 bpw** (requires `cols` padded up to multiple of 40 on row boundary).
#[derive(Debug, Clone)]
pub struct RepackedUTq16 {
    pub rows: usize,
    pub cols: usize,
    pub padded_rows: usize,
    pub blocks_per_row: usize,
    pub trits: Vec<u32>,
    pub scales: Vec<u32>,
}

impl RepackedUTq16 {
    pub fn bits_per_weight(&self) -> f64 {
        let bytes = (self.trits.len() + self.scales.len()) * 4;
        (bytes as f64 * 8.0) / (self.rows * self.cols) as f64
    }

    pub fn byte_len(&self) -> usize {
        (self.trits.len() + self.scales.len()) * 4
    }
}

pub fn quantize_utq16(weights: &[f32], rows: usize, cols: usize) -> Result<RepackedUTq16> {
    validate_quant_shape("utq16", weights, rows, cols, 1)?;
    let padded_rows = rows.div_ceil(4) * 4;
    let blocks_per_row = cols.div_ceil(40);
    let mut trits = vec![0u32; padded_rows * blocks_per_row * 2];
    let mut raw_scales = vec![0u8; rows * blocks_per_row];
    let mut chunk = [0.0f32; 40];

    for row in 0..rows {
        let src_row = &weights[row * cols..(row + 1) * cols];
        for b in 0..blocks_per_row {
            chunk.fill(0.0);
            let start = b * 40;
            let len = (cols - start).min(40);
            chunk[..len].copy_from_slice(&src_row[start..start + len]);
            let (s_byte, codes) = fit_ternary_40(&chunk);
            raw_scales[row * blocks_per_row + b] = s_byte;
            let words = pack_40trits_to_2u32(&codes);
            let base = (row * blocks_per_row + b) * 2;
            trits[base] = words[0];
            trits[base + 1] = words[1];
        }
    }

    let scales = pack_rowquad_ue5m3_scales(&raw_scales, rows, blocks_per_row);
    Ok(RepackedUTq16 {
        rows,
        cols,
        padded_rows,
        blocks_per_row,
        trits,
        scales,
    })
}

pub fn dequantize_utq16_row(q: &RepackedUTq16, row: usize, dst: &mut [f32]) -> Result<()> {
    if row >= q.rows || dst.len() != q.cols {
        return Err(CoreError::ShapeMismatch("utq16 row/col mismatch".into()));
    }
    let lut = ternary_lut_256();
    for b in 0..q.blocks_per_row {
        let scale = unpack_rowquad_ue5m3(&q.scales, q.blocks_per_row, row, b);
        let base = (row * q.blocks_per_row + b) * 2;
        for w in 0..2 {
            let word = q.trits[base + w];
            for bi in 0..4 {
                let byte = ((word >> (bi * 8)) & 0xFF) as usize;
                let packed = lut[byte];
                let col_base = b * 40 + (w * 4 + bi) * 5;
                for k in 0..5 {
                    let c = col_base + k;
                    if c < q.cols {
                        let t = ((packed >> (k * 2)) & 3) as i32 - 1;
                        dst[c] = (t as f32) * scale;
                    }
                }
            }
        }
    }
    Ok(())
}

/// Dual-Scale Residual Additive Ternary (`U_DTQ34`): `w ≈ α * t1 + β * t2`.
///
/// Gives **9 symmetric non-uniform levels** `{±(α+β), ±α, ±(α-β), ±β, 0}` at **3.60 bpw**
/// (`4 u32` trit words + 2 UE5M3 scales per 40 weights).
#[derive(Debug, Clone)]
pub struct RepackedUDtq34 {
    pub rows: usize,
    pub cols: usize,
    pub padded_rows: usize,
    pub blocks_per_row: usize,
    /// Plane 1 (`t1`): `2 u32` per 40 weights.
    pub trits1: Vec<u32>,
    /// Plane 2 (`t2`): `2 u32` per 40 weights.
    pub trits2: Vec<u32>,
    /// Row-Quad packed UE5M3 `alpha` scales.
    pub scales1: Vec<u32>,
    /// Row-Quad packed UE5M3 `beta` scales.
    pub scales2: Vec<u32>,
}

impl RepackedUDtq34 {
    pub fn bits_per_weight(&self) -> f64 {
        let bytes =
            (self.trits1.len() + self.trits2.len() + self.scales1.len() + self.scales2.len()) * 4;
        (bytes as f64 * 8.0) / (self.rows * self.cols) as f64
    }

    pub fn byte_len(&self) -> usize {
        (self.trits1.len() + self.trits2.len() + self.scales1.len() + self.scales2.len()) * 4
    }
}

pub fn quantize_udtq34(weights: &[f32], rows: usize, cols: usize) -> Result<RepackedUDtq34> {
    validate_quant_shape("udtq34", weights, rows, cols, 1)?;
    let padded_rows = rows.div_ceil(4) * 4;
    let blocks_per_row = cols.div_ceil(40);
    let mut trits1 = vec![0u32; padded_rows * blocks_per_row * 2];
    let mut trits2 = vec![0u32; padded_rows * blocks_per_row * 2];
    let mut raw_s1 = vec![0u8; rows * blocks_per_row];
    let mut raw_s2 = vec![0u8; rows * blocks_per_row];
    let mut chunk = [0.0f32; 40];
    let mut residual = [0.0f32; 40];

    for row in 0..rows {
        let src_row = &weights[row * cols..(row + 1) * cols];
        for b in 0..blocks_per_row {
            chunk.fill(0.0);
            let start = b * 40;
            let len = (cols - start).min(40);
            chunk[..len].copy_from_slice(&src_row[start..start + len]);

            let (s1_byte, c1) = fit_ternary_40(&chunk);
            let s1_eff = ue5m3_to_f32(s1_byte);
            for i in 0..40 {
                let t1 = (c1[i] as i32 - 1) as f32;
                residual[i] = chunk[i] - s1_eff * t1;
            }
            let (s2_byte, c2) = fit_ternary_40(&residual);

            raw_s1[row * blocks_per_row + b] = s1_byte;
            raw_s2[row * blocks_per_row + b] = s2_byte;
            let w1 = pack_40trits_to_2u32(&c1);
            let w2 = pack_40trits_to_2u32(&c2);
            let base = (row * blocks_per_row + b) * 2;
            trits1[base] = w1[0];
            trits1[base + 1] = w1[1];
            trits2[base] = w2[0];
            trits2[base + 1] = w2[1];
        }
    }

    let scales1 = pack_rowquad_ue5m3_scales(&raw_s1, rows, blocks_per_row);
    let scales2 = pack_rowquad_ue5m3_scales(&raw_s2, rows, blocks_per_row);
    Ok(RepackedUDtq34 {
        rows,
        cols,
        padded_rows,
        blocks_per_row,
        trits1,
        trits2,
        scales1,
        scales2,
    })
}

pub fn dequantize_udtq34_row(q: &RepackedUDtq34, row: usize, dst: &mut [f32]) -> Result<()> {
    if row >= q.rows || dst.len() != q.cols {
        return Err(CoreError::ShapeMismatch("udtq34 row/col mismatch".into()));
    }
    let lut = ternary_lut_256();
    for b in 0..q.blocks_per_row {
        let s1 = unpack_rowquad_ue5m3(&q.scales1, q.blocks_per_row, row, b);
        let s2 = unpack_rowquad_ue5m3(&q.scales2, q.blocks_per_row, row, b);
        let base = (row * q.blocks_per_row + b) * 2;
        for w in 0..2 {
            let word1 = q.trits1[base + w];
            let word2 = q.trits2[base + w];
            for bi in 0..4 {
                let p1 = lut[((word1 >> (bi * 8)) & 0xFF) as usize];
                let p2 = lut[((word2 >> (bi * 8)) & 0xFF) as usize];
                let col_base = b * 40 + (w * 4 + bi) * 5;
                for k in 0..5 {
                    let c = col_base + k;
                    if c < q.cols {
                        let t1 = ((p1 >> (k * 2)) & 3) as i32 - 1;
                        let t2 = ((p2 >> (k * 2)) & 3) as i32 - 1;
                        dst[c] = (t1 as f32) * s1 + (t2 as f32) * s2;
                    }
                }
            }
        }
    }
    Ok(())
}

// ============================================================================
// Hack 7: U_SPQ3 (Dense 3-Bit Bit-Plane + Zero-Divergence 64-Outlier BF16 Rescue)
// ============================================================================

/// Fixed 64 outliers per row (= 1 outlier per subgroup lane -> ZERO loops & ZERO divergence!).
pub const SPQ3_OUTLIERS_PER_ROW: usize = 64;

/// Dense 3-bit bit-plane (NO Hadamard transform) + 64 exact BF16 residual outliers per row.
///
/// Each outlier `u32` packs `(col_idx: u16) | ((bf16_delta: u16) << 16)`.
/// At `cols = 4096`: `3.25 + (64 * 32) / 4096 = 3.75 bpw`.
/// At `cols = 6144`: `3.25 + (64 * 32) / 6144 = 3.58 bpw`.
#[derive(Debug, Clone)]
pub struct RepackedUSpq3 {
    pub dense: RepackedU3Bp,
    /// `padded_rows * 64` `u32` words: `(col_idx as u32) | ((bf16_delta as u32) << 16)`.
    pub outliers: Vec<u32>,
}

impl RepackedUSpq3 {
    pub fn bits_per_weight(&self) -> f64 {
        let bytes =
            (self.dense.bitplanes.len() + self.dense.scales.len() + self.outliers.len()) * 4;
        (bytes as f64 * 8.0) / (self.dense.rows * self.dense.cols) as f64
    }

    pub fn byte_len(&self) -> usize {
        (self.dense.bitplanes.len() + self.dense.scales.len() + self.outliers.len()) * 4
    }
}

pub fn quantize_uspq3(weights: &[f32], rows: usize, cols: usize) -> Result<RepackedUSpq3> {
    quantize_uspq3_with_imatrix(weights, rows, cols, None)
}

/// Quantize into `U_SPQ3` (`3.58–3.75 bpw`), ranking outlier slots by `imp[c] * w^2` when `imp` is present.
pub fn quantize_uspq3_with_imatrix(
    weights: &[f32],
    rows: usize,
    cols: usize,
    imp: Option<&[f32]>,
) -> Result<RepackedUSpq3> {
    if cols > 65535 {
        return Err(CoreError::ShapeMismatch(format!(
            "uspq3 cols {cols} must be <= 65535"
        )));
    }
    validate_quant_shape("uspq3", weights, rows, cols, 32)?;
    validate_imatrix("uspq3", cols, imp)?;

    let mut scrubbed = weights.to_vec();
    let padded_rows = rows.div_ceil(4) * 4;
    let mut outlier_cols = vec![0usize; rows * SPQ3_OUTLIERS_PER_ROW];
    let k_keep = SPQ3_OUTLIERS_PER_ROW.min(cols);

    // 1. Identify top `k_keep` importance-weighted outliers per row and scrub them before dense quantization
    //    so outliers don't inflate the dense block RMS scales.
    scrubbed
        .par_chunks_mut(cols)
        .zip(outlier_cols.par_chunks_mut(SPQ3_OUTLIERS_PER_ROW))
        .for_each(|(r_slice, out_cols)| {
            let mut top_idx: Vec<usize> = (0..cols).collect();
            top_idx.select_nth_unstable_by(k_keep - 1, |&a, &b| {
                let wa = imp.map_or(1.0f32, |im| im[a]) * r_slice[a] * r_slice[a];
                let wb = imp.map_or(1.0f32, |im| im[b]) * r_slice[b] * r_slice[b];
                wb.total_cmp(&wa)
            });
            for (slot, &c) in top_idx[..k_keep].iter().enumerate() {
                out_cols[slot] = c;
                r_slice[c] = 0.0;
            }
        });

    // 2. Quantize scrubbed matrix with un-rotated 3-bit bit-planes.
    let dense = quantize_u3_bp_with_imatrix(&scrubbed, rows, cols, false, imp)?;

    // 3. Dequantize dense row and encode exact BF16 residuals `(w_orig - w_dense)` for `0..k_keep`.
    let mut outliers = vec![0u32; padded_rows * SPQ3_OUTLIERS_PER_ROW];
    outliers[..rows * SPQ3_OUTLIERS_PER_ROW]
        .par_chunks_mut(SPQ3_OUTLIERS_PER_ROW)
        .enumerate()
        .for_each(|(row, out_row)| {
            let mut dense_row = vec![0.0f32; cols];
            let _ = dequantize_u3_bp_row_internal(&dense, row, &mut dense_row, false);
            let orig_row = &weights[row * cols..(row + 1) * cols];
            let row_cols =
                &outlier_cols[row * SPQ3_OUTLIERS_PER_ROW..(row + 1) * SPQ3_OUTLIERS_PER_ROW];
            for slot in 0..k_keep {
                let c = row_cols[slot];
                let delta = orig_row[c] - dense_row[c];
                let bf_bits = f32_to_bf16_bits(delta) as u32;
                out_row[slot] = (c as u32) | (bf_bits << 16);
            }
        });

    Ok(RepackedUSpq3 { dense, outliers })
}

pub fn dequantize_uspq3_row(q: &RepackedUSpq3, row: usize, dst: &mut [f32]) -> Result<()> {
    dequantize_u3_bp_row_internal(&q.dense, row, dst, false)?;
    let out_base = row * SPQ3_OUTLIERS_PER_ROW;
    for slot in 0..SPQ3_OUTLIERS_PER_ROW {
        let entry = q.outliers[out_base + slot];
        let col = (entry & 0xFFFF) as usize;
        let delta = bf16_bits_to_f32((entry >> 16) as u16);
        if col < dst.len() {
            dst[col] += delta;
        }
    }
    Ok(())
}

// ============================================================================
// Hack 8: KV_Q4_H (Hadamard-Rotated 4-Bit UE5M3 KV Cache Row Packing)
// ============================================================================

/// Pack one `[head_dim]` KV row (multiple of 32, e.g. 128) into Hadamard-rotated 4-bit + UE5M3 scales.
///
/// Layout per 128-dim head row (17 `u32` words = **68 bytes**, vs 256B F16 = **3.76x smaller**):
/// - First `n_blocks / 4` `u32` words (1 `u32` for `head_dim=128`): 4 UE5M3 scales packed per `u32`.
/// - Followed by `head_dim / 8` `u32` words (16 `u32` for `head_dim=128`): symmetric 4-bit `q in 0..16` (`q - 8`).
pub fn quantize_kv_q4_h_row(src: &[f32]) -> Result<Vec<u32>> {
    let hd = src.len();
    if !hd.is_multiple_of(32) {
        return Err(CoreError::ShapeMismatch(format!(
            "kv_q4_h head_dim {hd} must be divisible by 32"
        )));
    }
    let n_blocks = hd / 32;
    let scale_words = n_blocks.div_ceil(4);
    let q_words = n_blocks * 4;
    let mut out = vec![0u32; scale_words + q_words];
    let mut buf = [0.0f32; 32];

    for b in 0..n_blocks {
        buf.copy_from_slice(&src[b * 32..(b + 1) * 32]);
        fwht_block32_inplace(&mut buf);
        let amax = buf.iter().fold(0.0f32, |m, &v| m.max(v.abs()));
        let s_byte = f32_to_ue5m3(amax / 7.0);
        let s_eff = ue5m3_to_f32(s_byte);
        let inv = if s_eff > 0.0 { 1.0 / s_eff } else { 0.0 };

        out[b / 4] |= (s_byte as u32) << ((b % 4) * 8);
        let q_base = scale_words + b * 4;
        for w in 0..4 {
            let mut word = 0u32;
            for bi in 0..4 {
                let i0 = w * 4 + bi;
                let i1 = i0 + 16;
                let q0 = (buf[i0] * inv + 8.0).round().clamp(0.0, 15.0) as u32;
                let q1 = (buf[i1] * inv + 8.0).round().clamp(0.0, 15.0) as u32;
                word |= (q0 | (q1 << 4)) << (bi * 8);
            }
            out[q_base + w] = word;
        }
    }
    Ok(out)
}

pub fn dequantize_kv_q4_h_row(words: &[u32], dst: &mut [f32]) -> Result<()> {
    let hd = dst.len();
    if !hd.is_multiple_of(32) {
        return Err(CoreError::ShapeMismatch("kv_q4_h head_dim mismatch".into()));
    }
    let n_blocks = hd / 32;
    let scale_words = n_blocks.div_ceil(4);
    if words.len() < scale_words + n_blocks * 4 {
        return Err(CoreError::ShapeMismatch("kv_q4_h buffer too short".into()));
    }
    for b in 0..n_blocks {
        let s_byte = ((words[b / 4] >> ((b % 4) * 8)) & 0xFF) as u8;
        let scale = ue5m3_to_f32(s_byte);
        let q_base = scale_words + b * 4;
        let out = &mut dst[b * 32..(b + 1) * 32];
        for w in 0..4 {
            let word = words[q_base + w];
            for bi in 0..4 {
                let byte = (word >> (bi * 8)) & 0xFF;
                let idx = w * 4 + bi;
                out[idx] = ((byte & 0x0F) as i32 - 8) as f32 * scale;
                out[idx + 16] = ((byte >> 4) as i32 - 8) as f32 * scale;
            }
        }
        fwht_block32_inplace(out);
    }
    Ok(())
}

// ============================================================================
// CPU MatVec Reference & Quality Metrics
// ============================================================================

/// Compute exact CPU `y = W * x` (for `batch` vectors stacked in `x [batch, cols]`).
pub fn cpu_matvec_f32(
    weights: &[f32],
    x: &[f32],
    rows: usize,
    cols: usize,
    batch: usize,
) -> Vec<f32> {
    let mut out = vec![0.0f32; batch * rows];
    for b in 0..batch {
        let xb = &x[b * cols..(b + 1) * cols];
        for r in 0..rows {
            let wr = &weights[r * cols..(r + 1) * cols];
            let mut sum = 0.0f64;
            for c in 0..cols {
                sum += (wr[c] as f64) * (xb[c] as f64);
            }
            out[b * rows + r] = sum as f32;
        }
    }
    out
}

/// Quality telemetry comparing quantized reconstruction vs FP32 ground truth.
#[derive(Debug, Clone, Copy)]
pub struct QuantQualityMetrics {
    pub weight_sqnr_db: f64,
    pub output_cosine_sim: f64,
    pub output_rel_l2: f64,
}

pub fn evaluate_quant_quality(
    w_ref: &[f32],
    w_rec: &[f32],
    x: &[f32],
    rows: usize,
    cols: usize,
) -> QuantQualityMetrics {
    let mut sig_w = 0.0f64;
    let mut err_w = 0.0f64;
    for (&a, &b) in w_ref.iter().zip(w_rec.iter()) {
        let da = a as f64;
        let db = b as f64;
        sig_w += da * da;
        err_w += (da - db) * (da - db);
    }
    let weight_sqnr_db = if err_w > 0.0 {
        10.0 * (sig_w / err_w).log10()
    } else {
        100.0
    };

    let y_ref = cpu_matvec_f32(w_ref, x, rows, cols, 1);
    let y_rec = cpu_matvec_f32(w_rec, x, rows, cols, 1);

    let mut dot = 0.0f64;
    let mut n_ref = 0.0f64;
    let mut n_rec = 0.0f64;
    let mut diff_sq = 0.0f64;
    for (&a, &b) in y_ref.iter().zip(y_rec.iter()) {
        let da = a as f64;
        let db = b as f64;
        dot += da * db;
        n_ref += da * da;
        n_rec += db * db;
        diff_sq += (da - db) * (da - db);
    }
    let output_cosine_sim = if n_ref > 0.0 && n_rec > 0.0 {
        dot / (n_ref.sqrt() * n_rec.sqrt())
    } else {
        0.0
    };
    let output_rel_l2 = if n_ref > 0.0 {
        (diff_sq / n_ref).sqrt()
    } else {
        0.0
    };

    QuantQualityMetrics {
        weight_sqnr_db,
        output_cosine_sim,
        output_rel_l2,
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn bf16_and_ue5m3_roundtrips() {
        for &v in &[
            0.0f32, 0.0001, 0.0025, 0.037, 0.5, 1.0, 2.345, 128.5, 2500.0,
        ] {
            let bf = bf16_bits_to_f32(f32_to_bf16_bits(v));
            if v == 0.0 {
                assert_eq!(bf, 0.0);
            } else {
                assert!((bf - v).abs() / v < 0.01, "bf16 err for {v}: {bf}");
            }

            let ue = ue5m3_to_f32(f32_to_ue5m3(v));
            if v == 0.0 {
                assert_eq!(ue, 0.0);
            } else {
                assert!((ue - v).abs() / v < 0.13, "ue5m3 err for {v}: {ue}");
            }
        }
    }

    #[test]
    fn fwht_is_orthogonal_and_self_inverse() {
        let x: Vec<f32> = (0..32).map(|i| ((i as f32) * 0.37).sin() * 2.1).collect();
        let w: Vec<f32> = (0..32).map(|i| ((i as f32) * 0.19).cos() * 1.4).collect();
        let dot_orig: f32 = x.iter().zip(w.iter()).map(|(a, b)| a * b).sum();

        let mut hx = x.clone();
        let mut hw = w.clone();
        fwht_block32_inplace(&mut hx);
        fwht_block32_inplace(&mut hw);
        let dot_rot: f32 = hx.iter().zip(hw.iter()).map(|(a, b)| a * b).sum();
        assert!((dot_orig - dot_rot).abs() < 1e-4, "{dot_orig} vs {dot_rot}");

        fwht_block32_inplace(&mut hx);
        for (a, b) in x.iter().zip(hx.iter()) {
            assert!((a - b).abs() < 1e-5, "{a} vs {b}");
        }
    }

    #[test]
    fn all_uma_quant_formats_roundtrip_and_quality() {
        let rows = 8;
        let cols = 256;
        let mut w = Vec::with_capacity(rows * cols);
        for i in 0..(rows * cols) {
            let base = ((i as f32) * 0.0173).sin() * 0.04 + ((i as f32) * 0.041).cos() * 0.02;
            // Inject occasional outliers
            w.push(if i % 97 == 11 { base * 10.0 } else { base });
        }
        let x: Vec<f32> = (0..cols).map(|c| ((c as f32) * 0.031).sin()).collect();

        let check_fmt = |name: &str, rec: &[f32], min_cos: f64| {
            let m = evaluate_quant_quality(&w, rec, &x, rows, cols);
            assert!(
                m.output_cosine_sim >= min_cos,
                "{name} cos={} < {min_cos} (sqnr={:.2} dB)",
                m.output_cosine_sim,
                m.weight_sqnr_db
            );
        };

        let uq4 = quantize_uq4_bf(&w, rows, cols).unwrap();
        let mut rec = vec![0.0f32; rows * cols];
        for r in 0..rows {
            dequantize_uq4_bf_row(&uq4, r, &mut rec[r * cols..(r + 1) * cols]).unwrap();
        }
        check_fmt("uq4_bf", &rec, 0.99);

        let umx4 = quantize_umx4_h(&w, rows, cols).unwrap();
        for r in 0..rows {
            dequantize_umx4_h_row(&umx4, r, &mut rec[r * cols..(r + 1) * cols]).unwrap();
        }
        check_fmt("umx4_h", &rec, 0.985);

        let u3 = quantize_u3_bp(&w, rows, cols).unwrap();
        for r in 0..rows {
            dequantize_u3_bp_row(&u3, r, &mut rec[r * cols..(r + 1) * cols]).unwrap();
        }
        check_fmt("u3_bp", &rec, 0.975);

        let u3t = quantize_u3_tmac_with_imatrix(&w, rows, cols, None).unwrap();
        assert!((u3t.bits_per_weight() - 3.25).abs() < 1e-6);
        for r in 0..rows {
            dequantize_u3_tmac_row(&u3t, r, &mut rec[r * cols..(r + 1) * cols]).unwrap();
        }
        check_fmt("u3_tmac_5pt", &rec, 0.975);

        let u3t64 = quantize_u3_tmac_64_with_imatrix(&w, rows, cols, None).unwrap();
        assert!((u3t64.bits_per_weight() - 3.125).abs() < 1e-6);
        for r in 0..rows {
            dequantize_u3_tmac_64_row(&u3t64, r, &mut rec[r * cols..(r + 1) * cols]).unwrap();
        }
        check_fmt("u3_tmac_64", &rec, 0.97);

        let imp: Vec<f32> = (0..cols).map(|c| 1.0 + (c % 17) as f32).collect();
        let u3t64_imp = quantize_u3_tmac_64_with_imatrix(&w, rows, cols, Some(&imp)).unwrap();
        for r in 0..rows {
            dequantize_u3_tmac_64_row(&u3t64_imp, r, &mut rec[r * cols..(r + 1) * cols]).unwrap();
        }
        check_fmt("u3_tmac_64_imatrix", &rec, 0.965);

        let u2t = quantize_u2_tmac(&w, rows, cols).unwrap();
        assert!((u2t.bits_per_weight() - 2.25).abs() < 1e-6);
        for r in 0..rows {
            dequantize_u2_tmac_row(&u2t, r, &mut rec[r * cols..(r + 1) * cols]).unwrap();
        }
        check_fmt("u2_tmac", &rec, 0.90);

        let u4d = quantize_u4d_lat(&w, rows, cols).unwrap();
        for r in 0..rows {
            dequantize_u4d_lat_row(&u4d, r, &mut rec[r * cols..(r + 1) * cols]).unwrap();
        }
        check_fmt("u4d_lat", &rec, 0.92);

        let up = quantize_uprog24(&w, rows, cols).unwrap();
        for r in 0..rows {
            dequantize_uprog24_row(&up, r, &mut rec[r * cols..(r + 1) * cols], false).unwrap();
        }
        check_fmt("uprog24_full", &rec, 0.985);
        for r in 0..rows {
            dequantize_uprog24_row(&up, r, &mut rec[r * cols..(r + 1) * cols], true).unwrap();
        }
        check_fmt("uprog24_draft", &rec, 0.90);

        let mut w_imp = vec![0.0f32; rows * cols];
        let mut imp_up = vec![1.0f32; cols];
        for r in 0..rows {
            for c in 0..cols {
                let spike = if c == 3 { 8.0 } else { 0.05 };
                w_imp[r * cols + c] = spike * (((r * 13 + c * 7) % 19) as f32 - 9.0) * 0.12;
            }
        }
        imp_up[3] = 1000.0;
        let up_unw = quantize_uprog24_with_imatrix(&w_imp, rows, cols, None).unwrap();
        let up_im = quantize_uprog24_with_imatrix(&w_imp, rows, cols, Some(&imp_up)).unwrap();
        let im_mse = |q: &RepackedUProg24| -> f32 {
            let mut sum = 0.0f32;
            let mut row_rec = vec![0.0f32; cols];
            for r in 0..rows {
                dequantize_uprog24_row(q, r, &mut row_rec, false).unwrap();
                for c in 0..cols {
                    let d = row_rec[c] - w_imp[r * cols + c];
                    sum += imp_up[c] * d * d;
                }
            }
            sum
        };
        assert!(
            im_mse(&up_im) <= im_mse(&up_unw),
            "imatrix-aware uprog24 MSE ({}) should be <= uniform ({})",
            im_mse(&up_im),
            im_mse(&up_unw)
        );

        let utq = quantize_utq16(&w, rows, cols).unwrap();
        for r in 0..rows {
            dequantize_utq16_row(&utq, r, &mut rec[r * cols..(r + 1) * cols]).unwrap();
        }
        check_fmt("utq16", &rec, 0.85);

        let udtq = quantize_udtq34(&w, rows, cols).unwrap();
        for r in 0..rows {
            dequantize_udtq34_row(&udtq, r, &mut rec[r * cols..(r + 1) * cols]).unwrap();
        }
        check_fmt("udtq34", &rec, 0.97);

        let uspq = quantize_uspq3(&w, rows, cols).unwrap();
        for r in 0..rows {
            dequantize_uspq3_row(&uspq, r, &mut rec[r * cols..(r + 1) * cols]).unwrap();
        }
        check_fmt("uspq3", &rec, 0.985);

        // KV Q4_H test on 128-dim head
        let kv_src: Vec<f32> = (0..128).map(|i| ((i as f32) * 0.11).sin() * 1.5).collect();
        let kv_q = quantize_kv_q4_h_row(&kv_src).unwrap();
        assert_eq!(kv_q.len(), 17);
        let mut kv_rec = vec![0.0f32; 128];
        dequantize_kv_q4_h_row(&kv_q, &mut kv_rec).unwrap();
        let dot_ref: f32 = kv_src.iter().map(|v| v * v).sum();
        let dot_err: f32 = kv_src
            .iter()
            .zip(kv_rec.iter())
            .map(|(a, b)| (a - b) * (a - b))
            .sum();
        assert!(dot_err / dot_ref < 0.02);
    }

    #[test]
    fn fwht_imatrix_coordinate_descent_reduces_weighted_mse() {
        let rows = 4;
        let cols = 64;
        let mut w = vec![0.0f32; rows * cols];
        for r in 0..rows {
            for c in 0..cols {
                let v = (((r * 29 + c * 17) % 37) as f32 - 18.0) * 0.04;
                w[r * cols + c] = if c % 16 == 3 { v * 4.0 } else { v };
            }
        }
        let mut imp = vec![1.0f32; cols];
        imp[3] = 2500.0;
        imp[35] = 2500.0;

        let weighted_mse = |rec: &[f32]| -> f64 {
            let mut sum = 0.0f64;
            for r in 0..rows {
                for c in 0..cols {
                    let d = (rec[r * cols + c] - w[r * cols + c]) as f64;
                    sum += (imp[c] as f64) * d * d;
                }
            }
            sum
        };

        // U_PROG24
        let up_unw = quantize_uprog24_with_imatrix(&w, rows, cols, None).unwrap();
        let up_im = quantize_uprog24_with_imatrix(&w, rows, cols, Some(&imp)).unwrap();
        let mut rec_unw = vec![0.0f32; rows * cols];
        let mut rec_im = vec![0.0f32; rows * cols];
        for r in 0..rows {
            dequantize_uprog24_row(&up_unw, r, &mut rec_unw[r * cols..(r + 1) * cols], false)
                .unwrap();
            dequantize_uprog24_row(&up_im, r, &mut rec_im[r * cols..(r + 1) * cols], false)
                .unwrap();
        }
        assert!(
            weighted_mse(&rec_im) < weighted_mse(&rec_unw),
            "uprog24 imatrix MSE {} >= unw {}",
            weighted_mse(&rec_im),
            weighted_mse(&rec_unw)
        );

        // U3_TMAC
        let u3_unw = quantize_u3_tmac_with_imatrix(&w, rows, cols, None).unwrap();
        let u3_im = quantize_u3_tmac_with_imatrix(&w, rows, cols, Some(&imp)).unwrap();
        for r in 0..rows {
            dequantize_u3_tmac_row(&u3_unw, r, &mut rec_unw[r * cols..(r + 1) * cols]).unwrap();
            dequantize_u3_tmac_row(&u3_im, r, &mut rec_im[r * cols..(r + 1) * cols]).unwrap();
        }
        assert!(
            weighted_mse(&rec_im) < weighted_mse(&rec_unw),
            "u3_tmac imatrix MSE {} >= unw {}",
            weighted_mse(&rec_im),
            weighted_mse(&rec_unw)
        );

        // U3_TMAC_64
        let u364_unw = quantize_u3_tmac_64_with_imatrix(&w, rows, cols, None).unwrap();
        let u364_im = quantize_u3_tmac_64_with_imatrix(&w, rows, cols, Some(&imp)).unwrap();
        for r in 0..rows {
            dequantize_u3_tmac_64_row(&u364_unw, r, &mut rec_unw[r * cols..(r + 1) * cols])
                .unwrap();
            dequantize_u3_tmac_64_row(&u364_im, r, &mut rec_im[r * cols..(r + 1) * cols]).unwrap();
        }
        assert!(
            weighted_mse(&rec_im) < weighted_mse(&rec_unw),
            "u3_tmac_64 imatrix MSE {} >= unw {}",
            weighted_mse(&rec_im),
            weighted_mse(&rec_unw)
        );

        // U2_TMAC
        let u2_unw = quantize_u2_tmac_with_imatrix(&w, rows, cols, None).unwrap();
        let u2_im = quantize_u2_tmac_with_imatrix(&w, rows, cols, Some(&imp)).unwrap();
        for r in 0..rows {
            dequantize_u2_tmac_row(&u2_unw, r, &mut rec_unw[r * cols..(r + 1) * cols]).unwrap();
            dequantize_u2_tmac_row(&u2_im, r, &mut rec_im[r * cols..(r + 1) * cols]).unwrap();
        }
        assert!(
            weighted_mse(&rec_im) < weighted_mse(&rec_unw),
            "u2_tmac imatrix MSE {} >= unw {}",
            weighted_mse(&rec_im),
            weighted_mse(&rec_unw)
        );
    }

    #[test]
    fn uq4_bf_and_uspq3_imatrix_reduce_outlier_and_weighted_error() {
        let rows = 4;
        let cols = 128;
        let mut w = vec![0.0f32; rows * cols];
        for r in 0..rows {
            for c in 0..cols {
                let base = (((r * 19 + c * 11) % 31) as f32 - 15.0) * 0.015;
                // Inject one extreme outlier per 64-element block that would crush naive min-max resolution,
                // plus moderate weights at column 5 and column 70.
                w[r * cols + c] = if c % 64 == 0 {
                    3.5
                } else if c == 5 || c == 70 {
                    0.45
                } else {
                    base
                };
            }
        }

        // 1. Check UQ4_BF clipping beats naive min-max on normal coordinates.
        let uq4_unw = quantize_uq4_bf(&w, rows, cols).unwrap();
        let mut rec_unw = vec![0.0f32; rows * cols];
        for r in 0..rows {
            dequantize_uq4_bf_row(&uq4_unw, r, &mut rec_unw[r * cols..(r + 1) * cols]).unwrap();
        }
        let mut naive_l2 = 0.0f64;
        let mut opt_l2 = 0.0f64;
        for r in 0..rows {
            for b in 0..2 {
                let blk = &w[r * cols + b * 64..r * cols + (b + 1) * 64];
                let vmin = blk.iter().copied().fold(f32::INFINITY, f32::min);
                let vmax = blk.iter().copied().fold(f32::NEG_INFINITY, f32::max);
                let s = (vmax - vmin) / 15.0;
                for (i, &val) in blk.iter().enumerate() {
                    let q = ((val - vmin) / s).round().clamp(0.0, 15.0);
                    let d_naive = (q * s + vmin - val) as f64;
                    naive_l2 += d_naive * d_naive;
                    let d_opt = (rec_unw[r * cols + b * 64 + i] - val) as f64;
                    opt_l2 += d_opt * d_opt;
                }
            }
        }
        assert!(
            opt_l2 < naive_l2,
            "uq4_bf clipping/WLS L2 ({opt_l2}) should beat naive min-max ({naive_l2})"
        );

        // 2. Check imatrix-aware UQ4_BF & U_SPQ3 beat unweighted versions on activation-weighted MSE
        //    when high activation variance sits on moderate weight columns (c=5, c=70).
        let mut imp = vec![1.0f32; cols];
        imp[5] = 5000.0;
        imp[70] = 5000.0;
        // Inject 64 distinct larger magnitude weights per row so unweighted U_SPQ3 does NOT pick c=5/70.
        let mut w_spq = w.clone();
        for r in 0..rows {
            for k in 0..64 {
                let col = (k * 2 + 1).min(cols - 1);
                if col != 5 && col != 70 {
                    w_spq[r * cols + col] = 0.90 + (k as f32) * 0.01;
                }
            }
        }

        let weighted_mse = |truth: &[f32], rec: &[f32]| -> f64 {
            let mut s = 0.0f64;
            for r in 0..rows {
                for c in 0..cols {
                    let d = (rec[r * cols + c] - truth[r * cols + c]) as f64;
                    s += (imp[c] as f64) * d * d;
                }
            }
            s
        };

        let uq4_im = quantize_uq4_bf_with_imatrix(&w, rows, cols, Some(&imp)).unwrap();
        let mut rec_im = vec![0.0f32; rows * cols];
        for r in 0..rows {
            dequantize_uq4_bf_row(&uq4_im, r, &mut rec_im[r * cols..(r + 1) * cols]).unwrap();
        }
        assert!(
            weighted_mse(&w, &rec_im) <= weighted_mse(&w, &rec_unw),
            "uq4_bf imatrix MSE ({}) > unw ({})",
            weighted_mse(&w, &rec_im),
            weighted_mse(&w, &rec_unw)
        );

        let spq_unw = quantize_uspq3(&w_spq, rows, cols).unwrap();
        let spq_im = quantize_uspq3_with_imatrix(&w_spq, rows, cols, Some(&imp)).unwrap();
        let mut rec_spq_unw = vec![0.0f32; rows * cols];
        let mut rec_spq_im = vec![0.0f32; rows * cols];
        for r in 0..rows {
            dequantize_uspq3_row(&spq_unw, r, &mut rec_spq_unw[r * cols..(r + 1) * cols]).unwrap();
            dequantize_uspq3_row(&spq_im, r, &mut rec_spq_im[r * cols..(r + 1) * cols]).unwrap();
        }
        assert!(
            weighted_mse(&w_spq, &rec_spq_im) < weighted_mse(&w_spq, &rec_spq_unw),
            "uspq3 imatrix MSE ({}) >= unw ({})",
            weighted_mse(&w_spq, &rec_spq_im),
            weighted_mse(&w_spq, &rec_spq_unw)
        );
    }
}
