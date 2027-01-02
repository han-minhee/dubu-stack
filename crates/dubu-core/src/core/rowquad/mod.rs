use crate::core::dtype::{CoreError, Result};
use half::bf16;
use rayon::prelude::*;

mod kv_quant;
#[cfg(test)]
mod tests;
mod u2_u3;
mod uprog;

pub use kv_quant::KV_Q2_CENTROIDS;
pub use kv_quant::KV_Q3_CENTROIDS;
pub use kv_quant::QuantQualityMetrics;
pub use kv_quant::cpu_matvec_f32;
pub use kv_quant::dequantize_kv_q2_h_row;
pub use kv_quant::dequantize_kv_q3_h_row;
pub use kv_quant::dequantize_kv_q4_h_row;
pub use kv_quant::evaluate_quant_quality;
pub use kv_quant::quantize_kv_q2_h_row;
pub use kv_quant::quantize_kv_q3_h_row;
pub use kv_quant::quantize_kv_q4_h_row;
pub use u2_u3::RepackedU2I8;
pub use u2_u3::RepackedU2I8_64;
pub use u2_u3::RepackedU3Sliced;
pub use u2_u3::RepackedU8H;
pub use u2_u3::RepackedUSpq3Ldlq;
pub use u2_u3::SPQ3_LDLQ_OUTLIERS_PER_ROW;
pub use u2_u3::dequantize_u2_i8_64_row;
pub use u2_u3::dequantize_u2_i8_row;
pub use u2_u3::dequantize_u3_sliced_row;
pub use u2_u3::dequantize_u8_h_row;
pub use u2_u3::dequantize_uspq3_ldlq_row;
pub use u2_u3::pack_b1_rowquad;
pub use u2_u3::pack_b2_rowquad;
pub use u2_u3::pack_b4_rowquad;
pub use u2_u3::quantize_u2_i8;
pub use u2_u3::quantize_u2_i8_64;
pub use u2_u3::quantize_u2_i8_64_with_imatrix;
pub use u2_u3::quantize_u2_i8_with_imatrix;
pub use u2_u3::quantize_u3_sliced;
pub use u2_u3::quantize_u3_sliced_with_imatrix;
pub use u2_u3::quantize_u8_h;
pub use u2_u3::quantize_u8_h_with_imatrix;
pub use u2_u3::quantize_uspq3_ldlq;
pub use u2_u3::quantize_uspq3_ldlq_with_imatrix;
pub use u2_u3::unpack_b1_rowquad;
pub use u2_u3::unpack_b2_rowquad;
pub use uprog::RepackedUProg24;
pub use uprog::RepackedUProg45;
pub use uprog::RepackedUProg46;
pub use uprog::RepackedURes24;
pub use uprog::dequantize_uprog24_row;
pub use uprog::dequantize_uprog45_row;
pub use uprog::dequantize_uprog46_row;
pub use uprog::dequantize_ures24_row;
pub use uprog::quantize_uprog24;
pub use uprog::quantize_uprog24_with_imatrix;
pub use uprog::quantize_uprog45;
pub use uprog::quantize_uprog45_with_imatrix;
pub use uprog::quantize_uprog46;
pub use uprog::quantize_uprog46_with_imatrix;
pub use uprog::quantize_ures24;
pub use uprog::quantize_ures24_with_imatrix;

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

/// Smallest positive normal value representable in UE5M3 (`e=1, m=0` -> `2^-16 ≈ 1.5258789e-5`).
pub const UE5M3_MIN_NORMAL: f32 = f32::from_bits(111u32 << 23);

/// Largest finite value representable in UE5M3 (`e=31, m=7` -> `30720.0`).
pub const UE5M3_MAX_VAL: f32 = f32::from_bits((141u32 << 23) | (7u32 << 20));

/// Boundary classification for a value encoded by [`f32_to_ue5m3_checked`].
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Ue5m3Clamp {
    InRange,
    UnderflowZero,
    ClampedMax,
    NonFinite,
}

/// Summary statistics from auditing block abs-max scales against UE5M3 bounds.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Ue5m3RangeStats {
    pub total_blocks: usize,
    pub underflow_zero_count: usize,
    pub clamped_max_count: usize,
    pub non_finite_count: usize,
    pub min_nonzero_scale: f32,
    pub max_scale: f32,
}

/// Encode `val` using [`f32_to_ue5m3`] and report underflow, saturation, or non-finite input.
#[inline]
pub fn f32_to_ue5m3_checked(val: f32) -> (u8, Ue5m3Clamp) {
    if !val.is_finite() {
        return (0, Ue5m3Clamp::NonFinite);
    }
    if val <= 0.0 {
        return (0, Ue5m3Clamp::InRange);
    }
    if val < UE5M3_MIN_NORMAL * 0.5 {
        return (0, Ue5m3Clamp::UnderflowZero);
    }
    if val > UE5M3_MAX_VAL {
        return (0xFF, Ue5m3Clamp::ClampedMax);
    }
    (f32_to_ue5m3(val), Ue5m3Clamp::InRange)
}

/// Audit per-block abs-max scales of a row-major `[rows, cols]` weight matrix against UE5M3 bounds.
pub fn audit_rowquad_ue5m3_scales(
    weights: &[f32],
    rows: usize,
    cols: usize,
    block_size: usize,
) -> Ue5m3RangeStats {
    let mut stats = Ue5m3RangeStats {
        total_blocks: 0,
        underflow_zero_count: 0,
        clamped_max_count: 0,
        non_finite_count: 0,
        min_nonzero_scale: f32::INFINITY,
        max_scale: 0.0,
    };
    if rows == 0 || cols == 0 || block_size == 0 || !cols.is_multiple_of(block_size) {
        return stats;
    }
    let Some(expected) = rows.checked_mul(cols) else {
        return stats;
    };
    if weights.len() < expected {
        return stats;
    }
    for r in 0..rows {
        let row = &weights[r * cols..(r + 1) * cols];
        for blk in row.chunks_exact(block_size) {
            stats.total_blocks += 1;
            let mut has_non_finite = false;
            let mut amax = 0.0f32;
            for &v in blk {
                if !v.is_finite() {
                    has_non_finite = true;
                } else {
                    amax = amax.max(v.abs());
                }
            }
            let scale = if has_non_finite { f32::NAN } else { amax };
            let (_, clamp) = f32_to_ue5m3_checked(scale);
            match clamp {
                Ue5m3Clamp::InRange => {}
                Ue5m3Clamp::UnderflowZero => stats.underflow_zero_count += 1,
                Ue5m3Clamp::ClampedMax => stats.clamped_max_count += 1,
                Ue5m3Clamp::NonFinite => stats.non_finite_count += 1,
            }
            if scale.is_finite() {
                if scale > 0.0 {
                    stats.min_nonzero_scale = stats.min_nonzero_scale.min(scale);
                }
                stats.max_scale = stats.max_scale.max(scale);
            }
        }
    }
    if stats.min_nonzero_scale == f32::INFINITY {
        stats.min_nonzero_scale = 0.0;
    }
    stats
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
pub fn pack_rowquad_ue5m3_scales(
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
pub fn unpack_rowquad_ue5m3(scales: &[u32], blocks_per_row: usize, row: usize, b: usize) -> f32 {
    let rq = row / 4;
    let r = row % 4;
    let word = scales[rq * blocks_per_row + b];
    ue5m3_to_f32(((word >> (r * 8)) & 0xFF) as u8)
}

pub fn validate_quant_shape(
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

pub fn validate_imatrix(name: &str, cols: usize, imp: Option<&[f32]>) -> Result<()> {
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

pub const GAUSS_3BIT_MAGS: [f32; 4] = [0.2451, 0.7560, 1.3440, 2.1519];

pub const GAUSS_2BIT_MAGS: [f32; 2] = [0.4528, 1.5104];

pub const GAUSS_2BIT_THRESH: f32 = 0.9816;

const INV_SQRT32: f32 = 0.176_776_7_f32;

const UPROG24_LEVELS: [f32; 16] = [
    -7.5, -6.5, -5.5, -4.5, -3.5, -2.5, -1.5, -0.5, 0.5, 1.5, 2.5, 3.5, 4.5, 5.5, 6.5, 7.5,
];

/// Exact diagonal-Hessian coordinate descent in the FWHT-32 domain.
///
/// Since normalized `H_32` has `H_{jk} = ±1/sqrt(32)` and `H_{jk}^2 = 1/32` identically,
/// shifting rotated coordinate `k` by `delta` changes `sum_j d_j (r_j - w_j)^2` by
/// `2 * delta * (H_32 * (d ⊙ e))[k] + delta^2 * mean(d)`.
pub fn refine_fwht_block32_with_imatrix(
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
pub fn block32_symmetric_q_err(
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

#[inline]
pub fn search_best_ue5m3_byte<F: Fn(f32) -> f32>(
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
