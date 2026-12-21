use crate::dtype::{CoreError, Result};

#[allow(unused_imports)]
use super::u2_u3::*;
#[allow(unused_imports)]
use super::uprog::*;
#[allow(unused_imports)]
use super::*;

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
// 9. KV_Q3_H (3.25 bpw) and KV_Q2_H (2.25 bpw) — Fixed Lloyd-Max + UE5M3, Zero QJL
// ============================================================================

/// 8-centroid symmetric Gaussian Lloyd-Max codebook for `KV_Q3_H` (ordered `0..=7`).
pub const KV_Q3_CENTROIDS: [f32; 8] = [
    -2.1519, -1.3440, -0.7560, -0.2451, 0.2451, 0.7560, 1.3440, 2.1519,
];

/// 4-centroid symmetric Gaussian Lloyd-Max codebook for `KV_Q2_H` (ordered `0..=3`).
pub const KV_Q2_CENTROIDS: [f32; 4] = [-1.5104, -0.4528, 0.4528, 1.5104];

/// Quantize one `[head_dim]` KV row into Hadamard-rotated 3-bit Gaussian Lloyd-Max + `UE5M3` per-128.
///
/// Layout (`13 u32` = `52 B` per 128-dim head):
/// - First `hd.div_ceil(128)` `u32` words: 1 `UE5M3` scale byte per 128 elements.
/// - Followed by `(hd / 32) * 3` `u32` words: `[bp2, bp1, bp0]` per 32 elements.
pub fn quantize_kv_q3_h_row(src: &[f32]) -> Result<Vec<u32>> {
    let hd = src.len();
    if !hd.is_multiple_of(32) {
        return Err(CoreError::ShapeMismatch(format!(
            "kv_q3_h head_dim {hd} must be divisible by 32"
        )));
    }
    let n_blocks32 = hd / 32;
    let n_groups128 = hd.div_ceil(128);
    let scale_words = n_groups128.div_ceil(4);
    let mut out = vec![0u32; scale_words + n_blocks32 * 3];
    let mut rot = vec![0.0f32; hd];
    rot.copy_from_slice(src);
    for b in 0..n_blocks32 {
        fwht_block32_inplace(&mut rot[b * 32..(b + 1) * 32]);
    }
    for g in 0..n_groups128 {
        let start = g * 128;
        let end = (start + 128).min(hd);
        let len = (end - start) as f32;
        let rms = (rot[start..end].iter().map(|&v| v * v).sum::<f32>() / len).sqrt();
        let amax = rot[start..end].iter().fold(0.0f32, |m, &v| m.max(v.abs()));
        let s_byte = search_best_ue5m3_byte(rms, amax / 2.1519, |s| {
            let inv_s = if s > 0.0 { 1.0 / s } else { 0.0 };
            let mut e = 0.0f32;
            for &rv in &rot[start..end] {
                let v = rv * inv_s;
                let av = v.abs();
                let mag_idx = if av < (GAUSS_3BIT_MAGS[0] + GAUSS_3BIT_MAGS[1]) * 0.5 {
                    0
                } else if av < (GAUSS_3BIT_MAGS[1] + GAUSS_3BIT_MAGS[2]) * 0.5 {
                    1
                } else if av < (GAUSS_3BIT_MAGS[2] + GAUSS_3BIT_MAGS[3]) * 0.5 {
                    2
                } else {
                    3
                };
                let qv = if v >= 0.0 {
                    GAUSS_3BIT_MAGS[mag_idx] * s
                } else {
                    -GAUSS_3BIT_MAGS[mag_idx] * s
                };
                let d = qv - rv;
                e += d * d;
            }
            e
        });
        let s_eff = ue5m3_to_f32(s_byte);
        let inv = if s_eff > 0.0 { 1.0 / s_eff } else { 0.0 };
        out[g / 4] |= (s_byte as u32) << ((g % 4) * 8);

        let b_start = start / 32;
        let b_end = end / 32;
        for b in b_start..b_end {
            let mut bp2 = 0u32;
            let mut bp1 = 0u32;
            let mut bp0 = 0u32;
            for i in 0..32 {
                let v = rot[b * 32 + i] * inv;
                let sign_pos = v >= 0.0;
                let av = v.abs();
                let mag_idx = if av < (GAUSS_3BIT_MAGS[0] + GAUSS_3BIT_MAGS[1]) * 0.5 {
                    0u32
                } else if av < (GAUSS_3BIT_MAGS[1] + GAUSS_3BIT_MAGS[2]) * 0.5 {
                    1u32
                } else if av < (GAUSS_3BIT_MAGS[2] + GAUSS_3BIT_MAGS[3]) * 0.5 {
                    2u32
                } else {
                    3u32
                };
                let code = if sign_pos { 4 + mag_idx } else { 3 - mag_idx };
                bp2 |= ((code >> 2) & 1) << i;
                bp1 |= ((code >> 1) & 1) << i;
                bp0 |= (code & 1) << i;
            }
            let base = scale_words + b * 3;
            out[base] = bp2;
            out[base + 1] = bp1;
            out[base + 2] = bp0;
        }
    }
    Ok(out)
}

pub fn dequantize_kv_q3_h_row(words: &[u32], dst: &mut [f32]) -> Result<()> {
    let hd = dst.len();
    if !hd.is_multiple_of(32) {
        return Err(CoreError::ShapeMismatch("kv_q3_h head_dim mismatch".into()));
    }
    let n_blocks32 = hd / 32;
    let n_groups128 = hd.div_ceil(128);
    let scale_words = n_groups128.div_ceil(4);
    if words.len() < scale_words + n_blocks32 * 3 {
        return Err(CoreError::ShapeMismatch("kv_q3_h buffer too short".into()));
    }
    for b in 0..n_blocks32 {
        let g = b / 4;
        let s_byte = ((words[g / 4] >> ((g % 4) * 8)) & 0xFF) as u8;
        let scale = ue5m3_to_f32(s_byte);
        let base = scale_words + b * 3;
        let bp2 = words[base];
        let bp1 = words[base + 1];
        let bp0 = words[base + 2];
        let out = &mut dst[b * 32..(b + 1) * 32];
        for (i, slot) in out.iter_mut().enumerate() {
            let code = (((bp2 >> i) & 1) << 2) | (((bp1 >> i) & 1) << 1) | ((bp0 >> i) & 1);
            *slot = KV_Q3_CENTROIDS[code as usize] * scale;
        }
        fwht_block32_inplace(out);
    }
    Ok(())
}

/// Quantize one `[head_dim]` KV row into Hadamard-rotated 2-bit Gaussian Lloyd-Max + `UE5M3` per-128.
///
/// Layout (`9 u32` = `36 B` per 128-dim head).
pub fn quantize_kv_q2_h_row(src: &[f32]) -> Result<Vec<u32>> {
    let hd = src.len();
    if !hd.is_multiple_of(32) {
        return Err(CoreError::ShapeMismatch(format!(
            "kv_q2_h head_dim {hd} must be divisible by 32"
        )));
    }
    let n_blocks32 = hd / 32;
    let n_groups128 = hd.div_ceil(128);
    let scale_words = n_groups128.div_ceil(4);
    let mut out = vec![0u32; scale_words + n_blocks32 * 2];
    let mut rot = vec![0.0f32; hd];
    rot.copy_from_slice(src);
    for b in 0..n_blocks32 {
        fwht_block32_inplace(&mut rot[b * 32..(b + 1) * 32]);
    }
    for g in 0..n_groups128 {
        let start = g * 128;
        let end = (start + 128).min(hd);
        let len = (end - start) as f32;
        let rms = (rot[start..end].iter().map(|&v| v * v).sum::<f32>() / len).sqrt();
        let amax = rot[start..end].iter().fold(0.0f32, |m, &v| m.max(v.abs()));
        let s_byte = search_best_ue5m3_byte(rms, amax / 1.5104, |s| {
            let inv_s = if s > 0.0 { 1.0 / s } else { 0.0 };
            let mut e = 0.0f32;
            for &rv in &rot[start..end] {
                let v = rv * inv_s;
                let mag = if v.abs() >= GAUSS_2BIT_THRESH {
                    GAUSS_2BIT_MAGS[1]
                } else {
                    GAUSS_2BIT_MAGS[0]
                };
                let qv = if v >= 0.0 { mag * s } else { -mag * s };
                let d = qv - rv;
                e += d * d;
            }
            e
        });
        let s_eff = ue5m3_to_f32(s_byte);
        let inv = if s_eff > 0.0 { 1.0 / s_eff } else { 0.0 };
        out[g / 4] |= (s_byte as u32) << ((g % 4) * 8);

        let b_start = start / 32;
        let b_end = end / 32;
        for b in b_start..b_end {
            let mut bp1 = 0u32;
            let mut bp0 = 0u32;
            for i in 0..32 {
                let v = rot[b * 32 + i] * inv;
                let sign_pos = v >= 0.0;
                let outer = v.abs() >= GAUSS_2BIT_THRESH;
                let code = match (sign_pos, outer) {
                    (false, true) => 0u32,
                    (false, false) => 1u32,
                    (true, false) => 2u32,
                    (true, true) => 3u32,
                };
                bp1 |= ((code >> 1) & 1) << i;
                bp0 |= (code & 1) << i;
            }
            let base = scale_words + b * 2;
            out[base] = bp1;
            out[base + 1] = bp0;
        }
    }
    Ok(out)
}

pub fn dequantize_kv_q2_h_row(words: &[u32], dst: &mut [f32]) -> Result<()> {
    let hd = dst.len();
    if !hd.is_multiple_of(32) {
        return Err(CoreError::ShapeMismatch("kv_q2_h head_dim mismatch".into()));
    }
    let n_blocks32 = hd / 32;
    let n_groups128 = hd.div_ceil(128);
    let scale_words = n_groups128.div_ceil(4);
    if words.len() < scale_words + n_blocks32 * 2 {
        return Err(CoreError::ShapeMismatch("kv_q2_h buffer too short".into()));
    }
    for b in 0..n_blocks32 {
        let g = b / 4;
        let s_byte = ((words[g / 4] >> ((g % 4) * 8)) & 0xFF) as u8;
        let scale = ue5m3_to_f32(s_byte);
        let base = scale_words + b * 2;
        let bp1 = words[base];
        let bp0 = words[base + 1];
        let out = &mut dst[b * 32..(b + 1) * 32];
        for (i, slot) in out.iter_mut().enumerate() {
            let code = (((bp1 >> i) & 1) << 1) | ((bp0 >> i) & 1);
            *slot = KV_Q2_CENTROIDS[code as usize] * scale;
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
