//! FP4 (`MXFP4` and `NVFP4`) calibration encoders implementing:
//! - Naive max-abs RTN baseline (byte-exact with `dubu_core::core::quant::dequant`)
//! - **Four Over Six (4/6)** adaptive block scaling (`arXiv:2512.02010`)
//! - **MR-GPTQ** block-Hadamard (FWHT) rotation + scale-aware error compensation
//!   (`arXiv:2509.23202`, ICLR 2026)

use anyhow::{Result, bail};
use dubu_core::core::{DType, KVALUES_FP4, dequantize_row, e8m0_to_f32_half, ue4m3_to_f32};

/// Scale-selection strategy for FP4 block encoders.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum Fp4ScaleMode {
    /// Standard RTN scale `amax / 6.0` (maps block peak to E2M1 `6.0`).
    MaxAbsSix,
    /// Four Over Six (`arXiv:2512.02010`): picks the better of `amax / 6.0` and `amax / 4.0`
    /// (plus adjacent E8M0 exponents for MXFP4) minimizing weighted block MSE.
    #[default]
    FourOverSix,
}

/// Summary statistics for an FP4 quantization pass.
#[derive(Debug, Clone, Copy, Default)]
pub struct Fp4QuantStats {
    pub blocks_total: usize,
    pub four_selected_blocks: usize,
    pub six_selected_blocks: usize,
    pub mse: f64,
    pub psnr_db: f64,
    pub sqnr_db: f64,
    pub max_abs_err: f32,
}

/// Encode a positive finite scale into OCP unsigned E4M3 (`UE4M3`, 0x00..=0x7E; 0x7F is NaN).
#[inline]
pub fn f32_to_ue4m3_round(scale: f32) -> u8 {
    if !scale.is_finite() || scale <= 0.0 {
        return 0;
    }
    // UE4M3 max finite value is 448.0 (exp=15, man=6 -> 0x7E).
    let clamped = scale.min(448.0);
    let mut best_code = 0u8;
    let mut best_err = f32::INFINITY;
    // Direct candidate bracket via log2, checking subnormal range cleanly when small.
    if clamped < 0.015625 {
        // Subnormals: man * 2^-9; midpoint to smallest normal (0x08 = 0.015625) is 15/1024.
        if clamped >= 0.014_648_437_5 {
            return 0x08;
        }
        return (clamped * 512.0).round().clamp(0.0, 7.0) as u8;
    }
    let exp_unbiased = clamped.log2().floor() as i32;
    let base_exp = (exp_unbiased + 7).clamp(1, 15);
    for e in (base_exp - 1).max(1)..=(base_exp + 1).min(15) {
        let max_m = if e == 15 { 6 } else { 7 };
        for m in 0..=max_m {
            let code = ((e as u8) << 3) | m;
            // `ue4m3_to_f32` returns `raw * 0.5`.
            let val = ue4m3_to_f32(code) * 2.0;
            let err = (val - clamped).abs();
            if err < best_err {
                best_err = err;
                best_code = code;
            }
        }
    }
    best_code
}

/// Encode a positive finite scale into OCP E8M0 exponent byte (`2^(e - 127)`).
#[inline]
pub fn f32_to_e8m0_round(scale: f32) -> u8 {
    if !scale.is_finite() || scale <= 0.0 {
        return 0;
    }
    let e = scale.log2().round() as i32 + 127;
    e.clamp(0, 254) as u8
}

/// Map a scalar `v` (pre-divided by `d`, i.e. targeting `KVALUES_FP4`) to its nearest 4-bit
/// E2M1 nibble index (`0..=7` positive, `8..=15` negative; `0` and `8` are both `0.0`).
#[inline]
fn nearest_fp4_nibble(v: f32) -> u8 {
    let sign_bit = if v < 0.0 { 8u8 } else { 0u8 };
    let av = v.abs();
    // Positive KVALUES_FP4 = [0, 1, 2, 3, 4, 6, 8, 12]; midpoints: 0.5, 1.5, 2.5, 3.5, 5.0, 7.0, 10.0.
    let mag = if av < 0.5 {
        0u8
    } else if av < 1.5 {
        1u8
    } else if av < 2.5 {
        2u8
    } else if av < 3.5 {
        3u8
    } else if av < 5.0 {
        4u8
    } else if av < 7.0 {
        5u8
    } else if av < 10.0 {
        6u8
    } else {
        7u8
    };
    if mag == 0 { 0 } else { sign_bit | mag }
}

/// Quantize a 16-element sub-block against a pre-encoded `ue4m3` scale byte, returning
/// `(packed_8_bytes, weighted_mse)`.
fn eval_nvfp4_subblock(vals: &[f32], weights: Option<&[f32]>, code: u8) -> ([u8; 8], f64) {
    let d = ue4m3_to_f32(code);
    let mut packed = [0u8; 8];
    let mut err_sum = 0.0f64;
    if d <= 0.0 {
        for i in 0..16 {
            let wi = weights.map_or(1.0f64, |w| w[i].max(0.0) as f64);
            let v = vals[i] as f64;
            err_sum += wi * v * v;
        }
        return (packed, err_sum);
    }
    let inv_d = 1.0 / d;
    for j in 0..8 {
        let lo = nearest_fp4_nibble(vals[j] * inv_d);
        let hi = nearest_fp4_nibble(vals[j + 8] * inv_d);
        packed[j] = lo | (hi << 4);
        let q_lo = KVALUES_FP4[lo as usize] * d;
        let q_hi = KVALUES_FP4[hi as usize] * d;
        let w_lo = weights.map_or(1.0f64, |w| w[j].max(0.0) as f64);
        let w_hi = weights.map_or(1.0f64, |w| w[j + 8].max(0.0) as f64);
        let e_lo = (vals[j] - q_lo) as f64;
        let e_hi = (vals[j + 8] - q_hi) as f64;
        err_sum += w_lo * e_lo * e_lo + w_hi * e_hi * e_hi;
    }
    (packed, err_sum)
}

/// Quantize a 32-element block against a pre-encoded `e8m0` exponent byte, returning
/// `(packed_16_bytes, weighted_mse)`.
fn eval_mxfp4_block(vals: &[f32], weights: Option<&[f32]>, exp_code: u8) -> ([u8; 16], f64) {
    let d = e8m0_to_f32_half(exp_code);
    let mut packed = [0u8; 16];
    let mut err_sum = 0.0f64;
    if d <= 0.0 {
        for i in 0..32 {
            let wi = weights.map_or(1.0f64, |w| w[i].max(0.0) as f64);
            let v = vals[i] as f64;
            err_sum += wi * v * v;
        }
        return (packed, err_sum);
    }
    let inv_d = 1.0 / d;
    for j in 0..16 {
        let lo = nearest_fp4_nibble(vals[j] * inv_d);
        let hi = nearest_fp4_nibble(vals[j + 16] * inv_d);
        packed[j] = lo | (hi << 4);
        let q_lo = KVALUES_FP4[lo as usize] * d;
        let q_hi = KVALUES_FP4[hi as usize] * d;
        let w_lo = weights.map_or(1.0f64, |w| w[j].max(0.0) as f64);
        let w_hi = weights.map_or(1.0f64, |w| w[j + 16].max(0.0) as f64);
        let e_lo = (vals[j] - q_lo) as f64;
        let e_hi = (vals[j + 16] - q_hi) as f64;
        err_sum += w_lo * e_lo * e_lo + w_hi * e_hi * e_hi;
    }
    (packed, err_sum)
}

/// Encode one row (`cols % 64 == 0`) into GGML/DUBU `NVFP4` (36 bytes per 64 elements).
pub fn quantize_nvfp4_row(
    row: &[f32],
    importance: Option<&[f32]>,
    mode: Fp4ScaleMode,
    out: &mut Vec<u8>,
) -> Result<(usize, usize)> {
    let cols = row.len();
    if !cols.is_multiple_of(64) {
        bail!("NVFP4 row width {cols} must be a multiple of 64");
    }
    if let Some(imp) = importance
        && imp.len() != cols
    {
        bail!("NVFP4 importance len {} != row width {cols}", imp.len());
    }
    let blocks = cols / 64;
    out.clear();
    out.reserve(blocks * 36);
    let mut four_wins = 0usize;
    let mut six_wins = 0usize;

    for b in 0..blocks {
        let mut scales = [0u8; 4];
        let mut nibs = [0u8; 32];
        for s in 0..4 {
            let start = b * 64 + s * 16;
            let vals = &row[start..start + 16];
            let wts = importance.map(|imp| &imp[start..start + 16]);
            let amax = vals.iter().fold(0.0f32, |m, &v| m.max(v.abs()));
            if amax == 0.0 || !amax.is_finite() {
                scales[s] = 0;
                six_wins += 1;
                continue;
            }
            let code6 = f32_to_ue4m3_round(amax / 6.0);
            let (p6, err6) = eval_nvfp4_subblock(vals, wts, code6);
            match mode {
                Fp4ScaleMode::MaxAbsSix => {
                    scales[s] = code6;
                    nibs[s * 8..(s + 1) * 8].copy_from_slice(&p6);
                    six_wins += 1;
                }
                Fp4ScaleMode::FourOverSix => {
                    let code4 = f32_to_ue4m3_round(amax / 4.0);
                    if code4 != code6 {
                        let (p4, err4) = eval_nvfp4_subblock(vals, wts, code4);
                        if err4 < err6 {
                            scales[s] = code4;
                            nibs[s * 8..(s + 1) * 8].copy_from_slice(&p4);
                            four_wins += 1;
                            continue;
                        }
                    }
                    scales[s] = code6;
                    nibs[s * 8..(s + 1) * 8].copy_from_slice(&p6);
                    six_wins += 1;
                }
            }
        }
        out.extend_from_slice(&scales);
        out.extend_from_slice(&nibs);
    }
    Ok((four_wins, six_wins))
}

/// Encode one row (`cols % 32 == 0`) into GGML/DUBU `MXFP4` (17 bytes per 32 elements).
pub fn quantize_mxfp4_row(
    row: &[f32],
    importance: Option<&[f32]>,
    mode: Fp4ScaleMode,
    out: &mut Vec<u8>,
) -> Result<(usize, usize)> {
    let cols = row.len();
    if !cols.is_multiple_of(32) {
        bail!("MXFP4 row width {cols} must be a multiple of 32");
    }
    if let Some(imp) = importance
        && imp.len() != cols
    {
        bail!("MXFP4 importance len {} != row width {cols}", imp.len());
    }
    let blocks = cols / 32;
    out.clear();
    out.reserve(blocks * 17);
    let mut four_wins = 0usize;
    let mut six_wins = 0usize;

    for b in 0..blocks {
        let start = b * 32;
        let vals = &row[start..start + 32];
        let wts = importance.map(|imp| &imp[start..start + 32]);
        let amax = vals.iter().fold(0.0f32, |m, &v| m.max(v.abs()));
        if amax == 0.0 || !amax.is_finite() {
            out.push(0);
            out.extend_from_slice(&[0u8; 16]);
            six_wins += 1;
            continue;
        }
        // Standard OCP MXFP4 ceil exponent maps amax <= 6 * 2^(e-127) without clipping.
        let ceil_exp = ((amax / 6.0).log2().ceil() as i32 + 127).clamp(0, 254) as u8;
        let (p_best_init, mut err_best) = eval_mxfp4_block(vals, wts, ceil_exp);
        let mut code_best = ceil_exp;
        let mut packed_best = p_best_init;
        let mut picked_four = false;

        if mode == Fp4ScaleMode::FourOverSix {
            // Test Four-Over-Six (`amax / 4.0`) and adjacent power-of-two E8M0 candidates
            // (allows slight outlier clipping when it reduces block MSE).
            let exp4 = f32_to_e8m0_round(amax / 4.0);
            let candidates = [
                exp4,
                ceil_exp.saturating_sub(1),
                ceil_exp.saturating_add(1).min(254),
            ];
            let mut seen = [ceil_exp, 255, 255, 255];
            let mut n_seen = 1usize;
            for cand in candidates {
                if seen[..n_seen].contains(&cand) {
                    continue;
                }
                seen[n_seen] = cand;
                n_seen += 1;
                let (pc, errc) = eval_mxfp4_block(vals, wts, cand);
                if errc < err_best {
                    err_best = errc;
                    code_best = cand;
                    packed_best = pc;
                    picked_four = cand == exp4 || cand < ceil_exp;
                }
            }
        }
        if picked_four {
            four_wins += 1;
        } else {
            six_wins += 1;
        }
        out.push(code_best);
        out.extend_from_slice(&packed_best);
    }
    Ok((four_wins, six_wins))
}

/// Deterministic Rademacher sign pattern (`±1.0`) for MR-GPTQ block Hadamard rotation.
#[inline]
pub fn rademacher_sign(idx: usize, seed: u64) -> f32 {
    let mut x = (idx as u64).wrapping_mul(0x9E37_79B9_7F4A_7C15) ^ seed;
    x ^= x >> 30;
    x = x.wrapping_mul(0xBF58_476D_1CE4_E5B9);
    x ^= x >> 27;
    x = x.wrapping_mul(0x94D0_49BB_1331_11EB);
    x ^= x >> 31;
    if (x & 1) == 0 { 1.0 } else { -1.0 }
}

/// In-place normalized Fast Walsh-Hadamard Transform (`block_size` must be a power of 2).
pub fn fwht_block_inplace(buf: &mut [f32]) {
    let n = buf.len();
    debug_assert!(n.is_power_of_two());
    let mut h = 1usize;
    while h < n {
        for chunk in buf.chunks_exact_mut(h * 2) {
            for j in 0..h {
                let a = chunk[j];
                let b = chunk[j + h];
                chunk[j] = a + b;
                chunk[j + h] = a - b;
            }
        }
        h <<= 1;
    }
    let inv_sqrt = 1.0 / (n as f32).sqrt();
    for v in buf.iter_mut() {
        *v *= inv_sqrt;
    }
}

/// Apply MR-GPTQ randomized block-Hadamard rotation (`diag(s) * H_32`) to a row in place.
/// Applying the same transform to activations at inference preserves exact dot products.
pub fn mr_gptq_rotate_row_inplace(row: &mut [f32], block_size: usize, seed: u64) -> Result<()> {
    if !block_size.is_power_of_two() || block_size == 0 || !row.len().is_multiple_of(block_size) {
        bail!(
            "MR-GPTQ block_size {block_size} must be a non-zero power of 2 dividing {}",
            row.len()
        );
    }
    for (i, v) in row.iter_mut().enumerate() {
        *v *= rademacher_sign(i, seed);
    }
    for block in row.chunks_exact_mut(block_size) {
        fwht_block_inplace(block);
    }
    Ok(())
}

/// Invert [`mr_gptq_rotate_row_inplace`] (`H_32` is symmetric orthogonal, then `diag(s)`).
pub fn mr_gptq_unrotate_row_inplace(row: &mut [f32], block_size: usize, seed: u64) -> Result<()> {
    if !block_size.is_power_of_two() || block_size == 0 || !row.len().is_multiple_of(block_size) {
        bail!(
            "MR-GPTQ block_size {block_size} must be a non-zero power of 2 dividing {}",
            row.len()
        );
    }
    for block in row.chunks_exact_mut(block_size) {
        fwht_block_inplace(block);
    }
    for (i, v) in row.iter_mut().enumerate() {
        *v *= rademacher_sign(i, seed);
    }
    Ok(())
}

/// Encode a row into `MXFP4` using **MR-GPTQ** (`arXiv:2509.23202`): randomized block-Hadamard
/// rotation (`block_size = 32`), optional damped Cholesky error feedback from a 32×32 Hessian
/// proxy (`h_blocks`), and **Four Over Six** (`arXiv:2512.02010`) E8M0 scale selection.
///
/// The caller must apply the matching [`mr_gptq_rotate_row_inplace`] transform to input
/// activations when consuming rotated weights.
pub fn quantize_mxfp4_mr_gptq_row(
    row: &[f32],
    importance: Option<&[f32]>,
    h_blocks: Option<&[[f32; 32 * 32]]>,
    seed: u64,
    mode: Fp4ScaleMode,
    out: &mut Vec<u8>,
) -> Result<(usize, usize)> {
    let cols = row.len();
    if !cols.is_multiple_of(32) {
        bail!("MR-GPTQ MXFP4 row width {cols} must be a multiple of 32");
    }
    let mut rotated = row.to_vec();
    mr_gptq_rotate_row_inplace(&mut rotated, 32, seed)?;

    // Optional per-block diagonal/full Hessian feedback inside each 32-column MXFP4 group.
    if let Some(h_list) = h_blocks {
        let n_blocks = cols / 32;
        if h_list.len() != n_blocks {
            bail!(
                "MR-GPTQ h_blocks len {} != expected {n_blocks}",
                h_list.len()
            );
        }
        for b in 0..n_blocks {
            let block = &mut rotated[b * 32..(b + 1) * 32];
            let h = &h_list[b];
            // Dampen diagonal for stability, then perform single-pass GPTQ residual feedback
            // using the selected block E8M0 scale.
            let amax = block.iter().fold(0.0f32, |m, &v| m.max(v.abs()));
            if amax == 0.0 || !amax.is_finite() {
                continue;
            }
            let e8m0 = match mode {
                Fp4ScaleMode::MaxAbsSix => {
                    ((amax / 6.0).log2().ceil() as i32 + 127).clamp(0, 254) as u8
                }
                Fp4ScaleMode::FourOverSix => {
                    let c6 = ((amax / 6.0).log2().ceil() as i32 + 127).clamp(0, 254) as u8;
                    let c4 = f32_to_e8m0_round(amax / 4.0);
                    let wts = importance.map(|imp| &imp[b * 32..(b + 1) * 32]);
                    let (_, e6) = eval_mxfp4_block(block, wts, c6);
                    let (_, e4) = eval_mxfp4_block(block, wts, c4);
                    if e4 < e6 { c4 } else { c6 }
                }
            };
            let d = e8m0_to_f32_half(e8m0);
            if d <= 0.0 {
                continue;
            }
            let mean_diag: f32 = (0..32).map(|i| h[i * 32 + i].max(0.0)).sum::<f32>() / 32.0;
            let damp = (0.01 * mean_diag).max(1e-6);
            let mut work = [0f32; 32];
            work.copy_from_slice(block);
            let mut tmp_q = [0f32; 32];
            for j in 0..32 {
                let nib = nearest_fp4_nibble(work[j] / d);
                let q = KVALUES_FP4[nib as usize] * d;
                tmp_q[j] = q;
                let h_jj = h[j * 32 + j].max(0.0) + damp;
                let err = (work[j] - q) / h_jj;
                for k in (j + 1)..32 {
                    work[k] -= err * h[j * 32 + k];
                }
            }
            // Write back GPTQ-compensated targets only if total unrotated MSE improves.
            let mut raw_mse = 0.0f64;
            let mut gptq_mse = 0.0f64;
            for j in 0..32 {
                let q_raw = KVALUES_FP4[nearest_fp4_nibble(block[j] / d) as usize] * d;
                let dr = (block[j] - q_raw) as f64;
                let dg = (block[j] - tmp_q[j]) as f64;
                let wj = importance.map_or(1.0f64, |imp| imp[b * 32 + j].max(0.0) as f64);
                raw_mse += wj * dr * dr;
                gptq_mse += wj * dg * dg;
            }
            if gptq_mse <= raw_mse {
                block.copy_from_slice(&tmp_q);
            }
        }
    }

    quantize_mxfp4_row(&rotated, importance, mode, out)
}

/// Measure reconstruction quality (`mse`, `psnr_db`, `sqnr_db`, `max_abs_err`) of encoded FP4
/// bytes against reference `f32` values using `dubu_core`'s exact decoders.
pub fn measure_fp4_stats(
    reference: &[f32],
    encoded: &[u8],
    dtype: DType,
    four_wins: usize,
    six_wins: usize,
) -> Result<Fp4QuantStats> {
    let mut decoded = vec![0.0f32; reference.len()];
    match dtype {
        DType::MXFP4 | DType::NVFP4 => dequantize_row(dtype, encoded, &mut decoded)?,
        other => bail!("measure_fp4_stats expects MXFP4 or NVFP4, got {other:?}"),
    }
    let mut err_sq = 0.0f64;
    let mut sig_sq = 0.0f64;
    let mut peak = 0.0f64;
    let mut max_abs = 0.0f32;
    for (&r, &q) in reference.iter().zip(decoded.iter()) {
        let e = (r - q) as f64;
        err_sq += e * e;
        sig_sq += (r as f64) * (r as f64);
        peak = peak.max(r.abs() as f64);
        max_abs = max_abs.max((r - q).abs());
    }
    let mse = err_sq / reference.len().max(1) as f64;
    let psnr_db = if mse > 0.0 && peak > 0.0 {
        10.0 * ((peak * peak) / mse).log10()
    } else {
        f64::INFINITY
    };
    let sqnr_db = if err_sq > 0.0 && sig_sq > 0.0 {
        10.0 * (sig_sq / err_sq).log10()
    } else {
        f64::INFINITY
    };
    let block_size = if dtype == DType::NVFP4 { 16 } else { 32 };
    Ok(Fp4QuantStats {
        blocks_total: reference.len() / block_size,
        four_selected_blocks: four_wins,
        six_selected_blocks: six_wins,
        mse,
        psnr_db,
        sqnr_db,
        max_abs_err: max_abs,
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    fn pseudo_normal_vec(len: usize, seed: u64, outlier_stride: Option<usize>) -> Vec<f32> {
        let mut s = seed;
        let mut next_u = || {
            s = s
                .wrapping_mul(6364136223846793005)
                .wrapping_add(1442695040888963407);
            ((s >> 40) as f32) / ((1u32 << 24) as f32)
        };
        let mut out = Vec::with_capacity(len);
        for i in 0..len {
            // Irwin-Hall approximate Gaussian centered at 0.
            let g = next_u() + next_u() + next_u() + next_u() - 2.0;
            let v = if outlier_stride.is_some_and(|st| i % st == 0) {
                g * 12.0
            } else {
                g
            };
            out.push(v);
        }
        out
    }

    #[test]
    fn nvfp4_roundtrip_and_four_over_six_beats_max_abs() {
        let row = pseudo_normal_vec(4096, 0x1234_5678, Some(37));
        let mut buf_rtn = Vec::new();
        let (f6, s6) =
            quantize_nvfp4_row(&row, None, Fp4ScaleMode::MaxAbsSix, &mut buf_rtn).unwrap();
        let st_rtn = measure_fp4_stats(&row, &buf_rtn, DType::NVFP4, f6, s6).unwrap();

        let mut buf_46 = Vec::new();
        let (f46, s46) =
            quantize_nvfp4_row(&row, None, Fp4ScaleMode::FourOverSix, &mut buf_46).unwrap();
        let st_46 = measure_fp4_stats(&row, &buf_46, DType::NVFP4, f46, s46).unwrap();

        assert_eq!(buf_rtn.len(), (4096 / 64) * 36);
        assert_eq!(buf_46.len(), buf_rtn.len());
        assert!(f46 > 0, "expected Four Over Six to win on some sub-blocks");
        assert!(
            st_46.mse <= st_rtn.mse + 1e-12,
            "4/6 MSE {} worse than RTN MSE {}",
            st_46.mse,
            st_rtn.mse
        );
        assert!(st_46.sqnr_db >= st_rtn.sqnr_db - 1e-9);
    }

    #[test]
    fn mxfp4_roundtrip_and_four_over_six_beats_max_abs() {
        let row = pseudo_normal_vec(4096, 0xDEAD_BEEF, Some(31));
        let mut buf_rtn = Vec::new();
        let (f6, s6) =
            quantize_mxfp4_row(&row, None, Fp4ScaleMode::MaxAbsSix, &mut buf_rtn).unwrap();
        let st_rtn = measure_fp4_stats(&row, &buf_rtn, DType::MXFP4, f6, s6).unwrap();

        let mut buf_46 = Vec::new();
        let (f46, s46) =
            quantize_mxfp4_row(&row, None, Fp4ScaleMode::FourOverSix, &mut buf_46).unwrap();
        let st_46 = measure_fp4_stats(&row, &buf_46, DType::MXFP4, f46, s46).unwrap();

        assert_eq!(buf_rtn.len(), (4096 / 32) * 17);
        assert_eq!(buf_46.len(), buf_rtn.len());
        assert!(
            f46 > 0,
            "expected Four Over Six to win on some MXFP4 blocks"
        );
        assert!(
            st_46.mse < st_rtn.mse,
            "4/6 MXFP4 MSE {} did not improve over RTN MSE {}",
            st_46.mse,
            st_rtn.mse
        );
    }

    #[test]
    fn mr_gptq_rotation_is_exact_involution_and_reduces_outlier_mse() {
        let orig = pseudo_normal_vec(2048, 0xCAFE_BABE, Some(32));
        let mut rt = orig.clone();
        mr_gptq_rotate_row_inplace(&mut rt, 32, 42).unwrap();
        mr_gptq_unrotate_row_inplace(&mut rt, 32, 42).unwrap();
        for (&a, &b) in orig.iter().zip(rt.iter()) {
            assert!((a - b).abs() < 1e-5, "FWHT roundtrip mismatch: {a} vs {b}");
        }

        let mut raw_enc = Vec::new();
        quantize_mxfp4_row(&orig, None, Fp4ScaleMode::MaxAbsSix, &mut raw_enc).unwrap();
        let st_raw = measure_fp4_stats(&orig, &raw_enc, DType::MXFP4, 0, 0).unwrap();

        let mut mr_enc = Vec::new();
        let (f_mr, s_mr) = quantize_mxfp4_mr_gptq_row(
            &orig,
            None,
            None,
            42,
            Fp4ScaleMode::FourOverSix,
            &mut mr_enc,
        )
        .unwrap();
        let mut rotated_ref = orig.clone();
        mr_gptq_rotate_row_inplace(&mut rotated_ref, 32, 42).unwrap();
        let st_mr = measure_fp4_stats(&rotated_ref, &mr_enc, DType::MXFP4, f_mr, s_mr).unwrap();

        assert!(
            st_mr.sqnr_db > st_raw.sqnr_db,
            "MR-GPTQ SQNR {:.2} dB should beat naive RTN {:.2} dB on outlier weights",
            st_mr.sqnr_db,
            st_raw.sqnr_db
        );
    }

    #[test]
    fn ue4m3_and_e8m0_edge_cases() {
        assert_eq!(f32_to_ue4m3_round(0.0), 0);
        assert_eq!(f32_to_ue4m3_round(-1.0), 0);
        assert_eq!(f32_to_ue4m3_round(f32::NAN), 0);
        assert_eq!(f32_to_ue4m3_round(1000.0), 0x7E);
        assert_eq!(f32_to_ue4m3_round(0.015), 0x08);
        assert_eq!(f32_to_e8m0_round(1.0), 127);
        assert_eq!(f32_to_e8m0_round(2.0), 128);
        assert_eq!(f32_to_e8m0_round(0.5), 126);
        assert_eq!(f32_to_e8m0_round(0.0), 0);
    }

    #[test]
    fn fp4_dtypes_align_with_builtin_quant_codec_registry() {
        use dubu_core::core::{QuantFormatTier, builtin_quant_codecs};

        let registry = builtin_quant_codecs();
        for (codec_name, dtype) in [("mxfp4", DType::MXFP4), ("nvfp4", DType::NVFP4)] {
            let codec = registry
                .get(codec_name)
                .unwrap_or_else(|| panic!("missing builtin codec '{codec_name}'"));
            assert_eq!(dtype.quant_tier(), QuantFormatTier::Experimental);
            assert_eq!(codec.tier, dtype.quant_tier());
            assert_eq!(codec.block_size, dtype.block_size());
            assert!(
                (codec.bits_per_weight - dtype.bits_per_weight() as f32).abs() < 1e-6,
                "{codec_name} bpw mismatch: registry={} vs dtype={}",
                codec.bits_per_weight,
                dtype.bits_per_weight()
            );
            assert!(!codec.media_compatible);
        }
    }
}
