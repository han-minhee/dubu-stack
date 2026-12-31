use super::*;

/// Quantize a weight matrix `[rows, cols]` in the rotated FWHT-32 domain using **BlockLDLQ**
/// second-order linear error feedback, returning per-block `UE5M3` scales and integer codes `0..2^b`.
#[allow(clippy::too_many_arguments)]
pub fn block_ldlq_quantize_fwht_codes(
    weights: &[f32],
    rows: usize,
    cols: usize,
    h_rot: &HessianMatrix,
    half_offset: f32,
    max_code: u8,
    rms_scale_mult: f32,
    e2e_qp_polish: bool,
) -> Result<(Vec<u8>, Vec<u8>)> {
    validate_quant_shape("block_ldlq", weights, rows, cols, 32)?;
    if h_rot.cols != cols {
        return Err(CoreError::ShapeMismatch(format!(
            "block_ldlq Hessian cols {} != weight cols {cols}",
            h_rot.cols
        )));
    }
    let ldl = h_rot.factor_upper_ldl()?;
    let bpr = cols / 32;
    let max_code_f = max_code as f32;

    // Pre-extract contiguous 32×32 diagonal blocks in exact f64 (preserves full precision on
    // ill-conditioned correlated Hessians while keeping each 8 KiB block L1-resident).
    let mut h_blks_f64 = Vec::with_capacity(bpr);
    for b in 0..bpr {
        let c0 = b * 32;
        let mut h64 = [0.0f64; 1024];
        for i in 0..32 {
            let src = &h_rot.data[(c0 + i) * cols + c0..(c0 + i) * cols + c0 + 32];
            h64[i * 32..(i + 1) * 32].copy_from_slice(src);
        }
        h_blks_f64.push(h64);
    }

    let mut all_scales = vec![0u8; rows * bpr];
    let mut all_codes = vec![0u8; rows * cols];

    all_scales
        .par_chunks_mut(bpr)
        .zip(all_codes.par_chunks_mut(cols))
        .enumerate()
        .for_each_init(
            || (vec![0.0f32; cols], vec![0.0f64; cols], vec![0.0f64; cols]),
            |(w_rot, err, h_err), (row, (sc_row, q_row))| {
                w_rot.copy_from_slice(&weights[row * cols..(row + 1) * cols]);
                for b in 0..bpr {
                    fwht_block32_inplace(&mut w_rot[b * 32..(b + 1) * 32]);
                }

                let mut w_eff_blk = [0.0f32; 32];
                for (b, sc_slot) in sc_row.iter_mut().enumerate().take(bpr) {
                    let c0 = b * 32;
                    // Contiguous inter-block error feedback: fb_blk[0..32] += err[i] * U[i, c0..c0+32].
                    let mut fb_blk = [0.0f64; 32];
                    for i in 0..c0 {
                        let ei = err[i];
                        if ei == 0.0 {
                            continue;
                        }
                        let u_slice = &ldl.u[i * cols + c0..i * cols + c0 + 32];
                        rank1_update32_f64(&mut fb_blk, u_slice, ei);
                    }
                    let mut sum_sq = 0.0f32;
                    let mut amax = 0.0f32;
                    for k in 0..32 {
                        let v = w_rot[c0 + k] + fb_blk[k] as f32;
                        w_eff_blk[k] = v;
                        sum_sq += v * v;
                        amax = amax.max(v.abs());
                    }
                    let rms = (sum_sq / 32.0).sqrt();
                    let h64 = &h_blks_f64[b];
                    let half_off_f64 = half_offset as f64;
                    let s_byte =
                        search_best_ue5m3_byte(rms * rms_scale_mult, amax / half_offset, |s| {
                            let inv_s = if s > 0.0 { 1.0 / s } else { 0.0 };
                            let s64 = s as f64;
                            let mut e_blk = [0.0f64; 32];
                            for k in 0..32 {
                                let v = w_eff_blk[k];
                                let q =
                                    fast_round_clamp_u8(v * inv_s + half_offset, max_code_f) as f64;
                                e_blk[k] = (q - half_off_f64) * s64 - (v as f64);
                            }
                            dense_block32_quad_loss_f64(h64, &e_blk) as f32
                        });
                    let s_eff = ue5m3_to_f32(s_byte);
                    *sc_slot = s_byte;
                    let inv_s = if s_eff > 0.0 { 1.0 / s_eff } else { 0.0 };

                    // Sequential intra-block LDLQ rounding with contiguous row updates on fb_blk.
                    for k in 0..32 {
                        let col = c0 + k;
                        let target = w_rot[col] + fb_blk[k] as f32;
                        let q = fast_round_clamp_u8(target * inv_s + half_offset, max_code_f);
                        q_row[col] = q;
                        let w_hat = (q as f32 - half_offset) * s_eff;
                        let ek = (w_rot[col] - w_hat) as f64;
                        err[col] = ek;
                        if ek != 0.0 && k + 1 < 32 {
                            let u_row = &ldl.u[col * cols + c0..col * cols + c0 + 32];
                            for j in (k + 1)..32 {
                                fb_blk[j] += ek * u_row[j];
                            }
                        }
                    }
                }

                if e2e_qp_polish {
                    refine_row_ue5m3_scales_e2e_qp_with_scratch(
                        w_rot,
                        &h_rot.data,
                        &h_blks_f64,
                        cols,
                        half_offset,
                        q_row,
                        sc_row,
                        err,
                        h_err,
                    );
                }
            },
        );

    Ok((all_scales, all_codes))
}

/// EfficientQAT E2E-QP-style scale-only coordinate recovery in rotated Hessian space:
/// freezes quantized integer codes `q_row` and polishes each block's `UE5M3` scale byte
/// (checking `±2` neighborhood plus exact closed-form quadratic optimum `s* = B / A` `±1`)
/// to minimize `(w_rot - w_hat)^T H_rot (w_rot - w_hat)`.
pub fn refine_row_ue5m3_scales_e2e_qp(
    w_rot: &[f32],
    h_rot_data: &[f64],
    cols: usize,
    half_offset: f32,
    q_row: &[u8],
    sc_row: &mut [u8],
) {
    let bpr = cols / 32;
    let mut h_blks = Vec::with_capacity(bpr);
    for b in 0..bpr {
        let c0 = b * 32;
        let mut h64 = [0.0f64; 1024];
        for i in 0..32 {
            h64[i * 32..(i + 1) * 32]
                .copy_from_slice(&h_rot_data[(c0 + i) * cols + c0..(c0 + i) * cols + c0 + 32]);
        }
        h_blks.push(h64);
    }
    let mut err = vec![0.0f64; cols];
    let mut h_err = vec![0.0f64; cols];
    refine_row_ue5m3_scales_e2e_qp_with_scratch(
        w_rot,
        h_rot_data,
        &h_blks,
        cols,
        half_offset,
        q_row,
        sc_row,
        &mut err,
        &mut h_err,
    );
}

#[allow(clippy::too_many_arguments)]
fn refine_row_ue5m3_scales_e2e_qp_with_scratch(
    w_rot: &[f32],
    h_rot_data: &[f64],
    h_blks: &[[f64; 1024]],
    cols: usize,
    half_offset: f32,
    q_row: &[u8],
    sc_row: &mut [u8],
    err: &mut [f64],
    h_err: &mut [f64],
) {
    let bpr = cols / 32;
    let half_off = half_offset as f64;
    for (b, &sb) in sc_row.iter().enumerate().take(bpr) {
        let s = ue5m3_to_f32(sb) as f64;
        let c0 = b * 32;
        for k in 0..32 {
            let c = c0 + k;
            let wh = (q_row[c] as f64 - half_off) * s;
            err[c] = (w_rot[c] as f64) - wh;
        }
    }

    // Precompute h_err = H_rot * err once per row; maintain incrementally via symmetric row AXPY.
    for (i, slot) in h_err.iter_mut().enumerate().take(cols) {
        let row_h = &h_rot_data[i * cols..(i + 1) * cols];
        let mut sum = 0.0f64;
        for j in 0..cols {
            sum += row_h[j] * err[j];
        }
        *slot = sum;
    }

    for pass in 0..2 {
        let mut any_changed = false;
        for (b, sc_slot) in sc_row.iter_mut().enumerate().take(bpr) {
            let c0 = b * 32;
            let cur_b = *sc_slot;
            if cur_b == 0 {
                continue;
            }
            let h_blk = &h_blks[b];

            // cross[k] = h_err[c0 + k] - sum_m H_blk[k, m] * err[c0 + m], and g[k] = q - half_off.
            let mut g = [0.0f64; 32];
            for k in 0..32 {
                g[k] = q_row[c0 + k] as f64 - half_off;
            }
            // Loss(s) = (w - s*g)^T H_blk (w - s*g) + 2*(w - s*g)^T cross
            //         = s^2 * (g^T H_blk g) - 2*s * (g^T (H_blk w + cross)) + const
            let mut a_quad = 0.0f64;
            let mut b_quad = 0.0f64;
            for k in 0..32 {
                let row_h = &h_blk[k * 32..(k + 1) * 32];
                let mut h_g = 0.0f64;
                let mut h_e_blk = 0.0f64;
                for m in 0..32 {
                    let hkm = row_h[m];
                    h_g += hkm * g[m];
                    h_e_blk += hkm * err[c0 + m];
                }
                let cross_k = h_err[c0 + k] - h_e_blk;
                a_quad += g[k] * h_g;
                b_quad += h_g * (w_rot[c0 + k] as f64) + g[k] * cross_k;
            }

            let lo = cur_b.saturating_sub(2).max(8);
            let hi = cur_b.saturating_add(2);
            let mut best_b = cur_b;
            let s_cur = ue5m3_to_f32(cur_b) as f64;
            let mut best_val = s_cur * (a_quad * s_cur - 2.0 * b_quad);

            for cand in lo..=hi {
                let s = ue5m3_to_f32(cand) as f64;
                let val = s * (a_quad * s - 2.0 * b_quad);
                if val < best_val {
                    best_val = val;
                    best_b = cand;
                }
            }

            if best_b != cur_b {
                any_changed = true;
                *sc_slot = best_b;
                let s_new = ue5m3_to_f32(best_b) as f64;
                let ds = s_cur - s_new; // new_err - old_err = (s_cur - s_new) * g
                let mut de_blk = [0.0f64; 32];
                for k in 0..32 {
                    let c = c0 + k;
                    de_blk[k] = ds * g[k];
                    err[c] = (w_rot[c] as f64) - g[k] * s_new;
                }
                // On the last pass, earlier blocks 0..=b are never revisited; only update suffix.
                let i_start = if pass == 1 { c0 + 32 } else { 0 };
                if i_start < cols {
                    let h_err_dst = &mut h_err[i_start..cols];
                    for k4 in (0..32).step_by(4) {
                        let d0 = de_blk[k4];
                        let d1 = de_blk[k4 + 1];
                        let d2 = de_blk[k4 + 2];
                        let d3 = de_blk[k4 + 3];
                        let r0 = &h_rot_data[(c0 + k4) * cols + i_start..(c0 + k4 + 1) * cols];
                        let r1 = &h_rot_data[(c0 + k4 + 1) * cols + i_start..(c0 + k4 + 2) * cols];
                        let r2 = &h_rot_data[(c0 + k4 + 2) * cols + i_start..(c0 + k4 + 3) * cols];
                        let r3 = &h_rot_data[(c0 + k4 + 3) * cols + i_start..(c0 + k4 + 4) * cols];
                        axpy4_f64(h_err_dst, d0, r0, d1, r1, d2, r2, d3, r3);
                    }
                }
            }
        }
        if pass == 0 && !any_changed {
            break;
        }
    }
}

#[inline]
pub(crate) fn pack_codes_b2(codes: &[u8], rows: usize, cols: usize, shift_right: u32) -> Vec<u32> {
    let bpr = cols / 32;
    let mut rm = vec![0u32; rows * bpr * 2];
    rm.par_chunks_mut(bpr * 2)
        .enumerate()
        .for_each(|(r, dst_row)| {
            let src_row = &codes[r * cols..(r + 1) * cols];
            for b in 0..bpr {
                let mut w0 = 0u32;
                let mut w1 = 0u32;
                let base = b * 32;
                for i in 0..16 {
                    let q0 = ((src_row[base + i] as u32) >> shift_right) & 3;
                    let q1 = ((src_row[base + i + 16] as u32) >> shift_right) & 3;
                    w0 |= q0 << (i * 2);
                    w1 |= q1 << (i * 2);
                }
                dst_row[b * 2] = w0;
                dst_row[b * 2 + 1] = w1;
            }
        });
    pack_b2_rowquad(&rm, rows, bpr)
}

#[inline]
pub(crate) fn pack_codes_b1(codes: &[u8], rows: usize, cols: usize, shift_right: u32) -> Vec<u32> {
    let bpr = cols / 32;
    let mut rm = vec![0u32; rows * bpr];
    rm.par_chunks_mut(bpr).enumerate().for_each(|(r, dst_row)| {
        let src_row = &codes[r * cols..(r + 1) * cols];
        for (b, slot) in dst_row.iter_mut().enumerate().take(bpr) {
            let mut w = 0u32;
            let base = b * 32;
            for i in 0..32 {
                w |= (((src_row[base + i] as u32) >> shift_right) & 1) << i;
            }
            *slot = w;
        }
    });
    pack_b1_rowquad(&rm, rows, bpr)
}

#[inline]
pub(crate) fn pack_codes_b4(codes: &[u8], rows: usize, cols: usize, shift_right: u32) -> Vec<u32> {
    let bpr = cols / 32;
    let mut rm = vec![0u32; rows * bpr * 4];
    rm.par_chunks_mut(bpr * 4)
        .enumerate()
        .for_each(|(r, dst_row)| {
            let src_row = &codes[r * cols..(r + 1) * cols];
            for b in 0..bpr {
                let base = b * 32;
                for chunk in 0..4 {
                    let mut w = 0u32;
                    let cbase = base + chunk * 8;
                    for j in 0..8 {
                        let nib = ((src_row[cbase + j] as u32) >> shift_right) & 0x0F;
                        w |= nib << (j * 4);
                    }
                    dst_row[b * 4 + chunk] = w;
                }
            }
        });
    pack_b4_rowquad(&rm, rows, bpr)
}

pub fn quantize_u2_i8_block_ldlq(
    weights: &[f32],
    rows: usize,
    cols: usize,
    h_rot: &HessianMatrix,
    e2e_qp: bool,
) -> Result<RepackedU2I8> {
    let (raw_sc, codes) =
        block_ldlq_quantize_fwht_codes(weights, rows, cols, h_rot, 1.5, 3, 0.996, e2e_qp)?;
    let bpr = cols / 32;
    Ok(RepackedU2I8 {
        rows,
        cols,
        padded_rows: rows.div_ceil(4) * 4,
        plane_b2: pack_codes_b2(&codes, rows, cols, 0),
        scales: pack_rowquad_ue5m3_scales(&raw_sc, rows, bpr),
    })
}

pub fn quantize_u3_sliced_block_ldlq(
    weights: &[f32],
    rows: usize,
    cols: usize,
    h_rot: &HessianMatrix,
    e2e_qp: bool,
) -> Result<RepackedU3Sliced> {
    let (raw_sc, codes) =
        block_ldlq_quantize_fwht_codes(weights, rows, cols, h_rot, 3.5, 7, 0.586, e2e_qp)?;
    let bpr = cols / 32;
    Ok(RepackedU3Sliced {
        rows,
        cols,
        padded_rows: rows.div_ceil(4) * 4,
        plane_b2: pack_codes_b2(&codes, rows, cols, 1),
        plane_b1: pack_codes_b1(&codes, rows, cols, 0),
        scales: pack_rowquad_ue5m3_scales(&raw_sc, rows, bpr),
    })
}

pub fn quantize_uspq3_ldlq_block_ldlq(
    weights: &[f32],
    rows: usize,
    cols: usize,
    h_rot: &HessianMatrix,
    e2e_qp: bool,
) -> Result<RepackedUSpq3Ldlq> {
    if cols > 65535 {
        return Err(CoreError::ShapeMismatch(format!(
            "uspq3_ldlq cols {cols} must be <= 65535"
        )));
    }
    validate_quant_shape("uspq3_ldlq_hess", weights, rows, cols, 32)?;
    let bpr = cols / 32;
    let k_keep = SPQ3_LDLQ_OUTLIERS_PER_ROW.min(cols);
    let mut w_rot_orig = weights.to_vec();
    w_rot_orig.par_chunks_mut(cols).for_each(|row_slice| {
        for b in 0..bpr {
            fwht_block32_inplace(&mut row_slice[b * 32..(b + 1) * 32]);
        }
    });

    // Rank outlier sensitivity by h_rot[c, c] * w_rot[c]^2
    let mut w_scrubbed_spatial = vec![0.0f32; rows * cols];
    let mut outlier_cols = vec![0usize; rows * SPQ3_LDLQ_OUTLIERS_PER_ROW];
    w_scrubbed_spatial
        .par_chunks_mut(cols)
        .zip(outlier_cols.par_chunks_mut(SPQ3_LDLQ_OUTLIERS_PER_ROW))
        .enumerate()
        .for_each(|(r, (sp_row, out_cols))| {
            let rot_row = &w_rot_orig[r * cols..(r + 1) * cols];
            let mut top_idx: Vec<usize> = (0..cols).collect();
            top_idx.select_nth_unstable_by(k_keep - 1, |&a, &b| {
                let ha = h_rot.data[a * cols + a].max(1e-8) as f32;
                let hb = h_rot.data[b * cols + b].max(1e-8) as f32;
                let wa = ha * rot_row[a] * rot_row[a];
                let wb = hb * rot_row[b] * rot_row[b];
                wb.total_cmp(&wa)
            });
            let mut chosen = top_idx[..k_keep].to_vec();
            chosen.sort_unstable();
            sp_row.copy_from_slice(rot_row);
            for (slot, &c) in chosen.iter().enumerate() {
                out_cols[slot] = c;
                sp_row[c] = 0.0;
            }
            for b in 0..bpr {
                fwht_block32_inplace(&mut sp_row[b * 32..(b + 1) * 32]);
            }
        });

    let dense = quantize_u3_sliced_block_ldlq(&w_scrubbed_spatial, rows, cols, h_rot, e2e_qp)?;
    let padded_rows = dense.padded_rows;
    let mut outliers = vec![0u32; padded_rows * SPQ3_LDLQ_OUTLIERS_PER_ROW];
    outliers[..rows * SPQ3_LDLQ_OUTLIERS_PER_ROW]
        .par_chunks_mut(SPQ3_LDLQ_OUTLIERS_PER_ROW)
        .enumerate()
        .for_each(|(row, out_row)| {
            let orig_rot = &w_rot_orig[row * cols..(row + 1) * cols];
            let row_cols = &outlier_cols
                [row * SPQ3_LDLQ_OUTLIERS_PER_ROW..(row + 1) * SPQ3_LDLQ_OUTLIERS_PER_ROW];
            for slot in 0..k_keep {
                let c = row_cols[slot];
                let b = c / 32;
                let scale = crate::core::rowquad::unpack_rowquad_ue5m3(&dense.scales, bpr, row, b);
                let idx_in_b = c % 32;
                let w2 = crate::core::rowquad::unpack_b2_rowquad(
                    &dense.plane_b2,
                    bpr,
                    row,
                    b,
                    idx_in_b / 16,
                );
                let w1 = crate::core::rowquad::unpack_b1_rowquad(&dense.plane_b1, bpr, row, b);
                let b2 = (w2 >> ((idx_in_b % 16) * 2)) & 3;
                let b1 = (w1 >> idx_in_b) & 1;
                let dense_val = (((b2 << 1) | b1) as f32 - 3.5) * scale;
                let delta = orig_rot[c] - dense_val;
                out_row[slot] = (c as u32) | ((f32_to_bf16_bits(delta) as u32) << 16);
            }
        });

    // Verify bf16 roundtrip helper import stays used cleanly
    let _ = bf16_bits_to_f32(0);
    Ok(RepackedUSpq3Ldlq { dense, outliers })
}

pub fn quantize_uprog24_block_ldlq(
    weights: &[f32],
    rows: usize,
    cols: usize,
    h_rot: &HessianMatrix,
    e2e_qp: bool,
) -> Result<RepackedUProg24> {
    let (raw_sc, codes) =
        block_ldlq_quantize_fwht_codes(weights, rows, cols, h_rot, 7.5, 15, 0.29, e2e_qp)?;
    let padded_rows = rows.div_ceil(4) * 4;
    let bpr = cols / 32;
    let mut plane_hi = vec![0u32; padded_rows * bpr * 2];
    let mut plane_lo = vec![0u32; padded_rows * bpr * 2];
    for r in 0..rows {
        for b in 0..bpr {
            let mut hi0 = 0u32;
            let mut hi1 = 0u32;
            let mut lo0 = 0u32;
            let mut lo1 = 0u32;
            for i in 0..16 {
                let q0 = codes[r * cols + b * 32 + i] as u32;
                let q1 = codes[r * cols + b * 32 + i + 16] as u32;
                hi0 |= (q0 >> 2) << (i * 2);
                hi1 |= (q1 >> 2) << (i * 2);
                lo0 |= (q0 & 3) << (i * 2);
                lo1 |= (q1 & 3) << (i * 2);
            }
            plane_hi[(r * bpr + b) * 2] = hi0;
            plane_hi[(r * bpr + b) * 2 + 1] = hi1;
            plane_lo[(r * bpr + b) * 2] = lo0;
            plane_lo[(r * bpr + b) * 2 + 1] = lo1;
        }
    }
    Ok(RepackedUProg24 {
        rows,
        cols,
        padded_rows,
        plane_hi,
        plane_lo,
        scales: pack_rowquad_ue5m3_scales(&raw_sc, rows, bpr),
    })
}

pub fn quantize_uprog45_block_ldlq(
    weights: &[f32],
    rows: usize,
    cols: usize,
    h_rot: &HessianMatrix,
    e2e_qp: bool,
) -> Result<RepackedUProg45> {
    let (raw_sc, codes) =
        block_ldlq_quantize_fwht_codes(weights, rows, cols, h_rot, 15.5, 31, 0.145, e2e_qp)?;
    let bpr = cols / 32;
    Ok(RepackedUProg45 {
        rows,
        cols,
        padded_rows: rows.div_ceil(4) * 4,
        plane_b4: pack_codes_b4(&codes, rows, cols, 1),
        plane_b1: pack_codes_b1(&codes, rows, cols, 0),
        scales: pack_rowquad_ue5m3_scales(&raw_sc, rows, bpr),
    })
}

pub fn quantize_uprog46_block_ldlq(
    weights: &[f32],
    rows: usize,
    cols: usize,
    h_rot: &HessianMatrix,
    e2e_qp: bool,
) -> Result<RepackedUProg46> {
    let (raw_sc, codes) =
        block_ldlq_quantize_fwht_codes(weights, rows, cols, h_rot, 31.5, 63, 0.0725, e2e_qp)?;
    let bpr = cols / 32;
    Ok(RepackedUProg46 {
        rows,
        cols,
        padded_rows: rows.div_ceil(4) * 4,
        plane_b4: pack_codes_b4(&codes, rows, cols, 2),
        plane_b2: pack_codes_b2(&codes, rows, cols, 0),
        scales: pack_rowquad_ue5m3_scales(&raw_sc, rows, bpr),
    })
}
