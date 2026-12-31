use super::*;

pub(crate) fn block32_diag_blocks(diag: &[f32]) -> Vec<DiagBlock32> {
    let bpr = diag.len() / 32;
    (0..bpr)
        .into_par_iter()
        .map(|b| {
            let mut d_scaled_f64 = [0.0f64; 32];
            let mut d_scaled_f32 = [0.0f32; 32];
            let mut d_fwht = [0.0f64; 32];
            let mut d_mean = 0.0f64;
            for k in 0..32 {
                let dk = (diag[b * 32 + k] as f64).max(1e-6);
                let ds = dk * (1.0 / 32.0);
                d_scaled_f64[k] = ds;
                d_scaled_f32[k] = ds as f32;
                d_fwht[k] = ds;
                d_mean += ds;
            }
            fwht32_unscaled_f64(&mut d_fwht);
            let mut h_blk = [0.0f64; 1024];
            for i in 0..32 {
                for j in 0..32 {
                    h_blk[i * 32 + j] = d_fwht[i ^ j];
                }
            }
            let (u_blk, ldl_ok) = factor_upper_ldl_32(&h_blk);
            DiagBlock32 {
                d_scaled_f64,
                d_scaled_f32,
                d_mean,
                h_blk,
                u_blk,
                ldl_ok,
            }
        })
        .collect()
}

/// Fast `O(cols)`-memory BlockLDLQ + E2E-QP quantizer when only a diagonal imatrix variance
/// vector is available (`H_32 diag(d) H_32^T` is strictly 32×32 block-diagonal).
#[allow(clippy::too_many_arguments)]
pub fn block32_diag_ldlq_quantize_fwht_codes(
    weights: &[f32],
    rows: usize,
    cols: usize,
    diag_opt: Option<&[f32]>,
    half_offset: f32,
    max_code: u8,
    rms_scale_mult: f32,
    e2e_qp_polish: bool,
) -> Result<(Vec<u8>, Vec<u8>)> {
    validate_quant_shape("block32_diag_ldlq", weights, rows, cols, 32)?;
    if let Some(d) = diag_opt
        && d.len() != cols
    {
        return Err(CoreError::ShapeMismatch(format!(
            "block32_diag_ldlq diag len {} != cols {cols}",
            d.len()
        )));
    }
    let bpr = cols / 32;
    let max_code_f = max_code as f32;
    let half_off_f64 = half_offset as f64;
    let blocks = diag_opt.map(block32_diag_blocks);

    let mut all_scales = vec![0u8; rows * bpr];
    let mut all_codes = vec![0u8; rows * cols];

    all_scales
        .par_chunks_mut(bpr)
        .zip(all_codes.par_chunks_mut(cols))
        .enumerate()
        .for_each(|(row, (sc_row, q_row))| {
            let src_row = &weights[row * cols..(row + 1) * cols];
            let mut blk = [0.0f32; 32];
            for (b, sc_slot) in sc_row.iter_mut().enumerate().take(bpr) {
                let c0 = b * 32;
                blk.copy_from_slice(&src_row[c0..c0 + 32]);
                fwht_block32_inplace(&mut blk);
                let mut sum_sq = 0.0f32;
                let mut amax = 0.0f32;
                for &v in &blk {
                    sum_sq += v * v;
                    amax = amax.max(v.abs());
                }
                let rms = (sum_sq / 32.0).sqrt();

                if let Some(ref blks) = blocks {
                    let db = &blks[b];
                    let cur_b =
                        search_best_ue5m3_byte(rms * rms_scale_mult, amax / half_offset, |s| {
                            let inv_s = if s > 0.0 { 1.0 / s } else { 0.0 };
                            let mut e_blk = [0.0f32; 32];
                            for k in 0..32 {
                                let q =
                                    fast_round_clamp_u8(blk[k] * inv_s + half_offset, max_code_f)
                                        as f32;
                                e_blk[k] = (q - half_offset) * s - blk[k];
                            }
                            diag_block32_loss_only_f32(&e_blk, &db.d_scaled_f32)
                        });
                    let s_eff = ue5m3_to_f32(cur_b);
                    let inv_s = if s_eff > 0.0 { 1.0 / s_eff } else { 0.0 };

                    // Contiguous row-wise intra-block LDLQ feedback.
                    let mut fb = [0.0f64; 32];
                    let mut g = [0.0f64; 32];
                    for k in 0..32 {
                        let target = blk[k] + fb[k] as f32;
                        let q = fast_round_clamp_u8(target * inv_s + half_offset, max_code_f);
                        q_row[c0 + k] = q;
                        let gk = q as f64 - half_off_f64;
                        g[k] = gk;
                        let ek = (blk[k] as f64) - gk * (s_eff as f64);
                        if db.ldl_ok && ek != 0.0 && k + 1 < 32 {
                            let u_row = &db.u_blk[k * 32..(k + 1) * 32];
                            for j in (k + 1)..32 {
                                fb[j] += ek * u_row[j];
                            }
                        }
                    }

                    let mut best_b = cur_b;
                    if e2e_qp_polish && cur_b != 0 {
                        // Exact O(32 log 32) 1D quadratic scale evaluation:
                        // Loss(s) = s^2 * (g^T H g) - 2*s * (g^T H w) + const
                        let mut h_g = [0.0f64; 32];
                        diag_block32_matvec_f64(&g, &db.d_scaled_f64, &mut h_g);
                        let mut a_quad = 0.0f64;
                        let mut b_quad = 0.0f64;
                        for k in 0..32 {
                            a_quad += g[k] * h_g[k];
                            b_quad += h_g[k] * (blk[k] as f64);
                        }
                        let s_cur = s_eff as f64;
                        let mut best_val = s_cur * (a_quad * s_cur - 2.0 * b_quad);
                        let lo = cur_b.saturating_sub(2).max(8);
                        let hi = cur_b.saturating_add(2);
                        for cand in lo..=hi {
                            let sc = ue5m3_to_f32(cand) as f64;
                            let val = sc * (a_quad * sc - 2.0 * b_quad);
                            if val < best_val {
                                best_val = val;
                                best_b = cand;
                            }
                        }
                        if a_quad > 1e-30 && b_quad > 0.0 {
                            let star_b = f32_to_ue5m3((b_quad / a_quad) as f32).max(8);
                            let slo = star_b.saturating_sub(1).max(8);
                            let shi = star_b.saturating_add(1);
                            for cand in slo..=shi {
                                let sc = ue5m3_to_f32(cand) as f64;
                                let val = sc * (a_quad * sc - 2.0 * b_quad);
                                if val < best_val {
                                    best_val = val;
                                    best_b = cand;
                                }
                            }
                        }
                    }
                    *sc_slot = best_b;
                } else {
                    let cur_b =
                        search_best_ue5m3_byte(rms * rms_scale_mult, amax / half_offset, |s| {
                            let inv_s = if s > 0.0 { 1.0 / s } else { 0.0 };
                            let mut e = 0.0f32;
                            for &v in &blk {
                                let q =
                                    fast_round_clamp_u8(v * inv_s + half_offset, max_code_f) as f32;
                                let d = (q - half_offset) * s - v;
                                e += d * d;
                            }
                            e
                        });
                    let s_eff = ue5m3_to_f32(cur_b);
                    let inv_s = if s_eff > 0.0 { 1.0 / s_eff } else { 0.0 };
                    let mut a_quad = 0.0f64;
                    let mut b_quad = 0.0f64;
                    for k in 0..32 {
                        let q = fast_round_clamp_u8(blk[k] * inv_s + half_offset, max_code_f);
                        q_row[c0 + k] = q;
                        let gk = q as f64 - half_off_f64;
                        a_quad += gk * gk;
                        b_quad += gk * (blk[k] as f64);
                    }
                    let mut best_b = cur_b;
                    if e2e_qp_polish && cur_b != 0 {
                        let s_cur = s_eff as f64;
                        let mut best_val = s_cur * (a_quad * s_cur - 2.0 * b_quad);
                        let lo = cur_b.saturating_sub(2).max(8);
                        let hi = cur_b.saturating_add(2);
                        for cand in lo..=hi {
                            let sc = ue5m3_to_f32(cand) as f64;
                            let val = sc * (a_quad * sc - 2.0 * b_quad);
                            if val < best_val {
                                best_val = val;
                                best_b = cand;
                            }
                        }
                        if a_quad > 1e-30 && b_quad > 0.0 {
                            let star_b = f32_to_ue5m3((b_quad / a_quad) as f32).max(8);
                            let slo = star_b.saturating_sub(1).max(8);
                            let shi = star_b.saturating_add(1);
                            for cand in slo..=shi {
                                let sc = ue5m3_to_f32(cand) as f64;
                                let val = sc * (a_quad * sc - 2.0 * b_quad);
                                if val < best_val {
                                    best_val = val;
                                    best_b = cand;
                                }
                            }
                        }
                    }
                    *sc_slot = best_b;
                }
            }
        });

    Ok((all_scales, all_codes))
}

pub fn quantize_u2_i8_block32_diag_ldlq(
    weights: &[f32],
    rows: usize,
    cols: usize,
    diag_opt: Option<&[f32]>,
    e2e_qp: bool,
) -> Result<RepackedU2I8> {
    let (raw_sc, codes) = block32_diag_ldlq_quantize_fwht_codes(
        weights, rows, cols, diag_opt, 1.5, 3, 0.996, e2e_qp,
    )?;
    let bpr = cols / 32;
    Ok(RepackedU2I8 {
        rows,
        cols,
        padded_rows: rows.div_ceil(4) * 4,
        plane_b2: pack_codes_b2(&codes, rows, cols, 0),
        scales: pack_rowquad_ue5m3_scales(&raw_sc, rows, bpr),
    })
}

pub fn quantize_u3_sliced_block32_diag_ldlq(
    weights: &[f32],
    rows: usize,
    cols: usize,
    diag_opt: Option<&[f32]>,
    e2e_qp: bool,
) -> Result<RepackedU3Sliced> {
    let (raw_sc, codes) = block32_diag_ldlq_quantize_fwht_codes(
        weights, rows, cols, diag_opt, 3.5, 7, 0.586, e2e_qp,
    )?;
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

pub fn quantize_uspq3_ldlq_block32_diag_ldlq(
    weights: &[f32],
    rows: usize,
    cols: usize,
    diag_opt: Option<&[f32]>,
    e2e_qp: bool,
) -> Result<RepackedUSpq3Ldlq> {
    if cols > 65535 {
        return Err(CoreError::ShapeMismatch(format!(
            "uspq3_ldlq cols {cols} must be <= 65535"
        )));
    }
    validate_quant_shape("uspq3_ldlq_diag", weights, rows, cols, 32)?;
    let bpr = cols / 32;
    let k_keep = SPQ3_LDLQ_OUTLIERS_PER_ROW.min(cols);
    let mut w_rot_orig = weights.to_vec();
    w_rot_orig.par_chunks_mut(cols).for_each(|row_slice| {
        for b in 0..bpr {
            fwht_block32_inplace(&mut row_slice[b * 32..(b + 1) * 32]);
        }
    });

    // Diagonal importance rotated into each block's diagonal h_rot[b*32..]. Note h_rot[c, c] = avg(d_blk).
    let inv_32 = 1.0f32 / 32.0;
    let blk_mean_d: Vec<f32> = if let Some(d) = diag_opt {
        (0..bpr)
            .map(|b| (d[b * 32..(b + 1) * 32].iter().copied().sum::<f32>() * inv_32).max(1e-8))
            .collect()
    } else {
        vec![1.0f32; bpr]
    };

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
                let wa = blk_mean_d[a / 32] * rot_row[a] * rot_row[a];
                let wb = blk_mean_d[b / 32] * rot_row[b] * rot_row[b];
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

    let dense =
        quantize_u3_sliced_block32_diag_ldlq(&w_scrubbed_spatial, rows, cols, diag_opt, e2e_qp)?;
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

    Ok(RepackedUSpq3Ldlq { dense, outliers })
}

pub fn quantize_uprog24_block32_diag_ldlq(
    weights: &[f32],
    rows: usize,
    cols: usize,
    diag_opt: Option<&[f32]>,
    e2e_qp: bool,
) -> Result<RepackedUProg24> {
    let (raw_sc, codes) = block32_diag_ldlq_quantize_fwht_codes(
        weights, rows, cols, diag_opt, 7.5, 15, 0.29, e2e_qp,
    )?;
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

pub fn quantize_uprog45_block32_diag_ldlq(
    weights: &[f32],
    rows: usize,
    cols: usize,
    diag_opt: Option<&[f32]>,
    e2e_qp: bool,
) -> Result<RepackedUProg45> {
    let (raw_sc, codes) = block32_diag_ldlq_quantize_fwht_codes(
        weights, rows, cols, diag_opt, 15.5, 31, 0.145, e2e_qp,
    )?;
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

pub fn quantize_uprog46_block32_diag_ldlq(
    weights: &[f32],
    rows: usize,
    cols: usize,
    diag_opt: Option<&[f32]>,
    e2e_qp: bool,
) -> Result<RepackedUProg46> {
    let (raw_sc, codes) = block32_diag_ldlq_quantize_fwht_codes(
        weights, rows, cols, diag_opt, 31.5, 63, 0.0725, e2e_qp,
    )?;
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
