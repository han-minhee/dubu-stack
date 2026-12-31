use super::*;

fn pack_uprog24(rows: usize, cols: usize, raw_sc: &[u8], codes: &[u8]) -> RepackedUProg24 {
    let padded_rows = rows.div_ceil(4) * 4;
    let bpr = cols / 32;
    let mut plane_hi = vec![0u32; padded_rows * bpr * 2];
    let mut plane_lo = vec![0u32; padded_rows * bpr * 2];
    plane_hi[..rows * bpr * 2]
        .par_chunks_mut(bpr * 2)
        .zip(plane_lo[..rows * bpr * 2].par_chunks_mut(bpr * 2))
        .enumerate()
        .for_each(|(r, (hi_row, lo_row))| {
            let src_row = &codes[r * cols..(r + 1) * cols];
            for b in 0..bpr {
                let mut hi0 = 0u32;
                let mut hi1 = 0u32;
                let mut lo0 = 0u32;
                let mut lo1 = 0u32;
                let base = b * 32;
                for i in 0..16 {
                    let q0 = src_row[base + i] as u32;
                    let q1 = src_row[base + i + 16] as u32;
                    hi0 |= (q0 >> 2) << (i * 2);
                    hi1 |= (q1 >> 2) << (i * 2);
                    lo0 |= (q0 & 3) << (i * 2);
                    lo1 |= (q1 & 3) << (i * 2);
                }
                hi_row[b * 2] = hi0;
                hi_row[b * 2 + 1] = hi1;
                lo_row[b * 2] = lo0;
                lo_row[b * 2 + 1] = lo1;
            }
        });
    RepackedUProg24 {
        rows,
        cols,
        padded_rows,
        plane_hi,
        plane_lo,
        scales: pack_rowquad_ue5m3_scales(raw_sc, rows, bpr),
    }
}

fn finish_uspq3(
    rows: usize,
    cols: usize,
    w_rot_orig: &[f32],
    outlier_cols: &[usize],
    dense: RepackedU3Sliced,
) -> RepackedUSpq3Ldlq {
    let bpr = cols / 32;
    let k_keep = SPQ3_LDLQ_OUTLIERS_PER_ROW.min(cols);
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
                let scale = unpack_rowquad_ue5m3(&dense.scales, bpr, row, b);
                let idx_in_b = c % 32;
                let w2 = unpack_b2_rowquad(&dense.plane_b2, bpr, row, b, idx_in_b / 16);
                let w1 = unpack_b1_rowquad(&dense.plane_b1, bpr, row, b);
                let b2 = (w2 >> ((idx_in_b % 16) * 2)) & 3;
                let b1 = (w1 >> idx_in_b) & 1;
                let dense_val = (((b2 << 1) | b1) as f32 - 3.5) * scale;
                let delta = orig_rot[c] - dense_val;
                out_row[slot] = (c as u32) | ((f32_to_bf16_bits(delta) as u32) << 16);
            }
        });
    RepackedUSpq3Ldlq { dense, outliers }
}

// --- Diagonal-imatrix fast GSQ wrappers (`O(cols)` memory) ---

pub fn quantize_u2_i8_gsq(
    weights: &[f32],
    rows: usize,
    cols: usize,
    diag_opt: Option<&[f32]>,
    cfg: &GsqConfig,
) -> Result<RepackedU2I8> {
    let (raw_sc, codes) =
        gsq_quantize_fwht_codes_diag(weights, rows, cols, diag_opt, 1.5, 3, 0.996, cfg)?;
    let bpr = cols / 32;
    Ok(RepackedU2I8 {
        rows,
        cols,
        padded_rows: rows.div_ceil(4) * 4,
        plane_b2: pack_codes_b2(&codes, rows, cols, 0),
        scales: pack_rowquad_ue5m3_scales(&raw_sc, rows, bpr),
    })
}

pub fn quantize_u2_i8_64_gsq(
    weights: &[f32],
    rows: usize,
    cols: usize,
    diag_opt: Option<&[f32]>,
    cfg: &GsqConfig,
) -> Result<RepackedU2I8_64> {
    validate_quant_shape("u2_i8_64_gsq", weights, rows, cols, 64)?;
    validate_imatrix("u2_i8_64_gsq", cols, diag_opt)?;
    let padded_rows = rows.div_ceil(4) * 4;
    let bpr64 = cols / 64;
    let blocks = diag_opt.map(block32_diag_blocks);
    let mut raw_scales = vec![0u8; rows * bpr64];
    let mut all_codes = vec![0u8; rows * cols];

    raw_scales
        .par_chunks_mut(bpr64)
        .zip(all_codes.par_chunks_mut(cols))
        .enumerate()
        .for_each(|(row, (sc_row, q_row))| {
            let src_row = &weights[row * cols..(row + 1) * cols];
            let mut w_lo = [0.0f32; 32];
            let mut w_hi = [0.0f32; 32];
            for (b, sc_slot) in sc_row.iter_mut().enumerate().take(bpr64) {
                w_lo.copy_from_slice(&src_row[b * 64..b * 64 + 32]);
                w_hi.copy_from_slice(&src_row[b * 64 + 32..(b + 1) * 64]);
                fwht_block32_inplace(&mut w_lo);
                fwht_block32_inplace(&mut w_hi);
                let mut sum_sq = 0.0f32;
                let mut amax = 0.0f32;
                for &v in w_lo.iter().chain(w_hi.iter()) {
                    sum_sq += v * v;
                    amax = amax.max(v.abs());
                }
                let rms = (sum_sq / 64.0).sqrt();
                let (h_lo, h_hi) = match blocks {
                    Some(ref blks) => (BlockH::Diag(&blks[b * 2]), BlockH::Diag(&blks[b * 2 + 1])),
                    None => (BlockH::Identity, BlockH::Identity),
                };
                let init_sb = if let Some(ref blks) = blocks {
                    let db_lo = &blks[b * 2];
                    let db_hi = &blks[b * 2 + 1];
                    search_best_ue5m3_byte(rms * 0.996, amax / 1.5, |s| {
                        let inv_s = if s > 0.0 { 1.0 / s } else { 0.0 };
                        let mut el = [0.0f32; 32];
                        let mut eh = [0.0f32; 32];
                        for i in 0..32 {
                            let ql = fast_round_clamp_u8(w_lo[i] * inv_s + 1.5, 3.0) as f32;
                            let qh = fast_round_clamp_u8(w_hi[i] * inv_s + 1.5, 3.0) as f32;
                            el[i] = (ql - 1.5) * s - w_lo[i];
                            eh[i] = (qh - 1.5) * s - w_hi[i];
                        }
                        diag_block32_loss_only_f32(&el, &db_lo.d_scaled_f32)
                            + diag_block32_loss_only_f32(&eh, &db_hi.d_scaled_f32)
                    })
                } else {
                    search_best_ue5m3_byte(rms * 0.996, amax / 1.5, |s| {
                        let inv_s = if s > 0.0 { 1.0 / s } else { 0.0 };
                        let mut err = 0.0f32;
                        for i in 0..32 {
                            let ql = fast_round_clamp_u8(w_lo[i] * inv_s + 1.5, 3.0) as f32;
                            let qh = fast_round_clamp_u8(w_hi[i] * inv_s + 1.5, 3.0) as f32;
                            let dl = (ql - 1.5) * s - w_lo[i];
                            let dh = (qh - 1.5) * s - w_hi[i];
                            err += dl * dl + dh * dh;
                        }
                        err
                    })
                };
                let s_eff = ue5m3_to_f32(init_sb);
                let inv_s = if s_eff > 0.0 { 1.0 / s_eff } else { 0.0 };
                let mut ql = [0u8; 32];
                let mut qh = [0u8; 32];
                for i in 0..32 {
                    ql[i] = fast_round_clamp_u8(w_lo[i] * inv_s + 1.5, 3.0);
                    qh[i] = fast_round_clamp_u8(w_hi[i] * inv_s + 1.5, 3.0);
                }
                let b_seed = ((row as u64) << 32) ^ (b as u64) ^ 0x642B_A5A5;
                let (opt_sb, opt_ql, opt_qh) =
                    gsq_optimize_block64(&w_lo, &w_hi, h_lo, h_hi, init_sb, &ql, &qh, cfg, b_seed);
                *sc_slot = opt_sb;
                q_row[b * 64..b * 64 + 32].copy_from_slice(&opt_ql);
                q_row[b * 64 + 32..(b + 1) * 64].copy_from_slice(&opt_qh);
            }
        });

    Ok(RepackedU2I8_64 {
        rows,
        cols,
        padded_rows,
        plane_b2: pack_codes_b2(&all_codes, rows, cols, 0),
        scales: pack_rowquad_ue5m3_scales(&raw_scales, rows, bpr64),
    })
}

pub fn quantize_u3_sliced_gsq(
    weights: &[f32],
    rows: usize,
    cols: usize,
    diag_opt: Option<&[f32]>,
    cfg: &GsqConfig,
) -> Result<RepackedU3Sliced> {
    let (raw_sc, codes) =
        gsq_quantize_fwht_codes_diag(weights, rows, cols, diag_opt, 3.5, 7, 0.586, cfg)?;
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

pub fn quantize_uspq3_ldlq_gsq(
    weights: &[f32],
    rows: usize,
    cols: usize,
    diag_opt: Option<&[f32]>,
    cfg: &GsqConfig,
) -> Result<RepackedUSpq3Ldlq> {
    if cols > 65535 {
        return Err(CoreError::ShapeMismatch(format!(
            "uspq3_ldlq_gsq cols {cols} must be <= 65535"
        )));
    }
    validate_quant_shape("uspq3_ldlq_gsq", weights, rows, cols, 32)?;
    let bpr = cols / 32;
    let k_keep = SPQ3_LDLQ_OUTLIERS_PER_ROW.min(cols);
    let mut w_rot_orig = weights.to_vec();
    w_rot_orig.par_chunks_mut(cols).for_each(|row_slice| {
        for b in 0..bpr {
            fwht_block32_inplace(&mut row_slice[b * 32..(b + 1) * 32]);
        }
    });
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
    let dense = quantize_u3_sliced_gsq(&w_scrubbed_spatial, rows, cols, diag_opt, cfg)?;
    Ok(finish_uspq3(rows, cols, &w_rot_orig, &outlier_cols, dense))
}

pub fn quantize_uprog24_gsq(
    weights: &[f32],
    rows: usize,
    cols: usize,
    diag_opt: Option<&[f32]>,
    cfg: &GsqConfig,
) -> Result<RepackedUProg24> {
    let (raw_sc, codes) =
        gsq_quantize_fwht_codes_diag(weights, rows, cols, diag_opt, 7.5, 15, 0.29, cfg)?;
    Ok(pack_uprog24(rows, cols, &raw_sc, &codes))
}

pub fn quantize_uprog45_gsq(
    weights: &[f32],
    rows: usize,
    cols: usize,
    diag_opt: Option<&[f32]>,
    cfg: &GsqConfig,
) -> Result<RepackedUProg45> {
    let (raw_sc, codes) =
        gsq_quantize_fwht_codes_diag(weights, rows, cols, diag_opt, 15.5, 31, 0.145, cfg)?;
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

pub fn quantize_uprog46_gsq(
    weights: &[f32],
    rows: usize,
    cols: usize,
    diag_opt: Option<&[f32]>,
    cfg: &GsqConfig,
) -> Result<RepackedUProg46> {
    let (raw_sc, codes) =
        gsq_quantize_fwht_codes_diag(weights, rows, cols, diag_opt, 31.5, 63, 0.0725, cfg)?;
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

// --- Full correlated-Hessian GSQ wrappers ---

pub fn quantize_u2_i8_gsq_hessian(
    weights: &[f32],
    rows: usize,
    cols: usize,
    h_rot: &HessianMatrix,
    cfg: &GsqConfig,
) -> Result<RepackedU2I8> {
    let (raw_sc, codes) =
        gsq_quantize_fwht_codes_hessian(weights, rows, cols, h_rot, 1.5, 3, 0.996, cfg)?;
    let bpr = cols / 32;
    Ok(RepackedU2I8 {
        rows,
        cols,
        padded_rows: rows.div_ceil(4) * 4,
        plane_b2: pack_codes_b2(&codes, rows, cols, 0),
        scales: pack_rowquad_ue5m3_scales(&raw_sc, rows, bpr),
    })
}

pub fn quantize_u3_sliced_gsq_hessian(
    weights: &[f32],
    rows: usize,
    cols: usize,
    h_rot: &HessianMatrix,
    cfg: &GsqConfig,
) -> Result<RepackedU3Sliced> {
    let (raw_sc, codes) =
        gsq_quantize_fwht_codes_hessian(weights, rows, cols, h_rot, 3.5, 7, 0.586, cfg)?;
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

pub fn quantize_uspq3_ldlq_gsq_hessian(
    weights: &[f32],
    rows: usize,
    cols: usize,
    h_rot: &HessianMatrix,
    cfg: &GsqConfig,
) -> Result<RepackedUSpq3Ldlq> {
    if cols > 65535 {
        return Err(CoreError::ShapeMismatch(format!(
            "uspq3_ldlq_gsq_hess cols {cols} must be <= 65535"
        )));
    }
    validate_quant_shape("uspq3_ldlq_gsq_hess", weights, rows, cols, 32)?;
    let bpr = cols / 32;
    let k_keep = SPQ3_LDLQ_OUTLIERS_PER_ROW.min(cols);
    let mut w_rot_orig = weights.to_vec();
    w_rot_orig.par_chunks_mut(cols).for_each(|row_slice| {
        for b in 0..bpr {
            fwht_block32_inplace(&mut row_slice[b * 32..(b + 1) * 32]);
        }
    });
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
    let dense = quantize_u3_sliced_gsq_hessian(&w_scrubbed_spatial, rows, cols, h_rot, cfg)?;
    Ok(finish_uspq3(rows, cols, &w_rot_orig, &outlier_cols, dense))
}

pub fn quantize_uprog24_gsq_hessian(
    weights: &[f32],
    rows: usize,
    cols: usize,
    h_rot: &HessianMatrix,
    cfg: &GsqConfig,
) -> Result<RepackedUProg24> {
    let (raw_sc, codes) =
        gsq_quantize_fwht_codes_hessian(weights, rows, cols, h_rot, 7.5, 15, 0.29, cfg)?;
    Ok(pack_uprog24(rows, cols, &raw_sc, &codes))
}

pub fn quantize_uprog45_gsq_hessian(
    weights: &[f32],
    rows: usize,
    cols: usize,
    h_rot: &HessianMatrix,
    cfg: &GsqConfig,
) -> Result<RepackedUProg45> {
    let (raw_sc, codes) =
        gsq_quantize_fwht_codes_hessian(weights, rows, cols, h_rot, 15.5, 31, 0.145, cfg)?;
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

pub fn quantize_uprog46_gsq_hessian(
    weights: &[f32],
    rows: usize,
    cols: usize,
    h_rot: &HessianMatrix,
    cfg: &GsqConfig,
) -> Result<RepackedUProg46> {
    let (raw_sc, codes) =
        gsq_quantize_fwht_codes_hessian(weights, rows, cols, h_rot, 31.5, 63, 0.0725, cfg)?;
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

pub fn quantize_u2_i8_gsq_block32_hessian(
    weights: &[f32],
    rows: usize,
    cols: usize,
    upper_blocks: &[f32],
    cfg: &GsqConfig,
) -> Result<RepackedU2I8> {
    let (raw_sc, codes) = gsq_quantize_fwht_codes_block32_hessian(
        weights,
        rows,
        cols,
        upper_blocks,
        1.5,
        3,
        0.996,
        cfg,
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

pub fn quantize_u2_i8_64_gsq_block32_hessian(
    weights: &[f32],
    rows: usize,
    cols: usize,
    upper_blocks: &[f32],
    cfg: &GsqConfig,
) -> Result<RepackedU2I8_64> {
    validate_quant_shape("u2_i8_64_gsq_block32_hess", weights, rows, cols, 64)?;
    let factors = block32_upper_factors(upper_blocks, cols)?;
    let padded_rows = rows.div_ceil(4) * 4;
    let bpr64 = cols / 64;
    let mut raw_scales = vec![0u8; rows * bpr64];
    let mut all_codes = vec![0u8; rows * cols];

    raw_scales
        .par_chunks_mut(bpr64)
        .zip(all_codes.par_chunks_mut(cols))
        .enumerate()
        .for_each(|(row, (sc_row, q_row))| {
            let src_row = &weights[row * cols..(row + 1) * cols];
            let mut w_lo = [0.0f32; 32];
            let mut w_hi = [0.0f32; 32];
            for (b, sc_slot) in sc_row.iter_mut().enumerate().take(bpr64) {
                w_lo.copy_from_slice(&src_row[b * 64..b * 64 + 32]);
                w_hi.copy_from_slice(&src_row[b * 64 + 32..(b + 1) * 64]);
                fwht_block32_inplace(&mut w_lo);
                fwht_block32_inplace(&mut w_hi);
                let mut sum_sq = 0.0f32;
                let mut amax = 0.0f32;
                for &v in w_lo.iter().chain(w_hi.iter()) {
                    sum_sq += v * v;
                    amax = amax.max(v.abs());
                }
                let rms = (sum_sq / 64.0).sqrt();
                let bf_lo = &factors[b * 2];
                let bf_hi = &factors[b * 2 + 1];
                let h_lo = BlockH::Dense(&bf_lo.h_blk);
                let h_hi = BlockH::Dense(&bf_hi.h_blk);
                let init_sb = search_best_ue5m3_byte(rms * 0.996, amax / 1.5, |s| {
                    let inv_s = if s > 0.0 { 1.0 / s } else { 0.0 };
                    let s64 = s as f64;
                    let mut el = [0.0f64; 32];
                    let mut eh = [0.0f64; 32];
                    for i in 0..32 {
                        let ql = fast_round_clamp_u8(w_lo[i] * inv_s + 1.5, 3.0) as f64;
                        let qh = fast_round_clamp_u8(w_hi[i] * inv_s + 1.5, 3.0) as f64;
                        el[i] = (ql - 1.5) * s64 - (w_lo[i] as f64);
                        eh[i] = (qh - 1.5) * s64 - (w_hi[i] as f64);
                    }
                    (dense_block32_quad_loss_f64(&bf_lo.h_blk, &el)
                        + dense_block32_quad_loss_f64(&bf_hi.h_blk, &eh)) as f32
                });
                let s_eff = ue5m3_to_f32(init_sb);
                let inv_s = if s_eff > 0.0 { 1.0 / s_eff } else { 0.0 };
                let mut ql = [0u8; 32];
                let mut qh = [0u8; 32];
                for i in 0..32 {
                    ql[i] = fast_round_clamp_u8(w_lo[i] * inv_s + 1.5, 3.0);
                    qh[i] = fast_round_clamp_u8(w_hi[i] * inv_s + 1.5, 3.0);
                }
                let b_seed = ((row as u64) << 32) ^ (b as u64) ^ 0x64B3_A5A5;
                let (opt_sb, opt_ql, opt_qh) =
                    gsq_optimize_block64(&w_lo, &w_hi, h_lo, h_hi, init_sb, &ql, &qh, cfg, b_seed);
                *sc_slot = opt_sb;
                q_row[b * 64..b * 64 + 32].copy_from_slice(&opt_ql);
                q_row[b * 64 + 32..(b + 1) * 64].copy_from_slice(&opt_qh);
            }
        });

    Ok(RepackedU2I8_64 {
        rows,
        cols,
        padded_rows,
        plane_b2: pack_codes_b2(&all_codes, rows, cols, 0),
        scales: pack_rowquad_ue5m3_scales(&raw_scales, rows, bpr64),
    })
}

pub fn quantize_u3_sliced_gsq_block32_hessian(
    weights: &[f32],
    rows: usize,
    cols: usize,
    upper_blocks: &[f32],
    cfg: &GsqConfig,
) -> Result<RepackedU3Sliced> {
    let (raw_sc, codes) = gsq_quantize_fwht_codes_block32_hessian(
        weights,
        rows,
        cols,
        upper_blocks,
        3.5,
        7,
        0.586,
        cfg,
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

pub fn quantize_uspq3_ldlq_gsq_block32_hessian(
    weights: &[f32],
    rows: usize,
    cols: usize,
    upper_blocks: &[f32],
    cfg: &GsqConfig,
) -> Result<RepackedUSpq3Ldlq> {
    use crate::core::block_ldlq::{
        block32_factor_masked, block32_hessian_ldlq_quantize_single_block,
    };
    if cols > 65535 {
        return Err(CoreError::ShapeMismatch(format!(
            "uspq3_ldlq_gsq_block32_hess cols {cols} must be <= 65535"
        )));
    }
    validate_quant_shape("uspq3_ldlq_gsq_block32_hess", weights, rows, cols, 32)?;
    let factors = block32_upper_factors(upper_blocks, cols)?;
    let bpr = cols / 32;
    let mut diag_rot = vec![1.0f32; cols];
    for (b, bf) in factors.iter().enumerate() {
        for i in 0..32 {
            diag_rot[b * 32 + i] = (bf.h_blk[i * 32 + i] as f32).max(1e-8);
        }
    }
    let k_keep = SPQ3_LDLQ_OUTLIERS_PER_ROW.min(cols);
    let mut w_rot_orig = weights.to_vec();
    w_rot_orig.par_chunks_mut(cols).for_each(|row_slice| {
        for b in 0..bpr {
            fwht_block32_inplace(&mut row_slice[b * 32..(b + 1) * 32]);
        }
    });

    let mut raw_sc = vec![0u8; rows * bpr];
    let mut codes = vec![0u8; rows * cols];
    let mut outlier_cols = vec![0usize; rows * SPQ3_LDLQ_OUTLIERS_PER_ROW];

    raw_sc
        .par_chunks_mut(bpr)
        .zip(codes.par_chunks_mut(cols))
        .zip(outlier_cols.par_chunks_mut(SPQ3_LDLQ_OUTLIERS_PER_ROW))
        .enumerate()
        .for_each(|(r, ((sc_row, q_row), out_cols))| {
            let rot_row = &w_rot_orig[r * cols..(r + 1) * cols];
            let mut top_idx: Vec<usize> = (0..cols).collect();
            top_idx.select_nth_unstable_by(k_keep - 1, |&a, &b| {
                let wa = diag_rot[a] * rot_row[a] * rot_row[a];
                let wb = diag_rot[b] * rot_row[b] * rot_row[b];
                wb.total_cmp(&wa)
            });
            let mut chosen = top_idx[..k_keep].to_vec();
            chosen.sort_unstable();
            for (slot, &c) in chosen.iter().enumerate() {
                out_cols[slot] = c;
            }
            let mut blk = [0.0f32; 32];
            for (b, sc_slot) in sc_row.iter_mut().enumerate().take(bpr) {
                let c0 = b * 32;
                blk.copy_from_slice(&rot_row[c0..c0 + 32]);
                let mut mask = 0u32;
                for &c in &chosen {
                    if c >= c0 && c < c0 + 32 {
                        let local = c - c0;
                        mask |= 1u32 << local;
                        blk[local] = 0.0;
                    }
                }
                let b_seed = ((r as u64) << 32) ^ (b as u64) ^ 0xB325_7C29;
                let (opt_sb, opt_q, _) = if mask == 0 {
                    let h = BlockH::Dense(&factors[b].h_blk);
                    let pre = BlockPrecomp::new(&blk, h, None);
                    let (init_sb, init_q) = block32_hessian_ldlq_quantize_single_block(
                        &blk,
                        &factors[b],
                        3.5,
                        7,
                        0.586,
                        true,
                        32,
                    );
                    gsq_optimize_block32_fast(
                        &blk, &pre, h, None, 3.5, 7, init_sb, &init_q, None, cfg, b_seed,
                    )
                } else {
                    let masked_bf = block32_factor_masked(&factors[b], mask);
                    let h = BlockH::Dense(&masked_bf.h_blk);
                    let pre = BlockPrecomp::new(&blk, h, None);
                    let active = 32usize.saturating_sub(mask.count_ones() as usize).max(1);
                    let (init_sb, init_q) = block32_hessian_ldlq_quantize_single_block(
                        &blk, &masked_bf, 3.5, 7, 0.586, true, active,
                    );
                    gsq_optimize_block32_fast(
                        &blk, &pre, h, None, 3.5, 7, init_sb, &init_q, None, cfg, b_seed,
                    )
                };
                *sc_slot = opt_sb;
                q_row[c0..c0 + 32].copy_from_slice(&opt_q);
            }
        });

    let dense = RepackedU3Sliced {
        rows,
        cols,
        padded_rows: rows.div_ceil(4) * 4,
        plane_b2: pack_codes_b2(&codes, rows, cols, 1),
        plane_b1: pack_codes_b1(&codes, rows, cols, 0),
        scales: pack_rowquad_ue5m3_scales(&raw_sc, rows, bpr),
    };
    Ok(finish_uspq3(rows, cols, &w_rot_orig, &outlier_cols, dense))
}

pub fn quantize_uprog24_gsq_block32_hessian(
    weights: &[f32],
    rows: usize,
    cols: usize,
    upper_blocks: &[f32],
    cfg: &GsqConfig,
) -> Result<RepackedUProg24> {
    let (raw_sc, codes) = gsq_quantize_fwht_codes_block32_hessian(
        weights,
        rows,
        cols,
        upper_blocks,
        7.5,
        15,
        0.29,
        cfg,
    )?;
    Ok(pack_uprog24(rows, cols, &raw_sc, &codes))
}

pub fn quantize_uprog45_gsq_block32_hessian(
    weights: &[f32],
    rows: usize,
    cols: usize,
    upper_blocks: &[f32],
    cfg: &GsqConfig,
) -> Result<RepackedUProg45> {
    let (raw_sc, codes) = gsq_quantize_fwht_codes_block32_hessian(
        weights,
        rows,
        cols,
        upper_blocks,
        15.5,
        31,
        0.145,
        cfg,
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

pub fn quantize_uprog46_gsq_block32_hessian(
    weights: &[f32],
    rows: usize,
    cols: usize,
    upper_blocks: &[f32],
    cfg: &GsqConfig,
) -> Result<RepackedUProg46> {
    let (raw_sc, codes) = gsq_quantize_fwht_codes_block32_hessian(
        weights,
        rows,
        cols,
        upper_blocks,
        31.5,
        63,
        0.0725,
        cfg,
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
