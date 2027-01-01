use super::*;

#[allow(clippy::too_many_arguments)]
pub(super) fn gsq_quantize_fwht_codes_diag(
    weights: &[f32],
    rows: usize,
    cols: usize,
    diag_opt: Option<&[f32]>,
    half_offset: f32,
    max_code: u8,
    rms_scale_mult: f32,
    cfg: &GsqConfig,
) -> Result<(Vec<u8>, Vec<u8>)> {
    validate_quant_shape("gsq_diag", weights, rows, cols, 32)?;
    validate_imatrix("gsq_diag", cols, diag_opt)?;
    let bpr = cols / 32;
    let max_code_f = max_code as f32;
    let half_off = half_offset as f64;
    let blocks = diag_opt.map(block32_diag_blocks);

    let mut all_scales = vec![0u8; rows * bpr];
    let mut all_codes = vec![0u8; rows * cols];

    all_scales
        .par_chunks_mut(bpr)
        .zip(all_codes.par_chunks_mut(cols))
        .enumerate()
        .for_each(|(row, (sc_row, q_row))| {
            let src_row = &weights[row * cols..(row + 1) * cols];
            let mut w_rot = [0.0f32; 32];
            for (b, sc_slot) in sc_row.iter_mut().enumerate().take(bpr) {
                let c0 = b * 32;
                w_rot.copy_from_slice(&src_row[c0..c0 + 32]);
                fwht_block32_inplace(&mut w_rot);
                let mut sum_sq = 0.0f32;
                let mut amax = 0.0f32;
                for &v in &w_rot {
                    sum_sq += v * v;
                    amax = amax.max(v.abs());
                }
                let rms = (sum_sq / 32.0).sqrt();

                let h = match blocks {
                    Some(ref blks) => BlockH::Diag(&blks[b]),
                    None => BlockH::Identity,
                };
                let pre = BlockPrecomp::new(&w_rot, h, None);

                let rtn_sb_init = if let Some(ref blks) = blocks {
                    let db = &blks[b];
                    search_best_ue5m3_byte(rms * rms_scale_mult, amax / half_offset, |s| {
                        let inv_s = if s > 0.0 { 1.0 / s } else { 0.0 };
                        let mut e_blk = [0.0f32; 32];
                        for k in 0..32 {
                            let q = fast_round_clamp_u8(w_rot[k] * inv_s + half_offset, max_code_f)
                                as f32;
                            e_blk[k] = (q - half_offset) * s - w_rot[k];
                        }
                        diag_block32_loss_only_f32(&e_blk, &db.d_scaled_f32)
                    })
                } else {
                    search_best_ue5m3_byte(rms * rms_scale_mult, amax / half_offset, |s| {
                        let inv_s = if s > 0.0 { 1.0 / s } else { 0.0 };
                        let mut e = 0.0f32;
                        for &v in &w_rot {
                            let q = fast_round_clamp_u8(v * inv_s + half_offset, max_code_f) as f32;
                            let d = (q - half_offset) * s - v;
                            e += d * d;
                        }
                        e
                    })
                };

                let s_eff = ue5m3_to_f32(rtn_sb_init);
                let inv_s = if s_eff > 0.0 { 1.0 / s_eff } else { 0.0 };

                // Seed 1: Hessian-weighted RTN + fast discrete CD/quadratic-scale polish.
                let mut init_sb = rtn_sb_init;
                let mut init_q = [0u8; 32];
                for k in 0..32 {
                    init_q[k] = fast_round_clamp_u8(w_rot[k] * inv_s + half_offset, max_code_f);
                }
                let mut init_loss = 0.0f64;
                polish_block32_discrete_fast(
                    &pre,
                    h,
                    None,
                    half_off,
                    max_code,
                    &mut init_sb,
                    &mut init_q,
                    &mut init_loss,
                );

                // Seed 2 (when diagonal imatrix is present): intra-block LDLQ + fast CD/scale polish.
                if let Some(ref blks) = blocks {
                    let db = &blks[b];
                    if db.ldl_ok && rtn_sb_init != 0 {
                        let mut ldlq_q = [0u8; 32];
                        let mut fb = [0.0f64; 32];
                        for k in 0..32 {
                            let target = w_rot[k] + fb[k] as f32;
                            let q = fast_round_clamp_u8(target * inv_s + half_offset, max_code_f);
                            ldlq_q[k] = q;
                            let ek = (w_rot[k] as f64) - (q as f64 - half_off) * (s_eff as f64);
                            if ek != 0.0 && k + 1 < 32 {
                                let u_row = &db.u_blk[k * 32..(k + 1) * 32];
                                for j in (k + 1)..32 {
                                    fb[j] += ek * u_row[j];
                                }
                            }
                        }
                        if ldlq_q != init_q {
                            let mut ldlq_sb = rtn_sb_init;
                            let mut ldlq_loss = 0.0f64;
                            polish_block32_discrete_fast(
                                &pre,
                                h,
                                None,
                                half_off,
                                max_code,
                                &mut ldlq_sb,
                                &mut ldlq_q,
                                &mut ldlq_loss,
                            );
                            if ldlq_loss < init_loss {
                                init_sb = ldlq_sb;
                                init_q = ldlq_q;
                                init_loss = ldlq_loss;
                            }
                        }
                    }
                }

                let b_seed = ((row as u64) << 32) ^ (b as u64) ^ 0xA5A5_5A5A;
                let (sb, q_opt, _) = gsq_optimize_block32_fast(
                    &w_rot,
                    &pre,
                    h,
                    None,
                    half_offset,
                    max_code,
                    init_sb,
                    &init_q,
                    Some(init_loss),
                    cfg,
                    b_seed,
                );
                *sc_slot = sb;
                q_row[c0..c0 + 32].copy_from_slice(&q_opt);
            }
        });

    Ok((all_scales, all_codes))
}

#[allow(clippy::too_many_arguments)]
pub fn gsq_quantize_fwht_codes_hessian(
    weights: &[f32],
    rows: usize,
    cols: usize,
    h_rot: &HessianMatrix,
    half_offset: f32,
    max_code: u8,
    rms_scale_mult: f32,
    cfg: &GsqConfig,
) -> Result<(Vec<u8>, Vec<u8>)> {
    let (mut all_scales, mut all_codes) = block_ldlq_quantize_fwht_codes(
        weights,
        rows,
        cols,
        h_rot,
        half_offset,
        max_code,
        rms_scale_mult,
        true,
    )?;
    let bpr = cols / 32;
    let half_off = half_offset as f64;
    let mut h_blks = Vec::with_capacity(bpr);
    for b in 0..bpr {
        let c0 = b * 32;
        let mut h_blk = [0.0f64; 1024];
        for i in 0..32 {
            let src = &h_rot.data[(c0 + i) * cols + c0..(c0 + i) * cols + c0 + 32];
            h_blk[i * 32..(i + 1) * 32].copy_from_slice(src);
        }
        h_blks.push(h_blk);
    }

    all_scales
        .par_chunks_mut(bpr)
        .zip(all_codes.par_chunks_mut(cols))
        .enumerate()
        .for_each_init(
            || (vec![0.0f32; cols], vec![0.0f64; cols], vec![0.0f64; cols]),
            |(w_rot, err_row, h_err), (row, (sc_row, q_row))| {
                w_rot.copy_from_slice(&weights[row * cols..(row + 1) * cols]);
                for b in 0..bpr {
                    fwht_block32_inplace(&mut w_rot[b * 32..(b + 1) * 32]);
                }
                for (b, &sb) in sc_row.iter().enumerate().take(bpr) {
                    let s = ue5m3_to_f32(sb) as f64;
                    let c0 = b * 32;
                    for k in 0..32 {
                        let c = c0 + k;
                        err_row[c] = (q_row[c] as f64 - half_off) * s - (w_rot[c] as f64);
                    }
                }
                // Precompute h_err = H_rot * err_row once per row; maintain incrementally.
                for (i, slot) in h_err.iter_mut().enumerate().take(cols) {
                    let h_row = &h_rot.data[i * cols..(i + 1) * cols];
                    let mut sum = 0.0f64;
                    for j in 0..cols {
                        sum += h_row[j] * err_row[j];
                    }
                    *slot = sum;
                }

                let mut w_blk = [0.0f32; 32];
                let mut init_q = [0u8; 32];
                let mut cross = [0.0f64; 32];

                for pass in 0..2u64 {
                    let mut any_changed = false;
                    for b in 0..bpr {
                        let c0 = b * 32;
                        let h_blk = &h_blks[b];
                        let h = BlockH::Dense(h_blk);
                        w_blk.copy_from_slice(&w_rot[c0..c0 + 32]);
                        init_q.copy_from_slice(&q_row[c0..c0 + 32]);
                        // cross[k] = h_err[c0 + k] - sum_m h_blk[k, m] * err_row[c0 + m]
                        for k in 0..32 {
                            let row_h = &h_blk[k * 32..(k + 1) * 32];
                            let mut intra = 0.0f64;
                            for m in 0..32 {
                                intra += row_h[m] * err_row[c0 + m];
                            }
                            cross[k] = h_err[c0 + k] - intra;
                        }
                        let pre = BlockPrecomp::new(&w_blk, h, Some(&cross));
                        let old_loss = eval_discrete_block32_fast(
                            &pre,
                            h,
                            Some(&cross),
                            half_off,
                            sc_row[b],
                            &init_q,
                        );
                        let b_seed = (pass << 48) ^ ((row as u64) << 24) ^ (b as u64) ^ 0x51A7_9C3D;
                        let (new_sb, new_q, new_loss) = gsq_optimize_block32_fast(
                            &w_blk,
                            &pre,
                            h,
                            Some(&cross),
                            half_offset,
                            max_code,
                            sc_row[b],
                            &init_q,
                            None,
                            cfg,
                            b_seed,
                        );
                        if new_loss < old_loss {
                            any_changed = true;
                            sc_row[b] = new_sb;
                            q_row[c0..c0 + 32].copy_from_slice(&new_q);
                            let s = ue5m3_to_f32(new_sb) as f64;
                            let mut de_blk = [0.0f64; 32];
                            for (k, &nq) in new_q.iter().enumerate() {
                                let c = c0 + k;
                                let new_e = (nq as f64 - half_off) * s - (w_rot[c] as f64);
                                de_blk[k] = new_e - err_row[c];
                                err_row[c] = new_e;
                            }
                            let i_start = if pass == 1 { c0 + 32 } else { 0 };
                            if i_start < cols {
                                let h_err_dst = &mut h_err[i_start..cols];
                                for k4 in (0..32).step_by(4) {
                                    let d0 = de_blk[k4];
                                    let d1 = de_blk[k4 + 1];
                                    let d2 = de_blk[k4 + 2];
                                    let d3 = de_blk[k4 + 3];
                                    if d0 == 0.0 && d1 == 0.0 && d2 == 0.0 && d3 == 0.0 {
                                        continue;
                                    }
                                    let r0 = &h_rot.data
                                        [(c0 + k4) * cols + i_start..(c0 + k4 + 1) * cols];
                                    let r1 = &h_rot.data
                                        [(c0 + k4 + 1) * cols + i_start..(c0 + k4 + 2) * cols];
                                    let r2 = &h_rot.data
                                        [(c0 + k4 + 2) * cols + i_start..(c0 + k4 + 3) * cols];
                                    let r3 = &h_rot.data
                                        [(c0 + k4 + 3) * cols + i_start..(c0 + k4 + 4) * cols];
                                    axpy4_f64(h_err_dst, d0, r0, d1, r1, d2, r2, d3, r3);
                                }
                            }
                        }
                    }
                    if pass == 0 && !any_changed {
                        break;
                    }
                }
            },
        );

    Ok((all_scales, all_codes))
}

// --- RAM-safe Block-32 rotated Hessian GSQ (`DUBUHB32` 528-f32 upper-triangular blocks) ---

/// Single-pass `O(cols)`-memory GSQ quantizer consuming per-block upper-triangular `32 × 32`
/// FWHT-rotated Hessians (`(cols / 32) * 528` `f32`s matching the `DUBUHB32` archive layout).
#[allow(clippy::too_many_arguments)]
pub fn gsq_quantize_fwht_codes_block32_hessian(
    weights: &[f32],
    rows: usize,
    cols: usize,
    upper_blocks: &[f32],
    half_offset: f32,
    max_code: u8,
    rms_scale_mult: f32,
    cfg: &GsqConfig,
) -> Result<(Vec<u8>, Vec<u8>)> {
    validate_quant_shape("gsq_block32_hessian", weights, rows, cols, 32)?;
    let factors = block32_upper_factors(upper_blocks, cols)?;
    let bpr = cols / 32;
    let max_code_f = max_code as f32;
    let half_off = half_offset as f64;

    let mut all_scales = vec![0u8; rows * bpr];
    let mut all_codes = vec![0u8; rows * cols];

    all_scales
        .par_chunks_mut(bpr)
        .zip(all_codes.par_chunks_mut(cols))
        .enumerate()
        .for_each(|(row, (sc_row, q_row))| {
            let src_row = &weights[row * cols..(row + 1) * cols];
            let mut w_rot = [0.0f32; 32];
            for (b, sc_slot) in sc_row.iter_mut().enumerate().take(bpr) {
                let c0 = b * 32;
                w_rot.copy_from_slice(&src_row[c0..c0 + 32]);
                fwht_block32_inplace(&mut w_rot);
                let mut sum_sq = 0.0f32;
                let mut amax = 0.0f32;
                for &v in &w_rot {
                    sum_sq += v * v;
                    amax = amax.max(v.abs());
                }
                let rms = (sum_sq / 32.0).sqrt();

                let bf = &factors[b];
                let h = BlockH::Dense(&bf.h_blk);
                let pre = BlockPrecomp::new(&w_rot, h, None);

                let rtn_sb_init =
                    search_best_ue5m3_byte(rms * rms_scale_mult, amax / half_offset, |s| {
                        let inv_s = if s > 0.0 { 1.0 / s } else { 0.0 };
                        let s64 = s as f64;
                        let mut e_blk = [0.0f64; 32];
                        for k in 0..32 {
                            let q = fast_round_clamp_u8(w_rot[k] * inv_s + half_offset, max_code_f)
                                as f64;
                            e_blk[k] = (q - half_off) * s64 - (w_rot[k] as f64);
                        }
                        dense_block32_quad_loss_f64(&bf.h_blk, &e_blk) as f32
                    });

                let s_eff = ue5m3_to_f32(rtn_sb_init);
                let inv_s = if s_eff > 0.0 { 1.0 / s_eff } else { 0.0 };

                let mut init_sb = rtn_sb_init;
                let mut init_q = [0u8; 32];
                for k in 0..32 {
                    init_q[k] = fast_round_clamp_u8(w_rot[k] * inv_s + half_offset, max_code_f);
                }
                let mut init_loss = 0.0f64;
                polish_block32_discrete_fast(
                    &pre,
                    h,
                    None,
                    half_off,
                    max_code,
                    &mut init_sb,
                    &mut init_q,
                    &mut init_loss,
                );

                if bf.ldl_ok && rtn_sb_init != 0 {
                    let mut ldlq_q = [0u8; 32];
                    let mut fb = [0.0f64; 32];
                    for k in 0..32 {
                        let target = w_rot[k] + fb[k] as f32;
                        let q = fast_round_clamp_u8(target * inv_s + half_offset, max_code_f);
                        ldlq_q[k] = q;
                        let ek = (w_rot[k] as f64) - (q as f64 - half_off) * (s_eff as f64);
                        if ek != 0.0 && k + 1 < 32 {
                            let u_row = &bf.u_blk[k * 32..(k + 1) * 32];
                            for j in (k + 1)..32 {
                                fb[j] += ek * u_row[j];
                            }
                        }
                    }
                    if ldlq_q != init_q {
                        let mut ldlq_sb = rtn_sb_init;
                        let mut ldlq_loss = 0.0f64;
                        polish_block32_discrete_fast(
                            &pre,
                            h,
                            None,
                            half_off,
                            max_code,
                            &mut ldlq_sb,
                            &mut ldlq_q,
                            &mut ldlq_loss,
                        );
                        if ldlq_loss < init_loss {
                            init_sb = ldlq_sb;
                            init_q = ldlq_q;
                            init_loss = ldlq_loss;
                        }
                    }
                }

                let b_seed = ((row as u64) << 32) ^ (b as u64) ^ 0xB32B_5A5A;
                let (sb, q_opt, _) = gsq_optimize_block32_fast(
                    &w_rot,
                    &pre,
                    h,
                    None,
                    half_offset,
                    max_code,
                    init_sb,
                    &init_q,
                    Some(init_loss),
                    cfg,
                    b_seed,
                );
                *sc_slot = sb;
                q_row[c0..c0 + 32].copy_from_slice(&q_opt);
            }
        });

    Ok((all_scales, all_codes))
}
