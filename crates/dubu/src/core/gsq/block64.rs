use super::*;

#[inline]
#[allow(clippy::too_many_arguments)]
pub(super) fn snap_scale_pair_quad(
    pre_lo: &BlockPrecomp,
    pre_hi: &BlockPrecomp,
    h_lo: BlockH<'_>,
    h_hi: BlockH<'_>,
    half_offset: f64,
    center_byte: u8,
    radius: u8,
    ql: &[u8; 32],
    qh: &[u8; 32],
    hg_lo_out: &mut [f64; 32],
    hg_hi_out: &mut [f64; 32],
) -> (u8, f64) {
    let c_tot = pre_lo.const_c + pre_hi.const_c;
    if center_byte == 0 {
        return (0, c_tot);
    }
    let (a_l, b_l) = quad_coeffs_block32(pre_lo, h_lo, None, half_offset, ql, hg_lo_out);
    let (a_h, b_h) = quad_coeffs_block32(pre_hi, h_hi, None, half_offset, qh, hg_hi_out);
    let a = a_l + a_h;
    let b = b_l + b_h;
    let lo = center_byte.saturating_sub(radius).max(8);
    let hi = center_byte.saturating_add(radius);
    let mut best_sb = center_byte;
    let s0 = ue5m3_to_f32(center_byte) as f64;
    let mut best_loss = s0 * (a * s0 - 2.0 * b) + c_tot;
    for cand in lo..=hi {
        let s = ue5m3_to_f32(cand) as f64;
        let l = s * (a * s - 2.0 * b) + c_tot;
        if l < best_loss {
            best_loss = l;
            best_sb = cand;
        }
    }
    if a > 1e-30 && b > 0.0 {
        let star_b = f32_to_ue5m3((b / a) as f32).max(8);
        let slo = star_b.saturating_sub(1).max(8);
        let shi = star_b.saturating_add(1);
        for cand in slo..=shi {
            let s = ue5m3_to_f32(cand) as f64;
            let l = s * (a * s - 2.0 * b) + c_tot;
            if l < best_loss {
                best_loss = l;
                best_sb = cand;
            }
        }
    }
    (best_sb, best_loss)
}

#[allow(clippy::too_many_arguments)]
fn polish_block64_discrete_fast(
    pre_lo: &BlockPrecomp,
    pre_hi: &BlockPrecomp,
    h_lo: BlockH<'_>,
    h_hi: BlockH<'_>,
    best_sc: &mut u8,
    best_ql: &mut [u8; 32],
    best_qh: &mut [u8; 32],
    best_loss: &mut f64,
) {
    const HALF_OFF: f64 = 1.5;
    const MAX_CODE: u8 = 3;
    if *best_sc == 0 {
        return;
    }
    let mut s = ue5m3_to_f32(*best_sc) as f64;
    let mut e_lo = [0.0f64; 32];
    let mut e_hi = [0.0f64; 32];
    for i in 0..32 {
        e_lo[i] = (best_ql[i] as f64 - HALF_OFF) * s - pre_lo.w64[i];
        e_hi[i] = (best_qh[i] as f64 - HALF_OFF) * s - pre_hi.w64[i];
    }
    let mut r_lo = [0.0f64; 32];
    let mut r_hi = [0.0f64; 32];
    *best_loss = h_lo.loss_and_grad_f64(&e_lo, None, &mut r_lo)
        + h_hi.loss_and_grad_f64(&e_hi, None, &mut r_hi);
    let mut hg_lo = [0.0f64; 32];
    let mut hg_hi = [0.0f64; 32];

    for pass in 0..3 {
        let (ml, dl) = polish_block32_codes_with_r(h_lo, MAX_CODE, s, best_ql, &mut r_lo);
        let (mh, dh) = polish_block32_codes_with_r(h_hi, MAX_CODE, s, best_qh, &mut r_hi);
        *best_loss += dl + dh;
        if pass > 0 && !ml && !mh {
            break;
        }
        let (sb_pol, loss_pol) = snap_scale_pair_quad(
            pre_lo, pre_hi, h_lo, h_hi, HALF_OFF, *best_sc, 3, best_ql, best_qh, &mut hg_lo,
            &mut hg_hi,
        );
        if sb_pol == *best_sc {
            if loss_pol < *best_loss {
                *best_loss = loss_pol;
            }
            break;
        }
        if loss_pol <= *best_loss {
            *best_sc = sb_pol;
            *best_loss = loss_pol;
            s = ue5m3_to_f32(sb_pol) as f64;
            for i in 0..32 {
                r_lo[i] = s * hg_lo[i] - pre_lo.h_w[i];
                r_hi[i] = s * hg_hi[i] - pre_hi.h_w[i];
            }
        } else {
            break;
        }
    }
}

#[allow(clippy::too_many_arguments)]
pub(super) fn gsq_optimize_block64(
    w_lo: &[f32; 32],
    w_hi: &[f32; 32],
    h_lo: BlockH<'_>,
    h_hi: BlockH<'_>,
    init_scale_byte: u8,
    init_q_lo: &[u8; 32],
    init_q_hi: &[u8; 32],
    cfg: &GsqConfig,
    block_seed: u64,
) -> (u8, [u8; 32], [u8; 32]) {
    const HALF_OFF: f64 = 1.5;

    let pre_lo = BlockPrecomp::new(w_lo, h_lo, None);
    let pre_hi = BlockPrecomp::new(w_hi, h_hi, None);
    let init_loss =
        eval_discrete_block32_fast(&pre_lo, h_lo, None, HALF_OFF, init_scale_byte, init_q_lo)
            + eval_discrete_block32_fast(&pre_hi, h_hi, None, HALF_OFF, init_scale_byte, init_q_hi);
    if init_scale_byte == 0 || cfg.steps == 0 {
        return (init_scale_byte, *init_q_lo, *init_q_hi);
    }

    let mut floor_sc = init_scale_byte;
    let mut floor_ql = *init_q_lo;
    let mut floor_qh = *init_q_hi;
    let mut floor_loss = init_loss;
    polish_block64_discrete_fast(
        &pre_lo,
        &pre_hi,
        h_lo,
        h_hi,
        &mut floor_sc,
        &mut floor_ql,
        &mut floor_qh,
        &mut floor_loss,
    );

    let (mut best_sc, mut best_ql, mut best_qh, mut best_loss) = {
        #[cfg(target_arch = "x86_64")]
        {
            if has_avx2_fma() {
                // SAFETY: guarded by runtime AVX2+FMA CPU feature check.
                unsafe {
                    gsq_simd_x86::gsq_relax_block64_avx2(
                        w_lo, w_hi, &pre_lo, &pre_hi, h_lo, h_hi, floor_sc, &floor_ql, &floor_qh,
                        floor_loss, cfg, block_seed,
                    )
                }
            } else {
                gsq_relax_block64_scalar(
                    w_lo, w_hi, &pre_lo, &pre_hi, h_lo, h_hi, floor_sc, &floor_ql, &floor_qh,
                    floor_loss, cfg, block_seed,
                )
            }
        }
        #[cfg(not(target_arch = "x86_64"))]
        {
            gsq_relax_block64_scalar(
                w_lo, w_hi, &pre_lo, &pre_hi, h_lo, h_hi, floor_sc, &floor_ql, &floor_qh,
                floor_loss, cfg, block_seed,
            )
        }
    };

    if best_ql != floor_ql || best_qh != floor_qh || best_sc != floor_sc {
        polish_block64_discrete_fast(
            &pre_lo,
            &pre_hi,
            h_lo,
            h_hi,
            &mut best_sc,
            &mut best_ql,
            &mut best_qh,
            &mut best_loss,
        );
    }
    if floor_loss < best_loss {
        (floor_sc, floor_ql, floor_qh)
    } else {
        (best_sc, best_ql, best_qh)
    }
}

#[allow(clippy::too_many_arguments)]
fn gsq_relax_block64_scalar(
    w_lo: &[f32; 32],
    w_hi: &[f32; 32],
    pre_lo: &BlockPrecomp,
    pre_hi: &BlockPrecomp,
    h_lo: BlockH<'_>,
    h_hi: BlockH<'_>,
    floor_sc: u8,
    floor_ql: &[u8; 32],
    floor_qh: &[u8; 32],
    floor_loss: f64,
    cfg: &GsqConfig,
    block_seed: u64,
) -> (u8, [u8; 32], [u8; 32], f64) {
    const HALF_OFF_F32: f32 = 1.5;
    const HALF_OFF: f64 = 1.5;
    const K: usize = 4;

    let mut best_sc = floor_sc;
    let mut best_ql = *floor_ql;
    let mut best_qh = *floor_qh;
    let mut best_loss = floor_loss;

    let s0 = ue5m3_to_f32(floor_sc).max(f32::MIN_POSITIVE);
    let inv_s0 = 1.0 / s0;
    let mut log_s = s0.ln().clamp(LOG_MIN_UE5M3_F32, LOG_MAX_UE5M3_F32);
    let mut logits = [[0.0f32; K]; 64];
    for i in 0..32 {
        let wl = w_lo[i] * inv_s0;
        let wh = w_hi[i] * inv_s0;
        for c in 0..K {
            let g = c as f32 - HALF_OFF_F32;
            let dl = wl - g;
            let dh = wh - g;
            logits[i][c] = -2.0 * dl * dl + if c as u8 == floor_ql[i] { 0.35 } else { 0.0 };
            logits[32 + i][c] = -2.0 * dh * dh + if c as u8 == floor_qh[i] { 0.35 } else { 0.0 };
        }
    }

    let mut m_l = [[0.0f32; K]; 64];
    let mut v_l = [[0.0f32; K]; 64];
    let mut m_s = 0.0f32;
    let mut v_s = 0.0f32;
    const BETA1: f32 = 0.9;
    const BETA2: f32 = 0.999;
    const ONE_M_B1: f32 = 1.0 - BETA1;
    const ONE_M_B2: f32 = 1.0 - BETA2;
    const EPS: f32 = 1e-8;
    let lr_logits = cfg.lr_logits as f32;
    let lr_scale = cfg.lr_scale as f32;
    let gumbel_scale = cfg.gumbel_scale as f32;
    let mut rng = block_seed ^ cfg.seed;
    let gumbel_lut: &[f32; 256] = &GUMBEL_LUT;

    let steps = cfg.steps.max(1);
    let tau_start = cfg.tau_start.max(1e-9);
    let tau_ratio = (cfg.tau_end / tau_start).max(1e-6);
    let tau_mult = if steps > 1 {
        tau_ratio.powf(1.0 / ((steps - 1) as f64))
    } else {
        1.0
    };
    let mut tau_f64 = tau_start;
    let inv_steps = 1.0f32 / (steps as f32);
    let mut b1_pow = 1.0f32;
    let mut b2_pow = 1.0f32;

    let mut probs = [[0.0f32; K]; 64];
    let mut g_bar = [0.0f32; 64];
    let mut e_lo = [0.0f32; 32];
    let mut e_hi = [0.0f32; 32];
    let mut r_lo = [0.0f32; 32];
    let mut r_hi = [0.0f32; 32];
    let mut last_ql = *floor_ql;
    let mut last_qh = *floor_qh;
    let mut hg_lo = [0.0f64; 32];
    let mut hg_hi = [0.0f64; 32];
    let mut stable_checks = 0u32;

    for t in 0..steps {
        let inv_tau = 1.0f32 / (tau_f64.max(1e-4) as f32);
        tau_f64 *= tau_mult;
        let sigma = gumbel_scale * (1.0 - (t as f32) * inv_steps);
        let s = log_s.exp();
        let mut min_p_max = 1.0f32;

        for i in 0..32 {
            let mut gl = [0.0f32; K];
            let mut gh = [0.0f32; K];
            if sigma > 0.0 {
                let bits = splitmix64(&mut rng);
                for c in 0..K {
                    gl[c] = sigma * gumbel_lut[((bits >> (c * 8)) & 0xFF) as usize];
                    gh[c] = sigma * gumbel_lut[((bits >> ((c + 4) * 8)) & 0xFF) as usize];
                }
            }
            let mut z = [0.0f32; K];
            let mut max_z = f32::NEG_INFINITY;
            for c in 0..K {
                let v = (logits[i][c] + gl[c]) * inv_tau;
                z[c] = v;
                if v > max_z {
                    max_z = v;
                }
            }
            let mut sum_e = 0.0f32;
            for c in 0..K {
                let ev = fast_exp_neg_f32(z[c] - max_z);
                probs[i][c] = ev;
                sum_e += ev;
            }
            let inv_sum = 1.0 / sum_e.max(1e-30);
            if inv_sum < min_p_max {
                min_p_max = inv_sum;
            }
            let mut gb = 0.0f32;
            for (c, p_slot) in probs[i].iter_mut().enumerate().take(K) {
                let p = *p_slot * inv_sum;
                *p_slot = p;
                gb += p * (c as f32 - HALF_OFF_F32);
            }
            g_bar[i] = gb;
            e_lo[i] = s * gb - w_lo[i];

            let mut max_z2 = f32::NEG_INFINITY;
            for c in 0..K {
                let v = (logits[32 + i][c] + gh[c]) * inv_tau;
                z[c] = v;
                if v > max_z2 {
                    max_z2 = v;
                }
            }
            let mut sum_e2 = 0.0f32;
            for c in 0..K {
                let ev = fast_exp_neg_f32(z[c] - max_z2);
                probs[32 + i][c] = ev;
                sum_e2 += ev;
            }
            let inv_sum2 = 1.0 / sum_e2.max(1e-30);
            if inv_sum2 < min_p_max {
                min_p_max = inv_sum2;
            }
            let mut gb2 = 0.0f32;
            for (c, p_slot) in probs[32 + i].iter_mut().enumerate().take(K) {
                let p = *p_slot * inv_sum2;
                *p_slot = p;
                gb2 += p * (c as f32 - HALF_OFF_F32);
            }
            g_bar[32 + i] = gb2;
            e_hi[i] = s * gb2 - w_hi[i];
        }

        h_lo.grad_f32(&e_lo, None, &mut r_lo);
        h_hi.grad_f32(&e_hi, None, &mut r_hi);

        b1_pow *= BETA1;
        b2_pow *= BETA2;
        let bc1 = 1.0 - b1_pow;
        let bc2_sqrt = (1.0 - b2_pow).sqrt();
        let step_lr_l = lr_logits * bc2_sqrt / bc1;
        let step_lr_s = lr_scale * bc2_sqrt / bc1;
        let eps_s = EPS * bc2_sqrt;
        let s_over_tau = s * inv_tau;
        let mut grad_log_s = 0.0f32;

        for i in 0..64 {
            let ri = if i < 32 { r_lo[i] } else { r_hi[i - 32] };
            let gbi = g_bar[i];
            grad_log_s += ri * gbi;
            let coeff = s_over_tau * ri;
            for c in 0..K {
                let g_ic = coeff * probs[i][c] * ((c as f32 - HALF_OFF_F32) - gbi);
                let ml = BETA1 * m_l[i][c] + ONE_M_B1 * g_ic;
                let vl = BETA2 * v_l[i][c] + ONE_M_B2 * g_ic * g_ic;
                m_l[i][c] = ml;
                v_l[i][c] = vl;
                logits[i][c] -= step_lr_l * ml / (vl.sqrt() + eps_s);
            }
        }
        grad_log_s *= s;
        m_s = BETA1 * m_s + ONE_M_B1 * grad_log_s;
        v_s = BETA2 * v_s + ONE_M_B2 * grad_log_s * grad_log_s;
        let ds_step = step_lr_s * m_s / (v_s.sqrt() + eps_s);
        log_s = (log_s - ds_step).clamp(LOG_MIN_UE5M3_F32, LOG_MAX_UE5M3_F32);

        if (t + 1) % 4 == 0 || t + 1 == steps {
            let mut c_ql = [0u8; 32];
            let mut c_qh = [0u8; 32];
            for i in 0..32 {
                let mut bl = 0usize;
                let mut bh = 0usize;
                for c in 1..K {
                    if logits[i][c] > logits[i][bl] {
                        bl = c;
                    }
                    if logits[32 + i][c] > logits[32 + i][bh] {
                        bh = c;
                    }
                }
                c_ql[i] = bl as u8;
                c_qh[i] = bh as u8;
            }
            if c_ql == last_ql && c_qh == last_qh {
                if t + 1 >= 20 && min_p_max > 0.985 {
                    stable_checks += 1;
                    if stable_checks >= 2 && ds_step.abs() < 2e-3 {
                        break;
                    }
                }
            } else {
                last_ql = c_ql;
                last_qh = c_qh;
                stable_checks = 0;
                let sb = f32_to_ue5m3(log_s.exp()).max(8);
                let (cand_sb, cand_loss) = snap_scale_pair_quad(
                    pre_lo, pre_hi, h_lo, h_hi, HALF_OFF, sb, 1, &c_ql, &c_qh, &mut hg_lo,
                    &mut hg_hi,
                );
                if cand_loss < best_loss {
                    best_loss = cand_loss;
                    best_sc = cand_sb;
                    best_ql = c_ql;
                    best_qh = c_qh;
                }
            }
        }
    }
    (best_sc, best_ql, best_qh, best_loss)
}
