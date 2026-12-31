use super::*;
use std::arch::aarch64::*;

#[target_feature(enable = "neon")]
#[inline]
#[allow(clippy::approx_constant, clippy::excessive_precision)]
fn fast_exp_neg_neon(x: float32x4_t) -> float32x4_t {
    let xc = vminq_f32(vmaxq_f32(x, vdupq_n_f32(-20.0)), vdupq_n_f32(0.0));
    let y_pos = vfmaq_f32(vdupq_n_f32(32.0), xc, vdupq_n_f32(std::f32::consts::LOG2_E));
    let k_pos = vcvtq_s32_f32(y_pos);
    let f = vsubq_f32(y_pos, vcvtq_f32_s32(k_pos));
    let exp_bits = vshlq_n_s32(vaddq_s32(k_pos, vdupq_n_s32(95)), 23);
    let pow2_k = vreinterpretq_f32_s32(exp_bits);
    let mut p = vfmaq_f32(vdupq_n_f32(0.001_333_36), f, vdupq_n_f32(0.000_170_71));
    p = vfmaq_f32(vdupq_n_f32(0.009_618_13), f, p);
    p = vfmaq_f32(vdupq_n_f32(0.055_504_11), f, p);
    p = vfmaq_f32(vdupq_n_f32(0.240_226_51), f, p);
    p = vfmaq_f32(vdupq_n_f32(0.693_147_2), f, p);
    p = vfmaq_f32(vdupq_n_f32(1.0), f, p);
    vmulq_f32(pow2_k, p)
}

#[allow(clippy::too_many_arguments)]
pub(crate) unsafe fn gsq_relax_block32_k4_neon(
    w_rot: &[f32; 32],
    pre: &BlockPrecomp,
    h: BlockH<'_>,
    cross: Option<&[f64; 32]>,
    half_offset: f32,
    max_code: u8,
    init_scale_byte: u8,
    init_codes: &[u8; 32],
    init_loss: f64,
    cfg: &GsqConfig,
    block_seed: u64,
) -> (u8, [u8; 32], f64) {
    unsafe {
        let n_levels = (max_code as usize) + 1;
        let half_off_f64 = half_offset as f64;
        let mut best_sc = init_scale_byte;
        let mut best_q = *init_codes;
        let mut best_loss = init_loss;

        let mut lo_idx = [0u8; 32];
        let mut g_win = [0.0f32; 128];
        let mut logits = [0.0f32; 128];

        let s0 = ue5m3_to_f32(init_scale_byte).max(f32::MIN_POSITIVE);
        let inv_s0 = 1.0 / s0;
        let mut log_s = s0.ln().clamp(LOG_MIN_UE5M3_F32, LOG_MAX_UE5M3_F32);
        for i in 0..32 {
            let wi_norm = w_rot[i] * inv_s0;
            let lo = if n_levels <= 4 {
                0usize
            } else {
                let center = init_codes[i] as usize;
                let left = if wi_norm >= (center as f32 - half_offset) {
                    1
                } else {
                    2
                };
                center.saturating_sub(left).min(n_levels - 4)
            };
            lo_idx[i] = lo as u8;
            for c in 0..4 {
                let code = (lo + c) as u8;
                let g_ic = code as f32 - half_offset;
                g_win[i * 4 + c] = g_ic;
                let diff = wi_norm - g_ic;
                logits[i * 4 + c] =
                    -2.0 * diff * diff + if code == init_codes[i] { 0.35 } else { 0.0 };
            }
        }

        let mut m_l = [0.0f32; 128];
        let mut v_l = [0.0f32; 128];
        let mut probs = [0.0f32; 128];
        let mut g_bar = [0.0f32; 32];
        let mut e = [0.0f32; 32];
        let mut r = [0.0f32; 32];
        let mut cand_q = [0u8; 32];
        let mut last_cand_q = *init_codes;
        let mut h_g_tmp = [0.0f64; 32];
        let mut m_s = 0.0f32;
        let mut v_s = 0.0f32;
        const BETA1: f32 = 0.9;
        const BETA2: f32 = 0.999;
        const ONE_M_B1: f32 = 1.0 - BETA1;
        const ONE_M_B2: f32 = 1.0 - BETA2;
        const EPS: f32 = 1e-8;
        let v_b1 = vdupq_n_f32(BETA1);
        let v_b2 = vdupq_n_f32(BETA2);
        let v_1mb1 = vdupq_n_f32(ONE_M_B1);
        let v_1mb2 = vdupq_n_f32(ONE_M_B2);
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
        let mut stable_checks = 0u32;

        for t in 0..steps {
            let inv_tau = 1.0f32 / (tau_f64.max(1e-4) as f32);
            tau_f64 *= tau_mult;
            let sigma = gumbel_scale * (1.0 - (t as f32) * inv_steps);
            let s = log_s.exp();
            let v_inv_tau = vdupq_n_f32(inv_tau);
            let v_sigma = vdupq_n_f32(sigma);
            let mut min_p_max = 1.0f32;

            for i in 0..32 {
                let off = i * 4;
                let l_v = vld1q_f32(logits.as_ptr().add(off));
                let z_v = if sigma > 0.0 {
                    let bits = splitmix64(&mut rng);
                    let g_arr = [
                        gumbel_lut[(bits & 0xFF) as usize],
                        gumbel_lut[((bits >> 8) & 0xFF) as usize],
                        gumbel_lut[((bits >> 16) & 0xFF) as usize],
                        gumbel_lut[((bits >> 24) & 0xFF) as usize],
                    ];
                    vmulq_f32(
                        vfmaq_f32(l_v, v_sigma, vld1q_f32(g_arr.as_ptr())),
                        v_inv_tau,
                    )
                } else {
                    vmulq_f32(l_v, v_inv_tau)
                };
                let max_z = vmaxvq_f32(z_v);
                let ev = fast_exp_neg_neon(vsubq_f32(z_v, vdupq_n_f32(max_z)));
                let inv_sum = 1.0 / vaddvq_f32(ev).max(1e-30);
                if inv_sum < min_p_max {
                    min_p_max = inv_sum;
                }
                let p_v = vmulq_f32(ev, vdupq_n_f32(inv_sum));
                vst1q_f32(probs.as_mut_ptr().add(off), p_v);
                let gb = vaddvq_f32(vmulq_f32(p_v, vld1q_f32(g_win.as_ptr().add(off))));
                g_bar[i] = gb;
                e[i] = s * gb - w_rot[i];
            }
            h.grad_f32(&e, cross, &mut r);

            b1_pow *= BETA1;
            b2_pow *= BETA2;
            let bc1 = 1.0 - b1_pow;
            let bc2_sqrt = (1.0 - b2_pow).sqrt();
            let step_lr_l = lr_logits * bc2_sqrt / bc1;
            let step_lr_s = lr_scale * bc2_sqrt / bc1;
            let eps_s = EPS * bc2_sqrt;
            let s_over_tau = s * inv_tau;
            let v_step_lr = vdupq_n_f32(step_lr_l);
            let v_eps = vdupq_n_f32(eps_s);
            let mut grad_log_s = 0.0f32;

            for i in 0..32 {
                let off = i * 4;
                let ri = r[i];
                let gbi = g_bar[i];
                grad_log_s += ri * gbi;
                let p_v = vld1q_f32(probs.as_ptr().add(off));
                let g_v = vld1q_f32(g_win.as_ptr().add(off));
                let grad = vmulq_f32(
                    vmulq_f32(vdupq_n_f32(s_over_tau * ri), p_v),
                    vsubq_f32(g_v, vdupq_n_f32(gbi)),
                );
                let ml_ptr = m_l.as_mut_ptr().add(off);
                let vl_ptr = v_l.as_mut_ptr().add(off);
                let lg_ptr = logits.as_mut_ptr().add(off);
                let ml = vfmaq_f32(vmulq_f32(v_1mb1, grad), v_b1, vld1q_f32(ml_ptr));
                let vl = vfmaq_f32(
                    vmulq_f32(v_1mb2, vmulq_f32(grad, grad)),
                    v_b2,
                    vld1q_f32(vl_ptr),
                );
                vst1q_f32(ml_ptr, ml);
                vst1q_f32(vl_ptr, vl);
                let upd = vdivq_f32(vmulq_f32(v_step_lr, ml), vaddq_f32(vsqrtq_f32(vl), v_eps));
                vst1q_f32(lg_ptr, vsubq_f32(vld1q_f32(lg_ptr), upd));
            }
            grad_log_s *= s;
            m_s = BETA1 * m_s + ONE_M_B1 * grad_log_s;
            v_s = BETA2 * v_s + ONE_M_B2 * grad_log_s * grad_log_s;
            let ds_step = step_lr_s * m_s / (v_s.sqrt() + eps_s);
            log_s = (log_s - ds_step).clamp(LOG_MIN_UE5M3_F32, LOG_MAX_UE5M3_F32);

            if (t + 1) % 4 == 0 || t + 1 == steps {
                for i in 0..32 {
                    let base = i * 4;
                    let mut best_c = 0usize;
                    let mut best_lv = logits[base];
                    for c in 1..4 {
                        if logits[base + c] > best_lv {
                            best_lv = logits[base + c];
                            best_c = c;
                        }
                    }
                    cand_q[i] = lo_idx[i] + (best_c as u8);
                }
                if cand_q == last_cand_q {
                    if t + 1 >= 20 && min_p_max > 0.985 {
                        stable_checks += 1;
                        if stable_checks >= 2 && ds_step.abs() < 2e-3 {
                            break;
                        }
                    }
                } else {
                    last_cand_q = cand_q;
                    stable_checks = 0;
                    let sb = f32_to_ue5m3(log_s.exp()).max(8);
                    let (cand_sb, cand_loss) =
                        snap_scale_quad(pre, h, cross, half_off_f64, sb, 1, &cand_q, &mut h_g_tmp);
                    if cand_loss < best_loss {
                        best_loss = cand_loss;
                        best_sc = cand_sb;
                        best_q = cand_q;
                    }
                }
            }
        }
        (best_sc, best_q, best_loss)
    }
}

#[allow(clippy::too_many_arguments)]
pub(crate) unsafe fn gsq_relax_block32_k8_neon(
    w_rot: &[f32; 32],
    pre: &BlockPrecomp,
    h: BlockH<'_>,
    cross: Option<&[f64; 32]>,
    half_offset: f32,
    max_code: u8,
    init_scale_byte: u8,
    init_codes: &[u8; 32],
    init_loss: f64,
    cfg: &GsqConfig,
    block_seed: u64,
) -> (u8, [u8; 32], f64) {
    unsafe {
        let n_levels = (max_code as usize) + 1;
        let k_eff = n_levels.min(8);
        let half_off_f64 = half_offset as f64;
        let mut best_sc = init_scale_byte;
        let mut best_q = *init_codes;
        let mut best_loss = init_loss;

        let mut lo_idx = [0u8; 32];
        let mut g_win = [0.0f32; 256];
        let mut logits = [0.0f32; 256];
        let s0 = ue5m3_to_f32(init_scale_byte).max(f32::MIN_POSITIVE);
        let inv_s0 = 1.0 / s0;
        let mut log_s = s0.ln().clamp(LOG_MIN_UE5M3_F32, LOG_MAX_UE5M3_F32);
        for i in 0..32 {
            let wi_norm = w_rot[i] * inv_s0;
            let lo = if n_levels <= k_eff {
                0usize
            } else {
                (init_codes[i] as usize)
                    .saturating_sub(k_eff / 2)
                    .min(n_levels - k_eff)
            };
            lo_idx[i] = lo as u8;
            for c in 0..8 {
                if c < k_eff {
                    let code = (lo + c) as u8;
                    let g_ic = code as f32 - half_offset;
                    g_win[i * 8 + c] = g_ic;
                    let diff = wi_norm - g_ic;
                    logits[i * 8 + c] =
                        -2.0 * diff * diff + if code == init_codes[i] { 0.35 } else { 0.0 };
                } else {
                    logits[i * 8 + c] = -1e9;
                }
            }
        }

        let mut m_l = [0.0f32; 256];
        let mut v_l = [0.0f32; 256];
        let mut probs = [0.0f32; 256];
        let mut g_bar = [0.0f32; 32];
        let mut e = [0.0f32; 32];
        let mut r = [0.0f32; 32];
        let mut cand_q = [0u8; 32];
        let mut last_cand_q = *init_codes;
        let mut h_g_tmp = [0.0f64; 32];
        let mut m_s = 0.0f32;
        let mut v_s = 0.0f32;
        const BETA1: f32 = 0.9;
        const BETA2: f32 = 0.999;
        const ONE_M_B1: f32 = 1.0 - BETA1;
        const ONE_M_B2: f32 = 1.0 - BETA2;
        const EPS: f32 = 1e-8;
        let v_b1 = vdupq_n_f32(BETA1);
        let v_b2 = vdupq_n_f32(BETA2);
        let v_1mb1 = vdupq_n_f32(ONE_M_B1);
        let v_1mb2 = vdupq_n_f32(ONE_M_B2);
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
        let mut stable_checks = 0u32;

        for t in 0..steps {
            let inv_tau = 1.0f32 / (tau_f64.max(1e-4) as f32);
            tau_f64 *= tau_mult;
            let sigma = gumbel_scale * (1.0 - (t as f32) * inv_steps);
            let s = log_s.exp();
            let v_inv_tau = vdupq_n_f32(inv_tau);
            let v_sigma = vdupq_n_f32(sigma);
            let mut min_p_max = 1.0f32;

            for i in 0..32 {
                let off = i * 8;
                let l0 = vld1q_f32(logits.as_ptr().add(off));
                let l1 = vld1q_f32(logits.as_ptr().add(off + 4));
                let (z0, z1) = if sigma > 0.0 {
                    let bits = splitmix64(&mut rng);
                    let g0 = [
                        gumbel_lut[(bits & 0xFF) as usize],
                        gumbel_lut[((bits >> 8) & 0xFF) as usize],
                        gumbel_lut[((bits >> 16) & 0xFF) as usize],
                        gumbel_lut[((bits >> 24) & 0xFF) as usize],
                    ];
                    let g1 = [
                        gumbel_lut[((bits >> 32) & 0xFF) as usize],
                        gumbel_lut[((bits >> 40) & 0xFF) as usize],
                        gumbel_lut[((bits >> 48) & 0xFF) as usize],
                        gumbel_lut[((bits >> 56) & 0xFF) as usize],
                    ];
                    (
                        vmulq_f32(vfmaq_f32(l0, v_sigma, vld1q_f32(g0.as_ptr())), v_inv_tau),
                        vmulq_f32(vfmaq_f32(l1, v_sigma, vld1q_f32(g1.as_ptr())), v_inv_tau),
                    )
                } else {
                    (vmulq_f32(l0, v_inv_tau), vmulq_f32(l1, v_inv_tau))
                };
                let max_z = vmaxvq_f32(vmaxq_f32(z0, z1));
                let vmax = vdupq_n_f32(max_z);
                let e0 = fast_exp_neg_neon(vsubq_f32(z0, vmax));
                let e1 = fast_exp_neg_neon(vsubq_f32(z1, vmax));
                let inv_sum = 1.0 / vaddvq_f32(vaddq_f32(e0, e1)).max(1e-30);
                if inv_sum < min_p_max {
                    min_p_max = inv_sum;
                }
                let vis = vdupq_n_f32(inv_sum);
                let p0 = vmulq_f32(e0, vis);
                let p1 = vmulq_f32(e1, vis);
                vst1q_f32(probs.as_mut_ptr().add(off), p0);
                vst1q_f32(probs.as_mut_ptr().add(off + 4), p1);
                let gb = vaddvq_f32(vfmaq_f32(
                    vmulq_f32(p0, vld1q_f32(g_win.as_ptr().add(off))),
                    p1,
                    vld1q_f32(g_win.as_ptr().add(off + 4)),
                ));
                g_bar[i] = gb;
                e[i] = s * gb - w_rot[i];
            }
            h.grad_f32(&e, cross, &mut r);

            b1_pow *= BETA1;
            b2_pow *= BETA2;
            let bc1 = 1.0 - b1_pow;
            let bc2_sqrt = (1.0 - b2_pow).sqrt();
            let step_lr_l = lr_logits * bc2_sqrt / bc1;
            let step_lr_s = lr_scale * bc2_sqrt / bc1;
            let eps_s = EPS * bc2_sqrt;
            let s_over_tau = s * inv_tau;
            let v_step_lr = vdupq_n_f32(step_lr_l);
            let v_eps = vdupq_n_f32(eps_s);
            let mut grad_log_s = 0.0f32;

            for i in 0..32 {
                let ri = r[i];
                let gbi = g_bar[i];
                grad_log_s += ri * gbi;
                let vc = vdupq_n_f32(s_over_tau * ri);
                let vg = vdupq_n_f32(gbi);
                for half in [0usize, 4usize] {
                    let off = i * 8 + half;
                    let p_v = vld1q_f32(probs.as_ptr().add(off));
                    let g_v = vld1q_f32(g_win.as_ptr().add(off));
                    let grad = vmulq_f32(vmulq_f32(vc, p_v), vsubq_f32(g_v, vg));
                    let ml_ptr = m_l.as_mut_ptr().add(off);
                    let vl_ptr = v_l.as_mut_ptr().add(off);
                    let lg_ptr = logits.as_mut_ptr().add(off);
                    let ml = vfmaq_f32(vmulq_f32(v_1mb1, grad), v_b1, vld1q_f32(ml_ptr));
                    let vl = vfmaq_f32(
                        vmulq_f32(v_1mb2, vmulq_f32(grad, grad)),
                        v_b2,
                        vld1q_f32(vl_ptr),
                    );
                    vst1q_f32(ml_ptr, ml);
                    vst1q_f32(vl_ptr, vl);
                    let upd = vdivq_f32(vmulq_f32(v_step_lr, ml), vaddq_f32(vsqrtq_f32(vl), v_eps));
                    vst1q_f32(lg_ptr, vsubq_f32(vld1q_f32(lg_ptr), upd));
                }
            }
            grad_log_s *= s;
            m_s = BETA1 * m_s + ONE_M_B1 * grad_log_s;
            v_s = BETA2 * v_s + ONE_M_B2 * grad_log_s * grad_log_s;
            let ds_step = step_lr_s * m_s / (v_s.sqrt() + eps_s);
            log_s = (log_s - ds_step).clamp(LOG_MIN_UE5M3_F32, LOG_MAX_UE5M3_F32);

            if (t + 1) % 4 == 0 || t + 1 == steps {
                for i in 0..32 {
                    let base = i * 8;
                    let mut best_c = 0usize;
                    let mut best_lv = logits[base];
                    for c in 1..k_eff {
                        if logits[base + c] > best_lv {
                            best_lv = logits[base + c];
                            best_c = c;
                        }
                    }
                    cand_q[i] = lo_idx[i] + (best_c as u8);
                }
                if cand_q == last_cand_q {
                    if t + 1 >= 20 && min_p_max > 0.985 {
                        stable_checks += 1;
                        if stable_checks >= 2 && ds_step.abs() < 2e-3 {
                            break;
                        }
                    }
                } else {
                    last_cand_q = cand_q;
                    stable_checks = 0;
                    let sb = f32_to_ue5m3(log_s.exp()).max(8);
                    let (cand_sb, cand_loss) =
                        snap_scale_quad(pre, h, cross, half_off_f64, sb, 1, &cand_q, &mut h_g_tmp);
                    if cand_loss < best_loss {
                        best_loss = cand_loss;
                        best_sc = cand_sb;
                        best_q = cand_q;
                    }
                }
            }
        }
        (best_sc, best_q, best_loss)
    }
}
