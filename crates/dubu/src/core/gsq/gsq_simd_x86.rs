use super::*;
use std::arch::x86_64::*;

#[target_feature(enable = "avx2", enable = "fma")]
#[inline]
unsafe fn fast_exp_neg_avx2(x: __m256) -> __m256 {
    let xc = _mm256_min_ps(_mm256_max_ps(x, _mm256_set1_ps(-20.0)), _mm256_setzero_ps());
    let y_pos = _mm256_fmadd_ps(
        xc,
        _mm256_set1_ps(std::f32::consts::LOG2_E),
        _mm256_set1_ps(32.0),
    );
    let k_pos = _mm256_cvttps_epi32(y_pos);
    let f = _mm256_sub_ps(y_pos, _mm256_cvtepi32_ps(k_pos));
    let exp_bits = _mm256_slli_epi32(_mm256_add_epi32(k_pos, _mm256_set1_epi32(95)), 23);
    let pow2_k = _mm256_castsi256_ps(exp_bits);
    let mut p = _mm256_fmadd_ps(
        f,
        _mm256_set1_ps(0.000_170_71),
        _mm256_set1_ps(0.001_333_36),
    );
    p = _mm256_fmadd_ps(f, p, _mm256_set1_ps(0.009_618_13));
    p = _mm256_fmadd_ps(f, p, _mm256_set1_ps(0.055_504_11));
    p = _mm256_fmadd_ps(f, p, _mm256_set1_ps(0.240_226_5));
    p = _mm256_fmadd_ps(f, p, _mm256_set1_ps(std::f32::consts::LN_2));
    p = _mm256_fmadd_ps(f, p, _mm256_set1_ps(1.0));
    _mm256_mul_ps(pow2_k, p)
}

/// AVX2+FMA `K=4` relaxation: processes 2 coordinates (`2*pair`, `2*pair+1`) per `__m256`
/// with per-128-bit-lane softmax, 8-wide `fast_exp_neg_avx2`, and 8-wide Adam `sqrt`+`div`.
#[target_feature(enable = "avx2", enable = "fma")]
#[allow(clippy::too_many_arguments)]
pub(crate) unsafe fn gsq_relax_block32_k4_avx2(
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
                let center_g = center as f32 - half_offset;
                let left = if wi_norm >= center_g { 1usize } else { 2usize };
                center.saturating_sub(left).min(n_levels - 4)
            };
            lo_idx[i] = lo as u8;
            let base = i * 4;
            for c in 0..4 {
                let code = (lo + c) as u8;
                let g_ic = code as f32 - half_offset;
                g_win[base + c] = g_ic;
                let diff = wi_norm - g_ic;
                logits[base + c] =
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
        let v_b1 = _mm256_set1_ps(BETA1);
        let v_b2 = _mm256_set1_ps(BETA2);
        let v_1mb1 = _mm256_set1_ps(ONE_M_B1);
        let v_1mb2 = _mm256_set1_ps(ONE_M_B2);
        let v_one = _mm256_set1_ps(1.0);
        let v_min_sum = _mm256_set1_ps(1e-30);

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
            let v_inv_tau = _mm256_set1_ps(inv_tau);
            let v_sigma = _mm256_set1_ps(sigma);
            let mut min_p_max = 1.0f32;

            for pair in 0..16 {
                let i0 = pair * 2;
                let off = pair * 8;
                let l_v = _mm256_loadu_ps(logits.as_ptr().add(off));
                let z_v = if sigma > 0.0 {
                    let b0 = splitmix64(&mut rng);
                    let b1 = splitmix64(&mut rng);
                    let g_raw = _mm256_setr_ps(
                        gumbel_lut[(b0 & 0xFF) as usize],
                        gumbel_lut[((b0 >> 8) & 0xFF) as usize],
                        gumbel_lut[((b0 >> 16) & 0xFF) as usize],
                        gumbel_lut[((b0 >> 24) & 0xFF) as usize],
                        gumbel_lut[(b1 & 0xFF) as usize],
                        gumbel_lut[((b1 >> 8) & 0xFF) as usize],
                        gumbel_lut[((b1 >> 16) & 0xFF) as usize],
                        gumbel_lut[((b1 >> 24) & 0xFF) as usize],
                    );
                    _mm256_mul_ps(_mm256_fmadd_ps(v_sigma, g_raw, l_v), v_inv_tau)
                } else {
                    _mm256_mul_ps(l_v, v_inv_tau)
                };
                let m1 = _mm256_max_ps(z_v, _mm256_permute_ps(z_v, 0x4E));
                let max_v = _mm256_max_ps(m1, _mm256_permute_ps(m1, 0xB1));
                let ev = fast_exp_neg_avx2(_mm256_sub_ps(z_v, max_v));
                let s1 = _mm256_add_ps(ev, _mm256_permute_ps(ev, 0x4E));
                let sum_v =
                    _mm256_max_ps(_mm256_add_ps(s1, _mm256_permute_ps(s1, 0xB1)), v_min_sum);
                let inv_sum_v = _mm256_div_ps(v_one, sum_v);
                let p_v = _mm256_mul_ps(ev, inv_sum_v);
                _mm256_storeu_ps(probs.as_mut_ptr().add(off), p_v);

                let g_v = _mm256_loadu_ps(g_win.as_ptr().add(off));
                let pg = _mm256_mul_ps(p_v, g_v);
                let g1 = _mm256_add_ps(pg, _mm256_permute_ps(pg, 0x4E));
                let gb_v = _mm256_add_ps(g1, _mm256_permute_ps(g1, 0xB1));

                let gb0 = _mm256_cvtss_f32(gb_v);
                let gb1 = _mm_cvtss_f32(_mm256_extractf128_ps(gb_v, 1));
                let pm0 = _mm256_cvtss_f32(inv_sum_v);
                let pm1 = _mm_cvtss_f32(_mm256_extractf128_ps(inv_sum_v, 1));
                min_p_max = min_p_max.min(pm0).min(pm1);
                g_bar[i0] = gb0;
                g_bar[i0 + 1] = gb1;
                e[i0] = s * gb0 - w_rot[i0];
                e[i0 + 1] = s * gb1 - w_rot[i0 + 1];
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
            let v_step_lr = _mm256_set1_ps(step_lr_l);
            let v_eps = _mm256_set1_ps(eps_s);
            let mut grad_log_s = 0.0f32;

            for pair in 0..16 {
                let i0 = pair * 2;
                let off = pair * 8;
                let r0 = r[i0];
                let r1 = r[i0 + 1];
                let gb0 = g_bar[i0];
                let gb1 = g_bar[i0 + 1];
                grad_log_s += r0 * gb0 + r1 * gb1;

                let c0 = s_over_tau * r0;
                let c1 = s_over_tau * r1;
                let v_coeff = _mm256_setr_ps(c0, c0, c0, c0, c1, c1, c1, c1);
                let v_gb = _mm256_setr_ps(gb0, gb0, gb0, gb0, gb1, gb1, gb1, gb1);
                let p_v = _mm256_loadu_ps(probs.as_ptr().add(off));
                let g_v = _mm256_loadu_ps(g_win.as_ptr().add(off));
                let grad = _mm256_mul_ps(_mm256_mul_ps(v_coeff, p_v), _mm256_sub_ps(g_v, v_gb));

                let ml_ptr = m_l.as_mut_ptr().add(off);
                let vl_ptr = v_l.as_mut_ptr().add(off);
                let lg_ptr = logits.as_mut_ptr().add(off);
                let ml =
                    _mm256_fmadd_ps(v_b1, _mm256_loadu_ps(ml_ptr), _mm256_mul_ps(v_1mb1, grad));
                let vl = _mm256_fmadd_ps(
                    v_b2,
                    _mm256_loadu_ps(vl_ptr),
                    _mm256_mul_ps(v_1mb2, _mm256_mul_ps(grad, grad)),
                );
                _mm256_storeu_ps(ml_ptr, ml);
                _mm256_storeu_ps(vl_ptr, vl);
                let denom = _mm256_add_ps(_mm256_sqrt_ps(vl), v_eps);
                let upd = _mm256_div_ps(_mm256_mul_ps(v_step_lr, ml), denom);
                _mm256_storeu_ps(lg_ptr, _mm256_sub_ps(_mm256_loadu_ps(lg_ptr), upd));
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
                        let lv = logits[base + c];
                        if lv > best_lv {
                            best_lv = lv;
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

/// AVX2+FMA `K=8` relaxation: packs all 8 code levels of each coordinate into one `__m256`.
#[target_feature(enable = "avx2", enable = "fma")]
#[allow(clippy::too_many_arguments)]
pub(crate) unsafe fn gsq_relax_block32_k8_avx2(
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
                let center = init_codes[i] as usize;
                center.saturating_sub(k_eff / 2).min(n_levels - k_eff)
            };
            lo_idx[i] = lo as u8;
            let base = i * 8;
            for c in 0..8 {
                if c < k_eff {
                    let code = (lo + c) as u8;
                    let g_ic = code as f32 - half_offset;
                    g_win[base + c] = g_ic;
                    let diff = wi_norm - g_ic;
                    logits[base + c] =
                        -2.0 * diff * diff + if code == init_codes[i] { 0.35 } else { 0.0 };
                } else {
                    g_win[base + c] = 0.0;
                    logits[base + c] = -1e9;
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
        let v_b1 = _mm256_set1_ps(BETA1);
        let v_b2 = _mm256_set1_ps(BETA2);
        let v_1mb1 = _mm256_set1_ps(ONE_M_B1);
        let v_1mb2 = _mm256_set1_ps(ONE_M_B2);
        let v_one = _mm256_set1_ps(1.0);
        let v_min_sum = _mm256_set1_ps(1e-30);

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
            let v_inv_tau = _mm256_set1_ps(inv_tau);
            let v_sigma = _mm256_set1_ps(sigma);
            let mut min_p_max = 1.0f32;

            for i in 0..32 {
                let off = i * 8;
                let l_v = _mm256_loadu_ps(logits.as_ptr().add(off));
                let z_v = if sigma > 0.0 {
                    let bits = splitmix64(&mut rng);
                    let g_raw = _mm256_setr_ps(
                        gumbel_lut[(bits & 0xFF) as usize],
                        gumbel_lut[((bits >> 8) & 0xFF) as usize],
                        gumbel_lut[((bits >> 16) & 0xFF) as usize],
                        gumbel_lut[((bits >> 24) & 0xFF) as usize],
                        gumbel_lut[((bits >> 32) & 0xFF) as usize],
                        gumbel_lut[((bits >> 40) & 0xFF) as usize],
                        gumbel_lut[((bits >> 48) & 0xFF) as usize],
                        gumbel_lut[((bits >> 56) & 0xFF) as usize],
                    );
                    _mm256_mul_ps(_mm256_fmadd_ps(v_sigma, g_raw, l_v), v_inv_tau)
                } else {
                    _mm256_mul_ps(l_v, v_inv_tau)
                };
                let m0 = _mm256_max_ps(z_v, _mm256_permute2f128_ps(z_v, z_v, 0x01));
                let m1 = _mm256_max_ps(m0, _mm256_permute_ps(m0, 0x4E));
                let max_v = _mm256_max_ps(m1, _mm256_permute_ps(m1, 0xB1));
                let ev = fast_exp_neg_avx2(_mm256_sub_ps(z_v, max_v));
                let s0 = _mm256_add_ps(ev, _mm256_permute2f128_ps(ev, ev, 0x01));
                let s1 = _mm256_add_ps(s0, _mm256_permute_ps(s0, 0x4E));
                let sum_v =
                    _mm256_max_ps(_mm256_add_ps(s1, _mm256_permute_ps(s1, 0xB1)), v_min_sum);
                let inv_sum_v = _mm256_div_ps(v_one, sum_v);
                let p_v = _mm256_mul_ps(ev, inv_sum_v);
                _mm256_storeu_ps(probs.as_mut_ptr().add(off), p_v);

                let pm = _mm256_cvtss_f32(inv_sum_v);
                if pm < min_p_max {
                    min_p_max = pm;
                }
                let g_v = _mm256_loadu_ps(g_win.as_ptr().add(off));
                let pg = _mm256_mul_ps(p_v, g_v);
                let g0 = _mm256_add_ps(pg, _mm256_permute2f128_ps(pg, pg, 0x01));
                let g1 = _mm256_add_ps(g0, _mm256_permute_ps(g0, 0x4E));
                let gb = _mm256_cvtss_f32(_mm256_add_ps(g1, _mm256_permute_ps(g1, 0xB1)));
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
            let v_step_lr = _mm256_set1_ps(step_lr_l);
            let v_eps = _mm256_set1_ps(eps_s);
            let mut grad_log_s = 0.0f32;

            for i in 0..32 {
                let off = i * 8;
                let ri = r[i];
                let gbi = g_bar[i];
                grad_log_s += ri * gbi;
                let v_coeff = _mm256_set1_ps(s_over_tau * ri);
                let v_gb = _mm256_set1_ps(gbi);
                let p_v = _mm256_loadu_ps(probs.as_ptr().add(off));
                let g_v = _mm256_loadu_ps(g_win.as_ptr().add(off));
                let grad = _mm256_mul_ps(_mm256_mul_ps(v_coeff, p_v), _mm256_sub_ps(g_v, v_gb));

                let ml_ptr = m_l.as_mut_ptr().add(off);
                let vl_ptr = v_l.as_mut_ptr().add(off);
                let lg_ptr = logits.as_mut_ptr().add(off);
                let ml =
                    _mm256_fmadd_ps(v_b1, _mm256_loadu_ps(ml_ptr), _mm256_mul_ps(v_1mb1, grad));
                let vl = _mm256_fmadd_ps(
                    v_b2,
                    _mm256_loadu_ps(vl_ptr),
                    _mm256_mul_ps(v_1mb2, _mm256_mul_ps(grad, grad)),
                );
                _mm256_storeu_ps(ml_ptr, ml);
                _mm256_storeu_ps(vl_ptr, vl);
                let denom = _mm256_add_ps(_mm256_sqrt_ps(vl), v_eps);
                let upd = _mm256_div_ps(_mm256_mul_ps(v_step_lr, ml), denom);
                _mm256_storeu_ps(lg_ptr, _mm256_sub_ps(_mm256_loadu_ps(lg_ptr), upd));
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
                        let lv = logits[base + c];
                        if lv > best_lv {
                            best_lv = lv;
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

/// AVX2+FMA `block64` (`K=4`) relaxation: packs `(lo[i], hi[i])` into one `__m256`.
#[target_feature(enable = "avx2", enable = "fma")]
#[allow(clippy::too_many_arguments)]
pub(crate) unsafe fn gsq_relax_block64_avx2(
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
    unsafe {
        const HALF_OFF_F32: f32 = 1.5;
        const HALF_OFF: f64 = 1.5;
        let mut best_sc = floor_sc;
        let mut best_ql = *floor_ql;
        let mut best_qh = *floor_qh;
        let mut best_loss = floor_loss;

        let s0 = ue5m3_to_f32(floor_sc).max(f32::MIN_POSITIVE);
        let inv_s0 = 1.0 / s0;
        let mut log_s = s0.ln().clamp(LOG_MIN_UE5M3_F32, LOG_MAX_UE5M3_F32);
        let mut logits = [0.0f32; 256];
        for i in 0..32 {
            let wl = w_lo[i] * inv_s0;
            let wh = w_hi[i] * inv_s0;
            let base = i * 8;
            for c in 0..4 {
                let g = c as f32 - HALF_OFF_F32;
                let dl = wl - g;
                let dh = wh - g;
                logits[base + c] = -2.0 * dl * dl + if c as u8 == floor_ql[i] { 0.35 } else { 0.0 };
                logits[base + 4 + c] =
                    -2.0 * dh * dh + if c as u8 == floor_qh[i] { 0.35 } else { 0.0 };
            }
        }

        let mut m_l = [0.0f32; 256];
        let mut v_l = [0.0f32; 256];
        let mut probs = [0.0f32; 256];
        let mut g_bar_lo = [0.0f32; 32];
        let mut g_bar_hi = [0.0f32; 32];
        let mut e_lo = [0.0f32; 32];
        let mut e_hi = [0.0f32; 32];
        let mut r_lo = [0.0f32; 32];
        let mut r_hi = [0.0f32; 32];
        let mut last_ql = *floor_ql;
        let mut last_qh = *floor_qh;
        let mut hg_lo = [0.0f64; 32];
        let mut hg_hi = [0.0f64; 32];

        let mut m_s = 0.0f32;
        let mut v_s = 0.0f32;
        const BETA1: f32 = 0.9;
        const BETA2: f32 = 0.999;
        const ONE_M_B1: f32 = 1.0 - BETA1;
        const ONE_M_B2: f32 = 1.0 - BETA2;
        const EPS: f32 = 1e-8;
        let v_b1 = _mm256_set1_ps(BETA1);
        let v_b2 = _mm256_set1_ps(BETA2);
        let v_1mb1 = _mm256_set1_ps(ONE_M_B1);
        let v_1mb2 = _mm256_set1_ps(ONE_M_B2);
        let v_one = _mm256_set1_ps(1.0);
        let v_min_sum = _mm256_set1_ps(1e-30);
        let v_g = _mm256_setr_ps(-1.5, -0.5, 0.5, 1.5, -1.5, -0.5, 0.5, 1.5);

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
            let v_inv_tau = _mm256_set1_ps(inv_tau);
            let v_sigma = _mm256_set1_ps(sigma);
            let mut min_p_max = 1.0f32;

            for i in 0..32 {
                let off = i * 8;
                let l_v = _mm256_loadu_ps(logits.as_ptr().add(off));
                let z_v = if sigma > 0.0 {
                    let bits = splitmix64(&mut rng);
                    let g_raw = _mm256_setr_ps(
                        gumbel_lut[(bits & 0xFF) as usize],
                        gumbel_lut[((bits >> 8) & 0xFF) as usize],
                        gumbel_lut[((bits >> 16) & 0xFF) as usize],
                        gumbel_lut[((bits >> 24) & 0xFF) as usize],
                        gumbel_lut[((bits >> 32) & 0xFF) as usize],
                        gumbel_lut[((bits >> 40) & 0xFF) as usize],
                        gumbel_lut[((bits >> 48) & 0xFF) as usize],
                        gumbel_lut[((bits >> 56) & 0xFF) as usize],
                    );
                    _mm256_mul_ps(_mm256_fmadd_ps(v_sigma, g_raw, l_v), v_inv_tau)
                } else {
                    _mm256_mul_ps(l_v, v_inv_tau)
                };
                let m1 = _mm256_max_ps(z_v, _mm256_permute_ps(z_v, 0x4E));
                let max_v = _mm256_max_ps(m1, _mm256_permute_ps(m1, 0xB1));
                let ev = fast_exp_neg_avx2(_mm256_sub_ps(z_v, max_v));
                let s1 = _mm256_add_ps(ev, _mm256_permute_ps(ev, 0x4E));
                let sum_v =
                    _mm256_max_ps(_mm256_add_ps(s1, _mm256_permute_ps(s1, 0xB1)), v_min_sum);
                let inv_sum_v = _mm256_div_ps(v_one, sum_v);
                let p_v = _mm256_mul_ps(ev, inv_sum_v);
                _mm256_storeu_ps(probs.as_mut_ptr().add(off), p_v);

                let pg = _mm256_mul_ps(p_v, v_g);
                let g1 = _mm256_add_ps(pg, _mm256_permute_ps(pg, 0x4E));
                let gb_v = _mm256_add_ps(g1, _mm256_permute_ps(g1, 0xB1));
                let gbl = _mm256_cvtss_f32(gb_v);
                let gbh = _mm_cvtss_f32(_mm256_extractf128_ps(gb_v, 1));
                let pml = _mm256_cvtss_f32(inv_sum_v);
                let pmh = _mm_cvtss_f32(_mm256_extractf128_ps(inv_sum_v, 1));
                min_p_max = min_p_max.min(pml).min(pmh);
                g_bar_lo[i] = gbl;
                g_bar_hi[i] = gbh;
                e_lo[i] = s * gbl - w_lo[i];
                e_hi[i] = s * gbh - w_hi[i];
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
            let v_step_lr = _mm256_set1_ps(step_lr_l);
            let v_eps = _mm256_set1_ps(eps_s);
            let mut grad_log_s = 0.0f32;

            for i in 0..32 {
                let off = i * 8;
                let rl = r_lo[i];
                let rh = r_hi[i];
                let gbl = g_bar_lo[i];
                let gbh = g_bar_hi[i];
                grad_log_s += rl * gbl + rh * gbh;
                let cl = s_over_tau * rl;
                let ch = s_over_tau * rh;
                let v_coeff = _mm256_setr_ps(cl, cl, cl, cl, ch, ch, ch, ch);
                let v_gb = _mm256_setr_ps(gbl, gbl, gbl, gbl, gbh, gbh, gbh, gbh);
                let p_v = _mm256_loadu_ps(probs.as_ptr().add(off));
                let grad = _mm256_mul_ps(_mm256_mul_ps(v_coeff, p_v), _mm256_sub_ps(v_g, v_gb));

                let ml_ptr = m_l.as_mut_ptr().add(off);
                let vl_ptr = v_l.as_mut_ptr().add(off);
                let lg_ptr = logits.as_mut_ptr().add(off);
                let ml =
                    _mm256_fmadd_ps(v_b1, _mm256_loadu_ps(ml_ptr), _mm256_mul_ps(v_1mb1, grad));
                let vl = _mm256_fmadd_ps(
                    v_b2,
                    _mm256_loadu_ps(vl_ptr),
                    _mm256_mul_ps(v_1mb2, _mm256_mul_ps(grad, grad)),
                );
                _mm256_storeu_ps(ml_ptr, ml);
                _mm256_storeu_ps(vl_ptr, vl);
                let denom = _mm256_add_ps(_mm256_sqrt_ps(vl), v_eps);
                let upd = _mm256_div_ps(_mm256_mul_ps(v_step_lr, ml), denom);
                _mm256_storeu_ps(lg_ptr, _mm256_sub_ps(_mm256_loadu_ps(lg_ptr), upd));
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
                    let base = i * 8;
                    let mut bl = 0usize;
                    let mut bh = 0usize;
                    for c in 1..4 {
                        if logits[base + c] > logits[base + bl] {
                            bl = c;
                        }
                        if logits[base + 4 + c] > logits[base + 4 + bh] {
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
}
