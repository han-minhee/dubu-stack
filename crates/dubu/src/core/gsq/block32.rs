use super::*;

/// Exact 1D quadratic coefficients `(A, B)` and `h_g = H * g` for `loss(s) = A*s^2 - 2*B*s + C`.
#[inline]
pub(super) fn quad_coeffs_block32(
    pre: &BlockPrecomp,
    h: BlockH<'_>,
    cross: Option<&[f64; 32]>,
    half_offset: f64,
    codes: &[u8; 32],
    h_g_out: &mut [f64; 32],
) -> (f64, f64) {
    let mut g = [0.0f64; 32];
    for i in 0..32 {
        g[i] = codes[i] as f64 - half_offset;
    }
    h.matvec_f64(&g, h_g_out);
    let mut a = 0.0f64;
    let mut b = 0.0f64;
    if let Some(c) = cross {
        for i in 0..32 {
            a += g[i] * h_g_out[i];
            b += h_g_out[i] * pre.w64[i] - g[i] * c[i];
        }
    } else {
        for i in 0..32 {
            a += g[i] * h_g_out[i];
            b += h_g_out[i] * pre.w64[i];
        }
    }
    (a, b)
}

#[inline]
pub(super) fn eval_discrete_block32_fast(
    pre: &BlockPrecomp,
    h: BlockH<'_>,
    cross: Option<&[f64; 32]>,
    half_offset: f64,
    s_byte: u8,
    codes: &[u8; 32],
) -> f64 {
    let s = ue5m3_to_f32(s_byte) as f64;
    let mut e = [0.0f64; 32];
    for i in 0..32 {
        e[i] = (codes[i] as f64 - half_offset) * s - pre.w64[i];
    }
    let mut tmp = [0.0f64; 32];
    h.loss_and_grad_f64(&e, cross, &mut tmp)
}

/// Exact `O(1)`-per-candidate scale snapping using the closed-form 1D quadratic `A*s^2 - 2*B*s + C`.
/// Evaluates both `center_byte ± radius` and the global continuous optimum `f32_to_ue5m3(B/A) ± 1`.
#[inline]
pub(super) fn snap_scale_quad(
    pre: &BlockPrecomp,
    h: BlockH<'_>,
    cross: Option<&[f64; 32]>,
    half_offset: f64,
    center_byte: u8,
    radius: u8,
    codes: &[u8; 32],
    h_g_out: &mut [f64; 32],
) -> (u8, f64) {
    if center_byte == 0 {
        return (0, pre.const_c);
    }
    let (a, b) = quad_coeffs_block32(pre, h, cross, half_offset, codes, h_g_out);
    let lo = center_byte.saturating_sub(radius).max(8);
    let hi = center_byte.saturating_add(radius);
    let mut best_sb = center_byte;
    let s0 = ue5m3_to_f32(center_byte) as f64;
    let mut best_loss = s0 * (a * s0 - 2.0 * b) + pre.const_c;
    for cand in lo..=hi {
        let s = ue5m3_to_f32(cand) as f64;
        let l = s * (a * s - 2.0 * b) + pre.const_c;
        if l < best_loss {
            best_loss = l;
            best_sb = cand;
        }
    }
    // For decoupled blocks (cross == None), also probe the exact global continuous optimum B/A ± 1.
    // For coupled multi-block Hessians (cross.is_some()), keep the trust-region neighborhood to
    // avoid overshooting stale cross terms during 2-pass Gauss-Seidel sweeps.
    if cross.is_none() && a > 1e-30 && b > 0.0 {
        let star_b = f32_to_ue5m3((b / a) as f32).max(8);
        let slo = star_b.saturating_sub(1).max(8);
        let shi = star_b.saturating_add(1);
        for cand in slo..=shi {
            let s = ue5m3_to_f32(cand) as f64;
            let l = s * (a * s - 2.0 * b) + pre.const_c;
            if l < best_loss {
                best_loss = l;
                best_sb = cand;
            }
        }
    }
    (best_sb, best_loss)
}

#[allow(clippy::too_many_arguments)]
pub(super) fn polish_block32_codes_with_r(
    h: BlockH<'_>,
    max_code: u8,
    s: f64,
    best_q: &mut [u8; 32],
    r: &mut [f64; 32],
) -> (bool, f64) {
    let thresh = -1e-12 * s * s;
    let mut any_moved = false;
    let mut delta_loss = 0.0f64;

    for _move_idx in 0..32 {
        let mut best_k = 0usize;
        let mut best_nq = best_q[0];
        let mut best_delta = 0.0f64;
        let mut best_de = 0.0f64;
        for k in 0..32 {
            let qk = best_q[k];
            let h_kk = h.diag_k(k);
            let rk = r[k];
            if qk > 0 {
                let de = (-2.0 * rk + s * h_kk) * s;
                if de < best_de {
                    best_de = de;
                    best_k = k;
                    best_nq = qk - 1;
                    best_delta = -s;
                }
            }
            if qk < max_code {
                let de = (2.0 * rk + s * h_kk) * s;
                if de < best_de {
                    best_de = de;
                    best_k = k;
                    best_nq = qk + 1;
                    best_delta = s;
                }
            }
        }
        if best_de >= thresh {
            break;
        }
        any_moved = true;
        delta_loss += best_de;
        best_q[best_k] = best_nq;
        h.rank1_update_r(r, best_k, best_delta);
    }
    (any_moved, delta_loss)
}

#[allow(clippy::too_many_arguments)]
pub(super) fn polish_block32_discrete_fast(
    pre: &BlockPrecomp,
    h: BlockH<'_>,
    cross: Option<&[f64; 32]>,
    half_offset: f64,
    max_code: u8,
    best_sc: &mut u8,
    best_q: &mut [u8; 32],
    best_loss: &mut f64,
) {
    if *best_sc == 0 {
        return;
    }
    let mut s = ue5m3_to_f32(*best_sc) as f64;
    let mut e = [0.0f64; 32];
    for i in 0..32 {
        e[i] = (best_q[i] as f64 - half_offset) * s - pre.w64[i];
    }
    let mut r = [0.0f64; 32];
    *best_loss = h.loss_and_grad_f64(&e, cross, &mut r);
    let mut h_g = [0.0f64; 32];

    for pass in 0..3 {
        let (moved, d_loss) = polish_block32_codes_with_r(h, max_code, s, best_q, &mut r);
        *best_loss += d_loss;
        if pass > 0 && !moved {
            break;
        }
        let (sb_pol, loss_pol) =
            snap_scale_quad(pre, h, cross, half_offset, *best_sc, 3, best_q, &mut h_g);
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
            // Refresh r = s * h_g - h_w + cross in O(32) without another matvec/FWHT!
            if let Some(c) = cross {
                for i in 0..32 {
                    r[i] = s * h_g[i] - pre.h_w[i] + c[i];
                }
            } else {
                for i in 0..32 {
                    r[i] = s * h_g[i] - pre.h_w[i];
                }
            }
        } else {
            break;
        }
    }
}

/// Optimize one 32-element FWHT-rotated block via annealed Gumbel-Softmax relaxation + discrete
/// coordinate descent and `UE5M3` scale polishing.
///
/// Guarantees returned discrete loss is `<=` the initial `(init_scale_byte, init_codes)` loss.
#[allow(clippy::too_many_arguments)]
pub fn gsq_optimize_block32(
    w_rot: &[f32; 32],
    h_blk: Option<&[f64; 1024]>,
    cross: Option<&[f64; 32]>,
    half_offset: f32,
    max_code: u8,
    init_scale_byte: u8,
    init_codes: &[u8; 32],
    cfg: &GsqConfig,
    block_seed: u64,
) -> (u8, [u8; 32]) {
    let h = match h_blk {
        Some(h64) => BlockH::Dense(h64),
        None => BlockH::Identity,
    };
    let pre = BlockPrecomp::new(w_rot, h, cross);
    let (sb, q, _) = gsq_optimize_block32_fast(
        w_rot,
        &pre,
        h,
        cross,
        half_offset,
        max_code,
        init_scale_byte,
        init_codes,
        None,
        cfg,
        block_seed,
    );
    (sb, q)
}

#[allow(clippy::too_many_arguments)]
pub(super) fn gsq_optimize_block32_fast(
    w_rot: &[f32; 32],
    pre: &BlockPrecomp,
    h: BlockH<'_>,
    cross: Option<&[f64; 32]>,
    half_offset: f32,
    max_code: u8,
    init_scale_byte: u8,
    init_codes: &[u8; 32],
    prepolished_loss: Option<f64>,
    cfg: &GsqConfig,
    block_seed: u64,
) -> (u8, [u8; 32], f64) {
    let half_off = half_offset as f64;
    let init_loss = prepolished_loss.unwrap_or_else(|| {
        eval_discrete_block32_fast(pre, h, cross, half_off, init_scale_byte, init_codes)
    });

    if init_scale_byte == 0 || max_code == 0 || cfg.steps == 0 {
        return (init_scale_byte, *init_codes, init_loss);
    }

    let (floor_sc, floor_q, floor_loss) = if let Some(pl) = prepolished_loss {
        (init_scale_byte, *init_codes, pl)
    } else {
        let mut f_sc = init_scale_byte;
        let mut f_q = *init_codes;
        let mut f_loss = init_loss;
        polish_block32_discrete_fast(
            pre,
            h,
            cross,
            half_off,
            max_code,
            &mut f_sc,
            &mut f_q,
            &mut f_loss,
        );
        (f_sc, f_q, f_loss)
    };

    // For uncoupled identity Hessian with no cross term, coordinate-descent + quadratic scale
    // polish is already exact at the local discrete optimum; skip stochastic relaxation.
    if matches!(h, BlockH::Identity) && cross.is_none() {
        return (floor_sc, floor_q, floor_loss);
    }

    let n_levels = (max_code as usize) + 1;
    // Use K=4 for 2-bit (all 4 levels) and for >=4-bit (tightly residual-centered around polished
    // seed, halving softmax+Adam work); use K=8 for 3-bit (all 8 levels).
    let (mut best_sc, mut best_q, mut best_loss) = if n_levels <= 4 || n_levels >= 16 {
        gsq_relax_block32_dispatch_k4(
            w_rot,
            pre,
            h,
            cross,
            half_offset,
            max_code,
            floor_sc,
            &floor_q,
            floor_loss,
            cfg,
            block_seed,
        )
    } else {
        gsq_relax_block32_dispatch_k8(
            w_rot,
            pre,
            h,
            cross,
            half_offset,
            max_code,
            floor_sc,
            &floor_q,
            floor_loss,
            cfg,
            block_seed,
        )
    };

    if best_q != floor_q || best_sc != floor_sc {
        polish_block32_discrete_fast(
            pre,
            h,
            cross,
            half_off,
            max_code,
            &mut best_sc,
            &mut best_q,
            &mut best_loss,
        );
    }
    let (mut win_sc, mut win_q, mut win_loss) = if floor_loss < best_loss {
        (floor_sc, floor_q, floor_loss)
    } else {
        (best_sc, best_q, best_loss)
    };
    // Zero-matvec joint (scale ± 1, code CD) neighbor check to escape coupled local minima.
    if win_sc >= 8 {
        let mut h_g = [0.0f64; 32];
        let (a, b) = quad_coeffs_block32(pre, h, cross, half_off, &win_q, &mut h_g);
        let base_sc = win_sc;
        let base_q = win_q;
        let neighbors = [base_sc.saturating_sub(1), base_sc.saturating_add(1)];
        for cand_sc in neighbors {
            if cand_sc < 8 || cand_sc == base_sc {
                continue;
            }
            let s_c = ue5m3_to_f32(cand_sc) as f64;
            let mut r_c = [0.0f64; 32];
            if let Some(c) = cross {
                for i in 0..32 {
                    r_c[i] = s_c * h_g[i] - pre.h_w[i] + c[i];
                }
            } else {
                for i in 0..32 {
                    r_c[i] = s_c * h_g[i] - pre.h_w[i];
                }
            }
            let mut cand_q = base_q;
            let init_c_loss = s_c * (a * s_c - 2.0 * b) + pre.const_c;
            let (_, dl) = polish_block32_codes_with_r(h, max_code, s_c, &mut cand_q, &mut r_c);
            let final_c_loss = init_c_loss + dl;
            if final_c_loss < win_loss {
                win_sc = cand_sc;
                win_q = cand_q;
                win_loss = final_c_loss;
            }
        }
    }
    (win_sc, win_q, win_loss)
}

#[allow(clippy::too_many_arguments)]
#[inline]
pub(super) fn gsq_relax_block32_dispatch_k4(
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
    #[cfg(target_arch = "x86_64")]
    {
        if has_avx2_fma() {
            // SAFETY: guarded by runtime AVX2+FMA CPU feature check.
            return unsafe {
                gsq_simd_x86::gsq_relax_block32_k4_avx2(
                    w_rot,
                    pre,
                    h,
                    cross,
                    half_offset,
                    max_code,
                    init_scale_byte,
                    init_codes,
                    init_loss,
                    cfg,
                    block_seed,
                )
            };
        }
    }
    #[cfg(target_arch = "aarch64")]
    {
        // SAFETY: NEON is mandatory on aarch64 targets.
        return unsafe {
            gsq_simd_neon::gsq_relax_block32_k4_neon(
                w_rot,
                pre,
                h,
                cross,
                half_offset,
                max_code,
                init_scale_byte,
                init_codes,
                init_loss,
                cfg,
                block_seed,
            )
        };
    }
    #[allow(unreachable_code)]
    gsq_relax_block32::<4>(
        w_rot,
        pre,
        h,
        cross,
        half_offset,
        max_code,
        init_scale_byte,
        init_codes,
        init_loss,
        cfg,
        block_seed,
    )
}

#[allow(clippy::too_many_arguments)]
#[inline]
pub(super) fn gsq_relax_block32_dispatch_k8(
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
    #[cfg(target_arch = "x86_64")]
    {
        if has_avx2_fma() {
            // SAFETY: guarded by runtime AVX2+FMA CPU feature check.
            return unsafe {
                gsq_simd_x86::gsq_relax_block32_k8_avx2(
                    w_rot,
                    pre,
                    h,
                    cross,
                    half_offset,
                    max_code,
                    init_scale_byte,
                    init_codes,
                    init_loss,
                    cfg,
                    block_seed,
                )
            };
        }
    }
    #[cfg(target_arch = "aarch64")]
    {
        // SAFETY: NEON is mandatory on aarch64 targets.
        return unsafe {
            gsq_simd_neon::gsq_relax_block32_k8_neon(
                w_rot,
                pre,
                h,
                cross,
                half_offset,
                max_code,
                init_scale_byte,
                init_codes,
                init_loss,
                cfg,
                block_seed,
            )
        };
    }
    #[allow(unreachable_code)]
    gsq_relax_block32::<MAX_WINDOW>(
        w_rot,
        pre,
        h,
        cross,
        half_offset,
        max_code,
        init_scale_byte,
        init_codes,
        init_loss,
        cfg,
        block_seed,
    )
}

/// Const-specialized `f32` SIMD-friendly annealed Gumbel-Softmax relaxation loop with exact `f64`
/// quadratic discrete checkpoints and early exit on convergence.
#[allow(clippy::too_many_arguments)]
pub(super) fn gsq_relax_block32<const K: usize>(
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
    let n_levels = (max_code as usize) + 1;
    debug_assert!(K <= n_levels || n_levels <= 4);
    let k_eff = n_levels.min(K);
    let half_off_f64 = half_offset as f64;
    let mut best_sc = init_scale_byte;
    let mut best_q = *init_codes;
    let mut best_loss = init_loss;

    let mut lo_idx = [0u8; 32];
    let mut g_win = [[0.0f32; K]; 32];
    let mut logits = [[0.0f32; K]; 32];

    let s0 = ue5m3_to_f32(init_scale_byte).max(f32::MIN_POSITIVE);
    let inv_s0 = 1.0 / s0;
    let mut log_s = s0.ln().clamp(LOG_MIN_UE5M3_F32, LOG_MAX_UE5M3_F32);

    for i in 0..32 {
        let wi_norm = w_rot[i] * inv_s0;
        let lo = if n_levels <= k_eff {
            0usize
        } else {
            let center = init_codes[i] as usize;
            let center_g = center as f32 - half_offset;
            // Bias 4-code window toward the residual direction so it covers q±1 plus the ±2 side.
            let left = if k_eff == 4 && wi_norm >= center_g {
                1usize
            } else {
                k_eff / 2
            };
            center.saturating_sub(left).min(n_levels - k_eff)
        };
        lo_idx[i] = lo as u8;
        for c in 0..K {
            if c < k_eff {
                let code = (lo + c) as u8;
                let g_ic = code as f32 - half_offset;
                g_win[i][c] = g_ic;
                let diff = wi_norm - g_ic;
                logits[i][c] = -2.0 * diff * diff + if code == init_codes[i] { 0.35 } else { 0.0 };
            } else {
                g_win[i][c] = 0.0;
                logits[i][c] = -1e9;
            }
        }
    }

    let mut m_l = [[0.0f32; K]; 32];
    let mut v_l = [[0.0f32; K]; 32];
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

    let mut probs = [[0.0f32; K]; 32];
    let mut g_bar = [0.0f32; 32];
    let mut e = [0.0f32; 32];
    let mut r = [0.0f32; 32];
    let mut cand_q = [0u8; 32];
    let mut last_cand_q = *init_codes;
    let mut h_g_tmp = [0.0f64; 32];
    let mut stable_checks = 0u32;

    for t in 0..steps {
        let inv_tau = 1.0f32 / (tau_f64.max(1e-4) as f32);
        tau_f64 *= tau_mult;
        let sigma = gumbel_scale * (1.0 - (t as f32) * inv_steps);
        let s = log_s.exp();
        let mut min_p_max = 1.0f32;

        for i in 0..32 {
            let mut gumb = [0.0f32; K];
            if sigma > 0.0 {
                let bits = splitmix64(&mut rng);
                for c in 0..K {
                    gumb[c] = sigma * gumbel_lut[((bits >> (c * 8)) & 0xFF) as usize];
                }
            }
            let mut z = [0.0f32; K];
            let mut max_z = f32::NEG_INFINITY;
            for c in 0..K {
                let v = (logits[i][c] + gumb[c]) * inv_tau;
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
            for c in 0..K {
                let p = probs[i][c] * inv_sum;
                probs[i][c] = p;
                gb += p * g_win[i][c];
            }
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
        let mut grad_log_s = 0.0f32;

        for i in 0..32 {
            let ri = r[i];
            let gbi = g_bar[i];
            grad_log_s += ri * gbi;
            let coeff = s_over_tau * ri;
            for c in 0..K {
                let g_ic = coeff * probs[i][c] * (g_win[i][c] - gbi);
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
            for i in 0..32 {
                let mut best_c = 0usize;
                let mut best_lv = logits[i][0];
                for (c, &lv) in logits[i].iter().enumerate().take(k_eff).skip(1) {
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
