//! Pure-Rust Gumbel-Softmax Quantization (GSQ) optimizer for FWHT-32 Row-Quad blocks.
//!
//! Jointly optimizes discrete offset-binary code assignments and per-block `UE5M3` scales
//! against exact rotated-domain Hessian reconstruction loss using annealed Gumbel-Softmax
//! relaxation followed by discrete coordinate-descent and scale-neighborhood polishing.

use rayon::prelude::*;

use crate::core::block_ldlq::{
    HessianMatrix, block_ldlq_quantize_fwht_codes, block32_diag_ldlq_quantize_fwht_codes,
    block32_diag_rotated_blocks, pack_codes_b1, pack_codes_b2, pack_codes_b4,
};
use crate::core::dtype::{CoreError, Result};
use crate::core::rowquad::{
    RepackedU2I8, RepackedU2I8_64, RepackedU3Sliced, RepackedUProg24, RepackedUProg45,
    RepackedUProg46, RepackedUSpq3Ldlq, SPQ3_LDLQ_OUTLIERS_PER_ROW, f32_to_bf16_bits, f32_to_ue5m3,
    fwht_block32_inplace, pack_rowquad_ue5m3_scales, search_best_ue5m3_byte, ue5m3_to_f32,
    unpack_b1_rowquad, unpack_b2_rowquad, unpack_rowquad_ue5m3, validate_imatrix,
    validate_quant_shape,
};

/// Hyperparameters for annealed Gumbel-Softmax Quantization (`GSQ`).
#[derive(Debug, Clone, Copy)]
pub struct GsqConfig {
    pub steps: usize,
    pub tau_start: f64,
    pub tau_end: f64,
    pub lr_logits: f64,
    pub lr_scale: f64,
    pub gumbel_scale: f64,
    pub seed: u64,
}

impl Default for GsqConfig {
    fn default() -> Self {
        Self {
            steps: 36,
            tau_start: 1.0,
            tau_end: 0.05,
            lr_logits: 0.35,
            lr_scale: 0.08,
            gumbel_scale: 0.25,
            seed: 0x6773_715f_7263_6f31,
        }
    }
}

const LOG_MIN_UE5M3: f64 = -11.090_354_888_959_125; // ln(2^-16)
const LOG_MAX_UE5M3: f64 = 10.332_669_218_606_547; // ln(30720.0)
const MAX_WINDOW: usize = 8;

#[inline]
fn splitmix64(state: &mut u64) -> u64 {
    *state = state.wrapping_add(0x9E37_79B9_7F4A_7C15);
    let mut z = *state;
    z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
    z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
    z ^ (z >> 31)
}

#[inline]
fn sample_gumbel(state: &mut u64) -> f64 {
    // Map upper 53 bits to (0, 1) clamped to avoid log(0).
    let u = ((splitmix64(state) >> 11) as f64) * (1.0 / ((1u64 << 53) as f64));
    let u_clamped = u.clamp(1e-7, 1.0 - 1e-7);
    -(-u_clamped.ln()).ln()
}

#[inline]
fn block32_loss(
    e: &[f64; 32],
    h_blk: Option<&[f64; 1024]>,
    cross: Option<&[f64; 32]>,
    r_out: &mut [f64; 32],
) -> f64 {
    if let Some(h) = h_blk {
        let mut loss = 0.0f64;
        for i in 0..32 {
            let row = &h[i * 32..(i + 1) * 32];
            let mut h_e = 0.0f64;
            for j in 0..32 {
                h_e += row[j] * e[j];
            }
            let c_i = cross.map_or(0.0, |c| c[i]);
            r_out[i] = h_e + c_i;
            loss += e[i] * (h_e + 2.0 * c_i);
        }
        loss
    } else {
        let mut loss = 0.0f64;
        for i in 0..32 {
            let c_i = cross.map_or(0.0, |c| c[i]);
            r_out[i] = e[i] + c_i;
            loss += e[i] * (e[i] + 2.0 * c_i);
        }
        loss
    }
}

#[inline]
fn eval_discrete_block32(
    w_rot: &[f32; 32],
    h_blk: Option<&[f64; 1024]>,
    cross: Option<&[f64; 32]>,
    half_offset: f64,
    s_byte: u8,
    codes: &[u8; 32],
) -> f64 {
    let s = ue5m3_to_f32(s_byte) as f64;
    let mut e = [0.0f64; 32];
    for i in 0..32 {
        e[i] = (codes[i] as f64 - half_offset) * s - (w_rot[i] as f64);
    }
    let mut tmp = [0.0f64; 32];
    block32_loss(&e, h_blk, cross, &mut tmp)
}

#[inline]
fn snap_scale_neighborhood(
    w_rot: &[f32; 32],
    h_blk: Option<&[f64; 1024]>,
    cross: Option<&[f64; 32]>,
    half_offset: f64,
    center_byte: u8,
    radius: u8,
    codes: &[u8; 32],
) -> (u8, f64) {
    if center_byte == 0 {
        let loss = eval_discrete_block32(w_rot, h_blk, cross, half_offset, 0, codes);
        return (0, loss);
    }
    let lo = center_byte.saturating_sub(radius).max(8);
    let hi = center_byte.saturating_add(radius);
    let mut best_sb = center_byte;
    let mut best_loss = f64::INFINITY;
    for cand in lo..=hi {
        let l = eval_discrete_block32(w_rot, h_blk, cross, half_offset, cand, codes);
        if l < best_loss {
            best_loss = l;
            best_sb = cand;
        }
    }
    (best_sb, best_loss)
}

#[allow(clippy::too_many_arguments)]
fn polish_block32_codes_fixed_scale(
    w_rot: &[f32; 32],
    h_blk: Option<&[f64; 1024]>,
    cross: Option<&[f64; 32]>,
    half_offset: f64,
    max_code: u8,
    scale_byte: u8,
    best_q: &mut [u8; 32],
) {
    if scale_byte == 0 {
        return;
    }
    let s = ue5m3_to_f32(scale_byte) as f64;
    let mut e = [0.0f64; 32];
    for i in 0..32 {
        e[i] = (best_q[i] as f64 - half_offset) * s - (w_rot[i] as f64);
    }
    let mut r = [0.0f64; 32];
    let _ = block32_loss(&e, h_blk, cross, &mut r);

    for _move_idx in 0..32 {
        let mut best_k = 0usize;
        let mut best_nq = best_q[0];
        let mut best_delta = 0.0f64;
        let mut best_de = 0.0f64;
        for k in 0..32 {
            let qk = best_q[k];
            let h_kk = h_blk.map_or(1.0, |h| h[k * 32 + k]);
            if qk > 0 {
                let delta = -s;
                let de = 2.0 * delta * r[k] + delta * delta * h_kk;
                if de < best_de {
                    best_de = de;
                    best_k = k;
                    best_nq = qk - 1;
                    best_delta = delta;
                }
            }
            if qk < max_code {
                let delta = s;
                let de = 2.0 * delta * r[k] + delta * delta * h_kk;
                if de < best_de {
                    best_de = de;
                    best_k = k;
                    best_nq = qk + 1;
                    best_delta = delta;
                }
            }
        }
        if best_de >= -1e-12 * s * s {
            break;
        }
        best_q[best_k] = best_nq;
        e[best_k] += best_delta;
        if let Some(h) = h_blk {
            for i in 0..32 {
                r[i] += h[i * 32 + best_k] * best_delta;
            }
        } else {
            r[best_k] += best_delta;
        }
    }
}

#[allow(clippy::too_many_arguments)]
fn polish_block32_discrete(
    w_rot: &[f32; 32],
    h_blk: Option<&[f64; 1024]>,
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
    for _pass in 0..3 {
        polish_block32_codes_fixed_scale(
            w_rot,
            h_blk,
            cross,
            half_offset,
            max_code,
            *best_sc,
            best_q,
        );
        let (sb_pol, loss_pol) =
            snap_scale_neighborhood(w_rot, h_blk, cross, half_offset, *best_sc, 3, best_q);
        if loss_pol <= *best_loss {
            *best_sc = sb_pol;
            *best_loss = loss_pol;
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
    let half_off = half_offset as f64;
    let mut best_sc = init_scale_byte;
    let mut best_q = *init_codes;
    let mut best_loss = eval_discrete_block32(w_rot, h_blk, cross, half_off, best_sc, &best_q);

    if init_scale_byte == 0 || max_code == 0 || cfg.steps == 0 {
        return (best_sc, best_q);
    }

    // Establish a polished-init floor so Gumbel-Softmax exploration only wins when its basin
    // matches or beats direct coordinate-descent + scale polish of the seed (e.g., DQ4 imatrix).
    let mut floor_sc = init_scale_byte;
    let mut floor_q = *init_codes;
    let mut floor_loss = best_loss;
    polish_block32_discrete(
        w_rot,
        h_blk,
        cross,
        half_off,
        max_code,
        &mut floor_sc,
        &mut floor_q,
        &mut floor_loss,
    );

    let n_levels = (max_code as usize) + 1;
    let k_win = n_levels.min(MAX_WINDOW);
    let mut lo_idx = [0u8; 32];
    let mut g_win = [[0.0f64; MAX_WINDOW]; 32];
    let mut logits = [[0.0f64; MAX_WINDOW]; 32];

    let s0 = (ue5m3_to_f32(init_scale_byte) as f64).max(f64::MIN_POSITIVE);
    let mut log_s = s0.ln().clamp(LOG_MIN_UE5M3, LOG_MAX_UE5M3);

    for i in 0..32 {
        let lo = if n_levels <= MAX_WINDOW {
            0usize
        } else {
            let center = init_codes[i] as usize;
            let half = k_win / 2;
            center.saturating_sub(half).min(n_levels - k_win)
        };
        lo_idx[i] = lo as u8;
        let wi_norm = (w_rot[i] as f64) / s0;
        for c in 0..k_win {
            let code = (lo + c) as u8;
            let g_ic = code as f64 - half_off;
            g_win[i][c] = g_ic;
            let diff = wi_norm - g_ic;
            logits[i][c] = -2.0 * diff * diff + if code == init_codes[i] { 0.35 } else { 0.0 };
        }
    }

    let mut m_l = [[0.0f64; MAX_WINDOW]; 32];
    let mut v_l = [[0.0f64; MAX_WINDOW]; 32];
    let mut m_s = 0.0f64;
    let mut v_s = 0.0f64;
    let beta1 = 0.9f64;
    let beta2 = 0.999f64;
    let eps = 1e-8f64;
    let mut rng = block_seed ^ cfg.seed;

    let steps = cfg.steps.max(1);
    let tau_ratio = (cfg.tau_end / cfg.tau_start.max(1e-9)).max(1e-6);
    let mut probs = [[0.0f64; MAX_WINDOW]; 32];
    let mut g_bar = [0.0f64; 32];
    let mut e = [0.0f64; 32];
    let mut r = [0.0f64; 32];
    let mut cand_q = [0u8; 32];

    for t in 0..steps {
        let frac = if steps > 1 {
            (t as f64) / ((steps - 1) as f64)
        } else {
            1.0
        };
        let tau = (cfg.tau_start * tau_ratio.powf(frac)).max(1e-4);
        let inv_tau = 1.0 / tau;
        let sigma = cfg.gumbel_scale * (1.0 - (t as f64) / (steps as f64));
        let s = log_s.exp();

        for i in 0..32 {
            let mut max_z = f64::NEG_INFINITY;
            let mut z = [0.0f64; MAX_WINDOW];
            for c in 0..k_win {
                let gumb = if sigma > 0.0 {
                    sigma * sample_gumbel(&mut rng)
                } else {
                    0.0
                };
                let v = (logits[i][c] + gumb) * inv_tau;
                z[c] = v;
                if v > max_z {
                    max_z = v;
                }
            }
            let mut sum_e = 0.0f64;
            for c in 0..k_win {
                let ev = (z[c] - max_z).exp();
                probs[i][c] = ev;
                sum_e += ev;
            }
            let inv_sum = 1.0 / sum_e.max(1e-30);
            let mut gb = 0.0f64;
            for c in 0..k_win {
                let p = probs[i][c] * inv_sum;
                probs[i][c] = p;
                gb += p * g_win[i][c];
            }
            g_bar[i] = gb;
            e[i] = s * gb - (w_rot[i] as f64);
        }

        let _ = block32_loss(&e, h_blk, cross, &mut r);

        let t1 = (t + 1) as i32;
        let bc1 = 1.0 - beta1.powi(t1);
        let bc2 = 1.0 - beta2.powi(t1);
        let s_over_tau = s * inv_tau;
        let mut grad_log_s = 0.0f64;

        for i in 0..32 {
            let ri = r[i];
            let gbi = g_bar[i];
            grad_log_s += ri * gbi;
            for c in 0..k_win {
                let g_ic = s_over_tau * ri * probs[i][c] * (g_win[i][c] - gbi);
                m_l[i][c] = beta1 * m_l[i][c] + (1.0 - beta1) * g_ic;
                v_l[i][c] = beta2 * v_l[i][c] + (1.0 - beta2) * g_ic * g_ic;
                let mh = m_l[i][c] / bc1;
                let vh = v_l[i][c] / bc2;
                logits[i][c] -= cfg.lr_logits * mh / (vh.sqrt() + eps);
            }
        }
        grad_log_s *= s;
        m_s = beta1 * m_s + (1.0 - beta1) * grad_log_s;
        v_s = beta2 * v_s + (1.0 - beta2) * grad_log_s * grad_log_s;
        let mh_s = m_s / bc1;
        let vh_s = v_s / bc2;
        log_s =
            (log_s - cfg.lr_scale * mh_s / (vh_s.sqrt() + eps)).clamp(LOG_MIN_UE5M3, LOG_MAX_UE5M3);

        if (t + 1) % 4 == 0 || t + 1 == steps {
            for i in 0..32 {
                let mut best_c = 0usize;
                let mut best_lv = logits[i][0];
                for (c, &lv) in logits[i].iter().enumerate().take(k_win).skip(1) {
                    if lv > best_lv {
                        best_lv = lv;
                        best_c = c;
                    }
                }
                cand_q[i] = lo_idx[i] + (best_c as u8);
            }
            let sb = f32_to_ue5m3(log_s.exp() as f32).max(8);
            let (cand_sb, cand_loss) =
                snap_scale_neighborhood(w_rot, h_blk, cross, half_off, sb, 1, &cand_q);
            if cand_loss < best_loss {
                best_loss = cand_loss;
                best_sc = cand_sb;
                best_q = cand_q;
            }
        }
    }

    polish_block32_discrete(
        w_rot,
        h_blk,
        cross,
        half_off,
        max_code,
        &mut best_sc,
        &mut best_q,
        &mut best_loss,
    );
    if floor_loss < best_loss {
        (floor_sc, floor_q)
    } else {
        (best_sc, best_q)
    }
}

#[allow(clippy::too_many_arguments)]
fn gsq_optimize_block64(
    w_lo: &[f32; 32],
    w_hi: &[f32; 32],
    h_lo: Option<&[f64; 1024]>,
    h_hi: Option<&[f64; 1024]>,
    init_scale_byte: u8,
    init_q_lo: &[u8; 32],
    init_q_hi: &[u8; 32],
    cfg: &GsqConfig,
    block_seed: u64,
) -> (u8, [u8; 32], [u8; 32]) {
    const HALF_OFF: f64 = 1.5;
    const MAX_CODE: u8 = 3;
    const K: usize = 4;

    let eval_pair = |sb: u8, ql: &[u8; 32], qh: &[u8; 32]| -> f64 {
        eval_discrete_block32(w_lo, h_lo, None, HALF_OFF, sb, ql)
            + eval_discrete_block32(w_hi, h_hi, None, HALF_OFF, sb, qh)
    };
    let mut best_sc = init_scale_byte;
    let mut best_ql = *init_q_lo;
    let mut best_qh = *init_q_hi;
    let mut best_loss = eval_pair(best_sc, &best_ql, &best_qh);
    if init_scale_byte == 0 || cfg.steps == 0 {
        return (best_sc, best_ql, best_qh);
    }

    let s0 = (ue5m3_to_f32(init_scale_byte) as f64).max(f64::MIN_POSITIVE);
    let mut log_s = s0.ln().clamp(LOG_MIN_UE5M3, LOG_MAX_UE5M3);
    let mut logits = [[0.0f64; K]; 64];
    for i in 0..32 {
        let wl = (w_lo[i] as f64) / s0;
        let wh = (w_hi[i] as f64) / s0;
        for c in 0..K {
            let g = c as f64 - HALF_OFF;
            let dl = wl - g;
            let dh = wh - g;
            logits[i][c] = -2.0 * dl * dl + if c as u8 == init_q_lo[i] { 0.35 } else { 0.0 };
            logits[32 + i][c] = -2.0 * dh * dh + if c as u8 == init_q_hi[i] { 0.35 } else { 0.0 };
        }
    }

    let mut m_l = [[0.0f64; K]; 64];
    let mut v_l = [[0.0f64; K]; 64];
    let mut m_s = 0.0f64;
    let mut v_s = 0.0f64;
    let beta1 = 0.9f64;
    let beta2 = 0.999f64;
    let eps = 1e-8f64;
    let mut rng = block_seed ^ cfg.seed;

    let steps = cfg.steps.max(1);
    let tau_ratio = (cfg.tau_end / cfg.tau_start.max(1e-9)).max(1e-6);
    let mut probs = [[0.0f64; K]; 64];
    let mut g_bar = [0.0f64; 64];
    let mut e_lo = [0.0f64; 32];
    let mut e_hi = [0.0f64; 32];
    let mut r_lo = [0.0f64; 32];
    let mut r_hi = [0.0f64; 32];

    for t in 0..steps {
        let frac = if steps > 1 {
            (t as f64) / ((steps - 1) as f64)
        } else {
            1.0
        };
        let tau = (cfg.tau_start * tau_ratio.powf(frac)).max(1e-4);
        let inv_tau = 1.0 / tau;
        let sigma = cfg.gumbel_scale * (1.0 - (t as f64) / (steps as f64));
        let s = log_s.exp();

        for i in 0..64 {
            let mut max_z = f64::NEG_INFINITY;
            let mut z = [0.0f64; K];
            for c in 0..K {
                let gumb = if sigma > 0.0 {
                    sigma * sample_gumbel(&mut rng)
                } else {
                    0.0
                };
                let v = (logits[i][c] + gumb) * inv_tau;
                z[c] = v;
                if v > max_z {
                    max_z = v;
                }
            }
            let mut sum_e = 0.0f64;
            for c in 0..K {
                let ev = (z[c] - max_z).exp();
                probs[i][c] = ev;
                sum_e += ev;
            }
            let inv_sum = 1.0 / sum_e.max(1e-30);
            let mut gb = 0.0f64;
            for (c, prob) in probs[i].iter_mut().enumerate().take(K) {
                let p = *prob * inv_sum;
                *prob = p;
                gb += p * (c as f64 - HALF_OFF);
            }
            g_bar[i] = gb;
            if i < 32 {
                e_lo[i] = s * gb - (w_lo[i] as f64);
            } else {
                e_hi[i - 32] = s * gb - (w_hi[i - 32] as f64);
            }
        }

        let _ = block32_loss(&e_lo, h_lo, None, &mut r_lo);
        let _ = block32_loss(&e_hi, h_hi, None, &mut r_hi);

        let t1 = (t + 1) as i32;
        let bc1 = 1.0 - beta1.powi(t1);
        let bc2 = 1.0 - beta2.powi(t1);
        let s_over_tau = s * inv_tau;
        let mut grad_log_s = 0.0f64;

        for i in 0..64 {
            let ri = if i < 32 { r_lo[i] } else { r_hi[i - 32] };
            let gbi = g_bar[i];
            grad_log_s += ri * gbi;
            for c in 0..K {
                let g_ic = s_over_tau * ri * probs[i][c] * ((c as f64 - HALF_OFF) - gbi);
                m_l[i][c] = beta1 * m_l[i][c] + (1.0 - beta1) * g_ic;
                v_l[i][c] = beta2 * v_l[i][c] + (1.0 - beta2) * g_ic * g_ic;
                let mh = m_l[i][c] / bc1;
                let vh = v_l[i][c] / bc2;
                logits[i][c] -= cfg.lr_logits * mh / (vh.sqrt() + eps);
            }
        }
        grad_log_s *= s;
        m_s = beta1 * m_s + (1.0 - beta1) * grad_log_s;
        v_s = beta2 * v_s + (1.0 - beta2) * grad_log_s * grad_log_s;
        log_s = (log_s - cfg.lr_scale * (m_s / bc1) / ((v_s / bc2).sqrt() + eps))
            .clamp(LOG_MIN_UE5M3, LOG_MAX_UE5M3);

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
            let sb = f32_to_ue5m3(log_s.exp() as f32).max(8);
            let lo = sb.saturating_sub(1).max(8);
            let hi = sb.saturating_add(1);
            for cand_sb in lo..=hi {
                let l = eval_pair(cand_sb, &c_ql, &c_qh);
                if l < best_loss {
                    best_loss = l;
                    best_sc = cand_sb;
                    best_ql = c_ql;
                    best_qh = c_qh;
                }
            }
        }
    }

    // Final paired discrete coordinate polish with shared scale.
    if best_sc != 0 {
        for _pass in 0..3 {
            polish_block32_codes_fixed_scale(
                w_lo,
                h_lo,
                None,
                HALF_OFF,
                MAX_CODE,
                best_sc,
                &mut best_ql,
            );
            polish_block32_codes_fixed_scale(
                w_hi,
                h_hi,
                None,
                HALF_OFF,
                MAX_CODE,
                best_sc,
                &mut best_qh,
            );
            best_loss = eval_pair(best_sc, &best_ql, &best_qh);
            let lo = best_sc.saturating_sub(3).max(8);
            let hi = best_sc.saturating_add(3);
            for cand_sb in lo..=hi {
                let l = eval_pair(cand_sb, &best_ql, &best_qh);
                if l < best_loss {
                    best_loss = l;
                    best_sc = cand_sb;
                }
            }
        }
    }
    (best_sc, best_ql, best_qh)
}

#[allow(clippy::too_many_arguments)]
fn gsq_quantize_fwht_codes_diag(
    weights: &[f32],
    rows: usize,
    cols: usize,
    diag_opt: Option<&[f32]>,
    half_offset: f32,
    max_code: u8,
    rms_scale_mult: f32,
    cfg: &GsqConfig,
) -> Result<(Vec<u8>, Vec<u8>)> {
    let (mut all_scales, mut all_codes) = block32_diag_ldlq_quantize_fwht_codes(
        weights,
        rows,
        cols,
        diag_opt,
        half_offset,
        max_code,
        rms_scale_mult,
        true,
    )?;
    let bpr = cols / 32;
    let blocks = diag_opt.map(block32_diag_rotated_blocks);

    all_scales
        .par_chunks_mut(bpr)
        .zip(all_codes.par_chunks_mut(cols))
        .enumerate()
        .for_each(|(row, (sc_row, q_row))| {
            let src_row = &weights[row * cols..(row + 1) * cols];
            let mut w_rot = [0.0f32; 32];
            let mut init_q = [0u8; 32];
            for (b, sc_slot) in sc_row.iter_mut().enumerate().take(bpr) {
                let c0 = b * 32;
                w_rot.copy_from_slice(&src_row[c0..c0 + 32]);
                fwht_block32_inplace(&mut w_rot);
                init_q.copy_from_slice(&q_row[c0..c0 + 32]);
                let h_blk = blocks.as_ref().map(|blks| &blks[b].0);
                let mut init_sb = *sc_slot;
                let max_code_f = max_code as f32;
                let mut init_loss = eval_discrete_block32(
                    &w_rot,
                    h_blk,
                    None,
                    half_offset as f64,
                    init_sb,
                    &init_q,
                );
                polish_block32_discrete(
                    &w_rot,
                    h_blk,
                    None,
                    half_offset as f64,
                    max_code,
                    &mut init_sb,
                    &mut init_q,
                    &mut init_loss,
                );
                // Also evaluate and polish Hessian-weighted RTN scale/codes so GSQ never starts
                // worse than an imatrix RTN+CD basin (e.g., on 4-bit blocks where sequential LDLQ
                // shifts codes into a slightly higher-loss local minimum).
                if let Some(h) = h_blk {
                    let mut sum_sq = 0.0f32;
                    let mut amax = 0.0f32;
                    for &v in &w_rot {
                        sum_sq += v * v;
                        amax = amax.max(v.abs());
                    }
                    let rms = (sum_sq / 32.0).sqrt();
                    let mut rtn_sb =
                        search_best_ue5m3_byte(rms * rms_scale_mult, amax / half_offset, |s| {
                            let inv_s = if s > 0.0 { 1.0 / s } else { 0.0 };
                            let mut e_blk = [0.0f64; 32];
                            for k in 0..32 {
                                let q = (w_rot[k] * inv_s + half_offset)
                                    .round()
                                    .clamp(0.0, max_code_f);
                                let dq = (q - half_offset) * s;
                                e_blk[k] = (dq - w_rot[k]) as f64;
                            }
                            let mut loss = 0.0f64;
                            for k in 0..32 {
                                let row_h = &h[k * 32..(k + 1) * 32];
                                let mut h_e = 0.0f64;
                                for m in 0..32 {
                                    h_e += row_h[m] * e_blk[m];
                                }
                                loss += e_blk[k] * h_e;
                            }
                            loss as f32
                        });
                    let s_rtn = ue5m3_to_f32(rtn_sb);
                    let inv_rtn = if s_rtn > 0.0 { 1.0 / s_rtn } else { 0.0 };
                    let mut rtn_q = [0u8; 32];
                    for k in 0..32 {
                        rtn_q[k] = (w_rot[k] * inv_rtn + half_offset)
                            .round()
                            .clamp(0.0, max_code_f) as u8;
                    }
                    let mut rtn_loss = eval_discrete_block32(
                        &w_rot,
                        h_blk,
                        None,
                        half_offset as f64,
                        rtn_sb,
                        &rtn_q,
                    );
                    polish_block32_discrete(
                        &w_rot,
                        h_blk,
                        None,
                        half_offset as f64,
                        max_code,
                        &mut rtn_sb,
                        &mut rtn_q,
                        &mut rtn_loss,
                    );
                    if rtn_loss < init_loss {
                        init_sb = rtn_sb;
                        init_q = rtn_q;
                    }
                }
                let b_seed = ((row as u64) << 32) ^ (b as u64) ^ 0xA5A5_5A5A;
                let (sb, q_opt) = gsq_optimize_block32(
                    &w_rot,
                    h_blk,
                    None,
                    half_offset,
                    max_code,
                    init_sb,
                    &init_q,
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
        .for_each(|(row, (sc_row, q_row))| {
            let mut w_rot = vec![0.0f32; cols];
            w_rot.copy_from_slice(&weights[row * cols..(row + 1) * cols]);
            for b in 0..bpr {
                fwht_block32_inplace(&mut w_rot[b * 32..(b + 1) * 32]);
            }
            let mut err_row = vec![0.0f64; cols];
            for (b, &sb) in sc_row.iter().enumerate().take(bpr) {
                let s = ue5m3_to_f32(sb) as f64;
                let c0 = b * 32;
                for k in 0..32 {
                    let c = c0 + k;
                    err_row[c] = (q_row[c] as f64 - half_off) * s - (w_rot[c] as f64);
                }
            }

            let mut w_blk = [0.0f32; 32];
            let mut init_q = [0u8; 32];
            let mut cross = [0.0f64; 32];

            for pass in 0..2u64 {
                for (b, h_blk) in h_blks.iter().enumerate().take(bpr) {
                    let c0 = b * 32;
                    w_blk.copy_from_slice(&w_rot[c0..c0 + 32]);
                    init_q.copy_from_slice(&q_row[c0..c0 + 32]);
                    for (k, cross_slot) in cross.iter_mut().enumerate() {
                        let h_row = &h_rot.data[(c0 + k) * cols..(c0 + k + 1) * cols];
                        let mut sum = 0.0f64;
                        for j in 0..c0 {
                            sum += h_row[j] * err_row[j];
                        }
                        for j in (c0 + 32)..cols {
                            sum += h_row[j] * err_row[j];
                        }
                        *cross_slot = sum;
                    }
                    let old_loss = eval_discrete_block32(
                        &w_blk,
                        Some(h_blk),
                        Some(&cross),
                        half_off,
                        sc_row[b],
                        &init_q,
                    );
                    let b_seed = (pass << 48) ^ ((row as u64) << 24) ^ (b as u64) ^ 0x51A7_9C3D;
                    let (new_sb, new_q) = gsq_optimize_block32(
                        &w_blk,
                        Some(h_blk),
                        Some(&cross),
                        half_offset,
                        max_code,
                        sc_row[b],
                        &init_q,
                        cfg,
                        b_seed,
                    );
                    let new_loss = eval_discrete_block32(
                        &w_blk,
                        Some(h_blk),
                        Some(&cross),
                        half_off,
                        new_sb,
                        &new_q,
                    );
                    if new_loss < old_loss {
                        sc_row[b] = new_sb;
                        q_row[c0..c0 + 32].copy_from_slice(&new_q);
                        let s = ue5m3_to_f32(new_sb) as f64;
                        for (k, &nq) in new_q.iter().enumerate() {
                            let c = c0 + k;
                            err_row[c] = (nq as f64 - half_off) * s - (w_rot[c] as f64);
                        }
                    }
                }
            }
        });

    Ok((all_scales, all_codes))
}

fn pack_uprog24(rows: usize, cols: usize, raw_sc: &[u8], codes: &[u8]) -> RepackedUProg24 {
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
    let bpr32 = cols / 32;
    let bpr64 = cols / 64;
    let blocks = diag_opt.map(block32_diag_rotated_blocks);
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
                let h_lo = blocks.as_ref().map(|blks| &blks[b * 2].0);
                let h_hi = blocks.as_ref().map(|blks| &blks[b * 2 + 1].0);
                let init_sb = search_best_ue5m3_byte(rms * 0.996, amax / 1.5, |s| {
                    let inv_s = if s > 0.0 { 1.0 / s } else { 0.0 };
                    let mut ql = [0u8; 32];
                    let mut qh = [0u8; 32];
                    for i in 0..32 {
                        ql[i] = (w_lo[i] * inv_s + 1.5).round().clamp(0.0, 3.0) as u8;
                        qh[i] = (w_hi[i] * inv_s + 1.5).round().clamp(0.0, 3.0) as u8;
                    }
                    let sb_tmp = f32_to_ue5m3(s);
                    (eval_discrete_block32(&w_lo, h_lo, None, 1.5, sb_tmp, &ql)
                        + eval_discrete_block32(&w_hi, h_hi, None, 1.5, sb_tmp, &qh))
                        as f32
                });
                let s_eff = ue5m3_to_f32(init_sb);
                let inv_s = if s_eff > 0.0 { 1.0 / s_eff } else { 0.0 };
                let mut ql = [0u8; 32];
                let mut qh = [0u8; 32];
                for i in 0..32 {
                    ql[i] = (w_lo[i] * inv_s + 1.5).round().clamp(0.0, 3.0) as u8;
                    qh[i] = (w_hi[i] * inv_s + 1.5).round().clamp(0.0, 3.0) as u8;
                }
                let b_seed = ((row as u64) << 32) ^ (b as u64) ^ 0x642B_A5A5;
                let (opt_sb, opt_ql, opt_qh) =
                    gsq_optimize_block64(&w_lo, &w_hi, h_lo, h_hi, init_sb, &ql, &qh, cfg, b_seed);
                *sc_slot = opt_sb;
                q_row[b * 64..b * 64 + 32].copy_from_slice(&opt_ql);
                q_row[b * 64 + 32..(b + 1) * 64].copy_from_slice(&opt_qh);
            }
        });

    let _ = bpr32;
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

#[cfg(test)]
mod tests {
    use super::*;
    use crate::core::block_ldlq::{quantize_u2_i8_block_ldlq, quantize_u3_sliced_block_ldlq};
    use crate::core::rowquad::{
        dequantize_u2_i8_64_row, dequantize_u2_i8_row, dequantize_u3_sliced_row,
        dequantize_uprog24_row, dequantize_uspq3_ldlq_row, quantize_u2_i8_64_with_imatrix,
        quantize_u2_i8_with_imatrix, quantize_u3_sliced_with_imatrix,
        quantize_uprog24_with_imatrix, quantize_uspq3_ldlq_with_imatrix,
    };

    fn make_spiky_weights_and_diag(rows: usize, cols: usize) -> (Vec<f32>, Vec<f32>) {
        let mut w = vec![0.0f32; rows * cols];
        let mut state = 0xDEAD_BEEF_1234_5678u64;
        for (i, slot) in w.iter_mut().enumerate() {
            let u = ((splitmix64(&mut state) >> 40) as f32) / 16_777_216.0 - 0.5;
            *slot = u * 0.4 + if i % 19 == 0 { u * 1.4 } else { 0.0 };
        }
        let diag: Vec<f32> = (0..cols)
            .map(|c| {
                if c % 32 == 3 {
                    80.0
                } else if c % 7 == 0 {
                    12.0
                } else {
                    1.0
                }
            })
            .collect();
        (w, diag)
    }

    #[test]
    fn gsq_diag_beats_imatrix_and_matches_or_beats_ldlq_on_spiky_channels() {
        let (rows, cols) = (8usize, 128usize);
        let (w, diag) = make_spiky_weights_and_diag(rows, cols);
        let h_diag = HessianMatrix::from_diagonal(&diag, 64.0).normalized();
        let cfg = GsqConfig::default();

        let mut rec_a = vec![0.0f32; rows * cols];
        let mut rec_b = vec![0.0f32; rows * cols];

        // DQ2
        let im2 = quantize_u2_i8_with_imatrix(&w, rows, cols, Some(&diag)).unwrap();
        let gsq2 = quantize_u2_i8_gsq(&w, rows, cols, Some(&diag), &cfg).unwrap();
        for r in 0..rows {
            dequantize_u2_i8_row(&im2, r, &mut rec_a[r * cols..(r + 1) * cols]).unwrap();
            dequantize_u2_i8_row(&gsq2, r, &mut rec_b[r * cols..(r + 1) * cols]).unwrap();
        }
        let d2_im = h_diag.normalized_trace_distortion(&w, &rec_a, rows);
        let d2_gsq = h_diag.normalized_trace_distortion(&w, &rec_b, rows);
        assert!(d2_gsq <= d2_im, "DQ2 gsq={d2_gsq:.6} > imatrix={d2_im:.6}");

        // DQ2_64
        let im2_64 = quantize_u2_i8_64_with_imatrix(&w, rows, cols, Some(&diag)).unwrap();
        let gsq2_64 = quantize_u2_i8_64_gsq(&w, rows, cols, Some(&diag), &cfg).unwrap();
        for r in 0..rows {
            dequantize_u2_i8_64_row(&im2_64, r, &mut rec_a[r * cols..(r + 1) * cols]).unwrap();
            dequantize_u2_i8_64_row(&gsq2_64, r, &mut rec_b[r * cols..(r + 1) * cols]).unwrap();
        }
        let d264_im = h_diag.normalized_trace_distortion(&w, &rec_a, rows);
        let d264_gsq = h_diag.normalized_trace_distortion(&w, &rec_b, rows);
        assert!(
            d264_gsq <= d264_im,
            "DQ2_64 gsq={d264_gsq:.6} > imatrix={d264_im:.6}"
        );

        // DQ3
        let im3 = quantize_u3_sliced_with_imatrix(&w, rows, cols, Some(&diag)).unwrap();
        let gsq3 = quantize_u3_sliced_gsq(&w, rows, cols, Some(&diag), &cfg).unwrap();
        for r in 0..rows {
            dequantize_u3_sliced_row(&im3, r, &mut rec_a[r * cols..(r + 1) * cols], false).unwrap();
            dequantize_u3_sliced_row(&gsq3, r, &mut rec_b[r * cols..(r + 1) * cols], false)
                .unwrap();
        }
        let d3_im = h_diag.normalized_trace_distortion(&w, &rec_a, rows);
        let d3_gsq = h_diag.normalized_trace_distortion(&w, &rec_b, rows);
        assert!(d3_gsq <= d3_im, "DQ3 gsq={d3_gsq:.6} > imatrix={d3_im:.6}");

        // DQ3X
        let im3x = quantize_uspq3_ldlq_with_imatrix(&w, rows, cols, Some(&diag)).unwrap();
        let gsq3x = quantize_uspq3_ldlq_gsq(&w, rows, cols, Some(&diag), &cfg).unwrap();
        for r in 0..rows {
            dequantize_uspq3_ldlq_row(&im3x, r, &mut rec_a[r * cols..(r + 1) * cols]).unwrap();
            dequantize_uspq3_ldlq_row(&gsq3x, r, &mut rec_b[r * cols..(r + 1) * cols]).unwrap();
        }
        let d3x_im = h_diag.normalized_trace_distortion(&w, &rec_a, rows);
        let d3x_gsq = h_diag.normalized_trace_distortion(&w, &rec_b, rows);
        assert!(
            d3x_gsq <= d3x_im,
            "DQ3X gsq={d3x_gsq:.6} > imatrix={d3x_im:.6}"
        );

        // DQ4
        let im4 = quantize_uprog24_with_imatrix(&w, rows, cols, Some(&diag)).unwrap();
        let gsq4 = quantize_uprog24_gsq(&w, rows, cols, Some(&diag), &cfg).unwrap();
        for r in 0..rows {
            dequantize_uprog24_row(&im4, r, &mut rec_a[r * cols..(r + 1) * cols], false).unwrap();
            dequantize_uprog24_row(&gsq4, r, &mut rec_b[r * cols..(r + 1) * cols], false).unwrap();
        }
        let d4_im = h_diag.normalized_trace_distortion(&w, &rec_a, rows);
        let d4_gsq = h_diag.normalized_trace_distortion(&w, &rec_b, rows);
        assert!(d4_gsq <= d4_im, "DQ4 gsq={d4_gsq:.6} > imatrix={d4_im:.6}");
    }

    #[test]
    fn gsq_hessian_beats_block_ldlq_and_diag_on_correlated_hessian() {
        let (rows, cols) = (8usize, 128usize);
        let n_tokens = 256usize;
        let mut x = vec![0.0f32; n_tokens * cols];
        let mut state = 0x1234_5678_9ABC_DEF0u64;
        for t in 0..n_tokens {
            let f0 = (((splitmix64(&mut state) >> 40) as f32) / 16_777_216.0 - 0.5) * 4.0;
            let f1 = (((splitmix64(&mut state) >> 40) as f32) / 16_777_216.0 - 0.5) * 4.0;
            for c in 0..cols {
                let noise = ((splitmix64(&mut state) >> 40) as f32) / 16_777_216.0 - 0.5;
                x[t * cols + c] = if c % 4 == 0 {
                    f0
                } else if c % 4 == 1 {
                    0.92 * f0 + 0.1 * f1
                } else {
                    0.5 * f1 + noise * 0.4
                };
            }
        }
        let mut h = HessianMatrix::zeros(cols);
        h.accumulate_activations(&x, n_tokens).unwrap();
        let h_norm = h.normalized();
        let h_rot = h.rotate_fwht32().unwrap();
        let diag: Vec<f32> = (0..cols)
            .map(|c| (h.data[c * cols + c] / h.token_count) as f32)
            .collect();
        let w: Vec<f32> = (0..rows * cols)
            .map(|i| ((i as f32) * 0.13).sin() * 0.25 + ((i as f32) * 0.07).cos() * 0.12)
            .collect();
        let cfg = GsqConfig::default();

        let q2_diag = quantize_u2_i8_with_imatrix(&w, rows, cols, Some(&diag)).unwrap();
        let q2_ldlq = quantize_u2_i8_block_ldlq(&w, rows, cols, &h_rot, true).unwrap();
        let q2_gsq = quantize_u2_i8_gsq_hessian(&w, rows, cols, &h_rot, &cfg).unwrap();
        let mut rec_d = vec![0.0f32; rows * cols];
        let mut rec_l = vec![0.0f32; rows * cols];
        let mut rec_g = vec![0.0f32; rows * cols];
        for r in 0..rows {
            dequantize_u2_i8_row(&q2_diag, r, &mut rec_d[r * cols..(r + 1) * cols]).unwrap();
            dequantize_u2_i8_row(&q2_ldlq, r, &mut rec_l[r * cols..(r + 1) * cols]).unwrap();
            dequantize_u2_i8_row(&q2_gsq, r, &mut rec_g[r * cols..(r + 1) * cols]).unwrap();
        }
        let d2_d = h_norm.normalized_trace_distortion(&w, &rec_d, rows);
        let d2_l = h_norm.normalized_trace_distortion(&w, &rec_l, rows);
        let d2_g = h_norm.normalized_trace_distortion(&w, &rec_g, rows);
        eprintln!("DQ2 corr-H distortion: diag={d2_d:.6} ldlq={d2_l:.6} gsq={d2_g:.6}");
        assert!(d2_g < d2_d, "DQ2 GSQ {d2_g:.6} must beat diag {d2_d:.6}");
        assert!(
            d2_g <= d2_l + 1e-9,
            "DQ2 GSQ {d2_g:.6} must be <= LDLQ {d2_l:.6}"
        );

        let q3_diag = quantize_u3_sliced_with_imatrix(&w, rows, cols, Some(&diag)).unwrap();
        let q3_ldlq = quantize_u3_sliced_block_ldlq(&w, rows, cols, &h_rot, true).unwrap();
        let q3_gsq = quantize_u3_sliced_gsq_hessian(&w, rows, cols, &h_rot, &cfg).unwrap();
        for r in 0..rows {
            dequantize_u3_sliced_row(&q3_diag, r, &mut rec_d[r * cols..(r + 1) * cols], false)
                .unwrap();
            dequantize_u3_sliced_row(&q3_ldlq, r, &mut rec_l[r * cols..(r + 1) * cols], false)
                .unwrap();
            dequantize_u3_sliced_row(&q3_gsq, r, &mut rec_g[r * cols..(r + 1) * cols], false)
                .unwrap();
        }
        let d3_d = h_norm.normalized_trace_distortion(&w, &rec_d, rows);
        let d3_l = h_norm.normalized_trace_distortion(&w, &rec_l, rows);
        let d3_g = h_norm.normalized_trace_distortion(&w, &rec_g, rows);
        eprintln!("DQ3 corr-H distortion: diag={d3_d:.6} ldlq={d3_l:.6} gsq={d3_g:.6}");
        assert!(d3_g < d3_d, "DQ3 GSQ {d3_g:.6} must beat diag {d3_d:.6}");
        assert!(
            d3_g <= d3_l + 1e-9,
            "DQ3 GSQ {d3_g:.6} must be <= LDLQ {d3_l:.6}"
        );
    }

    #[test]
    fn gsq_deterministic_across_repeated_runs() {
        let (rows, cols) = (4usize, 64usize);
        let (w, diag) = make_spiky_weights_and_diag(rows, cols);
        let cfg = GsqConfig::default();
        let a = quantize_u3_sliced_gsq(&w, rows, cols, Some(&diag), &cfg).unwrap();
        let b = quantize_u3_sliced_gsq(&w, rows, cols, Some(&diag), &cfg).unwrap();
        assert_eq!(a.plane_b2, b.plane_b2);
        assert_eq!(a.plane_b1, b.plane_b1);
        assert_eq!(a.scales, b.scales);
    }
}
