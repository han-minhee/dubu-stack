//! Pure-Rust Gumbel-Softmax Quantization (GSQ) optimizer for FWHT-32 Row-Quad blocks.
//!
//! Jointly optimizes discrete offset-binary code assignments and per-block `UE5M3` scales
//! against exact rotated-domain Hessian reconstruction loss using annealed Gumbel-Softmax
//! relaxation followed by discrete coordinate-descent and scale-neighborhood polishing.

use std::sync::LazyLock;

use rayon::prelude::*;

#[cfg(target_arch = "x86_64")]
use crate::core::block_ldlq::has_avx2_fma;
use crate::core::block_ldlq::{
    DiagBlock32, HessianMatrix, axpy4_f64, block_ldlq_quantize_fwht_codes, block32_diag_blocks,
    block32_upper_factors, dense_block32_loss_and_grad_f64, dense_block32_matvec_f64,
    dense_block32_quad_loss_f64, diag_block32_grad_f32, diag_block32_loss_and_grad_f64,
    diag_block32_loss_only_f32, diag_block32_matvec_f64, fast_round_clamp_u8, pack_codes_b1,
    pack_codes_b2, pack_codes_b4, rank1_update32_f64,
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

const LOG_MIN_UE5M3_F32: f32 = -11.090_355; // ln(2^-16)
const LOG_MAX_UE5M3_F32: f32 = 10.332_669; // ln(30720.0)
const MAX_WINDOW: usize = 8;

/// Stratified 256-entry inverse-CDF Gumbel lookup table (`-ln(-ln((i + 0.5) / 256))`).
/// Allows sampling 8 independent Gumbel variates from a single `splitmix64` call with zero `ln()`.
static GUMBEL_LUT: LazyLock<[f32; 256]> = LazyLock::new(|| {
    let mut lut = [0.0f32; 256];
    for (i, slot) in lut.iter_mut().enumerate() {
        let u = (i as f64 + 0.5) / 256.0;
        *slot = (-(-u.ln()).ln()) as f32;
    }
    lut
});

#[inline(always)]
fn splitmix64(state: &mut u64) -> u64 {
    *state = state.wrapping_add(0x9E37_79B9_7F4A_7C15);
    let mut z = *state;
    z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
    z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
    z ^ (z >> 31)
}

/// Branchless, `libm`-free polynomial `exp(x)` for `x <= 0.0` (max rel err `< 2e-6`, pure SIMD).
///
/// Shifts `y = x * log2(e) in [-28.854, 0.0]` by `+32.0` so integer truncation equals `floor`
/// without calling `libm::floorf` on baseline x86-64 SSE2 targets.
#[inline(always)]
#[allow(clippy::approx_constant, clippy::excessive_precision)]
fn fast_exp_neg_f32(x: f32) -> f32 {
    let xc = x.clamp(-20.0, 0.0);
    let y_pos = xc * std::f32::consts::LOG2_E + 32.0; // strictly in [3.146, 32.0]
    let k_pos = y_pos as i32; // exact floor(y) + 32 via single CVTTPS2DQ
    let f = y_pos - (k_pos as f32); // in [0.0, 1.0)
    let pow2_k = f32::from_bits(((k_pos + 95) as u32) << 23); // 2^(floor(y))
    let p = 1.0
        + f * (0.693_147_2
            + f * (0.240_226_51
                + f * (0.055_504_11 + f * (0.009_618_13 + f * (0.001_333_36 + f * 0.000_170_71)))));
    pow2_k * p
}

/// Abstracted 32×32 rotated Hessian operator supporting `O(32)` identity, `O(32 log 32)` diagonal
/// FWHT-32 + contiguous rank-1 updates, and general dense symmetric `32×32` blocks.
#[derive(Clone, Copy)]
enum BlockH<'a> {
    Identity,
    Diag(&'a DiagBlock32),
    Dense(&'a [f64; 1024]),
}

impl<'a> BlockH<'a> {
    #[inline(always)]
    fn matvec_f64(self, v: &[f64; 32], out: &mut [f64; 32]) {
        match self {
            BlockH::Identity => *out = *v,
            BlockH::Diag(db) => diag_block32_matvec_f64(v, &db.d_scaled_f64, out),
            BlockH::Dense(h64) => dense_block32_matvec_f64(h64, v, out),
        }
    }

    #[inline(always)]
    fn loss_and_grad_f64(
        self,
        e: &[f64; 32],
        cross: Option<&[f64; 32]>,
        r_out: &mut [f64; 32],
    ) -> f64 {
        match self {
            BlockH::Identity => {
                let mut loss = 0.0f64;
                if let Some(c) = cross {
                    for i in 0..32 {
                        let ci = c[i];
                        r_out[i] = e[i] + ci;
                        loss += e[i] * (e[i] + 2.0 * ci);
                    }
                } else {
                    for i in 0..32 {
                        r_out[i] = e[i];
                        loss += e[i] * e[i];
                    }
                }
                loss
            }
            BlockH::Diag(db) => {
                let base_loss = diag_block32_loss_and_grad_f64(e, &db.d_scaled_f64, r_out);
                if let Some(c) = cross {
                    let mut extra = 0.0f64;
                    for i in 0..32 {
                        let ci = c[i];
                        r_out[i] += ci;
                        extra += 2.0 * e[i] * ci;
                    }
                    base_loss + extra
                } else {
                    base_loss
                }
            }
            BlockH::Dense(h64) => dense_block32_loss_and_grad_f64(h64, e, cross, r_out),
        }
    }

    #[inline(always)]
    fn grad_f32(self, e: &[f32; 32], cross: Option<&[f64; 32]>, r_out: &mut [f32; 32]) {
        match self {
            BlockH::Identity => {
                if let Some(c) = cross {
                    for i in 0..32 {
                        r_out[i] = (e[i] as f64 + c[i]) as f32;
                    }
                } else {
                    *r_out = *e;
                }
            }
            BlockH::Diag(db) => {
                diag_block32_grad_f32(e, &db.d_scaled_f32, r_out);
                if let Some(c) = cross {
                    for i in 0..32 {
                        r_out[i] += c[i] as f32;
                    }
                }
            }
            BlockH::Dense(h64) => {
                // Keep dense correlated-Hessian matvec + cross cancellation in exact f64 (SIMD).
                let mut e64 = [0.0f64; 32];
                for i in 0..32 {
                    e64[i] = e[i] as f64;
                }
                let mut r64 = [0.0f64; 32];
                dense_block32_matvec_f64(h64, &e64, &mut r64);
                if let Some(c) = cross {
                    for i in 0..32 {
                        r_out[i] = (r64[i] + c[i]) as f32;
                    }
                } else {
                    for i in 0..32 {
                        r_out[i] = r64[i] as f32;
                    }
                }
            }
        }
    }

    #[inline(always)]
    fn diag_k(self, k: usize) -> f64 {
        match self {
            BlockH::Identity => 1.0,
            BlockH::Diag(db) => db.d_mean,
            BlockH::Dense(h64) => h64[k * 32 + k],
        }
    }

    /// Contiguous symmetric rank-1 residual update `r += delta * H[:, k]` (`H` is symmetric).
    #[inline(always)]
    fn rank1_update_r(self, r: &mut [f64; 32], k: usize, delta: f64) {
        match self {
            BlockH::Identity => r[k] += delta,
            BlockH::Diag(db) => rank1_update32_f64(r, &db.h_blk[k * 32..(k + 1) * 32], delta),
            BlockH::Dense(h64) => rank1_update32_f64(r, &h64[k * 32..(k + 1) * 32], delta),
        }
    }
}

/// Precomputed per-block invariants for `O(1)` exact quadratic scale evaluation & residual refresh.
#[derive(Clone, Copy)]
struct BlockPrecomp {
    w64: [f64; 32],
    h_w: [f64; 32],
    /// `w^T H w - 2 * w^T cross` (constant offset for `e = s * g - w`).
    const_c: f64,
}

impl BlockPrecomp {
    #[inline]
    fn new(w_rot: &[f32; 32], h: BlockH<'_>, cross: Option<&[f64; 32]>) -> Self {
        let mut w64 = [0.0f64; 32];
        for i in 0..32 {
            w64[i] = w_rot[i] as f64;
        }
        let mut h_w = [0.0f64; 32];
        h.matvec_f64(&w64, &mut h_w);
        let mut const_c = 0.0f64;
        if let Some(c) = cross {
            for i in 0..32 {
                const_c += w64[i] * (h_w[i] - 2.0 * c[i]);
            }
        } else {
            for i in 0..32 {
                const_c += w64[i] * h_w[i];
            }
        }
        Self { w64, h_w, const_c }
    }
}

/// Exact 1D quadratic coefficients `(A, B)` and `h_g = H * g` for `loss(s) = A*s^2 - 2*B*s + C`.
#[inline]
fn quad_coeffs_block32(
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
fn eval_discrete_block32_fast(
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
fn snap_scale_quad(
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
fn polish_block32_codes_with_r(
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
fn polish_block32_discrete_fast(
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
fn gsq_optimize_block32_fast(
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
fn gsq_relax_block32_dispatch_k4(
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
fn gsq_relax_block32_dispatch_k8(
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

#[cfg(target_arch = "x86_64")]
mod gsq_simd_x86 {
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
                        let (cand_sb, cand_loss) = snap_scale_quad(
                            pre,
                            h,
                            cross,
                            half_off_f64,
                            sb,
                            1,
                            &cand_q,
                            &mut h_g_tmp,
                        );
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
                        let (cand_sb, cand_loss) = snap_scale_quad(
                            pre,
                            h,
                            cross,
                            half_off_f64,
                            sb,
                            1,
                            &cand_q,
                            &mut h_g_tmp,
                        );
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
                    logits[base + c] =
                        -2.0 * dl * dl + if c as u8 == floor_ql[i] { 0.35 } else { 0.0 };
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
}

#[cfg(target_arch = "aarch64")]
mod gsq_simd_neon {
    use super::*;
    use std::arch::aarch64::*;

    #[target_feature(enable = "neon")]
    #[inline]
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
                        let (cand_sb, cand_loss) = snap_scale_quad(
                            pre,
                            h,
                            cross,
                            half_off_f64,
                            sb,
                            1,
                            &cand_q,
                            &mut h_g_tmp,
                        );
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
                        let upd =
                            vdivq_f32(vmulq_f32(v_step_lr, ml), vaddq_f32(vsqrtq_f32(vl), v_eps));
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
                        let (cand_sb, cand_loss) = snap_scale_quad(
                            pre,
                            h,
                            cross,
                            half_off_f64,
                            sb,
                            1,
                            &cand_q,
                            &mut h_g_tmp,
                        );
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
}

/// Const-specialized `f32` SIMD-friendly annealed Gumbel-Softmax relaxation loop with exact `f64`
/// quadratic discrete checkpoints and early exit on convergence.
#[allow(clippy::too_many_arguments)]
fn gsq_relax_block32<const K: usize>(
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

#[inline]
#[allow(clippy::too_many_arguments)]
fn snap_scale_pair_quad(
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
fn gsq_optimize_block64(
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

    #[test]
    fn fast_exp_and_quadratic_scale_snap_accuracy_and_monotonicity() {
        // Verify branchless fast_exp_neg_f32 accuracy on [-20, 0].
        for step in 0..=200 {
            let x = -(step as f32) * 0.1;
            let exact = x.exp();
            let approx = fast_exp_neg_f32(x);
            let rel = (approx - exact).abs() / exact.max(1e-7);
            assert!(
                rel < 2e-5,
                "fast_exp_neg_f32({x})={approx} vs exact={exact} (rel={rel})"
            );
        }

        // Verify snap_scale_quad matches exact global optimum over all non-zero UE5M3 bytes.
        let (w, diag) = make_spiky_weights_and_diag(1, 32);
        let mut w_rot = [0.0f32; 32];
        w_rot.copy_from_slice(&w);
        fwht_block32_inplace(&mut w_rot);
        let blks = block32_diag_blocks(&diag);
        let h = BlockH::Diag(&blks[0]);
        let pre = BlockPrecomp::new(&w_rot, h, None);
        let init_sb = f32_to_ue5m3(0.05).max(8);
        let s0 = ue5m3_to_f32(init_sb);
        let mut q = [0u8; 32];
        for i in 0..32 {
            q[i] = (w_rot[i] / s0 + 3.5).round().clamp(0.0, 7.0) as u8;
        }
        let mut hg = [0.0f64; 32];
        let (sb_quad, loss_quad) = snap_scale_quad(&pre, h, None, 3.5, init_sb, 3, &q, &mut hg);
        let exact_at_sb = eval_discrete_block32_fast(&pre, h, None, 3.5, sb_quad, &q);
        assert!(
            (loss_quad - exact_at_sb).abs() <= 1e-11 * exact_at_sb.abs().max(1.0),
            "quadratic loss {loss_quad} != exact {exact_at_sb}"
        );
        for cand in 8u8..=255u8 {
            let cand_loss = eval_discrete_block32_fast(&pre, h, None, 3.5, cand, &q);
            assert!(
                loss_quad <= cand_loss + 1e-11 * cand_loss.abs().max(1.0),
                "snap_scale_quad({sb_quad})={loss_quad} > cand({cand})={cand_loss}"
            );
        }
    }

    #[test]
    fn gsq_diag_beats_or_matches_ldlq_across_dq2_to_dq6() {
        use crate::core::block_ldlq::{
            quantize_u2_i8_block32_diag_ldlq, quantize_u3_sliced_block32_diag_ldlq,
            quantize_uprog24_block32_diag_ldlq, quantize_uprog45_block32_diag_ldlq,
            quantize_uprog46_block32_diag_ldlq,
        };
        use crate::core::rowquad::{dequantize_uprog45_row, dequantize_uprog46_row};

        let (rows, cols) = (16usize, 128usize);
        let (w, diag) = make_spiky_weights_and_diag(rows, cols);
        let h_diag = HessianMatrix::from_diagonal(&diag, 64.0).normalized();
        let cfg = GsqConfig::default();
        let mut rec_l = vec![0.0f32; rows * cols];
        let mut rec_g = vec![0.0f32; rows * cols];

        macro_rules! check_pair {
            ($label:expr, $ldlq:expr, $gsq:expr, $deq:expr) => {{
                let ql = $ldlq.unwrap();
                let qg = $gsq.unwrap();
                for r in 0..rows {
                    $deq(&ql, r, &mut rec_l[r * cols..(r + 1) * cols]).unwrap();
                    $deq(&qg, r, &mut rec_g[r * cols..(r + 1) * cols]).unwrap();
                }
                let dl = h_diag.normalized_trace_distortion(&w, &rec_l, rows);
                let dg = h_diag.normalized_trace_distortion(&w, &rec_g, rows);
                assert!(
                    dg <= dl + 1e-10,
                    "{} GSQ {dg:.8} must be <= diag LDLQ {dl:.8}",
                    $label
                );
            }};
        }

        check_pair!(
            "DQ2",
            quantize_u2_i8_block32_diag_ldlq(&w, rows, cols, Some(&diag), true),
            quantize_u2_i8_gsq(&w, rows, cols, Some(&diag), &cfg),
            dequantize_u2_i8_row
        );
        check_pair!(
            "DQ3",
            quantize_u3_sliced_block32_diag_ldlq(&w, rows, cols, Some(&diag), true),
            quantize_u3_sliced_gsq(&w, rows, cols, Some(&diag), &cfg),
            |q, r, o| dequantize_u3_sliced_row(q, r, o, false)
        );
        check_pair!(
            "DQ4",
            quantize_uprog24_block32_diag_ldlq(&w, rows, cols, Some(&diag), true),
            quantize_uprog24_gsq(&w, rows, cols, Some(&diag), &cfg),
            |q, r, o| dequantize_uprog24_row(q, r, o, false)
        );
        check_pair!(
            "DQ5",
            quantize_uprog45_block32_diag_ldlq(&w, rows, cols, Some(&diag), true),
            quantize_uprog45_gsq(&w, rows, cols, Some(&diag), &cfg),
            |q, r, o| dequantize_uprog45_row(q, r, o, false)
        );
        check_pair!(
            "DQ6",
            quantize_uprog46_block32_diag_ldlq(&w, rows, cols, Some(&diag), true),
            quantize_uprog46_gsq(&w, rows, cols, Some(&diag), &cfg),
            |q, r, o| dequantize_uprog46_row(q, r, o, 6)
        );
    }

    #[test]
    #[ignore = "profiling benchmark for GSQ and BlockLDLQ throughput and weighted MSE"]
    fn gsq_and_ldlq_bench_profile() {
        use crate::core::block_ldlq::{
            BLOCK32_UPPER_ELEMS, quantize_u2_i8_block32_diag_ldlq,
            quantize_u3_sliced_block32_diag_ldlq, quantize_uprog24_block_ldlq,
            quantize_uprog24_block32_diag_ldlq, quantize_uprog45_block32_diag_ldlq,
            quantize_uprog46_block32_diag_ldlq,
        };
        use crate::core::rowquad::{dequantize_uprog45_row, dequantize_uprog46_row};
        use std::time::Instant;

        let cfg = GsqConfig::default();

        // 1. Diagonal-imatrix benchmark: [512, 2048] = 1,048,576 weights (32,768 blocks)
        let (rows, cols) = (512usize, 2048usize);
        let (w, diag) = make_spiky_weights_and_diag(rows, cols);
        let diag_mse = |rec: &[f32]| -> f64 {
            let mut err = 0.0f64;
            let mut denom = 0.0f64;
            for r in 0..rows {
                let wr = &w[r * cols..(r + 1) * cols];
                let rr = &rec[r * cols..(r + 1) * cols];
                for c in 0..cols {
                    let d = diag[c] as f64;
                    let e = (wr[c] - rr[c]) as f64;
                    let wv = wr[c] as f64;
                    err += d * e * e;
                    denom += d * wv * wv;
                }
            }
            err / denom
        };
        let mut rec = vec![0.0f32; rows * cols];

        macro_rules! bench_diag {
            ($name:expr, $expr:expr, $deq:expr) => {{
                let t0 = Instant::now();
                let q = $expr.unwrap();
                let ms = t0.elapsed().as_secs_f64() * 1e3;
                for r in 0..rows {
                    $deq(&q, r, &mut rec[r * cols..(r + 1) * cols]).unwrap();
                }
                let mse = diag_mse(&rec);
                eprintln!("BENCH_DIAG {:<22} {:8.2} ms  mse={:.8}", $name, ms, mse);
            }};
        }

        bench_diag!(
            "diag_ldlq_dq2",
            quantize_u2_i8_block32_diag_ldlq(&w, rows, cols, Some(&diag), true),
            dequantize_u2_i8_row
        );
        bench_diag!(
            "diag_ldlq_dq3",
            quantize_u3_sliced_block32_diag_ldlq(&w, rows, cols, Some(&diag), true),
            |q, r, o| dequantize_u3_sliced_row(q, r, o, false)
        );
        bench_diag!(
            "diag_ldlq_dq4",
            quantize_uprog24_block32_diag_ldlq(&w, rows, cols, Some(&diag), true),
            |q, r, o| dequantize_uprog24_row(q, r, o, false)
        );
        bench_diag!(
            "diag_ldlq_dq5",
            quantize_uprog45_block32_diag_ldlq(&w, rows, cols, Some(&diag), true),
            |q, r, o| dequantize_uprog45_row(q, r, o, false)
        );
        bench_diag!(
            "diag_ldlq_dq6",
            quantize_uprog46_block32_diag_ldlq(&w, rows, cols, Some(&diag), true),
            |q, r, o| dequantize_uprog46_row(q, r, o, 6)
        );
        bench_diag!(
            "diag_gsq_dq2",
            quantize_u2_i8_gsq(&w, rows, cols, Some(&diag), &cfg),
            dequantize_u2_i8_row
        );
        bench_diag!(
            "diag_gsq_dq2_64",
            quantize_u2_i8_64_gsq(&w, rows, cols, Some(&diag), &cfg),
            dequantize_u2_i8_64_row
        );
        bench_diag!(
            "diag_gsq_dq3",
            quantize_u3_sliced_gsq(&w, rows, cols, Some(&diag), &cfg),
            |q, r, o| dequantize_u3_sliced_row(q, r, o, false)
        );
        bench_diag!(
            "diag_gsq_dq3x",
            quantize_uspq3_ldlq_gsq(&w, rows, cols, Some(&diag), &cfg),
            dequantize_uspq3_ldlq_row
        );
        bench_diag!(
            "diag_gsq_dq4",
            quantize_uprog24_gsq(&w, rows, cols, Some(&diag), &cfg),
            |q, r, o| dequantize_uprog24_row(q, r, o, false)
        );
        bench_diag!(
            "diag_gsq_dq5",
            quantize_uprog45_gsq(&w, rows, cols, Some(&diag), &cfg),
            |q, r, o| dequantize_uprog45_row(q, r, o, false)
        );
        bench_diag!(
            "diag_gsq_dq6",
            quantize_uprog46_gsq(&w, rows, cols, Some(&diag), &cfg),
            |q, r, o| dequantize_uprog46_row(q, r, o, 6)
        );

        // 2. Full correlated-Hessian benchmark: [256, 512]
        let (h_rows, h_cols) = (256usize, 512usize);
        let n_tok = 512usize;
        let mut x = vec![0.0f32; n_tok * h_cols];
        let mut state = 0x1234_5678_9ABC_DEF0u64;
        for t in 0..n_tok {
            let f0 = (((splitmix64(&mut state) >> 40) as f32) / 16_777_216.0 - 0.5) * 4.0;
            let f1 = (((splitmix64(&mut state) >> 40) as f32) / 16_777_216.0 - 0.5) * 4.0;
            for c in 0..h_cols {
                let noise = ((splitmix64(&mut state) >> 40) as f32) / 16_777_216.0 - 0.5;
                x[t * h_cols + c] = if c % 4 == 0 {
                    f0
                } else if c % 4 == 1 {
                    0.92 * f0 + 0.1 * f1
                } else {
                    0.5 * f1 + noise * 0.4
                };
            }
        }
        let mut h = HessianMatrix::zeros(h_cols);
        h.accumulate_activations(&x, n_tok).unwrap();
        let h_norm = h.normalized();
        let t_rot = Instant::now();
        let h_rot = h.rotate_fwht32().unwrap();
        eprintln!(
            "BENCH_HESS {:<22} {:8.2} ms",
            "rotate_fwht32_512",
            t_rot.elapsed().as_secs_f64() * 1e3
        );
        let t_ldl = Instant::now();
        let _ = h_rot.factor_upper_ldl().unwrap();
        eprintln!(
            "BENCH_HESS {:<22} {:8.2} ms",
            "factor_upper_ldl_512",
            t_ldl.elapsed().as_secs_f64() * 1e3
        );
        let (wh, _) = make_spiky_weights_and_diag(h_rows, h_cols);
        let mut h_rec = vec![0.0f32; h_rows * h_cols];

        macro_rules! bench_hess {
            ($name:expr, $expr:expr, $deq:expr) => {{
                let t0 = Instant::now();
                let q = $expr.unwrap();
                let ms = t0.elapsed().as_secs_f64() * 1e3;
                for r in 0..h_rows {
                    $deq(&q, r, &mut h_rec[r * h_cols..(r + 1) * h_cols]).unwrap();
                }
                let mse = h_norm.normalized_trace_distortion(&wh, &h_rec, h_rows);
                eprintln!("BENCH_HESS {:<22} {:8.2} ms  mse={:.8}", $name, ms, mse);
            }};
        }

        bench_hess!(
            "hess_ldlq_dq2",
            quantize_u2_i8_block_ldlq(&wh, h_rows, h_cols, &h_rot, true),
            dequantize_u2_i8_row
        );
        bench_hess!(
            "hess_ldlq_dq3",
            quantize_u3_sliced_block_ldlq(&wh, h_rows, h_cols, &h_rot, true),
            |q, r, o| dequantize_u3_sliced_row(q, r, o, false)
        );
        bench_hess!(
            "hess_ldlq_dq4",
            quantize_uprog24_block_ldlq(&wh, h_rows, h_cols, &h_rot, true),
            |q, r, o| dequantize_uprog24_row(q, r, o, false)
        );
        bench_hess!(
            "hess_gsq_dq2",
            quantize_u2_i8_gsq_hessian(&wh, h_rows, h_cols, &h_rot, &cfg),
            dequantize_u2_i8_row
        );
        bench_hess!(
            "hess_gsq_dq3",
            quantize_u3_sliced_gsq_hessian(&wh, h_rows, h_cols, &h_rot, &cfg),
            |q, r, o| dequantize_u3_sliced_row(q, r, o, false)
        );
        bench_hess!(
            "hess_gsq_dq4",
            quantize_uprog24_gsq_hessian(&wh, h_rows, h_cols, &h_rot, &cfg),
            |q, r, o| dequantize_uprog24_row(q, r, o, false)
        );

        // 3. RAM-safe Block-32 rotated Hessian benchmark (`DUBUHB32` 528-f32 layout, [512, 2048])
        let bpr_b32 = cols / 32;
        let mut tile_upper = Vec::with_capacity(BLOCK32_UPPER_ELEMS);
        for i in 0..32 {
            for j in i..32 {
                tile_upper.push((h_rot.data[i * h_cols + j] / h.token_count) as f32);
            }
        }
        let mut upper_b32 = Vec::with_capacity(bpr_b32 * BLOCK32_UPPER_ELEMS);
        for _ in 0..bpr_b32 {
            upper_b32.extend_from_slice(&tile_upper);
        }
        let h_blk_ref = block32_upper_factors(&upper_b32, cols).unwrap();
        let b32_mse = |rec_buf: &[f32]| -> f64 {
            let mut err_tot = 0.0f64;
            let mut ref_tot = 0.0f64;
            for r in 0..rows {
                let wr = &w[r * cols..(r + 1) * cols];
                let rr = &rec_buf[r * cols..(r + 1) * cols];
                for (b, h) in h_blk_ref[..bpr_b32].iter().enumerate() {
                    let c0 = b * 32;
                    let mut wb = [0.0f32; 32];
                    let mut rb = [0.0f32; 32];
                    wb.copy_from_slice(&wr[c0..c0 + 32]);
                    rb.copy_from_slice(&rr[c0..c0 + 32]);
                    fwht_block32_inplace(&mut wb);
                    fwht_block32_inplace(&mut rb);
                    let mut e64 = [0.0f64; 32];
                    let mut w64 = [0.0f64; 32];
                    for k in 0..32 {
                        w64[k] = wb[k] as f64;
                        e64[k] = (wb[k] - rb[k]) as f64;
                    }
                    err_tot += dense_block32_quad_loss_f64(&h.h_blk, &e64);
                    ref_tot += dense_block32_quad_loss_f64(&h.h_blk, &w64);
                }
            }
            err_tot / ref_tot
        };

        macro_rules! bench_b32 {
            ($name:expr, $expr:expr, $deq:expr) => {{
                let t0 = Instant::now();
                let q = $expr.unwrap();
                let ms = t0.elapsed().as_secs_f64() * 1e3;
                for r in 0..rows {
                    $deq(&q, r, &mut rec[r * cols..(r + 1) * cols]).unwrap();
                }
                let mse = b32_mse(&rec);
                eprintln!("BENCH_B32  {:<22} {:8.2} ms  mse={:.8}", $name, ms, mse);
            }};
        }

        use crate::core::block_ldlq::{
            quantize_u2_i8_block32_hessian_ldlq, quantize_u3_sliced_block32_hessian_ldlq,
            quantize_uprog24_block32_hessian_ldlq,
        };
        bench_b32!(
            "b32_ldlq_dq2",
            quantize_u2_i8_block32_hessian_ldlq(&w, rows, cols, &upper_b32, true),
            dequantize_u2_i8_row
        );
        bench_b32!(
            "b32_ldlq_dq3",
            quantize_u3_sliced_block32_hessian_ldlq(&w, rows, cols, &upper_b32, true),
            |q, r, o| dequantize_u3_sliced_row(q, r, o, false)
        );
        bench_b32!(
            "b32_ldlq_dq4",
            quantize_uprog24_block32_hessian_ldlq(&w, rows, cols, &upper_b32, true),
            |q, r, o| dequantize_uprog24_row(q, r, o, false)
        );
        bench_b32!(
            "b32_gsq_dq2",
            quantize_u2_i8_gsq_block32_hessian(&w, rows, cols, &upper_b32, &cfg),
            dequantize_u2_i8_row
        );
        bench_b32!(
            "b32_gsq_dq3",
            quantize_u3_sliced_gsq_block32_hessian(&w, rows, cols, &upper_b32, &cfg),
            |q, r, o| dequantize_u3_sliced_row(q, r, o, false)
        );
        bench_b32!(
            "b32_gsq_dq4",
            quantize_uprog24_gsq_block32_hessian(&w, rows, cols, &upper_b32, &cfg),
            |q, r, o| dequantize_uprog24_row(q, r, o, false)
        );
    }

    #[test]
    fn simd_gsq_relax_matches_scalar_reference() {
        let (w, diag) = make_spiky_weights_and_diag(1, 32);
        let mut w_rot = [0.0f32; 32];
        w_rot.copy_from_slice(&w);
        fwht_block32_inplace(&mut w_rot);
        let blks = block32_diag_blocks(&diag);
        let h = BlockH::Diag(&blks[0]);
        let pre = BlockPrecomp::new(&w_rot, h, None);
        let cfg = GsqConfig::default();

        for (half_off, max_code, is_k4) in [
            (1.5f32, 3u8, true),
            (3.5f32, 7u8, false),
            (7.5f32, 15u8, true),
        ] {
            let init_sb = f32_to_ue5m3(0.12 / (half_off / 1.5)).max(8);
            let s0 = ue5m3_to_f32(init_sb);
            let mut init_q = [0u8; 32];
            for i in 0..32 {
                init_q[i] = fast_round_clamp_u8(w_rot[i] / s0 + half_off, max_code as f32);
            }
            let init_loss =
                eval_discrete_block32_fast(&pre, h, None, half_off as f64, init_sb, &init_q);
            let (s_sc, s_q, s_loss) = if is_k4 {
                gsq_relax_block32::<4>(
                    &w_rot, &pre, h, None, half_off, max_code, init_sb, &init_q, init_loss, &cfg,
                    0x1234,
                )
            } else {
                gsq_relax_block32::<8>(
                    &w_rot, &pre, h, None, half_off, max_code, init_sb, &init_q, init_loss, &cfg,
                    0x1234,
                )
            };
            let (v_sc, v_q, v_loss) = if is_k4 {
                gsq_relax_block32_dispatch_k4(
                    &w_rot, &pre, h, None, half_off, max_code, init_sb, &init_q, init_loss, &cfg,
                    0x1234,
                )
            } else {
                gsq_relax_block32_dispatch_k8(
                    &w_rot, &pre, h, None, half_off, max_code, init_sb, &init_q, init_loss, &cfg,
                    0x1234,
                )
            };
            let _ = (s_sc, s_q, v_sc, v_q);
            assert!(
                v_loss <= init_loss + 1e-10,
                "SIMD GSQ loss {v_loss} regressed vs init {init_loss}"
            );
            assert!(
                (v_loss - s_loss).abs() <= 0.05 * s_loss.abs().max(1e-6),
                "SIMD GSQ loss {v_loss} drifted far from scalar {s_loss} (max_code={max_code})"
            );
        }
    }

    #[test]
    fn block32_hessian_gsq_beats_diag_gsq_and_block32_ldlq_on_correlated_blocks() {
        use crate::core::block_ldlq::{
            BLOCK32_UPPER_ELEMS, quantize_u2_i8_block32_hessian_ldlq,
            quantize_u3_sliced_block32_hessian_ldlq, quantize_uprog24_block32_hessian_ldlq,
            quantize_uprog45_block32_hessian_ldlq, quantize_uprog46_block32_hessian_ldlq,
            quantize_uspq3_ldlq_block32_hessian_ldlq,
        };
        use crate::core::rowquad::{dequantize_uprog45_row, dequantize_uprog46_row};

        let (rows, cols) = (12usize, 128usize);
        let n_tokens = 256usize;
        let mut x = vec![0.0f32; n_tokens * cols];
        let mut state = 0xCAFE_BABE_1122_3344u64;
        for t in 0..n_tokens {
            for b in 0..(cols / 32) {
                let f0 = (((splitmix64(&mut state) >> 40) as f32) / 16_777_216.0 - 0.5) * 4.0;
                let f1 = (((splitmix64(&mut state) >> 40) as f32) / 16_777_216.0 - 0.5) * 3.0;
                for k in 0..32 {
                    let c = b * 32 + k;
                    let noise = ((splitmix64(&mut state) >> 40) as f32) / 16_777_216.0 - 0.5;
                    x[t * cols + c] = if k % 3 == 0 {
                        f0
                    } else if k % 3 == 1 {
                        0.93 * f0 + 0.12 * f1
                    } else {
                        0.4 * f1 + noise * 0.35
                    };
                }
            }
        }
        let mut h = HessianMatrix::zeros(cols);
        h.accumulate_activations(&x, n_tokens).unwrap();
        let h_norm = h.normalized();
        let h_rot = h.rotate_fwht32().unwrap();
        let diag: Vec<f32> = (0..cols)
            .map(|c| (h.data[c * cols + c] / h.token_count) as f32)
            .collect();

        let bpr = cols / 32;
        let mut upper_blocks = Vec::with_capacity(bpr * BLOCK32_UPPER_ELEMS);
        for b in 0..bpr {
            let c0 = b * 32;
            for i in 0..32 {
                for j in i..32 {
                    upper_blocks
                        .push((h_rot.data[(c0 + i) * cols + c0 + j] / h.token_count) as f32);
                }
            }
        }

        let w: Vec<f32> = (0..rows * cols)
            .map(|i| ((i as f32) * 0.17).sin() * 0.3 + ((i as f32) * 0.05).cos() * 0.15)
            .collect();
        let cfg = GsqConfig::default();
        let mut rec_dg = vec![0.0f32; rows * cols];
        let mut rec_bl = vec![0.0f32; rows * cols];
        let mut rec_bg = vec![0.0f32; rows * cols];

        macro_rules! check_b32_gsq {
            ($label:expr, $diag_gsq:expr, $b32_ldlq:expr, $b32_gsq:expr, $deq:expr) => {{
                let qdg = $diag_gsq.unwrap();
                let qbl = $b32_ldlq.unwrap();
                let qbg = $b32_gsq.unwrap();
                for r in 0..rows {
                    $deq(&qdg, r, &mut rec_dg[r * cols..(r + 1) * cols]).unwrap();
                    $deq(&qbl, r, &mut rec_bl[r * cols..(r + 1) * cols]).unwrap();
                    $deq(&qbg, r, &mut rec_bg[r * cols..(r + 1) * cols]).unwrap();
                }
                let d_dg = h_norm.normalized_trace_distortion(&w, &rec_dg, rows);
                let d_bl = h_norm.normalized_trace_distortion(&w, &rec_bl, rows);
                let d_bg = h_norm.normalized_trace_distortion(&w, &rec_bg, rows);
                assert!(
                    d_bg < d_dg,
                    "{} block32-H GSQ {d_bg:.6} must beat diag GSQ {d_dg:.6}",
                    $label
                );
                assert!(
                    d_bg <= d_bl + 1e-9,
                    "{} block32-H GSQ {d_bg:.6} must be <= block32-H LDLQ {d_bl:.6}",
                    $label
                );
            }};
        }

        check_b32_gsq!(
            "DQ2",
            quantize_u2_i8_gsq(&w, rows, cols, Some(&diag), &cfg),
            quantize_u2_i8_block32_hessian_ldlq(&w, rows, cols, &upper_blocks, true),
            quantize_u2_i8_gsq_block32_hessian(&w, rows, cols, &upper_blocks, &cfg),
            dequantize_u2_i8_row
        );
        check_b32_gsq!(
            "DQ3",
            quantize_u3_sliced_gsq(&w, rows, cols, Some(&diag), &cfg),
            quantize_u3_sliced_block32_hessian_ldlq(&w, rows, cols, &upper_blocks, true),
            quantize_u3_sliced_gsq_block32_hessian(&w, rows, cols, &upper_blocks, &cfg),
            |q, r, o| dequantize_u3_sliced_row(q, r, o, false)
        );
        check_b32_gsq!(
            "DQ3X",
            quantize_uspq3_ldlq_gsq(&w, rows, cols, Some(&diag), &cfg),
            quantize_uspq3_ldlq_block32_hessian_ldlq(&w, rows, cols, &upper_blocks, true),
            quantize_uspq3_ldlq_gsq_block32_hessian(&w, rows, cols, &upper_blocks, &cfg),
            dequantize_uspq3_ldlq_row
        );
        check_b32_gsq!(
            "DQ4",
            quantize_uprog24_gsq(&w, rows, cols, Some(&diag), &cfg),
            quantize_uprog24_block32_hessian_ldlq(&w, rows, cols, &upper_blocks, true),
            quantize_uprog24_gsq_block32_hessian(&w, rows, cols, &upper_blocks, &cfg),
            |q, r, o| dequantize_uprog24_row(q, r, o, false)
        );
        check_b32_gsq!(
            "DQ5",
            quantize_uprog45_gsq(&w, rows, cols, Some(&diag), &cfg),
            quantize_uprog45_block32_hessian_ldlq(&w, rows, cols, &upper_blocks, true),
            quantize_uprog45_gsq_block32_hessian(&w, rows, cols, &upper_blocks, &cfg),
            |q, r, o| dequantize_uprog45_row(q, r, o, false)
        );
        check_b32_gsq!(
            "DQ6",
            quantize_uprog46_gsq(&w, rows, cols, Some(&diag), &cfg),
            quantize_uprog46_block32_hessian_ldlq(&w, rows, cols, &upper_blocks, true),
            quantize_uprog46_gsq_block32_hessian(&w, rows, cols, &upper_blocks, &cfg),
            |q, r, o| dequantize_uprog46_row(q, r, o, 6)
        );

        let qdg64 = quantize_u2_i8_64_gsq(&w, rows, cols, Some(&diag), &cfg).unwrap();
        let qbg64 =
            quantize_u2_i8_64_gsq_block32_hessian(&w, rows, cols, &upper_blocks, &cfg).unwrap();
        for r in 0..rows {
            dequantize_u2_i8_64_row(&qdg64, r, &mut rec_dg[r * cols..(r + 1) * cols]).unwrap();
            dequantize_u2_i8_64_row(&qbg64, r, &mut rec_bg[r * cols..(r + 1) * cols]).unwrap();
        }
        let d_dg64 = h_norm.normalized_trace_distortion(&w, &rec_dg, rows);
        let d_bg64 = h_norm.normalized_trace_distortion(&w, &rec_bg, rows);
        assert!(
            d_bg64 < d_dg64,
            "DQ2_64 block32-H GSQ {d_bg64:.6} must beat diag GSQ {d_dg64:.6}"
        );
    }
}
