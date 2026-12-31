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

mod block32;
mod block64;
#[cfg(target_arch = "aarch64")]
mod gsq_simd_neon;
#[cfg(target_arch = "x86_64")]
mod gsq_simd_x86;
mod hessian;
mod quantize;
#[cfg(test)]
mod tests;

pub use block32::gsq_optimize_block32;
use block32::{
    eval_discrete_block32_fast, gsq_optimize_block32_fast, polish_block32_codes_with_r,
    polish_block32_discrete_fast, quad_coeffs_block32, snap_scale_quad,
};
#[cfg(test)]
use block32::{gsq_relax_block32, gsq_relax_block32_dispatch_k4, gsq_relax_block32_dispatch_k8};
use block64::gsq_optimize_block64;
#[cfg(target_arch = "x86_64")]
use block64::snap_scale_pair_quad;
use hessian::gsq_quantize_fwht_codes_diag;
pub use hessian::{gsq_quantize_fwht_codes_block32_hessian, gsq_quantize_fwht_codes_hessian};
pub use quantize::{
    quantize_u2_i8_64_gsq, quantize_u2_i8_64_gsq_block32_hessian, quantize_u2_i8_gsq,
    quantize_u2_i8_gsq_block32_hessian, quantize_u2_i8_gsq_hessian, quantize_u3_sliced_gsq,
    quantize_u3_sliced_gsq_block32_hessian, quantize_u3_sliced_gsq_hessian, quantize_uprog24_gsq,
    quantize_uprog24_gsq_block32_hessian, quantize_uprog24_gsq_hessian, quantize_uprog45_gsq,
    quantize_uprog45_gsq_block32_hessian, quantize_uprog45_gsq_hessian, quantize_uprog46_gsq,
    quantize_uprog46_gsq_block32_hessian, quantize_uprog46_gsq_hessian, quantize_uspq3_ldlq_gsq,
    quantize_uspq3_ldlq_gsq_block32_hessian, quantize_uspq3_ldlq_gsq_hessian,
};
