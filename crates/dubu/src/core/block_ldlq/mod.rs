use rayon::prelude::*;

use crate::core::dtype::{CoreError, Result};
use crate::core::rowquad::RepackedUProg24;
use crate::core::rowquad::{
    RepackedU2I8, RepackedU3Sliced, RepackedUProg45, RepackedUProg46, RepackedUSpq3Ldlq,
    SPQ3_LDLQ_OUTLIERS_PER_ROW, pack_b1_rowquad, pack_b2_rowquad, pack_b4_rowquad,
};
use crate::core::rowquad::{
    bf16_bits_to_f32, f32_to_bf16_bits, f32_to_ue5m3, fwht_block32_inplace,
    pack_rowquad_ue5m3_scales, search_best_ue5m3_byte, ue5m3_to_f32, validate_quant_shape,
};

mod archive;
mod diag_quantize;
mod hessian;
mod hessian_quantize;
mod math;
mod quantize;
#[cfg(target_arch = "aarch64")]
mod simd_neon;
#[cfg(target_arch = "x86_64")]
mod simd_x86;
#[cfg(test)]
mod tests;

pub use archive::{HESSIAN_ARCHIVE_MAGIC, HessianArchive};
pub(crate) use diag_quantize::block32_diag_blocks;
pub use diag_quantize::{
    block32_diag_ldlq_quantize_fwht_codes, quantize_u2_i8_block32_diag_ldlq,
    quantize_u3_sliced_block32_diag_ldlq, quantize_uprog24_block32_diag_ldlq,
    quantize_uprog45_block32_diag_ldlq, quantize_uprog46_block32_diag_ldlq,
    quantize_uspq3_ldlq_block32_diag_ldlq,
};
use hessian::factor_upper_ldl_32;
pub(crate) use hessian::{
    Block32Factor, DiagBlock32, block32_factor_masked, block32_upper_factors,
};
pub use hessian::{HessianMatrix, UpperLdlFactor};
pub(crate) use hessian_quantize::block32_hessian_ldlq_quantize_single_block;
pub use hessian_quantize::{
    block32_hessian_ldlq_quantize_fwht_codes, quantize_u2_i8_block32_hessian_ldlq,
    quantize_u3_sliced_block32_hessian_ldlq, quantize_uprog24_block32_hessian_ldlq,
    quantize_uprog45_block32_hessian_ldlq, quantize_uprog46_block32_hessian_ldlq,
    quantize_uspq3_ldlq_block32_hessian_ldlq,
};
pub(crate) use math::{
    axpy4_f64, dense_block32_loss_and_grad_f64, dense_block32_matvec_f64,
    dense_block32_quad_loss_f64, diag_block32_grad_f32, diag_block32_loss_and_grad_f64,
    diag_block32_loss_only_f32, diag_block32_matvec_f64, rank1_update32_f64,
};
pub use quantize::{
    block_ldlq_quantize_fwht_codes, quantize_u2_i8_block_ldlq, quantize_u3_sliced_block_ldlq,
    quantize_uprog24_block_ldlq, quantize_uprog45_block_ldlq, quantize_uprog46_block_ldlq,
    quantize_uspq3_ldlq_block_ldlq, refine_row_ue5m3_scales_e2e_qp,
};
pub(crate) use quantize::{pack_codes_b1, pack_codes_b2, pack_codes_b4};

/// Number of packed upper-triangular entries in a symmetric `32 × 32` block (`32 * 33 / 2`),
/// matching the `DUBUHB32` block-32 rotated Hessian archive layout.
pub const BLOCK32_UPPER_ELEMS: usize = 528;

/// Runtime CPU feature probe for x86_64 AVX2 + FMA acceleration.
#[cfg(target_arch = "x86_64")]
#[inline(always)]
pub(crate) fn has_avx2_fma() -> bool {
    std::arch::is_x86_feature_detected!("avx2") && std::arch::is_x86_feature_detected!("fma")
}

/// Branchless non-negative round-and-clamp (`x.round().clamp(0.0, max_code_f) as u8`) without
/// calling `libm::roundf`, enabling SSE2/AVX2 auto-vectorization in tight quantization loops.
#[inline(always)]
pub(crate) fn fast_round_clamp_u8(x: f32, max_code_f: f32) -> u8 {
    (x + 0.5).clamp(0.0, max_code_f) as u8
}

/// Scalar unscaled 32-point Walsh-Hadamard transform (`W_32`, entries `±1`, `W_32^2 = 32 I`) in `f64`.
#[inline(always)]
pub(crate) fn fwht32_unscaled_f64_scalar(x: &mut [f64; 32]) {
    let mut i = 0;
    while i < 32 {
        let a = x[i];
        let b = x[i + 1];
        x[i] = a + b;
        x[i + 1] = a - b;
        i += 2;
    }
    let mut i = 0;
    while i < 32 {
        for j in 0..2 {
            let a = x[i + j];
            let b = x[i + j + 2];
            x[i + j] = a + b;
            x[i + j + 2] = a - b;
        }
        i += 4;
    }
    let mut i = 0;
    while i < 32 {
        for j in 0..4 {
            let a = x[i + j];
            let b = x[i + j + 4];
            x[i + j] = a + b;
            x[i + j + 4] = a - b;
        }
        i += 8;
    }
    let mut i = 0;
    while i < 32 {
        for j in 0..8 {
            let a = x[i + j];
            let b = x[i + j + 8];
            x[i + j] = a + b;
            x[i + j + 8] = a - b;
        }
        i += 16;
    }
    for j in 0..16 {
        let a = x[j];
        let b = x[j + 16];
        x[j] = a + b;
        x[j + 16] = a - b;
    }
}

/// Scalar unscaled 32-point Walsh-Hadamard transform (`W_32`) in `f32`.
#[inline(always)]
pub(crate) fn fwht32_unscaled_f32_scalar(x: &mut [f32; 32]) {
    let mut i = 0;
    while i < 32 {
        let a = x[i];
        let b = x[i + 1];
        x[i] = a + b;
        x[i + 1] = a - b;
        i += 2;
    }
    let mut i = 0;
    while i < 32 {
        for j in 0..2 {
            let a = x[i + j];
            let b = x[i + j + 2];
            x[i + j] = a + b;
            x[i + j + 2] = a - b;
        }
        i += 4;
    }
    let mut i = 0;
    while i < 32 {
        for j in 0..4 {
            let a = x[i + j];
            let b = x[i + j + 4];
            x[i + j] = a + b;
            x[i + j + 4] = a - b;
        }
        i += 8;
    }
    let mut i = 0;
    while i < 32 {
        for j in 0..8 {
            let a = x[i + j];
            let b = x[i + j + 8];
            x[i + j] = a + b;
            x[i + j + 8] = a - b;
        }
        i += 16;
    }
    for j in 0..16 {
        let a = x[j];
        let b = x[j + 16];
        x[j] = a + b;
        x[j + 16] = a - b;
    }
}

/// Unscaled 32-point Walsh-Hadamard transform (`W_32`, entries `±1`, `W_32^2 = 32 I`) in `f64`,
/// dispatched to AVX2+FMA / NEON SIMD when available.
#[inline(always)]
pub(crate) fn fwht32_unscaled_f64(x: &mut [f64; 32]) {
    #[cfg(target_arch = "x86_64")]
    {
        if has_avx2_fma() {
            // SAFETY: guarded by runtime AVX2+FMA CPU feature check.
            unsafe {
                simd_x86::fwht32_unscaled_f64_avx2(x);
            }
            return;
        }
    }
    #[cfg(target_arch = "aarch64")]
    {
        // SAFETY: NEON is mandatory on aarch64 targets.
        unsafe {
            simd_neon::fwht32_unscaled_f64_neon(x);
        }
        return;
    }
    #[allow(unreachable_code)]
    fwht32_unscaled_f64_scalar(x);
}

/// Unscaled 32-point Walsh-Hadamard transform (`W_32`) in `f32`, dispatched to AVX2+FMA / NEON.
#[inline(always)]
pub(crate) fn fwht32_unscaled_f32(x: &mut [f32; 32]) {
    #[cfg(target_arch = "x86_64")]
    {
        if has_avx2_fma() {
            // SAFETY: guarded by runtime AVX2+FMA CPU feature check.
            unsafe {
                simd_x86::fwht32_unscaled_f32_avx2(x);
            }
            return;
        }
    }
    #[cfg(target_arch = "aarch64")]
    {
        // SAFETY: NEON is mandatory on aarch64 targets.
        unsafe {
            simd_neon::fwht32_unscaled_f32_neon(x);
        }
        return;
    }
    #[allow(unreachable_code)]
    fwht32_unscaled_f32_scalar(x);
}
