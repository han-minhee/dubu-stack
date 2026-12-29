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

#[cfg(target_arch = "x86_64")]
mod simd_x86 {
    use std::arch::x86_64::*;

    #[target_feature(enable = "avx2", enable = "fma")]
    #[inline]
    pub(crate) unsafe fn fwht32_unscaled_f32_vecs(
        mut v0: __m256,
        mut v1: __m256,
        mut v2: __m256,
        mut v3: __m256,
    ) -> (__m256, __m256, __m256, __m256) {
        let sign1 = _mm256_setr_ps(0.0, -0.0, 0.0, -0.0, 0.0, -0.0, 0.0, -0.0);
        let sign2 = _mm256_setr_ps(0.0, 0.0, -0.0, -0.0, 0.0, 0.0, -0.0, -0.0);
        let sign4 = _mm256_setr_ps(0.0, 0.0, 0.0, 0.0, -0.0, -0.0, -0.0, -0.0);

        macro_rules! intra8 {
            ($v:ident) => {
                $v = _mm256_add_ps(_mm256_permute_ps($v, 0xB1), _mm256_xor_ps($v, sign1));
                $v = _mm256_add_ps(_mm256_permute_ps($v, 0x4E), _mm256_xor_ps($v, sign2));
                $v = _mm256_add_ps(
                    _mm256_permute2f128_ps($v, $v, 0x01),
                    _mm256_xor_ps($v, sign4),
                );
            };
        }
        intra8!(v0);
        intra8!(v1);
        intra8!(v2);
        intra8!(v3);

        // Stage 4: stride 8
        let a0 = _mm256_add_ps(v0, v1);
        let a1 = _mm256_sub_ps(v0, v1);
        let a2 = _mm256_add_ps(v2, v3);
        let a3 = _mm256_sub_ps(v2, v3);
        // Stage 5: stride 16
        let r0 = _mm256_add_ps(a0, a2);
        let r2 = _mm256_sub_ps(a0, a2);
        let r1 = _mm256_add_ps(a1, a3);
        let r3 = _mm256_sub_ps(a1, a3);
        (r0, r1, r2, r3)
    }

    #[target_feature(enable = "avx2", enable = "fma")]
    pub(crate) unsafe fn fwht32_unscaled_f32_avx2(x: &mut [f32; 32]) {
        unsafe {
            let p = x.as_mut_ptr();
            let v0 = _mm256_loadu_ps(p);
            let v1 = _mm256_loadu_ps(p.add(8));
            let v2 = _mm256_loadu_ps(p.add(16));
            let v3 = _mm256_loadu_ps(p.add(24));
            let (r0, r1, r2, r3) = fwht32_unscaled_f32_vecs(v0, v1, v2, v3);
            _mm256_storeu_ps(p, r0);
            _mm256_storeu_ps(p.add(8), r1);
            _mm256_storeu_ps(p.add(16), r2);
            _mm256_storeu_ps(p.add(24), r3);
        }
    }

    #[target_feature(enable = "avx2", enable = "fma")]
    pub(crate) unsafe fn diag_block32_loss_only_f32_avx2(
        e: &[f32; 32],
        d_scaled: &[f32; 32],
    ) -> f32 {
        unsafe {
            let pe = e.as_ptr();
            let pd = d_scaled.as_ptr();
            let (t0, t1, t2, t3) = fwht32_unscaled_f32_vecs(
                _mm256_loadu_ps(pe),
                _mm256_loadu_ps(pe.add(8)),
                _mm256_loadu_ps(pe.add(16)),
                _mm256_loadu_ps(pe.add(24)),
            );
            let mut acc = _mm256_mul_ps(_mm256_loadu_ps(pd), _mm256_mul_ps(t0, t0));
            acc = _mm256_fmadd_ps(_mm256_loadu_ps(pd.add(8)), _mm256_mul_ps(t1, t1), acc);
            acc = _mm256_fmadd_ps(_mm256_loadu_ps(pd.add(16)), _mm256_mul_ps(t2, t2), acc);
            acc = _mm256_fmadd_ps(_mm256_loadu_ps(pd.add(24)), _mm256_mul_ps(t3, t3), acc);
            let lo = _mm256_castps256_ps128(acc);
            let hi = _mm256_extractf128_ps(acc, 1);
            let s4 = _mm_add_ps(lo, hi);
            let s2 = _mm_add_ps(s4, _mm_movehl_ps(s4, s4));
            let s1 = _mm_add_ss(s2, _mm_shuffle_ps(s2, s2, 1));
            _mm_cvtss_f32(s1)
        }
    }

    #[target_feature(enable = "avx2", enable = "fma")]
    pub(crate) unsafe fn diag_block32_grad_f32_avx2(
        e: &[f32; 32],
        d_scaled: &[f32; 32],
        r_out: &mut [f32; 32],
    ) {
        unsafe {
            let pe = e.as_ptr();
            let pd = d_scaled.as_ptr();
            let (t0, t1, t2, t3) = fwht32_unscaled_f32_vecs(
                _mm256_loadu_ps(pe),
                _mm256_loadu_ps(pe.add(8)),
                _mm256_loadu_ps(pe.add(16)),
                _mm256_loadu_ps(pe.add(24)),
            );
            let (r0, r1, r2, r3) = fwht32_unscaled_f32_vecs(
                _mm256_mul_ps(t0, _mm256_loadu_ps(pd)),
                _mm256_mul_ps(t1, _mm256_loadu_ps(pd.add(8))),
                _mm256_mul_ps(t2, _mm256_loadu_ps(pd.add(16))),
                _mm256_mul_ps(t3, _mm256_loadu_ps(pd.add(24))),
            );
            let po = r_out.as_mut_ptr();
            _mm256_storeu_ps(po, r0);
            _mm256_storeu_ps(po.add(8), r1);
            _mm256_storeu_ps(po.add(16), r2);
            _mm256_storeu_ps(po.add(24), r3);
        }
    }

    #[target_feature(enable = "avx2", enable = "fma")]
    #[inline]
    unsafe fn fwht32_unscaled_f64_vecs(v: &mut [__m256d; 8]) {
        let sign1 = _mm256_setr_pd(0.0, -0.0, 0.0, -0.0);
        let sign2 = _mm256_setr_pd(0.0, 0.0, -0.0, -0.0);
        for slot in v.iter_mut() {
            let x = *slot;
            let s1 = _mm256_add_pd(_mm256_permute_pd(x, 0x5), _mm256_xor_pd(x, sign1));
            *slot = _mm256_add_pd(
                _mm256_permute2f128_pd(s1, s1, 0x01),
                _mm256_xor_pd(s1, sign2),
            );
        }
        // Stage 3: stride 4
        for k in (0..8).step_by(2) {
            let a = v[k];
            let b = v[k + 1];
            v[k] = _mm256_add_pd(a, b);
            v[k + 1] = _mm256_sub_pd(a, b);
        }
        // Stage 4: stride 8
        for base in [0usize, 4usize] {
            for j in 0..2 {
                let a = v[base + j];
                let b = v[base + j + 2];
                v[base + j] = _mm256_add_pd(a, b);
                v[base + j + 2] = _mm256_sub_pd(a, b);
            }
        }
        // Stage 5: stride 16
        for j in 0..4 {
            let a = v[j];
            let b = v[j + 4];
            v[j] = _mm256_add_pd(a, b);
            v[j + 4] = _mm256_sub_pd(a, b);
        }
    }

    #[target_feature(enable = "avx2", enable = "fma")]
    pub(crate) unsafe fn fwht32_unscaled_f64_avx2(x: &mut [f64; 32]) {
        unsafe {
            let p = x.as_mut_ptr();
            let mut v = [
                _mm256_loadu_pd(p),
                _mm256_loadu_pd(p.add(4)),
                _mm256_loadu_pd(p.add(8)),
                _mm256_loadu_pd(p.add(12)),
                _mm256_loadu_pd(p.add(16)),
                _mm256_loadu_pd(p.add(20)),
                _mm256_loadu_pd(p.add(24)),
                _mm256_loadu_pd(p.add(28)),
            ];
            fwht32_unscaled_f64_vecs(&mut v);
            for (k, &vk) in v.iter().enumerate() {
                _mm256_storeu_pd(p.add(k * 4), vk);
            }
        }
    }

    #[target_feature(enable = "avx2", enable = "fma")]
    pub(crate) unsafe fn diag_block32_loss_and_grad_f64_avx2(
        e: &[f64; 32],
        d_scaled: &[f64; 32],
        r_out: &mut [f64; 32],
    ) -> f64 {
        unsafe {
            let pe = e.as_ptr();
            let pd = d_scaled.as_ptr();
            let mut v = [
                _mm256_loadu_pd(pe),
                _mm256_loadu_pd(pe.add(4)),
                _mm256_loadu_pd(pe.add(8)),
                _mm256_loadu_pd(pe.add(12)),
                _mm256_loadu_pd(pe.add(16)),
                _mm256_loadu_pd(pe.add(20)),
                _mm256_loadu_pd(pe.add(24)),
                _mm256_loadu_pd(pe.add(28)),
            ];
            fwht32_unscaled_f64_vecs(&mut v);
            let mut acc = _mm256_setzero_pd();
            for (k, vk) in v.iter_mut().enumerate() {
                let d = _mm256_loadu_pd(pd.add(k * 4));
                let dt = _mm256_mul_pd(d, *vk);
                acc = _mm256_fmadd_pd(*vk, dt, acc);
                *vk = dt;
            }
            fwht32_unscaled_f64_vecs(&mut v);
            let po = r_out.as_mut_ptr();
            for (k, &vk) in v.iter().enumerate() {
                _mm256_storeu_pd(po.add(k * 4), vk);
            }
            hsum_pd(acc)
        }
    }

    #[target_feature(enable = "avx2", enable = "fma")]
    pub(crate) unsafe fn diag_block32_matvec_f64_avx2(
        v_in: &[f64; 32],
        d_scaled: &[f64; 32],
        out: &mut [f64; 32],
    ) {
        unsafe {
            let pv = v_in.as_ptr();
            let pd = d_scaled.as_ptr();
            let mut v = [
                _mm256_loadu_pd(pv),
                _mm256_loadu_pd(pv.add(4)),
                _mm256_loadu_pd(pv.add(8)),
                _mm256_loadu_pd(pv.add(12)),
                _mm256_loadu_pd(pv.add(16)),
                _mm256_loadu_pd(pv.add(20)),
                _mm256_loadu_pd(pv.add(24)),
                _mm256_loadu_pd(pv.add(28)),
            ];
            fwht32_unscaled_f64_vecs(&mut v);
            for (k, vk) in v.iter_mut().enumerate() {
                *vk = _mm256_mul_pd(*vk, _mm256_loadu_pd(pd.add(k * 4)));
            }
            fwht32_unscaled_f64_vecs(&mut v);
            let po = out.as_mut_ptr();
            for (k, &vk) in v.iter().enumerate() {
                _mm256_storeu_pd(po.add(k * 4), vk);
            }
        }
    }

    #[target_feature(enable = "avx2", enable = "fma")]
    #[inline]
    unsafe fn hsum_pd(v: __m256d) -> f64 {
        let lo = _mm256_castpd256_pd128(v);
        let hi = _mm256_extractf128_pd(v, 1);
        let s2 = _mm_add_pd(lo, hi);
        let s1 = _mm_add_sd(s2, _mm_unpackhi_pd(s2, s2));
        _mm_cvtsd_f64(s1)
    }

    #[target_feature(enable = "avx2", enable = "fma")]
    pub(crate) unsafe fn dense_block32_matvec_f64_avx2(
        h64: &[f64; 1024],
        v: &[f64; 32],
        out: &mut [f64; 32],
    ) {
        unsafe {
            let pv = v.as_ptr();
            let v0 = _mm256_loadu_pd(pv);
            let v1 = _mm256_loadu_pd(pv.add(4));
            let v2 = _mm256_loadu_pd(pv.add(8));
            let v3 = _mm256_loadu_pd(pv.add(12));
            let v4 = _mm256_loadu_pd(pv.add(16));
            let v5 = _mm256_loadu_pd(pv.add(20));
            let v6 = _mm256_loadu_pd(pv.add(24));
            let v7 = _mm256_loadu_pd(pv.add(28));
            let ph = h64.as_ptr();
            for (i, result) in out.iter_mut().enumerate() {
                let pr = ph.add(i * 32);
                let mut a0 = _mm256_mul_pd(_mm256_loadu_pd(pr), v0);
                let mut a1 = _mm256_mul_pd(_mm256_loadu_pd(pr.add(4)), v1);
                a0 = _mm256_fmadd_pd(_mm256_loadu_pd(pr.add(8)), v2, a0);
                a1 = _mm256_fmadd_pd(_mm256_loadu_pd(pr.add(12)), v3, a1);
                a0 = _mm256_fmadd_pd(_mm256_loadu_pd(pr.add(16)), v4, a0);
                a1 = _mm256_fmadd_pd(_mm256_loadu_pd(pr.add(20)), v5, a1);
                a0 = _mm256_fmadd_pd(_mm256_loadu_pd(pr.add(24)), v6, a0);
                a1 = _mm256_fmadd_pd(_mm256_loadu_pd(pr.add(28)), v7, a1);
                *result = hsum_pd(_mm256_add_pd(a0, a1));
            }
        }
    }

    #[target_feature(enable = "avx2", enable = "fma")]
    pub(crate) unsafe fn dense_block32_loss_and_grad_f64_avx2(
        h64: &[f64; 1024],
        e: &[f64; 32],
        cross: Option<&[f64; 32]>,
        r_out: &mut [f64; 32],
    ) -> f64 {
        unsafe {
            dense_block32_matvec_f64_avx2(h64, e, r_out);
            let mut loss = 0.0f64;
            if let Some(c) = cross {
                for i in 0..32 {
                    let h_e = r_out[i];
                    let ci = c[i];
                    r_out[i] = h_e + ci;
                    loss += e[i] * (h_e + 2.0 * ci);
                }
            } else {
                let pe = e.as_ptr();
                let pr = r_out.as_ptr();
                let mut acc = _mm256_setzero_pd();
                for k in (0..32).step_by(4) {
                    acc = _mm256_fmadd_pd(
                        _mm256_loadu_pd(pe.add(k)),
                        _mm256_loadu_pd(pr.add(k)),
                        acc,
                    );
                }
                loss = hsum_pd(acc);
            }
            loss
        }
    }

    #[target_feature(enable = "avx2", enable = "fma")]
    pub(crate) unsafe fn dense_block32_quad_loss_f64_avx2(h64: &[f64; 1024], e: &[f64; 32]) -> f64 {
        unsafe {
            let mut he = [0.0f64; 32];
            dense_block32_matvec_f64_avx2(h64, e, &mut he);
            let pe = e.as_ptr();
            let pr = he.as_ptr();
            let mut acc = _mm256_setzero_pd();
            for k in (0..32).step_by(4) {
                acc = _mm256_fmadd_pd(_mm256_loadu_pd(pe.add(k)), _mm256_loadu_pd(pr.add(k)), acc);
            }
            hsum_pd(acc)
        }
    }

    #[target_feature(enable = "avx2", enable = "fma")]
    pub(crate) unsafe fn rank1_update32_f64_avx2(r: &mut [f64; 32], h_row: &[f64], delta: f64) {
        unsafe {
            debug_assert!(h_row.len() >= 32);
            let dv = _mm256_set1_pd(delta);
            let pr = r.as_mut_ptr();
            let ph = h_row.as_ptr();
            for k in (0..32).step_by(4) {
                let cur = _mm256_loadu_pd(pr.add(k));
                let hv = _mm256_loadu_pd(ph.add(k));
                _mm256_storeu_pd(pr.add(k), _mm256_fmadd_pd(hv, dv, cur));
            }
        }
    }

    #[target_feature(enable = "avx2", enable = "fma")]
    #[allow(clippy::too_many_arguments)]
    pub(crate) unsafe fn axpy4_f64_avx2(
        dst: &mut [f64],
        d0: f64,
        r0: &[f64],
        d1: f64,
        r1: &[f64],
        d2: f64,
        r2: &[f64],
        d3: f64,
        r3: &[f64],
    ) {
        unsafe {
            let n = dst.len();
            debug_assert!(r0.len() >= n && r1.len() >= n && r2.len() >= n && r3.len() >= n);
            let vd0 = _mm256_set1_pd(d0);
            let vd1 = _mm256_set1_pd(d1);
            let vd2 = _mm256_set1_pd(d2);
            let vd3 = _mm256_set1_pd(d3);
            let pd = dst.as_mut_ptr();
            let p0 = r0.as_ptr();
            let p1 = r1.as_ptr();
            let p2 = r2.as_ptr();
            let p3 = r3.as_ptr();
            let mut i = 0usize;
            while i + 4 <= n {
                let mut v = _mm256_loadu_pd(pd.add(i));
                v = _mm256_fmadd_pd(vd0, _mm256_loadu_pd(p0.add(i)), v);
                v = _mm256_fmadd_pd(vd1, _mm256_loadu_pd(p1.add(i)), v);
                v = _mm256_fmadd_pd(vd2, _mm256_loadu_pd(p2.add(i)), v);
                v = _mm256_fmadd_pd(vd3, _mm256_loadu_pd(p3.add(i)), v);
                _mm256_storeu_pd(pd.add(i), v);
                i += 4;
            }
            while i < n {
                *pd.add(i) += d0 * *p0.add(i) + d1 * *p1.add(i) + d2 * *p2.add(i) + d3 * *p3.add(i);
                i += 1;
            }
        }
    }
}

#[cfg(target_arch = "aarch64")]
mod simd_neon {
    use std::arch::aarch64::*;

    #[inline]
    pub(crate) unsafe fn fwht32_unscaled_f32_neon(x: &mut [f32; 32]) {
        unsafe {
            let p = x.as_mut_ptr();
            let sign1: uint32x4_t = vld1q_u32([0u32, 0x8000_0000, 0, 0x8000_0000].as_ptr());
            let sign2: uint32x4_t = vld1q_u32([0u32, 0, 0x8000_0000, 0x8000_0000].as_ptr());
            let mut v = [
                vld1q_f32(p),
                vld1q_f32(p.add(4)),
                vld1q_f32(p.add(8)),
                vld1q_f32(p.add(12)),
                vld1q_f32(p.add(16)),
                vld1q_f32(p.add(20)),
                vld1q_f32(p.add(24)),
                vld1q_f32(p.add(28)),
            ];
            for slot in v.iter_mut() {
                let x0 = *slot;
                let s1 = vaddq_f32(
                    vrev64q_f32(x0),
                    vreinterpretq_f32_u32(veorq_u32(vreinterpretq_u32_f32(x0), sign1)),
                );
                *slot = vaddq_f32(
                    vextq_f32(s1, s1, 2),
                    vreinterpretq_f32_u32(veorq_u32(vreinterpretq_u32_f32(s1), sign2)),
                );
            }
            for k in (0..8).step_by(2) {
                let a = v[k];
                let b = v[k + 1];
                v[k] = vaddq_f32(a, b);
                v[k + 1] = vsubq_f32(a, b);
            }
            for base in [0usize, 4usize] {
                for j in 0..2 {
                    let a = v[base + j];
                    let b = v[base + j + 2];
                    v[base + j] = vaddq_f32(a, b);
                    v[base + j + 2] = vsubq_f32(a, b);
                }
            }
            for j in 0..4 {
                let a = v[j];
                let b = v[j + 4];
                v[j] = vaddq_f32(a, b);
                v[j + 4] = vsubq_f32(a, b);
            }
            for (k, &vk) in v.iter().enumerate() {
                vst1q_f32(p.add(k * 4), vk);
            }
        }
    }

    #[inline]
    pub(crate) unsafe fn fwht32_unscaled_f64_neon(x: &mut [f64; 32]) {
        unsafe {
            let p = x.as_mut_ptr();
            let sign1: uint64x2_t = vld1q_u64([0u64, 0x8000_0000_0000_0000].as_ptr());
            let mut v = [vdupq_n_f64(0.0); 16];
            for (k, slot) in v.iter_mut().enumerate() {
                let x0 = vld1q_f64(p.add(k * 2));
                *slot = vaddq_f64(
                    vextq_f64(x0, x0, 1),
                    vreinterpretq_f64_u64(veorq_u64(vreinterpretq_u64_f64(x0), sign1)),
                );
            }
            for step in [1usize, 2, 4, 8] {
                let mut base = 0;
                while base < 16 {
                    for j in 0..step {
                        let a = v[base + j];
                        let b = v[base + j + step];
                        v[base + j] = vaddq_f64(a, b);
                        v[base + j + step] = vsubq_f64(a, b);
                    }
                    base += step * 2;
                }
            }
            for (k, &vk) in v.iter().enumerate() {
                vst1q_f64(p.add(k * 2), vk);
            }
        }
    }

    #[inline]
    pub(crate) unsafe fn dense_block32_matvec_f64_neon(
        h64: &[f64; 1024],
        v: &[f64; 32],
        out: &mut [f64; 32],
    ) {
        unsafe {
            let pv = v.as_ptr();
            let ph = h64.as_ptr();
            for i in 0..32 {
                let pr = ph.add(i * 32);
                let mut a0 = vdupq_n_f64(0.0);
                let mut a1 = vdupq_n_f64(0.0);
                for k in (0..32).step_by(4) {
                    a0 = vfmaq_f64(a0, vld1q_f64(pr.add(k)), vld1q_f64(pv.add(k)));
                    a1 = vfmaq_f64(a1, vld1q_f64(pr.add(k + 2)), vld1q_f64(pv.add(k + 2)));
                }
                out[i] = vaddvq_f64(vaddq_f64(a0, a1));
            }
        }
    }

    #[inline]
    pub(crate) unsafe fn rank1_update32_f64_neon(r: &mut [f64; 32], h_row: &[f64], delta: f64) {
        unsafe {
            debug_assert!(h_row.len() >= 32);
            let dv = vdupq_n_f64(delta);
            let pr = r.as_mut_ptr();
            let ph = h_row.as_ptr();
            for k in (0..32).step_by(2) {
                let cur = vld1q_f64(pr.add(k));
                let hv = vld1q_f64(ph.add(k));
                vst1q_f64(pr.add(k), vfmaq_f64(cur, hv, dv));
            }
        }
    }

    #[inline]
    #[allow(clippy::too_many_arguments)]
    pub(crate) unsafe fn axpy4_f64_neon(
        dst: &mut [f64],
        d0: f64,
        r0: &[f64],
        d1: f64,
        r1: &[f64],
        d2: f64,
        r2: &[f64],
        d3: f64,
        r3: &[f64],
    ) {
        unsafe {
            let n = dst.len();
            debug_assert!(r0.len() >= n && r1.len() >= n && r2.len() >= n && r3.len() >= n);
            let vd0 = vdupq_n_f64(d0);
            let vd1 = vdupq_n_f64(d1);
            let vd2 = vdupq_n_f64(d2);
            let vd3 = vdupq_n_f64(d3);
            let pd = dst.as_mut_ptr();
            let p0 = r0.as_ptr();
            let p1 = r1.as_ptr();
            let p2 = r2.as_ptr();
            let p3 = r3.as_ptr();
            let mut i = 0usize;
            while i + 2 <= n {
                let mut v = vld1q_f64(pd.add(i));
                v = vfmaq_f64(v, vd0, vld1q_f64(p0.add(i)));
                v = vfmaq_f64(v, vd1, vld1q_f64(p1.add(i)));
                v = vfmaq_f64(v, vd2, vld1q_f64(p2.add(i)));
                v = vfmaq_f64(v, vd3, vld1q_f64(p3.add(i)));
                vst1q_f64(pd.add(i), v);
                i += 2;
            }
            while i < n {
                *pd.add(i) += d0 * *p0.add(i) + d1 * *p1.add(i) + d2 * *p2.add(i) + d3 * *p3.add(i);
                i += 1;
            }
        }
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

/// Exact `O(32 log 32)` diagonal-imatrix rotated loss `e^T (H_32 diag(d) H_32^T) e` in `f32`.
/// `d_scaled[k] = d[k].max(1e-6) / 32.0`.
#[inline(always)]
pub(crate) fn diag_block32_loss_only_f32(e: &[f32; 32], d_scaled: &[f32; 32]) -> f32 {
    #[cfg(target_arch = "x86_64")]
    {
        if has_avx2_fma() {
            // SAFETY: guarded by runtime AVX2+FMA CPU feature check.
            return unsafe { simd_x86::diag_block32_loss_only_f32_avx2(e, d_scaled) };
        }
    }
    let mut t = *e;
    fwht32_unscaled_f32(&mut t);
    let mut loss = 0.0f32;
    for i in 0..32 {
        let ti = t[i];
        loss += d_scaled[i] * ti * ti;
    }
    loss
}

/// Exact `O(32 log 32)` diagonal-imatrix rotated gradient `r = (H_32 diag(d) H_32^T) e` in `f32`.
#[inline(always)]
pub(crate) fn diag_block32_grad_f32(e: &[f32; 32], d_scaled: &[f32; 32], r_out: &mut [f32; 32]) {
    #[cfg(target_arch = "x86_64")]
    {
        if has_avx2_fma() {
            // SAFETY: guarded by runtime AVX2+FMA CPU feature check.
            unsafe {
                simd_x86::diag_block32_grad_f32_avx2(e, d_scaled, r_out);
            }
            return;
        }
    }
    let mut t = *e;
    fwht32_unscaled_f32(&mut t);
    for i in 0..32 {
        t[i] *= d_scaled[i];
    }
    fwht32_unscaled_f32(&mut t);
    *r_out = t;
}

/// Exact `O(32 log 32)` diagonal-imatrix rotated loss & gradient in `f64`.
#[inline(always)]
pub(crate) fn diag_block32_loss_and_grad_f64(
    e: &[f64; 32],
    d_scaled: &[f64; 32],
    r_out: &mut [f64; 32],
) -> f64 {
    #[cfg(target_arch = "x86_64")]
    {
        if has_avx2_fma() {
            // SAFETY: guarded by runtime AVX2+FMA CPU feature check.
            return unsafe { simd_x86::diag_block32_loss_and_grad_f64_avx2(e, d_scaled, r_out) };
        }
    }
    let mut t = *e;
    fwht32_unscaled_f64(&mut t);
    let mut loss = 0.0f64;
    for i in 0..32 {
        let ti = t[i];
        let dt = d_scaled[i] * ti;
        loss += ti * dt;
        t[i] = dt;
    }
    fwht32_unscaled_f64(&mut t);
    *r_out = t;
    loss
}

/// Exact `O(32 log 32)` diagonal-imatrix rotated matrix-vector product `out = H_rot * v` in `f64`.
#[inline(always)]
pub(crate) fn diag_block32_matvec_f64(v: &[f64; 32], d_scaled: &[f64; 32], out: &mut [f64; 32]) {
    #[cfg(target_arch = "x86_64")]
    {
        if has_avx2_fma() {
            // SAFETY: guarded by runtime AVX2+FMA CPU feature check.
            unsafe {
                simd_x86::diag_block32_matvec_f64_avx2(v, d_scaled, out);
            }
            return;
        }
    }
    let mut t = *v;
    fwht32_unscaled_f64(&mut t);
    for i in 0..32 {
        t[i] *= d_scaled[i];
    }
    fwht32_unscaled_f64(&mut t);
    *out = t;
}

/// SIMD-accelerated `32 × 32` `f64` matrix-vector product `out = H * v`.
#[inline(always)]
pub(crate) fn dense_block32_matvec_f64(h64: &[f64; 1024], v: &[f64; 32], out: &mut [f64; 32]) {
    #[cfg(target_arch = "x86_64")]
    {
        if has_avx2_fma() {
            // SAFETY: guarded by runtime AVX2+FMA CPU feature check.
            unsafe {
                simd_x86::dense_block32_matvec_f64_avx2(h64, v, out);
            }
            return;
        }
    }
    #[cfg(target_arch = "aarch64")]
    {
        // SAFETY: NEON is mandatory on aarch64 targets.
        unsafe {
            simd_neon::dense_block32_matvec_f64_neon(h64, v, out);
        }
        return;
    }
    #[allow(unreachable_code)]
    for i in 0..32 {
        let row = &h64[i * 32..(i + 1) * 32];
        let mut sum = 0.0f64;
        for j in 0..32 {
            sum += row[j] * v[j];
        }
        out[i] = sum;
    }
}

/// SIMD-accelerated `32 × 32` `f64` quadratic form + gradient (`r_out = H*e + cross`,
/// returns `e^T H e + 2 e^T cross`).
#[inline(always)]
pub(crate) fn dense_block32_loss_and_grad_f64(
    h64: &[f64; 1024],
    e: &[f64; 32],
    cross: Option<&[f64; 32]>,
    r_out: &mut [f64; 32],
) -> f64 {
    #[cfg(target_arch = "x86_64")]
    {
        if has_avx2_fma() {
            // SAFETY: guarded by runtime AVX2+FMA CPU feature check.
            return unsafe { simd_x86::dense_block32_loss_and_grad_f64_avx2(h64, e, cross, r_out) };
        }
    }
    dense_block32_matvec_f64(h64, e, r_out);
    let mut loss = 0.0f64;
    if let Some(c) = cross {
        for i in 0..32 {
            let h_e = r_out[i];
            let ci = c[i];
            r_out[i] = h_e + ci;
            loss += e[i] * (h_e + 2.0 * ci);
        }
    } else {
        for i in 0..32 {
            loss += e[i] * r_out[i];
        }
    }
    loss
}

/// SIMD-accelerated `32 × 32` `f64` quadratic form `e^T H e`.
#[inline(always)]
pub(crate) fn dense_block32_quad_loss_f64(h64: &[f64; 1024], e: &[f64; 32]) -> f64 {
    #[cfg(target_arch = "x86_64")]
    {
        if has_avx2_fma() {
            // SAFETY: guarded by runtime AVX2+FMA CPU feature check.
            return unsafe { simd_x86::dense_block32_quad_loss_f64_avx2(h64, e) };
        }
    }
    let mut he = [0.0f64; 32];
    dense_block32_matvec_f64(h64, e, &mut he);
    let mut loss = 0.0f64;
    for i in 0..32 {
        loss += e[i] * he[i];
    }
    loss
}

/// SIMD-accelerated contiguous `32`-element `f64` rank-1 update `r[0..32] += delta * row[0..32]`.
#[inline(always)]
pub(crate) fn rank1_update32_f64(r: &mut [f64; 32], row: &[f64], delta: f64) {
    debug_assert!(row.len() >= 32);
    #[cfg(target_arch = "x86_64")]
    {
        if has_avx2_fma() {
            // SAFETY: guarded by runtime AVX2+FMA CPU feature check; `row.len() >= 32`.
            unsafe {
                simd_x86::rank1_update32_f64_avx2(r, row, delta);
            }
            return;
        }
    }
    #[cfg(target_arch = "aarch64")]
    {
        // SAFETY: NEON is mandatory on aarch64; `row.len() >= 32`.
        unsafe {
            simd_neon::rank1_update32_f64_neon(r, row, delta);
        }
        return;
    }
    #[allow(unreachable_code)]
    for i in 0..32 {
        r[i] += row[i] * delta;
    }
}

/// SIMD-accelerated 4-way unrolled `f64` AXPY: `dst[i] += d0*r0[i] + d1*r1[i] + d2*r2[i] + d3*r3[i]`.
#[inline(always)]
#[allow(clippy::too_many_arguments)]
pub(crate) fn axpy4_f64(
    dst: &mut [f64],
    d0: f64,
    r0: &[f64],
    d1: f64,
    r1: &[f64],
    d2: f64,
    r2: &[f64],
    d3: f64,
    r3: &[f64],
) {
    #[cfg(target_arch = "x86_64")]
    {
        if has_avx2_fma() {
            // SAFETY: guarded by runtime AVX2+FMA CPU feature check.
            unsafe {
                simd_x86::axpy4_f64_avx2(dst, d0, r0, d1, r1, d2, r2, d3, r3);
            }
            return;
        }
    }
    #[cfg(target_arch = "aarch64")]
    {
        // SAFETY: NEON is mandatory on aarch64.
        unsafe {
            simd_neon::axpy4_f64_neon(dst, d0, r0, d1, r1, d2, r2, d3, r3);
        }
        return;
    }
    #[allow(unreachable_code)]
    for i in 0..dst.len() {
        dst[i] += d0 * r0[i] + d1 * r1[i] + d2 * r2[i] + d3 * r3[i];
    }
}

/// Precomputed per-32-column diagonal-imatrix block representation for fast BlockLDLQ & GSQ.
#[derive(Clone)]
pub(crate) struct DiagBlock32 {
    pub d_scaled_f64: [f64; 32],
    pub d_scaled_f32: [f32; 32],
    pub d_mean: f64,
    pub h_blk: [f64; 1024],
    pub u_blk: [f64; 1024],
    pub ldl_ok: bool,
}

/// Precomputed per-32-column block-diagonal rotated Hessian block (`DUBUHB32` 528-f32 layout).
#[derive(Clone)]
pub(crate) struct Block32Factor {
    pub h_blk: [f64; 1024],
    pub u_blk: [f64; 1024],
    pub ldl_ok: bool,
}

/// Expand & LDL-factor `cols / 32` packed upper-triangular `32 × 32` rotated Hessian blocks
/// (`(cols / 32) * 528` `f32` entries matching `DUBUHB32` order: `i in 0..32`, `j in i..32`).
pub(crate) fn block32_upper_factors(
    upper_blocks: &[f32],
    cols: usize,
) -> Result<Vec<Block32Factor>> {
    if cols == 0 || !cols.is_multiple_of(32) {
        return Err(CoreError::ShapeMismatch(format!(
            "block32_hessian cols {cols} must be non-zero and divisible by 32"
        )));
    }
    let bpr = cols / 32;
    let expected = bpr * BLOCK32_UPPER_ELEMS;
    if upper_blocks.len() != expected {
        return Err(CoreError::ShapeMismatch(format!(
            "block32_hessian upper_blocks len {} != expected {} ({bpr} blocks * {BLOCK32_UPPER_ELEMS})",
            upper_blocks.len(),
            expected
        )));
    }
    Ok((0..bpr)
        .into_par_iter()
        .map(|b| {
            let src = &upper_blocks[b * BLOCK32_UPPER_ELEMS..(b + 1) * BLOCK32_UPPER_ELEMS];
            let mut h_blk = [0.0f64; 1024];
            let mut idx = 0usize;
            for i in 0..32 {
                for j in i..32 {
                    let v = src[idx] as f64;
                    h_blk[i * 32 + j] = v;
                    h_blk[j * 32 + i] = v;
                    idx += 1;
                }
            }
            let (u_blk, ldl_ok) = factor_upper_ldl_32(&h_blk);
            Block32Factor {
                h_blk,
                u_blk,
                ldl_ok,
            }
        })
        .collect())
}

/// Build a masked `Block32Factor` where sparse outlier slots (bits set in `outlier_mask`)
/// are decoupled (`H[i, :] = H[:, i] = 0`, tiny diagonal `eps`) so dense quantization
/// optimizes the exact post-outlier objective `sum_{j,k not in S} e_j H[j,k] e_k`.
pub(crate) fn block32_factor_masked(base: &Block32Factor, outlier_mask: u32) -> Block32Factor {
    let mut h_blk = base.h_blk;
    let mut trace = 0.0f64;
    for i in 0..32 {
        trace += h_blk[i * 32 + i].max(0.0);
    }
    let eps = (trace / 32.0).max(1e-12) * 1e-10;
    for i in 0..32 {
        if (outlier_mask & (1u32 << i)) != 0 {
            for j in 0..32 {
                h_blk[i * 32 + j] = 0.0;
                h_blk[j * 32 + i] = 0.0;
            }
            h_blk[i * 32 + i] = eps;
        }
    }
    let (u_blk, ldl_ok) = factor_upper_ldl_32(&h_blk);
    Block32Factor {
        h_blk,
        u_blk,
        ldl_ok,
    }
}

/// Dense symmetric input Hessian `H = X^T X` (or rotated `H_rot = H_32 X^T X H_32^T`)
/// stored in row-major `f64` for second-order BlockLDLQ quantization and trace distortion scoring.
#[derive(Debug, Clone)]
pub struct HessianMatrix {
    pub cols: usize,
    pub data: Vec<f64>,
    pub token_count: f64,
}

impl HessianMatrix {
    pub fn zeros(cols: usize) -> Self {
        Self {
            cols,
            data: vec![0.0; cols * cols],
            token_count: 0.0,
        }
    }

    /// Construct a diagonal Hessian from a 1D imatrix variance vector.
    pub fn from_diagonal(diag: &[f32], token_count: f64) -> Self {
        let cols = diag.len();
        let mut h = Self::zeros(cols);
        for (i, &v) in diag.iter().enumerate() {
            h.data[i * cols + i] = (v as f64).max(0.0);
        }
        h.token_count = token_count.max(1.0);
        h
    }

    /// Accumulate `X^T X` over `n_tokens` row-major activation vectors `[n_tokens, cols]`.
    pub fn accumulate_activations(&mut self, x_rows: &[f32], n_tokens: usize) -> Result<()> {
        if n_tokens == 0 {
            return Ok(());
        }
        if x_rows.len() != n_tokens * self.cols {
            return Err(CoreError::ShapeMismatch(format!(
                "Hessian accumulate expected {} elems, got {}",
                n_tokens * self.cols,
                x_rows.len()
            )));
        }
        let c = self.cols;
        for t in 0..n_tokens {
            let row = &x_rows[t * c..(t + 1) * c];
            for i in 0..c {
                let xi = row[i] as f64;
                if xi == 0.0 {
                    continue;
                }
                let base = i * c;
                for j in i..c {
                    self.data[base + j] += xi * (row[j] as f64);
                }
            }
        }
        // Symmetrize upper -> lower
        for i in 0..c {
            for j in (i + 1)..c {
                self.data[j * c + i] = self.data[i * c + j];
            }
        }
        self.token_count += n_tokens as f64;
        Ok(())
    }

    /// Return normalized `H / max(token_count, 1)`.
    pub fn normalized(&self) -> Self {
        let inv = if self.token_count > 0.0 {
            1.0 / self.token_count
        } else {
            1.0
        };
        Self {
            cols: self.cols,
            data: self.data.iter().map(|&v| v * inv).collect(),
            token_count: 1.0,
        }
    }

    /// Compute `H_rot = H_32 * H * H_32^T` across 32-element blocks (`cols % 32 == 0`).
    pub fn rotate_fwht32(&self) -> Result<Self> {
        if !self.cols.is_multiple_of(32) {
            return Err(CoreError::ShapeMismatch(format!(
                "rotate_fwht32 cols {} must be divisible by 32",
                self.cols
            )));
        }
        let c = self.cols;
        let mut tmp = vec![0.0f64; c * c];
        // Left-multiply rows by H_32 along each 32-elem column block: tmp = H * H_32^T
        tmp.par_chunks_mut(c).enumerate().for_each(|(r, dst_row)| {
            let src_row = &self.data[r * c..(r + 1) * c];
            let mut blk = [0.0f32; 32];
            for b in 0..(c / 32) {
                for k in 0..32 {
                    blk[k] = src_row[b * 32 + k] as f32;
                }
                fwht_block32_inplace(&mut blk);
                for k in 0..32 {
                    dst_row[b * 32 + k] = blk[k] as f64;
                }
            }
        });

        // Multiply on the left by H_32 (across each 32-row strip along columns) in parallel.
        let mut out = vec![0.0f64; c * c];
        out.par_chunks_mut(32 * c)
            .enumerate()
            .for_each(|(rb, out_strip)| {
                let r0 = rb * 32;
                let mut blk = [0.0f32; 32];
                for col in 0..c {
                    for k in 0..32 {
                        blk[k] = tmp[(r0 + k) * c + col] as f32;
                    }
                    fwht_block32_inplace(&mut blk);
                    for k in 0..32 {
                        out_strip[k * c + col] = blk[k] as f64;
                    }
                }
            });
        // Enforce exact symmetry
        for i in 0..c {
            for j in (i + 1)..c {
                let avg = 0.5 * (out[i * c + j] + out[j * c + i]);
                out[i * c + j] = avg;
                out[j * c + i] = avg;
            }
        }
        Ok(Self {
            cols: c,
            data: out,
            token_count: self.token_count,
        })
    }

    /// Token-count-adaptive Tikhonov damping and shrinkage toward a layer's mean expert covariance
    /// for rare cold MoE experts (`N_tok < 50`).
    pub fn damp_moe_expert(&self, layer_mean: Option<&Self>, base_lambda: f64) -> Self {
        let c = self.cols;
        let n_tok = self.token_count.max(0.0);
        let mut out = self.normalized();
        if let Some(mean) = layer_mean
            && mean.cols == c
        {
            let mean_norm = mean.normalized();
            // Shrink rare cold experts smoothly toward the layer mean covariance
            let alpha = (50.0 / (n_tok + 50.0)).clamp(0.0, 1.0);
            if n_tok < 1.0 {
                out.data.copy_from_slice(&mean_norm.data);
            } else if alpha > 0.0 {
                for (d, &m) in out.data.iter_mut().zip(mean_norm.data.iter()) {
                    *d = (1.0 - alpha) * (*d) + alpha * m;
                }
            }
        }
        let mut diag_mean = 0.0f64;
        for i in 0..c {
            diag_mean += out.data[i * c + i].max(0.0);
        }
        diag_mean /= (c.max(1)) as f64;
        if diag_mean <= 0.0 {
            diag_mean = 1.0;
        }
        let lambda = base_lambda.max(1e-5) / n_tok.max(1.0).sqrt();
        let damp = lambda * diag_mean;
        for i in 0..c {
            out.data[i * c + i] += damp;
        }
        out
    }

    /// Compute reverse/upper-triangular factorization `H = U * D * U^T` where `U` is unit upper-triangular
    /// (`U[i, i] = 1.0`, `U[i, j] = 0` for `i > j`), suitable for forward column quantization `0..cols`.
    pub fn factor_upper_ldl(&self) -> Result<UpperLdlFactor> {
        let c = self.cols;
        if c == 0 {
            return Err(CoreError::ShapeMismatch("empty Hessian".into()));
        }
        let mut diag_mean = 0.0f64;
        for i in 0..c {
            diag_mean += self.data[i * c + i].max(0.0);
        }
        diag_mean = (diag_mean / c as f64).max(1e-8);

        for attempt in 0..6 {
            let damp = diag_mean * (1e-4 * 10.0f64.powi(attempt));
            let mut a = self.data.clone();
            for i in 0..c {
                a[i * c + i] += damp;
            }
            // Reverse-order LDL^T: factor from k = c-1 down to 0 -> produces upper unit U and D
            let mut u = vec![0.0f64; c * c];
            let mut d = vec![0.0f64; c];
            let mut u_k_d = vec![0.0f64; c];
            let mut ok = true;
            for k in (0..c).rev() {
                let mut sum_d = 0.0f64;
                let u_k = &u[k * c..(k + 1) * c];
                for m in (k + 1)..c {
                    let u_km = u_k[m];
                    let ud = u_km * d[m];
                    u_k_d[m] = ud;
                    sum_d += u_km * ud;
                }
                let dk = a[k * c + k] - sum_d;
                if !dk.is_finite() || dk <= 1e-12 * diag_mean {
                    ok = false;
                    break;
                }
                d[k] = dk;
                u[k * c + k] = 1.0;
                let inv_dk = 1.0 / dk;
                let tail_ukd = &u_k_d[(k + 1)..c];
                if k >= 256 && tail_ukd.len() >= 128 {
                    u[..k * c]
                        .par_chunks_mut(c)
                        .enumerate()
                        .for_each(|(i, u_i)| {
                            let u_i_tail = &u_i[(k + 1)..c];
                            let mut sum = 0.0f64;
                            for (ui_m, &ukd_m) in u_i_tail.iter().zip(tail_ukd.iter()) {
                                sum += (*ui_m) * ukd_m;
                            }
                            u_i[k] = (a[i * c + k] - sum) * inv_dk;
                        });
                } else {
                    for i in 0..k {
                        let u_i_tail = &u[i * c + k + 1..(i + 1) * c];
                        let mut sum = 0.0f64;
                        for (ui_m, &ukd_m) in u_i_tail.iter().zip(tail_ukd.iter()) {
                            sum += (*ui_m) * ukd_m;
                        }
                        u[i * c + k] = (a[i * c + k] - sum) * inv_dk;
                    }
                }
            }
            if ok {
                return Ok(UpperLdlFactor { cols: c, u, d });
            }
        }

        // Safe diagonal fallback
        let mut u = vec![0.0f64; c * c];
        let mut d = vec![0.0f64; c];
        for i in 0..c {
            u[i * c + i] = 1.0;
            d[i] = self.data[i * c + i].max(diag_mean * 1e-3);
        }
        Ok(UpperLdlFactor { cols: c, u, d })
    }

    /// Exact normalized output trace distortion:
    /// `tr((W - W_hat) * H * (W - W_hat)^T) / tr(W * H * W^T)`.
    pub fn normalized_trace_distortion(&self, w_orig: &[f32], w_quant: &[f32], rows: usize) -> f64 {
        let c = self.cols;
        if rows == 0 || c == 0 || w_orig.len() != rows * c || w_quant.len() != rows * c {
            return 0.0;
        }
        let mut err_tr = 0.0f64;
        let mut ref_tr = 0.0f64;
        for r in 0..rows {
            let wo = &w_orig[r * c..(r + 1) * c];
            let wq = &w_quant[r * c..(r + 1) * c];
            for i in 0..c {
                let ei = (wo[i] - wq[i]) as f64;
                let wi = wo[i] as f64;
                let mut h_e = 0.0f64;
                let mut h_w = 0.0f64;
                let h_row = &self.data[i * c..(i + 1) * c];
                for j in 0..c {
                    let hij = h_row[j];
                    h_e += hij * ((wo[j] - wq[j]) as f64);
                    h_w += hij * (wo[j] as f64);
                }
                err_tr += ei * h_e;
                ref_tr += wi * h_w;
            }
        }
        if ref_tr <= 1e-15 {
            0.0
        } else {
            (err_tr / ref_tr).max(0.0)
        }
    }
}

/// Upper-unit LDL factorization `H = U * diag(D) * U^T` for forward-column LDLQ error feedback.
#[derive(Debug, Clone)]
pub struct UpperLdlFactor {
    pub cols: usize,
    pub u: Vec<f64>,
    pub d: Vec<f64>,
}

/// Quantize a weight matrix `[rows, cols]` in the rotated FWHT-32 domain using **BlockLDLQ**
/// second-order linear error feedback, returning per-block `UE5M3` scales and integer codes `0..2^b`.
#[allow(clippy::too_many_arguments)]
pub fn block_ldlq_quantize_fwht_codes(
    weights: &[f32],
    rows: usize,
    cols: usize,
    h_rot: &HessianMatrix,
    half_offset: f32,
    max_code: u8,
    rms_scale_mult: f32,
    e2e_qp_polish: bool,
) -> Result<(Vec<u8>, Vec<u8>)> {
    validate_quant_shape("block_ldlq", weights, rows, cols, 32)?;
    if h_rot.cols != cols {
        return Err(CoreError::ShapeMismatch(format!(
            "block_ldlq Hessian cols {} != weight cols {cols}",
            h_rot.cols
        )));
    }
    let ldl = h_rot.factor_upper_ldl()?;
    let bpr = cols / 32;
    let max_code_f = max_code as f32;

    // Pre-extract contiguous 32×32 diagonal blocks in exact f64 (preserves full precision on
    // ill-conditioned correlated Hessians while keeping each 8 KiB block L1-resident).
    let mut h_blks_f64 = Vec::with_capacity(bpr);
    for b in 0..bpr {
        let c0 = b * 32;
        let mut h64 = [0.0f64; 1024];
        for i in 0..32 {
            let src = &h_rot.data[(c0 + i) * cols + c0..(c0 + i) * cols + c0 + 32];
            h64[i * 32..(i + 1) * 32].copy_from_slice(src);
        }
        h_blks_f64.push(h64);
    }

    let mut all_scales = vec![0u8; rows * bpr];
    let mut all_codes = vec![0u8; rows * cols];

    all_scales
        .par_chunks_mut(bpr)
        .zip(all_codes.par_chunks_mut(cols))
        .enumerate()
        .for_each_init(
            || (vec![0.0f32; cols], vec![0.0f64; cols], vec![0.0f64; cols]),
            |(w_rot, err, h_err), (row, (sc_row, q_row))| {
                w_rot.copy_from_slice(&weights[row * cols..(row + 1) * cols]);
                for b in 0..bpr {
                    fwht_block32_inplace(&mut w_rot[b * 32..(b + 1) * 32]);
                }

                let mut w_eff_blk = [0.0f32; 32];
                for (b, sc_slot) in sc_row.iter_mut().enumerate().take(bpr) {
                    let c0 = b * 32;
                    // Contiguous inter-block error feedback: fb_blk[0..32] += err[i] * U[i, c0..c0+32].
                    let mut fb_blk = [0.0f64; 32];
                    for i in 0..c0 {
                        let ei = err[i];
                        if ei == 0.0 {
                            continue;
                        }
                        let u_slice = &ldl.u[i * cols + c0..i * cols + c0 + 32];
                        rank1_update32_f64(&mut fb_blk, u_slice, ei);
                    }
                    let mut sum_sq = 0.0f32;
                    let mut amax = 0.0f32;
                    for k in 0..32 {
                        let v = w_rot[c0 + k] + fb_blk[k] as f32;
                        w_eff_blk[k] = v;
                        sum_sq += v * v;
                        amax = amax.max(v.abs());
                    }
                    let rms = (sum_sq / 32.0).sqrt();
                    let h64 = &h_blks_f64[b];
                    let half_off_f64 = half_offset as f64;
                    let s_byte =
                        search_best_ue5m3_byte(rms * rms_scale_mult, amax / half_offset, |s| {
                            let inv_s = if s > 0.0 { 1.0 / s } else { 0.0 };
                            let s64 = s as f64;
                            let mut e_blk = [0.0f64; 32];
                            for k in 0..32 {
                                let v = w_eff_blk[k];
                                let q =
                                    fast_round_clamp_u8(v * inv_s + half_offset, max_code_f) as f64;
                                e_blk[k] = (q - half_off_f64) * s64 - (v as f64);
                            }
                            dense_block32_quad_loss_f64(h64, &e_blk) as f32
                        });
                    let s_eff = ue5m3_to_f32(s_byte);
                    *sc_slot = s_byte;
                    let inv_s = if s_eff > 0.0 { 1.0 / s_eff } else { 0.0 };

                    // Sequential intra-block LDLQ rounding with contiguous row updates on fb_blk.
                    for k in 0..32 {
                        let col = c0 + k;
                        let target = w_rot[col] + fb_blk[k] as f32;
                        let q = fast_round_clamp_u8(target * inv_s + half_offset, max_code_f);
                        q_row[col] = q;
                        let w_hat = (q as f32 - half_offset) * s_eff;
                        let ek = (w_rot[col] - w_hat) as f64;
                        err[col] = ek;
                        if ek != 0.0 && k + 1 < 32 {
                            let u_row = &ldl.u[col * cols + c0..col * cols + c0 + 32];
                            for j in (k + 1)..32 {
                                fb_blk[j] += ek * u_row[j];
                            }
                        }
                    }
                }

                if e2e_qp_polish {
                    refine_row_ue5m3_scales_e2e_qp_with_scratch(
                        w_rot,
                        &h_rot.data,
                        &h_blks_f64,
                        cols,
                        half_offset,
                        q_row,
                        sc_row,
                        err,
                        h_err,
                    );
                }
            },
        );

    Ok((all_scales, all_codes))
}

/// EfficientQAT E2E-QP-style scale-only coordinate recovery in rotated Hessian space:
/// freezes quantized integer codes `q_row` and polishes each block's `UE5M3` scale byte
/// (checking `±2` neighborhood plus exact closed-form quadratic optimum `s* = B / A` `±1`)
/// to minimize `(w_rot - w_hat)^T H_rot (w_rot - w_hat)`.
pub fn refine_row_ue5m3_scales_e2e_qp(
    w_rot: &[f32],
    h_rot_data: &[f64],
    cols: usize,
    half_offset: f32,
    q_row: &[u8],
    sc_row: &mut [u8],
) {
    let bpr = cols / 32;
    let mut h_blks = Vec::with_capacity(bpr);
    for b in 0..bpr {
        let c0 = b * 32;
        let mut h64 = [0.0f64; 1024];
        for i in 0..32 {
            h64[i * 32..(i + 1) * 32]
                .copy_from_slice(&h_rot_data[(c0 + i) * cols + c0..(c0 + i) * cols + c0 + 32]);
        }
        h_blks.push(h64);
    }
    let mut err = vec![0.0f64; cols];
    let mut h_err = vec![0.0f64; cols];
    refine_row_ue5m3_scales_e2e_qp_with_scratch(
        w_rot,
        h_rot_data,
        &h_blks,
        cols,
        half_offset,
        q_row,
        sc_row,
        &mut err,
        &mut h_err,
    );
}

#[allow(clippy::too_many_arguments)]
fn refine_row_ue5m3_scales_e2e_qp_with_scratch(
    w_rot: &[f32],
    h_rot_data: &[f64],
    h_blks: &[[f64; 1024]],
    cols: usize,
    half_offset: f32,
    q_row: &[u8],
    sc_row: &mut [u8],
    err: &mut [f64],
    h_err: &mut [f64],
) {
    let bpr = cols / 32;
    let half_off = half_offset as f64;
    for (b, &sb) in sc_row.iter().enumerate().take(bpr) {
        let s = ue5m3_to_f32(sb) as f64;
        let c0 = b * 32;
        for k in 0..32 {
            let c = c0 + k;
            let wh = (q_row[c] as f64 - half_off) * s;
            err[c] = (w_rot[c] as f64) - wh;
        }
    }

    // Precompute h_err = H_rot * err once per row; maintain incrementally via symmetric row AXPY.
    for (i, slot) in h_err.iter_mut().enumerate().take(cols) {
        let row_h = &h_rot_data[i * cols..(i + 1) * cols];
        let mut sum = 0.0f64;
        for j in 0..cols {
            sum += row_h[j] * err[j];
        }
        *slot = sum;
    }

    for pass in 0..2 {
        let mut any_changed = false;
        for (b, sc_slot) in sc_row.iter_mut().enumerate().take(bpr) {
            let c0 = b * 32;
            let cur_b = *sc_slot;
            if cur_b == 0 {
                continue;
            }
            let h_blk = &h_blks[b];

            // cross[k] = h_err[c0 + k] - sum_m H_blk[k, m] * err[c0 + m], and g[k] = q - half_off.
            let mut g = [0.0f64; 32];
            for k in 0..32 {
                g[k] = q_row[c0 + k] as f64 - half_off;
            }
            // Loss(s) = (w - s*g)^T H_blk (w - s*g) + 2*(w - s*g)^T cross
            //         = s^2 * (g^T H_blk g) - 2*s * (g^T (H_blk w + cross)) + const
            let mut a_quad = 0.0f64;
            let mut b_quad = 0.0f64;
            for k in 0..32 {
                let row_h = &h_blk[k * 32..(k + 1) * 32];
                let mut h_g = 0.0f64;
                let mut h_e_blk = 0.0f64;
                for m in 0..32 {
                    let hkm = row_h[m];
                    h_g += hkm * g[m];
                    h_e_blk += hkm * err[c0 + m];
                }
                let cross_k = h_err[c0 + k] - h_e_blk;
                a_quad += g[k] * h_g;
                b_quad += h_g * (w_rot[c0 + k] as f64) + g[k] * cross_k;
            }

            let lo = cur_b.saturating_sub(2).max(8);
            let hi = cur_b.saturating_add(2);
            let mut best_b = cur_b;
            let s_cur = ue5m3_to_f32(cur_b) as f64;
            let mut best_val = s_cur * (a_quad * s_cur - 2.0 * b_quad);

            for cand in lo..=hi {
                let s = ue5m3_to_f32(cand) as f64;
                let val = s * (a_quad * s - 2.0 * b_quad);
                if val < best_val {
                    best_val = val;
                    best_b = cand;
                }
            }

            if best_b != cur_b {
                any_changed = true;
                *sc_slot = best_b;
                let s_new = ue5m3_to_f32(best_b) as f64;
                let ds = s_cur - s_new; // new_err - old_err = (s_cur - s_new) * g
                let mut de_blk = [0.0f64; 32];
                for k in 0..32 {
                    let c = c0 + k;
                    de_blk[k] = ds * g[k];
                    err[c] = (w_rot[c] as f64) - g[k] * s_new;
                }
                // On the last pass, earlier blocks 0..=b are never revisited; only update suffix.
                let i_start = if pass == 1 { c0 + 32 } else { 0 };
                if i_start < cols {
                    let h_err_dst = &mut h_err[i_start..cols];
                    for k4 in (0..32).step_by(4) {
                        let d0 = de_blk[k4];
                        let d1 = de_blk[k4 + 1];
                        let d2 = de_blk[k4 + 2];
                        let d3 = de_blk[k4 + 3];
                        let r0 = &h_rot_data[(c0 + k4) * cols + i_start..(c0 + k4 + 1) * cols];
                        let r1 = &h_rot_data[(c0 + k4 + 1) * cols + i_start..(c0 + k4 + 2) * cols];
                        let r2 = &h_rot_data[(c0 + k4 + 2) * cols + i_start..(c0 + k4 + 3) * cols];
                        let r3 = &h_rot_data[(c0 + k4 + 3) * cols + i_start..(c0 + k4 + 4) * cols];
                        axpy4_f64(h_err_dst, d0, r0, d1, r1, d2, r2, d3, r3);
                    }
                }
            }
        }
        if pass == 0 && !any_changed {
            break;
        }
    }
}

#[inline]
pub(crate) fn pack_codes_b2(codes: &[u8], rows: usize, cols: usize, shift_right: u32) -> Vec<u32> {
    let bpr = cols / 32;
    let mut rm = vec![0u32; rows * bpr * 2];
    rm.par_chunks_mut(bpr * 2)
        .enumerate()
        .for_each(|(r, dst_row)| {
            let src_row = &codes[r * cols..(r + 1) * cols];
            for b in 0..bpr {
                let mut w0 = 0u32;
                let mut w1 = 0u32;
                let base = b * 32;
                for i in 0..16 {
                    let q0 = ((src_row[base + i] as u32) >> shift_right) & 3;
                    let q1 = ((src_row[base + i + 16] as u32) >> shift_right) & 3;
                    w0 |= q0 << (i * 2);
                    w1 |= q1 << (i * 2);
                }
                dst_row[b * 2] = w0;
                dst_row[b * 2 + 1] = w1;
            }
        });
    pack_b2_rowquad(&rm, rows, bpr)
}

#[inline]
pub(crate) fn pack_codes_b1(codes: &[u8], rows: usize, cols: usize, shift_right: u32) -> Vec<u32> {
    let bpr = cols / 32;
    let mut rm = vec![0u32; rows * bpr];
    rm.par_chunks_mut(bpr).enumerate().for_each(|(r, dst_row)| {
        let src_row = &codes[r * cols..(r + 1) * cols];
        for (b, slot) in dst_row.iter_mut().enumerate().take(bpr) {
            let mut w = 0u32;
            let base = b * 32;
            for i in 0..32 {
                w |= (((src_row[base + i] as u32) >> shift_right) & 1) << i;
            }
            *slot = w;
        }
    });
    pack_b1_rowquad(&rm, rows, bpr)
}

#[inline]
pub(crate) fn pack_codes_b4(codes: &[u8], rows: usize, cols: usize, shift_right: u32) -> Vec<u32> {
    let bpr = cols / 32;
    let mut rm = vec![0u32; rows * bpr * 4];
    rm.par_chunks_mut(bpr * 4)
        .enumerate()
        .for_each(|(r, dst_row)| {
            let src_row = &codes[r * cols..(r + 1) * cols];
            for b in 0..bpr {
                let base = b * 32;
                for chunk in 0..4 {
                    let mut w = 0u32;
                    let cbase = base + chunk * 8;
                    for j in 0..8 {
                        let nib = ((src_row[cbase + j] as u32) >> shift_right) & 0x0F;
                        w |= nib << (j * 4);
                    }
                    dst_row[b * 4 + chunk] = w;
                }
            }
        });
    pack_b4_rowquad(&rm, rows, bpr)
}

pub fn quantize_u2_i8_block_ldlq(
    weights: &[f32],
    rows: usize,
    cols: usize,
    h_rot: &HessianMatrix,
    e2e_qp: bool,
) -> Result<RepackedU2I8> {
    let (raw_sc, codes) =
        block_ldlq_quantize_fwht_codes(weights, rows, cols, h_rot, 1.5, 3, 0.996, e2e_qp)?;
    let bpr = cols / 32;
    Ok(RepackedU2I8 {
        rows,
        cols,
        padded_rows: rows.div_ceil(4) * 4,
        plane_b2: pack_codes_b2(&codes, rows, cols, 0),
        scales: pack_rowquad_ue5m3_scales(&raw_sc, rows, bpr),
    })
}

pub fn quantize_u3_sliced_block_ldlq(
    weights: &[f32],
    rows: usize,
    cols: usize,
    h_rot: &HessianMatrix,
    e2e_qp: bool,
) -> Result<RepackedU3Sliced> {
    let (raw_sc, codes) =
        block_ldlq_quantize_fwht_codes(weights, rows, cols, h_rot, 3.5, 7, 0.586, e2e_qp)?;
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

pub fn quantize_uspq3_ldlq_block_ldlq(
    weights: &[f32],
    rows: usize,
    cols: usize,
    h_rot: &HessianMatrix,
    e2e_qp: bool,
) -> Result<RepackedUSpq3Ldlq> {
    if cols > 65535 {
        return Err(CoreError::ShapeMismatch(format!(
            "uspq3_ldlq cols {cols} must be <= 65535"
        )));
    }
    validate_quant_shape("uspq3_ldlq_hess", weights, rows, cols, 32)?;
    let bpr = cols / 32;
    let k_keep = SPQ3_LDLQ_OUTLIERS_PER_ROW.min(cols);
    let mut w_rot_orig = weights.to_vec();
    w_rot_orig.par_chunks_mut(cols).for_each(|row_slice| {
        for b in 0..bpr {
            fwht_block32_inplace(&mut row_slice[b * 32..(b + 1) * 32]);
        }
    });

    // Rank outlier sensitivity by h_rot[c, c] * w_rot[c]^2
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

    let dense = quantize_u3_sliced_block_ldlq(&w_scrubbed_spatial, rows, cols, h_rot, e2e_qp)?;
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
                let scale = crate::core::rowquad::unpack_rowquad_ue5m3(&dense.scales, bpr, row, b);
                let idx_in_b = c % 32;
                let w2 = crate::core::rowquad::unpack_b2_rowquad(
                    &dense.plane_b2,
                    bpr,
                    row,
                    b,
                    idx_in_b / 16,
                );
                let w1 = crate::core::rowquad::unpack_b1_rowquad(&dense.plane_b1, bpr, row, b);
                let b2 = (w2 >> ((idx_in_b % 16) * 2)) & 3;
                let b1 = (w1 >> idx_in_b) & 1;
                let dense_val = (((b2 << 1) | b1) as f32 - 3.5) * scale;
                let delta = orig_rot[c] - dense_val;
                out_row[slot] = (c as u32) | ((f32_to_bf16_bits(delta) as u32) << 16);
            }
        });

    // Verify bf16 roundtrip helper import stays used cleanly
    let _ = bf16_bits_to_f32(0);
    Ok(RepackedUSpq3Ldlq { dense, outliers })
}

pub fn quantize_uprog24_block_ldlq(
    weights: &[f32],
    rows: usize,
    cols: usize,
    h_rot: &HessianMatrix,
    e2e_qp: bool,
) -> Result<RepackedUProg24> {
    let (raw_sc, codes) =
        block_ldlq_quantize_fwht_codes(weights, rows, cols, h_rot, 7.5, 15, 0.29, e2e_qp)?;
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
    Ok(RepackedUProg24 {
        rows,
        cols,
        padded_rows,
        plane_hi,
        plane_lo,
        scales: pack_rowquad_ue5m3_scales(&raw_sc, rows, bpr),
    })
}

pub fn quantize_uprog45_block_ldlq(
    weights: &[f32],
    rows: usize,
    cols: usize,
    h_rot: &HessianMatrix,
    e2e_qp: bool,
) -> Result<RepackedUProg45> {
    let (raw_sc, codes) =
        block_ldlq_quantize_fwht_codes(weights, rows, cols, h_rot, 15.5, 31, 0.145, e2e_qp)?;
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

pub fn quantize_uprog46_block_ldlq(
    weights: &[f32],
    rows: usize,
    cols: usize,
    h_rot: &HessianMatrix,
    e2e_qp: bool,
) -> Result<RepackedUProg46> {
    let (raw_sc, codes) =
        block_ldlq_quantize_fwht_codes(weights, rows, cols, h_rot, 31.5, 63, 0.0725, e2e_qp)?;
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

fn factor_upper_ldl_32(h_blk: &[f64; 1024]) -> ([f64; 1024], bool) {
    let mut diag_mean = 0.0f64;
    for i in 0..32 {
        diag_mean += h_blk[i * 32 + i].max(0.0);
    }
    diag_mean = (diag_mean / 32.0).max(1e-8);

    for attempt in 0..5 {
        let damp = diag_mean * (1e-4 * 10.0f64.powi(attempt));
        let mut a = *h_blk;
        for i in 0..32 {
            a[i * 32 + i] += damp;
        }
        let mut u = [0.0f64; 1024];
        let mut d = [0.0f64; 32];
        let mut ok = true;
        for k in (0..32).rev() {
            let mut sum_d = 0.0f64;
            for m in (k + 1)..32 {
                let u_km = u[k * 32 + m];
                sum_d += u_km * u_km * d[m];
            }
            let dk = a[k * 32 + k] - sum_d;
            if !dk.is_finite() || dk <= 1e-12 * diag_mean {
                ok = false;
                break;
            }
            d[k] = dk;
            u[k * 32 + k] = 1.0;
            let inv_dk = 1.0 / dk;
            for i in 0..k {
                let mut sum = 0.0f64;
                for m in (k + 1)..32 {
                    sum += u[i * 32 + m] * u[k * 32 + m] * d[m];
                }
                u[i * 32 + k] = (a[i * 32 + k] - sum) * inv_dk;
            }
        }
        if ok {
            return (u, true);
        }
    }
    ([0.0f64; 1024], false)
}

pub(crate) fn block32_diag_blocks(diag: &[f32]) -> Vec<DiagBlock32> {
    let bpr = diag.len() / 32;
    (0..bpr)
        .into_par_iter()
        .map(|b| {
            let mut d_scaled_f64 = [0.0f64; 32];
            let mut d_scaled_f32 = [0.0f32; 32];
            let mut d_fwht = [0.0f64; 32];
            let mut d_mean = 0.0f64;
            for k in 0..32 {
                let dk = (diag[b * 32 + k] as f64).max(1e-6);
                let ds = dk * (1.0 / 32.0);
                d_scaled_f64[k] = ds;
                d_scaled_f32[k] = ds as f32;
                d_fwht[k] = ds;
                d_mean += ds;
            }
            fwht32_unscaled_f64(&mut d_fwht);
            let mut h_blk = [0.0f64; 1024];
            for i in 0..32 {
                for j in 0..32 {
                    h_blk[i * 32 + j] = d_fwht[i ^ j];
                }
            }
            let (u_blk, ldl_ok) = factor_upper_ldl_32(&h_blk);
            DiagBlock32 {
                d_scaled_f64,
                d_scaled_f32,
                d_mean,
                h_blk,
                u_blk,
                ldl_ok,
            }
        })
        .collect()
}

/// Fast `O(cols)`-memory BlockLDLQ + E2E-QP quantizer when only a diagonal imatrix variance
/// vector is available (`H_32 diag(d) H_32^T` is strictly 32×32 block-diagonal).
#[allow(clippy::too_many_arguments)]
pub fn block32_diag_ldlq_quantize_fwht_codes(
    weights: &[f32],
    rows: usize,
    cols: usize,
    diag_opt: Option<&[f32]>,
    half_offset: f32,
    max_code: u8,
    rms_scale_mult: f32,
    e2e_qp_polish: bool,
) -> Result<(Vec<u8>, Vec<u8>)> {
    validate_quant_shape("block32_diag_ldlq", weights, rows, cols, 32)?;
    if let Some(d) = diag_opt
        && d.len() != cols
    {
        return Err(CoreError::ShapeMismatch(format!(
            "block32_diag_ldlq diag len {} != cols {cols}",
            d.len()
        )));
    }
    let bpr = cols / 32;
    let max_code_f = max_code as f32;
    let half_off_f64 = half_offset as f64;
    let blocks = diag_opt.map(block32_diag_blocks);

    let mut all_scales = vec![0u8; rows * bpr];
    let mut all_codes = vec![0u8; rows * cols];

    all_scales
        .par_chunks_mut(bpr)
        .zip(all_codes.par_chunks_mut(cols))
        .enumerate()
        .for_each(|(row, (sc_row, q_row))| {
            let src_row = &weights[row * cols..(row + 1) * cols];
            let mut blk = [0.0f32; 32];
            for (b, sc_slot) in sc_row.iter_mut().enumerate().take(bpr) {
                let c0 = b * 32;
                blk.copy_from_slice(&src_row[c0..c0 + 32]);
                fwht_block32_inplace(&mut blk);
                let mut sum_sq = 0.0f32;
                let mut amax = 0.0f32;
                for &v in &blk {
                    sum_sq += v * v;
                    amax = amax.max(v.abs());
                }
                let rms = (sum_sq / 32.0).sqrt();

                if let Some(ref blks) = blocks {
                    let db = &blks[b];
                    let cur_b =
                        search_best_ue5m3_byte(rms * rms_scale_mult, amax / half_offset, |s| {
                            let inv_s = if s > 0.0 { 1.0 / s } else { 0.0 };
                            let mut e_blk = [0.0f32; 32];
                            for k in 0..32 {
                                let q =
                                    fast_round_clamp_u8(blk[k] * inv_s + half_offset, max_code_f)
                                        as f32;
                                e_blk[k] = (q - half_offset) * s - blk[k];
                            }
                            diag_block32_loss_only_f32(&e_blk, &db.d_scaled_f32)
                        });
                    let s_eff = ue5m3_to_f32(cur_b);
                    let inv_s = if s_eff > 0.0 { 1.0 / s_eff } else { 0.0 };

                    // Contiguous row-wise intra-block LDLQ feedback.
                    let mut fb = [0.0f64; 32];
                    let mut g = [0.0f64; 32];
                    for k in 0..32 {
                        let target = blk[k] + fb[k] as f32;
                        let q = fast_round_clamp_u8(target * inv_s + half_offset, max_code_f);
                        q_row[c0 + k] = q;
                        let gk = q as f64 - half_off_f64;
                        g[k] = gk;
                        let ek = (blk[k] as f64) - gk * (s_eff as f64);
                        if db.ldl_ok && ek != 0.0 && k + 1 < 32 {
                            let u_row = &db.u_blk[k * 32..(k + 1) * 32];
                            for j in (k + 1)..32 {
                                fb[j] += ek * u_row[j];
                            }
                        }
                    }

                    let mut best_b = cur_b;
                    if e2e_qp_polish && cur_b != 0 {
                        // Exact O(32 log 32) 1D quadratic scale evaluation:
                        // Loss(s) = s^2 * (g^T H g) - 2*s * (g^T H w) + const
                        let mut h_g = [0.0f64; 32];
                        diag_block32_matvec_f64(&g, &db.d_scaled_f64, &mut h_g);
                        let mut a_quad = 0.0f64;
                        let mut b_quad = 0.0f64;
                        for k in 0..32 {
                            a_quad += g[k] * h_g[k];
                            b_quad += h_g[k] * (blk[k] as f64);
                        }
                        let s_cur = s_eff as f64;
                        let mut best_val = s_cur * (a_quad * s_cur - 2.0 * b_quad);
                        let lo = cur_b.saturating_sub(2).max(8);
                        let hi = cur_b.saturating_add(2);
                        for cand in lo..=hi {
                            let sc = ue5m3_to_f32(cand) as f64;
                            let val = sc * (a_quad * sc - 2.0 * b_quad);
                            if val < best_val {
                                best_val = val;
                                best_b = cand;
                            }
                        }
                        if a_quad > 1e-30 && b_quad > 0.0 {
                            let star_b = f32_to_ue5m3((b_quad / a_quad) as f32).max(8);
                            let slo = star_b.saturating_sub(1).max(8);
                            let shi = star_b.saturating_add(1);
                            for cand in slo..=shi {
                                let sc = ue5m3_to_f32(cand) as f64;
                                let val = sc * (a_quad * sc - 2.0 * b_quad);
                                if val < best_val {
                                    best_val = val;
                                    best_b = cand;
                                }
                            }
                        }
                    }
                    *sc_slot = best_b;
                } else {
                    let cur_b =
                        search_best_ue5m3_byte(rms * rms_scale_mult, amax / half_offset, |s| {
                            let inv_s = if s > 0.0 { 1.0 / s } else { 0.0 };
                            let mut e = 0.0f32;
                            for &v in &blk {
                                let q =
                                    fast_round_clamp_u8(v * inv_s + half_offset, max_code_f) as f32;
                                let d = (q - half_offset) * s - v;
                                e += d * d;
                            }
                            e
                        });
                    let s_eff = ue5m3_to_f32(cur_b);
                    let inv_s = if s_eff > 0.0 { 1.0 / s_eff } else { 0.0 };
                    let mut a_quad = 0.0f64;
                    let mut b_quad = 0.0f64;
                    for k in 0..32 {
                        let q = fast_round_clamp_u8(blk[k] * inv_s + half_offset, max_code_f);
                        q_row[c0 + k] = q;
                        let gk = q as f64 - half_off_f64;
                        a_quad += gk * gk;
                        b_quad += gk * (blk[k] as f64);
                    }
                    let mut best_b = cur_b;
                    if e2e_qp_polish && cur_b != 0 {
                        let s_cur = s_eff as f64;
                        let mut best_val = s_cur * (a_quad * s_cur - 2.0 * b_quad);
                        let lo = cur_b.saturating_sub(2).max(8);
                        let hi = cur_b.saturating_add(2);
                        for cand in lo..=hi {
                            let sc = ue5m3_to_f32(cand) as f64;
                            let val = sc * (a_quad * sc - 2.0 * b_quad);
                            if val < best_val {
                                best_val = val;
                                best_b = cand;
                            }
                        }
                        if a_quad > 1e-30 && b_quad > 0.0 {
                            let star_b = f32_to_ue5m3((b_quad / a_quad) as f32).max(8);
                            let slo = star_b.saturating_sub(1).max(8);
                            let shi = star_b.saturating_add(1);
                            for cand in slo..=shi {
                                let sc = ue5m3_to_f32(cand) as f64;
                                let val = sc * (a_quad * sc - 2.0 * b_quad);
                                if val < best_val {
                                    best_val = val;
                                    best_b = cand;
                                }
                            }
                        }
                    }
                    *sc_slot = best_b;
                }
            }
        });

    Ok((all_scales, all_codes))
}

pub fn quantize_u2_i8_block32_diag_ldlq(
    weights: &[f32],
    rows: usize,
    cols: usize,
    diag_opt: Option<&[f32]>,
    e2e_qp: bool,
) -> Result<RepackedU2I8> {
    let (raw_sc, codes) = block32_diag_ldlq_quantize_fwht_codes(
        weights, rows, cols, diag_opt, 1.5, 3, 0.996, e2e_qp,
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

pub fn quantize_u3_sliced_block32_diag_ldlq(
    weights: &[f32],
    rows: usize,
    cols: usize,
    diag_opt: Option<&[f32]>,
    e2e_qp: bool,
) -> Result<RepackedU3Sliced> {
    let (raw_sc, codes) = block32_diag_ldlq_quantize_fwht_codes(
        weights, rows, cols, diag_opt, 3.5, 7, 0.586, e2e_qp,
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

pub fn quantize_uspq3_ldlq_block32_diag_ldlq(
    weights: &[f32],
    rows: usize,
    cols: usize,
    diag_opt: Option<&[f32]>,
    e2e_qp: bool,
) -> Result<RepackedUSpq3Ldlq> {
    if cols > 65535 {
        return Err(CoreError::ShapeMismatch(format!(
            "uspq3_ldlq cols {cols} must be <= 65535"
        )));
    }
    validate_quant_shape("uspq3_ldlq_diag", weights, rows, cols, 32)?;
    let bpr = cols / 32;
    let k_keep = SPQ3_LDLQ_OUTLIERS_PER_ROW.min(cols);
    let mut w_rot_orig = weights.to_vec();
    w_rot_orig.par_chunks_mut(cols).for_each(|row_slice| {
        for b in 0..bpr {
            fwht_block32_inplace(&mut row_slice[b * 32..(b + 1) * 32]);
        }
    });

    // Diagonal importance rotated into each block's diagonal h_rot[b*32..]. Note h_rot[c, c] = avg(d_blk).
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

    let dense =
        quantize_u3_sliced_block32_diag_ldlq(&w_scrubbed_spatial, rows, cols, diag_opt, e2e_qp)?;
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
                let scale = crate::core::rowquad::unpack_rowquad_ue5m3(&dense.scales, bpr, row, b);
                let idx_in_b = c % 32;
                let w2 = crate::core::rowquad::unpack_b2_rowquad(
                    &dense.plane_b2,
                    bpr,
                    row,
                    b,
                    idx_in_b / 16,
                );
                let w1 = crate::core::rowquad::unpack_b1_rowquad(&dense.plane_b1, bpr, row, b);
                let b2 = (w2 >> ((idx_in_b % 16) * 2)) & 3;
                let b1 = (w1 >> idx_in_b) & 1;
                let dense_val = (((b2 << 1) | b1) as f32 - 3.5) * scale;
                let delta = orig_rot[c] - dense_val;
                out_row[slot] = (c as u32) | ((f32_to_bf16_bits(delta) as u32) << 16);
            }
        });

    Ok(RepackedUSpq3Ldlq { dense, outliers })
}

pub fn quantize_uprog24_block32_diag_ldlq(
    weights: &[f32],
    rows: usize,
    cols: usize,
    diag_opt: Option<&[f32]>,
    e2e_qp: bool,
) -> Result<RepackedUProg24> {
    let (raw_sc, codes) = block32_diag_ldlq_quantize_fwht_codes(
        weights, rows, cols, diag_opt, 7.5, 15, 0.29, e2e_qp,
    )?;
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
    Ok(RepackedUProg24 {
        rows,
        cols,
        padded_rows,
        plane_hi,
        plane_lo,
        scales: pack_rowquad_ue5m3_scales(&raw_sc, rows, bpr),
    })
}

pub fn quantize_uprog45_block32_diag_ldlq(
    weights: &[f32],
    rows: usize,
    cols: usize,
    diag_opt: Option<&[f32]>,
    e2e_qp: bool,
) -> Result<RepackedUProg45> {
    let (raw_sc, codes) = block32_diag_ldlq_quantize_fwht_codes(
        weights, rows, cols, diag_opt, 15.5, 31, 0.145, e2e_qp,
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

pub fn quantize_uprog46_block32_diag_ldlq(
    weights: &[f32],
    rows: usize,
    cols: usize,
    diag_opt: Option<&[f32]>,
    e2e_qp: bool,
) -> Result<RepackedUProg46> {
    let (raw_sc, codes) = block32_diag_ldlq_quantize_fwht_codes(
        weights, rows, cols, diag_opt, 31.5, 63, 0.0725, e2e_qp,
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

/// Quantize a single already-FWHT-rotated 32-element weight block using a `Block32Factor`.
#[inline]
pub(crate) fn block32_hessian_ldlq_quantize_single_block(
    blk: &[f32; 32],
    bf: &Block32Factor,
    half_offset: f32,
    max_code: u8,
    rms_scale_mult: f32,
    e2e_qp_polish: bool,
    active_count: usize,
) -> (u8, [u8; 32]) {
    let max_code_f = max_code as f32;
    let half_off_f64 = half_offset as f64;
    let mut sum_sq = 0.0f32;
    let mut amax = 0.0f32;
    for &v in blk {
        sum_sq += v * v;
        amax = amax.max(v.abs());
    }
    let rms = (sum_sq / (active_count.max(1) as f32)).sqrt();

    let cur_b = search_best_ue5m3_byte(rms * rms_scale_mult, amax / half_offset, |s| {
        let inv_s = if s > 0.0 { 1.0 / s } else { 0.0 };
        let s64 = s as f64;
        let mut e_blk = [0.0f64; 32];
        for k in 0..32 {
            let q = fast_round_clamp_u8(blk[k] * inv_s + half_offset, max_code_f) as f64;
            e_blk[k] = (q - half_off_f64) * s64 - (blk[k] as f64);
        }
        dense_block32_quad_loss_f64(&bf.h_blk, &e_blk) as f32
    });
    let s_eff = ue5m3_to_f32(cur_b);
    let inv_s = if s_eff > 0.0 { 1.0 / s_eff } else { 0.0 };

    let mut q_out = [0u8; 32];
    let mut fb = [0.0f64; 32];
    let mut g = [0.0f64; 32];
    for k in 0..32 {
        let target = blk[k] + fb[k] as f32;
        let q = fast_round_clamp_u8(target * inv_s + half_offset, max_code_f);
        q_out[k] = q;
        let gk = q as f64 - half_off_f64;
        g[k] = gk;
        let ek = (blk[k] as f64) - gk * (s_eff as f64);
        if bf.ldl_ok && ek != 0.0 && k + 1 < 32 {
            let u_row = &bf.u_blk[k * 32..(k + 1) * 32];
            for j in (k + 1)..32 {
                fb[j] += ek * u_row[j];
            }
        }
    }

    let mut best_b = cur_b;
    if e2e_qp_polish && cur_b != 0 {
        let mut h_g = [0.0f64; 32];
        dense_block32_matvec_f64(&bf.h_blk, &g, &mut h_g);
        let mut a_quad = 0.0f64;
        let mut b_quad = 0.0f64;
        for k in 0..32 {
            a_quad += g[k] * h_g[k];
            b_quad += h_g[k] * (blk[k] as f64);
        }
        let s_cur = s_eff as f64;
        let mut best_val = s_cur * (a_quad * s_cur - 2.0 * b_quad);
        let lo = cur_b.saturating_sub(2).max(8);
        let hi = cur_b.saturating_add(2);
        for cand in lo..=hi {
            let sc = ue5m3_to_f32(cand) as f64;
            let val = sc * (a_quad * sc - 2.0 * b_quad);
            if val < best_val {
                best_val = val;
                best_b = cand;
            }
        }
        if a_quad > 1e-30 && b_quad > 0.0 {
            let star_b = f32_to_ue5m3((b_quad / a_quad) as f32).max(8);
            let slo = star_b.saturating_sub(1).max(8);
            let shi = star_b.saturating_add(1);
            for cand in slo..=shi {
                let sc = ue5m3_to_f32(cand) as f64;
                let val = sc * (a_quad * sc - 2.0 * b_quad);
                if val < best_val {
                    best_val = val;
                    best_b = cand;
                }
            }
        }
    }
    (best_b, q_out)
}

/// RAM-safe `O(cols)`-memory BlockLDLQ + E2E-QP quantizer consuming per-block upper-triangular
/// `32 × 32` FWHT-rotated Hessians (`(cols / 32) * 528` `f32`s matching the `DUBUHB32` layout).
#[allow(clippy::too_many_arguments)]
pub fn block32_hessian_ldlq_quantize_fwht_codes(
    weights: &[f32],
    rows: usize,
    cols: usize,
    upper_blocks: &[f32],
    half_offset: f32,
    max_code: u8,
    rms_scale_mult: f32,
    e2e_qp_polish: bool,
) -> Result<(Vec<u8>, Vec<u8>)> {
    validate_quant_shape("block32_hessian_ldlq", weights, rows, cols, 32)?;
    let factors = block32_upper_factors(upper_blocks, cols)?;
    let bpr = cols / 32;

    let mut all_scales = vec![0u8; rows * bpr];
    let mut all_codes = vec![0u8; rows * cols];

    all_scales
        .par_chunks_mut(bpr)
        .zip(all_codes.par_chunks_mut(cols))
        .enumerate()
        .for_each(|(row, (sc_row, q_row))| {
            let src_row = &weights[row * cols..(row + 1) * cols];
            let mut blk = [0.0f32; 32];
            for (b, sc_slot) in sc_row.iter_mut().enumerate().take(bpr) {
                let c0 = b * 32;
                blk.copy_from_slice(&src_row[c0..c0 + 32]);
                fwht_block32_inplace(&mut blk);
                let (best_b, q_blk) = block32_hessian_ldlq_quantize_single_block(
                    &blk,
                    &factors[b],
                    half_offset,
                    max_code,
                    rms_scale_mult,
                    e2e_qp_polish,
                    32,
                );
                *sc_slot = best_b;
                q_row[c0..c0 + 32].copy_from_slice(&q_blk);
            }
        });

    Ok((all_scales, all_codes))
}

pub fn quantize_u2_i8_block32_hessian_ldlq(
    weights: &[f32],
    rows: usize,
    cols: usize,
    upper_blocks: &[f32],
    e2e_qp: bool,
) -> Result<RepackedU2I8> {
    let (raw_sc, codes) = block32_hessian_ldlq_quantize_fwht_codes(
        weights,
        rows,
        cols,
        upper_blocks,
        1.5,
        3,
        0.996,
        e2e_qp,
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

pub fn quantize_u3_sliced_block32_hessian_ldlq(
    weights: &[f32],
    rows: usize,
    cols: usize,
    upper_blocks: &[f32],
    e2e_qp: bool,
) -> Result<RepackedU3Sliced> {
    let (raw_sc, codes) = block32_hessian_ldlq_quantize_fwht_codes(
        weights,
        rows,
        cols,
        upper_blocks,
        3.5,
        7,
        0.586,
        e2e_qp,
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

pub fn quantize_uspq3_ldlq_block32_hessian_ldlq(
    weights: &[f32],
    rows: usize,
    cols: usize,
    upper_blocks: &[f32],
    e2e_qp: bool,
) -> Result<RepackedUSpq3Ldlq> {
    if cols > 65535 {
        return Err(CoreError::ShapeMismatch(format!(
            "uspq3_ldlq_block32_hess cols {cols} must be <= 65535"
        )));
    }
    validate_quant_shape("uspq3_ldlq_block32_hess", weights, rows, cols, 32)?;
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
                let (best_b, q_blk) = if mask == 0 {
                    block32_hessian_ldlq_quantize_single_block(
                        &blk,
                        &factors[b],
                        3.5,
                        7,
                        0.586,
                        e2e_qp,
                        32,
                    )
                } else {
                    let masked_bf = block32_factor_masked(&factors[b], mask);
                    let active = 32usize.saturating_sub(mask.count_ones() as usize).max(1);
                    block32_hessian_ldlq_quantize_single_block(
                        &blk, &masked_bf, 3.5, 7, 0.586, e2e_qp, active,
                    )
                };
                *sc_slot = best_b;
                q_row[c0..c0 + 32].copy_from_slice(&q_blk);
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
                let scale = crate::core::rowquad::unpack_rowquad_ue5m3(&dense.scales, bpr, row, b);
                let idx_in_b = c % 32;
                let w2 = crate::core::rowquad::unpack_b2_rowquad(
                    &dense.plane_b2,
                    bpr,
                    row,
                    b,
                    idx_in_b / 16,
                );
                let w1 = crate::core::rowquad::unpack_b1_rowquad(&dense.plane_b1, bpr, row, b);
                let b2 = (w2 >> ((idx_in_b % 16) * 2)) & 3;
                let b1 = (w1 >> idx_in_b) & 1;
                let dense_val = (((b2 << 1) | b1) as f32 - 3.5) * scale;
                let delta = orig_rot[c] - dense_val;
                out_row[slot] = (c as u32) | ((f32_to_bf16_bits(delta) as u32) << 16);
            }
        });

    Ok(RepackedUSpq3Ldlq { dense, outliers })
}

pub fn quantize_uprog24_block32_hessian_ldlq(
    weights: &[f32],
    rows: usize,
    cols: usize,
    upper_blocks: &[f32],
    e2e_qp: bool,
) -> Result<RepackedUProg24> {
    let (raw_sc, codes) = block32_hessian_ldlq_quantize_fwht_codes(
        weights,
        rows,
        cols,
        upper_blocks,
        7.5,
        15,
        0.29,
        e2e_qp,
    )?;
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
    Ok(RepackedUProg24 {
        rows,
        cols,
        padded_rows,
        plane_hi,
        plane_lo,
        scales: pack_rowquad_ue5m3_scales(&raw_sc, rows, bpr),
    })
}

pub fn quantize_uprog45_block32_hessian_ldlq(
    weights: &[f32],
    rows: usize,
    cols: usize,
    upper_blocks: &[f32],
    e2e_qp: bool,
) -> Result<RepackedUProg45> {
    let (raw_sc, codes) = block32_hessian_ldlq_quantize_fwht_codes(
        weights,
        rows,
        cols,
        upper_blocks,
        15.5,
        31,
        0.145,
        e2e_qp,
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

pub fn quantize_uprog46_block32_hessian_ldlq(
    weights: &[f32],
    rows: usize,
    cols: usize,
    upper_blocks: &[f32],
    e2e_qp: bool,
) -> Result<RepackedUProg46> {
    let (raw_sc, codes) = block32_hessian_ldlq_quantize_fwht_codes(
        weights,
        rows,
        cols,
        upper_blocks,
        31.5,
        63,
        0.0725,
        e2e_qp,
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
    use crate::core::rowquad::{
        dequantize_u2_i8_row, dequantize_u3_sliced_row, quantize_u2_i8_with_imatrix,
        quantize_u3_sliced_with_imatrix,
    };

    #[test]
    fn block_ldlq_beats_diagonal_imatrix_on_correlated_hessian() {
        let rows = 8;
        let cols = 128;
        let n_tokens = 256;

        // Build correlated activations: strong cross-block & intra-block feature correlation
        let mut x = vec![0.0f32; n_tokens * cols];
        let mut state = 0x1234_5678_9ABC_DEF0u64;
        let mut next_n = || -> f32 {
            state = state.wrapping_add(0x9E37_79B9_7F4A_7C15);
            let mut z = state;
            z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
            z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
            z ^= z >> 31;
            (((z >> 40) as f32) / 16_777_216.0f32) - 0.5
        };
        for t in 0..n_tokens {
            let f0 = next_n() * 4.0;
            let f1 = next_n() * 4.0;
            for c in 0..cols {
                let corr = if c % 4 == 0 {
                    f0
                } else if c % 4 == 1 {
                    0.92 * f0 + 0.1 * f1
                } else {
                    0.5 * f1 + next_n() * 0.4
                };
                x[t * cols + c] = corr;
            }
        }

        let mut h = HessianMatrix::zeros(cols);
        h.accumulate_activations(&x, n_tokens).unwrap();
        let h_rot = h.rotate_fwht32().unwrap();
        let diag: Vec<f32> = (0..cols)
            .map(|c| (h.data[c * cols + c] / h.token_count) as f32)
            .collect();

        let mut w = vec![0.0f32; rows * cols];
        for (i, w_slot) in w.iter_mut().enumerate().take(rows * cols) {
            *w_slot = ((i as f32) * 0.13).sin() * 0.25 + ((i as f32) * 0.07).cos() * 0.12;
        }

        // Compare U2_I8 (2.25 bpw) & U3_SLICED (3.25 bpw): BlockLDLQ vs diagonal imatrix
        let h_norm = h.normalized();
        let q2_diag = quantize_u2_i8_with_imatrix(&w, rows, cols, Some(&diag)).unwrap();
        let q2_ldlq = quantize_u2_i8_block_ldlq(&w, rows, cols, &h_rot, true).unwrap();
        let mut rec_diag = vec![0.0f32; rows * cols];
        let mut rec_ldlq = vec![0.0f32; rows * cols];
        for r in 0..rows {
            dequantize_u2_i8_row(&q2_diag, r, &mut rec_diag[r * cols..(r + 1) * cols]).unwrap();
            dequantize_u2_i8_row(&q2_ldlq, r, &mut rec_ldlq[r * cols..(r + 1) * cols]).unwrap();
        }
        let d2_diag = h_norm.normalized_trace_distortion(&w, &rec_diag, rows);
        let d2_ldlq = h_norm.normalized_trace_distortion(&w, &rec_ldlq, rows);
        assert!(
            d2_ldlq < d2_diag,
            "U2_I8 BlockLDLQ distortion ({d2_ldlq:.6}) must be < diagonal imatrix ({d2_diag:.6})"
        );

        let q3_diag = quantize_u3_sliced_with_imatrix(&w, rows, cols, Some(&diag)).unwrap();
        let q3_ldlq = quantize_u3_sliced_block_ldlq(&w, rows, cols, &h_rot, true).unwrap();
        for r in 0..rows {
            dequantize_u3_sliced_row(&q3_diag, r, &mut rec_diag[r * cols..(r + 1) * cols], false)
                .unwrap();
            dequantize_u3_sliced_row(&q3_ldlq, r, &mut rec_ldlq[r * cols..(r + 1) * cols], false)
                .unwrap();
        }
        let d3_diag = h_norm.normalized_trace_distortion(&w, &rec_diag, rows);
        let d3_ldlq = h_norm.normalized_trace_distortion(&w, &rec_ldlq, rows);
        assert!(
            d3_ldlq < d3_diag,
            "U3_SLICED BlockLDLQ distortion ({d3_ldlq:.6}) must be < diagonal imatrix ({d3_diag:.6})"
        );
    }

    #[test]
    fn rare_cold_moe_expert_hessian_damping_handles_rank_deficiency() {
        let cols = 64;
        let mut mean_h = HessianMatrix::zeros(cols);
        let x_mean = vec![1.0f32; 200 * cols];
        mean_h.accumulate_activations(&x_mean, 200).unwrap();

        // Cold expert saw only 3 tokens -> rank 3 < 64
        let mut cold_h = HessianMatrix::zeros(cols);
        let mut x_cold = vec![0.0f32; 3 * cols];
        for t in 0..3 {
            x_cold[t * cols + t] = 5.0;
        }
        cold_h.accumulate_activations(&x_cold, 3).unwrap();
        let damped = cold_h.damp_moe_expert(Some(&mean_h), 0.05);
        let rot = damped.rotate_fwht32().unwrap();
        let ldl = rot.factor_upper_ldl().unwrap();
        assert!(ldl.d.iter().all(|v| v.is_finite() && *v > 0.0));
        assert!(ldl.u.iter().all(|v| v.is_finite()));
    }

    #[test]
    fn fast_block32_diag_ldlq_matches_full_diagonal_hessian() {
        let rows = 8;
        let cols = 128;
        let mut w = vec![0.0f32; rows * cols];
        for (i, slot) in w.iter_mut().enumerate() {
            *slot = ((i as f32) * 0.19).sin() * 0.3 + ((i as f32) * 0.07).cos() * 0.1;
        }
        let diag: Vec<f32> = (0..cols).map(|c| 1.0 + ((c % 32) as f32) * 0.25).collect();
        let h_rot = HessianMatrix::from_diagonal(&diag, 64.0)
            .rotate_fwht32()
            .unwrap();

        let full = quantize_u3_sliced_block_ldlq(&w, rows, cols, &h_rot, true).unwrap();
        let fast = quantize_u3_sliced_block32_diag_ldlq(&w, rows, cols, Some(&diag), true).unwrap();
        let h_diag = HessianMatrix::from_diagonal(&diag, 64.0).normalized();
        let mut rec_full = vec![0.0f32; rows * cols];
        let mut rec_fast = vec![0.0f32; rows * cols];
        for r in 0..rows {
            dequantize_u3_sliced_row(&full, r, &mut rec_full[r * cols..(r + 1) * cols], false)
                .unwrap();
            dequantize_u3_sliced_row(&fast, r, &mut rec_fast[r * cols..(r + 1) * cols], false)
                .unwrap();
        }
        let d_full = h_diag.normalized_trace_distortion(&w, &rec_full, rows);
        let d_fast = h_diag.normalized_trace_distortion(&w, &rec_fast, rows);
        assert!(
            (d_full - d_fast).abs() < 1e-3,
            "fast block32 diag LDLQ distortion {d_fast:.6} drifted from full diagonal {d_full:.6}"
        );
    }

    #[test]
    fn hessian_archive_roundtrip_and_auto_rotation() {
        let cols = 64;
        let mut h = HessianMatrix::zeros(cols);
        let mut x = vec![0.0f32; 48 * cols];
        for (i, v) in x.iter_mut().enumerate() {
            *v = ((i as f32) * 0.17).sin() + if i % 7 == 0 { 1.5 } else { 0.0 };
        }
        h.accumulate_activations(&x, 48).unwrap();
        let expected_rot = h.rotate_fwht32().unwrap();

        let mut archive = HessianArchive::new();
        archive.insert("blk.0.attn_q.weight", &h, false).unwrap();
        archive
            .insert("blk.0.attn_k.weight", &expected_rot, true)
            .unwrap();

        let tmp = std::env::temp_dir().join(format!(
            "dubu_hess_arch_test_{}.dubu-hes",
            std::process::id()
        ));
        archive.write_to(&tmp).unwrap();
        let loaded = HessianArchive::load(&tmp).unwrap();
        let _ = std::fs::remove_file(&tmp);

        assert_eq!(loaded.len(), 2);
        assert!(
            loaded
                .get_rotated("blk.9.missing.weight", cols)
                .unwrap()
                .is_none()
        );

        let got_from_unrot = loaded
            .get_rotated("blk.0.attn_q.weight", cols)
            .unwrap()
            .unwrap();
        let got_from_rot = loaded
            .get_rotated("blk.0.attn_k.weight", cols)
            .unwrap()
            .unwrap();
        assert!((got_from_unrot.token_count - 48.0).abs() < 1e-6);
        assert!((got_from_rot.token_count - 48.0).abs() < 1e-6);
        let max_err_unrot = expected_rot
            .data
            .iter()
            .zip(got_from_unrot.data.iter())
            .fold(0.0f64, |m, (&a, &b)| m.max((a - b).abs()));
        let max_err_rot = expected_rot
            .data
            .iter()
            .zip(got_from_rot.data.iter())
            .fold(0.0f64, |m, (&a, &b)| m.max((a - b).abs()));
        assert!(max_err_unrot < 1e-4, "max_err_unrot={max_err_unrot}");
        assert!(max_err_rot < 1e-4, "max_err_rot={max_err_rot}");
    }

    #[test]
    fn diag_fwht32_loss_and_grad_matches_dense_rotated_hessian() {
        let diag: Vec<f32> = (0..64)
            .map(|c| {
                if c % 32 == 3 {
                    75.0
                } else if c % 7 == 0 {
                    11.5
                } else {
                    1.0 + (c as f32) * 0.05
                }
            })
            .collect();
        let blocks = block32_diag_blocks(&diag);
        assert_eq!(blocks.len(), 2);

        for (b, db) in blocks.iter().enumerate() {
            let mut e64 = [0.0f64; 32];
            let mut e32 = [0.0f32; 32];
            for i in 0..32 {
                let v = (((b * 32 + i) as f32) * 0.37).sin() * 0.8;
                e64[i] = v as f64;
                e32[i] = v;
            }
            // Dense reference: r_ref = h_blk * e, loss_ref = e^T r_ref
            let mut r_ref = [0.0f64; 32];
            let mut loss_ref = 0.0f64;
            for i in 0..32 {
                let mut sum = 0.0f64;
                for j in 0..32 {
                    sum += db.h_blk[i * 32 + j] * e64[j];
                }
                r_ref[i] = sum;
                loss_ref += e64[i] * sum;
            }
            let mut r_fast = [0.0f64; 32];
            let loss_fast = diag_block32_loss_and_grad_f64(&e64, &db.d_scaled_f64, &mut r_fast);
            assert!(
                (loss_fast - loss_ref).abs() <= 1e-11 * loss_ref.abs().max(1.0),
                "f64 diag FWHT loss mismatch: fast={loss_fast} ref={loss_ref}"
            );
            for i in 0..32 {
                assert!(
                    (r_fast[i] - r_ref[i]).abs() <= 1e-11 * r_ref[i].abs().max(1.0),
                    "f64 diag FWHT grad[{i}] mismatch: fast={} ref={}",
                    r_fast[i],
                    r_ref[i]
                );
            }
            let loss_f32 = diag_block32_loss_only_f32(&e32, &db.d_scaled_f32) as f64;
            assert!(
                (loss_f32 - loss_ref).abs() <= 1e-5 * loss_ref.abs().max(1.0),
                "f32 diag FWHT loss mismatch: fast={loss_f32} ref={loss_ref}"
            );
        }
    }

    #[test]
    fn e2e_qp_incremental_h_err_is_monotonic() {
        let cols = 128usize;
        let n_tok = 192usize;
        let mut x = vec![0.0f32; n_tok * cols];
        for t in 0..n_tok {
            let f = ((t as f32) * 0.23).sin() * 2.0;
            for c in 0..cols {
                x[t * cols + c] = if c % 3 == 0 {
                    f
                } else {
                    0.7 * f + (((t * cols + c) as f32) * 0.11).cos() * 0.5
                };
            }
        }
        let mut h = HessianMatrix::zeros(cols);
        h.accumulate_activations(&x, n_tok).unwrap();
        let h_rot = h.rotate_fwht32().unwrap();
        let w: Vec<f32> = (0..cols)
            .map(|c| ((c as f32) * 0.17).sin() * 0.35)
            .collect();
        let (sc_no_qp, q_no_qp) =
            block_ldlq_quantize_fwht_codes(&w, 1, cols, &h_rot, 3.5, 7, 0.586, false).unwrap();
        let mut w_rot = w.clone();
        for b in 0..(cols / 32) {
            fwht_block32_inplace(&mut w_rot[b * 32..(b + 1) * 32]);
        }
        let eval_row = |sc: &[u8]| -> f64 {
            let mut e = vec![0.0f64; cols];
            for (b, &sb) in sc.iter().enumerate() {
                let s = ue5m3_to_f32(sb) as f64;
                for k in 0..32 {
                    let c = b * 32 + k;
                    e[c] = (w_rot[c] as f64) - (q_no_qp[c] as f64 - 3.5) * s;
                }
            }
            let mut loss = 0.0f64;
            for i in 0..cols {
                let row = &h_rot.data[i * cols..(i + 1) * cols];
                let mut he = 0.0f64;
                for j in 0..cols {
                    he += row[j] * e[j];
                }
                loss += e[i] * he;
            }
            loss
        };
        let before = eval_row(&sc_no_qp);
        let mut sc_qp = sc_no_qp.clone();
        refine_row_ue5m3_scales_e2e_qp(&w_rot, &h_rot.data, cols, 3.5, &q_no_qp, &mut sc_qp);
        let after = eval_row(&sc_qp);
        assert!(
            after <= before + 1e-12,
            "E2E-QP scale polish regressed loss: after={after} > before={before}"
        );
    }

    #[test]
    fn simd_kernels_match_scalar_reference() {
        let mut x32 = [0.0f32; 32];
        let mut x64 = [0.0f64; 32];
        let mut d32 = [0.0f32; 32];
        let mut d64 = [0.0f64; 32];
        for i in 0..32 {
            let v = ((i as f32) * 0.41).sin() * 1.3 - 0.2;
            x32[i] = v;
            x64[i] = v as f64;
            let d = (1.0 + ((i % 7) as f32) * 3.5) / 32.0;
            d32[i] = d;
            d64[i] = d as f64;
        }
        let mut s32 = x32;
        let mut f32_simd = x32;
        fwht32_unscaled_f32_scalar(&mut s32);
        fwht32_unscaled_f32(&mut f32_simd);
        for i in 0..32 {
            assert!(
                (s32[i] - f32_simd[i]).abs() < 1e-5,
                "fwht32 f32 mismatch at {i}: scalar={} simd={}",
                s32[i],
                f32_simd[i]
            );
        }

        let mut s64 = x64;
        let mut f64_simd = x64;
        fwht32_unscaled_f64_scalar(&mut s64);
        fwht32_unscaled_f64(&mut f64_simd);
        for i in 0..32 {
            assert!(
                (s64[i] - f64_simd[i]).abs() < 1e-12,
                "fwht32 f64 mismatch at {i}: scalar={} simd={}",
                s64[i],
                f64_simd[i]
            );
        }

        let mut h64 = [0.0f64; 1024];
        for i in 0..32 {
            for j in i..32 {
                let v =
                    (((i * 13 + j * 7) as f64) * 0.19).cos() * 0.5 + if i == j { 4.0 } else { 0.0 };
                h64[i * 32 + j] = v;
                h64[j * 32 + i] = v;
            }
        }
        let mut mv_ref = [0.0f64; 32];
        let mut quad_ref = 0.0f64;
        for i in 0..32 {
            let mut sum = 0.0f64;
            for j in 0..32 {
                sum += h64[i * 32 + j] * x64[j];
            }
            mv_ref[i] = sum;
            quad_ref += x64[i] * sum;
        }
        let mut mv_simd = [0.0f64; 32];
        dense_block32_matvec_f64(&h64, &x64, &mut mv_simd);
        for i in 0..32 {
            assert!(
                (mv_ref[i] - mv_simd[i]).abs() < 1e-12,
                "dense matvec mismatch at {i}"
            );
        }
        let quad_simd = dense_block32_quad_loss_f64(&h64, &x64);
        assert!((quad_ref - quad_simd).abs() < 1e-11);

        let mut r_ref = x64;
        let mut r_simd = x64;
        for i in 0..32 {
            r_ref[i] += h64[3 * 32 + i] * 0.37;
        }
        rank1_update32_f64(&mut r_simd, &h64[3 * 32..4 * 32], 0.37);
        for i in 0..32 {
            assert!((r_ref[i] - r_simd[i]).abs() < 1e-12);
        }

        let mut dst_ref = vec![0.25f64; 37];
        let mut dst_simd = dst_ref.clone();
        let rows_a: Vec<Vec<f64>> = (0..4)
            .map(|k| {
                (0..37)
                    .map(|j| ((k * 37 + j) as f64 * 0.13).sin())
                    .collect()
            })
            .collect();
        for i in 0..37 {
            dst_ref[i] +=
                0.3 * rows_a[0][i] - 0.7 * rows_a[1][i] + 1.1 * rows_a[2][i] - 0.2 * rows_a[3][i];
        }
        axpy4_f64(
            &mut dst_simd,
            0.3,
            &rows_a[0],
            -0.7,
            &rows_a[1],
            1.1,
            &rows_a[2],
            -0.2,
            &rows_a[3],
        );
        for i in 0..37 {
            assert!((dst_ref[i] - dst_simd[i]).abs() < 1e-12);
        }
    }

    #[test]
    fn block32_hessian_ldlq_beats_diagonal_on_correlated_blocks() {
        use crate::core::rowquad::{
            dequantize_uprog24_row, dequantize_uprog45_row, dequantize_uprog46_row,
            dequantize_uspq3_ldlq_row,
        };
        let rows = 16usize;
        let cols = 128usize;
        let n_tokens = 256usize;
        let mut x = vec![0.0f32; n_tokens * cols];
        let mut state = 0x55AA_33CC_1122_7788u64;
        let mut next_n = || -> f32 {
            state = state.wrapping_add(0x9E37_79B9_7F4A_7C15);
            let mut z = state;
            z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
            z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
            z ^= z >> 31;
            (((z >> 40) as f32) / 16_777_216.0f32) - 0.5
        };
        for t in 0..n_tokens {
            for b in 0..(cols / 32) {
                let f0 = next_n() * 4.0;
                let f1 = next_n() * 3.0;
                for k in 0..32 {
                    let c = b * 32 + k;
                    x[t * cols + c] = if k % 3 == 0 {
                        f0
                    } else if k % 3 == 1 {
                        0.93 * f0 + 0.12 * f1
                    } else {
                        0.4 * f1 + next_n() * 0.35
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
        let mut rec_d = vec![0.0f32; rows * cols];
        let mut rec_b = vec![0.0f32; rows * cols];

        macro_rules! check_b32 {
            ($label:expr, $diag_q:expr, $b32_q:expr, $deq:expr) => {{
                let qd = $diag_q.unwrap();
                let qb = $b32_q.unwrap();
                for r in 0..rows {
                    $deq(&qd, r, &mut rec_d[r * cols..(r + 1) * cols]).unwrap();
                    $deq(&qb, r, &mut rec_b[r * cols..(r + 1) * cols]).unwrap();
                }
                let dd = h_norm.normalized_trace_distortion(&w, &rec_d, rows);
                let db = h_norm.normalized_trace_distortion(&w, &rec_b, rows);
                assert!(
                    db < dd,
                    "{} block32-H LDLQ {db:.6} must beat diag LDLQ {dd:.6}",
                    $label
                );
            }};
        }

        check_b32!(
            "DQ2",
            quantize_u2_i8_block32_diag_ldlq(&w, rows, cols, Some(&diag), true),
            quantize_u2_i8_block32_hessian_ldlq(&w, rows, cols, &upper_blocks, true),
            dequantize_u2_i8_row
        );
        check_b32!(
            "DQ3",
            quantize_u3_sliced_block32_diag_ldlq(&w, rows, cols, Some(&diag), true),
            quantize_u3_sliced_block32_hessian_ldlq(&w, rows, cols, &upper_blocks, true),
            |q, r, o| dequantize_u3_sliced_row(q, r, o, false)
        );
        check_b32!(
            "DQ3X",
            quantize_uspq3_ldlq_block32_diag_ldlq(&w, rows, cols, Some(&diag), true),
            quantize_uspq3_ldlq_block32_hessian_ldlq(&w, rows, cols, &upper_blocks, true),
            dequantize_uspq3_ldlq_row
        );
        check_b32!(
            "DQ4",
            quantize_uprog24_block32_diag_ldlq(&w, rows, cols, Some(&diag), true),
            quantize_uprog24_block32_hessian_ldlq(&w, rows, cols, &upper_blocks, true),
            |q, r, o| dequantize_uprog24_row(q, r, o, false)
        );
        check_b32!(
            "DQ5",
            quantize_uprog45_block32_diag_ldlq(&w, rows, cols, Some(&diag), true),
            quantize_uprog45_block32_hessian_ldlq(&w, rows, cols, &upper_blocks, true),
            |q, r, o| dequantize_uprog45_row(q, r, o, false)
        );
        check_b32!(
            "DQ6",
            quantize_uprog46_block32_diag_ldlq(&w, rows, cols, Some(&diag), true),
            quantize_uprog46_block32_hessian_ldlq(&w, rows, cols, &upper_blocks, true),
            |q, r, o| dequantize_uprog46_row(q, r, o, 6)
        );
    }
}

/// Magic bytes for binary Hessian archive sidecars (`.dubu-hes`).
pub const HESSIAN_ARCHIVE_MAGIC: &[u8; 8] = b"DUBUHES1";

#[derive(Debug, Clone, serde::Serialize, serde::Deserialize)]
struct HessianArchiveEntry {
    name: String,
    cols: usize,
    token_count: f64,
    is_rotated: bool,
    offset: u64,
    len: u64,
}

#[derive(Debug, Clone, serde::Serialize, serde::Deserialize)]
struct HessianArchiveHeader {
    version: u32,
    entries: Vec<HessianArchiveEntry>,
}

/// Compact deterministic binary archive (`DUBUHES1`) holding symmetric activation Hessians
/// (`f32` upper-triangular packed payloads) indexed by tensor name.
#[derive(Debug, Clone, Default)]
pub struct HessianArchive {
    entries: std::collections::BTreeMap<String, StoredHessian>,
}

#[derive(Debug, Clone)]
struct StoredHessian {
    cols: usize,
    token_count: f64,
    is_rotated: bool,
    upper_f32: Vec<f32>,
}

impl HessianArchive {
    pub fn new() -> Self {
        Self::default()
    }

    pub fn len(&self) -> usize {
        self.entries.len()
    }

    pub fn is_empty(&self) -> bool {
        self.entries.is_empty()
    }

    pub fn insert(
        &mut self,
        name: impl Into<String>,
        h: &HessianMatrix,
        is_rotated: bool,
    ) -> Result<()> {
        let c = h.cols;
        if c == 0 || h.data.len() != c * c {
            return Err(CoreError::ShapeMismatch(format!(
                "HessianArchive insert shape mismatch: cols={c}, len={}",
                h.data.len()
            )));
        }
        let tri_len = c * (c + 1) / 2;
        let mut upper = Vec::with_capacity(tri_len);
        for i in 0..c {
            for j in i..c {
                let avg = 0.5 * (h.data[i * c + j] + h.data[j * c + i]);
                upper.push(avg as f32);
            }
        }
        self.entries.insert(
            name.into(),
            StoredHessian {
                cols: c,
                token_count: h.token_count,
                is_rotated,
                upper_f32: upper,
            },
        );
        Ok(())
    }

    pub fn write_to<P: AsRef<std::path::Path>>(&self, path: P) -> Result<()> {
        use std::io::Write;
        let mut file = std::fs::File::create(path.as_ref())
            .map_err(|e| CoreError::CacheError(format!("create Hessian archive: {e}")))?;
        // Reserve 16-byte preamble: magic (8B) + header_offset (8B).
        file.write_all(HESSIAN_ARCHIVE_MAGIC)
            .map_err(|e| CoreError::CacheError(format!("write Hessian magic: {e}")))?;
        file.write_all(&0u64.to_le_bytes()).map_err(|e| {
            CoreError::CacheError(format!("write Hessian header offset placeholder: {e}"))
        })?;

        let mut offset = 16u64;
        let mut index = Vec::with_capacity(self.entries.len());
        for (name, stored) in &self.entries {
            let bytes = bytemuck::cast_slice::<f32, u8>(&stored.upper_f32);
            file.write_all(bytes)
                .map_err(|e| CoreError::CacheError(format!("write Hessian payload {name}: {e}")))?;
            index.push(HessianArchiveEntry {
                name: name.clone(),
                cols: stored.cols,
                token_count: stored.token_count,
                is_rotated: stored.is_rotated,
                offset,
                len: bytes.len() as u64,
            });
            offset += bytes.len() as u64;
        }
        let header = HessianArchiveHeader {
            version: 1,
            entries: index,
        };
        let header_json = serde_json::to_vec(&header)
            .map_err(|e| CoreError::CacheError(format!("serialize Hessian header: {e}")))?;
        file.write_all(&header_json)
            .map_err(|e| CoreError::CacheError(format!("write Hessian header: {e}")))?;
        use std::io::{Seek, SeekFrom};
        file.seek(SeekFrom::Start(8))
            .map_err(|e| CoreError::CacheError(format!("seek Hessian offset: {e}")))?;
        file.write_all(&offset.to_le_bytes())
            .map_err(|e| CoreError::CacheError(format!("patch Hessian offset: {e}")))?;
        file.flush()
            .map_err(|e| CoreError::CacheError(format!("flush Hessian archive: {e}")))?;
        Ok(())
    }

    pub fn load<P: AsRef<std::path::Path>>(path: P) -> Result<Self> {
        let bytes = std::fs::read(path.as_ref())
            .map_err(|e| CoreError::CacheError(format!("read Hessian archive: {e}")))?;
        if bytes.len() < 16 || &bytes[0..8] != HESSIAN_ARCHIVE_MAGIC {
            return Err(CoreError::CacheError(
                "invalid Hessian archive: bad DUBUHES1 magic".into(),
            ));
        }
        let header_off = u64::from_le_bytes(bytes[8..16].try_into().unwrap()) as usize;
        if header_off < 16 || header_off > bytes.len() {
            return Err(CoreError::CacheError(
                "invalid Hessian archive: header offset out of range".into(),
            ));
        }
        let header: HessianArchiveHeader = serde_json::from_slice(&bytes[header_off..])
            .map_err(|e| CoreError::CacheError(format!("parse Hessian header: {e}")))?;
        if header.version != 1 {
            return Err(CoreError::CacheError(format!(
                "unsupported Hessian archive version {}",
                header.version
            )));
        }
        let mut entries = std::collections::BTreeMap::new();
        for meta in header.entries {
            let tri_len = meta
                .cols
                .checked_mul(meta.cols.saturating_add(1))
                .map(|v| v / 2)
                .ok_or_else(|| CoreError::CacheError("Hessian entry size overflow".into()))?;
            let expected_bytes = tri_len
                .checked_mul(4)
                .ok_or_else(|| CoreError::CacheError("Hessian entry byte overflow".into()))?;
            let start = meta.offset as usize;
            let end = start
                .checked_add(meta.len as usize)
                .ok_or_else(|| CoreError::CacheError("Hessian payload range overflow".into()))?;
            if meta.len as usize != expected_bytes || end > header_off {
                return Err(CoreError::CacheError(format!(
                    "corrupt Hessian entry {} (len={}, expected={}, end={}, header_off={header_off})",
                    meta.name, meta.len, expected_bytes, end
                )));
            }
            let mut upper = vec![0.0f32; tri_len];
            for (dst, chunk) in upper.iter_mut().zip(bytes[start..end].as_chunks::<4>().0) {
                *dst = f32::from_le_bytes(*chunk);
            }
            entries.insert(
                meta.name,
                StoredHessian {
                    cols: meta.cols,
                    token_count: meta.token_count,
                    is_rotated: meta.is_rotated,
                    upper_f32: upper,
                },
            );
        }
        Ok(Self { entries })
    }

    pub fn get_rotated(&self, name: &str, cols: usize) -> Result<Option<HessianMatrix>> {
        let Some(stored) = self.entries.get(name) else {
            return Ok(None);
        };
        if stored.cols != cols {
            return Err(CoreError::ShapeMismatch(format!(
                "Hessian {name} cols {} != requested {cols}",
                stored.cols
            )));
        }
        let mut h = HessianMatrix::zeros(cols);
        h.token_count = stored.token_count;
        let mut idx = 0usize;
        for i in 0..cols {
            for j in i..cols {
                let v = stored.upper_f32[idx] as f64;
                h.data[i * cols + j] = v;
                h.data[j * cols + i] = v;
                idx += 1;
            }
        }
        if stored.is_rotated {
            Ok(Some(h))
        } else {
            Ok(Some(h.rotate_fwht32()?))
        }
    }
}
