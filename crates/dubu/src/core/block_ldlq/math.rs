use super::*;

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
