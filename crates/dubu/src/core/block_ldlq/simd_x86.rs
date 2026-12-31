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
pub(crate) unsafe fn diag_block32_loss_only_f32_avx2(e: &[f32; 32], d_scaled: &[f32; 32]) -> f32 {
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
                acc = _mm256_fmadd_pd(_mm256_loadu_pd(pe.add(k)), _mm256_loadu_pd(pr.add(k)), acc);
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
