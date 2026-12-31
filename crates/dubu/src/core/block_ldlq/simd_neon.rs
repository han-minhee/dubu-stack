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
        for (i, dst) in out.iter_mut().enumerate() {
            let pr = ph.add(i * 32);
            let mut a0 = vdupq_n_f64(0.0);
            let mut a1 = vdupq_n_f64(0.0);
            for k in (0..32).step_by(4) {
                a0 = vfmaq_f64(a0, vld1q_f64(pr.add(k)), vld1q_f64(pv.add(k)));
                a1 = vfmaq_f64(a1, vld1q_f64(pr.add(k + 2)), vld1q_f64(pv.add(k + 2)));
            }
            *dst = vaddvq_f64(vaddq_f64(a0, a1));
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
