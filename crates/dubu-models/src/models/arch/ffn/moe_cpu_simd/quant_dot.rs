use half::f16;

#[cfg(target_arch = "aarch64")]
use std::arch::aarch64::*;
#[cfg(target_arch = "x86_64")]
use std::arch::x86_64::*;

#[cfg(target_arch = "x86_64")]
use super::{has_avx2_fma, has_avx2_fma_f16c, has_avx512f};
#[cfg(target_arch = "aarch64")]
use super::{has_neon, has_neon_dotprod};
use super::{read_f32_le, read_u16_le};

// ---------------------------------------------------------------------------
// SIMD dot-product kernels: AVX-512F, AVX2+FMA(+F16C), NEON(+DotProd), portable
// ---------------------------------------------------------------------------

#[cfg(target_arch = "aarch64")]
#[inline]
pub(super) fn quantize_x_q8_block32(x: &[f32], q_out: &mut Vec<i8>, sc_out: &mut Vec<f32>) {
    let bpr = x.len() / 32;
    q_out.resize(bpr * 32, 0);
    sc_out.resize(bpr, 0.0);
    for b in 0..bpr {
        let xb = &x[b * 32..(b + 1) * 32];
        let mut max_abs = 0.0f32;
        for &v in xb {
            let av = v.abs();
            if av > max_abs {
                max_abs = av;
            }
        }
        let qb = &mut q_out[b * 32..(b + 1) * 32];
        if max_abs == 0.0f32 {
            sc_out[b] = 0.0;
            qb.fill(0);
        } else {
            sc_out[b] = max_abs / 127.0f32;
            let inv = 127.0f32 / max_abs;
            for i in 0..32 {
                qb[i] = (xb[i] * inv).round().clamp(-127.0, 127.0) as i8;
            }
        }
    }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx512f")]
unsafe fn dot_f32_row_mtok_avx512f<const M: usize>(
    w_bytes: &[u8],
    xs: &[&[f32]; M],
    out: &mut [f32],
) {
    let n = xs[0].len();
    let wp = w_bytes.as_ptr().cast::<f32>();
    let mut a0 = [_mm512_setzero_ps(); M];
    let mut a1 = [_mm512_setzero_ps(); M];
    let mut i = 0usize;
    while i + 32 <= n {
        let (w0, w1) = unsafe { (_mm512_loadu_ps(wp.add(i)), _mm512_loadu_ps(wp.add(i + 16))) };
        for j in 0..M {
            let xp = xs[j].as_ptr();
            let (x0, x1) = unsafe { (_mm512_loadu_ps(xp.add(i)), _mm512_loadu_ps(xp.add(i + 16))) };
            a0[j] = _mm512_fmadd_ps(w0, x0, a0[j]);
            a1[j] = _mm512_fmadd_ps(w1, x1, a1[j]);
        }
        i += 32;
    }
    while i + 16 <= n {
        let w0 = unsafe { _mm512_loadu_ps(wp.add(i)) };
        for j in 0..M {
            let x0 = unsafe { _mm512_loadu_ps(xs[j].as_ptr().add(i)) };
            a0[j] = _mm512_fmadd_ps(w0, x0, a0[j]);
        }
        i += 16;
    }
    let mut sum = [0.0f32; M];
    for j in 0..M {
        sum[j] = _mm512_reduce_add_ps(_mm512_add_ps(a0[j], a1[j]));
    }
    while i < n {
        let wv = read_f32_le(w_bytes, i * 4);
        for j in 0..M {
            sum[j] += wv * xs[j][i];
        }
        i += 1;
    }
    out[..M].copy_from_slice(&sum);
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx512f")]
unsafe fn dot_f32_row_4tok_avx512f(w_bytes: &[u8], xs: &[&[f32]; 4], out: &mut [f32]) {
    unsafe { dot_f32_row_mtok_avx512f::<4>(w_bytes, xs, out) };
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
#[inline]
pub(super) fn hsum256_ps(v: __m256) -> f32 {
    let lo = _mm256_castps256_ps128(v);
    let hi = _mm256_extractf128_ps::<1>(v);
    let sum = _mm_add_ps(lo, hi);
    let shuf = _mm_movehl_ps(sum, sum);
    let sum2 = _mm_add_ps(sum, shuf);
    _mm_cvtss_f32(_mm_add_ss(sum2, _mm_shuffle_ps::<0x55>(sum2, sum2)))
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma")]
unsafe fn dot_f32_row_mtok_avx2<const M: usize>(w_bytes: &[u8], xs: &[&[f32]; M], out: &mut [f32]) {
    let n = xs[0].len();
    let wp = w_bytes.as_ptr().cast::<f32>();
    let mut a0 = [_mm256_setzero_ps(); M];
    let mut a1 = [_mm256_setzero_ps(); M];
    let mut i = 0usize;
    while i + 16 <= n {
        let (w0, w1) = unsafe { (_mm256_loadu_ps(wp.add(i)), _mm256_loadu_ps(wp.add(i + 8))) };
        for j in 0..M {
            let xp = xs[j].as_ptr();
            let (x0, x1) = unsafe { (_mm256_loadu_ps(xp.add(i)), _mm256_loadu_ps(xp.add(i + 8))) };
            a0[j] = _mm256_fmadd_ps(w0, x0, a0[j]);
            a1[j] = _mm256_fmadd_ps(w1, x1, a1[j]);
        }
        i += 16;
    }
    while i + 8 <= n {
        let w0 = unsafe { _mm256_loadu_ps(wp.add(i)) };
        for j in 0..M {
            let x0 = unsafe { _mm256_loadu_ps(xs[j].as_ptr().add(i)) };
            a0[j] = _mm256_fmadd_ps(w0, x0, a0[j]);
        }
        i += 8;
    }
    let mut sum = [0.0f32; M];
    for j in 0..M {
        sum[j] = hsum256_ps(_mm256_add_ps(a0[j], a1[j]));
    }
    while i < n {
        let wv = read_f32_le(w_bytes, i * 4);
        for j in 0..M {
            sum[j] += wv * xs[j][i];
        }
        i += 1;
    }
    out[..M].copy_from_slice(&sum);
}

#[cfg(target_arch = "aarch64")]
#[target_feature(enable = "neon")]
unsafe fn dot_f32_row_mtok_neon<const M: usize>(w_bytes: &[u8], xs: &[&[f32]; M], out: &mut [f32]) {
    let n = xs[0].len();
    let wp = w_bytes.as_ptr().cast::<f32>();
    let mut a0 = [vdupq_n_f32(0.0); M];
    let mut a1 = [vdupq_n_f32(0.0); M];
    let mut i = 0usize;
    while i + 8 <= n {
        let (w0, w1) = unsafe { (vld1q_f32(wp.add(i)), vld1q_f32(wp.add(i + 4))) };
        for j in 0..M {
            let xp = xs[j].as_ptr();
            let (x0, x1) = unsafe { (vld1q_f32(xp.add(i)), vld1q_f32(xp.add(i + 4))) };
            a0[j] = vfmaq_f32(a0[j], w0, x0);
            a1[j] = vfmaq_f32(a1[j], w1, x1);
        }
        i += 8;
    }
    while i + 4 <= n {
        let w0 = unsafe { vld1q_f32(wp.add(i)) };
        for j in 0..M {
            let x0 = unsafe { vld1q_f32(xs[j].as_ptr().add(i)) };
            a0[j] = vfmaq_f32(a0[j], w0, x0);
        }
        i += 4;
    }
    let mut sum = [0.0f32; M];
    for j in 0..M {
        sum[j] = vaddvq_f32(vaddq_f32(a0[j], a1[j]));
    }
    while i < n {
        let wv = read_f32_le(w_bytes, i * 4);
        for j in 0..M {
            sum[j] += wv * xs[j][i];
        }
        i += 1;
    }
    out[..M].copy_from_slice(&sum);
}

#[inline]
pub(super) fn dot_f32_row_mtok_portable<const M: usize>(
    w_bytes: &[u8],
    xs: &[&[f32]; M],
    out: &mut [f32],
) {
    let n = xs[0].len();
    let mut acc = [[0.0f32; 8]; M];
    let mut i = 0usize;
    while i + 8 <= n {
        for lane in 0..8 {
            let wv = read_f32_le(w_bytes, (i + lane) * 4);
            for j in 0..M {
                acc[j][lane] += wv * xs[j][i + lane];
            }
        }
        i += 8;
    }
    let mut sum = [0.0f32; M];
    for j in 0..M {
        let a = &acc[j];
        sum[j] = (a[0] + a[4]) + (a[1] + a[5]) + (a[2] + a[6]) + (a[3] + a[7]);
    }
    while i < n {
        let wv = read_f32_le(w_bytes, i * 4);
        for j in 0..M {
            sum[j] += wv * xs[j][i];
        }
        i += 1;
    }
    out[..M].copy_from_slice(&sum);
}

#[inline]
pub(super) fn dot_f32_row_mtok<const M: usize>(w_bytes: &[u8], xs: &[&[f32]; M], out: &mut [f32]) {
    #[cfg(target_arch = "x86_64")]
    {
        if has_avx512f() {
            if M == 4
                && let Ok(xs4) = xs.as_slice().try_into()
            {
                // SAFETY: runtime checked AVX-512F; `w_bytes` covers `xs[0].len() * 4` bytes.
                unsafe { dot_f32_row_4tok_avx512f(w_bytes, xs4, out) };
                return;
            }
            // SAFETY: runtime checked AVX-512F; `w_bytes` covers `xs[0].len() * 4` bytes.
            unsafe { dot_f32_row_mtok_avx512f::<M>(w_bytes, xs, out) };
            return;
        }
        if has_avx2_fma() {
            // SAFETY: runtime checked AVX2 + FMA; `w_bytes` covers `xs[0].len() * 4` bytes.
            unsafe { dot_f32_row_mtok_avx2::<M>(w_bytes, xs, out) };
            return;
        }
    }
    #[cfg(target_arch = "aarch64")]
    if has_neon() {
        // SAFETY: runtime checked NEON; `w_bytes` covers `xs[0].len() * 4` bytes.
        unsafe { dot_f32_row_mtok_neon::<M>(w_bytes, xs, out) };
        return;
    }
    dot_f32_row_mtok_portable::<M>(w_bytes, xs, out);
}

#[allow(dead_code)]
#[inline]
pub(super) fn dot_f32_bytes(w_bytes: &[u8], x: &[f32]) -> f32 {
    let mut out = [0.0f32; 1];
    dot_f32_row_mtok::<1>(w_bytes, &[x], &mut out);
    out[0]
}

#[inline]
pub(super) fn dot_f32_slice_mtok<const M: usize>(w: &[f32], xs: &[&[f32]; M], out: &mut [f32]) {
    let mut n = w.len();
    for x in xs {
        n = n.min(x.len());
    }
    let xs_n: [&[f32]; M] = std::array::from_fn(|j| &xs[j][..n]);
    let wb: &[u8] = bytemuck::cast_slice(&w[..n]);
    #[cfg(target_arch = "x86_64")]
    {
        if has_avx512f() {
            // SAFETY: runtime checked AVX-512F; `wb` has `n * 4` bytes matching `xs_n`.
            unsafe { dot_f32_row_mtok_avx512f::<M>(wb, &xs_n, out) };
            return;
        }
        if has_avx2_fma() {
            // SAFETY: runtime checked AVX2 + FMA; `wb` has `n * 4` bytes matching `xs_n`.
            unsafe { dot_f32_row_mtok_avx2::<M>(wb, &xs_n, out) };
            return;
        }
    }
    #[cfg(target_arch = "aarch64")]
    if has_neon() {
        // SAFETY: runtime checked NEON; `wb` has `n * 4` bytes matching `xs_n`.
        unsafe { dot_f32_row_mtok_neon::<M>(wb, &xs_n, out) };
        return;
    }
    dot_f32_row_mtok_portable::<M>(wb, &xs_n, out);
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx512f")]
unsafe fn dot_q8_0_row_mtok_avx512f<const M: usize>(
    qs: &[u8],
    scales: &[u8],
    xs: &[&[f32]; M],
    out: &mut [f32],
) {
    let bpr = xs[0].len() / 32;
    let mut total = [_mm512_setzero_ps(); M];
    for b in 0..bpr {
        // Scalar f16 decode avoids requiring `f16c`, `avx512bw`, or `avx512vl`.
        let scale = _mm512_set1_ps(f16::from_bits(read_u16_le(scales, b * 2)).to_f32());
        let q_ptr = qs.as_ptr().wrapping_add(b * 32);
        let mut blk = [_mm512_setzero_ps(); M];
        for i in 0..2 {
            let bytes = unsafe { _mm_loadu_si128(q_ptr.add(i * 16).cast()) };
            let wf = _mm512_cvtepi32_ps(_mm512_cvtepi8_epi32(bytes));
            for j in 0..M {
                let xv = unsafe { _mm512_loadu_ps(xs[j].as_ptr().add(b * 32 + i * 16)) };
                blk[j] = _mm512_fmadd_ps(wf, xv, blk[j]);
            }
        }
        for j in 0..M {
            total[j] = _mm512_fmadd_ps(scale, blk[j], total[j]);
        }
    }
    for j in 0..M {
        out[j] = _mm512_reduce_add_ps(total[j]);
    }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma,f16c")]
unsafe fn dot_q8_0_row_mtok_avx2<const M: usize>(
    qs: &[u8],
    scales: &[u8],
    xs: &[&[f32]; M],
    out: &mut [f32],
) {
    let bpr = xs[0].len() / 32;
    let mut total = [_mm256_setzero_ps(); M];
    for b in 0..bpr {
        let d_bits = read_u16_le(scales, b * 2);
        let scale = _mm256_broadcastss_ps(_mm_cvtph_ps(_mm_cvtsi32_si128(i32::from(d_bits))));
        let q_ptr = qs.as_ptr().wrapping_add(b * 32);
        let mut blk = [_mm256_setzero_ps(); M];
        for i in 0..4 {
            let bytes = unsafe { _mm_loadl_epi64(q_ptr.add(i * 8).cast()) };
            let wf = _mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(bytes));
            for j in 0..M {
                let xv = unsafe { _mm256_loadu_ps(xs[j].as_ptr().add(b * 32 + i * 8)) };
                blk[j] = _mm256_fmadd_ps(wf, xv, blk[j]);
            }
        }
        for j in 0..M {
            total[j] = _mm256_fmadd_ps(scale, blk[j], total[j]);
        }
    }
    for j in 0..M {
        out[j] = hsum256_ps(total[j]);
    }
}

#[cfg(target_arch = "aarch64")]
#[target_feature(enable = "neon,dotprod")]
unsafe fn dot_q8_0_row_mtok_neon_dotprod<const M: usize>(
    qs: &[u8],
    scales: &[u8],
    xqs: &[&[i8]; M],
    xscs: &[&[f32]; M],
    out: &mut [f32],
) {
    let bpr = xqs[0].len() / 32;
    let mut total = [0.0f32; M];
    for b in 0..bpr {
        let d = f16::from_bits(read_u16_le(scales, b * 2)).to_f32();
        let q_ptr = qs.as_ptr().wrapping_add(b * 32).cast::<i8>();
        let (w0, w1) = unsafe { (vld1q_s8(q_ptr), vld1q_s8(q_ptr.add(16))) };
        for j in 0..M {
            let x_ptr = xqs[j].as_ptr().wrapping_add(b * 32);
            let (x0, x1) = unsafe { (vld1q_s8(x_ptr), vld1q_s8(x_ptr.add(16))) };
            let acc = vdotq_s32(vdotq_s32(vdupq_n_s32(0), w0, x0), w1, x1);
            total[j] += (d * xscs[j][b]) * (vaddvq_s32(acc) as f32);
        }
    }
    out[..M].copy_from_slice(&total);
}

#[cfg(target_arch = "aarch64")]
#[target_feature(enable = "neon")]
unsafe fn dot_q8_0_row_mtok_neon<const M: usize>(
    qs: &[u8],
    scales: &[u8],
    xs: &[&[f32]; M],
    out: &mut [f32],
) {
    let bpr = xs[0].len() / 32;
    let mut total = [vdupq_n_f32(0.0); M];
    for b in 0..bpr {
        let dv = vdupq_n_f32(f16::from_bits(read_u16_le(scales, b * 2)).to_f32());
        let q_ptr = qs.as_ptr().wrapping_add(b * 32).cast::<i8>();
        let mut blk = [vdupq_n_f32(0.0); M];
        for i in 0..4 {
            let q8 = unsafe { vld1_s8(q_ptr.add(i * 8)) };
            let q16 = vmovl_s8(q8);
            let wf0 = vcvtq_f32_s32(vmovl_s16(vget_low_s16(q16)));
            let wf1 = vcvtq_f32_s32(vmovl_s16(vget_high_s16(q16)));
            for j in 0..M {
                let xp = xs[j].as_ptr().wrapping_add(b * 32 + i * 8);
                let (x0, x1) = unsafe { (vld1q_f32(xp), vld1q_f32(xp.add(4))) };
                blk[j] = vfmaq_f32(blk[j], wf0, x0);
                blk[j] = vfmaq_f32(blk[j], wf1, x1);
            }
        }
        for j in 0..M {
            total[j] = vfmaq_f32(total[j], dv, blk[j]);
        }
    }
    for j in 0..M {
        out[j] = vaddvq_f32(total[j]);
    }
}

#[inline]
pub(super) fn dot_q8_0_row_mtok_portable<const M: usize>(
    qs: &[u8],
    scales: &[u8],
    xs: &[&[f32]; M],
    out: &mut [f32],
) {
    let bpr = xs[0].len() / 32;
    let mut total = [0.0f32; M];
    for b in 0..bpr {
        let d = f16::from_bits(read_u16_le(scales, b * 2)).to_f32();
        let off_base = b * 32;
        let mut acc = [[0.0f32; 8]; M];
        for chunk in 0..4 {
            let off = off_base + chunk * 8;
            for lane in 0..8 {
                let wv = f32::from(qs[off + lane] as i8);
                for j in 0..M {
                    acc[j][lane] += wv * xs[j][off + lane];
                }
            }
        }
        for j in 0..M {
            let a = &acc[j];
            let blk = (a[0] + a[4]) + (a[1] + a[5]) + (a[2] + a[6]) + (a[3] + a[7]);
            total[j] += d * blk;
        }
    }
    out[..M].copy_from_slice(&total);
}

#[inline]
pub(super) fn dot_q8_0_row_mtok<const M: usize>(
    qs: &[u8],
    scales: &[u8],
    xs: &[&[f32]; M],
    #[cfg_attr(not(target_arch = "aarch64"), allow(unused_variables))] x_q8: Option<(
        &[&[i8]; M],
        &[&[f32]; M],
    )>,
    out: &mut [f32],
) {
    #[cfg(target_arch = "x86_64")]
    {
        if has_avx512f() {
            // SAFETY: runtime checked AVX-512F.
            unsafe { dot_q8_0_row_mtok_avx512f::<M>(qs, scales, xs, out) };
            return;
        }
        if has_avx2_fma_f16c() {
            // SAFETY: runtime checked AVX2 + FMA + F16C.
            unsafe { dot_q8_0_row_mtok_avx2::<M>(qs, scales, xs, out) };
            return;
        }
    }
    #[cfg(target_arch = "aarch64")]
    {
        if has_neon_dotprod()
            && let Some((xqs, xscs)) = x_q8
        {
            // SAFETY: runtime checked NEON + DotProd.
            unsafe { dot_q8_0_row_mtok_neon_dotprod::<M>(qs, scales, xqs, xscs, out) };
            return;
        }
        if has_neon() {
            // SAFETY: runtime checked NEON.
            unsafe { dot_q8_0_row_mtok_neon::<M>(qs, scales, xs, out) };
            return;
        }
    }
    dot_q8_0_row_mtok_portable::<M>(qs, scales, xs, out);
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx512f")]
pub(super) unsafe fn dot_q8_0_raw_row_mtok_avx512f<const M: usize>(
    raw: &[u8],
    xs: &[&[f32]; M],
    out: &mut [f32],
) {
    let bpr = xs[0].len() / 32;
    let mut total = [_mm512_setzero_ps(); M];
    for b in 0..bpr {
        let off = b * 34;
        let scale = _mm512_set1_ps(f16::from_bits(read_u16_le(raw, off)).to_f32());
        let q_ptr = raw.as_ptr().wrapping_add(off + 2);
        let mut blk = [_mm512_setzero_ps(); M];
        for i in 0..2 {
            let bytes = unsafe { _mm_loadu_si128(q_ptr.add(i * 16).cast()) };
            let wf = _mm512_cvtepi32_ps(_mm512_cvtepi8_epi32(bytes));
            for j in 0..M {
                let xv = unsafe { _mm512_loadu_ps(xs[j].as_ptr().add(b * 32 + i * 16)) };
                blk[j] = _mm512_fmadd_ps(wf, xv, blk[j]);
            }
        }
        for j in 0..M {
            total[j] = _mm512_fmadd_ps(scale, blk[j], total[j]);
        }
    }
    for j in 0..M {
        out[j] = _mm512_reduce_add_ps(total[j]);
    }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma,f16c")]
pub(super) unsafe fn dot_q8_0_raw_row_mtok_avx2<const M: usize>(
    raw: &[u8],
    xs: &[&[f32]; M],
    out: &mut [f32],
) {
    let bpr = xs[0].len() / 32;
    let mut total = [_mm256_setzero_ps(); M];
    for b in 0..bpr {
        let off = b * 34;
        let d_bits = read_u16_le(raw, off);
        let scale = _mm256_broadcastss_ps(_mm_cvtph_ps(_mm_cvtsi32_si128(i32::from(d_bits))));
        let q_ptr = raw.as_ptr().wrapping_add(off + 2);
        let mut blk = [_mm256_setzero_ps(); M];
        for i in 0..4 {
            let bytes = unsafe { _mm_loadl_epi64(q_ptr.add(i * 8).cast()) };
            let wf = _mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(bytes));
            for j in 0..M {
                let xv = unsafe { _mm256_loadu_ps(xs[j].as_ptr().add(b * 32 + i * 8)) };
                blk[j] = _mm256_fmadd_ps(wf, xv, blk[j]);
            }
        }
        for j in 0..M {
            total[j] = _mm256_fmadd_ps(scale, blk[j], total[j]);
        }
    }
    for j in 0..M {
        out[j] = hsum256_ps(total[j]);
    }
}

#[cfg(target_arch = "aarch64")]
#[target_feature(enable = "neon,dotprod")]
pub(super) unsafe fn dot_q8_0_raw_row_mtok_neon_dotprod<const M: usize>(
    raw: &[u8],
    xqs: &[&[i8]; M],
    xscs: &[&[f32]; M],
    out: &mut [f32],
) {
    let bpr = xqs[0].len() / 32;
    let mut total = [0.0f32; M];
    for b in 0..bpr {
        let off = b * 34;
        let d = f16::from_bits(read_u16_le(raw, off)).to_f32();
        let q_ptr = raw.as_ptr().wrapping_add(off + 2).cast::<i8>();
        let (w0, w1) = unsafe { (vld1q_s8(q_ptr), vld1q_s8(q_ptr.add(16))) };
        for j in 0..M {
            let x_ptr = xqs[j].as_ptr().wrapping_add(b * 32);
            let (x0, x1) = unsafe { (vld1q_s8(x_ptr), vld1q_s8(x_ptr.add(16))) };
            let acc = vdotq_s32(vdotq_s32(vdupq_n_s32(0), w0, x0), w1, x1);
            total[j] += (d * xscs[j][b]) * (vaddvq_s32(acc) as f32);
        }
    }
    out[..M].copy_from_slice(&total);
}

#[cfg(target_arch = "aarch64")]
#[target_feature(enable = "neon")]
pub(super) unsafe fn dot_q8_0_raw_row_mtok_neon<const M: usize>(
    raw: &[u8],
    xs: &[&[f32]; M],
    out: &mut [f32],
) {
    let bpr = xs[0].len() / 32;
    let mut total = [vdupq_n_f32(0.0); M];
    for b in 0..bpr {
        let off = b * 34;
        let dv = vdupq_n_f32(f16::from_bits(read_u16_le(raw, off)).to_f32());
        let q_ptr = raw.as_ptr().wrapping_add(off + 2).cast::<i8>();
        let mut blk = [vdupq_n_f32(0.0); M];
        for i in 0..4 {
            let q8 = unsafe { vld1_s8(q_ptr.add(i * 8)) };
            let q16 = vmovl_s8(q8);
            let wf0 = vcvtq_f32_s32(vmovl_s16(vget_low_s16(q16)));
            let wf1 = vcvtq_f32_s32(vmovl_s16(vget_high_s16(q16)));
            for j in 0..M {
                let xp = xs[j].as_ptr().wrapping_add(b * 32 + i * 8);
                let (x0, x1) = unsafe { (vld1q_f32(xp), vld1q_f32(xp.add(4))) };
                blk[j] = vfmaq_f32(blk[j], wf0, x0);
                blk[j] = vfmaq_f32(blk[j], wf1, x1);
            }
        }
        for j in 0..M {
            total[j] = vfmaq_f32(total[j], dv, blk[j]);
        }
    }
    for j in 0..M {
        out[j] = vaddvq_f32(total[j]);
    }
}

#[inline]
pub(super) fn dot_q8_0_raw_row_mtok_portable<const M: usize>(
    raw: &[u8],
    xs: &[&[f32]; M],
    out: &mut [f32],
) {
    let bpr = xs[0].len() / 32;
    let mut total = [0.0f32; M];
    for b in 0..bpr {
        let off = b * 34;
        let d = f16::from_bits(read_u16_le(raw, off)).to_f32();
        let x_off = b * 32;
        let mut acc = [[0.0f32; 8]; M];
        for chunk in 0..4 {
            let co = chunk * 8;
            for lane in 0..8 {
                let wv = f32::from(raw[off + 2 + co + lane] as i8);
                for j in 0..M {
                    acc[j][lane] += wv * xs[j][x_off + co + lane];
                }
            }
        }
        for j in 0..M {
            let a = &acc[j];
            let blk = (a[0] + a[4]) + (a[1] + a[5]) + (a[2] + a[6]) + (a[3] + a[7]);
            total[j] += d * blk;
        }
    }
    out[..M].copy_from_slice(&total);
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma,f16c")]
pub(super) unsafe fn dot_q4_0_raw_row_mtok_avx2<const M: usize>(
    raw: &[u8],
    xs: &[&[f32]; M],
    out: &mut [f32],
) {
    let bpr = xs[0].len() / 32;
    let mask_lo = _mm_set1_epi8(0x0F);
    let eight = _mm256_set1_ps(8.0f32);
    let mut total = [0.0f32; M];
    for b in 0..bpr {
        let off = b * 18;
        let d_bits = read_u16_le(raw, off);
        let d = _mm_cvtss_f32(_mm_cvtph_ps(_mm_cvtsi32_si128(i32::from(d_bits))));
        let q_ptr = raw.as_ptr().wrapping_add(off + 2);
        let packed = unsafe { _mm_loadu_si128(q_ptr.cast()) };
        let lo16 = _mm_and_si128(packed, mask_lo);
        let hi16 = _mm_and_si128(_mm_srli_epi16::<4>(packed), mask_lo);
        let w0 = _mm256_cvtepi32_ps(_mm256_cvtepu8_epi32(lo16));
        let w1 = _mm256_cvtepi32_ps(_mm256_cvtepu8_epi32(_mm_srli_si128::<8>(lo16)));
        let w2 = _mm256_cvtepi32_ps(_mm256_cvtepu8_epi32(hi16));
        let w3 = _mm256_cvtepi32_ps(_mm256_cvtepu8_epi32(_mm_srli_si128::<8>(hi16)));
        for j in 0..M {
            let xp = xs[j].as_ptr().wrapping_add(b * 32);
            let (x0, x1, x2, x3) = unsafe {
                (
                    _mm256_loadu_ps(xp),
                    _mm256_loadu_ps(xp.add(8)),
                    _mm256_loadu_ps(xp.add(16)),
                    _mm256_loadu_ps(xp.add(24)),
                )
            };
            let mut dq = _mm256_mul_ps(w0, x0);
            dq = _mm256_fmadd_ps(w1, x1, dq);
            dq = _mm256_fmadd_ps(w2, x2, dq);
            dq = _mm256_fmadd_ps(w3, x3, dq);
            let sx = _mm256_add_ps(_mm256_add_ps(x0, x1), _mm256_add_ps(x2, x3));
            total[j] += d * hsum256_ps(_mm256_fnmadd_ps(eight, sx, dq));
        }
    }
    out[..M].copy_from_slice(&total);
}

#[inline]
pub(super) fn dot_q4_0_raw_row_mtok_portable<const M: usize>(
    raw: &[u8],
    xs: &[&[f32]; M],
    out: &mut [f32],
) {
    let bpr = xs[0].len() / 32;
    let mut total = [0.0f32; M];
    for b in 0..bpr {
        let off = b * 18;
        let d = f16::from_bits(read_u16_le(raw, off)).to_f32();
        let x_off = b * 32;
        let mut dq = [0.0f32; M];
        let mut sx = [0.0f32; M];
        for i in 0..16 {
            let byte = raw[off + 2 + i];
            let lo = (byte & 0x0F) as f32;
            let hi = (byte >> 4) as f32;
            for j in 0..M {
                let xl = xs[j][x_off + i];
                let xh = xs[j][x_off + i + 16];
                dq[j] += lo * xl + hi * xh;
                sx[j] += xl + xh;
            }
        }
        for j in 0..M {
            total[j] += d * (dq[j] - 8.0f32 * sx[j]);
        }
    }
    out[..M].copy_from_slice(&total);
}
