use dubu_core::core::rowquad::ue5m3_to_f32;

#[cfg(target_arch = "aarch64")]
use std::arch::aarch64::*;
#[cfg(target_arch = "x86_64")]
use std::arch::x86_64::*;

#[cfg(target_arch = "x86_64")]
use super::quant_dot::hsum256_ps;
use super::read_u32_le;

// ---------------------------------------------------------------------------
// Row-Quad rotated-domain kernels: UProg24, U3Sliced, U2I8 (single & M-token)
// ---------------------------------------------------------------------------

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx512f")]
#[allow(clippy::too_many_arguments)]
pub(super) unsafe fn eval_uprog24_rowquad_mtok_avx512f<const M: usize>(
    hi_exp: &[u8],
    lo_exp: &[u8],
    sc_exp: &[u8],
    bpr: usize,
    rq: usize,
    rows_valid: usize,
    xs_rot: &[&[f32]; M],
    out: &mut [f32],
) {
    let shifts = _mm512_setr_epi32(0, 2, 4, 6, 8, 10, 12, 14, 16, 18, 20, 22, 24, 26, 28, 30);
    let mask3 = _mm512_set1_epi32(3);
    let row0 = rq * 4;
    let row_stride = bpr * 8;
    let mut acc = [[0.0f32; M]; 4];

    for b in 0..bpr {
        let mut x0 = [_mm512_setzero_ps(); M];
        let mut x1 = [_mm512_setzero_ps(); M];
        let mut sum_x = [0.0f32; M];
        for j in 0..M {
            let xp = xs_rot[j].as_ptr().wrapping_add(b * 32);
            let (v0, v1) = unsafe { (_mm512_loadu_ps(xp), _mm512_loadu_ps(xp.add(16))) };
            x0[j] = v0;
            x1[j] = v1;
            sum_x[j] = _mm512_reduce_add_ps(_mm512_add_ps(v0, v1));
        }
        let sc_base = (rq * bpr + b) * 4;
        for r in 0..rows_valid {
            let scale = ue5m3_to_f32(sc_exp[sc_base + r]);
            if scale == 0.0f32 {
                continue;
            }
            let off = (row0 + r) * row_stride + b * 8;
            let hi0 = _mm512_set1_epi32(read_u32_le(hi_exp, off) as i32);
            let hi1 = _mm512_set1_epi32(read_u32_le(hi_exp, off + 4) as i32);
            let lo0 = _mm512_set1_epi32(read_u32_le(lo_exp, off) as i32);
            let lo1 = _mm512_set1_epi32(read_u32_le(lo_exp, off + 4) as i32);

            let q0 = _mm512_or_si512(
                _mm512_slli_epi32::<2>(_mm512_and_si512(_mm512_srlv_epi32(hi0, shifts), mask3)),
                _mm512_and_si512(_mm512_srlv_epi32(lo0, shifts), mask3),
            );
            let q1 = _mm512_or_si512(
                _mm512_slli_epi32::<2>(_mm512_and_si512(_mm512_srlv_epi32(hi1, shifts), mask3)),
                _mm512_and_si512(_mm512_srlv_epi32(lo1, shifts), mask3),
            );
            let w0 = _mm512_cvtepi32_ps(q0);
            let w1 = _mm512_cvtepi32_ps(q1);
            for j in 0..M {
                let dq = _mm512_fmadd_ps(w1, x1[j], _mm512_mul_ps(w0, x0[j]));
                acc[r][j] += scale * (_mm512_reduce_add_ps(dq) - 7.5f32 * sum_x[j]);
            }
        }
    }
    for r in 0..rows_valid {
        out[r * M..(r + 1) * M].copy_from_slice(&acc[r]);
    }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma")]
#[allow(clippy::too_many_arguments)]
pub(super) unsafe fn eval_uprog24_rowquad_mtok_avx2<const M: usize>(
    hi_exp: &[u8],
    lo_exp: &[u8],
    sc_exp: &[u8],
    bpr: usize,
    rq: usize,
    rows_valid: usize,
    xs_rot: &[&[f32]; M],
    out: &mut [f32],
) {
    let shifts_lo = _mm256_setr_epi32(0, 2, 4, 6, 8, 10, 12, 14);
    let shifts_hi = _mm256_setr_epi32(16, 18, 20, 22, 24, 26, 28, 30);
    let mask3 = _mm256_set1_epi32(3);
    let row0 = rq * 4;
    let row_stride = bpr * 8;
    let mut acc = [[0.0f32; M]; 4];

    for b in 0..bpr {
        let mut x0 = [_mm256_setzero_ps(); M];
        let mut x1 = [_mm256_setzero_ps(); M];
        let mut x2 = [_mm256_setzero_ps(); M];
        let mut x3 = [_mm256_setzero_ps(); M];
        let mut sum_x = [0.0f32; M];
        for j in 0..M {
            let xp = xs_rot[j].as_ptr().wrapping_add(b * 32);
            let (v0, v1, v2, v3) = unsafe {
                (
                    _mm256_loadu_ps(xp),
                    _mm256_loadu_ps(xp.add(8)),
                    _mm256_loadu_ps(xp.add(16)),
                    _mm256_loadu_ps(xp.add(24)),
                )
            };
            x0[j] = v0;
            x1[j] = v1;
            x2[j] = v2;
            x3[j] = v3;
            let sx = _mm256_add_ps(_mm256_add_ps(v0, v1), _mm256_add_ps(v2, v3));
            sum_x[j] = hsum256_ps(sx);
        }
        let sc_base = (rq * bpr + b) * 4;
        for r in 0..rows_valid {
            let scale = ue5m3_to_f32(sc_exp[sc_base + r]);
            if scale == 0.0f32 {
                continue;
            }
            let off = (row0 + r) * row_stride + b * 8;
            let hi0 = _mm256_set1_epi32(read_u32_le(hi_exp, off) as i32);
            let hi1 = _mm256_set1_epi32(read_u32_le(hi_exp, off + 4) as i32);
            let lo0 = _mm256_set1_epi32(read_u32_le(lo_exp, off) as i32);
            let lo1 = _mm256_set1_epi32(read_u32_le(lo_exp, off + 4) as i32);

            let w0 = _mm256_cvtepi32_ps(_mm256_or_si256(
                _mm256_slli_epi32::<2>(_mm256_and_si256(_mm256_srlv_epi32(hi0, shifts_lo), mask3)),
                _mm256_and_si256(_mm256_srlv_epi32(lo0, shifts_lo), mask3),
            ));
            let w1 = _mm256_cvtepi32_ps(_mm256_or_si256(
                _mm256_slli_epi32::<2>(_mm256_and_si256(_mm256_srlv_epi32(hi0, shifts_hi), mask3)),
                _mm256_and_si256(_mm256_srlv_epi32(lo0, shifts_hi), mask3),
            ));
            let w2 = _mm256_cvtepi32_ps(_mm256_or_si256(
                _mm256_slli_epi32::<2>(_mm256_and_si256(_mm256_srlv_epi32(hi1, shifts_lo), mask3)),
                _mm256_and_si256(_mm256_srlv_epi32(lo1, shifts_lo), mask3),
            ));
            let w3 = _mm256_cvtepi32_ps(_mm256_or_si256(
                _mm256_slli_epi32::<2>(_mm256_and_si256(_mm256_srlv_epi32(hi1, shifts_hi), mask3)),
                _mm256_and_si256(_mm256_srlv_epi32(lo1, shifts_hi), mask3),
            ));
            for j in 0..M {
                let mut dq = _mm256_mul_ps(w0, x0[j]);
                dq = _mm256_fmadd_ps(w1, x1[j], dq);
                dq = _mm256_fmadd_ps(w2, x2[j], dq);
                dq = _mm256_fmadd_ps(w3, x3[j], dq);
                acc[r][j] += scale * (hsum256_ps(dq) - 7.5f32 * sum_x[j]);
            }
        }
    }
    for r in 0..rows_valid {
        out[r * M..(r + 1) * M].copy_from_slice(&acc[r]);
    }
}

#[cfg(target_arch = "aarch64")]
#[allow(clippy::too_many_arguments)]
pub(super) unsafe fn eval_uprog24_rowquad_mtok_neon<const M: usize>(
    hi_exp: &[u8],
    lo_exp: &[u8],
    sc_exp: &[u8],
    bpr: usize,
    rq: usize,
    rows_valid: usize,
    xs_rot: &[&[f32]; M],
    out: &mut [f32],
) {
    // SAFETY: Baseline ARMv8-A NEON intrinsics are always available on aarch64.
    unsafe {
        let neg_shifts = vld1q_s32([0i32, -2, -4, -6].as_ptr());
        let mask3 = vdupq_n_u32(3);
        let row0 = rq * 4;
        let row_stride = bpr * 8;
        let mut acc = [[0.0f32; M]; 4];

        for b in 0..bpr {
            let mut x_vecs = [[vdupq_n_f32(0.0); 8]; M];
            let mut sum_x = [0.0f32; M];
            for j in 0..M {
                let xp = xs_rot[j].as_ptr().wrapping_add(b * 32);
                let mut sx = vdupq_n_f32(0.0);
                for k in 0..8 {
                    let v = vld1q_f32(xp.add(k * 4));
                    x_vecs[j][k] = v;
                    sx = vaddq_f32(sx, v);
                }
                sum_x[j] = vaddvq_f32(sx);
            }
            let sc_base = (rq * bpr + b) * 4;
            for r in 0..rows_valid {
                let scale = ue5m3_to_f32(sc_exp[sc_base + r]);
                if scale == 0.0f32 {
                    continue;
                }
                let off = (row0 + r) * row_stride + b * 8;
                let mut w_vecs = [vdupq_n_f32(0.0); 8];
                for k in 0..8 {
                    let hi = vdupq_n_u32(hi_exp[off + k] as u32);
                    let lo = vdupq_n_u32(lo_exp[off + k] as u32);
                    let q_hi = vandq_u32(vshlq_u32(hi, neg_shifts), mask3);
                    let q_lo = vandq_u32(vshlq_u32(lo, neg_shifts), mask3);
                    w_vecs[k] = vcvtq_f32_u32(vorrq_u32(vshlq_n_u32::<2>(q_hi), q_lo));
                }
                for j in 0..M {
                    let mut dq0 = vdupq_n_f32(0.0);
                    let mut dq1 = vdupq_n_f32(0.0);
                    for k in 0..4 {
                        dq0 = vfmaq_f32(dq0, w_vecs[k], x_vecs[j][k]);
                        dq1 = vfmaq_f32(dq1, w_vecs[k + 4], x_vecs[j][k + 4]);
                    }
                    acc[r][j] += scale * (vaddvq_f32(vaddq_f32(dq0, dq1)) - 7.5f32 * sum_x[j]);
                }
            }
        }
        for r in 0..rows_valid {
            out[r * M..(r + 1) * M].copy_from_slice(&acc[r]);
        }
    }
}

#[inline]
#[cfg_attr(target_arch = "aarch64", allow(dead_code))]
#[allow(clippy::too_many_arguments)]
pub(super) fn eval_uprog24_rowquad_mtok_portable<const M: usize>(
    hi_exp: &[u8],
    lo_exp: &[u8],
    sc_exp: &[u8],
    bpr: usize,
    rq: usize,
    rows_valid: usize,
    xs_rot: &[&[f32]; M],
    out: &mut [f32],
) {
    let row0 = rq * 4;
    let row_stride = bpr * 8;
    let mut acc = [[0.0f32; M]; 4];

    for b in 0..bpr {
        let off_x = b * 32;
        let mut sx = [0.0f32; M];
        for j in 0..M {
            let mut s = 0.0f32;
            for &v in &xs_rot[j][off_x..off_x + 32] {
                s += v;
            }
            sx[j] = s;
        }
        let sc_base = (rq * bpr + b) * 4;
        for r in 0..rows_valid {
            let scale = ue5m3_to_f32(sc_exp[sc_base + r]);
            if scale == 0.0f32 {
                continue;
            }
            let off = (row0 + r) * row_stride + b * 8;
            let hi0 = read_u32_le(hi_exp, off);
            let hi1 = read_u32_le(hi_exp, off + 4);
            let lo0 = read_u32_le(lo_exp, off);
            let lo1 = read_u32_le(lo_exp, off + 4);
            let mut dq = [0.0f32; M];
            for i in 0..16 {
                let s = i * 2;
                let q0 = ((((hi0 >> s) & 3) << 2) | ((lo0 >> s) & 3)) as f32;
                let q1 = ((((hi1 >> s) & 3) << 2) | ((lo1 >> s) & 3)) as f32;
                for j in 0..M {
                    dq[j] += q0 * xs_rot[j][off_x + i] + q1 * xs_rot[j][off_x + i + 16];
                }
            }
            for j in 0..M {
                acc[r][j] += scale * (dq[j] - 7.5f32 * sx[j]);
            }
        }
    }
    for r in 0..rows_valid {
        out[r * M..(r + 1) * M].copy_from_slice(&acc[r]);
    }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma")]
#[allow(clippy::too_many_arguments)]
pub(super) unsafe fn eval_u3_sliced_rowquad_mtok_avx2<const M: usize>(
    b2_exp: &[u8],
    b1_exp: &[u8],
    sc_exp: &[u8],
    bpr: usize,
    rq: usize,
    rows_valid: usize,
    xs_rot: &[&[f32]; M],
    out: &mut [f32],
) {
    let shifts2_lo = _mm256_setr_epi32(0, 2, 4, 6, 8, 10, 12, 14);
    let shifts2_hi = _mm256_setr_epi32(16, 18, 20, 22, 24, 26, 28, 30);
    let shifts1_0 = _mm256_setr_epi32(0, 1, 2, 3, 4, 5, 6, 7);
    let shifts1_1 = _mm256_setr_epi32(8, 9, 10, 11, 12, 13, 14, 15);
    let shifts1_2 = _mm256_setr_epi32(16, 17, 18, 19, 20, 21, 22, 23);
    let shifts1_3 = _mm256_setr_epi32(24, 25, 26, 27, 28, 29, 30, 31);
    let mask3 = _mm256_set1_epi32(3);
    let mask1 = _mm256_set1_epi32(1);
    let mut acc = [[0.0f32; M]; 4];

    for b in 0..bpr {
        let mut x0 = [_mm256_setzero_ps(); M];
        let mut x1 = [_mm256_setzero_ps(); M];
        let mut x2 = [_mm256_setzero_ps(); M];
        let mut x3 = [_mm256_setzero_ps(); M];
        let mut sum_x = [0.0f32; M];
        for j in 0..M {
            let xp = xs_rot[j].as_ptr().wrapping_add(b * 32);
            let (v0, v1, v2, v3) = unsafe {
                (
                    _mm256_loadu_ps(xp),
                    _mm256_loadu_ps(xp.add(8)),
                    _mm256_loadu_ps(xp.add(16)),
                    _mm256_loadu_ps(xp.add(24)),
                )
            };
            x0[j] = v0;
            x1[j] = v1;
            x2[j] = v2;
            x3[j] = v3;
            let sx = _mm256_add_ps(_mm256_add_ps(v0, v1), _mm256_add_ps(v2, v3));
            sum_x[j] = hsum256_ps(sx);
        }
        let blk_idx = rq * bpr + b;
        let b2_base = blk_idx * 32;
        let b1_base = blk_idx * 16;
        let sc_base = blk_idx * 4;
        for r in 0..rows_valid {
            let scale = ue5m3_to_f32(sc_exp[sc_base + r]);
            if scale == 0.0f32 {
                continue;
            }
            let w2_0 = _mm256_set1_epi32(read_u32_le(b2_exp, b2_base + r * 4) as i32);
            let w2_1 = _mm256_set1_epi32(read_u32_le(b2_exp, b2_base + 16 + r * 4) as i32);
            let w1 = _mm256_set1_epi32(read_u32_le(b1_exp, b1_base + r * 4) as i32);

            let q0 = _mm256_cvtepi32_ps(_mm256_or_si256(
                _mm256_slli_epi32::<1>(_mm256_and_si256(
                    _mm256_srlv_epi32(w2_0, shifts2_lo),
                    mask3,
                )),
                _mm256_and_si256(_mm256_srlv_epi32(w1, shifts1_0), mask1),
            ));
            let q1 = _mm256_cvtepi32_ps(_mm256_or_si256(
                _mm256_slli_epi32::<1>(_mm256_and_si256(
                    _mm256_srlv_epi32(w2_0, shifts2_hi),
                    mask3,
                )),
                _mm256_and_si256(_mm256_srlv_epi32(w1, shifts1_1), mask1),
            ));
            let q2 = _mm256_cvtepi32_ps(_mm256_or_si256(
                _mm256_slli_epi32::<1>(_mm256_and_si256(
                    _mm256_srlv_epi32(w2_1, shifts2_lo),
                    mask3,
                )),
                _mm256_and_si256(_mm256_srlv_epi32(w1, shifts1_2), mask1),
            ));
            let q3 = _mm256_cvtepi32_ps(_mm256_or_si256(
                _mm256_slli_epi32::<1>(_mm256_and_si256(
                    _mm256_srlv_epi32(w2_1, shifts2_hi),
                    mask3,
                )),
                _mm256_and_si256(_mm256_srlv_epi32(w1, shifts1_3), mask1),
            ));
            for j in 0..M {
                let mut dq = _mm256_mul_ps(q0, x0[j]);
                dq = _mm256_fmadd_ps(q1, x1[j], dq);
                dq = _mm256_fmadd_ps(q2, x2[j], dq);
                dq = _mm256_fmadd_ps(q3, x3[j], dq);
                acc[r][j] += scale * (hsum256_ps(dq) - 3.5f32 * sum_x[j]);
            }
        }
    }
    for r in 0..rows_valid {
        out[r * M..(r + 1) * M].copy_from_slice(&acc[r]);
    }
}

#[inline]
#[allow(clippy::too_many_arguments)]
pub(super) fn eval_u3_sliced_rowquad_mtok_portable<const M: usize>(
    b2_exp: &[u8],
    b1_exp: &[u8],
    sc_exp: &[u8],
    bpr: usize,
    rq: usize,
    rows_valid: usize,
    xs_rot: &[&[f32]; M],
    out: &mut [f32],
) {
    let mut acc = [[0.0f32; M]; 4];
    for b in 0..bpr {
        let off_x = b * 32;
        let mut sx = [0.0f32; M];
        for j in 0..M {
            let mut s = 0.0f32;
            for &v in &xs_rot[j][off_x..off_x + 32] {
                s += v;
            }
            sx[j] = s;
        }
        let blk_idx = rq * bpr + b;
        let b2_base = blk_idx * 32;
        let b1_base = blk_idx * 16;
        let sc_base = blk_idx * 4;
        for r in 0..rows_valid {
            let scale = ue5m3_to_f32(sc_exp[sc_base + r]);
            if scale == 0.0f32 {
                continue;
            }
            let w2_0 = read_u32_le(b2_exp, b2_base + r * 4);
            let w2_1 = read_u32_le(b2_exp, b2_base + 16 + r * 4);
            let w1 = read_u32_le(b1_exp, b1_base + r * 4);
            let mut dq = [0.0f32; M];
            for i in 0..16 {
                let s2 = i * 2;
                let u0 = ((((w2_0 >> s2) & 3) << 1) | ((w1 >> i) & 1)) as f32;
                let u1 = ((((w2_1 >> s2) & 3) << 1) | ((w1 >> (i + 16)) & 1)) as f32;
                for j in 0..M {
                    dq[j] += u0 * xs_rot[j][off_x + i] + u1 * xs_rot[j][off_x + i + 16];
                }
            }
            for j in 0..M {
                acc[r][j] += scale * (dq[j] - 3.5f32 * sx[j]);
            }
        }
    }
    for r in 0..rows_valid {
        out[r * M..(r + 1) * M].copy_from_slice(&acc[r]);
    }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma")]
#[allow(clippy::too_many_arguments)]
pub(super) unsafe fn eval_u2_i8_rowquad_mtok_avx2<const M: usize>(
    b2_exp: &[u8],
    sc_exp: &[u8],
    bpr: usize,
    rq: usize,
    rows_valid: usize,
    xs_rot: &[&[f32]; M],
    out: &mut [f32],
) {
    let shifts2_lo = _mm256_setr_epi32(0, 2, 4, 6, 8, 10, 12, 14);
    let shifts2_hi = _mm256_setr_epi32(16, 18, 20, 22, 24, 26, 28, 30);
    let mask3 = _mm256_set1_epi32(3);
    let mut acc = [[0.0f32; M]; 4];

    for b in 0..bpr {
        let mut x0 = [_mm256_setzero_ps(); M];
        let mut x1 = [_mm256_setzero_ps(); M];
        let mut x2 = [_mm256_setzero_ps(); M];
        let mut x3 = [_mm256_setzero_ps(); M];
        let mut sum_x = [0.0f32; M];
        for j in 0..M {
            let xp = xs_rot[j].as_ptr().wrapping_add(b * 32);
            let (v0, v1, v2, v3) = unsafe {
                (
                    _mm256_loadu_ps(xp),
                    _mm256_loadu_ps(xp.add(8)),
                    _mm256_loadu_ps(xp.add(16)),
                    _mm256_loadu_ps(xp.add(24)),
                )
            };
            x0[j] = v0;
            x1[j] = v1;
            x2[j] = v2;
            x3[j] = v3;
            let sx = _mm256_add_ps(_mm256_add_ps(v0, v1), _mm256_add_ps(v2, v3));
            sum_x[j] = hsum256_ps(sx);
        }
        let blk_idx = rq * bpr + b;
        let b2_base = blk_idx * 32;
        let sc_base = blk_idx * 4;
        for r in 0..rows_valid {
            let scale = ue5m3_to_f32(sc_exp[sc_base + r]);
            if scale == 0.0f32 {
                continue;
            }
            let w2_0 = _mm256_set1_epi32(read_u32_le(b2_exp, b2_base + r * 4) as i32);
            let w2_1 = _mm256_set1_epi32(read_u32_le(b2_exp, b2_base + 16 + r * 4) as i32);
            let q0 =
                _mm256_cvtepi32_ps(_mm256_and_si256(_mm256_srlv_epi32(w2_0, shifts2_lo), mask3));
            let q1 =
                _mm256_cvtepi32_ps(_mm256_and_si256(_mm256_srlv_epi32(w2_0, shifts2_hi), mask3));
            let q2 =
                _mm256_cvtepi32_ps(_mm256_and_si256(_mm256_srlv_epi32(w2_1, shifts2_lo), mask3));
            let q3 =
                _mm256_cvtepi32_ps(_mm256_and_si256(_mm256_srlv_epi32(w2_1, shifts2_hi), mask3));
            for j in 0..M {
                let mut dq = _mm256_mul_ps(q0, x0[j]);
                dq = _mm256_fmadd_ps(q1, x1[j], dq);
                dq = _mm256_fmadd_ps(q2, x2[j], dq);
                dq = _mm256_fmadd_ps(q3, x3[j], dq);
                acc[r][j] += scale * (hsum256_ps(dq) - 1.5f32 * sum_x[j]);
            }
        }
    }
    for r in 0..rows_valid {
        out[r * M..(r + 1) * M].copy_from_slice(&acc[r]);
    }
}

#[inline]
#[allow(clippy::too_many_arguments)]
pub(super) fn eval_u2_i8_rowquad_mtok_portable<const M: usize>(
    b2_exp: &[u8],
    sc_exp: &[u8],
    bpr: usize,
    rq: usize,
    rows_valid: usize,
    xs_rot: &[&[f32]; M],
    out: &mut [f32],
) {
    let mut acc = [[0.0f32; M]; 4];
    for b in 0..bpr {
        let off_x = b * 32;
        let mut sx = [0.0f32; M];
        for j in 0..M {
            let mut s = 0.0f32;
            for &v in &xs_rot[j][off_x..off_x + 32] {
                s += v;
            }
            sx[j] = s;
        }
        let blk_idx = rq * bpr + b;
        let b2_base = blk_idx * 32;
        let sc_base = blk_idx * 4;
        for r in 0..rows_valid {
            let scale = ue5m3_to_f32(sc_exp[sc_base + r]);
            if scale == 0.0f32 {
                continue;
            }
            let w2_0 = read_u32_le(b2_exp, b2_base + r * 4);
            let w2_1 = read_u32_le(b2_exp, b2_base + 16 + r * 4);
            let mut dq = [0.0f32; M];
            for i in 0..16 {
                let s2 = i * 2;
                let u0 = ((w2_0 >> s2) & 3) as f32;
                let u1 = ((w2_1 >> s2) & 3) as f32;
                for j in 0..M {
                    dq[j] += u0 * xs_rot[j][off_x + i] + u1 * xs_rot[j][off_x + i + 16];
                }
            }
            for j in 0..M {
                acc[r][j] += scale * (dq[j] - 1.5f32 * sx[j]);
            }
        }
    }
    for r in 0..rows_valid {
        out[r * M..(r + 1) * M].copy_from_slice(&acc[r]);
    }
}
