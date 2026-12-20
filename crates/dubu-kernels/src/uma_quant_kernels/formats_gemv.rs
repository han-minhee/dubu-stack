#[allow(unused_imports)]
use super::bf16::*;
#[allow(unused_imports)]
use super::fwht::*;
#[allow(unused_imports)]
use super::kv_q4h::*;
#[allow(unused_imports)]
use super::uma_gemm::*;
#[allow(unused_imports)]
use super::uprog24_gemm::*;
#[allow(unused_imports)]
use super::uprog24_gemv::*;

use crate::backend::{GpuBuffer, UmaDevice};

#[allow(unused_imports)]
use super::*;

/// Decode 3-bit Gaussian Lloyd-Max centroid in registers (0 SMEM LUTs).
#[cube]
pub(crate) fn kv_q3_centroid_reg(code: u32) -> f32 {
    let sign_pos = (code & 4u32) != 0u32;
    let mag_idx = select(sign_pos, code & 3u32, 3u32 - (code & 3u32));
    let m01 = select(mag_idx == 0u32, 0.2451f32, 0.7560f32);
    let m23 = select(mag_idx == 2u32, 1.3440f32, 2.1519f32);
    let mag = select(mag_idx < 2u32, m01, m23);
    select(sign_pos, mag, -mag)
}

/// Decode 2-bit Gaussian Lloyd-Max centroid in registers (0 SMEM LUTs).
#[cube]
pub(crate) fn kv_q2_centroid_reg(code: u32) -> f32 {
    let sign_pos = (code & 2u32) != 0u32;
    let is_outer = (code == 0u32) || (code == 3u32);
    let mag = select(is_outer, 1.5104f32, 0.4528f32);
    select(sign_pos, mag, -mag)
}

/// Zero-utof IEEE-754 magic-constant `u32 -> f32` conversion (`0 <= q < 8388608`).
#[cube]
#[inline]
pub(crate) fn u32_to_f32_magic(q: u32) -> f32 {
    f32::reinterpret(0x4B00_0000u32 | q) - 8388608.0f32
}

#[cube]
#[inline]
#[allow(clippy::too_many_arguments)]
pub(super) fn dot4_codes_f32(
    q0: u32,
    q1: u32,
    q2: u32,
    q3: u32,
    xf0: f32,
    xf1: f32,
    xf2: f32,
    xf3: f32,
    acc: f32,
    #[comptime] native_u32_cast: bool,
) -> f32 {
    if comptime!(native_u32_cast) {
        fma(
            f32::cast_from(q3),
            xf3,
            fma(
                f32::cast_from(q2),
                xf2,
                fma(f32::cast_from(q1), xf1, fma(f32::cast_from(q0), xf0, acc)),
            ),
        )
    } else {
        fma(
            u32_to_f32_magic(q3),
            xf3,
            fma(
                u32_to_f32_magic(q2),
                xf2,
                fma(
                    u32_to_f32_magic(q1),
                    xf1,
                    fma(u32_to_f32_magic(q0), xf0, acc),
                ),
            ),
        )
    }
}

/// Sign-extend low byte of `word` (`0..=255` representing `i8`) to `i32` without branches.
#[cube]
#[inline]
pub(crate) fn i8_low_to_i32(word: u32) -> i32 {
    let b = word & 0xFFu32;
    i32::cast_from(b) - select((b & 0x80u32) != 0u32, 256i32, 0i32)
}

// ============================================================================
// 1. U2_I8 (2.25 bpw) & U2_I8_64 (2.125 bpw) — Row-Quad vec4<u32> GEMV
// ============================================================================

#[cube(launch_unchecked)]
#[allow(clippy::too_many_arguments)]
pub(super) fn gemv_u2_i8_rowquad_kernel(
    plane_b2: &[Vector<u32, Const<4>>],
    scales: &[u32],
    x_rot: &[Vector<f32, Const<4>>],
    out: &mut [f32],
    rows: u32,
    cols: u32,
    cubes_x: u32,
    #[comptime] group64: bool,
    #[comptime] native_u32_cast: bool,
) {
    let n_planes = CUBE_DIM_X / PLANE_DIM;
    let rq = ((CUBE_POS_Y * cubes_x + CUBE_POS_X) * n_planes + PLANE_POS) as usize;
    let row0 = rq * 4usize;
    let lane = UNIT_POS_PLANE as usize;
    let stride = PLANE_DIM as usize;
    let rows_u = rows as usize;
    let bpr = (cols as usize) / 32usize;
    let sc_bpr = if comptime!(group64) {
        bpr / 2usize
    } else {
        bpr
    };

    let mut acc0 = 0.0f32;
    let mut acc1 = 0.0f32;
    let mut acc2 = 0.0f32;
    let mut acc3 = 0.0f32;

    if row0 < rows_u {
        let mut b_idx = lane;
        while b_idx < bpr {
            let sc_idx = if comptime!(group64) {
                b_idx / 2usize
            } else {
                b_idx
            };
            let sp = scales[rq * sc_bpr + sc_idx];
            let s0 = unpack_ue5m3(sp);
            let s1 = unpack_ue5m3(sp >> 8u32);
            let s2 = unpack_ue5m3(sp >> 16u32);
            let s3 = unpack_ue5m3(sp >> 24u32);

            let mut d0 = 0.0f32;
            let mut d1 = 0.0f32;
            let mut d2 = 0.0f32;
            let mut d3 = 0.0f32;
            let mut sum_x = 0.0f32;

            #[unroll]
            for half in 0..2usize {
                let v = plane_b2[(rq * bpr + b_idx) * 2usize + half];
                let w0 = v.extract(0usize);
                let w1 = v.extract(1usize);
                let w2 = v.extract(2usize);
                let w3 = v.extract(3usize);
                let xb = b_idx * 8usize + half * 4usize;

                #[unroll]
                for k4 in 0..4usize {
                    let xv = x_rot[xb + k4];
                    let xf0 = xv.extract(0usize);
                    let xf1 = xv.extract(1usize);
                    let xf2 = xv.extract(2usize);
                    let xf3 = xv.extract(3usize);
                    sum_x += xf0 + xf1 + xf2 + xf3;
                    let sh = (k4 * 8usize) as u32;

                    let u0 = w0 >> sh;
                    let u1 = w1 >> sh;
                    let u2 = w2 >> sh;
                    let u3 = w3 >> sh;
                    d0 = dot4_codes_f32(
                        u0 & 3u32,
                        (u0 >> 2u32) & 3u32,
                        (u0 >> 4u32) & 3u32,
                        (u0 >> 6u32) & 3u32,
                        xf0,
                        xf1,
                        xf2,
                        xf3,
                        d0,
                        native_u32_cast,
                    );
                    d1 = dot4_codes_f32(
                        u1 & 3u32,
                        (u1 >> 2u32) & 3u32,
                        (u1 >> 4u32) & 3u32,
                        (u1 >> 6u32) & 3u32,
                        xf0,
                        xf1,
                        xf2,
                        xf3,
                        d1,
                        native_u32_cast,
                    );
                    d2 = dot4_codes_f32(
                        u2 & 3u32,
                        (u2 >> 2u32) & 3u32,
                        (u2 >> 4u32) & 3u32,
                        (u2 >> 6u32) & 3u32,
                        xf0,
                        xf1,
                        xf2,
                        xf3,
                        d2,
                        native_u32_cast,
                    );
                    d3 = dot4_codes_f32(
                        u3 & 3u32,
                        (u3 >> 2u32) & 3u32,
                        (u3 >> 4u32) & 3u32,
                        (u3 >> 6u32) & 3u32,
                        xf0,
                        xf1,
                        xf2,
                        xf3,
                        d3,
                        native_u32_cast,
                    );
                }
            }
            let x_bias = 1.5f32 * sum_x;
            acc0 = fma(s0, d0 - x_bias, acc0);
            acc1 = fma(s1, d1 - x_bias, acc1);
            acc2 = fma(s2, d2 - x_bias, acc2);
            acc3 = fma(s3, d3 - x_bias, acc3);
            b_idx += stride;
        }
    }

    let r0 = plane_sum(acc0);
    let r1 = plane_sum(acc1);
    let r2 = plane_sum(acc2);
    let r3 = plane_sum(acc3);
    if UNIT_POS_PLANE == 0u32 && row0 < rows_u {
        out[row0] = r0;
        if row0 + 1usize < rows_u {
            out[row0 + 1usize] = r1;
        }
        if row0 + 2usize < rows_u {
            out[row0 + 2usize] = r2;
        }
        if row0 + 3usize < rows_u {
            out[row0 + 3usize] = r3;
        }
    }
}

#[cube(launch_unchecked)]
#[allow(clippy::too_many_arguments)]
pub(super) fn gemv_u2_i8_q8_1_dp4a_kernel(
    plane_b2: &[Vector<u32, Const<2>>],
    scales: &[u32],
    x_qs: &[Vector<u32, Const<4>>],
    x_scales: &[f32],
    x_sums: &[i32],
    out: &mut [f32],
    rows: u32,
    cols: u32,
    cubes_x: u32,
    #[comptime] group64: bool,
) {
    let n_planes = CUBE_DIM_X / PLANE_DIM;
    let rp = ((CUBE_POS_Y * cubes_x + CUBE_POS_X) * n_planes + PLANE_POS) as usize;
    let rq = rp / 2usize;
    let sub = rp % 2usize;
    let row0 = rp * 2usize;
    let lane = UNIT_POS_PLANE as usize;
    let stride = PLANE_DIM as usize;
    let rows_u = rows as usize;
    let bpr = (cols as usize) / 32usize;
    let sc_bpr = if comptime!(group64) {
        bpr / 2usize
    } else {
        bpr
    };

    let mut acc0 = 0.0f32;
    let mut acc1 = 0.0f32;

    if row0 < rows_u {
        let mut b_idx = lane;
        while b_idx < bpr {
            let mut dot0 = 0i32;
            let mut dot1 = 0i32;

            #[unroll]
            for half in 0..2usize {
                let v = plane_b2[((rq * bpr + b_idx) * 2usize + half) * 2usize + sub];
                let w0 = v.extract(0usize);
                let w1 = v.extract(1usize);
                let xv = x_qs[b_idx * 2usize + half];

                #[unroll]
                for k4 in 0..4usize {
                    let xw = i32::reinterpret(xv.extract(k4));
                    let sh = (k4 * 8usize) as u32;
                    dot0 = dp4a(i32::reinterpret(spread_2bit_x4(w0 >> sh)), xw, dot0);
                    dot1 = dp4a(i32::reinterpret(spread_2bit_x4(w1 >> sh)), xw, dot1);
                }
            }

            let sc_idx = if comptime!(group64) {
                b_idx / 2usize
            } else {
                b_idx
            };
            let sp = scales[rq * sc_bpr + sc_idx];
            let s_sh = (sub * 16usize) as u32;
            let s0 = unpack_ue5m3(sp >> s_sh);
            let s1 = unpack_ue5m3(sp >> (s_sh + 8u32));
            let xd = x_scales[b_idx];
            let x_bias = 1.5f32 * f32::cast_from(x_sums[b_idx]);
            acc0 = fma(s0 * xd, f32::cast_from(dot0) - x_bias, acc0);
            acc1 = fma(s1 * xd, f32::cast_from(dot1) - x_bias, acc1);
            b_idx += stride;
        }
    }

    let r0 = plane_sum(acc0);
    let r1 = plane_sum(acc1);
    if UNIT_POS_PLANE == 0u32 && row0 < rows_u {
        out[row0] = r0;
        if row0 + 1usize < rows_u {
            out[row0 + 1usize] = r1;
        }
    }
}

pub fn gemv_u2_i8(
    dev: &UmaDevice,
    plane_b2: &GpuBuffer,
    scales: &GpuBuffer,
    x_rot: &GpuBuffer,
    out: &GpuBuffer,
    rows: usize,
    cols: usize,
) {
    let row_quads = rows.div_ceil(4);
    let (cube_dim, cubes_x, cubes_y) = rq_grid(dev, row_quads);
    unsafe {
        gemv_u2_i8_rowquad_kernel::launch_unchecked(
            &dev.client,
            CubeCount::Static(cubes_x, cubes_y, 1),
            CubeDim::new_1d(cube_dim),
            plane_b2.as_vec4_arg(),
            scales.as_arg(),
            x_rot.as_vec4_arg(),
            out.as_arg(),
            rows as u32,
            cols as u32,
            cubes_x,
            false,
            dev.profile.backend_name == "metal-native",
        );
    }
    dev.record_launch();
}

pub fn gemv_u2_i8_64(
    dev: &UmaDevice,
    plane_b2: &GpuBuffer,
    scales: &GpuBuffer,
    x_rot: &GpuBuffer,
    out: &GpuBuffer,
    rows: usize,
    cols: usize,
) {
    let row_quads = rows.div_ceil(4);
    let (cube_dim, cubes_x, cubes_y) = rq_grid(dev, row_quads);
    unsafe {
        gemv_u2_i8_rowquad_kernel::launch_unchecked(
            &dev.client,
            CubeCount::Static(cubes_x, cubes_y, 1),
            CubeDim::new_1d(cube_dim),
            plane_b2.as_vec4_arg(),
            scales.as_arg(),
            x_rot.as_vec4_arg(),
            out.as_arg(),
            rows as u32,
            cols as u32,
            cubes_x,
            true,
            dev.profile.backend_name == "metal-native",
        );
    }
    dev.record_launch();
}

#[allow(clippy::too_many_arguments)]
pub fn gemv_u2_i8_q8_1_dp4a(
    dev: &UmaDevice,
    plane_b2: &GpuBuffer,
    scales: &GpuBuffer,
    x_qs: &GpuBuffer,
    x_scales: &GpuBuffer,
    x_sums: &GpuBuffer,
    out: &GpuBuffer,
    rows: usize,
    cols: usize,
    group64: bool,
) {
    let row_pairs = rows.div_ceil(2);
    let (cube_dim, cubes_x, cubes_y) = rp_dp4a_grid(dev, row_pairs);
    unsafe {
        gemv_u2_i8_q8_1_dp4a_kernel::launch_unchecked(
            &dev.client,
            CubeCount::Static(cubes_x, cubes_y, 1),
            CubeDim::new_1d(cube_dim),
            plane_b2.as_vec2_arg(),
            scales.as_arg(),
            x_qs.as_vec4_arg(),
            x_scales.as_arg(),
            x_sums.as_arg(),
            out.as_arg(),
            rows as u32,
            cols as u32,
            cubes_x,
            group64,
        );
    }
    dev.record_launch();
}

// ============================================================================
// 2. U3_SLICED (3.25 bpw, full & 2b prefix) — Row-Quad vec4<u32> GEMV
// ============================================================================

#[cube(launch_unchecked)]
#[allow(clippy::too_many_arguments)]
pub(super) fn gemv_u3_sliced_rowquad_kernel(
    plane_b2: &[Vector<u32, Const<4>>],
    plane_b1: &[Vector<u32, Const<4>>],
    scales: &[u32],
    x_rot: &[Vector<f32, Const<4>>],
    out: &mut [f32],
    rows: u32,
    cols: u32,
    cubes_x: u32,
    #[comptime] prefix_2bit: bool,
    #[comptime] native_u32_cast: bool,
) {
    let n_planes = CUBE_DIM_X / PLANE_DIM;
    let rq = ((CUBE_POS_Y * cubes_x + CUBE_POS_X) * n_planes + PLANE_POS) as usize;
    let row0 = rq * 4usize;
    let lane = UNIT_POS_PLANE as usize;
    let stride = PLANE_DIM as usize;
    let rows_u = rows as usize;
    let bpr = (cols as usize) / 32usize;

    let mut acc0 = 0.0f32;
    let mut acc1 = 0.0f32;
    let mut acc2 = 0.0f32;
    let mut acc3 = 0.0f32;

    if row0 < rows_u {
        let mut b_idx = lane;
        while b_idx < bpr {
            let sp = scales[rq * bpr + b_idx];
            let s0 = unpack_ue5m3(sp);
            let s1 = unpack_ue5m3(sp >> 8u32);
            let s2 = unpack_ue5m3(sp >> 16u32);
            let s3 = unpack_ue5m3(sp >> 24u32);

            let v1 = plane_b1[rq * bpr + b_idx];
            let m0 = v1.extract(0usize);
            let m1 = v1.extract(1usize);
            let m2 = v1.extract(2usize);
            let m3 = v1.extract(3usize);

            let mut d0 = 0.0f32;
            let mut d1 = 0.0f32;
            let mut d2 = 0.0f32;
            let mut d3 = 0.0f32;
            let mut sum_x = 0.0f32;

            #[unroll]
            for half in 0..2usize {
                let v2 = plane_b2[(rq * bpr + b_idx) * 2usize + half];
                let h0 = v2.extract(0usize);
                let h1 = v2.extract(1usize);
                let h2 = v2.extract(2usize);
                let h3 = v2.extract(3usize);
                let xb = b_idx * 8usize + half * 4usize;
                let half_bit_base = half * 16usize;

                #[unroll]
                for k4 in 0..4usize {
                    let xv = x_rot[xb + k4];
                    let xf0 = xv.extract(0usize);
                    let xf1 = xv.extract(1usize);
                    let xf2 = xv.extract(2usize);
                    let xf3 = xv.extract(3usize);
                    sum_x += xf0 + xf1 + xf2 + xf3;
                    let sh2 = (k4 * 8usize) as u32;
                    let sh1 = (half_bit_base + k4 * 4usize) as u32;

                    if comptime!(prefix_2bit) {
                        let u0 = h0 >> sh2;
                        let u1 = h1 >> sh2;
                        let u2 = h2 >> sh2;
                        let u3 = h3 >> sh2;
                        d0 = dot4_codes_f32(
                            u0 & 3u32,
                            (u0 >> 2u32) & 3u32,
                            (u0 >> 4u32) & 3u32,
                            (u0 >> 6u32) & 3u32,
                            xf0,
                            xf1,
                            xf2,
                            xf3,
                            d0,
                            native_u32_cast,
                        );
                        d1 = dot4_codes_f32(
                            u1 & 3u32,
                            (u1 >> 2u32) & 3u32,
                            (u1 >> 4u32) & 3u32,
                            (u1 >> 6u32) & 3u32,
                            xf0,
                            xf1,
                            xf2,
                            xf3,
                            d1,
                            native_u32_cast,
                        );
                        d2 = dot4_codes_f32(
                            u2 & 3u32,
                            (u2 >> 2u32) & 3u32,
                            (u2 >> 4u32) & 3u32,
                            (u2 >> 6u32) & 3u32,
                            xf0,
                            xf1,
                            xf2,
                            xf3,
                            d2,
                            native_u32_cast,
                        );
                        d3 = dot4_codes_f32(
                            u3 & 3u32,
                            (u3 >> 2u32) & 3u32,
                            (u3 >> 4u32) & 3u32,
                            (u3 >> 6u32) & 3u32,
                            xf0,
                            xf1,
                            xf2,
                            xf3,
                            d3,
                            native_u32_cast,
                        );
                    } else {
                        let u0 = h0 >> sh2;
                        let l0 = m0 >> sh1;
                        d0 = dot4_codes_f32(
                            ((u0 & 3u32) << 1u32) | (l0 & 1u32),
                            (((u0 >> 2u32) & 3u32) << 1u32) | ((l0 >> 1u32) & 1u32),
                            (((u0 >> 4u32) & 3u32) << 1u32) | ((l0 >> 2u32) & 1u32),
                            (((u0 >> 6u32) & 3u32) << 1u32) | ((l0 >> 3u32) & 1u32),
                            xf0,
                            xf1,
                            xf2,
                            xf3,
                            d0,
                            native_u32_cast,
                        );
                        let u1 = h1 >> sh2;
                        let l1 = m1 >> sh1;
                        d1 = dot4_codes_f32(
                            ((u1 & 3u32) << 1u32) | (l1 & 1u32),
                            (((u1 >> 2u32) & 3u32) << 1u32) | ((l1 >> 1u32) & 1u32),
                            (((u1 >> 4u32) & 3u32) << 1u32) | ((l1 >> 2u32) & 1u32),
                            (((u1 >> 6u32) & 3u32) << 1u32) | ((l1 >> 3u32) & 1u32),
                            xf0,
                            xf1,
                            xf2,
                            xf3,
                            d1,
                            native_u32_cast,
                        );
                        let u2 = h2 >> sh2;
                        let l2 = m2 >> sh1;
                        d2 = dot4_codes_f32(
                            ((u2 & 3u32) << 1u32) | (l2 & 1u32),
                            (((u2 >> 2u32) & 3u32) << 1u32) | ((l2 >> 1u32) & 1u32),
                            (((u2 >> 4u32) & 3u32) << 1u32) | ((l2 >> 2u32) & 1u32),
                            (((u2 >> 6u32) & 3u32) << 1u32) | ((l2 >> 3u32) & 1u32),
                            xf0,
                            xf1,
                            xf2,
                            xf3,
                            d2,
                            native_u32_cast,
                        );
                        let u3 = h3 >> sh2;
                        let l3 = m3 >> sh1;
                        d3 = dot4_codes_f32(
                            ((u3 & 3u32) << 1u32) | (l3 & 1u32),
                            (((u3 >> 2u32) & 3u32) << 1u32) | ((l3 >> 1u32) & 1u32),
                            (((u3 >> 4u32) & 3u32) << 1u32) | ((l3 >> 2u32) & 1u32),
                            (((u3 >> 6u32) & 3u32) << 1u32) | ((l3 >> 3u32) & 1u32),
                            xf0,
                            xf1,
                            xf2,
                            xf3,
                            d3,
                            native_u32_cast,
                        );
                    }
                }
            }
            if comptime!(prefix_2bit) {
                let x_bias = 3.0f32 * sum_x;
                acc0 = fma(s0, 2.0f32 * d0 - x_bias, acc0);
                acc1 = fma(s1, 2.0f32 * d1 - x_bias, acc1);
                acc2 = fma(s2, 2.0f32 * d2 - x_bias, acc2);
                acc3 = fma(s3, 2.0f32 * d3 - x_bias, acc3);
            } else {
                let x_bias = 3.5f32 * sum_x;
                acc0 = fma(s0, d0 - x_bias, acc0);
                acc1 = fma(s1, d1 - x_bias, acc1);
                acc2 = fma(s2, d2 - x_bias, acc2);
                acc3 = fma(s3, d3 - x_bias, acc3);
            }
            b_idx += stride;
        }
    }

    let r0 = plane_sum(acc0);
    let r1 = plane_sum(acc1);
    let r2 = plane_sum(acc2);
    let r3 = plane_sum(acc3);
    if UNIT_POS_PLANE == 0u32 && row0 < rows_u {
        out[row0] = r0;
        if row0 + 1usize < rows_u {
            out[row0 + 1usize] = r1;
        }
        if row0 + 2usize < rows_u {
            out[row0 + 2usize] = r2;
        }
        if row0 + 3usize < rows_u {
            out[row0 + 3usize] = r3;
        }
    }
}

#[cube(launch_unchecked)]
#[allow(clippy::too_many_arguments)]
pub(super) fn gemv_u3_sliced_q8_1_dp4a_kernel(
    plane_b2: &[Vector<u32, Const<2>>],
    plane_b1: &[Vector<u32, Const<2>>],
    scales: &[u32],
    x_qs: &[Vector<u32, Const<4>>],
    x_scales: &[f32],
    x_sums: &[i32],
    out: &mut [f32],
    rows: u32,
    cols: u32,
    cubes_x: u32,
    #[comptime] prefix_2bit: bool,
) {
    let n_planes = CUBE_DIM_X / PLANE_DIM;
    let rp = ((CUBE_POS_Y * cubes_x + CUBE_POS_X) * n_planes + PLANE_POS) as usize;
    let rq = rp / 2usize;
    let sub = rp % 2usize;
    let row0 = rp * 2usize;
    let lane = UNIT_POS_PLANE as usize;
    let stride = PLANE_DIM as usize;
    let rows_u = rows as usize;
    let bpr = (cols as usize) / 32usize;

    let mut acc0 = 0.0f32;
    let mut acc1 = 0.0f32;

    if row0 < rows_u {
        let mut b_idx = lane;
        while b_idx < bpr {
            let base = rq * bpr + b_idx;

            let mut dot_hi0 = 0i32;
            let mut dot_hi1 = 0i32;
            #[unroll]
            for half in 0..2usize {
                let v2 = plane_b2[(base * 2usize + half) * 2usize + sub];
                let h0 = v2.extract(0usize);
                let h1 = v2.extract(1usize);
                let xv = x_qs[b_idx * 2usize + half];
                #[unroll]
                for k4 in 0..4usize {
                    let xw = i32::reinterpret(xv.extract(k4));
                    let sh2 = (k4 * 8usize) as u32;
                    dot_hi0 = dp4a(i32::reinterpret(spread_2bit_x4(h0 >> sh2)), xw, dot_hi0);
                    dot_hi1 = dp4a(i32::reinterpret(spread_2bit_x4(h1 >> sh2)), xw, dot_hi1);
                }
            }

            if comptime!(prefix_2bit) {
                let sp = scales[base];
                let s_sh = (sub * 16usize) as u32;
                let s0 = unpack_ue5m3(sp >> s_sh);
                let s1 = unpack_ue5m3(sp >> (s_sh + 8u32));
                let xd = x_scales[b_idx];
                let x_bias = 3.0f32 * f32::cast_from(x_sums[b_idx]);
                acc0 = fma(s0 * xd, 2.0f32 * f32::cast_from(dot_hi0) - x_bias, acc0);
                acc1 = fma(s1 * xd, 2.0f32 * f32::cast_from(dot_hi1) - x_bias, acc1);
            } else {
                let mut dot_lo0 = 0i32;
                let mut dot_lo1 = 0i32;
                let v1 = plane_b1[base * 2usize + sub];
                let m0 = v1.extract(0usize);
                let m1 = v1.extract(1usize);
                #[unroll]
                for half in 0..2usize {
                    let xv = x_qs[b_idx * 2usize + half];
                    let half_bit_base = half * 16usize;
                    #[unroll]
                    for k4 in 0..4usize {
                        let xw = i32::reinterpret(xv.extract(k4));
                        let sh1 = (half_bit_base + k4 * 4usize) as u32;
                        dot_lo0 = dp4a(i32::reinterpret(spread_1bit_x4(m0 >> sh1)), xw, dot_lo0);
                        dot_lo1 = dp4a(i32::reinterpret(spread_1bit_x4(m1 >> sh1)), xw, dot_lo1);
                    }
                }
                let dot0 = (dot_hi0 << 1i32) + dot_lo0;
                let dot1 = (dot_hi1 << 1i32) + dot_lo1;
                let sp = scales[base];
                let s_sh = (sub * 16usize) as u32;
                let s0 = unpack_ue5m3(sp >> s_sh);
                let s1 = unpack_ue5m3(sp >> (s_sh + 8u32));
                let xd = x_scales[b_idx];
                let x_bias = 3.5f32 * f32::cast_from(x_sums[b_idx]);
                acc0 = fma(s0 * xd, f32::cast_from(dot0) - x_bias, acc0);
                acc1 = fma(s1 * xd, f32::cast_from(dot1) - x_bias, acc1);
            }
            b_idx += stride;
        }
    }

    let r0 = plane_sum(acc0);
    let r1 = plane_sum(acc1);
    if UNIT_POS_PLANE == 0u32 && row0 < rows_u {
        out[row0] = r0;
        if row0 + 1usize < rows_u {
            out[row0 + 1usize] = r1;
        }
    }
}

#[allow(clippy::too_many_arguments)]
pub fn gemv_u3_sliced(
    dev: &UmaDevice,
    plane_b2: &GpuBuffer,
    plane_b1: &GpuBuffer,
    scales: &GpuBuffer,
    x_rot: &GpuBuffer,
    out: &GpuBuffer,
    rows: usize,
    cols: usize,
    prefix_2bit: bool,
) {
    let row_quads = rows.div_ceil(4);
    let (cube_dim, cubes_x, cubes_y) = rq_grid(dev, row_quads);
    unsafe {
        gemv_u3_sliced_rowquad_kernel::launch_unchecked(
            &dev.client,
            CubeCount::Static(cubes_x, cubes_y, 1),
            CubeDim::new_1d(cube_dim),
            plane_b2.as_vec4_arg(),
            plane_b1.as_vec4_arg(),
            scales.as_arg(),
            x_rot.as_vec4_arg(),
            out.as_arg(),
            rows as u32,
            cols as u32,
            cubes_x,
            prefix_2bit,
            dev.profile.backend_name == "metal-native",
        );
    }
    dev.record_launch();
}

#[allow(clippy::too_many_arguments)]
pub fn gemv_u3_sliced_q8_1_dp4a(
    dev: &UmaDevice,
    plane_b2: &GpuBuffer,
    plane_b1: &GpuBuffer,
    scales: &GpuBuffer,
    x_qs: &GpuBuffer,
    x_scales: &GpuBuffer,
    x_sums: &GpuBuffer,
    out: &GpuBuffer,
    rows: usize,
    cols: usize,
    prefix_2bit: bool,
) {
    let row_pairs = rows.div_ceil(2);
    let (cube_dim, cubes_x, cubes_y) = rp_dp4a_grid(dev, row_pairs);
    unsafe {
        gemv_u3_sliced_q8_1_dp4a_kernel::launch_unchecked(
            &dev.client,
            CubeCount::Static(cubes_x, cubes_y, 1),
            CubeDim::new_1d(cube_dim),
            plane_b2.as_vec2_arg(),
            plane_b1.as_vec2_arg(),
            scales.as_arg(),
            x_qs.as_vec4_arg(),
            x_scales.as_arg(),
            x_sums.as_arg(),
            out.as_arg(),
            rows as u32,
            cols as u32,
            cubes_x,
            prefix_2bit,
        );
    }
    dev.record_launch();
}

// ============================================================================
// 3. U_SPQ3_LDLQ Sparse BF16 Rotated Rescue Kernel (Zero Branch Divergence)
// ============================================================================

/// Zero-SMEM `plane_sum` sparse rotated BF16 residual adder (`16` entries/row).
#[cube(launch_unchecked)]
pub(super) fn uspq3_ldlq_outlier_add_kernel(
    outliers: &[u32],
    x_rot: &[f32],
    out: &mut [f32],
    rows: u32,
    cols: u32,
    batch: u32,
    #[comptime] is_q8: bool,
    x_qs: &[u32],
    x_scales: &[f32],
) {
    let n_planes = CUBE_DIM_X / PLANE_DIM;
    let row = (CUBE_POS_X * n_planes + PLANE_POS) as usize;
    let tok = CUBE_POS_Y as usize;
    let lane = UNIT_POS_PLANE as usize;
    let mut val = 0.0f32;
    if row < (rows as usize) && tok < (batch as usize) && lane < 16usize {
        let entry = outliers[row * 16usize + lane];
        let col = (entry & 0xFFFFu32) as usize;
        let delta = unpack_bf16_hi(entry);
        let xv = if comptime!(is_q8) {
            let blk = tok * ((cols as usize) / 32usize) + (col / 32usize);
            let idx_in_b = col % 32usize;
            let word = x_qs[blk * 8usize + (idx_in_b / 4usize)];
            let qi = i8_low_to_i32(word >> ((idx_in_b % 4usize) * 8usize) as u32);
            f32::cast_from(qi) * x_scales[blk]
        } else {
            x_rot[tok * (cols as usize) + col]
        };
        val = delta * xv;
    }
    let tot = plane_sum(val);
    if row < (rows as usize) && tok < (batch as usize) && UNIT_POS_PLANE == 0u32 {
        out[tok * (rows as usize) + row] += tot;
    }
}

#[allow(clippy::too_many_arguments)]
pub(super) fn launch_uspq3_ldlq_outlier_add(
    dev: &UmaDevice,
    outliers: &GpuBuffer,
    x_rot_or_scales: &GpuBuffer,
    out: &GpuBuffer,
    rows: usize,
    cols: usize,
    batch: usize,
    is_q8: bool,
    x_qs: &GpuBuffer,
    x_scales: &GpuBuffer,
) {
    let plane_dim = dev.profile.plane_dim.max(16);
    let cube_dim = dev.cube_dim_1d(64u32.max(plane_dim));
    let n_planes = (cube_dim / plane_dim).max(1);
    let cubes_x = (rows as u32).div_ceil(n_planes).max(1);
    unsafe {
        uspq3_ldlq_outlier_add_kernel::launch_unchecked(
            &dev.client,
            CubeCount::Static(cubes_x, batch as u32, 1),
            CubeDim::new_1d(cube_dim),
            outliers.as_arg(),
            x_rot_or_scales.as_arg(),
            out.as_arg(),
            rows as u32,
            cols as u32,
            batch as u32,
            is_q8,
            x_qs.as_arg(),
            x_scales.as_arg(),
        );
    }
    dev.record_launch();
}

#[allow(clippy::too_many_arguments)]
pub fn gemv_uspq3_ldlq(
    dev: &UmaDevice,
    plane_b2: &GpuBuffer,
    plane_b1: &GpuBuffer,
    scales: &GpuBuffer,
    outliers: &GpuBuffer,
    x_rot: &GpuBuffer,
    out: &GpuBuffer,
    rows: usize,
    cols: usize,
) {
    gemv_u3_sliced(
        dev, plane_b2, plane_b1, scales, x_rot, out, rows, cols, false,
    );
    launch_uspq3_ldlq_outlier_add(
        dev, outliers, x_rot, out, rows, cols, 1, false, outliers, x_rot,
    );
}

#[allow(clippy::too_many_arguments)]
pub fn gemv_uspq3_ldlq_q8_1_dp4a(
    dev: &UmaDevice,
    plane_b2: &GpuBuffer,
    plane_b1: &GpuBuffer,
    scales: &GpuBuffer,
    outliers: &GpuBuffer,
    x_qs: &GpuBuffer,
    x_scales: &GpuBuffer,
    x_sums: &GpuBuffer,
    out: &GpuBuffer,
    rows: usize,
    cols: usize,
) {
    gemv_u3_sliced_q8_1_dp4a(
        dev, plane_b2, plane_b1, scales, x_qs, x_scales, x_sums, out, rows, cols, false,
    );
    launch_uspq3_ldlq_outlier_add(
        dev, outliers, scales, out, rows, cols, 1, true, x_qs, x_scales,
    );
}

// ============================================================================
// 4. U_RES24 (4.50 bpw full & 2.25 bpw decoupled draft)
// ============================================================================

#[cube(launch_unchecked)]
#[allow(clippy::too_many_arguments)]
pub(super) fn gemv_ures24_rowquad_kernel(
    plane_base: &[Vector<u32, Const<4>>],
    scales_base: &[u32],
    plane_res: &[Vector<u32, Const<4>>],
    scales_res: &[u32],
    x_rot: &[Vector<f32, Const<4>>],
    out: &mut [f32],
    rows: u32,
    cols: u32,
    cubes_x: u32,
    #[comptime] native_u32_cast: bool,
) {
    let n_planes = CUBE_DIM_X / PLANE_DIM;
    let rq = ((CUBE_POS_Y * cubes_x + CUBE_POS_X) * n_planes + PLANE_POS) as usize;
    let row0 = rq * 4usize;
    let lane = UNIT_POS_PLANE as usize;
    let stride = PLANE_DIM as usize;
    let rows_u = rows as usize;
    let bpr = (cols as usize) / 32usize;

    let mut acc0 = 0.0f32;
    let mut acc1 = 0.0f32;
    let mut acc2 = 0.0f32;
    let mut acc3 = 0.0f32;

    if row0 < rows_u {
        let mut b_idx = lane;
        while b_idx < bpr {
            let mut db0 = 0.0f32;
            let mut db1 = 0.0f32;
            let mut db2 = 0.0f32;
            let mut db3 = 0.0f32;
            let mut sum_x = 0.0f32;

            #[unroll]
            for half in 0..2usize {
                let vb = plane_base[(rq * bpr + b_idx) * 2usize + half];
                let wb0 = vb.extract(0usize);
                let wb1 = vb.extract(1usize);
                let wb2 = vb.extract(2usize);
                let wb3 = vb.extract(3usize);
                let xb = b_idx * 8usize + half * 4usize;

                #[unroll]
                for k4 in 0..4usize {
                    let xv = x_rot[xb + k4];
                    let xf0 = xv.extract(0usize);
                    let xf1 = xv.extract(1usize);
                    let xf2 = xv.extract(2usize);
                    let xf3 = xv.extract(3usize);
                    sum_x += xf0 + xf1 + xf2 + xf3;
                    let sh = (k4 * 8usize) as u32;

                    let ub0 = wb0 >> sh;
                    let ub1 = wb1 >> sh;
                    let ub2 = wb2 >> sh;
                    let ub3 = wb3 >> sh;
                    db0 = dot4_codes_f32(
                        ub0 & 3u32,
                        (ub0 >> 2u32) & 3u32,
                        (ub0 >> 4u32) & 3u32,
                        (ub0 >> 6u32) & 3u32,
                        xf0,
                        xf1,
                        xf2,
                        xf3,
                        db0,
                        native_u32_cast,
                    );
                    db1 = dot4_codes_f32(
                        ub1 & 3u32,
                        (ub1 >> 2u32) & 3u32,
                        (ub1 >> 4u32) & 3u32,
                        (ub1 >> 6u32) & 3u32,
                        xf0,
                        xf1,
                        xf2,
                        xf3,
                        db1,
                        native_u32_cast,
                    );
                    db2 = dot4_codes_f32(
                        ub2 & 3u32,
                        (ub2 >> 2u32) & 3u32,
                        (ub2 >> 4u32) & 3u32,
                        (ub2 >> 6u32) & 3u32,
                        xf0,
                        xf1,
                        xf2,
                        xf3,
                        db2,
                        native_u32_cast,
                    );
                    db3 = dot4_codes_f32(
                        ub3 & 3u32,
                        (ub3 >> 2u32) & 3u32,
                        (ub3 >> 4u32) & 3u32,
                        (ub3 >> 6u32) & 3u32,
                        xf0,
                        xf1,
                        xf2,
                        xf3,
                        db3,
                        native_u32_cast,
                    );
                }
            }
            let x_bias = 1.5f32 * sum_x;
            let spb = scales_base[rq * bpr + b_idx];
            acc0 = fma(unpack_ue5m3(spb), db0 - x_bias, acc0);
            acc1 = fma(unpack_ue5m3(spb >> 8u32), db1 - x_bias, acc1);
            acc2 = fma(unpack_ue5m3(spb >> 16u32), db2 - x_bias, acc2);
            acc3 = fma(unpack_ue5m3(spb >> 24u32), db3 - x_bias, acc3);

            let mut dr0 = 0.0f32;
            let mut dr1 = 0.0f32;
            let mut dr2 = 0.0f32;
            let mut dr3 = 0.0f32;

            #[unroll]
            for half in 0..2usize {
                let vr = plane_res[(rq * bpr + b_idx) * 2usize + half];
                let wr0 = vr.extract(0usize);
                let wr1 = vr.extract(1usize);
                let wr2 = vr.extract(2usize);
                let wr3 = vr.extract(3usize);
                let xb = b_idx * 8usize + half * 4usize;

                #[unroll]
                for k4 in 0..4usize {
                    let xv = x_rot[xb + k4];
                    let xf0 = xv.extract(0usize);
                    let xf1 = xv.extract(1usize);
                    let xf2 = xv.extract(2usize);
                    let xf3 = xv.extract(3usize);
                    let sh = (k4 * 8usize) as u32;

                    let ur0 = wr0 >> sh;
                    let ur1 = wr1 >> sh;
                    let ur2 = wr2 >> sh;
                    let ur3 = wr3 >> sh;
                    dr0 = dot4_codes_f32(
                        ur0 & 3u32,
                        (ur0 >> 2u32) & 3u32,
                        (ur0 >> 4u32) & 3u32,
                        (ur0 >> 6u32) & 3u32,
                        xf0,
                        xf1,
                        xf2,
                        xf3,
                        dr0,
                        native_u32_cast,
                    );
                    dr1 = dot4_codes_f32(
                        ur1 & 3u32,
                        (ur1 >> 2u32) & 3u32,
                        (ur1 >> 4u32) & 3u32,
                        (ur1 >> 6u32) & 3u32,
                        xf0,
                        xf1,
                        xf2,
                        xf3,
                        dr1,
                        native_u32_cast,
                    );
                    dr2 = dot4_codes_f32(
                        ur2 & 3u32,
                        (ur2 >> 2u32) & 3u32,
                        (ur2 >> 4u32) & 3u32,
                        (ur2 >> 6u32) & 3u32,
                        xf0,
                        xf1,
                        xf2,
                        xf3,
                        dr2,
                        native_u32_cast,
                    );
                    dr3 = dot4_codes_f32(
                        ur3 & 3u32,
                        (ur3 >> 2u32) & 3u32,
                        (ur3 >> 4u32) & 3u32,
                        (ur3 >> 6u32) & 3u32,
                        xf0,
                        xf1,
                        xf2,
                        xf3,
                        dr3,
                        native_u32_cast,
                    );
                }
            }
            let spr = scales_res[rq * bpr + b_idx];
            acc0 = fma(unpack_ue5m3(spr), dr0 - x_bias, acc0);
            acc1 = fma(unpack_ue5m3(spr >> 8u32), dr1 - x_bias, acc1);
            acc2 = fma(unpack_ue5m3(spr >> 16u32), dr2 - x_bias, acc2);
            acc3 = fma(unpack_ue5m3(spr >> 24u32), dr3 - x_bias, acc3);
            b_idx += stride;
        }
    }

    let r0 = plane_sum(acc0);
    let r1 = plane_sum(acc1);
    let r2 = plane_sum(acc2);
    let r3 = plane_sum(acc3);
    if UNIT_POS_PLANE == 0u32 && row0 < rows_u {
        out[row0] = r0;
        if row0 + 1usize < rows_u {
            out[row0 + 1usize] = r1;
        }
        if row0 + 2usize < rows_u {
            out[row0 + 2usize] = r2;
        }
        if row0 + 3usize < rows_u {
            out[row0 + 3usize] = r3;
        }
    }
}

#[allow(clippy::too_many_arguments)]
pub fn gemv_ures24(
    dev: &UmaDevice,
    plane_base: &GpuBuffer,
    scales_base: &GpuBuffer,
    plane_res: &GpuBuffer,
    scales_res: &GpuBuffer,
    x_rot: &GpuBuffer,
    out: &GpuBuffer,
    rows: usize,
    cols: usize,
) {
    let row_quads = rows.div_ceil(4);
    let (cube_dim, cubes_x, cubes_y) = rq_grid(dev, row_quads);
    unsafe {
        gemv_ures24_rowquad_kernel::launch_unchecked(
            &dev.client,
            CubeCount::Static(cubes_x, cubes_y, 1),
            CubeDim::new_1d(cube_dim),
            plane_base.as_vec4_arg(),
            scales_base.as_arg(),
            plane_res.as_vec4_arg(),
            scales_res.as_arg(),
            x_rot.as_vec4_arg(),
            out.as_arg(),
            rows as u32,
            cols as u32,
            cubes_x,
            dev.profile.backend_name == "metal-native",
        );
    }
    dev.record_launch();
}

pub fn gemv_ures24_draft(
    dev: &UmaDevice,
    plane_base: &GpuBuffer,
    scales_base: &GpuBuffer,
    x_rot: &GpuBuffer,
    out: &GpuBuffer,
    rows: usize,
    cols: usize,
) {
    gemv_u2_i8(dev, plane_base, scales_base, x_rot, out, rows, cols);
}

#[cube(launch_unchecked)]
#[allow(clippy::too_many_arguments)]
pub(super) fn gemv_ures24_q8_1_dp4a_kernel(
    plane_base: &[Vector<u32, Const<2>>],
    scales_base: &[u32],
    plane_res: &[Vector<u32, Const<2>>],
    scales_res: &[u32],
    x_qs: &[Vector<u32, Const<4>>],
    x_scales: &[f32],
    x_sums: &[i32],
    out: &mut [f32],
    rows: u32,
    cols: u32,
    cubes_x: u32,
) {
    let n_planes = CUBE_DIM_X / PLANE_DIM;
    let rp = ((CUBE_POS_Y * cubes_x + CUBE_POS_X) * n_planes + PLANE_POS) as usize;
    let rq = rp / 2usize;
    let sub = rp % 2usize;
    let row0 = rp * 2usize;
    let lane = UNIT_POS_PLANE as usize;
    let stride = PLANE_DIM as usize;
    let rows_u = rows as usize;
    let bpr = (cols as usize) / 32usize;

    let mut acc0 = 0.0f32;
    let mut acc1 = 0.0f32;

    if row0 < rows_u {
        let mut b_idx = lane;
        while b_idx < bpr {
            let base = (rq * bpr + b_idx) * 2usize;

            let mut dot_b0 = 0i32;
            let mut dot_b1 = 0i32;
            #[unroll]
            for half in 0..2usize {
                let vb = plane_base[(base + half) * 2usize + sub];
                let wb0 = vb.extract(0usize);
                let wb1 = vb.extract(1usize);
                let xv = x_qs[b_idx * 2usize + half];
                #[unroll]
                for k4 in 0..4usize {
                    let xw = i32::reinterpret(xv.extract(k4));
                    let sh = (k4 * 8usize) as u32;
                    dot_b0 = dp4a(i32::reinterpret(spread_2bit_x4(wb0 >> sh)), xw, dot_b0);
                    dot_b1 = dp4a(i32::reinterpret(spread_2bit_x4(wb1 >> sh)), xw, dot_b1);
                }
            }

            let mut dot_r0 = 0i32;
            let mut dot_r1 = 0i32;
            #[unroll]
            for half in 0..2usize {
                let vr = plane_res[(base + half) * 2usize + sub];
                let wr0 = vr.extract(0usize);
                let wr1 = vr.extract(1usize);
                let xv = x_qs[b_idx * 2usize + half];
                #[unroll]
                for k4 in 0..4usize {
                    let xw = i32::reinterpret(xv.extract(k4));
                    let sh = (k4 * 8usize) as u32;
                    dot_r0 = dp4a(i32::reinterpret(spread_2bit_x4(wr0 >> sh)), xw, dot_r0);
                    dot_r1 = dp4a(i32::reinterpret(spread_2bit_x4(wr1 >> sh)), xw, dot_r1);
                }
            }

            let spb = scales_base[rq * bpr + b_idx];
            let spr = scales_res[rq * bpr + b_idx];
            let s_sh = (sub * 16usize) as u32;
            let sb0 = unpack_ue5m3(spb >> s_sh);
            let sb1 = unpack_ue5m3(spb >> (s_sh + 8u32));
            let sr0 = unpack_ue5m3(spr >> s_sh);
            let sr1 = unpack_ue5m3(spr >> (s_sh + 8u32));
            let xd = x_scales[b_idx];
            let x_bias = 1.5f32 * f32::cast_from(x_sums[b_idx]);
            acc0 += xd
                * (sb0 * (f32::cast_from(dot_b0) - x_bias)
                    + sr0 * (f32::cast_from(dot_r0) - x_bias));
            acc1 += xd
                * (sb1 * (f32::cast_from(dot_b1) - x_bias)
                    + sr1 * (f32::cast_from(dot_r1) - x_bias));
            b_idx += stride;
        }
    }

    let r0 = plane_sum(acc0);
    let r1 = plane_sum(acc1);
    if UNIT_POS_PLANE == 0u32 && row0 < rows_u {
        out[row0] = r0;
        if row0 + 1usize < rows_u {
            out[row0 + 1usize] = r1;
        }
    }
}

#[allow(clippy::too_many_arguments)]
pub fn gemv_ures24_q8_1_dp4a(
    dev: &UmaDevice,
    plane_base: &GpuBuffer,
    scales_base: &GpuBuffer,
    plane_res: &GpuBuffer,
    scales_res: &GpuBuffer,
    x_qs: &GpuBuffer,
    x_scales: &GpuBuffer,
    x_sums: &GpuBuffer,
    out: &GpuBuffer,
    rows: usize,
    cols: usize,
) {
    let row_pairs = rows.div_ceil(2);
    let (cube_dim, cubes_x, cubes_y) = rp_dp4a_grid(dev, row_pairs);
    unsafe {
        gemv_ures24_q8_1_dp4a_kernel::launch_unchecked(
            &dev.client,
            CubeCount::Static(cubes_x, cubes_y, 1),
            CubeDim::new_1d(cube_dim),
            plane_base.as_vec2_arg(),
            scales_base.as_arg(),
            plane_res.as_vec2_arg(),
            scales_res.as_arg(),
            x_qs.as_vec4_arg(),
            x_scales.as_arg(),
            x_sums.as_arg(),
            out.as_arg(),
            rows as u32,
            cols as u32,
            cubes_x,
        );
    }
    dev.record_launch();
}

// ============================================================================
// 5. U_PROG45 (5.25 bpw) & U_PROG46 (6.25 bpw) — Row-Quad vec4<u32> GEMV
// ============================================================================

#[cube(launch_unchecked)]
#[allow(clippy::too_many_arguments)]
pub(super) fn gemv_uprog45_rowquad_kernel(
    plane_b4: &[Vector<u32, Const<4>>],
    plane_b1: &[Vector<u32, Const<4>>],
    scales: &[u32],
    x_rot: &[Vector<f32, Const<4>>],
    out: &mut [f32],
    rows: u32,
    cols: u32,
    cubes_x: u32,
    #[comptime] prefix_4bit: bool,
    #[comptime] native_u32_cast: bool,
) {
    let n_planes = CUBE_DIM_X / PLANE_DIM;
    let rq = ((CUBE_POS_Y * cubes_x + CUBE_POS_X) * n_planes + PLANE_POS) as usize;
    let row0 = rq * 4usize;
    let lane = UNIT_POS_PLANE as usize;
    let stride = PLANE_DIM as usize;
    let rows_u = rows as usize;
    let bpr = (cols as usize) / 32usize;

    let mut acc0 = 0.0f32;
    let mut acc1 = 0.0f32;
    let mut acc2 = 0.0f32;
    let mut acc3 = 0.0f32;

    if row0 < rows_u {
        let mut b_idx = lane;
        while b_idx < bpr {
            let sp = scales[rq * bpr + b_idx];
            let s0 = unpack_ue5m3(sp);
            let s1 = unpack_ue5m3(sp >> 8u32);
            let s2 = unpack_ue5m3(sp >> 16u32);
            let s3 = unpack_ue5m3(sp >> 24u32);

            let v1 = plane_b1[rq * bpr + b_idx];
            let m0 = v1.extract(0usize);
            let m1 = v1.extract(1usize);
            let m2 = v1.extract(2usize);
            let m3 = v1.extract(3usize);

            let mut d0 = 0.0f32;
            let mut d1 = 0.0f32;
            let mut d2 = 0.0f32;
            let mut d3 = 0.0f32;
            let mut sum_x = 0.0f32;

            #[unroll]
            for chunk in 0..4usize {
                let v4 = plane_b4[(rq * bpr + b_idx) * 4usize + chunk];
                let w0 = v4.extract(0usize);
                let w1 = v4.extract(1usize);
                let w2 = v4.extract(2usize);
                let w3 = v4.extract(3usize);
                let xb = b_idx * 8usize + chunk * 2usize;

                #[unroll]
                for half_c in 0..2usize {
                    let xv = x_rot[xb + half_c];
                    let xf0 = xv.extract(0usize);
                    let xf1 = xv.extract(1usize);
                    let xf2 = xv.extract(2usize);
                    let xf3 = xv.extract(3usize);
                    sum_x += xf0 + xf1 + xf2 + xf3;
                    let sh4 = (half_c * 16usize) as u32;
                    let sh1 = (chunk * 8usize + half_c * 4usize) as u32;

                    let n0 = w0 >> sh4;
                    let n1 = w1 >> sh4;
                    let n2 = w2 >> sh4;
                    let n3 = w3 >> sh4;
                    if comptime!(prefix_4bit) {
                        d0 = dot4_codes_f32(
                            n0 & 15u32,
                            (n0 >> 4u32) & 15u32,
                            (n0 >> 8u32) & 15u32,
                            (n0 >> 12u32) & 15u32,
                            xf0,
                            xf1,
                            xf2,
                            xf3,
                            d0,
                            native_u32_cast,
                        );
                        d1 = dot4_codes_f32(
                            n1 & 15u32,
                            (n1 >> 4u32) & 15u32,
                            (n1 >> 8u32) & 15u32,
                            (n1 >> 12u32) & 15u32,
                            xf0,
                            xf1,
                            xf2,
                            xf3,
                            d1,
                            native_u32_cast,
                        );
                        d2 = dot4_codes_f32(
                            n2 & 15u32,
                            (n2 >> 4u32) & 15u32,
                            (n2 >> 8u32) & 15u32,
                            (n2 >> 12u32) & 15u32,
                            xf0,
                            xf1,
                            xf2,
                            xf3,
                            d2,
                            native_u32_cast,
                        );
                        d3 = dot4_codes_f32(
                            n3 & 15u32,
                            (n3 >> 4u32) & 15u32,
                            (n3 >> 8u32) & 15u32,
                            (n3 >> 12u32) & 15u32,
                            xf0,
                            xf1,
                            xf2,
                            xf3,
                            d3,
                            native_u32_cast,
                        );
                    } else {
                        let l0 = m0 >> sh1;
                        let l1 = m1 >> sh1;
                        let l2 = m2 >> sh1;
                        let l3 = m3 >> sh1;
                        d0 = dot4_codes_f32(
                            ((n0 & 15u32) << 1u32) | (l0 & 1u32),
                            (((n0 >> 4u32) & 15u32) << 1u32) | ((l0 >> 1u32) & 1u32),
                            (((n0 >> 8u32) & 15u32) << 1u32) | ((l0 >> 2u32) & 1u32),
                            (((n0 >> 12u32) & 15u32) << 1u32) | ((l0 >> 3u32) & 1u32),
                            xf0,
                            xf1,
                            xf2,
                            xf3,
                            d0,
                            native_u32_cast,
                        );
                        d1 = dot4_codes_f32(
                            ((n1 & 15u32) << 1u32) | (l1 & 1u32),
                            (((n1 >> 4u32) & 15u32) << 1u32) | ((l1 >> 1u32) & 1u32),
                            (((n1 >> 8u32) & 15u32) << 1u32) | ((l1 >> 2u32) & 1u32),
                            (((n1 >> 12u32) & 15u32) << 1u32) | ((l1 >> 3u32) & 1u32),
                            xf0,
                            xf1,
                            xf2,
                            xf3,
                            d1,
                            native_u32_cast,
                        );
                        d2 = dot4_codes_f32(
                            ((n2 & 15u32) << 1u32) | (l2 & 1u32),
                            (((n2 >> 4u32) & 15u32) << 1u32) | ((l2 >> 1u32) & 1u32),
                            (((n2 >> 8u32) & 15u32) << 1u32) | ((l2 >> 2u32) & 1u32),
                            (((n2 >> 12u32) & 15u32) << 1u32) | ((l2 >> 3u32) & 1u32),
                            xf0,
                            xf1,
                            xf2,
                            xf3,
                            d2,
                            native_u32_cast,
                        );
                        d3 = dot4_codes_f32(
                            ((n3 & 15u32) << 1u32) | (l3 & 1u32),
                            (((n3 >> 4u32) & 15u32) << 1u32) | ((l3 >> 1u32) & 1u32),
                            (((n3 >> 8u32) & 15u32) << 1u32) | ((l3 >> 2u32) & 1u32),
                            (((n3 >> 12u32) & 15u32) << 1u32) | ((l3 >> 3u32) & 1u32),
                            xf0,
                            xf1,
                            xf2,
                            xf3,
                            d3,
                            native_u32_cast,
                        );
                    }
                }
            }
            if comptime!(prefix_4bit) {
                let x_bias = 15.0f32 * sum_x;
                acc0 = fma(s0, 2.0f32 * d0 - x_bias, acc0);
                acc1 = fma(s1, 2.0f32 * d1 - x_bias, acc1);
                acc2 = fma(s2, 2.0f32 * d2 - x_bias, acc2);
                acc3 = fma(s3, 2.0f32 * d3 - x_bias, acc3);
            } else {
                let x_bias = 15.5f32 * sum_x;
                acc0 = fma(s0, d0 - x_bias, acc0);
                acc1 = fma(s1, d1 - x_bias, acc1);
                acc2 = fma(s2, d2 - x_bias, acc2);
                acc3 = fma(s3, d3 - x_bias, acc3);
            }
            b_idx += stride;
        }
    }

    let r0 = plane_sum(acc0);
    let r1 = plane_sum(acc1);
    let r2 = plane_sum(acc2);
    let r3 = plane_sum(acc3);
    if UNIT_POS_PLANE == 0u32 && row0 < rows_u {
        out[row0] = r0;
        if row0 + 1usize < rows_u {
            out[row0 + 1usize] = r1;
        }
        if row0 + 2usize < rows_u {
            out[row0 + 2usize] = r2;
        }
        if row0 + 3usize < rows_u {
            out[row0 + 3usize] = r3;
        }
    }
}

#[cube(launch_unchecked)]
#[allow(clippy::too_many_arguments)]
pub(super) fn gemv_uprog45_q8_1_dp4a_kernel(
    plane_b4: &[Vector<u32, Const<2>>],
    plane_b1: &[Vector<u32, Const<2>>],
    scales: &[u32],
    x_qs: &[Vector<u32, Const<4>>],
    x_scales: &[f32],
    x_sums: &[i32],
    out: &mut [f32],
    rows: u32,
    cols: u32,
    cubes_x: u32,
    #[comptime] prefix_4bit: bool,
) {
    let n_planes = CUBE_DIM_X / PLANE_DIM;
    let rp = ((CUBE_POS_Y * cubes_x + CUBE_POS_X) * n_planes + PLANE_POS) as usize;
    let rq = rp / 2usize;
    let sub = rp % 2usize;
    let row0 = rp * 2usize;
    let lane = UNIT_POS_PLANE as usize;
    let stride = PLANE_DIM as usize;
    let rows_u = rows as usize;
    let bpr = (cols as usize) / 32usize;

    let mut acc0 = 0.0f32;
    let mut acc1 = 0.0f32;

    if row0 < rows_u {
        let mut b_idx = lane;
        while b_idx < bpr {
            let base = rq * bpr + b_idx;

            let mut dot_hi0 = 0i32;
            let mut dot_hi1 = 0i32;
            #[unroll]
            for half in 0..2usize {
                let xv = x_qs[b_idx * 2usize + half];
                #[unroll]
                for c_sub in 0..2usize {
                    let chunk = half * 2usize + c_sub;
                    let v4 = plane_b4[(base * 4usize + chunk) * 2usize + sub];
                    let w0 = v4.extract(0usize);
                    let w1 = v4.extract(1usize);
                    #[unroll]
                    for half_c in 0..2usize {
                        let xw = i32::reinterpret(xv.extract(c_sub * 2usize + half_c));
                        let sh4 = (half_c * 16usize) as u32;
                        dot_hi0 = dp4a(i32::reinterpret(spread_4bit_x4(w0 >> sh4)), xw, dot_hi0);
                        dot_hi1 = dp4a(i32::reinterpret(spread_4bit_x4(w1 >> sh4)), xw, dot_hi1);
                    }
                }
            }

            if comptime!(prefix_4bit) {
                let sp = scales[base];
                let s_sh = (sub * 16usize) as u32;
                let s0 = unpack_ue5m3(sp >> s_sh);
                let s1 = unpack_ue5m3(sp >> (s_sh + 8u32));
                let xd = x_scales[b_idx];
                let x_bias = 15.0f32 * f32::cast_from(x_sums[b_idx]);
                acc0 = fma(s0 * xd, 2.0f32 * f32::cast_from(dot_hi0) - x_bias, acc0);
                acc1 = fma(s1 * xd, 2.0f32 * f32::cast_from(dot_hi1) - x_bias, acc1);
            } else {
                let mut dot_lo0 = 0i32;
                let mut dot_lo1 = 0i32;
                let v1 = plane_b1[base * 2usize + sub];
                let m0 = v1.extract(0usize);
                let m1 = v1.extract(1usize);
                #[unroll]
                for half in 0..2usize {
                    let xv = x_qs[b_idx * 2usize + half];
                    let half_bit_base = half * 16usize;
                    #[unroll]
                    for k4 in 0..4usize {
                        let xw = i32::reinterpret(xv.extract(k4));
                        let sh1 = (half_bit_base + k4 * 4usize) as u32;
                        dot_lo0 = dp4a(i32::reinterpret(spread_1bit_x4(m0 >> sh1)), xw, dot_lo0);
                        dot_lo1 = dp4a(i32::reinterpret(spread_1bit_x4(m1 >> sh1)), xw, dot_lo1);
                    }
                }
                let dot0 = (dot_hi0 << 1i32) + dot_lo0;
                let dot1 = (dot_hi1 << 1i32) + dot_lo1;
                let sp = scales[base];
                let s_sh = (sub * 16usize) as u32;
                let s0 = unpack_ue5m3(sp >> s_sh);
                let s1 = unpack_ue5m3(sp >> (s_sh + 8u32));
                let xd = x_scales[b_idx];
                let x_bias = 15.5f32 * f32::cast_from(x_sums[b_idx]);
                acc0 = fma(s0 * xd, f32::cast_from(dot0) - x_bias, acc0);
                acc1 = fma(s1 * xd, f32::cast_from(dot1) - x_bias, acc1);
            }
            b_idx += stride;
        }
    }

    let r0 = plane_sum(acc0);
    let r1 = plane_sum(acc1);
    if UNIT_POS_PLANE == 0u32 && row0 < rows_u {
        out[row0] = r0;
        if row0 + 1usize < rows_u {
            out[row0 + 1usize] = r1;
        }
    }
}

#[allow(clippy::too_many_arguments)]
pub fn gemv_uprog45(
    dev: &UmaDevice,
    plane_b4: &GpuBuffer,
    plane_b1: &GpuBuffer,
    scales: &GpuBuffer,
    x_rot: &GpuBuffer,
    out: &GpuBuffer,
    rows: usize,
    cols: usize,
    prefix_4bit: bool,
) {
    let row_quads = rows.div_ceil(4);
    let (cube_dim, cubes_x, cubes_y) = rq_grid(dev, row_quads);
    unsafe {
        gemv_uprog45_rowquad_kernel::launch_unchecked(
            &dev.client,
            CubeCount::Static(cubes_x, cubes_y, 1),
            CubeDim::new_1d(cube_dim),
            plane_b4.as_vec4_arg(),
            plane_b1.as_vec4_arg(),
            scales.as_arg(),
            x_rot.as_vec4_arg(),
            out.as_arg(),
            rows as u32,
            cols as u32,
            cubes_x,
            prefix_4bit,
            dev.profile.backend_name == "metal-native",
        );
    }
    dev.record_launch();
}

/// Multi-wave-per-row-pair `U_PROG45` `dp4a + Q8_1_BlockSum` GEMV for small-row/wide-col matrices.
#[cube(launch_unchecked)]
#[allow(clippy::too_many_arguments)]
pub(super) fn gemv_uprog45_q8_1_dp4a_mw_kernel(
    plane_b4: &[Vector<u32, Const<2>>],
    plane_b1: &[Vector<u32, Const<2>>],
    scales: &[u32],
    x_qs: &[Vector<u32, Const<4>>],
    x_scales: &[f32],
    x_sums: &[i32],
    out: &mut [f32],
    rows: u32,
    cols: u32,
    #[comptime] prefix_4bit: bool,
) {
    let n_planes = (CUBE_DIM_X / PLANE_DIM) as usize;
    let wave = PLANE_POS as usize;
    let rp = CUBE_POS_X as usize;
    let rq = rp / 2usize;
    let sub = rp % 2usize;
    let row0 = rp * 2usize;
    let lane = UNIT_POS_PLANE as usize;
    let pdim = PLANE_DIM as usize;
    let step = n_planes * pdim;
    let rows_u = rows as usize;
    let bpr = (cols as usize) / 32usize;

    let mut acc0 = 0.0f32;
    let mut acc1 = 0.0f32;

    if row0 < rows_u {
        let mut b_idx = wave * pdim + lane;
        while b_idx < bpr {
            let base = rq * bpr + b_idx;

            let mut dot_hi0 = 0i32;
            let mut dot_hi1 = 0i32;
            #[unroll]
            for half in 0..2usize {
                let xv = x_qs[b_idx * 2usize + half];
                #[unroll]
                for c_sub in 0..2usize {
                    let chunk = half * 2usize + c_sub;
                    let v4 = plane_b4[(base * 4usize + chunk) * 2usize + sub];
                    let w0 = v4.extract(0usize);
                    let w1 = v4.extract(1usize);
                    #[unroll]
                    for half_c in 0..2usize {
                        let xw = i32::reinterpret(xv.extract(c_sub * 2usize + half_c));
                        let sh4 = (half_c * 16usize) as u32;
                        dot_hi0 = dp4a(i32::reinterpret(spread_4bit_x4(w0 >> sh4)), xw, dot_hi0);
                        dot_hi1 = dp4a(i32::reinterpret(spread_4bit_x4(w1 >> sh4)), xw, dot_hi1);
                    }
                }
            }

            if comptime!(prefix_4bit) {
                let sp = scales[base];
                let s_sh = (sub * 16usize) as u32;
                let s0 = unpack_ue5m3(sp >> s_sh);
                let s1 = unpack_ue5m3(sp >> (s_sh + 8u32));
                let xd = x_scales[b_idx];
                let x_bias = 15.0f32 * f32::cast_from(x_sums[b_idx]);
                acc0 = fma(s0 * xd, 2.0f32 * f32::cast_from(dot_hi0) - x_bias, acc0);
                acc1 = fma(s1 * xd, 2.0f32 * f32::cast_from(dot_hi1) - x_bias, acc1);
            } else {
                let mut dot_lo0 = 0i32;
                let mut dot_lo1 = 0i32;
                let v1 = plane_b1[base * 2usize + sub];
                let m0 = v1.extract(0usize);
                let m1 = v1.extract(1usize);
                #[unroll]
                for half in 0..2usize {
                    let xv = x_qs[b_idx * 2usize + half];
                    let half_bit_base = half * 16usize;
                    #[unroll]
                    for k4 in 0..4usize {
                        let xw = i32::reinterpret(xv.extract(k4));
                        let sh1 = (half_bit_base + k4 * 4usize) as u32;
                        dot_lo0 = dp4a(i32::reinterpret(spread_1bit_x4(m0 >> sh1)), xw, dot_lo0);
                        dot_lo1 = dp4a(i32::reinterpret(spread_1bit_x4(m1 >> sh1)), xw, dot_lo1);
                    }
                }
                let dot0 = (dot_hi0 << 1i32) + dot_lo0;
                let dot1 = (dot_hi1 << 1i32) + dot_lo1;
                let sp = scales[base];
                let s_sh = (sub * 16usize) as u32;
                let s0 = unpack_ue5m3(sp >> s_sh);
                let s1 = unpack_ue5m3(sp >> (s_sh + 8u32));
                let xd = x_scales[b_idx];
                let x_bias = 15.5f32 * f32::cast_from(x_sums[b_idx]);
                acc0 = fma(s0 * xd, f32::cast_from(dot0) - x_bias, acc0);
                acc1 = fma(s1 * xd, f32::cast_from(dot1) - x_bias, acc1);
            }
            b_idx += step;
        }
    }

    let r0 = plane_sum(acc0);
    let r1 = plane_sum(acc1);
    let mut sh = Shared::<[f32]>::new_slice(16usize);
    if UNIT_POS_PLANE == 0u32 {
        sh[wave] = r0;
        sh[8usize + wave] = r1;
    }
    sync_cube();
    if UNIT_POS_X == 0u32 && row0 < rows_u {
        let mut s0 = 0.0f32;
        let mut s1 = 0.0f32;
        for w in 0..n_planes {
            s0 += sh[w];
            s1 += sh[8usize + w];
        }
        out[row0] = s0;
        if row0 + 1usize < rows_u {
            out[row0 + 1usize] = s1;
        }
    }
}

#[allow(clippy::too_many_arguments)]
pub(crate) fn gemv_uprog45_q8_1_dp4a_rp_only(
    dev: &UmaDevice,
    plane_b4: &GpuBuffer,
    plane_b1: &GpuBuffer,
    scales: &GpuBuffer,
    x_qs: &GpuBuffer,
    x_scales: &GpuBuffer,
    x_sums: &GpuBuffer,
    out: &GpuBuffer,
    rows: usize,
    cols: usize,
    prefix_4bit: bool,
) {
    let row_pairs = rows.div_ceil(2);
    let (cube_dim, cubes_x, cubes_y) = rp_dp4a_grid(dev, row_pairs);
    unsafe {
        gemv_uprog45_q8_1_dp4a_kernel::launch_unchecked(
            &dev.client,
            CubeCount::Static(cubes_x, cubes_y, 1),
            CubeDim::new_1d(cube_dim),
            plane_b4.as_vec2_arg(),
            plane_b1.as_vec2_arg(),
            scales.as_arg(),
            x_qs.as_vec4_arg(),
            x_scales.as_arg(),
            x_sums.as_arg(),
            out.as_arg(),
            rows as u32,
            cols as u32,
            cubes_x,
            prefix_4bit,
        );
    }
    dev.record_launch();
}

#[allow(clippy::too_many_arguments)]
pub fn gemv_uprog45_q8_1_dp4a(
    dev: &UmaDevice,
    plane_b4: &GpuBuffer,
    plane_b1: &GpuBuffer,
    scales: &GpuBuffer,
    x_qs: &GpuBuffer,
    x_scales: &GpuBuffer,
    x_sums: &GpuBuffer,
    out: &GpuBuffer,
    rows: usize,
    cols: usize,
    prefix_4bit: bool,
) {
    if dev.has_fixed_plane_dim(32) && rows <= 320 && cols >= 2048 && dev.cube_dim_1d(256) >= 256 {
        let row_pairs = rows.div_ceil(2);
        let cube_dim = if rows <= 128 { 256u32 } else { 128u32 };
        unsafe {
            gemv_uprog45_q8_1_dp4a_mw_kernel::launch_unchecked(
                &dev.client,
                CubeCount::Static(row_pairs as u32, 1, 1),
                CubeDim::new_1d(cube_dim),
                plane_b4.as_vec2_arg(),
                plane_b1.as_vec2_arg(),
                scales.as_arg(),
                x_qs.as_vec4_arg(),
                x_scales.as_arg(),
                x_sums.as_arg(),
                out.as_arg(),
                rows as u32,
                cols as u32,
                prefix_4bit,
            );
        }
        dev.record_launch();
        return;
    }
    gemv_uprog45_q8_1_dp4a_rp_only(
        dev,
        plane_b4,
        plane_b1,
        scales,
        x_qs,
        x_scales,
        x_sums,
        out,
        rows,
        cols,
        prefix_4bit,
    );
}

#[cube(launch_unchecked)]
#[allow(clippy::too_many_arguments)]
pub(super) fn gemv_uprog46_rowquad_kernel(
    plane_b4: &[Vector<u32, Const<4>>],
    plane_b2: &[Vector<u32, Const<4>>],
    scales: &[u32],
    x_rot: &[Vector<f32, Const<4>>],
    out: &mut [f32],
    rows: u32,
    cols: u32,
    cubes_x: u32,
    #[comptime] prefix_bits: u32,
    #[comptime] native_u32_cast: bool,
) {
    let n_planes = CUBE_DIM_X / PLANE_DIM;
    let rq = ((CUBE_POS_Y * cubes_x + CUBE_POS_X) * n_planes + PLANE_POS) as usize;
    let row0 = rq * 4usize;
    let lane = UNIT_POS_PLANE as usize;
    let stride = PLANE_DIM as usize;
    let rows_u = rows as usize;
    let bpr = (cols as usize) / 32usize;

    let mut acc0 = 0.0f32;
    let mut acc1 = 0.0f32;
    let mut acc2 = 0.0f32;
    let mut acc3 = 0.0f32;

    if row0 < rows_u {
        let mut b_idx = lane;
        while b_idx < bpr {
            let sp = scales[rq * bpr + b_idx];
            let s0 = unpack_ue5m3(sp);
            let s1 = unpack_ue5m3(sp >> 8u32);
            let s2 = unpack_ue5m3(sp >> 16u32);
            let s3 = unpack_ue5m3(sp >> 24u32);

            let mut d0 = 0.0f32;
            let mut d1 = 0.0f32;
            let mut d2 = 0.0f32;
            let mut d3 = 0.0f32;
            let mut sum_x = 0.0f32;

            #[unroll]
            for half in 0..2usize {
                let v2 = plane_b2[(rq * bpr + b_idx) * 2usize + half];
                let l0 = v2.extract(0usize);
                let l1 = v2.extract(1usize);
                let l2 = v2.extract(2usize);
                let l3 = v2.extract(3usize);

                #[unroll]
                for c_sub in 0..2usize {
                    let chunk = half * 2usize + c_sub;
                    let v4 = plane_b4[(rq * bpr + b_idx) * 4usize + chunk];
                    let w0 = v4.extract(0usize);
                    let w1 = v4.extract(1usize);
                    let w2 = v4.extract(2usize);
                    let w3 = v4.extract(3usize);
                    let xb = b_idx * 8usize + chunk * 2usize;

                    #[unroll]
                    for half_c in 0..2usize {
                        let xv = x_rot[xb + half_c];
                        let xf0 = xv.extract(0usize);
                        let xf1 = xv.extract(1usize);
                        let xf2 = xv.extract(2usize);
                        let xf3 = xv.extract(3usize);
                        sum_x += xf0 + xf1 + xf2 + xf3;
                        let sh4 = (half_c * 16usize) as u32;
                        let sh2 = ((c_sub * 2usize + half_c) * 8usize) as u32;

                        let n0 = w0 >> sh4;
                        let n1 = w1 >> sh4;
                        let n2 = w2 >> sh4;
                        let n3 = w3 >> sh4;
                        if comptime!(prefix_bits <= 4u32) {
                            d0 = dot4_codes_f32(
                                n0 & 15u32,
                                (n0 >> 4u32) & 15u32,
                                (n0 >> 8u32) & 15u32,
                                (n0 >> 12u32) & 15u32,
                                xf0,
                                xf1,
                                xf2,
                                xf3,
                                d0,
                                native_u32_cast,
                            );
                            d1 = dot4_codes_f32(
                                n1 & 15u32,
                                (n1 >> 4u32) & 15u32,
                                (n1 >> 8u32) & 15u32,
                                (n1 >> 12u32) & 15u32,
                                xf0,
                                xf1,
                                xf2,
                                xf3,
                                d1,
                                native_u32_cast,
                            );
                            d2 = dot4_codes_f32(
                                n2 & 15u32,
                                (n2 >> 4u32) & 15u32,
                                (n2 >> 8u32) & 15u32,
                                (n2 >> 12u32) & 15u32,
                                xf0,
                                xf1,
                                xf2,
                                xf3,
                                d2,
                                native_u32_cast,
                            );
                            d3 = dot4_codes_f32(
                                n3 & 15u32,
                                (n3 >> 4u32) & 15u32,
                                (n3 >> 8u32) & 15u32,
                                (n3 >> 12u32) & 15u32,
                                xf0,
                                xf1,
                                xf2,
                                xf3,
                                d3,
                                native_u32_cast,
                            );
                        } else if comptime!(prefix_bits == 5u32) {
                            let m0 = l0 >> sh2;
                            let m1 = l1 >> sh2;
                            let m2 = l2 >> sh2;
                            let m3 = l3 >> sh2;
                            d0 = dot4_codes_f32(
                                ((n0 & 15u32) << 1u32) | ((m0 >> 1u32) & 1u32),
                                (((n0 >> 4u32) & 15u32) << 1u32) | ((m0 >> 3u32) & 1u32),
                                (((n0 >> 8u32) & 15u32) << 1u32) | ((m0 >> 5u32) & 1u32),
                                (((n0 >> 12u32) & 15u32) << 1u32) | ((m0 >> 7u32) & 1u32),
                                xf0,
                                xf1,
                                xf2,
                                xf3,
                                d0,
                                native_u32_cast,
                            );
                            d1 = dot4_codes_f32(
                                ((n1 & 15u32) << 1u32) | ((m1 >> 1u32) & 1u32),
                                (((n1 >> 4u32) & 15u32) << 1u32) | ((m1 >> 3u32) & 1u32),
                                (((n1 >> 8u32) & 15u32) << 1u32) | ((m1 >> 5u32) & 1u32),
                                (((n1 >> 12u32) & 15u32) << 1u32) | ((m1 >> 7u32) & 1u32),
                                xf0,
                                xf1,
                                xf2,
                                xf3,
                                d1,
                                native_u32_cast,
                            );
                            d2 = dot4_codes_f32(
                                ((n2 & 15u32) << 1u32) | ((m2 >> 1u32) & 1u32),
                                (((n2 >> 4u32) & 15u32) << 1u32) | ((m2 >> 3u32) & 1u32),
                                (((n2 >> 8u32) & 15u32) << 1u32) | ((m2 >> 5u32) & 1u32),
                                (((n2 >> 12u32) & 15u32) << 1u32) | ((m2 >> 7u32) & 1u32),
                                xf0,
                                xf1,
                                xf2,
                                xf3,
                                d2,
                                native_u32_cast,
                            );
                            d3 = dot4_codes_f32(
                                ((n3 & 15u32) << 1u32) | ((m3 >> 1u32) & 1u32),
                                (((n3 >> 4u32) & 15u32) << 1u32) | ((m3 >> 3u32) & 1u32),
                                (((n3 >> 8u32) & 15u32) << 1u32) | ((m3 >> 5u32) & 1u32),
                                (((n3 >> 12u32) & 15u32) << 1u32) | ((m3 >> 7u32) & 1u32),
                                xf0,
                                xf1,
                                xf2,
                                xf3,
                                d3,
                                native_u32_cast,
                            );
                        } else {
                            let m0 = l0 >> sh2;
                            let m1 = l1 >> sh2;
                            let m2 = l2 >> sh2;
                            let m3 = l3 >> sh2;
                            d0 = dot4_codes_f32(
                                ((n0 & 15u32) << 2u32) | (m0 & 3u32),
                                (((n0 >> 4u32) & 15u32) << 2u32) | ((m0 >> 2u32) & 3u32),
                                (((n0 >> 8u32) & 15u32) << 2u32) | ((m0 >> 4u32) & 3u32),
                                (((n0 >> 12u32) & 15u32) << 2u32) | ((m0 >> 6u32) & 3u32),
                                xf0,
                                xf1,
                                xf2,
                                xf3,
                                d0,
                                native_u32_cast,
                            );
                            d1 = dot4_codes_f32(
                                ((n1 & 15u32) << 2u32) | (m1 & 3u32),
                                (((n1 >> 4u32) & 15u32) << 2u32) | ((m1 >> 2u32) & 3u32),
                                (((n1 >> 8u32) & 15u32) << 2u32) | ((m1 >> 4u32) & 3u32),
                                (((n1 >> 12u32) & 15u32) << 2u32) | ((m1 >> 6u32) & 3u32),
                                xf0,
                                xf1,
                                xf2,
                                xf3,
                                d1,
                                native_u32_cast,
                            );
                            d2 = dot4_codes_f32(
                                ((n2 & 15u32) << 2u32) | (m2 & 3u32),
                                (((n2 >> 4u32) & 15u32) << 2u32) | ((m2 >> 2u32) & 3u32),
                                (((n2 >> 8u32) & 15u32) << 2u32) | ((m2 >> 4u32) & 3u32),
                                (((n2 >> 12u32) & 15u32) << 2u32) | ((m2 >> 6u32) & 3u32),
                                xf0,
                                xf1,
                                xf2,
                                xf3,
                                d2,
                                native_u32_cast,
                            );
                            d3 = dot4_codes_f32(
                                ((n3 & 15u32) << 2u32) | (m3 & 3u32),
                                (((n3 >> 4u32) & 15u32) << 2u32) | ((m3 >> 2u32) & 3u32),
                                (((n3 >> 8u32) & 15u32) << 2u32) | ((m3 >> 4u32) & 3u32),
                                (((n3 >> 12u32) & 15u32) << 2u32) | ((m3 >> 6u32) & 3u32),
                                xf0,
                                xf1,
                                xf2,
                                xf3,
                                d3,
                                native_u32_cast,
                            );
                        }
                    }
                }
            }
            if comptime!(prefix_bits <= 4u32) {
                let x_bias = 30.0f32 * sum_x;
                acc0 = fma(s0, 4.0f32 * d0 - x_bias, acc0);
                acc1 = fma(s1, 4.0f32 * d1 - x_bias, acc1);
                acc2 = fma(s2, 4.0f32 * d2 - x_bias, acc2);
                acc3 = fma(s3, 4.0f32 * d3 - x_bias, acc3);
            } else if comptime!(prefix_bits == 5u32) {
                let x_bias = 31.0f32 * sum_x;
                acc0 = fma(s0, 2.0f32 * d0 - x_bias, acc0);
                acc1 = fma(s1, 2.0f32 * d1 - x_bias, acc1);
                acc2 = fma(s2, 2.0f32 * d2 - x_bias, acc2);
                acc3 = fma(s3, 2.0f32 * d3 - x_bias, acc3);
            } else {
                let x_bias = 31.5f32 * sum_x;
                acc0 = fma(s0, d0 - x_bias, acc0);
                acc1 = fma(s1, d1 - x_bias, acc1);
                acc2 = fma(s2, d2 - x_bias, acc2);
                acc3 = fma(s3, d3 - x_bias, acc3);
            }
            b_idx += stride;
        }
    }

    let r0 = plane_sum(acc0);
    let r1 = plane_sum(acc1);
    let r2 = plane_sum(acc2);
    let r3 = plane_sum(acc3);
    if UNIT_POS_PLANE == 0u32 && row0 < rows_u {
        out[row0] = r0;
        if row0 + 1usize < rows_u {
            out[row0 + 1usize] = r1;
        }
        if row0 + 2usize < rows_u {
            out[row0 + 2usize] = r2;
        }
        if row0 + 3usize < rows_u {
            out[row0 + 3usize] = r3;
        }
    }
}

#[cube(launch_unchecked)]
#[allow(clippy::too_many_arguments)]
pub(super) fn gemv_uprog46_q8_1_dp4a_kernel(
    plane_b4: &[Vector<u32, Const<2>>],
    plane_b2: &[Vector<u32, Const<2>>],
    scales: &[u32],
    x_qs: &[Vector<u32, Const<4>>],
    x_scales: &[f32],
    x_sums: &[i32],
    out: &mut [f32],
    rows: u32,
    cols: u32,
    cubes_x: u32,
    #[comptime] prefix_bits: u32,
) {
    let n_planes = CUBE_DIM_X / PLANE_DIM;
    let rp = ((CUBE_POS_Y * cubes_x + CUBE_POS_X) * n_planes + PLANE_POS) as usize;
    let rq = rp / 2usize;
    let sub = rp % 2usize;
    let row0 = rp * 2usize;
    let lane = UNIT_POS_PLANE as usize;
    let stride = PLANE_DIM as usize;
    let rows_u = rows as usize;
    let bpr = (cols as usize) / 32usize;

    let mut acc0 = 0.0f32;
    let mut acc1 = 0.0f32;

    if row0 < rows_u {
        let mut b_idx = lane;
        while b_idx < bpr {
            let base = rq * bpr + b_idx;

            let mut dot_hi0 = 0i32;
            let mut dot_hi1 = 0i32;
            #[unroll]
            for half in 0..2usize {
                let xv = x_qs[b_idx * 2usize + half];
                #[unroll]
                for c_sub in 0..2usize {
                    let chunk = half * 2usize + c_sub;
                    let v4 = plane_b4[(base * 4usize + chunk) * 2usize + sub];
                    let w0 = v4.extract(0usize);
                    let w1 = v4.extract(1usize);
                    #[unroll]
                    for half_c in 0..2usize {
                        let xw = i32::reinterpret(xv.extract(c_sub * 2usize + half_c));
                        let sh4 = (half_c * 16usize) as u32;
                        dot_hi0 = dp4a(i32::reinterpret(spread_4bit_x4(w0 >> sh4)), xw, dot_hi0);
                        dot_hi1 = dp4a(i32::reinterpret(spread_4bit_x4(w1 >> sh4)), xw, dot_hi1);
                    }
                }
            }

            if comptime!(prefix_bits <= 4u32) {
                let sp = scales[base];
                let s_sh = (sub * 16usize) as u32;
                let s0 = unpack_ue5m3(sp >> s_sh);
                let s1 = unpack_ue5m3(sp >> (s_sh + 8u32));
                let xd = x_scales[b_idx];
                let x_bias = 30.0f32 * f32::cast_from(x_sums[b_idx]);
                acc0 = fma(s0 * xd, 4.0f32 * f32::cast_from(dot_hi0) - x_bias, acc0);
                acc1 = fma(s1 * xd, 4.0f32 * f32::cast_from(dot_hi1) - x_bias, acc1);
            } else {
                let mut dot_lo0 = 0i32;
                let mut dot_lo1 = 0i32;
                #[unroll]
                for half in 0..2usize {
                    let v2 = plane_b2[(base * 2usize + half) * 2usize + sub];
                    let l0 = v2.extract(0usize);
                    let l1 = v2.extract(1usize);
                    let xv = x_qs[b_idx * 2usize + half];
                    #[unroll]
                    for k4 in 0..4usize {
                        let xw = i32::reinterpret(xv.extract(k4));
                        let sh2 = (k4 * 8usize) as u32;
                        if comptime!(prefix_bits == 5u32) {
                            dot_lo0 = dp4a(
                                i32::reinterpret(spread_2bit_x4((l0 >> sh2) & 0xAAu32) >> 1u32),
                                xw,
                                dot_lo0,
                            );
                            dot_lo1 = dp4a(
                                i32::reinterpret(spread_2bit_x4((l1 >> sh2) & 0xAAu32) >> 1u32),
                                xw,
                                dot_lo1,
                            );
                        } else {
                            dot_lo0 =
                                dp4a(i32::reinterpret(spread_2bit_x4(l0 >> sh2)), xw, dot_lo0);
                            dot_lo1 =
                                dp4a(i32::reinterpret(spread_2bit_x4(l1 >> sh2)), xw, dot_lo1);
                        }
                    }
                }
                let sp = scales[base];
                let s_sh = (sub * 16usize) as u32;
                let s0 = unpack_ue5m3(sp >> s_sh);
                let s1 = unpack_ue5m3(sp >> (s_sh + 8u32));
                let xd = x_scales[b_idx];
                let x_sum_f = f32::cast_from(x_sums[b_idx]);
                if comptime!(prefix_bits == 5u32) {
                    let dot0 = (dot_hi0 << 1i32) + dot_lo0;
                    let dot1 = (dot_hi1 << 1i32) + dot_lo1;
                    let x_bias = 31.0f32 * x_sum_f;
                    acc0 = fma(s0 * xd, 2.0f32 * f32::cast_from(dot0) - x_bias, acc0);
                    acc1 = fma(s1 * xd, 2.0f32 * f32::cast_from(dot1) - x_bias, acc1);
                } else {
                    let dot0 = (dot_hi0 << 2i32) + dot_lo0;
                    let dot1 = (dot_hi1 << 2i32) + dot_lo1;
                    let x_bias = 31.5f32 * x_sum_f;
                    acc0 = fma(s0 * xd, f32::cast_from(dot0) - x_bias, acc0);
                    acc1 = fma(s1 * xd, f32::cast_from(dot1) - x_bias, acc1);
                }
            }
            b_idx += stride;
        }
    }

    let r0 = plane_sum(acc0);
    let r1 = plane_sum(acc1);
    if UNIT_POS_PLANE == 0u32 && row0 < rows_u {
        out[row0] = r0;
        if row0 + 1usize < rows_u {
            out[row0 + 1usize] = r1;
        }
    }
}

#[allow(clippy::too_many_arguments)]
pub fn gemv_uprog46(
    dev: &UmaDevice,
    plane_b4: &GpuBuffer,
    plane_b2: &GpuBuffer,
    scales: &GpuBuffer,
    x_rot: &GpuBuffer,
    out: &GpuBuffer,
    rows: usize,
    cols: usize,
    prefix_bits: u8,
) {
    let row_quads = rows.div_ceil(4);
    let (cube_dim, cubes_x, cubes_y) = rq_grid(dev, row_quads);
    let pb = (prefix_bits as u32).clamp(4, 6);
    unsafe {
        gemv_uprog46_rowquad_kernel::launch_unchecked(
            &dev.client,
            CubeCount::Static(cubes_x, cubes_y, 1),
            CubeDim::new_1d(cube_dim),
            plane_b4.as_vec4_arg(),
            plane_b2.as_vec4_arg(),
            scales.as_arg(),
            x_rot.as_vec4_arg(),
            out.as_arg(),
            rows as u32,
            cols as u32,
            cubes_x,
            pb,
            dev.profile.backend_name == "metal-native",
        );
    }
    dev.record_launch();
}

#[cube]
pub(super) fn dot_uprog46_row_block_q8_1(
    plane_b4: &[Vector<u32, Const<2>>],
    plane_b2: &[Vector<u32, Const<2>>],
    scales: &[u32],
    x_qs: &[Vector<u32, Const<4>>],
    x_scales: &[f32],
    x_sums: &[i32],
    row: usize,
    bpr: usize,
    b_idx: usize,
    #[comptime] prefix_bits: u32,
) -> f32 {
    let rq = row / 4usize;
    let r_in_q = row & 3usize;
    let sub = r_in_q / 2usize;
    let in_pair = r_in_q % 2usize;
    let base = rq * bpr + b_idx;

    let mut dot_hi = 0i32;
    let mut dot_lo = 0i32;
    #[unroll]
    for half in 0..2usize {
        let xv = x_qs[b_idx * 2usize + half];
        #[unroll]
        for c_sub in 0..2usize {
            let chunk = half * 2usize + c_sub;
            let p4 = plane_b4[(base * 4usize + chunk) * 2usize + sub];
            let w = select(in_pair == 0usize, p4.extract(0usize), p4.extract(1usize));
            #[unroll]
            for half_c in 0..2usize {
                let xw = i32::reinterpret(xv.extract(c_sub * 2usize + half_c));
                let sh4 = (half_c * 16usize) as u32;
                dot_hi = dp4a(i32::reinterpret(spread_4bit_x4(w >> sh4)), xw, dot_hi);
            }
        }
        if comptime!(prefix_bits >= 6u32) {
            let p2 = plane_b2[(base * 2usize + half) * 2usize + sub];
            let lw = select(in_pair == 0usize, p2.extract(0usize), p2.extract(1usize));
            #[unroll]
            for k4 in 0..4usize {
                let xw = i32::reinterpret(xv.extract(k4));
                let sh2 = (k4 * 8usize) as u32;
                dot_lo = dp4a(i32::reinterpret(spread_2bit_x4(lw >> sh2)), xw, dot_lo);
            }
        }
    }
    if comptime!(prefix_bits == 5u32) {
        let p1 = plane_b2[base * 2usize + sub];
        let m = select(in_pair == 0usize, p1.extract(0usize), p1.extract(1usize));
        #[unroll]
        for half in 0..2usize {
            let xv = x_qs[b_idx * 2usize + half];
            let half_bit_base = half * 16usize;
            #[unroll]
            for k4 in 0..4usize {
                let xw = i32::reinterpret(xv.extract(k4));
                let sh1 = (half_bit_base + k4 * 4usize) as u32;
                dot_lo = dp4a(i32::reinterpret(spread_1bit_x4(m >> sh1)), xw, dot_lo);
            }
        }
    }
    let s = unpack_ue5m3(scales[base] >> ((r_in_q * 8usize) as u32));
    let xd = x_scales[b_idx];
    let x_sum_f = f32::cast_from(x_sums[b_idx]);
    if comptime!(prefix_bits == 5u32) {
        let dot = (dot_hi << 1i32) + dot_lo;
        s * xd * (f32::cast_from(dot) - 15.5f32 * x_sum_f)
    } else if comptime!(prefix_bits >= 6u32) {
        let dot = (dot_hi << 2i32) + dot_lo;
        s * xd * (f32::cast_from(dot) - 31.5f32 * x_sum_f)
    } else {
        s * xd * (4.0f32 * f32::cast_from(dot_hi) - 30.0f32 * x_sum_f)
    }
}

#[cube(launch_unchecked)]
#[allow(clippy::too_many_arguments)]
pub(super) fn gemv_uprog46_q8_1_hc_up_collapse_fwht_blocksum_b1_kernel(
    plane_b4: &[Vector<u32, Const<2>>],
    plane_b2: &[Vector<u32, Const<2>>],
    scales: &[u32],
    x_qs: &[Vector<u32, Const<4>>],
    x_scales: &[f32],
    x_sums: &[i32],
    xn: &[f32],
    out_f32: &mut [f32],
    out_q8_qs: &mut [u32],
    out_q8_scales: &mut [f32],
    out_fwht_qs: &mut [u32],
    out_fwht_scales: &mut [f32],
    out_fwht_sums: &mut [u32],
    hc: u32,
    h: u32,
    hc_lr: u32,
    #[comptime] prefix_bits: u32,
    #[comptime] write_f32: bool,
    #[comptime] write_q8_1: bool,
    #[comptime] write_fwht_q8: bool,
    #[comptime] write_fwht_sums: bool,
) {
    let blk32 = CUBE_POS_X as usize;
    let tid = UNIT_POS_X as usize;
    let lane = UNIT_POS_PLANE as usize;
    let h_u = h as usize;
    let hc_u = hc as usize;
    let bpr = (hc_lr as usize) / 32usize;
    let inv_hc = 1.0f32 / f32::cast_from(hc);

    let d_sub = tid / 8usize;
    let b_idx = tid % 8usize;
    let d = blk32 * 32usize + d_sub;
    let mut sh_cur = Shared::<[f32]>::new_slice(32usize);

    if d < h_u {
        let mut cur_acc = 0.0f32;
        for s in 0..hc_u {
            let row = s * h_u + d;
            let mut gate_part = 0.0f32;
            let mut k_blk = b_idx;
            while k_blk < bpr {
                gate_part += dot_uprog46_row_block_q8_1(
                    plane_b4,
                    plane_b2,
                    scales,
                    x_qs,
                    x_scales,
                    x_sums,
                    row,
                    bpr,
                    k_blk,
                    prefix_bits,
                );
                k_blk += 8usize;
            }
            gate_part += plane_shuffle_xor(gate_part, 4u32);
            gate_part += plane_shuffle_xor(gate_part, 2u32);
            gate_part += plane_shuffle_xor(gate_part, 1u32);
            if b_idx == 0usize {
                let sig = 1.0f32 / (1.0f32 + f32::exp(-gate_part));
                cur_acc = fma(xn[row], sig, cur_acc);
            }
        }
        if b_idx == 0usize {
            sh_cur[d_sub] = cur_acc * inv_hc;
        }
    }
    sync_cube();

    if PLANE_POS == 0u32 {
        let active = lane < 32usize;
        let idx = select(active, lane, 0usize);
        let d_out = blk32 * 32usize + idx;
        let in_bounds = active && d_out < h_u;
        let val = select(in_bounds, sh_cur[idx], 0.0f32);
        if comptime!(write_f32) && in_bounds {
            out_f32[d_out] = val;
        }
        let h_bpr = h_u / 32usize;
        if comptime!(write_q8_1) {
            crate::hyperconn::quantize_subblock32_q8_1_inner(
                val,
                in_bounds,
                idx,
                blk32,
                0usize,
                h_bpr,
                out_q8_qs,
                out_q8_scales,
                out_fwht_sums,
                false,
            );
        }
        if comptime!(write_fwht_q8) {
            let rot = crate::norm::shuffle_fwht32_lane(val, idx as u32);
            crate::hyperconn::quantize_subblock32_q8_1_inner(
                rot,
                in_bounds,
                idx,
                blk32,
                0usize,
                h_bpr,
                out_fwht_qs,
                out_fwht_scales,
                out_fwht_sums,
                write_fwht_sums,
            );
        }
    }
}

/// Fused Qwen4 HC up + sigmoid collapse (+ optional FWHT + `Q8_1_BlockSum`) for `UProg45`/`UProg46`.
#[allow(clippy::too_many_arguments)]
pub fn gemv_uprog46_q8_1_hc_up_collapse_fwht_blocksum_b1(
    dev: &UmaDevice,
    plane_b4: &GpuBuffer,
    plane_b2: &GpuBuffer,
    scales: &GpuBuffer,
    x_qs: &GpuBuffer,
    x_scales: &GpuBuffer,
    x_sums: &GpuBuffer,
    xn: &GpuBuffer,
    out_f32: Option<&GpuBuffer>,
    out_q8_1: Option<(&GpuBuffer, &GpuBuffer)>,
    out_fwht_q8: Option<(&GpuBuffer, &GpuBuffer, Option<&GpuBuffer>)>,
    hc: usize,
    h: usize,
    hc_lr: usize,
    prefix_bits: u8,
) {
    assert!(
        hc_lr.is_multiple_of(32) && h.is_multiple_of(32) && dev.plane_size_min >= 32,
        "gemv_uprog46_q8_1_hc_up_collapse_fwht_blocksum_b1 requires hc_lr%32==0, h%32==0, plane_size_min>=32"
    );
    let (write_f32, f32_buf) = match out_f32 {
        Some(b) => (true, b),
        None => (false, xn),
    };
    let (write_q8_1, q8_qs, q8_sc) = match out_q8_1 {
        Some((qs, sc)) => (true, qs, sc),
        None => (false, x_qs, x_scales),
    };
    let (write_fwht_q8, write_fwht_sums, f_qs, f_sc, f_sums) = match out_fwht_q8 {
        Some((qs, sc, Some(su))) => (true, true, qs, sc, su),
        Some((qs, sc, None)) => (true, false, qs, sc, x_sums),
        None => (false, false, x_qs, x_scales, x_sums),
    };
    unsafe {
        gemv_uprog46_q8_1_hc_up_collapse_fwht_blocksum_b1_kernel::launch_unchecked(
            &dev.client,
            CubeCount::Static(h.div_ceil(32) as u32, 1, 1),
            CubeDim::new_1d(256),
            plane_b4.as_vec2_arg(),
            plane_b2.as_vec2_arg(),
            scales.as_arg(),
            x_qs.as_vec4_arg(),
            x_scales.as_arg(),
            x_sums.as_arg(),
            xn.as_arg(),
            f32_buf.as_arg(),
            q8_qs.as_arg(),
            q8_sc.as_arg(),
            f_qs.as_arg(),
            f_sc.as_arg(),
            f_sums.as_arg(),
            hc as u32,
            h as u32,
            hc_lr as u32,
            (prefix_bits as u32).clamp(4, 6),
            write_f32,
            write_q8_1,
            write_fwht_q8,
            write_fwht_sums,
        );
    }
    dev.record_launch();
}

#[cube(launch_unchecked)]
#[allow(clippy::too_many_arguments)]
pub(super) fn gemv_uprog24_gate_up_swiglu_fwht_q8_1_blocksum_b1_kernel(
    g_hi: &[Vector<u32, Const<2>>],
    g_lo: &[Vector<u32, Const<2>>],
    g_sc: &[u32],
    u_hi: &[Vector<u32, Const<2>>],
    u_lo: &[Vector<u32, Const<2>>],
    u_sc: &[u32],
    x_qs: &[Vector<u32, Const<4>>],
    x_scales: &[f32],
    x_sums: &[i32],
    out_q8_qs: &mut [u32],
    out_q8_scales: &mut [f32],
    out_q8_sums: &mut [u32],
    rows: u32,
    cols: u32,
) {
    let blk32 = CUBE_POS_X as usize;
    let tid = UNIT_POS_X as usize;
    let lane = UNIT_POS_PLANE as usize;
    let rows_u = rows as usize;
    let bpr = (cols as usize) / 32usize;
    let d_sub = tid / 8usize;
    let b_idx = tid % 8usize;
    let row = blk32 * 32usize + d_sub;

    let mut sh_act = Shared::<[f32]>::new_slice(32usize);

    if row < rows_u {
        let rq = row / 4usize;
        let s_sh = ((row & 3usize) * 8usize) as u32;
        let mut g_acc = 0.0f32;
        let mut u_acc = 0.0f32;
        let mut k_blk = b_idx;
        while k_blk < bpr {
            let xv0 = x_qs[k_blk * 2usize];
            let xv1 = x_qs[k_blk * 2usize + 1usize];
            let xd = x_scales[k_blk];
            let x_bias = 7.5f32 * f32::cast_from(x_sums[k_blk]);

            let ghv = g_hi[row * bpr + k_blk];
            let glv = g_lo[row * bpr + k_blk];
            let uhv = u_hi[row * bpr + k_blk];
            let ulv = u_lo[row * bpr + k_blk];
            let mut g_hi_dot = 0i32;
            let mut g_lo_dot = 0i32;
            let mut u_hi_dot = 0i32;
            let mut u_lo_dot = 0i32;
            let gh0 = ghv.extract(0usize);
            let gl0 = glv.extract(0usize);
            let uh0 = uhv.extract(0usize);
            let ul0 = ulv.extract(0usize);
            #[unroll]
            for k4 in 0..4usize {
                let xw = i32::reinterpret(xv0.extract(k4));
                let sh = (k4 * 8usize) as u32;
                g_hi_dot = dp4a(i32::reinterpret(spread_2bit_x4(gh0 >> sh)), xw, g_hi_dot);
                g_lo_dot = dp4a(i32::reinterpret(spread_2bit_x4(gl0 >> sh)), xw, g_lo_dot);
                u_hi_dot = dp4a(i32::reinterpret(spread_2bit_x4(uh0 >> sh)), xw, u_hi_dot);
                u_lo_dot = dp4a(i32::reinterpret(spread_2bit_x4(ul0 >> sh)), xw, u_lo_dot);
            }
            let gh1 = ghv.extract(1usize);
            let gl1 = glv.extract(1usize);
            let uh1 = uhv.extract(1usize);
            let ul1 = ulv.extract(1usize);
            #[unroll]
            for k4 in 0..4usize {
                let xw = i32::reinterpret(xv1.extract(k4));
                let sh = (k4 * 8usize) as u32;
                g_hi_dot = dp4a(i32::reinterpret(spread_2bit_x4(gh1 >> sh)), xw, g_hi_dot);
                g_lo_dot = dp4a(i32::reinterpret(spread_2bit_x4(gl1 >> sh)), xw, g_lo_dot);
                u_hi_dot = dp4a(i32::reinterpret(spread_2bit_x4(uh1 >> sh)), xw, u_hi_dot);
                u_lo_dot = dp4a(i32::reinterpret(spread_2bit_x4(ul1 >> sh)), xw, u_lo_dot);
            }
            let gs = unpack_ue5m3(g_sc[rq * bpr + k_blk] >> s_sh);
            let us = unpack_ue5m3(u_sc[rq * bpr + k_blk] >> s_sh);
            g_acc = fma(
                gs * xd,
                f32::cast_from((g_hi_dot << 2i32) + g_lo_dot) - x_bias,
                g_acc,
            );
            u_acc = fma(
                us * xd,
                f32::cast_from((u_hi_dot << 2i32) + u_lo_dot) - x_bias,
                u_acc,
            );
            k_blk += 8usize;
        }
        g_acc += plane_shuffle_xor(g_acc, 4u32);
        g_acc += plane_shuffle_xor(g_acc, 2u32);
        g_acc += plane_shuffle_xor(g_acc, 1u32);
        u_acc += plane_shuffle_xor(u_acc, 4u32);
        u_acc += plane_shuffle_xor(u_acc, 2u32);
        u_acc += plane_shuffle_xor(u_acc, 1u32);
        if b_idx == 0usize {
            let silu_g = g_acc / (1.0f32 + f32::exp(-g_acc));
            sh_act[d_sub] = silu_g * u_acc;
        }
    }
    sync_cube();

    if PLANE_POS == 0u32 {
        let val = sh_act[lane];
        let rot = crate::norm::shuffle_fwht32_lane(val, lane as u32);
        crate::hyperconn::quantize_subblock32_q8_1_inner(
            rot,
            true,
            lane,
            blk32,
            0usize,
            rows_u / 32usize,
            out_q8_qs,
            out_q8_scales,
            out_q8_sums,
            true,
        );
    }
}

/// Fused `batch == 1` Wave32 `UProg24` `gate + up + SwiGLU + block-32 FWHT + Q8_1_BlockSum`.
#[allow(clippy::too_many_arguments)]
pub fn gemv_uprog24_gate_up_swiglu_fwht_q8_1_blocksum_b1(
    dev: &UmaDevice,
    g_hi: &GpuBuffer,
    g_lo: &GpuBuffer,
    g_sc: &GpuBuffer,
    u_hi: &GpuBuffer,
    u_lo: &GpuBuffer,
    u_sc: &GpuBuffer,
    x_qs: &GpuBuffer,
    x_scales: &GpuBuffer,
    x_sums: &GpuBuffer,
    out_q8_qs: &GpuBuffer,
    out_q8_scales: &GpuBuffer,
    out_q8_sums: &GpuBuffer,
    rows: usize,
    cols: usize,
) {
    assert!(
        rows.is_multiple_of(32) && cols.is_multiple_of(32) && dev.has_fixed_plane_dim(32),
        "gemv_uprog24_gate_up_swiglu_fwht_q8_1_blocksum_b1 requires rows%32==0, cols%32==0, Wave32"
    );
    unsafe {
        gemv_uprog24_gate_up_swiglu_fwht_q8_1_blocksum_b1_kernel::launch_unchecked(
            &dev.client,
            CubeCount::Static((rows / 32) as u32, 1, 1),
            CubeDim::new_1d(256),
            g_hi.as_vec2_arg(),
            g_lo.as_vec2_arg(),
            g_sc.as_arg(),
            u_hi.as_vec2_arg(),
            u_lo.as_vec2_arg(),
            u_sc.as_arg(),
            x_qs.as_vec4_arg(),
            x_scales.as_arg(),
            x_sums.as_arg(),
            out_q8_qs.as_arg(),
            out_q8_scales.as_arg(),
            out_q8_sums.as_arg(),
            rows as u32,
            cols as u32,
        );
    }
    dev.record_launch();
}

#[cube(launch_unchecked)]
#[allow(clippy::too_many_arguments)]
pub(super) fn gemv_uprog46_gate_up_swiglu_fwht_q8_1_blocksum_b1_kernel(
    g_b4: &[Vector<u32, Const<2>>],
    g_b2: &[Vector<u32, Const<2>>],
    g_sc: &[u32],
    u_b4: &[Vector<u32, Const<2>>],
    u_b2: &[Vector<u32, Const<2>>],
    u_sc: &[u32],
    x_qs: &[Vector<u32, Const<4>>],
    x_scales: &[f32],
    x_sums: &[i32],
    out_q8_qs: &mut [u32],
    out_q8_scales: &mut [f32],
    out_q8_sums: &mut [u32],
    rows: u32,
    cols: u32,
    #[comptime] prefix_bits: u32,
) {
    let blk32 = CUBE_POS_X as usize;
    let tid = UNIT_POS_X as usize;
    let lane = UNIT_POS_PLANE as usize;
    let rows_u = rows as usize;
    let bpr = (cols as usize) / 32usize;
    let d_sub = tid / 8usize;
    let b_idx = tid % 8usize;
    let row = blk32 * 32usize + d_sub;

    let mut sh_act = Shared::<[f32]>::new_slice(32usize);

    if row < rows_u {
        let mut g_acc = 0.0f32;
        let mut u_acc = 0.0f32;
        let mut k_blk = b_idx;
        while k_blk < bpr {
            g_acc += dot_uprog46_row_block_q8_1(
                g_b4,
                g_b2,
                g_sc,
                x_qs,
                x_scales,
                x_sums,
                row,
                bpr,
                k_blk,
                prefix_bits,
            );
            u_acc += dot_uprog46_row_block_q8_1(
                u_b4,
                u_b2,
                u_sc,
                x_qs,
                x_scales,
                x_sums,
                row,
                bpr,
                k_blk,
                prefix_bits,
            );
            k_blk += 8usize;
        }
        g_acc += plane_shuffle_xor(g_acc, 4u32);
        g_acc += plane_shuffle_xor(g_acc, 2u32);
        g_acc += plane_shuffle_xor(g_acc, 1u32);
        u_acc += plane_shuffle_xor(u_acc, 4u32);
        u_acc += plane_shuffle_xor(u_acc, 2u32);
        u_acc += plane_shuffle_xor(u_acc, 1u32);
        if b_idx == 0usize {
            let silu_g = g_acc / (1.0f32 + f32::exp(-g_acc));
            sh_act[d_sub] = silu_g * u_acc;
        }
    }
    sync_cube();

    if PLANE_POS == 0u32 {
        let val = sh_act[lane];
        let rot = crate::norm::shuffle_fwht32_lane(val, lane as u32);
        crate::hyperconn::quantize_subblock32_q8_1_inner(
            rot,
            true,
            lane,
            blk32,
            0usize,
            rows_u / 32usize,
            out_q8_qs,
            out_q8_scales,
            out_q8_sums,
            true,
        );
    }
}

/// Fused `batch == 1` Wave32 `UProg45`/`UProg46` `gate + up + SwiGLU + block-32 FWHT + Q8_1_BlockSum`.
#[allow(clippy::too_many_arguments)]
pub fn gemv_uprog46_gate_up_swiglu_fwht_q8_1_blocksum_b1(
    dev: &UmaDevice,
    g_b4: &GpuBuffer,
    g_b2: &GpuBuffer,
    g_sc: &GpuBuffer,
    u_b4: &GpuBuffer,
    u_b2: &GpuBuffer,
    u_sc: &GpuBuffer,
    x_qs: &GpuBuffer,
    x_scales: &GpuBuffer,
    x_sums: &GpuBuffer,
    out_q8_qs: &GpuBuffer,
    out_q8_scales: &GpuBuffer,
    out_q8_sums: &GpuBuffer,
    rows: usize,
    cols: usize,
    prefix_bits: u8,
) {
    assert!(
        rows.is_multiple_of(32) && cols.is_multiple_of(32) && dev.has_fixed_plane_dim(32),
        "gemv_uprog46_gate_up_swiglu_fwht_q8_1_blocksum_b1 requires rows%32==0, cols%32==0, Wave32"
    );
    unsafe {
        gemv_uprog46_gate_up_swiglu_fwht_q8_1_blocksum_b1_kernel::launch_unchecked(
            &dev.client,
            CubeCount::Static((rows / 32) as u32, 1, 1),
            CubeDim::new_1d(256),
            g_b4.as_vec2_arg(),
            g_b2.as_vec2_arg(),
            g_sc.as_arg(),
            u_b4.as_vec2_arg(),
            u_b2.as_vec2_arg(),
            u_sc.as_arg(),
            x_qs.as_vec4_arg(),
            x_scales.as_arg(),
            x_sums.as_arg(),
            out_q8_qs.as_arg(),
            out_q8_scales.as_arg(),
            out_q8_sums.as_arg(),
            rows as u32,
            cols as u32,
            (prefix_bits as u32).clamp(4, 6),
        );
    }
    dev.record_launch();
}

#[allow(clippy::too_many_arguments)]
pub fn gemv_uprog46_q8_1_dp4a(
    dev: &UmaDevice,
    plane_b4: &GpuBuffer,
    plane_b2: &GpuBuffer,
    scales: &GpuBuffer,
    x_qs: &GpuBuffer,
    x_scales: &GpuBuffer,
    x_sums: &GpuBuffer,
    out: &GpuBuffer,
    rows: usize,
    cols: usize,
    prefix_bits: u8,
) {
    let row_pairs = rows.div_ceil(2);
    let (cube_dim, cubes_x, cubes_y) = rp_dp4a_grid(dev, row_pairs);
    let pb = (prefix_bits as u32).clamp(4, 6);
    unsafe {
        gemv_uprog46_q8_1_dp4a_kernel::launch_unchecked(
            &dev.client,
            CubeCount::Static(cubes_x, cubes_y, 1),
            CubeDim::new_1d(cube_dim),
            plane_b4.as_vec2_arg(),
            plane_b2.as_vec2_arg(),
            scales.as_arg(),
            x_qs.as_vec4_arg(),
            x_scales.as_arg(),
            x_sums.as_arg(),
            out.as_arg(),
            rows as u32,
            cols as u32,
            cubes_x,
            pb,
        );
    }
    dev.record_launch();
}

// ============================================================================
// 6. U8_H (8.25 bpw) — Row-Quad vec4<u32> Direct Signed INT8 GEMV
// ============================================================================

#[cube(launch_unchecked)]
pub(super) fn gemv_u8_h_rowquad_kernel(
    qs: &[Vector<u32, Const<4>>],
    scales: &[u32],
    x_rot: &[Vector<f32, Const<4>>],
    out: &mut [f32],
    rows: u32,
    cols: u32,
    cubes_x: u32,
) {
    let n_planes = CUBE_DIM_X / PLANE_DIM;
    let rq = ((CUBE_POS_Y * cubes_x + CUBE_POS_X) * n_planes + PLANE_POS) as usize;
    let row0 = rq * 4usize;
    let lane = UNIT_POS_PLANE as usize;
    let stride = PLANE_DIM as usize;
    let rows_u = rows as usize;
    let bpr = (cols as usize) / 32usize;

    let mut acc0 = 0.0f32;
    let mut acc1 = 0.0f32;
    let mut acc2 = 0.0f32;
    let mut acc3 = 0.0f32;

    if row0 < rows_u {
        let mut b_idx = lane;
        while b_idx < bpr {
            let sp = scales[rq * bpr + b_idx];
            let s0 = unpack_ue5m3(sp);
            let s1 = unpack_ue5m3(sp >> 8u32);
            let s2 = unpack_ue5m3(sp >> 16u32);
            let s3 = unpack_ue5m3(sp >> 24u32);

            let mut d0 = 0.0f32;
            let mut d1 = 0.0f32;
            let mut d2 = 0.0f32;
            let mut d3 = 0.0f32;

            #[unroll]
            for chunk in 0..8usize {
                let vq = qs[(rq * bpr + b_idx) * 8usize + chunk];
                let w0 = vq.extract(0usize);
                let w1 = vq.extract(1usize);
                let w2 = vq.extract(2usize);
                let w3 = vq.extract(3usize);
                let xv = x_rot[b_idx * 8usize + chunk];
                let xf0 = xv.extract(0usize);
                let xf1 = xv.extract(1usize);
                let xf2 = xv.extract(2usize);
                let xf3 = xv.extract(3usize);

                d0 = fma(
                    f32::cast_from(i8_low_to_i32(w0 >> 24u32)),
                    xf3,
                    fma(
                        f32::cast_from(i8_low_to_i32(w0 >> 16u32)),
                        xf2,
                        fma(
                            f32::cast_from(i8_low_to_i32(w0 >> 8u32)),
                            xf1,
                            fma(f32::cast_from(i8_low_to_i32(w0)), xf0, d0),
                        ),
                    ),
                );
                d1 = fma(
                    f32::cast_from(i8_low_to_i32(w1 >> 24u32)),
                    xf3,
                    fma(
                        f32::cast_from(i8_low_to_i32(w1 >> 16u32)),
                        xf2,
                        fma(
                            f32::cast_from(i8_low_to_i32(w1 >> 8u32)),
                            xf1,
                            fma(f32::cast_from(i8_low_to_i32(w1)), xf0, d1),
                        ),
                    ),
                );
                d2 = fma(
                    f32::cast_from(i8_low_to_i32(w2 >> 24u32)),
                    xf3,
                    fma(
                        f32::cast_from(i8_low_to_i32(w2 >> 16u32)),
                        xf2,
                        fma(
                            f32::cast_from(i8_low_to_i32(w2 >> 8u32)),
                            xf1,
                            fma(f32::cast_from(i8_low_to_i32(w2)), xf0, d2),
                        ),
                    ),
                );
                d3 = fma(
                    f32::cast_from(i8_low_to_i32(w3 >> 24u32)),
                    xf3,
                    fma(
                        f32::cast_from(i8_low_to_i32(w3 >> 16u32)),
                        xf2,
                        fma(
                            f32::cast_from(i8_low_to_i32(w3 >> 8u32)),
                            xf1,
                            fma(f32::cast_from(i8_low_to_i32(w3)), xf0, d3),
                        ),
                    ),
                );
            }
            acc0 = fma(s0, d0, acc0);
            acc1 = fma(s1, d1, acc1);
            acc2 = fma(s2, d2, acc2);
            acc3 = fma(s3, d3, acc3);
            b_idx += stride;
        }
    }

    let r0 = plane_sum(acc0);
    let r1 = plane_sum(acc1);
    let r2 = plane_sum(acc2);
    let r3 = plane_sum(acc3);
    if UNIT_POS_PLANE == 0u32 && row0 < rows_u {
        out[row0] = r0;
        if row0 + 1usize < rows_u {
            out[row0 + 1usize] = r1;
        }
        if row0 + 2usize < rows_u {
            out[row0 + 2usize] = r2;
        }
        if row0 + 3usize < rows_u {
            out[row0 + 3usize] = r3;
        }
    }
}

#[cube(launch_unchecked)]
pub(super) fn gemv_u8_h_q8_1_dp4a_kernel(
    qs: &[Vector<u32, Const<2>>],
    scales: &[u32],
    x_qs: &[Vector<u32, Const<4>>],
    x_scales: &[f32],
    out: &mut [f32],
    rows: u32,
    cols: u32,
    cubes_x: u32,
) {
    let n_planes = CUBE_DIM_X / PLANE_DIM;
    let rp = ((CUBE_POS_Y * cubes_x + CUBE_POS_X) * n_planes + PLANE_POS) as usize;
    let rq = rp / 2usize;
    let sub = rp % 2usize;
    let row0 = rp * 2usize;
    let lane = UNIT_POS_PLANE as usize;
    let stride = PLANE_DIM as usize;
    let rows_u = rows as usize;
    let bpr = (cols as usize) / 32usize;

    let mut acc0 = 0.0f32;
    let mut acc1 = 0.0f32;

    if row0 < rows_u {
        let mut b_idx = lane;
        while b_idx < bpr {
            let base = (rq * bpr + b_idx) * 8usize;
            let mut dot0 = 0i32;
            let mut dot1 = 0i32;

            #[unroll]
            for half in 0..2usize {
                let xv = x_qs[b_idx * 2usize + half];
                #[unroll]
                for c4 in 0..4usize {
                    let chunk = half * 4usize + c4;
                    let vq = qs[(base + chunk) * 2usize + sub];
                    let xw = i32::reinterpret(xv.extract(c4));
                    dot0 = dp4a(i32::reinterpret(vq.extract(0usize)), xw, dot0);
                    dot1 = dp4a(i32::reinterpret(vq.extract(1usize)), xw, dot1);
                }
            }
            let sp = scales[rq * bpr + b_idx];
            let s_sh = (sub * 16usize) as u32;
            let s0 = unpack_ue5m3(sp >> s_sh);
            let s1 = unpack_ue5m3(sp >> (s_sh + 8u32));
            let xd = x_scales[b_idx];
            acc0 = fma(s0 * xd, f32::cast_from(dot0), acc0);
            acc1 = fma(s1 * xd, f32::cast_from(dot1), acc1);
            b_idx += stride;
        }
    }

    let r0 = plane_sum(acc0);
    let r1 = plane_sum(acc1);
    if UNIT_POS_PLANE == 0u32 && row0 < rows_u {
        out[row0] = r0;
        if row0 + 1usize < rows_u {
            out[row0 + 1usize] = r1;
        }
    }
}

pub fn gemv_u8_h(
    dev: &UmaDevice,
    qs: &GpuBuffer,
    scales: &GpuBuffer,
    x_rot: &GpuBuffer,
    out: &GpuBuffer,
    rows: usize,
    cols: usize,
) {
    let row_quads = rows.div_ceil(4);
    let (cube_dim, cubes_x, cubes_y) = rq_grid(dev, row_quads);
    unsafe {
        gemv_u8_h_rowquad_kernel::launch_unchecked(
            &dev.client,
            CubeCount::Static(cubes_x, cubes_y, 1),
            CubeDim::new_1d(cube_dim),
            qs.as_vec4_arg(),
            scales.as_arg(),
            x_rot.as_vec4_arg(),
            out.as_arg(),
            rows as u32,
            cols as u32,
            cubes_x,
        );
    }
    dev.record_launch();
}

#[allow(clippy::too_many_arguments)]
pub fn gemv_u8_h_q8_1_dp4a(
    dev: &UmaDevice,
    qs: &GpuBuffer,
    scales: &GpuBuffer,
    x_qs: &GpuBuffer,
    x_scales: &GpuBuffer,
    out: &GpuBuffer,
    rows: usize,
    cols: usize,
) {
    let row_pairs = rows.div_ceil(2);
    let (cube_dim, cubes_x, cubes_y) = rp_dp4a_grid(dev, row_pairs);
    unsafe {
        gemv_u8_h_q8_1_dp4a_kernel::launch_unchecked(
            &dev.client,
            CubeCount::Static(cubes_x, cubes_y, 1),
            CubeDim::new_1d(cube_dim),
            qs.as_vec2_arg(),
            scales.as_arg(),
            x_qs.as_vec4_arg(),
            x_scales.as_arg(),
            out.as_arg(),
            rows as u32,
            cols as u32,
            cubes_x,
        );
    }
    dev.record_launch();
}
