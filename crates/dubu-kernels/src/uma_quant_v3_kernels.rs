use cubecl::prelude::cmma::{self, MatrixIdent, MatrixLayout};
use cubecl::prelude::*;
use half::f16;

use crate::backend::{GpuBuffer, UmaDevice};
use crate::uma_quant_kernels::{
    rq_grid, spread_1bit_x4, spread_2bit_x4, spread_4bit_x4, unpack_bf16_hi, unpack_ue5m3,
};

// ============================================================================
// Branchless In-Register Decode Helpers (0 SMEM LUTs, 0 v_mul_lo_u32)
// ============================================================================

/// Lookup-free 3-op XOR-shift trellis decoder matching `dubu_core::decode_xsh_tcq_state` bit-for-bit.
#[cube]
pub(crate) fn decode_xsh_tcq_state_gpu(state16: u32) -> f32 {
    let mut z = (state16 & 0xFFFFu32) | ((state16 ^ 0xA55Au32) << 16u32);
    z = z ^ (z << 13u32);
    z = z ^ (z >> 17u32);
    z = z ^ (z << 5u32);
    let b0 = i32::cast_from(z & 0xFFu32);
    let b1 = i32::cast_from((z >> 8u32) & 0xFFu32);
    let b2 = i32::cast_from((z >> 16u32) & 0xFFu32);
    let b3 = i32::cast_from((z >> 24u32) & 0xFFu32);
    f32::cast_from(b0 + b1 + b2 + b3 - 510i32) * (1.0f32 / 147.80f32)
}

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
fn gemv_u2_i8_rowquad_kernel(
    plane_b2: &[Vector<u32, Const<4>>],
    scales: &[u32],
    x_rot: &[Vector<f32, Const<4>>],
    out: &mut [f32],
    rows: u32,
    cols: u32,
    cubes_x: u32,
    #[comptime] group64: bool,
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
                    d0 = fma(
                        f32::cast_from((u0 >> 6u32) & 3u32),
                        xf3,
                        fma(
                            f32::cast_from((u0 >> 4u32) & 3u32),
                            xf2,
                            fma(
                                f32::cast_from((u0 >> 2u32) & 3u32),
                                xf1,
                                fma(f32::cast_from(u0 & 3u32), xf0, d0),
                            ),
                        ),
                    );
                    d1 = fma(
                        f32::cast_from((u1 >> 6u32) & 3u32),
                        xf3,
                        fma(
                            f32::cast_from((u1 >> 4u32) & 3u32),
                            xf2,
                            fma(
                                f32::cast_from((u1 >> 2u32) & 3u32),
                                xf1,
                                fma(f32::cast_from(u1 & 3u32), xf0, d1),
                            ),
                        ),
                    );
                    d2 = fma(
                        f32::cast_from((u2 >> 6u32) & 3u32),
                        xf3,
                        fma(
                            f32::cast_from((u2 >> 4u32) & 3u32),
                            xf2,
                            fma(
                                f32::cast_from((u2 >> 2u32) & 3u32),
                                xf1,
                                fma(f32::cast_from(u2 & 3u32), xf0, d2),
                            ),
                        ),
                    );
                    d3 = fma(
                        f32::cast_from((u3 >> 6u32) & 3u32),
                        xf3,
                        fma(
                            f32::cast_from((u3 >> 4u32) & 3u32),
                            xf2,
                            fma(
                                f32::cast_from((u3 >> 2u32) & 3u32),
                                xf1,
                                fma(f32::cast_from(u3 & 3u32), xf0, d3),
                            ),
                        ),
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
fn gemv_u2_i8_q8_1_dp4a_kernel(
    plane_b2: &[Vector<u32, Const<4>>],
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

            let xd = x_scales[b_idx];
            let x_bias = 1.5f32 * f32::cast_from(x_sums[b_idx]);
            let xq0 = x_qs[b_idx * 2usize];
            let xq1 = x_qs[b_idx * 2usize + 1usize];

            let mut dot0 = 0i32;
            let mut dot1 = 0i32;
            let mut dot2 = 0i32;
            let mut dot3 = 0i32;

            #[unroll]
            for half in 0..2usize {
                let v = plane_b2[(rq * bpr + b_idx) * 2usize + half];
                let w0 = v.extract(0usize);
                let w1 = v.extract(1usize);
                let w2 = v.extract(2usize);
                let w3 = v.extract(3usize);
                let xv = if half == 0usize { xq0 } else { xq1 };

                #[unroll]
                for k4 in 0..4usize {
                    let xw = i32::reinterpret(xv.extract(k4));
                    let sh = (k4 * 8usize) as u32;
                    dot0 = dp4a(i32::reinterpret(spread_2bit_x4(w0 >> sh)), xw, dot0);
                    dot1 = dp4a(i32::reinterpret(spread_2bit_x4(w1 >> sh)), xw, dot1);
                    dot2 = dp4a(i32::reinterpret(spread_2bit_x4(w2 >> sh)), xw, dot2);
                    dot3 = dp4a(i32::reinterpret(spread_2bit_x4(w3 >> sh)), xw, dot3);
                }
            }

            acc0 = fma(s0 * xd, f32::cast_from(dot0) - x_bias, acc0);
            acc1 = fma(s1 * xd, f32::cast_from(dot1) - x_bias, acc1);
            acc2 = fma(s2 * xd, f32::cast_from(dot2) - x_bias, acc2);
            acc3 = fma(s3 * xd, f32::cast_from(dot3) - x_bias, acc3);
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
    let row_quads = rows.div_ceil(4);
    let (cube_dim, cubes_x, cubes_y) = rq_grid(dev, row_quads);
    unsafe {
        gemv_u2_i8_q8_1_dp4a_kernel::launch_unchecked(
            &dev.client,
            CubeCount::Static(cubes_x, cubes_y, 1),
            CubeDim::new_1d(cube_dim),
            plane_b2.as_vec4_arg(),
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
fn gemv_u3_sliced_rowquad_kernel(
    plane_b2: &[Vector<u32, Const<4>>],
    plane_b1: &[Vector<u32, Const<4>>],
    scales: &[u32],
    x_rot: &[Vector<f32, Const<4>>],
    out: &mut [f32],
    rows: u32,
    cols: u32,
    cubes_x: u32,
    #[comptime] prefix_2bit: bool,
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
                        d0 = fma(
                            f32::cast_from((u0 >> 6u32) & 3u32),
                            xf3,
                            fma(
                                f32::cast_from((u0 >> 4u32) & 3u32),
                                xf2,
                                fma(
                                    f32::cast_from((u0 >> 2u32) & 3u32),
                                    xf1,
                                    fma(f32::cast_from(u0 & 3u32), xf0, d0),
                                ),
                            ),
                        );
                        d1 = fma(
                            f32::cast_from((u1 >> 6u32) & 3u32),
                            xf3,
                            fma(
                                f32::cast_from((u1 >> 4u32) & 3u32),
                                xf2,
                                fma(
                                    f32::cast_from((u1 >> 2u32) & 3u32),
                                    xf1,
                                    fma(f32::cast_from(u1 & 3u32), xf0, d1),
                                ),
                            ),
                        );
                        d2 = fma(
                            f32::cast_from((u2 >> 6u32) & 3u32),
                            xf3,
                            fma(
                                f32::cast_from((u2 >> 4u32) & 3u32),
                                xf2,
                                fma(
                                    f32::cast_from((u2 >> 2u32) & 3u32),
                                    xf1,
                                    fma(f32::cast_from(u2 & 3u32), xf0, d2),
                                ),
                            ),
                        );
                        d3 = fma(
                            f32::cast_from((u3 >> 6u32) & 3u32),
                            xf3,
                            fma(
                                f32::cast_from((u3 >> 4u32) & 3u32),
                                xf2,
                                fma(
                                    f32::cast_from((u3 >> 2u32) & 3u32),
                                    xf1,
                                    fma(f32::cast_from(u3 & 3u32), xf0, d3),
                                ),
                            ),
                        );
                    } else {
                        let u0 = h0 >> sh2;
                        let l0 = m0 >> sh1;
                        let q00 = ((u0 & 3u32) << 1u32) | (l0 & 1u32);
                        let q01 = (((u0 >> 2u32) & 3u32) << 1u32) | ((l0 >> 1u32) & 1u32);
                        let q02 = (((u0 >> 4u32) & 3u32) << 1u32) | ((l0 >> 2u32) & 1u32);
                        let q03 = (((u0 >> 6u32) & 3u32) << 1u32) | ((l0 >> 3u32) & 1u32);
                        d0 = fma(
                            f32::cast_from(q03),
                            xf3,
                            fma(
                                f32::cast_from(q02),
                                xf2,
                                fma(f32::cast_from(q01), xf1, fma(f32::cast_from(q00), xf0, d0)),
                            ),
                        );

                        let u1 = h1 >> sh2;
                        let l1 = m1 >> sh1;
                        let q10 = ((u1 & 3u32) << 1u32) | (l1 & 1u32);
                        let q11 = (((u1 >> 2u32) & 3u32) << 1u32) | ((l1 >> 1u32) & 1u32);
                        let q12 = (((u1 >> 4u32) & 3u32) << 1u32) | ((l1 >> 2u32) & 1u32);
                        let q13 = (((u1 >> 6u32) & 3u32) << 1u32) | ((l1 >> 3u32) & 1u32);
                        d1 = fma(
                            f32::cast_from(q13),
                            xf3,
                            fma(
                                f32::cast_from(q12),
                                xf2,
                                fma(f32::cast_from(q11), xf1, fma(f32::cast_from(q10), xf0, d1)),
                            ),
                        );

                        let u2 = h2 >> sh2;
                        let l2 = m2 >> sh1;
                        let q20 = ((u2 & 3u32) << 1u32) | (l2 & 1u32);
                        let q21 = (((u2 >> 2u32) & 3u32) << 1u32) | ((l2 >> 1u32) & 1u32);
                        let q22 = (((u2 >> 4u32) & 3u32) << 1u32) | ((l2 >> 2u32) & 1u32);
                        let q23 = (((u2 >> 6u32) & 3u32) << 1u32) | ((l2 >> 3u32) & 1u32);
                        d2 = fma(
                            f32::cast_from(q23),
                            xf3,
                            fma(
                                f32::cast_from(q22),
                                xf2,
                                fma(f32::cast_from(q21), xf1, fma(f32::cast_from(q20), xf0, d2)),
                            ),
                        );

                        let u3 = h3 >> sh2;
                        let l3 = m3 >> sh1;
                        let q30 = ((u3 & 3u32) << 1u32) | (l3 & 1u32);
                        let q31 = (((u3 >> 2u32) & 3u32) << 1u32) | ((l3 >> 1u32) & 1u32);
                        let q32 = (((u3 >> 4u32) & 3u32) << 1u32) | ((l3 >> 2u32) & 1u32);
                        let q33 = (((u3 >> 6u32) & 3u32) << 1u32) | ((l3 >> 3u32) & 1u32);
                        d3 = fma(
                            f32::cast_from(q33),
                            xf3,
                            fma(
                                f32::cast_from(q32),
                                xf2,
                                fma(f32::cast_from(q31), xf1, fma(f32::cast_from(q30), xf0, d3)),
                            ),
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
fn gemv_u3_sliced_q8_1_dp4a_kernel(
    plane_b2: &[Vector<u32, Const<4>>],
    plane_b1: &[Vector<u32, Const<4>>],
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

            let xd = x_scales[b_idx];
            let x_sum_f = f32::cast_from(x_sums[b_idx]);
            let xq0 = x_qs[b_idx * 2usize];
            let xq1 = x_qs[b_idx * 2usize + 1usize];

            let v1 = plane_b1[rq * bpr + b_idx];
            let m0 = v1.extract(0usize);
            let m1 = v1.extract(1usize);
            let m2 = v1.extract(2usize);
            let m3 = v1.extract(3usize);

            let mut dot0 = 0i32;
            let mut dot1 = 0i32;
            let mut dot2 = 0i32;
            let mut dot3 = 0i32;

            #[unroll]
            for half in 0..2usize {
                let v2 = plane_b2[(rq * bpr + b_idx) * 2usize + half];
                let h0 = v2.extract(0usize);
                let h1 = v2.extract(1usize);
                let h2 = v2.extract(2usize);
                let h3 = v2.extract(3usize);
                let xv = if half == 0usize { xq0 } else { xq1 };
                let half_bit_base = half * 16usize;

                #[unroll]
                for k4 in 0..4usize {
                    let xw = i32::reinterpret(xv.extract(k4));
                    let sh2 = (k4 * 8usize) as u32;
                    let sh1 = (half_bit_base + k4 * 4usize) as u32;
                    if comptime!(prefix_2bit) {
                        dot0 = dp4a(i32::reinterpret(spread_2bit_x4(h0 >> sh2)), xw, dot0);
                        dot1 = dp4a(i32::reinterpret(spread_2bit_x4(h1 >> sh2)), xw, dot1);
                        dot2 = dp4a(i32::reinterpret(spread_2bit_x4(h2 >> sh2)), xw, dot2);
                        dot3 = dp4a(i32::reinterpret(spread_2bit_x4(h3 >> sh2)), xw, dot3);
                    } else {
                        let u0 = (spread_2bit_x4(h0 >> sh2) << 1u32) | spread_1bit_x4(m0 >> sh1);
                        let u1 = (spread_2bit_x4(h1 >> sh2) << 1u32) | spread_1bit_x4(m1 >> sh1);
                        let u2 = (spread_2bit_x4(h2 >> sh2) << 1u32) | spread_1bit_x4(m2 >> sh1);
                        let u3 = (spread_2bit_x4(h3 >> sh2) << 1u32) | spread_1bit_x4(m3 >> sh1);
                        dot0 = dp4a(i32::reinterpret(u0), xw, dot0);
                        dot1 = dp4a(i32::reinterpret(u1), xw, dot1);
                        dot2 = dp4a(i32::reinterpret(u2), xw, dot2);
                        dot3 = dp4a(i32::reinterpret(u3), xw, dot3);
                    }
                }
            }
            if comptime!(prefix_2bit) {
                let x_bias = 3.0f32 * x_sum_f;
                acc0 = fma(s0 * xd, 2.0f32 * f32::cast_from(dot0) - x_bias, acc0);
                acc1 = fma(s1 * xd, 2.0f32 * f32::cast_from(dot1) - x_bias, acc1);
                acc2 = fma(s2 * xd, 2.0f32 * f32::cast_from(dot2) - x_bias, acc2);
                acc3 = fma(s3 * xd, 2.0f32 * f32::cast_from(dot3) - x_bias, acc3);
            } else {
                let x_bias = 3.5f32 * x_sum_f;
                acc0 = fma(s0 * xd, f32::cast_from(dot0) - x_bias, acc0);
                acc1 = fma(s1 * xd, f32::cast_from(dot1) - x_bias, acc1);
                acc2 = fma(s2 * xd, f32::cast_from(dot2) - x_bias, acc2);
                acc3 = fma(s3 * xd, f32::cast_from(dot3) - x_bias, acc3);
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
    let row_quads = rows.div_ceil(4);
    let (cube_dim, cubes_x, cubes_y) = rq_grid(dev, row_quads);
    unsafe {
        gemv_u3_sliced_q8_1_dp4a_kernel::launch_unchecked(
            &dev.client,
            CubeCount::Static(cubes_x, cubes_y, 1),
            CubeDim::new_1d(cube_dim),
            plane_b2.as_vec4_arg(),
            plane_b1.as_vec4_arg(),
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

/// Portable Wave32/Wave64 sparse rotated BF16 residual adder (`16` entries/row = `64`/Row-Quad).
#[cube(launch_unchecked)]
fn uspq3_ldlq_outlier_add_kernel(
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
    let row = CUBE_POS_X as usize;
    let tok = CUBE_POS_Y as usize;
    let tid = UNIT_POS_X as usize;
    let mut sh = Shared::<[f32]>::new_slice(16usize);
    if tid < 16usize {
        sh[tid] = 0.0f32;
        if row < (rows as usize) && tok < (batch as usize) {
            let entry = outliers[row * 16usize + tid];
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
            sh[tid] = delta * xv;
        }
    }
    sync_cube();
    if row < (rows as usize) && tok < (batch as usize) && tid == 0usize {
        let mut tot = 0.0f32;
        #[unroll]
        for i in 0..16usize {
            tot += sh[i];
        }
        out[tok * (rows as usize) + row] += tot;
    }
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
    let wg = dev.profile.plane_dim.clamp(16, 64);
    unsafe {
        uspq3_ldlq_outlier_add_kernel::launch_unchecked(
            &dev.client,
            CubeCount::Static(rows as u32, 1, 1),
            CubeDim::new_1d(wg),
            outliers.as_arg(),
            x_rot.as_arg(),
            out.as_arg(),
            rows as u32,
            cols as u32,
            1u32,
            false,
            outliers.as_arg(),
            x_rot.as_arg(),
        );
    }
    dev.record_launch();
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
    let wg = dev.profile.plane_dim.clamp(16, 64);
    unsafe {
        uspq3_ldlq_outlier_add_kernel::launch_unchecked(
            &dev.client,
            CubeCount::Static(rows as u32, 1, 1),
            CubeDim::new_1d(wg),
            outliers.as_arg(),
            scales.as_arg(),
            out.as_arg(),
            rows as u32,
            cols as u32,
            1u32,
            true,
            x_qs.as_arg(),
            x_scales.as_arg(),
        );
    }
    dev.record_launch();
}

// ============================================================================
// 4. U_RES24 (4.50 bpw full & 2.25 bpw decoupled draft)
// ============================================================================

#[cube(launch_unchecked)]
#[allow(clippy::too_many_arguments)]
fn gemv_ures24_rowquad_kernel(
    plane_base: &[Vector<u32, Const<4>>],
    scales_base: &[u32],
    plane_res: &[Vector<u32, Const<4>>],
    scales_res: &[u32],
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
            let spb = scales_base[rq * bpr + b_idx];
            let spr = scales_res[rq * bpr + b_idx];
            let sb0 = unpack_ue5m3(spb);
            let sb1 = unpack_ue5m3(spb >> 8u32);
            let sb2 = unpack_ue5m3(spb >> 16u32);
            let sb3 = unpack_ue5m3(spb >> 24u32);
            let sr0 = unpack_ue5m3(spr);
            let sr1 = unpack_ue5m3(spr >> 8u32);
            let sr2 = unpack_ue5m3(spr >> 16u32);
            let sr3 = unpack_ue5m3(spr >> 24u32);

            let mut db0 = 0.0f32;
            let mut db1 = 0.0f32;
            let mut db2 = 0.0f32;
            let mut db3 = 0.0f32;
            let mut dr0 = 0.0f32;
            let mut dr1 = 0.0f32;
            let mut dr2 = 0.0f32;
            let mut dr3 = 0.0f32;
            let mut sum_x = 0.0f32;

            #[unroll]
            for half in 0..2usize {
                let vb = plane_base[(rq * bpr + b_idx) * 2usize + half];
                let vr = plane_res[(rq * bpr + b_idx) * 2usize + half];
                let wb0 = vb.extract(0usize);
                let wb1 = vb.extract(1usize);
                let wb2 = vb.extract(2usize);
                let wb3 = vb.extract(3usize);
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
                    sum_x += xf0 + xf1 + xf2 + xf3;
                    let sh = (k4 * 8usize) as u32;

                    let ub0 = wb0 >> sh;
                    let ub1 = wb1 >> sh;
                    let ub2 = wb2 >> sh;
                    let ub3 = wb3 >> sh;
                    db0 = fma(
                        f32::cast_from((ub0 >> 6u32) & 3u32),
                        xf3,
                        fma(
                            f32::cast_from((ub0 >> 4u32) & 3u32),
                            xf2,
                            fma(
                                f32::cast_from((ub0 >> 2u32) & 3u32),
                                xf1,
                                fma(f32::cast_from(ub0 & 3u32), xf0, db0),
                            ),
                        ),
                    );
                    db1 = fma(
                        f32::cast_from((ub1 >> 6u32) & 3u32),
                        xf3,
                        fma(
                            f32::cast_from((ub1 >> 4u32) & 3u32),
                            xf2,
                            fma(
                                f32::cast_from((ub1 >> 2u32) & 3u32),
                                xf1,
                                fma(f32::cast_from(ub1 & 3u32), xf0, db1),
                            ),
                        ),
                    );
                    db2 = fma(
                        f32::cast_from((ub2 >> 6u32) & 3u32),
                        xf3,
                        fma(
                            f32::cast_from((ub2 >> 4u32) & 3u32),
                            xf2,
                            fma(
                                f32::cast_from((ub2 >> 2u32) & 3u32),
                                xf1,
                                fma(f32::cast_from(ub2 & 3u32), xf0, db2),
                            ),
                        ),
                    );
                    db3 = fma(
                        f32::cast_from((ub3 >> 6u32) & 3u32),
                        xf3,
                        fma(
                            f32::cast_from((ub3 >> 4u32) & 3u32),
                            xf2,
                            fma(
                                f32::cast_from((ub3 >> 2u32) & 3u32),
                                xf1,
                                fma(f32::cast_from(ub3 & 3u32), xf0, db3),
                            ),
                        ),
                    );

                    let ur0 = wr0 >> sh;
                    let ur1 = wr1 >> sh;
                    let ur2 = wr2 >> sh;
                    let ur3 = wr3 >> sh;
                    dr0 = fma(
                        f32::cast_from((ur0 >> 6u32) & 3u32),
                        xf3,
                        fma(
                            f32::cast_from((ur0 >> 4u32) & 3u32),
                            xf2,
                            fma(
                                f32::cast_from((ur0 >> 2u32) & 3u32),
                                xf1,
                                fma(f32::cast_from(ur0 & 3u32), xf0, dr0),
                            ),
                        ),
                    );
                    dr1 = fma(
                        f32::cast_from((ur1 >> 6u32) & 3u32),
                        xf3,
                        fma(
                            f32::cast_from((ur1 >> 4u32) & 3u32),
                            xf2,
                            fma(
                                f32::cast_from((ur1 >> 2u32) & 3u32),
                                xf1,
                                fma(f32::cast_from(ur1 & 3u32), xf0, dr1),
                            ),
                        ),
                    );
                    dr2 = fma(
                        f32::cast_from((ur2 >> 6u32) & 3u32),
                        xf3,
                        fma(
                            f32::cast_from((ur2 >> 4u32) & 3u32),
                            xf2,
                            fma(
                                f32::cast_from((ur2 >> 2u32) & 3u32),
                                xf1,
                                fma(f32::cast_from(ur2 & 3u32), xf0, dr2),
                            ),
                        ),
                    );
                    dr3 = fma(
                        f32::cast_from((ur3 >> 6u32) & 3u32),
                        xf3,
                        fma(
                            f32::cast_from((ur3 >> 4u32) & 3u32),
                            xf2,
                            fma(
                                f32::cast_from((ur3 >> 2u32) & 3u32),
                                xf1,
                                fma(f32::cast_from(ur3 & 3u32), xf0, dr3),
                            ),
                        ),
                    );
                }
            }
            let x_bias = 1.5f32 * sum_x;
            acc0 += sb0 * (db0 - x_bias) + sr0 * (dr0 - x_bias);
            acc1 += sb1 * (db1 - x_bias) + sr1 * (dr1 - x_bias);
            acc2 += sb2 * (db2 - x_bias) + sr2 * (dr2 - x_bias);
            acc3 += sb3 * (db3 - x_bias) + sr3 * (dr3 - x_bias);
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

// ============================================================================
// 5. U_PROG45 (5.25 bpw) & U_PROG46 (6.25 bpw) — Row-Quad vec4<u32> GEMV
// ============================================================================

#[cube(launch_unchecked)]
#[allow(clippy::too_many_arguments)]
fn gemv_uprog45_rowquad_kernel(
    plane_b4: &[Vector<u32, Const<4>>],
    plane_b1: &[Vector<u32, Const<4>>],
    scales: &[u32],
    x_rot: &[Vector<f32, Const<4>>],
    out: &mut [f32],
    rows: u32,
    cols: u32,
    cubes_x: u32,
    #[comptime] prefix_4bit: bool,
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
                        d0 = fma(
                            f32::cast_from((n0 >> 12u32) & 15u32),
                            xf3,
                            fma(
                                f32::cast_from((n0 >> 8u32) & 15u32),
                                xf2,
                                fma(
                                    f32::cast_from((n0 >> 4u32) & 15u32),
                                    xf1,
                                    fma(f32::cast_from(n0 & 15u32), xf0, d0),
                                ),
                            ),
                        );
                        d1 = fma(
                            f32::cast_from((n1 >> 12u32) & 15u32),
                            xf3,
                            fma(
                                f32::cast_from((n1 >> 8u32) & 15u32),
                                xf2,
                                fma(
                                    f32::cast_from((n1 >> 4u32) & 15u32),
                                    xf1,
                                    fma(f32::cast_from(n1 & 15u32), xf0, d1),
                                ),
                            ),
                        );
                        d2 = fma(
                            f32::cast_from((n2 >> 12u32) & 15u32),
                            xf3,
                            fma(
                                f32::cast_from((n2 >> 8u32) & 15u32),
                                xf2,
                                fma(
                                    f32::cast_from((n2 >> 4u32) & 15u32),
                                    xf1,
                                    fma(f32::cast_from(n2 & 15u32), xf0, d2),
                                ),
                            ),
                        );
                        d3 = fma(
                            f32::cast_from((n3 >> 12u32) & 15u32),
                            xf3,
                            fma(
                                f32::cast_from((n3 >> 8u32) & 15u32),
                                xf2,
                                fma(
                                    f32::cast_from((n3 >> 4u32) & 15u32),
                                    xf1,
                                    fma(f32::cast_from(n3 & 15u32), xf0, d3),
                                ),
                            ),
                        );
                    } else {
                        let l0 = m0 >> sh1;
                        let q00 = ((n0 & 15u32) << 1u32) | (l0 & 1u32);
                        let q01 = (((n0 >> 4u32) & 15u32) << 1u32) | ((l0 >> 1u32) & 1u32);
                        let q02 = (((n0 >> 8u32) & 15u32) << 1u32) | ((l0 >> 2u32) & 1u32);
                        let q03 = (((n0 >> 12u32) & 15u32) << 1u32) | ((l0 >> 3u32) & 1u32);
                        d0 = fma(
                            f32::cast_from(q03),
                            xf3,
                            fma(
                                f32::cast_from(q02),
                                xf2,
                                fma(f32::cast_from(q01), xf1, fma(f32::cast_from(q00), xf0, d0)),
                            ),
                        );

                        let l1 = m1 >> sh1;
                        let q10 = ((n1 & 15u32) << 1u32) | (l1 & 1u32);
                        let q11 = (((n1 >> 4u32) & 15u32) << 1u32) | ((l1 >> 1u32) & 1u32);
                        let q12 = (((n1 >> 8u32) & 15u32) << 1u32) | ((l1 >> 2u32) & 1u32);
                        let q13 = (((n1 >> 12u32) & 15u32) << 1u32) | ((l1 >> 3u32) & 1u32);
                        d1 = fma(
                            f32::cast_from(q13),
                            xf3,
                            fma(
                                f32::cast_from(q12),
                                xf2,
                                fma(f32::cast_from(q11), xf1, fma(f32::cast_from(q10), xf0, d1)),
                            ),
                        );

                        let l2 = m2 >> sh1;
                        let q20 = ((n2 & 15u32) << 1u32) | (l2 & 1u32);
                        let q21 = (((n2 >> 4u32) & 15u32) << 1u32) | ((l2 >> 1u32) & 1u32);
                        let q22 = (((n2 >> 8u32) & 15u32) << 1u32) | ((l2 >> 2u32) & 1u32);
                        let q23 = (((n2 >> 12u32) & 15u32) << 1u32) | ((l2 >> 3u32) & 1u32);
                        d2 = fma(
                            f32::cast_from(q23),
                            xf3,
                            fma(
                                f32::cast_from(q22),
                                xf2,
                                fma(f32::cast_from(q21), xf1, fma(f32::cast_from(q20), xf0, d2)),
                            ),
                        );

                        let l3 = m3 >> sh1;
                        let q30 = ((n3 & 15u32) << 1u32) | (l3 & 1u32);
                        let q31 = (((n3 >> 4u32) & 15u32) << 1u32) | ((l3 >> 1u32) & 1u32);
                        let q32 = (((n3 >> 8u32) & 15u32) << 1u32) | ((l3 >> 2u32) & 1u32);
                        let q33 = (((n3 >> 12u32) & 15u32) << 1u32) | ((l3 >> 3u32) & 1u32);
                        d3 = fma(
                            f32::cast_from(q33),
                            xf3,
                            fma(
                                f32::cast_from(q32),
                                xf2,
                                fma(f32::cast_from(q31), xf1, fma(f32::cast_from(q30), xf0, d3)),
                            ),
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
fn gemv_uprog45_q8_1_dp4a_kernel(
    plane_b4: &[Vector<u32, Const<4>>],
    plane_b1: &[Vector<u32, Const<4>>],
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

            let xd = x_scales[b_idx];
            let x_sum_f = f32::cast_from(x_sums[b_idx]);
            let xq0 = x_qs[b_idx * 2usize];
            let xq1 = x_qs[b_idx * 2usize + 1usize];

            let v1 = plane_b1[rq * bpr + b_idx];
            let m0 = v1.extract(0usize);
            let m1 = v1.extract(1usize);
            let m2 = v1.extract(2usize);
            let m3 = v1.extract(3usize);

            let mut dot0 = 0i32;
            let mut dot1 = 0i32;
            let mut dot2 = 0i32;
            let mut dot3 = 0i32;

            #[unroll]
            for chunk in 0..4usize {
                let v4 = plane_b4[(rq * bpr + b_idx) * 4usize + chunk];
                let w0 = v4.extract(0usize);
                let w1 = v4.extract(1usize);
                let w2 = v4.extract(2usize);
                let w3 = v4.extract(3usize);
                let xv = if chunk < 2usize { xq0 } else { xq1 };

                #[unroll]
                for half_c in 0..2usize {
                    let xw = i32::reinterpret(xv.extract((chunk % 2usize) * 2usize + half_c));
                    let sh4 = (half_c * 16usize) as u32;
                    let sh1 = (chunk * 8usize + half_c * 4usize) as u32;
                    if comptime!(prefix_4bit) {
                        dot0 = dp4a(i32::reinterpret(spread_4bit_x4(w0 >> sh4)), xw, dot0);
                        dot1 = dp4a(i32::reinterpret(spread_4bit_x4(w1 >> sh4)), xw, dot1);
                        dot2 = dp4a(i32::reinterpret(spread_4bit_x4(w2 >> sh4)), xw, dot2);
                        dot3 = dp4a(i32::reinterpret(spread_4bit_x4(w3 >> sh4)), xw, dot3);
                    } else {
                        let u0 = (spread_4bit_x4(w0 >> sh4) << 1u32) | spread_1bit_x4(m0 >> sh1);
                        let u1 = (spread_4bit_x4(w1 >> sh4) << 1u32) | spread_1bit_x4(m1 >> sh1);
                        let u2 = (spread_4bit_x4(w2 >> sh4) << 1u32) | spread_1bit_x4(m2 >> sh1);
                        let u3 = (spread_4bit_x4(w3 >> sh4) << 1u32) | spread_1bit_x4(m3 >> sh1);
                        dot0 = dp4a(i32::reinterpret(u0), xw, dot0);
                        dot1 = dp4a(i32::reinterpret(u1), xw, dot1);
                        dot2 = dp4a(i32::reinterpret(u2), xw, dot2);
                        dot3 = dp4a(i32::reinterpret(u3), xw, dot3);
                    }
                }
            }
            if comptime!(prefix_4bit) {
                let x_bias = 15.0f32 * x_sum_f;
                acc0 = fma(s0 * xd, 2.0f32 * f32::cast_from(dot0) - x_bias, acc0);
                acc1 = fma(s1 * xd, 2.0f32 * f32::cast_from(dot1) - x_bias, acc1);
                acc2 = fma(s2 * xd, 2.0f32 * f32::cast_from(dot2) - x_bias, acc2);
                acc3 = fma(s3 * xd, 2.0f32 * f32::cast_from(dot3) - x_bias, acc3);
            } else {
                let x_bias = 15.5f32 * x_sum_f;
                acc0 = fma(s0 * xd, f32::cast_from(dot0) - x_bias, acc0);
                acc1 = fma(s1 * xd, f32::cast_from(dot1) - x_bias, acc1);
                acc2 = fma(s2 * xd, f32::cast_from(dot2) - x_bias, acc2);
                acc3 = fma(s3 * xd, f32::cast_from(dot3) - x_bias, acc3);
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
    let row_quads = rows.div_ceil(4);
    let (cube_dim, cubes_x, cubes_y) = rq_grid(dev, row_quads);
    unsafe {
        gemv_uprog45_q8_1_dp4a_kernel::launch_unchecked(
            &dev.client,
            CubeCount::Static(cubes_x, cubes_y, 1),
            CubeDim::new_1d(cube_dim),
            plane_b4.as_vec4_arg(),
            plane_b1.as_vec4_arg(),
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

#[cube(launch_unchecked)]
#[allow(clippy::too_many_arguments)]
fn gemv_uprog46_rowquad_kernel(
    plane_b4: &[Vector<u32, Const<4>>],
    plane_b2: &[Vector<u32, Const<4>>],
    scales: &[u32],
    x_rot: &[Vector<f32, Const<4>>],
    out: &mut [f32],
    rows: u32,
    cols: u32,
    cubes_x: u32,
    #[comptime] prefix_bits: u32,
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
                            d0 = fma(
                                f32::cast_from((n0 >> 12u32) & 15u32),
                                xf3,
                                fma(
                                    f32::cast_from((n0 >> 8u32) & 15u32),
                                    xf2,
                                    fma(
                                        f32::cast_from((n0 >> 4u32) & 15u32),
                                        xf1,
                                        fma(f32::cast_from(n0 & 15u32), xf0, d0),
                                    ),
                                ),
                            );
                            d1 = fma(
                                f32::cast_from((n1 >> 12u32) & 15u32),
                                xf3,
                                fma(
                                    f32::cast_from((n1 >> 8u32) & 15u32),
                                    xf2,
                                    fma(
                                        f32::cast_from((n1 >> 4u32) & 15u32),
                                        xf1,
                                        fma(f32::cast_from(n1 & 15u32), xf0, d1),
                                    ),
                                ),
                            );
                            d2 = fma(
                                f32::cast_from((n2 >> 12u32) & 15u32),
                                xf3,
                                fma(
                                    f32::cast_from((n2 >> 8u32) & 15u32),
                                    xf2,
                                    fma(
                                        f32::cast_from((n2 >> 4u32) & 15u32),
                                        xf1,
                                        fma(f32::cast_from(n2 & 15u32), xf0, d2),
                                    ),
                                ),
                            );
                            d3 = fma(
                                f32::cast_from((n3 >> 12u32) & 15u32),
                                xf3,
                                fma(
                                    f32::cast_from((n3 >> 8u32) & 15u32),
                                    xf2,
                                    fma(
                                        f32::cast_from((n3 >> 4u32) & 15u32),
                                        xf1,
                                        fma(f32::cast_from(n3 & 15u32), xf0, d3),
                                    ),
                                ),
                            );
                        } else if comptime!(prefix_bits == 5u32) {
                            let m0 = l0 >> sh2;
                            let q00 = ((n0 & 15u32) << 1u32) | ((m0 >> 1u32) & 1u32);
                            let q01 = (((n0 >> 4u32) & 15u32) << 1u32) | ((m0 >> 3u32) & 1u32);
                            let q02 = (((n0 >> 8u32) & 15u32) << 1u32) | ((m0 >> 5u32) & 1u32);
                            let q03 = (((n0 >> 12u32) & 15u32) << 1u32) | ((m0 >> 7u32) & 1u32);
                            d0 = fma(
                                f32::cast_from(q03),
                                xf3,
                                fma(
                                    f32::cast_from(q02),
                                    xf2,
                                    fma(
                                        f32::cast_from(q01),
                                        xf1,
                                        fma(f32::cast_from(q00), xf0, d0),
                                    ),
                                ),
                            );

                            let m1 = l1 >> sh2;
                            let q10 = ((n1 & 15u32) << 1u32) | ((m1 >> 1u32) & 1u32);
                            let q11 = (((n1 >> 4u32) & 15u32) << 1u32) | ((m1 >> 3u32) & 1u32);
                            let q12 = (((n1 >> 8u32) & 15u32) << 1u32) | ((m1 >> 5u32) & 1u32);
                            let q13 = (((n1 >> 12u32) & 15u32) << 1u32) | ((m1 >> 7u32) & 1u32);
                            d1 = fma(
                                f32::cast_from(q13),
                                xf3,
                                fma(
                                    f32::cast_from(q12),
                                    xf2,
                                    fma(
                                        f32::cast_from(q11),
                                        xf1,
                                        fma(f32::cast_from(q10), xf0, d1),
                                    ),
                                ),
                            );

                            let m2 = l2 >> sh2;
                            let q20 = ((n2 & 15u32) << 1u32) | ((m2 >> 1u32) & 1u32);
                            let q21 = (((n2 >> 4u32) & 15u32) << 1u32) | ((m2 >> 3u32) & 1u32);
                            let q22 = (((n2 >> 8u32) & 15u32) << 1u32) | ((m2 >> 5u32) & 1u32);
                            let q23 = (((n2 >> 12u32) & 15u32) << 1u32) | ((m2 >> 7u32) & 1u32);
                            d2 = fma(
                                f32::cast_from(q23),
                                xf3,
                                fma(
                                    f32::cast_from(q22),
                                    xf2,
                                    fma(
                                        f32::cast_from(q21),
                                        xf1,
                                        fma(f32::cast_from(q20), xf0, d2),
                                    ),
                                ),
                            );

                            let m3 = l3 >> sh2;
                            let q30 = ((n3 & 15u32) << 1u32) | ((m3 >> 1u32) & 1u32);
                            let q31 = (((n3 >> 4u32) & 15u32) << 1u32) | ((m3 >> 3u32) & 1u32);
                            let q32 = (((n3 >> 8u32) & 15u32) << 1u32) | ((m3 >> 5u32) & 1u32);
                            let q33 = (((n3 >> 12u32) & 15u32) << 1u32) | ((m3 >> 7u32) & 1u32);
                            d3 = fma(
                                f32::cast_from(q33),
                                xf3,
                                fma(
                                    f32::cast_from(q32),
                                    xf2,
                                    fma(
                                        f32::cast_from(q31),
                                        xf1,
                                        fma(f32::cast_from(q30), xf0, d3),
                                    ),
                                ),
                            );
                        } else {
                            let m0 = l0 >> sh2;
                            let q00 = ((n0 & 15u32) << 2u32) | (m0 & 3u32);
                            let q01 = (((n0 >> 4u32) & 15u32) << 2u32) | ((m0 >> 2u32) & 3u32);
                            let q02 = (((n0 >> 8u32) & 15u32) << 2u32) | ((m0 >> 4u32) & 3u32);
                            let q03 = (((n0 >> 12u32) & 15u32) << 2u32) | ((m0 >> 6u32) & 3u32);
                            d0 = fma(
                                f32::cast_from(q03),
                                xf3,
                                fma(
                                    f32::cast_from(q02),
                                    xf2,
                                    fma(
                                        f32::cast_from(q01),
                                        xf1,
                                        fma(f32::cast_from(q00), xf0, d0),
                                    ),
                                ),
                            );

                            let m1 = l1 >> sh2;
                            let q10 = ((n1 & 15u32) << 2u32) | (m1 & 3u32);
                            let q11 = (((n1 >> 4u32) & 15u32) << 2u32) | ((m1 >> 2u32) & 3u32);
                            let q12 = (((n1 >> 8u32) & 15u32) << 2u32) | ((m1 >> 4u32) & 3u32);
                            let q13 = (((n1 >> 12u32) & 15u32) << 2u32) | ((m1 >> 6u32) & 3u32);
                            d1 = fma(
                                f32::cast_from(q13),
                                xf3,
                                fma(
                                    f32::cast_from(q12),
                                    xf2,
                                    fma(
                                        f32::cast_from(q11),
                                        xf1,
                                        fma(f32::cast_from(q10), xf0, d1),
                                    ),
                                ),
                            );

                            let m2 = l2 >> sh2;
                            let q20 = ((n2 & 15u32) << 2u32) | (m2 & 3u32);
                            let q21 = (((n2 >> 4u32) & 15u32) << 2u32) | ((m2 >> 2u32) & 3u32);
                            let q22 = (((n2 >> 8u32) & 15u32) << 2u32) | ((m2 >> 4u32) & 3u32);
                            let q23 = (((n2 >> 12u32) & 15u32) << 2u32) | ((m2 >> 6u32) & 3u32);
                            d2 = fma(
                                f32::cast_from(q23),
                                xf3,
                                fma(
                                    f32::cast_from(q22),
                                    xf2,
                                    fma(
                                        f32::cast_from(q21),
                                        xf1,
                                        fma(f32::cast_from(q20), xf0, d2),
                                    ),
                                ),
                            );

                            let m3 = l3 >> sh2;
                            let q30 = ((n3 & 15u32) << 2u32) | (m3 & 3u32);
                            let q31 = (((n3 >> 4u32) & 15u32) << 2u32) | ((m3 >> 2u32) & 3u32);
                            let q32 = (((n3 >> 8u32) & 15u32) << 2u32) | ((m3 >> 4u32) & 3u32);
                            let q33 = (((n3 >> 12u32) & 15u32) << 2u32) | ((m3 >> 6u32) & 3u32);
                            d3 = fma(
                                f32::cast_from(q33),
                                xf3,
                                fma(
                                    f32::cast_from(q32),
                                    xf2,
                                    fma(
                                        f32::cast_from(q31),
                                        xf1,
                                        fma(f32::cast_from(q30), xf0, d3),
                                    ),
                                ),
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
fn gemv_uprog46_q8_1_dp4a_kernel(
    plane_b4: &[Vector<u32, Const<4>>],
    plane_b2: &[Vector<u32, Const<4>>],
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

            let xd = x_scales[b_idx];
            let x_sum_f = f32::cast_from(x_sums[b_idx]);
            let xq0 = x_qs[b_idx * 2usize];
            let xq1 = x_qs[b_idx * 2usize + 1usize];

            let mut dot0 = 0i32;
            let mut dot1 = 0i32;
            let mut dot2 = 0i32;
            let mut dot3 = 0i32;

            #[unroll]
            for half in 0..2usize {
                let v2 = plane_b2[(rq * bpr + b_idx) * 2usize + half];
                let l0 = v2.extract(0usize);
                let l1 = v2.extract(1usize);
                let l2 = v2.extract(2usize);
                let l3 = v2.extract(3usize);
                let xv = if half == 0usize { xq0 } else { xq1 };

                #[unroll]
                for c_sub in 0..2usize {
                    let chunk = half * 2usize + c_sub;
                    let v4 = plane_b4[(rq * bpr + b_idx) * 4usize + chunk];
                    let w0 = v4.extract(0usize);
                    let w1 = v4.extract(1usize);
                    let w2 = v4.extract(2usize);
                    let w3 = v4.extract(3usize);

                    #[unroll]
                    for half_c in 0..2usize {
                        let xw = i32::reinterpret(xv.extract(c_sub * 2usize + half_c));
                        let sh4 = (half_c * 16usize) as u32;
                        let sh2 = ((c_sub * 2usize + half_c) * 8usize) as u32;
                        if comptime!(prefix_bits <= 4u32) {
                            dot0 = dp4a(i32::reinterpret(spread_4bit_x4(w0 >> sh4)), xw, dot0);
                            dot1 = dp4a(i32::reinterpret(spread_4bit_x4(w1 >> sh4)), xw, dot1);
                            dot2 = dp4a(i32::reinterpret(spread_4bit_x4(w2 >> sh4)), xw, dot2);
                            dot3 = dp4a(i32::reinterpret(spread_4bit_x4(w3 >> sh4)), xw, dot3);
                        } else if comptime!(prefix_bits == 5u32) {
                            let u0 = (spread_4bit_x4(w0 >> sh4) << 1u32)
                                | (spread_2bit_x4((l0 >> sh2) & 0xAAu32) >> 1u32);
                            let u1 = (spread_4bit_x4(w1 >> sh4) << 1u32)
                                | (spread_2bit_x4((l1 >> sh2) & 0xAAu32) >> 1u32);
                            let u2 = (spread_4bit_x4(w2 >> sh4) << 1u32)
                                | (spread_2bit_x4((l2 >> sh2) & 0xAAu32) >> 1u32);
                            let u3 = (spread_4bit_x4(w3 >> sh4) << 1u32)
                                | (spread_2bit_x4((l3 >> sh2) & 0xAAu32) >> 1u32);
                            dot0 = dp4a(i32::reinterpret(u0), xw, dot0);
                            dot1 = dp4a(i32::reinterpret(u1), xw, dot1);
                            dot2 = dp4a(i32::reinterpret(u2), xw, dot2);
                            dot3 = dp4a(i32::reinterpret(u3), xw, dot3);
                        } else {
                            let u0 =
                                (spread_4bit_x4(w0 >> sh4) << 2u32) | spread_2bit_x4(l0 >> sh2);
                            let u1 =
                                (spread_4bit_x4(w1 >> sh4) << 2u32) | spread_2bit_x4(l1 >> sh2);
                            let u2 =
                                (spread_4bit_x4(w2 >> sh4) << 2u32) | spread_2bit_x4(l2 >> sh2);
                            let u3 =
                                (spread_4bit_x4(w3 >> sh4) << 2u32) | spread_2bit_x4(l3 >> sh2);
                            dot0 = dp4a(i32::reinterpret(u0), xw, dot0);
                            dot1 = dp4a(i32::reinterpret(u1), xw, dot1);
                            dot2 = dp4a(i32::reinterpret(u2), xw, dot2);
                            dot3 = dp4a(i32::reinterpret(u3), xw, dot3);
                        }
                    }
                }
            }
            if comptime!(prefix_bits <= 4u32) {
                let x_bias = 30.0f32 * x_sum_f;
                acc0 = fma(s0 * xd, 4.0f32 * f32::cast_from(dot0) - x_bias, acc0);
                acc1 = fma(s1 * xd, 4.0f32 * f32::cast_from(dot1) - x_bias, acc1);
                acc2 = fma(s2 * xd, 4.0f32 * f32::cast_from(dot2) - x_bias, acc2);
                acc3 = fma(s3 * xd, 4.0f32 * f32::cast_from(dot3) - x_bias, acc3);
            } else if comptime!(prefix_bits == 5u32) {
                let x_bias = 31.0f32 * x_sum_f;
                acc0 = fma(s0 * xd, 2.0f32 * f32::cast_from(dot0) - x_bias, acc0);
                acc1 = fma(s1 * xd, 2.0f32 * f32::cast_from(dot1) - x_bias, acc1);
                acc2 = fma(s2 * xd, 2.0f32 * f32::cast_from(dot2) - x_bias, acc2);
                acc3 = fma(s3 * xd, 2.0f32 * f32::cast_from(dot3) - x_bias, acc3);
            } else {
                let x_bias = 31.5f32 * x_sum_f;
                acc0 = fma(s0 * xd, f32::cast_from(dot0) - x_bias, acc0);
                acc1 = fma(s1 * xd, f32::cast_from(dot1) - x_bias, acc1);
                acc2 = fma(s2 * xd, f32::cast_from(dot2) - x_bias, acc2);
                acc3 = fma(s3 * xd, f32::cast_from(dot3) - x_bias, acc3);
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
    let row_quads = rows.div_ceil(4);
    let (cube_dim, cubes_x, cubes_y) = rq_grid(dev, row_quads);
    let pb = (prefix_bits as u32).clamp(4, 6);
    unsafe {
        gemv_uprog46_q8_1_dp4a_kernel::launch_unchecked(
            &dev.client,
            CubeCount::Static(cubes_x, cubes_y, 1),
            CubeDim::new_1d(cube_dim),
            plane_b4.as_vec4_arg(),
            plane_b2.as_vec4_arg(),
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
fn gemv_u8_h_rowquad_kernel(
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
fn gemv_u8_h_q8_1_dp4a_kernel(
    qs: &[Vector<u32, Const<4>>],
    scales: &[u32],
    x_qs: &[Vector<u32, Const<4>>],
    x_scales: &[f32],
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

            let xd = x_scales[b_idx];
            let xq0 = x_qs[b_idx * 2usize];
            let xq1 = x_qs[b_idx * 2usize + 1usize];

            let mut dot0 = 0i32;
            let mut dot1 = 0i32;
            let mut dot2 = 0i32;
            let mut dot3 = 0i32;

            #[unroll]
            for chunk in 0..8usize {
                let vq = qs[(rq * bpr + b_idx) * 8usize + chunk];
                let xv = if chunk < 4usize { xq0 } else { xq1 };
                let xw = i32::reinterpret(xv.extract(chunk % 4usize));
                dot0 = dp4a(i32::reinterpret(vq.extract(0usize)), xw, dot0);
                dot1 = dp4a(i32::reinterpret(vq.extract(1usize)), xw, dot1);
                dot2 = dp4a(i32::reinterpret(vq.extract(2usize)), xw, dot2);
                dot3 = dp4a(i32::reinterpret(vq.extract(3usize)), xw, dot3);
            }
            acc0 = fma(s0 * xd, f32::cast_from(dot0), acc0);
            acc1 = fma(s1 * xd, f32::cast_from(dot1), acc1);
            acc2 = fma(s2 * xd, f32::cast_from(dot2), acc2);
            acc3 = fma(s3 * xd, f32::cast_from(dot3), acc3);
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
    let row_quads = rows.div_ceil(4);
    let (cube_dim, cubes_x, cubes_y) = rq_grid(dev, row_quads);
    unsafe {
        gemv_u8_h_q8_1_dp4a_kernel::launch_unchecked(
            &dev.client,
            CubeCount::Static(cubes_x, cubes_y, 1),
            CubeDim::new_1d(cube_dim),
            qs.as_vec4_arg(),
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

// ============================================================================
// 7. U_XSH_TCQ (Quant Lab Hypothesis: 0-SMEM, 0-mul XOR-Shift Trellis GEMV)
// ============================================================================

#[cube(launch_unchecked)]
fn gemv_uxsh_tcq_rowquad_kernel(
    trellis_words: &[Vector<u32, Const<4>>],
    scales: &[u32],
    x_rot: &[f32],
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

            let vp0 = trellis_words[(rq * bpr + b_idx) * 3usize];
            let vp1 = trellis_words[(rq * bpr + b_idx) * 3usize + 1usize];
            let vp2 = trellis_words[(rq * bpr + b_idx) * 3usize + 2usize];

            let mut p0_0 = vp0.extract(0usize);
            let mut p1_0 = vp1.extract(0usize);
            let mut p2_0 = vp2.extract(0usize);
            let mut p0_1 = vp0.extract(1usize);
            let mut p1_1 = vp1.extract(1usize);
            let mut p2_1 = vp2.extract(1usize);
            let mut p0_2 = vp0.extract(2usize);
            let mut p1_2 = vp1.extract(2usize);
            let mut p2_2 = vp2.extract(2usize);
            let mut p0_3 = vp0.extract(3usize);
            let mut p1_3 = vp1.extract(3usize);
            let mut p2_3 = vp2.extract(3usize);

            let mut st0 = 0x1357u32;
            let mut st1 = 0x1357u32;
            let mut st2 = 0x1357u32;
            let mut st3 = 0x1357u32;
            let mut d0 = 0.0f32;
            let mut d1 = 0.0f32;
            let mut d2 = 0.0f32;
            let mut d3 = 0.0f32;

            let x_base = b_idx * 32usize;
            for i in 0..32usize {
                let xv = x_rot[x_base + i];
                let sym0 = (p0_0 & 1u32) | ((p1_0 & 1u32) << 1u32) | ((p2_0 & 1u32) << 2u32);
                let sym1 = (p0_1 & 1u32) | ((p1_1 & 1u32) << 1u32) | ((p2_1 & 1u32) << 2u32);
                let sym2 = (p0_2 & 1u32) | ((p1_2 & 1u32) << 1u32) | ((p2_2 & 1u32) << 2u32);
                let sym3 = (p0_3 & 1u32) | ((p1_3 & 1u32) << 1u32) | ((p2_3 & 1u32) << 2u32);
                st0 = ((st0 << 3u32) | sym0) & 0xFFFFu32;
                st1 = ((st1 << 3u32) | sym1) & 0xFFFFu32;
                st2 = ((st2 << 3u32) | sym2) & 0xFFFFu32;
                st3 = ((st3 << 3u32) | sym3) & 0xFFFFu32;
                d0 = fma(decode_xsh_tcq_state_gpu(st0), xv, d0);
                d1 = fma(decode_xsh_tcq_state_gpu(st1), xv, d1);
                d2 = fma(decode_xsh_tcq_state_gpu(st2), xv, d2);
                d3 = fma(decode_xsh_tcq_state_gpu(st3), xv, d3);
                p0_0 >>= 1u32;
                p1_0 >>= 1u32;
                p2_0 >>= 1u32;
                p0_1 >>= 1u32;
                p1_1 >>= 1u32;
                p2_1 >>= 1u32;
                p0_2 >>= 1u32;
                p1_2 >>= 1u32;
                p2_2 >>= 1u32;
                p0_3 >>= 1u32;
                p1_3 >>= 1u32;
                p2_3 >>= 1u32;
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

pub fn gemv_uxsh_tcq(
    dev: &UmaDevice,
    trellis_words: &GpuBuffer,
    scales: &GpuBuffer,
    x_rot: &GpuBuffer,
    out: &GpuBuffer,
    rows: usize,
    cols: usize,
) {
    let row_quads = rows.div_ceil(4);
    let (cube_dim, cubes_x, cubes_y) = rq_grid(dev, row_quads);
    unsafe {
        gemv_uxsh_tcq_rowquad_kernel::launch_unchecked(
            &dev.client,
            CubeCount::Static(cubes_x, cubes_y, 1),
            CubeDim::new_1d(cube_dim),
            trellis_words.as_vec4_arg(),
            scales.as_arg(),
            x_rot.as_arg(),
            out.as_arg(),
            rows as u32,
            cols as u32,
            cubes_x,
        );
    }
    dev.record_launch();
}

// ============================================================================
// 8. Register-to-Tile Prefill GEMM (`16x16x16` WMMA + Portable F32 Tiled)
// ============================================================================

/// Uniform lane extraction helper for Row-Quad `Vector<u32, Const<4>>`.
#[cube]
fn vec4_extract(v: Vector<u32, Const<4>>, lane: usize) -> u32 {
    if lane == 0usize {
        v.extract(0usize)
    } else if lane == 1usize {
        v.extract(1usize)
    } else if lane == 2usize {
        v.extract(2usize)
    } else {
        v.extract(3usize)
    }
}

/// Generic v3 format selector for unified register-to-tile prefill GEMM (`B >= 32`).
#[cube]
#[allow(clippy::too_many_arguments)]
fn load_v3_block32_row(
    plane_a: &[Vector<u32, Const<4>>],
    plane_b: &[Vector<u32, Const<4>>],
    scales_a: &[u32],
    scales_b: &[u32],
    rq: usize,
    r_in_q: usize,
    blk: usize,
    bpr: usize,
    #[comptime] fmt_id: u32,
) -> Array<f32> {
    let mut dst = Array::<f32>::new(32usize);
    let sp = scales_a[rq * bpr + blk];
    let s = unpack_ue5m3(sp >> ((r_in_q * 8usize) as u32));
    if comptime!(fmt_id == 0u32) {
        // U2_I8
        for half in 0..2usize {
            let w = vec4_extract(plane_a[(rq * bpr + blk) * 2usize + half], r_in_q);
            for i in 0..16usize {
                let u = (w >> ((i * 2usize) as u32)) & 3u32;
                dst[half * 16usize + i] = (f32::cast_from(u) - 1.5f32) * s;
            }
        }
    } else if comptime!(fmt_id == 1u32) {
        // U3_SLICED
        let m1 = vec4_extract(plane_b[rq * bpr + blk], r_in_q);
        for half in 0..2usize {
            let w2 = vec4_extract(plane_a[(rq * bpr + blk) * 2usize + half], r_in_q);
            for i in 0..16usize {
                let idx = half * 16usize + i;
                let u = (((w2 >> ((i * 2usize) as u32)) & 3u32) << 1u32)
                    | ((m1 >> (idx as u32)) & 1u32);
                dst[idx] = (f32::cast_from(u) - 3.5f32) * s;
            }
        }
    } else if comptime!(fmt_id == 2u32) {
        // U_RES24
        let spr = scales_b[rq * bpr + blk];
        let sr = unpack_ue5m3(spr >> ((r_in_q * 8usize) as u32));
        for half in 0..2usize {
            let wb = vec4_extract(plane_a[(rq * bpr + blk) * 2usize + half], r_in_q);
            let wr = vec4_extract(plane_b[(rq * bpr + blk) * 2usize + half], r_in_q);
            for i in 0..16usize {
                let ub = (wb >> ((i * 2usize) as u32)) & 3u32;
                let ur = (wr >> ((i * 2usize) as u32)) & 3u32;
                dst[half * 16usize + i] =
                    (f32::cast_from(ub) - 1.5f32) * s + (f32::cast_from(ur) - 1.5f32) * sr;
            }
        }
    } else if comptime!(fmt_id == 3u32) {
        // U_PROG45
        let m1 = vec4_extract(plane_b[rq * bpr + blk], r_in_q);
        for chunk in 0..4usize {
            let w4 = vec4_extract(plane_a[(rq * bpr + blk) * 4usize + chunk], r_in_q);
            for j in 0..8usize {
                let idx = chunk * 8usize + j;
                let u = (((w4 >> ((j * 4usize) as u32)) & 15u32) << 1u32)
                    | ((m1 >> (idx as u32)) & 1u32);
                dst[idx] = (f32::cast_from(u) - 15.5f32) * s;
            }
        }
    } else if comptime!(fmt_id == 4u32) {
        // U_PROG46
        let b2_0 = vec4_extract(plane_b[(rq * bpr + blk) * 2usize], r_in_q);
        let b2_1 = vec4_extract(plane_b[(rq * bpr + blk) * 2usize + 1usize], r_in_q);
        for chunk in 0..4usize {
            let w4 = vec4_extract(plane_a[(rq * bpr + blk) * 4usize + chunk], r_in_q);
            let b2_w = if chunk < 2usize { b2_0 } else { b2_1 };
            let c_sub = (chunk % 2usize) * 8usize;
            for j in 0..8usize {
                let idx = chunk * 8usize + j;
                let b4 = (w4 >> ((j * 4usize) as u32)) & 15u32;
                let b2 = (b2_w >> (((c_sub + j) * 2usize) as u32)) & 3u32;
                dst[idx] = (f32::cast_from((b4 << 2u32) | b2) - 31.5f32) * s;
            }
        }
    } else {
        // U8_H
        for chunk in 0..8usize {
            let wq = vec4_extract(plane_a[(rq * bpr + blk) * 8usize + chunk], r_in_q);
            for j in 0..4usize {
                let qi = i8_low_to_i32(wq >> ((j * 8usize) as u32));
                dst[chunk * 4usize + j] = f32::cast_from(qi) * s;
            }
        }
    }
    dst
}

/// Register-to-tile `16x16x16` WMMA (`+8` padded `64x40` LDS tiles, zero SMEM LUTs) prefill GEMM
/// for all canonical `.dubu-shard` v3 Row-Quad formats.
#[cube(launch_unchecked)]
#[allow(clippy::too_many_arguments)]
fn gemm_v3_wmma_tile16_kernel(
    plane_a: &[Vector<u32, Const<4>>],
    plane_b: &[Vector<u32, Const<4>>],
    scales_a: &[u32],
    scales_b: &[u32],
    x_rot: &[Vector<f32, Const<4>>],
    out: &mut [f32],
    rows: u32,
    cols: u32,
    batch: u32,
    #[comptime] fmt_id: u32,
) {
    let tid = UNIT_POS_X as usize;
    let p = tid / 32usize;
    let lane = tid % 32usize;
    let n_tiles = CUBE_COUNT_X as usize;
    let swz = crate::gemm::swizzle_tile_packed();
    let r_base = (swz % n_tiles) * 64usize;
    let t_base = (swz / n_tiles) * 64usize;

    let rows_u = rows as usize;
    let cols_u = cols as usize;
    let batch_u = batch as usize;
    let bpr = cols_u / 32usize;
    let vec4_cols = cols_u / 4usize;

    let mut sh_x = Shared::<[f16]>::new_slice(64usize * 40usize);
    let mut sh_w = Shared::<[f16]>::new_slice(64usize * 40usize);
    let mut sh_out = Shared::<[f32]>::new_slice(4usize * 256usize);

    let wm = p / 2usize;
    let wn = p % 2usize;
    let c00 = cmma::Matrix::<f32>::from_value(
        MatrixIdent::Accumulator,
        16usize,
        16usize,
        16usize,
        MatrixLayout::Undefined,
        0.0f32,
    );
    let c01 = cmma::Matrix::<f32>::from_value(
        MatrixIdent::Accumulator,
        16usize,
        16usize,
        16usize,
        MatrixLayout::Undefined,
        0.0f32,
    );
    let c10 = cmma::Matrix::<f32>::from_value(
        MatrixIdent::Accumulator,
        16usize,
        16usize,
        16usize,
        MatrixLayout::Undefined,
        0.0f32,
    );
    let c11 = cmma::Matrix::<f32>::from_value(
        MatrixIdent::Accumulator,
        16usize,
        16usize,
        16usize,
        MatrixLayout::Undefined,
        0.0f32,
    );
    let mut a0 = unsafe {
        cmma::Matrix::<f16>::uninitialized(
            MatrixIdent::A,
            16usize,
            16usize,
            16usize,
            MatrixLayout::RowMajor,
        )
    };
    let mut a1 = unsafe {
        cmma::Matrix::<f16>::uninitialized(
            MatrixIdent::A,
            16usize,
            16usize,
            16usize,
            MatrixLayout::RowMajor,
        )
    };
    let mut b_mat = unsafe {
        cmma::Matrix::<f16>::uninitialized(
            MatrixIdent::B,
            16usize,
            16usize,
            16usize,
            MatrixLayout::ColMajor,
        )
    };

    let t_in_pass = tid / 8usize;
    let k_v = tid % 8usize;
    let r_loc = tid / 2usize;
    let half = tid % 2usize;
    let gr = r_base + r_loc;
    let row_valid = gr < rows_u;
    let rq = gr / 4usize;
    let r_in_q = gr & 3usize;
    let w_sh_off = r_loc * 40usize + half * 16usize;

    for blk in 0..bpr {
        #[unroll]
        for pass in 0..4usize {
            let t_loc = pass * 16usize + t_in_pass;
            let gt = t_base + t_loc;
            let tx_off = t_loc * 40usize + k_v * 4usize;
            if gt < batch_u {
                let xv = x_rot[gt * vec4_cols + blk * 8usize + k_v];
                #[unroll]
                for c in 0..4usize {
                    sh_x[tx_off + c] = f16::cast_from(xv.extract(c));
                }
            } else {
                let z = f16::new(0.0f32);
                #[unroll]
                for c in 0..4usize {
                    sh_x[tx_off + c] = z;
                }
            }
        }

        if row_valid && half == 0usize {
            let vals = load_v3_block32_row(
                plane_a, plane_b, scales_a, scales_b, rq, r_in_q, blk, bpr, fmt_id,
            );
            for i in 0..32usize {
                sh_w[r_loc * 40usize + i] = f16::cast_from(vals[i]);
            }
        } else if !row_valid {
            let z = f16::new(0.0f32);
            #[unroll]
            for i in 0..16usize {
                sh_w[w_sh_off + i] = z;
            }
        }
        sync_cube();

        #[unroll]
        for k_sub in 0..2usize {
            let k_off = k_sub * 16usize;
            cmma::load(
                &mut a0,
                sh_x.slice((wm * 32usize) * 40usize + k_off, 2560usize),
                40u32,
            );
            cmma::load(
                &mut a1,
                sh_x.slice((wm * 32usize + 16usize) * 40usize + k_off, 2560usize),
                40u32,
            );
            cmma::load(
                &mut b_mat,
                sh_w.slice((wn * 32usize) * 40usize + k_off, 2560usize),
                40u32,
            );
            cmma::execute(&a0, &b_mat, &c00, &c00);
            cmma::execute(&a1, &b_mat, &c10, &c10);
            cmma::load(
                &mut b_mat,
                sh_w.slice((wn * 32usize + 16usize) * 40usize + k_off, 2560usize),
                40u32,
            );
            cmma::execute(&a0, &b_mat, &c01, &c01);
            cmma::execute(&a1, &b_mat, &c11, &c11);
        }
        sync_cube();
    }

    let sh_base = p * 256usize;
    let wt0 = t_base + wm * 32usize;
    let wt1 = wt0 + 16usize;
    let wr0 = r_base + wn * 32usize;
    let wr1 = wr0 + 16usize;

    cmma::store(
        sh_out.slice_mut(sh_base, sh_base + 256usize),
        &c00,
        16u32,
        MatrixLayout::RowMajor,
    );
    sync_plane();
    #[unroll]
    for e in 0..8usize {
        let idx = lane + e * 32usize;
        let ot = wt0 + (idx / 16usize);
        let orow = wr0 + (idx % 16usize);
        if ot < batch_u && orow < rows_u {
            out[ot * rows_u + orow] = sh_out[sh_base + idx];
        }
    }
    sync_plane();

    cmma::store(
        sh_out.slice_mut(sh_base, sh_base + 256usize),
        &c01,
        16u32,
        MatrixLayout::RowMajor,
    );
    sync_plane();
    #[unroll]
    for e in 0..8usize {
        let idx = lane + e * 32usize;
        let ot = wt0 + (idx / 16usize);
        let orow = wr1 + (idx % 16usize);
        if ot < batch_u && orow < rows_u {
            out[ot * rows_u + orow] = sh_out[sh_base + idx];
        }
    }
    sync_plane();

    cmma::store(
        sh_out.slice_mut(sh_base, sh_base + 256usize),
        &c10,
        16u32,
        MatrixLayout::RowMajor,
    );
    sync_plane();
    #[unroll]
    for e in 0..8usize {
        let idx = lane + e * 32usize;
        let ot = wt1 + (idx / 16usize);
        let orow = wr0 + (idx % 16usize);
        if ot < batch_u && orow < rows_u {
            out[ot * rows_u + orow] = sh_out[sh_base + idx];
        }
    }
    sync_plane();

    cmma::store(
        sh_out.slice_mut(sh_base, sh_base + 256usize),
        &c11,
        16u32,
        MatrixLayout::RowMajor,
    );
    sync_plane();
    #[unroll]
    for e in 0..8usize {
        let idx = lane + e * 32usize;
        let ot = wt1 + (idx / 16usize);
        let orow = wr1 + (idx % 16usize);
        if ot < batch_u && orow < rows_u {
            out[ot * rows_u + orow] = sh_out[sh_base + idx];
        }
    }
    sync_plane();
}

/// Portable WGSL/DX12/Metal-safe tiled F32 prefill GEMM (`32x32` output tile, `32` K-tile)
/// for all canonical `.dubu-shard` v3 Row-Quad formats (`CubeDim = 16x16` or `256`).
#[cube(launch_unchecked)]
#[allow(clippy::too_many_arguments)]
fn gemm_v3_tiled_f32_kernel(
    plane_a: &[Vector<u32, Const<4>>],
    plane_b: &[Vector<u32, Const<4>>],
    scales_a: &[u32],
    scales_b: &[u32],
    x_rot: &[f32],
    out: &mut [f32],
    rows: u32,
    cols: u32,
    batch: u32,
    #[comptime] fmt_id: u32,
) {
    let tid = UNIT_POS_X as usize;
    let tx = tid % 32usize; // weight row inside 32-row tile
    let ty = tid / 32usize; // 0..8 (each thread computes 4 batch tokens: ty, ty+8, ty+16, ty+24)
    let r_base = (CUBE_POS_X as usize) * 32usize;
    let t_base = (CUBE_POS_Y as usize) * 32usize;

    let rows_u = rows as usize;
    let cols_u = cols as usize;
    let batch_u = batch as usize;
    let bpr = cols_u / 32usize;

    let mut sh_w = Shared::<[f32]>::new_slice(32usize * 33usize);
    let mut sh_x = Shared::<[f32]>::new_slice(32usize * 33usize);

    let mut acc0 = 0.0f32;
    let mut acc1 = 0.0f32;
    let mut acc2 = 0.0f32;
    let mut acc3 = 0.0f32;

    let gr = r_base + tx;
    let row_valid = gr < rows_u;
    let rq = gr / 4usize;
    let r_in_q = gr & 3usize;

    for blk in 0..bpr {
        // Load 32x32 X tile into sh_x[t_loc * 33 + k]
        for pass in 0..4usize {
            let t_loc = ty + pass * 8usize;
            let gt = t_base + t_loc;
            sh_x[t_loc * 33usize + tx] = if gt < batch_u {
                x_rot[gt * cols_u + blk * 32usize + tx]
            } else {
                0.0f32
            };
        }
        // Cooperative load/dequantize 32 weight rows x 32 K into sh_w[r_loc * 33 + k]
        if ty == 0usize {
            if row_valid {
                let vals = load_v3_block32_row(
                    plane_a, plane_b, scales_a, scales_b, rq, r_in_q, blk, bpr, fmt_id,
                );
                for k in 0..32usize {
                    sh_w[tx * 33usize + k] = vals[k];
                }
            } else {
                for k in 0..32usize {
                    sh_w[tx * 33usize + k] = 0.0f32;
                }
            }
        }
        sync_cube();

        for k in 0..32usize {
            let wv = sh_w[tx * 33usize + k];
            acc0 = fma(wv, sh_x[ty * 33usize + k], acc0);
            acc1 = fma(wv, sh_x[(ty + 8usize) * 33usize + k], acc1);
            acc2 = fma(wv, sh_x[(ty + 16usize) * 33usize + k], acc2);
            acc3 = fma(wv, sh_x[(ty + 24usize) * 33usize + k], acc3);
        }
        sync_cube();
    }

    if row_valid {
        let gt0 = t_base + ty;
        let gt1 = t_base + ty + 8usize;
        let gt2 = t_base + ty + 16usize;
        let gt3 = t_base + ty + 24usize;
        if gt0 < batch_u {
            out[gt0 * rows_u + gr] = acc0;
        }
        if gt1 < batch_u {
            out[gt1 * rows_u + gr] = acc1;
        }
        if gt2 < batch_u {
            out[gt2 * rows_u + gr] = acc2;
        }
        if gt3 < batch_u {
            out[gt3 * rows_u + gr] = acc3;
        }
    }
}

/// Wave32 `64x64x32` Apple `8x8x8` CMMA kernel for all canonical `.dubu-shard` v3 Row-Quad formats.
#[cube(launch_unchecked)]
#[allow(clippy::too_many_arguments)]
fn gemm_v3_cmma8_64x64_metal_kernel(
    plane_a: &[Vector<u32, Const<4>>],
    plane_b: &[Vector<u32, Const<4>>],
    scales_a: &[u32],
    scales_b: &[u32],
    x_rot: &[Vector<f32, Const<4>>],
    out: &mut [f32],
    rows: u32,
    cols: u32,
    batch: u32,
    #[comptime] fmt_id: u32,
) {
    let tid = UNIT_POS_X as usize;
    let p = PLANE_POS as usize;
    let lane = UNIT_POS_PLANE as usize;
    let n_tiles = CUBE_COUNT_X as usize;
    let swz = crate::gemm::swizzle_tile_packed();
    let r_base = (swz % n_tiles) * 64usize;
    let b_base = (swz / n_tiles) * 64usize;
    let batch_u = batch as usize;
    let rows_u = rows as usize;
    let cols_u = cols as usize;
    let bpr = cols_u / 32usize;
    let vec4_cols = cols_u / 4usize;

    let mut sh_x = Shared::<[f16]>::new_slice(2560usize);
    let mut sh_w = Shared::<[f16]>::new_slice(2560usize);
    let mut sh_out = Shared::<[f32]>::new_slice(512usize);

    let c00 = cmma::Matrix::<f32>::from_value(
        MatrixIdent::Accumulator,
        8usize,
        8usize,
        8usize,
        MatrixLayout::Undefined,
        0.0f32,
    );
    let c01 = cmma::Matrix::<f32>::from_value(
        MatrixIdent::Accumulator,
        8usize,
        8usize,
        8usize,
        MatrixLayout::Undefined,
        0.0f32,
    );
    let c10 = cmma::Matrix::<f32>::from_value(
        MatrixIdent::Accumulator,
        8usize,
        8usize,
        8usize,
        MatrixLayout::Undefined,
        0.0f32,
    );
    let c11 = cmma::Matrix::<f32>::from_value(
        MatrixIdent::Accumulator,
        8usize,
        8usize,
        8usize,
        MatrixLayout::Undefined,
        0.0f32,
    );
    let c20 = cmma::Matrix::<f32>::from_value(
        MatrixIdent::Accumulator,
        8usize,
        8usize,
        8usize,
        MatrixLayout::Undefined,
        0.0f32,
    );
    let c21 = cmma::Matrix::<f32>::from_value(
        MatrixIdent::Accumulator,
        8usize,
        8usize,
        8usize,
        MatrixLayout::Undefined,
        0.0f32,
    );
    let c30 = cmma::Matrix::<f32>::from_value(
        MatrixIdent::Accumulator,
        8usize,
        8usize,
        8usize,
        MatrixLayout::Undefined,
        0.0f32,
    );
    let c31 = cmma::Matrix::<f32>::from_value(
        MatrixIdent::Accumulator,
        8usize,
        8usize,
        8usize,
        MatrixLayout::Undefined,
        0.0f32,
    );

    for blk in 0..bpr {
        crate::gemm::cmma8_load_x_64x32(
            x_rot, &mut sh_x, tid, blk, b_base, batch_u, vec4_cols, 1.0f32,
        );
        if tid < 64usize {
            let gr = r_base + tid;
            if gr < rows_u {
                let rq = gr / 4usize;
                let r_in_q = gr & 3usize;
                let vals = load_v3_block32_row(
                    plane_a, plane_b, scales_a, scales_b, rq, r_in_q, blk, bpr, fmt_id,
                );
                for i in 0..32usize {
                    sh_w[tid * 40usize + i] = f16::cast_from(vals[i]);
                }
            } else {
                let z = f16::new(0.0f32);
                for i in 0..32usize {
                    sh_w[tid * 40usize + i] = z;
                }
            }
        }
        sync_cube();
        crate::gemm::cmma8_64x64_step_bk32(
            &sh_x,
            &sh_w,
            &c00,
            &c01,
            &c10,
            &c11,
            &c20,
            &c21,
            &c30,
            &c31,
            p / 4usize,
            p % 4usize,
        );
        sync_cube();
    }
    crate::gemm::store_cmma8_64x64_tiles(
        &mut sh_out,
        out,
        &c00,
        &c01,
        &c10,
        &c11,
        &c20,
        &c21,
        &c30,
        &c31,
        p,
        lane,
        b_base + (p / 4usize) * 32usize,
        r_base + (p % 4usize) * 16usize,
        batch_u,
        rows_u,
        1.0f32,
    );
}

#[allow(clippy::too_many_arguments)]
fn launch_gemm_v3(
    dev: &UmaDevice,
    plane_a: &GpuBuffer,
    plane_b: &GpuBuffer,
    scales_a: &GpuBuffer,
    scales_b: &GpuBuffer,
    x_rot: &GpuBuffer,
    out: &GpuBuffer,
    batch: usize,
    rows: usize,
    cols: usize,
    fmt_id: u32,
) {
    if dev.supports_cmma_f16_f32 && dev.plane_size_min >= 32 && cols.is_multiple_of(32) {
        let tiles_r = (rows as u32).div_ceil(64).max(1);
        let tiles_t = (batch as u32).div_ceil(64).max(1);
        unsafe {
            gemm_v3_wmma_tile16_kernel::launch_unchecked(
                &dev.client,
                CubeCount::Static(tiles_r, tiles_t, 1),
                CubeDim::new_1d(128),
                plane_a.as_vec4_arg(),
                plane_b.as_vec4_arg(),
                scales_a.as_arg(),
                scales_b.as_arg(),
                x_rot.as_vec4_arg(),
                out.as_arg(),
                rows as u32,
                cols as u32,
                batch as u32,
                fmt_id,
            );
        }
        dev.record_launch();
    } else if !dev.supports_cmma_f16_f32
        && dev.supports_cmma8_f16_f32
        && dev.profile.plane_dim == 32
        && cols.is_multiple_of(32)
        && x_rot.len.is_multiple_of(4)
    {
        // Note: on Apple M5 (`dev.supports_metal4_tensor_ops`), dispatch uses `cmma8`
        // until CubeCL exposes Metal 4 `cooperative_tensor` intrinsics.
        let tiles_r = (rows as u32).div_ceil(64).max(1);
        let tiles_t = (batch as u32).div_ceil(64).max(1);
        unsafe {
            gemm_v3_cmma8_64x64_metal_kernel::launch_unchecked(
                &dev.client,
                CubeCount::Static(tiles_r, tiles_t, 1),
                CubeDim::new_1d(256),
                plane_a.as_vec4_arg(),
                plane_b.as_vec4_arg(),
                scales_a.as_arg(),
                scales_b.as_arg(),
                x_rot.as_vec4_arg(),
                out.as_arg(),
                rows as u32,
                cols as u32,
                batch as u32,
                fmt_id,
            );
        }
        dev.record_launch();
    } else {
        let tiles_r = (rows as u32).div_ceil(32).max(1);
        let tiles_t = (batch as u32).div_ceil(32).max(1);
        unsafe {
            gemm_v3_tiled_f32_kernel::launch_unchecked(
                &dev.client,
                CubeCount::Static(tiles_r, tiles_t, 1),
                CubeDim::new_1d(256),
                plane_a.as_vec4_arg(),
                plane_b.as_vec4_arg(),
                scales_a.as_arg(),
                scales_b.as_arg(),
                x_rot.as_arg(),
                out.as_arg(),
                rows as u32,
                cols as u32,
                batch as u32,
                fmt_id,
            );
        }
        dev.record_launch();
    }
}

#[allow(clippy::too_many_arguments)]
pub fn gemm_u2_i8(
    dev: &UmaDevice,
    plane_b2: &GpuBuffer,
    scales: &GpuBuffer,
    x_rot: &GpuBuffer,
    out: &GpuBuffer,
    batch: usize,
    rows: usize,
    cols: usize,
) {
    launch_gemm_v3(
        dev, plane_b2, plane_b2, scales, scales, x_rot, out, batch, rows, cols, 0,
    );
}

#[allow(clippy::too_many_arguments)]
pub fn gemm_u3_sliced(
    dev: &UmaDevice,
    plane_b2: &GpuBuffer,
    plane_b1: &GpuBuffer,
    scales: &GpuBuffer,
    x_rot: &GpuBuffer,
    out: &GpuBuffer,
    batch: usize,
    rows: usize,
    cols: usize,
) {
    launch_gemm_v3(
        dev, plane_b2, plane_b1, scales, scales, x_rot, out, batch, rows, cols, 1,
    );
}

#[allow(clippy::too_many_arguments)]
pub fn gemm_uspq3_ldlq(
    dev: &UmaDevice,
    plane_b2: &GpuBuffer,
    plane_b1: &GpuBuffer,
    scales: &GpuBuffer,
    outliers: &GpuBuffer,
    x_rot: &GpuBuffer,
    out: &GpuBuffer,
    batch: usize,
    rows: usize,
    cols: usize,
) {
    gemm_u3_sliced(
        dev, plane_b2, plane_b1, scales, x_rot, out, batch, rows, cols,
    );
    let wg = dev.profile.plane_dim.clamp(16, 64);
    unsafe {
        uspq3_ldlq_outlier_add_kernel::launch_unchecked(
            &dev.client,
            CubeCount::Static(rows as u32, batch as u32, 1),
            CubeDim::new_1d(wg),
            outliers.as_arg(),
            x_rot.as_arg(),
            out.as_arg(),
            rows as u32,
            cols as u32,
            batch as u32,
            false,
            outliers.as_arg(),
            x_rot.as_arg(),
        );
    }
    dev.record_launch();
}

#[allow(clippy::too_many_arguments)]
pub fn gemm_ures24(
    dev: &UmaDevice,
    plane_base: &GpuBuffer,
    scales_base: &GpuBuffer,
    plane_res: &GpuBuffer,
    scales_res: &GpuBuffer,
    x_rot: &GpuBuffer,
    out: &GpuBuffer,
    batch: usize,
    rows: usize,
    cols: usize,
) {
    launch_gemm_v3(
        dev,
        plane_base,
        plane_res,
        scales_base,
        scales_res,
        x_rot,
        out,
        batch,
        rows,
        cols,
        2,
    );
}

#[allow(clippy::too_many_arguments)]
pub fn gemm_uprog45(
    dev: &UmaDevice,
    plane_b4: &GpuBuffer,
    plane_b1: &GpuBuffer,
    scales: &GpuBuffer,
    x_rot: &GpuBuffer,
    out: &GpuBuffer,
    batch: usize,
    rows: usize,
    cols: usize,
) {
    launch_gemm_v3(
        dev, plane_b4, plane_b1, scales, scales, x_rot, out, batch, rows, cols, 3,
    );
}

#[allow(clippy::too_many_arguments)]
pub fn gemm_uprog46(
    dev: &UmaDevice,
    plane_b4: &GpuBuffer,
    plane_b2: &GpuBuffer,
    scales: &GpuBuffer,
    x_rot: &GpuBuffer,
    out: &GpuBuffer,
    batch: usize,
    rows: usize,
    cols: usize,
) {
    launch_gemm_v3(
        dev, plane_b4, plane_b2, scales, scales, x_rot, out, batch, rows, cols, 4,
    );
}

#[allow(clippy::too_many_arguments)]
pub fn gemm_u8_h(
    dev: &UmaDevice,
    qs: &GpuBuffer,
    scales: &GpuBuffer,
    x_rot: &GpuBuffer,
    out: &GpuBuffer,
    batch: usize,
    rows: usize,
    cols: usize,
) {
    launch_gemm_v3(
        dev, qs, qs, scales, scales, x_rot, out, batch, rows, cols, 5,
    );
}

// ============================================================================
// 9. Asymmetric Split-K Flash-Decoding: K4V3H & K4V2H (Zero SMEM LUT, Zero QJL)
// ============================================================================

#[cube]
fn read_kv_q4h_elem_v3(cache: &[u32], row_base: usize, scale_words: usize, d: usize) -> f32 {
    let b = d / 32usize;
    let s_word = cache[row_base + b / 4usize];
    let s_byte = (s_word >> (((b % 4usize) * 8usize) as u32)) & 0xFFu32;
    let scale = unpack_ue5m3(s_byte);
    let idx = d % 32usize;
    let word = cache[row_base + scale_words + b * 4usize + (idx % 16usize) / 4usize];
    let byte = (word >> ((((idx % 16usize) % 4usize) * 8usize) as u32)) & 0xFFu32;
    let nib = select(idx < 16usize, byte & 0x0Fu32, byte >> 4u32);
    f32::cast_from(i32::cast_from(nib) - 8i32) * scale
}

#[cube]
fn read_kv_q3h_elem(cache: &[u32], row_base: usize, scale_words: usize, d: usize) -> f32 {
    let b = d / 32usize;
    let g = b / 4usize;
    let s_word = cache[row_base + g / 4usize];
    let s_byte = (s_word >> (((g % 4usize) * 8usize) as u32)) & 0xFFu32;
    let scale = unpack_ue5m3(s_byte);
    let idx = (d % 32usize) as u32;
    let p_base = row_base + scale_words + b * 3usize;
    let c = (((cache[p_base] >> idx) & 1u32) << 2u32)
        | (((cache[p_base + 1usize] >> idx) & 1u32) << 1u32)
        | ((cache[p_base + 2usize] >> idx) & 1u32);
    kv_q3_centroid_reg(c) * scale
}

#[cube]
fn read_kv_q2h_elem(cache: &[u32], row_base: usize, scale_words: usize, d: usize) -> f32 {
    let b = d / 32usize;
    let g = b / 4usize;
    let s_word = cache[row_base + g / 4usize];
    let s_byte = (s_word >> (((g % 4usize) * 8usize) as u32)) & 0xFFu32;
    let scale = unpack_ue5m3(s_byte);
    let idx = (d % 32usize) as u32;
    let p_base = row_base + scale_words + b * 2usize;
    let c = (((cache[p_base] >> idx) & 1u32) << 1u32) | ((cache[p_base + 1usize] >> idx) & 1u32);
    kv_q2_centroid_reg(c) * scale
}

#[cube(launch_unchecked)]
#[allow(clippy::too_many_arguments)]
fn flash_attention_kv_asym_split_kernel(
    q_rot: &[f32],
    block_table: &[u32],
    k_cache: &[u32],
    v_cache: &[u32],
    partial_out: &mut [f32],
    partial_ml: &mut [f32],
    pos_start: u32,
    n_heads: u32,
    n_kv_heads: u32,
    head_dim: u32,
    block_size: u32,
    k_row_stride_u32: u32,
    v_row_stride_u32: u32,
    scale: f32,
    n_splits: u32,
    #[comptime] v_bits: u32,
) {
    let b = CUBE_POS_X as usize;
    let h = CUBE_POS_Y as usize;
    let sp = CUBE_POS_Z as usize;
    let tid = UNIT_POS_X as usize;
    let pdim = CUBE_DIM_X as usize;
    let hd = head_dim as usize;
    let nh = n_heads as usize;
    let nkv = n_kv_heads as usize;
    let kv_h = h / (nh / nkv);
    let kv_len = (pos_start as usize) + b + 1usize;
    let splits_u = n_splits as usize;

    let chunk = kv_len.div_ceil(splits_u);
    let sp_start = (sp * chunk).min(kv_len);
    let sp_end = ((sp + 1usize) * chunk).min(kv_len);

    let k_scale_words = (hd / 32usize).div_ceil(4usize);
    let v_scale_words = hd.div_ceil(128usize).div_ceil(4usize);

    let q_base = (b * nh + h) * hd;
    let mut sh_q = Shared::<[f32]>::new_slice(512usize);
    let mut sh_acc = Shared::<[f32]>::new_slice(512usize);
    let mut d = tid;
    while d < hd {
        sh_q[d] = q_rot[q_base + d];
        sh_acc[d] = 0.0f32;
        d += pdim;
    }

    let mut m_i = f32::new(-1.0e30_f32);
    let mut l_i = f32::new(0.0f32);

    for t in sp_start..sp_end {
        let blk_idx = t / (block_size as usize);
        let slot = t % (block_size as usize);
        let phys_blk = block_table[blk_idx] as usize;
        let slot_head = (phys_blk * (block_size as usize) + slot) * nkv + kv_h;
        let k_row_base = slot_head * (k_row_stride_u32 as usize);
        let v_row_base = slot_head * (v_row_stride_u32 as usize);

        let mut local_dot = 0.0f32;
        let mut dk = tid;
        while dk < hd {
            local_dot += sh_q[dk] * read_kv_q4h_elem_v3(k_cache, k_row_base, k_scale_words, dk);
            dk += pdim;
        }

        let score = plane_sum(local_dot) * scale;
        let m_new = f32::max(m_i, score);
        let alpha = f32::exp(m_i - m_new);
        let p = f32::exp(score - m_new);

        let mut dv = tid;
        while dv < hd {
            let v_val = if comptime!(v_bits == 2u32) {
                read_kv_q2h_elem(v_cache, v_row_base, v_scale_words, dv)
            } else {
                read_kv_q3h_elem(v_cache, v_row_base, v_scale_words, dv)
            };
            sh_acc[dv] = sh_acc[dv] * alpha + p * v_val;
            dv += pdim;
        }
        l_i = l_i * alpha + p;
        m_i = m_new;
    }

    let bh = b * nh + h;
    if tid == 0usize {
        let ml_base = (bh * splits_u + sp) * 2usize;
        partial_ml[ml_base] = m_i;
        partial_ml[ml_base + 1usize] = l_i;
    }
    let p_base = (bh * splits_u + sp) * hd;
    let mut dw = tid;
    while dw < hd {
        partial_out[p_base + dw] = sh_acc[dw];
        dw += pdim;
    }
}

#[cube(launch_unchecked)]
fn flash_attention_kv_asym_reduce_kernel(
    partial_out: &[f32],
    partial_ml: &[f32],
    out: &mut [f32],
    n_heads: u32,
    head_dim: u32,
    n_splits: u32,
) {
    let b = CUBE_POS_X as usize;
    let h = CUBE_POS_Y as usize;
    let tid = UNIT_POS_X as usize;
    let pdim = CUBE_DIM_X as usize;
    let hd = head_dim as usize;
    let nh = n_heads as usize;
    let splits_u = n_splits as usize;
    let bh = b * nh + h;

    let mut m_max = f32::new(-1.0e30_f32);
    for sp in 0..splits_u {
        let ml_base = (bh * splits_u + sp) * 2usize;
        let l_sp = partial_ml[ml_base + 1usize];
        if l_sp > 0.0f32 {
            m_max = f32::max(m_max, partial_ml[ml_base]);
        }
    }

    let mut sum_l = 0.0f32;
    for sp in 0..splits_u {
        let ml_base = (bh * splits_u + sp) * 2usize;
        let m_sp = partial_ml[ml_base];
        let l_sp = partial_ml[ml_base + 1usize];
        if l_sp > 0.0f32 {
            sum_l += f32::exp(m_sp - m_max) * l_sp;
        }
    }

    let o_base = bh * hd;
    let inv_l = 1.0f32 / sum_l;
    let mut d = tid;
    while d < hd {
        let mut acc = 0.0f32;
        for sp in 0..splits_u {
            let ml_base = (bh * splits_u + sp) * 2usize;
            let m_sp = partial_ml[ml_base];
            let l_sp = partial_ml[ml_base + 1usize];
            if l_sp > 0.0f32 {
                let w = f32::exp(m_sp - m_max);
                let p_base = (bh * splits_u + sp) * hd;
                acc += w * partial_out[p_base + d];
            }
        }
        out[o_base + d] = acc * inv_l;
        d += pdim;
    }
}

#[allow(clippy::too_many_arguments)]
fn launch_flash_attention_asym_split(
    dev: &UmaDevice,
    q_rot: &GpuBuffer,
    block_table: &GpuBuffer,
    k_cache: &GpuBuffer,
    v_cache: &GpuBuffer,
    partial_out: &GpuBuffer,
    partial_ml: &GpuBuffer,
    out_rot: &GpuBuffer,
    batch: usize,
    pos_start: usize,
    n_heads: usize,
    n_kv_heads: usize,
    head_dim: usize,
    block_size: usize,
    k_row_stride_u32: usize,
    v_row_stride_u32: usize,
    scale: f32,
    n_splits: usize,
    v_bits: u32,
) {
    let cube_dim = dev.profile.plane_dim.max(32);
    unsafe {
        flash_attention_kv_asym_split_kernel::launch_unchecked(
            &dev.client,
            CubeCount::Static(batch as u32, n_heads as u32, n_splits as u32),
            CubeDim::new_1d(cube_dim),
            q_rot.as_arg(),
            block_table.as_arg(),
            k_cache.as_arg(),
            v_cache.as_arg(),
            partial_out.as_arg(),
            partial_ml.as_arg(),
            pos_start as u32,
            n_heads as u32,
            n_kv_heads as u32,
            head_dim as u32,
            block_size as u32,
            k_row_stride_u32 as u32,
            v_row_stride_u32 as u32,
            scale,
            n_splits as u32,
            v_bits,
        );
        flash_attention_kv_asym_reduce_kernel::launch_unchecked(
            &dev.client,
            CubeCount::Static(batch as u32, n_heads as u32, 1),
            CubeDim::new_1d(cube_dim),
            partial_out.as_arg(),
            partial_ml.as_arg(),
            out_rot.as_arg(),
            n_heads as u32,
            head_dim as u32,
            n_splits as u32,
        );
    }
    dev.record_launch();
    dev.record_launch();
}

/// Asymmetric Split-K Flash-Decoding (`K = KV_Q4_H`, `V = KV_Q3_H`).
#[allow(clippy::too_many_arguments)]
pub fn flash_attention_kv_k4v3h_split(
    dev: &UmaDevice,
    q_rot: &GpuBuffer,
    block_table: &GpuBuffer,
    k_cache: &GpuBuffer,
    v_cache: &GpuBuffer,
    partial_out: &GpuBuffer,
    partial_ml: &GpuBuffer,
    out_rot: &GpuBuffer,
    batch: usize,
    pos_start: usize,
    n_heads: usize,
    n_kv_heads: usize,
    head_dim: usize,
    block_size: usize,
    k_row_stride_u32: usize,
    v_row_stride_u32: usize,
    scale: f32,
    n_splits: usize,
) {
    launch_flash_attention_asym_split(
        dev,
        q_rot,
        block_table,
        k_cache,
        v_cache,
        partial_out,
        partial_ml,
        out_rot,
        batch,
        pos_start,
        n_heads,
        n_kv_heads,
        head_dim,
        block_size,
        k_row_stride_u32,
        v_row_stride_u32,
        scale,
        n_splits,
        3,
    );
}

/// Asymmetric Split-K Flash-Decoding (`K = KV_Q4_H`, `V = KV_Q2_H`).
#[allow(clippy::too_many_arguments)]
pub fn flash_attention_kv_k4v2h_split(
    dev: &UmaDevice,
    q_rot: &GpuBuffer,
    block_table: &GpuBuffer,
    k_cache: &GpuBuffer,
    v_cache: &GpuBuffer,
    partial_out: &GpuBuffer,
    partial_ml: &GpuBuffer,
    out_rot: &GpuBuffer,
    batch: usize,
    pos_start: usize,
    n_heads: usize,
    n_kv_heads: usize,
    head_dim: usize,
    block_size: usize,
    k_row_stride_u32: usize,
    v_row_stride_u32: usize,
    scale: f32,
    n_splits: usize,
) {
    launch_flash_attention_asym_split(
        dev,
        q_rot,
        block_table,
        k_cache,
        v_cache,
        partial_out,
        partial_ml,
        out_rot,
        batch,
        pos_start,
        n_heads,
        n_kv_heads,
        head_dim,
        block_size,
        k_row_stride_u32,
        v_row_stride_u32,
        scale,
        n_splits,
        2,
    );
}
