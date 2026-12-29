use super::super::*;
use super::{dot4_codes_f32, i8_low_to_i32};
use crate::kernels::backend::{Device, GpuBuffer};

// 1. U2_I8 (2.25 bpw) & U2_I8_64 (2.125 bpw) — Row-Quad vec4<u32> GEMV

#[cube(launch_unchecked)]
#[allow(clippy::too_many_arguments)]
pub(crate) fn gemv_u2_i8_rowquad_kernel(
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
pub(crate) fn gemv_u2_i8_q8_1_dp4a_kernel(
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
    dev: &Device,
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
    dev: &Device,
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
    dev: &Device,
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
    #[cfg(all(feature = "hip", target_os = "linux"))]
    if (std::env::var_os("DUBU_DEV_HIPRTC_GEMV").is_some() || (rows <= 64 && cols >= 4096))
        && cols.is_multiple_of(32)
        && plane_b2.len.is_multiple_of(4)
        && x_qs.len.is_multiple_of(4)
        && crate::kernels::hiprtc::try_gemv_u3_u2_sdot4(
            dev, plane_b2, plane_b2, scales, x_qs, x_scales, x_sums, out, rows, cols, false,
            group64, false,
        )
    {
        return;
    }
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
// 2. U3_SLICED (3.25 bpw, full & 2b prefix) — Row-Quad vec4<u32> GEMV

#[cube(launch_unchecked)]
#[allow(clippy::too_many_arguments)]
pub(crate) fn gemv_u3_sliced_rowquad_kernel(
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
pub(crate) fn gemv_u3_sliced_q8_1_dp4a_kernel(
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
    dev: &Device,
    plane_b2: &GpuBuffer,
    plane_b1: &GpuBuffer,
    scales: &GpuBuffer,
    x_rot: &GpuBuffer,
    out: &GpuBuffer,
    rows: usize,
    cols: usize,
    prefix_2bit: bool,
) {
    if crate::kernels::metal::try_gemv_u3_sliced_metal(
        dev,
        plane_b2,
        plane_b1,
        scales,
        x_rot,
        out,
        rows,
        cols,
        prefix_2bit,
    ) {
        return;
    }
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
    dev: &Device,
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
    #[cfg(all(feature = "hip", target_os = "linux"))]
    if (std::env::var_os("DUBU_DEV_HIPRTC_GEMV").is_some() || (rows <= 64 && cols >= 4096))
        && cols.is_multiple_of(32)
        && plane_b2.len.is_multiple_of(4)
        && plane_b1.len.is_multiple_of(4)
        && x_qs.len.is_multiple_of(4)
        && crate::kernels::hiprtc::try_gemv_u3_u2_sdot4(
            dev,
            plane_b2,
            plane_b1,
            scales,
            x_qs,
            x_scales,
            x_sums,
            out,
            rows,
            cols,
            true,
            false,
            prefix_2bit,
        )
    {
        return;
    }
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
// 3. U_SPQ3_LDLQ Sparse BF16 Rotated Rescue Kernel (Zero Branch Divergence)

/// Zero-SMEM `plane_sum` sparse rotated BF16 residual adder (`16` entries/row, token-tiled).
#[cube(launch_unchecked)]
pub(crate) fn uspq3_ldlq_outlier_add_kernel(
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
    let tok_start = (CUBE_POS_Y * 32u32) as usize;
    let lane = UNIT_POS_PLANE as usize;
    let rows_u = rows as usize;
    let cols_u = cols as usize;
    let batch_u = batch as usize;
    let bpr = cols_u / 32usize;

    let mut col = 0usize;
    let mut delta = 0.0f32;
    let fast_lane = PLANE_DIM >= 16u32;
    let active_lane = fast_lane && row < rows_u && lane < 16usize;
    if active_lane {
        let entry = outliers[row * 16usize + lane];
        col = (entry & 0xFFFFu32) as usize;
        delta = unpack_bf16_hi(entry);
    }

    let tok_end = if tok_start + 32usize < batch_u {
        tok_start + 32usize
    } else {
        batch_u
    };
    let mut tok = tok_start;
    while tok < tok_end {
        let mut val = 0.0f32;
        if fast_lane {
            if active_lane && col < cols_u && delta != 0.0f32 {
                let xv = if comptime!(is_q8) {
                    let blk = tok * bpr + (col / 32usize);
                    let idx_in_b = col % 32usize;
                    let word = x_qs[blk * 8usize + (idx_in_b / 4usize)];
                    let qi = i8_low_to_i32(word >> ((idx_in_b % 4usize) * 8usize) as u32);
                    f32::cast_from(qi) * x_scales[blk]
                } else {
                    x_rot[tok * cols_u + col]
                };
                val = delta * xv;
            }
        } else if row < rows_u {
            let plane_stride = PLANE_DIM as usize;
            let mut idx = lane;
            while idx < 16usize {
                let entry = outliers[row * 16usize + idx];
                let c = (entry & 0xFFFFu32) as usize;
                let d = unpack_bf16_hi(entry);
                if c < cols_u && d != 0.0f32 {
                    let xv = if comptime!(is_q8) {
                        let blk = tok * bpr + (c / 32usize);
                        let idx_in_b = c % 32usize;
                        let word = x_qs[blk * 8usize + (idx_in_b / 4usize)];
                        let qi = i8_low_to_i32(word >> ((idx_in_b % 4usize) * 8usize) as u32);
                        f32::cast_from(qi) * x_scales[blk]
                    } else {
                        x_rot[tok * cols_u + c]
                    };
                    val += d * xv;
                }
                idx += plane_stride;
            }
        }
        let tot = plane_sum(val);
        if row < rows_u && UNIT_POS_PLANE == 0u32 {
            out[tok * rows_u + row] += tot;
        }
        tok += 1usize;
    }
}
#[allow(clippy::too_many_arguments)]
pub(crate) fn launch_uspq3_ldlq_outlier_add(
    dev: &Device,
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
    if batch == 0 || rows == 0 {
        return;
    }
    #[cfg(all(feature = "hip", target_os = "linux"))]
    if !is_q8
        && batch >= 2
        && dev.profile.backend_name == "rocm-hip"
        && dev.recipe_coalesced_dq3x_outlier()
        && dev.recipe_hiprtc_gemv_policy() != crate::core::HiprtcGemvPolicy::Off
        && std::env::var_os("DUBU_DEV_NO_HIPRTC_GEMV").is_none()
        && crate::kernels::hiprtc::try_uspq3_outlier_add_f32(
            dev,
            outliers,
            x_rot_or_scales,
            out,
            rows,
            cols,
            batch,
        )
    {
        return;
    }
    let plane_dim = dev.profile.plane_dim.max(16);
    let cube_dim = dev.cube_dim_1d(64u32.max(plane_dim));
    let n_planes = (cube_dim / plane_dim).max(1);
    let cubes_x = (rows as u32).div_ceil(n_planes).max(1);
    let cubes_y = (batch as u32).div_ceil(32).max(1);
    unsafe {
        uspq3_ldlq_outlier_add_kernel::launch_unchecked(
            &dev.client,
            CubeCount::Static(cubes_x, cubes_y, 1),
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
    dev: &Device,
    plane_b2: &GpuBuffer,
    plane_b1: &GpuBuffer,
    scales: &GpuBuffer,
    outliers: &GpuBuffer,
    x_rot: &GpuBuffer,
    out: &GpuBuffer,
    rows: usize,
    cols: usize,
) {
    if crate::kernels::metal::try_gemv_uspq3_ldlq_metal(
        dev, plane_b2, plane_b1, scales, outliers, x_rot, out, rows, cols,
    ) {
        return;
    }
    gemv_u3_sliced(
        dev, plane_b2, plane_b1, scales, x_rot, out, rows, cols, false,
    );
    launch_uspq3_ldlq_outlier_add(
        dev, outliers, x_rot, out, rows, cols, 1, false, outliers, x_rot,
    );
}
#[allow(clippy::too_many_arguments)]
pub fn gemv_uspq3_ldlq_q8_1_dp4a(
    dev: &Device,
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
    #[cfg(all(feature = "hip", target_os = "linux"))]
    if dev.profile.backend_name == "rocm-hip"
        && dev.recipe_hiprtc_gemv_policy() != crate::core::HiprtcGemvPolicy::Off
        && std::env::var_os("DUBU_DEV_NO_HIPRTC_GEMV").is_none()
        && crate::kernels::hiprtc::try_gemv_uspq3_sdot4(
            dev, plane_b2, plane_b1, scales, outliers, x_qs, x_scales, x_sums, out, rows, cols,
        )
    {
        return;
    }
    gemv_u3_sliced_q8_1_dp4a(
        dev, plane_b2, plane_b1, scales, x_qs, x_scales, x_sums, out, rows, cols, false,
    );
    launch_uspq3_ldlq_outlier_add(
        dev, outliers, scales, out, rows, cols, 1, true, x_qs, x_scales,
    );
}
