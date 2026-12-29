use super::super::*;
use super::dot4_codes_f32;
use crate::kernels::backend::{Device, GpuBuffer};

// 5. U_PROG45 (5.25 bpw) & U_PROG46 (6.25 bpw) — Row-Quad vec4<u32> GEMV

#[cube(launch_unchecked)]
#[allow(clippy::too_many_arguments)]
pub(crate) fn gemv_uprog45_rowquad_kernel(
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
pub(crate) fn gemv_uprog45_q8_1_dp4a_kernel(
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
/// Row-pair (`2` rows/plane, `vec2<u32>` loads) `U_PROG45` decode GEMV for Apple M4 Metal occupancy.
#[cube(launch_unchecked)]
#[allow(clippy::too_many_arguments)]
pub(crate) fn gemv_uprog45_rowpair_kernel(
    plane_b4: &[Vector<u32, Const<2>>],
    plane_b1: &[Vector<u32, Const<2>>],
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
        let s_sh = (sub * 16usize) as u32;
        let mut b_idx = lane;
        while b_idx < bpr {
            let base = rq * bpr + b_idx;
            let sp = scales[base] >> s_sh;
            let s0 = unpack_ue5m3(sp);
            let s1 = unpack_ue5m3(sp >> 8u32);
            let v1 = plane_b1[base * 2usize + sub];
            let m0 = v1.extract(0usize);
            let m1 = v1.extract(1usize);
            let mut d0 = 0.0f32;
            let mut d1 = 0.0f32;
            let mut sum_x = 0.0f32;

            #[unroll]
            for chunk in 0..4usize {
                let v4 = plane_b4[(base * 4usize + chunk) * 2usize + sub];
                let w0 = v4.extract(0usize);
                let w1 = v4.extract(1usize);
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
                    } else {
                        let l0 = m0 >> sh1;
                        let l1 = m1 >> sh1;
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
                    }
                }
            }
            if comptime!(prefix_4bit) {
                let x_bias = 15.0f32 * sum_x;
                acc0 = fma(s0, fma(2.0f32, d0, -x_bias), acc0);
                acc1 = fma(s1, fma(2.0f32, d1, -x_bias), acc1);
            } else {
                let x_bias = 15.5f32 * sum_x;
                acc0 = fma(s0, d0 - x_bias, acc0);
                acc1 = fma(s1, d1 - x_bias, acc1);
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
    dev: &Device,
    plane_b4: &GpuBuffer,
    plane_b1: &GpuBuffer,
    scales: &GpuBuffer,
    x_rot: &GpuBuffer,
    out: &GpuBuffer,
    rows: usize,
    cols: usize,
    prefix_4bit: bool,
) {
    if crate::kernels::metal::try_gemv_uprog45_metal(
        dev,
        plane_b4,
        plane_b1,
        scales,
        x_rot,
        out,
        rows,
        cols,
        prefix_4bit,
    ) {
        return;
    }
    if dev.profile.backend_name == "metal-native"
        && plane_b4.len.is_multiple_of(2)
        && plane_b1.len.is_multiple_of(2)
    {
        static CFG: std::sync::OnceLock<(u32, u32)> = std::sync::OnceLock::new();
        let (rpp, cdim) = *CFG.get_or_init(|| {
            let r = std::env::var("DUBU_METAL_UPROG_RPP")
                .ok()
                .and_then(|s| s.trim().parse::<u32>().ok())
                .filter(|&v| v == 2 || v == 4)
                .unwrap_or(2);
            let c = std::env::var("DUBU_METAL_UPROG_CDIM")
                .ok()
                .and_then(|s| s.trim().parse::<u32>().ok())
                .filter(|&v| matches!(v, 64 | 128 | 256 | 512))
                .unwrap_or(256);
            (r, c)
        });
        let (cube_dim, cubes_x, cubes_y) = rq_grid_cdim(dev, rows.div_ceil(rpp as usize), cdim);
        if rpp == 2 {
            unsafe {
                gemv_uprog45_rowpair_kernel::launch_unchecked(
                    &dev.client,
                    CubeCount::Static(cubes_x, cubes_y, 1),
                    CubeDim::new_1d(cube_dim),
                    plane_b4.as_vec2_arg(),
                    plane_b1.as_vec2_arg(),
                    scales.as_arg(),
                    x_rot.as_vec4_arg(),
                    out.as_arg(),
                    rows as u32,
                    cols as u32,
                    cubes_x,
                    prefix_4bit,
                    true,
                );
            }
            dev.record_launch();
            return;
        }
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
                true,
            );
        }
        dev.record_launch();
        return;
    }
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
pub(crate) fn gemv_uprog45_q8_1_dp4a_mw_kernel(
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
    dev: &Device,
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
    dev: &Device,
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
pub(crate) fn gemv_uprog46_rowquad_kernel(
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
pub(crate) fn gemv_uprog46_q8_1_dp4a_kernel(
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
/// Row-pair (`2` rows/plane, `vec2<u32>` loads) `U_PROG46` decode GEMV for Apple M4 Metal occupancy.
#[cube(launch_unchecked)]
#[allow(clippy::too_many_arguments)]
pub(crate) fn gemv_uprog46_rowpair_kernel(
    plane_b4: &[Vector<u32, Const<2>>],
    plane_b2: &[Vector<u32, Const<2>>],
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
        let s_sh = (sub * 16usize) as u32;
        let mut b_idx = lane;
        while b_idx < bpr {
            let base = rq * bpr + b_idx;
            let sp = scales[base] >> s_sh;
            let s0 = unpack_ue5m3(sp);
            let s1 = unpack_ue5m3(sp >> 8u32);
            let mut d0 = 0.0f32;
            let mut d1 = 0.0f32;
            let mut sum_x = 0.0f32;

            #[unroll]
            for half in 0..2usize {
                let v2 = plane_b2[(base * 2usize + half) * 2usize + sub];
                let l0 = v2.extract(0usize);
                let l1 = v2.extract(1usize);
                #[unroll]
                for c_sub in 0..2usize {
                    let chunk = half * 2usize + c_sub;
                    let v4 = plane_b4[(base * 4usize + chunk) * 2usize + sub];
                    let w0 = v4.extract(0usize);
                    let w1 = v4.extract(1usize);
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
                        } else if comptime!(prefix_bits == 5u32) {
                            let m0 = l0 >> sh2;
                            let m1 = l1 >> sh2;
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
                        } else {
                            let m0 = l0 >> sh2;
                            let m1 = l1 >> sh2;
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
                        }
                    }
                }
            }
            if comptime!(prefix_bits <= 4u32) {
                let x_bias = 30.0f32 * sum_x;
                acc0 = fma(s0, fma(4.0f32, d0, -x_bias), acc0);
                acc1 = fma(s1, fma(4.0f32, d1, -x_bias), acc1);
            } else if comptime!(prefix_bits == 5u32) {
                let x_bias = 31.0f32 * sum_x;
                acc0 = fma(s0, fma(2.0f32, d0, -x_bias), acc0);
                acc1 = fma(s1, fma(2.0f32, d1, -x_bias), acc1);
            } else {
                let x_bias = 31.5f32 * sum_x;
                acc0 = fma(s0, d0 - x_bias, acc0);
                acc1 = fma(s1, d1 - x_bias, acc1);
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
    dev: &Device,
    plane_b4: &GpuBuffer,
    plane_b2: &GpuBuffer,
    scales: &GpuBuffer,
    x_rot: &GpuBuffer,
    out: &GpuBuffer,
    rows: usize,
    cols: usize,
    prefix_bits: u8,
) {
    if crate::kernels::metal::try_gemv_uprog46_metal(
        dev,
        plane_b4,
        plane_b2,
        scales,
        x_rot,
        out,
        rows,
        cols,
        prefix_bits,
    ) {
        return;
    }
    let pb = (prefix_bits as u32).clamp(4, 6);
    if dev.profile.backend_name == "metal-native"
        && plane_b4.len.is_multiple_of(2)
        && plane_b2.len.is_multiple_of(2)
    {
        static CFG: std::sync::OnceLock<(u32, u32)> = std::sync::OnceLock::new();
        let (rpp, cdim) = *CFG.get_or_init(|| {
            let r = std::env::var("DUBU_METAL_UPROG_RPP")
                .ok()
                .and_then(|s| s.trim().parse::<u32>().ok())
                .filter(|&v| v == 2 || v == 4)
                .unwrap_or(2);
            let c = std::env::var("DUBU_METAL_UPROG_CDIM")
                .ok()
                .and_then(|s| s.trim().parse::<u32>().ok())
                .filter(|&v| matches!(v, 64 | 128 | 256 | 512))
                .unwrap_or(256);
            (r, c)
        });
        let (cube_dim, cubes_x, cubes_y) = rq_grid_cdim(dev, rows.div_ceil(rpp as usize), cdim);
        if rpp == 2 {
            unsafe {
                gemv_uprog46_rowpair_kernel::launch_unchecked(
                    &dev.client,
                    CubeCount::Static(cubes_x, cubes_y, 1),
                    CubeDim::new_1d(cube_dim),
                    plane_b4.as_vec2_arg(),
                    plane_b2.as_vec2_arg(),
                    scales.as_arg(),
                    x_rot.as_vec4_arg(),
                    out.as_arg(),
                    rows as u32,
                    cols as u32,
                    cubes_x,
                    pb,
                    true,
                );
            }
            dev.record_launch();
            return;
        }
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
                true,
            );
        }
        dev.record_launch();
        return;
    }
    let row_quads = rows.div_ceil(4);
    let (cube_dim, cubes_x, cubes_y) = rq_grid(dev, row_quads);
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
pub(crate) fn dot_uprog46_row_block_q8_1(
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
#[allow(clippy::too_many_arguments)]
pub fn gemv_uprog46_q8_1_dp4a(
    dev: &Device,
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
