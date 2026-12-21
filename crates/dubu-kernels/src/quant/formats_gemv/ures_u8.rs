use super::super::*;
use super::{dot4_codes_f32, gemv_u2_i8, i8_low_to_i32};
use crate::backend::{Device, GpuBuffer};

// ============================================================================
// 4. U_RES24 (4.50 bpw full & 2.25 bpw decoupled draft)
// ============================================================================

#[cube(launch_unchecked)]
#[allow(clippy::too_many_arguments)]
pub(crate) fn gemv_ures24_rowquad_kernel(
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
    dev: &Device,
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
    dev: &Device,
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
pub(crate) fn gemv_ures24_q8_1_dp4a_kernel(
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
    dev: &Device,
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
// 6. U8_H (8.25 bpw) — Row-Quad vec4<u32> Direct Signed INT8 GEMV
// ============================================================================

#[cube(launch_unchecked)]
pub(crate) fn gemv_u8_h_rowquad_kernel(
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
pub(crate) fn gemv_u8_h_q8_1_dp4a_kernel(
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
    dev: &Device,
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
    dev: &Device,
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
