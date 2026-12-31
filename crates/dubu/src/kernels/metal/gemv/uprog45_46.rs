use super::*;

/// Apple Silicon `metal-native` `U_PROG45` (`DQ5`) row-quad (`4` rows/simdgroup) decode GEMV
/// using 100%-coalesced 128-bit `uint4`/`float4` loads, SIMD `float4` FMA, and conditional
/// `plane_b1` skipping in 4-bit prefix mode.
#[cube(launch_unchecked)]
#[allow(clippy::too_many_arguments)]
pub(crate) fn gemv_uprog45_rowquad_vec4_metal_kernel(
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
            let base = rq * bpr + b_idx;
            let sp = scales[base];
            let s0 = unpack_ue5m3(sp);
            let s1 = unpack_ue5m3(sp >> 8u32);
            let s2 = unpack_ue5m3(sp >> 16u32);
            let s3 = unpack_ue5m3(sp >> 24u32);

            let mut m0 = 0u32;
            let mut m1 = 0u32;
            let mut m2 = 0u32;
            let mut m3 = 0u32;
            if comptime!(!prefix_4bit) {
                let v1 = plane_b1[base];
                m0 = v1.extract(0usize);
                m1 = v1.extract(1usize);
                m2 = v1.extract(2usize);
                m3 = v1.extract(3usize);
            }

            let mut d0 = 0.0f32;
            let mut d1 = 0.0f32;
            let mut d2 = 0.0f32;
            let mut d3 = 0.0f32;
            let mut sum_x = 0.0f32;

            #[unroll]
            for chunk in 0..4usize {
                let v4 = plane_b4[base * 4usize + chunk];
                let w0 = v4.extract(0usize);
                let w1 = v4.extract(1usize);
                let w2 = v4.extract(2usize);
                let w3 = v4.extract(3usize);
                let xb = b_idx * 8usize + chunk * 2usize;

                #[unroll]
                for half_c in 0..2usize {
                    let xv = x_rot[xb + half_c];
                    sum_x += hsum_vec4(xv);
                    let sh4 = (half_c * 16usize) as u32;
                    if comptime!(prefix_4bit) {
                        d0 = dot4_u4_scalar(w0 >> sh4, xv, d0);
                        d1 = dot4_u4_scalar(w1 >> sh4, xv, d1);
                        d2 = dot4_u4_scalar(w2 >> sh4, xv, d2);
                        d3 = dot4_u4_scalar(w3 >> sh4, xv, d3);
                    } else {
                        let sh1 = (chunk * 8usize + half_c * 4usize) as u32;
                        d0 = dot4_u5_scalar(w0 >> sh4, m0 >> sh1, xv, d0);
                        d1 = dot4_u5_scalar(w1 >> sh4, m1 >> sh1, xv, d1);
                        d2 = dot4_u5_scalar(w2 >> sh4, m2 >> sh1, xv, d2);
                        d3 = dot4_u5_scalar(w3 >> sh4, m3 >> sh1, xv, d3);
                    }
                }
            }

            if comptime!(prefix_4bit) {
                let x_bias = 15.0f32 * sum_x;
                acc0 = fma(s0, fma(2.0f32, d0, -x_bias), acc0);
                acc1 = fma(s1, fma(2.0f32, d1, -x_bias), acc1);
                acc2 = fma(s2, fma(2.0f32, d2, -x_bias), acc2);
                acc3 = fma(s3, fma(2.0f32, d3, -x_bias), acc3);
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

/// Apple Silicon `metal-native` `U_PROG45` (`DQ5`) row-pair (`2` rows/simdgroup) decode GEMV
/// with `float4` SIMD FMA and conditional `plane_b1` skipping.
#[cube(launch_unchecked)]
#[allow(clippy::too_many_arguments)]
pub(crate) fn gemv_uprog45_rowpair_vec4_metal_kernel(
    plane_b4: &[Vector<u32, Const<2>>],
    plane_b1: &[Vector<u32, Const<2>>],
    scales: &[u32],
    x_rot: &[Vector<f32, Const<4>>],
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
        let s_sh = (sub * 16usize) as u32;
        let mut b_idx = lane;
        while b_idx < bpr {
            let base = rq * bpr + b_idx;
            let sp = scales[base] >> s_sh;
            let s0 = unpack_ue5m3(sp);
            let s1 = unpack_ue5m3(sp >> 8u32);

            let mut m0 = 0u32;
            let mut m1 = 0u32;
            if comptime!(!prefix_4bit) {
                let v1 = plane_b1[base * 2usize + sub];
                m0 = v1.extract(0usize);
                m1 = v1.extract(1usize);
            }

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
                    sum_x += hsum_vec4(xv);
                    let sh4 = (half_c * 16usize) as u32;
                    if comptime!(prefix_4bit) {
                        d0 = dot4_u4_scalar(w0 >> sh4, xv, d0);
                        d1 = dot4_u4_scalar(w1 >> sh4, xv, d1);
                    } else {
                        let sh1 = (chunk * 8usize + half_c * 4usize) as u32;
                        d0 = dot4_u5_scalar(w0 >> sh4, m0 >> sh1, xv, d0);
                        d1 = dot4_u5_scalar(w1 >> sh4, m1 >> sh1, xv, d1);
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

/// Launch the vectorized Apple Silicon Metal `U_PROG45` (`DQ5`) decode GEMV when eligible.
#[allow(clippy::too_many_arguments)]
pub fn try_gemv_uprog45_metal(
    dev: &Device,
    plane_b4: &GpuBuffer,
    plane_b1: &GpuBuffer,
    scales: &GpuBuffer,
    x_rot: &GpuBuffer,
    out: &GpuBuffer,
    rows: usize,
    cols: usize,
    prefix_4bit: bool,
) -> bool {
    if dev.profile.backend_name != "metal-native"
        || dev.profile.plane_dim != 32
        || !cols.is_multiple_of(32)
        || !plane_b4.len.is_multiple_of(4)
        || !plane_b1.len.is_multiple_of(4)
        || !x_rot.len.is_multiple_of(4)
    {
        return false;
    }
    let (enabled, rpp_override, cdim_override) = metal_dq_gemv_cfg();
    if !enabled {
        return false;
    }
    // Live Apple M4 A/B confirms rpp=2 (low register footprint, 2x simdgroup grid) beats rpp=4
    // by 1.4x-2.3x across DQ3X/DQ5/DQ6 (reaching 81.5-91.7 GB/s on M4).
    let rpp = rpp_override.unwrap_or(2);
    let cdim = metal_gemv_cdim_for_tier(
        rows,
        dev.profile.estimated_bandwidth_gbs,
        dev.profile.last_level_cache_bytes,
        cdim_override,
    );
    if rpp == 2 {
        let (cube_dim, cubes_x, cubes_y) = rq_grid_cdim(dev, rows.div_ceil(2), cdim);
        unsafe {
            gemv_uprog45_rowpair_vec4_metal_kernel::launch_unchecked(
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
            );
        }
    } else {
        let (cube_dim, cubes_x, cubes_y) = rq_grid_cdim(dev, rows.div_ceil(4), cdim);
        unsafe {
            gemv_uprog45_rowquad_vec4_metal_kernel::launch_unchecked(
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
    }
    dev.record_launch();
    true
}

/// Apple Silicon `metal-native` `U_PROG46` (`DQ6`) row-quad (`4` rows/simdgroup) decode GEMV
/// using 100%-coalesced 128-bit `uint4`/`float4` loads, SIMD `float4` FMA, and conditional
/// `plane_b2` skipping when `prefix_bits == 4`.
#[cube(launch_unchecked)]
#[allow(clippy::too_many_arguments)]
pub(crate) fn gemv_uprog46_rowquad_vec4_metal_kernel(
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
            let base = rq * bpr + b_idx;
            let sp = scales[base];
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
                let mut l0 = 0u32;
                let mut l1 = 0u32;
                let mut l2 = 0u32;
                let mut l3 = 0u32;
                if comptime!(prefix_bits > 4u32) {
                    let v2 = plane_b2[base * 2usize + half];
                    l0 = v2.extract(0usize);
                    l1 = v2.extract(1usize);
                    l2 = v2.extract(2usize);
                    l3 = v2.extract(3usize);
                }

                #[unroll]
                for c_sub in 0..2usize {
                    let chunk = half * 2usize + c_sub;
                    let v4 = plane_b4[base * 4usize + chunk];
                    let w0 = v4.extract(0usize);
                    let w1 = v4.extract(1usize);
                    let w2 = v4.extract(2usize);
                    let w3 = v4.extract(3usize);
                    let xb = b_idx * 8usize + chunk * 2usize;

                    #[unroll]
                    for half_c in 0..2usize {
                        let xv = x_rot[xb + half_c];
                        sum_x += hsum_vec4(xv);
                        let sh4 = (half_c * 16usize) as u32;
                        let sh2 = ((c_sub * 2usize + half_c) * 8usize) as u32;
                        if comptime!(prefix_bits <= 4u32) {
                            d0 = dot4_u4_scalar(w0 >> sh4, xv, d0);
                            d1 = dot4_u4_scalar(w1 >> sh4, xv, d1);
                            d2 = dot4_u4_scalar(w2 >> sh4, xv, d2);
                            d3 = dot4_u4_scalar(w3 >> sh4, xv, d3);
                        } else if comptime!(prefix_bits == 5u32) {
                            d0 = dot4_u5_from_b2_scalar(w0 >> sh4, l0 >> sh2, xv, d0);
                            d1 = dot4_u5_from_b2_scalar(w1 >> sh4, l1 >> sh2, xv, d1);
                            d2 = dot4_u5_from_b2_scalar(w2 >> sh4, l2 >> sh2, xv, d2);
                            d3 = dot4_u5_from_b2_scalar(w3 >> sh4, l3 >> sh2, xv, d3);
                        } else {
                            d0 = dot4_u6_scalar(w0 >> sh4, l0 >> sh2, xv, d0);
                            d1 = dot4_u6_scalar(w1 >> sh4, l1 >> sh2, xv, d1);
                            d2 = dot4_u6_scalar(w2 >> sh4, l2 >> sh2, xv, d2);
                            d3 = dot4_u6_scalar(w3 >> sh4, l3 >> sh2, xv, d3);
                        }
                    }
                }
            }

            if comptime!(prefix_bits <= 4u32) {
                let x_bias = 30.0f32 * sum_x;
                acc0 = fma(s0, fma(4.0f32, d0, -x_bias), acc0);
                acc1 = fma(s1, fma(4.0f32, d1, -x_bias), acc1);
                acc2 = fma(s2, fma(4.0f32, d2, -x_bias), acc2);
                acc3 = fma(s3, fma(4.0f32, d3, -x_bias), acc3);
            } else if comptime!(prefix_bits == 5u32) {
                let x_bias = 31.0f32 * sum_x;
                acc0 = fma(s0, fma(2.0f32, d0, -x_bias), acc0);
                acc1 = fma(s1, fma(2.0f32, d1, -x_bias), acc1);
                acc2 = fma(s2, fma(2.0f32, d2, -x_bias), acc2);
                acc3 = fma(s3, fma(2.0f32, d3, -x_bias), acc3);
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

/// Apple Silicon `metal-native` `U_PROG46` (`DQ6`) row-pair (`2` rows/simdgroup) decode GEMV
/// with `float4` SIMD FMA and conditional `plane_b2` skipping.
#[cube(launch_unchecked)]
#[allow(clippy::too_many_arguments)]
pub(crate) fn gemv_uprog46_rowpair_vec4_metal_kernel(
    plane_b4: &[Vector<u32, Const<2>>],
    plane_b2: &[Vector<u32, Const<2>>],
    scales: &[u32],
    x_rot: &[Vector<f32, Const<4>>],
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
                let mut l0 = 0u32;
                let mut l1 = 0u32;
                if comptime!(prefix_bits > 4u32) {
                    let v2 = plane_b2[(base * 2usize + half) * 2usize + sub];
                    l0 = v2.extract(0usize);
                    l1 = v2.extract(1usize);
                }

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
                        sum_x += hsum_vec4(xv);
                        let sh4 = (half_c * 16usize) as u32;
                        let sh2 = ((c_sub * 2usize + half_c) * 8usize) as u32;
                        if comptime!(prefix_bits <= 4u32) {
                            d0 = dot4_u4_scalar(w0 >> sh4, xv, d0);
                            d1 = dot4_u4_scalar(w1 >> sh4, xv, d1);
                        } else if comptime!(prefix_bits == 5u32) {
                            d0 = dot4_u5_from_b2_scalar(w0 >> sh4, l0 >> sh2, xv, d0);
                            d1 = dot4_u5_from_b2_scalar(w1 >> sh4, l1 >> sh2, xv, d1);
                        } else {
                            d0 = dot4_u6_scalar(w0 >> sh4, l0 >> sh2, xv, d0);
                            d1 = dot4_u6_scalar(w1 >> sh4, l1 >> sh2, xv, d1);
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

/// Launch the vectorized Apple Silicon Metal `U_PROG46` (`DQ6`) decode GEMV when eligible.
#[allow(clippy::too_many_arguments)]
pub fn try_gemv_uprog46_metal(
    dev: &Device,
    plane_b4: &GpuBuffer,
    plane_b2: &GpuBuffer,
    scales: &GpuBuffer,
    x_rot: &GpuBuffer,
    out: &GpuBuffer,
    rows: usize,
    cols: usize,
    prefix_bits: u8,
) -> bool {
    if dev.profile.backend_name != "metal-native"
        || dev.profile.plane_dim != 32
        || !cols.is_multiple_of(32)
        || !plane_b4.len.is_multiple_of(4)
        || !plane_b2.len.is_multiple_of(4)
        || !x_rot.len.is_multiple_of(4)
    {
        return false;
    }
    let (enabled, rpp_override, cdim_override) = metal_dq_gemv_cfg();
    if !enabled {
        return false;
    }
    let pb = (prefix_bits as u32).clamp(4, 6);
    let rpp = rpp_override.unwrap_or(2);
    let cdim = metal_gemv_cdim_for_tier(
        rows,
        dev.profile.estimated_bandwidth_gbs,
        dev.profile.last_level_cache_bytes,
        cdim_override,
    );
    if rpp == 2 {
        let (cube_dim, cubes_x, cubes_y) = rq_grid_cdim(dev, rows.div_ceil(2), cdim);
        unsafe {
            gemv_uprog46_rowpair_vec4_metal_kernel::launch_unchecked(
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
            );
        }
    } else {
        let (cube_dim, cubes_x, cubes_y) = rq_grid_cdim(dev, rows.div_ceil(4), cdim);
        unsafe {
            gemv_uprog46_rowquad_vec4_metal_kernel::launch_unchecked(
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
    }
    dev.record_launch();
    true
}
