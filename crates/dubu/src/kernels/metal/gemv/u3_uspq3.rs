use super::*;

/// Apple Silicon `metal-native` `U3_SLICED` / `U_SPQ3_LDLQ` (`DQ3` / `DQ3X`) row-quad (`4` rows
/// per simdgroup) decode GEMV with 128-bit `uint4`/`float4` loads, SIMD `float4` FMA, and
/// fused 16-outlier-per-row BF16 sparse residual accumulation (`with_outliers == true`,
/// eliminating the second outlier-add launch and output read-modify-write).
#[cube(launch_unchecked)]
#[allow(clippy::too_many_arguments)]
pub(crate) fn gemv_u3_rowquad_vec4_metal_kernel(
    plane_b2: &[Vector<u32, Const<4>>],
    plane_b1: &[Vector<u32, Const<4>>],
    scales: &[u32],
    outliers: &[u32],
    x_rot: &[Vector<f32, Const<4>>],
    x_rot_s: &[f32],
    out: &mut [f32],
    rows: u32,
    cols: u32,
    cubes_x: u32,
    #[comptime] prefix_2bit: bool,
    #[comptime] with_outliers: bool,
) {
    let n_planes = CUBE_DIM_X / PLANE_DIM;
    let rq = ((CUBE_POS_Y * cubes_x + CUBE_POS_X) * n_planes + PLANE_POS) as usize;
    let row0 = rq * 4usize;
    let lane = UNIT_POS_PLANE as usize;
    let stride = PLANE_DIM as usize;
    let rows_u = rows as usize;
    let cols_u = cols as usize;
    let bpr = cols_u / 32usize;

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
            if comptime!(!prefix_2bit) {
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
            for half in 0..2usize {
                let v2 = plane_b2[base * 2usize + half];
                let h0 = v2.extract(0usize);
                let h1 = v2.extract(1usize);
                let h2 = v2.extract(2usize);
                let h3 = v2.extract(3usize);
                let xb = b_idx * 8usize + half * 4usize;
                let half_bit_base = half * 16usize;

                #[unroll]
                for k4 in 0..4usize {
                    let xv = x_rot[xb + k4];
                    sum_x += hsum_vec4(xv);
                    let sh2 = (k4 * 8usize) as u32;
                    if comptime!(prefix_2bit) {
                        d0 = dot4_u2_scalar(h0 >> sh2, xv, d0);
                        d1 = dot4_u2_scalar(h1 >> sh2, xv, d1);
                        d2 = dot4_u2_scalar(h2 >> sh2, xv, d2);
                        d3 = dot4_u2_scalar(h3 >> sh2, xv, d3);
                    } else {
                        let sh1 = (half_bit_base + k4 * 4usize) as u32;
                        d0 = dot4_u3_scalar(h0 >> sh2, m0 >> sh1, xv, d0);
                        d1 = dot4_u3_scalar(h1 >> sh2, m1 >> sh1, xv, d1);
                        d2 = dot4_u3_scalar(h2 >> sh2, m2 >> sh1, xv, d2);
                        d3 = dot4_u3_scalar(h3 >> sh2, m3 >> sh1, xv, d3);
                    }
                }
            }

            if comptime!(prefix_2bit) {
                let x_bias = 3.0f32 * sum_x;
                acc0 = fma(s0, fma(2.0f32, d0, -x_bias), acc0);
                acc1 = fma(s1, fma(2.0f32, d1, -x_bias), acc1);
                acc2 = fma(s2, fma(2.0f32, d2, -x_bias), acc2);
                acc3 = fma(s3, fma(2.0f32, d3, -x_bias), acc3);
            } else {
                let x_bias = 3.5f32 * sum_x;
                acc0 = fma(s0, d0 - x_bias, acc0);
                acc1 = fma(s1, d1 - x_bias, acc1);
                acc2 = fma(s2, d2 - x_bias, acc2);
                acc3 = fma(s3, d3 - x_bias, acc3);
            }
            b_idx += stride;
        }

        if comptime!(with_outliers) {
            if lane < 16usize {
                let e0 = outliers[row0 * 16usize + lane];
                let c0 = (e0 & 0xFFFFu32) as usize;
                let d0 = unpack_bf16_hi(e0);
                if c0 < cols_u && d0 != 0.0f32 {
                    acc0 = fma(d0, x_rot_s[c0], acc0);
                }
                if row0 + 1usize < rows_u {
                    let e1 = outliers[(row0 + 1usize) * 16usize + lane];
                    let c1 = (e1 & 0xFFFFu32) as usize;
                    let d1 = unpack_bf16_hi(e1);
                    if c1 < cols_u && d1 != 0.0f32 {
                        acc1 = fma(d1, x_rot_s[c1], acc1);
                    }
                }
            } else {
                let k = lane - 16usize;
                if row0 + 2usize < rows_u {
                    let e2 = outliers[(row0 + 2usize) * 16usize + k];
                    let c2 = (e2 & 0xFFFFu32) as usize;
                    let d2 = unpack_bf16_hi(e2);
                    if c2 < cols_u && d2 != 0.0f32 {
                        acc2 = fma(d2, x_rot_s[c2], acc2);
                    }
                }
                if row0 + 3usize < rows_u {
                    let e3 = outliers[(row0 + 3usize) * 16usize + k];
                    let c3 = (e3 & 0xFFFFu32) as usize;
                    let d3 = unpack_bf16_hi(e3);
                    if c3 < cols_u && d3 != 0.0f32 {
                        acc3 = fma(d3, x_rot_s[c3], acc3);
                    }
                }
            }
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

/// Apple Silicon `metal-native` `U3_SLICED` / `U_SPQ3_LDLQ` row-pair (`2` rows/simdgroup) decode
/// GEMV with `float4` SIMD FMA and 100%-lane-utilized fused BF16 sparse outlier accumulation.
#[cube(launch_unchecked)]
#[allow(clippy::too_many_arguments)]
pub(crate) fn gemv_u3_rowpair_vec4_metal_kernel(
    plane_b2: &[Vector<u32, Const<2>>],
    plane_b1: &[Vector<u32, Const<2>>],
    scales: &[u32],
    outliers: &[u32],
    x_rot: &[Vector<f32, Const<4>>],
    x_rot_s: &[f32],
    out: &mut [f32],
    rows: u32,
    cols: u32,
    cubes_x: u32,
    #[comptime] prefix_2bit: bool,
    #[comptime] with_outliers: bool,
) {
    let n_planes = CUBE_DIM_X / PLANE_DIM;
    let rp = ((CUBE_POS_Y * cubes_x + CUBE_POS_X) * n_planes + PLANE_POS) as usize;
    let rq = rp / 2usize;
    let sub = rp % 2usize;
    let row0 = rp * 2usize;
    let lane = UNIT_POS_PLANE as usize;
    let stride = PLANE_DIM as usize;
    let rows_u = rows as usize;
    let cols_u = cols as usize;
    let bpr = cols_u / 32usize;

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
            if comptime!(!prefix_2bit) {
                let v1 = plane_b1[base * 2usize + sub];
                m0 = v1.extract(0usize);
                m1 = v1.extract(1usize);
            }

            let mut d0 = 0.0f32;
            let mut d1 = 0.0f32;
            let mut sum_x = 0.0f32;

            #[unroll]
            for half in 0..2usize {
                let v2 = plane_b2[(base * 2usize + half) * 2usize + sub];
                let h0 = v2.extract(0usize);
                let h1 = v2.extract(1usize);
                let xb = b_idx * 8usize + half * 4usize;
                let half_bit_base = half * 16usize;

                #[unroll]
                for k4 in 0..4usize {
                    let xv = x_rot[xb + k4];
                    sum_x += hsum_vec4(xv);
                    let sh2 = (k4 * 8usize) as u32;
                    if comptime!(prefix_2bit) {
                        d0 = dot4_u2_scalar(h0 >> sh2, xv, d0);
                        d1 = dot4_u2_scalar(h1 >> sh2, xv, d1);
                    } else {
                        let sh1 = (half_bit_base + k4 * 4usize) as u32;
                        d0 = dot4_u3_scalar(h0 >> sh2, m0 >> sh1, xv, d0);
                        d1 = dot4_u3_scalar(h1 >> sh2, m1 >> sh1, xv, d1);
                    }
                }
            }

            if comptime!(prefix_2bit) {
                let x_bias = 3.0f32 * sum_x;
                acc0 = fma(s0, fma(2.0f32, d0, -x_bias), acc0);
                acc1 = fma(s1, fma(2.0f32, d1, -x_bias), acc1);
            } else {
                let x_bias = 3.5f32 * sum_x;
                acc0 = fma(s0, d0 - x_bias, acc0);
                acc1 = fma(s1, d1 - x_bias, acc1);
            }
            b_idx += stride;
        }

        if comptime!(with_outliers) {
            // Branchless coalesced 128-byte outlier load across all 32 lanes (row0 + row1 simultaneously).
            let is_r1 = lane >= 16usize;
            let r_ol = select(is_r1, row0 + 1usize, row0);
            let k_ol = lane & 15usize;
            if r_ol < rows_u {
                let e = outliers[r_ol * 16usize + k_ol];
                let c = (e & 0xFFFFu32) as usize;
                let d = unpack_bf16_hi(e);
                let c_safe = select(c < cols_u, c, 0usize);
                let v = select(c < cols_u && d != 0.0f32, d * x_rot_s[c_safe], 0.0f32);
                acc0 += select(is_r1, 0.0f32, v);
                acc1 += select(is_r1, v, 0.0f32);
            }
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
fn launch_u3_metal_inner(
    dev: &Device,
    plane_b2: &GpuBuffer,
    plane_b1: &GpuBuffer,
    scales: &GpuBuffer,
    outliers: &GpuBuffer,
    x_rot: &GpuBuffer,
    out: &GpuBuffer,
    rows: usize,
    cols: usize,
    prefix_2bit: bool,
    with_outliers: bool,
) -> bool {
    if dev.profile.backend_name != "metal-native"
        || dev.profile.plane_dim != 32
        || !cols.is_multiple_of(32)
        || !plane_b2.len.is_multiple_of(4)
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
            gemv_u3_rowpair_vec4_metal_kernel::launch_unchecked(
                &dev.client,
                CubeCount::Static(cubes_x, cubes_y, 1),
                CubeDim::new_1d(cube_dim),
                plane_b2.as_vec2_arg(),
                plane_b1.as_vec2_arg(),
                scales.as_arg(),
                outliers.as_arg(),
                x_rot.as_vec4_arg(),
                x_rot.as_arg(),
                out.as_arg(),
                rows as u32,
                cols as u32,
                cubes_x,
                prefix_2bit,
                with_outliers,
            );
        }
    } else {
        let (cube_dim, cubes_x, cubes_y) = rq_grid_cdim(dev, rows.div_ceil(4), cdim);
        unsafe {
            gemv_u3_rowquad_vec4_metal_kernel::launch_unchecked(
                &dev.client,
                CubeCount::Static(cubes_x, cubes_y, 1),
                CubeDim::new_1d(cube_dim),
                plane_b2.as_vec4_arg(),
                plane_b1.as_vec4_arg(),
                scales.as_arg(),
                outliers.as_arg(),
                x_rot.as_vec4_arg(),
                x_rot.as_arg(),
                out.as_arg(),
                rows as u32,
                cols as u32,
                cubes_x,
                prefix_2bit,
                with_outliers,
            );
        }
    }
    dev.record_launch();
    true
}

/// Launch the vectorized Apple Silicon Metal `U3_SLICED` (`DQ3`) decode GEMV when eligible.
#[allow(clippy::too_many_arguments)]
pub fn try_gemv_u3_sliced_metal(
    dev: &Device,
    plane_b2: &GpuBuffer,
    plane_b1: &GpuBuffer,
    scales: &GpuBuffer,
    x_rot: &GpuBuffer,
    out: &GpuBuffer,
    rows: usize,
    cols: usize,
    prefix_2bit: bool,
) -> bool {
    launch_u3_metal_inner(
        dev,
        plane_b2,
        plane_b1,
        scales,
        scales,
        x_rot,
        out,
        rows,
        cols,
        prefix_2bit,
        false,
    )
}

/// Launch the fused Apple Silicon Metal `U_SPQ3_LDLQ` (`DQ3X`) decode GEMV (dense 3-bit + 16
/// BF16 sparse outliers per row in a single kernel launch) when eligible.
#[allow(clippy::too_many_arguments)]
pub fn try_gemv_uspq3_ldlq_metal(
    dev: &Device,
    plane_b2: &GpuBuffer,
    plane_b1: &GpuBuffer,
    scales: &GpuBuffer,
    outliers: &GpuBuffer,
    x_rot: &GpuBuffer,
    out: &GpuBuffer,
    rows: usize,
    cols: usize,
) -> bool {
    launch_u3_metal_inner(
        dev, plane_b2, plane_b1, scales, outliers, x_rot, out, rows, cols, false, true,
    )
}
