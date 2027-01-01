use super::super::*;
use crate::kernels::backend::{Device, GpuBuffer};

/// Low-VGPR Wave32/Wave64 Row-Pair `U_PROG24` `dp4a` GEMV consuming precomputed `x_sums`:
/// linearity-splits `plane_hi` and `plane_lo` passes and defers scale/sum loads until after loops.
#[cube(launch_unchecked)]
#[allow(clippy::too_many_arguments)]
pub(in crate::kernels::quant) fn gemv_uprog24_full_q8_1_blocksum_dp4a_rp_kernel(
    plane_hi: &[Vector<u32, Const<2>>],
    plane_lo: &[Vector<u32, Const<2>>],
    scales: &[u32],
    x_qs: &[Vector<u32, Const<4>>],
    x_scales: &[f32],
    x_sums: &[i32],
    out: &mut [f32],
    rows: u32,
    cols: u32,
    cubes_x: u32,
    x_blk_offset: u32,
    y_offset: u32,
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
    let x_blk_off = x_blk_offset as usize;
    let y_off = y_offset as usize;

    let mut acc0 = 0.0f32;
    let mut acc1 = 0.0f32;

    if row0 < rows_u {
        let r1 = if row0 + 1usize < rows_u {
            row0 + 1usize
        } else {
            row0
        };
        let o0 = row0 * bpr;
        let o1 = r1 * bpr;
        let s_sh = (sub * 16usize) as u32;
        let mut b_idx = lane;
        while b_idx < bpr {
            let xb = x_blk_off + b_idx;
            let mut dot_hi0 = 0i32;
            let mut dot_hi1 = 0i32;
            let hv0 = plane_hi[o0 + b_idx];
            let hv1 = plane_hi[o1 + b_idx];
            #[unroll]
            for half in 0..2usize {
                let h0 = hv0.extract(half);
                let h1 = hv1.extract(half);
                let xv = x_qs[xb * 2usize + half];
                #[unroll]
                for k4 in 0..4usize {
                    let xw = i32::reinterpret(xv.extract(k4));
                    let sh = (k4 * 8usize) as u32;
                    dot_hi0 = dp4a(i32::reinterpret(spread_2bit_x4(h0 >> sh)), xw, dot_hi0);
                    dot_hi1 = dp4a(i32::reinterpret(spread_2bit_x4(h1 >> sh)), xw, dot_hi1);
                }
            }

            let mut dot_lo0 = 0i32;
            let mut dot_lo1 = 0i32;
            let lv0 = plane_lo[o0 + b_idx];
            let lv1 = plane_lo[o1 + b_idx];
            #[unroll]
            for half in 0..2usize {
                let l0 = lv0.extract(half);
                let l1 = lv1.extract(half);
                let xv = x_qs[xb * 2usize + half];
                #[unroll]
                for k4 in 0..4usize {
                    let xw = i32::reinterpret(xv.extract(k4));
                    let sh = (k4 * 8usize) as u32;
                    dot_lo0 = dp4a(i32::reinterpret(spread_2bit_x4(l0 >> sh)), xw, dot_lo0);
                    dot_lo1 = dp4a(i32::reinterpret(spread_2bit_x4(l1 >> sh)), xw, dot_lo1);
                }
            }

            let dot0 = (dot_hi0 << 2i32) + dot_lo0;
            let dot1 = (dot_hi1 << 2i32) + dot_lo1;
            let sp = scales[rq * bpr + b_idx];
            let s0 = unpack_ue5m3(sp >> s_sh);
            let s1 = unpack_ue5m3(sp >> (s_sh + 8u32));
            let xd = x_scales[xb];
            let x_bias = 7.5f32 * f32::cast_from(x_sums[xb]);
            acc0 = fma(s0 * xd, f32::cast_from(dot0) - x_bias, acc0);
            acc1 = fma(s1 * xd, f32::cast_from(dot1) - x_bias, acc1);
            b_idx += stride;
        }
    }

    let r0 = plane_sum(acc0);
    let r1 = plane_sum(acc1);
    if UNIT_POS_PLANE == 0u32 && row0 < rows_u {
        out[y_off + row0] = r0;
        if row0 + 1usize < rows_u {
            out[y_off + row0 + 1usize] = r1;
        }
    }
}

/// Multi-wave-per-row-pair `U_PROG24` `dp4a + Q8_1_BlockSum` GEMV for small-row/wide-col matrices
/// (`rows <= 320, cols >= 2048`) where `rp_dp4a_grid` under-occupies the 40-CU GPU.
#[cube(launch_unchecked)]
#[allow(clippy::too_many_arguments)]
pub(in crate::kernels::quant) fn gemv_uprog24_full_q8_1_blocksum_dp4a_mw_kernel(
    plane_hi: &[Vector<u32, Const<2>>],
    plane_lo: &[Vector<u32, Const<2>>],
    scales: &[u32],
    x_qs: &[Vector<u32, Const<4>>],
    x_scales: &[f32],
    x_sums: &[i32],
    out: &mut [f32],
    rows: u32,
    cols: u32,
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
        let r1 = if row0 + 1usize < rows_u {
            row0 + 1usize
        } else {
            row0
        };
        let o0 = row0 * bpr;
        let o1 = r1 * bpr;
        let s_sh = (sub * 16usize) as u32;
        let mut b_idx = wave * pdim + lane;
        while b_idx < bpr {
            let mut dot_hi0 = 0i32;
            let mut dot_hi1 = 0i32;
            let hv0 = plane_hi[o0 + b_idx];
            let hv1 = plane_hi[o1 + b_idx];
            #[unroll]
            for half in 0..2usize {
                let h0 = hv0.extract(half);
                let h1 = hv1.extract(half);
                let xv = x_qs[b_idx * 2usize + half];
                #[unroll]
                for k4 in 0..4usize {
                    let xw = i32::reinterpret(xv.extract(k4));
                    let sh = (k4 * 8usize) as u32;
                    dot_hi0 = dp4a(i32::reinterpret(spread_2bit_x4(h0 >> sh)), xw, dot_hi0);
                    dot_hi1 = dp4a(i32::reinterpret(spread_2bit_x4(h1 >> sh)), xw, dot_hi1);
                }
            }

            let mut dot_lo0 = 0i32;
            let mut dot_lo1 = 0i32;
            let lv0 = plane_lo[o0 + b_idx];
            let lv1 = plane_lo[o1 + b_idx];
            #[unroll]
            for half in 0..2usize {
                let l0 = lv0.extract(half);
                let l1 = lv1.extract(half);
                let xv = x_qs[b_idx * 2usize + half];
                #[unroll]
                for k4 in 0..4usize {
                    let xw = i32::reinterpret(xv.extract(k4));
                    let sh = (k4 * 8usize) as u32;
                    dot_lo0 = dp4a(i32::reinterpret(spread_2bit_x4(l0 >> sh)), xw, dot_lo0);
                    dot_lo1 = dp4a(i32::reinterpret(spread_2bit_x4(l1 >> sh)), xw, dot_lo1);
                }
            }

            let dot0 = (dot_hi0 << 2i32) + dot_lo0;
            let dot1 = (dot_hi1 << 2i32) + dot_lo1;
            let sp = scales[rq * bpr + b_idx];
            let s0 = unpack_ue5m3(sp >> s_sh);
            let s1 = unpack_ue5m3(sp >> (s_sh + 8u32));
            let xd = x_scales[b_idx];
            let x_bias = 7.5f32 * f32::cast_from(x_sums[b_idx]);
            acc0 = fma(s0 * xd, f32::cast_from(dot0) - x_bias, acc0);
            acc1 = fma(s1 * xd, f32::cast_from(dot1) - x_bias, acc1);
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

/// Subgroup-16 (`CubeDim = 64`, 4 logical Wave16s x 2 rows = 8 rows/WG) single-pass `U_PROG24`
/// `dp4a + Q8_1_BlockSum` GEMV for Intel Xe (`plane_size_min >= 16`). Reads `x_qs` once per
/// block, avoids `dp4a(ones, ...)` by consuming precomputed `x_sums`, and stays invariant to
/// runtime SIMD16 vs SIMD32 subgroup selection.
#[cube(launch_unchecked)]
#[allow(clippy::too_many_arguments)]
pub(in crate::kernels::quant) fn gemv_uprog24_full_q8_1_blocksum_dp4a_w16_kernel(
    plane_hi: &[Vector<u32, Const<2>>],
    plane_lo: &[Vector<u32, Const<2>>],
    scales: &[u32],
    x_qs: &[Vector<u32, Const<4>>],
    x_scales: &[f32],
    x_sums: &[i32],
    out: &mut [f32],
    rows: u32,
    cols: u32,
    cubes_x: u32,
    x_blk_offset: u32,
    y_offset: u32,
) {
    let cube_idx = (CUBE_POS_Y as usize) * (cubes_x as usize) + (CUBE_POS_X as usize);
    let tid = UNIT_POS_X as usize;
    let sub16 = tid >> 4usize;
    let lane = tid & 15usize;
    let n_sub16 = (CUBE_DIM_X as usize) >> 4usize;
    let rp = cube_idx * n_sub16 + sub16;
    let rq = rp >> 1usize;
    let sub = rp & 1usize;
    let row0 = rp * 2usize;
    let rows_u = rows as usize;
    let bpr = (cols as usize) >> 5usize;
    let x_blk_off = x_blk_offset as usize;
    let y_off = y_offset as usize;

    let mut acc0 = 0.0f32;
    let mut acc1 = 0.0f32;

    if row0 < rows_u {
        let r1 = if row0 + 1usize < rows_u {
            row0 + 1usize
        } else {
            row0
        };
        let o0 = row0 * bpr;
        let o1 = r1 * bpr;
        let s_sh = (sub * 16usize) as u32;
        let mut b_idx = lane;
        while b_idx < bpr {
            let xb = x_blk_off + b_idx;
            let hv0 = plane_hi[o0 + b_idx];
            let lv0 = plane_lo[o0 + b_idx];
            let hv1 = plane_hi[o1 + b_idx];
            let lv1 = plane_lo[o1 + b_idx];

            let mut dot0 = 0i32;
            let mut dot1 = 0i32;
            #[unroll]
            for half in 0..2usize {
                let h0 = hv0.extract(half);
                let l0 = lv0.extract(half);
                let h1 = hv1.extract(half);
                let l1 = lv1.extract(half);
                let xv = x_qs[(xb << 1usize) + half];
                #[unroll]
                for k4 in 0..4usize {
                    let xw = i32::reinterpret(xv.extract(k4));
                    let sh8 = (k4 * 8usize) as u32;
                    dot0 = dp4a(uprog24_u8x4(h0 >> sh8, l0 >> sh8), xw, dot0);
                    dot1 = dp4a(uprog24_u8x4(h1 >> sh8, l1 >> sh8), xw, dot1);
                }
            }

            let sp = scales[rq * bpr + b_idx];
            let s0 = unpack_ue5m3(sp >> s_sh);
            let s1 = unpack_ue5m3(sp >> (s_sh + 8u32));
            let xd = x_scales[xb];
            let x_bias = 7.5f32 * f32::cast_from(x_sums[xb]);
            acc0 = fma(s0 * xd, f32::cast_from(dot0) - x_bias, acc0);
            acc1 = fma(s1 * xd, f32::cast_from(dot1) - x_bias, acc1);
            b_idx += 16usize;
        }
    }

    let r0 = crate::kernels::deltanet::shuffle_sum_16(acc0);
    let r1 = crate::kernels::deltanet::shuffle_sum_16(acc1);
    if lane == 0usize && row0 < rows_u {
        out[y_off + row0] = r0;
        if row0 + 1usize < rows_u {
            out[y_off + row0 + 1usize] = r1;
        }
    }
}

#[allow(clippy::too_many_arguments)]
pub fn gemv_uprog24_full_q8_1_blocksum_dp4a_offset(
    dev: &Device,
    plane_hi: &GpuBuffer,
    plane_lo: &GpuBuffer,
    scales: &GpuBuffer,
    x_q8_qs: &GpuBuffer,
    x_q8_scales: &GpuBuffer,
    x_q8_sums: &GpuBuffer,
    out: &GpuBuffer,
    rows: usize,
    cols: usize,
    x_blk_offset: usize,
    y_offset: usize,
) {
    assert!(
        cols.is_multiple_of(32)
            && plane_hi.len.is_multiple_of(2)
            && plane_lo.len.is_multiple_of(2)
            && x_q8_qs.len.is_multiple_of(4)
            && dev.plane_size_min >= 16,
        "gemv_uprog24_full_q8_1_blocksum_dp4a_offset requires cols%32==0, vec2 weights, vec4 q8_1, plane_size_min>=16"
    );
    if dev.profile.family == dubu_core::core::TargetFamily::IntelGpu
        && dev.profile.plane_dim == 16
        && dev.plane_size_min >= 16
        && crate::kernels::tunables::gemv_wpg_override().is_none()
    {
        let total_cubes = (rows as u32).div_ceil(8).max(1);
        let cubes_y = total_cubes.div_ceil(65535).max(1);
        let cubes_x = total_cubes.div_ceil(cubes_y).min(65535).max(1);
        unsafe {
            gemv_uprog24_full_q8_1_blocksum_dp4a_w16_kernel::launch_unchecked(
                &dev.client,
                CubeCount::Static(cubes_x, cubes_y, 1),
                CubeDim::new_1d(64),
                plane_hi.as_vec2_arg(),
                plane_lo.as_vec2_arg(),
                scales.as_arg(),
                x_q8_qs.as_vec4_arg(),
                x_q8_scales.as_arg(),
                x_q8_sums.as_arg(),
                out.as_arg(),
                rows as u32,
                cols as u32,
                cubes_x,
                x_blk_offset as u32,
                y_offset as u32,
            );
        }
        dev.record_launch();
        return;
    }
    let row_pairs = rows.div_ceil(2);
    let (cube_dim, cubes_x, cubes_y) = rp_dp4a_grid(dev, row_pairs);
    #[cfg(all(feature = "hip", target_os = "linux"))]
    if (dev.recipe_hiprtc_gemv_policy() == dubu_core::core::HiprtcGemvPolicy::ForceOn
        || std::env::var_os("DUBU_DEV_HIPRTC_GEMV").is_some())
        && dev.recipe_hiprtc_gemv_policy() != dubu_core::core::HiprtcGemvPolicy::Off
        && crate::kernels::hiprtc::try_gemv_uprog24_sdot4(
            dev,
            plane_hi,
            plane_lo,
            scales,
            x_q8_qs,
            x_q8_scales,
            x_q8_sums,
            out,
            rows,
            cols,
            x_blk_offset,
            y_offset,
        )
    {
        return;
    }
    unsafe {
        gemv_uprog24_full_q8_1_blocksum_dp4a_rp_kernel::launch_unchecked(
            &dev.client,
            CubeCount::Static(cubes_x, cubes_y, 1),
            CubeDim::new_1d(cube_dim),
            plane_hi.as_vec2_arg(),
            plane_lo.as_vec2_arg(),
            scales.as_arg(),
            x_q8_qs.as_vec4_arg(),
            x_q8_scales.as_arg(),
            x_q8_sums.as_arg(),
            out.as_arg(),
            rows as u32,
            cols as u32,
            cubes_x,
            x_blk_offset as u32,
            y_offset as u32,
        );
    }
    dev.record_launch();
}

#[allow(clippy::too_many_arguments)]
pub fn gemv_uprog24_full_q8_1_blocksum_dp4a_rp_only(
    dev: &Device,
    plane_hi: &GpuBuffer,
    plane_lo: &GpuBuffer,
    scales: &GpuBuffer,
    x_q8_qs: &GpuBuffer,
    x_q8_scales: &GpuBuffer,
    x_q8_sums: &GpuBuffer,
    out: &GpuBuffer,
    rows: usize,
    cols: usize,
) {
    gemv_uprog24_full_q8_1_blocksum_dp4a_offset(
        dev,
        plane_hi,
        plane_lo,
        scales,
        x_q8_qs,
        x_q8_scales,
        x_q8_sums,
        out,
        rows,
        cols,
        0,
        0,
    );
}

#[allow(clippy::too_many_arguments)]
pub fn gemv_uprog24_full_q8_1_blocksum_dp4a(
    dev: &Device,
    plane_hi: &GpuBuffer,
    plane_lo: &GpuBuffer,
    scales: &GpuBuffer,
    x_q8_qs: &GpuBuffer,
    x_q8_scales: &GpuBuffer,
    x_q8_sums: &GpuBuffer,
    out: &GpuBuffer,
    rows: usize,
    cols: usize,
) {
    assert!(
        cols.is_multiple_of(32)
            && plane_hi.len.is_multiple_of(2)
            && plane_lo.len.is_multiple_of(2)
            && x_q8_qs.len.is_multiple_of(4)
            && dev.plane_size_min >= 16,
        "gemv_uprog24_full_q8_1_blocksum_dp4a requires cols%32==0, vec2 weights, vec4 q8_1, plane_size_min>=16"
    );
    if dev.has_fixed_plane_dim(32) && rows <= 320 && cols >= 2048 && dev.cube_dim_1d(256) >= 256 {
        let row_pairs = rows.div_ceil(2);
        let cube_dim = if rows <= 128 { 256u32 } else { 128u32 };
        unsafe {
            gemv_uprog24_full_q8_1_blocksum_dp4a_mw_kernel::launch_unchecked(
                &dev.client,
                CubeCount::Static(row_pairs as u32, 1, 1),
                CubeDim::new_1d(cube_dim),
                plane_hi.as_vec2_arg(),
                plane_lo.as_vec2_arg(),
                scales.as_arg(),
                x_q8_qs.as_vec4_arg(),
                x_q8_scales.as_arg(),
                x_q8_sums.as_arg(),
                out.as_arg(),
                rows as u32,
                cols as u32,
            );
        }
        dev.record_launch();
        return;
    }
    gemv_uprog24_full_q8_1_blocksum_dp4a_rp_only(
        dev,
        plane_hi,
        plane_lo,
        scales,
        x_q8_qs,
        x_q8_scales,
        x_q8_sums,
        out,
        rows,
        cols,
    );
}
