use super::*;

pub fn quantize_f32_to_q8_1(
    dev: &Device,
    x: &GpuBuffer,
    x_qs: &GpuBuffer,
    x_scales: &GpuBuffer,
    batch: usize,
    cols: usize,
) {
    debug_assert!(cols.is_multiple_of(32));
    debug_assert!(x.len >= batch * cols && x.len.is_multiple_of(4));
    let total_blocks = batch * (cols / 32);
    debug_assert!(x_qs.len >= total_blocks * 8 && x_scales.len >= total_blocks);
    let cubes = (total_blocks as u32).div_ceil(128).max(1);
    unsafe {
        quantize_f32_to_q8_1_kernel::launch_unchecked(
            &dev.client,
            CubeCount::Static(cubes, 1, 1),
            CubeDim::new_1d(128),
            x.as_vec4_arg(),
            x_qs.as_arg(),
            x_scales.as_arg(),
            total_blocks as u32,
        );
    }
    dev.record_launch();
}

/// Default `(rows_per_plane, warps_per_group)` for CUDA Warp32 `Q8_0 x Q8_1` DP4A decode GEMV.
///
/// Using `wpg = 4` (`CubeDim = 128`) avoids the 16-block/SM cap on Ada/Blackwell/DGX Spark
/// (`sm_89`/`sm_120`/`sm_121`: 16 blocks x 1 warp = 33% occupancy vs 12 x 4 = 100%) and pairs
/// two rows per warp (`rpp = 2`) on wide projections (`rows >= 1024`) to halve `x_qs`/`x_scales`
/// traffic and double `__dp4a` ILP.
#[inline]
pub(crate) fn cuda_gemv_q8_b1_default(rows: usize) -> (u32, u32) {
    if rows >= 1024 && rows.is_multiple_of(2) {
        (2, 4)
    } else if rows >= 256 {
        (1, 4)
    } else {
        (1, 2)
    }
}

pub(in super::super) fn gemv_q8_b1_tuning(dev: &Device, rows: usize, _cols: usize) -> (u32, u32) {
    let rpp_ov = crate::kernels::tunables::gemv_rpp_override();
    let wpg_ov = crate::kernels::tunables::gemv_wpg_override();
    let plane_dim = dev.profile.plane_dim.max(1);
    let (default_rpp, default_wpg) = if dev.profile.backend_name == "cuda" {
        cuda_gemv_q8_b1_default(rows)
    } else if dev.profile.family == crate::core::TargetFamily::IntelGpu {
        (2, 2)
    } else {
        (1, 1)
    };
    let rpp = rpp_ov.unwrap_or(default_rpp);
    let wpg = wpg_ov.unwrap_or(default_wpg);
    let desired_cdim = (plane_dim * wpg).clamp(plane_dim, 256);
    (rpp, desired_cdim)
}

#[allow(clippy::too_many_arguments)]
pub fn gemv_q8_0_q8_1_b1_with_rpp(
    dev: &Device,
    qs: &GpuBuffer,
    scales: &GpuBuffer,
    x_qs: &GpuBuffer,
    x_scales: &GpuBuffer,
    out: &GpuBuffer,
    rows: usize,
    cols: usize,
    qs_row_stride_u32: usize,
    scales_per_row_u32: usize,
    rpp: u32,
    desired_cdim: u32,
) {
    debug_assert!(
        dev.supports_f16
            && qs.len.is_multiple_of(4)
            && x_qs.len.is_multiple_of(4)
            && qs_row_stride_u32.is_multiple_of(4)
    );
    let eff_rpp = if matches!(rpp, 1 | 2 | 4) { rpp } else { 4 };
    let (cube_dim, cubes_x, cubes_y) = gemv_grid_rows_per_plane(dev, rows, desired_cdim, eff_rpp);
    unsafe {
        match eff_rpp {
            1 => gemv_q8_0_q8_1_single_b1_kernel::launch_unchecked(
                &dev.client,
                CubeCount::Static(cubes_x, cubes_y, 1),
                CubeDim::new_1d(cube_dim),
                qs.as_vec4_arg(),
                scales.as_f16_arg(),
                x_qs.as_vec4_arg(),
                x_scales.as_arg(),
                out.as_arg(),
                rows as u32,
                cols as u32,
                qs_row_stride_u32 as u32,
                scales_per_row_u32 as u32,
                cubes_x,
            ),
            2 => gemv_q8_0_q8_1_pair_b1_kernel::launch_unchecked(
                &dev.client,
                CubeCount::Static(cubes_x, cubes_y, 1),
                CubeDim::new_1d(cube_dim),
                qs.as_vec4_arg(),
                scales.as_f16_arg(),
                x_qs.as_vec4_arg(),
                x_scales.as_arg(),
                out.as_arg(),
                rows as u32,
                cols as u32,
                qs_row_stride_u32 as u32,
                scales_per_row_u32 as u32,
                cubes_x,
            ),
            _ => gemv_q8_0_q8_1_quad_b1_kernel::launch_unchecked(
                &dev.client,
                CubeCount::Static(cubes_x, cubes_y, 1),
                CubeDim::new_1d(cube_dim),
                qs.as_vec4_arg(),
                scales.as_f16_arg(),
                x_qs.as_vec4_arg(),
                x_scales.as_arg(),
                out.as_arg(),
                rows as u32,
                cols as u32,
                qs_row_stride_u32 as u32,
                scales_per_row_u32 as u32,
                cubes_x,
            ),
        }
    }
    dev.record_launch();
}

/// Launch multi-token (`batch in 2..=8`) `Q8_0 x Q8_1` `dp4a` GEMV consuming pre-quantized `(x_qs, x_scales)`.
#[allow(clippy::too_many_arguments)]
pub fn gemv_q8_0_q8_1_small_batch(
    dev: &Device,
    qs: &GpuBuffer,
    scales: &GpuBuffer,
    x_qs: &GpuBuffer,
    x_scales: &GpuBuffer,
    out: &GpuBuffer,
    rows: usize,
    cols: usize,
    qs_row_stride_u32: usize,
    scales_per_row_u32: usize,
    batch: usize,
) {
    assert!((2..=8).contains(&batch));
    debug_assert!(
        dev.supports_f16
            && cols.is_multiple_of(32)
            && qs.len.is_multiple_of(4)
            && x_qs.len.is_multiple_of(4)
            && qs_row_stride_u32.is_multiple_of(4)
    );
    let desired_cdim = (dev.profile.plane_dim.max(32) * 4).clamp(128, 256);
    if batch <= 4 {
        let use_pair = rows >= 64 && rows.is_multiple_of(2);
        let (cube_dim, cubes_x, cubes_y) =
            gemv_grid_rows_per_plane(dev, rows, desired_cdim, if use_pair { 2 } else { 1 });
        unsafe {
            if use_pair {
                gemv_q8_0_q8_1_pair_b2_4_kernel::launch_unchecked(
                    &dev.client,
                    CubeCount::Static(cubes_x, cubes_y, 1),
                    CubeDim::new_1d(cube_dim),
                    qs.as_vec4_arg(),
                    scales.as_f16_arg(),
                    x_qs.as_vec4_arg(),
                    x_scales.as_arg(),
                    out.as_arg(),
                    rows as u32,
                    cols as u32,
                    qs_row_stride_u32 as u32,
                    scales_per_row_u32 as u32,
                    cubes_x,
                    batch as u32,
                );
            } else {
                gemv_q8_0_q8_1_small_batch_kernel::launch_unchecked(
                    &dev.client,
                    CubeCount::Static(cubes_x, cubes_y, 1),
                    CubeDim::new_1d(cube_dim),
                    qs.as_vec4_arg(),
                    scales.as_f16_arg(),
                    x_qs.as_vec4_arg(),
                    x_scales.as_arg(),
                    out.as_arg(),
                    rows as u32,
                    cols as u32,
                    qs_row_stride_u32 as u32,
                    scales_per_row_u32 as u32,
                    cubes_x,
                    batch as u32,
                );
            }
        }
    } else {
        let (cube_dim, cubes_x, cubes_y) = gemv_grid_rows_per_plane(dev, rows, desired_cdim, 1);
        unsafe {
            gemv_q8_0_q8_1_b5_8_kernel::launch_unchecked(
                &dev.client,
                CubeCount::Static(cubes_x, cubes_y, 1),
                CubeDim::new_1d(cube_dim),
                qs.as_vec4_arg(),
                scales.as_f16_arg(),
                x_qs.as_vec4_arg(),
                x_scales.as_arg(),
                out.as_arg(),
                rows as u32,
                cols as u32,
                qs_row_stride_u32 as u32,
                scales_per_row_u32 as u32,
                cubes_x,
                batch as u32,
            );
        }
    }
    dev.record_launch();
}

#[allow(clippy::too_many_arguments)]
pub fn gemv_q8_0_q8_1_b1(
    dev: &Device,
    qs: &GpuBuffer,
    scales: &GpuBuffer,
    x_qs: &GpuBuffer,
    x_scales: &GpuBuffer,
    out: &GpuBuffer,
    rows: usize,
    cols: usize,
    qs_row_stride_u32: usize,
    scales_per_row_u32: usize,
) {
    if (dev.profile.plane_dim == 64 || dev.profile.plane_dim == 32)
        && dev.supports_f16
        && (cols == 256 || cols == 512)
        && qs.len.is_multiple_of(4)
        && x_qs.len.is_multiple_of(4)
        && qs_row_stride_u32.is_multiple_of(4)
    {
        let blk_per_row = cols / 32;
        let n_planes = (256u32 / dev.profile.plane_dim) as usize;
        let rows_per_wave = (dev.profile.plane_dim as usize) / blk_per_row;
        let rows_per_wg = n_planes * rows_per_wave;
        let total_wgs = rows.div_ceil(rows_per_wg) as u32;
        let cubes_y = total_wgs.div_ceil(65535).max(1);
        let cubes_x = total_wgs.div_ceil(cubes_y).min(65535).max(1);
        unsafe {
            gemv_q8_0_q8_1_shortk_b1_kernel::launch_unchecked(
                &dev.client,
                CubeCount::Static(cubes_x, cubes_y, 1),
                CubeDim::new_1d(256),
                qs.as_vec4_arg(),
                scales.as_f16_arg(),
                x_qs.as_vec4_arg(),
                x_scales.as_arg(),
                out.as_arg(),
                rows as u32,
                qs_row_stride_u32 as u32,
                scales_per_row_u32 as u32,
                cubes_x,
                blk_per_row,
            );
        }
        dev.record_launch();
        return;
    }

    #[cfg(all(feature = "hip", target_os = "linux"))]
    if std::env::var_os("DUBU_DEV_HIPRTC_GEMV").is_some()
        && crate::kernels::hiprtc::try_gemv_q8_0_q8_1_sdot4(
            dev,
            qs,
            scales,
            x_qs,
            x_scales,
            out,
            rows,
            cols,
            qs_row_stride_u32,
            scales_per_row_u32,
        )
    {
        return;
    }

    let (rpp, desired_cdim) = gemv_q8_b1_tuning(dev, rows, cols);
    gemv_q8_0_q8_1_b1_with_rpp(
        dev,
        qs,
        scales,
        x_qs,
        x_scales,
        out,
        rows,
        cols,
        qs_row_stride_u32,
        scales_per_row_u32,
        rpp,
        desired_cdim,
    );
}

#[cfg(test)]
mod tests {
    use super::cuda_gemv_q8_b1_default;

    #[test]
    fn cuda_gemv_q8_b1_default_preserves_occupancy_across_shapes() {
        assert_eq!(cuda_gemv_q8_b1_default(4096), (2, 4));
        assert_eq!(cuda_gemv_q8_b1_default(1024), (2, 4));
        assert_eq!(cuda_gemv_q8_b1_default(1025), (1, 4));
        assert_eq!(cuda_gemv_q8_b1_default(512), (1, 4));
        assert_eq!(cuda_gemv_q8_b1_default(128), (1, 2));
    }
}
