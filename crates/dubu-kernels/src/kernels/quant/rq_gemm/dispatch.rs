use super::super::formats_gemv::*;
use super::super::*;
use super::{
    gemm_rq_cmma8_64x8_metal_kernel, gemm_rq_cmma8_64x16_metal_kernel,
    gemm_rq_cmma8_64x32_4sg_bk64_metal_kernel, gemm_rq_cmma8_64x32_metal_kernel,
    gemm_rq_cmma8_64x64_metal_kernel, gemm_rq_tiled_f32_kernel, gemm_rq_tiled_f32_vec4_kernel,
    gemm_rq_wmma_64x128_k64_kernel, gemm_rq_wmma_128x128_k32_kernel, gemm_rq_wmma_tile16_kernel,
    gemm_rq_wmma_tile32_k64_kernel, gemm_rq_wmma_tile64_k64_kernel,
    gemm_rq_xmx_64x64_bk64_256t_kernel, gemm_rq_xmx_64x64_kernel, gemv_rq_batched_b2_8_kernel,
};
use crate::kernels::backend::{Device, GpuBuffer};

#[allow(clippy::too_many_arguments)]
pub fn launch_gemm_rq(
    dev: &Device,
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
    if (2..=16).contains(&batch)
        && crate::kernels::metal::try_gemm_rq_metal_batched(
            dev, plane_a, plane_b, scales_a, x_rot, out, batch, rows, cols, fmt_id,
        )
    {
        return;
    }
    if (5..=8).contains(&batch)
        && !dev.supports_cmma_f16_f32
        && dev.supports_cmma8_f16_f32
        && dev.profile.plane_dim == 32
        && cols.is_multiple_of(32)
        && x_rot.len.is_multiple_of(4)
    {
        let tiles_r = (rows as u32).div_ceil(64).max(1);
        unsafe {
            gemm_rq_cmma8_64x8_metal_kernel::launch_unchecked(
                &dev.client,
                CubeCount::Static(tiles_r, 1, 1),
                CubeDim::new_1d(256),
                plane_a.as_arg(),
                plane_b.as_arg(),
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
        return;
    }
    if ((2..=8).contains(&batch) || (batch >= 2 && dev.max_units_per_cube < 128))
        && cols.is_multiple_of(32)
        && x_rot.len.is_multiple_of(4)
        && plane_a.len.is_multiple_of(4)
        && plane_b.len.is_multiple_of(4)
    {
        #[cfg(all(feature = "hip", target_os = "linux"))]
        if dev.profile.backend_name == "rocm-hip"
            && std::env::var_os("DUBU_DEV_NO_HIPRTC_GEMV").is_none()
            && matches!(fmt_id, 3 | 4 | 5)
            && crate::kernels::hiprtc::try_gemv_rq_f32_batch_sdot4(
                dev, plane_a, plane_b, scales_a, x_rot, out, batch, rows, cols, fmt_id,
            )
        {
            return;
        }
        let row_quads = rows.div_ceil(4);
        let (cube_dim, cubes_x, cubes_y) = rq_grid(dev, row_quads);
        let max_b = if batch <= 4
            || dev.supports_cmma8_f16_f32
            || matches!(
                dev.profile.family,
                dubu_core::core::TargetFamily::QualcommAdreno
                    | dubu_core::core::TargetFamily::ArmMali
                    | dubu_core::core::TargetFamily::Cpu
            ) {
            4u32
        } else {
            8u32
        };
        let cubes_z = (batch as u32).div_ceil(max_b);
        unsafe {
            gemv_rq_batched_b2_8_kernel::launch_unchecked(
                &dev.client,
                CubeCount::Static(cubes_x, cubes_y, cubes_z),
                CubeDim::new_1d(cube_dim),
                plane_a.as_vec4_arg(),
                plane_b.as_vec4_arg(),
                scales_a.as_arg(),
                scales_b.as_arg(),
                x_rot.as_vec4_arg(),
                out.as_arg(),
                rows as u32,
                cols as u32,
                batch as u32,
                cubes_x,
                fmt_id,
                max_b,
            );
        }
        dev.record_launch();
        return;
    }
    #[cfg(all(feature = "hip", target_os = "linux"))]
    if batch >= 128
        && crate::kernels::hiprtc::try_gemm_rq_i8_from_f32(
            dev, plane_a, plane_b, scales_a, scales_b, x_rot, out, batch, rows, cols, fmt_id,
        )
    {
        return;
    }
    if batch >= 192
        && rows >= 128
        && dev.supports_cmma_f16_f32
        && dev.profile.plane_dim == 32
        && dev.plane_size_min >= 32
        && cols.is_multiple_of(32)
        && x_rot.len.is_multiple_of(4)
    {
        let wgs_128 = rows.div_ceil(128) * batch.div_ceil(128);
        if wgs_128 >= 24 {
            let tiles_r = (rows as u32).div_ceil(128).max(1);
            let tiles_t = (batch as u32).div_ceil(128).max(1);
            unsafe {
                gemm_rq_wmma_128x128_k32_kernel::launch_unchecked(
                    &dev.client,
                    CubeCount::Static(tiles_r, tiles_t, 1),
                    CubeDim::new_1d(256),
                    plane_a.as_arg(),
                    plane_b.as_arg(),
                    scales_a.as_arg(),
                    scales_b.as_arg(),
                    x_rot.as_vec4_arg(),
                    out.as_arg(),
                    rows as u32,
                    cols as u32,
                    batch as u32,
                    fmt_id,
                    dev.wmma_f16_stride(32),
                );
            }
            dev.record_launch();
            return;
        }
    }
    if batch >= 9
        && dev.supports_cmma_f16_f32
        && dev.profile.plane_dim == 32
        && dev.plane_size_min >= 32
        && cols.is_multiple_of(64)
        && x_rot.len.is_multiple_of(4)
        && plane_a.len.is_multiple_of(4)
        && plane_b.len.is_multiple_of(4)
    {
        if rows >= 128 && batch >= 64 {
            let wgs_64x128 = rows.div_ceil(128) * batch.div_ceil(64);
            if wgs_64x128 >= 40 {
                let tiles_r = (rows as u32).div_ceil(128).max(1);
                let tiles_t = (batch as u32).div_ceil(64).max(1);
                unsafe {
                    gemm_rq_wmma_64x128_k64_kernel::launch_unchecked(
                        &dev.client,
                        CubeCount::Static(tiles_r, tiles_t, 1),
                        CubeDim::new_1d(256),
                        plane_a.as_arg(),
                        plane_b.as_arg(),
                        scales_a.as_arg(),
                        scales_b.as_arg(),
                        x_rot.as_vec4_arg(),
                        out.as_arg(),
                        rows as u32,
                        cols as u32,
                        batch as u32,
                        fmt_id,
                        dev.wmma_f16_stride(64),
                    );
                }
                dev.record_launch();
                return;
            }
        }
        let wgs_64 = rows.div_ceil(64) * batch.div_ceil(64);
        if wgs_64 < 64 {
            let tiles_r = (rows as u32).div_ceil(32).max(1);
            let tiles_t = (batch as u32).div_ceil(32).max(1);
            unsafe {
                gemm_rq_wmma_tile32_k64_kernel::launch_unchecked(
                    &dev.client,
                    CubeCount::Static(tiles_r, tiles_t, 1),
                    CubeDim::new_1d(128),
                    plane_a.as_arg(),
                    plane_b.as_arg(),
                    scales_a.as_arg(),
                    scales_b.as_arg(),
                    x_rot.as_vec4_arg(),
                    out.as_arg(),
                    rows as u32,
                    cols as u32,
                    batch as u32,
                    fmt_id,
                    dev.wmma_f16_stride(64),
                );
            }
            dev.record_launch();
            return;
        }
        let tiles_r = (rows as u32).div_ceil(64).max(1);
        let tiles_t = (batch as u32).div_ceil(64).max(1);
        unsafe {
            gemm_rq_wmma_tile64_k64_kernel::launch_unchecked(
                &dev.client,
                CubeCount::Static(tiles_r, tiles_t, 1),
                CubeDim::new_1d(256),
                plane_a.as_arg(),
                plane_b.as_arg(),
                scales_a.as_arg(),
                scales_b.as_arg(),
                x_rot.as_vec4_arg(),
                out.as_arg(),
                rows as u32,
                cols as u32,
                batch as u32,
                fmt_id,
                dev.wmma_f16_stride(64),
            );
        }
        dev.record_launch();
    } else if batch >= 9
        && dev.supports_cmma_f16_f32
        && dev.plane_size_min >= 32
        && cols.is_multiple_of(32)
    {
        let tiles_r = (rows as u32).div_ceil(64).max(1);
        let tiles_t = (batch as u32).div_ceil(64).max(1);
        unsafe {
            gemm_rq_wmma_tile16_kernel::launch_unchecked(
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
    } else if batch >= 9
        && !dev.supports_cmma_f16_f32
        && dev.supports_cmma8_f16_f32
        && dev.profile.plane_dim == 32
        && cols.is_multiple_of(32)
        && x_rot.len.is_multiple_of(4)
    {
        // Note: on Apple M5 (`dev.supports_metal4_tensor_ops`), dispatch uses `cmma8`
        // until CubeCL exposes Metal 4 `cooperative_tensor` intrinsics.
        let tier = crate::kernels::metal::MetalHardwareTier::from_device(dev);
        let tile = crate::kernels::metal::select_metal_prefill_tile(
            batch,
            rows,
            cols,
            true,
            dev.profile.max_shared_mem_bytes,
            dev.supports_cmma_f16_f32,
            tier,
            crate::kernels::metal::policy::MetalTileOverride::from_env(),
        );
        #[cfg(test)]
        let bypass_rq64 = crate::kernels::metal::cmma8_prefill::TEST_BYPASS_RQ_64X64
            .load(std::sync::atomic::Ordering::Relaxed);
        #[cfg(not(test))]
        let bypass_rq64 = false;
        if !bypass_rq64
            && tile == crate::kernels::metal::MetalPrefillTile::Cmma8_64x64_8sgBk64
            && matches!(fmt_id, 1 | 3 | 4)
        {
            crate::kernels::metal::launch_rq_cmma8_64x64_bk64(
                dev, plane_a, plane_b, scales_a, x_rot, out, batch, rows, cols, fmt_id,
            );
            return;
        }
        let tiles_r = (rows as u32).div_ceil(64).max(1);
        if batch <= 16 {
            let tiles_t = (batch as u32).div_ceil(16).max(1);
            unsafe {
                gemm_rq_cmma8_64x16_metal_kernel::launch_unchecked(
                    &dev.client,
                    CubeCount::Static(tiles_r, tiles_t, 1),
                    CubeDim::new_1d(256),
                    plane_a.as_arg(),
                    plane_b.as_arg(),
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
        } else if cols.is_multiple_of(64) && {
            static LEGACY: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
            !*LEGACY.get_or_init(|| {
                std::env::var("DUBU_METAL_CMMA_TILE")
                    .ok()
                    .as_deref()
                    .is_some_and(|v| v.trim() == "legacy")
            })
        } {
            let tiles_t = (batch as u32).div_ceil(32).max(1);
            unsafe {
                gemm_rq_cmma8_64x32_4sg_bk64_metal_kernel::launch_unchecked(
                    &dev.client,
                    CubeCount::Static(tiles_r, tiles_t, 1),
                    CubeDim::new_1d(128),
                    plane_a.as_arg(),
                    plane_b.as_arg(),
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
        } else if batch <= 32 {
            let tiles_t = (batch as u32).div_ceil(32).max(1);
            unsafe {
                gemm_rq_cmma8_64x32_metal_kernel::launch_unchecked(
                    &dev.client,
                    CubeCount::Static(tiles_r, tiles_t, 1),
                    CubeDim::new_1d(256),
                    plane_a.as_arg(),
                    plane_b.as_arg(),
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
        } else {
            let tiles_t = (batch as u32).div_ceil(64).max(1);
            unsafe {
                gemm_rq_cmma8_64x64_metal_kernel::launch_unchecked(
                    &dev.client,
                    CubeCount::Static(tiles_r, tiles_t, 1),
                    CubeDim::new_1d(256),
                    plane_a.as_arg(),
                    plane_b.as_arg(),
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
        }
        dev.record_launch();
    } else if batch >= 9
        && crate::kernels::gemm::can_use_xmx(dev)
        && cols.is_multiple_of(32)
        && x_rot.len.is_multiple_of(4)
    {
        let tiles_r = (rows as u32).div_ceil(64).max(1);
        let tiles_t = (batch as u32).div_ceil(64).max(1);
        let use_bk64_256t = crate::kernels::gemm::can_use_xmx_rq_bk64_256t(dev, cols);
        unsafe {
            if use_bk64_256t {
                gemm_rq_xmx_64x64_bk64_256t_kernel::launch_unchecked(
                    &dev.client,
                    CubeCount::Static(tiles_r, tiles_t, 1),
                    CubeDim::new_1d(256),
                    plane_a.as_arg(),
                    plane_b.as_arg(),
                    scales_a.as_arg(),
                    scales_b.as_arg(),
                    x_rot.as_vec4_arg(),
                    out.as_arg(),
                    rows as u32,
                    cols as u32,
                    batch as u32,
                    fmt_id,
                );
            } else {
                gemm_rq_xmx_64x64_kernel::launch_unchecked(
                    &dev.client,
                    CubeCount::Static(tiles_r, tiles_t, 1),
                    CubeDim::new_1d(128),
                    plane_a.as_arg(),
                    plane_b.as_arg(),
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
        }
        dev.record_launch();
    } else if cols.is_multiple_of(32)
        && x_rot.len.is_multiple_of(4)
        && dev.max_units_per_cube >= 128
        && dev.profile.max_shared_mem_bytes >= 16 * 1024
    {
        let tiles_r = (rows as u32).div_ceil(64).max(1);
        let tiles_t = (batch as u32).div_ceil(64).max(1);
        unsafe {
            gemm_rq_tiled_f32_vec4_kernel::launch_unchecked(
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
    } else {
        let tiles_r = (rows as u32).div_ceil(32).max(1);
        let tiles_t = (batch as u32).div_ceil(32).max(1);
        unsafe {
            gemm_rq_tiled_f32_kernel::launch_unchecked(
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
    dev: &Device,
    plane_b2: &GpuBuffer,
    scales: &GpuBuffer,
    x_rot: &GpuBuffer,
    out: &GpuBuffer,
    batch: usize,
    rows: usize,
    cols: usize,
) {
    launch_gemm_rq(
        dev, plane_b2, plane_b2, scales, scales, x_rot, out, batch, rows, cols, 0,
    );
}
#[allow(clippy::too_many_arguments)]
pub fn gemm_u2_i8_64(
    dev: &Device,
    plane_b2: &GpuBuffer,
    scales: &GpuBuffer,
    x_rot: &GpuBuffer,
    out: &GpuBuffer,
    batch: usize,
    rows: usize,
    cols: usize,
) {
    launch_gemm_rq(
        dev, plane_b2, plane_b2, scales, scales, x_rot, out, batch, rows, cols, 6,
    );
}
#[allow(clippy::too_many_arguments)]
pub fn gemm_u3_sliced(
    dev: &Device,
    plane_b2: &GpuBuffer,
    plane_b1: &GpuBuffer,
    scales: &GpuBuffer,
    x_rot: &GpuBuffer,
    out: &GpuBuffer,
    batch: usize,
    rows: usize,
    cols: usize,
) {
    launch_gemm_rq(
        dev, plane_b2, plane_b1, scales, scales, x_rot, out, batch, rows, cols, 1,
    );
}
#[allow(clippy::too_many_arguments)]
pub fn gemm_uspq3_ldlq(
    dev: &Device,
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
    if (2..=16).contains(&batch)
        && crate::kernels::metal::try_gemm_uspq3_ldlq_metal_batched(
            dev, plane_b2, plane_b1, scales, outliers, x_rot, out, batch, rows, cols,
        )
    {
        return;
    }
    gemm_u3_sliced(
        dev, plane_b2, plane_b1, scales, x_rot, out, batch, rows, cols,
    );
    launch_uspq3_ldlq_outlier_add(
        dev, outliers, x_rot, out, rows, cols, batch, false, outliers, x_rot,
    );
}
#[allow(clippy::too_many_arguments)]
pub fn gemm_ures24(
    dev: &Device,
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
    launch_gemm_rq(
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
    dev: &Device,
    plane_b4: &GpuBuffer,
    plane_b1: &GpuBuffer,
    scales: &GpuBuffer,
    x_rot: &GpuBuffer,
    out: &GpuBuffer,
    batch: usize,
    rows: usize,
    cols: usize,
) {
    launch_gemm_rq(
        dev, plane_b4, plane_b1, scales, scales, x_rot, out, batch, rows, cols, 3,
    );
}
#[allow(clippy::too_many_arguments)]
pub fn gemm_uprog46(
    dev: &Device,
    plane_b4: &GpuBuffer,
    plane_b2: &GpuBuffer,
    scales: &GpuBuffer,
    x_rot: &GpuBuffer,
    out: &GpuBuffer,
    batch: usize,
    rows: usize,
    cols: usize,
) {
    launch_gemm_rq(
        dev, plane_b4, plane_b2, scales, scales, x_rot, out, batch, rows, cols, 4,
    );
}
#[allow(clippy::too_many_arguments)]
pub fn gemm_u8_h(
    dev: &Device,
    qs: &GpuBuffer,
    scales: &GpuBuffer,
    x_rot: &GpuBuffer,
    out: &GpuBuffer,
    batch: usize,
    rows: usize,
    cols: usize,
) {
    launch_gemm_rq(
        dev, qs, qs, scales, scales, x_rot, out, batch, rows, cols, 5,
    );
}
