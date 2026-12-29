use super::super::uprog24_gemv::*;
use super::super::*;
use super::{
    gemm_uprog24_full_cmma8_64x8_metal_kernel, gemm_uprog24_full_cmma8_64x16_metal_kernel,
    gemm_uprog24_full_cmma8_64x32_4sg_bk64_metal_kernel,
    gemm_uprog24_full_cmma8_64x32_metal_kernel, gemm_uprog24_full_cmma8_64x64_metal_kernel,
    gemm_uprog24_full_tiled_f32_kernel, gemm_uprog24_full_wmma_64x128_k64_kernel,
    gemm_uprog24_full_wmma_128x128_k32_kernel, gemm_uprog24_full_wmma_tile16_kernel,
    gemm_uprog24_full_wmma_tile32_k64_kernel, gemm_uprog24_full_wmma_tile64_k64_kernel,
    gemm_uprog24_full_xmx_64x64_bk64_256t_kernel, gemm_uprog24_full_xmx_64x64_kernel,
};
use crate::kernels::backend::{Device, GpuBuffer};

#[allow(clippy::too_many_arguments)]
pub fn gemm_uprog24_full(
    dev: &Device,
    plane_hi: &GpuBuffer,
    plane_lo: &GpuBuffer,
    scales: &GpuBuffer,
    x_rot: &GpuBuffer,
    out: &GpuBuffer,
    batch: usize,
    rows: usize,
    cols: usize,
) {
    if batch == 0 || rows == 0 {
        return;
    }
    if batch == 1
        && dev.profile.backend_name == "metal-native"
        && rows.is_multiple_of(2)
        && cols.is_multiple_of(32)
        && x_rot.len.is_multiple_of(4)
        && plane_hi.len.is_multiple_of(2)
        && plane_lo.len.is_multiple_of(2)
    {
        gemv_uprog24_full(dev, plane_hi, plane_lo, scales, x_rot, out, rows, cols);
        return;
    }
    if (2..=16).contains(&batch)
        && crate::kernels::metal::try_gemm_uprog24_metal_batched(
            dev, plane_hi, plane_lo, scales, x_rot, out, batch, rows, cols,
        )
    {
        return;
    }
    if batch == 1
        && cols.is_multiple_of(32)
        && x_rot.len.is_multiple_of(4)
        && plane_hi.len.is_multiple_of(2)
        && plane_lo.len.is_multiple_of(2)
    {
        let row_quads = rows.div_ceil(4);
        let (cube_dim, cubes_x, cubes_y) = rq_grid(dev, row_quads);
        unsafe {
            gemv_uprog24_full_row4_vec4_kernel::launch_unchecked(
                &dev.client,
                CubeCount::Static(cubes_x, cubes_y, 1),
                CubeDim::new_1d(cube_dim),
                plane_hi.as_vec2_arg(),
                plane_lo.as_vec2_arg(),
                scales.as_arg(),
                x_rot.as_vec4_arg(),
                out.as_arg(),
                rows as u32,
                cols as u32,
                cubes_x,
            );
        }
        dev.record_launch();
        return;
    }
    #[cfg(all(feature = "hip", target_os = "linux"))]
    if batch >= 128
        && crate::kernels::hiprtc::try_gemm_uprog24_i8_from_f32(
            dev, plane_hi, plane_lo, scales, x_rot, out, batch, rows, cols,
        )
    {
        return;
    }
    if batch >= 192
        && rows >= 128
        && dev.supports_cmma_f16_f32
        && dev.profile.plane_dim == 32
        && cols.is_multiple_of(32)
        && x_rot.len.is_multiple_of(4)
    {
        let wgs_128 = rows.div_ceil(128) * batch.div_ceil(128);
        if wgs_128 >= 24 {
            let grid_x = rows.div_ceil(128) as u32;
            let grid_y = batch.div_ceil(128) as u32;
            unsafe {
                gemm_uprog24_full_wmma_128x128_k32_kernel::launch_unchecked(
                    &dev.client,
                    CubeCount::Static(grid_x, grid_y, 1),
                    CubeDim::new_1d(256),
                    plane_hi.as_arg(),
                    plane_lo.as_arg(),
                    scales.as_arg(),
                    x_rot.as_vec4_arg(),
                    out.as_arg(),
                    rows as u32,
                    cols as u32,
                    batch as u32,
                    super::wmma_stride(dev, 32),
                );
            }
            dev.record_launch();
            return;
        }
    }
    if batch >= 9
        && dev.supports_cmma_f16_f32
        && dev.profile.plane_dim == 32
        && cols.is_multiple_of(64)
        && x_rot.len.is_multiple_of(4)
    {
        if rows >= 128 && batch >= 64 {
            let wgs_64x128 = rows.div_ceil(128) * batch.div_ceil(64);
            if wgs_64x128 >= 40 {
                let grid_x = rows.div_ceil(128) as u32;
                let grid_y = batch.div_ceil(64) as u32;
                unsafe {
                    gemm_uprog24_full_wmma_64x128_k64_kernel::launch_unchecked(
                        &dev.client,
                        CubeCount::Static(grid_x, grid_y, 1),
                        CubeDim::new_1d(256),
                        plane_hi.as_arg(),
                        plane_lo.as_arg(),
                        scales.as_arg(),
                        x_rot.as_vec4_arg(),
                        out.as_arg(),
                        rows as u32,
                        cols as u32,
                        batch as u32,
                        super::wmma_stride(dev, 64),
                    );
                }
                dev.record_launch();
                return;
            }
        }
        let wgs_64 = rows.div_ceil(64) * batch.div_ceil(64);
        if wgs_64 < 64 {
            let grid_x = rows.div_ceil(32) as u32;
            let grid_y = batch.div_ceil(32) as u32;
            unsafe {
                gemm_uprog24_full_wmma_tile32_k64_kernel::launch_unchecked(
                    &dev.client,
                    CubeCount::Static(grid_x, grid_y, 1),
                    CubeDim::new_1d(128),
                    plane_hi.as_arg(),
                    plane_lo.as_arg(),
                    scales.as_arg(),
                    x_rot.as_vec4_arg(),
                    out.as_arg(),
                    rows as u32,
                    cols as u32,
                    batch as u32,
                    super::wmma_stride(dev, 64),
                );
            }
            dev.record_launch();
            return;
        }
        let grid_x = rows.div_ceil(64) as u32;
        let grid_y = batch.div_ceil(64) as u32;
        unsafe {
            gemm_uprog24_full_wmma_tile64_k64_kernel::launch_unchecked(
                &dev.client,
                CubeCount::Static(grid_x, grid_y, 1),
                CubeDim::new_1d(256),
                plane_hi.as_arg(),
                plane_lo.as_arg(),
                scales.as_arg(),
                x_rot.as_vec4_arg(),
                out.as_arg(),
                rows as u32,
                cols as u32,
                batch as u32,
                super::wmma_stride(dev, 64),
            );
        }
        dev.record_launch();
        return;
    }
    if batch >= 9
        && dev.supports_cmma_f16_f32
        && dev.profile.plane_dim == 32
        && cols.is_multiple_of(32)
        && x_rot.len.is_multiple_of(4)
    {
        let grid_x = rows.div_ceil(64) as u32;
        let grid_y = batch.div_ceil(64) as u32;
        unsafe {
            gemm_uprog24_full_wmma_tile16_kernel::launch_unchecked(
                &dev.client,
                CubeCount::Static(grid_x, grid_y, 1),
                CubeDim::new_1d(128),
                plane_hi.as_arg(),
                plane_lo.as_arg(),
                scales.as_arg(),
                x_rot.as_vec4_arg(),
                out.as_arg(),
                rows as u32,
                cols as u32,
                batch as u32,
            );
        }
        dev.record_launch();
        return;
    }
    // Apple Silicon `cmma8` (`8x8x8`) prefill path. Also serves `5 <= batch <= 8` and
    // non-16x16 fallback shapes on future Apple M5+ (`dev.supports_metal4_tensor_ops`)
    // when 16x16 cooperative tensors are unavailable or skipped above.
    if batch >= 5
        && dev.supports_cmma8_f16_f32
        && dev.profile.plane_dim == 32
        && cols.is_multiple_of(32)
        && x_rot.len.is_multiple_of(4)
    {
        use crate::kernels::metal::policy::{
            MetalHardwareTier, MetalPrefillTile, MetalTileOverride, select_metal_prefill_tile,
        };
        let grid_x = rows.div_ceil(64) as u32;
        let vec2_aligned = plane_hi.len.is_multiple_of(2) && plane_lo.len.is_multiple_of(2);
        let tile = select_metal_prefill_tile(
            batch,
            rows,
            cols,
            vec2_aligned,
            dev.profile.max_shared_mem_bytes,
            false,
            MetalHardwareTier::from_device(dev),
            MetalTileOverride::from_env(),
        );
        match tile {
            MetalPrefillTile::Cmma8_64x8 => unsafe {
                gemm_uprog24_full_cmma8_64x8_metal_kernel::launch_unchecked(
                    &dev.client,
                    CubeCount::Static(grid_x, 1, 1),
                    CubeDim::new_1d(256),
                    plane_hi.as_arg(),
                    plane_lo.as_arg(),
                    scales.as_arg(),
                    x_rot.as_vec4_arg(),
                    out.as_arg(),
                    rows as u32,
                    cols as u32,
                    batch as u32,
                );
            },
            MetalPrefillTile::Cmma8_64x16 => unsafe {
                gemm_uprog24_full_cmma8_64x16_metal_kernel::launch_unchecked(
                    &dev.client,
                    CubeCount::Static(grid_x, 1, 1),
                    CubeDim::new_1d(256),
                    plane_hi.as_arg(),
                    plane_lo.as_arg(),
                    scales.as_arg(),
                    x_rot.as_vec4_arg(),
                    out.as_arg(),
                    rows as u32,
                    cols as u32,
                    batch as u32,
                );
            },
            MetalPrefillTile::Cmma8_64x64_8sgBk64 => {
                crate::kernels::metal::launch_uprog24_cmma8_64x64_bk64(
                    dev, plane_hi, plane_lo, scales, x_rot, out, batch, rows, cols,
                );
                return;
            }
            MetalPrefillTile::Cmma8_64x32_4sgBk64
            | MetalPrefillTile::Metal4CooperativeTensor16x16 => {
                let grid_y = batch.div_ceil(32) as u32;
                unsafe {
                    gemm_uprog24_full_cmma8_64x32_4sg_bk64_metal_kernel::launch_unchecked(
                        &dev.client,
                        CubeCount::Static(grid_x, grid_y, 1),
                        CubeDim::new_1d(128),
                        plane_hi.as_vec2_arg(),
                        plane_lo.as_vec2_arg(),
                        scales.as_arg(),
                        x_rot.as_vec4_arg(),
                        out.as_arg(),
                        rows as u32,
                        cols as u32,
                        batch as u32,
                    );
                }
            }
            MetalPrefillTile::Cmma8_64x32_8sgBk32 => unsafe {
                gemm_uprog24_full_cmma8_64x32_metal_kernel::launch_unchecked(
                    &dev.client,
                    CubeCount::Static(grid_x, 1, 1),
                    CubeDim::new_1d(256),
                    plane_hi.as_arg(),
                    plane_lo.as_arg(),
                    scales.as_arg(),
                    x_rot.as_vec4_arg(),
                    out.as_arg(),
                    rows as u32,
                    cols as u32,
                    batch as u32,
                );
            },
            MetalPrefillTile::Cmma8_64x64_8sgBk32 => {
                let grid_y = batch.div_ceil(64) as u32;
                unsafe {
                    gemm_uprog24_full_cmma8_64x64_metal_kernel::launch_unchecked(
                        &dev.client,
                        CubeCount::Static(grid_x, grid_y, 1),
                        CubeDim::new_1d(256),
                        plane_hi.as_arg(),
                        plane_lo.as_arg(),
                        scales.as_arg(),
                        x_rot.as_vec4_arg(),
                        out.as_arg(),
                        rows as u32,
                        cols as u32,
                        batch as u32,
                    );
                }
            }
        }
        dev.record_launch();
        return;
    }
    if batch >= 9
        && crate::kernels::gemm::can_use_xmx(dev)
        && cols.is_multiple_of(32)
        && x_rot.len.is_multiple_of(4)
    {
        let grid_x = rows.div_ceil(64) as u32;
        let grid_y = batch.div_ceil(64) as u32;
        unsafe {
            if crate::kernels::gemm::can_use_xmx_rq_bk64_256t(dev, cols) {
                gemm_uprog24_full_xmx_64x64_bk64_256t_kernel::launch_unchecked(
                    &dev.client,
                    CubeCount::Static(grid_x, grid_y, 1),
                    CubeDim::new_1d(256),
                    plane_hi.as_arg(),
                    plane_lo.as_arg(),
                    scales.as_arg(),
                    x_rot.as_vec4_arg(),
                    out.as_arg(),
                    rows as u32,
                    cols as u32,
                    batch as u32,
                    dev.profile.plane_dim == 32,
                );
            } else {
                gemm_uprog24_full_xmx_64x64_kernel::launch_unchecked(
                    &dev.client,
                    CubeCount::Static(grid_x, grid_y, 1),
                    CubeDim::new_1d(128),
                    plane_hi.as_arg(),
                    plane_lo.as_arg(),
                    scales.as_arg(),
                    x_rot.as_vec4_arg(),
                    out.as_arg(),
                    rows as u32,
                    cols as u32,
                    batch as u32,
                );
            }
        }
        dev.record_launch();
        return;
    }
    if batch >= 16
        && rows >= 32
        && cols.is_multiple_of(32)
        && x_rot.len.is_multiple_of(4)
        && dev.max_units_per_cube >= 128
        && dev.profile.max_shared_mem_bytes >= 16 * 1024
    {
        let grid_x = rows.div_ceil(64) as u32;
        let grid_y = batch.div_ceil(64) as u32;
        unsafe {
            gemm_uprog24_full_tiled_f32_kernel::launch_unchecked(
                &dev.client,
                CubeCount::Static(grid_x, grid_y, 1),
                CubeDim::new_1d(128),
                plane_hi.as_arg(),
                plane_lo.as_arg(),
                scales.as_arg(),
                x_rot.as_vec4_arg(),
                out.as_arg(),
                rows as u32,
                cols as u32,
                batch as u32,
            );
        }
        dev.record_launch();
        return;
    }
    if batch <= 8 {
        gemv_uprog24_batched_b2_8(
            dev, plane_hi, plane_lo, scales, x_rot, out, rows, cols, batch,
        );
        return;
    }
    let row_pairs = rows.div_ceil(2);
    let (cube_dim, cubes_x, cubes_y) = rq_grid(dev, row_pairs);
    let cubes_z = batch.div_ceil(4) as u32;
    unsafe {
        gemm_uprog24_full_tile4_kernel::launch_unchecked(
            &dev.client,
            CubeCount::Static(cubes_x, cubes_y, cubes_z),
            CubeDim::new_1d(cube_dim),
            plane_hi.as_arg(),
            plane_lo.as_arg(),
            scales.as_arg(),
            x_rot.as_arg(),
            out.as_arg(),
            rows as u32,
            cols as u32,
            cubes_x,
            batch as u32,
        );
    }
    dev.record_launch();
}
#[allow(clippy::too_many_arguments)]
pub fn gemv_uprog24_full(
    dev: &Device,
    plane_hi: &GpuBuffer,
    plane_lo: &GpuBuffer,
    scales: &GpuBuffer,
    x_rot: &GpuBuffer,
    out: &GpuBuffer,
    rows: usize,
    cols: usize,
) {
    if crate::kernels::metal::try_gemv_uprog24_metal_u4_f4(
        dev, plane_hi, plane_lo, scales, x_rot, out, rows, cols,
    ) {
        return;
    }
    if dev.profile.backend_name == "metal-native"
        && cols.is_multiple_of(32)
        && x_rot.len.is_multiple_of(4)
        && plane_hi.len.is_multiple_of(2)
        && plane_lo.len.is_multiple_of(2)
    {
        static CFG: std::sync::OnceLock<(u32, Option<u32>)> = std::sync::OnceLock::new();
        let (rpp, cdim_override) = *CFG.get_or_init(|| {
            let r = std::env::var("DUBU_METAL_UPROG_RPP")
                .ok()
                .and_then(|s| s.trim().parse::<u32>().ok())
                .filter(|&v| v == 2 || v == 4)
                .unwrap_or(2);
            let c = std::env::var("DUBU_METAL_UPROG_CDIM")
                .ok()
                .and_then(|s| s.trim().parse::<u32>().ok())
                .filter(|&v| matches!(v, 64 | 128 | 256 | 512));
            (r, c)
        });
        let cdim =
            metal_uprog24_gemv_cdim(rows, dev.profile.estimated_bandwidth_gbs, cdim_override);
        let (cube_dim, cubes_x, cubes_y) = rq_grid_cdim(dev, rows.div_ceil(rpp as usize), cdim);
        if rpp == 2 && rows.is_multiple_of(2) {
            unsafe {
                gemv_uprog24_rowpair_vec4_kernel::launch_unchecked(
                    &dev.client,
                    CubeCount::Static(cubes_x, cubes_y, 1),
                    CubeDim::new_1d(cube_dim),
                    plane_hi.as_vec2_arg(),
                    plane_lo.as_vec2_arg(),
                    scales.as_arg(),
                    x_rot.as_vec4_arg(),
                    out.as_arg(),
                    rows as u32,
                    cols as u32,
                    cubes_x,
                );
            }
            dev.record_launch();
            return;
        }
        if rpp == 4 && rows.is_multiple_of(4) {
            unsafe {
                gemv_uprog24_rowquad_vec4_kernel::launch_unchecked(
                    &dev.client,
                    CubeCount::Static(cubes_x, cubes_y, 1),
                    CubeDim::new_1d(cube_dim),
                    plane_hi.as_vec2_arg(),
                    plane_lo.as_vec2_arg(),
                    scales.as_arg(),
                    x_rot.as_vec4_arg(),
                    out.as_arg(),
                    rows as u32,
                    cols as u32,
                    cubes_x,
                );
            }
            dev.record_launch();
            return;
        }
    }
    if dev.profile.plane_dim >= 64
        && rows <= 4096
        && rows.is_multiple_of(2)
        && cols.is_multiple_of(32)
        && x_rot.len.is_multiple_of(4)
        && plane_hi.len.is_multiple_of(2)
        && plane_lo.len.is_multiple_of(2)
    {
        let row_pairs = rows / 2;
        let (cube_dim, cubes_x, cubes_y) = rq_grid(dev, row_pairs);
        unsafe {
            gemv_uprog24_rowpair_vec4_kernel::launch_unchecked(
                &dev.client,
                CubeCount::Static(cubes_x, cubes_y, 1),
                CubeDim::new_1d(cube_dim),
                plane_hi.as_vec2_arg(),
                plane_lo.as_vec2_arg(),
                scales.as_arg(),
                x_rot.as_vec4_arg(),
                out.as_arg(),
                rows as u32,
                cols as u32,
                cubes_x,
            );
        }
        dev.record_launch();
        return;
    }
    if rows.is_multiple_of(4)
        && cols.is_multiple_of(32)
        && x_rot.len.is_multiple_of(4)
        && plane_hi.len.is_multiple_of(2)
        && plane_lo.len.is_multiple_of(2)
    {
        let row_quads = rows / 4;
        let (cube_dim, cubes_x, cubes_y) = rq_grid(dev, row_quads);
        unsafe {
            gemv_uprog24_rowquad_vec4_kernel::launch_unchecked(
                &dev.client,
                CubeCount::Static(cubes_x, cubes_y, 1),
                CubeDim::new_1d(cube_dim),
                plane_hi.as_vec2_arg(),
                plane_lo.as_vec2_arg(),
                scales.as_arg(),
                x_rot.as_vec4_arg(),
                out.as_arg(),
                rows as u32,
                cols as u32,
                cubes_x,
            );
        }
        dev.record_launch();
        return;
    }
    gemm_uprog24_full(dev, plane_hi, plane_lo, scales, x_rot, out, 1, rows, cols);
}

/// Occupancy-aware workgroup width for Apple Silicon `metal-native` `U_PROG24` decode GEMV.
///
/// Uses `128` threads (`4` simdgroups/TG, `8` rows/TG with `rpp=2`) for narrow projections
/// (`rows <= 2048`) or on high-core-count Max/Ultra chips (`>= 400 GB/s`) up to `rows <= 4096`
/// so 32–80 GPU cores stay saturated, and `256` threads for wide projections (`rows > 4096`).
#[inline]
pub(crate) fn metal_uprog24_gemv_cdim(
    rows: usize,
    estimated_bandwidth_gbs: f64,
    env_override: Option<u32>,
) -> u32 {
    if let Some(c) = env_override {
        return c;
    }
    if rows <= 2048 || (estimated_bandwidth_gbs >= 400.0 && rows <= 4096) {
        128
    } else {
        256
    }
}

#[cfg(test)]
mod metal_dispatch_tests {
    use super::*;

    #[test]
    fn metal_uprog24_gemv_cdim_scales_for_ultra_and_narrow_rows() {
        // M4 Base (120 GB/s): narrow KV projections use 128t; wide FFN/Q use 256t.
        assert_eq!(metal_uprog24_gemv_cdim(1024, 120.0, None), 128);
        assert_eq!(metal_uprog24_gemv_cdim(2048, 120.0, None), 128);
        assert_eq!(metal_uprog24_gemv_cdim(4096, 120.0, None), 256);
        assert_eq!(metal_uprog24_gemv_cdim(14336, 120.0, None), 256);

        // M3/M4/M5 Max & Ultra (>= 400 GB/s, 32-80 cores): keep 128t up to 4096 rows (512 TGs).
        assert_eq!(metal_uprog24_gemv_cdim(4096, 546.0, None), 128);
        assert_eq!(metal_uprog24_gemv_cdim(4096, 1092.0, None), 128);
        assert_eq!(metal_uprog24_gemv_cdim(16384, 1092.0, None), 256);

        // Explicit env override always wins.
        assert_eq!(metal_uprog24_gemv_cdim(1024, 120.0, Some(256)), 256);
        assert_eq!(metal_uprog24_gemv_cdim(16384, 120.0, Some(64)), 64);
    }
}
