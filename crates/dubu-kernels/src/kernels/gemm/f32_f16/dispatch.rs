use super::super::cmma8_metal::*;
use super::super::kquants::*;
use super::super::tile_helpers::*;
use super::super::*;
use super::{
    gemm_32x32_f32_vec4_kernel, gemm_64x64_f16_packed_kernel, gemm_64x64_f32_vec4_kernel,
    gemm_bf16_packed_kernel, gemm_f16_packed_kernel, gemm_f32_kernel,
    gemm_f32_wmma_tile16_k128_kernel, gemv_f32_row4_vec4_kernel, launch_gemm_f32_tiled,
};
use crate::kernels::backend::{Device, GpuBuffer};

pub fn gemm_f32(
    dev: &Device,
    w: &GpuBuffer,
    x: &GpuBuffer,
    out: &GpuBuffer,
    batch: usize,
    rows: usize,
    cols: usize,
) {
    #[cfg(all(feature = "cpu", target_arch = "x86_64"))]
    if crate::kernels::cpu_dense::try_linear::<{ crate::kernels::cpu_dense::F32 }>(
        dev, w, x, out, batch, rows, cols,
    ) {
        return;
    }
    if batch == 1 && cols.is_multiple_of(4) && w.len.is_multiple_of(4) && x.len.is_multiple_of(4) {
        let pdim = dev.profile.plane_dim.max(32);
        let cube_dim = (pdim * 8) as u32;
        let row_quads = rows.div_ceil(4);
        let wgs = row_quads.div_ceil(8).max(1) as u32;
        unsafe {
            gemv_f32_row4_vec4_kernel::launch_unchecked(
                &dev.client,
                CubeCount::Static(wgs, 1, 1),
                CubeDim::new_1d(cube_dim),
                w.as_vec4_arg(),
                x.as_vec4_arg(),
                out.as_arg(),
                rows as u32,
                cols as u32,
            );
        }
        dev.record_launch();
        return;
    }
    if batch >= 16
        && rows <= 256
        && cols >= 4096
        && cols.is_multiple_of(128)
        && dev.supports_cmma_f16_f32
        && dev.profile.plane_dim == 32
        && w.len.is_multiple_of(4)
        && x.len.is_multiple_of(4)
    {
        let grid_x = rows.div_ceil(16) as u32;
        let grid_y = batch.div_ceil(16) as u32;
        unsafe {
            gemm_f32_wmma_tile16_k128_kernel::launch_unchecked(
                &dev.client,
                CubeCount::Static(grid_x, grid_y, 1),
                CubeDim::new_1d(128),
                w.as_vec4_arg(),
                x.as_vec4_arg(),
                out.as_arg(),
                batch as u32,
                rows as u32,
                cols as u32,
                dev.wmma_f16_stride(128),
            );
        }
        dev.record_launch();
        return;
    }
    if cols.is_multiple_of(16)
        && w.len.is_multiple_of(4)
        && x.len.is_multiple_of(4)
        && batch >= 16
        && rows >= 16
    {
        let wgs_64 = batch.div_ceil(64) * rows.div_ceil(64);
        if wgs_64 < 64 {
            let (count, dim) = gemm_grid_32x32_wave(batch, rows);
            unsafe {
                gemm_32x32_f32_vec4_kernel::launch_unchecked(
                    &dev.client,
                    count,
                    dim,
                    w.as_vec4_arg(),
                    x.as_vec4_arg(),
                    out.as_arg(),
                    batch as u32,
                    rows as u32,
                    cols as u32,
                );
            }
        } else {
            let (count, dim) = gemm_grid_64x64_wave(batch, rows);
            unsafe {
                gemm_64x64_f32_vec4_kernel::launch_unchecked(
                    &dev.client,
                    count,
                    dim,
                    w.as_vec4_arg(),
                    x.as_vec4_arg(),
                    out.as_arg(),
                    batch as u32,
                    rows as u32,
                    cols as u32,
                );
            }
        }
        dev.record_launch();
        return;
    }
    let (count, dim) = gemm_grid(batch, rows);
    unsafe {
        gemm_f32_kernel::launch_unchecked(
            &dev.client,
            count,
            dim,
            w.as_arg(),
            x.as_arg(),
            out.as_arg(),
            batch as u32,
            rows as u32,
            cols as u32,
        );
    }
    dev.record_launch();
}
pub fn gemm_f16_packed(
    dev: &Device,
    w_packed: &GpuBuffer,
    x: &GpuBuffer,
    out: &GpuBuffer,
    batch: usize,
    rows: usize,
    cols: usize,
) {
    #[cfg(all(feature = "cpu", target_arch = "x86_64"))]
    if crate::kernels::cpu_dense::try_linear::<{ crate::kernels::cpu_dense::F16 }>(
        dev, w_packed, x, out, batch, rows, cols,
    ) {
        return;
    }
    if crate::kernels::cuda::try_gemm_f16_cp_async_wmma_cuda(
        dev, w_packed, x, out, batch, rows, cols,
    ) {
        return;
    }
    if super::super::wmma_128::try_launch_f16_128x128(dev, w_packed, x, out, batch, rows, cols) {
        return;
    }
    if dev.supports_cmma_f16_f32
        && dev.profile.plane_dim == 32
        && dev.profile.max_shared_mem_bytes >= 32 * 1024
        && batch >= 16
        && cols.is_multiple_of(64)
        && x.len.is_multiple_of(4)
        && w_packed.len.is_multiple_of(2)
    {
        let count = CubeCount::Static(rows.div_ceil(128) as u32, batch.div_ceil(64) as u32, 1);
        unsafe {
            gemm_f16_packed_wmma_64x128_bk64_w32_kernel::launch_unchecked(
                &dev.client,
                count,
                CubeDim::new_1d(256),
                w_packed.as_f16_vec4_arg(),
                x.as_vec4_arg(),
                out.as_arg(),
                batch as u32,
                rows as u32,
                cols as u32,
            );
        }
        dev.record_launch();
        return;
    }
    if !dev.supports_cmma_f16_f32
        && dev.supports_cmma8_f16_f32
        && dev.profile.plane_dim == 32
        && batch >= 8
        && cols.is_multiple_of(32)
        && x.len.is_multiple_of(4)
        && w_packed.len.is_multiple_of(2)
    {
        let count = CubeCount::Static(rows.div_ceil(64) as u32, batch.div_ceil(64) as u32, 1);
        unsafe {
            gemm_f16_packed_cmma8_64x64_metal_kernel::launch_unchecked(
                &dev.client,
                count,
                CubeDim::new_1d(256),
                w_packed.as_f16_vec4_arg(),
                x.as_vec4_arg(),
                out.as_arg(),
                batch as u32,
                rows as u32,
                cols as u32,
            );
        }
        dev.record_launch();
        return;
    }
    if dev.supports_f16
        && cols.is_multiple_of(32)
        && x.len.is_multiple_of(4)
        && w_packed.len.is_multiple_of(2)
    {
        let (count, dim) = gemm_grid_64x64_wave(batch, rows);
        unsafe {
            gemm_64x64_f16_packed_kernel::launch_unchecked(
                &dev.client,
                count,
                dim,
                w_packed.as_f16_vec4_arg(),
                x.as_vec4_arg(),
                out.as_arg(),
                batch as u32,
                rows as u32,
                cols as u32,
            );
        }
        dev.record_launch();
        return;
    }
    if cols.is_multiple_of(32) && x.len.is_multiple_of(4) {
        launch_gemm_f32_tiled(
            dev,
            w_packed,
            w_packed,
            x,
            out,
            batch,
            rows,
            cols,
            cols / 2,
            0,
            0,
        );
        return;
    }
    let (count, dim) = gemm_grid(batch, rows);
    unsafe {
        gemm_f16_packed_kernel::launch_unchecked(
            &dev.client,
            count,
            dim,
            w_packed.as_arg(),
            x.as_arg(),
            out.as_arg(),
            batch as u32,
            rows as u32,
            cols as u32,
        );
    }
    dev.record_launch();
}
/// Prefill GEMM for `Bf16Packed` weights (`2 bf16` weights packed per `u32`).
pub fn gemm_bf16_packed(
    dev: &Device,
    w_packed: &GpuBuffer,
    x: &GpuBuffer,
    out: &GpuBuffer,
    batch: usize,
    rows: usize,
    cols: usize,
) {
    #[cfg(all(feature = "cpu", target_arch = "x86_64"))]
    if crate::kernels::cpu_dense::try_linear::<{ crate::kernels::cpu_dense::BF16 }>(
        dev, w_packed, x, out, batch, rows, cols,
    ) {
        return;
    }
    if crate::kernels::cuda::try_gemm_bf16_cp_async_wmma_cuda(
        dev, w_packed, x, out, batch, rows, cols,
    ) {
        return;
    }
    if super::super::wmma_128::try_launch_bf16_128x128(dev, w_packed, x, out, batch, rows, cols) {
        return;
    }
    if dev.supports_cmma_f16_f32
        && dev.profile.plane_dim == 32
        && dev.profile.max_shared_mem_bytes >= 32 * 1024
        && batch >= 16
        && cols.is_multiple_of(64)
        && x.len.is_multiple_of(4)
        && w_packed.len.is_multiple_of(4)
    {
        let count = CubeCount::Static(rows.div_ceil(128) as u32, batch.div_ceil(64) as u32, 1);
        if dev.profile.backend_name == "cuda" && dev.supports_cmma_bf16_f32 {
            unsafe {
                gemm_bf16_packed_wmma_64x128_bk64_w32_kernel::launch_unchecked::<half::bf16>(
                    &dev.client,
                    count,
                    CubeDim::new_1d(256),
                    w_packed.as_vec4_arg(),
                    x.as_vec4_arg(),
                    out.as_arg(),
                    batch as u32,
                    rows as u32,
                    cols as u32,
                );
            }
        } else {
            unsafe {
                gemm_bf16_packed_wmma_64x128_bk64_w32_kernel::launch_unchecked::<half::f16>(
                    &dev.client,
                    count,
                    CubeDim::new_1d(256),
                    w_packed.as_vec4_arg(),
                    x.as_vec4_arg(),
                    out.as_arg(),
                    batch as u32,
                    rows as u32,
                    cols as u32,
                );
            }
        }
        dev.record_launch();
        return;
    }
    if cols.is_multiple_of(32) && x.len.is_multiple_of(4) {
        launch_gemm_f32_tiled(
            dev,
            w_packed,
            w_packed,
            x,
            out,
            batch,
            rows,
            cols,
            cols / 2,
            0,
            3,
        );
        return;
    }
    let (count, dim) = gemm_grid(batch, rows);
    unsafe {
        gemm_bf16_packed_kernel::launch_unchecked(
            &dev.client,
            count,
            dim,
            w_packed.as_arg(),
            x.as_arg(),
            out.as_arg(),
            batch as u32,
            rows as u32,
            cols as u32,
        );
    }
    dev.record_launch();
}
