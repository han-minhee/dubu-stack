//! Capability-gated launch helpers for CUDA `cp.async` and `BK=64` WMMA prefill kernels.

use super::bk64::{
    gemm_f8_e4m3_bk64_wmma_64x64_f16_cuda_kernel, gemm_f8_e4m3_bk64_wmma_128x128_cuda_kernel,
    gemm_half_bk64_wmma_64x64_cuda_kernel, gemm_half_bk64_wmma_128x128_cuda_kernel,
    gemm_q4k_direct_wmma_64x64_bk64_cuda_kernel,
};
use super::half_cp_async::{
    gemm_half_cp_async_wmma_64x64_cuda_kernel, gemm_half_cp_async_wmma_64x128_cuda_kernel,
    gemm_half_cp_async_wmma_128x128_cuda_kernel,
};
use super::quant_cp_async::{
    gemm_f8_e4m3_cp_async_wmma_64x64_f16_cuda_kernel,
    gemm_f8_e4m3_cp_async_wmma_128x128_cuda_kernel, gemm_q8_0_cp_async_wmma_128x128_cuda_kernel,
};
use crate::kernels::backend::{Device, GpuBuffer};
use crate::kernels::cuda::{CudaCapabilities, cuda_cp_async_enabled};
use cubecl::prelude::*;
use half::{bf16, f16};

#[allow(clippy::too_many_arguments)]
fn launch_half_cp_async<F: Float + CubeElement>(
    dev: &Device,
    w_arg: BufferArg,
    x: &GpuBuffer,
    out: &GpuBuffer,
    batch: usize,
    rows: usize,
    cols: usize,
    tile_m: usize,
    tile_n: usize,
    tile_k: usize,
    stride: usize,
    x_scale: f32,
    inv_x_scale: f32,
) {
    let count = CubeCount::Static(
        rows.div_ceil(tile_n) as u32,
        batch.div_ceil(tile_m) as u32,
        1,
    );
    unsafe {
        if tile_m == 64 && tile_n == 64 {
            gemm_half_cp_async_wmma_64x64_cuda_kernel::launch_unchecked::<F>(
                &dev.client,
                count,
                CubeDim::new_1d(128),
                w_arg,
                x.as_vec4_arg(),
                out.as_arg(),
                batch as u32,
                rows as u32,
                cols as u32,
                x_scale,
                inv_x_scale,
                tile_k,
                stride,
            );
        } else if tile_m == 128 {
            gemm_half_cp_async_wmma_128x128_cuda_kernel::launch_unchecked::<F>(
                &dev.client,
                count,
                CubeDim::new_1d(256),
                w_arg,
                x.as_vec4_arg(),
                out.as_arg(),
                batch as u32,
                rows as u32,
                cols as u32,
                x_scale,
                inv_x_scale,
                tile_k,
                stride,
            );
        } else {
            gemm_half_cp_async_wmma_64x128_cuda_kernel::launch_unchecked::<F>(
                &dev.client,
                count,
                CubeDim::new_1d(256),
                w_arg,
                x.as_vec4_arg(),
                out.as_arg(),
                batch as u32,
                rows as u32,
                cols as u32,
                x_scale,
                inv_x_scale,
                tile_k,
                stride,
            );
        }
    }
    dev.record_launch();
}

/// Capability-gated CUDA high-occupancy `64x64x64` (`4` warps, 8-wide L2 swizzle) raw GGML
/// `Q4_K Direct` FP16 WMMA kernel for medium-batch (`B = 9..=48`) decode & prefill where
/// `64x128` under-populates high-SM GPUs.
#[allow(clippy::too_many_arguments)]
pub fn try_gemm_q4k_direct_wmma_64x64_cuda(
    dev: &Device,
    raw_u32: &GpuBuffer,
    x: &GpuBuffer,
    out: &GpuBuffer,
    batch: usize,
    rows: usize,
    cols: usize,
) -> bool {
    let Some(caps) = CudaCapabilities::from_device(dev) else {
        return false;
    };
    if !cuda_cp_async_enabled()
        || caps.sm_version < 80
        || !dev.has_fixed_plane_dim(32)
        || !dev.supports_cmma_f16_f32
        || !(9..=48).contains(&batch)
        || rows == 0
        || !cols.is_multiple_of(256)
        || !raw_u32.len.is_multiple_of(4)
        || !x.len.is_multiple_of(4)
    {
        return false;
    }
    let count = CubeCount::Static(rows.div_ceil(64) as u32, batch.div_ceil(64) as u32, 1);
    unsafe {
        gemm_q4k_direct_wmma_64x64_bk64_cuda_kernel::launch_unchecked(
            &dev.client,
            count,
            CubeDim::new_1d(128),
            raw_u32.as_vec4_arg(),
            x.as_vec4_arg(),
            out.as_arg(),
            batch as u32,
            rows as u32,
            cols as u32,
        );
    }
    dev.record_launch();
    true
}

/// Capability-gated CUDA BF16 WMMA prefill GEMM (`sm_80+`): uses double-buffered `cp.async`
/// when hardware `mbarrier` is available (`sm_90+`), and vectorized `BK=64` 128-bit L2-swizzled
/// `64x64` / `128x128` Tensor Core staging on Ampere/Ada (`sm_80`/`sm_89`).
pub fn try_gemm_bf16_cp_async_wmma_cuda(
    dev: &Device,
    w_packed: &GpuBuffer,
    x: &GpuBuffer,
    out: &GpuBuffer,
    batch: usize,
    rows: usize,
    cols: usize,
) -> bool {
    let Some(caps) = CudaCapabilities::from_device(dev) else {
        return false;
    };
    if !cuda_cp_async_enabled()
        || !dev.has_fixed_plane_dim(32)
        || !dev.supports_cmma_bf16_f32
        || batch < 16
        || cols < 32
        || !cols.is_multiple_of(32)
        || !x.len.is_multiple_of(4)
        || !w_packed.len.is_multiple_of(4)
    {
        return false;
    }
    let cfg = caps.select_wmma_tile(batch, rows, cols, false);
    if !cfg.use_bf16 {
        return false;
    }
    if cfg.use_cp_async {
        launch_half_cp_async::<bf16>(
            dev,
            w_packed.as_bf16_arg(),
            x,
            out,
            batch,
            rows,
            cols,
            cfg.tile_m,
            cfg.tile_n,
            cfg.tile_k,
            cfg.smem_stride_elems,
            1.0,
            1.0,
        );
        return true;
    }
    if caps.sm_version >= 80 && cols.is_multiple_of(64) && cfg.smem_stride_elems == 72 {
        const BK64_64X64_SMEM: usize = 2 * 64 * 72 * 2 + 1024 * 4;
        const BK64_128X128_SMEM: usize = 2 * 128 * 72 * 2 + 2048 * 4;
        let use_128 = cfg.tile_m == 128
            && cfg.tile_n == 128
            && BK64_128X128_SMEM <= caps.max_shared_mem_bytes;
        if !use_128 && BK64_64X64_SMEM > caps.max_shared_mem_bytes {
            return false;
        }
        unsafe {
            if !use_128 {
                let count =
                    CubeCount::Static(rows.div_ceil(64) as u32, batch.div_ceil(64) as u32, 1);
                gemm_half_bk64_wmma_64x64_cuda_kernel::launch_unchecked::<bf16>(
                    &dev.client,
                    count,
                    CubeDim::new_1d(128),
                    w_packed.as_vec4_arg(),
                    x.as_vec4_arg(),
                    out.as_arg(),
                    batch as u32,
                    rows as u32,
                    cols as u32,
                    1.0,
                    1.0,
                    72,
                );
            } else {
                let count =
                    CubeCount::Static(rows.div_ceil(128) as u32, batch.div_ceil(128) as u32, 1);
                gemm_half_bk64_wmma_128x128_cuda_kernel::launch_unchecked::<bf16>(
                    &dev.client,
                    count,
                    CubeDim::new_1d(256),
                    w_packed.as_vec4_arg(),
                    x.as_vec4_arg(),
                    out.as_arg(),
                    batch as u32,
                    rows as u32,
                    cols as u32,
                    1.0,
                    1.0,
                    72,
                );
            }
        }
        dev.record_launch();
        return true;
    }
    false
}

/// Capability-gated CUDA FP16 WMMA prefill GEMM (`sm_80+`): uses double-buffered `cp.async`
/// when hardware `mbarrier` is available (`sm_90+`), and vectorized `BK=64` 128-bit L2-swizzled
/// `64x64` / `128x128` Tensor Core staging on Ampere/Ada (`sm_80`/`sm_89`).
pub fn try_gemm_f16_cp_async_wmma_cuda(
    dev: &Device,
    w_packed: &GpuBuffer,
    x: &GpuBuffer,
    out: &GpuBuffer,
    batch: usize,
    rows: usize,
    cols: usize,
) -> bool {
    let Some(caps) = CudaCapabilities::from_device(dev) else {
        return false;
    };
    if !cuda_cp_async_enabled()
        || !dev.has_fixed_plane_dim(32)
        || !dev.supports_cmma_f16_f32
        || batch < 16
        || cols < 32
        || !cols.is_multiple_of(32)
        || !x.len.is_multiple_of(4)
        || !w_packed.len.is_multiple_of(4)
    {
        return false;
    }
    let cfg = caps.select_wmma_tile(batch, rows, cols, false);
    if cfg.use_cp_async {
        // F16 WMMA down-scales activations by 1/16 to prevent intermediate FP16 overflow.
        launch_half_cp_async::<f16>(
            dev,
            w_packed.as_f16_arg(),
            x,
            out,
            batch,
            rows,
            cols,
            cfg.tile_m,
            cfg.tile_n,
            cfg.tile_k,
            cfg.smem_stride_elems,
            1.0 / 16.0,
            16.0,
        );
        return true;
    }
    if caps.sm_version >= 80 && cols.is_multiple_of(64) && cfg.smem_stride_elems == 72 {
        const BK64_64X64_SMEM: usize = 2 * 64 * 72 * 2 + 1024 * 4;
        const BK64_128X128_SMEM: usize = 2 * 128 * 72 * 2 + 2048 * 4;
        let use_128 = cfg.tile_m == 128
            && cfg.tile_n == 128
            && BK64_128X128_SMEM <= caps.max_shared_mem_bytes;
        if !use_128 && BK64_64X64_SMEM > caps.max_shared_mem_bytes {
            return false;
        }
        unsafe {
            if !use_128 {
                let count =
                    CubeCount::Static(rows.div_ceil(64) as u32, batch.div_ceil(64) as u32, 1);
                gemm_half_bk64_wmma_64x64_cuda_kernel::launch_unchecked::<f16>(
                    &dev.client,
                    count,
                    CubeDim::new_1d(128),
                    w_packed.as_vec4_arg(),
                    x.as_vec4_arg(),
                    out.as_arg(),
                    batch as u32,
                    rows as u32,
                    cols as u32,
                    1.0 / 16.0,
                    16.0,
                    72,
                );
            } else {
                let count =
                    CubeCount::Static(rows.div_ceil(128) as u32, batch.div_ceil(128) as u32, 1);
                gemm_half_bk64_wmma_128x128_cuda_kernel::launch_unchecked::<f16>(
                    &dev.client,
                    count,
                    CubeDim::new_1d(256),
                    w_packed.as_vec4_arg(),
                    x.as_vec4_arg(),
                    out.as_arg(),
                    batch as u32,
                    rows as u32,
                    cols as u32,
                    1.0 / 16.0,
                    16.0,
                    72,
                );
            }
        }
        dev.record_launch();
        return true;
    }
    false
}

#[allow(clippy::too_many_arguments)]
fn launch_packed_b8_cp_async_wmma_cuda(
    dev: &Device,
    w_packed_u32: &GpuBuffer,
    w_scales: Option<&GpuBuffer>,
    x: &GpuBuffer,
    out: &GpuBuffer,
    batch: usize,
    rows: usize,
    cols: usize,
    is_fp8: bool,
) -> bool {
    let Some(caps) = CudaCapabilities::from_device(dev) else {
        return false;
    };
    if !cuda_cp_async_enabled()
        || !dev.has_fixed_plane_dim(32)
        || !dev.supports_cmma_f16_f32
        || batch < 16
        || cols < 32
        || !cols.is_multiple_of(32)
        || !x.len.is_multiple_of(4)
        || !w_packed_u32.len.is_multiple_of(4)
    {
        return false;
    }
    let cfg = caps.select_wmma_tile(batch, rows, cols, true);
    let (has_row_scale, scales_buf) = match w_scales {
        Some(s) => (true, s),
        None => (false, x),
    };
    if cfg.use_cp_async && cfg.tile_m == 64 && matches!(cfg.tile_n, 64 | 128) {
        let count = CubeCount::Static(rows.div_ceil(64) as u32, batch.div_ceil(64) as u32, 1);
        unsafe {
            gemm_f8_e4m3_cp_async_wmma_64x64_f16_cuda_kernel::launch_unchecked(
                &dev.client,
                count,
                CubeDim::new_1d(128),
                w_packed_u32.as_arg(),
                scales_buf.as_arg(),
                x.as_vec4_arg(),
                out.as_arg(),
                batch as u32,
                rows as u32,
                cols as u32,
                cfg.tile_k,
                cfg.smem_stride_elems,
                has_row_scale,
                is_fp8,
            );
        }
        dev.record_launch();
        return true;
    }
    let count = CubeCount::Static(rows.div_ceil(128) as u32, batch.div_ceil(128) as u32, 1);
    let dim = CubeDim::new_1d(256);
    if cfg.use_cp_async && cfg.tile_m == 128 {
        unsafe {
            if cfg.use_bf16 {
                gemm_f8_e4m3_cp_async_wmma_128x128_cuda_kernel::launch_unchecked::<bf16>(
                    &dev.client,
                    count,
                    dim,
                    w_packed_u32.as_arg(),
                    scales_buf.as_arg(),
                    x.as_vec4_arg(),
                    out.as_arg(),
                    batch as u32,
                    rows as u32,
                    cols as u32,
                    cfg.tile_k,
                    cfg.smem_stride_elems,
                    has_row_scale,
                    is_fp8,
                );
            } else {
                gemm_f8_e4m3_cp_async_wmma_128x128_cuda_kernel::launch_unchecked::<f16>(
                    &dev.client,
                    count,
                    dim,
                    w_packed_u32.as_arg(),
                    scales_buf.as_arg(),
                    x.as_vec4_arg(),
                    out.as_arg(),
                    batch as u32,
                    rows as u32,
                    cols as u32,
                    cfg.tile_k,
                    cfg.smem_stride_elems,
                    has_row_scale,
                    is_fp8,
                );
            }
        }
        dev.record_launch();
        return true;
    }
    if cols.is_multiple_of(64) && cfg.smem_stride_elems == 72 {
        const BK64_64X64_SMEM: usize = 2 * 64 * 72 * 2 + 1024 * 4;
        const BK64_128X128_SMEM: usize = 2 * 128 * 72 * 2 + 2048 * 4;
        let use_128 = cfg.tile_m == 128
            && cfg.tile_n == 128
            && BK64_128X128_SMEM <= caps.max_shared_mem_bytes;
        if !use_128 && BK64_64X64_SMEM > caps.max_shared_mem_bytes {
            return false;
        }
        unsafe {
            if !use_128 {
                let count64 =
                    CubeCount::Static(rows.div_ceil(64) as u32, batch.div_ceil(64) as u32, 1);
                gemm_f8_e4m3_bk64_wmma_64x64_f16_cuda_kernel::launch_unchecked(
                    &dev.client,
                    count64,
                    CubeDim::new_1d(128),
                    w_packed_u32.as_vec4_arg(),
                    scales_buf.as_arg(),
                    x.as_vec4_arg(),
                    out.as_arg(),
                    batch as u32,
                    rows as u32,
                    cols as u32,
                    72,
                    has_row_scale,
                    is_fp8,
                );
            } else {
                gemm_f8_e4m3_bk64_wmma_128x128_cuda_kernel::launch_unchecked(
                    &dev.client,
                    count,
                    dim,
                    w_packed_u32.as_vec4_arg(),
                    scales_buf.as_arg(),
                    x.as_vec4_arg(),
                    out.as_arg(),
                    batch as u32,
                    rows as u32,
                    cols as u32,
                    72,
                    has_row_scale,
                    is_fp8,
                );
            }
        }
        dev.record_launch();
        return true;
    }
    false
}

/// Capability-gated CUDA `cp.async` double-buffered FP8 (`F8_E4M3`) WMMA prefill GEMM (`sm_80+`,
/// native FP8 tensor-core tier on `sm_89+`).
#[allow(clippy::too_many_arguments)]
pub fn gemm_f8_e4m3_cp_async_wmma_cuda(
    dev: &Device,
    w_fp8_u32: &GpuBuffer,
    w_scales: Option<&GpuBuffer>,
    x: &GpuBuffer,
    out: &GpuBuffer,
    batch: usize,
    rows: usize,
    cols: usize,
) -> bool {
    launch_packed_b8_cp_async_wmma_cuda(dev, w_fp8_u32, w_scales, x, out, batch, rows, cols, true)
}

/// Capability-gated CUDA `cp.async` double-buffered `W8A8` per-row signed `INT8` WMMA prefill
/// GEMM (`sm_80+`, optimal on `sm_89+`), hoisting per-row scales to the epilogue.
#[allow(clippy::too_many_arguments)]
pub fn try_gemm_w8a8_per_row_cp_async_wmma_cuda(
    dev: &Device,
    w_i8_u32: &GpuBuffer,
    w_scales: &GpuBuffer,
    x: &GpuBuffer,
    out: &GpuBuffer,
    batch: usize,
    rows: usize,
    cols: usize,
) -> bool {
    if w_scales.len < rows || batch.checked_mul(rows).is_none_or(|min| out.len < min) {
        return false;
    }
    launch_packed_b8_cp_async_wmma_cuda(
        dev,
        w_i8_u32,
        Some(w_scales),
        x,
        out,
        batch,
        rows,
        cols,
        false,
    )
}

/// Capability-gated CUDA `cp.async` double-buffered `Q8_0 SoA` BF16 WMMA prefill GEMM (`sm_80+`).
#[allow(clippy::too_many_arguments)]
pub fn try_gemm_q8_0_cp_async_wmma_cuda(
    dev: &Device,
    qs: &GpuBuffer,
    scales: &GpuBuffer,
    x: &GpuBuffer,
    out: &GpuBuffer,
    batch: usize,
    rows: usize,
    cols: usize,
    qs_row_stride_u32: usize,
    scales_per_row_u32: usize,
    x_scale: f32,
    inv_x_scale: f32,
) -> bool {
    let Some(caps) = CudaCapabilities::from_device(dev) else {
        return false;
    };
    if !cuda_cp_async_enabled()
        || !dev.has_fixed_plane_dim(32)
        || !dev.supports_cmma_bf16_f32
        || batch < 128
        || cols < 32
        || !cols.is_multiple_of(32)
        || !qs_row_stride_u32.is_multiple_of(4)
        || !qs.len.is_multiple_of(4)
        || !x.len.is_multiple_of(4)
    {
        return false;
    }
    let cfg = caps.select_wmma_tile(batch, rows, cols, true);
    if !cfg.use_cp_async || !cfg.use_bf16 {
        return false;
    }
    // Exact footprint of gemm_q8_0_cp_async_wmma_128x128_cuda_kernel:
    // sh_qs (2 * 128 * tile_k B) + sh_w (128 * stride * 2 B) + sh_x (2 * 128 * stride * 2 B)
    // + sh_out (2048 * 4 B) + barriers (64 B).
    let q8_smem =
        |tk: usize, stride: usize| -> usize { 2 * 128 * tk + 3 * 128 * stride * 2 + 2048 * 4 + 64 };
    let (tile_k, stride) =
        if q8_smem(cfg.tile_k, cfg.smem_stride_elems) <= caps.max_shared_mem_bytes {
            (cfg.tile_k, cfg.smem_stride_elems)
        } else if cfg.tile_k > 32 && q8_smem(32, 40) <= caps.max_shared_mem_bytes {
            (32, 40)
        } else {
            return false;
        };
    let count = CubeCount::Static(rows.div_ceil(128) as u32, batch.div_ceil(128) as u32, 1);
    let dim = CubeDim::new_1d(256);
    unsafe {
        gemm_q8_0_cp_async_wmma_128x128_cuda_kernel::launch_unchecked::<bf16>(
            &dev.client,
            count,
            dim,
            qs.as_arg(),
            scales.as_f16_arg(),
            x.as_vec4_arg(),
            out.as_arg(),
            batch as u32,
            rows as u32,
            cols as u32,
            qs_row_stride_u32 as u32,
            (scales_per_row_u32 * 2) as u32,
            x_scale,
            inv_x_scale,
            tile_k,
            stride,
        );
    }
    dev.record_launch();
    true
}
