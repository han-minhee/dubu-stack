use super::super::cmma_i8::*;
use super::super::cmma8_metal::*;
use super::super::f32_f16::*;
use super::super::tile_helpers::*;
use super::super::*;
use super::{
    gemm_q8_0_wmma_64x128_bk64_w32_kernel, gemm_q8_0_wmma_64x128_kernel,
    gemm_q8_0_wmma_64x128_w32_kernel, gemm_q8_0_wmma_64x128_w64_kernel,
    gemm_q8_0_wmma_128x128_w32_kernel, gemm_q8_0_wmma_128x128_w64_kernel,
};
use crate::core::TargetFamily;
use crate::kernels::backend::{Device, GpuBuffer};
use crate::kernels::t1_layout::Q8GemmT1Path;
use half::{bf16, f16};

/// Whether `launch_wmma_q8_0` should pick the `128x128x32` tile over `64x128`.
///
/// Bandwidth-limited CUDA UMA parts (DGX Spark / GB10 / RTX Spark / Jetson Thor & Orin)
/// benefit from `128x128` at `batch >= 128` on wide projections (`rows >= 2048`) to halve
/// LPDDR5x weight reads, while high-SM discrete NVIDIA GPUs keep `64x128` until `batch >= 192`
/// to preserve SM occupancy across 108-170 SMs.
#[inline]
pub(crate) fn wmma_q8_use_128_tile(
    is_w32: bool,
    is_w64_uma: bool,
    is_cuda_uma: bool,
    batch: usize,
    rows: usize,
) -> bool {
    if is_w32 {
        batch >= 192 || (is_cuda_uma && batch >= 128 && rows >= 2048)
    } else {
        batch >= 65 && is_w64_uma
    }
}

#[allow(clippy::too_many_arguments)]
pub(crate) fn launch_wmma_q8_0<F: Float + CubeElement>(
    dev: &Device,
    qs: &GpuBuffer,
    scales: &GpuBuffer,
    x: &GpuBuffer,
    out: &GpuBuffer,
    partial_scratch: Option<&GpuBuffer>,
    batch: usize,
    rows: usize,
    cols: usize,
    qs_row_stride_u32: usize,
    scales_per_row_u32: usize,
    x_scale: f32,
    inv_x_scale: f32,
) {
    let is_w32 = dev.plane_size_min == 32 && dev.profile.plane_dim == 32;
    let is_w64_uma = dev.profile.plane_dim == 64;
    let is_cuda_uma = dev.profile.backend_name == "cuda" && dev.profile.unified_memory;
    let use_128 = wmma_q8_use_128_tile(is_w32, is_w64_uma, is_cuda_uma, batch, rows);
    let tile_m = if use_128 { 128 } else { 64 };
    let use_bk64 = !use_128
        && is_w32
        && cols.is_multiple_of(64)
        && dev.profile.max_shared_mem_bytes >= 48 * 1024;
    let m_tiles = batch.div_ceil(tile_m);
    let n_tiles = rows.div_ceil(128);
    let k_units = if use_bk64 { cols / 64 } else { cols / 32 };
    let k_split = pick_gemm_ksplit(
        partial_scratch,
        m_tiles,
        n_tiles,
        k_units,
        batch,
        rows,
        cols,
    );
    if k_split == 1
        && crate::kernels::cuda::try_gemm_q8_0_cp_async_wmma_cuda(
            dev,
            qs,
            scales,
            x,
            out,
            batch,
            rows,
            cols,
            qs_row_stride_u32,
            scales_per_row_u32,
            x_scale,
            inv_x_scale,
        )
    {
        return;
    }
    let target = if k_split > 1 {
        partial_scratch.unwrap()
    } else {
        out
    };
    let count = CubeCount::Static(n_tiles as u32, m_tiles as u32, k_split);
    let dim = CubeDim::new_1d(256);
    unsafe {
        if is_w32 {
            if use_128 {
                gemm_q8_0_wmma_128x128_w32_kernel::launch_unchecked::<F>(
                    &dev.client,
                    count,
                    dim,
                    qs.as_vec4_arg(),
                    scales.as_f16_arg(),
                    x.as_vec4_arg(),
                    target.as_arg(),
                    batch as u32,
                    rows as u32,
                    cols as u32,
                    qs_row_stride_u32 as u32,
                    scales_per_row_u32 as u32,
                    k_split,
                    x_scale,
                    inv_x_scale,
                    dev.wmma_f16_stride(32),
                );
            } else if use_bk64 {
                gemm_q8_0_wmma_64x128_bk64_w32_kernel::launch_unchecked::<F>(
                    &dev.client,
                    count,
                    dim,
                    qs.as_vec4_arg(),
                    scales.as_f16_arg(),
                    x.as_vec4_arg(),
                    target.as_arg(),
                    batch as u32,
                    rows as u32,
                    cols as u32,
                    qs_row_stride_u32 as u32,
                    scales_per_row_u32 as u32,
                    k_split,
                    x_scale,
                    inv_x_scale,
                    dev.wmma_f16_stride(64),
                );
            } else {
                gemm_q8_0_wmma_64x128_w32_kernel::launch_unchecked::<F>(
                    &dev.client,
                    count,
                    dim,
                    qs.as_vec4_arg(),
                    scales.as_f16_arg(),
                    x.as_vec4_arg(),
                    target.as_arg(),
                    batch as u32,
                    rows as u32,
                    cols as u32,
                    qs_row_stride_u32 as u32,
                    scales_per_row_u32 as u32,
                    k_split,
                    x_scale,
                    inv_x_scale,
                );
            }
        } else if is_w64_uma {
            if use_128 {
                gemm_q8_0_wmma_128x128_w64_kernel::launch_unchecked::<F>(
                    &dev.client,
                    count,
                    dim,
                    qs.as_vec4_arg(),
                    scales.as_f16_arg(),
                    x.as_vec4_arg(),
                    target.as_arg(),
                    batch as u32,
                    rows as u32,
                    cols as u32,
                    qs_row_stride_u32 as u32,
                    scales_per_row_u32 as u32,
                    k_split,
                    x_scale,
                    inv_x_scale,
                    dev.wmma_f16_stride(32),
                );
            } else {
                gemm_q8_0_wmma_64x128_w64_kernel::launch_unchecked::<F>(
                    &dev.client,
                    count,
                    dim,
                    qs.as_vec4_arg(),
                    scales.as_f16_arg(),
                    x.as_vec4_arg(),
                    target.as_arg(),
                    batch as u32,
                    rows as u32,
                    cols as u32,
                    qs_row_stride_u32 as u32,
                    scales_per_row_u32 as u32,
                    k_split,
                    x_scale,
                    inv_x_scale,
                );
            }
        } else {
            gemm_q8_0_wmma_64x128_kernel::launch_unchecked::<F>(
                &dev.client,
                count,
                dim,
                qs.as_vec4_arg(),
                scales.as_f16_arg(),
                x.as_vec4_arg(),
                target.as_arg(),
                batch as u32,
                rows as u32,
                cols as u32,
                qs_row_stride_u32 as u32,
                scales_per_row_u32 as u32,
                k_split,
                x_scale,
                inv_x_scale,
            );
        }
    }
    dev.record_launch();
    if k_split > 1 {
        reduce_gemm_ksplit(dev, target, out, batch, rows, k_split);
    }
}
#[allow(clippy::too_many_arguments)]
pub fn gemm_q8_0_soa_with_scratch(
    dev: &Device,
    qs: &GpuBuffer,
    scales: &GpuBuffer,
    x: &GpuBuffer,
    out: &GpuBuffer,
    partial_scratch: Option<&GpuBuffer>,
    x_q8_qs: Option<&GpuBuffer>,
    x_q8_scales: Option<&GpuBuffer>,
    batch: usize,
    rows: usize,
    cols: usize,
    qs_row_stride_u32: usize,
    scales_per_row_u32: usize,
) {
    gemm_q8_0_soa_with_scratch_inner(
        dev,
        qs,
        scales,
        x,
        out,
        partial_scratch,
        x_q8_qs,
        x_q8_scales,
        batch,
        rows,
        cols,
        qs_row_stride_u32,
        scales_per_row_u32,
        false,
        Q8GemmT1Path::WithScratch,
    );
}
#[allow(clippy::too_many_arguments)]
pub fn gemm_q8_0_soa_with_prequantized_scratch(
    dev: &Device,
    qs: &GpuBuffer,
    scales: &GpuBuffer,
    x: &GpuBuffer,
    out: &GpuBuffer,
    partial_scratch: Option<&GpuBuffer>,
    x_q8_qs: Option<&GpuBuffer>,
    x_q8_scales: Option<&GpuBuffer>,
    batch: usize,
    rows: usize,
    cols: usize,
    qs_row_stride_u32: usize,
    scales_per_row_u32: usize,
) {
    gemm_q8_0_soa_with_scratch_inner(
        dev,
        qs,
        scales,
        x,
        out,
        partial_scratch,
        x_q8_qs,
        x_q8_scales,
        batch,
        rows,
        cols,
        qs_row_stride_u32,
        scales_per_row_u32,
        true,
        Q8GemmT1Path::WithScratch,
    );
}
/// Stamp proving `(x_q8_qs, x_q8_scales)` was populated for `(batch, cols)` on the exact
/// immediately preceding kernel launch on this thread (with no intervening writes to `x`).
#[derive(Clone, Copy, PartialEq, Eq)]
struct Q8ScratchStamp {
    launch_count: u64,
    batch: usize,
    cols: usize,
    qs_len: usize,
    sc_len: usize,
}

thread_local! {
    static LAST_Q8_SCRATCH_STAMP: std::cell::Cell<Option<Q8ScratchStamp>> =
        const { std::cell::Cell::new(None) };
}

#[inline]
fn q8_scratch_is_fresh(
    dev: &Device,
    x_q8_qs: Option<&GpuBuffer>,
    x_q8_scales: Option<&GpuBuffer>,
    batch: usize,
    cols: usize,
) -> bool {
    let (Some(xq), Some(xs)) = (x_q8_qs, x_q8_scales) else {
        return false;
    };
    LAST_Q8_SCRATCH_STAMP.with(|cell| {
        cell.get()
            == Some(Q8ScratchStamp {
                launch_count: dev.launch_count(),
                batch,
                cols,
                qs_len: xq.len,
                sc_len: xs.len,
            })
    })
}

#[inline]
fn record_q8_scratch_fresh(
    dev: &Device,
    x_q8_qs: Option<&GpuBuffer>,
    x_q8_scales: Option<&GpuBuffer>,
    batch: usize,
    cols: usize,
) {
    if let (Some(xq), Some(xs)) = (x_q8_qs, x_q8_scales) {
        LAST_Q8_SCRATCH_STAMP.with(|cell| {
            cell.set(Some(Q8ScratchStamp {
                launch_count: dev.launch_count(),
                batch,
                cols,
                qs_len: xq.len,
                sc_len: xs.len,
            }));
        });
    } else {
        clear_q8_scratch_stamp();
    }
}

#[inline]
fn clear_q8_scratch_stamp() {
    LAST_Q8_SCRATCH_STAMP.with(|cell| cell.set(None));
}

#[allow(clippy::too_many_arguments)]
pub(crate) fn gemm_q8_0_soa_with_scratch_inner(
    dev: &Device,
    qs: &GpuBuffer,
    scales: &GpuBuffer,
    x: &GpuBuffer,
    out: &GpuBuffer,
    partial_scratch: Option<&GpuBuffer>,
    x_q8_qs: Option<&GpuBuffer>,
    x_q8_scales: Option<&GpuBuffer>,
    batch: usize,
    rows: usize,
    cols: usize,
    qs_row_stride_u32: usize,
    scales_per_row_u32: usize,
    x_already_quantized: bool,
    t1_path: Q8GemmT1Path,
) {
    // Only trust `x_already_quantized` when `(x_q8_qs, x_q8_scales)` was populated on the exact
    // immediately preceding launch with matching `(batch, cols)` — e.g. if an earlier `wq` call
    // took `try_gemm_q8_0_t1` / FP16 WMMA / a non-Q8_0 format, `wk` must quantize `x` once before
    // `wv` reuses it.
    let eff_preq =
        x_already_quantized && q8_scratch_is_fresh(dev, x_q8_qs, x_q8_scales, batch, cols);
    if dev.profile.backend_name == "cpu" {
        clear_q8_scratch_stamp();
        #[cfg(all(feature = "cpu", target_arch = "x86_64"))]
        if crate::kernels::cpu_q8::try_linear(
            dev,
            qs,
            scales,
            x,
            out,
            rows,
            cols,
            qs_row_stride_u32,
            scales_per_row_u32,
            batch,
        ) {
            return;
        }
        // Reuse weights across small batches without a GPU tile's shared barriers.
        use crate::kernels::gemv::{MAX_GEMV_BATCH, gemv_q8_0_soa_strided};
        for start in (0..batch).step_by(MAX_GEMV_BATCH) {
            let n = (batch - start).min(MAX_GEMV_BATCH);
            gemv_q8_0_soa_strided(
                dev,
                qs,
                scales,
                &x.slice_elems(start * cols, n * cols),
                &out.slice_elems(start * rows, n * rows),
                rows,
                cols,
                qs_row_stride_u32,
                scales_per_row_u32,
                n,
            );
        }
        return;
    }
    let vec4_ok = cols.is_multiple_of(32)
        && qs.len.is_multiple_of(4)
        && x.len.is_multiple_of(4)
        && qs_row_stride_u32.is_multiple_of(4);
    let (x_scale_f16, inv_x_scale_f16) = if cols > 16384 {
        (1.0f32 / 32.0f32, 32.0f32)
    } else {
        (1.0f32, 1.0f32)
    };

    let gemm_mode = uma_gemm_mode();
    // T1 f32 output is bit-identical to the CubeCL f16 WMMA baseline on the
    // Q8_0SoA with_scratch path (default-on for batch >= 64): full-K when the
    // baseline picks `k_split == 1`, and baseline-matching split-K ranges +
    // the shared reduce when `pick_gemm_ksplit` splits K. Mirror the baseline
    // tile/ksplit selection here so the T1 gate and split partition match the
    // geometry the fallback would use. The generic strided path (legacy i8
    // baseline) stays opt-in and always has `partial_scratch = None`.
    #[cfg(all(feature = "hip", target_os = "linux"))]
    let baseline_geom = crate::kernels::t1_layout::q8_gemm_baseline_geom(
        batch,
        rows,
        cols,
        dev.plane_size_min == 32 && dev.profile.plane_dim == 32,
        dev.profile.plane_dim == 64,
        dev.profile.max_shared_mem_bytes,
    );
    #[cfg(all(feature = "hip", target_os = "linux"))]
    let baseline_ksplit = pick_gemm_ksplit(
        partial_scratch,
        baseline_geom.m_tiles,
        baseline_geom.n_tiles,
        baseline_geom.k_units,
        batch,
        rows,
        cols,
    );
    #[cfg(all(feature = "hip", target_os = "linux"))]
    if matches!(
        gemm_mode,
        GemmModeOverride::Auto | GemmModeOverride::WmmaF16
    ) && crate::kernels::hiprtc::try_gemm_q8_0_t1(
        dev,
        qs,
        scales,
        x,
        out,
        partial_scratch,
        batch,
        rows,
        cols,
        qs_row_stride_u32,
        scales_per_row_u32,
        t1_path,
        baseline_ksplit,
        baseline_geom.k_unit,
    ) {
        clear_q8_scratch_stamp();
        return;
    }
    #[cfg(not(all(feature = "hip", target_os = "linux")))]
    let _ = t1_path;
    match gemm_mode {
        GemmModeOverride::CmmaI8 => {
            if try_cmma_i8_gemm(
                dev,
                qs,
                scales,
                x,
                out,
                partial_scratch,
                x_q8_qs,
                x_q8_scales,
                batch,
                rows,
                cols,
                qs_row_stride_u32,
                scales_per_row_u32,
                eff_preq,
            ) {
                record_q8_scratch_fresh(dev, x_q8_qs, x_q8_scales, batch, cols);
                return;
            }
        }
        GemmModeOverride::WmmaF16 => {
            if dev.supports_cmma_f16_f32 && vec4_ok {
                launch_wmma_q8_0::<f16>(
                    dev,
                    qs,
                    scales,
                    x,
                    out,
                    partial_scratch,
                    batch,
                    rows,
                    cols,
                    qs_row_stride_u32,
                    scales_per_row_u32,
                    x_scale_f16,
                    inv_x_scale_f16,
                );
                clear_q8_scratch_stamp();
                return;
            }
        }
        GemmModeOverride::WmmaBf16 => {
            if dev.supports_cmma_bf16_f32 && vec4_ok {
                launch_wmma_q8_0::<bf16>(
                    dev,
                    qs,
                    scales,
                    x,
                    out,
                    partial_scratch,
                    batch,
                    rows,
                    cols,
                    qs_row_stride_u32,
                    scales_per_row_u32,
                    1.0f32,
                    1.0f32,
                );
                clear_q8_scratch_stamp();
                return;
            }
        }
        GemmModeOverride::Dp4a => {
            if try_dp4a_gemm(
                dev,
                qs,
                scales,
                x,
                out,
                partial_scratch,
                x_q8_qs,
                x_q8_scales,
                batch,
                rows,
                cols,
                qs_row_stride_u32,
                scales_per_row_u32,
                eff_preq,
            ) {
                record_q8_scratch_fresh(dev, x_q8_qs, x_q8_scales, batch, cols);
                return;
            }
        }
        GemmModeOverride::Auto => {}
    }

    if dev.auto_prefers_cmma_i8()
        && dev.recipe_q8_0_i8_wmma()
        && try_cmma_i8_gemm(
            dev,
            qs,
            scales,
            x,
            out,
            partial_scratch,
            x_q8_qs,
            x_q8_scales,
            batch,
            rows,
            cols,
            qs_row_stride_u32,
            scales_per_row_u32,
            eff_preq,
        )
    {
        record_q8_scratch_fresh(dev, x_q8_qs, x_q8_scales, batch, cols);
        return;
    }
    #[cfg(all(feature = "hip", target_os = "linux"))]
    if eff_preq
        && let (Some(xq), Some(xs)) = (x_q8_qs, x_q8_scales)
        && crate::kernels::hiprtc::try_gemm_q8_0_soa_preq_i8(
            dev,
            qs,
            scales,
            xq,
            xs,
            out,
            batch,
            rows,
            cols,
            qs_row_stride_u32,
            scales_per_row_u32,
        )
    {
        record_q8_scratch_fresh(dev, x_q8_qs, x_q8_scales, batch, cols);
        return;
    }
    #[cfg(all(feature = "hip", target_os = "linux"))]
    if !eff_preq {
        if let (Some(xq), Some(xs)) = (x_q8_qs, x_q8_scales)
            && crate::kernels::hiprtc::try_gemm_q8_0_soa_i8_quantizing_into(
                dev,
                qs,
                scales,
                x,
                xq,
                xs,
                out,
                batch,
                rows,
                cols,
                qs_row_stride_u32,
                scales_per_row_u32,
            )
        {
            record_q8_scratch_fresh(dev, x_q8_qs, x_q8_scales, batch, cols);
            return;
        }
        if crate::kernels::hiprtc::try_gemm_q8_0_soa_i8_from_f32(
            dev,
            qs,
            scales,
            x,
            out,
            batch,
            rows,
            cols,
            qs_row_stride_u32,
            scales_per_row_u32,
        ) {
            clear_q8_scratch_stamp();
            return;
        }
    }
    if dev.supports_cmma_f16_f32
        && vec4_ok
        && !(dev.supports_cmma_bf16_f32
            && cols > 8192
            && dev.profile.family != TargetFamily::AmdRdnaUma)
    {
        launch_wmma_q8_0::<f16>(
            dev,
            qs,
            scales,
            x,
            out,
            partial_scratch,
            batch,
            rows,
            cols,
            qs_row_stride_u32,
            scales_per_row_u32,
            x_scale_f16,
            inv_x_scale_f16,
        );
        clear_q8_scratch_stamp();
        return;
    }
    if dev.supports_cmma_bf16_f32 && vec4_ok {
        launch_wmma_q8_0::<bf16>(
            dev,
            qs,
            scales,
            x,
            out,
            partial_scratch,
            batch,
            rows,
            cols,
            qs_row_stride_u32,
            scales_per_row_u32,
            1.0f32,
            1.0f32,
        );
        clear_q8_scratch_stamp();
        return;
    }
    if try_dp4a_gemm(
        dev,
        qs,
        scales,
        x,
        out,
        partial_scratch,
        x_q8_qs,
        x_q8_scales,
        batch,
        rows,
        cols,
        qs_row_stride_u32,
        scales_per_row_u32,
        eff_preq,
    ) {
        record_q8_scratch_fresh(dev, x_q8_qs, x_q8_scales, batch, cols);
        return;
    }
    clear_q8_scratch_stamp();
    if super::super::cmma_xmx::try_gemm_q8_0_soa_xmx(
        dev,
        qs,
        scales,
        x,
        out,
        batch,
        rows,
        cols,
        qs_row_stride_u32,
        scales_per_row_u32,
    ) {
        return;
    }
    if !dev.supports_cmma_f16_f32
        && dev.supports_cmma8_f16_f32
        && dev.profile.plane_dim == 32
        && batch >= 8
        && cols.is_multiple_of(32)
        && x.len.is_multiple_of(4)
    {
        let tile_mode = {
            static MODE: std::sync::OnceLock<u8> = std::sync::OnceLock::new();
            *MODE.get_or_init(|| match std::env::var("DUBU_METAL_CMMA_TILE").as_deref() {
                Ok("64x64") => 1,
                Ok("64x32") => 2,
                Ok("4sg") => 0,
                _ => 3,
            })
        };
        if tile_mode == 3 && cols.is_multiple_of(64) {
            let count = CubeCount::Static(rows.div_ceil(64) as u32, batch.div_ceil(32) as u32, 1);
            unsafe {
                gemm_q8_0_cmma8_64x32_4sg_bk64_metal_kernel::launch_unchecked(
                    &dev.client,
                    count,
                    CubeDim::new_1d(128),
                    qs.as_arg(),
                    scales.as_f16_arg(),
                    x.as_vec4_arg(),
                    out.as_arg(),
                    batch as u32,
                    rows as u32,
                    cols as u32,
                    qs_row_stride_u32 as u32,
                    scales_per_row_u32 as u32,
                    x_scale_f16,
                    inv_x_scale_f16,
                );
            }
        } else if tile_mode == 0 || tile_mode == 3 {
            let count = CubeCount::Static(rows.div_ceil(64) as u32, batch.div_ceil(32) as u32, 1);
            unsafe {
                gemm_q8_0_cmma8_64x32_4sg_metal_kernel::launch_unchecked(
                    &dev.client,
                    count,
                    CubeDim::new_1d(128),
                    qs.as_arg(),
                    scales.as_f16_arg(),
                    x.as_vec4_arg(),
                    out.as_arg(),
                    batch as u32,
                    rows as u32,
                    cols as u32,
                    qs_row_stride_u32 as u32,
                    scales_per_row_u32 as u32,
                    x_scale_f16,
                    inv_x_scale_f16,
                );
            }
        } else if batch <= 32 {
            let count = CubeCount::Static(rows.div_ceil(64) as u32, batch.div_ceil(32) as u32, 1);
            unsafe {
                gemm_q8_0_cmma8_64x32_metal_kernel::launch_unchecked(
                    &dev.client,
                    count,
                    CubeDim::new_1d(256),
                    qs.as_arg(),
                    scales.as_f16_arg(),
                    x.as_vec4_arg(),
                    out.as_arg(),
                    batch as u32,
                    rows as u32,
                    cols as u32,
                    qs_row_stride_u32 as u32,
                    scales_per_row_u32 as u32,
                    x_scale_f16,
                    inv_x_scale_f16,
                );
            }
        } else {
            let count = CubeCount::Static(rows.div_ceil(64) as u32, batch.div_ceil(64) as u32, 1);
            unsafe {
                gemm_q8_0_cmma8_64x64_metal_kernel::launch_unchecked(
                    &dev.client,
                    count,
                    CubeDim::new_1d(256),
                    qs.as_arg(),
                    scales.as_f16_arg(),
                    x.as_vec4_arg(),
                    out.as_arg(),
                    batch as u32,
                    rows as u32,
                    cols as u32,
                    qs_row_stride_u32 as u32,
                    scales_per_row_u32 as u32,
                    x_scale_f16,
                    inv_x_scale_f16,
                );
            }
        }
        dev.record_launch();
        return;
    }
    if dev.supports_f16 && cols <= 8192 && cols.is_multiple_of(32) && x.len.is_multiple_of(4) {
        let (count, dim) = gemm_grid_64x64_wave(batch, rows);
        unsafe {
            gemm_64x64_q_f16_kernel::launch_unchecked(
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
                scales_per_row_u32 as u32,
                false,
            );
        }
        dev.record_launch();
        return;
    }
    if x.len.is_multiple_of(4) {
        launch_gemm_f32_tiled(
            dev,
            qs,
            scales,
            x,
            out,
            batch,
            rows,
            cols,
            qs_row_stride_u32,
            scales_per_row_u32,
            1,
        );
        return;
    }
    let (count, dim) = gemm_grid_32x32(batch, rows);
    unsafe {
        gemm_q8_0_soa_kernel::launch_unchecked(
            &dev.client,
            count,
            dim,
            qs.as_arg(),
            scales.as_arg(),
            x.as_arg(),
            out.as_arg(),
            batch as u32,
            rows as u32,
            cols as u32,
            qs_row_stride_u32 as u32,
            scales_per_row_u32 as u32,
        );
    }
    dev.record_launch();
}
#[allow(clippy::too_many_arguments)]
pub fn gemm_q8_0_soa_strided(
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
) {
    if super::super::wmma_128::try_launch_q8_0_128x128(
        dev,
        qs,
        scales,
        x,
        out,
        batch,
        rows,
        cols,
        qs_row_stride_u32,
        scales_per_row_u32,
    ) {
        return;
    }
    gemm_q8_0_soa_with_scratch_inner(
        dev,
        qs,
        scales,
        x,
        out,
        None,
        None,
        None,
        batch,
        rows,
        cols,
        qs_row_stride_u32,
        scales_per_row_u32,
        false,
        Q8GemmT1Path::Strided,
    );
}
#[allow(clippy::too_many_arguments)]
pub fn gemm_q8_0_soa(
    dev: &Device,
    qs: &GpuBuffer,
    scales: &GpuBuffer,
    x: &GpuBuffer,
    out: &GpuBuffer,
    batch: usize,
    rows: usize,
    cols: usize,
    scales_per_row_u32: usize,
) {
    gemm_q8_0_soa_strided(
        dev,
        qs,
        scales,
        x,
        out,
        batch,
        rows,
        cols,
        cols / 4,
        scales_per_row_u32,
    );
}
