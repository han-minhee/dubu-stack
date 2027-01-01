use super::*;

pub(in super::super) fn try_launch_bf16_128x128(
    dev: &Device,
    w_packed: &GpuBuffer,
    x: &GpuBuffer,
    out: &GpuBuffer,
    batch: usize,
    rows: usize,
    cols: usize,
) -> bool {
    if !(dev.supports_cmma_f16_f32
        && dev.profile.plane_dim == 32
        && dev.profile.max_shared_mem_bytes >= 28 * 1024
        && batch >= 32
        && rows >= 32
        && cols.is_multiple_of(32)
        && x.len.is_multiple_of(4)
        && w_packed.len.is_multiple_of(4))
    {
        return false;
    }
    #[cfg(all(feature = "hip", target_os = "linux"))]
    if crate::kernels::hiprtc::try_gemm_bf16_packed(dev, w_packed, x, out, batch, rows, cols) {
        return true;
    }
    if batch < 128 || rows < 128 {
        return false;
    }
    let count = CubeCount::Static(rows.div_ceil(128) as u32, batch.div_ceil(128) as u32, 1);
    if is_rdna3_hip(dev) {
        if dev.supports_cmma_bf16_f32 {
            unsafe {
                gemm_bf16_packed_wmma_128x128_bk32_rdna3_bf16_kernel::launch_unchecked(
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
            dev.record_launch();
            return true;
        }
        unsafe {
            gemm_bf16_packed_wmma_128x128_bk32_rdna3_kernel::launch_unchecked(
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
        dev.record_launch();
        return true;
    }
    if dev.profile.backend_name == "cuda" && dev.supports_cmma_bf16_f32 {
        unsafe {
            gemm_bf16_packed_wmma_128x128_bk32_w32_kernel::launch_unchecked::<bf16>(
                &dev.client,
                count,
                CubeDim::new_1d(256),
                w_packed.as_vec4_arg(),
                x.as_vec4_arg(),
                out.as_arg(),
                batch as u32,
                rows as u32,
                cols as u32,
                dev.wmma_f16_stride(32),
            );
        }
    } else {
        unsafe {
            gemm_bf16_packed_wmma_128x128_bk32_w32_kernel::launch_unchecked::<f16>(
                &dev.client,
                count,
                CubeDim::new_1d(256),
                w_packed.as_vec4_arg(),
                x.as_vec4_arg(),
                out.as_arg(),
                batch as u32,
                rows as u32,
                cols as u32,
                dev.wmma_f16_stride(32),
            );
        }
    }
    dev.record_launch();
    true
}

pub(in super::super) fn try_launch_f16_128x128(
    dev: &Device,
    w_packed: &GpuBuffer,
    x: &GpuBuffer,
    out: &GpuBuffer,
    batch: usize,
    rows: usize,
    cols: usize,
) -> bool {
    if !(dev.supports_cmma_f16_f32
        && dev.profile.plane_dim == 32
        && dev.profile.max_shared_mem_bytes >= 28 * 1024
        && batch >= 32
        && rows >= 32
        && cols.is_multiple_of(32)
        && x.len.is_multiple_of(4)
        && w_packed.len.is_multiple_of(2))
    {
        return false;
    }
    #[cfg(all(feature = "hip", target_os = "linux"))]
    if crate::kernels::hiprtc::try_gemm_f16_packed(dev, w_packed, x, out, batch, rows, cols) {
        return true;
    }
    if batch < 128 || rows < 128 {
        return false;
    }
    let count = CubeCount::Static(rows.div_ceil(128) as u32, batch.div_ceil(128) as u32, 1);
    if is_rdna3_hip(dev) {
        unsafe {
            gemm_f16_packed_wmma_128x128_bk32_rdna3_kernel::launch_unchecked(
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
        return true;
    }
    unsafe {
        gemm_f16_packed_wmma_128x128_bk32_w32_kernel::launch_unchecked(
            &dev.client,
            count,
            CubeDim::new_1d(256),
            w_packed.as_f16_vec4_arg(),
            x.as_vec4_arg(),
            out.as_arg(),
            batch as u32,
            rows as u32,
            cols as u32,
            dev.wmma_f16_stride(32),
        );
    }
    dev.record_launch();
    true
}

#[allow(clippy::too_many_arguments)]
pub(in super::super) fn try_launch_q8_0_128x128(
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
) -> bool {
    if !(dev.supports_cmma_f16_f32
        && dev.profile.plane_dim == 32
        && dev.profile.max_shared_mem_bytes >= 28 * 1024
        && batch >= 16
        && rows >= 32
        && cols.is_multiple_of(32)
        && qs.len.is_multiple_of(4)
        && qs_row_stride_u32.is_multiple_of(4)
        && x.len.is_multiple_of(4))
    {
        return false;
    }
    #[cfg(all(feature = "hip", target_os = "linux"))]
    if crate::kernels::hiprtc::try_gemm_q8_0_soa(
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
        return true;
    }
    if batch < 128 || rows < 128 {
        return false;
    }
    let (x_scale, inv_x_scale) = if cols > 16384 {
        (1.0f32 / 32.0f32, 32.0f32)
    } else {
        (1.0f32, 1.0f32)
    };
    let count = CubeCount::Static(rows.div_ceil(128) as u32, batch.div_ceil(128) as u32, 1);
    if is_rdna3_hip(dev) {
        unsafe {
            gemm_q8_0_wmma_128x128_bk32_rdna3_kernel::launch_unchecked(
                &dev.client,
                count,
                CubeDim::new_1d(256),
                qs.as_vec4_arg(),
                scales.as_f16_arg(),
                x.as_vec4_arg(),
                out.as_arg(),
                batch as u32,
                rows as u32,
                cols as u32,
                qs_row_stride_u32 as u32,
                scales_per_row_u32 as u32,
                x_scale,
                inv_x_scale,
            );
        }
        dev.record_launch();
        return true;
    }
    unsafe {
        gemm_q8_0_wmma_128x128_bk32_w32_kernel::launch_unchecked(
            &dev.client,
            count,
            CubeDim::new_1d(256),
            qs.as_vec4_arg(),
            scales.as_f16_arg(),
            x.as_vec4_arg(),
            out.as_arg(),
            batch as u32,
            rows as u32,
            cols as u32,
            qs_row_stride_u32 as u32,
            scales_per_row_u32 as u32,
            x_scale,
            inv_x_scale,
            dev.wmma_f16_stride(32),
        );
    }
    dev.record_launch();
    true
}
