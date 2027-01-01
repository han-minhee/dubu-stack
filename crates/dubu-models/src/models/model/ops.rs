use super::*;

use crate::models::config::Result;
use crate::models::dist::DistContext;
use crate::models::scratch::{ExecutionScratch, WeightMatrix};
use dubu_kernels::kernels::{Device, GpuBuffer, gemm, gemv, norm, quant};

#[allow(clippy::too_many_arguments)]
pub(super) fn try_fused_dense_gate_up_swiglu_q8_1(
    dev: &Device,
    gate: &WeightMatrix,
    up: &WeightMatrix,
    x_q8_qs: &GpuBuffer,
    x_q8_scales: &GpuBuffer,
    x_q8_sums: &GpuBuffer,
    out: &GpuBuffer,
    h: usize,
) -> bool {
    #[cfg(all(feature = "hip", target_os = "linux"))]
    {
        if dev.supports_native_dp4a
            && dev.supports_f16
            && h >= 256
            && h.is_multiple_of(256)
            && x_q8_qs.len.is_multiple_of(4)
            && x_q8_sums.len >= h / 32
            && let (
                WeightMatrix::Q4KDirect {
                    raw_u32: g_raw,
                    rows: g_rows,
                    cols: g_cols,
                },
                WeightMatrix::Q4KDirect {
                    raw_u32: u_raw,
                    rows: u_rows,
                    cols: u_cols,
                },
            ) = (gate, up)
            && *g_rows == *u_rows
            && *g_cols == h
            && *u_cols == h
            && dubu_kernels::kernels::hiprtc::try_gemv_q4k_direct_q8_1_gate_up_swiglu_sums_sdot4(
                dev,
                g_raw,
                u_raw,
                x_q8_qs,
                x_q8_scales,
                x_q8_sums,
                out,
                *g_rows,
                h,
            )
        {
            return true;
        }
    }
    if dev.profile.backend_name == "cuda"
        && dev.supports_native_dp4a
        && dev.supports_f16
        && h >= 256
        && h.is_multiple_of(256)
        && x_q8_qs.len.is_multiple_of(4)
    {
        match (gate, up) {
            (
                WeightMatrix::Q4KDirect {
                    raw_u32: g_raw,
                    rows: g_rows,
                    cols: g_cols,
                },
                WeightMatrix::Q4KDirect {
                    raw_u32: u_raw,
                    rows: u_rows,
                    cols: u_cols,
                },
            ) if *g_rows == *u_rows
                && *g_cols == h
                && *u_cols == h
                && dubu_kernels::kernels::cuda::try_gemv_q4k_direct_q8_1_gate_up_act_b1_cuda(
                    dev,
                    g_raw,
                    u_raw,
                    x_q8_qs,
                    x_q8_scales,
                    x_q8_sums,
                    out,
                    *g_rows,
                    h,
                    dubu_kernels::kernels::cuda::CudaFusedAct::SwiGlu,
                ) =>
            {
                return true;
            }
            (
                WeightMatrix::Q4KSoA {
                    qs: g_qs,
                    scales_mins: g_sm,
                    rows: g_rows,
                    cols: g_cols,
                },
                WeightMatrix::Q4KSoA {
                    qs: u_qs,
                    scales_mins: u_sm,
                    rows: u_rows,
                    cols: u_cols,
                },
            ) if *g_rows == *u_rows
                && *g_cols == h
                && *u_cols == h
                && dubu_kernels::kernels::cuda::try_gemv_q4k_soa_q8_1_gate_up_act_b1_cuda(
                    dev,
                    g_qs,
                    g_sm,
                    u_qs,
                    u_sm,
                    x_q8_qs,
                    x_q8_scales,
                    out,
                    *g_rows,
                    h,
                    dubu_kernels::kernels::cuda::CudaFusedAct::SwiGlu,
                ) =>
            {
                return true;
            }
            (
                WeightMatrix::Q6KSoA {
                    ql: g_ql,
                    qh: g_qh,
                    scales: g_sc,
                    rows: g_rows,
                    cols: g_cols,
                },
                WeightMatrix::Q6KSoA {
                    ql: u_ql,
                    qh: u_qh,
                    scales: u_sc,
                    rows: u_rows,
                    cols: u_cols,
                },
            ) if *g_rows == *u_rows
                && *g_cols == h
                && *u_cols == h
                && dubu_kernels::kernels::cuda::try_gemv_q6k_soa_q8_1_gate_up_act_b1_cuda(
                    dev,
                    g_ql,
                    g_qh,
                    g_sc,
                    u_ql,
                    u_qh,
                    u_sc,
                    x_q8_qs,
                    x_q8_scales,
                    out,
                    *g_rows,
                    h,
                    dubu_kernels::kernels::cuda::CudaFusedAct::SwiGlu,
                ) =>
            {
                return true;
            }
            _ => {}
        }
    }
    let _ = (dev, gate, up, x_q8_qs, x_q8_scales, x_q8_sums, out, h);
    false
}

#[allow(clippy::too_many_arguments)]
pub(super) fn try_fused_qkv_proj_q8_1(
    dev: &Device,
    q_proj: &WeightMatrix,
    k_proj: &WeightMatrix,
    v_proj: &WeightMatrix,
    x_q8_qs: &GpuBuffer,
    x_q8_scales: &GpuBuffer,
    x_q8_sums: &GpuBuffer,
    q_out: &GpuBuffer,
    k_out: &GpuBuffer,
    v_out: &GpuBuffer,
    cols: usize,
) -> bool {
    #[cfg(all(feature = "hip", target_os = "linux"))]
    {
        if dev.supports_native_dp4a
            && dev.supports_f16
            && cols >= 256
            && cols.is_multiple_of(256)
            && x_q8_qs.len.is_multiple_of(4)
            && x_q8_sums.len >= cols / 32
            && let (
                WeightMatrix::Q4KDirect {
                    raw_u32: q_raw,
                    rows: q_rows,
                    cols: q_cols,
                },
                WeightMatrix::Q4KDirect {
                    raw_u32: k_raw,
                    rows: k_rows,
                    cols: k_cols,
                },
                WeightMatrix::Q4KDirect {
                    raw_u32: v_raw,
                    rows: v_rows,
                    cols: v_cols,
                },
            ) = (q_proj, k_proj, v_proj)
            && *q_cols == cols
            && *k_cols == cols
            && *v_cols == cols
            && dubu_kernels::kernels::hiprtc::try_gemv_q4k_direct_q8_1_qkv_sums_sdot4(
                dev,
                q_raw,
                k_raw,
                v_raw,
                x_q8_qs,
                x_q8_scales,
                x_q8_sums,
                q_out,
                k_out,
                v_out,
                *q_rows,
                *k_rows,
                *v_rows,
                cols,
            )
        {
            return true;
        }
    }
    let _ = (
        dev,
        q_proj,
        k_proj,
        v_proj,
        x_q8_qs,
        x_q8_scales,
        x_q8_sums,
        q_out,
        k_out,
        v_out,
        cols,
    );
    false
}

pub(super) fn try_fused_dense_gate_up_swiglu(
    dev: &Device,
    gate: &WeightMatrix,
    up: &WeightMatrix,
    normed: &GpuBuffer,
    out: &GpuBuffer,
    batch: usize,
    h: usize,
) -> bool {
    if dev.supports_f16
        && batch == 1
        && let (
            WeightMatrix::Q4KSoA {
                qs: g_qs,
                scales_mins: g_sm,
                rows: g_rows,
                cols: g_cols,
            },
            WeightMatrix::Q4KSoA {
                qs: u_qs,
                scales_mins: u_sm,
                rows: u_rows,
                cols: u_cols,
            },
        ) = (gate, up)
        && *g_rows == *u_rows
        && *g_cols == h
        && *u_cols == h
        && h >= 256
        && h.is_multiple_of(256)
        && g_qs.len.is_multiple_of(4)
        && u_qs.len.is_multiple_of(4)
        && normed.len.is_multiple_of(4)
    {
        if dev.profile.backend_name == "metal-native" {
            let blocks = (*g_rows) * (h / 256);
            let compact = g_sm.len == blocks * 5 && u_sm.len == blocks * 5;
            if dubu_kernels::kernels::metal::try_gemv_q4k_gate_up_act_metal(
                dev,
                g_qs,
                g_sm,
                u_qs,
                u_sm,
                normed,
                out,
                *g_rows,
                h,
                compact,
                dubu_kernels::kernels::metal::MetalMlpAct::SwiGlu,
            ) {
                return true;
            }
        }
        gemv::gemv_q4k_soa_gate_up_swiglu(
            dev, g_qs, g_sm, u_qs, u_sm, normed, out, *g_rows, h, batch,
        );
        return true;
    }
    if dev.profile.backend_name == "metal-native"
        && batch >= 8
        && let (
            WeightMatrix::Q4KSoA {
                qs: g_qs,
                scales_mins: g_sm,
                rows: g_rows,
                cols: g_cols,
            },
            WeightMatrix::Q4KSoA {
                qs: u_qs,
                scales_mins: u_sm,
                rows: u_rows,
                cols: u_cols,
            },
        ) = (gate, up)
        && *g_rows == *u_rows
        && *g_cols == h
        && *u_cols == h
        && {
            static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
            *ON.get_or_init(|| {
                !matches!(
                    std::env::var("DUBU_METAL_FUSED_GU")
                        .ok()
                        .as_deref()
                        .map(str::trim),
                    Some("0") | Some("off") | Some("false")
                )
            })
        }
    {
        return gemm::try_gemm_q4k_soa_gate_up_swiglu_metal(
            dev, g_qs, g_sm, u_qs, u_sm, normed, out, batch, *g_rows, h,
        );
    }
    false
}

#[allow(clippy::too_many_arguments)]
pub(super) fn try_fused_qk_proj(
    dev: &Device,
    q_proj: &WeightMatrix,
    k_proj: &WeightMatrix,
    x: &GpuBuffer,
    q_out: &GpuBuffer,
    k_out: &GpuBuffer,
    batch: usize,
    cols: usize,
) -> bool {
    if batch == 1
        && cols >= 256
        && cols.is_multiple_of(256)
        && x.len.is_multiple_of(4)
        && let (
            WeightMatrix::Q4KSoA {
                qs: q_qs,
                scales_mins: q_sm,
                rows: q_rows,
                cols: q_cols,
            },
            WeightMatrix::Q4KSoA {
                qs: k_qs,
                scales_mins: k_sm,
                rows: k_rows,
                cols: k_cols,
            },
        ) = (q_proj, k_proj)
        && *q_cols == cols
        && *k_cols == cols
        && q_qs.len.is_multiple_of(4)
        && k_qs.len.is_multiple_of(4)
    {
        gemv::gemv_q4k_soa_dual(
            dev, q_qs, q_sm, *q_rows, k_qs, k_sm, *k_rows, x, q_out, k_out, cols, batch,
        );
        return true;
    }
    false
}

#[allow(clippy::too_many_arguments)]
pub(super) fn tp_allreduce_residual_and_optional_norm(
    dev: &Device,
    tp_dist: Option<&DistContext>,
    delta: &GpuBuffer,
    next_norm: Option<&GpuBuffer>,
    scratch: &mut ExecutionScratch,
    batch: usize,
    h: usize,
    eps: f32,
) -> Result<()> {
    let len = batch * h;
    if let Some(d) = tp_dist {
        if let Some(rx_buf) =
            crate::models::arch::dist_exchange_gpu_bf16_peer(dev, &*d.comm, delta, scratch, len)?
        {
            if let Some(nw) = next_norm {
                norm::fused_add_comm_bf16_rms_norm(
                    dev,
                    &scratch.residual,
                    delta,
                    &rx_buf,
                    nw,
                    &scratch.normed,
                    batch,
                    h,
                    eps,
                );
            } else {
                quant::add_residual_comm_bf16_u32(dev, &scratch.residual, delta, &rx_buf, len);
            }
            return Ok(());
        }
        crate::models::arch::dist_tp_allreduce_gpu_inplace(dev, &*d.comm, delta, scratch, len)?;
    }
    if let Some(nw) = next_norm {
        norm::fused_add_rms_norm(
            dev,
            &scratch.residual,
            delta,
            nw,
            &scratch.normed,
            batch,
            h,
            eps,
        );
    } else {
        add_residual(dev, &scratch.residual, delta, len);
    }
    Ok(())
}

#[cube(launch_unchecked)]
pub(super) fn add_bias_rows_kernel(buf: &mut [f32], bias: &[f32], cols: u32, batch: u32) {
    let idx = ABSOLUTE_POS as usize;
    let cols_u = cols as usize;
    let total = (batch as usize) * cols_u;
    if idx < total {
        buf[idx] = buf[idx] + bias[idx % cols_u];
    }
}

#[cube(launch_unchecked)]
pub(super) fn add_residual_kernel(dst: &mut [f32], src: &[f32], len: u32) {
    let idx = ABSOLUTE_POS as usize;
    if idx < (len as usize) {
        dst[idx] = dst[idx] + src[idx];
    }
}

#[cube(launch_unchecked)]
pub(super) fn slice_last_row_kernel(src: &[f32], dst: &mut [f32], last_row: u32, cols: u32) {
    let idx = ABSOLUTE_POS as usize;
    let cols_u = cols as usize;
    if idx < cols_u {
        dst[idx] = src[(last_row as usize) * cols_u + idx];
    }
}

#[cube(launch_unchecked)]
pub(super) fn mean_pool_rows_kernel(src: &[f32], dst: &mut [f32], batch: u32, cols: u32) {
    let col = ABSOLUTE_POS as usize;
    let cols_u = cols as usize;
    let batch_u = batch as usize;
    if col < cols_u {
        let mut sum = 0.0f32;
        for b in 0..batch_u {
            sum += src[b * cols_u + col];
        }
        dst[col] = sum / f32::cast_from(batch);
    }
}

pub(super) fn add_bias_rows(
    dev: &Device,
    buf: &GpuBuffer,
    bias: &GpuBuffer,
    batch: usize,
    cols: usize,
) {
    let total = batch * cols;
    let cubes = (total as u32).div_ceil(256);
    unsafe {
        add_bias_rows_kernel::launch_unchecked(
            &dev.client,
            CubeCount::Static(cubes, 1, 1),
            CubeDim::new_1d(256),
            buf.as_arg(),
            bias.as_arg(),
            cols as u32,
            batch as u32,
        );
    }
    dev.record_launch();
}

pub(super) fn add_residual(dev: &Device, dst: &GpuBuffer, src: &GpuBuffer, len: usize) {
    let cubes = (len as u32).div_ceil(256);
    unsafe {
        add_residual_kernel::launch_unchecked(
            &dev.client,
            CubeCount::Static(cubes, 1, 1),
            CubeDim::new_1d(256),
            dst.as_arg(),
            src.as_arg(),
            len as u32,
        );
    }
    dev.record_launch();
}
