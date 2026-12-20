#[allow(unused_imports)]
use super::*;

#[allow(unused_imports)]
use crate::config::{ModelConfig, Result};
#[allow(unused_imports)]
use crate::dist::DistContext;
#[allow(unused_imports)]
use crate::lora::{LoraAdapter, LoraDtype, LoraExecMode, LoraRegistry, LoraRuntimeContext};
#[allow(unused_imports)]
use crate::scope::{
    LayerOpBreakdown, LayerSpec, ScopedForwardOptions, ScopedForwardOutput, ScopedRunControl,
};
#[allow(unused_imports)]
use crate::scratch::{ExecutionScratch, WeightMatrix};
#[allow(unused_imports)]
use crate::weights::{FfnWeights, LoadOptions, ModelWeightsVariant, TransformerWeights};
#[allow(unused_imports)]
use cubecl::prelude::*;
#[allow(unused_imports)]
use dubu_dist::{CommBackend, ParallelMode};
#[allow(unused_imports)]
use dubu_kernels::{
    GpuBuffer, UmaDevice, activation, attention, gemv, norm, rope, sampling, uma_quant_kernels,
};
#[allow(unused_imports)]
use dubu_kv::{PagedKvCache, SequenceKv};
#[allow(unused_imports)]
use std::time::Instant;

pub(super) fn try_fused_dense_gate_up_swiglu(
    dev: &UmaDevice,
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
        gemv::gemv_q4k_soa_gate_up_swiglu(
            dev, g_qs, g_sm, u_qs, u_sm, normed, out, *g_rows, h, batch,
        );
        return true;
    }
    false
}

#[allow(clippy::too_many_arguments)]
pub(super) fn try_fused_qk_proj(
    dev: &UmaDevice,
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
    dev: &UmaDevice,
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
            crate::arch::dist_exchange_gpu_bf16_peer(dev, &*d.comm, delta, scratch, len)?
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
                uma_quant_kernels::add_residual_comm_bf16_u32(
                    dev,
                    &scratch.residual,
                    delta,
                    &rx_buf,
                    len,
                );
            }
            return Ok(());
        }
        crate::arch::dist_tp_allreduce_gpu_inplace(dev, &*d.comm, delta, scratch, len)?;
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
    dev: &UmaDevice,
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

pub(super) fn add_residual(dev: &UmaDevice, dst: &GpuBuffer, src: &GpuBuffer, len: usize) {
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
