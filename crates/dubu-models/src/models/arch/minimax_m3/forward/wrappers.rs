use super::super::*;
use super::gpu_forward_minimax_m3_core;
use crate::models::config::{ModelConfig, Result};
use crate::models::dist::DistContext;
use crate::models::scope::ScopedRunControl;
use crate::models::scratch::{ExecutionScratch, WeightMatrix};
use dubu_dist::dist::CommBackend;
use dubu_kernels::kernels::{Device, GpuBuffer};
use dubu_kv::kv::{PagedKvCache, SequenceKv};

pub fn exchange_mm_comm_peer_bf16(
    dev: &Device,
    comm: &dyn CommBackend,
    scratch: &mut ExecutionScratch,
    len: usize,
) -> Result<bool> {
    crate::models::arch::dist_ops::dist_exchange_gpu_bf16_peer_into(
        dev,
        comm,
        &scratch.mm_comm_buf,
        &scratch.mm_comm_bf16_tx,
        &scratch.mm_comm_bf16_rx,
        &mut scratch.mm_comm_bf16_tx_host,
        len,
    )
}
pub fn all_reduce_mm_comm_inplace(
    dev: &Device,
    comm: &dyn CommBackend,
    scratch: &mut ExecutionScratch,
    len: usize,
) -> Result<Option<GpuBuffer>> {
    let mm_buf = scratch.mm_comm_buf.clone();
    crate::models::arch::dist_tp_allreduce_gpu_inplace(dev, comm, &mm_buf, scratch, len)?;
    Ok(None)
}
#[allow(clippy::too_many_arguments)]
pub fn gpu_forward_minimax_m3_into_scratch(
    dev: &Device,
    cfg: &ModelConfig,
    weights: &MiniMaxM3Weights,
    token_embd: &WeightMatrix,
    output_norm: &GpuBuffer,
    output_head: &WeightMatrix,
    tokens: &[u32],
    kv: &mut PagedKvCache,
    seq: &mut SequenceKv,
    start_pos: usize,
    scratch: &mut ExecutionScratch,
    dist: Option<&DistContext>,
    profile: Option<&mut MiniMaxM3DecodeProfile>,
) -> Result<()> {
    gpu_forward_minimax_m3_into_scratch_npu(
        dev,
        cfg,
        weights,
        token_embd,
        output_norm,
        output_head,
        tokens,
        kv,
        seq,
        start_pos,
        scratch,
        dist,
        profile,
        None,
    )
}
#[allow(clippy::too_many_arguments)]
pub fn gpu_forward_minimax_m3_into_scratch_npu(
    dev: &Device,
    cfg: &ModelConfig,
    weights: &MiniMaxM3Weights,
    token_embd: &WeightMatrix,
    output_norm: &GpuBuffer,
    output_head: &WeightMatrix,
    tokens: &[u32],
    kv: &mut PagedKvCache,
    seq: &mut SequenceKv,
    start_pos: usize,
    scratch: &mut ExecutionScratch,
    dist: Option<&DistContext>,
    profile: Option<&mut MiniMaxM3DecodeProfile>,
    npu: Option<&dubu_npu::npu::NpuSession>,
) -> Result<()> {
    gpu_forward_minimax_m3_core(
        dev,
        cfg,
        weights,
        token_embd,
        output_norm,
        output_head,
        tokens,
        kv,
        seq,
        start_pos,
        scratch,
        dist,
        profile,
        None,
        0,
        false,
        npu,
    )
}
#[allow(clippy::too_many_arguments)]
pub fn gpu_forward_minimax_m3_verify_last_k_into_scratch(
    dev: &Device,
    cfg: &ModelConfig,
    weights: &MiniMaxM3Weights,
    token_embd: &WeightMatrix,
    output_norm: &GpuBuffer,
    output_head: &WeightMatrix,
    tokens: &[u32],
    kv: &mut PagedKvCache,
    seq: &mut SequenceKv,
    start_pos: usize,
    scratch: &mut ExecutionScratch,
    dist: Option<&DistContext>,
    verify_k: usize,
) -> Result<()> {
    gpu_forward_minimax_m3_verify_last_k_into_scratch_npu(
        dev,
        cfg,
        weights,
        token_embd,
        output_norm,
        output_head,
        tokens,
        kv,
        seq,
        start_pos,
        scratch,
        dist,
        verify_k,
        None,
    )
}
#[allow(clippy::too_many_arguments)]
pub fn gpu_forward_minimax_m3_verify_last_k_into_scratch_npu(
    dev: &Device,
    cfg: &ModelConfig,
    weights: &MiniMaxM3Weights,
    token_embd: &WeightMatrix,
    output_norm: &GpuBuffer,
    output_head: &WeightMatrix,
    tokens: &[u32],
    kv: &mut PagedKvCache,
    seq: &mut SequenceKv,
    start_pos: usize,
    scratch: &mut ExecutionScratch,
    dist: Option<&DistContext>,
    verify_k: usize,
    npu: Option<&dubu_npu::npu::NpuSession>,
) -> Result<()> {
    gpu_forward_minimax_m3_core(
        dev,
        cfg,
        weights,
        token_embd,
        output_norm,
        output_head,
        tokens,
        kv,
        seq,
        start_pos,
        scratch,
        dist,
        None,
        None,
        verify_k,
        false,
        npu,
    )
}
#[allow(clippy::too_many_arguments)]
pub fn gpu_forward_minimax_m3_draft_into_scratch(
    dev: &Device,
    cfg: &ModelConfig,
    weights: &MiniMaxM3Weights,
    token_embd: &WeightMatrix,
    output_norm: &GpuBuffer,
    output_head: &WeightMatrix,
    tokens: &[u32],
    kv: &mut PagedKvCache,
    seq: &mut SequenceKv,
    start_pos: usize,
    scratch: &mut ExecutionScratch,
    dist: Option<&DistContext>,
) -> Result<()> {
    gpu_forward_minimax_m3_core(
        dev,
        cfg,
        weights,
        token_embd,
        output_norm,
        output_head,
        tokens,
        kv,
        seq,
        start_pos,
        scratch,
        dist,
        None,
        None,
        0,
        true,
        None,
    )
}
#[allow(clippy::too_many_arguments)]
pub fn gpu_forward_minimax_m3_scoped(
    dev: &Device,
    cfg: &ModelConfig,
    weights: &MiniMaxM3Weights,
    token_embd: &WeightMatrix,
    output_norm: &GpuBuffer,
    output_head: &WeightMatrix,
    tokens: &[u32],
    kv: &mut PagedKvCache,
    seq: &mut SequenceKv,
    start_pos: usize,
    scratch: &mut ExecutionScratch,
    dist: Option<&DistContext>,
    scoped: &mut ScopedRunControl<'_>,
) -> Result<()> {
    gpu_forward_minimax_m3_scoped_npu(
        dev,
        cfg,
        weights,
        token_embd,
        output_norm,
        output_head,
        tokens,
        kv,
        seq,
        start_pos,
        scratch,
        dist,
        scoped,
        None,
    )
}
#[allow(clippy::too_many_arguments)]
pub fn gpu_forward_minimax_m3_scoped_npu(
    dev: &Device,
    cfg: &ModelConfig,
    weights: &MiniMaxM3Weights,
    token_embd: &WeightMatrix,
    output_norm: &GpuBuffer,
    output_head: &WeightMatrix,
    tokens: &[u32],
    kv: &mut PagedKvCache,
    seq: &mut SequenceKv,
    start_pos: usize,
    scratch: &mut ExecutionScratch,
    dist: Option<&DistContext>,
    scoped: &mut ScopedRunControl<'_>,
    npu: Option<&dubu_npu::npu::NpuSession>,
) -> Result<()> {
    gpu_forward_minimax_m3_core(
        dev,
        cfg,
        weights,
        token_embd,
        output_norm,
        output_head,
        tokens,
        kv,
        seq,
        start_pos,
        scratch,
        dist,
        None,
        Some(scoped),
        0,
        false,
        npu,
    )
}
pub fn try_fused_q8_0_gate_up_swiglu_oai_b1(
    dev: &Device,
    gate: &WeightMatrix,
    up: &WeightMatrix,
    x: &GpuBuffer,
    out: &GpuBuffer,
    batch: usize,
    alpha: f32,
    limit: f32,
) -> bool {
    if batch != 1 || !dev.supports_f16 || !x.len.is_multiple_of(4) {
        return false;
    }
    if let (
        WeightMatrix::Q8_0SoA {
            qs: g_qs,
            scales: g_sc,
            rows: gr,
            cols: gc,
            qs_row_stride_u32: g_qs_stride,
            scales_per_row_u32: g_sc_stride,
        },
        WeightMatrix::Q8_0SoA {
            qs: u_qs,
            scales: u_sc,
            rows: ur,
            cols: uc,
            qs_row_stride_u32: u_qs_stride,
            scales_per_row_u32: u_sc_stride,
        },
    ) = (gate, up)
        && gr == ur
        && gc == uc
        && g_qs_stride == u_qs_stride
        && g_sc_stride == u_sc_stride
        && gc.is_multiple_of(32)
        && g_qs.len.is_multiple_of(4)
        && u_qs.len.is_multiple_of(4)
        && g_qs_stride.is_multiple_of(4)
    {
        dubu_kernels::kernels::gemv::gemv_q8_0_soa_gate_up_swiglu_oai_b1(
            dev,
            g_qs,
            g_sc,
            u_qs,
            u_sc,
            x,
            out,
            *gr,
            *gc,
            *g_qs_stride,
            *g_sc_stride,
            alpha,
            limit,
        );
        return true;
    }
    false
}
#[allow(clippy::too_many_arguments)]
pub fn gpu_forward_minimax_m3(
    dev: &Device,
    cfg: &ModelConfig,
    weights: &MiniMaxM3Weights,
    token_embd: &WeightMatrix,
    output_norm: &GpuBuffer,
    output_head: &WeightMatrix,
    tokens: &[u32],
    kv: &mut PagedKvCache,
    seq: &mut SequenceKv,
    start_pos: usize,
    scratch: &mut ExecutionScratch,
) -> Result<Vec<f32>> {
    gpu_forward_minimax_m3_into_scratch(
        dev,
        cfg,
        weights,
        token_embd,
        output_norm,
        output_head,
        tokens,
        kv,
        seq,
        start_pos,
        scratch,
        None,
        None,
    )?;
    Ok(dev.read_f32(&scratch.logits)?[..cfg.vocab_size].to_vec())
}
