use super::*;

use crate::models::config::{ModelConfig, Result};
use crate::models::dist::DistContext;
use crate::models::scope::ScopedRunControl;
use crate::models::scratch::{ExecutionScratch, WeightMatrix};
use dubu_kernels::kernels::{Device, GpuBuffer};
use dubu_kv::kv::{PagedKvCache, SequenceKv};

mod core;
mod mhc;

pub(super) use core::gpu_forward_deepseek41_core;

pub fn gpu_forward_deepseek41(
    dev: &Device,
    cfg: &ModelConfig,
    weights: &DeepSeekV41Weights,
    token_embd: &WeightMatrix,
    output_norm: &GpuBuffer,
    output_head: &WeightMatrix,
    tokens: &[u32],
    kv: &mut PagedKvCache,
    seq: &mut SequenceKv,
    start_pos: usize,
    scratch: &mut ExecutionScratch,
) -> Result<Vec<f32>> {
    gpu_forward_deepseek41_dist(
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
    )
}

#[allow(clippy::too_many_arguments)]
pub fn gpu_forward_deepseek41_dist(
    dev: &Device,
    cfg: &ModelConfig,
    weights: &DeepSeekV41Weights,
    token_embd: &WeightMatrix,
    output_norm: &GpuBuffer,
    output_head: &WeightMatrix,
    tokens: &[u32],
    kv: &mut PagedKvCache,
    seq: &mut SequenceKv,
    start_pos: usize,
    scratch: &mut ExecutionScratch,
    dist: Option<&DistContext>,
) -> Result<Vec<f32>> {
    gpu_forward_deepseek41_into_scratch_dist(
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
    )?;
    Ok(dev.read_f32(&scratch.logits)?[..cfg.vocab_size].to_vec())
}

#[allow(clippy::too_many_arguments)]
pub fn gpu_forward_deepseek41_verify_last_k_into_scratch_dist(
    dev: &Device,
    cfg: &ModelConfig,
    weights: &DeepSeekV41Weights,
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
    gpu_forward_deepseek41_core(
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
        verify_k,
        None,
    )
}

#[allow(clippy::too_many_arguments)]
pub fn gpu_forward_deepseek41_into_scratch_dist_npu(
    dev: &Device,
    cfg: &ModelConfig,
    weights: &DeepSeekV41Weights,
    token_embd: &WeightMatrix,
    output_norm: &GpuBuffer,
    output_head: &WeightMatrix,
    tokens: &[u32],
    kv: &mut PagedKvCache,
    seq: &mut SequenceKv,
    start_pos: usize,
    scratch: &mut ExecutionScratch,
    dist: Option<&DistContext>,
    npu: Option<&dubu_npu::npu::NpuSession>,
) -> Result<()> {
    gpu_forward_deepseek41_core(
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
        1,
        npu,
    )
}

#[allow(clippy::too_many_arguments)]
pub fn gpu_forward_deepseek41_into_scratch_dist(
    dev: &Device,
    cfg: &ModelConfig,
    weights: &DeepSeekV41Weights,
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
    gpu_forward_deepseek41_core(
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
        1,
        None,
    )
}

#[allow(clippy::too_many_arguments)]
pub fn gpu_forward_deepseek41_scoped(
    dev: &Device,
    cfg: &ModelConfig,
    weights: &DeepSeekV41Weights,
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
    gpu_forward_deepseek41_core(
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
        Some(scoped),
        1,
        None,
    )
}

#[allow(clippy::too_many_arguments)]
pub fn gpu_forward_deepseek41_scoped_npu(
    dev: &Device,
    cfg: &ModelConfig,
    weights: &DeepSeekV41Weights,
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
    gpu_forward_deepseek41_core(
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
        Some(scoped),
        1,
        npu,
    )
}
