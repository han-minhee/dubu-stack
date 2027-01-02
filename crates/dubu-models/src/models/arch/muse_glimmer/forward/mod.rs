use super::*;

use dubu_kernels::kernels::{Device, GpuBuffer};
use dubu_kv::kv::{PagedKvCache, SequenceKv};

use crate::models::config::{ModelConfig, Result};
use crate::models::dist::DistContext;
use crate::models::lora::LoraRuntimeContext;
use crate::models::scope::ScopedRunControl;
use crate::models::scratch::ExecutionScratch;

mod core;
mod hiprtc_b1;

use core::gpu_forward_muse_glimmer_core;

#[allow(clippy::too_many_arguments)]
pub fn gpu_forward_muse_glimmer_verify_last_k_into_scratch_dist(
    dev: &Device,
    cfg: &ModelConfig,
    weights: &MuseGlimmerWeights,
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
    gpu_forward_muse_glimmer_core(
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
        true,
        verify_k,
        None,
    )
}

#[allow(clippy::too_many_arguments)]
pub fn gpu_forward_muse_glimmer_into_scratch_dist(
    dev: &Device,
    cfg: &ModelConfig,
    weights: &MuseGlimmerWeights,
    token_embd: &WeightMatrix,
    output_norm: &GpuBuffer,
    output_head: &WeightMatrix,
    tokens: &[u32],
    kv: &mut PagedKvCache,
    seq: &mut SequenceKv,
    start_pos: usize,
    scratch: &mut ExecutionScratch,
    dist: Option<&DistContext>,
    compute_logits: bool,
) -> Result<()> {
    gpu_forward_muse_glimmer_core(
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
        compute_logits,
        1,
        None,
    )
}

#[allow(clippy::too_many_arguments)]
pub fn gpu_forward_muse_glimmer_into_scratch_with_lora_dist(
    dev: &Device,
    cfg: &ModelConfig,
    weights: &MuseGlimmerWeights,
    token_embd: &WeightMatrix,
    output_norm: &GpuBuffer,
    output_head: &WeightMatrix,
    tokens: &[u32],
    kv: &mut PagedKvCache,
    seq: &mut SequenceKv,
    start_pos: usize,
    scratch: &mut ExecutionScratch,
    dist: Option<&DistContext>,
    lora: Option<LoraRuntimeContext<'_>>,
    compute_logits: bool,
) -> Result<()> {
    gpu_forward_muse_glimmer_core(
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
        lora,
        compute_logits,
        1,
        None,
    )
}

#[allow(clippy::too_many_arguments)]
pub fn gpu_forward_muse_glimmer_into_scratch_with_lora_dist_npu(
    dev: &Device,
    cfg: &ModelConfig,
    weights: &MuseGlimmerWeights,
    token_embd: &WeightMatrix,
    output_norm: &GpuBuffer,
    output_head: &WeightMatrix,
    tokens: &[u32],
    kv: &mut PagedKvCache,
    seq: &mut SequenceKv,
    start_pos: usize,
    scratch: &mut ExecutionScratch,
    dist: Option<&DistContext>,
    lora: Option<LoraRuntimeContext<'_>>,
    compute_logits: bool,
    npu: Option<&dubu_npu::npu::NpuSession>,
) -> Result<()> {
    gpu_forward_muse_glimmer_core(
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
        lora,
        compute_logits,
        1,
        npu,
    )
}

#[allow(clippy::too_many_arguments)]
pub fn gpu_forward_muse_glimmer_scoped(
    dev: &Device,
    cfg: &ModelConfig,
    weights: &MuseGlimmerWeights,
    token_embd: &WeightMatrix,
    output_norm: &GpuBuffer,
    output_head: &WeightMatrix,
    tokens: &[u32],
    kv: &mut PagedKvCache,
    seq: &mut SequenceKv,
    start_pos: usize,
    scratch: &mut ExecutionScratch,
    dist: Option<&DistContext>,
    scoped: &mut ScopedRunControl,
) -> Result<()> {
    gpu_forward_muse_glimmer_scoped_with_lora(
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
pub fn gpu_forward_muse_glimmer_scoped_with_lora(
    dev: &Device,
    cfg: &ModelConfig,
    weights: &MuseGlimmerWeights,
    token_embd: &WeightMatrix,
    output_norm: &GpuBuffer,
    output_head: &WeightMatrix,
    tokens: &[u32],
    kv: &mut PagedKvCache,
    seq: &mut SequenceKv,
    start_pos: usize,
    scratch: &mut ExecutionScratch,
    dist: Option<&DistContext>,
    scoped: &mut ScopedRunControl,
    lora: Option<LoraRuntimeContext<'_>>,
) -> Result<()> {
    gpu_forward_muse_glimmer_core(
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
        lora,
        true,
        1,
        None,
    )
}

#[allow(clippy::too_many_arguments)]
pub fn gpu_forward_muse_glimmer_scoped_with_lora_npu(
    dev: &Device,
    cfg: &ModelConfig,
    weights: &MuseGlimmerWeights,
    token_embd: &WeightMatrix,
    output_norm: &GpuBuffer,
    output_head: &WeightMatrix,
    tokens: &[u32],
    kv: &mut PagedKvCache,
    seq: &mut SequenceKv,
    start_pos: usize,
    scratch: &mut ExecutionScratch,
    dist: Option<&DistContext>,
    scoped: &mut ScopedRunControl,
    lora: Option<LoraRuntimeContext<'_>>,
    npu: Option<&dubu_npu::npu::NpuSession>,
) -> Result<()> {
    gpu_forward_muse_glimmer_core(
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
        lora,
        true,
        1,
        npu,
    )
}
