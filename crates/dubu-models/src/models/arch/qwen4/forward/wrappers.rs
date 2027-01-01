use super::super::*;
use super::gpu_forward_qwen4_core;
use crate::models::config::{ModelConfig, Result};
use crate::models::dist::DistContext;
use crate::models::lora::LoraRuntimeContext;
use crate::models::scope::ScopedRunControl;
use crate::models::scratch::{ExecutionScratch, WeightMatrix};
use dubu_kernels::kernels::Device;
use dubu_kv::kv::{PagedKvCache, SequenceKv};

/// Zero-allocation Qwen 4 GPU forward writing final logits directly into `scratch.logits`.
#[allow(clippy::too_many_arguments)]
pub fn gpu_forward_qwen4_into_scratch(
    dev: &Device,
    cfg: &ModelConfig,
    weights: &Qwen4Weights,
    token_embd: &WeightMatrix,
    lm_head: &WeightMatrix,
    tokens: &[u32],
    kv: &mut PagedKvCache,
    seq: &mut SequenceKv,
    start_pos: usize,
    scratch: &mut ExecutionScratch,
    profile: Option<&mut Qwen4DecodeProfile>,
) -> Result<()> {
    gpu_forward_qwen4_into_scratch_dist(
        dev, cfg, weights, token_embd, lm_head, tokens, kv, seq, start_pos, scratch, profile, None,
    )
}
#[allow(clippy::too_many_arguments)]
pub fn gpu_forward_qwen4_into_scratch_dist(
    dev: &Device,
    cfg: &ModelConfig,
    weights: &Qwen4Weights,
    token_embd: &WeightMatrix,
    lm_head: &WeightMatrix,
    tokens: &[u32],
    kv: &mut PagedKvCache,
    seq: &mut SequenceKv,
    start_pos: usize,
    scratch: &mut ExecutionScratch,
    profile: Option<&mut Qwen4DecodeProfile>,
    dist: Option<&DistContext>,
) -> Result<()> {
    gpu_forward_qwen4_core(
        dev,
        cfg,
        weights,
        token_embd,
        lm_head,
        tokens,
        kv,
        &mut [seq],
        start_pos,
        scratch,
        1,
        profile,
        None,
        None,
        None,
        None,
        false,
        dist,
        None,
    )
}
/// Zero-VRAM `2.25 bpw` + reduced-topK self-draft Qwen 4 forward for speculative decoding.
#[allow(clippy::too_many_arguments)]
pub fn gpu_forward_qwen4_draft_into_scratch(
    dev: &Device,
    cfg: &ModelConfig,
    weights: &Qwen4Weights,
    token_embd: &WeightMatrix,
    lm_head: &WeightMatrix,
    tokens: &[u32],
    kv: &mut PagedKvCache,
    seq: &mut SequenceKv,
    start_pos: usize,
    scratch: &mut ExecutionScratch,
) -> Result<()> {
    gpu_forward_qwen4_core(
        dev,
        cfg,
        weights,
        token_embd,
        lm_head,
        tokens,
        kv,
        &mut [seq],
        start_pos,
        scratch,
        1,
        None,
        None,
        None,
        None,
        None,
        true,
        None,
        None,
    )
}
/// Zero-allocation Qwen 4 GPU forward with optional runtime LoRA adapter(s).
#[allow(clippy::too_many_arguments)]
pub fn gpu_forward_qwen4_into_scratch_with_lora(
    dev: &Device,
    cfg: &ModelConfig,
    weights: &Qwen4Weights,
    token_embd: &WeightMatrix,
    lm_head: &WeightMatrix,
    tokens: &[u32],
    kv: &mut PagedKvCache,
    seq: &mut SequenceKv,
    start_pos: usize,
    scratch: &mut ExecutionScratch,
    profile: Option<&mut Qwen4DecodeProfile>,
    lora: Option<LoraRuntimeContext<'_>>,
) -> Result<()> {
    gpu_forward_qwen4_into_scratch_with_lora_dist(
        dev, cfg, weights, token_embd, lm_head, tokens, kv, seq, start_pos, scratch, profile, lora,
        None,
    )
}
#[allow(clippy::too_many_arguments)]
pub fn gpu_forward_qwen4_into_scratch_with_lora_dist(
    dev: &Device,
    cfg: &ModelConfig,
    weights: &Qwen4Weights,
    token_embd: &WeightMatrix,
    lm_head: &WeightMatrix,
    tokens: &[u32],
    kv: &mut PagedKvCache,
    seq: &mut SequenceKv,
    start_pos: usize,
    scratch: &mut ExecutionScratch,
    profile: Option<&mut Qwen4DecodeProfile>,
    lora: Option<LoraRuntimeContext<'_>>,
    dist: Option<&DistContext>,
) -> Result<()> {
    gpu_forward_qwen4_into_scratch_with_lora_dist_npu(
        dev, cfg, weights, token_embd, lm_head, tokens, kv, seq, start_pos, scratch, profile, lora,
        dist, None,
    )
}
#[allow(clippy::too_many_arguments)]
pub fn gpu_forward_qwen4_into_scratch_with_lora_dist_npu(
    dev: &Device,
    cfg: &ModelConfig,
    weights: &Qwen4Weights,
    token_embd: &WeightMatrix,
    lm_head: &WeightMatrix,
    tokens: &[u32],
    kv: &mut PagedKvCache,
    seq: &mut SequenceKv,
    start_pos: usize,
    scratch: &mut ExecutionScratch,
    profile: Option<&mut Qwen4DecodeProfile>,
    lora: Option<LoraRuntimeContext<'_>>,
    dist: Option<&DistContext>,
    npu: Option<&dubu_npu::npu::NpuSession>,
) -> Result<()> {
    gpu_forward_qwen4_core(
        dev,
        cfg,
        weights,
        token_embd,
        lm_head,
        tokens,
        kv,
        &mut [seq],
        start_pos,
        scratch,
        1,
        profile,
        None,
        lora,
        None,
        None,
        false,
        dist,
        npu,
    )
}
#[allow(clippy::too_many_arguments)]
pub fn gpu_forward_qwen4_scoped(
    dev: &Device,
    cfg: &ModelConfig,
    weights: &Qwen4Weights,
    token_embd: &WeightMatrix,
    lm_head: &WeightMatrix,
    tokens: &[u32],
    kv: &mut PagedKvCache,
    seq: &mut SequenceKv,
    start_pos: usize,
    scratch: &mut ExecutionScratch,
    scoped: &mut ScopedRunControl<'_>,
) -> Result<()> {
    gpu_forward_qwen4_scoped_dist(
        dev, cfg, weights, token_embd, lm_head, tokens, kv, seq, start_pos, scratch, scoped, None,
    )
}
#[allow(clippy::too_many_arguments)]
pub fn gpu_forward_qwen4_scoped_dist(
    dev: &Device,
    cfg: &ModelConfig,
    weights: &Qwen4Weights,
    token_embd: &WeightMatrix,
    lm_head: &WeightMatrix,
    tokens: &[u32],
    kv: &mut PagedKvCache,
    seq: &mut SequenceKv,
    start_pos: usize,
    scratch: &mut ExecutionScratch,
    scoped: &mut ScopedRunControl<'_>,
    dist: Option<&DistContext>,
) -> Result<()> {
    gpu_forward_qwen4_scoped_dist_npu(
        dev, cfg, weights, token_embd, lm_head, tokens, kv, seq, start_pos, scratch, scoped, dist,
        None,
    )
}
#[allow(clippy::too_many_arguments)]
pub fn gpu_forward_qwen4_scoped_dist_npu(
    dev: &Device,
    cfg: &ModelConfig,
    weights: &Qwen4Weights,
    token_embd: &WeightMatrix,
    lm_head: &WeightMatrix,
    tokens: &[u32],
    kv: &mut PagedKvCache,
    seq: &mut SequenceKv,
    start_pos: usize,
    scratch: &mut ExecutionScratch,
    scoped: &mut ScopedRunControl<'_>,
    dist: Option<&DistContext>,
    npu: Option<&dubu_npu::npu::NpuSession>,
) -> Result<()> {
    gpu_forward_qwen4_scoped_dist_lora_npu(
        dev, cfg, weights, token_embd, lm_head, tokens, kv, seq, start_pos, scratch, scoped, None,
        dist, npu,
    )
}
#[allow(clippy::too_many_arguments)]
pub fn gpu_forward_qwen4_scoped_dist_lora_npu(
    dev: &Device,
    cfg: &ModelConfig,
    weights: &Qwen4Weights,
    token_embd: &WeightMatrix,
    lm_head: &WeightMatrix,
    tokens: &[u32],
    kv: &mut PagedKvCache,
    seq: &mut SequenceKv,
    start_pos: usize,
    scratch: &mut ExecutionScratch,
    scoped: &mut ScopedRunControl<'_>,
    lora: Option<LoraRuntimeContext<'_>>,
    dist: Option<&DistContext>,
    npu: Option<&dubu_npu::npu::NpuSession>,
) -> Result<()> {
    gpu_forward_qwen4_core(
        dev,
        cfg,
        weights,
        token_embd,
        lm_head,
        tokens,
        kv,
        &mut [seq],
        start_pos,
        scratch,
        1,
        None,
        Some(scoped),
        lora,
        None,
        None,
        false,
        dist,
        npu,
    )
}
/// Forward Qwen 4 returning `(logits_vec, last_hc_stream_state_vec)` for MTP & parity tests.
#[allow(clippy::too_many_arguments)]
pub fn gpu_forward_qwen4(
    dev: &Device,
    cfg: &ModelConfig,
    weights: &Qwen4Weights,
    token_embd: &WeightMatrix,
    lm_head: &WeightMatrix,
    tokens: &[u32],
    kv: &mut PagedKvCache,
    seq: &mut SequenceKv,
    start_pos: usize,
    scratch: &mut ExecutionScratch,
) -> Result<(Vec<f32>, Vec<f32>)> {
    gpu_forward_qwen4_into_scratch(
        dev, cfg, weights, token_embd, lm_head, tokens, kv, seq, start_pos, scratch, None,
    )?;
    let logits = dev.read_f32(&scratch.logits)?;
    let hc_dim = cfg.frontier.qwen4.hc_mult.max(1) * cfg.hidden_size;
    let last_streams = if cfg.frontier.qwen4.has_mtp {
        let raw = dev.read_f32(&scratch.residual)?;
        raw[..hc_dim].to_vec()
    } else {
        Vec::new()
    };
    Ok((logits, last_streams))
}
