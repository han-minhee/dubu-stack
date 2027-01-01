use super::*;

use crate::models::config::{ModelConfig, Result};
use crate::models::dist::DistContext;
use crate::models::scope::{ScopedForwardOptions, ScopedRunControl};
use crate::models::scratch::{ExecutionScratch, WeightMatrix};
use dubu_kernels::kernels::{Device, GpuBuffer};
use dubu_kv::kv::{PagedKvCache, SequenceKv};

#[derive(Debug, Clone, Default)]
pub struct Gemma4DecodeProfile {
    pub embed_and_ple_init_ms: f64,
    pub qkv_proj_ms: f64,
    pub rope_kv_ms: f64,
    pub flash_attn_ms: f64,
    pub o_proj_ms: f64,
    pub ffn_ms: f64,
    pub ple_layer_ms: f64,
    pub lm_head_ms: f64,
    pub total_ms: f64,
    pub kernel_launches: u64,
}

/// Synchronized per-operator GPU profile for Gemma 4 decoding (`batch=1`) or prefill (`batch>1`).
#[allow(clippy::too_many_arguments)]
pub fn gpu_profile_gemma4_batch(
    dev: &Device,
    cfg: &ModelConfig,
    weights: &Gemma4Weights,
    token_embd: &WeightMatrix,
    output_norm: &GpuBuffer,
    output_head: &WeightMatrix,
    tokens: &[u32],
    kv: &mut PagedKvCache,
    seq: &mut SequenceKv,
    start_pos: usize,
    scratch: &mut ExecutionScratch,
) -> Result<Gemma4DecodeProfile> {
    gpu_profile_gemma4_batch_dist(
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

/// Synchronized per-operator GPU profile for Gemma 4 with optional distributed TP context.
#[allow(clippy::too_many_arguments)]
pub fn gpu_profile_gemma4_batch_dist(
    dev: &Device,
    cfg: &ModelConfig,
    weights: &Gemma4Weights,
    token_embd: &WeightMatrix,
    output_norm: &GpuBuffer,
    output_head: &WeightMatrix,
    tokens: &[u32],
    kv: &mut PagedKvCache,
    seq: &mut SequenceKv,
    start_pos: usize,
    scratch: &mut ExecutionScratch,
    dist: Option<&DistContext>,
) -> Result<Gemma4DecodeProfile> {
    dev.reset_launch_count();
    let opts = ScopedForwardOptions {
        sync_profile: true,
        ..Default::default()
    };
    let mut sc = ScopedRunControl::new(&opts);
    forward::gpu_forward_gemma4_core(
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
        1,
        Some(&mut sc),
        None,
        None,
        dist,
        None,
    )?;
    let mut prof = Gemma4DecodeProfile {
        embed_and_ple_init_ms: sc.profile.embed_ms,
        lm_head_ms: sc.profile.lm_head_ms,
        total_ms: sc.profile.total_ms,
        kernel_launches: sc.profile.total_kernel_launches,
        ..Default::default()
    };
    for layer in &sc.profile.layers {
        prof.qkv_proj_ms += layer.attn_norm_qkv_ms;
        prof.rope_kv_ms += layer.rope_kv_ms;
        prof.flash_attn_ms += layer.attn_ms;
        prof.o_proj_ms += layer.o_proj_ms;
        prof.ffn_ms += layer.ffn_or_moe_ms;
        prof.ple_layer_ms += layer.other_ms;
    }
    Ok(prof)
}

/// Synchronized per-operator GPU decode breakdown (`batch=1`) for Gemma 4 profiling.
#[allow(clippy::too_many_arguments)]
pub fn gpu_profile_gemma4_decode(
    dev: &Device,
    cfg: &ModelConfig,
    weights: &Gemma4Weights,
    token_embd: &WeightMatrix,
    output_norm: &GpuBuffer,
    output_head: &WeightMatrix,
    token: u32,
    kv: &mut PagedKvCache,
    seq: &mut SequenceKv,
    start_pos: usize,
    scratch: &mut ExecutionScratch,
) -> Result<Gemma4DecodeProfile> {
    gpu_profile_gemma4_batch(
        dev,
        cfg,
        weights,
        token_embd,
        output_norm,
        output_head,
        &[token],
        kv,
        seq,
        start_pos,
        scratch,
    )
}
