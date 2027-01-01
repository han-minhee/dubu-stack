use super::super::*;
use super::gpu_forward_gemma4_core;
use crate::models::arch::ops::{batch_argmax_logits, upload_batched_decode_tables};
use crate::models::config::{ModelConfig, ModelError, Result};
use crate::models::dist::DistContext;
use crate::models::scratch::{ExecutionScratch, WeightMatrix};
use dubu_kernels::kernels::{Device, GpuBuffer};
use dubu_kv::kv::{PagedKvCache, SequenceKv};

/// Per-step batched multi-slot KV metadata (`B <= MAX_SPEC_VERIFY_K`).
pub struct BatchedDecodeInfo<'a> {
    pub block_tables: &'a GpuBuffer,
    pub positions: &'a GpuBuffer,
    pub seq_lens: &'a GpuBuffer,
    pub max_blocks: usize,
}
#[allow(clippy::too_many_arguments)]
pub fn gpu_forward_gemma4_verify_last_k_into_scratch(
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
    verify_k: usize,
) -> Result<()> {
    gpu_forward_gemma4_verify_last_k_into_scratch_dist(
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
        verify_k,
        None,
    )
}
#[allow(clippy::too_many_arguments)]
pub fn gpu_forward_gemma4_verify_last_k_into_scratch_dist(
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
    verify_k: usize,
    dist: Option<&DistContext>,
) -> Result<()> {
    gpu_forward_gemma4_verify_last_k_into_scratch_dist_npu(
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
        verify_k,
        dist,
        None,
    )
}
#[allow(clippy::too_many_arguments)]
pub fn gpu_forward_gemma4_verify_last_k_into_scratch_dist_npu(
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
    verify_k: usize,
    dist: Option<&DistContext>,
    npu: Option<&dubu_npu::npu::NpuSession>,
) -> Result<()> {
    gpu_forward_gemma4_core(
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
        verify_k,
        None,
        None,
        None,
        dist,
        npu,
    )
}
/// Zero-allocation Gemma 4 verification forward: runs `tokens` (`1..=MAX_SPEC_VERIFY_K`)
/// without pruning shared-KV layers and returns greedy argmax token IDs for every token.
#[allow(clippy::too_many_arguments)]
pub fn gpu_forward_gemma4_verify_last_k(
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
) -> Result<Vec<u32>> {
    let k = tokens.len();
    assert!(
        (1..=crate::models::scratch::MAX_SPEC_VERIFY_K).contains(&k),
        "gemma4 verify_last_k batch {k} exceeds MAX_SPEC_VERIFY_K"
    );
    gpu_forward_gemma4_core(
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
        k,
        None,
        None,
        None,
        None,
        None,
    )?;
    batch_argmax_logits(dev, cfg, scratch, k)
}
/// Batched multi-slot Gemma 4 decode logits step (`1..=MAX_DECODE_BATCH` independent sequences).
#[allow(clippy::too_many_arguments)]
pub fn gpu_forward_gemma4_decode_batch_logits(
    dev: &Device,
    cfg: &ModelConfig,
    weights: &Gemma4Weights,
    token_embd: &WeightMatrix,
    output_norm: &GpuBuffer,
    output_head: &WeightMatrix,
    tokens: &[u32],
    kv: &mut PagedKvCache,
    seqs: &mut [&mut SequenceKv],
    scratch: &mut ExecutionScratch,
    dist: Option<&DistContext>,
) -> Result<()> {
    let batch = tokens.len();
    let max_supported = crate::models::scratch::MAX_DECODE_BATCH.min(scratch.max_batch.max(1));
    if batch != seqs.len() || !(1..=max_supported).contains(&batch) {
        return Err(ModelError::Unsupported(format!(
            "gemma4 batched decode requires matching batch in 1..={max_supported}, got tokens={batch} seqs={}",
            seqs.len()
        )));
    }
    if kv.config.dtype.uses_fwht() {
        return Err(ModelError::Unsupported(
            "gemma4 batched decode currently requires F16 or Q8 KV cache".into(),
        ));
    }
    if batch == 1 {
        let start_pos = seqs[0].seq_len;
        return gpu_forward_gemma4_core(
            dev,
            cfg,
            weights,
            token_embd,
            output_norm,
            output_head,
            tokens,
            kv,
            seqs[0],
            start_pos,
            scratch,
            1,
            None,
            None,
            None,
            dist,
            None,
        );
    }
    let (g_bt, g_pos, g_lens, max_blocks) = upload_batched_decode_tables(dev, kv, scratch, seqs)?;
    let info = BatchedDecodeInfo {
        block_tables: &g_bt,
        positions: &g_pos,
        seq_lens: &g_lens,
        max_blocks,
    };

    gpu_forward_gemma4_core(
        dev,
        cfg,
        weights,
        token_embd,
        output_norm,
        output_head,
        tokens,
        kv,
        seqs[0],
        0,
        scratch,
        batch,
        None,
        Some(&info),
        None,
        dist,
        None,
    )?;
    for (b, s) in seqs.iter_mut().enumerate() {
        s.seq_len += 1;
        s.token_history.push(tokens[b]);
    }
    Ok(())
}
/// Batched multi-slot Gemma 4 decode step (`1..=MAX_DECODE_BATCH` independent sequences),
/// advancing each sequence by 1 token and returning greedy argmax next-token IDs.
#[allow(clippy::too_many_arguments)]
pub fn gpu_forward_gemma4_decode_batch(
    dev: &Device,
    cfg: &ModelConfig,
    weights: &Gemma4Weights,
    token_embd: &WeightMatrix,
    output_norm: &GpuBuffer,
    output_head: &WeightMatrix,
    tokens: &[u32],
    kv: &mut PagedKvCache,
    seqs: &mut [&mut SequenceKv],
    scratch: &mut ExecutionScratch,
) -> Result<Vec<u32>> {
    gpu_forward_gemma4_decode_batch_logits(
        dev,
        cfg,
        weights,
        token_embd,
        output_norm,
        output_head,
        tokens,
        kv,
        seqs,
        scratch,
        None,
    )?;
    batch_argmax_logits(dev, cfg, scratch, tokens.len())
}
