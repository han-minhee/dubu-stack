use super::super::*;
use super::gpu_forward_qwen4_core;
use crate::models::arch::ops::{batch_argmax_logits, upload_batched_decode_tables};
use crate::models::config::{ModelConfig, ModelError, Result};
use crate::models::dist::DistContext;
use crate::models::lora::LoraRuntimeContext;
use crate::models::scratch::{ExecutionScratch, WeightMatrix};
use dubu_kernels::kernels::Device;
use dubu_kv::kv::{PagedKvCache, SequenceKv};

/// Multi-slot batched Qwen 4 decode step (`1..=MAX_DECODE_BATCH` independent sequences),
/// writing per-slot logits into `scratch.logits` (`batch == 1`) or `scratch.verify_logits` (`batch > 1`)
/// and advancing each `seqs[b]`. Supports `None`, `Single`, and `BatchBgmv` LoRA contexts.
#[allow(clippy::too_many_arguments)]
pub fn gpu_forward_qwen4_decode_batch_logits_with_lora(
    dev: &Device,
    cfg: &ModelConfig,
    weights: &Qwen4Weights,
    token_embd: &WeightMatrix,
    lm_head: &WeightMatrix,
    tokens: &[u32],
    kv: &mut PagedKvCache,
    seqs: &mut [&mut SequenceKv],
    scratch: &mut ExecutionScratch,
    lora: Option<LoraRuntimeContext<'_>>,
) -> Result<()> {
    gpu_forward_qwen4_decode_batch_logits_with_lora_dist(
        dev, cfg, weights, token_embd, lm_head, tokens, kv, seqs, scratch, lora, None,
    )
}
#[allow(clippy::too_many_arguments)]
pub fn gpu_forward_qwen4_decode_batch_logits_with_lora_dist(
    dev: &Device,
    cfg: &ModelConfig,
    weights: &Qwen4Weights,
    token_embd: &WeightMatrix,
    lm_head: &WeightMatrix,
    tokens: &[u32],
    kv: &mut PagedKvCache,
    seqs: &mut [&mut SequenceKv],
    scratch: &mut ExecutionScratch,
    lora: Option<LoraRuntimeContext<'_>>,
    dist: Option<&DistContext>,
) -> Result<()> {
    let batch = tokens.len();
    let max_supported = crate::models::scratch::MAX_DECODE_BATCH.min(scratch.max_batch.max(1));
    if batch != seqs.len() || !(1..=max_supported).contains(&batch) {
        return Err(crate::models::config::ModelError::Unsupported(format!(
            "qwen4 batched decode requires matching batch in 1..={max_supported}, got tokens={batch} seqs={}",
            seqs.len()
        )));
    }
    if batch == 1 && !matches!(lora, Some(LoraRuntimeContext::BatchBgmv { .. })) {
        let start_pos = seqs[0].seq_len;
        return gpu_forward_qwen4_core(
            dev, cfg, weights, token_embd, lm_head, tokens, kv, seqs, start_pos, scratch, 1, None,
            None, lora, None, None, false, dist, None,
        );
    }
    let (g_bt, g_pos, g_lens, max_blocks) = upload_batched_decode_tables(dev, kv, scratch, seqs)?;
    let binfo = BatchedSeqs {
        block_tables: &g_bt,
        positions: &g_pos,
        seq_lens: &g_lens,
        max_blocks,
    };
    gpu_forward_qwen4_core(
        dev,
        cfg,
        weights,
        token_embd,
        lm_head,
        tokens,
        kv,
        seqs,
        0,
        scratch,
        batch,
        None,
        None,
        lora,
        Some(binfo),
        None,
        false,
        dist,
        None,
    )
}
/// Multi-slot batched greedy Qwen 4 decode step (`1..=MAX_DECODE_BATCH`), returning argmax next-token IDs.
#[allow(clippy::too_many_arguments)]
pub fn gpu_forward_qwen4_decode_batch_with_lora(
    dev: &Device,
    cfg: &ModelConfig,
    weights: &Qwen4Weights,
    token_embd: &WeightMatrix,
    lm_head: &WeightMatrix,
    tokens: &[u32],
    kv: &mut PagedKvCache,
    seqs: &mut [&mut SequenceKv],
    scratch: &mut ExecutionScratch,
    lora: Option<LoraRuntimeContext<'_>>,
) -> Result<Vec<u32>> {
    let batch = tokens.len();
    gpu_forward_qwen4_decode_batch_logits_with_lora(
        dev, cfg, weights, token_embd, lm_head, tokens, kv, seqs, scratch, lora,
    )?;
    batch_argmax_logits(dev, cfg, scratch, batch)
}
/// Multi-position verified Qwen 4 GPU forward writing last `verify_k` logits into `scratch.verify_logits`.
#[allow(clippy::too_many_arguments)]
pub fn gpu_forward_qwen4_verify_last_k_into_scratch(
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
    verify_k: usize,
) -> Result<()> {
    gpu_forward_qwen4_verify_last_k_into_scratch_dist(
        dev, cfg, weights, token_embd, lm_head, tokens, kv, seq, start_pos, scratch, verify_k, None,
    )
}
#[allow(clippy::too_many_arguments)]
pub fn gpu_forward_qwen4_verify_last_k_into_scratch_dist(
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
    verify_k: usize,
    dist: Option<&DistContext>,
) -> Result<()> {
    gpu_forward_qwen4_verify_last_k_into_scratch_dist_npu(
        dev, cfg, weights, token_embd, lm_head, tokens, kv, seq, start_pos, scratch, verify_k,
        dist, None,
    )
}
#[allow(clippy::too_many_arguments)]
pub fn gpu_forward_qwen4_verify_last_k_into_scratch_dist_npu(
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
    verify_k: usize,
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
        verify_k,
        None,
        None,
        None,
        None,
        None,
        false,
        dist,
        npu,
    )
}
/// Zero-allocation Qwen 4 verification forward: runs `tokens` (`1..=MAX_SPEC_VERIFY_K`),
/// computes logits + greedy argmax for every token in `tokens`, and preserves each token's
/// final pre-head HC stream in `scratch.residual[i * hc_dim..(i + 1) * hc_dim]`.
#[allow(clippy::too_many_arguments)]
pub fn gpu_forward_qwen4_verify_last_k(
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
) -> Result<Vec<u32>> {
    gpu_forward_qwen4_verify_last_k_with_ckpts(
        dev, cfg, weights, token_embd, lm_head, tokens, kv, seq, start_pos, scratch, None,
    )
}
/// Qwen 4 verification forward with optional per-step GPU D2D recurrent checkpoints (`verify_ckpts`).
#[allow(clippy::too_many_arguments)]
pub fn gpu_forward_qwen4_verify_last_k_with_ckpts(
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
    verify_ckpts: Option<&mut [dubu_kv::kv::RecurrentStateSnapshot]>,
) -> Result<Vec<u32>> {
    gpu_forward_qwen4_verify_last_k_with_ckpts_dist(
        dev,
        cfg,
        weights,
        token_embd,
        lm_head,
        tokens,
        kv,
        seq,
        start_pos,
        scratch,
        verify_ckpts,
        None,
    )
}
#[allow(clippy::too_many_arguments)]
pub fn gpu_forward_qwen4_verify_last_k_with_ckpts_dist(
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
    verify_ckpts: Option<&mut [dubu_kv::kv::RecurrentStateSnapshot]>,
    dist: Option<&DistContext>,
) -> Result<Vec<u32>> {
    let k = tokens.len();
    assert!(
        (1..=crate::models::scratch::MAX_SPEC_VERIFY_K).contains(&k),
        "qwen4 verify_last_k batch {k} exceeds MAX_SPEC_VERIFY_K"
    );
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
        k,
        None,
        None,
        None,
        None,
        verify_ckpts,
        false,
        dist,
        None,
    )?;
    if let Some(d) = dist
        && d.is_pp()
    {
        let last_rank = d.world_size() - 1;
        let mut flat = vec![0u32; k];
        if d.rank() == last_rank {
            flat.copy_from_slice(&batch_argmax_logits(dev, cfg, scratch, k)?);
        }
        d.comm
            .broadcast_bytes(last_rank, bytemuck::cast_slice_mut(&mut flat))
            .map_err(|e| ModelError::Unsupported(e.to_string()))?;
        return Ok(flat);
    }
    batch_argmax_logits(dev, cfg, scratch, k)
}
