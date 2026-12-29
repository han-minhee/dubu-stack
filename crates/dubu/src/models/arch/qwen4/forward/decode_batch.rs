use super::super::*;
use super::gpu_forward_qwen4_core;
use crate::kernels::{Device, sampling};
use crate::kv::{PagedKvCache, SequenceKv};
use crate::models::config::{ModelConfig, ModelError, Result};
use crate::models::dist::DistContext;
use crate::models::lora::LoraRuntimeContext;
use crate::models::scratch::{ExecutionScratch, WeightMatrix};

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
    let mut positions = Vec::with_capacity(batch);
    let mut seq_lens = Vec::with_capacity(batch);
    let mut max_blocks = 1usize;
    for s in seqs.iter_mut() {
        kv.ensure_capacity(dev, s, s.seq_len + 1)?;
        positions.push(s.seq_len as u32);
        seq_lens.push((s.seq_len + 1) as u32);
        max_blocks = max_blocks.max(s.block_table.len());
    }
    let mut flat_tables = vec![0u32; batch * max_blocks];
    for (b, s) in seqs.iter().enumerate() {
        let len = s.block_table.len();
        flat_tables[b * max_blocks..b * max_blocks + len].copy_from_slice(&s.block_table);
    }
    scratch.upload_batch_decode_tables(dev, &flat_tables, &positions, &seq_lens);
    let g_bt = scratch.batch_block_tables.clone();
    let g_pos = scratch.batch_positions.clone();
    let g_lens = scratch.batch_seq_lens.clone();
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
    let logits_buf = if batch == 1 {
        &scratch.logits
    } else {
        &scratch.verify_logits
    };
    sampling::argmax_f32_batch_with_scratch(
        dev,
        logits_buf,
        &scratch.argmax_stage1_vals,
        &scratch.argmax_stage1_idxs,
        &scratch.batch_argmax_out,
        batch,
        cfg.vocab_size,
    );
    let ids = dev.read_u32(&scratch.batch_argmax_out)?;
    Ok(ids[..batch].to_vec())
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
    npu: Option<&crate::npu::NpuSession>,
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
    verify_ckpts: Option<&mut [crate::kv::RecurrentStateSnapshot]>,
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
    verify_ckpts: Option<&mut [crate::kv::RecurrentStateSnapshot]>,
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
            let logits_buf = if k == 1 {
                &scratch.logits
            } else {
                &scratch.verify_logits
            };
            sampling::argmax_f32_batch_with_scratch(
                dev,
                logits_buf,
                &scratch.argmax_stage1_vals,
                &scratch.argmax_stage1_idxs,
                &scratch.batch_argmax_out,
                k,
                cfg.vocab_size,
            );
            let ids = dev.read_u32(&scratch.batch_argmax_out)?;
            flat.copy_from_slice(&ids[..k]);
        }
        d.comm
            .broadcast_bytes(last_rank, bytemuck::cast_slice_mut(&mut flat))
            .map_err(|e| ModelError::Unsupported(e.to_string()))?;
        return Ok(flat);
    }
    let logits_buf = if k == 1 {
        &scratch.logits
    } else {
        &scratch.verify_logits
    };
    sampling::argmax_f32_batch_with_scratch(
        dev,
        logits_buf,
        &scratch.argmax_stage1_vals,
        &scratch.argmax_stage1_idxs,
        &scratch.batch_argmax_out,
        k,
        cfg.vocab_size,
    );
    let ids = dev.read_u32(&scratch.batch_argmax_out)?;
    Ok(ids[..k].to_vec())
}
