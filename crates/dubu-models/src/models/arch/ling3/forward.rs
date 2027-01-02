use super::*;
use crate::models::arch::dist_ops::tp_allreduce_add_rms_norm_inplace;
use crate::models::arch::{add_inplace, copy_slice, tp_allreduce_f32_inplace};
use crate::models::config::{ModelConfig, Result};
use crate::models::dist::DistContext;
use crate::models::lora::LoraRuntimeContext;
use crate::models::scope::{LayerOpBreakdown, ScopedRunControl};
use crate::models::scratch::{ExecutionScratch, WeightMatrix};
use dubu_kernels::kernels::{Device, GpuBuffer, norm};
use dubu_kv::kv::{PagedKvCache, SequenceKv};
use std::time::Instant;

#[allow(clippy::too_many_arguments)]
pub fn gpu_forward_ling3_into_scratch_dist(
    dev: &Device,
    cfg: &ModelConfig,
    weights: &Ling3Weights,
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
    gpu_forward_ling3_core(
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
        None,
    )
}

#[allow(clippy::too_many_arguments)]
pub fn gpu_forward_ling3_verify_last_k_into_scratch_dist(
    dev: &Device,
    cfg: &ModelConfig,
    weights: &Ling3Weights,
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
    gpu_forward_ling3_core(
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
        None,
    )
}

#[allow(clippy::too_many_arguments)]
pub fn gpu_forward_ling3_into_scratch_dist_npu(
    dev: &Device,
    cfg: &ModelConfig,
    weights: &Ling3Weights,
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
    gpu_forward_ling3_core(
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
        None,
    )
}

#[allow(clippy::too_many_arguments)]
pub fn gpu_forward_ling3_scoped(
    dev: &Device,
    cfg: &ModelConfig,
    weights: &Ling3Weights,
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
    gpu_forward_ling3_core(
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
        None,
    )
}

#[allow(clippy::too_many_arguments)]
pub fn gpu_forward_ling3_scoped_npu(
    dev: &Device,
    cfg: &ModelConfig,
    weights: &Ling3Weights,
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
    gpu_forward_ling3_core(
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
        None,
    )
}

#[allow(clippy::too_many_arguments)]
pub fn gpu_forward_ling3_scoped_with_lora_npu(
    dev: &Device,
    cfg: &ModelConfig,
    weights: &Ling3Weights,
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
    lora: Option<LoraRuntimeContext<'_>>,
    npu: Option<&dubu_npu::npu::NpuSession>,
) -> Result<()> {
    gpu_forward_ling3_core(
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
        lora,
    )
}

#[allow(clippy::too_many_arguments)]
fn gpu_forward_ling3_core(
    dev: &Device,
    cfg: &ModelConfig,
    weights: &Ling3Weights,
    token_embd: &WeightMatrix,
    output_norm: &GpuBuffer,
    output_head: &WeightMatrix,
    tokens: &[u32],
    kv: &mut PagedKvCache,
    seq: &mut SequenceKv,
    start_pos: usize,
    scratch: &mut ExecutionScratch,
    dist: Option<&DistContext>,
    mut scoped: Option<&mut ScopedRunControl<'_>>,
    verify_k: usize,
    npu: Option<&dubu_npu::npu::NpuSession>,
    lora: Option<LoraRuntimeContext<'_>>,
) -> Result<()> {
    let batch = tokens.len();
    let npu_prefill = npu.filter(|n| {
        batch > 1 && batch >= n.config.effective_prefill_min_batch() && n.supports_f16_gemm()
    });
    if batch == 0 {
        return Ok(());
    }
    if kv.config.dtype.uses_fwht() {
        return Err(crate::models::config::ModelError::Unsupported(format!(
            "Ling3 does not yet support rotated KV dtype {:?}; use f16 or q8",
            kv.config.dtype
        )));
    }
    let batch_sync_stride = dev.effective_periodic_batch_sync_stride();
    let h = cfg.hidden_size;
    let eps = cfg.rms_norm_eps;
    let tp_dist = dist.filter(|d| d.is_tp());
    let pp_dist = dist.filter(|d| d.is_pp());
    let has_first = pp_dist.is_none_or(|d| d.rank() == 0);
    let has_last = pp_dist.is_none_or(|d| d.rank() + 1 == d.world_size());

    ExecutionScratch::ensure_gpu_f32(dev, &mut scratch.residual, batch * h);
    let run_embed = scoped.as_deref().is_none_or(|sc| sc.opts.run_embed);
    if run_embed {
        if let Some(d) = tp_dist.filter(|d| d.vocab_sharded) {
            let tok_buf = scratch.upload_tokens_in_place(dev, tokens);
            token_embd.embed_gather_sharded(
                dev,
                &tok_buf,
                &scratch.residual,
                batch,
                d.vocab_offset,
                d.local_vocab,
            );
            tp_allreduce_f32_inplace(
                dev,
                Some(d),
                &scratch.residual,
                &mut scratch.mm_comm_bf16_tx,
                &mut scratch.mm_comm_bf16_rx,
                &mut scratch.mm_comm_bf16_tx_host,
                batch * h,
            )?;
        } else if has_first {
            token_embd.embed_gather_tokens(dev, tokens, &scratch.residual);
        } else if let Some(d) = pp_dist {
            let residual_buf = scratch.residual.clone();
            crate::models::arch::dist_pp_recv_residual(
                dev,
                d.comm.as_ref(),
                d.rank() - 1,
                PP_TAG_LING3,
                &residual_buf,
                scratch,
                batch * h,
            )?;
        }
        if let Some(sc) = scoped.as_deref_mut() {
            sc.record_embed_hidden(dev, &scratch.residual, batch, h)?;
        }
    }

    let hidden_buf = scratch.residual.clone();
    ExecutionScratch::ensure_gpu_f32(dev, &mut scratch.normed, batch * h);
    let normed_buf = scratch.normed.clone();
    ExecutionScratch::ensure_gpu_f32(dev, &mut scratch.x, batch * h);
    let block_out = scratch.x.clone();

    if tp_dist.is_some() {
        scratch.ensure_mm_comm_buf(dev, batch * h);
    }

    // Ensure KV cache blocks cover start_pos + batch for CSA layers.
    kv.ensure_capacity(dev, seq, start_pos + batch)?;

    let ling3_graph_enabled =
        dubu_kernels::kernels::env::env_bool("DUBU_LING3_GPU_GRAPH", dev.recipe_gpu_graph());
    let can_graph = batch == 1
        && dev.supports_graph_capture()
        && ling3_graph_enabled
        && !seq.gpu_graph_disabled
        && scoped.is_none();

    const PP_TAG_LING3: u64 = 0x4C33_0001;
    let layer_start = pp_dist.map_or(0, |d| d.layer_range.start);
    let n_local = weights.layers.len();
    let capture_hidden = scoped
        .as_deref()
        .is_some_and(|sc| sc.opts.capture_layer_hidden);
    let run_lm_head = scoped.as_deref().is_none_or(|sc| sc.opts.run_lm_head);
    let mut normed_ready = false;
    let mut final_normed_ready = false;

    for (local_i, lw) in weights.layers.iter().enumerate() {
        let gl = layer_start + local_i;
        if let Some(sc) = scoped.as_deref()
            && !sc.should_run_layer(gl)
        {
            normed_ready = false;
            continue;
        }
        let t_layer = Instant::now();

        if !normed_ready {
            norm::rms_norm(dev, &hidden_buf, &lw.attn_norm, &normed_buf, batch, h, eps);
        }
        match &lw.attn {
            Ling3AttnWeights::Kda(kda_w) => {
                kda::gpu_forward_ling3_kda(
                    dev,
                    cfg,
                    gl,
                    kda_w,
                    &normed_buf,
                    &block_out,
                    seq,
                    batch,
                    can_graph,
                    scratch,
                    lora,
                    scoped.as_deref_mut(),
                )?;
            }
            Ling3AttnWeights::Csa(csa_w) => {
                csa::gpu_forward_ling3_csa(
                    dev,
                    cfg,
                    csa_w,
                    &normed_buf,
                    &block_out,
                    kv,
                    seq,
                    gl,
                    start_pos,
                    batch,
                    scratch,
                    lora,
                    scoped.as_deref_mut(),
                )?;
            }
        }
        // Fused Attn TP2 RDMA AllReduce + Residual Add + FFN RMSNorm.
        tp_allreduce_add_rms_norm_inplace(
            dev,
            tp_dist,
            &hidden_buf,
            &block_out,
            &lw.ffn_norm,
            &normed_buf,
            &mut scratch.mm_comm_bf16_tx,
            &mut scratch.mm_comm_bf16_rx,
            &mut scratch.mm_comm_bf16_tx_host,
            batch,
            h,
            eps,
        )?;

        ffn::gpu_forward_ling3_ffn(
            dev,
            cfg,
            gl,
            &lw.ffn,
            lw.expert_swiglu_limit,
            lw.shared_swiglu_limit,
            &normed_buf,
            &block_out,
            seq,
            batch,
            can_graph,
            scratch,
            npu_prefill,
            lora,
            scoped.as_deref_mut(),
        )?;

        // Fuse FFN TP2 RDMA AllReduce + Residual Add + next layer Attn RMSNorm (or final output_norm).
        let next_runs = local_i + 1 < n_local
            && !capture_hidden
            && scoped
                .as_deref()
                .is_none_or(|sc| sc.should_run_layer(gl + 1));
        if next_runs {
            tp_allreduce_add_rms_norm_inplace(
                dev,
                tp_dist,
                &hidden_buf,
                &block_out,
                &weights.layers[local_i + 1].attn_norm,
                &normed_buf,
                &mut scratch.mm_comm_bf16_tx,
                &mut scratch.mm_comm_bf16_rx,
                &mut scratch.mm_comm_bf16_tx_host,
                batch,
                h,
                eps,
            )?;
            normed_ready = true;
        } else if local_i + 1 == n_local
            && has_last
            && run_lm_head
            && !capture_hidden
            && batch == 1
            && verify_k <= 1
        {
            tp_allreduce_add_rms_norm_inplace(
                dev,
                tp_dist,
                &hidden_buf,
                &block_out,
                output_norm,
                &normed_buf,
                &mut scratch.mm_comm_bf16_tx,
                &mut scratch.mm_comm_bf16_rx,
                &mut scratch.mm_comm_bf16_tx_host,
                1,
                h,
                eps,
            )?;
            normed_ready = false;
            final_normed_ready = true;
        } else {
            tp_allreduce_f32_inplace(
                dev,
                tp_dist,
                &block_out,
                &mut scratch.mm_comm_bf16_tx,
                &mut scratch.mm_comm_bf16_rx,
                &mut scratch.mm_comm_bf16_tx_host,
                batch * h,
            )?;
            add_inplace(dev, &hidden_buf, &block_out, batch * h);
            normed_ready = false;
        }
        if batch > 1
            && let Some(stride) = batch_sync_stride
            && (local_i + 1).is_multiple_of(stride)
        {
            let _ = dev.sync();
        }

        if let Some(sc) = scoped.as_deref_mut() {
            let ms = t_layer.elapsed().as_secs_f64() * 1e3;
            sc.profile.layers.push(LayerOpBreakdown {
                layer_idx: gl,
                layer_kind: match lw.attn {
                    Ling3AttnWeights::Kda(_) => "kda".into(),
                    Ling3AttnWeights::Csa(_) => "csa".into(),
                },
                total_ms: ms,
                ..Default::default()
            });
            if sc.opts.capture_layer_hidden {
                sc.layer_hidden.push((
                    gl,
                    ScopedRunControl::read_last_row(dev, &hidden_buf, batch, h)?,
                ));
            }
        }
    }

    if start_pos < seq.token_history.len() {
        seq.token_history.truncate(start_pos);
    }
    seq.token_history.extend_from_slice(tokens);
    seq.seq_len = start_pos + batch;

    if let Some(d) = pp_dist
        && !has_last
    {
        crate::models::arch::dist_pp_send_residual(
            dev,
            d.comm.as_ref(),
            d.rank() + 1,
            PP_TAG_LING3,
            &hidden_buf,
            scratch,
            batch * h,
        )?;
        return Ok(());
    }

    if scoped.as_deref().is_some_and(|sc| !sc.opts.run_lm_head) {
        return Ok(());
    }

    let k = verify_k.clamp(1, batch);
    if !final_normed_ready {
        let src_off = (batch - k) * h;
        ExecutionScratch::ensure_gpu_f32(dev, &mut scratch.normed, k * h);
        copy_slice(dev, &hidden_buf, &scratch.x, src_off, 0, k * h);
        norm::rms_norm(dev, &scratch.x, output_norm, &scratch.normed, k, h, eps);
    }

    let logits_buf = if k == 1 {
        scratch.logits.clone()
    } else {
        scratch.ensure_verify_logits(dev, k, output_head.rows());
        scratch.verify_logits.clone()
    };
    let final_normed = scratch.normed.clone();
    ling3_linear(
        dev,
        scratch,
        output_head,
        &final_normed,
        &logits_buf,
        k,
        ling3_use_q8_blocksum(h),
    );
    Ok(())
}
