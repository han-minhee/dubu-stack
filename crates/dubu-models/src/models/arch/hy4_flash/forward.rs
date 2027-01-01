use super::*;

use super::{add_into, copy_slice};
use crate::models::config::{ModelConfig, ModelError, Result};
use crate::models::dist::DistContext;
use crate::models::scope::{LayerOpBreakdown, ScopedRunControl};
use crate::models::scratch::{ExecutionScratch, WeightMatrix};
use dubu_kernels::kernels::{
    backend::{Device, GpuBuffer},
    gemv, hyperconn, norm, quant, sampling,
};
use dubu_kv::kv::{PagedKvCache, SequenceKv};
use std::time::Instant;

pub fn hy4_engram_hash(
    cfg: &ModelConfig,
    engram_idx: usize,
    prev_history: &[u32],
    batch_tokens: &[u32],
    pos_start: usize,
) -> (Vec<u32>, Vec<f32>) {
    let hy = &cfg.frontier.hy4;
    let n_gram = hy.engram_ngram_size.max(2);
    let n_head = hy.engram_heads_per_ngram.max(1);
    let n_cols = (n_gram - 1) * n_head;

    let mult = &hy.engram_multipliers[engram_idx * n_gram..(engram_idx + 1) * n_gram];
    let primes = &hy.engram_vocab_sizes[engram_idx * n_cols..(engram_idx + 1) * n_cols];
    let offs = &hy.engram_offsets[engram_idx * n_cols..(engram_idx + 1) * n_cols];
    let tmap = &hy.engram_token_map;

    // Mirror the reference `lookup_table` mapping: tokens at or above the table length map to
    // `lookup_table[pad_id]` (keeping their n-gram positions valid); only `pad_token` itself is
    // masked out by `ple_mask`.
    let pad_raw = tmap
        .get(hy.engram_pad_token as usize)
        .copied()
        .filter(|&v| v >= 0);
    let pad = pad_raw.unwrap_or(0) as u64;
    let map_token = |t: u32| -> u64 {
        if t == hy.engram_pad_token {
            return pad;
        }
        match tmap.get(t as usize).copied() {
            Some(v) if v >= 0 => v as u64,
            _ => pad,
        }
    };

    let mut ids = Vec::with_capacity(batch_tokens.len() * n_cols);
    let mut valid = Vec::with_capacity(batch_tokens.len() * n_cols);
    let mut toks = vec![0u64; n_gram];

    for (i, &tok) in batch_tokens.iter().enumerate() {
        let abs_pos = pos_start + i;
        let dead = tok == hy.engram_pad_token;
        toks[0] = map_token(tok);
        for (s, item) in toks.iter_mut().enumerate().skip(1) {
            let mapped = if abs_pos < s {
                pad
            } else {
                let target_pos = abs_pos - s;
                let prev_tok = if target_pos < pos_start {
                    prev_history.get(target_pos).copied()
                } else {
                    batch_tokens.get(target_pos - pos_start).copied()
                };
                prev_tok.map(&map_token).unwrap_or(pad)
            };
            *item = mapped;
        }
        let mut rolling = toks[0].wrapping_mul(mult[0]);
        for o in 1..n_gram {
            rolling ^= toks[o].wrapping_mul(mult[o]);
            for h_idx in 0..n_head {
                let col = (o - 1) * n_head + h_idx;
                let row_id = (rolling % primes[col]) + offs[col];
                ids.push(row_id as u32);
                valid.push(if dead { 0.0 } else { 1.0 });
            }
        }
    }
    (ids, valid)
}

pub(super) fn hy4_exchange_block_out_peer_bf16(
    dev: &Device,
    comm: &dyn dubu_dist::dist::CommBackend,
    scratch: &mut ExecutionScratch,
    len: usize,
) -> Result<bool> {
    if len == 0 {
        return Ok(false);
    }
    scratch.ensure_mm_comm_buf(dev, len);
    crate::models::arch::dist_ops::dist_exchange_gpu_bf16_peer_into(
        dev,
        comm,
        &scratch.hy4_block_out,
        &scratch.mm_comm_bf16_tx,
        &scratch.mm_comm_bf16_rx,
        &mut scratch.mm_comm_bf16_tx_host,
        len,
    )
}

pub(super) fn hy4_all_reduce_block_out_and_rms_norm(
    dev: &Device,
    tp_dist: Option<&DistContext>,
    scratch: &mut ExecutionScratch,
    post_norm: &GpuBuffer,
    batch: usize,
    h: usize,
    eps: f32,
    mut prof: Option<&mut Hy4FlashDecodeProfile>,
) -> Result<()> {
    let len = batch * h;
    if let Some(d) = tp_dist
        && len > 0
    {
        let t_c = Instant::now();
        if hy4_exchange_block_out_peer_bf16(dev, d.comm.as_ref(), scratch, len)? {
            if let Some(p) = prof.as_deref_mut() {
                let _ = dev.sync();
                p.comm_ms += t_c.elapsed().as_secs_f64() * 1e3;
            }
            norm::fused_add_comm_bf16_rms_norm_inplace(
                dev,
                &scratch.hy4_block_out,
                &scratch.mm_comm_bf16_rx,
                post_norm,
                batch,
                h,
                eps,
            );
            return Ok(());
        }
        hy4_all_reduce_block_out(dev, Some(d), scratch, len)?;
        if let Some(p) = prof {
            let _ = dev.sync();
            p.comm_ms += t_c.elapsed().as_secs_f64() * 1e3;
        }
    }
    norm::rms_norm(
        dev,
        &scratch.hy4_block_out,
        post_norm,
        &scratch.hy4_block_out,
        batch,
        h,
        eps,
    );
    Ok(())
}

pub(super) fn hy4_all_reduce_block_out(
    dev: &Device,
    tp_dist: Option<&DistContext>,
    scratch: &mut ExecutionScratch,
    len: usize,
) -> Result<()> {
    let Some(d) = tp_dist else {
        return Ok(());
    };
    if len == 0 {
        return Ok(());
    }
    scratch.ensure_mm_comm_buf(dev, len);
    if hy4_exchange_block_out_peer_bf16(dev, d.comm.as_ref(), scratch, len)? {
        quant::add_f32_with_bf16_u32(
            dev,
            &scratch.hy4_block_out,
            &scratch.mm_comm_bf16_rx,
            &scratch.hy4_block_out,
            len,
        );
        return Ok(());
    }
    copy_slice(dev, &scratch.hy4_block_out, &scratch.mm_comm_buf, 0, 0, len);
    let mm_buf = scratch.mm_comm_buf.clone();
    crate::models::arch::dist_tp_allreduce_gpu_inplace(
        dev,
        d.comm.as_ref(),
        &mm_buf,
        scratch,
        len,
    )?;
    copy_slice(dev, &scratch.mm_comm_buf, &scratch.hy4_block_out, 0, 0, len);
    Ok(())
}

pub(super) fn hy4_embed_tokens_into_cur(
    dev: &Device,
    cfg: &ModelConfig,
    token_embd: &WeightMatrix,
    tokens: &[u32],
    scratch: &mut ExecutionScratch,
    tp_dist: Option<&DistContext>,
) -> Result<()> {
    let batch = tokens.len();
    let h = cfg.hidden_size;
    if let Some(d) = tp_dist.filter(|d| d.vocab_sharded) {
        let tok_buf = scratch.upload_tokens(dev, tokens);
        scratch.ensure_mm_comm_buf(dev, batch * h);
        token_embd.embed_gather_sharded(
            dev,
            &tok_buf,
            &scratch.mm_comm_buf,
            batch,
            d.vocab_offset,
            d.local_vocab,
        );
        let mm_buf = scratch.mm_comm_buf.clone();
        crate::models::arch::dist_tp_allreduce_gpu_inplace(
            dev,
            d.comm.as_ref(),
            &mm_buf,
            scratch,
            batch * h,
        )?;
        copy_slice(dev, &scratch.mm_comm_buf, &scratch.hy4_cur, 0, 0, batch * h);
    } else {
        token_embd.embed_gather_tokens(dev, tokens, &scratch.hy4_cur);
    }
    Ok(())
}

#[allow(clippy::too_many_arguments)]
pub(super) fn hy4_batched_head_proj(
    dev: &Device,
    w: &WeightMatrix,
    x: &GpuBuffer,
    scratch: &ExecutionScratch,
    out: &GpuBuffer,
    batch: usize,
    n_heads: usize,
    rows_per_head: usize,
    cols_per_head: usize,
    out_head_stride: usize,
) -> Result<()> {
    match w {
        WeightMatrix::Q8_0SoA {
            qs,
            scales,
            qs_row_stride_u32,
            scales_per_row_u32,
            ..
        } => {
            gemv::batched_head_gemv_q8_0(
                dev,
                qs,
                scales,
                x,
                &scratch.x_q8_qs,
                &scratch.x_q8_scales,
                out,
                batch,
                n_heads,
                rows_per_head,
                cols_per_head,
                out_head_stride,
                *qs_row_stride_u32,
                *scales_per_row_u32,
            );
            Ok(())
        }
        WeightMatrix::F32 { buf, .. } => {
            gemv::batched_head_gemv_f32(
                dev,
                buf,
                x,
                out,
                batch,
                n_heads,
                rows_per_head,
                cols_per_head,
                out_head_stride,
            );
            Ok(())
        }
        _ => Err(ModelError::Unsupported(
            "HY4 batched_head_proj requires Q8_0SoA or F32 weight matrix".into(),
        )),
    }
}

#[allow(clippy::too_many_arguments)]
pub(super) fn gpu_hy4_hc_pre(
    dev: &Device,
    streams: &GpuBuffer,
    hc_fn: &WeightMatrix,
    hc_scale: &GpuBuffer,
    hc_base: &GpuBuffer,
    batch: usize,
    hc: usize,
    h: usize,
    rms_eps: f32,
    hc_eps: f32,
    hc_magnitude: f32,
    scratch: &ExecutionScratch,
) {
    norm::rms_norm_no_weight(dev, streams, &scratch.normed, batch, hc * h, rms_eps);
    hc_fn.linear(
        dev,
        &scratch.normed,
        &scratch.hy4_hc_mixes,
        &scratch.partial_scratch,
        batch,
    );
    hyperconn::hy4_hc_mix_params(
        dev,
        &scratch.hy4_hc_mixes,
        hc_scale,
        hc_base,
        &scratch.hy4_hc_pre,
        Some(&scratch.hy4_hc_post),
        batch,
        hc,
        hc_eps,
        hc_magnitude,
    );
    hyperconn::dsv41_mhc_pre(
        dev,
        streams,
        &scratch.hy4_hc_pre,
        &scratch.hy4_cur,
        batch,
        hc,
        h,
    );
}

pub fn copy_hy4_hc_stream_to_mtp(
    dev: &Device,
    cfg: &ModelConfig,
    scratch: &ExecutionScratch,
    tok_idx: usize,
) {
    let h = cfg.hidden_size;
    if tok_idx > 0 && (tok_idx + 1) * h <= scratch.hy4_mtp_h.len {
        copy_slice(
            dev,
            &scratch.hy4_mtp_h,
            &scratch.hy4_mtp_h,
            tok_idx * h,
            0,
            h,
        );
    }
}

#[allow(clippy::too_many_arguments)]
pub fn gpu_forward_hy4_flash_into_scratch(
    dev: &Device,
    cfg: &ModelConfig,
    weights: &Hy4FlashWeights,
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
    gpu_forward_hy4_flash_into_scratch_npu(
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
    )
}

#[allow(clippy::too_many_arguments)]
pub fn gpu_forward_hy4_flash_into_scratch_npu(
    dev: &Device,
    cfg: &ModelConfig,
    weights: &Hy4FlashWeights,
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
    gpu_forward_hy4_flash_core(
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
        None,
        dist,
        npu,
    )
}

#[allow(clippy::too_many_arguments)]
pub fn gpu_forward_hy4_flash_into_scratch_with_prof(
    dev: &Device,
    cfg: &ModelConfig,
    weights: &Hy4FlashWeights,
    token_embd: &WeightMatrix,
    output_norm: &GpuBuffer,
    output_head: &WeightMatrix,
    tokens: &[u32],
    kv: &mut PagedKvCache,
    seq: &mut SequenceKv,
    start_pos: usize,
    scratch: &mut ExecutionScratch,
    profile: Option<&mut Hy4FlashDecodeProfile>,
    dist: Option<&DistContext>,
) -> Result<()> {
    gpu_forward_hy4_flash_core(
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
        profile,
        dist,
        None,
    )
}

#[allow(clippy::too_many_arguments)]
pub fn gpu_forward_hy4_flash_verify_last_k(
    dev: &Device,
    cfg: &ModelConfig,
    weights: &Hy4FlashWeights,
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
    gpu_forward_hy4_flash_verify_last_k_npu(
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
pub fn gpu_forward_hy4_flash_verify_last_k_npu(
    dev: &Device,
    cfg: &ModelConfig,
    weights: &Hy4FlashWeights,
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
    gpu_forward_hy4_flash_core(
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
        Some(verify_k),
        None,
        None,
        dist,
        npu,
    )
}

#[allow(clippy::too_many_arguments)]
pub fn gpu_forward_hy4_flash_scoped(
    dev: &Device,
    cfg: &ModelConfig,
    weights: &Hy4FlashWeights,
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
    gpu_forward_hy4_flash_scoped_npu(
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
pub fn gpu_forward_hy4_flash_scoped_npu(
    dev: &Device,
    cfg: &ModelConfig,
    weights: &Hy4FlashWeights,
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
    gpu_forward_hy4_flash_core(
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
        Some(scoped),
        None,
        dist,
        npu,
    )
}

#[allow(clippy::too_many_arguments)]
pub(super) fn gpu_forward_hy4_flash_core(
    dev: &Device,
    cfg: &ModelConfig,
    weights: &Hy4FlashWeights,
    token_embd: &WeightMatrix,
    output_norm: &GpuBuffer,
    output_head: &WeightMatrix,
    tokens: &[u32],
    kv: &mut PagedKvCache,
    seq: &mut SequenceKv,
    start_pos: usize,
    scratch: &mut ExecutionScratch,
    verify_k: Option<usize>,
    mut scoped: Option<&mut ScopedRunControl<'_>>,
    mut prof: Option<&mut Hy4FlashDecodeProfile>,
    dist: Option<&DistContext>,
    npu: Option<&dubu_npu::npu::NpuSession>,
) -> Result<()> {
    let tp_dist = dist.filter(|d| d.is_tp());
    let local_vocab = tp_dist
        .filter(|d| d.vocab_sharded)
        .map_or(cfg.vocab_size, |d| d.local_vocab);
    let batch = tokens.len();
    if kv.config.dtype.uses_fwht() {
        return Err(ModelError::Unsupported(format!(
            "Hy4Flash does not yet support rotated KV dtype {:?}; use f16 or q8",
            kv.config.dtype
        )));
    }
    let batch_sync_stride = dev.effective_periodic_batch_sync_stride();
    let h = cfg.hidden_size;
    let hy = &cfg.frontier.hy4;
    let hc = hy.hc_mult.max(1);
    let eps = cfg.rms_norm_eps;
    let launches_start = dev.launch_count();
    let t_total = Instant::now();
    kv.ensure_capacity(dev, seq, start_pos + batch)?;

    let run_embed = scoped.as_ref().is_none_or(|s| s.opts.run_embed);
    let run_lm_head = scoped.as_ref().is_none_or(|s| s.opts.run_lm_head);
    let sync_prof = scoped.as_ref().is_some_and(|s| s.opts.sync_profile);
    let layer_filter = scoped
        .as_ref()
        .and_then(|s| s.opts.layer_indices.as_ref())
        .cloned();
    let capture_hidden = scoped.as_ref().is_some_and(|s| s.opts.capture_layer_hidden);

    // Pre-hash all Engram modules and enqueue a single batched SSD prefetch ahead of layer 0.
    let mut engram_plan: Vec<(
        Vec<u32>,
        Vec<f32>,
        Option<crate::models::arch::offload_table::RowPrefetchHandle>,
    )> = Vec::new();
    let mut engram_layer_map: Vec<Option<usize>> = vec![None; weights.layers.len()];
    if run_embed && weights.per_layer_tok_embd.is_some() {
        let mut e_idx = 0usize;
        for (l, lw) in weights.layers.iter().enumerate() {
            if lw.engram.is_some() {
                let (ids, valid) =
                    hy4_engram_hash(cfg, e_idx, &seq.token_history, tokens, start_pos);
                engram_plan.push((ids, valid, None));
                engram_layer_map[l] = Some(e_idx);
                e_idx += 1;
            }
        }
        if let Some(tbl) = &weights.per_layer_tok_embd {
            for item in &mut engram_plan {
                item.2 = Some(tbl.prefetch_rows_async(item.0.clone(), 1.0));
            }
        }
    }

    if run_embed {
        let t_e = Instant::now();
        hy4_embed_tokens_into_cur(dev, cfg, token_embd, tokens, scratch, tp_dist)?;
        hyperconn::hc_expand_init(dev, &scratch.hy4_cur, &scratch.x, batch, hc, h);
        if sync_prof && let Some(sc) = scoped.as_deref_mut() {
            let _ = dev.sync();
            sc.profile.embed_ms = t_e.elapsed().as_secs_f64() * 1e3;
        }
    }

    let n_eng_cols =
        (hy.engram_ngram_size.saturating_sub(1).max(1) * hy.engram_heads_per_ngram.max(1)).max(1);
    let ple_dim = hy.engram_ple_dim.max(1);

    for (l, lw) in weights.layers.iter().enumerate() {
        if let Some(filter) = &layer_filter
            && !filter.contains(&l)
        {
            continue;
        }
        let l_start = dev.launch_count();
        let l_t0 = Instant::now();
        let mark = |t0: Instant| -> f64 {
            if sync_prof {
                let _ = dev.sync();
                t0.elapsed().as_secs_f64() * 1e3
            } else {
                0.0
            }
        };
        let mut other_ms = 0.0f64;

        if let Some(e_idx) = engram_layer_map[l]
            && let Some(eng) = &lw.engram
        {
            let t_eng = Instant::now();
            let t_eng_mark = Instant::now();
            let (ref ids, ref valid, ref mut handle_opt) = engram_plan[e_idx];
            let mut rows_f32 = if let Some(hnd) = handle_opt.take() {
                hnd.wait()?
            } else if let Some(tbl) = &weights.per_layer_tok_embd {
                tbl.lookup_rows(ids)?
            } else {
                vec![0.0; batch * n_eng_cols * ple_dim]
            };
            hy4_engram_fp8_round_trip(&mut rows_f32, ple_dim);
            let rows_gpu = dev.create_f32(&rows_f32);
            let valid_gpu = dev.create_f32(valid);
            hyperconn::hy4_engram_norm_rows(
                dev,
                &rows_gpu,
                &eng.lookup_norm,
                &valid_gpu,
                &scratch.hy4_engram_normed,
                batch,
                n_eng_cols,
                ple_dim,
            );
            eng.kv.linear(
                dev,
                &scratch.hy4_engram_normed,
                &scratch.hy4_engram_kv,
                &scratch.partial_scratch,
                batch,
            );
            hyperconn::hy4_engram_gate_delta_add(
                dev,
                &mut scratch.x,
                &scratch.hy4_engram_kv,
                &eng.kv_b,
                &eng.gate,
                &eng.pre_gamma,
                &eng.hc_scale,
                &valid_gpu,
                batch,
                hc,
                h,
                n_eng_cols,
            );
            if let Some(p) = prof.as_deref_mut() {
                let _ = dev.sync();
                p.engram_ms += t_eng.elapsed().as_secs_f64() * 1e3;
            }
            other_ms += mark(t_eng_mark);
        }

        // Attention subblock with Identity-Comb HC.
        let t_hc1 = Instant::now();
        let t_mla_mark = Instant::now();
        gpu_hy4_hc_pre(
            dev,
            &scratch.x,
            &lw.hc_attn_fn,
            &lw.hc_attn_scale,
            &lw.hc_attn_base,
            batch,
            hc,
            h,
            eps,
            hy.hc_eps,
            hy.hc_magnitude,
            scratch,
        );
        norm::rms_norm(
            dev,
            &scratch.hy4_cur,
            &lw.mla.attn_norm,
            &scratch.normed,
            batch,
            h,
            eps,
        );
        if let Some(p) = prof.as_deref_mut() {
            let _ = dev.sync();
            p.hc_ms += t_hc1.elapsed().as_secs_f64() * 1e3;
        }

        gpu_forward_hy4_mla(
            dev,
            cfg,
            &lw.mla,
            kv,
            seq,
            l,
            start_pos,
            batch,
            scratch,
            tp_dist,
            prof.as_deref_mut(),
        )?;

        let t_hc2 = Instant::now();
        hyperconn::hy4_hc_post_add(
            dev,
            &scratch.hy4_block_out,
            &scratch.hy4_hc_post,
            &mut scratch.x,
            batch,
            hc,
            h,
        );
        if let Some(p) = prof.as_deref_mut() {
            let _ = dev.sync();
            p.hc_ms += t_hc2.elapsed().as_secs_f64() * 1e3;
        }
        let attn_norm_qkv_ms = mark(t_mla_mark);

        // FFN / Latent MoE subblock with Identity-Comb HC.
        let t_hc3 = Instant::now();
        let t_ffn_norm_mark = Instant::now();
        gpu_hy4_hc_pre(
            dev,
            &scratch.x,
            &lw.hc_ffn_fn,
            &lw.hc_ffn_scale,
            &lw.hc_ffn_base,
            batch,
            hc,
            h,
            eps,
            hy.hc_eps,
            hy.hc_magnitude,
            scratch,
        );
        norm::rms_norm(
            dev,
            &scratch.hy4_cur,
            &lw.ffn_norm,
            &scratch.normed,
            batch,
            h,
            eps,
        );
        if let Some(p) = prof.as_deref_mut() {
            let _ = dev.sync();
            p.hc_ms += t_hc3.elapsed().as_secs_f64() * 1e3;
        }
        let ffn_norm_ms = mark(t_ffn_norm_mark);
        let t_ffn_mark = Instant::now();

        gpu_forward_hy4_ffn(
            dev,
            cfg,
            &lw.ffn,
            lw.swiglu_clamp,
            &lw.ffn_post_norm,
            batch,
            scratch,
            tp_dist,
            prof.as_deref_mut(),
            npu,
        )?;

        let t_hc4 = Instant::now();
        hyperconn::hy4_hc_post_add(
            dev,
            &scratch.hy4_block_out,
            &scratch.hy4_hc_post,
            &mut scratch.x,
            batch,
            hc,
            h,
        );
        if let Some(p) = prof.as_deref_mut() {
            let _ = dev.sync();
            p.hc_ms += t_hc4.elapsed().as_secs_f64() * 1e3;
        }
        let ffn_or_moe_ms = mark(t_ffn_mark);

        if let Some(sc) = scoped.as_deref_mut() {
            if sync_prof {
                let _ = dev.sync();
                sc.profile.layers.push(LayerOpBreakdown {
                    layer_idx: l,
                    layer_kind: if lw.mla.is_swa {
                        "hy4-mla-swa".into()
                    } else if lw.mla.indexer.is_some() {
                        "hy4-mla-kpool".into()
                    } else {
                        "hy4-mla".into()
                    },
                    total_ms: l_t0.elapsed().as_secs_f64() * 1e3,
                    attn_norm_qkv_ms,
                    ffn_norm_ms,
                    ffn_or_moe_ms,
                    other_ms,
                    kernel_launches: dev.launch_count().saturating_sub(l_start),
                    active_bytes: lw.active_gpu_bytes(cfg.n_experts_used),
                    ..Default::default()
                });
            }
            if capture_hidden {
                let host = dev.read_f32(&scratch.x)?;
                let last_off = (batch - 1) * hc * h;
                sc.layer_hidden
                    .push((l, host[last_off..last_off + h].to_vec()));
            }
        }
        if batch > 1
            && let Some(stride) = batch_sync_stride
            && (l + 1).is_multiple_of(stride)
        {
            let _ = dev.sync();
        }
    }

    if run_lm_head {
        let t_head = Instant::now();
        norm::rms_norm_no_weight(dev, &scratch.x, &scratch.normed, batch, hc * h, eps);
        weights.hc_head_fn.linear(
            dev,
            &scratch.normed,
            &scratch.hy4_hc_mixes,
            &scratch.partial_scratch,
            batch,
        );
        hyperconn::hy4_hc_mix_params(
            dev,
            &scratch.hy4_hc_mixes,
            &weights.hc_head_scale,
            &weights.hc_head_base,
            &scratch.hy4_hc_pre,
            None,
            batch,
            hc,
            hy.hc_eps,
            hy.hc_magnitude,
        );
        hyperconn::dsv41_mhc_pre(
            dev,
            &scratch.x,
            &scratch.hy4_hc_pre,
            &scratch.hy4_cur,
            batch,
            hc,
            h,
        );
        norm::rms_norm(
            dev,
            &scratch.hy4_cur,
            output_norm,
            &scratch.hy4_mtp_h,
            batch,
            h,
            eps,
        );

        let vk = verify_k.unwrap_or(1).min(batch).max(1);
        if verify_k.is_some() && vk > 1 {
            scratch.ensure_verify_logits(dev, vk, local_vocab);
            let tail_off = (batch - vk) * h;
            if tail_off > 0 {
                copy_slice(
                    dev,
                    &scratch.hy4_mtp_h,
                    &scratch.hy4_mtp_h,
                    tail_off,
                    0,
                    vk * h,
                );
            }
            if output_head.supports_fwht_q8_1_dp4a(dev) && h.is_multiple_of(32) {
                scratch.ensure_x_q8_1(dev, vk, h);
                output_head.linear_with_q8_1_blocksum(
                    dev,
                    &scratch.hy4_mtp_h,
                    &scratch.verify_logits,
                    &scratch.partial_scratch,
                    &scratch.x_q8_qs,
                    &scratch.x_q8_scales,
                    &scratch.x_q8_sums,
                    vk,
                );
            } else {
                output_head.linear(
                    dev,
                    &scratch.hy4_mtp_h,
                    &scratch.verify_logits,
                    &scratch.partial_scratch,
                    vk,
                );
            }
        } else {
            let last_src_off = (batch - 1) * h;
            copy_slice(
                dev,
                &scratch.hy4_mtp_h,
                &scratch.hy4_cur,
                last_src_off,
                0,
                h,
            );
            if last_src_off > 0 {
                copy_slice(dev, &scratch.hy4_cur, &scratch.hy4_mtp_h, 0, 0, h);
            }
            if output_head.supports_fwht_q8_1_dp4a(dev) && h.is_multiple_of(32) {
                scratch.ensure_x_q8_1(dev, 1, h);
                output_head.linear_with_q8_1_blocksum(
                    dev,
                    &scratch.hy4_cur,
                    &scratch.logits,
                    &scratch.partial_scratch,
                    &scratch.x_q8_qs,
                    &scratch.x_q8_scales,
                    &scratch.x_q8_sums,
                    1,
                );
            } else {
                output_head.linear(
                    dev,
                    &scratch.hy4_cur,
                    &scratch.logits,
                    &scratch.partial_scratch,
                    1,
                );
            }
        }
        if let Some(p) = prof.as_deref_mut() {
            let _ = dev.sync();
            p.lm_head_ms += t_head.elapsed().as_secs_f64() * 1e3;
        }
    }

    if start_pos < seq.token_history.len() {
        seq.token_history.truncate(start_pos);
    }
    seq.token_history.extend_from_slice(tokens);
    seq.seq_len = start_pos + batch;

    if let Some(p) = prof {
        let _ = dev.sync();
        p.total_ms = t_total.elapsed().as_secs_f64() * 1e3;
        p.launches = dev.launch_count().saturating_sub(launches_start);
    }
    Ok(())
}

#[allow(clippy::too_many_arguments)]
pub fn gpu_forward_hy4_flash_mtp_token_gpu(
    dev: &Device,
    cfg: &ModelConfig,
    weights: &Hy4FlashWeights,
    token_embd: &WeightMatrix,
    output_head: &WeightMatrix,
    next_token: u32,
    kv: &mut PagedKvCache,
    seq: &mut SequenceKv,
    pos: usize,
    scratch: &mut ExecutionScratch,
    dist: Option<&DistContext>,
) -> Result<u32> {
    let mtp = weights.mtp.as_ref().ok_or_else(|| {
        ModelError::Unsupported("HY4-Flash model lacks blk.N NextN weights".into())
    })?;
    let tp_dist = dist.filter(|d| d.is_tp());
    let local_vocab = tp_dist
        .filter(|d| d.vocab_sharded)
        .map_or(cfg.vocab_size, |d| d.local_vocab);
    let h = cfg.hidden_size;
    let eps = cfg.rms_norm_eps;
    let kv_layer = cfg.n_layers;
    kv.ensure_capacity(dev, seq, pos + 1)?;

    hy4_embed_tokens_into_cur(dev, cfg, token_embd, &[next_token], scratch, tp_dist)?;
    norm::rms_norm(dev, &scratch.hy4_cur, &mtp.enorm, &scratch.q, 1, h, eps);
    norm::rms_norm(dev, &scratch.hy4_mtp_h, &mtp.hnorm, &scratch.k, 1, h, eps);
    copy_slice(dev, &scratch.q, &scratch.normed, 0, 0, h);
    copy_slice(dev, &scratch.k, &scratch.normed, 0, h, h);
    mtp.eh_proj.linear(
        dev,
        &scratch.normed,
        &scratch.hy4_cur,
        &scratch.partial_scratch,
        1,
    );

    copy_slice(dev, &scratch.hy4_cur, &scratch.residual, 0, 0, h);
    norm::rms_norm(
        dev,
        &scratch.hy4_cur,
        &mtp.mla.attn_norm,
        &scratch.normed,
        1,
        h,
        eps,
    );
    gpu_forward_hy4_mla(
        dev, cfg, &mtp.mla, kv, seq, kv_layer, pos, 1, scratch, tp_dist, None,
    )?;
    add_into(
        dev,
        &scratch.residual,
        &scratch.hy4_block_out,
        &scratch.hy4_cur,
        h,
    );

    copy_slice(dev, &scratch.hy4_cur, &scratch.residual, 0, 0, h);
    norm::rms_norm(
        dev,
        &scratch.hy4_cur,
        &mtp.ffn_norm,
        &scratch.normed,
        1,
        h,
        eps,
    );
    gpu_forward_hy4_ffn(
        dev,
        cfg,
        &mtp.ffn,
        mtp.swiglu_clamp,
        &mtp.ffn_post_norm,
        1,
        scratch,
        tp_dist,
        None,
        None,
    )?;
    add_into(
        dev,
        &scratch.residual,
        &scratch.hy4_block_out,
        &scratch.hy4_cur,
        h,
    );

    norm::rms_norm(
        dev,
        &scratch.hy4_cur,
        &mtp.shared_head_norm,
        &scratch.hy4_mtp_h,
        1,
        h,
        eps,
    );
    if output_head.supports_fwht_q8_1_dp4a(dev) && h.is_multiple_of(32) {
        scratch.ensure_x_q8_1(dev, 1, h);
        output_head.linear_with_q8_1_blocksum(
            dev,
            &scratch.hy4_mtp_h,
            &scratch.logits,
            &scratch.partial_scratch,
            &scratch.x_q8_qs,
            &scratch.x_q8_scales,
            &scratch.x_q8_sums,
            1,
        );
    } else {
        output_head.linear(
            dev,
            &scratch.hy4_mtp_h,
            &scratch.logits,
            &scratch.partial_scratch,
            1,
        );
    }

    if let Some(d) = tp_dist.filter(|d| d.vocab_sharded) {
        sampling::argmax_f32_val_idx(
            dev,
            &scratch.logits,
            &scratch.argmax_out,
            local_vocab,
            d.vocab_offset,
        );
        let pair = dev.read_u32(&scratch.argmax_out)?;
        let (_best_v, best_idx) = d
            .comm
            .all_reduce_argmax(f32::from_bits(pair[0]), pair[1])
            .map_err(|e| ModelError::Unsupported(e.to_string()))?;
        Ok(best_idx)
    } else {
        sampling::argmax_f32(dev, &scratch.logits, &scratch.argmax_out, cfg.vocab_size);
        let tok = dev.read_u32(&scratch.argmax_out)?[0];
        Ok(tok)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::models::config::{FrontierConfig, Hy4FlashConfig, ModelArch, ModelConfig};

    fn engram_test_config() -> ModelConfig {
        let frontier = FrontierConfig {
            hy4: Hy4FlashConfig {
                engram_ngram_size: 3,
                engram_heads_per_ngram: 1,
                engram_pad_token: 9,
                engram_multipliers: vec![1, 1, 1],
                engram_offsets: vec![0, 100],
                engram_vocab_sizes: vec![100, 200],
                engram_token_map: vec![0, 1, 2, 3, 4, 5, 6, 7, 8, 7],
                ..Default::default()
            },
            ..Default::default()
        };
        ModelConfig {
            arch: ModelArch::Hy4Flash,
            n_layers: 1,
            hidden_size: 16,
            intermediate_size: 32,
            expert_intermediate_size: 32,
            n_heads: 1,
            n_kv_heads: 1,
            head_dim: 16,
            vocab_size: 128,
            max_context_len: 256,
            rms_norm_eps: 1e-6,
            rope_theta: 1e4,
            rope_neox: false,
            tie_word_embeddings: false,
            has_qkv_bias: false,
            has_qk_norm: false,
            n_experts: 0,
            n_experts_used: 0,
            frontier,
        }
    }

    #[test]
    fn engram_hash_maps_out_of_table_tokens_like_reference_and_masks_only_pad() {
        let cfg = engram_test_config();
        // pos_start=2, history=[1,2], batch=[pad(9), 3, out-of-table(99)].
        let (ids, valid) = hy4_engram_hash(&cfg, 0, &[1, 2], &[9, 3, 99], 2);
        // Order-2 rolling is XOR of current and previous token; order-3 adds t-2.
        // pad token maps through lookup_table[9] = 7.
        assert_eq!(ids, vec![5, 104, 4, 106, 4, 103]);
        assert_eq!(valid, vec![0.0, 0.0, 1.0, 1.0, 1.0, 1.0]);
    }

    #[test]
    fn engram_fp8_round_trip_matches_per_row_saturation_and_idempotence() {
        // Mirrors `_fp8_round_trip`: per-row scale = amax / 448, quantize E4M3, rescale.
        let input = vec![3.0f32, -1.5, 0.0, 0.25, -0.125, 0.0625];
        let mut rows = input.clone();
        let round_trip_row = |row: &[f32]| -> Vec<f32> {
            let amax = row.iter().fold(0.0f32, |m, &v| m.max(v.abs()));
            let scale = amax.max(1e-12) / 448.0;
            let q = |v: f32| {
                dubu_kv::kv::gdn_checkpoint::fp8_e4m3_decode(
                    dubu_kv::kv::gdn_checkpoint::fp8_e4m3_encode((v / scale).clamp(-448.0, 448.0)),
                ) * scale
            };
            row.iter().map(|&v| q(v)).collect()
        };
        let expected = [round_trip_row(&input[..3]), round_trip_row(&input[3..])];
        super::super::hy4_engram_fp8_round_trip(&mut rows, 3);
        assert_eq!(rows[..3], expected[0][..]);
        assert_eq!(rows[3..], expected[1][..]);
        let mut again = rows.clone();
        super::super::hy4_engram_fp8_round_trip(&mut again, 3);
        assert_eq!(again, rows);
        let mut zeros = vec![0.0f32; 3];
        super::super::hy4_engram_fp8_round_trip(&mut zeros, 3);
        assert!(zeros.iter().all(|&v| v == 0.0));
    }
}
