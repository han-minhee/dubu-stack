use super::*;

use crate::kernels::{Device, GpuBuffer, activation, hyperconn, norm};
use crate::kv::{PagedKvCache, SequenceKv};
use crate::models::arch::{
    copy_slice, dist_pp_recv_residual, dist_pp_send_residual, dist_tp_allreduce_gpu_inplace,
};
use crate::models::config::{ModelArch, ModelConfig, ModelError, Result};
use crate::models::dist::DistContext;
use crate::models::scope::{LayerOpBreakdown, ScopedRunControl};
use crate::models::scratch::{ExecutionScratch, WeightMatrix};
use std::time::Instant;

pub fn gpu_forward_inkling2(
    dev: &Device,
    cfg: &ModelConfig,
    weights: &Inkling2Weights,
    token_embd: &WeightMatrix,
    output_norm: &GpuBuffer,
    output_head: &WeightMatrix,
    tokens: &[u32],
    kv: &mut PagedKvCache,
    seq: &mut SequenceKv,
    start_pos: usize,
    scratch: &mut ExecutionScratch,
) -> Result<Vec<f32>> {
    gpu_forward_inkling2_into_scratch_dist(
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
    )?;
    let out_v = cfg.frontier.inkling2.vocab_unpadded.min(cfg.vocab_size);
    Ok(dev.read_f32(&scratch.logits)?[..out_v].to_vec())
}

#[allow(clippy::too_many_arguments)]
pub(crate) fn gpu_forward_inkling2_into_scratch_dist(
    dev: &Device,
    cfg: &ModelConfig,
    weights: &Inkling2Weights,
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
    gpu_forward_inkling2_into_scratch_dist_npu(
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
pub(crate) fn gpu_forward_inkling2_into_scratch_dist_npu(
    dev: &Device,
    cfg: &ModelConfig,
    weights: &Inkling2Weights,
    token_embd: &WeightMatrix,
    output_norm: &GpuBuffer,
    output_head: &WeightMatrix,
    tokens: &[u32],
    kv: &mut PagedKvCache,
    seq: &mut SequenceKv,
    start_pos: usize,
    scratch: &mut ExecutionScratch,
    dist: Option<&DistContext>,
    npu: Option<&crate::npu::NpuSession>,
) -> Result<()> {
    gpu_forward_inkling2_core(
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
        0,
        npu,
    )
}

#[allow(clippy::too_many_arguments)]
pub(crate) fn gpu_forward_inkling2_verify_last_k_into_scratch(
    dev: &Device,
    cfg: &ModelConfig,
    weights: &Inkling2Weights,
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
    gpu_forward_inkling2_verify_last_k_into_scratch_npu(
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
pub(crate) fn gpu_forward_inkling2_verify_last_k_into_scratch_npu(
    dev: &Device,
    cfg: &ModelConfig,
    weights: &Inkling2Weights,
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
    npu: Option<&crate::npu::NpuSession>,
) -> Result<()> {
    gpu_forward_inkling2_core(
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
        npu,
    )
}

#[allow(clippy::too_many_arguments)]
pub(crate) fn gpu_forward_inkling2_scoped_npu(
    dev: &Device,
    cfg: &ModelConfig,
    weights: &Inkling2Weights,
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
    npu: Option<&crate::npu::NpuSession>,
) -> Result<()> {
    gpu_forward_inkling2_core(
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
        0,
        npu,
    )
}

#[allow(clippy::too_many_arguments)]
pub(super) fn gpu_forward_inkling2_core(
    dev: &Device,
    cfg: &ModelConfig,
    weights: &Inkling2Weights,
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
    npu: Option<&crate::npu::NpuSession>,
) -> Result<()> {
    if kv.config.dtype.uses_fwht() {
        return Err(ModelError::Unsupported(format!(
            "KvDType::{:?} is not supported for Inkling2/Inkling2Loop; use Q8 or F16 to preserve relative-position and gate accuracy",
            kv.config.dtype
        )));
    }

    let t_total = Instant::now();
    let launch_start = dev.launch_count();
    let batch = tokens.len();
    let h = cfg.hidden_size;
    let eps = cfg.rms_norm_eps;
    let ink = &cfg.frontier.inkling2;
    kv.ensure_capacity(dev, seq, start_pos + batch)?;

    let is_tp = dist.is_some_and(|d| d.is_tp());
    let is_pp = dist.is_some_and(|d| d.is_pp());
    let rank = dist.map_or(0, |d| d.rank());
    let world_size = dist.map_or(1, |d| d.world_size());
    let is_loop = ink.n_passes > 1 && ink.core_end > ink.core_start;
    if is_pp && (is_loop || cfg.arch == ModelArch::Inkling2Loop) {
        return Err(ModelError::Unsupported(
            "Pipeline Parallel is not supported for Inkling2Loop recurrent passes; use Tensor Parallel".to_owned(),
        ));
    }

    let run_embed = scoped.as_ref().is_none_or(|s| s.opts.run_embed);
    let run_lm_head = scoped.as_ref().is_none_or(|s| s.opts.run_lm_head);
    let capture_hidden = scoped.as_ref().is_some_and(|s| s.opts.capture_layer_hidden);
    let attn_res_block_size = ink.attn_res_block_size.max(1);
    let ctrl_rank = weights
        .loop_ctrls
        .first()
        .map_or(1, |lc| lc.ctrl_down[0].rows());
    let k_conv = ink.shortconv_kernel.max(2);
    let tp_ws_s = if is_tp { dist.unwrap().world_size() } else { 1 };
    let (init_embed_out, lc_msgs_buf, prelude_cur_buf, final_cur_buf, last_h_buf, mut bank_slots) = {
        let s = scratch.ensure_inkling2_visit(
            dev,
            batch,
            h,
            cfg.n_heads / tp_ws_s,
            cfg.n_kv_heads / tp_ws_s,
            cfg.head_dim,
            ink.n_rel,
            k_conv,
            ctrl_rank,
        );
        (
            s.visit_out_b.clone(),
            s.lc_msgs.clone(),
            s.prelude_cur.clone(),
            s.final_cur.clone(),
            s.last_h.clone(),
            std::mem::take(&mut s.bank_slots),
        )
    };

    let bank_stride = batch * h;
    let flat_min_len = 32 * bank_stride;
    let mut prev_pass_flat = if bank_slots.len() >= 2
        && bank_slots.last().is_some_and(|b| b.len >= flat_min_len)
        && bank_slots[bank_slots.len() - 2].len >= flat_min_len
    {
        bank_slots.pop()
    } else {
        None
    };
    let main_flat = if bank_slots.last().is_some_and(|b| b.len >= flat_min_len) {
        bank_slots.pop()
    } else {
        None
    };
    let mut blocks = DepthBank::with_persistent_flat(main_flat, bank_stride);
    let mut cur = if !run_embed {
        scratch.residual.clone()
    } else if is_pp && rank > 0 {
        let d = dist.unwrap();
        let start_layer = weights.layers.first().map_or(0, |l| l.global_layer_idx);
        let expected_blocks = (0..start_layer)
            .filter(|g| g.is_multiple_of(attn_res_block_size))
            .count();
        for b_idx in 0..expected_blocks {
            let blk_buf = dev.empty_f32(batch * h);
            dist_pp_recv_residual(
                dev,
                &*d.comm,
                rank - 1,
                0x494B_0001 + b_idx as u64,
                &blk_buf,
                scratch,
                batch * h,
            )?;
            blocks.push(dev, blk_buf, batch * h);
        }
        let cur_buf = init_embed_out.clone();
        dist_pp_recv_residual(
            dev,
            &*d.comm,
            rank - 1,
            0x494B_0001 + expected_blocks as u64,
            &cur_buf,
            scratch,
            batch * h,
        )?;
        cur_buf
    } else {
        let t_emb = Instant::now();
        let tok_buf = scratch.upload_tokens_in_place(dev, tokens);
        let raw_emb = last_h_buf.clone();
        if let Some(d) = dist
            && d.vocab_sharded
        {
            token_embd.embed_gather_sharded(
                dev,
                &tok_buf,
                &raw_emb,
                batch,
                d.vocab_offset,
                d.local_vocab,
            );
            dist_tp_allreduce_gpu_inplace(dev, &*d.comm, &raw_emb, scratch, batch * h)?;
        } else {
            token_embd.embed_gather(dev, &tok_buf, &raw_emb, batch);
        }
        let tok_norm = weights.tok_norm.as_ref().ok_or_else(|| {
            ModelError::Unsupported("missing tok_norm on initial Inkling2 stage".to_owned())
        })?;
        norm::rms_norm(dev, &raw_emb, tok_norm, &init_embed_out, batch, h, eps);
        if let Some(sc) = scoped.as_mut() {
            if sc.opts.sync_profile {
                let _ = dev.sync();
                sc.profile.embed_ms = t_emb.elapsed().as_secs_f64() * 1e3;
            }
            sc.profile.active_bytes += token_embd.gpu_bytes();
        }
        init_embed_out
    };

    let tau_host: Vec<f32> = (0..batch)
        .map(|b| {
            let p = (start_pos + b + 1) as f32;
            1.0 + ink.tau_alpha * (p / ink.tau_floor.max(1.0)).max(1.0).ln()
        })
        .collect();
    let tau_gpu = dev.create_f32(&tau_host);

    if !is_loop {
        for (local_l, layer_w) in weights.layers.iter().enumerate() {
            let gl = layer_w.global_layer_idx;
            if let Some(sc) = scoped.as_ref()
                && !sc.should_run_layer(gl)
            {
                continue;
            }
            let layer_t0 = Instant::now();
            let launches_before = dev.launch_count();
            cur = gpu_inkling2_visit(
                dev,
                cfg,
                layer_w,
                gl,
                gl,
                cur,
                &mut blocks,
                &mut bank_slots,
                None,
                None,
                &tau_gpu,
                kv,
                seq,
                start_pos,
                batch,
                scratch,
                dist,
                npu,
            )?;
            let active_bytes = layer_w.gpu_bytes(cfg.n_experts_used);
            if let Some(sc) = scoped.as_mut() {
                sc.profile.active_bytes += active_bytes;
                if sc.opts.sync_profile {
                    let _ = dev.sync();
                    sc.profile.layers.push(LayerOpBreakdown {
                        layer_idx: gl,
                        layer_kind: "inkling2".to_owned(),
                        total_ms: layer_t0.elapsed().as_secs_f64() * 1e3,
                        kernel_launches: dev.launch_count().saturating_sub(launches_before),
                        active_bytes,
                        ..LayerOpBreakdown::default()
                    });
                }
                if capture_hidden {
                    let full = dev.read_f32(&cur)?;
                    let off = (batch - 1) * h;
                    sc.layer_hidden.push((gl, full[off..off + h].to_vec()));
                }
            }
            if batch > 1
                && !scoped.as_ref().is_some_and(|s| s.opts.sync_profile)
                && dev.profile.needs_periodic_batch_sync()
                && (local_l + 1).is_multiple_of(4)
            {
                let _ = dev.sync();
            }
        }
    } else {
        let mut visit = 0usize;
        for (l, layer_w) in weights.layers.iter().enumerate().take(ink.core_start) {
            let gl = layer_w.global_layer_idx;
            let visit_idx = visit;
            visit += 1;
            if let Some(sc) = scoped.as_ref()
                && !sc.should_run_layer(gl)
            {
                continue;
            }
            let layer_t0 = Instant::now();
            let launches_before = dev.launch_count();
            cur = gpu_inkling2_visit(
                dev,
                cfg,
                layer_w,
                visit_idx,
                l,
                cur,
                &mut blocks,
                &mut bank_slots,
                None,
                None,
                &tau_gpu,
                kv,
                seq,
                start_pos,
                batch,
                scratch,
                dist,
                npu,
            )?;
            let active_bytes = layer_w.gpu_bytes(cfg.n_experts_used);
            if let Some(sc) = scoped.as_mut() {
                sc.profile.active_bytes += active_bytes;
                if sc.opts.sync_profile {
                    let _ = dev.sync();
                    sc.profile.layers.push(LayerOpBreakdown {
                        layer_idx: gl,
                        layer_kind: "inkling2".to_owned(),
                        total_ms: layer_t0.elapsed().as_secs_f64() * 1e3,
                        kernel_launches: dev.launch_count().saturating_sub(launches_before),
                        active_bytes,
                        ..LayerOpBreakdown::default()
                    });
                }
                if capture_hidden {
                    let full = dev.read_f32(&cur)?;
                    let off = (batch - 1) * h;
                    sc.layer_hidden.push((gl, full[off..off + h].to_vec()));
                }
            }
            if batch > 1
                && !scoped.as_ref().is_some_and(|s| s.opts.sync_profile)
                && dev.profile.needs_periodic_batch_sync()
                && visit.is_multiple_of(4)
            {
                let _ = dev.sync();
            }
        }
        copy_slice(dev, &cur, &prelude_cur_buf, 0, 0, batch * h);
        let prelude_len = blocks.blocks.len();
        for pass in 0..ink.n_passes {
            // All message queries in a pass use the same prior-pass states.
            let previous = if pass > 0 {
                let mut bank = DepthBank::from_blocks_with_flat(
                    blocks.blocks.get(prelude_len + 1..).unwrap_or(&[]).to_vec(),
                    prev_pass_flat.take(),
                    bank_stride,
                );
                let flat = bank.prepare(dev, &cur, bank_stride);
                let count = bank.blocks.len() + 1;
                prev_pass_flat = bank.take_flat();
                cur = prelude_cur_buf.clone();
                blocks.truncate(prelude_len);
                Some((flat, count))
            } else {
                None
            };
            for ip in ink.core_start..ink.core_end {
                let layer_w = &weights.layers[ip];
                let gl = layer_w.global_layer_idx;
                let visit_idx = visit;
                visit += 1;
                if let Some(sc) = scoped.as_ref()
                    && !sc.should_run_layer(gl)
                {
                    continue;
                }
                let lc = &weights.loop_ctrls[ip - ink.core_start];
                let msgs = previous.as_ref().map(|(flat, count)| {
                    hyperconn::depth_mix(
                        dev,
                        flat,
                        &lc.msg_query,
                        &lc_msgs_buf,
                        *count,
                        4,
                        batch,
                        h,
                        eps,
                    );
                    &lc_msgs_buf
                });
                let layer_t0 = Instant::now();
                let launches_before = dev.launch_count();
                cur = gpu_inkling2_visit(
                    dev,
                    cfg,
                    layer_w,
                    visit_idx,
                    ip,
                    cur,
                    &mut blocks,
                    &mut bank_slots,
                    msgs,
                    if pass > 0 { Some(lc) } else { None },
                    &tau_gpu,
                    kv,
                    seq,
                    start_pos,
                    batch,
                    scratch,
                    dist,
                    npu,
                )?;
                let active_bytes = layer_w.gpu_bytes(cfg.n_experts_used);
                if let Some(sc) = scoped.as_mut() {
                    if pass == 0 {
                        sc.profile.active_bytes += active_bytes;
                    }
                    if sc.opts.sync_profile {
                        let _ = dev.sync();
                        sc.profile.layers.push(LayerOpBreakdown {
                            layer_idx: gl,
                            layer_kind: "inkling2".to_owned(),
                            total_ms: layer_t0.elapsed().as_secs_f64() * 1e3,
                            kernel_launches: dev.launch_count().saturating_sub(launches_before),
                            active_bytes: if pass == 0 { active_bytes } else { 0 },
                            ..LayerOpBreakdown::default()
                        });
                    }
                    if capture_hidden {
                        let full = dev.read_f32(&cur)?;
                        let off = (batch - 1) * h;
                        sc.layer_hidden.push((gl, full[off..off + h].to_vec()));
                    }
                }
                if batch > 1
                    && !scoped.as_ref().is_some_and(|s| s.opts.sync_profile)
                    && dev.profile.needs_periodic_batch_sync()
                    && visit.is_multiple_of(4)
                {
                    let _ = dev.sync();
                }
            }
        }
        for (l, layer_w) in weights
            .layers
            .iter()
            .enumerate()
            .take(cfg.n_layers)
            .skip(ink.core_end)
        {
            let gl = layer_w.global_layer_idx;
            let visit_idx = visit;
            visit += 1;
            if let Some(sc) = scoped.as_ref()
                && !sc.should_run_layer(gl)
            {
                continue;
            }
            let layer_t0 = Instant::now();
            let launches_before = dev.launch_count();
            cur = gpu_inkling2_visit(
                dev,
                cfg,
                layer_w,
                visit_idx,
                l,
                cur,
                &mut blocks,
                &mut bank_slots,
                None,
                None,
                &tau_gpu,
                kv,
                seq,
                start_pos,
                batch,
                scratch,
                dist,
                npu,
            )?;
            let active_bytes = layer_w.gpu_bytes(cfg.n_experts_used);
            if let Some(sc) = scoped.as_mut() {
                sc.profile.active_bytes += active_bytes;
                if sc.opts.sync_profile {
                    let _ = dev.sync();
                    sc.profile.layers.push(LayerOpBreakdown {
                        layer_idx: gl,
                        layer_kind: "inkling2".to_owned(),
                        total_ms: layer_t0.elapsed().as_secs_f64() * 1e3,
                        kernel_launches: dev.launch_count().saturating_sub(launches_before),
                        active_bytes,
                        ..LayerOpBreakdown::default()
                    });
                }
                if capture_hidden {
                    let full = dev.read_f32(&cur)?;
                    let off = (batch - 1) * h;
                    sc.layer_hidden.push((gl, full[off..off + h].to_vec()));
                }
            }
            if batch > 1
                && !scoped.as_ref().is_some_and(|s| s.opts.sync_profile)
                && dev.profile.needs_periodic_batch_sync()
                && visit.is_multiple_of(4)
            {
                let _ = dev.sync();
            }
        }
    }

    if is_pp && rank + 1 < world_size {
        let d = dist.unwrap();
        let n_blocks = blocks.blocks.len();
        for (b_idx, blk) in blocks.blocks.iter().enumerate() {
            dist_pp_send_residual(
                dev,
                &*d.comm,
                rank + 1,
                0x494B_0001 + b_idx as u64,
                blk,
                scratch,
                batch * h,
            )?;
        }
        dist_pp_send_residual(
            dev,
            &*d.comm,
            rank + 1,
            0x494B_0001 + n_blocks as u64,
            &cur,
            scratch,
            batch * h,
        )?;
        if let Some(s) = scratch.inkling2_visit.as_mut() {
            if let Some(f) = blocks.take_flat() {
                bank_slots.push(f);
            }
            if let Some(pf) = prev_pass_flat.take() {
                bank_slots.push(pf);
            }
            s.bank_slots = bank_slots;
        }
        seq.seq_len = start_pos + batch;
        seq.token_history.extend_from_slice(tokens);
        if let Some(sc) = scoped.as_mut() {
            sc.profile.total_ms = t_total.elapsed().as_secs_f64() * 1e3;
            sc.profile.total_kernel_launches = dev.launch_count().saturating_sub(launch_start);
        }
        return Ok(());
    }

    let final_cur = if let Some(orq) = &weights.output_res_query {
        blocks.mix_into(dev, &cur, orq, 1, batch, h, eps, &final_cur_buf);
        final_cur_buf
    } else {
        cur
    };

    if let Some(s) = scratch.inkling2_visit.as_mut() {
        if let Some(f) = blocks.take_flat() {
            bank_slots.push(f);
        }
        if let Some(pf) = prev_pass_flat.take() {
            bank_slots.push(pf);
        }
        s.bank_slots = bank_slots;
    }

    if run_lm_head {
        let t_lm = Instant::now();
        let lm_batch = if verify_k > 0 { verify_k.min(batch) } else { 1 };
        let local_vocab = output_head.rows();
        let logits_dst = if lm_batch > 1 {
            scratch.ensure_verify_logits(dev, lm_batch, local_vocab);
            &scratch.verify_logits
        } else {
            &scratch.logits
        };
        if lm_batch == 1
            && output_head.supports_fwht_q8_1_dp4a(dev)
            && h.is_multiple_of(32)
            && scratch.x_q8_qs.len >= (h / 4).next_multiple_of(4)
            && scratch.x_q8_scales.len >= h / 32
            && scratch.x_q8_sums.len >= h / 32
        {
            copy_slice(dev, &final_cur, &last_h_buf, (batch - 1) * h, 0, h);
            norm::rms_norm_fwht_q8_1_blocksum(
                dev,
                &last_h_buf,
                output_norm,
                &scratch.normed,
                &scratch.x_q8_qs,
                &scratch.x_q8_scales,
                &scratch.x_q8_sums,
                1,
                h,
                eps,
            );
            output_head.linear_prequantized_fwht_q8_1_blocksum(
                dev,
                &scratch.x_q8_qs,
                &scratch.x_q8_scales,
                &scratch.x_q8_sums,
                logits_dst,
            );
        } else if lm_batch == 1
            && h.is_multiple_of(32)
            && scratch.x_q8_qs.len.is_multiple_of(4)
            && h / 32 <= scratch.x_q8_scales.len
            && output_head.can_gemv_q8_0_b1()
            && crate::models::scratch::use_dp4a_unfused_gemv(dev)
            && dev.supports_f16
        {
            norm::rms_norm_to_q8_1_offset(
                dev,
                &final_cur,
                (batch - 1) * h,
                output_norm,
                None,
                &scratch.x_q8_qs,
                &scratch.x_q8_scales,
                1,
                h,
                eps,
            );
            if !output_head.linear_prequantized_q8_1(
                dev,
                &scratch.x_q8_qs,
                &scratch.x_q8_scales,
                logits_dst,
            ) {
                copy_slice(dev, &final_cur, &last_h_buf, (batch - 1) * h, 0, h);
                norm::rms_norm(dev, &last_h_buf, output_norm, &scratch.normed, 1, h, eps);
                output_head.linear_with_q8_1_blocksum(
                    dev,
                    &scratch.normed,
                    logits_dst,
                    &scratch.partial_scratch,
                    &scratch.x_q8_qs,
                    &scratch.x_q8_scales,
                    &scratch.x_q8_sums,
                    1,
                );
            }
        } else {
            copy_slice(
                dev,
                &final_cur,
                &last_h_buf,
                (batch - lm_batch) * h,
                0,
                lm_batch * h,
            );
            norm::rms_norm(
                dev,
                &last_h_buf,
                output_norm,
                &scratch.normed,
                lm_batch,
                h,
                eps,
            );
            output_head.linear_with_q8_1_blocksum(
                dev,
                &scratch.normed,
                logits_dst,
                &scratch.partial_scratch,
                &scratch.x_q8_qs,
                &scratch.x_q8_scales,
                &scratch.x_q8_sums,
                lm_batch,
            );
        }
        let vocab_offset = if is_tp {
            dist.filter(|d| d.vocab_sharded)
                .map_or(0, |d| d.vocab_offset)
        } else {
            0
        };
        let valid_global = ink.vocab_unpadded.min(cfg.vocab_size);
        let local_valid = valid_global.saturating_sub(vocab_offset).min(local_vocab);
        if local_valid < local_vocab || cfg.frontier.final_logit_softcap > 0.0 {
            activation::softcap_masked_batched(
                dev,
                logits_dst,
                lm_batch,
                local_vocab,
                local_valid,
                cfg.frontier.final_logit_softcap,
            );
        }
        if let Some(sc) = scoped.as_mut() {
            if sc.opts.sync_profile {
                let _ = dev.sync();
                sc.profile.lm_head_ms = t_lm.elapsed().as_secs_f64() * 1e3;
            }
            sc.profile.active_bytes += output_head.gpu_bytes();
        }
    } else {
        copy_slice(dev, &final_cur, &scratch.residual, 0, 0, batch * h);
    }

    seq.seq_len = start_pos + batch;
    seq.token_history.extend_from_slice(tokens);
    if let Some(sc) = scoped.as_mut() {
        sc.profile.total_ms = t_total.elapsed().as_secs_f64() * 1e3;
        sc.profile.total_kernel_launches = dev.launch_count().saturating_sub(launch_start);
    }
    Ok(())
}
