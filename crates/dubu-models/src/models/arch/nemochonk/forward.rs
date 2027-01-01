use super::*;

use super::{copy_slice, linear_blocksum, tp_allreduce_f32_inplace};
use crate::models::config::{ModelConfig, Result};
use crate::models::dist::DistContext;
use crate::models::lora::LoraRuntimeContext;
use crate::models::scope::{LayerOpBreakdown, ScopedRunControl};
use crate::models::scratch::{ExecutionScratch, WeightMatrix};
use dubu_kernels::kernels::{Device, GpuBuffer, hyperconn, norm};
use dubu_kv::kv::{PagedKvCache, SequenceKv};
use std::time::Instant;

#[allow(clippy::too_many_arguments)]
pub fn gpu_forward_nemochonk_verify_last_k_into_scratch_dist(
    dev: &Device,
    cfg: &ModelConfig,
    weights: &NemoChonkWeights,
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
    gpu_forward_nemochonk_core(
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
        verify_k,
        None,
    )
}

#[allow(clippy::too_many_arguments)]
pub fn gpu_forward_nemochonk_into_scratch_with_lora_dist_npu(
    dev: &Device,
    cfg: &ModelConfig,
    weights: &NemoChonkWeights,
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
    npu: Option<&dubu_npu::npu::NpuSession>,
) -> Result<()> {
    gpu_forward_nemochonk_core(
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
        1,
        npu,
    )
}

#[allow(clippy::too_many_arguments)]
pub fn gpu_forward_nemochonk_into_scratch_dist(
    dev: &Device,
    cfg: &ModelConfig,
    weights: &NemoChonkWeights,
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
    gpu_forward_nemochonk_core(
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
        1,
        None,
    )
}

#[allow(clippy::too_many_arguments)]
pub fn gpu_forward_nemochonk_into_scratch_with_lora_dist(
    dev: &Device,
    cfg: &ModelConfig,
    weights: &NemoChonkWeights,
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
) -> Result<()> {
    gpu_forward_nemochonk_core(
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
        1,
        None,
    )
}

#[allow(clippy::too_many_arguments)]
pub fn gpu_forward_nemochonk_scoped(
    dev: &Device,
    cfg: &ModelConfig,
    weights: &NemoChonkWeights,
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
    gpu_forward_nemochonk_core(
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
        None,
        1,
        None,
    )
}

#[allow(clippy::too_many_arguments)]
pub fn gpu_forward_nemochonk_scoped_with_lora(
    dev: &Device,
    cfg: &ModelConfig,
    weights: &NemoChonkWeights,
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
) -> Result<()> {
    gpu_forward_nemochonk_core(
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
        1,
        None,
    )
}

#[allow(clippy::too_many_arguments)]
pub fn gpu_forward_nemochonk_scoped_with_lora_npu(
    dev: &Device,
    cfg: &ModelConfig,
    weights: &NemoChonkWeights,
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
    gpu_forward_nemochonk_core(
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
        1,
        npu,
    )
}

#[allow(clippy::too_many_arguments)]
pub(super) fn gpu_forward_nemochonk_core(
    dev: &Device,
    cfg: &ModelConfig,
    weights: &NemoChonkWeights,
    token_embd: &WeightMatrix,
    output_norm: &GpuBuffer,
    output_head: &WeightMatrix,
    tokens: &[u32],
    kv: &mut PagedKvCache,
    seq: &mut SequenceKv,
    start_pos: usize,
    scratch: &mut ExecutionScratch,
    dist: Option<&DistContext>,
    scoped: Option<&mut ScopedRunControl<'_>>,
    lora: Option<LoraRuntimeContext<'_>>,
    verify_k: usize,
    npu: Option<&dubu_npu::npu::NpuSession>,
) -> Result<()> {
    let mut scoped = scoped;
    let batch = tokens.len();
    let npu_prefill = npu.filter(|n| {
        batch > 1
            && batch >= n.config.effective_prefill_min_batch()
            && lora.is_none()
            && n.supports_f16_gemm()
    });
    let graph_enabled =
        dubu_kernels::kernels::env::env_bool("DUBU_NEMOCHONK_GPU_GRAPH", dev.recipe_gpu_graph());
    let batch_sync_stride = dev.effective_periodic_batch_sync_stride();
    if batch == 0 {
        return Ok(());
    }
    kv.ensure_capacity(dev, seq, start_pos + batch)?;
    let nc = &cfg.frontier.nemochonk;
    let h = cfg.hidden_size;
    let hc = nc.hc_mult.max(1);
    let eps = cfg.rms_norm_eps;
    let tp_dist = dist.filter(|d| d.is_tp());
    let pp_non_first = dist.is_some_and(|d| d.is_pp() && d.rank() > 0);
    let pp_non_last = dist.is_some_and(|d| d.is_pp() && d.rank() + 1 < d.world_size());
    let run_embed = scoped.as_ref().is_none_or(|s| s.opts.run_embed);
    let run_lm_head = scoped.as_ref().is_none_or(|s| s.opts.run_lm_head);
    let sync_prof = scoped.as_ref().is_some_and(|s| s.opts.sync_profile);
    let capture_hidden = scoped.as_ref().is_some_and(|s| s.opts.capture_layer_hidden);
    let launches_start = dev.launch_count();
    let t_total = Instant::now();

    if run_embed && !pp_non_first {
        let t0 = Instant::now();
        if let Some(d) = tp_dist.filter(|d| d.vocab_sharded) {
            let tok_buf = scratch.upload_tokens_in_place(dev, tokens);
            token_embd.embed_gather_sharded(
                dev,
                &tok_buf,
                &scratch.x,
                batch,
                d.vocab_offset,
                d.local_vocab,
            );
            tp_allreduce_f32_inplace(
                dev,
                Some(d),
                &scratch.x,
                &mut scratch.mm_comm_bf16_tx,
                &mut scratch.mm_comm_bf16_rx,
                &mut scratch.mm_comm_bf16_tx_host,
                batch * h,
            )?;
        } else {
            token_embd.embed_gather_tokens(dev, tokens, &scratch.x);
        }
        if let Some(sc) = scoped.as_mut() {
            sc.record_embed_hidden(dev, &scratch.x, batch, h)?;
        }
        hyperconn::hc_expand_init(dev, &scratch.x, &scratch.residual, batch, hc, h);
        if let Some(sc) = scoped.as_mut() {
            if sc.opts.sync_profile {
                let _ = dev.sync();
                sc.profile.embed_ms = t0.elapsed().as_secs_f64() * 1e3;
            }
            sc.profile.active_bytes +=
                (token_embd.gpu_bytes() / (cfg.vocab_size.max(1) as u64)) * (batch as u64);
        }
    } else if pp_non_first && let Some(d) = dist {
        const PP_TAG_NEMOCHONK: u64 = 0x4E43_0001;
        let res_buf = scratch.residual.clone();
        crate::models::arch::dist_pp_recv_residual(
            dev,
            &*d.comm,
            d.rank() - 1,
            PP_TAG_NEMOCHONK,
            &res_buf,
            scratch,
            batch * hc * h,
        )?;
    }

    let filter = scoped
        .as_ref()
        .and_then(|s| s.opts.layer_indices.as_deref());

    if batch == 1 {
        seq.sync_gpu_graph_gen(scratch.byte_len());
    }
    for layer in &weights.layers {
        let gl = layer.global_layer_idx;
        if let Some(allowed) = filter
            && !allowed.contains(&gl)
        {
            continue;
        }
        let l_start = dev.launch_count();
        let t_layer = Instant::now();
        let is_gdp = matches!(layer.attn, NemoChonkAttnWeights::Gdp { .. });
        let layer_kind = if is_gdp { "gdp" } else { "mqa-dsa" };

        let can_graph_base = batch == 1
            && dev.supports_graph_capture()
            && graph_enabled
            && !seq.gpu_graph_disabled
            && !capture_hidden
            && scoped.is_none()
            && lora.is_none()
            && !sync_prof;
        let can_graph_gdp = can_graph_base && is_gdp && tp_dist.is_none();
        let can_graph_tp2 = can_graph_base
            && tp_dist.is_some_and(|d| d.comm.transport_name() != "inproc")
            && !matches!(
                &layer.ffn,
                Some(NemoChonkFfnWeights::LatentMoe {
                    up_exps: PackedMoeProj::HostSpilled(_),
                    ..
                }) | Some(NemoChonkFfnWeights::LatentMoe {
                    down_exps: PackedMoeProj::HostSpilled(_),
                    ..
                })
            );
        let run_shortcut_and_attn_norm = |scratch: &mut ExecutionScratch,
                                          can_emit_attn_fwht: bool|
         -> Option<GpuBuffer> {
            // Read shortcut MoE stream FIRST so `attn_norm`'s FWHT Q8_1 stays hot in `x_q8_*`.
            let shortcut_norm = match &layer.ffn {
                Some(NemoChonkFfnWeights::LatentMoe {
                    hc_moe_read: Some(moe_r),
                    pre_exp_norm: Some(pre_n),
                    ..
                }) => {
                    ExecutionScratch::ensure_gpu_f32(dev, &mut scratch.hy4_cur, batch * h);
                    if batch == 1
                        && (h <= 4096 || (h <= 8192 && dev.profile.max_shared_mem_bytes >= 32_896))
                    {
                        scratch.ensure_x_q8_1(dev, 1, h);
                        hyperconn::wide_res_read_rms_norm_fwht_q8_1_blocksum(
                            dev,
                            &scratch.residual,
                            moe_r,
                            pre_n,
                            &scratch.hy4_cur,
                            &scratch.x_q8_qs,
                            &scratch.x_q8_scales,
                            &scratch.x_q8_sums,
                            h,
                            hc,
                            eps,
                            false,
                        );
                    } else {
                        ExecutionScratch::ensure_gpu_f32(
                            dev,
                            &mut scratch.hy4_block_out,
                            batch * h,
                        );
                        hyperconn::wide_res_read(
                            dev,
                            &scratch.residual,
                            moe_r,
                            &scratch.hy4_block_out,
                            batch,
                            h,
                            hc,
                        );
                        norm::rms_norm(
                            dev,
                            &scratch.hy4_block_out,
                            pre_n,
                            &scratch.hy4_cur,
                            batch,
                            h,
                            eps,
                        );
                    }
                    Some(scratch.hy4_cur.clone())
                }
                _ => None,
            };
            if batch == 1
                && (h <= 4096 || (h <= 8192 && dev.profile.max_shared_mem_bytes >= 32_896))
            {
                scratch.ensure_x_q8_1(dev, 1, h);
                hyperconn::wide_res_read_rms_norm_fwht_q8_1_blocksum(
                    dev,
                    &scratch.residual,
                    &layer.hc_attn_read,
                    &layer.attn_norm,
                    &scratch.normed,
                    &scratch.x_q8_qs,
                    &scratch.x_q8_scales,
                    &scratch.x_q8_sums,
                    h,
                    hc,
                    eps,
                    can_emit_attn_fwht,
                );
            } else {
                hyperconn::wide_res_read(
                    dev,
                    &scratch.residual,
                    &layer.hc_attn_read,
                    &scratch.x,
                    batch,
                    h,
                    hc,
                );
                norm::rms_norm(
                    dev,
                    &scratch.x,
                    &layer.attn_norm,
                    &scratch.normed,
                    batch,
                    h,
                    eps,
                );
            }
            shortcut_norm
        };
        let can_emit_attn_fwht_top = batch == 1
            && h <= 8192
            && h.is_multiple_of(32)
            && dev.supports_native_dp4a
            && dev.supports_f16
            && dev.has_fixed_plane_dim(32)
            && matches!(
                &layer.attn,
                NemoChonkAttnWeights::Gdp { wq, .. } | NemoChonkAttnWeights::Mqa { wq, .. }
                    if wq.expects_fwht_input()
            );
        if can_graph_tp2
            && let Some(d_tp) = tp_dist
            && let (Some(ffn), Some(ffn_norm), Some(hc_r), Some(hc_w), Some(hc_m)) = (
                &layer.ffn,
                &layer.ffn_norm,
                &layer.hc_ffn_read,
                &layer.hc_ffn_write,
                &layer.hc_ffn_mix,
            )
        {
            let has_shortcut = matches!(
                ffn,
                NemoChonkFfnWeights::LatentMoe {
                    hc_moe_read: Some(_),
                    pre_exp_norm: Some(_),
                    ..
                }
            );
            if has_shortcut {
                ExecutionScratch::ensure_gpu_f32(dev, &mut scratch.hy4_cur, h);
            }
            let attn_res_buf = scratch.ffn_out.clone();
            let attn_res_written = if let NemoChonkAttnWeights::Gdp {
                wq,
                wk,
                wv,
                wg,
                wo,
                ssm_conv1d,
                ssm_alpha,
                ssm_beta,
                ssm_a,
                ssm_dt_b,
                ssm_norm,
                n_heads_local,
                d_k,
                d_v,
                r_steps,
                conv_k,
            } = &layer.attn
            {
                let gkey_a = 0x21000usize | gl;
                let _ = crate::models::arch::graph::run_or_capture_gpu_graph(
                    dev,
                    seq,
                    scratch,
                    &format!("nemochonk tp2 L{gl} gdp-a"),
                    gkey_a,
                    |_| 0,
                    |_| {},
                    |seq, scratch| {
                        let _ = run_shortcut_and_attn_norm(scratch, can_emit_attn_fwht_top);
                        let normed_buf = scratch.normed.clone();
                        attn::gpu_forward_nemochonk_gdp_body(
                            dev,
                            cfg,
                            gl,
                            wq,
                            wk,
                            wv,
                            wg,
                            wo,
                            ssm_conv1d,
                            ssm_alpha,
                            ssm_beta,
                            ssm_a,
                            ssm_dt_b,
                            ssm_norm,
                            *n_heads_local,
                            *d_k,
                            *d_v,
                            *r_steps,
                            *conv_k,
                            &normed_buf,
                            can_emit_attn_fwht_top,
                            &attn_res_buf,
                            seq,
                            1,
                            scratch,
                        )
                    },
                )?;
                #[cfg(all(feature = "hip", target_os = "linux"))]
                let attn_res_written =
                    match dubu_dist::dist::hiprtc::try_dist_exchange_bf16_nemochonk_wide_res_write_hip(
                        dev,
                        &d_tp.comm,
                        &scratch.residual,
                        &layer.hc_attn_mix,
                        &layer.hc_attn_write,
                        &attn_res_buf,
                        1,
                        h,
                        hc,
                    ) {
                        Ok(Some(true)) => true,
                        Ok(Some(false)) | Ok(None) => false,
                        Err(e) => return Err(crate::models::config::ModelError::Unsupported(e)),
                    };
                #[cfg(not(all(feature = "hip", target_os = "linux")))]
                let attn_res_written = false;
                if !attn_res_written {
                    tp_allreduce_f32_inplace(
                        dev,
                        Some(d_tp),
                        &attn_res_buf,
                        &mut scratch.mm_comm_bf16_tx,
                        &mut scratch.mm_comm_bf16_rx,
                        &mut scratch.mm_comm_bf16_tx_host,
                        h,
                    )?;
                }
                attn_res_written
            } else {
                let _ = run_shortcut_and_attn_norm(scratch, can_emit_attn_fwht_top);
                let normed_buf = scratch.normed.clone();
                gpu_forward_nemochonk_attn(
                    dev,
                    cfg,
                    gl,
                    &layer.attn,
                    &normed_buf,
                    can_emit_attn_fwht_top,
                    &attn_res_buf,
                    kv,
                    seq,
                    start_pos,
                    1,
                    scratch,
                    Some(d_tp),
                    None,
                    None,
                )?;
                false
            };
            let shortcut_opt = has_shortcut.then(|| scratch.hy4_cur.clone());
            ffn::gpu_forward_nemochonk_ffn_tp2_graphed(
                dev,
                cfg,
                gl,
                &layer.hc_attn_mix,
                &layer.hc_attn_write,
                attn_res_written,
                ffn,
                ffn_norm,
                hc_r,
                hc_w,
                hc_m,
                shortcut_opt.as_ref(),
                seq,
                scratch,
                d_tp,
            )?;
            continue;
        }
        let run_gdp_or_full = |seq: &mut SequenceKv,
                               scratch: &mut ExecutionScratch,
                               scoped_opt: Option<&mut ScopedRunControl<'_>>|
         -> Result<(f64, f64, f64)> {
            let t0 = Instant::now();
            let can_emit_attn_fwht = batch == 1
                && h <= 8192
                && h.is_multiple_of(32)
                && dev.supports_native_dp4a
                && dev.supports_f16
                && dev.has_fixed_plane_dim(32)
                && matches!(
                    &layer.attn,
                    NemoChonkAttnWeights::Gdp { wq, .. } | NemoChonkAttnWeights::Mqa { wq, .. }
                        if wq.expects_fwht_input()
                );
            // Read shortcut MoE stream FIRST so `attn_norm`'s FWHT Q8_1 stays hot in `x_q8_*`.
            let shortcut_norm = match &layer.ffn {
                Some(NemoChonkFfnWeights::LatentMoe {
                    hc_moe_read: Some(moe_r),
                    pre_exp_norm: Some(pre_n),
                    ..
                }) => {
                    ExecutionScratch::ensure_gpu_f32(dev, &mut scratch.hy4_cur, batch * h);
                    if batch == 1
                        && (h <= 4096 || (h <= 8192 && dev.profile.max_shared_mem_bytes >= 32_896))
                    {
                        scratch.ensure_x_q8_1(dev, 1, h);
                        hyperconn::wide_res_read_rms_norm_fwht_q8_1_blocksum(
                            dev,
                            &scratch.residual,
                            moe_r,
                            pre_n,
                            &scratch.hy4_cur,
                            &scratch.x_q8_qs,
                            &scratch.x_q8_scales,
                            &scratch.x_q8_sums,
                            h,
                            hc,
                            eps,
                            false,
                        );
                    } else {
                        ExecutionScratch::ensure_gpu_f32(
                            dev,
                            &mut scratch.hy4_block_out,
                            batch * h,
                        );
                        hyperconn::wide_res_read(
                            dev,
                            &scratch.residual,
                            moe_r,
                            &scratch.hy4_block_out,
                            batch,
                            h,
                            hc,
                        );
                        norm::rms_norm(
                            dev,
                            &scratch.hy4_block_out,
                            pre_n,
                            &scratch.hy4_cur,
                            batch,
                            h,
                            eps,
                        );
                    }
                    Some(scratch.hy4_cur.clone())
                }
                _ => None,
            };
            if batch == 1
                && (h <= 4096 || (h <= 8192 && dev.profile.max_shared_mem_bytes >= 32_896))
            {
                scratch.ensure_x_q8_1(dev, 1, h);
                hyperconn::wide_res_read_rms_norm_fwht_q8_1_blocksum(
                    dev,
                    &scratch.residual,
                    &layer.hc_attn_read,
                    &layer.attn_norm,
                    &scratch.normed,
                    &scratch.x_q8_qs,
                    &scratch.x_q8_scales,
                    &scratch.x_q8_sums,
                    h,
                    hc,
                    eps,
                    can_emit_attn_fwht,
                );
            } else {
                hyperconn::wide_res_read(
                    dev,
                    &scratch.residual,
                    &layer.hc_attn_read,
                    &scratch.x,
                    batch,
                    h,
                    hc,
                );
                norm::rms_norm(
                    dev,
                    &scratch.x,
                    &layer.attn_norm,
                    &scratch.normed,
                    batch,
                    h,
                    eps,
                );
            }
            if sync_prof {
                let _ = dev.sync();
            }
            let attn_norm_ms = t0.elapsed().as_secs_f64() * 1e3;

            let t1 = Instant::now();
            let normed_buf = scratch.normed.clone();
            let attn_res_buf = scratch.ffn_out.clone();
            let mut scoped_opt = scoped_opt;
            gpu_forward_nemochonk_attn(
                dev,
                cfg,
                gl,
                &layer.attn,
                &normed_buf,
                can_emit_attn_fwht,
                &attn_res_buf,
                kv,
                seq,
                start_pos,
                batch,
                scratch,
                tp_dist,
                lora,
                scoped_opt.as_deref_mut(),
            )?;
            hyperconn::wide_res_write_inplace(
                dev,
                &scratch.residual,
                &layer.hc_attn_mix,
                &layer.hc_attn_write,
                &attn_res_buf,
                batch,
                h,
                hc,
            );
            if sync_prof {
                let _ = dev.sync();
            }
            let attn_ms = t1.elapsed().as_secs_f64() * 1e3;

            let t2 = Instant::now();
            if let (Some(ffn), Some(ffn_norm), Some(hc_r), Some(hc_w), Some(hc_m)) = (
                &layer.ffn,
                &layer.ffn_norm,
                &layer.hc_ffn_read,
                &layer.hc_ffn_write,
                &layer.hc_ffn_mix,
            ) {
                let run_ffn_1n = |scratch: &mut ExecutionScratch,
                                  scoped_opt: Option<&mut ScopedRunControl<'_>>|
                 -> Result<()> {
                    let can_emit_ffn_fwht = batch == 1
                        && h <= 8192
                        && h.is_multiple_of(32)
                        && dev.supports_native_dp4a
                        && dev.supports_f16
                        && dev.has_fixed_plane_dim(32)
                        && match ffn {
                            NemoChonkFfnWeights::Dense { up, .. } => up.expects_fwht_input(),
                            NemoChonkFfnWeights::LatentMoe { shexp_up, .. } => {
                                shexp_up.expects_fwht_input()
                            }
                        };
                    if batch == 1
                        && (h <= 4096 || (h <= 8192 && dev.profile.max_shared_mem_bytes >= 32_896))
                    {
                        scratch.ensure_x_q8_1(dev, 1, h);
                        hyperconn::wide_res_read_rms_norm_fwht_q8_1_blocksum(
                            dev,
                            &scratch.residual,
                            hc_r,
                            ffn_norm,
                            &scratch.normed,
                            &scratch.x_q8_qs,
                            &scratch.x_q8_scales,
                            &scratch.x_q8_sums,
                            h,
                            hc,
                            eps,
                            can_emit_ffn_fwht,
                        );
                    } else {
                        hyperconn::wide_res_read(
                            dev,
                            &scratch.residual,
                            hc_r,
                            &scratch.x,
                            batch,
                            h,
                            hc,
                        );
                        norm::rms_norm(dev, &scratch.x, ffn_norm, &scratch.normed, batch, h, eps);
                    }
                    let normed_ffn_buf = scratch.normed.clone();
                    let ffn_out = scratch.ffn_out.clone();
                    gpu_forward_nemochonk_ffn(
                        dev,
                        cfg,
                        gl,
                        ffn,
                        &normed_ffn_buf,
                        can_emit_ffn_fwht,
                        shortcut_norm.as_ref(),
                        &ffn_out,
                        batch,
                        scratch,
                        tp_dist,
                        lora,
                        scoped_opt,
                        npu_prefill,
                    )?;
                    hyperconn::wide_res_write_inplace(
                        dev,
                        &scratch.residual,
                        hc_m,
                        hc_w,
                        &ffn_out,
                        batch,
                        h,
                        hc,
                    );
                    Ok(())
                };
                let ffn_spilled = matches!(
                    ffn,
                    NemoChonkFfnWeights::LatentMoe {
                        up_exps: PackedMoeProj::HostSpilled(_),
                        ..
                    } | NemoChonkFfnWeights::LatentMoe {
                        down_exps: PackedMoeProj::HostSpilled(_),
                        ..
                    }
                );
                if can_graph_base && !is_gdp && tp_dist.is_none() && !ffn_spilled {
                    let gkey_mqa_ffn = 0x25000usize | gl;
                    let _ = crate::models::arch::graph::run_or_capture_gpu_graph_no_seq(
                        dev,
                        seq,
                        scratch,
                        &format!("nemochonk mqa-ffn L{gl}"),
                        gkey_mqa_ffn,
                        |scratch| run_ffn_1n(scratch, None),
                    )?;
                } else {
                    run_ffn_1n(scratch, scoped_opt)?;
                }
            }
            if sync_prof {
                let _ = dev.sync();
            }
            let ffn_ms = t2.elapsed().as_secs_f64() * 1e3;
            Ok((attn_norm_ms, attn_ms, ffn_ms))
        };
        let (attn_norm_ms, attn_ms, ffn_ms) = if can_graph_gdp {
            let gkey = 0x20000usize | gl;
            crate::models::arch::graph::run_or_capture_gpu_graph(
                dev,
                seq,
                scratch,
                &format!("nemochonk L{gl}"),
                gkey,
                |_| 0,
                |_| {},
                |seq, scratch| run_gdp_or_full(seq, scratch, None),
            )?
            .unwrap_or((0.0, 0.0, 0.0))
        } else {
            run_gdp_or_full(seq, scratch, scoped.as_deref_mut())?
        };

        if batch > 1
            && let Some(stride) = batch_sync_stride
            && (gl + 1).is_multiple_of(stride)
        {
            let _ = dev.sync();
        }
        if capture_hidden {
            hyperconn::wide_res_read(
                dev,
                &scratch.residual,
                &weights.hc_head_read,
                &scratch.x,
                batch,
                h,
                hc,
            );
            let host = dev.read_f32(&scratch.x)?;
            let last_start = (batch - 1) * h;
            if let Some(sc) = scoped.as_mut() {
                sc.layer_hidden
                    .push((gl, host[last_start..last_start + h].to_vec()));
            }
        }
        if let Some(sc) = scoped.as_mut() {
            let launches = dev.launch_count().saturating_sub(l_start);
            let layer_active = layer.active_decode_bytes(cfg.n_experts_used);
            sc.profile.active_bytes += layer_active;
            sc.profile.layers.push(LayerOpBreakdown {
                layer_idx: gl,
                layer_kind: layer_kind.to_owned(),
                total_ms: t_layer.elapsed().as_secs_f64() * 1e3,
                attn_norm_qkv_ms: attn_norm_ms,
                attn_ms,
                ffn_or_moe_ms: ffn_ms,
                kernel_launches: launches,
                active_bytes: layer_active,
                ..Default::default()
            });
        }
    }

    if pp_non_last && let Some(d) = dist {
        const PP_TAG_NEMOCHONK: u64 = 0x4E43_0001;
        let res_buf = scratch.residual.clone();
        crate::models::arch::dist_pp_send_residual(
            dev,
            &*d.comm,
            d.rank() + 1,
            PP_TAG_NEMOCHONK,
            &res_buf,
            scratch,
            batch * hc * h,
        )?;
    }

    if run_lm_head && !pp_non_last {
        let t_head = Instant::now();
        let k = verify_k.clamp(1, batch);
        if k == 1
            && batch == 1
            && h <= 8192
            && h.is_multiple_of(32)
            && output_head.supports_fwht_q8_1_dp4a(dev)
            && dev.has_fixed_plane_dim(32)
            && (h <= 4096 || dev.profile.max_shared_mem_bytes >= 32_896)
        {
            scratch.ensure_x_q8_1(dev, 1, h);
            ExecutionScratch::ensure_gpu_f32(dev, &mut scratch.normed, h);
            hyperconn::wide_res_read_rms_norm_fwht_q8_1_blocksum(
                dev,
                &scratch.residual,
                &weights.hc_head_read,
                output_norm,
                &scratch.normed,
                &scratch.x_q8_qs,
                &scratch.x_q8_scales,
                &scratch.x_q8_sums,
                h,
                hc,
                eps,
                true,
            );
            let logits_buf = scratch.logits.clone();
            if !output_head.linear_prequantized_fwht_q8_1_blocksum(
                dev,
                &scratch.x_q8_qs,
                &scratch.x_q8_scales,
                &scratch.x_q8_sums,
                &logits_buf,
            ) {
                let head_in = scratch.normed.clone();
                linear_blocksum(dev, scratch, output_head, &head_in, &logits_buf, 1);
            }
        } else {
            ExecutionScratch::ensure_gpu_f32(dev, &mut scratch.x, k * hc * h);
            ExecutionScratch::ensure_gpu_f32(dev, &mut scratch.hy4_cur, k * h);
            ExecutionScratch::ensure_gpu_f32(dev, &mut scratch.normed, k * h);
            let last_streams = scratch.x.clone();
            let last_in = scratch.hy4_cur.clone();
            copy_slice(
                dev,
                &scratch.residual,
                &last_streams,
                (batch - k) * hc * h,
                0,
                k * hc * h,
            );
            hyperconn::wide_res_read(
                dev,
                &last_streams,
                &weights.hc_head_read,
                &last_in,
                k,
                h,
                hc,
            );
            norm::rms_norm(dev, &last_in, output_norm, &scratch.normed, k, h, eps);
            let head_in = scratch.normed.clone();
            let logits_buf = if k == 1 {
                scratch.logits.clone()
            } else {
                scratch.ensure_verify_logits(dev, k, output_head.rows());
                scratch.verify_logits.clone()
            };
            linear_blocksum(dev, scratch, output_head, &head_in, &logits_buf, k);
        }
        if let Some(sc) = scoped.as_mut() {
            if sc.opts.sync_profile {
                let _ = dev.sync();
                sc.profile.lm_head_ms = t_head.elapsed().as_secs_f64() * 1e3;
            }
            sc.profile.active_bytes += output_head.gpu_bytes();
        }
    }

    seq.seq_len = start_pos + batch;

    if let Some(sc) = scoped {
        if sc.opts.sync_profile {
            let _ = dev.sync();
        }
        sc.profile.total_ms = t_total.elapsed().as_secs_f64() * 1e3;
        sc.profile.total_kernel_launches = dev.launch_count().saturating_sub(launches_start);
    }

    Ok(())
}
