mod attn;
mod ffn;
mod lm_head;

use super::super::*;
use super::{all_reduce_mm_comm_inplace, exchange_mm_comm_peer_bf16};
use crate::models::arch::{add_inplace, copy_slice};
#[cfg(all(feature = "hip", target_os = "linux"))]
use crate::models::config::ModelError;
use crate::models::config::{ModelConfig, Result};
use crate::models::dist::DistContext;
use crate::models::scope::{LayerOpBreakdown, ScopedRunControl};
use crate::models::scratch::{ExecutionScratch, WeightMatrix};
use dubu_kernels::kernels::{Device, GpuBuffer, norm, quant};
use dubu_kv::kv::{PagedKvCache, SequenceKv};
use std::time::Instant;

#[allow(clippy::too_many_arguments)]
pub fn gpu_forward_minimax_m3_core(
    dev: &Device,
    cfg: &ModelConfig,
    weights: &MiniMaxM3Weights,
    token_embd: &WeightMatrix,
    output_norm: &GpuBuffer,
    output_head: &WeightMatrix,
    tokens: &[u32],
    kv: &mut PagedKvCache,
    seq: &mut SequenceKv,
    start_pos: usize,
    scratch: &mut ExecutionScratch,
    dist: Option<&DistContext>,
    mut profile: Option<&mut MiniMaxM3DecodeProfile>,
    mut scoped: Option<&mut ScopedRunControl<'_>>,
    verify_k: usize,
    draft_only: bool,
    npu: Option<&dubu_npu::npu::NpuSession>,
) -> Result<()> {
    let t_total = Instant::now();
    let launch_start = dev.launch_count();
    let comm_bytes_start = dist
        .map(|d| {
            let s = d.comm.stats();
            s.tx_bytes + s.rx_bytes
        })
        .unwrap_or(0);

    let mut owned_prof =
        if profile.is_none() && scoped.as_ref().is_some_and(|s| s.opts.sync_profile) {
            Some(MiniMaxM3DecodeProfile::default())
        } else {
            None
        };
    let mut profile: Option<&mut MiniMaxM3DecodeProfile> = match profile.take() {
        Some(p) => Some(p),
        None => owned_prof.as_mut(),
    };

    let batch = tokens.len();
    let h = cfg.hidden_size;
    let npu_prefill =
        npu.filter(|n| batch > 1 && batch >= n.config.effective_prefill_min_batch() && !draft_only);
    let hd = cfg.head_dim;
    let eps = cfg.rms_norm_eps;
    let mm = &cfg.frontier.minimax_m3;
    let max_len = kv.config.max_blocks * kv.config.block_size;
    kv.ensure_capacity(dev, seq, start_pos + batch)?;

    let is_tp = dist.is_some_and(|d| d.is_tp());
    let is_pp = dist.is_some_and(|d| d.is_pp());
    let rank = dist.map_or(0, |d| d.rank());
    let world_size = dist.map_or(1, |d| d.world_size());
    let is_q4h = kv.config.dtype.uses_fwht();
    let v_q_bits = kv.config.dtype.v_q_bits();
    let bsize = mm.msa_block_size.max(1);
    let total_tokens = start_pos + batch;

    if is_tp || is_pp {
        scratch.ensure_mm_comm_buf(dev, batch * h);
    }

    let run_embed = scoped.as_ref().is_none_or(|s| s.opts.run_embed);
    let run_lm_head = scoped.as_ref().is_none_or(|s| s.opts.run_lm_head);
    let capture_hidden = scoped.as_ref().is_some_and(|s| s.opts.capture_layer_hidden);

    // 1. Token Embedding or PP Stage Receive
    if run_embed {
        let t_emb = Instant::now();
        if is_pp && rank > 0 {
            let d = dist.unwrap();
            let res_buf = scratch.residual.clone();
            crate::models::arch::dist_pp_recv_residual(
                dev,
                &*d.comm,
                rank - 1,
                0x4D4D_0001,
                &res_buf,
                scratch,
                batch * h,
            )?;
        } else {
            let tok_buf = scratch.upload_tokens_in_place(dev, tokens);
            if let Some(d) = dist
                && d.vocab_sharded
            {
                token_embd.embed_gather_sharded(
                    dev,
                    &tok_buf,
                    &scratch.mm_comm_buf,
                    batch,
                    d.vocab_offset,
                    d.local_vocab,
                );
                let reduced_fb = all_reduce_mm_comm_inplace(dev, &*d.comm, scratch, batch * h)?;
                let reduced = reduced_fb.as_ref().unwrap_or(&scratch.mm_comm_buf);
                copy_slice(dev, reduced, &scratch.residual, 0, 0, batch * h);
            } else {
                token_embd.embed_gather(dev, &tok_buf, &scratch.residual, batch);
            }
        }
        if profile.is_some() {
            let _ = dev.sync();
            if let Some(p) = profile.as_mut() {
                p.embed_ms += t_emb.elapsed().as_secs_f64() * 1e3;
            }
        }
        if let Some(sc) = scoped.as_mut() {
            sc.profile.active_bytes += token_embd.gpu_bytes();
        }
    }

    let rot_dim = cfg.frontier.rope_dim.min(hd);
    let attn_scale = cfg.frontier.attn_scale.unwrap_or(1.0 / (hd as f32).sqrt());
    let n_blocks = total_tokens.div_ceil(bsize);
    let alpha = cfg.frontier.swiglu_oai_alpha;
    let limit = cfg.frontier.swiglu_oai_limit;

    let mut prev_ffn_peer_bf16 = false;

    for layer in &weights.layers {
        let gl = layer.global_layer_idx;
        if let Some(sc) = scoped.as_ref()
            && !sc.should_run_layer(gl)
        {
            continue;
        }
        let layer_prof_before = profile.as_deref().cloned();
        let layer_launches_before = dev.launch_count();
        let layer_t0 = Instant::now();

        let local_nh = layer.wq.rows() / hd;
        let local_nkv = layer.wk.rows() / hd;
        let kv_head_offset = if is_tp { rank * local_nkv } else { 0 };

        // Step A + B: Attention RMSNorm (+ fused previous-layer FFN AllReduce residual add + FWHT if needed)
        let t_qkv = Instant::now();
        let any_qkv_fwht = layer.wq.expects_fwht_input()
            || layer.wk.expects_fwht_input()
            || layer.wv.expects_fwht_input();
        let can_qkv_b1_dp4a = batch == 1
            && !draft_only
            && h.is_multiple_of(32)
            && scratch.x_q8_qs_alt.len >= (h / 4).next_multiple_of(4)
            && scratch.x_q8_scales_alt.len >= h / 32
            && scratch.x_q8_sums_alt.len >= h / 32
            && (layer.wq.supports_fwht_q8_1_dp4a(dev)
                || layer.wk.supports_fwht_q8_1_dp4a(dev)
                || layer.wv.supports_fwht_q8_1_dp4a(dev));
        let any_qkv_f32_fwht = [&layer.wq, &layer.wk, &layer.wv].into_iter().any(|w| {
            w.expects_fwht_input() && !(can_qkv_b1_dp4a && w.supports_fwht_q8_1_dp4a(dev))
        });
        let mut attn_fwht_q8_alt_ready = false;
        if prev_ffn_peer_bf16 {
            prev_ffn_peer_bf16 = false;
            if can_qkv_b1_dp4a && !any_qkv_f32_fwht {
                norm::fused_add_comm_bf16_rms_norm_fwht_q8_1_blocksum(
                    dev,
                    &scratch.residual,
                    Some(&scratch.mm_comm_buf),
                    Some(&scratch.mm_comm_bf16_rx),
                    &layer.attn_norm,
                    &scratch.normed,
                    &scratch.x_q8_qs_alt,
                    &scratch.x_q8_scales_alt,
                    &scratch.x_q8_sums_alt,
                    1,
                    h,
                    eps,
                );
                attn_fwht_q8_alt_ready = true;
            } else if any_qkv_fwht {
                norm::fused_add_comm_bf16_rms_norm_fwht(
                    dev,
                    &scratch.residual,
                    &scratch.mm_comm_buf,
                    &scratch.mm_comm_bf16_rx,
                    &layer.attn_norm,
                    &scratch.normed,
                    &scratch.mm_normed_fwht,
                    batch,
                    h,
                    eps,
                );
            } else {
                norm::fused_add_comm_bf16_rms_norm(
                    dev,
                    &scratch.residual,
                    &scratch.mm_comm_buf,
                    &scratch.mm_comm_bf16_rx,
                    &layer.attn_norm,
                    &scratch.normed,
                    batch,
                    h,
                    eps,
                );
            }
        } else if can_qkv_b1_dp4a && !any_qkv_f32_fwht {
            norm::rms_norm_fwht_q8_1_blocksum(
                dev,
                &scratch.residual,
                &layer.attn_norm,
                &scratch.normed,
                &scratch.x_q8_qs_alt,
                &scratch.x_q8_scales_alt,
                &scratch.x_q8_sums_alt,
                1,
                h,
                eps,
            );
            attn_fwht_q8_alt_ready = true;
        } else if any_qkv_fwht {
            norm::rms_norm_fwht(
                dev,
                &scratch.residual,
                &layer.attn_norm,
                &scratch.normed,
                &scratch.mm_normed_fwht,
                batch,
                h,
                eps,
            );
        } else {
            norm::rms_norm(
                dev,
                &scratch.residual,
                &layer.attn_norm,
                &scratch.normed,
                batch,
                h,
                eps,
            );
        }
        let mut normed_q8_ready = false;
        if !attn_fwht_q8_alt_ready
            && (crate::models::npu_bridge::will_dispatch_weight_npu(npu_prefill, &layer.wq, batch)
                || crate::models::npu_bridge::will_dispatch_pair_npu(npu_prefill, &layer.wv, batch))
        {
            layer.wq.linear_maybe_npu(
                dev,
                npu_prefill,
                &scratch.normed,
                &scratch.q,
                &scratch.partial_scratch,
                batch,
            );
            crate::models::npu_bridge::linear_pair_gpu_npu(
                dev,
                npu_prefill,
                &layer.wk,
                &layer.wv,
                &scratch.normed,
                &scratch.k,
                &scratch.v,
                &scratch.partial_scratch,
                batch,
                false,
            );
        } else {
            if attn_fwht_q8_alt_ready
                && layer.wq.linear_prequantized_fwht_q8_1_blocksum(
                    dev,
                    &scratch.x_q8_qs_alt,
                    &scratch.x_q8_scales_alt,
                    &scratch.x_q8_sums_alt,
                    &scratch.q,
                )
            {
            } else if layer.wq.expects_fwht_input() {
                if draft_only {
                    layer.wq.linear_draft_pre_fwht(
                        dev,
                        &scratch.mm_normed_fwht,
                        &scratch.q,
                        &scratch.partial_scratch,
                        batch,
                    );
                } else {
                    layer.wq.linear_pre_fwht(
                        dev,
                        &scratch.mm_normed_fwht,
                        &scratch.q,
                        &scratch.partial_scratch,
                        batch,
                    );
                }
            } else {
                layer.wq.linear_with_q8_1_blocksum(
                    dev,
                    &scratch.normed,
                    &scratch.q,
                    &scratch.partial_scratch,
                    &scratch.x_q8_qs,
                    &scratch.x_q8_scales,
                    &scratch.x_q8_sums,
                    batch,
                );
            }
            if attn_fwht_q8_alt_ready
                && layer.wk.linear_prequantized_fwht_q8_1_blocksum(
                    dev,
                    &scratch.x_q8_qs_alt,
                    &scratch.x_q8_scales_alt,
                    &scratch.x_q8_sums_alt,
                    &scratch.k,
                )
            {
            } else if layer.wk.expects_fwht_input() {
                layer.wk.linear_pre_fwht(
                    dev,
                    &scratch.mm_normed_fwht,
                    &scratch.k,
                    &scratch.partial_scratch,
                    batch,
                );
            } else {
                layer.wk.linear_with_q8_1_blocksum(
                    dev,
                    &scratch.normed,
                    &scratch.k,
                    &scratch.partial_scratch,
                    &scratch.x_q8_qs,
                    &scratch.x_q8_scales,
                    &scratch.x_q8_sums,
                    batch,
                );
                normed_q8_ready = true;
            }
            if attn_fwht_q8_alt_ready
                && layer.wv.linear_prequantized_fwht_q8_1_blocksum(
                    dev,
                    &scratch.x_q8_qs_alt,
                    &scratch.x_q8_scales_alt,
                    &scratch.x_q8_sums_alt,
                    &scratch.v,
                )
            {
            } else if layer.wv.expects_fwht_input() {
                layer.wv.linear_pre_fwht(
                    dev,
                    &scratch.mm_normed_fwht,
                    &scratch.v,
                    &scratch.partial_scratch,
                    batch,
                );
            } else if normed_q8_ready {
                layer.wv.linear_with_q8_1_reuse_x_blocksum(
                    dev,
                    &scratch.normed,
                    &scratch.v,
                    &scratch.partial_scratch,
                    &scratch.x_q8_qs,
                    &scratch.x_q8_scales,
                    &scratch.x_q8_sums,
                    batch,
                );
            } else {
                layer.wv.linear_with_q8_1_blocksum(
                    dev,
                    &scratch.normed,
                    &scratch.v,
                    &scratch.partial_scratch,
                    &scratch.x_q8_qs,
                    &scratch.x_q8_scales,
                    &scratch.x_q8_sums,
                    batch,
                );
            }
        }
        if profile.is_some() {
            let _ = dev.sync();
            if let Some(p) = profile.as_mut() {
                p.attn_norm_qkv_ms += t_qkv.elapsed().as_secs_f64() * 1e3;
            }
        }

        attn::run_minimax_m3_layer_attn(
            dev,
            cfg,
            layer,
            gl,
            kv,
            seq,
            scratch,
            start_pos,
            batch,
            total_tokens,
            max_len,
            h,
            hd,
            eps,
            rot_dim,
            bsize,
            n_blocks,
            local_nh,
            local_nkv,
            kv_head_offset,
            attn_scale,
            is_q4h,
            v_q_bits,
            is_tp,
            draft_only,
            normed_q8_ready,
            mm,
            npu_prefill,
            profile.as_deref_mut(),
        )?;
        // Step D: TP AllReduce #1 (Attention output) + Step E: Fused Residual Add + FFN Norm (+ FWHT)
        let ffn_needs_fwht = layer.ffn.expects_fwht_input();
        #[cfg(all(feature = "hip", target_os = "linux"))]
        let use_prefill_quant_tp = batch >= 64
            && (batch * h).is_multiple_of(32)
            && dubu_dist::dist::hiprtc::dist_prefill_quant_mode()
                != dubu_dist::dist::hiprtc::DistPrefillQuantMode::Off;
        #[cfg(not(all(feature = "hip", target_os = "linux")))]
        let use_prefill_quant_tp = false;
        #[cfg(all(feature = "hip", target_os = "linux"))]
        let fused_attn_tp_norm = if is_tp && !ffn_needs_fwht && profile.is_none() {
            let d = dist.unwrap();
            match dubu_dist::dist::hiprtc::try_dist_exchange_bf16_add_rms_norm_hip(
                dev,
                &d.comm,
                Some(&scratch.residual),
                &scratch.mm_comm_buf,
                &layer.ffn_norm,
                Some(&scratch.normed),
                batch,
                h,
                eps,
                1,
            ) {
                Ok(Some(true)) => true,
                Ok(Some(false)) | Ok(None) => false,
                Err(e) => return Err(ModelError::Unsupported(e)),
            }
        } else {
            false
        };
        #[cfg(not(all(feature = "hip", target_os = "linux")))]
        let fused_attn_tp_norm = false;

        let mut attn_peer_bf16 = false;
        let attn_delta_buf = if is_tp && !fused_attn_tp_norm {
            let t_c = Instant::now();
            let d = dist.unwrap();
            let reduced_fb = if !use_prefill_quant_tp
                && exchange_mm_comm_peer_bf16(dev, &*d.comm, scratch, batch * h)?
            {
                attn_peer_bf16 = true;
                None
            } else {
                all_reduce_mm_comm_inplace(dev, &*d.comm, scratch, batch * h)?
            };
            if let Some(p) = profile.as_mut() {
                p.comm_attn_ms += t_c.elapsed().as_secs_f64() * 1e3;
            }
            reduced_fb
        } else {
            None
        };
        let attn_delta = attn_delta_buf.as_ref().unwrap_or(if is_tp {
            &scratch.mm_comm_buf
        } else {
            &scratch.x
        });

        // Step E: Fused Residual Add + FFN Norm (+ FWHT)
        let t_fn = Instant::now();
        let (can_ffn_b1_dp4a, ffn_needs_f32_fwht) = if !fused_attn_tp_norm
            && batch == 1
            && !draft_only
            && h.is_multiple_of(32)
            && scratch.x_q8_qs_alt.len >= (h / 4).next_multiple_of(4)
            && scratch.x_q8_scales_alt.len >= h / 32
            && scratch.x_q8_sums_alt.len >= h / 32
        {
            match &layer.ffn {
                MiniMaxM3FfnWeights::Dense { gate, up, .. } => {
                    let dp4a = gate.supports_fwht_q8_1_dp4a(dev) || up.supports_fwht_q8_1_dp4a(dev);
                    let f32_fwht = [gate, up].into_iter().any(|w| {
                        w.expects_fwht_input() && !(dp4a && w.supports_fwht_q8_1_dp4a(dev))
                    });
                    (dp4a, f32_fwht)
                }
                MiniMaxM3FfnWeights::PackedMoe {
                    gate_exps,
                    up_exps,
                    down_exps,
                    shared_gate,
                    shared_up,
                    ..
                } => {
                    let routed_b1 = crate::models::arch::packed_moe_supports_b1_blocksum(
                        dev, gate_exps, up_exps, down_exps,
                    );
                    let sh_g_dp4a = shared_gate
                        .as_ref()
                        .is_some_and(|w| w.supports_fwht_q8_1_dp4a(dev));
                    let sh_u_dp4a = shared_up
                        .as_ref()
                        .is_some_and(|w| w.supports_fwht_q8_1_dp4a(dev));
                    let dp4a = routed_b1 || sh_g_dp4a || sh_u_dp4a;
                    let f32_fwht = (gate_exps.expects_fwht_input() && !routed_b1)
                        || shared_gate.as_ref().is_some_and(|w| {
                            w.expects_fwht_input() && !w.supports_fwht_q8_1_dp4a(dev)
                        })
                        || shared_up.as_ref().is_some_and(|w| {
                            w.expects_fwht_input() && !w.supports_fwht_q8_1_dp4a(dev)
                        });
                    (dp4a, f32_fwht)
                }
                MiniMaxM3FfnWeights::Legacy(_) => (false, ffn_needs_fwht),
            }
        } else {
            (false, ffn_needs_fwht)
        };
        let mut ffn_fwht_q8_alt_ready = false;
        if fused_attn_tp_norm {
        } else if ffn_needs_fwht {
            if can_ffn_b1_dp4a && !ffn_needs_f32_fwht {
                if attn_peer_bf16 {
                    norm::fused_add_comm_bf16_rms_norm_fwht_q8_1_blocksum(
                        dev,
                        &scratch.residual,
                        Some(&scratch.mm_comm_buf),
                        Some(&scratch.mm_comm_bf16_rx),
                        &layer.ffn_norm,
                        &scratch.normed,
                        &scratch.x_q8_qs_alt,
                        &scratch.x_q8_scales_alt,
                        &scratch.x_q8_sums_alt,
                        1,
                        h,
                        eps,
                    );
                } else {
                    norm::fused_add_rms_norm_fwht_q8_1_blocksum(
                        dev,
                        &scratch.residual,
                        attn_delta,
                        &layer.ffn_norm,
                        &scratch.normed,
                        &scratch.x_q8_qs_alt,
                        &scratch.x_q8_scales_alt,
                        &scratch.x_q8_sums_alt,
                        1,
                        h,
                        eps,
                    );
                }
                ffn_fwht_q8_alt_ready = true;
            } else if attn_peer_bf16 {
                norm::fused_add_comm_bf16_rms_norm_fwht(
                    dev,
                    &scratch.residual,
                    &scratch.mm_comm_buf,
                    &scratch.mm_comm_bf16_rx,
                    &layer.ffn_norm,
                    &scratch.normed,
                    &scratch.mm_normed_fwht,
                    batch,
                    h,
                    eps,
                );
            } else {
                norm::fused_add_rms_norm_fwht(
                    dev,
                    &scratch.residual,
                    attn_delta,
                    &layer.ffn_norm,
                    &scratch.normed,
                    &scratch.mm_normed_fwht,
                    batch,
                    h,
                    eps,
                );
            }
        } else if attn_peer_bf16 {
            norm::fused_add_comm_bf16_rms_norm(
                dev,
                &scratch.residual,
                &scratch.mm_comm_buf,
                &scratch.mm_comm_bf16_rx,
                &layer.ffn_norm,
                &scratch.normed,
                batch,
                h,
                eps,
            );
        } else {
            norm::fused_add_rms_norm(
                dev,
                &scratch.residual,
                attn_delta,
                &layer.ffn_norm,
                &scratch.normed,
                batch,
                h,
                eps,
            );
        }
        if profile.is_some() {
            let _ = dev.sync();
            if let Some(p) = profile.as_mut() {
                p.ffn_norm_ms += t_fn.elapsed().as_secs_f64() * 1e3;
            }
        }

        ffn::run_minimax_m3_layer_ffn(
            dev,
            cfg,
            layer,
            gl,
            seq,
            scratch,
            batch,
            h,
            alpha,
            limit,
            is_tp,
            is_pp,
            capture_hidden,
            draft_only,
            ffn_fwht_q8_alt_ready,
            npu_prefill,
            profile.as_deref_mut(),
            scoped.is_some(),
        )?;
        // Step G: TP AllReduce #2 (FFN output) + Step H: Residual Add (fused into next attn_norm / output_norm)
        let mut ffn_peer_bf16 = false;
        let ffn_delta_buf = if is_tp {
            let t_c = Instant::now();
            let d = dist.unwrap();
            let reduced_fb = if !use_prefill_quant_tp
                && exchange_mm_comm_peer_bf16(dev, &*d.comm, scratch, batch * h)?
            {
                ffn_peer_bf16 = true;
                None
            } else {
                all_reduce_mm_comm_inplace(dev, &*d.comm, scratch, batch * h)?
            };
            if let Some(p) = profile.as_mut() {
                p.comm_ffn_ms += t_c.elapsed().as_secs_f64() * 1e3;
            }
            reduced_fb
        } else {
            None
        };
        if ffn_peer_bf16 {
            if capture_hidden {
                quant::add_residual_comm_bf16_u32(
                    dev,
                    &scratch.residual,
                    &scratch.mm_comm_buf,
                    &scratch.mm_comm_bf16_rx,
                    batch * h,
                );
            } else {
                prev_ffn_peer_bf16 = true;
            }
        } else {
            let ffn_delta = ffn_delta_buf.as_ref().unwrap_or(if is_tp {
                &scratch.mm_comm_buf
            } else {
                &scratch.x
            });

            // Step H: Residual Add
            add_inplace(dev, &scratch.residual, ffn_delta, batch * h);
        }

        let layer_kind = match (&layer.ffn, layer.is_msa) {
            (MiniMaxM3FfnWeights::Dense { .. }, _) => "minimax-dense",
            (_, true) => "minimax-moe-msa",
            (_, false) => "minimax-moe",
        };
        let layer_active_bytes = layer.wq.gpu_bytes()
            + layer.wk.gpu_bytes()
            + layer.wv.gpu_bytes()
            + layer.wo.gpu_bytes()
            + layer.ffn.gpu_bytes(cfg.n_experts_used)
            + layer
                .index_q_proj
                .as_ref()
                .map_or(0, WeightMatrix::gpu_bytes)
            + layer
                .index_k_proj
                .as_ref()
                .map_or(0, WeightMatrix::gpu_bytes);

        if let Some(sc) = scoped.as_mut() {
            sc.profile.active_bytes += layer_active_bytes;
            if let (Some(before), Some(after)) = (layer_prof_before, profile.as_deref()) {
                let _ = dev.sync();
                let total_ms = layer_t0.elapsed().as_secs_f64() * 1e3;
                sc.profile.layers.push(LayerOpBreakdown {
                    layer_idx: gl,
                    layer_kind: layer_kind.to_owned(),
                    total_ms,
                    attn_norm_qkv_ms: after.attn_norm_qkv_ms - before.attn_norm_qkv_ms,
                    rope_kv_ms: after.rope_kv_write_ms - before.rope_kv_write_ms,
                    indexer_ms: after.indexer_ms - before.indexer_ms,
                    attn_ms: after.attn_ms - before.attn_ms,
                    o_proj_ms: after.o_proj_ms - before.o_proj_ms,
                    ffn_norm_ms: after.ffn_norm_ms - before.ffn_norm_ms,
                    ffn_or_moe_ms: (after.shared_ffn_ms - before.shared_ffn_ms)
                        + (after.moe_router_ms - before.moe_router_ms)
                        + (after.moe_experts_ms - before.moe_experts_ms),
                    comm_ms: (after.comm_attn_ms - before.comm_attn_ms)
                        + (after.comm_ffn_ms - before.comm_ffn_ms),
                    other_ms: 0.0,
                    kernel_launches: dev.launch_count().saturating_sub(layer_launches_before),
                    active_bytes: layer_active_bytes,
                });
            }
            if capture_hidden {
                let full = dev.read_f32(&scratch.residual)?;
                let start = (batch - 1) * h;
                sc.layer_hidden.push((gl, full[start..start + h].to_vec()));
            }
        }
    }

    if lm_head::run_minimax_m3_pp_send_or_lm_head(
        dev,
        output_norm,
        output_head,
        tokens,
        seq,
        start_pos,
        total_tokens,
        batch,
        h,
        eps,
        verify_k,
        run_lm_head,
        prev_ffn_peer_bf16,
        is_pp,
        rank,
        world_size,
        dist,
        scratch,
        profile.as_deref_mut(),
        &mut scoped,
        t_total,
        launch_start,
        comm_bytes_start,
    )? {
        return Ok(());
    }
    seq.seq_len = total_tokens;
    seq.token_history.truncate(start_pos);
    seq.token_history.extend_from_slice(tokens);

    if let Some(p) = profile {
        let _ = dev.sync();
        p.total_ms = t_total.elapsed().as_secs_f64() * 1e3;
        p.kernel_launches = dev.launch_count().saturating_sub(launch_start);
        let comm_now = dist
            .map(|d| {
                let s = d.comm.stats();
                s.tx_bytes + s.rx_bytes
            })
            .unwrap_or(0);
        p.comm_bytes = comm_now.saturating_sub(comm_bytes_start);
        if let Some(sc) = scoped.as_mut() {
            sc.profile.embed_ms = p.embed_ms;
            sc.profile.lm_head_ms = p.lm_head_ms;
            sc.profile.total_ms = p.total_ms;
            sc.profile.total_kernel_launches = p.kernel_launches;
        }
    } else if let Some(sc) = scoped.as_mut() {
        sc.profile.total_ms = t_total.elapsed().as_secs_f64() * 1e3;
        sc.profile.total_kernel_launches = dev.launch_count().saturating_sub(launch_start);
    }
    Ok(())
}
