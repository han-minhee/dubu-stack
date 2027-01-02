use super::super::*;

use crate::models::config::{ModelArch, Result};
use crate::models::dist::DistContext;
use crate::models::lora::{LoraRuntimeContext, apply_lora_2d};
use crate::models::scope::{LayerOpBreakdown, ScopedRunControl};
use crate::models::scratch::ExecutionScratch;
use crate::models::weights::FfnWeights;
use dubu_kernels::kernels::gemm::{
    Q4kPrefillModel, Q4kPrefillModelGuard, Q4kPrefillProj, Q4kPrefillSite,
};
use dubu_kernels::kernels::{activation, attention, norm, rope, sampling};
use dubu_kv::kv::{PagedKvCache, SequenceKv};
use std::time::Instant;

impl TransformerModel {
    #[allow(clippy::too_many_arguments)]
    pub(super) fn forward_standard_scoped(
        &self,
        tokens: &[u32],
        kv: &mut PagedKvCache,
        seq: &mut SequenceKv,
        start_pos: usize,
        scratch: &mut ExecutionScratch,
        ctrl: &mut ScopedRunControl<'_>,
        verify_all_tokens: bool,
        batched_decode: Option<&crate::models::model::BatchedDecodeInfo<'_>>,
        lora: Option<LoraRuntimeContext<'_>>,
    ) -> Result<()> {
        let _q4k_model = Q4kPrefillModelGuard::enter(Q4kPrefillModel::from_gemma4(
            self.config.arch == ModelArch::Gemma4,
        ));
        let batch = tokens.len();
        if batch == 0 || batch > scratch.max_batch {
            return Err(crate::models::config::ModelError::Unsupported(format!(
                "invalid batch size {batch} (expected 1..={})",
                scratch.max_batch
            )));
        }
        if kv.config.dtype.uses_fwht() {
            return Err(crate::models::config::ModelError::Unsupported(format!(
                "Standard architecture does not support rotated KV dtype {:?}; use f16 or q8",
                kv.config.dtype
            )));
        }
        let t_total = Instant::now();
        let launches_start = self.dev.launch_count();
        let sync_prof = ctrl.opts.sync_profile;
        if batched_decode.is_none() {
            let end_pos = start_pos.checked_add(batch).ok_or_else(|| {
                crate::models::config::ModelError::Unsupported("sequence position overflow".into())
            })?;
            kv.ensure_capacity(&self.dev, seq, end_pos)?;
        }

        let pp_dist = self.dist.as_ref().filter(|d| d.is_pp());
        let pp_rank = pp_dist.map_or(0, DistContext::rank);
        let pp_ws = pp_dist.map_or(1, DistContext::world_size);
        let tp_dist = self.dist.as_ref().filter(|d| d.is_tp());
        let tp_ws = tp_dist.map_or(1, DistContext::world_size);
        let h = self.config.hidden_size;
        const PP_TAG_STANDARD: u64 = 0x5354_0001;

        if ctrl.opts.run_embed {
            let t_e = Instant::now();
            if let Some(d) = pp_dist
                && pp_rank > 0
            {
                let res_buf = scratch.residual.clone();
                crate::models::arch::dist_pp_recv_residual(
                    &self.dev,
                    &*d.comm,
                    pp_rank - 1,
                    PP_TAG_STANDARD,
                    &res_buf,
                    scratch,
                    batch * h,
                )?;
            } else {
                self.weights
                    .token_embd
                    .embed_gather_tokens(&self.dev, tokens, &scratch.residual);
                ctrl.profile.active_bytes += self.weights.token_embd.gpu_bytes();
                ctrl.record_embed_hidden(&self.dev, &scratch.residual, batch, h)?;
            }
            if sync_prof {
                self.dev.sync()?;
                ctrl.profile.embed_ms = t_e.elapsed().as_secs_f64() * 1000.0;
            }
        }
        let eps = self.config.rms_norm_eps;
        let local_n_heads = self.config.n_heads / tp_ws;
        let local_n_kv_heads = self.config.n_kv_heads / tp_ws;
        let q_dim = local_n_heads * self.config.head_dim;
        let kv_dim = local_n_kv_heads * self.config.head_dim;
        let kv_q8 = kv.config.dtype.is_q8();
        let block_size = kv.config.block_size;
        let row_stride_u32 = kv.row_stride_u32;
        let npu_prefill = self.npu.as_deref().filter(|n| {
            batch > 1
                && batch >= n.config.effective_prefill_min_batch()
                && lora.is_none()
                && n.supports_f16_gemm()
        });
        let batch_sync_stride = self.dev.effective_periodic_batch_sync_stride();
        let mut iogpu_pacer = self.dev.uses_iogpu_pacer().then(|| self.dev.iogpu_pacer());
        struct PacerScopeDrain<'a> {
            dev: &'a dubu_kernels::kernels::backend::Device,
            pending: bool,
        }
        impl Drop for PacerScopeDrain<'_> {
            fn drop(&mut self) {
                if self.pending {
                    let _ = self.dev.sync();
                }
            }
        }
        let mut pacer_drain = PacerScopeDrain {
            dev: &self.dev,
            pending: false,
        };
        let mut attn_norm_ready = false;

        for (local_l_idx, layer) in self.weights.layers.iter().enumerate() {
            let l_idx = self.weights.layer_offset + local_l_idx;
            if !ctrl.should_run_layer(l_idx) {
                attn_norm_ready = false;
                continue;
            }
            let layer_t0 = Instant::now();
            let layer_l0 = self.dev.launch_count();

            let t_qkv = Instant::now();
            if !attn_norm_ready {
                norm::rms_norm(
                    &self.dev,
                    &scratch.residual,
                    &layer.attn_norm,
                    &scratch.normed,
                    batch,
                    h,
                    eps,
                );
            }
            attn_norm_ready = false;
            let use_npu_qkv = crate::models::npu_bridge::will_dispatch_weight_npu(
                npu_prefill,
                &layer.q_proj,
                batch,
            ) || crate::models::npu_bridge::will_dispatch_pair_npu(
                npu_prefill,
                &layer.v_proj,
                batch,
            );
            if use_npu_qkv {
                layer.q_proj.linear_q4k_dp4a_prefill_maybe_npu(
                    &self.dev,
                    npu_prefill,
                    &scratch.normed,
                    &scratch.q,
                    &scratch.partial_scratch,
                    &scratch.x_q8_qs,
                    &scratch.x_q8_scales,
                    &scratch.x_q8_sums,
                    batch,
                    Q4kPrefillSite::layer(l_idx, self.config.n_layers, Q4kPrefillProj::AttnQ),
                );
                crate::models::npu_bridge::linear_pair_gpu_npu(
                    &self.dev,
                    npu_prefill,
                    &layer.k_proj,
                    &layer.v_proj,
                    &scratch.normed,
                    &scratch.k,
                    &scratch.v,
                    &scratch.partial_scratch,
                    batch,
                    false,
                );
            } else {
                if !try_fused_qk_proj(
                    &self.dev,
                    &layer.q_proj,
                    &layer.k_proj,
                    &scratch.normed,
                    &scratch.q,
                    &scratch.k,
                    batch,
                    h,
                ) {
                    layer.q_proj.linear_q4k_dp4a_prefill(
                        &self.dev,
                        &scratch.normed,
                        &scratch.q,
                        &scratch.partial_scratch,
                        &scratch.x_q8_qs,
                        &scratch.x_q8_scales,
                        &scratch.x_q8_sums,
                        batch,
                        Q4kPrefillSite::layer(l_idx, self.config.n_layers, Q4kPrefillProj::AttnQ),
                    );
                    layer.k_proj.linear_q4k_dp4a_prefill(
                        &self.dev,
                        &scratch.normed,
                        &scratch.k,
                        &scratch.partial_scratch,
                        &scratch.x_q8_qs,
                        &scratch.x_q8_scales,
                        &scratch.x_q8_sums,
                        batch,
                        Q4kPrefillSite::layer(l_idx, self.config.n_layers, Q4kPrefillProj::AttnK),
                    );
                }
                layer.v_proj.linear_q4k_dp4a_prefill(
                    &self.dev,
                    &scratch.normed,
                    &scratch.v,
                    &scratch.partial_scratch,
                    &scratch.x_q8_qs,
                    &scratch.x_q8_scales,
                    &scratch.x_q8_sums,
                    batch,
                    Q4kPrefillSite::layer(l_idx, self.config.n_layers, Q4kPrefillProj::AttnV),
                );
            }
            if let Some(qb) = &layer.q_bias {
                add_bias_rows(&self.dev, &scratch.q, qb, batch, q_dim);
            }
            if let Some(kb) = &layer.k_bias {
                add_bias_rows(&self.dev, &scratch.k, kb, batch, kv_dim);
            }
            if let Some(vb) = &layer.v_bias {
                add_bias_rows(&self.dev, &scratch.v, vb, batch, kv_dim);
            }
            if lora.is_some() {
                apply_lora_2d(
                    &self.dev,
                    lora,
                    &format!("blk.{l_idx}.attn_q.weight"),
                    &scratch.normed,
                    &scratch.q,
                    &scratch.lora_h,
                    batch,
                    q_dim,
                );
                apply_lora_2d(
                    &self.dev,
                    lora,
                    &format!("blk.{l_idx}.attn_k.weight"),
                    &scratch.normed,
                    &scratch.k,
                    &scratch.lora_h,
                    batch,
                    kv_dim,
                );
                apply_lora_2d(
                    &self.dev,
                    lora,
                    &format!("blk.{l_idx}.attn_v.weight"),
                    &scratch.normed,
                    &scratch.v,
                    &scratch.lora_h,
                    batch,
                    kv_dim,
                );
            }
            let qkv_ms = if sync_prof {
                self.dev.sync()?;
                t_qkv.elapsed().as_secs_f64() * 1000.0
            } else {
                0.0
            };

            let t_rope = Instant::now();
            if let Some(bd) = batched_decode {
                let rcfg = rope::RopeConfig::standard(
                    self.config.frontier.rope_dim.min(self.config.head_dim),
                    self.config.rope_theta,
                    self.config.rope_neox,
                );
                rope::fused_rope_kv_write_ex_batched(
                    &self.dev,
                    &scratch.q,
                    &scratch.k,
                    &scratch.v,
                    layer.q_norm.as_ref(),
                    layer.k_norm.as_ref(),
                    bd.block_tables,
                    bd.positions,
                    &kv.k_layers[l_idx],
                    &kv.v_layers[l_idx],
                    batch,
                    bd.max_blocks,
                    local_n_heads,
                    local_n_kv_heads,
                    self.config.head_dim,
                    block_size,
                    row_stride_u32,
                    eps,
                    kv_q8,
                    rcfg,
                );
            } else {
                rope::fused_rope_kv_write(
                    &self.dev,
                    &scratch.q,
                    &scratch.k,
                    &scratch.v,
                    layer.q_norm.as_ref(),
                    layer.k_norm.as_ref(),
                    &seq.gpu_table,
                    &kv.k_layers[l_idx],
                    &kv.v_layers[l_idx],
                    start_pos,
                    batch,
                    local_n_heads,
                    local_n_kv_heads,
                    self.config.head_dim,
                    block_size,
                    row_stride_u32,
                    self.config.rope_theta,
                    eps,
                    self.config.rope_neox,
                    kv_q8,
                );
            }
            let rope_ms = if sync_prof {
                self.dev.sync()?;
                t_rope.elapsed().as_secs_f64() * 1000.0
            } else {
                0.0
            };

            let t_attn = Instant::now();
            if let Some(bd) = batched_decode {
                let scale = self
                    .config
                    .frontier
                    .attn_scale
                    .unwrap_or(1.0 / (self.config.head_dim as f32).sqrt());
                let acfg = attention::AttnConfig {
                    scale,
                    window_size: 0,
                    sinks: None,
                };
                attention::flash_attention_decode_batched(
                    &self.dev,
                    &scratch.q,
                    bd.block_tables,
                    bd.seq_lens,
                    &kv.k_layers[l_idx],
                    &kv.v_layers[l_idx],
                    &scratch.attn_out,
                    batch,
                    bd.max_blocks,
                    local_n_heads,
                    local_n_kv_heads,
                    self.config.head_dim,
                    block_size,
                    row_stride_u32,
                    kv_q8,
                    acfg,
                );
            } else {
                attention::flash_attention_with_split(
                    &self.dev,
                    &scratch.q,
                    &seq.gpu_table,
                    &kv.k_layers[l_idx],
                    &kv.v_layers[l_idx],
                    &scratch.attn_out,
                    Some(&scratch.attn_split_out),
                    start_pos,
                    batch,
                    local_n_heads,
                    local_n_kv_heads,
                    self.config.head_dim,
                    block_size,
                    row_stride_u32,
                    kv_q8,
                );
            }
            let attn_ms = if sync_prof {
                self.dev.sync()?;
                t_attn.elapsed().as_secs_f64() * 1000.0
            } else {
                0.0
            };

            let t_o = Instant::now();
            layer.o_proj.linear_q4k_dp4a_prefill_maybe_npu(
                &self.dev,
                npu_prefill,
                &scratch.attn_out,
                &scratch.x,
                &scratch.partial_scratch,
                &scratch.x_q8_qs,
                &scratch.x_q8_scales,
                &scratch.x_q8_sums,
                batch,
                Q4kPrefillSite::layer(l_idx, self.config.n_layers, Q4kPrefillProj::AttnO),
            );
            let capture_io = ctrl.opts.capture_module_io;
            let wo_key =
                (capture_io || lora.is_some()).then(|| format!("blk.{l_idx}.attn_output.weight"));
            if let Some(wo_key) = wo_key.as_deref() {
                if lora.is_some() {
                    apply_lora_2d(
                        &self.dev,
                        lora,
                        wo_key,
                        &scratch.attn_out,
                        &scratch.x,
                        &scratch.lora_h,
                        batch,
                        h,
                    );
                }
                if capture_io {
                    ctrl.record_last_row_io(
                        &self.dev,
                        wo_key.to_owned(),
                        &scratch.attn_out,
                        q_dim,
                        &scratch.x,
                        h,
                        batch,
                    )?;
                }
            }
            let x_buf = scratch.x.clone();
            #[cfg(all(feature = "hip", target_os = "linux"))]
            let fused_o_ar = if let Some(d) = tp_dist {
                match dubu_dist::dist::hiprtc::try_dist_exchange_bf16_add_rms_norm_hip(
                    &self.dev,
                    &d.comm,
                    Some(&scratch.residual),
                    &x_buf,
                    &layer.ffn_norm,
                    Some(&scratch.normed),
                    batch,
                    h,
                    eps,
                    1,
                ) {
                    Ok(Some(true)) => true,
                    Ok(Some(false)) | Ok(None) => false,
                    Err(e) => return Err(crate::models::config::ModelError::Unsupported(e)),
                }
            } else {
                false
            };
            #[cfg(not(all(feature = "hip", target_os = "linux")))]
            let fused_o_ar = false;
            if !fused_o_ar {
                tp_allreduce_residual_and_optional_norm(
                    &self.dev,
                    tp_dist,
                    &x_buf,
                    Some(&layer.ffn_norm),
                    scratch,
                    batch,
                    h,
                    eps,
                )?;
            }
            let o_ms = if sync_prof {
                self.dev.sync()?;
                t_o.elapsed().as_secs_f64() * 1000.0
            } else {
                0.0
            };

            let t_ffn = Instant::now();
            let (kind, ffn_active) = match &layer.ffn {
                FfnWeights::Dense { gate, up, down } => {
                    let g_key = (capture_io || lora.is_some())
                        .then(|| format!("blk.{l_idx}.ffn_gate.weight"));
                    let u_key = (capture_io || lora.is_some())
                        .then(|| format!("blk.{l_idx}.ffn_up.weight"));
                    let d_key = (capture_io || lora.is_some())
                        .then(|| format!("blk.{l_idx}.ffn_down.weight"));
                    let has_gu_lora = g_key
                        .as_deref()
                        .is_some_and(|k| crate::models::lora::has_lora_target(lora, k))
                        || u_key
                            .as_deref()
                            .is_some_and(|k| crate::models::lora::has_lora_target(lora, k));
                    let run_std_dense_ffn = |sc: &mut ExecutionScratch| -> Result<()> {
                        let npu_pair = crate::models::npu_bridge::will_dispatch_pair_npu(
                            npu_prefill,
                            up,
                            batch,
                        );
                        let fused_out = if npu_pair && let Some(n) = npu_prefill {
                            crate::models::npu_bridge::try_ffn_npu_fused_with_act_ex(
                                &self.dev,
                                n,
                                gate,
                                up,
                                down,
                                &sc.normed,
                                &sc.ffn_out,
                                batch,
                                false,
                                self.config.frontier.ffn_activation
                                    == crate::models::config::FfnActivation::GeGlu,
                            )
                        } else {
                            crate::models::npu_bridge::FusedFfnOutcome::NotEligible
                        };
                        if fused_out == crate::models::npu_bridge::FusedFfnOutcome::Executed {
                            return Ok(());
                        }
                        if npu_pair
                            && fused_out
                                != crate::models::npu_bridge::FusedFfnOutcome::AttemptedFailed
                        {
                            crate::models::npu_bridge::linear_pair_gpu_npu(
                                &self.dev,
                                npu_prefill,
                                gate,
                                up,
                                &sc.normed,
                                &sc.gate,
                                &sc.up,
                                &sc.partial_scratch,
                                batch,
                                false,
                            );
                            activation::fused_swiglu(
                                &self.dev,
                                &sc.gate,
                                &sc.up,
                                &sc.gate,
                                batch * gate.rows(),
                            );
                        } else if has_gu_lora
                            || !try_fused_dense_gate_up_swiglu(
                                &self.dev, gate, up, &sc.normed, &sc.gate, batch, h,
                            )
                        {
                            gate.linear_q4k_dp4a_prefill(
                                &self.dev,
                                &sc.normed,
                                &sc.gate,
                                &sc.partial_scratch,
                                &sc.x_q8_qs,
                                &sc.x_q8_scales,
                                &sc.x_q8_sums,
                                batch,
                                Q4kPrefillSite::layer(
                                    l_idx,
                                    self.config.n_layers,
                                    Q4kPrefillProj::FfnGate,
                                ),
                            );
                            up.linear_q4k_dp4a_prefill(
                                &self.dev,
                                &sc.normed,
                                &sc.up,
                                &sc.partial_scratch,
                                &sc.x_q8_qs,
                                &sc.x_q8_scales,
                                &sc.x_q8_sums,
                                batch,
                                Q4kPrefillSite::layer(
                                    l_idx,
                                    self.config.n_layers,
                                    Q4kPrefillProj::FfnUp,
                                ),
                            );
                            if has_gu_lora {
                                let inter_d = gate.rows();
                                if let Some(gk) = g_key.as_deref() {
                                    apply_lora_2d(
                                        &self.dev, lora, gk, &sc.normed, &sc.gate, &sc.lora_h,
                                        batch, inter_d,
                                    );
                                }
                                if let Some(uk) = u_key.as_deref() {
                                    apply_lora_2d(
                                        &self.dev,
                                        lora,
                                        uk,
                                        &sc.normed,
                                        &sc.up,
                                        &sc.lora_h,
                                        batch,
                                        up.rows(),
                                    );
                                }
                            }
                            activation::fused_swiglu(
                                &self.dev,
                                &sc.gate,
                                &sc.up,
                                &sc.gate,
                                batch * gate.rows(),
                            );
                        }
                        down.linear_q4k_dp4a_prefill_maybe_npu(
                            &self.dev,
                            npu_prefill,
                            &sc.gate,
                            &sc.ffn_out,
                            &sc.partial_scratch,
                            &sc.x_q8_qs,
                            &sc.x_q8_scales,
                            &sc.x_q8_sums,
                            batch,
                            Q4kPrefillSite::layer(
                                l_idx,
                                self.config.n_layers,
                                Q4kPrefillProj::FfnDown,
                            ),
                        );
                        Ok(())
                    };
                    run_std_dense_ffn(scratch)?;
                    if let Some(dk) = d_key.as_deref() {
                        if lora.is_some() {
                            apply_lora_2d(
                                &self.dev,
                                lora,
                                dk,
                                &scratch.gate,
                                &scratch.ffn_out,
                                &scratch.lora_h,
                                batch,
                                h,
                            );
                        }
                        if capture_io {
                            ctrl.record_last_row_io(
                                &self.dev,
                                dk.to_owned(),
                                &scratch.gate,
                                down.cols(),
                                &scratch.ffn_out,
                                h,
                                batch,
                            )?;
                        }
                    }
                    let next_runs = local_l_idx + 1 < self.weights.layers.len()
                        && ctrl.should_run_layer(l_idx + 1);
                    let next_norm = if next_runs && !ctrl.opts.capture_layer_hidden {
                        Some(&self.weights.layers[local_l_idx + 1].attn_norm)
                    } else {
                        None
                    };
                    let ffn_buf = scratch.ffn_out.clone();
                    #[cfg(all(feature = "hip", target_os = "linux"))]
                    let fused_ffn_ar = if let (Some(d), Some(nw)) = (tp_dist, next_norm) {
                        match dubu_dist::dist::hiprtc::try_dist_exchange_bf16_add_rms_norm_hip(
                            &self.dev,
                            &d.comm,
                            Some(&scratch.residual),
                            &ffn_buf,
                            nw,
                            Some(&scratch.normed),
                            batch,
                            h,
                            eps,
                            1,
                        ) {
                            Ok(Some(true)) => true,
                            Ok(Some(false)) | Ok(None) => false,
                            Err(e) => {
                                return Err(crate::models::config::ModelError::Unsupported(e));
                            }
                        }
                    } else {
                        false
                    };
                    #[cfg(not(all(feature = "hip", target_os = "linux")))]
                    let fused_ffn_ar = false;
                    if !fused_ffn_ar {
                        tp_allreduce_residual_and_optional_norm(
                            &self.dev, tp_dist, &ffn_buf, next_norm, scratch, batch, h, eps,
                        )?;
                    }
                    attn_norm_ready = next_norm.is_some();
                    (
                        "standard-dense",
                        gate.gpu_bytes() + up.gpu_bytes() + down.gpu_bytes(),
                    )
                }
                FfnWeights::Moe { router, experts } => {
                    if experts.is_empty() {
                        return Err(crate::models::config::ModelError::Unsupported(
                            "MoE layer has zero experts".into(),
                        ));
                    }
                    let tok_tmp = (batch > 1).then(|| self.dev.empty_f32(h));
                    for t in 0..batch {
                        let tok_norm = if let Some(tmp) = &tok_tmp {
                            unsafe {
                                slice_last_row_kernel::launch_unchecked(
                                    &self.dev.client,
                                    CubeCount::Static((h as u32).div_ceil(256), 1, 1),
                                    CubeDim::new_1d(256),
                                    scratch.normed.as_arg(),
                                    tmp.as_arg(),
                                    t as u32,
                                    h as u32,
                                );
                            }
                            tmp.clone()
                        } else {
                            scratch.normed.clone()
                        };
                        router.linear(
                            &self.dev,
                            &tok_norm,
                            &scratch.moe_router_logits,
                            &scratch.partial_scratch,
                            1,
                        );
                        activation::softmax_rows(
                            &self.dev,
                            &scratch.moe_router_logits,
                            &scratch.moe_probs,
                            1,
                            experts.len(),
                        );
                        let probs = self.dev.read_f32(&scratch.moe_probs)?;
                        let mut indexed: Vec<(usize, f32)> =
                            probs.into_iter().enumerate().collect();
                        indexed.sort_by(|a, b| b.1.total_cmp(&a.1));
                        let k = self.config.n_experts_used.min(experts.len()).max(1);
                        let weight_sum: f32 =
                            indexed[..k].iter().map(|(_, w)| *w).sum::<f32>().max(1e-9);

                        sampling::zero_f32(&self.dev, &scratch.moe_accum, h);
                        for &(ex_id, raw_w) in &indexed[..k] {
                            let w = raw_w / weight_sum;
                            let ex = &experts[ex_id];
                            ex.gate.linear(
                                &self.dev,
                                &tok_norm,
                                &scratch.gate,
                                &scratch.partial_scratch,
                                1,
                            );
                            ex.up.linear(
                                &self.dev,
                                &tok_norm,
                                &scratch.up,
                                &scratch.partial_scratch,
                                1,
                            );
                            activation::fused_swiglu(
                                &self.dev,
                                &scratch.gate,
                                &scratch.up,
                                &scratch.gate,
                                self.config.expert_intermediate_size,
                            );
                            ex.down.linear(
                                &self.dev,
                                &scratch.gate,
                                &scratch.ffn_out,
                                &scratch.partial_scratch,
                                1,
                            );
                            sampling::scale_add_f32(
                                &self.dev,
                                &scratch.moe_accum,
                                &scratch.ffn_out,
                                w,
                                h,
                            );
                        }
                        if batch == 1 {
                            add_residual(&self.dev, &scratch.residual, &scratch.moe_accum, h);
                        } else {
                            let res_slice = scratch.residual.slice_elems(t * h, h);
                            add_residual(&self.dev, &res_slice, &scratch.moe_accum, h);
                        }
                    }
                    let exp_b = experts.first().map_or(0, |ex| {
                        (ex.gate.gpu_bytes() + ex.up.gpu_bytes() + ex.down.gpu_bytes())
                            * (self.config.n_experts_used as u64)
                    });
                    ("standard-moe", router.gpu_bytes() + exp_b)
                }
            };
            let ffn_ms = if sync_prof {
                self.dev.sync()?;
                t_ffn.elapsed().as_secs_f64() * 1000.0
            } else {
                0.0
            };

            let layer_active = layer.q_proj.gpu_bytes()
                + layer.k_proj.gpu_bytes()
                + layer.v_proj.gpu_bytes()
                + layer.o_proj.gpu_bytes()
                + ffn_active;
            ctrl.profile.active_bytes += layer_active;
            if sync_prof {
                let layer_total = layer_t0.elapsed().as_secs_f64() * 1000.0;
                ctrl.profile.layers.push(LayerOpBreakdown {
                    layer_idx: l_idx,
                    layer_kind: kind.to_owned(),
                    total_ms: layer_total,
                    attn_norm_qkv_ms: qkv_ms,
                    rope_kv_ms: rope_ms,
                    indexer_ms: 0.0,
                    attn_ms,
                    o_proj_ms: o_ms,
                    ffn_norm_ms: 0.0,
                    ffn_or_moe_ms: ffn_ms,
                    comm_ms: 0.0,
                    other_ms: 0.0,
                    kernel_launches: self.dev.launch_count().saturating_sub(layer_l0),
                    active_bytes: layer_active,
                });
            }
            if batch > 1 {
                if let Some(pacer) = iogpu_pacer.as_mut() {
                    let action = pacer.record_and_advance(layer_t0.elapsed());
                    // CubeCL exposes full-stream `Device::sync()` rather than per-slot Metal
                    // events, so both wait actions drain synchronously while preserving reduced
                    // pacing cadence; propagate any backend sync error and clear RAII flag.
                    if action.requires_wait() {
                        self.dev.sync()?;
                        // CubeCL exposes full-stream `Device::sync()` rather than per-slot Metal
                        // events, so a wait drains all in-flight layers; reset pacer accounting
                        // so subsequent layers do not re-trigger blocking waits every layer.
                        pacer.reset();
                        pacer_drain.pending = false;
                    } else {
                        pacer_drain.pending = true;
                    }
                } else if let Some(stride) = batch_sync_stride
                    && (local_l_idx + 1).is_multiple_of(stride)
                {
                    self.dev.sync()?;
                }
            }
            if ctrl.opts.capture_layer_hidden {
                let full = self.dev.read_f32(&scratch.residual)?;
                let start = (batch - 1) * h;
                ctrl.layer_hidden
                    .push((l_idx, full[start..start + h].to_vec()));
            }
        }

        if let Some(pacer) = iogpu_pacer.as_ref() {
            if pacer_drain.pending || pacer.in_flight() > 0 {
                self.dev.sync()?;
                pacer_drain.pending = false;
            }
            pacer.emit_profile_if_enabled();
        }
        if batched_decode.is_none() {
            seq.seq_len = start_pos + batch;
        }

        if let Some(d) = pp_dist
            && pp_rank + 1 < pp_ws
        {
            let res_buf = scratch.residual.clone();
            crate::models::arch::dist_pp_send_residual(
                &self.dev,
                &*d.comm,
                pp_rank + 1,
                PP_TAG_STANDARD,
                &res_buf,
                scratch,
                batch * h,
            )?;
            if sync_prof {
                self.dev.sync()?;
            }
            ctrl.profile.total_ms = t_total.elapsed().as_secs_f64() * 1000.0;
            ctrl.profile.total_kernel_launches =
                self.dev.launch_count().saturating_sub(launches_start);
            ctrl.profile.active_bytes += (batch * h * 4) as u64;
            return Ok(());
        }

        if ctrl.opts.run_lm_head {
            let t_lm = Instant::now();
            let lm_head = self
                .weights
                .output
                .as_ref()
                .unwrap_or(&self.weights.token_embd);
            let lm_batch = if verify_all_tokens { batch } else { 1 };
            if verify_all_tokens && lm_batch > 1 {
                scratch.ensure_verify_logits(&self.dev, lm_batch, self.config.vocab_size);
            }
            let logits_out = if verify_all_tokens && lm_batch > 1 {
                &scratch.verify_logits
            } else {
                &scratch.logits
            };
            if batch == 1 || verify_all_tokens {
                norm::rms_norm(
                    &self.dev,
                    &scratch.residual,
                    &self.weights.output_norm,
                    &scratch.normed,
                    lm_batch,
                    h,
                    eps,
                );
            } else {
                unsafe {
                    slice_last_row_kernel::launch_unchecked(
                        &self.dev.client,
                        CubeCount::Static((h as u32).div_ceil(256), 1, 1),
                        CubeDim::new_1d(256),
                        scratch.residual.as_arg(),
                        scratch.x.as_arg(),
                        (batch - 1) as u32,
                        h as u32,
                    );
                }
                self.dev.record_launch();
                norm::rms_norm(
                    &self.dev,
                    &scratch.x,
                    &self.weights.output_norm,
                    &scratch.normed,
                    1,
                    h,
                    eps,
                );
            }
            lm_head.linear_q4k_dp4a_prefill(
                &self.dev,
                &scratch.normed,
                logits_out,
                &scratch.partial_scratch,
                &scratch.x_q8_qs,
                &scratch.x_q8_scales,
                &scratch.x_q8_sums,
                lm_batch,
                Q4kPrefillSite::lm_head(self.config.n_layers),
            );
            ctrl.profile.active_bytes += lm_head.gpu_bytes();
            if sync_prof {
                self.dev.sync()?;
                ctrl.profile.lm_head_ms = t_lm.elapsed().as_secs_f64() * 1000.0;
            }
        }

        if sync_prof {
            self.dev.sync()?;
        }
        ctrl.profile.total_ms = t_total.elapsed().as_secs_f64() * 1000.0;
        ctrl.profile.total_kernel_launches = self.dev.launch_count().saturating_sub(launches_start);
        Ok(())
    }
}
