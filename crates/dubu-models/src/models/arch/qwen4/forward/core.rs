use super::super::*;
use crate::models::arch::{
    PackedMoeProj, compute_ngram_hash_indices, copy_slice, cpu_sigmoid, split_deltanet_qkv,
};
use crate::models::config::{ModelConfig, ModelError, Result};
use crate::models::dist::DistContext;
use crate::models::lora::LoraRuntimeContext;
use crate::models::scope::{LayerOpBreakdown, ScopedRunControl};
use crate::models::scratch::{ExecutionScratch, WeightMatrix};
use dubu_kernels::kernels::{Device, GpuBuffer, deltanet, hyperconn, norm};
use dubu_kv::kv::{PagedKvCache, SequenceKv};
use std::time::Instant;

#[inline]
fn resolve_qwen4_gpu_graph(
    override_opt: Option<bool>,
    recipe_gpu_graph: bool,
    platform_ok: bool,
) -> bool {
    override_opt.unwrap_or(recipe_gpu_graph && platform_ok)
}

#[allow(clippy::too_many_arguments)]
fn host_deltanet_gates(
    dev: &Device,
    ba_buf: &GpuBuffer,
    ssm_dt: &GpuBuffer,
    ssm_a: &GpuBuffer,
    batch: usize,
    nvh: usize,
    ba_off: usize,
    ba_str: usize,
) -> Result<(Vec<f32>, Vec<f32>)> {
    let slots = batch
        .checked_mul(nvh)
        .ok_or_else(|| ModelError::Unsupported("deltanet gate slot overflow".into()))?;
    if batch == 0 || nvh == 0 {
        return Ok((vec![0.0f32; slots], vec![0.0f32; slots]));
    }
    let needed_ba = batch
        .checked_sub(1)
        .and_then(|last| {
            last.checked_mul(ba_str)
                .and_then(|v| v.checked_add(ba_off))
                .and_then(|v| v.checked_add(nvh.checked_mul(2)?))
        })
        .ok_or_else(|| ModelError::Unsupported("deltanet gate index overflow".into()))?;
    let ba_host = dev.read_f32(ba_buf)?;
    let dt_host = dev.read_f32(ssm_dt)?;
    let sa_host = dev.read_f32(ssm_a)?;
    if ba_host.len() < needed_ba || dt_host.len() < nvh || sa_host.len() < nvh {
        return Err(ModelError::Unsupported(format!(
            "deltanet gate host buffers too small: ba={} < {needed_ba}, dt={} < {nvh}, sa={} < {nvh}",
            ba_host.len(),
            dt_host.len(),
            sa_host.len(),
        )));
    }
    let mut b_h = vec![0.0f32; slots];
    let mut g_h = vec![0.0f32; slots];
    for t in 0..batch {
        let row_off = t * ba_str + ba_off;
        for vh in 0..nvh {
            b_h[t * nvh + vh] = cpu_sigmoid(ba_host[row_off + vh]);
            let ain = ba_host[row_off + nvh + vh] + dt_host[vh];
            let sp = ain.max(0.0) + (1.0 + (-ain.abs()).exp()).ln();
            g_h[t * nvh + vh] = sp * sa_host[vh];
        }
    }
    Ok((b_h, g_h))
}

#[allow(clippy::too_many_arguments)]
pub fn gpu_forward_qwen4_core(
    dev: &Device,
    cfg: &ModelConfig,
    weights: &Qwen4Weights,
    token_embd: &WeightMatrix,
    lm_head: &WeightMatrix,
    tokens: &[u32],
    kv: &mut PagedKvCache,
    seqs: &mut [&mut SequenceKv],
    start_pos: usize,
    scratch: &mut ExecutionScratch,
    verify_k: usize,
    mut profile: Option<&mut Qwen4DecodeProfile>,
    mut scoped: Option<&mut ScopedRunControl<'_>>,
    lora: Option<LoraRuntimeContext<'_>>,
    batched: Option<BatchedSeqs<'_>>,
    mut verify_ckpts: Option<&mut [dubu_kv::kv::RecurrentStateSnapshot]>,
    draft_mode: bool,
    dist: Option<&DistContext>,
    npu: Option<&dubu_npu::npu::NpuSession>,
) -> Result<()> {
    let pp_dist = dist.filter(|d| d.is_pp());
    let pp_rank = pp_dist.map_or(0, DistContext::rank);
    let pp_ws = pp_dist.map_or(1, DistContext::world_size);
    const PP_TAG_QWEN4: u64 = 0x5134_0001;
    let batch = tokens.len();
    let is_batched = batched.is_some();
    let verify_k = verify_k.clamp(1, batch);
    let h = cfg.hidden_size;
    let q4 = &cfg.frontier.qwen4;
    let hc = q4.hc_mult.max(1);
    let hc_dim = hc * h;
    let eps = cfg.rms_norm_eps;
    let launches_before = dev.launch_count();
    let t_total = Instant::now();
    if is_batched {
        for s in seqs.iter_mut() {
            kv.ensure_capacity(dev, s, s.seq_len + 1)?;
        }
    } else {
        kv.ensure_capacity(dev, seqs[0], start_pos + batch)?;
    }

    let mut owned_prof =
        if profile.is_none() && scoped.as_ref().is_some_and(|s| s.opts.sync_profile) {
            Some(Qwen4DecodeProfile::default())
        } else {
            None
        };
    let mut profile: Option<&mut Qwen4DecodeProfile> = match profile.take() {
        Some(p) => Some(p),
        None => owned_prof.as_mut(),
    };

    let run_embed = scoped.as_ref().is_none_or(|s| s.opts.run_embed);
    let run_lm_head = scoped.as_ref().is_none_or(|s| s.opts.run_lm_head);
    let capture_hidden = scoped.as_ref().is_some_and(|s| s.opts.capture_layer_hidden);

    // Start async SSD/host PLE lookup before GPU token_embd + hc_expand_init so I/O overlaps.
    let mut ple_prefetch = if let Some(ple_tbl) = &weights.per_layer_tok_embd {
        let any_ple_layer = weights.layers.iter().enumerate().any(|(il, l)| {
            l.ple.is_some() && scoped.as_ref().is_none_or(|s| s.should_run_layer(il))
        });
        if any_ple_layer {
            let pad_tok = q4.ple_pad_token();
            let idx = if is_batched {
                let mut all = Vec::with_capacity(batch * q4.ple_n_heads);
                for (b, s) in seqs.iter().enumerate() {
                    let prev = s.token_history.len();
                    let sl = s.seq_len.min(prev);
                    let one = compute_ngram_hash_indices(
                        &s.token_history[..sl],
                        &tokens[b..b + 1],
                        None,
                        q4.ple_ngram_size,
                        q4.ple_n_heads,
                        q4.ple_heads_per_ngram,
                        &q4.ple_multipliers,
                        &q4.ple_vocab_sizes,
                        &q4.ple_offsets,
                        pad_tok,
                    );
                    all.extend_from_slice(&one);
                }
                all
            } else {
                let prev_len = seqs[0].token_history.len();
                let hist_slice = if start_pos <= prev_len {
                    &seqs[0].token_history[..start_pos]
                } else {
                    &seqs[0].token_history[..]
                };
                compute_ngram_hash_indices(
                    hist_slice,
                    tokens,
                    None,
                    q4.ple_ngram_size,
                    q4.ple_n_heads,
                    q4.ple_heads_per_ngram,
                    &q4.ple_multipliers,
                    &q4.ple_vocab_sizes,
                    &q4.ple_offsets,
                    pad_tok,
                )
            };
            Some(ple_tbl.prefetch_rows_async(idx, weights.per_layer_tok_embd_scale))
        } else {
            None
        }
    } else {
        None
    };

    if run_embed {
        if profile.is_some() {
            let _ = dev.sync();
        }
        let t_emb = profile.as_ref().map(|_| Instant::now());
        if let Some(d) = pp_dist
            && pp_rank > 0
        {
            let res_buf = scratch.residual.clone();
            crate::models::arch::dist_pp_recv_residual(
                dev,
                &*d.comm,
                pp_rank - 1,
                PP_TAG_QWEN4,
                &res_buf,
                scratch,
                batch * hc_dim,
            )?;
        } else {
            token_embd.embed_gather_tokens(dev, tokens, &scratch.x);
            if let Some(sc) = scoped.as_mut() {
                sc.record_embed_hidden(dev, &scratch.x, batch, h)?;
            }
            hyperconn::hc_expand_init(dev, &scratch.x, &scratch.residual, batch, hc, h);
            if let Some(sc) = scoped.as_mut() {
                let row_bytes = token_embd.gpu_bytes() / (token_embd.rows().max(1) as u64);
                sc.profile.active_bytes += row_bytes * (batch as u64);
            }
        }
        if let (Some(prof), Some(t0)) = (profile.as_deref_mut(), t_emb) {
            let _ = dev.sync();
            prof.embed_ms += t0.elapsed().as_secs_f64() * 1000.0;
        }
    }

    let mut ple_emb_gpu: Option<GpuBuffer> = None;

    let layer_has_ple = |idx: usize| -> bool {
        idx.checked_sub(weights.layer_offset).is_some_and(|local| {
            local < weights.layers.len() && weights.layers[local].ple.is_some()
        }) && weights.per_layer_tok_embd.is_some()
    };

    let mut xn_ready = false;
    let mut xn_fwht_q8_ready = false;
    let mut xn_f32_fwht_ready = false;
    let mut xn_slim_ready = false;
    if batch == 1 && !is_batched {
        if let Some(pf) = ple_prefetch.take() {
            let t_pf = profile.as_ref().map(|_| Instant::now());
            let gathered = pf.wait()?;
            ExecutionScratch::ensure_gpu_f32(dev, &mut scratch.q4_ple_emb, gathered.len());
            dev.write_bytes(&scratch.q4_ple_emb, bytemuck::cast_slice(&gathered));
            ple_emb_gpu = Some(scratch.q4_ple_emb.clone());
            if let (Some(prof), Some(t0)) = (profile.as_deref_mut(), t_pf) {
                prof.ple_ms += t0.elapsed().as_secs_f64() * 1000.0;
            }
        }
        // Pre-allocate recurrent state buffers before graph capture so no HashMap insert allocates inside capture.
        for (local_il, layer) in weights.layers.iter().enumerate() {
            let il = weights.layer_offset + local_il;
            if let Some(ple) = &layer.ple {
                let hist = (q4.ple_conv_kernel - 1) * q4.ple_ngram_size;
                let ple_slot = 10_000 + il;
                seqs[0]
                    .conv_states
                    .entry(ple_slot)
                    .or_insert_with(|| gpu_zero_f32(dev, hist * hc_dim));
                let _ = ple;
            }
            if matches!(&layer.attn, Qwen4AttnWeights::Linear { .. }) {
                let dk = q4.ssm_d_k;
                let dv = q4.ssm_d_v;
                let nkh = q4.ssm_k_heads;
                let nvh = q4.ssm_v_heads;
                let conv_ch = 2 * dk * nkh + dv * nvh;
                let hist = q4.ssm_d_conv - 1;
                seqs[0]
                    .conv_states
                    .entry(il)
                    .or_insert_with(|| gpu_zero_f32(dev, hist * conv_ch));
                seqs[0]
                    .ssm_states
                    .entry(il)
                    .or_insert_with(|| gpu_zero_f32(dev, nvh * dk * dv));
            } else if matches!(
                &layer.attn,
                Qwen4AttnWeights::Qsa {
                    index_k_proj: Some(_),
                    ..
                }
            ) {
                let ratio = q4.compress_ratio_for_layer(il);
                let idx_dim = q4.qsa_indexer_dim;
                let total_len = start_pos + 1;
                let init_cap = total_len.max(4096).min(cfg.max_context_len.max(total_len));
                let alloc_raw = init_cap.next_power_of_two() * idx_dim;
                let needed_raw = total_len * idx_dim;
                let mut idx_reallocated = false;
                if let Some(existing) = seqs[0].indexer_k_raw.get(&il) {
                    if existing.len < needed_raw {
                        let grown = dev.empty_f32(alloc_raw);
                        let copy_len = start_pos.saturating_mul(idx_dim).min(existing.len);
                        if copy_len > 0 {
                            copy_slice(dev, existing, &grown, 0, 0, copy_len);
                        }
                        seqs[0].indexer_k_raw.insert(il, grown);
                        idx_reallocated = true;
                    }
                } else {
                    seqs[0].indexer_k_raw.insert(il, dev.empty_f32(alloc_raw));
                    idx_reallocated = true;
                }
                let n_pools = total_len / ratio;
                let needed_pools = (n_pools + 1) * idx_dim;
                let alloc_pools = (init_cap.next_power_of_two() / ratio + 1) * idx_dim;
                let done = *seqs[0].indexer_k_pooled_blocks.get(&il).unwrap_or(&0);
                if let Some(existing) = seqs[0].indexer_k_pool.get(&il) {
                    if existing.len < needed_pools {
                        let grown = dev.empty_f32(alloc_pools);
                        let copy_len = done.saturating_mul(idx_dim).min(existing.len);
                        if copy_len > 0 {
                            copy_slice(dev, existing, &grown, 0, 0, copy_len);
                        }
                        seqs[0].indexer_k_pool.insert(il, grown);
                        idx_reallocated = true;
                    }
                } else {
                    seqs[0]
                        .indexer_k_pool
                        .insert(il, dev.empty_f32(alloc_pools));
                    idx_reallocated = true;
                }
                if idx_reallocated {
                    seqs[0].clear_gpu_graphs();
                }
            }
        }
        seqs[0].sync_gpu_graph_gen(scratch.byte_len());
    }

    #[cfg(all(feature = "hip", target_os = "linux"))]
    let use_device_pos_qsa = batch == 1
        && !is_batched
        && !draft_mode
        && (cfg.head_dim == 128 || cfg.head_dim == 256)
        && q4.qsa_indexer_dim <= 256
        && scratch.batch_positions.len >= 1
        && scratch.batch_seq_lens.len >= 1
        && scratch.attn_split_out.len >= cfg.n_heads * (cfg.head_dim + 2)
        && {
            static QSA_GPU_POS: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
            dubu_kernels::kernels::env::cached_env_bool(
                &QSA_GPU_POS,
                "DUBU_QWEN4_QSA_GPU_POS",
                true,
            )
        }
        && weights.layers.iter().enumerate().all(|(local_il, layer)| {
            if let Qwen4AttnWeights::Qsa {
                index_q_proj: Some(_),
                index_k_proj: Some(_),
                ..
            } = &layer.attn
            {
                let il = weights.layer_offset + local_il;
                let ratio = q4.compress_ratio_for_layer(il);
                let n_top_pools = (q4.qsa_top_k / ratio).max(1);
                ((start_pos + 1) / ratio) <= n_top_pools
            } else {
                true
            }
        });
    #[cfg(not(all(feature = "hip", target_os = "linux")))]
    let use_device_pos_qsa = false;

    let dev_pos_bufs = if use_device_pos_qsa {
        #[cfg(all(feature = "hip", target_os = "linux"))]
        let set_pos_hip = dubu_kernels::kernels::hiprtc::try_qsa_set_pos_b1_w32(
            dev,
            &scratch.batch_positions,
            &scratch.batch_seq_lens,
            start_pos as u32,
        );
        #[cfg(not(all(feature = "hip", target_os = "linux")))]
        let set_pos_hip = false;
        if !set_pos_hip {
            dubu_kernels::kernels::sampling::write_u32_at(
                dev,
                &scratch.batch_positions,
                0,
                start_pos as u32,
            );
            dubu_kernels::kernels::sampling::write_u32_at(
                dev,
                &scratch.batch_seq_lens,
                0,
                (start_pos + 1) as u32,
            );
        }
        Some((
            scratch.batch_positions.clone(),
            scratch.batch_seq_lens.clone(),
        ))
    } else {
        None
    };

    let qwen4_graph_enabled = {
        static GPU_GRAPH: std::sync::OnceLock<Option<bool>> = std::sync::OnceLock::new();
        let override_opt = *GPU_GRAPH
            .get_or_init(|| dubu_kernels::kernels::env::env_opt_bool("DUBU_QWEN4_GPU_GRAPH"));
        resolve_qwen4_gpu_graph(
            override_opt,
            dev.recipe_gpu_graph(),
            cfg!(any(
                all(feature = "hip", target_os = "linux"),
                feature = "cuda"
            )),
        )
    };
    let qwen4_graph_base_ok = batch == 1
        && !is_batched
        && qwen4_graph_enabled
        && dev.supports_graph_capture()
        && !seqs[0].gpu_graph_disabled
        && lora.is_none()
        && profile.is_none()
        && scoped.is_none()
        && verify_ckpts.is_none()
        && npu.is_none_or(|n| !n.has_gemm_executor())
        && !draft_mode;
    let layer_graph_eligible = |li: usize| -> bool {
        let layer = &weights.layers[li];
        qwen4_graph_base_ok
            && !matches!(
                layer.ffn.gate_exps,
                crate::models::arch::PackedMoeProj::HostSpilled(_)
            )
            && !matches!(
                layer.ffn.up_exps,
                crate::models::arch::PackedMoeProj::HostSpilled(_)
            )
            && !matches!(
                layer.ffn.down_exps,
                crate::models::arch::PackedMoeProj::HostSpilled(_)
            )
    };
    let is_gdn_graphable = |li: usize| -> bool {
        layer_graph_eligible(li)
            && matches!(&weights.layers[li].attn, Qwen4AttnWeights::Linear { .. })
    };

    let mut run_q4_layer = |local_il: usize,
                            can_graph_qsa_ffn: bool,
                            ple_emb: Option<&GpuBuffer>,
                            seqs: &mut [&mut SequenceKv],
                            scratch: &mut ExecutionScratch,
                            profile: &mut Option<&mut Qwen4DecodeProfile>,
                            verify_ckpts: &mut Option<
        &mut [dubu_kv::kv::RecurrentStateSnapshot],
    >,
                            scoped: &mut Option<&mut ScopedRunControl<'_>>,
                            xn_r: &mut bool,
                            xn_f: &mut bool,
                            xn_ff: &mut bool,
                            xn_s: &mut bool|
     -> Result<()> {
        let layer = &weights.layers[local_il];
        let il = weights.layer_offset + local_il;
        let mut xn_ready = *xn_r;
        let mut xn_fwht_q8_ready = *xn_f;
        let mut xn_f32_fwht_ready = *xn_ff;
        let mut xn_slim_ready = *xn_s;
        if let (Some(ple), Some(pemb)) = (&layer.ple, ple_emb) {
            let t_ple = profile.as_ref().map(|_| Instant::now());
            ple.key.linear_with_q8_1_blocksum(
                dev,
                pemb,
                &scratch.q4_ple_k,
                &scratch.partial_scratch,
                &scratch.x_q8_qs_alt,
                &scratch.x_q8_scales_alt,
                &scratch.x_q8_sums_alt,
                batch,
            );
            ple.value.linear_with_q8_1_blocksum(
                dev,
                pemb,
                &scratch.q4_ple_v,
                &scratch.partial_scratch,
                &scratch.x_q8_qs_alt,
                &scratch.x_q8_scales_alt,
                &scratch.x_q8_sums_alt,
                batch,
            );
            #[cfg(all(feature = "hip", target_os = "linux"))]
            let ple_norm_hip = batch == 1
                && dubu_kernels::kernels::hiprtc::try_qwen4_ple_gated_norm_conv_in_b1_w32(
                    dev,
                    &scratch.q4_ple_k,
                    &scratch.residual,
                    &scratch.q4_ple_v,
                    &ple.norm_key,
                    &ple.norm_query,
                    &ple.norm_conv,
                    &scratch.q4_hc_gate,
                    &scratch.q4_ple_conv,
                    hc,
                    h,
                    eps,
                );
            #[cfg(not(all(feature = "hip", target_os = "linux")))]
            let ple_norm_hip = false;
            if !ple_norm_hip {
                hyperconn::qwen4_ple_gated_norm_conv_in(
                    dev,
                    &scratch.q4_ple_k,
                    &scratch.residual,
                    &scratch.q4_ple_v,
                    &ple.norm_key,
                    &ple.norm_query,
                    &ple.norm_conv,
                    &scratch.q4_hc_gate,
                    &scratch.q4_ple_conv,
                    batch,
                    hc,
                    h,
                    eps,
                );
            }

            let hist = (q4.ple_conv_kernel - 1) * q4.ple_ngram_size;
            let ple_slot = 10_000 + il;
            if is_batched {
                for s in seqs.iter_mut() {
                    s.conv_states
                        .entry(ple_slot)
                        .or_insert_with(|| gpu_zero_f32(dev, hist * hc_dim));
                }
                let cstates: Vec<&GpuBuffer> = seqs
                    .iter()
                    .filter_map(|s| s.conv_states.get(&ple_slot))
                    .collect();
                if cstates.len() == batch {
                    deltanet::ssm_conv1d_slots(
                        dev,
                        &scratch.q4_ple_conv,
                        &cstates,
                        &ple.conv1d,
                        &scratch.q4_xn,
                        hc_dim,
                        hc_dim,
                        q4.ple_conv_kernel,
                        q4.ple_ngram_size,
                        true,
                    );
                }
            } else if let Some(ckpts) = verify_ckpts.as_deref_mut()
                && batch > 1
            {
                let cstate = seqs[0]
                    .conv_states
                    .entry(ple_slot)
                    .or_insert_with(|| gpu_zero_f32(dev, hist * hc_dim));
                for step in 0..batch {
                    deltanet::ssm_conv1d_slot(
                        dev,
                        &scratch.q4_ple_conv,
                        cstate,
                        &ple.conv1d,
                        &scratch.q4_xn,
                        step,
                        hc_dim,
                        hc_dim,
                        q4.ple_conv_kernel,
                        q4.ple_ngram_size,
                        true,
                    );
                    if step < ckpts.len() {
                        ckpts[step].copy_conv_entry(dev, ple_slot, cstate);
                    }
                }
            } else {
                let cstate = seqs[0]
                    .conv_states
                    .entry(ple_slot)
                    .or_insert_with(|| gpu_zero_f32(dev, hist * hc_dim));
                #[cfg(all(feature = "hip", target_os = "linux"))]
                let ple_conv_hip = batch == 1
                    && dubu_kernels::kernels::hiprtc::try_ssm_conv1d_b1_w32(
                        dev,
                        &scratch.q4_ple_conv,
                        cstate,
                        &ple.conv1d,
                        &scratch.q4_xn,
                        hc_dim,
                        q4.ple_conv_kernel,
                        q4.ple_ngram_size,
                        true,
                    );
                #[cfg(not(all(feature = "hip", target_os = "linux")))]
                let ple_conv_hip = false;
                if !ple_conv_hip {
                    deltanet::ssm_conv1d(
                        dev,
                        &scratch.q4_ple_conv,
                        cstate,
                        &ple.conv1d,
                        &scratch.q4_xn,
                        batch,
                        hc_dim,
                        q4.ple_conv_kernel,
                        q4.ple_ngram_size,
                        true,
                    );
                }
            }
            let attn_di_is_uma = layer
                .attn_hc
                .down_inject
                .as_ref()
                .is_some_and(WeightMatrix::expects_fwht_input);
            let attn_skip_prefill_q8 =
                batch > dev.profile.dense_gemv_max_batch.min(8) && attn_di_is_uma;
            let attn_quant_xn = !attn_skip_prefill_q8
                && h.is_multiple_of(32)
                && (((1..=4).contains(&batch) && dev.supports_f16)
                    || (batch > dev.profile.dense_gemv_max_batch.min(8)
                        && (dev.supports_f16 || dev.supports_cmma_i8_i32)));
            let attn_xn_fwht =
                attn_quant_xn && want_hc_xn_fwht_q8(dev, &layer.attn_hc, batch, hc, h, scratch);
            if attn_xn_fwht {
                #[cfg(all(feature = "hip", target_os = "linux"))]
                let add2_hip = batch == 1
                    && dubu_kernels::kernels::hiprtc::try_qwen4_hc_add2_grouped_rms_norm_b1_w32(
                        dev,
                        &scratch.residual,
                        &scratch.q4_hc_gate,
                        &scratch.q4_xn,
                        &layer.attn_hc.norm,
                        Some(&scratch.q4_xn),
                        Some(&scratch.x_q8_qs),
                        Some(&scratch.x_q8_scales),
                        Some(&scratch.x_q8_sums),
                        hc,
                        h,
                        eps,
                        true,
                    );
                #[cfg(not(all(feature = "hip", target_os = "linux")))]
                let add2_hip = false;
                if !add2_hip {
                    hyperconn::qwen4_hc_add2_and_grouped_rms_norm_fwht_q8_1_blocksum(
                        dev,
                        &scratch.residual,
                        &scratch.q4_hc_gate,
                        &scratch.q4_xn,
                        &layer.attn_hc.norm,
                        Some(&scratch.q4_xn),
                        &scratch.x_q8_qs,
                        &scratch.x_q8_scales,
                        &scratch.x_q8_sums,
                        batch,
                        hc,
                        h,
                        eps,
                    );
                }
            } else {
                #[cfg(all(feature = "hip", target_os = "linux"))]
                let add2_hip = batch == 1
                    && dubu_kernels::kernels::hiprtc::try_qwen4_hc_add2_grouped_rms_norm_b1_w32(
                        dev,
                        &scratch.residual,
                        &scratch.q4_hc_gate,
                        &scratch.q4_xn,
                        &layer.attn_hc.norm,
                        Some(&scratch.q4_xn),
                        if attn_quant_xn {
                            Some(&scratch.x_q8_qs)
                        } else {
                            None
                        },
                        if attn_quant_xn {
                            Some(&scratch.x_q8_scales)
                        } else {
                            None
                        },
                        None,
                        hc,
                        h,
                        eps,
                        false,
                    );
                #[cfg(not(all(feature = "hip", target_os = "linux")))]
                let add2_hip = false;
                if !add2_hip {
                    hyperconn::qwen4_hc_add2_and_grouped_rms_norm_q8_1(
                        dev,
                        &scratch.residual,
                        &scratch.q4_hc_gate,
                        &scratch.q4_xn,
                        &layer.attn_hc.norm,
                        Some(&scratch.q4_xn),
                        if attn_quant_xn {
                            Some(&scratch.x_q8_qs)
                        } else {
                            None
                        },
                        if attn_quant_xn {
                            Some(&scratch.x_q8_scales)
                        } else {
                            None
                        },
                        batch,
                        hc,
                        h,
                        eps,
                    );
                }
            }
            xn_ready = true;
            xn_fwht_q8_ready = attn_xn_fwht;
            xn_f32_fwht_ready = false;
            xn_slim_ready = false;
            if let (Some(prof), Some(t0)) = (profile.as_deref_mut(), t_ple) {
                let _ = dev.sync();
                prof.ple_ms += t0.elapsed().as_secs_f64() * 1000.0;
            }
        }
        // Attention HC mix (collapsed cur -> scratch.q4_cur + scratch.x_q8_{qs,scales})
        let t_hc1 = profile.as_ref().map(|_| Instant::now());
        let skip_attn_cur_f32 = matches!(
            &layer.attn,
            Qwen4AttnWeights::Linear {
                qkv_gate: Some(WeightMatrix::Q8_0SoA { .. }),
                qkv_gate_ba_fused: true,
                ..
            } | Qwen4AttnWeights::Linear {
                qkv_gate: Some(WeightMatrix::Q8_0SoA { .. }),
                beta_alpha: Some(WeightMatrix::Q8_0SoA { .. }),
                ..
            }
        ) && batch > dev.profile.dense_gemv_max_batch.min(8)
            && dev.auto_prefers_cmma_i8()
            && h.is_multiple_of(32);
        let attn_want_fwht = batch == 1
            && dev.supports_native_dp4a
            && dev.supports_f16
            && dev.plane_size_min >= 16
            && h.is_multiple_of(32)
            && match &layer.attn {
                Qwen4AttnWeights::Linear {
                    qkv_gate: Some(m), ..
                } => m.supports_fwht_q8_1_dp4a(dev),
                Qwen4AttnWeights::Linear { wqkv: Some(m), .. } => m.supports_fwht_q8_1_dp4a(dev),
                Qwen4AttnWeights::Qsa { wq, wk, wv, .. } => {
                    wq.supports_fwht_q8_1_dp4a(dev)
                        && wk.supports_fwht_q8_1_dp4a(dev)
                        && wv.supports_fwht_q8_1_dp4a(dev)
                }
                _ => false,
            };
        let attn_consumers_uma = match &layer.attn {
            Qwen4AttnWeights::Linear {
                qkv_gate: Some(m), ..
            } => m.expects_fwht_input(),
            Qwen4AttnWeights::Linear {
                wqkv: Some(mq),
                wqkv_gate: Some(mg),
                ..
            } => mq.expects_fwht_input() && mg.expects_fwht_input(),
            Qwen4AttnWeights::Qsa { wq, wk, wv, .. } => {
                wq.expects_fwht_input() && wk.expects_fwht_input() && wv.expects_fwht_input()
            }
            _ => false,
        };
        let attn_emit_plain_q8 = !(batch > dev.profile.dense_gemv_max_batch.min(8)
            && attn_consumers_uma)
            && !(batch == 1
                && attn_want_fwht
                && match &layer.attn {
                    Qwen4AttnWeights::Linear {
                        qkv_gate: Some(m),
                        qkv_gate_ba_fused,
                        beta_alpha,
                        ..
                    } => {
                        !m.can_gemv_q8_0_b1()
                            && (*qkv_gate_ba_fused
                                || beta_alpha.as_ref().is_none_or(|b| !b.can_gemv_q8_0_b1()))
                    }
                    Qwen4AttnWeights::Qsa { wq, wk, wv, .. } => {
                        !wq.can_gemv_q8_0_b1() && !wk.can_gemv_q8_0_b1() && !wv.can_gemv_q8_0_b1()
                    }
                    _ => false,
                });
        let attn_emit_cur_f32_fwht =
            can_rq_prefill_hc(dev, &layer.attn_hc, batch, hc, h) && attn_consumers_uma;
        let (attn_cur_fwht_q8, attn_cur_f32_fwht) = gpu_q4_hc_mix_into_inner(
            dev,
            &layer.attn_hc,
            batch,
            hc,
            h,
            eps,
            true,
            xn_ready,
            scratch,
            attn_emit_plain_q8,
            !skip_attn_cur_f32,
            attn_want_fwht,
            xn_fwht_q8_ready,
            attn_emit_cur_f32_fwht,
            xn_f32_fwht_ready,
            xn_slim_ready,
        );
        if let (Some(prof), Some(t0)) = (profile.as_deref_mut(), t_hc1) {
            let _ = dev.sync();
            prof.hc_ms += t0.elapsed().as_secs_f64() * 1000.0;
        }

        match &layer.attn {
            Qwen4AttnWeights::Linear {
                qkv_gate,
                qkv_gate_ba_fused,
                wqkv,
                wqkv_gate,
                beta_alpha,
                ssm_beta,
                ssm_alpha,
                ssm_dt,
                ssm_a,
                ssm_conv1d,
                ssm_norm,
                ssm_out,
            } => {
                let t_dn = profile.as_ref().map(|_| Instant::now());
                let dk = q4.ssm_d_k;
                let dv = q4.ssm_d_v;
                let nkh = q4.ssm_k_heads;
                let nvh = q4.ssm_v_heads;
                let k_dim = dk * nkh;
                let v_dim = dv * nvh;
                let conv_ch = 2 * k_dim + v_dim;
                let reuse_cur_q8 =
                    (attn_emit_plain_q8 && batch == 1 && dev.supports_f16 && h.is_multiple_of(32))
                        || batch > dev.profile.dense_gemv_max_batch.min(8);

                let x_stride = if let Some(m) = qkv_gate {
                    if reuse_cur_q8 && batch == 1 && dev.supports_f16 && m.can_gemv_q8_0_b1() {
                        m.linear_prequantized_q8_1(
                            dev,
                            &scratch.x_q8_qs,
                            &scratch.x_q8_scales,
                            &scratch.q,
                        );
                    } else if attn_cur_fwht_q8
                        && batch == 1
                        && if draft_mode {
                            m.linear_prequantized_fwht_q8_1_draft(
                                dev,
                                &scratch.mm_moe_tile_meta,
                                &scratch.q4_moe_grouped_out,
                                &scratch.q,
                            ) || m.linear_prequantized_fwht_q8_1_blocksum(
                                dev,
                                &scratch.mm_moe_tile_meta,
                                &scratch.q4_moe_grouped_out,
                                &scratch.x_q8_sums,
                                &scratch.q,
                            )
                        } else {
                            qwen4_linear_prequantized_fwht_q8_1_blocksum(
                                m,
                                dev,
                                &scratch.mm_moe_tile_meta,
                                &scratch.q4_moe_grouped_out,
                                &scratch.x_q8_sums,
                                &scratch.q,
                            )
                        }
                    {
                    } else if !(batch > 1
                        && npu.is_some_and(|n| {
                            batch >= n.config.effective_prefill_min_batch()
                                && lora.is_none()
                                && (crate::models::npu_bridge::try_linear_m_split_gpu_npu(
                                    dev,
                                    Some(n),
                                    m,
                                    &scratch.q4_cur,
                                    &scratch.q,
                                    &scratch.partial_scratch,
                                    batch,
                                    false,
                                ) || crate::models::npu_bridge::try_linear_npu(
                                    dev,
                                    n,
                                    m,
                                    &scratch.q4_cur,
                                    &scratch.q,
                                    batch,
                                    false,
                                ))
                        }))
                    {
                        if attn_cur_f32_fwht
                            && m.expects_fwht_input()
                            && scratch.q4_hc_gate.len >= batch * h
                        {
                            m.linear_pre_fwht(
                                dev,
                                &scratch.q4_hc_gate,
                                &scratch.q,
                                &scratch.partial_scratch,
                                batch,
                            );
                        } else if reuse_cur_q8 && !m.expects_fwht_input() {
                            m.linear_with_q8_1_reuse_x(
                                dev,
                                &scratch.q4_cur,
                                &scratch.q,
                                &scratch.partial_scratch,
                                &scratch.x_q8_qs,
                                &scratch.x_q8_scales,
                                &scratch.x_q8_sums,
                                batch,
                            );
                        } else {
                            m.linear_with_q8_1_blocksum(
                                dev,
                                &scratch.q4_cur,
                                &scratch.q,
                                &scratch.partial_scratch,
                                &scratch.x_q8_qs_alt,
                                &scratch.x_q8_scales_alt,
                                &scratch.x_q8_sums_alt,
                                batch,
                            );
                        }
                    }
                    if *qkv_gate_ba_fused {
                        conv_ch + v_dim + 2 * nvh
                    } else {
                        conv_ch + v_dim
                    }
                } else {
                    let mq = wqkv.as_ref().unwrap();
                    let mg = wqkv_gate.as_ref().unwrap();
                    for (mat, dst) in [(mq, &scratch.q), (mg, &scratch.q4_q_gate)] {
                        if reuse_cur_q8 && batch == 1 && dev.supports_f16 && mat.can_gemv_q8_0_b1()
                        {
                            mat.linear_prequantized_q8_1(
                                dev,
                                &scratch.x_q8_qs,
                                &scratch.x_q8_scales,
                                dst,
                            );
                        } else if attn_cur_fwht_q8
                            && batch == 1
                            && if draft_mode {
                                mat.linear_prequantized_fwht_q8_1_draft(
                                    dev,
                                    &scratch.mm_moe_tile_meta,
                                    &scratch.q4_moe_grouped_out,
                                    dst,
                                ) || mat.linear_prequantized_fwht_q8_1_blocksum(
                                    dev,
                                    &scratch.mm_moe_tile_meta,
                                    &scratch.q4_moe_grouped_out,
                                    &scratch.x_q8_sums,
                                    dst,
                                )
                            } else {
                                qwen4_linear_prequantized_fwht_q8_1_blocksum(
                                    mat,
                                    dev,
                                    &scratch.mm_moe_tile_meta,
                                    &scratch.q4_moe_grouped_out,
                                    &scratch.x_q8_sums,
                                    dst,
                                )
                            }
                        {
                        } else if !(batch > 1
                            && npu.is_some_and(|n| {
                                batch >= n.config.effective_prefill_min_batch()
                                    && lora.is_none()
                                    && (crate::models::npu_bridge::try_linear_m_split_gpu_npu(
                                        dev,
                                        Some(n),
                                        mat,
                                        &scratch.q4_cur,
                                        dst,
                                        &scratch.partial_scratch,
                                        batch,
                                        false,
                                    ) || crate::models::npu_bridge::try_linear_npu(
                                        dev,
                                        n,
                                        mat,
                                        &scratch.q4_cur,
                                        dst,
                                        batch,
                                        false,
                                    ))
                            }))
                        {
                            if attn_cur_f32_fwht
                                && mat.expects_fwht_input()
                                && scratch.q4_hc_gate.len >= batch * h
                            {
                                mat.linear_pre_fwht(
                                    dev,
                                    &scratch.q4_hc_gate,
                                    dst,
                                    &scratch.partial_scratch,
                                    batch,
                                );
                            } else if reuse_cur_q8 && !mat.expects_fwht_input() {
                                mat.linear_with_q8_1_reuse_x(
                                    dev,
                                    &scratch.q4_cur,
                                    dst,
                                    &scratch.partial_scratch,
                                    &scratch.x_q8_qs,
                                    &scratch.x_q8_scales,
                                    &scratch.x_q8_sums,
                                    batch,
                                );
                            } else {
                                mat.linear_with_q8_1_blocksum(
                                    dev,
                                    &scratch.q4_cur,
                                    dst,
                                    &scratch.partial_scratch,
                                    &scratch.x_q8_qs_alt,
                                    &scratch.x_q8_scales_alt,
                                    &scratch.x_q8_sums_alt,
                                    batch,
                                );
                            }
                        }
                    }
                    conv_ch
                };

                if *qkv_gate_ba_fused {
                    // Already projected into scratch.q[.. + conv_ch + v_dim .. conv_ch + v_dim + 2*nvh]
                } else if let Some(mba) = beta_alpha {
                    if reuse_cur_q8 && batch == 1 && dev.supports_f16 && mba.can_gemv_q8_0_b1() {
                        mba.linear_prequantized_q8_1(
                            dev,
                            &scratch.x_q8_qs,
                            &scratch.x_q8_scales,
                            &scratch.q4_ba,
                        );
                    } else if reuse_cur_q8 {
                        mba.linear_with_q8_1_reuse_x(
                            dev,
                            &scratch.q4_cur,
                            &scratch.q4_ba,
                            &scratch.partial_scratch,
                            &scratch.x_q8_qs,
                            &scratch.x_q8_scales,
                            &scratch.x_q8_sums,
                            batch,
                        );
                    } else {
                        #[cfg(all(feature = "hip", target_os = "linux"))]
                        let ba_hip = if batch == 1
                            && let WeightMatrix::F32 {
                                buf: ba_w,
                                rows: ba_rows,
                                cols: ba_cols,
                            } = mba
                            && *ba_cols == h
                        {
                            dubu_kernels::kernels::hiprtc::try_gemv_f32_b1_w32(
                                dev,
                                ba_w,
                                &scratch.q4_cur,
                                &scratch.q4_ba,
                                None,
                                *ba_rows,
                                h,
                            )
                        } else {
                            false
                        };
                        #[cfg(not(all(feature = "hip", target_os = "linux")))]
                        let ba_hip = false;
                        if !ba_hip {
                            mba.linear(
                                dev,
                                &scratch.q4_cur,
                                &scratch.q4_ba,
                                &scratch.partial_scratch,
                                batch,
                            );
                        }
                    }
                    if lora.is_some() {
                        apply_lora_2d(
                            dev,
                            lora,
                            &format!("blk.{il}.ssm_beta_alpha.weight"),
                            &scratch.q4_cur,
                            &scratch.q4_ba,
                            &scratch.lora_h,
                            batch,
                            2 * nvh,
                        );
                    }
                } else {
                    let mb = ssm_beta.as_ref().unwrap();
                    let ma = ssm_alpha.as_ref().unwrap();
                    mb.linear(
                        dev,
                        &scratch.q4_cur,
                        &scratch.k,
                        &scratch.partial_scratch,
                        batch,
                    );
                    ma.linear(
                        dev,
                        &scratch.q4_cur,
                        &scratch.v,
                        &scratch.partial_scratch,
                        batch,
                    );
                    deltanet::deltanet_gates(
                        dev,
                        &scratch.v,
                        &scratch.k,
                        ssm_dt,
                        ssm_a,
                        &scratch.q4_dn_beta,
                        &scratch.q4_dn_g,
                        batch,
                        nvh,
                    );
                }

                if lora.is_some() {
                    if qkv_gate.is_some() {
                        apply_lora_2d(
                            dev,
                            lora,
                            &format!("blk.{il}.attn_qkv_gate.weight"),
                            &scratch.q4_cur,
                            &scratch.q,
                            &scratch.lora_h,
                            batch,
                            x_stride,
                        );
                    } else {
                        apply_lora_2d(
                            dev,
                            lora,
                            &format!("blk.{il}.attn_qkv.weight"),
                            &scratch.q4_cur,
                            &scratch.q,
                            &scratch.lora_h,
                            batch,
                            conv_ch,
                        );
                        apply_lora_2d(
                            dev,
                            lora,
                            &format!("blk.{il}.attn_gate.weight"),
                            &scratch.q4_cur,
                            &scratch.q4_q_gate,
                            &scratch.lora_h,
                            batch,
                            v_dim,
                        );
                    }
                }

                let hist = q4.ssm_d_conv - 1;
                let pdim = dev.profile.plane_dim as usize;
                let use_split_l2norm = dk <= 4 * pdim && dv <= 4 * pdim && dk <= 128 && dv <= 128;
                if is_batched {
                    for s in seqs.iter_mut() {
                        s.conv_states
                            .entry(il)
                            .or_insert_with(|| gpu_zero_f32(dev, hist * conv_ch));
                    }
                    let cstates: Vec<&GpuBuffer> =
                        seqs.iter().filter_map(|s| s.conv_states.get(&il)).collect();
                    if cstates.len() == batch {
                        if use_split_l2norm {
                            deltanet::deltanet_conv1d_split_l2norm_slots(
                                dev,
                                &scratch.q,
                                &cstates,
                                ssm_conv1d,
                                &scratch.q4_dn_q,
                                &scratch.q4_dn_k,
                                &scratch.q4_dn_v,
                                x_stride,
                                nkh,
                                nvh,
                                dk,
                                dv,
                                q4.ssm_d_conv,
                                eps,
                            );
                        } else {
                            deltanet::ssm_conv1d_slots(
                                dev,
                                &scratch.q,
                                &cstates,
                                ssm_conv1d,
                                &scratch.attn_out,
                                x_stride,
                                conv_ch,
                                q4.ssm_d_conv,
                                1,
                                true,
                            );
                        }
                    }
                    if !use_split_l2norm {
                        split_deltanet_qkv(
                            dev,
                            &scratch.attn_out,
                            &scratch.q4_dn_q,
                            &scratch.q4_dn_k,
                            &scratch.q4_dn_v,
                            batch,
                            k_dim,
                            v_dim,
                        );
                        norm::l2_norm_rows(
                            dev,
                            &scratch.q4_dn_q,
                            &scratch.q4_dn_q,
                            batch * nkh,
                            dk,
                            eps,
                        );
                        norm::l2_norm_rows(
                            dev,
                            &scratch.q4_dn_k,
                            &scratch.q4_dn_k,
                            batch * nkh,
                            dk,
                            eps,
                        );
                    }
                } else if let Some(ckpts) = verify_ckpts.as_deref_mut()
                    && batch > 1
                {
                    let cstate = seqs[0]
                        .conv_states
                        .entry(il)
                        .or_insert_with(|| gpu_zero_f32(dev, hist * conv_ch));
                    for step in 0..batch {
                        if use_split_l2norm {
                            deltanet::deltanet_conv1d_split_l2norm_slot(
                                dev,
                                &scratch.q,
                                cstate,
                                ssm_conv1d,
                                &scratch.q4_dn_q,
                                &scratch.q4_dn_k,
                                &scratch.q4_dn_v,
                                step,
                                x_stride,
                                nkh,
                                nvh,
                                dk,
                                dv,
                                q4.ssm_d_conv,
                                eps,
                            );
                        } else {
                            deltanet::ssm_conv1d_slot(
                                dev,
                                &scratch.q,
                                cstate,
                                ssm_conv1d,
                                &scratch.attn_out,
                                step,
                                x_stride,
                                conv_ch,
                                q4.ssm_d_conv,
                                1,
                                true,
                            );
                        }
                        if step < ckpts.len() {
                            ckpts[step].copy_conv_entry(dev, il, cstate);
                        }
                    }
                    if !use_split_l2norm {
                        split_deltanet_qkv(
                            dev,
                            &scratch.attn_out,
                            &scratch.q4_dn_q,
                            &scratch.q4_dn_k,
                            &scratch.q4_dn_v,
                            batch,
                            k_dim,
                            v_dim,
                        );
                        norm::l2_norm_rows(
                            dev,
                            &scratch.q4_dn_q,
                            &scratch.q4_dn_q,
                            batch * nkh,
                            dk,
                            eps,
                        );
                        norm::l2_norm_rows(
                            dev,
                            &scratch.q4_dn_k,
                            &scratch.q4_dn_k,
                            batch * nkh,
                            dk,
                            eps,
                        );
                    }
                } else {
                    let cstate = seqs[0]
                        .conv_states
                        .entry(il)
                        .or_insert_with(|| gpu_zero_f32(dev, hist * conv_ch));
                    if use_split_l2norm {
                        #[cfg(all(feature = "hip", target_os = "linux"))]
                        let conv_hip = batch == 1
                            && dubu_kernels::kernels::hiprtc::try_deltanet_conv1d_split_l2norm_b1_w32(
                                dev,
                                &scratch.q,
                                cstate,
                                ssm_conv1d,
                                &scratch.q4_dn_q,
                                &scratch.q4_dn_k,
                                &scratch.q4_dn_v,
                                conv_ch,
                                nkh,
                                nvh,
                                dk,
                                dv,
                                q4.ssm_d_conv,
                                eps,
                            );
                        #[cfg(not(all(feature = "hip", target_os = "linux")))]
                        let conv_hip = false;
                        if !conv_hip {
                            deltanet::deltanet_conv1d_split_l2norm(
                                dev,
                                &scratch.q,
                                cstate,
                                ssm_conv1d,
                                &scratch.q4_dn_q,
                                &scratch.q4_dn_k,
                                &scratch.q4_dn_v,
                                batch,
                                x_stride,
                                nkh,
                                nvh,
                                dk,
                                dv,
                                q4.ssm_d_conv,
                                eps,
                            );
                        }
                    } else {
                        deltanet::ssm_conv1d_strided(
                            dev,
                            &scratch.q,
                            cstate,
                            ssm_conv1d,
                            &scratch.attn_out,
                            batch,
                            x_stride,
                            conv_ch,
                            q4.ssm_d_conv,
                            1,
                            true,
                        );
                        split_deltanet_qkv(
                            dev,
                            &scratch.attn_out,
                            &scratch.q4_dn_q,
                            &scratch.q4_dn_k,
                            &scratch.q4_dn_v,
                            batch,
                            k_dim,
                            v_dim,
                        );
                        norm::l2_norm_rows(
                            dev,
                            &scratch.q4_dn_q,
                            &scratch.q4_dn_q,
                            batch * nkh,
                            dk,
                            eps,
                        );
                        norm::l2_norm_rows(
                            dev,
                            &scratch.q4_dn_k,
                            &scratch.q4_dn_k,
                            batch * nkh,
                            dk,
                            eps,
                        );
                    }
                }

                let q_scale = 1.0 / (dk as f32).sqrt();
                let (has_ba, ba_buf, ba_off, ba_str) = if *qkv_gate_ba_fused {
                    (true, &scratch.q, conv_ch + v_dim, x_stride)
                } else if beta_alpha.is_some() {
                    (true, &scratch.q4_ba, 0, 2 * nvh)
                } else {
                    (false, &scratch.q4_ba, 0, 2 * nvh)
                };
                let (z_buf, z_off, z_str) = if qkv_gate.is_some() {
                    (&scratch.q, conv_ch, x_stride)
                } else {
                    (&scratch.q4_q_gate, 0, v_dim)
                };
                let capture_io = scoped.as_ref().is_some_and(|s| s.opts.capture_module_io);
                let ssm_out_name =
                    (lora.is_some() || capture_io).then(|| format!("blk.{il}.ssm_out.weight"));
                let has_ssm_out_lora = ssm_out_name
                    .as_deref()
                    .is_some_and(|n| has_lora_target(lora, n));
                let hook_ssm_out = has_ssm_out_lora || capture_io;
                let mut did_fused_dn_norm_q8_1 = false;
                let mut did_fused_dn_norm_fwht_q8_1 = false;
                if is_batched {
                    let use_fused_step_128 = has_ba
                        && dk == 128
                        && dv.is_multiple_of(8)
                        && (dev.profile.plane_dim == 64
                            || (dev.plane_size_min >= 16
                                && scratch.q4_dn_q.len.is_multiple_of(4)
                                && scratch.q4_dn_k.len.is_multiple_of(4)));
                    if !use_fused_step_128 && has_ba {
                        let (b_h, g_h) = host_deltanet_gates(
                            dev, ba_buf, ssm_dt, ssm_a, batch, nvh, ba_off, ba_str,
                        )?;
                        let gb = dev.create_f32(&b_h);
                        let gg = dev.create_f32(&g_h);
                        copy_slice(dev, &gb, &scratch.q4_dn_beta, 0, 0, b_h.len());
                        copy_slice(dev, &gg, &scratch.q4_dn_g, 0, 0, g_h.len());
                    }
                    for s in seqs.iter_mut() {
                        s.ssm_states
                            .entry(il)
                            .or_insert_with(|| gpu_zero_f32(dev, nvh * dk * dv));
                    }
                    let sstates: Vec<&GpuBuffer> =
                        seqs.iter().filter_map(|s| s.ssm_states.get(&il)).collect();
                    if sstates.len() == batch {
                        if use_fused_step_128 && sstates.iter().all(|s| s.len.is_multiple_of(4)) {
                            deltanet::gated_delta_rule_step_fused_gates_slots(
                                dev,
                                &scratch.q4_dn_q,
                                &scratch.q4_dn_k,
                                &scratch.q4_dn_v,
                                ba_buf,
                                ssm_dt,
                                ssm_a,
                                &sstates,
                                &scratch.q4_dn_out,
                                nkh,
                                nvh,
                                dk,
                                dv,
                                q_scale,
                                ba_off,
                                ba_str,
                            );
                        } else {
                            for (b, sstate) in sstates.iter().enumerate() {
                                deltanet::gated_delta_rule_step_slot(
                                    dev,
                                    &scratch.q4_dn_q,
                                    &scratch.q4_dn_k,
                                    &scratch.q4_dn_v,
                                    &scratch.q4_dn_beta,
                                    &scratch.q4_dn_g,
                                    sstate,
                                    &scratch.q4_dn_out,
                                    b,
                                    nkh,
                                    nvh,
                                    dk,
                                    dv,
                                    q_scale,
                                );
                            }
                        }
                    }
                } else {
                    let sstate = seqs[0]
                        .ssm_states
                        .entry(il)
                        .or_insert_with(|| gpu_zero_f32(dev, nvh * dk * dv));
                    let ssm_out_is_fwht_dp4a = ssm_out.supports_fwht_q8_1_dp4a(dev)
                        && scratch.x_q8_sums_alt.len >= (nvh * dv) / 32;
                    if !has_ssm_out_lora
                        && has_ba
                        && dk == 128
                        && batch == 1
                        && dv.is_multiple_of(32)
                        && dv <= 256
                        && dev.plane_size_min >= 16
                        && dev.supports_f16
                        && ssm_out.can_gemv_q8_0_b1()
                        && scratch.q4_dn_q.len.is_multiple_of(4)
                        && scratch.q4_dn_k.len.is_multiple_of(4)
                        && sstate.len.is_multiple_of(4)
                    {
                        #[cfg(all(feature = "hip", target_os = "linux"))]
                        let dn_hip =
                            dubu_kernels::kernels::hiprtc::try_deltanet_step_128_norm_q8_1_b1_w32(
                                dev,
                                &scratch.q4_dn_q,
                                &scratch.q4_dn_k,
                                &scratch.q4_dn_v,
                                ba_buf,
                                ssm_dt,
                                ssm_a,
                                sstate,
                                ssm_norm,
                                z_buf,
                                None,
                                &scratch.x_q8_qs_alt,
                                &scratch.x_q8_scales_alt,
                                None,
                                nkh,
                                nvh,
                                dv,
                                q_scale,
                                ba_off,
                                z_off,
                                eps,
                                false,
                                true,
                            );
                        #[cfg(not(all(feature = "hip", target_os = "linux")))]
                        let dn_hip = false;
                        if !dn_hip {
                            deltanet::gated_delta_rule_step_fused_gates_gated_rms_q8_1_strided_b1(
                                dev,
                                &scratch.q4_dn_q,
                                &scratch.q4_dn_k,
                                &scratch.q4_dn_v,
                                ba_buf,
                                ssm_dt,
                                ssm_a,
                                sstate,
                                ssm_norm,
                                z_buf,
                                &scratch.x_q8_qs_alt,
                                &scratch.x_q8_scales_alt,
                                nkh,
                                nvh,
                                dk,
                                dv,
                                q_scale,
                                ba_off,
                                z_off,
                                eps,
                            );
                        }
                        did_fused_dn_norm_q8_1 = true;
                    } else if !has_ssm_out_lora
                        && has_ba
                        && dk == 128
                        && batch == 1
                        && dv.is_multiple_of(32)
                        && dv <= 256
                        && ssm_out_is_fwht_dp4a
                        && scratch.q4_dn_q.len.is_multiple_of(4)
                        && scratch.q4_dn_k.len.is_multiple_of(4)
                        && sstate.len.is_multiple_of(4)
                    {
                        #[cfg(all(feature = "hip", target_os = "linux"))]
                        let dn_hip =
                            dubu_kernels::kernels::hiprtc::try_deltanet_step_128_norm_q8_1_b1_w32(
                                dev,
                                &scratch.q4_dn_q,
                                &scratch.q4_dn_k,
                                &scratch.q4_dn_v,
                                ba_buf,
                                ssm_dt,
                                ssm_a,
                                sstate,
                                ssm_norm,
                                z_buf,
                                None,
                                &scratch.x_q8_qs_alt,
                                &scratch.x_q8_scales_alt,
                                Some(&scratch.x_q8_sums_alt),
                                nkh,
                                nvh,
                                dv,
                                q_scale,
                                ba_off,
                                z_off,
                                eps,
                                true,
                                true,
                            );
                        #[cfg(not(all(feature = "hip", target_os = "linux")))]
                        let dn_hip = false;
                        if !dn_hip {
                            deltanet::gated_delta_rule_step_fused_gates_gated_rms_fwht_q8_1_blocksum_strided_b1(
                                dev,
                                &scratch.q4_dn_q,
                                &scratch.q4_dn_k,
                                &scratch.q4_dn_v,
                                ba_buf,
                                ssm_dt,
                                ssm_a,
                                sstate,
                                ssm_norm,
                                z_buf,
                                &scratch.x_q8_qs_alt,
                                &scratch.x_q8_scales_alt,
                                &scratch.x_q8_sums_alt,
                                nkh,
                                nvh,
                                dk,
                                dv,
                                q_scale,
                                ba_off,
                                z_off,
                                eps,
                            );
                        }
                        did_fused_dn_norm_fwht_q8_1 = true;
                    } else if has_ba
                        && dk == 128
                        && batch == 1
                        && dv.is_multiple_of(8)
                        && (dev.profile.plane_dim == 64
                            || (dev.plane_size_min >= 16
                                && scratch.q4_dn_q.len.is_multiple_of(4)
                                && scratch.q4_dn_k.len.is_multiple_of(4)
                                && sstate.len.is_multiple_of(4)))
                    {
                        deltanet::gated_delta_rule_step_fused_gates_strided(
                            dev,
                            &scratch.q4_dn_q,
                            &scratch.q4_dn_k,
                            &scratch.q4_dn_v,
                            ba_buf,
                            ssm_dt,
                            ssm_a,
                            sstate,
                            &scratch.q4_dn_out,
                            batch,
                            nkh,
                            nvh,
                            dk,
                            dv,
                            q_scale,
                            ba_off,
                            ba_str,
                        );
                    } else if let Some(ckpts) = verify_ckpts.as_deref_mut()
                        && batch > 1
                    {
                        let use_fused_step_128 = has_ba
                            && dk == 128
                            && dv.is_multiple_of(8)
                            && (dev.profile.plane_dim == 64
                                || (dev.plane_size_min >= 16
                                    && scratch.q4_dn_q.len.is_multiple_of(4)
                                    && scratch.q4_dn_k.len.is_multiple_of(4)
                                    && sstate.len.is_multiple_of(4)));
                        if !use_fused_step_128 && has_ba {
                            let (b_h, g_h) = host_deltanet_gates(
                                dev, ba_buf, ssm_dt, ssm_a, batch, nvh, ba_off, ba_str,
                            )?;
                            let gb = dev.create_f32(&b_h);
                            let gg = dev.create_f32(&g_h);
                            copy_slice(dev, &gb, &scratch.q4_dn_beta, 0, 0, b_h.len());
                            copy_slice(dev, &gg, &scratch.q4_dn_g, 0, 0, g_h.len());
                        }
                        for step in 0..batch {
                            if use_fused_step_128 {
                                deltanet::gated_delta_rule_step_fused_gates_slot(
                                    dev,
                                    &scratch.q4_dn_q,
                                    &scratch.q4_dn_k,
                                    &scratch.q4_dn_v,
                                    ba_buf,
                                    ssm_dt,
                                    ssm_a,
                                    sstate,
                                    &scratch.q4_dn_out,
                                    step,
                                    nkh,
                                    nvh,
                                    dk,
                                    dv,
                                    q_scale,
                                    ba_off,
                                    ba_str,
                                );
                            } else {
                                deltanet::gated_delta_rule_step_slot(
                                    dev,
                                    &scratch.q4_dn_q,
                                    &scratch.q4_dn_k,
                                    &scratch.q4_dn_v,
                                    &scratch.q4_dn_beta,
                                    &scratch.q4_dn_g,
                                    sstate,
                                    &scratch.q4_dn_out,
                                    step,
                                    nkh,
                                    nvh,
                                    dk,
                                    dv,
                                    q_scale,
                                );
                            }
                            if step < ckpts.len() {
                                ckpts[step].copy_ssm_entry(dev, il, sstate);
                            }
                        }
                    } else if has_ba
                        && dk == 128
                        && batch >= 32
                        && dv.is_multiple_of(32)
                        && dev.has_fixed_plane_dim(32)
                        && dev.supports_cmma_f16_f32
                        && scratch.q4_dn_q.len.is_multiple_of(4)
                        && scratch.q4_dn_k.len.is_multiple_of(4)
                        && sstate.len.is_multiple_of(4)
                        && (dev.profile.backend_name != "rocm-hip"
                            || std::env::var_os("DUBU_DN_PREFILL_WY").is_some_and(|v| v == "1"))
                    {
                        ExecutionScratch::ensure_gpu_f32(
                            dev,
                            &mut scratch.q4_wy_w,
                            (batch * nvh * 128).next_multiple_of(4),
                        );
                        ExecutionScratch::ensure_gpu_f32(
                            dev,
                            &mut scratch.q4_wy_u,
                            batch * nvh * dv,
                        );
                        ExecutionScratch::ensure_gpu_f32(dev, &mut scratch.q4_wy_gcum, batch * nvh);
                        ExecutionScratch::ensure_gpu_f32(
                            dev,
                            &mut scratch.q4_wy_m,
                            batch.div_ceil(32) * nvh * 1024,
                        );
                        deltanet::gated_delta_rule_prefill_chunked_wy_fused_gates_strided(
                            dev,
                            &scratch.q4_dn_q,
                            &scratch.q4_dn_k,
                            &scratch.q4_dn_v,
                            ba_buf,
                            ssm_dt,
                            ssm_a,
                            &scratch.q4_wy_w,
                            &scratch.q4_wy_u,
                            &scratch.q4_wy_gcum,
                            &scratch.q4_wy_m,
                            sstate,
                            &scratch.q4_dn_out,
                            batch,
                            nkh,
                            nvh,
                            dk,
                            dv,
                            q_scale,
                            ba_off,
                            ba_str,
                        );
                    } else if has_ba
                        && dk == 128
                        && ((batch > 1 && dv.is_multiple_of(16) && dev.profile.plane_dim == 64)
                            || (dv.is_multiple_of(32) && dev.profile.plane_dim >= 8 && batch > 1))
                    {
                        #[cfg(all(feature = "hip", target_os = "linux"))]
                        let did_hiprtc_dn = if batch >= 32
                            && dv.is_multiple_of(32)
                            && dev.has_fixed_plane_dim(32)
                            && dev.supports_cmma_f16_f32
                            && std::env::var_os("DUBU_HIPRTC_DN_WY").is_some_and(|v| v == "1")
                        {
                            ExecutionScratch::ensure_gpu_f32(
                                dev,
                                &mut scratch.q4_wy_w,
                                (batch * nvh * 128).next_multiple_of(4),
                            );
                            ExecutionScratch::ensure_gpu_f32(
                                dev,
                                &mut scratch.q4_wy_u,
                                batch * nvh * dv,
                            );
                            ExecutionScratch::ensure_gpu_f32(
                                dev,
                                &mut scratch.q4_wy_gcum,
                                batch * nvh,
                            );
                            ExecutionScratch::ensure_gpu_f32(
                                dev,
                                &mut scratch.q4_wy_m,
                                batch.div_ceil(32) * nvh * 1024,
                            );
                            dubu_kernels::kernels::hiprtc::try_deltanet_wy_prefill_c32_w32(
                                dev,
                                &scratch.q4_dn_q,
                                &scratch.q4_dn_k,
                                &scratch.q4_dn_v,
                                ba_buf,
                                ssm_dt,
                                ssm_a,
                                &scratch.q4_wy_w,
                                &scratch.q4_wy_u,
                                &scratch.q4_wy_gcum,
                                &scratch.q4_wy_m,
                                sstate,
                                &scratch.q4_dn_out,
                                batch,
                                nkh,
                                nvh,
                                dk,
                                dv,
                                q_scale,
                                ba_off,
                                ba_str,
                            )
                        } else {
                            false
                        };
                        #[cfg(not(all(feature = "hip", target_os = "linux")))]
                        let did_hiprtc_dn = false;
                        if !did_hiprtc_dn {
                            deltanet::gated_delta_rule_prefill_4col_strided(
                                dev,
                                &scratch.q4_dn_q,
                                &scratch.q4_dn_k,
                                &scratch.q4_dn_v,
                                ba_buf,
                                ssm_dt,
                                ssm_a,
                                &scratch.q4_dn_beta,
                                &scratch.q4_dn_g,
                                sstate,
                                &scratch.q4_dn_out,
                                batch,
                                nkh,
                                nvh,
                                dk,
                                dv,
                                q_scale,
                                ba_off,
                                ba_str,
                            );
                        }
                    } else if has_ba
                        && dk == 128
                        && dv.is_multiple_of(8)
                        && dev.profile.plane_dim == 64
                    {
                        deltanet::gated_delta_rule_step_fused_gates_strided(
                            dev,
                            &scratch.q4_dn_q,
                            &scratch.q4_dn_k,
                            &scratch.q4_dn_v,
                            ba_buf,
                            ssm_dt,
                            ssm_a,
                            sstate,
                            &scratch.q4_dn_out,
                            batch,
                            nkh,
                            nvh,
                            dk,
                            dv,
                            q_scale,
                            ba_off,
                            ba_str,
                        );
                    } else {
                        if has_ba {
                            let (b_h, g_h) = host_deltanet_gates(
                                dev, ba_buf, ssm_dt, ssm_a, batch, nvh, ba_off, ba_str,
                            )?;
                            let gb = dev.create_f32(&b_h);
                            let gg = dev.create_f32(&g_h);
                            deltanet::gated_delta_rule_step(
                                dev,
                                &scratch.q4_dn_q,
                                &scratch.q4_dn_k,
                                &scratch.q4_dn_v,
                                &gb,
                                &gg,
                                sstate,
                                &scratch.q4_dn_out,
                                batch,
                                nkh,
                                nvh,
                                dk,
                                dv,
                                q_scale,
                            );
                        } else {
                            deltanet::gated_delta_rule_step(
                                dev,
                                &scratch.q4_dn_q,
                                &scratch.q4_dn_k,
                                &scratch.q4_dn_v,
                                &scratch.q4_dn_beta,
                                &scratch.q4_dn_g,
                                sstate,
                                &scratch.q4_dn_out,
                                batch,
                                nkh,
                                nvh,
                                dk,
                                dv,
                                q_scale,
                            );
                        }
                    }
                }

                let dn_attn_f32_opt = if hook_ssm_out {
                    Some(&scratch.attn_out)
                } else {
                    None
                };
                if did_fused_dn_norm_fwht_q8_1 {
                    if !(draft_mode
                        && ssm_out.linear_prequantized_fwht_q8_1_draft(
                            dev,
                            &scratch.x_q8_qs_alt,
                            &scratch.x_q8_scales_alt,
                            &scratch.q4_block_out,
                        ))
                    {
                        qwen4_linear_prequantized_fwht_q8_1_blocksum(
                            ssm_out,
                            dev,
                            &scratch.x_q8_qs_alt,
                            &scratch.x_q8_scales_alt,
                            &scratch.x_q8_sums_alt,
                            &scratch.q4_block_out,
                        );
                    }
                } else if did_fused_dn_norm_q8_1 {
                    ssm_out.linear_prequantized_q8_1(
                        dev,
                        &scratch.x_q8_qs_alt,
                        &scratch.x_q8_scales_alt,
                        &scratch.q4_block_out,
                    );
                } else if batch == 1
                    && dev.supports_f16
                    && ssm_out.can_gemv_q8_0_b1()
                    && dv.is_multiple_of(32)
                {
                    norm::gated_rms_norm_sigmoid_q8_1(
                        dev,
                        &scratch.q4_dn_out,
                        ssm_norm,
                        z_buf,
                        &scratch.x_q8_qs_alt,
                        &scratch.x_q8_scales_alt,
                        dn_attn_f32_opt,
                        1,
                        nvh,
                        dv,
                        z_off,
                        z_str,
                        eps,
                    );
                    ssm_out.linear_prequantized_q8_1(
                        dev,
                        &scratch.x_q8_qs_alt,
                        &scratch.x_q8_scales_alt,
                        &scratch.q4_block_out,
                    );
                } else if batch > dev.profile.dense_gemv_max_batch.min(8)
                    && dev.auto_prefers_cmma_i8()
                    && dv.is_multiple_of(32)
                    && matches!(ssm_out, WeightMatrix::Q8_0SoA { .. })
                {
                    norm::gated_rms_norm_sigmoid_q8_1(
                        dev,
                        &scratch.q4_dn_out,
                        ssm_norm,
                        z_buf,
                        &scratch.x_q8_qs_alt,
                        &scratch.x_q8_scales_alt,
                        dn_attn_f32_opt,
                        batch,
                        nvh,
                        dv,
                        z_off,
                        z_str,
                        eps,
                    );
                    ssm_out.linear_with_q8_1_reuse_x(
                        dev,
                        &scratch.attn_out,
                        &scratch.q4_block_out,
                        &scratch.partial_scratch,
                        &scratch.x_q8_qs_alt,
                        &scratch.x_q8_scales_alt,
                        &scratch.x_q8_sums_alt,
                        batch,
                    );
                } else {
                    norm::gated_rms_norm_sigmoid(
                        dev,
                        &scratch.q4_dn_out,
                        ssm_norm,
                        z_buf,
                        &scratch.attn_out,
                        batch,
                        nvh,
                        dv,
                        z_off,
                        z_str,
                        eps,
                    );
                    if !(!has_ssm_out_lora
                        && npu.is_some_and(|n| {
                            batch > 1
                                && batch >= n.config.effective_prefill_min_batch()
                                && (crate::models::npu_bridge::try_linear_m_split_gpu_npu(
                                    dev,
                                    Some(n),
                                    ssm_out,
                                    &scratch.attn_out,
                                    &scratch.q4_block_out,
                                    &scratch.partial_scratch,
                                    batch,
                                    false,
                                ) || crate::models::npu_bridge::try_linear_npu(
                                    dev,
                                    n,
                                    ssm_out,
                                    &scratch.attn_out,
                                    &scratch.q4_block_out,
                                    batch,
                                    false,
                                ))
                        }))
                    {
                        ssm_out.linear_with_q8_1_blocksum(
                            dev,
                            &scratch.attn_out,
                            &scratch.q4_block_out,
                            &scratch.partial_scratch,
                            &scratch.x_q8_qs_alt,
                            &scratch.x_q8_scales_alt,
                            &scratch.x_q8_sums_alt,
                            batch,
                        );
                    }
                }
                if has_ssm_out_lora {
                    apply_lora_2d(
                        dev,
                        lora,
                        ssm_out_name.as_deref().unwrap(),
                        &scratch.attn_out,
                        &scratch.q4_block_out,
                        &scratch.lora_h,
                        batch,
                        h,
                    );
                }
                if let Some(sc) = scoped.as_deref_mut()
                    && sc.opts.capture_module_io
                {
                    let _ = sc.record_last_row_io(
                        dev,
                        ssm_out_name.unwrap(),
                        &scratch.attn_out,
                        ssm_out.cols(),
                        &scratch.q4_block_out,
                        h,
                        batch,
                    );
                }
                if let (Some(prof), Some(t0)) = (profile.as_deref_mut(), t_dn) {
                    let _ = dev.sync();
                    prof.deltanet_ms += t0.elapsed().as_secs_f64() * 1000.0;
                }
            }
            Qwen4AttnWeights::Qsa { .. } => {
                let t_qsa = profile.as_ref().map(|_| Instant::now());
                let dev_pos_ref = dev_pos_bufs.as_ref().map(|(p, l)| (p, l));
                gpu_run_qsa_layer_into_scratch(
                    dev,
                    cfg,
                    &layer.attn,
                    il,
                    batch,
                    kv,
                    seqs,
                    start_pos,
                    batched,
                    dev_pos_ref,
                    attn_emit_plain_q8,
                    attn_cur_fwht_q8,
                    attn_cur_f32_fwht,
                    scratch,
                    lora,
                    draft_mode,
                    npu,
                    scoped.as_deref_mut(),
                );
                if let (Some(prof), Some(t0)) = (profile.as_deref_mut(), t_qsa) {
                    let _ = dev.sync();
                    prof.qsa_ms += t0.elapsed().as_secs_f64() * 1000.0;
                }
            }
        }

        // Fuse attn HC inject + FFN HC grouped RMSNorm (+ Q8_1 or F32+FWHT)
        let run_ffn_and_hc = |scratch: &mut ExecutionScratch,
                              profile: &mut Option<&mut Qwen4DecodeProfile>,
                              scoped: &mut Option<&mut ScopedRunControl<'_>>,
                              xn_r: &mut bool,
                              xn_f: &mut bool,
                              xn_ff: &mut bool,
                              xn_s: &mut bool| {
            let xn_ready: bool;
            let xn_fwht_q8_ready: bool;
            let xn_f32_fwht_ready: bool;
            let mut xn_slim_ready: bool;
            let t_hc2 = profile.as_ref().map(|_| Instant::now());
            let ffn_uma_prefill_hc = can_rq_prefill_hc(dev, &layer.ffn_hc, batch, hc, h)
                && scratch.q4_hc_gate.len >= batch * hc * h;
            let ffn_di_is_uma = layer
                .ffn_hc
                .down_inject
                .as_ref()
                .is_some_and(WeightMatrix::expects_fwht_input);
            let ffn_skip_prefill_q8 =
                batch > dev.profile.dense_gemv_max_batch.min(8) && ffn_di_is_uma;
            let ffn_quant_xn = !ffn_skip_prefill_q8
                && h.is_multiple_of(32)
                && (((1..=4).contains(&batch) && dev.supports_f16)
                    || (batch > dev.profile.dense_gemv_max_batch.min(8)
                        && (dev.supports_f16 || dev.supports_cmma_i8_i32)));
            let ffn_xn_fwht =
                ffn_quant_xn && want_hc_xn_fwht_q8(dev, &layer.ffn_hc, batch, hc, h, scratch);
            let ffn_slim_prefill = ffn_uma_prefill_hc
                && can_slim_hc_prefill(dev, &layer.ffn_hc, batch, hc, h, scratch);
            let ffn_xn_f32_fwht = if ffn_uma_prefill_hc {
                if ffn_slim_prefill {
                    hyperconn::qwen4_hc_inject_and_grouped_rms_norm_f32_fwht_slim(
                        dev,
                        &scratch.residual,
                        &scratch.q4_block_out,
                        &scratch.q4_hc_inj,
                        &layer.ffn_hc.norm,
                        &scratch.q4_hc_gate,
                        &scratch.q4_xn,
                        batch,
                        hc,
                        h,
                        eps,
                    );
                    xn_slim_ready = true;
                } else {
                    hyperconn::qwen4_hc_inject_and_grouped_rms_norm_f32_fwht(
                        dev,
                        &scratch.residual,
                        &scratch.q4_block_out,
                        &scratch.q4_hc_inj,
                        &layer.ffn_hc.norm,
                        Some(&scratch.q4_xn),
                        &scratch.q4_hc_gate,
                        batch,
                        hc,
                        h,
                        eps,
                    );
                    xn_slim_ready = false;
                }
                true
            } else if ffn_xn_fwht {
                #[cfg(all(feature = "hip", target_os = "linux"))]
                let inj_hip = batch == 1
                    && dubu_kernels::kernels::hiprtc::try_qwen4_hc_inject_grouped_rms_norm_b1_w32(
                        dev,
                        &scratch.residual,
                        Some(&scratch.q4_block_out),
                        Some(&scratch.q4_hc_inj),
                        &layer.ffn_hc.norm,
                        Some(&scratch.q4_xn),
                        Some(&scratch.x_q8_qs),
                        Some(&scratch.x_q8_scales),
                        Some(&scratch.x_q8_sums),
                        hc,
                        h,
                        eps,
                        true,
                    );
                #[cfg(not(all(feature = "hip", target_os = "linux")))]
                let inj_hip = false;
                if !inj_hip {
                    hyperconn::qwen4_hc_inject_and_grouped_rms_norm_fwht_q8_1_blocksum(
                        dev,
                        &scratch.residual,
                        &scratch.q4_block_out,
                        &scratch.q4_hc_inj,
                        &layer.ffn_hc.norm,
                        Some(&scratch.q4_xn),
                        &scratch.x_q8_qs,
                        &scratch.x_q8_scales,
                        &scratch.x_q8_sums,
                        batch,
                        hc,
                        h,
                        eps,
                    );
                }
                xn_slim_ready = false;
                false
            } else {
                #[cfg(all(feature = "hip", target_os = "linux"))]
                let inj_hip = batch == 1
                    && dubu_kernels::kernels::hiprtc::try_qwen4_hc_inject_grouped_rms_norm_b1_w32(
                        dev,
                        &scratch.residual,
                        Some(&scratch.q4_block_out),
                        Some(&scratch.q4_hc_inj),
                        &layer.ffn_hc.norm,
                        Some(&scratch.q4_xn),
                        if ffn_quant_xn {
                            Some(&scratch.x_q8_qs)
                        } else {
                            None
                        },
                        if ffn_quant_xn {
                            Some(&scratch.x_q8_scales)
                        } else {
                            None
                        },
                        None,
                        hc,
                        h,
                        eps,
                        false,
                    );
                #[cfg(not(all(feature = "hip", target_os = "linux")))]
                let inj_hip = false;
                if !inj_hip {
                    hyperconn::qwen4_hc_inject_and_grouped_rms_norm_q8_1(
                        dev,
                        &scratch.residual,
                        &scratch.q4_block_out,
                        &scratch.q4_hc_inj,
                        &layer.ffn_hc.norm,
                        Some(&scratch.q4_xn),
                        if ffn_quant_xn {
                            Some(&scratch.x_q8_qs)
                        } else {
                            None
                        },
                        if ffn_quant_xn {
                            Some(&scratch.x_q8_scales)
                        } else {
                            None
                        },
                        batch,
                        hc,
                        h,
                        eps,
                    );
                }
                xn_slim_ready = false;
                false
            };
            let ffn_consumers_uma =
                layer.ffn.gate_exps.expects_fwht_input()
                    || layer.ffn.up_exps.expects_fwht_input()
                    || layer.ffn.shared.as_ref().is_some_and(|sh| {
                        sh.gate.expects_fwht_input() && sh.up.expects_fwht_input()
                    });
            let ffn_want_fwht = batch == 1
                && dev.supports_native_dp4a
                && dev.supports_f16
                && dev.plane_size_min >= 16
                && h.is_multiple_of(32)
                && matches!(
                    (
                        &layer.ffn.gate_exps,
                        &layer.ffn.up_exps,
                        &layer.ffn.down_exps
                    ),
                    (
                        PackedMoeProj::UProg24 { .. },
                        PackedMoeProj::UProg24 { .. },
                        PackedMoeProj::UProg24 { .. }
                    ) | (
                        PackedMoeProj::UProg24 { .. },
                        PackedMoeProj::UProg24 { .. },
                        PackedMoeProj::U3Sliced { .. } | PackedMoeProj::U2I8 { .. }
                    ) | (
                        PackedMoeProj::U3Sliced { .. },
                        PackedMoeProj::U3Sliced { .. },
                        PackedMoeProj::U3Sliced { .. }
                    ) | (
                        PackedMoeProj::U2I8 { .. },
                        PackedMoeProj::U2I8 { .. },
                        PackedMoeProj::U2I8 { .. }
                    )
                );
            let ffn_emit_plain_q8 =
                !(batch > dev.profile.dense_gemv_max_batch.min(8)
                    && ffn_consumers_uma
                    && !layer.ffn.router.can_gemv_q8_0_b1())
                    && !(batch == 1
                        && ffn_want_fwht
                        && !layer.ffn.router.can_gemv_q8_0_b1()
                        && layer.ffn.shared.as_ref().is_none_or(|sh| {
                            !sh.gate.can_gemv_q8_0_b1() && !sh.up.can_gemv_q8_0_b1()
                        }));
            let ffn_emit_cur_f32_fwht = ffn_uma_prefill_hc && ffn_consumers_uma;
            let (ffn_cur_fwht_q8, ffn_cur_f32_fwht) = gpu_q4_hc_mix_from_xn_inner(
                dev,
                &layer.ffn_hc,
                batch,
                hc,
                h,
                true,
                scratch,
                ffn_emit_plain_q8,
                true,
                ffn_want_fwht,
                ffn_xn_fwht,
                ffn_emit_cur_f32_fwht,
                ffn_xn_f32_fwht,
                xn_slim_ready,
            );
            if let (Some(prof), Some(t0)) = (profile.as_deref_mut(), t_hc2) {
                let _ = dev.sync();
                prof.hc_ms += t0.elapsed().as_secs_f64() * 1000.0;
            }

            // MoE FFN
            gpu_run_qwen4_ffn_into_scratch_with_scope(
                dev,
                cfg,
                &layer.ffn,
                batch,
                ffn_emit_plain_q8 && h.is_multiple_of(32),
                ffn_cur_fwht_q8,
                ffn_cur_f32_fwht,
                profile.as_deref_mut(),
                scratch,
                il,
                lora,
                draft_mode,
                npu,
                scoped.as_deref_mut(),
            );

            // Fuse FFN HC inject + next HC norm (or head HC norm after final trunk layer) unless next layer has PLE
            let next_runs = local_il + 1 < weights.layers.len()
                && scoped.as_ref().is_none_or(|s| s.should_run_layer(il + 1));
            let t_hc3 = profile.as_ref().map(|_| Instant::now());
            if local_il + 1 < weights.layers.len() {
                if !next_runs || layer_has_ple(il + 1) {
                    hyperconn::qwen4_hc_inject(
                        dev,
                        &scratch.residual,
                        &scratch.q4_block_out,
                        &scratch.q4_hc_inj,
                        batch,
                        hc,
                        h,
                    );
                    xn_ready = false;
                    xn_fwht_q8_ready = false;
                    xn_f32_fwht_ready = false;
                    xn_slim_ready = false;
                } else {
                    let next_uma_prefill_hc =
                        can_rq_prefill_hc(dev, &weights.layers[local_il + 1].attn_hc, batch, hc, h)
                            && scratch.q4_hc_gate.len >= batch * hc * h;
                    let next_di_is_uma = weights.layers[local_il + 1]
                        .attn_hc
                        .down_inject
                        .as_ref()
                        .is_some_and(WeightMatrix::expects_fwht_input);
                    let next_skip_prefill_q8 =
                        batch > dev.profile.dense_gemv_max_batch.min(8) && next_di_is_uma;
                    let next_quant = !next_skip_prefill_q8
                        && h.is_multiple_of(32)
                        && (((1..=4).contains(&batch) && dev.supports_f16)
                            || (batch > dev.profile.dense_gemv_max_batch.min(8)
                                && (dev.supports_f16 || dev.supports_cmma_i8_i32)));
                    let next_xn_fwht = next_quant
                        && want_hc_xn_fwht_q8(
                            dev,
                            &weights.layers[local_il + 1].attn_hc,
                            batch,
                            hc,
                            h,
                            scratch,
                        );
                    if next_uma_prefill_hc {
                        let next_slim = can_slim_hc_prefill(
                            dev,
                            &weights.layers[local_il + 1].attn_hc,
                            batch,
                            hc,
                            h,
                            scratch,
                        );
                        if next_slim {
                            hyperconn::qwen4_hc_inject_and_grouped_rms_norm_f32_fwht_slim(
                                dev,
                                &scratch.residual,
                                &scratch.q4_block_out,
                                &scratch.q4_hc_inj,
                                &weights.layers[local_il + 1].attn_hc.norm,
                                &scratch.q4_hc_gate,
                                &scratch.q4_xn,
                                batch,
                                hc,
                                h,
                                eps,
                            );
                            xn_slim_ready = true;
                        } else {
                            hyperconn::qwen4_hc_inject_and_grouped_rms_norm_f32_fwht(
                                dev,
                                &scratch.residual,
                                &scratch.q4_block_out,
                                &scratch.q4_hc_inj,
                                &weights.layers[local_il + 1].attn_hc.norm,
                                Some(&scratch.q4_xn),
                                &scratch.q4_hc_gate,
                                batch,
                                hc,
                                h,
                                eps,
                            );
                            xn_slim_ready = false;
                        }
                        xn_fwht_q8_ready = false;
                        xn_f32_fwht_ready = true;
                    } else if next_xn_fwht {
                        #[cfg(all(feature = "hip", target_os = "linux"))]
                        let inj_hip = batch == 1
                            && dubu_kernels::kernels::hiprtc::try_qwen4_hc_inject_grouped_rms_norm_b1_w32(
                                dev,
                                &scratch.residual,
                                Some(&scratch.q4_block_out),
                                Some(&scratch.q4_hc_inj),
                                &weights.layers[local_il + 1].attn_hc.norm,
                                Some(&scratch.q4_xn),
                                Some(&scratch.x_q8_qs),
                                Some(&scratch.x_q8_scales),
                                Some(&scratch.x_q8_sums),
                                hc,
                                h,
                                eps,
                                true,
                            );
                        #[cfg(not(all(feature = "hip", target_os = "linux")))]
                        let inj_hip = false;
                        if !inj_hip {
                            hyperconn::qwen4_hc_inject_and_grouped_rms_norm_fwht_q8_1_blocksum(
                                dev,
                                &scratch.residual,
                                &scratch.q4_block_out,
                                &scratch.q4_hc_inj,
                                &weights.layers[local_il + 1].attn_hc.norm,
                                Some(&scratch.q4_xn),
                                &scratch.x_q8_qs,
                                &scratch.x_q8_scales,
                                &scratch.x_q8_sums,
                                batch,
                                hc,
                                h,
                                eps,
                            );
                        }
                        xn_fwht_q8_ready = true;
                        xn_f32_fwht_ready = false;
                        xn_slim_ready = false;
                    } else {
                        #[cfg(all(feature = "hip", target_os = "linux"))]
                        let inj_hip = batch == 1
                            && dubu_kernels::kernels::hiprtc::try_qwen4_hc_inject_grouped_rms_norm_b1_w32(
                                dev,
                                &scratch.residual,
                                Some(&scratch.q4_block_out),
                                Some(&scratch.q4_hc_inj),
                                &weights.layers[local_il + 1].attn_hc.norm,
                                Some(&scratch.q4_xn),
                                if next_quant {
                                    Some(&scratch.x_q8_qs)
                                } else {
                                    None
                                },
                                if next_quant {
                                    Some(&scratch.x_q8_scales)
                                } else {
                                    None
                                },
                                None,
                                hc,
                                h,
                                eps,
                                false,
                            );
                        #[cfg(not(all(feature = "hip", target_os = "linux")))]
                        let inj_hip = false;
                        if !inj_hip {
                            hyperconn::qwen4_hc_inject_and_grouped_rms_norm_q8_1(
                                dev,
                                &scratch.residual,
                                &scratch.q4_block_out,
                                &scratch.q4_hc_inj,
                                &weights.layers[local_il + 1].attn_hc.norm,
                                Some(&scratch.q4_xn),
                                if next_quant {
                                    Some(&scratch.x_q8_qs)
                                } else {
                                    None
                                },
                                if next_quant {
                                    Some(&scratch.x_q8_scales)
                                } else {
                                    None
                                },
                                batch,
                                hc,
                                h,
                                eps,
                            );
                        }
                        xn_fwht_q8_ready = false;
                        xn_f32_fwht_ready = false;
                        xn_slim_ready = false;
                    }
                    xn_ready = true;
                }
            } else if !run_lm_head || batch > 1 || (pp_dist.is_some() && pp_rank + 1 < pp_ws) {
                hyperconn::qwen4_hc_inject(
                    dev,
                    &scratch.residual,
                    &scratch.q4_block_out,
                    &scratch.q4_hc_inj,
                    batch,
                    hc,
                    h,
                );
                xn_ready = false;
                xn_fwht_q8_ready = false;
                xn_f32_fwht_ready = false;
                xn_slim_ready = false;
            } else {
                let head_quant = dev.supports_f16 && h.is_multiple_of(32);
                #[cfg(all(feature = "hip", target_os = "linux"))]
                let head_hip =
                    dubu_kernels::kernels::hiprtc::try_qwen4_hc_inject_grouped_rms_norm_b1_w32(
                        dev,
                        &scratch.residual,
                        Some(&scratch.q4_block_out),
                        Some(&scratch.q4_hc_inj),
                        &weights.hc_head_norm,
                        Some(&scratch.q4_xn),
                        if head_quant {
                            Some(&scratch.x_q8_qs)
                        } else {
                            None
                        },
                        if head_quant {
                            Some(&scratch.x_q8_scales)
                        } else {
                            None
                        },
                        None,
                        hc,
                        h,
                        eps,
                        false,
                    );
                #[cfg(not(all(feature = "hip", target_os = "linux")))]
                let head_hip = false;
                if !head_hip {
                    hyperconn::qwen4_hc_inject_and_grouped_rms_norm_q8_1(
                        dev,
                        &scratch.residual,
                        &scratch.q4_block_out,
                        &scratch.q4_hc_inj,
                        &weights.hc_head_norm,
                        Some(&scratch.q4_xn),
                        if head_quant {
                            Some(&scratch.x_q8_qs)
                        } else {
                            None
                        },
                        if head_quant {
                            Some(&scratch.x_q8_scales)
                        } else {
                            None
                        },
                        1,
                        hc,
                        h,
                        eps,
                    );
                }
                xn_ready = true;
                xn_fwht_q8_ready = false;
                xn_f32_fwht_ready = false;
                xn_slim_ready = false;
            }
            if let (Some(prof), Some(t0)) = (profile.as_deref_mut(), t_hc3) {
                let _ = dev.sync();
                prof.hc_ms += t0.elapsed().as_secs_f64() * 1000.0;
            }
            *xn_r = xn_ready;
            *xn_f = xn_fwht_q8_ready;
            *xn_ff = xn_f32_fwht_ready;
            *xn_s = xn_slim_ready;
        };
        if can_graph_qsa_ffn {
            let in_x = xn_ready;
            let in_f = xn_fwht_q8_ready;
            let in_ff = xn_f32_fwht_ready;
            let in_s = xn_slim_ready;
            let gkey = 0x40000usize
                | (il << 5)
                | ((run_lm_head as usize) << 4)
                | ((in_x as usize) << 3)
                | ((in_f as usize) << 2)
                | ((in_ff as usize) << 1)
                | (in_s as usize);
            match crate::models::arch::graph::run_or_capture_gpu_graph_no_seq(
                dev,
                seqs[0],
                scratch,
                &format!("qwen4 qsa-ffn L{il}"),
                gkey,
                |scratch| {
                    let (mut cx, mut cf, mut cff, mut cs) = (in_x, in_f, in_ff, in_s);
                    run_ffn_and_hc(
                        scratch, profile, scoped, &mut cx, &mut cf, &mut cff, &mut cs,
                    );
                    Ok((cx, cf, cff, cs))
                },
            ) {
                Ok(Some((ox, of, off, os))) => {
                    let meta =
                        (ox as u8) | ((of as u8) << 1) | ((off as u8) << 2) | ((os as u8) << 3);
                    seqs[0].gpu_graph_meta.insert(gkey, meta);
                    xn_ready = ox;
                    xn_fwht_q8_ready = of;
                    xn_f32_fwht_ready = off;
                    xn_slim_ready = os;
                }
                Ok(None) => {
                    let meta = seqs[0].gpu_graph_meta.get(&gkey).copied().unwrap_or(0);
                    xn_ready = (meta & 1) != 0;
                    xn_fwht_q8_ready = (meta & 2) != 0;
                    xn_f32_fwht_ready = (meta & 4) != 0;
                    xn_slim_ready = (meta & 8) != 0;
                }
                Err(e) => {
                    eprintln!("dubu: qwen4 qsa-ffn L{il} graph error: {e}; running directly");
                    run_ffn_and_hc(
                        scratch,
                        profile,
                        scoped,
                        &mut xn_ready,
                        &mut xn_fwht_q8_ready,
                        &mut xn_f32_fwht_ready,
                        &mut xn_slim_ready,
                    );
                }
            }
        } else {
            run_ffn_and_hc(
                scratch,
                profile,
                scoped,
                &mut xn_ready,
                &mut xn_fwht_q8_ready,
                &mut xn_f32_fwht_ready,
                &mut xn_slim_ready,
            );
        }
        *xn_r = xn_ready;
        *xn_f = xn_fwht_q8_ready;
        *xn_ff = xn_f32_fwht_ready;
        *xn_s = xn_slim_ready;
        Ok(())
    };

    let run_output_hc_and_lm_head_b1 = |scratch: &mut ExecutionScratch, xn_is_ready: bool| {
        if !xn_is_ready {
            if batch > 1 {
                copy_slice(
                    dev,
                    &scratch.residual,
                    &scratch.x,
                    (batch - 1) * hc_dim,
                    0,
                    hc_dim,
                );
                copy_slice(dev, &scratch.x, &scratch.residual, 0, 0, hc_dim);
            }
            let head_quant = dev.supports_f16 && h.is_multiple_of(32);
            hyperconn::grouped_rms_norm_q8_1(
                dev,
                &scratch.residual,
                &weights.hc_head_norm,
                Some(&scratch.q4_xn),
                if head_quant {
                    Some(&scratch.x_q8_qs)
                } else {
                    None
                },
                if head_quant {
                    Some(&scratch.x_q8_scales)
                } else {
                    None
                },
                1,
                hc,
                h,
                eps,
            );
        }

        let head_lr = weights.hc_head_down.rows();
        if dev.supports_f16 && weights.hc_head_down.can_gemv_q8_0_b1() {
            weights.hc_head_down.linear_prequantized_q8_1(
                dev,
                &scratch.x_q8_qs,
                &scratch.x_q8_scales,
                &scratch.q4_hc_lo,
            );
        } else {
            weights.hc_head_down.linear_with_q8_1(
                dev,
                &scratch.q4_xn,
                &scratch.q4_hc_lo,
                &scratch.partial_scratch,
                &scratch.x_q8_qs,
                &scratch.x_q8_scales,
                &scratch.x_q8_sums,
                1,
            );
        }
        let need_up_q8 = dev.supports_f16 && weights.hc_head_up.can_gemv_q8_0_b1();
        #[cfg(all(feature = "hip", target_os = "linux"))]
        let head_silu_hip = dubu_kernels::kernels::hiprtc::try_qwen4_hc_silu_scale_q8_1_b1_w32(
            dev,
            &scratch.q4_hc_lo,
            if need_up_q8 {
                None
            } else {
                Some(&scratch.q4_hc_lo_inj)
            },
            &scratch.q4_hc_inj,
            if need_up_q8 {
                Some(&scratch.x_q8_qs_alt)
            } else {
                None
            },
            if need_up_q8 {
                Some(&scratch.x_q8_scales_alt)
            } else {
                None
            },
            None,
            head_lr,
            0,
            hc,
            false,
        );
        #[cfg(not(all(feature = "hip", target_os = "linux")))]
        let head_silu_hip = false;
        if !head_silu_hip {
            hyperconn::qwen4_hc_silu_scale_q8_1(
                dev,
                &scratch.q4_hc_lo,
                if need_up_q8 {
                    None
                } else {
                    Some(&scratch.q4_hc_lo_inj)
                },
                &scratch.q4_hc_inj,
                if need_up_q8 {
                    Some(&scratch.x_q8_qs_alt)
                } else {
                    None
                },
                if need_up_q8 {
                    Some(&scratch.x_q8_scales_alt)
                } else {
                    None
                },
                1,
                head_lr,
                0,
                hc,
            );
        }
        if need_up_q8 {
            weights.hc_head_up.linear_prequantized_q8_1(
                dev,
                &scratch.x_q8_qs_alt,
                &scratch.x_q8_scales_alt,
                &scratch.q4_hc_gate,
            );
        } else {
            weights.hc_head_up.linear_with_q8_1(
                dev,
                &scratch.q4_hc_lo_inj,
                &scratch.q4_hc_gate,
                &scratch.partial_scratch,
                &scratch.x_q8_qs_alt,
                &scratch.x_q8_scales_alt,
                &scratch.x_q8_sums_alt,
                1,
            );
        }

        let can_q8_lm = dev.supports_f16 && lm_head.can_gemv_q8_0_b1() && h.is_multiple_of(32);
        #[cfg(all(feature = "hip", target_os = "linux"))]
        let head_col_hip = dubu_kernels::kernels::hiprtc::try_qwen4_hc_collapse_gated_q8_1_b1_w32(
            dev,
            &scratch.q4_xn,
            &scratch.q4_hc_gate,
            Some(&scratch.q4_cur),
            if can_q8_lm {
                Some(&scratch.x_q8_qs)
            } else {
                None
            },
            if can_q8_lm {
                Some(&scratch.x_q8_scales)
            } else {
                None
            },
            hc,
            h,
            weights.hc_head_up.rows() == hc_dim,
        );
        #[cfg(not(all(feature = "hip", target_os = "linux")))]
        let head_col_hip = false;
        if !head_col_hip {
            hyperconn::qwen4_hc_collapse_gated_q8_1(
                dev,
                &scratch.q4_xn,
                &scratch.q4_hc_gate,
                Some(&scratch.q4_cur),
                if can_q8_lm {
                    Some(&scratch.x_q8_qs)
                } else {
                    None
                },
                if can_q8_lm {
                    Some(&scratch.x_q8_scales)
                } else {
                    None
                },
                1,
                hc,
                h,
                weights.hc_head_up.rows() == hc_dim,
            );
        }

        if can_q8_lm {
            lm_head.linear_prequantized_q8_1(
                dev,
                &scratch.x_q8_qs,
                &scratch.x_q8_scales,
                &scratch.logits,
            );
        } else {
            qwen4_linear_with_q8_1_blocksum_b1(
                lm_head,
                dev,
                &scratch.q4_cur,
                &scratch.logits,
                &scratch.partial_scratch,
                &scratch.x_q8_qs,
                &scratch.x_q8_scales,
                &scratch.x_q8_sums,
            );
        }
    };

    let can_whole_qwen4_graph = qwen4_graph_base_ok
        && use_device_pos_qsa
        && pp_dist.is_none()
        && verify_k == 1
        && !weights.layers.is_empty()
        && {
            static SINGLE_GRAPH: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
            dubu_kernels::kernels::env::cached_env_bool(
                &SINGLE_GRAPH,
                "DUBU_QWEN4_SINGLE_GRAPH",
                true,
            )
        }
        && (0..weights.layers.len()).all(&layer_graph_eligible);
    let mut ran_whole_graph = false;

    if can_whole_qwen4_graph && !seqs[0].gpu_graph_disabled {
        let gkey = 0x50000usize | ((run_lm_head as usize) << 1) | (ple_emb_gpu.is_some() as usize);
        crate::models::arch::graph::run_or_capture_gpu_graph(
            dev,
            seqs[0],
            scratch,
            "qwen4 whole-model",
            gkey,
            |&()| 0u8,
            |_| {},
            |seq, scratch| {
                let (mut cur_xn, mut cur_fwht, mut cur_f32_fwht, mut cur_slim) =
                    (false, false, false, false);
                let mut seq_slice = [seq];
                for seg_li in 0..weights.layers.len() {
                    run_q4_layer(
                        seg_li,
                        false,
                        ple_emb_gpu.as_ref(),
                        &mut seq_slice,
                        scratch,
                        &mut profile,
                        &mut verify_ckpts,
                        &mut scoped,
                        &mut cur_xn,
                        &mut cur_fwht,
                        &mut cur_f32_fwht,
                        &mut cur_slim,
                    )?;
                }
                if run_lm_head {
                    run_output_hc_and_lm_head_b1(scratch, cur_xn);
                }
                Ok(())
            },
        )?;
        ran_whole_graph = true;
    }

    let mut local_il = if ran_whole_graph {
        weights.layers.len()
    } else {
        0usize
    };
    while local_il < weights.layers.len() {
        let layer = &weights.layers[local_il];
        let il = weights.layer_offset + local_il;
        if let Some(sc) = scoped.as_ref()
            && !sc.should_run_layer(il)
        {
            xn_ready = false;
            xn_fwht_q8_ready = false;
            xn_f32_fwht_ready = false;
            xn_slim_ready = false;
            local_il += 1;
            continue;
        }
        if layer.ple.is_some()
            && ple_emb_gpu.is_none()
            && let Some(pf) = ple_prefetch.take()
        {
            let t_pf = profile.as_ref().map(|_| Instant::now());
            let gathered = pf.wait()?;
            ExecutionScratch::ensure_gpu_f32(dev, &mut scratch.q4_ple_emb, gathered.len());
            dev.write_bytes(&scratch.q4_ple_emb, bytemuck::cast_slice(&gathered));
            ple_emb_gpu = Some(scratch.q4_ple_emb.clone());
            if let (Some(prof), Some(t0)) = (profile.as_deref_mut(), t_pf) {
                prof.ple_ms += t0.elapsed().as_secs_f64() * 1000.0;
            }
        }
        if is_gdn_graphable(local_il) && !seqs[0].gpu_graph_disabled {
            let mut seg_end = local_il + 1;
            while seg_end < weights.layers.len() && is_gdn_graphable(seg_end) {
                seg_end += 1;
            }
            let seg_len = seg_end - local_il;
            let in_xn = xn_ready;
            let in_fwht = xn_fwht_q8_ready;
            let in_f32_fwht = xn_f32_fwht_ready;
            let in_slim = xn_slim_ready;
            let gkey = 0x38000usize
                | (il << 8)
                | ((seg_len & 7) << 5)
                | ((run_lm_head as usize) << 4)
                | ((in_xn as usize) << 3)
                | ((in_fwht as usize) << 2)
                | ((in_f32_fwht as usize) << 1)
                | (in_slim as usize);
            let res = crate::models::arch::graph::run_or_capture_gpu_graph(
                dev,
                seqs[0],
                scratch,
                &format!("qwen4 GDN L{il}..L{}", il + seg_len - 1),
                gkey,
                |&(out_xn, out_fwht, out_f32_fwht, out_slim)| {
                    (out_xn as u8)
                        | ((out_fwht as u8) << 1)
                        | ((out_f32_fwht as u8) << 2)
                        | ((out_slim as u8) << 3)
                },
                |meta| {
                    xn_ready = (meta & 1) != 0;
                    xn_fwht_q8_ready = (meta & 2) != 0;
                    xn_f32_fwht_ready = (meta & 4) != 0;
                    xn_slim_ready = (meta & 8) != 0;
                },
                |seq, scratch| {
                    let (mut cur_xn, mut cur_fwht, mut cur_f32_fwht, mut cur_slim) =
                        (in_xn, in_fwht, in_f32_fwht, in_slim);
                    let mut seq_slice = [seq];
                    for seg_li in local_il..seg_end {
                        run_q4_layer(
                            seg_li,
                            false,
                            ple_emb_gpu.as_ref(),
                            &mut seq_slice,
                            scratch,
                            &mut profile,
                            &mut verify_ckpts,
                            &mut scoped,
                            &mut cur_xn,
                            &mut cur_fwht,
                            &mut cur_f32_fwht,
                            &mut cur_slim,
                        )?;
                    }
                    Ok((cur_xn, cur_fwht, cur_f32_fwht, cur_slim))
                },
            )?;
            if let Some((out_xn, out_fwht, out_f32_fwht, out_slim)) = res {
                xn_ready = out_xn;
                xn_fwht_q8_ready = out_fwht;
                xn_f32_fwht_ready = out_f32_fwht;
                xn_slim_ready = out_slim;
            }
            local_il = seg_end;
            continue;
        }

        let layer_prof_before = profile.as_deref().cloned();
        let layer_launches_before = dev.launch_count();
        let layer_t0 = Instant::now();
        let can_graph_qsa_ffn = layer_graph_eligible(local_il)
            && !seqs[0].gpu_graph_disabled
            && matches!(&layer.attn, Qwen4AttnWeights::Qsa { .. });

        run_q4_layer(
            local_il,
            can_graph_qsa_ffn,
            ple_emb_gpu.as_ref(),
            seqs,
            scratch,
            &mut profile,
            &mut verify_ckpts,
            &mut scoped,
            &mut xn_ready,
            &mut xn_fwht_q8_ready,
            &mut xn_f32_fwht_ready,
            &mut xn_slim_ready,
        )?;

        let is_qsa = matches!(&layer.attn, Qwen4AttnWeights::Qsa { .. });
        let layer_kind = if is_qsa {
            "qwen4-qsa"
        } else {
            "qwen4-deltanet"
        };
        let layer_active_bytes = layer.gpu_bytes(cfg.n_experts_used);

        if let Some(sc) = scoped.as_mut() {
            sc.profile.active_bytes += layer_active_bytes;
            if let (Some(before), Some(after)) = (layer_prof_before, profile.as_deref()) {
                let _ = dev.sync();
                let total_ms = layer_t0.elapsed().as_secs_f64() * 1000.0;
                sc.profile.layers.push(LayerOpBreakdown {
                    layer_idx: il,
                    layer_kind: layer_kind.to_owned(),
                    total_ms,
                    attn_norm_qkv_ms: after.hc_ms - before.hc_ms,
                    rope_kv_ms: 0.0,
                    indexer_ms: 0.0,
                    attn_ms: (after.deltanet_ms - before.deltanet_ms)
                        + (after.qsa_ms - before.qsa_ms),
                    o_proj_ms: 0.0,
                    ffn_norm_ms: after.ple_ms - before.ple_ms,
                    ffn_or_moe_ms: (after.moe_router_ms - before.moe_router_ms)
                        + (after.moe_shared_ms - before.moe_shared_ms)
                        + (after.moe_experts_ms - before.moe_experts_ms),
                    comm_ms: 0.0,
                    other_ms: 0.0,
                    kernel_launches: dev.launch_count().saturating_sub(layer_launches_before),
                    active_bytes: layer_active_bytes,
                });
            }
            if capture_hidden {
                let full = dev.read_f32(&scratch.residual)?;
                let start = (batch - 1) * hc_dim;
                sc.layer_hidden.push((il, full[start..start + h].to_vec()));
            }
        }
        if batch > 1
            && profile.is_none()
            && dev
                .effective_periodic_batch_sync_stride()
                .is_some_and(|s| (local_il + 1).is_multiple_of(s))
        {
            let _ = dev.sync();
        }
        local_il += 1;
    }

    if let Some(d) = pp_dist
        && pp_rank + 1 < pp_ws
    {
        let res_buf = scratch.residual.clone();
        crate::models::arch::dist_pp_send_residual(
            dev,
            &*d.comm,
            pp_rank + 1,
            PP_TAG_QWEN4,
            &res_buf,
            scratch,
            batch * hc_dim,
        )?;
        if is_batched {
            for (b, s) in seqs.iter_mut().enumerate() {
                s.seq_len += 1;
                s.token_history.push(tokens[b]);
            }
        } else {
            let seq = &mut seqs[0];
            if start_pos < seq.token_history.len() {
                seq.token_history.truncate(start_pos);
            }
            seq.token_history.extend_from_slice(tokens);
            seq.seq_len = start_pos + batch;
        }
        if let Some(sc) = scoped.as_mut() {
            sc.profile.total_ms = t_total.elapsed().as_secs_f64() * 1000.0;
            sc.profile.total_kernel_launches = dev.launch_count().saturating_sub(launches_before);
        }
        return Ok(());
    }

    if use_device_pos_qsa {
        for (local_il, layer) in weights.layers.iter().enumerate() {
            if matches!(
                &layer.attn,
                Qwen4AttnWeights::Qsa {
                    index_k_proj: Some(_),
                    ..
                }
            ) {
                let il = weights.layer_offset + local_il;
                let ratio = q4.compress_ratio_for_layer(il);
                seqs[0]
                    .indexer_k_pooled_blocks
                    .insert(il, (start_pos + 1) / ratio);
            }
        }
    }

    // Output HC Head + LM Head on final `verify_k` token(s)
    if run_lm_head && !ran_whole_graph {
        let t_lm = profile.as_ref().map(|_| Instant::now());
        if verify_k == 1 {
            run_output_hc_and_lm_head_b1(scratch, xn_ready);
        } else {
            if batch > verify_k {
                copy_slice(
                    dev,
                    &scratch.residual,
                    &scratch.x,
                    (batch - verify_k) * hc_dim,
                    0,
                    verify_k * hc_dim,
                );
                hyperconn::grouped_rms_norm_q8_1(
                    dev,
                    &scratch.x,
                    &weights.hc_head_norm,
                    Some(&scratch.q4_xn),
                    None,
                    None,
                    verify_k,
                    hc,
                    h,
                    eps,
                );
            } else {
                hyperconn::grouped_rms_norm_q8_1(
                    dev,
                    &scratch.residual,
                    &weights.hc_head_norm,
                    Some(&scratch.q4_xn),
                    None,
                    None,
                    verify_k,
                    hc,
                    h,
                    eps,
                );
            }
            let head_lr = weights.hc_head_down.rows();
            weights.hc_head_down.linear_with_q8_1(
                dev,
                &scratch.q4_xn,
                &scratch.q4_hc_lo,
                &scratch.partial_scratch,
                &scratch.x_q8_qs,
                &scratch.x_q8_scales,
                &scratch.x_q8_sums,
                verify_k,
            );
            hyperconn::qwen4_hc_silu_scale_q8_1(
                dev,
                &scratch.q4_hc_lo,
                Some(&scratch.q4_hc_lo_inj),
                &scratch.q4_hc_inj,
                None,
                None,
                verify_k,
                head_lr,
                0,
                hc,
            );
            weights.hc_head_up.linear_with_q8_1(
                dev,
                &scratch.q4_hc_lo_inj,
                &scratch.q4_hc_gate,
                &scratch.partial_scratch,
                &scratch.x_q8_qs_alt,
                &scratch.x_q8_scales_alt,
                &scratch.x_q8_sums_alt,
                verify_k,
            );
            hyperconn::qwen4_hc_collapse_gated_q8_1(
                dev,
                &scratch.q4_xn,
                &scratch.q4_hc_gate,
                Some(&scratch.q4_cur),
                None,
                None,
                verify_k,
                hc,
                h,
                weights.hc_head_up.rows() == hc_dim,
            );
            scratch.ensure_verify_logits(dev, verify_k, cfg.vocab_size);
            lm_head.linear_with_q8_1(
                dev,
                &scratch.q4_cur,
                &scratch.verify_logits,
                &scratch.partial_scratch,
                &scratch.x_q8_qs,
                &scratch.x_q8_scales,
                &scratch.x_q8_sums,
                verify_k,
            );
        }
        if let (Some(prof), Some(t0)) = (profile.as_deref_mut(), t_lm) {
            let _ = dev.sync();
            prof.lm_head_ms += t0.elapsed().as_secs_f64() * 1000.0;
        }
        if let Some(sc) = scoped.as_mut() {
            sc.profile.active_bytes += weights.hc_head_down.gpu_bytes()
                + weights.hc_head_up.gpu_bytes()
                + lm_head.gpu_bytes();
        }
    }

    if let Some(prof) = profile {
        let _ = dev.sync();
        prof.total_ms = t_total.elapsed().as_secs_f64() * 1000.0;
        prof.kernel_launches = (dev.launch_count() - launches_before) as usize;
        if let Some(sc) = scoped.as_mut() {
            sc.profile.embed_ms = prof.embed_ms;
            sc.profile.lm_head_ms = prof.lm_head_ms;
            sc.profile.total_ms = prof.total_ms;
            sc.profile.total_kernel_launches = prof.kernel_launches as u64;
        }
    } else if let Some(sc) = scoped.as_mut() {
        sc.profile.total_ms = t_total.elapsed().as_secs_f64() * 1000.0;
        sc.profile.total_kernel_launches = dev.launch_count().saturating_sub(launches_before);
    }

    if is_batched {
        for (b, s) in seqs.iter_mut().enumerate() {
            s.seq_len += 1;
            s.token_history.push(tokens[b]);
        }
    } else {
        let seq = &mut seqs[0];
        if start_pos < seq.token_history.len() {
            seq.token_history.truncate(start_pos);
        }
        seq.token_history.extend_from_slice(tokens);
        seq.seq_len = start_pos + batch;
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::resolve_qwen4_gpu_graph;

    #[test]
    fn qwen4_gpu_graph_respects_override_and_per_device_recipe_default() {
        // Explicit env override wins on every device/recipe combination.
        assert!(resolve_qwen4_gpu_graph(Some(true), false, false));
        assert!(resolve_qwen4_gpu_graph(Some(true), true, false));
        assert!(!resolve_qwen4_gpu_graph(Some(false), true, true));
        assert!(!resolve_qwen4_gpu_graph(Some(false), false, true));

        // Without an override, each device's live recipe and platform capability decide.
        for recipe_gpu_graph in [false, true] {
            for platform_ok in [false, true] {
                assert_eq!(
                    resolve_qwen4_gpu_graph(None, recipe_gpu_graph, platform_ok),
                    recipe_gpu_graph && platform_ok,
                    "recipe_gpu_graph={recipe_gpu_graph} platform_ok={platform_ok}"
                );
            }
        }
    }
}
