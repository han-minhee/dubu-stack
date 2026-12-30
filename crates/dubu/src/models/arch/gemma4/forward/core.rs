use super::super::*;
use super::BatchedDecodeInfo;
use crate::kernels::{Device, GpuBuffer, activation, attention, gemv, norm, quant, rope};
use crate::kv::{PagedKvCache, SequenceKv};
use crate::models::arch::{
    add_into, copy_slice, dist_pp_recv_residual, dist_pp_send_residual, mul_broadcast_row,
};
use crate::models::config::{ModelConfig, Result};
use crate::models::dist::DistContext;
use crate::models::lora::{LoraRuntimeContext, apply_lora_2d, has_lora_target};
use crate::models::scope::{LayerOpBreakdown, ScopedRunControl};
use crate::models::scratch::{ExecutionScratch, WeightMatrix};
use std::time::Instant;

#[allow(clippy::too_many_arguments)]
pub(crate) fn gpu_forward_gemma4_core(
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
    mut scoped: Option<&mut ScopedRunControl<'_>>,
    batched_decode: Option<&BatchedDecodeInfo<'_>>,
    lora: Option<LoraRuntimeContext<'_>>,
    dist: Option<&DistContext>,
    npu: Option<&crate::npu::NpuSession>,
) -> Result<()> {
    let _q4k_model = crate::kernels::gemm::Q4kPrefillModelGuard::enter(
        crate::kernels::gemm::Q4kPrefillModel::Gemma4,
    );
    let tp_dist = dist.filter(|d| d.is_tp());
    let tp_ws = tp_dist.map_or(1, DistContext::world_size);
    let pp_dist = dist.filter(|d| d.is_pp());
    let pp_rank = pp_dist.map_or(0, DistContext::rank);
    let pp_ws = pp_dist.map_or(1, DistContext::world_size);
    const PP_TAG_GEMMA4: u64 = 0x4734_0001;
    let local_vocab = tp_dist
        .filter(|d| d.vocab_sharded)
        .map_or(cfg.vocab_size, |d| d.local_vocab);
    let t_total = Instant::now();
    let launches_start = dev.launch_count();
    let sync_prof = scoped.as_ref().is_some_and(|s| s.opts.sync_profile);
    let run_embed = scoped.as_ref().is_none_or(|s| s.opts.run_embed);
    let run_lm_head = scoped.as_ref().is_none_or(|s| s.opts.run_lm_head);
    let capture_hidden = scoped.as_ref().is_some_and(|s| s.opts.capture_layer_hidden);
    let capture_io = scoped.as_ref().is_some_and(|s| s.opts.capture_module_io);

    let batch = tokens.len();
    let h = cfg.hidden_size;
    let eps = cfg.rms_norm_eps;
    let g4 = &cfg.frontier.gemma4;
    if batched_decode.is_none() {
        kv.ensure_capacity(dev, seq, start_pos + batch)?;
    }

    let ple_prefetch = if let (Some(tok_ple), Some(_), Some(_)) = (
        &weights.per_layer_tok_embd,
        &weights.per_layer_model_proj,
        &weights.per_layer_proj_norm,
    ) {
        let ple_scale = (g4.ple_dim as f32).sqrt() / std::f32::consts::SQRT_2;
        Some(tok_ple.prefetch_rows_async(tokens.to_vec(), ple_scale))
    } else {
        None
    };

    let t_emb = Instant::now();
    if run_embed {
        if let Some(d) = pp_dist
            && pp_rank > 0
        {
            let res_buf = scratch.residual.clone();
            dist_pp_recv_residual(
                dev,
                &*d.comm,
                pp_rank - 1,
                PP_TAG_GEMMA4,
                &res_buf,
                scratch,
                batch * h,
            )?;
        } else {
            token_embd.embed_gather_tokens(dev, tokens, &scratch.residual);
            activation::scale_inplace(dev, &scratch.residual, batch * h, g4.embed_scale);
            if let Some(sc) = scoped.as_mut() {
                sc.profile.active_bytes +=
                    (token_embd.gpu_bytes() / (cfg.vocab_size.max(1) as u64)) * (batch as u64);
                sc.record_embed_hidden(dev, &scratch.residual, batch, h)?;
            }
        }
    }

    // Precompute PLE projected per-layer inputs directly on GPU: `[batch, n_layers * ple_dim]`
    let ple_per_layer = if let (Some(pf), Some(model_proj), Some(proj_norm)) = (
        ple_prefetch,
        &weights.per_layer_model_proj,
        &weights.per_layer_proj_norm,
    ) {
        let pdim = g4.ple_dim;
        model_proj.linear(
            dev,
            &scratch.residual,
            &scratch.gate,
            &scratch.partial_scratch,
            batch,
        );
        let ple_raw = pf.wait()?;
        let ple_tok = dev.create_f32(&ple_raw);
        let proj_scale = 1.0f32 / (h as f32).sqrt();
        let proj_eps = eps / (proj_scale * proj_scale);
        norm::rms_norm_scaled_add_residual(
            dev,
            &scratch.gate,
            proj_norm,
            &ple_tok,
            batch * cfg.n_layers,
            pdim,
            proj_eps,
            1.0 / std::f32::consts::SQRT_2,
        );
        Some(ple_tok)
    } else {
        None
    };
    if run_embed && sync_prof {
        let _ = dev.sync();
        if let Some(sc) = scoped.as_mut() {
            sc.profile.embed_ms = t_emb.elapsed().as_secs_f64() * 1000.0;
        }
    }

    // During prefill (batch > 1), layers at and after `shared_start` only read earlier KV caches
    // and only the last token's hidden state feeds the output logits.
    let shared_start = cfg.n_layers.saturating_sub(g4.n_kv_shared_layers);
    let verify_k = verify_k.clamp(1, batch);
    let verify_exact =
        batched_decode.is_none() && gemma4_exact_verify_path(verify_k, batch, batch, true);
    let can_prune_shared = verify_k == 1
        && pp_dist.is_none()
        && batched_decode.is_none()
        && lora.is_none()
        && scoped.as_ref().is_none_or(|s| {
            s.opts.layer_indices.is_none()
                && !s.opts.capture_layer_hidden
                && !s.opts.capture_module_io
                && s.opts.run_lm_head
        })
        && batch > 1
        && g4.n_kv_shared_layers > 0
        && shared_start < cfg.n_layers
        && weights.layers[shared_start..]
            .iter()
            .all(|l| !l.has_kv_write);
    let mut cur_batch = batch;
    let mut cur_start_pos = start_pos;
    let use_dp4a = crate::models::scratch::use_dp4a_gemv(dev);
    let mut cur_tok_offset = 0usize;
    let mut pre_normed_ready = false;
    let mut pre_q8_1_ready = false;

    for (local_l_idx, layer) in weights.layers.iter().enumerate() {
        let l_idx = weights.layer_offset + local_l_idx;
        if let Some(sc) = scoped.as_ref()
            && !sc.should_run_layer(l_idx)
        {
            pre_normed_ready = false;
            pre_q8_1_ready = false;
            continue;
        }
        let layer_t0 = Instant::now();
        let layer_launches_before = dev.launch_count();

        if can_prune_shared && l_idx == shared_start {
            copy_slice(dev, &scratch.residual, &scratch.x, (batch - 1) * h, 0, h);
            copy_slice(dev, &scratch.x, &scratch.residual, 0, 0, h);
            cur_batch = 1;
            cur_start_pos = start_pos + batch - 1;
            cur_tok_offset = batch - 1;
            pre_normed_ready = false;
            pre_q8_1_ready = false;
        }

        let hd = layer.head_dim;
        let nh = cfg.n_heads / tp_ws;
        let nkv = layer.n_kv_heads;
        let theta = if layer.is_swa {
            g4.rope_theta_swa
        } else {
            cfg.rope_theta
        };
        let rot_dim = if layer.is_swa {
            g4.rope_dim_swa.min(hd)
        } else {
            g4.rope_dim_global.min(hd)
        };
        let custom_freqs = if !layer.is_swa {
            weights.rope_freqs.as_ref()
        } else {
            None
        };

        let mark = |t0: Instant| -> f64 {
            if sync_prof {
                let _ = dev.sync();
                t0.elapsed().as_secs_f64() * 1000.0
            } else {
                0.0
            }
        };
        let t_qkv = Instant::now();
        let qkv_ms;
        let t_rope;
        let mut pre_fwht_q8_1_ready = false;
        if !pre_normed_ready && !pre_q8_1_ready {
            let wants_fwht_q8_1 = cur_batch == 1
                && if let Some(wqkv) = &layer.wqkv {
                    wqkv.supports_fwht_q8_1_dp4a(dev)
                } else {
                    layer
                        .wq
                        .as_ref()
                        .is_some_and(|w| w.supports_fwht_q8_1_dp4a(dev))
                };
            pre_fwht_q8_1_ready = rms_norm_or_fwht_q8_1_blocksum(
                dev,
                scratch,
                &scratch.residual,
                &layer.attn_norm,
                cur_batch,
                h,
                eps,
                wants_fwht_q8_1,
            );
        }
        let consume_pre_q8_1 = pre_q8_1_ready;
        pre_normed_ready = false;
        pre_q8_1_ready = false;

        let rcfg = rope::RopeConfig {
            rot_dim,
            rope_offset: 0,
            theta,
            neox: cfg.rope_neox,
            inverse: false,
            custom_freqs,
            v_rms_norm: true,
            tie_k_v: layer.tie_k_v,
            write_kv: layer.has_kv_write,
        };

        let npu_prefill =
            npu.filter(|n| cur_batch > 1 && cur_batch >= n.config.effective_prefill_min_batch());
        let is_q4h = kv.config.dtype.uses_fwht();
        let v_q_bits = if layer.tie_k_v {
            4u32
        } else {
            kv.config.dtype.v_q_bits()
        };
        let kv_src_idx = kv
            .config
            .layer_specs
            .get(l_idx)
            .and_then(|s| s.shared_source)
            .unwrap_or(l_idx);
        let v_row_stride_u32 = if layer.tie_k_v {
            kv.layer_row_strides[l_idx]
        } else {
            kv.config.layer_v_row_stride_u32(kv_src_idx)
        };
        if let Some(wqkv) = &layer.wqkv {
            if !(npu_prefill.is_some_and(|n| {
                crate::models::npu_bridge::try_linear_m_split_gpu_npu(
                    dev,
                    Some(n),
                    wqkv,
                    &scratch.normed,
                    &scratch.gate,
                    &scratch.partial_scratch,
                    cur_batch,
                    false,
                ) || crate::models::npu_bridge::try_linear_npu(
                    dev,
                    n,
                    wqkv,
                    &scratch.normed,
                    &scratch.gate,
                    cur_batch,
                    false,
                )
            }) || (cur_batch == 1
                && ((pre_fwht_q8_1_ready
                    && wqkv.linear_prequantized_fwht_q8_1_blocksum(
                        dev,
                        &scratch.x_q8_qs,
                        &scratch.x_q8_scales,
                        &scratch.x_q8_sums,
                        &scratch.gate,
                    ))
                    || (consume_pre_q8_1
                        && wqkv.linear_prequantized_q8_1(
                            dev,
                            &scratch.x_q8_qs,
                            &scratch.x_q8_scales,
                            &scratch.gate,
                        )))))
            {
                if verify_exact
                    && cur_batch > 1
                    && wqkv.expects_fwht_input()
                    && wqkv.supports_batched_fwht_q8_1_blocksum(dev, cur_batch)
                {
                    wqkv.linear_with_q8_1_blocksum_verify(
                        dev,
                        &scratch.normed,
                        &scratch.gate,
                        &scratch.partial_scratch,
                        &scratch.x_q8_qs,
                        &scratch.x_q8_scales,
                        &scratch.x_q8_sums,
                        cur_batch,
                    );
                } else {
                    wqkv.linear_with_q8_1_blocksum(
                        dev,
                        &scratch.normed,
                        &scratch.gate,
                        &scratch.partial_scratch,
                        &scratch.x_q8_qs,
                        &scratch.x_q8_scales,
                        &scratch.x_q8_sums,
                        cur_batch,
                    );
                }
            }
            qkv_ms = mark(t_qkv);
            t_rope = Instant::now();
            if is_q4h {
                rope::fused_rope_fwht_kv_asym_write_packed_qkv(
                    dev,
                    &scratch.gate,
                    &scratch.q,
                    Some(&layer.attn_q_norm),
                    layer.attn_k_norm.as_ref(),
                    &seq.gpu_table,
                    &kv.k_layers[l_idx],
                    &kv.v_layers[l_idx],
                    cur_start_pos,
                    cur_batch,
                    nh,
                    nkv,
                    hd,
                    kv.config.block_size,
                    kv.layer_row_strides[l_idx],
                    v_row_stride_u32,
                    eps,
                    rcfg,
                    v_q_bits,
                );
            } else if let Some(bd) = batched_decode {
                rope::fused_rope_kv_write_packed_qkv_batched(
                    dev,
                    &scratch.gate,
                    &scratch.q,
                    Some(&layer.attn_q_norm),
                    layer.attn_k_norm.as_ref(),
                    bd.block_tables,
                    bd.positions,
                    &kv.k_layers[l_idx],
                    &kv.v_layers[l_idx],
                    cur_batch,
                    bd.max_blocks,
                    nh,
                    nkv,
                    hd,
                    kv.config.block_size,
                    kv.layer_row_strides[l_idx],
                    eps,
                    kv.config.dtype.is_q8(),
                    rcfg,
                );
            } else {
                rope::fused_rope_kv_write_packed_qkv(
                    dev,
                    &scratch.gate,
                    &scratch.q,
                    Some(&layer.attn_q_norm),
                    layer.attn_k_norm.as_ref(),
                    &seq.gpu_table,
                    &kv.k_layers[l_idx],
                    &kv.v_layers[l_idx],
                    cur_start_pos,
                    cur_batch,
                    nh,
                    nkv,
                    hd,
                    kv.config.block_size,
                    kv.layer_row_strides[l_idx],
                    eps,
                    kv.config.dtype.is_q8(),
                    rcfg,
                );
            }
        } else {
            let mut fused_qk = false;
            #[cfg_attr(not(all(feature = "hip", target_os = "linux")), allow(unused_mut))]
            let mut fused_qkv = false;
            #[cfg(all(feature = "hip", target_os = "linux"))]
            if layer.has_kv_write
                && cur_batch == 1
                && dev.profile.backend_name == "rocm-hip"
                && dev.supports_native_dp4a
                && dev.supports_f16
                && h >= 256
                && h.is_multiple_of(256)
                && scratch.normed.len.is_multiple_of(4)
                && scratch.x_q8_sums.len >= h / 32
                && let (
                    Some(WeightMatrix::Q4KDirect {
                        raw_u32: q_raw,
                        rows: q_rows,
                        cols: q_cols,
                    }),
                    Some(WeightMatrix::Q4KDirect {
                        raw_u32: k_raw,
                        rows: k_rows,
                        cols: k_cols,
                    }),
                ) = (&layer.wq, &layer.wk)
                && *q_cols == h
                && *k_cols == h
            {
                match &layer.wv {
                    Some(WeightMatrix::Q4KDirect {
                        raw_u32: v_raw,
                        rows: v_rows,
                        cols: v_cols,
                    }) if *v_cols == h => {
                        crate::kernels::moe::quantize_f32_to_q8_1_sums(
                            dev,
                            &scratch.normed,
                            &scratch.x_q8_qs,
                            &scratch.x_q8_scales,
                            &scratch.x_q8_sums,
                            h,
                        );
                        fused_qkv = crate::kernels::hiprtc::try_gemv_q4k_direct_q8_1_qkv_sums_sdot4(
                            dev,
                            q_raw,
                            k_raw,
                            v_raw,
                            &scratch.x_q8_qs,
                            &scratch.x_q8_scales,
                            &scratch.x_q8_sums,
                            &scratch.q,
                            &scratch.k,
                            &scratch.v,
                            *q_rows,
                            *k_rows,
                            *v_rows,
                            h,
                        );
                        fused_qk = fused_qkv;
                    }
                    Some(WeightMatrix::Q6KSoA {
                        ql,
                        qh,
                        scales,
                        rows: v_rows,
                        cols: v_cols,
                    }) if *v_cols == h => {
                        crate::kernels::moe::quantize_f32_to_q8_1_sums(
                            dev,
                            &scratch.normed,
                            &scratch.x_q8_qs,
                            &scratch.x_q8_scales,
                            &scratch.x_q8_sums,
                            h,
                        );
                        let qk_ok = crate::kernels::hiprtc::try_gemv_q4k_direct_q8_1_qkv_sums_sdot4(
                            dev,
                            q_raw,
                            k_raw,
                            k_raw,
                            &scratch.x_q8_qs,
                            &scratch.x_q8_scales,
                            &scratch.x_q8_sums,
                            &scratch.q,
                            &scratch.k,
                            &scratch.v,
                            *q_rows,
                            *k_rows,
                            0,
                            h,
                        );
                        if qk_ok {
                            fused_qk = true;
                            fused_qkv = crate::kernels::hiprtc::try_gemv_q6k_soa_q8_1_sdot4(
                                dev,
                                ql,
                                qh,
                                scales,
                                &scratch.x_q8_qs,
                                &scratch.x_q8_scales,
                                &scratch.v,
                                *v_rows,
                                h,
                            );
                        }
                    }
                    None => {
                        crate::kernels::moe::quantize_f32_to_q8_1_sums(
                            dev,
                            &scratch.normed,
                            &scratch.x_q8_qs,
                            &scratch.x_q8_scales,
                            &scratch.x_q8_sums,
                            h,
                        );
                        fused_qk = crate::kernels::hiprtc::try_gemv_q4k_direct_q8_1_qkv_sums_sdot4(
                            dev,
                            q_raw,
                            k_raw,
                            k_raw,
                            &scratch.x_q8_qs,
                            &scratch.x_q8_scales,
                            &scratch.x_q8_sums,
                            &scratch.q,
                            &scratch.k,
                            &scratch.v,
                            *q_rows,
                            *k_rows,
                            0,
                            h,
                        );
                    }
                    _ => {}
                }
            }
            if !fused_qk
                && layer.has_kv_write
                && cur_batch == 1
                && h >= 256
                && h.is_multiple_of(256)
                && scratch.normed.len.is_multiple_of(4)
                && let (
                    Some(WeightMatrix::Q4KSoA {
                        qs: q_qs,
                        scales_mins: q_sm,
                        rows: q_rows,
                        cols: q_cols,
                    }),
                    Some(WeightMatrix::Q4KSoA {
                        qs: k_qs,
                        scales_mins: k_sm,
                        rows: k_rows,
                        cols: k_cols,
                    }),
                ) = (&layer.wq, &layer.wk)
                && *q_cols == h
                && *k_cols == h
                && q_qs.len.is_multiple_of(4)
                && k_qs.len.is_multiple_of(4)
            {
                gemv::gemv_q4k_soa_dual(
                    dev,
                    q_qs,
                    q_sm,
                    *q_rows,
                    k_qs,
                    k_sm,
                    *k_rows,
                    &scratch.normed,
                    &scratch.q,
                    &scratch.k,
                    h,
                    cur_batch,
                );
                fused_qk = true;
            }
            let mut npu_qkv_done = false;
            if !fused_qk
                && let Some(n) = npu_prefill
                && let (Some(wq), Some(wk), Some(wv)) = (&layer.wq, &layer.wk, &layer.wv)
                && (n.should_parallel_split_gemm(
                    crate::core::DType::F16,
                    cur_batch,
                    wv.rows(),
                    wv.cols(),
                ) || n.should_offload_prefill_gemm(
                    crate::core::DType::F16,
                    cur_batch,
                    wq.rows(),
                    wq.cols(),
                ) || n.should_offload_prefill_gemm(
                    crate::core::DType::F16,
                    cur_batch,
                    wk.rows(),
                    wk.cols(),
                ) || n.should_offload_prefill_gemm(
                    crate::core::DType::F16,
                    cur_batch,
                    wv.rows(),
                    wv.cols(),
                ))
            {
                let q_ok = crate::models::npu_bridge::try_linear_m_split_gpu_npu(
                    dev,
                    Some(n),
                    wq,
                    &scratch.normed,
                    &scratch.q,
                    &scratch.partial_scratch,
                    cur_batch,
                    false,
                ) || crate::models::npu_bridge::try_linear_npu(
                    dev,
                    n,
                    wq,
                    &scratch.normed,
                    &scratch.q,
                    cur_batch,
                    false,
                );
                if q_ok {
                    if layer.has_kv_write {
                        crate::models::npu_bridge::linear_pair_gpu_npu(
                            dev,
                            Some(n),
                            wk,
                            wv,
                            &scratch.normed,
                            &scratch.k,
                            &scratch.v,
                            &scratch.partial_scratch,
                            cur_batch,
                            false,
                        );
                    }
                    npu_qkv_done = true;
                }
            }
            if !npu_qkv_done {
                let qkv_exact_ok = verify_exact
                    && cur_batch > 1
                    && [layer.wq.as_ref(), layer.wk.as_ref(), layer.wv.as_ref()]
                        .into_iter()
                        .flatten()
                        .filter(|w| w.expects_fwht_input())
                        .all(|w| w.supports_batched_fwht_q8_1_blocksum(dev, cur_batch));
                let qkv_fwht = !fused_qk
                    && (cur_batch > 1 || !use_dp4a)
                    && !qkv_exact_ok
                    && layer
                        .wq
                        .as_ref()
                        .is_some_and(WeightMatrix::expects_fwht_input);
                #[cfg(all(feature = "hip", target_os = "linux"))]
                let qkv_fp16_ready = if qkv_fwht
                    && !fused_qkv
                    && cur_batch >= 128
                    && !qkv_exact_ok
                    && h.is_multiple_of(64)
                    && scratch.partial_scratch.len >= cur_batch * (h / 2)
                {
                    let active_mats = [
                        layer.wq.as_ref(),
                        if layer.has_kv_write {
                            layer.wk.as_ref()
                        } else {
                            None
                        },
                        if layer.has_kv_write {
                            layer.wv.as_ref()
                        } else {
                            None
                        },
                    ];
                    let any_fp16 = active_mats.into_iter().flatten().any(|w| {
                        w.expects_fwht_input()
                            && super::super::helpers::can_linear_pre_fwht_fp16_128(
                                dev, w, cur_batch,
                            )
                    });
                    if any_fp16 {
                        let needs_rot = active_mats.into_iter().flatten().any(|w| {
                            w.expects_fwht_input()
                                && !super::super::helpers::can_linear_pre_fwht_fp16_128(
                                    dev, w, cur_batch,
                                )
                        });
                        if needs_rot {
                            scratch.ensure_mm_normed_fwht(dev, cur_batch * h);
                        }
                        crate::kernels::hiprtc::try_fwht32_f32_to_f16(
                            dev,
                            &scratch.normed,
                            &scratch.partial_scratch,
                            needs_rot.then_some(&scratch.mm_normed_fwht),
                            cur_batch,
                            h,
                        )
                    } else {
                        false
                    }
                } else {
                    false
                };
                #[cfg(not(all(feature = "hip", target_os = "linux")))]
                let qkv_fp16_ready = false;

                let qkv_rot_owned = if qkv_fwht && !qkv_fp16_ready {
                    let needed = cur_batch * h;
                    if scratch.partial_scratch.len >= needed {
                        quant::fwht_rows_block32(
                            dev,
                            &scratch.normed,
                            &scratch.partial_scratch,
                            needed,
                        );
                        None
                    } else {
                        let buf = dev.empty_f32(needed);
                        quant::fwht_rows_block32(dev, &scratch.normed, &buf, needed);
                        Some(buf)
                    }
                } else {
                    None
                };
                if qkv_fwht && !qkv_fp16_ready && cur_batch >= 128 && !qkv_exact_ok {
                    scratch.ensure_x_q8_1(dev, cur_batch, h);
                }
                let qkv_rot = if qkv_fp16_ready {
                    &scratch.mm_normed_fwht
                } else {
                    qkv_rot_owned.as_ref().unwrap_or(&scratch.partial_scratch)
                };
                let qkv_f16 = qkv_fp16_ready.then_some(&scratch.partial_scratch);
                if !fused_qkv {
                    linear_qkv_sep_blocksum(
                        dev,
                        layer,
                        scratch,
                        fused_qk,
                        qkv_fwht,
                        qkv_rot,
                        qkv_f16,
                        pre_fwht_q8_1_ready,
                        cur_batch,
                        verify_exact,
                    );
                }
            }
            qkv_ms = mark(t_qkv);
            t_rope = Instant::now();
            if layer.has_kv_write {
                if is_q4h {
                    rope::fused_rope_fwht_kv_asym_write_ex(
                        dev,
                        &scratch.q,
                        &scratch.k,
                        &scratch.v,
                        Some(&layer.attn_q_norm),
                        layer.attn_k_norm.as_ref(),
                        &seq.gpu_table,
                        &kv.k_layers[l_idx],
                        &kv.v_layers[l_idx],
                        cur_start_pos,
                        cur_batch,
                        nh,
                        nkv,
                        hd,
                        kv.config.block_size,
                        kv.layer_row_strides[l_idx],
                        v_row_stride_u32,
                        eps,
                        rcfg,
                        v_q_bits,
                    );
                } else if let Some(bd) = batched_decode {
                    rope::fused_rope_kv_write_ex_batched(
                        dev,
                        &scratch.q,
                        &scratch.k,
                        &scratch.v,
                        Some(&layer.attn_q_norm),
                        layer.attn_k_norm.as_ref(),
                        bd.block_tables,
                        bd.positions,
                        &kv.k_layers[l_idx],
                        &kv.v_layers[l_idx],
                        cur_batch,
                        bd.max_blocks,
                        nh,
                        nkv,
                        hd,
                        kv.config.block_size,
                        kv.layer_row_strides[l_idx],
                        eps,
                        kv.config.dtype.is_q8(),
                        rcfg,
                    );
                } else {
                    rope::fused_rope_kv_write_ex(
                        dev,
                        &scratch.q,
                        &scratch.k,
                        &scratch.v,
                        Some(&layer.attn_q_norm),
                        layer.attn_k_norm.as_ref(),
                        &seq.gpu_table,
                        &kv.k_layers[l_idx],
                        &kv.v_layers[l_idx],
                        cur_start_pos,
                        cur_batch,
                        nh,
                        nkv,
                        hd,
                        kv.config.block_size,
                        kv.layer_row_strides[l_idx],
                        eps,
                        kv.config.dtype.is_q8(),
                        rcfg,
                    );
                }
            } else {
                if let Some(bd) = batched_decode {
                    rope::rms_norm_rope_inplace_batched(
                        dev,
                        &scratch.q,
                        &layer.attn_q_norm,
                        bd.positions,
                        cur_batch,
                        nh,
                        hd,
                        eps,
                        rcfg,
                    );
                } else {
                    rope::rms_norm_rope_inplace(
                        dev,
                        &scratch.q,
                        &layer.attn_q_norm,
                        cur_start_pos,
                        cur_batch,
                        nh,
                        hd,
                        eps,
                        rcfg,
                    );
                }
                if is_q4h {
                    quant::fwht_rows_block32(dev, &scratch.q, &scratch.q, cur_batch * nh * hd);
                }
            }
        }

        let rope_kv_ms = mark(t_rope);
        let t_attn = Instant::now();
        let attn_scale = cfg.frontier.attn_scale.unwrap_or(1.0);
        let window_size = if layer.is_swa {
            cfg.frontier.sliding_window
        } else {
            0
        };
        let attn_cfg = attention::AttnConfig {
            scale: attn_scale,
            window_size,
            sinks: None,
        };
        let wo_key =
            (capture_io || lora.is_some()).then(|| format!("blk.{l_idx}.attn_output.weight"));
        let wo_has_lora = wo_key.as_deref().is_some_and(|k| has_lora_target(lora, k));
        let wo_prequantized = if let Some(bd) = batched_decode {
            attention::flash_attention_decode_batched(
                dev,
                &scratch.q,
                bd.block_tables,
                bd.seq_lens,
                &kv.k_layers[l_idx],
                &kv.v_layers[l_idx],
                &scratch.attn_out,
                cur_batch,
                bd.max_blocks,
                nh,
                nkv,
                hd,
                kv.config.block_size,
                kv.layer_row_strides[l_idx],
                kv.config.dtype.is_q8(),
                attn_cfg,
            );
            false
        } else if is_q4h {
            match v_q_bits {
                3 => quant::flash_attention_kv_k4v3h_ex(
                    dev,
                    &scratch.q,
                    &seq.gpu_table,
                    &kv.k_layers[l_idx],
                    &kv.v_layers[l_idx],
                    &scratch.attn_out,
                    Some(&scratch.attn_split_out),
                    Some(&scratch.partial_scratch),
                    cur_batch,
                    cur_start_pos,
                    nh,
                    nkv,
                    hd,
                    kv.config.block_size,
                    kv.layer_row_strides[l_idx],
                    v_row_stride_u32,
                    attn_scale,
                    window_size,
                ),
                2 => quant::flash_attention_kv_k4v2h_ex(
                    dev,
                    &scratch.q,
                    &seq.gpu_table,
                    &kv.k_layers[l_idx],
                    &kv.v_layers[l_idx],
                    &scratch.attn_out,
                    Some(&scratch.attn_split_out),
                    Some(&scratch.partial_scratch),
                    cur_batch,
                    cur_start_pos,
                    nh,
                    nkv,
                    hd,
                    kv.config.block_size,
                    kv.layer_row_strides[l_idx],
                    v_row_stride_u32,
                    attn_scale,
                    window_size,
                ),
                _ => quant::flash_attention_kv_q4h_ex(
                    dev,
                    &scratch.q,
                    &seq.gpu_table,
                    &kv.k_layers[l_idx],
                    &kv.v_layers[l_idx],
                    &scratch.attn_out,
                    Some(&scratch.attn_split_out),
                    Some(&scratch.partial_scratch),
                    cur_batch,
                    cur_start_pos,
                    nh,
                    nkv,
                    hd,
                    kv.config.block_size,
                    kv.layer_row_strides[l_idx],
                    attn_scale,
                    window_size,
                    None,
                ),
            }
            quant::fwht_rows_block32(
                dev,
                &scratch.attn_out,
                &scratch.attn_out,
                cur_batch * nh * hd,
            );
            false
        } else {
            let preq = !capture_io
                && !wo_has_lora
                && cur_batch == 1
                && use_dp4a
                && can_gemv_dp4a_b1(dev, &layer.wo)
                && attention::flash_attention_decode_q8_1(
                    dev,
                    &scratch.q,
                    &seq.gpu_table,
                    &kv.k_layers[l_idx],
                    &kv.v_layers[l_idx],
                    &scratch.x_q8_qs,
                    &scratch.x_q8_scales,
                    Some(&scratch.attn_split_out),
                    cur_start_pos,
                    nh,
                    nkv,
                    hd,
                    kv.config.block_size,
                    kv.layer_row_strides[l_idx],
                    kv.config.dtype.is_q8(),
                    attn_cfg,
                );
            if !preq {
                attention::flash_attention_ex_with_split(
                    dev,
                    &scratch.q,
                    &seq.gpu_table,
                    &kv.k_layers[l_idx],
                    &kv.v_layers[l_idx],
                    &scratch.attn_out,
                    Some(&scratch.attn_split_out),
                    cur_start_pos,
                    cur_batch,
                    nh,
                    nkv,
                    hd,
                    kv.config.block_size,
                    kv.layer_row_strides[l_idx],
                    kv.config.dtype.is_q8(),
                    attn_cfg,
                );
            }
            preq
        };
        let attn_ms = mark(t_attn);
        let t_o = Instant::now();

        let can_graph_gemma4_attn_post = cur_batch == 1
            && batched_decode.is_none()
            && scoped.is_none()
            && lora.is_none()
            && npu_prefill.is_none()
            && tp_dist.is_none()
            && !seq.gpu_graph_disabled
            && crate::kernels::cuda::should_enable_gemma4_attn_post_cuda_graph(dev);
        let run_attn_post = |scratch: &mut ExecutionScratch,
                             mut scoped: Option<&mut ScopedRunControl<'_>>|
         -> Result<bool> {
            #[cfg(all(feature = "hip", target_os = "linux"))]
            let wo_did_fp16 = !wo_prequantized
                && !verify_exact
                && cur_batch >= 128
                && npu_prefill.is_none()
                && layer.wo.expects_fwht_input()
                && {
                    let attn_out_buf = scratch.attn_out.clone();
                    let x_buf = scratch.x.clone();
                    super::super::helpers::try_linear_fwht_fp16_128(
                        dev,
                        &layer.wo,
                        &attn_out_buf,
                        &x_buf,
                        scratch,
                        cur_batch,
                    )
                };
            #[cfg(not(all(feature = "hip", target_os = "linux")))]
            let wo_did_fp16 = false;
            if !wo_did_fp16
                && !(npu_prefill.is_some_and(|n| {
                    crate::models::npu_bridge::try_linear_m_split_gpu_npu(
                        dev,
                        Some(n),
                        &layer.wo,
                        &scratch.attn_out,
                        &scratch.x,
                        &scratch.partial_scratch,
                        cur_batch,
                        is_q4h && batched_decode.is_none(),
                    ) || crate::models::npu_bridge::try_linear_npu(
                        dev,
                        n,
                        &layer.wo,
                        &scratch.attn_out,
                        &scratch.x,
                        cur_batch,
                        is_q4h && batched_decode.is_none(),
                    )
                }) || (wo_prequantized
                    && layer.wo.linear_prequantized_q8_1(
                        dev,
                        &scratch.x_q8_qs,
                        &scratch.x_q8_scales,
                        &scratch.x,
                    )))
            {
                layer.wo.linear_with_q8_1_blocksum(
                    dev,
                    &scratch.attn_out,
                    &scratch.x,
                    &scratch.partial_scratch,
                    &scratch.x_q8_qs,
                    &scratch.x_q8_scales,
                    &scratch.x_q8_sums,
                    cur_batch,
                );
            }
            if let Some(key) = wo_key.as_deref() {
                if wo_has_lora {
                    apply_lora_2d(
                        dev,
                        lora,
                        key,
                        &scratch.attn_out,
                        &scratch.x,
                        &scratch.lora_h,
                        cur_batch,
                        layer.wo.rows(),
                    );
                }
                if capture_io && let Some(sc) = scoped.as_deref_mut() {
                    sc.record_last_row_io(
                        dev,
                        key.to_owned(),
                        &scratch.attn_out,
                        layer.wo.cols(),
                        &scratch.x,
                        layer.wo.rows(),
                        cur_batch,
                    )?;
                }
            }
            #[cfg(all(feature = "hip", target_os = "linux"))]
            let ready = {
                let mut fused_res = None;
                if let Some(d) = tp_dist
                    && layer.ffn_moe.is_none()
                    && layer.ffn_dense_mlp.is_some()
                {
                    let x_buf = scratch.x.clone();
                    let want_q8 = cur_batch == 1
                        && use_dp4a
                        && scratch.normed.len.is_multiple_of(4)
                        && scratch.x_q8_qs.len.is_multiple_of(4)
                        && helpers::is_geglu_dp4a_eligible(layer, h);
                    let q8_mode = if want_q8 { 1 } else { 0 };
                    match crate::kernels::hiprtc::try_dist_exchange_bf16_post_add_pre_rms_norm_hip(
                        dev,
                        &d.comm,
                        &x_buf,
                        &layer.attn_post_norm,
                        &scratch.residual,
                        &layer.ffn_norm,
                        (!want_q8).then_some(&scratch.normed),
                        want_q8.then_some(&scratch.x_q8_qs),
                        want_q8.then_some(&scratch.x_q8_scales),
                        None,
                        cur_batch,
                        h,
                        eps,
                        eps,
                        1.0f32,
                        false,
                        q8_mode,
                    ) {
                        Ok(Some(true)) => fused_res = Some(want_q8),
                        Ok(Some(false)) | Ok(None) => {}
                        Err(e) => return Err(crate::models::config::ModelError::Unsupported(e)),
                    }
                }
                match fused_res {
                    Some(q8) => q8,
                    None => tp_all_reduce_and_attn_post_norm_chain_ffn(
                        dev, tp_dist, layer, scratch, cur_batch, h, eps, use_dp4a,
                    )?,
                }
            };
            #[cfg(not(all(feature = "hip", target_os = "linux")))]
            let ready = tp_all_reduce_and_attn_post_norm_chain_ffn(
                dev, tp_dist, layer, scratch, cur_batch, h, eps, use_dp4a,
            )?;
            Ok(ready)
        };
        let mut ffn_q8_1_ready = false;
        if can_graph_gemma4_attn_post {
            let gkey = 0x4180_0000usize | (l_idx << 2) | (wo_prequantized as usize);
            if let Some(ready) = crate::models::arch::graph::run_or_capture_gpu_graph(
                dev,
                seq,
                scratch,
                &format!("gemma4-attn-post L{l_idx}"),
                gkey,
                |&ready| ready as u8,
                |meta| {
                    ffn_q8_1_ready = (meta & 1) != 0;
                },
                |_seq, scratch| run_attn_post(scratch, None),
            )? {
                ffn_q8_1_ready = ready;
            }
        } else {
            ffn_q8_1_ready = run_attn_post(scratch, scoped.as_deref_mut())?;
        }

        let o_proj_ms = mark(t_o);
        let t_ffn = Instant::now();
        let has_ple = ple_per_layer.is_some()
            && layer.ple_inp_gate.is_some()
            && layer.ple_proj.is_some()
            && layer.ple_post_norm.is_some();
        let next_runs = local_l_idx + 1 < weights.layers.len()
            && scoped
                .as_ref()
                .is_none_or(|s| s.should_run_layer(l_idx + 1));
        let (next_pre_w, next_can_q8_1) = if local_l_idx + 1 < weights.layers.len() {
            if !next_runs || (can_prune_shared && l_idx + 1 == shared_start) {
                (None, false)
            } else {
                let nl = &weights.layers[local_l_idx + 1];
                (
                    Some(&nl.attn_norm),
                    nl.wqkv.as_ref().is_some_and(|w| can_gemv_dp4a_b1(dev, w)),
                )
            }
        } else if cur_batch == 1 && run_lm_head && !(pp_dist.is_some() && pp_rank + 1 < pp_ws) {
            (Some(output_norm), can_gemv_dp4a_b1(dev, output_head))
        } else {
            (None, false)
        };
        let chain_q8_1 = cur_batch == 1 && use_dp4a && next_can_q8_1;
        let down_key =
            (capture_io || lora.is_some()).then(|| format!("blk.{l_idx}.ffn_down.weight"));
        let down_has_lora = down_key
            .as_deref()
            .is_some_and(|k| has_lora_target(lora, k));
        // FFN (Dense MLP and/or parallel Dense + MoE)
        if let Some(moe) = &layer.ffn_moe {
            let can_graph_gemma4_moe = cur_batch == 1
                && batched_decode.is_none()
                && scoped.is_none()
                && lora.is_none()
                && npu_prefill.is_none()
                && tp_dist.is_none()
                && !seq.gpu_graph_disabled
                && crate::kernels::cuda::should_enable_gemma4_moe_cuda_graph(dev);
            if can_graph_gemma4_moe {
                ExecutionScratch::ensure_gpu_f32(dev, &mut scratch.q4_xn, h);
                ExecutionScratch::ensure_gpu_f32(dev, &mut scratch.q4_cur, h);
                ExecutionScratch::ensure_gpu_f32(dev, &mut scratch.q4_block_out, h);
                ExecutionScratch::ensure_gpu_f32(dev, &mut scratch.q4_dn_q, h);
                ExecutionScratch::ensure_gpu_f32(dev, &mut scratch.q4_dn_k, h);
                if h.is_multiple_of(32) {
                    scratch.ensure_x_q8_1(dev, 1, h);
                }
                seq.sync_gpu_graph_gen(scratch.byte_len());
            }
            let run_gemma4_moe_ffn = |scratch: &mut ExecutionScratch,
                                      mut scoped: Option<&mut ScopedRunControl<'_>>|
             -> Result<()> {
                let mlp_norm = if can_graph_gemma4_moe {
                    scratch.q4_xn.clone()
                } else {
                    dev.empty_f32(cur_batch * h)
                };
                if let Some((dg, du, dd)) = &layer.ffn_dense_mlp {
                    norm::rms_norm(
                        dev,
                        &scratch.residual,
                        &layer.ffn_norm,
                        &scratch.normed,
                        cur_batch,
                        h,
                        eps,
                    );
                    let inter = dg.rows();
                    let moe_dense_fused = !capture_io
                        && !down_has_lora
                        && dg.expects_fwht_input() == du.expects_fwht_input()
                        && npu_prefill.is_some_and(|n| {
                            let force_fused =
                                std::env::var_os("DUBU_NPU_FUSED_FFN").is_some_and(|v| v == "1");
                            let want_fused = force_fused
                                || (!n.should_parallel_split_gemm(
                                    crate::core::DType::F16,
                                    cur_batch,
                                    dg.rows(),
                                    dg.cols(),
                                ) && n.should_offload_prefill_gemm(
                                    crate::core::DType::F16,
                                    cur_batch,
                                    dg.rows(),
                                    dg.cols(),
                                ));
                            if want_fused
                                && crate::models::npu_bridge::try_ffn_npu_fused(
                                    dev,
                                    n,
                                    cfg,
                                    dg,
                                    du,
                                    dd,
                                    &scratch.normed,
                                    &scratch.x,
                                    cur_batch,
                                    false,
                                )
                            {
                                n.record_shared_expert_op();
                                true
                            } else {
                                false
                            }
                        });
                    if moe_dense_fused {
                        // Gate + Up + GeGLU + Down already executed in one NPU round-trip into `scratch.x`.
                    } else {
                        if let Some(n) = npu_prefill
                            && (n.should_parallel_split_gemm(
                                crate::core::DType::F16,
                                cur_batch,
                                dg.rows(),
                                dg.cols(),
                            ) || n.should_offload_prefill_gemm(
                                crate::core::DType::F16,
                                cur_batch,
                                dg.rows(),
                                dg.cols(),
                            ))
                        {
                            n.record_shared_expert_op();
                            crate::models::npu_bridge::linear_pair_gpu_npu(
                                dev,
                                Some(n),
                                dg,
                                du,
                                &scratch.normed,
                                &scratch.gate,
                                &scratch.up,
                                &scratch.partial_scratch,
                                cur_batch,
                                false,
                            );
                        } else if dg.expects_fwht_input() && du.expects_fwht_input() {
                            #[cfg(all(feature = "hip", target_os = "linux"))]
                            let ffn_fp16_ready = cur_batch >= 128
                                && !verify_exact
                                && h.is_multiple_of(64)
                                && scratch.partial_scratch.len >= cur_batch * (h / 2)
                                && (super::super::helpers::can_linear_pre_fwht_fp16_128(
                                    dev, dg, cur_batch,
                                ) || super::super::helpers::can_linear_pre_fwht_fp16_128(
                                    dev, du, cur_batch,
                                ))
                                && {
                                    let needs_rot =
                                        !super::super::helpers::can_linear_pre_fwht_fp16_128(
                                            dev, dg, cur_batch,
                                        ) || !super::super::helpers::can_linear_pre_fwht_fp16_128(
                                            dev, du, cur_batch,
                                        );
                                    if needs_rot {
                                        scratch.ensure_mm_normed_fwht(dev, cur_batch * h);
                                    }
                                    crate::kernels::hiprtc::try_fwht32_f32_to_f16(
                                        dev,
                                        &scratch.normed,
                                        &scratch.partial_scratch,
                                        needs_rot.then_some(&scratch.mm_normed_fwht),
                                        cur_batch,
                                        h,
                                    )
                                };
                            #[cfg(not(all(feature = "hip", target_os = "linux")))]
                            let ffn_fp16_ready = false;
                            let needed = cur_batch * h;
                            let owned = if !ffn_fp16_ready {
                                if scratch.partial_scratch.len >= needed {
                                    quant::fwht_rows_block32(
                                        dev,
                                        &scratch.normed,
                                        &scratch.partial_scratch,
                                        needed,
                                    );
                                    None
                                } else {
                                    let buf = dev.empty_f32(needed);
                                    quant::fwht_rows_block32(dev, &scratch.normed, &buf, needed);
                                    Some(buf)
                                }
                            } else {
                                None
                            };
                            #[cfg(all(feature = "hip", target_os = "linux"))]
                            let mut did_batched_uprog24 = false;
                            #[cfg(all(feature = "hip", target_os = "linux"))]
                            if !ffn_fp16_ready
                                && (2..=8).contains(&cur_batch)
                                && dev.profile.backend_name == "rocm-hip"
                                && std::env::var_os("DUBU_DEV_NO_HIPRTC_GEMV").is_none()
                                && let (
                                    WeightMatrix::UProg24 {
                                        plane_hi: g_hi,
                                        plane_lo: g_lo,
                                        scales: g_sc,
                                        rows: g_rows,
                                        cols: g_cols,
                                        ..
                                    },
                                    WeightMatrix::UProg24 {
                                        plane_hi: u_hi,
                                        plane_lo: u_lo,
                                        scales: u_sc,
                                        rows: u_rows,
                                        cols: u_cols,
                                        ..
                                    },
                                ) = (dg, du)
                            {
                                let rot = owned.as_ref().unwrap_or(&scratch.partial_scratch);
                                did_batched_uprog24 =
                                    crate::kernels::hiprtc::try_gemv_uprog24_f32_batch_sdot4(
                                        dev,
                                        g_hi,
                                        g_lo,
                                        g_sc,
                                        rot,
                                        &scratch.gate,
                                        *g_rows,
                                        *g_cols,
                                        cur_batch,
                                    ) && crate::kernels::hiprtc::try_gemv_uprog24_f32_batch_sdot4(
                                        dev,
                                        u_hi,
                                        u_lo,
                                        u_sc,
                                        rot,
                                        &scratch.up,
                                        *u_rows,
                                        *u_cols,
                                        cur_batch,
                                    );
                            }
                            #[cfg(not(all(feature = "hip", target_os = "linux")))]
                            let did_batched_uprog24 = false;
                            if !did_batched_uprog24 {
                                #[cfg(all(feature = "hip", target_os = "linux"))]
                                let ffn_preq_ready = if !ffn_fp16_ready
                                    && cur_batch >= 128
                                    && dev.profile.backend_name == "rocm-hip"
                                    && dev.recipe_rq_wmma_policy()
                                        != crate::core::RqWmmaPolicy::Fp16Only
                                    && h.is_multiple_of(64)
                                {
                                    scratch.ensure_x_q8_1(dev, cur_batch, h);
                                    let rot_ref =
                                        owned.as_ref().unwrap_or(&scratch.partial_scratch);
                                    crate::kernels::hiprtc::try_quantize_f32_to_q8_1_w32(
                                        dev,
                                        rot_ref,
                                        &scratch.x_q8_qs,
                                        &scratch.x_q8_scales,
                                        cur_batch * (h / 32),
                                    )
                                } else {
                                    false
                                };
                                let rot = if ffn_fp16_ready {
                                    &scratch.mm_normed_fwht
                                } else {
                                    owned.as_ref().unwrap_or(&scratch.partial_scratch)
                                };
                                #[cfg(all(feature = "hip", target_os = "linux"))]
                                let did_dg = (ffn_fp16_ready
                                    && super::super::helpers::try_linear_pre_fwht_fp16_128(
                                        dev,
                                        dg,
                                        Some(rot),
                                        &scratch.partial_scratch,
                                        &scratch.gate,
                                        cur_batch,
                                    ))
                                    || (ffn_preq_ready
                                        && super::super::helpers::try_linear_pre_fwht_preq_i8(
                                            dev,
                                            dg,
                                            rot,
                                            &scratch.x_q8_qs,
                                            &scratch.x_q8_scales,
                                            &scratch.gate,
                                            cur_batch,
                                        ));
                                #[cfg(not(all(feature = "hip", target_os = "linux")))]
                                let did_dg = false;
                                if !did_dg {
                                    dg.linear_pre_fwht(
                                        dev,
                                        rot,
                                        &scratch.gate,
                                        &scratch.partial_scratch,
                                        cur_batch,
                                    );
                                }
                                #[cfg(all(feature = "hip", target_os = "linux"))]
                                let did_du = (ffn_fp16_ready
                                    && super::super::helpers::try_linear_pre_fwht_fp16_128(
                                        dev,
                                        du,
                                        Some(rot),
                                        &scratch.partial_scratch,
                                        &scratch.up,
                                        cur_batch,
                                    ))
                                    || (ffn_preq_ready
                                        && super::super::helpers::try_linear_pre_fwht_preq_i8(
                                            dev,
                                            du,
                                            rot,
                                            &scratch.x_q8_qs,
                                            &scratch.x_q8_scales,
                                            &scratch.up,
                                            cur_batch,
                                        ));
                                #[cfg(not(all(feature = "hip", target_os = "linux")))]
                                let did_du = false;
                                if !did_du {
                                    du.linear_pre_fwht(
                                        dev,
                                        rot,
                                        &scratch.up,
                                        &scratch.partial_scratch,
                                        cur_batch,
                                    );
                                }
                            }
                        } else {
                            dg.linear(
                                dev,
                                &scratch.normed,
                                &scratch.gate,
                                &scratch.partial_scratch,
                                cur_batch,
                            );
                            du.linear(
                                dev,
                                &scratch.normed,
                                &scratch.up,
                                &scratch.partial_scratch,
                                cur_batch,
                            );
                        }
                        #[cfg(all(feature = "hip", target_os = "linux"))]
                        let moe_dd_done_fused = if !capture_io
                            && !down_has_lora
                            && cur_batch >= 128
                            && npu_prefill.is_none()
                            && !verify_exact
                            && inter.is_multiple_of(64)
                            && scratch.partial_scratch.len >= cur_batch * (inter / 2)
                            && super::super::helpers::can_linear_pre_fwht_fp16_128(
                                dev, dd, cur_batch,
                            ) {
                            crate::kernels::hiprtc::try_geglu_fwht32_f32_to_f16(
                                dev,
                                &scratch.gate,
                                &scratch.up,
                                &scratch.partial_scratch,
                                cur_batch,
                                inter,
                                false,
                            ) && super::super::helpers::try_linear_pre_fwht_fp16_128(
                                dev,
                                dd,
                                None,
                                &scratch.partial_scratch,
                                &scratch.x,
                                cur_batch,
                            )
                        } else {
                            false
                        };
                        #[cfg(not(all(feature = "hip", target_os = "linux")))]
                        let moe_dd_done_fused = false;
                        if !moe_dd_done_fused {
                            activation::fused_geglu(
                                dev,
                                &scratch.gate,
                                &scratch.up,
                                &scratch.gate,
                                cur_batch * inter,
                            );
                            dd.linear_maybe_npu(
                                dev,
                                npu_prefill,
                                &scratch.gate,
                                &scratch.x,
                                &scratch.partial_scratch,
                                cur_batch,
                            );
                        }
                    }
                    if let Some(key) = down_key.as_deref() {
                        if down_has_lora {
                            apply_lora_2d(
                                dev,
                                lora,
                                key,
                                &scratch.gate,
                                &scratch.x,
                                &scratch.lora_h,
                                cur_batch,
                                dd.rows(),
                            );
                        }
                        if capture_io && let Some(sc) = scoped.as_deref_mut() {
                            sc.record_last_row_io(
                                dev,
                                key.to_owned(),
                                &scratch.gate,
                                dd.cols(),
                                &scratch.x,
                                dd.rows(),
                                cur_batch,
                            )?;
                        }
                    }
                    if let Some(pn1) = &layer.ffn_post_norm_1 {
                        norm::rms_norm(dev, &scratch.x, pn1, &mlp_norm, cur_batch, h, eps);
                    } else {
                        copy_slice(dev, &scratch.x, &mlp_norm, 0, 0, cur_batch * h);
                    }
                }

                // Router input on attn_out: rms_norm_no_weight(residual) / sqrt(h) * ffn_gate_inp_s (100% GPU)
                let router_in = if can_graph_gemma4_moe {
                    scratch.q4_cur.clone()
                } else {
                    dev.empty_f32(cur_batch * h)
                };
                norm::rms_norm_no_weight(dev, &scratch.residual, &router_in, cur_batch, h, eps);
                activation::scale_inplace(dev, &router_in, cur_batch * h, 1.0 / (h as f32).sqrt());
                if let Some(gs) = &layer.ffn_gate_inp_s {
                    mul_broadcast_row(dev, &router_in, gs, cur_batch, h);
                }

                let moe_in = if can_graph_gemma4_moe {
                    scratch.q4_block_out.clone()
                } else {
                    dev.empty_f32(cur_batch * h)
                };
                let pn_in = layer.ffn_pre_norm_2.as_ref().unwrap_or(&layer.ffn_norm);
                norm::rms_norm(dev, &scratch.residual, pn_in, &moe_in, cur_batch, h, eps);
                let moe_out = if can_graph_gemma4_moe {
                    scratch.q4_dn_q.clone()
                } else {
                    dev.empty_f32(cur_batch * h)
                };
                crate::models::arch::gpu_forward_ffn_with_npu(
                    dev,
                    cfg,
                    moe,
                    &moe_in,
                    Some(&router_in),
                    &moe_out,
                    cur_batch,
                    scratch,
                    false,
                    None,
                    npu_prefill,
                )?;
                let moe_norm = if can_graph_gemma4_moe {
                    scratch.q4_dn_k.clone()
                } else {
                    dev.empty_f32(cur_batch * h)
                };
                if let Some(pn2) = &layer.ffn_post_norm_2 {
                    norm::rms_norm(dev, &moe_out, pn2, &moe_norm, cur_batch, h, eps);
                } else {
                    copy_slice(dev, &moe_out, &moe_norm, 0, 0, cur_batch * h);
                }

                if layer.ffn_dense_mlp.is_some() {
                    add_into(dev, &mlp_norm, &moe_norm, &scratch.x, cur_batch * h);
                } else {
                    copy_slice(dev, &moe_norm, &scratch.x, 0, 0, cur_batch * h);
                }
                Ok(())
            };
            if can_graph_gemma4_moe {
                let gkey = 0x4140_0000usize | l_idx;
                let _ = crate::models::arch::graph::run_or_capture_gpu_graph_no_seq(
                    dev,
                    seq,
                    scratch,
                    &format!("gemma4-moe-ffn L{l_idx}"),
                    gkey,
                    |scratch| run_gemma4_moe_ffn(scratch, None),
                )?;
            } else {
                run_gemma4_moe_ffn(scratch, scoped.as_deref_mut())?;
            }
        } else if let Some((dg, du, dd)) = &layer.ffn_dense_mlp {
            let inter = dg.rows();
            let ffn_exact_batched = verify_exact
                && cur_batch > 1
                && dg.supports_batched_fwht_q8_1_blocksum(dev, cur_batch)
                && du.supports_batched_fwht_q8_1_blocksum(dev, cur_batch);
            let gemma4_graph_enabled = dev.recipe_gpu_graph()
                && std::env::var("DUBU_GEMMA4_GPU_GRAPH").ok().as_deref() != Some("0");
            let can_graph_gemma4_ffn = cur_batch == 1
                && batched_decode.is_none()
                && scoped.is_none()
                && lora.is_none()
                && npu_prefill.is_none()
                && tp_dist.is_none()
                && gemma4_graph_enabled
                && dev.supports_graph_capture()
                && !seq.gpu_graph_disabled
                && use_dp4a
                && h.is_multiple_of(32)
                && inter.is_multiple_of(32);
            if can_graph_gemma4_ffn {
                scratch.ensure_x_q8_1(dev, 1, h.max(inter));
            }
            let run_dense_ffn_and_post = |scratch: &mut ExecutionScratch,
                                          mut scoped: Option<&mut ScopedRunControl<'_>>|
             -> Result<(bool, bool)> {
                #[allow(unused_mut)]
                let mut dd_done_fused = false;
                #[allow(clippy::if_same_then_else)]
                if npu_prefill.is_some_and(|n| {
                    let force_fused =
                        std::env::var_os("DUBU_NPU_FUSED_FFN").is_some_and(|v| v == "1");
                    let want_fused = force_fused
                        || (!n.should_parallel_split_gemm(
                            crate::core::DType::F16,
                            cur_batch,
                            dg.rows(),
                            dg.cols(),
                        ) && n.should_offload_prefill_gemm(
                            crate::core::DType::F16,
                            cur_batch,
                            dg.rows(),
                            dg.cols(),
                        ));
                    want_fused
                        && dg.expects_fwht_input() == du.expects_fwht_input()
                        && !down_has_lora
                        && lora.is_none()
                        && crate::models::npu_bridge::try_ffn_npu_fused(
                            dev,
                            n,
                            cfg,
                            dg,
                            du,
                            dd,
                            &scratch.normed,
                            &scratch.x,
                            cur_batch,
                            false,
                        )
                }) {
                    dd_done_fused = true;
                } else if npu_prefill.is_some_and(|n| {
                    n.should_parallel_split_gemm(
                        crate::core::DType::F16,
                        cur_batch,
                        dg.rows(),
                        dg.cols(),
                    ) || n.should_offload_prefill_gemm(
                        crate::core::DType::F16,
                        cur_batch,
                        dg.rows(),
                        dg.cols(),
                    )
                }) {
                    crate::models::npu_bridge::linear_pair_gpu_npu(
                        dev,
                        npu_prefill,
                        dg,
                        du,
                        &scratch.normed,
                        &scratch.gate,
                        &scratch.up,
                        &scratch.partial_scratch,
                        cur_batch,
                        false,
                    );
                    activation::fused_geglu(
                        dev,
                        &scratch.gate,
                        &scratch.up,
                        &scratch.gate,
                        cur_batch * inter,
                    );
                } else if cur_batch == 1
                    && let (
                        WeightMatrix::Q4_0SoA {
                            qs: g_qs,
                            scales: g_sc,
                            rows: g_rows,
                            cols: g_cols,
                            scales_per_row_u32: g_spr,
                        },
                        WeightMatrix::Q4_0SoA {
                            qs: u_qs,
                            scales: u_sc,
                            rows: u_rows,
                            cols: u_cols,
                            scales_per_row_u32: u_spr,
                        },
                    ) = (dg, du)
                    && *g_rows == inter
                    && *u_rows == inter
                    && *g_cols == h
                    && *u_cols == h
                    && *g_spr == *u_spr
                {
                    gemv::gemv_q4_0_soa_gate_up_geglu_b1(
                        dev,
                        g_qs,
                        g_sc,
                        u_qs,
                        u_sc,
                        &scratch.normed,
                        &scratch.gate,
                        inter,
                        h,
                        *g_spr,
                    );
                } else if (1..=dev.profile.dense_gemv_max_batch.min(8)).contains(&cur_batch)
                    && scratch.normed.len.is_multiple_of(4)
                    && h.is_multiple_of(32)
                    && let (
                        WeightMatrix::Q8_0SoA {
                            qs: g_qs,
                            scales: g_sc,
                            rows: g_rows,
                            cols: g_cols,
                            qs_row_stride_u32: g_qs_stride,
                            scales_per_row_u32: g_spr,
                        },
                        WeightMatrix::Q8_0SoA {
                            qs: u_qs,
                            scales: u_sc,
                            rows: u_rows,
                            cols: u_cols,
                            qs_row_stride_u32: u_qs_stride,
                            scales_per_row_u32: u_spr,
                        },
                    ) = (dg, du)
                    && *g_rows == inter
                    && *u_rows == inter
                    && *g_cols == h
                    && *u_cols == h
                    && *g_qs_stride == *u_qs_stride
                    && *g_spr == *u_spr
                    && g_qs.len.is_multiple_of(4)
                    && u_qs.len.is_multiple_of(4)
                    && cur_batch == 1
                {
                    if use_dp4a && inter >= 64 {
                        if !ffn_q8_1_ready {
                            gemv::quantize_f32_to_q8_1(
                                dev,
                                &scratch.normed,
                                &scratch.x_q8_qs,
                                &scratch.x_q8_scales,
                                cur_batch,
                                h,
                            );
                        }
                        gemv::gemv_q8_0_q8_1_gate_up_geglu_b1(
                            dev,
                            g_qs,
                            g_sc,
                            u_qs,
                            u_sc,
                            &scratch.x_q8_qs,
                            &scratch.x_q8_scales,
                            &scratch.gate,
                            inter,
                            h,
                            *g_qs_stride,
                            *g_spr,
                        );
                    } else {
                        gemv::gemv_q8_0_soa_gate_up_geglu_b1_strided(
                            dev,
                            g_qs,
                            g_sc,
                            u_qs,
                            u_sc,
                            &scratch.normed,
                            &scratch.gate,
                            inter,
                            h,
                            *g_qs_stride,
                            *g_spr,
                        );
                    }
                } else if dev.supports_f16
                    && cur_batch == 1
                    && use_dp4a
                    && dev.supports_native_dp4a
                    && h.is_multiple_of(32)
                    && dev.profile.backend_name == "rocm-hip"
                    && {
                        #[cfg(all(feature = "hip", target_os = "linux"))]
                        {
                            let did_q4k = if h >= 256
                                && h.is_multiple_of(256)
                                && scratch.normed.len.is_multiple_of(4)
                                && scratch.x_q8_sums.len >= h / 32
                                && let (
                                    WeightMatrix::Q4KDirect {
                                        raw_u32: g_raw,
                                        rows: g_rows,
                                        cols: g_cols,
                                    },
                                    WeightMatrix::Q4KDirect {
                                        raw_u32: u_raw,
                                        rows: u_rows,
                                        cols: u_cols,
                                    },
                                ) = (dg, du)
                                && *g_rows == inter
                                && *u_rows == inter
                                && *g_cols == h
                                && *u_cols == h
                            {
                                crate::kernels::moe::quantize_f32_to_q8_1_sums(
                                    dev,
                                    &scratch.normed,
                                    &scratch.x_q8_qs,
                                    &scratch.x_q8_scales,
                                    &scratch.x_q8_sums,
                                    h,
                                );
                                crate::kernels::hiprtc::try_gemv_q4k_direct_q8_1_gate_up_geglu_sums_sdot4(
                                    dev,
                                    g_raw,
                                    u_raw,
                                    &scratch.x_q8_qs,
                                    &scratch.x_q8_scales,
                                    &scratch.x_q8_sums,
                                    &scratch.gate,
                                    inter,
                                    h,
                                )
                            } else {
                                false
                            };
                            did_q4k
                                || (dev.recipe_fused_gate_up_b1()
                                    && dev.recipe_hiprtc_gemv_policy()
                                        != crate::core::HiprtcGemvPolicy::Off
                                    && std::env::var_os("DUBU_DEV_NO_HIPRTC_GEMV").is_none()
                                    && match (dg, du) {
                                        (
                                            WeightMatrix::USpq3Ldlq {
                                                plane_b2: g_b2,
                                                plane_b1: g_b1,
                                                scales: g_sc,
                                                outliers: g_ol,
                                                rows: g_rows,
                                                cols: g_cols,
                                                ..
                                            },
                                            WeightMatrix::USpq3Ldlq {
                                                plane_b2: u_b2,
                                                plane_b1: u_b1,
                                                scales: u_sc,
                                                outliers: u_ol,
                                                rows: u_rows,
                                                cols: u_cols,
                                                ..
                                            },
                                        ) if *g_rows == inter
                                            && *u_rows == inter
                                            && *g_cols == h
                                            && *u_cols == h =>
                                        {
                                            scratch.ensure_x_q8_1(dev, 1, h);
                                            quant::fwht_rows_block32_q8_1_blocksum(
                                                dev,
                                                &scratch.normed,
                                                &scratch.x_q8_qs,
                                                &scratch.x_q8_scales,
                                                &scratch.x_q8_sums,
                                                h,
                                            );
                                            crate::kernels::hiprtc::try_gemv_uspq3_gate_up_geglu_sdot4(
                                                dev,
                                                g_b2,
                                                g_b1,
                                                g_sc,
                                                g_ol,
                                                u_b2,
                                                u_b1,
                                                u_sc,
                                                u_ol,
                                                &scratch.x_q8_qs,
                                                &scratch.x_q8_scales,
                                                &scratch.x_q8_sums,
                                                &scratch.gate,
                                                inter,
                                                h,
                                            )
                                        }
                                        (
                                            WeightMatrix::UProg24 {
                                                plane_hi: g_hi,
                                                plane_lo: g_lo,
                                                scales: g_sc,
                                                rows: g_rows,
                                                cols: g_cols,
                                                ..
                                            },
                                            WeightMatrix::UProg24 {
                                                plane_hi: u_hi,
                                                plane_lo: u_lo,
                                                scales: u_sc,
                                                rows: u_rows,
                                                cols: u_cols,
                                                ..
                                            },
                                        ) if *g_rows == inter
                                            && *u_rows == inter
                                            && *g_cols == h
                                            && *u_cols == h =>
                                        {
                                            scratch.ensure_x_q8_1(dev, 1, h);
                                            quant::fwht_rows_block32_q8_1_blocksum(
                                                dev,
                                                &scratch.normed,
                                                &scratch.x_q8_qs,
                                                &scratch.x_q8_scales,
                                                &scratch.x_q8_sums,
                                                h,
                                            );
                                            crate::kernels::hiprtc::try_gemv_uprog24_gate_up_geglu_sdot4(
                                                dev,
                                                g_hi,
                                                g_lo,
                                                g_sc,
                                                u_hi,
                                                u_lo,
                                                u_sc,
                                                &scratch.x_q8_qs,
                                                &scratch.x_q8_scales,
                                                &scratch.x_q8_sums,
                                                &scratch.gate,
                                                inter,
                                                h,
                                            )
                                        }
                                        _ => false,
                                    })
                        }
                        #[cfg(not(all(feature = "hip", target_os = "linux")))]
                        {
                            false
                        }
                    }
                {
                } else if dev.profile.backend_name == "cuda"
                    && dev.supports_f16
                    && cur_batch == 1
                    && use_dp4a
                    && dev.supports_native_dp4a
                    && h.is_multiple_of(32)
                    && {
                        match (dg, du) {
                            (
                                WeightMatrix::Q4KDirect {
                                    raw_u32: g_raw,
                                    rows: g_rows,
                                    cols: g_cols,
                                },
                                WeightMatrix::Q4KDirect {
                                    raw_u32: u_raw,
                                    rows: u_rows,
                                    cols: u_cols,
                                },
                            ) if *g_rows == inter
                                && *u_rows == inter
                                && *g_cols == h
                                && *u_cols == h
                                && h >= 256
                                && h.is_multiple_of(256)
                                && scratch.normed.len.is_multiple_of(4) =>
                            {
                                scratch.ensure_x_q8_1(dev, 1, h);
                                crate::kernels::moe::quantize_f32_to_q8_1_sums(
                                    dev,
                                    &scratch.normed,
                                    &scratch.x_q8_qs,
                                    &scratch.x_q8_scales,
                                    &scratch.x_q8_sums,
                                    h,
                                );
                                crate::kernels::cuda::try_gemv_q4k_direct_q8_1_gate_up_act_b1_cuda(
                                    dev,
                                    g_raw,
                                    u_raw,
                                    &scratch.x_q8_qs,
                                    &scratch.x_q8_scales,
                                    &scratch.x_q8_sums,
                                    &scratch.gate,
                                    inter,
                                    h,
                                    crate::kernels::cuda::CudaFusedAct::GeGlu,
                                )
                            }
                            (
                                WeightMatrix::Q4KSoA {
                                    qs: g_qs,
                                    scales_mins: g_sm,
                                    rows: g_rows,
                                    cols: g_cols,
                                },
                                WeightMatrix::Q4KSoA {
                                    qs: u_qs,
                                    scales_mins: u_sm,
                                    rows: u_rows,
                                    cols: u_cols,
                                },
                            ) if *g_rows == inter
                                && *u_rows == inter
                                && *g_cols == h
                                && *u_cols == h
                                && h >= 256
                                && h.is_multiple_of(256) =>
                            {
                                scratch.ensure_x_q8_1(dev, 1, h);
                                if !ffn_q8_1_ready {
                                    gemv::quantize_f32_to_q8_1(
                                        dev,
                                        &scratch.normed,
                                        &scratch.x_q8_qs,
                                        &scratch.x_q8_scales,
                                        1,
                                        h,
                                    );
                                }
                                crate::kernels::cuda::try_gemv_q4k_soa_q8_1_gate_up_act_b1_cuda(
                                    dev,
                                    g_qs,
                                    g_sm,
                                    u_qs,
                                    u_sm,
                                    &scratch.x_q8_qs,
                                    &scratch.x_q8_scales,
                                    &scratch.gate,
                                    inter,
                                    h,
                                    crate::kernels::cuda::CudaFusedAct::GeGlu,
                                )
                            }
                            (
                                WeightMatrix::Q6KSoA {
                                    ql: g_ql,
                                    qh: g_qh,
                                    scales: g_sc,
                                    rows: g_rows,
                                    cols: g_cols,
                                },
                                WeightMatrix::Q6KSoA {
                                    ql: u_ql,
                                    qh: u_qh,
                                    scales: u_sc,
                                    rows: u_rows,
                                    cols: u_cols,
                                },
                            ) if *g_rows == inter
                                && *u_rows == inter
                                && *g_cols == h
                                && *u_cols == h
                                && h >= 256
                                && h.is_multiple_of(256) =>
                            {
                                scratch.ensure_x_q8_1(dev, 1, h);
                                if !ffn_q8_1_ready {
                                    gemv::quantize_f32_to_q8_1(
                                        dev,
                                        &scratch.normed,
                                        &scratch.x_q8_qs,
                                        &scratch.x_q8_scales,
                                        1,
                                        h,
                                    );
                                }
                                crate::kernels::cuda::try_gemv_q6k_soa_q8_1_gate_up_act_b1_cuda(
                                    dev,
                                    g_ql,
                                    g_qh,
                                    g_sc,
                                    u_ql,
                                    u_qh,
                                    u_sc,
                                    &scratch.x_q8_qs,
                                    &scratch.x_q8_scales,
                                    &scratch.gate,
                                    inter,
                                    h,
                                    crate::kernels::cuda::CudaFusedAct::GeGlu,
                                )
                            }
                            (
                                WeightMatrix::UProg24 {
                                    plane_hi: g_hi,
                                    plane_lo: g_lo,
                                    scales: g_sc,
                                    rows: g_rows,
                                    cols: g_cols,
                                    ..
                                },
                                WeightMatrix::UProg24 {
                                    plane_hi: u_hi,
                                    plane_lo: u_lo,
                                    scales: u_sc,
                                    rows: u_rows,
                                    cols: u_cols,
                                    ..
                                },
                            ) if *g_rows == inter
                                && *u_rows == inter
                                && *g_cols == h
                                && *u_cols == h =>
                            {
                                scratch.ensure_x_q8_1(dev, 1, h);
                                quant::fwht_rows_block32_q8_1_blocksum(
                                    dev,
                                    &scratch.normed,
                                    &scratch.x_q8_qs,
                                    &scratch.x_q8_scales,
                                    &scratch.x_q8_sums,
                                    h,
                                );
                                crate::kernels::cuda::try_gemv_uprog24_q8_1_gate_up_act_b1_cuda(
                                    dev,
                                    g_hi,
                                    g_lo,
                                    g_sc,
                                    u_hi,
                                    u_lo,
                                    u_sc,
                                    &scratch.x_q8_qs,
                                    &scratch.x_q8_scales,
                                    &scratch.x_q8_sums,
                                    &scratch.gate,
                                    inter,
                                    h,
                                    crate::kernels::cuda::CudaFusedAct::GeGlu,
                                )
                            }
                            _ => false,
                        }
                    }
                {
                } else if dev.supports_f16
                    && cur_batch == 1
                    && let (
                        WeightMatrix::Q4KSoA {
                            qs: g_qs,
                            scales_mins: g_sm,
                            rows: g_rows,
                            cols: g_cols,
                        },
                        WeightMatrix::Q4KSoA {
                            qs: u_qs,
                            scales_mins: u_sm,
                            rows: u_rows,
                            cols: u_cols,
                        },
                    ) = (dg, du)
                    && *g_rows == inter
                    && *u_rows == inter
                    && *g_cols == h
                    && *u_cols == h
                    && h >= 256
                    && h.is_multiple_of(256)
                    && g_qs.len.is_multiple_of(4)
                    && u_qs.len.is_multiple_of(4)
                    && scratch.normed.len.is_multiple_of(4)
                {
                    if use_dp4a
                        && dev.supports_native_dp4a
                        && inter >= 64
                        && scratch.x_q8_qs.len.is_multiple_of(4)
                    {
                        if !ffn_q8_1_ready {
                            gemv::quantize_f32_to_q8_1(
                                dev,
                                &scratch.normed,
                                &scratch.x_q8_qs,
                                &scratch.x_q8_scales,
                                1,
                                h,
                            );
                        }
                        gemv::gemv_q4k_soa_q8_1_gate_up_geglu_b1(
                            dev,
                            g_qs,
                            g_sm,
                            u_qs,
                            u_sm,
                            &scratch.x_q8_qs,
                            &scratch.x_q8_scales,
                            &scratch.gate,
                            inter,
                            h,
                        );
                    } else {
                        gemv::gemv_q4k_soa_gate_up_geglu(
                            dev,
                            g_qs,
                            g_sm,
                            u_qs,
                            u_sm,
                            &scratch.normed,
                            &scratch.gate,
                            inter,
                            h,
                            cur_batch,
                        );
                    }
                } else if (cur_batch > 1 || !use_dp4a)
                    && !ffn_exact_batched
                    && dg.expects_fwht_input()
                    && du.expects_fwht_input()
                {
                    #[cfg(all(feature = "hip", target_os = "linux"))]
                    let ffn_fp16_ready = cur_batch >= 128
                        && h.is_multiple_of(64)
                        && scratch.partial_scratch.len >= cur_batch * (h / 2)
                        && (super::super::helpers::can_linear_pre_fwht_fp16_128(
                            dev, dg, cur_batch,
                        ) || super::super::helpers::can_linear_pre_fwht_fp16_128(
                            dev, du, cur_batch,
                        ))
                        && {
                            let needs_rot = !super::super::helpers::can_linear_pre_fwht_fp16_128(
                                dev, dg, cur_batch,
                            )
                                || !super::super::helpers::can_linear_pre_fwht_fp16_128(
                                    dev, du, cur_batch,
                                );
                            if needs_rot {
                                scratch.ensure_mm_normed_fwht(dev, cur_batch * h);
                            }
                            crate::kernels::hiprtc::try_fwht32_f32_to_f16(
                                dev,
                                &scratch.normed,
                                &scratch.partial_scratch,
                                needs_rot.then_some(&scratch.mm_normed_fwht),
                                cur_batch,
                                h,
                            )
                        };
                    #[cfg(not(all(feature = "hip", target_os = "linux")))]
                    let ffn_fp16_ready = false;
                    let needed = cur_batch * h;
                    let owned = if !ffn_fp16_ready {
                        if scratch.partial_scratch.len >= needed {
                            quant::fwht_rows_block32(
                                dev,
                                &scratch.normed,
                                &scratch.partial_scratch,
                                needed,
                            );
                            None
                        } else {
                            let buf = dev.empty_f32(needed);
                            quant::fwht_rows_block32(dev, &scratch.normed, &buf, needed);
                            Some(buf)
                        }
                    } else {
                        None
                    };
                    #[cfg(all(feature = "hip", target_os = "linux"))]
                    let mut did_batched_uprog24 = false;
                    #[cfg(all(feature = "hip", target_os = "linux"))]
                    if !ffn_fp16_ready
                        && (2..=8).contains(&cur_batch)
                        && dev.profile.backend_name == "rocm-hip"
                        && std::env::var_os("DUBU_DEV_NO_HIPRTC_GEMV").is_none()
                        && let (
                            WeightMatrix::UProg24 {
                                plane_hi: g_hi,
                                plane_lo: g_lo,
                                scales: g_sc,
                                rows: g_rows,
                                cols: g_cols,
                                ..
                            },
                            WeightMatrix::UProg24 {
                                plane_hi: u_hi,
                                plane_lo: u_lo,
                                scales: u_sc,
                                rows: u_rows,
                                cols: u_cols,
                                ..
                            },
                        ) = (dg, du)
                    {
                        let rot = owned.as_ref().unwrap_or(&scratch.partial_scratch);
                        did_batched_uprog24 =
                            crate::kernels::hiprtc::try_gemv_uprog24_f32_batch_sdot4(
                                dev,
                                g_hi,
                                g_lo,
                                g_sc,
                                rot,
                                &scratch.gate,
                                *g_rows,
                                *g_cols,
                                cur_batch,
                            ) && crate::kernels::hiprtc::try_gemv_uprog24_f32_batch_sdot4(
                                dev,
                                u_hi,
                                u_lo,
                                u_sc,
                                rot,
                                &scratch.up,
                                *u_rows,
                                *u_cols,
                                cur_batch,
                            );
                    }
                    #[cfg(not(all(feature = "hip", target_os = "linux")))]
                    let did_batched_uprog24 = false;
                    if !did_batched_uprog24 {
                        #[cfg(all(feature = "hip", target_os = "linux"))]
                        let ffn_preq_ready = if !ffn_fp16_ready
                            && cur_batch >= 128
                            && dev.profile.backend_name == "rocm-hip"
                            && dev.recipe_rq_wmma_policy() != crate::core::RqWmmaPolicy::Fp16Only
                            && h.is_multiple_of(64)
                        {
                            scratch.ensure_x_q8_1(dev, cur_batch, h);
                            let rot_ref = owned.as_ref().unwrap_or(&scratch.partial_scratch);
                            crate::kernels::hiprtc::try_quantize_f32_to_q8_1_w32(
                                dev,
                                rot_ref,
                                &scratch.x_q8_qs,
                                &scratch.x_q8_scales,
                                cur_batch * (h / 32),
                            )
                        } else {
                            false
                        };
                        let rot = if ffn_fp16_ready {
                            &scratch.mm_normed_fwht
                        } else {
                            owned.as_ref().unwrap_or(&scratch.partial_scratch)
                        };
                        #[cfg(all(feature = "hip", target_os = "linux"))]
                        let did_dg = (ffn_fp16_ready
                            && super::super::helpers::try_linear_pre_fwht_fp16_128(
                                dev,
                                dg,
                                Some(rot),
                                &scratch.partial_scratch,
                                &scratch.gate,
                                cur_batch,
                            ))
                            || (ffn_preq_ready
                                && super::super::helpers::try_linear_pre_fwht_preq_i8(
                                    dev,
                                    dg,
                                    rot,
                                    &scratch.x_q8_qs,
                                    &scratch.x_q8_scales,
                                    &scratch.gate,
                                    cur_batch,
                                ));
                        #[cfg(not(all(feature = "hip", target_os = "linux")))]
                        let did_dg = false;
                        if !did_dg {
                            dg.linear_pre_fwht(
                                dev,
                                rot,
                                &scratch.gate,
                                &scratch.partial_scratch,
                                cur_batch,
                            );
                        }
                        #[cfg(all(feature = "hip", target_os = "linux"))]
                        let did_du = (ffn_fp16_ready
                            && super::super::helpers::try_linear_pre_fwht_fp16_128(
                                dev,
                                du,
                                Some(rot),
                                &scratch.partial_scratch,
                                &scratch.up,
                                cur_batch,
                            ))
                            || (ffn_preq_ready
                                && super::super::helpers::try_linear_pre_fwht_preq_i8(
                                    dev,
                                    du,
                                    rot,
                                    &scratch.x_q8_qs,
                                    &scratch.x_q8_scales,
                                    &scratch.up,
                                    cur_batch,
                                ));
                        #[cfg(not(all(feature = "hip", target_os = "linux")))]
                        let did_du = false;
                        if !did_du {
                            du.linear_pre_fwht(
                                dev,
                                rot,
                                &scratch.up,
                                &scratch.partial_scratch,
                                cur_batch,
                            );
                        }
                    }
                    #[cfg(all(feature = "hip", target_os = "linux"))]
                    if !capture_io
                        && !down_has_lora
                        && cur_batch >= 128
                        && npu_prefill.is_none()
                        && !verify_exact
                        && inter.is_multiple_of(64)
                    {
                        if scratch.partial_scratch.len >= cur_batch * (inter / 2)
                            && super::super::helpers::can_linear_pre_fwht_fp16_128(
                                dev, dd, cur_batch,
                            )
                        {
                            if crate::kernels::hiprtc::try_geglu_fwht32_f32_to_f16(
                                dev,
                                &scratch.gate,
                                &scratch.up,
                                &scratch.partial_scratch,
                                cur_batch,
                                inter,
                                false,
                            ) {
                                dd_done_fused = super::super::helpers::try_linear_pre_fwht_fp16_128(
                                    dev,
                                    dd,
                                    None,
                                    &scratch.partial_scratch,
                                    &scratch.x,
                                    cur_batch,
                                );
                            }
                        } else if super::super::helpers::can_linear_pre_fwht_preq_i8(
                            dev, dd, cur_batch,
                        ) {
                            scratch.ensure_x_q8_1(dev, cur_batch, inter);
                            let needs_rot = matches!(dd, WeightMatrix::USpq3Ldlq { .. });
                            if crate::kernels::hiprtc::try_geglu_fwht32_q8_1(
                                dev,
                                &scratch.gate,
                                &scratch.up,
                                &scratch.x_q8_qs,
                                &scratch.x_q8_scales,
                                cur_batch * (inter / 32),
                                needs_rot,
                            ) {
                                dd_done_fused = super::super::helpers::try_linear_pre_fwht_preq_i8(
                                    dev,
                                    dd,
                                    &scratch.gate,
                                    &scratch.x_q8_qs,
                                    &scratch.x_q8_scales,
                                    &scratch.x,
                                    cur_batch,
                                );
                            }
                        }
                    }
                    if !dd_done_fused {
                        activation::fused_geglu(
                            dev,
                            &scratch.gate,
                            &scratch.up,
                            &scratch.gate,
                            cur_batch * inter,
                        );
                    }
                } else if ffn_exact_batched {
                    dg.linear_with_q8_1_blocksum_verify(
                        dev,
                        &scratch.normed,
                        &scratch.gate,
                        &scratch.partial_scratch,
                        &scratch.x_q8_qs,
                        &scratch.x_q8_scales,
                        &scratch.x_q8_sums,
                        cur_batch,
                    );
                    du.linear_with_q8_1_reuse_x_blocksum_verify(
                        dev,
                        &scratch.normed,
                        &scratch.up,
                        &scratch.partial_scratch,
                        &scratch.x_q8_qs,
                        &scratch.x_q8_scales,
                        &scratch.x_q8_sums,
                        cur_batch,
                    );
                    activation::fused_geglu(
                        dev,
                        &scratch.gate,
                        &scratch.up,
                        &scratch.gate,
                        cur_batch * inter,
                    );
                } else {
                    // Env-gated Variant C fused gate/up + GeGLU prefill path
                    // (`DUBU_DEV_Q8_T1_GATE_UP=1`): one launch replaces the gate
                    // GEMM, up GEMM, and fused_geglu. Falls back to the exact
                    // separate path whenever any guard fails.
                    #[cfg(all(feature = "hip", target_os = "linux"))]
                    let fused_q8_t1 = match (dg, du) {
                        (
                            WeightMatrix::Q8_0SoA {
                                qs: g_qs,
                                scales: g_sc,
                                rows: g_rows,
                                cols: g_cols,
                                qs_row_stride_u32: g_qs_stride,
                                scales_per_row_u32: g_spr,
                            },
                            WeightMatrix::Q8_0SoA {
                                qs: u_qs,
                                scales: u_sc,
                                rows: u_rows,
                                cols: u_cols,
                                qs_row_stride_u32: u_qs_stride,
                                scales_per_row_u32: u_spr,
                            },
                        ) => crate::kernels::hiprtc::try_gemm_q8_0_t1_gate_up_c(
                            dev,
                            g_qs,
                            g_sc,
                            *g_rows,
                            *g_cols,
                            *g_qs_stride,
                            *g_spr,
                            u_qs,
                            u_sc,
                            *u_rows,
                            *u_cols,
                            *u_qs_stride,
                            *u_spr,
                            &scratch.normed,
                            &scratch.gate,
                            &scratch.partial_scratch,
                            cur_batch,
                            crate::kernels::t1_gate_up::GateUpAct::GeGlu,
                        ),
                        _ => false,
                    };
                    #[cfg(not(all(feature = "hip", target_os = "linux")))]
                    let fused_q8_t1 = false;
                    #[cfg(all(feature = "hip", target_os = "linux"))]
                    let hiprtc_fused = if !fused_q8_t1
                        && cur_batch >= 32
                        && let (
                            WeightMatrix::Q8_0SoA {
                                qs: g_qs,
                                scales: g_sc,
                                rows: g_rows,
                                cols: g_cols,
                                qs_row_stride_u32: g_qs_stride,
                                scales_per_row_u32: g_spr,
                            },
                            WeightMatrix::Q8_0SoA {
                                qs: u_qs,
                                scales: u_sc,
                                rows: u_rows,
                                cols: u_cols,
                                qs_row_stride_u32: u_qs_stride,
                                scales_per_row_u32: u_spr,
                            },
                        ) = (dg, du)
                        && *g_rows == inter
                        && *u_rows == inter
                        && *g_cols == h
                        && *u_cols == h
                        && *g_qs_stride == *u_qs_stride
                        && *g_spr == *u_spr
                    {
                        crate::kernels::hiprtc::try_gemm_q8_0_soa_gate_up_act_i8_from_f32(
                            dev,
                            g_qs,
                            g_sc,
                            u_qs,
                            u_sc,
                            &scratch.normed,
                            &scratch.gate,
                            cur_batch,
                            inter,
                            h,
                            *g_qs_stride,
                            *g_spr,
                            1,
                        )
                    } else {
                        false
                    };
                    #[cfg(not(all(feature = "hip", target_os = "linux")))]
                    let hiprtc_fused = false;
                    if !fused_q8_t1 && !hiprtc_fused {
                        dg.linear_with_q8_1_blocksum(
                            dev,
                            &scratch.normed,
                            &scratch.gate,
                            &scratch.partial_scratch,
                            &scratch.x_q8_qs,
                            &scratch.x_q8_scales,
                            &scratch.x_q8_sums,
                            cur_batch,
                        );
                        if cur_batch == 1
                            && !dg.supports_fwht_q8_1_dp4a(dev)
                            && du.supports_fwht_q8_1_dp4a(dev)
                        {
                            du.linear_with_q8_1_blocksum(
                                dev,
                                &scratch.normed,
                                &scratch.up,
                                &scratch.partial_scratch,
                                &scratch.x_q8_qs,
                                &scratch.x_q8_scales,
                                &scratch.x_q8_sums,
                                cur_batch,
                            );
                        } else {
                            du.linear_with_q8_1_reuse_x_blocksum(
                                dev,
                                &scratch.normed,
                                &scratch.up,
                                &scratch.partial_scratch,
                                &scratch.x_q8_qs,
                                &scratch.x_q8_scales,
                                &scratch.x_q8_sums,
                                cur_batch,
                            );
                        }
                        activation::fused_geglu(
                            dev,
                            &scratch.gate,
                            &scratch.up,
                            &scratch.gate,
                            cur_batch * inter,
                        );
                    }
                }
                if !dd_done_fused
                    && !npu_prefill.is_some_and(|n| {
                        crate::models::npu_bridge::try_linear_m_split_gpu_npu(
                            dev,
                            Some(n),
                            dd,
                            &scratch.gate,
                            &scratch.x,
                            &scratch.partial_scratch,
                            cur_batch,
                            false,
                        ) || crate::models::npu_bridge::try_linear_npu(
                            dev,
                            n,
                            dd,
                            &scratch.gate,
                            &scratch.x,
                            cur_batch,
                            false,
                        )
                    })
                {
                    if verify_exact
                        && cur_batch > 1
                        && dd.supports_batched_fwht_q8_1_blocksum(dev, cur_batch)
                    {
                        dd.linear_with_q8_1_blocksum_verify(
                            dev,
                            &scratch.gate,
                            &scratch.x,
                            &scratch.partial_scratch,
                            &scratch.x_q8_qs,
                            &scratch.x_q8_scales,
                            &scratch.x_q8_sums,
                            cur_batch,
                        );
                    } else {
                        #[cfg(all(feature = "hip", target_os = "linux"))]
                        let dd_did_fp16 =
                            !verify_exact && cur_batch >= 128 && dd.expects_fwht_input() && {
                                let gate_buf = scratch.gate.clone();
                                let x_buf = scratch.x.clone();
                                super::super::helpers::try_linear_fwht_fp16_128(
                                    dev, dd, &gate_buf, &x_buf, scratch, cur_batch,
                                )
                            };
                        #[cfg(not(all(feature = "hip", target_os = "linux")))]
                        let dd_did_fp16 = false;
                        if !dd_did_fp16 {
                            dd.linear_with_q8_1_blocksum(
                                dev,
                                &scratch.gate,
                                &scratch.x,
                                &scratch.partial_scratch,
                                &scratch.x_q8_qs,
                                &scratch.x_q8_scales,
                                &scratch.x_q8_sums,
                                cur_batch,
                            );
                        }
                    }
                }
                if let Some(key) = down_key.as_deref() {
                    if down_has_lora {
                        apply_lora_2d(
                            dev,
                            lora,
                            key,
                            &scratch.gate,
                            &scratch.x,
                            &scratch.lora_h,
                            cur_batch,
                            dd.rows(),
                        );
                    }
                    if capture_io && let Some(sc) = scoped.as_deref_mut() {
                        sc.record_last_row_io(
                            dev,
                            key.to_owned(),
                            &scratch.gate,
                            dd.cols(),
                            &scratch.x,
                            dd.rows(),
                            cur_batch,
                        )?;
                    }
                }
                if !has_ple {
                    #[cfg(all(feature = "hip", target_os = "linux"))]
                    if let (Some(d), Some(pre_w)) = (tp_dist, next_pre_w) {
                        let x_buf = scratch.x.clone();
                        let want_q8 = chain_q8_1
                            && cur_batch == 1
                            && h.is_multiple_of(32)
                            && scratch.x_q8_qs.len.is_multiple_of(4);
                        let q8_mode = if want_q8 { 1 } else { 0 };
                        match crate::kernels::hiprtc::try_dist_exchange_bf16_post_add_pre_rms_norm_hip(
                            dev,
                            &d.comm,
                            &x_buf,
                            &layer.ffn_post_norm,
                            &scratch.residual,
                            pre_w,
                            (!want_q8).then_some(&scratch.normed),
                            want_q8.then_some(&scratch.x_q8_qs),
                            want_q8.then_some(&scratch.x_q8_scales),
                            None,
                            cur_batch,
                            h,
                            eps,
                            eps,
                            layer.out_scale.unwrap_or(1.0f32),
                            false,
                            q8_mode,
                        ) {
                            Ok(Some(true)) => return Ok((!want_q8, want_q8)),
                            Ok(Some(false)) | Ok(None) => {}
                            Err(e) => {
                                return Err(crate::models::config::ModelError::Unsupported(e));
                            }
                        }
                    }
                    tp_all_reduce_and_post_norm_chain_next(
                        dev,
                        tp_dist,
                        &layer.ffn_post_norm,
                        scratch,
                        next_pre_w,
                        chain_q8_1,
                        cur_batch,
                        h,
                        eps,
                        layer.out_scale,
                    )
                } else {
                    if let Some(d) = tp_dist {
                        tp_all_reduce_gpu_x_inplace(dev, &*d.comm, scratch, cur_batch * h)?;
                    }
                    norm::rms_norm_add_residual(
                        dev,
                        &scratch.x,
                        &layer.ffn_post_norm,
                        &scratch.residual,
                        cur_batch,
                        h,
                        eps,
                    );
                    Ok((false, false))
                }
            };
            if can_graph_gemma4_ffn {
                let gkey = 0x4100_0000usize
                    | (l_idx << 3)
                    | ((ffn_q8_1_ready as usize) << 2)
                    | ((has_ple as usize) << 1)
                    | (chain_q8_1 as usize);
                if let Some((pn, pq)) = crate::models::arch::graph::run_or_capture_gpu_graph(
                    dev,
                    seq,
                    scratch,
                    &format!("gemma4-ffn L{l_idx}"),
                    gkey,
                    |&(pn, pq)| (pn as u8) | ((pq as u8) << 1),
                    |meta| {
                        pre_normed_ready = (meta & 1) != 0;
                        pre_q8_1_ready = (meta & 2) != 0;
                    },
                    |_seq, scratch| run_dense_ffn_and_post(scratch, None),
                )? {
                    pre_normed_ready = pn;
                    pre_q8_1_ready = pq;
                }
            } else {
                (pre_normed_ready, pre_q8_1_ready) =
                    run_dense_ffn_and_post(scratch, scoped.as_deref_mut())?;
            }
        }
        if layer.ffn_moe.is_some() || layer.ffn_dense_mlp.is_none() {
            if !has_ple {
                (pre_normed_ready, pre_q8_1_ready) = tp_all_reduce_and_post_norm_chain_next(
                    dev,
                    tp_dist,
                    &layer.ffn_post_norm,
                    scratch,
                    next_pre_w,
                    chain_q8_1,
                    cur_batch,
                    h,
                    eps,
                    layer.out_scale,
                )?;
            } else {
                if let Some(d) = tp_dist {
                    tp_all_reduce_gpu_x_inplace(dev, &*d.comm, scratch, cur_batch * h)?;
                }
                norm::rms_norm_add_residual(
                    dev,
                    &scratch.x,
                    &layer.ffn_post_norm,
                    &scratch.residual,
                    cur_batch,
                    h,
                    eps,
                );
            }
        }

        let ffn_ms = mark(t_ffn);
        let t_ple = Instant::now();
        // PLE per-layer injection (100% GPU-resident)
        if let (Some(ple_tok), Some(pgate), Some(pproj), Some(ppn)) = (
            &ple_per_layer,
            &layer.ple_inp_gate,
            &layer.ple_proj,
            &layer.ple_post_norm,
        ) {
            let pdim = g4.ple_dim;
            let tot_p = cfg.n_layers * pdim;
            if cur_batch == 1
                && let WeightMatrix::Q4_0SoA {
                    qs,
                    scales,
                    rows,
                    cols,
                    scales_per_row_u32,
                } = pgate
                && *rows == pdim
                && *cols == h
            {
                gemv::gemv_q4_0_soa_ple_gate_mul_b1(
                    dev,
                    qs,
                    scales,
                    &scratch.residual,
                    ple_tok,
                    &scratch.up,
                    pdim,
                    h,
                    *scales_per_row_u32,
                    cur_tok_offset * tot_p + l_idx * pdim,
                );
            } else {
                pgate.linear(
                    dev,
                    &scratch.residual,
                    &scratch.gate,
                    &scratch.partial_scratch,
                    cur_batch,
                );
                activation::ple_gate_mul(
                    dev,
                    ple_tok,
                    &scratch.gate,
                    &scratch.up,
                    cur_batch,
                    tot_p,
                    cur_tok_offset,
                    l_idx * pdim,
                    pdim,
                );
            }
            pproj.linear(
                dev,
                &scratch.up,
                &scratch.x,
                &scratch.partial_scratch,
                cur_batch,
            );
            (pre_normed_ready, pre_q8_1_ready) = apply_post_norm_and_chain_next(
                dev,
                &scratch.x,
                ppn,
                &scratch.residual,
                &scratch.normed,
                &scratch.x_q8_qs,
                &scratch.x_q8_scales,
                next_pre_w,
                chain_q8_1,
                cur_batch,
                h,
                eps,
                layer.out_scale,
            );
        }

        let ple_ms = mark(t_ple);
        let layer_active_bytes = gemma4_layer_active_bytes(layer, cfg.n_experts_used);
        let layer_kind = if !layer.has_kv_write {
            "gemma4-shared-kv"
        } else if layer.is_swa {
            "gemma4-swa"
        } else {
            "gemma4-global"
        };
        if let Some(sc) = scoped.as_mut() {
            sc.profile.active_bytes += layer_active_bytes;
            if sync_prof {
                let total_ms = layer_t0.elapsed().as_secs_f64() * 1000.0;
                sc.profile.layers.push(LayerOpBreakdown {
                    layer_idx: l_idx,
                    layer_kind: layer_kind.to_owned(),
                    total_ms,
                    attn_norm_qkv_ms: qkv_ms,
                    rope_kv_ms,
                    indexer_ms: 0.0,
                    attn_ms,
                    o_proj_ms,
                    ffn_norm_ms: 0.0,
                    ffn_or_moe_ms: ffn_ms,
                    comm_ms: 0.0,
                    other_ms: ple_ms,
                    kernel_launches: dev.launch_count().saturating_sub(layer_launches_before),
                    active_bytes: layer_active_bytes,
                });
            }
            if capture_hidden {
                let full = dev.read_f32(&scratch.residual)?;
                let start = (cur_batch - 1) * h;
                sc.layer_hidden
                    .push((l_idx, full[start..start + h].to_vec()));
            }
        }
        if batch > 1
            && !sync_prof
            && dev
                .profile
                .periodic_batch_sync_stride()
                .is_some_and(|n| (l_idx + 1).is_multiple_of(n))
        {
            let _ = dev.sync();
        }
    }

    if let Some(d) = pp_dist
        && pp_rank + 1 < pp_ws
    {
        let res_buf = scratch.residual.clone();
        dist_pp_send_residual(
            dev,
            &*d.comm,
            pp_rank + 1,
            PP_TAG_GEMMA4,
            &res_buf,
            scratch,
            cur_batch * h,
        )?;
        if batched_decode.is_none() {
            seq.seq_len = cur_start_pos + cur_batch;
        }
        if let Some(sc) = scoped.as_mut() {
            if sync_prof {
                let _ = dev.sync();
            }
            sc.profile.total_ms = t_total.elapsed().as_secs_f64() * 1000.0;
            sc.profile.total_kernel_launches = dev.launch_count().saturating_sub(launches_start);
        }
        return Ok(());
    }

    // Extract last `verify_k` token rows, output_norm, lm_head, softcap
    if run_lm_head {
        let t_lm = Instant::now();
        if verify_k == 1 {
            let mut lm_fwht_q8_1_ready = false;
            if cur_batch == 1 {
                if !pre_normed_ready && !pre_q8_1_ready {
                    lm_fwht_q8_1_ready = rms_norm_or_fwht_q8_1_blocksum(
                        dev,
                        scratch,
                        &scratch.residual,
                        output_norm,
                        1,
                        h,
                        eps,
                        output_head.supports_fwht_q8_1_dp4a(dev),
                    );
                }
            } else {
                copy_slice(
                    dev,
                    &scratch.residual,
                    &scratch.x,
                    (cur_batch - 1) * h,
                    0,
                    h,
                );
                lm_fwht_q8_1_ready = rms_norm_or_fwht_q8_1_blocksum(
                    dev,
                    scratch,
                    &scratch.x,
                    output_norm,
                    1,
                    h,
                    eps,
                    output_head.supports_fwht_q8_1_dp4a(dev),
                );
            }
            if !(cur_batch == 1
                && ((lm_fwht_q8_1_ready
                    && output_head.linear_prequantized_fwht_q8_1_blocksum(
                        dev,
                        &scratch.x_q8_qs,
                        &scratch.x_q8_scales,
                        &scratch.x_q8_sums,
                        &scratch.logits,
                    ))
                    || (pre_q8_1_ready
                        && output_head.linear_prequantized_q8_1(
                            dev,
                            &scratch.x_q8_qs,
                            &scratch.x_q8_scales,
                            &scratch.logits,
                        ))))
            {
                output_head.linear_with_q8_1_blocksum(
                    dev,
                    &scratch.normed,
                    &scratch.logits,
                    &scratch.partial_scratch,
                    &scratch.x_q8_qs,
                    &scratch.x_q8_scales,
                    &scratch.x_q8_sums,
                    1,
                );
            }
            if cfg.frontier.final_logit_softcap > 0.0 {
                activation::softcap_tanh(
                    dev,
                    &scratch.logits,
                    local_vocab,
                    cfg.frontier.final_logit_softcap,
                );
            }
        } else {
            if cur_batch == verify_k {
                norm::rms_norm(
                    dev,
                    &scratch.residual,
                    output_norm,
                    &scratch.normed,
                    verify_k,
                    h,
                    eps,
                );
            } else {
                copy_slice(
                    dev,
                    &scratch.residual,
                    &scratch.x,
                    (cur_batch - verify_k) * h,
                    0,
                    verify_k * h,
                );
                norm::rms_norm(
                    dev,
                    &scratch.x,
                    output_norm,
                    &scratch.normed,
                    verify_k,
                    h,
                    eps,
                );
            }
            scratch.ensure_verify_logits(dev, verify_k, local_vocab);
            output_head.linear_with_q8_1(
                dev,
                &scratch.normed,
                &scratch.verify_logits,
                &scratch.partial_scratch,
                &scratch.x_q8_qs,
                &scratch.x_q8_scales,
                &scratch.x_q8_sums,
                verify_k,
            );
            if cfg.frontier.final_logit_softcap > 0.0 {
                activation::softcap_tanh(
                    dev,
                    &scratch.verify_logits,
                    verify_k * local_vocab,
                    cfg.frontier.final_logit_softcap,
                );
            }
        }
        if let Some(sc) = scoped.as_mut() {
            sc.profile.active_bytes += output_head.gpu_bytes();
            if sync_prof {
                let _ = dev.sync();
                sc.profile.lm_head_ms = t_lm.elapsed().as_secs_f64() * 1000.0;
            }
        }
    }

    if let Some(sc) = scoped.as_mut() {
        if sync_prof {
            let _ = dev.sync();
        }
        sc.profile.total_ms = t_total.elapsed().as_secs_f64() * 1000.0;
        sc.profile.total_kernel_launches = dev.launch_count().saturating_sub(launches_start);
    }

    if batched_decode.is_none() {
        seq.seq_len = start_pos + batch;
        seq.token_history.extend_from_slice(tokens);
    }
    Ok(())
}
