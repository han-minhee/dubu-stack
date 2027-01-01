use super::*;

use crate::models::arch::copy_slice;
use crate::models::config::ModelConfig;
use crate::models::lora::{LoraExecMode, LoraRuntimeContext};
use crate::models::scratch::{ExecutionScratch, WeightMatrix};
use dubu_kernels::kernels::{Device, GpuBuffer, activation, attention, indexer, norm, quant, rope};
use dubu_kv::kv::{PagedKvCache, SequenceKv};

#[derive(Clone, Copy)]
pub(super) struct BatchedSeqs<'a> {
    pub(super) block_tables: &'a GpuBuffer,
    pub(super) positions: &'a GpuBuffer,
    pub(super) seq_lens: &'a GpuBuffer,
    pub(super) max_blocks: usize,
}

#[allow(clippy::too_many_arguments)]
pub(super) fn gpu_run_qsa_layer_into_scratch(
    dev: &Device,
    cfg: &ModelConfig,
    qsa: &Qwen4AttnWeights,
    layer_idx: usize,
    batch: usize,
    kv: &mut PagedKvCache,
    seqs: &mut [&mut SequenceKv],
    start_pos: usize,
    batched: Option<BatchedSeqs<'_>>,
    device_pos: Option<(&GpuBuffer, &GpuBuffer)>,
    cur_already_q8_1: bool,
    cur_fwht_q8_1_ready: bool,
    cur_f32_fwht_ready: bool,
    scratch: &mut ExecutionScratch,
    lora: Option<LoraRuntimeContext<'_>>,
    draft_mode: bool,
    npu: Option<&dubu_npu::npu::NpuSession>,
    scoped: Option<&mut crate::models::scope::ScopedRunControl<'_>>,
) {
    let Qwen4AttnWeights::Qsa {
        wq,
        wk,
        wv,
        wo,
        q_norm,
        k_norm,
        index_q_proj,
        index_k_proj,
        index_q_norm,
        index_k_norm,
    } = qsa
    else {
        return;
    };
    let nh = cfg.n_heads;
    let nkv = cfg.n_kv_heads;
    let hd = cfg.head_dim;
    let qdim = nh * hd;
    let kvdim = nkv * hd;
    let total_len = start_pos + batch;
    let q4 = &cfg.frontier.qwen4;
    let eps = cfg.rms_norm_eps;
    let rot_dim = cfg.frontier.rope_dim.min(hd);
    let neox = cfg.rope_neox;
    let kv_q8 = kv.config.dtype.is_q8();

    let h = cfg.hidden_size;
    let npu_prefill = npu
        .filter(|n| batch > 1 && batch >= n.config.effective_prefill_min_batch() && lora.is_none());
    let reuse_q8 =
        cur_already_q8_1 || ((1..=4).contains(&batch) && dev.supports_f16 && wq.can_gemv_q8_0_b1());
    if batch == 1
        && wq.supports_fwht_q8_1_dp4a(dev)
        && wk.supports_fwht_q8_1_dp4a(dev)
        && wv.supports_fwht_q8_1_dp4a(dev)
        && h.is_multiple_of(32)
        && scratch.mm_moe_tile_meta.len >= (h / 4).next_multiple_of(4)
        && scratch.q4_moe_grouped_out.len >= h / 32
        && scratch.x_q8_sums.len >= h / 32
    {
        if !cur_fwht_q8_1_ready {
            quant::fwht_rows_block32_q8_1_blocksum(
                dev,
                &scratch.q4_cur,
                &scratch.mm_moe_tile_meta,
                &scratch.q4_moe_grouped_out,
                &scratch.x_q8_sums,
                h,
            );
        }
        for (mat, dst) in [(wq, &scratch.gate), (wk, &scratch.k), (wv, &scratch.v)] {
            if !(draft_mode
                && mat.linear_prequantized_fwht_q8_1_draft(
                    dev,
                    &scratch.mm_moe_tile_meta,
                    &scratch.q4_moe_grouped_out,
                    dst,
                ))
            {
                qwen4_linear_prequantized_fwht_q8_1_blocksum(
                    mat,
                    dev,
                    &scratch.mm_moe_tile_meta,
                    &scratch.q4_moe_grouped_out,
                    &scratch.x_q8_sums,
                    dst,
                );
            }
        }
    } else if let Some(n) = npu_prefill
        && !cur_fwht_q8_1_ready
        && (crate::models::npu_bridge::will_dispatch_weight_npu(Some(n), wq, batch)
            || crate::models::npu_bridge::will_dispatch_pair_npu(Some(n), wv, batch))
    {
        wq.linear_maybe_npu(
            dev,
            Some(n),
            &scratch.q4_cur,
            &scratch.gate,
            &scratch.partial_scratch,
            batch,
        );
        crate::models::npu_bridge::linear_pair_gpu_npu(
            dev,
            Some(n),
            wk,
            wv,
            &scratch.q4_cur,
            &scratch.k,
            &scratch.v,
            &scratch.partial_scratch,
            batch,
            false,
        );
    } else if batch >= 2
        && matches!(wq, WeightMatrix::UProg24 { .. })
        && matches!(wk, WeightMatrix::UProg24 { .. })
        && matches!(wv, WeightMatrix::UProg24 { .. })
        && dev.supports_native_dp4a
        && !dev.supports_cmma_f16_f32
        && dev.supports_f16
        && dev.plane_size_min >= 16
        && h.is_multiple_of(32)
        && scratch.q4_cur.len.is_multiple_of(4)
        && scratch.x_q8_qs_alt.len >= (batch * h / 4).next_multiple_of(4)
        && scratch.x_q8_scales_alt.len >= batch * h / 32
    {
        quant::fwht_rows_block32_q8_1(
            dev,
            &scratch.q4_cur,
            &scratch.x_q8_qs_alt,
            &scratch.x_q8_scales_alt,
            batch * h,
        );
        wq.linear_prequantized_fwht_q8_1_batch(
            dev,
            &scratch.x_q8_qs_alt,
            &scratch.x_q8_scales_alt,
            &scratch.gate,
            batch,
        );
        wk.linear_prequantized_fwht_q8_1_batch(
            dev,
            &scratch.x_q8_qs_alt,
            &scratch.x_q8_scales_alt,
            &scratch.k,
            batch,
        );
        wv.linear_prequantized_fwht_q8_1_batch(
            dev,
            &scratch.x_q8_qs_alt,
            &scratch.x_q8_scales_alt,
            &scratch.v,
            batch,
        );
    } else if wq.expects_fwht_input()
        && wk.expects_fwht_input()
        && wv.expects_fwht_input()
        && h.is_multiple_of(32)
        && (cur_f32_fwht_ready || scratch.partial_scratch.len >= batch * h)
    {
        let x_rot = if cur_f32_fwht_ready && scratch.q4_hc_gate.len >= batch * h {
            &scratch.q4_hc_gate
        } else {
            quant::fwht_rows_block32(dev, &scratch.q4_cur, &scratch.partial_scratch, batch * h);
            &scratch.partial_scratch
        };
        wq.linear_pre_fwht(dev, x_rot, &scratch.gate, &scratch.partial_scratch, batch);
        wk.linear_pre_fwht(dev, x_rot, &scratch.k, &scratch.partial_scratch, batch);
        wv.linear_pre_fwht(dev, x_rot, &scratch.v, &scratch.partial_scratch, batch);
    } else {
        // Keep plain non-FWHT Q8_1 inputs in `x_q8_{qs,scales,sums}` and FWHT Q8_1 inputs in
        // `x_q8_{qs,scales,sums}_alt` whenever scratch alt buffers fit, so mixed-dtype layers
        // (e.g. FWHT `U_PROG45` `wq` paired with plain `Q8_0` `wk`/`wv`) never overwrite the
        // prequantized plain Q8_1 activation produced by HC collapse.
        let can_alt_fwht = scratch.x_q8_qs_alt.len >= (batch * h / 4).next_multiple_of(4)
            && scratch.x_q8_scales_alt.len >= batch * h / 32
            && scratch.x_q8_sums_alt.len >= batch * h / 32;
        let wq_fwht = wq.expects_fwht_input();
        let mut fwht_alt_ready = false;
        let mut plain_ready = cur_already_q8_1;

        if cur_already_q8_1 && batch == 1 && dev.supports_f16 && wq.can_gemv_q8_0_b1() {
            wq.linear_prequantized_q8_1(dev, &scratch.x_q8_qs, &scratch.x_q8_scales, &scratch.gate);
        } else if cur_already_q8_1 && !wq_fwht {
            wq.linear_with_q8_1_reuse_x(
                dev,
                &scratch.q4_cur,
                &scratch.gate,
                &scratch.partial_scratch,
                &scratch.x_q8_qs,
                &scratch.x_q8_scales,
                &scratch.x_q8_sums,
                batch,
            );
        } else if wq_fwht && can_alt_fwht {
            wq.linear_with_q8_1_blocksum(
                dev,
                &scratch.q4_cur,
                &scratch.gate,
                &scratch.partial_scratch,
                &scratch.x_q8_qs_alt,
                &scratch.x_q8_scales_alt,
                &scratch.x_q8_sums_alt,
                batch,
            );
            fwht_alt_ready = true;
        } else {
            wq.linear_with_q8_1_blocksum(
                dev,
                &scratch.q4_cur,
                &scratch.gate,
                &scratch.partial_scratch,
                &scratch.x_q8_qs,
                &scratch.x_q8_scales,
                &scratch.x_q8_sums,
                batch,
            );
            plain_ready = !wq_fwht;
        }

        for (w_mat, out_buf) in [(wk, &scratch.k), (wv, &scratch.v)] {
            let mat_fwht = w_mat.expects_fwht_input();
            if !mat_fwht
                && plain_ready
                && reuse_q8
                && batch == 1
                && dev.supports_f16
                && w_mat.can_gemv_q8_0_b1()
            {
                w_mat.linear_prequantized_q8_1(
                    dev,
                    &scratch.x_q8_qs,
                    &scratch.x_q8_scales,
                    out_buf,
                );
            } else if mat_fwht && fwht_alt_ready && can_alt_fwht {
                w_mat.linear_with_q8_1_reuse_x_blocksum(
                    dev,
                    &scratch.q4_cur,
                    out_buf,
                    &scratch.partial_scratch,
                    &scratch.x_q8_qs_alt,
                    &scratch.x_q8_scales_alt,
                    &scratch.x_q8_sums_alt,
                    batch,
                );
            } else if !mat_fwht && plain_ready && reuse_q8 {
                w_mat.linear_with_q8_1_reuse_x_blocksum(
                    dev,
                    &scratch.q4_cur,
                    out_buf,
                    &scratch.partial_scratch,
                    &scratch.x_q8_qs,
                    &scratch.x_q8_scales,
                    &scratch.x_q8_sums,
                    batch,
                );
            } else if mat_fwht && can_alt_fwht {
                w_mat.linear_with_q8_1_blocksum(
                    dev,
                    &scratch.q4_cur,
                    out_buf,
                    &scratch.partial_scratch,
                    &scratch.x_q8_qs_alt,
                    &scratch.x_q8_scales_alt,
                    &scratch.x_q8_sums_alt,
                    batch,
                );
                fwht_alt_ready = true;
            } else {
                w_mat.linear_with_q8_1_blocksum(
                    dev,
                    &scratch.q4_cur,
                    out_buf,
                    &scratch.partial_scratch,
                    &scratch.x_q8_qs,
                    &scratch.x_q8_scales,
                    &scratch.x_q8_sums,
                    batch,
                );
                plain_ready = !mat_fwht;
            }
        }
    }

    if let Some(LoraRuntimeContext::Single(adapter)) = lora
        && !adapter.exec_mode.is_merged()
        && matches!(
            adapter.exec_mode,
            LoraExecMode::PackedMultiTarget | LoraExecMode::Auto
        )
        && (adapter.exec_mode == LoraExecMode::PackedMultiTarget || batch > 4)
        && let Some(grp) = adapter.packed_qkv.get(&layer_idx)
    {
        grp.apply_3(
            dev,
            &scratch.q4_cur,
            &scratch.lora_h,
            &scratch.gate,
            &scratch.k,
            &scratch.v,
            batch,
            adapter.user_scale,
        );
    } else if lora.is_some() {
        apply_lora_2d(
            dev,
            lora,
            &format!("blk.{layer_idx}.attn_q.weight"),
            &scratch.q4_cur,
            &scratch.gate,
            &scratch.lora_h,
            batch,
            2 * qdim,
        );
        apply_lora_2d(
            dev,
            lora,
            &format!("blk.{layer_idx}.attn_k.weight"),
            &scratch.q4_cur,
            &scratch.k,
            &scratch.lora_h,
            batch,
            kvdim,
        );
        apply_lora_2d(
            dev,
            lora,
            &format!("blk.{layer_idx}.attn_v.weight"),
            &scratch.q4_cur,
            &scratch.v,
            &scratch.lora_h,
            batch,
            kvdim,
        );
    }

    let ratio = q4.compress_ratio_for_layer(layer_idx);
    let idx_dim = q4.qsa_indexer_dim;
    let n_idx_h = q4.qsa_indexer_heads;
    let n_top_pools = (q4.qsa_top_k / ratio).max(1);
    let scale = cfg.frontier.attn_scale.unwrap_or(1.0 / (hd as f32).sqrt());
    let use_sparse_single =
        (total_len / ratio) > n_top_pools && index_q_proj.is_some() && index_k_proj.is_some();
    let active_dev_pos = if batched.is_none()
        && batch == 1
        && !draft_mode
        && !use_sparse_single
        && (hd == 128 || hd == 256)
    {
        device_pos
    } else {
        None
    };

    // Fused split(Q_and_gate) + Q/K RMSNorm + NeoX RoPE + Paged KV Write
    if let Some(binfo) = batched {
        rope::fused_qwen4_qsa_qkv_norm_rope_kv_write_batched(
            dev,
            &scratch.gate,
            &scratch.k,
            &scratch.v,
            &scratch.q,
            &scratch.q4_q_gate,
            Some(q_norm),
            Some(k_norm),
            binfo.block_tables,
            binfo.positions,
            &kv.k_layers[layer_idx],
            &kv.v_layers[layer_idx],
            batch,
            binfo.max_blocks,
            nh,
            nkv,
            hd,
            rot_dim,
            kv.config.block_size,
            kv.config.row_stride_u32(),
            cfg.rope_theta,
            eps,
            neox,
            kv_q8,
        );
    } else if let Some((pos_buf, _)) = active_dev_pos {
        rope::fused_qwen4_qsa_qkv_norm_rope_kv_write_batched(
            dev,
            &scratch.gate,
            &scratch.k,
            &scratch.v,
            &scratch.q,
            &scratch.q4_q_gate,
            Some(q_norm),
            Some(k_norm),
            &seqs[0].gpu_table,
            pos_buf,
            &kv.k_layers[layer_idx],
            &kv.v_layers[layer_idx],
            1,
            seqs[0].gpu_table.len,
            nh,
            nkv,
            hd,
            rot_dim,
            kv.config.block_size,
            kv.config.row_stride_u32(),
            cfg.rope_theta,
            eps,
            neox,
            kv_q8,
        );
    } else {
        rope::fused_qwen4_qsa_qkv_norm_rope_kv_write(
            dev,
            &scratch.gate,
            &scratch.k,
            &scratch.v,
            &scratch.q,
            &scratch.q4_q_gate,
            Some(q_norm),
            Some(k_norm),
            &seqs[0].gpu_table,
            &kv.k_layers[layer_idx],
            &kv.v_layers[layer_idx],
            start_pos,
            batch,
            nh,
            nkv,
            hd,
            rot_dim,
            kv.config.block_size,
            kv.config.row_stride_u32(),
            cfg.rope_theta,
            eps,
            neox,
            kv_q8,
        );
    }

    // Maintain pooled indexer keys cleanly (even if dense path skips scoring).
    #[cfg_attr(not(all(feature = "hip", target_os = "linux")), allow(unused_mut))]
    let mut hip_qsa_splits: Option<usize> = None;

    if let Some(binfo) = batched {
        let any_sparse = index_q_proj.is_some()
            && index_k_proj.is_some()
            && seqs.iter().any(|s| ((s.seq_len + 1) / ratio) > n_top_pools);

        if let Some(ik_proj) = index_k_proj {
            ik_proj.linear_with_q8_1(
                dev,
                &scratch.q4_cur,
                &scratch.q4_idx_k,
                &scratch.partial_scratch,
                &scratch.x_q8_qs_alt,
                &scratch.x_q8_scales_alt,
                &scratch.x_q8_sums_alt,
                batch,
            );
            for (b, s) in seqs.iter_mut().enumerate() {
                let s_pos = s.seq_len;
                let s_tot = s_pos + 1;
                let needed_raw = s_tot * idx_dim;
                let init_cap = s_tot.max(4096).min(cfg.max_context_len.max(s_tot));
                let alloc_raw = init_cap.next_power_of_two() * idx_dim;
                if let Some(existing) = s.indexer_k_raw.get(&layer_idx) {
                    if existing.len < needed_raw {
                        let grown = dev.empty_f32(alloc_raw);
                        let copy_len = s_pos.saturating_mul(idx_dim).min(existing.len);
                        if copy_len > 0 {
                            copy_slice(dev, existing, &grown, 0, 0, copy_len);
                        }
                        s.indexer_k_raw.insert(layer_idx, grown);
                    }
                } else {
                    s.indexer_k_raw.insert(layer_idx, dev.empty_f32(alloc_raw));
                }
                let ik_raw = s.indexer_k_raw.get(&layer_idx).unwrap();
                copy_slice(
                    dev,
                    &scratch.q4_idx_k,
                    ik_raw,
                    b * idx_dim,
                    s_pos * idx_dim,
                    idx_dim,
                );

                let n_pools = s_tot / ratio;
                let needed_pools = (n_pools + 1) * idx_dim;
                let init_pool_cap = s_tot.max(4096).min(cfg.max_context_len.max(s_tot));
                let alloc_pools = (init_pool_cap.next_power_of_two() / ratio + 1) * idx_dim;
                let done = *s.indexer_k_pooled_blocks.get(&layer_idx).unwrap_or(&0);
                if let Some(existing) = s.indexer_k_pool.get(&layer_idx) {
                    if existing.len < needed_pools {
                        let grown = dev.empty_f32(alloc_pools);
                        let copy_len = done.saturating_mul(idx_dim).min(existing.len);
                        if copy_len > 0 {
                            copy_slice(dev, existing, &grown, 0, 0, copy_len);
                        }
                        s.indexer_k_pool.insert(layer_idx, grown);
                    }
                } else {
                    s.indexer_k_pool
                        .insert(layer_idx, dev.empty_f32(alloc_pools));
                }
                let ik_pool = s.indexer_k_pool.get(&layer_idx).unwrap();
                if n_pools > done {
                    let n_new = n_pools - done;
                    indexer::qsa_pool_norm_rope_keys(
                        dev,
                        ik_raw,
                        index_k_norm.as_ref(),
                        ik_pool,
                        done,
                        n_new,
                        ratio,
                        idx_dim,
                        rot_dim.min(idx_dim),
                        cfg.rope_theta,
                        eps,
                        neox,
                    );
                    s.indexer_k_pooled_blocks.insert(layer_idx, n_pools);
                }
            }
        }

        if !any_sparse {
            attention::flash_attention_decode_batched(
                dev,
                &scratch.q,
                binfo.block_tables,
                binfo.seq_lens,
                &kv.k_layers[layer_idx],
                &kv.v_layers[layer_idx],
                &scratch.attn_out,
                batch,
                binfo.max_blocks,
                nh,
                nkv,
                hd,
                kv.config.block_size,
                kv.config.row_stride_u32(),
                kv_q8,
                attention::AttnConfig {
                    scale,
                    window_size: 0,
                    sinks: None,
                },
            );
        } else {
            let iq_proj = index_q_proj.as_ref().unwrap();
            iq_proj.linear_with_q8_1(
                dev,
                &scratch.q4_cur,
                &scratch.q4_idx_q,
                &scratch.partial_scratch,
                &scratch.x_q8_qs_alt,
                &scratch.x_q8_scales_alt,
                &scratch.x_q8_sums_alt,
                batch,
            );
            if let Some(qnw) = index_q_norm {
                norm::rms_norm(
                    dev,
                    &scratch.q4_idx_q,
                    qnw,
                    &scratch.q4_idx_q,
                    batch * n_idx_h,
                    idx_dim,
                    eps,
                );
            }
            let iq_row = n_idx_h * idx_dim;
            let single_q = dev.empty_f32(qdim);
            let single_out = dev.empty_f32(qdim);
            let single_iq = dev.empty_f32(iq_row);
            for (b, s) in seqs.iter().enumerate() {
                let s_pos = s.seq_len;
                let s_tot = s_pos + 1;
                copy_slice(dev, &scratch.q, &single_q, b * qdim, 0, qdim);
                if (s_tot / ratio) > n_top_pools {
                    copy_slice(dev, &scratch.q4_idx_q, &single_iq, b * iq_row, 0, iq_row);
                    rope::rope_apply_inplace(
                        dev,
                        &single_iq,
                        s_pos,
                        1,
                        n_idx_h,
                        idx_dim,
                        rope::RopeConfig::standard(rot_dim.min(idx_dim), cfg.rope_theta, neox),
                    );
                    let n_pools = s_tot / ratio;
                    let max_sel = (n_top_pools * ratio + ratio).min(s_tot);
                    scratch.ensure_q4_qsa(dev, 1, n_pools.max(1), max_sel);
                    let ik_pool = s.indexer_k_pool.get(&layer_idx).unwrap();
                    if n_pools > 0 {
                        indexer::qsa_score_blocks(
                            dev,
                            &single_iq,
                            ik_pool,
                            &scratch.q4_qsa_scores,
                            1,
                            s_pos,
                            n_idx_h,
                            idx_dim,
                            n_pools,
                            ratio,
                        );
                    }
                    indexer::qsa_select_topk_blocks(
                        dev,
                        &scratch.q4_qsa_scores,
                        &scratch.q4_qsa_sel_pos,
                        &scratch.q4_qsa_sel_cnt,
                        1,
                        s_pos,
                        n_pools,
                        n_top_pools,
                        ratio,
                        max_sel,
                    );
                    attention::sparse_flash_attention_with_split(
                        dev,
                        &single_q,
                        &s.gpu_table,
                        &kv.k_layers[layer_idx],
                        &kv.v_layers[layer_idx],
                        &scratch.q4_qsa_sel_pos,
                        &scratch.q4_qsa_sel_cnt,
                        &single_out,
                        Some(&scratch.attn_split_out),
                        1,
                        nh,
                        nkv,
                        1,
                        hd,
                        kv.config.block_size,
                        kv.config.row_stride_u32(),
                        max_sel,
                        kv_q8,
                        attention::AttnConfig {
                            scale,
                            window_size: 0,
                            sinks: None,
                        },
                    );
                } else {
                    attention::flash_attention_ex_with_split(
                        dev,
                        &single_q,
                        &s.gpu_table,
                        &kv.k_layers[layer_idx],
                        &kv.v_layers[layer_idx],
                        &single_out,
                        Some(&scratch.attn_split_out),
                        s_pos,
                        1,
                        nh,
                        nkv,
                        hd,
                        kv.config.block_size,
                        kv.config.row_stride_u32(),
                        kv_q8,
                        attention::AttnConfig {
                            scale,
                            window_size: 0,
                            sinks: None,
                        },
                    );
                }
                copy_slice(dev, &single_out, &scratch.attn_out, 0, b * qdim, qdim);
            }
        }
    } else {
        let seq = &mut seqs[0];
        let use_sparse_mask =
            (total_len / ratio) > n_top_pools && index_q_proj.is_some() && index_k_proj.is_some();

        if let Some(ik_proj) = index_k_proj {
            if batch == 1
                && cur_fwht_q8_1_ready
                && ik_proj.supports_fwht_q8_1_dp4a(dev)
                && scratch.mm_moe_tile_meta.len >= (h / 4).next_multiple_of(4)
                && scratch.q4_moe_grouped_out.len >= h / 32
                && scratch.x_q8_sums.len >= h / 32
            {
                qwen4_linear_prequantized_fwht_q8_1_blocksum(
                    ik_proj,
                    dev,
                    &scratch.mm_moe_tile_meta,
                    &scratch.q4_moe_grouped_out,
                    &scratch.x_q8_sums,
                    &scratch.q4_idx_k,
                );
            } else if reuse_q8
                && batch == 1
                && dev.supports_f16
                && ik_proj.can_gemv_q8_0_b1()
                && !ik_proj.expects_fwht_input()
            {
                ik_proj.linear_prequantized_q8_1(
                    dev,
                    &scratch.x_q8_qs,
                    &scratch.x_q8_scales,
                    &scratch.q4_idx_k,
                );
            } else if cur_f32_fwht_ready
                && ik_proj.expects_fwht_input()
                && scratch.q4_hc_gate.len >= batch * h
            {
                ik_proj.linear_pre_fwht(
                    dev,
                    &scratch.q4_hc_gate,
                    &scratch.q4_idx_k,
                    &scratch.partial_scratch,
                    batch,
                );
            } else {
                ik_proj.linear_with_q8_1(
                    dev,
                    &scratch.q4_cur,
                    &scratch.q4_idx_k,
                    &scratch.partial_scratch,
                    &scratch.x_q8_qs_alt,
                    &scratch.x_q8_scales_alt,
                    &scratch.x_q8_sums_alt,
                    batch,
                );
            }

            #[cfg(all(feature = "hip", target_os = "linux"))]
            let did_gpu_idx = if let Some((pos_buf, _)) = active_dev_pos
                && let (Some(ik_raw), Some(ik_pool)) = (
                    seq.indexer_k_raw.get(&layer_idx),
                    seq.indexer_k_pool.get(&layer_idx),
                ) {
                dubu_kernels::kernels::hiprtc::try_qsa_indexer_k_store_and_pool_b1_w32(
                    dev,
                    &scratch.q4_idx_k,
                    index_k_norm.as_ref(),
                    pos_buf,
                    ik_raw,
                    ik_pool,
                    idx_dim,
                    ratio,
                    rot_dim.min(idx_dim),
                    cfg.rope_theta,
                    eps,
                    neox,
                )
            } else {
                false
            };
            #[cfg(not(all(feature = "hip", target_os = "linux")))]
            let did_gpu_idx = false;

            if !did_gpu_idx {
                let needed_raw = total_len * idx_dim;
                let init_cap = total_len.max(4096).min(cfg.max_context_len.max(total_len));
                let alloc_raw = init_cap.next_power_of_two() * idx_dim;
                if let Some(existing) = seq.indexer_k_raw.get(&layer_idx) {
                    if existing.len < needed_raw {
                        let grown = dev.empty_f32(alloc_raw);
                        let copy_len = start_pos.saturating_mul(idx_dim).min(existing.len);
                        if copy_len > 0 {
                            copy_slice(dev, existing, &grown, 0, 0, copy_len);
                        }
                        seq.indexer_k_raw.insert(layer_idx, grown);
                    }
                } else {
                    seq.indexer_k_raw
                        .insert(layer_idx, dev.empty_f32(alloc_raw));
                }
                let ik_raw = seq.indexer_k_raw.get(&layer_idx).unwrap();
                copy_slice(
                    dev,
                    &scratch.q4_idx_k,
                    ik_raw,
                    0,
                    start_pos * idx_dim,
                    batch * idx_dim,
                );

                let n_pools = total_len / ratio;
                let needed_pools = (n_pools + 1) * idx_dim;
                let init_pool_cap = total_len.max(4096).min(cfg.max_context_len.max(total_len));
                let alloc_pools = (init_pool_cap.next_power_of_two() / ratio + 1) * idx_dim;
                let done = *seq.indexer_k_pooled_blocks.get(&layer_idx).unwrap_or(&0);
                if let Some(existing) = seq.indexer_k_pool.get(&layer_idx) {
                    if existing.len < needed_pools {
                        let grown = dev.empty_f32(alloc_pools);
                        let copy_len = done.saturating_mul(idx_dim).min(existing.len);
                        if copy_len > 0 {
                            copy_slice(dev, existing, &grown, 0, 0, copy_len);
                        }
                        seq.indexer_k_pool.insert(layer_idx, grown);
                    }
                } else {
                    seq.indexer_k_pool
                        .insert(layer_idx, dev.empty_f32(alloc_pools));
                }
                let ik_pool = seq.indexer_k_pool.get(&layer_idx).unwrap();
                if n_pools > done {
                    let n_new = n_pools - done;
                    indexer::qsa_pool_norm_rope_keys(
                        dev,
                        ik_raw,
                        index_k_norm.as_ref(),
                        ik_pool,
                        done,
                        n_new,
                        ratio,
                        idx_dim,
                        rot_dim.min(idx_dim),
                        cfg.rope_theta,
                        eps,
                        neox,
                    );
                    seq.indexer_k_pooled_blocks.insert(layer_idx, n_pools);
                }
            }
        }

        if use_sparse_mask {
            let iq_proj = index_q_proj.as_ref().unwrap();
            if reuse_q8 && batch == 1 && dev.supports_f16 && iq_proj.can_gemv_q8_0_b1() {
                iq_proj.linear_prequantized_q8_1(
                    dev,
                    &scratch.x_q8_qs,
                    &scratch.x_q8_scales,
                    &scratch.q4_idx_q,
                );
            } else if cur_f32_fwht_ready
                && iq_proj.expects_fwht_input()
                && scratch.q4_hc_gate.len >= batch * h
            {
                iq_proj.linear_pre_fwht(
                    dev,
                    &scratch.q4_hc_gate,
                    &scratch.q4_idx_q,
                    &scratch.partial_scratch,
                    batch,
                );
            } else if reuse_q8 && !iq_proj.expects_fwht_input() {
                iq_proj.linear_with_q8_1_reuse_x(
                    dev,
                    &scratch.q4_cur,
                    &scratch.q4_idx_q,
                    &scratch.partial_scratch,
                    &scratch.x_q8_qs,
                    &scratch.x_q8_scales,
                    &scratch.x_q8_sums,
                    batch,
                );
            } else {
                iq_proj.linear_with_q8_1(
                    dev,
                    &scratch.q4_cur,
                    &scratch.q4_idx_q,
                    &scratch.partial_scratch,
                    &scratch.x_q8_qs_alt,
                    &scratch.x_q8_scales_alt,
                    &scratch.x_q8_sums_alt,
                    batch,
                );
            }
            if let Some(qnw) = index_q_norm {
                norm::rms_norm(
                    dev,
                    &scratch.q4_idx_q,
                    qnw,
                    &scratch.q4_idx_q,
                    batch * n_idx_h,
                    idx_dim,
                    eps,
                );
            }
            rope::rope_apply_inplace(
                dev,
                &scratch.q4_idx_q,
                start_pos,
                batch,
                n_idx_h,
                idx_dim,
                rope::RopeConfig::standard(rot_dim.min(idx_dim), cfg.rope_theta, neox),
            );

            let n_pools = total_len / ratio;
            let max_sel = (n_top_pools * ratio + ratio).min(total_len);
            scratch.ensure_q4_qsa(dev, batch, n_pools.max(1), max_sel);
            let ik_pool = seq.indexer_k_pool.get(&layer_idx).unwrap();
            if n_pools > 0 {
                indexer::qsa_score_blocks(
                    dev,
                    &scratch.q4_idx_q,
                    ik_pool,
                    &scratch.q4_qsa_scores,
                    batch,
                    start_pos,
                    n_idx_h,
                    idx_dim,
                    n_pools,
                    ratio,
                );
            }
            indexer::qsa_select_topk_blocks(
                dev,
                &scratch.q4_qsa_scores,
                &scratch.q4_qsa_sel_pos,
                &scratch.q4_qsa_sel_cnt,
                batch,
                start_pos,
                n_pools,
                n_top_pools,
                ratio,
                max_sel,
            );
            attention::sparse_flash_attention_with_split(
                dev,
                &scratch.q,
                &seq.gpu_table,
                &kv.k_layers[layer_idx],
                &kv.v_layers[layer_idx],
                &scratch.q4_qsa_sel_pos,
                &scratch.q4_qsa_sel_cnt,
                &scratch.attn_out,
                Some(&scratch.attn_split_out),
                batch,
                nh,
                nkv,
                1,
                hd,
                kv.config.block_size,
                kv.config.row_stride_u32(),
                max_sel,
                kv_q8,
                attention::AttnConfig {
                    scale,
                    window_size: 0,
                    sinks: None,
                },
            );
        } else {
            #[cfg(all(feature = "hip", target_os = "linux"))]
            if let Some((_, seq_len_buf)) = active_dev_pos {
                let max_splits = scratch.attn_split_out.len / (nh * (hd + 2)).max(1);
                let n_splits = (if nkv <= 2 { 20usize } else { 16usize })
                    .min(max_splits)
                    .max(1);
                if dubu_kernels::kernels::hiprtc::try_qsa_flash_attn_q8_splitk_gpu_pos_b1_w32(
                    dev,
                    &scratch.q,
                    &seq.gpu_table,
                    seq_len_buf,
                    &kv.k_layers[layer_idx],
                    &kv.v_layers[layer_idx],
                    &scratch.attn_split_out,
                    nh,
                    nkv,
                    hd,
                    kv.config.block_size,
                    kv.config.row_stride_u32(),
                    n_splits,
                    kv_q8,
                    scale,
                ) {
                    hip_qsa_splits = Some(n_splits);
                }
            }
            if hip_qsa_splits.is_none() {
                attention::flash_attention_ex_with_split(
                    dev,
                    &scratch.q,
                    &seq.gpu_table,
                    &kv.k_layers[layer_idx],
                    &kv.v_layers[layer_idx],
                    &scratch.attn_out,
                    Some(&scratch.attn_split_out),
                    start_pos,
                    batch,
                    nh,
                    nkv,
                    hd,
                    kv.config.block_size,
                    kv.config.row_stride_u32(),
                    kv_q8,
                    attention::AttnConfig {
                        scale,
                        window_size: 0,
                        sinks: None,
                    },
                );
            }
        }
    }

    let capture_io = scoped.as_ref().is_some_and(|s| s.opts.capture_module_io);
    let wo_name =
        (lora.is_some() || capture_io).then(|| format!("blk.{layer_idx}.attn_output.weight"));
    let has_wo_lora = wo_name.as_deref().is_some_and(|n| has_lora_target(lora, n));
    let q_f32_opt = if has_wo_lora || capture_io {
        Some(&scratch.q)
    } else {
        None
    };

    #[cfg(all(feature = "hip", target_os = "linux"))]
    let handled_hip_qsa_wo = if let Some(n_splits) = hip_qsa_splits {
        if !has_wo_lora
            && !capture_io
            && !draft_mode
            && qdim.is_multiple_of(32)
            && wo.supports_fwht_q8_1_dp4a(dev)
            && scratch.x_q8_qs_alt.len >= (qdim / 4).next_multiple_of(4)
            && scratch.x_q8_scales_alt.len >= qdim / 32
            && scratch.x_q8_sums_alt.len >= qdim / 32
            && dubu_kernels::kernels::hiprtc::try_qsa_flash_attn_split_reduce_sigmoid_fwht_q8_1_b1_w32(
                dev,
                &scratch.attn_split_out,
                &scratch.q4_q_gate,
                None,
                Some((
                    &scratch.x_q8_qs_alt,
                    &scratch.x_q8_scales_alt,
                    Some(&scratch.x_q8_sums_alt),
                )),
                nh,
                hd,
                n_splits,
                true,
            )
        {
            qwen4_linear_prequantized_fwht_q8_1_blocksum(
                wo,
                dev,
                &scratch.x_q8_qs_alt,
                &scratch.x_q8_scales_alt,
                &scratch.x_q8_sums_alt,
                &scratch.q4_block_out,
            );
            true
        } else if !has_wo_lora
            && !capture_io
            && dev.supports_f16
            && wo.can_gemv_q8_0_b1()
            && qdim.is_multiple_of(32)
            && dubu_kernels::kernels::hiprtc::try_qsa_flash_attn_split_reduce_sigmoid_fwht_q8_1_b1_w32(
                dev,
                &scratch.attn_split_out,
                &scratch.q4_q_gate,
                None,
                Some((&scratch.x_q8_qs_alt, &scratch.x_q8_scales_alt, None)),
                nh,
                hd,
                n_splits,
                false,
            )
        {
            wo.linear_prequantized_q8_1(
                dev,
                &scratch.x_q8_qs_alt,
                &scratch.x_q8_scales_alt,
                &scratch.q4_block_out,
            );
            true
        } else if dubu_kernels::kernels::hiprtc::try_qsa_flash_attn_split_reduce_sigmoid_fwht_q8_1_b1_w32(
            dev,
            &scratch.attn_split_out,
            &scratch.q4_q_gate,
            Some(&scratch.q),
            None,
            nh,
            hd,
            n_splits,
            false,
        ) {
            wo.linear_with_q8_1_blocksum(
                dev,
                &scratch.q,
                &scratch.q4_block_out,
                &scratch.partial_scratch,
                &scratch.x_q8_qs_alt,
                &scratch.x_q8_scales_alt,
                &scratch.x_q8_sums_alt,
                1,
            );
            true
        } else {
            false
        }
    } else {
        false
    };
    #[cfg(not(all(feature = "hip", target_os = "linux")))]
    let handled_hip_qsa_wo = {
        let _ = hip_qsa_splits;
        false
    };

    if handled_hip_qsa_wo {
        // Already reduced split-KV, applied sigmoid gate, and projected wo.
    } else if batch == 1 && dev.supports_f16 && wo.can_gemv_q8_0_b1() && qdim.is_multiple_of(32) {
        activation::sigmoid_mul_q8_1(
            dev,
            &scratch.attn_out,
            &scratch.q4_q_gate,
            q_f32_opt,
            &scratch.x_q8_qs_alt,
            &scratch.x_q8_scales_alt,
            1,
            qdim,
        );
        wo.linear_prequantized_q8_1(
            dev,
            &scratch.x_q8_qs_alt,
            &scratch.x_q8_scales_alt,
            &scratch.q4_block_out,
        );
    } else if batch > dev.profile.dense_gemv_max_batch.min(8)
        && dev.auto_prefers_cmma_i8()
        && qdim.is_multiple_of(32)
        && matches!(wo, WeightMatrix::Q8_0SoA { .. })
    {
        activation::sigmoid_mul_q8_1(
            dev,
            &scratch.attn_out,
            &scratch.q4_q_gate,
            q_f32_opt,
            &scratch.x_q8_qs_alt,
            &scratch.x_q8_scales_alt,
            batch,
            qdim,
        );
        wo.linear_with_q8_1_reuse_x(
            dev,
            &scratch.q,
            &scratch.q4_block_out,
            &scratch.partial_scratch,
            &scratch.x_q8_qs_alt,
            &scratch.x_q8_scales_alt,
            &scratch.x_q8_sums_alt,
            batch,
        );
    } else if batch == 1
        && draft_mode
        && matches!(wo, WeightMatrix::UProg24 { .. })
        && dev.supports_native_dp4a
        && dev.supports_f16
        && dev.plane_size_min >= 16
        && qdim.is_multiple_of(32)
        && scratch.x_q8_qs_alt.len >= (qdim / 4).next_multiple_of(4)
        && scratch.x_q8_scales_alt.len >= qdim / 32
    {
        activation::sigmoid_mul(dev, &scratch.attn_out, &scratch.q4_q_gate, &scratch.q, qdim);
        quant::fwht_rows_block32_q8_1(
            dev,
            &scratch.q,
            &scratch.x_q8_qs_alt,
            &scratch.x_q8_scales_alt,
            qdim,
        );
        wo.linear_prequantized_fwht_q8_1_draft(
            dev,
            &scratch.x_q8_qs_alt,
            &scratch.x_q8_scales_alt,
            &scratch.q4_block_out,
        );
    } else {
        activation::sigmoid_mul(
            dev,
            &scratch.attn_out,
            &scratch.q4_q_gate,
            &scratch.q,
            batch * qdim,
        );
        if !(!has_wo_lora
            && npu_prefill.is_some_and(|n| {
                crate::models::npu_bridge::try_linear_m_split_gpu_npu(
                    dev,
                    Some(n),
                    wo,
                    &scratch.q,
                    &scratch.q4_block_out,
                    &scratch.partial_scratch,
                    batch,
                    false,
                ) || crate::models::npu_bridge::try_linear_npu(
                    dev,
                    n,
                    wo,
                    &scratch.q,
                    &scratch.q4_block_out,
                    batch,
                    false,
                )
            }))
        {
            wo.linear_with_q8_1_blocksum(
                dev,
                &scratch.q,
                &scratch.q4_block_out,
                &scratch.partial_scratch,
                &scratch.x_q8_qs_alt,
                &scratch.x_q8_scales_alt,
                &scratch.x_q8_sums_alt,
                batch,
            );
        }
    }
    if has_wo_lora {
        apply_lora_2d(
            dev,
            lora,
            wo_name.as_deref().unwrap(),
            &scratch.q,
            &scratch.q4_block_out,
            &scratch.lora_h,
            batch,
            h,
        );
    }
    if let Some(sc) = scoped
        && capture_io
    {
        let _ = sc.record_last_row_io(
            dev,
            wo_name.unwrap(),
            &scratch.q,
            qdim,
            &scratch.q4_block_out,
            h,
            batch,
        );
    }
    let _ = kvdim;
}
