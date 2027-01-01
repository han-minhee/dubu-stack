use super::*;

use super::{add_inplace, copy_slice, extract_strided_cols, scatter_strided_cols};
use crate::models::config::{ModelConfig, Result};
use crate::models::dist::DistContext;
use crate::models::scope::{LayerOpBreakdown, ScopedRunControl};
use crate::models::scratch::{ExecutionScratch, WeightMatrix};
use dubu_kernels::kernels::{
    Device, GpuBuffer, activation, attention, hyperconn, indexer, norm, rope,
};
use dubu_kv::kv::{PagedKvCache, SequenceKv};
use std::time::Instant;

pub fn gpu_forward_ernie55(
    dev: &Device,
    cfg: &ModelConfig,
    weights: &Ernie55Weights,
    token_embd: &WeightMatrix,
    output_norm: &GpuBuffer,
    output_head: &WeightMatrix,
    tokens: &[u32],
    kv: &mut PagedKvCache,
    seq: &mut SequenceKv,
    start_pos: usize,
    scratch: &mut ExecutionScratch,
) -> Result<Vec<f32>> {
    gpu_forward_ernie55_into_scratch_dist(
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
    Ok(dev.read_f32(&scratch.logits)?[..cfg.vocab_size].to_vec())
}

#[allow(clippy::too_many_arguments)]
pub fn gpu_forward_ernie55_into_scratch_dist(
    dev: &Device,
    cfg: &ModelConfig,
    weights: &Ernie55Weights,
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
    gpu_forward_ernie55_into_scratch_dist_npu(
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
pub fn gpu_forward_ernie55_into_scratch_dist_npu(
    dev: &Device,
    cfg: &ModelConfig,
    weights: &Ernie55Weights,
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
    gpu_forward_ernie55_core(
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
        npu,
    )
}

#[allow(clippy::too_many_arguments)]
pub fn gpu_forward_ernie55_scoped_npu(
    dev: &Device,
    cfg: &ModelConfig,
    weights: &Ernie55Weights,
    token_embd: &WeightMatrix,
    output_norm: &GpuBuffer,
    output_head: &WeightMatrix,
    tokens: &[u32],
    kv: &mut PagedKvCache,
    seq: &mut SequenceKv,
    start_pos: usize,
    scratch: &mut ExecutionScratch,
    dist: Option<&DistContext>,
    ctrl: &mut ScopedRunControl,
    npu: Option<&dubu_npu::npu::NpuSession>,
) -> Result<()> {
    gpu_forward_ernie55_core(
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
        Some(ctrl),
        npu,
    )
}

#[allow(clippy::too_many_arguments)]
pub(super) fn gpu_forward_ernie55_core(
    dev: &Device,
    cfg: &ModelConfig,
    weights: &Ernie55Weights,
    token_embd: &WeightMatrix,
    output_norm: &GpuBuffer,
    output_head: &WeightMatrix,
    tokens: &[u32],
    kv: &mut PagedKvCache,
    seq: &mut SequenceKv,
    start_pos: usize,
    scratch: &mut ExecutionScratch,
    dist: Option<&DistContext>,
    mut scoped: Option<&mut ScopedRunControl>,
    npu: Option<&dubu_npu::npu::NpuSession>,
) -> Result<()> {
    let batch = tokens.len();
    assert!(batch > 0 && batch <= scratch.max_batch);
    if kv.config.dtype.uses_fwht() {
        return Err(crate::models::config::ModelError::Unsupported(format!(
            "Ernie55 does not yet support rotated KV dtype {:?}; use f16 or q8",
            kv.config.dtype
        )));
    }
    let npu_prefill = npu.filter(|n| batch > 1 && batch >= n.config.effective_prefill_min_batch());
    kv.ensure_capacity(dev, seq, start_pos + batch)?;

    let e55 = &cfg.frontier.ernie55;
    let h = cfg.hidden_size;
    let hc = e55.hc_mult.max(1);
    let hc_dim = hc * h;
    let eps = cfg.rms_norm_eps;
    let rot_dim = cfg.frontier.rope_dim;
    let tp_dist = dist.filter(|d| d.is_tp());
    let ws = tp_dist.map_or(1, DistContext::world_size);
    let local_heads = cfg.n_heads / ws;
    let local_o_groups = e55.o_groups / ws;
    let block_size = kv.config.block_size;
    let kv_q8 = kv.config.effective_layer_kv_dtype(0) == dubu_kv::kv::KvDType::Q8;
    let row_stride_u32 = kv.config.row_stride_u32();
    let max_len = (kv.config.block_size * kv.config.max_blocks).max(start_pos + batch + 1);
    let launches_start = dev.launch_count();
    let t_total = Instant::now();

    let run_embed = scoped.as_ref().is_none_or(|s| s.opts.run_embed);
    if run_embed {
        let t0 = Instant::now();
        if let Some(d) = tp_dist.filter(|d| d.vocab_sharded) {
            let tok_buf = scratch.upload_tokens_in_place(dev, tokens);
            token_embd.embed_gather_sharded(
                dev,
                &tok_buf,
                &scratch.hy4_cur,
                batch,
                d.vocab_offset,
                d.local_vocab,
            );
            ernie55_allreduce_f32_inplace(
                dev,
                Some(d),
                &scratch.hy4_cur,
                &mut scratch.mm_comm_bf16_tx,
                &mut scratch.mm_comm_bf16_rx,
                &mut scratch.mm_comm_bf16_tx_host,
                batch * h,
            )?;
        } else {
            token_embd.embed_gather_tokens(dev, tokens, &scratch.hy4_cur);
        }
        hyperconn::hc_expand_init(dev, &scratch.hy4_cur, &scratch.residual, batch, hc, h);
        if let Some(sc) = scoped.as_mut() {
            if sc.opts.sync_profile {
                let _ = dev.sync();
                sc.profile.embed_ms = t0.elapsed().as_secs_f64() * 1e3;
            }
            sc.profile.active_bytes += token_embd.gpu_bytes();
        }
    }

    let hc_comb_attn = dev.empty_f32(batch * hc * hc);
    let hc_comb_ffn = dev.empty_f32(batch * hc * hc);
    let qr_norm = dev.empty_f32(batch * e55.q_lora_rank);
    let mla_kv_c_raw = dev.empty_f32(batch * e55.kv_lora_rank.max(1));
    let mla_kv_c_norm = dev.empty_f32(batch * e55.kv_lora_rank.max(1));
    let mla_k_pe = dev.empty_f32(batch * rot_dim.max(1));
    let h_nope_in = dev.empty_f32(batch * e55.mla_qk_head_dim.saturating_sub(rot_dim).max(1));
    let h_abs_out = dev.empty_f32(batch * e55.kv_lora_rank.max(1));
    let q_pe_single = dev.empty_f32(batch * rot_dim.max(1));
    let h_lat_in = dev.empty_f32(batch * e55.kv_lora_rank.max(1));
    let h_v_out = dev.empty_f32(batch * e55.mla_v_head_dim.max(1));
    // Hoist per-layer HCA scratch + selection tables out of the layer loop.
    let hca_heads_per_group = cfg.n_heads / e55.o_groups.max(1);
    let hca_g_in_buf = dev.empty_f32((batch * hca_heads_per_group * e55.hca_head_dim).max(1));
    let hca_g_out_buf = dev.empty_f32((batch * e55.o_lora_rank).max(1));
    let mut hca_sel_cache: Option<(usize, usize, GpuBuffer, GpuBuffer)> = None;

    for layer in &weights.layers {
        let l = layer.global_layer_idx;
        if let Some(sc) = scoped.as_ref()
            && !sc.should_run_layer(l)
        {
            continue;
        }
        let layer_t0 = Instant::now();
        let l0 = dev.launch_count();

        // 1. Attention mHC Pre (additive-eps weightless RMSNorm!)
        norm::rms_norm_no_weight_additive_eps(
            dev,
            &scratch.residual,
            &scratch.normed,
            batch,
            hc_dim,
            eps,
        );
        layer.attn_mhc.fn_w.linear(
            dev,
            &scratch.normed,
            &scratch.hy4_hc_mixes,
            &scratch.partial_scratch,
            batch,
        );
        hyperconn::dsv41_mhc_split_sinkhorn(
            dev,
            &scratch.hy4_hc_mixes,
            &layer.attn_mhc.scale,
            &layer.attn_mhc.base,
            &scratch.hy4_hc_pre,
            &scratch.hy4_hc_post,
            &hc_comb_attn,
            batch,
            hc,
            e55.hc_eps,
            e55.hc_sinkhorn_iters,
        );
        hyperconn::dsv41_mhc_pre(
            dev,
            &scratch.residual,
            &scratch.hy4_hc_pre,
            &scratch.hy4_cur,
            batch,
            hc,
            h,
        );
        norm::rms_norm(
            dev,
            &scratch.hy4_cur,
            &layer.attn_norm,
            &scratch.normed,
            batch,
            h,
            eps,
        );

        // 2. Shared Q-LoRA (quantize normed input once for Q8_0SoA reuse across K/V/comp/indexer)
        let attn_normed_q8_ready = matches!(
            &layer.wq_a,
            WeightMatrix::Q8_0SoA { rows, cols, .. } if *rows >= 64 && cols.is_multiple_of(32)
        );
        if attn_normed_q8_ready {
            layer.wq_a.linear_with_q8_1_blocksum(
                dev,
                &scratch.normed,
                &scratch.hy4_q_a,
                &scratch.partial_scratch,
                &scratch.x_q8_qs_alt,
                &scratch.x_q8_scales_alt,
                &scratch.x_q8_sums_alt,
                batch,
            );
        } else {
            layer.wq_a.linear(
                dev,
                &scratch.normed,
                &scratch.hy4_q_a,
                &scratch.partial_scratch,
                batch,
            );
        }
        norm::rms_norm(
            dev,
            &scratch.hy4_q_a,
            &layer.attn_q_a_norm,
            &qr_norm,
            batch,
            e55.q_lora_rank,
            eps,
        );

        match &layer.attn {
            Ernie55AttnWeights::Hca {
                wkv,
                attn_kv_norm,
                wo_a,
                wo_b,
                comp_wkv,
                comp_wgate,
                comp_ape,
                comp_norm,
                ratio,
            } => {
                let hd = e55.hca_head_dim;
                let rope_off = hd - rot_dim;
                let hca_rcfg = rope::RopeConfig {
                    rot_dim,
                    rope_offset: rope_off,
                    theta: e55.compress_rope_theta,
                    neox: false,
                    inverse: false,
                    custom_freqs: weights.yarn_freqs.as_ref(),
                    v_rms_norm: false,
                    tie_k_v: true,
                    write_kv: true,
                };
                // Q: wq_b @ qr -> per-head weightless RMSNorm -> offset YaRN RoPE
                layer.wq_b.linear(
                    dev,
                    &qr_norm,
                    &scratch.attn_out,
                    &scratch.partial_scratch,
                    batch,
                );
                norm::rms_norm_no_weight(
                    dev,
                    &scratch.attn_out,
                    &scratch.q,
                    batch * local_heads,
                    hd,
                    eps,
                );
                rope::rope_apply_inplace(
                    dev,
                    &scratch.q,
                    start_pos,
                    batch,
                    local_heads,
                    hd,
                    hca_rcfg,
                );

                // K/V tied: rms_norm(wkv @ normed, attn_kv_norm) -> offset YaRN RoPE -> paged K cache
                if attn_normed_q8_ready {
                    wkv.linear_with_q8_1_reuse_x(
                        dev,
                        &scratch.normed,
                        &scratch.v,
                        &scratch.partial_scratch,
                        &scratch.x_q8_qs_alt,
                        &scratch.x_q8_scales_alt,
                        &scratch.x_q8_sums_alt,
                        batch,
                    );
                } else {
                    wkv.linear(
                        dev,
                        &scratch.normed,
                        &scratch.v,
                        &scratch.partial_scratch,
                        batch,
                    );
                }
                norm::rms_norm(dev, &scratch.v, attn_kv_norm, &scratch.k, batch, hd, eps);
                rope::rope_apply_inplace(dev, &scratch.k, start_pos, batch, 1, hd, hca_rcfg);
                rope::kv_write_tied_only(
                    dev,
                    &scratch.k,
                    &seq.gpu_table,
                    &kv.k_layers[l],
                    start_pos,
                    batch,
                    1,
                    hd,
                    block_size,
                    row_stride_u32,
                    kv_q8,
                );

                // HCA compression staging + completed blocks
                let st_kv = seq
                    .comp_staging_kv
                    .entry(l)
                    .or_insert_with(|| dev.zeros_f32(max_len * hd))
                    .clone();
                let st_gates = seq
                    .comp_staging_gates
                    .entry(l)
                    .or_insert_with(|| dev.zeros_f32(max_len * hd))
                    .clone();
                let comp_kv_cache = seq
                    .comp_kv_cache
                    .entry(l)
                    .or_insert_with(|| dev.zeros_f32(max_len.div_ceil(*ratio).max(1) * hd))
                    .clone();
                if attn_normed_q8_ready {
                    comp_wkv.linear_with_q8_1_reuse_x(
                        dev,
                        &scratch.normed,
                        &scratch.v,
                        &scratch.partial_scratch,
                        &scratch.x_q8_qs_alt,
                        &scratch.x_q8_scales_alt,
                        &scratch.x_q8_sums_alt,
                        batch,
                    );
                    comp_wgate.linear_with_q8_1_reuse_x(
                        dev,
                        &scratch.normed,
                        &scratch.k,
                        &scratch.partial_scratch,
                        &scratch.x_q8_qs_alt,
                        &scratch.x_q8_scales_alt,
                        &scratch.x_q8_sums_alt,
                        batch,
                    );
                } else {
                    comp_wkv.linear(
                        dev,
                        &scratch.normed,
                        &scratch.v,
                        &scratch.partial_scratch,
                        batch,
                    );
                    comp_wgate.linear(
                        dev,
                        &scratch.normed,
                        &scratch.k,
                        &scratch.partial_scratch,
                        batch,
                    );
                }
                indexer::hca_add_ape_rows(dev, &scratch.k, comp_ape, start_pos, batch, *ratio, hd);
                copy_slice(dev, &scratch.v, &st_kv, 0, start_pos * hd, batch * hd);
                copy_slice(dev, &scratch.k, &st_gates, 0, start_pos * hd, batch * hd);

                let total_len = start_pos + batch;
                let n_comp = total_len / *ratio;
                let done = *seq.comp_blocks_done.get(&l).unwrap_or(&0);
                if n_comp > done {
                    let new_cnt = n_comp - done;
                    let max_comp = max_len.div_ceil(*ratio).max(1);
                    let raw_comp_buf = dev.empty_f32(max_comp * hd);
                    indexer::hca_compress_blocks_elemwise(
                        dev,
                        &st_kv,
                        &st_gates,
                        &raw_comp_buf,
                        done,
                        new_cnt,
                        *ratio,
                        hd,
                    );
                    let new_slice = dev.empty_f32(new_cnt * hd);
                    copy_slice(dev, &raw_comp_buf, &new_slice, done * hd, 0, new_cnt * hd);
                    let new_norm = dev.empty_f32(new_cnt * hd);
                    norm::rms_norm(dev, &new_slice, comp_norm, &new_norm, new_cnt, hd, eps);
                    rope::rope_apply_inplace_strided(
                        dev,
                        &new_norm,
                        done * *ratio,
                        *ratio,
                        new_cnt,
                        1,
                        hd,
                        hca_rcfg,
                    );
                    copy_slice(dev, &new_norm, &comp_kv_cache, 0, done * hd, new_cnt * hd);
                    seq.comp_blocks_done.insert(l, n_comp);
                }

                // Visible compressed blocks per query token: n_vis = (pos_q + 1) / ratio
                // Cache GPU selection tables across HCA layers sharing the same ratio.
                let max_sel_comp = n_comp.max(1);
                let (g_sel_ids, g_sel_cnts) = match &hca_sel_cache {
                    Some((r, msc, ids_b, cnts_b)) if *r == *ratio && *msc == max_sel_comp => {
                        (ids_b.clone(), cnts_b.clone())
                    }
                    _ => {
                        let mut sel_ids = vec![0u32; batch * max_sel_comp];
                        let mut sel_cnts = vec![0u32; batch];
                        for t in 0..batch {
                            let vis = (start_pos + t + 1) / *ratio;
                            sel_cnts[t] = vis as u32;
                            for c in 0..vis {
                                sel_ids[t * max_sel_comp + c] = c as u32;
                            }
                        }
                        let ids_b = dev.create_u32(&sel_ids);
                        let cnts_b = dev.create_u32(&sel_cnts);
                        hca_sel_cache = Some((*ratio, max_sel_comp, ids_b.clone(), cnts_b.clone()));
                        (ids_b, cnts_b)
                    }
                };

                // HCA attention (raw SWA window + visible compressed KV)
                attention::csa2_flash_attention(
                    dev,
                    &scratch.q,
                    &seq.gpu_table,
                    &kv.k_layers[l],
                    &comp_kv_cache,
                    &g_sel_ids,
                    &g_sel_cnts,
                    &scratch.attn_out,
                    start_pos,
                    batch,
                    local_heads,
                    hd,
                    block_size,
                    row_stride_u32,
                    max_sel_comp,
                    kv_q8,
                    attention::AttnConfig {
                        scale: 1.0 / (hd as f32).sqrt(),
                        window_size: cfg.frontier.sliding_window,
                        sinks: Some(&layer.attn_sinks),
                    },
                );

                // Inverse offset YaRN RoPE (derope)
                let derope_cfg = rope::RopeConfig {
                    inverse: true,
                    ..hca_rcfg
                };
                rope::rope_apply_inplace(
                    dev,
                    &scratch.attn_out,
                    start_pos,
                    batch,
                    local_heads,
                    hd,
                    derope_cfg,
                );

                // VHA head mix across all heads (scratch.q is free after flash_attention)
                let vha_in = scratch.attn_out.clone();
                let vha_out = scratch.hy4_q_abs.clone();
                ernie55_apply_vha_dist(
                    dev,
                    cfg,
                    &vha_in,
                    &layer.attn_vha,
                    scratch,
                    &vha_out,
                    batch,
                    local_heads,
                    hd,
                    tp_dist,
                )?;

                // Grouped wo_a projections (reusing hoisted buffers)
                let heads_per_group = cfg.n_heads / e55.o_groups;
                let group_in = heads_per_group * hd;
                let group_out = e55.o_lora_rank;
                let total_oa = local_o_groups * group_out;
                for (g, wo_a_g) in wo_a.iter().enumerate().take(local_o_groups) {
                    extract_strided_cols(
                        dev,
                        &scratch.hy4_q_abs,
                        &hca_g_in_buf,
                        batch,
                        local_heads * hd,
                        g * group_in,
                        group_in,
                    );
                    wo_a_g.linear(
                        dev,
                        &hca_g_in_buf,
                        &hca_g_out_buf,
                        &scratch.partial_scratch,
                        batch,
                    );
                    scatter_strided_cols(
                        dev,
                        &hca_g_out_buf,
                        &scratch.gate,
                        batch,
                        total_oa,
                        g * group_out,
                        group_out,
                    );
                }

                // Output gate + wo_b + AllReduce
                layer.wqkv_gate.linear(
                    dev,
                    &qr_norm,
                    &scratch.hy4_q_gate,
                    &scratch.partial_scratch,
                    batch,
                );
                activation::sigmoid_mul(
                    dev,
                    &scratch.gate,
                    &scratch.hy4_q_gate,
                    &scratch.up,
                    batch * total_oa,
                );
                wo_b.linear(
                    dev,
                    &scratch.up,
                    &scratch.hy4_block_out,
                    &scratch.partial_scratch,
                    batch,
                );
                ernie55_allreduce_f32_inplace(
                    dev,
                    tp_dist,
                    &scratch.hy4_block_out,
                    &mut scratch.mm_comm_bf16_tx,
                    &mut scratch.mm_comm_bf16_rx,
                    &mut scratch.mm_comm_bf16_tx_host,
                    batch * h,
                )?;
            }
            Ernie55AttnWeights::Mla {
                wkv_a_mqa,
                attn_kv_a_norm,
                wk_b,
                wv_b,
                wo,
                indexer_attn_k,
                indexer_k_norm,
                indexer_k_norm_b,
                indexer_attn_q_b,
                indexer_proj,
            } => {
                let kv_lora = e55.kv_lora_rank;
                let qk_nope = e55.mla_qk_head_dim - rot_dim;
                let qk_head = e55.mla_qk_head_dim;
                let v_mla = e55.mla_v_head_dim;
                let abs_dim = kv_lora + rot_dim;

                let mla_rcfg = rope::RopeConfig {
                    rot_dim,
                    rope_offset: 0,
                    theta: cfg.rope_theta,
                    neox: false,
                    inverse: false,
                    custom_freqs: None,
                    v_rms_norm: false,
                    tie_k_v: true,
                    write_kv: true,
                };
                let idx_rcfg = rope::RopeConfig {
                    rot_dim,
                    rope_offset: 0,
                    theta: cfg.rope_theta,
                    neox: true,
                    inverse: false,
                    custom_freqs: None,
                    v_rms_norm: false,
                    tie_k_v: true,
                    write_kv: false,
                };

                // Q: split [qk_nope | q_pe]
                layer
                    .wq_b
                    .linear(dev, &qr_norm, &scratch.q, &scratch.partial_scratch, batch);
                for (h_i, wk_b_h) in wk_b.iter().enumerate().take(local_heads) {
                    extract_strided_cols(
                        dev,
                        &scratch.q,
                        &h_nope_in,
                        batch,
                        local_heads * qk_head,
                        h_i * qk_head,
                        qk_nope,
                    );
                    wk_b_h.linear(dev, &h_nope_in, &h_abs_out, &scratch.partial_scratch, batch);
                    scatter_strided_cols(
                        dev,
                        &h_abs_out,
                        &scratch.hy4_q_abs,
                        batch,
                        local_heads * abs_dim,
                        h_i * abs_dim,
                        kv_lora,
                    );
                    extract_strided_cols(
                        dev,
                        &scratch.q,
                        &q_pe_single,
                        batch,
                        local_heads * qk_head,
                        h_i * qk_head + qk_nope,
                        rot_dim,
                    );
                    scatter_strided_cols(
                        dev,
                        &q_pe_single,
                        &scratch.hy4_q_pe,
                        batch,
                        local_heads * rot_dim,
                        h_i * rot_dim,
                        rot_dim,
                    );
                }
                rope::rope_apply_inplace(
                    dev,
                    &scratch.hy4_q_pe,
                    start_pos,
                    batch,
                    local_heads,
                    rot_dim,
                    mla_rcfg,
                );
                for h_i in 0..local_heads {
                    extract_strided_cols(
                        dev,
                        &scratch.hy4_q_pe,
                        &q_pe_single,
                        batch,
                        local_heads * rot_dim,
                        h_i * rot_dim,
                        rot_dim,
                    );
                    scatter_strided_cols(
                        dev,
                        &q_pe_single,
                        &scratch.hy4_q_abs,
                        batch,
                        local_heads * abs_dim,
                        h_i * abs_dim + kv_lora,
                        rot_dim,
                    );
                }

                // KV: [kv_lora | k_pe]
                if attn_normed_q8_ready {
                    wkv_a_mqa.linear_with_q8_1_reuse_x(
                        dev,
                        &scratch.normed,
                        &scratch.v,
                        &scratch.partial_scratch,
                        &scratch.x_q8_qs_alt,
                        &scratch.x_q8_scales_alt,
                        &scratch.x_q8_sums_alt,
                        batch,
                    );
                } else {
                    wkv_a_mqa.linear(
                        dev,
                        &scratch.normed,
                        &scratch.v,
                        &scratch.partial_scratch,
                        batch,
                    );
                }
                extract_strided_cols(dev, &scratch.v, &mla_kv_c_raw, batch, abs_dim, 0, kv_lora);
                norm::rms_norm(
                    dev,
                    &mla_kv_c_raw,
                    attn_kv_a_norm,
                    &mla_kv_c_norm,
                    batch,
                    kv_lora,
                    eps,
                );
                extract_strided_cols(dev, &scratch.v, &mla_k_pe, batch, abs_dim, kv_lora, rot_dim);
                rope::rope_apply_inplace(dev, &mla_k_pe, start_pos, batch, 1, rot_dim, mla_rcfg);
                scatter_strided_cols(dev, &mla_kv_c_norm, &scratch.k, batch, abs_dim, 0, kv_lora);
                scatter_strided_cols(dev, &mla_k_pe, &scratch.k, batch, abs_dim, kv_lora, rot_dim);
                rope::kv_write_tied_only(
                    dev,
                    &scratch.k,
                    &seq.gpu_table,
                    &kv.k_layers[l],
                    start_pos,
                    batch,
                    1,
                    abs_dim,
                    block_size,
                    row_stride_u32,
                    kv_q8,
                );

                // Indexer K: LayerNorm(weight, bias) + NEOX RoPE, append into seq.indexer_k_raw[l]
                let idx_dim = e55.indexer_head_dim;
                let idx_nh = e55.indexer_n_heads;
                if attn_normed_q8_ready {
                    indexer_attn_k.linear_with_q8_1_reuse_x(
                        dev,
                        &scratch.normed,
                        &scratch.hy4_idx_iv,
                        &scratch.partial_scratch,
                        &scratch.x_q8_qs_alt,
                        &scratch.x_q8_scales_alt,
                        &scratch.x_q8_sums_alt,
                        batch,
                    );
                } else {
                    indexer_attn_k.linear(
                        dev,
                        &scratch.normed,
                        &scratch.hy4_idx_iv,
                        &scratch.partial_scratch,
                        batch,
                    );
                }
                norm::layer_norm(
                    dev,
                    &scratch.hy4_idx_iv,
                    indexer_k_norm,
                    Some(indexer_k_norm_b),
                    &scratch.hy4_idx_k,
                    batch,
                    idx_dim,
                    e55.indexer_k_norm_eps,
                );
                rope::rope_apply_inplace(
                    dev,
                    &scratch.hy4_idx_k,
                    start_pos,
                    batch,
                    1,
                    idx_dim,
                    idx_rcfg,
                );
                let ik_cache = seq
                    .indexer_k_raw
                    .entry(l)
                    .or_insert_with(|| dev.zeros_f32(max_len * idx_dim))
                    .clone();
                copy_slice(
                    dev,
                    &scratch.hy4_idx_k,
                    &ik_cache,
                    0,
                    start_pos * idx_dim,
                    batch * idx_dim,
                );

                // Dense FlashMLA up to topk + swa; sparse DSA top-k beyond
                let total_kv = start_pos + batch;
                let kq_scale = 1.0 / (qk_head as f32).sqrt();
                let topk_thresh = e55.indexer_top_k + cfg.frontier.sliding_window;
                if total_kv <= topk_thresh {
                    attention::flash_attention_mla_absorbed(
                        dev,
                        &scratch.hy4_q_abs,
                        &seq.gpu_table,
                        &kv.k_layers[l],
                        &scratch.attn_out,
                        Some(&scratch.attn_split_out),
                        start_pos,
                        batch,
                        local_heads,
                        abs_dim,
                        kv_lora,
                        block_size,
                        row_stride_u32,
                        kv_q8,
                        attention::AttnConfig {
                            scale: kq_scale,
                            window_size: 0,
                            sinks: Some(&layer.attn_sinks),
                        },
                    );
                } else {
                    indexer_attn_q_b.linear(
                        dev,
                        &qr_norm,
                        &scratch.hy4_idx_q,
                        &scratch.partial_scratch,
                        batch,
                    );
                    rope::rope_apply_inplace(
                        dev,
                        &scratch.hy4_idx_q,
                        start_pos,
                        batch,
                        idx_nh,
                        idx_dim,
                        idx_rcfg,
                    );

                    indexer_proj.linear(
                        dev,
                        &scratch.normed,
                        &scratch.hy4_idx_w,
                        &scratch.partial_scratch,
                        batch,
                    );
                    activation::scale_inplace(
                        dev,
                        &scratch.hy4_idx_w,
                        batch * idx_nh,
                        1.0 / ((idx_nh * idx_dim) as f32).sqrt(),
                    );

                    if scratch.hy4_idx_scores.len < batch * total_kv {
                        scratch.hy4_idx_scores =
                            dev.empty_f32((batch * total_kv).next_power_of_two());
                    }
                    indexer::ernie_dsa_lightning_score(
                        dev,
                        &scratch.hy4_idx_q,
                        &ik_cache,
                        &scratch.hy4_idx_w,
                        &scratch.hy4_idx_scores,
                        batch,
                        start_pos,
                        idx_nh,
                        idx_dim,
                        total_kv,
                        cfg.frontier.sliding_window,
                    );
                    let k_sel = topk_thresh.min(total_kv);
                    if scratch.hy4_idx_sel_pos.len < batch * k_sel {
                        scratch.hy4_idx_sel_pos =
                            dev.empty_u32((batch * k_sel).next_power_of_two());
                    }
                    if scratch.hy4_idx_sel_cnt.len < batch {
                        scratch.hy4_idx_sel_cnt = dev.empty_u32(batch.next_power_of_two());
                    }
                    indexer::msa_topk_blocks_gpu_ex(
                        dev,
                        &scratch.hy4_idx_scores,
                        &scratch.hy4_idx_sel_pos,
                        None,
                        batch,
                        1,
                        total_kv,
                        k_sel,
                    );
                    let cnts: Vec<u32> = (0..batch)
                        .map(|t| ((start_pos + t + 1).min(k_sel)) as u32)
                        .collect();
                    dev.write_u32(&scratch.hy4_idx_sel_cnt, &cnts);
                    attention::sparse_flash_attention_mla_absorbed(
                        dev,
                        &scratch.hy4_q_abs,
                        &seq.gpu_table,
                        &kv.k_layers[l],
                        &scratch.hy4_idx_sel_pos,
                        &scratch.hy4_idx_sel_cnt,
                        &scratch.attn_out,
                        Some(&scratch.attn_split_out),
                        batch,
                        local_heads,
                        abs_dim,
                        kv_lora,
                        block_size,
                        row_stride_u32,
                        k_sel,
                        kv_q8,
                        attention::AttnConfig {
                            scale: kq_scale,
                            window_size: 0,
                            sinks: Some(&layer.attn_sinks),
                        },
                    );
                }

                // Expand wv_b: [batch, local_heads, kv_lora] -> [batch, local_heads, v_mla]
                for (h_i, wv_b_h) in wv_b.iter().enumerate().take(local_heads) {
                    extract_strided_cols(
                        dev,
                        &scratch.attn_out,
                        &h_lat_in,
                        batch,
                        local_heads * kv_lora,
                        h_i * kv_lora,
                        kv_lora,
                    );
                    wv_b_h.linear(dev, &h_lat_in, &h_v_out, &scratch.partial_scratch, batch);
                    scatter_strided_cols(
                        dev,
                        &h_v_out,
                        &scratch.hy4_q_abs,
                        batch,
                        local_heads * v_mla,
                        h_i * v_mla,
                        v_mla,
                    );
                }

                // VHA head mix (scratch.q is free now; reuse scratch.attn_out for output)
                let vha_in = scratch.hy4_q_abs.clone();
                let vha_out = scratch.attn_out.clone();
                ernie55_apply_vha_dist(
                    dev,
                    cfg,
                    &vha_in,
                    &layer.attn_vha,
                    scratch,
                    &vha_out,
                    batch,
                    local_heads,
                    v_mla,
                    tp_dist,
                )?;

                // Sigmoid gate + wo + AllReduce
                let gate_rows = local_heads * v_mla;
                layer.wqkv_gate.linear(
                    dev,
                    &qr_norm,
                    &scratch.hy4_q_gate,
                    &scratch.partial_scratch,
                    batch,
                );
                activation::sigmoid_mul(
                    dev,
                    &scratch.attn_out,
                    &scratch.hy4_q_gate,
                    &scratch.gate,
                    batch * gate_rows,
                );
                wo.linear_maybe_npu(
                    dev,
                    npu_prefill,
                    &scratch.gate,
                    &scratch.hy4_block_out,
                    &scratch.partial_scratch,
                    batch,
                );
                ernie55_allreduce_f32_inplace(
                    dev,
                    tp_dist,
                    &scratch.hy4_block_out,
                    &mut scratch.mm_comm_bf16_tx,
                    &mut scratch.mm_comm_bf16_rx,
                    &mut scratch.mm_comm_bf16_tx_host,
                    batch * h,
                )?;
            }
        }

        // 3. Attention mHC Post
        hyperconn::dsv41_mhc_post(
            dev,
            &scratch.hy4_block_out,
            &scratch.residual,
            &scratch.hy4_hc_post,
            &hc_comb_attn,
            &scratch.x,
            batch,
            hc,
            h,
        );
        copy_slice(dev, &scratch.x, &scratch.residual, 0, 0, batch * hc_dim);

        // 4. FFN mHC Pre (additive-eps weightless RMSNorm)
        norm::rms_norm_no_weight_additive_eps(
            dev,
            &scratch.residual,
            &scratch.normed,
            batch,
            hc_dim,
            eps,
        );
        layer.ffn_mhc.fn_w.linear(
            dev,
            &scratch.normed,
            &scratch.hy4_hc_mixes,
            &scratch.partial_scratch,
            batch,
        );
        hyperconn::dsv41_mhc_split_sinkhorn(
            dev,
            &scratch.hy4_hc_mixes,
            &layer.ffn_mhc.scale,
            &layer.ffn_mhc.base,
            &scratch.hy4_hc_pre,
            &scratch.hy4_hc_post,
            &hc_comb_ffn,
            batch,
            hc,
            e55.hc_eps,
            e55.hc_sinkhorn_iters,
        );
        hyperconn::dsv41_mhc_pre(
            dev,
            &scratch.residual,
            &scratch.hy4_hc_pre,
            &scratch.hy4_cur,
            batch,
            hc,
            h,
        );
        norm::rms_norm(
            dev,
            &scratch.hy4_cur,
            &layer.ffn_norm,
            &scratch.normed,
            batch,
            h,
            eps,
        );

        // 5. Dense SiTU (L0) or Latent SiTU MoE (L1..)
        match &layer.ffn {
            Ernie55FfnWeights::Dense { gate, up, down } => {
                let local_inter = gate.rows();
                crate::models::npu_bridge::linear_pair_gpu_npu(
                    dev,
                    npu_prefill,
                    gate,
                    up,
                    &scratch.normed,
                    &scratch.gate,
                    &scratch.up,
                    &scratch.partial_scratch,
                    batch,
                    false,
                );
                activation::fused_situ(
                    dev,
                    &scratch.gate,
                    &scratch.up,
                    &scratch.gate,
                    batch * local_inter,
                    e55.situ_beta,
                    e55.situ_linear_beta,
                );
                if !crate::models::npu_bridge::dispatch_linear_gpu_npu(
                    dev,
                    npu_prefill,
                    down,
                    &scratch.gate,
                    &scratch.hy4_block_out,
                    &scratch.partial_scratch,
                    batch,
                    false,
                ) {
                    down.linear(
                        dev,
                        &scratch.gate,
                        &scratch.hy4_block_out,
                        &scratch.partial_scratch,
                        batch,
                    );
                }
                ernie55_allreduce_f32_inplace(
                    dev,
                    tp_dist,
                    &scratch.hy4_block_out,
                    &mut scratch.mm_comm_bf16_tx,
                    &mut scratch.mm_comm_bf16_rx,
                    &mut scratch.mm_comm_bf16_tx_host,
                    batch * h,
                )?;
            }
            Ernie55FfnWeights::LatentMoe {
                gate_inp,
                exp_probs_b,
                exp_scale,
                routed_down,
                routed_norm,
                routed_up,
                gate_exps,
                up_exps,
                down_exps,
                shexp_gate,
                shexp_up,
                shexp_down,
            } => {
                let router_needed = batch * 2 * cfg.n_experts;
                if scratch.moe_router_logits.len < router_needed {
                    scratch.moe_router_logits = dev.empty_f32(router_needed.next_power_of_two());
                }
                gate_inp.linear(
                    dev,
                    &scratch.normed,
                    &scratch.moe_router_logits,
                    &scratch.partial_scratch,
                    batch,
                );
                ernie55_dual_router_topk(
                    dev,
                    &scratch.moe_router_logits,
                    exp_probs_b,
                    exp_scale,
                    &scratch.q4_moe_top_idx,
                    &scratch.q4_moe_top_w,
                    batch,
                    cfg.n_experts,
                    cfg.n_experts_used,
                );

                let lat_dim = e55.expert_latent_size;
                let d_ff_local = gate_exps.rows_per_expert();
                let act_needed = batch * cfg.n_experts_used * d_ff_local;
                if scratch.q4_moe_act.len < act_needed {
                    scratch.q4_moe_act = dev.empty_f32(act_needed.next_power_of_two());
                    scratch.q4_moe_act_rot = dev.empty_f32(act_needed.next_power_of_two());
                }
                routed_down.linear(
                    dev,
                    &scratch.normed,
                    &scratch.hy4_latent_in,
                    &scratch.partial_scratch,
                    batch,
                );
                ernie55_packed_moe_situ(
                    dev, cfg, gate_exps, up_exps, down_exps, batch, lat_dim, d_ff_local, scratch,
                )?;
                ernie55_allreduce_f32_inplace(
                    dev,
                    tp_dist,
                    &scratch.hy4_latent_out,
                    &mut scratch.mm_comm_bf16_tx,
                    &mut scratch.mm_comm_bf16_rx,
                    &mut scratch.mm_comm_bf16_tx_host,
                    batch * lat_dim,
                )?;
                norm::rms_norm(
                    dev,
                    &scratch.hy4_latent_out,
                    routed_norm,
                    &scratch.hy4_latent_in,
                    batch,
                    lat_dim,
                    eps,
                );
                if !crate::models::npu_bridge::dispatch_linear_gpu_npu(
                    dev,
                    npu_prefill,
                    routed_up,
                    &scratch.hy4_latent_in,
                    &scratch.hy4_block_out,
                    &scratch.partial_scratch,
                    batch,
                    false,
                ) {
                    routed_up.linear(
                        dev,
                        &scratch.hy4_latent_in,
                        &scratch.hy4_block_out,
                        &scratch.partial_scratch,
                        batch,
                    );
                }

                // Replicated shared expert SiTU
                let sh_inter = shexp_gate.rows();
                if crate::models::npu_bridge::will_dispatch_pair_npu(npu_prefill, shexp_up, batch)
                    && let Some(n) = npu_prefill
                {
                    n.record_shared_expert_op();
                }
                crate::models::npu_bridge::linear_pair_gpu_npu(
                    dev,
                    npu_prefill,
                    shexp_gate,
                    shexp_up,
                    &scratch.normed,
                    &scratch.gate,
                    &scratch.up,
                    &scratch.partial_scratch,
                    batch,
                    false,
                );
                activation::fused_situ(
                    dev,
                    &scratch.gate,
                    &scratch.up,
                    &scratch.gate,
                    batch * sh_inter,
                    e55.situ_beta,
                    e55.situ_linear_beta,
                );
                if !crate::models::npu_bridge::dispatch_linear_gpu_npu(
                    dev,
                    npu_prefill,
                    shexp_down,
                    &scratch.gate,
                    &scratch.hy4_shexp_out,
                    &scratch.partial_scratch,
                    batch,
                    false,
                ) {
                    shexp_down.linear(
                        dev,
                        &scratch.gate,
                        &scratch.hy4_shexp_out,
                        &scratch.partial_scratch,
                        batch,
                    );
                }
                add_inplace(
                    dev,
                    &scratch.hy4_block_out,
                    &scratch.hy4_shexp_out,
                    batch * h,
                );
            }
        }

        // 6. FFN mHC Post
        hyperconn::dsv41_mhc_post(
            dev,
            &scratch.hy4_block_out,
            &scratch.residual,
            &scratch.hy4_hc_post,
            &hc_comb_ffn,
            &scratch.x,
            batch,
            hc,
            h,
        );
        copy_slice(dev, &scratch.x, &scratch.residual, 0, 0, batch * hc_dim);

        if batch > 1
            && let Some(stride) = dev.effective_periodic_batch_sync_stride()
            && stride > 0
            && (l + 1).is_multiple_of(stride)
        {
            let _ = dev.sync();
        }

        if let Some(sc) = scoped.as_mut() {
            let ab = layer.gpu_bytes(cfg.n_experts_used);
            sc.profile.active_bytes += ab;
            if sc.opts.sync_profile {
                let _ = dev.sync();
                sc.profile.layers.push(LayerOpBreakdown {
                    layer_idx: l,
                    layer_kind: match &layer.attn {
                        Ernie55AttnWeights::Hca { .. } => "ernie55-hca".to_owned(),
                        Ernie55AttnWeights::Mla { .. } => "ernie55-mla-dsa".to_owned(),
                    },
                    total_ms: layer_t0.elapsed().as_secs_f64() * 1e3,
                    active_bytes: ab,
                    kernel_launches: dev.launch_count().saturating_sub(l0),
                    ..Default::default()
                });
            }
        }
    }

    seq.seq_len = start_pos + batch;

    // 7. Final mHC Head + Output Norm + LM Head + MultiMax
    let run_head = scoped.as_ref().is_none_or(|s| s.opts.run_lm_head);
    if run_head {
        let last_off = (batch - 1) * hc_dim;
        let last_streams = dev.empty_f32(hc_dim);
        copy_slice(dev, &scratch.residual, &last_streams, last_off, 0, hc_dim);
        // Standard weightless RMSNorm for final hc_head (`deepseek4.cpp:493`, NOT additive eps!)
        let flat_norm = dev.empty_f32(hc_dim);
        norm::rms_norm_no_weight(dev, &last_streams, &flat_norm, 1, hc_dim, eps);
        let head_mix = dev.empty_f32(hc);
        weights
            .hc_head_fn
            .linear(dev, &flat_norm, &head_mix, &scratch.partial_scratch, 1);
        ernie55_hc_head_collapse(
            dev,
            &last_streams,
            &head_mix,
            &weights.hc_head_scale,
            &weights.hc_head_base,
            &scratch.hy4_cur,
            1,
            hc,
            h,
            e55.hc_eps,
        );
        norm::rms_norm(
            dev,
            &scratch.hy4_cur,
            output_norm,
            &scratch.normed,
            1,
            h,
            eps,
        );
        let out_rows = output_head.rows();
        output_head.linear(
            dev,
            &scratch.normed,
            &scratch.logits,
            &scratch.partial_scratch,
            1,
        );
        let ranges = [
            e55.multimax[0],
            e55.multimax[1],
            e55.multimax[2],
            e55.multimax[3],
        ];
        let ts = [
            e55.multimax[4],
            e55.multimax[5],
            e55.multimax[6],
            e55.multimax[7],
        ];
        activation::logit_multimax_inplace(dev, &scratch.logits, 1, out_rows, out_rows, ranges, ts);
        if let Some(sc) = scoped.as_mut() {
            sc.profile.active_bytes += output_head.gpu_bytes();
        }
    }

    if let Some(sc) = scoped {
        if sc.opts.sync_profile {
            let _ = dev.sync();
        }
        sc.profile.total_ms = t_total.elapsed().as_secs_f64() * 1e3;
        sc.profile.total_kernel_launches = dev.launch_count().saturating_sub(launches_start);
    }
    Ok(())
}
