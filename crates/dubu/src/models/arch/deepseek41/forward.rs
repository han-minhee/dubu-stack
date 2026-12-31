use super::*;

use crate::kernels::{Device, GpuBuffer, activation, attention, hyperconn, indexer, norm, rope};
use crate::kv::{PagedKvCache, SequenceKv};
use crate::models::arch::{
    FrontierFfnWeights, RowPrefetchHandle, compute_ngram_hash_indices, copy_slice,
    extract_strided_cols, linear_blocksum, linear_normed_group, mean_cols, scatter_strided_cols,
    signed_sqrt_dot_gate,
};
use crate::models::config::{ModelConfig, ModelError, Result};
use crate::models::dist::DistContext;
use crate::models::scope::{LayerOpBreakdown, ScopedRunControl};
use crate::models::scratch::{ExecutionScratch, WeightMatrix};
use std::collections::HashMap;
use std::time::Instant;

pub(super) fn gpu_mhc_mixes_into(
    dev: &Device,
    streams: &GpuBuffer,
    mhc: &DeepSeekMhcWeights,
    batch: usize,
    hc: usize,
    h: usize,
    eps: f32,
    hc_eps: f32,
    sinkhorn_iters: usize,
    scratch: &mut ExecutionScratch,
    pre: &GpuBuffer,
    post: &GpuBuffer,
    comb: &GpuBuffer,
) {
    let mix_dim = (2 + hc) * hc;
    let hc_dim = hc * h;
    ExecutionScratch::ensure_gpu_f32(dev, &mut scratch.q4_ba, batch * mix_dim);
    let raw = scratch.q4_ba.clone();
    if batch == 1
        && hc_dim.is_multiple_of(32)
        && mhc.fn_w.supports_fwht_q8_1_dp4a(dev)
        && dev.plane_size_min >= 32
    {
        scratch.ensure_x_q8_1(dev, 1, hc_dim);
        norm::rms_norm_no_weight_fwht_q8_1_blocksum(
            dev,
            streams,
            &scratch.x_q8_qs,
            &scratch.x_q8_scales,
            &scratch.x_q8_sums,
            1,
            hc_dim,
            eps,
        );
        if mhc.fn_w.linear_prequantized_fwht_q8_1_blocksum(
            dev,
            &scratch.x_q8_qs,
            &scratch.x_q8_scales,
            &scratch.x_q8_sums,
            &raw,
        ) {
            hyperconn::dsv41_mhc_split_sinkhorn(
                dev,
                &raw,
                &mhc.scale,
                &mhc.base,
                pre,
                post,
                comb,
                batch,
                hc,
                hc_eps,
                sinkhorn_iters,
            );
            return;
        }
    }
    ExecutionScratch::ensure_gpu_f32(dev, &mut scratch.normed, batch * hc_dim);
    let flat_norm = scratch.normed.clone();
    norm::rms_norm_no_weight(dev, streams, &flat_norm, batch, hc_dim, eps);
    linear_blocksum(dev, scratch, &mhc.fn_w, &flat_norm, &raw, batch);
    hyperconn::dsv41_mhc_split_sinkhorn(
        dev,
        &raw,
        &mhc.scale,
        &mhc.base,
        pre,
        post,
        comb,
        batch,
        hc,
        hc_eps,
        sinkhorn_iters,
    );
}

pub fn gpu_forward_deepseek41(
    dev: &Device,
    cfg: &ModelConfig,
    weights: &DeepSeekV41Weights,
    token_embd: &WeightMatrix,
    output_norm: &GpuBuffer,
    output_head: &WeightMatrix,
    tokens: &[u32],
    kv: &mut PagedKvCache,
    seq: &mut SequenceKv,
    start_pos: usize,
    scratch: &mut ExecutionScratch,
) -> Result<Vec<f32>> {
    gpu_forward_deepseek41_dist(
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
    )
}

#[allow(clippy::too_many_arguments)]
pub fn gpu_forward_deepseek41_dist(
    dev: &Device,
    cfg: &ModelConfig,
    weights: &DeepSeekV41Weights,
    token_embd: &WeightMatrix,
    output_norm: &GpuBuffer,
    output_head: &WeightMatrix,
    tokens: &[u32],
    kv: &mut PagedKvCache,
    seq: &mut SequenceKv,
    start_pos: usize,
    scratch: &mut ExecutionScratch,
    dist: Option<&DistContext>,
) -> Result<Vec<f32>> {
    gpu_forward_deepseek41_into_scratch_dist(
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
    )?;
    Ok(dev.read_f32(&scratch.logits)?[..cfg.vocab_size].to_vec())
}

#[allow(clippy::too_many_arguments)]
pub fn gpu_forward_deepseek41_verify_last_k_into_scratch_dist(
    dev: &Device,
    cfg: &ModelConfig,
    weights: &DeepSeekV41Weights,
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
    gpu_forward_deepseek41_core(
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
    )
}

#[allow(clippy::too_many_arguments)]
pub fn gpu_forward_deepseek41_into_scratch_dist_npu(
    dev: &Device,
    cfg: &ModelConfig,
    weights: &DeepSeekV41Weights,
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
    gpu_forward_deepseek41_core(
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
    )
}

#[allow(clippy::too_many_arguments)]
pub fn gpu_forward_deepseek41_into_scratch_dist(
    dev: &Device,
    cfg: &ModelConfig,
    weights: &DeepSeekV41Weights,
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
    gpu_forward_deepseek41_core(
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
    )
}

#[allow(clippy::too_many_arguments)]
pub fn gpu_forward_deepseek41_scoped(
    dev: &Device,
    cfg: &ModelConfig,
    weights: &DeepSeekV41Weights,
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
    gpu_forward_deepseek41_core(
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
    )
}

#[allow(clippy::too_many_arguments)]
pub fn gpu_forward_deepseek41_scoped_npu(
    dev: &Device,
    cfg: &ModelConfig,
    weights: &DeepSeekV41Weights,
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
    gpu_forward_deepseek41_core(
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
    )
}

#[allow(clippy::too_many_arguments)]
pub(super) fn gpu_forward_deepseek41_core(
    dev: &Device,
    cfg: &ModelConfig,
    weights: &DeepSeekV41Weights,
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
    let tp_dist = dist.filter(|d| d.is_tp());
    let tp_ws = tp_dist.map_or(1, DistContext::world_size);
    let batch = tokens.len();
    let npu_prefill = npu.filter(|n| {
        batch > 1 && batch >= n.config.effective_prefill_min_batch() && n.supports_f16_gemm()
    });
    if kv.config.dtype.uses_fwht() {
        return Err(ModelError::Unsupported(format!(
            "DeepSeekV41 does not yet support rotated KV dtype {:?}; use f16 or q8",
            kv.config.dtype
        )));
    }
    let dsv41_graph_enabled =
        crate::kernels::env::env_bool("DUBU_DSV41_GPU_GRAPH", dev.recipe_gpu_graph());
    let batch_sync_stride = dev.effective_periodic_batch_sync_stride();
    static DSV41_PROF_STEP: std::sync::atomic::AtomicUsize = std::sync::atomic::AtomicUsize::new(0);
    let env_prof = batch == 1
        && tp_dist.is_none_or(|d| d.rank() == 0)
        && std::env::var_os("DUBU_DSV41_PROF").is_some()
        && DSV41_PROF_STEP.fetch_add(1, std::sync::atomic::Ordering::Relaxed) == 4;
    let sync_prof = scoped.as_ref().is_some_and(|s| s.opts.sync_profile) || env_prof;
    let mut sum_mhc_engram_ms = 0.0f64;
    let mut sum_attn_ms = 0.0f64;
    let mut sum_comm_attn_ms = 0.0f64;
    let mut sum_ffn_ms = 0.0f64;
    let mut sum_comm_ffn_ms = 0.0f64;
    let mut moe_prof = crate::models::arch::PackedMoeProf::default();
    let launches_total_start = dev.launch_count();
    let t_total_start = Instant::now();
    let h = cfg.hidden_size;
    let nh = cfg.n_heads;
    let local_nh = nh / tp_ws.max(1);
    let hd = cfg.head_dim;
    let eps = cfg.rms_norm_eps;
    let ds = &cfg.frontier.deepseek41;
    let hc = ds.hc_mult;
    let n_nope = ds.n_nope;
    let rot_dim = cfg.frontier.rope_dim;
    let max_len = kv.config.max_blocks * kv.config.block_size;
    kv.ensure_capacity(dev, seq, start_pos + batch)?;
    seq.clear_step_caches();

    // Dynamic power-of-two growth for CSA2 staging/compressed caches (avoids eager 256 MiB/layer allocs).
    let ensure_seq_map_f32 = |map: &mut HashMap<usize, GpuBuffer>,
                              slot: usize,
                              needed: usize,
                              max_cap: usize,
                              copy_elems: usize,
                              resized: &mut bool|
     -> GpuBuffer {
        if let Some(existing) = map.get(&slot) {
            if existing.len >= needed {
                return existing.clone();
            }
            let new_cap = needed.max(256).next_power_of_two().min(max_cap.max(needed));
            let grown = dev.zeros_f32(new_cap);
            if copy_elems > 0 {
                copy_slice(dev, existing, &grown, 0, 0, copy_elems.min(existing.len));
            }
            map.insert(slot, grown.clone());
            *resized = true;
            grown
        } else {
            let init_cap = needed.max(256).next_power_of_two().min(max_cap.max(needed));
            let buf = dev.zeros_f32(init_cap);
            map.insert(slot, buf.clone());
            *resized = true;
            buf
        }
    };
    let prev_hist = &seq.token_history;

    if tp_ws > 1 {
        scratch.ensure_mm_comm_buf(dev, batch * h);
    }

    // Start async SSD lookahead prefetch for Engram rows BEFORE token_embd GPU work so I/O overlaps!
    let mut engram_prefetch: Option<RowPrefetchHandle> = None;
    let mut engram_emb_gpu: Option<GpuBuffer> = None;
    let mut layer_engram_prefetches: HashMap<usize, RowPrefetchHandle> = HashMap::new();
    let mut layer_engram_indices: HashMap<usize, Vec<u32>> = HashMap::new();
    let layer_hash_params = |layer_hash_idx: usize| {
        let mults = ds
            .engram_layer_multipliers
            .get(layer_hash_idx)
            .filter(|v| !v.is_empty())
            .unwrap_or(&ds.engram_multipliers);
        let vsizes = ds
            .engram_layer_vocab_sizes
            .get(layer_hash_idx)
            .filter(|v| !v.is_empty())
            .unwrap_or(&ds.engram_vocab_sizes);
        let offs = ds
            .engram_layer_offsets
            .get(layer_hash_idx)
            .filter(|v| !v.is_empty())
            .unwrap_or(&ds.engram_offsets);
        (mults, vsizes, offs)
    };
    let tok_map_opt = if ds.engram_token_map.is_empty() {
        None
    } else {
        Some(ds.engram_token_map.as_slice())
    };
    for (l_idx, layer) in weights.layers.iter().enumerate() {
        if let Some(eg_w) = &layer.engram
            && let Some(tbl) = &eg_w.table
        {
            let (mults, vsizes, offs) = layer_hash_params(eg_w.layer_hash_idx);
            let idx = compute_ngram_hash_indices(
                prev_hist,
                tokens,
                tok_map_opt,
                ds.engram_ngram_size,
                ds.engram_n_heads,
                ds.engram_heads_per_ngram,
                mults,
                vsizes,
                offs,
                ds.engram_eos_token,
            );
            match tbl {
                EngramTable::Offloaded(htbl) => {
                    layer_engram_prefetches.insert(
                        l_idx,
                        htbl.prefetch_rows_async(idx, weights.per_layer_tok_embd_scale),
                    );
                }
                EngramTable::Gpu(_) => {
                    layer_engram_indices.insert(l_idx, idx);
                }
            }
        }
    }
    if !ds.engram_layers.is_empty()
        && let Some(eg_table) = &weights.per_layer_tok_embd
    {
        let idx = compute_ngram_hash_indices(
            prev_hist,
            tokens,
            tok_map_opt,
            ds.engram_ngram_size,
            ds.engram_n_heads,
            ds.engram_heads_per_ngram,
            &ds.engram_multipliers,
            &ds.engram_vocab_sizes,
            &ds.engram_offsets,
            ds.engram_eos_token,
        );
        match eg_table {
            EngramTable::Offloaded(tbl) => {
                engram_prefetch =
                    Some(tbl.prefetch_rows_async(idx, weights.per_layer_tok_embd_scale));
            }
            EngramTable::Gpu(mat) => {
                let row_dim = mat.cols();
                let n_rows = batch * ds.engram_n_heads;
                ExecutionScratch::ensure_gpu_u32(dev, &mut scratch.q4_moe_sorted_tok, idx.len());
                dev.write_u32(&scratch.q4_moe_sorted_tok, &idx);
                ExecutionScratch::ensure_gpu_f32(
                    dev,
                    &mut scratch.hy4_engram_rows,
                    n_rows * row_dim,
                );
                mat.embed_gather(
                    dev,
                    &scratch.q4_moe_sorted_tok,
                    &scratch.hy4_engram_rows,
                    n_rows,
                );
                if (weights.per_layer_tok_embd_scale - 1.0).abs() > 1e-7 {
                    activation::scale_inplace(
                        dev,
                        &scratch.hy4_engram_rows,
                        n_rows * row_dim,
                        weights.per_layer_tok_embd_scale,
                    );
                }
                engram_emb_gpu = Some(scratch.hy4_engram_rows.clone());
            }
        }
    }

    let tok_buf = scratch.upload_tokens_in_place(dev, tokens);
    ExecutionScratch::ensure_gpu_f32(dev, &mut scratch.x, batch * h);
    let base_emb = scratch.x.clone();
    token_embd.embed_gather(dev, &tok_buf, &base_emb, batch);
    if let Some(sc) = scoped.as_mut() {
        sc.profile.active_bytes +=
            (token_embd.gpu_bytes() / (cfg.vocab_size.max(1) as u64)) * (batch as u64);
    }
    hyperconn::hc_expand_init(dev, &base_emb, &scratch.residual, batch, hc, h);

    ExecutionScratch::ensure_gpu_f32(dev, &mut scratch.hy4_cur, batch * h);
    ExecutionScratch::ensure_gpu_f32(dev, &mut scratch.hy4_block_out, batch * h);
    ExecutionScratch::ensure_gpu_f32(dev, &mut scratch.q4_xn, batch * hc * h);
    ExecutionScratch::ensure_gpu_f32(dev, &mut scratch.hy4_hc_pre, batch * hc);
    ExecutionScratch::ensure_gpu_f32(dev, &mut scratch.hy4_hc_post, batch * hc);
    ExecutionScratch::ensure_gpu_f32(dev, &mut scratch.hy4_hc_mixes, batch * hc * hc);
    ExecutionScratch::ensure_gpu_f32(dev, &mut scratch.q4_hc_inj, batch * hc);
    ExecutionScratch::ensure_gpu_f32(dev, &mut scratch.q4_hc_lo, batch * hc);
    ExecutionScratch::ensure_gpu_f32(dev, &mut scratch.q4_hc_gate, batch * hc * hc);

    let mut has_pre_prev = false;
    let mut res_alt = false;
    let res_base = scratch.residual.clone();
    let cur = scratch.hy4_cur.clone();
    let block_out = scratch.hy4_block_out.clone();
    let next_streams = scratch.q4_xn.clone();
    let attn_pre = scratch.hy4_hc_pre.clone();
    let attn_post = scratch.hy4_hc_post.clone();
    let attn_comb = scratch.hy4_hc_mixes.clone();
    let ffn_pre = scratch.q4_hc_inj.clone();
    let ffn_post = scratch.q4_hc_lo.clone();
    let ffn_comb = scratch.q4_hc_gate.clone();
    if batch == 1 {
        seq.sync_gpu_graph_gen(scratch.byte_len());
    }
    let attn_scale = cfg.frontier.attn_scale.unwrap_or(1.0 / (hd as f32).sqrt());
    let local_win = cfg.frontier.sliding_window;

    for (l_idx, layer) in weights.layers.iter().enumerate() {
        let l_start_launches = dev.launch_count();
        let t_layer = Instant::now();
        let t_engram_mhc = Instant::now();
        let res_cur = if res_alt { &next_streams } else { &res_base };
        // Resolve per-layer or shared Engram rows lazily at the Engram layer.
        let mut layer_eg_rows: Option<GpuBuffer> = None;
        if let Some(eg_w) = &layer.engram {
            if let Some(pf) = layer_engram_prefetches.remove(&l_idx) {
                let gathered = pf.wait()?;
                ExecutionScratch::ensure_gpu_f32(
                    dev,
                    &mut scratch.hy4_engram_normed,
                    gathered.len(),
                );
                dev.write_bytes(&scratch.hy4_engram_normed, bytemuck::cast_slice(&gathered));
                layer_eg_rows = Some(scratch.hy4_engram_normed.clone());
            } else if let Some(EngramTable::Gpu(mat)) = &eg_w.table
                && let Some(idx) = layer_engram_indices.get(&l_idx)
            {
                let row_dim = mat.cols();
                let n_rows = batch * ds.engram_n_heads;
                ExecutionScratch::ensure_gpu_u32(dev, &mut scratch.q4_moe_sorted_tok, idx.len());
                dev.write_u32(&scratch.q4_moe_sorted_tok, idx);
                ExecutionScratch::ensure_gpu_f32(
                    dev,
                    &mut scratch.hy4_engram_normed,
                    n_rows * row_dim,
                );
                mat.embed_gather(
                    dev,
                    &scratch.q4_moe_sorted_tok,
                    &scratch.hy4_engram_normed,
                    n_rows,
                );
                if (weights.per_layer_tok_embd_scale - 1.0).abs() > 1e-7 {
                    activation::scale_inplace(
                        dev,
                        &scratch.hy4_engram_normed,
                        n_rows * row_dim,
                        weights.per_layer_tok_embd_scale,
                    );
                }
                layer_eg_rows = Some(scratch.hy4_engram_normed.clone());
            } else {
                if engram_emb_gpu.is_none()
                    && let Some(pf) = engram_prefetch.take()
                {
                    let gathered = pf.wait()?;
                    ExecutionScratch::ensure_gpu_f32(
                        dev,
                        &mut scratch.hy4_engram_rows,
                        gathered.len(),
                    );
                    dev.write_bytes(&scratch.hy4_engram_rows, bytemuck::cast_slice(&gathered));
                    engram_emb_gpu = Some(scratch.hy4_engram_rows.clone());
                }
                layer_eg_rows = engram_emb_gpu.clone();
            }
        }

        // Optional Engram conditional memory
        if let (Some(eg_w), Some(eg_rows)) = (&layer.engram, &layer_eg_rows) {
            ExecutionScratch::ensure_gpu_f32(dev, &mut scratch.hy4_engram_kv, batch * (hc + 1) * h);
            ExecutionScratch::ensure_gpu_f32(dev, &mut scratch.gate, batch * hc * h);
            ExecutionScratch::ensure_gpu_f32(dev, &mut scratch.x, batch * h);
            ExecutionScratch::ensure_gpu_f32(dev, &mut scratch.normed, batch * hc * h);
            ExecutionScratch::ensure_gpu_f32(dev, &mut scratch.up, batch * hc * h);
            let eg_kv = scratch.hy4_engram_kv.clone();
            let keys = scratch.gate.clone();
            let vals = scratch.x.clone();
            let gx_n = scratch.normed.clone();
            let gk_n = scratch.up.clone();
            linear_blocksum(dev, scratch, &eg_w.engram_kv, eg_rows, &eg_kv, batch);
            #[cfg(all(feature = "hip", target_os = "linux"))]
            let fused_eg = crate::kernels::hiprtc::try_dsv41_engram_gate_fused(
                dev,
                &eg_kv,
                Some(&eg_w.engram_gate),
                res_cur,
                batch,
                hc,
                h,
                eps,
            );
            #[cfg(not(all(feature = "hip", target_os = "linux")))]
            let fused_eg = false;
            if !fused_eg {
                extract_strided_cols(dev, &eg_kv, &keys, batch, (hc + 1) * h, 0, hc * h);
                extract_strided_cols(dev, &eg_kv, &vals, batch, (hc + 1) * h, hc * h, h);

                norm::rms_norm_no_weight(dev, res_cur, &gx_n, batch * hc, h, eps);
                norm::rms_norm_no_weight(dev, &keys, &gk_n, batch * hc, h, eps);
                signed_sqrt_dot_gate(
                    dev,
                    &gx_n,
                    &gk_n,
                    Some(&eg_w.engram_gate),
                    &vals,
                    res_cur,
                    batch,
                    hc,
                    h,
                    true,
                );
            }
        }

        // Single-pass mHC attention sublayer
        let attn_in_prequant = batch == 1
            && layer.wq_a.supports_fwht_q8_1_dp4a(dev)
            && h.is_multiple_of(32)
            && dev.has_fixed_plane_dim(32);
        if attn_in_prequant {
            scratch.ensure_x_q8_1(dev, 1, h);
        }
        let can_graph_attn_pre = batch == 1
            && dev.supports_graph_capture()
            && dsv41_graph_enabled
            && !seq.gpu_graph_disabled
            && !env_prof
            && !sync_prof
            && scoped.is_none();
        let run_attn_pre = |scratch: &mut ExecutionScratch| -> Result<()> {
            gpu_mhc_mixes_into(
                dev,
                res_cur,
                &layer.attn_mhc,
                batch,
                hc,
                h,
                eps,
                ds.hc_eps,
                ds.hc_sinkhorn_iters,
                scratch,
                &attn_pre,
                &attn_post,
                &attn_comb,
            );
            let collapse_w = if has_pre_prev { &ffn_pre } else { &attn_pre };
            if attn_in_prequant {
                #[cfg(all(feature = "hip", target_os = "linux"))]
                let fused_pre = crate::kernels::hiprtc::try_dsv41_mhc_pre_rms_norm_fwht_q8_1(
                    dev,
                    res_cur,
                    collapse_w,
                    &layer.attn_norm,
                    &cur,
                    &scratch.normed,
                    &scratch.x_q8_qs,
                    &scratch.x_q8_scales,
                    &scratch.x_q8_sums,
                    hc,
                    h,
                    eps,
                );
                #[cfg(not(all(feature = "hip", target_os = "linux")))]
                let fused_pre = false;
                if !fused_pre {
                    hyperconn::dsv41_mhc_pre(dev, res_cur, collapse_w, &cur, batch, hc, h);
                    norm::rms_norm_fwht_q8_1_blocksum(
                        dev,
                        &cur,
                        &layer.attn_norm,
                        &scratch.normed,
                        &scratch.x_q8_qs,
                        &scratch.x_q8_scales,
                        &scratch.x_q8_sums,
                        1,
                        h,
                        eps,
                    );
                }
            } else {
                hyperconn::dsv41_mhc_pre(dev, res_cur, collapse_w, &cur, batch, hc, h);
                norm::rms_norm(dev, &cur, &layer.attn_norm, &scratch.normed, batch, h, eps);
            }
            Ok(())
        };
        if can_graph_attn_pre {
            let gkey_pre =
                0x18000usize | ((res_alt as usize) << 12) | ((has_pre_prev as usize) << 11) | l_idx;
            let _ = crate::models::arch::graph::run_or_capture_gpu_graph_no_seq(
                dev,
                seq,
                scratch,
                &format!("deepseek41 pre-attn L{l_idx}"),
                gkey_pre,
                run_attn_pre,
            )?;
        } else {
            run_attn_pre(scratch)?;
        }
        if sync_prof {
            let _ = dev.sync();
        }
        let mhc_engram_ms = t_engram_mhc.elapsed().as_secs_f64() * 1e3;
        let t_attn = Instant::now();

        // Q low-rank + shared raw KV latent (+ reuse prequantized normed_in FWHT+Q8_1 across
        // wq_a, wkv, comp_wkv, attn_comp_wgate, and indexer_proj before wq_b overwrites x_q8_*).
        ExecutionScratch::ensure_gpu_f32(dev, &mut scratch.hy4_q_a, batch * ds.q_lora_rank);
        ExecutionScratch::ensure_gpu_f32(dev, &mut scratch.q4_q_gate, batch * ds.q_lora_rank);
        let qr = scratch.hy4_q_a.clone();
        let qr_norm = scratch.q4_q_gate.clone();
        let normed_in = scratch.normed.clone();
        let q_out = scratch.q.clone();
        let ratio = ds.csa2_compress_ratios.get(l_idx).copied().unwrap_or(0);
        let total_tokens = start_pos + batch;
        let kv_src = ds.csa2_kv_src.get(l_idx).copied().unwrap_or(-1);
        let writes_raw_kv = kv_src < 0 || kv_src as usize == l_idx;
        let comp_src = ds.csa2_comp_src.get(l_idx).copied().unwrap_or(-1);
        let comp_slot = if comp_src >= 0 {
            comp_src as usize
        } else if kv_src >= 0 {
            kv_src as usize
        } else {
            l_idx
        };
        let writes_comp_kv = if !ds.csa2_comp_src.is_empty() {
            comp_src < 0 || comp_src as usize == l_idx
        } else {
            writes_raw_kv
        };
        let topk_src = ds.csa2_topk_src.get(l_idx).copied().unwrap_or(-1);
        let topk_key = if topk_src >= 0 {
            topk_src as usize
        } else {
            l_idx
        };
        let layer_rope_theta = if ratio > 0 && ds.compress_rope_theta > 0.0 {
            ds.compress_rope_theta
        } else {
            cfg.rope_theta
        };
        let mla_rcfg = rope::RopeConfig {
            rot_dim,
            rope_offset: n_nope,
            theta: layer_rope_theta,
            neox: cfg.rope_neox,
            inverse: false,
            custom_freqs: None,
            v_rms_norm: false,
            tie_k_v: true,
            write_kv: true,
        };
        let mut raw_kv_ready = false;
        let mut raw_kv_written = false;
        let mut precomputed_comp_kv = false;
        let mut precomputed_comp_gate = false;
        let mut precomputed_iw = false;
        let mut precomputed_iq = false;
        let done_before = *seq.comp_blocks_done.get(&comp_slot).unwrap_or(&0);
        let will_compress = writes_comp_kv
            && (total_tokens / ratio.max(1)) > done_before
            && layer.attn_comp_wkv.is_some()
            && layer.attn_comp_norm.is_some()
            && layer.indexer_attn_k.is_some()
            && layer.indexer_k_norm.is_some();
        let will_score_csa2 = ratio > 0
            && !seq.shared_sparse_sel.contains_key(&topk_key)
            && ((done_before > 0 && seq.comp_kv_cache.contains_key(&comp_slot)) || will_compress);
        if attn_in_prequant
            && layer.wq_a.linear_prequantized_fwht_q8_1_blocksum(
                dev,
                &scratch.x_q8_qs,
                &scratch.x_q8_scales,
                &scratch.x_q8_sums,
                &qr,
            )
        {
            if writes_raw_kv {
                ExecutionScratch::ensure_gpu_f32(dev, &mut scratch.k, batch * hd);
                ExecutionScratch::ensure_gpu_f32(dev, &mut scratch.v, batch * hd);
                let kv_raw = scratch.k.clone();
                if layer.wkv.linear_prequantized_fwht_q8_1_blocksum(
                    dev,
                    &scratch.x_q8_qs,
                    &scratch.x_q8_scales,
                    &scratch.x_q8_sums,
                    &kv_raw,
                ) {
                    let kv_norm = scratch.v.clone();
                    norm::rms_norm(dev, &kv_raw, &layer.attn_kv_norm, &kv_norm, batch, hd, eps);
                    rope::rope_apply_inplace(dev, &kv_norm, start_pos, batch, 1, hd, mla_rcfg);
                    rope::kv_write_only(
                        dev,
                        &kv_norm,
                        &kv_norm,
                        &seq.gpu_table,
                        &kv.k_layers[l_idx],
                        &kv.v_layers[l_idx],
                        start_pos,
                        batch,
                        1,
                        hd,
                        kv.config.block_size,
                        kv.layer_row_strides[l_idx],
                        kv.config.dtype.is_q8(),
                    );
                    raw_kv_ready = true;
                    raw_kv_written = true;
                }
            }
            if ratio > 0
                && writes_comp_kv
                && let (Some(comp_wkv), Some(_), Some(_), Some(_)) = (
                    &layer.attn_comp_wkv,
                    &layer.attn_comp_norm,
                    &layer.indexer_attn_k,
                    &layer.indexer_k_norm,
                )
            {
                let per_dim_gate = layer
                    .attn_comp_wgate
                    .as_ref()
                    .is_some_and(|w| w.rows() == hd);
                let mut csa_resized = false;
                let st_kv = ensure_seq_map_f32(
                    &mut seq.comp_staging_kv,
                    comp_slot,
                    (start_pos + batch) * hd,
                    max_len * hd,
                    start_pos * hd,
                    &mut csa_resized,
                );
                let st_g = ensure_seq_map_f32(
                    &mut seq.comp_staging_gates,
                    comp_slot,
                    if per_dim_gate {
                        (start_pos + batch) * hd
                    } else {
                        start_pos + batch
                    },
                    if per_dim_gate { max_len * hd } else { max_len },
                    if per_dim_gate {
                        start_pos * hd
                    } else {
                        start_pos
                    },
                    &mut csa_resized,
                );
                if csa_resized {
                    seq.clear_gpu_graphs();
                }
                ExecutionScratch::ensure_gpu_f32(dev, &mut scratch.k, batch * hd);
                let batch_ckv = scratch.k.clone();
                if comp_wkv.linear_prequantized_fwht_q8_1_blocksum(
                    dev,
                    &scratch.x_q8_qs,
                    &scratch.x_q8_scales,
                    &scratch.x_q8_sums,
                    &batch_ckv,
                ) {
                    copy_slice(dev, &batch_ckv, &st_kv, 0, start_pos * hd, batch * hd);
                    precomputed_comp_kv = true;
                }
                if let Some(wgate) = &layer.attn_comp_wgate {
                    ExecutionScratch::ensure_gpu_f32(dev, &mut scratch.v, batch * wgate.rows());
                    let gw = scratch.v.clone();
                    if wgate.linear_prequantized_fwht_q8_1_blocksum(
                        dev,
                        &scratch.x_q8_qs,
                        &scratch.x_q8_scales,
                        &scratch.x_q8_sums,
                        &gw,
                    ) {
                        if per_dim_gate {
                            copy_slice(dev, &gw, &st_g, 0, start_pos * hd, batch * hd);
                        } else {
                            ExecutionScratch::ensure_gpu_f32(dev, &mut scratch.q4_dn_g, batch);
                            mean_cols(dev, &gw, &scratch.q4_dn_g, batch, wgate.rows());
                            copy_slice(dev, &scratch.q4_dn_g, &st_g, 0, start_pos, batch);
                        }
                        precomputed_comp_gate = true;
                    }
                }
            }
            if will_score_csa2 && let Some(i_proj) = &layer.indexer_proj {
                let n_ih = ds.csa2_indexer_heads;
                let idim = ds.csa2_indexer_dim;
                ExecutionScratch::ensure_gpu_f32(dev, &mut scratch.hy4_idx_w, batch * n_ih);
                let iw_buf = scratch.hy4_idx_w.clone();
                if i_proj.linear_prequantized_fwht_q8_1_blocksum(
                    dev,
                    &scratch.x_q8_qs,
                    &scratch.x_q8_scales,
                    &scratch.x_q8_sums,
                    &iw_buf,
                ) {
                    activation::scale_inplace(
                        dev,
                        &iw_buf,
                        batch * n_ih,
                        1.0 / ((idim * n_ih) as f32).sqrt(),
                    );
                    precomputed_iw = true;
                }
            }
        } else {
            // Prefill / non-prequantized path: share ONE FWHT of `normed_in` across `wq_a`,
            // `wkv`, `comp_wkv`, `attn_comp_wgate`, and `indexer_proj` instead of 4-5 separate FWHTs.
            let mut projs: Vec<(&WeightMatrix, GpuBuffer)> = Vec::with_capacity(5);
            projs.push((&layer.wq_a, qr.clone()));
            if writes_raw_kv {
                ExecutionScratch::ensure_gpu_f32(dev, &mut scratch.k, batch * hd);
                ExecutionScratch::ensure_gpu_f32(dev, &mut scratch.v, batch * hd);
                projs.push((&layer.wkv, scratch.k.clone()));
                raw_kv_ready = true;
            }
            let comp_active = ratio > 0
                && writes_comp_kv
                && layer.attn_comp_wkv.is_some()
                && layer.attn_comp_norm.is_some()
                && layer.indexer_attn_k.is_some()
                && layer.indexer_k_norm.is_some();
            let comp_kv_tmp = if comp_active && let Some(comp_wkv) = &layer.attn_comp_wkv {
                ExecutionScratch::ensure_gpu_f32(dev, &mut scratch.hy4_q_pe, batch * hd);
                let b = scratch.hy4_q_pe.clone();
                projs.push((comp_wkv, b.clone()));
                Some(b)
            } else {
                None
            };
            let comp_gate_tmp = if comp_active && let Some(wgate) = &layer.attn_comp_wgate {
                ExecutionScratch::ensure_gpu_f32(
                    dev,
                    &mut scratch.hy4_q_gate,
                    batch * wgate.rows(),
                );
                let b = scratch.hy4_q_gate.clone();
                projs.push((wgate, b.clone()));
                Some((b, wgate.rows()))
            } else {
                None
            };
            let iw_tmp = if will_score_csa2 && let Some(i_proj) = &layer.indexer_proj {
                let n_ih = ds.csa2_indexer_heads;
                ExecutionScratch::ensure_gpu_f32(dev, &mut scratch.hy4_idx_w, batch * n_ih);
                let b = scratch.hy4_idx_w.clone();
                projs.push((i_proj, b.clone()));
                Some(b)
            } else {
                None
            };
            let proj_refs: Vec<(&WeightMatrix, &GpuBuffer)> =
                projs.iter().map(|(m, b)| (*m, b)).collect();
            linear_normed_group(dev, scratch, &normed_in, batch, h, &proj_refs);

            if let Some(batch_ckv) = comp_kv_tmp {
                let mut csa_resized = false;
                let st_kv = ensure_seq_map_f32(
                    &mut seq.comp_staging_kv,
                    comp_slot,
                    (start_pos + batch) * hd,
                    max_len * hd,
                    start_pos * hd,
                    &mut csa_resized,
                );
                if csa_resized {
                    seq.clear_gpu_graphs();
                }
                copy_slice(dev, &batch_ckv, &st_kv, 0, start_pos * hd, batch * hd);
                precomputed_comp_kv = true;
            }
            if let Some((gw, g_rows)) = comp_gate_tmp {
                let per_dim_gate = g_rows == hd;
                let mut csa_resized = false;
                let st_g = ensure_seq_map_f32(
                    &mut seq.comp_staging_gates,
                    comp_slot,
                    if per_dim_gate {
                        (start_pos + batch) * hd
                    } else {
                        start_pos + batch
                    },
                    if per_dim_gate { max_len * hd } else { max_len },
                    if per_dim_gate {
                        start_pos * hd
                    } else {
                        start_pos
                    },
                    &mut csa_resized,
                );
                if csa_resized {
                    seq.clear_gpu_graphs();
                }
                if per_dim_gate {
                    copy_slice(dev, &gw, &st_g, 0, start_pos * hd, batch * hd);
                } else {
                    ExecutionScratch::ensure_gpu_f32(dev, &mut scratch.q4_dn_g, batch);
                    mean_cols(dev, &gw, &scratch.q4_dn_g, batch, g_rows);
                    copy_slice(dev, &scratch.q4_dn_g, &st_g, 0, start_pos, batch);
                }
                precomputed_comp_gate = true;
            }
            if let Some(iw_buf) = iw_tmp {
                let n_ih = ds.csa2_indexer_heads;
                let idim = ds.csa2_indexer_dim;
                activation::scale_inplace(
                    dev,
                    &iw_buf,
                    batch * n_ih,
                    1.0 / ((idim * n_ih) as f32).sqrt(),
                );
                precomputed_iw = true;
            }
        }
        if batch == 1
            && layer.wq_b.supports_fwht_q8_1_dp4a(dev)
            && ds.q_lora_rank.is_multiple_of(32)
            && dev.plane_size_min >= 32
        {
            scratch.ensure_x_q8_1(dev, 1, ds.q_lora_rank);
            norm::rms_norm_fwht_q8_1_blocksum(
                dev,
                &qr,
                &layer.attn_q_a_norm,
                &qr_norm,
                &scratch.x_q8_qs,
                &scratch.x_q8_scales,
                &scratch.x_q8_sums,
                1,
                ds.q_lora_rank,
                eps,
            );
            if !layer.wq_b.linear_prequantized_fwht_q8_1_blocksum(
                dev,
                &scratch.x_q8_qs,
                &scratch.x_q8_scales,
                &scratch.x_q8_sums,
                &q_out,
            ) {
                linear_blocksum(dev, scratch, &layer.wq_b, &qr_norm, &q_out, batch);
            }
            if will_score_csa2 && let Some(iq_b) = &layer.indexer_attn_q_b {
                let n_ih = ds.csa2_indexer_heads;
                let idim = ds.csa2_indexer_dim;
                ExecutionScratch::ensure_gpu_f32(dev, &mut scratch.hy4_idx_q, batch * n_ih * idim);
                let iq_buf = scratch.hy4_idx_q.clone();
                if iq_b.linear_prequantized_fwht_q8_1_blocksum(
                    dev,
                    &scratch.x_q8_qs,
                    &scratch.x_q8_scales,
                    &scratch.x_q8_sums,
                    &iq_buf,
                ) {
                    precomputed_iq = true;
                }
            }
        } else {
            norm::rms_norm(
                dev,
                &qr,
                &layer.attn_q_a_norm,
                &qr_norm,
                batch,
                ds.q_lora_rank,
                eps,
            );
            if will_score_csa2 && let Some(iq_b) = &layer.indexer_attn_q_b {
                let n_ih = ds.csa2_indexer_heads;
                let idim = ds.csa2_indexer_dim;
                ExecutionScratch::ensure_gpu_f32(dev, &mut scratch.hy4_idx_q, batch * n_ih * idim);
                let iq_buf = scratch.hy4_idx_q.clone();
                linear_normed_group(
                    dev,
                    scratch,
                    &qr_norm,
                    batch,
                    ds.q_lora_rank,
                    &[(&layer.wq_b, &q_out), (iq_b, &iq_buf)],
                );
                precomputed_iq = true;
            } else if !npu_prefill.is_some_and(|n| {
                crate::models::npu_bridge::try_linear_m_split_gpu_npu(
                    dev,
                    Some(n),
                    &layer.wq_b,
                    &qr_norm,
                    &q_out,
                    &scratch.partial_scratch,
                    batch,
                    false,
                ) || crate::models::npu_bridge::try_linear_npu(
                    dev,
                    n,
                    &layer.wq_b,
                    &qr_norm,
                    &q_out,
                    batch,
                    false,
                )
            }) {
                linear_blocksum(dev, scratch, &layer.wq_b, &qr_norm, &q_out, batch);
            }
        }
        rope::rope_apply_inplace(dev, &scratch.q, start_pos, batch, local_nh, hd, mla_rcfg);

        // Shared raw KV latent (`K == V` tied in paged KV cache)
        if writes_raw_kv && !raw_kv_written {
            ExecutionScratch::ensure_gpu_f32(dev, &mut scratch.k, batch * hd);
            ExecutionScratch::ensure_gpu_f32(dev, &mut scratch.v, batch * hd);
            let kv_raw = scratch.k.clone();
            if !raw_kv_ready {
                linear_blocksum(dev, scratch, &layer.wkv, &normed_in, &kv_raw, batch);
            }
            let kv_norm = scratch.v.clone();
            norm::rms_norm(dev, &kv_raw, &layer.attn_kv_norm, &kv_norm, batch, hd, eps);
            rope::rope_apply_inplace(dev, &kv_norm, start_pos, batch, 1, hd, mla_rcfg);
            rope::kv_write_only(
                dev,
                &kv_norm,
                &kv_norm,
                &seq.gpu_table,
                &kv.k_layers[l_idx],
                &kv.v_layers[l_idx],
                start_pos,
                batch,
                1,
                hd,
                kv.config.block_size,
                kv.layer_row_strides[l_idx],
                kv.config.dtype.is_q8(),
            );
        }

        // CSA2 Compression + Lightning Indexer
        if ratio > 0
            && writes_comp_kv
            && let (Some(comp_wkv), Some(comp_norm), Some(idx_k), Some(idx_kn)) = (
                &layer.attn_comp_wkv,
                &layer.attn_comp_norm,
                &layer.indexer_attn_k,
                &layer.indexer_k_norm,
            )
        {
            let per_dim_gate = layer
                .attn_comp_wgate
                .as_ref()
                .is_some_and(|w| w.rows() == hd);
            let mut csa_resized = false;
            let st_kv = ensure_seq_map_f32(
                &mut seq.comp_staging_kv,
                comp_slot,
                (start_pos + batch) * hd,
                max_len * hd,
                start_pos * hd,
                &mut csa_resized,
            );
            let st_g = ensure_seq_map_f32(
                &mut seq.comp_staging_gates,
                comp_slot,
                if per_dim_gate {
                    (start_pos + batch) * hd
                } else {
                    start_pos + batch
                },
                if per_dim_gate { max_len * hd } else { max_len },
                if per_dim_gate {
                    start_pos * hd
                } else {
                    start_pos
                },
                &mut csa_resized,
            );
            if csa_resized {
                seq.clear_gpu_graphs();
            }
            if !precomputed_comp_kv {
                ExecutionScratch::ensure_gpu_f32(dev, &mut scratch.k, batch * hd);
                let batch_ckv = scratch.k.clone();
                let normed_in = scratch.normed.clone();
                linear_blocksum(dev, scratch, comp_wkv, &normed_in, &batch_ckv, batch);
                copy_slice(dev, &batch_ckv, &st_kv, 0, start_pos * hd, batch * hd);
            }

            if !precomputed_comp_gate && let Some(wgate) = &layer.attn_comp_wgate {
                let normed_in = scratch.normed.clone();
                ExecutionScratch::ensure_gpu_f32(dev, &mut scratch.v, batch * wgate.rows());
                let gw = scratch.v.clone();
                linear_blocksum(dev, scratch, wgate, &normed_in, &gw, batch);
                if per_dim_gate {
                    copy_slice(dev, &gw, &st_g, 0, start_pos * hd, batch * hd);
                } else {
                    ExecutionScratch::ensure_gpu_f32(dev, &mut scratch.q4_dn_g, batch);
                    mean_cols(dev, &gw, &scratch.q4_dn_g, batch, wgate.rows());
                    copy_slice(dev, &scratch.q4_dn_g, &st_g, 0, start_pos, batch);
                }
            }

            let done = *seq.comp_blocks_done.get(&comp_slot).unwrap_or(&0);
            let n_comp = total_tokens / ratio;
            if n_comp > done {
                let max_comp = max_len.div_ceil(ratio).max(1);
                let mut csa_comp_resized = false;
                let comp_kv_buf = ensure_seq_map_f32(
                    &mut seq.comp_kv_cache,
                    comp_slot,
                    n_comp * hd,
                    max_comp * hd,
                    done * hd,
                    &mut csa_comp_resized,
                );
                let comp_ik_buf = ensure_seq_map_f32(
                    &mut seq.comp_ik_cache,
                    comp_slot,
                    n_comp * ds.csa2_indexer_dim,
                    max_comp * ds.csa2_indexer_dim,
                    done * ds.csa2_indexer_dim,
                    &mut csa_comp_resized,
                );
                if csa_comp_resized {
                    seq.clear_gpu_graphs();
                }
                ExecutionScratch::ensure_gpu_f32(dev, &mut scratch.hy4_latent_in, n_comp * hd);
                let raw_comp = scratch.hy4_latent_in.clone();
                if per_dim_gate {
                    indexer::csa2_compress_block_perdim(
                        dev,
                        &st_kv,
                        &st_g,
                        &raw_comp,
                        done,
                        n_comp - done,
                        ratio,
                        hd,
                    );
                } else {
                    indexer::csa2_compress_block(
                        dev,
                        &st_kv,
                        &st_g,
                        &raw_comp,
                        done,
                        n_comp - done,
                        ratio,
                        hd,
                    );
                }
                let new_cnt = n_comp - done;
                ExecutionScratch::ensure_gpu_f32(dev, &mut scratch.hy4_latent_out, new_cnt * hd);
                ExecutionScratch::ensure_gpu_f32(dev, &mut scratch.hy4_q_nope, new_cnt * hd);
                let new_slice = scratch.hy4_latent_out.clone();
                let new_norm = scratch.hy4_q_nope.clone();
                copy_slice(dev, &raw_comp, &new_slice, done * hd, 0, new_cnt * hd);
                norm::rms_norm(dev, &new_slice, comp_norm, &new_norm, new_cnt, hd, eps);

                // Project indexer K from RoPE-free normalized compressed latent, then RoPE both
                ExecutionScratch::ensure_gpu_f32(
                    dev,
                    &mut scratch.hy4_idx_iv,
                    new_cnt * ds.csa2_indexer_dim,
                );
                ExecutionScratch::ensure_gpu_f32(
                    dev,
                    &mut scratch.hy4_idx_k,
                    new_cnt * ds.csa2_indexer_dim,
                );
                let ik_raw = scratch.hy4_idx_iv.clone();
                let ik_norm = scratch.hy4_idx_k.clone();
                linear_blocksum(dev, scratch, idx_k, &new_norm, &ik_raw, new_cnt);
                norm::rms_norm(
                    dev,
                    &ik_raw,
                    idx_kn,
                    &ik_norm,
                    new_cnt,
                    ds.csa2_indexer_dim,
                    eps,
                );

                // Apply block-strided RoPE 100% on GPU for both `ik_norm` and `new_norm`
                let idim = ds.csa2_indexer_dim;
                let ik_rcfg = rope::RopeConfig {
                    rot_dim: rot_dim.min(idim),
                    rope_offset: idim.saturating_sub(rot_dim),
                    theta: layer_rope_theta,
                    neox: cfg.rope_neox,
                    inverse: false,
                    custom_freqs: None,
                    v_rms_norm: false,
                    tie_k_v: true,
                    write_kv: false,
                };
                rope::rope_apply_inplace_strided(
                    dev,
                    &ik_norm,
                    done * ratio,
                    ratio,
                    new_cnt,
                    1,
                    idim,
                    ik_rcfg,
                );
                let ck_rcfg = rope::RopeConfig {
                    rot_dim,
                    rope_offset: n_nope,
                    ..ik_rcfg
                };
                rope::rope_apply_inplace_strided(
                    dev,
                    &new_norm,
                    done * ratio,
                    ratio,
                    new_cnt,
                    1,
                    hd,
                    ck_rcfg,
                );
                copy_slice(dev, &new_norm, &comp_kv_buf, 0, done * hd, new_cnt * hd);
                copy_slice(dev, &ik_norm, &comp_ik_buf, 0, done * idim, new_cnt * idim);
                seq.comp_blocks_done.insert(comp_slot, n_comp);
            }
        }

        let n_comp_avail = *seq.comp_blocks_done.get(&comp_slot).unwrap_or(&0);

        if ratio > 0 && n_comp_avail > 0 && seq.comp_kv_cache.contains_key(&comp_slot) {
            let (sel_comp_buf, sel_cnt_buf, max_sel_comp) = if let Some(cached) =
                seq.shared_sparse_sel.get(&topk_key)
            {
                cached.clone()
            } else {
                let iq_b = layer.indexer_attn_q_b.as_ref().unwrap();
                let i_proj = layer.indexer_proj.as_ref().unwrap();
                let n_ih = ds.csa2_indexer_heads;
                let idim = ds.csa2_indexer_dim;
                ExecutionScratch::ensure_gpu_f32(dev, &mut scratch.hy4_idx_q, batch * n_ih * idim);
                ExecutionScratch::ensure_gpu_f32(dev, &mut scratch.hy4_idx_w, batch * n_ih);
                ExecutionScratch::ensure_gpu_f32(
                    dev,
                    &mut scratch.hy4_idx_scores,
                    batch * n_comp_avail,
                );
                let iq_buf = scratch.hy4_idx_q.clone();
                let iw_buf = scratch.hy4_idx_w.clone();
                let sbuf = scratch.hy4_idx_scores.clone();
                let normed_in = scratch.normed.clone();
                if !precomputed_iq {
                    linear_blocksum(dev, scratch, iq_b, &qr_norm, &iq_buf, batch);
                }
                let iq_rcfg = rope::RopeConfig {
                    rot_dim: rot_dim.min(idim),
                    rope_offset: idim.saturating_sub(rot_dim),
                    theta: layer_rope_theta,
                    neox: cfg.rope_neox,
                    inverse: false,
                    custom_freqs: None,
                    v_rms_norm: false,
                    tie_k_v: true,
                    write_kv: false,
                };
                rope::rope_apply_inplace(dev, &iq_buf, start_pos, batch, n_ih, idim, iq_rcfg);

                if !precomputed_iw {
                    linear_blocksum(dev, scratch, i_proj, &normed_in, &iw_buf, batch);
                    activation::scale_inplace(
                        dev,
                        &iw_buf,
                        batch * n_ih,
                        1.0 / ((idim * n_ih) as f32).sqrt(),
                    );
                }

                let ik_comp = seq.comp_ik_cache.get(&comp_slot).unwrap();
                indexer::csa2_lightning_score(
                    dev,
                    &iq_buf,
                    ik_comp,
                    &iw_buf,
                    &sbuf,
                    batch,
                    start_pos,
                    n_ih,
                    idim,
                    n_comp_avail,
                    ratio,
                    local_win,
                );
                let k_sel = ds.csa2_top_k.min(n_comp_avail).max(1);
                let (sel_ids_buf, sel_cnts_buf) =
                    seq.ensure_sparse_sel_buffers(dev, topk_key, batch * k_sel, batch);
                indexer::csa2_select_topk(
                    dev,
                    &sbuf,
                    &sel_ids_buf,
                    &sel_cnts_buf,
                    batch,
                    n_comp_avail,
                    k_sel,
                    ds.csa2_cand_block_size,
                    ds.csa2_cand_topk_blocks,
                );
                let entry = (sel_ids_buf, sel_cnts_buf, k_sel);
                seq.shared_sparse_sel.insert(topk_key, entry.clone());
                entry
            };

            let comp_kv = seq.comp_kv_cache.get(&comp_slot).unwrap();
            attention::csa2_flash_attention_with_split(
                dev,
                &scratch.q,
                &seq.gpu_table,
                &kv.k_layers[l_idx],
                comp_kv,
                &sel_comp_buf,
                &sel_cnt_buf,
                &scratch.attn_out,
                Some(&scratch.attn_split_out),
                start_pos,
                batch,
                local_nh,
                hd,
                kv.config.block_size,
                kv.layer_row_strides[l_idx],
                max_sel_comp,
                kv.config.dtype.is_q8(),
                attention::AttnConfig {
                    scale: attn_scale,
                    window_size: local_win,
                    sinks: layer.attn_sinks.as_ref(),
                },
            );
        } else if batch == 1
            && hd == 512
            && local_nh.is_multiple_of(2)
            && dev.has_fixed_plane_dim(32)
        {
            attention::tied_flash_attention_512_with_split(
                dev,
                &scratch.q,
                &seq.gpu_table,
                &kv.k_layers[l_idx],
                &scratch.attn_out,
                Some(&scratch.attn_split_out),
                start_pos,
                local_nh,
                kv.config.block_size,
                kv.layer_row_strides[l_idx],
                kv.config.dtype.is_q8(),
                attention::AttnConfig {
                    scale: attn_scale,
                    window_size: local_win,
                    sinks: layer.attn_sinks.as_ref(),
                },
            );
        } else {
            attention::flash_attention_ex_with_split(
                dev,
                &scratch.q,
                &seq.gpu_table,
                &kv.k_layers[l_idx],
                &kv.v_layers[l_idx],
                &scratch.attn_out,
                Some(&scratch.attn_split_out),
                start_pos,
                batch,
                local_nh,
                1,
                hd,
                kv.config.block_size,
                kv.layer_row_strides[l_idx],
                kv.config.dtype.is_q8(),
                attention::AttnConfig {
                    scale: attn_scale,
                    window_size: local_win,
                    sinks: layer.attn_sinks.as_ref(),
                },
            );
        }

        // Inverse RoPE (derope) + grouped low-rank output projection (wo_a -> wo_b)
        let mut derope_cfg = mla_rcfg;
        derope_cfg.inverse = true;
        rope::rope_apply_inplace(
            dev,
            &scratch.attn_out,
            start_pos,
            batch,
            local_nh,
            hd,
            derope_cfg,
        );

        let local_ng = ds.o_groups.max(1) / tp_ws.max(1);
        let g_rank = ds.o_group_rank;
        let g_in = (local_nh / local_ng.max(1)) * hd;
        ExecutionScratch::ensure_gpu_f32(dev, &mut scratch.hy4_q_abs, batch * local_ng * g_rank);
        ExecutionScratch::ensure_gpu_f32(dev, &mut scratch.k, batch * g_in);
        ExecutionScratch::ensure_gpu_f32(dev, &mut scratch.v, batch * g_rank);
        let oa_all = scratch.hy4_q_abs.clone();
        let g_in_buf = scratch.k.clone();
        let g_out_buf = scratch.v.clone();
        let wo_a_uprog_b1 = batch == 1
            && g_in.is_multiple_of(32)
            && dev.supports_native_dp4a
            && dev.supports_f16
            && dev.plane_size_min >= 16
            && layer
                .wo_a
                .iter()
                .take(local_ng)
                .all(|w| matches!(w, WeightMatrix::UProg24 { plane_hi, plane_lo, .. } if plane_hi.len.is_multiple_of(2) && plane_lo.len.is_multiple_of(2)));
        if wo_a_uprog_b1 {
            scratch.ensure_x_q8_1(dev, 1, local_ng * g_in);
        }
        let can_graph_wo = batch == 1
            && dev.supports_graph_capture()
            && dsv41_graph_enabled
            && !seq.gpu_graph_disabled
            && !env_prof
            && !sync_prof
            && scoped.is_none();
        let (rc, rn) = if res_alt {
            (&next_streams, &res_base)
        } else {
            (&res_base, &next_streams)
        };
        let run_wo_proj = |scratch: &mut ExecutionScratch| -> Result<()> {
            if local_ng == 1
                && let Some(wo_g) = layer.wo_a.first()
            {
                let attn_out_buf = scratch.attn_out.clone();
                linear_blocksum(dev, scratch, wo_g, &attn_out_buf, &oa_all, batch);
            } else if wo_a_uprog_b1 {
                let total_in = local_ng * g_in;
                let blks_per_grp = g_in / 32;
                crate::kernels::quant::fwht_rows_block32_q8_1_blocksum(
                    dev,
                    &scratch.attn_out,
                    &scratch.x_q8_qs,
                    &scratch.x_q8_scales,
                    &scratch.x_q8_sums,
                    total_in,
                );
                for (g, wo_g) in layer.wo_a.iter().enumerate().take(local_ng) {
                    wo_g.linear_prequantized_fwht_q8_1_blocksum_offset(
                        dev,
                        &scratch.x_q8_qs,
                        &scratch.x_q8_scales,
                        &scratch.x_q8_sums,
                        &oa_all,
                        g * blks_per_grp,
                        g * g_rank,
                    );
                }
            } else {
                for (g, wo_g) in layer.wo_a.iter().enumerate().take(local_ng) {
                    extract_strided_cols(
                        dev,
                        &scratch.attn_out,
                        &g_in_buf,
                        batch,
                        local_nh * hd,
                        g * g_in,
                        g_in,
                    );
                    linear_blocksum(dev, scratch, wo_g, &g_in_buf, &g_out_buf, batch);
                    scatter_strided_cols(
                        dev,
                        &g_out_buf,
                        &oa_all,
                        batch,
                        local_ng * g_rank,
                        g * g_rank,
                        g_rank,
                    );
                }
            }
            if !npu_prefill.is_some_and(|n| {
                crate::models::npu_bridge::try_linear_m_split_gpu_npu(
                    dev,
                    Some(n),
                    &layer.wo_b,
                    &oa_all,
                    &block_out,
                    &scratch.partial_scratch,
                    batch,
                    false,
                ) || crate::models::npu_bridge::try_linear_npu(
                    dev,
                    n,
                    &layer.wo_b,
                    &oa_all,
                    &block_out,
                    batch,
                    false,
                )
            }) {
                linear_blocksum(dev, scratch, &layer.wo_b, &oa_all, &block_out, batch);
            }
            if tp_dist.is_none() {
                hyperconn::dsv41_mhc_post_with_peer(
                    dev, &block_out, None, rc, &attn_post, &attn_comb, rn, batch, hc, h,
                );
            }
            Ok(())
        };
        if can_graph_wo {
            let gkey_wo = 0x14000usize | ((res_alt as usize) << 12) | l_idx;
            let _ = crate::models::arch::graph::run_or_capture_gpu_graph_no_seq(
                dev,
                seq,
                scratch,
                &format!("deepseek41 wo L{l_idx}"),
                gkey_wo,
                run_wo_proj,
            )?;
        } else {
            run_wo_proj(scratch)?;
        }
        #[cfg(all(feature = "hip", target_os = "linux"))]
        let use_prefill_quant_tp = batch >= 64
            && (batch * h).is_multiple_of(32)
            && crate::kernels::hiprtc::dist_prefill_quant_mode()
                != crate::kernels::hiprtc::DistPrefillQuantMode::Off;
        #[cfg(not(all(feature = "hip", target_os = "linux")))]
        let use_prefill_quant_tp = false;
        #[cfg(all(feature = "hip", target_os = "linux"))]
        let fused_ok = if !sync_prof
            && !use_prefill_quant_tp
            && let Some(d) = tp_dist
        {
            match crate::kernels::hiprtc::try_dist_exchange_bf16_dsv41_mhc_post_hip(
                dev, &d.comm, &block_out, rc, &attn_post, &attn_comb, rn, batch, hc, h,
            ) {
                Ok(Some(true)) => true,
                Ok(Some(false)) | Ok(None) => false,
                Err(e) => return Err(crate::models::config::ModelError::Unsupported(e)),
            }
        } else {
            false
        };
        #[cfg(not(all(feature = "hip", target_os = "linux")))]
        let fused_ok = false;
        let comm_attn_ms = if tp_dist.is_none() {
            // Already executed (and graph-captured when enabled) inside `run_wo_proj`.
            res_alt = !res_alt;
            0.0
        } else if fused_ok {
            res_alt = !res_alt;
            0.0
        } else if use_prefill_quant_tp && tp_dist.is_some() {
            let t_comm_attn = sync_prof.then(|| {
                let _ = dev.sync();
                Instant::now()
            });
            crate::models::arch::dist_ops::tp_allreduce_f32_inplace(
                dev,
                tp_dist,
                &block_out,
                &mut scratch.mm_comm_bf16_tx,
                &mut scratch.mm_comm_bf16_rx,
                &mut scratch.mm_comm_bf16_tx_host,
                batch * h,
            )?;
            let ms = t_comm_attn.map_or(0.0, |t| {
                let _ = dev.sync();
                t.elapsed().as_secs_f64() * 1e3
            });
            hyperconn::dsv41_mhc_post_with_peer(
                dev, &block_out, None, rc, &attn_post, &attn_comb, rn, batch, hc, h,
            );
            res_alt = !res_alt;
            ms
        } else {
            let t_comm_attn = sync_prof.then(|| {
                let _ = dev.sync();
                Instant::now()
            });
            let peer = crate::models::arch::dist_ops::tp_exchange_f32(
                dev,
                tp_dist,
                &block_out,
                &mut scratch.mm_comm_bf16_tx,
                &mut scratch.mm_comm_bf16_rx,
                &mut scratch.mm_comm_bf16_tx_host,
                batch * h,
            )?;
            let ms = t_comm_attn.map_or(0.0, |t| {
                let _ = dev.sync();
                t.elapsed().as_secs_f64() * 1e3
            });
            hyperconn::dsv41_mhc_post_with_peer(
                dev, &block_out, peer, rc, &attn_post, &attn_comb, rn, batch, hc, h,
            );
            res_alt = !res_alt;
            ms
        };
        if sync_prof {
            let _ = dev.sync();
        }
        let attn_ms = t_attn.elapsed().as_secs_f64() * 1e3;
        let t_ffn = Instant::now();

        // Single-pass mHC FFN sublayer
        let ffn_in_prequant = batch == 1 && h.is_multiple_of(32) && dev.has_fixed_plane_dim(32);
        let can_graph_ffn = (batch == 1
            && dev.supports_graph_capture()
            && dsv41_graph_enabled
            && !seq.gpu_graph_disabled
            && !env_prof
            && !sync_prof
            && scoped.is_none()
            && matches!(
                &layer.ffn,
                FrontierFfnWeights::PackedMoe {
                    gate,
                    up,
                    down,
                    ..
                } if !matches!(gate, crate::models::arch::PackedMoeProj::HostSpilled(_))
                    && !matches!(up, crate::models::arch::PackedMoeProj::HostSpilled(_))
                    && !matches!(down, crate::models::arch::PackedMoeProj::HostSpilled(_))
            ))
            || (batch == 1
                && dev.supports_graph_capture()
                && dsv41_graph_enabled
                && !seq.gpu_graph_disabled
                && !env_prof
                && !sync_prof
                && scoped.is_none()
                && matches!(&layer.ffn, FrontierFfnWeights::Dense { .. }));
        let rc = if res_alt { &next_streams } else { &res_base };
        let run_ffn_sublayer = |scratch: &mut ExecutionScratch,
                                moe_prof: Option<&mut crate::models::arch::PackedMoeProf>|
         -> Result<()> {
            gpu_mhc_mixes_into(
                dev,
                rc,
                &layer.ffn_mhc,
                batch,
                hc,
                h,
                eps,
                ds.hc_eps,
                ds.hc_sinkhorn_iters,
                scratch,
                &ffn_pre,
                &ffn_post,
                &ffn_comb,
            );
            if ffn_in_prequant {
                scratch.ensure_x_q8_1(dev, 1, h);
                #[cfg(all(feature = "hip", target_os = "linux"))]
                let fused_pre = crate::kernels::hiprtc::try_dsv41_mhc_pre_rms_norm_fwht_q8_1(
                    dev,
                    rc,
                    &attn_pre,
                    &layer.ffn_norm,
                    &cur,
                    &scratch.normed,
                    &scratch.x_q8_qs,
                    &scratch.x_q8_scales,
                    &scratch.x_q8_sums,
                    hc,
                    h,
                    eps,
                );
                #[cfg(not(all(feature = "hip", target_os = "linux")))]
                let fused_pre = false;
                if !fused_pre {
                    hyperconn::dsv41_mhc_pre(dev, rc, &attn_pre, &cur, batch, hc, h);
                    norm::rms_norm_fwht_q8_1_blocksum(
                        dev,
                        &cur,
                        &layer.ffn_norm,
                        &scratch.normed,
                        &scratch.x_q8_qs,
                        &scratch.x_q8_scales,
                        &scratch.x_q8_sums,
                        1,
                        h,
                        eps,
                    );
                }
            } else {
                hyperconn::dsv41_mhc_pre(dev, rc, &attn_pre, &cur, batch, hc, h);
                norm::rms_norm(dev, &cur, &layer.ffn_norm, &scratch.normed, batch, h, eps);
            }
            let ffn_in = scratch.normed.clone();
            crate::models::arch::gpu_forward_ffn_with_npu(
                dev,
                cfg,
                &layer.ffn,
                &ffn_in,
                None,
                &block_out,
                batch,
                scratch,
                ffn_in_prequant,
                moe_prof,
                npu_prefill,
            )?;
            Ok(())
        };
        if can_graph_ffn {
            let gkey = 0x10000usize | ((res_alt as usize) << 12) | l_idx;
            let _ = crate::models::arch::graph::run_or_capture_gpu_graph_no_seq(
                dev,
                seq,
                scratch,
                &format!("deepseek41 L{l_idx}"),
                gkey,
                |scratch| run_ffn_sublayer(scratch, None),
            )?;
        } else {
            run_ffn_sublayer(scratch, env_prof.then_some(&mut moe_prof))?;
        }
        let (rc_p, rn_p) = if res_alt {
            (&next_streams, &res_base)
        } else {
            (&res_base, &next_streams)
        };
        #[cfg(all(feature = "hip", target_os = "linux"))]
        let fused_ffn_ok = if !sync_prof
            && !use_prefill_quant_tp
            && let Some(d) = tp_dist
        {
            match crate::kernels::hiprtc::try_dist_exchange_bf16_dsv41_mhc_post_hip(
                dev, &d.comm, &block_out, rc_p, &ffn_post, &ffn_comb, rn_p, batch, hc, h,
            ) {
                Ok(Some(true)) => true,
                Ok(Some(false)) | Ok(None) => false,
                Err(e) => return Err(crate::models::config::ModelError::Unsupported(e)),
            }
        } else {
            false
        };
        #[cfg(not(all(feature = "hip", target_os = "linux")))]
        let fused_ffn_ok = false;
        let comm_ffn_ms = if fused_ffn_ok {
            res_alt = !res_alt;
            0.0
        } else if use_prefill_quant_tp && tp_dist.is_some() {
            let t_comm_ffn = sync_prof.then(|| {
                let _ = dev.sync();
                Instant::now()
            });
            crate::models::arch::dist_ops::tp_allreduce_f32_inplace(
                dev,
                tp_dist,
                &block_out,
                &mut scratch.mm_comm_bf16_tx,
                &mut scratch.mm_comm_bf16_rx,
                &mut scratch.mm_comm_bf16_tx_host,
                batch * h,
            )?;
            let ms = t_comm_ffn.map_or(0.0, |t| {
                let _ = dev.sync();
                t.elapsed().as_secs_f64() * 1e3
            });
            hyperconn::dsv41_mhc_post_with_peer(
                dev, &block_out, None, rc_p, &ffn_post, &ffn_comb, rn_p, batch, hc, h,
            );
            res_alt = !res_alt;
            ms
        } else {
            let t_comm_ffn = sync_prof.then(|| {
                let _ = dev.sync();
                Instant::now()
            });
            let peer = crate::models::arch::dist_ops::tp_exchange_f32(
                dev,
                tp_dist,
                &block_out,
                &mut scratch.mm_comm_bf16_tx,
                &mut scratch.mm_comm_bf16_rx,
                &mut scratch.mm_comm_bf16_tx_host,
                batch * h,
            )?;
            let ms = t_comm_ffn.map_or(0.0, |t| {
                let _ = dev.sync();
                t.elapsed().as_secs_f64() * 1e3
            });
            hyperconn::dsv41_mhc_post_with_peer(
                dev, &block_out, peer, rc_p, &ffn_post, &ffn_comb, rn_p, batch, hc, h,
            );
            res_alt = !res_alt;
            ms
        };
        has_pre_prev = true;
        if batch > 1
            && let Some(stride) = batch_sync_stride
            && (l_idx + 1).is_multiple_of(stride)
        {
            let _ = dev.sync();
        }
        if sync_prof {
            let _ = dev.sync();
        }
        let ffn_ms = t_ffn.elapsed().as_secs_f64() * 1e3;
        if env_prof {
            sum_mhc_engram_ms += mhc_engram_ms;
            sum_attn_ms += (attn_ms - comm_attn_ms).max(0.0);
            sum_comm_attn_ms += comm_attn_ms;
            sum_ffn_ms += (ffn_ms - comm_ffn_ms).max(0.0);
            sum_comm_ffn_ms += comm_ffn_ms;
        }
        if let Some(sc) = scoped.as_mut() {
            let launches = dev.launch_count().saturating_sub(l_start_launches);
            let comm_ms = comm_attn_ms + comm_ffn_ms;
            let layer_active_bytes = layer.gpu_bytes(cfg.n_experts_used);
            sc.profile.active_bytes += layer_active_bytes;
            sc.profile.layers.push(LayerOpBreakdown {
                layer_idx: l_idx,
                layer_kind: "dsv41".to_owned(),
                total_ms: t_layer.elapsed().as_secs_f64() * 1e3,
                attn_norm_qkv_ms: mhc_engram_ms,
                attn_ms: (attn_ms - comm_attn_ms).max(0.0),
                ffn_or_moe_ms: (ffn_ms - comm_ffn_ms).max(0.0),
                comm_ms,
                kernel_launches: launches,
                active_bytes: layer_active_bytes,
                ..Default::default()
            });
        }
    }

    // Collapse residual streams using last FFN's pre_prev -> output_norm -> lm_head
    let t_lm_head = env_prof.then(|| {
        let _ = dev.sync();
        Instant::now()
    });
    if has_pre_prev {
        let rc = if res_alt { &next_streams } else { &res_base };
        hyperconn::dsv41_mhc_pre(dev, rc, &ffn_pre, &cur, batch, hc, h);
    }
    let run_lm_head = scoped.as_deref().is_none_or(|sc| sc.opts.run_lm_head);
    if run_lm_head {
        let k = verify_k.clamp(1, batch);
        ExecutionScratch::ensure_gpu_f32(dev, &mut scratch.x, k * h);
        ExecutionScratch::ensure_gpu_f32(dev, &mut scratch.normed, k * h);
        let last_h = scratch.x.clone();
        copy_slice(dev, &cur, &last_h, (batch - k) * h, 0, k * h);
        if k == 1
            && batch == 1
            && output_head.supports_fwht_q8_1_dp4a(dev)
            && h.is_multiple_of(32)
            && scratch.x_q8_qs.len >= (h / 4).next_multiple_of(4)
            && scratch.x_q8_scales.len >= h / 32
            && scratch.x_q8_sums.len >= h / 32
        {
            norm::rms_norm_fwht_q8_1_blocksum(
                dev,
                &last_h,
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
                &scratch.logits,
            );
        } else {
            norm::rms_norm(dev, &last_h, output_norm, &scratch.normed, k, h, eps);
            let logits_buf = if k == 1 {
                scratch.logits.clone()
            } else {
                scratch.ensure_verify_logits(dev, k, output_head.rows());
                scratch.verify_logits.clone()
            };
            output_head.linear_with_q8_1_blocksum(
                dev,
                &scratch.normed,
                &logits_buf,
                &scratch.partial_scratch,
                &scratch.x_q8_qs,
                &scratch.x_q8_scales,
                &scratch.x_q8_sums,
                k,
            );
        }
    }

    seq.seq_len = start_pos + batch;
    seq.token_history.extend_from_slice(tokens);
    if let Some(t_lh) = t_lm_head {
        let _ = dev.sync();
        let lm_head_ms = t_lh.elapsed().as_secs_f64() * 1e3;
        let total_ms = t_total_start.elapsed().as_secs_f64() * 1e3;
        let total_launches = dev.launch_count().saturating_sub(launches_total_start);
        let ffn_kind = match &weights.layers[0].ffn {
            FrontierFfnWeights::PackedMoe {
                gate,
                up,
                down,
                d_ff_local,
                ..
            } => {
                let tag = |p: &crate::models::arch::PackedMoeProj| match p {
                    crate::models::arch::PackedMoeProj::UProg24 { .. } => "UProg24",
                    crate::models::arch::PackedMoeProj::U3Sliced { .. } => "U3Sliced",
                    crate::models::arch::PackedMoeProj::U2I8 { .. } => "U2I8",
                    crate::models::arch::PackedMoeProj::Q8_0SoA { .. } => "Q8_0SoA",
                    crate::models::arch::PackedMoeProj::F32 { .. } => "F32",
                    _ => "Other",
                };
                format!(
                    "g={} u={} d={} dff_loc={} k={}",
                    tag(gate),
                    tag(up),
                    tag(down),
                    d_ff_local,
                    cfg.n_experts_used
                )
            }
            _ => "non-packed".to_owned(),
        };
        eprintln!(
            "[dsv41-prof] step=4 total={total_ms:.2}ms mhc_engram={sum_mhc_engram_ms:.2}ms attn={sum_attn_ms:.2}ms comm_attn={sum_comm_attn_ms:.2}ms ffn_moe={sum_ffn_ms:.2}ms (router={:.2}ms shexp={:.2}ms s1={:.2}ms s2={:.2}ms) comm_ffn={sum_comm_ffn_ms:.2}ms lm_head={lm_head_ms:.2}ms launches={total_launches} {ffn_kind}",
            moe_prof.router_ms, moe_prof.shexp_ms, moe_prof.moe_s1_ms, moe_prof.moe_s2_ms
        );
    }
    if let Some(sc) = scoped {
        if sc.opts.sync_profile {
            let _ = dev.sync();
        }
        sc.profile.active_bytes += output_head.gpu_bytes();
        sc.profile.total_ms = t_total_start.elapsed().as_secs_f64() * 1e3;
        sc.profile.total_kernel_launches = dev.launch_count().saturating_sub(launches_total_start);
    }
    Ok(())
}
