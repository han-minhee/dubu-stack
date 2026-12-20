#[allow(unused_imports)]
use super::*;

#[allow(unused_imports)]
use crate::arch::{
    CpuFrontierFfn, FrontierFfnWeights, HostEmbeddingTable, add_into, copy_slice, cpu_forward_ffn,
    cpu_gelu_tanh, cpu_load_frontier_ffn, cpu_load_matrix, cpu_load_opt_matrix,
    cpu_load_opt_matrix_any, cpu_load_opt_vec_any, cpu_load_vec_any, cpu_matmul, cpu_rms_norm,
    cpu_rms_norm_no_weight, cpu_rope_ex, dist_exchange_gpu_bf16_peer, dist_pp_recv_residual,
    dist_pp_send_residual, dist_tp_allreduce_gpu_inplace, load_frontier_ffn_weights,
    load_opt_matrix, load_opt_matrix_any, load_opt_vec, load_opt_vec_any, load_vec, load_vec_any,
    mul_broadcast_row,
};
#[allow(unused_imports)]
use crate::config::{ModelConfig, ModelError, Result};
#[allow(unused_imports)]
use crate::dist::DistContext;
#[allow(unused_imports)]
use crate::scope::{LayerOpBreakdown, ScopedRunControl};
#[allow(unused_imports)]
use crate::scratch::{ExecutionScratch, WeightMatrix};
#[allow(unused_imports)]
use crate::weights::{
    LoadOptions, PreparedTensor, load_shard_matrix, load_shard_opt_matrix, load_shard_opt_vec,
    load_shard_vec, matrix_q8_0_repack_byte_sizes_tp, prepare_matrix_tp_into,
    prepare_qkv_or_merge_tp_into, qkv_q8_0_repack_byte_sizes_tp, read_f32_vector, upload_matrix,
};
#[allow(unused_imports)]
use dubu_core::DubuShardFile;
#[allow(unused_imports)]
use dubu_dist::CommBackend;
#[allow(unused_imports)]
use dubu_gguf::GgufFile;
#[allow(unused_imports)]
use dubu_kernels::{
    GpuBuffer, UmaDevice, activation, attention, gemv, norm, rope, uma_quant_kernels,
};
#[allow(unused_imports)]
use dubu_kv::{PagedKvCache, SequenceKv};
#[allow(unused_imports)]
use std::time::Instant;

#[derive(Debug, Clone, Default)]
pub struct Gemma4DecodeProfile {
    pub embed_and_ple_init_ms: f64,
    pub qkv_proj_ms: f64,
    pub rope_kv_ms: f64,
    pub flash_attn_ms: f64,
    pub o_proj_ms: f64,
    pub ffn_ms: f64,
    pub ple_layer_ms: f64,
    pub lm_head_ms: f64,
    pub total_ms: f64,
    pub kernel_launches: u64,
}

/// Synchronized per-operator GPU profile for Gemma 4 decoding (`batch=1`) or prefill (`batch>1`).
#[allow(clippy::too_many_arguments)]
pub fn gpu_profile_gemma4_batch(
    dev: &UmaDevice,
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
) -> Result<Gemma4DecodeProfile> {
    gpu_profile_gemma4_batch_dist(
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

/// Synchronized per-operator GPU profile for Gemma 4 with optional distributed TP context.
#[allow(clippy::too_many_arguments)]
pub fn gpu_profile_gemma4_batch_dist(
    dev: &UmaDevice,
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
    dist: Option<&DistContext>,
) -> Result<Gemma4DecodeProfile> {
    use std::time::Instant;
    let tp_dist = dist.filter(|d| d.is_tp());
    let tp_ws = tp_dist.map_or(1, DistContext::world_size);
    let local_vocab = tp_dist
        .filter(|d| d.vocab_sharded)
        .map_or(cfg.vocab_size, |d| d.local_vocab);
    let mut prof = Gemma4DecodeProfile::default();
    dev.reset_launch_count();
    let batch = tokens.len();
    let h = cfg.hidden_size;
    let eps = cfg.rms_norm_eps;
    let g4 = &cfg.frontier.gemma4;
    kv.ensure_capacity(dev, seq, start_pos + batch)?;
    dev.sync()?;
    let t_total = Instant::now();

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

    let t0 = Instant::now();
    token_embd.embed_gather_tokens(dev, tokens, &scratch.residual);
    activation::scale_inplace(dev, &scratch.residual, batch * h, g4.embed_scale);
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
    dev.sync()?;
    prof.embed_and_ple_init_ms = t0.elapsed().as_secs_f64() * 1000.0;

    let shared_start = cfg.n_layers.saturating_sub(g4.n_kv_shared_layers);
    let can_prune_shared = batch > 1
        && g4.n_kv_shared_layers > 0
        && shared_start < cfg.n_layers
        && weights.layers[shared_start..]
            .iter()
            .all(|l| !l.has_kv_write);
    let mut cur_batch = batch;
    let mut cur_start_pos = start_pos;
    let use_dp4a = crate::scratch::use_dp4a_gemv(dev);
    let mut cur_tok_offset = 0usize;
    let mut pre_normed_ready = false;
    let mut pre_q8_1_ready = false;

    for (local_l_idx, layer) in weights.layers.iter().enumerate() {
        let l_idx = weights.layer_offset + local_l_idx;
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

        let tq = Instant::now();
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
        if let Some(wqkv) = &layer.wqkv {
            if !(cur_batch == 1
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
                        ))))
            {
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
        } else {
            let mut fused_qk = false;
            if layer.has_kv_write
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
            let qkv_fwht = !fused_qk
                && (cur_batch > 1 || !use_dp4a)
                && layer
                    .wq
                    .as_ref()
                    .is_some_and(WeightMatrix::expects_fwht_input);
            let qkv_rot_owned = if qkv_fwht {
                let needed = cur_batch * h;
                if scratch.partial_scratch.len >= needed {
                    uma_quant_kernels::fwht_rows_block32(
                        dev,
                        &scratch.normed,
                        &scratch.partial_scratch,
                        needed,
                    );
                    None
                } else {
                    let buf = dev.empty_f32(needed);
                    uma_quant_kernels::fwht_rows_block32(dev, &scratch.normed, &buf, needed);
                    Some(buf)
                }
            } else {
                None
            };
            let qkv_rot = qkv_rot_owned.as_ref().unwrap_or(&scratch.partial_scratch);
            linear_qkv_sep_blocksum(
                dev,
                layer,
                scratch,
                fused_qk,
                qkv_fwht,
                qkv_rot,
                pre_fwht_q8_1_ready,
                cur_batch,
            );
        }
        dev.sync()?;
        prof.qkv_proj_ms += tq.elapsed().as_secs_f64() * 1000.0;

        let tr = Instant::now();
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
        if layer.wqkv.is_some() {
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
        } else if layer.has_kv_write {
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
            if is_q4h {
                uma_quant_kernels::fwht_rows_block32(
                    dev,
                    &scratch.q,
                    &scratch.q,
                    cur_batch * nh * hd,
                );
            }
        }
        dev.sync()?;
        prof.rope_kv_ms += tr.elapsed().as_secs_f64() * 1000.0;

        let ta = Instant::now();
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
        let wo_prequantized = if is_q4h {
            match v_q_bits {
                3 => uma_quant_kernels::flash_attention_kv_k4v3h_ex(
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
                2 => uma_quant_kernels::flash_attention_kv_k4v2h_ex(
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
                _ => uma_quant_kernels::flash_attention_kv_q4h_ex(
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
            uma_quant_kernels::fwht_rows_block32(
                dev,
                &scratch.attn_out,
                &scratch.attn_out,
                cur_batch * nh * hd,
            );
            false
        } else {
            let preq = cur_batch == 1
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
        dev.sync()?;
        prof.flash_attn_ms += ta.elapsed().as_secs_f64() * 1000.0;

        let to = Instant::now();
        if !(wo_prequantized
            && layer.wo.linear_prequantized_q8_1(
                dev,
                &scratch.x_q8_qs,
                &scratch.x_q8_scales,
                &scratch.x,
            ))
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
        let ffn_q8_1_ready = tp_all_reduce_and_attn_post_norm_chain_ffn(
            dev, tp_dist, layer, scratch, cur_batch, h, eps, use_dp4a,
        )?;
        dev.sync()?;
        prof.o_proj_ms += to.elapsed().as_secs_f64() * 1000.0;

        let tf = Instant::now();
        if let Some((dg, du, dd)) = &layer.ffn_dense_mlp {
            let inter = dg.rows();
            let mut ffn_down_q8_1_ready = false;
            let mut ffn_down_fwht_q8_1_ready = false;
            if cur_batch == 1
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
                && (cur_batch == 1
                    || (use_dp4a
                        && inter >= 64
                        && use_fused_geglu_q8_1()
                        && inter.is_multiple_of(32)
                        && dd.can_gemv_q8_0_b1()))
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
                    if cur_batch == 1 {
                        if use_fused_geglu_q8_1()
                            && inter.is_multiple_of(32)
                            && dd.supports_fwht_q8_1_dp4a(dev)
                            && scratch.x_q8_sums_alt.len >= inter / 32
                        {
                            gemv::gemv_q8_0_q8_1_gate_up_geglu_fwht_q8_1_blocksum_b1(
                                dev,
                                g_qs,
                                g_sc,
                                u_qs,
                                u_sc,
                                &scratch.x_q8_qs,
                                &scratch.x_q8_scales,
                                &scratch.x_q8_qs_alt,
                                &scratch.x_q8_scales_alt,
                                &scratch.x_q8_sums_alt,
                                inter,
                                h,
                                *g_qs_stride,
                                *g_spr,
                            );
                            ffn_down_fwht_q8_1_ready = true;
                        } else if use_fused_geglu_q8_1()
                            && inter.is_multiple_of(32)
                            && can_gemv_dp4a_b1(dev, dd)
                        {
                            gemv::gemv_q8_0_q8_1_gate_up_geglu_q8_1_b1(
                                dev,
                                g_qs,
                                g_sc,
                                u_qs,
                                u_sc,
                                &scratch.x_q8_qs,
                                &scratch.x_q8_scales,
                                &scratch.x_q8_qs_alt,
                                &scratch.x_q8_scales_alt,
                                inter,
                                h,
                                *g_qs_stride,
                                *g_spr,
                            );
                            ffn_down_q8_1_ready = true;
                        } else {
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
                        }
                    } else {
                        gemv::gemv_q8_0_q8_1_gate_up_geglu_q8_1_small_batch(
                            dev,
                            g_qs,
                            g_sc,
                            u_qs,
                            u_sc,
                            &scratch.x_q8_qs,
                            &scratch.x_q8_scales,
                            &scratch.x_q8_qs_alt,
                            &scratch.x_q8_scales_alt,
                            inter,
                            h,
                            *g_qs_stride,
                            *g_spr,
                            cur_batch,
                        );
                        ffn_down_q8_1_ready = true;
                    }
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
                    if use_fused_geglu_q8_1()
                        && inter.is_multiple_of(32)
                        && can_gemv_dp4a_b1(dev, dd)
                    {
                        gemv::gemv_q4k_soa_q8_1_gate_up_geglu_q8_1_b1(
                            dev,
                            g_qs,
                            g_sm,
                            u_qs,
                            u_sm,
                            &scratch.x_q8_qs,
                            &scratch.x_q8_scales,
                            &scratch.x_q8_qs_alt,
                            &scratch.x_q8_scales_alt,
                            inter,
                            h,
                        );
                        ffn_down_q8_1_ready = true;
                    } else {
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
                    }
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
                && dg.expects_fwht_input()
                && du.expects_fwht_input()
            {
                let needed = cur_batch * h;
                let owned = if scratch.partial_scratch.len >= needed {
                    uma_quant_kernels::fwht_rows_block32(
                        dev,
                        &scratch.normed,
                        &scratch.partial_scratch,
                        needed,
                    );
                    None
                } else {
                    let buf = dev.empty_f32(needed);
                    uma_quant_kernels::fwht_rows_block32(dev, &scratch.normed, &buf, needed);
                    Some(buf)
                };
                let rot = owned.as_ref().unwrap_or(&scratch.partial_scratch);
                dg.linear_pre_fwht(dev, rot, &scratch.gate, &scratch.partial_scratch, cur_batch);
                du.linear_pre_fwht(dev, rot, &scratch.up, &scratch.partial_scratch, cur_batch);
                activation::fused_geglu(
                    dev,
                    &scratch.gate,
                    &scratch.up,
                    &scratch.gate,
                    cur_batch * inter,
                );
            } else {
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
            if !(ffn_down_fwht_q8_1_ready
                && cur_batch == 1
                && dd.linear_prequantized_fwht_q8_1_blocksum(
                    dev,
                    &scratch.x_q8_qs_alt,
                    &scratch.x_q8_scales_alt,
                    &scratch.x_q8_sums_alt,
                    &scratch.x,
                ))
                && !(ffn_down_q8_1_ready
                    && dd.linear_prequantized_q8_1_batch(
                        dev,
                        &scratch.x_q8_qs_alt,
                        &scratch.x_q8_scales_alt,
                        &scratch.x,
                        cur_batch,
                    ))
            {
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
            if let Some(d) = tp_dist {
                tp_all_reduce_gpu_x_inplace(dev, &*d.comm, scratch, cur_batch * h)?;
            }
        }
        let has_ple = ple_per_layer.is_some()
            && layer.ple_inp_gate.is_some()
            && layer.ple_proj.is_some()
            && layer.ple_post_norm.is_some();
        let (next_pre_w, next_can_q8_1) = if local_l_idx + 1 < weights.layers.len() {
            if can_prune_shared && l_idx + 1 == shared_start {
                (None, false)
            } else {
                let nl = &weights.layers[local_l_idx + 1];
                (
                    Some(&nl.attn_norm),
                    nl.wqkv.as_ref().is_some_and(|w| can_gemv_dp4a_b1(dev, w)),
                )
            }
        } else if cur_batch == 1 {
            (Some(output_norm), can_gemv_dp4a_b1(dev, output_head))
        } else {
            (None, false)
        };
        let chain_q8_1 = cur_batch == 1 && use_dp4a && next_can_q8_1;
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
        dev.sync()?;
        prof.ffn_ms += tf.elapsed().as_secs_f64() * 1000.0;

        let tp = Instant::now();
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
        dev.sync()?;
        prof.ple_layer_ms += tp.elapsed().as_secs_f64() * 1000.0;
    }

    let tl = Instant::now();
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
    dev.sync()?;
    prof.lm_head_ms = tl.elapsed().as_secs_f64() * 1000.0;
    prof.total_ms = t_total.elapsed().as_secs_f64() * 1000.0;
    prof.kernel_launches = dev.launch_count();
    Ok(prof)
}

/// Synchronized per-operator GPU decode breakdown (`batch=1`) for Gemma 4 profiling.
#[allow(clippy::too_many_arguments)]
pub fn gpu_profile_gemma4_decode(
    dev: &UmaDevice,
    cfg: &ModelConfig,
    weights: &Gemma4Weights,
    token_embd: &WeightMatrix,
    output_norm: &GpuBuffer,
    output_head: &WeightMatrix,
    token: u32,
    kv: &mut PagedKvCache,
    seq: &mut SequenceKv,
    start_pos: usize,
    scratch: &mut ExecutionScratch,
) -> Result<Gemma4DecodeProfile> {
    gpu_profile_gemma4_batch(
        dev,
        cfg,
        weights,
        token_embd,
        output_norm,
        output_head,
        &[token],
        kv,
        seq,
        start_pos,
        scratch,
    )
}
