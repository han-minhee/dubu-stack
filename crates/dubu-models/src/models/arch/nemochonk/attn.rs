use super::*;

use super::{copy_slice, linear_blocksum, scatter_strided_cols, tp_allreduce_f32_inplace};
use crate::models::config::{ModelConfig, ModelError, Result};
use crate::models::dist::DistContext;
use crate::models::lora::{LoraRuntimeContext, apply_lora_2d, has_lora_target};
use crate::models::scope::ScopedRunControl;
use crate::models::scratch::ExecutionScratch;
use dubu_kernels::kernels::{
    Device, GpuBuffer, activation, attention, deltanet, indexer, norm, rope,
};
use dubu_kv::kv::{PagedKvCache, SequenceKv};

#[allow(clippy::too_many_arguments)]
pub(super) fn gpu_forward_nemochonk_attn(
    dev: &Device,
    cfg: &ModelConfig,
    layer_idx: usize,
    attn: &NemoChonkAttnWeights,
    normed_in: &GpuBuffer,
    attn_fwht_q8_ready: bool,
    o_out: &GpuBuffer,
    kv: &PagedKvCache,
    seq: &mut SequenceKv,
    start_pos: usize,
    batch: usize,
    scratch: &mut ExecutionScratch,
    tp_dist: Option<&DistContext>,
    lora: Option<LoraRuntimeContext<'_>>,
    mut scoped: Option<&mut ScopedRunControl<'_>>,
) -> Result<()> {
    let nc = &cfg.frontier.nemochonk;
    let eps = cfg.rms_norm_eps;
    let h = cfg.hidden_size;
    let capture_io = scoped.as_ref().is_some_and(|s| s.opts.capture_module_io);
    let wo_key =
        (capture_io || lora.is_some()).then(|| format!("blk.{layer_idx}.attn_output.weight"));
    let hook_wo = wo_key.as_deref().is_some_and(|k| has_lora_target(lora, k)) || capture_io;

    match attn {
        NemoChonkAttnWeights::Gdp {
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
        } => {
            if !hook_wo {
                gpu_forward_nemochonk_gdp_body(
                    dev,
                    cfg,
                    layer_idx,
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
                    normed_in,
                    attn_fwht_q8_ready,
                    o_out,
                    seq,
                    batch,
                    scratch,
                )?;
                tp_allreduce_f32_inplace(
                    dev,
                    tp_dist,
                    o_out,
                    &mut scratch.mm_comm_bf16_tx,
                    &mut scratch.mm_comm_bf16_rx,
                    &mut scratch.mm_comm_bf16_tx_host,
                    batch * h,
                )?;
                return Ok(());
            }
            let nh_l = *n_heads_local;
            let dk = *d_k;
            let dv = *d_v;
            let r = *r_steps;
            let ck = *conv_k;
            let q_dim_l = nh_l * dk;
            let k_dim_l = r * nh_l * dk;
            let v_dim_l = r * nh_l * dv;
            let channels_l = q_dim_l + k_dim_l + v_dim_l;
            let steps = batch * r;
            let v_tot_l = nh_l * dv;

            ExecutionScratch::ensure_gpu_f32(dev, &mut scratch.q, batch * q_dim_l.max(v_tot_l));
            ExecutionScratch::ensure_gpu_f32(dev, &mut scratch.k, batch * k_dim_l);
            ExecutionScratch::ensure_gpu_f32(dev, &mut scratch.v, batch * v_dim_l);
            ExecutionScratch::ensure_gpu_f32(dev, &mut scratch.gate, batch * channels_l);
            ExecutionScratch::ensure_gpu_f32(dev, &mut scratch.up, batch * channels_l);
            ExecutionScratch::ensure_gpu_f32(dev, &mut scratch.hy4_hc_pre, batch * nh_l);
            ExecutionScratch::ensure_gpu_f32(dev, &mut scratch.hy4_hc_post, steps * nh_l);
            ExecutionScratch::ensure_gpu_f32(dev, &mut scratch.attn_out, batch * v_tot_l);

            let q_proj = scratch.q.clone();
            let k_proj = scratch.k.clone();
            let v_proj = scratch.v.clone();
            let qkv_buf = scratch.gate.clone();
            let mixed_buf = scratch.up.clone();
            let alpha_buf = scratch.hy4_hc_pre.clone();
            let beta_raw_buf = scratch.hy4_hc_post.clone();
            let gate_buf = scratch.attn_out.clone();

            crate::models::arch::linear_normed_group_prequant_fwht(
                dev,
                scratch,
                normed_in,
                batch,
                wq.cols(),
                attn_fwht_q8_ready,
                &[
                    (wq, &q_proj),
                    (wk, &k_proj),
                    (wv, &v_proj),
                    (wg, &gate_buf),
                    (ssm_alpha, &alpha_buf),
                    (ssm_beta, &beta_raw_buf),
                ],
            );

            let hist = ck.saturating_sub(1).max(1);
            let cstate = seq
                .conv_states
                .entry(layer_idx)
                .or_insert_with(|| dev.zeros_f32(hist * channels_l));
            if scratch.q4_dn_q.len < steps * nh_l * dk {
                scratch.q4_dn_q = dev.empty_f32((steps * nh_l * dk).next_power_of_two().max(4));
            }
            if scratch.q4_dn_k.len < steps * nh_l * dk {
                scratch.q4_dn_k = dev.empty_f32((steps * nh_l * dk).next_power_of_two().max(4));
            }
            if scratch.q4_dn_v.len < steps * nh_l * dv {
                scratch.q4_dn_v = dev.empty_f32((steps * nh_l * dv).next_power_of_two().max(4));
            }
            if scratch.q4_dn_g.len < steps * nh_l {
                scratch.q4_dn_g = dev.empty_f32((steps * nh_l).next_power_of_two());
            }
            if scratch.q4_dn_beta.len < steps * nh_l {
                scratch.q4_dn_beta = dev.empty_f32((steps * nh_l).next_power_of_two());
            }
            if scratch.q4_dn_out.len < steps * nh_l * dv {
                scratch.q4_dn_out = dev.empty_f32((steps * nh_l * dv).next_power_of_two());
            }
            if batch == 1 && dev.has_fixed_plane_dim(32) && dk <= 512 && ck >= 2 {
                deltanet::gdp_conv1d_split_l2norm_expand_b1(
                    dev,
                    &q_proj,
                    &k_proj,
                    &v_proj,
                    cstate,
                    ssm_conv1d,
                    &alpha_buf,
                    &beta_raw_buf,
                    ssm_dt_b,
                    ssm_a,
                    &scratch.q4_dn_q,
                    &scratch.q4_dn_k,
                    &scratch.q4_dn_v,
                    &scratch.q4_dn_g,
                    &scratch.q4_dn_beta,
                    nh_l,
                    dk,
                    dv,
                    r,
                    ck,
                    1e-6,
                    nc.ssm_decay_min,
                );
            } else {
                scatter_strided_cols(dev, &q_proj, &qkv_buf, batch, channels_l, 0, q_dim_l);
                scatter_strided_cols(dev, &k_proj, &qkv_buf, batch, channels_l, q_dim_l, k_dim_l);
                scatter_strided_cols(
                    dev,
                    &v_proj,
                    &qkv_buf,
                    batch,
                    channels_l,
                    q_dim_l + k_dim_l,
                    v_dim_l,
                );
                deltanet::ssm_conv1d(
                    dev, &qkv_buf, cstate, ssm_conv1d, &mixed_buf, batch, channels_l, ck, 1, true,
                );
                deltanet::gdp_split_l2norm_expand(
                    dev,
                    &mixed_buf,
                    &alpha_buf,
                    &beta_raw_buf,
                    ssm_dt_b,
                    ssm_a,
                    &scratch.q4_dn_q,
                    &scratch.q4_dn_k,
                    &scratch.q4_dn_v,
                    &scratch.q4_dn_g,
                    &scratch.q4_dn_beta,
                    batch,
                    nh_l,
                    dk,
                    dv,
                    r,
                    1e-6,
                    nc.ssm_decay_min,
                );
            }

            let sstate = seq
                .ssm_states
                .entry(layer_idx)
                .or_insert_with(|| dev.zeros_f32(nh_l * dv * dk));
            let q_scale = 1.0 / (dk as f32).sqrt();
            if steps >= 32
                && dk == 128
                && dv.is_multiple_of(8)
                && dev.plane_size_min >= 16
                && scratch.q4_dn_q.len.is_multiple_of(4)
                && scratch.q4_dn_k.len.is_multiple_of(4)
                && sstate.len.is_multiple_of(4)
                && dev.profile.backend_name != "rocm-hip"
            {
                ExecutionScratch::ensure_gpu_f32(dev, &mut scratch.q4_wy_w, steps * nh_l * dk);
                ExecutionScratch::ensure_gpu_f32(dev, &mut scratch.q4_wy_u, steps * nh_l * dv);
                ExecutionScratch::ensure_gpu_f32(dev, &mut scratch.q4_wy_gcum, steps * nh_l);
                ExecutionScratch::ensure_gpu_f32(
                    dev,
                    &mut scratch.q4_wy_m,
                    steps.div_ceil(32) * nh_l * 512,
                );
                deltanet::gated_delta_rule_prefill_chunked_wy_with_m(
                    dev,
                    &scratch.q4_dn_q,
                    &scratch.q4_dn_k,
                    &scratch.q4_dn_v,
                    &scratch.q4_dn_beta,
                    &scratch.q4_dn_g,
                    &scratch.q4_wy_w,
                    &scratch.q4_wy_u,
                    &scratch.q4_wy_gcum,
                    Some(&scratch.q4_wy_m),
                    sstate,
                    &scratch.q4_dn_out,
                    steps,
                    nh_l,
                    nh_l,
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
                    steps,
                    nh_l,
                    nh_l,
                    dk,
                    dv,
                    q_scale,
                );
            }

            let gated_out = q_proj;
            if !hook_wo
                && batch == 1
                && dev.has_fixed_plane_dim(32)
                && dv.is_multiple_of(32)
                && dv <= 512
                && wo.supports_fwht_q8_1_dp4a(dev)
            {
                scratch.ensure_x_q8_1(dev, 1, v_tot_l);
                deltanet::gdp_extract_gate_rmsnorm_fwht_q8_1_blocksum_b1(
                    dev,
                    &scratch.q4_dn_out,
                    &gate_buf,
                    ssm_norm,
                    &scratch.x_q8_qs,
                    &scratch.x_q8_scales,
                    &scratch.x_q8_sums,
                    nh_l,
                    dv,
                    r,
                    eps,
                );
                if !wo.linear_prequantized_fwht_q8_1_blocksum(
                    dev,
                    &scratch.x_q8_qs,
                    &scratch.x_q8_scales,
                    &scratch.x_q8_sums,
                    o_out,
                ) {
                    deltanet::gdp_extract_gate_rmsnorm(
                        dev,
                        &scratch.q4_dn_out,
                        &gate_buf,
                        ssm_norm,
                        &gated_out,
                        batch,
                        nh_l,
                        dv,
                        r,
                        eps,
                    );
                    linear_blocksum(dev, scratch, wo, &gated_out, o_out, batch);
                }
            } else if !hook_wo
                && batch == 1
                && dev.has_fixed_plane_dim(32)
                && dv.is_multiple_of(32)
                && dv <= 512
                && wo.supports_plain_q8_1_sums_b1(dev)
            {
                scratch.ensure_x_q8_1(dev, 1, v_tot_l);
                deltanet::gdp_extract_gate_rmsnorm_q8_1_sums_b1(
                    dev,
                    &scratch.q4_dn_out,
                    &gate_buf,
                    ssm_norm,
                    &scratch.x_q8_qs,
                    &scratch.x_q8_scales,
                    &scratch.x_q8_sums,
                    nh_l,
                    dv,
                    r,
                    eps,
                );
                if !wo.linear_prequantized_q8_1_sums(
                    dev,
                    &scratch.x_q8_qs,
                    &scratch.x_q8_scales,
                    &scratch.x_q8_sums,
                    o_out,
                ) {
                    deltanet::gdp_extract_gate_rmsnorm(
                        dev,
                        &scratch.q4_dn_out,
                        &gate_buf,
                        ssm_norm,
                        &gated_out,
                        batch,
                        nh_l,
                        dv,
                        r,
                        eps,
                    );
                    linear_blocksum(dev, scratch, wo, &gated_out, o_out, batch);
                }
            } else {
                deltanet::gdp_extract_gate_rmsnorm(
                    dev,
                    &scratch.q4_dn_out,
                    &gate_buf,
                    ssm_norm,
                    &gated_out,
                    batch,
                    nh_l,
                    dv,
                    r,
                    eps,
                );
                linear_blocksum(dev, scratch, wo, &gated_out, o_out, batch);
            }
            if hook_wo && let Some(wo_key) = wo_key.as_deref() {
                if has_lora_target(lora, wo_key) {
                    apply_lora_2d(
                        dev,
                        lora,
                        wo_key,
                        &gated_out,
                        o_out,
                        &scratch.lora_h,
                        batch,
                        h,
                    );
                }
                if let Some(sc) = scoped.as_deref_mut() {
                    sc.record_last_row_io(
                        dev,
                        wo_key.to_owned(),
                        &gated_out,
                        wo.cols(),
                        o_out,
                        h,
                        batch,
                    )?;
                }
            }
            tp_allreduce_f32_inplace(
                dev,
                tp_dist,
                o_out,
                &mut scratch.mm_comm_bf16_tx,
                &mut scratch.mm_comm_bf16_rx,
                &mut scratch.mm_comm_bf16_tx_host,
                batch * h,
            )?;
            Ok(())
        }
        NemoChonkAttnWeights::Mqa {
            wq,
            wk,
            wv,
            wo,
            indexer_q_norm,
            indexer_q_norm_b,
            indexer_k_norm,
            indexer_k_norm_b,
            indexer_attn_q_b,
            indexer_attn_k,
            indexer_proj,
            local_heads,
        } => {
            let lnh = *local_heads;
            let hd = cfg.head_dim;
            let idx_dim = nc.indexer_head_dim;
            let idx_nh = nc.indexer_n_heads;
            let kv_q8 = kv.config.dtype.is_q8();
            if !matches!(
                kv.config.dtype,
                dubu_kv::kv::KvDType::F16 | dubu_kv::kv::KvDType::Q8
            ) {
                return Err(ModelError::Unsupported(format!(
                    "NemoChonk MQA supports F16/Q8 KV cache, got {:?}",
                    kv.config.dtype
                )));
            }
            let block_size = kv.config.block_size;
            let row_stride_u32 = kv.layer_row_strides[layer_idx];

            let total_kv = start_pos + batch;
            let need_indexer = total_kv > nc.indexer_top_k;
            ExecutionScratch::ensure_gpu_f32(dev, &mut scratch.q, batch * lnh * hd);
            ExecutionScratch::ensure_gpu_f32(dev, &mut scratch.k, batch * hd);
            ExecutionScratch::ensure_gpu_f32(dev, &mut scratch.v, batch * hd);
            ExecutionScratch::ensure_gpu_f32(dev, &mut scratch.hy4_idx_iv, batch * idx_dim);
            if need_indexer {
                ExecutionScratch::ensure_gpu_f32(dev, &mut scratch.hy4_idx_w, batch * idx_nh);
            }
            let q_buf = scratch.q.clone();
            let k_buf = scratch.k.clone();
            let v_buf = scratch.v.clone();
            let iv_buf = scratch.hy4_idx_iv.clone();
            let iw_buf = scratch.hy4_idx_w.clone();
            if need_indexer {
                crate::models::arch::linear_normed_group_prequant_fwht(
                    dev,
                    scratch,
                    normed_in,
                    batch,
                    wq.cols(),
                    attn_fwht_q8_ready,
                    &[
                        (wq, &q_buf),
                        (wk, &k_buf),
                        (wv, &v_buf),
                        (indexer_attn_k, &iv_buf),
                        (indexer_proj, &iw_buf),
                    ],
                );
            } else {
                crate::models::arch::linear_normed_group_prequant_fwht(
                    dev,
                    scratch,
                    normed_in,
                    batch,
                    wq.cols(),
                    attn_fwht_q8_ready,
                    &[
                        (wq, &q_buf),
                        (wk, &k_buf),
                        (wv, &v_buf),
                        (indexer_attn_k, &iv_buf),
                    ],
                );
            }

            rope::kv_write_only(
                dev,
                &scratch.k,
                &scratch.v,
                &seq.gpu_table,
                &kv.k_layers[layer_idx],
                &kv.v_layers[layer_idx],
                start_pos,
                batch,
                1,
                hd,
                block_size,
                row_stride_u32,
                kv_q8,
            );

            // Cache indexer keys LayerNorm(indexer_k(cur), eps=1e-6) without RoPE.
            let max_len = (kv.config.block_size * kv.config.max_blocks).max(start_pos + batch + 1);
            norm::layer_norm(
                dev,
                &scratch.hy4_idx_iv,
                indexer_k_norm,
                Some(indexer_k_norm_b),
                &scratch.hy4_idx_k,
                batch,
                idx_dim,
                nc.layer_norm_eps,
            );
            let needed_ik = (start_pos + batch) * idx_dim;
            let max_ik = max_len * idx_dim;
            let ik_cache = if let Some(existing) = seq.indexer_k_raw.get(&layer_idx) {
                if existing.len >= needed_ik {
                    existing.clone()
                } else {
                    let cap = needed_ik
                        .max(4096)
                        .next_power_of_two()
                        .min(max_ik.max(needed_ik));
                    let grown = dev.zeros_f32(cap);
                    if start_pos > 0 {
                        copy_slice(dev, existing, &grown, 0, 0, start_pos * idx_dim);
                    }
                    seq.indexer_k_raw.insert(layer_idx, grown.clone());
                    seq.clear_gpu_graphs();
                    grown
                }
            } else {
                let cap = needed_ik
                    .max(4096)
                    .next_power_of_two()
                    .min(max_ik.max(needed_ik));
                let buf = dev.zeros_f32(cap);
                seq.indexer_k_raw.insert(layer_idx, buf.clone());
                buf
            };
            copy_slice(
                dev,
                &scratch.hy4_idx_k,
                &ik_cache,
                0,
                start_pos * idx_dim,
                batch * idx_dim,
            );

            let attn_scale = 1.0 / (hd as f32).sqrt();
            if !need_indexer {
                attention::flash_attention_with_split(
                    dev,
                    &scratch.q,
                    &seq.gpu_table,
                    &kv.k_layers[layer_idx],
                    &kv.v_layers[layer_idx],
                    &scratch.attn_out,
                    Some(&scratch.attn_split_out),
                    start_pos,
                    batch,
                    lnh,
                    1,
                    hd,
                    block_size,
                    row_stride_u32,
                    kv_q8,
                );
            } else {
                let h = cfg.hidden_size;
                ExecutionScratch::ensure_gpu_f32(dev, &mut scratch.x, batch * h);
                ExecutionScratch::ensure_gpu_f32(
                    dev,
                    &mut scratch.hy4_idx_q,
                    batch * idx_nh * idx_dim,
                );
                let qn_buf = scratch.x.clone();
                let iq_buf = scratch.hy4_idx_q.clone();
                norm::layer_norm(
                    dev,
                    normed_in,
                    indexer_q_norm,
                    Some(indexer_q_norm_b),
                    &qn_buf,
                    batch,
                    h,
                    nc.layer_norm_eps,
                );
                linear_blocksum(dev, scratch, indexer_attn_q_b, &qn_buf, &iq_buf, batch);
                activation::scale_inplace(
                    dev,
                    &scratch.hy4_idx_w,
                    batch * idx_nh,
                    1.0 / ((idx_nh * idx_dim) as f32).sqrt(),
                );
                if scratch.hy4_idx_scores.len < batch * total_kv {
                    scratch.hy4_idx_scores = dev.empty_f32((batch * total_kv).next_power_of_two());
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
                    0,
                );
                let k_sel = nc.indexer_top_k.min(total_kv);
                if scratch.hy4_idx_sel_pos.len < batch * k_sel {
                    scratch.hy4_idx_sel_pos = dev.empty_u32((batch * k_sel).next_power_of_two());
                }
                if scratch.hy4_idx_sel_cnt.len < batch {
                    scratch.hy4_idx_sel_cnt = dev.empty_u32(batch.next_power_of_two());
                }
                indexer::csa2_select_topk(
                    dev,
                    &scratch.hy4_idx_scores,
                    &scratch.hy4_idx_sel_pos,
                    &scratch.hy4_idx_sel_cnt,
                    batch,
                    total_kv,
                    k_sel,
                    0,
                    0,
                );
                attention::sparse_flash_attention(
                    dev,
                    &scratch.q,
                    &seq.gpu_table,
                    &kv.k_layers[layer_idx],
                    &kv.v_layers[layer_idx],
                    &scratch.hy4_idx_sel_pos,
                    &scratch.hy4_idx_sel_cnt,
                    &scratch.attn_out,
                    batch,
                    lnh,
                    1,
                    1,
                    hd,
                    block_size,
                    row_stride_u32,
                    k_sel,
                    kv_q8,
                    attention::AttnConfig {
                        scale: attn_scale,
                        window_size: 0,
                        sinks: None,
                    },
                );
            }

            let attn_out_buf = scratch.attn_out.clone();
            linear_blocksum(dev, scratch, wo, &attn_out_buf, o_out, batch);
            if hook_wo && let Some(wo_key) = wo_key.as_deref() {
                if has_lora_target(lora, wo_key) {
                    apply_lora_2d(
                        dev,
                        lora,
                        wo_key,
                        &attn_out_buf,
                        o_out,
                        &scratch.lora_h,
                        batch,
                        h,
                    );
                }
                if let Some(sc) = scoped {
                    sc.record_last_row_io(
                        dev,
                        wo_key.to_owned(),
                        &attn_out_buf,
                        wo.cols(),
                        o_out,
                        h,
                        batch,
                    )?;
                }
            }
            tp_allreduce_f32_inplace(
                dev,
                tp_dist,
                o_out,
                &mut scratch.mm_comm_bf16_tx,
                &mut scratch.mm_comm_bf16_rx,
                &mut scratch.mm_comm_bf16_tx_host,
                batch * h,
            )?;
            Ok(())
        }
    }
}

/// Execute the GDP attention layer up to (but not including) the trailing TP AllReduce on `o_out`.
/// Split out so TP2 decode can graph-capture the entire GDP attention sublayer before host RDMA.
#[allow(clippy::too_many_arguments)]
pub(super) fn gpu_forward_nemochonk_gdp_body(
    dev: &Device,
    cfg: &ModelConfig,
    layer_idx: usize,
    wq: &WeightMatrix,
    wk: &WeightMatrix,
    wv: &WeightMatrix,
    wg: &WeightMatrix,
    wo: &WeightMatrix,
    ssm_conv1d: &GpuBuffer,
    ssm_alpha: &WeightMatrix,
    ssm_beta: &WeightMatrix,
    ssm_a: &GpuBuffer,
    ssm_dt_b: &GpuBuffer,
    ssm_norm: &GpuBuffer,
    nh_l: usize,
    dk: usize,
    dv: usize,
    r: usize,
    ck: usize,
    normed_in: &GpuBuffer,
    attn_fwht_q8_ready: bool,
    o_out: &GpuBuffer,
    seq: &mut SequenceKv,
    batch: usize,
    scratch: &mut ExecutionScratch,
) -> Result<()> {
    let nc = &cfg.frontier.nemochonk;
    let eps = cfg.rms_norm_eps;
    let q_dim_l = nh_l * dk;
    let k_dim_l = r * nh_l * dk;
    let v_dim_l = r * nh_l * dv;
    let channels_l = q_dim_l + k_dim_l + v_dim_l;
    let steps = batch * r;
    let v_tot_l = nh_l * dv;

    ExecutionScratch::ensure_gpu_f32(dev, &mut scratch.q, batch * q_dim_l.max(v_tot_l));
    ExecutionScratch::ensure_gpu_f32(dev, &mut scratch.k, batch * k_dim_l);
    ExecutionScratch::ensure_gpu_f32(dev, &mut scratch.v, batch * v_dim_l);
    ExecutionScratch::ensure_gpu_f32(dev, &mut scratch.gate, batch * channels_l);
    ExecutionScratch::ensure_gpu_f32(dev, &mut scratch.up, batch * channels_l);
    ExecutionScratch::ensure_gpu_f32(dev, &mut scratch.hy4_hc_pre, batch * nh_l);
    ExecutionScratch::ensure_gpu_f32(dev, &mut scratch.hy4_hc_post, steps * nh_l);
    ExecutionScratch::ensure_gpu_f32(dev, &mut scratch.attn_out, batch * v_tot_l);

    let q_proj = scratch.q.clone();
    let k_proj = scratch.k.clone();
    let v_proj = scratch.v.clone();
    let qkv_buf = scratch.gate.clone();
    let mixed_buf = scratch.up.clone();
    let alpha_buf = scratch.hy4_hc_pre.clone();
    let beta_raw_buf = scratch.hy4_hc_post.clone();
    let gate_buf = scratch.attn_out.clone();

    crate::models::arch::linear_normed_group_prequant_fwht(
        dev,
        scratch,
        normed_in,
        batch,
        wq.cols(),
        attn_fwht_q8_ready,
        &[
            (wq, &q_proj),
            (wk, &k_proj),
            (wv, &v_proj),
            (wg, &gate_buf),
            (ssm_alpha, &alpha_buf),
            (ssm_beta, &beta_raw_buf),
        ],
    );

    let hist = ck.saturating_sub(1).max(1);
    let cstate = seq
        .conv_states
        .entry(layer_idx)
        .or_insert_with(|| dev.zeros_f32(hist * channels_l));
    if scratch.q4_dn_q.len < steps * nh_l * dk {
        scratch.q4_dn_q = dev.empty_f32((steps * nh_l * dk).next_power_of_two().max(4));
    }
    if scratch.q4_dn_k.len < steps * nh_l * dk {
        scratch.q4_dn_k = dev.empty_f32((steps * nh_l * dk).next_power_of_two().max(4));
    }
    if scratch.q4_dn_v.len < steps * nh_l * dv {
        scratch.q4_dn_v = dev.empty_f32((steps * nh_l * dv).next_power_of_two().max(4));
    }
    if scratch.q4_dn_g.len < steps * nh_l {
        scratch.q4_dn_g = dev.empty_f32((steps * nh_l).next_power_of_two());
    }
    if scratch.q4_dn_beta.len < steps * nh_l {
        scratch.q4_dn_beta = dev.empty_f32((steps * nh_l).next_power_of_two());
    }
    if scratch.q4_dn_out.len < steps * nh_l * dv {
        scratch.q4_dn_out = dev.empty_f32((steps * nh_l * dv).next_power_of_two());
    }
    if batch == 1 && dev.has_fixed_plane_dim(32) && dk <= 512 && ck >= 2 {
        deltanet::gdp_conv1d_split_l2norm_expand_b1(
            dev,
            &q_proj,
            &k_proj,
            &v_proj,
            cstate,
            ssm_conv1d,
            &alpha_buf,
            &beta_raw_buf,
            ssm_dt_b,
            ssm_a,
            &scratch.q4_dn_q,
            &scratch.q4_dn_k,
            &scratch.q4_dn_v,
            &scratch.q4_dn_g,
            &scratch.q4_dn_beta,
            nh_l,
            dk,
            dv,
            r,
            ck,
            1e-6,
            nc.ssm_decay_min,
        );
    } else {
        scatter_strided_cols(dev, &q_proj, &qkv_buf, batch, channels_l, 0, q_dim_l);
        scatter_strided_cols(dev, &k_proj, &qkv_buf, batch, channels_l, q_dim_l, k_dim_l);
        scatter_strided_cols(
            dev,
            &v_proj,
            &qkv_buf,
            batch,
            channels_l,
            q_dim_l + k_dim_l,
            v_dim_l,
        );
        deltanet::ssm_conv1d(
            dev, &qkv_buf, cstate, ssm_conv1d, &mixed_buf, batch, channels_l, ck, 1, true,
        );
        deltanet::gdp_split_l2norm_expand(
            dev,
            &mixed_buf,
            &alpha_buf,
            &beta_raw_buf,
            ssm_dt_b,
            ssm_a,
            &scratch.q4_dn_q,
            &scratch.q4_dn_k,
            &scratch.q4_dn_v,
            &scratch.q4_dn_g,
            &scratch.q4_dn_beta,
            batch,
            nh_l,
            dk,
            dv,
            r,
            1e-6,
            nc.ssm_decay_min,
        );
    }

    let sstate = seq
        .ssm_states
        .entry(layer_idx)
        .or_insert_with(|| dev.zeros_f32(nh_l * dv * dk));
    let q_scale = 1.0 / (dk as f32).sqrt();
    if steps >= 32
        && dk == 128
        && dv.is_multiple_of(8)
        && dev.plane_size_min >= 16
        && scratch.q4_dn_q.len.is_multiple_of(4)
        && scratch.q4_dn_k.len.is_multiple_of(4)
        && sstate.len.is_multiple_of(4)
        && dev.profile.backend_name != "rocm-hip"
    {
        ExecutionScratch::ensure_gpu_f32(dev, &mut scratch.q4_wy_w, steps * nh_l * dk);
        ExecutionScratch::ensure_gpu_f32(dev, &mut scratch.q4_wy_u, steps * nh_l * dv);
        ExecutionScratch::ensure_gpu_f32(dev, &mut scratch.q4_wy_gcum, steps * nh_l);
        ExecutionScratch::ensure_gpu_f32(
            dev,
            &mut scratch.q4_wy_m,
            steps.div_ceil(32) * nh_l * 512,
        );
        deltanet::gated_delta_rule_prefill_chunked_wy_with_m(
            dev,
            &scratch.q4_dn_q,
            &scratch.q4_dn_k,
            &scratch.q4_dn_v,
            &scratch.q4_dn_beta,
            &scratch.q4_dn_g,
            &scratch.q4_wy_w,
            &scratch.q4_wy_u,
            &scratch.q4_wy_gcum,
            Some(&scratch.q4_wy_m),
            sstate,
            &scratch.q4_dn_out,
            steps,
            nh_l,
            nh_l,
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
            steps,
            nh_l,
            nh_l,
            dk,
            dv,
            q_scale,
        );
    }

    let gated_out = q_proj;
    if batch == 1
        && dev.has_fixed_plane_dim(32)
        && dv.is_multiple_of(32)
        && dv <= 512
        && wo.supports_fwht_q8_1_dp4a(dev)
    {
        scratch.ensure_x_q8_1(dev, 1, v_tot_l);
        deltanet::gdp_extract_gate_rmsnorm_fwht_q8_1_blocksum_b1(
            dev,
            &scratch.q4_dn_out,
            &gate_buf,
            ssm_norm,
            &scratch.x_q8_qs,
            &scratch.x_q8_scales,
            &scratch.x_q8_sums,
            nh_l,
            dv,
            r,
            eps,
        );
        if !wo.linear_prequantized_fwht_q8_1_blocksum(
            dev,
            &scratch.x_q8_qs,
            &scratch.x_q8_scales,
            &scratch.x_q8_sums,
            o_out,
        ) {
            deltanet::gdp_extract_gate_rmsnorm(
                dev,
                &scratch.q4_dn_out,
                &gate_buf,
                ssm_norm,
                &gated_out,
                batch,
                nh_l,
                dv,
                r,
                eps,
            );
            linear_blocksum(dev, scratch, wo, &gated_out, o_out, batch);
        }
    } else if batch == 1
        && dev.has_fixed_plane_dim(32)
        && dv.is_multiple_of(32)
        && dv <= 512
        && wo.supports_plain_q8_1_sums_b1(dev)
    {
        scratch.ensure_x_q8_1(dev, 1, v_tot_l);
        deltanet::gdp_extract_gate_rmsnorm_q8_1_sums_b1(
            dev,
            &scratch.q4_dn_out,
            &gate_buf,
            ssm_norm,
            &scratch.x_q8_qs,
            &scratch.x_q8_scales,
            &scratch.x_q8_sums,
            nh_l,
            dv,
            r,
            eps,
        );
        if !wo.linear_prequantized_q8_1_sums(
            dev,
            &scratch.x_q8_qs,
            &scratch.x_q8_scales,
            &scratch.x_q8_sums,
            o_out,
        ) {
            deltanet::gdp_extract_gate_rmsnorm(
                dev,
                &scratch.q4_dn_out,
                &gate_buf,
                ssm_norm,
                &gated_out,
                batch,
                nh_l,
                dv,
                r,
                eps,
            );
            linear_blocksum(dev, scratch, wo, &gated_out, o_out, batch);
        }
    } else {
        deltanet::gdp_extract_gate_rmsnorm(
            dev,
            &scratch.q4_dn_out,
            &gate_buf,
            ssm_norm,
            &gated_out,
            batch,
            nh_l,
            dv,
            r,
            eps,
        );
        linear_blocksum(dev, scratch, wo, &gated_out, o_out, batch);
    }
    Ok(())
}
