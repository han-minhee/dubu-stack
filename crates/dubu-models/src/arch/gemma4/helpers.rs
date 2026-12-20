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

pub(super) fn can_gemv_dp4a_b1(dev: &UmaDevice, w: &WeightMatrix) -> bool {
    w.can_gemv_q8_0_b1() || (dev.supports_native_dp4a && w.can_gemv_q4k_q8_1_b1())
}

pub(super) fn is_geglu_dp4a_eligible(layer: &Gemma4LayerWeights, h: usize) -> bool {
    if layer.ffn_moe.is_some() {
        return false;
    }
    match layer.ffn_dense_mlp.as_ref() {
        Some((
            WeightMatrix::Q8_0SoA {
                qs: g_qs,
                rows: g_rows,
                cols: g_cols,
                qs_row_stride_u32: g_qs_stride,
                scales_per_row_u32: g_spr,
                ..
            },
            WeightMatrix::Q8_0SoA {
                qs: u_qs,
                rows: u_rows,
                cols: u_cols,
                qs_row_stride_u32: u_qs_stride,
                scales_per_row_u32: u_spr,
                ..
            },
            _,
        )) => {
            h.is_multiple_of(32)
                && *g_rows >= 64
                && *u_rows == *g_rows
                && *g_cols == h
                && *u_cols == h
                && *g_qs_stride == *u_qs_stride
                && *g_spr == *u_spr
                && g_qs.len.is_multiple_of(4)
                && u_qs.len.is_multiple_of(4)
                && g_qs_stride.is_multiple_of(4)
        }
        Some((
            WeightMatrix::Q4KSoA {
                qs: g_qs,
                rows: g_rows,
                cols: g_cols,
                ..
            },
            WeightMatrix::Q4KSoA {
                qs: u_qs,
                rows: u_rows,
                cols: u_cols,
                ..
            },
            _,
        )) => {
            h >= 256
                && h.is_multiple_of(256)
                && *g_rows >= 64
                && *u_rows == *g_rows
                && *g_cols == h
                && *u_cols == h
                && g_qs.len.is_multiple_of(4)
                && u_qs.len.is_multiple_of(4)
        }
        _ => false,
    }
}

#[allow(clippy::too_many_arguments)]
pub(super) fn apply_attn_post_norm_and_chain_ffn(
    dev: &UmaDevice,
    layer: &Gemma4LayerWeights,
    scratch: &crate::scratch::ExecutionScratch,
    cur_batch: usize,
    h: usize,
    eps: f32,
    use_dp4a: bool,
) -> bool {
    let dense_only = layer.ffn_moe.is_none() && layer.ffn_dense_mlp.is_some();
    if dense_only {
        if cur_batch == 1
            && use_dp4a
            && scratch.normed.len.is_multiple_of(4)
            && scratch.x_q8_qs.len.is_multiple_of(4)
            && is_geglu_dp4a_eligible(layer, h)
        {
            norm::fused_post_add_scale_pre_rms_norm_q8_1(
                dev,
                &scratch.x,
                &layer.attn_post_norm,
                &scratch.residual,
                &layer.ffn_norm,
                &scratch.x_q8_qs,
                &scratch.x_q8_scales,
                1,
                h,
                eps,
                1.0f32,
            );
            true
        } else {
            norm::fused_post_add_pre_rms_norm(
                dev,
                &scratch.x,
                &layer.attn_post_norm,
                &scratch.residual,
                &layer.ffn_norm,
                &scratch.normed,
                cur_batch,
                h,
                eps,
            );
            false
        }
    } else {
        norm::rms_norm_add_residual(
            dev,
            &scratch.x,
            &layer.attn_post_norm,
            &scratch.residual,
            cur_batch,
            h,
            eps,
        );
        false
    }
}

#[allow(clippy::too_many_arguments)]
pub(super) fn apply_post_norm_and_chain_next(
    dev: &UmaDevice,
    delta: &GpuBuffer,
    post_w: &GpuBuffer,
    residual: &GpuBuffer,
    normed: &GpuBuffer,
    x_q8_qs: &GpuBuffer,
    x_q8_scales: &GpuBuffer,
    next_pre_w: Option<&GpuBuffer>,
    chain_q8_1: bool,
    rows: usize,
    cols: usize,
    eps: f32,
    out_scale: Option<f32>,
) -> (bool, bool) {
    if let Some(pre_w) = next_pre_w {
        let sc = out_scale.unwrap_or(1.0f32);
        if chain_q8_1 && rows == 1 && cols.is_multiple_of(32) && x_q8_qs.len.is_multiple_of(4) {
            norm::fused_post_add_scale_pre_rms_norm_q8_1(
                dev,
                delta,
                post_w,
                residual,
                pre_w,
                x_q8_qs,
                x_q8_scales,
                rows,
                cols,
                eps,
                sc,
            );
            (false, true)
        } else {
            norm::fused_post_add_scale_pre_rms_norm(
                dev, delta, post_w, residual, pre_w, normed, rows, cols, eps, sc,
            );
            (true, false)
        }
    } else if let Some(sc) = out_scale {
        norm::rms_norm_add_residual_and_scale(dev, delta, post_w, residual, rows, cols, eps, sc);
        (false, false)
    } else {
        norm::rms_norm_add_residual(dev, delta, post_w, residual, rows, cols, eps);
        (false, false)
    }
}

pub(super) fn use_fused_geglu_q8_1() -> bool {
    static ENABLED: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ENABLED.get_or_init(|| {
        matches!(
            std::env::var("DUBU_FUSED_GEGLU_Q8")
                .ok()
                .as_deref()
                .map(str::trim),
            Some("1") | Some("true") | Some("yes")
        )
    })
}

pub(super) fn rms_norm_or_fwht_q8_1_blocksum(
    dev: &UmaDevice,
    scratch: &ExecutionScratch,
    input: &GpuBuffer,
    weight: &GpuBuffer,
    cur_batch: usize,
    h: usize,
    eps: f32,
    wants_fwht_q8_1: bool,
) -> bool {
    if wants_fwht_q8_1
        && cur_batch == 1
        && h.is_multiple_of(32)
        && scratch.x_q8_qs.len >= (h / 4).next_multiple_of(4)
        && scratch.x_q8_scales.len >= h / 32
        && scratch.x_q8_sums.len >= h / 32
    {
        norm::rms_norm_fwht_q8_1_blocksum(
            dev,
            input,
            weight,
            &scratch.normed,
            &scratch.x_q8_qs,
            &scratch.x_q8_scales,
            &scratch.x_q8_sums,
            1,
            h,
            eps,
        );
        true
    } else {
        norm::rms_norm(dev, input, weight, &scratch.normed, cur_batch, h, eps);
        false
    }
}

#[allow(clippy::too_many_arguments)]
pub(super) fn linear_qkv_sep_blocksum(
    dev: &UmaDevice,
    layer: &Gemma4LayerWeights,
    scratch: &ExecutionScratch,
    fused_qk: bool,
    qkv_fwht: bool,
    qkv_rot: &GpuBuffer,
    pre_fwht_q8_1_ready: bool,
    cur_batch: usize,
) {
    if !fused_qk && let Some(wq) = &layer.wq {
        if cur_batch == 1
            && pre_fwht_q8_1_ready
            && wq.linear_prequantized_fwht_q8_1_blocksum(
                dev,
                &scratch.x_q8_qs,
                &scratch.x_q8_scales,
                &scratch.x_q8_sums,
                &scratch.q,
            )
        {
        } else if qkv_fwht && wq.expects_fwht_input() {
            wq.linear_pre_fwht(
                dev,
                qkv_rot,
                &scratch.q,
                &scratch.partial_scratch,
                cur_batch,
            );
        } else {
            wq.linear_with_q8_1_blocksum(
                dev,
                &scratch.normed,
                &scratch.q,
                &scratch.partial_scratch,
                &scratch.x_q8_qs,
                &scratch.x_q8_scales,
                &scratch.x_q8_sums,
                cur_batch,
            );
        }
    }
    if layer.has_kv_write {
        let wq_fwht = layer.wq.as_ref().map(|w| w.expects_fwht_input());
        if !fused_qk && let Some(wk) = &layer.wk {
            if qkv_fwht && wk.expects_fwht_input() {
                wk.linear_pre_fwht(
                    dev,
                    qkv_rot,
                    &scratch.k,
                    &scratch.partial_scratch,
                    cur_batch,
                );
            } else if !fused_qk && wq_fwht == Some(wk.expects_fwht_input()) {
                wk.linear_with_q8_1_reuse_x_blocksum(
                    dev,
                    &scratch.normed,
                    &scratch.k,
                    &scratch.partial_scratch,
                    &scratch.x_q8_qs,
                    &scratch.x_q8_scales,
                    &scratch.x_q8_sums,
                    cur_batch,
                );
            } else {
                wk.linear_with_q8_1_blocksum(
                    dev,
                    &scratch.normed,
                    &scratch.k,
                    &scratch.partial_scratch,
                    &scratch.x_q8_qs,
                    &scratch.x_q8_scales,
                    &scratch.x_q8_sums,
                    cur_batch,
                );
            }
        }
        if let Some(wv) = &layer.wv {
            let can_reuse = (!fused_qk && wq_fwht == Some(wv.expects_fwht_input()))
                || (layer.has_kv_write
                    && !fused_qk
                    && layer
                        .wk
                        .as_ref()
                        .is_some_and(|w| w.expects_fwht_input() == wv.expects_fwht_input()));
            if qkv_fwht && wv.expects_fwht_input() {
                wv.linear_pre_fwht(
                    dev,
                    qkv_rot,
                    &scratch.v,
                    &scratch.partial_scratch,
                    cur_batch,
                );
            } else if can_reuse {
                wv.linear_with_q8_1_reuse_x_blocksum(
                    dev,
                    &scratch.normed,
                    &scratch.v,
                    &scratch.partial_scratch,
                    &scratch.x_q8_qs,
                    &scratch.x_q8_scales,
                    &scratch.x_q8_sums,
                    cur_batch,
                );
            } else {
                wv.linear_with_q8_1_blocksum(
                    dev,
                    &scratch.normed,
                    &scratch.v,
                    &scratch.partial_scratch,
                    &scratch.x_q8_qs,
                    &scratch.x_q8_scales,
                    &scratch.x_q8_sums,
                    cur_batch,
                );
            }
        }
    }
}

pub(super) fn tp_all_reduce_gpu_x_inplace(
    dev: &UmaDevice,
    comm: &dyn CommBackend,
    scratch: &mut ExecutionScratch,
    len: usize,
) -> Result<()> {
    let x_buf = scratch.x.clone();
    dist_tp_allreduce_gpu_inplace(dev, comm, &x_buf, scratch, len)
}

#[allow(clippy::too_many_arguments)]
pub(super) fn tp_all_reduce_and_attn_post_norm_chain_ffn(
    dev: &UmaDevice,
    tp_dist: Option<&DistContext>,
    layer: &Gemma4LayerWeights,
    scratch: &mut ExecutionScratch,
    cur_batch: usize,
    h: usize,
    eps: f32,
    use_dp4a: bool,
) -> Result<bool> {
    let Some(d) = tp_dist else {
        return Ok(apply_attn_post_norm_and_chain_ffn(
            dev, layer, scratch, cur_batch, h, eps, use_dp4a,
        ));
    };
    let len = cur_batch * h;
    let dense_only = layer.ffn_moe.is_none() && layer.ffn_dense_mlp.is_some();
    let x_buf = scratch.x.clone();
    if dense_only
        && let Some(rx_buf) = dist_exchange_gpu_bf16_peer(dev, &*d.comm, &x_buf, scratch, len)?
    {
        if cur_batch == 1
            && use_dp4a
            && scratch.normed.len.is_multiple_of(4)
            && scratch.x_q8_qs.len.is_multiple_of(4)
            && is_geglu_dp4a_eligible(layer, h)
        {
            norm::fused_post_add_comm_bf16_scale_pre_rms_norm_q8_1(
                dev,
                &scratch.x,
                &rx_buf,
                &layer.attn_post_norm,
                &scratch.residual,
                &layer.ffn_norm,
                &scratch.x_q8_qs,
                &scratch.x_q8_scales,
                1,
                h,
                eps,
                1.0f32,
            );
            return Ok(true);
        }
        norm::fused_post_add_comm_bf16_scale_pre_rms_norm(
            dev,
            &scratch.x,
            &rx_buf,
            &layer.attn_post_norm,
            &scratch.residual,
            &layer.ffn_norm,
            &scratch.normed,
            cur_batch,
            h,
            eps,
            1.0f32,
        );
        return Ok(false);
    }
    if len > 0 {
        tp_all_reduce_gpu_x_inplace(dev, &*d.comm, scratch, len)?;
    }
    Ok(apply_attn_post_norm_and_chain_ffn(
        dev, layer, scratch, cur_batch, h, eps, use_dp4a,
    ))
}

#[allow(clippy::too_many_arguments)]
pub(super) fn tp_all_reduce_and_post_norm_chain_next(
    dev: &UmaDevice,
    tp_dist: Option<&DistContext>,
    post_w: &GpuBuffer,
    scratch: &mut ExecutionScratch,
    next_pre_w: Option<&GpuBuffer>,
    chain_q8_1: bool,
    rows: usize,
    cols: usize,
    eps: f32,
    out_scale: Option<f32>,
) -> Result<(bool, bool)> {
    let Some(d) = tp_dist else {
        return Ok(apply_post_norm_and_chain_next(
            dev,
            &scratch.x,
            post_w,
            &scratch.residual,
            &scratch.normed,
            &scratch.x_q8_qs,
            &scratch.x_q8_scales,
            next_pre_w,
            chain_q8_1,
            rows,
            cols,
            eps,
            out_scale,
        ));
    };
    let len = rows * cols;
    let x_buf = scratch.x.clone();
    if let Some(pre_w) = next_pre_w
        && let Some(rx_buf) = dist_exchange_gpu_bf16_peer(dev, &*d.comm, &x_buf, scratch, len)?
    {
        let sc = out_scale.unwrap_or(1.0f32);
        if chain_q8_1
            && rows == 1
            && cols.is_multiple_of(32)
            && scratch.x_q8_qs.len.is_multiple_of(4)
        {
            norm::fused_post_add_comm_bf16_scale_pre_rms_norm_q8_1(
                dev,
                &scratch.x,
                &rx_buf,
                post_w,
                &scratch.residual,
                pre_w,
                &scratch.x_q8_qs,
                &scratch.x_q8_scales,
                rows,
                cols,
                eps,
                sc,
            );
            return Ok((false, true));
        }
        norm::fused_post_add_comm_bf16_scale_pre_rms_norm(
            dev,
            &scratch.x,
            &rx_buf,
            post_w,
            &scratch.residual,
            pre_w,
            &scratch.normed,
            rows,
            cols,
            eps,
            sc,
        );
        return Ok((true, false));
    }
    if len > 0 {
        tp_all_reduce_gpu_x_inplace(dev, &*d.comm, scratch, len)?;
    }
    Ok(apply_post_norm_and_chain_next(
        dev,
        &scratch.x,
        post_w,
        &scratch.residual,
        &scratch.normed,
        &scratch.x_q8_qs,
        &scratch.x_q8_scales,
        next_pre_w,
        chain_q8_1,
        rows,
        cols,
        eps,
        out_scale,
    ))
}

pub(crate) fn gemma4_layer_active_bytes(l: &Gemma4LayerWeights, n_experts_used: usize) -> u64 {
    let mut total = l.wo.gpu_bytes();
    if let Some(wqkv) = &l.wqkv {
        total += wqkv.gpu_bytes();
    }
    if let Some(wq) = &l.wq {
        total += wq.gpu_bytes();
    }
    if let Some(wk) = &l.wk {
        total += wk.gpu_bytes();
    }
    if let Some(wv) = &l.wv {
        total += wv.gpu_bytes();
    }
    if let Some((g, u, d)) = &l.ffn_dense_mlp {
        total += g.gpu_bytes() + u.gpu_bytes() + d.gpu_bytes();
    }
    if let Some(moe) = &l.ffn_moe {
        total += moe.gpu_bytes(n_experts_used);
    }
    if let Some(m) = &l.ple_inp_gate {
        total += m.gpu_bytes();
    }
    if let Some(m) = &l.ple_proj {
        total += m.gpu_bytes();
    }
    total
}
