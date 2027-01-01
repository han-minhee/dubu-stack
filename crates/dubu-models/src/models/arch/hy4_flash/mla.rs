use super::*;

use super::{copy_slice, extract_strided_cols, scatter_strided_cols};
use crate::models::config::{ModelConfig, Result};
use crate::models::dist::DistContext;
use crate::models::scratch::{ExecutionScratch, WeightMatrix};
use dubu_kernels::kernels::{
    activation, attention, attention::AttnConfig, backend::Device, indexer, norm, rope,
    rope::RopeConfig,
};
use dubu_kv::kv::{KvDType, PagedKvCache, SequenceKv};
use std::time::Instant;

pub(super) fn ensure_hy4_idx_kv_buffers(
    dev: &Device,
    seq: &mut SequenceKv,
    kv_layer: usize,
    needed_tokens: usize,
    idx_dim: usize,
    kpool: usize,
) {
    let raw_needed = (needed_tokens * 2 * idx_dim).max(1);
    let grow_raw = seq
        .indexer_k_raw
        .get(&kv_layer)
        .is_none_or(|b| b.len < raw_needed);
    if grow_raw {
        let chunk = (4096 * 2 * idx_dim).max(1);
        let cap = raw_needed.div_ceil(chunk) * chunk;
        let new_buf = dev.empty_f32(cap);
        if let Some(old) = seq.indexer_k_raw.get(&kv_layer) {
            let copy_len = old.len.min(cap);
            copy_slice(dev, old, &new_buf, 0, 0, copy_len);
        }
        seq.indexer_k_raw.insert(kv_layer, new_buf);
    }

    let n_pools = needed_tokens / kpool;
    let pool_needed = (n_pools * idx_dim).max(idx_dim);
    let grow_pool = seq
        .indexer_k_pool
        .get(&kv_layer)
        .is_none_or(|b| b.len < pool_needed);
    if grow_pool {
        let chunk = (1024 * idx_dim).max(1);
        let cap = pool_needed.div_ceil(chunk) * chunk;
        let new_buf = dev.empty_f32(cap);
        if let Some(old) = seq.indexer_k_pool.get(&kv_layer) {
            let copy_len = old.len.min(cap);
            copy_slice(dev, old, &new_buf, 0, 0, copy_len);
        }
        seq.indexer_k_pool.insert(kv_layer, new_buf);
    }
}

pub(super) fn linear_can_q8_1(m: &WeightMatrix) -> bool {
    matches!(
        m,
        WeightMatrix::Q8_0SoA { rows, cols, .. } if *rows >= 64 && cols.is_multiple_of(32)
    )
}

#[allow(clippy::too_many_arguments)]
pub(super) fn gpu_forward_hy4_mla(
    dev: &Device,
    cfg: &ModelConfig,
    mla: &Hy4FlashMlaWeights,
    kv: &mut PagedKvCache,
    seq: &mut SequenceKv,
    kv_layer: usize,
    pos_start: usize,
    batch: usize,
    scratch: &mut ExecutionScratch,
    tp_dist: Option<&DistContext>,
    mut prof: Option<&mut Hy4FlashDecodeProfile>,
) -> Result<()> {
    let hy = &cfg.frontier.hy4;
    let h = cfg.hidden_size;
    let eps = cfg.rms_norm_eps;
    let local_nh = mla.local_nh;
    let kv_lora = hy.kv_lora_rank;
    let rope_dim = cfg.frontier.rope_dim;
    let key_mla = hy.key_length_mla;
    let qk_nope = key_mla - rope_dim;
    let v_mla = hy.value_length_mla;
    let kq_scale = 1.0 / (key_mla as f32).sqrt();
    let theta_l = if mla.is_swa {
        hy.rope_freq_base_swa
    } else {
        cfg.rope_theta
    };
    let abs_dim = kv_lora + rope_dim; // 576
    let block_size = kv.config.block_size;
    let row_stride_u32 = kv.layer_row_strides[kv_layer];
    let kv_q8 = kv.config.dtype == KvDType::Q8;

    let t0 = Instant::now();
    // Quantize normalized input once and reuse across wq_a, wkv_a_mqa, wqkv_gate (and idx_k).
    let mla_q8_ready = linear_can_q8_1(&mla.wq_a);
    if mla_q8_ready || (batch == 1 && mla.wq_a.supports_fwht_q8_1_dp4a(dev)) {
        mla.wq_a.linear_with_q8_1_blocksum(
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
        mla.wq_a.linear(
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
        &mla.q_a_norm,
        &scratch.hy4_q_a,
        batch,
        hy.q_lora_rank,
        eps,
    );
    mla.wq_b.linear(
        dev,
        &scratch.hy4_q_a,
        &scratch.q,
        &scratch.partial_scratch,
        batch,
    );
    if mla_q8_ready {
        mla.wkv_a_mqa.linear_with_q8_1_reuse_x(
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
        mla.wkv_a_mqa.linear(
            dev,
            &scratch.normed,
            &scratch.k,
            &scratch.partial_scratch,
            batch,
        );
    }
    if let Some(p) = prof.as_deref_mut() {
        let _ = dev.sync();
        p.mla_proj_ms += t0.elapsed().as_secs_f64() * 1e3;
    }

    let t_rk = Instant::now();
    // Split q [batch, local_nh * key_mla] into q_nope [batch * local_nh, qk_nope] and q_pe [batch * local_nh, rope_dim].
    extract_strided_cols(
        dev,
        &scratch.q,
        &scratch.hy4_q_nope,
        batch * local_nh,
        key_mla,
        0,
        qk_nope,
    );
    extract_strided_cols(
        dev,
        &scratch.q,
        &scratch.hy4_q_pe,
        batch * local_nh,
        key_mla,
        qk_nope,
        rope_dim,
    );
    rope::rope_apply_inplace(
        dev,
        &scratch.hy4_q_pe,
        pos_start,
        batch,
        local_nh,
        rope_dim,
        RopeConfig::standard(rope_dim, theta_l, false),
    );
    hy4_batched_head_proj(
        dev,
        &mla.wk_b,
        &scratch.hy4_q_nope,
        scratch,
        &scratch.hy4_q_abs,
        batch,
        local_nh,
        kv_lora,
        qk_nope,
        abs_dim,
    )?;
    scatter_strided_cols(
        dev,
        &scratch.hy4_q_pe,
        &scratch.hy4_q_abs,
        batch * local_nh,
        abs_dim,
        kv_lora,
        rope_dim,
    );

    // K/V latent: k_norm = rms_norm(k[..kv_lora]), k_pe = rope(k[kv_lora..abs_dim]) -> write tied K==V cache.
    extract_strided_cols(dev, &scratch.k, &scratch.v, batch, abs_dim, 0, kv_lora);
    norm::rms_norm(
        dev,
        &scratch.v,
        &mla.kv_a_norm,
        &scratch.v,
        batch,
        kv_lora,
        eps,
    );
    scatter_strided_cols(dev, &scratch.v, &scratch.k, batch, abs_dim, 0, kv_lora);
    rope::rope_apply_inplace(
        dev,
        &scratch.k,
        pos_start,
        batch,
        1,
        abs_dim,
        RopeConfig {
            rope_offset: kv_lora,
            ..RopeConfig::standard(rope_dim, theta_l, false)
        },
    );
    rope::kv_write_tied_only(
        dev,
        &scratch.k,
        &seq.gpu_table,
        &kv.k_layers[kv_layer],
        pos_start,
        batch,
        1,
        abs_dim,
        block_size,
        row_stride_u32,
        kv_q8,
    );
    if let Some(p) = prof.as_deref_mut() {
        let _ = dev.sync();
        p.rope_kv_ms += t_rk.elapsed().as_secs_f64() * 1e3;
    }

    if let Some(idx_w) = &mla.indexer {
        let t_idx = Instant::now();
        let idx_dim = hy.indexer_dim;
        let idx_nh = hy.indexer_heads;
        let kpool = hy.indexer_kpool.max(1);
        let needed_tokens = pos_start + batch;

        // Indexer Q from q_a_normed + trailing RoPE.
        idx_w.attn_q_b.linear(
            dev,
            &scratch.hy4_q_a,
            &scratch.hy4_idx_q,
            &scratch.partial_scratch,
            batch,
        );
        rope::rope_apply_inplace(
            dev,
            &scratch.hy4_idx_q,
            pos_start,
            batch,
            idx_nh,
            idx_dim,
            RopeConfig {
                rope_offset: idx_dim - rope_dim,
                ..RopeConfig::standard(rope_dim, theta_l, false)
            },
        );

        // Indexer K -> compressor (value + gate) -> append into seq.indexer_k_raw[kv_layer].
        if mla_q8_ready {
            idx_w.attn_k.linear_with_q8_1_reuse_x(
                dev,
                &scratch.normed,
                &scratch.hy4_idx_k,
                &scratch.partial_scratch,
                &scratch.x_q8_qs_alt,
                &scratch.x_q8_scales_alt,
                &scratch.x_q8_sums_alt,
                batch,
            );
        } else {
            idx_w.attn_k.linear(
                dev,
                &scratch.normed,
                &scratch.hy4_idx_k,
                &scratch.partial_scratch,
                batch,
            );
        }
        norm::rms_norm(
            dev,
            &scratch.hy4_idx_k,
            &idx_w.k_norm,
            &scratch.hy4_idx_k,
            batch,
            idx_dim,
            eps,
        );
        let idx_k_q8_ready = linear_can_q8_1(&idx_w.comp_val);
        if idx_k_q8_ready {
            idx_w.comp_val.linear_with_q8_1_blocksum(
                dev,
                &scratch.hy4_idx_k,
                &scratch.hy4_idx_iv,
                &scratch.partial_scratch,
                &scratch.x_q8_qs,
                &scratch.x_q8_scales,
                &scratch.x_q8_sums,
                batch,
            );
            idx_w.comp_gate.linear_with_q8_1_reuse_x(
                dev,
                &scratch.hy4_idx_k,
                &scratch.hy4_idx_ig,
                &scratch.partial_scratch,
                &scratch.x_q8_qs,
                &scratch.x_q8_scales,
                &scratch.x_q8_sums,
                batch,
            );
        } else {
            idx_w.comp_val.linear(
                dev,
                &scratch.hy4_idx_k,
                &scratch.hy4_idx_iv,
                &scratch.partial_scratch,
                batch,
            );
            idx_w.comp_gate.linear(
                dev,
                &scratch.hy4_idx_k,
                &scratch.hy4_idx_ig,
                &scratch.partial_scratch,
                batch,
            );
        }

        ensure_hy4_idx_kv_buffers(dev, seq, kv_layer, needed_tokens, idx_dim, kpool);
        {
            let ik_raw = seq.indexer_k_raw.get(&kv_layer).unwrap();
            if batch == 1 {
                let dst_off = pos_start * 2 * idx_dim;
                copy_slice(dev, &scratch.hy4_idx_iv, ik_raw, 0, dst_off, idx_dim);
                copy_slice(
                    dev,
                    &scratch.hy4_idx_ig,
                    ik_raw,
                    0,
                    dst_off + idx_dim,
                    idx_dim,
                );
            } else {
                // Interleave `[iv | ig]` across the full prefill batch in 3 launches instead of `2*batch`.
                crate::models::arch::scatter_strided_cols(
                    dev,
                    &scratch.hy4_idx_iv,
                    &scratch.hy4_idx_k,
                    batch,
                    2 * idx_dim,
                    0,
                    idx_dim,
                );
                crate::models::arch::scatter_strided_cols(
                    dev,
                    &scratch.hy4_idx_ig,
                    &scratch.hy4_idx_k,
                    batch,
                    2 * idx_dim,
                    idx_dim,
                    idx_dim,
                );
                copy_slice(
                    dev,
                    &scratch.hy4_idx_k,
                    ik_raw,
                    0,
                    pos_start * 2 * idx_dim,
                    batch * 2 * idx_dim,
                );
            }
        }
        let n_complete_pools = needed_tokens / kpool;
        let prev_done =
            (*seq.indexer_k_pooled_blocks.get(&kv_layer).unwrap_or(&0)).min(pos_start / kpool);
        if n_complete_pools > prev_done {
            let ik_raw = seq.indexer_k_raw.get(&kv_layer).unwrap();
            let ik_pool = seq.indexer_k_pool.get(&kv_layer).unwrap();
            indexer::hy4_kpool_finalize(
                dev,
                ik_raw,
                &idx_w.comp_ape,
                &idx_w.comp_norm,
                ik_pool,
                prev_done,
                n_complete_pools - prev_done,
                kpool,
                idx_dim,
                rope_dim,
                idx_dim - rope_dim,
                theta_l,
                eps,
                false,
            );
            seq.indexer_k_pooled_blocks
                .insert(kv_layer, n_complete_pools);
        }

        // Sparse attention when sequence exceeds top_k, otherwise dense full MLA.
        let use_sparse = needed_tokens > hy.indexer_top_k && n_complete_pools > 0;
        let mut sparse_max_sel = 0usize;
        if use_sparse {
            if mla_q8_ready {
                idx_w.proj.linear_with_q8_1_reuse_x(
                    dev,
                    &scratch.normed,
                    &scratch.hy4_idx_w,
                    &scratch.partial_scratch,
                    &scratch.x_q8_qs_alt,
                    &scratch.x_q8_scales_alt,
                    &scratch.x_q8_sums_alt,
                    batch,
                );
            } else {
                idx_w.proj.linear(
                    dev,
                    &scratch.normed,
                    &scratch.hy4_idx_w,
                    &scratch.partial_scratch,
                    batch,
                );
            }
            let w_scale = 1.0 / ((idx_dim * idx_nh) as f32).sqrt();
            activation::scale_inplace(dev, &scratch.hy4_idx_w, batch * idx_nh, w_scale);
            let n_avail_pools = (needed_tokens - 1) / kpool + 1;
            let n_top_pools = (hy.indexer_top_k / kpool)
                .saturating_sub(usize::from(hy.indexer_kpool_select_tail));
            let max_sel = (n_top_pools + usize::from(hy.indexer_kpool_select_tail)) * kpool;
            scratch.ensure_hy4_idx(dev, batch, n_avail_pools, max_sel);
            if n_complete_pools > 0 {
                let ik_pool = seq.indexer_k_pool.get(&kv_layer).unwrap();
                indexer::hy4_lightning_score_pools(
                    dev,
                    &scratch.hy4_idx_q,
                    ik_pool,
                    &scratch.hy4_idx_w,
                    &scratch.hy4_idx_scores,
                    batch,
                    pos_start,
                    idx_nh,
                    idx_dim,
                    n_complete_pools,
                    kpool,
                );
            }
            indexer::hy4_select_topk_blocks(
                dev,
                &scratch.hy4_idx_scores,
                &scratch.hy4_idx_sel_pos,
                &scratch.hy4_idx_sel_cnt,
                batch,
                pos_start,
                n_complete_pools,
                n_top_pools,
                kpool,
                max_sel,
            );
            sparse_max_sel = max_sel;
        }
        if let Some(p) = prof.as_deref_mut() {
            let _ = dev.sync();
            p.indexer_ms += t_idx.elapsed().as_secs_f64() * 1e3;
        }

        let t_attn = Instant::now();
        if use_sparse {
            attention::sparse_flash_attention_mla_absorbed(
                dev,
                &scratch.hy4_q_abs,
                &seq.gpu_table,
                &kv.k_layers[kv_layer],
                &scratch.hy4_idx_sel_pos,
                &scratch.hy4_idx_sel_cnt,
                &scratch.attn_out,
                Some(&scratch.attn_split_out),
                batch,
                local_nh,
                abs_dim,
                kv_lora,
                block_size,
                row_stride_u32,
                sparse_max_sel,
                kv_q8,
                AttnConfig {
                    scale: kq_scale,
                    window_size: 0,
                    sinks: Some(&mla.attn_sinks),
                },
            );
        } else {
            attention::flash_attention_mla_absorbed(
                dev,
                &scratch.hy4_q_abs,
                &seq.gpu_table,
                &kv.k_layers[kv_layer],
                &scratch.attn_out,
                Some(&scratch.attn_split_out),
                pos_start,
                batch,
                local_nh,
                abs_dim,
                kv_lora,
                block_size,
                row_stride_u32,
                kv_q8,
                AttnConfig {
                    scale: kq_scale,
                    window_size: 0,
                    sinks: Some(&mla.attn_sinks),
                },
            );
        }
        if let Some(p) = prof.as_deref_mut() {
            let _ = dev.sync();
            p.attn_ms += t_attn.elapsed().as_secs_f64() * 1e3;
        }
    } else {
        let t_attn = Instant::now();
        let win = if mla.is_swa {
            cfg.frontier.sliding_window
        } else {
            0
        };
        attention::flash_attention_mla_absorbed(
            dev,
            &scratch.hy4_q_abs,
            &seq.gpu_table,
            &kv.k_layers[kv_layer],
            &scratch.attn_out,
            Some(&scratch.attn_split_out),
            pos_start,
            batch,
            local_nh,
            abs_dim,
            kv_lora,
            block_size,
            row_stride_u32,
            kv_q8,
            AttnConfig {
                scale: kq_scale,
                window_size: win,
                sinks: Some(&mla.attn_sinks),
            },
        );
        if let Some(p) = prof.as_deref_mut() {
            let _ = dev.sync();
            p.attn_ms += t_attn.elapsed().as_secs_f64() * 1e3;
        }
    }

    let t_out = Instant::now();
    // V expansion [batch, local_nh, kv_lora=512] -> [batch, local_nh, v_mla=256], sigmoid gate, wo, AllReduce, post_norm.
    hy4_batched_head_proj(
        dev,
        &mla.wv_b,
        &scratch.attn_out,
        scratch,
        &scratch.q,
        batch,
        local_nh,
        v_mla,
        kv_lora,
        v_mla,
    )?;
    if mla_q8_ready {
        mla.wqkv_gate.linear_with_q8_1_reuse_x(
            dev,
            &scratch.normed,
            &scratch.hy4_q_gate,
            &scratch.partial_scratch,
            &scratch.x_q8_qs_alt,
            &scratch.x_q8_scales_alt,
            &scratch.x_q8_sums_alt,
            batch,
        );
    } else {
        mla.wqkv_gate.linear(
            dev,
            &scratch.normed,
            &scratch.hy4_q_gate,
            &scratch.partial_scratch,
            batch,
        );
    }
    activation::sigmoid_mul(
        dev,
        &scratch.q,
        &scratch.hy4_q_gate,
        &scratch.attn_out,
        batch * local_nh * v_mla,
    );
    mla.wo.linear(
        dev,
        &scratch.attn_out,
        &scratch.hy4_block_out,
        &scratch.partial_scratch,
        batch,
    );
    if let Some(p) = prof.as_deref_mut() {
        let _ = dev.sync();
        p.attn_out_ms += t_out.elapsed().as_secs_f64() * 1e3;
    }

    hy4_all_reduce_block_out_and_rms_norm(
        dev,
        tp_dist,
        scratch,
        &mla.post_norm,
        batch,
        h,
        eps,
        prof,
    )?;
    Ok(())
}
