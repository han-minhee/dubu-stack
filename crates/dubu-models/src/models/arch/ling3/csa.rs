use super::*;
use crate::models::arch::{copy_slice, extract_strided_cols, scatter_strided_cols};
use crate::models::config::{ModelConfig, Result};
use crate::models::lora::{LoraRuntimeContext, apply_lora_2d, has_lora_target};
use crate::models::scope::ScopedRunControl;
use crate::models::scratch::{ExecutionScratch, WeightMatrix};
use dubu_kernels::kernels::{
    Device, activation, attention, attention::AttnConfig, indexer, norm, rope, rope::RopeConfig,
};
use dubu_kv::kv::{KvDType, PagedKvCache, SequenceKv};

fn batched_head_proj(
    dev: &Device,
    mat: &WeightMatrix,
    src: &GpuBuffer,
    scratch: &ExecutionScratch,
    dst: &GpuBuffer,
    batch: usize,
    local_nh: usize,
    out_per_head: usize,
    in_per_head: usize,
    dst_row_stride: usize,
) -> Result<()> {
    match mat {
        WeightMatrix::Q8_0SoA {
            qs,
            scales,
            qs_row_stride_u32,
            scales_per_row_u32,
            ..
        } => {
            dubu_kernels::kernels::gemv::batched_head_gemv_q8_0(
                dev,
                qs,
                scales,
                src,
                &scratch.x_q8_qs,
                &scratch.x_q8_scales,
                dst,
                batch,
                local_nh,
                out_per_head,
                in_per_head,
                dst_row_stride,
                *qs_row_stride_u32,
                *scales_per_row_u32,
            );
            Ok(())
        }
        WeightMatrix::F32 { buf, .. } => {
            dubu_kernels::kernels::gemv::batched_head_gemv_f32(
                dev,
                buf,
                src,
                dst,
                batch,
                local_nh,
                out_per_head,
                in_per_head,
                dst_row_stride,
            );
            Ok(())
        }
        _ => Err(crate::models::config::ModelError::Unsupported(
            "Ling3 batched_head_proj requires Q8_0SoA or F32 weight matrix".into(),
        )),
    }
}

fn ensure_csa_idx_buffers(
    dev: &Device,
    seq: &mut SequenceKv,
    kv_layer: usize,
    needed_tokens: usize,
    idx_dim: usize,
    ratio: usize,
) {
    let raw_needed = (needed_tokens * 2 * idx_dim).max(1);
    if seq
        .indexer_k_raw
        .get(&kv_layer)
        .is_none_or(|b| b.len < raw_needed)
    {
        let chunk = (4096 * 2 * idx_dim).max(1);
        let cap = raw_needed.div_ceil(chunk) * chunk;
        let new_buf = dev.empty_f32(cap);
        if let Some(old) = seq.indexer_k_raw.get(&kv_layer) {
            copy_slice(dev, old, &new_buf, 0, 0, old.len.min(cap));
        }
        seq.indexer_k_raw.insert(kv_layer, new_buf);
    }
    let n_pools = needed_tokens / ratio;
    let pool_needed = (n_pools * idx_dim).max(idx_dim);
    if seq
        .indexer_k_pool
        .get(&kv_layer)
        .is_none_or(|b| b.len < pool_needed)
    {
        let chunk = (1024 * idx_dim).max(1);
        let cap = pool_needed.div_ceil(chunk) * chunk;
        let new_buf = dev.empty_f32(cap);
        if let Some(old) = seq.indexer_k_pool.get(&kv_layer) {
            copy_slice(dev, old, &new_buf, 0, 0, old.len.min(cap));
        }
        seq.indexer_k_pool.insert(kv_layer, new_buf);
    }
}

#[allow(clippy::too_many_arguments)]
pub(super) fn gpu_forward_ling3_csa(
    dev: &Device,
    cfg: &ModelConfig,
    csa: &Ling3CsaWeights,
    normed_in: &GpuBuffer,
    o_out: &GpuBuffer,
    kv: &mut PagedKvCache,
    seq: &mut SequenceKv,
    kv_layer: usize,
    pos_start: usize,
    batch: usize,
    scratch: &mut ExecutionScratch,
    lora: Option<LoraRuntimeContext<'_>>,
    mut scoped: Option<&mut ScopedRunControl<'_>>,
) -> Result<()> {
    let l3 = &cfg.frontier.ling3;
    let h = cfg.hidden_size;
    let eps = cfg.rms_norm_eps;
    let local_nh = csa.local_nh;
    let q_lora = l3.q_lora_rank;
    let kv_lora = l3.kv_lora_rank;
    let qk_nope = l3.qk_nope_head_dim;
    let rope_dim = l3.qk_rope_head_dim;
    let key_mla = qk_nope + rope_dim;
    let v_dim = l3.v_head_dim;
    let abs_dim = kv_lora + rope_dim;
    let kq_scale = 1.0 / (key_mla as f32).sqrt();
    let theta = cfg.rope_theta;
    let block_size = kv.config.block_size;
    let row_stride_u32 = kv.layer_row_strides[kv_layer];
    let kv_q8 = kv.config.dtype == KvDType::Q8;
    let idx_dim = l3.index_head_dim;
    let idx_nh = l3.index_n_heads;
    let ratio = l3.index_compress_ratio.max(1);
    let budget = (l3.index_topk / ratio).max(1);
    let needed_tokens = pos_start + batch;
    let n_complete_pools = needed_tokens / ratio;
    let use_sparse = needed_tokens >= (budget + 1) * ratio && n_complete_pools > budget;

    let idx_w = &csa.indexer;
    ExecutionScratch::ensure_gpu_f32(dev, &mut scratch.hy4_q_a, batch * q_lora);
    ExecutionScratch::ensure_gpu_f32(dev, &mut scratch.q, batch * local_nh * key_mla.max(v_dim));
    ExecutionScratch::ensure_gpu_f32(dev, &mut scratch.k, batch * abs_dim);
    ExecutionScratch::ensure_gpu_f32(dev, &mut scratch.v, batch * kv_lora);
    ExecutionScratch::ensure_gpu_f32(dev, &mut scratch.hy4_q_nope, batch * local_nh * qk_nope);
    ExecutionScratch::ensure_gpu_f32(dev, &mut scratch.hy4_q_pe, batch * local_nh * rope_dim);
    ExecutionScratch::ensure_gpu_f32(dev, &mut scratch.hy4_q_abs, batch * local_nh * abs_dim);
    ExecutionScratch::ensure_gpu_f32(
        dev,
        &mut scratch.attn_out,
        batch * local_nh * kv_lora.max(v_dim),
    );
    ExecutionScratch::ensure_gpu_f32(dev, &mut scratch.hy4_q_gate, batch * local_nh);
    ExecutionScratch::ensure_gpu_f32(dev, &mut scratch.hy4_idx_q, batch * idx_nh * idx_dim);
    ExecutionScratch::ensure_gpu_f32(dev, &mut scratch.hy4_idx_k, batch * 2 * idx_dim);
    ExecutionScratch::ensure_gpu_f32(dev, &mut scratch.hy4_idx_iv, batch * idx_dim);
    ExecutionScratch::ensure_gpu_f32(dev, &mut scratch.hy4_idx_ig, batch * idx_dim);
    ExecutionScratch::ensure_gpu_f32(dev, &mut scratch.hy4_idx_w, batch * idx_nh);
    scratch.ensure_x_q8_1(dev, batch * local_nh, kv_lora.max(qk_nope));

    // Share one FWHT / Q8_1 quantization of `normed_in` across all input-side CSA projections.
    let use_q8 = ling3_use_q8_blocksum(h);
    let q_a_buf = scratch.hy4_q_a.clone();
    let k_buf = scratch.k.clone();
    let idx_iv_buf = scratch.hy4_idx_iv.clone();
    let idx_ig_buf = scratch.hy4_idx_ig.clone();
    let q_gate_buf = scratch.hy4_q_gate.clone();
    let idx_w_buf = scratch.hy4_idx_w.clone();
    if use_sparse {
        ling3_linear_group(
            dev,
            scratch,
            normed_in,
            batch,
            h,
            use_q8,
            &[
                (&csa.wq_a, &q_a_buf),
                (&csa.wkv_a_mqa, &k_buf),
                (&idx_w.attn_k, &idx_iv_buf),
                (&idx_w.attn_k_gate, &idx_ig_buf),
                (&csa.w_gate, &q_gate_buf),
                (&idx_w.proj, &idx_w_buf),
            ],
        );
    } else {
        ling3_linear_group(
            dev,
            scratch,
            normed_in,
            batch,
            h,
            use_q8,
            &[
                (&csa.wq_a, &q_a_buf),
                (&csa.wkv_a_mqa, &k_buf),
                (&idx_w.attn_k, &idx_iv_buf),
                (&idx_w.attn_k_gate, &idx_ig_buf),
                (&csa.w_gate, &q_gate_buf),
            ],
        );
    }

    norm::rms_norm(dev, &q_a_buf, &csa.q_a_norm, &q_a_buf, batch, q_lora, eps);
    let q_buf = scratch.q.clone();
    let idx_q_buf = scratch.hy4_idx_q.clone();
    ling3_linear_group(
        dev,
        scratch,
        &q_a_buf,
        batch,
        q_lora,
        use_q8,
        &[(&csa.wq_b, &q_buf), (&idx_w.attn_q_b, &idx_q_buf)],
    );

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
    // Ling-3.3 uses interleaved RoPE (`neox = false`) for both MLA and indexer.
    rope::rope_apply_inplace(
        dev,
        &scratch.hy4_q_pe,
        pos_start,
        batch,
        local_nh,
        rope_dim,
        RopeConfig::standard(rope_dim, theta, false),
    );
    batched_head_proj(
        dev,
        &csa.wk_b,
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

    extract_strided_cols(dev, &scratch.k, &scratch.v, batch, abs_dim, 0, kv_lora);
    norm::rms_norm(
        dev,
        &scratch.v,
        &csa.kv_a_norm,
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
            ..RopeConfig::standard(rope_dim, theta, false)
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

    // BailingCSAIndexer rotates LEADING rotary channels (`rope_offset = 0`).
    rope::rope_apply_inplace(
        dev,
        &scratch.hy4_idx_q,
        pos_start,
        batch,
        idx_nh,
        idx_dim,
        RopeConfig::standard(rope_dim, theta, !l3.indexer_rope_interleave),
    );

    ensure_csa_idx_buffers(dev, seq, kv_layer, needed_tokens, idx_dim, ratio);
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
            scatter_strided_cols(
                dev,
                &scratch.hy4_idx_iv,
                &scratch.hy4_idx_k,
                batch,
                2 * idx_dim,
                0,
                idx_dim,
            );
            scatter_strided_cols(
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
    let prev_done =
        (*seq.indexer_k_pooled_blocks.get(&kv_layer).unwrap_or(&0)).min(pos_start / ratio);
    if n_complete_pools > prev_done {
        let ik_raw = seq.indexer_k_raw.get(&kv_layer).unwrap();
        let ik_pool = seq.indexer_k_pool.get(&kv_layer).unwrap();
        indexer::csa_kpool_finalize(
            dev,
            ik_raw,
            &idx_w.attn_k_gate_ape,
            &idx_w.k_norm_w,
            &idx_w.k_norm_b,
            ik_pool,
            prev_done,
            n_complete_pools - prev_done,
            ratio,
            idx_dim,
            rope_dim,
            0,
            theta,
            l3.index_k_norm_eps,
            !l3.indexer_rope_interleave,
        );
        seq.indexer_k_pooled_blocks
            .insert(kv_layer, n_complete_pools);
    }

    if use_sparse {
        let max_sel = (budget + 1) * ratio;
        scratch.ensure_hy4_idx(dev, batch, n_complete_pools, max_sel);
        let ik_pool = seq.indexer_k_pool.get(&kv_layer).unwrap();
        // Raw weights_proj(x) with NO 1/sqrt(idx_dim * idx_nh) scaling per BailingCSAIndexer.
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
            ratio,
        );
        indexer::hy4_select_topk_blocks(
            dev,
            &scratch.hy4_idx_scores,
            &scratch.hy4_idx_sel_pos,
            &scratch.hy4_idx_sel_cnt,
            batch,
            pos_start,
            n_complete_pools,
            budget,
            ratio,
            max_sel,
        );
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
            max_sel,
            kv_q8,
            AttnConfig {
                scale: kq_scale,
                window_size: 0,
                sinks: None,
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
                sinks: None,
            },
        );
    }

    batched_head_proj(
        dev,
        &csa.wv_b,
        &scratch.attn_out,
        scratch,
        &scratch.q,
        batch,
        local_nh,
        v_dim,
        kv_lora,
        v_dim,
    )?;
    activation::mul_head_sigmoid_gate(
        dev,
        &scratch.q,
        &scratch.hy4_q_gate,
        &scratch.attn_out,
        batch,
        local_nh,
        v_dim,
    );
    let attn_out = scratch.attn_out.clone();
    ling3_linear(dev, scratch, &csa.wo, &attn_out, o_out, batch, use_q8);
    let wo_key = format!("blk.{kv_layer}.attn_output.weight");
    if has_lora_target(lora, &wo_key) {
        apply_lora_2d(
            dev,
            lora,
            &wo_key,
            &attn_out,
            o_out,
            &scratch.lora_h,
            batch,
            h,
        );
    }
    if let Some(sc) = scoped.as_deref_mut() {
        sc.record_last_row_io(dev, wo_key, &attn_out, local_nh * v_dim, o_out, h, batch)?;
    }
    Ok(())
}
