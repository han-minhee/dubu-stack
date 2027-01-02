use super::super::super::*;
use crate::models::arch::copy_slice;
use crate::models::config::{ModelConfig, ModelError, Result};
use crate::models::scratch::ExecutionScratch;
use dubu_kernels::kernels::{Device, attention, indexer, norm, quant, rope};
use dubu_kv::kv::{PagedKvCache, SequenceKv};
use std::time::Instant;

#[allow(clippy::too_many_arguments)]
pub(super) fn run_minimax_m3_layer_attn(
    dev: &Device,
    cfg: &ModelConfig,
    layer: &MiniMaxM3LayerWeights,
    gl: usize,
    kv: &mut PagedKvCache,
    seq: &mut SequenceKv,
    scratch: &mut ExecutionScratch,
    start_pos: usize,
    batch: usize,
    total_tokens: usize,
    max_len: usize,
    _h: usize,
    hd: usize,
    eps: f32,
    rot_dim: usize,
    bsize: usize,
    n_blocks: usize,
    local_nh: usize,
    local_nkv: usize,
    kv_head_offset: usize,
    attn_scale: f32,
    is_q4h: bool,
    v_q_bits: u32,
    is_tp: bool,
    draft_only: bool,
    mut normed_q8_ready: bool,
    mm: &crate::models::config::MiniMaxM3Config,
    npu_prefill: Option<&dubu_npu::npu::NpuSession>,
    mut profile: Option<&mut MiniMaxM3DecodeProfile>,
) -> Result<()> {
    // Step C: RoPE + KV write + MSA Indexer + Attention + O_proj
    if is_q4h {
        let v_row_stride_u32 = kv.config.layer_v_row_stride_u32(gl);
        let t_rope = Instant::now();
        rope::fused_rope_fwht_kv_asym_write(
            dev,
            &scratch.q,
            &scratch.k,
            &scratch.v,
            Some(&layer.q_norm),
            Some(&layer.k_norm),
            &scratch.mm_q_rot,
            &seq.gpu_table,
            &kv.k_layers[gl],
            &kv.v_layers[gl],
            start_pos,
            batch,
            local_nh,
            local_nkv,
            hd,
            rot_dim,
            kv.config.block_size,
            kv.layer_row_strides[gl],
            v_row_stride_u32,
            cfg.rope_theta,
            eps,
            cfg.rope_neox,
            v_q_bits,
        );
        if profile.is_some() {
            let _ = dev.sync();
            if let Some(p) = profile.as_mut() {
                p.rope_kv_write_ms += t_rope.elapsed().as_secs_f64() * 1e3;
            }
        }

        let t_idx = Instant::now();
        let mut msa_ready = false;
        if layer.is_msa
            && let (Some(iq_proj), Some(ik_proj)) = (&layer.index_q_proj, &layer.index_k_proj)
        {
            let idim = mm.msa_indexer_dim;
            let n_iq_heads = iq_proj.rows() / idim;
            let k_sel = mm.msa_top_k.max(1);
            let need_msa = total_tokens > k_sel * bsize;
            let iq_heads_run = if need_msa { n_iq_heads } else { 0 };
            if need_msa {
                if normed_q8_ready {
                    iq_proj.linear_with_q8_1_reuse_x(
                        dev,
                        &scratch.normed,
                        &scratch.mm_iq,
                        &scratch.partial_scratch,
                        &scratch.x_q8_qs,
                        &scratch.x_q8_scales,
                        &scratch.x_q8_sums,
                        batch,
                    );
                } else {
                    iq_proj.linear_with_q8_1(
                        dev,
                        &scratch.normed,
                        &scratch.mm_iq,
                        &scratch.partial_scratch,
                        &scratch.x_q8_qs,
                        &scratch.x_q8_scales,
                        &scratch.x_q8_sums,
                        batch,
                    );
                    normed_q8_ready = true;
                }
            }
            if normed_q8_ready {
                ik_proj.linear_with_q8_1_reuse_x(
                    dev,
                    &scratch.normed,
                    &scratch.mm_ik,
                    &scratch.partial_scratch,
                    &scratch.x_q8_qs,
                    &scratch.x_q8_scales,
                    &scratch.x_q8_sums,
                    batch,
                );
            } else {
                ik_proj.linear_with_q8_1(
                    dev,
                    &scratch.normed,
                    &scratch.mm_ik,
                    &scratch.partial_scratch,
                    &scratch.x_q8_qs,
                    &scratch.x_q8_scales,
                    &scratch.x_q8_sums,
                    batch,
                );
            }
            if let (Some(iqn), Some(ikn)) = (&layer.index_q_norm, &layer.index_k_norm) {
                rope::fused_msa_ik_norm_rope_q4h_write(
                    dev,
                    &scratch.mm_iq,
                    &scratch.mm_ik,
                    iqn,
                    ikn,
                    &scratch.mm_iq_rot,
                    &seq.gpu_table,
                    &kv.indexer_k_layers[gl],
                    start_pos,
                    batch,
                    iq_heads_run,
                    idim,
                    rot_dim.min(idim),
                    kv.config.block_size,
                    kv.indexer_row_strides[gl],
                    cfg.rope_theta,
                    eps,
                    cfg.rope_neox,
                );
            } else {
                if need_msa && let Some(iqn) = &layer.index_q_norm {
                    let tmp = dev.empty_f32(batch * n_iq_heads * idim);
                    norm::rms_norm(
                        dev,
                        &scratch.mm_iq,
                        iqn,
                        &tmp,
                        batch * n_iq_heads,
                        idim,
                        eps,
                    );
                    copy_slice(dev, &tmp, &scratch.mm_iq, 0, 0, batch * n_iq_heads * idim);
                }
                if let Some(ikn) = &layer.index_k_norm {
                    let tmp = dev.empty_f32(batch * idim);
                    norm::rms_norm(dev, &scratch.mm_ik, ikn, &tmp, batch, idim, eps);
                    copy_slice(dev, &tmp, &scratch.mm_ik, 0, 0, batch * idim);
                }
                rope::fused_msa_ik_rope_q4h_write(
                    dev,
                    &scratch.mm_iq,
                    &scratch.mm_ik,
                    &scratch.mm_iq_rot,
                    &seq.gpu_table,
                    &kv.indexer_k_layers[gl],
                    start_pos,
                    batch,
                    iq_heads_run,
                    idim,
                    rot_dim.min(idim),
                    kv.config.block_size,
                    kv.indexer_row_strides[gl],
                    cfg.rope_theta,
                    eps,
                    cfg.rope_neox,
                );
            }

            // Only run MSA scoring + GPU top-K when total tokens exceed `top_k * block_size`.
            if need_msa {
                let iq_offset = if is_tp && n_iq_heads > local_nkv {
                    kv_head_offset
                } else {
                    0
                };
                scratch.ensure_mm_msa_scores(
                    dev,
                    batch * local_nkv * n_blocks,
                    batch * local_nkv * k_sel,
                );
                indexer::msa_score_blocks_q4h(
                    dev,
                    &scratch.mm_iq_rot,
                    &seq.gpu_table,
                    &kv.indexer_k_layers[gl],
                    &scratch.mm_msa_scores,
                    batch,
                    start_pos,
                    n_iq_heads,
                    iq_offset,
                    local_nkv,
                    idim,
                    kv.config.block_size,
                    kv.indexer_row_strides[gl],
                    bsize,
                    n_blocks,
                    mm.msa_local_blocks,
                );
                if n_blocks > 512 {
                    let st_need = batch * local_nkv * n_blocks.div_ceil(256) * k_sel;
                    scratch.ensure_mm_msa_stage(dev, st_need);
                }
                indexer::msa_topk_blocks_gpu_ex(
                    dev,
                    &scratch.mm_msa_scores,
                    &scratch.mm_msa_sel_blocks,
                    Some((&scratch.mm_msa_stage_vals, &scratch.mm_msa_stage_idxs)),
                    batch,
                    local_nkv,
                    n_blocks,
                    k_sel,
                );
                msa_ready = true;
            }
        }
        if profile.is_some() {
            let _ = dev.sync();
            if let Some(p) = profile.as_mut() {
                p.indexer_ms += t_idx.elapsed().as_secs_f64() * 1e3;
            }
        }

        let t_attn = Instant::now();
        let n_splits = if batch <= 8 && total_tokens >= 512 {
            16
        } else if batch <= 8 && total_tokens >= 256 {
            8
        } else if batch <= 8 && total_tokens >= 64 {
            4
        } else {
            1
        };
        if msa_ready {
            if v_q_bits != 4 {
                return Err(ModelError::Unsupported(format!(
                    "MSA sparse attention requires 4-bit V KV cache (Q4), got {:?}",
                    kv.config.dtype
                )));
            }
            let k_sel = mm.msa_top_k.max(1);
            let sp = n_splits.max(1);
            scratch.ensure_mm_attn_partial(
                dev,
                batch * local_nh * sp * hd,
                batch * local_nh * sp * 2,
            );
            quant::sparse_flash_attention_kv_q4h_split(
                dev,
                &scratch.mm_q_rot,
                &scratch.mm_msa_sel_blocks,
                &seq.gpu_table,
                &kv.k_layers[gl],
                &kv.v_layers[gl],
                &scratch.mm_attn_partial_out,
                &scratch.mm_attn_partial_ml,
                &scratch.mm_attn_out_rot,
                batch,
                start_pos,
                local_nh,
                local_nkv,
                hd,
                kv.config.block_size,
                bsize,
                k_sel,
                kv.layer_row_strides[gl],
                attn_scale,
                sp,
            );
        } else if v_q_bits != 4 {
            let sp = n_splits.max(1);
            if sp > 1 {
                scratch.ensure_mm_attn_partial(
                    dev,
                    batch * local_nh * sp * hd,
                    batch * local_nh * sp * 2,
                );
            }
            let (po, pm) = if sp > 1 {
                (
                    Some(&scratch.mm_attn_partial_out),
                    Some(&scratch.mm_attn_partial_ml),
                )
            } else {
                (None, None)
            };
            let v_row_stride_u32 = kv.config.layer_v_row_stride_u32(gl);
            if v_q_bits == 3 {
                quant::flash_attention_kv_k4v3h_ex(
                    dev,
                    &scratch.mm_q_rot,
                    &seq.gpu_table,
                    &kv.k_layers[gl],
                    &kv.v_layers[gl],
                    &scratch.mm_attn_out_rot,
                    po,
                    pm,
                    batch,
                    start_pos,
                    local_nh,
                    local_nkv,
                    hd,
                    kv.config.block_size,
                    kv.layer_row_strides[gl],
                    v_row_stride_u32,
                    attn_scale,
                    0,
                );
            } else {
                quant::flash_attention_kv_k4v2h_ex(
                    dev,
                    &scratch.mm_q_rot,
                    &seq.gpu_table,
                    &kv.k_layers[gl],
                    &kv.v_layers[gl],
                    &scratch.mm_attn_out_rot,
                    po,
                    pm,
                    batch,
                    start_pos,
                    local_nh,
                    local_nkv,
                    hd,
                    kv.config.block_size,
                    kv.layer_row_strides[gl],
                    v_row_stride_u32,
                    attn_scale,
                    0,
                );
            }
        } else if n_splits == 1 {
            quant::flash_attention_kv_q4h(
                dev,
                &scratch.mm_q_rot,
                &seq.gpu_table,
                &kv.k_layers[gl],
                &kv.v_layers[gl],
                &scratch.mm_attn_out_rot,
                batch,
                start_pos,
                local_nh,
                local_nkv,
                hd,
                kv.config.block_size,
                kv.layer_row_strides[gl],
                attn_scale,
            );
        } else {
            scratch.ensure_mm_attn_partial(
                dev,
                batch * local_nh * n_splits * hd,
                batch * local_nh * n_splits * 2,
            );
            quant::flash_attention_kv_q4h_split(
                dev,
                &scratch.mm_q_rot,
                &seq.gpu_table,
                &kv.k_layers[gl],
                &kv.v_layers[gl],
                &scratch.mm_attn_partial_out,
                &scratch.mm_attn_partial_ml,
                &scratch.mm_attn_out_rot,
                batch,
                start_pos,
                local_nh,
                local_nkv,
                hd,
                kv.config.block_size,
                kv.layer_row_strides[gl],
                attn_scale,
                n_splits,
            );
        }
        if profile.is_some() {
            let _ = dev.sync();
            if let Some(p) = profile.as_mut() {
                p.attn_ms += t_attn.elapsed().as_secs_f64() * 1e3;
            }
        }

        let t_o = Instant::now();
        let o_dst = if is_tp {
            &scratch.mm_comm_buf
        } else {
            &scratch.x
        };
        if layer.wo.expects_fwht_input() {
            if draft_only {
                layer.wo.linear_draft_pre_fwht(
                    dev,
                    &scratch.mm_attn_out_rot,
                    o_dst,
                    &scratch.partial_scratch,
                    batch,
                );
            } else if !(batch > 1
                && npu_prefill.is_some_and(|n| {
                    crate::models::npu_bridge::try_linear_m_split_gpu_npu(
                        dev,
                        Some(n),
                        &layer.wo,
                        &scratch.mm_attn_out_rot,
                        o_dst,
                        &scratch.partial_scratch,
                        batch,
                        true,
                    ) || crate::models::npu_bridge::try_linear_npu(
                        dev,
                        n,
                        &layer.wo,
                        &scratch.mm_attn_out_rot,
                        o_dst,
                        batch,
                        true,
                    )
                }))
            {
                layer.wo.linear_pre_fwht(
                    dev,
                    &scratch.mm_attn_out_rot,
                    o_dst,
                    &scratch.partial_scratch,
                    batch,
                );
            }
        } else {
            quant::fwht_rows_block32(
                dev,
                &scratch.mm_attn_out_rot,
                &scratch.attn_out,
                batch * local_nh * hd,
            );
            if !(batch > 1
                && !draft_only
                && npu_prefill.is_some_and(|n| {
                    crate::models::npu_bridge::try_linear_m_split_gpu_npu(
                        dev,
                        Some(n),
                        &layer.wo,
                        &scratch.attn_out,
                        o_dst,
                        &scratch.partial_scratch,
                        batch,
                        false,
                    ) || crate::models::npu_bridge::try_linear_npu(
                        dev,
                        n,
                        &layer.wo,
                        &scratch.attn_out,
                        o_dst,
                        batch,
                        false,
                    )
                }))
            {
                layer.wo.linear(
                    dev,
                    &scratch.attn_out,
                    o_dst,
                    &scratch.partial_scratch,
                    batch,
                );
            }
        }
        if profile.is_some() {
            let _ = dev.sync();
            if let Some(p) = profile.as_mut() {
                p.o_proj_ms += t_o.elapsed().as_secs_f64() * 1e3;
            }
        }
    } else {
        // Legacy F16 / Q8_0 KV cache path
        let t_rope = Instant::now();
        let mut rcfg = rope::RopeConfig::standard(hd, cfg.rope_theta, cfg.rope_neox);
        rcfg.rot_dim = rot_dim;
        rope::fused_rope_kv_write_ex(
            dev,
            &scratch.q,
            &scratch.k,
            &scratch.v,
            Some(&layer.q_norm),
            Some(&layer.k_norm),
            &seq.gpu_table,
            &kv.k_layers[gl],
            &kv.v_layers[gl],
            start_pos,
            batch,
            local_nh,
            local_nkv,
            hd,
            kv.config.block_size,
            kv.layer_row_strides[gl],
            eps,
            kv.config.dtype.is_q8(),
            rcfg,
        );
        if profile.is_some() {
            let _ = dev.sync();
            if let Some(p) = profile.as_mut() {
                p.rope_kv_write_ms += t_rope.elapsed().as_secs_f64() * 1e3;
            }
        }

        let t_idx = Instant::now();
        let mut legacy_sparse: Option<(GpuBuffer, GpuBuffer, usize)> = None;
        if layer.is_msa
            && let (Some(iq_proj), Some(ik_proj)) = (&layer.index_q_proj, &layer.index_k_proj)
        {
            let idim = mm.msa_indexer_dim;
            let n_iq_heads = iq_proj.rows() / idim;
            let need_msa = total_tokens > mm.msa_top_k.max(1) * bsize;
            let iq_buf = &scratch.mm_iq;
            let ik_buf = &scratch.mm_ik;
            if need_msa {
                iq_proj.linear(
                    dev,
                    &scratch.normed,
                    iq_buf,
                    &scratch.partial_scratch,
                    batch,
                );
            }
            ik_proj.linear(
                dev,
                &scratch.normed,
                ik_buf,
                &scratch.partial_scratch,
                batch,
            );
            if need_msa && let Some(iqn) = &layer.index_q_norm {
                let tmp = dev.empty_f32(batch * n_iq_heads * idim);
                norm::rms_norm(dev, iq_buf, iqn, &tmp, batch * n_iq_heads, idim, eps);
                copy_slice(dev, &tmp, iq_buf, 0, 0, batch * n_iq_heads * idim);
            }
            if let Some(ikn) = &layer.index_k_norm {
                let tmp = dev.empty_f32(batch * idim);
                norm::rms_norm(dev, ik_buf, ikn, &tmp, batch, idim, eps);
                copy_slice(dev, &tmp, ik_buf, 0, 0, batch * idim);
            }
            let mut idx_rcfg = rope::RopeConfig::standard(idim, cfg.rope_theta, cfg.rope_neox);
            idx_rcfg.rot_dim = rot_dim.min(idim);
            if need_msa {
                rope::rope_apply_inplace(dev, iq_buf, start_pos, batch, n_iq_heads, idim, idx_rcfg);
            }
            rope::rope_apply_inplace(dev, ik_buf, start_pos, batch, 1, idim, idx_rcfg);

            let ik_cache = seq
                .indexer_k_raw
                .entry(gl)
                .or_insert_with(|| dev.zeros_f32(max_len * idim))
                .clone();
            copy_slice(dev, ik_buf, &ik_cache, 0, start_pos * idim, batch * idim);

            if need_msa {
                let iq_local = if n_iq_heads == local_nkv || kv_head_offset == 0 {
                    iq_buf.clone()
                } else {
                    let tmp = dev.empty_f32(batch * local_nkv * idim);
                    for t in 0..batch {
                        copy_slice(
                            dev,
                            iq_buf,
                            &tmp,
                            (t * n_iq_heads + kv_head_offset) * idim,
                            t * local_nkv * idim,
                            local_nkv * idim,
                        );
                    }
                    tmp
                };
                let k_sel = mm.msa_top_k.max(1);
                scratch.ensure_mm_msa_scores(
                    dev,
                    batch * local_nkv * n_blocks,
                    batch * local_nkv * k_sel,
                );
                indexer::msa_score_blocks(
                    dev,
                    &iq_local,
                    &ik_cache,
                    &scratch.mm_msa_scores,
                    batch,
                    start_pos,
                    local_nkv,
                    idim,
                    bsize,
                    n_blocks,
                    mm.msa_local_blocks,
                );
                if n_blocks > 512 {
                    let st_need = batch * local_nkv * n_blocks.div_ceil(256) * k_sel;
                    scratch.ensure_mm_msa_stage(dev, st_need);
                }
                indexer::msa_topk_blocks_gpu_ex(
                    dev,
                    &scratch.mm_msa_scores,
                    &scratch.mm_msa_sel_blocks,
                    Some((&scratch.mm_msa_stage_vals, &scratch.mm_msa_stage_idxs)),
                    batch,
                    local_nkv,
                    n_blocks,
                    k_sel,
                );
                let max_sel = (k_sel * bsize).min(total_tokens).max(1);
                scratch.ensure_mm_msa_legacy_sel(
                    dev,
                    batch * local_nkv * max_sel,
                    batch * local_nkv,
                );
                indexer::msa_expand_topk_blocks_to_pos(
                    dev,
                    &scratch.mm_msa_sel_blocks,
                    &scratch.mm_msa_sel_pos,
                    &scratch.mm_msa_sel_cnt,
                    batch,
                    start_pos,
                    local_nkv,
                    bsize,
                    k_sel,
                    max_sel,
                );
                legacy_sparse = Some((
                    scratch.mm_msa_sel_pos.clone(),
                    scratch.mm_msa_sel_cnt.clone(),
                    max_sel,
                ));
            }
        }
        if profile.is_some() {
            let _ = dev.sync();
            if let Some(p) = profile.as_mut() {
                p.indexer_ms += t_idx.elapsed().as_secs_f64() * 1e3;
            }
        }

        let t_attn = Instant::now();
        if let Some((g_sel, g_cnt, max_sel)) = legacy_sparse {
            attention::sparse_flash_attention(
                dev,
                &scratch.q,
                &seq.gpu_table,
                &kv.k_layers[gl],
                &kv.v_layers[gl],
                &g_sel,
                &g_cnt,
                &scratch.attn_out,
                batch,
                local_nh,
                local_nkv,
                local_nkv,
                hd,
                kv.config.block_size,
                kv.layer_row_strides[gl],
                max_sel,
                kv.config.dtype.is_q8(),
                attention::AttnConfig {
                    scale: attn_scale,
                    window_size: 0,
                    sinks: None,
                },
            );
        } else {
            attention::flash_attention_ex(
                dev,
                &scratch.q,
                &seq.gpu_table,
                &kv.k_layers[gl],
                &kv.v_layers[gl],
                &scratch.attn_out,
                start_pos,
                batch,
                local_nh,
                local_nkv,
                hd,
                kv.config.block_size,
                kv.layer_row_strides[gl],
                kv.config.dtype.is_q8(),
                attention::AttnConfig {
                    scale: attn_scale,
                    window_size: 0,
                    sinks: None,
                },
            );
        }
        if profile.is_some() {
            let _ = dev.sync();
            if let Some(p) = profile.as_mut() {
                p.attn_ms += t_attn.elapsed().as_secs_f64() * 1e3;
            }
        }

        let t_o = Instant::now();
        let o_dst = if is_tp {
            &scratch.mm_comm_buf
        } else {
            &scratch.x
        };
        if crate::models::npu_bridge::will_dispatch_weight_npu(npu_prefill, &layer.wo, batch) {
            layer.wo.linear_maybe_npu(
                dev,
                npu_prefill,
                &scratch.attn_out,
                o_dst,
                &scratch.partial_scratch,
                batch,
            );
        } else {
            layer.wo.linear_with_q8_1_blocksum(
                dev,
                &scratch.attn_out,
                o_dst,
                &scratch.partial_scratch,
                &scratch.x_q8_qs,
                &scratch.x_q8_scales,
                &scratch.x_q8_sums,
                batch,
            );
        }
        if profile.is_some() {
            let _ = dev.sync();
            if let Some(p) = profile.as_mut() {
                p.o_proj_ms += t_o.elapsed().as_secs_f64() * 1e3;
            }
        }
    }
    Ok(())
}
