use super::*;

use crate::kernels::{Device, hyperconn, norm, sampling};
use crate::kv::{PagedKvCache, SequenceKv};
use crate::models::arch::copy_slice;
use crate::models::config::{ModelConfig, ModelError, Result};
use crate::models::scratch::{ExecutionScratch, WeightMatrix};

/// Copy Qwen 4 pre-head HC stream for token `tok_idx` (`scratch.residual[tok_idx * hc_dim..]`)
/// into `scratch.q4_mtp_prev_hc` entirely on GPU.
pub fn copy_qwen4_hc_stream_to_mtp(
    dev: &Device,
    cfg: &ModelConfig,
    scratch: &ExecutionScratch,
    tok_idx: usize,
) {
    let hc_dim = cfg.frontier.qwen4.hc_mult.max(1) * cfg.hidden_size;
    copy_slice(
        dev,
        &scratch.residual,
        &scratch.q4_mtp_prev_hc,
        tok_idx * hc_dim,
        0,
        hc_dim,
    );
}

/// Forward Qwen 4 embedded MTP head (`blk.{n_layers}.nextn.*`).
/// `pos` is the draft KV position (`0` for the first MTP step on layer `cfg.n_layers`).
#[allow(clippy::too_many_arguments)]
pub fn gpu_forward_qwen4_mtp(
    dev: &Device,
    cfg: &ModelConfig,
    weights: &Qwen4Weights,
    token_embd: &WeightMatrix,
    lm_head: &WeightMatrix,
    next_token: u32,
    prev_hc_streams: &[f32],
    kv: &mut PagedKvCache,
    seq: &mut SequenceKv,
    pos: usize,
    scratch: &mut ExecutionScratch,
) -> Result<(Vec<f32>, Vec<f32>)> {
    let mtp = weights
        .mtp
        .as_ref()
        .ok_or_else(|| ModelError::Unsupported("qwen4 model has no MTP head".into()))?;
    let h = cfg.hidden_size;
    let hc = cfg.frontier.qwen4.hc_mult.max(1);
    let hc_dim = hc * h;
    let eps = cfg.rms_norm_eps;

    kv.ensure_capacity(dev, seq, pos + 1)?;
    scratch.upload_tokens(dev, &[next_token]);
    token_embd.embed_gather(dev, &scratch.token_ids_buf, &scratch.x, 1);
    norm::rms_norm(dev, &scratch.x, &mtp.enorm, &scratch.normed, 1, h, eps);

    let g_hs = dev.create_f32(prev_hc_streams);
    hyperconn::grouped_rms_norm_q8_1(
        dev,
        &g_hs,
        &mtp.hnorm,
        Some(&scratch.q4_xn),
        None,
        None,
        1,
        hc,
        h,
        eps,
    );

    hyperconn::hc_expand_init(dev, &scratch.normed, &scratch.q4_hc_gate, 1, hc, h);
    let eh_in = dev.empty_f32(hc * 2 * h);
    crate::models::arch::interleave_pair(dev, &scratch.q4_hc_gate, &scratch.q4_xn, &eh_in, hc, h);
    mtp.eh_proj.linear_with_q8_1(
        dev,
        &eh_in,
        &scratch.residual,
        &scratch.partial_scratch,
        &scratch.x_q8_qs_alt,
        &scratch.x_q8_scales_alt,
        &scratch.x_q8_sums_alt,
        hc,
    );

    gpu_q4_hc_mix_into(
        dev,
        &mtp.attn_hc,
        1,
        hc,
        h,
        eps,
        true,
        false,
        scratch,
        true,
        true,
    );
    let qsa_layer = cfg.n_layers;
    gpu_run_qsa_layer_into_scratch(
        dev,
        cfg,
        &mtp.attn,
        qsa_layer,
        1,
        kv,
        &mut [seq],
        pos,
        None,
        true,
        false,
        false,
        scratch,
        None,
        false,
        None,
        None,
    );
    hyperconn::qwen4_hc_inject_and_grouped_rms_norm_q8_1(
        dev,
        &scratch.residual,
        &scratch.q4_block_out,
        &scratch.q4_hc_inj,
        &mtp.ffn_hc.norm,
        Some(&scratch.q4_xn),
        if dev.supports_f16 && h.is_multiple_of(32) {
            Some(&scratch.x_q8_qs)
        } else {
            None
        },
        if dev.supports_f16 && h.is_multiple_of(32) {
            Some(&scratch.x_q8_scales)
        } else {
            None
        },
        1,
        hc,
        h,
        eps,
    );
    gpu_q4_hc_mix_from_xn(dev, &mtp.ffn_hc, 1, hc, h, true, scratch, true, true);
    gpu_run_qwen4_ffn_into_scratch(
        dev,
        cfg,
        &mtp.ffn,
        1,
        h.is_multiple_of(32),
        false,
        None,
        scratch,
        qsa_layer,
        None,
    );
    hyperconn::qwen4_hc_inject(
        dev,
        &scratch.residual,
        &scratch.q4_block_out,
        &scratch.q4_hc_inj,
        1,
        hc,
        h,
    );

    let out_streams = dev.read_f32(&scratch.residual)?[..hc_dim].to_vec();
    let head_norm = mtp.hc_head_norm.as_ref().unwrap_or(&weights.hc_head_norm);
    let head_down = mtp.hc_head_down.as_ref().unwrap_or(&weights.hc_head_down);
    let head_up = mtp.hc_head_up.as_ref().unwrap_or(&weights.hc_head_up);
    hyperconn::grouped_rms_norm_q8_1(
        dev,
        &scratch.residual,
        head_norm,
        Some(&scratch.q4_xn),
        None,
        None,
        1,
        hc,
        h,
        eps,
    );
    head_down.linear_with_q8_1(
        dev,
        &scratch.q4_xn,
        &scratch.q4_hc_lo,
        &scratch.partial_scratch,
        &scratch.x_q8_qs,
        &scratch.x_q8_scales,
        &scratch.x_q8_sums,
        1,
    );
    hyperconn::qwen4_hc_silu_scale_q8_1(
        dev,
        &scratch.q4_hc_lo,
        Some(&scratch.q4_hc_lo_inj),
        &scratch.q4_hc_inj,
        None,
        None,
        1,
        head_down.rows(),
        0,
        hc,
    );
    head_up.linear_with_q8_1(
        dev,
        &scratch.q4_hc_lo_inj,
        &scratch.q4_hc_gate,
        &scratch.partial_scratch,
        &scratch.x_q8_qs_alt,
        &scratch.x_q8_scales_alt,
        &scratch.x_q8_sums_alt,
        1,
    );
    hyperconn::qwen4_hc_collapse_gated_q8_1(
        dev,
        &scratch.q4_xn,
        &scratch.q4_hc_gate,
        Some(&scratch.q4_cur),
        None,
        None,
        1,
        hc,
        h,
        head_up.rows() == hc_dim,
    );
    lm_head.linear_with_q8_1_blocksum(
        dev,
        &scratch.q4_cur,
        &scratch.logits,
        &scratch.partial_scratch,
        &scratch.x_q8_qs_alt,
        &scratch.x_q8_scales_alt,
        &scratch.x_q8_sums_alt,
        1,
    );
    let logits = dev.read_f32(&scratch.logits)?;
    Ok((logits, out_streams))
}

/// Zero-allocation GPU-resident Qwen 4 MTP forward step: reads `scratch.q4_mtp_prev_hc`,
/// writes the updated HC streams back to `scratch.q4_mtp_prev_hc` on GPU, and returns
/// the greedy draft token ID via a 4-byte `argmax_out` readback.
#[allow(clippy::too_many_arguments)]
pub fn gpu_forward_qwen4_mtp_token_gpu(
    dev: &Device,
    cfg: &ModelConfig,
    weights: &Qwen4Weights,
    token_embd: &WeightMatrix,
    lm_head: &WeightMatrix,
    next_token: u32,
    kv: &mut PagedKvCache,
    seq: &mut SequenceKv,
    pos: usize,
    scratch: &mut ExecutionScratch,
) -> Result<u32> {
    let mtp = weights
        .mtp
        .as_ref()
        .ok_or_else(|| ModelError::Unsupported("qwen4 model has no MTP head".into()))?;
    let h = cfg.hidden_size;
    let hc = cfg.frontier.qwen4.hc_mult.max(1);
    let hc_dim = hc * h;
    let eps = cfg.rms_norm_eps;

    kv.ensure_capacity(dev, seq, pos + 1)?;
    token_embd.embed_gather_tokens(dev, &[next_token], &scratch.q4_mtp_te);
    norm::rms_norm(
        dev,
        &scratch.q4_mtp_te,
        &mtp.enorm,
        &scratch.q4_mtp_te_n,
        1,
        h,
        eps,
    );

    hyperconn::grouped_rms_norm_q8_1(
        dev,
        &scratch.q4_mtp_prev_hc,
        &mtp.hnorm,
        Some(&scratch.q4_mtp_hs_n),
        None,
        None,
        1,
        hc,
        h,
        eps,
    );

    hyperconn::hc_expand_init(dev, &scratch.q4_mtp_te_n, &scratch.q4_mtp_te_rep, 1, hc, h);
    crate::models::arch::interleave_pair(
        dev,
        &scratch.q4_mtp_te_rep,
        &scratch.q4_mtp_hs_n,
        &scratch.q4_mtp_eh_in,
        hc,
        h,
    );
    mtp.eh_proj.linear_with_q8_1(
        dev,
        &scratch.q4_mtp_eh_in,
        &scratch.residual,
        &scratch.partial_scratch,
        &scratch.x_q8_qs_alt,
        &scratch.x_q8_scales_alt,
        &scratch.x_q8_sums_alt,
        hc,
    );

    gpu_q4_hc_mix_into(
        dev,
        &mtp.attn_hc,
        1,
        hc,
        h,
        eps,
        true,
        false,
        scratch,
        true,
        true,
    );
    let qsa_layer = cfg.n_layers;
    gpu_run_qsa_layer_into_scratch(
        dev,
        cfg,
        &mtp.attn,
        qsa_layer,
        1,
        kv,
        &mut [seq],
        pos,
        None,
        true,
        false,
        false,
        scratch,
        None,
        false,
        None,
        None,
    );
    let mtp_graph_ok = std::env::var("DUBU_QWEN4_GPU_GRAPH").ok().as_deref() != Some("0")
        && dev.supports_graph_capture()
        && !seq.gpu_graph_disabled
        && !matches!(
            mtp.ffn.gate_exps,
            crate::models::arch::PackedMoeProj::HostSpilled(_)
        )
        && !matches!(
            mtp.ffn.up_exps,
            crate::models::arch::PackedMoeProj::HostSpilled(_)
        )
        && !matches!(
            mtp.ffn.down_exps,
            crate::models::arch::PackedMoeProj::HostSpilled(_)
        );
    let run_mtp_tail = |scratch: &mut ExecutionScratch| -> Result<()> {
        hyperconn::qwen4_hc_inject_and_grouped_rms_norm_q8_1(
            dev,
            &scratch.residual,
            &scratch.q4_block_out,
            &scratch.q4_hc_inj,
            &mtp.ffn_hc.norm,
            Some(&scratch.q4_xn),
            if dev.supports_f16 && h.is_multiple_of(32) {
                Some(&scratch.x_q8_qs)
            } else {
                None
            },
            if dev.supports_f16 && h.is_multiple_of(32) {
                Some(&scratch.x_q8_scales)
            } else {
                None
            },
            1,
            hc,
            h,
            eps,
        );
        gpu_q4_hc_mix_from_xn(dev, &mtp.ffn_hc, 1, hc, h, true, scratch, true, true);
        gpu_run_qwen4_ffn_into_scratch(
            dev,
            cfg,
            &mtp.ffn,
            1,
            h.is_multiple_of(32),
            false,
            None,
            scratch,
            qsa_layer,
            None,
        );
        hyperconn::qwen4_hc_inject(
            dev,
            &scratch.residual,
            &scratch.q4_block_out,
            &scratch.q4_hc_inj,
            1,
            hc,
            h,
        );

        // Update GPU-resident `q4_mtp_prev_hc` in place for chained multi-step MTP drafting.
        copy_slice(
            dev,
            &scratch.residual,
            &scratch.q4_mtp_prev_hc,
            0,
            0,
            hc_dim,
        );

        let head_norm = mtp.hc_head_norm.as_ref().unwrap_or(&weights.hc_head_norm);
        let head_down = mtp.hc_head_down.as_ref().unwrap_or(&weights.hc_head_down);
        let head_up = mtp.hc_head_up.as_ref().unwrap_or(&weights.hc_head_up);
        let head_quant = dev.supports_f16 && h.is_multiple_of(32);
        hyperconn::grouped_rms_norm_q8_1(
            dev,
            &scratch.residual,
            head_norm,
            Some(&scratch.q4_xn),
            if head_quant {
                Some(&scratch.x_q8_qs)
            } else {
                None
            },
            if head_quant {
                Some(&scratch.x_q8_scales)
            } else {
                None
            },
            1,
            hc,
            h,
            eps,
        );
        if head_quant && head_down.can_gemv_q8_0_b1() {
            head_down.linear_prequantized_q8_1(
                dev,
                &scratch.x_q8_qs,
                &scratch.x_q8_scales,
                &scratch.q4_hc_lo,
            );
        } else {
            head_down.linear_with_q8_1(
                dev,
                &scratch.q4_xn,
                &scratch.q4_hc_lo,
                &scratch.partial_scratch,
                &scratch.x_q8_qs,
                &scratch.x_q8_scales,
                &scratch.x_q8_sums,
                1,
            );
        }
        let need_up_q8 = dev.supports_f16 && head_up.can_gemv_q8_0_b1();
        hyperconn::qwen4_hc_silu_scale_q8_1(
            dev,
            &scratch.q4_hc_lo,
            if need_up_q8 {
                None
            } else {
                Some(&scratch.q4_hc_lo_inj)
            },
            &scratch.q4_hc_inj,
            if need_up_q8 {
                Some(&scratch.x_q8_qs_alt)
            } else {
                None
            },
            if need_up_q8 {
                Some(&scratch.x_q8_scales_alt)
            } else {
                None
            },
            1,
            head_down.rows(),
            0,
            hc,
        );
        if need_up_q8 {
            head_up.linear_prequantized_q8_1(
                dev,
                &scratch.x_q8_qs_alt,
                &scratch.x_q8_scales_alt,
                &scratch.q4_hc_gate,
            );
        } else {
            head_up.linear_with_q8_1(
                dev,
                &scratch.q4_hc_lo_inj,
                &scratch.q4_hc_gate,
                &scratch.partial_scratch,
                &scratch.x_q8_qs_alt,
                &scratch.x_q8_scales_alt,
                &scratch.x_q8_sums_alt,
                1,
            );
        }
        let can_q8_lm = dev.supports_f16 && lm_head.can_gemv_q8_0_b1() && h.is_multiple_of(32);
        hyperconn::qwen4_hc_collapse_gated_q8_1(
            dev,
            &scratch.q4_xn,
            &scratch.q4_hc_gate,
            Some(&scratch.q4_cur),
            if can_q8_lm {
                Some(&scratch.x_q8_qs)
            } else {
                None
            },
            if can_q8_lm {
                Some(&scratch.x_q8_scales)
            } else {
                None
            },
            1,
            hc,
            h,
            head_up.rows() == hc_dim,
        );
        if can_q8_lm {
            lm_head.linear_prequantized_q8_1(
                dev,
                &scratch.x_q8_qs,
                &scratch.x_q8_scales,
                &scratch.logits,
            );
        } else {
            lm_head.linear_with_q8_1_blocksum(
                dev,
                &scratch.q4_cur,
                &scratch.logits,
                &scratch.partial_scratch,
                &scratch.x_q8_qs,
                &scratch.x_q8_scales,
                &scratch.x_q8_sums,
                1,
            );
        }
        sampling::argmax_f32_batch_with_scratch(
            dev,
            &scratch.logits,
            &scratch.argmax_stage1_vals,
            &scratch.argmax_stage1_idxs,
            &scratch.argmax_out,
            1,
            cfg.vocab_size,
        );
        Ok(())
    };
    if mtp_graph_ok {
        let gkey_mtp = 0x33000usize | cfg.n_layers;
        let _ = crate::models::arch::graph::run_or_capture_gpu_graph_no_seq(
            dev,
            seq,
            scratch,
            "qwen4 mtp tail",
            gkey_mtp,
            run_mtp_tail,
        )?;
    } else {
        run_mtp_tail(scratch)?;
    }
    let id = dev.read_u32(&scratch.argmax_out)?;
    Ok(id[0])
}
