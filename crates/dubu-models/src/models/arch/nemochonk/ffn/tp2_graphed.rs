use super::*;

use super::{add_inplace, linear_blocksum, linear_normed_group, tp_allreduce_f32_inplace};
#[cfg(all(feature = "hip", target_os = "linux"))]
use crate::models::config::ModelError;
use crate::models::config::{ModelConfig, Result};
use crate::models::dist::DistContext;
use crate::models::scratch::ExecutionScratch;
use dubu_kernels::kernels::{Device, GpuBuffer, activation, moe, norm};

use super::routed_moe::gpu_forward_nemochonk_routed_moe;
/// TP2 split-graph FFN execution for `batch == 1` decode: folds `attn wide_res_write_inplace`
/// and `ffn_norm` into Graph B1 (unless `attn_res_written` is already true from a fused RDMA
/// exchange+write) and splits graphs cleanly around the TP2 AllReduce boundaries.
#[allow(clippy::too_many_arguments)]
pub(in crate::models::arch::nemochonk) fn gpu_forward_nemochonk_ffn_tp2_graphed(
    dev: &Device,
    cfg: &ModelConfig,
    layer_idx: usize,
    hc_attn_mix: &GpuBuffer,
    hc_attn_write: &GpuBuffer,
    attn_res_written: bool,
    ffn: &NemoChonkFfnWeights,
    ffn_norm: &GpuBuffer,
    hc_ffn_read: &GpuBuffer,
    hc_ffn_write: &GpuBuffer,
    hc_ffn_mix: &GpuBuffer,
    routed_normed: Option<&GpuBuffer>,
    seq: &mut dubu_kv::kv::SequenceKv,
    scratch: &mut ExecutionScratch,
    tp_dist: &DistContext,
) -> Result<()> {
    let nc = &cfg.frontier.nemochonk;
    let h = cfg.hidden_size;
    let hc = nc.hc_mult.max(1);
    let eps = cfg.rms_norm_eps;
    let limit = nc.relu_sqr_limit;
    let can_emit_ffn_fwht = h <= 8192
        && h.is_multiple_of(32)
        && dev.supports_native_dp4a
        && dev.supports_f16
        && dev.has_fixed_plane_dim(32)
        && match ffn {
            NemoChonkFfnWeights::Dense { up, .. } => up.expects_fwht_input(),
            NemoChonkFfnWeights::LatentMoe { shexp_up, .. } => shexp_up.expects_fwht_input(),
        };
    let read_ffn_norm = |scratch: &mut ExecutionScratch| {
        if h <= 4096 || (h <= 8192 && dev.profile.max_shared_mem_bytes >= 32_896) {
            scratch.ensure_x_q8_1(dev, 1, h);
            dubu_kernels::kernels::hyperconn::wide_res_read_rms_norm_fwht_q8_1_blocksum(
                dev,
                &scratch.residual,
                hc_ffn_read,
                ffn_norm,
                &scratch.normed,
                &scratch.x_q8_qs,
                &scratch.x_q8_scales,
                &scratch.x_q8_sums,
                h,
                hc,
                eps,
                can_emit_ffn_fwht,
            );
        } else {
            dubu_kernels::kernels::hyperconn::wide_res_read(
                dev,
                &scratch.residual,
                hc_ffn_read,
                &scratch.x,
                1,
                h,
                hc,
            );
            norm::rms_norm(dev, &scratch.x, ffn_norm, &scratch.normed, 1, h, eps);
        }
    };

    let attn_res_buf = scratch.ffn_out.clone();
    match ffn {
        NemoChonkFfnWeights::Dense { up, down } => {
            let inter_l = up.rows();
            ExecutionScratch::ensure_gpu_f32(dev, &mut scratch.gate, inter_l);
            let out_buf = scratch.ffn_out.clone();
            let gkey_b1 = 0x22000usize | (layer_idx << 1) | usize::from(attn_res_written);
            let _ = crate::models::arch::graph::run_or_capture_gpu_graph_no_seq(
                dev,
                seq,
                scratch,
                &format!("nemochonk tp2 L{layer_idx} ffn-b1"),
                gkey_b1,
                |scratch| {
                    if !attn_res_written {
                        dubu_kernels::kernels::hyperconn::wide_res_write_inplace(
                            dev,
                            &scratch.residual,
                            hc_attn_mix,
                            hc_attn_write,
                            &attn_res_buf,
                            1,
                            h,
                            hc,
                        );
                    }
                    read_ffn_norm(scratch);
                    let cur_normed = scratch.normed.clone();
                    let act_buf = scratch.gate.clone();
                    if !(can_emit_ffn_fwht
                        && up.supports_fwht_q8_1_dp4a(dev)
                        && up.linear_prequantized_fwht_q8_1_blocksum(
                            dev,
                            &scratch.x_q8_qs,
                            &scratch.x_q8_scales,
                            &scratch.x_q8_sums,
                            &act_buf,
                        ))
                    {
                        linear_blocksum(dev, scratch, up, &cur_normed, &act_buf, 1);
                    }
                    if down.supports_fwht_q8_1_dp4a(dev)
                        && inter_l.is_multiple_of(32)
                        && dev.has_fixed_plane_dim(32)
                    {
                        scratch.ensure_x_q8_1(dev, 1, inter_l);
                        activation::relu_sqr_tanh_clamp_fwht_q8_1_blocksum(
                            dev,
                            &act_buf,
                            &scratch.x_q8_qs,
                            &scratch.x_q8_scales,
                            &scratch.x_q8_sums,
                            inter_l,
                            limit,
                        );
                        if !down.linear_prequantized_fwht_q8_1_blocksum(
                            dev,
                            &scratch.x_q8_qs,
                            &scratch.x_q8_scales,
                            &scratch.x_q8_sums,
                            &out_buf,
                        ) {
                            linear_blocksum(dev, scratch, down, &act_buf, &out_buf, 1);
                        }
                    } else {
                        activation::relu_sqr_tanh_clamp_inplace(dev, &act_buf, inter_l, limit);
                        linear_blocksum(dev, scratch, down, &act_buf, &out_buf, 1);
                    }
                    Ok(())
                },
            )?;
            #[cfg(all(feature = "hip", target_os = "linux"))]
            let fused_ffn_ar =
                match dubu_dist::dist::hiprtc::try_dist_exchange_bf16_nemochonk_wide_res_write_hip(
                    dev,
                    &tp_dist.comm,
                    &scratch.residual,
                    hc_ffn_mix,
                    hc_ffn_write,
                    &out_buf,
                    1,
                    h,
                    hc,
                ) {
                    Ok(Some(true)) => true,
                    Ok(Some(false)) | Ok(None) => false,
                    Err(e) => return Err(ModelError::Unsupported(e)),
                };
            #[cfg(not(all(feature = "hip", target_os = "linux")))]
            let fused_ffn_ar = false;
            if !fused_ffn_ar {
                tp_allreduce_f32_inplace(
                    dev,
                    Some(tp_dist),
                    &out_buf,
                    &mut scratch.mm_comm_bf16_tx,
                    &mut scratch.mm_comm_bf16_rx,
                    &mut scratch.mm_comm_bf16_tx_host,
                    h,
                )?;
                dubu_kernels::kernels::hyperconn::wide_res_write_inplace(
                    dev,
                    &scratch.residual,
                    hc_ffn_mix,
                    hc_ffn_write,
                    &out_buf,
                    1,
                    h,
                    hc,
                );
            }
            Ok(())
        }
        NemoChonkFfnWeights::LatentMoe {
            gate_inp,
            exp_probs_b,
            latent_down,
            latent_up,
            routed_norm,
            up_exps,
            down_exps,
            shexp_up,
            shexp_down,
            ..
        } => {
            let latent_d = nc.moe_latent_size;
            let k_used = cfg.n_experts_used;
            let n_exp = cfg.n_experts;
            let d_ff_l = down_exps.cols();
            let sh_inter_l = shexp_up.rows();

            ExecutionScratch::ensure_gpu_f32(dev, &mut scratch.moe_router_logits, n_exp);
            ExecutionScratch::ensure_gpu_f32(dev, &mut scratch.hy4_latent_in, latent_d);
            ExecutionScratch::ensure_gpu_f32(dev, &mut scratch.hy4_latent_out, latent_d);
            ExecutionScratch::ensure_gpu_f32(dev, &mut scratch.gate, sh_inter_l);
            ExecutionScratch::ensure_gpu_f32(dev, &mut scratch.hy4_shexp_out, h);
            let act_qs_len = (k_used * d_ff_l / 4).next_multiple_of(4);
            let act_sc_len = k_used * d_ff_l / 32;
            if scratch.q4_moe_act.len < k_used * d_ff_l {
                scratch.q4_moe_act = dev.empty_f32((k_used * d_ff_l).next_power_of_two());
            }
            if scratch.q4_moe_act_qs.len < act_qs_len {
                scratch.q4_moe_act_qs = dev.empty_u32(act_qs_len.next_power_of_two());
            }
            if scratch.q4_moe_act_sc.len < act_sc_len {
                scratch.q4_moe_act_sc = dev.empty_f32(act_sc_len.next_power_of_two());
            }
            if scratch.moe_act_q8_sums.len < act_sc_len {
                scratch.moe_act_q8_sums = dev.empty_u32(act_sc_len.next_power_of_two());
            }
            if scratch.mm_moe_tile_meta.len < act_qs_len {
                scratch.mm_moe_tile_meta = dev.empty_u32(act_qs_len);
            }

            let sh_out = scratch.hy4_shexp_out.clone();
            let routed_lat = scratch.hy4_latent_out.clone();
            let out_buf = scratch.ffn_out.clone();
            let fused_ar_len = h + latent_d;
            let fuse_sh_routed_ar =
                std::env::var("DUBU_NEMOCHONK_NO_FUSE_AR").is_err() && tp_dist.world_size() >= 2;
            if fuse_sh_routed_ar {
                scratch.ensure_mm_comm_buf(dev, fused_ar_len);
                ExecutionScratch::ensure_gpu_f32(dev, &mut scratch.hy4_engram_kv, fused_ar_len);
            }
            let routed_inp_buf = routed_normed
                .cloned()
                .unwrap_or_else(|| scratch.normed.clone());
            let run_moe_b1 = |scratch: &mut ExecutionScratch| {
                if !attn_res_written {
                    dubu_kernels::kernels::hyperconn::wide_res_write_inplace(
                        dev,
                        &scratch.residual,
                        hc_attn_mix,
                        hc_attn_write,
                        &attn_res_buf,
                        1,
                        h,
                        hc,
                    );
                }
                read_ffn_norm(scratch);
                let cur_normed = scratch.normed.clone();
                let sh_act = scratch.gate.clone();
                if !(can_emit_ffn_fwht
                    && shexp_up.supports_fwht_q8_1_dp4a(dev)
                    && shexp_up.linear_prequantized_fwht_q8_1_blocksum(
                        dev,
                        &scratch.x_q8_qs,
                        &scratch.x_q8_scales,
                        &scratch.x_q8_sums,
                        &sh_act,
                    ))
                {
                    linear_blocksum(dev, scratch, shexp_up, &cur_normed, &sh_act, 1);
                }
                if shexp_down.supports_fwht_q8_1_dp4a(dev)
                    && sh_inter_l.is_multiple_of(32)
                    && dev.has_fixed_plane_dim(32)
                {
                    scratch.ensure_x_q8_1(dev, 1, sh_inter_l);
                    activation::relu_sqr_tanh_clamp_fwht_q8_1_blocksum(
                        dev,
                        &sh_act,
                        &scratch.x_q8_qs,
                        &scratch.x_q8_scales,
                        &scratch.x_q8_sums,
                        sh_inter_l,
                        limit,
                    );
                    if !shexp_down.linear_prequantized_fwht_q8_1_blocksum(
                        dev,
                        &scratch.x_q8_qs,
                        &scratch.x_q8_scales,
                        &scratch.x_q8_sums,
                        &sh_out,
                    ) {
                        linear_blocksum(dev, scratch, shexp_down, &sh_act, &sh_out, 1);
                    }
                } else {
                    activation::relu_sqr_tanh_clamp_inplace(dev, &sh_act, sh_inter_l, limit);
                    linear_blocksum(dev, scratch, shexp_down, &sh_act, &sh_out, 1);
                }
            };
            let run_moe_b2 = |scratch: &mut ExecutionScratch| -> Result<()> {
                let logits = scratch.moe_router_logits.clone();
                let latent_in = scratch.hy4_latent_in.clone();
                linear_normed_group(
                    dev,
                    scratch,
                    &routed_inp_buf,
                    1,
                    gate_inp.cols(),
                    &[(gate_inp, &logits), (latent_down, &latent_in)],
                );
                moe::moe_topk_sigmoid_bias_space(
                    dev,
                    &logits,
                    Some(exp_probs_b),
                    &scratch.q4_moe_top_idx,
                    &scratch.q4_moe_top_w,
                    1,
                    n_exp,
                    k_used,
                    nc.router_norm,
                    nc.router_scale,
                    nc.router_bias_on_logits,
                );
                let top_idx_buf = scratch.q4_moe_top_idx.clone();
                let top_w_buf = scratch.q4_moe_top_w.clone();
                gpu_forward_nemochonk_routed_moe(
                    dev,
                    up_exps,
                    down_exps,
                    &latent_in,
                    &top_idx_buf,
                    &top_w_buf,
                    &routed_lat,
                    1,
                    latent_d,
                    d_ff_l,
                    n_exp,
                    k_used,
                    limit,
                    scratch,
                )
            };

            if fuse_sh_routed_ar {
                let packed_ar = scratch.hy4_engram_kv.clone();
                let gkey_b12 = 0x22000usize | (layer_idx << 1) | usize::from(attn_res_written);
                let _ = crate::models::arch::graph::run_or_capture_gpu_graph_no_seq(
                    dev,
                    seq,
                    scratch,
                    &format!("nemochonk tp2 L{layer_idx} moe-b12"),
                    gkey_b12,
                    |scratch| {
                        run_moe_b1(scratch);
                        run_moe_b2(scratch)?;
                        copy_slice(dev, &sh_out, &packed_ar, 0, 0, h);
                        copy_slice(dev, &routed_lat, &packed_ar, 0, h, latent_d);
                        Ok(())
                    },
                )?;
                tp_allreduce_f32_inplace(
                    dev,
                    Some(tp_dist),
                    &packed_ar,
                    &mut scratch.mm_comm_bf16_tx,
                    &mut scratch.mm_comm_bf16_rx,
                    &mut scratch.mm_comm_bf16_tx_host,
                    fused_ar_len,
                )?;
                let gkey_b3 = 0x24000usize | layer_idx;
                let _ = crate::models::arch::graph::run_or_capture_gpu_graph_no_seq(
                    dev,
                    seq,
                    scratch,
                    &format!("nemochonk tp2 L{layer_idx} moe-b3"),
                    gkey_b3,
                    |scratch| {
                        copy_slice(dev, &packed_ar, &sh_out, 0, 0, h);
                        copy_slice(dev, &packed_ar, &routed_lat, h, 0, latent_d);
                        let lat_norm = scratch.hy4_latent_in.clone();
                        if latent_up.supports_fwht_q8_1_dp4a(dev)
                            && latent_d.is_multiple_of(32)
                            && dev.plane_size_min >= 32
                        {
                            scratch.ensure_x_q8_1(dev, 1, latent_d);
                            norm::rms_norm_fwht_q8_1_blocksum(
                                dev,
                                &routed_lat,
                                routed_norm,
                                &lat_norm,
                                &scratch.x_q8_qs,
                                &scratch.x_q8_scales,
                                &scratch.x_q8_sums,
                                1,
                                latent_d,
                                eps,
                            );
                            if !latent_up.linear_prequantized_fwht_q8_1_blocksum(
                                dev,
                                &scratch.x_q8_qs,
                                &scratch.x_q8_scales,
                                &scratch.x_q8_sums,
                                &out_buf,
                            ) {
                                linear_blocksum(dev, scratch, latent_up, &lat_norm, &out_buf, 1);
                            }
                        } else {
                            norm::rms_norm(
                                dev,
                                &routed_lat,
                                routed_norm,
                                &lat_norm,
                                1,
                                latent_d,
                                eps,
                            );
                            linear_blocksum(dev, scratch, latent_up, &lat_norm, &out_buf, 1);
                        }
                        add_inplace(dev, &out_buf, &sh_out, h);
                        dubu_kernels::kernels::hyperconn::wide_res_write_inplace(
                            dev,
                            &scratch.residual,
                            hc_ffn_mix,
                            hc_ffn_write,
                            &out_buf,
                            1,
                            h,
                            hc,
                        );
                        Ok(())
                    },
                )?;
                return Ok(());
            }

            let gkey_b1 = 0x22000usize | (layer_idx << 1) | usize::from(attn_res_written);
            let _ = crate::models::arch::graph::run_or_capture_gpu_graph_no_seq(
                dev,
                seq,
                scratch,
                &format!("nemochonk tp2 L{layer_idx} moe-b1"),
                gkey_b1,
                |scratch| {
                    run_moe_b1(scratch);
                    Ok(())
                },
            )?;
            tp_allreduce_f32_inplace(
                dev,
                Some(tp_dist),
                &sh_out,
                &mut scratch.mm_comm_bf16_tx,
                &mut scratch.mm_comm_bf16_rx,
                &mut scratch.mm_comm_bf16_tx_host,
                h,
            )?;

            let gkey_b2 = 0x23000usize | layer_idx;
            let _ = crate::models::arch::graph::run_or_capture_gpu_graph_no_seq(
                dev,
                seq,
                scratch,
                &format!("nemochonk tp2 L{layer_idx} moe-b2"),
                gkey_b2,
                run_moe_b2,
            )?;
            tp_allreduce_f32_inplace(
                dev,
                Some(tp_dist),
                &routed_lat,
                &mut scratch.mm_comm_bf16_tx,
                &mut scratch.mm_comm_bf16_rx,
                &mut scratch.mm_comm_bf16_tx_host,
                latent_d,
            )?;

            let gkey_b3 = 0x24000usize | layer_idx;
            let _ = crate::models::arch::graph::run_or_capture_gpu_graph_no_seq(
                dev,
                seq,
                scratch,
                &format!("nemochonk tp2 L{layer_idx} moe-b3"),
                gkey_b3,
                |scratch| {
                    let lat_norm = scratch.hy4_latent_in.clone();
                    if latent_up.supports_fwht_q8_1_dp4a(dev)
                        && latent_d.is_multiple_of(32)
                        && dev.plane_size_min >= 32
                    {
                        scratch.ensure_x_q8_1(dev, 1, latent_d);
                        norm::rms_norm_fwht_q8_1_blocksum(
                            dev,
                            &routed_lat,
                            routed_norm,
                            &lat_norm,
                            &scratch.x_q8_qs,
                            &scratch.x_q8_scales,
                            &scratch.x_q8_sums,
                            1,
                            latent_d,
                            eps,
                        );
                        if !latent_up.linear_prequantized_fwht_q8_1_blocksum(
                            dev,
                            &scratch.x_q8_qs,
                            &scratch.x_q8_scales,
                            &scratch.x_q8_sums,
                            &out_buf,
                        ) {
                            linear_blocksum(dev, scratch, latent_up, &lat_norm, &out_buf, 1);
                        }
                    } else {
                        norm::rms_norm(dev, &routed_lat, routed_norm, &lat_norm, 1, latent_d, eps);
                        linear_blocksum(dev, scratch, latent_up, &lat_norm, &out_buf, 1);
                    }
                    add_inplace(dev, &out_buf, &sh_out, h);
                    dubu_kernels::kernels::hyperconn::wide_res_write_inplace(
                        dev,
                        &scratch.residual,
                        hc_ffn_mix,
                        hc_ffn_write,
                        &out_buf,
                        1,
                        h,
                        hc,
                    );
                    Ok(())
                },
            )?;
            Ok(())
        }
    }
}
