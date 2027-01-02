use super::*;

use super::{
    PackedMoeProj, add_inplace, linear_blocksum, linear_normed_group, tp_allreduce_f32_inplace,
};
use crate::models::config::{ModelConfig, Result};
use crate::models::dist::DistContext;
use crate::models::lora::{LoraRuntimeContext, apply_lora_2d, has_lora_target};
use crate::models::scope::ScopedRunControl;
use crate::models::scratch::ExecutionScratch;
use dubu_kernels::kernels::{Device, GpuBuffer, activation, moe, norm};

mod routed_moe;
mod tp2_graphed;

pub(super) use routed_moe::gpu_forward_nemochonk_routed_moe;
pub(super) use tp2_graphed::gpu_forward_nemochonk_ffn_tp2_graphed;

#[allow(clippy::too_many_arguments)]
pub(super) fn gpu_forward_nemochonk_ffn(
    dev: &Device,
    cfg: &ModelConfig,
    layer_idx: usize,
    ffn: &NemoChonkFfnWeights,
    cur_normed: &GpuBuffer,
    ffn_fwht_q8_ready: bool,
    routed_normed: Option<&GpuBuffer>,
    out_buf: &GpuBuffer,
    batch: usize,
    scratch: &mut ExecutionScratch,
    tp_dist: Option<&DistContext>,
    lora: Option<LoraRuntimeContext<'_>>,
    mut scoped: Option<&mut ScopedRunControl<'_>>,
    npu_prefill: Option<&dubu_npu::npu::NpuSession>,
) -> Result<()> {
    let nc = &cfg.frontier.nemochonk;
    let h = cfg.hidden_size;
    let limit = nc.relu_sqr_limit;
    let capture_io = scoped.as_ref().is_some_and(|s| s.opts.capture_module_io);

    match ffn {
        NemoChonkFfnWeights::Dense { up, down } => {
            let down_key =
                (capture_io || lora.is_some()).then(|| format!("blk.{layer_idx}.ffn_down.weight"));
            let hook_down = down_key
                .as_deref()
                .is_some_and(|k| has_lora_target(lora, k))
                || capture_io;
            let inter_l = up.rows();
            ExecutionScratch::ensure_gpu_f32(dev, &mut scratch.gate, batch * inter_l);
            let act_buf = scratch.gate.clone();
            if !(batch == 1
                && ffn_fwht_q8_ready
                && up.supports_fwht_q8_1_dp4a(dev)
                && up.linear_prequantized_fwht_q8_1_blocksum(
                    dev,
                    &scratch.x_q8_qs,
                    &scratch.x_q8_scales,
                    &scratch.x_q8_sums,
                    &act_buf,
                ))
                && !(batch > 1
                    && npu_prefill.is_some_and(|n| {
                        crate::models::npu_bridge::try_linear_m_split_gpu_npu(
                            dev,
                            Some(n),
                            up,
                            cur_normed,
                            &act_buf,
                            &scratch.partial_scratch,
                            batch,
                            false,
                        ) || crate::models::npu_bridge::try_linear_npu(
                            dev, n, up, cur_normed, &act_buf, batch, false,
                        )
                    }))
            {
                linear_blocksum(dev, scratch, up, cur_normed, &act_buf, batch);
            }
            if !hook_down
                && batch == 1
                && down.supports_fwht_q8_1_dp4a(dev)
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
                    out_buf,
                ) {
                    linear_blocksum(dev, scratch, down, &act_buf, out_buf, batch);
                }
            } else {
                activation::relu_sqr_tanh_clamp_inplace(dev, &act_buf, batch * inter_l, limit);
                if !(batch > 1
                    && !hook_down
                    && npu_prefill.is_some_and(|n| {
                        crate::models::npu_bridge::try_linear_m_split_gpu_npu(
                            dev,
                            Some(n),
                            down,
                            &act_buf,
                            out_buf,
                            &scratch.partial_scratch,
                            batch,
                            false,
                        ) || crate::models::npu_bridge::try_linear_npu(
                            dev, n, down, &act_buf, out_buf, batch, false,
                        )
                    }))
                {
                    linear_blocksum(dev, scratch, down, &act_buf, out_buf, batch);
                }
            }
            if hook_down && let Some(down_key) = down_key.as_deref() {
                if has_lora_target(lora, down_key) {
                    apply_lora_2d(
                        dev,
                        lora,
                        down_key,
                        &act_buf,
                        out_buf,
                        &scratch.lora_h,
                        batch,
                        h,
                    );
                }
                if let Some(sc) = scoped.as_deref_mut() {
                    sc.record_last_row_io(
                        dev,
                        down_key.to_owned(),
                        &act_buf,
                        inter_l,
                        out_buf,
                        h,
                        batch,
                    )?;
                }
            }
            tp_allreduce_f32_inplace(
                dev,
                tp_dist,
                out_buf,
                &mut scratch.mm_comm_bf16_tx,
                &mut scratch.mm_comm_bf16_rx,
                &mut scratch.mm_comm_bf16_tx_host,
                batch * h,
            )?;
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
            let routed_inp = routed_normed.unwrap_or(cur_normed);
            let latent_d = nc.moe_latent_size;
            let k_used = cfg.n_experts_used;
            let n_exp = cfg.n_experts;
            let d_ff_l = down_exps.cols();
            let sh_inter_l = shexp_up.rows();

            ExecutionScratch::ensure_gpu_f32(dev, &mut scratch.moe_router_logits, batch * n_exp);
            ExecutionScratch::ensure_gpu_f32(dev, &mut scratch.hy4_latent_in, batch * latent_d);
            ExecutionScratch::ensure_gpu_f32(dev, &mut scratch.hy4_latent_out, batch * latent_d);
            ExecutionScratch::ensure_gpu_f32(dev, &mut scratch.gate, batch * sh_inter_l);
            ExecutionScratch::ensure_gpu_f32(dev, &mut scratch.hy4_shexp_out, batch * h);

            let logits = scratch.moe_router_logits.clone();
            let latent_in = scratch.hy4_latent_in.clone();
            let routed_lat = scratch.hy4_latent_out.clone();

            // Run shared expert FIRST while `ffn_fwht_q8_ready` (`cur_normed` FWHT Q8_1) is hot.
            let sh_down_key = format!("blk.{layer_idx}.ffn_down_shexp.weight");
            let lat_up_key = format!("blk.{layer_idx}.ffn_latent_up.weight");
            let hook_sh_down = has_lora_target(lora, &sh_down_key) || capture_io;
            let hook_lat_up = has_lora_target(lora, &lat_up_key) || capture_io;
            let sh_act = scratch.gate.clone();
            let sh_out = scratch.hy4_shexp_out.clone();
            if !(batch == 1
                && ffn_fwht_q8_ready
                && shexp_up.supports_fwht_q8_1_dp4a(dev)
                && shexp_up.linear_prequantized_fwht_q8_1_blocksum(
                    dev,
                    &scratch.x_q8_qs,
                    &scratch.x_q8_scales,
                    &scratch.x_q8_sums,
                    &sh_act,
                ))
                && !(batch > 1
                    && !capture_io
                    && crate::models::npu_bridge::dispatch_linear_gpu_npu(
                        dev,
                        npu_prefill,
                        shexp_up,
                        cur_normed,
                        &sh_act,
                        &scratch.partial_scratch,
                        batch,
                        false,
                    ))
            {
                linear_blocksum(dev, scratch, shexp_up, cur_normed, &sh_act, batch);
            }
            if !hook_sh_down
                && batch == 1
                && shexp_down.supports_fwht_q8_1_dp4a(dev)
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
                    linear_blocksum(dev, scratch, shexp_down, &sh_act, &sh_out, batch);
                }
            } else {
                activation::relu_sqr_tanh_clamp_inplace(dev, &sh_act, batch * sh_inter_l, limit);
                if !(batch > 1
                    && !hook_sh_down
                    && crate::models::npu_bridge::dispatch_linear_gpu_npu(
                        dev,
                        npu_prefill,
                        shexp_down,
                        &sh_act,
                        &sh_out,
                        &scratch.partial_scratch,
                        batch,
                        false,
                    ))
                {
                    linear_blocksum(dev, scratch, shexp_down, &sh_act, &sh_out, batch);
                }
            }
            if hook_sh_down {
                if has_lora_target(lora, &sh_down_key) {
                    apply_lora_2d(
                        dev,
                        lora,
                        &sh_down_key,
                        &sh_act,
                        &sh_out,
                        &scratch.lora_h,
                        batch,
                        h,
                    );
                }
                if let Some(sc) = scoped.as_deref_mut() {
                    sc.record_last_row_io(
                        dev,
                        sh_down_key,
                        &sh_act,
                        sh_inter_l,
                        &sh_out,
                        h,
                        batch,
                    )?;
                }
            }
            tp_allreduce_f32_inplace(
                dev,
                tp_dist,
                &sh_out,
                &mut scratch.mm_comm_bf16_tx,
                &mut scratch.mm_comm_bf16_rx,
                &mut scratch.mm_comm_bf16_tx_host,
                batch * h,
            )?;

            linear_normed_group(
                dev,
                scratch,
                routed_inp,
                batch,
                gate_inp.cols(),
                &[(gate_inp, &logits), (latent_down, &latent_in)],
            );
            moe::moe_topk_sigmoid_bias_space(
                dev,
                &logits,
                Some(exp_probs_b),
                &scratch.q4_moe_top_idx,
                &scratch.q4_moe_top_w,
                batch,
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
                batch,
                latent_d,
                d_ff_l,
                n_exp,
                k_used,
                limit,
                scratch,
            )?;
            tp_allreduce_f32_inplace(
                dev,
                tp_dist,
                &routed_lat,
                &mut scratch.mm_comm_bf16_tx,
                &mut scratch.mm_comm_bf16_rx,
                &mut scratch.mm_comm_bf16_tx_host,
                batch * latent_d,
            )?;

            let lat_norm = latent_in;
            if !hook_lat_up
                && batch == 1
                && latent_up.supports_fwht_q8_1_dp4a(dev)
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
                    cfg.rms_norm_eps,
                );
                if !latent_up.linear_prequantized_fwht_q8_1_blocksum(
                    dev,
                    &scratch.x_q8_qs,
                    &scratch.x_q8_scales,
                    &scratch.x_q8_sums,
                    out_buf,
                ) {
                    linear_blocksum(dev, scratch, latent_up, &lat_norm, out_buf, batch);
                }
            } else {
                norm::rms_norm(
                    dev,
                    &routed_lat,
                    routed_norm,
                    &lat_norm,
                    batch,
                    latent_d,
                    cfg.rms_norm_eps,
                );
                linear_blocksum(dev, scratch, latent_up, &lat_norm, out_buf, batch);
            }
            if hook_lat_up {
                if has_lora_target(lora, &lat_up_key) {
                    apply_lora_2d(
                        dev,
                        lora,
                        &lat_up_key,
                        &lat_norm,
                        out_buf,
                        &scratch.lora_h,
                        batch,
                        h,
                    );
                }
                if let Some(sc) = scoped {
                    sc.record_last_row_io(dev, lat_up_key, &lat_norm, latent_d, out_buf, h, batch)?;
                }
            }
            add_inplace(dev, out_buf, &sh_out, batch * h);
            Ok(())
        }
    }
}
