use super::*;
use crate::kernels::{Device, GpuBuffer, activation, moe};
use crate::models::arch::{add_inplace, gpu_forward_packed_moe_exec, tp_allreduce_f32_inplace};
use crate::models::config::{ModelConfig, Result};
use crate::models::dist::DistContext;
use crate::models::scratch::ExecutionScratch;

#[allow(clippy::too_many_arguments)]
pub(super) fn gpu_forward_ling3_ffn(
    dev: &Device,
    cfg: &ModelConfig,
    ffn: &Ling3FfnWeights,
    expert_limit: f32,
    shared_limit: f32,
    normed_in: &GpuBuffer,
    o_out: &GpuBuffer,
    batch: usize,
    scratch: &mut ExecutionScratch,
    tp_dist: Option<&DistContext>,
) -> Result<()> {
    let h = cfg.hidden_size;
    match ffn {
        Ling3FfnWeights::Dense { gate, up, down } => {
            let inter = gate.rows();
            ExecutionScratch::ensure_gpu_f32(dev, &mut scratch.gate, batch * inter);
            ExecutionScratch::ensure_gpu_f32(dev, &mut scratch.up, batch * inter);
            gate.linear(
                dev,
                normed_in,
                &scratch.gate,
                &scratch.partial_scratch,
                batch,
            );
            up.linear(dev, normed_in, &scratch.up, &scratch.partial_scratch, batch);
            if expert_limit > 0.0 {
                activation::fused_swiglu_post_clamped(
                    dev,
                    &scratch.gate,
                    &scratch.up,
                    &scratch.gate,
                    batch * inter,
                    expert_limit,
                );
            } else {
                activation::fused_swiglu(
                    dev,
                    &scratch.gate,
                    &scratch.up,
                    &scratch.gate,
                    batch * inter,
                );
            }
            down.linear(dev, &scratch.gate, o_out, &scratch.partial_scratch, batch);
        }
        Ling3FfnWeights::Moe {
            gate_inp,
            exp_bias,
            gate_exps,
            up_exps,
            down_exps,
            shexp_gate,
            shexp_up,
            shexp_down,
        } => {
            let l3 = &cfg.frontier.ling3;
            let k_used = cfg.n_experts_used.min(cfg.n_experts).max(1);
            let act_kind = if expert_limit > 0.0 { 5u32 } else { 0u32 };

            ExecutionScratch::ensure_gpu_f32(
                dev,
                &mut scratch.moe_router_logits,
                batch * cfg.n_experts,
            );
            if scratch.q4_moe_top_idx.len < batch * k_used {
                scratch.q4_moe_top_idx = dev.empty_u32((batch * k_used).max(1));
            }
            ExecutionScratch::ensure_gpu_f32(dev, &mut scratch.q4_moe_top_w, batch * k_used);

            gate_inp.linear(
                dev,
                normed_in,
                &scratch.moe_router_logits,
                &scratch.partial_scratch,
                batch,
            );
            moe::moe_topk_sigmoid_bias_group_limited(
                dev,
                &scratch.moe_router_logits,
                exp_bias.as_ref(),
                &scratch.q4_moe_top_idx,
                &scratch.q4_moe_top_w,
                batch,
                cfg.n_experts,
                k_used,
                l3.n_group,
                l3.topk_group,
                l3.norm_topk_prob,
                l3.routed_scaling_factor,
            );

            let d_ff_local = gate_exps.rows_per_expert();
            let act_len = batch * k_used * d_ff_local;
            ExecutionScratch::ensure_gpu_f32(dev, &mut scratch.q4_moe_act, act_len);
            ExecutionScratch::ensure_gpu_f32(dev, &mut scratch.q4_moe_act_rot, act_len);
            ExecutionScratch::ensure_gpu_f32(dev, &mut scratch.mm_normed_fwht, batch * h);

            let _ = gpu_forward_packed_moe_exec(
                dev,
                gate_exps,
                up_exps,
                down_exps,
                normed_in,
                o_out,
                batch,
                h,
                d_ff_local,
                k_used,
                act_kind,
                0.0,
                expert_limit,
                None,
                None,
                None,
                scratch,
            )?;

            // Add optional shared expert before TP AllReduce.
            if let (Some(sg), Some(su), Some(sd)) = (shexp_gate, shexp_up, shexp_down) {
                let sh_inter = sg.rows();
                ExecutionScratch::ensure_gpu_f32(dev, &mut scratch.gate, batch * sh_inter);
                ExecutionScratch::ensure_gpu_f32(dev, &mut scratch.up, batch * sh_inter);
                ExecutionScratch::ensure_gpu_f32(dev, &mut scratch.hy4_block_out, batch * h);
                sg.linear(
                    dev,
                    normed_in,
                    &scratch.gate,
                    &scratch.partial_scratch,
                    batch,
                );
                su.linear(dev, normed_in, &scratch.up, &scratch.partial_scratch, batch);
                if shared_limit > 0.0 {
                    activation::fused_swiglu_post_clamped(
                        dev,
                        &scratch.gate,
                        &scratch.up,
                        &scratch.gate,
                        batch * sh_inter,
                        shared_limit,
                    );
                } else {
                    activation::fused_swiglu(
                        dev,
                        &scratch.gate,
                        &scratch.up,
                        &scratch.gate,
                        batch * sh_inter,
                    );
                }
                sd.linear(
                    dev,
                    &scratch.gate,
                    &scratch.hy4_block_out,
                    &scratch.partial_scratch,
                    batch,
                );
                add_inplace(dev, o_out, &scratch.hy4_block_out, batch * h);
            }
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
