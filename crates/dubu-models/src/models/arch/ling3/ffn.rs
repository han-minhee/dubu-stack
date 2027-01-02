use super::*;
use crate::models::arch::{
    PackedMoeProj, add_inplace, gpu_forward_packed_moe_exec, linear_normed_group_prequant_fwht,
    packed_moe_supports_b1_blocksum, try_moe_forward_b1_blocksum,
};
use crate::models::config::{ModelConfig, Result};
use crate::models::lora::{LoraRuntimeContext, apply_lora_2d, has_lora_target};
use crate::models::scope::ScopedRunControl;
use crate::models::scratch::ExecutionScratch;
use dubu_kernels::kernels::{Device, GpuBuffer, activation, moe, quant};
use dubu_kv::kv::SequenceKv;

#[allow(clippy::too_many_arguments)]
pub(super) fn gpu_forward_ling3_ffn(
    dev: &Device,
    cfg: &ModelConfig,
    layer_idx: usize,
    ffn: &Ling3FfnWeights,
    expert_limit: f32,
    shared_limit: f32,
    normed_in: &GpuBuffer,
    o_out: &GpuBuffer,
    seq: &mut SequenceKv,
    batch: usize,
    can_graph: bool,
    scratch: &mut ExecutionScratch,
    npu_prefill: Option<&dubu_npu::npu::NpuSession>,
    lora: Option<LoraRuntimeContext<'_>>,
    mut scoped: Option<&mut ScopedRunControl<'_>>,
) -> Result<()> {
    let h = cfg.hidden_size;
    let use_q8 = ling3_use_q8_blocksum(h);
    let capture_io = scoped.as_deref().is_some_and(|s| s.opts.capture_module_io);
    let dense_key = format!("blk.{layer_idx}.ffn_down.weight");
    let shexp_key = format!("blk.{layer_idx}.ffn_down_shexp.weight");
    let ffn_hooked =
        has_lora_target(lora, &dense_key) || has_lora_target(lora, &shexp_key) || capture_io;
    let can_graph = can_graph && !ffn_hooked;
    match ffn {
        Ling3FfnWeights::Dense { gate, up, down } => {
            let inter = gate.rows();
            ExecutionScratch::ensure_gpu_f32(dev, &mut scratch.gate, batch * inter);
            ExecutionScratch::ensure_gpu_f32(dev, &mut scratch.up, batch * inter);
            scratch.ensure_x_q8_1(dev, batch, h.max(inter));
            if batch > 1 {
                scratch.ensure_mm_normed_fwht(dev, batch * h.max(inter));
            }
            let mut run_dense = |scratch: &mut ExecutionScratch| -> Result<()> {
                let g_buf = scratch.gate.clone();
                let u_buf = scratch.up.clone();
                if batch > 1
                    && let Some(n) = npu_prefill
                    && crate::models::npu_bridge::will_dispatch_pair_npu(npu_prefill, up, batch)
                {
                    let fused_out = if expert_limit <= 0.0 {
                        crate::models::npu_bridge::try_ffn_npu_fused_with_act_ex(
                            dev, n, gate, up, down, normed_in, o_out, batch, false, false,
                        )
                    } else {
                        crate::models::npu_bridge::FusedFfnOutcome::NotEligible
                    };
                    if fused_out == crate::models::npu_bridge::FusedFfnOutcome::Executed {
                        return Ok(());
                    }
                    if fused_out != crate::models::npu_bridge::FusedFfnOutcome::AttemptedFailed {
                        crate::models::npu_bridge::linear_pair_gpu_npu(
                            dev,
                            Some(n),
                            gate,
                            up,
                            normed_in,
                            &g_buf,
                            &u_buf,
                            &scratch.partial_scratch,
                            batch,
                            false,
                        );
                        if expert_limit > 0.0 {
                            activation::fused_swiglu_post_clamped(
                                dev,
                                &g_buf,
                                &u_buf,
                                &g_buf,
                                batch * inter,
                                expert_limit,
                            );
                        } else {
                            activation::fused_swiglu(dev, &g_buf, &u_buf, &g_buf, batch * inter);
                        }
                        if !crate::models::npu_bridge::dispatch_linear_gpu_npu(
                            dev,
                            Some(n),
                            down,
                            &g_buf,
                            o_out,
                            &scratch.partial_scratch,
                            batch,
                            false,
                        ) {
                            ling3_linear(dev, scratch, down, &g_buf, o_out, batch, use_q8);
                        }
                        if has_lora_target(lora, &dense_key) {
                            apply_lora_2d(
                                dev,
                                lora,
                                &dense_key,
                                &g_buf,
                                o_out,
                                &scratch.lora_h,
                                batch,
                                h,
                            );
                        }
                        if let Some(sc) = scoped.as_deref_mut() {
                            sc.record_last_row_io(
                                dev,
                                dense_key.clone(),
                                &g_buf,
                                inter,
                                o_out,
                                h,
                                batch,
                            )?;
                        }
                        return Ok(());
                    }
                }
                ling3_linear_group(
                    dev,
                    scratch,
                    normed_in,
                    batch,
                    h,
                    use_q8,
                    &[(gate, &g_buf), (up, &u_buf)],
                );
                if expert_limit > 0.0 {
                    activation::fused_swiglu_post_clamped(
                        dev,
                        &g_buf,
                        &u_buf,
                        &g_buf,
                        batch * inter,
                        expert_limit,
                    );
                } else {
                    activation::fused_swiglu(dev, &g_buf, &u_buf, &g_buf, batch * inter);
                }
                ling3_linear(dev, scratch, down, &g_buf, o_out, batch, use_q8);
                if has_lora_target(lora, &dense_key) {
                    apply_lora_2d(
                        dev,
                        lora,
                        &dense_key,
                        &g_buf,
                        o_out,
                        &scratch.lora_h,
                        batch,
                        h,
                    );
                }
                if let Some(sc) = scoped.as_deref_mut() {
                    sc.record_last_row_io(dev, dense_key.clone(), &g_buf, inter, o_out, h, batch)?;
                }
                Ok(())
            };
            if can_graph && batch == 1 {
                seq.sync_gpu_graph_gen(scratch.byte_len());
                let gkey = 0x24000usize | layer_idx;
                let _ = crate::models::arch::graph::run_or_capture_gpu_graph_no_seq(
                    dev,
                    seq,
                    scratch,
                    &format!("ling3 dense-ffn L{layer_idx}"),
                    gkey,
                    run_dense,
                )?;
            } else {
                run_dense(scratch)?;
            }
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
            let d_ff_local = gate_exps.rows_per_expert();
            let act_len = batch * k_used * d_ff_local;

            ExecutionScratch::ensure_gpu_f32(
                dev,
                &mut scratch.moe_router_logits,
                batch * cfg.n_experts,
            );
            if scratch.q4_moe_top_idx.len < batch * k_used {
                scratch.q4_moe_top_idx = dev.empty_u32((batch * k_used).max(1));
            }
            ExecutionScratch::ensure_gpu_f32(dev, &mut scratch.q4_moe_top_w, batch * k_used);
            ExecutionScratch::ensure_gpu_f32(dev, &mut scratch.q4_moe_act, act_len);
            ExecutionScratch::ensure_gpu_f32(dev, &mut scratch.q4_moe_act_rot, act_len);
            ExecutionScratch::ensure_gpu_f32(dev, &mut scratch.mm_normed_fwht, batch * h);
            let mut max_q8_cols = h.max(k_used * d_ff_local);
            if let (Some(sg), Some(_), Some(_)) = (shexp_gate, shexp_up, shexp_down) {
                let sh_inter = sg.rows();
                ExecutionScratch::ensure_gpu_f32(dev, &mut scratch.gate, batch * sh_inter);
                ExecutionScratch::ensure_gpu_f32(dev, &mut scratch.up, batch * sh_inter);
                ExecutionScratch::ensure_gpu_f32(dev, &mut scratch.hy4_block_out, batch * h);
                max_q8_cols = max_q8_cols.max(sh_inter);
            }
            scratch.ensure_x_q8_1(dev, batch, max_q8_cols);
            if batch >= 2 {
                scratch.ensure_mm_moe_slot_out(dev, batch * k_used * h);
            }

            let is_resident = !matches!(gate_exps, PackedMoeProj::HostSpilled(_))
                && !matches!(up_exps, PackedMoeProj::HostSpilled(_))
                && !matches!(down_exps, PackedMoeProj::HostSpilled(_));
            let use_b1_prequant = batch == 1
                && use_q8
                && is_resident
                && h.is_multiple_of(32)
                && d_ff_local.is_multiple_of(32)
                && normed_in.len.is_multiple_of(4)
                && packed_moe_supports_b1_blocksum(dev, gate_exps, up_exps, down_exps);

            let mut run_moe = |scratch: &mut ExecutionScratch| -> Result<()> {
                if use_b1_prequant {
                    // Quantize `normed_in` (FWHT-32 + Q8_1 blocksum) ONCE and share across
                    // shared expert (gate/up) + routed MoE stage 1.
                    quant::fwht_rows_block32_q8_1_blocksum(
                        dev,
                        normed_in,
                        &scratch.x_q8_qs,
                        &scratch.x_q8_scales,
                        &scratch.x_q8_sums,
                        h,
                    );
                    let router_out = scratch.moe_router_logits.clone();
                    gate_inp.linear_with_q8_1_blocksum(
                        dev,
                        normed_in,
                        &router_out,
                        &scratch.partial_scratch,
                        &scratch.x_q8_qs_alt,
                        &scratch.x_q8_scales_alt,
                        &scratch.x_q8_sums_alt,
                        1,
                    );
                    moe::moe_topk_sigmoid_bias_group_limited(
                        dev,
                        &router_out,
                        exp_bias.as_ref(),
                        &scratch.q4_moe_top_idx,
                        &scratch.q4_moe_top_w,
                        1,
                        cfg.n_experts,
                        k_used,
                        l3.n_group,
                        l3.topk_group,
                        l3.norm_topk_prob,
                        l3.routed_scaling_factor,
                    );
                    let has_shared = if let (Some(sg), Some(su), Some(sd)) =
                        (shexp_gate, shexp_up, shexp_down)
                    {
                        let sh_inter = sg.rows();
                        let g_buf = scratch.gate.clone();
                        let u_buf = scratch.up.clone();
                        let sh_out = scratch.hy4_block_out.clone();
                        linear_normed_group_prequant_fwht(
                            dev,
                            scratch,
                            normed_in,
                            1,
                            h,
                            true,
                            &[(sg, &g_buf), (su, &u_buf)],
                        );
                        if shared_limit > 0.0 {
                            activation::fused_swiglu_post_clamped(
                                dev,
                                &g_buf,
                                &u_buf,
                                &g_buf,
                                sh_inter,
                                shared_limit,
                            );
                        } else {
                            activation::fused_swiglu(dev, &g_buf, &u_buf, &g_buf, sh_inter);
                        }
                        // Use `_alt` Q8_1 buffers so `scratch.x_q8_*` stays intact for routed MoE.
                        sd.linear_with_q8_1_blocksum(
                            dev,
                            &g_buf,
                            &sh_out,
                            &scratch.partial_scratch,
                            &scratch.x_q8_qs_alt,
                            &scratch.x_q8_scales_alt,
                            &scratch.x_q8_sums_alt,
                            1,
                        );
                        if has_lora_target(lora, &shexp_key) {
                            apply_lora_2d(
                                dev,
                                lora,
                                &shexp_key,
                                &g_buf,
                                &sh_out,
                                &scratch.lora_h,
                                1,
                                h,
                            );
                        }
                        if let Some(sc) = scoped.as_deref_mut() {
                            sc.record_last_row_io(
                                dev,
                                shexp_key.clone(),
                                &g_buf,
                                sh_inter,
                                &sh_out,
                                h,
                                1,
                            )?;
                        }
                        true
                    } else {
                        false
                    };
                    let top_idx = scratch.q4_moe_top_idx.clone();
                    let top_w = scratch.q4_moe_top_w.clone();
                    let x_qs = scratch.x_q8_qs.clone();
                    let x_sc = scratch.x_q8_scales.clone();
                    let x_sm = scratch.x_q8_sums.clone();
                    let sh_buf = scratch.hy4_block_out.clone();
                    let shared_opt = has_shared.then_some(&sh_buf);
                    if try_moe_forward_b1_blocksum(
                        dev,
                        gate_exps,
                        up_exps,
                        down_exps,
                        &x_qs,
                        &x_sc,
                        &x_sm,
                        &top_idx,
                        &top_w,
                        shared_opt,
                        None,
                        o_out,
                        scratch,
                        h,
                        d_ff_local,
                        k_used,
                        0.0,
                        expert_limit,
                        act_kind,
                    ) {
                        return Ok(());
                    }
                    // Fallback if blocksum kernel declined: run generic path & add shared output.
                    let shared_fused = gpu_forward_packed_moe_exec(
                        dev,
                        gate_exps,
                        up_exps,
                        down_exps,
                        normed_in,
                        o_out,
                        1,
                        h,
                        d_ff_local,
                        k_used,
                        act_kind,
                        0.0,
                        expert_limit,
                        shared_opt,
                        None,
                        None,
                        scratch,
                    )?;
                    if has_shared && !shared_fused {
                        add_inplace(dev, o_out, &sh_buf, h);
                    }
                    return Ok(());
                }

                let router_out = scratch.moe_router_logits.clone();
                ling3_linear(
                    dev,
                    scratch,
                    gate_inp,
                    normed_in,
                    &router_out,
                    batch,
                    use_q8,
                );
                moe::moe_topk_sigmoid_bias_group_limited(
                    dev,
                    &router_out,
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

                // Compute optional shared expert first so `gpu_forward_packed_moe_exec` can fuse
                // its addition into stage 2 when supported.
                let has_shared = if let (Some(sg), Some(su), Some(sd)) =
                    (shexp_gate, shexp_up, shexp_down)
                {
                    let sh_inter = sg.rows();
                    let g_buf = scratch.gate.clone();
                    let u_buf = scratch.up.clone();
                    let sh_out = scratch.hy4_block_out.clone();
                    let fused_ok = shared_limit <= 0.0
                        && npu_prefill.is_some_and(|n| {
                            let ok = crate::models::npu_bridge::try_ffn_npu_fused_with_act(
                                dev, n, sg, su, sd, normed_in, &sh_out, batch, false, false,
                            );
                            if ok {
                                n.record_shared_expert_op();
                            }
                            ok
                        });
                    if !fused_ok {
                        if crate::models::npu_bridge::will_dispatch_pair_npu(npu_prefill, su, batch)
                        {
                            if let Some(n) = npu_prefill {
                                n.record_shared_expert_op();
                            }
                            crate::models::npu_bridge::linear_pair_gpu_npu(
                                dev,
                                npu_prefill,
                                sg,
                                su,
                                normed_in,
                                &g_buf,
                                &u_buf,
                                &scratch.partial_scratch,
                                batch,
                                false,
                            );
                        } else {
                            ling3_linear_group(
                                dev,
                                scratch,
                                normed_in,
                                batch,
                                h,
                                use_q8,
                                &[(sg, &g_buf), (su, &u_buf)],
                            );
                        }
                        if shared_limit > 0.0 {
                            activation::fused_swiglu_post_clamped(
                                dev,
                                &g_buf,
                                &u_buf,
                                &g_buf,
                                batch * sh_inter,
                                shared_limit,
                            );
                        } else {
                            activation::fused_swiglu(dev, &g_buf, &u_buf, &g_buf, batch * sh_inter);
                        }
                        if !crate::models::npu_bridge::dispatch_linear_gpu_npu(
                            dev,
                            npu_prefill,
                            sd,
                            &g_buf,
                            &sh_out,
                            &scratch.partial_scratch,
                            batch,
                            false,
                        ) {
                            ling3_linear(dev, scratch, sd, &g_buf, &sh_out, batch, use_q8);
                        }
                        if has_lora_target(lora, &shexp_key) {
                            apply_lora_2d(
                                dev,
                                lora,
                                &shexp_key,
                                &g_buf,
                                &sh_out,
                                &scratch.lora_h,
                                batch,
                                h,
                            );
                        }
                        if let Some(sc) = scoped.as_deref_mut() {
                            sc.record_last_row_io(
                                dev,
                                shexp_key.clone(),
                                &g_buf,
                                sh_inter,
                                &sh_out,
                                h,
                                batch,
                            )?;
                        }
                    }
                    true
                } else {
                    false
                };
                let sh_buf = scratch.hy4_block_out.clone();
                let shared_opt = has_shared.then_some(&sh_buf);
                let shared_fused = gpu_forward_packed_moe_exec(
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
                    shared_opt,
                    None,
                    None,
                    scratch,
                )?;
                if has_shared && !shared_fused {
                    add_inplace(dev, o_out, &sh_buf, batch * h);
                }
                Ok(())
            };

            if can_graph && batch == 1 && is_resident {
                seq.sync_gpu_graph_gen(scratch.byte_len());
                let gkey = 0x24000usize | layer_idx;
                let _ = crate::models::arch::graph::run_or_capture_gpu_graph_no_seq(
                    dev,
                    seq,
                    scratch,
                    &format!("ling3 moe-ffn L{layer_idx}"),
                    gkey,
                    run_moe,
                )?;
            } else {
                run_moe(scratch)?;
            }
        }
    }
    Ok(())
}
