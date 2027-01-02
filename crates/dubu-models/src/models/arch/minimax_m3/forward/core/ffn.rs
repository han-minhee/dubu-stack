use super::super::super::*;
use super::super::try_fused_q8_0_gate_up_swiglu_oai_b1;
use crate::models::arch::PackedMoeProj;
use crate::models::config::{ModelConfig, ModelError, Result};
use crate::models::scratch::ExecutionScratch;
use dubu_kernels::kernels::{Device, activation, moe, quant};
use dubu_kv::kv::SequenceKv;
use std::time::Instant;

#[allow(clippy::too_many_arguments)]
pub(super) fn run_minimax_m3_layer_ffn(
    dev: &Device,
    cfg: &ModelConfig,
    layer: &MiniMaxM3LayerWeights,
    gl: usize,
    seq: &mut SequenceKv,
    scratch: &mut ExecutionScratch,
    batch: usize,
    h: usize,
    alpha: f32,
    limit: f32,
    is_tp: bool,
    is_pp: bool,
    capture_hidden: bool,
    draft_only: bool,
    ffn_fwht_q8_alt_ready: bool,
    npu_prefill: Option<&dubu_npu::npu::NpuSession>,
    mut profile: Option<&mut MiniMaxM3DecodeProfile>,
    has_scoped: bool,
) -> Result<()> {
    // Step F: Dense Lead or Packed MoE + Shared Expert
    let _wmma_min = moe::moe_wmma_min_batch();
    if batch >= 2 && cfg.n_experts > 0 {
        scratch.ensure_mm_moe_slot_out(dev, batch * cfg.n_experts_used * h);
    }
    let ffn_dst = if is_tp {
        &scratch.mm_comm_buf
    } else {
        &scratch.x
    };
    match &layer.ffn {
        MiniMaxM3FfnWeights::Dense { gate, up, down } => {
            let t_sh = Instant::now();
            if crate::models::npu_bridge::will_dispatch_pair_npu(npu_prefill, up, batch) {
                crate::models::npu_bridge::linear_pair_gpu_npu(
                    dev,
                    npu_prefill,
                    gate,
                    up,
                    &scratch.normed,
                    &scratch.gate,
                    &scratch.up,
                    &scratch.partial_scratch,
                    batch,
                    false,
                );
                activation::fused_swiglu_oai(
                    dev,
                    &scratch.gate,
                    &scratch.up,
                    &scratch.gate,
                    batch * gate.rows(),
                    alpha,
                    limit,
                );
            } else if !try_fused_q8_0_gate_up_swiglu_oai_b1(
                dev,
                gate,
                up,
                &scratch.normed,
                &scratch.gate,
                batch,
                alpha,
                limit,
            ) {
                let mut ffn_q8_ready = false;
                if ffn_fwht_q8_alt_ready
                    && gate.linear_prequantized_fwht_q8_1_blocksum(
                        dev,
                        &scratch.x_q8_qs_alt,
                        &scratch.x_q8_scales_alt,
                        &scratch.x_q8_sums_alt,
                        &scratch.gate,
                    )
                {
                } else if gate.expects_fwht_input() {
                    gate.linear_pre_fwht(
                        dev,
                        &scratch.mm_normed_fwht,
                        &scratch.gate,
                        &scratch.partial_scratch,
                        batch,
                    );
                } else {
                    gate.linear_with_q8_1_blocksum(
                        dev,
                        &scratch.normed,
                        &scratch.gate,
                        &scratch.partial_scratch,
                        &scratch.x_q8_qs,
                        &scratch.x_q8_scales,
                        &scratch.x_q8_sums,
                        batch,
                    );
                    ffn_q8_ready = true;
                }
                if ffn_fwht_q8_alt_ready
                    && up.linear_prequantized_fwht_q8_1_blocksum(
                        dev,
                        &scratch.x_q8_qs_alt,
                        &scratch.x_q8_scales_alt,
                        &scratch.x_q8_sums_alt,
                        &scratch.up,
                    )
                {
                } else if up.expects_fwht_input() {
                    up.linear_pre_fwht(
                        dev,
                        &scratch.mm_normed_fwht,
                        &scratch.up,
                        &scratch.partial_scratch,
                        batch,
                    );
                } else if ffn_q8_ready {
                    up.linear_with_q8_1_reuse_x_blocksum(
                        dev,
                        &scratch.normed,
                        &scratch.up,
                        &scratch.partial_scratch,
                        &scratch.x_q8_qs,
                        &scratch.x_q8_scales,
                        &scratch.x_q8_sums,
                        batch,
                    );
                } else {
                    up.linear_with_q8_1_blocksum(
                        dev,
                        &scratch.normed,
                        &scratch.up,
                        &scratch.partial_scratch,
                        &scratch.x_q8_qs,
                        &scratch.x_q8_scales,
                        &scratch.x_q8_sums,
                        batch,
                    );
                }
                activation::fused_swiglu_oai(
                    dev,
                    &scratch.gate,
                    &scratch.up,
                    &scratch.gate,
                    batch * gate.rows(),
                    alpha,
                    limit,
                );
            }
            if npu_prefill.is_some_and(|n| {
                crate::models::npu_bridge::try_linear_m_split_gpu_npu(
                    dev,
                    Some(n),
                    down,
                    &scratch.gate,
                    ffn_dst,
                    &scratch.partial_scratch,
                    batch,
                    false,
                ) || crate::models::npu_bridge::try_linear_npu(
                    dev,
                    n,
                    down,
                    &scratch.gate,
                    ffn_dst,
                    batch,
                    false,
                )
            }) {
            } else if batch == 1 && !draft_only && down.supports_fwht_q8_1_dp4a(dev) {
                down.linear_with_q8_1_blocksum(
                    dev,
                    &scratch.gate,
                    ffn_dst,
                    &scratch.partial_scratch,
                    &scratch.x_q8_qs,
                    &scratch.x_q8_scales,
                    &scratch.x_q8_sums,
                    1,
                );
            } else if down.expects_fwht_input() {
                quant::fwht_rows_block32(
                    dev,
                    &scratch.gate,
                    &scratch.mm_dense_act_rot,
                    batch * down.cols(),
                );
                down.linear_pre_fwht(
                    dev,
                    &scratch.mm_dense_act_rot,
                    ffn_dst,
                    &scratch.partial_scratch,
                    batch,
                );
            } else {
                down.linear(dev, &scratch.gate, ffn_dst, &scratch.partial_scratch, batch);
            }
            if profile.is_some() {
                let _ = dev.sync();
                if let Some(p) = profile.as_mut() {
                    p.shared_ffn_ms += t_sh.elapsed().as_secs_f64() * 1e3;
                }
            }
        }
        MiniMaxM3FfnWeights::PackedMoe {
            router,
            exp_probs_b,
            gate_exps,
            up_exps,
            down_exps,
            shared_gate,
            shared_up,
            shared_down,
        } => {
            // 1. Optional shared expert -> `scratch.mm_shared_out`
            let t_sh = Instant::now();
            let mut ffn_q8_ready = false;
            let has_shared =
                if let (Some(sg), Some(su), Some(sd)) = (shared_gate, shared_up, shared_down) {
                    if let Some(n) = npu_prefill
                        && crate::models::npu_bridge::will_dispatch_pair_npu(Some(n), su, batch)
                    {
                        n.record_shared_expert_op();
                        crate::models::npu_bridge::linear_pair_gpu_npu(
                            dev,
                            Some(n),
                            sg,
                            su,
                            &scratch.normed,
                            &scratch.gate,
                            &scratch.up,
                            &scratch.partial_scratch,
                            batch,
                            false,
                        );
                        activation::fused_swiglu_oai(
                            dev,
                            &scratch.gate,
                            &scratch.up,
                            &scratch.gate,
                            batch * sg.rows(),
                            alpha,
                            limit,
                        );
                    } else if !try_fused_q8_0_gate_up_swiglu_oai_b1(
                        dev,
                        sg,
                        su,
                        &scratch.normed,
                        &scratch.gate,
                        batch,
                        alpha,
                        limit,
                    ) {
                        if ffn_fwht_q8_alt_ready
                            && sg.linear_prequantized_fwht_q8_1_blocksum(
                                dev,
                                &scratch.x_q8_qs_alt,
                                &scratch.x_q8_scales_alt,
                                &scratch.x_q8_sums_alt,
                                &scratch.gate,
                            )
                        {
                        } else if sg.expects_fwht_input() {
                            sg.linear_pre_fwht(
                                dev,
                                &scratch.mm_normed_fwht,
                                &scratch.gate,
                                &scratch.partial_scratch,
                                batch,
                            );
                        } else {
                            sg.linear_with_q8_1_blocksum(
                                dev,
                                &scratch.normed,
                                &scratch.gate,
                                &scratch.partial_scratch,
                                &scratch.x_q8_qs,
                                &scratch.x_q8_scales,
                                &scratch.x_q8_sums,
                                batch,
                            );
                            ffn_q8_ready = true;
                        }
                        if ffn_fwht_q8_alt_ready
                            && su.linear_prequantized_fwht_q8_1_blocksum(
                                dev,
                                &scratch.x_q8_qs_alt,
                                &scratch.x_q8_scales_alt,
                                &scratch.x_q8_sums_alt,
                                &scratch.up,
                            )
                        {
                        } else if su.expects_fwht_input() {
                            su.linear_pre_fwht(
                                dev,
                                &scratch.mm_normed_fwht,
                                &scratch.up,
                                &scratch.partial_scratch,
                                batch,
                            );
                        } else if ffn_q8_ready {
                            su.linear_with_q8_1_reuse_x_blocksum(
                                dev,
                                &scratch.normed,
                                &scratch.up,
                                &scratch.partial_scratch,
                                &scratch.x_q8_qs,
                                &scratch.x_q8_scales,
                                &scratch.x_q8_sums,
                                batch,
                            );
                        } else {
                            su.linear_with_q8_1_blocksum(
                                dev,
                                &scratch.normed,
                                &scratch.up,
                                &scratch.partial_scratch,
                                &scratch.x_q8_qs,
                                &scratch.x_q8_scales,
                                &scratch.x_q8_sums,
                                batch,
                            );
                            ffn_q8_ready = true;
                        }
                        activation::fused_swiglu_oai(
                            dev,
                            &scratch.gate,
                            &scratch.up,
                            &scratch.gate,
                            batch * sg.rows(),
                            alpha,
                            limit,
                        );
                    }
                    if npu_prefill.is_some_and(|n| {
                        crate::models::npu_bridge::try_linear_m_split_gpu_npu(
                            dev,
                            Some(n),
                            sd,
                            &scratch.gate,
                            &scratch.mm_shared_out,
                            &scratch.partial_scratch,
                            batch,
                            false,
                        ) || crate::models::npu_bridge::try_linear_npu(
                            dev,
                            n,
                            sd,
                            &scratch.gate,
                            &scratch.mm_shared_out,
                            batch,
                            false,
                        )
                    }) {
                    } else if batch == 1 && !draft_only && sd.supports_fwht_q8_1_dp4a(dev) {
                        sd.linear_with_q8_1_blocksum(
                            dev,
                            &scratch.gate,
                            &scratch.mm_shared_out,
                            &scratch.partial_scratch,
                            &scratch.x_q8_qs,
                            &scratch.x_q8_scales,
                            &scratch.x_q8_sums,
                            1,
                        );
                    } else if sd.expects_fwht_input() {
                        quant::fwht_rows_block32(
                            dev,
                            &scratch.gate,
                            &scratch.mm_dense_act_rot,
                            batch * sd.cols(),
                        );
                        sd.linear_pre_fwht(
                            dev,
                            &scratch.mm_dense_act_rot,
                            &scratch.mm_shared_out,
                            &scratch.partial_scratch,
                            batch,
                        );
                    } else {
                        sd.linear(
                            dev,
                            &scratch.gate,
                            &scratch.mm_shared_out,
                            &scratch.partial_scratch,
                            batch,
                        );
                    }
                    true
                } else {
                    false
                };
            if profile.is_some() {
                let _ = dev.sync();
                if let Some(p) = profile.as_mut() {
                    p.shared_ffn_ms += t_sh.elapsed().as_secs_f64() * 1e3;
                }
            }

            let _ = ffn_q8_ready;
            let t_rt = Instant::now();
            let active_k = if draft_only {
                static SELF_DRAFT_TOP_K: std::sync::OnceLock<Option<usize>> =
                    std::sync::OnceLock::new();
                (*SELF_DRAFT_TOP_K.get_or_init(|| {
                    std::env::var("DUBU_SELF_DRAFT_TOP_K")
                        .ok()
                        .and_then(|v| v.parse::<usize>().ok())
                }))
                .unwrap_or((cfg.n_experts_used / 2).max(1))
                .clamp(1, cfg.n_experts_used)
            } else if let Some(b_exp) = scratch.moe_spec_expert_budget {
                b_exp.clamp(1, cfg.n_experts_used)
            } else {
                cfg.n_experts_used
            };
            if batch == 1
                && cfg.n_experts <= 512
                && cfg.n_experts * h <= 65_536
                && let WeightMatrix::F32 { buf: rw_buf, .. } = router
            {
                moe::moe_router_gemv_topk_sigmoid_bias_b1(
                    dev,
                    rw_buf,
                    &scratch.normed,
                    exp_probs_b.as_ref(),
                    &scratch.mm_moe_top_idx,
                    &scratch.mm_moe_top_w,
                    cfg.n_experts,
                    h,
                    active_k,
                    cfg.frontier.expert_weights_norm,
                    cfg.frontier.expert_weights_scale,
                );
            } else {
                router.linear(
                    dev,
                    &scratch.normed,
                    &scratch.moe_router_logits,
                    &scratch.partial_scratch,
                    batch,
                );
                moe::moe_topk_sigmoid_bias(
                    dev,
                    &scratch.moe_router_logits,
                    exp_probs_b.as_ref(),
                    &scratch.mm_moe_top_idx,
                    &scratch.mm_moe_top_w,
                    batch,
                    cfg.n_experts,
                    active_k,
                    cfg.frontier.expert_weights_norm,
                    cfg.frontier.expert_weights_scale,
                );
            }
            if profile.is_some() {
                let _ = dev.sync();
                if let Some(p) = profile.as_mut() {
                    p.moe_router_ms += t_rt.elapsed().as_secs_f64() * 1e3;
                }
            }

            // 3. Fused zero-drain GPU MoE experts (+ shared expert add)
            let t_ex = Instant::now();
            let d_ff_local = gate_exps.rows_per_expert();
            let shared_opt = has_shared.then_some(&scratch.mm_shared_out);
            let slot_opt = (batch >= 2).then_some(&scratch.mm_moe_slot_out);
            let (gate_staged, up_staged, down_staged, s1_top_idx, s2_top_idx, same_idx) =
                crate::models::arch::materialize_active_moe_trio(
                    dev,
                    gate_exps,
                    up_exps,
                    down_exps,
                    &scratch.mm_moe_top_idx,
                    batch * active_k,
                )?;
            let gate_exps = &*gate_staged;
            let up_exps = &*up_staged;
            let down_exps = &*down_staged;
            let s1_top_idx = &*s1_top_idx;
            let s2_top_idx = &*s2_top_idx;
            if !(batch == 1
                && same_idx
                && !draft_only
                && ffn_fwht_q8_alt_ready
                && crate::models::arch::try_moe_forward_b1_blocksum(
                    dev,
                    gate_exps,
                    up_exps,
                    down_exps,
                    &scratch.x_q8_qs_alt,
                    &scratch.x_q8_scales_alt,
                    &scratch.x_q8_sums_alt,
                    s1_top_idx,
                    &scratch.mm_moe_top_w,
                    shared_opt,
                    None,
                    ffn_dst,
                    scratch,
                    h,
                    d_ff_local,
                    active_k,
                    alpha,
                    limit,
                    1,
                ))
            {
                match (gate_exps, up_exps, down_exps) {
                    (
                        PackedMoeProj::UProg24 {
                            plane_hi: g_hi,
                            plane_lo: g_lo,
                            scales: g_sc,
                            ..
                        },
                        PackedMoeProj::UProg24 {
                            plane_hi: u_hi,
                            plane_lo: u_lo,
                            scales: u_sc,
                            ..
                        },
                        PackedMoeProj::UProg24 {
                            plane_hi: d_hi,
                            plane_lo: d_lo,
                            scales: d_sc,
                            ..
                        },
                    ) if same_idx => {
                        moe::moe_forward_uprog24_ex(
                            dev,
                            g_hi,
                            g_lo,
                            g_sc,
                            u_hi,
                            u_lo,
                            u_sc,
                            d_hi,
                            d_lo,
                            d_sc,
                            &scratch.mm_normed_fwht,
                            s1_top_idx,
                            &scratch.mm_moe_top_w,
                            &scratch.mm_moe_act,
                            &scratch.mm_moe_act_rot,
                            shared_opt,
                            slot_opt,
                            Some((&scratch.mm_moe_tile_meta, &scratch.mm_moe_tile_count)),
                            ffn_dst,
                            batch,
                            h,
                            d_ff_local,
                            active_k,
                            true,
                            alpha,
                            limit,
                            draft_only,
                        );
                    }
                    (
                        PackedMoeProj::U3Sliced {
                            plane_b2: g_b2,
                            plane_b1: g_b1,
                            scales: g_sc,
                            ..
                        },
                        PackedMoeProj::U3Sliced {
                            plane_b2: u_b2,
                            plane_b1: u_b1,
                            scales: u_sc,
                            ..
                        },
                        PackedMoeProj::U3Sliced {
                            plane_b2: d_b2,
                            plane_b1: d_b1,
                            scales: d_sc,
                            ..
                        },
                    ) if same_idx => {
                        moe::moe_forward_u3_sliced(
                            dev,
                            g_b2,
                            g_b1,
                            g_sc,
                            u_b2,
                            u_b1,
                            u_sc,
                            d_b2,
                            d_b1,
                            d_sc,
                            &scratch.mm_normed_fwht,
                            s1_top_idx,
                            &scratch.mm_moe_top_w,
                            &scratch.mm_moe_act,
                            &scratch.mm_moe_act_rot,
                            shared_opt,
                            ffn_dst,
                            batch,
                            h,
                            d_ff_local,
                            active_k,
                            true,
                            alpha,
                            limit,
                        );
                    }
                    (
                        PackedMoeProj::U2I8 {
                            plane_b2: g_b2,
                            scales: g_sc,
                            ..
                        },
                        PackedMoeProj::U2I8 {
                            plane_b2: u_b2,
                            scales: u_sc,
                            ..
                        },
                        PackedMoeProj::U2I8 {
                            plane_b2: d_b2,
                            scales: d_sc,
                            ..
                        },
                    ) if same_idx => {
                        moe::moe_forward_u2_i8(
                            dev,
                            g_b2,
                            g_sc,
                            u_b2,
                            u_sc,
                            d_b2,
                            d_sc,
                            &scratch.mm_normed_fwht,
                            s1_top_idx,
                            &scratch.mm_moe_top_w,
                            &scratch.mm_moe_act,
                            &scratch.mm_moe_act_rot,
                            shared_opt,
                            ffn_dst,
                            batch,
                            h,
                            d_ff_local,
                            active_k,
                            true,
                            alpha,
                            limit,
                        );
                    }
                    (
                        PackedMoeProj::UProg24 { .. }
                        | PackedMoeProj::U3Sliced { .. }
                        | PackedMoeProj::U2I8 { .. },
                        PackedMoeProj::UProg24 { .. }
                        | PackedMoeProj::U3Sliced { .. }
                        | PackedMoeProj::U2I8 { .. },
                        PackedMoeProj::UProg24 { .. }
                        | PackedMoeProj::U3Sliced { .. }
                        | PackedMoeProj::U2I8 { .. },
                    ) => {
                        match (gate_exps, up_exps) {
                            (
                                PackedMoeProj::UProg24 {
                                    plane_hi: g_hi,
                                    plane_lo: g_lo,
                                    scales: g_sc,
                                    ..
                                },
                                PackedMoeProj::UProg24 {
                                    plane_hi: u_hi,
                                    plane_lo: u_lo,
                                    scales: u_sc,
                                    ..
                                },
                            ) => {
                                moe::moe_stage1_uprog24(
                                    dev,
                                    g_hi,
                                    g_lo,
                                    g_sc,
                                    u_hi,
                                    u_lo,
                                    u_sc,
                                    &scratch.mm_normed_fwht,
                                    s1_top_idx,
                                    &scratch.mm_moe_act,
                                    batch,
                                    h,
                                    d_ff_local,
                                    active_k,
                                    true,
                                    alpha,
                                    limit,
                                );
                            }
                            (
                                PackedMoeProj::U3Sliced {
                                    plane_b2: g_b2,
                                    plane_b1: g_b1,
                                    scales: g_sc,
                                    ..
                                },
                                PackedMoeProj::U3Sliced {
                                    plane_b2: u_b2,
                                    plane_b1: u_b1,
                                    scales: u_sc,
                                    ..
                                },
                            ) => {
                                moe::moe_stage1_u3_sliced(
                                    dev,
                                    g_b2,
                                    g_b1,
                                    g_sc,
                                    u_b2,
                                    u_b1,
                                    u_sc,
                                    &scratch.mm_normed_fwht,
                                    s1_top_idx,
                                    &scratch.mm_moe_act,
                                    batch,
                                    h,
                                    d_ff_local,
                                    active_k,
                                    alpha,
                                    limit,
                                    1,
                                );
                            }
                            (
                                PackedMoeProj::U2I8 {
                                    plane_b2: g_b2,
                                    scales: g_sc,
                                    ..
                                },
                                PackedMoeProj::U2I8 {
                                    plane_b2: u_b2,
                                    scales: u_sc,
                                    ..
                                },
                            ) => {
                                moe::moe_stage1_u2_i8(
                                    dev,
                                    g_b2,
                                    g_sc,
                                    u_b2,
                                    u_sc,
                                    &scratch.mm_normed_fwht,
                                    s1_top_idx,
                                    &scratch.mm_moe_act,
                                    batch,
                                    h,
                                    d_ff_local,
                                    active_k,
                                    alpha,
                                    limit,
                                    1,
                                );
                            }
                            _ => {
                                return Err(ModelError::Unsupported(
                                    "mismatched gate/up PackedMoeProj in MiniMaxM3".into(),
                                ));
                            }
                        }
                        dubu_kernels::kernels::quant::fwht_rows_block32(
                            dev,
                            &scratch.mm_moe_act,
                            &scratch.mm_moe_act_rot,
                            batch * active_k * d_ff_local,
                        );
                        match down_exps {
                            PackedMoeProj::UProg24 {
                                plane_hi: d_hi,
                                plane_lo: d_lo,
                                scales: d_sc,
                                ..
                            } => {
                                moe::moe_stage2_uprog24_ex(
                                    dev,
                                    d_hi,
                                    d_lo,
                                    d_sc,
                                    &scratch.mm_moe_act_rot,
                                    s2_top_idx,
                                    &scratch.mm_moe_top_w,
                                    shared_opt,
                                    slot_opt,
                                    Some((&scratch.mm_moe_tile_meta, &scratch.mm_moe_tile_count)),
                                    ffn_dst,
                                    batch,
                                    h,
                                    d_ff_local,
                                    active_k,
                                    draft_only,
                                );
                            }
                            PackedMoeProj::U3Sliced {
                                plane_b2: d_b2,
                                plane_b1: d_b1,
                                scales: d_sc,
                                ..
                            } => {
                                moe::moe_stage2_u3_sliced(
                                    dev,
                                    d_b2,
                                    d_b1,
                                    d_sc,
                                    &scratch.mm_moe_act_rot,
                                    s2_top_idx,
                                    &scratch.mm_moe_top_w,
                                    shared_opt,
                                    ffn_dst,
                                    batch,
                                    h,
                                    d_ff_local,
                                    active_k,
                                );
                            }
                            PackedMoeProj::U2I8 {
                                plane_b2: d_b2,
                                scales: d_sc,
                                ..
                            } => {
                                moe::moe_stage2_u2_i8(
                                    dev,
                                    d_b2,
                                    d_sc,
                                    &scratch.mm_moe_act_rot,
                                    s2_top_idx,
                                    &scratch.mm_moe_top_w,
                                    shared_opt,
                                    ffn_dst,
                                    batch,
                                    h,
                                    d_ff_local,
                                    active_k,
                                );
                            }
                            _ => unreachable!(),
                        }
                    }
                    _ => {
                        return Err(ModelError::Unsupported(
                            "unsupported PackedMoeProj combination in MiniMaxM3".into(),
                        ));
                    }
                }
            }
            if profile.is_some() {
                let _ = dev.sync();
                if let Some(p) = profile.as_mut() {
                    p.moe_experts_ms += t_ex.elapsed().as_secs_f64() * 1e3;
                }
            }
        }
        MiniMaxM3FfnWeights::Legacy(f) => {
            let t_ex = Instant::now();
            let ffn_in = scratch.normed.clone();
            let ffn_out = scratch.x.clone();
            let can_graph_mm_moe = batch == 1
                && !is_tp
                && !is_pp
                && !capture_hidden
                && !has_scoped
                && profile.is_none()
                && !seq.gpu_graph_disabled
                && dubu_kernels::kernels::cuda::should_enable_minimax_moe_cuda_graph(dev);
            if can_graph_mm_moe {
                if h.is_multiple_of(32) {
                    scratch.ensure_x_q8_1(dev, 1, h);
                }
                seq.sync_gpu_graph_gen(scratch.byte_len());
                let gkey = 0x4D4D_0000usize | gl;
                let _ = crate::models::arch::graph::run_or_capture_gpu_graph_no_seq(
                    dev,
                    seq,
                    scratch,
                    &format!("minimax-moe-ffn L{gl}"),
                    gkey,
                    |scratch| {
                        crate::models::arch::gpu_forward_ffn(
                            dev, cfg, f, &ffn_in, None, &ffn_out, 1, scratch,
                        )
                    },
                )?;
            } else {
                crate::models::arch::gpu_forward_ffn_with_npu(
                    dev,
                    cfg,
                    f,
                    &ffn_in,
                    None,
                    &ffn_out,
                    batch,
                    scratch,
                    false,
                    None,
                    npu_prefill,
                )?;
            }
            if profile.is_some() {
                let _ = dev.sync();
                if let Some(p) = profile.as_mut() {
                    p.moe_experts_ms += t_ex.elapsed().as_secs_f64() * 1e3;
                }
            }
        }
    }
    Ok(())
}
