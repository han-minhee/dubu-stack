use super::*;

use super::{PackedMoeProj, add_inplace};
use crate::models::config::{ModelConfig, ModelError, Result};
use crate::models::dist::DistContext;
use crate::models::scratch::{ExecutionScratch, WeightMatrix};
use dubu_kernels::kernels::{
    activation,
    backend::{Device, GpuBuffer},
    moe, quant,
};
use std::time::Instant;

#[allow(clippy::too_many_arguments)]
pub(super) fn gpu_forward_hy4_ffn(
    dev: &Device,
    cfg: &ModelConfig,
    ffn: &Hy4FlashFfnWeights,
    clamp_limit: f32,
    post_norm: &GpuBuffer,
    batch: usize,
    scratch: &mut ExecutionScratch,
    tp_dist: Option<&DistContext>,
    mut prof: Option<&mut Hy4FlashDecodeProfile>,
    npu: Option<&dubu_npu::npu::NpuSession>,
) -> Result<()> {
    let h = cfg.hidden_size;
    let eps = cfg.rms_norm_eps;
    let t_ffn_start = Instant::now();
    let npu_prefill = npu.filter(|n| batch > 1 && batch >= n.config.effective_prefill_min_batch());

    match ffn {
        Hy4FlashFfnWeights::Dense { gate, up, down } => {
            let inter = gate.rows();
            let dense_ready =
                crate::models::npu_bridge::will_dispatch_pair_npu(npu_prefill, up, batch);
            let dense_outcome = npu_prefill
                .filter(|n| {
                    dense_ready
                        && (n.should_parallel_split_gemm(
                            dubu_core::core::DType::F16,
                            batch,
                            gate.rows(),
                            gate.cols(),
                        ) || n.should_offload_prefill_gemm(
                            dubu_core::core::DType::F16,
                            batch,
                            gate.rows(),
                            gate.cols(),
                        ))
                })
                .map_or(
                    crate::models::npu_bridge::FusedFfnOutcome::NotEligible,
                    |n| {
                        crate::models::npu_bridge::try_ffn_npu_fused_with_act_ex(
                            dev,
                            n,
                            gate,
                            up,
                            down,
                            &scratch.normed,
                            &scratch.hy4_block_out,
                            batch,
                            false,
                            false,
                        )
                    },
                );
            if dense_outcome != crate::models::npu_bridge::FusedFfnOutcome::Executed {
                let allow_npu_retry = dense_ready
                    && dense_outcome != crate::models::npu_bridge::FusedFfnOutcome::AttemptedFailed;
                if allow_npu_retry
                    && npu_prefill.is_some_and(|n| {
                        n.should_parallel_split_gemm(
                            dubu_core::core::DType::F16,
                            batch,
                            gate.rows(),
                            gate.cols(),
                        ) || n.should_offload_prefill_gemm(
                            dubu_core::core::DType::F16,
                            batch,
                            gate.rows(),
                            gate.cols(),
                        )
                    })
                {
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
                } else {
                    let dense_q8_ready = linear_can_q8_1(gate);
                    if dense_q8_ready
                        || (batch == 1
                            && gate.supports_fwht_q8_1_dp4a(dev)
                            && up.supports_fwht_q8_1_dp4a(dev))
                    {
                        gate.linear_with_q8_1_blocksum(
                            dev,
                            &scratch.normed,
                            &scratch.gate,
                            &scratch.partial_scratch,
                            &scratch.x_q8_qs_alt,
                            &scratch.x_q8_scales_alt,
                            &scratch.x_q8_sums_alt,
                            batch,
                        );
                        up.linear_with_q8_1_reuse_x_blocksum(
                            dev,
                            &scratch.normed,
                            &scratch.up,
                            &scratch.partial_scratch,
                            &scratch.x_q8_qs_alt,
                            &scratch.x_q8_scales_alt,
                            &scratch.x_q8_sums_alt,
                            batch,
                        );
                    } else {
                        gate.linear(
                            dev,
                            &scratch.normed,
                            &scratch.gate,
                            &scratch.partial_scratch,
                            batch,
                        );
                        up.linear(
                            dev,
                            &scratch.normed,
                            &scratch.up,
                            &scratch.partial_scratch,
                            batch,
                        );
                    }
                }
                activation::fused_swiglu(
                    dev,
                    &scratch.gate,
                    &scratch.up,
                    &scratch.gate,
                    batch * inter,
                );
                if !(allow_npu_retry
                    && crate::models::npu_bridge::dispatch_linear_gpu_npu(
                        dev,
                        npu_prefill,
                        down,
                        &scratch.gate,
                        &scratch.hy4_block_out,
                        &scratch.partial_scratch,
                        batch,
                        false,
                    ))
                {
                    down.linear(
                        dev,
                        &scratch.gate,
                        &scratch.hy4_block_out,
                        &scratch.partial_scratch,
                        batch,
                    );
                }
            }
            if let Some(p) = prof.as_deref_mut() {
                let _ = dev.sync();
                p.ffn_ms += t_ffn_start.elapsed().as_secs_f64() * 1e3;
            }
        }
        Hy4FlashFfnWeights::LatentMoe {
            gate_inp,
            exp_probs_b,
            routed_down,
            routed_up,
            gate_exps,
            up_exps,
            down_exps,
            shexp_gate,
            shexp_up,
            shexp_down,
        } => {
            let k_used = cfg.n_experts_used.min(cfg.n_experts).max(1);
            let hy = &cfg.frontier.hy4;
            let lat_dim = if routed_down.is_some() {
                hy.expert_latent_length
            } else {
                h
            };

            let t_r = Instant::now();
            if batch == 1
                && cfg.n_experts <= 512
                && cfg.n_experts * h <= 65_536
                && let WeightMatrix::F32 { buf: rw_buf, .. } = gate_inp
            {
                moe::moe_router_gemv_topk_sigmoid_bias_b1(
                    dev,
                    rw_buf,
                    &scratch.normed,
                    exp_probs_b.as_ref(),
                    &scratch.hy4_moe_top_idx,
                    &scratch.hy4_moe_top_w,
                    cfg.n_experts,
                    h,
                    k_used,
                    cfg.frontier.expert_weights_norm,
                    cfg.frontier.expert_weights_scale,
                );
            } else {
                gate_inp.linear(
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
                    &scratch.hy4_moe_top_idx,
                    &scratch.hy4_moe_top_w,
                    batch,
                    cfg.n_experts,
                    k_used,
                    cfg.frontier.expert_weights_norm,
                    cfg.frontier.expert_weights_scale,
                );
            }
            if let Some(p) = prof.as_deref_mut() {
                let _ = dev.sync();
                p.moe_router_ms += t_r.elapsed().as_secs_f64() * 1e3;
            }

            let t_ld = Instant::now();
            let use_latent_in = routed_down.is_some();
            let mut ffn_q8_ready = false;
            if let Some(rd) = routed_down {
                if linear_can_q8_1(rd) {
                    rd.linear_with_q8_1(
                        dev,
                        &scratch.normed,
                        &scratch.hy4_latent_in,
                        &scratch.partial_scratch,
                        &scratch.x_q8_qs_alt,
                        &scratch.x_q8_scales_alt,
                        &scratch.x_q8_sums_alt,
                        batch,
                    );
                    ffn_q8_ready = true;
                } else {
                    rd.linear(
                        dev,
                        &scratch.normed,
                        &scratch.hy4_latent_in,
                        &scratch.partial_scratch,
                        batch,
                    );
                }
            }
            let d_ff_local = gate_exps.rows_per_expert();
            let d_rows = down_exps.rows_per_expert();
            let act_len = batch * k_used * d_ff_local;
            let gate_needs_fwht = gate_exps.expects_fwht_input();
            let down_needs_fwht = down_exps.expects_fwht_input();
            if scratch.hy4_moe_act.len < act_len {
                scratch.hy4_moe_act = dev.empty_f32(act_len.next_power_of_two().max(act_len));
            }
            if down_needs_fwht && scratch.q4_moe_act_rot.len < act_len {
                scratch.q4_moe_act_rot = dev.empty_f32(act_len.next_power_of_two().max(act_len));
            }
            let top_idx_gpu = scratch.hy4_moe_top_idx.clone();
            let (gate_staged, up_staged, down_staged, s1_top_idx, s2_top_idx, same_idx) =
                crate::models::arch::materialize_active_moe_trio(
                    dev,
                    gate_exps,
                    up_exps,
                    down_exps,
                    &top_idx_gpu,
                    batch * k_used,
                )?;
            let gate_exps = &*gate_staged;
            let up_exps = &*up_staged;
            let down_exps = &*down_staged;
            let s1_top_idx = &*s1_top_idx;
            let s2_top_idx = &*s2_top_idx;
            let eff_n_exp = gate_exps.n_experts();
            if same_idx && matches!(gate_exps, PackedMoeProj::GgmlRaw { .. }) && batch >= 8 {
                scratch.ensure_hy4_moe_grouped(dev, batch, eff_n_exp, k_used, d_ff_local, d_rows);
            } else if batch >= 2 {
                scratch.ensure_mm_moe_slot_out(dev, batch * k_used * d_rows);
            }
            let expert_inp = if use_latent_in {
                &scratch.hy4_latent_in
            } else {
                &scratch.normed
            };
            let expert_out = if routed_up.is_some() {
                &scratch.hy4_latent_out
            } else {
                &scratch.hy4_block_out
            };
            let mut handled_uma_b1 = false;
            if batch == 1
                && same_idx
                && crate::models::arch::packed_moe_supports_b1_blocksum(
                    dev, gate_exps, up_exps, down_exps,
                )
                && lat_dim.is_multiple_of(32)
                && d_ff_local.is_multiple_of(32)
                && expert_inp.len.is_multiple_of(4)
                && scratch.x_q8_qs.len >= (lat_dim / 4).next_multiple_of(4)
                && scratch.x_q8_scales.len >= lat_dim / 32
                && scratch.x_q8_sums.len >= lat_dim / 32
            {
                quant::fwht_rows_block32_q8_1_blocksum(
                    dev,
                    expert_inp,
                    &scratch.x_q8_qs,
                    &scratch.x_q8_scales,
                    &scratch.x_q8_sums,
                    lat_dim,
                );
                handled_uma_b1 = crate::models::arch::try_moe_forward_b1_blocksum(
                    dev,
                    gate_exps,
                    up_exps,
                    down_exps,
                    &scratch.x_q8_qs,
                    &scratch.x_q8_scales,
                    &scratch.x_q8_sums,
                    s1_top_idx,
                    &scratch.hy4_moe_top_w,
                    None,
                    None,
                    expert_out,
                    scratch,
                    lat_dim,
                    d_ff_local,
                    k_used,
                    0.0,
                    clamp_limit,
                    3,
                );
            }
            if !handled_uma_b1 && gate_needs_fwht {
                if scratch.mm_normed_fwht.len < batch * lat_dim {
                    scratch.mm_normed_fwht = dev.empty_f32((batch * lat_dim).next_power_of_two());
                }
                quant::fwht_rows_block32(dev, expert_inp, &scratch.mm_normed_fwht, batch * lat_dim);
            }
            if let Some(p) = prof.as_deref_mut() {
                let _ = dev.sync();
                p.moe_latent_ms += t_ld.elapsed().as_secs_f64() * 1e3;
            }

            let t_e = Instant::now();
            if handled_uma_b1 {
                if let Some(p) = prof.as_deref_mut() {
                    let _ = dev.sync();
                    p.moe_experts_ms += t_e.elapsed().as_secs_f64() * 1e3;
                }
                let t_lu = Instant::now();
                if let Some(ru) = routed_up {
                    ru.linear_with_q8_1_blocksum(
                        dev,
                        &scratch.hy4_latent_out,
                        &scratch.hy4_block_out,
                        &scratch.partial_scratch,
                        &scratch.x_q8_qs_alt,
                        &scratch.x_q8_scales_alt,
                        &scratch.x_q8_sums_alt,
                        batch,
                    );
                }
                if let Some(p) = prof.as_deref_mut() {
                    let _ = dev.sync();
                    p.moe_latent_ms += t_lu.elapsed().as_secs_f64() * 1e3;
                }
            } else {
                let n_slots = batch * k_used;
                let max_tiles = (n_slots / 16 + 512).min(n_slots).max(1);
                let tiles_opt = if scratch.mm_moe_tile_meta.len >= max_tiles * 34 {
                    Some((&scratch.mm_moe_tile_meta, &scratch.mm_moe_tile_count))
                } else {
                    None
                };
                let mut _stage1_built_tiles = false;
                let slot_opt = if batch >= 2 {
                    Some(&scratch.mm_moe_slot_out)
                } else {
                    None
                };

                match (gate_exps, up_exps) {
                    (
                        PackedMoeProj::GgmlRaw {
                            raw_u32: g_raw,
                            dtype: g_dt,
                            cols: g_cols,
                            ..
                        },
                        PackedMoeProj::GgmlRaw {
                            raw_u32: u_raw,
                            dtype: u_dt,
                            ..
                        },
                    ) => {
                        if let PackedMoeProj::GgmlRaw {
                            raw_u32: d_raw,
                            dtype: d_dt,
                            rows_per_expert: d_rows_raw,
                            cols: d_cols_raw,
                            ..
                        } = down_exps
                        {
                            if same_idx && batch >= 8 {
                                moe::moe_forward_ggml_raw_grouped_clamped(
                                    dev,
                                    g_raw,
                                    *g_dt,
                                    u_raw,
                                    *u_dt,
                                    d_raw,
                                    *d_dt,
                                    expert_inp,
                                    s1_top_idx,
                                    &scratch.hy4_moe_top_w,
                                    &scratch.q4_moe_expert_offsets,
                                    &scratch.q4_moe_sorted_tok,
                                    &scratch.q4_moe_sorted_w,
                                    &scratch.q4_moe_slot_to_sorted,
                                    &scratch.hy4_moe_act,
                                    &scratch.q4_moe_grouped_out,
                                    expert_out,
                                    batch,
                                    eff_n_exp,
                                    *g_cols,
                                    d_ff_local,
                                    k_used,
                                    clamp_limit,
                                );
                                if let Some(p) = prof.as_deref_mut() {
                                    let _ = dev.sync();
                                    p.moe_experts_ms += t_e.elapsed().as_secs_f64() * 1e3;
                                }
                                if let Some(ru) = routed_up {
                                    ru.linear(
                                        dev,
                                        &scratch.hy4_latent_out,
                                        &scratch.hy4_block_out,
                                        &scratch.partial_scratch,
                                        batch,
                                    );
                                }
                                let _ = d_rows_raw;
                                let _ = d_cols_raw;
                                // Continue to shared expert below
                            } else {
                                moe::moe_stage1_ggml_raw_clamped(
                                    dev,
                                    g_raw,
                                    *g_dt,
                                    u_raw,
                                    *u_dt,
                                    expert_inp,
                                    s1_top_idx,
                                    &scratch.hy4_moe_act,
                                    batch,
                                    *g_cols,
                                    d_ff_local,
                                    k_used,
                                    clamp_limit,
                                );
                                moe::moe_stage2_ggml_raw_with_scratch(
                                    dev,
                                    d_raw,
                                    *d_dt,
                                    &scratch.hy4_moe_act,
                                    s2_top_idx,
                                    &scratch.hy4_moe_top_w,
                                    expert_out,
                                    Some(&scratch.mm_moe_slot_out),
                                    batch,
                                    *d_rows_raw,
                                    *d_cols_raw,
                                    k_used,
                                );
                            }
                        } else {
                            moe::moe_stage1_ggml_raw_clamped(
                                dev,
                                g_raw,
                                *g_dt,
                                u_raw,
                                *u_dt,
                                expert_inp,
                                s1_top_idx,
                                &scratch.hy4_moe_act,
                                batch,
                                *g_cols,
                                d_ff_local,
                                k_used,
                                clamp_limit,
                            );
                            if down_needs_fwht {
                                quant::fwht_rows_block32(
                                    dev,
                                    &scratch.hy4_moe_act,
                                    &scratch.q4_moe_act_rot,
                                    act_len,
                                );
                            }
                        }
                    }
                    (
                        PackedMoeProj::Q8_0SoA {
                            qs: g_qs,
                            scales: g_sc,
                            cols: g_cols,
                            qs_row_stride_u32: g_qs_stride,
                            scales_per_row_u32: g_sc_stride,
                            ..
                        },
                        PackedMoeProj::Q8_0SoA {
                            qs: u_qs,
                            scales: u_sc,
                            ..
                        },
                    ) => {
                        moe::moe_stage1_q8_0_soa_f32_clamped(
                            dev,
                            g_qs,
                            g_sc,
                            u_qs,
                            u_sc,
                            expert_inp,
                            s1_top_idx,
                            &scratch.hy4_moe_act,
                            batch,
                            *g_cols,
                            d_ff_local,
                            k_used,
                            *g_qs_stride,
                            *g_sc_stride,
                            clamp_limit,
                        );
                        if down_needs_fwht {
                            quant::fwht_rows_block32(
                                dev,
                                &scratch.hy4_moe_act,
                                &scratch.q4_moe_act_rot,
                                act_len,
                            );
                        }
                    }
                    (
                        PackedMoeProj::UProg24 {
                            plane_hi: g_hi,
                            plane_lo: g_lo,
                            scales: g_sc,
                            cols: g_cols,
                            ..
                        },
                        PackedMoeProj::UProg24 {
                            plane_hi: u_hi,
                            plane_lo: u_lo,
                            scales: u_sc,
                            ..
                        },
                    ) => {
                        moe::moe_stage1_uprog24_act(
                            dev,
                            g_hi,
                            g_lo,
                            g_sc,
                            u_hi,
                            u_lo,
                            u_sc,
                            &scratch.mm_normed_fwht,
                            s1_top_idx,
                            tiles_opt,
                            &scratch.hy4_moe_act,
                            if down_needs_fwht {
                                Some(&scratch.q4_moe_act_rot)
                            } else {
                                None
                            },
                            batch,
                            *g_cols,
                            d_ff_local,
                            k_used,
                            0.0,
                            clamp_limit,
                            3,
                            false,
                        );
                        _stage1_built_tiles = tiles_opt.is_some();
                    }
                    (
                        PackedMoeProj::U3Sliced {
                            plane_b2: g_b2,
                            plane_b1: g_b1,
                            scales: g_sc,
                            cols: g_cols,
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
                            &scratch.hy4_moe_act,
                            batch,
                            *g_cols,
                            d_ff_local,
                            k_used,
                            0.0,
                            clamp_limit,
                            3,
                        );
                        if down_needs_fwht {
                            quant::fwht_rows_block32(
                                dev,
                                &scratch.hy4_moe_act,
                                &scratch.q4_moe_act_rot,
                                act_len,
                            );
                        }
                    }
                    (
                        PackedMoeProj::U2I8 {
                            plane_b2: g_b2,
                            scales: g_sc,
                            cols: g_cols,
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
                            &scratch.hy4_moe_act,
                            batch,
                            *g_cols,
                            d_ff_local,
                            k_used,
                            0.0,
                            clamp_limit,
                            3,
                        );
                        if down_needs_fwht {
                            quant::fwht_rows_block32(
                                dev,
                                &scratch.hy4_moe_act,
                                &scratch.q4_moe_act_rot,
                                act_len,
                            );
                        }
                    }
                    _ => {
                        return Err(ModelError::Unsupported(
                        "HY4-Flash requires matching gate/up MoE weights (GgmlRaw, Q8_0SoA, UProg24, U3Sliced, or U2I8)".into(),
                    ));
                    }
                }

                // Stage-2 for all cases not already fused in GgmlRaw Stage-1+2 above.
                let handled_grouped_ggml = same_idx
                    && matches!(
                        (gate_exps, up_exps, down_exps),
                        (
                            PackedMoeProj::GgmlRaw { .. },
                            PackedMoeProj::GgmlRaw { .. },
                            PackedMoeProj::GgmlRaw { .. },
                        )
                    );
                if !handled_grouped_ggml {
                    let s2_act = if down_needs_fwht {
                        &scratch.q4_moe_act_rot
                    } else {
                        &scratch.hy4_moe_act
                    };
                    match down_exps {
                        PackedMoeProj::UProg24 {
                            plane_hi: d_hi,
                            plane_lo: d_lo,
                            scales: d_sc,
                            rows_per_expert: d_rows,
                            cols: d_cols,
                            ..
                        } => {
                            moe::moe_stage2_uprog24_ex(
                                dev,
                                d_hi,
                                d_lo,
                                d_sc,
                                s2_act,
                                s2_top_idx,
                                &scratch.hy4_moe_top_w,
                                None,
                                slot_opt,
                                tiles_opt,
                                expert_out,
                                batch,
                                *d_rows,
                                *d_cols,
                                k_used,
                                false,
                            );
                        }
                        PackedMoeProj::U3Sliced {
                            plane_b2: d_b2,
                            plane_b1: d_b1,
                            scales: d_sc,
                            rows_per_expert: d_rows,
                            cols: d_cols,
                            ..
                        } => {
                            moe::moe_stage2_u3_sliced(
                                dev,
                                d_b2,
                                d_b1,
                                d_sc,
                                s2_act,
                                s2_top_idx,
                                &scratch.hy4_moe_top_w,
                                None,
                                expert_out,
                                batch,
                                *d_rows,
                                *d_cols,
                                k_used,
                            );
                        }
                        PackedMoeProj::U2I8 {
                            plane_b2: d_b2,
                            scales: d_sc,
                            rows_per_expert: d_rows,
                            cols: d_cols,
                            ..
                        } => {
                            moe::moe_stage2_u2_i8(
                                dev,
                                d_b2,
                                d_sc,
                                s2_act,
                                s2_top_idx,
                                &scratch.hy4_moe_top_w,
                                None,
                                expert_out,
                                batch,
                                *d_rows,
                                *d_cols,
                                k_used,
                            );
                        }
                        PackedMoeProj::Q8_0SoA {
                            qs: d_qs,
                            scales: d_sc,
                            rows_per_expert: d_rows,
                            cols: d_cols,
                            qs_row_stride_u32: d_qs_stride,
                            scales_per_row_u32: d_sc_stride,
                            ..
                        } => {
                            moe::moe_stage2_q8_0_soa_f32(
                                dev,
                                d_qs,
                                d_sc,
                                s2_act,
                                s2_top_idx,
                                &scratch.hy4_moe_top_w,
                                expert_out,
                                batch,
                                *d_rows,
                                *d_cols,
                                k_used,
                                *d_qs_stride,
                                *d_sc_stride,
                            );
                        }
                        PackedMoeProj::GgmlRaw {
                            raw_u32: d_raw,
                            dtype: d_dt,
                            rows_per_expert: d_rows,
                            cols: d_cols,
                            ..
                        } => {
                            moe::moe_stage2_ggml_raw_with_scratch(
                                dev,
                                d_raw,
                                *d_dt,
                                s2_act,
                                s2_top_idx,
                                &scratch.hy4_moe_top_w,
                                expert_out,
                                slot_opt,
                                batch,
                                *d_rows,
                                *d_cols,
                                k_used,
                            );
                        }
                        _ => {
                            return Err(ModelError::Unsupported(
                                "unsupported HY4-Flash MoE down projection dtype".into(),
                            ));
                        }
                    }
                }
                if !handled_grouped_ggml || batch < 8 {
                    if let Some(p) = prof.as_deref_mut() {
                        let _ = dev.sync();
                        p.moe_experts_ms += t_e.elapsed().as_secs_f64() * 1e3;
                    }

                    let t_lu = Instant::now();
                    if let Some(ru) = routed_up {
                        // Linear routed_up maps partial [batch, lat_dim] -> partial [batch, h] BEFORE single AllReduce.
                        ru.linear(
                            dev,
                            &scratch.hy4_latent_out,
                            &scratch.hy4_block_out,
                            &scratch.partial_scratch,
                            batch,
                        );
                    } else {
                        let _ = lat_dim;
                    }
                    if let Some(p) = prof.as_deref_mut() {
                        let _ = dev.sync();
                        p.moe_latent_ms += t_lu.elapsed().as_secs_f64() * 1e3;
                    }
                } else if let Some(p) = prof.as_deref_mut() {
                    let _ = dev.sync();
                    p.moe_latent_ms += Instant::now().elapsed().as_secs_f64() * 1e3;
                }
            }

            let t_sh = Instant::now();
            let sh_inter = shexp_gate.rows();
            let shexp_ready =
                crate::models::npu_bridge::will_dispatch_pair_npu(npu_prefill, shexp_up, batch);
            if shexp_ready
                && npu_prefill.is_some_and(|n| {
                    n.should_parallel_split_gemm(
                        dubu_core::core::DType::F16,
                        batch,
                        shexp_gate.rows(),
                        shexp_gate.cols(),
                    ) || n.should_offload_prefill_gemm(
                        dubu_core::core::DType::F16,
                        batch,
                        shexp_gate.rows(),
                        shexp_gate.cols(),
                    )
                })
            {
                let shexp_outcome = npu_prefill.map_or(
                    crate::models::npu_bridge::FusedFfnOutcome::NotEligible,
                    |n| {
                        let out = crate::models::npu_bridge::try_ffn_npu_fused_with_act_ex(
                            dev,
                            n,
                            shexp_gate,
                            shexp_up,
                            shexp_down,
                            &scratch.normed,
                            &scratch.hy4_shexp_out,
                            batch,
                            false,
                            false,
                        );
                        if out == crate::models::npu_bridge::FusedFfnOutcome::Executed {
                            n.record_shared_expert_op();
                        }
                        out
                    },
                );
                if shexp_outcome != crate::models::npu_bridge::FusedFfnOutcome::Executed {
                    let allow_npu_retry = shexp_outcome
                        != crate::models::npu_bridge::FusedFfnOutcome::AttemptedFailed;
                    if allow_npu_retry {
                        crate::models::npu_bridge::linear_pair_gpu_npu(
                            dev,
                            npu_prefill,
                            shexp_gate,
                            shexp_up,
                            &scratch.normed,
                            &scratch.gate,
                            &scratch.up,
                            &scratch.partial_scratch,
                            batch,
                            false,
                        );
                    } else {
                        shexp_gate.linear(
                            dev,
                            &scratch.normed,
                            &scratch.gate,
                            &scratch.partial_scratch,
                            batch,
                        );
                        shexp_up.linear(
                            dev,
                            &scratch.normed,
                            &scratch.up,
                            &scratch.partial_scratch,
                            batch,
                        );
                    }
                    activation::fused_swiglu(
                        dev,
                        &scratch.gate,
                        &scratch.up,
                        &scratch.gate,
                        batch * sh_inter,
                    );
                    if !(allow_npu_retry
                        && crate::models::npu_bridge::dispatch_linear_gpu_npu(
                            dev,
                            npu_prefill,
                            shexp_down,
                            &scratch.gate,
                            &scratch.hy4_shexp_out,
                            &scratch.partial_scratch,
                            batch,
                            false,
                        ))
                    {
                        shexp_down.linear(
                            dev,
                            &scratch.gate,
                            &scratch.hy4_shexp_out,
                            &scratch.partial_scratch,
                            batch,
                        );
                    }
                }
            } else {
                if ffn_q8_ready {
                    shexp_gate.linear_with_q8_1_reuse_x(
                        dev,
                        &scratch.normed,
                        &scratch.gate,
                        &scratch.partial_scratch,
                        &scratch.x_q8_qs_alt,
                        &scratch.x_q8_scales_alt,
                        &scratch.x_q8_sums_alt,
                        batch,
                    );
                } else if linear_can_q8_1(shexp_gate) {
                    shexp_gate.linear_with_q8_1(
                        dev,
                        &scratch.normed,
                        &scratch.gate,
                        &scratch.partial_scratch,
                        &scratch.x_q8_qs_alt,
                        &scratch.x_q8_scales_alt,
                        &scratch.x_q8_sums_alt,
                        batch,
                    );
                    ffn_q8_ready = true;
                } else {
                    shexp_gate.linear(
                        dev,
                        &scratch.normed,
                        &scratch.gate,
                        &scratch.partial_scratch,
                        batch,
                    );
                }
                if ffn_q8_ready {
                    shexp_up.linear_with_q8_1_reuse_x(
                        dev,
                        &scratch.normed,
                        &scratch.up,
                        &scratch.partial_scratch,
                        &scratch.x_q8_qs_alt,
                        &scratch.x_q8_scales_alt,
                        &scratch.x_q8_sums_alt,
                        batch,
                    );
                } else {
                    shexp_up.linear(
                        dev,
                        &scratch.normed,
                        &scratch.up,
                        &scratch.partial_scratch,
                        batch,
                    );
                }
                activation::fused_swiglu(
                    dev,
                    &scratch.gate,
                    &scratch.up,
                    &scratch.gate,
                    batch * sh_inter,
                );
                shexp_down.linear(
                    dev,
                    &scratch.gate,
                    &scratch.hy4_shexp_out,
                    &scratch.partial_scratch,
                    batch,
                );
            }
            add_inplace(
                dev,
                &scratch.hy4_block_out,
                &scratch.hy4_shexp_out,
                batch * h,
            );
            if let Some(p) = prof.as_deref_mut() {
                let _ = dev.sync();
                p.moe_shared_ms += t_sh.elapsed().as_secs_f64() * 1e3;
                p.ffn_ms += t_ffn_start.elapsed().as_secs_f64() * 1e3;
            }
        }
    }

    hy4_all_reduce_block_out_and_rms_norm(dev, tp_dist, scratch, post_norm, batch, h, eps, prof)?;
    Ok(())
}
