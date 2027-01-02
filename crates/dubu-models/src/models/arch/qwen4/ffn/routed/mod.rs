mod stages;
mod uprog_fast;

use super::super::*;
use super::lora_pair_single;
use crate::models::arch::PackedMoeProj;
use crate::models::lora::LoraRuntimeContext;
use crate::models::scratch::ExecutionScratch;
use dubu_kernels::kernels::{Device, GpuBuffer, activation, gemv, lora, moe, quant};

#[allow(clippy::too_many_arguments)]
pub(super) fn run_routed_moe(
    dev: &Device,
    ffn: &Qwen4FfnWeights,
    batch: usize,
    h: usize,
    d_ff: usize,
    k_used: usize,
    layer_idx: usize,
    cur_already_q8_1: bool,
    cur_fwht_q8_1_ready: bool,
    cur_f32_fwht_ready: bool,
    draft_mode: bool,
    lora: Option<LoraRuntimeContext<'_>>,
    scratch: &ExecutionScratch,
    shared_opt: Option<(&GpuBuffer, &GpuBuffer)>,
) {
    let (gate_staged, up_staged, down_staged, s1_top_idx, s2_top_idx, same_idx) =
        crate::models::arch::materialize_active_moe_trio(
            dev,
            &ffn.gate_exps,
            &ffn.up_exps,
            &ffn.down_exps,
            &scratch.q4_moe_top_idx,
            batch * k_used,
        )
        .expect("materialize active MoE trio");
    let gate_exps = &*gate_staged;
    let up_exps = &*up_staged;
    let down_exps = &*down_staged;
    let s1_top_idx = &*s1_top_idx;
    let s2_top_idx = &*s2_top_idx;
    let eff_n_exp = gate_exps.n_experts();
    match (gate_exps, up_exps, down_exps) {
        (
            PackedMoeProj::Q8_0SoA {
                qs: g_qs,
                scales: g_sc,
                qs_row_stride_u32: gu_qstride,
                scales_per_row_u32: gu_sstride,
                ..
            },
            PackedMoeProj::Q8_0SoA {
                qs: u_qs,
                scales: u_sc,
                ..
            },
            PackedMoeProj::Q8_0SoA {
                qs: d_qs,
                scales: d_sc,
                qs_row_stride_u32: dn_qstride,
                scales_per_row_u32: dn_sstride,
                ..
            },
        ) if dev.supports_f16 && h.is_multiple_of(32) && d_ff.is_multiple_of(32) => {
            let moe_g_name = format!("blk.{layer_idx}.ffn_gate_exps.weight");
            let moe_u_name = format!("blk.{layer_idx}.ffn_up_exps.weight");
            let moe_d_name = format!("blk.{layer_idx}.ffn_down_exps.weight");
            let moe_g_lora = lora_pair_single(lora, &moe_g_name);
            let moe_u_lora = lora_pair_single(lora, &moe_u_name);
            let moe_d_lora = lora_pair_single(lora, &moe_d_name);

            if !same_idx || moe_g_lora.is_some() || moe_u_lora.is_some() {
                moe::moe_stage1_split_q8_0_soa_f32(
                    dev,
                    g_qs,
                    g_sc,
                    u_qs,
                    u_sc,
                    &scratch.q4_cur,
                    s1_top_idx,
                    &scratch.q4_moe_act,
                    &scratch.q4_moe_act_rot,
                    batch,
                    h,
                    d_ff,
                    k_used,
                    *gu_qstride,
                    *gu_sstride,
                );
                if let Some((ad, gp)) = moe_g_lora {
                    gp.apply_moe_topk(
                        dev,
                        &scratch.q4_cur,
                        &scratch.q4_moe_top_idx,
                        &scratch.q4_moe_top_w,
                        &scratch.q4_moe_act,
                        batch,
                        k_used,
                        ad.user_scale,
                        false,
                        false,
                    );
                }
                if let Some((ad, up)) = moe_u_lora {
                    up.apply_moe_topk(
                        dev,
                        &scratch.q4_cur,
                        &scratch.q4_moe_top_idx,
                        &scratch.q4_moe_top_w,
                        &scratch.q4_moe_act_rot,
                        batch,
                        k_used,
                        ad.user_scale,
                        false,
                        false,
                    );
                }
                activation::fused_swiglu(
                    dev,
                    &scratch.q4_moe_act,
                    &scratch.q4_moe_act_rot,
                    &scratch.q4_moe_act,
                    batch * k_used * d_ff,
                );
                moe::moe_stage2_q8_0_soa_f32(
                    dev,
                    d_qs,
                    d_sc,
                    &scratch.q4_moe_act,
                    s2_top_idx,
                    &scratch.q4_moe_top_w,
                    &scratch.q4_block_out,
                    batch,
                    h,
                    d_ff,
                    k_used,
                    *dn_qstride,
                    *dn_sstride,
                );
                if let Some((ad, dp)) = moe_d_lora {
                    dp.apply_moe_topk(
                        dev,
                        &scratch.q4_moe_act,
                        &scratch.q4_moe_top_idx,
                        &scratch.q4_moe_top_w,
                        &scratch.q4_block_out,
                        batch,
                        k_used,
                        ad.user_scale,
                        true,
                        true,
                    );
                }
                if let Some((sh_out, sh_gate)) = shared_opt {
                    moe::add_sigmoid_gated_inplace(
                        dev,
                        &scratch.q4_block_out,
                        sh_out,
                        sh_gate,
                        batch,
                        h,
                    );
                }
            } else {
                if !cur_already_q8_1
                    || (batch > 1 && batch <= dev.profile.dense_gemv_max_batch.min(8))
                {
                    gemv::quantize_f32_to_q8_1(
                        dev,
                        &scratch.q4_cur,
                        &scratch.x_q8_qs,
                        &scratch.x_q8_scales,
                        batch,
                        h,
                    );
                }
                if batch == 1 || (batch <= 16 && (eff_n_exp > 512 || moe_d_lora.is_some())) {
                    moe::moe_forward_q8_0_direct(
                        dev,
                        g_qs,
                        g_sc,
                        u_qs,
                        u_sc,
                        d_qs,
                        d_sc,
                        &scratch.x_q8_qs,
                        &scratch.x_q8_scales,
                        s1_top_idx,
                        &scratch.q4_moe_top_w,
                        &scratch.q4_moe_act_qs,
                        &scratch.q4_moe_act_sc,
                        shared_opt,
                        &scratch.q4_block_out,
                        batch,
                        h,
                        d_ff,
                        k_used,
                        *gu_qstride,
                        *gu_sstride,
                        *dn_qstride,
                        *dn_sstride,
                    );
                    if let Some((ad, dp)) = moe_d_lora {
                        lora::dequantize_q8_1_slots_to_f32(
                            dev,
                            &scratch.q4_moe_act_qs,
                            &scratch.q4_moe_act_sc,
                            &scratch.q4_moe_act,
                            None,
                            batch * k_used,
                            d_ff,
                        );
                        dp.apply_moe_topk(
                            dev,
                            &scratch.q4_moe_act,
                            &scratch.q4_moe_top_idx,
                            &scratch.q4_moe_top_w,
                            &scratch.q4_block_out,
                            batch,
                            k_used,
                            ad.user_scale,
                            true,
                            true,
                        );
                    }
                } else if batch <= 16 {
                    moe::moe_forward_q8_0_grouped_no_wmma(
                        dev,
                        g_qs,
                        g_sc,
                        u_qs,
                        u_sc,
                        d_qs,
                        d_sc,
                        &scratch.x_q8_qs,
                        &scratch.x_q8_scales,
                        s1_top_idx,
                        &scratch.q4_moe_top_w,
                        &scratch.q4_moe_expert_offsets,
                        &scratch.q4_moe_sorted_tok,
                        &scratch.q4_moe_sorted_w,
                        &scratch.q4_moe_slot_to_sorted,
                        &scratch.q4_moe_grouped_x_qs,
                        &scratch.q4_moe_grouped_x_sc,
                        &scratch.q4_moe_act_qs,
                        &scratch.q4_moe_act_sc,
                        &scratch.q4_moe_grouped_out,
                        shared_opt,
                        &scratch.q4_block_out,
                        batch,
                        eff_n_exp,
                        h,
                        d_ff,
                        k_used,
                        *gu_qstride,
                        *gu_sstride,
                        *dn_qstride,
                        *dn_sstride,
                    );
                } else {
                    moe::moe_forward_q8_0_grouped(
                        dev,
                        g_qs,
                        g_sc,
                        u_qs,
                        u_sc,
                        d_qs,
                        d_sc,
                        &scratch.x_q8_qs,
                        &scratch.x_q8_scales,
                        s1_top_idx,
                        &scratch.q4_moe_top_w,
                        &scratch.q4_moe_expert_offsets,
                        &scratch.q4_moe_sorted_tok,
                        &scratch.q4_moe_sorted_w,
                        &scratch.q4_moe_slot_to_sorted,
                        &scratch.q4_moe_grouped_x_qs,
                        &scratch.q4_moe_grouped_x_sc,
                        &scratch.q4_moe_act_qs,
                        &scratch.q4_moe_act_sc,
                        &scratch.q4_moe_grouped_out,
                        shared_opt,
                        &scratch.q4_block_out,
                        batch,
                        eff_n_exp,
                        h,
                        d_ff,
                        k_used,
                        *gu_qstride,
                        *gu_sstride,
                        *dn_qstride,
                        *dn_sstride,
                    );
                    if let Some((ad, dp)) = moe_d_lora {
                        lora::dequantize_q8_1_slots_to_f32(
                            dev,
                            &scratch.q4_moe_act_qs,
                            &scratch.q4_moe_act_sc,
                            &scratch.q4_moe_act,
                            Some(&scratch.q4_moe_slot_to_sorted),
                            batch * k_used,
                            d_ff,
                        );
                        dp.apply_moe_topk(
                            dev,
                            &scratch.q4_moe_act,
                            &scratch.q4_moe_top_idx,
                            &scratch.q4_moe_top_w,
                            &scratch.q4_block_out,
                            batch,
                            k_used,
                            ad.user_scale,
                            true,
                            true,
                        );
                    }
                }
            }
        }
        (
            PackedMoeProj::F32 { buf: g_buf, .. },
            PackedMoeProj::F32 { buf: u_buf, .. },
            PackedMoeProj::F32 { buf: d_buf, .. },
        ) => {
            moe::moe_forward_f32_packed(
                dev,
                g_buf,
                u_buf,
                d_buf,
                &scratch.q4_cur,
                s1_top_idx,
                &scratch.q4_moe_top_w,
                &scratch.gate,
                shared_opt,
                &scratch.q4_block_out,
                batch,
                h,
                d_ff,
                k_used,
            );
        }
        _ => {
            let fused_shared_add;
            let b1_dp4a_ok = batch == 1
                && same_idx
                && dev.supports_native_dp4a
                && dev.supports_f16
                && dev.plane_size_min >= 16
                && h.is_multiple_of(32)
                && d_ff.is_multiple_of(32)
                && scratch.q4_cur.len.is_multiple_of(4)
                && scratch.mm_moe_tile_meta.len >= (h / 4).next_multiple_of(4)
                && scratch.q4_moe_grouped_out.len >= h / 32
                && scratch.x_q8_sums.len >= h / 32
                && scratch.q4_moe_act_qs.len >= (k_used * d_ff / 4).next_multiple_of(4)
                && scratch.q4_moe_act_sc.len >= k_used * d_ff / 32
                && scratch.moe_act_q8_sums.len >= k_used * d_ff / 32;
            let ensure_b1_fwht = |ready: bool| {
                if !ready {
                    quant::fwht_rows_block32_q8_1_blocksum(
                        dev,
                        &scratch.q4_cur,
                        &scratch.mm_moe_tile_meta,
                        &scratch.q4_moe_grouped_out,
                        &scratch.x_q8_sums,
                        h,
                    );
                }
            };
            if b1_dp4a_ok
                && let (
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
                ) = (&ffn.gate_exps, &ffn.up_exps, &ffn.down_exps)
                && g_hi.len.is_multiple_of(2)
                && g_lo.len.is_multiple_of(2)
                && u_hi.len.is_multiple_of(2)
                && u_lo.len.is_multiple_of(2)
                && d_hi.len.is_multiple_of(2)
                && d_lo.len.is_multiple_of(2)
            {
                ensure_b1_fwht(cur_fwht_q8_1_ready);
                if draft_mode
                    && scratch.q4_moe_act.len >= (k_used * d_ff / 4).next_multiple_of(4)
                    && scratch.q4_moe_act_rot.len >= k_used * d_ff / 32
                {
                    moe::moe_forward_uprog24_draft_q8_1(
                        dev,
                        g_hi,
                        g_sc,
                        u_hi,
                        u_sc,
                        d_hi,
                        d_sc,
                        &scratch.mm_moe_tile_meta,
                        &scratch.q4_moe_grouped_out,
                        s1_top_idx,
                        &scratch.q4_moe_top_w,
                        &scratch.q4_moe_act,
                        &scratch.q4_moe_act_rot,
                        shared_opt.map(|(s, _)| s),
                        shared_opt.map(|(_, g)| g),
                        &scratch.q4_block_out,
                        h,
                        d_ff,
                        k_used,
                        false,
                        1.0,
                        0.0,
                    );
                } else {
                    moe::moe_forward_uprog24_q8_1_blocksum(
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
                        &scratch.mm_moe_tile_meta,
                        &scratch.q4_moe_grouped_out,
                        &scratch.x_q8_sums,
                        s1_top_idx,
                        &scratch.q4_moe_top_w,
                        &scratch.q4_moe_act_qs,
                        &scratch.q4_moe_act_sc,
                        &scratch.moe_act_q8_sums,
                        shared_opt.map(|(s, _)| s),
                        shared_opt.map(|(_, g)| g),
                        &scratch.q4_block_out,
                        1,
                        h,
                        d_ff,
                        k_used,
                        1.0,
                        0.0,
                        0,
                    );
                }
                fused_shared_add = true;
            } else {
                let b1_dp4a_mixed_will_handle = b1_dp4a_ok
                    && dev.has_fixed_plane_dim(32)
                    && scratch.q4_moe_act_rot.len >= k_used * d_ff
                    && matches!(
                        (gate_exps, up_exps, down_exps),
                        (
                            PackedMoeProj::UProg24 { .. },
                            PackedMoeProj::UProg24 { .. },
                            PackedMoeProj::U3Sliced { .. } | PackedMoeProj::U2I8 { .. }
                        )
                    );
                let needs_x_rot = !b1_dp4a_mixed_will_handle
                    && (gate_exps.expects_fwht_input() || up_exps.expects_fwht_input());
                let x_rot_tmp;
                let x_rot = if needs_x_rot {
                    if cur_f32_fwht_ready && scratch.q4_hc_gate.len >= batch * h {
                        Some(&scratch.q4_hc_gate)
                    } else {
                        let buf = if scratch.partial_scratch.len >= batch * h {
                            &scratch.partial_scratch
                        } else {
                            x_rot_tmp = dev.empty_f32(batch * h);
                            &x_rot_tmp
                        };
                        quant::fwht_rows_block32(dev, &scratch.q4_cur, buf, batch * h);
                        Some(buf)
                    }
                } else {
                    None
                };
                let (handled, fast_fused) = uprog_fast::try_run_uprog_and_grouped_fast(
                    dev,
                    gate_exps,
                    up_exps,
                    down_exps,
                    s1_top_idx,
                    s2_top_idx,
                    x_rot,
                    same_idx,
                    b1_dp4a_ok,
                    cur_fwht_q8_1_ready,
                    eff_n_exp,
                    batch,
                    h,
                    d_ff,
                    k_used,
                    shared_opt,
                    scratch,
                    ensure_b1_fwht,
                );
                if handled {
                    fused_shared_add = fast_fused;
                } else {
                    fused_shared_add = stages::run_two_stage_moe(
                        dev, gate_exps, up_exps, down_exps, s1_top_idx, s2_top_idx, x_rot,
                        same_idx, batch, h, d_ff, k_used, shared_opt, scratch,
                    );
                }
            }
            if !fused_shared_add && let Some((sh_out, sh_gate)) = shared_opt {
                moe::add_sigmoid_gated_inplace(
                    dev,
                    &scratch.q4_block_out,
                    sh_out,
                    sh_gate,
                    batch,
                    h,
                );
            }
        }
    }
}
