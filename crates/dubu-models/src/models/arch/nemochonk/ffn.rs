use super::*;

use super::{
    PackedMoeProj, add_inplace, linear_blocksum, linear_normed_group, tp_allreduce_f32_inplace,
};
use crate::models::config::{ModelConfig, ModelError, Result};
use crate::models::dist::DistContext;
use crate::models::lora::{LoraRuntimeContext, apply_lora_2d, has_lora_target};
use crate::models::scope::ScopedRunControl;
use crate::models::scratch::ExecutionScratch;
use dubu_kernels::kernels::{Device, GpuBuffer, activation, moe, norm, quant};

pub(super) fn gpu_forward_nemochonk_routed_moe(
    dev: &Device,
    up_exps: &PackedMoeProj,
    down_exps: &PackedMoeProj,
    inp: &GpuBuffer,
    top_idx: &GpuBuffer,
    top_w: &GpuBuffer,
    out_buf: &GpuBuffer,
    batch: usize,
    in_dim: usize,
    d_ff: usize,
    n_experts: usize,
    k_used: usize,
    limit: f32,
    scratch: &mut ExecutionScratch,
) -> Result<()> {
    let act_kind = 4u32;
    let total_slots = batch * k_used;
    if scratch.q4_moe_act.len < total_slots * d_ff {
        scratch.q4_moe_act = dev.empty_f32((total_slots * d_ff).next_power_of_two());
    }
    if (up_exps.expects_fwht_input() || down_exps.expects_fwht_input())
        && scratch.mm_normed_fwht.len < batch * in_dim
    {
        scratch.mm_normed_fwht = dev.empty_f32((batch * in_dim).next_power_of_two());
    }
    if down_exps.expects_fwht_input() && scratch.q4_moe_act_rot.len < total_slots * d_ff {
        scratch.q4_moe_act_rot = dev.empty_f32((total_slots * d_ff).next_power_of_two());
    }

    if batch == 1
        && crate::models::arch::packed_moe_supports_b1_blocksum(dev, up_exps, up_exps, down_exps)
        && up_exps.expects_fwht_input()
        && down_exps.expects_fwht_input()
        && in_dim.is_multiple_of(32)
        && d_ff.is_multiple_of(32)
    {
        scratch.ensure_x_q8_1(dev, 1, in_dim);
        let act_qs_len = (k_used * d_ff / 4).next_multiple_of(4);
        let act_sc_len = k_used * d_ff / 32;
        if scratch.q4_moe_act_qs.len < act_qs_len {
            scratch.q4_moe_act_qs = dev.empty_u32(act_qs_len.next_power_of_two());
        }
        if scratch.q4_moe_act_sc.len < act_sc_len {
            scratch.q4_moe_act_sc = dev.empty_f32(act_sc_len.next_power_of_two());
        }
        if scratch.moe_act_q8_sums.len < act_sc_len {
            scratch.moe_act_q8_sums = dev.empty_u32(act_sc_len.next_power_of_two());
        }
        if scratch.mm_moe_tile_meta.len < (k_used * d_ff / 4).next_multiple_of(4) {
            scratch.mm_moe_tile_meta = dev.empty_u32((k_used * d_ff / 4).next_multiple_of(4));
        }
        quant::fwht_rows_block32_q8_1_blocksum(
            dev,
            inp,
            &scratch.x_q8_qs,
            &scratch.x_q8_scales,
            &scratch.x_q8_sums,
            in_dim,
        );
        if crate::models::arch::try_moe_forward_b1_blocksum(
            dev,
            up_exps,
            up_exps,
            down_exps,
            &scratch.x_q8_qs,
            &scratch.x_q8_scales,
            &scratch.x_q8_sums,
            top_idx,
            top_w,
            None,
            None,
            out_buf,
            scratch,
            in_dim,
            d_ff,
            k_used,
            0.0,
            limit,
            act_kind,
        ) {
            return Ok(());
        }
    }

    if batch == 1
        && dev.has_fixed_plane_dim(32)
        && dev.supports_native_dp4a
        && dev.supports_f16
        && in_dim.is_multiple_of(32)
        && d_ff.is_multiple_of(32)
        && inp.len.is_multiple_of(4)
        && let PackedMoeProj::UProg24 {
            plane_hi: d_hi,
            plane_lo: d_lo,
            scales: d_sc,
            ..
        } = down_exps
        && d_hi.len.is_multiple_of(2)
        && d_lo.len.is_multiple_of(2)
        && matches!(
            up_exps,
            PackedMoeProj::U3Sliced { .. } | PackedMoeProj::U2I8 { .. }
        )
    {
        let act_qs_len = (k_used * d_ff / 4).next_multiple_of(4);
        let act_sc_len = k_used * d_ff / 32;
        if scratch.q4_moe_act_qs.len < act_qs_len {
            scratch.q4_moe_act_qs = dev.empty_u32(act_qs_len.next_power_of_two());
        }
        if scratch.q4_moe_act_sc.len < act_sc_len {
            scratch.q4_moe_act_sc = dev.empty_f32(act_sc_len.next_power_of_two());
        }
        if scratch.moe_act_q8_sums.len < act_sc_len {
            scratch.moe_act_q8_sums = dev.empty_u32(act_sc_len.next_power_of_two());
        }
        let use_hiprtc_s1 = dev.profile.backend_name == "rocm-hip"
            && scratch.x_q8_sums.len >= in_dim / 32
            && matches!(
                up_exps,
                PackedMoeProj::U3Sliced { .. } | PackedMoeProj::U2I8 { .. }
            );
        if use_hiprtc_s1 {
            scratch.ensure_x_q8_1(dev, 1, in_dim);
            quant::fwht_rows_block32_q8_1_blocksum(
                dev,
                inp,
                &scratch.x_q8_qs,
                &scratch.x_q8_scales,
                &scratch.x_q8_sums,
                in_dim,
            );
            let launched = match up_exps {
                PackedMoeProj::U3Sliced {
                    plane_b2: u_b2,
                    plane_b1: u_b1,
                    scales: u_sc,
                    ..
                } => {
                    moe::moe_stage1_u3_sliced_dp4a_q8_1_blocksum(
                        dev,
                        u_b2,
                        u_b1,
                        u_sc,
                        u_b2,
                        u_b1,
                        u_sc,
                        &scratch.x_q8_qs,
                        &scratch.x_q8_scales,
                        &scratch.x_q8_sums,
                        top_idx,
                        &scratch.q4_moe_act_qs,
                        &scratch.q4_moe_act_sc,
                        &scratch.moe_act_q8_sums,
                        1,
                        in_dim,
                        d_ff,
                        k_used,
                        0.0,
                        limit,
                        act_kind,
                    );
                    true
                }
                PackedMoeProj::U2I8 {
                    plane_b2: u_b2,
                    scales: u_sc,
                    ..
                } => {
                    moe::moe_stage1_u2_i8_dp4a_q8_1_blocksum(
                        dev,
                        u_b2,
                        u_sc,
                        u_b2,
                        u_sc,
                        &scratch.x_q8_qs,
                        &scratch.x_q8_scales,
                        &scratch.x_q8_sums,
                        top_idx,
                        &scratch.q4_moe_act_qs,
                        &scratch.q4_moe_act_sc,
                        &scratch.moe_act_q8_sums,
                        1,
                        in_dim,
                        d_ff,
                        k_used,
                        0.0,
                        limit,
                        act_kind,
                    );
                    true
                }
                _ => false,
            };
            if launched {
                moe::moe_stage2_uprog24_q8_1_blocksum(
                    dev,
                    d_hi,
                    d_lo,
                    d_sc,
                    &scratch.q4_moe_act_qs,
                    &scratch.q4_moe_act_sc,
                    &scratch.moe_act_q8_sums,
                    top_idx,
                    top_w,
                    None,
                    None,
                    out_buf,
                    1,
                    in_dim,
                    d_ff,
                    k_used,
                );
                return Ok(());
            }
        }
        quant::fwht_rows_block32(dev, inp, &scratch.mm_normed_fwht, in_dim);
        match up_exps {
            PackedMoeProj::U3Sliced {
                plane_b2: u_b2,
                plane_b1: u_b1,
                scales: u_sc,
                ..
            } => {
                moe::moe_stage1_u3_sliced_act_q8_1_blocksum(
                    dev,
                    u_b2,
                    u_b1,
                    u_sc,
                    u_b2,
                    u_b1,
                    u_sc,
                    &scratch.mm_normed_fwht,
                    top_idx,
                    &scratch.q4_moe_act_qs,
                    &scratch.q4_moe_act_sc,
                    &scratch.moe_act_q8_sums,
                    1,
                    in_dim,
                    d_ff,
                    k_used,
                    0.0,
                    limit,
                    act_kind,
                );
            }
            PackedMoeProj::U2I8 {
                plane_b2: u_b2,
                scales: u_sc,
                ..
            } => {
                moe::moe_stage1_u2_i8_act_q8_1_blocksum(
                    dev,
                    u_b2,
                    u_sc,
                    u_b2,
                    u_sc,
                    &scratch.mm_normed_fwht,
                    top_idx,
                    &scratch.q4_moe_act_qs,
                    &scratch.q4_moe_act_sc,
                    &scratch.moe_act_q8_sums,
                    1,
                    in_dim,
                    d_ff,
                    k_used,
                    0.0,
                    limit,
                    act_kind,
                );
            }
            _ => unreachable!(),
        }
        moe::moe_stage2_uprog24_q8_1_blocksum(
            dev,
            d_hi,
            d_lo,
            d_sc,
            &scratch.q4_moe_act_qs,
            &scratch.q4_moe_act_sc,
            &scratch.moe_act_q8_sums,
            top_idx,
            top_w,
            None,
            None,
            out_buf,
            1,
            in_dim,
            d_ff,
            k_used,
        );
        return Ok(());
    }

    if let (
        PackedMoeProj::GgmlRaw {
            raw_u32: up_raw,
            dtype: up_dt,
            ..
        },
        PackedMoeProj::GgmlRaw {
            raw_u32: dn_raw,
            dtype: dn_dt,
            ..
        },
    ) = (up_exps, down_exps)
    {
        if batch >= 8 {
            let max_tiles = (total_slots / 16 + n_experts.max(1))
                .min(total_slots)
                .max(1);
            scratch.ensure_mm_moe_tile_meta(dev, max_tiles * 34);
            scratch.ensure_mm_moe_slot_out(dev, total_slots * in_dim);
            if moe::moe_forward_ggml_raw_grouped_wmma(
                dev,
                up_raw,
                *up_dt,
                up_raw,
                *up_dt,
                dn_raw,
                *dn_dt,
                inp,
                top_idx,
                top_w,
                &scratch.q4_moe_act,
                Some(&scratch.mm_moe_slot_out),
                Some((&scratch.mm_moe_tile_meta, &scratch.mm_moe_tile_count)),
                out_buf,
                batch,
                n_experts,
                in_dim,
                d_ff,
                k_used,
                0.0,
                limit,
                act_kind,
            ) {
                return Ok(());
            }
            scratch.ensure_hy4_moe_grouped(dev, batch, n_experts, k_used, d_ff, in_dim);
            moe::moe_forward_ggml_raw_ungated_relu_sqr_grouped(
                dev,
                up_raw,
                *up_dt,
                dn_raw,
                *dn_dt,
                inp,
                top_idx,
                top_w,
                &scratch.q4_moe_expert_offsets,
                &scratch.q4_moe_sorted_tok,
                &scratch.q4_moe_sorted_w,
                &scratch.q4_moe_slot_to_sorted,
                &scratch.hy4_moe_act,
                &scratch.q4_moe_grouped_out,
                out_buf,
                batch,
                n_experts,
                in_dim,
                d_ff,
                k_used,
                limit,
            );
            return Ok(());
        }
        if moe::moe_ggml_raw_dp4a_eligible(dev, batch, in_dim, d_ff, *up_dt, *up_dt, *dn_dt)
            && inp.len.is_multiple_of(4)
            && scratch.q4_moe_act.len.is_multiple_of(4)
        {
            scratch.ensure_x_q8_1(dev, batch, in_dim);
            let act_qs_len = (total_slots * d_ff / 4).next_multiple_of(4);
            let act_sc_len = total_slots * d_ff / 32;
            if scratch.q4_moe_act_qs.len < act_qs_len {
                scratch.q4_moe_act_qs = dev.empty_u32(act_qs_len.next_power_of_two());
            }
            if scratch.q4_moe_act_sc.len < act_sc_len {
                scratch.q4_moe_act_sc = dev.empty_f32(act_sc_len.next_power_of_two());
            }
            if scratch.moe_act_q8_sums.len < act_sc_len {
                scratch.moe_act_q8_sums = dev.empty_u32(act_sc_len.next_power_of_two());
            }
            scratch.ensure_mm_moe_slot_out(dev, total_slots * in_dim);
            moe::quantize_f32_to_q8_1_sums(
                dev,
                inp,
                &scratch.x_q8_qs,
                &scratch.x_q8_scales,
                &scratch.x_q8_sums,
                batch * in_dim,
            );
            moe::moe_stage1_ggml_raw_dp4a(
                dev,
                up_raw,
                *up_dt,
                up_raw,
                *up_dt,
                &scratch.x_q8_qs,
                &scratch.x_q8_scales,
                &scratch.x_q8_sums,
                top_idx,
                &scratch.q4_moe_act,
                batch,
                in_dim,
                d_ff,
                k_used,
                limit,
                1,
            );
            moe::quantize_f32_to_q8_1_sums(
                dev,
                &scratch.q4_moe_act,
                &scratch.q4_moe_act_qs,
                &scratch.q4_moe_act_sc,
                &scratch.moe_act_q8_sums,
                total_slots * d_ff,
            );
            moe::moe_stage2_ggml_raw_dp4a(
                dev,
                dn_raw,
                *dn_dt,
                &scratch.q4_moe_act_qs,
                &scratch.q4_moe_act_sc,
                &scratch.moe_act_q8_sums,
                top_idx,
                top_w,
                &scratch.mm_moe_slot_out,
                out_buf,
                batch,
                in_dim,
                d_ff,
                k_used,
            );
            return Ok(());
        }
        moe::moe_stage1_ggml_raw_ungated_relu_sqr(
            dev,
            up_raw,
            *up_dt,
            inp,
            top_idx,
            &scratch.q4_moe_act,
            batch,
            in_dim,
            d_ff,
            k_used,
            limit,
        );
        scratch.ensure_mm_moe_slot_out(dev, total_slots * in_dim);
        moe::moe_stage2_ggml_raw_with_scratch(
            dev,
            dn_raw,
            *dn_dt,
            &scratch.q4_moe_act,
            top_idx,
            top_w,
            out_buf,
            Some(&scratch.mm_moe_slot_out),
            batch,
            in_dim,
            d_ff,
            k_used,
        );
        return Ok(());
    }

    if let (PackedMoeProj::F32 { buf: u_f32, .. }, PackedMoeProj::F32 { buf: d_f32, .. }) =
        (up_exps, down_exps)
    {
        moe::moe_forward_f32_packed_act(
            dev,
            u_f32,
            u_f32,
            d_f32,
            inp,
            top_idx,
            top_w,
            &scratch.q4_moe_act,
            None,
            out_buf,
            batch,
            in_dim,
            d_ff,
            k_used,
            0.0,
            limit,
            act_kind,
        );
        return Ok(());
    }

    if up_exps.expects_fwht_input() {
        quant::fwht_rows_block32(dev, inp, &scratch.mm_normed_fwht, batch * in_dim);
    }

    if batch >= 2 {
        scratch.ensure_mm_moe_slot_out(dev, total_slots * in_dim);
    }
    let max_tiles = (total_slots / 16 + 512).min(total_slots).max(1);
    if batch >= 2 {
        scratch.ensure_mm_moe_tile_meta(dev, max_tiles * 34);
    }
    #[cfg(all(feature = "hip", target_os = "linux"))]
    if batch >= moe::moe_wmma_min_batch()
        && act_kind == 4
        && batch >= 128
        && dev.profile.backend_name == "rocm-hip"
        && let PackedMoeProj::U3Sliced {
            plane_b2: u_b2,
            plane_b1: u_b1,
            scales: u_sc,
            ..
        } = up_exps
        && let Some((dn_a, dn_b, dn_sc, dn_is_u3)) = match down_exps {
            PackedMoeProj::UProg24 {
                plane_hi,
                plane_lo,
                scales,
                ..
            } => Some((plane_hi, plane_lo, scales, false)),
            PackedMoeProj::U3Sliced {
                plane_b2,
                plane_b1,
                scales,
                ..
            } => Some((plane_b2, plane_b1, scales, true)),
            _ => None,
        }
    {
        let max_super = (512 + total_slots / 32).min(total_slots).max(1);
        let need_super = max_super * 68;
        if scratch.mm_moe_super_meta.len < need_super {
            scratch.mm_moe_super_meta = dev.empty_u32(need_super);
        }
        if scratch.mm_moe_super_count.len < 1 {
            scratch.mm_moe_super_count = dev.empty_u32(1);
        }
        scratch.ensure_x_q8_1(dev, batch, in_dim);
        let act_blocks = total_slots * (d_ff / 32);
        if scratch.q4_moe_act_qs.len < act_blocks * 8 {
            scratch.q4_moe_act_qs = dev.empty_u32((act_blocks * 8).next_multiple_of(4));
        }
        if scratch.q4_moe_act_sc.len < act_blocks {
            scratch.q4_moe_act_sc = dev.empty_f32(act_blocks);
        }
        if moe::nemochonk_dq3_dq4_moe_forward_supertile(
            dev,
            u_b2,
            u_b1,
            u_sc,
            dn_a,
            dn_b,
            dn_sc,
            dn_is_u3,
            &scratch.mm_normed_fwht,
            top_idx,
            top_w,
            Some(&scratch.mm_moe_slot_out),
            Some((&scratch.x_q8_qs, &scratch.x_q8_scales)),
            Some((&scratch.q4_moe_act_qs, &scratch.q4_moe_act_sc)),
            &scratch.mm_moe_super_meta,
            &scratch.mm_moe_super_count,
            &scratch.mm_moe_tile_meta,
            &scratch.mm_moe_tile_count,
            out_buf,
            batch,
            in_dim,
            d_ff,
            k_used,
            limit,
        ) {
            return Ok(());
        }
    }
    let tiles_opt = if scratch.mm_moe_tile_meta.len >= max_tiles * 34 {
        Some((&scratch.mm_moe_tile_meta, &scratch.mm_moe_tile_count))
    } else {
        None
    };
    if batch >= moe::moe_wmma_min_batch() {
        let slot_opt = Some(&scratch.mm_moe_slot_out);
        match (up_exps, down_exps) {
            (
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
            ) if moe::moe_forward_u3_sliced_grouped_wmma(
                dev,
                u_b2,
                u_b1,
                u_sc,
                u_b2,
                u_b1,
                u_sc,
                d_b2,
                d_b1,
                d_sc,
                &scratch.mm_normed_fwht,
                top_idx,
                top_w,
                &scratch.q4_moe_act_rot,
                None,
                slot_opt,
                tiles_opt,
                out_buf,
                batch,
                in_dim,
                d_ff,
                k_used,
                0.0,
                limit,
                act_kind,
            ) =>
            {
                return Ok(());
            }
            (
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
            ) if moe::moe_forward_u2_i8_grouped_wmma(
                dev,
                u_b2,
                u_sc,
                u_b2,
                u_sc,
                d_b2,
                d_sc,
                &scratch.mm_normed_fwht,
                top_idx,
                top_w,
                &scratch.q4_moe_act_rot,
                None,
                slot_opt,
                tiles_opt,
                out_buf,
                batch,
                in_dim,
                d_ff,
                k_used,
                0.0,
                limit,
                act_kind,
            ) =>
            {
                return Ok(());
            }
            (
                PackedMoeProj::Q8_0SoA {
                    qs: u_qs,
                    scales: u_sc,
                    qs_row_stride_u32: gu_qs_str,
                    scales_per_row_u32: gu_sc_str,
                    ..
                },
                PackedMoeProj::Q8_0SoA {
                    qs: d_qs,
                    scales: d_sc,
                    qs_row_stride_u32: dn_qs_str,
                    scales_per_row_u32: dn_sc_str,
                    ..
                },
            ) if moe::moe_forward_q8_0_soa_grouped_wmma(
                dev,
                u_qs,
                u_sc,
                u_qs,
                u_sc,
                d_qs,
                d_sc,
                inp,
                top_idx,
                top_w,
                &scratch.q4_moe_act,
                None,
                slot_opt,
                tiles_opt,
                out_buf,
                batch,
                in_dim,
                d_ff,
                k_used,
                *gu_qs_str,
                *gu_sc_str,
                *dn_qs_str,
                *dn_sc_str,
                0.0,
                limit,
                act_kind,
            ) =>
            {
                return Ok(());
            }
            _ => {}
        }
    }

    let is_tile16_proj = |p: &PackedMoeProj| {
        matches!(
            p,
            PackedMoeProj::UProg24 { .. }
                | PackedMoeProj::U3Sliced { .. }
                | PackedMoeProj::U2I8 { .. }
                | PackedMoeProj::Q8_0SoA { .. }
        )
    };
    let can_share_tile16 = batch >= moe::moe_wmma_min_batch()
        && dev.profile.plane_dim == 32
        && tiles_opt.is_some()
        && is_tile16_proj(up_exps)
        && is_tile16_proj(down_exps);
    if can_share_tile16 && let Some((tm, tc)) = tiles_opt {
        moe::moe_build_tiles16_gpu(dev, top_idx, tm, tc, total_slots, k_used);
    }

    let mut stage1_fused_fwht = false;
    match up_exps {
        PackedMoeProj::Q8_0SoA {
            qs,
            scales,
            qs_row_stride_u32,
            scales_per_row_u32,
            ..
        } => {
            if !moe::moe_stage1_q8_0_soa_grouped_wmma(
                dev,
                qs,
                scales,
                qs,
                scales,
                inp,
                top_idx,
                tiles_opt,
                can_share_tile16,
                if down_exps.expects_fwht_input() {
                    &scratch.q4_moe_act_rot
                } else {
                    &scratch.q4_moe_act
                },
                batch,
                in_dim,
                d_ff,
                k_used,
                *qs_row_stride_u32,
                *scales_per_row_u32,
                0.0,
                limit,
                act_kind,
                down_exps.expects_fwht_input(),
            ) {
                moe::moe_stage1_q8_0_soa_f32_act(
                    dev,
                    qs,
                    scales,
                    qs,
                    scales,
                    inp,
                    top_idx,
                    &scratch.q4_moe_act,
                    batch,
                    in_dim,
                    d_ff,
                    k_used,
                    *qs_row_stride_u32,
                    *scales_per_row_u32,
                    0.0,
                    limit,
                    act_kind,
                );
            } else if down_exps.expects_fwht_input() {
                stage1_fused_fwht = true;
            }
        }
        PackedMoeProj::UProg24 {
            plane_hi,
            plane_lo,
            scales,
            ..
        } => {
            if can_share_tile16 {
                let fuse_fwht = down_exps.expects_fwht_input();
                moe::moe_stage1_uprog24_with_tiles(
                    dev,
                    plane_hi,
                    plane_lo,
                    scales,
                    plane_hi,
                    plane_lo,
                    scales,
                    &scratch.mm_normed_fwht,
                    top_idx,
                    tiles_opt,
                    true,
                    if fuse_fwht {
                        &scratch.q4_moe_act_rot
                    } else {
                        &scratch.q4_moe_act
                    },
                    batch,
                    in_dim,
                    d_ff,
                    k_used,
                    act_kind,
                    0.0,
                    limit,
                    false,
                    fuse_fwht,
                );
                stage1_fused_fwht = fuse_fwht;
            } else {
                moe::moe_stage1_uprog24_act(
                    dev,
                    plane_hi,
                    plane_lo,
                    scales,
                    plane_hi,
                    plane_lo,
                    scales,
                    &scratch.mm_normed_fwht,
                    top_idx,
                    tiles_opt,
                    &scratch.q4_moe_act,
                    if down_exps.expects_fwht_input() {
                        Some(&scratch.q4_moe_act_rot)
                    } else {
                        None
                    },
                    batch,
                    in_dim,
                    d_ff,
                    k_used,
                    0.0,
                    limit,
                    act_kind,
                    false,
                );
            }
        }
        PackedMoeProj::U3Sliced {
            plane_b2,
            plane_b1,
            scales,
            ..
        } => {
            let fuse_rot = down_exps.expects_fwht_input();
            let did_wmma = moe::moe_stage1_u3_sliced_grouped_wmma(
                dev,
                plane_b2,
                plane_b1,
                scales,
                plane_b2,
                plane_b1,
                scales,
                &scratch.mm_normed_fwht,
                top_idx,
                tiles_opt,
                can_share_tile16,
                if fuse_rot {
                    &scratch.q4_moe_act_rot
                } else {
                    &scratch.q4_moe_act
                },
                batch,
                in_dim,
                d_ff,
                k_used,
                0.0,
                limit,
                act_kind,
                fuse_rot,
            );
            if !did_wmma {
                moe::moe_stage1_u3_sliced_act(
                    dev,
                    plane_b2,
                    plane_b1,
                    scales,
                    plane_b2,
                    plane_b1,
                    scales,
                    &scratch.mm_normed_fwht,
                    top_idx,
                    &scratch.q4_moe_act,
                    fuse_rot.then_some(&scratch.q4_moe_act_rot),
                    batch,
                    in_dim,
                    d_ff,
                    k_used,
                    0.0,
                    limit,
                    act_kind,
                );
            }
            stage1_fused_fwht = fuse_rot;
        }
        PackedMoeProj::U2I8 {
            plane_b2, scales, ..
        } => {
            let fuse_rot = down_exps.expects_fwht_input();
            let did_wmma = moe::moe_stage1_u2_i8_grouped_wmma(
                dev,
                plane_b2,
                scales,
                plane_b2,
                scales,
                &scratch.mm_normed_fwht,
                top_idx,
                tiles_opt,
                can_share_tile16,
                if fuse_rot {
                    &scratch.q4_moe_act_rot
                } else {
                    &scratch.q4_moe_act
                },
                batch,
                in_dim,
                d_ff,
                k_used,
                0.0,
                limit,
                act_kind,
                fuse_rot,
            );
            if !did_wmma {
                moe::moe_stage1_u2_i8_act(
                    dev,
                    plane_b2,
                    scales,
                    plane_b2,
                    scales,
                    &scratch.mm_normed_fwht,
                    top_idx,
                    &scratch.q4_moe_act,
                    fuse_rot.then_some(&scratch.q4_moe_act_rot),
                    batch,
                    in_dim,
                    d_ff,
                    k_used,
                    0.0,
                    limit,
                    act_kind,
                );
            }
            stage1_fused_fwht = fuse_rot;
        }
        other => {
            return Err(ModelError::Unsupported(format!(
                "NemoChonk MoE Stage 1 unsupported projection format: {:?}",
                other.n_experts()
            )));
        }
    }

    let stage2_needs_standalone_fwht = down_exps.expects_fwht_input()
        && !stage1_fused_fwht
        && !matches!(up_exps, PackedMoeProj::UProg24 { .. });
    if stage2_needs_standalone_fwht {
        quant::fwht_rows_block32(
            dev,
            &scratch.q4_moe_act,
            &scratch.q4_moe_act_rot,
            total_slots * d_ff,
        );
    }

    match down_exps {
        PackedMoeProj::Q8_0SoA {
            qs,
            scales,
            qs_row_stride_u32,
            scales_per_row_u32,
            ..
        } => {
            if !moe::moe_stage2_q8_0_soa_grouped_wmma(
                dev,
                qs,
                scales,
                &scratch.q4_moe_act,
                top_idx,
                top_w,
                None,
                Some(&scratch.mm_moe_slot_out),
                tiles_opt,
                can_share_tile16,
                out_buf,
                batch,
                in_dim,
                d_ff,
                k_used,
                *qs_row_stride_u32,
                *scales_per_row_u32,
            ) {
                moe::moe_stage2_q8_0_soa_f32(
                    dev,
                    qs,
                    scales,
                    &scratch.q4_moe_act,
                    top_idx,
                    top_w,
                    out_buf,
                    batch,
                    in_dim,
                    d_ff,
                    k_used,
                    *qs_row_stride_u32,
                    *scales_per_row_u32,
                );
            }
        }
        PackedMoeProj::UProg24 {
            plane_hi,
            plane_lo,
            scales,
            ..
        } => {
            if can_share_tile16 {
                moe::moe_stage2_uprog24_with_tiles(
                    dev,
                    plane_hi,
                    plane_lo,
                    scales,
                    &scratch.q4_moe_act_rot,
                    top_idx,
                    top_w,
                    None,
                    Some(&scratch.mm_moe_slot_out),
                    tiles_opt,
                    true,
                    out_buf,
                    batch,
                    in_dim,
                    d_ff,
                    k_used,
                    false,
                );
            } else {
                moe::moe_stage2_uprog24_ex(
                    dev,
                    plane_hi,
                    plane_lo,
                    scales,
                    &scratch.q4_moe_act_rot,
                    top_idx,
                    top_w,
                    None,
                    Some(&scratch.mm_moe_slot_out),
                    tiles_opt,
                    out_buf,
                    batch,
                    in_dim,
                    d_ff,
                    k_used,
                    false,
                );
            }
        }
        PackedMoeProj::U3Sliced {
            plane_b2,
            plane_b1,
            scales,
            ..
        } => {
            if !moe::moe_stage2_u3_sliced_grouped_wmma(
                dev,
                plane_b2,
                plane_b1,
                scales,
                &scratch.q4_moe_act_rot,
                top_idx,
                top_w,
                None,
                Some(&scratch.mm_moe_slot_out),
                tiles_opt,
                can_share_tile16,
                out_buf,
                batch,
                in_dim,
                d_ff,
                k_used,
            ) {
                if batch == 1 && k_used >= 8 && in_dim <= 2048 {
                    ExecutionScratch::ensure_gpu_f32(dev, &mut scratch.partial_scratch, 4 * in_dim);
                }
                moe::moe_stage2_u3_sliced_splitk(
                    dev,
                    plane_b2,
                    plane_b1,
                    scales,
                    &scratch.q4_moe_act_rot,
                    top_idx,
                    top_w,
                    None,
                    None,
                    &scratch.partial_scratch,
                    out_buf,
                    batch,
                    in_dim,
                    d_ff,
                    k_used,
                    0,
                );
            }
        }
        PackedMoeProj::U2I8 {
            plane_b2, scales, ..
        } => {
            if !moe::moe_stage2_u2_i8_grouped_wmma(
                dev,
                plane_b2,
                scales,
                &scratch.q4_moe_act_rot,
                top_idx,
                top_w,
                None,
                Some(&scratch.mm_moe_slot_out),
                tiles_opt,
                can_share_tile16,
                out_buf,
                batch,
                in_dim,
                d_ff,
                k_used,
            ) {
                if batch == 1 && k_used >= 8 && in_dim <= 2048 {
                    ExecutionScratch::ensure_gpu_f32(dev, &mut scratch.partial_scratch, 4 * in_dim);
                }
                moe::moe_stage2_u2_i8_splitk(
                    dev,
                    plane_b2,
                    scales,
                    &scratch.q4_moe_act_rot,
                    top_idx,
                    top_w,
                    None,
                    None,
                    &scratch.partial_scratch,
                    out_buf,
                    batch,
                    in_dim,
                    d_ff,
                    k_used,
                    0,
                );
            }
        }
        PackedMoeProj::GgmlRaw { raw_u32, dtype, .. } => {
            scratch.ensure_mm_moe_slot_out(dev, total_slots * in_dim);
            moe::moe_stage2_ggml_raw_with_scratch(
                dev,
                raw_u32,
                *dtype,
                &scratch.q4_moe_act,
                top_idx,
                top_w,
                out_buf,
                Some(&scratch.mm_moe_slot_out),
                batch,
                in_dim,
                d_ff,
                k_used,
            );
        }
        PackedMoeProj::F32 { buf, .. } => {
            // Fallback for mixed F32 down with non-F32 stage1
            let act_host = dev.read_f32(&scratch.q4_moe_act)?;
            let idx_host = dev.read_u32(top_idx)?;
            let w_host = dev.read_f32(top_w)?;
            let d_host = dev.read_f32(buf)?;
            let mut out_host = vec![0.0f32; batch * in_dim];
            for t in 0..batch {
                for s in 0..k_used {
                    let ex = idx_host[t * k_used + s] as usize;
                    let w = w_host[t * k_used + s];
                    let a = &act_host[(t * k_used + s) * d_ff..(t * k_used + s + 1) * d_ff];
                    for r in 0..in_dim {
                        let d_row = &d_host[(ex * in_dim + r) * d_ff..(ex * in_dim + r + 1) * d_ff];
                        let dot: f32 = a.iter().zip(d_row).map(|(x, y)| x * y).sum();
                        out_host[t * in_dim + r] += w * dot;
                    }
                }
            }
            dev.write_bytes(out_buf, bytemuck::cast_slice(&out_host));
        }
        _ => {
            return Err(ModelError::Unsupported(
                "unsupported Stage 2 MoE weight format in NemoChonk".into(),
            ));
        }
    }
    Ok(())
}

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

/// TP2 split-graph FFN execution for `batch == 1` decode: folds `attn wide_res_write_inplace`
/// and `ffn_norm` into Graph B1 (unless `attn_res_written` is already true from a fused RDMA
/// exchange+write) and splits graphs cleanly around the TP2 AllReduce boundaries.
#[allow(clippy::too_many_arguments)]
pub(super) fn gpu_forward_nemochonk_ffn_tp2_graphed(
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
