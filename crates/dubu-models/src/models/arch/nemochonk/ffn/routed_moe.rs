use super::PackedMoeProj;
use crate::models::config::{ModelError, Result};
use crate::models::scratch::ExecutionScratch;
use dubu_kernels::kernels::{Device, GpuBuffer, moe, quant};

pub(in crate::models::arch::nemochonk) fn gpu_forward_nemochonk_routed_moe(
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
    let nemo_st_route = if act_kind == 4
        && dev.profile.backend_name == "rocm-hip"
        && matches!(up_exps, PackedMoeProj::U3Sliced { .. })
    {
        use crate::models::arch::{SupertileMoeProjFormat, select_packed_moe_supertile_route};
        let down_fmt = match down_exps {
            PackedMoeProj::UProg24 { .. } => SupertileMoeProjFormat::UProg24,
            PackedMoeProj::U3Sliced { .. } => SupertileMoeProjFormat::U3Sliced,
            _ => SupertileMoeProjFormat::Other,
        };
        select_packed_moe_supertile_route(
            moe::qwen4_supertile_level(),
            moe::moe_streamk_enabled(),
            batch,
            in_dim,
            d_ff,
            k_used,
            n_experts,
            moe::moe_wmma_min_batch().max(128),
            SupertileMoeProjFormat::Other,
            SupertileMoeProjFormat::U3Sliced,
            down_fmt,
            true,
        )
    } else {
        crate::models::arch::PackedMoeSupertileRoute::default()
    };
    #[cfg(all(feature = "hip", target_os = "linux"))]
    if nemo_st_route.use_supertile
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
