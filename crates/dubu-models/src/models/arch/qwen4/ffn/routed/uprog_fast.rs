use crate::models::arch::PackedMoeProj;
use crate::models::scratch::ExecutionScratch;
use dubu_kernels::kernels::{Device, GpuBuffer, moe};

#[allow(clippy::too_many_arguments)]
pub(super) fn try_run_uprog_and_grouped_fast(
    dev: &Device,
    gate_exps: &PackedMoeProj,
    up_exps: &PackedMoeProj,
    down_exps: &PackedMoeProj,
    s1_top_idx: &GpuBuffer,
    s2_top_idx: &GpuBuffer,
    x_rot: Option<&GpuBuffer>,
    same_idx: bool,
    b1_dp4a_ok: bool,
    cur_fwht_q8_1_ready: bool,
    eff_n_exp: usize,
    batch: usize,
    h: usize,
    d_ff: usize,
    k_used: usize,
    shared_opt: Option<(&GpuBuffer, &GpuBuffer)>,
    scratch: &ExecutionScratch,
    ensure_b1_fwht: impl Fn(bool),
) -> (bool, bool) {
    let mut fused_shared_add = false;
    if same_idx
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
        ) = (gate_exps, up_exps, down_exps)
    {
        #[cfg(all(feature = "hip", target_os = "linux"))]
        let handled_i8_st = {
            let use_i8_st = std::env::var("DUBU_QWEN4_MOE_SUPERTILE")
                .ok()
                .and_then(|s| s.trim().parse::<u8>().ok())
                .is_some_and(|v| v >= 4);
            let gu_sc_stride = d_ff.div_ceil(4) * (h / 32);
            let n_experts = g_sc.len / gu_sc_stride.max(1);
            let n_slots = batch * k_used;
            let max_super = (n_experts + n_slots / 32).min(n_slots).max(1);
            let max_legacy = (n_slots / 16 + n_experts.min(512)).min(n_slots).max(1);
            let x_blocks = batch * (h / 32);
            let act_blocks = n_slots * (d_ff / 32);
            use_i8_st
                && batch >= 128
                && dev.supports_cmma_f16_f32
                && dev.profile.plane_dim == 32
                && (1..=512).contains(&n_experts)
                && h.is_multiple_of(128)
                && d_ff.is_multiple_of(128)
                && scratch.mm_moe_super_meta.len >= max_super * 68
                && scratch.mm_moe_super_count.len >= 1
                && scratch.mm_moe_tile_meta.len >= max_legacy * 34
                && scratch.mm_moe_tile_count.len >= 1
                && scratch.q4_block_out.len >= batch * h
                && scratch.q4_moe_grouped_x_qs.len >= x_blocks * 8
                && scratch.q4_moe_grouped_x_sc.len >= x_blocks
                && scratch.q4_moe_act_qs.len >= act_blocks * 8
                && scratch.q4_moe_act_sc.len >= act_blocks
                && dubu_kernels::kernels::hiprtc::try_moe_supertile_build(
                    dev,
                    s1_top_idx,
                    &scratch.mm_moe_super_meta,
                    &scratch.mm_moe_super_count,
                    &scratch.mm_moe_tile_meta,
                    &scratch.mm_moe_tile_count,
                    n_slots,
                    k_used,
                    n_experts,
                )
                && dubu_kernels::kernels::hiprtc::try_quantize_f32_to_q8_1_w32(
                    dev,
                    x_rot.expect("uprog24 requires FWHT input"),
                    &scratch.q4_moe_grouped_x_qs,
                    &scratch.q4_moe_grouped_x_sc,
                    x_blocks,
                )
                && dubu_kernels::kernels::hiprtc::try_moe_supertile_stage1_uprog24_i8(
                    dev,
                    g_hi,
                    g_lo,
                    g_sc,
                    u_hi,
                    u_lo,
                    u_sc,
                    &scratch.q4_moe_grouped_x_qs,
                    &scratch.q4_moe_grouped_x_sc,
                    &scratch.mm_moe_super_meta,
                    &scratch.mm_moe_super_count,
                    &scratch.q4_moe_act_qs,
                    &scratch.q4_moe_act_sc,
                    d_ff,
                    h,
                    k_used,
                    d_ff / 64,
                    d_ff.div_ceil(4) * 4 * (h / 32) * 2,
                    gu_sc_stride,
                    max_super,
                )
                && {
                    dubu_kernels::kernels::sampling::zero_f32(
                        dev,
                        &scratch.q4_block_out,
                        batch * h,
                    );
                    dubu_kernels::kernels::hiprtc::try_moe_supertile_stage2_uprog24_i8(
                        dev,
                        d_hi,
                        d_lo,
                        d_sc,
                        &scratch.q4_moe_act_qs,
                        &scratch.q4_moe_act_sc,
                        &scratch.mm_moe_super_meta,
                        &scratch.mm_moe_super_count,
                        &scratch.q4_moe_top_w,
                        &scratch.q4_block_out,
                        h,
                        d_ff,
                        k_used,
                        h / 128,
                        h.div_ceil(4) * 4 * (d_ff / 32) * 2,
                        h.div_ceil(4) * (d_ff / 32),
                        max_super,
                        true,
                    )
                }
        };
        #[cfg(not(all(feature = "hip", target_os = "linux")))]
        let handled_i8_st = false;
        let handled = handled_i8_st
            || if crate::models::arch::select_packed_moe_supertile_route(
                moe::qwen4_supertile_level(),
                false,
                batch,
                h,
                d_ff,
                k_used,
                eff_n_exp,
                2,
                crate::models::arch::SupertileMoeProjFormat::UProg24,
                crate::models::arch::SupertileMoeProjFormat::UProg24,
                crate::models::arch::SupertileMoeProjFormat::UProg24,
                moe::moe_streamk_enabled(),
            )
            .use_supertile
            {
                moe::qwen4_dq4_moe_forward_supertile(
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
                    x_rot.expect("uprog24 requires FWHT input"),
                    s1_top_idx,
                    &scratch.q4_moe_top_w,
                    &scratch.q4_moe_act_rot,
                    Some(&scratch.q4_moe_grouped_out),
                    Some((&scratch.q4_moe_grouped_x_qs, &scratch.q4_moe_grouped_x_sc)),
                    Some((&scratch.q4_moe_act_qs, &scratch.q4_moe_act_sc)),
                    &scratch.mm_moe_super_meta,
                    &scratch.mm_moe_super_count,
                    &scratch.mm_moe_tile_meta,
                    &scratch.mm_moe_tile_count,
                    &scratch.q4_block_out,
                    batch,
                    h,
                    d_ff,
                    k_used,
                )
            } else {
                false
            };
        if !handled {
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
                x_rot.expect("uprog24 requires FWHT input"),
                s1_top_idx,
                &scratch.q4_moe_top_w,
                &scratch.q4_moe_act,
                &scratch.q4_moe_act_rot,
                None,
                Some(&scratch.q4_moe_grouped_out),
                Some((&scratch.mm_moe_tile_meta, &scratch.mm_moe_tile_count)),
                &scratch.q4_block_out,
                batch,
                h,
                d_ff,
                k_used,
                false,
                1.0,
                0.0,
                false,
            );
        }
    } else if same_idx
        && batch > 1
        && crate::models::arch::select_packed_moe_supertile_route(
            moe::qwen4_supertile_level(),
            false,
            batch,
            h,
            d_ff,
            k_used,
            eff_n_exp,
            2,
            crate::models::arch::SupertileMoeProjFormat::UProg24,
            crate::models::arch::SupertileMoeProjFormat::UProg24,
            crate::models::arch::SupertileMoeProjFormat::U3Sliced,
            moe::moe_streamk_enabled(),
        )
        .use_supertile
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
            PackedMoeProj::U3Sliced {
                plane_b2: d_b2,
                plane_b1: d_b1,
                scales: d_sc,
                ..
            },
        ) = (gate_exps, up_exps, down_exps)
        && ({
            #[cfg(all(feature = "hip", target_os = "linux"))]
            let handled_dq3_i8 = {
                let use_i8_st = std::env::var("DUBU_QWEN4_MOE_SUPERTILE")
                    .ok()
                    .and_then(|s| s.trim().parse::<u8>().ok())
                    .is_some_and(|v| v >= 4);
                let gu_sc_stride = d_ff.div_ceil(4) * (h / 32);
                let n_experts = g_sc.len / gu_sc_stride.max(1);
                let n_slots = batch * k_used;
                let max_super = (n_experts + n_slots / 32).min(n_slots).max(1);
                let max_legacy = (n_slots / 16 + n_experts.min(512)).min(n_slots).max(1);
                let x_blocks = batch * (h / 32);
                let act_blocks = n_slots * (d_ff / 32);
                let dn_sc_stride = h.div_ceil(4) * (d_ff / 32);
                use_i8_st
                    && batch >= 128
                    && dev.supports_cmma_f16_f32
                    && dev.profile.plane_dim == 32
                    && (1..=512).contains(&n_experts)
                    && h.is_multiple_of(128)
                    && d_ff.is_multiple_of(128)
                    && scratch.mm_moe_super_meta.len >= max_super * 68
                    && scratch.mm_moe_super_count.len >= 1
                    && scratch.mm_moe_tile_meta.len >= max_legacy * 34
                    && scratch.mm_moe_tile_count.len >= 1
                    && scratch.q4_block_out.len >= batch * h
                    && scratch.q4_moe_grouped_x_qs.len >= x_blocks * 8
                    && scratch.q4_moe_grouped_x_sc.len >= x_blocks
                    && scratch.q4_moe_act_qs.len >= act_blocks * 8
                    && scratch.q4_moe_act_sc.len >= act_blocks
                    && dubu_kernels::kernels::hiprtc::try_moe_supertile_build(
                        dev,
                        s1_top_idx,
                        &scratch.mm_moe_super_meta,
                        &scratch.mm_moe_super_count,
                        &scratch.mm_moe_tile_meta,
                        &scratch.mm_moe_tile_count,
                        n_slots,
                        k_used,
                        n_experts,
                    )
                    && dubu_kernels::kernels::hiprtc::try_quantize_f32_to_q8_1_w32(
                        dev,
                        x_rot.expect("uprog24 requires FWHT input"),
                        &scratch.q4_moe_grouped_x_qs,
                        &scratch.q4_moe_grouped_x_sc,
                        x_blocks,
                    )
                    && dubu_kernels::kernels::hiprtc::try_moe_supertile_stage1_uprog24_i8(
                        dev,
                        g_hi,
                        g_lo,
                        g_sc,
                        u_hi,
                        u_lo,
                        u_sc,
                        &scratch.q4_moe_grouped_x_qs,
                        &scratch.q4_moe_grouped_x_sc,
                        &scratch.mm_moe_super_meta,
                        &scratch.mm_moe_super_count,
                        &scratch.q4_moe_act_qs,
                        &scratch.q4_moe_act_sc,
                        d_ff,
                        h,
                        k_used,
                        d_ff / 64,
                        d_ff.div_ceil(4) * 4 * (h / 32) * 2,
                        gu_sc_stride,
                        max_super,
                    )
                    && {
                        dubu_kernels::kernels::sampling::zero_f32(
                            dev,
                            &scratch.q4_block_out,
                            batch * h,
                        );
                        dubu_kernels::kernels::hiprtc::try_moe_supertile_stage2_u3_i8(
                            dev,
                            d_b2,
                            d_b1,
                            d_sc,
                            &scratch.q4_moe_act_qs,
                            &scratch.q4_moe_act_sc,
                            &scratch.mm_moe_super_meta,
                            &scratch.mm_moe_super_count,
                            &scratch.q4_moe_top_w,
                            &scratch.q4_block_out,
                            h,
                            d_ff,
                            k_used,
                            h / 128,
                            dn_sc_stride * 8,
                            dn_sc_stride * 4,
                            dn_sc_stride,
                            max_super,
                            true,
                        )
                    }
            };
            #[cfg(not(all(feature = "hip", target_os = "linux")))]
            let handled_dq3_i8 = false;
            handled_dq3_i8
                || moe::qwen4_dq3_moe_forward_supertile(
                    dev,
                    g_hi,
                    g_lo,
                    g_sc,
                    u_hi,
                    u_lo,
                    u_sc,
                    d_b2,
                    d_b1,
                    d_sc,
                    x_rot.expect("uprog24 requires FWHT input"),
                    s1_top_idx,
                    &scratch.q4_moe_top_w,
                    &scratch.q4_moe_act_rot,
                    Some(&scratch.q4_moe_grouped_out),
                    Some((&scratch.q4_moe_grouped_x_qs, &scratch.q4_moe_grouped_x_sc)),
                    Some((&scratch.q4_moe_act_qs, &scratch.q4_moe_act_sc)),
                    &scratch.mm_moe_super_meta,
                    &scratch.mm_moe_super_count,
                    &scratch.mm_moe_tile_meta,
                    &scratch.mm_moe_tile_count,
                    &scratch.q4_block_out,
                    batch,
                    h,
                    d_ff,
                    k_used,
                )
        })
    {
    } else if b1_dp4a_ok
        && dev.has_fixed_plane_dim(32)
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
            PackedMoeProj::U3Sliced {
                plane_b2: d_b2,
                plane_b1: d_b1,
                scales: d_sc,
                ..
            },
        ) = (gate_exps, up_exps, down_exps)
        && g_hi.len.is_multiple_of(2)
        && g_lo.len.is_multiple_of(2)
        && u_hi.len.is_multiple_of(2)
        && u_lo.len.is_multiple_of(2)
        && scratch.q4_moe_act_rot.len >= k_used * d_ff
    {
        ensure_b1_fwht(cur_fwht_q8_1_ready);
        #[cfg(all(feature = "hip", target_os = "linux"))]
        let did_hiprtc_mix = std::env::var_os("DUBU_DEV_NO_HIPRTC_MOE").is_none()
            && d_b2.len.is_multiple_of(4)
            && d_b1.len.is_multiple_of(4)
            && dubu_kernels::kernels::hiprtc::try_moe_stage1_uprog24_sdot4(
                dev,
                g_hi,
                g_lo,
                g_sc,
                u_hi,
                u_lo,
                u_sc,
                &scratch.mm_moe_tile_meta,
                &scratch.q4_moe_grouped_out,
                &scratch.x_q8_sums,
                s1_top_idx,
                &scratch.q4_moe_act_qs,
                &scratch.q4_moe_act_sc,
                &scratch.moe_act_q8_sums,
                1,
                h,
                d_ff,
                k_used,
                d_ff.div_ceil(4) * 4 * (h / 32),
                d_ff.div_ceil(4) * (h / 32),
                1.0,
                0.0,
                0,
            );
        #[cfg(not(all(feature = "hip", target_os = "linux")))]
        let did_hiprtc_mix = false;
        if did_hiprtc_mix {
            moe::moe_stage2_u3_sliced_q8_1_blocksum(
                dev,
                d_b2,
                d_b1,
                d_sc,
                &scratch.q4_moe_act_qs,
                &scratch.q4_moe_act_sc,
                &scratch.moe_act_q8_sums,
                s2_top_idx,
                &scratch.q4_moe_top_w,
                shared_opt.map(|(s, _)| s),
                shared_opt.map(|(_, g)| g),
                &scratch.q4_block_out,
                1,
                h,
                d_ff,
                k_used,
            );
        } else {
            moe::moe_stage1_uprog24_q8_1_blocksum_f32_rot(
                dev,
                g_hi,
                g_lo,
                g_sc,
                u_hi,
                u_lo,
                u_sc,
                &scratch.mm_moe_tile_meta,
                &scratch.q4_moe_grouped_out,
                &scratch.x_q8_sums,
                s1_top_idx,
                &scratch.q4_moe_act_rot,
                1,
                h,
                d_ff,
                k_used,
                1.0,
                0.0,
                0,
            );
            moe::moe_stage2_u3_sliced_splitk(
                dev,
                d_b2,
                d_b1,
                d_sc,
                &scratch.q4_moe_act_rot,
                s2_top_idx,
                &scratch.q4_moe_top_w,
                shared_opt.map(|(s, _)| s),
                shared_opt.map(|(_, g)| g),
                &scratch.partial_scratch,
                &scratch.q4_block_out,
                1,
                h,
                d_ff,
                k_used,
                0,
            );
        }
        fused_shared_add = true;
    } else if b1_dp4a_ok
        && dev.has_fixed_plane_dim(32)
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
            PackedMoeProj::U2I8 {
                plane_b2: d_b2,
                scales: d_sc,
                ..
            },
        ) = (gate_exps, up_exps, down_exps)
        && g_hi.len.is_multiple_of(2)
        && g_lo.len.is_multiple_of(2)
        && u_hi.len.is_multiple_of(2)
        && u_lo.len.is_multiple_of(2)
        && scratch.q4_moe_act_rot.len >= k_used * d_ff
    {
        ensure_b1_fwht(cur_fwht_q8_1_ready);
        #[cfg(all(feature = "hip", target_os = "linux"))]
        let did_hiprtc_mix = std::env::var_os("DUBU_DEV_NO_HIPRTC_MOE").is_none()
            && d_b2.len.is_multiple_of(4)
            && dubu_kernels::kernels::hiprtc::try_moe_stage1_uprog24_sdot4(
                dev,
                g_hi,
                g_lo,
                g_sc,
                u_hi,
                u_lo,
                u_sc,
                &scratch.mm_moe_tile_meta,
                &scratch.q4_moe_grouped_out,
                &scratch.x_q8_sums,
                s1_top_idx,
                &scratch.q4_moe_act_qs,
                &scratch.q4_moe_act_sc,
                &scratch.moe_act_q8_sums,
                1,
                h,
                d_ff,
                k_used,
                d_ff.div_ceil(4) * 4 * (h / 32),
                d_ff.div_ceil(4) * (h / 32),
                1.0,
                0.0,
                0,
            );
        #[cfg(not(all(feature = "hip", target_os = "linux")))]
        let did_hiprtc_mix = false;
        if did_hiprtc_mix {
            moe::moe_stage2_u2_i8_q8_1_blocksum(
                dev,
                d_b2,
                d_sc,
                &scratch.q4_moe_act_qs,
                &scratch.q4_moe_act_sc,
                &scratch.moe_act_q8_sums,
                s2_top_idx,
                &scratch.q4_moe_top_w,
                shared_opt.map(|(s, _)| s),
                shared_opt.map(|(_, g)| g),
                &scratch.q4_block_out,
                1,
                h,
                d_ff,
                k_used,
            );
        } else {
            moe::moe_stage1_uprog24_q8_1_blocksum_f32_rot(
                dev,
                g_hi,
                g_lo,
                g_sc,
                u_hi,
                u_lo,
                u_sc,
                &scratch.mm_moe_tile_meta,
                &scratch.q4_moe_grouped_out,
                &scratch.x_q8_sums,
                s1_top_idx,
                &scratch.q4_moe_act_rot,
                1,
                h,
                d_ff,
                k_used,
                1.0,
                0.0,
                0,
            );
            moe::moe_stage2_u2_i8_splitk(
                dev,
                d_b2,
                d_sc,
                &scratch.q4_moe_act_rot,
                s2_top_idx,
                &scratch.q4_moe_top_w,
                shared_opt.map(|(s, _)| s),
                shared_opt.map(|(_, g)| g),
                &scratch.partial_scratch,
                &scratch.q4_block_out,
                1,
                h,
                d_ff,
                k_used,
                0,
            );
        }
        fused_shared_add = true;
    } else if same_idx
        && let (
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
        ) = (gate_exps, up_exps, down_exps)
        && moe::moe_forward_u3_sliced_grouped_wmma(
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
            x_rot.expect("u3_sliced requires FWHT input"),
            s1_top_idx,
            &scratch.q4_moe_top_w,
            &scratch.q4_moe_act_rot,
            None,
            Some(&scratch.q4_moe_grouped_out),
            Some((&scratch.mm_moe_tile_meta, &scratch.mm_moe_tile_count)),
            &scratch.q4_block_out,
            batch,
            h,
            d_ff,
            k_used,
            1.0,
            0.0,
            0,
        )
    {
    } else if same_idx
        && let (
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
        ) = (gate_exps, up_exps, down_exps)
        && moe::moe_forward_u2_i8_grouped_wmma(
            dev,
            g_b2,
            g_sc,
            u_b2,
            u_sc,
            d_b2,
            d_sc,
            x_rot.expect("u2_i8 requires FWHT input"),
            s1_top_idx,
            &scratch.q4_moe_top_w,
            &scratch.q4_moe_act_rot,
            None,
            Some(&scratch.q4_moe_grouped_out),
            Some((&scratch.mm_moe_tile_meta, &scratch.mm_moe_tile_count)),
            &scratch.q4_block_out,
            batch,
            h,
            d_ff,
            k_used,
            1.0,
            0.0,
            0,
        )
    {
    } else if same_idx
        && let (
            PackedMoeProj::Q8_0SoA {
                qs: g_qs,
                scales: g_sc,
                qs_row_stride_u32: gu_qs_str,
                scales_per_row_u32: gu_sc_str,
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
                qs_row_stride_u32: dn_qs_str,
                scales_per_row_u32: dn_sc_str,
                ..
            },
        ) = (gate_exps, up_exps, down_exps)
        && moe::moe_forward_q8_0_soa_grouped_wmma(
            dev,
            g_qs,
            g_sc,
            u_qs,
            u_sc,
            d_qs,
            d_sc,
            &scratch.q4_cur,
            s1_top_idx,
            &scratch.q4_moe_top_w,
            &scratch.q4_moe_act,
            None,
            Some(&scratch.q4_moe_grouped_out),
            Some((&scratch.mm_moe_tile_meta, &scratch.mm_moe_tile_count)),
            &scratch.q4_block_out,
            batch,
            h,
            d_ff,
            k_used,
            *gu_qs_str,
            *gu_sc_str,
            *dn_qs_str,
            *dn_sc_str,
            1.0,
            0.0,
            0,
        )
    {
    } else if same_idx
        && batch >= 8
        && eff_n_exp <= 512
        && let (
            PackedMoeProj::GgmlRaw {
                raw_u32: g_raw,
                dtype: g_dt,
                ..
            },
            PackedMoeProj::GgmlRaw {
                raw_u32: u_raw,
                dtype: u_dt,
                ..
            },
            PackedMoeProj::GgmlRaw {
                raw_u32: d_raw,
                dtype: d_dt,
                ..
            },
        ) = (gate_exps, up_exps, down_exps)
        && h.is_multiple_of(g_dt.block_size())
        && h.is_multiple_of(u_dt.block_size())
        && d_ff.is_multiple_of(d_dt.block_size())
        && scratch.q4_moe_expert_offsets.len > eff_n_exp
        && scratch.q4_moe_sorted_tok.len >= batch * k_used
        && scratch.q4_moe_sorted_w.len >= batch * k_used
        && scratch.q4_moe_slot_to_sorted.len >= batch * k_used
        && scratch.q4_moe_act.len >= batch * k_used * d_ff
        && scratch.q4_moe_grouped_out.len >= batch * k_used * h
    {
        let n_slots_cur = batch * k_used;
        let max_tiles_cur = (n_slots_cur / 16 + eff_n_exp.max(1))
            .min(n_slots_cur)
            .max(1);
        let tiles_opt_cur = if scratch.mm_moe_tile_meta.len >= max_tiles_cur * 34 {
            Some((&scratch.mm_moe_tile_meta, &scratch.mm_moe_tile_count))
        } else {
            None
        };
        let slot_opt_cur = if scratch.q4_moe_grouped_out.len >= n_slots_cur * h {
            Some(&scratch.q4_moe_grouped_out)
        } else {
            None
        };
        if moe::moe_forward_ggml_raw_grouped_wmma(
            dev,
            g_raw,
            *g_dt,
            u_raw,
            *u_dt,
            d_raw,
            *d_dt,
            &scratch.q4_cur,
            s1_top_idx,
            &scratch.q4_moe_top_w,
            &scratch.q4_moe_act,
            slot_opt_cur,
            tiles_opt_cur,
            &scratch.q4_block_out,
            batch,
            eff_n_exp,
            h,
            d_ff,
            k_used,
            0.0,
            0.0,
            0,
        ) {
            fused_shared_add = false;
        } else {
            moe::moe_forward_ggml_raw_grouped(
                dev,
                g_raw,
                *g_dt,
                u_raw,
                *u_dt,
                d_raw,
                *d_dt,
                &scratch.q4_cur,
                s1_top_idx,
                &scratch.q4_moe_top_w,
                &scratch.q4_moe_expert_offsets,
                &scratch.q4_moe_sorted_tok,
                &scratch.q4_moe_sorted_w,
                &scratch.q4_moe_slot_to_sorted,
                &scratch.q4_moe_act,
                &scratch.q4_moe_grouped_out,
                shared_opt,
                &scratch.q4_block_out,
                batch,
                eff_n_exp,
                h,
                d_ff,
                k_used,
            );
            fused_shared_add = shared_opt.is_some();
        }
    } else {
        return (false, fused_shared_add);
    }
    (true, fused_shared_add)
}
