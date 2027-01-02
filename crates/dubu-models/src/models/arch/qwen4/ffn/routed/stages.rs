use crate::models::arch::PackedMoeProj;
use crate::models::scratch::ExecutionScratch;
use dubu_kernels::kernels::{Device, GpuBuffer, moe, quant};

#[allow(clippy::too_many_arguments)]
pub(super) fn run_two_stage_moe(
    dev: &Device,
    gate_exps: &PackedMoeProj,
    up_exps: &PackedMoeProj,
    down_exps: &PackedMoeProj,
    s1_top_idx: &GpuBuffer,
    s2_top_idx: &GpuBuffer,
    x_rot: Option<&GpuBuffer>,
    same_idx: bool,
    batch: usize,
    h: usize,
    d_ff: usize,
    k_used: usize,
    shared_opt: Option<(&GpuBuffer, &GpuBuffer)>,
    scratch: &ExecutionScratch,
) -> bool {
    let mut fused_shared_add = false;
    let down_needs_fwht = down_exps.expects_fwht_input();
    let n_slots_cur = batch * k_used;
    let max_tiles_cur = (n_slots_cur / 16 + 512).min(n_slots_cur).max(1);
    let tiles_opt_cur = if same_idx && scratch.mm_moe_tile_meta.len >= max_tiles_cur * 34 {
        Some((&scratch.mm_moe_tile_meta, &scratch.mm_moe_tile_count))
    } else {
        None
    };
    let can_share_tiles = same_idx
        && batch >= moe::moe_wmma_min_batch()
        && dev.supports_cmma_f16_f32
        && dev.profile.plane_dim == 32
        && tiles_opt_cur.is_some();
    if can_share_tiles && let Some((tm, tc)) = tiles_opt_cur {
        moe::moe_build_tiles16_gpu(dev, s1_top_idx, tm, tc, n_slots_cur, k_used);
    }
    let mut s1_fused_fwht = false;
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
            if can_share_tiles {
                moe::moe_stage1_uprog24_with_tiles(
                    dev,
                    g_hi,
                    g_lo,
                    g_sc,
                    u_hi,
                    u_lo,
                    u_sc,
                    x_rot.expect("uprog24 requires FWHT input"),
                    s1_top_idx,
                    tiles_opt_cur,
                    true,
                    if down_needs_fwht {
                        &scratch.q4_moe_act_rot
                    } else {
                        &scratch.q4_moe_act
                    },
                    batch,
                    h,
                    d_ff,
                    k_used,
                    0,
                    1.0,
                    0.0,
                    false,
                    down_needs_fwht,
                );
                s1_fused_fwht = down_needs_fwht;
            } else {
                moe::moe_stage1_uprog24(
                    dev,
                    g_hi,
                    g_lo,
                    g_sc,
                    u_hi,
                    u_lo,
                    u_sc,
                    x_rot.expect("uprog24 requires FWHT input"),
                    s1_top_idx,
                    &scratch.q4_moe_act,
                    batch,
                    h,
                    d_ff,
                    k_used,
                    false,
                    1.0,
                    0.0,
                );
            }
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
            let did_wmma = moe::moe_stage1_u3_sliced_grouped_wmma(
                dev,
                g_b2,
                g_b1,
                g_sc,
                u_b2,
                u_b1,
                u_sc,
                x_rot.expect("u3_sliced requires FWHT input"),
                s1_top_idx,
                tiles_opt_cur,
                can_share_tiles,
                if down_needs_fwht {
                    &scratch.q4_moe_act_rot
                } else {
                    &scratch.q4_moe_act
                },
                batch,
                h,
                d_ff,
                k_used,
                1.0,
                0.0,
                0,
                down_needs_fwht,
            );
            if did_wmma {
                s1_fused_fwht = down_needs_fwht;
            } else {
                let fuse_rot = (batch == 1 && down_needs_fwht).then_some(&scratch.q4_moe_act_rot);
                moe::moe_stage1_u3_sliced_act(
                    dev,
                    g_b2,
                    g_b1,
                    g_sc,
                    u_b2,
                    u_b1,
                    u_sc,
                    x_rot.expect("u3_sliced requires FWHT input"),
                    s1_top_idx,
                    &scratch.q4_moe_act,
                    fuse_rot,
                    batch,
                    h,
                    d_ff,
                    k_used,
                    1.0,
                    0.0,
                    0,
                );
                s1_fused_fwht = fuse_rot.is_some();
            }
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
            let did_wmma = moe::moe_stage1_u2_i8_grouped_wmma(
                dev,
                g_b2,
                g_sc,
                u_b2,
                u_sc,
                x_rot.expect("u2_i8 requires FWHT input"),
                s1_top_idx,
                tiles_opt_cur,
                can_share_tiles,
                if down_needs_fwht {
                    &scratch.q4_moe_act_rot
                } else {
                    &scratch.q4_moe_act
                },
                batch,
                h,
                d_ff,
                k_used,
                1.0,
                0.0,
                0,
                down_needs_fwht,
            );
            if did_wmma {
                s1_fused_fwht = down_needs_fwht;
            } else {
                let fuse_rot = (batch == 1 && down_needs_fwht).then_some(&scratch.q4_moe_act_rot);
                moe::moe_stage1_u2_i8_act(
                    dev,
                    g_b2,
                    g_sc,
                    u_b2,
                    u_sc,
                    x_rot.expect("u2_i8 requires FWHT input"),
                    s1_top_idx,
                    &scratch.q4_moe_act,
                    fuse_rot,
                    batch,
                    h,
                    d_ff,
                    k_used,
                    1.0,
                    0.0,
                    0,
                );
                s1_fused_fwht = fuse_rot.is_some();
            }
        }
        (
            PackedMoeProj::Q8_0SoA {
                qs: g_qs,
                scales: g_sc,
                qs_row_stride_u32,
                scales_per_row_u32,
                ..
            },
            PackedMoeProj::Q8_0SoA {
                qs: u_qs,
                scales: u_sc,
                ..
            },
        ) => {
            let did_wmma = moe::moe_stage1_q8_0_soa_grouped_wmma(
                dev,
                g_qs,
                g_sc,
                u_qs,
                u_sc,
                &scratch.q4_cur,
                s1_top_idx,
                tiles_opt_cur,
                can_share_tiles,
                if down_needs_fwht {
                    &scratch.q4_moe_act_rot
                } else {
                    &scratch.q4_moe_act
                },
                batch,
                h,
                d_ff,
                k_used,
                *qs_row_stride_u32,
                *scales_per_row_u32,
                1.0,
                0.0,
                0,
                down_needs_fwht,
            );
            if did_wmma {
                s1_fused_fwht = down_needs_fwht;
            } else {
                moe::moe_stage1_q8_0_soa_f32(
                    dev,
                    g_qs,
                    g_sc,
                    u_qs,
                    u_sc,
                    &scratch.q4_cur,
                    s1_top_idx,
                    &scratch.q4_moe_act,
                    batch,
                    h,
                    d_ff,
                    k_used,
                    *qs_row_stride_u32,
                    *scales_per_row_u32,
                );
            }
        }
        (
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
        ) => {
            if let PackedMoeProj::GgmlRaw { dtype: d_dt, .. } = down_exps
                && moe::moe_ggml_raw_dp4a_eligible(dev, batch, h, d_ff, *g_dt, *u_dt, *d_dt)
                && scratch.q4_cur.len.is_multiple_of(4)
                && scratch.x_q8_qs.len >= (batch * h / 4)
                && scratch.x_q8_scales.len >= (batch * h / 32)
                && scratch.x_q8_sums.len >= (batch * h / 32)
            {
                moe::quantize_f32_to_q8_1_sums(
                    dev,
                    &scratch.q4_cur,
                    &scratch.x_q8_qs,
                    &scratch.x_q8_scales,
                    &scratch.x_q8_sums,
                    batch * h,
                );
                moe::moe_stage1_ggml_raw_dp4a(
                    dev,
                    g_raw,
                    *g_dt,
                    u_raw,
                    *u_dt,
                    &scratch.x_q8_qs,
                    &scratch.x_q8_scales,
                    &scratch.x_q8_sums,
                    s1_top_idx,
                    &scratch.q4_moe_act,
                    batch,
                    h,
                    d_ff,
                    k_used,
                    0.0,
                    0,
                );
            } else {
                moe::moe_stage1_ggml_raw(
                    dev,
                    g_raw,
                    *g_dt,
                    u_raw,
                    *u_dt,
                    &scratch.q4_cur,
                    s1_top_idx,
                    &scratch.q4_moe_act,
                    batch,
                    h,
                    d_ff,
                    k_used,
                );
            }
        }
        _ => panic!("mismatched or unsupported gate/up PackedMoeProj in Qwen4"),
    }

    if down_needs_fwht && !s1_fused_fwht {
        quant::fwht_rows_block32(
            dev,
            &scratch.q4_moe_act,
            &scratch.q4_moe_act_rot,
            batch * k_used * d_ff,
        );
    }
    let s2_act = if down_needs_fwht {
        &scratch.q4_moe_act_rot
    } else {
        &scratch.q4_moe_act
    };
    match down_exps {
        PackedMoeProj::UProg24 {
            plane_hi: d_hi,
            plane_lo: d_lo,
            scales: d_sc,
            ..
        } => {
            if can_share_tiles {
                moe::moe_stage2_uprog24_with_tiles(
                    dev,
                    d_hi,
                    d_lo,
                    d_sc,
                    s2_act,
                    s2_top_idx,
                    &scratch.q4_moe_top_w,
                    None,
                    Some(&scratch.q4_moe_grouped_out),
                    tiles_opt_cur,
                    true,
                    &scratch.q4_block_out,
                    batch,
                    h,
                    d_ff,
                    k_used,
                    false,
                );
            } else {
                moe::moe_stage2_uprog24(
                    dev,
                    d_hi,
                    d_lo,
                    d_sc,
                    s2_act,
                    s2_top_idx,
                    &scratch.q4_moe_top_w,
                    None,
                    &scratch.q4_block_out,
                    batch,
                    h,
                    d_ff,
                    k_used,
                );
            }
        }
        PackedMoeProj::U3Sliced {
            plane_b2: d_b2,
            plane_b1: d_b1,
            scales: d_sc,
            ..
        } => {
            if !moe::moe_stage2_u3_sliced_grouped_wmma(
                dev,
                d_b2,
                d_b1,
                d_sc,
                s2_act,
                s2_top_idx,
                &scratch.q4_moe_top_w,
                None,
                Some(&scratch.q4_moe_grouped_out),
                tiles_opt_cur,
                can_share_tiles,
                &scratch.q4_block_out,
                batch,
                h,
                d_ff,
                k_used,
            ) {
                moe::moe_stage2_u3_sliced_splitk(
                    dev,
                    d_b2,
                    d_b1,
                    d_sc,
                    s2_act,
                    s2_top_idx,
                    &scratch.q4_moe_top_w,
                    if batch == 1 {
                        shared_opt.map(|(s, _)| s)
                    } else {
                        None
                    },
                    if batch == 1 {
                        shared_opt.map(|(_, g)| g)
                    } else {
                        None
                    },
                    &scratch.partial_scratch,
                    &scratch.q4_block_out,
                    batch,
                    h,
                    d_ff,
                    k_used,
                    0,
                );
                if batch == 1 && shared_opt.is_some() {
                    fused_shared_add = true;
                }
            }
        }
        PackedMoeProj::U2I8 {
            plane_b2: d_b2,
            scales: d_sc,
            ..
        } => {
            if !moe::moe_stage2_u2_i8_grouped_wmma(
                dev,
                d_b2,
                d_sc,
                s2_act,
                s2_top_idx,
                &scratch.q4_moe_top_w,
                None,
                Some(&scratch.q4_moe_grouped_out),
                tiles_opt_cur,
                can_share_tiles,
                &scratch.q4_block_out,
                batch,
                h,
                d_ff,
                k_used,
            ) {
                moe::moe_stage2_u2_i8_splitk(
                    dev,
                    d_b2,
                    d_sc,
                    s2_act,
                    s2_top_idx,
                    &scratch.q4_moe_top_w,
                    if batch == 1 {
                        shared_opt.map(|(s, _)| s)
                    } else {
                        None
                    },
                    if batch == 1 {
                        shared_opt.map(|(_, g)| g)
                    } else {
                        None
                    },
                    &scratch.partial_scratch,
                    &scratch.q4_block_out,
                    batch,
                    h,
                    d_ff,
                    k_used,
                    0,
                );
                if batch == 1 && shared_opt.is_some() {
                    fused_shared_add = true;
                }
            }
        }
        PackedMoeProj::Q8_0SoA {
            qs: d_qs,
            scales: d_sc,
            qs_row_stride_u32,
            scales_per_row_u32,
            ..
        } => {
            if !moe::moe_stage2_q8_0_soa_grouped_wmma(
                dev,
                d_qs,
                d_sc,
                &scratch.q4_moe_act,
                s2_top_idx,
                &scratch.q4_moe_top_w,
                None,
                Some(&scratch.q4_moe_grouped_out),
                tiles_opt_cur,
                can_share_tiles,
                &scratch.q4_block_out,
                batch,
                h,
                d_ff,
                k_used,
                *qs_row_stride_u32,
                *scales_per_row_u32,
            ) {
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
                    *qs_row_stride_u32,
                    *scales_per_row_u32,
                );
            }
        }
        PackedMoeProj::GgmlRaw {
            raw_u32: d_raw,
            dtype: d_dt,
            ..
        } => {
            let dp4a_s2_ok = if let (
                PackedMoeProj::GgmlRaw { dtype: g_dt, .. },
                PackedMoeProj::GgmlRaw { dtype: u_dt, .. },
            ) = (gate_exps, up_exps)
            {
                moe::moe_ggml_raw_dp4a_eligible(dev, batch, h, d_ff, *g_dt, *u_dt, *d_dt)
                    && scratch.q4_moe_act.len.is_multiple_of(4)
                    && scratch.q4_moe_act_qs.len >= (batch * k_used * d_ff / 4)
                    && scratch.q4_moe_act_sc.len >= (batch * k_used * d_ff / 32)
                    && scratch.moe_act_q8_sums.len >= (batch * k_used * d_ff / 32)
                    && scratch.mm_moe_slot_out.len >= batch * k_used * h
            } else {
                false
            };
            if dp4a_s2_ok {
                moe::quantize_f32_to_q8_1_sums(
                    dev,
                    &scratch.q4_moe_act,
                    &scratch.q4_moe_act_qs,
                    &scratch.q4_moe_act_sc,
                    &scratch.moe_act_q8_sums,
                    batch * k_used * d_ff,
                );
                moe::moe_stage2_ggml_raw_dp4a(
                    dev,
                    d_raw,
                    *d_dt,
                    &scratch.q4_moe_act_qs,
                    &scratch.q4_moe_act_sc,
                    &scratch.moe_act_q8_sums,
                    s2_top_idx,
                    &scratch.q4_moe_top_w,
                    &scratch.mm_moe_slot_out,
                    &scratch.q4_block_out,
                    batch,
                    h,
                    d_ff,
                    k_used,
                );
            } else {
                let use_split =
                    batch <= 4 && k_used >= 8 && scratch.mm_moe_slot_out.len >= batch * k_used * h;
                moe::moe_stage2_ggml_raw_with_scratch(
                    dev,
                    d_raw,
                    *d_dt,
                    &scratch.q4_moe_act,
                    s2_top_idx,
                    &scratch.q4_moe_top_w,
                    &scratch.q4_block_out,
                    use_split.then_some(&scratch.mm_moe_slot_out),
                    batch,
                    h,
                    d_ff,
                    k_used,
                );
            }
        }
        _ => panic!("unsupported down_exps PackedMoeProj in Qwen4"),
    }
    fused_shared_add
}
