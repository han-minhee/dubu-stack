//! NemoChonk ungated DQ3 (U3Sliced up + relu_sqr_tanh_clamp) + DQ4/DQ3 down dispatch.

use crate::kernels::backend::{Device, GpuBuffer};

#[cfg(all(feature = "hip", target_os = "linux"))]
use super::config::*;
#[cfg(all(feature = "hip", target_os = "linux"))]
use super::descriptor::{LEGACY_META_STRIDE, SUPER_META_STRIDE};
#[cfg(all(feature = "hip", target_os = "linux"))]
use super::streamk::streamk_launch;

/// NemoChonk ungated DQ3 (`U3Sliced` up_proj + `relu_sqr_tanh_clamp`) + DQ4/DQ3 (`UProg24` or
/// `U3Sliced` down_proj) routed MoE forward with HIPRTC M=32 INT8 WMMA super-tiles.
/// When `down_is_u3` is true, `(down_a, down_b, down_sc)` are `(down_b2, down_b1, down_sc)`;
/// otherwise they are `(down_hi, down_lo, down_sc)`.
#[allow(clippy::too_many_arguments)]
#[cfg_attr(
    not(all(feature = "hip", target_os = "linux")),
    allow(unused_variables)
)]
pub fn nemochonk_dq3_dq4_moe_forward_supertile(
    dev: &Device,
    up_b2: &GpuBuffer,
    up_b1: &GpuBuffer,
    up_sc: &GpuBuffer,
    down_a: &GpuBuffer,
    down_b: &GpuBuffer,
    down_sc: &GpuBuffer,
    down_is_u3: bool,
    x_rot: &GpuBuffer,
    top_idx: &GpuBuffer,
    top_w: &GpuBuffer,
    slot_scratch: Option<&GpuBuffer>,
    x_q8: Option<(&GpuBuffer, &GpuBuffer)>,
    act_q8: Option<(&GpuBuffer, &GpuBuffer)>,
    super_meta: &GpuBuffer,
    super_count: &GpuBuffer,
    legacy_meta: &GpuBuffer,
    legacy_count: &GpuBuffer,
    out: &GpuBuffer,
    batch: usize,
    h: usize,
    d_ff: usize,
    k_used: usize,
    limit: f32,
) -> bool {
    #[cfg(all(feature = "hip", target_os = "linux"))]
    {
        nemochonk_dq3_dq4_supertile_impl(
            dev,
            up_b2,
            up_b1,
            up_sc,
            down_a,
            down_b,
            down_sc,
            down_is_u3,
            x_rot,
            top_idx,
            top_w,
            slot_scratch,
            x_q8,
            act_q8,
            super_meta,
            super_count,
            legacy_meta,
            legacy_count,
            out,
            batch,
            h,
            d_ff,
            k_used,
            limit,
        )
    }
    #[cfg(not(all(feature = "hip", target_os = "linux")))]
    {
        false
    }
}

#[cfg(all(feature = "hip", target_os = "linux"))]
#[allow(clippy::too_many_arguments)]
fn nemochonk_dq3_dq4_supertile_impl(
    dev: &Device,
    up_b2: &GpuBuffer,
    up_b1: &GpuBuffer,
    up_sc: &GpuBuffer,
    down_a: &GpuBuffer,
    down_b: &GpuBuffer,
    down_sc: &GpuBuffer,
    down_is_u3: bool,
    x_rot: &GpuBuffer,
    top_idx: &GpuBuffer,
    top_w: &GpuBuffer,
    slot_scratch: Option<&GpuBuffer>,
    x_q8: Option<(&GpuBuffer, &GpuBuffer)>,
    act_q8: Option<(&GpuBuffer, &GpuBuffer)>,
    super_meta: &GpuBuffer,
    super_count: &GpuBuffer,
    legacy_meta: &GpuBuffer,
    legacy_count: &GpuBuffer,
    out: &GpuBuffer,
    batch: usize,
    h: usize,
    d_ff: usize,
    k_used: usize,
    limit: f32,
) -> bool {
    use crate::kernels::hiprtc;
    let level = qwen4_supertile_level();
    if level == 0
        || dev.recipe_rq_wmma_policy() == dubu_core::core::RqWmmaPolicy::Fp16Only
        || std::env::var_os("DUBU_DEV_NO_I8_RQ_WMMA").is_some()
    {
        return false;
    }
    let up_sc_stride = d_ff.div_ceil(4) * (h / 32);
    let n_experts = up_sc.len / up_sc_stride.max(1);
    let dn_sc_stride = h.div_ceil(4) * (d_ff / 32);
    if !supertile_eligible(dev, batch, h, d_ff, k_used, n_experts)
        || !up_sc_stride.is_multiple_of(2)
        || !up_b2.len.is_multiple_of(4)
        || !up_b1.len.is_multiple_of(4)
        || (down_is_u3
            && (!dn_sc_stride.is_multiple_of(2)
                || !down_a.len.is_multiple_of(4)
                || !down_b.len.is_multiple_of(4)))
    {
        return false;
    }
    let n_slots = batch * k_used;
    let max_super = max_tiles_super(n_slots, n_experts);
    let max_legacy = max_tiles_legacy(n_slots, n_experts);
    if super_meta.len < max_super * SUPER_META_STRIDE
        || super_count.len < 1
        || legacy_meta.len < max_legacy * LEGACY_META_STRIDE
        || legacy_count.len < 1
        || x_rot.len < batch * h
    {
        return false;
    }
    let up_b1_stride = 4 * up_sc_stride;
    let up_b2_stride = 8 * up_sc_stride;
    let dn_bp_stride = h.div_ceil(4) * 4 * (d_ff / 32) * 2;
    let dn_b1_stride = 4 * dn_sc_stride;
    let dn_b2_stride = 8 * dn_sc_stride;
    let streamk =
        select_supertile_streamk_route(level, moe_streamk_enabled(), batch, false, !down_is_u3);
    let use_lds_streamk = streamk.stage2_lds && !down_is_u3;
    let stage2_grid_tiles = supertile_stage_grid_tiles(dev, h / 128, max_super);

    if !hiprtc::try_moe_supertile_build(
        dev,
        top_idx,
        super_meta,
        super_count,
        legacy_meta,
        legacy_count,
        n_slots,
        k_used,
        n_experts,
    ) {
        return false;
    }

    let x_blocks = batch * (h / 32);
    let act_blocks = n_slots * (d_ff / 32);
    let owned_xq;
    let owned_xs;
    let (xq, xs) = match x_q8 {
        Some((q, s)) if q.len >= x_blocks * 8 && s.len >= x_blocks => (q, s),
        _ => {
            owned_xq = dev.empty_u32((x_blocks * 8).next_multiple_of(4));
            owned_xs = dev.empty_f32(x_blocks);
            (&owned_xq, &owned_xs)
        }
    };
    let owned_aq;
    let owned_as;
    let (aq, as_) = match act_q8 {
        Some((q, s)) if q.len >= act_blocks * 8 && s.len >= act_blocks => (q, s),
        _ => {
            owned_aq = dev.empty_u32((act_blocks * 8).next_multiple_of(4));
            owned_as = dev.empty_f32(act_blocks);
            (&owned_aq, &owned_as)
        }
    };

    if !hiprtc::try_quantize_f32_to_q8_1_w32(dev, x_rot, xq, xs, x_blocks) {
        return false;
    }
    if !hiprtc::try_moe_supertile_stage1_u3_ungated_i8(
        dev,
        up_b2,
        up_b1,
        up_sc,
        xq,
        xs,
        super_meta,
        super_count,
        aq,
        as_,
        d_ff,
        h,
        k_used,
        d_ff / 128,
        up_b2_stride,
        up_b1_stride,
        up_sc_stride,
        supertile_stage_grid_tiles(dev, d_ff / 128, max_super),
        limit,
    ) {
        return false;
    }

    let atomic = supertile_atomic_reduce();
    let launch_stage2 = |dst: &GpuBuffer, use_atomic: bool| -> bool {
        if down_is_u3 {
            hiprtc::try_moe_supertile_stage2_u3_i8(
                dev,
                down_a,
                down_b,
                down_sc,
                aq,
                as_,
                super_meta,
                super_count,
                top_w,
                dst,
                h,
                d_ff,
                k_used,
                h / 128,
                dn_b2_stride,
                dn_b1_stride,
                dn_sc_stride,
                stage2_grid_tiles,
                use_atomic,
            )
        } else if use_lds_streamk {
            streamk_launch::launch_stage2_lds(
                dev,
                down_a,
                down_b,
                down_sc,
                aq,
                as_,
                super_meta,
                super_count,
                top_w,
                dst,
                h,
                d_ff,
                k_used,
                dn_bp_stride,
                dn_sc_stride,
                stage2_grid_tiles,
                use_atomic,
            )
        } else {
            hiprtc::try_moe_supertile_stage2_uprog24_i8(
                dev,
                down_a,
                down_b,
                down_sc,
                aq,
                as_,
                super_meta,
                super_count,
                top_w,
                dst,
                h,
                d_ff,
                k_used,
                h / 128,
                dn_bp_stride,
                dn_sc_stride,
                stage2_grid_tiles,
                use_atomic,
            )
        }
    };
    if atomic {
        crate::kernels::sampling::zero_f32(dev, out, batch * h);
        launch_stage2(out, true)
    } else {
        let owned_slot;
        let slot_out: &GpuBuffer = match slot_scratch {
            Some(s) if s.len >= n_slots * h => s,
            _ => {
                owned_slot = dev.empty_f32(n_slots * h);
                &owned_slot
            }
        };
        if !launch_stage2(slot_out, false) {
            return false;
        }
        super::super::router::launch_moe_reduce_slots_with_shared(
            dev, slot_out, top_w, out, out, batch, h, k_used, false,
        );
        true
    }
}
