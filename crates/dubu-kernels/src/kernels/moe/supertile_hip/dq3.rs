//! DQ3 (UProg24 gate/up + U3Sliced down) super-tile MoE dispatch.

use crate::kernels::backend::{Device, GpuBuffer};
#[cfg(all(feature = "hip", target_os = "linux"))]
use std::time::Instant;

#[cfg(all(feature = "hip", target_os = "linux"))]
use super::config::*;
#[cfg(all(feature = "hip", target_os = "linux"))]
use super::streamk::streamk_launch;

/// Qwen4 DQ3 (`UProg24` gate/up + `U3Sliced` down) routed MoE forward with super-tiles.
#[allow(clippy::too_many_arguments)]
#[cfg_attr(
    not(all(feature = "hip", target_os = "linux")),
    allow(unused_variables)
)]
pub fn qwen4_dq3_moe_forward_supertile(
    dev: &Device,
    gate_hi: &GpuBuffer,
    gate_lo: &GpuBuffer,
    gate_sc: &GpuBuffer,
    up_hi: &GpuBuffer,
    up_lo: &GpuBuffer,
    up_sc: &GpuBuffer,
    down_b2: &GpuBuffer,
    down_b1: &GpuBuffer,
    down_sc: &GpuBuffer,
    x_rot: &GpuBuffer,
    top_idx: &GpuBuffer,
    top_w: &GpuBuffer,
    act_rot_scratch: &GpuBuffer,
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
) -> bool {
    #[cfg(all(feature = "hip", target_os = "linux"))]
    {
        dq3_supertile_impl(
            dev,
            gate_hi,
            gate_lo,
            gate_sc,
            up_hi,
            up_lo,
            up_sc,
            down_b2,
            down_b1,
            down_sc,
            x_rot,
            top_idx,
            top_w,
            act_rot_scratch,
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
        )
    }
    #[cfg(not(all(feature = "hip", target_os = "linux")))]
    {
        false
    }
}

#[cfg(all(feature = "hip", target_os = "linux"))]
#[allow(clippy::too_many_arguments)]
fn dq3_supertile_impl(
    dev: &Device,
    gate_hi: &GpuBuffer,
    gate_lo: &GpuBuffer,
    gate_sc: &GpuBuffer,
    up_hi: &GpuBuffer,
    up_lo: &GpuBuffer,
    up_sc: &GpuBuffer,
    down_b2: &GpuBuffer,
    down_b1: &GpuBuffer,
    down_sc: &GpuBuffer,
    x_rot: &GpuBuffer,
    top_idx: &GpuBuffer,
    top_w: &GpuBuffer,
    act_rot_scratch: &GpuBuffer,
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
) -> bool {
    use crate::kernels::hiprtc;
    let level = qwen4_supertile_level();
    if level == 0 {
        return false;
    }
    let gu_sc_stride = d_ff.div_ceil(4) * (h / 32);
    let n_experts = gate_sc.len / gu_sc_stride.max(1);
    if !supertile_eligible(dev, batch, h, d_ff, k_used, n_experts) {
        return false;
    }
    let dn_sc_stride = h.div_ceil(4) * (d_ff / 32);
    if dev.plane_size_min < 32
        || !dn_sc_stride.is_multiple_of(4)
        || !act_rot_scratch.len.is_multiple_of(4)
        || !down_b2.len.is_multiple_of(4)
        || !down_b1.len.is_multiple_of(4)
    {
        return false;
    }
    let n_slots = batch * k_used;
    if !meta_buffers_ok(
        batch,
        h,
        n_slots,
        n_experts,
        super_meta,
        super_count,
        legacy_meta,
        legacy_count,
        act_rot_scratch,
        n_slots * d_ff,
        Some(x_rot),
    ) {
        return false;
    }
    let max_super = max_tiles_super(n_slots, n_experts);
    let gu_bp_stride = d_ff.div_ceil(4) * 4 * (h / 32) * 2;
    let subprof = moe_subprofile_enabled();

    let t_b = Instant::now();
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
    if subprof {
        let _ = dev.sync();
    }
    let builder_ms = t_b.elapsed().as_secs_f64() * 1e3;

    // Level 4: INT8 WMMA super-tiles with fused FWHT-32 + Q8_1 epilogue.
    if level >= 4 {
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
        let streamk =
            select_supertile_streamk_route(level, moe_streamk_enabled(), batch, true, false);
        let stage1_grid_tiles = supertile_stage_grid_tiles(dev, d_ff / 64, max_super);
        let t_s1 = Instant::now();
        if !hiprtc::try_quantize_f32_to_q8_1_w32(dev, x_rot, xq, xs, x_blocks) {
            return false;
        }
        let stage1_ok = if streamk.stage1_flat {
            streamk_launch::launch_stage1_flat(
                dev,
                gate_hi,
                gate_lo,
                gate_sc,
                up_hi,
                up_lo,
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
                gu_bp_stride,
                gu_sc_stride,
                stage1_grid_tiles,
            )
        } else {
            hiprtc::try_moe_supertile_stage1_uprog24_i8(
                dev,
                gate_hi,
                gate_lo,
                gate_sc,
                up_hi,
                up_lo,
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
                d_ff / 32,
                gu_bp_stride,
                gu_sc_stride,
                stage1_grid_tiles,
            )
        };
        if !stage1_ok {
            return false;
        }
        if subprof {
            let _ = dev.sync();
        }
        let stage1_ms = t_s1.elapsed().as_secs_f64() * 1e3;

        let b1_u32_stride = 4 * dn_sc_stride;
        let b2_u32_stride = 8 * dn_sc_stride;
        let atomic = supertile_atomic_reduce();
        let t_s2 = Instant::now();
        let reduce_ms;
        if atomic {
            crate::kernels::sampling::zero_f32(dev, out, batch * h);
            if !hiprtc::try_moe_supertile_stage2_u3_i8(
                dev,
                down_b2,
                down_b1,
                down_sc,
                aq,
                as_,
                super_meta,
                super_count,
                top_w,
                out,
                h,
                d_ff,
                k_used,
                h / 128,
                b2_u32_stride,
                b1_u32_stride,
                dn_sc_stride,
                supertile_stage_grid_tiles(dev, h / 128, max_super),
                true,
            ) {
                return false;
            }
            if subprof {
                let _ = dev.sync();
            }
            reduce_ms = 0.0;
        } else {
            let owned_slot;
            let slot_out: &GpuBuffer = match slot_scratch {
                Some(s) if s.len >= n_slots * h => s,
                _ => {
                    owned_slot = dev.empty_f32(n_slots * h);
                    &owned_slot
                }
            };
            if !hiprtc::try_moe_supertile_stage2_u3_i8(
                dev,
                down_b2,
                down_b1,
                down_sc,
                aq,
                as_,
                super_meta,
                super_count,
                top_w,
                slot_out,
                h,
                d_ff,
                k_used,
                h / 128,
                b2_u32_stride,
                b1_u32_stride,
                dn_sc_stride,
                supertile_stage_grid_tiles(dev, h / 128, max_super),
                false,
            ) {
                return false;
            }
            if subprof {
                let _ = dev.sync();
            }
            let t_r = Instant::now();
            super::super::router::launch_moe_reduce_slots_with_shared(
                dev, slot_out, top_w, out, out, batch, h, k_used, false,
            );
            if subprof {
                let _ = dev.sync();
            }
            reduce_ms = t_r.elapsed().as_secs_f64() * 1e3;
        }
        let stage2_ms = t_s2.elapsed().as_secs_f64() * 1e3 - reduce_ms;
        if subprof {
            let sc = dev
                .read_u32(super_count)
                .ok()
                .and_then(|v| v.first().copied())
                .unwrap_or(0);
            let lc = dev
                .read_u32(legacy_count)
                .ok()
                .and_then(|v| v.first().copied())
                .unwrap_or(0);
            let seq = moe_subprofile_next_seq();
            eprintln!(
                "[moe-sub #{seq}] dq3 lvl={level} atomic={atomic} builder={builder_ms:.3} stage1={stage1_ms:.3} stage2={stage2_ms:.3} reduce={reduce_ms:.3} supertiles={sc} tiles16={lc} slots={n_slots}"
            );
        }
        return true;
    }

    let t_s1 = Instant::now();
    if level >= 2 {
        if !hiprtc::try_moe_supertile_stage1_uprog24(
            dev,
            gate_hi,
            gate_lo,
            gate_sc,
            up_hi,
            up_lo,
            up_sc,
            x_rot,
            super_meta,
            super_count,
            act_rot_scratch,
            d_ff,
            h,
            k_used,
            d_ff / 64,
            gu_bp_stride,
            gu_sc_stride,
            max_super,
        ) {
            return false;
        }
    } else {
        super::super::moe_stage1_uprog24_with_tiles(
            dev,
            gate_hi,
            gate_lo,
            gate_sc,
            up_hi,
            up_lo,
            up_sc,
            x_rot,
            top_idx,
            Some((legacy_meta, legacy_count)),
            true,
            act_rot_scratch,
            batch,
            h,
            d_ff,
            k_used,
            0,
            1.0,
            0.0,
            false,
            true,
        );
    }
    if subprof {
        let _ = dev.sync();
    }
    let stage1_ms = t_s1.elapsed().as_secs_f64() * 1e3;

    let stage2_ms;
    let reduce_ms;
    if level >= 3 {
        let owned_slot;
        let slot_out: &GpuBuffer = match slot_scratch {
            Some(s) if s.len >= n_slots * h => s,
            _ => {
                owned_slot = dev.empty_f32(n_slots * h);
                &owned_slot
            }
        };
        let b1_u32_stride = 4 * dn_sc_stride;
        let b2_u32_stride = 8 * dn_sc_stride;
        let t_s2 = Instant::now();
        if !hiprtc::try_moe_supertile_stage2_u3(
            dev,
            down_b2,
            down_b1,
            down_sc,
            act_rot_scratch,
            super_meta,
            super_count,
            slot_out,
            h,
            d_ff,
            k_used,
            h / 128,
            b2_u32_stride,
            b1_u32_stride,
            dn_sc_stride,
            max_super,
        ) {
            return false;
        }
        if subprof {
            let _ = dev.sync();
        }
        stage2_ms = t_s2.elapsed().as_secs_f64() * 1e3;
        let t_r = Instant::now();
        super::super::router::launch_moe_reduce_slots_with_shared(
            dev, slot_out, top_w, out, out, batch, h, k_used, false,
        );
        if subprof {
            let _ = dev.sync();
        }
        reduce_ms = t_r.elapsed().as_secs_f64() * 1e3;
    } else {
        let t_s2 = Instant::now();
        let ok = super::super::moe_stage2_u3_sliced_grouped_wmma(
            dev,
            down_b2,
            down_b1,
            down_sc,
            act_rot_scratch,
            top_idx,
            top_w,
            None,
            slot_scratch,
            Some((legacy_meta, legacy_count)),
            true,
            out,
            batch,
            h,
            d_ff,
            k_used,
        );
        if subprof {
            let _ = dev.sync();
        }
        if !ok {
            return false;
        }
        stage2_ms = t_s2.elapsed().as_secs_f64() * 1e3;
        reduce_ms = 0.0;
    }

    if subprof {
        let sc = dev
            .read_u32(super_count)
            .ok()
            .and_then(|v| v.first().copied())
            .unwrap_or(0);
        let lc = dev
            .read_u32(legacy_count)
            .ok()
            .and_then(|v| v.first().copied())
            .unwrap_or(0);
        let seq = moe_subprofile_next_seq();
        eprintln!(
            "[moe-sub #{seq}] dq3 lvl={level} builder={builder_ms:.3} stage1={stage1_ms:.3} stage2={stage2_ms:.3} reduce={reduce_ms:.3} supertiles={sc} tiles16={lc} slots={n_slots}"
        );
    }
    true
}
