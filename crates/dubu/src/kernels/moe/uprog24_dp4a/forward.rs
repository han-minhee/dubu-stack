use super::super::router::*;
use super::super::uprog24_wmma::*;
use super::super::*;
use super::{
    moe_down_uprog24_tiled_dp4a_kernel, moe_down_weighted_uprog24_draft_w16_dp4a_kernel,
    moe_down_weighted_uprog24_w16_dp4a_kernel, moe_gate_up_swiglu_uprog24_draft_w16_dp4a_kernel,
    moe_gate_up_swiglu_uprog24_tiled_dp4a_kernel, moe_gate_up_swiglu_uprog24_w16_dp4a_kernel,
    moe_stage1_uprog24_with_tiles, moe_stage2_uprog24_with_tiles,
};
use crate::kernels::backend::{Device, GpuBuffer};

/// Zero-drain `B=1` `U_PROG24` `dp4a` MoE forward consuming pre-FWHT `Q8_1` input `(x_q8_qs, x_q8_scales)`.
/// `act_q8_qs` (`>= k_used * d_ff / 4` u32s) and `act_q8_scales` (`>= k_used * d_ff / 32` f32s) must be distinct buffers.
#[allow(clippy::too_many_arguments)]
pub fn moe_forward_uprog24_q8_1(
    dev: &Device,
    gate_hi: &GpuBuffer,
    gate_lo: &GpuBuffer,
    gate_sc: &GpuBuffer,
    up_hi: &GpuBuffer,
    up_lo: &GpuBuffer,
    up_sc: &GpuBuffer,
    down_hi: &GpuBuffer,
    down_lo: &GpuBuffer,
    down_sc: &GpuBuffer,
    x_q8_qs: &GpuBuffer,
    x_q8_scales: &GpuBuffer,
    top_idx: &GpuBuffer,
    top_w: &GpuBuffer,
    act_q8_qs: &GpuBuffer,
    act_q8_scales: &GpuBuffer,
    shared_out: Option<&GpuBuffer>,
    shared_gate: Option<&GpuBuffer>,
    out: &GpuBuffer,
    h: usize,
    d_ff: usize,
    k_used: usize,
    use_oai: bool,
    alpha: f32,
    limit: f32,
) {
    assert!(
        h.is_multiple_of(32)
            && d_ff.is_multiple_of(32)
            && dev.plane_size_min >= 16
            && gate_hi.len.is_multiple_of(2)
            && gate_lo.len.is_multiple_of(2)
            && up_hi.len.is_multiple_of(2)
            && up_lo.len.is_multiple_of(2)
            && down_hi.len.is_multiple_of(2)
            && down_lo.len.is_multiple_of(2)
            && x_q8_qs.len.is_multiple_of(4)
            && act_q8_qs.len.is_multiple_of(4),
        "moe_forward_uprog24_q8_1 requires h%32==0, d_ff%32==0, plane_size_min>=16, vec2 weights, vec4 q8_1"
    );
    let gu_bp_stride = d_ff.div_ceil(4) * 4 * (h / 32) * 2;
    let gu_sc_stride = d_ff.div_ceil(4) * (h / 32);
    let dn_bp_stride = h.div_ceil(4) * 4 * (d_ff / 32) * 2;
    let dn_sc_stride = h.div_ceil(4) * (d_ff / 32);
    let (has_shared, sh_buf) = match shared_out {
        Some(s) => (true, s),
        None => (false, out),
    };
    let (has_shared_gate, sh_gate_buf) = match shared_gate {
        Some(g) => (true, g),
        None => (false, top_w),
    };
    unsafe {
        moe_gate_up_swiglu_uprog24_w16_dp4a_kernel::launch_unchecked(
            &dev.client,
            CubeCount::Static(d_ff.div_ceil(32) as u32, k_used as u32, 1),
            CubeDim::new_1d(128),
            gate_hi.as_vec2_arg(),
            gate_lo.as_vec2_arg(),
            gate_sc.as_arg(),
            up_hi.as_vec2_arg(),
            up_lo.as_vec2_arg(),
            up_sc.as_arg(),
            x_q8_qs.as_vec4_arg(),
            x_q8_scales.as_arg(),
            top_idx.as_arg(),
            act_q8_qs.as_arg(),
            act_q8_scales.as_arg(),
            d_ff as u32,
            h as u32,
            k_used as u32,
            (gu_bp_stride / 2) as u32,
            gu_sc_stride as u32,
            alpha,
            limit,
            use_oai,
        );
        moe_down_weighted_uprog24_w16_dp4a_kernel::launch_unchecked(
            &dev.client,
            CubeCount::Static(h.div_ceil(8).max(1) as u32, 1, 1),
            CubeDim::new_1d(64),
            down_hi.as_vec2_arg(),
            down_lo.as_vec2_arg(),
            down_sc.as_arg(),
            act_q8_qs.as_vec4_arg(),
            act_q8_scales.as_arg(),
            top_idx.as_arg(),
            top_w.as_arg(),
            sh_buf.as_arg(),
            sh_gate_buf.as_arg(),
            out.as_arg(),
            h as u32,
            d_ff as u32,
            k_used as u32,
            (dn_bp_stride / 2) as u32,
            dn_sc_stride as u32,
            has_shared,
            has_shared_gate,
        );
    }
    dev.record_launch();
    dev.record_launch();
}
/// Self-draft `B=1` `2.25 bpw` (`plane_hi` only) `dp4a` MoE forward consuming pre-FWHT `Q8_1` input `(x_q8_qs, x_q8_scales)`.
#[allow(clippy::too_many_arguments)]
pub fn moe_forward_uprog24_draft_q8_1(
    dev: &Device,
    gate_hi: &GpuBuffer,
    gate_sc: &GpuBuffer,
    up_hi: &GpuBuffer,
    up_sc: &GpuBuffer,
    down_hi: &GpuBuffer,
    down_sc: &GpuBuffer,
    x_q8_qs: &GpuBuffer,
    x_q8_scales: &GpuBuffer,
    top_idx: &GpuBuffer,
    top_w: &GpuBuffer,
    act_q8_qs: &GpuBuffer,
    act_q8_scales: &GpuBuffer,
    shared_out: Option<&GpuBuffer>,
    shared_gate: Option<&GpuBuffer>,
    out: &GpuBuffer,
    h: usize,
    d_ff: usize,
    k_used: usize,
    use_oai: bool,
    alpha: f32,
    limit: f32,
) {
    assert!(
        h.is_multiple_of(32)
            && d_ff.is_multiple_of(32)
            && dev.plane_size_min >= 16
            && gate_hi.len.is_multiple_of(2)
            && up_hi.len.is_multiple_of(2)
            && down_hi.len.is_multiple_of(2)
            && x_q8_qs.len.is_multiple_of(4)
            && act_q8_qs.len.is_multiple_of(4),
        "moe_forward_uprog24_draft_q8_1 requires h%32==0, d_ff%32==0, plane_size_min>=16, vec2 weights, vec4 q8_1"
    );
    let gu_bp_stride = d_ff.div_ceil(4) * 4 * (h / 32) * 2;
    let gu_sc_stride = d_ff.div_ceil(4) * (h / 32);
    let dn_bp_stride = h.div_ceil(4) * 4 * (d_ff / 32) * 2;
    let dn_sc_stride = h.div_ceil(4) * (d_ff / 32);
    let (has_shared, sh_buf) = match shared_out {
        Some(s) => (true, s),
        None => (false, out),
    };
    let (has_shared_gate, sh_gate_buf) = match shared_gate {
        Some(g) => (true, g),
        None => (false, top_w),
    };
    unsafe {
        moe_gate_up_swiglu_uprog24_draft_w16_dp4a_kernel::launch_unchecked(
            &dev.client,
            CubeCount::Static(d_ff.div_ceil(32) as u32, k_used as u32, 1),
            CubeDim::new_1d(128),
            gate_hi.as_vec2_arg(),
            gate_sc.as_arg(),
            up_hi.as_vec2_arg(),
            up_sc.as_arg(),
            x_q8_qs.as_vec4_arg(),
            x_q8_scales.as_arg(),
            top_idx.as_arg(),
            act_q8_qs.as_arg(),
            act_q8_scales.as_arg(),
            d_ff as u32,
            h as u32,
            k_used as u32,
            (gu_bp_stride / 2) as u32,
            gu_sc_stride as u32,
            alpha,
            limit,
            use_oai,
        );
        moe_down_weighted_uprog24_draft_w16_dp4a_kernel::launch_unchecked(
            &dev.client,
            CubeCount::Static(h.div_ceil(8).max(1) as u32, 1, 1),
            CubeDim::new_1d(64),
            down_hi.as_vec2_arg(),
            down_sc.as_arg(),
            act_q8_qs.as_vec4_arg(),
            act_q8_scales.as_arg(),
            top_idx.as_arg(),
            top_w.as_arg(),
            sh_buf.as_arg(),
            sh_gate_buf.as_arg(),
            out.as_arg(),
            h as u32,
            d_ff as u32,
            k_used as u32,
            (dn_bp_stride / 2) as u32,
            dn_sc_stride as u32,
            has_shared,
            has_shared_gate,
        );
    }
    dev.record_launch();
    dev.record_launch();
}
/// Expert-tiled `dp4a` `U_PROG24` MoE forward for prefill/verify (`batch >= 2`) consuming pre-FWHT `Q8_1` input.
#[allow(clippy::too_many_arguments)]
pub fn moe_forward_uprog24_q8_1_batch(
    dev: &Device,
    gate_hi: &GpuBuffer,
    gate_lo: &GpuBuffer,
    gate_sc: &GpuBuffer,
    up_hi: &GpuBuffer,
    up_lo: &GpuBuffer,
    up_sc: &GpuBuffer,
    down_hi: &GpuBuffer,
    down_lo: &GpuBuffer,
    down_sc: &GpuBuffer,
    x_q8_qs: &GpuBuffer,
    x_q8_scales: &GpuBuffer,
    top_idx: &GpuBuffer,
    top_w: &GpuBuffer,
    act_q8_qs: &GpuBuffer,
    act_q8_scales: &GpuBuffer,
    shared_out: Option<&GpuBuffer>,
    slot_scratch: Option<&GpuBuffer>,
    tile_scratch: Option<(&GpuBuffer, &GpuBuffer)>,
    out: &GpuBuffer,
    batch: usize,
    h: usize,
    d_ff: usize,
    k_used: usize,
    use_oai: bool,
    alpha: f32,
    limit: f32,
) {
    let n_slots = batch * k_used;
    let n_experts = gate_sc.len / (d_ff.div_ceil(4) * (h / 32)).max(1);
    assert!(
        batch >= 2
            && h.is_multiple_of(32)
            && d_ff.is_multiple_of(32)
            && dev.supports_native_dp4a
            && dev.supports_f16
            && dev.plane_size_min >= 16
            && (1..=MAX_EXPERTS_GPU).contains(&n_experts)
            && gate_hi.len.is_multiple_of(2)
            && gate_lo.len.is_multiple_of(2)
            && up_hi.len.is_multiple_of(2)
            && up_lo.len.is_multiple_of(2)
            && down_hi.len.is_multiple_of(2)
            && down_lo.len.is_multiple_of(2)
            && x_q8_qs.len.is_multiple_of(4)
            && act_q8_qs.len.is_multiple_of(4),
        "moe_forward_uprog24_q8_1_batch requirements not met"
    );
    let gu_bp_stride = d_ff.div_ceil(4) * 4 * (h / 32) * 2;
    let gu_sc_stride = d_ff.div_ceil(4) * (h / 32);
    let dn_bp_stride = h.div_ceil(4) * 4 * (d_ff / 32) * 2;
    let dn_sc_stride = h.div_ceil(4) * (d_ff / 32);
    let (has_shared, sh_buf) = match shared_out {
        Some(s) => (true, s),
        None => (false, out),
    };
    let needed_slots = n_slots * h;
    let owned_slot_out;
    let slot_out = match slot_scratch {
        Some(s) if s.len >= needed_slots => s,
        _ => {
            owned_slot_out = dev.empty_f32(needed_slots);
            &owned_slot_out
        }
    };
    let max_tiles = (n_slots / 16 + n_experts).min(n_slots).max(1);
    let needed_meta = max_tiles * 34;
    let owned_tm;
    let owned_tc;
    let (tm_buf, tc_buf) = match tile_scratch {
        Some((tm, tc)) if tm.len >= needed_meta && tc.len >= 1 => (tm, tc),
        _ => {
            owned_tm = dev.empty_u32(needed_meta);
            owned_tc = dev.empty_u32(1);
            (&owned_tm, &owned_tc)
        }
    };
    unsafe {
        moe_build_tiles16_any_gpu_kernel::launch_unchecked(
            &dev.client,
            CubeCount::Static(1, 1, 1),
            CubeDim::new_1d(256),
            top_idx.as_arg(),
            tm_buf.as_arg(),
            tc_buf.as_arg(),
            n_slots as u32,
            k_used as u32,
            n_experts as u32,
        );
        moe_gate_up_swiglu_uprog24_tiled_dp4a_kernel::launch_unchecked(
            &dev.client,
            CubeCount::Static((d_ff / 32) as u32, max_tiles as u32, 1),
            CubeDim::new_1d(256),
            gate_hi.as_vec2_arg(),
            gate_lo.as_vec2_arg(),
            gate_sc.as_arg(),
            up_hi.as_vec2_arg(),
            up_lo.as_vec2_arg(),
            up_sc.as_arg(),
            x_q8_qs.as_vec4_arg(),
            x_q8_scales.as_arg(),
            tm_buf.as_arg(),
            tc_buf.as_arg(),
            act_q8_qs.as_arg(),
            act_q8_scales.as_arg(),
            d_ff as u32,
            h as u32,
            k_used as u32,
            (gu_bp_stride / 2) as u32,
            gu_sc_stride as u32,
            alpha,
            limit,
            use_oai,
        );
        moe_down_uprog24_tiled_dp4a_kernel::launch_unchecked(
            &dev.client,
            CubeCount::Static(h.div_ceil(16) as u32, max_tiles as u32, 1),
            CubeDim::new_1d(128),
            down_hi.as_vec2_arg(),
            down_lo.as_vec2_arg(),
            down_sc.as_arg(),
            act_q8_qs.as_vec4_arg(),
            act_q8_scales.as_arg(),
            tm_buf.as_arg(),
            tc_buf.as_arg(),
            slot_out.as_arg(),
            h as u32,
            d_ff as u32,
            k_used as u32,
            (dn_bp_stride / 2) as u32,
            dn_sc_stride as u32,
        );
    }
    dev.record_launch();
    dev.record_launch();
    dev.record_launch();
    launch_moe_reduce_slots_with_shared(
        dev, slot_out, top_w, sh_buf, out, batch, h, k_used, has_shared,
    );
}
/// Zero-drain GPU MoE forward for `U_PROG24` (4.25 bpw) with fused FWHT, WMMA prefill, and optional `draft_hi_only`.
#[allow(clippy::too_many_arguments)]
pub fn moe_forward_uprog24_ex(
    dev: &Device,
    gate_hi: &GpuBuffer,
    gate_lo: &GpuBuffer,
    gate_sc: &GpuBuffer,
    up_hi: &GpuBuffer,
    up_lo: &GpuBuffer,
    up_sc: &GpuBuffer,
    down_hi: &GpuBuffer,
    down_lo: &GpuBuffer,
    down_sc: &GpuBuffer,
    x_rot: &GpuBuffer,
    top_idx: &GpuBuffer,
    top_w: &GpuBuffer,
    act_scratch: &GpuBuffer,
    act_rot_scratch: &GpuBuffer,
    shared_out: Option<&GpuBuffer>,
    slot_scratch: Option<&GpuBuffer>,
    tile_scratch: Option<(&GpuBuffer, &GpuBuffer)>,
    out: &GpuBuffer,
    batch: usize,
    h: usize,
    d_ff: usize,
    k_used: usize,
    use_oai: bool,
    alpha: f32,
    limit: f32,
    draft_hi_only: bool,
) {
    if !draft_hi_only
        && batch == 1
        && dev.supports_native_dp4a
        && dev.supports_f16
        && dev.plane_size_min >= 16
        && h.is_multiple_of(32)
        && d_ff.is_multiple_of(32)
        && x_rot.len.is_multiple_of(4)
        && gate_hi.len.is_multiple_of(2)
        && gate_lo.len.is_multiple_of(2)
        && up_hi.len.is_multiple_of(2)
        && up_lo.len.is_multiple_of(2)
        && down_hi.len.is_multiple_of(2)
        && down_lo.len.is_multiple_of(2)
        && act_scratch.len >= (k_used * d_ff / 4).next_multiple_of(4)
        && act_rot_scratch.len >= k_used * d_ff / 32
        && let (Some(s_slot), Some((tm, _))) = (slot_scratch, tile_scratch)
        && tm.len >= (h / 4).next_multiple_of(4)
        && s_slot.len >= h / 32
    {
        crate::kernels::gemv::quantize_f32_to_q8_1(dev, x_rot, tm, s_slot, 1, h);
        moe_forward_uprog24_q8_1(
            dev,
            gate_hi,
            gate_lo,
            gate_sc,
            up_hi,
            up_lo,
            up_sc,
            down_hi,
            down_lo,
            down_sc,
            tm,
            s_slot,
            top_idx,
            top_w,
            act_scratch,
            act_rot_scratch,
            shared_out,
            None,
            out,
            h,
            d_ff,
            k_used,
            use_oai,
            alpha,
            limit,
        );
        return;
    }
    let n_experts = gate_sc.len / (d_ff.div_ceil(4) * (h / 32)).max(1);
    let will_tile_stage1 = !draft_hi_only
        && ((!dev.supports_cmma_f16_f32
            && dev.plane_size_min >= 16
            && batch >= 8
            && (1..=MAX_EXPERTS_GPU).contains(&n_experts)
            && h.is_multiple_of(32)
            && d_ff.is_multiple_of(32))
            || (dev.supports_cmma_f16_f32
                && dev.profile.plane_dim == 32
                && batch >= moe_wmma_min_batch()
                && h.is_multiple_of(128)
                && d_ff.is_multiple_of(64)));
    let will_wmma_stage1 = !draft_hi_only
        && dev.supports_cmma_f16_f32
        && dev.profile.plane_dim == 32
        && batch >= moe_wmma_min_batch()
        && h.is_multiple_of(128)
        && d_ff.is_multiple_of(64);
    let can_fuse = (!will_tile_stage1 || will_wmma_stage1)
        && (dev.has_fixed_plane_dim(32)
            || (dev.plane_size_min >= 16 && dev.profile.plane_dim != 64))
        && d_ff.is_multiple_of(32)
        && act_rot_scratch.len.is_multiple_of(4)
        && dev.cube_dim_1d(256) >= 32;
    let s1_dst = if can_fuse {
        act_rot_scratch
    } else {
        act_scratch
    };
    let subprof = crate::kernels::moe::moe_subprofile_enabled();
    let t_b = std::time::Instant::now();
    let n_slots = batch * k_used;
    let mut owned_tm_opt: Option<GpuBuffer> = None;
    let mut owned_tc_opt: Option<GpuBuffer> = None;
    let prebuilt = if !draft_hi_only && batch >= 2 && dev.profile.plane_dim == 32 {
        let n_exp_clamped = n_experts.clamp(1, MAX_EXPERTS_GPU);
        let max_tiles = (n_slots / 16 + n_exp_clamped).min(n_slots).max(1);
        let needed_meta = max_tiles * 34;
        let use_scratch =
            matches!(tile_scratch, Some((tm, tc)) if tm.len >= needed_meta && tc.len >= 1);
        if !use_scratch {
            owned_tm_opt = Some(dev.empty_u32(needed_meta));
            owned_tc_opt = Some(dev.empty_u32(1));
        }
        let (tm_buf, tc_buf) = match (&owned_tm_opt, &owned_tc_opt) {
            (Some(tm), Some(tc)) => (tm, tc),
            _ => tile_scratch.unwrap(),
        };
        moe_build_tiles16_gpu(dev, top_idx, tm_buf, tc_buf, n_slots, k_used);
        true
    } else {
        false
    };
    if subprof {
        let _ = dev.sync();
    }
    let builder_ms = t_b.elapsed().as_secs_f64() * 1e3;
    let shared_tiles = match (&owned_tm_opt, &owned_tc_opt) {
        (Some(tm), Some(tc)) => Some((tm, tc)),
        _ => tile_scratch,
    };
    #[cfg(all(feature = "hip", target_os = "linux"))]
    if prebuilt
        && !draft_hi_only
        && batch >= 16
        && h.is_multiple_of(64)
        && d_ff.is_multiple_of(64)
        && let Some((tm_buf, tc_buf)) = shared_tiles
    {
        let gu_sc_stride = d_ff.div_ceil(4) * (h / 32);
        let gu_bp_stride = d_ff.div_ceil(4) * 4 * (h / 32) * 2;
        let dn_sc_stride = h.div_ceil(4) * (d_ff / 32);
        let dn_bp_stride = h.div_ceil(4) * 4 * (d_ff / 32) * 2;
        let n_exp_clamped = n_experts.clamp(1, MAX_EXPERTS_GPU);
        let max_tiles = (n_slots / 16 + n_exp_clamped).min(n_slots).max(1);
        let needed_slots = n_slots * h;
        let owned_slot_out;
        let slot_out = match slot_scratch {
            Some(s) if s.len >= needed_slots => s,
            _ => {
                owned_slot_out = dev.empty_f32(needed_slots);
                &owned_slot_out
            }
        };
        if crate::kernels::hiprtc::try_moe_forward_uprog24_wmma_i8(
            dev,
            gate_hi,
            gate_lo,
            gate_sc,
            up_hi,
            up_lo,
            up_sc,
            down_hi,
            down_lo,
            down_sc,
            x_rot,
            tm_buf,
            tc_buf,
            slot_out,
            batch,
            h,
            d_ff,
            k_used,
            max_tiles,
            gu_bp_stride,
            gu_sc_stride,
            dn_bp_stride,
            dn_sc_stride,
            alpha,
            limit,
            if use_oai { 1 } else { 0 },
        ) {
            let (has_shared, sh_buf) = match shared_out {
                Some(s) => (true, s),
                None => (false, out),
            };
            launch_moe_reduce_slots_with_shared(
                dev, slot_out, top_w, sh_buf, out, batch, h, k_used, has_shared,
            );
            return;
        }
    }
    let t_s1 = std::time::Instant::now();
    moe_stage1_uprog24_with_tiles(
        dev,
        gate_hi,
        gate_lo,
        gate_sc,
        up_hi,
        up_lo,
        up_sc,
        x_rot,
        top_idx,
        shared_tiles,
        prebuilt,
        s1_dst,
        batch,
        h,
        d_ff,
        k_used,
        if use_oai { 1 } else { 0 },
        alpha,
        limit,
        draft_hi_only,
        can_fuse,
    );
    if !can_fuse {
        crate::kernels::quant::fwht_rows_block32(
            dev,
            act_scratch,
            act_rot_scratch,
            batch * k_used * d_ff,
        );
    }
    if subprof {
        let _ = dev.sync();
    }
    let stage1_ms = t_s1.elapsed().as_secs_f64() * 1e3;
    let t_s2 = std::time::Instant::now();
    moe_stage2_uprog24_with_tiles(
        dev,
        down_hi,
        down_lo,
        down_sc,
        act_rot_scratch,
        top_idx,
        top_w,
        shared_out,
        slot_scratch,
        shared_tiles,
        prebuilt,
        out,
        batch,
        h,
        d_ff,
        k_used,
        draft_hi_only,
    );
    if subprof {
        let _ = dev.sync();
        let stage2_ms = t_s2.elapsed().as_secs_f64() * 1e3;
        let tiles16 = shared_tiles
            .and_then(|(_, tc)| dev.read_u32(tc).ok())
            .and_then(|v| v.first().copied())
            .unwrap_or(0);
        let seq = crate::kernels::moe::moe_subprofile_next_seq();
        eprintln!(
            "[moe-sub #{seq}] dq4 lvl=0 builder={builder_ms:.3} stage1={stage1_ms:.3} stage2={stage2_ms:.3} reduce=0.000 tiles16={tiles16} slots={n_slots}"
        );
    }
}
/// Zero-drain GPU MoE forward for `U_PROG24` (4.25 bpw) 3D packed experts.
#[allow(clippy::too_many_arguments)]
pub fn moe_forward_uprog24(
    dev: &Device,
    gate_hi: &GpuBuffer,
    gate_lo: &GpuBuffer,
    gate_sc: &GpuBuffer,
    up_hi: &GpuBuffer,
    up_lo: &GpuBuffer,
    up_sc: &GpuBuffer,
    down_hi: &GpuBuffer,
    down_lo: &GpuBuffer,
    down_sc: &GpuBuffer,
    x_rot: &GpuBuffer,
    top_idx: &GpuBuffer,
    top_w: &GpuBuffer,
    act_scratch: &GpuBuffer,
    act_rot_scratch: &GpuBuffer,
    shared_out: Option<&GpuBuffer>,
    out: &GpuBuffer,
    batch: usize,
    h: usize,
    d_ff: usize,
    k_used: usize,
    use_oai: bool,
    alpha: f32,
    limit: f32,
) {
    moe_forward_uprog24_ex(
        dev,
        gate_hi,
        gate_lo,
        gate_sc,
        up_hi,
        up_lo,
        up_sc,
        down_hi,
        down_lo,
        down_sc,
        x_rot,
        top_idx,
        top_w,
        act_scratch,
        act_rot_scratch,
        shared_out,
        None,
        None,
        out,
        batch,
        h,
        d_ff,
        k_used,
        use_oai,
        alpha,
        limit,
        false,
    );
}
/// Self-speculative `2.25 bpw` `plane_hi`-only MoE forward for `U_PROG24` (`2x` lower MoE bandwidth).
#[allow(clippy::too_many_arguments)]
pub fn moe_forward_uprog24_draft(
    dev: &Device,
    gate_hi: &GpuBuffer,
    gate_sc: &GpuBuffer,
    up_hi: &GpuBuffer,
    up_sc: &GpuBuffer,
    down_hi: &GpuBuffer,
    down_sc: &GpuBuffer,
    x_rot: &GpuBuffer,
    top_idx: &GpuBuffer,
    top_w: &GpuBuffer,
    act_scratch: &GpuBuffer,
    act_rot_scratch: &GpuBuffer,
    shared_out: Option<&GpuBuffer>,
    out: &GpuBuffer,
    batch: usize,
    h: usize,
    d_ff: usize,
    k_used: usize,
    use_oai: bool,
    alpha: f32,
    limit: f32,
) {
    moe_forward_uprog24_ex(
        dev,
        gate_hi,
        gate_hi,
        gate_sc,
        up_hi,
        up_hi,
        up_sc,
        down_hi,
        down_hi,
        down_sc,
        x_rot,
        top_idx,
        top_w,
        act_scratch,
        act_rot_scratch,
        shared_out,
        None,
        None,
        out,
        batch,
        h,
        d_ff,
        k_used,
        use_oai,
        alpha,
        limit,
        true,
    );
}
