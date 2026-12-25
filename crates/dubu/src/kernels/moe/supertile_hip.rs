//! Qwen4 MoE prefill "expert super-tile" dispatch (HIPRTC fast path).
//!
//! Opt-in via `DUBU_QWEN4_MOE_SUPERTILE=<level>`:
//!   0: legacy path (default)
//!   1: parallel super-tile + legacy tile16 metadata builder only (legacy WMMA kernels)
//!   2: + HIPRTC super-tile stage 1 (gate+up+SwiGLU+FWHT-32), legacy stage 2
//!   3: + HIPRTC super-tile stage 2 (DQ4 and DQ3 down_proj), fused reduce
//!
//! `DUBU_QWEN4_MOE_SUB_PROFILE=1` enables synced per-sub-stage timers printed to stderr
//! (`[moe-sub ...]`), used for the wave-3 diagnostic phase.

use crate::kernels::backend::{Device, GpuBuffer};
use std::sync::OnceLock;
use std::sync::atomic::{AtomicU64, Ordering};
#[cfg(all(feature = "hip", target_os = "linux"))]
use std::time::Instant;

#[cfg(all(feature = "hip", target_os = "linux"))]
const SUPER_META_STRIDE: usize = 68;
#[cfg(all(feature = "hip", target_os = "linux"))]
const LEGACY_META_STRIDE: usize = 34;

/// Cached `DUBU_QWEN4_MOE_SUPERTILE` level (0..=3).
pub fn qwen4_supertile_level() -> u8 {
    static LEVEL: OnceLock<u8> = OnceLock::new();
    *LEVEL.get_or_init(|| {
        std::env::var("DUBU_QWEN4_MOE_SUPERTILE")
            .ok()
            .and_then(|s| s.trim().parse::<u8>().ok())
            .unwrap_or(0)
            .min(3)
    })
}

/// Cached `DUBU_QWEN4_MOE_SUB_PROFILE` flag.
pub fn moe_subprofile_enabled() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| std::env::var_os("DUBU_QWEN4_MOE_SUB_PROFILE").is_some())
}

static SUBPROFILE_SEQ: AtomicU64 = AtomicU64::new(0);

/// Monotonic sequence number for `[moe-sub]` diagnostic lines.
pub fn moe_subprofile_next_seq() -> u64 {
    SUBPROFILE_SEQ.fetch_add(1, Ordering::Relaxed)
}

#[cfg(all(feature = "hip", target_os = "linux"))]
fn supertile_eligible(
    dev: &Device,
    batch: usize,
    h: usize,
    d_ff: usize,
    k_used: usize,
    n_experts: usize,
) -> bool {
    dev.supports_cmma_f16_f32
        && dev.profile.plane_dim == 32
        && batch >= super::moe_wmma_min_batch()
        && k_used > 0
        && (1..=512).contains(&n_experts)
        && h.is_multiple_of(128)
        && d_ff.is_multiple_of(128)
}

#[cfg(all(feature = "hip", target_os = "linux"))]
fn max_tiles_super(n_slots: usize, n_experts: usize) -> usize {
    (n_experts + n_slots / 32).min(n_slots).max(1)
}

#[cfg(all(feature = "hip", target_os = "linux"))]
fn max_tiles_legacy(n_slots: usize, n_experts: usize) -> usize {
    let ne = n_experts.min(512);
    (n_slots / 16 + ne).min(n_slots).max(1)
}

#[cfg(all(feature = "hip", target_os = "linux"))]
#[allow(clippy::too_many_arguments)]
fn meta_buffers_ok(
    n_slots: usize,
    n_experts: usize,
    super_meta: &GpuBuffer,
    super_count: &GpuBuffer,
    legacy_meta: &GpuBuffer,
    legacy_count: &GpuBuffer,
    act_rot: &GpuBuffer,
    act_len: usize,
    x_rot: Option<(&GpuBuffer, usize)>,
) -> bool {
    let max_super = max_tiles_super(n_slots, n_experts);
    let max_legacy = max_tiles_legacy(n_slots, n_experts);
    super_meta.len >= max_super * SUPER_META_STRIDE
        && super_count.len >= 1
        && legacy_meta.len >= max_legacy * LEGACY_META_STRIDE
        && legacy_count.len >= 1
        && act_rot.len >= act_len
        && x_rot.is_none_or(|(b, n)| b.len >= n)
}

/// Qwen4 DQ4 (UProg24 gate/up + UProg24 down) routed MoE forward with super-tiles.
/// Returns `false` if the path is unavailable or ineligible (caller falls back to legacy).
#[allow(clippy::too_many_arguments)]
#[cfg_attr(
    not(all(feature = "hip", target_os = "linux")),
    allow(unused_variables)
)]
pub fn qwen4_dq4_moe_forward_supertile(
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
    act_rot_scratch: &GpuBuffer,
    slot_scratch: Option<&GpuBuffer>,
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
        dq4_supertile_impl(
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
            act_rot_scratch,
            slot_scratch,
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
fn dq4_supertile_impl(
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
    act_rot_scratch: &GpuBuffer,
    slot_scratch: Option<&GpuBuffer>,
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
    let n_slots = batch * k_used;
    if !meta_buffers_ok(
        n_slots,
        n_experts,
        super_meta,
        super_count,
        legacy_meta,
        legacy_count,
        act_rot_scratch,
        n_slots * d_ff,
        Some((x_rot, n_slots * h)),
    ) {
        return false;
    }
    let max_super = max_tiles_super(n_slots, n_experts);
    let gu_bp_stride = d_ff.div_ceil(4) * 4 * (h / 32) * 2;
    let dn_bp_stride = h.div_ceil(4) * 4 * (d_ff / 32) * 2;
    let dn_sc_stride = h.div_ceil(4) * (d_ff / 32);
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

    let stage1_ms;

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
            8,
            gu_bp_stride,
            gu_sc_stride,
            max_super,
        ) {
            return false;
        }
    } else {
        super::moe_stage1_uprog24_with_tiles(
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
    stage1_ms = t_s1.elapsed().as_secs_f64() * 1e3;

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
        let t_s2 = Instant::now();
        if !hiprtc::try_moe_supertile_stage2_uprog24(
            dev,
            down_hi,
            down_lo,
            down_sc,
            act_rot_scratch,
            super_meta,
            super_count,
            slot_out,
            h,
            d_ff,
            k_used,
            16,
            dn_bp_stride,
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
        super::router::launch_moe_reduce_slots_with_shared(
            dev, slot_out, top_w, out, out, batch, h, k_used, false,
        );
        if subprof {
            let _ = dev.sync();
        }
        reduce_ms = t_r.elapsed().as_secs_f64() * 1e3;
    } else {
        let t_s2 = Instant::now();
        super::moe_stage2_uprog24_with_tiles(
            dev,
            down_hi,
            down_lo,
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
            false,
        );
        if subprof {
            let _ = dev.sync();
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
            "[moe-sub #{seq}] dq4 lvl={level} builder={builder_ms:.3} stage1={stage1_ms:.3} stage2={stage2_ms:.3} reduce={reduce_ms:.3} supertiles={sc} tiles16={lc} slots={n_slots}"
        );
    }
    true
}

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
        n_slots,
        n_experts,
        super_meta,
        super_count,
        legacy_meta,
        legacy_count,
        act_rot_scratch,
        n_slots * d_ff,
        Some((x_rot, n_slots * h)),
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
            8,
            gu_bp_stride,
            gu_sc_stride,
            max_super,
        ) {
            return false;
        }
    } else {
        super::moe_stage1_uprog24_with_tiles(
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
            16,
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
        super::router::launch_moe_reduce_slots_with_shared(
            dev, slot_out, top_w, out, out, batch, h, k_used, false,
        );
        if subprof {
            let _ = dev.sync();
        }
        reduce_ms = t_r.elapsed().as_secs_f64() * 1e3;
    } else {
        let t_s2 = Instant::now();
        let ok = super::moe_stage2_u3_sliced_grouped_wmma(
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
