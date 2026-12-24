use super::super::*;
use super::PackedMoeProf;
use crate::kernels::{Device, GpuBuffer, moe};
use crate::models::scratch::ExecutionScratch;

#[inline]
fn hiprtc_moe_enabled(dev: &Device) -> bool {
    #[cfg(all(feature = "hip", target_os = "linux"))]
    {
        std::env::var_os("DUBU_DEV_NO_HIPRTC_MOE").is_none()
            && crate::kernels::hiprtc::can_use_hiprtc_in_graph(dev)
    }
    #[cfg(not(all(feature = "hip", target_os = "linux")))]
    {
        let _ = dev;
        false
    }
}

pub(crate) fn packed_moe_supports_b1_blocksum(
    dev: &Device,
    gate: &PackedMoeProj,
    up: &PackedMoeProj,
    down: &PackedMoeProj,
) -> bool {
    dev.supports_native_dp4a
        && dev.supports_f16
        && dev.plane_size_min >= 16
        && match (gate, up, down) {
            (
                PackedMoeProj::UProg24 {
                    plane_hi: g_hi,
                    plane_lo: g_lo,
                    ..
                },
                PackedMoeProj::UProg24 {
                    plane_hi: u_hi,
                    plane_lo: u_lo,
                    ..
                },
                PackedMoeProj::UProg24 {
                    plane_hi: d_hi,
                    plane_lo: d_lo,
                    ..
                },
            ) => {
                g_hi.len.is_multiple_of(2)
                    && g_lo.len.is_multiple_of(2)
                    && u_hi.len.is_multiple_of(2)
                    && u_lo.len.is_multiple_of(2)
                    && d_hi.len.is_multiple_of(2)
                    && d_lo.len.is_multiple_of(2)
            }
            (
                PackedMoeProj::U3Sliced {
                    plane_b2: g_b2,
                    plane_b1: g_b1,
                    ..
                },
                PackedMoeProj::U3Sliced {
                    plane_b2: u_b2,
                    plane_b1: u_b1,
                    ..
                },
                PackedMoeProj::U3Sliced {
                    plane_b2: d_b2,
                    plane_b1: d_b1,
                    ..
                },
            ) => {
                dev.has_fixed_plane_dim(32)
                    && (std::env::var_os("DUBU_MOE_S1_DP4A").is_some() || hiprtc_moe_enabled(dev))
                    && g_b2.len.is_multiple_of(4)
                    && g_b1.len.is_multiple_of(4)
                    && u_b2.len.is_multiple_of(4)
                    && u_b1.len.is_multiple_of(4)
                    && d_b2.len.is_multiple_of(4)
                    && d_b1.len.is_multiple_of(4)
            }
            (
                PackedMoeProj::U2I8 { plane_b2: g_b2, .. },
                PackedMoeProj::U2I8 { plane_b2: u_b2, .. },
                PackedMoeProj::U2I8 { plane_b2: d_b2, .. },
            ) => {
                dev.has_fixed_plane_dim(32)
                    && (std::env::var_os("DUBU_MOE_S1_DP4A").is_some() || hiprtc_moe_enabled(dev))
                    && g_b2.len.is_multiple_of(4)
                    && u_b2.len.is_multiple_of(4)
                    && d_b2.len.is_multiple_of(4)
            }
            _ => false,
        }
}
#[allow(clippy::too_many_arguments)]
pub(crate) fn try_moe_forward_b1_blocksum(
    dev: &Device,
    gate: &PackedMoeProj,
    up: &PackedMoeProj,
    down: &PackedMoeProj,
    x_q8_qs: &GpuBuffer,
    x_q8_scales: &GpuBuffer,
    x_q8_sums: &GpuBuffer,
    top_idx: &GpuBuffer,
    top_w: &GpuBuffer,
    shared_out: Option<&GpuBuffer>,
    shared_gate: Option<&GpuBuffer>,
    out_buf: &GpuBuffer,
    scratch: &ExecutionScratch,
    in_dim: usize,
    d_ff_local: usize,
    k_used: usize,
    alpha: f32,
    limit: f32,
    act_type: u32,
) -> bool {
    try_moe_forward_b1_blocksum_prof(
        dev,
        gate,
        up,
        down,
        x_q8_qs,
        x_q8_scales,
        x_q8_sums,
        top_idx,
        top_idx,
        top_w,
        shared_out,
        shared_gate,
        out_buf,
        scratch,
        in_dim,
        d_ff_local,
        k_used,
        alpha,
        limit,
        act_type,
        None,
    )
}
#[allow(clippy::too_many_arguments)]
pub(crate) fn try_moe_forward_b1_blocksum_prof(
    dev: &Device,
    gate: &PackedMoeProj,
    up: &PackedMoeProj,
    down: &PackedMoeProj,
    x_q8_qs: &GpuBuffer,
    x_q8_scales: &GpuBuffer,
    x_q8_sums: &GpuBuffer,
    top_idx: &GpuBuffer,
    down_idx: &GpuBuffer,
    top_w: &GpuBuffer,
    shared_out: Option<&GpuBuffer>,
    shared_gate: Option<&GpuBuffer>,
    out_buf: &GpuBuffer,
    scratch: &ExecutionScratch,
    in_dim: usize,
    d_ff_local: usize,
    k_used: usize,
    alpha: f32,
    limit: f32,
    act_type: u32,
    moe_prof: Option<&mut PackedMoeProf>,
) -> bool {
    if !dev.supports_native_dp4a
        || !dev.supports_f16
        || dev.plane_size_min < 16
        || k_used == 0
        || !in_dim.is_multiple_of(32)
        || !d_ff_local.is_multiple_of(32)
        || x_q8_qs.len < (in_dim / 4).next_multiple_of(4)
        || x_q8_scales.len < in_dim / 32
        || x_q8_sums.len < in_dim / 32
        || scratch.q4_moe_act_qs.len < (k_used * d_ff_local / 4).next_multiple_of(4)
        || scratch.q4_moe_act_sc.len < k_used * d_ff_local / 32
        || scratch.moe_act_q8_sums.len < k_used * d_ff_local / 32
    {
        return false;
    }
    match (gate, up, down) {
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
            PackedMoeProj::UProg24 {
                plane_hi: d_hi,
                plane_lo: d_lo,
                scales: d_sc,
                ..
            },
        ) if g_hi.len.is_multiple_of(2)
            && g_lo.len.is_multiple_of(2)
            && u_hi.len.is_multiple_of(2)
            && u_lo.len.is_multiple_of(2)
            && d_hi.len.is_multiple_of(2)
            && d_lo.len.is_multiple_of(2) =>
        {
            moe::moe_forward_uprog24_q8_1_blocksum_indexed(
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
                x_q8_qs,
                x_q8_scales,
                x_q8_sums,
                top_idx,
                down_idx,
                top_w,
                &scratch.q4_moe_act_qs,
                &scratch.q4_moe_act_sc,
                &scratch.moe_act_q8_sums,
                shared_out,
                shared_gate,
                out_buf,
                1,
                in_dim,
                d_ff_local,
                k_used,
                alpha,
                limit,
                act_type,
            );
            true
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
            PackedMoeProj::U3Sliced {
                plane_b2: d_b2,
                plane_b1: d_b1,
                scales: d_sc,
                ..
            },
        ) if dev.has_fixed_plane_dim(32)
            && (std::env::var_os("DUBU_MOE_S1_DP4A").is_some() || hiprtc_moe_enabled(dev))
            && g_b2.len.is_multiple_of(4)
            && g_b1.len.is_multiple_of(4)
            && u_b2.len.is_multiple_of(4)
            && u_b1.len.is_multiple_of(4)
            && d_b2.len.is_multiple_of(4)
            && d_b1.len.is_multiple_of(4) =>
        {
            if let Some(prof) = moe_prof {
                let t1 = std::time::Instant::now();
                moe::moe_stage1_u3_sliced_dp4a_q8_1_blocksum(
                    dev,
                    g_b2,
                    g_b1,
                    g_sc,
                    u_b2,
                    u_b1,
                    u_sc,
                    x_q8_qs,
                    x_q8_scales,
                    x_q8_sums,
                    top_idx,
                    &scratch.q4_moe_act_qs,
                    &scratch.q4_moe_act_sc,
                    &scratch.moe_act_q8_sums,
                    1,
                    in_dim,
                    d_ff_local,
                    k_used,
                    alpha,
                    limit,
                    act_type,
                );
                let _ = dev.sync();
                prof.moe_s1_ms += t1.elapsed().as_secs_f64() * 1e3;
                let t2 = std::time::Instant::now();
                moe::moe_stage2_u3_sliced_q8_1_blocksum(
                    dev,
                    d_b2,
                    d_b1,
                    d_sc,
                    &scratch.q4_moe_act_qs,
                    &scratch.q4_moe_act_sc,
                    &scratch.moe_act_q8_sums,
                    down_idx,
                    top_w,
                    shared_out,
                    shared_gate,
                    out_buf,
                    1,
                    in_dim,
                    d_ff_local,
                    k_used,
                );
                let _ = dev.sync();
                prof.moe_s2_ms += t2.elapsed().as_secs_f64() * 1e3;
            } else {
                moe::moe_forward_u3_sliced_q8_1_blocksum(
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
                    x_q8_qs,
                    x_q8_scales,
                    x_q8_sums,
                    top_idx,
                    top_w,
                    &scratch.q4_moe_act_qs,
                    &scratch.q4_moe_act_sc,
                    &scratch.moe_act_q8_sums,
                    shared_out,
                    shared_gate,
                    out_buf,
                    1,
                    in_dim,
                    d_ff_local,
                    k_used,
                    alpha,
                    limit,
                    act_type,
                );
            }
            true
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
            PackedMoeProj::U2I8 {
                plane_b2: d_b2,
                scales: d_sc,
                ..
            },
        ) if dev.has_fixed_plane_dim(32)
            && (std::env::var_os("DUBU_MOE_S1_DP4A").is_some() || hiprtc_moe_enabled(dev))
            && g_b2.len.is_multiple_of(4)
            && u_b2.len.is_multiple_of(4)
            && d_b2.len.is_multiple_of(4) =>
        {
            if let Some(prof) = moe_prof {
                let t1 = std::time::Instant::now();
                moe::moe_stage1_u2_i8_dp4a_q8_1_blocksum(
                    dev,
                    g_b2,
                    g_sc,
                    u_b2,
                    u_sc,
                    x_q8_qs,
                    x_q8_scales,
                    x_q8_sums,
                    top_idx,
                    &scratch.q4_moe_act_qs,
                    &scratch.q4_moe_act_sc,
                    &scratch.moe_act_q8_sums,
                    1,
                    in_dim,
                    d_ff_local,
                    k_used,
                    alpha,
                    limit,
                    act_type,
                );
                let _ = dev.sync();
                prof.moe_s1_ms += t1.elapsed().as_secs_f64() * 1e3;
                let t2 = std::time::Instant::now();
                moe::moe_stage2_u2_i8_q8_1_blocksum(
                    dev,
                    d_b2,
                    d_sc,
                    &scratch.q4_moe_act_qs,
                    &scratch.q4_moe_act_sc,
                    &scratch.moe_act_q8_sums,
                    down_idx,
                    top_w,
                    shared_out,
                    shared_gate,
                    out_buf,
                    1,
                    in_dim,
                    d_ff_local,
                    k_used,
                );
                let _ = dev.sync();
                prof.moe_s2_ms += t2.elapsed().as_secs_f64() * 1e3;
            } else {
                moe::moe_forward_u2_i8_q8_1_blocksum(
                    dev,
                    g_b2,
                    g_sc,
                    u_b2,
                    u_sc,
                    d_b2,
                    d_sc,
                    x_q8_qs,
                    x_q8_scales,
                    x_q8_sums,
                    top_idx,
                    top_w,
                    &scratch.q4_moe_act_qs,
                    &scratch.q4_moe_act_sc,
                    &scratch.moe_act_q8_sums,
                    shared_out,
                    shared_gate,
                    out_buf,
                    1,
                    in_dim,
                    d_ff_local,
                    k_used,
                    alpha,
                    limit,
                    act_type,
                );
            }
            true
        }
        _ => false,
    }
}
