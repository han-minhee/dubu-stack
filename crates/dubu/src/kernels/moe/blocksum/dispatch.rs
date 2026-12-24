use super::super::*;
use super::{
    moe_down_rp_dp4a_blocksum_kernel, moe_down_rq_dp4a_blocksum_kernel,
    moe_down_weighted_uprog24_blocksum_dp4a_rp_kernel, moe_gate_up_swiglu_rq_dp4a_blocksum_kernel,
    moe_gate_up_swiglu_uprog24_blocksum_dp4a_kernel,
};
use crate::kernels::backend::{Device, GpuBuffer};
use crate::kernels::quant::rp_dp4a_grid;

/// Fused Stage-1+Stage-2 `dp4a + Q8_1_BlockSum` forward for `U_PROG24` MoE (`batch >= 1`).
#[allow(clippy::too_many_arguments)]
pub fn moe_forward_uprog24_q8_1_blocksum(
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
    x_q8_sums: &GpuBuffer,
    top_idx: &GpuBuffer,
    top_w: &GpuBuffer,
    act_q8_qs: &GpuBuffer,
    act_q8_scales: &GpuBuffer,
    act_q8_sums: &GpuBuffer,
    shared_out: Option<&GpuBuffer>,
    shared_gate: Option<&GpuBuffer>,
    out: &GpuBuffer,
    batch: usize,
    h: usize,
    d_ff: usize,
    k_used: usize,
    alpha: f32,
    limit: f32,
    act_type: u32,
) {
    moe_forward_uprog24_q8_1_blocksum_indexed(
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
        x_q8_qs,
        x_q8_scales,
        x_q8_sums,
        top_idx,
        top_idx,
        top_w,
        act_q8_qs,
        act_q8_scales,
        act_q8_sums,
        shared_out,
        shared_gate,
        out,
        batch,
        h,
        d_ff,
        k_used,
        alpha,
        limit,
        act_type,
    );
}

/// Use separate expert indices when host staging compacts the gate/up
/// and down projections independently. Both arrays follow routing slot order.
#[allow(clippy::too_many_arguments)]
pub fn moe_forward_uprog24_q8_1_blocksum_indexed(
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
    x_q8_sums: &GpuBuffer,
    top_idx: &GpuBuffer,
    down_idx: &GpuBuffer,
    top_w: &GpuBuffer,
    act_q8_qs: &GpuBuffer,
    act_q8_scales: &GpuBuffer,
    act_q8_sums: &GpuBuffer,
    shared_out: Option<&GpuBuffer>,
    shared_gate: Option<&GpuBuffer>,
    out: &GpuBuffer,
    batch: usize,
    h: usize,
    d_ff: usize,
    k_used: usize,
    alpha: f32,
    limit: f32,
    act_type: u32,
) {
    if batch == 0 || k_used == 0 {
        return;
    }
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
        "moe_forward_uprog24_q8_1_blocksum requires h%32==0, d_ff%32==0, plane_size_min>=16, vec2 weights, vec4 q8_1"
    );
    let gu_bp_v2_stride = d_ff.div_ceil(4) * 4 * (h / 32);
    let gu_sc_stride = d_ff.div_ceil(4) * (h / 32);
    let dn_bp_v2_stride = h.div_ceil(4) * 4 * (d_ff / 32);
    let dn_sc_stride = h.div_ceil(4) * (d_ff / 32);
    let (has_shared, sh_buf) = match shared_out {
        Some(s) => (true, s),
        None => (false, out),
    };
    let (has_shared_gate, sh_gate_buf) = match shared_gate {
        Some(g) => (true, g),
        None => (false, top_w),
    };
    let s1_cdim = if dev.profile.plane_dim >= 32 {
        dev.cube_dim_1d(256).max(32)
    } else {
        128
    };
    let row_pairs = h.div_ceil(2);
    let (s2_cdim, s2_cx, _) = rp_dp4a_grid(dev, row_pairs);
    let pair_two = dev.has_fixed_plane_dim(32) && (d_ff / 32) == 16 && k_used.is_multiple_of(2);
    #[cfg(all(feature = "hip", target_os = "linux"))]
    if std::env::var_os("DUBU_DEV_NO_HIPRTC_MOE").is_none()
        && crate::kernels::hiprtc::try_moe_stage1_uprog24_sdot4(
            dev,
            gate_hi,
            gate_lo,
            gate_sc,
            up_hi,
            up_lo,
            up_sc,
            x_q8_qs,
            x_q8_scales,
            x_q8_sums,
            top_idx,
            act_q8_qs,
            act_q8_scales,
            act_q8_sums,
            batch,
            h,
            d_ff,
            k_used,
            gu_bp_v2_stride,
            gu_sc_stride,
            alpha,
            limit,
            act_type,
        )
        && crate::kernels::hiprtc::try_moe_stage2_uprog24_sdot4(
            dev,
            down_hi,
            down_lo,
            down_sc,
            act_q8_qs,
            act_q8_scales,
            act_q8_sums,
            down_idx,
            top_w,
            sh_buf,
            sh_gate_buf,
            out,
            batch,
            h,
            d_ff,
            k_used,
            dn_bp_v2_stride,
            dn_sc_stride,
            has_shared,
            has_shared_gate,
        )
    {
        return;
    }
    unsafe {
        moe_gate_up_swiglu_uprog24_blocksum_dp4a_kernel::launch_unchecked(
            &dev.client,
            CubeCount::Static(d_ff.div_ceil(32) as u32, (batch * k_used) as u32, 1),
            CubeDim::new_1d(s1_cdim),
            gate_hi.as_vec2_arg(),
            gate_lo.as_vec2_arg(),
            gate_sc.as_arg(),
            up_hi.as_vec2_arg(),
            up_lo.as_vec2_arg(),
            up_sc.as_arg(),
            x_q8_qs.as_vec4_arg(),
            x_q8_scales.as_arg(),
            x_q8_sums.as_arg(),
            top_idx.as_arg(),
            act_q8_qs.as_arg(),
            act_q8_scales.as_arg(),
            act_q8_sums.as_arg(),
            act_q8_scales.as_arg(),
            d_ff as u32,
            h as u32,
            k_used as u32,
            gu_bp_v2_stride as u32,
            gu_sc_stride as u32,
            alpha,
            limit,
            act_type,
            false,
        );
        moe_down_weighted_uprog24_blocksum_dp4a_rp_kernel::launch_unchecked(
            &dev.client,
            CubeCount::Static(s2_cx, 1, batch as u32),
            CubeDim::new_1d(s2_cdim),
            down_hi.as_vec2_arg(),
            down_lo.as_vec2_arg(),
            down_sc.as_arg(),
            act_q8_qs.as_vec4_arg(),
            act_q8_scales.as_arg(),
            act_q8_sums.as_arg(),
            down_idx.as_arg(),
            top_w.as_arg(),
            sh_buf.as_arg(),
            sh_gate_buf.as_arg(),
            out.as_arg(),
            h as u32,
            d_ff as u32,
            k_used as u32,
            dn_bp_v2_stride as u32,
            dn_sc_stride as u32,
            has_shared,
            has_shared_gate,
            pair_two,
        );
    }
    dev.record_launch();
    dev.record_launch();
}
/// Standalone Stage-1 `U_PROG24` `dp4a + Q8_1_BlockSum` emitting rotated FP32 activations
/// (`FWHT_32`) into `act_rot_f32` for mixed `DQ4 gate/up + DQ3/DQ2 down` MoE layers.
#[allow(clippy::too_many_arguments)]
pub fn moe_stage1_uprog24_q8_1_blocksum_f32_rot(
    dev: &Device,
    gate_hi: &GpuBuffer,
    gate_lo: &GpuBuffer,
    gate_sc: &GpuBuffer,
    up_hi: &GpuBuffer,
    up_lo: &GpuBuffer,
    up_sc: &GpuBuffer,
    x_q8_qs: &GpuBuffer,
    x_q8_scales: &GpuBuffer,
    x_q8_sums: &GpuBuffer,
    top_idx: &GpuBuffer,
    act_rot_f32: &GpuBuffer,
    batch: usize,
    h: usize,
    d_ff: usize,
    k_used: usize,
    alpha: f32,
    limit: f32,
    act_type: u32,
) {
    if batch == 0 || k_used == 0 {
        return;
    }
    assert!(
        dev.has_fixed_plane_dim(32)
            && h.is_multiple_of(32)
            && d_ff.is_multiple_of(32)
            && gate_hi.len.is_multiple_of(2)
            && gate_lo.len.is_multiple_of(2)
            && up_hi.len.is_multiple_of(2)
            && up_lo.len.is_multiple_of(2)
            && x_q8_qs.len.is_multiple_of(4),
        "moe_stage1_uprog24_q8_1_blocksum_f32_rot requires fixed Wave32, h%32==0, d_ff%32==0, vec2 weights, vec4 q8_1"
    );
    let gu_bp_v2_stride = d_ff.div_ceil(4) * 4 * (h / 32);
    let gu_sc_stride = d_ff.div_ceil(4) * (h / 32);
    let s1_cdim = dev.cube_dim_1d(256).max(32);
    unsafe {
        moe_gate_up_swiglu_uprog24_blocksum_dp4a_kernel::launch_unchecked(
            &dev.client,
            CubeCount::Static(d_ff.div_ceil(32) as u32, (batch * k_used) as u32, 1),
            CubeDim::new_1d(s1_cdim),
            gate_hi.as_vec2_arg(),
            gate_lo.as_vec2_arg(),
            gate_sc.as_arg(),
            up_hi.as_vec2_arg(),
            up_lo.as_vec2_arg(),
            up_sc.as_arg(),
            x_q8_qs.as_vec4_arg(),
            x_q8_scales.as_arg(),
            x_q8_sums.as_arg(),
            top_idx.as_arg(),
            top_idx.as_arg(),
            act_rot_f32.as_arg(),
            top_idx.as_arg(),
            act_rot_f32.as_arg(),
            d_ff as u32,
            h as u32,
            k_used as u32,
            gu_bp_v2_stride as u32,
            gu_sc_stride as u32,
            alpha,
            limit,
            act_type,
            true,
        );
    }
    dev.record_launch();
}
/// Standalone Stage-2 `U_PROG24` `dp4a + Q8_1_BlockSum` weighted MoE down-projection.
#[allow(clippy::too_many_arguments)]
pub fn moe_stage2_uprog24_q8_1_blocksum(
    dev: &Device,
    down_hi: &GpuBuffer,
    down_lo: &GpuBuffer,
    down_sc: &GpuBuffer,
    act_q8_qs: &GpuBuffer,
    act_q8_scales: &GpuBuffer,
    act_q8_sums: &GpuBuffer,
    top_idx: &GpuBuffer,
    top_w: &GpuBuffer,
    shared_out: Option<&GpuBuffer>,
    shared_gate: Option<&GpuBuffer>,
    out: &GpuBuffer,
    batch: usize,
    h: usize,
    d_ff: usize,
    k_used: usize,
) {
    if batch == 0 || k_used == 0 {
        return;
    }
    assert!(
        h.is_multiple_of(32)
            && d_ff.is_multiple_of(32)
            && dev.plane_size_min >= 16
            && down_hi.len.is_multiple_of(2)
            && down_lo.len.is_multiple_of(2)
            && act_q8_qs.len.is_multiple_of(4),
        "moe_stage2_uprog24_q8_1_blocksum requires h%32==0, d_ff%32==0, plane_size_min>=16, vec2 weights, vec4 q8_1"
    );
    let dn_bp_v2_stride = h.div_ceil(4) * 4 * (d_ff / 32);
    let dn_sc_stride = h.div_ceil(4) * (d_ff / 32);
    let (has_shared, sh_buf) = match shared_out {
        Some(s) => (true, s),
        None => (false, out),
    };
    let (has_shared_gate, sh_gate_buf) = match shared_gate {
        Some(g) => (true, g),
        None => (false, top_w),
    };
    let row_pairs = h.div_ceil(2);
    let (s2_cdim, s2_cx, _) = rp_dp4a_grid(dev, row_pairs);
    let pair_two = dev.has_fixed_plane_dim(32) && (d_ff / 32) == 16 && k_used.is_multiple_of(2);
    #[cfg(all(feature = "hip", target_os = "linux"))]
    if std::env::var_os("DUBU_DEV_NO_HIPRTC_MOE").is_none()
        && crate::kernels::hiprtc::try_moe_stage2_uprog24_sdot4(
            dev,
            down_hi,
            down_lo,
            down_sc,
            act_q8_qs,
            act_q8_scales,
            act_q8_sums,
            top_idx,
            top_w,
            sh_buf,
            sh_gate_buf,
            out,
            batch,
            h,
            d_ff,
            k_used,
            dn_bp_v2_stride,
            dn_sc_stride,
            has_shared,
            has_shared_gate,
        )
    {
        return;
    }
    unsafe {
        moe_down_weighted_uprog24_blocksum_dp4a_rp_kernel::launch_unchecked(
            &dev.client,
            CubeCount::Static(s2_cx, 1, batch as u32),
            CubeDim::new_1d(s2_cdim),
            down_hi.as_vec2_arg(),
            down_lo.as_vec2_arg(),
            down_sc.as_arg(),
            act_q8_qs.as_vec4_arg(),
            act_q8_scales.as_arg(),
            act_q8_sums.as_arg(),
            top_idx.as_arg(),
            top_w.as_arg(),
            sh_buf.as_arg(),
            sh_gate_buf.as_arg(),
            out.as_arg(),
            h as u32,
            d_ff as u32,
            k_used as u32,
            dn_bp_v2_stride as u32,
            dn_sc_stride as u32,
            has_shared,
            has_shared_gate,
            pair_two,
        );
    }
    dev.record_launch();
}
#[allow(clippy::too_many_arguments)]
pub(crate) fn moe_stage2_rp_q8_1_blocksum_inner(
    dev: &Device,
    down_b2: &GpuBuffer,
    down_b1: &GpuBuffer,
    down_sc: &GpuBuffer,
    act_q8_qs: &GpuBuffer,
    act_q8_scales: &GpuBuffer,
    act_q8_sums: &GpuBuffer,
    top_idx: &GpuBuffer,
    top_w: &GpuBuffer,
    shared_out: Option<&GpuBuffer>,
    shared_gate: Option<&GpuBuffer>,
    out: &GpuBuffer,
    batch: usize,
    h: usize,
    d_ff: usize,
    k_used: usize,
    has_b1: bool,
) {
    if batch == 0 || k_used == 0 {
        return;
    }
    assert!(
        h.is_multiple_of(32)
            && d_ff.is_multiple_of(32)
            && dev.plane_size_min >= 16
            && down_b2.len.is_multiple_of(2)
            && (!has_b1 || down_b1.len.is_multiple_of(2))
            && act_q8_qs.len.is_multiple_of(4),
        "moe_stage2_rp_q8_1_blocksum requires h%32==0, d_ff%32==0, plane_size_min>=16, vec2/vec4 alignment"
    );
    let dn_sc_stride = h.div_ceil(4) * (d_ff / 32);
    let (has_shared, sh_buf) = match shared_out {
        Some(s) => (true, s),
        None => (false, out),
    };
    let (has_shared_gate, sh_gate_buf) = match shared_gate {
        Some(g) => (true, g),
        None => (false, top_w),
    };
    if down_b2.len.is_multiple_of(4) && (!has_b1 || down_b1.len.is_multiple_of(4)) {
        #[cfg(all(feature = "hip", target_os = "linux"))]
        if std::env::var_os("DUBU_DEV_NO_HIPRTC_MOE").is_none()
            && crate::kernels::hiprtc::try_moe_stage2_u3_u2_sdot4(
                dev,
                down_b2,
                down_b1,
                down_sc,
                act_q8_qs,
                act_q8_scales,
                act_q8_sums,
                top_idx,
                top_w,
                sh_buf,
                sh_gate_buf,
                out,
                batch,
                h,
                d_ff,
                k_used,
                dn_sc_stride * 2,
                if has_b1 { dn_sc_stride } else { 0 },
                dn_sc_stride,
                has_b1,
                has_shared,
                has_shared_gate,
            )
        {
            return;
        }
    }
    if down_b2.len.is_multiple_of(4)
        && (!has_b1 || down_b1.len.is_multiple_of(4))
        && std::env::var_os("DUBU_MOE_S2_RQ").is_some()
    {
        let dn_b1_v4_stride = if has_b1 { dn_sc_stride } else { 0 };
        let dn_b2_v4_stride = dn_sc_stride * 2;
        let row_quads = h.div_ceil(4);
        let plane_dim = dev.profile.plane_dim.max(1);
        let cdim = dev.cube_dim_1d(128).max(plane_dim);
        let planes_per_cube = (cdim / plane_dim).max(1);
        let total_cubes = (row_quads as u32).div_ceil(planes_per_cube).max(1);
        let cubes_y = total_cubes.div_ceil(65535).max(1);
        let cubes_x = total_cubes.div_ceil(cubes_y).min(65535).max(1);
        unsafe {
            moe_down_rq_dp4a_blocksum_kernel::launch_unchecked(
                &dev.client,
                CubeCount::Static(cubes_x, cubes_y, batch as u32),
                CubeDim::new_1d(cdim),
                down_b2.as_vec4_arg(),
                down_b1.as_vec4_arg(),
                down_sc.as_arg(),
                act_q8_qs.as_vec4_arg(),
                act_q8_scales.as_arg(),
                act_q8_sums.as_arg(),
                top_idx.as_arg(),
                top_w.as_arg(),
                sh_buf.as_arg(),
                sh_gate_buf.as_arg(),
                out.as_arg(),
                h as u32,
                d_ff as u32,
                k_used as u32,
                dn_b2_v4_stride as u32,
                dn_b1_v4_stride as u32,
                dn_sc_stride as u32,
                cubes_x,
                has_b1,
                has_shared,
                has_shared_gate,
            );
        }
        dev.record_launch();
        return;
    }
    let dn_b1_v2_stride = if has_b1 { dn_sc_stride * 2 } else { 0 };
    let dn_b2_v2_stride = dn_sc_stride * 4;
    let row_pairs = h.div_ceil(2);
    let (s2_cdim, s2_cx, s2_cy) = rp_dp4a_grid(dev, row_pairs);
    assert_eq!(s2_cy, 1, "moe_stage2_rp_q8_1_blocksum expects s2_cy == 1");
    unsafe {
        moe_down_rp_dp4a_blocksum_kernel::launch_unchecked(
            &dev.client,
            CubeCount::Static(s2_cx, 1, batch as u32),
            CubeDim::new_1d(s2_cdim),
            down_b2.as_vec2_arg(),
            down_b1.as_vec2_arg(),
            down_sc.as_arg(),
            act_q8_qs.as_vec4_arg(),
            act_q8_scales.as_arg(),
            act_q8_sums.as_arg(),
            top_idx.as_arg(),
            top_w.as_arg(),
            sh_buf.as_arg(),
            sh_gate_buf.as_arg(),
            out.as_arg(),
            h as u32,
            d_ff as u32,
            k_used as u32,
            dn_b2_v2_stride as u32,
            dn_b1_v2_stride as u32,
            dn_sc_stride as u32,
            has_b1,
            has_shared,
            has_shared_gate,
        );
    }
    dev.record_launch();
}
/// Standalone Stage-2 Row-Pair `dp4a + Q8_1_BlockSum` down-projection for `U3_SLICED` (`3.25 bpw`).
#[allow(clippy::too_many_arguments)]
pub fn moe_stage2_u3_sliced_q8_1_blocksum(
    dev: &Device,
    down_b2: &GpuBuffer,
    down_b1: &GpuBuffer,
    down_sc: &GpuBuffer,
    act_q8_qs: &GpuBuffer,
    act_q8_scales: &GpuBuffer,
    act_q8_sums: &GpuBuffer,
    top_idx: &GpuBuffer,
    top_w: &GpuBuffer,
    shared_out: Option<&GpuBuffer>,
    shared_gate: Option<&GpuBuffer>,
    out: &GpuBuffer,
    batch: usize,
    h: usize,
    d_ff: usize,
    k_used: usize,
) {
    moe_stage2_rp_q8_1_blocksum_inner(
        dev,
        down_b2,
        down_b1,
        down_sc,
        act_q8_qs,
        act_q8_scales,
        act_q8_sums,
        top_idx,
        top_w,
        shared_out,
        shared_gate,
        out,
        batch,
        h,
        d_ff,
        k_used,
        true,
    );
}
/// Standalone Stage-2 Row-Pair `dp4a + Q8_1_BlockSum` down-projection for `U2_I8` (`2.25 bpw`).
#[allow(clippy::too_many_arguments)]
pub fn moe_stage2_u2_i8_q8_1_blocksum(
    dev: &Device,
    down_b2: &GpuBuffer,
    down_sc: &GpuBuffer,
    act_q8_qs: &GpuBuffer,
    act_q8_scales: &GpuBuffer,
    act_q8_sums: &GpuBuffer,
    top_idx: &GpuBuffer,
    top_w: &GpuBuffer,
    shared_out: Option<&GpuBuffer>,
    shared_gate: Option<&GpuBuffer>,
    out: &GpuBuffer,
    batch: usize,
    h: usize,
    d_ff: usize,
    k_used: usize,
) {
    moe_stage2_rp_q8_1_blocksum_inner(
        dev,
        down_b2,
        down_b2,
        down_sc,
        act_q8_qs,
        act_q8_scales,
        act_q8_sums,
        top_idx,
        top_w,
        shared_out,
        shared_gate,
        out,
        batch,
        h,
        d_ff,
        k_used,
        false,
    );
}
#[allow(clippy::too_many_arguments)]
pub(crate) fn moe_stage1_rq_dp4a_q8_1_blocksum_inner(
    dev: &Device,
    gate_b2: &GpuBuffer,
    gate_b1: &GpuBuffer,
    gate_sc: &GpuBuffer,
    up_b2: &GpuBuffer,
    up_b1: &GpuBuffer,
    up_sc: &GpuBuffer,
    x_q8_qs: &GpuBuffer,
    x_q8_scales: &GpuBuffer,
    x_q8_sums: &GpuBuffer,
    top_idx: &GpuBuffer,
    act_q8_qs: &GpuBuffer,
    act_q8_scales: &GpuBuffer,
    act_q8_sums: &GpuBuffer,
    batch: usize,
    h: usize,
    d_ff: usize,
    k_used: usize,
    alpha: f32,
    limit: f32,
    act_type: u32,
    has_b1: bool,
) {
    if batch == 0 || k_used == 0 {
        return;
    }
    assert!(
        h.is_multiple_of(32)
            && d_ff.is_multiple_of(32)
            && dev.plane_size_min >= 16
            && gate_b2.len.is_multiple_of(4)
            && up_b2.len.is_multiple_of(4)
            && (!has_b1 || (gate_b1.len.is_multiple_of(4) && up_b1.len.is_multiple_of(4)))
            && x_q8_qs.len.is_multiple_of(4)
            && act_q8_qs.len.is_multiple_of(4),
        "moe_stage1_rq_dp4a_q8_1_blocksum requires h%32==0, d_ff%32==0, plane_size_min>=16, vec4 alignment"
    );
    let gu_sc_stride = d_ff.div_ceil(4) * (h / 32);
    let gu_b1_stride = gu_sc_stride;
    let gu_b2_stride = gu_sc_stride * 2;
    #[cfg(all(feature = "hip", target_os = "linux"))]
    if std::env::var_os("DUBU_DEV_NO_HIPRTC_MOE").is_none()
        && crate::kernels::hiprtc::try_moe_stage1_u3_u2_sdot4(
            dev,
            gate_b2,
            gate_b1,
            gate_sc,
            up_b2,
            up_b1,
            up_sc,
            x_q8_qs,
            x_q8_scales,
            x_q8_sums,
            top_idx,
            act_q8_qs,
            act_q8_scales,
            act_q8_sums,
            batch,
            h,
            d_ff,
            k_used,
            gu_b2_stride,
            gu_b1_stride,
            gu_sc_stride,
            alpha,
            limit,
            has_b1,
            act_type,
        )
    {
        return;
    }
    let s1_cdim = if dev.profile.plane_dim >= 32 {
        dev.cube_dim_1d(256).max(32)
    } else {
        128
    };
    unsafe {
        moe_gate_up_swiglu_rq_dp4a_blocksum_kernel::launch_unchecked(
            &dev.client,
            CubeCount::Static(d_ff.div_ceil(32) as u32, (batch * k_used) as u32, 1),
            CubeDim::new_1d(s1_cdim),
            gate_b2.as_vec4_arg(),
            gate_b1.as_vec4_arg(),
            gate_sc.as_arg(),
            up_b2.as_vec4_arg(),
            up_b1.as_vec4_arg(),
            up_sc.as_arg(),
            x_q8_qs.as_vec4_arg(),
            x_q8_scales.as_arg(),
            x_q8_sums.as_arg(),
            top_idx.as_arg(),
            act_q8_qs.as_arg(),
            act_q8_scales.as_arg(),
            act_q8_sums.as_arg(),
            d_ff as u32,
            h as u32,
            k_used as u32,
            gu_b2_stride as u32,
            gu_b1_stride as u32,
            gu_sc_stride as u32,
            alpha,
            limit,
            has_b1,
            act_type,
        );
    }
    dev.record_launch();
}
/// Standalone Stage-1 Row-Quad `dp4a + Q8_1_BlockSum` gate+up+act kernel for `U3_SLICED` (`3.25 bpw`).
#[allow(clippy::too_many_arguments)]
pub fn moe_stage1_u3_sliced_dp4a_q8_1_blocksum(
    dev: &Device,
    gate_b2: &GpuBuffer,
    gate_b1: &GpuBuffer,
    gate_sc: &GpuBuffer,
    up_b2: &GpuBuffer,
    up_b1: &GpuBuffer,
    up_sc: &GpuBuffer,
    x_q8_qs: &GpuBuffer,
    x_q8_scales: &GpuBuffer,
    x_q8_sums: &GpuBuffer,
    top_idx: &GpuBuffer,
    act_q8_qs: &GpuBuffer,
    act_q8_scales: &GpuBuffer,
    act_q8_sums: &GpuBuffer,
    batch: usize,
    h: usize,
    d_ff: usize,
    k_used: usize,
    alpha: f32,
    limit: f32,
    act_type: u32,
) {
    moe_stage1_rq_dp4a_q8_1_blocksum_inner(
        dev,
        gate_b2,
        gate_b1,
        gate_sc,
        up_b2,
        up_b1,
        up_sc,
        x_q8_qs,
        x_q8_scales,
        x_q8_sums,
        top_idx,
        act_q8_qs,
        act_q8_scales,
        act_q8_sums,
        batch,
        h,
        d_ff,
        k_used,
        alpha,
        limit,
        act_type,
        true,
    );
}
/// Standalone Stage-1 Row-Quad `dp4a + Q8_1_BlockSum` gate+up+act kernel for `U2_I8` (`2.25 bpw`).
#[allow(clippy::too_many_arguments)]
pub fn moe_stage1_u2_i8_dp4a_q8_1_blocksum(
    dev: &Device,
    gate_b2: &GpuBuffer,
    gate_sc: &GpuBuffer,
    up_b2: &GpuBuffer,
    up_sc: &GpuBuffer,
    x_q8_qs: &GpuBuffer,
    x_q8_scales: &GpuBuffer,
    x_q8_sums: &GpuBuffer,
    top_idx: &GpuBuffer,
    act_q8_qs: &GpuBuffer,
    act_q8_scales: &GpuBuffer,
    act_q8_sums: &GpuBuffer,
    batch: usize,
    h: usize,
    d_ff: usize,
    k_used: usize,
    alpha: f32,
    limit: f32,
    act_type: u32,
) {
    moe_stage1_rq_dp4a_q8_1_blocksum_inner(
        dev,
        gate_b2,
        gate_b2,
        gate_sc,
        up_b2,
        up_b2,
        up_sc,
        x_q8_qs,
        x_q8_scales,
        x_q8_sums,
        top_idx,
        act_q8_qs,
        act_q8_scales,
        act_q8_sums,
        batch,
        h,
        d_ff,
        k_used,
        alpha,
        limit,
        act_type,
        false,
    );
}
#[allow(clippy::too_many_arguments)]
pub(crate) fn moe_forward_rq_q8_1_blocksum_inner(
    dev: &Device,
    gate_b2: &GpuBuffer,
    gate_b1: &GpuBuffer,
    gate_sc: &GpuBuffer,
    up_b2: &GpuBuffer,
    up_b1: &GpuBuffer,
    up_sc: &GpuBuffer,
    down_b2: &GpuBuffer,
    down_b1: &GpuBuffer,
    down_sc: &GpuBuffer,
    x_q8_qs: &GpuBuffer,
    x_q8_scales: &GpuBuffer,
    x_q8_sums: &GpuBuffer,
    top_idx: &GpuBuffer,
    top_w: &GpuBuffer,
    act_q8_qs: &GpuBuffer,
    act_q8_scales: &GpuBuffer,
    act_q8_sums: &GpuBuffer,
    shared_out: Option<&GpuBuffer>,
    shared_gate: Option<&GpuBuffer>,
    out: &GpuBuffer,
    batch: usize,
    h: usize,
    d_ff: usize,
    k_used: usize,
    alpha: f32,
    limit: f32,
    act_type: u32,
    has_b1: bool,
) {
    if batch == 0 || k_used == 0 {
        return;
    }
    moe_stage1_rq_dp4a_q8_1_blocksum_inner(
        dev,
        gate_b2,
        gate_b1,
        gate_sc,
        up_b2,
        up_b1,
        up_sc,
        x_q8_qs,
        x_q8_scales,
        x_q8_sums,
        top_idx,
        act_q8_qs,
        act_q8_scales,
        act_q8_sums,
        batch,
        h,
        d_ff,
        k_used,
        alpha,
        limit,
        act_type,
        has_b1,
    );
    moe_stage2_rp_q8_1_blocksum_inner(
        dev,
        down_b2,
        down_b1,
        down_sc,
        act_q8_qs,
        act_q8_scales,
        act_q8_sums,
        top_idx,
        top_w,
        shared_out,
        shared_gate,
        out,
        batch,
        h,
        d_ff,
        k_used,
        has_b1,
    );
}
/// Fused Stage-1+Stage-2 `dp4a + Q8_1_BlockSum` forward for `U3_SLICED` (`3.25 bpw`) MoE.
#[allow(clippy::too_many_arguments)]
pub fn moe_forward_u3_sliced_q8_1_blocksum(
    dev: &Device,
    gate_b2: &GpuBuffer,
    gate_b1: &GpuBuffer,
    gate_sc: &GpuBuffer,
    up_b2: &GpuBuffer,
    up_b1: &GpuBuffer,
    up_sc: &GpuBuffer,
    down_b2: &GpuBuffer,
    down_b1: &GpuBuffer,
    down_sc: &GpuBuffer,
    x_q8_qs: &GpuBuffer,
    x_q8_scales: &GpuBuffer,
    x_q8_sums: &GpuBuffer,
    top_idx: &GpuBuffer,
    top_w: &GpuBuffer,
    act_q8_qs: &GpuBuffer,
    act_q8_scales: &GpuBuffer,
    act_q8_sums: &GpuBuffer,
    shared_out: Option<&GpuBuffer>,
    shared_gate: Option<&GpuBuffer>,
    out: &GpuBuffer,
    batch: usize,
    h: usize,
    d_ff: usize,
    k_used: usize,
    alpha: f32,
    limit: f32,
    act_type: u32,
) {
    moe_forward_rq_q8_1_blocksum_inner(
        dev,
        gate_b2,
        gate_b1,
        gate_sc,
        up_b2,
        up_b1,
        up_sc,
        down_b2,
        down_b1,
        down_sc,
        x_q8_qs,
        x_q8_scales,
        x_q8_sums,
        top_idx,
        top_w,
        act_q8_qs,
        act_q8_scales,
        act_q8_sums,
        shared_out,
        shared_gate,
        out,
        batch,
        h,
        d_ff,
        k_used,
        alpha,
        limit,
        act_type,
        true,
    );
}
/// Fused Stage-1+Stage-2 `dp4a + Q8_1_BlockSum` forward for `U2_I8` (`2.25 bpw`) MoE.
#[allow(clippy::too_many_arguments)]
pub fn moe_forward_u2_i8_q8_1_blocksum(
    dev: &Device,
    gate_b2: &GpuBuffer,
    gate_sc: &GpuBuffer,
    up_b2: &GpuBuffer,
    up_sc: &GpuBuffer,
    down_b2: &GpuBuffer,
    down_sc: &GpuBuffer,
    x_q8_qs: &GpuBuffer,
    x_q8_scales: &GpuBuffer,
    x_q8_sums: &GpuBuffer,
    top_idx: &GpuBuffer,
    top_w: &GpuBuffer,
    act_q8_qs: &GpuBuffer,
    act_q8_scales: &GpuBuffer,
    act_q8_sums: &GpuBuffer,
    shared_out: Option<&GpuBuffer>,
    shared_gate: Option<&GpuBuffer>,
    out: &GpuBuffer,
    batch: usize,
    h: usize,
    d_ff: usize,
    k_used: usize,
    alpha: f32,
    limit: f32,
    act_type: u32,
) {
    moe_forward_rq_q8_1_blocksum_inner(
        dev,
        gate_b2,
        gate_b2,
        gate_sc,
        up_b2,
        up_b2,
        up_sc,
        down_b2,
        down_b2,
        down_sc,
        x_q8_qs,
        x_q8_scales,
        x_q8_sums,
        top_idx,
        top_w,
        act_q8_qs,
        act_q8_scales,
        act_q8_sums,
        shared_out,
        shared_gate,
        out,
        batch,
        h,
        d_ff,
        k_used,
        alpha,
        limit,
        act_type,
        false,
    );
}
