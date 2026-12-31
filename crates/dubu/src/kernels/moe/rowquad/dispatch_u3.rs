use super::*;

/// Stage-1 Row-Quad `U3_SLICED` (`3.25 bpw`) GPU MoE gate+up+activation kernel with optional
/// in-register `FWHT_32` fusion into `act_rot_scratch`.
#[allow(clippy::too_many_arguments)]
pub fn moe_stage1_u3_sliced_act(
    dev: &Device,
    gate_b2: &GpuBuffer,
    gate_b1: &GpuBuffer,
    gate_sc: &GpuBuffer,
    up_b2: &GpuBuffer,
    up_b1: &GpuBuffer,
    up_sc: &GpuBuffer,
    x_rot: &GpuBuffer,
    top_idx: &GpuBuffer,
    act_scratch: &GpuBuffer,
    act_rot_scratch: Option<&GpuBuffer>,
    batch: usize,
    h: usize,
    d_ff: usize,
    k_used: usize,
    alpha: f32,
    limit: f32,
    act_kind: u32,
) {
    if batch == 0 || k_used == 0 {
        return;
    }
    assert!(
        h.is_multiple_of(32)
            && d_ff.is_multiple_of(32)
            && x_rot.len.is_multiple_of(4)
            && gate_b2.len.is_multiple_of(4)
            && gate_b1.len.is_multiple_of(4)
            && up_b2.len.is_multiple_of(4)
            && up_b1.len.is_multiple_of(4),
        "moe_stage1_u3_sliced requires h%32==0, d_ff%32==0, and vec4 alignment"
    );
    let pdim = dev.profile.plane_dim.clamp(32, 64);
    let can_fuse = act_rot_scratch.is_some()
        && dev.has_fixed_plane_dim(32)
        && pdim == 32
        && dev.cube_dim_1d(256) >= 256
        && d_ff.is_multiple_of(32);
    let cube_dim = if can_fuse {
        256
    } else {
        dev.cube_dim_1d(256).max(pdim)
    };
    let planes_per_cube = (cube_dim / pdim).max(1);
    let cubes_x = if can_fuse {
        d_ff.div_ceil(32) as u32
    } else {
        (d_ff.div_ceil(4) as u32).div_ceil(planes_per_cube).max(1)
    };
    let gu_sc_stride = d_ff.div_ceil(4) * (h / 32);
    let gu_b1_stride = gu_sc_stride;
    let gu_b2_stride = gu_sc_stride * 2;
    let out_buf = if can_fuse {
        act_rot_scratch.expect("checked is_some")
    } else {
        act_scratch
    };
    unsafe {
        moe_stage1_rowquad_kernel::launch_unchecked(
            &dev.client,
            CubeCount::Static(cubes_x, (batch * k_used) as u32, 1),
            CubeDim::new_1d(cube_dim),
            gate_b2.as_vec4_arg(),
            gate_b1.as_vec4_arg(),
            gate_sc.as_arg(),
            up_b2.as_vec4_arg(),
            up_b1.as_vec4_arg(),
            up_sc.as_arg(),
            x_rot.as_vec4_arg(),
            top_idx.as_arg(),
            out_buf.as_arg(),
            top_idx.as_arg(),
            out_buf.as_arg(),
            top_idx.as_arg(),
            d_ff as u32,
            h as u32,
            k_used as u32,
            gu_b2_stride as u32,
            gu_b1_stride as u32,
            gu_sc_stride as u32,
            alpha,
            limit,
            act_kind,
            true,
            can_fuse,
            false,
        );
    }
    dev.record_launch();
    if let Some(rot) = act_rot_scratch
        && !can_fuse
    {
        crate::kernels::quant::fwht_rows_block32(dev, act_scratch, rot, batch * k_used * d_ff);
    }
}

/// Stage-1 Row-Quad `U3_SLICED` (`3.25 bpw`) with fused `FWHT_32 + Q8_1_BlockSum` output.
/// Requires fixed Wave32 (`dev.has_fixed_plane_dim(32)`), `h % 32 == 0`, `d_ff % 32 == 0`.
#[allow(clippy::too_many_arguments)]
pub fn moe_stage1_u3_sliced_act_q8_1_blocksum(
    dev: &Device,
    gate_b2: &GpuBuffer,
    gate_b1: &GpuBuffer,
    gate_sc: &GpuBuffer,
    up_b2: &GpuBuffer,
    up_b1: &GpuBuffer,
    up_sc: &GpuBuffer,
    x_rot: &GpuBuffer,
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
    act_kind: u32,
) {
    moe_stage1_rq_q8_1_blocksum_inner(
        dev,
        gate_b2,
        gate_b1,
        gate_sc,
        up_b2,
        up_b1,
        up_sc,
        x_rot,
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
        act_kind,
        true,
    );
}

/// Stage-1 Row-Quad `U2_I8` (`2.25 bpw`) with fused `FWHT_32 + Q8_1_BlockSum` output.
/// Requires fixed Wave32 (`dev.has_fixed_plane_dim(32)`), `h % 32 == 0`, `d_ff % 32 == 0`.
#[allow(clippy::too_many_arguments)]
pub fn moe_stage1_u2_i8_act_q8_1_blocksum(
    dev: &Device,
    gate_b2: &GpuBuffer,
    gate_sc: &GpuBuffer,
    up_b2: &GpuBuffer,
    up_sc: &GpuBuffer,
    x_rot: &GpuBuffer,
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
    act_kind: u32,
) {
    moe_stage1_rq_q8_1_blocksum_inner(
        dev,
        gate_b2,
        gate_b2,
        gate_sc,
        up_b2,
        up_b2,
        up_sc,
        x_rot,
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
        act_kind,
        false,
    );
}

#[allow(clippy::too_many_arguments)]
pub(in super::super) fn moe_stage1_rq_q8_1_blocksum_inner(
    dev: &Device,
    gate_b2: &GpuBuffer,
    gate_b1: &GpuBuffer,
    gate_sc: &GpuBuffer,
    up_b2: &GpuBuffer,
    up_b1: &GpuBuffer,
    up_sc: &GpuBuffer,
    x_rot: &GpuBuffer,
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
    act_kind: u32,
    is_u3: bool,
) {
    if batch == 0 || k_used == 0 {
        return;
    }
    assert!(
        dev.has_fixed_plane_dim(32)
            && h.is_multiple_of(32)
            && d_ff.is_multiple_of(32)
            && x_rot.len.is_multiple_of(4)
            && gate_b2.len.is_multiple_of(4)
            && up_b2.len.is_multiple_of(4)
            && (!is_u3 || (gate_b1.len.is_multiple_of(4) && up_b1.len.is_multiple_of(4))),
        "moe_stage1_rq_q8_1_blocksum requires fixed Wave32, h%32==0, d_ff%32==0, and vec4 alignment"
    );
    let gu_sc_stride = d_ff.div_ceil(4) * (h / 32);
    let gu_b1_stride = if is_u3 { gu_sc_stride } else { 0 };
    let gu_b2_stride = gu_sc_stride * 2;
    let cubes_x = d_ff.div_ceil(32) as u32;
    unsafe {
        moe_stage1_rowquad_kernel::launch_unchecked(
            &dev.client,
            CubeCount::Static(cubes_x, (batch * k_used) as u32, 1),
            CubeDim::new_1d(256),
            gate_b2.as_vec4_arg(),
            gate_b1.as_vec4_arg(),
            gate_sc.as_arg(),
            up_b2.as_vec4_arg(),
            up_b1.as_vec4_arg(),
            up_sc.as_arg(),
            x_rot.as_vec4_arg(),
            top_idx.as_arg(),
            act_q8_scales.as_arg(),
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
            act_kind,
            is_u3,
            true,
            true,
        );
    }
    dev.record_launch();
}

/// Stage-1 Row-Quad `U3_SLICED` (`3.25 bpw`) GPU MoE gate+up+activation kernel.
#[allow(clippy::too_many_arguments)]
pub fn moe_stage1_u3_sliced(
    dev: &Device,
    gate_b2: &GpuBuffer,
    gate_b1: &GpuBuffer,
    gate_sc: &GpuBuffer,
    up_b2: &GpuBuffer,
    up_b1: &GpuBuffer,
    up_sc: &GpuBuffer,
    x_rot: &GpuBuffer,
    top_idx: &GpuBuffer,
    act_scratch: &GpuBuffer,
    batch: usize,
    h: usize,
    d_ff: usize,
    k_used: usize,
    alpha: f32,
    limit: f32,
    act_kind: u32,
) {
    moe_stage1_u3_sliced_act(
        dev,
        gate_b2,
        gate_b1,
        gate_sc,
        up_b2,
        up_b1,
        up_sc,
        x_rot,
        top_idx,
        act_scratch,
        None,
        batch,
        h,
        d_ff,
        k_used,
        alpha,
        limit,
        act_kind,
    );
}

/// Stage-2 Row-Quad `U3_SLICED` (`3.25 bpw`) GPU MoE weighted down-projection.
#[allow(clippy::too_many_arguments)]
pub fn moe_stage2_u3_sliced(
    dev: &Device,
    down_b2: &GpuBuffer,
    down_b1: &GpuBuffer,
    down_sc: &GpuBuffer,
    act_rot_scratch: &GpuBuffer,
    top_idx: &GpuBuffer,
    top_w: &GpuBuffer,
    shared_out: Option<&GpuBuffer>,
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
            && act_rot_scratch.len.is_multiple_of(4)
            && down_b2.len.is_multiple_of(4)
            && down_b1.len.is_multiple_of(4),
        "moe_stage2_u3_sliced requires h%32==0, d_ff%32==0, and vec4 alignment"
    );
    let pdim = dev.profile.plane_dim.clamp(32, 64);
    let cube_dim = dev.cube_dim_1d(256).max(pdim);
    let planes_per_cube = (cube_dim / pdim).max(1);
    let cubes_x = (h.div_ceil(4) as u32).div_ceil(planes_per_cube).max(1);
    let dn_sc_stride = h.div_ceil(4) * (d_ff / 32);
    let dn_b1_stride = dn_sc_stride;
    let dn_b2_stride = dn_sc_stride * 2;
    let (has_shared, sh_buf) = match shared_out {
        Some(s) => (true, s),
        None => (false, out),
    };
    unsafe {
        moe_stage2_rowquad_kernel::launch_unchecked(
            &dev.client,
            CubeCount::Static(cubes_x, batch as u32, 1),
            CubeDim::new_1d(cube_dim),
            down_b2.as_vec4_arg(),
            down_b1.as_vec4_arg(),
            down_sc.as_arg(),
            act_rot_scratch.as_vec4_arg(),
            top_idx.as_arg(),
            top_w.as_arg(),
            sh_buf.as_arg(),
            top_w.as_arg(),
            out.as_arg(),
            h as u32,
            d_ff as u32,
            k_used as u32,
            dn_b2_stride as u32,
            dn_b1_stride as u32,
            dn_sc_stride as u32,
            has_shared,
            false,
            true,
        );
    }
    dev.record_launch();
}

/// Auto-select Split-K chunks for `batch == 1` Row-Quad FP32 Stage-2 MoE on 40-CU Strix Halo.
#[inline]
pub fn moe_stage2_auto_splitk_chunks(batch: usize, h: usize, k_used: usize) -> usize {
    if batch != 1 || k_used < 8 {
        1
    } else if h <= 1024 {
        4
    } else if h <= 2048 {
        2
    } else {
        1
    }
}

/// Split-K Stage-2 Row-Quad `U3_SLICED` (`3.25 bpw`) GPU MoE weighted down-projection with
/// optional gated `shared_out`. Pass `k_chunks = 0` to auto-select from `(batch, h, k_used)`.
#[allow(clippy::too_many_arguments)]
pub fn moe_stage2_u3_sliced_splitk(
    dev: &Device,
    down_b2: &GpuBuffer,
    down_b1: &GpuBuffer,
    down_sc: &GpuBuffer,
    act_rot_scratch: &GpuBuffer,
    top_idx: &GpuBuffer,
    top_w: &GpuBuffer,
    shared_out: Option<&GpuBuffer>,
    shared_gate: Option<&GpuBuffer>,
    partial: &GpuBuffer,
    out: &GpuBuffer,
    batch: usize,
    h: usize,
    d_ff: usize,
    k_used: usize,
    k_chunks: usize,
) {
    moe_stage2_rq_splitk_inner(
        dev,
        down_b2,
        down_b1,
        down_sc,
        act_rot_scratch,
        top_idx,
        top_w,
        shared_out,
        shared_gate,
        partial,
        out,
        batch,
        h,
        d_ff,
        k_used,
        k_chunks,
        true,
    );
}

/// Split-K Stage-2 Row-Quad `U2_I8` (`2.25 bpw`) GPU MoE weighted down-projection with
/// optional gated `shared_out`. Pass `k_chunks = 0` to auto-select from `(batch, h, k_used)`.
#[allow(clippy::too_many_arguments)]
pub fn moe_stage2_u2_i8_splitk(
    dev: &Device,
    down_b2: &GpuBuffer,
    down_sc: &GpuBuffer,
    act_rot_scratch: &GpuBuffer,
    top_idx: &GpuBuffer,
    top_w: &GpuBuffer,
    shared_out: Option<&GpuBuffer>,
    shared_gate: Option<&GpuBuffer>,
    partial: &GpuBuffer,
    out: &GpuBuffer,
    batch: usize,
    h: usize,
    d_ff: usize,
    k_used: usize,
    k_chunks: usize,
) {
    moe_stage2_rq_splitk_inner(
        dev,
        down_b2,
        down_b2,
        down_sc,
        act_rot_scratch,
        top_idx,
        top_w,
        shared_out,
        shared_gate,
        partial,
        out,
        batch,
        h,
        d_ff,
        k_used,
        k_chunks,
        false,
    );
}

#[allow(clippy::too_many_arguments)]
pub(in super::super) fn moe_stage2_rq_splitk_inner(
    dev: &Device,
    down_b2: &GpuBuffer,
    down_b1: &GpuBuffer,
    down_sc: &GpuBuffer,
    act_rot_scratch: &GpuBuffer,
    top_idx: &GpuBuffer,
    top_w: &GpuBuffer,
    shared_out: Option<&GpuBuffer>,
    shared_gate: Option<&GpuBuffer>,
    partial: &GpuBuffer,
    out: &GpuBuffer,
    batch: usize,
    h: usize,
    d_ff: usize,
    k_used: usize,
    k_chunks: usize,
    is_u3: bool,
) {
    if batch == 0 || k_used == 0 {
        return;
    }
    assert!(
        h.is_multiple_of(32)
            && d_ff.is_multiple_of(32)
            && act_rot_scratch.len.is_multiple_of(4)
            && down_b2.len.is_multiple_of(4)
            && (!is_u3 || down_b1.len.is_multiple_of(4)),
        "moe_stage2_rq_splitk requires h%32==0, d_ff%32==0, and vec4 alignment"
    );
    let pdim = dev.profile.plane_dim.clamp(32, 64);
    let cube_dim = dev.cube_dim_1d(256).max(pdim);
    let planes_per_cube = (cube_dim / pdim).max(1);
    let cubes_x = (h.div_ceil(4) as u32).div_ceil(planes_per_cube).max(1);
    let dn_sc_stride = h.div_ceil(4) * (d_ff / 32);
    let dn_b1_stride = if is_u3 { dn_sc_stride } else { 0 };
    let dn_b2_stride = dn_sc_stride * 2;
    let (has_shared, sh_buf) = match shared_out {
        Some(s) => (true, s),
        None => (false, out),
    };
    let (has_shared_gate, sh_gate_buf) = match shared_gate {
        Some(g) => (true, g),
        None => (false, top_w),
    };
    let req_kc = if k_chunks == 0 {
        moe_stage2_auto_splitk_chunks(batch, h, k_used)
    } else {
        k_chunks.min(k_used).max(1)
    };
    if batch == 1 && req_kc > 1 && partial.len >= req_kc * h {
        unsafe {
            moe_stage2_rowquad_splitk_kernel::launch_unchecked(
                &dev.client,
                CubeCount::Static(cubes_x, req_kc as u32, 1),
                CubeDim::new_1d(cube_dim),
                down_b2.as_vec4_arg(),
                down_b1.as_vec4_arg(),
                down_sc.as_arg(),
                act_rot_scratch.as_vec4_arg(),
                top_idx.as_arg(),
                top_w.as_arg(),
                partial.as_arg(),
                h as u32,
                d_ff as u32,
                k_used as u32,
                req_kc as u32,
                dn_b2_stride as u32,
                dn_b1_stride as u32,
                dn_sc_stride as u32,
                is_u3,
            );
            moe_stage2_splitk_reduce_kernel::launch_unchecked(
                &dev.client,
                CubeCount::Static(h.div_ceil(256) as u32, 1, 1),
                CubeDim::new_1d(256),
                partial.as_arg(),
                sh_buf.as_arg(),
                sh_gate_buf.as_arg(),
                out.as_arg(),
                h as u32,
                req_kc as u32,
                has_shared,
                has_shared_gate,
            );
        }
        dev.record_launch();
        dev.record_launch();
        return;
    }
    unsafe {
        moe_stage2_rowquad_kernel::launch_unchecked(
            &dev.client,
            CubeCount::Static(cubes_x, batch as u32, 1),
            CubeDim::new_1d(cube_dim),
            down_b2.as_vec4_arg(),
            down_b1.as_vec4_arg(),
            down_sc.as_arg(),
            act_rot_scratch.as_vec4_arg(),
            top_idx.as_arg(),
            top_w.as_arg(),
            sh_buf.as_arg(),
            sh_gate_buf.as_arg(),
            out.as_arg(),
            h as u32,
            d_ff as u32,
            k_used as u32,
            dn_b2_stride as u32,
            dn_b1_stride as u32,
            dn_sc_stride as u32,
            has_shared,
            has_shared_gate,
            is_u3,
        );
    }
    dev.record_launch();
}
