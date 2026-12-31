use super::*;

/// Stage-1 Row-Quad `U2_I8` (`2.25 bpw`) GPU MoE gate+up+activation kernel with optional
/// in-register `FWHT_32` fusion into `act_rot_scratch`.
#[allow(clippy::too_many_arguments)]
pub fn moe_stage1_u2_i8_act(
    dev: &Device,
    gate_b2: &GpuBuffer,
    gate_sc: &GpuBuffer,
    up_b2: &GpuBuffer,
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
            && up_b2.len.is_multiple_of(4),
        "moe_stage1_u2_i8 requires h%32==0, d_ff%32==0, and vec4 alignment"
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
            gate_b2.as_vec4_arg(),
            gate_sc.as_arg(),
            up_b2.as_vec4_arg(),
            up_b2.as_vec4_arg(),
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
            0u32,
            gu_sc_stride as u32,
            alpha,
            limit,
            act_kind,
            false,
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

/// Stage-1 Row-Quad `U2_I8` (`2.25 bpw`) GPU MoE gate+up+activation kernel.
#[allow(clippy::too_many_arguments)]
pub fn moe_stage1_u2_i8(
    dev: &Device,
    gate_b2: &GpuBuffer,
    gate_sc: &GpuBuffer,
    up_b2: &GpuBuffer,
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
    moe_stage1_u2_i8_act(
        dev,
        gate_b2,
        gate_sc,
        up_b2,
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

/// Stage-2 Row-Quad `U2_I8` (`2.25 bpw`) GPU MoE weighted down-projection.
#[allow(clippy::too_many_arguments)]
pub fn moe_stage2_u2_i8(
    dev: &Device,
    down_b2: &GpuBuffer,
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
            && down_b2.len.is_multiple_of(4),
        "moe_stage2_u2_i8 requires h%32==0, d_ff%32==0, and vec4 alignment"
    );
    let pdim = dev.profile.plane_dim.clamp(32, 64);
    let cube_dim = dev.cube_dim_1d(256).max(pdim);
    let planes_per_cube = (cube_dim / pdim).max(1);
    let cubes_x = (h.div_ceil(4) as u32).div_ceil(planes_per_cube).max(1);
    let dn_sc_stride = h.div_ceil(4) * (d_ff / 32);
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
            down_b2.as_vec4_arg(),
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
            0u32,
            dn_sc_stride as u32,
            has_shared,
            false,
            false,
        );
    }
    dev.record_launch();
}

/// Zero-drain GPU MoE forward for `U3_SLICED` (`3.25 bpw`) 3D Row-Quad packed experts.
#[allow(clippy::too_many_arguments)]
pub fn moe_forward_u3_sliced(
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
    if batch == 0 || k_used == 0 {
        return;
    }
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
        Some(act_rot_scratch),
        batch,
        h,
        d_ff,
        k_used,
        alpha,
        limit,
        if use_oai { 1 } else { 0 },
    );
    moe_stage2_u3_sliced(
        dev,
        down_b2,
        down_b1,
        down_sc,
        act_rot_scratch,
        top_idx,
        top_w,
        shared_out,
        out,
        batch,
        h,
        d_ff,
        k_used,
    );
}

/// Zero-drain GPU MoE forward for `U2_I8` (`2.25 bpw`) 3D Row-Quad packed experts.
#[allow(clippy::too_many_arguments)]
pub fn moe_forward_u2_i8(
    dev: &Device,
    gate_b2: &GpuBuffer,
    gate_sc: &GpuBuffer,
    up_b2: &GpuBuffer,
    up_sc: &GpuBuffer,
    down_b2: &GpuBuffer,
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
    if batch == 0 || k_used == 0 {
        return;
    }
    moe_stage1_u2_i8_act(
        dev,
        gate_b2,
        gate_sc,
        up_b2,
        up_sc,
        x_rot,
        top_idx,
        act_scratch,
        Some(act_rot_scratch),
        batch,
        h,
        d_ff,
        k_used,
        alpha,
        limit,
        if use_oai { 1 } else { 0 },
    );
    moe_stage2_u2_i8(
        dev,
        down_b2,
        down_sc,
        act_rot_scratch,
        top_idx,
        top_w,
        shared_out,
        out,
        batch,
        h,
        d_ff,
        k_used,
    );
}

/// Unclamped bucket-sorted GGML raw MoE prefill forward with optional fused shared-expert residual add.
#[allow(clippy::too_many_arguments)]
pub fn moe_forward_ggml_raw_grouped(
    dev: &Device,
    gate_raw: &GpuBuffer,
    gate_dtype: DType,
    up_raw: &GpuBuffer,
    up_dtype: DType,
    down_raw: &GpuBuffer,
    down_dtype: DType,
    x: &GpuBuffer,
    top_idx: &GpuBuffer,
    top_w: &GpuBuffer,
    expert_offsets: &GpuBuffer,
    sorted_tok: &GpuBuffer,
    sorted_w: &GpuBuffer,
    slot_to_sorted: &GpuBuffer,
    grouped_act: &GpuBuffer,
    grouped_out: &GpuBuffer,
    shared_out: Option<(&GpuBuffer, &GpuBuffer)>,
    out: &GpuBuffer,
    batch: usize,
    n_experts: usize,
    h: usize,
    d_ff: usize,
    k_used: usize,
) {
    moe_forward_ggml_raw_grouped_impl(
        dev,
        gate_raw,
        gate_dtype,
        up_raw,
        up_dtype,
        down_raw,
        down_dtype,
        x,
        top_idx,
        top_w,
        expert_offsets,
        sorted_tok,
        sorted_w,
        slot_to_sorted,
        grouped_act,
        grouped_out,
        shared_out,
        out,
        batch,
        n_experts,
        h,
        d_ff,
        k_used,
        0.0,
        0,
    );
}
