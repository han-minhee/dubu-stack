use super::super::q8_0_direct::*;
use super::super::q8_0_grouped::*;
use super::super::*;
use super::{
    ggml_raw_fmt_code, inkling_gate_up_kernel, moe_reduce_slots_kernel,
    moe_stage1_ggml_raw_grouped_kernel, moe_stage1_ggml_raw_kernel,
    moe_stage2_ggml_raw_grouped_kernel, moe_stage2_ggml_raw_kernel,
    moe_stage2_ggml_raw_split_kernel,
};
use crate::core::DType;
use crate::kernels::backend::{Device, GpuBuffer};

/// Apply the packed Q5_K gate and up projections and SiTu for the selected experts.
#[allow(clippy::too_many_arguments)]
pub fn inkling_gate_up(
    dev: &Device,
    weights: &GpuBuffer,
    input: &GpuBuffer,
    indices: &GpuBuffer,
    act: &GpuBuffer,
    batch: usize,
    h: usize,
    d_ff: usize,
    k: usize,
    beta: f32,
    linear_beta: f32,
) {
    assert!(h.is_multiple_of(256) && indices.len >= batch * k && act.len >= batch * k * d_ff);
    let planes = (256 / dev.profile.plane_dim.clamp(16, 64)) as usize;
    unsafe {
        inkling_gate_up_kernel::launch_unchecked(
            &dev.client,
            CubeCount::Static(d_ff.div_ceil(planes) as u32, k as u32, batch as u32),
            CubeDim::new_1d(256),
            weights.as_arg(),
            input.as_arg(),
            indices.as_arg(),
            act.as_arg(),
            h as u32,
            d_ff as u32,
            k as u32,
            beta,
            linear_beta,
        );
    }
    dev.record_launch();
}
/// Launch direct packed GGML MoE Stage 1 (`Gate + Up + SwiGLU -> f32 act`).
#[allow(clippy::too_many_arguments)]
pub fn moe_stage1_ggml_raw(
    dev: &Device,
    gate_raw: &GpuBuffer,
    gate_dtype: DType,
    up_raw: &GpuBuffer,
    up_dtype: DType,
    x: &GpuBuffer,
    top_idx: &GpuBuffer,
    act_out: &GpuBuffer,
    batch: usize,
    h: usize,
    d_ff: usize,
    k_used: usize,
) {
    moe_stage1_ggml_raw_clamped(
        dev, gate_raw, gate_dtype, up_raw, up_dtype, x, top_idx, act_out, batch, h, d_ff, k_used,
        0.0,
    );
}
/// Launch direct packed GGML MoE Stage 1 with optional SwiGLU clamping
/// (`clamp_limit > 0.0`: `gate = min(gate, limit)`, `up = clamp(up, -limit, limit)`).
#[allow(clippy::too_many_arguments)]
pub fn moe_stage1_ggml_raw_clamped(
    dev: &Device,
    gate_raw: &GpuBuffer,
    gate_dtype: DType,
    up_raw: &GpuBuffer,
    up_dtype: DType,
    x: &GpuBuffer,
    top_idx: &GpuBuffer,
    act_out: &GpuBuffer,
    batch: usize,
    h: usize,
    d_ff: usize,
    k_used: usize,
    clamp_limit: f32,
) {
    assert!(
        h.is_multiple_of(gate_dtype.block_size()) && h.is_multiple_of(up_dtype.block_size()),
        "moe_stage1_ggml_raw requires h divisible by block_size (h={h}, gate={gate_dtype:?}, up={up_dtype:?})"
    );
    let pdim = dev.profile.plane_dim.clamp(16, 64);
    let cube_dim = 256u32;
    let n_planes = (cube_dim / pdim) as usize;
    let gate_fmt = ggml_raw_fmt_code(gate_dtype);
    let up_fmt = ggml_raw_fmt_code(up_dtype);
    unsafe {
        moe_stage1_ggml_raw_kernel::launch_unchecked(
            &dev.client,
            CubeCount::Static(d_ff.div_ceil(n_planes) as u32, k_used as u32, batch as u32),
            CubeDim::new_1d(cube_dim),
            dev.iq_tables().as_arg(),
            gate_raw.as_arg(),
            up_raw.as_arg(),
            x.as_arg(),
            top_idx.as_arg(),
            act_out.as_arg(),
            d_ff as u32,
            h as u32,
            k_used as u32,
            clamp_limit,
            gate_fmt,
            up_fmt,
            0u32,
        );
    }
    dev.record_launch();
}
/// Launch direct packed GGML MoE Stage 1 for un-gated `(max(0, limit * tanh(up / limit)))^2`
/// (NemoChonk / Mistral 5 Nano, including `DType::MXFP4` experts).
#[allow(clippy::too_many_arguments)]
pub fn moe_stage1_ggml_raw_ungated_relu_sqr(
    dev: &Device,
    up_raw: &GpuBuffer,
    up_dtype: DType,
    x: &GpuBuffer,
    top_idx: &GpuBuffer,
    act_out: &GpuBuffer,
    batch: usize,
    h: usize,
    d_ff: usize,
    k_used: usize,
    clamp_limit: f32,
) {
    assert!(
        h.is_multiple_of(up_dtype.block_size()),
        "moe_stage1_ggml_raw_ungated_relu_sqr requires h divisible by block_size (h={h}, up={up_dtype:?})"
    );
    let pdim = dev.profile.plane_dim.clamp(16, 64);
    let cube_dim = 256u32;
    let n_planes = (cube_dim / pdim) as usize;
    let up_fmt = ggml_raw_fmt_code(up_dtype);
    unsafe {
        moe_stage1_ggml_raw_kernel::launch_unchecked(
            &dev.client,
            CubeCount::Static(d_ff.div_ceil(n_planes) as u32, k_used as u32, batch as u32),
            CubeDim::new_1d(cube_dim),
            dev.iq_tables().as_arg(),
            up_raw.as_arg(),
            up_raw.as_arg(),
            x.as_arg(),
            top_idx.as_arg(),
            act_out.as_arg(),
            d_ff as u32,
            h as u32,
            k_used as u32,
            clamp_limit,
            up_fmt,
            up_fmt,
            1u32,
        );
    }
    dev.record_launch();
}
/// Launch direct packed GGML MoE Stage 2 (`Down weighted -> out`).
#[allow(clippy::too_many_arguments)]
pub fn moe_stage2_ggml_raw(
    dev: &Device,
    down_raw: &GpuBuffer,
    down_dtype: DType,
    act_f32: &GpuBuffer,
    top_idx: &GpuBuffer,
    top_w: &GpuBuffer,
    out: &GpuBuffer,
    batch: usize,
    h: usize,
    d_ff: usize,
    k_used: usize,
) {
    moe_stage2_ggml_raw_with_scratch(
        dev, down_raw, down_dtype, act_f32, top_idx, top_w, out, None, batch, h, d_ff, k_used,
    );
}
/// Launch direct GGML Stage 2 using split-slot parallelism when `slot_scratch` is supplied.
#[allow(clippy::too_many_arguments)]
pub fn moe_stage2_ggml_raw_with_scratch(
    dev: &Device,
    down_raw: &GpuBuffer,
    down_dtype: DType,
    act_f32: &GpuBuffer,
    top_idx: &GpuBuffer,
    top_w: &GpuBuffer,
    out: &GpuBuffer,
    slot_scratch: Option<&GpuBuffer>,
    batch: usize,
    h: usize,
    d_ff: usize,
    k_used: usize,
) {
    assert!(
        d_ff.is_multiple_of(down_dtype.block_size()),
        "moe_stage2_ggml_raw requires d_ff divisible by block_size (d_ff={d_ff}, down={down_dtype:?})"
    );
    let pdim = dev.profile.plane_dim.clamp(16, 64);
    let cube_dim = 256u32;
    let n_planes = (cube_dim / pdim) as usize;
    let down_fmt = ggml_raw_fmt_code(down_dtype);
    let needed_slot = batch * k_used * h;
    if let Some(ss) = slot_scratch
        && batch <= 4
        && k_used >= 8
        && ss.len >= needed_slot
    {
        unsafe {
            moe_stage2_ggml_raw_split_kernel::launch_unchecked(
                &dev.client,
                CubeCount::Static(h.div_ceil(n_planes) as u32, k_used as u32, batch as u32),
                CubeDim::new_1d(cube_dim),
                dev.iq_tables().as_arg(),
                down_raw.as_arg(),
                act_f32.as_arg(),
                top_idx.as_arg(),
                top_w.as_arg(),
                ss.as_arg(),
                h as u32,
                d_ff as u32,
                k_used as u32,
                down_fmt,
            );
            moe_reduce_slots_kernel::launch_unchecked(
                &dev.client,
                CubeCount::Static((batch * h).div_ceil(256) as u32, 1, 1),
                CubeDim::new_1d(256),
                ss.as_arg(),
                out.as_arg(),
                batch as u32,
                h as u32,
                k_used as u32,
            );
        }
        dev.record_launch();
        dev.record_launch();
        return;
    }
    unsafe {
        moe_stage2_ggml_raw_kernel::launch_unchecked(
            &dev.client,
            CubeCount::Static(h.div_ceil(n_planes) as u32, batch as u32, 1),
            CubeDim::new_1d(cube_dim),
            dev.iq_tables().as_arg(),
            down_raw.as_arg(),
            act_f32.as_arg(),
            top_idx.as_arg(),
            top_w.as_arg(),
            out.as_arg(),
            h as u32,
            d_ff as u32,
            k_used as u32,
            down_fmt,
        );
    }
    dev.record_launch();
}
#[allow(clippy::too_many_arguments)]
pub(crate) fn moe_forward_ggml_raw_grouped_impl(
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
    clamp_limit: f32,
    act_mode: u32,
) {
    assert!(
        n_experts <= MAX_EXPERTS_GPU && k_used <= MAX_TOPK_GPU && k_used <= n_experts,
        "moe_forward_ggml_raw_grouped: invalid config n_experts={n_experts}, k_used={k_used}"
    );
    assert!(
        h.is_multiple_of(gate_dtype.block_size())
            && h.is_multiple_of(up_dtype.block_size())
            && d_ff.is_multiple_of(down_dtype.block_size()),
        "moe_forward_ggml_raw_grouped: dimensions must align to GGML block sizes"
    );
    let total_slots = batch * k_used;
    // On HIP, fixed-width dots pay off for dense routing. Keep sparse batches
    // on the guarded path to avoid computing mostly unused tail positions.
    let pad_tile = dev.profile.backend_name == "rocm-hip"
        && dev.profile.plane_dim == 32
        && total_slots >= n_experts.saturating_mul(16);
    let pdim = dev.profile.plane_dim.clamp(16, 64);
    let cube_dim = 256u32;
    let n_planes = (cube_dim / pdim) as usize;
    let gate_fmt = ggml_raw_fmt_code(gate_dtype);
    let up_fmt = ggml_raw_fmt_code(up_dtype);
    let down_fmt = ggml_raw_fmt_code(down_dtype);
    let (sh_out_buf, sh_gate_buf, has_shared) = match shared_out {
        Some((s_out, s_gate)) => (s_out, s_gate, true),
        None => (grouped_out, grouped_out, false),
    };

    unsafe {
        moe_bucket_sort_kernel::launch_unchecked(
            &dev.client,
            CubeCount::Static(1, 1, 1),
            CubeDim::new_1d(256),
            top_idx.as_arg(),
            top_w.as_arg(),
            expert_offsets.as_arg(),
            sorted_tok.as_arg(),
            sorted_w.as_arg(),
            slot_to_sorted.as_arg(),
            total_slots as u32,
            n_experts as u32,
            k_used as u32,
        );
        moe_stage1_ggml_raw_grouped_kernel::launch_unchecked(
            &dev.client,
            CubeCount::Static(d_ff.div_ceil(n_planes) as u32, n_experts as u32, 1),
            CubeDim::new_1d(cube_dim),
            dev.iq_tables().as_arg(),
            gate_raw.as_arg(),
            up_raw.as_arg(),
            x.as_arg(),
            sorted_tok.as_arg(),
            expert_offsets.as_arg(),
            grouped_act.as_arg(),
            d_ff as u32,
            h as u32,
            clamp_limit,
            gate_fmt,
            up_fmt,
            act_mode,
            pad_tile,
        );
        moe_stage2_ggml_raw_grouped_kernel::launch_unchecked(
            &dev.client,
            CubeCount::Static(h.div_ceil(n_planes) as u32, n_experts as u32, 1),
            CubeDim::new_1d(cube_dim),
            dev.iq_tables().as_arg(),
            down_raw.as_arg(),
            grouped_act.as_arg(),
            sorted_w.as_arg(),
            expert_offsets.as_arg(),
            grouped_out.as_arg(),
            h as u32,
            d_ff as u32,
            down_fmt,
            pad_tile,
        );
        moe_scatter_reduce_shared_kernel::launch_unchecked(
            &dev.client,
            CubeCount::Static((batch * h).div_ceil(256) as u32, 1, 1),
            CubeDim::new_1d(256),
            grouped_out.as_arg(),
            slot_to_sorted.as_arg(),
            sh_out_buf.as_arg(),
            sh_gate_buf.as_arg(),
            out.as_arg(),
            batch as u32,
            h as u32,
            k_used as u32,
            has_shared,
        );
    }
    dev.record_launch();
    dev.record_launch();
    dev.record_launch();
    dev.record_launch();
}
/// Bucket-sorted, 8-token register-tiled packed GGML MoE prefill forward.
#[allow(clippy::too_many_arguments)]
pub fn moe_forward_ggml_raw_grouped_clamped(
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
    out: &GpuBuffer,
    batch: usize,
    n_experts: usize,
    h: usize,
    d_ff: usize,
    k_used: usize,
    clamp_limit: f32,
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
        None,
        out,
        batch,
        n_experts,
        h,
        d_ff,
        k_used,
        clamp_limit,
        0,
    );
}
/// Bucket-sorted, 8-token register-tiled packed GGML MoE prefill forward for un-gated
/// `relu_sqr_tanh_clamp` (NemoChonk / Mistral 5 Nano, including `DType::MXFP4` experts).
#[allow(clippy::too_many_arguments)]
pub fn moe_forward_ggml_raw_ungated_relu_sqr_grouped(
    dev: &Device,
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
    out: &GpuBuffer,
    batch: usize,
    n_experts: usize,
    h: usize,
    d_ff: usize,
    k_used: usize,
    clamp_limit: f32,
) {
    moe_forward_ggml_raw_grouped_impl(
        dev,
        up_raw,
        up_dtype,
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
        None,
        out,
        batch,
        n_experts,
        h,
        d_ff,
        k_used,
        clamp_limit,
        1,
    );
}
impl Default for MoESpecBudgetConfig {
    fn default() -> Self {
        Self {
            expert_budget: 4,
            renormalize_weights: true,
        }
    }
}
