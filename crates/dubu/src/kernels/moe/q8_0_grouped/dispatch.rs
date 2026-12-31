use super::*;

/// Bucket-sorted grouped prefill (`batch > 16`) GPU Q8_0 x Q8_1 MoE forward + optional shared expert.
#[allow(clippy::too_many_arguments)]
pub fn moe_forward_q8_0_grouped(
    dev: &Device,
    gate_qs: &GpuBuffer,
    gate_scales: &GpuBuffer,
    up_qs: &GpuBuffer,
    up_scales: &GpuBuffer,
    down_qs: &GpuBuffer,
    down_scales: &GpuBuffer,
    x_qs: &GpuBuffer,
    x_scales: &GpuBuffer,
    top_idx: &GpuBuffer,
    top_w: &GpuBuffer,
    expert_offsets: &GpuBuffer,
    sorted_tok: &GpuBuffer,
    sorted_w: &GpuBuffer,
    slot_to_sorted: &GpuBuffer,
    grouped_x_qs: &GpuBuffer,
    grouped_x_scales: &GpuBuffer,
    grouped_act_qs: &GpuBuffer,
    grouped_act_scales: &GpuBuffer,
    grouped_out: &GpuBuffer,
    shared_out: Option<(&GpuBuffer, &GpuBuffer)>,
    out: &GpuBuffer,
    batch: usize,
    n_experts: usize,
    h: usize,
    d_ff: usize,
    k_used: usize,
    gu_qs_row_stride_u32: usize,
    gu_scales_per_row_u32: usize,
    down_qs_row_stride_u32: usize,
    down_scales_per_row_u32: usize,
) {
    moe_forward_q8_0_grouped_impl(
        dev,
        gate_qs,
        gate_scales,
        up_qs,
        up_scales,
        down_qs,
        down_scales,
        x_qs,
        x_scales,
        top_idx,
        top_w,
        expert_offsets,
        sorted_tok,
        sorted_w,
        slot_to_sorted,
        grouped_x_qs,
        grouped_x_scales,
        grouped_act_qs,
        grouped_act_scales,
        grouped_out,
        shared_out,
        out,
        batch,
        n_experts,
        h,
        d_ff,
        k_used,
        gu_qs_row_stride_u32,
        gu_scales_per_row_u32,
        down_qs_row_stride_u32,
        down_scales_per_row_u32,
        should_use_wmma_grouped_moe(dev, batch, n_experts, k_used),
        0,
        0.0,
        0.0,
    );
}

/// Bucket-sorted grouped prefill (`batch > 16`) GPU Q8_0 x Q8_1 MoE forward with configurable activation (`0`=SwiGLU, `2`=SiTU).
#[allow(clippy::too_many_arguments)]
pub fn moe_forward_q8_0_grouped_act(
    dev: &Device,
    gate_qs: &GpuBuffer,
    gate_scales: &GpuBuffer,
    up_qs: &GpuBuffer,
    up_scales: &GpuBuffer,
    down_qs: &GpuBuffer,
    down_scales: &GpuBuffer,
    x_qs: &GpuBuffer,
    x_scales: &GpuBuffer,
    top_idx: &GpuBuffer,
    top_w: &GpuBuffer,
    expert_offsets: &GpuBuffer,
    sorted_tok: &GpuBuffer,
    sorted_w: &GpuBuffer,
    slot_to_sorted: &GpuBuffer,
    grouped_x_qs: &GpuBuffer,
    grouped_x_scales: &GpuBuffer,
    grouped_act_qs: &GpuBuffer,
    grouped_act_scales: &GpuBuffer,
    grouped_out: &GpuBuffer,
    shared_out: Option<(&GpuBuffer, &GpuBuffer)>,
    out: &GpuBuffer,
    batch: usize,
    n_experts: usize,
    h: usize,
    d_ff: usize,
    k_used: usize,
    gu_qs_row_stride_u32: usize,
    gu_scales_per_row_u32: usize,
    down_qs_row_stride_u32: usize,
    down_scales_per_row_u32: usize,
    act_kind: u32,
    situ_beta: f32,
    situ_linear_beta: f32,
) {
    moe_forward_q8_0_grouped_impl(
        dev,
        gate_qs,
        gate_scales,
        up_qs,
        up_scales,
        down_qs,
        down_scales,
        x_qs,
        x_scales,
        top_idx,
        top_w,
        expert_offsets,
        sorted_tok,
        sorted_w,
        slot_to_sorted,
        grouped_x_qs,
        grouped_x_scales,
        grouped_act_qs,
        grouped_act_scales,
        grouped_out,
        shared_out,
        out,
        batch,
        n_experts,
        h,
        d_ff,
        k_used,
        gu_qs_row_stride_u32,
        gu_scales_per_row_u32,
        down_qs_row_stride_u32,
        down_scales_per_row_u32,
        should_use_wmma_grouped_moe(dev, batch, n_experts, k_used),
        act_kind,
        situ_beta,
        situ_linear_beta,
    );
}

#[allow(clippy::too_many_arguments)]
pub fn moe_forward_q8_0_grouped_no_wmma(
    dev: &Device,
    gate_qs: &GpuBuffer,
    gate_scales: &GpuBuffer,
    up_qs: &GpuBuffer,
    up_scales: &GpuBuffer,
    down_qs: &GpuBuffer,
    down_scales: &GpuBuffer,
    x_qs: &GpuBuffer,
    x_scales: &GpuBuffer,
    top_idx: &GpuBuffer,
    top_w: &GpuBuffer,
    expert_offsets: &GpuBuffer,
    sorted_tok: &GpuBuffer,
    sorted_w: &GpuBuffer,
    slot_to_sorted: &GpuBuffer,
    grouped_x_qs: &GpuBuffer,
    grouped_x_scales: &GpuBuffer,
    grouped_act_qs: &GpuBuffer,
    grouped_act_scales: &GpuBuffer,
    grouped_out: &GpuBuffer,
    shared_out: Option<(&GpuBuffer, &GpuBuffer)>,
    out: &GpuBuffer,
    batch: usize,
    n_experts: usize,
    h: usize,
    d_ff: usize,
    k_used: usize,
    gu_qs_row_stride_u32: usize,
    gu_scales_per_row_u32: usize,
    down_qs_row_stride_u32: usize,
    down_scales_per_row_u32: usize,
) {
    moe_forward_q8_0_grouped_impl(
        dev,
        gate_qs,
        gate_scales,
        up_qs,
        up_scales,
        down_qs,
        down_scales,
        x_qs,
        x_scales,
        top_idx,
        top_w,
        expert_offsets,
        sorted_tok,
        sorted_w,
        slot_to_sorted,
        grouped_x_qs,
        grouped_x_scales,
        grouped_act_qs,
        grouped_act_scales,
        grouped_out,
        shared_out,
        out,
        batch,
        n_experts,
        h,
        d_ff,
        k_used,
        gu_qs_row_stride_u32,
        gu_scales_per_row_u32,
        down_qs_row_stride_u32,
        down_scales_per_row_u32,
        false,
        0,
        0.0,
        0.0,
    );
}

#[allow(clippy::too_many_arguments)]
pub fn moe_forward_q8_0_grouped_force_wmma(
    dev: &Device,
    gate_qs: &GpuBuffer,
    gate_scales: &GpuBuffer,
    up_qs: &GpuBuffer,
    up_scales: &GpuBuffer,
    down_qs: &GpuBuffer,
    down_scales: &GpuBuffer,
    x_qs: &GpuBuffer,
    x_scales: &GpuBuffer,
    top_idx: &GpuBuffer,
    top_w: &GpuBuffer,
    expert_offsets: &GpuBuffer,
    sorted_tok: &GpuBuffer,
    sorted_w: &GpuBuffer,
    slot_to_sorted: &GpuBuffer,
    grouped_x_qs: &GpuBuffer,
    grouped_x_scales: &GpuBuffer,
    grouped_act_qs: &GpuBuffer,
    grouped_act_scales: &GpuBuffer,
    grouped_out: &GpuBuffer,
    shared_out: Option<(&GpuBuffer, &GpuBuffer)>,
    out: &GpuBuffer,
    batch: usize,
    n_experts: usize,
    h: usize,
    d_ff: usize,
    k_used: usize,
    gu_qs_row_stride_u32: usize,
    gu_scales_per_row_u32: usize,
    down_qs_row_stride_u32: usize,
    down_scales_per_row_u32: usize,
) {
    moe_forward_q8_0_grouped_impl(
        dev,
        gate_qs,
        gate_scales,
        up_qs,
        up_scales,
        down_qs,
        down_scales,
        x_qs,
        x_scales,
        top_idx,
        top_w,
        expert_offsets,
        sorted_tok,
        sorted_w,
        slot_to_sorted,
        grouped_x_qs,
        grouped_x_scales,
        grouped_act_qs,
        grouped_act_scales,
        grouped_out,
        shared_out,
        out,
        batch,
        n_experts,
        h,
        d_ff,
        k_used,
        gu_qs_row_stride_u32,
        gu_scales_per_row_u32,
        down_qs_row_stride_u32,
        down_scales_per_row_u32,
        true,
        0,
        0.0,
        0.0,
    );
}

#[allow(clippy::too_many_arguments)]
pub(in super::super) fn moe_forward_q8_0_grouped_impl(
    dev: &Device,
    gate_qs: &GpuBuffer,
    gate_scales: &GpuBuffer,
    up_qs: &GpuBuffer,
    up_scales: &GpuBuffer,
    down_qs: &GpuBuffer,
    down_scales: &GpuBuffer,
    x_qs: &GpuBuffer,
    x_scales: &GpuBuffer,
    top_idx: &GpuBuffer,
    top_w: &GpuBuffer,
    expert_offsets: &GpuBuffer,
    sorted_tok: &GpuBuffer,
    sorted_w: &GpuBuffer,
    slot_to_sorted: &GpuBuffer,
    grouped_x_qs: &GpuBuffer,
    grouped_x_scales: &GpuBuffer,
    grouped_act_qs: &GpuBuffer,
    grouped_act_scales: &GpuBuffer,
    grouped_out: &GpuBuffer,
    shared_out: Option<(&GpuBuffer, &GpuBuffer)>,
    out: &GpuBuffer,
    batch: usize,
    n_experts: usize,
    h: usize,
    d_ff: usize,
    k_used: usize,
    gu_qs_row_stride_u32: usize,
    gu_scales_per_row_u32: usize,
    down_qs_row_stride_u32: usize,
    down_scales_per_row_u32: usize,
    enable_wmma: bool,
    act_kind: u32,
    situ_beta: f32,
    situ_linear_beta: f32,
) {
    let total_slots = batch * k_used;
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
    }
    dev.record_launch();

    let use_h2048_fast = h == 2048
        && d_ff.is_multiple_of(32)
        && (dev.profile.plane_dim == 64 || dev.profile.plane_dim == 32)
        && gate_qs.len.is_multiple_of(4)
        && up_qs.len.is_multiple_of(4)
        && x_qs.len.is_multiple_of(4)
        && gu_qs_row_stride_u32.is_multiple_of(4);
    let use_d512_fast = d_ff == 512
        && h.is_multiple_of(64)
        && (dev.profile.plane_dim == 64 || dev.profile.plane_dim == 32)
        && down_qs.len.is_multiple_of(4)
        && grouped_act_qs.len.is_multiple_of(4)
        && down_qs_row_stride_u32.is_multiple_of(4);

    let use_wmma_w32 = dev.profile.plane_dim == 32
        && dev.supports_cmma_f16_f32
        && enable_wmma
        && h.is_multiple_of(32)
        && d_ff.is_multiple_of(32)
        && x_qs.len.is_multiple_of(4)
        && gate_qs.len.is_multiple_of(4)
        && up_qs.len.is_multiple_of(4)
        && gu_qs_row_stride_u32.is_multiple_of(4);
    let use_wmma_down_w32 = use_wmma_w32
        && h.is_multiple_of(64)
        && down_qs.len.is_multiple_of(4)
        && grouped_act_qs.len.is_multiple_of(4)
        && down_qs_row_stride_u32.is_multiple_of(4);

    if !use_h2048_fast && !use_wmma_w32 {
        let blocks_h = (h / 32) as u32;
        unsafe {
            moe_gather_q8_1_kernel::launch_unchecked(
                &dev.client,
                CubeCount::Static(total_slots as u32, 1, 1),
                CubeDim::new_1d(256),
                x_qs.as_arg(),
                x_scales.as_arg(),
                sorted_tok.as_arg(),
                grouped_x_qs.as_arg(),
                grouped_x_scales.as_arg(),
                blocks_h,
            );
        }
        dev.record_launch();
    }

    let blocks_ff = (d_ff / 32) as u32;
    if use_wmma_w32 && h.is_multiple_of(64) {
        unsafe {
            moe_grouped_gate_up_swiglu_wmma_bk64_f16_w32_kernel::launch_unchecked(
                &dev.client,
                CubeCount::Static(blocks_ff, n_experts as u32, 1),
                CubeDim::new_1d(128),
                gate_qs.as_vec4_arg(),
                gate_scales.as_f16_arg(),
                up_qs.as_vec4_arg(),
                up_scales.as_f16_arg(),
                x_qs.as_vec4_arg(),
                x_scales.as_arg(),
                sorted_tok.as_arg(),
                expert_offsets.as_arg(),
                grouped_act_qs.as_arg(),
                grouped_act_scales.as_arg(),
                d_ff as u32,
                h as u32,
                gu_qs_row_stride_u32 as u32,
                gu_scales_per_row_u32 as u32,
                situ_beta,
                situ_linear_beta,
                act_kind,
            );
        }
    } else if use_wmma_w32 {
        unsafe {
            moe_grouped_gate_up_swiglu_wmma_f16_w32_kernel::launch_unchecked(
                &dev.client,
                CubeCount::Static(blocks_ff, n_experts as u32, 1),
                CubeDim::new_1d(128),
                gate_qs.as_vec4_arg(),
                gate_scales.as_f16_arg(),
                up_qs.as_vec4_arg(),
                up_scales.as_f16_arg(),
                x_qs.as_vec4_arg(),
                x_scales.as_arg(),
                sorted_tok.as_arg(),
                expert_offsets.as_arg(),
                grouped_act_qs.as_arg(),
                grouped_act_scales.as_arg(),
                d_ff as u32,
                h as u32,
                gu_qs_row_stride_u32 as u32,
                gu_scales_per_row_u32 as u32,
                situ_beta,
                situ_linear_beta,
                act_kind,
            );
        }
    } else if use_h2048_fast {
        if dev.profile.plane_dim == 32 {
            unsafe {
                moe_grouped_gate_up_swiglu_h2048_w32_kernel::launch_unchecked(
                    &dev.client,
                    CubeCount::Static(blocks_ff, n_experts as u32, 1),
                    CubeDim::new_1d(256),
                    gate_qs.as_vec4_arg(),
                    gate_scales.as_f16_arg(),
                    up_qs.as_vec4_arg(),
                    up_scales.as_f16_arg(),
                    x_qs.as_vec4_arg(),
                    x_scales.as_arg(),
                    sorted_tok.as_arg(),
                    expert_offsets.as_arg(),
                    grouped_act_qs.as_arg(),
                    grouped_act_scales.as_arg(),
                    d_ff as u32,
                    h as u32,
                    gu_qs_row_stride_u32 as u32,
                    gu_scales_per_row_u32 as u32,
                    situ_beta,
                    situ_linear_beta,
                    act_kind,
                );
            }
        } else {
            unsafe {
                moe_grouped_gate_up_swiglu_h2048_w64_kernel::launch_unchecked(
                    &dev.client,
                    CubeCount::Static(blocks_ff, n_experts as u32, 1),
                    CubeDim::new_1d(256),
                    gate_qs.as_vec4_arg(),
                    gate_scales.as_f16_arg(),
                    up_qs.as_vec4_arg(),
                    up_scales.as_f16_arg(),
                    x_qs.as_vec4_arg(),
                    x_scales.as_arg(),
                    sorted_tok.as_arg(),
                    expert_offsets.as_arg(),
                    grouped_act_qs.as_arg(),
                    grouped_act_scales.as_arg(),
                    d_ff as u32,
                    h as u32,
                    gu_qs_row_stride_u32 as u32,
                    gu_scales_per_row_u32 as u32,
                    situ_beta,
                    situ_linear_beta,
                    act_kind,
                );
            }
        }
    } else {
        unsafe {
            moe_grouped_gate_up_swiglu_q8_0_q8_1_kernel::launch_unchecked(
                &dev.client,
                CubeCount::Static(blocks_ff, n_experts as u32, 1),
                CubeDim::new_1d(256),
                gate_qs.as_vec4_arg(),
                gate_scales.as_f16_arg(),
                up_qs.as_vec4_arg(),
                up_scales.as_f16_arg(),
                grouped_x_qs.as_vec4_arg(),
                grouped_x_scales.as_arg(),
                expert_offsets.as_arg(),
                grouped_act_qs.as_arg(),
                grouped_act_scales.as_arg(),
                d_ff as u32,
                h as u32,
                gu_qs_row_stride_u32 as u32,
                gu_scales_per_row_u32 as u32,
                situ_beta,
                situ_linear_beta,
                act_kind,
            );
        }
    }
    dev.record_launch();

    if use_wmma_down_w32 && d_ff.is_multiple_of(64) {
        let h_tiles64 = (h / 64) as u32;
        unsafe {
            moe_grouped_down_wmma_bk64_f16_w32_kernel::launch_unchecked(
                &dev.client,
                CubeCount::Static(h_tiles64, n_experts as u32, 1),
                CubeDim::new_1d(128),
                down_qs.as_vec4_arg(),
                down_scales.as_f16_arg(),
                grouped_act_qs.as_vec4_arg(),
                grouped_act_scales.as_arg(),
                expert_offsets.as_arg(),
                sorted_w.as_arg(),
                grouped_out.as_arg(),
                h as u32,
                d_ff as u32,
                down_qs_row_stride_u32 as u32,
                down_scales_per_row_u32 as u32,
            );
        }
    } else if use_wmma_down_w32 {
        let h_tiles64 = (h / 64) as u32;
        unsafe {
            moe_grouped_down_wmma_f16_w32_kernel::launch_unchecked(
                &dev.client,
                CubeCount::Static(h_tiles64, n_experts as u32, 1),
                CubeDim::new_1d(128),
                down_qs.as_vec4_arg(),
                down_scales.as_f16_arg(),
                grouped_act_qs.as_vec4_arg(),
                grouped_act_scales.as_arg(),
                expert_offsets.as_arg(),
                sorted_w.as_arg(),
                grouped_out.as_arg(),
                h as u32,
                d_ff as u32,
                down_qs_row_stride_u32 as u32,
                down_scales_per_row_u32 as u32,
            );
        }
    } else if use_d512_fast {
        let h_tiles64 = (h / 64) as u32;
        unsafe {
            moe_grouped_down_d512_w64_kernel::launch_unchecked(
                &dev.client,
                CubeCount::Static(h_tiles64, n_experts as u32, 1),
                CubeDim::new_1d(256),
                down_qs.as_vec4_arg(),
                down_scales.as_f16_arg(),
                grouped_act_qs.as_vec4_arg(),
                grouped_act_scales.as_arg(),
                expert_offsets.as_arg(),
                sorted_w.as_arg(),
                grouped_out.as_arg(),
                h as u32,
                down_qs_row_stride_u32 as u32,
                down_scales_per_row_u32 as u32,
            );
        }
    } else {
        let h_tiles = h.div_ceil(16) as u32;
        unsafe {
            moe_grouped_down_q8_0_q8_1_kernel::launch_unchecked(
                &dev.client,
                CubeCount::Static(h_tiles, n_experts as u32, 1),
                CubeDim::new_1d(256),
                down_qs.as_vec4_arg(),
                down_scales.as_f16_arg(),
                grouped_act_qs.as_vec4_arg(),
                grouped_act_scales.as_arg(),
                expert_offsets.as_arg(),
                sorted_w.as_arg(),
                grouped_out.as_arg(),
                h as u32,
                d_ff as u32,
                down_qs_row_stride_u32 as u32,
                down_scales_per_row_u32 as u32,
            );
        }
    }
    dev.record_launch();

    let (has_shared, sh_out, sh_gate) = match shared_out {
        Some((so, sg)) => (true, so, sg),
        None => (false, out, out),
    };
    let cubes = (batch * h).div_ceil(256) as u32;
    unsafe {
        moe_scatter_reduce_shared_kernel::launch_unchecked(
            &dev.client,
            CubeCount::Static(cubes, 1, 1),
            CubeDim::new_1d(256),
            grouped_out.as_arg(),
            slot_to_sorted.as_arg(),
            sh_out.as_arg(),
            sh_gate.as_arg(),
            out.as_arg(),
            batch as u32,
            h as u32,
            k_used as u32,
            has_shared,
        );
    }
    dev.record_launch();
}
