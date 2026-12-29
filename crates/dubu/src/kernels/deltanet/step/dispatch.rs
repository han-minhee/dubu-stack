use super::super::*;
use super::{
    deltanet_conv1d_split_l2norm_kernel, deltanet_conv1d_split_l2norm_parallel_kernel,
    deltanet_conv1d_update_state_kernel, deltanet_gates_kernel, gated_delta_rule_step_128_kernel,
    gated_delta_rule_step_128_w16_vec4_kernel,
    gated_delta_rule_step_128_w16_vec4_norm_q8_1_b1_kernel,
    gated_delta_rule_step_128_w32_vec4_kernel,
    gated_delta_rule_step_128_w32_vec4_norm_q8_1_b1_kernel, gated_delta_rule_step_kernel,
    ssm_conv1d_kernel,
};
use crate::kernels::backend::{Device, GpuBuffer};

#[allow(clippy::too_many_arguments)]
pub fn ssm_conv1d_strided(
    dev: &Device,
    x: &GpuBuffer,
    conv_state: &GpuBuffer,
    conv_weight: &GpuBuffer,
    out: &GpuBuffer,
    batch: usize,
    x_stride: usize,
    channels: usize,
    kernel_size: usize,
    dilation: usize,
    apply_silu: bool,
) {
    ssm_conv1d_strided_row(
        dev,
        x,
        conv_state,
        conv_weight,
        out,
        batch,
        0,
        x_stride,
        channels,
        kernel_size,
        dilation,
        apply_silu,
    );
}
/// Update one sequence's `conv_state` for slot `slot_idx` inside a batched `x [B, x_stride]`.
#[allow(clippy::too_many_arguments)]
pub fn ssm_conv1d_slot(
    dev: &Device,
    x: &GpuBuffer,
    conv_state: &GpuBuffer,
    conv_weight: &GpuBuffer,
    out: &GpuBuffer,
    slot_idx: usize,
    x_stride: usize,
    channels: usize,
    kernel_size: usize,
    dilation: usize,
    apply_silu: bool,
) {
    ssm_conv1d_strided_row(
        dev,
        x,
        conv_state,
        conv_weight,
        out,
        1,
        slot_idx,
        x_stride,
        channels,
        kernel_size,
        dilation,
        apply_silu,
    );
}
/// Multi-slot batched [`ssm_conv1d_slot`] updating `conv_states.len()` independent sequences in a
/// single Wave32 HIPRTC launch on RDNA HIP (with automatic per-slot fallback on other backends).
#[allow(clippy::too_many_arguments)]
pub fn ssm_conv1d_slots(
    dev: &Device,
    x: &GpuBuffer,
    conv_states: &[&GpuBuffer],
    conv_weight: &GpuBuffer,
    out: &GpuBuffer,
    x_stride: usize,
    channels: usize,
    kernel_size: usize,
    dilation: usize,
    apply_silu: bool,
) {
    if conv_states.is_empty() {
        return;
    }
    #[cfg(all(feature = "hip", target_os = "linux"))]
    if conv_states.len() > 1
        && crate::kernels::hiprtc::try_ssm_conv1d_batched_w32(
            dev,
            x,
            conv_states,
            conv_weight,
            out,
            x_stride,
            channels,
            kernel_size,
            dilation,
            apply_silu,
        )
    {
        return;
    }
    for (b, st) in conv_states.iter().enumerate() {
        ssm_conv1d_slot(
            dev,
            x,
            st,
            conv_weight,
            out,
            b,
            x_stride,
            channels,
            kernel_size,
            dilation,
            apply_silu,
        );
    }
}
#[allow(clippy::too_many_arguments)]
pub(crate) fn ssm_conv1d_strided_row(
    dev: &Device,
    x: &GpuBuffer,
    conv_state: &GpuBuffer,
    conv_weight: &GpuBuffer,
    out: &GpuBuffer,
    batch: usize,
    row_offset: usize,
    x_stride: usize,
    channels: usize,
    kernel_size: usize,
    dilation: usize,
    apply_silu: bool,
) {
    let hist = (kernel_size - 1) * dilation;
    assert!(
        hist <= MAX_CONV_HIST,
        "conv history (kernel_size-1)*dilation={hist} exceeds MAX_CONV_HIST={MAX_CONV_HIST}"
    );
    let cubes = (channels as u32).div_ceil(MAX_CHANNELS_PER_CUBE as u32);
    unsafe {
        ssm_conv1d_kernel::launch_unchecked(
            &dev.client,
            CubeCount::Static(cubes, 1, 1),
            CubeDim::new_1d(MAX_CHANNELS_PER_CUBE as u32),
            x.as_arg(),
            conv_state.as_arg(),
            conv_weight.as_arg(),
            out.as_arg(),
            batch as u32,
            row_offset as u32,
            x_stride as u32,
            channels as u32,
            kernel_size as u32,
            dilation as u32,
            apply_silu,
        );
    }
    dev.record_launch();
}
#[allow(clippy::too_many_arguments)]
pub fn ssm_conv1d(
    dev: &Device,
    x: &GpuBuffer,
    conv_state: &GpuBuffer,
    conv_weight: &GpuBuffer,
    out: &GpuBuffer,
    batch: usize,
    channels: usize,
    kernel_size: usize,
    dilation: usize,
    apply_silu: bool,
) {
    ssm_conv1d_strided(
        dev,
        x,
        conv_state,
        conv_weight,
        out,
        batch,
        channels,
        channels,
        kernel_size,
        dilation,
        apply_silu,
    );
}
#[allow(clippy::too_many_arguments)]
pub fn gated_delta_rule_step(
    dev: &Device,
    q: &GpuBuffer,
    k: &GpuBuffer,
    v: &GpuBuffer,
    beta: &GpuBuffer,
    g: &GpuBuffer,
    ssm_state: &GpuBuffer,
    out: &GpuBuffer,
    batch: usize,
    n_k_heads: usize,
    n_v_heads: usize,
    d_k: usize,
    d_v: usize,
    q_scale: f32,
) {
    if d_k == 128 && d_v.is_multiple_of(8) && dev.profile.plane_dim == 64 {
        let tiles_v = d_v / 8;
        let total_wgs = (n_v_heads * tiles_v) as u32;
        unsafe {
            gated_delta_rule_step_128_kernel::launch_unchecked(
                &dev.client,
                CubeCount::Static(total_wgs, 1, 1),
                CubeDim::new_2d(64, 4),
                q.as_arg(),
                k.as_arg(),
                v.as_arg(),
                beta.as_arg(),
                g.as_arg(),
                g.as_arg(),
                ssm_state.as_arg(),
                out.as_arg(),
                batch as u32,
                0u32,
                n_k_heads as u32,
                n_v_heads as u32,
                d_v as u32,
                q_scale,
                0,
                0,
                false,
            );
        }
        dev.record_launch();
        return;
    }

    if d_k == 128
        && d_v.is_multiple_of(8)
        && dev.has_fixed_plane_dim(32)
        && q.len.is_multiple_of(4)
        && k.len.is_multiple_of(4)
        && ssm_state.len.is_multiple_of(4)
    {
        let tiles_v = d_v / 8;
        let total_wgs = (n_v_heads * tiles_v) as u32;
        unsafe {
            gated_delta_rule_step_128_w32_vec4_kernel::launch_unchecked(
                &dev.client,
                CubeCount::Static(total_wgs, 1, 1),
                CubeDim::new_2d(32, 4),
                q.as_vec4_arg(),
                k.as_vec4_arg(),
                v.as_arg(),
                beta.as_arg(),
                g.as_arg(),
                g.as_arg(),
                ssm_state.as_vec4_arg(),
                out.as_arg(),
                batch as u32,
                0u32,
                n_k_heads as u32,
                n_v_heads as u32,
                d_v as u32,
                q_scale,
                0,
                0,
                false,
            );
        }
        dev.record_launch();
        return;
    }

    if d_k == 128
        && d_v.is_multiple_of(8)
        && dev.plane_size_min >= 16
        && q.len.is_multiple_of(4)
        && k.len.is_multiple_of(4)
        && ssm_state.len.is_multiple_of(4)
    {
        let tiles_v = d_v / 8;
        let total_wgs = (n_v_heads * tiles_v) as u32;
        unsafe {
            gated_delta_rule_step_128_w16_vec4_kernel::launch_unchecked(
                &dev.client,
                CubeCount::Static(total_wgs, 1, 1),
                CubeDim::new_1d(64),
                q.as_vec4_arg(),
                k.as_vec4_arg(),
                v.as_arg(),
                beta.as_arg(),
                g.as_arg(),
                g.as_arg(),
                ssm_state.as_vec4_arg(),
                out.as_arg(),
                batch as u32,
                0u32,
                n_k_heads as u32,
                n_v_heads as u32,
                d_v as u32,
                q_scale,
                0,
                0,
                false,
            );
        }
        dev.record_launch();
        return;
    }

    let cube_dim = (d_v as u32).max(dev.profile.plane_dim).min(256);
    unsafe {
        gated_delta_rule_step_kernel::launch_unchecked(
            &dev.client,
            CubeCount::Static(n_v_heads as u32, 1, 1),
            CubeDim::new_1d(cube_dim),
            q.as_arg(),
            k.as_arg(),
            v.as_arg(),
            beta.as_arg(),
            g.as_arg(),
            ssm_state.as_arg(),
            out.as_arg(),
            batch as u32,
            0u32,
            n_k_heads as u32,
            n_v_heads as u32,
            d_k as u32,
            d_v as u32,
            q_scale,
        );
    }
    dev.record_launch();
}
/// Slot-indexed [`gated_delta_rule_step`] updating one sequence's `ssm_state` for `slot_idx`.
#[allow(clippy::too_many_arguments)]
pub fn gated_delta_rule_step_slot(
    dev: &Device,
    q: &GpuBuffer,
    k: &GpuBuffer,
    v: &GpuBuffer,
    beta: &GpuBuffer,
    g: &GpuBuffer,
    ssm_state: &GpuBuffer,
    out: &GpuBuffer,
    slot_idx: usize,
    n_k_heads: usize,
    n_v_heads: usize,
    d_k: usize,
    d_v: usize,
    q_scale: f32,
) {
    if d_k == 128
        && d_v.is_multiple_of(8)
        && dev.plane_size_min >= 16
        && q.len.is_multiple_of(4)
        && k.len.is_multiple_of(4)
        && ssm_state.len.is_multiple_of(4)
    {
        let tiles_v = d_v / 8;
        let total_wgs = (n_v_heads * tiles_v) as u32;
        unsafe {
            gated_delta_rule_step_128_w16_vec4_kernel::launch_unchecked(
                &dev.client,
                CubeCount::Static(total_wgs, 1, 1),
                CubeDim::new_1d(64),
                q.as_vec4_arg(),
                k.as_vec4_arg(),
                v.as_arg(),
                beta.as_arg(),
                g.as_arg(),
                g.as_arg(),
                ssm_state.as_vec4_arg(),
                out.as_arg(),
                1u32,
                slot_idx as u32,
                n_k_heads as u32,
                n_v_heads as u32,
                d_v as u32,
                q_scale,
                0,
                0,
                false,
            );
        }
        dev.record_launch();
        return;
    }

    let cube_dim = (d_v as u32).max(dev.profile.plane_dim).min(256);
    unsafe {
        gated_delta_rule_step_kernel::launch_unchecked(
            &dev.client,
            CubeCount::Static(n_v_heads as u32, 1, 1),
            CubeDim::new_1d(cube_dim),
            q.as_arg(),
            k.as_arg(),
            v.as_arg(),
            beta.as_arg(),
            g.as_arg(),
            ssm_state.as_arg(),
            out.as_arg(),
            1u32,
            slot_idx as u32,
            n_k_heads as u32,
            n_v_heads as u32,
            d_k as u32,
            d_v as u32,
            q_scale,
        );
    }
    dev.record_launch();
}
/// Fast path fusing `[beta_raw, alpha_raw]` gate calculation into `gated_delta_rule_step`.
#[allow(clippy::too_many_arguments)]
pub fn gated_delta_rule_step_fused_gates(
    dev: &Device,
    q: &GpuBuffer,
    k: &GpuBuffer,
    v: &GpuBuffer,
    beta_alpha: &GpuBuffer,
    dt_bias: &GpuBuffer,
    ssm_a: &GpuBuffer,
    ssm_state: &GpuBuffer,
    out: &GpuBuffer,
    batch: usize,
    n_k_heads: usize,
    n_v_heads: usize,
    d_k: usize,
    d_v: usize,
    q_scale: f32,
) {
    gated_delta_rule_step_fused_gates_strided(
        dev,
        q,
        k,
        v,
        beta_alpha,
        dt_bias,
        ssm_a,
        ssm_state,
        out,
        batch,
        n_k_heads,
        n_v_heads,
        d_k,
        d_v,
        q_scale,
        0,
        2 * n_v_heads,
    );
}
/// Fast path fusing `[beta_raw, alpha_raw]` gate calculation from a strided projection buffer.
#[allow(clippy::too_many_arguments)]
pub fn gated_delta_rule_step_fused_gates_strided(
    dev: &Device,
    q: &GpuBuffer,
    k: &GpuBuffer,
    v: &GpuBuffer,
    beta_alpha: &GpuBuffer,
    dt_bias: &GpuBuffer,
    ssm_a: &GpuBuffer,
    ssm_state: &GpuBuffer,
    out: &GpuBuffer,
    batch: usize,
    n_k_heads: usize,
    n_v_heads: usize,
    d_k: usize,
    d_v: usize,
    q_scale: f32,
    ba_offset: usize,
    ba_stride: usize,
) {
    gated_delta_rule_step_fused_gates_inner(
        dev, q, k, v, beta_alpha, dt_bias, ssm_a, ssm_state, out, batch, 0, n_k_heads, n_v_heads,
        d_k, d_v, q_scale, ba_offset, ba_stride,
    );
}
/// Fused Wave32 `B=1` Gated DeltaNet step + per-head RMSNorm * sigmoid(z) + `Q8_1` quantization
/// (`d_k == 128`, `d_v % 32 == 0`, `d_v <= 256`).
#[allow(clippy::too_many_arguments)]
pub fn gated_delta_rule_step_fused_gates_gated_rms_q8_1_strided_b1(
    dev: &Device,
    q: &GpuBuffer,
    k: &GpuBuffer,
    v: &GpuBuffer,
    beta_alpha: &GpuBuffer,
    dt_bias: &GpuBuffer,
    ssm_a: &GpuBuffer,
    ssm_state: &GpuBuffer,
    norm_w: &GpuBuffer,
    z: &GpuBuffer,
    x_q8_qs: &GpuBuffer,
    x_q8_scales: &GpuBuffer,
    n_k_heads: usize,
    n_v_heads: usize,
    d_k: usize,
    d_v: usize,
    q_scale: f32,
    ba_offset: usize,
    z_offset: usize,
    eps: f32,
) {
    gated_delta_rule_step_fused_gates_gated_rms_q8_1_inner(
        dev,
        q,
        k,
        v,
        beta_alpha,
        dt_bias,
        ssm_a,
        ssm_state,
        norm_w,
        z,
        x_q8_qs,
        x_q8_scales,
        n_k_heads,
        n_v_heads,
        d_k,
        d_v,
        q_scale,
        ba_offset,
        z_offset,
        eps,
        false,
        None,
    );
}
/// Fused `B=1` Gated DeltaNet step + per-head RMSNorm * sigmoid(z) + block-32 FWHT + `Q8_1`
/// quantization for `U_PROG24` `ssm_out` projections (`d_k == 128`, `d_v % 32 == 0`, `d_v <= 256`).
#[allow(clippy::too_many_arguments)]
pub fn gated_delta_rule_step_fused_gates_gated_rms_fwht_q8_1_strided_b1(
    dev: &Device,
    q: &GpuBuffer,
    k: &GpuBuffer,
    v: &GpuBuffer,
    beta_alpha: &GpuBuffer,
    dt_bias: &GpuBuffer,
    ssm_a: &GpuBuffer,
    ssm_state: &GpuBuffer,
    norm_w: &GpuBuffer,
    z: &GpuBuffer,
    x_q8_qs: &GpuBuffer,
    x_q8_scales: &GpuBuffer,
    n_k_heads: usize,
    n_v_heads: usize,
    d_k: usize,
    d_v: usize,
    q_scale: f32,
    ba_offset: usize,
    z_offset: usize,
    eps: f32,
) {
    gated_delta_rule_step_fused_gates_gated_rms_q8_1_inner(
        dev,
        q,
        k,
        v,
        beta_alpha,
        dt_bias,
        ssm_a,
        ssm_state,
        norm_w,
        z,
        x_q8_qs,
        x_q8_scales,
        n_k_heads,
        n_v_heads,
        d_k,
        d_v,
        q_scale,
        ba_offset,
        z_offset,
        eps,
        true,
        None,
    );
}
/// Fused `B=1` Gated DeltaNet step + per-head RMSNorm * sigmoid(z) + block-32 FWHT + `Q8_1_BlockSum`
/// (`d_k == 128`, `d_v % 32 == 0`, `d_v <= 256`) for all v3 `dp4a` `ssm_out` projections.
#[allow(clippy::too_many_arguments)]
pub fn gated_delta_rule_step_fused_gates_gated_rms_fwht_q8_1_blocksum_strided_b1(
    dev: &Device,
    q: &GpuBuffer,
    k: &GpuBuffer,
    v: &GpuBuffer,
    beta_alpha: &GpuBuffer,
    dt_bias: &GpuBuffer,
    ssm_a: &GpuBuffer,
    ssm_state: &GpuBuffer,
    norm_w: &GpuBuffer,
    z: &GpuBuffer,
    x_q8_qs: &GpuBuffer,
    x_q8_scales: &GpuBuffer,
    x_q8_sums: &GpuBuffer,
    n_k_heads: usize,
    n_v_heads: usize,
    d_k: usize,
    d_v: usize,
    q_scale: f32,
    ba_offset: usize,
    z_offset: usize,
    eps: f32,
) {
    gated_delta_rule_step_fused_gates_gated_rms_q8_1_inner(
        dev,
        q,
        k,
        v,
        beta_alpha,
        dt_bias,
        ssm_a,
        ssm_state,
        norm_w,
        z,
        x_q8_qs,
        x_q8_scales,
        n_k_heads,
        n_v_heads,
        d_k,
        d_v,
        q_scale,
        ba_offset,
        z_offset,
        eps,
        true,
        Some(x_q8_sums),
    );
}
#[allow(clippy::too_many_arguments)]
pub(crate) fn gated_delta_rule_step_fused_gates_gated_rms_q8_1_inner(
    dev: &Device,
    q: &GpuBuffer,
    k: &GpuBuffer,
    v: &GpuBuffer,
    beta_alpha: &GpuBuffer,
    dt_bias: &GpuBuffer,
    ssm_a: &GpuBuffer,
    ssm_state: &GpuBuffer,
    norm_w: &GpuBuffer,
    z: &GpuBuffer,
    x_q8_qs: &GpuBuffer,
    x_q8_scales: &GpuBuffer,
    n_k_heads: usize,
    n_v_heads: usize,
    d_k: usize,
    d_v: usize,
    q_scale: f32,
    ba_offset: usize,
    z_offset: usize,
    eps: f32,
    apply_fwht: bool,
    x_q8_sums: Option<&GpuBuffer>,
) {
    assert!(
        d_k == 128
            && d_v.is_multiple_of(32)
            && d_v <= 256
            && dev.plane_size_min >= 16
            && q.len.is_multiple_of(4)
            && k.len.is_multiple_of(4)
            && ssm_state.len.is_multiple_of(4),
        "gated_delta_rule_step_fused_gates_gated_rms_q8_1_strided_b1 requires dk=128, dv%32==0, dv<=256, plane_size_min>=16, vec4 alignment"
    );
    let write_sums = x_q8_sums.is_some();
    let sums_buf = x_q8_sums.unwrap_or(x_q8_qs);
    if dev.has_fixed_plane_dim(32) {
        unsafe {
            gated_delta_rule_step_128_w32_vec4_norm_q8_1_b1_kernel::launch_unchecked(
                &dev.client,
                CubeCount::Static(n_v_heads as u32, 1, 1),
                CubeDim::new_1d(256),
                q.as_vec4_arg(),
                k.as_vec4_arg(),
                v.as_arg(),
                beta_alpha.as_arg(),
                dt_bias.as_arg(),
                ssm_a.as_arg(),
                ssm_state.as_vec4_arg(),
                norm_w.as_arg(),
                z.as_arg(),
                x_q8_qs.as_arg(),
                x_q8_scales.as_arg(),
                sums_buf.as_arg(),
                n_k_heads as u32,
                n_v_heads as u32,
                d_v as u32,
                q_scale,
                ba_offset as u32,
                z_offset as u32,
                eps,
                apply_fwht,
                write_sums,
            );
        }
    } else {
        unsafe {
            gated_delta_rule_step_128_w16_vec4_norm_q8_1_b1_kernel::launch_unchecked(
                &dev.client,
                CubeCount::Static(n_v_heads as u32, 1, 1),
                CubeDim::new_1d(128),
                q.as_vec4_arg(),
                k.as_vec4_arg(),
                v.as_arg(),
                beta_alpha.as_arg(),
                dt_bias.as_arg(),
                ssm_a.as_arg(),
                ssm_state.as_vec4_arg(),
                norm_w.as_arg(),
                z.as_arg(),
                x_q8_qs.as_arg(),
                x_q8_scales.as_arg(),
                sums_buf.as_arg(),
                n_k_heads as u32,
                n_v_heads as u32,
                d_v as u32,
                q_scale,
                ba_offset as u32,
                z_offset as u32,
                eps,
                apply_fwht,
                write_sums,
            );
        }
    }
    dev.record_launch();
}
/// Slot-indexed [`gated_delta_rule_step_fused_gates_strided`] updating one sequence's `ssm_state`.
#[allow(clippy::too_many_arguments)]
pub fn gated_delta_rule_step_fused_gates_slot(
    dev: &Device,
    q: &GpuBuffer,
    k: &GpuBuffer,
    v: &GpuBuffer,
    beta_alpha: &GpuBuffer,
    dt_bias: &GpuBuffer,
    ssm_a: &GpuBuffer,
    ssm_state: &GpuBuffer,
    out: &GpuBuffer,
    slot_idx: usize,
    n_k_heads: usize,
    n_v_heads: usize,
    d_k: usize,
    d_v: usize,
    q_scale: f32,
    ba_offset: usize,
    ba_stride: usize,
) {
    gated_delta_rule_step_fused_gates_inner(
        dev, q, k, v, beta_alpha, dt_bias, ssm_a, ssm_state, out, 1, slot_idx, n_k_heads,
        n_v_heads, d_k, d_v, q_scale, ba_offset, ba_stride,
    );
}
/// Multi-slot batched [`gated_delta_rule_step_fused_gates_slot`] updating `ssm_states.len()`
/// independent sequences in a single Wave32 HIPRTC launch on RDNA HIP (`dk == 128`, `dv % 8 == 0`),
/// falling back cleanly to per-slot launches on other backends.
#[allow(clippy::too_many_arguments)]
pub fn gated_delta_rule_step_fused_gates_slots(
    dev: &Device,
    q: &GpuBuffer,
    k: &GpuBuffer,
    v: &GpuBuffer,
    beta_alpha: &GpuBuffer,
    dt_bias: &GpuBuffer,
    ssm_a: &GpuBuffer,
    ssm_states: &[&GpuBuffer],
    out: &GpuBuffer,
    n_k_heads: usize,
    n_v_heads: usize,
    d_k: usize,
    d_v: usize,
    q_scale: f32,
    ba_offset: usize,
    ba_stride: usize,
) {
    if ssm_states.is_empty() {
        return;
    }
    #[cfg(all(feature = "hip", target_os = "linux"))]
    if ssm_states.len() > 1
        && crate::kernels::hiprtc::try_deltanet_step_128_fused_gates_batched_w32(
            dev, q, k, v, beta_alpha, dt_bias, ssm_a, ssm_states, out, n_k_heads, n_v_heads, d_k,
            d_v, q_scale, ba_offset, ba_stride,
        )
    {
        return;
    }
    for (b, st) in ssm_states.iter().enumerate() {
        gated_delta_rule_step_fused_gates_slot(
            dev, q, k, v, beta_alpha, dt_bias, ssm_a, st, out, b, n_k_heads, n_v_heads, d_k, d_v,
            q_scale, ba_offset, ba_stride,
        );
    }
}
#[allow(clippy::too_many_arguments)]
pub(crate) fn gated_delta_rule_step_fused_gates_inner(
    dev: &Device,
    q: &GpuBuffer,
    k: &GpuBuffer,
    v: &GpuBuffer,
    beta_alpha: &GpuBuffer,
    dt_bias: &GpuBuffer,
    ssm_a: &GpuBuffer,
    ssm_state: &GpuBuffer,
    out: &GpuBuffer,
    batch: usize,
    row_offset: usize,
    n_k_heads: usize,
    n_v_heads: usize,
    d_k: usize,
    d_v: usize,
    q_scale: f32,
    ba_offset: usize,
    ba_stride: usize,
) {
    let can_w32_vec4 = d_k == 128
        && d_v.is_multiple_of(8)
        && dev.has_fixed_plane_dim(32)
        && q.len.is_multiple_of(4)
        && k.len.is_multiple_of(4)
        && ssm_state.len.is_multiple_of(4);
    let can_w16_vec4 = d_k == 128
        && d_v.is_multiple_of(8)
        && dev.plane_size_min >= 16
        && q.len.is_multiple_of(4)
        && k.len.is_multiple_of(4)
        && ssm_state.len.is_multiple_of(4);
    assert!(
        (d_k == 128 && d_v.is_multiple_of(8) && dev.profile.plane_dim == 64)
            || can_w32_vec4
            || can_w16_vec4,
        "gated_delta_rule_step_fused_gates requires dk=128, dv%8==0, plane_dim=64 or plane_size_min>=16(vec4)"
    );
    let tiles_v = d_v / 8;
    let total_wgs = (n_v_heads * tiles_v) as u32;
    if can_w32_vec4 {
        unsafe {
            gated_delta_rule_step_128_w32_vec4_kernel::launch_unchecked(
                &dev.client,
                CubeCount::Static(total_wgs, 1, 1),
                CubeDim::new_2d(32, 4),
                q.as_vec4_arg(),
                k.as_vec4_arg(),
                v.as_arg(),
                beta_alpha.as_arg(),
                dt_bias.as_arg(),
                ssm_a.as_arg(),
                ssm_state.as_vec4_arg(),
                out.as_arg(),
                batch as u32,
                row_offset as u32,
                n_k_heads as u32,
                n_v_heads as u32,
                d_v as u32,
                q_scale,
                ba_offset as u32,
                ba_stride as u32,
                true,
            );
        }
        dev.record_launch();
        return;
    }
    if can_w16_vec4 && dev.profile.plane_dim != 64 {
        unsafe {
            gated_delta_rule_step_128_w16_vec4_kernel::launch_unchecked(
                &dev.client,
                CubeCount::Static(total_wgs, 1, 1),
                CubeDim::new_1d(64),
                q.as_vec4_arg(),
                k.as_vec4_arg(),
                v.as_arg(),
                beta_alpha.as_arg(),
                dt_bias.as_arg(),
                ssm_a.as_arg(),
                ssm_state.as_vec4_arg(),
                out.as_arg(),
                batch as u32,
                row_offset as u32,
                n_k_heads as u32,
                n_v_heads as u32,
                d_v as u32,
                q_scale,
                ba_offset as u32,
                ba_stride as u32,
                true,
            );
        }
        dev.record_launch();
        return;
    }
    unsafe {
        gated_delta_rule_step_128_kernel::launch_unchecked(
            &dev.client,
            CubeCount::Static(total_wgs, 1, 1),
            CubeDim::new_2d(64, 4),
            q.as_arg(),
            k.as_arg(),
            v.as_arg(),
            beta_alpha.as_arg(),
            dt_bias.as_arg(),
            ssm_a.as_arg(),
            ssm_state.as_arg(),
            out.as_arg(),
            batch as u32,
            row_offset as u32,
            n_k_heads as u32,
            n_v_heads as u32,
            d_v as u32,
            q_scale,
            ba_offset as u32,
            ba_stride as u32,
            true,
        );
    }
    dev.record_launch();
}
#[allow(clippy::too_many_arguments)]
pub fn deltanet_conv1d_split_l2norm(
    dev: &Device,
    qkv_gate: &GpuBuffer,
    conv_state: &GpuBuffer,
    conv_weight: &GpuBuffer,
    q_out: &GpuBuffer,
    k_out: &GpuBuffer,
    v_out: &GpuBuffer,
    batch: usize,
    x_stride: usize,
    n_k_heads: usize,
    n_v_heads: usize,
    d_k: usize,
    d_v: usize,
    kernel_size: usize,
    eps: f32,
) {
    let pdim = dev.profile.plane_dim as usize;
    let conv_ch = 2 * n_k_heads * d_k + n_v_heads * d_v;
    assert!(
        d_k <= 4 * pdim
            && d_v <= 4 * pdim
            && d_k <= MAX_CHANNELS_PER_CUBE
            && d_v <= MAX_CHANNELS_PER_CUBE
            && kernel_size >= 1
            && (kernel_size - 1) <= MAX_CONV_HIST,
        "deltanet_conv1d_split_l2norm shape unsupported: dk={d_k}, dv={d_v}, k={kernel_size}, plane_dim={pdim}"
    );
    let total_heads = (2 * n_k_heads + n_v_heads) as u32;
    let hist = kernel_size - 1;
    if batch > 16 && batch > hist {
        let t_chunks = batch.div_ceil(32) as u32;
        unsafe {
            deltanet_conv1d_split_l2norm_parallel_kernel::launch_unchecked(
                &dev.client,
                CubeCount::Static(total_heads, t_chunks, 1),
                CubeDim::new_1d(pdim as u32),
                qkv_gate.as_arg(),
                conv_state.as_arg(),
                conv_weight.as_arg(),
                q_out.as_arg(),
                k_out.as_arg(),
                v_out.as_arg(),
                batch as u32,
                x_stride as u32,
                conv_ch as u32,
                n_k_heads as u32,
                n_v_heads as u32,
                d_k as u32,
                d_v as u32,
                kernel_size as u32,
                eps,
            );
        }
        dev.record_launch();
        if hist > 0 {
            let st_cubes = (conv_ch as u32).div_ceil(256);
            unsafe {
                deltanet_conv1d_update_state_kernel::launch_unchecked(
                    &dev.client,
                    CubeCount::Static(st_cubes, 1, 1),
                    CubeDim::new_1d(256),
                    qkv_gate.as_arg(),
                    conv_state.as_arg(),
                    batch as u32,
                    x_stride as u32,
                    conv_ch as u32,
                    hist as u32,
                );
            }
            dev.record_launch();
        }
        return;
    }
    unsafe {
        deltanet_conv1d_split_l2norm_kernel::launch_unchecked(
            &dev.client,
            CubeCount::Static(total_heads, 1, 1),
            CubeDim::new_1d(pdim as u32),
            qkv_gate.as_arg(),
            conv_state.as_arg(),
            conv_weight.as_arg(),
            q_out.as_arg(),
            k_out.as_arg(),
            v_out.as_arg(),
            batch as u32,
            0u32,
            x_stride as u32,
            conv_ch as u32,
            n_k_heads as u32,
            n_v_heads as u32,
            d_k as u32,
            d_v as u32,
            kernel_size as u32,
            eps,
        );
    }
    dev.record_launch();
}
/// Slot-indexed [`deltanet_conv1d_split_l2norm`] updating one sequence's `conv_state` for `slot_idx`.
#[allow(clippy::too_many_arguments)]
pub fn deltanet_conv1d_split_l2norm_slot(
    dev: &Device,
    qkv_gate: &GpuBuffer,
    conv_state: &GpuBuffer,
    conv_weight: &GpuBuffer,
    q_out: &GpuBuffer,
    k_out: &GpuBuffer,
    v_out: &GpuBuffer,
    slot_idx: usize,
    x_stride: usize,
    n_k_heads: usize,
    n_v_heads: usize,
    d_k: usize,
    d_v: usize,
    kernel_size: usize,
    eps: f32,
) {
    let pdim = dev.profile.plane_dim as usize;
    let conv_ch = 2 * n_k_heads * d_k + n_v_heads * d_v;
    let total_heads = (2 * n_k_heads + n_v_heads) as u32;
    unsafe {
        deltanet_conv1d_split_l2norm_kernel::launch_unchecked(
            &dev.client,
            CubeCount::Static(total_heads, 1, 1),
            CubeDim::new_1d(pdim as u32),
            qkv_gate.as_arg(),
            conv_state.as_arg(),
            conv_weight.as_arg(),
            q_out.as_arg(),
            k_out.as_arg(),
            v_out.as_arg(),
            1u32,
            slot_idx as u32,
            x_stride as u32,
            conv_ch as u32,
            n_k_heads as u32,
            n_v_heads as u32,
            d_k as u32,
            d_v as u32,
            kernel_size as u32,
            eps,
        );
    }
    dev.record_launch();
}
/// Multi-slot batched [`deltanet_conv1d_split_l2norm_slot`] updating `conv_states.len()`
/// independent sequences in a single Wave32 HIPRTC launch on RDNA HIP, falling back to per-slot
/// launches on other backends.
#[allow(clippy::too_many_arguments)]
pub fn deltanet_conv1d_split_l2norm_slots(
    dev: &Device,
    qkv_gate: &GpuBuffer,
    conv_states: &[&GpuBuffer],
    conv_weight: &GpuBuffer,
    q_out: &GpuBuffer,
    k_out: &GpuBuffer,
    v_out: &GpuBuffer,
    x_stride: usize,
    n_k_heads: usize,
    n_v_heads: usize,
    d_k: usize,
    d_v: usize,
    kernel_size: usize,
    eps: f32,
) {
    if conv_states.is_empty() {
        return;
    }
    #[cfg(all(feature = "hip", target_os = "linux"))]
    if conv_states.len() > 1
        && crate::kernels::hiprtc::try_deltanet_conv1d_split_l2norm_batched_w32(
            dev,
            qkv_gate,
            conv_states,
            conv_weight,
            q_out,
            k_out,
            v_out,
            x_stride,
            n_k_heads,
            n_v_heads,
            d_k,
            d_v,
            kernel_size,
            eps,
        )
    {
        return;
    }
    for (b, st) in conv_states.iter().enumerate() {
        deltanet_conv1d_split_l2norm_slot(
            dev,
            qkv_gate,
            st,
            conv_weight,
            q_out,
            k_out,
            v_out,
            b,
            x_stride,
            n_k_heads,
            n_v_heads,
            d_k,
            d_v,
            kernel_size,
            eps,
        );
    }
}
#[allow(clippy::too_many_arguments)]
pub fn deltanet_gates(
    dev: &Device,
    alpha: &GpuBuffer,
    beta_raw: &GpuBuffer,
    dt_bias: &GpuBuffer,
    ssm_a: &GpuBuffer,
    beta_out: &GpuBuffer,
    g_out: &GpuBuffer,
    batch: usize,
    n_v_heads: usize,
) {
    let total = batch * n_v_heads;
    let cubes = (total as u32).div_ceil(256);
    unsafe {
        deltanet_gates_kernel::launch_unchecked(
            &dev.client,
            CubeCount::Static(cubes, 1, 1),
            CubeDim::new_1d(256),
            alpha.as_arg(),
            beta_raw.as_arg(),
            dt_bias.as_arg(),
            ssm_a.as_arg(),
            beta_out.as_arg(),
            g_out.as_arg(),
            total as u32,
            n_v_heads as u32,
        );
    }
    dev.record_launch();
}
