use super::*;

pub fn rms_norm(
    dev: &Device,
    x: &GpuBuffer,
    weight: &GpuBuffer,
    out: &GpuBuffer,
    rows: usize,
    cols: usize,
    eps: f32,
) {
    if rows == 0 || cols == 0 {
        return;
    }
    if crate::kernels::metal::metal_rms_norm_vec4(dev, x, weight, out, rows, cols, eps) {
        return;
    }
    let cube_dim = dev.cube_dim_1d(256);
    let (cx, cy) = grid_2d_rows(rows);
    unsafe {
        rms_norm_kernel::launch_unchecked(
            &dev.client,
            CubeCount::Static(cx, cy, 1),
            CubeDim::new_1d(cube_dim),
            x.as_arg(),
            weight.as_arg(),
            out.as_arg(),
            rows as u32,
            cols as u32,
            eps,
        );
    }
    dev.record_launch();
}

pub fn rms_norm_add_residual(
    dev: &Device,
    x: &GpuBuffer,
    weight: &GpuBuffer,
    residual: &GpuBuffer,
    rows: usize,
    cols: usize,
    eps: f32,
) {
    let cube_dim = dev.cube_dim_1d(256);
    unsafe {
        rms_norm_add_residual_kernel::launch_unchecked(
            &dev.client,
            CubeCount::Static(rows as u32, 1, 1),
            CubeDim::new_1d(cube_dim),
            x.as_arg(),
            weight.as_arg(),
            residual.as_arg(),
            cols as u32,
            eps,
        );
    }
    dev.record_launch();
}

#[allow(clippy::too_many_arguments)]
pub fn rms_norm_scaled_add_residual(
    dev: &Device,
    x: &GpuBuffer,
    weight: &GpuBuffer,
    residual: &GpuBuffer,
    rows: usize,
    cols: usize,
    eps: f32,
    scale: f32,
) {
    let cube_dim = dev.cube_dim_1d(256);
    unsafe {
        rms_norm_scaled_add_residual_kernel::launch_unchecked(
            &dev.client,
            CubeCount::Static(rows as u32, 1, 1),
            CubeDim::new_1d(cube_dim),
            x.as_arg(),
            weight.as_arg(),
            residual.as_arg(),
            cols as u32,
            eps,
            scale,
        );
    }
    dev.record_launch();
}

#[allow(clippy::too_many_arguments)]
pub fn rms_norm_add_residual_and_scale(
    dev: &Device,
    x: &GpuBuffer,
    weight: &GpuBuffer,
    residual: &GpuBuffer,
    rows: usize,
    cols: usize,
    eps: f32,
    out_scale: f32,
) {
    let cube_dim = dev.cube_dim_1d(256);
    unsafe {
        rms_norm_add_residual_and_scale_kernel::launch_unchecked(
            &dev.client,
            CubeCount::Static(rows as u32, 1, 1),
            CubeDim::new_1d(cube_dim),
            x.as_arg(),
            weight.as_arg(),
            residual.as_arg(),
            cols as u32,
            eps,
            out_scale,
        );
    }
    dev.record_launch();
}

#[allow(clippy::too_many_arguments)]
pub fn fused_add_comm_bf16_rms_norm_inplace(
    dev: &Device,
    x_io: &GpuBuffer,
    peer_bf16_u32: &GpuBuffer,
    weight: &GpuBuffer,
    rows: usize,
    cols: usize,
    eps: f32,
) {
    let cube_dim = dev.cube_dim_1d(256);
    unsafe {
        fused_add_comm_bf16_rms_norm_inplace_kernel::launch_unchecked(
            &dev.client,
            CubeCount::Static(rows as u32, 1, 1),
            CubeDim::new_1d(cube_dim),
            x_io.as_arg(),
            peer_bf16_u32.as_arg(),
            weight.as_arg(),
            cols as u32,
            eps,
        );
    }
    dev.record_launch();
}

#[allow(clippy::too_many_arguments)]
pub fn fused_post_add_comm_bf16_scale_pre_rms_norm_q8_1(
    dev: &Device,
    delta_local: &GpuBuffer,
    peer_bf16_u32: &GpuBuffer,
    post_w: &GpuBuffer,
    residual: &GpuBuffer,
    pre_w: &GpuBuffer,
    x_q8_qs: &GpuBuffer,
    x_q8_scales: &GpuBuffer,
    rows: usize,
    cols: usize,
    eps: f32,
    out_scale: f32,
) {
    debug_assert!(cols.is_multiple_of(32));
    unsafe {
        fused_post_add_comm_bf16_scale_pre_rms_norm_q8_1_kernel::launch_unchecked(
            &dev.client,
            CubeCount::Static(rows as u32, 1, 1),
            CubeDim::new_1d(256),
            delta_local.as_arg(),
            peer_bf16_u32.as_arg(),
            post_w.as_arg(),
            residual.as_arg(),
            pre_w.as_arg(),
            x_q8_qs.as_arg(),
            x_q8_scales.as_arg(),
            cols as u32,
            eps,
            out_scale,
        );
    }
    dev.record_launch();
}

#[allow(clippy::too_many_arguments)]
pub fn fused_post_add_comm_bf16_scale_pre_rms_norm(
    dev: &Device,
    delta_local: &GpuBuffer,
    peer_bf16_u32: &GpuBuffer,
    post_w: &GpuBuffer,
    residual: &GpuBuffer,
    pre_w: &GpuBuffer,
    normed: &GpuBuffer,
    rows: usize,
    cols: usize,
    eps: f32,
    out_scale: f32,
) {
    let cube_dim = dev.cube_dim_1d(256);
    unsafe {
        fused_post_add_comm_bf16_scale_pre_rms_norm_kernel::launch_unchecked(
            &dev.client,
            CubeCount::Static(rows as u32, 1, 1),
            CubeDim::new_1d(cube_dim),
            delta_local.as_arg(),
            peer_bf16_u32.as_arg(),
            post_w.as_arg(),
            residual.as_arg(),
            pre_w.as_arg(),
            normed.as_arg(),
            cols as u32,
            eps,
            out_scale,
        );
    }
    dev.record_launch();
}

#[allow(clippy::too_many_arguments)]
pub fn fused_post_add_scale_pre_rms_norm_q8_1(
    dev: &Device,
    delta: &GpuBuffer,
    post_w: &GpuBuffer,
    residual: &GpuBuffer,
    pre_w: &GpuBuffer,
    x_q8_qs: &GpuBuffer,
    x_q8_scales: &GpuBuffer,
    rows: usize,
    cols: usize,
    eps: f32,
    out_scale: f32,
) {
    debug_assert!(cols.is_multiple_of(32));
    unsafe {
        fused_post_add_scale_pre_rms_norm_q8_1_kernel::launch_unchecked(
            &dev.client,
            CubeCount::Static(rows as u32, 1, 1),
            CubeDim::new_1d(256),
            delta.as_arg(),
            post_w.as_arg(),
            residual.as_arg(),
            pre_w.as_arg(),
            x_q8_qs.as_arg(),
            x_q8_scales.as_arg(),
            cols as u32,
            eps,
            out_scale,
        );
    }
    dev.record_launch();
}

#[allow(clippy::too_many_arguments)]
pub fn fused_post_add_scale_pre_rms_norm(
    dev: &Device,
    delta: &GpuBuffer,
    post_w: &GpuBuffer,
    residual: &GpuBuffer,
    pre_w: &GpuBuffer,
    normed: &GpuBuffer,
    rows: usize,
    cols: usize,
    eps: f32,
    out_scale: f32,
) {
    let cube_dim = dev.cube_dim_1d(256);
    unsafe {
        fused_post_add_scale_pre_rms_norm_kernel::launch_unchecked(
            &dev.client,
            CubeCount::Static(rows as u32, 1, 1),
            CubeDim::new_1d(cube_dim),
            delta.as_arg(),
            post_w.as_arg(),
            residual.as_arg(),
            pre_w.as_arg(),
            normed.as_arg(),
            cols as u32,
            eps,
            out_scale,
        );
    }
    dev.record_launch();
}

#[allow(clippy::too_many_arguments)]
pub fn fused_post_add_pre_rms_norm(
    dev: &Device,
    delta: &GpuBuffer,
    post_w: &GpuBuffer,
    residual: &GpuBuffer,
    pre_w: &GpuBuffer,
    normed: &GpuBuffer,
    rows: usize,
    cols: usize,
    eps: f32,
) {
    fused_post_add_scale_pre_rms_norm(
        dev, delta, post_w, residual, pre_w, normed, rows, cols, eps, 1.0f32,
    );
}

#[allow(clippy::too_many_arguments)]
pub fn fused_add_rms_norm(
    dev: &Device,
    residual: &GpuBuffer,
    delta: &GpuBuffer,
    weight: &GpuBuffer,
    normed: &GpuBuffer,
    rows: usize,
    cols: usize,
    eps: f32,
) {
    if crate::kernels::metal::metal_fused_add_rms_norm_vec4(
        dev, residual, delta, weight, normed, rows, cols, eps,
    ) {
        return;
    }
    let cube_dim = dev.cube_dim_1d(256);
    unsafe {
        fused_add_rms_norm_kernel::launch_unchecked(
            &dev.client,
            CubeCount::Static(rows as u32, 1, 1),
            CubeDim::new_1d(cube_dim),
            residual.as_arg(),
            delta.as_arg(),
            weight.as_arg(),
            normed.as_arg(),
            cols as u32,
            eps,
        );
    }
    dev.record_launch();
}
