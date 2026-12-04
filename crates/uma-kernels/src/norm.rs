use cubecl::prelude::*;

use crate::backend::{GpuBuffer, UmaDevice};

const MAX_PLANES_PER_CUBE: usize = 32;

#[cube(launch_unchecked)]
fn rms_norm_kernel(x: &[f32], weight: &[f32], out: &mut [f32], cols: u32, eps: f32) {
    let row = CUBE_POS_X as usize;
    let tid = UNIT_POS_X as usize;
    let cube_dim = CUBE_DIM_X as usize;
    let cols_usize = cols as usize;
    let row_off = row * cols_usize;

    let mut local_ss = 0.0f32;
    let mut c = tid;
    while c < cols_usize {
        let v = x[row_off + c];
        local_ss += v * v;
        c += cube_dim;
    }

    let plane_ss = plane_sum(local_ss);
    let mut shared = Shared::<[f32]>::new_slice(MAX_PLANES_PER_CUBE);
    if UNIT_POS_PLANE == 0u32 {
        shared[PLANE_POS as usize] = plane_ss;
    }
    sync_cube();

    let n_planes = cube_dim / (PLANE_DIM as usize);
    let mut total_ss = 0.0f32;
    for p in 0..n_planes {
        total_ss += shared[p];
    }
    let inv_rms = 1.0f32 / f32::sqrt(total_ss / f32::cast_from(cols) + eps);

    let mut c2 = tid;
    while c2 < cols_usize {
        out[row_off + c2] = x[row_off + c2] * inv_rms * weight[c2];
        c2 += cube_dim;
    }
}

/// Fused Residual Add + RMSNorm:
/// `residual[i] += delta[i]` and `normed[i] = rms_norm(residual, weight, eps)`.
/// Saves 2 full DRAM passes over hidden state per transformer block.
#[cube(launch_unchecked)]
fn fused_add_rms_norm_kernel(
    residual: &mut [f32],
    delta: &[f32],
    weight: &[f32],
    normed: &mut [f32],
    cols: u32,
    eps: f32,
) {
    let row = CUBE_POS_X as usize;
    let tid = UNIT_POS_X as usize;
    let cube_dim = CUBE_DIM_X as usize;
    let cols_usize = cols as usize;
    let row_off = row * cols_usize;

    let mut local_ss = 0.0f32;
    let mut c = tid;
    while c < cols_usize {
        let updated = residual[row_off + c] + delta[row_off + c];
        residual[row_off + c] = updated;
        local_ss += updated * updated;
        c += cube_dim;
    }

    let plane_ss = plane_sum(local_ss);
    let mut shared = Shared::<[f32]>::new_slice(MAX_PLANES_PER_CUBE);
    if UNIT_POS_PLANE == 0u32 {
        shared[PLANE_POS as usize] = plane_ss;
    }
    sync_cube();

    let n_planes = cube_dim / (PLANE_DIM as usize);
    let mut total_ss = 0.0f32;
    for p in 0..n_planes {
        total_ss += shared[p];
    }
    let inv_rms = 1.0f32 / f32::sqrt(total_ss / f32::cast_from(cols) + eps);

    let mut c2 = tid;
    while c2 < cols_usize {
        normed[row_off + c2] = residual[row_off + c2] * inv_rms * weight[c2];
        c2 += cube_dim;
    }
}

#[cube(launch_unchecked)]
fn rms_norm_add_residual_kernel(
    x: &[f32],
    weight: &[f32],
    residual: &mut [f32],
    cols: u32,
    eps: f32,
) {
    let row = CUBE_POS_X as usize;
    let tid = UNIT_POS_X as usize;
    let cube_dim = CUBE_DIM_X as usize;
    let cols_usize = cols as usize;
    let row_off = row * cols_usize;

    let mut local_ss = 0.0f32;
    let mut c = tid;
    while c < cols_usize {
        let v = x[row_off + c];
        local_ss += v * v;
        c += cube_dim;
    }

    let plane_ss = plane_sum(local_ss);
    let mut shared = Shared::<[f32]>::new_slice(MAX_PLANES_PER_CUBE);
    if UNIT_POS_PLANE == 0u32 {
        shared[PLANE_POS as usize] = plane_ss;
    }
    sync_cube();

    let n_planes = cube_dim / (PLANE_DIM as usize);
    let mut total_ss = 0.0f32;
    for p in 0..n_planes {
        total_ss += shared[p];
    }
    let inv_rms = 1.0f32 / f32::sqrt(total_ss / f32::cast_from(cols) + eps);

    let mut c2 = tid;
    while c2 < cols_usize {
        residual[row_off + c2] += x[row_off + c2] * inv_rms * weight[c2];
        c2 += cube_dim;
    }
}

#[cube(launch_unchecked)]
fn rms_norm_scaled_add_residual_kernel(
    x: &[f32],
    weight: &[f32],
    residual: &mut [f32],
    cols: u32,
    eps: f32,
    scale: f32,
) {
    let row = CUBE_POS_X as usize;
    let tid = UNIT_POS_X as usize;
    let cube_dim = CUBE_DIM_X as usize;
    let cols_usize = cols as usize;
    let row_off = row * cols_usize;

    let mut local_ss = 0.0f32;
    let mut c = tid;
    while c < cols_usize {
        let v = x[row_off + c];
        local_ss += v * v;
        c += cube_dim;
    }

    let plane_ss = plane_sum(local_ss);
    let mut shared = Shared::<[f32]>::new_slice(MAX_PLANES_PER_CUBE);
    if UNIT_POS_PLANE == 0u32 {
        shared[PLANE_POS as usize] = plane_ss;
    }
    sync_cube();

    let n_planes = cube_dim / (PLANE_DIM as usize);
    let mut total_ss = 0.0f32;
    for p in 0..n_planes {
        total_ss += shared[p];
    }
    let inv_rms = 1.0f32 / f32::sqrt(total_ss / f32::cast_from(cols) + eps) * scale;

    let mut c2 = tid;
    while c2 < cols_usize {
        residual[row_off + c2] += x[row_off + c2] * inv_rms * weight[c2];
        c2 += cube_dim;
    }
}

#[cube(launch_unchecked)]
fn rms_norm_add_residual_and_scale_kernel(
    x: &[f32],
    weight: &[f32],
    residual: &mut [f32],
    cols: u32,
    eps: f32,
    out_scale: f32,
) {
    let row = CUBE_POS_X as usize;
    let tid = UNIT_POS_X as usize;
    let cube_dim = CUBE_DIM_X as usize;
    let cols_usize = cols as usize;
    let row_off = row * cols_usize;

    let mut local_ss = 0.0f32;
    let mut c = tid;
    while c < cols_usize {
        let v = x[row_off + c];
        local_ss += v * v;
        c += cube_dim;
    }

    let plane_ss = plane_sum(local_ss);
    let mut shared = Shared::<[f32]>::new_slice(MAX_PLANES_PER_CUBE);
    if UNIT_POS_PLANE == 0u32 {
        shared[PLANE_POS as usize] = plane_ss;
    }
    sync_cube();

    let n_planes = cube_dim / (PLANE_DIM as usize);
    let mut total_ss = 0.0f32;
    for p in 0..n_planes {
        total_ss += shared[p];
    }
    let inv_rms = 1.0f32 / f32::sqrt(total_ss / f32::cast_from(cols) + eps);

    let mut c2 = tid;
    while c2 < cols_usize {
        residual[row_off + c2] =
            (residual[row_off + c2] + x[row_off + c2] * inv_rms * weight[c2]) * out_scale;
        c2 += cube_dim;
    }
}

/// Fused Post-RMSNorm + Residual Add + Optional Output Scale + Pre-RMSNorm:
/// `residual = (residual + rms_norm(delta, post_w, eps)) * out_scale`, then `normed = rms_norm(residual, pre_w, eps)`.
#[cube(launch_unchecked)]
#[allow(clippy::too_many_arguments)]
fn fused_post_add_scale_pre_rms_norm_kernel(
    delta: &[f32],
    post_w: &[f32],
    residual: &mut [f32],
    pre_w: &[f32],
    normed: &mut [f32],
    cols: u32,
    eps: f32,
    out_scale: f32,
) {
    let row = CUBE_POS_X as usize;
    let tid = UNIT_POS_X as usize;
    let cube_dim = CUBE_DIM_X as usize;
    let cols_usize = cols as usize;
    let row_off = row * cols_usize;
    let n_planes = cube_dim / (PLANE_DIM as usize);

    let mut local_ss_d = 0.0f32;
    let mut c = tid;
    while c < cols_usize {
        let v = delta[row_off + c];
        local_ss_d += v * v;
        c += cube_dim;
    }

    let plane_ss_d = plane_sum(local_ss_d);
    let mut shared = Shared::<[f32]>::new_slice(MAX_PLANES_PER_CUBE);
    if UNIT_POS_PLANE == 0u32 {
        shared[PLANE_POS as usize] = plane_ss_d;
    }
    sync_cube();

    let mut total_ss_d = 0.0f32;
    for p in 0..n_planes {
        total_ss_d += shared[p];
    }
    let inv_rms_d = 1.0f32 / f32::sqrt(total_ss_d / f32::cast_from(cols) + eps);

    let mut local_ss_r = 0.0f32;
    let mut c2 = tid;
    while c2 < cols_usize {
        let r = (residual[row_off + c2] + delta[row_off + c2] * inv_rms_d * post_w[c2]) * out_scale;
        residual[row_off + c2] = r;
        local_ss_r += r * r;
        c2 += cube_dim;
    }

    let plane_ss_r = plane_sum(local_ss_r);
    sync_cube();
    if UNIT_POS_PLANE == 0u32 {
        shared[PLANE_POS as usize] = plane_ss_r;
    }
    sync_cube();

    let mut total_ss_r = 0.0f32;
    for p in 0..n_planes {
        total_ss_r += shared[p];
    }
    let inv_rms_r = 1.0f32 / f32::sqrt(total_ss_r / f32::cast_from(cols) + eps);

    let mut c3 = tid;
    while c3 < cols_usize {
        normed[row_off + c3] = residual[row_off + c3] * inv_rms_r * pre_w[c3];
        c3 += cube_dim;
    }
}

pub fn rms_norm(
    dev: &UmaDevice,
    x: &GpuBuffer,
    weight: &GpuBuffer,
    out: &GpuBuffer,
    rows: usize,
    cols: usize,
    eps: f32,
) {
    let cube_dim = dev.cube_dim_1d(256);
    unsafe {
        rms_norm_kernel::launch_unchecked(
            &dev.client,
            CubeCount::Static(rows as u32, 1, 1),
            CubeDim::new_1d(cube_dim),
            x.as_arg(),
            weight.as_arg(),
            out.as_arg(),
            cols as u32,
            eps,
        );
    }
    dev.record_launch();
}

pub fn rms_norm_add_residual(
    dev: &UmaDevice,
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
    dev: &UmaDevice,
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
    dev: &UmaDevice,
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
pub fn fused_post_add_scale_pre_rms_norm(
    dev: &UmaDevice,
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
    dev: &UmaDevice,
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
    dev: &UmaDevice,
    residual: &GpuBuffer,
    delta: &GpuBuffer,
    weight: &GpuBuffer,
    normed: &GpuBuffer,
    rows: usize,
    cols: usize,
    eps: f32,
) {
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

/// Weightless per-row RMSNorm (Gemma 4 / Inkling 2 V-norm, mHC flat norm, PLE/Engram norm).
#[cube(launch_unchecked)]
fn rms_norm_no_weight_kernel(x: &[f32], out: &mut [f32], cols: u32, eps: f32) {
    let row = CUBE_POS_X as usize;
    let tid = UNIT_POS_X as usize;
    let cube_dim = CUBE_DIM_X as usize;
    let cols_usize = cols as usize;
    let row_off = row * cols_usize;

    let mut local_ss = 0.0f32;
    let mut c = tid;
    while c < cols_usize {
        let v = x[row_off + c];
        local_ss += v * v;
        c += cube_dim;
    }

    let plane_ss = plane_sum(local_ss);
    let mut shared = Shared::<[f32]>::new_slice(MAX_PLANES_PER_CUBE);
    if UNIT_POS_PLANE == 0u32 {
        shared[PLANE_POS as usize] = plane_ss;
    }
    sync_cube();

    let n_planes = cube_dim / (PLANE_DIM as usize);
    let mut total_ss = 0.0f32;
    for p in 0..n_planes {
        total_ss += shared[p];
    }
    let inv_rms = 1.0f32 / f32::sqrt(total_ss / f32::cast_from(cols) + eps);

    let mut c2 = tid;
    while c2 < cols_usize {
        out[row_off + c2] = x[row_off + c2] * inv_rms;
        c2 += cube_dim;
    }
}

/// Per-row L2 normalization: `out[r, c] = x[r, c] / sqrt(sum_j x[r, j]^2 + eps)` (Qwen 4 DeltaNet Q/K).
#[cube(launch_unchecked)]
fn l2_norm_rows_kernel(x: &[f32], out: &mut [f32], cols: u32, eps: f32) {
    let row = CUBE_POS_X as usize;
    let tid = UNIT_POS_X as usize;
    let cube_dim = CUBE_DIM_X as usize;
    let cols_usize = cols as usize;
    let row_off = row * cols_usize;

    let mut local_ss = 0.0f32;
    let mut c = tid;
    while c < cols_usize {
        let v = x[row_off + c];
        local_ss += v * v;
        c += cube_dim;
    }

    let plane_ss = plane_sum(local_ss);
    let mut shared = Shared::<[f32]>::new_slice(MAX_PLANES_PER_CUBE);
    if UNIT_POS_PLANE == 0u32 {
        shared[PLANE_POS as usize] = plane_ss;
    }
    sync_cube();

    let n_planes = cube_dim / (PLANE_DIM as usize);
    let mut total_ss = 0.0f32;
    for p in 0..n_planes {
        total_ss += shared[p];
    }
    let inv_norm = 1.0f32 / f32::sqrt(total_ss + eps);

    let mut c2 = tid;
    while c2 < cols_usize {
        out[row_off + c2] = x[row_off + c2] * inv_norm;
        c2 += cube_dim;
    }
}

/// Per-row L2 norm clipping with optional per-element scale (Inkling 2 Q/K/R):
/// `c = min(1.0, thresh / sqrt(sum(x^2) + eps))`, `out[r, j] = x[r, j] * scale_or_1 * c`.
#[cube(launch_unchecked)]
fn l2_clip_rows_kernel(
    x: &[f32],
    scale: &[f32],
    out: &mut [f32],
    cols: u32,
    thresh: f32,
    eps: f32,
    #[comptime] has_scale: bool,
) {
    let row = CUBE_POS_X as usize;
    let tid = UNIT_POS_X as usize;
    let cube_dim = CUBE_DIM_X as usize;
    let cols_usize = cols as usize;
    let row_off = row * cols_usize;

    let mut local_ss = 0.0f32;
    let mut c = tid;
    while c < cols_usize {
        let v = x[row_off + c];
        local_ss += v * v;
        c += cube_dim;
    }

    let plane_ss = plane_sum(local_ss);
    let mut shared = Shared::<[f32]>::new_slice(MAX_PLANES_PER_CUBE);
    if UNIT_POS_PLANE == 0u32 {
        shared[PLANE_POS as usize] = plane_ss;
    }
    sync_cube();

    let n_planes = cube_dim / (PLANE_DIM as usize);
    let mut total_ss = 0.0f32;
    for p in 0..n_planes {
        total_ss += shared[p];
    }
    let norm = f32::sqrt(total_ss + eps);
    let clip_factor = f32::min(1.0f32, thresh / norm);

    let mut c2 = tid;
    while c2 < cols_usize {
        let sc = if has_scale {
            scale[c2]
        } else {
            f32::new(1.0f32)
        };
        out[row_off + c2] = x[row_off + c2] * sc * clip_factor;
        c2 += cube_dim;
    }
}

/// Gated RMSNorm (Qwen 4 DeltaNet): `out = rms_norm(x, weight, eps) * silu(z)`.
#[cube(launch_unchecked)]
fn gated_rms_norm_kernel(
    x: &[f32],
    weight: &[f32],
    z: &[f32],
    out: &mut [f32],
    cols: u32,
    eps: f32,
) {
    let row = CUBE_POS_X as usize;
    let tid = UNIT_POS_X as usize;
    let cube_dim = CUBE_DIM_X as usize;
    let cols_usize = cols as usize;
    let row_off = row * cols_usize;

    let mut local_ss = 0.0f32;
    let mut c = tid;
    while c < cols_usize {
        let v = x[row_off + c];
        local_ss += v * v;
        c += cube_dim;
    }

    let plane_ss = plane_sum(local_ss);
    let mut shared = Shared::<[f32]>::new_slice(MAX_PLANES_PER_CUBE);
    if UNIT_POS_PLANE == 0u32 {
        shared[PLANE_POS as usize] = plane_ss;
    }
    sync_cube();

    let n_planes = cube_dim / (PLANE_DIM as usize);
    let mut total_ss = 0.0f32;
    for p in 0..n_planes {
        total_ss += shared[p];
    }
    let inv_rms = 1.0f32 / f32::sqrt(total_ss / f32::cast_from(cols) + eps);

    let mut c2 = tid;
    while c2 < cols_usize {
        let zv = z[row_off + c2];
        let silu_z = zv / (1.0f32 + f32::exp(-zv));
        out[row_off + c2] = x[row_off + c2] * inv_rms * weight[c2] * silu_z;
        c2 += cube_dim;
    }
}

pub fn rms_norm_no_weight(
    dev: &UmaDevice,
    x: &GpuBuffer,
    out: &GpuBuffer,
    rows: usize,
    cols: usize,
    eps: f32,
) {
    let cube_dim = dev.cube_dim_1d(256);
    unsafe {
        rms_norm_no_weight_kernel::launch_unchecked(
            &dev.client,
            CubeCount::Static(rows as u32, 1, 1),
            CubeDim::new_1d(cube_dim),
            x.as_arg(),
            out.as_arg(),
            cols as u32,
            eps,
        );
    }
    dev.record_launch();
}

pub fn l2_norm_rows(
    dev: &UmaDevice,
    x: &GpuBuffer,
    out: &GpuBuffer,
    rows: usize,
    cols: usize,
    eps: f32,
) {
    let cube_dim = dev.cube_dim_1d(256);
    unsafe {
        l2_norm_rows_kernel::launch_unchecked(
            &dev.client,
            CubeCount::Static(rows as u32, 1, 1),
            CubeDim::new_1d(cube_dim),
            x.as_arg(),
            out.as_arg(),
            cols as u32,
            eps,
        );
    }
    dev.record_launch();
}

#[allow(clippy::too_many_arguments)]
pub fn l2_clip_rows(
    dev: &UmaDevice,
    x: &GpuBuffer,
    scale: Option<&GpuBuffer>,
    out: &GpuBuffer,
    rows: usize,
    cols: usize,
    thresh: f32,
    eps: f32,
) {
    let has_scale = scale.is_some();
    let sc = scale.unwrap_or(x);
    let cube_dim = dev.cube_dim_1d(256);
    unsafe {
        l2_clip_rows_kernel::launch_unchecked(
            &dev.client,
            CubeCount::Static(rows as u32, 1, 1),
            CubeDim::new_1d(cube_dim),
            x.as_arg(),
            sc.as_arg(),
            out.as_arg(),
            cols as u32,
            thresh,
            eps,
            has_scale,
        );
    }
    dev.record_launch();
}

#[allow(clippy::too_many_arguments)]
pub fn gated_rms_norm(
    dev: &UmaDevice,
    x: &GpuBuffer,
    weight: &GpuBuffer,
    z: &GpuBuffer,
    out: &GpuBuffer,
    rows: usize,
    cols: usize,
    eps: f32,
) {
    let cube_dim = dev.cube_dim_1d(256);
    unsafe {
        gated_rms_norm_kernel::launch_unchecked(
            &dev.client,
            CubeCount::Static(rows as u32, 1, 1),
            CubeDim::new_1d(cube_dim),
            x.as_arg(),
            weight.as_arg(),
            z.as_arg(),
            out.as_arg(),
            cols as u32,
            eps,
        );
    }
    dev.record_launch();
}
