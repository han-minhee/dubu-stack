#[allow(unused_imports)]
use super::rms::*;

use crate::backend::{GpuBuffer, UmaDevice};

#[allow(unused_imports)]
use super::*;

#[cube(launch_unchecked)]
pub(super) fn rms_norm_no_weight_additive_eps_kernel(
    x: &[f32],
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
    let inv_rms = 1.0f32 / (f32::sqrt(total_ss / f32::cast_from(cols)) + eps);

    let mut c2 = tid;
    while c2 < cols_usize {
        out[row_off + c2] = x[row_off + c2] * inv_rms;
        c2 += cube_dim;
    }
}

#[cube(launch_unchecked)]
pub(super) fn layer_norm_kernel(
    x: &[f32],
    weight: &[f32],
    bias: &[f32],
    out: &mut [f32],
    cols: u32,
    eps: f32,
    #[comptime] has_bias: bool,
) {
    let row = CUBE_POS_X as usize;
    let tid = UNIT_POS_X as usize;
    let cube_dim = CUBE_DIM_X as usize;
    let cols_usize = cols as usize;
    let row_off = row * cols_usize;

    let mut local_sum = 0.0f32;
    let mut c = tid;
    while c < cols_usize {
        local_sum += x[row_off + c];
        c += cube_dim;
    }

    let plane_s = plane_sum(local_sum);
    let mut shared = Shared::<[f32]>::new_slice(MAX_PLANES_PER_CUBE);
    if UNIT_POS_PLANE == 0u32 {
        shared[PLANE_POS as usize] = plane_s;
    }
    sync_cube();

    let n_planes = cube_dim / (PLANE_DIM as usize);
    let mut total_sum = 0.0f32;
    for p in 0..n_planes {
        total_sum += shared[p];
    }
    let mean = total_sum / f32::cast_from(cols);

    let mut local_var = 0.0f32;
    let mut c2 = tid;
    while c2 < cols_usize {
        let d = x[row_off + c2] - mean;
        local_var += d * d;
        c2 += cube_dim;
    }

    let plane_v = plane_sum(local_var);
    if UNIT_POS_PLANE == 0u32 {
        shared[PLANE_POS as usize] = plane_v;
    }
    sync_cube();

    let mut total_var = 0.0f32;
    for p in 0..n_planes {
        total_var += shared[p];
    }
    let inv_std = 1.0f32 / f32::sqrt(total_var / f32::cast_from(cols) + eps);

    let mut c3 = tid;
    while c3 < cols_usize {
        let mut y = (x[row_off + c3] - mean) * inv_std * weight[c3];
        if has_bias {
            y += bias[c3];
        }
        out[row_off + c3] = y;
        c3 += cube_dim;
    }
}

/// Weightless per-row RMSNorm (Gemma 4 / Inkling 2 V-norm, mHC flat norm, PLE/Engram norm).
#[cube(launch_unchecked)]
pub(super) fn rms_norm_no_weight_kernel(x: &[f32], out: &mut [f32], cols: u32, eps: f32) {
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
pub(super) fn l2_norm_rows_kernel(x: &[f32], out: &mut [f32], cols: u32, eps: f32) {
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

/// Per-row L2 norm clipping with optional per-element scale and optional token-level `tau` multiplier:
/// `c = min(1.0, thresh / sqrt(sum(x^2) + eps))`, `out[r, j] = x[r, j] * scale_or_1 * clip_factor * tau_or_1`.
#[cube(launch_unchecked)]
#[allow(clippy::too_many_arguments)]
pub(super) fn l2_clip_rows_kernel(
    x: &[f32],
    scale: &[f32],
    tau_vec: &[f32],
    out: &mut [f32],
    cols: u32,
    heads_per_token: u32,
    thresh: f32,
    eps: f32,
    #[comptime] has_scale: bool,
    #[comptime] has_tau: bool,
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
    let clip_factor = f32::min(1.0f32, thresh / norm)
        * if has_tau {
            tau_vec[row / (heads_per_token as usize)]
        } else {
            f32::new(1.0f32)
        };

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
pub(super) fn gated_rms_norm_kernel(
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

/// Gated RMSNorm with Sigmoid gate (real Qwen 4 / `qwen4exp` DeltaNet):
/// `out = rms_norm(x, weight, eps) * sigmoid(z[t * z_stride + z_offset + vh * cols + c])`,
/// optionally writing F32 `out` and/or quantized `Q8_1` blocks directly for `ssm_out` GEMV/GEMM.
/// When `write_q8_1` is true, must be launched with `CubeDim::new_1d(256)` and `cols % 32 == 0`.
#[cube(launch_unchecked)]
#[allow(clippy::too_many_arguments)]
pub(super) fn gated_rms_norm_sigmoid_kernel(
    x: &[f32],
    weight: &[f32],
    z: &[f32],
    out: &mut [f32],
    x_q8_qs: &mut [u32],
    x_q8_scales: &mut [f32],
    cols: u32,
    n_heads: u32,
    z_offset: u32,
    z_stride: u32,
    eps: f32,
    #[comptime] write_f32: bool,
    #[comptime] write_q8_1: bool,
) {
    let row = CUBE_POS_X as usize;
    let tid = UNIT_POS_X as usize;
    let cube_dim = CUBE_DIM_X as usize;
    let cols_usize = cols as usize;
    let n_heads_u = n_heads as usize;
    let row_off = row * cols_usize;
    let t = row / n_heads_u;
    let vh = row % n_heads_u;
    let z_off = t * (z_stride as usize) + (z_offset as usize) + vh * cols_usize;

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

    if write_f32 && !write_q8_1 {
        let mut c2 = tid;
        while c2 < cols_usize {
            let zv = z[z_off + c2];
            let sig_z = 1.0f32 / (1.0f32 + f32::exp(-zv));
            out[row_off + c2] = x[row_off + c2] * inv_rms * weight[c2] * sig_z;
            c2 += cube_dim;
        }
    }

    if write_q8_1 {
        let blocks_per_row = cols_usize / 32usize;
        let n_iters = blocks_per_row.div_ceil(8usize);
        let blk_group = tid / 32usize;
        let blk_lane = tid % 32usize;
        let mut sh_vals = Shared::<[f32]>::new_slice(256usize);
        let mut sh_max = Shared::<[f32]>::new_slice(64usize);

        for it in 0..n_iters {
            let b = it * 8usize + blk_group;
            let active = b < blocks_per_row;
            let c_off = b * 32usize + blk_lane;
            let val = if active {
                let zv = z[z_off + c_off];
                let sig_z = 1.0f32 / (1.0f32 + f32::exp(-zv));
                let v = x[row_off + c_off] * inv_rms * weight[c_off] * sig_z;
                if write_f32 {
                    out[row_off + c_off] = v;
                }
                v
            } else {
                0.0f32
            };
            sh_vals[tid] = val;
            sync_cube();

            if blk_lane < 8usize {
                let base = blk_group * 32usize + blk_lane * 4usize;
                let m0 = f32::abs(sh_vals[base]);
                let m1 = f32::abs(sh_vals[base + 1usize]);
                let m2 = f32::abs(sh_vals[base + 2usize]);
                let m3 = f32::abs(sh_vals[base + 3usize]);
                sh_max[blk_group * 8usize + blk_lane] =
                    f32::max(f32::max(m0, m1), f32::max(m2, m3));
            }
            sync_cube();

            if active && blk_lane < 8usize {
                let mbase = blk_group * 8usize;
                let mut amax = sh_max[mbase];
                #[unroll]
                for j in 1usize..8usize {
                    amax = f32::max(amax, sh_max[mbase + j]);
                }
                let d = amax / 127.0f32;
                let inv_d = select(amax > 0.0f32, 127.0f32 / amax, 0.0f32);
                if blk_lane == 0usize {
                    x_q8_scales[row * blocks_per_row + b] = d;
                }
                let base = blk_group * 32usize + blk_lane * 4usize;
                let q0 = i32::cast_from(f32::clamp(
                    f32::round(sh_vals[base] * inv_d),
                    -127.0f32,
                    127.0f32,
                ));
                let q1 = i32::cast_from(f32::clamp(
                    f32::round(sh_vals[base + 1usize] * inv_d),
                    -127.0f32,
                    127.0f32,
                ));
                let q2 = i32::cast_from(f32::clamp(
                    f32::round(sh_vals[base + 2usize] * inv_d),
                    -127.0f32,
                    127.0f32,
                ));
                let q3 = i32::cast_from(f32::clamp(
                    f32::round(sh_vals[base + 3usize] * inv_d),
                    -127.0f32,
                    127.0f32,
                ));
                let packed = (u32::reinterpret(q0) & 0xFFu32)
                    | ((u32::reinterpret(q1) & 0xFFu32) << 8u32)
                    | ((u32::reinterpret(q2) & 0xFFu32) << 16u32)
                    | ((u32::reinterpret(q3) & 0xFFu32) << 24u32);
                x_q8_qs[(row * blocks_per_row + b) * 8usize + blk_lane] = packed;
            }
            sync_cube();
        }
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
pub fn l2_clip_rows_tau(
    dev: &UmaDevice,
    x: &GpuBuffer,
    scale: Option<&GpuBuffer>,
    tau_vec: Option<&GpuBuffer>,
    out: &GpuBuffer,
    rows: usize,
    cols: usize,
    heads_per_token: usize,
    thresh: f32,
    eps: f32,
) {
    let has_scale = scale.is_some();
    let has_tau = tau_vec.is_some();
    let sc = scale.unwrap_or(x);
    let tau = tau_vec.unwrap_or(x);
    let cube_dim = dev.cube_dim_1d(256);
    unsafe {
        l2_clip_rows_kernel::launch_unchecked(
            &dev.client,
            CubeCount::Static(rows as u32, 1, 1),
            CubeDim::new_1d(cube_dim),
            x.as_arg(),
            sc.as_arg(),
            tau.as_arg(),
            out.as_arg(),
            cols as u32,
            heads_per_token.max(1) as u32,
            thresh,
            eps,
            has_scale,
            has_tau,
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
    l2_clip_rows_tau(dev, x, scale, None, out, rows, cols, 1, thresh, eps);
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

#[allow(clippy::too_many_arguments)]
pub fn gated_rms_norm_sigmoid(
    dev: &UmaDevice,
    x: &GpuBuffer,
    weight: &GpuBuffer,
    z: &GpuBuffer,
    out: &GpuBuffer,
    batch: usize,
    n_heads: usize,
    cols: usize,
    z_offset: usize,
    z_stride: usize,
    eps: f32,
) {
    let rows = batch * n_heads;
    let cube_dim = dev.cube_dim_1d(256);
    unsafe {
        gated_rms_norm_sigmoid_kernel::launch_unchecked(
            &dev.client,
            CubeCount::Static(rows as u32, 1, 1),
            CubeDim::new_1d(cube_dim),
            x.as_arg(),
            weight.as_arg(),
            z.as_arg(),
            out.as_arg(),
            out.as_arg(),
            out.as_arg(),
            cols as u32,
            n_heads as u32,
            z_offset as u32,
            z_stride as u32,
            eps,
            true,
            false,
        );
    }
    dev.record_launch();
}

#[allow(clippy::too_many_arguments)]
pub fn gated_rms_norm_sigmoid_q8_1(
    dev: &UmaDevice,
    x: &GpuBuffer,
    weight: &GpuBuffer,
    z: &GpuBuffer,
    x_q8_qs: &GpuBuffer,
    x_q8_scales: &GpuBuffer,
    out_opt: Option<&GpuBuffer>,
    batch: usize,
    n_heads: usize,
    cols: usize,
    z_offset: usize,
    z_stride: usize,
    eps: f32,
) {
    assert!(
        cols.is_multiple_of(32),
        "gated_rms_norm_sigmoid_q8_1 requires cols % 32 == 0, got {cols}"
    );
    let rows = batch * n_heads;
    let write_f32 = out_opt.is_some();
    let out = out_opt.unwrap_or(x);
    unsafe {
        gated_rms_norm_sigmoid_kernel::launch_unchecked(
            &dev.client,
            CubeCount::Static(rows as u32, 1, 1),
            CubeDim::new_1d(256),
            x.as_arg(),
            weight.as_arg(),
            z.as_arg(),
            out.as_arg(),
            x_q8_qs.as_arg(),
            x_q8_scales.as_arg(),
            cols as u32,
            n_heads as u32,
            z_offset as u32,
            z_stride as u32,
            eps,
            write_f32,
            true,
        );
    }
    dev.record_launch();
}

/// Per-row weightless RMSNorm with additive epsilon:
/// `out[r, c] = x[r, c] / (sqrt(mean_j(x[r, j]^2)) + eps)` (ERNIE 5.5 mHC pre-projection norm).
pub fn rms_norm_no_weight_additive_eps(
    dev: &UmaDevice,
    x: &GpuBuffer,
    out: &GpuBuffer,
    rows: usize,
    cols: usize,
    eps: f32,
) {
    let cube_dim = dev.cube_dim_1d(256);
    unsafe {
        rms_norm_no_weight_additive_eps_kernel::launch_unchecked(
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

/// Standard LayerNorm over rows `[rows, cols]` with `weight` and optional `bias`.
#[allow(clippy::too_many_arguments)]
pub fn layer_norm(
    dev: &UmaDevice,
    x: &GpuBuffer,
    weight: &GpuBuffer,
    bias: Option<&GpuBuffer>,
    out: &GpuBuffer,
    rows: usize,
    cols: usize,
    eps: f32,
) {
    let cube_dim = dev.cube_dim_1d(256);
    let has_bias = bias.is_some();
    let bias_buf = bias.unwrap_or(weight);
    unsafe {
        layer_norm_kernel::launch_unchecked(
            &dev.client,
            CubeCount::Static(rows as u32, 1, 1),
            CubeDim::new_1d(cube_dim),
            x.as_arg(),
            weight.as_arg(),
            bias_buf.as_arg(),
            out.as_arg(),
            cols as u32,
            eps,
            has_bias,
        );
    }
    dev.record_launch();
}

/// Fused RMSNorm (`weight`) with input offset + optional `f32` write + direct `Q8_1` quantization.
#[cube(launch_unchecked)]
#[allow(clippy::too_many_arguments)]
pub(super) fn rms_norm_to_q8_1_offset_kernel(
    x: &[f32],
    weight: &[f32],
    out_f32: &mut [f32],
    out_q8_qs: &mut [u32],
    out_q8_scales: &mut [f32],
    x_off: u32,
    cols: u32,
    eps: f32,
    #[comptime] write_f32: bool,
) {
    let row = CUBE_POS_X as usize;
    let tid = UNIT_POS_X as usize;
    let cube_dim = CUBE_DIM_X as usize;
    let cols_usize = cols as usize;
    let in_off = (x_off as usize) + row * cols_usize;
    let out_off = row * cols_usize;

    let mut local_ss = 0.0f32;
    let mut c = tid;
    while c < cols_usize {
        let v = x[in_off + c];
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

    let blocks_per_row = cols_usize / 32usize;
    let n_iters = blocks_per_row.div_ceil(8usize);
    let blk_group = tid / 32usize;
    let blk_lane = tid % 32usize;
    let mut sh_vals = Shared::<[f32]>::new_slice(256usize);
    let mut sh_max = Shared::<[f32]>::new_slice(64usize);

    for it in 0..n_iters {
        let b = it * 8usize + blk_group;
        let active = b < blocks_per_row;
        let c_off = b * 32usize + blk_lane;
        let nv = if active {
            x[in_off + c_off] * inv_rms * weight[c_off]
        } else {
            0.0f32
        };
        sh_vals[tid] = nv;
        if write_f32 && active {
            out_f32[out_off + c_off] = nv;
        }
        sync_cube();

        if blk_lane < 8usize {
            let base = blk_group * 32usize + blk_lane * 4usize;
            let m0 = f32::abs(sh_vals[base]);
            let m1 = f32::abs(sh_vals[base + 1usize]);
            let m2 = f32::abs(sh_vals[base + 2usize]);
            let m3 = f32::abs(sh_vals[base + 3usize]);
            sh_max[blk_group * 8usize + blk_lane] = f32::max(f32::max(m0, m1), f32::max(m2, m3));
        }
        sync_cube();

        if active && blk_lane < 8usize {
            let mbase = blk_group * 8usize;
            let mut amax = sh_max[mbase];
            #[unroll]
            for j in 1usize..8usize {
                amax = f32::max(amax, sh_max[mbase + j]);
            }
            let d = amax / 127.0f32;
            let inv_d = select(amax > 0.0f32, 127.0f32 / amax, 0.0f32);
            if blk_lane == 0usize {
                out_q8_scales[row * blocks_per_row + b] = d;
            }
            let base = blk_group * 32usize + blk_lane * 4usize;
            let q0 = i32::cast_from(f32::clamp(
                f32::round(sh_vals[base] * inv_d),
                -127.0f32,
                127.0f32,
            ));
            let q1 = i32::cast_from(f32::clamp(
                f32::round(sh_vals[base + 1usize] * inv_d),
                -127.0f32,
                127.0f32,
            ));
            let q2 = i32::cast_from(f32::clamp(
                f32::round(sh_vals[base + 2usize] * inv_d),
                -127.0f32,
                127.0f32,
            ));
            let q3 = i32::cast_from(f32::clamp(
                f32::round(sh_vals[base + 3usize] * inv_d),
                -127.0f32,
                127.0f32,
            ));
            let packed = (u32::reinterpret(q0) & 0xFFu32)
                | ((u32::reinterpret(q1) & 0xFFu32) << 8u32)
                | ((u32::reinterpret(q2) & 0xFFu32) << 16u32)
                | ((u32::reinterpret(q3) & 0xFFu32) << 24u32);
            out_q8_qs[(row * blocks_per_row + b) * 8usize + blk_lane] = packed;
        }
        sync_cube();
    }
}

/// Fused RMSNorm (`weight`) with input offset + optional `f32` write + direct `Q8_1` quantization (`cols % 32 == 0`).
#[allow(clippy::too_many_arguments)]
pub fn rms_norm_to_q8_1_offset(
    dev: &UmaDevice,
    x: &GpuBuffer,
    x_off: usize,
    weight: &GpuBuffer,
    out_f32_opt: Option<&GpuBuffer>,
    out_q8_qs: &GpuBuffer,
    out_q8_scales: &GpuBuffer,
    rows: usize,
    cols: usize,
    eps: f32,
) {
    assert!(
        cols.is_multiple_of(32),
        "rms_norm_to_q8_1_offset requires cols % 32 == 0"
    );
    let write_f32 = out_f32_opt.is_some();
    let out_f32 = out_f32_opt.unwrap_or(x);
    unsafe {
        rms_norm_to_q8_1_offset_kernel::launch_unchecked(
            &dev.client,
            CubeCount::Static(rows as u32, 1, 1),
            CubeDim::new_1d(256),
            x.as_arg(),
            weight.as_arg(),
            out_f32.as_arg(),
            out_q8_qs.as_arg(),
            out_q8_scales.as_arg(),
            x_off as u32,
            cols as u32,
            eps,
            write_f32,
        );
    }
    dev.record_launch();
}

/// Fused RMSNorm (`weight`) + optional `f32` write + direct `Q8_1` quantization with integer block sums (`i32`).
#[cube(launch_unchecked)]
#[allow(clippy::too_many_arguments)]
pub(super) fn rms_norm_to_q8_1_sums_kernel(
    x: &[f32],
    weight: &[f32],
    out_f32: &mut [f32],
    out_q8_qs: &mut [u32],
    out_q8_scales: &mut [f32],
    out_q8_sums: &mut [i32],
    cols: u32,
    eps: f32,
    #[comptime] write_f32: bool,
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

    let blocks_per_row = cols_usize / 32usize;
    let n_iters = blocks_per_row.div_ceil(8usize);
    let blk_group = tid / 32usize;
    let blk_lane = tid % 32usize;
    let mut sh_vals = Shared::<[f32]>::new_slice(256usize);
    let mut sh_max = Shared::<[f32]>::new_slice(64usize);
    let mut sh_sum = Shared::<[i32]>::new_slice(64usize);

    for it in 0..n_iters {
        let b = it * 8usize + blk_group;
        let active = b < blocks_per_row;
        let c_off = b * 32usize + blk_lane;
        let nv = if active {
            x[row_off + c_off] * inv_rms * weight[c_off]
        } else {
            0.0f32
        };
        sh_vals[tid] = nv;
        if write_f32 && active {
            out_f32[row_off + c_off] = nv;
        }
        sync_cube();

        if blk_lane < 8usize {
            let base = blk_group * 32usize + blk_lane * 4usize;
            let m0 = f32::abs(sh_vals[base]);
            let m1 = f32::abs(sh_vals[base + 1usize]);
            let m2 = f32::abs(sh_vals[base + 2usize]);
            let m3 = f32::abs(sh_vals[base + 3usize]);
            sh_max[blk_group * 8usize + blk_lane] = f32::max(f32::max(m0, m1), f32::max(m2, m3));
        }
        sync_cube();

        if active && blk_lane < 8usize {
            let mbase = blk_group * 8usize;
            let mut amax = sh_max[mbase];
            #[unroll]
            for j in 1usize..8usize {
                amax = f32::max(amax, sh_max[mbase + j]);
            }
            let d = amax / 127.0f32;
            let inv_d = select(amax > 0.0f32, 127.0f32 / amax, 0.0f32);
            if blk_lane == 0usize {
                out_q8_scales[row * blocks_per_row + b] = d;
            }
            let base = blk_group * 32usize + blk_lane * 4usize;
            let q0 = i32::cast_from(f32::clamp(
                f32::round(sh_vals[base] * inv_d),
                -127.0f32,
                127.0f32,
            ));
            let q1 = i32::cast_from(f32::clamp(
                f32::round(sh_vals[base + 1usize] * inv_d),
                -127.0f32,
                127.0f32,
            ));
            let q2 = i32::cast_from(f32::clamp(
                f32::round(sh_vals[base + 2usize] * inv_d),
                -127.0f32,
                127.0f32,
            ));
            let q3 = i32::cast_from(f32::clamp(
                f32::round(sh_vals[base + 3usize] * inv_d),
                -127.0f32,
                127.0f32,
            ));
            sh_sum[mbase + blk_lane] = q0 + q1 + q2 + q3;
            let packed = (u32::reinterpret(q0) & 0xFFu32)
                | ((u32::reinterpret(q1) & 0xFFu32) << 8u32)
                | ((u32::reinterpret(q2) & 0xFFu32) << 16u32)
                | ((u32::reinterpret(q3) & 0xFFu32) << 24u32);
            out_q8_qs[(row * blocks_per_row + b) * 8usize + blk_lane] = packed;
        }
        sync_cube();
        if active && blk_lane == 0usize {
            let mbase = blk_group * 8usize;
            let mut qsum = 0i32;
            #[unroll]
            for j in 0usize..8usize {
                qsum += sh_sum[mbase + j];
            }
            out_q8_sums[row * blocks_per_row + b] = qsum;
        }
        sync_cube();
    }
}

/// Fused RMSNorm (`weight`) + optional `f32` write + direct `Q8_1` quantization with integer block sums (`i32`).
/// Warp-32 path for devices with `plane_size_min >= 32` eliminates all per-iteration `sync_cube()` barriers.
#[cube(launch_unchecked)]
#[allow(clippy::too_many_arguments)]
pub(super) fn rms_norm_to_q8_1_sums_warp32_kernel(
    x: &[f32],
    weight: &[f32],
    out_f32: &mut [f32],
    out_q8_qs: &mut [u32],
    out_q8_scales: &mut [f32],
    out_q8_sums: &mut [i32],
    cols: u32,
    eps: f32,
    #[comptime] write_f32: bool,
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

    let blocks_per_row = cols_usize / 32usize;
    let n_iters = blocks_per_row.div_ceil(8usize);
    let blk_group = tid / 32usize;
    let lane32 = (tid % 32usize) as u32;

    for it in 0..n_iters {
        let b = it * 8usize + blk_group;
        let active = b < blocks_per_row;
        let c_off = b * 32usize + (lane32 as usize);
        let nv = if active {
            x[row_off + c_off] * inv_rms * weight[c_off]
        } else {
            0.0f32
        };
        if write_f32 && active {
            out_f32[row_off + c_off] = nv;
        }

        // XOR offsets 1..16 never cross bit 5, so this is exact on both plane_dim == 32 and 64.
        let mut amax = f32::abs(nv);
        amax = f32::max(amax, plane_shuffle_xor(amax, 1u32));
        amax = f32::max(amax, plane_shuffle_xor(amax, 2u32));
        amax = f32::max(amax, plane_shuffle_xor(amax, 4u32));
        amax = f32::max(amax, plane_shuffle_xor(amax, 8u32));
        amax = f32::max(amax, plane_shuffle_xor(amax, 16u32));

        let d = amax / 127.0f32;
        let inv_d = select(amax > 0.0f32, 127.0f32 / amax, 0.0f32);
        let q = i32::cast_from(f32::clamp(f32::round(nv * inv_d), -127.0f32, 127.0f32));

        let mut q_sum = q;
        q_sum += plane_shuffle_xor(q_sum, 1u32);
        q_sum += plane_shuffle_xor(q_sum, 2u32);
        q_sum += plane_shuffle_xor(q_sum, 4u32);
        q_sum += plane_shuffle_xor(q_sum, 8u32);
        q_sum += plane_shuffle_xor(q_sum, 16u32);

        let b0 = u32::reinterpret(q) & 0xFFu32;
        let b1 = plane_shuffle_xor(b0, 1u32);
        let pair = b0 | (b1 << 8u32);
        let pair_hi = plane_shuffle_xor(pair, 2u32);

        if active {
            if lane32 == 0u32 {
                out_q8_scales[row * blocks_per_row + b] = d;
                out_q8_sums[row * blocks_per_row + b] = q_sum;
            }
            if (lane32 % 4u32) == 0u32 {
                out_q8_qs[(row * blocks_per_row + b) * 8usize + (lane32 as usize) / 4usize] =
                    pair | (pair_hi << 16u32);
            }
        }
    }
}

/// Fused RMSNorm (`weight`) + optional `f32` write + direct `Q8_1` quantization with integer block sums (`cols % 32 == 0`).
#[allow(clippy::too_many_arguments)]
pub fn rms_norm_to_q8_1_sums(
    dev: &UmaDevice,
    x: &GpuBuffer,
    weight: &GpuBuffer,
    out_f32_opt: Option<&GpuBuffer>,
    out_q8_qs: &GpuBuffer,
    out_q8_scales: &GpuBuffer,
    out_q8_sums: &GpuBuffer,
    rows: usize,
    cols: usize,
    eps: f32,
) {
    assert!(
        cols.is_multiple_of(32),
        "rms_norm_to_q8_1_sums requires cols % 32 == 0"
    );
    let write_f32 = out_f32_opt.is_some();
    let out_f32 = out_f32_opt.unwrap_or(x);
    if dev.plane_size_min >= 32 && dev.profile.plane_dim >= 32 {
        unsafe {
            rms_norm_to_q8_1_sums_warp32_kernel::launch_unchecked(
                &dev.client,
                CubeCount::Static(rows as u32, 1, 1),
                CubeDim::new_1d(256),
                x.as_arg(),
                weight.as_arg(),
                out_f32.as_arg(),
                out_q8_qs.as_arg(),
                out_q8_scales.as_arg(),
                out_q8_sums.as_arg(),
                cols as u32,
                eps,
                write_f32,
            );
        }
    } else {
        unsafe {
            rms_norm_to_q8_1_sums_kernel::launch_unchecked(
                &dev.client,
                CubeCount::Static(rows as u32, 1, 1),
                CubeDim::new_1d(256),
                x.as_arg(),
                weight.as_arg(),
                out_f32.as_arg(),
                out_q8_qs.as_arg(),
                out_q8_scales.as_arg(),
                out_q8_sums.as_arg(),
                cols as u32,
                eps,
                write_f32,
            );
        }
    }
    dev.record_launch();
}
