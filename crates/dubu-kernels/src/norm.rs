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

#[cube]
fn read_bf16_u32_elem(peer_bf16: &[u32], elem_idx: usize) -> f32 {
    let p_word = peer_bf16[elem_idx / 2usize];
    select(
        (elem_idx & 1usize) == 0usize,
        f32::reinterpret((p_word & 0xFFFFu32) << 16u32),
        f32::reinterpret(p_word & 0xFFFF_0000u32),
    )
}

/// Fused AllReduce BF16 add + in-place RMSNorm:
/// `x_io = rms_norm(x_io + peer_bf16, weight, eps)`.
#[cube(launch_unchecked)]
fn fused_add_comm_bf16_rms_norm_inplace_kernel(
    x_io: &mut [f32],
    peer_bf16: &[u32],
    weight: &[f32],
    cols: u32,
    eps: f32,
) {
    let row = CUBE_POS_X as usize;
    let tid = UNIT_POS_X as usize;
    let cube_dim = CUBE_DIM_X as usize;
    let cols_usize = cols as usize;
    let row_off = row * cols_usize;
    let n_planes = cube_dim / (PLANE_DIM as usize);

    let mut local_ss = 0.0f32;
    let mut c = tid;
    while c < cols_usize {
        let elem_idx = row_off + c;
        let v = x_io[elem_idx] + read_bf16_u32_elem(peer_bf16, elem_idx);
        x_io[elem_idx] = v;
        local_ss += v * v;
        c += cube_dim;
    }

    let plane_ss = plane_sum(local_ss);
    let mut shared = Shared::<[f32]>::new_slice(MAX_PLANES_PER_CUBE);
    if UNIT_POS_PLANE == 0u32 {
        shared[PLANE_POS as usize] = plane_ss;
    }
    sync_cube();

    let mut total_ss = 0.0f32;
    for p in 0..n_planes {
        total_ss += shared[p];
    }
    let inv_rms = 1.0f32 / f32::sqrt(total_ss / f32::cast_from(cols) + eps);

    let mut c2 = tid;
    while c2 < cols_usize {
        let elem_idx = row_off + c2;
        x_io[elem_idx] = x_io[elem_idx] * inv_rms * weight[c2];
        c2 += cube_dim;
    }
}

/// Fused BF16 Comm Add + Post-RMSNorm + Residual Add + Optional Output Scale + Pre-RMSNorm.
#[cube(launch_unchecked)]
#[allow(clippy::too_many_arguments)]
fn fused_post_add_comm_bf16_scale_pre_rms_norm_kernel(
    delta_local: &mut [f32],
    peer_bf16: &[u32],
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
        let elem_idx = row_off + c;
        let v = delta_local[elem_idx] + read_bf16_u32_elem(peer_bf16, elem_idx);
        delta_local[elem_idx] = v;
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
        let r = (residual[row_off + c2] + delta_local[row_off + c2] * inv_rms_d * post_w[c2])
            * out_scale;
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

/// Fused BF16 Comm Add + Post-RMSNorm + Residual Add + Optional Output Scale + Pre-RMSNorm + Q8_1 (`cols % 32 == 0`).
#[cube(launch_unchecked)]
#[allow(clippy::too_many_arguments)]
fn fused_post_add_comm_bf16_scale_pre_rms_norm_q8_1_kernel(
    delta_local: &mut [f32],
    peer_bf16: &[u32],
    post_w: &[f32],
    residual: &mut [f32],
    pre_w: &[f32],
    x_q8_qs: &mut [u32],
    x_q8_scales: &mut [f32],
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
        let elem_idx = row_off + c;
        let v = delta_local[elem_idx] + read_bf16_u32_elem(peer_bf16, elem_idx);
        delta_local[elem_idx] = v;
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
        let r = (residual[row_off + c2] + delta_local[row_off + c2] * inv_rms_d * post_w[c2])
            * out_scale;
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
        sh_vals[tid] = if active {
            residual[row_off + c_off] * inv_rms_r * pre_w[c_off]
        } else {
            0.0f32
        };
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

/// Fused Post-RMSNorm + Residual Add + Optional Output Scale + Pre-RMSNorm + Q8_1 Activation Quantization:
/// Computes `residual = (residual + rms_norm(delta, post_w, eps)) * out_scale`, then writes `Q8_1`
/// blocks of `rms_norm(residual, pre_w, eps)` directly into `(x_q8_qs, x_q8_scales)`.
/// Must be launched with `CubeDim::new_1d(256)` and `cols % 32 == 0`.
#[cube(launch_unchecked)]
#[allow(clippy::too_many_arguments)]
fn fused_post_add_scale_pre_rms_norm_q8_1_kernel(
    delta: &[f32],
    post_w: &[f32],
    residual: &mut [f32],
    pre_w: &[f32],
    x_q8_qs: &mut [u32],
    x_q8_scales: &mut [f32],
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
        sh_vals[tid] = if active {
            residual[row_off + c_off] * inv_rms_r * pre_w[c_off]
        } else {
            0.0f32
        };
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
pub fn fused_add_comm_bf16_rms_norm_inplace(
    dev: &UmaDevice,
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
    dev: &UmaDevice,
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
    dev: &UmaDevice,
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
    dev: &UmaDevice,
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

#[cube]
pub(crate) fn shuffle_fwht32_lane(mut v: f32, lane32: u32) -> f32 {
    let p1 = plane_shuffle_xor(v, 1u32);
    v = select((lane32 & 1u32) != 0u32, p1 - v, v + p1);
    let p2 = plane_shuffle_xor(v, 2u32);
    v = select((lane32 & 2u32) != 0u32, p2 - v, v + p2);
    let p4 = plane_shuffle_xor(v, 4u32);
    v = select((lane32 & 4u32) != 0u32, p4 - v, v + p4);
    let p8 = plane_shuffle_xor(v, 8u32);
    v = select((lane32 & 8u32) != 0u32, p8 - v, v + p8);
    let p16 = plane_shuffle_xor(v, 16u32);
    v = select((lane32 & 16u32) != 0u32, p16 - v, v + p16);
    v * 0.176_776_7_f32
}

/// Fused Residual Add + RMSNorm + block-32 FWHT in one kernel pass (`plane_dim >= 32`, `cols % 32 == 0`).
#[cube(launch_unchecked)]
fn fused_add_rms_norm_fwht_shuffle_kernel(
    residual: &mut [f32],
    delta: &[f32],
    weight: &[f32],
    normed: &mut [f32],
    normed_fwht: &mut [f32],
    cols: u32,
    eps: f32,
    #[comptime] do_add: bool,
) {
    let row = CUBE_POS_X as usize;
    let tid = UNIT_POS_X as usize;
    let cube_dim = CUBE_DIM_X as usize;
    let cols_usize = cols as usize;
    let row_off = row * cols_usize;

    let mut local_ss = 0.0f32;
    let mut c = tid;
    while c < cols_usize {
        let base_v = residual[row_off + c];
        let updated = if do_add {
            let u = base_v + delta[row_off + c];
            residual[row_off + c] = u;
            u
        } else {
            base_v
        };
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
    let lane32 = (tid % 32usize) as u32;

    let mut c2 = tid;
    while c2 < cols_usize {
        let nv = residual[row_off + c2] * inv_rms * weight[c2];
        normed[row_off + c2] = nv;
        normed_fwht[row_off + c2] = shuffle_fwht32_lane(nv, lane32);
        c2 += cube_dim;
    }
}

/// Fused Residual Add + RMSNorm + block-32 FWHT (`normed` and `normed_fwht` written together).
#[allow(clippy::too_many_arguments)]
pub fn fused_add_rms_norm_fwht(
    dev: &UmaDevice,
    residual: &GpuBuffer,
    delta: &GpuBuffer,
    weight: &GpuBuffer,
    normed: &GpuBuffer,
    normed_fwht: &GpuBuffer,
    rows: usize,
    cols: usize,
    eps: f32,
) {
    if dev.profile.plane_dim >= 32 && cols.is_multiple_of(32) {
        let cube_dim = dev.cube_dim_1d(256);
        unsafe {
            fused_add_rms_norm_fwht_shuffle_kernel::launch_unchecked(
                &dev.client,
                CubeCount::Static(rows as u32, 1, 1),
                CubeDim::new_1d(cube_dim),
                residual.as_arg(),
                delta.as_arg(),
                weight.as_arg(),
                normed.as_arg(),
                normed_fwht.as_arg(),
                cols as u32,
                eps,
                true,
            );
        }
        dev.record_launch();
    } else {
        fused_add_rms_norm(dev, residual, delta, weight, normed, rows, cols, eps);
        crate::uma_quant_kernels::fwht_rows_block32(dev, normed, normed_fwht, rows * cols);
    }
}

/// Fused `residual += delta_local + unpack_bf16(peer_bf16)`, RMSNorm, and optional block-32 FWHT in one pass.
#[cube(launch_unchecked)]
#[allow(clippy::too_many_arguments)]
fn fused_add_comm_bf16_rms_norm_fwht_shuffle_kernel(
    residual: &mut [f32],
    delta_local: &[f32],
    peer_bf16: &[u32],
    weight: &[f32],
    normed: &mut [f32],
    normed_fwht: &mut [f32],
    cols: u32,
    eps: f32,
    #[comptime] write_fwht: bool,
) {
    let row = CUBE_POS_X as usize;
    let tid = UNIT_POS_X as usize;
    let cube_dim = CUBE_DIM_X as usize;
    let cols_usize = cols as usize;
    let row_off = row * cols_usize;

    let mut local_ss = 0.0f32;
    let mut c = tid;
    while c < cols_usize {
        let base_v = residual[row_off + c];
        let elem_idx = row_off + c;
        let p_word = peer_bf16[elem_idx / 2usize];
        let pv = if (c & 1usize) == 0usize {
            f32::reinterpret((p_word & 0xFFFFu32) << 16u32)
        } else {
            f32::reinterpret(p_word & 0xFFFF_0000u32)
        };
        let u = base_v + delta_local[elem_idx] + pv;
        residual[elem_idx] = u;
        local_ss += u * u;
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
    let lane32 = (tid % 32usize) as u32;

    let mut c2 = tid;
    while c2 < cols_usize {
        let nv = residual[row_off + c2] * inv_rms * weight[c2];
        normed[row_off + c2] = nv;
        if comptime!(write_fwht) {
            normed_fwht[row_off + c2] = shuffle_fwht32_lane(nv, lane32);
        }
        c2 += cube_dim;
    }
}

/// Single-launch AllReduce(optional BF16 peer) + Residual Add + RMSNorm + FWHT_32 + Q8_1_BlockSum.
#[cube(launch_unchecked)]
#[allow(clippy::too_many_arguments)]
fn fused_add_comm_bf16_rms_norm_fwht_q8_1_blocksum_kernel(
    residual: &mut [f32],
    delta_local: &[f32],
    peer_bf16: &[u32],
    weight: &[f32],
    normed: &mut [f32],
    q8_qs: &mut [u32],
    q8_scales: &mut [f32],
    q8_sums: &mut [i32],
    cols: u32,
    eps: f32,
    #[comptime] do_add: bool,
    #[comptime] has_comm: bool,
    #[comptime] has_weight: bool,
    #[comptime] write_normed: bool,
) {
    let row = CUBE_POS_X as usize;
    let tid = UNIT_POS_X as usize;
    let cube_dim = CUBE_DIM_X as usize;
    let cols_usize = cols as usize;
    let row_off = row * cols_usize;
    let bpr = cols_usize / 32usize;

    let mut local_ss = 0.0f32;
    let mut c = tid;
    while c < cols_usize {
        let elem_idx = row_off + c;
        let base_v = residual[elem_idx];
        let updated = if comptime!(do_add) {
            let d = delta_local[elem_idx];
            let mut pv = 0.0f32;
            if comptime!(has_comm) {
                let p_word = peer_bf16[elem_idx / 2usize];
                if (c & 1usize) == 0usize {
                    pv = f32::reinterpret((p_word & 0xFFFFu32) << 16u32);
                } else {
                    pv = f32::reinterpret(p_word & 0xFFFF_0000u32);
                }
            }
            let u = base_v + d + pv;
            residual[elem_idx] = u;
            u
        } else {
            base_v
        };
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
    let lane32 = (tid % 32usize) as u32;

    let mut c2 = tid;
    while c2 < cols_usize {
        let nv = if comptime!(has_weight) {
            residual[row_off + c2] * inv_rms * weight[c2]
        } else {
            residual[row_off + c2] * inv_rms
        };
        if comptime!(write_normed) {
            normed[row_off + c2] = nv;
        }
        let v_rot = shuffle_fwht32_lane(nv, lane32);

        let mut amax = f32::abs(v_rot);
        amax = f32::max(amax, plane_shuffle_xor(amax, 1u32));
        amax = f32::max(amax, plane_shuffle_xor(amax, 2u32));
        amax = f32::max(amax, plane_shuffle_xor(amax, 4u32));
        amax = f32::max(amax, plane_shuffle_xor(amax, 8u32));
        amax = f32::max(amax, plane_shuffle_xor(amax, 16u32));

        let d = amax / 127.0f32;
        let inv_d = select(amax > 0.0f32, 127.0f32 / amax, 0.0f32);
        let q = i32::cast_from(f32::clamp(f32::round(v_rot * inv_d), -127.0f32, 127.0f32));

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

        let blk = row * bpr + (c2 / 32usize);
        if lane32 == 0u32 {
            q8_scales[blk] = d;
            q8_sums[blk] = q_sum;
        }
        if (lane32 % 4u32) == 0u32 {
            q8_qs[blk * 8usize + (lane32 as usize) / 4usize] = pair | (pair_hi << 16u32);
        }
        c2 += cube_dim;
    }
}

/// Fused optional AllReduce(`peer_bf16`) + Residual Add(`delta_local`) + RMSNorm + FWHT_32 + `Q8_1_BlockSum`.
#[allow(clippy::too_many_arguments)]
pub fn fused_add_comm_bf16_rms_norm_fwht_q8_1_blocksum(
    dev: &UmaDevice,
    residual: &GpuBuffer,
    delta_local: Option<&GpuBuffer>,
    peer_bf16_u32: Option<&GpuBuffer>,
    weight: &GpuBuffer,
    normed: &GpuBuffer,
    q8_qs: &GpuBuffer,
    q8_scales: &GpuBuffer,
    q8_sums: &GpuBuffer,
    rows: usize,
    cols: usize,
    eps: f32,
) {
    let do_add = delta_local.is_some();
    let has_comm = do_add && peer_bf16_u32.is_some();
    if dev.plane_size_min >= 32 && cols.is_multiple_of(32) {
        let cube_dim = dev.cube_dim_1d(256).max(32);
        let dl = delta_local.unwrap_or(residual);
        let pb = peer_bf16_u32.unwrap_or(residual);
        unsafe {
            fused_add_comm_bf16_rms_norm_fwht_q8_1_blocksum_kernel::launch_unchecked(
                &dev.client,
                CubeCount::Static(rows as u32, 1, 1),
                CubeDim::new_1d(cube_dim),
                residual.as_arg(),
                dl.as_arg(),
                pb.as_arg(),
                weight.as_arg(),
                normed.as_arg(),
                q8_qs.as_arg(),
                q8_scales.as_arg(),
                q8_sums.as_arg(),
                cols as u32,
                eps,
                do_add,
                has_comm,
                true,
                true,
            );
        }
        dev.record_launch();
    } else {
        match (delta_local, peer_bf16_u32) {
            (Some(dl), Some(pb)) => {
                fused_add_comm_bf16_rms_norm(
                    dev, residual, dl, pb, weight, normed, rows, cols, eps,
                );
            }
            (Some(dl), None) => {
                fused_add_rms_norm(dev, residual, dl, weight, normed, rows, cols, eps);
            }
            _ => {
                rms_norm(dev, residual, weight, normed, rows, cols, eps);
            }
        }
        crate::uma_quant_kernels::fwht_rows_block32_q8_1_blocksum(
            dev,
            normed,
            q8_qs,
            q8_scales,
            q8_sums,
            rows * cols,
        );
    }
}

/// Single-node fused RMSNorm + block-32 FWHT + `Q8_1_BlockSum` (`q8_qs`, `q8_scales`, `q8_sums`).
#[allow(clippy::too_many_arguments)]
pub fn rms_norm_fwht_q8_1_blocksum(
    dev: &UmaDevice,
    x: &GpuBuffer,
    weight: &GpuBuffer,
    normed: &GpuBuffer,
    q8_qs: &GpuBuffer,
    q8_scales: &GpuBuffer,
    q8_sums: &GpuBuffer,
    rows: usize,
    cols: usize,
    eps: f32,
) {
    fused_add_comm_bf16_rms_norm_fwht_q8_1_blocksum(
        dev, x, None, None, weight, normed, q8_qs, q8_scales, q8_sums, rows, cols, eps,
    );
}

/// Fused weightless RMSNorm + block-32 FWHT + `Q8_1_BlockSum` (`q8_qs`, `q8_scales`, `q8_sums`).
/// Eliminates the intermediate F32 normalized buffer roundtrip (e.g. DeepSeek V4.1 mHC `fn_w`).
#[allow(clippy::too_many_arguments)]
pub fn rms_norm_no_weight_fwht_q8_1_blocksum(
    dev: &UmaDevice,
    x: &GpuBuffer,
    q8_qs: &GpuBuffer,
    q8_scales: &GpuBuffer,
    q8_sums: &GpuBuffer,
    rows: usize,
    cols: usize,
    eps: f32,
) {
    if dev.plane_size_min >= 32 && cols.is_multiple_of(32) {
        let cube_dim = dev.cube_dim_1d(256).max(32);
        unsafe {
            fused_add_comm_bf16_rms_norm_fwht_q8_1_blocksum_kernel::launch_unchecked(
                &dev.client,
                CubeCount::Static(rows as u32, 1, 1),
                CubeDim::new_1d(cube_dim),
                x.as_arg(),
                x.as_arg(),
                x.as_arg(),
                x.as_arg(),
                x.as_arg(),
                q8_qs.as_arg(),
                q8_scales.as_arg(),
                q8_sums.as_arg(),
                cols as u32,
                eps,
                false,
                false,
                false,
                false,
            );
        }
        dev.record_launch();
    } else {
        let tmp = dev.empty_f32(rows * cols);
        rms_norm_no_weight(dev, x, &tmp, rows, cols, eps);
        crate::uma_quant_kernels::fwht_rows_block32_q8_1_blocksum(
            dev,
            &tmp,
            q8_qs,
            q8_scales,
            q8_sums,
            rows * cols,
        );
    }
}

/// Single-node fused Residual Add (`residual += delta`) + RMSNorm + block-32 FWHT + `Q8_1_BlockSum`.
#[allow(clippy::too_many_arguments)]
pub fn fused_add_rms_norm_fwht_q8_1_blocksum(
    dev: &UmaDevice,
    residual: &GpuBuffer,
    delta: &GpuBuffer,
    weight: &GpuBuffer,
    normed: &GpuBuffer,
    q8_qs: &GpuBuffer,
    q8_scales: &GpuBuffer,
    q8_sums: &GpuBuffer,
    rows: usize,
    cols: usize,
    eps: f32,
) {
    fused_add_comm_bf16_rms_norm_fwht_q8_1_blocksum(
        dev,
        residual,
        Some(delta),
        None,
        weight,
        normed,
        q8_qs,
        q8_scales,
        q8_sums,
        rows,
        cols,
        eps,
    );
}

/// Fused `residual += delta_local + peer_bf16` + RMSNorm + block-32 FWHT (`normed` & `normed_fwht`).
#[allow(clippy::too_many_arguments)]
pub fn fused_add_comm_bf16_rms_norm_fwht(
    dev: &UmaDevice,
    residual: &GpuBuffer,
    delta_local: &GpuBuffer,
    peer_bf16_u32: &GpuBuffer,
    weight: &GpuBuffer,
    normed: &GpuBuffer,
    normed_fwht: &GpuBuffer,
    rows: usize,
    cols: usize,
    eps: f32,
) {
    if dev.profile.plane_dim >= 32 && cols.is_multiple_of(32) {
        let cube_dim = dev.cube_dim_1d(256);
        unsafe {
            fused_add_comm_bf16_rms_norm_fwht_shuffle_kernel::launch_unchecked(
                &dev.client,
                CubeCount::Static(rows as u32, 1, 1),
                CubeDim::new_1d(cube_dim),
                residual.as_arg(),
                delta_local.as_arg(),
                peer_bf16_u32.as_arg(),
                weight.as_arg(),
                normed.as_arg(),
                normed_fwht.as_arg(),
                cols as u32,
                eps,
                true,
            );
        }
        dev.record_launch();
    } else {
        crate::uma_quant_kernels::add_f32_with_bf16_u32(
            dev,
            delta_local,
            peer_bf16_u32,
            delta_local,
            rows * cols,
        );
        fused_add_rms_norm_fwht(
            dev,
            residual,
            delta_local,
            weight,
            normed,
            normed_fwht,
            rows,
            cols,
            eps,
        );
    }
}

/// Fused `residual += delta_local + peer_bf16` + RMSNorm (no FWHT).
#[allow(clippy::too_many_arguments)]
pub fn fused_add_comm_bf16_rms_norm(
    dev: &UmaDevice,
    residual: &GpuBuffer,
    delta_local: &GpuBuffer,
    peer_bf16_u32: &GpuBuffer,
    weight: &GpuBuffer,
    normed: &GpuBuffer,
    rows: usize,
    cols: usize,
    eps: f32,
) {
    if dev.profile.plane_dim >= 32 && cols.is_multiple_of(32) {
        let cube_dim = dev.cube_dim_1d(256);
        unsafe {
            fused_add_comm_bf16_rms_norm_fwht_shuffle_kernel::launch_unchecked(
                &dev.client,
                CubeCount::Static(rows as u32, 1, 1),
                CubeDim::new_1d(cube_dim),
                residual.as_arg(),
                delta_local.as_arg(),
                peer_bf16_u32.as_arg(),
                weight.as_arg(),
                normed.as_arg(),
                normed.as_arg(),
                cols as u32,
                eps,
                false,
            );
        }
        dev.record_launch();
    } else {
        crate::uma_quant_kernels::add_residual_comm_bf16_u32(
            dev,
            residual,
            delta_local,
            peer_bf16_u32,
            rows * cols,
        );
        rms_norm(dev, residual, weight, normed, rows, cols, eps);
    }
}

/// Fused RMSNorm + block-32 FWHT (`normed` and `normed_fwht` written in one pass).
#[allow(clippy::too_many_arguments)]
pub fn rms_norm_fwht(
    dev: &UmaDevice,
    x: &GpuBuffer,
    weight: &GpuBuffer,
    normed: &GpuBuffer,
    normed_fwht: &GpuBuffer,
    rows: usize,
    cols: usize,
    eps: f32,
) {
    if dev.profile.plane_dim >= 32 && cols.is_multiple_of(32) {
        let cube_dim = dev.cube_dim_1d(256);
        unsafe {
            fused_add_rms_norm_fwht_shuffle_kernel::launch_unchecked(
                &dev.client,
                CubeCount::Static(rows as u32, 1, 1),
                CubeDim::new_1d(cube_dim),
                x.as_arg(),
                x.as_arg(),
                weight.as_arg(),
                normed.as_arg(),
                normed_fwht.as_arg(),
                cols as u32,
                eps,
                false,
            );
        }
        dev.record_launch();
    } else {
        rms_norm(dev, x, weight, normed, rows, cols, eps);
        crate::uma_quant_kernels::fwht_rows_block32(dev, normed, normed_fwht, rows * cols);
    }
}

/// Zero-LDS single-pass `(optional residual += delta + optional peer_bf16) -> RMSNorm -> FWHT_32 -> Q8_1`.
#[cube(launch_unchecked)]
#[allow(clippy::too_many_arguments)]
fn fused_add_comm_bf16_rms_norm_fwht_q8_1_shuffle_kernel(
    residual: &mut [f32],
    delta_local: &[f32],
    peer_bf16: &[u32],
    weight: &[f32],
    normed: &mut [f32],
    normed_fwht: &mut [f32],
    q8_qs: &mut [u32],
    q8_scales: &mut [f32],
    cols: u32,
    eps: f32,
    #[comptime] do_add: bool,
    #[comptime] has_peer_bf16: bool,
    #[comptime] write_fwht: bool,
) {
    let row = CUBE_POS_X as usize;
    let tid = UNIT_POS_X as usize;
    let cube_dim = CUBE_DIM_X as usize;
    let cols_usize = cols as usize;
    let row_off = row * cols_usize;
    let blks_per_row = cols_usize / 32usize;

    let mut local_ss = 0.0f32;
    let mut c = tid;
    while c < cols_usize {
        let elem_idx = row_off + c;
        let base_v = residual[elem_idx];
        let u = if comptime!(do_add && has_peer_bf16) {
            let p_word = peer_bf16[elem_idx / 2usize];
            let pv = if (c & 1usize) == 0usize {
                f32::reinterpret((p_word & 0xFFFFu32) << 16u32)
            } else {
                f32::reinterpret(p_word & 0xFFFF_0000u32)
            };
            let v = base_v + delta_local[elem_idx] + pv;
            residual[elem_idx] = v;
            v
        } else if comptime!(do_add) {
            let v = base_v + delta_local[elem_idx];
            residual[elem_idx] = v;
            v
        } else {
            base_v
        };
        local_ss += u * u;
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
    let lane32 = (tid % 32usize) as u32;

    let mut c2 = tid;
    while c2 < cols_usize {
        let nv = residual[row_off + c2] * inv_rms * weight[c2];
        normed[row_off + c2] = nv;
        let rot = if comptime!(write_fwht) {
            let r = shuffle_fwht32_lane(nv, lane32);
            normed_fwht[row_off + c2] = r;
            r
        } else {
            nv
        };

        let abs_r = f32::abs(rot);
        let mut amax = f32::max(abs_r, plane_shuffle_xor(abs_r, 1u32));
        amax = f32::max(amax, plane_shuffle_xor(amax, 2u32));
        amax = f32::max(amax, plane_shuffle_xor(amax, 4u32));
        amax = f32::max(amax, plane_shuffle_xor(amax, 8u32));
        amax = f32::max(amax, plane_shuffle_xor(amax, 16u32));

        let d = amax / 127.0f32;
        let inv_d = select(amax > 0.0f32, 127.0f32 / amax, 0.0f32);
        let q = i32::cast_from(f32::clamp(f32::round(rot * inv_d), -127.0f32, 127.0f32));
        let q0 = u32::reinterpret(q) & 0xFFu32;
        let q1 = plane_shuffle_xor(q0, 1u32);
        let q2 = plane_shuffle_xor(q0, 2u32);
        let q3 = plane_shuffle_xor(q0, 3u32);

        let blk = row * blks_per_row + (c2 / 32usize);
        if lane32 == 0u32 {
            q8_scales[blk] = d;
        }
        if (lane32 & 3u32) == 0u32 {
            q8_qs[blk * 8usize + ((lane32 >> 2u32) as usize)] =
                q0 | (q1 << 8u32) | (q2 << 16u32) | (q3 << 24u32);
        }
        c2 += cube_dim;
    }
}

/// Fused Residual Add + RMSNorm + block-32 FWHT + Q8_1 quantization in one kernel pass.
#[allow(clippy::too_many_arguments)]
pub fn fused_add_rms_norm_fwht_q8_1(
    dev: &UmaDevice,
    residual: &GpuBuffer,
    delta: &GpuBuffer,
    weight: &GpuBuffer,
    normed: &GpuBuffer,
    normed_fwht: &GpuBuffer,
    q8_qs: &GpuBuffer,
    q8_scales: &GpuBuffer,
    rows: usize,
    cols: usize,
    eps: f32,
) {
    if dev.profile.plane_dim >= 32 && cols.is_multiple_of(32) {
        let cube_dim = dev.cube_dim_1d(256);
        unsafe {
            fused_add_comm_bf16_rms_norm_fwht_q8_1_shuffle_kernel::launch_unchecked(
                &dev.client,
                CubeCount::Static(rows as u32, 1, 1),
                CubeDim::new_1d(cube_dim),
                residual.as_arg(),
                delta.as_arg(),
                delta.as_arg(),
                weight.as_arg(),
                normed.as_arg(),
                normed_fwht.as_arg(),
                q8_qs.as_arg(),
                q8_scales.as_arg(),
                cols as u32,
                eps,
                true,
                false,
                true,
            );
        }
        dev.record_launch();
    } else {
        fused_add_rms_norm_fwht(
            dev,
            residual,
            delta,
            weight,
            normed,
            normed_fwht,
            rows,
            cols,
            eps,
        );
        crate::gemv::quantize_f32_to_q8_1(dev, normed_fwht, q8_qs, q8_scales, rows, cols);
    }
}

/// Fused `residual += delta_local + peer_bf16` + RMSNorm + block-32 FWHT + Q8_1 quantization in one pass.
#[allow(clippy::too_many_arguments)]
pub fn fused_add_comm_bf16_rms_norm_fwht_q8_1(
    dev: &UmaDevice,
    residual: &GpuBuffer,
    delta_local: &GpuBuffer,
    peer_bf16_u32: &GpuBuffer,
    weight: &GpuBuffer,
    normed: &GpuBuffer,
    normed_fwht: &GpuBuffer,
    q8_qs: &GpuBuffer,
    q8_scales: &GpuBuffer,
    rows: usize,
    cols: usize,
    eps: f32,
) {
    if dev.profile.plane_dim >= 32 && cols.is_multiple_of(32) {
        let cube_dim = dev.cube_dim_1d(256);
        unsafe {
            fused_add_comm_bf16_rms_norm_fwht_q8_1_shuffle_kernel::launch_unchecked(
                &dev.client,
                CubeCount::Static(rows as u32, 1, 1),
                CubeDim::new_1d(cube_dim),
                residual.as_arg(),
                delta_local.as_arg(),
                peer_bf16_u32.as_arg(),
                weight.as_arg(),
                normed.as_arg(),
                normed_fwht.as_arg(),
                q8_qs.as_arg(),
                q8_scales.as_arg(),
                cols as u32,
                eps,
                true,
                true,
                true,
            );
        }
        dev.record_launch();
    } else {
        fused_add_comm_bf16_rms_norm_fwht(
            dev,
            residual,
            delta_local,
            peer_bf16_u32,
            weight,
            normed,
            normed_fwht,
            rows,
            cols,
            eps,
        );
        crate::gemv::quantize_f32_to_q8_1(dev, normed_fwht, q8_qs, q8_scales, rows, cols);
    }
}

/// Fused RMSNorm + block-32 FWHT + Q8_1 quantization in one pass.
#[allow(clippy::too_many_arguments)]
pub fn rms_norm_fwht_q8_1(
    dev: &UmaDevice,
    x: &GpuBuffer,
    weight: &GpuBuffer,
    normed: &GpuBuffer,
    normed_fwht: &GpuBuffer,
    q8_qs: &GpuBuffer,
    q8_scales: &GpuBuffer,
    rows: usize,
    cols: usize,
    eps: f32,
) {
    if dev.profile.plane_dim >= 32 && cols.is_multiple_of(32) {
        let cube_dim = dev.cube_dim_1d(256);
        unsafe {
            fused_add_comm_bf16_rms_norm_fwht_q8_1_shuffle_kernel::launch_unchecked(
                &dev.client,
                CubeCount::Static(rows as u32, 1, 1),
                CubeDim::new_1d(cube_dim),
                x.as_arg(),
                x.as_arg(),
                x.as_arg(),
                weight.as_arg(),
                normed.as_arg(),
                normed_fwht.as_arg(),
                q8_qs.as_arg(),
                q8_scales.as_arg(),
                cols as u32,
                eps,
                false,
                false,
                true,
            );
        }
        dev.record_launch();
    } else {
        rms_norm_fwht(dev, x, weight, normed, normed_fwht, rows, cols, eps);
        crate::gemv::quantize_f32_to_q8_1(dev, normed_fwht, q8_qs, q8_scales, rows, cols);
    }
}

#[cube(launch_unchecked)]
fn rms_norm_no_weight_additive_eps_kernel(x: &[f32], out: &mut [f32], cols: u32, eps: f32) {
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
fn layer_norm_kernel(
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

/// Per-row L2 norm clipping with optional per-element scale and optional token-level `tau` multiplier:
/// `c = min(1.0, thresh / sqrt(sum(x^2) + eps))`, `out[r, j] = x[r, j] * scale_or_1 * clip_factor * tau_or_1`.
#[cube(launch_unchecked)]
#[allow(clippy::too_many_arguments)]
fn l2_clip_rows_kernel(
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

/// Gated RMSNorm with Sigmoid gate (real Qwen 4 / `qwen4exp` DeltaNet):
/// `out = rms_norm(x, weight, eps) * sigmoid(z[t * z_stride + z_offset + vh * cols + c])`,
/// optionally writing F32 `out` and/or quantized `Q8_1` blocks directly for `ssm_out` GEMV/GEMM.
/// When `write_q8_1` is true, must be launched with `CubeDim::new_1d(256)` and `cols % 32 == 0`.
#[cube(launch_unchecked)]
#[allow(clippy::too_many_arguments)]
fn gated_rms_norm_sigmoid_kernel(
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
fn rms_norm_to_q8_1_offset_kernel(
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
