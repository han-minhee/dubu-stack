use super::variants::*;

use crate::kernels::backend::{Device, GpuBuffer};

use super::*;

mod dispatch;
mod fwht;
mod fwht_q8_1;
pub use dispatch::fused_add_comm_bf16_rms_norm_inplace;
pub use dispatch::fused_add_rms_norm;
pub use dispatch::fused_post_add_comm_bf16_scale_pre_rms_norm;
pub use dispatch::fused_post_add_comm_bf16_scale_pre_rms_norm_q8_1;
pub use dispatch::fused_post_add_pre_rms_norm;
pub use dispatch::fused_post_add_scale_pre_rms_norm;
pub use dispatch::fused_post_add_scale_pre_rms_norm_q8_1;
pub use dispatch::rms_norm;
pub use dispatch::rms_norm_add_residual;
pub use dispatch::rms_norm_add_residual_and_scale;
pub use dispatch::rms_norm_scaled_add_residual;
pub use fwht::fused_add_comm_bf16_rms_norm;
pub use fwht::fused_add_comm_bf16_rms_norm_fwht;
pub use fwht::fused_add_comm_bf16_rms_norm_fwht_q8_1_blocksum;
pub use fwht::fused_add_rms_norm_fwht;
pub use fwht::fused_add_rms_norm_fwht_q8_1_blocksum;
pub use fwht::rms_norm_fwht;
pub use fwht::rms_norm_fwht_q8_1_blocksum;
pub use fwht::rms_norm_no_weight_fwht_q8_1_blocksum;
pub use fwht_q8_1::fused_add_comm_bf16_rms_norm_fwht_q8_1;
pub use fwht_q8_1::fused_add_rms_norm_fwht_q8_1;
pub use fwht_q8_1::rms_norm_fwht_q8_1;

/// Fold a 1D row count into a `(cx, cy)` workgroup grid respecting the `65535` per-dimension limit.
pub(super) fn grid_2d_rows(rows: usize) -> (u32, u32) {
    let r = rows.max(1) as u64;
    let cx = r.min(65535);
    let cy = r.div_ceil(cx);
    assert!(
        cy <= 65535,
        "row grid overflow: rows={rows} yields ({cx}, {cy}) > 65535x65535"
    );
    (cx as u32, cy as u32)
}

#[cube(launch_unchecked)]
pub(super) fn rms_norm_kernel(
    x: &[f32],
    weight: &[f32],
    out: &mut [f32],
    rows: u32,
    cols: u32,
    eps: f32,
) {
    let row = (CUBE_POS_Y * CUBE_COUNT_X + CUBE_POS_X) as usize;
    if row >= (rows as usize) {
        return;
    }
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
pub(super) fn fused_add_rms_norm_kernel(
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
pub(super) fn rms_norm_add_residual_kernel(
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
pub(super) fn rms_norm_scaled_add_residual_kernel(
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
pub(super) fn rms_norm_add_residual_and_scale_kernel(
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

/// Fused AllReduce BF16 add + in-place RMSNorm:
/// `x_io = rms_norm(x_io + peer_bf16, weight, eps)`.
#[cube(launch_unchecked)]
pub(super) fn fused_add_comm_bf16_rms_norm_inplace_kernel(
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
pub(super) fn fused_post_add_comm_bf16_scale_pre_rms_norm_kernel(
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
pub(super) fn fused_post_add_comm_bf16_scale_pre_rms_norm_q8_1_kernel(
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
pub(super) fn fused_post_add_scale_pre_rms_norm_kernel(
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
pub(super) fn fused_post_add_scale_pre_rms_norm_q8_1_kernel(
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

#[cfg(test)]
mod tests {
    use super::grid_2d_rows;

    #[test]
    fn grid_2d_rows_folds_over_65535_limit() {
        for rows in [1usize, 1280, 65_535, 65_536, 71_680, 243_712] {
            let (cx, cy) = grid_2d_rows(rows);
            assert!(
                (1..=65_535).contains(&cx),
                "cx out of range for rows={rows}"
            );
            assert!(
                (1..=65_535).contains(&cy),
                "cy out of range for rows={rows}"
            );
            assert!(
                (cx as usize) * (cy as usize) >= rows,
                "grid ({cx}, {cy}) too small for rows={rows}"
            );
        }
        assert_eq!(grid_2d_rows(65_535), (65_535, 1));
        assert_eq!(grid_2d_rows(71_680), (65_535, 2));
        assert_eq!(grid_2d_rows(243_712), (65_535, 4));
    }
}
