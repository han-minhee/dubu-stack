use super::MAX_PLANES_PER_CUBE;
use crate::backend::{GpuBuffer, UmaDevice};
use cubecl::prelude::*;

/// Fused affine-less LayerNorm + adaLN-Zero modulation:
/// `out[r, c] = ((x[r, c] - mean) * inv_std) * (1.0 + scale[m_off + c]) + shift[m_off + c]`.
///
/// When `broadcast_mod == true`, `scale` and `shift` are `[cols]` (shared across all tokens);
/// otherwise they are `[rows, cols]` (per-token conditioning).
#[cube(launch_unchecked)]
#[allow(clippy::too_many_arguments)]
pub(super) fn layer_norm_adaln_modulate_kernel(
    x: &[f32],
    scale: &[f32],
    shift: &[f32],
    out: &mut [f32],
    cols: u32,
    eps: f32,
    #[comptime] broadcast_mod: bool,
) {
    let row = CUBE_POS_X as usize;
    let tid = UNIT_POS_X as usize;
    let cube_dim = CUBE_DIM_X as usize;
    let cols_u = cols as usize;
    let row_off = row * cols_u;
    let mut mod_off = 0usize;
    if !broadcast_mod {
        mod_off = row_off;
    }

    let mut local_sum = 0.0f32;
    let mut c = tid;
    while c < cols_u {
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
    while c2 < cols_u {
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
    while c3 < cols_u {
        let norm = (x[row_off + c3] - mean) * inv_std;
        out[row_off + c3] = norm * (1.0f32 + scale[mod_off + c3]) + shift[mod_off + c3];
        c3 += cube_dim;
    }
}

/// In-place DiT gated residual add:
/// `x[r, c] += gate[g_off + c] * y[r, c]`.
#[cube(launch_unchecked)]
pub(super) fn residual_gated_add_kernel(
    x: &mut [f32],
    gate: &[f32],
    y: &[f32],
    rows: u32,
    cols: u32,
    #[comptime] broadcast_gate: bool,
) {
    let idx =
        (CUBE_POS_Y * CUBE_COUNT_X * CUBE_DIM_X + CUBE_POS_X * CUBE_DIM_X + UNIT_POS_X) as usize;
    let total = (rows as usize) * (cols as usize);
    if idx < total {
        let c = idx % (cols as usize);
        let mut g_idx = c;
        if !broadcast_gate {
            g_idx = idx;
        }
        x[idx] += gate[g_idx] * y[idx];
    }
}

fn adaln_cube_dim(dev: &UmaDevice, cols: usize) -> u32 {
    let p = dev.profile.plane_dim.max(1);
    let desired = (cols as u32).min(256).max(p);
    (desired.div_ceil(p) * p).min(dev.max_units_per_cube).max(p)
}

/// Launch fused affine-less LayerNorm + adaLN-Zero `(1 + scale) * norm(x) + shift`.
#[allow(clippy::too_many_arguments)]
pub fn layer_norm_adaln_modulate(
    dev: &UmaDevice,
    x: &GpuBuffer,
    scale: &GpuBuffer,
    shift: &GpuBuffer,
    out: &GpuBuffer,
    rows: usize,
    cols: usize,
    eps: f32,
    broadcast_mod: bool,
) {
    if rows == 0 || cols == 0 {
        return;
    }
    let dim = adaln_cube_dim(dev, cols);
    unsafe {
        layer_norm_adaln_modulate_kernel::launch_unchecked(
            &dev.client,
            CubeCount::Static(rows as u32, 1, 1),
            CubeDim::new_1d(dim),
            x.as_arg(),
            scale.as_arg(),
            shift.as_arg(),
            out.as_arg(),
            cols as u32,
            eps,
            broadcast_mod,
        );
    }
    dev.record_launch();
}

/// Launch in-place DiT gated residual update `x += gate * y`.
pub fn residual_gated_add(
    dev: &UmaDevice,
    x: &GpuBuffer,
    gate: &GpuBuffer,
    y: &GpuBuffer,
    rows: usize,
    cols: usize,
    broadcast_gate: bool,
) {
    let total = rows * cols;
    if total == 0 {
        return;
    }
    let wg = 256u32
        .max(dev.profile.plane_dim)
        .min(dev.max_units_per_cube);
    let cubes = (total as u32).div_ceil(wg);
    let cubes_x = cubes.min(65535);
    let cubes_y = cubes.div_ceil(cubes_x);
    unsafe {
        residual_gated_add_kernel::launch_unchecked(
            &dev.client,
            CubeCount::Static(cubes_x, cubes_y, 1),
            CubeDim::new_1d(wg),
            x.as_arg(),
            gate.as_arg(),
            y.as_arg(),
            rows as u32,
            cols as u32,
            broadcast_gate,
        );
    }
    dev.record_launch();
}
