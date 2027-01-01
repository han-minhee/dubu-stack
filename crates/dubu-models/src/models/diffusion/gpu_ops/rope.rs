use anyhow::{Result, ensure};
use cubecl::prelude::*;

/// 3D multimodal RoPE coordinate `(temporal, vertical, horizontal)`.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, serde::Serialize, serde::Deserialize)]
pub struct RopeCoord3D {
    pub t: u32,
    pub y: u32,
    pub x: u32,
}

use dubu_kernels::kernels::{Device, GpuBuffer};

use super::kernels::{copy_gpu, grid_2d};
use dubu_kernels::kernels::norm;

/// Standard Flux / DiT sinusoidal timestep embedding (`[cos, sin]` pairs, length `dim`).
pub fn sinusoidal_timestep_embedding(t: f32, dim: usize, max_period: f32) -> Vec<f32> {
    let half = dim / 2;
    let mut out = vec![0.0f32; dim];
    if half == 0 {
        return out;
    }
    let log_max = max_period.ln();
    for i in 0..half {
        let freq = (-log_max * (i as f32) / (half as f32)).exp();
        let angle = t * freq;
        let (s, c) = angle.sin_cos();
        out[i] = c;
        out[half + i] = s;
    }
    out
}

/// Precompute 2D image + 1D text rotary cos/sin tables `[total_seq, head_dim / 2]`
/// for Flux-3 Klein and Krea-2 Turbo joint `[txt, img]` streams.
pub fn build_joint_2d_rope_tables(
    txt_len: usize,
    grid_h: usize,
    grid_w: usize,
    head_dim: usize,
    theta: f32,
) -> (Vec<f32>, Vec<f32>) {
    let half = head_dim / 2;
    let img_len = grid_h * grid_w;
    let total = txt_len + img_len;
    let mut cos_tab = vec![1.0f32; total * half];
    let mut sin_tab = vec![0.0f32; total * half];
    if half == 0 {
        return (cos_tab, sin_tab);
    }
    let half_y = half / 2;
    let half_x = half - half_y;

    // Text tokens: 1D position along the first axis, 0 on spatial axes.
    for pos in 0..txt_len {
        for p in 0..half {
            let exp = (2 * p) as f32 / (head_dim as f32);
            let angle = (pos as f32) / theta.powf(exp);
            let (s, c) = angle.sin_cos();
            cos_tab[pos * half + p] = c;
            sin_tab[pos * half + p] = s;
        }
    }
    // Image tokens: 2D (y, x) spatial rotary frequencies split across head_dim/2.
    for y in 0..grid_h {
        for x in 0..grid_w {
            let tok = txt_len + y * grid_w + x;
            for p in 0..half_y {
                let exp = (2 * p) as f32 / ((half_y.max(1) * 2) as f32);
                let angle = (y as f32) / theta.powf(exp);
                let (s, c) = angle.sin_cos();
                cos_tab[tok * half + p] = c;
                sin_tab[tok * half + p] = s;
            }
            for p in 0..half_x {
                let exp = (2 * p) as f32 / ((half_x.max(1) * 2) as f32);
                let angle = (x as f32) / theta.powf(exp);
                let (s, c) = angle.sin_cos();
                cos_tab[tok * half + half_y + p] = c;
                sin_tab[tok * half + half_y + p] = s;
            }
        }
    }
    (cos_tab, sin_tab)
}

/// Apply precomputed rotary cos/sin tables `[seq, head_dim / 2]` on CPU in-place to
/// `[seq, num_heads, head_dim]` (used by CPU reference implementations).
pub fn apply_rotary_tables_cpu(
    tensor: &mut [f32],
    cos_tab: &[f32],
    sin_tab: &[f32],
    seq_len: usize,
    num_heads: usize,
    head_dim: usize,
) -> Result<()> {
    let half = head_dim / 2;
    ensure!(
        tensor.len() == seq_len * num_heads * head_dim,
        "rotary tensor len mismatch"
    );
    ensure!(
        cos_tab.len() == seq_len * half && sin_tab.len() == seq_len * half,
        "rotary table len mismatch"
    );
    for t in 0..seq_len {
        let cs = &cos_tab[t * half..(t + 1) * half];
        let sn = &sin_tab[t * half..(t + 1) * half];
        for h in 0..num_heads {
            let base = (t * num_heads + h) * head_dim;
            for p in 0..half {
                let x0 = tensor[base + 2 * p];
                let x1 = tensor[base + 2 * p + 1];
                let c = cs[p];
                let s = sn[p];
                tensor[base + 2 * p] = x0 * c - x1 * s;
                tensor[base + 2 * p + 1] = x0 * s + x1 * c;
            }
        }
    }
    Ok(())
}

// ============================================================================
// CubeCL GPU Kernels (2D-grid-safe for arbitrary DiT sequence lengths)
// ============================================================================

#[cube(launch_unchecked)]
fn apply_3d_rope_kernel(
    tensor: &mut [f32],
    coords_i32: &[u32],
    inv_freq: &[f32],
    total_pairs: u32,
    num_heads: u32,
    half_dim: u32,
    n_freq: u32,
) {
    let idx =
        (CUBE_POS_Y * CUBE_COUNT_X * CUBE_DIM_X + CUBE_POS_X * CUBE_DIM_X + UNIT_POS_X) as usize;
    if idx < (total_pairs as usize) {
        let hd2 = half_dim as usize;
        let nh = num_heads as usize;
        let p = idx % hd2;
        let th = idx / hd2;
        let t = th / nh;
        let h = th % nh;
        let pairs_per_axis = select(hd2 / 3usize > 0usize, hd2 / 3usize, 1usize);
        let axis_idx = if p < pairs_per_axis {
            0usize
        } else if p < pairs_per_axis * 2usize {
            1usize
        } else {
            2usize
        };
        let raw_coord = coords_i32[t * 3usize + axis_idx];
        let axis_val = f32::cast_from(raw_coord);
        let freq = inv_freq[p % (n_freq as usize)];
        let angle = axis_val * freq;
        let c = f32::cos(angle);
        let s = f32::sin(angle);
        let base = (t * nh + h) * (hd2 * 2usize) + 2usize * p;
        let x0 = tensor[base];
        let x1 = tensor[base + 1usize];
        tensor[base] = x0 * c - x1 * s;
        tensor[base + 1usize] = x0 * s + x1 * c;
    }
}

/// Upload [`RopeCoord3D`] slice as packed `[seq * 3]` `u32` (reinterpreted `i32`).
pub fn upload_rope_coords_3d(dev: &Device, coords: &[RopeCoord3D]) -> GpuBuffer {
    let mut raw = Vec::with_capacity(coords.len() * 3);
    for c in coords {
        raw.push(c.t);
        raw.push(c.y);
        raw.push(c.x);
    }
    dev.create_u32(&raw)
}

/// Apply 3D multimodal RoPE `(t, y, x)` in-place on GPU (`[seq, num_heads, head_dim]`).
/// Matches `minimax_h3_ops::apply_3d_rope` bit-for-bit.
#[allow(clippy::too_many_arguments)]
pub fn apply_3d_rope_gpu(
    dev: &Device,
    tensor: &GpuBuffer,
    coords_u32: &GpuBuffer,
    inv_freq: &GpuBuffer,
    seq_len: usize,
    num_heads: usize,
    head_dim: usize,
    n_freq: usize,
) {
    let half_dim = head_dim / 2;
    let total_pairs = seq_len * num_heads * half_dim;
    if total_pairs == 0 || n_freq == 0 {
        return;
    }
    let wg = dev.cube_dim_1d(256);
    let (cx, cy) = grid_2d(total_pairs, wg);
    unsafe {
        apply_3d_rope_kernel::launch_unchecked(
            &dev.client,
            CubeCount::Static(cx, cy, 1),
            CubeDim::new_1d(wg),
            tensor.as_arg(),
            coords_u32.as_arg(),
            inv_freq.as_arg(),
            total_pairs as u32,
            num_heads as u32,
            half_dim as u32,
            n_freq as u32,
        );
    }
    dev.record_launch();
}

#[cube(launch_unchecked)]
fn apply_rotary_tables_kernel(
    tensor: &mut [f32],
    cos_tab: &[f32],
    sin_tab: &[f32],
    total_pairs: u32,
    num_heads: u32,
    half_dim: u32,
) {
    let idx =
        (CUBE_POS_Y * CUBE_COUNT_X * CUBE_DIM_X + CUBE_POS_X * CUBE_DIM_X + UNIT_POS_X) as usize;
    if idx < (total_pairs as usize) {
        let hd2 = half_dim as usize;
        let nh = num_heads as usize;
        let p = idx % hd2;
        let th = idx / hd2;
        let t = th / nh;
        let h = th % nh;
        let c = cos_tab[t * hd2 + p];
        let s = sin_tab[t * hd2 + p];
        let base = (t * nh + h) * (hd2 * 2usize) + 2usize * p;
        let x0 = tensor[base];
        let x1 = tensor[base + 1usize];
        tensor[base] = x0 * c - x1 * s;
        tensor[base + 1usize] = x0 * s + x1 * c;
    }
}

/// Apply precomputed `[seq, head_dim / 2]` rotary cos/sin tables in-place on GPU.
#[allow(clippy::too_many_arguments)]
pub fn apply_rotary_tables_gpu(
    dev: &Device,
    tensor: &GpuBuffer,
    cos_tab: &GpuBuffer,
    sin_tab: &GpuBuffer,
    seq_len: usize,
    num_heads: usize,
    head_dim: usize,
) {
    let half_dim = head_dim / 2;
    let total_pairs = seq_len * num_heads * half_dim;
    if total_pairs == 0 {
        return;
    }
    let wg = dev.cube_dim_1d(256);
    let (cx, cy) = grid_2d(total_pairs, wg);
    unsafe {
        apply_rotary_tables_kernel::launch_unchecked(
            &dev.client,
            CubeCount::Static(cx, cy, 1),
            CubeDim::new_1d(wg),
            tensor.as_arg(),
            cos_tab.as_arg(),
            sin_tab.as_arg(),
            total_pairs as u32,
            num_heads as u32,
            half_dim as u32,
        );
    }
    dev.record_launch();
}

/// Fused single-pass weighted RMSNorm + precomputed rotary cos/sin table application for
/// Wave32 targets (`head_dim in {64, 128}`). Packs 8 heads per 256-thread workgroup (8 Wave32
/// planes) to avoid RDNA workgroup-launch bottlenecks while eliminating 2x VRAM roundtrips.
#[cube(launch_unchecked)]
#[allow(clippy::too_many_arguments)]
fn rms_norm_rotary_tables_w32_kernel(
    tensor: &mut [f32],
    weight: &[f32],
    cos_tab: &[f32],
    sin_tab: &[f32],
    total_heads: u32,
    num_heads: u32,
    eps: f32,
    #[comptime] head_dim: usize,
) {
    let head_idx =
        ((CUBE_POS_Y * CUBE_COUNT_X + CUBE_POS_X) as usize) * 8usize + (PLANE_POS as usize);
    if head_idx < (total_heads as usize) {
        let nh = num_heads as usize;
        let t = head_idx / nh;
        let h = head_idx % nh;
        let lane = UNIT_POS_PLANE as usize; // 0..32
        let hd2 = comptime!(head_dim / 2usize);
        let base = (t * nh + h) * head_dim;
        let tab_base = t * hd2;

        if comptime!(head_dim == 64usize) {
            let p = lane;
            let x0 = tensor[base + 2usize * p];
            let x1 = tensor[base + 2usize * p + 1usize];
            let sq = plane_sum(x0 * x0 + x1 * x1);
            let inv_rms = 1.0f32 / f32::sqrt(sq * (1.0f32 / 64.0f32) + eps);
            let n0 = x0 * inv_rms * weight[2usize * p];
            let n1 = x1 * inv_rms * weight[2usize * p + 1usize];
            let c = cos_tab[tab_base + p];
            let s = sin_tab[tab_base + p];
            tensor[base + 2usize * p] = n0 * c - n1 * s;
            tensor[base + 2usize * p + 1usize] = n0 * s + n1 * c;
        } else {
            // head_dim == 128 -> 2 rotary pairs per Wave32 lane.
            let p0 = lane;
            let p1 = lane + 32usize;
            let x0a = tensor[base + 2usize * p0];
            let x1a = tensor[base + 2usize * p0 + 1usize];
            let x0b = tensor[base + 2usize * p1];
            let x1b = tensor[base + 2usize * p1 + 1usize];
            let sq = plane_sum(x0a * x0a + x1a * x1a + x0b * x0b + x1b * x1b);
            let inv_rms = 1.0f32 / f32::sqrt(sq * (1.0f32 / 128.0f32) + eps);

            let n0a = x0a * inv_rms * weight[2usize * p0];
            let n1a = x1a * inv_rms * weight[2usize * p0 + 1usize];
            let ca = cos_tab[tab_base + p0];
            let sa = sin_tab[tab_base + p0];
            tensor[base + 2usize * p0] = n0a * ca - n1a * sa;
            tensor[base + 2usize * p0 + 1usize] = n0a * sa + n1a * ca;

            let n0b = x0b * inv_rms * weight[2usize * p1];
            let n1b = x1b * inv_rms * weight[2usize * p1 + 1usize];
            let cb = cos_tab[tab_base + p1];
            let sb = sin_tab[tab_base + p1];
            tensor[base + 2usize * p1] = n0b * cb - n1b * sb;
            tensor[base + 2usize * p1 + 1usize] = n0b * sb + n1b * cb;
        }
    }
}

/// Fused in-place per-head RMSNorm + precomputed rotary `(cos, sin)` tables on GPU.
/// Dispatches the single-pass 8-wave Wave32 register kernel for `head_dim in {64, 128}` and falls
/// back to `norm::rms_norm` + `apply_rotary_tables_gpu` for tiny/non-Wave32 configurations.
#[allow(clippy::too_many_arguments)]
pub fn rms_norm_rotary_tables_inplace_gpu(
    dev: &Device,
    tensor: &GpuBuffer,
    weight: &GpuBuffer,
    cos_tab: &GpuBuffer,
    sin_tab: &GpuBuffer,
    tmp_out: &GpuBuffer,
    seq_len: usize,
    num_heads: usize,
    head_dim: usize,
    eps: f32,
) {
    if seq_len == 0 || num_heads == 0 || head_dim == 0 {
        return;
    }
    let total_heads = seq_len * num_heads;
    if (head_dim == 64 || head_dim == 128)
        && dev.profile.plane_dim == 32
        && dev.max_units_per_cube >= 256
    {
        let (cx, cy) = grid_2d(total_heads, 8);
        unsafe {
            rms_norm_rotary_tables_w32_kernel::launch_unchecked(
                &dev.client,
                CubeCount::Static(cx, cy, 1),
                CubeDim::new_1d(256),
                tensor.as_arg(),
                weight.as_arg(),
                cos_tab.as_arg(),
                sin_tab.as_arg(),
                total_heads as u32,
                num_heads as u32,
                eps,
                head_dim,
            );
        }
        dev.record_launch();
        return;
    }
    norm::rms_norm(dev, tensor, weight, tmp_out, total_heads, head_dim, eps);
    copy_gpu(dev, tmp_out, tensor, total_heads * head_dim);
    apply_rotary_tables_gpu(dev, tensor, cos_tab, sin_tab, seq_len, num_heads, head_dim);
}

/// Fused single-pass weighted RMSNorm + 3D multimodal RoPE `(t, y, x)` for Wave32 targets
/// (`head_dim in {64, 128}`, 8 heads per 256-thread workgroup).
#[cube(launch_unchecked)]
#[allow(clippy::too_many_arguments)]
fn rms_norm_3d_rope_w32_kernel(
    tensor: &mut [f32],
    weight: &[f32],
    coords_u32: &[u32],
    inv_freq: &[f32],
    total_heads: u32,
    num_heads: u32,
    n_freq: u32,
    eps: f32,
    #[comptime] head_dim: usize,
) {
    let head_idx =
        ((CUBE_POS_Y * CUBE_COUNT_X + CUBE_POS_X) as usize) * 8usize + (PLANE_POS as usize);
    if head_idx < (total_heads as usize) {
        let nh = num_heads as usize;
        let t = head_idx / nh;
        let h = head_idx % nh;
        let lane = UNIT_POS_PLANE as usize;
        let hd2 = comptime!(head_dim / 2usize);
        let pairs_per_axis = comptime!(if hd2 / 3usize > 0usize {
            hd2 / 3usize
        } else {
            1usize
        });
        let base = (t * nh + h) * head_dim;
        let nf = n_freq as usize;

        if comptime!(head_dim == 64usize) {
            let p = lane;
            let x0 = tensor[base + 2usize * p];
            let x1 = tensor[base + 2usize * p + 1usize];
            let sq = plane_sum(x0 * x0 + x1 * x1);
            let inv_rms = 1.0f32 / f32::sqrt(sq * (1.0f32 / 64.0f32) + eps);
            let n0 = x0 * inv_rms * weight[2usize * p];
            let n1 = x1 * inv_rms * weight[2usize * p + 1usize];
            let axis_idx = if p < pairs_per_axis {
                0usize
            } else if p < pairs_per_axis * 2usize {
                1usize
            } else {
                2usize
            };
            let angle = f32::cast_from(coords_u32[t * 3usize + axis_idx]) * inv_freq[p % nf];
            let c = f32::cos(angle);
            let s = f32::sin(angle);
            tensor[base + 2usize * p] = n0 * c - n1 * s;
            tensor[base + 2usize * p + 1usize] = n0 * s + n1 * c;
        } else {
            let p0 = lane;
            let p1 = lane + 32usize;
            let x0a = tensor[base + 2usize * p0];
            let x1a = tensor[base + 2usize * p0 + 1usize];
            let x0b = tensor[base + 2usize * p1];
            let x1b = tensor[base + 2usize * p1 + 1usize];
            let sq = plane_sum(x0a * x0a + x1a * x1a + x0b * x0b + x1b * x1b);
            let inv_rms = 1.0f32 / f32::sqrt(sq * (1.0f32 / 128.0f32) + eps);

            let n0a = x0a * inv_rms * weight[2usize * p0];
            let n1a = x1a * inv_rms * weight[2usize * p0 + 1usize];
            let axis_a = if p0 < pairs_per_axis {
                0usize
            } else if p0 < pairs_per_axis * 2usize {
                1usize
            } else {
                2usize
            };
            let ang_a = f32::cast_from(coords_u32[t * 3usize + axis_a]) * inv_freq[p0 % nf];
            let ca = f32::cos(ang_a);
            let sa = f32::sin(ang_a);
            tensor[base + 2usize * p0] = n0a * ca - n1a * sa;
            tensor[base + 2usize * p0 + 1usize] = n0a * sa + n1a * ca;

            let n0b = x0b * inv_rms * weight[2usize * p1];
            let n1b = x1b * inv_rms * weight[2usize * p1 + 1usize];
            let axis_b = if p1 < pairs_per_axis {
                0usize
            } else if p1 < pairs_per_axis * 2usize {
                1usize
            } else {
                2usize
            };
            let ang_b = f32::cast_from(coords_u32[t * 3usize + axis_b]) * inv_freq[p1 % nf];
            let cb = f32::cos(ang_b);
            let sb = f32::sin(ang_b);
            tensor[base + 2usize * p1] = n0b * cb - n1b * sb;
            tensor[base + 2usize * p1 + 1usize] = n0b * sb + n1b * cb;
        }
    }
}

/// Fused in-place per-head RMSNorm + 3D multimodal RoPE on GPU.
#[allow(clippy::too_many_arguments)]
pub fn rms_norm_3d_rope_inplace_gpu(
    dev: &Device,
    tensor: &GpuBuffer,
    weight: &GpuBuffer,
    coords_u32: &GpuBuffer,
    inv_freq: &GpuBuffer,
    tmp_out: &GpuBuffer,
    seq_len: usize,
    num_heads: usize,
    head_dim: usize,
    n_freq: usize,
    eps: f32,
) {
    if seq_len == 0 || num_heads == 0 || head_dim == 0 || n_freq == 0 {
        return;
    }
    let total_heads = seq_len * num_heads;
    if (head_dim == 64 || head_dim == 128)
        && dev.profile.plane_dim == 32
        && dev.max_units_per_cube >= 256
    {
        let (cx, cy) = grid_2d(total_heads, 8);
        unsafe {
            rms_norm_3d_rope_w32_kernel::launch_unchecked(
                &dev.client,
                CubeCount::Static(cx, cy, 1),
                CubeDim::new_1d(256),
                tensor.as_arg(),
                weight.as_arg(),
                coords_u32.as_arg(),
                inv_freq.as_arg(),
                total_heads as u32,
                num_heads as u32,
                n_freq as u32,
                eps,
                head_dim,
            );
        }
        dev.record_launch();
        return;
    }
    norm::rms_norm(dev, tensor, weight, tmp_out, total_heads, head_dim, eps);
    copy_gpu(dev, tmp_out, tensor, total_heads * head_dim);
    apply_3d_rope_gpu(
        dev, tensor, coords_u32, inv_freq, seq_len, num_heads, head_dim, n_freq,
    );
}
