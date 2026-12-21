use super::aligned_rope_cube_dim;
use crate::backend::{GpuBuffer, UmaDevice};
use cubecl::prelude::*;

const MAX_ND_HD: usize = 256;
const MAX_ND_PLANES: usize = 8;

/// Apply precomputed N-D RoPE `cos`/`sin` tables (`[seq_len, head_dim / 2]`) in-place
/// to contiguous `[seq_len, n_heads, head_dim]` tensors.
///
/// Covers Flux 3 (4D RoPE), Krea 2 (2D RoPE), and LTX-2.5 (3D split RoPE) uniformly.
#[cube(launch_unchecked)]
#[allow(clippy::too_many_arguments)]
pub(super) fn rope_apply_cos_sin_inplace_kernel(
    buf: &mut [f32],
    cos_tbl: &[f32],
    sin_tbl: &[f32],
    n_heads: u32,
    head_dim: u32,
    #[comptime] neox: bool,
) {
    let b = CUBE_POS_X as usize;
    let h = CUBE_POS_Y as usize;
    let tid = UNIT_POS_X as usize;
    let cdim = CUBE_DIM_X as usize;
    let hd = head_dim as usize;
    let half_hd = hd / 2usize;
    let nh = n_heads as usize;
    let base = (b * nh + h) * hd;
    let tbl_base = b * half_hd;

    let mut sh = Shared::<[f32]>::new_slice(MAX_ND_HD);
    let mut i = tid;
    while i < hd {
        sh[i] = buf[base + i];
        i += cdim;
    }
    sync_cube();

    let mut j = tid;
    while j < hd {
        let pair_idx = if neox {
            select(j < half_hd, j, j - half_hd)
        } else {
            j / 2usize
        };
        let partner = if neox {
            select(j < half_hd, j + half_hd, j - half_hd)
        } else {
            select((j & 1usize) == 0usize, j + 1usize, j - 1usize)
        };
        let is_first = if neox {
            j < half_hd
        } else {
            (j & 1usize) == 0usize
        };
        let c = cos_tbl[tbl_base + pair_idx];
        let s = sin_tbl[tbl_base + pair_idx];
        let v = sh[j];
        let vp = sh[partner];
        buf[base + j] = select(is_first, v * c - vp * s, vp * s + v * c);
        j += cdim;
    }
}

/// Fused per-head RMSNorm + precomputed N-D RoPE (`cos`/`sin` tables `[seq_len, head_dim / 2]`)
/// in a single global-memory pass over `[seq_len, n_heads, head_dim]`.
#[cube(launch_unchecked)]
#[allow(clippy::too_many_arguments)]
pub(super) fn qk_rms_norm_rope_cos_sin_kernel(
    buf: &mut [f32],
    norm_w: &[f32],
    cos_tbl: &[f32],
    sin_tbl: &[f32],
    n_heads: u32,
    head_dim: u32,
    rms_eps: f32,
    #[comptime] neox: bool,
    #[comptime] per_channel_weight: bool,
) {
    let b = CUBE_POS_X as usize;
    let h = CUBE_POS_Y as usize;
    let tid = UNIT_POS_X as usize;
    let cdim = CUBE_DIM_X as usize;
    let hd = head_dim as usize;
    let half_hd = hd / 2usize;
    let nh = n_heads as usize;
    let base = (b * nh + h) * hd;
    let tbl_base = b * half_hd;
    let mut w_base = 0usize;
    if per_channel_weight {
        w_base = h * hd;
    }

    let mut sh = Shared::<[f32]>::new_slice(MAX_ND_HD);
    let mut local_ss = 0.0f32;
    let mut i = tid;
    while i < hd {
        let v = buf[base + i];
        sh[i] = v;
        local_ss += v * v;
        i += cdim;
    }

    let plane_ss = plane_sum(local_ss);
    let mut red = Shared::<[f32]>::new_slice(MAX_ND_PLANES);
    if UNIT_POS_PLANE == 0u32 {
        red[PLANE_POS as usize] = plane_ss;
    }
    sync_cube();

    let n_planes = cdim / (PLANE_DIM as usize);
    let mut total_ss = 0.0f32;
    for p in 0..n_planes {
        total_ss += red[p];
    }
    let inv_rms = 1.0f32 / f32::sqrt(total_ss / f32::cast_from(head_dim) + rms_eps);

    let mut i2 = tid;
    while i2 < hd {
        sh[i2] = sh[i2] * inv_rms * norm_w[w_base + i2];
        i2 += cdim;
    }
    sync_cube();

    let mut j = tid;
    while j < hd {
        let pair_idx = if neox {
            select(j < half_hd, j, j - half_hd)
        } else {
            j / 2usize
        };
        let partner = if neox {
            select(j < half_hd, j + half_hd, j - half_hd)
        } else {
            select((j & 1usize) == 0usize, j + 1usize, j - 1usize)
        };
        let is_first = if neox {
            j < half_hd
        } else {
            (j & 1usize) == 0usize
        };
        let c = cos_tbl[tbl_base + pair_idx];
        let s = sin_tbl[tbl_base + pair_idx];
        let v = sh[j];
        let vp = sh[partner];
        buf[base + j] = select(is_first, v * c - vp * s, vp * s + v * c);
        j += cdim;
    }
}

/// Apply precomputed N-D RoPE (`cos_tbl`, `sin_tbl`: `[seq_len, head_dim / 2]`) in-place.
#[allow(clippy::too_many_arguments)]
pub fn rope_apply_cos_sin_inplace(
    dev: &UmaDevice,
    buf: &GpuBuffer,
    cos_tbl: &GpuBuffer,
    sin_tbl: &GpuBuffer,
    seq_len: usize,
    n_heads: usize,
    head_dim: usize,
    neox: bool,
) {
    assert!(head_dim <= MAX_ND_HD && head_dim.is_multiple_of(2));
    if seq_len == 0 || n_heads == 0 {
        return;
    }
    let dim = aligned_rope_cube_dim(dev, head_dim);
    unsafe {
        rope_apply_cos_sin_inplace_kernel::launch_unchecked(
            &dev.client,
            CubeCount::Static(seq_len as u32, n_heads as u32, 1),
            CubeDim::new_1d(dim),
            buf.as_arg(),
            cos_tbl.as_arg(),
            sin_tbl.as_arg(),
            n_heads as u32,
            head_dim as u32,
            neox,
        );
    }
    dev.record_launch();
}

/// Fused per-head Q/K RMSNorm + precomputed N-D RoPE in-place.
///
/// When `per_channel_weight == true`, `norm_w` has shape `[n_heads * head_dim]` (as in LTX-2.5);
/// otherwise `norm_w` is shared `[head_dim]` (as in Flux 3 and Krea 2).
#[allow(clippy::too_many_arguments)]
pub fn qk_rms_norm_rope_cos_sin(
    dev: &UmaDevice,
    buf: &GpuBuffer,
    norm_w: &GpuBuffer,
    cos_tbl: &GpuBuffer,
    sin_tbl: &GpuBuffer,
    seq_len: usize,
    n_heads: usize,
    head_dim: usize,
    rms_eps: f32,
    neox: bool,
    per_channel_weight: bool,
) {
    assert!(head_dim <= MAX_ND_HD && head_dim.is_multiple_of(2));
    if seq_len == 0 || n_heads == 0 {
        return;
    }
    let dim = aligned_rope_cube_dim(dev, head_dim);
    unsafe {
        qk_rms_norm_rope_cos_sin_kernel::launch_unchecked(
            &dev.client,
            CubeCount::Static(seq_len as u32, n_heads as u32, 1),
            CubeDim::new_1d(dim),
            buf.as_arg(),
            norm_w.as_arg(),
            cos_tbl.as_arg(),
            sin_tbl.as_arg(),
            n_heads as u32,
            head_dim as u32,
            rms_eps,
            neox,
            per_channel_weight,
        );
    }
    dev.record_launch();
}
