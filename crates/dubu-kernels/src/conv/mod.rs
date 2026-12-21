use crate::backend::{GpuBuffer, UmaDevice};
use cubecl::prelude::*;

const MAX_GN_PLANES: usize = 32;

/// Fused 2D GroupNorm + optional SiLU activation over contiguous `[C, H, W]` (NCHW) feature maps.
///
/// One cube processes one `(group)` slice of `(C / groups) * H * W` elements.
#[cube(launch_unchecked)]
#[allow(clippy::too_many_arguments)]
pub(super) fn group_norm_silu_2d_kernel(
    x: &[f32],
    gamma: &[f32],
    beta: &[f32],
    out: &mut [f32],
    c_per_group: u32,
    hw: u32,
    eps: f32,
    #[comptime] apply_silu: bool,
) {
    let g = CUBE_POS_X as usize;
    let tid = UNIT_POS_X as usize;
    let cdim = CUBE_DIM_X as usize;
    let cpg = c_per_group as usize;
    let hw_u = hw as usize;
    let group_elems = cpg * hw_u;
    let g_base = g * group_elems;

    let mut local_sum = 0.0f32;
    let mut i = tid;
    while i < group_elems {
        local_sum += x[g_base + i];
        i += cdim;
    }

    let p_sum = plane_sum(local_sum);
    let mut shared = Shared::<[f32]>::new_slice(MAX_GN_PLANES);
    if UNIT_POS_PLANE == 0u32 {
        shared[PLANE_POS as usize] = p_sum;
    }
    sync_cube();

    let n_planes = cdim / (PLANE_DIM as usize);
    let mut total_sum = 0.0f32;
    for p in 0..n_planes {
        total_sum += shared[p];
    }
    let mean = total_sum / f32::cast_from(group_elems as u32);

    let mut local_var = 0.0f32;
    let mut i2 = tid;
    while i2 < group_elems {
        let d = x[g_base + i2] - mean;
        local_var += d * d;
        i2 += cdim;
    }

    let p_var = plane_sum(local_var);
    if UNIT_POS_PLANE == 0u32 {
        shared[PLANE_POS as usize] = p_var;
    }
    sync_cube();

    let mut total_var = 0.0f32;
    for p in 0..n_planes {
        total_var += shared[p];
    }
    let inv_std = 1.0f32 / f32::sqrt(total_var / f32::cast_from(group_elems as u32) + eps);

    let c_start = g * cpg;
    let mut i3 = tid;
    while i3 < group_elems {
        let c = c_start + (i3 / hw_u);
        let y = (x[g_base + i3] - mean) * inv_std * gamma[c] + beta[c];
        out[g_base + i3] = if apply_silu {
            y / (1.0f32 + f32::exp(-y))
        } else {
            y
        };
        i3 += cdim;
    }
}

/// Nearest-neighbor 2× spatial upsample over contiguous `[C, H, W]` -> `[C, 2H, 2W]`.
#[cube(launch_unchecked)]
pub(super) fn upsample_nearest_2x_kernel(
    src: &[f32],
    dst: &mut [f32],
    channels: u32,
    h: u32,
    w: u32,
) {
    let idx =
        (CUBE_POS_Y * CUBE_COUNT_X * CUBE_DIM_X + CUBE_POS_X * CUBE_DIM_X + UNIT_POS_X) as usize;
    let ch = channels as usize;
    let hu = h as usize;
    let wu = w as usize;
    let oh = hu * 2usize;
    let ow = wu * 2usize;
    let total = ch * oh * ow;
    if idx < total {
        let ox = idx % ow;
        let t = idx / ow;
        let oy = t % oh;
        let c = t / oh;
        let iy = oy / 2usize;
        let ix = ox / 2usize;
        dst[idx] = src[(c * hu + iy) * wu + ix];
    }
}

/// 2D `im2col` (NHWC output `[OH*OW, C*KH*KW]` from NCHW input `[C, H, W]`) with zero padding
/// and stride 1 (`conv2d` lowers directly to existing GEMM kernels).
#[cube(launch_unchecked)]
#[allow(clippy::too_many_arguments)]
pub(super) fn im2col_2d_nchw_kernel(
    src: &[f32],
    cols: &mut [f32],
    channels: u32,
    h: u32,
    w: u32,
    kh: u32,
    kw: u32,
    pad_h: u32,
    pad_w: u32,
) {
    let idx =
        (CUBE_POS_Y * CUBE_COUNT_X * CUBE_DIM_X + CUBE_POS_X * CUBE_DIM_X + UNIT_POS_X) as usize;
    let cu = channels as usize;
    let hu = h as usize;
    let wu = w as usize;
    let khu = kh as usize;
    let kwu = kw as usize;
    let ph = pad_h as usize;
    let pw = pad_w as usize;
    let oh = hu + 2usize * ph - khu + 1usize;
    let ow = wu + 2usize * pw - kwu + 1usize;
    let k_dim = cu * khu * kwu;
    let total = oh * ow * k_dim;
    if idx < total {
        let k_idx = idx % k_dim;
        let spatial = idx / k_dim;
        let ox = spatial % ow;
        let oy = spatial / ow;
        let kx = k_idx % kwu;
        let t = k_idx / kwu;
        let ky = t % khu;
        let c = t / khu;
        let iy_p = oy + ky;
        let ix_p = ox + kx;
        let val = if iy_p >= ph && iy_p < hu + ph && ix_p >= pw && ix_p < wu + pw {
            src[(c * hu + (iy_p - ph)) * wu + (ix_p - pw)]
        } else {
            0.0f32
        };
        cols[idx] = val;
    }
}

/// Fused 2D GroupNorm + optional SiLU for `[C, H, W]` VAE feature maps.
#[allow(clippy::too_many_arguments)]
pub fn group_norm_silu_2d(
    dev: &UmaDevice,
    x: &GpuBuffer,
    gamma: &GpuBuffer,
    beta: &GpuBuffer,
    out: &GpuBuffer,
    channels: usize,
    h: usize,
    w: usize,
    groups: usize,
    eps: f32,
    apply_silu: bool,
) {
    assert!(groups > 0 && channels.is_multiple_of(groups));
    let cpg = channels / groups;
    let hw = h * w;
    if cpg * hw == 0 {
        return;
    }
    let dim = 256u32
        .max(dev.profile.plane_dim)
        .min(dev.max_units_per_cube);
    unsafe {
        group_norm_silu_2d_kernel::launch_unchecked(
            &dev.client,
            CubeCount::Static(groups as u32, 1, 1),
            CubeDim::new_1d(dim),
            x.as_arg(),
            gamma.as_arg(),
            beta.as_arg(),
            out.as_arg(),
            cpg as u32,
            hw as u32,
            eps,
            apply_silu,
        );
    }
    dev.record_launch();
}

/// Nearest-neighbor 2× spatial upsample `[C, H, W]` -> `[C, 2H, 2W]`.
pub fn upsample_nearest_2x(
    dev: &UmaDevice,
    src: &GpuBuffer,
    dst: &GpuBuffer,
    channels: usize,
    h: usize,
    w: usize,
) {
    let total = channels * (h * 2) * (w * 2);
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
        upsample_nearest_2x_kernel::launch_unchecked(
            &dev.client,
            CubeCount::Static(cubes_x, cubes_y, 1),
            CubeDim::new_1d(wg),
            src.as_arg(),
            dst.as_arg(),
            channels as u32,
            h as u32,
            w as u32,
        );
    }
    dev.record_launch();
}

/// Lower 2D NCHW convolution input `[C, H, W]` to row-major `[OH*OW, C*KH*KW]` for GEMM.
#[allow(clippy::too_many_arguments)]
pub fn im2col_2d_nchw(
    dev: &UmaDevice,
    src: &GpuBuffer,
    cols: &GpuBuffer,
    channels: usize,
    h: usize,
    w: usize,
    kh: usize,
    kw: usize,
    pad_h: usize,
    pad_w: usize,
) {
    let oh = h + 2 * pad_h - kh + 1;
    let ow = w + 2 * pad_w - kw + 1;
    let total = oh * ow * channels * kh * kw;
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
        im2col_2d_nchw_kernel::launch_unchecked(
            &dev.client,
            CubeCount::Static(cubes_x, cubes_y, 1),
            CubeDim::new_1d(wg),
            src.as_arg(),
            cols.as_arg(),
            channels as u32,
            h as u32,
            w as u32,
            kh as u32,
            kw as u32,
            pad_h as u32,
            pad_w as u32,
        );
    }
    dev.record_launch();
}
