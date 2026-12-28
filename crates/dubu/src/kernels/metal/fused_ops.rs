//! Single-pass `float4` (`Vector<f32, Const<4>>`) fused Metal decode micro-ops:
//! - `metal_rms_norm_vec4`: single-read 128-bit RMSNorm (`cols <= 8192` cached in registers)
//! - `metal_fused_add_rms_norm_vec4`: single-read 128-bit Residual Add + RMSNorm
//! - `metal_rms_norm_q8_1_vec4`: single-read 128-bit RMSNorm + block-32 `Q8_1` quantization

use cubecl::prelude::*;

use crate::kernels::backend::{Device, GpuBuffer};

const METAL_NORM_CUBE_DIM: usize = 256;
const METAL_NORM_MAX_PLANES: usize = 8;
const METAL_NORM_REG_CACHE_V4: usize = 8; // 8 * 256 * 4 = 8192 floats

#[cube]
fn vec4_sum_sq(v: Vector<f32, Const<4>>) -> f32 {
    let sq = v * v;
    (sq.extract(0usize) + sq.extract(1usize)) + (sq.extract(2usize) + sq.extract(3usize))
}

#[cube]
fn cube_reduce_sum_8planes(local_sum: f32) -> f32 {
    let p_sum = plane_sum(local_sum);
    let mut sh = Shared::<[f32]>::new_slice(METAL_NORM_MAX_PLANES);
    if UNIT_POS_PLANE == 0u32 {
        sh[PLANE_POS as usize] = p_sum;
    }
    sync_cube();
    let n_planes = (CUBE_DIM_X / PLANE_DIM) as usize;
    let mut total = 0.0f32;
    for p in 0..n_planes {
        total += sh[p];
    }
    total
}

/// Single-pass 128-bit `float4` RMSNorm for Metal (`CubeDim = 256`, `cols % 4 == 0`).
/// When `cache_in_regs == true` (`cols <= 8192`), `x` is loaded from global memory only once
/// and held in registers across the 32-byte simdgroup reduction barrier.
#[cube(launch_unchecked)]
pub(crate) fn metal_rms_norm_vec4_kernel(
    x: &[Vector<f32, Const<4>>],
    weight: &[Vector<f32, Const<4>>],
    out: &mut [Vector<f32, Const<4>>],
    cols: u32,
    eps: f32,
    #[comptime] cache_in_regs: bool,
) {
    let row = CUBE_POS_X as usize;
    let tid = UNIT_POS_X as usize;
    let cols_u = cols as usize;
    let v4_cols = cols_u / 4usize;
    let row_off = row * v4_cols;

    let mut local_ss = 0.0f32;
    let mut cached = Array::<Vector<f32, Const<4>>>::new(METAL_NORM_REG_CACHE_V4);

    if comptime!(cache_in_regs) {
        #[unroll]
        for pass in 0..METAL_NORM_REG_CACHE_V4 {
            let c = tid + pass * METAL_NORM_CUBE_DIM;
            if c < v4_cols {
                let v = x[row_off + c];
                cached[pass] = v;
                local_ss += vec4_sum_sq(v);
            }
        }
    } else {
        let mut c = tid;
        while c < v4_cols {
            local_ss += vec4_sum_sq(x[row_off + c]);
            c += METAL_NORM_CUBE_DIM;
        }
    }

    let total_ss = cube_reduce_sum_8planes(local_ss);
    let inv_rms =
        Vector::<f32, Const<4>>::new(1.0f32 / f32::sqrt(total_ss / f32::cast_from(cols) + eps));

    if comptime!(cache_in_regs) {
        #[unroll]
        for pass in 0..METAL_NORM_REG_CACHE_V4 {
            let c = tid + pass * METAL_NORM_CUBE_DIM;
            if c < v4_cols {
                out[row_off + c] = cached[pass] * inv_rms * weight[c];
            }
        }
    } else {
        let mut c = tid;
        while c < v4_cols {
            out[row_off + c] = x[row_off + c] * inv_rms * weight[c];
            c += METAL_NORM_CUBE_DIM;
        }
    }
}

/// Single-pass 128-bit `float4` Fused Residual Add + RMSNorm for Metal (`CubeDim = 256`).
/// Updates `residual += delta` and writes `normed = rms_norm(residual, weight, eps)` while
/// caching updated `float4` values in registers (`cols <= 8192`) to eliminate the 2nd DRAM read.
#[cube(launch_unchecked)]
pub(crate) fn metal_fused_add_rms_norm_vec4_kernel(
    residual: &mut [Vector<f32, Const<4>>],
    delta: &[Vector<f32, Const<4>>],
    weight: &[Vector<f32, Const<4>>],
    normed: &mut [Vector<f32, Const<4>>],
    cols: u32,
    eps: f32,
    #[comptime] cache_in_regs: bool,
) {
    let row = CUBE_POS_X as usize;
    let tid = UNIT_POS_X as usize;
    let cols_u = cols as usize;
    let v4_cols = cols_u / 4usize;
    let row_off = row * v4_cols;

    let mut local_ss = 0.0f32;
    let mut cached = Array::<Vector<f32, Const<4>>>::new(METAL_NORM_REG_CACHE_V4);

    if comptime!(cache_in_regs) {
        #[unroll]
        for pass in 0..METAL_NORM_REG_CACHE_V4 {
            let c = tid + pass * METAL_NORM_CUBE_DIM;
            if c < v4_cols {
                let u = residual[row_off + c] + delta[row_off + c];
                residual[row_off + c] = u;
                cached[pass] = u;
                local_ss += vec4_sum_sq(u);
            }
        }
    } else {
        let mut c = tid;
        while c < v4_cols {
            let u = residual[row_off + c] + delta[row_off + c];
            residual[row_off + c] = u;
            local_ss += vec4_sum_sq(u);
            c += METAL_NORM_CUBE_DIM;
        }
    }

    let total_ss = cube_reduce_sum_8planes(local_ss);
    let inv_rms =
        Vector::<f32, Const<4>>::new(1.0f32 / f32::sqrt(total_ss / f32::cast_from(cols) + eps));

    if comptime!(cache_in_regs) {
        #[unroll]
        for pass in 0..METAL_NORM_REG_CACHE_V4 {
            let c = tid + pass * METAL_NORM_CUBE_DIM;
            if c < v4_cols {
                normed[row_off + c] = cached[pass] * inv_rms * weight[c];
            }
        }
    } else {
        let mut c = tid;
        while c < v4_cols {
            normed[row_off + c] = residual[row_off + c] * inv_rms * weight[c];
            c += METAL_NORM_CUBE_DIM;
        }
    }
}

/// Single-pass 128-bit `float4` Fused RMSNorm + block-32 `Q8_1` quantization for Metal.
/// Each group of 8 contiguous lanes covers one 32-element `Q8_1` subblock (`8 * float4`),
/// reducing `amax` with 3 simdgroup XOR shuffles and writing packed `i8x4` words directly.
#[cube(launch_unchecked)]
pub(crate) fn metal_rms_norm_q8_1_vec4_kernel(
    x: &[Vector<f32, Const<4>>],
    weight: &[Vector<f32, Const<4>>],
    q8_qs: &mut [u32],
    q8_scales: &mut [f32],
    cols: u32,
    eps: f32,
    #[comptime] cache_in_regs: bool,
) {
    let row = CUBE_POS_X as usize;
    let tid = UNIT_POS_X as usize;
    let cols_u = cols as usize;
    let v4_cols = cols_u / 4usize;
    let blks_per_row = cols_u / 32usize;
    let row_off = row * v4_cols;
    let lane_in_8 = tid & 7usize;

    let mut local_ss = 0.0f32;
    let mut cached = Array::<Vector<f32, Const<4>>>::new(METAL_NORM_REG_CACHE_V4);

    if comptime!(cache_in_regs) {
        #[unroll]
        for pass in 0..METAL_NORM_REG_CACHE_V4 {
            let c = tid + pass * METAL_NORM_CUBE_DIM;
            if c < v4_cols {
                let v = x[row_off + c];
                cached[pass] = v;
                local_ss += vec4_sum_sq(v);
            }
        }
    } else {
        let mut c = tid;
        while c < v4_cols {
            local_ss += vec4_sum_sq(x[row_off + c]);
            c += METAL_NORM_CUBE_DIM;
        }
    }

    let total_ss = cube_reduce_sum_8planes(local_ss);
    let inv_rms =
        Vector::<f32, Const<4>>::new(1.0f32 / f32::sqrt(total_ss / f32::cast_from(cols) + eps));

    if comptime!(cache_in_regs) {
        #[unroll]
        for pass in 0..METAL_NORM_REG_CACHE_V4 {
            let c = tid + pass * METAL_NORM_CUBE_DIM;
            if c < v4_cols {
                let nv = cached[pass] * inv_rms * weight[c];
                let e0 = nv.extract(0usize);
                let e1 = nv.extract(1usize);
                let e2 = nv.extract(2usize);
                let e3 = nv.extract(3usize);
                let mut amax = f32::max(
                    f32::max(f32::abs(e0), f32::abs(e1)),
                    f32::max(f32::abs(e2), f32::abs(e3)),
                );
                amax = f32::max(amax, plane_shuffle_xor(amax, 1u32));
                amax = f32::max(amax, plane_shuffle_xor(amax, 2u32));
                amax = f32::max(amax, plane_shuffle_xor(amax, 4u32));
                let d = amax / 127.0f32;
                let inv_d = select(amax > 0.0f32, 127.0f32 / amax, 0.0f32);
                let q0 = u32::reinterpret(i32::cast_from(f32::clamp(
                    f32::round(e0 * inv_d),
                    -127.0f32,
                    127.0f32,
                ))) & 0xFFu32;
                let q1 = u32::reinterpret(i32::cast_from(f32::clamp(
                    f32::round(e1 * inv_d),
                    -127.0f32,
                    127.0f32,
                ))) & 0xFFu32;
                let q2 = u32::reinterpret(i32::cast_from(f32::clamp(
                    f32::round(e2 * inv_d),
                    -127.0f32,
                    127.0f32,
                ))) & 0xFFu32;
                let q3 = u32::reinterpret(i32::cast_from(f32::clamp(
                    f32::round(e3 * inv_d),
                    -127.0f32,
                    127.0f32,
                ))) & 0xFFu32;
                let blk = row * blks_per_row + (c / 8usize);
                if lane_in_8 == 0usize {
                    q8_scales[blk] = d;
                }
                q8_qs[row_off + c] = q0 | (q1 << 8u32) | (q2 << 16u32) | (q3 << 24u32);
            }
        }
    } else {
        let mut c = tid;
        while c < v4_cols {
            let nv = x[row_off + c] * inv_rms * weight[c];
            let e0 = nv.extract(0usize);
            let e1 = nv.extract(1usize);
            let e2 = nv.extract(2usize);
            let e3 = nv.extract(3usize);
            let mut amax = f32::max(
                f32::max(f32::abs(e0), f32::abs(e1)),
                f32::max(f32::abs(e2), f32::abs(e3)),
            );
            amax = f32::max(amax, plane_shuffle_xor(amax, 1u32));
            amax = f32::max(amax, plane_shuffle_xor(amax, 2u32));
            amax = f32::max(amax, plane_shuffle_xor(amax, 4u32));
            let d = amax / 127.0f32;
            let inv_d = select(amax > 0.0f32, 127.0f32 / amax, 0.0f32);
            let q0 = u32::reinterpret(i32::cast_from(f32::clamp(
                f32::round(e0 * inv_d),
                -127.0f32,
                127.0f32,
            ))) & 0xFFu32;
            let q1 = u32::reinterpret(i32::cast_from(f32::clamp(
                f32::round(e1 * inv_d),
                -127.0f32,
                127.0f32,
            ))) & 0xFFu32;
            let q2 = u32::reinterpret(i32::cast_from(f32::clamp(
                f32::round(e2 * inv_d),
                -127.0f32,
                127.0f32,
            ))) & 0xFFu32;
            let q3 = u32::reinterpret(i32::cast_from(f32::clamp(
                f32::round(e3 * inv_d),
                -127.0f32,
                127.0f32,
            ))) & 0xFFu32;
            let blk = row * blks_per_row + (c / 8usize);
            if lane_in_8 == 0usize {
                q8_scales[blk] = d;
            }
            q8_qs[row_off + c] = q0 | (q1 << 8u32) | (q2 << 16u32) | (q3 << 24u32);
            c += METAL_NORM_CUBE_DIM;
        }
    }
}

/// Dispatch single-pass `float4` RMSNorm on Apple Silicon `metal-native`.
pub fn metal_rms_norm_vec4(
    dev: &Device,
    x: &GpuBuffer,
    weight: &GpuBuffer,
    out: &GpuBuffer,
    rows: usize,
    cols: usize,
    eps: f32,
) -> bool {
    if dev.profile.backend_name != "metal-native"
        || dev.profile.plane_dim != 32
        || rows == 0
        || !cols.is_multiple_of(4)
        || !x.len.is_multiple_of(4)
        || !weight.len.is_multiple_of(4)
        || !out.len.is_multiple_of(4)
    {
        return false;
    }
    let cache_in_regs = cols <= METAL_NORM_CUBE_DIM * METAL_NORM_REG_CACHE_V4 * 4;
    unsafe {
        metal_rms_norm_vec4_kernel::launch_unchecked(
            &dev.client,
            CubeCount::Static(rows as u32, 1, 1),
            CubeDim::new_1d(METAL_NORM_CUBE_DIM as u32),
            x.as_vec4_arg(),
            weight.as_vec4_arg(),
            out.as_vec4_arg(),
            cols as u32,
            eps,
            cache_in_regs,
        );
    }
    dev.record_launch();
    true
}

/// Dispatch single-pass `float4` Fused Residual Add + RMSNorm on Apple Silicon `metal-native`.
#[allow(clippy::too_many_arguments)]
pub fn metal_fused_add_rms_norm_vec4(
    dev: &Device,
    residual: &GpuBuffer,
    delta: &GpuBuffer,
    weight: &GpuBuffer,
    normed: &GpuBuffer,
    rows: usize,
    cols: usize,
    eps: f32,
) -> bool {
    if dev.profile.backend_name != "metal-native"
        || dev.profile.plane_dim != 32
        || rows == 0
        || !cols.is_multiple_of(4)
        || !residual.len.is_multiple_of(4)
        || !delta.len.is_multiple_of(4)
        || !weight.len.is_multiple_of(4)
        || !normed.len.is_multiple_of(4)
    {
        return false;
    }
    let cache_in_regs = cols <= METAL_NORM_CUBE_DIM * METAL_NORM_REG_CACHE_V4 * 4;
    unsafe {
        metal_fused_add_rms_norm_vec4_kernel::launch_unchecked(
            &dev.client,
            CubeCount::Static(rows as u32, 1, 1),
            CubeDim::new_1d(METAL_NORM_CUBE_DIM as u32),
            residual.as_vec4_arg(),
            delta.as_vec4_arg(),
            weight.as_vec4_arg(),
            normed.as_vec4_arg(),
            cols as u32,
            eps,
            cache_in_regs,
        );
    }
    dev.record_launch();
    true
}

/// Dispatch single-pass `float4` Fused RMSNorm + `Q8_1` quantization on Apple Silicon `metal-native`.
#[allow(clippy::too_many_arguments)]
pub fn metal_rms_norm_q8_1_vec4(
    dev: &Device,
    x: &GpuBuffer,
    weight: &GpuBuffer,
    q8_qs: &GpuBuffer,
    q8_scales: &GpuBuffer,
    rows: usize,
    cols: usize,
    eps: f32,
) -> bool {
    if dev.profile.backend_name != "metal-native"
        || dev.profile.plane_dim != 32
        || rows == 0
        || !cols.is_multiple_of(32)
        || !x.len.is_multiple_of(4)
        || !weight.len.is_multiple_of(4)
    {
        return false;
    }
    let cache_in_regs = cols <= METAL_NORM_CUBE_DIM * METAL_NORM_REG_CACHE_V4 * 4;
    unsafe {
        metal_rms_norm_q8_1_vec4_kernel::launch_unchecked(
            &dev.client,
            CubeCount::Static(rows as u32, 1, 1),
            CubeDim::new_1d(METAL_NORM_CUBE_DIM as u32),
            x.as_vec4_arg(),
            weight.as_vec4_arg(),
            q8_qs.as_arg(),
            q8_scales.as_arg(),
            cols as u32,
            eps,
            cache_in_regs,
        );
    }
    dev.record_launch();
    true
}
