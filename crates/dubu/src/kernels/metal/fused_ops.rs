//! Single-pass `float4` (`Vector<f32, Const<4>>`) fused Metal decode micro-ops:
//! - `metal_rms_norm_vec4`: single-read 128-bit RMSNorm (`cols <= 8192` cached in registers)
//! - `metal_fused_add_rms_norm_vec4`: single-read 128-bit Residual Add + RMSNorm
//! - `metal_rms_norm_q8_1_vec4`: single-read 128-bit RMSNorm + block-32 `Q8_1` quantization

use cubecl::prelude::*;

use crate::kernels::backend::{Device, GpuBuffer};
use crate::kernels::rope::RopeConfig;

#[cfg(test)]
pub(crate) static TEST_BYPASS_METAL_FUSED_OPS: std::sync::atomic::AtomicBool =
    std::sync::atomic::AtomicBool::new(false);

const METAL_NORM_CUBE_DIM: usize = 256;
const METAL_NORM_MAX_PLANES: usize = 8;
const METAL_NORM_REG_CACHE_V4: usize = 8; // 8 * 256 * 4 = 8192 floats
const METAL_ROPE_CUBE_DIM: usize = 128; // 4 Wave32 simdgroups = 4 heads per threadgroup (0 B shmem)
const METAL_ARGMAX_BLOCK_DIM: usize = 256;
const METAL_ARGMAX_MAX_CUBES: usize = 256;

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

#[cube]
#[inline]
fn fwht32_vec4_8lanes(v: Vector<f32, Const<4>>, lane_in_8: u32) -> Vector<f32, Const<4>> {
    // Width 1 & 2 butterflies strictly in registers (0 shuffles).
    let e0 = v.extract(0usize);
    let e1 = v.extract(1usize);
    let e2 = v.extract(2usize);
    let e3 = v.extract(3usize);
    let a0 = e0 + e1;
    let a1 = e0 - e1;
    let a2 = e2 + e3;
    let a3 = e2 - e3;
    let mut w0 = a0 + a2;
    let mut w1 = a1 + a3;
    let mut w2 = a0 - a2;
    let mut w3 = a1 - a3;

    // Width 4, 8, 16 butterflies across the 8 contiguous lanes holding this 32-elem block.
    let p1_0 = plane_shuffle_xor(w0, 1u32);
    let p1_1 = plane_shuffle_xor(w1, 1u32);
    let p1_2 = plane_shuffle_xor(w2, 1u32);
    let p1_3 = plane_shuffle_xor(w3, 1u32);
    let b1 = (lane_in_8 & 1u32) != 0u32;
    w0 = select(b1, p1_0 - w0, w0 + p1_0);
    w1 = select(b1, p1_1 - w1, w1 + p1_1);
    w2 = select(b1, p1_2 - w2, w2 + p1_2);
    w3 = select(b1, p1_3 - w3, w3 + p1_3);

    let p2_0 = plane_shuffle_xor(w0, 2u32);
    let p2_1 = plane_shuffle_xor(w1, 2u32);
    let p2_2 = plane_shuffle_xor(w2, 2u32);
    let p2_3 = plane_shuffle_xor(w3, 2u32);
    let b2 = (lane_in_8 & 2u32) != 0u32;
    w0 = select(b2, p2_0 - w0, w0 + p2_0);
    w1 = select(b2, p2_1 - w1, w1 + p2_1);
    w2 = select(b2, p2_2 - w2, w2 + p2_2);
    w3 = select(b2, p2_3 - w3, w3 + p2_3);

    let p4_0 = plane_shuffle_xor(w0, 4u32);
    let p4_1 = plane_shuffle_xor(w1, 4u32);
    let p4_2 = plane_shuffle_xor(w2, 4u32);
    let p4_3 = plane_shuffle_xor(w3, 4u32);
    let b4 = (lane_in_8 & 4u32) != 0u32;
    w0 = select(b4, p4_0 - w0, w0 + p4_0);
    w1 = select(b4, p4_1 - w1, w1 + p4_1);
    w2 = select(b4, p4_2 - w2, w2 + p4_2);
    w3 = select(b4, p4_3 - w3, w3 + p4_3);

    let mut out = Vector::<f32, Const<4>>::empty();
    out.insert(0usize, w0 * 0.176_776_7f32);
    out.insert(1usize, w1 * 0.176_776_7f32);
    out.insert(2usize, w2 * 0.176_776_7f32);
    out.insert(3usize, w3 * 0.176_776_7f32);
    out
}

/// Single-pass 128-bit `float4` Fused (optional Residual Add) + RMSNorm + block-32 FWHT for Metal.
/// Caches updated `float4` values in registers (`cols <= 8192`) to eliminate the 2nd DRAM read
/// and executes width-1/2 FWHT butterflies in registers with only 3 simdgroup XOR shuffles.
#[cube(launch_unchecked)]
#[allow(clippy::too_many_arguments)]
pub(crate) fn metal_fused_add_rms_norm_fwht_vec4_kernel(
    residual: &mut [Vector<f32, Const<4>>],
    delta: &[Vector<f32, Const<4>>],
    weight: &[Vector<f32, Const<4>>],
    normed: &mut [Vector<f32, Const<4>>],
    normed_fwht: &mut [Vector<f32, Const<4>>],
    cols: u32,
    eps: f32,
    #[comptime] do_add: bool,
    #[comptime] cache_in_regs: bool,
) {
    let row = CUBE_POS_X as usize;
    let tid = UNIT_POS_X as usize;
    let cols_u = cols as usize;
    let v4_cols = cols_u / 4usize;
    let row_off = row * v4_cols;
    let lane_in_8 = (tid & 7usize) as u32;

    let mut local_ss = 0.0f32;
    let mut cached = Array::<Vector<f32, Const<4>>>::new(METAL_NORM_REG_CACHE_V4);

    if comptime!(cache_in_regs) {
        #[unroll]
        for pass in 0..METAL_NORM_REG_CACHE_V4 {
            let c = tid + pass * METAL_NORM_CUBE_DIM;
            if c < v4_cols {
                let u = if comptime!(do_add) {
                    let s = residual[row_off + c] + delta[row_off + c];
                    residual[row_off + c] = s;
                    s
                } else {
                    residual[row_off + c]
                };
                cached[pass] = u;
                local_ss += vec4_sum_sq(u);
            }
        }
    } else {
        let mut c = tid;
        while c < v4_cols {
            let u = if comptime!(do_add) {
                let s = residual[row_off + c] + delta[row_off + c];
                residual[row_off + c] = s;
                s
            } else {
                residual[row_off + c]
            };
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
                let nv = cached[pass] * inv_rms * weight[c];
                normed[row_off + c] = nv;
                normed_fwht[row_off + c] = fwht32_vec4_8lanes(nv, lane_in_8);
            }
        }
    } else {
        let mut c = tid;
        while c < v4_cols {
            let nv = residual[row_off + c] * inv_rms * weight[c];
            normed[row_off + c] = nv;
            normed_fwht[row_off + c] = fwht32_vec4_8lanes(nv, lane_in_8);
            c += METAL_NORM_CUBE_DIM;
        }
    }
}

/// Dispatch single-pass 128-bit `float4` Fused (optional Residual Add) + RMSNorm + block-32 FWHT
/// on Apple Silicon `metal-native`.
#[allow(clippy::too_many_arguments)]
pub fn metal_fused_add_rms_norm_fwht_vec4(
    dev: &Device,
    residual: &GpuBuffer,
    delta: &GpuBuffer,
    weight: &GpuBuffer,
    normed: &GpuBuffer,
    normed_fwht: &GpuBuffer,
    rows: usize,
    cols: usize,
    eps: f32,
    do_add: bool,
) -> bool {
    #[cfg(test)]
    if TEST_BYPASS_METAL_FUSED_OPS.load(std::sync::atomic::Ordering::Relaxed) {
        return false;
    }
    if dev.profile.backend_name != "metal-native"
        || dev.profile.plane_dim != 32
        || rows == 0
        || !cols.is_multiple_of(32)
        || !residual.len.is_multiple_of(4)
        || !delta.len.is_multiple_of(4)
        || !weight.len.is_multiple_of(4)
        || !normed.len.is_multiple_of(4)
        || !normed_fwht.len.is_multiple_of(4)
    {
        return false;
    }
    let cache_in_regs = cols <= METAL_NORM_CUBE_DIM * METAL_NORM_REG_CACHE_V4 * 4;
    unsafe {
        metal_fused_add_rms_norm_fwht_vec4_kernel::launch_unchecked(
            &dev.client,
            CubeCount::Static(rows as u32, 1, 1),
            CubeDim::new_1d(METAL_NORM_CUBE_DIM as u32),
            residual.as_vec4_arg(),
            delta.as_vec4_arg(),
            weight.as_vec4_arg(),
            normed.as_vec4_arg(),
            normed_fwht.as_vec4_arg(),
            cols as u32,
            eps,
            do_add,
            cache_in_regs,
        );
    }
    dev.record_launch();
    true
}

/// Zero-shared-memory (`0 B`), barrier-free Wave32 register-only Fused QK-RMSNorm + RoPE in-place
/// for Apple Silicon (`head_dim in {64, 128, 256, 512}`, `rope_offset == 0`, `rot_dim % 2 == 0`).
///
/// Packs 4 `(batch, head)` slices per `128t` threadgroup (`1` Wave32 simdgroup per head),
/// performs RMSNorm reduction with a single `plane_sum` (0 `sync_cube()` barriers), computes
/// `(cos, sin)` once per rotated pair (`2x` fewer trig calls), and writes rotated outputs back.
#[cube(launch_unchecked)]
#[allow(clippy::too_many_arguments)]
pub(crate) fn metal_rms_norm_rope_inplace_kernel(
    buf: &mut [f32],
    norm_w: &[f32],
    custom_freqs: &[f32],
    positions: &[u32],
    pos_start: u32,
    total_heads: u32,
    n_heads: u32,
    head_dim: u32,
    rot_dim: u32,
    theta: f32,
    rms_eps: f32,
    #[comptime] pairs_per_lane: usize,
    #[comptime] neox: bool,
    #[comptime] inverse: bool,
    #[comptime] has_custom_freqs: bool,
    #[comptime] batched_seqs: bool,
) {
    let n_planes = (CUBE_DIM_X / PLANE_DIM) as usize;
    let bh = (CUBE_POS_X as usize) * n_planes + (PLANE_POS as usize);
    let lane = UNIT_POS_PLANE as usize;
    let hd = head_dim as usize;
    let rdim = rot_dim as usize;
    let half_r = rdim / 2usize;

    if bh < (total_heads as usize) {
        let nh = n_heads as usize;
        let b = bh / nh;
        let base = bh * hd;
        let pos = if comptime!(batched_seqs) {
            positions[b]
        } else {
            pos_start + (b as u32)
        };

        let mut v_lo = Array::<f32>::new(pairs_per_lane);
        let mut v_hi = Array::<f32>::new(pairs_per_lane);
        let mut local_ss = 0.0f32;

        #[unroll]
        for k in 0..pairs_per_lane {
            let p = lane + k * 32usize;
            let (i0, i1) = if comptime!(neox) {
                if p < half_r {
                    (p, p + half_r)
                } else {
                    let rem = rdim + (p - half_r) * 2usize;
                    (rem, rem + 1usize)
                }
            } else {
                (p * 2usize, p * 2usize + 1usize)
            };
            let a = buf[base + i0];
            let b_val = buf[base + i1];
            v_lo[k] = a;
            v_hi[k] = b_val;
            local_ss = fma(a, a, fma(b_val, b_val, local_ss));
        }

        let total_ss = plane_sum(local_ss);
        let inv_rms = 1.0f32 / f32::sqrt(total_ss / f32::cast_from(head_dim) + rms_eps);

        #[unroll]
        for k in 0..pairs_per_lane {
            let p = lane + k * 32usize;
            let (i0, i1) = if comptime!(neox) {
                if p < half_r {
                    (p, p + half_r)
                } else {
                    let rem = rdim + (p - half_r) * 2usize;
                    (rem, rem + 1usize)
                }
            } else {
                (p * 2usize, p * 2usize + 1usize)
            };
            let a = v_lo[k] * inv_rms * norm_w[i0];
            let b_val = v_hi[k] * inv_rms * norm_w[i1];
            if p < half_r {
                let base_freq = f32::powf(
                    theta,
                    -2.0f32 * f32::cast_from(p as u32) / f32::cast_from(rot_dim),
                );
                let inv_freq = if comptime!(has_custom_freqs) {
                    let ff = custom_freqs[p];
                    select(ff > 1.0e20_f32, 0.0f32, base_freq / ff)
                } else {
                    base_freq
                };
                let angle = f32::cast_from(pos) * inv_freq;
                let cos_a = f32::cos(angle);
                let raw_sin = f32::sin(angle);
                let sin_a = if comptime!(inverse) {
                    -raw_sin
                } else {
                    raw_sin
                };
                buf[base + i0] = fma(a, cos_a, -b_val * sin_a);
                buf[base + i1] = fma(b_val, cos_a, a * sin_a);
            } else {
                buf[base + i0] = a;
                buf[base + i1] = b_val;
            }
        }
    }
}

/// Dispatch zero-shmem Wave32 Fused QK-RMSNorm + RoPE in-place on Apple Silicon `metal-native`.
#[allow(clippy::too_many_arguments)]
pub fn metal_rms_norm_rope_inplace(
    dev: &Device,
    buf: &GpuBuffer,
    norm_w: &GpuBuffer,
    positions: Option<&GpuBuffer>,
    pos_start: usize,
    batch: usize,
    n_heads: usize,
    head_dim: usize,
    rms_eps: f32,
    cfg: RopeConfig<'_>,
) -> bool {
    #[cfg(test)]
    if TEST_BYPASS_METAL_FUSED_OPS.load(std::sync::atomic::Ordering::Relaxed) {
        return false;
    }
    if dev.profile.backend_name != "metal-native"
        || dev.profile.plane_dim != 32
        || batch == 0
        || n_heads == 0
        || !matches!(head_dim, 64 | 128 | 256 | 512)
        || cfg.rope_offset != 0
        || cfg.rot_dim > head_dim
        || !cfg.rot_dim.is_multiple_of(2)
    {
        return false;
    }
    let pairs_per_lane = head_dim / 64;
    let total_heads = batch * n_heads;
    let planes_per_cube = METAL_ROPE_CUBE_DIM / 32;
    let cubes = total_heads.div_ceil(planes_per_cube).max(1) as u32;
    let has_custom = cfg.custom_freqs.is_some();
    let freqs = cfg.custom_freqs.unwrap_or(norm_w);
    let batched_seqs = positions.is_some();
    let pos_buf = positions.unwrap_or(norm_w);
    unsafe {
        metal_rms_norm_rope_inplace_kernel::launch_unchecked(
            &dev.client,
            CubeCount::Static(cubes, 1, 1),
            CubeDim::new_1d(METAL_ROPE_CUBE_DIM as u32),
            buf.as_arg(),
            norm_w.as_arg(),
            freqs.as_arg(),
            pos_buf.as_arg(),
            pos_start as u32,
            total_heads as u32,
            n_heads as u32,
            head_dim as u32,
            cfg.rot_dim as u32,
            cfg.theta,
            rms_eps,
            pairs_per_lane,
            cfg.neox,
            cfg.inverse,
            has_custom,
            batched_seqs,
        );
    }
    dev.record_launch();
    true
}

#[cube]
#[inline]
fn plane_argmax_f32(mut val: f32, mut idx: u32) -> (f32, u32) {
    #[unroll]
    for s in 0..5usize {
        let mask = 16u32 >> (s as u32);
        let pv = plane_shuffle_xor(val, mask);
        let pi = plane_shuffle_xor(idx, mask);
        let take = pv > val || (pv == val && pi < idx);
        val = select(take, pv, val);
        idx = select(take, pi, idx);
    }
    (val, idx)
}

/// 128-bit `float4` coalesced Stage-1 GPU argmax for Apple Silicon Metal (Wave32 shuffle reduction,
/// 1 `sync_cube()` barrier across 8 simdgroups instead of 8 shared-memory tree barriers).
#[cube(launch_unchecked)]
pub(crate) fn metal_argmax_f32_vec4_stage1_kernel(
    logits: &[Vector<f32, Const<4>>],
    stage1_vals: &mut [f32],
    stage1_idxs: &mut [u32],
    v4_len: u32,
    num_cubes: u32,
) {
    let tid = UNIT_POS_X as usize;
    let cid = CUBE_POS_X as usize;
    let b = CUBE_POS_Y as usize;
    let cdim = CUBE_DIM_X as usize;
    let n_cubes = num_cubes as usize;
    let v4_u = v4_len as usize;
    let row_off = b * v4_u;
    let grid_stride = n_cubes * cdim;

    let mut best_val = f32::new(-1.0e30);
    let mut best_i = 0u32;
    let mut i = cid * cdim + tid;
    while i < v4_u {
        let v = logits[row_off + i];
        let base_idx = (i * 4usize) as u32;
        #[unroll]
        for lane4 in 0..4usize {
            let x = v.extract(lane4);
            let idx = base_idx + (lane4 as u32);
            let better = x > best_val || (x == best_val && idx < best_i);
            best_val = select(better, x, best_val);
            best_i = select(better, idx, best_i);
        }
        i += grid_stride;
    }

    let (pv, pi) = plane_argmax_f32(best_val, best_i);
    let mut sh_v = Shared::<[f32]>::new_slice(METAL_NORM_MAX_PLANES);
    let mut sh_i = Shared::<[u32]>::new_slice(METAL_NORM_MAX_PLANES);
    if UNIT_POS_PLANE == 0u32 {
        sh_v[PLANE_POS as usize] = pv;
        sh_i[PLANE_POS as usize] = pi;
    }
    sync_cube();

    if tid == 0usize {
        let n_planes = cdim / (PLANE_DIM as usize);
        let mut mv = sh_v[0usize];
        let mut mi = sh_i[0usize];
        for p in 1..n_planes {
            let cv = sh_v[p];
            let ci = sh_i[p];
            let better = cv > mv || (cv == mv && ci < mi);
            mv = select(better, cv, mv);
            mi = select(better, ci, mi);
        }
        let out_off = b * n_cubes + cid;
        stage1_vals[out_off] = mv;
        stage1_idxs[out_off] = mi;
    }
}

/// Stage-2 Wave32 shuffle argmax (0 shared memory, 0 `sync_cube()` barriers for `num_cubes <= 256`).
#[cube(launch_unchecked)]
pub(crate) fn metal_argmax_f32_stage2_kernel(
    stage1_vals: &[f32],
    stage1_idxs: &[u32],
    out_idx: &mut [u32],
    num_cubes: u32,
    #[comptime] write_val_idx_pair: bool,
) {
    let lane = UNIT_POS_PLANE as usize;
    let b = CUBE_POS_X as usize;
    let n_cubes = num_cubes as usize;
    let row_off = b * n_cubes;

    let mut best_val = f32::new(-1.0e30);
    let mut best_i = 0u32;
    let mut i = lane;
    while i < n_cubes {
        let v = stage1_vals[row_off + i];
        let idx = stage1_idxs[row_off + i];
        let better = v > best_val || (v == best_val && idx < best_i);
        best_val = select(better, v, best_val);
        best_i = select(better, idx, best_i);
        i += 32usize;
    }

    let (mv, mi) = plane_argmax_f32(best_val, best_i);
    if UNIT_POS_PLANE == 0u32 {
        if comptime!(write_val_idx_pair) {
            out_idx[b * 2usize] = u32::reinterpret(mv);
            out_idx[b * 2usize + 1usize] = mi;
        } else {
            out_idx[b] = mi;
        }
    }
}

/// Dispatch 128-bit `float4` Wave32 two-stage GPU argmax on Apple Silicon `metal-native`.
#[allow(clippy::too_many_arguments)]
pub fn metal_argmax_f32_vec4(
    dev: &Device,
    logits: &GpuBuffer,
    stage1_vals: &GpuBuffer,
    stage1_idxs: &GpuBuffer,
    out_buf: &GpuBuffer,
    batch: usize,
    len: usize,
    write_val_idx_pair: bool,
) -> bool {
    #[cfg(test)]
    if TEST_BYPASS_METAL_FUSED_OPS.load(std::sync::atomic::Ordering::Relaxed) {
        return false;
    }
    if dev.profile.backend_name != "metal-native"
        || dev.profile.plane_dim != 32
        || batch == 0
        || len < 1024
        || !len.is_multiple_of(4)
        || !logits.len.is_multiple_of(4)
    {
        return false;
    }
    let max_cubes = (stage1_vals.len / batch)
        .min(stage1_idxs.len / batch)
        .min(METAL_ARGMAX_MAX_CUBES);
    if max_cubes == 0 {
        return false;
    }
    let v4_len = len / 4;
    let num_cubes = v4_len
        .div_ceil(METAL_ARGMAX_BLOCK_DIM * 2)
        .clamp(1, max_cubes) as u32;
    unsafe {
        metal_argmax_f32_vec4_stage1_kernel::launch_unchecked(
            &dev.client,
            CubeCount::Static(num_cubes, batch as u32, 1),
            CubeDim::new_1d(METAL_ARGMAX_BLOCK_DIM as u32),
            logits.as_vec4_arg(),
            stage1_vals.as_arg(),
            stage1_idxs.as_arg(),
            v4_len as u32,
            num_cubes,
        );
        metal_argmax_f32_stage2_kernel::launch_unchecked(
            &dev.client,
            CubeCount::Static(batch as u32, 1, 1),
            CubeDim::new_1d(32u32),
            stage1_vals.as_arg(),
            stage1_idxs.as_arg(),
            out_buf.as_arg(),
            num_cubes,
            write_val_idx_pair,
        );
    }
    dev.record_launch();
    dev.record_launch();
    true
}
