#[allow(unused_imports)]
use super::bf16::*;
#[allow(unused_imports)]
use super::formats_gemv::*;
#[allow(unused_imports)]
use super::kv_q4h::*;
#[allow(unused_imports)]
use super::uma_gemm::*;
#[allow(unused_imports)]
use super::uprog24_gemm::*;
#[allow(unused_imports)]
use super::uprog24_gemv::*;

use crate::backend::{GpuBuffer, UmaDevice};

#[allow(unused_imports)]
use super::*;

// ============================================================================
// Online GPU Block-32 FWHT (Zero-Barrier Plane-Shuffle + Portable Shared)
// ============================================================================

/// Zero-barrier register-only block-32 FWHT butterfly using `plane_shuffle_xor`.
/// Requires `PLANE_DIM >= 32`.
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

/// Zero-barrier register-only block-32 FWHT using `plane_shuffle_xor`.
/// Requires `PLANE_DIM >= 32` and `cols % 32 == 0`.
#[cube(launch_unchecked)]
pub(super) fn fwht_block32_shuffle_kernel(
    x: &[f32],
    out: &mut [f32],
    cols: u32,
    total_blocks: u32,
) {
    let tid = UNIT_POS_X as usize;
    let blk_in_cube = tid / 32usize;
    let lane32 = (tid % 32usize) as u32;
    let blk = (CUBE_POS_X as usize) * (CUBE_DIM_X as usize / 32usize) + blk_in_cube;
    let _ = cols;

    if blk < (total_blocks as usize) {
        let idx = blk * 32usize + (lane32 as usize);
        let mut v = x[idx];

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

        out[idx] = v * 0.176_776_7_f32;
    }
}

/// Shared-memory block-32 FWHT (256 threads = 8 blocks/cube).
#[cube(launch_unchecked)]
pub(super) fn fwht_block32_shared_kernel(x: &[f32], out: &mut [f32], total_blocks: u32) {
    let tid = UNIT_POS_X as usize;
    let blk_in_cube = tid / 32usize;
    let lane32 = tid % 32usize;
    let blk = (CUBE_POS_X as usize) * 8usize + blk_in_cube;

    let mut sh = Shared::<[f32]>::new_slice(256usize);
    if blk < (total_blocks as usize) {
        sh[tid] = x[blk * 32usize + lane32];
    }
    sync_cube();

    let base = blk_in_cube * 32usize;
    // Stage 1 (stride 1)
    let p1 = lane32 ^ 1usize;
    let v1 = select(
        (lane32 & 1usize) != 0usize,
        sh[base + p1] - sh[tid],
        sh[tid] + sh[base + p1],
    );
    sync_cube();
    sh[tid] = v1;
    sync_cube();

    // Stage 2 (stride 2)
    let p2 = lane32 ^ 2usize;
    let v2 = select(
        (lane32 & 2usize) != 0usize,
        sh[base + p2] - sh[tid],
        sh[tid] + sh[base + p2],
    );
    sync_cube();
    sh[tid] = v2;
    sync_cube();

    // Stage 3 (stride 4)
    let p4 = lane32 ^ 4usize;
    let v4 = select(
        (lane32 & 4usize) != 0usize,
        sh[base + p4] - sh[tid],
        sh[tid] + sh[base + p4],
    );
    sync_cube();
    sh[tid] = v4;
    sync_cube();

    // Stage 4 (stride 8)
    let p8 = lane32 ^ 8usize;
    let v8 = select(
        (lane32 & 8usize) != 0usize,
        sh[base + p8] - sh[tid],
        sh[tid] + sh[base + p8],
    );
    sync_cube();
    sh[tid] = v8;
    sync_cube();

    // Stage 5 (stride 16)
    let p16 = lane32 ^ 16usize;
    let v16 = select(
        (lane32 & 16usize) != 0usize,
        sh[base + p16] - sh[tid],
        sh[tid] + sh[base + p16],
    );
    if blk < (total_blocks as usize) {
        out[blk * 32usize + lane32] = v16 * 0.176_776_7_f32;
    }
}

pub fn fwht_block32_shuffle(dev: &UmaDevice, x: &GpuBuffer, out: &GpuBuffer, n_elems: usize) {
    let total_blocks = (n_elems / 32) as u32;
    let cube_dim = 256u32;
    let cubes_x = total_blocks.div_ceil(8).max(1);
    unsafe {
        fwht_block32_shuffle_kernel::launch_unchecked(
            &dev.client,
            CubeCount::Static(cubes_x, 1, 1),
            CubeDim::new_1d(cube_dim),
            x.as_arg(),
            out.as_arg(),
            n_elems as u32,
            total_blocks,
        );
    }
    dev.record_launch();
}

/// Hybrid 1-barrier block-32 FWHT for variable-subgroup GPUs (`plane_size_min >= 16`).
/// Uses zero-barrier `plane_shuffle_xor` for strides `1, 2, 4, 8` and one `sync_cube()` + shared exchange for stride `16`.
#[cube(launch_unchecked)]
pub(super) fn fwht_block32_hybrid16_kernel(x: &[f32], out: &mut [f32], total_blocks: u32) {
    let tid = UNIT_POS_X as usize;
    let blk_in_cube = tid / 32usize;
    let lane32 = (tid % 32usize) as u32;
    let blk = (CUBE_POS_X as usize) * 8usize + blk_in_cube;

    let mut sh = Shared::<[f32]>::new_slice(256usize);
    let mut v = if blk < (total_blocks as usize) {
        x[blk * 32usize + (lane32 as usize)]
    } else {
        0.0f32
    };

    let p1 = plane_shuffle_xor(v, 1u32);
    v = select((lane32 & 1u32) != 0u32, p1 - v, v + p1);
    let p2 = plane_shuffle_xor(v, 2u32);
    v = select((lane32 & 2u32) != 0u32, p2 - v, v + p2);
    let p4 = plane_shuffle_xor(v, 4u32);
    v = select((lane32 & 4u32) != 0u32, p4 - v, v + p4);
    let p8 = plane_shuffle_xor(v, 8u32);
    v = select((lane32 & 8u32) != 0u32, p8 - v, v + p8);

    sh[tid] = v;
    sync_cube();

    let partner = blk_in_cube * 32usize + ((lane32 as usize) ^ 16usize);
    let p16 = sh[partner];
    let v16 = select((lane32 & 16u32) != 0u32, p16 - v, v + p16);
    if blk < (total_blocks as usize) {
        out[blk * 32usize + (lane32 as usize)] = v16 * 0.176_776_7_f32;
    }
}

pub fn fwht_block32_hybrid16(dev: &UmaDevice, x: &GpuBuffer, out: &GpuBuffer, n_elems: usize) {
    let total_blocks = (n_elems / 32) as u32;
    let cubes_x = total_blocks.div_ceil(8).max(1);
    unsafe {
        fwht_block32_hybrid16_kernel::launch_unchecked(
            &dev.client,
            CubeCount::Static(cubes_x, 1, 1),
            CubeDim::new_1d(256),
            x.as_arg(),
            out.as_arg(),
            total_blocks,
        );
    }
    dev.record_launch();
}

/// Fused 2-barrier block-32 FWHT + `Q8_1` quantization for GPUs with `plane_size_min >= 16`.
#[cube(launch_unchecked)]
pub(super) fn fwht_block32_hybrid16_q8_1_kernel(
    x: &[f32],
    q8_qs: &mut [u32],
    q8_scales: &mut [f32],
    total_blocks: u32,
) {
    let tid = UNIT_POS_X as usize;
    let blk_in_cube = tid / 32usize;
    let lane32 = (tid % 32usize) as u32;
    let blk = (CUBE_POS_X as usize) * 8usize + blk_in_cube;

    let mut sh = Shared::<[f32]>::new_slice(256usize);
    let mut sh_amax = Shared::<[f32]>::new_slice(16usize);
    let mut v = if blk < (total_blocks as usize) {
        x[blk * 32usize + (lane32 as usize)]
    } else {
        0.0f32
    };

    let p1 = plane_shuffle_xor(v, 1u32);
    v = select((lane32 & 1u32) != 0u32, p1 - v, v + p1);
    let p2 = plane_shuffle_xor(v, 2u32);
    v = select((lane32 & 2u32) != 0u32, p2 - v, v + p2);
    let p4 = plane_shuffle_xor(v, 4u32);
    v = select((lane32 & 4u32) != 0u32, p4 - v, v + p4);
    let p8 = plane_shuffle_xor(v, 8u32);
    v = select((lane32 & 8u32) != 0u32, p8 - v, v + p8);

    sh[tid] = v;
    sync_cube();

    let partner = blk_in_cube * 32usize + ((lane32 as usize) ^ 16usize);
    let p16 = sh[partner];
    let v_rot = select((lane32 & 16u32) != 0u32, p16 - v, v + p16) * 0.176_776_7_f32;

    let mut amax = f32::abs(v_rot);
    amax = f32::max(amax, plane_shuffle_xor(amax, 1u32));
    amax = f32::max(amax, plane_shuffle_xor(amax, 2u32));
    amax = f32::max(amax, plane_shuffle_xor(amax, 4u32));
    amax = f32::max(amax, plane_shuffle_xor(amax, 8u32));
    if (tid % 16usize) == 0usize {
        sh_amax[tid / 16usize] = amax;
    }
    sync_cube();
    amax = f32::max(
        sh_amax[blk_in_cube * 2usize],
        sh_amax[blk_in_cube * 2usize + 1usize],
    );

    let d = amax / 127.0f32;
    let inv_d = select(amax > 0.0f32, 127.0f32 / amax, 0.0f32);
    let q = i32::cast_from(f32::clamp(f32::round(v_rot * inv_d), -127.0f32, 127.0f32));
    let b0 = u32::reinterpret(q) & 0xFFu32;
    let b1 = plane_shuffle_xor(b0, 1u32);
    let pair = b0 | (b1 << 8u32);
    let pair_hi = plane_shuffle_xor(pair, 2u32);
    if blk < (total_blocks as usize) {
        if lane32 == 0u32 {
            q8_scales[blk] = d;
        }
        if (lane32 % 4u32) == 0u32 {
            q8_qs[blk * 8usize + (lane32 as usize) / 4usize] = pair | (pair_hi << 16u32);
        }
    }
}

/// Zero-barrier register-only block-32 FWHT + `Q8_1_BlockSum` quantization (`plane_size_min >= 32`).
/// Emits `q8_qs`, `q8_scales`, and `q8_sums` (exact `sum(q_x)` per 32-elem block) in one pass.
#[cube(launch_unchecked)]
pub(super) fn fwht_block32_shuffle_q8_1_blocksum_kernel(
    x: &[f32],
    q8_qs: &mut [u32],
    q8_scales: &mut [f32],
    q8_sums: &mut [i32],
    total_blocks: u32,
) {
    let tid = UNIT_POS_X as usize;
    let blk_in_cube = tid / 32usize;
    let lane32 = (tid % 32usize) as u32;
    let blk = (CUBE_POS_X as usize) * (CUBE_DIM_X as usize / 32usize) + blk_in_cube;

    let mut v = if blk < (total_blocks as usize) {
        x[blk * 32usize + (lane32 as usize)]
    } else {
        0.0f32
    };
    let p1 = plane_shuffle_xor(v, 1u32);
    v = select((lane32 & 1u32) != 0u32, p1 - v, v + p1);
    let p2 = plane_shuffle_xor(v, 2u32);
    v = select((lane32 & 2u32) != 0u32, p2 - v, v + p2);
    let p4 = plane_shuffle_xor(v, 4u32);
    v = select((lane32 & 4u32) != 0u32, p4 - v, v + p4);
    let p8 = plane_shuffle_xor(v, 8u32);
    v = select((lane32 & 8u32) != 0u32, p8 - v, v + p8);
    let p16 = plane_shuffle_xor(v, 16u32);
    let v_rot = select((lane32 & 16u32) != 0u32, p16 - v, v + p16) * 0.176_776_7_f32;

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
    if blk < (total_blocks as usize) {
        if lane32 == 0u32 {
            q8_scales[blk] = d;
            q8_sums[blk] = q_sum;
        }
        if (lane32 % 4u32) == 0u32 {
            q8_qs[blk * 8usize + (lane32 as usize) / 4usize] = pair | (pair_hi << 16u32);
        }
    }
}

/// Hybrid 2-barrier block-32 FWHT + `Q8_1_BlockSum` quantization (`plane_size_min >= 16`).
#[cube(launch_unchecked)]
pub(super) fn fwht_block32_hybrid16_q8_1_blocksum_kernel(
    x: &[f32],
    q8_qs: &mut [u32],
    q8_scales: &mut [f32],
    q8_sums: &mut [i32],
    total_blocks: u32,
) {
    let tid = UNIT_POS_X as usize;
    let blk_in_cube = tid / 32usize;
    let lane32 = (tid % 32usize) as u32;
    let blk = (CUBE_POS_X as usize) * 8usize + blk_in_cube;

    let mut sh = Shared::<[f32]>::new_slice(256usize);
    let mut sh_amax = Shared::<[f32]>::new_slice(16usize);
    let mut sh_sum = Shared::<[i32]>::new_slice(16usize);
    let mut v = if blk < (total_blocks as usize) {
        x[blk * 32usize + (lane32 as usize)]
    } else {
        0.0f32
    };

    let p1 = plane_shuffle_xor(v, 1u32);
    v = select((lane32 & 1u32) != 0u32, p1 - v, v + p1);
    let p2 = plane_shuffle_xor(v, 2u32);
    v = select((lane32 & 2u32) != 0u32, p2 - v, v + p2);
    let p4 = plane_shuffle_xor(v, 4u32);
    v = select((lane32 & 4u32) != 0u32, p4 - v, v + p4);
    let p8 = plane_shuffle_xor(v, 8u32);
    v = select((lane32 & 8u32) != 0u32, p8 - v, v + p8);

    sh[tid] = v;
    sync_cube();

    let partner = blk_in_cube * 32usize + ((lane32 as usize) ^ 16usize);
    let p16 = sh[partner];
    let v_rot = select((lane32 & 16u32) != 0u32, p16 - v, v + p16) * 0.176_776_7_f32;

    let mut amax = f32::abs(v_rot);
    amax = f32::max(amax, plane_shuffle_xor(amax, 1u32));
    amax = f32::max(amax, plane_shuffle_xor(amax, 2u32));
    amax = f32::max(amax, plane_shuffle_xor(amax, 4u32));
    amax = f32::max(amax, plane_shuffle_xor(amax, 8u32));
    if (tid % 16usize) == 0usize {
        sh_amax[tid / 16usize] = amax;
    }
    sync_cube();
    amax = f32::max(
        sh_amax[blk_in_cube * 2usize],
        sh_amax[blk_in_cube * 2usize + 1usize],
    );

    let d = amax / 127.0f32;
    let inv_d = select(amax > 0.0f32, 127.0f32 / amax, 0.0f32);
    let q = i32::cast_from(f32::clamp(f32::round(v_rot * inv_d), -127.0f32, 127.0f32));

    let mut q_sum16 = q;
    q_sum16 += plane_shuffle_xor(q_sum16, 1u32);
    q_sum16 += plane_shuffle_xor(q_sum16, 2u32);
    q_sum16 += plane_shuffle_xor(q_sum16, 4u32);
    q_sum16 += plane_shuffle_xor(q_sum16, 8u32);
    if (tid % 16usize) == 0usize {
        sh_sum[tid / 16usize] = q_sum16;
    }
    sync_cube();

    let b0 = u32::reinterpret(q) & 0xFFu32;
    let b1 = plane_shuffle_xor(b0, 1u32);
    let pair = b0 | (b1 << 8u32);
    let pair_hi = plane_shuffle_xor(pair, 2u32);
    if blk < (total_blocks as usize) {
        if lane32 == 0u32 {
            q8_scales[blk] = d;
            q8_sums[blk] = sh_sum[blk_in_cube * 2usize] + sh_sum[blk_in_cube * 2usize + 1usize];
        }
        if (lane32 % 4u32) == 0u32 {
            q8_qs[blk * 8usize + (lane32 as usize) / 4usize] = pair | (pair_hi << 16u32);
        }
    }
}

/// CPU-portable `Q8_1_BlockSum` quantizer from already-rotated `x_rot` (fallback for `plane_size_min < 16`).
#[cube(launch_unchecked)]
pub(super) fn q8_1_blocksum_fallback_kernel(
    x_rot: &[f32],
    q8_qs: &mut [u32],
    q8_scales: &mut [f32],
    q8_sums: &mut [i32],
    total_blocks: u32,
) {
    let blk = ABSOLUTE_POS as usize;
    if blk < (total_blocks as usize) {
        let base = blk * 32usize;
        let mut amax = 0.0f32;
        for i in 0..32usize {
            amax = f32::max(amax, f32::abs(x_rot[base + i]));
        }
        let d = amax / 127.0f32;
        let inv_d = select(amax > 0.0f32, 127.0f32 / amax, 0.0f32);
        let mut q_sum = 0i32;
        for w in 0..8usize {
            let mut packed = 0u32;
            for j in 0..4usize {
                let q = i32::cast_from(f32::clamp(
                    f32::round(x_rot[base + w * 4usize + j] * inv_d),
                    -127.0f32,
                    127.0f32,
                ));
                q_sum += q;
                packed |= (u32::reinterpret(q) & 0xFFu32) << ((j * 8usize) as u32);
            }
            q8_qs[blk * 8usize + w] = packed;
        }
        q8_scales[blk] = d;
        q8_sums[blk] = q_sum;
    }
}

pub fn fwht_block32_shared(dev: &UmaDevice, x: &GpuBuffer, out: &GpuBuffer, n_elems: usize) {
    let total_blocks = (n_elems / 32) as u32;
    let cubes_x = total_blocks.div_ceil(8).max(1);
    unsafe {
        fwht_block32_shared_kernel::launch_unchecked(
            &dev.client,
            CubeCount::Static(cubes_x, 1, 1),
            CubeDim::new_1d(256),
            x.as_arg(),
            out.as_arg(),
            total_blocks,
        );
    }
    dev.record_launch();
}

// ============================================================================
// FWHT Dispatch, BF16, Prefill GEMMs & Row-Quad Kernels
// ============================================================================

/// Apply block-32 FWHT across `n_elems` (`n_elems % 32 == 0`), using zero-barrier shuffle on fixed wave32/64,
/// 1-barrier hybrid shuffle on `plane_size_min >= 16` (e.g. Intel variable subgroup 16..32), or shared fallback.
pub fn fwht_rows_block32(dev: &UmaDevice, x: &GpuBuffer, out: &GpuBuffer, n_elems: usize) {
    if n_elems == 0 {
        return;
    }
    if dev.plane_size_min >= 32 {
        fwht_block32_shuffle(dev, x, out, n_elems);
    } else if dev.plane_size_min >= 16 {
        fwht_block32_hybrid16(dev, x, out, n_elems);
    } else {
        fwht_block32_shared(dev, x, out, n_elems);
    }
}

/// Fused block-32 FWHT + `Q8_1` quantization (`x [n_elems] -> q8_qs, q8_scales`).
pub fn fwht_rows_block32_q8_1(
    dev: &UmaDevice,
    x: &GpuBuffer,
    q8_qs: &GpuBuffer,
    q8_scales: &GpuBuffer,
    n_elems: usize,
) {
    if n_elems == 0 {
        return;
    }
    let total_blocks = (n_elems / 32) as u32;
    if dev.plane_size_min >= 16 {
        let cubes_x = total_blocks.div_ceil(8).max(1);
        unsafe {
            fwht_block32_hybrid16_q8_1_kernel::launch_unchecked(
                &dev.client,
                CubeCount::Static(cubes_x, 1, 1),
                CubeDim::new_1d(256),
                x.as_arg(),
                q8_qs.as_arg(),
                q8_scales.as_arg(),
                total_blocks,
            );
        }
        dev.record_launch();
    } else {
        let tmp = dev.empty_f32(n_elems);
        fwht_block32_shared(dev, x, &tmp, n_elems);
        crate::gemv::quantize_f32_to_q8_1(dev, &tmp, q8_qs, q8_scales, 1, n_elems);
    }
}

/// Fused block-32 FWHT + `Q8_1_BlockSum` quantization (`x -> q8_qs, q8_scales, q8_sums`).
pub fn fwht_rows_block32_q8_1_blocksum(
    dev: &UmaDevice,
    x: &GpuBuffer,
    q8_qs: &GpuBuffer,
    q8_scales: &GpuBuffer,
    q8_sums: &GpuBuffer,
    n_elems: usize,
) {
    if n_elems == 0 {
        return;
    }
    let total_blocks = (n_elems / 32) as u32;
    if dev.plane_size_min >= 32 {
        let cubes_x = total_blocks.div_ceil(8).max(1);
        unsafe {
            fwht_block32_shuffle_q8_1_blocksum_kernel::launch_unchecked(
                &dev.client,
                CubeCount::Static(cubes_x, 1, 1),
                CubeDim::new_1d(256),
                x.as_arg(),
                q8_qs.as_arg(),
                q8_scales.as_arg(),
                q8_sums.as_arg(),
                total_blocks,
            );
        }
        dev.record_launch();
    } else if dev.plane_size_min >= 16 {
        let cubes_x = total_blocks.div_ceil(8).max(1);
        unsafe {
            fwht_block32_hybrid16_q8_1_blocksum_kernel::launch_unchecked(
                &dev.client,
                CubeCount::Static(cubes_x, 1, 1),
                CubeDim::new_1d(256),
                x.as_arg(),
                q8_qs.as_arg(),
                q8_scales.as_arg(),
                q8_sums.as_arg(),
                total_blocks,
            );
        }
        dev.record_launch();
    } else {
        let tmp = dev.empty_f32(n_elems);
        fwht_block32_shared(dev, x, &tmp, n_elems);
        let cubes_x = total_blocks.div_ceil(256).max(1);
        unsafe {
            q8_1_blocksum_fallback_kernel::launch_unchecked(
                &dev.client,
                CubeCount::Static(cubes_x, 1, 1),
                CubeDim::new_1d(256),
                tmp.as_arg(),
                q8_qs.as_arg(),
                q8_scales.as_arg(),
                q8_sums.as_arg(),
                total_blocks,
            );
        }
        dev.record_launch();
    }
}
