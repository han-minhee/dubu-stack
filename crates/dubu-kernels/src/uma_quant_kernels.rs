use cubecl::prelude::cmma::{self, MatrixIdent, MatrixLayout};
use cubecl::prelude::*;
use half::f16;

use crate::backend::{GpuBuffer, UmaDevice};

const MAX_VERIFY_BATCH: usize = 4;

// ============================================================================
// Branchless Bit-Manipulation & Scale Decode Helpers
// ============================================================================

/// Decode lower 16-bit BF16 from `word[15:0]` to `f32` (1 shift + 1 bitcast).
#[cube]
pub fn unpack_bf16_lo(word: u32) -> f32 {
    f32::reinterpret((word & 0xFFFFu32) << 16u32)
}

/// Decode upper 16-bit BF16 from `word[31:16]` to `f32` (1 mask + 1 bitcast).
#[cube]
pub fn unpack_bf16_hi(word: u32) -> f32 {
    f32::reinterpret(word & 0xFFFF_0000u32)
}

/// Decode UE5M3 8-bit unsigned float scale (`bias 17, 0 -> 0.0`) branchlessly.
#[cube]
pub fn unpack_ue5m3(byte: u32) -> f32 {
    let b = byte & 0xFFu32;
    let bits = (((b >> 3u32) + 110u32) << 23u32) | ((b & 7u32) << 20u32);
    select(b == 0u32, 0.0f32, f32::reinterpret(bits))
}

/// Encode non-negative `f32` scale into **UE5M3** byte (`0..=255`).
#[cube]
pub fn pack_ue5m3(val: f32) -> u32 {
    let v = f32::max(val, 0.0f32);
    let min_val = f32::reinterpret(111u32 << 23u32);
    let max_val = f32::reinterpret((141u32 << 23u32) | (7u32 << 20u32));
    if v < min_val * 0.5f32 {
        0u32
    } else if v <= min_val {
        0x08u32
    } else if v >= max_val {
        0xFFu32
    } else {
        let bits = u32::reinterpret(v);
        let exp_f32 = (bits >> 23u32) & 0xFFu32;
        let mant_f32 = bits & 0x007F_FFFFu32;
        let mut e = exp_f32 - 110u32;
        let rem = mant_f32 & ((1u32 << 20u32) - 1u32);
        let half_ulp = 1u32 << 19u32;
        let lsb = (mant_f32 >> 20u32) & 1u32;
        let round_up = select(
            (rem > half_ulp) || ((rem == half_ulp) && (lsb == 1u32)),
            1u32,
            0u32,
        );
        let mut m = (mant_f32 >> 20u32) + round_up;
        if m >= 8u32 {
            m = 0u32;
            e += 1u32;
        }
        if e > 31u32 {
            0xFFu32
        } else {
            (e << 3u32) | (m & 7u32)
        }
    }
}

/// IEEE-754 magic-constant `u4 -> f32` conversion (`8388608.0 + nib - 8388608.0`).
#[cube]
pub fn u4_to_f32_magic(nib: u32) -> f32 {
    f32::reinterpret(0x4B00_0000u32 | (nib & 0x0Fu32)) - 8388608.0f32
}

/// Accumulate 4 packed 4-bit U_PROG24 weights (`hh`/`ll` bit-planes) times 4 floats via branchless `u4_to_f32_magic` + `fma`.
#[cube]
pub(crate) fn uprog24_dot4(
    hh: u32,
    ll: u32,
    xf0: f32,
    xf1: f32,
    xf2: f32,
    xf3: f32,
    acc: f32,
) -> f32 {
    let q0 = u4_to_f32_magic(((hh & 3u32) << 2u32) | (ll & 3u32));
    let q1 = u4_to_f32_magic((((hh >> 2u32) & 3u32) << 2u32) | ((ll >> 2u32) & 3u32));
    let q2 = u4_to_f32_magic((((hh >> 4u32) & 3u32) << 2u32) | ((ll >> 4u32) & 3u32));
    let q3 = u4_to_f32_magic((((hh >> 6u32) & 3u32) << 2u32) | ((ll >> 6u32) & 3u32));
    fma(q3, xf3, fma(q2, xf2, fma(q1, xf1, fma(q0, xf0, acc))))
}

/// Zero-multiply SWAR helper: spread 4 × 1-bit flags in `v[3:0]` into 4 bytes `[b0, b1, b2, b3]`.
#[cube]
pub(crate) fn spread_1bit_x4(v: u32) -> u32 {
    (v & 0x01u32) | ((v & 0x02u32) << 7u32) | ((v & 0x04u32) << 14u32) | ((v & 0x08u32) << 21u32)
}

/// Zero-multiply SWAR helper: spread 4 × 2-bit codes in `v[7:0]` into 4 bytes `[b0, b1, b2, b3]`.
#[cube]
pub(crate) fn spread_2bit_x4(v: u32) -> u32 {
    let a = (v & 0x03u32) | ((v & 0x0Cu32) << 6u32);
    let b = ((v & 0x30u32) << 12u32) | ((v & 0xC0u32) << 18u32);
    a | b
}

/// Zero-multiply SWAR helper: spread 4 × 4-bit nibbles in `v[15:0]` into 4 bytes `[b0, b1, b2, b3]`.
#[cube]
pub(crate) fn spread_4bit_x4(v: u32) -> u32 {
    let a = (v & 0x000Fu32) | ((v & 0x00F0u32) << 4u32);
    let b = ((v & 0x0F00u32) << 8u32) | ((v & 0xF000u32) << 12u32);
    a | b
}

/// Unpack 4 packed 4-bit `U_PROG24` weights (`hh`/`ll` low bytes) into 4 positive signed `i8`
/// lanes `[0..=15]` in one `i32` word for native `dp4a` with zero `v_mul_lo_u32`.
#[cube]
pub(crate) fn uprog24_u8x4(hh: u32, ll: u32) -> i32 {
    i32::reinterpret((spread_2bit_x4(hh) << 2u32) | spread_2bit_x4(ll))
}

/// Unpack 4 packed 2-bit `U_PROG24` hi-plane weights (`hh` low byte) into 4 positive signed `i8`
/// lanes `{0, 4, 8, 12}` in one `i32` word for native `dp4a` with zero `v_mul_lo_u32`.
#[cube]
pub(crate) fn uprog24_draft_u8x4(hh: u32) -> i32 {
    i32::reinterpret(spread_2bit_x4(hh) << 2u32)
}

/// Branchless IEEE-754 bitwise E2M1 FP4 decode (zero SMEM, zero nested selects).
/// For all non-zero `m = nib & 7` (`1..7`), IEEE-754 exponent is `(126 + (m >> 1)) << 23`
/// and mantissa bit 22 is `1` for `m in {3, 5, 7}` (`0` for `m == 1`).
#[cube]
pub fn decode_e2m1_arith(nib: u32) -> f32 {
    let m = nib & 7u32;
    let mant = select(m == 1u32, 0u32, (m & 1u32) << 22u32);
    let bits = ((nib & 8u32) << 28u32) | ((126u32 + (m >> 1u32)) << 23u32) | mant;
    select(m == 0u32, 0.0f32, f32::reinterpret(bits))
}

pub(crate) fn rq_grid(dev: &UmaDevice, row_quads: usize) -> (u32, u32, u32) {
    let cube_dim = dev.cube_dim_1d(256);
    let plane_dim = dev.profile.plane_dim.max(1);
    let planes_per_cube = (cube_dim / plane_dim).max(1);
    let total_cubes = (row_quads as u32).div_ceil(planes_per_cube).max(1);
    let cubes_y = total_cubes.div_ceil(65535).max(1);
    let cubes_x = total_cubes.div_ceil(cubes_y).min(65535).max(1);
    (cube_dim, cubes_x, cubes_y)
}

/// Wave32 Row-Pair dispatch geometry (`CubeDim=64`, 2 waves/WG = 1 row-quad/WG on Wave32) for
/// high-occupancy `dp4a` kernels reading `as_vec2_arg()` (`2` rows per wave).
pub(crate) fn rp_dp4a_grid(dev: &UmaDevice, row_pairs: usize) -> (u32, u32, u32) {
    let plane_dim = dev.profile.plane_dim.max(1);
    let cube_dim = dev.cube_dim_1d(64u32.max(plane_dim));
    let planes_per_cube = (cube_dim / plane_dim).max(1);
    let total_cubes = (row_pairs as u32).div_ceil(planes_per_cube).max(1);
    let cubes_y = total_cubes.div_ceil(65535).max(1);
    let cubes_x = total_cubes.div_ceil(cubes_y).min(65535).max(1);
    (cube_dim, cubes_x, cubes_y)
}

// ============================================================================
// Online GPU Block-32 FWHT (Zero-Barrier Plane-Shuffle + Portable Shared)
// ============================================================================

/// Zero-barrier register-only block-32 FWHT using `plane_shuffle_xor`.
/// Requires `PLANE_DIM >= 32` and `cols % 32 == 0`.
#[cube(launch_unchecked)]
fn fwht_block32_shuffle_kernel(x: &[f32], out: &mut [f32], cols: u32, total_blocks: u32) {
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
fn fwht_block32_shared_kernel(x: &[f32], out: &mut [f32], total_blocks: u32) {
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
fn fwht_block32_hybrid16_kernel(x: &[f32], out: &mut [f32], total_blocks: u32) {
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
fn fwht_block32_hybrid16_q8_1_kernel(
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
fn fwht_block32_shuffle_q8_1_blocksum_kernel(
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
fn fwht_block32_hybrid16_q8_1_blocksum_kernel(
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
fn q8_1_blocksum_fallback_kernel(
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
// Hack 1: UQ4_BF Row-Quad GEMV (Scalar u32 + Magic-Constant + Factored Dot)
//         AND Vec4 128-Bit Load Variant
// ============================================================================

#[cube(launch_unchecked)]
fn gemv_uq4_bf_rowquad_kernel(
    qs: &[u32],
    scales_mins: &[u32],
    x: &[f32],
    out: &mut [f32],
    rows: u32,
    cols: u32,
    cubes_x: u32,
) {
    let n_planes = CUBE_DIM_X / PLANE_DIM;
    let rq = ((CUBE_POS_Y * cubes_x + CUBE_POS_X) * n_planes + PLANE_POS) as usize;
    let row0 = rq * 4usize;
    let lane = UNIT_POS_PLANE as usize;
    let stride = PLANE_DIM as usize;
    let cols_u = cols as usize;
    let rows_u = rows as usize;
    let blocks_per_row = cols_u / 64usize;
    let words_per_row = blocks_per_row * 8usize;

    let mut acc0 = 0.0f32;
    let mut acc1 = 0.0f32;
    let mut acc2 = 0.0f32;
    let mut acc3 = 0.0f32;

    if row0 < rows_u {
        let rq_q0 = row0 * words_per_row;
        let rq_q1 = (row0 + 1usize) * words_per_row;
        let rq_q2 = (row0 + 2usize) * words_per_row;
        let rq_q3 = (row0 + 3usize) * words_per_row;

        let rs0 = row0 * blocks_per_row;
        let rs1 = (row0 + 1usize) * blocks_per_row;
        let rs2 = (row0 + 2usize) * blocks_per_row;
        let rs3 = (row0 + 3usize) * blocks_per_row;

        let mut w_idx = lane;
        while w_idx < words_per_row {
            let b_idx = w_idx / 8usize;
            let local_w = w_idx % 8usize;
            let k_base = b_idx * 64usize + local_w * 4usize;

            let x0 = x[k_base];
            let x1 = x[k_base + 1usize];
            let x2 = x[k_base + 2usize];
            let x3 = x[k_base + 3usize];
            let x4 = x[k_base + 32usize];
            let x5 = x[k_base + 33usize];
            let x6 = x[k_base + 34usize];
            let x7 = x[k_base + 35usize];
            let sum_x = x0 + x1 + x2 + x3 + x4 + x5 + x6 + x7;

            let sm0 = scales_mins[rs0 + b_idx];
            let sm1 = scales_mins[rs1 + b_idx];
            let sm2 = scales_mins[rs2 + b_idx];
            let sm3 = scales_mins[rs3 + b_idx];

            let q0 = qs[rq_q0 + w_idx];
            let q1 = qs[rq_q1 + w_idx];
            let q2 = qs[rq_q2 + w_idx];
            let q3 = qs[rq_q3 + w_idx];

            // Factored dot product with IEEE-754 magic u4->f32 conversion:
            // acc += scale * sum(q_i * x_i) - neg_min * sum(x_i)
            let dq0 = u4_to_f32_magic(q0 & 0x0Fu32) * x0
                + u4_to_f32_magic((q0 >> 4u32) & 0x0Fu32) * x4
                + u4_to_f32_magic((q0 >> 8u32) & 0x0Fu32) * x1
                + u4_to_f32_magic((q0 >> 12u32) & 0x0Fu32) * x5
                + u4_to_f32_magic((q0 >> 16u32) & 0x0Fu32) * x2
                + u4_to_f32_magic((q0 >> 20u32) & 0x0Fu32) * x6
                + u4_to_f32_magic((q0 >> 24u32) & 0x0Fu32) * x3
                + u4_to_f32_magic(q0 >> 28u32) * x7;
            acc0 += unpack_bf16_lo(sm0) * dq0 - unpack_bf16_hi(sm0) * sum_x;

            let dq1 = u4_to_f32_magic(q1 & 0x0Fu32) * x0
                + u4_to_f32_magic((q1 >> 4u32) & 0x0Fu32) * x4
                + u4_to_f32_magic((q1 >> 8u32) & 0x0Fu32) * x1
                + u4_to_f32_magic((q1 >> 12u32) & 0x0Fu32) * x5
                + u4_to_f32_magic((q1 >> 16u32) & 0x0Fu32) * x2
                + u4_to_f32_magic((q1 >> 20u32) & 0x0Fu32) * x6
                + u4_to_f32_magic((q1 >> 24u32) & 0x0Fu32) * x3
                + u4_to_f32_magic(q1 >> 28u32) * x7;
            acc1 += unpack_bf16_lo(sm1) * dq1 - unpack_bf16_hi(sm1) * sum_x;

            let dq2 = u4_to_f32_magic(q2 & 0x0Fu32) * x0
                + u4_to_f32_magic((q2 >> 4u32) & 0x0Fu32) * x4
                + u4_to_f32_magic((q2 >> 8u32) & 0x0Fu32) * x1
                + u4_to_f32_magic((q2 >> 12u32) & 0x0Fu32) * x5
                + u4_to_f32_magic((q2 >> 16u32) & 0x0Fu32) * x2
                + u4_to_f32_magic((q2 >> 20u32) & 0x0Fu32) * x6
                + u4_to_f32_magic((q2 >> 24u32) & 0x0Fu32) * x3
                + u4_to_f32_magic(q2 >> 28u32) * x7;
            acc2 += unpack_bf16_lo(sm2) * dq2 - unpack_bf16_hi(sm2) * sum_x;

            let dq3 = u4_to_f32_magic(q3 & 0x0Fu32) * x0
                + u4_to_f32_magic((q3 >> 4u32) & 0x0Fu32) * x4
                + u4_to_f32_magic((q3 >> 8u32) & 0x0Fu32) * x1
                + u4_to_f32_magic((q3 >> 12u32) & 0x0Fu32) * x5
                + u4_to_f32_magic((q3 >> 16u32) & 0x0Fu32) * x2
                + u4_to_f32_magic((q3 >> 20u32) & 0x0Fu32) * x6
                + u4_to_f32_magic((q3 >> 24u32) & 0x0Fu32) * x3
                + u4_to_f32_magic(q3 >> 28u32) * x7;
            acc3 += unpack_bf16_lo(sm3) * dq3 - unpack_bf16_hi(sm3) * sum_x;

            w_idx += stride;
        }
    }

    let s0 = plane_sum(acc0);
    let s1 = plane_sum(acc1);
    let s2 = plane_sum(acc2);
    let s3 = plane_sum(acc3);
    if UNIT_POS_PLANE == 0u32 {
        if row0 < rows_u {
            out[row0] = s0;
        }
        if row0 + 1usize < rows_u {
            out[row0 + 1usize] = s1;
        }
        if row0 + 2usize < rows_u {
            out[row0 + 2usize] = s2;
        }
        if row0 + 3usize < rows_u {
            out[row0 + 3usize] = s3;
        }
    }
}

/// 128-bit `Vector<u32, Const<4>>` load variant of `UQ4_BF` Row-Quad GEMV.
#[cube(launch_unchecked)]
fn gemv_uq4_bf_vec4_kernel(
    qs: &[Vector<u32, Const<4>>],
    scales_mins: &[u32],
    x: &[f32],
    out: &mut [f32],
    rows: u32,
    cols: u32,
    cubes_x: u32,
) {
    let n_planes = CUBE_DIM_X / PLANE_DIM;
    let rq = ((CUBE_POS_Y * cubes_x + CUBE_POS_X) * n_planes + PLANE_POS) as usize;
    let row0 = rq * 4usize;
    let lane = UNIT_POS_PLANE as usize;
    let stride = PLANE_DIM as usize;
    let cols_u = cols as usize;
    let rows_u = rows as usize;
    let blocks_per_row = cols_u / 64usize;
    let vecs_per_row = blocks_per_row * 2usize; // 2 vec4s per 64-weight block

    let mut acc0 = 0.0f32;
    let mut acc1 = 0.0f32;
    let mut acc2 = 0.0f32;
    let mut acc3 = 0.0f32;

    if row0 < rows_u {
        let rq_v0 = row0 * vecs_per_row;
        let rq_v1 = (row0 + 1usize) * vecs_per_row;
        let rq_v2 = (row0 + 2usize) * vecs_per_row;
        let rq_v3 = (row0 + 3usize) * vecs_per_row;

        let rs0 = row0 * blocks_per_row;
        let rs1 = (row0 + 1usize) * blocks_per_row;
        let rs2 = (row0 + 2usize) * blocks_per_row;
        let rs3 = (row0 + 3usize) * blocks_per_row;

        let mut v_idx = lane;
        while v_idx < vecs_per_row {
            let b_idx = v_idx / 2usize;
            let half_blk = v_idx % 2usize;

            let qv0 = qs[rq_v0 + v_idx];
            let qv1 = qs[rq_v1 + v_idx];
            let qv2 = qs[rq_v2 + v_idx];
            let qv3 = qs[rq_v3 + v_idx];

            let sm0 = scales_mins[rs0 + b_idx];
            let sm1 = scales_mins[rs1 + b_idx];
            let sm2 = scales_mins[rs2 + b_idx];
            let sm3 = scales_mins[rs3 + b_idx];

            let mut dq0 = 0.0f32;
            let mut dq1 = 0.0f32;
            let mut dq2 = 0.0f32;
            let mut dq3 = 0.0f32;
            let mut sum_x = 0.0f32;

            #[unroll]
            for wi in 0..4usize {
                let k_base = b_idx * 64usize + (half_blk * 4usize + wi) * 4usize;
                let x0 = x[k_base];
                let x1 = x[k_base + 1usize];
                let x2 = x[k_base + 2usize];
                let x3 = x[k_base + 3usize];
                let x4 = x[k_base + 32usize];
                let x5 = x[k_base + 33usize];
                let x6 = x[k_base + 34usize];
                let x7 = x[k_base + 35usize];
                sum_x += x0 + x1 + x2 + x3 + x4 + x5 + x6 + x7;

                let w0 = qv0.extract(wi);
                let w1 = qv1.extract(wi);
                let w2 = qv2.extract(wi);
                let w3 = qv3.extract(wi);

                dq0 += u4_to_f32_magic(w0 & 0x0Fu32) * x0
                    + u4_to_f32_magic((w0 >> 4u32) & 0x0Fu32) * x4
                    + u4_to_f32_magic((w0 >> 8u32) & 0x0Fu32) * x1
                    + u4_to_f32_magic((w0 >> 12u32) & 0x0Fu32) * x5
                    + u4_to_f32_magic((w0 >> 16u32) & 0x0Fu32) * x2
                    + u4_to_f32_magic((w0 >> 20u32) & 0x0Fu32) * x6
                    + u4_to_f32_magic((w0 >> 24u32) & 0x0Fu32) * x3
                    + u4_to_f32_magic(w0 >> 28u32) * x7;

                dq1 += u4_to_f32_magic(w1 & 0x0Fu32) * x0
                    + u4_to_f32_magic((w1 >> 4u32) & 0x0Fu32) * x4
                    + u4_to_f32_magic((w1 >> 8u32) & 0x0Fu32) * x1
                    + u4_to_f32_magic((w1 >> 12u32) & 0x0Fu32) * x5
                    + u4_to_f32_magic((w1 >> 16u32) & 0x0Fu32) * x2
                    + u4_to_f32_magic((w1 >> 20u32) & 0x0Fu32) * x6
                    + u4_to_f32_magic((w1 >> 24u32) & 0x0Fu32) * x3
                    + u4_to_f32_magic(w1 >> 28u32) * x7;

                dq2 += u4_to_f32_magic(w2 & 0x0Fu32) * x0
                    + u4_to_f32_magic((w2 >> 4u32) & 0x0Fu32) * x4
                    + u4_to_f32_magic((w2 >> 8u32) & 0x0Fu32) * x1
                    + u4_to_f32_magic((w2 >> 12u32) & 0x0Fu32) * x5
                    + u4_to_f32_magic((w2 >> 16u32) & 0x0Fu32) * x2
                    + u4_to_f32_magic((w2 >> 20u32) & 0x0Fu32) * x6
                    + u4_to_f32_magic((w2 >> 24u32) & 0x0Fu32) * x3
                    + u4_to_f32_magic(w2 >> 28u32) * x7;

                dq3 += u4_to_f32_magic(w3 & 0x0Fu32) * x0
                    + u4_to_f32_magic((w3 >> 4u32) & 0x0Fu32) * x4
                    + u4_to_f32_magic((w3 >> 8u32) & 0x0Fu32) * x1
                    + u4_to_f32_magic((w3 >> 12u32) & 0x0Fu32) * x5
                    + u4_to_f32_magic((w3 >> 16u32) & 0x0Fu32) * x2
                    + u4_to_f32_magic((w3 >> 20u32) & 0x0Fu32) * x6
                    + u4_to_f32_magic((w3 >> 24u32) & 0x0Fu32) * x3
                    + u4_to_f32_magic(w3 >> 28u32) * x7;
            }

            acc0 += unpack_bf16_lo(sm0) * dq0 - unpack_bf16_hi(sm0) * sum_x;
            acc1 += unpack_bf16_lo(sm1) * dq1 - unpack_bf16_hi(sm1) * sum_x;
            acc2 += unpack_bf16_lo(sm2) * dq2 - unpack_bf16_hi(sm2) * sum_x;
            acc3 += unpack_bf16_lo(sm3) * dq3 - unpack_bf16_hi(sm3) * sum_x;

            v_idx += stride;
        }
    }

    let s0 = plane_sum(acc0);
    let s1 = plane_sum(acc1);
    let s2 = plane_sum(acc2);
    let s3 = plane_sum(acc3);
    if UNIT_POS_PLANE == 0u32 {
        if row0 < rows_u {
            out[row0] = s0;
        }
        if row0 + 1usize < rows_u {
            out[row0 + 1usize] = s1;
        }
        if row0 + 2usize < rows_u {
            out[row0 + 2usize] = s2;
        }
        if row0 + 3usize < rows_u {
            out[row0 + 3usize] = s3;
        }
    }
}

pub fn gemv_uq4_bf_rowquad(
    dev: &UmaDevice,
    qs: &GpuBuffer,
    scales_mins: &GpuBuffer,
    x: &GpuBuffer,
    out: &GpuBuffer,
    rows: usize,
    cols: usize,
) {
    let row_quads = rows.div_ceil(4);
    let (cube_dim, cubes_x, cubes_y) = rq_grid(dev, row_quads);
    unsafe {
        gemv_uq4_bf_rowquad_kernel::launch_unchecked(
            &dev.client,
            CubeCount::Static(cubes_x, cubes_y, 1),
            CubeDim::new_1d(cube_dim),
            qs.as_arg(),
            scales_mins.as_arg(),
            x.as_arg(),
            out.as_arg(),
            rows as u32,
            cols as u32,
            cubes_x,
        );
    }
    dev.record_launch();
}

pub fn gemv_uq4_bf_vec4(
    dev: &UmaDevice,
    qs: &GpuBuffer,
    scales_mins: &GpuBuffer,
    x: &GpuBuffer,
    out: &GpuBuffer,
    rows: usize,
    cols: usize,
) {
    let row_quads = rows.div_ceil(4);
    let (cube_dim, cubes_x, cubes_y) = rq_grid(dev, row_quads);
    unsafe {
        gemv_uq4_bf_vec4_kernel::launch_unchecked(
            &dev.client,
            CubeCount::Static(cubes_x, cubes_y, 1),
            CubeDim::new_1d(cube_dim),
            qs.as_vec4_arg(),
            scales_mins.as_arg(),
            x.as_arg(),
            out.as_arg(),
            rows as u32,
            cols as u32,
            cubes_x,
        );
    }
    dev.record_launch();
}

// ============================================================================
// Hack 2: UMx4H Row-Quad GEMV (128-bit Vector4 Loads + 1 Scale Load for 4 Rows)
//         Variant A: SMEM E2M1 LUT | Variant B: Branchless Register Arithmetic
// ============================================================================

#[cube(launch_unchecked)]
fn gemv_umx4_h_rowquad_kernel(
    qs: &[Vector<u32, Const<4>>],
    scales: &[u32],
    x_rot: &[f32],
    out: &mut [f32],
    rows: u32,
    cols: u32,
    cubes_x: u32,
    #[comptime] use_arith: bool,
) {
    let tid = UNIT_POS_X as usize;
    let mut sh_lut = Shared::<[f32]>::new_slice(16usize);
    if !use_arith {
        if tid < 16usize {
            let v = decode_e2m1_arith(tid as u32);
            sh_lut[tid] = v;
        }
        sync_cube();
    }

    let n_planes = CUBE_DIM_X / PLANE_DIM;
    let rq = ((CUBE_POS_Y * cubes_x + CUBE_POS_X) * n_planes + PLANE_POS) as usize;
    let row0 = rq * 4usize;
    let lane = UNIT_POS_PLANE as usize;
    let stride = PLANE_DIM as usize;
    let cols_u = cols as usize;
    let rows_u = rows as usize;
    let blocks_per_row = cols_u / 32usize;

    let mut acc0 = 0.0f32;
    let mut acc1 = 0.0f32;
    let mut acc2 = 0.0f32;
    let mut acc3 = 0.0f32;

    if row0 < rows_u {
        let r0_off = row0 * blocks_per_row;
        let r1_off = (row0 + 1usize) * blocks_per_row;
        let r2_off = (row0 + 2usize) * blocks_per_row;
        let r3_off = (row0 + 3usize) * blocks_per_row;
        let sc_off = rq * blocks_per_row;

        let mut b_idx = lane;
        while b_idx < blocks_per_row {
            let s_packed = scales[sc_off + b_idx];
            let s0 = unpack_ue5m3(s_packed);
            let s1 = unpack_ue5m3(s_packed >> 8u32);
            let s2 = unpack_ue5m3(s_packed >> 16u32);
            let s3 = unpack_ue5m3(s_packed >> 24u32);

            let qv0 = qs[r0_off + b_idx];
            let qv1 = qs[r1_off + b_idx];
            let qv2 = qs[r2_off + b_idx];
            let qv3 = qs[r3_off + b_idx];

            let mut d0 = 0.0f32;
            let mut d1 = 0.0f32;
            let mut d2 = 0.0f32;
            let mut d3 = 0.0f32;

            #[unroll]
            for wi in 0..4usize {
                let w0 = qv0.extract(wi);
                let w1 = qv1.extract(wi);
                let w2 = qv2.extract(wi);
                let w3 = qv3.extract(wi);
                let k_base = b_idx * 32usize + wi * 4usize;

                #[unroll]
                for bi in 0..4usize {
                    let xl = x_rot[k_base + bi];
                    let xh = x_rot[k_base + bi + 16usize];
                    let sh = (bi * 8usize) as u32;

                    let n0l = (w0 >> sh) & 0x0Fu32;
                    let n0h = (w0 >> (sh + 4u32)) & 0x0Fu32;
                    let n1l = (w1 >> sh) & 0x0Fu32;
                    let n1h = (w1 >> (sh + 4u32)) & 0x0Fu32;
                    let n2l = (w2 >> sh) & 0x0Fu32;
                    let n2h = (w2 >> (sh + 4u32)) & 0x0Fu32;
                    let n3l = (w3 >> sh) & 0x0Fu32;
                    let n3h = (w3 >> (sh + 4u32)) & 0x0Fu32;

                    if use_arith {
                        d0 += decode_e2m1_arith(n0l) * xl + decode_e2m1_arith(n0h) * xh;
                        d1 += decode_e2m1_arith(n1l) * xl + decode_e2m1_arith(n1h) * xh;
                        d2 += decode_e2m1_arith(n2l) * xl + decode_e2m1_arith(n2h) * xh;
                        d3 += decode_e2m1_arith(n3l) * xl + decode_e2m1_arith(n3h) * xh;
                    } else {
                        d0 += sh_lut[n0l as usize] * xl + sh_lut[n0h as usize] * xh;
                        d1 += sh_lut[n1l as usize] * xl + sh_lut[n1h as usize] * xh;
                        d2 += sh_lut[n2l as usize] * xl + sh_lut[n2h as usize] * xh;
                        d3 += sh_lut[n3l as usize] * xl + sh_lut[n3h as usize] * xh;
                    }
                }
            }

            acc0 += s0 * d0;
            acc1 += s1 * d1;
            acc2 += s2 * d2;
            acc3 += s3 * d3;
            b_idx += stride;
        }
    }

    let r0 = plane_sum(acc0);
    let r1 = plane_sum(acc1);
    let r2 = plane_sum(acc2);
    let r3 = plane_sum(acc3);
    if UNIT_POS_PLANE == 0u32 {
        if row0 < rows_u {
            out[row0] = r0;
        }
        if row0 + 1usize < rows_u {
            out[row0 + 1usize] = r1;
        }
        if row0 + 2usize < rows_u {
            out[row0 + 2usize] = r2;
        }
        if row0 + 3usize < rows_u {
            out[row0 + 3usize] = r3;
        }
    }
}

#[allow(clippy::too_many_arguments)]
pub fn gemv_umx4_h_rowquad(
    dev: &UmaDevice,
    qs: &GpuBuffer,
    scales: &GpuBuffer,
    x_rot: &GpuBuffer,
    out: &GpuBuffer,
    rows: usize,
    cols: usize,
    use_arith: bool,
) {
    let eff_arith = if std::env::var_os("UMA_UMX4_ARITH").is_some() {
        use_arith
    } else if dev.profile.family == dubu_core::TargetFamily::AmdRdnaUma {
        false
    } else {
        use_arith
    };
    let row_quads = rows.div_ceil(4);
    let (cube_dim, cubes_x, cubes_y) = rq_grid(dev, row_quads);
    unsafe {
        gemv_umx4_h_rowquad_kernel::launch_unchecked(
            &dev.client,
            CubeCount::Static(cubes_x, cubes_y, 1),
            CubeDim::new_1d(cube_dim),
            qs.as_vec4_arg(),
            scales.as_arg(),
            x_rot.as_arg(),
            out.as_arg(),
            rows as u32,
            cols as u32,
            cubes_x,
            eff_arith,
        );
    }
    dev.record_launch();
}

// ============================================================================
// Hack 3A: U3_BP Row-Quad GEMV (3.25 bpw, Gaussian Lloyd-Max Bit-Planes)
// ============================================================================

#[cube]
fn decode_u3bp_weight(bp_s: u32, bp_lo: u32, bp_hi: u32, bit: u32) -> f32 {
    let lo = (bp_lo >> bit) & 1u32;
    let hi = (bp_hi >> bit) & 1u32;
    let mag = select(
        hi == 0u32,
        select(lo == 0u32, 0.2451f32, 0.7560f32),
        select(lo == 0u32, 1.3440f32, 2.1519f32),
    );
    select(((bp_s >> bit) & 1u32) != 0u32, -mag, mag)
}

#[cube(launch_unchecked)]
fn gemv_u3_bp_rowquad_kernel(
    bitplanes: &[u32],
    scales: &[u32],
    x: &[f32],
    out: &mut [f32],
    rows: u32,
    cols: u32,
    cubes_x: u32,
) {
    let n_planes = CUBE_DIM_X / PLANE_DIM;
    let rq = ((CUBE_POS_Y * cubes_x + CUBE_POS_X) * n_planes + PLANE_POS) as usize;
    let row0 = rq * 4usize;
    let lane = UNIT_POS_PLANE as usize;
    let stride = PLANE_DIM as usize;
    let cols_u = cols as usize;
    let rows_u = rows as usize;
    let blocks_per_row = cols_u / 32usize;

    let mut acc0 = 0.0f32;
    let mut acc1 = 0.0f32;
    let mut acc2 = 0.0f32;
    let mut acc3 = 0.0f32;

    if row0 < rows_u {
        let r0_off = row0 * blocks_per_row * 3usize;
        let r1_off = (row0 + 1usize) * blocks_per_row * 3usize;
        let r2_off = (row0 + 2usize) * blocks_per_row * 3usize;
        let r3_off = (row0 + 3usize) * blocks_per_row * 3usize;
        let sc_off = rq * blocks_per_row;

        let mut b_idx = lane;
        while b_idx < blocks_per_row {
            let s_packed = scales[sc_off + b_idx];
            let s0 = unpack_ue5m3(s_packed);
            let s1 = unpack_ue5m3(s_packed >> 8u32);
            let s2 = unpack_ue5m3(s_packed >> 16u32);
            let s3 = unpack_ue5m3(s_packed >> 24u32);

            let bp_off = b_idx * 3usize;
            let bs0 = bitplanes[r0_off + bp_off];
            let bl0 = bitplanes[r0_off + bp_off + 1usize];
            let bh0 = bitplanes[r0_off + bp_off + 2usize];

            let bs1 = bitplanes[r1_off + bp_off];
            let bl1 = bitplanes[r1_off + bp_off + 1usize];
            let bh1 = bitplanes[r1_off + bp_off + 2usize];

            let bs2 = bitplanes[r2_off + bp_off];
            let bl2 = bitplanes[r2_off + bp_off + 1usize];
            let bh2 = bitplanes[r2_off + bp_off + 2usize];

            let bs3 = bitplanes[r3_off + bp_off];
            let bl3 = bitplanes[r3_off + bp_off + 1usize];
            let bh3 = bitplanes[r3_off + bp_off + 2usize];

            let mut d0 = 0.0f32;
            let mut d1 = 0.0f32;
            let mut d2 = 0.0f32;
            let mut d3 = 0.0f32;
            let k_base = b_idx * 32usize;

            for i in 0..32usize {
                let xv = x[k_base + i];
                let bit = i as u32;
                d0 += decode_u3bp_weight(bs0, bl0, bh0, bit) * xv;
                d1 += decode_u3bp_weight(bs1, bl1, bh1, bit) * xv;
                d2 += decode_u3bp_weight(bs2, bl2, bh2, bit) * xv;
                d3 += decode_u3bp_weight(bs3, bl3, bh3, bit) * xv;
            }

            acc0 += s0 * d0;
            acc1 += s1 * d1;
            acc2 += s2 * d2;
            acc3 += s3 * d3;
            b_idx += stride;
        }
    }

    let r0 = plane_sum(acc0);
    let r1 = plane_sum(acc1);
    let r2 = plane_sum(acc2);
    let r3 = plane_sum(acc3);
    if UNIT_POS_PLANE == 0u32 {
        if row0 < rows_u {
            out[row0] = r0;
        }
        if row0 + 1usize < rows_u {
            out[row0 + 1usize] = r1;
        }
        if row0 + 2usize < rows_u {
            out[row0 + 2usize] = r2;
        }
        if row0 + 3usize < rows_u {
            out[row0 + 3usize] = r3;
        }
    }
}

pub fn gemv_u3_bp_rowquad(
    dev: &UmaDevice,
    bitplanes: &GpuBuffer,
    scales: &GpuBuffer,
    x_rot: &GpuBuffer,
    out: &GpuBuffer,
    rows: usize,
    cols: usize,
) {
    let row_quads = rows.div_ceil(4);
    let (cube_dim, cubes_x, cubes_y) = rq_grid(dev, row_quads);
    unsafe {
        gemv_u3_bp_rowquad_kernel::launch_unchecked(
            &dev.client,
            CubeCount::Static(cubes_x, cubes_y, 1),
            CubeDim::new_1d(cube_dim),
            bitplanes.as_arg(),
            scales.as_arg(),
            x_rot.as_arg(),
            out.as_arg(),
            rows as u32,
            cols as u32,
            cubes_x,
        );
    }
    dev.record_launch();
}

// ============================================================================
// Hack 3B: U3_TMAC Row-Quad GEMV (Activation-Precomputed Bit-Plane LUT!)
// ============================================================================

/// Lookup signed 4-element dot product `sum_{k=0..4} s_k * x_k` from the 8 half-sums `l[0..8]`
/// where `l[m] = x0 + s1*x1 + s2*x2 + s3*x3` (`s_j = -1` if bit `(j-1)` of `m` is 0, `+1` if 1).
#[cube]
pub fn tmac_lookup4(l: &Array<f32>, nib: u32) -> f32 {
    let bit0 = nib & 1u32;
    let idx = select(
        bit0 != 0u32,
        (nib >> 1u32) & 7u32,
        ((nib ^ 15u32) >> 1u32) & 7u32,
    );
    let val = l[idx as usize];
    select(bit0 != 0u32, val, -val)
}

#[cube(launch_unchecked)]
fn gemv_u3_tmac_rowquad_kernel(
    bitplanes: &[u32],
    scales: &[u32],
    x_rot: &[f32],
    out: &mut [f32],
    rows: u32,
    cols: u32,
    cubes_x: u32,
) {
    let n_planes = CUBE_DIM_X / PLANE_DIM;
    let rq = ((CUBE_POS_Y * cubes_x + CUBE_POS_X) * n_planes + PLANE_POS) as usize;
    let row0 = rq * 4usize;
    let lane = UNIT_POS_PLANE as usize;
    let stride = PLANE_DIM as usize;
    let cols_u = cols as usize;
    let rows_u = rows as usize;
    let blocks_per_row = cols_u / 32usize;

    let mut acc0 = 0.0f32;
    let mut acc1 = 0.0f32;
    let mut acc2 = 0.0f32;
    let mut acc3 = 0.0f32;

    if row0 < rows_u {
        let r0_off = row0 * blocks_per_row * 3usize;
        let r1_off = (row0 + 1usize) * blocks_per_row * 3usize;
        let r2_off = (row0 + 2usize) * blocks_per_row * 3usize;
        let r3_off = (row0 + 3usize) * blocks_per_row * 3usize;
        let sc_off = rq * blocks_per_row;
        let mut l = Array::<f32>::new(8usize);

        let mut b_idx = lane;
        while b_idx < blocks_per_row {
            let s_packed = scales[sc_off + b_idx];
            let s0 = unpack_ue5m3(s_packed);
            let s1 = unpack_ue5m3(s_packed >> 8u32);
            let s2 = unpack_ue5m3(s_packed >> 16u32);
            let s3 = unpack_ue5m3(s_packed >> 24u32);

            let bp_off = b_idx * 3usize;
            let b2_0 = bitplanes[r0_off + bp_off];
            let b1_0 = bitplanes[r0_off + bp_off + 1usize];
            let b0_0 = bitplanes[r0_off + bp_off + 2usize];

            let b2_1 = bitplanes[r1_off + bp_off];
            let b1_1 = bitplanes[r1_off + bp_off + 1usize];
            let b0_1 = bitplanes[r1_off + bp_off + 2usize];

            let b2_2 = bitplanes[r2_off + bp_off];
            let b1_2 = bitplanes[r2_off + bp_off + 1usize];
            let b0_2 = bitplanes[r2_off + bp_off + 2usize];

            let b2_3 = bitplanes[r3_off + bp_off];
            let b1_3 = bitplanes[r3_off + bp_off + 1usize];
            let b0_3 = bitplanes[r3_off + bp_off + 2usize];

            let mut d0_p2 = 0.0f32;
            let mut d0_p1 = 0.0f32;
            let mut d0_p0 = 0.0f32;
            let mut d1_p2 = 0.0f32;
            let mut d1_p1 = 0.0f32;
            let mut d1_p0 = 0.0f32;
            let mut d2_p2 = 0.0f32;
            let mut d2_p1 = 0.0f32;
            let mut d2_p0 = 0.0f32;
            let mut d3_p2 = 0.0f32;
            let mut d3_p1 = 0.0f32;
            let mut d3_p0 = 0.0f32;

            for g in 0..8usize {
                let k0 = b_idx * 32usize + g * 4usize;
                let x0 = x_rot[k0];
                let x1 = x_rot[k0 + 1usize];
                let x2 = x_rot[k0 + 2usize];
                let x3 = x_rot[k0 + 3usize];

                // Precompute 8 half-sums ONCE for all 4 rows x 3 bit-planes = 12 lookups!
                let x0_m1 = x0 - x1;
                let x0_p1 = x0 + x1;
                let x2_m3 = -x2 - x3;
                let x2_p3 = x2 - x3;
                l[0] = x0_m1 + x2_m3;
                l[1] = x0_p1 + x2_m3;
                l[2] = x0_m1 + x2_p3;
                l[3] = x0_p1 + x2_p3;
                l[4] = x0_m1 - x2_p3;
                l[5] = x0_p1 - x2_p3;
                l[6] = x0_m1 - x2_m3;
                l[7] = x0_p1 - x2_m3;

                let sh = (g * 4usize) as u32;
                d0_p2 += tmac_lookup4(&l, (b2_0 >> sh) & 0xFu32);
                d0_p1 += tmac_lookup4(&l, (b1_0 >> sh) & 0xFu32);
                d0_p0 += tmac_lookup4(&l, (b0_0 >> sh) & 0xFu32);

                d1_p2 += tmac_lookup4(&l, (b2_1 >> sh) & 0xFu32);
                d1_p1 += tmac_lookup4(&l, (b1_1 >> sh) & 0xFu32);
                d1_p0 += tmac_lookup4(&l, (b0_1 >> sh) & 0xFu32);

                d2_p2 += tmac_lookup4(&l, (b2_2 >> sh) & 0xFu32);
                d2_p1 += tmac_lookup4(&l, (b1_2 >> sh) & 0xFu32);
                d2_p0 += tmac_lookup4(&l, (b0_2 >> sh) & 0xFu32);

                d3_p2 += tmac_lookup4(&l, (b2_3 >> sh) & 0xFu32);
                d3_p1 += tmac_lookup4(&l, (b1_3 >> sh) & 0xFu32);
                d3_p0 += tmac_lookup4(&l, (b0_3 >> sh) & 0xFu32);
            }

            acc0 += s0 * (2.0f32 * d0_p2 + d0_p1 + 0.5f32 * d0_p0);
            acc1 += s1 * (2.0f32 * d1_p2 + d1_p1 + 0.5f32 * d1_p0);
            acc2 += s2 * (2.0f32 * d2_p2 + d2_p1 + 0.5f32 * d2_p0);
            acc3 += s3 * (2.0f32 * d3_p2 + d3_p1 + 0.5f32 * d3_p0);
            b_idx += stride;
        }
    }

    let r0 = plane_sum(acc0);
    let r1 = plane_sum(acc1);
    let r2 = plane_sum(acc2);
    let r3 = plane_sum(acc3);
    if UNIT_POS_PLANE == 0u32 {
        if row0 < rows_u {
            out[row0] = r0;
        }
        if row0 + 1usize < rows_u {
            out[row0 + 1usize] = r1;
        }
        if row0 + 2usize < rows_u {
            out[row0 + 2usize] = r2;
        }
        if row0 + 3usize < rows_u {
            out[row0 + 3usize] = r3;
        }
    }
}

pub fn gemv_u3_tmac_rowquad(
    dev: &UmaDevice,
    bitplanes: &GpuBuffer,
    scales: &GpuBuffer,
    x_rot: &GpuBuffer,
    out: &GpuBuffer,
    rows: usize,
    cols: usize,
) {
    let row_quads = rows.div_ceil(4);
    let (cube_dim, cubes_x, cubes_y) = rq_grid(dev, row_quads);
    unsafe {
        gemv_u3_tmac_rowquad_kernel::launch_unchecked(
            &dev.client,
            CubeCount::Static(cubes_x, cubes_y, 1),
            CubeDim::new_1d(cube_dim),
            bitplanes.as_arg(),
            scales.as_arg(),
            x_rot.as_arg(),
            out.as_arg(),
            rows as u32,
            cols as u32,
            cubes_x,
        );
    }
    dev.record_launch();
}

// ============================================================================
// Hack 4: U4D_LAT Row-Quad GEMV (4D Spherical/D4 Vector Quantization, 2.25 bpw)
// ============================================================================

#[cube]
fn decode_4d_dot(sh_cb: &Shared<[f32]>, byte: u32, x0: f32, x1: f32, x2: f32, x3: f32) -> f32 {
    let c_base = ((byte & 0x0Fu32) * 4u32) as usize;
    let signs = byte >> 4u32;
    let w0 = select((signs & 1u32) != 0u32, -sh_cb[c_base], sh_cb[c_base]);
    let w1 = select(
        (signs & 2u32) != 0u32,
        -sh_cb[c_base + 1usize],
        sh_cb[c_base + 1usize],
    );
    let w2 = select(
        (signs & 4u32) != 0u32,
        -sh_cb[c_base + 2usize],
        sh_cb[c_base + 2usize],
    );
    let w3 = select(
        (signs & 8u32) != 0u32,
        -sh_cb[c_base + 3usize],
        sh_cb[c_base + 3usize],
    );
    w0 * x0 + w1 * x1 + w2 * x2 + w3 * x3
}

#[cube(launch_unchecked)]
fn gemv_u4d_lat_rowquad_kernel(
    codes: &[u32],
    scales: &[u32],
    codebook: &[f32],
    x_rot: &[f32],
    out: &mut [f32],
    rows: u32,
    cols: u32,
    cubes_x: u32,
) {
    let tid = UNIT_POS_X as usize;
    let mut sh_cb = Shared::<[f32]>::new_slice(64usize);
    if tid < 64usize {
        sh_cb[tid] = codebook[tid];
    }
    sync_cube();

    let n_planes = CUBE_DIM_X / PLANE_DIM;
    let rq = ((CUBE_POS_Y * cubes_x + CUBE_POS_X) * n_planes + PLANE_POS) as usize;
    let row0 = rq * 4usize;
    let lane = UNIT_POS_PLANE as usize;
    let stride = PLANE_DIM as usize;
    let cols_u = cols as usize;
    let rows_u = rows as usize;
    let blocks_per_row = cols_u / 32usize;

    let mut acc0 = 0.0f32;
    let mut acc1 = 0.0f32;
    let mut acc2 = 0.0f32;
    let mut acc3 = 0.0f32;

    if row0 < rows_u {
        let r0_off = row0 * blocks_per_row * 2usize;
        let r1_off = (row0 + 1usize) * blocks_per_row * 2usize;
        let r2_off = (row0 + 2usize) * blocks_per_row * 2usize;
        let r3_off = (row0 + 3usize) * blocks_per_row * 2usize;
        let sc_off = rq * blocks_per_row;

        let mut b_idx = lane;
        while b_idx < blocks_per_row {
            let s_packed = scales[sc_off + b_idx];
            let s0 = unpack_ue5m3(s_packed);
            let s1 = unpack_ue5m3(s_packed >> 8u32);
            let s2 = unpack_ue5m3(s_packed >> 16u32);
            let s3 = unpack_ue5m3(s_packed >> 24u32);

            let c_off = b_idx * 2usize;
            let c0_a = codes[r0_off + c_off];
            let c0_b = codes[r0_off + c_off + 1usize];
            let c1_a = codes[r1_off + c_off];
            let c1_b = codes[r1_off + c_off + 1usize];
            let c2_a = codes[r2_off + c_off];
            let c2_b = codes[r2_off + c_off + 1usize];
            let c3_a = codes[r3_off + c_off];
            let c3_b = codes[r3_off + c_off + 1usize];

            let mut d0 = 0.0f32;
            let mut d1 = 0.0f32;
            let mut d2 = 0.0f32;
            let mut d3 = 0.0f32;

            #[unroll]
            for g in 0..4usize {
                let k0 = b_idx * 32usize + g * 4usize;
                let x0 = x_rot[k0];
                let x1 = x_rot[k0 + 1usize];
                let x2 = x_rot[k0 + 2usize];
                let x3 = x_rot[k0 + 3usize];
                let sh = (g * 8usize) as u32;
                d0 += decode_4d_dot(&sh_cb, (c0_a >> sh) & 0xFFu32, x0, x1, x2, x3);
                d1 += decode_4d_dot(&sh_cb, (c1_a >> sh) & 0xFFu32, x0, x1, x2, x3);
                d2 += decode_4d_dot(&sh_cb, (c2_a >> sh) & 0xFFu32, x0, x1, x2, x3);
                d3 += decode_4d_dot(&sh_cb, (c3_a >> sh) & 0xFFu32, x0, x1, x2, x3);
            }
            #[unroll]
            for g in 0..4usize {
                let k0 = b_idx * 32usize + 16usize + g * 4usize;
                let x0 = x_rot[k0];
                let x1 = x_rot[k0 + 1usize];
                let x2 = x_rot[k0 + 2usize];
                let x3 = x_rot[k0 + 3usize];
                let sh = (g * 8usize) as u32;
                d0 += decode_4d_dot(&sh_cb, (c0_b >> sh) & 0xFFu32, x0, x1, x2, x3);
                d1 += decode_4d_dot(&sh_cb, (c1_b >> sh) & 0xFFu32, x0, x1, x2, x3);
                d2 += decode_4d_dot(&sh_cb, (c2_b >> sh) & 0xFFu32, x0, x1, x2, x3);
                d3 += decode_4d_dot(&sh_cb, (c3_b >> sh) & 0xFFu32, x0, x1, x2, x3);
            }

            acc0 += s0 * d0;
            acc1 += s1 * d1;
            acc2 += s2 * d2;
            acc3 += s3 * d3;
            b_idx += stride;
        }
    }

    let r0 = plane_sum(acc0);
    let r1 = plane_sum(acc1);
    let r2 = plane_sum(acc2);
    let r3 = plane_sum(acc3);
    if UNIT_POS_PLANE == 0u32 {
        if row0 < rows_u {
            out[row0] = r0;
        }
        if row0 + 1usize < rows_u {
            out[row0 + 1usize] = r1;
        }
        if row0 + 2usize < rows_u {
            out[row0 + 2usize] = r2;
        }
        if row0 + 3usize < rows_u {
            out[row0 + 3usize] = r3;
        }
    }
}

#[allow(clippy::too_many_arguments)]
pub fn gemv_u4d_lat_rowquad(
    dev: &UmaDevice,
    codes: &GpuBuffer,
    scales: &GpuBuffer,
    codebook: &GpuBuffer,
    x_rot: &GpuBuffer,
    out: &GpuBuffer,
    rows: usize,
    cols: usize,
) {
    let row_quads = rows.div_ceil(4);
    let (cube_dim, cubes_x, cubes_y) = rq_grid(dev, row_quads);
    unsafe {
        gemv_u4d_lat_rowquad_kernel::launch_unchecked(
            &dev.client,
            CubeCount::Static(cubes_x, cubes_y, 1),
            CubeDim::new_1d(cube_dim),
            codes.as_arg(),
            scales.as_arg(),
            codebook.as_arg(),
            x_rot.as_arg(),
            out.as_arg(),
            rows as u32,
            cols as u32,
            cubes_x,
        );
    }
    dev.record_launch();
}

// ============================================================================
// Hack 5: U_PROG24 Draft (2.25 bpw, B=1) & Verify (4.25 bpw, B=1..4)
// ============================================================================

#[cube(launch_unchecked)]
fn gemv_uprog24_draft_kernel(
    plane_hi: &[u32],
    scales: &[u32],
    x_rot: &[f32],
    out: &mut [f32],
    rows: u32,
    cols: u32,
    cubes_x: u32,
) {
    let n_planes = CUBE_DIM_X / PLANE_DIM;
    let rq = ((CUBE_POS_Y * cubes_x + CUBE_POS_X) * n_planes + PLANE_POS) as usize;
    let row0 = rq * 4usize;
    let lane = UNIT_POS_PLANE as usize;
    let stride = PLANE_DIM as usize;
    let cols_u = cols as usize;
    let rows_u = rows as usize;
    let blocks_per_row = cols_u / 32usize;

    let mut acc0 = 0.0f32;
    let mut acc1 = 0.0f32;
    let mut acc2 = 0.0f32;
    let mut acc3 = 0.0f32;

    if row0 < rows_u {
        let r0_off = row0 * blocks_per_row * 2usize;
        let r1_off = (row0 + 1usize) * blocks_per_row * 2usize;
        let r2_off = (row0 + 2usize) * blocks_per_row * 2usize;
        let r3_off = (row0 + 3usize) * blocks_per_row * 2usize;
        let sc_off = rq * blocks_per_row;

        let mut b_idx = lane;
        while b_idx < blocks_per_row {
            let s_packed = scales[sc_off + b_idx];
            let s0 = unpack_ue5m3(s_packed);
            let s1 = unpack_ue5m3(s_packed >> 8u32);
            let s2 = unpack_ue5m3(s_packed >> 16u32);
            let s3 = unpack_ue5m3(s_packed >> 24u32);

            let off = b_idx * 2usize;
            let h0a = plane_hi[r0_off + off];
            let h0b = plane_hi[r0_off + off + 1usize];
            let h1a = plane_hi[r1_off + off];
            let h1b = plane_hi[r1_off + off + 1usize];
            let h2a = plane_hi[r2_off + off];
            let h2b = plane_hi[r2_off + off + 1usize];
            let h3a = plane_hi[r3_off + off];
            let h3b = plane_hi[r3_off + off + 1usize];

            let mut d0 = 0.0f32;
            let mut d1 = 0.0f32;
            let mut d2 = 0.0f32;
            let mut d3 = 0.0f32;
            let mut sum_x = 0.0f32;
            let k_base = b_idx * 32usize;

            for i in 0..16usize {
                let xl = x_rot[k_base + i];
                let xh = x_rot[k_base + i + 16usize];
                sum_x += xl + xh;
                let sh = (i * 2usize) as u32;
                d0 += f32::cast_from((h0a >> sh) & 3u32) * xl
                    + f32::cast_from((h0b >> sh) & 3u32) * xh;
                d1 += f32::cast_from((h1a >> sh) & 3u32) * xl
                    + f32::cast_from((h1b >> sh) & 3u32) * xh;
                d2 += f32::cast_from((h2a >> sh) & 3u32) * xl
                    + f32::cast_from((h2b >> sh) & 3u32) * xh;
                d3 += f32::cast_from((h3a >> sh) & 3u32) * xl
                    + f32::cast_from((h3b >> sh) & 3u32) * xh;
            }

            // (4*h - 6) * x = 4*d - 6*sum_x
            acc0 += s0 * (4.0f32 * d0 - 6.0f32 * sum_x);
            acc1 += s1 * (4.0f32 * d1 - 6.0f32 * sum_x);
            acc2 += s2 * (4.0f32 * d2 - 6.0f32 * sum_x);
            acc3 += s3 * (4.0f32 * d3 - 6.0f32 * sum_x);
            b_idx += stride;
        }
    }

    let r0 = plane_sum(acc0);
    let r1 = plane_sum(acc1);
    let r2 = plane_sum(acc2);
    let r3 = plane_sum(acc3);
    if UNIT_POS_PLANE == 0u32 {
        if row0 < rows_u {
            out[row0] = r0;
        }
        if row0 + 1usize < rows_u {
            out[row0 + 1usize] = r1;
        }
        if row0 + 2usize < rows_u {
            out[row0 + 2usize] = r2;
        }
        if row0 + 3usize < rows_u {
            out[row0 + 3usize] = r3;
        }
    }
}

/// Vectorized Row-Quad `U_PROG24` decode GEMV (`batch = 1`):
/// Processes 4 rows per plane sharing one `scales[rq]` load, coalesced 64-bit `vec2` bit-plane loads,
/// `Vector<f32, Const<4>>` input loads, and branchless `u4_to_f32_magic` + `fma`.
#[cube(launch_unchecked)]
#[allow(clippy::too_many_arguments)]
fn gemv_uprog24_rowquad_vec4_kernel(
    plane_hi: &[Vector<u32, Const<2>>],
    plane_lo: &[Vector<u32, Const<2>>],
    scales: &[u32],
    x_rot: &[Vector<f32, Const<4>>],
    out: &mut [f32],
    rows: u32,
    cols: u32,
    cubes_x: u32,
) {
    let n_planes = CUBE_DIM_X / PLANE_DIM;
    let rq = ((CUBE_POS_Y * cubes_x + CUBE_POS_X) * n_planes + PLANE_POS) as usize;
    let row0 = rq * 4usize;
    let lane = UNIT_POS_PLANE as usize;
    let stride = PLANE_DIM as usize;
    let cols_u = cols as usize;
    let rows_u = rows as usize;
    let blocks_per_row = cols_u / 32usize;

    let mut a0 = 0.0f32;
    let mut a1 = 0.0f32;
    let mut a2 = 0.0f32;
    let mut a3 = 0.0f32;

    if row0 + 3usize < rows_u {
        let r0_off = row0 * blocks_per_row;
        let r1_off = (row0 + 1usize) * blocks_per_row;
        let r2_off = (row0 + 2usize) * blocks_per_row;
        let r3_off = (row0 + 3usize) * blocks_per_row;

        let mut b_idx = lane;
        while b_idx < blocks_per_row {
            let s_packed = scales[rq * blocks_per_row + b_idx];
            let s0 = unpack_ue5m3(s_packed);
            let s1 = unpack_ue5m3(s_packed >> 8u32);
            let s2 = unpack_ue5m3(s_packed >> 16u32);
            let s3 = unpack_ue5m3(s_packed >> 24u32);

            let hv0 = plane_hi[r0_off + b_idx];
            let lv0 = plane_lo[r0_off + b_idx];
            let hv1 = plane_hi[r1_off + b_idx];
            let lv1 = plane_lo[r1_off + b_idx];
            let hv2 = plane_hi[r2_off + b_idx];
            let lv2 = plane_lo[r2_off + b_idx];
            let hv3 = plane_hi[r3_off + b_idx];
            let lv3 = plane_lo[r3_off + b_idx];

            let mut d0 = 0.0f32;
            let mut d1 = 0.0f32;
            let mut d2 = 0.0f32;
            let mut d3 = 0.0f32;
            let mut sum_x = 0.0f32;

            #[unroll]
            for half in 0..2usize {
                let h0 = hv0.extract(half);
                let l0 = lv0.extract(half);
                let h1 = hv1.extract(half);
                let l1 = lv1.extract(half);
                let h2 = hv2.extract(half);
                let l2 = lv2.extract(half);
                let h3 = hv3.extract(half);
                let l3 = lv3.extract(half);

                let xb = b_idx * 8usize + half * 4usize;

                #[unroll]
                for k4 in 0..4usize {
                    let xv = x_rot[xb + k4];
                    let xf0 = xv.extract(0usize);
                    let xf1 = xv.extract(1usize);
                    let xf2 = xv.extract(2usize);
                    let xf3 = xv.extract(3usize);
                    sum_x += xf0 + xf1 + xf2 + xf3;
                    let sh8 = (k4 * 8usize) as u32;

                    d0 = uprog24_dot4(h0 >> sh8, l0 >> sh8, xf0, xf1, xf2, xf3, d0);
                    d1 = uprog24_dot4(h1 >> sh8, l1 >> sh8, xf0, xf1, xf2, xf3, d1);
                    d2 = uprog24_dot4(h2 >> sh8, l2 >> sh8, xf0, xf1, xf2, xf3, d2);
                    d3 = uprog24_dot4(h3 >> sh8, l3 >> sh8, xf0, xf1, xf2, xf3, d3);
                }
            }

            let bias = 7.5f32 * sum_x;
            a0 = fma(s0, d0 - bias, a0);
            a1 = fma(s1, d1 - bias, a1);
            a2 = fma(s2, d2 - bias, a2);
            a3 = fma(s3, d3 - bias, a3);
            b_idx += stride;
        }
    }

    let r0 = plane_sum(a0);
    let r1 = plane_sum(a1);
    let r2 = plane_sum(a2);
    let r3 = plane_sum(a3);
    if UNIT_POS_PLANE == 0u32 && row0 + 3usize < rows_u {
        out[row0] = r0;
        out[row0 + 1usize] = r1;
        out[row0 + 2usize] = r2;
        out[row0 + 3usize] = r3;
    }
}

/// Register-light Row-Pair `U_PROG24` Verify kernel (`batch = 1..4`):
/// Processes 2 rows per plane and decodes `lo`/`hi` 16-element halves sequentially
/// to prevent register spilling across `batch = 4` accumulators.
#[cube(launch_unchecked)]
fn gemv_uprog24_verify_kernel(
    plane_hi: &[u32],
    plane_lo: &[u32],
    scales: &[u32],
    x_rot: &[f32],
    out: &mut [f32],
    rows: u32,
    cols: u32,
    cubes_x: u32,
    #[comptime] batch: u32,
) {
    let n_planes = CUBE_DIM_X / PLANE_DIM;
    let plane_id = ((CUBE_POS_Y * cubes_x + CUBE_POS_X) * n_planes + PLANE_POS) as usize;
    let row0 = plane_id * 2usize;
    let row1 = row0 + 1usize;
    let lane = UNIT_POS_PLANE as usize;
    let stride = PLANE_DIM as usize;
    let cols_u = cols as usize;
    let rows_u = rows as usize;
    let blocks_per_row = cols_u / 32usize;
    let _batch_u = batch as usize;

    let mut a00 = 0.0f32;
    let mut a01 = 0.0f32;
    let mut a02 = 0.0f32;
    let mut a03 = 0.0f32;
    let mut a10 = 0.0f32;
    let mut a11 = 0.0f32;
    let mut a12 = 0.0f32;
    let mut a13 = 0.0f32;

    if row0 < rows_u {
        let r0_off = row0 * blocks_per_row * 2usize;
        let r1_off = row1 * blocks_per_row * 2usize;

        let mut b_idx = lane;
        while b_idx < blocks_per_row {
            let rq = row0 / 4usize;
            let r_in_q = row0 % 4usize; // 0 or 2 (since row0 is even)
            let s_packed = scales[rq * blocks_per_row + b_idx];
            let s0 = unpack_ue5m3(s_packed >> ((r_in_q * 8usize) as u32));
            let s1 = unpack_ue5m3(s_packed >> (((r_in_q + 1usize) * 8usize) as u32));

            let off = b_idx * 2usize;
            let mut d00 = 0.0f32;
            let mut d01 = 0.0f32;
            let mut d02 = 0.0f32;
            let mut d03 = 0.0f32;
            let mut d10 = 0.0f32;
            let mut d11 = 0.0f32;
            let mut d12 = 0.0f32;
            let mut d13 = 0.0f32;
            let mut sx0 = 0.0f32;
            let mut sx1 = 0.0f32;
            let mut sx2 = 0.0f32;
            let mut sx3 = 0.0f32;

            // Half 0 (elements 0..16)
            {
                let h0 = plane_hi[r0_off + off];
                let l0 = plane_lo[r0_off + off];
                let h1 = plane_hi[r1_off + off];
                let l1 = plane_lo[r1_off + off];
                let k_base = b_idx * 32usize;
                for i in 0..16usize {
                    let sh = (i * 2usize) as u32;
                    let q0 = f32::cast_from((((h0 >> sh) & 3u32) << 2u32) | ((l0 >> sh) & 3u32));
                    let q1 = f32::cast_from((((h1 >> sh) & 3u32) << 2u32) | ((l1 >> sh) & 3u32));
                    let x0 = x_rot[k_base + i];
                    sx0 += x0;
                    d00 = fma(q0, x0, d00);
                    d10 = fma(q1, x0, d10);
                    if batch >= 2u32 {
                        let x1 = x_rot[cols_u + k_base + i];
                        sx1 += x1;
                        d01 = fma(q0, x1, d01);
                        d11 = fma(q1, x1, d11);
                    }
                    if batch >= 3u32 {
                        let x2 = x_rot[2usize * cols_u + k_base + i];
                        sx2 += x2;
                        d02 = fma(q0, x2, d02);
                        d12 = fma(q1, x2, d12);
                    }
                    if batch >= 4u32 {
                        let x3 = x_rot[3usize * cols_u + k_base + i];
                        sx3 += x3;
                        d03 = fma(q0, x3, d03);
                        d13 = fma(q1, x3, d13);
                    }
                }
            }

            // Half 1 (elements 16..32)
            {
                let h0 = plane_hi[r0_off + off + 1usize];
                let l0 = plane_lo[r0_off + off + 1usize];
                let h1 = plane_hi[r1_off + off + 1usize];
                let l1 = plane_lo[r1_off + off + 1usize];
                let k_base = b_idx * 32usize + 16usize;
                for i in 0..16usize {
                    let sh = (i * 2usize) as u32;
                    let q0 = f32::cast_from((((h0 >> sh) & 3u32) << 2u32) | ((l0 >> sh) & 3u32));
                    let q1 = f32::cast_from((((h1 >> sh) & 3u32) << 2u32) | ((l1 >> sh) & 3u32));
                    let x0 = x_rot[k_base + i];
                    sx0 += x0;
                    d00 = fma(q0, x0, d00);
                    d10 = fma(q1, x0, d10);
                    if batch >= 2u32 {
                        let x1 = x_rot[cols_u + k_base + i];
                        sx1 += x1;
                        d01 = fma(q0, x1, d01);
                        d11 = fma(q1, x1, d11);
                    }
                    if batch >= 3u32 {
                        let x2 = x_rot[2usize * cols_u + k_base + i];
                        sx2 += x2;
                        d02 = fma(q0, x2, d02);
                        d12 = fma(q1, x2, d12);
                    }
                    if batch >= 4u32 {
                        let x3 = x_rot[3usize * cols_u + k_base + i];
                        sx3 += x3;
                        d03 = fma(q0, x3, d03);
                        d13 = fma(q1, x3, d13);
                    }
                }
            }

            a00 = fma(s0, d00 - 7.5f32 * sx0, a00);
            a10 = fma(s1, d10 - 7.5f32 * sx0, a10);
            if batch >= 2u32 {
                a01 = fma(s0, d01 - 7.5f32 * sx1, a01);
                a11 = fma(s1, d11 - 7.5f32 * sx1, a11);
            }
            if batch >= 3u32 {
                a02 = fma(s0, d02 - 7.5f32 * sx2, a02);
                a12 = fma(s1, d12 - 7.5f32 * sx2, a12);
            }
            if batch >= 4u32 {
                a03 = fma(s0, d03 - 7.5f32 * sx3, a03);
                a13 = fma(s1, d13 - 7.5f32 * sx3, a13);
            }
            b_idx += stride;
        }
    }

    let r00 = plane_sum(a00);
    let r10 = plane_sum(a10);
    if UNIT_POS_PLANE == 0u32 {
        if row0 < rows_u {
            out[row0] = r00;
        }
        if row1 < rows_u {
            out[row1] = r10;
        }
    }
    if batch >= 2u32 {
        let r01 = plane_sum(a01);
        let r11 = plane_sum(a11);
        if UNIT_POS_PLANE == 0u32 {
            let ob = rows_u + row0;
            if row0 < rows_u {
                out[ob] = r01;
            }
            if row1 < rows_u {
                out[ob + 1usize] = r11;
            }
        }
    }
    if batch >= 3u32 {
        let r02 = plane_sum(a02);
        let r12 = plane_sum(a12);
        if UNIT_POS_PLANE == 0u32 {
            let ob = 2usize * rows_u + row0;
            if row0 < rows_u {
                out[ob] = r02;
            }
            if row1 < rows_u {
                out[ob + 1usize] = r12;
            }
        }
    }
    if batch >= 4u32 {
        let r03 = plane_sum(a03);
        let r13 = plane_sum(a13);
        if UNIT_POS_PLANE == 0u32 {
            let ob = 3usize * rows_u + row0;
            if row0 < rows_u {
                out[ob] = r03;
            }
            if row1 < rows_u {
                out[ob + 1usize] = r13;
            }
        }
    }
}

pub fn gemv_uprog24_draft(
    dev: &UmaDevice,
    plane_hi: &GpuBuffer,
    scales: &GpuBuffer,
    x_rot: &GpuBuffer,
    out: &GpuBuffer,
    rows: usize,
    cols: usize,
) {
    let row_quads = rows.div_ceil(4);
    let (cube_dim, cubes_x, cubes_y) = rq_grid(dev, row_quads);
    unsafe {
        gemv_uprog24_draft_kernel::launch_unchecked(
            &dev.client,
            CubeCount::Static(cubes_x, cubes_y, 1),
            CubeDim::new_1d(cube_dim),
            plane_hi.as_arg(),
            scales.as_arg(),
            x_rot.as_arg(),
            out.as_arg(),
            rows as u32,
            cols as u32,
            cubes_x,
        );
    }
    dev.record_launch();
}

/// Single-pass `U_PROG24` batched GEMV (`batch = 5..=8`):
/// Reads each packed `plane_hi`/`plane_lo`/`scales` weight block once across all `batch_c` tokens in registers.
#[cube(launch_unchecked)]
#[allow(clippy::too_many_arguments)]
fn gemv_uprog24_b5_8_kernel(
    plane_hi: &[u32],
    plane_lo: &[u32],
    scales: &[u32],
    x_rot: &[f32],
    out: &mut [f32],
    rows: u32,
    cols: u32,
    cubes_x: u32,
    #[comptime] batch_c: u32,
) {
    let n_planes = CUBE_DIM_X / PLANE_DIM;
    let r0 = ((CUBE_POS_Y * cubes_x + CUBE_POS_X) * n_planes + PLANE_POS) as usize;
    let lane = UNIT_POS_PLANE as usize;
    let stride = PLANE_DIM as usize;
    let cols_u = cols as usize;
    let rows_u = rows as usize;
    let blocks_per_row = cols_u / 32usize;
    let bc = comptime!(batch_c as usize);

    let mut a0 = 0.0f32;
    let mut a1 = 0.0f32;
    let mut a2 = 0.0f32;
    let mut a3 = 0.0f32;
    let mut a4 = 0.0f32;
    let mut a5 = 0.0f32;
    let mut a6 = 0.0f32;
    let mut a7 = 0.0f32;

    if r0 < rows_u {
        let r0_off = r0 * blocks_per_row * 2usize;
        let rq = r0 / 4usize;
        let r_in_q = r0 % 4usize;

        let mut b_idx = lane;
        while b_idx < blocks_per_row {
            let s_packed = scales[rq * blocks_per_row + b_idx];
            let s0 = unpack_ue5m3(s_packed >> ((r_in_q * 8usize) as u32));
            let off = b_idx * 2usize;

            let mut d0 = 0.0f32;
            let mut d1 = 0.0f32;
            let mut d2 = 0.0f32;
            let mut d3 = 0.0f32;
            let mut d4 = 0.0f32;
            let mut d5 = 0.0f32;
            let mut d6 = 0.0f32;
            let mut d7 = 0.0f32;
            let mut sx0 = 0.0f32;
            let mut sx1 = 0.0f32;
            let mut sx2 = 0.0f32;
            let mut sx3 = 0.0f32;
            let mut sx4 = 0.0f32;
            let mut sx5 = 0.0f32;
            let mut sx6 = 0.0f32;
            let mut sx7 = 0.0f32;

            for half in 0..2usize {
                let h0 = plane_hi[r0_off + off + half];
                let l0 = plane_lo[r0_off + off + half];
                let k_base = b_idx * 32usize + half * 16usize;
                for i in 0..16usize {
                    let sh = (i * 2usize) as u32;
                    let q0 = f32::cast_from((((h0 >> sh) & 3u32) << 2u32) | ((l0 >> sh) & 3u32));
                    let kb = k_base + i;
                    let x0 = x_rot[kb];
                    let x1 = x_rot[cols_u + kb];
                    let x2 = x_rot[2usize * cols_u + kb];
                    let x3 = x_rot[3usize * cols_u + kb];
                    let x4 = x_rot[4usize * cols_u + kb];
                    sx0 += x0;
                    sx1 += x1;
                    sx2 += x2;
                    sx3 += x3;
                    sx4 += x4;
                    d0 = fma(q0, x0, d0);
                    d1 = fma(q0, x1, d1);
                    d2 = fma(q0, x2, d2);
                    d3 = fma(q0, x3, d3);
                    d4 = fma(q0, x4, d4);
                    if bc >= 6usize {
                        let x5 = x_rot[5usize * cols_u + kb];
                        sx5 += x5;
                        d5 = fma(q0, x5, d5);
                    }
                    if bc >= 7usize {
                        let x6 = x_rot[6usize * cols_u + kb];
                        sx6 += x6;
                        d6 = fma(q0, x6, d6);
                    }
                    if bc == 8usize {
                        let x7 = x_rot[7usize * cols_u + kb];
                        sx7 += x7;
                        d7 = fma(q0, x7, d7);
                    }
                }
            }

            a0 = fma(s0, d0 - 7.5f32 * sx0, a0);
            a1 = fma(s0, d1 - 7.5f32 * sx1, a1);
            a2 = fma(s0, d2 - 7.5f32 * sx2, a2);
            a3 = fma(s0, d3 - 7.5f32 * sx3, a3);
            a4 = fma(s0, d4 - 7.5f32 * sx4, a4);
            if bc >= 6usize {
                a5 = fma(s0, d5 - 7.5f32 * sx5, a5);
            }
            if bc >= 7usize {
                a6 = fma(s0, d6 - 7.5f32 * sx6, a6);
            }
            if bc == 8usize {
                a7 = fma(s0, d7 - 7.5f32 * sx7, a7);
            }
            b_idx += stride;
        }
    }

    let r_0 = plane_sum(a0);
    let r_1 = plane_sum(a1);
    let r_2 = plane_sum(a2);
    let r_3 = plane_sum(a3);
    let r_4 = plane_sum(a4);
    let r_5 = plane_sum(a5);
    let r_6 = plane_sum(a6);
    let r_7 = plane_sum(a7);
    if UNIT_POS_PLANE == 0u32 && r0 < rows_u {
        out[r0] = r_0;
        out[rows_u + r0] = r_1;
        out[2usize * rows_u + r0] = r_2;
        out[3usize * rows_u + r0] = r_3;
        out[4usize * rows_u + r0] = r_4;
        if bc >= 6usize {
            out[5usize * rows_u + r0] = r_5;
        }
        if bc >= 7usize {
            out[6usize * rows_u + r0] = r_6;
        }
        if bc == 8usize {
            out[7usize * rows_u + r0] = r_7;
        }
    }
}

#[allow(clippy::too_many_arguments)]
pub fn gemv_uprog24_verify(
    dev: &UmaDevice,
    plane_hi: &GpuBuffer,
    plane_lo: &GpuBuffer,
    scales: &GpuBuffer,
    x_rot: &GpuBuffer,
    out: &GpuBuffer,
    rows: usize,
    cols: usize,
    batch: usize,
) {
    assert!((1..=MAX_VERIFY_BATCH).contains(&batch));
    let row_pairs = rows.div_ceil(2);
    let (cube_dim, cubes_x, cubes_y) = rq_grid(dev, row_pairs);
    unsafe {
        gemv_uprog24_verify_kernel::launch_unchecked(
            &dev.client,
            CubeCount::Static(cubes_x, cubes_y, 1),
            CubeDim::new_1d(cube_dim),
            plane_hi.as_arg(),
            plane_lo.as_arg(),
            scales.as_arg(),
            x_rot.as_arg(),
            out.as_arg(),
            rows as u32,
            cols as u32,
            cubes_x,
            batch as u32,
        );
    }
    dev.record_launch();
}

#[allow(clippy::too_many_arguments)]
pub fn gemv_uprog24_batched_b2_8(
    dev: &UmaDevice,
    plane_hi: &GpuBuffer,
    plane_lo: &GpuBuffer,
    scales: &GpuBuffer,
    x_rot: &GpuBuffer,
    out: &GpuBuffer,
    rows: usize,
    cols: usize,
    batch: usize,
) {
    assert!((2..=8).contains(&batch));
    if batch <= MAX_VERIFY_BATCH {
        gemv_uprog24_verify(
            dev, plane_hi, plane_lo, scales, x_rot, out, rows, cols, batch,
        );
        return;
    }
    let (cube_dim, cubes_x, cubes_y) = rq_grid(dev, rows);
    unsafe {
        gemv_uprog24_b5_8_kernel::launch_unchecked(
            &dev.client,
            CubeCount::Static(cubes_x, cubes_y, 1),
            CubeDim::new_1d(cube_dim),
            plane_hi.as_arg(),
            plane_lo.as_arg(),
            scales.as_arg(),
            x_rot.as_arg(),
            out.as_arg(),
            rows as u32,
            cols as u32,
            cubes_x,
            batch as u32,
        );
    }
    dev.record_launch();
}

// ============================================================================
// Hack 6: U_TQ16 (1.80 bpw) & U_DTQ34 (3.60 bpw) Base-3 Ternary
//         A/B: SMEM 256-entry LUT vs Reciprocal Multiply-Shift (u*171)>>9
// ============================================================================

#[cube]
fn trit_dot_5_lut(packed_trits: u32, x0: f32, x1: f32, x2: f32, x3: f32, x4: f32) -> f32 {
    let t0 = packed_trits & 3u32;
    let t1 = (packed_trits >> 2u32) & 3u32;
    let t2 = (packed_trits >> 4u32) & 3u32;
    let t3 = (packed_trits >> 6u32) & 3u32;
    let t4 = (packed_trits >> 8u32) & 3u32;
    let v0 = select(t0 == 1u32, 0.0f32, select(t0 == 2u32, x0, -x0));
    let v1 = select(t1 == 1u32, 0.0f32, select(t1 == 2u32, x1, -x1));
    let v2 = select(t2 == 1u32, 0.0f32, select(t2 == 2u32, x2, -x2));
    let v3 = select(t3 == 1u32, 0.0f32, select(t3 == 2u32, x3, -x3));
    let v4 = select(t4 == 1u32, 0.0f32, select(t4 == 2u32, x4, -x4));
    v0 + v1 + v2 + v3 + v4
}

#[cube]
fn trit_dot_5_mulshift(byte: u32, x0: f32, x1: f32, x2: f32, x3: f32, x4: f32) -> f32 {
    let u0 = select(byte < 243u32, byte, 121u32);
    let q0 = (u0 * 171u32) >> 9u32;
    let t0 = u0 - 3u32 * q0;
    let q1 = (q0 * 171u32) >> 9u32;
    let t1 = q0 - 3u32 * q1;
    let q2 = (q1 * 171u32) >> 9u32;
    let t2 = q1 - 3u32 * q2;
    let q3 = (q2 * 171u32) >> 9u32;
    let t3 = q2 - 3u32 * q3;
    let t4 = q3;

    let v0 = select(t0 == 1u32, 0.0f32, select(t0 == 2u32, x0, -x0));
    let v1 = select(t1 == 1u32, 0.0f32, select(t1 == 2u32, x1, -x1));
    let v2 = select(t2 == 1u32, 0.0f32, select(t2 == 2u32, x2, -x2));
    let v3 = select(t3 == 1u32, 0.0f32, select(t3 == 2u32, x3, -x3));
    let v4 = select(t4 == 1u32, 0.0f32, select(t4 == 2u32, x4, -x4));
    v0 + v1 + v2 + v3 + v4
}

#[cube(launch_unchecked)]
fn gemv_utq16_rowquad_kernel(
    trits: &[u32],
    scales: &[u32],
    lut256: &[u32],
    x: &[f32],
    out: &mut [f32],
    rows: u32,
    cols: u32,
    blocks_per_row: u32,
    cubes_x: u32,
    #[comptime] use_mulshift: bool,
) {
    let tid = UNIT_POS_X as usize;
    let mut sh_lut = Shared::<[u32]>::new_slice(256usize);
    if !use_mulshift {
        if tid < 256usize {
            sh_lut[tid] = lut256[tid];
        }
        sync_cube();
    }

    let n_planes = CUBE_DIM_X / PLANE_DIM;
    let rq = ((CUBE_POS_Y * cubes_x + CUBE_POS_X) * n_planes + PLANE_POS) as usize;
    let row0 = rq * 4usize;
    let lane = UNIT_POS_PLANE as usize;
    let stride = PLANE_DIM as usize;
    let cols_u = cols as usize;
    let rows_u = rows as usize;
    let bpr = blocks_per_row as usize;

    let mut acc0 = 0.0f32;
    let mut acc1 = 0.0f32;
    let mut acc2 = 0.0f32;
    let mut acc3 = 0.0f32;

    if row0 < rows_u {
        let r0_off = row0 * bpr * 2usize;
        let r1_off = (row0 + 1usize) * bpr * 2usize;
        let r2_off = (row0 + 2usize) * bpr * 2usize;
        let r3_off = (row0 + 3usize) * bpr * 2usize;
        let sc_off = rq * bpr;

        let mut b_idx = lane;
        while b_idx < bpr {
            let s_packed = scales[sc_off + b_idx];
            let s0 = unpack_ue5m3(s_packed);
            let s1 = unpack_ue5m3(s_packed >> 8u32);
            let s2 = unpack_ue5m3(s_packed >> 16u32);
            let s3 = unpack_ue5m3(s_packed >> 24u32);

            let off = b_idx * 2usize;
            let mut d0 = 0.0f32;
            let mut d1 = 0.0f32;
            let mut d2 = 0.0f32;
            let mut d3 = 0.0f32;

            #[unroll]
            for w in 0..2usize {
                let w0 = trits[r0_off + off + w];
                let w1 = trits[r1_off + off + w];
                let w2 = trits[r2_off + off + w];
                let w3 = trits[r3_off + off + w];

                #[unroll]
                for bi in 0..4usize {
                    let k_base = b_idx * 40usize + (w * 4usize + bi) * 5usize;
                    let x0 = select(k_base < cols_u, x[k_base.min(cols_u - 1usize)], 0.0f32);
                    let x1 = select(
                        k_base + 1usize < cols_u,
                        x[(k_base + 1usize).min(cols_u - 1usize)],
                        0.0f32,
                    );
                    let x2 = select(
                        k_base + 2usize < cols_u,
                        x[(k_base + 2usize).min(cols_u - 1usize)],
                        0.0f32,
                    );
                    let x3 = select(
                        k_base + 3usize < cols_u,
                        x[(k_base + 3usize).min(cols_u - 1usize)],
                        0.0f32,
                    );
                    let x4 = select(
                        k_base + 4usize < cols_u,
                        x[(k_base + 4usize).min(cols_u - 1usize)],
                        0.0f32,
                    );
                    let sh = (bi * 8usize) as u32;
                    let b0 = (w0 >> sh) & 0xFFu32;
                    let b1 = (w1 >> sh) & 0xFFu32;
                    let b2 = (w2 >> sh) & 0xFFu32;
                    let b3 = (w3 >> sh) & 0xFFu32;

                    if use_mulshift {
                        d0 += trit_dot_5_mulshift(b0, x0, x1, x2, x3, x4);
                        d1 += trit_dot_5_mulshift(b1, x0, x1, x2, x3, x4);
                        d2 += trit_dot_5_mulshift(b2, x0, x1, x2, x3, x4);
                        d3 += trit_dot_5_mulshift(b3, x0, x1, x2, x3, x4);
                    } else {
                        d0 += trit_dot_5_lut(sh_lut[b0 as usize], x0, x1, x2, x3, x4);
                        d1 += trit_dot_5_lut(sh_lut[b1 as usize], x0, x1, x2, x3, x4);
                        d2 += trit_dot_5_lut(sh_lut[b2 as usize], x0, x1, x2, x3, x4);
                        d3 += trit_dot_5_lut(sh_lut[b3 as usize], x0, x1, x2, x3, x4);
                    }
                }
            }

            acc0 += s0 * d0;
            acc1 += s1 * d1;
            acc2 += s2 * d2;
            acc3 += s3 * d3;
            b_idx += stride;
        }
    }

    let r0 = plane_sum(acc0);
    let r1 = plane_sum(acc1);
    let r2 = plane_sum(acc2);
    let r3 = plane_sum(acc3);
    if UNIT_POS_PLANE == 0u32 {
        if row0 < rows_u {
            out[row0] = r0;
        }
        if row0 + 1usize < rows_u {
            out[row0 + 1usize] = r1;
        }
        if row0 + 2usize < rows_u {
            out[row0 + 2usize] = r2;
        }
        if row0 + 3usize < rows_u {
            out[row0 + 3usize] = r3;
        }
    }
}

#[allow(clippy::too_many_arguments)]
#[cube(launch_unchecked)]
fn gemv_udtq34_rowquad_kernel(
    trits1: &[u32],
    trits2: &[u32],
    scales1: &[u32],
    scales2: &[u32],
    lut256: &[u32],
    x: &[f32],
    out: &mut [f32],
    rows: u32,
    cols: u32,
    blocks_per_row: u32,
    cubes_x: u32,
) {
    let tid = UNIT_POS_X as usize;
    let mut sh_lut = Shared::<[u32]>::new_slice(256usize);
    if tid < 256usize {
        sh_lut[tid] = lut256[tid];
    }
    sync_cube();

    let n_planes = CUBE_DIM_X / PLANE_DIM;
    let rq = ((CUBE_POS_Y * cubes_x + CUBE_POS_X) * n_planes + PLANE_POS) as usize;
    let row0 = rq * 4usize;
    let lane = UNIT_POS_PLANE as usize;
    let stride = PLANE_DIM as usize;
    let cols_u = cols as usize;
    let rows_u = rows as usize;
    let bpr = blocks_per_row as usize;

    let mut acc0 = 0.0f32;
    let mut acc1 = 0.0f32;
    let mut acc2 = 0.0f32;
    let mut acc3 = 0.0f32;

    if row0 < rows_u {
        let r0_off = row0 * bpr * 2usize;
        let r1_off = (row0 + 1usize) * bpr * 2usize;
        let r2_off = (row0 + 2usize) * bpr * 2usize;
        let r3_off = (row0 + 3usize) * bpr * 2usize;
        let sc_off = rq * bpr;

        let mut b_idx = lane;
        while b_idx < bpr {
            let sp1 = scales1[sc_off + b_idx];
            let sp2 = scales2[sc_off + b_idx];
            let a0 = unpack_ue5m3(sp1);
            let a1 = unpack_ue5m3(sp1 >> 8u32);
            let a2 = unpack_ue5m3(sp1 >> 16u32);
            let a3 = unpack_ue5m3(sp1 >> 24u32);
            let b0_s = unpack_ue5m3(sp2);
            let b1_s = unpack_ue5m3(sp2 >> 8u32);
            let b2_s = unpack_ue5m3(sp2 >> 16u32);
            let b3_s = unpack_ue5m3(sp2 >> 24u32);

            let off = b_idx * 2usize;
            let mut d1_0 = 0.0f32;
            let mut d1_1 = 0.0f32;
            let mut d1_2 = 0.0f32;
            let mut d1_3 = 0.0f32;
            let mut d2_0 = 0.0f32;
            let mut d2_1 = 0.0f32;
            let mut d2_2 = 0.0f32;
            let mut d2_3 = 0.0f32;

            #[unroll]
            for w in 0..2usize {
                let w1_0 = trits1[r0_off + off + w];
                let w1_1 = trits1[r1_off + off + w];
                let w1_2 = trits1[r2_off + off + w];
                let w1_3 = trits1[r3_off + off + w];

                let w2_0 = trits2[r0_off + off + w];
                let w2_1 = trits2[r1_off + off + w];
                let w2_2 = trits2[r2_off + off + w];
                let w2_3 = trits2[r3_off + off + w];

                #[unroll]
                for bi in 0..4usize {
                    let k_base = b_idx * 40usize + (w * 4usize + bi) * 5usize;
                    let x0 = select(k_base < cols_u, x[k_base.min(cols_u - 1usize)], 0.0f32);
                    let x1 = select(
                        k_base + 1usize < cols_u,
                        x[(k_base + 1usize).min(cols_u - 1usize)],
                        0.0f32,
                    );
                    let x2 = select(
                        k_base + 2usize < cols_u,
                        x[(k_base + 2usize).min(cols_u - 1usize)],
                        0.0f32,
                    );
                    let x3 = select(
                        k_base + 3usize < cols_u,
                        x[(k_base + 3usize).min(cols_u - 1usize)],
                        0.0f32,
                    );
                    let x4 = select(
                        k_base + 4usize < cols_u,
                        x[(k_base + 4usize).min(cols_u - 1usize)],
                        0.0f32,
                    );
                    let sh = (bi * 8usize) as u32;

                    d1_0 += trit_dot_5_lut(
                        sh_lut[((w1_0 >> sh) & 0xFFu32) as usize],
                        x0,
                        x1,
                        x2,
                        x3,
                        x4,
                    );
                    d1_1 += trit_dot_5_lut(
                        sh_lut[((w1_1 >> sh) & 0xFFu32) as usize],
                        x0,
                        x1,
                        x2,
                        x3,
                        x4,
                    );
                    d1_2 += trit_dot_5_lut(
                        sh_lut[((w1_2 >> sh) & 0xFFu32) as usize],
                        x0,
                        x1,
                        x2,
                        x3,
                        x4,
                    );
                    d1_3 += trit_dot_5_lut(
                        sh_lut[((w1_3 >> sh) & 0xFFu32) as usize],
                        x0,
                        x1,
                        x2,
                        x3,
                        x4,
                    );

                    d2_0 += trit_dot_5_lut(
                        sh_lut[((w2_0 >> sh) & 0xFFu32) as usize],
                        x0,
                        x1,
                        x2,
                        x3,
                        x4,
                    );
                    d2_1 += trit_dot_5_lut(
                        sh_lut[((w2_1 >> sh) & 0xFFu32) as usize],
                        x0,
                        x1,
                        x2,
                        x3,
                        x4,
                    );
                    d2_2 += trit_dot_5_lut(
                        sh_lut[((w2_2 >> sh) & 0xFFu32) as usize],
                        x0,
                        x1,
                        x2,
                        x3,
                        x4,
                    );
                    d2_3 += trit_dot_5_lut(
                        sh_lut[((w2_3 >> sh) & 0xFFu32) as usize],
                        x0,
                        x1,
                        x2,
                        x3,
                        x4,
                    );
                }
            }

            acc0 += a0 * d1_0 + b0_s * d2_0;
            acc1 += a1 * d1_1 + b1_s * d2_1;
            acc2 += a2 * d1_2 + b2_s * d2_2;
            acc3 += a3 * d1_3 + b3_s * d2_3;
            b_idx += stride;
        }
    }

    let r0 = plane_sum(acc0);
    let r1 = plane_sum(acc1);
    let r2 = plane_sum(acc2);
    let r3 = plane_sum(acc3);
    if UNIT_POS_PLANE == 0u32 {
        if row0 < rows_u {
            out[row0] = r0;
        }
        if row0 + 1usize < rows_u {
            out[row0 + 1usize] = r1;
        }
        if row0 + 2usize < rows_u {
            out[row0 + 2usize] = r2;
        }
        if row0 + 3usize < rows_u {
            out[row0 + 3usize] = r3;
        }
    }
}

#[allow(clippy::too_many_arguments)]
pub fn gemv_utq16_rowquad(
    dev: &UmaDevice,
    trits: &GpuBuffer,
    scales: &GpuBuffer,
    lut256: &GpuBuffer,
    x: &GpuBuffer,
    out: &GpuBuffer,
    rows: usize,
    cols: usize,
    blocks_per_row: usize,
    use_mulshift: bool,
) {
    let row_quads = rows.div_ceil(4);
    let (cube_dim, cubes_x, cubes_y) = rq_grid(dev, row_quads);
    unsafe {
        gemv_utq16_rowquad_kernel::launch_unchecked(
            &dev.client,
            CubeCount::Static(cubes_x, cubes_y, 1),
            CubeDim::new_1d(cube_dim),
            trits.as_arg(),
            scales.as_arg(),
            lut256.as_arg(),
            x.as_arg(),
            out.as_arg(),
            rows as u32,
            cols as u32,
            blocks_per_row as u32,
            cubes_x,
            use_mulshift,
        );
    }
    dev.record_launch();
}

#[allow(clippy::too_many_arguments)]
pub fn gemv_udtq34_rowquad(
    dev: &UmaDevice,
    trits1: &GpuBuffer,
    trits2: &GpuBuffer,
    scales1: &GpuBuffer,
    scales2: &GpuBuffer,
    lut256: &GpuBuffer,
    x: &GpuBuffer,
    out: &GpuBuffer,
    rows: usize,
    cols: usize,
    blocks_per_row: usize,
) {
    let row_quads = rows.div_ceil(4);
    let (cube_dim, cubes_x, cubes_y) = rq_grid(dev, row_quads);
    unsafe {
        gemv_udtq34_rowquad_kernel::launch_unchecked(
            &dev.client,
            CubeCount::Static(cubes_x, cubes_y, 1),
            CubeDim::new_1d(cube_dim),
            trits1.as_arg(),
            trits2.as_arg(),
            scales1.as_arg(),
            scales2.as_arg(),
            lut256.as_arg(),
            x.as_arg(),
            out.as_arg(),
            rows as u32,
            cols as u32,
            blocks_per_row as u32,
            cubes_x,
        );
    }
    dev.record_launch();
}

// ============================================================================
// Hack 7: U_SPQ3 Row-Quad GEMV (3-Bit Dense + 1-Outlier-Per-Lane BF16 Rescue)
// ============================================================================

#[cube(launch_unchecked)]
fn gemv_uspq3_rowquad_kernel(
    bitplanes: &[u32],
    scales: &[u32],
    outliers: &[u32],
    x: &[f32],
    out: &mut [f32],
    rows: u32,
    cols: u32,
    cubes_x: u32,
) {
    let n_planes = CUBE_DIM_X / PLANE_DIM;
    let rq = ((CUBE_POS_Y * cubes_x + CUBE_POS_X) * n_planes + PLANE_POS) as usize;
    let row0 = rq * 4usize;
    let lane = UNIT_POS_PLANE as usize;
    let stride = PLANE_DIM as usize;
    let cols_u = cols as usize;
    let rows_u = rows as usize;
    let blocks_per_row = cols_u / 32usize;

    let mut acc0 = 0.0f32;
    let mut acc1 = 0.0f32;
    let mut acc2 = 0.0f32;
    let mut acc3 = 0.0f32;

    if row0 < rows_u {
        let r0_off = row0 * blocks_per_row * 3usize;
        let r1_off = (row0 + 1usize) * blocks_per_row * 3usize;
        let r2_off = (row0 + 2usize) * blocks_per_row * 3usize;
        let r3_off = (row0 + 3usize) * blocks_per_row * 3usize;
        let sc_off = rq * blocks_per_row;

        let mut b_idx = lane;
        while b_idx < blocks_per_row {
            let s_packed = scales[sc_off + b_idx];
            let s0 = unpack_ue5m3(s_packed);
            let s1 = unpack_ue5m3(s_packed >> 8u32);
            let s2 = unpack_ue5m3(s_packed >> 16u32);
            let s3 = unpack_ue5m3(s_packed >> 24u32);

            let bp_off = b_idx * 3usize;
            let bs0 = bitplanes[r0_off + bp_off];
            let bl0 = bitplanes[r0_off + bp_off + 1usize];
            let bh0 = bitplanes[r0_off + bp_off + 2usize];

            let bs1 = bitplanes[r1_off + bp_off];
            let bl1 = bitplanes[r1_off + bp_off + 1usize];
            let bh1 = bitplanes[r1_off + bp_off + 2usize];

            let bs2 = bitplanes[r2_off + bp_off];
            let bl2 = bitplanes[r2_off + bp_off + 1usize];
            let bh2 = bitplanes[r2_off + bp_off + 2usize];

            let bs3 = bitplanes[r3_off + bp_off];
            let bl3 = bitplanes[r3_off + bp_off + 1usize];
            let bh3 = bitplanes[r3_off + bp_off + 2usize];

            let mut d0 = 0.0f32;
            let mut d1 = 0.0f32;
            let mut d2 = 0.0f32;
            let mut d3 = 0.0f32;
            let k_base = b_idx * 32usize;

            for i in 0..32usize {
                let xv = x[k_base + i];
                let bit = i as u32;
                d0 += decode_u3bp_weight(bs0, bl0, bh0, bit) * xv;
                d1 += decode_u3bp_weight(bs1, bl1, bh1, bit) * xv;
                d2 += decode_u3bp_weight(bs2, bl2, bh2, bit) * xv;
                d3 += decode_u3bp_weight(bs3, bl3, bh3, bit) * xv;
            }

            acc0 += s0 * d0;
            acc1 += s1 * d1;
            acc2 += s2 * d2;
            acc3 += s3 * d3;
            b_idx += stride;
        }

        // Zero-divergence 1-outlier-per-lane sparse BF16 rescue (64 outliers per row).
        let o0_off = row0 * 64usize;
        let o1_off = (row0 + 1usize) * 64usize;
        let o2_off = (row0 + 2usize) * 64usize;
        let o3_off = (row0 + 3usize) * 64usize;
        let mut slot = lane;
        while slot < 64usize {
            let e0 = outliers[o0_off + slot];
            let e1 = outliers[o1_off + slot];
            let e2 = outliers[o2_off + slot];
            let e3 = outliers[o3_off + slot];

            acc0 += unpack_bf16_hi(e0) * x[(e0 & 0xFFFFu32) as usize];
            acc1 += unpack_bf16_hi(e1) * x[(e1 & 0xFFFFu32) as usize];
            acc2 += unpack_bf16_hi(e2) * x[(e2 & 0xFFFFu32) as usize];
            acc3 += unpack_bf16_hi(e3) * x[(e3 & 0xFFFFu32) as usize];
            slot += stride;
        }
    }

    let r0 = plane_sum(acc0);
    let r1 = plane_sum(acc1);
    let r2 = plane_sum(acc2);
    let r3 = plane_sum(acc3);
    if UNIT_POS_PLANE == 0u32 {
        if row0 < rows_u {
            out[row0] = r0;
        }
        if row0 + 1usize < rows_u {
            out[row0 + 1usize] = r1;
        }
        if row0 + 2usize < rows_u {
            out[row0 + 2usize] = r2;
        }
        if row0 + 3usize < rows_u {
            out[row0 + 3usize] = r3;
        }
    }
}

#[allow(clippy::too_many_arguments)]
pub fn gemv_uspq3_rowquad(
    dev: &UmaDevice,
    bitplanes: &GpuBuffer,
    scales: &GpuBuffer,
    outliers: &GpuBuffer,
    x: &GpuBuffer,
    out: &GpuBuffer,
    rows: usize,
    cols: usize,
) {
    let row_quads = rows.div_ceil(4);
    let (cube_dim, cubes_x, cubes_y) = rq_grid(dev, row_quads);
    unsafe {
        gemv_uspq3_rowquad_kernel::launch_unchecked(
            &dev.client,
            CubeCount::Static(cubes_x, cubes_y, 1),
            CubeDim::new_1d(cube_dim),
            bitplanes.as_arg(),
            scales.as_arg(),
            outliers.as_arg(),
            x.as_arg(),
            out.as_arg(),
            rows as u32,
            cols as u32,
            cubes_x,
        );
    }
    dev.record_launch();
}

// ============================================================================
// Hack 8: KV_Q4_H Barrier-Free Single-Plane Hadamard 4-Bit FlashAttention
// ============================================================================

#[cube]
fn read_kv_q4h_elem(cache: &[u32], row_base: usize, scale_words: usize, d: usize) -> f32 {
    let blk = d / 32usize;
    let in_blk = d % 32usize;
    let s_word = cache[row_base + blk / 4usize];
    let s = unpack_ue5m3(s_word >> (((blk % 4usize) * 8usize) as u32));
    let byte_idx = in_blk % 16usize;
    let q_word = cache[row_base + scale_words + blk * 4usize + byte_idx / 4usize];
    let byte = (q_word >> (((byte_idx % 4usize) * 8usize) as u32)) & 0xFFu32;
    let nib = select(in_blk < 16usize, byte & 0x0Fu32, byte >> 4u32);
    s * (u4_to_f32_magic(nib) - 8.0f32)
}

/// Barrier-free single-plane online-softmax FlashAttention decode over `KV_Q4_H` (4-bit UE5M3 Hadamard).
///
/// Uses `CubeDim::new_1d(plane_dim)` (1 plane per `(batch, head)` -> ZERO `sync_cube()` barriers!).
/// Supports `head_dim` multiples of 32 up to 512, optional sliding window, and optional attention sinks.
/// Expects `q_rot` already Hadamard-rotated per 32 elements; writes rotated output to `out`
/// (caller runs `fwht_block32` once on `out` or absorbs inverse FWHT into `O_proj`).
#[cube(launch_unchecked)]
#[allow(clippy::too_many_arguments)]
fn flash_attention_kv_q4h_kernel(
    q_rot: &[f32],
    block_table: &[u32],
    k_cache: &[u32],
    v_cache: &[u32],
    sinks: &[f32],
    out: &mut [f32],
    pos_start: u32,
    n_heads: u32,
    n_kv_heads: u32,
    head_dim: u32,
    block_size: u32,
    row_stride_u32: u32,
    window_size: u32,
    scale: f32,
    #[comptime] has_sinks: bool,
) {
    let b = CUBE_POS_X as usize;
    let h = CUBE_POS_Y as usize;
    let tid = UNIT_POS_X as usize;
    let pdim = CUBE_DIM_X as usize;
    let hd = head_dim as usize;
    let nh = n_heads as usize;
    let nkv = n_kv_heads as usize;
    let kv_h = h / (nh / nkv);
    let kv_len = (pos_start as usize) + b + 1usize;
    let t_start = if window_size > 0u32 && kv_len > (window_size as usize) {
        kv_len - (window_size as usize)
    } else {
        0usize
    };
    let scale_words = (hd / 32usize).div_ceil(4usize);

    let q_base = (b * nh + h) * hd;
    let mut sh_q = Shared::<[f32]>::new_slice(512usize);
    let mut sh_acc = Shared::<[f32]>::new_slice(512usize);
    let mut d = tid;
    while d < hd {
        sh_q[d] = q_rot[q_base + d];
        sh_acc[d] = 0.0f32;
        d += pdim;
    }

    let mut m_i = f32::new(-1.0e30_f32);
    let mut l_i = f32::new(0.0f32);
    if has_sinks {
        m_i = sinks[h];
        l_i = f32::new(1.0f32);
    }

    for t in t_start..kv_len {
        let blk_idx = t / (block_size as usize);
        let slot = t % (block_size as usize);
        let phys_blk = block_table[blk_idx] as usize;
        let row_base =
            ((phys_blk * (block_size as usize) + slot) * nkv + kv_h) * (row_stride_u32 as usize);

        let mut local_dot = 0.0f32;
        let mut dk = tid;
        while dk < hd {
            local_dot += sh_q[dk] * read_kv_q4h_elem(k_cache, row_base, scale_words, dk);
            dk += pdim;
        }

        let score = plane_sum(local_dot) * scale;
        let m_new = f32::max(m_i, score);
        let alpha = f32::exp(m_i - m_new);
        let p = f32::exp(score - m_new);

        let mut dv = tid;
        while dv < hd {
            sh_acc[dv] =
                sh_acc[dv] * alpha + p * read_kv_q4h_elem(v_cache, row_base, scale_words, dv);
            dv += pdim;
        }
        l_i = l_i * alpha + p;
        m_i = m_new;
    }

    let inv_l = 1.0f32 / l_i;
    let mut dw = tid;
    while dw < hd {
        out[q_base + dw] = sh_acc[dw] * inv_l;
        dw += pdim;
    }
}

/// Fast register-only GQA-grouped `KV_Q4_H` Split-K Flash-Decoding for `head_dim == 128` on Wave32:
/// loads packed scale word (`1` u32 for all 4 blocks) and packed nibble words ONCE per KV row,
/// sharing across `gqa_grp` (`1, 2, or 4`) query heads with ZERO LDS barriers.
#[cube(launch_unchecked)]
#[allow(clippy::too_many_arguments, clippy::implicit_saturating_sub)]
fn flash_attention_kv_q4h_split_hd128_gqa_kernel(
    q_rot: &[f32],
    block_table: &[u32],
    k_cache: &[u32],
    v_cache: &[u32],
    sinks: &[f32],
    partial_out: &mut [f32],
    partial_ml: &mut [f32],
    pos_start: u32,
    n_heads: u32,
    n_kv_heads: u32,
    block_size: u32,
    row_stride_u32: u32,
    window_size: u32,
    scale: f32,
    n_splits: u32,
    #[comptime] gqa_grp: usize,
    #[comptime] has_sinks: bool,
) {
    let b = CUBE_POS_X as usize;
    let h0 = (CUBE_POS_Y as usize) * gqa_grp;
    let sp = CUBE_POS_Z as usize;
    let tid = UNIT_POS_X as usize;
    let nh = n_heads as usize;
    let nkv = n_kv_heads as usize;
    let kv_h = h0 / (nh / nkv);
    let kv_len = (pos_start as usize) + b + 1usize;
    let win = window_size as usize;
    let t_min = if win > 0usize && kv_len > win {
        kv_len - win
    } else {
        0usize
    };
    let span = kv_len - t_min;
    let splits_u = n_splits as usize;
    let chunk = span.div_ceil(splits_u);
    let t_start = t_min + sp * chunk;
    let t_end = (t_start + chunk).min(kv_len);

    let h1 = h0 + 1usize;
    let h2 = h0 + 2usize;
    let h3 = h0 + 3usize;
    let qb0 = (b * nh + h0) * 128usize + tid;
    let qb1 = (b * nh + h1) * 128usize + tid;
    let qb2 = (b * nh + h2) * 128usize + tid;
    let qb3 = (b * nh + h3) * 128usize + tid;

    let q0_0 = q_rot[qb0];
    let q0_1 = q_rot[qb0 + 32usize];
    let q0_2 = q_rot[qb0 + 64usize];
    let q0_3 = q_rot[qb0 + 96usize];

    let q1_0 = if gqa_grp >= 2usize {
        q_rot[qb1]
    } else {
        f32::new(0.0f32)
    };
    let q1_1 = if gqa_grp >= 2usize {
        q_rot[qb1 + 32usize]
    } else {
        f32::new(0.0f32)
    };
    let q1_2 = if gqa_grp >= 2usize {
        q_rot[qb1 + 64usize]
    } else {
        f32::new(0.0f32)
    };
    let q1_3 = if gqa_grp >= 2usize {
        q_rot[qb1 + 96usize]
    } else {
        f32::new(0.0f32)
    };

    let q2_0 = if gqa_grp >= 4usize {
        q_rot[qb2]
    } else {
        f32::new(0.0f32)
    };
    let q2_1 = if gqa_grp >= 4usize {
        q_rot[qb2 + 32usize]
    } else {
        f32::new(0.0f32)
    };
    let q2_2 = if gqa_grp >= 4usize {
        q_rot[qb2 + 64usize]
    } else {
        f32::new(0.0f32)
    };
    let q2_3 = if gqa_grp >= 4usize {
        q_rot[qb2 + 96usize]
    } else {
        f32::new(0.0f32)
    };

    let q3_0 = if gqa_grp >= 4usize {
        q_rot[qb3]
    } else {
        f32::new(0.0f32)
    };
    let q3_1 = if gqa_grp >= 4usize {
        q_rot[qb3 + 32usize]
    } else {
        f32::new(0.0f32)
    };
    let q3_2 = if gqa_grp >= 4usize {
        q_rot[qb3 + 64usize]
    } else {
        f32::new(0.0f32)
    };
    let q3_3 = if gqa_grp >= 4usize {
        q_rot[qb3 + 96usize]
    } else {
        f32::new(0.0f32)
    };

    let mut m0 = f32::new(-1.0e30_f32);
    let mut l0 = 0.0f32;
    let mut m1 = f32::new(-1.0e30_f32);
    let mut l1 = 0.0f32;
    let mut m2 = f32::new(-1.0e30_f32);
    let mut l2 = 0.0f32;
    let mut m3 = f32::new(-1.0e30_f32);
    let mut l3 = 0.0f32;
    if has_sinks && sp == 0usize {
        m0 = sinks[h0];
        l0 = 1.0f32;
        if gqa_grp >= 2usize {
            m1 = sinks[h1];
            l1 = 1.0f32;
        }
        if gqa_grp >= 4usize {
            m2 = sinks[h2];
            l2 = 1.0f32;
            m3 = sinks[h3];
            l3 = 1.0f32;
        }
    }

    let mut a0_0 = 0.0f32;
    let mut a0_1 = 0.0f32;
    let mut a0_2 = 0.0f32;
    let mut a0_3 = 0.0f32;
    let mut a1_0 = 0.0f32;
    let mut a1_1 = 0.0f32;
    let mut a1_2 = 0.0f32;
    let mut a1_3 = 0.0f32;
    let mut a2_0 = 0.0f32;
    let mut a2_1 = 0.0f32;
    let mut a2_2 = 0.0f32;
    let mut a2_3 = 0.0f32;
    let mut a3_0 = 0.0f32;
    let mut a3_1 = 0.0f32;
    let mut a3_2 = 0.0f32;
    let mut a3_3 = 0.0f32;

    let byte_idx = tid % 16usize;
    let w_off = 1usize + (byte_idx / 4usize);
    let byte_sh = ((byte_idx % 4usize) * 8usize) as u32;
    let is_lo = tid < 16usize;

    for t in t_start..t_end {
        let blk_idx = t / (block_size as usize);
        let slot = t % (block_size as usize);
        let phys_blk = block_table[blk_idx] as usize;
        let row_base =
            ((phys_blk * (block_size as usize) + slot) * nkv + kv_h) * (row_stride_u32 as usize);

        let ksw = k_cache[row_base];
        let ks0 = unpack_ue5m3(ksw);
        let ks1 = unpack_ue5m3(ksw >> 8u32);
        let ks2 = unpack_ue5m3(ksw >> 16u32);
        let ks3 = unpack_ue5m3(ksw >> 24u32);

        let kb0 = (k_cache[row_base + w_off] >> byte_sh) & 0xFFu32;
        let kb1 = (k_cache[row_base + w_off + 4usize] >> byte_sh) & 0xFFu32;
        let kb2 = (k_cache[row_base + w_off + 8usize] >> byte_sh) & 0xFFu32;
        let kb3 = (k_cache[row_base + w_off + 12usize] >> byte_sh) & 0xFFu32;

        let kf0 = ks0 * (u4_to_f32_magic(select(is_lo, kb0 & 0xFu32, kb0 >> 4u32)) - 8.0f32);
        let kf1 = ks1 * (u4_to_f32_magic(select(is_lo, kb1 & 0xFu32, kb1 >> 4u32)) - 8.0f32);
        let kf2 = ks2 * (u4_to_f32_magic(select(is_lo, kb2 & 0xFu32, kb2 >> 4u32)) - 8.0f32);
        let kf3 = ks3 * (u4_to_f32_magic(select(is_lo, kb3 & 0xFu32, kb3 >> 4u32)) - 8.0f32);

        let sc0 = plane_sum(fma(q0_0, kf0, fma(q0_1, kf1, fma(q0_2, kf2, q0_3 * kf3)))) * scale;
        let sc1 = if gqa_grp >= 2usize {
            plane_sum(fma(q1_0, kf0, fma(q1_1, kf1, fma(q1_2, kf2, q1_3 * kf3)))) * scale
        } else {
            f32::new(0.0f32)
        };
        let sc2 = if gqa_grp >= 4usize {
            plane_sum(fma(q2_0, kf0, fma(q2_1, kf1, fma(q2_2, kf2, q2_3 * kf3)))) * scale
        } else {
            f32::new(0.0f32)
        };
        let sc3 = if gqa_grp >= 4usize {
            plane_sum(fma(q3_0, kf0, fma(q3_1, kf1, fma(q3_2, kf2, q3_3 * kf3)))) * scale
        } else {
            f32::new(0.0f32)
        };

        let m0n = f32::max(m0, sc0);
        let al0 = f32::exp(m0 - m0n);
        let p0 = f32::exp(sc0 - m0n);

        let m1n = f32::max(m1, sc1);
        let al1 = f32::exp(m1 - m1n);
        let p1 = f32::exp(sc1 - m1n);

        let m2n = f32::max(m2, sc2);
        let al2 = f32::exp(m2 - m2n);
        let p2 = f32::exp(sc2 - m2n);

        let m3n = f32::max(m3, sc3);
        let al3 = f32::exp(m3 - m3n);
        let p3 = f32::exp(sc3 - m3n);

        let vsw = v_cache[row_base];
        let vs0 = unpack_ue5m3(vsw);
        let vs1 = unpack_ue5m3(vsw >> 8u32);
        let vs2 = unpack_ue5m3(vsw >> 16u32);
        let vs3 = unpack_ue5m3(vsw >> 24u32);

        let vb0 = (v_cache[row_base + w_off] >> byte_sh) & 0xFFu32;
        let vb1 = (v_cache[row_base + w_off + 4usize] >> byte_sh) & 0xFFu32;
        let vb2 = (v_cache[row_base + w_off + 8usize] >> byte_sh) & 0xFFu32;
        let vb3 = (v_cache[row_base + w_off + 12usize] >> byte_sh) & 0xFFu32;

        let vf0 = vs0 * (u4_to_f32_magic(select(is_lo, vb0 & 0xFu32, vb0 >> 4u32)) - 8.0f32);
        let vf1 = vs1 * (u4_to_f32_magic(select(is_lo, vb1 & 0xFu32, vb1 >> 4u32)) - 8.0f32);
        let vf2 = vs2 * (u4_to_f32_magic(select(is_lo, vb2 & 0xFu32, vb2 >> 4u32)) - 8.0f32);
        let vf3 = vs3 * (u4_to_f32_magic(select(is_lo, vb3 & 0xFu32, vb3 >> 4u32)) - 8.0f32);

        a0_0 = fma(p0, vf0, a0_0 * al0);
        a0_1 = fma(p0, vf1, a0_1 * al0);
        a0_2 = fma(p0, vf2, a0_2 * al0);
        a0_3 = fma(p0, vf3, a0_3 * al0);
        l0 = l0 * al0 + p0;
        m0 = m0n;

        if gqa_grp >= 2usize {
            a1_0 = fma(p1, vf0, a1_0 * al1);
            a1_1 = fma(p1, vf1, a1_1 * al1);
            a1_2 = fma(p1, vf2, a1_2 * al1);
            a1_3 = fma(p1, vf3, a1_3 * al1);
            l1 = l1 * al1 + p1;
            m1 = m1n;
        }
        if gqa_grp >= 4usize {
            a2_0 = fma(p2, vf0, a2_0 * al2);
            a2_1 = fma(p2, vf1, a2_1 * al2);
            a2_2 = fma(p2, vf2, a2_2 * al2);
            a2_3 = fma(p2, vf3, a2_3 * al2);
            l2 = l2 * al2 + p2;
            m2 = m2n;
            a3_0 = fma(p3, vf0, a3_0 * al3);
            a3_1 = fma(p3, vf1, a3_1 * al3);
            a3_2 = fma(p3, vf2, a3_2 * al3);
            a3_3 = fma(p3, vf3, a3_3 * al3);
            l3 = l3 * al3 + p3;
            m3 = m3n;
        }
    }

    let out_b0 = ((b * nh + h0) * splits_u + sp) * 128usize + tid;
    partial_out[out_b0] = a0_0;
    partial_out[out_b0 + 32usize] = a0_1;
    partial_out[out_b0 + 64usize] = a0_2;
    partial_out[out_b0 + 96usize] = a0_3;
    if tid == 0usize {
        let ml = ((b * nh + h0) * splits_u + sp) * 2usize;
        partial_ml[ml] = m0;
        partial_ml[ml + 1usize] = l0;
    }
    if gqa_grp >= 2usize {
        let out_b1 = ((b * nh + h1) * splits_u + sp) * 128usize + tid;
        partial_out[out_b1] = a1_0;
        partial_out[out_b1 + 32usize] = a1_1;
        partial_out[out_b1 + 64usize] = a1_2;
        partial_out[out_b1 + 96usize] = a1_3;
        if tid == 0usize {
            let ml = ((b * nh + h1) * splits_u + sp) * 2usize;
            partial_ml[ml] = m1;
            partial_ml[ml + 1usize] = l1;
        }
    }
    if gqa_grp >= 4usize {
        let out_b2 = ((b * nh + h2) * splits_u + sp) * 128usize + tid;
        partial_out[out_b2] = a2_0;
        partial_out[out_b2 + 32usize] = a2_1;
        partial_out[out_b2 + 64usize] = a2_2;
        partial_out[out_b2 + 96usize] = a2_3;
        let out_b3 = ((b * nh + h3) * splits_u + sp) * 128usize + tid;
        partial_out[out_b3] = a3_0;
        partial_out[out_b3 + 32usize] = a3_1;
        partial_out[out_b3 + 64usize] = a3_2;
        partial_out[out_b3 + 96usize] = a3_3;
        if tid == 0usize {
            let ml2 = ((b * nh + h2) * splits_u + sp) * 2usize;
            partial_ml[ml2] = m2;
            partial_ml[ml2 + 1usize] = l2;
            let ml3 = ((b * nh + h3) * splits_u + sp) * 2usize;
            partial_ml[ml3] = m3;
            partial_ml[ml3 + 1usize] = l3;
        }
    }
}

/// Flash-Decoding Split-K partial pass over `KV_Q4_H` (`CubeCount(batch, n_heads, n_splits)`).
/// Supports `head_dim` multiples of 32 up to 512, optional sliding window, and optional attention sinks.
#[allow(clippy::too_many_arguments, clippy::implicit_saturating_sub)]
#[cube(launch_unchecked)]
fn flash_attention_kv_q4h_split_kernel(
    q_rot: &[f32],
    block_table: &[u32],
    k_cache: &[u32],
    v_cache: &[u32],
    sinks: &[f32],
    partial_out: &mut [f32],
    partial_ml: &mut [f32],
    pos_start: u32,
    n_heads: u32,
    n_kv_heads: u32,
    head_dim: u32,
    block_size: u32,
    row_stride_u32: u32,
    window_size: u32,
    scale: f32,
    n_splits: u32,
    #[comptime] has_sinks: bool,
) {
    let b = CUBE_POS_X as usize;
    let h = CUBE_POS_Y as usize;
    let sp = CUBE_POS_Z as usize;
    let tid = UNIT_POS_X as usize;
    let pdim = CUBE_DIM_X as usize;
    let hd = head_dim as usize;
    let nh = n_heads as usize;
    let nkv = n_kv_heads as usize;
    let kv_h = h / (nh / nkv);
    let kv_len = (pos_start as usize) + b + 1usize;
    let t_win_start = if window_size > 0u32 && kv_len > (window_size as usize) {
        kv_len - (window_size as usize)
    } else {
        0usize
    };
    let win_len = kv_len - t_win_start;
    let splits_u = n_splits as usize;
    let scale_words = (hd / 32usize).div_ceil(4usize);

    let chunk = win_len.div_ceil(splits_u);
    let t_start = (t_win_start + sp * chunk).min(kv_len);
    let t_end = (t_start + chunk).min(kv_len);

    let q_base = (b * nh + h) * hd;
    let mut sh_q = Shared::<[f32]>::new_slice(512usize);
    let mut sh_acc = Shared::<[f32]>::new_slice(512usize);
    let mut d = tid;
    while d < hd {
        sh_q[d] = q_rot[q_base + d];
        sh_acc[d] = 0.0f32;
        d += pdim;
    }

    let mut m_i = f32::new(-1.0e30_f32);
    let mut l_i = f32::new(0.0f32);
    if has_sinks && sp == 0usize {
        m_i = sinks[h];
        l_i = f32::new(1.0f32);
    }

    for t in t_start..t_end {
        let blk_idx = t / (block_size as usize);
        let slot = t % (block_size as usize);
        let phys_blk = block_table[blk_idx] as usize;
        let row_base =
            ((phys_blk * (block_size as usize) + slot) * nkv + kv_h) * (row_stride_u32 as usize);

        let mut local_dot = 0.0f32;
        let mut dk = tid;
        while dk < hd {
            local_dot += sh_q[dk] * read_kv_q4h_elem(k_cache, row_base, scale_words, dk);
            dk += pdim;
        }

        let score = plane_sum(local_dot) * scale;
        let m_new = f32::max(m_i, score);
        let alpha = f32::exp(m_i - m_new);
        let p = f32::exp(score - m_new);

        let mut dv = tid;
        while dv < hd {
            sh_acc[dv] =
                sh_acc[dv] * alpha + p * read_kv_q4h_elem(v_cache, row_base, scale_words, dv);
            dv += pdim;
        }
        l_i = l_i * alpha + p;
        m_i = m_new;
    }

    let bh = b * nh + h;
    let out_base = (bh * splits_u + sp) * hd;
    let mut dw = tid;
    while dw < hd {
        partial_out[out_base + dw] = sh_acc[dw];
        dw += pdim;
    }
    if tid == 0usize {
        let ml_base = (bh * splits_u + sp) * 2usize;
        partial_ml[ml_base] = m_i;
        partial_ml[ml_base + 1usize] = l_i;
    }
}

/// Flash-Decoding reduction across `n_splits` partials (supports `head_dim` up to 512).
#[cube(launch_unchecked)]
fn flash_attention_kv_q4h_reduce_kernel(
    partial_out: &[f32],
    partial_ml: &[f32],
    out: &mut [f32],
    n_heads: u32,
    head_dim: u32,
    n_splits: u32,
) {
    let b = CUBE_POS_X as usize;
    let h = CUBE_POS_Y as usize;
    let tid = UNIT_POS_X as usize;
    let pdim = CUBE_DIM_X as usize;
    let hd = head_dim as usize;
    let nh = n_heads as usize;
    let splits_u = n_splits as usize;
    let bh = b * nh + h;

    let mut m_max = f32::new(-1.0e30_f32);
    for sp in 0..splits_u {
        let ml_base = (bh * splits_u + sp) * 2usize;
        let l_sp = partial_ml[ml_base + 1usize];
        if l_sp > 0.0f32 {
            m_max = f32::max(m_max, partial_ml[ml_base]);
        }
    }

    let mut sum_l = 0.0f32;
    for sp in 0..splits_u {
        let ml_base = (bh * splits_u + sp) * 2usize;
        let m_sp = partial_ml[ml_base];
        let l_sp = partial_ml[ml_base + 1usize];
        if l_sp > 0.0f32 {
            sum_l += f32::exp(m_sp - m_max) * l_sp;
        }
    }

    let o_base = bh * hd;
    let inv_l = 1.0f32 / sum_l;
    let mut d = tid;
    while d < hd {
        let mut acc = 0.0f32;
        for sp in 0..splits_u {
            let ml_base = (bh * splits_u + sp) * 2usize;
            let m_sp = partial_ml[ml_base];
            let l_sp = partial_ml[ml_base + 1usize];
            if l_sp > 0.0f32 {
                let w = f32::exp(m_sp - m_max);
                let p_base = (bh * splits_u + sp) * hd;
                acc += w * partial_out[p_base + d];
            }
        }
        out[o_base + d] = acc * inv_l;
        d += pdim;
    }
}

#[allow(clippy::too_many_arguments)]
pub fn flash_attention_kv_q4h_split(
    dev: &UmaDevice,
    q_rot: &GpuBuffer,
    block_table: &GpuBuffer,
    k_cache: &GpuBuffer,
    v_cache: &GpuBuffer,
    partial_out: &GpuBuffer,
    partial_ml: &GpuBuffer,
    out_rot: &GpuBuffer,
    batch: usize,
    pos_start: usize,
    n_heads: usize,
    n_kv_heads: usize,
    head_dim: usize,
    block_size: usize,
    row_stride_u32: usize,
    scale: f32,
    n_splits: usize,
) {
    let cube_dim = dev.profile.plane_dim.max(32);
    if head_dim == 128 && cube_dim == 32 && n_heads.is_multiple_of(n_kv_heads) {
        let gqa = n_heads / n_kv_heads;
        let gqa_grp = if gqa.is_multiple_of(4) {
            4usize
        } else if gqa.is_multiple_of(2) {
            2usize
        } else {
            1usize
        };
        unsafe {
            flash_attention_kv_q4h_split_hd128_gqa_kernel::launch_unchecked(
                &dev.client,
                CubeCount::Static(batch as u32, (n_heads / gqa_grp) as u32, n_splits as u32),
                CubeDim::new_1d(cube_dim),
                q_rot.as_arg(),
                block_table.as_arg(),
                k_cache.as_arg(),
                v_cache.as_arg(),
                q_rot.as_arg(),
                partial_out.as_arg(),
                partial_ml.as_arg(),
                pos_start as u32,
                n_heads as u32,
                n_kv_heads as u32,
                block_size as u32,
                row_stride_u32 as u32,
                0u32,
                scale,
                n_splits as u32,
                gqa_grp,
                false,
            );
            flash_attention_kv_q4h_reduce_kernel::launch_unchecked(
                &dev.client,
                CubeCount::Static(batch as u32, n_heads as u32, 1),
                CubeDim::new_1d(cube_dim),
                partial_out.as_arg(),
                partial_ml.as_arg(),
                out_rot.as_arg(),
                n_heads as u32,
                head_dim as u32,
                n_splits as u32,
            );
        }
        dev.record_launch();
        dev.record_launch();
        return;
    }
    unsafe {
        flash_attention_kv_q4h_split_kernel::launch_unchecked(
            &dev.client,
            CubeCount::Static(batch as u32, n_heads as u32, n_splits as u32),
            CubeDim::new_1d(cube_dim),
            q_rot.as_arg(),
            block_table.as_arg(),
            k_cache.as_arg(),
            v_cache.as_arg(),
            q_rot.as_arg(),
            partial_out.as_arg(),
            partial_ml.as_arg(),
            pos_start as u32,
            n_heads as u32,
            n_kv_heads as u32,
            head_dim as u32,
            block_size as u32,
            row_stride_u32 as u32,
            0u32,
            scale,
            n_splits as u32,
            false,
        );
        flash_attention_kv_q4h_reduce_kernel::launch_unchecked(
            &dev.client,
            CubeCount::Static(batch as u32, n_heads as u32, 1),
            CubeDim::new_1d(cube_dim),
            partial_out.as_arg(),
            partial_ml.as_arg(),
            out_rot.as_arg(),
            n_heads as u32,
            head_dim as u32,
            n_splits as u32,
        );
    }
    dev.record_launch();
    dev.record_launch();
}

/// Tiled hardware WMMA (`16x16x16` `f16 -> f32`) online-softmax causal prefill attention over `KV_Q4_H` (`head_dim == 128`).
/// Grid: `(batch.div_ceil(32), n_heads, 1)`, CubeDim: `128` (4 wave32s, 32 queries x 32 KV blocks).
#[allow(clippy::too_many_arguments)]
#[cube(launch_unchecked)]
fn flash_attention_kv_q4h_prefill_wmma_kernel(
    q_rot: &[f32],
    block_table: &[u32],
    k_cache: &[u32],
    v_cache: &[u32],
    out: &mut [f32],
    pos_start: u32,
    n_heads: u32,
    n_kv_heads: u32,
    block_size: u32,
    row_stride_u32: u32,
    scale: f32,
    batch: u32,
) {
    let tid = UNIT_POS_X as usize;
    let p = tid / 32usize;
    let lane = tid % 32usize;
    let b_base = (CUBE_POS_X as usize) * 32usize;
    let h = CUBE_POS_Y as usize;

    let nh = n_heads as usize;
    let nkv = n_kv_heads as usize;
    let kv_h = h / (nh / nkv);
    let bs = block_size as usize;
    let rstride = row_stride_u32 as usize;
    let batch_u = batch as usize;
    let pos_s = pos_start as usize;

    let mut sh_q = Shared::<[f16]>::new_slice(32usize * 136usize);
    // Reused as K[32 x 136] for Q@K^T, then V^T[128 x 40] for P@V.
    let mut sh_kv = Shared::<[f16]>::new_slice(128usize * 40usize);
    let mut sh_o = Shared::<[f32]>::new_slice(32usize * 128usize);
    let mut sh_s = Shared::<[f32]>::new_slice(32usize * 32usize);
    let mut sh_p = Shared::<[f16]>::new_slice(32usize * 32usize);
    let mut sh_tmp = Shared::<[f32]>::new_slice(4usize * 256usize);
    let mut sh_m = Shared::<[f32]>::new_slice(32usize);
    let mut sh_l = Shared::<[f32]>::new_slice(32usize);
    let mut sh_alpha = Shared::<[f32]>::new_slice(32usize);

    // Load Q[32 x 128] into sh_q (f16) and initialize sh_o = 0.
    // 128 threads -> 32 elements per thread across 32 * 128 = 4096 elements.
    #[unroll]
    for e in 0..32usize {
        let idx = e * 128usize + tid;
        let qr = idx / 128usize;
        let qd = idx % 128usize;
        let gb = b_base + qr;
        sh_q[qr * 136usize + qd] = if gb < batch_u {
            f16::cast_from(q_rot[(gb * nh + h) * 128usize + qd])
        } else {
            f16::new(0.0f32)
        };
        sh_o[idx] = 0.0f32;
    }
    if tid < 32usize {
        sh_m[tid] = f32::new(-1.0e30_f32);
        sh_l[tid] = 0.0f32;
    }
    sync_cube();

    let max_b = if b_base + 31usize < batch_u {
        b_base + 31usize
    } else {
        batch_u - 1usize
    };
    let max_kv = pos_s + max_b + 1usize;

    let qm = p / 2usize;
    let kn = p % 2usize;
    let dn_grp = p % 2usize;
    let mut a_mat = unsafe {
        cmma::Matrix::<f16>::uninitialized(
            MatrixIdent::A,
            16usize,
            16usize,
            16usize,
            MatrixLayout::RowMajor,
        )
    };
    let mut b_mat = unsafe {
        cmma::Matrix::<f16>::uninitialized(
            MatrixIdent::B,
            16usize,
            16usize,
            16usize,
            MatrixLayout::ColMajor,
        )
    };

    // Thread mapping for dequantizing 32 KV_Q4_H rows (16 rows/pass, 8 threads/row):
    // blk = sub / 2 (0..4, 32 elems/blk), pair = sub % 2 (0..2, 2 packed u32 words -> 16 elems).
    let kv_r_in = tid / 8usize;
    let kv_sub = tid % 8usize;
    let kv_blk = kv_sub / 2usize;
    let kv_pair = kv_sub % 2usize;
    let kv_sc_shift = (kv_blk * 8usize) as u32;
    let kv_w_base = 1usize + kv_blk * 4usize + kv_pair * 2usize;
    let kv_d_lo = kv_blk * 32usize + kv_pair * 8usize;
    let kv_d_hi = kv_blk * 32usize + 16usize + kv_pair * 8usize;

    let mut t_base = 0usize;
    while t_base < max_kv {
        // 1. Cooperatively dequantize K[32 x 128] into sh_kv[tk * 136 + d].
        #[unroll]
        for pass in 0..2usize {
            let tk = pass * 16usize + kv_r_in;
            let kv_pos = t_base + tk;
            let sh_row = tk * 136usize;
            if kv_pos < max_kv {
                let blk_idx = kv_pos / bs;
                let slot = kv_pos % bs;
                let phys_blk = block_table[blk_idx] as usize;
                let row_base = ((phys_blk * bs + slot) * nkv + kv_h) * rstride;
                let s = unpack_ue5m3(k_cache[row_base] >> kv_sc_shift);
                let bias_s = -8.0f32 * s;
                #[unroll]
                for wi in 0..2usize {
                    let word = k_cache[row_base + kv_w_base + wi];
                    #[unroll]
                    for bi in 0..4usize {
                        let byte = (word >> ((bi * 8usize) as u32)) & 0xFFu32;
                        let nib_l = byte & 0x0Fu32;
                        let nib_h = byte >> 4u32;
                        let e_off = wi * 4usize + bi;
                        sh_kv[sh_row + kv_d_lo + e_off] =
                            f16::cast_from(s * u4_to_f32_magic(nib_l) + bias_s);
                        sh_kv[sh_row + kv_d_hi + e_off] =
                            f16::cast_from(s * u4_to_f32_magic(nib_h) + bias_s);
                    }
                }
            } else {
                let z = f16::new(0.0f32);
                #[unroll]
                for e in 0..8usize {
                    sh_kv[sh_row + kv_d_lo + e] = z;
                    sh_kv[sh_row + kv_d_hi + e] = z;
                }
            }
        }
        sync_cube();

        // 2. Scores S = (Q @ K^T) * scale -> sh_s[32 x 32].
        let c_s = cmma::Matrix::<f32>::from_value(
            MatrixIdent::Accumulator,
            16usize,
            16usize,
            16usize,
            MatrixLayout::Undefined,
            0.0f32,
        );
        #[unroll]
        for d_sub in 0..8usize {
            let d_off = d_sub * 16usize;
            cmma::load(
                &mut a_mat,
                sh_q.slice((qm * 16usize) * 136usize + d_off, 32usize * 136usize),
                136u32,
            );
            cmma::load(
                &mut b_mat,
                sh_kv.slice((kn * 16usize) * 136usize + d_off, 32usize * 136usize),
                136u32,
            );
            cmma::execute(&a_mat, &b_mat, &c_s, &c_s);
        }
        let tmp_base = p * 256usize;
        cmma::store(
            sh_tmp.slice_mut(tmp_base, tmp_base + 256usize),
            &c_s,
            16u32,
            MatrixLayout::RowMajor,
        );
        sync_plane();
        #[unroll]
        for e in 0..8usize {
            let idx = lane + e * 32usize;
            let sr = qm * 16usize + (idx / 16usize);
            let sc = kn * 16usize + (idx % 16usize);
            sh_s[sr * 32usize + sc] = sh_tmp[tmp_base + idx] * scale;
        }
        sync_cube();

        // 3. Causal online softmax per Q row (threads 0..32).
        if tid < 32usize {
            let r = tid;
            let gb = b_base + r;
            let row_valid = gb < batch_u;
            let pos_q = pos_s + gb;
            let s_row = r * 32usize;
            let mut m_tile = f32::new(-1.0e30_f32);
            #[unroll]
            for j in 0..32usize {
                let kv_pos = t_base + j;
                let ok = row_valid && (kv_pos < max_kv) && (kv_pos <= pos_q);
                let val = select(ok, sh_s[s_row + j], f32::new(-1.0e30_f32));
                m_tile = f32::max(m_tile, val);
            }
            let m_old = sh_m[r];
            let m_new = f32::max(m_old, m_tile);
            let old_valid = m_old > -1.0e29_f32;
            let alpha = select(old_valid, f32::exp(m_old - m_new), 0.0f32);
            sh_alpha[r] = alpha;

            let m_new_valid = m_new > -1.0e29_f32;
            let mut l_tile = 0.0f32;
            #[unroll]
            for j in 0..32usize {
                let kv_pos = t_base + j;
                let ok = row_valid && m_new_valid && (kv_pos < max_kv) && (kv_pos <= pos_q);
                let p_val = select(ok, f32::exp(sh_s[s_row + j] - m_new), 0.0f32);
                sh_p[s_row + j] = f16::cast_from(p_val);
                l_tile += p_val;
            }
            sh_m[r] = m_new;
            sh_l[r] = sh_l[r] * alpha + l_tile;
        }
        sync_cube();

        // 4. Rescale sh_o by alpha AND dequantize V transposed into sh_kv[d * 40 + tk].
        #[unroll]
        for e in 0..32usize {
            let idx = e * 128usize + tid;
            let qr = idx / 128usize;
            sh_o[idx] = sh_o[idx] * sh_alpha[qr];
        }
        #[unroll]
        for pass in 0..2usize {
            let tk = pass * 16usize + kv_r_in;
            let kv_pos = t_base + tk;
            if kv_pos < max_kv {
                let blk_idx = kv_pos / bs;
                let slot = kv_pos % bs;
                let phys_blk = block_table[blk_idx] as usize;
                let row_base = ((phys_blk * bs + slot) * nkv + kv_h) * rstride;
                let s = unpack_ue5m3(v_cache[row_base] >> kv_sc_shift);
                let bias_s = -8.0f32 * s;
                #[unroll]
                for wi in 0..2usize {
                    let word = v_cache[row_base + kv_w_base + wi];
                    #[unroll]
                    for bi in 0..4usize {
                        let byte = (word >> ((bi * 8usize) as u32)) & 0xFFu32;
                        let nib_l = byte & 0x0Fu32;
                        let nib_h = byte >> 4u32;
                        let e_off = wi * 4usize + bi;
                        sh_kv[(kv_d_lo + e_off) * 40usize + tk] =
                            f16::cast_from(s * u4_to_f32_magic(nib_l) + bias_s);
                        sh_kv[(kv_d_hi + e_off) * 40usize + tk] =
                            f16::cast_from(s * u4_to_f32_magic(nib_h) + bias_s);
                    }
                }
            } else {
                let z = f16::new(0.0f32);
                #[unroll]
                for e in 0..8usize {
                    sh_kv[(kv_d_lo + e) * 40usize + tk] = z;
                    sh_kv[(kv_d_hi + e) * 40usize + tk] = z;
                }
            }
        }
        sync_cube();

        // 5. Accumulate O += P[32 x 32] @ V[32 x 128].
        // p=0,1 handle qm=0 (rows 0..16), p=2,3 handle qm=1 (rows 16..32);
        // dn_grp=0 handles d=0..64, dn_grp=1 handles d=64..128 across 4 d_sub chunks of 16.
        #[unroll]
        for d_sub in 0..4usize {
            let d0 = dn_grp * 64usize + d_sub * 16usize;
            let c_o = cmma::Matrix::<f32>::from_value(
                MatrixIdent::Accumulator,
                16usize,
                16usize,
                16usize,
                MatrixLayout::Undefined,
                0.0f32,
            );
            #[unroll]
            for k_sub in 0..2usize {
                let k_off = k_sub * 16usize;
                cmma::load(
                    &mut a_mat,
                    sh_p.slice((qm * 16usize) * 32usize + k_off, 32usize * 32usize),
                    32u32,
                );
                cmma::load(
                    &mut b_mat,
                    sh_kv.slice(d0 * 40usize + k_off, 128usize * 40usize),
                    40u32,
                );
                cmma::execute(&a_mat, &b_mat, &c_o, &c_o);
            }
            cmma::store(
                sh_tmp.slice_mut(tmp_base, tmp_base + 256usize),
                &c_o,
                16u32,
                MatrixLayout::RowMajor,
            );
            sync_plane();
            #[unroll]
            for e in 0..8usize {
                let idx = lane + e * 32usize;
                let orow = qm * 16usize + (idx / 16usize);
                let ocol = d0 + (idx % 16usize);
                sh_o[orow * 128usize + ocol] += sh_tmp[tmp_base + idx];
            }
        }
        sync_cube();

        t_base += 32usize;
    }

    // 6. Normalize sh_o / sh_l and store out[(b_base + r) * nh * 128 + h * 128 + d].
    #[unroll]
    for e in 0..32usize {
        let idx = e * 128usize + tid;
        let qr = idx / 128usize;
        let qd = idx % 128usize;
        let gb = b_base + qr;
        if gb < batch_u {
            let inv_l = 1.0f32 / sh_l[qr];
            out[(gb * nh + h) * 128usize + qd] = sh_o[idx] * inv_l;
        }
    }
}

#[allow(clippy::too_many_arguments)]
pub fn flash_attention_kv_q4h(
    dev: &UmaDevice,
    q_rot: &GpuBuffer,
    block_table: &GpuBuffer,
    k_cache: &GpuBuffer,
    v_cache: &GpuBuffer,
    out_rot: &GpuBuffer,
    batch: usize,
    pos_start: usize,
    n_heads: usize,
    n_kv_heads: usize,
    head_dim: usize,
    block_size: usize,
    row_stride_u32: usize,
    scale: f32,
) {
    flash_attention_kv_q4h_ex(
        dev,
        q_rot,
        block_table,
        k_cache,
        v_cache,
        out_rot,
        None,
        None,
        batch,
        pos_start,
        n_heads,
        n_kv_heads,
        head_dim,
        block_size,
        row_stride_u32,
        scale,
        0,
        None,
    );
}

/// Extended `KV_Q4_H` FlashAttention dispatch supporting sliding window (`window_size`),
/// attention `sinks`, all `head_dim` multiples of 32 up to 512, WMMA prefill (`head_dim == 128`),
/// and zero-allocation Split-K Flash-Decoding when `partial_out` + `partial_ml` scratch buffers are supplied.
#[allow(clippy::too_many_arguments)]
pub fn flash_attention_kv_q4h_ex(
    dev: &UmaDevice,
    q_rot: &GpuBuffer,
    block_table: &GpuBuffer,
    k_cache: &GpuBuffer,
    v_cache: &GpuBuffer,
    out_rot: &GpuBuffer,
    partial_out: Option<&GpuBuffer>,
    partial_ml: Option<&GpuBuffer>,
    batch: usize,
    pos_start: usize,
    n_heads: usize,
    n_kv_heads: usize,
    head_dim: usize,
    block_size: usize,
    row_stride_u32: usize,
    scale: f32,
    window_size: usize,
    sinks: Option<&GpuBuffer>,
) {
    if batch >= 16
        && head_dim == 128
        && window_size == 0
        && sinks.is_none()
        && dev.supports_cmma_f16_f32
        && dev.profile.plane_dim == 32
    {
        unsafe {
            flash_attention_kv_q4h_prefill_wmma_kernel::launch_unchecked(
                &dev.client,
                CubeCount::Static(batch.div_ceil(32) as u32, n_heads as u32, 1),
                CubeDim::new_1d(128),
                q_rot.as_arg(),
                block_table.as_arg(),
                k_cache.as_arg(),
                v_cache.as_arg(),
                out_rot.as_arg(),
                pos_start as u32,
                n_heads as u32,
                n_kv_heads as u32,
                block_size as u32,
                row_stride_u32 as u32,
                scale,
                batch as u32,
            );
        }
        dev.record_launch();
        return;
    }

    let cube_dim = dev.profile.plane_dim.max(32);
    let win_len = if window_size > 0 {
        (pos_start + 1).min(window_size)
    } else {
        pos_start + 1
    };
    if batch == 1
        && win_len >= 128
        && let (Some(p_out), Some(p_ml)) = (partial_out, partial_ml)
    {
        let out_per_split = n_heads * head_dim;
        let ml_per_split = n_heads * 2;
        if out_per_split > 0 && ml_per_split > 0 {
            let max_out_splits = p_out.len / out_per_split;
            let max_ml_splits = p_ml.len / ml_per_split;
            let n_splits = (win_len / 64)
                .min(16)
                .min(max_out_splits)
                .min(max_ml_splits);
            if n_splits >= 2 {
                let sink_buf = sinks.unwrap_or(q_rot);
                let has_sinks = sinks.is_some();
                if head_dim == 128 && cube_dim == 32 && n_heads.is_multiple_of(n_kv_heads) {
                    let gqa = n_heads / n_kv_heads;
                    let gqa_grp = if gqa.is_multiple_of(4) {
                        4usize
                    } else if gqa.is_multiple_of(2) {
                        2usize
                    } else {
                        1usize
                    };
                    unsafe {
                        flash_attention_kv_q4h_split_hd128_gqa_kernel::launch_unchecked(
                            &dev.client,
                            CubeCount::Static(
                                batch as u32,
                                (n_heads / gqa_grp) as u32,
                                n_splits as u32,
                            ),
                            CubeDim::new_1d(cube_dim),
                            q_rot.as_arg(),
                            block_table.as_arg(),
                            k_cache.as_arg(),
                            v_cache.as_arg(),
                            sink_buf.as_arg(),
                            p_out.as_arg(),
                            p_ml.as_arg(),
                            pos_start as u32,
                            n_heads as u32,
                            n_kv_heads as u32,
                            block_size as u32,
                            row_stride_u32 as u32,
                            window_size as u32,
                            scale,
                            n_splits as u32,
                            gqa_grp,
                            has_sinks,
                        );
                        flash_attention_kv_q4h_reduce_kernel::launch_unchecked(
                            &dev.client,
                            CubeCount::Static(batch as u32, n_heads as u32, 1),
                            CubeDim::new_1d(cube_dim),
                            p_out.as_arg(),
                            p_ml.as_arg(),
                            out_rot.as_arg(),
                            n_heads as u32,
                            head_dim as u32,
                            n_splits as u32,
                        );
                    }
                    dev.record_launch();
                    dev.record_launch();
                    return;
                }
                unsafe {
                    flash_attention_kv_q4h_split_kernel::launch_unchecked(
                        &dev.client,
                        CubeCount::Static(batch as u32, n_heads as u32, n_splits as u32),
                        CubeDim::new_1d(cube_dim),
                        q_rot.as_arg(),
                        block_table.as_arg(),
                        k_cache.as_arg(),
                        v_cache.as_arg(),
                        sink_buf.as_arg(),
                        p_out.as_arg(),
                        p_ml.as_arg(),
                        pos_start as u32,
                        n_heads as u32,
                        n_kv_heads as u32,
                        head_dim as u32,
                        block_size as u32,
                        row_stride_u32 as u32,
                        window_size as u32,
                        scale,
                        n_splits as u32,
                        has_sinks,
                    );
                    flash_attention_kv_q4h_reduce_kernel::launch_unchecked(
                        &dev.client,
                        CubeCount::Static(batch as u32, n_heads as u32, 1),
                        CubeDim::new_1d(cube_dim),
                        p_out.as_arg(),
                        p_ml.as_arg(),
                        out_rot.as_arg(),
                        n_heads as u32,
                        head_dim as u32,
                        n_splits as u32,
                    );
                }
                dev.record_launch();
                dev.record_launch();
                return;
            }
        }
    }

    let sink_buf = sinks.unwrap_or(q_rot);
    let has_sinks = sinks.is_some();
    unsafe {
        flash_attention_kv_q4h_kernel::launch_unchecked(
            &dev.client,
            CubeCount::Static(batch as u32, n_heads as u32, 1),
            CubeDim::new_1d(cube_dim),
            q_rot.as_arg(),
            block_table.as_arg(),
            k_cache.as_arg(),
            v_cache.as_arg(),
            sink_buf.as_arg(),
            out_rot.as_arg(),
            pos_start as u32,
            n_heads as u32,
            n_kv_heads as u32,
            head_dim as u32,
            block_size as u32,
            row_stride_u32 as u32,
            window_size as u32,
            scale,
            has_sinks,
        );
    }
    dev.record_launch();
}

// ============================================================================
// Step 4 Kernels: FWHT Dispatch, BF16, U3_TMAC_64, U2_TMAC, Prefill GEMMs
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

/// Batched BF16 packed GEMM/GEMV (`weights [rows, cols/2] u32`), tiling `4` batch tokens per Z cube.
#[cube(launch_unchecked)]
fn gemm_bf16_tile4_kernel(
    w: &[u32],
    x: &[f32],
    out: &mut [f32],
    rows: u32,
    cols: u32,
    cubes_x: u32,
    batch: u32,
) {
    let cube_idx = (CUBE_POS_Y as usize) * (cubes_x as usize) + (CUBE_POS_X as usize);
    let plane_in_cube = (UNIT_POS_X as usize) / (PLANE_DIM as usize);
    let planes_per_cube = (CUBE_DIM_X as usize) / (PLANE_DIM as usize);
    let plane_id = cube_idx * planes_per_cube + plane_in_cube;

    let row0 = plane_id * 4usize;
    let lane = UNIT_POS_PLANE as usize;
    let stride = PLANE_DIM as usize;
    let cols_u = cols as usize;
    let half_cols = cols_u / 2usize;
    let rows_u = rows as usize;
    let t0 = (CUBE_POS_Z as usize) * 4usize;
    let batch_u = batch as usize;
    let active_t = (batch_u - t0).min(4usize);

    let mut acc0 = Array::<f32>::new(MAX_VERIFY_BATCH);
    let mut acc1 = Array::<f32>::new(MAX_VERIFY_BATCH);
    let mut acc2 = Array::<f32>::new(MAX_VERIFY_BATCH);
    let mut acc3 = Array::<f32>::new(MAX_VERIFY_BATCH);

    if row0 < rows_u {
        let r0_off = row0 * half_cols;
        let r1_off = (row0 + 1usize).min(rows_u - 1usize) * half_cols;
        let r2_off = (row0 + 2usize).min(rows_u - 1usize) * half_cols;
        let r3_off = (row0 + 3usize).min(rows_u - 1usize) * half_cols;

        let mut p = lane;
        while p < half_cols {
            let w0 = w[r0_off + p];
            let w1 = w[r1_off + p];
            let w2 = w[r2_off + p];
            let w3 = w[r3_off + p];
            let f0_lo = unpack_bf16_lo(w0);
            let f0_hi = unpack_bf16_hi(w0);
            let f1_lo = unpack_bf16_lo(w1);
            let f1_hi = unpack_bf16_hi(w1);
            let f2_lo = unpack_bf16_lo(w2);
            let f2_hi = unpack_bf16_hi(w2);
            let f3_lo = unpack_bf16_lo(w3);
            let f3_hi = unpack_bf16_hi(w3);
            let k0 = p * 2usize;

            for bt in 0..active_t {
                let xb = (t0 + bt) * cols_u + k0;
                let xv0 = x[xb];
                let xv1 = x[xb + 1usize];
                acc0[bt] = acc0[bt] + f0_lo * xv0 + f0_hi * xv1;
                acc1[bt] = acc1[bt] + f1_lo * xv0 + f1_hi * xv1;
                acc2[bt] = acc2[bt] + f2_lo * xv0 + f2_hi * xv1;
                acc3[bt] = acc3[bt] + f3_lo * xv0 + f3_hi * xv1;
            }
            p += stride;
        }
    }

    for bt in 0..active_t {
        let s0 = plane_sum(acc0[bt]);
        let s1 = plane_sum(acc1[bt]);
        let s2 = plane_sum(acc2[bt]);
        let s3 = plane_sum(acc3[bt]);
        if UNIT_POS_PLANE == 0u32 {
            let ob = (t0 + bt) * rows_u + row0;
            if row0 < rows_u {
                out[ob] = s0;
            }
            if row0 + 1usize < rows_u {
                out[ob + 1usize] = s1;
            }
            if row0 + 2usize < rows_u {
                out[ob + 2usize] = s2;
            }
            if row0 + 3usize < rows_u {
                out[ob + 3usize] = s3;
            }
        }
    }
}

/// Spill-free single-token **BF16** GEMV (`batch == 1`) with 4 rows/wave and `128-bit` vec4 loads.
#[cube(launch_unchecked)]
fn gemv_bf16_row4_vec4_kernel(
    w: &[Vector<u32, Const<4>>],
    x: &[Vector<f32, Const<4>>],
    out: &mut [f32],
    rows: u32,
    cols: u32,
    cubes_x: u32,
) {
    let cube_idx = (CUBE_POS_Y as usize) * (cubes_x as usize) + (CUBE_POS_X as usize);
    let plane_in_cube = (UNIT_POS_X as usize) / (PLANE_DIM as usize);
    let planes_per_cube = (CUBE_DIM_X as usize) / (PLANE_DIM as usize);
    let plane_id = cube_idx * planes_per_cube + plane_in_cube;

    let row0 = plane_id * 4usize;
    let lane = UNIT_POS_PLANE as usize;
    let stride = PLANE_DIM as usize;
    let cols_u = cols as usize;
    let rows_u = rows as usize;
    let bpr = cols_u / 8usize;

    let mut acc0 = 0.0f32;
    let mut acc1 = 0.0f32;
    let mut acc2 = 0.0f32;
    let mut acc3 = 0.0f32;

    if row0 < rows_u {
        let r1 = if row0 + 1usize < rows_u {
            row0 + 1usize
        } else {
            row0
        };
        let r2 = if row0 + 2usize < rows_u {
            row0 + 2usize
        } else {
            row0
        };
        let r3 = if row0 + 3usize < rows_u {
            row0 + 3usize
        } else {
            row0
        };
        let o0 = row0 * bpr;
        let o1 = r1 * bpr;
        let o2 = r2 * bpr;
        let o3 = r3 * bpr;

        let mut blk = lane;
        while blk < bpr {
            let xv0 = x[blk * 2usize];
            let xv1 = x[blk * 2usize + 1usize];
            let xf0 = xv0.extract(0usize);
            let xf1 = xv0.extract(1usize);
            let xf2 = xv0.extract(2usize);
            let xf3 = xv0.extract(3usize);
            let xf4 = xv1.extract(0usize);
            let xf5 = xv1.extract(1usize);
            let xf6 = xv1.extract(2usize);
            let xf7 = xv1.extract(3usize);

            let wv0 = w[o0 + blk];
            let w00 = wv0.extract(0usize);
            let w01 = wv0.extract(1usize);
            let w02 = wv0.extract(2usize);
            let w03 = wv0.extract(3usize);
            acc0 += unpack_bf16_lo(w00) * xf0
                + unpack_bf16_hi(w00) * xf1
                + unpack_bf16_lo(w01) * xf2
                + unpack_bf16_hi(w01) * xf3
                + unpack_bf16_lo(w02) * xf4
                + unpack_bf16_hi(w02) * xf5
                + unpack_bf16_lo(w03) * xf6
                + unpack_bf16_hi(w03) * xf7;

            let wv1 = w[o1 + blk];
            let w10 = wv1.extract(0usize);
            let w11 = wv1.extract(1usize);
            let w12 = wv1.extract(2usize);
            let w13 = wv1.extract(3usize);
            acc1 += unpack_bf16_lo(w10) * xf0
                + unpack_bf16_hi(w10) * xf1
                + unpack_bf16_lo(w11) * xf2
                + unpack_bf16_hi(w11) * xf3
                + unpack_bf16_lo(w12) * xf4
                + unpack_bf16_hi(w12) * xf5
                + unpack_bf16_lo(w13) * xf6
                + unpack_bf16_hi(w13) * xf7;

            let wv2 = w[o2 + blk];
            let w20 = wv2.extract(0usize);
            let w21 = wv2.extract(1usize);
            let w22 = wv2.extract(2usize);
            let w23 = wv2.extract(3usize);
            acc2 += unpack_bf16_lo(w20) * xf0
                + unpack_bf16_hi(w20) * xf1
                + unpack_bf16_lo(w21) * xf2
                + unpack_bf16_hi(w21) * xf3
                + unpack_bf16_lo(w22) * xf4
                + unpack_bf16_hi(w22) * xf5
                + unpack_bf16_lo(w23) * xf6
                + unpack_bf16_hi(w23) * xf7;

            let wv3 = w[o3 + blk];
            let w30 = wv3.extract(0usize);
            let w31 = wv3.extract(1usize);
            let w32 = wv3.extract(2usize);
            let w33 = wv3.extract(3usize);
            acc3 += unpack_bf16_lo(w30) * xf0
                + unpack_bf16_hi(w30) * xf1
                + unpack_bf16_lo(w31) * xf2
                + unpack_bf16_hi(w31) * xf3
                + unpack_bf16_lo(w32) * xf4
                + unpack_bf16_hi(w32) * xf5
                + unpack_bf16_lo(w33) * xf6
                + unpack_bf16_hi(w33) * xf7;

            blk += stride;
        }
    }

    let s0 = plane_sum(acc0);
    let s1 = plane_sum(acc1);
    let s2 = plane_sum(acc2);
    let s3 = plane_sum(acc3);
    if UNIT_POS_PLANE == 0u32 && row0 < rows_u {
        out[row0] = s0;
        if row0 + 1usize < rows_u {
            out[row0 + 1usize] = s1;
        }
        if row0 + 2usize < rows_u {
            out[row0 + 2usize] = s2;
        }
        if row0 + 3usize < rows_u {
            out[row0 + 3usize] = s3;
        }
    }
}

/// Hardware WMMA (`16x16x16` `f16 -> f32`) **BF16** GEMM (`64` tokens x `64` rows per WG).
#[cube(launch_unchecked)]
fn gemm_bf16_wmma_tile16_kernel(
    w: &[Vector<u32, Const<4>>],
    x: &[Vector<f32, Const<4>>],
    out: &mut [f32],
    rows: u32,
    cols: u32,
    batch: u32,
) {
    let tid = UNIT_POS_X as usize;
    let p = tid / 32usize;
    let lane = tid % 32usize;
    let n_tiles = CUBE_COUNT_X as usize;
    let swz = crate::gemm::swizzle_tile_packed();
    let r_base = (swz % n_tiles) * 64usize;
    let t_base = (swz / n_tiles) * 64usize;

    let rows_u = rows as usize;
    let cols_u = cols as usize;
    let batch_u = batch as usize;
    let bpr = cols_u / 32usize;
    let vec4_cols = cols_u / 4usize;
    let w_vec4_stride = cols_u / 8usize;

    let mut sh_x = Shared::<[f16]>::new_slice(64usize * 40usize);
    let mut sh_w = Shared::<[f16]>::new_slice(64usize * 40usize);
    let mut sh_out = Shared::<[f32]>::new_slice(4usize * 256usize);

    let wm = p / 2usize;
    let wn = p % 2usize;
    let c00 = cmma::Matrix::<f32>::from_value(
        MatrixIdent::Accumulator,
        16usize,
        16usize,
        16usize,
        MatrixLayout::Undefined,
        0.0f32,
    );
    let c01 = cmma::Matrix::<f32>::from_value(
        MatrixIdent::Accumulator,
        16usize,
        16usize,
        16usize,
        MatrixLayout::Undefined,
        0.0f32,
    );
    let c10 = cmma::Matrix::<f32>::from_value(
        MatrixIdent::Accumulator,
        16usize,
        16usize,
        16usize,
        MatrixLayout::Undefined,
        0.0f32,
    );
    let c11 = cmma::Matrix::<f32>::from_value(
        MatrixIdent::Accumulator,
        16usize,
        16usize,
        16usize,
        MatrixLayout::Undefined,
        0.0f32,
    );
    let mut a0 = unsafe {
        cmma::Matrix::<f16>::uninitialized(
            MatrixIdent::A,
            16usize,
            16usize,
            16usize,
            MatrixLayout::RowMajor,
        )
    };
    let mut a1 = unsafe {
        cmma::Matrix::<f16>::uninitialized(
            MatrixIdent::A,
            16usize,
            16usize,
            16usize,
            MatrixLayout::RowMajor,
        )
    };
    let mut b_mat = unsafe {
        cmma::Matrix::<f16>::uninitialized(
            MatrixIdent::B,
            16usize,
            16usize,
            16usize,
            MatrixLayout::ColMajor,
        )
    };

    let t_in_pass = tid / 8usize;
    let k_v = tid % 8usize;
    let r_loc = tid / 2usize;
    let half = tid % 2usize;
    let gr = r_base + r_loc;
    let row_valid = gr < rows_u;
    let row_vec4_base = if row_valid {
        gr * w_vec4_stride
    } else {
        0usize
    };
    let w_sh_off = r_loc * 40usize + half * 16usize;

    for blk in 0..bpr {
        #[unroll]
        for pass in 0..4usize {
            let t_loc = pass * 16usize + t_in_pass;
            let gt = t_base + t_loc;
            let tx_off = t_loc * 40usize + k_v * 4usize;
            if gt < batch_u {
                let xv = x[gt * vec4_cols + blk * 8usize + k_v];
                #[unroll]
                for c in 0..4usize {
                    sh_x[tx_off + c] = f16::cast_from(xv.extract(c));
                }
            } else {
                let z = f16::new(0.0f32);
                #[unroll]
                for c in 0..4usize {
                    sh_x[tx_off + c] = z;
                }
            }
        }

        if row_valid {
            #[unroll]
            for hv in 0..2usize {
                let wv = w[row_vec4_base + blk * 4usize + half * 2usize + hv];
                let sh_b = w_sh_off + hv * 8usize;
                #[unroll]
                for wi in 0..4usize {
                    let word = wv.extract(wi);
                    sh_w[sh_b + wi * 2usize] = f16::cast_from(unpack_bf16_lo(word));
                    sh_w[sh_b + wi * 2usize + 1usize] = f16::cast_from(unpack_bf16_hi(word));
                }
            }
        } else {
            let z = f16::new(0.0f32);
            #[unroll]
            for i in 0..16usize {
                sh_w[w_sh_off + i] = z;
            }
        }
        sync_cube();

        #[unroll]
        for k_sub in 0..2usize {
            let k_off = k_sub * 16usize;
            cmma::load(
                &mut a0,
                sh_x.slice((wm * 32usize) * 40usize + k_off, 2560usize),
                40u32,
            );
            cmma::load(
                &mut a1,
                sh_x.slice((wm * 32usize + 16usize) * 40usize + k_off, 2560usize),
                40u32,
            );
            cmma::load(
                &mut b_mat,
                sh_w.slice((wn * 32usize) * 40usize + k_off, 2560usize),
                40u32,
            );
            cmma::execute(&a0, &b_mat, &c00, &c00);
            cmma::execute(&a1, &b_mat, &c10, &c10);
            cmma::load(
                &mut b_mat,
                sh_w.slice((wn * 32usize + 16usize) * 40usize + k_off, 2560usize),
                40u32,
            );
            cmma::execute(&a0, &b_mat, &c01, &c01);
            cmma::execute(&a1, &b_mat, &c11, &c11);
        }
        sync_cube();
    }

    let sh_base = p * 256usize;
    let wt0 = t_base + wm * 32usize;
    let wt1 = wt0 + 16usize;
    let wr0 = r_base + wn * 32usize;
    let wr1 = wr0 + 16usize;

    cmma::store(
        sh_out.slice_mut(sh_base, sh_base + 256usize),
        &c00,
        16u32,
        MatrixLayout::RowMajor,
    );
    sync_plane();
    #[unroll]
    for e in 0..8usize {
        let idx = lane + e * 32usize;
        let ot = wt0 + (idx / 16usize);
        let orow = wr0 + (idx % 16usize);
        if ot < batch_u && orow < rows_u {
            out[ot * rows_u + orow] = sh_out[sh_base + idx];
        }
    }
    sync_plane();

    cmma::store(
        sh_out.slice_mut(sh_base, sh_base + 256usize),
        &c01,
        16u32,
        MatrixLayout::RowMajor,
    );
    sync_plane();
    #[unroll]
    for e in 0..8usize {
        let idx = lane + e * 32usize;
        let ot = wt0 + (idx / 16usize);
        let orow = wr1 + (idx % 16usize);
        if ot < batch_u && orow < rows_u {
            out[ot * rows_u + orow] = sh_out[sh_base + idx];
        }
    }
    sync_plane();

    cmma::store(
        sh_out.slice_mut(sh_base, sh_base + 256usize),
        &c10,
        16u32,
        MatrixLayout::RowMajor,
    );
    sync_plane();
    #[unroll]
    for e in 0..8usize {
        let idx = lane + e * 32usize;
        let ot = wt1 + (idx / 16usize);
        let orow = wr0 + (idx % 16usize);
        if ot < batch_u && orow < rows_u {
            out[ot * rows_u + orow] = sh_out[sh_base + idx];
        }
    }
    sync_plane();

    cmma::store(
        sh_out.slice_mut(sh_base, sh_base + 256usize),
        &c11,
        16u32,
        MatrixLayout::RowMajor,
    );
    sync_plane();
    #[unroll]
    for e in 0..8usize {
        let idx = lane + e * 32usize;
        let ot = wt1 + (idx / 16usize);
        let orow = wr1 + (idx % 16usize);
        if ot < batch_u && orow < rows_u {
            out[ot * rows_u + orow] = sh_out[sh_base + idx];
        }
    }
}

/// High-occupancy `32x32x64` WMMA (`12.8 KB` LDS -> 4 WGs/CU) for **BF16** small-row/small-grid GEMMs
/// (e.g. MSA Indexer `ik_proj`/`iq_proj`).
#[cube(launch_unchecked)]
fn gemm_bf16_wmma_tile32_k64_kernel(
    w: &[Vector<u32, Const<4>>],
    x: &[Vector<f32, Const<4>>],
    out: &mut [f32],
    rows: u32,
    cols: u32,
    batch: u32,
) {
    let tid = UNIT_POS_X as usize;
    let p = tid / 32usize;
    let lane = tid % 32usize;
    let n_tiles = CUBE_COUNT_X as usize;
    let swz = crate::gemm::swizzle_tile_packed();
    let r_base = (swz % n_tiles) * 32usize;
    let t_base = (swz / n_tiles) * 32usize;

    let rows_u = rows as usize;
    let cols_u = cols as usize;
    let batch_u = batch as usize;
    let bpr = cols_u / 32usize;
    let vec4_cols = cols_u / 4usize;
    let w_vec4_stride = cols_u / 8usize;

    let mut sh_x = Shared::<[f16]>::new_slice(32usize * 68usize);
    let mut sh_w = Shared::<[f16]>::new_slice(32usize * 68usize);
    let mut sh_out = Shared::<[f32]>::new_slice(4usize * 256usize);

    let wm = p / 2usize;
    let wn = p % 2usize;
    let c_mat = cmma::Matrix::<f32>::from_value(
        MatrixIdent::Accumulator,
        16usize,
        16usize,
        16usize,
        MatrixLayout::Undefined,
        0.0f32,
    );
    let mut a_mat = unsafe {
        cmma::Matrix::<f16>::uninitialized(
            MatrixIdent::A,
            16usize,
            16usize,
            16usize,
            MatrixLayout::RowMajor,
        )
    };
    let mut b_mat = unsafe {
        cmma::Matrix::<f16>::uninitialized(
            MatrixIdent::B,
            16usize,
            16usize,
            16usize,
            MatrixLayout::ColMajor,
        )
    };

    let t_in_pass = tid / 16usize;
    let k_v = tid % 16usize;
    let r_loc = tid / 4usize;
    let w_sub = tid % 4usize;
    let gr = r_base + r_loc;
    let row_valid = gr < rows_u;
    let row_vec4_base = if row_valid {
        gr * w_vec4_stride
    } else {
        0usize
    };
    let w_sh_off = r_loc * 68usize + w_sub * 16usize;

    let mut blk_base = 0usize;
    while blk_base < bpr {
        let x_vec_base = blk_base * 8usize + k_v;
        #[unroll]
        for pass in 0..4usize {
            let t_loc = pass * 8usize + t_in_pass;
            let gt = t_base + t_loc;
            let tx_off = t_loc * 68usize + k_v * 4usize;
            if gt < batch_u {
                let xv = x[gt * vec4_cols + x_vec_base];
                #[unroll]
                for c in 0..4usize {
                    sh_x[tx_off + c] = f16::cast_from(xv.extract(c));
                }
            } else {
                let z = f16::new(0.0f32);
                #[unroll]
                for c in 0..4usize {
                    sh_x[tx_off + c] = z;
                }
            }
        }

        if row_valid {
            let w_k_base = row_vec4_base + blk_base * 4usize + w_sub * 2usize;
            #[unroll]
            for hv in 0..2usize {
                let wv = w[w_k_base + hv];
                let sh_b = w_sh_off + hv * 8usize;
                #[unroll]
                for wi in 0..4usize {
                    let word = wv.extract(wi);
                    sh_w[sh_b + wi * 2usize] = f16::cast_from(unpack_bf16_lo(word));
                    sh_w[sh_b + wi * 2usize + 1usize] = f16::cast_from(unpack_bf16_hi(word));
                }
            }
        } else {
            let z = f16::new(0.0f32);
            #[unroll]
            for i in 0..16usize {
                sh_w[w_sh_off + i] = z;
            }
        }
        sync_cube();

        let x_m_base = (wm * 16usize) * 68usize;
        let w_n_base = (wn * 16usize) * 68usize;
        #[unroll]
        for k_sub in 0..4usize {
            let k_off = k_sub * 16usize;
            cmma::load(
                &mut a_mat,
                sh_x.slice(x_m_base + k_off, 32usize * 68usize),
                68u32,
            );
            cmma::load(
                &mut b_mat,
                sh_w.slice(w_n_base + k_off, 32usize * 68usize),
                68u32,
            );
            cmma::execute(&a_mat, &b_mat, &c_mat, &c_mat);
        }
        sync_cube();

        blk_base += 2usize;
    }

    let sh_base = p * 256usize;
    let wt0 = t_base + wm * 16usize;
    let wr0 = r_base + wn * 16usize;
    cmma::store(
        sh_out.slice_mut(sh_base, sh_base + 256usize),
        &c_mat,
        16u32,
        MatrixLayout::RowMajor,
    );
    sync_plane();
    #[unroll]
    for e in 0..8usize {
        let idx = lane + e * 32usize;
        let ot = wt0 + (idx / 16usize);
        let orow = wr0 + (idx % 16usize);
        if ot < batch_u && orow < rows_u {
            out[ot * rows_u + orow] = sh_out[sh_base + idx];
        }
    }
}

/// High-occupancy `16x16x128` Split-K4 WMMA (`12,544 B` LDS -> 5 WGs/CU) for **BF16** small-row/small-grid GEMMs
/// (e.g. MSA Indexer `ik_proj`/`iq_proj` across small grids).
#[cube(launch_unchecked)]
fn gemm_bf16_wmma_tile16_k128_kernel(
    w: &[Vector<u32, Const<4>>],
    x: &[Vector<f32, Const<4>>],
    out: &mut [f32],
    rows: u32,
    cols: u32,
    batch: u32,
) {
    let tid = UNIT_POS_X as usize;
    let p = tid / 32usize;
    let lane = tid % 32usize;
    let r_base = (CUBE_POS_X as usize) * 16usize;
    let t_base = (CUBE_POS_Y as usize) * 16usize;

    let rows_u = rows as usize;
    let cols_u = cols as usize;
    let batch_u = batch as usize;
    let vec4_cols = cols_u / 4usize;
    let w_vec4_stride = cols_u / 8usize;
    let n_k128 = cols_u / 128usize;

    let mut sh_x = Shared::<[f16]>::new_slice(16usize * 132usize);
    let mut sh_w = Shared::<[f16]>::new_slice(16usize * 132usize);
    let mut sh_out = Shared::<[f32]>::new_slice(4usize * 256usize);

    let c_mat = cmma::Matrix::<f32>::from_value(
        MatrixIdent::Accumulator,
        16usize,
        16usize,
        16usize,
        MatrixLayout::Undefined,
        0.0f32,
    );
    let mut a_mat = unsafe {
        cmma::Matrix::<f16>::uninitialized(
            MatrixIdent::A,
            16usize,
            16usize,
            16usize,
            MatrixLayout::RowMajor,
        )
    };
    let mut b_mat = unsafe {
        cmma::Matrix::<f16>::uninitialized(
            MatrixIdent::B,
            16usize,
            16usize,
            16usize,
            MatrixLayout::ColMajor,
        )
    };

    let x_row_in = tid / 32usize;
    let x_kv = tid % 32usize;
    let w_row_in = tid / 16usize;
    let w_kv = tid % 16usize;

    for k128 in 0..n_k128 {
        let x_vec_base = k128 * 32usize + x_kv;
        #[unroll]
        for pass in 0..4usize {
            let t_loc = pass * 4usize + x_row_in;
            let gt = t_base + t_loc;
            let tx_off = t_loc * 132usize + x_kv * 4usize;
            if gt < batch_u {
                let xv = x[gt * vec4_cols + x_vec_base];
                #[unroll]
                for c in 0..4usize {
                    sh_x[tx_off + c] = f16::cast_from(xv.extract(c));
                }
            } else {
                let z = f16::new(0.0f32);
                #[unroll]
                for c in 0..4usize {
                    sh_x[tx_off + c] = z;
                }
            }
        }

        let w_vec_base = k128 * 16usize + w_kv;
        #[unroll]
        for pass in 0..2usize {
            let r_loc = pass * 8usize + w_row_in;
            let gr = r_base + r_loc;
            let tw_off = r_loc * 132usize + w_kv * 8usize;
            if gr < rows_u {
                let wv = w[gr * w_vec4_stride + w_vec_base];
                #[unroll]
                for wi in 0..4usize {
                    let word = wv.extract(wi);
                    sh_w[tw_off + wi * 2usize] = f16::cast_from(unpack_bf16_lo(word));
                    sh_w[tw_off + wi * 2usize + 1usize] = f16::cast_from(unpack_bf16_hi(word));
                }
            } else {
                let z = f16::new(0.0f32);
                #[unroll]
                for i in 0..8usize {
                    sh_w[tw_off + i] = z;
                }
            }
        }
        sync_cube();

        #[unroll]
        for k_sub in 0..2usize {
            let k_off = p * 32usize + k_sub * 16usize;
            cmma::load(&mut a_mat, sh_x.slice(k_off, 16usize * 132usize), 132u32);
            cmma::load(&mut b_mat, sh_w.slice(k_off, 16usize * 132usize), 132u32);
            cmma::execute(&a_mat, &b_mat, &c_mat, &c_mat);
        }
        sync_cube();
    }

    cmma::store(
        sh_out.slice_mut(p * 256usize, (p + 1usize) * 256usize),
        &c_mat,
        16u32,
        MatrixLayout::RowMajor,
    );
    sync_cube();

    if p == 0usize {
        #[unroll]
        for e in 0..8usize {
            let idx = lane + e * 32usize;
            let ot = t_base + (idx / 16usize);
            let orow = r_base + (idx % 16usize);
            if ot < batch_u && orow < rows_u {
                out[ot * rows_u + orow] = sh_out[idx]
                    + sh_out[256usize + idx]
                    + sh_out[512usize + idx]
                    + sh_out[768usize + idx];
            }
        }
    }
}

pub fn gemm_bf16(
    dev: &UmaDevice,
    w: &GpuBuffer,
    x: &GpuBuffer,
    out: &GpuBuffer,
    batch: usize,
    rows: usize,
    cols: usize,
) {
    if batch == 0 || rows == 0 {
        return;
    }
    if batch == 1 && cols.is_multiple_of(8) && w.len.is_multiple_of(4) && x.len.is_multiple_of(4) {
        let row_quads = rows.div_ceil(4);
        let (cube_dim, cubes_x, cubes_y) = rq_grid(dev, row_quads);
        unsafe {
            gemv_bf16_row4_vec4_kernel::launch_unchecked(
                &dev.client,
                CubeCount::Static(cubes_x, cubes_y, 1),
                CubeDim::new_1d(cube_dim),
                w.as_vec4_arg(),
                x.as_vec4_arg(),
                out.as_arg(),
                rows as u32,
                cols as u32,
                cubes_x,
            );
        }
        dev.record_launch();
        return;
    }
    if batch >= 16
        && dev.supports_cmma_f16_f32
        && dev.profile.plane_dim == 32
        && cols.is_multiple_of(32)
        && w.len.is_multiple_of(4)
        && x.len.is_multiple_of(4)
    {
        let wgs_64 = rows.div_ceil(64) * batch.div_ceil(64);
        let wgs_32 = rows.div_ceil(32) * batch.div_ceil(32);
        if cols.is_multiple_of(128) && wgs_32 < 64 {
            let grid_x = rows.div_ceil(16) as u32;
            let grid_y = batch.div_ceil(16) as u32;
            unsafe {
                gemm_bf16_wmma_tile16_k128_kernel::launch_unchecked(
                    &dev.client,
                    CubeCount::Static(grid_x, grid_y, 1),
                    CubeDim::new_1d(128),
                    w.as_vec4_arg(),
                    x.as_vec4_arg(),
                    out.as_arg(),
                    rows as u32,
                    cols as u32,
                    batch as u32,
                );
            }
            dev.record_launch();
            return;
        }
        if cols.is_multiple_of(64) && wgs_64 < 64 {
            let grid_x = rows.div_ceil(32) as u32;
            let grid_y = batch.div_ceil(32) as u32;
            unsafe {
                gemm_bf16_wmma_tile32_k64_kernel::launch_unchecked(
                    &dev.client,
                    CubeCount::Static(grid_x, grid_y, 1),
                    CubeDim::new_1d(128),
                    w.as_vec4_arg(),
                    x.as_vec4_arg(),
                    out.as_arg(),
                    rows as u32,
                    cols as u32,
                    batch as u32,
                );
            }
            dev.record_launch();
            return;
        }
        let grid_x = rows.div_ceil(64) as u32;
        let grid_y = batch.div_ceil(64) as u32;
        unsafe {
            gemm_bf16_wmma_tile16_kernel::launch_unchecked(
                &dev.client,
                CubeCount::Static(grid_x, grid_y, 1),
                CubeDim::new_1d(128),
                w.as_vec4_arg(),
                x.as_vec4_arg(),
                out.as_arg(),
                rows as u32,
                cols as u32,
                batch as u32,
            );
        }
        dev.record_launch();
        return;
    }
    let row_quads = rows.div_ceil(4);
    let (cube_dim, cubes_x, cubes_y) = rq_grid(dev, row_quads);
    let cubes_z = batch.div_ceil(4) as u32;
    unsafe {
        gemm_bf16_tile4_kernel::launch_unchecked(
            &dev.client,
            CubeCount::Static(cubes_x, cubes_y, cubes_z),
            CubeDim::new_1d(cube_dim),
            w.as_arg(),
            x.as_arg(),
            out.as_arg(),
            rows as u32,
            cols as u32,
            cubes_x,
            batch as u32,
        );
    }
    dev.record_launch();
}

/// Pack `n_elems` `f32` values into `n_elems / 2` packed BF16 pairs (`u32`, RNE rounding).
#[cube(launch_unchecked)]
fn pack_f32_to_bf16_u32_kernel(src_f32: &[f32], dst_bf16: &mut [u32], n_pairs: u32) {
    let idx = ABSOLUTE_POS_X as usize;
    if idx < (n_pairs as usize) {
        let ua = u32::reinterpret(src_f32[idx * 2usize]);
        let ub = u32::reinterpret(src_f32[idx * 2usize + 1usize]);
        let ra = select(
            (ua & 0x7FFF_FFFFu32) < 0x7F80_0000u32,
            (ua + 0x7FFFu32 + ((ua >> 16u32) & 1u32)) >> 16u32,
            ua >> 16u32,
        );
        let rb = select(
            (ub & 0x7FFF_FFFFu32) < 0x7F80_0000u32,
            (ub + 0x7FFFu32 + ((ub >> 16u32) & 1u32)) >> 16u32,
            ub >> 16u32,
        );
        dst_bf16[idx] = (ra & 0xFFFFu32) | ((rb & 0xFFFFu32) << 16u32);
    }
}

/// Add `local_f32` and `peer_bf16_u32` (packed BF16 pairs) into `dst_f32`.
#[cube(launch_unchecked)]
fn add_f32_with_bf16_u32_kernel(
    local_f32: &[f32],
    peer_bf16: &[u32],
    dst_f32: &mut [f32],
    n_pairs: u32,
) {
    let idx = ABSOLUTE_POS_X as usize;
    if idx < (n_pairs as usize) {
        let p = peer_bf16[idx];
        dst_f32[idx * 2usize] = local_f32[idx * 2usize] + unpack_bf16_lo(p);
        dst_f32[idx * 2usize + 1usize] = local_f32[idx * 2usize + 1usize] + unpack_bf16_hi(p);
    }
}

/// Fused `residual += local_f32 + unpack_bf16(peer_bf16)`.
#[cube(launch_unchecked)]
fn add_residual_comm_bf16_u32_kernel(
    residual: &mut [f32],
    local_f32: &[f32],
    peer_bf16: &[u32],
    n_pairs: u32,
) {
    let idx = ABSOLUTE_POS_X as usize;
    if idx < (n_pairs as usize) {
        let p = peer_bf16[idx];
        let e0 = idx * 2usize;
        let e1 = e0 + 1usize;
        residual[e0] = residual[e0] + local_f32[e0] + unpack_bf16_lo(p);
        residual[e1] = residual[e1] + local_f32[e1] + unpack_bf16_hi(p);
    }
}

/// Unpack `n_elems / 2` packed BF16 pairs (`u32`) into `dst_f32`.
#[cube(launch_unchecked)]
fn unpack_bf16_u32_to_f32_kernel(src_bf16: &[u32], dst_f32: &mut [f32], n_pairs: u32) {
    let idx = ABSOLUTE_POS_X as usize;
    if idx < (n_pairs as usize) {
        let p = src_bf16[idx];
        dst_f32[idx * 2usize] = unpack_bf16_lo(p);
        dst_f32[idx * 2usize + 1usize] = unpack_bf16_hi(p);
    }
}

pub fn pack_f32_to_bf16_u32(
    dev: &UmaDevice,
    src_f32: &GpuBuffer,
    dst_bf16_u32: &GpuBuffer,
    n_elems: usize,
) {
    assert!(
        n_elems.is_multiple_of(2),
        "pack_f32_to_bf16_u32 requires even n_elems (got {n_elems})"
    );
    let n_pairs = n_elems / 2;
    if n_pairs == 0 {
        return;
    }
    let wgs = n_pairs.div_ceil(256) as u32;
    unsafe {
        pack_f32_to_bf16_u32_kernel::launch_unchecked(
            &dev.client,
            CubeCount::Static(wgs, 1, 1),
            CubeDim::new_1d(256),
            src_f32.as_arg(),
            dst_bf16_u32.as_arg(),
            n_pairs as u32,
        );
    }
    dev.record_launch();
}

pub fn add_f32_with_bf16_u32(
    dev: &UmaDevice,
    local_f32: &GpuBuffer,
    peer_bf16_u32: &GpuBuffer,
    dst_f32: &GpuBuffer,
    n_elems: usize,
) {
    assert!(
        n_elems.is_multiple_of(2),
        "add_f32_with_bf16_u32 requires even n_elems (got {n_elems})"
    );
    let n_pairs = n_elems / 2;
    if n_pairs == 0 {
        return;
    }
    let wgs = n_pairs.div_ceil(256) as u32;
    unsafe {
        add_f32_with_bf16_u32_kernel::launch_unchecked(
            &dev.client,
            CubeCount::Static(wgs, 1, 1),
            CubeDim::new_1d(256),
            local_f32.as_arg(),
            peer_bf16_u32.as_arg(),
            dst_f32.as_arg(),
            n_pairs as u32,
        );
    }
    dev.record_launch();
}

pub fn add_residual_comm_bf16_u32(
    dev: &UmaDevice,
    residual: &GpuBuffer,
    local_f32: &GpuBuffer,
    peer_bf16_u32: &GpuBuffer,
    n_elems: usize,
) {
    assert!(
        n_elems.is_multiple_of(2),
        "add_residual_comm_bf16_u32 requires even n_elems (got {n_elems})"
    );
    let n_pairs = n_elems / 2;
    if n_pairs == 0 {
        return;
    }
    let wgs = n_pairs.div_ceil(256) as u32;
    unsafe {
        add_residual_comm_bf16_u32_kernel::launch_unchecked(
            &dev.client,
            CubeCount::Static(wgs, 1, 1),
            CubeDim::new_1d(256),
            residual.as_arg(),
            local_f32.as_arg(),
            peer_bf16_u32.as_arg(),
            n_pairs as u32,
        );
    }
    dev.record_launch();
}

pub fn unpack_bf16_u32_to_f32(
    dev: &UmaDevice,
    src_bf16_u32: &GpuBuffer,
    dst_f32: &GpuBuffer,
    n_elems: usize,
) {
    assert!(
        n_elems.is_multiple_of(2),
        "unpack_bf16_u32_to_f32 requires even n_elems (got {n_elems})"
    );
    let n_pairs = n_elems / 2;
    if n_pairs == 0 {
        return;
    }
    let wgs = n_pairs.div_ceil(256) as u32;
    unsafe {
        unpack_bf16_u32_to_f32_kernel::launch_unchecked(
            &dev.client,
            CubeCount::Static(wgs, 1, 1),
            CubeDim::new_1d(256),
            src_bf16_u32.as_arg(),
            dst_f32.as_arg(),
            n_pairs as u32,
        );
    }
    dev.record_launch();
}

/// Compute 4-row `U3_TMAC_64` 32-element sub-block dot products using the exact algebraic identity
/// `2*s2 + s1 + 0.5*s0 == (4*b2 + 2*b1 + b0) - 3.5` (zero register-array scratch spills).
#[cube]
#[allow(clippy::too_many_arguments)]
pub(crate) fn u3_subblock32_row4(
    x_rot: &[f32],
    x_off: usize,
    bp2_0: u32,
    bp1_0: u32,
    bp0_0: u32,
    bp2_1: u32,
    bp1_1: u32,
    bp0_1: u32,
    bp2_2: u32,
    bp1_2: u32,
    bp0_2: u32,
    bp2_3: u32,
    bp1_3: u32,
    bp0_3: u32,
) -> (f32, f32, f32, f32) {
    let mut x_sum = 0.0f32;
    let mut d0 = 0.0f32;
    let mut d1 = 0.0f32;
    let mut d2 = 0.0f32;
    let mut d3 = 0.0f32;

    let mut m2_0 = bp2_0;
    let mut m1_0 = bp1_0;
    let mut m0_0 = bp0_0;
    let mut m2_1 = bp2_1;
    let mut m1_1 = bp1_1;
    let mut m0_1 = bp0_1;
    let mut m2_2 = bp2_2;
    let mut m1_2 = bp1_2;
    let mut m0_2 = bp0_2;
    let mut m2_3 = bp2_3;
    let mut m1_3 = bp1_3;
    let mut m0_3 = bp0_3;

    for i in 0..32usize {
        let x = x_rot[x_off + i];
        x_sum += x;

        let q0 = ((m2_0 & 1u32) << 2u32) | ((m1_0 & 1u32) << 1u32) | (m0_0 & 1u32);
        let q1 = ((m2_1 & 1u32) << 2u32) | ((m1_1 & 1u32) << 1u32) | (m0_1 & 1u32);
        let q2 = ((m2_2 & 1u32) << 2u32) | ((m1_2 & 1u32) << 1u32) | (m0_2 & 1u32);
        let q3 = ((m2_3 & 1u32) << 2u32) | ((m1_3 & 1u32) << 1u32) | (m0_3 & 1u32);

        d0 += f32::cast_from(q0) * x;
        d1 += f32::cast_from(q1) * x;
        d2 += f32::cast_from(q2) * x;
        d3 += f32::cast_from(q3) * x;

        m2_0 >>= 1u32;
        m1_0 >>= 1u32;
        m0_0 >>= 1u32;
        m2_1 >>= 1u32;
        m1_1 >>= 1u32;
        m0_1 >>= 1u32;
        m2_2 >>= 1u32;
        m1_2 >>= 1u32;
        m0_2 >>= 1u32;
        m2_3 >>= 1u32;
        m1_3 >>= 1u32;
        m0_3 >>= 1u32;
    }

    let bias = 3.5f32 * x_sum;
    (d0 - bias, d1 - bias, d2 - bias, d3 - bias)
}

/// **U3_TMAC_64 (3.125 bpw)** single-token GEMV (`4 rows` per subgroup, scalar accumulators, zero scratch spills).
#[cube(launch_unchecked)]
fn gemv_u3_tmac_64_row4_kernel(
    bitplanes: &[u32],
    scales: &[u32],
    x_rot: &[f32],
    out: &mut [f32],
    rows: u32,
    cols: u32,
    cubes_x: u32,
) {
    let cube_idx = (CUBE_POS_Y as usize) * (cubes_x as usize) + (CUBE_POS_X as usize);
    let plane_in_cube = (UNIT_POS_X as usize) / (PLANE_DIM as usize);
    let planes_per_cube = (CUBE_DIM_X as usize) / (PLANE_DIM as usize);
    let plane_id = cube_idx * planes_per_cube + plane_in_cube;

    let row0 = plane_id * 4usize;
    let lane = UNIT_POS_PLANE as usize;
    let stride = PLANE_DIM as usize;
    let cols_u = cols as usize;
    let rows_u = rows as usize;
    let blocks_per_row = cols_u / 64usize;

    let mut acc0 = 0.0f32;
    let mut acc1 = 0.0f32;
    let mut acc2 = 0.0f32;
    let mut acc3 = 0.0f32;

    if row0 < rows_u {
        let r0_off = row0 * blocks_per_row * 6usize;
        let r1_off = (row0 + 1usize) * blocks_per_row * 6usize;
        let r2_off = (row0 + 2usize) * blocks_per_row * 6usize;
        let r3_off = (row0 + 3usize) * blocks_per_row * 6usize;

        let mut b_idx = lane;
        while b_idx < blocks_per_row {
            let s_packed = scales[plane_id * blocks_per_row + b_idx];
            let s0 = unpack_ue5m3(s_packed);
            let s1 = unpack_ue5m3(s_packed >> 8u32);
            let s2 = unpack_ue5m3(s_packed >> 16u32);
            let s3 = unpack_ue5m3(s_packed >> 24u32);

            let bp_off = b_idx * 6usize;
            let x_row = b_idx * 64usize;
            let (dlo0, dlo1, dlo2, dlo3) = u3_subblock32_row4(
                x_rot,
                x_row,
                bitplanes[r0_off + bp_off],
                bitplanes[r0_off + bp_off + 1usize],
                bitplanes[r0_off + bp_off + 2usize],
                bitplanes[r1_off + bp_off],
                bitplanes[r1_off + bp_off + 1usize],
                bitplanes[r1_off + bp_off + 2usize],
                bitplanes[r2_off + bp_off],
                bitplanes[r2_off + bp_off + 1usize],
                bitplanes[r2_off + bp_off + 2usize],
                bitplanes[r3_off + bp_off],
                bitplanes[r3_off + bp_off + 1usize],
                bitplanes[r3_off + bp_off + 2usize],
            );
            let (dhi0, dhi1, dhi2, dhi3) = u3_subblock32_row4(
                x_rot,
                x_row + 32usize,
                bitplanes[r0_off + bp_off + 3usize],
                bitplanes[r0_off + bp_off + 4usize],
                bitplanes[r0_off + bp_off + 5usize],
                bitplanes[r1_off + bp_off + 3usize],
                bitplanes[r1_off + bp_off + 4usize],
                bitplanes[r1_off + bp_off + 5usize],
                bitplanes[r2_off + bp_off + 3usize],
                bitplanes[r2_off + bp_off + 4usize],
                bitplanes[r2_off + bp_off + 5usize],
                bitplanes[r3_off + bp_off + 3usize],
                bitplanes[r3_off + bp_off + 4usize],
                bitplanes[r3_off + bp_off + 5usize],
            );
            acc0 += s0 * (dlo0 + dhi0);
            acc1 += s1 * (dlo1 + dhi1);
            acc2 += s2 * (dlo2 + dhi2);
            acc3 += s3 * (dlo3 + dhi3);
            b_idx += stride;
        }
    }

    let r0 = plane_sum(acc0);
    let r1 = plane_sum(acc1);
    let r2 = plane_sum(acc2);
    let r3 = plane_sum(acc3);
    if UNIT_POS_PLANE == 0u32 {
        if row0 < rows_u {
            out[row0] = r0;
        }
        if row0 + 1usize < rows_u {
            out[row0 + 1usize] = r1;
        }
        if row0 + 2usize < rows_u {
            out[row0 + 2usize] = r2;
        }
        if row0 + 3usize < rows_u {
            out[row0 + 3usize] = r3;
        }
    }
}

/// **U3_TMAC_64 (3.125 bpw)** batched GEMM (`4 rows` per subgroup x `4 tokens` per Z cube, decoding each weight once across the 4-token tile).
#[cube(launch_unchecked)]
fn gemm_u3_tmac_64_tile4_kernel(
    bitplanes: &[u32],
    scales: &[u32],
    x_rot: &[f32],
    out: &mut [f32],
    rows: u32,
    cols: u32,
    cubes_x: u32,
    batch: u32,
) {
    let cube_idx = (CUBE_POS_Y as usize) * (cubes_x as usize) + (CUBE_POS_X as usize);
    let plane_in_cube = (UNIT_POS_X as usize) / (PLANE_DIM as usize);
    let planes_per_cube = (CUBE_DIM_X as usize) / (PLANE_DIM as usize);
    let plane_id = cube_idx * planes_per_cube + plane_in_cube;

    let row0 = plane_id * 4usize;
    let lane = UNIT_POS_PLANE as usize;
    let stride = PLANE_DIM as usize;
    let cols_u = cols as usize;
    let rows_u = rows as usize;
    let batch_u = batch as usize;
    let blocks_per_row = cols_u / 64usize;
    let t0 = (CUBE_POS_Z as usize) * 4usize;
    let active_t = (batch_u - t0).min(4usize);
    let has_t1 = active_t > 1usize;
    let has_t2 = active_t > 2usize;
    let has_t3 = active_t > 3usize;

    let mut a00 = 0.0f32;
    let mut a01 = 0.0f32;
    let mut a02 = 0.0f32;
    let mut a03 = 0.0f32;
    let mut a10 = 0.0f32;
    let mut a11 = 0.0f32;
    let mut a12 = 0.0f32;
    let mut a13 = 0.0f32;
    let mut a20 = 0.0f32;
    let mut a21 = 0.0f32;
    let mut a22 = 0.0f32;
    let mut a23 = 0.0f32;
    let mut a30 = 0.0f32;
    let mut a31 = 0.0f32;
    let mut a32 = 0.0f32;
    let mut a33 = 0.0f32;

    if row0 < rows_u {
        let r0_off = row0 * blocks_per_row * 6usize;
        let r1_off = (row0 + 1usize) * blocks_per_row * 6usize;
        let r2_off = (row0 + 2usize) * blocks_per_row * 6usize;
        let r3_off = (row0 + 3usize) * blocks_per_row * 6usize;

        let mut b_idx = lane;
        while b_idx < blocks_per_row {
            let s_packed = scales[plane_id * blocks_per_row + b_idx];
            let s0 = unpack_ue5m3(s_packed);
            let s1 = unpack_ue5m3(s_packed >> 8u32);
            let s2 = unpack_ue5m3(s_packed >> 16u32);
            let s3 = unpack_ue5m3(s_packed >> 24u32);

            let bp_off = b_idx * 6usize;
            let mut blk00 = 0.0f32;
            let mut blk01 = 0.0f32;
            let mut blk02 = 0.0f32;
            let mut blk03 = 0.0f32;
            let mut blk10 = 0.0f32;
            let mut blk11 = 0.0f32;
            let mut blk12 = 0.0f32;
            let mut blk13 = 0.0f32;
            let mut blk20 = 0.0f32;
            let mut blk21 = 0.0f32;
            let mut blk22 = 0.0f32;
            let mut blk23 = 0.0f32;
            let mut blk30 = 0.0f32;
            let mut blk31 = 0.0f32;
            let mut blk32 = 0.0f32;
            let mut blk33 = 0.0f32;

            for half in 0..2usize {
                let ho = bp_off + half * 3usize;
                let mut m2_0 = bitplanes[r0_off + ho];
                let mut m1_0 = bitplanes[r0_off + ho + 1usize];
                let mut m0_0 = bitplanes[r0_off + ho + 2usize];
                let mut m2_1 = bitplanes[r1_off + ho];
                let mut m1_1 = bitplanes[r1_off + ho + 1usize];
                let mut m0_1 = bitplanes[r1_off + ho + 2usize];
                let mut m2_2 = bitplanes[r2_off + ho];
                let mut m1_2 = bitplanes[r2_off + ho + 1usize];
                let mut m0_2 = bitplanes[r2_off + ho + 2usize];
                let mut m2_3 = bitplanes[r3_off + ho];
                let mut m1_3 = bitplanes[r3_off + ho + 1usize];
                let mut m0_3 = bitplanes[r3_off + ho + 2usize];

                let x_base = t0 * cols_u + b_idx * 64usize + half * 32usize;
                for i in 0..32usize {
                    let w0 = f32::cast_from(
                        ((m2_0 & 1u32) << 2u32) | ((m1_0 & 1u32) << 1u32) | (m0_0 & 1u32),
                    ) - 3.5f32;
                    let w1 = f32::cast_from(
                        ((m2_1 & 1u32) << 2u32) | ((m1_1 & 1u32) << 1u32) | (m0_1 & 1u32),
                    ) - 3.5f32;
                    let w2 = f32::cast_from(
                        ((m2_2 & 1u32) << 2u32) | ((m1_2 & 1u32) << 1u32) | (m0_2 & 1u32),
                    ) - 3.5f32;
                    let w3 = f32::cast_from(
                        ((m2_3 & 1u32) << 2u32) | ((m1_3 & 1u32) << 1u32) | (m0_3 & 1u32),
                    ) - 3.5f32;

                    let xt0 = x_rot[x_base + i];
                    blk00 += w0 * xt0;
                    blk10 += w1 * xt0;
                    blk20 += w2 * xt0;
                    blk30 += w3 * xt0;
                    if has_t1 {
                        let xt1 = x_rot[x_base + cols_u + i];
                        blk01 += w0 * xt1;
                        blk11 += w1 * xt1;
                        blk21 += w2 * xt1;
                        blk31 += w3 * xt1;
                    }
                    if has_t2 {
                        let xt2 = x_rot[x_base + 2usize * cols_u + i];
                        blk02 += w0 * xt2;
                        blk12 += w1 * xt2;
                        blk22 += w2 * xt2;
                        blk32 += w3 * xt2;
                    }
                    if has_t3 {
                        let xt3 = x_rot[x_base + 3usize * cols_u + i];
                        blk03 += w0 * xt3;
                        blk13 += w1 * xt3;
                        blk23 += w2 * xt3;
                        blk33 += w3 * xt3;
                    }

                    m2_0 >>= 1u32;
                    m1_0 >>= 1u32;
                    m0_0 >>= 1u32;
                    m2_1 >>= 1u32;
                    m1_1 >>= 1u32;
                    m0_1 >>= 1u32;
                    m2_2 >>= 1u32;
                    m1_2 >>= 1u32;
                    m0_2 >>= 1u32;
                    m2_3 >>= 1u32;
                    m1_3 >>= 1u32;
                    m0_3 >>= 1u32;
                }
            }

            a00 += s0 * blk00;
            a10 += s1 * blk10;
            a20 += s2 * blk20;
            a30 += s3 * blk30;
            if has_t1 {
                a01 += s0 * blk01;
                a11 += s1 * blk11;
                a21 += s2 * blk21;
                a31 += s3 * blk31;
            }
            if has_t2 {
                a02 += s0 * blk02;
                a12 += s1 * blk12;
                a22 += s2 * blk22;
                a32 += s3 * blk32;
            }
            if has_t3 {
                a03 += s0 * blk03;
                a13 += s1 * blk13;
                a23 += s2 * blk23;
                a33 += s3 * blk33;
            }
            b_idx += stride;
        }
    }

    let r00 = plane_sum(a00);
    let r10 = plane_sum(a10);
    let r20 = plane_sum(a20);
    let r30 = plane_sum(a30);
    if UNIT_POS_PLANE == 0u32 {
        let ob = t0 * rows_u + row0;
        if row0 < rows_u {
            out[ob] = r00;
        }
        if row0 + 1usize < rows_u {
            out[ob + 1usize] = r10;
        }
        if row0 + 2usize < rows_u {
            out[ob + 2usize] = r20;
        }
        if row0 + 3usize < rows_u {
            out[ob + 3usize] = r30;
        }
    }
    if has_t1 {
        let r01 = plane_sum(a01);
        let r11 = plane_sum(a11);
        let r21 = plane_sum(a21);
        let r31 = plane_sum(a31);
        if UNIT_POS_PLANE == 0u32 {
            let ob = (t0 + 1usize) * rows_u + row0;
            if row0 < rows_u {
                out[ob] = r01;
            }
            if row0 + 1usize < rows_u {
                out[ob + 1usize] = r11;
            }
            if row0 + 2usize < rows_u {
                out[ob + 2usize] = r21;
            }
            if row0 + 3usize < rows_u {
                out[ob + 3usize] = r31;
            }
        }
    }
    if has_t2 {
        let r02 = plane_sum(a02);
        let r12 = plane_sum(a12);
        let r22 = plane_sum(a22);
        let r32 = plane_sum(a32);
        if UNIT_POS_PLANE == 0u32 {
            let ob = (t0 + 2usize) * rows_u + row0;
            if row0 < rows_u {
                out[ob] = r02;
            }
            if row0 + 1usize < rows_u {
                out[ob + 1usize] = r12;
            }
            if row0 + 2usize < rows_u {
                out[ob + 2usize] = r22;
            }
            if row0 + 3usize < rows_u {
                out[ob + 3usize] = r32;
            }
        }
    }
    if has_t3 {
        let r03 = plane_sum(a03);
        let r13 = plane_sum(a13);
        let r23 = plane_sum(a23);
        let r33 = plane_sum(a33);
        if UNIT_POS_PLANE == 0u32 {
            let ob = (t0 + 3usize) * rows_u + row0;
            if row0 < rows_u {
                out[ob] = r03;
            }
            if row0 + 1usize < rows_u {
                out[ob + 1usize] = r13;
            }
            if row0 + 2usize < rows_u {
                out[ob + 2usize] = r23;
            }
            if row0 + 3usize < rows_u {
                out[ob + 3usize] = r33;
            }
        }
    }
}

/// Single-pass **U3_TMAC_64 (3.125 bpw)** batched GEMV (`1 row` per subgroup, `batch = 2..=8` in registers).
#[cube(launch_unchecked)]
#[allow(clippy::too_many_arguments)]
fn gemv_u3_tmac_64_b2_8_kernel(
    bitplanes: &[u32],
    scales: &[u32],
    x_rot: &[f32],
    out: &mut [f32],
    rows: u32,
    cols: u32,
    cubes_x: u32,
    #[comptime] batch_c: u32,
) {
    let cube_idx = (CUBE_POS_Y as usize) * (cubes_x as usize) + (CUBE_POS_X as usize);
    let plane_in_cube = (UNIT_POS_X as usize) / (PLANE_DIM as usize);
    let planes_per_cube = (CUBE_DIM_X as usize) / (PLANE_DIM as usize);
    let r0 = cube_idx * planes_per_cube + plane_in_cube;

    let lane = UNIT_POS_PLANE as usize;
    let stride = PLANE_DIM as usize;
    let cols_u = cols as usize;
    let rows_u = rows as usize;
    let blocks_per_row = cols_u / 64usize;
    let bc = comptime!(batch_c as usize);

    let mut a0 = 0.0f32;
    let mut a1 = 0.0f32;
    let mut a2 = 0.0f32;
    let mut a3 = 0.0f32;
    let mut a4 = 0.0f32;
    let mut a5 = 0.0f32;
    let mut a6 = 0.0f32;
    let mut a7 = 0.0f32;

    if r0 < rows_u {
        let r0_off = r0 * blocks_per_row * 6usize;
        let rq = r0 / 4usize;
        let r_in_q = r0 % 4usize;

        let mut b_idx = lane;
        while b_idx < blocks_per_row {
            let s_packed = scales[rq * blocks_per_row + b_idx];
            let s0 = unpack_ue5m3(s_packed >> ((r_in_q * 8usize) as u32));
            let bp_off = b_idx * 6usize;

            let mut d0 = 0.0f32;
            let mut d1 = 0.0f32;
            let mut d2 = 0.0f32;
            let mut d3 = 0.0f32;
            let mut d4 = 0.0f32;
            let mut d5 = 0.0f32;
            let mut d6 = 0.0f32;
            let mut d7 = 0.0f32;

            for half in 0..2usize {
                let ho = bp_off + half * 3usize;
                let mut m2 = bitplanes[r0_off + ho];
                let mut m1 = bitplanes[r0_off + ho + 1usize];
                let mut m0 = bitplanes[r0_off + ho + 2usize];
                let x_base = b_idx * 64usize + half * 32usize;
                for i in 0..32usize {
                    let w =
                        f32::cast_from(((m2 & 1u32) << 2u32) | ((m1 & 1u32) << 1u32) | (m0 & 1u32))
                            - 3.5f32;
                    let kb = x_base + i;
                    d0 = fma(w, x_rot[kb], d0);
                    d1 = fma(w, x_rot[cols_u + kb], d1);
                    if bc >= 3usize {
                        d2 = fma(w, x_rot[2usize * cols_u + kb], d2);
                    }
                    if bc >= 4usize {
                        d3 = fma(w, x_rot[3usize * cols_u + kb], d3);
                    }
                    if bc >= 5usize {
                        d4 = fma(w, x_rot[4usize * cols_u + kb], d4);
                    }
                    if bc >= 6usize {
                        d5 = fma(w, x_rot[5usize * cols_u + kb], d5);
                    }
                    if bc >= 7usize {
                        d6 = fma(w, x_rot[6usize * cols_u + kb], d6);
                    }
                    if bc == 8usize {
                        d7 = fma(w, x_rot[7usize * cols_u + kb], d7);
                    }
                    m2 >>= 1u32;
                    m1 >>= 1u32;
                    m0 >>= 1u32;
                }
            }

            a0 = fma(s0, d0, a0);
            a1 = fma(s0, d1, a1);
            if bc >= 3usize {
                a2 = fma(s0, d2, a2);
            }
            if bc >= 4usize {
                a3 = fma(s0, d3, a3);
            }
            if bc >= 5usize {
                a4 = fma(s0, d4, a4);
            }
            if bc >= 6usize {
                a5 = fma(s0, d5, a5);
            }
            if bc >= 7usize {
                a6 = fma(s0, d6, a6);
            }
            if bc == 8usize {
                a7 = fma(s0, d7, a7);
            }
            b_idx += stride;
        }
    }

    let s_0 = plane_sum(a0);
    let s_1 = plane_sum(a1);
    let s_2 = plane_sum(a2);
    let s_3 = plane_sum(a3);
    let s_4 = plane_sum(a4);
    let s_5 = plane_sum(a5);
    let s_6 = plane_sum(a6);
    let s_7 = plane_sum(a7);
    if UNIT_POS_PLANE == 0u32 && r0 < rows_u {
        out[r0] = s_0;
        out[rows_u + r0] = s_1;
        if bc >= 3usize {
            out[2usize * rows_u + r0] = s_2;
        }
        if bc >= 4usize {
            out[3usize * rows_u + r0] = s_3;
        }
        if bc >= 5usize {
            out[4usize * rows_u + r0] = s_4;
        }
        if bc >= 6usize {
            out[5usize * rows_u + r0] = s_5;
        }
        if bc >= 7usize {
            out[6usize * rows_u + r0] = s_6;
        }
        if bc == 8usize {
            out[7usize * rows_u + r0] = s_7;
        }
    }
}

#[allow(clippy::too_many_arguments)]
pub fn gemv_u3_tmac_64_batched_b2_8(
    dev: &UmaDevice,
    bitplanes: &GpuBuffer,
    scales: &GpuBuffer,
    x_rot: &GpuBuffer,
    out: &GpuBuffer,
    rows: usize,
    cols: usize,
    batch: usize,
) {
    assert!((2..=8).contains(&batch));
    let (cube_dim, cubes_x, cubes_y) = rq_grid(dev, rows);
    unsafe {
        gemv_u3_tmac_64_b2_8_kernel::launch_unchecked(
            &dev.client,
            CubeCount::Static(cubes_x, cubes_y, 1),
            CubeDim::new_1d(cube_dim),
            bitplanes.as_arg(),
            scales.as_arg(),
            x_rot.as_arg(),
            out.as_arg(),
            rows as u32,
            cols as u32,
            cubes_x,
            batch as u32,
        );
    }
    dev.record_launch();
}

#[allow(clippy::too_many_arguments)]
pub fn gemm_u3_tmac_64(
    dev: &UmaDevice,
    bitplanes: &GpuBuffer,
    scales: &GpuBuffer,
    x_rot: &GpuBuffer,
    out: &GpuBuffer,
    batch: usize,
    rows: usize,
    cols: usize,
) {
    if batch == 0 || rows == 0 {
        return;
    }
    if batch == 1 {
        let row_quads = rows.div_ceil(4);
        let (cube_dim, cubes_x, cubes_y) = rq_grid(dev, row_quads);
        unsafe {
            gemv_u3_tmac_64_row4_kernel::launch_unchecked(
                &dev.client,
                CubeCount::Static(cubes_x, cubes_y, 1),
                CubeDim::new_1d(cube_dim),
                bitplanes.as_arg(),
                scales.as_arg(),
                x_rot.as_arg(),
                out.as_arg(),
                rows as u32,
                cols as u32,
                cubes_x,
            );
        }
        dev.record_launch();
        return;
    }
    if batch <= 8 {
        gemv_u3_tmac_64_batched_b2_8(dev, bitplanes, scales, x_rot, out, rows, cols, batch);
        return;
    }
    let row_quads = rows.div_ceil(4);
    let (cube_dim, cubes_x, cubes_y) = rq_grid(dev, row_quads);
    let cubes_z = batch.div_ceil(4) as u32;
    unsafe {
        gemm_u3_tmac_64_tile4_kernel::launch_unchecked(
            &dev.client,
            CubeCount::Static(cubes_x, cubes_y, cubes_z),
            CubeDim::new_1d(cube_dim),
            bitplanes.as_arg(),
            scales.as_arg(),
            x_rot.as_arg(),
            out.as_arg(),
            rows as u32,
            cols as u32,
            cubes_x,
            batch as u32,
        );
    }
    dev.record_launch();
}

pub fn gemv_u3_tmac_64_rowquad(
    dev: &UmaDevice,
    bitplanes: &GpuBuffer,
    scales: &GpuBuffer,
    x_rot: &GpuBuffer,
    out: &GpuBuffer,
    rows: usize,
    cols: usize,
) {
    gemm_u3_tmac_64(dev, bitplanes, scales, x_rot, out, 1, rows, cols);
}

/// **U2_TMAC (2.25 bpw)** batched GEMM/GEMV (`[bp_sign, bp_mag]` per 32 FWHT weights + UE5M3).
#[cube(launch_unchecked)]
fn gemm_u2_tmac_tile4_kernel(
    bitplanes: &[u32],
    scales: &[u32],
    x_rot: &[f32],
    out: &mut [f32],
    rows: u32,
    cols: u32,
    cubes_x: u32,
    batch: u32,
) {
    let cube_idx = (CUBE_POS_Y as usize) * (cubes_x as usize) + (CUBE_POS_X as usize);
    let plane_in_cube = (UNIT_POS_X as usize) / (PLANE_DIM as usize);
    let planes_per_cube = (CUBE_DIM_X as usize) / (PLANE_DIM as usize);
    let plane_id = cube_idx * planes_per_cube + plane_in_cube;

    let row0 = plane_id * 4usize;
    let lane = UNIT_POS_PLANE as usize;
    let stride = PLANE_DIM as usize;
    let cols_u = cols as usize;
    let rows_u = rows as usize;
    let blocks_per_row = cols_u / 32usize;
    let t0 = (CUBE_POS_Z as usize) * 4usize;
    let active_t = ((batch as usize) - t0).min(4usize);

    let mut acc0 = Array::<f32>::new(MAX_VERIFY_BATCH);
    let mut acc1 = Array::<f32>::new(MAX_VERIFY_BATCH);
    let mut acc2 = Array::<f32>::new(MAX_VERIFY_BATCH);
    let mut acc3 = Array::<f32>::new(MAX_VERIFY_BATCH);

    if row0 < rows_u {
        let r0_off = row0 * blocks_per_row * 2usize;
        let r1_off = (row0 + 1usize) * blocks_per_row * 2usize;
        let r2_off = (row0 + 2usize) * blocks_per_row * 2usize;
        let r3_off = (row0 + 3usize) * blocks_per_row * 2usize;

        let mut b_idx = lane;
        while b_idx < blocks_per_row {
            let s_packed = scales[plane_id * blocks_per_row + b_idx];
            let s0 = unpack_ue5m3(s_packed);
            let s1 = unpack_ue5m3(s_packed >> 8u32);
            let s2 = unpack_ue5m3(s_packed >> 16u32);
            let s3 = unpack_ue5m3(s_packed >> 24u32);

            let bp_off = b_idx * 2usize;
            let sg0 = bitplanes[r0_off + bp_off];
            let mg0 = bitplanes[r0_off + bp_off + 1usize];
            let sg1 = bitplanes[r1_off + bp_off];
            let mg1 = bitplanes[r1_off + bp_off + 1usize];
            let sg2 = bitplanes[r2_off + bp_off];
            let mg2 = bitplanes[r2_off + bp_off + 1usize];
            let sg3 = bitplanes[r3_off + bp_off];
            let mg3 = bitplanes[r3_off + bp_off + 1usize];

            let mut d0 = Array::<f32>::new(MAX_VERIFY_BATCH);
            let mut d1 = Array::<f32>::new(MAX_VERIFY_BATCH);
            let mut d2 = Array::<f32>::new(MAX_VERIFY_BATCH);
            let mut d3 = Array::<f32>::new(MAX_VERIFY_BATCH);

            for i in 0..32usize {
                let sh = i as u32;
                let m0 = select(((mg0 >> sh) & 1u32) != 0u32, 1.5104f32, 0.4528f32);
                let w0 = select(((sg0 >> sh) & 1u32) != 0u32, -m0, m0);
                let m1 = select(((mg1 >> sh) & 1u32) != 0u32, 1.5104f32, 0.4528f32);
                let w1 = select(((sg1 >> sh) & 1u32) != 0u32, -m1, m1);
                let m2 = select(((mg2 >> sh) & 1u32) != 0u32, 1.5104f32, 0.4528f32);
                let w2 = select(((sg2 >> sh) & 1u32) != 0u32, -m2, m2);
                let m3 = select(((mg3 >> sh) & 1u32) != 0u32, 1.5104f32, 0.4528f32);
                let w3 = select(((sg3 >> sh) & 1u32) != 0u32, -m3, m3);
                let k_idx = b_idx * 32usize + i;
                for bt in 0..active_t {
                    let xv = x_rot[(t0 + bt) * cols_u + k_idx];
                    d0[bt] = d0[bt] + w0 * xv;
                    d1[bt] = d1[bt] + w1 * xv;
                    d2[bt] = d2[bt] + w2 * xv;
                    d3[bt] = d3[bt] + w3 * xv;
                }
            }
            for bt in 0..active_t {
                acc0[bt] = acc0[bt] + s0 * d0[bt];
                acc1[bt] = acc1[bt] + s1 * d1[bt];
                acc2[bt] = acc2[bt] + s2 * d2[bt];
                acc3[bt] = acc3[bt] + s3 * d3[bt];
            }
            b_idx += stride;
        }
    }

    for bt in 0..active_t {
        let r0 = plane_sum(acc0[bt]);
        let r1 = plane_sum(acc1[bt]);
        let r2 = plane_sum(acc2[bt]);
        let r3 = plane_sum(acc3[bt]);
        if UNIT_POS_PLANE == 0u32 {
            let ob = (t0 + bt) * rows_u + row0;
            if row0 < rows_u {
                out[ob] = r0;
            }
            if row0 + 1usize < rows_u {
                out[ob + 1usize] = r1;
            }
            if row0 + 2usize < rows_u {
                out[ob + 2usize] = r2;
            }
            if row0 + 3usize < rows_u {
                out[ob + 3usize] = r3;
            }
        }
    }
}

#[allow(clippy::too_many_arguments)]
pub fn gemm_u2_tmac(
    dev: &UmaDevice,
    bitplanes: &GpuBuffer,
    scales: &GpuBuffer,
    x_rot: &GpuBuffer,
    out: &GpuBuffer,
    batch: usize,
    rows: usize,
    cols: usize,
) {
    if batch == 0 || rows == 0 {
        return;
    }
    let row_quads = rows.div_ceil(4);
    let (cube_dim, cubes_x, cubes_y) = rq_grid(dev, row_quads);
    let cubes_z = batch.div_ceil(4) as u32;
    unsafe {
        gemm_u2_tmac_tile4_kernel::launch_unchecked(
            &dev.client,
            CubeCount::Static(cubes_x, cubes_y, cubes_z),
            CubeDim::new_1d(cube_dim),
            bitplanes.as_arg(),
            scales.as_arg(),
            x_rot.as_arg(),
            out.as_arg(),
            rows as u32,
            cols as u32,
            cubes_x,
            batch as u32,
        );
    }
    dev.record_launch();
}

pub fn gemv_u2_tmac_rowquad(
    dev: &UmaDevice,
    bitplanes: &GpuBuffer,
    scales: &GpuBuffer,
    x_rot: &GpuBuffer,
    out: &GpuBuffer,
    rows: usize,
    cols: usize,
) {
    gemm_u2_tmac(dev, bitplanes, scales, x_rot, out, 1, rows, cols);
}

/// Arbitrary-batch **U_PROG24 (4.25 bpw)** GEMM tiling `4` tokens per Z cube over Row-Pair weights.
#[cube(launch_unchecked)]
fn gemm_uprog24_full_tile4_kernel(
    plane_hi: &[u32],
    plane_lo: &[u32],
    scales: &[u32],
    x_rot: &[f32],
    out: &mut [f32],
    rows: u32,
    cols: u32,
    cubes_x: u32,
    batch: u32,
) {
    let cube_idx = (CUBE_POS_Y as usize) * (cubes_x as usize) + (CUBE_POS_X as usize);
    let plane_in_cube = (UNIT_POS_X as usize) / (PLANE_DIM as usize);
    let planes_per_cube = (CUBE_DIM_X as usize) / (PLANE_DIM as usize);
    let plane_id = cube_idx * planes_per_cube + plane_in_cube;

    let row0 = plane_id * 2usize;
    let row1 = row0 + 1usize;
    let lane = UNIT_POS_PLANE as usize;
    let stride = PLANE_DIM as usize;
    let cols_u = cols as usize;
    let rows_u = rows as usize;
    let blocks_per_row = cols_u / 32usize;
    let t0 = (CUBE_POS_Z as usize) * 4usize;
    let active_t = ((batch as usize) - t0).min(4usize);

    let mut acc0 = Array::<f32>::new(MAX_VERIFY_BATCH);
    let mut acc1 = Array::<f32>::new(MAX_VERIFY_BATCH);

    if row0 < rows_u {
        let r0_off = row0 * blocks_per_row * 2usize;
        let r1_off = row1 * blocks_per_row * 2usize;
        let rq = row0 / 4usize;
        let r_in_q = row0 % 4usize;

        let mut b_idx = lane;
        while b_idx < blocks_per_row {
            let s_packed = scales[rq * blocks_per_row + b_idx];
            let s0 = unpack_ue5m3(s_packed >> ((r_in_q * 8usize) as u32));
            let s1 = unpack_ue5m3(s_packed >> (((r_in_q + 1usize) * 8usize) as u32));

            let off = b_idx * 2usize;
            let mut d0 = Array::<f32>::new(MAX_VERIFY_BATCH);
            let mut d1 = Array::<f32>::new(MAX_VERIFY_BATCH);
            let mut sum_x = Array::<f32>::new(MAX_VERIFY_BATCH);

            for half in 0..2usize {
                let h0 = plane_hi[r0_off + off + half];
                let l0 = plane_lo[r0_off + off + half];
                let h1 = plane_hi[r1_off + off + half];
                let l1 = plane_lo[r1_off + off + half];
                let k_base = b_idx * 32usize + half * 16usize;
                for i in 0..16usize {
                    let sh = (i * 2usize) as u32;
                    let q0 = f32::cast_from((((h0 >> sh) & 3u32) << 2u32) | ((l0 >> sh) & 3u32));
                    let q1 = f32::cast_from((((h1 >> sh) & 3u32) << 2u32) | ((l1 >> sh) & 3u32));
                    for bt in 0..active_t {
                        let xv = x_rot[(t0 + bt) * cols_u + k_base + i];
                        sum_x[bt] = sum_x[bt] + xv;
                        d0[bt] = d0[bt] + q0 * xv;
                        d1[bt] = d1[bt] + q1 * xv;
                    }
                }
            }
            for bt in 0..active_t {
                acc0[bt] = acc0[bt] + s0 * (d0[bt] - 7.5f32 * sum_x[bt]);
                acc1[bt] = acc1[bt] + s1 * (d1[bt] - 7.5f32 * sum_x[bt]);
            }
            b_idx += stride;
        }
    }

    for bt in 0..active_t {
        let r0 = plane_sum(acc0[bt]);
        let r1 = plane_sum(acc1[bt]);
        if UNIT_POS_PLANE == 0u32 {
            let ob = (t0 + bt) * rows_u + row0;
            if row0 < rows_u {
                out[ob] = r0;
            }
            if row1 < rows_u {
                out[ob + 1usize] = r1;
            }
        }
    }
}

/// Spill-free single-token **U_PROG24 (4.25 bpw)** GEMV processing 4 output rows per wave with vec4 `x` loads.
#[cube(launch_unchecked)]
fn gemv_uprog24_full_row4_vec4_kernel(
    plane_hi: &[Vector<u32, Const<2>>],
    plane_lo: &[Vector<u32, Const<2>>],
    scales: &[u32],
    x_rot: &[Vector<f32, Const<4>>],
    out: &mut [f32],
    rows: u32,
    cols: u32,
    cubes_x: u32,
) {
    let cube_idx = (CUBE_POS_Y as usize) * (cubes_x as usize) + (CUBE_POS_X as usize);
    let plane_in_cube = (UNIT_POS_X as usize) / (PLANE_DIM as usize);
    let planes_per_cube = (CUBE_DIM_X as usize) / (PLANE_DIM as usize);
    let plane_id = cube_idx * planes_per_cube + plane_in_cube;

    let row0 = plane_id * 4usize;
    let lane = UNIT_POS_PLANE as usize;
    let stride = PLANE_DIM as usize;
    let cols_u = cols as usize;
    let rows_u = rows as usize;
    let bpr = cols_u / 32usize;

    let mut acc0 = 0.0f32;
    let mut acc1 = 0.0f32;
    let mut acc2 = 0.0f32;
    let mut acc3 = 0.0f32;

    if row0 < rows_u {
        let r1 = if row0 + 1usize < rows_u {
            row0 + 1usize
        } else {
            row0
        };
        let r2 = if row0 + 2usize < rows_u {
            row0 + 2usize
        } else {
            row0
        };
        let r3 = if row0 + 3usize < rows_u {
            row0 + 3usize
        } else {
            row0
        };
        let o0 = row0 * bpr;
        let o1 = r1 * bpr;
        let o2 = r2 * bpr;
        let o3 = r3 * bpr;
        let rq = row0 / 4usize;

        let mut b_idx = lane;
        while b_idx < bpr {
            let s_packed = scales[rq * bpr + b_idx];
            let s0 = unpack_ue5m3(s_packed);
            let s1 = unpack_ue5m3(s_packed >> 8u32);
            let s2 = unpack_ue5m3(s_packed >> 16u32);
            let s3 = unpack_ue5m3(s_packed >> 24u32);

            let hv0 = plane_hi[o0 + b_idx];
            let lv0 = plane_lo[o0 + b_idx];
            let hv1 = plane_hi[o1 + b_idx];
            let lv1 = plane_lo[o1 + b_idx];
            let hv2 = plane_hi[o2 + b_idx];
            let lv2 = plane_lo[o2 + b_idx];
            let hv3 = plane_hi[o3 + b_idx];
            let lv3 = plane_lo[o3 + b_idx];

            let mut d0 = 0.0f32;
            let mut d1 = 0.0f32;
            let mut d2 = 0.0f32;
            let mut d3 = 0.0f32;
            let mut sum_x = 0.0f32;

            #[unroll]
            for half in 0..2usize {
                let h0 = hv0.extract(half);
                let l0 = lv0.extract(half);
                let h1 = hv1.extract(half);
                let l1 = lv1.extract(half);
                let h2 = hv2.extract(half);
                let l2 = lv2.extract(half);
                let h3 = hv3.extract(half);
                let l3 = lv3.extract(half);
                let xb = b_idx * 8usize + half * 4usize;

                #[unroll]
                for k4 in 0..4usize {
                    let xv = x_rot[xb + k4];
                    let xf0 = xv.extract(0usize);
                    let xf1 = xv.extract(1usize);
                    let xf2 = xv.extract(2usize);
                    let xf3 = xv.extract(3usize);
                    sum_x += xf0 + xf1 + xf2 + xf3;
                    let sh8 = (k4 * 8usize) as u32;

                    d0 = uprog24_dot4(h0 >> sh8, l0 >> sh8, xf0, xf1, xf2, xf3, d0);
                    d1 = uprog24_dot4(h1 >> sh8, l1 >> sh8, xf0, xf1, xf2, xf3, d1);
                    d2 = uprog24_dot4(h2 >> sh8, l2 >> sh8, xf0, xf1, xf2, xf3, d2);
                    d3 = uprog24_dot4(h3 >> sh8, l3 >> sh8, xf0, xf1, xf2, xf3, d3);
                }
            }
            let x_bias = 7.5f32 * sum_x;
            acc0 += s0 * (d0 - x_bias);
            acc1 += s1 * (d1 - x_bias);
            acc2 += s2 * (d2 - x_bias);
            acc3 += s3 * (d3 - x_bias);
            b_idx += stride;
        }
    }

    let r0 = plane_sum(acc0);
    let r1 = plane_sum(acc1);
    let r2 = plane_sum(acc2);
    let r3 = plane_sum(acc3);
    if UNIT_POS_PLANE == 0u32 && row0 < rows_u {
        out[row0] = r0;
        if row0 + 1usize < rows_u {
            out[row0 + 1usize] = r1;
        }
        if row0 + 2usize < rows_u {
            out[row0 + 2usize] = r2;
        }
        if row0 + 3usize < rows_u {
            out[row0 + 3usize] = r3;
        }
    }
}

/// High-occupancy `B=1` **U_PROG24 (4.25 bpw)** × `Q8_1` native `dp4a` GEMV kernel.
/// Uses `CubeDim::new_1d(64)` (`4` logical Wave16s × `2` rows = `8` rows/workgroup) so it is
/// invariant to runtime subgroup width (`16..32`) on Intel Xe3 while matching `RPP=2, WPG=2` occupancy.
#[allow(clippy::too_many_arguments)]
#[cube(launch_unchecked)]
fn gemv_uprog24_full_q8_1_dp4a_pair_w16_kernel(
    plane_hi: &[Vector<u32, Const<2>>],
    plane_lo: &[Vector<u32, Const<2>>],
    scales: &[u32],
    x_qs: &[Vector<u32, Const<4>>],
    x_scales: &[f32],
    out: &mut [f32],
    rows: u32,
    cols: u32,
    cubes_x: u32,
) {
    let cube_idx = (CUBE_POS_Y as usize) * (cubes_x as usize) + (CUBE_POS_X as usize);
    let tid = UNIT_POS_X as usize;
    let sub16 = tid / 16usize;
    let lane = tid % 16usize;
    let n_sub16 = (CUBE_DIM_X as usize) / 16usize;
    let row0 = (cube_idx * n_sub16 + sub16) * 2usize;
    let row1 = row0 + 1usize;

    let cols_u = cols as usize;
    let rows_u = rows as usize;
    let bpr = cols_u / 32usize;

    let mut acc0 = 0.0f32;
    let mut acc1 = 0.0f32;

    if row0 < rows_u {
        let r1 = if row1 < rows_u { row1 } else { row0 };
        let o0 = row0 * bpr;
        let o1 = r1 * bpr;
        let rq = row0 / 4usize;
        let sh_lo = ((row0 % 4usize) * 8usize) as u32;
        let ones = 0x0101_0101i32;

        let mut b_idx = lane;
        while b_idx < bpr {
            let sp = scales[rq * bpr + b_idx];
            let s0 = unpack_ue5m3(sp >> sh_lo);
            let s1 = unpack_ue5m3(sp >> (sh_lo + 8u32));

            let xq0 = x_qs[b_idx * 2usize];
            let xq1 = x_qs[b_idx * 2usize + 1usize];
            let xd = x_scales[b_idx];

            let hv0 = plane_hi[o0 + b_idx];
            let lv0 = plane_lo[o0 + b_idx];
            let hv1 = plane_hi[o1 + b_idx];
            let lv1 = plane_lo[o1 + b_idx];

            let mut dot0 = 0i32;
            let mut dot1 = 0i32;
            let mut sx_i = 0i32;

            #[unroll]
            for half in 0..2usize {
                let h0 = hv0.extract(half);
                let l0 = lv0.extract(half);
                let h1 = hv1.extract(half);
                let l1 = lv1.extract(half);
                let xv = if half == 0usize { xq0 } else { xq1 };

                #[unroll]
                for k4 in 0..4usize {
                    let xw = i32::reinterpret(xv.extract(k4));
                    let sh8 = (k4 * 8usize) as u32;
                    sx_i = dp4a(ones, xw, sx_i);
                    dot0 = dp4a(uprog24_u8x4(h0 >> sh8, l0 >> sh8), xw, dot0);
                    dot1 = dp4a(uprog24_u8x4(h1 >> sh8, l1 >> sh8), xw, dot1);
                }
            }
            let x_bias = 7.5f32 * f32::cast_from(sx_i);
            acc0 = fma(s0 * xd, f32::cast_from(dot0) - x_bias, acc0);
            acc1 = fma(s1 * xd, f32::cast_from(dot1) - x_bias, acc1);
            b_idx += 16usize;
        }
    }

    let r0 = crate::deltanet::shuffle_sum_16(acc0);
    let r1 = crate::deltanet::shuffle_sum_16(acc1);
    if lane == 0usize && row0 < rows_u {
        out[row0] = r0;
        if row1 < rows_u {
            out[row1] = r1;
        }
    }
}

/// Wave16-invariant (`CubeDim = 64`) `U_PROG24` (`2.25 bpw` hi-plane only) `dp4a` draft GEMV
/// consuming pre-FWHT `Q8_1` activations without reading `plane_lo`.
#[allow(clippy::too_many_arguments)]
#[cube(launch_unchecked)]
fn gemv_uprog24_draft_q8_1_dp4a_pair_w16_kernel(
    plane_hi: &[Vector<u32, Const<2>>],
    scales: &[u32],
    x_qs: &[Vector<u32, Const<4>>],
    x_scales: &[f32],
    out: &mut [f32],
    rows: u32,
    cols: u32,
    cubes_x: u32,
) {
    let cube_idx = (CUBE_POS_Y as usize) * (cubes_x as usize) + (CUBE_POS_X as usize);
    let tid = UNIT_POS_X as usize;
    let sub16 = tid / 16usize;
    let lane = tid % 16usize;
    let n_sub16 = (CUBE_DIM_X as usize) / 16usize;
    let row0 = (cube_idx * n_sub16 + sub16) * 2usize;
    let row1 = row0 + 1usize;

    let cols_u = cols as usize;
    let rows_u = rows as usize;
    let bpr = cols_u / 32usize;

    let mut acc0 = 0.0f32;
    let mut acc1 = 0.0f32;

    if row0 < rows_u {
        let r1 = if row1 < rows_u { row1 } else { row0 };
        let o0 = row0 * bpr;
        let o1 = r1 * bpr;
        let rq = row0 / 4usize;
        let sh_lo = ((row0 % 4usize) * 8usize) as u32;
        let ones = 0x0101_0101i32;

        let mut b_idx = lane;
        while b_idx < bpr {
            let sp = scales[rq * bpr + b_idx];
            let s0 = unpack_ue5m3(sp >> sh_lo);
            let s1 = unpack_ue5m3(sp >> (sh_lo + 8u32));

            let xq0 = x_qs[b_idx * 2usize];
            let xq1 = x_qs[b_idx * 2usize + 1usize];
            let xd = x_scales[b_idx];

            let hv0 = plane_hi[o0 + b_idx];
            let hv1 = plane_hi[o1 + b_idx];

            let mut dot0 = 0i32;
            let mut dot1 = 0i32;
            let mut sx_i = 0i32;

            #[unroll]
            for half in 0..2usize {
                let h0 = hv0.extract(half);
                let h1 = hv1.extract(half);
                let xv = if half == 0usize { xq0 } else { xq1 };

                #[unroll]
                for k4 in 0..4usize {
                    let xw = i32::reinterpret(xv.extract(k4));
                    let sh8 = (k4 * 8usize) as u32;
                    sx_i = dp4a(ones, xw, sx_i);
                    dot0 = dp4a(uprog24_draft_u8x4(h0 >> sh8), xw, dot0);
                    dot1 = dp4a(uprog24_draft_u8x4(h1 >> sh8), xw, dot1);
                }
            }
            let x_bias = 6.0f32 * f32::cast_from(sx_i);
            acc0 = fma(s0 * xd, f32::cast_from(dot0) - x_bias, acc0);
            acc1 = fma(s1 * xd, f32::cast_from(dot1) - x_bias, acc1);
            b_idx += 16usize;
        }
    }

    let r0 = crate::deltanet::shuffle_sum_16(acc0);
    let r1 = crate::deltanet::shuffle_sum_16(acc1);
    if lane == 0usize && row0 < rows_u {
        out[row0] = r0;
        if row1 < rows_u {
            out[row1] = r1;
        }
    }
}

/// Wave16-invariant (`CubeDim = 64`) multi-token `U_PROG24` `dp4a` verify/small-batch GEMV (`batch = 2..=15`)
/// loading weights once per block and reusing across `batch` tokens of pre-FWHT `Q8_1` input.
#[allow(clippy::too_many_arguments)]
#[cube(launch_unchecked)]
fn gemv_uprog24_verify_q8_1_dp4a_w16_kernel(
    plane_hi: &[Vector<u32, Const<2>>],
    plane_lo: &[Vector<u32, Const<2>>],
    scales: &[u32],
    x_qs: &[Vector<u32, Const<4>>],
    x_scales: &[f32],
    out: &mut [f32],
    rows: u32,
    cols: u32,
    batch: u32,
    cubes_x: u32,
) {
    let cube_idx = (CUBE_POS_Y as usize) * (cubes_x as usize) + (CUBE_POS_X as usize);
    let tid = UNIT_POS_X as usize;
    let sub16 = tid / 16usize;
    let lane = tid % 16usize;
    let n_sub16 = (CUBE_DIM_X as usize) / 16usize;
    let row0 = (cube_idx * n_sub16 + sub16) * 2usize;
    let row1 = row0 + 1usize;

    let cols_u = cols as usize;
    let rows_u = rows as usize;
    let batch_u = (batch as usize).min(15usize);
    let bpr = cols_u / 32usize;

    let mut acc0 = Array::<f32>::new(16usize);
    let mut acc1 = Array::<f32>::new(16usize);
    #[unroll]
    for i in 0..16usize {
        acc0[i] = 0.0f32;
        acc1[i] = 0.0f32;
    }

    if row0 < rows_u {
        let r1 = if row1 < rows_u { row1 } else { row0 };
        let o0 = row0 * bpr;
        let o1 = r1 * bpr;
        let rq = row0 / 4usize;
        let sh_lo = ((row0 % 4usize) * 8usize) as u32;
        let ones = 0x0101_0101i32;

        let mut w0 = Array::<i32>::new(8usize);
        let mut w1 = Array::<i32>::new(8usize);

        let mut b_idx = lane;
        while b_idx < bpr {
            let sp = scales[rq * bpr + b_idx];
            let s0 = unpack_ue5m3(sp >> sh_lo);
            let s1 = unpack_ue5m3(sp >> (sh_lo + 8u32));

            let hv0 = plane_hi[o0 + b_idx];
            let lv0 = plane_lo[o0 + b_idx];
            let hv1 = plane_hi[o1 + b_idx];
            let lv1 = plane_lo[o1 + b_idx];

            #[unroll]
            for half in 0..2usize {
                let h0 = hv0.extract(half);
                let l0 = lv0.extract(half);
                let h1 = hv1.extract(half);
                let l1 = lv1.extract(half);
                #[unroll]
                for k4 in 0..4usize {
                    let sh8 = (k4 * 8usize) as u32;
                    w0[half * 4usize + k4] = uprog24_u8x4(h0 >> sh8, l0 >> sh8);
                    w1[half * 4usize + k4] = uprog24_u8x4(h1 >> sh8, l1 >> sh8);
                }
            }

            for t in 0..batch_u {
                let xb = t * bpr + b_idx;
                let xq0 = x_qs[xb * 2usize];
                let xq1 = x_qs[xb * 2usize + 1usize];
                let xd = x_scales[xb];

                let mut dot0 = 0i32;
                let mut dot1 = 0i32;
                let mut sx_i = 0i32;
                #[unroll]
                for half in 0..2usize {
                    let xv = if half == 0usize { xq0 } else { xq1 };
                    #[unroll]
                    for k4 in 0..4usize {
                        let idx = half * 4usize + k4;
                        let xw = i32::reinterpret(xv.extract(k4));
                        sx_i = dp4a(ones, xw, sx_i);
                        dot0 = dp4a(w0[idx], xw, dot0);
                        dot1 = dp4a(w1[idx], xw, dot1);
                    }
                }
                let x_bias = 7.5f32 * f32::cast_from(sx_i);
                acc0[t] = fma(s0 * xd, f32::cast_from(dot0) - x_bias, acc0[t]);
                acc1[t] = fma(s1 * xd, f32::cast_from(dot1) - x_bias, acc1[t]);
            }
            b_idx += 16usize;
        }
    }

    for t in 0..batch_u {
        let r0 = crate::deltanet::shuffle_sum_16(acc0[t]);
        let r1 = crate::deltanet::shuffle_sum_16(acc1[t]);
        if lane == 0usize && row0 < rows_u {
            out[t * rows_u + row0] = r0;
            if row1 < rows_u {
                out[t * rows_u + row1] = r1;
            }
        }
    }
}

/// Shared-memory `64×64` `dp4a` prefill GEMM for `U_PROG24` (`4.25 bpw`) consuming pre-FWHT `Q8_1` input.
/// Eliminates FP32 weight dequantization on non-WMMA `dp4a` iGPUs (e.g. Intel Xe3 `wgpu-vulkan`).
#[allow(clippy::too_many_arguments)]
#[cube(launch_unchecked)]
fn gemm_uprog24_full_q8_1_dp4a_64x64_kernel(
    plane_hi: &[u32],
    plane_lo: &[u32],
    scales: &[u32],
    x_qs: &[u32],
    x_scales: &[f32],
    out: &mut [f32],
    batch: u32,
    rows: u32,
    cols: u32,
) {
    let tid = UNIT_POS_X as usize;
    let ty = tid / 16usize;
    let tx = tid % 16usize;
    let r_base = (CUBE_POS_X as usize) * 64usize;
    let b_base = (CUBE_POS_Y as usize) * 64usize;

    let batch_u = batch as usize;
    let rows_u = rows as usize;
    let cols_u = cols as usize;
    let bpr = cols_u / 32usize;
    let x_words_per_row = bpr * 8usize;
    let ones = 0x0101_0101i32;

    let mut sh_xq = Shared::<[u32]>::new_slice(576usize);
    let mut sh_wq = Shared::<[u32]>::new_slice(576usize);
    let mut sh_xd = Shared::<[f32]>::new_slice(64usize);
    let mut sh_xsum = Shared::<[f32]>::new_slice(64usize);
    let mut sh_wd = Shared::<[f32]>::new_slice(64usize);

    let mut acc00 = 0.0f32;
    let mut acc01 = 0.0f32;
    let mut acc02 = 0.0f32;
    let mut acc03 = 0.0f32;
    let mut acc10 = 0.0f32;
    let mut acc11 = 0.0f32;
    let mut acc12 = 0.0f32;
    let mut acc13 = 0.0f32;
    let mut acc20 = 0.0f32;
    let mut acc21 = 0.0f32;
    let mut acc22 = 0.0f32;
    let mut acc23 = 0.0f32;
    let mut acc30 = 0.0f32;
    let mut acc31 = 0.0f32;
    let mut acc32 = 0.0f32;
    let mut acc33 = 0.0f32;

    let row_load = tid / 8usize;
    let kw_load = tid % 8usize;
    let w_row = tid / 4usize;
    let w_sub = tid % 4usize;
    let w_half = w_sub / 2usize;
    let w_part = w_sub % 2usize;
    let gr_w = r_base + w_row;
    let w_valid = gr_w < rows_u;
    let w_sh_bits = (w_part * 16usize) as u32;
    let wq_dst = w_row * 9usize + w_half * 4usize + w_part * 2usize;

    for blk in 0..bpr {
        let blk_w = blk * 8usize + kw_load;
        let gb0 = b_base + row_load;
        let gb1 = gb0 + 32usize;
        let xw0 = if gb0 < batch_u {
            x_qs[gb0 * x_words_per_row + blk_w]
        } else {
            0u32
        };
        let xw1 = if gb1 < batch_u {
            x_qs[gb1 * x_words_per_row + blk_w]
        } else {
            0u32
        };
        sh_xq[row_load * 9usize + kw_load] = xw0;
        sh_xq[(row_load + 32usize) * 9usize + kw_load] = xw1;

        let mut s0 = dp4a(ones, i32::reinterpret(xw0), 0i32);
        s0 += plane_shuffle_xor(s0, 1u32);
        s0 += plane_shuffle_xor(s0, 2u32);
        s0 += plane_shuffle_xor(s0, 4u32);
        if kw_load == 0usize {
            sh_xsum[row_load] = 7.5f32 * f32::cast_from(s0);
        }
        let mut s1 = dp4a(ones, i32::reinterpret(xw1), 0i32);
        s1 += plane_shuffle_xor(s1, 1u32);
        s1 += plane_shuffle_xor(s1, 2u32);
        s1 += plane_shuffle_xor(s1, 4u32);
        if kw_load == 0usize {
            sh_xsum[row_load + 32usize] = 7.5f32 * f32::cast_from(s1);
        }

        let (hh, ll) = if w_valid {
            let w_idx = (gr_w * bpr + blk) * 2usize + w_half;
            (plane_hi[w_idx], plane_lo[w_idx])
        } else {
            (0u32, 0u32)
        };
        sh_wq[wq_dst] = u32::reinterpret(uprog24_u8x4(hh >> w_sh_bits, ll >> w_sh_bits));
        sh_wq[wq_dst + 1usize] = u32::reinterpret(uprog24_u8x4(
            hh >> (w_sh_bits + 8u32),
            ll >> (w_sh_bits + 8u32),
        ));

        if tid < 64usize {
            let gb = b_base + tid;
            let gr = r_base + tid;
            sh_xd[tid] = if gb < batch_u {
                x_scales[gb * bpr + blk]
            } else {
                0.0f32
            };
            sh_wd[tid] = if gr < rows_u {
                let rq = gr / 4usize;
                let sc_sh = ((gr % 4usize) * 8usize) as u32;
                unpack_ue5m3(scales[rq * bpr + blk] >> sc_sh)
            } else {
                0.0f32
            };
        }
        sync_cube();

        let mut q00 = 0i32;
        let mut q01 = 0i32;
        let mut q02 = 0i32;
        let mut q03 = 0i32;
        let mut q10 = 0i32;
        let mut q11 = 0i32;
        let mut q12 = 0i32;
        let mut q13 = 0i32;
        let mut q20 = 0i32;
        let mut q21 = 0i32;
        let mut q22 = 0i32;
        let mut q23 = 0i32;
        let mut q30 = 0i32;
        let mut q31 = 0i32;
        let mut q32 = 0i32;
        let mut q33 = 0i32;
        let x_row0 = ty * 4usize;
        let w_row0 = tx * 4usize;
        #[unroll]
        for k_w in 0..8usize {
            let x0 = i32::reinterpret(sh_xq[x_row0 * 9usize + k_w]);
            let x1 = i32::reinterpret(sh_xq[(x_row0 + 1usize) * 9usize + k_w]);
            let x2 = i32::reinterpret(sh_xq[(x_row0 + 2usize) * 9usize + k_w]);
            let x3 = i32::reinterpret(sh_xq[(x_row0 + 3usize) * 9usize + k_w]);

            let w0 = i32::reinterpret(sh_wq[w_row0 * 9usize + k_w]);
            let w1 = i32::reinterpret(sh_wq[(w_row0 + 1usize) * 9usize + k_w]);
            let w2 = i32::reinterpret(sh_wq[(w_row0 + 2usize) * 9usize + k_w]);
            let w3 = i32::reinterpret(sh_wq[(w_row0 + 3usize) * 9usize + k_w]);

            q00 = dp4a(x0, w0, q00);
            q01 = dp4a(x0, w1, q01);
            q02 = dp4a(x0, w2, q02);
            q03 = dp4a(x0, w3, q03);

            q10 = dp4a(x1, w0, q10);
            q11 = dp4a(x1, w1, q11);
            q12 = dp4a(x1, w2, q12);
            q13 = dp4a(x1, w3, q13);

            q20 = dp4a(x2, w0, q20);
            q21 = dp4a(x2, w1, q21);
            q22 = dp4a(x2, w2, q22);
            q23 = dp4a(x2, w3, q23);

            q30 = dp4a(x3, w0, q30);
            q31 = dp4a(x3, w1, q31);
            q32 = dp4a(x3, w2, q32);
            q33 = dp4a(x3, w3, q33);
        }

        let dw0 = sh_wd[w_row0];
        let dw1 = sh_wd[w_row0 + 1usize];
        let dw2 = sh_wd[w_row0 + 2usize];
        let dw3 = sh_wd[w_row0 + 3usize];

        let dx0 = sh_xd[x_row0];
        let xs0 = sh_xsum[x_row0];
        acc00 = fma(f32::cast_from(q00) - xs0, dx0 * dw0, acc00);
        acc01 = fma(f32::cast_from(q01) - xs0, dx0 * dw1, acc01);
        acc02 = fma(f32::cast_from(q02) - xs0, dx0 * dw2, acc02);
        acc03 = fma(f32::cast_from(q03) - xs0, dx0 * dw3, acc03);

        let dx1 = sh_xd[x_row0 + 1usize];
        let xs1 = sh_xsum[x_row0 + 1usize];
        acc10 = fma(f32::cast_from(q10) - xs1, dx1 * dw0, acc10);
        acc11 = fma(f32::cast_from(q11) - xs1, dx1 * dw1, acc11);
        acc12 = fma(f32::cast_from(q12) - xs1, dx1 * dw2, acc12);
        acc13 = fma(f32::cast_from(q13) - xs1, dx1 * dw3, acc13);

        let dx2 = sh_xd[x_row0 + 2usize];
        let xs2 = sh_xsum[x_row0 + 2usize];
        acc20 = fma(f32::cast_from(q20) - xs2, dx2 * dw0, acc20);
        acc21 = fma(f32::cast_from(q21) - xs2, dx2 * dw1, acc21);
        acc22 = fma(f32::cast_from(q22) - xs2, dx2 * dw2, acc22);
        acc23 = fma(f32::cast_from(q23) - xs2, dx2 * dw3, acc23);

        let dx3 = sh_xd[x_row0 + 3usize];
        let xs3 = sh_xsum[x_row0 + 3usize];
        acc30 = fma(f32::cast_from(q30) - xs3, dx3 * dw0, acc30);
        acc31 = fma(f32::cast_from(q31) - xs3, dx3 * dw1, acc31);
        acc32 = fma(f32::cast_from(q32) - xs3, dx3 * dw2, acc32);
        acc33 = fma(f32::cast_from(q33) - xs3, dx3 * dw3, acc33);
        sync_cube();
    }

    let gm0 = b_base + ty * 4usize;
    let gn0 = r_base + tx * 4usize;
    if gm0 < batch_u {
        let off = gm0 * rows_u + gn0;
        if gn0 < rows_u {
            out[off] = acc00;
        }
        if gn0 + 1usize < rows_u {
            out[off + 1usize] = acc01;
        }
        if gn0 + 2usize < rows_u {
            out[off + 2usize] = acc02;
        }
        if gn0 + 3usize < rows_u {
            out[off + 3usize] = acc03;
        }
    }
    if gm0 + 1usize < batch_u {
        let off = (gm0 + 1usize) * rows_u + gn0;
        if gn0 < rows_u {
            out[off] = acc10;
        }
        if gn0 + 1usize < rows_u {
            out[off + 1usize] = acc11;
        }
        if gn0 + 2usize < rows_u {
            out[off + 2usize] = acc12;
        }
        if gn0 + 3usize < rows_u {
            out[off + 3usize] = acc13;
        }
    }
    if gm0 + 2usize < batch_u {
        let off = (gm0 + 2usize) * rows_u + gn0;
        if gn0 < rows_u {
            out[off] = acc20;
        }
        if gn0 + 1usize < rows_u {
            out[off + 1usize] = acc21;
        }
        if gn0 + 2usize < rows_u {
            out[off + 2usize] = acc22;
        }
        if gn0 + 3usize < rows_u {
            out[off + 3usize] = acc23;
        }
    }
    if gm0 + 3usize < batch_u {
        let off = (gm0 + 3usize) * rows_u + gn0;
        if gn0 < rows_u {
            out[off] = acc30;
        }
        if gn0 + 1usize < rows_u {
            out[off + 1usize] = acc31;
        }
        if gn0 + 2usize < rows_u {
            out[off + 2usize] = acc32;
        }
        if gn0 + 3usize < rows_u {
            out[off + 3usize] = acc33;
        }
    }
}

/// Hardware WMMA (`16x16x16` `f16 -> f32`) **U_PROG24 (4.25 bpw)** GEMM kernel.
/// `4` waves/WG (`CubeDim = 128`) tile `64` tokens x `64` output rows across `K` in `32`-element blocks.
#[allow(clippy::too_many_arguments)]
#[cube(launch_unchecked)]
fn gemm_uprog24_full_wmma_tile16_kernel(
    plane_hi: &[u32],
    plane_lo: &[u32],
    scales: &[u32],
    x_rot: &[Vector<f32, Const<4>>],
    out: &mut [f32],
    rows: u32,
    cols: u32,
    batch: u32,
) {
    let tid = UNIT_POS_X as usize;
    let p = tid / 32usize;
    let lane = tid % 32usize;
    let n_tiles = CUBE_COUNT_X as usize;
    let swz = crate::gemm::swizzle_tile_packed();
    let r_base = (swz % n_tiles) * 64usize;
    let t_base = (swz / n_tiles) * 64usize;

    let rows_u = rows as usize;
    let cols_u = cols as usize;
    let batch_u = batch as usize;
    let bpr = cols_u / 32usize;
    let vec4_cols = cols_u / 4usize;

    let mut sh_x = Shared::<[f16]>::new_slice(64usize * 40usize);
    let mut sh_w = Shared::<[f16]>::new_slice(64usize * 40usize);
    let mut sh_out = Shared::<[f32]>::new_slice(4usize * 256usize);

    let wm = p / 2usize;
    let wn = p % 2usize;
    let c00 = cmma::Matrix::<f32>::from_value(
        MatrixIdent::Accumulator,
        16usize,
        16usize,
        16usize,
        MatrixLayout::Undefined,
        0.0f32,
    );
    let c01 = cmma::Matrix::<f32>::from_value(
        MatrixIdent::Accumulator,
        16usize,
        16usize,
        16usize,
        MatrixLayout::Undefined,
        0.0f32,
    );
    let c10 = cmma::Matrix::<f32>::from_value(
        MatrixIdent::Accumulator,
        16usize,
        16usize,
        16usize,
        MatrixLayout::Undefined,
        0.0f32,
    );
    let c11 = cmma::Matrix::<f32>::from_value(
        MatrixIdent::Accumulator,
        16usize,
        16usize,
        16usize,
        MatrixLayout::Undefined,
        0.0f32,
    );
    let mut a0 = unsafe {
        cmma::Matrix::<f16>::uninitialized(
            MatrixIdent::A,
            16usize,
            16usize,
            16usize,
            MatrixLayout::RowMajor,
        )
    };
    let mut a1 = unsafe {
        cmma::Matrix::<f16>::uninitialized(
            MatrixIdent::A,
            16usize,
            16usize,
            16usize,
            MatrixLayout::RowMajor,
        )
    };
    let mut b_mat = unsafe {
        cmma::Matrix::<f16>::uninitialized(
            MatrixIdent::B,
            16usize,
            16usize,
            16usize,
            MatrixLayout::ColMajor,
        )
    };

    let t_in_pass = tid / 8usize;
    let k_v = tid % 8usize;

    let r_loc = tid / 2usize;
    let half = tid % 2usize;
    let gr = r_base + r_loc;
    let row_valid = gr < rows_u;
    let rq = gr / 4usize;
    let r_in_q = gr & 3usize;
    let sc_sh = (r_in_q * 8usize) as u32;
    let row_off = if row_valid { gr * bpr * 2usize } else { 0usize };
    let w_sh_off = r_loc * 40usize + half * 16usize;

    for blk in 0..bpr {
        #[unroll]
        for pass in 0..4usize {
            let t_loc = pass * 16usize + t_in_pass;
            let gt = t_base + t_loc;
            let tx_off = t_loc * 40usize + k_v * 4usize;
            if gt < batch_u {
                let xv = x_rot[gt * vec4_cols + blk * 8usize + k_v];
                #[unroll]
                for c in 0..4usize {
                    sh_x[tx_off + c] = f16::cast_from(xv.extract(c));
                }
            } else {
                let z = f16::new(0.0f32);
                #[unroll]
                for c in 0..4usize {
                    sh_x[tx_off + c] = z;
                }
            }
        }

        if row_valid {
            let s = unpack_ue5m3(scales[rq * bpr + blk] >> sc_sh);
            let off = row_off + blk * 2usize + half;
            let mut h = plane_hi[off];
            let mut l = plane_lo[off];
            #[unroll]
            for i in 0..16usize {
                let q = ((h & 3u32) << 2u32) | (l & 3u32);
                sh_w[w_sh_off + i] = f16::cast_from(s * (f32::cast_from(q) - 7.5f32));
                h >>= 2u32;
                l >>= 2u32;
            }
        } else {
            let z = f16::new(0.0f32);
            #[unroll]
            for i in 0..16usize {
                sh_w[w_sh_off + i] = z;
            }
        }
        sync_cube();

        #[unroll]
        for k_sub in 0..2usize {
            let k_off = k_sub * 16usize;
            cmma::load(
                &mut a0,
                sh_x.slice((wm * 32usize) * 40usize + k_off, 2560usize),
                40u32,
            );
            cmma::load(
                &mut a1,
                sh_x.slice((wm * 32usize + 16usize) * 40usize + k_off, 2560usize),
                40u32,
            );
            cmma::load(
                &mut b_mat,
                sh_w.slice((wn * 32usize) * 40usize + k_off, 2560usize),
                40u32,
            );
            cmma::execute(&a0, &b_mat, &c00, &c00);
            cmma::execute(&a1, &b_mat, &c10, &c10);
            cmma::load(
                &mut b_mat,
                sh_w.slice((wn * 32usize + 16usize) * 40usize + k_off, 2560usize),
                40u32,
            );
            cmma::execute(&a0, &b_mat, &c01, &c01);
            cmma::execute(&a1, &b_mat, &c11, &c11);
        }
        sync_cube();
    }

    let sh_base = p * 256usize;
    let wt0 = t_base + wm * 32usize;
    let wt1 = wt0 + 16usize;
    let wr0 = r_base + wn * 32usize;
    let wr1 = wr0 + 16usize;

    cmma::store(
        sh_out.slice_mut(sh_base, sh_base + 256usize),
        &c00,
        16u32,
        MatrixLayout::RowMajor,
    );
    sync_plane();
    #[unroll]
    for e in 0..8usize {
        let idx = lane + e * 32usize;
        let ot = wt0 + (idx / 16usize);
        let orow = wr0 + (idx % 16usize);
        if ot < batch_u && orow < rows_u {
            out[ot * rows_u + orow] = sh_out[sh_base + idx];
        }
    }
    sync_plane();

    cmma::store(
        sh_out.slice_mut(sh_base, sh_base + 256usize),
        &c01,
        16u32,
        MatrixLayout::RowMajor,
    );
    sync_plane();
    #[unroll]
    for e in 0..8usize {
        let idx = lane + e * 32usize;
        let ot = wt0 + (idx / 16usize);
        let orow = wr1 + (idx % 16usize);
        if ot < batch_u && orow < rows_u {
            out[ot * rows_u + orow] = sh_out[sh_base + idx];
        }
    }
    sync_plane();

    cmma::store(
        sh_out.slice_mut(sh_base, sh_base + 256usize),
        &c10,
        16u32,
        MatrixLayout::RowMajor,
    );
    sync_plane();
    #[unroll]
    for e in 0..8usize {
        let idx = lane + e * 32usize;
        let ot = wt1 + (idx / 16usize);
        let orow = wr0 + (idx % 16usize);
        if ot < batch_u && orow < rows_u {
            out[ot * rows_u + orow] = sh_out[sh_base + idx];
        }
    }
    sync_plane();

    cmma::store(
        sh_out.slice_mut(sh_base, sh_base + 256usize),
        &c11,
        16u32,
        MatrixLayout::RowMajor,
    );
    sync_plane();
    #[unroll]
    for e in 0..8usize {
        let idx = lane + e * 32usize;
        let ot = wt1 + (idx / 16usize);
        let orow = wr1 + (idx % 16usize);
        if ot < batch_u && orow < rows_u {
            out[ot * rows_u + orow] = sh_out[sh_base + idx];
        }
    }
}

#[cube]
#[allow(clippy::too_many_arguments)]
fn dequant_uprog24_half_lut(
    plane_hi: &[u32],
    plane_lo: &[u32],
    scales: &[u32],
    sh_w: &mut Shared<[f16]>,
    sh_lut: &Shared<[Vector<f16, Const<2>>]>,
    row_valid: bool,
    row_off: usize,
    rq: usize,
    sc_sh: u32,
    bpr: usize,
    blk_idx: usize,
    half: usize,
    w_sh_off: usize,
    four_v: Vector<f16, Const<2>>,
) {
    if row_valid {
        let s = unpack_ue5m3(scales[rq * bpr + blk_idx] >> sc_sh);
        let s_v = Vector::<f16, Const<2>>::new(f16::cast_from(s));
        let bias_v = Vector::<f16, Const<2>>::new(f16::cast_from(-7.5f32 * s));
        let off = row_off + blk_idx * 2usize + half;
        let mut h = plane_hi[off];
        let mut l = plane_lo[off];
        #[unroll]
        for pair in 0..8usize {
            let v = fma(
                sh_lut[(h & 15u32) as usize],
                four_v,
                sh_lut[(l & 15u32) as usize],
            );
            let w2 = fma(v, s_v, bias_v);
            sh_w[w_sh_off + pair * 2usize] = w2.extract(0usize);
            sh_w[w_sh_off + pair * 2usize + 1usize] = w2.extract(1usize);
            h >>= 4u32;
            l >>= 4u32;
        }
    } else {
        let z = f16::new(0.0f32);
        #[unroll]
        for i in 0..16usize {
            sh_w[w_sh_off + i] = z;
        }
    }
}

/// 16-wave/CU (`21,568 B` LDS -> 2 WGs/CU, `CubeDim=256`) coalesced `K_tile = 64` WMMA (`64 x 64`)
/// prefill GEMM for `U_PROG24`: 1-pass `plane_hi`/`plane_lo` load + packed `Vector<f16, 2>` LUT dequant.
#[allow(clippy::too_many_arguments)]
#[cube(launch_unchecked)]
fn gemm_uprog24_full_wmma_tile64_k64_kernel(
    plane_hi: &[u32],
    plane_lo: &[u32],
    scales: &[u32],
    x_rot: &[Vector<f32, Const<4>>],
    out: &mut [f32],
    rows: u32,
    cols: u32,
    batch: u32,
) {
    let tid = UNIT_POS_X as usize;
    let p = tid / 32usize;
    let lane = tid % 32usize;
    let n_tiles = CUBE_COUNT_X as usize;
    let swz = crate::gemm::swizzle_tile_packed();
    let r_base = (swz % n_tiles) * 64usize;
    let t_base = (swz / n_tiles) * 64usize;

    let rows_u = rows as usize;
    let cols_u = cols as usize;
    let batch_u = batch as usize;
    let bpr = cols_u / 32usize;
    let vec4_cols = cols_u / 4usize;

    // 21,568 B total LDS (<= 32 KB -> 2 WGs/CU = 16 waves/CU on RDNA 3.5).
    let mut sh_x = Shared::<[f16]>::new_slice(64usize * 68usize);
    let mut sh_w = Shared::<[f16]>::new_slice(64usize * 68usize);
    let mut sh_out = Shared::<[f32]>::new_slice(4usize * 256usize);
    let mut sh_lut = Shared::<[Vector<f16, Const<2>>]>::new_slice(16usize);

    if tid < 16usize {
        let mut v = Vector::<f16, Const<2>>::empty();
        v.insert(0usize, f16::cast_from(tid & 3usize));
        v.insert(1usize, f16::cast_from((tid >> 2usize) & 3usize));
        sh_lut[tid] = v;
    }
    sync_cube();

    let wm = p / 4usize;
    let wn = p % 4usize;
    let c0 = cmma::Matrix::<f32>::from_value(
        MatrixIdent::Accumulator,
        16usize,
        16usize,
        16usize,
        MatrixLayout::Undefined,
        0.0f32,
    );
    let c1 = cmma::Matrix::<f32>::from_value(
        MatrixIdent::Accumulator,
        16usize,
        16usize,
        16usize,
        MatrixLayout::Undefined,
        0.0f32,
    );
    let mut a_mat = unsafe {
        cmma::Matrix::<f16>::uninitialized(
            MatrixIdent::A,
            16usize,
            16usize,
            16usize,
            MatrixLayout::RowMajor,
        )
    };
    let mut b_mat = unsafe {
        cmma::Matrix::<f16>::uninitialized(
            MatrixIdent::B,
            16usize,
            16usize,
            16usize,
            MatrixLayout::ColMajor,
        )
    };

    // 16 threads/row x 16 rows/pass x 4 passes -> coalesced vec4 loads for X[64 x 64].
    let t_in_pass = tid / 16usize;
    let k_v = tid % 16usize;

    // 4 threads/row x 64 rows in 1 single pass -> contiguous plane_hi/plane_lo loads for W[64 x 64].
    let r_loc = tid / 4usize;
    let w_k = tid % 4usize;
    let blk_sub = w_k / 2usize;
    let half = w_k % 2usize;
    let gr = r_base + r_loc;
    let row_valid = gr < rows_u;
    let rq = gr / 4usize;
    let sc_sh = ((gr & 3usize) * 8usize) as u32;
    let row_off = if row_valid { gr * bpr * 2usize } else { 0usize };
    let w_sh_off = r_loc * 68usize + w_k * 16usize;
    let four_v = Vector::<f16, Const<2>>::new(f16::new(4.0f32));

    let mut blk_base = 0usize;
    while blk_base < bpr {
        let x_vec_base = blk_base * 8usize + k_v;
        #[unroll]
        for pass in 0..4usize {
            let t_loc = pass * 16usize + t_in_pass;
            let gt = t_base + t_loc;
            let tx_off = t_loc * 68usize + k_v * 4usize;
            if gt < batch_u {
                let xv = x_rot[gt * vec4_cols + x_vec_base];
                #[unroll]
                for c in 0..4usize {
                    sh_x[tx_off + c] = f16::cast_from(xv.extract(c));
                }
            } else {
                let z = f16::new(0.0f32);
                #[unroll]
                for c in 0..4usize {
                    sh_x[tx_off + c] = z;
                }
            }
        }

        let blk_idx = blk_base + blk_sub;
        dequant_uprog24_half_lut(
            plane_hi, plane_lo, scales, &mut sh_w, &sh_lut, row_valid, row_off, rq, sc_sh, bpr,
            blk_idx, half, w_sh_off, four_v,
        );
        sync_cube();

        let x_m0_base = (wm * 32usize) * 68usize;
        let x_m1_base = (wm * 32usize + 16usize) * 68usize;
        let w_n_base = (wn * 16usize) * 68usize;
        #[unroll]
        for k_sub in 0..4usize {
            let k_off = k_sub * 16usize;
            cmma::load(
                &mut b_mat,
                sh_w.slice(w_n_base + k_off, 64usize * 68usize),
                68u32,
            );
            cmma::load(
                &mut a_mat,
                sh_x.slice(x_m0_base + k_off, 64usize * 68usize),
                68u32,
            );
            cmma::execute(&a_mat, &b_mat, &c0, &c0);
            cmma::load(
                &mut a_mat,
                sh_x.slice(x_m1_base + k_off, 64usize * 68usize),
                68u32,
            );
            cmma::execute(&a_mat, &b_mat, &c1, &c1);
        }
        sync_cube();

        blk_base += 2usize;
    }

    let sh_base = wn * 256usize;
    let wt0 = t_base + wm * 32usize;
    let wt1 = wt0 + 16usize;
    let wr0 = r_base + wn * 16usize;

    if wm == 0usize {
        cmma::store(
            sh_out.slice_mut(sh_base, sh_base + 256usize),
            &c0,
            16u32,
            MatrixLayout::RowMajor,
        );
        sync_plane();
        #[unroll]
        for e in 0..8usize {
            let idx = lane + e * 32usize;
            let ot = wt0 + (idx / 16usize);
            let orow = wr0 + (idx % 16usize);
            if ot < batch_u && orow < rows_u {
                out[ot * rows_u + orow] = sh_out[sh_base + idx];
            }
        }
        sync_plane();

        cmma::store(
            sh_out.slice_mut(sh_base, sh_base + 256usize),
            &c1,
            16u32,
            MatrixLayout::RowMajor,
        );
        sync_plane();
        #[unroll]
        for e in 0..8usize {
            let idx = lane + e * 32usize;
            let ot = wt1 + (idx / 16usize);
            let orow = wr0 + (idx % 16usize);
            if ot < batch_u && orow < rows_u {
                out[ot * rows_u + orow] = sh_out[sh_base + idx];
            }
        }
    }
    sync_cube();

    if wm == 1usize {
        cmma::store(
            sh_out.slice_mut(sh_base, sh_base + 256usize),
            &c0,
            16u32,
            MatrixLayout::RowMajor,
        );
        sync_plane();
        #[unroll]
        for e in 0..8usize {
            let idx = lane + e * 32usize;
            let ot = wt0 + (idx / 16usize);
            let orow = wr0 + (idx % 16usize);
            if ot < batch_u && orow < rows_u {
                out[ot * rows_u + orow] = sh_out[sh_base + idx];
            }
        }
        sync_plane();

        cmma::store(
            sh_out.slice_mut(sh_base, sh_base + 256usize),
            &c1,
            16u32,
            MatrixLayout::RowMajor,
        );
        sync_plane();
        #[unroll]
        for e in 0..8usize {
            let idx = lane + e * 32usize;
            let ot = wt1 + (idx / 16usize);
            let orow = wr0 + (idx % 16usize);
            if ot < batch_u && orow < rows_u {
                out[ot * rows_u + orow] = sh_out[sh_base + idx];
            }
        }
    }
}

/// High-occupancy `32x32x64` WMMA (`12,864 B` LDS -> 4 WGs/CU) for small-row/small-grid `U_PROG24` GEMMs
/// (e.g. `attn_k`/`attn_v` `[256, 6144]`, `pp64` projections).
#[allow(clippy::too_many_arguments)]
#[cube(launch_unchecked)]
fn gemm_uprog24_full_wmma_tile32_k64_kernel(
    plane_hi: &[u32],
    plane_lo: &[u32],
    scales: &[u32],
    x_rot: &[Vector<f32, Const<4>>],
    out: &mut [f32],
    rows: u32,
    cols: u32,
    batch: u32,
) {
    let tid = UNIT_POS_X as usize;
    let p = tid / 32usize;
    let lane = tid % 32usize;
    let n_tiles = CUBE_COUNT_X as usize;
    let swz = crate::gemm::swizzle_tile_packed();
    let r_base = (swz % n_tiles) * 32usize;
    let t_base = (swz / n_tiles) * 32usize;

    let rows_u = rows as usize;
    let cols_u = cols as usize;
    let batch_u = batch as usize;
    let bpr = cols_u / 32usize;
    let vec4_cols = cols_u / 4usize;

    let mut sh_x = Shared::<[f16]>::new_slice(32usize * 68usize);
    let mut sh_w = Shared::<[f16]>::new_slice(32usize * 68usize);
    let mut sh_out = Shared::<[f32]>::new_slice(4usize * 256usize);
    let mut sh_lut = Shared::<[Vector<f16, Const<2>>]>::new_slice(16usize);

    if tid < 16usize {
        let mut v = Vector::<f16, Const<2>>::empty();
        v.insert(0usize, f16::cast_from(tid & 3usize));
        v.insert(1usize, f16::cast_from((tid >> 2usize) & 3usize));
        sh_lut[tid] = v;
    }
    sync_cube();

    let wm = p / 2usize;
    let wn = p % 2usize;
    let c_mat = cmma::Matrix::<f32>::from_value(
        MatrixIdent::Accumulator,
        16usize,
        16usize,
        16usize,
        MatrixLayout::Undefined,
        0.0f32,
    );
    let mut a_mat = unsafe {
        cmma::Matrix::<f16>::uninitialized(
            MatrixIdent::A,
            16usize,
            16usize,
            16usize,
            MatrixLayout::RowMajor,
        )
    };
    let mut b_mat = unsafe {
        cmma::Matrix::<f16>::uninitialized(
            MatrixIdent::B,
            16usize,
            16usize,
            16usize,
            MatrixLayout::ColMajor,
        )
    };

    let t_in_pass = tid / 16usize;
    let k_v = tid % 16usize;

    let r_loc = tid / 4usize;
    let w_k = tid % 4usize;
    let blk_sub = w_k / 2usize;
    let half = w_k % 2usize;
    let gr = r_base + r_loc;
    let row_valid = gr < rows_u;
    let rq = gr / 4usize;
    let sc_sh = ((gr & 3usize) * 8usize) as u32;
    let row_off = if row_valid { gr * bpr * 2usize } else { 0usize };
    let w_sh_off = r_loc * 68usize + w_k * 16usize;
    let four_v = Vector::<f16, Const<2>>::new(f16::new(4.0f32));

    let mut blk_base = 0usize;
    while blk_base < bpr {
        let x_vec_base = blk_base * 8usize + k_v;
        #[unroll]
        for pass in 0..4usize {
            let t_loc = pass * 8usize + t_in_pass;
            let gt = t_base + t_loc;
            let tx_off = t_loc * 68usize + k_v * 4usize;
            if gt < batch_u {
                let xv = x_rot[gt * vec4_cols + x_vec_base];
                #[unroll]
                for c in 0..4usize {
                    sh_x[tx_off + c] = f16::cast_from(xv.extract(c));
                }
            } else {
                let z = f16::new(0.0f32);
                #[unroll]
                for c in 0..4usize {
                    sh_x[tx_off + c] = z;
                }
            }
        }

        let blk_idx = blk_base + blk_sub;
        dequant_uprog24_half_lut(
            plane_hi, plane_lo, scales, &mut sh_w, &sh_lut, row_valid, row_off, rq, sc_sh, bpr,
            blk_idx, half, w_sh_off, four_v,
        );
        sync_cube();

        let x_m_base = (wm * 16usize) * 68usize;
        let w_n_base = (wn * 16usize) * 68usize;
        #[unroll]
        for k_sub in 0..4usize {
            let k_off = k_sub * 16usize;
            cmma::load(
                &mut a_mat,
                sh_x.slice(x_m_base + k_off, 32usize * 68usize),
                68u32,
            );
            cmma::load(
                &mut b_mat,
                sh_w.slice(w_n_base + k_off, 32usize * 68usize),
                68u32,
            );
            cmma::execute(&a_mat, &b_mat, &c_mat, &c_mat);
        }
        sync_cube();

        blk_base += 2usize;
    }

    let sh_base = p * 256usize;
    let wt0 = t_base + wm * 16usize;
    let wr0 = r_base + wn * 16usize;
    cmma::store(
        sh_out.slice_mut(sh_base, sh_base + 256usize),
        &c_mat,
        16u32,
        MatrixLayout::RowMajor,
    );
    sync_plane();
    #[unroll]
    for e in 0..8usize {
        let idx = lane + e * 32usize;
        let ot = wt0 + (idx / 16usize);
        let orow = wr0 + (idx % 16usize);
        if ot < batch_u && orow < rows_u {
            out[ot * rows_u + orow] = sh_out[sh_base + idx];
        }
    }
}

/// Shared-memory tiled `f32` **U_PROG24 (4.25 bpw)** GEMM (`BM=64` tokens x `BN=64` rows x `BK=32`).
#[cube]
pub(crate) fn pack_f32_v4(a: f32, b: f32, c: f32, d: f32) -> Vector<f32, Const<4>> {
    let mut v = Vector::<f32, Const<4>>::empty();
    v.insert(0usize, a);
    v.insert(1usize, b);
    v.insert(2usize, c);
    v.insert(3usize, d);
    v
}

#[cube]
fn u4_to_f32_unsigned_magic(q: u32) -> f32 {
    f32::reinterpret(0x4B00_0000u32 | (q & 0x0Fu32)) - 8388608.0f32
}

#[cube]
fn store_uprog_col4(
    out: &mut [f32],
    gb: usize,
    g_m0: usize,
    batch_u: usize,
    rows_u: usize,
    cv: Vector<f32, Const<4>>,
) {
    if gb < batch_u {
        let row_off = gb * rows_u + g_m0;
        #[unroll]
        for cr in 0..4usize {
            if g_m0 + cr < rows_u {
                out[row_off + cr] = cv.extract(cr);
            }
        }
    }
}

/// High-throughput `64x64x32` `vec4`-shared F32 register-tiled UPROG24 prefill GEMM (`4x8` tile, `CubeDim = 128`).
#[allow(clippy::too_many_arguments)]
#[cube(launch_unchecked)]
fn gemm_uprog24_full_tiled_f32_kernel(
    plane_hi: &[u32],
    plane_lo: &[u32],
    scales: &[u32],
    x_rot: &[Vector<f32, Const<4>>],
    out: &mut [f32],
    rows: u32,
    cols: u32,
    batch: u32,
) {
    let tid = UNIT_POS_X as usize;
    let t_base = (CUBE_POS_Y as usize) * 64usize;
    let r_base = (CUBE_POS_X as usize) * 64usize;

    let rows_u = rows as usize;
    let cols_u = cols as usize;
    let batch_u = batch as usize;
    let bpr = cols_u / 32usize;
    let vec4_cols = cols_u / 4usize;

    let mut buf_x = Shared::<[Vector<f32, Const<4>>]>::new_slice(512usize);
    let mut buf_w = Shared::<[Vector<f32, Const<4>>]>::new_slice(512usize);

    let mut c0 = Vector::<f32, Const<4>>::new(0.0f32);
    let mut c1 = Vector::<f32, Const<4>>::new(0.0f32);
    let mut c2 = Vector::<f32, Const<4>>::new(0.0f32);
    let mut c3 = Vector::<f32, Const<4>>::new(0.0f32);
    let mut c4 = Vector::<f32, Const<4>>::new(0.0f32);
    let mut c5 = Vector::<f32, Const<4>>::new(0.0f32);
    let mut c6 = Vector::<f32, Const<4>>::new(0.0f32);
    let mut c7 = Vector::<f32, Const<4>>::new(0.0f32);

    let th_r = tid % 16usize;
    let th_c = tid / 16usize;
    let bg0 = th_c * 2usize;
    let bg1 = bg0 + 1usize;

    let mg = tid / 4usize;
    let kc = tid % 4usize;
    let gm0 = r_base + mg * 4usize;
    let gm1 = gm0 + 1usize;
    let gm2 = gm0 + 2usize;
    let gm3 = gm0 + 3usize;
    let v0 = gm0 < rows_u;
    let v1 = gm1 < rows_u;
    let v2 = gm2 < rows_u;
    let v3 = gm3 < rows_u;
    let rq = gm0 / 4usize;
    let w_half = kc / 2usize;
    let w_sub_sh = ((kc % 2usize) * 16usize) as u32;

    let lt = tid % 64usize;
    let l_bg = lt / 4usize;
    let l_kc = lt % 4usize;
    let gt0 = t_base + l_bg * 4usize;
    let gt1 = gt0 + 1usize;
    let gt2 = gt0 + 2usize;
    let gt3 = gt0 + 3usize;

    let mut b_idx = 0usize;
    while b_idx < bpr {
        if tid < 64usize {
            let sw = if v0 { scales[rq * bpr + b_idx] } else { 0u32 };
            let s_vec = pack_f32_v4(
                if v0 { unpack_ue5m3(sw) } else { 0.0f32 },
                if v1 { unpack_ue5m3(sw >> 8u32) } else { 0.0f32 },
                if v2 {
                    unpack_ue5m3(sw >> 16u32)
                } else {
                    0.0f32
                },
                if v3 {
                    unpack_ue5m3(sw >> 24u32)
                } else {
                    0.0f32
                },
            );
            let bias_vec = s_vec * Vector::new(-7.5f32);
            let bp_off = b_idx * 2usize + w_half;
            let hv0 = if v0 {
                plane_hi[gm0 * bpr * 2usize + bp_off]
            } else {
                0u32
            };
            let lv0 = if v0 {
                plane_lo[gm0 * bpr * 2usize + bp_off]
            } else {
                0u32
            };
            let hv1 = if v1 {
                plane_hi[gm1 * bpr * 2usize + bp_off]
            } else {
                0u32
            };
            let lv1 = if v1 {
                plane_lo[gm1 * bpr * 2usize + bp_off]
            } else {
                0u32
            };
            let hv2 = if v2 {
                plane_hi[gm2 * bpr * 2usize + bp_off]
            } else {
                0u32
            };
            let lv2 = if v2 {
                plane_lo[gm2 * bpr * 2usize + bp_off]
            } else {
                0u32
            };
            let hv3 = if v3 {
                plane_hi[gm3 * bpr * 2usize + bp_off]
            } else {
                0u32
            };
            let lv3 = if v3 {
                plane_lo[gm3 * bpr * 2usize + bp_off]
            } else {
                0u32
            };

            let k_base = kc * 8usize;
            #[unroll]
            for i in 0..8usize {
                let sh = w_sub_sh + (i * 2usize) as u32;
                let q0 = (((hv0 >> sh) & 3u32) << 2u32) | ((lv0 >> sh) & 3u32);
                let q1 = (((hv1 >> sh) & 3u32) << 2u32) | ((lv1 >> sh) & 3u32);
                let q2 = (((hv2 >> sh) & 3u32) << 2u32) | ((lv2 >> sh) & 3u32);
                let q3 = (((hv3 >> sh) & 3u32) << 2u32) | ((lv3 >> sh) & 3u32);
                let qv = pack_f32_v4(
                    u4_to_f32_unsigned_magic(q0),
                    u4_to_f32_unsigned_magic(q1),
                    u4_to_f32_unsigned_magic(q2),
                    u4_to_f32_unsigned_magic(q3),
                );
                buf_w[(k_base + i) * 16usize + mg] = fma(qv, s_vec, bias_vec);
            }
        } else {
            let kv_base = b_idx * 8usize + l_kc * 2usize;
            let sh_k_base = l_kc * 8usize;
            #[unroll]
            for sub in 0..2usize {
                let kv = kv_base + sub;
                let x0 = if gt0 < batch_u {
                    x_rot[gt0 * vec4_cols + kv]
                } else {
                    Vector::new(0.0f32)
                };
                let x1 = if gt1 < batch_u {
                    x_rot[gt1 * vec4_cols + kv]
                } else {
                    Vector::new(0.0f32)
                };
                let x2 = if gt2 < batch_u {
                    x_rot[gt2 * vec4_cols + kv]
                } else {
                    Vector::new(0.0f32)
                };
                let x3 = if gt3 < batch_u {
                    x_rot[gt3 * vec4_cols + kv]
                } else {
                    Vector::new(0.0f32)
                };
                #[unroll]
                for j in 0..4usize {
                    let kk = sh_k_base + sub * 4usize + j;
                    buf_x[kk * 16usize + l_bg] =
                        pack_f32_v4(x0.extract(j), x1.extract(j), x2.extract(j), x3.extract(j));
                }
            }
        }
        sync_cube();

        let mut k = 0usize;
        while k < 32usize {
            #[unroll]
            for dk in 0..4usize {
                let kk = k + dk;
                let wv = buf_w[kk * 16usize + th_r];
                let x0 = buf_x[kk * 16usize + bg0];
                let x1 = buf_x[kk * 16usize + bg1];
                c0 = fma(wv, Vector::new(x0.extract(0usize)), c0);
                c1 = fma(wv, Vector::new(x0.extract(1usize)), c1);
                c2 = fma(wv, Vector::new(x0.extract(2usize)), c2);
                c3 = fma(wv, Vector::new(x0.extract(3usize)), c3);
                c4 = fma(wv, Vector::new(x1.extract(0usize)), c4);
                c5 = fma(wv, Vector::new(x1.extract(1usize)), c5);
                c6 = fma(wv, Vector::new(x1.extract(2usize)), c6);
                c7 = fma(wv, Vector::new(x1.extract(3usize)), c7);
            }
            k += 4usize;
        }
        sync_cube();
        b_idx += 1usize;
    }

    let g_b0 = t_base + th_c * 8usize;
    let g_m0 = r_base + th_r * 4usize;
    store_uprog_col4(out, g_b0, g_m0, batch_u, rows_u, c0);
    store_uprog_col4(out, g_b0 + 1usize, g_m0, batch_u, rows_u, c1);
    store_uprog_col4(out, g_b0 + 2usize, g_m0, batch_u, rows_u, c2);
    store_uprog_col4(out, g_b0 + 3usize, g_m0, batch_u, rows_u, c3);
    store_uprog_col4(out, g_b0 + 4usize, g_m0, batch_u, rows_u, c4);
    store_uprog_col4(out, g_b0 + 5usize, g_m0, batch_u, rows_u, c5);
    store_uprog_col4(out, g_b0 + 6usize, g_m0, batch_u, rows_u, c6);
    store_uprog_col4(out, g_b0 + 7usize, g_m0, batch_u, rows_u, c7);
}

/// Wave32 `64x64x32` Apple CMMA `8x8x8` kernel for `U_PROG24` weights.
#[cube(launch_unchecked)]
#[allow(clippy::too_many_arguments)]
fn gemm_uprog24_full_cmma8_64x64_metal_kernel(
    plane_hi: &[u32],
    plane_lo: &[u32],
    scales: &[u32],
    x_rot: &[Vector<f32, Const<4>>],
    out: &mut [f32],
    rows: u32,
    cols: u32,
    batch: u32,
) {
    let tid = UNIT_POS_X as usize;
    let p = PLANE_POS as usize;
    let lane = UNIT_POS_PLANE as usize;
    let n_tiles = CUBE_COUNT_X as usize;
    let swz = crate::gemm::swizzle_tile_packed();
    let r_base = (swz % n_tiles) * 64usize;
    let b_base = (swz / n_tiles) * 64usize;
    let batch_u = batch as usize;
    let rows_u = rows as usize;
    let cols_u = cols as usize;
    let bpr = cols_u / 32usize;
    let vec4_cols = cols_u / 4usize;

    let mut sh_x = Shared::<[f16]>::new_slice(2560usize);
    let mut sh_w = Shared::<[f16]>::new_slice(2560usize);
    let mut sh_out = Shared::<[f32]>::new_slice(512usize);

    let c00 = cmma::Matrix::<f32>::from_value(
        MatrixIdent::Accumulator,
        8usize,
        8usize,
        8usize,
        MatrixLayout::Undefined,
        0.0f32,
    );
    let c01 = cmma::Matrix::<f32>::from_value(
        MatrixIdent::Accumulator,
        8usize,
        8usize,
        8usize,
        MatrixLayout::Undefined,
        0.0f32,
    );
    let c10 = cmma::Matrix::<f32>::from_value(
        MatrixIdent::Accumulator,
        8usize,
        8usize,
        8usize,
        MatrixLayout::Undefined,
        0.0f32,
    );
    let c11 = cmma::Matrix::<f32>::from_value(
        MatrixIdent::Accumulator,
        8usize,
        8usize,
        8usize,
        MatrixLayout::Undefined,
        0.0f32,
    );
    let c20 = cmma::Matrix::<f32>::from_value(
        MatrixIdent::Accumulator,
        8usize,
        8usize,
        8usize,
        MatrixLayout::Undefined,
        0.0f32,
    );
    let c21 = cmma::Matrix::<f32>::from_value(
        MatrixIdent::Accumulator,
        8usize,
        8usize,
        8usize,
        MatrixLayout::Undefined,
        0.0f32,
    );
    let c30 = cmma::Matrix::<f32>::from_value(
        MatrixIdent::Accumulator,
        8usize,
        8usize,
        8usize,
        MatrixLayout::Undefined,
        0.0f32,
    );
    let c31 = cmma::Matrix::<f32>::from_value(
        MatrixIdent::Accumulator,
        8usize,
        8usize,
        8usize,
        MatrixLayout::Undefined,
        0.0f32,
    );

    let w_r = tid / 4usize;
    let w_kc = tid % 4usize;
    let half = w_kc / 2usize;
    let sub_sh = ((w_kc % 2usize) * 16usize) as u32;
    let gr = r_base + w_r;
    let row_valid = gr < rows_u;
    let rq = gr / 4usize;
    let sc_sh = ((gr & 3usize) * 8usize) as u32;
    let sh_w_off = w_r * 40usize + w_kc * 8usize;

    for blk in 0..bpr {
        crate::gemm::cmma8_load_x_64x32(
            x_rot, &mut sh_x, tid, blk, b_base, batch_u, vec4_cols, 1.0f32,
        );
        if row_valid {
            let s = unpack_ue5m3(scales[rq * bpr + blk] >> sc_sh);
            let bp = gr * bpr * 2usize + blk * 2usize + half;
            let hv = plane_hi[bp];
            let lv = plane_lo[bp];
            #[unroll]
            for i in 0..8usize {
                let sh = sub_sh + (i * 2usize) as u32;
                let q = (((hv >> sh) & 3u32) << 2u32) | ((lv >> sh) & 3u32);
                sh_w[sh_w_off + i] = f16::cast_from((f32::cast_from(q) - 7.5f32) * s);
            }
        } else {
            let z = f16::new(0.0f32);
            #[unroll]
            for i in 0..8usize {
                sh_w[sh_w_off + i] = z;
            }
        }
        sync_cube();
        crate::gemm::cmma8_64x64_step_bk32(
            &sh_x,
            &sh_w,
            &c00,
            &c01,
            &c10,
            &c11,
            &c20,
            &c21,
            &c30,
            &c31,
            p / 4usize,
            p % 4usize,
        );
        sync_cube();
    }
    crate::gemm::store_cmma8_64x64_tiles(
        &mut sh_out,
        out,
        &c00,
        &c01,
        &c10,
        &c11,
        &c20,
        &c21,
        &c30,
        &c31,
        p,
        lane,
        b_base + (p / 4usize) * 32usize,
        r_base + (p % 4usize) * 16usize,
        batch_u,
        rows_u,
        1.0f32,
    );
}

#[allow(clippy::too_many_arguments)]
pub fn gemv_uprog24_full_q8_1_dp4a(
    dev: &UmaDevice,
    plane_hi: &GpuBuffer,
    plane_lo: &GpuBuffer,
    scales: &GpuBuffer,
    x_q8_qs: &GpuBuffer,
    x_q8_scales: &GpuBuffer,
    out: &GpuBuffer,
    rows: usize,
    cols: usize,
) {
    assert!(
        cols.is_multiple_of(32)
            && plane_hi.len.is_multiple_of(2)
            && plane_lo.len.is_multiple_of(2)
            && x_q8_qs.len.is_multiple_of(4)
            && dev.plane_size_min >= 16,
        "gemv_uprog24_full_q8_1_dp4a requires cols%32==0, vec2 weights, vec4 q8_1, plane_size_min>=16"
    );
    let cube_dim = 64u32;
    let total_cubes = (rows as u32).div_ceil(8).max(1);
    let cubes_y = total_cubes.div_ceil(65535).max(1);
    let cubes_x = total_cubes.div_ceil(cubes_y).min(65535).max(1);
    unsafe {
        gemv_uprog24_full_q8_1_dp4a_pair_w16_kernel::launch_unchecked(
            &dev.client,
            CubeCount::Static(cubes_x, cubes_y, 1),
            CubeDim::new_1d(cube_dim),
            plane_hi.as_vec2_arg(),
            plane_lo.as_vec2_arg(),
            scales.as_arg(),
            x_q8_qs.as_vec4_arg(),
            x_q8_scales.as_arg(),
            out.as_arg(),
            rows as u32,
            cols as u32,
            cubes_x,
        );
    }
    dev.record_launch();
}

/// Low-VGPR Wave32/Wave64 Row-Pair `U_PROG24` `dp4a` GEMV consuming precomputed `x_sums`:
/// linearity-splits `plane_hi` and `plane_lo` passes and defers scale/sum loads until after loops.
#[cube(launch_unchecked)]
#[allow(clippy::too_many_arguments)]
fn gemv_uprog24_full_q8_1_blocksum_dp4a_rp_kernel(
    plane_hi: &[Vector<u32, Const<2>>],
    plane_lo: &[Vector<u32, Const<2>>],
    scales: &[u32],
    x_qs: &[Vector<u32, Const<4>>],
    x_scales: &[f32],
    x_sums: &[i32],
    out: &mut [f32],
    rows: u32,
    cols: u32,
    cubes_x: u32,
) {
    let n_planes = CUBE_DIM_X / PLANE_DIM;
    let rp = ((CUBE_POS_Y * cubes_x + CUBE_POS_X) * n_planes + PLANE_POS) as usize;
    let rq = rp / 2usize;
    let sub = rp % 2usize;
    let row0 = rp * 2usize;
    let lane = UNIT_POS_PLANE as usize;
    let stride = PLANE_DIM as usize;
    let rows_u = rows as usize;
    let bpr = (cols as usize) / 32usize;

    let mut acc0 = 0.0f32;
    let mut acc1 = 0.0f32;

    if row0 < rows_u {
        let r1 = if row0 + 1usize < rows_u {
            row0 + 1usize
        } else {
            row0
        };
        let o0 = row0 * bpr;
        let o1 = r1 * bpr;
        let s_sh = (sub * 16usize) as u32;
        let mut b_idx = lane;
        while b_idx < bpr {
            let mut dot_hi0 = 0i32;
            let mut dot_hi1 = 0i32;
            let hv0 = plane_hi[o0 + b_idx];
            let hv1 = plane_hi[o1 + b_idx];
            #[unroll]
            for half in 0..2usize {
                let h0 = hv0.extract(half);
                let h1 = hv1.extract(half);
                let xv = x_qs[b_idx * 2usize + half];
                #[unroll]
                for k4 in 0..4usize {
                    let xw = i32::reinterpret(xv.extract(k4));
                    let sh = (k4 * 8usize) as u32;
                    dot_hi0 = dp4a(i32::reinterpret(spread_2bit_x4(h0 >> sh)), xw, dot_hi0);
                    dot_hi1 = dp4a(i32::reinterpret(spread_2bit_x4(h1 >> sh)), xw, dot_hi1);
                }
            }

            let mut dot_lo0 = 0i32;
            let mut dot_lo1 = 0i32;
            let lv0 = plane_lo[o0 + b_idx];
            let lv1 = plane_lo[o1 + b_idx];
            #[unroll]
            for half in 0..2usize {
                let l0 = lv0.extract(half);
                let l1 = lv1.extract(half);
                let xv = x_qs[b_idx * 2usize + half];
                #[unroll]
                for k4 in 0..4usize {
                    let xw = i32::reinterpret(xv.extract(k4));
                    let sh = (k4 * 8usize) as u32;
                    dot_lo0 = dp4a(i32::reinterpret(spread_2bit_x4(l0 >> sh)), xw, dot_lo0);
                    dot_lo1 = dp4a(i32::reinterpret(spread_2bit_x4(l1 >> sh)), xw, dot_lo1);
                }
            }

            let dot0 = (dot_hi0 << 2i32) + dot_lo0;
            let dot1 = (dot_hi1 << 2i32) + dot_lo1;
            let sp = scales[rq * bpr + b_idx];
            let s0 = unpack_ue5m3(sp >> s_sh);
            let s1 = unpack_ue5m3(sp >> (s_sh + 8u32));
            let xd = x_scales[b_idx];
            let x_bias = 7.5f32 * f32::cast_from(x_sums[b_idx]);
            acc0 = fma(s0 * xd, f32::cast_from(dot0) - x_bias, acc0);
            acc1 = fma(s1 * xd, f32::cast_from(dot1) - x_bias, acc1);
            b_idx += stride;
        }
    }

    let r0 = plane_sum(acc0);
    let r1 = plane_sum(acc1);
    if UNIT_POS_PLANE == 0u32 && row0 < rows_u {
        out[row0] = r0;
        if row0 + 1usize < rows_u {
            out[row0 + 1usize] = r1;
        }
    }
}

#[allow(clippy::too_many_arguments)]
pub fn gemv_uprog24_full_q8_1_blocksum_dp4a(
    dev: &UmaDevice,
    plane_hi: &GpuBuffer,
    plane_lo: &GpuBuffer,
    scales: &GpuBuffer,
    x_q8_qs: &GpuBuffer,
    x_q8_scales: &GpuBuffer,
    x_q8_sums: &GpuBuffer,
    out: &GpuBuffer,
    rows: usize,
    cols: usize,
) {
    assert!(
        cols.is_multiple_of(32)
            && plane_hi.len.is_multiple_of(2)
            && plane_lo.len.is_multiple_of(2)
            && x_q8_qs.len.is_multiple_of(4)
            && dev.plane_size_min >= 16,
        "gemv_uprog24_full_q8_1_blocksum_dp4a requires cols%32==0, vec2 weights, vec4 q8_1, plane_size_min>=16"
    );
    let row_pairs = rows.div_ceil(2);
    let (cube_dim, cubes_x, cubes_y) = rp_dp4a_grid(dev, row_pairs);
    unsafe {
        gemv_uprog24_full_q8_1_blocksum_dp4a_rp_kernel::launch_unchecked(
            &dev.client,
            CubeCount::Static(cubes_x, cubes_y, 1),
            CubeDim::new_1d(cube_dim),
            plane_hi.as_vec2_arg(),
            plane_lo.as_vec2_arg(),
            scales.as_arg(),
            x_q8_qs.as_vec4_arg(),
            x_q8_scales.as_arg(),
            x_q8_sums.as_arg(),
            out.as_arg(),
            rows as u32,
            cols as u32,
            cubes_x,
        );
    }
    dev.record_launch();
}

/// Fused `U_PROG24` HC-up `[hc * h, hc_lr]` + gated stream collapse + plain `Q8_1`
/// (+ optional `FWHT_32` + `Q8_1_BlockSum` + optional F32 output) for `batch == 1`.
/// Eliminates the `q4_hc_gate` `[hc * h]` DRAM roundtrip, standalone `qwen4_hc_collapse_gated_q8_1`,
/// and standalone `fwht_rows_block32_q8_1_blocksum`.
#[cube(launch_unchecked)]
#[allow(clippy::too_many_arguments)]
fn gemv_uprog24_q8_1_hc_up_collapse_fwht_blocksum_b1_kernel(
    plane_hi: &[Vector<u32, Const<2>>],
    plane_lo: &[Vector<u32, Const<2>>],
    scales: &[u32],
    x_qs: &[Vector<u32, Const<4>>],
    x_scales: &[f32],
    x_sums: &[i32],
    xn: &[f32],
    out_f32: &mut [f32],
    out_q8_qs: &mut [u32],
    out_q8_scales: &mut [f32],
    out_fwht_qs: &mut [u32],
    out_fwht_scales: &mut [f32],
    out_fwht_sums: &mut [u32],
    hc: u32,
    h: u32,
    hc_lr: u32,
    #[comptime] write_f32: bool,
    #[comptime] write_q8_1: bool,
    #[comptime] write_fwht_q8: bool,
    #[comptime] write_fwht_sums: bool,
) {
    let blk32 = CUBE_POS_X as usize;
    let tid = UNIT_POS_X as usize;
    let lane = UNIT_POS_PLANE as usize;
    let h_u = h as usize;
    let hc_u = hc as usize;
    let bpr = (hc_lr as usize) / 32usize;
    let inv_hc = 1.0f32 / f32::cast_from(hc);

    let d_sub = tid / 8usize;
    let b_idx = tid % 8usize;
    let d = blk32 * 32usize + d_sub;

    let mut sh_cur = Shared::<[f32]>::new_slice(32usize);

    if d < h_u {
        let mut cur_acc = 0.0f32;
        if bpr == 8usize {
            // Fast path for hc_lr == 256: hoist X Q8_1 loads across all `hc` streams.
            let xv0 = x_qs[b_idx * 2usize];
            let xv1 = x_qs[b_idx * 2usize + 1usize];
            let xd = x_scales[b_idx];
            let x_bias = 7.5f32 * f32::cast_from(x_sums[b_idx]);
            for s in 0..hc_u {
                let row = s * h_u + d;
                let rq = row / 4usize;
                let s_sh = ((row % 4usize) * 8usize) as u32;
                let hv = plane_hi[row * 8usize + b_idx];
                let lv = plane_lo[row * 8usize + b_idx];
                let mut dot_hi = 0i32;
                let mut dot_lo = 0i32;
                let h0 = hv.extract(0usize);
                let l0 = lv.extract(0usize);
                #[unroll]
                for k4 in 0..4usize {
                    let xw = i32::reinterpret(xv0.extract(k4));
                    let sh = (k4 * 8usize) as u32;
                    dot_hi = dp4a(i32::reinterpret(spread_2bit_x4(h0 >> sh)), xw, dot_hi);
                    dot_lo = dp4a(i32::reinterpret(spread_2bit_x4(l0 >> sh)), xw, dot_lo);
                }
                let h1 = hv.extract(1usize);
                let l1 = lv.extract(1usize);
                #[unroll]
                for k4 in 0..4usize {
                    let xw = i32::reinterpret(xv1.extract(k4));
                    let sh = (k4 * 8usize) as u32;
                    dot_hi = dp4a(i32::reinterpret(spread_2bit_x4(h1 >> sh)), xw, dot_hi);
                    dot_lo = dp4a(i32::reinterpret(spread_2bit_x4(l1 >> sh)), xw, dot_lo);
                }
                let dot = (dot_hi << 2i32) + dot_lo;
                let ws = unpack_ue5m3(scales[rq * 8usize + b_idx] >> s_sh);
                let mut gate_s = ws * xd * (f32::cast_from(dot) - x_bias);
                gate_s += plane_shuffle_xor(gate_s, 4u32);
                gate_s += plane_shuffle_xor(gate_s, 2u32);
                gate_s += plane_shuffle_xor(gate_s, 1u32);
                if b_idx == 0usize {
                    let sig = 1.0f32 / (1.0f32 + f32::exp(-gate_s));
                    cur_acc = fma(xn[row], sig, cur_acc);
                }
            }
        } else {
            for s in 0..hc_u {
                let row = s * h_u + d;
                let rq = row / 4usize;
                let s_sh = ((row % 4usize) * 8usize) as u32;
                let mut gate_part = 0.0f32;
                let mut k_blk = b_idx;
                while k_blk < bpr {
                    let hv = plane_hi[row * bpr + k_blk];
                    let lv = plane_lo[row * bpr + k_blk];
                    let mut dot_hi = 0i32;
                    let mut dot_lo = 0i32;
                    #[unroll]
                    for half in 0..2usize {
                        let h_w = hv.extract(half);
                        let l_w = lv.extract(half);
                        let xv = x_qs[k_blk * 2usize + half];
                        #[unroll]
                        for k4 in 0..4usize {
                            let xw = i32::reinterpret(xv.extract(k4));
                            let sh = (k4 * 8usize) as u32;
                            dot_hi = dp4a(i32::reinterpret(spread_2bit_x4(h_w >> sh)), xw, dot_hi);
                            dot_lo = dp4a(i32::reinterpret(spread_2bit_x4(l_w >> sh)), xw, dot_lo);
                        }
                    }
                    let dot = (dot_hi << 2i32) + dot_lo;
                    let ws = unpack_ue5m3(scales[rq * bpr + k_blk] >> s_sh);
                    let xd = x_scales[k_blk];
                    let x_bias = 7.5f32 * f32::cast_from(x_sums[k_blk]);
                    gate_part = fma(ws * xd, f32::cast_from(dot) - x_bias, gate_part);
                    k_blk += 8usize;
                }
                gate_part += plane_shuffle_xor(gate_part, 4u32);
                gate_part += plane_shuffle_xor(gate_part, 2u32);
                gate_part += plane_shuffle_xor(gate_part, 1u32);
                if b_idx == 0usize {
                    let sig = 1.0f32 / (1.0f32 + f32::exp(-gate_part));
                    cur_acc = fma(xn[row], sig, cur_acc);
                }
            }
        }
        if b_idx == 0usize {
            sh_cur[d_sub] = cur_acc * inv_hc;
        }
    }
    sync_cube();

    if PLANE_POS == 0u32 {
        let active = lane < 32usize;
        let idx = select(active, lane, 0usize);
        let d_out = blk32 * 32usize + idx;
        let in_bounds = active && d_out < h_u;
        let val = select(in_bounds, sh_cur[idx], 0.0f32);
        if comptime!(write_f32) && in_bounds {
            out_f32[d_out] = val;
        }
        let h_bpr = h_u / 32usize;
        if comptime!(write_q8_1) {
            crate::hyperconn::quantize_subblock32_q8_1_inner(
                val,
                in_bounds,
                idx,
                blk32,
                0usize,
                h_bpr,
                out_q8_qs,
                out_q8_scales,
                out_fwht_sums,
                false,
            );
        }
        if comptime!(write_fwht_q8) {
            let rot = crate::norm::shuffle_fwht32_lane(val, idx as u32);
            crate::hyperconn::quantize_subblock32_q8_1_inner(
                rot,
                in_bounds,
                idx,
                blk32,
                0usize,
                h_bpr,
                out_fwht_qs,
                out_fwht_scales,
                out_fwht_sums,
                write_fwht_sums,
            );
        }
    }
}

#[allow(clippy::too_many_arguments)]
pub fn gemv_uprog24_q8_1_hc_up_collapse_fwht_blocksum_b1(
    dev: &UmaDevice,
    plane_hi: &GpuBuffer,
    plane_lo: &GpuBuffer,
    scales: &GpuBuffer,
    x_q8_qs: &GpuBuffer,
    x_q8_scales: &GpuBuffer,
    x_q8_sums: &GpuBuffer,
    xn: &GpuBuffer,
    out_opt: Option<&GpuBuffer>,
    q8_1_out: Option<(&GpuBuffer, &GpuBuffer)>,
    fwht_q8_out: Option<(&GpuBuffer, &GpuBuffer, Option<&GpuBuffer>)>,
    hc: usize,
    h: usize,
    hc_lr: usize,
) {
    assert!(
        hc_lr.is_multiple_of(32)
            && h.is_multiple_of(32)
            && plane_hi.len.is_multiple_of(2)
            && plane_lo.len.is_multiple_of(2)
            && x_q8_qs.len.is_multiple_of(4)
            && dev.plane_size_min >= 32,
        "gemv_uprog24_q8_1_hc_up_collapse_fwht_blocksum_b1 requires hc_lr%32==0, h%32==0, plane_size_min>=32"
    );
    let write_f32 = out_opt.is_some();
    let write_q8_1 = q8_1_out.is_some();
    let write_fwht_q8 = fwht_q8_out.is_some();
    let write_fwht_sums = fwht_q8_out.is_some_and(|(_, _, s)| s.is_some());
    assert!(write_f32 || write_q8_1 || write_fwht_q8);
    let f32_buf = out_opt.unwrap_or(xn);
    let (q8_qs, q8_sc) = q8_1_out.unwrap_or((xn, xn));
    let (f_qs, f_sc, f_sm) = fwht_q8_out.unwrap_or((xn, xn, None));
    let f_sm_buf = f_sm.unwrap_or(xn);
    let blocks = (h / 32).max(1) as u32;
    unsafe {
        gemv_uprog24_q8_1_hc_up_collapse_fwht_blocksum_b1_kernel::launch_unchecked(
            &dev.client,
            CubeCount::Static(blocks, 1, 1),
            CubeDim::new_1d(256),
            plane_hi.as_vec2_arg(),
            plane_lo.as_vec2_arg(),
            scales.as_arg(),
            x_q8_qs.as_vec4_arg(),
            x_q8_scales.as_arg(),
            x_q8_sums.as_arg(),
            xn.as_arg(),
            f32_buf.as_arg(),
            q8_qs.as_arg(),
            q8_sc.as_arg(),
            f_qs.as_arg(),
            f_sc.as_arg(),
            f_sm_buf.as_arg(),
            hc as u32,
            h as u32,
            hc_lr as u32,
            write_f32,
            write_q8_1,
            write_fwht_q8,
            write_fwht_sums,
        );
    }
    dev.record_launch();
}

#[allow(clippy::too_many_arguments)]
pub fn gemv_uprog24_draft_q8_1_dp4a(
    dev: &UmaDevice,
    plane_hi: &GpuBuffer,
    scales: &GpuBuffer,
    x_q8_qs: &GpuBuffer,
    x_q8_scales: &GpuBuffer,
    out: &GpuBuffer,
    rows: usize,
    cols: usize,
) {
    assert!(
        cols.is_multiple_of(32)
            && plane_hi.len.is_multiple_of(2)
            && x_q8_qs.len.is_multiple_of(4)
            && dev.plane_size_min >= 16,
        "gemv_uprog24_draft_q8_1_dp4a requires cols%32==0, vec2 plane_hi, vec4 q8_1, plane_size_min>=16"
    );
    let cube_dim = 64u32;
    let total_cubes = (rows as u32).div_ceil(8).max(1);
    let cubes_y = total_cubes.div_ceil(65535).max(1);
    let cubes_x = total_cubes.div_ceil(cubes_y).min(65535).max(1);
    unsafe {
        gemv_uprog24_draft_q8_1_dp4a_pair_w16_kernel::launch_unchecked(
            &dev.client,
            CubeCount::Static(cubes_x, cubes_y, 1),
            CubeDim::new_1d(cube_dim),
            plane_hi.as_vec2_arg(),
            scales.as_arg(),
            x_q8_qs.as_vec4_arg(),
            x_q8_scales.as_arg(),
            out.as_arg(),
            rows as u32,
            cols as u32,
            cubes_x,
        );
    }
    dev.record_launch();
}

#[allow(clippy::too_many_arguments)]
pub fn gemv_uprog24_verify_q8_1_dp4a(
    dev: &UmaDevice,
    plane_hi: &GpuBuffer,
    plane_lo: &GpuBuffer,
    scales: &GpuBuffer,
    x_q8_qs: &GpuBuffer,
    x_q8_scales: &GpuBuffer,
    out: &GpuBuffer,
    rows: usize,
    cols: usize,
    batch: usize,
) {
    if batch <= 1 {
        gemv_uprog24_full_q8_1_dp4a(
            dev,
            plane_hi,
            plane_lo,
            scales,
            x_q8_qs,
            x_q8_scales,
            out,
            rows,
            cols,
        );
        return;
    }
    assert!(
        (2..=15).contains(&batch)
            && cols.is_multiple_of(32)
            && plane_hi.len.is_multiple_of(2)
            && plane_lo.len.is_multiple_of(2)
            && x_q8_qs.len.is_multiple_of(4)
            && dev.plane_size_min >= 16,
        "gemv_uprog24_verify_q8_1_dp4a requires batch in 2..=15, cols%32==0, vec2 weights, vec4 q8_1, plane_size_min>=16"
    );
    let cube_dim = 64u32;
    let total_cubes = (rows as u32).div_ceil(8).max(1);
    let cubes_y = total_cubes.div_ceil(65535).max(1);
    let cubes_x = total_cubes.div_ceil(cubes_y).min(65535).max(1);
    unsafe {
        gemv_uprog24_verify_q8_1_dp4a_w16_kernel::launch_unchecked(
            &dev.client,
            CubeCount::Static(cubes_x, cubes_y, 1),
            CubeDim::new_1d(cube_dim),
            plane_hi.as_vec2_arg(),
            plane_lo.as_vec2_arg(),
            scales.as_arg(),
            x_q8_qs.as_vec4_arg(),
            x_q8_scales.as_arg(),
            out.as_arg(),
            rows as u32,
            cols as u32,
            batch as u32,
            cubes_x,
        );
    }
    dev.record_launch();
}

#[allow(clippy::too_many_arguments)]
pub fn gemm_uprog24_full_q8_1_dp4a(
    dev: &UmaDevice,
    plane_hi: &GpuBuffer,
    plane_lo: &GpuBuffer,
    scales: &GpuBuffer,
    x_q8_qs: &GpuBuffer,
    x_q8_scales: &GpuBuffer,
    out: &GpuBuffer,
    batch: usize,
    rows: usize,
    cols: usize,
) {
    if batch == 0 || rows == 0 {
        return;
    }
    assert!(
        cols.is_multiple_of(32) && dev.supports_native_dp4a,
        "gemm_uprog24_full_q8_1_dp4a requires cols%32==0 and native DP4A"
    );
    let grid_x = rows.div_ceil(64) as u32;
    let grid_y = batch.div_ceil(64) as u32;
    unsafe {
        gemm_uprog24_full_q8_1_dp4a_64x64_kernel::launch_unchecked(
            &dev.client,
            CubeCount::Static(grid_x, grid_y, 1),
            CubeDim::new_1d(256),
            plane_hi.as_arg(),
            plane_lo.as_arg(),
            scales.as_arg(),
            x_q8_qs.as_arg(),
            x_q8_scales.as_arg(),
            out.as_arg(),
            batch as u32,
            rows as u32,
            cols as u32,
        );
    }
    dev.record_launch();
}

#[allow(clippy::too_many_arguments)]
pub fn gemm_uprog24_full(
    dev: &UmaDevice,
    plane_hi: &GpuBuffer,
    plane_lo: &GpuBuffer,
    scales: &GpuBuffer,
    x_rot: &GpuBuffer,
    out: &GpuBuffer,
    batch: usize,
    rows: usize,
    cols: usize,
) {
    if batch == 0 || rows == 0 {
        return;
    }
    if batch == 1
        && cols.is_multiple_of(32)
        && x_rot.len.is_multiple_of(4)
        && plane_hi.len.is_multiple_of(2)
        && plane_lo.len.is_multiple_of(2)
    {
        let row_quads = rows.div_ceil(4);
        let (cube_dim, cubes_x, cubes_y) = rq_grid(dev, row_quads);
        unsafe {
            gemv_uprog24_full_row4_vec4_kernel::launch_unchecked(
                &dev.client,
                CubeCount::Static(cubes_x, cubes_y, 1),
                CubeDim::new_1d(cube_dim),
                plane_hi.as_vec2_arg(),
                plane_lo.as_vec2_arg(),
                scales.as_arg(),
                x_rot.as_vec4_arg(),
                out.as_arg(),
                rows as u32,
                cols as u32,
                cubes_x,
            );
        }
        dev.record_launch();
        return;
    }
    if batch >= 16
        && dev.supports_cmma_f16_f32
        && dev.profile.plane_dim == 32
        && cols.is_multiple_of(64)
        && x_rot.len.is_multiple_of(4)
    {
        let wgs_64 = rows.div_ceil(64) * batch.div_ceil(64);
        if wgs_64 < 64 {
            let grid_x = rows.div_ceil(32) as u32;
            let grid_y = batch.div_ceil(32) as u32;
            unsafe {
                gemm_uprog24_full_wmma_tile32_k64_kernel::launch_unchecked(
                    &dev.client,
                    CubeCount::Static(grid_x, grid_y, 1),
                    CubeDim::new_1d(128),
                    plane_hi.as_arg(),
                    plane_lo.as_arg(),
                    scales.as_arg(),
                    x_rot.as_vec4_arg(),
                    out.as_arg(),
                    rows as u32,
                    cols as u32,
                    batch as u32,
                );
            }
            dev.record_launch();
            return;
        }
        let grid_x = rows.div_ceil(64) as u32;
        let grid_y = batch.div_ceil(64) as u32;
        unsafe {
            gemm_uprog24_full_wmma_tile64_k64_kernel::launch_unchecked(
                &dev.client,
                CubeCount::Static(grid_x, grid_y, 1),
                CubeDim::new_1d(256),
                plane_hi.as_arg(),
                plane_lo.as_arg(),
                scales.as_arg(),
                x_rot.as_vec4_arg(),
                out.as_arg(),
                rows as u32,
                cols as u32,
                batch as u32,
            );
        }
        dev.record_launch();
        return;
    }
    if batch >= 16
        && dev.supports_cmma_f16_f32
        && dev.profile.plane_dim == 32
        && cols.is_multiple_of(32)
        && x_rot.len.is_multiple_of(4)
    {
        let grid_x = rows.div_ceil(64) as u32;
        let grid_y = batch.div_ceil(64) as u32;
        unsafe {
            gemm_uprog24_full_wmma_tile16_kernel::launch_unchecked(
                &dev.client,
                CubeCount::Static(grid_x, grid_y, 1),
                CubeDim::new_1d(128),
                plane_hi.as_arg(),
                plane_lo.as_arg(),
                scales.as_arg(),
                x_rot.as_vec4_arg(),
                out.as_arg(),
                rows as u32,
                cols as u32,
                batch as u32,
            );
        }
        dev.record_launch();
        return;
    }
    if batch >= 16
        && !dev.supports_cmma_f16_f32
        && dev.supports_cmma8_f16_f32
        && dev.profile.plane_dim == 32
        && cols.is_multiple_of(32)
        && x_rot.len.is_multiple_of(4)
    {
        let grid_x = rows.div_ceil(64) as u32;
        let grid_y = batch.div_ceil(64) as u32;
        unsafe {
            gemm_uprog24_full_cmma8_64x64_metal_kernel::launch_unchecked(
                &dev.client,
                CubeCount::Static(grid_x, grid_y, 1),
                CubeDim::new_1d(256),
                plane_hi.as_arg(),
                plane_lo.as_arg(),
                scales.as_arg(),
                x_rot.as_vec4_arg(),
                out.as_arg(),
                rows as u32,
                cols as u32,
                batch as u32,
            );
        }
        dev.record_launch();
        return;
    }
    if batch >= 16
        && rows >= 32
        && cols.is_multiple_of(32)
        && x_rot.len.is_multiple_of(4)
        && dev.max_units_per_cube >= 128
    {
        let grid_x = rows.div_ceil(64) as u32;
        let grid_y = batch.div_ceil(64) as u32;
        unsafe {
            gemm_uprog24_full_tiled_f32_kernel::launch_unchecked(
                &dev.client,
                CubeCount::Static(grid_x, grid_y, 1),
                CubeDim::new_1d(128),
                plane_hi.as_arg(),
                plane_lo.as_arg(),
                scales.as_arg(),
                x_rot.as_vec4_arg(),
                out.as_arg(),
                rows as u32,
                cols as u32,
                batch as u32,
            );
        }
        dev.record_launch();
        return;
    }
    if batch <= 8 {
        gemv_uprog24_batched_b2_8(
            dev, plane_hi, plane_lo, scales, x_rot, out, rows, cols, batch,
        );
        return;
    }
    let row_pairs = rows.div_ceil(2);
    let (cube_dim, cubes_x, cubes_y) = rq_grid(dev, row_pairs);
    let cubes_z = batch.div_ceil(4) as u32;
    unsafe {
        gemm_uprog24_full_tile4_kernel::launch_unchecked(
            &dev.client,
            CubeCount::Static(cubes_x, cubes_y, cubes_z),
            CubeDim::new_1d(cube_dim),
            plane_hi.as_arg(),
            plane_lo.as_arg(),
            scales.as_arg(),
            x_rot.as_arg(),
            out.as_arg(),
            rows as u32,
            cols as u32,
            cubes_x,
            batch as u32,
        );
    }
    dev.record_launch();
}

#[allow(clippy::too_many_arguments)]
pub fn gemv_uprog24_full(
    dev: &UmaDevice,
    plane_hi: &GpuBuffer,
    plane_lo: &GpuBuffer,
    scales: &GpuBuffer,
    x_rot: &GpuBuffer,
    out: &GpuBuffer,
    rows: usize,
    cols: usize,
) {
    if rows.is_multiple_of(4)
        && cols.is_multiple_of(32)
        && x_rot.len.is_multiple_of(4)
        && plane_hi.len.is_multiple_of(2)
        && plane_lo.len.is_multiple_of(2)
    {
        let row_quads = rows / 4;
        let (cube_dim, cubes_x, cubes_y) = rq_grid(dev, row_quads);
        unsafe {
            gemv_uprog24_rowquad_vec4_kernel::launch_unchecked(
                &dev.client,
                CubeCount::Static(cubes_x, cubes_y, 1),
                CubeDim::new_1d(cube_dim),
                plane_hi.as_vec2_arg(),
                plane_lo.as_vec2_arg(),
                scales.as_arg(),
                x_rot.as_vec4_arg(),
                out.as_arg(),
                rows as u32,
                cols as u32,
                cubes_x,
            );
        }
        dev.record_launch();
        return;
    }
    gemm_uprog24_full(dev, plane_hi, plane_lo, scales, x_rot, out, 1, rows, cols);
}

/// Batched **UQ4_BF (4.50 bpw)** GEMM/GEMV tiling `4` tokens per Z cube.
#[cube(launch_unchecked)]
fn gemm_uq4_bf_tile4_kernel(
    qs: &[u32],
    scales_mins: &[u32],
    x: &[f32],
    out: &mut [f32],
    rows: u32,
    cols: u32,
    cubes_x: u32,
    batch: u32,
) {
    let cube_idx = (CUBE_POS_Y as usize) * (cubes_x as usize) + (CUBE_POS_X as usize);
    let plane_in_cube = (UNIT_POS_X as usize) / (PLANE_DIM as usize);
    let planes_per_cube = (CUBE_DIM_X as usize) / (PLANE_DIM as usize);
    let plane_id = cube_idx * planes_per_cube + plane_in_cube;

    let row0 = plane_id * 4usize;
    let lane = UNIT_POS_PLANE as usize;
    let stride = PLANE_DIM as usize;
    let cols_u = cols as usize;
    let rows_u = rows as usize;
    let blocks_per_row = cols_u / 64usize;
    let t0 = (CUBE_POS_Z as usize) * 4usize;
    let active_t = ((batch as usize) - t0).min(4usize);

    let mut acc0 = Array::<f32>::new(MAX_VERIFY_BATCH);
    let mut acc1 = Array::<f32>::new(MAX_VERIFY_BATCH);
    let mut acc2 = Array::<f32>::new(MAX_VERIFY_BATCH);
    let mut acc3 = Array::<f32>::new(MAX_VERIFY_BATCH);

    if row0 < rows_u {
        let mut b_idx = lane;
        while b_idx < blocks_per_row {
            let sm0 = scales_mins[row0 * blocks_per_row + b_idx];
            let sm1 = scales_mins[(row0 + 1usize) * blocks_per_row + b_idx];
            let sm2 = scales_mins[(row0 + 2usize) * blocks_per_row + b_idx];
            let sm3 = scales_mins[(row0 + 3usize) * blocks_per_row + b_idx];

            let mut dq0 = Array::<f32>::new(MAX_VERIFY_BATCH);
            let mut dq1 = Array::<f32>::new(MAX_VERIFY_BATCH);
            let mut dq2 = Array::<f32>::new(MAX_VERIFY_BATCH);
            let mut dq3 = Array::<f32>::new(MAX_VERIFY_BATCH);
            let mut sum_x = Array::<f32>::new(MAX_VERIFY_BATCH);

            for half_blk in 0..2usize {
                let qbase0 = (row0 * blocks_per_row + b_idx) * 8usize + half_blk * 4usize;
                let qbase1 =
                    ((row0 + 1usize) * blocks_per_row + b_idx) * 8usize + half_blk * 4usize;
                let qbase2 =
                    ((row0 + 2usize) * blocks_per_row + b_idx) * 8usize + half_blk * 4usize;
                let qbase3 =
                    ((row0 + 3usize) * blocks_per_row + b_idx) * 8usize + half_blk * 4usize;

                for wi in 0..4usize {
                    let w0 = qs[qbase0 + wi];
                    let w1 = qs[qbase1 + wi];
                    let w2 = qs[qbase2 + wi];
                    let w3 = qs[qbase3 + wi];
                    let k_base = b_idx * 64usize + (half_blk * 4usize + wi) * 4usize;

                    for bi in 0..4usize {
                        let sh_lo = (bi * 8usize) as u32;
                        let sh_hi = sh_lo + 4u32;
                        let f0_lo = u4_to_f32_magic((w0 >> sh_lo) & 0xFu32);
                        let f0_hi = u4_to_f32_magic((w0 >> sh_hi) & 0xFu32);
                        let f1_lo = u4_to_f32_magic((w1 >> sh_lo) & 0xFu32);
                        let f1_hi = u4_to_f32_magic((w1 >> sh_hi) & 0xFu32);
                        let f2_lo = u4_to_f32_magic((w2 >> sh_lo) & 0xFu32);
                        let f2_hi = u4_to_f32_magic((w2 >> sh_hi) & 0xFu32);
                        let f3_lo = u4_to_f32_magic((w3 >> sh_lo) & 0xFu32);
                        let f3_hi = u4_to_f32_magic((w3 >> sh_hi) & 0xFu32);

                        for bt in 0..active_t {
                            let xb = (t0 + bt) * cols_u + k_base + bi;
                            let xv_lo = x[xb];
                            let xv_hi = x[xb + 32usize];
                            sum_x[bt] = sum_x[bt] + xv_lo + xv_hi;
                            dq0[bt] = dq0[bt] + f0_lo * xv_lo + f0_hi * xv_hi;
                            dq1[bt] = dq1[bt] + f1_lo * xv_lo + f1_hi * xv_hi;
                            dq2[bt] = dq2[bt] + f2_lo * xv_lo + f2_hi * xv_hi;
                            dq3[bt] = dq3[bt] + f3_lo * xv_lo + f3_hi * xv_hi;
                        }
                    }
                }
            }

            let sc0 = unpack_bf16_lo(sm0);
            let mn0 = unpack_bf16_hi(sm0);
            let sc1 = unpack_bf16_lo(sm1);
            let mn1 = unpack_bf16_hi(sm1);
            let sc2 = unpack_bf16_lo(sm2);
            let mn2 = unpack_bf16_hi(sm2);
            let sc3 = unpack_bf16_lo(sm3);
            let mn3 = unpack_bf16_hi(sm3);

            for bt in 0..active_t {
                acc0[bt] = acc0[bt] + sc0 * dq0[bt] - mn0 * sum_x[bt];
                acc1[bt] = acc1[bt] + sc1 * dq1[bt] - mn1 * sum_x[bt];
                acc2[bt] = acc2[bt] + sc2 * dq2[bt] - mn2 * sum_x[bt];
                acc3[bt] = acc3[bt] + sc3 * dq3[bt] - mn3 * sum_x[bt];
            }
            b_idx += stride;
        }
    }

    for bt in 0..active_t {
        let s0 = plane_sum(acc0[bt]);
        let s1 = plane_sum(acc1[bt]);
        let s2 = plane_sum(acc2[bt]);
        let s3 = plane_sum(acc3[bt]);
        if UNIT_POS_PLANE == 0u32 {
            let ob = (t0 + bt) * rows_u + row0;
            if row0 < rows_u {
                out[ob] = s0;
            }
            if row0 + 1usize < rows_u {
                out[ob + 1usize] = s1;
            }
            if row0 + 2usize < rows_u {
                out[ob + 2usize] = s2;
            }
            if row0 + 3usize < rows_u {
                out[ob + 3usize] = s3;
            }
        }
    }
}

/// Wave32 `64x128x32` WMMA **UQ4_BF (4.50 bpw)** GEMM (`f16 -> f32` tensor cores).
/// Each 64-element block yields two `BK = 32` steps: low nibbles (`k = 0..32`) then high nibbles (`k = 32..64`).
#[cube(launch_unchecked)]
#[allow(clippy::too_many_arguments)]
fn gemm_uq4_bf_wmma_64x128_w32_kernel(
    qs: &[u32],
    scales_mins: &[u32],
    x: &[Vector<f32, Const<4>>],
    out: &mut [f32],
    batch: u32,
    rows: u32,
    cols: u32,
) {
    let tid = UNIT_POS_X as usize;
    let p = PLANE_POS as usize;
    let lane = UNIT_POS_PLANE as usize;

    let n_tiles = CUBE_COUNT_X as usize;
    let swz = crate::gemm::swizzle_tile_packed();
    let r_base = (swz % n_tiles) * 128usize;
    let b_base = (swz / n_tiles) * 64usize;
    let batch_u = batch as usize;
    let rows_u = rows as usize;
    let cols_u = cols as usize;
    let vec4_cols = cols_u / 4usize;
    let blocks_per_row = cols_u / 64usize;

    let mut sh_x = Shared::<[f16]>::new_slice(2560usize);
    let mut sh_w = Shared::<[f16]>::new_slice(5120usize);
    let mut sh_out = Shared::<[f32]>::new_slice(2048usize);

    let wm = p / 4usize;
    let wn = p % 4usize;
    let c00 = cmma::Matrix::<f32>::from_value(
        MatrixIdent::Accumulator,
        16usize,
        16usize,
        16usize,
        MatrixLayout::Undefined,
        0.0f32,
    );
    let c01 = cmma::Matrix::<f32>::from_value(
        MatrixIdent::Accumulator,
        16usize,
        16usize,
        16usize,
        MatrixLayout::Undefined,
        0.0f32,
    );
    let c10 = cmma::Matrix::<f32>::from_value(
        MatrixIdent::Accumulator,
        16usize,
        16usize,
        16usize,
        MatrixLayout::Undefined,
        0.0f32,
    );
    let c11 = cmma::Matrix::<f32>::from_value(
        MatrixIdent::Accumulator,
        16usize,
        16usize,
        16usize,
        MatrixLayout::Undefined,
        0.0f32,
    );
    let w_u32 = tid % 8usize;
    let w_r0 = tid / 8usize;
    for b_idx in 0..blocks_per_row {
        #[unroll]
        for sub in 0..2usize {
            let k_blk = b_idx * 2usize + sub;
            crate::gemm::wmma_64x128_load_x_bk32(
                x, &mut sh_x, tid, k_blk, b_base, batch_u, vec4_cols,
            );
            let use_hi = sub == 1usize;
            #[unroll]
            for pass in 0..4usize {
                let lr = pass * 32usize + w_r0;
                let gr = r_base + lr;
                let sm = if gr < rows_u {
                    scales_mins[gr * blocks_per_row + b_idx]
                } else {
                    0u32
                };
                let sc = unpack_bf16_lo(sm);
                let mn = unpack_bf16_hi(sm);
                let qw = if gr < rows_u {
                    qs[(gr * blocks_per_row + b_idx) * 8usize + w_u32]
                } else {
                    0u32
                };
                let sh_row = lr * 40usize + w_u32 * 4usize;
                #[unroll]
                for byte_i in 0..4usize {
                    let b = (qw >> ((byte_i * 8usize) as u32)) & 0xFFu32;
                    let nib = select(use_hi, b >> 4u32, b & 0x0Fu32);
                    sh_w[sh_row + byte_i] = f16::cast_from(sc * u4_to_f32_magic(nib) - mn);
                }
            }
            sync_cube();
            crate::gemm::wmma_64x128_step_w32(&sh_x, &sh_w, &c00, &c01, &c10, &c11, wm, wn);
            sync_cube();
        }
    }

    let b_warp = b_base + wm * 32usize;
    let r_warp = r_base + wn * 32usize;
    crate::gemm::store_wmma_tile_f32(
        &mut sh_out,
        out,
        &c00,
        p,
        lane,
        b_warp,
        r_warp,
        batch_u,
        rows_u,
        0usize,
        1.0f32,
    );
    crate::gemm::store_wmma_tile_f32(
        &mut sh_out,
        out,
        &c01,
        p,
        lane,
        b_warp,
        r_warp + 16usize,
        batch_u,
        rows_u,
        0usize,
        1.0f32,
    );
    crate::gemm::store_wmma_tile_f32(
        &mut sh_out,
        out,
        &c10,
        p,
        lane,
        b_warp + 16usize,
        r_warp,
        batch_u,
        rows_u,
        0usize,
        1.0f32,
    );
    crate::gemm::store_wmma_tile_f32(
        &mut sh_out,
        out,
        &c11,
        p,
        lane,
        b_warp + 16usize,
        r_warp + 16usize,
        batch_u,
        rows_u,
        0usize,
        1.0f32,
    );
}

/// Single-pass **UQ4_BF (4.50 bpw)** batched GEMV (`1 row` per subgroup, `batch = 2..=8` in registers).
#[cube(launch_unchecked)]
#[allow(clippy::too_many_arguments)]
fn gemv_uq4_bf_b2_8_kernel(
    qs: &[u32],
    scales_mins: &[u32],
    x: &[f32],
    out: &mut [f32],
    rows: u32,
    cols: u32,
    cubes_x: u32,
    #[comptime] batch_c: u32,
) {
    let cube_idx = (CUBE_POS_Y as usize) * (cubes_x as usize) + (CUBE_POS_X as usize);
    let plane_in_cube = (UNIT_POS_X as usize) / (PLANE_DIM as usize);
    let planes_per_cube = (CUBE_DIM_X as usize) / (PLANE_DIM as usize);
    let r0 = cube_idx * planes_per_cube + plane_in_cube;

    let lane = UNIT_POS_PLANE as usize;
    let stride = PLANE_DIM as usize;
    let cols_u = cols as usize;
    let rows_u = rows as usize;
    let blocks_per_row = cols_u / 64usize;
    let bc = comptime!(batch_c as usize);

    let mut a0 = 0.0f32;
    let mut a1 = 0.0f32;
    let mut a2 = 0.0f32;
    let mut a3 = 0.0f32;
    let mut a4 = 0.0f32;
    let mut a5 = 0.0f32;
    let mut a6 = 0.0f32;
    let mut a7 = 0.0f32;

    if r0 < rows_u {
        let mut b_idx = lane;
        while b_idx < blocks_per_row {
            let sm = scales_mins[r0 * blocks_per_row + b_idx];
            let sc = unpack_bf16_lo(sm);
            let mn = unpack_bf16_hi(sm);

            let mut dq0 = 0.0f32;
            let mut dq1 = 0.0f32;
            let mut dq2 = 0.0f32;
            let mut dq3 = 0.0f32;
            let mut dq4 = 0.0f32;
            let mut dq5 = 0.0f32;
            let mut dq6 = 0.0f32;
            let mut dq7 = 0.0f32;
            let mut sx0 = 0.0f32;
            let mut sx1 = 0.0f32;
            let mut sx2 = 0.0f32;
            let mut sx3 = 0.0f32;
            let mut sx4 = 0.0f32;
            let mut sx5 = 0.0f32;
            let mut sx6 = 0.0f32;
            let mut sx7 = 0.0f32;

            for half_blk in 0..2usize {
                let qbase = (r0 * blocks_per_row + b_idx) * 8usize + half_blk * 4usize;
                for wi in 0..4usize {
                    let w = qs[qbase + wi];
                    let k_base = b_idx * 64usize + (half_blk * 4usize + wi) * 4usize;
                    for bi in 0..4usize {
                        let sh_lo = (bi * 8usize) as u32;
                        let sh_hi = sh_lo + 4u32;
                        let f_lo = u4_to_f32_magic((w >> sh_lo) & 0xFu32);
                        let f_hi = u4_to_f32_magic((w >> sh_hi) & 0xFu32);
                        let kb = k_base + bi;

                        let x0_lo = x[kb];
                        let x0_hi = x[kb + 32usize];
                        sx0 += x0_lo + x0_hi;
                        dq0 = fma(f_lo, x0_lo, fma(f_hi, x0_hi, dq0));

                        let x1_lo = x[cols_u + kb];
                        let x1_hi = x[cols_u + kb + 32usize];
                        sx1 += x1_lo + x1_hi;
                        dq1 = fma(f_lo, x1_lo, fma(f_hi, x1_hi, dq1));

                        if bc >= 3usize {
                            let x2_lo = x[2usize * cols_u + kb];
                            let x2_hi = x[2usize * cols_u + kb + 32usize];
                            sx2 += x2_lo + x2_hi;
                            dq2 = fma(f_lo, x2_lo, fma(f_hi, x2_hi, dq2));
                        }
                        if bc >= 4usize {
                            let x3_lo = x[3usize * cols_u + kb];
                            let x3_hi = x[3usize * cols_u + kb + 32usize];
                            sx3 += x3_lo + x3_hi;
                            dq3 = fma(f_lo, x3_lo, fma(f_hi, x3_hi, dq3));
                        }
                        if bc >= 5usize {
                            let x4_lo = x[4usize * cols_u + kb];
                            let x4_hi = x[4usize * cols_u + kb + 32usize];
                            sx4 += x4_lo + x4_hi;
                            dq4 = fma(f_lo, x4_lo, fma(f_hi, x4_hi, dq4));
                        }
                        if bc >= 6usize {
                            let x5_lo = x[5usize * cols_u + kb];
                            let x5_hi = x[5usize * cols_u + kb + 32usize];
                            sx5 += x5_lo + x5_hi;
                            dq5 = fma(f_lo, x5_lo, fma(f_hi, x5_hi, dq5));
                        }
                        if bc >= 7usize {
                            let x6_lo = x[6usize * cols_u + kb];
                            let x6_hi = x[6usize * cols_u + kb + 32usize];
                            sx6 += x6_lo + x6_hi;
                            dq6 = fma(f_lo, x6_lo, fma(f_hi, x6_hi, dq6));
                        }
                        if bc == 8usize {
                            let x7_lo = x[7usize * cols_u + kb];
                            let x7_hi = x[7usize * cols_u + kb + 32usize];
                            sx7 += x7_lo + x7_hi;
                            dq7 = fma(f_lo, x7_lo, fma(f_hi, x7_hi, dq7));
                        }
                    }
                }
            }

            a0 = fma(sc, dq0, a0) - mn * sx0;
            a1 = fma(sc, dq1, a1) - mn * sx1;
            if bc >= 3usize {
                a2 = fma(sc, dq2, a2) - mn * sx2;
            }
            if bc >= 4usize {
                a3 = fma(sc, dq3, a3) - mn * sx3;
            }
            if bc >= 5usize {
                a4 = fma(sc, dq4, a4) - mn * sx4;
            }
            if bc >= 6usize {
                a5 = fma(sc, dq5, a5) - mn * sx5;
            }
            if bc >= 7usize {
                a6 = fma(sc, dq6, a6) - mn * sx6;
            }
            if bc == 8usize {
                a7 = fma(sc, dq7, a7) - mn * sx7;
            }
            b_idx += stride;
        }
    }

    let s_0 = plane_sum(a0);
    let s_1 = plane_sum(a1);
    let s_2 = plane_sum(a2);
    let s_3 = plane_sum(a3);
    let s_4 = plane_sum(a4);
    let s_5 = plane_sum(a5);
    let s_6 = plane_sum(a6);
    let s_7 = plane_sum(a7);
    if UNIT_POS_PLANE == 0u32 && r0 < rows_u {
        out[r0] = s_0;
        out[rows_u + r0] = s_1;
        if bc >= 3usize {
            out[2usize * rows_u + r0] = s_2;
        }
        if bc >= 4usize {
            out[3usize * rows_u + r0] = s_3;
        }
        if bc >= 5usize {
            out[4usize * rows_u + r0] = s_4;
        }
        if bc >= 6usize {
            out[5usize * rows_u + r0] = s_5;
        }
        if bc >= 7usize {
            out[6usize * rows_u + r0] = s_6;
        }
        if bc == 8usize {
            out[7usize * rows_u + r0] = s_7;
        }
    }
}

#[allow(clippy::too_many_arguments)]
pub fn gemv_uq4_bf_batched_b2_8(
    dev: &UmaDevice,
    qs: &GpuBuffer,
    scales_mins: &GpuBuffer,
    x: &GpuBuffer,
    out: &GpuBuffer,
    rows: usize,
    cols: usize,
    batch: usize,
) {
    assert!((2..=8).contains(&batch));
    let (cube_dim, cubes_x, cubes_y) = rq_grid(dev, rows);
    unsafe {
        gemv_uq4_bf_b2_8_kernel::launch_unchecked(
            &dev.client,
            CubeCount::Static(cubes_x, cubes_y, 1),
            CubeDim::new_1d(cube_dim),
            qs.as_arg(),
            scales_mins.as_arg(),
            x.as_arg(),
            out.as_arg(),
            rows as u32,
            cols as u32,
            cubes_x,
            batch as u32,
        );
    }
    dev.record_launch();
}

#[allow(clippy::too_many_arguments)]
pub fn gemm_uq4_bf(
    dev: &UmaDevice,
    qs: &GpuBuffer,
    scales_mins: &GpuBuffer,
    x: &GpuBuffer,
    out: &GpuBuffer,
    batch: usize,
    rows: usize,
    cols: usize,
) {
    if batch == 0 || rows == 0 {
        return;
    }
    if batch == 1 {
        gemv_uq4_bf_rowquad(dev, qs, scales_mins, x, out, rows, cols);
        return;
    }
    if batch <= 8 {
        gemv_uq4_bf_batched_b2_8(dev, qs, scales_mins, x, out, rows, cols, batch);
        return;
    }
    if dev.supports_cmma_f16_f32
        && dev.profile.plane_dim == 32
        && batch >= 16
        && cols.is_multiple_of(64)
        && x.len.is_multiple_of(4)
    {
        let count = CubeCount::Static(rows.div_ceil(128) as u32, batch.div_ceil(64) as u32, 1);
        unsafe {
            gemm_uq4_bf_wmma_64x128_w32_kernel::launch_unchecked(
                &dev.client,
                count,
                CubeDim::new_1d(256),
                qs.as_arg(),
                scales_mins.as_arg(),
                x.as_vec4_arg(),
                out.as_arg(),
                batch as u32,
                rows as u32,
                cols as u32,
            );
        }
        dev.record_launch();
        return;
    }
    let row_quads = rows.div_ceil(4);
    let (cube_dim, cubes_x, cubes_y) = rq_grid(dev, row_quads);
    let cubes_z = batch.div_ceil(4) as u32;
    unsafe {
        gemm_uq4_bf_tile4_kernel::launch_unchecked(
            &dev.client,
            CubeCount::Static(cubes_x, cubes_y, cubes_z),
            CubeDim::new_1d(cube_dim),
            qs.as_arg(),
            scales_mins.as_arg(),
            x.as_arg(),
            out.as_arg(),
            rows as u32,
            cols as u32,
            cubes_x,
            batch as u32,
        );
    }
    dev.record_launch();
}

/// Split-K sparse FlashAttention over `KV_Q4_H` using GPU-selected MSA block indices `[batch, n_kv_heads, k_sel]`.
/// Output remains in block-32 Hadamard space (`out_rot`) so `U_PROG24`/`U3_TMAC` `O_proj` consumes it with zero extra FWHT.
#[allow(clippy::too_many_arguments)]
#[cube(launch_unchecked)]
fn sparse_flash_attention_kv_q4h_split_kernel(
    q_rot: &[f32],
    sel_blocks: &[u32],
    block_table: &[u32],
    k_cache: &[u32],
    v_cache: &[u32],
    partial_out: &mut [f32],
    partial_ml: &mut [f32],
    pos_start: u32,
    n_heads: u32,
    n_kv_heads: u32,
    head_dim: u32,
    kv_block_size: u32,
    msa_block_size: u32,
    k_sel: u32,
    row_stride_u32: u32,
    scale: f32,
    n_splits: u32,
) {
    let b = CUBE_POS_X as usize;
    let h = CUBE_POS_Y as usize;
    let sp = CUBE_POS_Z as usize;
    let tid = UNIT_POS_X as usize;
    let pdim = CUBE_DIM_X as usize;
    let hd = head_dim as usize;
    let nh = n_heads as usize;
    let nkv = n_kv_heads as usize;
    let kv_h = h / (nh / nkv);
    let pos_q = (pos_start as usize) + b;
    let k_u = k_sel as usize;
    let msa_bs = msa_block_size as usize;
    let kv_bs = kv_block_size as usize;
    let splits_u = n_splits as usize;
    let scale_words = (hd / 32usize).div_ceil(4usize);

    let chunk = k_u.div_ceil(splits_u);
    let sel_start = sp * chunk;
    let sel_end = (sel_start + chunk).min(k_u);

    let q_base = (b * nh + h) * hd;
    let d1 = tid + pdim;
    let d2 = tid + pdim * 2usize;
    let d3 = tid + pdim * 3usize;

    let q0 = if tid < hd {
        q_rot[q_base + tid]
    } else {
        0.0f32
    };
    let q1 = if d1 < hd { q_rot[q_base + d1] } else { 0.0f32 };
    let q2 = if d2 < hd { q_rot[q_base + d2] } else { 0.0f32 };
    let q3 = if d3 < hd { q_rot[q_base + d3] } else { 0.0f32 };

    let mut m_i = f32::new(-1.0e30_f32);
    let mut l_i = f32::new(0.0f32);
    let mut acc0 = 0.0f32;
    let mut acc1 = 0.0f32;
    let mut acc2 = 0.0f32;
    let mut acc3 = 0.0f32;

    let sel_base = (b * nkv + kv_h) * k_u;
    for s_idx in sel_start..sel_end {
        let mb = sel_blocks[sel_base + s_idx] as usize;
        if mb != 0xFFFF_FFFFusize {
            let t_start = mb * msa_bs;
            let t_end = (t_start + msa_bs).min(pos_q + 1usize);
            for t in t_start..t_end {
                let blk_idx = t / kv_bs;
                let slot = t % kv_bs;
                let phys_blk = block_table[blk_idx] as usize;
                let row_base = ((phys_blk * kv_bs + slot) * nkv + kv_h) * (row_stride_u32 as usize);

                let mut local_dot = 0.0f32;
                if tid < hd {
                    local_dot += q0 * read_kv_q4h_elem(k_cache, row_base, scale_words, tid);
                }
                if d1 < hd {
                    local_dot += q1 * read_kv_q4h_elem(k_cache, row_base, scale_words, d1);
                }
                if d2 < hd {
                    local_dot += q2 * read_kv_q4h_elem(k_cache, row_base, scale_words, d2);
                }
                if d3 < hd {
                    local_dot += q3 * read_kv_q4h_elem(k_cache, row_base, scale_words, d3);
                }

                let score = plane_sum(local_dot) * scale;
                let m_new = f32::max(m_i, score);
                let alpha = f32::exp(m_i - m_new);
                let p = f32::exp(score - m_new);

                if tid < hd {
                    acc0 = acc0 * alpha + p * read_kv_q4h_elem(v_cache, row_base, scale_words, tid);
                }
                if d1 < hd {
                    acc1 = acc1 * alpha + p * read_kv_q4h_elem(v_cache, row_base, scale_words, d1);
                }
                if d2 < hd {
                    acc2 = acc2 * alpha + p * read_kv_q4h_elem(v_cache, row_base, scale_words, d2);
                }
                if d3 < hd {
                    acc3 = acc3 * alpha + p * read_kv_q4h_elem(v_cache, row_base, scale_words, d3);
                }
                l_i = l_i * alpha + p;
                m_i = m_new;
            }
        }
    }

    let bh = b * nh + h;
    let out_base = (bh * splits_u + sp) * hd;
    if tid < hd {
        partial_out[out_base + tid] = acc0;
    }
    if d1 < hd {
        partial_out[out_base + d1] = acc1;
    }
    if d2 < hd {
        partial_out[out_base + d2] = acc2;
    }
    if d3 < hd {
        partial_out[out_base + d3] = acc3;
    }
    if tid == 0usize {
        let ml_base = (bh * splits_u + sp) * 2usize;
        partial_ml[ml_base] = m_i;
        partial_ml[ml_base + 1usize] = l_i;
    }
}

/// LDS-shared GQA-16 split-K sparse FlashAttention over `KV_Q4_H` (`head_dim == 128`, Wave32, `gqa % 16 == 0`).
/// Four Wave32 planes cooperatively load each 4-token KV tile into 4 KiB LDS and reuse K+V across 16 Q heads
/// (`16x` less KV DRAM traffic than per-head sparse attention). Output stays in block-32 Hadamard space (`out_rot`).
#[allow(clippy::too_many_arguments)]
#[cube(launch_unchecked)]
fn sparse_flash_attention_kv_q4h_gqa16_split_kernel(
    q_rot: &[f32],
    sel_blocks: &[u32],
    block_table: &[u32],
    k_cache: &[u32],
    v_cache: &[u32],
    partial_out: &mut [f32],
    partial_ml: &mut [f32],
    pos_start: u32,
    n_heads: u32,
    n_kv_heads: u32,
    kv_block_size: u32,
    msa_block_size: u32,
    k_sel: u32,
    row_stride_u32: u32,
    scale: f32,
    n_splits: u32,
) {
    let b = CUBE_POS_X as usize;
    let h_base = (CUBE_POS_Y as usize) * 16usize;
    let sp = CUBE_POS_Z as usize;
    let p = PLANE_POS as usize;
    let lane = UNIT_POS_PLANE as usize;
    let nh = n_heads as usize;
    let nkv = n_kv_heads as usize;
    let kv_h = h_base / (nh / nkv);
    let pos_q = (pos_start as usize) + b;
    let k_u = k_sel as usize;
    let msa_bs = msa_block_size as usize;
    let kv_bs = kv_block_size as usize;
    let splits_u = n_splits as usize;

    let chunk = k_u.div_ceil(splits_u);
    let sel_start = sp * chunk;
    let sel_end = (sel_start + chunk).min(k_u);

    let qh0 = h_base + p * 4usize;
    let qh1 = qh0 + 1usize;
    let qh2 = qh0 + 2usize;
    let qh3 = qh0 + 3usize;
    let qb0 = (b * nh + qh0) * 128usize + lane;
    let qb1 = (b * nh + qh1) * 128usize + lane;
    let qb2 = (b * nh + qh2) * 128usize + lane;
    let qb3 = (b * nh + qh3) * 128usize + lane;

    let q0_0 = q_rot[qb0];
    let q0_1 = q_rot[qb0 + 32usize];
    let q0_2 = q_rot[qb0 + 64usize];
    let q0_3 = q_rot[qb0 + 96usize];
    let q1_0 = q_rot[qb1];
    let q1_1 = q_rot[qb1 + 32usize];
    let q1_2 = q_rot[qb1 + 64usize];
    let q1_3 = q_rot[qb1 + 96usize];
    let q2_0 = q_rot[qb2];
    let q2_1 = q_rot[qb2 + 32usize];
    let q2_2 = q_rot[qb2 + 64usize];
    let q2_3 = q_rot[qb2 + 96usize];
    let q3_0 = q_rot[qb3];
    let q3_1 = q_rot[qb3 + 32usize];
    let q3_2 = q_rot[qb3 + 64usize];
    let q3_3 = q_rot[qb3 + 96usize];

    let mut m0 = f32::new(-1.0e30_f32);
    let mut l0 = 0.0f32;
    let mut m1 = f32::new(-1.0e30_f32);
    let mut l1 = 0.0f32;
    let mut m2 = f32::new(-1.0e30_f32);
    let mut l2 = 0.0f32;
    let mut m3 = f32::new(-1.0e30_f32);
    let mut l3 = 0.0f32;

    let mut a0_0 = 0.0f32;
    let mut a0_1 = 0.0f32;
    let mut a0_2 = 0.0f32;
    let mut a0_3 = 0.0f32;
    let mut a1_0 = 0.0f32;
    let mut a1_1 = 0.0f32;
    let mut a1_2 = 0.0f32;
    let mut a1_3 = 0.0f32;
    let mut a2_0 = 0.0f32;
    let mut a2_1 = 0.0f32;
    let mut a2_2 = 0.0f32;
    let mut a2_3 = 0.0f32;
    let mut a3_0 = 0.0f32;
    let mut a3_1 = 0.0f32;
    let mut a3_2 = 0.0f32;
    let mut a3_3 = 0.0f32;

    let mut sh_k = Shared::<[f32]>::new_slice(512usize);
    let mut sh_v = Shared::<[f32]>::new_slice(512usize);

    let byte_idx = lane % 16usize;
    let w_off = 1usize + (byte_idx / 4usize);
    let byte_sh = ((byte_idx % 4usize) * 8usize) as u32;
    let is_lo = lane < 16usize;
    let sel_base = (b * nkv + kv_h) * k_u;

    for s_idx in sel_start..sel_end {
        let mb = sel_blocks[sel_base + s_idx] as usize;
        if mb != 0xFFFF_FFFFusize {
            let t_start = mb * msa_bs;
            let t_end = (t_start + msa_bs).min(pos_q + 1usize);
            let mut t_base = t_start;
            while t_base < t_end {
                let t_load = t_base + p;
                if t_load < t_end {
                    let blk_idx = t_load / kv_bs;
                    let slot = t_load % kv_bs;
                    let phys_blk = block_table[blk_idx] as usize;
                    let row_base =
                        ((phys_blk * kv_bs + slot) * nkv + kv_h) * (row_stride_u32 as usize);

                    let ksw = k_cache[row_base];
                    let ks0 = unpack_ue5m3(ksw);
                    let ks1 = unpack_ue5m3(ksw >> 8u32);
                    let ks2 = unpack_ue5m3(ksw >> 16u32);
                    let ks3 = unpack_ue5m3(ksw >> 24u32);

                    let kb0 = (k_cache[row_base + w_off] >> byte_sh) & 0xFFu32;
                    let kb1 = (k_cache[row_base + w_off + 4usize] >> byte_sh) & 0xFFu32;
                    let kb2 = (k_cache[row_base + w_off + 8usize] >> byte_sh) & 0xFFu32;
                    let kb3 = (k_cache[row_base + w_off + 12usize] >> byte_sh) & 0xFFu32;

                    let sh_off = p * 128usize + lane;
                    sh_k[sh_off] =
                        ks0 * (u4_to_f32_magic(select(is_lo, kb0 & 0xFu32, kb0 >> 4u32)) - 8.0f32);
                    sh_k[sh_off + 32usize] =
                        ks1 * (u4_to_f32_magic(select(is_lo, kb1 & 0xFu32, kb1 >> 4u32)) - 8.0f32);
                    sh_k[sh_off + 64usize] =
                        ks2 * (u4_to_f32_magic(select(is_lo, kb2 & 0xFu32, kb2 >> 4u32)) - 8.0f32);
                    sh_k[sh_off + 96usize] =
                        ks3 * (u4_to_f32_magic(select(is_lo, kb3 & 0xFu32, kb3 >> 4u32)) - 8.0f32);

                    let vsw = v_cache[row_base];
                    let vs0 = unpack_ue5m3(vsw);
                    let vs1 = unpack_ue5m3(vsw >> 8u32);
                    let vs2 = unpack_ue5m3(vsw >> 16u32);
                    let vs3 = unpack_ue5m3(vsw >> 24u32);

                    let vb0 = (v_cache[row_base + w_off] >> byte_sh) & 0xFFu32;
                    let vb1 = (v_cache[row_base + w_off + 4usize] >> byte_sh) & 0xFFu32;
                    let vb2 = (v_cache[row_base + w_off + 8usize] >> byte_sh) & 0xFFu32;
                    let vb3 = (v_cache[row_base + w_off + 12usize] >> byte_sh) & 0xFFu32;

                    sh_v[sh_off] =
                        vs0 * (u4_to_f32_magic(select(is_lo, vb0 & 0xFu32, vb0 >> 4u32)) - 8.0f32);
                    sh_v[sh_off + 32usize] =
                        vs1 * (u4_to_f32_magic(select(is_lo, vb1 & 0xFu32, vb1 >> 4u32)) - 8.0f32);
                    sh_v[sh_off + 64usize] =
                        vs2 * (u4_to_f32_magic(select(is_lo, vb2 & 0xFu32, vb2 >> 4u32)) - 8.0f32);
                    sh_v[sh_off + 96usize] =
                        vs3 * (u4_to_f32_magic(select(is_lo, vb3 & 0xFu32, vb3 >> 4u32)) - 8.0f32);
                }
                sync_cube();

                let u_end = (t_end - t_base).min(4usize);
                for u in 0..u_end {
                    let u_off = u * 128usize + lane;
                    let kf0 = sh_k[u_off];
                    let kf1 = sh_k[u_off + 32usize];
                    let kf2 = sh_k[u_off + 64usize];
                    let kf3 = sh_k[u_off + 96usize];

                    let sc0 = plane_sum(fma(q0_0, kf0, fma(q0_1, kf1, fma(q0_2, kf2, q0_3 * kf3))))
                        * scale;
                    let sc1 = plane_sum(fma(q1_0, kf0, fma(q1_1, kf1, fma(q1_2, kf2, q1_3 * kf3))))
                        * scale;
                    let sc2 = plane_sum(fma(q2_0, kf0, fma(q2_1, kf1, fma(q2_2, kf2, q2_3 * kf3))))
                        * scale;
                    let sc3 = plane_sum(fma(q3_0, kf0, fma(q3_1, kf1, fma(q3_2, kf2, q3_3 * kf3))))
                        * scale;

                    let m0n = f32::max(m0, sc0);
                    let al0 = f32::exp(m0 - m0n);
                    let p0 = f32::exp(sc0 - m0n);

                    let m1n = f32::max(m1, sc1);
                    let al1 = f32::exp(m1 - m1n);
                    let p1 = f32::exp(sc1 - m1n);

                    let m2n = f32::max(m2, sc2);
                    let al2 = f32::exp(m2 - m2n);
                    let p2 = f32::exp(sc2 - m2n);

                    let m3n = f32::max(m3, sc3);
                    let al3 = f32::exp(m3 - m3n);
                    let p3 = f32::exp(sc3 - m3n);

                    let vf0 = sh_v[u_off];
                    let vf1 = sh_v[u_off + 32usize];
                    let vf2 = sh_v[u_off + 64usize];
                    let vf3 = sh_v[u_off + 96usize];

                    a0_0 = fma(p0, vf0, a0_0 * al0);
                    a0_1 = fma(p0, vf1, a0_1 * al0);
                    a0_2 = fma(p0, vf2, a0_2 * al0);
                    a0_3 = fma(p0, vf3, a0_3 * al0);
                    l0 = l0 * al0 + p0;
                    m0 = m0n;

                    a1_0 = fma(p1, vf0, a1_0 * al1);
                    a1_1 = fma(p1, vf1, a1_1 * al1);
                    a1_2 = fma(p1, vf2, a1_2 * al1);
                    a1_3 = fma(p1, vf3, a1_3 * al1);
                    l1 = l1 * al1 + p1;
                    m1 = m1n;

                    a2_0 = fma(p2, vf0, a2_0 * al2);
                    a2_1 = fma(p2, vf1, a2_1 * al2);
                    a2_2 = fma(p2, vf2, a2_2 * al2);
                    a2_3 = fma(p2, vf3, a2_3 * al2);
                    l2 = l2 * al2 + p2;
                    m2 = m2n;

                    a3_0 = fma(p3, vf0, a3_0 * al3);
                    a3_1 = fma(p3, vf1, a3_1 * al3);
                    a3_2 = fma(p3, vf2, a3_2 * al3);
                    a3_3 = fma(p3, vf3, a3_3 * al3);
                    l3 = l3 * al3 + p3;
                    m3 = m3n;
                }
                sync_cube();
                t_base += 4usize;
            }
        }
    }

    let ob0 = ((b * nh + qh0) * splits_u + sp) * 128usize + lane;
    partial_out[ob0] = a0_0;
    partial_out[ob0 + 32usize] = a0_1;
    partial_out[ob0 + 64usize] = a0_2;
    partial_out[ob0 + 96usize] = a0_3;

    let ob1 = ((b * nh + qh1) * splits_u + sp) * 128usize + lane;
    partial_out[ob1] = a1_0;
    partial_out[ob1 + 32usize] = a1_1;
    partial_out[ob1 + 64usize] = a1_2;
    partial_out[ob1 + 96usize] = a1_3;

    let ob2 = ((b * nh + qh2) * splits_u + sp) * 128usize + lane;
    partial_out[ob2] = a2_0;
    partial_out[ob2 + 32usize] = a2_1;
    partial_out[ob2 + 64usize] = a2_2;
    partial_out[ob2 + 96usize] = a2_3;

    let ob3 = ((b * nh + qh3) * splits_u + sp) * 128usize + lane;
    partial_out[ob3] = a3_0;
    partial_out[ob3 + 32usize] = a3_1;
    partial_out[ob3 + 64usize] = a3_2;
    partial_out[ob3 + 96usize] = a3_3;

    if lane == 0usize {
        let ml0 = ((b * nh + qh0) * splits_u + sp) * 2usize;
        partial_ml[ml0] = m0;
        partial_ml[ml0 + 1usize] = l0;
        let ml1 = ((b * nh + qh1) * splits_u + sp) * 2usize;
        partial_ml[ml1] = m1;
        partial_ml[ml1 + 1usize] = l1;
        let ml2 = ((b * nh + qh2) * splits_u + sp) * 2usize;
        partial_ml[ml2] = m2;
        partial_ml[ml2 + 1usize] = l2;
        let ml3 = ((b * nh + qh3) * splits_u + sp) * 2usize;
        partial_ml[ml3] = m3;
        partial_ml[ml3 + 1usize] = l3;
    }
}

#[allow(clippy::too_many_arguments)]
pub fn sparse_flash_attention_kv_q4h_split(
    dev: &UmaDevice,
    q_rot: &GpuBuffer,
    sel_blocks: &GpuBuffer,
    block_table: &GpuBuffer,
    k_cache: &GpuBuffer,
    v_cache: &GpuBuffer,
    partial_out: &GpuBuffer,
    partial_ml: &GpuBuffer,
    out_rot: &GpuBuffer,
    batch: usize,
    pos_start: usize,
    n_heads: usize,
    n_kv_heads: usize,
    head_dim: usize,
    kv_block_size: usize,
    msa_block_size: usize,
    k_sel: usize,
    row_stride_u32: usize,
    scale: f32,
    n_splits: usize,
) {
    let cube_dim = dev.profile.plane_dim.max(32);
    if head_dim == 128
        && cube_dim == 32
        && n_heads.is_multiple_of(n_kv_heads)
        && (n_heads / n_kv_heads).is_multiple_of(16)
    {
        unsafe {
            sparse_flash_attention_kv_q4h_gqa16_split_kernel::launch_unchecked(
                &dev.client,
                CubeCount::Static(batch as u32, (n_heads / 16) as u32, n_splits as u32),
                CubeDim::new_1d(128),
                q_rot.as_arg(),
                sel_blocks.as_arg(),
                block_table.as_arg(),
                k_cache.as_arg(),
                v_cache.as_arg(),
                partial_out.as_arg(),
                partial_ml.as_arg(),
                pos_start as u32,
                n_heads as u32,
                n_kv_heads as u32,
                kv_block_size as u32,
                msa_block_size as u32,
                k_sel as u32,
                row_stride_u32 as u32,
                scale,
                n_splits as u32,
            );
            flash_attention_kv_q4h_reduce_kernel::launch_unchecked(
                &dev.client,
                CubeCount::Static(batch as u32, n_heads as u32, 1),
                CubeDim::new_1d(cube_dim),
                partial_out.as_arg(),
                partial_ml.as_arg(),
                out_rot.as_arg(),
                n_heads as u32,
                head_dim as u32,
                n_splits as u32,
            );
        }
        dev.record_launch();
        dev.record_launch();
        return;
    }
    unsafe {
        sparse_flash_attention_kv_q4h_split_kernel::launch_unchecked(
            &dev.client,
            CubeCount::Static(batch as u32, n_heads as u32, n_splits as u32),
            CubeDim::new_1d(cube_dim),
            q_rot.as_arg(),
            sel_blocks.as_arg(),
            block_table.as_arg(),
            k_cache.as_arg(),
            v_cache.as_arg(),
            partial_out.as_arg(),
            partial_ml.as_arg(),
            pos_start as u32,
            n_heads as u32,
            n_kv_heads as u32,
            head_dim as u32,
            kv_block_size as u32,
            msa_block_size as u32,
            k_sel as u32,
            row_stride_u32 as u32,
            scale,
            n_splits as u32,
        );
        flash_attention_kv_q4h_reduce_kernel::launch_unchecked(
            &dev.client,
            CubeCount::Static(batch as u32, n_heads as u32, 1),
            CubeDim::new_1d(cube_dim),
            partial_out.as_arg(),
            partial_ml.as_arg(),
            out_rot.as_arg(),
            n_heads as u32,
            head_dim as u32,
            n_splits as u32,
        );
    }
    dev.record_launch();
    dev.record_launch();
}
