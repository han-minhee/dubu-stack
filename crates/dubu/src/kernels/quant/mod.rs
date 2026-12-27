use crate::kernels::backend::Device;
use cubecl::prelude::*;

mod bf16;
#[cfg(test)]
pub(crate) use formats_gemv::gemv_uprog45_q8_1_dp4a_rp_only;
#[cfg(test)]
pub(crate) use uprog24_gemv::gemv_uprog24_full_q8_1_blocksum_dp4a_rp_only;
mod formats_gemv;
mod fwht;
mod kv_q4h;
mod rq_gemm;
mod uprog24_gemm;
mod uprog24_gemv;

pub use bf16::add_f32_with_bf16_u32;
pub use bf16::add_residual_comm_bf16_u32;
pub use bf16::gemm_bf16;
pub use bf16::pack_f32_to_bf16_u32;
pub use bf16::unpack_bf16_u32_to_f32;
pub(crate) use formats_gemv::BATCHED_BLOCKSUM_MAX_BATCH;
pub use formats_gemv::gemv_u2_i8;
pub use formats_gemv::gemv_u2_i8_64;
pub use formats_gemv::gemv_u2_i8_q8_1_dp4a;
pub use formats_gemv::gemv_u3_sliced;
pub use formats_gemv::gemv_u3_sliced_q8_1_dp4a;
pub use formats_gemv::gemv_u8_h;
pub use formats_gemv::gemv_u8_h_q8_1_dp4a;
pub use formats_gemv::gemv_uprog24_gate_up_swiglu_fwht_q8_1_blocksum_b1;
pub use formats_gemv::gemv_uprog45;
pub use formats_gemv::gemv_uprog45_q8_1_blocksum_batched;
pub use formats_gemv::gemv_uprog45_q8_1_dp4a;
pub use formats_gemv::gemv_uprog46;
pub use formats_gemv::gemv_uprog46_gate_up_swiglu_fwht_q8_1_blocksum_b1;
pub use formats_gemv::gemv_uprog46_q8_1_blocksum_batched;
pub use formats_gemv::gemv_uprog46_q8_1_dp4a;
pub use formats_gemv::gemv_uprog46_q8_1_hc_up_collapse_fwht_blocksum_b1;
pub use formats_gemv::gemv_ures24;
pub use formats_gemv::gemv_ures24_draft;
pub use formats_gemv::gemv_ures24_q8_1_dp4a;
pub use formats_gemv::gemv_uspq3_ldlq;
pub use formats_gemv::gemv_uspq3_ldlq_q8_1_dp4a;
pub(crate) use formats_gemv::u32_to_f32_magic;
pub(crate) use formats_gemv::uprog45_q8_1_blocksum_rp_eligible;
pub(crate) use formats_gemv::uprog46_q8_1_blocksum_batched_eligible;
pub use fwht::fwht_block32_hybrid16;
pub use fwht::fwht_block32_shared;
pub use fwht::fwht_block32_shuffle;
pub use fwht::fwht_rows_block32;
pub use fwht::fwht_rows_block32_q8_1;
pub use fwht::fwht_rows_block32_q8_1_blocksum;
pub(crate) use fwht::shuffle_fwht32_lane;
pub use kv_q4h::flash_attention_kv_k4v2h_ex;
pub use kv_q4h::flash_attention_kv_k4v2h_split;
pub use kv_q4h::flash_attention_kv_k4v3h_ex;
pub use kv_q4h::flash_attention_kv_k4v3h_split;
pub use kv_q4h::flash_attention_kv_q4h;
pub use kv_q4h::flash_attention_kv_q4h_ex;
pub use kv_q4h::flash_attention_kv_q4h_split;
pub use kv_q4h::sparse_flash_attention_kv_q4h_split;
pub use rq_gemm::gemm_rq_gate_up_swiglu_wmma;
pub use rq_gemm::gemm_u2_i8;
pub use rq_gemm::gemm_u2_i8_64;
pub use rq_gemm::gemm_u3_sliced;
pub use rq_gemm::gemm_u8_h;
pub use rq_gemm::gemm_uprog45;
pub use rq_gemm::gemm_uprog46;
pub use rq_gemm::gemm_ures24;
pub use rq_gemm::gemm_uspq3_ldlq;
pub use uprog24_gemm::gemm_uprog24_full;
pub use uprog24_gemm::gemm_uprog24_full_q8_1_dp4a;
pub use uprog24_gemm::gemm_uprog24_gate_up_swiglu_wmma;
pub use uprog24_gemm::gemm_uprog24_wmma_hc_up_collapse_w32;
pub use uprog24_gemm::gemm_uprog24_wmma_hc_up_collapse_w32_slim;
pub use uprog24_gemm::gemv_uprog24_full;
pub use uprog24_gemv::gemv_uprog24_batched_b2_8;
pub use uprog24_gemv::gemv_uprog24_draft;
pub use uprog24_gemv::gemv_uprog24_draft_q8_1_dp4a;
pub use uprog24_gemv::gemv_uprog24_full_q8_1_blocksum_dp4a;
pub use uprog24_gemv::gemv_uprog24_full_q8_1_blocksum_dp4a_offset;
pub use uprog24_gemv::gemv_uprog24_full_q8_1_dp4a;
pub use uprog24_gemv::gemv_uprog24_q8_1_hc_up_collapse_fwht_blocksum_b1;
pub use uprog24_gemv::gemv_uprog24_verify;
pub use uprog24_gemv::gemv_uprog24_verify_q8_1_dp4a;

pub use crate::kernels::fp16_util::{unpack_bf16_hi, unpack_bf16_lo};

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

/// Spread 4 × 1-bit flags in `v[3:0]` into 4 bytes `[b0, b1, b2, b3]` (3 VALU ops, bit-exact for all `v`).
#[cube]
pub(crate) fn spread_1bit_x4(v: u32) -> u32 {
    ((v & 0x0Fu32) * 0x0020_4081u32) & 0x0101_0101u32
}

/// Spread 4 × 2-bit codes in `v[7:0]` into 4 bytes `[b0, b1, b2, b3]` (bit-exact for all `v`).
#[cube]
pub(crate) fn spread_2bit_x4(v: u32) -> u32 {
    let v8 = v & 0xFFu32;
    let t = v8 | (v8 << 12u32);
    (t | (t << 6u32)) & 0x0303_0303u32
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

pub(crate) fn rq_grid_cdim(
    dev: &Device,
    logical_rows: usize,
    desired_cdim: u32,
) -> (u32, u32, u32) {
    let plane_dim = dev.profile.plane_dim.max(1);
    let cube_dim = dev.cube_dim_1d(desired_cdim.max(plane_dim));
    let planes_per_cube = (cube_dim / plane_dim).max(1);
    let total_cubes = (logical_rows as u32).div_ceil(planes_per_cube).max(1);
    let cubes_y = total_cubes.div_ceil(65535).max(1);
    let cubes_x = total_cubes.div_ceil(cubes_y).min(65535).max(1);
    (cube_dim, cubes_x, cubes_y)
}

pub(crate) fn rq_grid(dev: &Device, row_quads: usize) -> (u32, u32, u32) {
    rq_grid_cdim(dev, row_quads, 256)
}

/// Wave32 Row-Pair dispatch geometry (`CubeDim=64`, 2 waves/WG = 1 row-quad/WG on Wave32) for
/// high-occupancy `dp4a` kernels reading `as_vec2_arg()` (`2` rows per wave).
pub(crate) fn rp_dp4a_grid(dev: &Device, row_pairs: usize) -> (u32, u32, u32) {
    let plane_dim = dev.profile.plane_dim.max(1);
    let cube_dim = dev.cube_dim_1d(64u32.max(plane_dim));
    let planes_per_cube = (cube_dim / plane_dim).max(1);
    let total_cubes = (row_pairs as u32).div_ceil(planes_per_cube).max(1);
    let cubes_y = total_cubes.div_ceil(65535).max(1);
    let cubes_x = total_cubes.div_ceil(cubes_y).min(65535).max(1);
    (cube_dim, cubes_x, cubes_y)
}

const MAX_VERIFY_BATCH: usize = 4;
