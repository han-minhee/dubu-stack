//! Shared `#[cube]` helpers for CUDA DP4A decode and WMMA prefill kernels.

use cubecl::prelude::*;

/// Decode `(scale0, min0, scale1, min1)` for one 64-weight chunk (`chunk in 0..4`) of a raw
/// GGML `Q4_K` super-block header `(sw0, sw1, sw2)`.
#[cube]
pub(super) fn decode_q4k_direct_scales_cuda(
    sw0: u32,
    sw1: u32,
    sw2: u32,
    chunk: usize,
) -> (u32, u32, u32, u32) {
    let is_hi = chunk >= 2usize;
    let sh = ((chunk & 1usize) * 16usize) as u32;
    let s0_lo = (sw0 >> sh) & 63u32;
    let m0_lo = (sw1 >> sh) & 63u32;
    let s1_lo = (sw0 >> (sh + 8u32)) & 63u32;
    let m1_lo = (sw1 >> (sh + 8u32)) & 63u32;
    let sw2_h = sw2 >> sh;
    let s0_hi = (sw2_h & 0x0Fu32) | (((sw0 >> (sh + 6u32)) & 3u32) << 4u32);
    let m0_hi = ((sw2_h >> 4u32) & 0x0Fu32) | (((sw1 >> (sh + 6u32)) & 3u32) << 4u32);
    let s1_hi = ((sw2_h >> 8u32) & 0x0Fu32) | (((sw0 >> (sh + 14u32)) & 3u32) << 4u32);
    let m1_hi = ((sw2_h >> 12u32) & 0x0Fu32) | (((sw1 >> (sh + 14u32)) & 3u32) << 4u32);
    (
        select(is_hi, s0_hi, s0_lo),
        select(is_hi, m0_hi, m0_lo),
        select(is_hi, s1_hi, s1_lo),
        select(is_hi, m1_hi, m1_lo),
    )
}

/// Horizontal signed-byte sum over 16 `Q8_1` int8 activations packed in `Vector<u32, 4>`.
#[cube]
pub(super) fn q8_1_vec4_sum_cuda(xq: Vector<u32, Const<4>>) -> i32 {
    let ones = 0x0101_0101i32;
    let mut s = 0i32;
    #[unroll]
    for i in 0..4usize {
        s = dp4a(ones, i32::reinterpret(xq.extract(i)), s);
    }
    s
}
