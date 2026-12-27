//! Compact `Q4_K` scale-record decoding shared by GEMV, GEMM, and embedding kernels.
//!
//! Compact record (5 `u32` words / 20 B per 256-weight super-block):
//! - word 0: `d:f16 | dmin:f16 << 16`
//! - words `1..=4`: for chunk `c in 0..4`, `sc[2c]:u8 | m[2c]:u8<<8 | sc[2c+1]:u8<<16 | m[2c+1]:u8<<24`
//!
//! The legacy 160 B SoA layout stores `8 x u32` of pre-multiplied `(f16(d*sc), f16(dmin*m))`.
//! Compact decoding multiplies `d_f16 * sc_u8` and `dmin_f16 * m_u8` in `f32` once per half-chunk.

use crate::core::repack::{Q4K_COMPACT_SCALE_WORDS_PER_BLOCK, Q4K_LEGACY_SCALE_WORDS_PER_BLOCK};
use crate::kernels::fp16_util::{sign_extend_i8, unpack_f16_hi, unpack_f16_lo};
use cubecl::prelude::*;

/// Decode `(d_lo, m_lo, d_hi, m_hi)` from the preloaded compact `meta` (`d | dmin<<16`) and
/// `sc_word` (`sc[2c] | m[2c]<<8 | sc[2c+1]<<16 | m[2c+1]<<24`) words.
/// `d_lo/m_lo` apply to the low nibbles (sub-block `2*chunk`), `d_hi/m_hi` to the high nibbles.
#[cube]
pub fn decode_q4k_compact_words(meta: u32, sw: u32) -> (f32, f32, f32, f32) {
    let d = unpack_f16_lo(meta);
    let dmin = unpack_f16_hi(meta);
    let d1 = d * f32::cast_from(sw & 0xFFu32);
    let m1 = dmin * f32::cast_from((sw >> 8u32) & 0xFFu32);
    let d2 = d * f32::cast_from((sw >> 16u32) & 0xFFu32);
    let m2 = dmin * f32::cast_from(sw >> 24u32);
    (d1, m1, d2, m2)
}

/// Decode `(d_lo, m_lo, d_hi, m_hi)` for chunk `chunk in 0..4` from the compact record at `rec_base`.
#[cube]
pub fn unpack_q4k_compact_chunk(
    scales: &[u32],
    rec_base: usize,
    chunk: usize,
) -> (f32, f32, f32, f32) {
    decode_q4k_compact_words(scales[rec_base], scales[rec_base + 1usize + chunk])
}

/// Decode `(d_eff, m_eff)` for one 32-weight sub-block `sub_blk in 0..8` from the compact record.
#[cube]
pub fn unpack_q4k_compact_sub(scales: &[u32], rec_base: usize, sub_blk: usize) -> (f32, f32) {
    let meta = scales[rec_base];
    let d = unpack_f16_lo(meta);
    let dmin = unpack_f16_hi(meta);
    let sw = scales[rec_base + 1usize + sub_blk / 2usize];
    let shift = ((sub_blk % 2usize) * 16usize) as u32;
    let d_eff = d * f32::cast_from((sw >> shift) & 0xFFu32);
    let m_eff = dmin * f32::cast_from((sw >> (shift + 8u32)) & 0xFFu32);
    (d_eff, m_eff)
}

/// Whether a `Q4KSoA` `scales_mins` buffer of `len_u32` words uses the compact 148 B/block layout
/// (`rows * blocks * 5` words) rather than the legacy 160 B/block layout (`rows * blocks * 8`).
pub(crate) fn q4k_soa_is_compact(len_u32: usize, rows: usize, cols: usize) -> bool {
    let blocks = cols / 256;
    len_u32 == rows * blocks * Q4K_COMPACT_SCALE_WORDS_PER_BLOCK
        && len_u32 != rows * blocks * Q4K_LEGACY_SCALE_WORDS_PER_BLOCK
}

/// Whether a `Q6KSoA` `scales` buffer of `len_u32` words uses the compact 212 B/block layout
/// (`rows * blocks * 5` words: `d:f16` + `16 x i8`) rather than legacy 224 B/block (`8` words).
pub(crate) fn q6k_soa_is_compact(len_u32: usize, rows: usize, cols: usize) -> bool {
    let blocks = cols / 256;
    len_u32 == rows * blocks * Q4K_COMPACT_SCALE_WORDS_PER_BLOCK
        && len_u32 != rows * blocks * Q4K_LEGACY_SCALE_WORDS_PER_BLOCK
}

/// Decode one sub-block scale `d * sc[sub_in_sb]` (`sub_in_sb in 0..16`) from a compact Q6_K record.
#[cube]
pub(crate) fn unpack_q6k_compact_sub(scales: &[u32], rec_base: usize, sub_in_sb: usize) -> f32 {
    let d = unpack_f16_lo(scales[rec_base]);
    let sw = scales[rec_base + 1usize + (sub_in_sb >> 2usize)];
    let sh = ((sub_in_sb & 3usize) * 8usize) as u32;
    d * sign_extend_i8((sw >> sh) & 0xFFu32)
}

/// Decode a pair of adjacent sub-block scales `(d*sc[2*p], d*sc[2*p+1])` (`p in 0..8`) from compact Q6_K.
#[cube]
pub(crate) fn unpack_q6k_compact_pair(
    scales: &[u32],
    rec_base: usize,
    pair_idx: usize,
) -> (f32, f32) {
    let d = unpack_f16_lo(scales[rec_base]);
    let sw = scales[rec_base + 1usize + (pair_idx >> 1usize)];
    let sh = ((pair_idx & 1usize) * 16usize) as u32;
    (
        d * sign_extend_i8((sw >> sh) & 0xFFu32),
        d * sign_extend_i8((sw >> (sh + 8u32)) & 0xFFu32),
    )
}
