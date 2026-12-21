use super::super::*;

/// Decode 3-bit Gaussian Lloyd-Max centroid in registers (0 SMEM LUTs).
#[cube]
pub(crate) fn kv_q3_centroid_reg(code: u32) -> f32 {
    let sign_pos = (code & 4u32) != 0u32;
    let mag_idx = select(sign_pos, code & 3u32, 3u32 - (code & 3u32));
    let m01 = select(mag_idx == 0u32, 0.2451f32, 0.7560f32);
    let m23 = select(mag_idx == 2u32, 1.3440f32, 2.1519f32);
    let mag = select(mag_idx < 2u32, m01, m23);
    select(sign_pos, mag, -mag)
}
/// Decode 2-bit Gaussian Lloyd-Max centroid in registers (0 SMEM LUTs).
#[cube]
pub(crate) fn kv_q2_centroid_reg(code: u32) -> f32 {
    let sign_pos = (code & 2u32) != 0u32;
    let is_outer = (code == 0u32) || (code == 3u32);
    let mag = select(is_outer, 1.5104f32, 0.4528f32);
    select(sign_pos, mag, -mag)
}
/// Zero-utof IEEE-754 magic-constant `u32 -> f32` conversion (`0 <= q < 8388608`).
#[cube]
#[inline]
pub(crate) fn u32_to_f32_magic(q: u32) -> f32 {
    f32::reinterpret(0x4B00_0000u32 | q) - 8388608.0f32
}
#[cube]
#[inline]
#[allow(clippy::too_many_arguments)]
pub(crate) fn dot4_codes_f32(
    q0: u32,
    q1: u32,
    q2: u32,
    q3: u32,
    xf0: f32,
    xf1: f32,
    xf2: f32,
    xf3: f32,
    acc: f32,
    #[comptime] native_u32_cast: bool,
) -> f32 {
    if comptime!(native_u32_cast) {
        fma(
            f32::cast_from(q3),
            xf3,
            fma(
                f32::cast_from(q2),
                xf2,
                fma(f32::cast_from(q1), xf1, fma(f32::cast_from(q0), xf0, acc)),
            ),
        )
    } else {
        fma(
            u32_to_f32_magic(q3),
            xf3,
            fma(
                u32_to_f32_magic(q2),
                xf2,
                fma(
                    u32_to_f32_magic(q1),
                    xf1,
                    fma(u32_to_f32_magic(q0), xf0, acc),
                ),
            ),
        )
    }
}
/// Sign-extend low byte of `word` (`0..=255` representing `i8`) to `i32` without branches.
#[cube]
#[inline]
pub(crate) fn i8_low_to_i32(word: u32) -> i32 {
    let b = word & 0xFFu32;
    i32::cast_from(b) - select((b & 0x80u32) != 0u32, 256i32, 0i32)
}
