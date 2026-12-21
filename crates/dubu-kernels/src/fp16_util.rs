use cubecl::prelude::*;

/// Decode the lower 16-bit IEEE-754 `f16` value stored in `word[15:0]` to `f32`.
/// Pure integer bit arithmetic runs identically on Vulkan SPIR-V, WGSL, MSL, HIP, and CPU.
#[cube]
pub fn unpack_f16_lo(word: u32) -> f32 {
    let h = word & 0xFFFFu32;
    let sign = (h & 0x8000u32) << 16u32;
    let exp = (h >> 10u32) & 0x1Fu32;
    let mant = h & 0x03FFu32;
    let normal = f32::reinterpret(sign | ((exp + 112u32) << 23u32) | (mant << 13u32));
    let zero_or_sub =
        f32::reinterpret(sign | u32::reinterpret(f32::cast_from(mant) * 5.960_464_5e-8f32));
    let inf_nan = f32::reinterpret(sign | 0x7F80_0000u32 | (mant << 13u32));
    select(
        exp == 0u32,
        zero_or_sub,
        select(exp == 31u32, inf_nan, normal),
    )
}

/// Decode the upper 16-bit IEEE-754 `f16` value stored in `word[31:16]` to `f32`.
#[cube]
pub fn unpack_f16_hi(word: u32) -> f32 {
    unpack_f16_lo(word >> 16u32)
}

/// Convert `f32` to 16-bit IEEE-754 `f16` bits (round-to-nearest-even).
#[cube]
pub fn f32_to_f16_bits(val: f32) -> u32 {
    let x = u32::reinterpret(val);
    let sign = (x >> 16u32) & 0x8000u32;
    let abs_x = x & 0x7FFF_FFFFu32;
    let out: u32;
    if abs_x >= 0x4780_0000u32 {
        // Overflow / Inf / NaN
        if abs_x > 0x7F80_0000u32 {
            out = sign | 0x7E00u32;
        } else {
            out = sign | 0x7C00u32;
        }
    } else if abs_x < 0x3880_0000u32 {
        // Underflow to zero / subnormal
        if abs_x >= 0x3300_0000u32 {
            let shift = 125u32 - (abs_x >> 23u32);
            let mant = (abs_x & 0x007F_FFFFu32) | 0x0080_0000u32;
            out = sign | (mant >> shift);
        } else {
            out = sign;
        }
    } else {
        let biased = abs_x - 0x3800_0000u32;
        let round_bit = (biased >> 12u32) & 1u32;
        out = sign | ((biased >> 13u32) + round_bit);
    }
    out & 0xFFFFu32
}

/// Pack two `f32` scalars as IEEE-754 `f16` pair `(lo | (hi << 16))` inside one `u32`.
#[cube]
pub fn pack_f16_pair(lo: f32, hi: f32) -> u32 {
    f32_to_f16_bits(lo) | (f32_to_f16_bits(hi) << 16u32)
}

/// Decode the lower 16-bit `bf16` value stored in `word[15:0]` to `f32`.
#[cube]
pub fn unpack_bf16_lo(word: u32) -> f32 {
    f32::reinterpret((word & 0xFFFFu32) << 16u32)
}

/// Decode the upper 16-bit `bf16` value stored in `word[31:16]` to `f32`.
#[cube]
pub fn unpack_bf16_hi(word: u32) -> f32 {
    f32::reinterpret(word & 0xFFFF_0000u32)
}

/// Sign-extend an 8-bit signed integer stored in the low byte of a `u32` (branchless IEEE-754 magic constant).
#[cube]
pub fn sign_extend_i8(byte_val: u32) -> f32 {
    f32::reinterpret(0x4B00_0000u32 | ((byte_val & 0xFFu32) ^ 0x80u32)) - 8388736.0f32
}

/// Read a 2-byte-aligned `u32` from `raw` at `byte_off`.
#[cube]
pub fn read_u32_haligned(raw: &[u32], byte_off: usize) -> u32 {
    let wi = byte_off / 4usize;
    let w0 = raw[wi];
    if (byte_off & 2usize) != 0usize {
        (w0 >> 16u32) | (raw[wi + 1usize] << 16u32)
    } else {
        w0
    }
}

/// Read a 2-byte-aligned `f16` at `byte_off` from `raw` and convert to `f32`.
#[cube]
pub fn read_f16_haligned(raw: &[u32], byte_off: usize) -> f32 {
    let w = raw[byte_off / 4usize];
    if (byte_off & 2usize) != 0usize {
        unpack_f16_hi(w)
    } else {
        unpack_f16_lo(w)
    }
}

/// Sign-extend byte `byte_idx` (`0..4`) of a `u32` word as `f32`.
#[cube]
pub fn sign_ext_i8_f32(word: u32, byte_idx: u32) -> f32 {
    let b = (word >> (byte_idx * 8u32)) & 0xFFu32;
    select(b >= 128u32, f32::cast_from(b) - 256.0f32, f32::cast_from(b))
}
