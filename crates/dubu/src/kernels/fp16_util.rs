use cubecl::prelude::*;

#[cube]
fn unpack_f16_lo_soft(word: u32) -> f32 {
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

#[cube]
fn f32_to_f16_bits_soft(val: f32) -> u32 {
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
            let shift = 126u32 - (abs_x >> 23u32);
            let mant = (abs_x & 0x007F_FFFFu32) | 0x0080_0000u32;
            let round =
                (mant + ((1u32 << (shift - 1u32)) - 1u32) + ((mant >> shift) & 1u32)) >> shift;
            out = sign | round;
        } else {
            out = sign;
        }
    } else {
        let biased = abs_x - 0x3800_0000u32;
        let round = biased + 0x0FFFu32 + ((biased >> 13u32) & 1u32);
        out = sign | (round >> 13u32);
    }
    out & 0xFFFFu32
}

/// Decode two packed IEEE-754 `f16` values from `word` (`[15:0]`, `[31:16]`) to `Vector<f32, 2>`.
/// Uses native `f16` hardware conversion when supported by the target device, and exact software
/// bit arithmetic when `f16` is unavailable (e.g. Adreno WGSL without `shader-f16` or CPU).
#[cube]
pub fn unpack_f16_pair(word: u32) -> Vector<f32, Const<2>> {
    let props = comptime::device_properties().comptime();
    if comptime!(props.supports_type(cubecl::ir::ElemType::Float(cubecl::ir::FloatKind::F16))) {
        let pair = Vector::<half::f16, Const<2>>::reinterpret(word);
        Vector::<f32, Const<2>>::cast_from(pair)
    } else {
        let mut out = Vector::<f32, Const<2>>::empty();
        out.insert(0usize, unpack_f16_lo_soft(word));
        out.insert(1usize, unpack_f16_lo_soft(word >> 16u32));
        out
    }
}

/// Decode the lower 16-bit IEEE-754 `f16` value stored in `word[15:0]` to `f32`.
#[cube]
pub fn unpack_f16_lo(word: u32) -> f32 {
    let props = comptime::device_properties().comptime();
    if comptime!(props.supports_type(cubecl::ir::ElemType::Float(cubecl::ir::FloatKind::F16))) {
        unpack_f16_pair(word).extract(0usize)
    } else {
        unpack_f16_lo_soft(word)
    }
}

/// Decode the upper 16-bit IEEE-754 `f16` value stored in `word[31:16]` to `f32`.
#[cube]
pub fn unpack_f16_hi(word: u32) -> f32 {
    let props = comptime::device_properties().comptime();
    if comptime!(props.supports_type(cubecl::ir::ElemType::Float(cubecl::ir::FloatKind::F16))) {
        unpack_f16_pair(word).extract(1usize)
    } else {
        unpack_f16_lo_soft(word >> 16u32)
    }
}

/// Convert `f32` to 16-bit IEEE-754 `f16` bits (round-to-nearest-even on hardware `f16`).
#[cube]
pub fn f32_to_f16_bits(val: f32) -> u32 {
    let props = comptime::device_properties().comptime();
    if comptime!(props.supports_type(cubecl::ir::ElemType::Float(cubecl::ir::FloatKind::F16))) {
        let mut pair = Vector::<half::f16, Const<2>>::new(half::f16::new(0.0));
        pair.insert(0usize, half::f16::cast_from(val));
        u32::reinterpret(pair) & 0xFFFFu32
    } else {
        f32_to_f16_bits_soft(val)
    }
}

/// Pack two `f32` scalars as IEEE-754 `f16` pair `(lo | (hi << 16))` inside one `u32`.
#[cube]
pub fn pack_f16_pair(lo: f32, hi: f32) -> u32 {
    let props = comptime::device_properties().comptime();
    if comptime!(props.supports_type(cubecl::ir::ElemType::Float(cubecl::ir::FloatKind::F16))) {
        let mut pair = Vector::<half::f16, Const<2>>::empty();
        pair.insert(0usize, half::f16::cast_from(lo));
        pair.insert(1usize, half::f16::cast_from(hi));
        u32::reinterpret(pair)
    } else {
        f32_to_f16_bits_soft(lo) | (f32_to_f16_bits_soft(hi) << 16u32)
    }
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

#[cfg(test)]
mod tests {
    use super::*;
    use crate::kernels::backend::{BackendPreference, Device};
    use half::f16;

    #[cube(launch_unchecked)]
    fn unpack_all_kernel(words: &[u32], out_lo: &mut [f32], out_hi: &mut [f32], out_p: &mut [f32]) {
        let i = ABSOLUTE_POS;
        if i < words.len() {
            let w = words[i];
            let pair = unpack_f16_pair(w);
            out_lo[i] = unpack_f16_lo(w);
            out_hi[i] = unpack_f16_hi(w);
            out_p[i * 2usize] = pair.extract(0usize);
            out_p[i * 2usize + 1usize] = pair.extract(1usize);
        }
    }

    #[cube(launch_unchecked)]
    fn pack_test_kernel(inputs: &[f32], out_bits: &mut [u32], out_pairs: &mut [u32]) {
        let i = ABSOLUTE_POS;
        if i < inputs.len() {
            out_bits[i] = f32_to_f16_bits(inputs[i]);
            if i % 2usize == 0usize && i + 1usize < inputs.len() {
                out_pairs[i / 2usize] = pack_f16_pair(inputs[i], inputs[i + 1usize]);
            }
        }
    }

    #[test]
    fn fp16_util_exhaustive_parity() {
        let dev = Device::init(BackendPreference::Auto)
            .or_else(|_| Device::init(BackendPreference::Cpu))
            .expect("device available");
        let n_words = 32_768usize;
        let words: Vec<u32> = (0..n_words)
            .map(|i| {
                let lo = (i * 2) as u32;
                let hi = (i * 2 + 1) as u32;
                lo | (hi << 16)
            })
            .collect();
        let w_buf = dev.create_u32(&words);
        let lo_buf = dev.empty_f32(n_words);
        let hi_buf = dev.empty_f32(n_words);
        let pair_buf = dev.empty_f32(n_words * 2);
        unsafe {
            unpack_all_kernel::launch_unchecked(
                &dev.client,
                CubeCount::Static(n_words.div_ceil(256) as u32, 1, 1),
                CubeDim::new_1d(256),
                w_buf.as_arg(),
                lo_buf.as_arg(),
                hi_buf.as_arg(),
                pair_buf.as_arg(),
            );
        }
        let lo = dev.read_f32(&lo_buf).unwrap();
        let hi = dev.read_f32(&hi_buf).unwrap();
        let p = dev.read_f32(&pair_buf).unwrap();
        for (i, &w) in words.iter().enumerate() {
            let exp_lo = f16::from_bits(w as u16).to_f32();
            let exp_hi = f16::from_bits((w >> 16) as u16).to_f32();
            if exp_lo.is_nan() {
                assert!(lo[i].is_nan(), "lo NaN mismatch at {i}: {}", lo[i]);
                assert!(p[i * 2].is_nan(), "pair lo NaN mismatch at {i}");
            } else {
                assert_eq!(lo[i].to_bits(), exp_lo.to_bits(), "lo mismatch at {i}");
                assert_eq!(
                    p[i * 2].to_bits(),
                    exp_lo.to_bits(),
                    "pair lo mismatch at {i}"
                );
            }
            if exp_hi.is_nan() {
                assert!(hi[i].is_nan(), "hi NaN mismatch at {i}: {}", hi[i]);
                assert!(p[i * 2 + 1].is_nan(), "pair hi NaN mismatch at {i}");
            } else {
                assert_eq!(hi[i].to_bits(), exp_hi.to_bits(), "hi mismatch at {i}");
                assert_eq!(
                    p[i * 2 + 1].to_bits(),
                    exp_hi.to_bits(),
                    "pair hi mismatch at {i}"
                );
            }
        }

        let vals = vec![
            0.0f32,
            -0.0f32,
            1.0,
            -1.0,
            65504.0,
            -65504.0,
            100000.0,
            -100000.0,
            6.103_515_6e-5,
            5.960_464_5e-8,
            f32::INFINITY,
            f32::NEG_INFINITY,
            f32::NAN,
            1.234_375,
            -0.333_251_95,
            3.140_625,
        ];
        let in_buf = dev.create_f32(&vals);
        let bits_buf = dev.empty_u32(vals.len());
        let pairs_buf = dev.empty_u32(vals.len() / 2);
        unsafe {
            pack_test_kernel::launch_unchecked(
                &dev.client,
                CubeCount::Static(1, 1, 1),
                CubeDim::new_1d(32),
                in_buf.as_arg(),
                bits_buf.as_arg(),
                pairs_buf.as_arg(),
            );
        }
        let got_bits = dev.read_u32(&bits_buf).unwrap();
        let got_pairs = dev.read_u32(&pairs_buf).unwrap();
        for (i, &v) in vals.iter().enumerate() {
            let exp = f16::from_f32(v).to_bits() as u32;
            if v.is_nan() {
                assert!(f16::from_bits(got_bits[i] as u16).is_nan());
            } else {
                assert_eq!(got_bits[i], exp, "pack bits mismatch for {v} at {i}");
            }
            if i % 2 == 1 {
                let p_got = got_pairs[i / 2];
                let lo_got = p_got & 0xFFFF;
                let hi_got = p_got >> 16;
                assert_eq!(lo_got, got_bits[i - 1], "pair lo mismatch at {i}");
                assert_eq!(hi_got, got_bits[i], "pair hi mismatch at {i}");
            }
        }
    }
}
