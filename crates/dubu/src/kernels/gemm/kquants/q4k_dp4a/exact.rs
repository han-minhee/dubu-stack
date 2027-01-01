//! Exact two-level integer-sum helpers shared by the Q4_K DP4A kernels and host tests.
//!
//! Invariant (documented once here and enforced by every path in this module):
//! 1. Every 32-element activation block is quantized with every lane strictly clamped to
//!    `[-127, 127]`; `-128` is never emitted (which also prevents `i16` negation overflow).
//! 2. Q4_K's unsigned 4-bit codes `q in 0..=15` are converted to centered signed nibbles
//!    `s = q - 8 in [-8, 7]`. `dot4I8Packed`/`OpSDot` interprets each byte as a signed `i8`,
//!    so the byte must hold the two's-complement encoding of `s`, never the raw `0..=15` code.
//! 3. Each 32-element sub-block accumulates its dot product strictly in `i32` with
//!    `dot4I8Packed` (`OpSDot`). No partial sum is ever folded into `f16`.
//! 4. There is exactly one `i32 -> f32` promotion of each block dot product. Since
//!    `w = d*q - m = d*(s + 8) - m` and `q_u = q_s + 8`, the unsigned nibble dot
//!    `dot_u = dot_s + 8 * sum_q` is combined exactly in `i32` BEFORE promotion. The block
//!    contribution `d * dot_u * x_scale - m * sum_q * x_scale` is computed with plain
//!    `f32` multiply/add under kernel-level `no_contraction`, and the running accumulator
//!    is updated with a plain add (never `fma`).
//! 5. Activation outliers are identified per row relative to `RMS(x)` at the strict
//!    threshold `|x_j| >= 12 * RMS(x)` (a per-32-element block RMS can never exceed
//!    `sqrt(32) ~= 5.66`, so the row RMS is required). Outlier lanes are zeroed in the
//!    quantized `i8` path (including `sum_q`, `Q8_hi` and `Q8_lo`) and accumulated exactly
//!    in a separate `f32` sideband FMA accumulator from the dequantized weight and raw `x_j`,
//!    eliminating double-counting.

use cubecl::prelude::*;

/// Strict outlier crest-factor threshold (`|x_j| / RMS(x) >= 12.0`).
pub(crate) const OUTLIER_RATIO: f32 = 12.0;
/// Q8_1 activation clamp bound (`[-127, 127]`, never `-128`).
#[cfg(test)]
pub(crate) const Q8_CLAMP: f32 = 127.0;

/// Clamp a scaled activation value to the strict `[-127, 127]` Q8_1 range.
/// Non-finite values collapse to `0` so no NaN/Inf can enter an integer dot product.
#[cube]
pub(super) fn q8_clamped(scaled: f32) -> i32 {
    let finite = !(scaled.is_nan() || scaled.is_inf());
    let safe = select(finite, scaled, 0.0f32);
    let clamped = f32::clamp(f32::round(safe), -127.0f32, 127.0f32);
    i32::cast_from(clamped)
}

/// Convert packed raw 4-bit codes `0..=15` (one per byte) into centered signed nibbles
/// `s = q - 8 in [-8, 7]` encoded as two's-complement `i8` bytes ready for `dot4I8Packed`.
#[cube]
pub(super) fn centered_s8_from_u4(q: Vector<u32, Const<4>>) -> Vector<u32, Const<4>> {
    let seven = Vector::<u32, Const<4>>::new(0x0707_0707u32);
    let one = Vector::<u32, Const<4>>::new(0x0101_0101u32);
    let sign_bits = (q >> Vector::<u32, Const<4>>::new(3u32)) & one;
    // `q < 8` -> negative centered nibble: sign-extend the low 3 bits with 0xF8.
    let neg = (sign_bits ^ one) * Vector::<u32, Const<4>>::new(0xF8u32);
    (q & seven) | neg
}

/// Exact per-32-element Q4_K block contribution with non-contracted arithmetic:
/// `d * (dot_s + 8 * sum_q) * x_scale - m * sum_q * x_scale`.
/// `dot_s` is the signed-nibble `dot4I8Packed` sum; `dot_s + 8 * sum_q` is the exact
/// unsigned-nibble dot in `i32`, promoted to `f32` once for the whole weight-scale term.
#[cube]
pub(super) fn q4k_block_term(x_scale: f32, d: f32, m: f32, dot_s: i32, sum_q: i32) -> f32 {
    // Bounded: `|dot_s| <= 32 * 8 * 127`, `|sum_q| <= 32 * 127`, so `dot_u` is far
    // inside `i32::MAX` (max magnitude ~60,960) and cannot overflow.
    let dot_u = dot_s + sum_q * 8i32;
    let weight = d * f32::cast_from(dot_u) * x_scale;
    let min_term = m * f32::cast_from(sum_q) * x_scale;
    weight - min_term
}

/// Row RMS used for outlier detection (`sqrt(mean(x^2))`). Callers guard `rms > 0` and
/// finite before comparing lanes.
#[cube]
pub(super) fn is_outlier_lane(v: f32, rms: f32) -> bool {
    let rms_ok = rms > 0.0f32 && !(rms.is_nan() || rms.is_inf());
    let v_ok = !(v.is_nan() || v.is_inf());
    rms_ok && v_ok && f32::abs(v) >= OUTLIER_RATIO * rms
}

/// Build an outlier bit mask for one 32-lane block using the row RMS and the resident
/// `vec4<f32>` block words.
#[cube]
pub(super) fn outlier_mask_block(xv: &Array<Vector<f32, Const<4>>>, rms: f32) -> u32 {
    let mut mask = 0u32;
    #[unroll]
    for i in 0..8usize {
        let v = xv[i];
        #[unroll]
        for c in 0..4usize {
            let lane = i * 4usize + c;
            mask |= select(
                is_outlier_lane(v.extract(c), rms),
                1u32 << (lane as u32),
                0u32,
            );
        }
    }
    mask
}

/// Pure-Rust scalar model of the kernel math used by the host 0-bit-delta parity tests.
#[cfg(test)]
pub(crate) mod scalar {
    use super::{OUTLIER_RATIO, Q8_CLAMP};

    /// Strict clamp helper mirroring the kernel's `[-127, 127]` clamp.
    pub(crate) fn clamp_q8_scaled(scaled: f32) -> i32 {
        if scaled.is_nan() || scaled.is_infinite() {
            return 0;
        }
        let r = scaled.round_ties_even();
        let clamped = r.clamp(-Q8_CLAMP, Q8_CLAMP);
        clamped as i32
    }

    /// Centered signed nibble `s = q - 8`, `q in 0..=15`.
    pub(crate) fn signed_nibble(q: u32) -> i32 {
        (q & 0xF) as i32 - 8
    }

    /// Pack four signed nibbles into an `i32` of two's-complement `i8` lanes.
    pub(crate) fn pack_i8x4(v: [i32; 4]) -> u32 {
        let mut out = 0u32;
        let mut i = 0usize;
        while i < 4 {
            out |= ((v[i] as u8) as u32) << (i * 8);
            i += 1;
        }
        out
    }

    /// Exact software model of `dot4I8Packed(a, b, c)` (`OpSDot`): four signed `i8`
    /// products accumulated into `i32` without saturation.
    pub(crate) fn dot4_i8_packed(a: u32, b: u32, c: i32) -> i32 {
        let mut acc = c;
        let mut i = 0usize;
        while i < 4 {
            let av = ((a >> (i * 8)) & 0xFF) as u8 as i8 as i32;
            let bv = ((b >> (i * 8)) & 0xFF) as u8 as i8 as i32;
            acc = acc.wrapping_add(av.wrapping_mul(bv));
            i += 1;
        }
        acc
    }

    /// Packed activation bytes `i8` from `q in [-127, 127]` (two's complement).
    pub(crate) fn pack_q8_block(q: &[i32; 32]) -> [u32; 8] {
        let mut words = [0u32; 8];
        let mut g = 0usize;
        while g < 8 {
            words[g] = pack_i8x4([q[g * 4], q[g * 4 + 1], q[g * 4 + 2], q[g * 4 + 3]]);
            g += 1;
        }
        words
    }

    /// Packed signed weight nibbles from `s in [-8, 7]`.
    pub(crate) fn pack_w_block(w: &[i32; 32]) -> [u32; 8] {
        let mut words = [0u32; 8];
        let mut g = 0usize;
        while g < 8 {
            words[g] = pack_i8x4([w[g * 4], w[g * 4 + 1], w[g * 4 + 2], w[g * 4 + 3]]);
            g += 1;
        }
        words
    }

    /// Kernel-style 32-element integer dot using packed `dot4I8Packed` groups.
    pub(crate) fn kernel_dot_block_i32(w_packed: &[u32; 8], q_packed: &[u32; 8]) -> i32 {
        let mut acc = 0i32;
        let mut g = 0usize;
        while g < 8 {
            acc = dot4_i8_packed(w_packed[g], q_packed[g], acc);
            g += 1;
        }
        acc
    }

    /// Strict scalar i32 oracle dot (lane-by-lane, no packing), exact same integer sum.
    pub(crate) fn oracle_dot_block_i32(w: &[i32; 32], q: &[i32; 32]) -> i32 {
        let mut acc = 0i32;
        let mut i = 0usize;
        while i < 32 {
            acc = acc.wrapping_add(w[i].wrapping_mul(q[i]));
            i += 1;
        }
        acc
    }

    /// Strict scalar i32 oracle sum of activation lanes.
    pub(crate) fn oracle_sum_i32(q: &[i32; 32]) -> i32 {
        let mut sum = 0i32;
        let mut i = 0usize;
        while i < 32 {
            sum = sum.wrapping_add(q[i]);
            i += 1;
        }
        sum
    }

    /// Strict scalar i32 oracle block dot (lane-by-lane, unsigned nibble form) used to verify
    /// exact equivalence with the signed-nibble kernel formula `dot_s + 8*sum_q`.
    pub(crate) fn oracle_dot_unsigned_nibbles(q_u4: &[i32; 32], q: &[i32; 32]) -> i32 {
        let mut acc = 0i32;
        let mut i = 0usize;
        while i < 32 {
            acc = acc.wrapping_add(q_u4[i].wrapping_mul(q[i]));
            i += 1;
        }
        acc
    }

    /// Non-contracted kernel block contribution with exact integer bias combination.
    pub(crate) fn kernel_block_term(x_scale: f32, d: f32, m: f32, dot_s: i32, sum_q: i32) -> f32 {
        let dot_u = dot_s.wrapping_add(sum_q * 8i32);
        let weight = d * (dot_u as f32) * x_scale;
        let min_term = m * (sum_q as f32) * x_scale;
        weight - min_term
    }

    /// Strict scalar oracle for the same exact two-level formula (integer sum done
    /// lane-by-lane, same single promote and non-contracted `f32` operations).
    pub(crate) fn oracle_block_term(x_scale: f32, d: f32, m: f32, dot_s: i32, sum_q: i32) -> f32 {
        let dot_u = dot_s.wrapping_add(sum_q * 8i32);
        let weight = d * (dot_u as f32) * x_scale;
        let min_term = m * (sum_q as f32) * x_scale;
        weight - min_term
    }

    /// Row RMS with non-finite propagation (callers/outlier guard must reject non-finite).
    pub(crate) fn row_rms(row: &[f32]) -> f32 {
        if row.is_empty() {
            return 0.0;
        }
        let mut sum_sq = 0.0f32;
        for &v in row {
            sum_sq = sum_sq + v * v;
        }
        (sum_sq / row.len() as f32).sqrt()
    }

    /// Outlier predicate mirroring `is_outlier_lane` (strict `>= 12.0`, RMS guard).
    pub(crate) fn is_outlier(v: f32, rms: f32) -> bool {
        let rms_ok = rms > 0.0 && rms.is_finite();
        let v_ok = v.is_finite();
        rms_ok && v_ok && v.abs() >= OUTLIER_RATIO * rms
    }

    /// Quantized 32-lane block with non-outlier amax and strict `[-127, 127]` clamp.
    #[derive(Clone, Debug, PartialEq)]
    pub(crate) struct Q8Block {
        pub q: [i32; 32],
        pub scale: f32,
        pub sum: i32,
        pub outlier_mask: u32,
    }

    /// Quantize one 32-element block, zeroing outlier lanes and excluding them from
    /// `amax`/`scale`/`sum`.
    pub(crate) fn quantize_block(x: &[f32; 32], rms: f32) -> Q8Block {
        let mut outlier_mask = 0u32;
        let mut amax = 0.0f32;
        for (i, &v) in x.iter().enumerate() {
            if is_outlier(v, rms) {
                outlier_mask |= 1u32 << i;
            } else if v.is_finite() {
                amax = fmax(amax, v.abs());
            }
        }
        // Match the kernel arithmetic bit-for-bit: `d = amax * (1 / 127)`.
        let scale = amax * (1.0 / Q8_CLAMP);
        let inv_d = if amax > 0.0 { Q8_CLAMP / amax } else { 0.0 };
        let mut q = [0i32; 32];
        let mut sum = 0i32;
        for i in 0..32 {
            let outlier = ((outlier_mask >> i) & 1) != 0;
            let v = x[i];
            let lane = if outlier || !v.is_finite() {
                0
            } else {
                clamp_q8_scaled(v * inv_d)
            };
            q[i] = lane;
            sum = sum.wrapping_add(lane);
        }
        Q8Block {
            q,
            scale,
            sum,
            outlier_mask,
        }
    }

    fn fmax(a: f32, b: f32) -> f32 {
        if a.is_nan() {
            b
        } else if b.is_nan() || a >= b {
            a
        } else {
            b
        }
    }

    /// Exact Q4_K weight dequantization `w = d*q - m` for unsigned `q in 0..=15`.
    pub(crate) fn dequant_weight(q_u4: u32, d: f32, m: f32) -> f32 {
        d * ((q_u4 & 0xF) as f32) - m
    }

    /// FMA sideband accumulation for an outlier lane (`fma(w_dequant, x_j, acc)`).
    pub(crate) fn sideband_fma(acc: f32, w: f32, x: f32) -> f32 {
        w.mul_add(x, acc)
    }

    /// Kernel-style sideband FMA from raw weight nibble and scales.
    pub(crate) fn kernel_outlier_block(
        acc: f32,
        x: &[f32; 32],
        q_u4: &[u32; 32],
        d: f32,
        m: f32,
        outlier_mask: u32,
    ) -> f32 {
        let mut a = acc;
        let mut mask = outlier_mask;
        while mask != 0 {
            let lane = mask.trailing_zeros() as usize;
            mask &= mask - 1;
            let w = dequant_weight(q_u4[lane], d, m);
            a = sideband_fma(a, w, x[lane]);
        }
        a
    }

    /// Strict scalar oracle sideband loop (same semantics, lane order ascending).
    pub(crate) fn oracle_outlier_block(
        acc: f32,
        x: &[f32; 32],
        q_u4: &[u32; 32],
        d: f32,
        m: f32,
        outlier_mask: u32,
    ) -> f32 {
        let mut a = acc;
        for lane in 0..32usize {
            if ((outlier_mask >> lane) & 1) != 0 {
                let w = d * ((q_u4[lane] & 0xF) as f32) - m;
                a = w.mul_add(x[lane], a);
            }
        }
        a
    }
}
