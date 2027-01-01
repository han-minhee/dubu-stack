//! Exact two-level integer-sum helpers for the U_PROG24 DP4A kernels.
//!
//! U_PROG24 full weights are `(q - 7.5) * scale` with `q in 0..=15`; draft (`plane_hi`
//! only) weights are `(4*h - 6) * scale` with `h in 0..=3`.
//!
//! To feed signed `dot4I8Packed` (`OpSDot`) exact signed nibbles in `[-8, 7]`:
//! - full: `s = q - 8`, so `q - 7.5 = s + 0.5`; the block dot is
//!   `scale * dot(s, x_q) + 0.5 * scale * sum(x_q)`.
//! - draft: `s = 2*h - 3 in {-3, -1, 1, 3}`, so `4*h - 6 = 2*s`; no bias term is needed.
//!
//! Every 32-element activation block is clamped to `[-127, 127]` (never `-128`), each
//! block dot is accumulated strictly in `i32` through `dp4a`, promoted to `f32` once per
//! 32-element block, and scaled/accumulated with plain non-contracted `f32` multiply/add
//! under kernel `no_contraction` (the correction/zero-point term follows the same rule).

use crate::kernels::quant::spread_2bit_x4;
use cubecl::prelude::*;

/// Strict outlier crest-factor threshold (`|x_j| / RMS(x) >= 12.0`).
#[cfg(test)]
pub(crate) const OUTLIER_RATIO: f32 = 12.0;
/// Q8_1 activation clamp bound (`[-127, 127]`).
#[cfg(test)]
pub(crate) const Q8_CLAMP: f32 = 127.0;

/// Clamp a scaled activation to `[-127, 127]`; non-finite values collapse to `0`.
#[cube]
pub(super) fn q8_clamped(scaled: f32) -> i32 {
    let finite = !(scaled.is_nan() || scaled.is_inf());
    let safe = select(finite, scaled, 0.0f32);
    let clamped = f32::clamp(f32::round(safe), -127.0f32, 127.0f32);
    i32::cast_from(clamped)
}

/// Unpack 4 U_PROG24 full 4-bit codes (`hh`/`ll` low bytes) into four signed `i8` lanes
/// `s = q - 8 in [-8, 7]` encoded as two's-complement bytes in one `i32` word.
#[cube]
pub(super) fn uprog24_s8x4(hh: u32, ll: u32) -> i32 {
    let q = (spread_2bit_x4(hh) << 2u32) | spread_2bit_x4(ll);
    let seven = 0x0707_0707u32;
    let one = 0x0101_0101u32;
    let sign_bits = (q >> 3u32) & one;
    let neg = (sign_bits ^ one) * 0xF8u32;
    i32::reinterpret((q & seven) | neg)
}

/// Unpack 4 U_PROG24 draft 2-bit codes (`hh` low byte) into four signed `i8` lanes
/// `s = 2*h - 3 in {-3, -1, 1, 3}` encoded as two's-complement bytes in one `i32` word.
#[cube]
pub(super) fn uprog24_draft_s8x4(hh: u32) -> i32 {
    let t = spread_2bit_x4(hh);
    let one = 0x0101_0101u32;
    let sign_bits = (t >> 1u32) & one;
    let neg = (sign_bits ^ one) * 0xFCu32;
    let low = one | ((t & one) << 1u32);
    i32::reinterpret(low | neg)
}

/// Non-contracted full U_PROG24 block contribution:
/// `acc + scale * dot_s + (0.5 * scale) * sum_q`.
#[cube]
pub(super) fn uprog24_block_term_full(scale_w: f32, scale_x: f32, dot_s: i32, sum_q: i32) -> f32 {
    let dot_f = f32::cast_from(dot_s);
    let sum_f = f32::cast_from(sum_q);
    let sw = scale_w * scale_x;
    let term = sw * dot_f;
    let corr = (sw * 0.5f32) * sum_f;
    term + corr
}

/// Non-contracted draft U_PROG24 block contribution: `scale * 2 * dot_s`.
#[cube]
pub(super) fn uprog24_block_term_draft(scale_w: f32, scale_x: f32, dot_s: i32) -> f32 {
    let dot_f = f32::cast_from(dot_s);
    let sw = scale_w * scale_x;
    let sw2 = 2.0f32 * sw;
    sw2 * dot_f
}

/// Pure-Rust scalar model and strict scalar oracle helpers for host parity tests.
#[cfg(test)]
pub(crate) mod scalar {
    use super::{OUTLIER_RATIO, Q8_CLAMP};

    pub(crate) fn clamp_q8_scaled(scaled: f32) -> i32 {
        if scaled.is_nan() || scaled.is_infinite() {
            return 0;
        }
        let r = scaled.round_ties_even();
        r.clamp(-Q8_CLAMP, Q8_CLAMP) as i32
    }

    /// Full signed nibble `q - 8` for code `q in 0..=15`.
    pub(crate) fn full_signed_code(h: u32, l: u32) -> i32 {
        let q = (((h & 3) << 2) | (l & 3)) as i32;
        q - 8
    }

    /// Draft signed nibble `2*h - 3` for hi code `h in 0..=3`.
    pub(crate) fn draft_signed_code(h: u32) -> i32 {
        ((h & 3) as i32) * 2 - 3
    }

    /// Scalar mirror of `uprog24_s8x4` bit packing to verify the GPU helper mapping.
    pub(crate) fn pack_full_signed_codes(codes: [u32; 4]) -> u32 {
        let mut out = 0u32;
        for (i, &q) in codes.iter().enumerate() {
            let s = (q & 0xF) as i32 - 8;
            out |= ((s as u8) as u32) << (i * 8);
        }
        out
    }

    /// Scalar mirror of `uprog24_draft_s8x4` bit packing.
    pub(crate) fn pack_draft_signed_codes(codes: [u32; 4]) -> u32 {
        let mut out = 0u32;
        for (i, &h) in codes.iter().enumerate() {
            let s = (h & 3) as i32 * 2 - 3;
            out |= ((s as u8) as u32) << (i * 8);
        }
        out
    }

    pub(crate) fn pack_i8x4(v: [i32; 4]) -> u32 {
        let mut out = 0u32;
        for (i, &x) in v.iter().enumerate() {
            out |= ((x as u8) as u32) << (i * 8);
        }
        out
    }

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

    pub(crate) fn pack_block(v: &[i32; 32]) -> [u32; 8] {
        let mut out = [0u32; 8];
        for g in 0..8 {
            out[g] = pack_i8x4([v[g * 4], v[g * 4 + 1], v[g * 4 + 2], v[g * 4 + 3]]);
        }
        out
    }

    pub(crate) fn kernel_dot_block_i32(w: &[u32; 8], q: &[u32; 8]) -> i32 {
        let mut acc = 0i32;
        for g in 0..8 {
            acc = dot4_i8_packed(w[g], q[g], acc);
        }
        acc
    }

    pub(crate) fn oracle_dot_block_i32(w: &[i32; 32], q: &[i32; 32]) -> i32 {
        let mut acc = 0i32;
        for i in 0..32 {
            acc = acc.wrapping_add(w[i].wrapping_mul(q[i]));
        }
        acc
    }

    pub(crate) fn oracle_sum_i32(q: &[i32; 32]) -> i32 {
        let mut sum = 0i32;
        for &v in q.iter() {
            sum = sum.wrapping_add(v);
        }
        sum
    }

    pub(crate) fn kernel_block_term_full(
        scale_w: f32,
        scale_x: f32,
        dot_s: i32,
        sum_q: i32,
    ) -> f32 {
        let dot_f = dot_s as f32;
        let sum_f = sum_q as f32;
        let sw = scale_w * scale_x;
        let term = sw * dot_f;
        let corr = (sw * 0.5f32) * sum_f;
        term + corr
    }

    pub(crate) fn oracle_block_term_full(
        scale_w: f32,
        scale_x: f32,
        dot_s: i32,
        sum_q: i32,
    ) -> f32 {
        let dot_f = dot_s as f32;
        let sum_f = sum_q as f32;
        let sw = scale_w * scale_x;
        let term = sw * dot_f;
        let corr = (sw * 0.5f32) * sum_f;
        term + corr
    }

    pub(crate) fn kernel_block_term_draft(scale_w: f32, scale_x: f32, dot_s: i32) -> f32 {
        let dot_f = dot_s as f32;
        let sw = scale_w * scale_x;
        let sw2 = 2.0f32 * sw;
        sw2 * dot_f
    }

    pub(crate) fn oracle_block_term_draft(scale_w: f32, scale_x: f32, dot_s: i32) -> f32 {
        let dot_f = dot_s as f32;
        let sw = scale_w * scale_x;
        let sw2 = 2.0f32 * sw;
        sw2 * dot_f
    }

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

    pub(crate) fn is_outlier(v: f32, rms: f32) -> bool {
        let rms_ok = rms > 0.0 && rms.is_finite();
        let v_ok = v.is_finite();
        rms_ok && v_ok && v.abs() >= OUTLIER_RATIO * rms
    }

    #[derive(Clone, Debug, PartialEq)]
    pub(crate) struct Q8Block {
        pub q: [i32; 32],
        pub scale: f32,
        pub sum: i32,
        pub outlier_mask: u32,
    }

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
        let scale = amax / Q8_CLAMP;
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

    /// Full U_PROG24 dequantized weight `(q - 7.5) * scale`.
    pub(crate) fn dequant_full(h: u32, l: u32, scale: f32) -> f32 {
        let q = (((h & 3) << 2) | (l & 3)) as f32;
        (q - 7.5f32) * scale
    }

    /// Draft U_PROG24 dequantized weight `(4*h - 6) * scale`.
    pub(crate) fn dequant_draft(h: u32, scale: f32) -> f32 {
        let q = (h & 3) as f32;
        (4.0f32 * q - 6.0f32) * scale
    }

    pub(crate) fn sideband_fma(acc: f32, w: f32, x: f32) -> f32 {
        w.mul_add(x, acc)
    }

    /// Kernel-style sparse sideband loop over outlier lanes using full U_PROG24 weights.
    pub(crate) fn kernel_outlier_full(
        acc: f32,
        x: &[f32; 32],
        hi: &[u32; 32],
        lo: &[u32; 32],
        scale: f32,
        outlier_mask: u32,
    ) -> f32 {
        let mut a = acc;
        let mut mask = outlier_mask;
        while mask != 0 {
            let lane = mask.trailing_zeros() as usize;
            mask &= mask - 1;
            let w = dequant_full(hi[lane], lo[lane], scale);
            a = sideband_fma(a, w, x[lane]);
        }
        a
    }

    /// Strict scalar oracle sparse sideband loop (ascending lanes).
    pub(crate) fn oracle_outlier_full(
        acc: f32,
        x: &[f32; 32],
        hi: &[u32; 32],
        lo: &[u32; 32],
        scale: f32,
        outlier_mask: u32,
    ) -> f32 {
        let mut a = acc;
        for lane in 0..32usize {
            if ((outlier_mask >> lane) & 1) != 0 {
                let w = dequant_full(hi[lane], lo[lane], scale);
                a = w.mul_add(x[lane], a);
            }
        }
        a
    }
}
