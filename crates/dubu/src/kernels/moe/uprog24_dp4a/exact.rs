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
pub(crate) const OUTLIER_RATIO: f32 = 12.0;
/// Q8_1 activation clamp bound (`[-127, 127]`).
pub(crate) const Q8_CLAMP: f32 = 127.0;

/// Clamp a scaled activation to `[-127, 127]`; non-finite values collapse to `0`.
#[cube]
pub(super) fn q8_clamped(scaled: f32) -> i32 {
    let finite = !(scaled.is_nan() || scaled.is_inf());
    let safe = select(finite, scaled, 0.0f32);
    let clamped = f32::clamp(f32::round(safe), -Q8_CLAMP, Q8_CLAMP);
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
/// `0.5 * scale * (2 * dot_s + sum_q)`. The `2 * dot_s + sum_q` integer combination
/// happens in `i32` before the single `i32 -> f32` promotion of the block dot term.
#[cube]
pub(super) fn uprog24_block_term_full(scale_w: f32, scale_x: f32, dot_s: i32, sum_q: i32) -> f32 {
    // Bounded: `|dot_s| <= 32 * 8 * 127`, `|sum_q| <= 32 * 127`; `dot2` is far below
    // `i32::MAX` (max magnitude ~69,128) and cannot overflow.
    let dot2 = dot_s * 2i32 + sum_q;
    let sw = scale_w * scale_x;
    let half_sw = sw * 0.5f32;
    half_sw * f32::cast_from(dot2)
}

/// Non-contracted draft U_PROG24 block contribution: `scale * 2 * dot_s`.
#[cube]
pub(super) fn uprog24_block_term_draft(scale_w: f32, scale_x: f32, dot_s: i32) -> f32 {
    let dot_f = f32::cast_from(dot_s);
    let sw = scale_w * scale_x;
    let sw2 = 2.0f32 * sw;
    sw2 * dot_f
}

/// Strict outlier predicate mirroring the host scalar model: lane must be finite,
/// row RMS must be finite and > 0, and `|v| >= 12 * rms`.
#[cube]
pub(super) fn is_outlier_lane(v: f32, rms: f32) -> bool {
    let rms_ok = rms > 0.0f32 && !(rms.is_nan() || rms.is_inf());
    let v_ok = !(v.is_nan() || v.is_inf());
    rms_ok && v_ok && f32::abs(v) >= OUTLIER_RATIO * rms
}

/// Extract one signed `i8` lane from a packed Q8_1 word as `i32`.
#[cube]
fn q8_lane_signed(word: u32, lane: u32) -> i32 {
    let byte = (word >> (lane * 8u32)) & 0xFFu32;
    select(
        byte >= 128u32,
        i32::cast_from(byte) - 256i32,
        i32::cast_from(byte),
    )
}

/// Sum of squared dequantized activation lanes in one 32-element Q8_1 block.
#[cube]
pub(super) fn q8_block_sum_sq(
    q0: Vector<u32, Const<4>>,
    q1: Vector<u32, Const<4>>,
    x_scale: f32,
) -> f32 {
    let mut sum_sq = 0.0f32;
    #[unroll]
    for k4 in 0..4usize {
        let w0 = q0.extract(k4);
        let w1 = q1.extract(k4);
        #[unroll]
        for b in 0..4usize {
            let v0 = x_scale * f32::cast_from(q8_lane_signed(w0, b as u32));
            let v1 = x_scale * f32::cast_from(q8_lane_signed(w1, b as u32));
            sum_sq = sum_sq + v0 * v0 + v1 * v1;
        }
    }
    sum_sq
}

/// Build the 32-lane outlier bit mask for a packed Q8_1 block against row RMS.
#[cube]
pub(super) fn outlier_mask_q8_block(
    q0: Vector<u32, Const<4>>,
    q1: Vector<u32, Const<4>>,
    x_scale: f32,
    rms: f32,
) -> u32 {
    let mut mask = 0u32;
    #[unroll]
    for k4 in 0..4usize {
        let w0 = q0.extract(k4);
        let w1 = q1.extract(k4);
        #[unroll]
        for b in 0..4usize {
            let lane = k4 * 4usize + b;
            let v0 = x_scale * f32::cast_from(q8_lane_signed(w0, b as u32));
            let v1 = x_scale * f32::cast_from(q8_lane_signed(w1, b as u32));
            mask |= select(is_outlier_lane(v0, rms), 1u32 << (lane as u32), 0u32);
            mask |= select(
                is_outlier_lane(v1, rms),
                1u32 << ((lane + 16usize) as u32),
                0u32,
            );
        }
    }
    mask
}

/// Zero the quantized `i8` bytes of outlier lanes so integer dp4a and `sum_q` never
/// double-count them.
#[cube]
fn mask_q8_word(word: u32, lane_mask: u32) -> u32 {
    let mut out = word;
    #[unroll]
    for b in 0..4usize {
        let keep = ((lane_mask >> (b as u32)) & 1u32) == 0u32;
        let byte_mask = select(keep, 0xFFu32 << ((b as u32) * 8u32), 0u32);
        out = out & (byte_mask | !(0xFFu32 << ((b as u32) * 8u32)));
    }
    out
}

/// Mask outlier lanes in both packed words of one 32-element Q8_1 block.
#[cube]
pub(super) fn mask_q8_block(
    q0: Vector<u32, Const<4>>,
    q1: Vector<u32, Const<4>>,
    out_mask: u32,
) -> (Vector<u32, Const<4>>, Vector<u32, Const<4>>) {
    let mut m0 = Vector::<u32, Const<4>>::new(0u32);
    let mut m1 = Vector::<u32, Const<4>>::new(0u32);
    #[unroll]
    for k4 in 0..4usize {
        let lane0 = (out_mask >> ((k4 * 4usize) as u32)) & 0xFu32;
        let lane1 = (out_mask >> ((16usize + k4 * 4usize) as u32)) & 0xFu32;
        m0.insert(k4, mask_q8_word(q0.extract(k4), lane0));
        m1.insert(k4, mask_q8_word(q1.extract(k4), lane1));
    }
    (m0, m1)
}

/// Sideband FMA for one outlier activation lane: `fma(w_dequant, x_j, acc)`.
#[cube]
pub(super) fn sideband_fma(acc: f32, w: f32, x: f32) -> f32 {
    fma(w, x, acc)
}

/// Accumulate exact dequantized-weight sideband contributions for full U_PROG24 weights.
/// Outlier activation lanes were zeroed out of every quantized dot and block sum, so each
/// lane contributes exactly once as `w_dequant * x_j` with zero double-counting.
#[cube]
pub(super) fn uprog24_outlier_full_sideband(
    acc: f32,
    hi: Vector<u32, Const<2>>,
    lo: Vector<u32, Const<2>>,
    scale_w: f32,
    q0: Vector<u32, Const<4>>,
    q1: Vector<u32, Const<4>>,
    x_scale: f32,
    out_mask: u32,
) -> f32 {
    let mut a = acc;
    if out_mask != 0u32 {
        let hi0 = hi.extract(0usize);
        let hi1 = hi.extract(1usize);
        let lo0 = lo.extract(0usize);
        let lo1 = lo.extract(1usize);
        for lane in 0..32usize {
            if ((out_mask >> (lane as u32)) & 1u32) != 0u32 {
                let half = lane / 16usize;
                let rem = lane % 16usize;
                let k4 = rem / 4usize;
                let b = rem % 4usize;
                let hword = select(half == 0usize, hi0, hi1);
                let lword = select(half == 0usize, lo0, lo1);
                let bit = (k4 * 8usize + b * 2usize) as u32;
                let hcode = (hword >> bit) & 0x03u32;
                let lcode = (lword >> bit) & 0x03u32;
                let q = (hcode << 2u32) | lcode;
                let w = (f32::cast_from(q) - 7.5f32) * scale_w;
                let x0 = q0.extract_dynamic(k4);
                let x1 = q1.extract_dynamic(k4);
                let xword = select(half == 0usize, x0, x1);
                let q_act = q8_lane_signed(xword, b as u32);
                let xv = x_scale * f32::cast_from(q_act);
                a = sideband_fma(a, w, xv);
            }
        }
    }
    a
}

/// Accumulate exact dequantized-weight sideband contributions for draft U_PROG24 weights
/// (`w_dequant = (4*h - 6) * scale = 2*s*scale`).
#[cube]
pub(super) fn uprog24_outlier_draft_sideband(
    acc: f32,
    hi: Vector<u32, Const<2>>,
    scale_w: f32,
    q0: Vector<u32, Const<4>>,
    q1: Vector<u32, Const<4>>,
    x_scale: f32,
    out_mask: u32,
) -> f32 {
    let mut a = acc;
    if out_mask != 0u32 {
        let hi0 = hi.extract(0usize);
        let hi1 = hi.extract(1usize);
        for lane in 0..32usize {
            if ((out_mask >> (lane as u32)) & 1u32) != 0u32 {
                let half = lane / 16usize;
                let rem = lane % 16usize;
                let k4 = rem / 4usize;
                let b = rem % 4usize;
                let hword = select(half == 0usize, hi0, hi1);
                let bit = (k4 * 8usize + b * 2usize) as u32;
                let hcode = (hword >> bit) & 0x03u32;
                let w = (4.0f32 * f32::cast_from(hcode) - 6.0f32) * scale_w;
                let x0 = q0.extract_dynamic(k4);
                let x1 = q1.extract_dynamic(k4);
                let xword = select(half == 0usize, x0, x1);
                let q_act = q8_lane_signed(xword, b as u32);
                let xv = x_scale * f32::cast_from(q_act);
                a = sideband_fma(a, w, xv);
            }
        }
    }
    a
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
        let dot2 = dot_s.wrapping_mul(2i32).wrapping_add(sum_q);
        let sw = scale_w * scale_x;
        let half_sw = sw * 0.5f32;
        half_sw * (dot2 as f32)
    }

    pub(crate) fn oracle_block_term_full(
        scale_w: f32,
        scale_x: f32,
        dot_s: i32,
        sum_q: i32,
    ) -> f32 {
        let dot2 = dot_s.wrapping_mul(2i32).wrapping_add(sum_q);
        let sw = scale_w * scale_x;
        let half_sw = sw * 0.5f32;
        half_sw * (dot2 as f32)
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
