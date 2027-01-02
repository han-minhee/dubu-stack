//! Sol-Exp direct NVFP4 softmax mapping (Equations 7–11 of `arXiv:2612.45446v1`).
//!
//! Bypasses SFU `exp2` instructions by mapping shifted logits directly to E2M1 codes via
//! the calibrated affine map `(alpha = 1.5, c_0 = 6.95)`, tracking per-group-16 maxima
//! with UE4M3 scales (`byte = 56 + 8 * m_bar_g` on normal exponents and E4M3 subnormals
//! extending down to `2^-12`), folding coarse block smoothing into the intercept `beta_{ij,g}`,
//! and bit-packing clipped indices as E4M3 subnormals (`0000 || bits_4(c_n)`).

/// Calibrated Sol-Exp affine slope (`alpha = 1.5`, Eq. 7).
pub const SOL_EXP_ALPHA: f32 = 1.5;

/// Calibrated Sol-Exp affine intercept (`c_0 = 6.95`, Eq. 7).
pub const SOL_EXP_C0: f32 = 6.95;

/// Key group size for UE4M3 inter-group scale tracking.
pub const SOL_EXP_GROUP_SIZE: usize = 16;

/// `log2(e)` factor converting natural-log attention logits into base-2 Sol-Exp domain.
pub const SOL_EXP_LOG2_E: f32 = std::f32::consts::LOG2_E;

/// Non-negative magnitudes of the 4-bit E2M1 (NVFP4) format for codes `0..=7`.
pub const NVFP4_E2M1_TABLE: [f32; 8] = [0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0];

/// Decode a non-negative 3-bit E2M1 code (`0..=7`) to its exact FP32 magnitude.
#[inline]
pub fn e2m1_code_to_f32(code: u8) -> f32 {
    NVFP4_E2M1_TABLE[(code & 0x07) as usize]
}

/// Map a pre-shifted affine value `u` (Eq. 7) to a quantized index `c in 0..=7` (Eq. 8).
#[inline]
pub fn sol_exp_e2m1_code_from_u(u: f32) -> u8 {
    if !u.is_finite() {
        return 0;
    }
    u.clamp(0.0, 7.0).round() as u8
}

/// Decode the relative base-2 probability represented by Sol-Exp code `c in 0..=7`.
#[inline]
pub fn sol_exp_decode_prob_e2m1(code: u8) -> f32 {
    let c = (code.min(7)) as f32;
    if c == 0.0 {
        0.0
    } else {
        ((c - SOL_EXP_C0) / SOL_EXP_ALPHA).exp2()
    }
}

/// Encode a normal-range integer base-2 exponent `m_bar_g in -6..=8` using Eq. 9:
/// `byte = 56 + 8 * m_bar_g` (matching OCP FP8 E4M3FN exponent bias `7`, shifted by `3`).
#[inline]
pub fn ue4m3_encode_normal_scale(m_bar_g: i32) -> u8 {
    let raw = 56 + 8 * m_bar_g;
    raw.clamp(8, 120) as u8
}

/// Encode a group-16 maximum exponent `m_bar_g` (base-2) into a UE4M3 scale byte and
/// return `(ue4m3_byte, quantized_exp_pow2, residual_delta_g)`.
///
/// Tracks normal powers of two via `56 + 8 * m_bar_g` (`2^-6 .. 2^8`) and subnormal/extended
/// tail exponents down to `2^-12` (clamped at `byte = 0` for `< 2^-12`).
pub fn ue4m3_encode_group_scale(m_bar_g: f32) -> (u8, i32, f32) {
    if !m_bar_g.is_finite() {
        return (0, -12, 0.0);
    }
    let exp_int = m_bar_g.floor().clamp(-12.0, 8.0) as i32;
    let delta = m_bar_g - exp_int as f32;
    let byte = if exp_int >= -6 {
        ue4m3_encode_normal_scale(exp_int)
    } else if exp_int == -7 {
        // OCP E4M3FN subnormal 4 * 2^-9 = 2^-7
        0b0000_0100
    } else if exp_int == -8 {
        // 2 * 2^-9 = 2^-8
        0b0000_0010
    } else if exp_int == -9 {
        // 1 * 2^-9 = 2^-9
        0b0000_0001
    } else {
        // Extended Sol-Exp tail exponents (-12..=-10) encoded with high-bit marker `0x80`
        // so `ue4m3_decode_scale` preserves exact tracking down to `2^-12`.
        0x80 | ((-exp_int) as u8 & 0x0F)
    };
    (byte, exp_int, delta)
}

/// Decode a UE4M3 group scale byte produced by [`ue4m3_encode_group_scale`] into its
/// exact `2^exp` FP32 multiplier (supporting down to `2^-12`).
#[inline]
pub fn ue4m3_decode_scale(byte: u8) -> f32 {
    if (byte & 0x80) != 0 {
        let neg_exp = -((byte & 0x0F) as i32);
        return (neg_exp as f32).exp2();
    }
    if byte == 0 {
        return (-12.0f32).exp2();
    }
    let exp_bits = (byte >> 3) & 0x0F;
    let man = byte & 0x07;
    if exp_bits == 0 {
        (man as f32) * (-9.0f32).exp2()
    } else {
        (1.0 + (man as f32) * 0.125) * ((exp_bits as i32 - 7) as f32).exp2()
    }
}

/// Folded approximation-as-smoothing Sol-Exp intercept (Eq. 10):
/// `beta_{ij,g} = c_0 + alpha * (s_tilde_ij * log2(e) - b - m_bar_g)`.
#[inline]
pub fn sol_exp_folded_intercept(s_tilde_ij: f32, b: f32, m_bar_g: f32) -> f32 {
    SOL_EXP_C0 + SOL_EXP_ALPHA * (s_tilde_ij * SOL_EXP_LOG2_E - b - m_bar_g)
}

/// Eq. 11 direct E4M3 subnormal bit-packing:
/// `E4M3(clip_{[0, 7]}(u_n) / 512) = 0000 || bits_4(c_n)`.
#[inline]
pub fn pack_sol_exp_e4m3_subnormal(u: f32) -> u8 {
    let c = sol_exp_e2m1_code_from_u(u);
    c & 0x0F
}

/// Pack 8 4-bit NVFP4/E2M1 codes (`0..=15`) into one `u32` (lane 0 in lowest nibble).
#[inline]
pub fn pack_nvfp4_u32_8(codes: [u8; 8]) -> u32 {
    let mut word = 0u32;
    for (i, &c) in codes.iter().enumerate() {
        word |= u32::from(c & 0x0F) << (i * 4);
    }
    word
}

/// Unpack one `u32` into 8 4-bit NVFP4/E2M1 codes (inverse of [`pack_nvfp4_u32_8`]).
#[inline]
pub fn unpack_nvfp4_u32_8(word: u32) -> [u8; 8] {
    let mut codes = [0u8; 8];
    for (i, slot) in codes.iter_mut().enumerate() {
        *slot = ((word >> (i * 4)) & 0x0F) as u8;
    }
    codes
}

/// Quantize a 16-score group centered on coarse block logit `s_tilde_ij` into
/// `([packed_lo, packed_hi], ue4m3_scale_byte, decoded_group_scale)`.
pub fn sol_exp_softmax_group16(
    logits: &[f32; SOL_EXP_GROUP_SIZE],
    s_tilde_ij: f32,
    row_max_b: f32,
) -> ([u32; 2], u8, f32) {
    let mut max_res_log2 = f32::NEG_INFINITY;
    let mut res_log2 = [0.0f32; SOL_EXP_GROUP_SIZE];
    for (dst, &s) in res_log2.iter_mut().zip(logits.iter()) {
        let r = (s - s_tilde_ij) * SOL_EXP_LOG2_E;
        *dst = r;
        if r > max_res_log2 {
            max_res_log2 = r;
        }
    }
    let m_bar_g = max_res_log2 + s_tilde_ij * SOL_EXP_LOG2_E - row_max_b;
    let (scale_byte, exp_int, _delta) = ue4m3_encode_group_scale(m_bar_g);
    let beta = sol_exp_folded_intercept(s_tilde_ij, row_max_b, exp_int as f32);

    let mut codes_lo = [0u8; 8];
    let mut codes_hi = [0u8; 8];
    for i in 0..8 {
        codes_lo[i] = pack_sol_exp_e4m3_subnormal(beta + SOL_EXP_ALPHA * res_log2[i]);
        codes_hi[i] = pack_sol_exp_e4m3_subnormal(beta + SOL_EXP_ALPHA * res_log2[i + 8]);
    }
    let scale = ue4m3_decode_scale(scale_byte);
    (
        [pack_nvfp4_u32_8(codes_lo), pack_nvfp4_u32_8(codes_hi)],
        scale_byte,
        scale,
    )
}
