use super::{f16_bits_to_f32, f32_to_f16_bits};
use crate::core::dtype::{CoreError, Result};

/// Quantize `f32` row into GGML `Q8_0` blocks (used for KV cache / test GGUF creation).
pub fn quantize_q8_0_row(src: &[f32]) -> Result<Vec<u8>> {
    if !src.len().is_multiple_of(32) {
        return Err(CoreError::ShapeMismatch(format!(
            "q8_0 quantize length {} not divisible by 32",
            src.len()
        )));
    }
    let blocks = src.len() / 32;
    let mut out = Vec::with_capacity(blocks * 34);
    for b in 0..blocks {
        let slice = &src[b * 32..(b + 1) * 32];
        let amax = slice
            .iter()
            .filter(|v| v.is_finite())
            .fold(0.0f32, |m, &v| m.max(v.abs()));
        let d_raw = if amax == 0.0 {
            0.0
        } else {
            (amax / 127.0).min(65504.0)
        };
        let d_bits = f32_to_f16_bits(d_raw);
        let d = f16_bits_to_f32(d_bits);
        let id = if d > 0.0 && d.is_finite() {
            1.0 / d
        } else {
            0.0
        };
        out.extend_from_slice(&d_bits.to_le_bytes());
        for &v in slice {
            let finite = if v.is_finite() { v } else { 0.0 };
            let q = (finite * id).round().clamp(-127.0, 127.0) as i8;
            out.push(q as u8);
        }
    }
    Ok(out)
}
/// Quantize `f32` row into GGML `Q4_0` blocks (for tests & model conversion).
pub fn quantize_q4_0_row(src: &[f32]) -> Result<Vec<u8>> {
    if !src.len().is_multiple_of(32) {
        return Err(CoreError::ShapeMismatch(format!(
            "q4_0 quantize length {} not divisible by 32",
            src.len()
        )));
    }
    let blocks = src.len() / 32;
    let mut out = Vec::with_capacity(blocks * 18);
    for b in 0..blocks {
        let slice = &src[b * 32..(b + 1) * 32];
        let mut amax = 0.0f32;
        let mut max_signed = 0.0f32;
        for &v in slice {
            if v.abs() > amax {
                amax = v.abs();
                max_signed = v;
            }
        }
        let d = max_signed / -8.0;
        let id = if d != 0.0 { 1.0 / d } else { 0.0 };
        out.extend_from_slice(&f32_to_f16_bits(d).to_le_bytes());
        for i in 0..16 {
            let q0 = ((slice[i] * id + 8.5) as i32).clamp(0, 15) as u8;
            let q1 = ((slice[i + 16] * id + 8.5) as i32).clamp(0, 15) as u8;
            out.push(q0 | (q1 << 4));
        }
    }
    Ok(out)
}
/// Quantize `f32` row into GGML `Q4_K` super-blocks (used for synthetic GGUF tests & benchmarks).
pub fn quantize_q4_k_row(src: &[f32]) -> Result<Vec<u8>> {
    if !src.len().is_multiple_of(256) {
        return Err(CoreError::ShapeMismatch(format!(
            "q4_k quantize length {} not divisible by 256",
            src.len()
        )));
    }
    let blocks = src.len() / 256;
    let mut out = Vec::with_capacity(blocks * 144);
    for b in 0..blocks {
        let sb = &src[b * 256..(b + 1) * 256];
        let mut sub_scales = [0.0f32; 8];
        let mut sub_mins = [0.0f32; 8];
        let mut max_scale = 0.0f32;
        let mut max_min = 0.0f32;

        for j in 0..8 {
            let sub = &sb[j * 32..(j + 1) * 32];
            let mut vmin = f32::INFINITY;
            let mut vmax = f32::NEG_INFINITY;
            for &v in sub {
                if v.is_finite() {
                    vmin = vmin.min(v);
                    vmax = vmax.max(v);
                }
            }
            if !vmin.is_finite() || !vmax.is_finite() {
                vmin = 0.0;
                vmax = 0.0;
            }
            let min_shift = (-vmin).max(0.0);
            let span = (vmax + min_shift).max(0.0);
            let scale = span / 15.0;
            sub_scales[j] = scale;
            sub_mins[j] = min_shift;
            max_scale = max_scale.max(scale);
            max_min = max_min.max(min_shift);
        }

        let d = if max_scale > 0.0 {
            (max_scale / 63.0).min(65504.0)
        } else {
            0.0
        };
        let dmin = if max_min > 0.0 {
            (max_min / 63.0).min(65504.0)
        } else {
            0.0
        };
        let d_eff = f16_bits_to_f32(f32_to_f16_bits(d));
        let dmin_eff = f16_bits_to_f32(f32_to_f16_bits(dmin));

        let mut sc_q = [0u8; 8];
        let mut m_q = [0u8; 8];
        for j in 0..8 {
            sc_q[j] = if d_eff > 0.0 {
                (sub_scales[j] / d_eff).round().clamp(0.0, 63.0) as u8
            } else {
                0
            };
            m_q[j] = if dmin_eff > 0.0 {
                (sub_mins[j] / dmin_eff).round().clamp(0.0, 63.0) as u8
            } else {
                0
            };
        }

        let mut scales_packed = [0u8; 12];
        for j in 0..4 {
            scales_packed[j] = sc_q[j] | ((sc_q[j + 4] >> 4) << 6);
            scales_packed[j + 4] = m_q[j] | ((m_q[j + 4] >> 4) << 6);
        }
        for j in 0..4 {
            scales_packed[j + 8] = (sc_q[j + 4] & 0x0F) | ((m_q[j + 4] & 0x0F) << 4);
        }

        let mut qs = [0u8; 128];
        for chunk in 0..4 {
            let is = chunk * 2;
            let d1 = d_eff * (sc_q[is] as f32);
            let min1 = dmin_eff * (m_q[is] as f32);
            let d2 = d_eff * (sc_q[is + 1] as f32);
            let min2 = dmin_eff * (m_q[is + 1] as f32);
            let id1 = if d1 > 0.0 { 1.0 / d1 } else { 0.0 };
            let id2 = if d2 > 0.0 { 1.0 / d2 } else { 0.0 };

            let base_el = chunk * 64;
            for l in 0..32 {
                let q0 = ((sb[base_el + l] + min1) * id1).round().clamp(0.0, 15.0) as u8;
                let q1 = ((sb[base_el + 32 + l] + min2) * id2)
                    .round()
                    .clamp(0.0, 15.0) as u8;
                qs[chunk * 32 + l] = q0 | (q1 << 4);
            }
        }

        out.extend_from_slice(&f32_to_f16_bits(d_eff).to_le_bytes());
        out.extend_from_slice(&f32_to_f16_bits(dmin_eff).to_le_bytes());
        out.extend_from_slice(&scales_packed);
        out.extend_from_slice(&qs);
    }
    Ok(out)
}
/// Quantize `f32` row into GGML `Q5_0` blocks (32 weights -> 22 bytes, 5.50 bpw).
pub fn quantize_q5_0_row(src: &[f32]) -> Result<Vec<u8>> {
    if !src.len().is_multiple_of(32) {
        return Err(CoreError::ShapeMismatch(format!(
            "q5_0 quantize length {} not divisible by 32",
            src.len()
        )));
    }
    let blocks = src.len() / 32;
    let mut out = Vec::with_capacity(blocks * 22);
    for b in 0..blocks {
        let slice = &src[b * 32..(b + 1) * 32];
        let mut amax = 0.0f32;
        let mut max_signed = 0.0f32;
        for &v in slice {
            let finite = if v.is_finite() { v } else { 0.0 };
            if finite.abs() > amax {
                amax = finite.abs();
                max_signed = finite;
            }
        }
        let d_raw = max_signed / -16.0;
        let d_bits = f32_to_f16_bits(d_raw);
        let d = f16_bits_to_f32(d_bits);
        let id = if d != 0.0 && d.is_finite() {
            1.0 / d
        } else {
            0.0
        };
        let mut qh = 0u32;
        let mut qs = [0u8; 16];
        for j in 0..16 {
            let v0 = if slice[j].is_finite() { slice[j] } else { 0.0 };
            let v1 = if slice[j + 16].is_finite() {
                slice[j + 16]
            } else {
                0.0
            };
            let q0 = (v0 * id + 16.0).round().clamp(0.0, 31.0) as u32;
            let q1 = (v1 * id + 16.0).round().clamp(0.0, 31.0) as u32;
            qh |= ((q0 >> 4) & 1) << j;
            qh |= ((q1 >> 4) & 1) << (j + 16);
            qs[j] = ((q0 & 0x0F) as u8) | (((q1 & 0x0F) as u8) << 4);
        }
        out.extend_from_slice(&d_bits.to_le_bytes());
        out.extend_from_slice(&qh.to_le_bytes());
        out.extend_from_slice(&qs);
    }
    Ok(out)
}
/// Quantize `f32` row into GGML `Q6_K` super-blocks (256 weights -> 210 bytes, 6.56 bpw).
pub fn quantize_q6_k_row(src: &[f32]) -> Result<Vec<u8>> {
    if !src.len().is_multiple_of(256) {
        return Err(CoreError::ShapeMismatch(format!(
            "q6_k quantize length {} not divisible by 256",
            src.len()
        )));
    }
    let blocks = src.len() / 256;
    let mut out = Vec::with_capacity(blocks * 210);
    for b in 0..blocks {
        let sb = &src[b * 256..(b + 1) * 256];
        let mut sub_scales = [0.0f32; 16];
        let mut max_abs_scale = 0.0f32;
        for (s, sc_out) in sub_scales.iter_mut().enumerate() {
            let sub = &sb[s * 16..(s + 1) * 16];
            let mut amax = 0.0f32;
            let mut max_signed = 0.0f32;
            for &v in sub {
                let finite = if v.is_finite() { v } else { 0.0 };
                if finite.abs() > amax {
                    amax = finite.abs();
                    max_signed = finite;
                }
            }
            let sc = max_signed / -32.0;
            *sc_out = sc;
            max_abs_scale = max_abs_scale.max(sc.abs());
        }
        let d_raw = if max_abs_scale > 0.0 {
            (max_abs_scale / 127.0).min(65504.0)
        } else {
            0.0
        };
        let d_bits = f32_to_f16_bits(d_raw);
        let d_eff = f16_bits_to_f32(d_bits);

        let mut sc_i8 = [0i8; 16];
        let mut q_vals = [0u8; 256];
        for s in 0..16 {
            let sq = if d_eff > 0.0 {
                (sub_scales[s] / d_eff).round().clamp(-127.0, 127.0) as i8
            } else {
                0
            };
            sc_i8[s] = sq;
            let eff_s = d_eff * (sq as f32);
            let inv_s = if eff_s != 0.0 { 1.0 / eff_s } else { 0.0 };
            for i in 0..16 {
                let v = sb[s * 16 + i];
                let finite = if v.is_finite() { v } else { 0.0 };
                let q = ((finite * inv_s).round().clamp(-32.0, 31.0) as i32 + 32) as u8;
                q_vals[s * 16 + i] = q;
            }
        }

        let mut ql = [0u8; 128];
        let mut qh = [0u8; 64];
        for n_half in 0..2 {
            let y_base = n_half * 128;
            let ql_base = n_half * 64;
            let qh_base = n_half * 32;
            for l in 0..32 {
                let q1 = q_vals[y_base + l];
                let q2 = q_vals[y_base + l + 32];
                let q3 = q_vals[y_base + l + 64];
                let q4 = q_vals[y_base + l + 96];
                ql[ql_base + l] = (q1 & 0x0F) | ((q3 & 0x0F) << 4);
                ql[ql_base + l + 32] = (q2 & 0x0F) | ((q4 & 0x0F) << 4);
                qh[qh_base + l] = ((q1 >> 4) & 3)
                    | (((q2 >> 4) & 3) << 2)
                    | (((q3 >> 4) & 3) << 4)
                    | (((q4 >> 4) & 3) << 6);
            }
        }

        out.extend_from_slice(&ql);
        out.extend_from_slice(&qh);
        for &s in &sc_i8 {
            out.push(s as u8);
        }
        out.extend_from_slice(&d_bits.to_le_bytes());
    }
    Ok(out)
}
