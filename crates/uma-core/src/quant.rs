use bytemuck::{Pod, Zeroable};
use half::{bf16, f16};

use crate::dtype::{CoreError, DType, Result};

/// GGML `Q4_0` block (32 elements, 18 bytes).
#[repr(C, packed)]
#[derive(Clone, Copy, Pod, Zeroable)]
pub struct BlockQ4_0 {
    pub d: u16,
    pub qs: [u8; 16],
}

/// GGML `Q8_0` block (32 elements, 34 bytes).
#[repr(C, packed)]
#[derive(Clone, Copy, Pod, Zeroable)]
pub struct BlockQ8_0 {
    pub d: u16,
    pub qs: [i8; 32],
}

/// GGML `Q4_K` super-block (256 elements, 144 bytes).
#[repr(C, packed)]
#[derive(Clone, Copy, Pod, Zeroable)]
pub struct BlockQ4K {
    pub d: u16,
    pub dmin: u16,
    pub scales: [u8; 12],
    pub qs: [u8; 128],
}

/// GGML `Q6_K` super-block (256 elements, 210 bytes).
#[repr(C, packed)]
#[derive(Clone, Copy, Pod, Zeroable)]
pub struct BlockQ6K {
    pub ql: [u8; 128],
    pub qh: [u8; 64],
    pub scales: [i8; 16],
    pub d: u16,
}

const _: () = assert!(size_of::<BlockQ4_0>() == 18);
const _: () = assert!(size_of::<BlockQ8_0>() == 34);
const _: () = assert!(size_of::<BlockQ4K>() == 144);
const _: () = assert!(size_of::<BlockQ6K>() == 210);

/// Extract 6-bit scale `sc` and min `m` for sub-block `j in 0..8` of GGML `Q4_K`.
#[inline]
pub fn get_scale_min_k4(j: usize, q: &[u8; 12]) -> (u8, u8) {
    if j < 4 {
        (q[j] & 63, q[j + 4] & 63)
    } else {
        let sc = (q[j + 4] & 0xF) | ((q[j - 4] >> 6) << 4);
        let m = (q[j + 4] >> 4) | ((q[j] >> 6) << 4);
        (sc, m)
    }
}

#[inline]
pub fn f16_bits_to_f32(bits: u16) -> f32 {
    f16::from_bits(bits).to_f32()
}

#[inline]
pub fn f32_to_f16_bits(val: f32) -> u16 {
    f16::from_f32(val).to_bits()
}

pub fn dequantize_q4_0_row(src: &[u8], dst: &mut [f32]) -> Result<()> {
    let cols = dst.len();
    let expected = DType::Q4_0.row_bytes(cols)?;
    if src.len() < expected {
        return Err(CoreError::ShapeMismatch(format!(
            "q4_0 row needs {expected} bytes, got {}",
            src.len()
        )));
    }
    let blocks = cols / 32;
    for b in 0..blocks {
        let off = b * 18;
        let d = f16_bits_to_f32(u16::from_le_bytes([src[off], src[off + 1]]));
        let qs = &src[off + 2..off + 18];
        let out = &mut dst[b * 32..(b + 1) * 32];
        for (i, &byte) in qs.iter().enumerate() {
            let lo = (byte & 0x0F) as i32 - 8;
            let hi = (byte >> 4) as i32 - 8;
            out[i] = lo as f32 * d;
            out[i + 16] = hi as f32 * d;
        }
    }
    Ok(())
}

pub fn dequantize_q8_0_row(src: &[u8], dst: &mut [f32]) -> Result<()> {
    let cols = dst.len();
    let expected = DType::Q8_0.row_bytes(cols)?;
    if src.len() < expected {
        return Err(CoreError::ShapeMismatch(format!(
            "q8_0 row needs {expected} bytes, got {}",
            src.len()
        )));
    }
    let blocks = cols / 32;
    for b in 0..blocks {
        let off = b * 34;
        let d = f16_bits_to_f32(u16::from_le_bytes([src[off], src[off + 1]]));
        let qs = &src[off + 2..off + 34];
        let out = &mut dst[b * 32..(b + 1) * 32];
        for i in 0..32 {
            out[i] = (qs[i] as i8) as f32 * d;
        }
    }
    Ok(())
}

pub fn dequantize_q4_k_row(src: &[u8], dst: &mut [f32]) -> Result<()> {
    let cols = dst.len();
    let expected = DType::Q4_K.row_bytes(cols)?;
    if src.len() < expected {
        return Err(CoreError::ShapeMismatch(format!(
            "q4_k row needs {expected} bytes, got {}",
            src.len()
        )));
    }
    let blocks = cols / 256;
    for b in 0..blocks {
        let off = b * 144;
        let d = f16_bits_to_f32(u16::from_le_bytes([src[off], src[off + 1]]));
        let dmin = f16_bits_to_f32(u16::from_le_bytes([src[off + 2], src[off + 3]]));
        let mut scales = [0u8; 12];
        scales.copy_from_slice(&src[off + 4..off + 16]);
        let qs = &src[off + 16..off + 144];
        let out = &mut dst[b * 256..(b + 1) * 256];

        let mut is = 0usize;
        let mut y_idx = 0usize;
        for chunk in 0..4 {
            let (sc1, m1) = get_scale_min_k4(is, &scales);
            let d1 = d * (sc1 as f32);
            let min1 = dmin * (m1 as f32);
            let (sc2, m2) = get_scale_min_k4(is + 1, &scales);
            let d2 = d * (sc2 as f32);
            let min2 = dmin * (m2 as f32);

            let q_chunk = &qs[chunk * 32..(chunk + 1) * 32];
            for l in 0..32 {
                out[y_idx + l] = d1 * ((q_chunk[l] & 0x0F) as f32) - min1;
            }
            for l in 0..32 {
                out[y_idx + 32 + l] = d2 * ((q_chunk[l] >> 4) as f32) - min2;
            }
            y_idx += 64;
            is += 2;
        }
    }
    Ok(())
}

pub fn dequantize_q6_k_row(src: &[u8], dst: &mut [f32]) -> Result<()> {
    let cols = dst.len();
    let expected = DType::Q6_K.row_bytes(cols)?;
    if src.len() < expected {
        return Err(CoreError::ShapeMismatch(format!(
            "q6_k row needs {expected} bytes, got {}",
            src.len()
        )));
    }
    let blocks = cols / 256;
    for b in 0..blocks {
        let off = b * 210;
        let ql = &src[off..off + 128];
        let qh = &src[off + 128..off + 192];
        let sc_bytes = &src[off + 192..off + 208];
        let d = f16_bits_to_f32(u16::from_le_bytes([src[off + 208], src[off + 209]]));
        let out = &mut dst[b * 256..(b + 1) * 256];

        for n_half in 0..2 {
            let ql_h = &ql[n_half * 64..];
            let qh_h = &qh[n_half * 32..];
            let sc_h = &sc_bytes[n_half * 8..];
            let y_base = n_half * 128;
            for l in 0..32 {
                let is = l / 16;
                let q1 = ((ql_h[l] & 0x0F) | ((qh_h[l] & 3) << 4)) as i32 - 32;
                let q2 = ((ql_h[l + 32] & 0x0F) | (((qh_h[l] >> 2) & 3) << 4)) as i32 - 32;
                let q3 = ((ql_h[l] >> 4) | (((qh_h[l] >> 4) & 3) << 4)) as i32 - 32;
                let q4 = ((ql_h[l + 32] >> 4) | (((qh_h[l] >> 6) & 3) << 4)) as i32 - 32;

                out[y_base + l] = d * ((sc_h[is] as i8) as f32) * (q1 as f32);
                out[y_base + l + 32] = d * ((sc_h[is + 2] as i8) as f32) * (q2 as f32);
                out[y_base + l + 64] = d * ((sc_h[is + 4] as i8) as f32) * (q3 as f32);
                out[y_base + l + 96] = d * ((sc_h[is + 6] as i8) as f32) * (q4 as f32);
            }
        }
    }
    Ok(())
}

/// Dequantize any supported GGML row buffer into `dst`.
pub fn dequantize_row(dtype: DType, src: &[u8], dst: &mut [f32]) -> Result<()> {
    match dtype {
        DType::F32 => {
            if src.len() < dst.len() * 4 {
                return Err(CoreError::ShapeMismatch("f32 row buffer too short".into()));
            }
            for (i, chunk) in src[..dst.len() * 4].as_chunks::<4>().0.iter().enumerate() {
                dst[i] = f32::from_le_bytes(*chunk);
            }
            Ok(())
        }
        DType::F16 => {
            if src.len() < dst.len() * 2 {
                return Err(CoreError::ShapeMismatch("f16 row buffer too short".into()));
            }
            for (i, chunk) in src[..dst.len() * 2].as_chunks::<2>().0.iter().enumerate() {
                dst[i] = f16::from_le_bytes(*chunk).to_f32();
            }
            Ok(())
        }
        DType::BF16 => {
            if src.len() < dst.len() * 2 {
                return Err(CoreError::ShapeMismatch("bf16 row buffer too short".into()));
            }
            for (i, chunk) in src[..dst.len() * 2].as_chunks::<2>().0.iter().enumerate() {
                dst[i] = bf16::from_le_bytes(*chunk).to_f32();
            }
            Ok(())
        }
        DType::Q4_0 => dequantize_q4_0_row(src, dst),
        DType::Q8_0 => dequantize_q8_0_row(src, dst),
        DType::Q4_K => dequantize_q4_k_row(src, dst),
        DType::Q6_K => dequantize_q6_k_row(src, dst),
    }
}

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
        let amax = slice.iter().fold(0.0f32, |m, &v| m.max(v.abs()));
        let d = if amax == 0.0 { 0.0 } else { amax / 127.0 };
        let id = if d == 0.0 { 0.0 } else { 1.0 / d };
        out.extend_from_slice(&f32_to_f16_bits(d).to_le_bytes());
        for &v in slice {
            let q = (v * id).round().clamp(-127.0, 127.0) as i8;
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
                vmin = vmin.min(v);
                vmax = vmax.max(v);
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
            max_scale / 63.0
        } else {
            0.0
        };
        let dmin = if max_min > 0.0 { max_min / 63.0 } else { 0.0 };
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
