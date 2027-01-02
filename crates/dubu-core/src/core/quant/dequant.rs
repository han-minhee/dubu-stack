use super::{
    IQ3_GRID, IQ3S_GRID, IQ4_VALUES, KVALUES_FP4, e8m0_to_f32_half, f16_bits_to_f32,
    get_scale_min_k4, ue4m3_to_f32,
};
use crate::core::dtype::{CoreError, DType, Result};
use half::{bf16, f16};

fn dequantize_iq_row(dtype: DType, src: &[u8], dst: &mut [f32]) -> Result<()> {
    if src.len() != dtype.row_bytes(dst.len())? {
        return Err(CoreError::ShapeMismatch(format!(
            "invalid {dtype:?} row length"
        )));
    }
    for (block, out) in src
        .chunks_exact(dtype.block_bytes())
        .zip(dst.chunks_exact_mut(dtype.block_size()))
    {
        let d = f16::from_le_bytes([block[0], block[1]]).to_f32();
        if dtype == DType::IQ4_NL {
            for (j, &q) in block[2..].iter().enumerate() {
                out[j] = d * IQ4_VALUES[(q & 15) as usize] as f32;
                out[j + 16] = d * IQ4_VALUES[(q >> 4) as usize] as f32;
            }
            continue;
        }
        let meta_chunks = block
            .get(66..98)
            .ok_or_else(|| CoreError::ShapeMismatch(format!("invalid {dtype:?} block length")))?
            .as_chunks::<4>()
            .0;
        for (group, (values, &meta_bytes)) in out
            .as_chunks_mut::<32>()
            .0
            .iter_mut()
            .zip(meta_chunks.iter())
            .enumerate()
        {
            let meta = u32::from_le_bytes(meta_bytes);
            let scale = d * (0.25 + 0.5 * (meta >> 28) as f32);
            for (i, eight) in values.as_chunks_mut::<8>().0.iter_mut().enumerate() {
                // Seven explicit signs plus a parity bit for the last element.
                let code = (meta >> (i * 7)) & 127;
                let signs = code | ((code.count_ones() & 1) << 7);
                let index = 2 + 8 * group + 2 * i;
                for (j, v) in eight.iter_mut().enumerate() {
                    let grid = IQ3_GRID[block[index + j / 4] as usize].to_le_bytes();
                    let magnitude = scale * grid[j % 4] as f32;
                    *v = if signs & (1 << j) != 0 {
                        -magnitude
                    } else {
                        magnitude
                    };
                }
            }
        }
    }
    Ok(())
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
pub fn dequantize_q5_0_row(src: &[u8], dst: &mut [f32]) -> Result<()> {
    let cols = dst.len();
    let expected = DType::Q5_0.row_bytes(cols)?;
    if src.len() < expected {
        return Err(CoreError::ShapeMismatch(format!(
            "q5_0 row needs {expected} bytes, got {}",
            src.len()
        )));
    }
    let blocks = cols / 32;
    for b in 0..blocks {
        let off = b * 22;
        let d = f16_bits_to_f32(u16::from_le_bytes([src[off], src[off + 1]]));
        let qh = u32::from_le_bytes([src[off + 2], src[off + 3], src[off + 4], src[off + 5]]);
        let qs = &src[off + 6..off + 22];
        let out = &mut dst[b * 32..(b + 1) * 32];
        for (j, &byte) in qs.iter().enumerate() {
            let xh_0 = ((qh >> j) & 1) << 4;
            let xh_1 = ((qh >> (j + 16)) & 1) << 4;
            let x0 = (((byte & 0x0F) as u32) | xh_0) as i32 - 16;
            let x1 = (((byte >> 4) as u32) | xh_1) as i32 - 16;
            out[j] = x0 as f32 * d;
            out[j + 16] = x1 as f32 * d;
        }
    }
    Ok(())
}
pub fn dequantize_q5_1_row(src: &[u8], dst: &mut [f32]) -> Result<()> {
    let cols = dst.len();
    let expected = DType::Q5_1.row_bytes(cols)?;
    if src.len() < expected {
        return Err(CoreError::ShapeMismatch(format!(
            "q5_1 row needs {expected} bytes, got {}",
            src.len()
        )));
    }
    let blocks = cols / 32;
    for b in 0..blocks {
        let off = b * 24;
        let d = f16_bits_to_f32(u16::from_le_bytes([src[off], src[off + 1]]));
        let m = f16_bits_to_f32(u16::from_le_bytes([src[off + 2], src[off + 3]]));
        let qh = u32::from_le_bytes([src[off + 4], src[off + 5], src[off + 6], src[off + 7]]);
        let qs = &src[off + 8..off + 24];
        let out = &mut dst[b * 32..(b + 1) * 32];
        for (j, &byte) in qs.iter().enumerate() {
            let xh_0 = ((qh >> j) & 1) << 4;
            let xh_1 = ((qh >> (j + 16)) & 1) << 4;
            let x0 = ((byte & 0x0F) as u32) | xh_0;
            let x1 = ((byte >> 4) as u32) | xh_1;
            out[j] = (x0 as f32) * d + m;
            out[j + 16] = (x1 as f32) * d + m;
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
pub fn dequantize_q2_k_row(src: &[u8], dst: &mut [f32]) -> Result<()> {
    let cols = dst.len();
    let expected = DType::Q2_K.row_bytes(cols)?;
    if src.len() < expected {
        return Err(CoreError::ShapeMismatch(format!(
            "q2_k row needs {expected} bytes, got {}",
            src.len()
        )));
    }
    let blocks = cols / 256;
    for b in 0..blocks {
        let off = b * 84;
        let scales = &src[off..off + 16];
        let mut q = &src[off + 16..off + 80];
        let d = f16_bits_to_f32(u16::from_le_bytes([src[off + 80], src[off + 81]]));
        let dmin = f16_bits_to_f32(u16::from_le_bytes([src[off + 82], src[off + 83]]));
        let out = &mut dst[b * 256..(b + 1) * 256];

        let mut is = 0usize;
        let mut y_idx = 0usize;
        for _n in 0..2 {
            let mut shift = 0u32;
            for _j in 0..4 {
                let sc0 = scales[is];
                is += 1;
                let dl0 = d * ((sc0 & 0x0F) as f32);
                let ml0 = dmin * ((sc0 >> 4) as f32);
                for l in 0..16 {
                    out[y_idx + l] = dl0 * (((q[l] >> shift) & 3) as f32) - ml0;
                }
                y_idx += 16;

                let sc1 = scales[is];
                is += 1;
                let dl1 = d * ((sc1 & 0x0F) as f32);
                let ml1 = dmin * ((sc1 >> 4) as f32);
                for l in 0..16 {
                    out[y_idx + l] = dl1 * (((q[l + 16] >> shift) & 3) as f32) - ml1;
                }
                y_idx += 16;
                shift += 2;
            }
            q = &q[32..];
        }
    }
    Ok(())
}
/// Dequantize GGML `IQ3_S` (3.4375 bpw, 110-byte / 256-element blocks) into `dst`.
pub fn dequantize_iq3_s_row(src: &[u8], dst: &mut [f32]) -> Result<()> {
    let cols = dst.len();
    let expected = DType::IQ3_S.row_bytes(cols)?;
    if src.len() < expected {
        return Err(CoreError::ShapeMismatch(format!(
            "iq3_s row needs {expected} bytes, got {}",
            src.len()
        )));
    }
    let blocks = cols / 256;
    for b in 0..blocks {
        let off = b * 110;
        let block = &src[off..off + 110];
        let d = f16_bits_to_f32(u16::from_le_bytes([block[0], block[1]]));
        let qs = &block[2..66];
        let qh = &block[66..74];
        let signs = &block[74..106];
        let scales = &block[106..110];
        let out = &mut dst[b * 256..(b + 1) * 256];
        let mut y = 0usize;
        for pair in 0..4 {
            let scale_byte = scales[pair];
            let db1 = d * (1.0 + 2.0 * (scale_byte & 0x0f) as f32);
            let db2 = d * (1.0 + 2.0 * (scale_byte >> 4) as f32);
            for sub in 0..2 {
                let db = if sub == 0 { db1 } else { db2 };
                let qh_byte = qh[2 * pair + sub] as usize;
                let qs_base = pair * 16 + sub * 8;
                let signs_base = pair * 8 + sub * 4;
                for l in 0..4 {
                    // 9-bit grid index: qs byte gives bits 0..8, qh bit 2l (or 2l+1) gives bit 8.
                    let grid1_idx = qs[qs_base + 2 * l] as usize | ((qh_byte << (8 - 2 * l)) & 256);
                    let grid2_idx =
                        qs[qs_base + 2 * l + 1] as usize | ((qh_byte << (7 - 2 * l)) & 256);
                    let grid1 = IQ3S_GRID[grid1_idx].to_le_bytes();
                    let grid2 = IQ3S_GRID[grid2_idx].to_le_bytes();
                    let s = signs[signs_base + l];
                    for j in 0..4 {
                        out[y + j] =
                            db * grid1[j] as f32 * if s & (1 << j) != 0 { -1.0 } else { 1.0 };
                        out[y + 4 + j] =
                            db * grid2[j] as f32 * if s & (1 << (j + 4)) != 0 { -1.0 } else { 1.0 };
                    }
                    y += 8;
                }
            }
        }
    }
    Ok(())
}
pub fn dequantize_iq4_xs_row(src: &[u8], dst: &mut [f32]) -> Result<()> {
    let cols = dst.len();
    let expected = DType::IQ4_XS.row_bytes(cols)?;
    if src.len() < expected {
        return Err(CoreError::ShapeMismatch(format!(
            "iq4_xs row needs {expected} bytes, got {}",
            src.len()
        )));
    }
    let blocks = cols / 256;
    for b in 0..blocks {
        let off = b * 136;
        let d = f16_bits_to_f32(u16::from_le_bytes([src[off], src[off + 1]]));
        let scales_h = u16::from_le_bytes([src[off + 2], src[off + 3]]);
        let scales_l = &src[off + 4..off + 8];
        let qs = &src[off + 8..off + 136];
        let out = &mut dst[b * 256..(b + 1) * 256];

        for ib in 0..8 {
            let ls = ((scales_l[ib / 2] >> (4 * (ib % 2))) & 0x0F) as i32
                | ((((scales_h >> (2 * ib)) & 3) as i32) << 4);
            let dl = d * ((ls - 32) as f32);
            let q_sub = &qs[ib * 16..(ib + 1) * 16];
            let y_sub = &mut out[ib * 32..(ib + 1) * 32];
            for j in 0..16 {
                y_sub[j] = dl * (IQ4_VALUES[(q_sub[j] & 0x0F) as usize] as f32);
                y_sub[j + 16] = dl * (IQ4_VALUES[(q_sub[j] >> 4) as usize] as f32);
            }
        }
    }
    Ok(())
}
pub fn dequantize_q3_k_row(src: &[u8], dst: &mut [f32]) -> Result<()> {
    let cols = dst.len();
    let expected = DType::Q3_K.row_bytes(cols)?;
    if src.len() < expected {
        return Err(CoreError::ShapeMismatch(format!(
            "q3_k row needs {expected} bytes, got {}",
            src.len()
        )));
    }
    const KMASK1: u32 = 0x0303_0303;
    const KMASK2: u32 = 0x0f0f_0f0f;
    let blocks = cols / 256;
    for b in 0..blocks {
        let off = b * 110;
        let hm = &src[off..off + 32];
        let mut q = &src[off + 32..off + 96];
        let sc_raw = &src[off + 96..off + 108];
        let d_all = f16_bits_to_f32(u16::from_le_bytes([src[off + 108], src[off + 109]]));

        let a0 = u32::from_le_bytes([sc_raw[0], sc_raw[1], sc_raw[2], sc_raw[3]]);
        let a1 = u32::from_le_bytes([sc_raw[4], sc_raw[5], sc_raw[6], sc_raw[7]]);
        let tmp = u32::from_le_bytes([sc_raw[8], sc_raw[9], sc_raw[10], sc_raw[11]]);
        let mut aux_bytes = [0u8; 16];
        aux_bytes[0..4].copy_from_slice(&((a0 & KMASK2) | ((tmp & KMASK1) << 4)).to_le_bytes());
        aux_bytes[4..8]
            .copy_from_slice(&((a1 & KMASK2) | (((tmp >> 2) & KMASK1) << 4)).to_le_bytes());
        aux_bytes[8..12]
            .copy_from_slice(&(((a0 >> 4) & KMASK2) | (((tmp >> 4) & KMASK1) << 4)).to_le_bytes());
        aux_bytes[12..16]
            .copy_from_slice(&(((a1 >> 4) & KMASK2) | (((tmp >> 6) & KMASK1) << 4)).to_le_bytes());

        let out = &mut dst[b * 256..(b + 1) * 256];
        let mut m = 1u8;
        let mut is = 0usize;
        let mut y_idx = 0usize;
        for _n in 0..2 {
            let mut shift = 0u32;
            for _j in 0..4 {
                let dl0 = d_all * ((aux_bytes[is] as i8) as i32 - 32) as f32;
                is += 1;
                for l in 0..16 {
                    let qv = ((q[l] >> shift) & 3) as i32 - if (hm[l] & m) != 0 { 0 } else { 4 };
                    out[y_idx + l] = dl0 * (qv as f32);
                }
                y_idx += 16;

                let dl1 = d_all * ((aux_bytes[is] as i8) as i32 - 32) as f32;
                is += 1;
                for l in 0..16 {
                    let qv = ((q[l + 16] >> shift) & 3) as i32
                        - if (hm[l + 16] & m) != 0 { 0 } else { 4 };
                    out[y_idx + l] = dl1 * (qv as f32);
                }
                y_idx += 16;

                shift += 2;
                m = m.wrapping_shl(1);
            }
            q = &q[32..];
        }
    }
    Ok(())
}
pub fn dequantize_q5_k_row(src: &[u8], dst: &mut [f32]) -> Result<()> {
    let cols = dst.len();
    let expected = DType::Q5_K.row_bytes(cols)?;
    if src.len() < expected {
        return Err(CoreError::ShapeMismatch(format!(
            "q5_k row needs {expected} bytes, got {}",
            src.len()
        )));
    }
    let blocks = cols / 256;
    for b in 0..blocks {
        let off = b * 176;
        let d = f16_bits_to_f32(u16::from_le_bytes([src[off], src[off + 1]]));
        let dmin = f16_bits_to_f32(u16::from_le_bytes([src[off + 2], src[off + 3]]));
        let mut scales = [0u8; 12];
        scales.copy_from_slice(&src[off + 4..off + 16]);
        let qh = &src[off + 16..off + 48];
        let qs = &src[off + 48..off + 176];
        let out = &mut dst[b * 256..(b + 1) * 256];

        let mut is = 0usize;
        let mut u1 = 1u8;
        let mut u2 = 2u8;
        let mut y_idx = 0usize;
        for chunk in 0..4 {
            let (sc1, m1) = get_scale_min_k4(is, &scales);
            let d1 = d * (sc1 as f32);
            let min1 = dmin * (m1 as f32);
            let (sc2, m2) = get_scale_min_k4(is + 1, &scales);
            let d2 = d * (sc2 as f32);
            let min2 = dmin * (m2 as f32);

            let ql = &qs[chunk * 32..(chunk + 1) * 32];
            for l in 0..32 {
                let hi = if (qh[l] & u1) != 0 { 16 } else { 0 };
                out[y_idx + l] = d1 * (((ql[l] & 0x0F) + hi) as f32) - min1;
            }
            for l in 0..32 {
                let hi = if (qh[l] & u2) != 0 { 16 } else { 0 };
                out[y_idx + 32 + l] = d2 * (((ql[l] >> 4) + hi) as f32) - min2;
            }
            y_idx += 64;
            is += 2;
            u1 <<= 2;
            u2 <<= 2;
        }
    }
    Ok(())
}
pub fn dequantize_nvfp4_row(src: &[u8], dst: &mut [f32]) -> Result<()> {
    let cols = dst.len();
    let expected = DType::NVFP4.row_bytes(cols)?;
    if src.len() < expected {
        return Err(CoreError::ShapeMismatch(format!(
            "nvfp4 row needs {expected} bytes, got {}",
            src.len()
        )));
    }
    let blocks = cols / 64;
    for b in 0..blocks {
        let off = b * 36;
        let d_bytes = &src[off..off + 4];
        let qs = &src[off + 4..off + 36];
        let out = &mut dst[b * 64..(b + 1) * 64];
        for s in 0..4 {
            let d = ue4m3_to_f32(d_bytes[s]);
            for j in 0..8 {
                let byte = qs[s * 8 + j];
                out[s * 16 + j] = KVALUES_FP4[(byte & 0x0F) as usize] * d;
                out[s * 16 + 8 + j] = KVALUES_FP4[(byte >> 4) as usize] * d;
            }
        }
    }
    Ok(())
}
pub fn dequantize_mxfp4_row(src: &[u8], dst: &mut [f32]) -> Result<()> {
    let cols = dst.len();
    let expected = DType::MXFP4.row_bytes(cols)?;
    if src.len() < expected {
        return Err(CoreError::ShapeMismatch(format!(
            "mxfp4 row needs {expected} bytes, got {}",
            src.len()
        )));
    }
    let blocks = cols / 32;
    for b in 0..blocks {
        let off = b * 17;
        let d = e8m0_to_f32_half(src[off]);
        let qs = &src[off + 1..off + 17];
        let out = &mut dst[b * 32..(b + 1) * 32];
        for j in 0..16 {
            let byte = qs[j];
            out[j] = KVALUES_FP4[(byte & 0x0F) as usize] * d;
            out[j + 16] = KVALUES_FP4[(byte >> 4) as usize] * d;
        }
    }
    Ok(())
}
/// Decode a single OCP FP8 E4M3FN byte to `f32` (matches `ggml_fp8_to_fp32`).
#[inline]
pub fn dequantize_f8_e4m3_byte(b: u8) -> f32 {
    static VALUES: [f32; 256] = {
        let mut values = [0.0; 256];
        let mut i = 0;
        while i < 256 {
            let sign = if i < 128 { 1.0 } else { -1.0 };
            let exp = (i >> 3) & 15;
            let man = (i & 7) as f32;
            values[i] = if i & 127 == 127 {
                f32::NAN
            } else if exp == 0 {
                sign * man / 512.0
            } else {
                // Change the exponent bias from 7 to 127.
                sign * (1.0 + man / 8.0) * f32::from_bits((exp as u32 + 120) << 23)
            };
            i += 1;
        }
        values
    };
    VALUES[b as usize]
}
#[test]
fn fp8_table_matches_all_e4m3fn_encodings() {
    for b in 0..=u8::MAX {
        let sign = if b < 128 { 1.0 } else { -1.0 };
        let exp = (b >> 3) & 15;
        let man = (b & 7) as f32;
        let actual = dequantize_f8_e4m3_byte(b);
        if b & 127 == 127 {
            assert!(actual.is_nan());
            continue;
        }
        let expected = if exp == 0 {
            sign * man / 512.0
        } else {
            sign * (1.0 + man / 8.0) * 2.0f32.powi(exp as i32 - 7)
        };
        assert_eq!(actual.to_bits(), expected.to_bits(), "byte {b:#04x}");
    }
}
/// Dequantize a row of OCP FP8 E4M3FN bytes into `dst`.
pub fn dequantize_f8_e4m3_row(src: &[u8], dst: &mut [f32]) -> Result<()> {
    let cols = dst.len();
    if src.len() < cols {
        return Err(CoreError::ShapeMismatch(format!(
            "f8_e4m3 row needs {cols} bytes, got {}",
            src.len()
        )));
    }
    for (out, &b) in dst.iter_mut().zip(src[..cols].iter()) {
        *out = dequantize_f8_e4m3_byte(b);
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
        DType::IQ3_XXS | DType::IQ4_NL => dequantize_iq_row(dtype, src, dst),
        DType::IQ3_S => dequantize_iq3_s_row(src, dst),
        DType::IQ4_XS => dequantize_iq4_xs_row(src, dst),
        DType::Q5_0 => dequantize_q5_0_row(src, dst),
        DType::Q5_1 => dequantize_q5_1_row(src, dst),
        DType::Q8_0 => dequantize_q8_0_row(src, dst),
        DType::Q2_K => dequantize_q2_k_row(src, dst),
        DType::Q3_K => dequantize_q3_k_row(src, dst),
        DType::Q4_K => dequantize_q4_k_row(src, dst),
        DType::Q5_K => dequantize_q5_k_row(src, dst),
        DType::Q6_K => dequantize_q6_k_row(src, dst),
        DType::NVFP4 => dequantize_nvfp4_row(src, dst),
        DType::MXFP4 => dequantize_mxfp4_row(src, dst),
        DType::F8_E4M3 => dequantize_f8_e4m3_row(src, dst),
        other => Err(CoreError::UnsupportedDType(format!(
            "dequantize_row does not support packed UMA dtype {other:?}; use Repacked* dequantizers"
        ))),
    }
}
