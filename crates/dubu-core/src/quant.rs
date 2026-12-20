use bytemuck::{Pod, Zeroable};
use half::{bf16, f16};

use crate::dtype::{CoreError, DType, Result};

// GGML IQ3_XXS and IQ4_NL codebooks from ggml/src/ggml-common.h.
// MIT License
//
// Copyright (c) 2023-2026 The ggml authors
//
// Permission is hereby granted, free of charge, to any person obtaining a copy
// of this software and associated documentation files (the "Software"), to deal
// in the Software without restriction, including without limitation the rights
// to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
// copies of the Software, and to permit persons to whom the Software is
// furnished to do so, subject to the following conditions:
//
// The above copyright notice and this permission notice shall be included in all
// copies or substantial portions of the Software.
//
// THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
// IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
// FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
// AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
// LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
// OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
// SOFTWARE.
#[rustfmt::skip]
pub const IQ3_GRID: [u32; 256] = [
    0x04040404, 0x04040414, 0x04040424, 0x04040c0c, 0x04040c1c, 0x04040c3e, 0x04041404, 0x04041414,
    0x04041c0c, 0x04042414, 0x04043e1c, 0x04043e2c, 0x040c040c, 0x040c041c, 0x040c0c04, 0x040c0c14,
    0x040c140c, 0x040c142c, 0x040c1c04, 0x040c1c14, 0x040c240c, 0x040c2c24, 0x040c3e04, 0x04140404,
    0x04140414, 0x04140424, 0x04140c0c, 0x04141404, 0x04141414, 0x04141c0c, 0x04141c1c, 0x04141c3e,
    0x04142c0c, 0x04142c3e, 0x04143e2c, 0x041c040c, 0x041c043e, 0x041c0c04, 0x041c0c14, 0x041c142c,
    0x041c3e04, 0x04240c1c, 0x04241c3e, 0x04242424, 0x04242c3e, 0x04243e1c, 0x04243e2c, 0x042c040c,
    0x042c043e, 0x042c1c14, 0x042c2c14, 0x04341c2c, 0x04343424, 0x043e0c04, 0x043e0c24, 0x043e0c34,
    0x043e241c, 0x043e340c, 0x0c04040c, 0x0c04041c, 0x0c040c04, 0x0c040c14, 0x0c04140c, 0x0c04141c,
    0x0c041c04, 0x0c041c14, 0x0c041c24, 0x0c04243e, 0x0c042c04, 0x0c0c0404, 0x0c0c0414, 0x0c0c0c0c,
    0x0c0c1404, 0x0c0c1414, 0x0c14040c, 0x0c14041c, 0x0c140c04, 0x0c140c14, 0x0c14140c, 0x0c141c04,
    0x0c143e14, 0x0c1c0404, 0x0c1c0414, 0x0c1c1404, 0x0c1c1c0c, 0x0c1c2434, 0x0c1c3434, 0x0c24040c,
    0x0c24042c, 0x0c242c04, 0x0c2c1404, 0x0c2c1424, 0x0c2c2434, 0x0c2c3e0c, 0x0c34042c, 0x0c3e1414,
    0x0c3e2404, 0x14040404, 0x14040414, 0x14040c0c, 0x14040c1c, 0x14041404, 0x14041414, 0x14041434,
    0x14041c0c, 0x14042414, 0x140c040c, 0x140c041c, 0x140c042c, 0x140c0c04, 0x140c0c14, 0x140c140c,
    0x140c1c04, 0x140c341c, 0x140c343e, 0x140c3e04, 0x14140404, 0x14140414, 0x14140c0c, 0x14140c3e,
    0x14141404, 0x14141414, 0x14141c3e, 0x14142404, 0x14142c2c, 0x141c040c, 0x141c0c04, 0x141c0c24,
    0x141c3e04, 0x141c3e24, 0x14241c2c, 0x14242c1c, 0x142c041c, 0x142c143e, 0x142c240c, 0x142c3e24,
    0x143e040c, 0x143e041c, 0x143e0c34, 0x143e242c, 0x1c04040c, 0x1c040c04, 0x1c040c14, 0x1c04140c,
    0x1c04141c, 0x1c042c04, 0x1c04342c, 0x1c043e14, 0x1c0c0404, 0x1c0c0414, 0x1c0c1404, 0x1c0c1c0c,
    0x1c0c2424, 0x1c0c2434, 0x1c14040c, 0x1c14041c, 0x1c140c04, 0x1c14142c, 0x1c142c14, 0x1c143e14,
    0x1c1c0c0c, 0x1c1c1c1c, 0x1c241c04, 0x1c24243e, 0x1c243e14, 0x1c2c0404, 0x1c2c0434, 0x1c2c1414,
    0x1c2c2c2c, 0x1c340c24, 0x1c341c34, 0x1c34341c, 0x1c3e1c1c, 0x1c3e3404, 0x24040424, 0x24040c3e,
    0x24041c2c, 0x24041c3e, 0x24042c1c, 0x24042c3e, 0x240c3e24, 0x24141404, 0x24141c3e, 0x24142404,
    0x24143404, 0x24143434, 0x241c043e, 0x241c242c, 0x24240424, 0x24242c0c, 0x24243424, 0x242c142c,
    0x242c241c, 0x242c3e04, 0x243e042c, 0x243e0c04, 0x243e0c14, 0x243e1c04, 0x2c040c14, 0x2c04240c,
    0x2c043e04, 0x2c0c0404, 0x2c0c0434, 0x2c0c1434, 0x2c0c2c2c, 0x2c140c24, 0x2c141c14, 0x2c143e14,
    0x2c1c0414, 0x2c1c2c1c, 0x2c240c04, 0x2c24141c, 0x2c24143e, 0x2c243e14, 0x2c2c0414, 0x2c2c1c0c,
    0x2c342c04, 0x2c3e1424, 0x2c3e2414, 0x34041424, 0x34042424, 0x34042434, 0x34043424, 0x340c140c,
    0x340c340c, 0x34140c3e, 0x34143424, 0x341c1c04, 0x341c1c34, 0x34242424, 0x342c042c, 0x342c2c14,
    0x34341c1c, 0x343e041c, 0x343e140c, 0x3e04041c, 0x3e04042c, 0x3e04043e, 0x3e040c04, 0x3e041c14,
    0x3e042c14, 0x3e0c1434, 0x3e0c2404, 0x3e140c14, 0x3e14242c, 0x3e142c14, 0x3e1c0404, 0x3e1c0c2c,
    0x3e1c1c1c, 0x3e1c3404, 0x3e24140c, 0x3e24240c, 0x3e2c0404, 0x3e2c0414, 0x3e2c1424, 0x3e341c04,
];
pub const IQ4_VALUES: [i8; 16] = [
    -127, -104, -83, -65, -49, -35, -22, -10, 1, 13, 25, 38, 53, 69, 89, 113,
];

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
        for (group, values) in out.as_chunks_mut::<32>().0.iter_mut().enumerate() {
            let start = 66 + 4 * group;
            let meta = u32::from_le_bytes(block[start..start + 4].try_into().unwrap());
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

/// GGML `Q4_0` block (32 elements, 18 bytes).
#[repr(C, packed)]
#[derive(Clone, Copy, Pod, Zeroable)]
pub struct BlockQ4_0 {
    pub d: u16,
    pub qs: [u8; 16],
}

/// GGML `Q5_0` block (32 elements, 22 bytes).
#[repr(C, packed)]
#[derive(Clone, Copy, Pod, Zeroable)]
pub struct BlockQ5_0 {
    pub d: u16,
    pub qh: [u8; 4],
    pub qs: [u8; 16],
}

/// GGML `Q5_1` block (32 elements, 24 bytes).
#[repr(C, packed)]
#[derive(Clone, Copy, Pod, Zeroable)]
pub struct BlockQ5_1 {
    pub d: u16,
    pub m: u16,
    pub qh: [u8; 4],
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

/// GGML `Q3_K` super-block (256 elements, 110 bytes).
#[repr(C, packed)]
#[derive(Clone, Copy, Pod, Zeroable)]
pub struct BlockQ3K {
    pub hmask: [u8; 32],
    pub qs: [u8; 64],
    pub scales: [u8; 12],
    pub d: u16,
}

/// GGML `Q5_K` super-block (256 elements, 176 bytes).
#[repr(C, packed)]
#[derive(Clone, Copy, Pod, Zeroable)]
pub struct BlockQ5K {
    pub d: u16,
    pub dmin: u16,
    pub scales: [u8; 12],
    pub qh: [u8; 32],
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

/// GGML `NVFP4` block (64 elements, 36 bytes: 4 x UE4M3 sub-block scales + 32B nibbles).
#[repr(C, packed)]
#[derive(Clone, Copy, Pod, Zeroable)]
pub struct BlockNvfp4 {
    pub d: [u8; 4],
    pub qs: [u8; 32],
}

/// GGML `MXFP4` block (32 elements, 17 bytes: 1B E8M0 scale + 16B nibbles).
#[repr(C, packed)]
#[derive(Clone, Copy, Pod, Zeroable)]
pub struct BlockMxfp4 {
    pub e: u8,
    pub qs: [u8; 16],
}

const _: () = assert!(size_of::<BlockQ4_0>() == 18);
const _: () = assert!(size_of::<BlockQ5_0>() == 22);
const _: () = assert!(size_of::<BlockQ5_1>() == 24);
const _: () = assert!(size_of::<BlockQ8_0>() == 34);
const _: () = assert!(size_of::<BlockQ3K>() == 110);
const _: () = assert!(size_of::<BlockQ4K>() == 144);
const _: () = assert!(size_of::<BlockQ5K>() == 176);
const _: () = assert!(size_of::<BlockQ6K>() == 210);
const _: () = assert!(size_of::<BlockNvfp4>() == 36);
const _: () = assert!(size_of::<BlockMxfp4>() == 17);

/// Scaled E2M1 FP4 lookup table matching GGML `kvalues_mxfp4` (2x standard E2M1).
pub const KVALUES_FP4: [f32; 16] = [
    0.0, 1.0, 2.0, 3.0, 4.0, 6.0, 8.0, 12.0, 0.0, -1.0, -2.0, -3.0, -4.0, -6.0, -8.0, -12.0,
];

/// Decode GGML UE4M3 scale byte (returned value * 0.5 to match [`KVALUES_FP4`]).
#[inline]
pub fn ue4m3_to_f32(x: u8) -> f32 {
    if x == 0 || x == 0x7F {
        return 0.0;
    }
    let exp = ((x >> 3) & 0xF) as i32;
    let man = (x & 0x7) as f32;
    let raw = if exp == 0 {
        man * (-9.0f32).exp2()
    } else {
        (1.0 + man * 0.125) * ((exp - 7) as f32).exp2()
    };
    raw * 0.5
}

/// Decode OCP E8M0 scale byte multiplied by 0.5 (`GGML_E8M0_TO_FP32_HALF`).
#[inline]
pub fn e8m0_to_f32_half(e: u8) -> f32 {
    if e == 0 {
        f32::from_bits(0x0020_0000) // 2^-128
    } else {
        f32::from_bits((e as u32) << 23) * 0.5
    }
}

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
        DType::Q5_0 => dequantize_q5_0_row(src, dst),
        DType::Q5_1 => dequantize_q5_1_row(src, dst),
        DType::Q8_0 => dequantize_q8_0_row(src, dst),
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
