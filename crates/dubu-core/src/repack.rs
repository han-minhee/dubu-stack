use std::fs::File;
use std::io::{BufWriter, Write};
use std::path::Path;

use memmap2::Mmap;
use rayon::prelude::*;
use serde::{Deserialize, Serialize};

use crate::dtype::{CoreError, DType, Result, align_up};
use crate::quant::{f16_bits_to_f32, f32_to_f16_bits, get_scale_min_k4};

const CACHE_MAGIC: &[u8; 4] = b"DBUC";
const CACHE_VERSION: u32 = 1;

/// UMA-aligned Structure-of-Arrays (SoA) repacked `Q4_K` weight matrix.
///
/// Instead of GGML's unaligned 144-byte interleaved super-blocks (`BlockQ4K`),
/// we split weights into two 16-byte-aligned `u32` arrays:
/// - `qs`: 32 `u32` words per 256-element super-block (128 bytes: exact 128-bit coalesced load stride).
/// - `scales_mins`: 8 `u32` words per 256-element super-block, each packing
///   `(d * sc_j as f16, dmin * m_j as f16)` for sub-block `j in 0..8`.
///
/// This removes all 6-bit scale unpacking bit-twiddling and `d`/`dmin` multiplications
/// from the GPU inner loop while aligning every super-block to power-of-two boundaries.
#[derive(Debug, Clone)]
pub struct RepackedQ4K {
    pub rows: usize,
    pub cols: usize,
    pub qs: Vec<u32>,
    pub scales_mins: Vec<u32>,
}

/// UMA-aligned SoA repacked `Q4_0` weight matrix.
/// Eliminates the unaligned 18-byte GGML stride by splitting into:
/// - `qs`: 4 `u32` words per 32-element block (16 bytes, 128-bit coalesced).
/// - `scales`: `f16` scales packed 2 per `u32` across each row.
#[derive(Debug, Clone)]
pub struct RepackedQ4_0 {
    pub rows: usize,
    pub cols: usize,
    pub qs: Vec<u32>,
    pub scales: Vec<u32>,
    pub scales_per_row_u32: usize,
}

/// UMA-aligned SoA repacked `Q8_0` weight matrix.
/// Eliminates the unaligned 34-byte GGML stride by splitting into:
/// - `qs`: 8 `u32` words per 32-element block (32 bytes, 2x 128-bit coalesced).
/// - `scales`: `f16` scales packed 2 per `u32` across each row.
#[derive(Debug, Clone)]
pub struct RepackedQ8_0 {
    pub rows: usize,
    pub cols: usize,
    pub qs: Vec<u32>,
    pub scales: Vec<u32>,
    pub scales_per_row_u32: usize,
}

/// Repack a GGML `Q4_K` matrix `[rows, cols]` (144 bytes per 256 weights) into UMA SoA layout in parallel.
pub fn repack_q4_k(raw: &[u8], rows: usize, cols: usize) -> Result<RepackedQ4K> {
    let row_bytes = DType::Q4_K.row_bytes(cols)?;
    let expected = rows * row_bytes;
    if raw.len() < expected {
        return Err(CoreError::ShapeMismatch(format!(
            "q4_k buffer needs {expected} bytes for [{rows}, {cols}], got {}",
            raw.len()
        )));
    }
    let blocks_per_row = cols / 256;
    let total_blocks = rows * blocks_per_row;
    let mut qs = vec![0u32; total_blocks * 32];
    let mut scales_mins = vec![0u32; total_blocks * 8];

    qs.par_chunks_mut(blocks_per_row * 32)
        .zip(scales_mins.par_chunks_mut(blocks_per_row * 8))
        .zip(raw[..expected].par_chunks_exact(row_bytes))
        .for_each(|((row_qs, row_sm), row_raw)| {
            for b in 0..blocks_per_row {
                let off = b * 144;
                let d = f16_bits_to_f32(u16::from_le_bytes([row_raw[off], row_raw[off + 1]]));
                let dmin =
                    f16_bits_to_f32(u16::from_le_bytes([row_raw[off + 2], row_raw[off + 3]]));
                let mut sc_bytes = [0u8; 12];
                sc_bytes.copy_from_slice(&row_raw[off + 4..off + 16]);
                let raw_qs = &row_raw[off + 16..off + 144];

                let sm_dst = &mut row_sm[b * 8..(b + 1) * 8];
                for (j, slot) in sm_dst.iter_mut().enumerate() {
                    let (sc, m) = get_scale_min_k4(j, &sc_bytes);
                    let eff_scale = f32_to_f16_bits(d * (sc as f32)) as u32;
                    let eff_min = f32_to_f16_bits(dmin * (m as f32)) as u32;
                    *slot = eff_scale | (eff_min << 16);
                }

                let qs_dst = &mut row_qs[b * 32..(b + 1) * 32];
                for (w, chunk) in raw_qs.as_chunks::<4>().0.iter().enumerate() {
                    qs_dst[w] = u32::from_le_bytes(*chunk);
                }
            }
        });

    Ok(RepackedQ4K {
        rows,
        cols,
        qs,
        scales_mins,
    })
}

/// CPU reference dequantization of `RepackedQ4K` for parity testing.
pub fn dequantize_repacked_q4_k_row(
    repacked: &RepackedQ4K,
    row: usize,
    dst: &mut [f32],
) -> Result<()> {
    if row >= repacked.rows || dst.len() != repacked.cols {
        return Err(CoreError::ShapeMismatch(
            "repacked q4_k row/col mismatch".into(),
        ));
    }
    let blocks_per_row = repacked.cols / 256;
    let qs_row = &repacked.qs[row * blocks_per_row * 32..(row + 1) * blocks_per_row * 32];
    let sm_row = &repacked.scales_mins[row * blocks_per_row * 8..(row + 1) * blocks_per_row * 8];

    for b in 0..blocks_per_row {
        let qs = &qs_row[b * 32..(b + 1) * 32];
        let sm = &sm_row[b * 8..(b + 1) * 8];
        let out = &mut dst[b * 256..(b + 1) * 256];

        for chunk in 0..4 {
            let sm0 = sm[chunk * 2];
            let sm1 = sm[chunk * 2 + 1];
            let d1 = f16_bits_to_f32((sm0 & 0xFFFF) as u16);
            let min1 = f16_bits_to_f32((sm0 >> 16) as u16);
            let d2 = f16_bits_to_f32((sm1 & 0xFFFF) as u16);
            let min2 = f16_bits_to_f32((sm1 >> 16) as u16);

            let base_out = chunk * 64;
            let base_w = chunk * 8;
            for w in 0..8 {
                let word = qs[base_w + w];
                for byte_i in 0..4 {
                    let byte = ((word >> (byte_i * 8)) & 0xFF) as u8;
                    let idx = w * 4 + byte_i;
                    out[base_out + idx] = d1 * ((byte & 0x0F) as f32) - min1;
                    out[base_out + 32 + idx] = d2 * ((byte >> 4) as f32) - min2;
                }
            }
        }
    }
    Ok(())
}

/// UMA-aligned Structure-of-Arrays (SoA) repacked `Q6_K` weight matrix (linear 256-element order).
///
/// Splits GGML's 210-byte `Q6_K` super-blocks into 16-byte-aligned `u32` arrays:
/// - `ql`: 32 `u32` words per 256-element super-block (8 low-4-bit nibbles packed linearly per `u32`).
/// - `qh`: 16 `u32` words per 256-element super-block (16 high-2-bit pairs packed linearly per `u32`, 1 word per 16-elem sub-block).
/// - `scales`: 8 `u32` words per 256-element super-block, packing 16 pre-multiplied `f16(d * sc[s])` scales (2 per `u32`).
#[derive(Debug, Clone)]
pub struct RepackedQ6K {
    pub rows: usize,
    pub cols: usize,
    pub ql: Vec<u32>,
    pub qh: Vec<u32>,
    pub scales: Vec<u32>,
}

/// UMA-aligned Structure-of-Arrays (SoA) repacked `Q5_K` weight matrix (linear 256-element order).
///
/// Splits GGML's 176-byte `Q5_K` super-blocks into 16-byte-aligned `u32` arrays:
/// - `qs`: 32 `u32` words per 256-element super-block (8 low-4-bit nibbles packed linearly per `u32`).
/// - `qh`: 8 `u32` words per 256-element super-block (32 high bits per `u32`, 1 word per 32-elem sub-block).
/// - `scales_mins`: 8 `u32` words per 256-element super-block packing `(f16(d * sc_j), f16(dmin * m_j))`.
#[derive(Debug, Clone)]
pub struct RepackedQ5K {
    pub rows: usize,
    pub cols: usize,
    pub qs: Vec<u32>,
    pub qh: Vec<u32>,
    pub scales_mins: Vec<u32>,
}

/// Repack GGML `Q6_K` matrix `[rows, cols]` (210 bytes per 256 weights) into linear UMA SoA layout.
pub fn repack_q6_k(raw: &[u8], rows: usize, cols: usize) -> Result<RepackedQ6K> {
    let row_bytes = DType::Q6_K.row_bytes(cols)?;
    let expected = rows * row_bytes;
    if raw.len() < expected {
        return Err(CoreError::ShapeMismatch(format!(
            "q6_k buffer needs {expected} bytes for [{rows}, {cols}], got {}",
            raw.len()
        )));
    }
    let blocks_per_row = cols / 256;
    let total_blocks = rows * blocks_per_row;
    let mut ql = vec![0u32; total_blocks * 32];
    let mut qh = vec![0u32; total_blocks * 16];
    let mut scales = vec![0u32; total_blocks * 8];

    ql.par_chunks_mut(blocks_per_row * 32)
        .zip(qh.par_chunks_mut(blocks_per_row * 16))
        .zip(scales.par_chunks_mut(blocks_per_row * 8))
        .zip(raw[..expected].par_chunks_exact(row_bytes))
        .for_each(|(((row_ql, row_qh), row_sc), row_raw)| {
            for b in 0..blocks_per_row {
                let off = b * 210;
                let src_ql = &row_raw[off..off + 128];
                let src_qh = &row_raw[off + 128..off + 192];
                let src_sc = &row_raw[off + 192..off + 208];
                let d =
                    f16_bits_to_f32(u16::from_le_bytes([row_raw[off + 208], row_raw[off + 209]]));

                let sc_dst = &mut row_sc[b * 8..(b + 1) * 8];
                for (w, slot) in sc_dst.iter_mut().enumerate() {
                    let s0 = f32_to_f16_bits(d * ((src_sc[2 * w] as i8) as f32)) as u32;
                    let s1 = f32_to_f16_bits(d * ((src_sc[2 * w + 1] as i8) as f32)) as u32;
                    *slot = s0 | (s1 << 16);
                }

                let mut lo4 = [0u8; 256];
                let mut hi2 = [0u8; 256];
                for n_half in 0..2 {
                    let ql_h = &src_ql[n_half * 64..];
                    let qh_h = &src_qh[n_half * 32..];
                    let y_base = n_half * 128;
                    for l in 0..32 {
                        let e0 = y_base + l;
                        let e1 = e0 + 32;
                        let e2 = e0 + 64;
                        let e3 = e0 + 96;
                        lo4[e0] = ql_h[l] & 0x0F;
                        hi2[e0] = qh_h[l] & 3;
                        lo4[e1] = ql_h[l + 32] & 0x0F;
                        hi2[e1] = (qh_h[l] >> 2) & 3;
                        lo4[e2] = ql_h[l] >> 4;
                        hi2[e2] = (qh_h[l] >> 4) & 3;
                        lo4[e3] = ql_h[l + 32] >> 4;
                        hi2[e3] = (qh_h[l] >> 6) & 3;
                    }
                }

                let ql_dst = &mut row_ql[b * 32..(b + 1) * 32];
                for (w, slot) in ql_dst.iter_mut().enumerate() {
                    let base = w * 8;
                    let mut word = 0u32;
                    for i in 0..8 {
                        word |= (lo4[base + i] as u32) << (i * 4);
                    }
                    *slot = word;
                }

                let qh_dst = &mut row_qh[b * 16..(b + 1) * 16];
                for (w, slot) in qh_dst.iter_mut().enumerate() {
                    let base = w * 16;
                    let mut word = 0u32;
                    for i in 0..16 {
                        word |= (hi2[base + i] as u32) << (i * 2);
                    }
                    *slot = word;
                }
            }
        });

    Ok(RepackedQ6K {
        rows,
        cols,
        ql,
        qh,
        scales,
    })
}

/// CPU reference dequantization of `RepackedQ6K` for parity testing.
pub fn dequantize_repacked_q6_k_row(
    repacked: &RepackedQ6K,
    row: usize,
    dst: &mut [f32],
) -> Result<()> {
    if row >= repacked.rows || dst.len() != repacked.cols {
        return Err(CoreError::ShapeMismatch(
            "repacked q6_k row/col mismatch".into(),
        ));
    }
    let blocks_per_row = repacked.cols / 256;
    let ql_row = &repacked.ql[row * blocks_per_row * 32..(row + 1) * blocks_per_row * 32];
    let qh_row = &repacked.qh[row * blocks_per_row * 16..(row + 1) * blocks_per_row * 16];
    let sc_row = &repacked.scales[row * blocks_per_row * 8..(row + 1) * blocks_per_row * 8];

    for b in 0..blocks_per_row {
        let ql = &ql_row[b * 32..(b + 1) * 32];
        let qh = &qh_row[b * 16..(b + 1) * 16];
        let sc = &sc_row[b * 8..(b + 1) * 8];
        let out = &mut dst[b * 256..(b + 1) * 256];
        for s in 0..16 {
            let sc_word = sc[s / 2];
            let d = f16_bits_to_f32(if s % 2 == 0 {
                (sc_word & 0xFFFF) as u16
            } else {
                (sc_word >> 16) as u16
            });
            let qh_word = qh[s];
            for e in 0..16 {
                let g = s * 16 + e;
                let lo = (ql[g / 8] >> ((g % 8) * 4)) & 0x0F;
                let hi = (qh_word >> (e * 2)) & 3;
                let q = (lo | (hi << 4)) as i32 - 32;
                out[g] = d * (q as f32);
            }
        }
    }
    Ok(())
}

/// Repack GGML `Q5_K` matrix `[rows, cols]` (176 bytes per 256 weights) into linear UMA SoA layout.
pub fn repack_q5_k(raw: &[u8], rows: usize, cols: usize) -> Result<RepackedQ5K> {
    let row_bytes = DType::Q5_K.row_bytes(cols)?;
    let expected = rows * row_bytes;
    if raw.len() < expected {
        return Err(CoreError::ShapeMismatch(format!(
            "q5_k buffer needs {expected} bytes for [{rows}, {cols}], got {}",
            raw.len()
        )));
    }
    let blocks_per_row = cols / 256;
    let total_blocks = rows * blocks_per_row;
    let mut qs = vec![0u32; total_blocks * 32];
    let mut qh = vec![0u32; total_blocks * 8];
    let mut scales_mins = vec![0u32; total_blocks * 8];

    qs.par_chunks_mut(blocks_per_row * 32)
        .zip(qh.par_chunks_mut(blocks_per_row * 8))
        .zip(scales_mins.par_chunks_mut(blocks_per_row * 8))
        .zip(raw[..expected].par_chunks_exact(row_bytes))
        .for_each(|(((row_qs, row_qh), row_sm), row_raw)| {
            for b in 0..blocks_per_row {
                let off = b * 176;
                let d = f16_bits_to_f32(u16::from_le_bytes([row_raw[off], row_raw[off + 1]]));
                let dmin =
                    f16_bits_to_f32(u16::from_le_bytes([row_raw[off + 2], row_raw[off + 3]]));
                let mut sc_bytes = [0u8; 12];
                sc_bytes.copy_from_slice(&row_raw[off + 4..off + 16]);
                let raw_qh = &row_raw[off + 16..off + 48];
                let raw_qs = &row_raw[off + 48..off + 176];

                let sm_dst = &mut row_sm[b * 8..(b + 1) * 8];
                for (j, slot) in sm_dst.iter_mut().enumerate() {
                    let (sc, m) = get_scale_min_k4(j, &sc_bytes);
                    let eff_scale = f32_to_f16_bits(d * (sc as f32)) as u32;
                    let eff_min = f32_to_f16_bits(dmin * (m as f32)) as u32;
                    *slot = eff_scale | (eff_min << 16);
                }

                let qs_dst = &mut row_qs[b * 32..(b + 1) * 32];
                let qh_dst = &mut row_qh[b * 8..(b + 1) * 8];
                for chunk in 0..4 {
                    let ql = &raw_qs[chunk * 32..(chunk + 1) * 32];
                    let u1 = 1u8 << (chunk * 2);
                    let u2 = 2u8 << (chunk * 2);
                    let mut hi_w0 = 0u32;
                    let mut hi_w1 = 0u32;
                    for w in 0..4 {
                        let mut lo_w0 = 0u32;
                        let mut lo_w1 = 0u32;
                        for i in 0..8 {
                            let l = w * 8 + i;
                            lo_w0 |= ((ql[l] & 0x0F) as u32) << (i * 4);
                            lo_w1 |= ((ql[l] >> 4) as u32) << (i * 4);
                            if (raw_qh[l] & u1) != 0 {
                                hi_w0 |= 1u32 << l;
                            }
                            if (raw_qh[l] & u2) != 0 {
                                hi_w1 |= 1u32 << l;
                            }
                        }
                        qs_dst[chunk * 8 + w] = lo_w0;
                        qs_dst[chunk * 8 + 4 + w] = lo_w1;
                    }
                    qh_dst[chunk * 2] = hi_w0;
                    qh_dst[chunk * 2 + 1] = hi_w1;
                }
            }
        });

    Ok(RepackedQ5K {
        rows,
        cols,
        qs,
        qh,
        scales_mins,
    })
}

/// CPU reference dequantization of `RepackedQ5K` for parity testing.
pub fn dequantize_repacked_q5_k_row(
    repacked: &RepackedQ5K,
    row: usize,
    dst: &mut [f32],
) -> Result<()> {
    if row >= repacked.rows || dst.len() != repacked.cols {
        return Err(CoreError::ShapeMismatch(
            "repacked q5_k row/col mismatch".into(),
        ));
    }
    let blocks_per_row = repacked.cols / 256;
    let qs_row = &repacked.qs[row * blocks_per_row * 32..(row + 1) * blocks_per_row * 32];
    let qh_row = &repacked.qh[row * blocks_per_row * 8..(row + 1) * blocks_per_row * 8];
    let sm_row = &repacked.scales_mins[row * blocks_per_row * 8..(row + 1) * blocks_per_row * 8];

    for b in 0..blocks_per_row {
        let qs = &qs_row[b * 32..(b + 1) * 32];
        let qh = &qh_row[b * 8..(b + 1) * 8];
        let sm = &sm_row[b * 8..(b + 1) * 8];
        let out = &mut dst[b * 256..(b + 1) * 256];
        for j in 0..8 {
            let sm_w = sm[j];
            let d = f16_bits_to_f32((sm_w & 0xFFFF) as u16);
            let min = f16_bits_to_f32((sm_w >> 16) as u16);
            let qh_w = qh[j];
            for l in 0..32 {
                let lo = (qs[j * 4 + l / 8] >> ((l % 8) * 4)) & 0x0F;
                let hi = ((qh_w >> l) & 1) << 4;
                out[j * 32 + l] = d * ((lo | hi) as f32) - min;
            }
        }
    }
    Ok(())
}

/// Repack GGML `Q4_0` matrix `[rows, cols]` into UMA SoA layout.
pub fn repack_q4_0(raw: &[u8], rows: usize, cols: usize) -> Result<RepackedQ4_0> {
    let row_bytes = DType::Q4_0.row_bytes(cols)?;
    let expected = rows * row_bytes;
    if raw.len() < expected {
        return Err(CoreError::ShapeMismatch(format!(
            "q4_0 buffer needs {expected} bytes, got {}",
            raw.len()
        )));
    }
    let blocks_per_row = cols / 32;
    let scales_per_row_u32 = blocks_per_row.div_ceil(2);
    let mut qs = vec![0u32; rows * blocks_per_row * 4];
    let mut scales = vec![0u32; rows * scales_per_row_u32];

    qs.par_chunks_mut(blocks_per_row * 4)
        .zip(scales.par_chunks_mut(scales_per_row_u32))
        .zip(raw[..expected].par_chunks_exact(row_bytes))
        .for_each(|((row_qs, row_scales), row_raw)| {
            for b in 0..blocks_per_row {
                let off = b * 18;
                let d_bits = u16::from_le_bytes([row_raw[off], row_raw[off + 1]]) as u32;
                let word_idx = b / 2;
                if b % 2 == 0 {
                    row_scales[word_idx] = d_bits;
                } else {
                    row_scales[word_idx] |= d_bits << 16;
                }
                let q_raw = &row_raw[off + 2..off + 18];
                let q_dst = &mut row_qs[b * 4..(b + 1) * 4];
                for (w, c) in q_raw.as_chunks::<4>().0.iter().enumerate() {
                    q_dst[w] = u32::from_le_bytes(*c);
                }
            }
        });

    Ok(RepackedQ4_0 {
        rows,
        cols,
        qs,
        scales,
        scales_per_row_u32,
    })
}

/// Repack GGML `Q8_0` matrix `[rows, cols]` into UMA SoA layout.
pub fn repack_q8_0(raw: &[u8], rows: usize, cols: usize) -> Result<RepackedQ8_0> {
    let row_bytes = DType::Q8_0.row_bytes(cols)?;
    let expected = rows * row_bytes;
    if raw.len() < expected {
        return Err(CoreError::ShapeMismatch(format!(
            "q8_0 buffer needs {expected} bytes, got {}",
            raw.len()
        )));
    }
    let blocks_per_row = cols / 32;
    let scales_per_row_u32 = blocks_per_row.div_ceil(2);
    let mut qs = vec![0u32; rows * blocks_per_row * 8];
    let mut scales = vec![0u32; rows * scales_per_row_u32];

    qs.par_chunks_mut(blocks_per_row * 8)
        .zip(scales.par_chunks_mut(scales_per_row_u32))
        .zip(raw[..expected].par_chunks_exact(row_bytes))
        .for_each(|((row_qs, row_scales), row_raw)| {
            for b in 0..blocks_per_row {
                let off = b * 34;
                let d_bits = u16::from_le_bytes([row_raw[off], row_raw[off + 1]]) as u32;
                let word_idx = b / 2;
                if b % 2 == 0 {
                    row_scales[word_idx] = d_bits;
                } else {
                    row_scales[word_idx] |= d_bits << 16;
                }
                let q_raw = &row_raw[off + 2..off + 34];
                let q_dst = &mut row_qs[b * 8..(b + 1) * 8];
                #[cfg(target_endian = "little")]
                // SAFETY: `q_raw` is 32 valid bytes and `q_dst` points to 8 `u32` words (32 bytes) non-overlapping.
                unsafe {
                    std::ptr::copy_nonoverlapping(
                        q_raw.as_ptr(),
                        q_dst.as_mut_ptr() as *mut u8,
                        32,
                    );
                }
                #[cfg(not(target_endian = "little"))]
                for (w, c) in q_raw.as_chunks::<4>().0.iter().enumerate() {
                    q_dst[w] = u32::from_le_bytes(*c);
                }
            }
        });

    Ok(RepackedQ8_0 {
        rows,
        cols,
        qs,
        scales,
        scales_per_row_u32,
    })
}

/// Zero-copy-ready byte buffers for UMA SoA `Q8_0` matrices, with optional power-of-two row padding.
#[derive(Debug, Clone)]
pub struct RepackedQ8_0Bytes {
    pub rows: usize,
    pub cols: usize,
    pub qs: Vec<u8>,
    pub scales: Vec<u8>,
    pub qs_row_stride_u32: usize,
    pub scales_per_row_u32: usize,
}

/// Return `(qs_row_stride_u32, scales_per_row_u32)` for `Q8_0` SoA layout.
/// When `pad_pow2` is true and `cols >= 4096 && cols.is_power_of_two()`, pads `qs` by `+256B`
/// (`+64 u32`) and `scales` by `+64B` (`+16 u32`) to avoid DRAM channel and L1/L2/MALL set conflicts.
pub fn q8_0_row_strides(cols: usize, pad_pow2: bool) -> (usize, usize) {
    let blocks_per_row = cols / 32;
    let base_qs_u32 = blocks_per_row * 8;
    let base_sc_u32 = blocks_per_row.div_ceil(2);
    if pad_pow2 && cols >= 4096 && cols.is_power_of_two() {
        (base_qs_u32 + 64, base_sc_u32 + 16)
    } else {
        (base_qs_u32, base_sc_u32)
    }
}

/// Return `(qs_total_bytes, scales_total_bytes)` for `Q8_0` SoA byte repack of `total_rows` rows.
pub fn q8_0_repack_byte_sizes(total_rows: usize, cols: usize, pad_pow2: bool) -> (usize, usize) {
    let (qs_row_stride_u32, scales_per_row_u32) = q8_0_row_strides(cols, pad_pow2);
    (
        total_rows * qs_row_stride_u32 * 4,
        total_rows * scales_per_row_u32 * 4,
    )
}

/// Parallel-repack one or more vertically stacked GGML `Q8_0` slices `(&[u8], rows)` directly
/// into `qs_buf` and `sc_buf`, reusing existing capacity when large enough.
pub fn repack_q8_0_multi_into(
    parts: &[(&[u8], usize)],
    cols: usize,
    pad_pow2: bool,
    mut qs_buf: Vec<u8>,
    mut sc_buf: Vec<u8>,
) -> Result<RepackedQ8_0Bytes> {
    let row_bytes = DType::Q8_0.row_bytes(cols)?;
    let mut total_rows = 0usize;
    for &(raw, rows) in parts {
        let expected = rows * row_bytes;
        if raw.len() < expected {
            return Err(CoreError::ShapeMismatch(format!(
                "q8_0 buffer needs {expected} bytes, got {}",
                raw.len()
            )));
        }
        total_rows += rows;
    }

    let blocks_per_row = cols / 32;
    let (qs_row_stride_u32, scales_per_row_u32) = q8_0_row_strides(cols, pad_pow2);
    let qs_stride_bytes = qs_row_stride_u32 * 4;
    let sc_stride_bytes = scales_per_row_u32 * 4;
    let qs_used_bytes = blocks_per_row * 32;
    let sc_used_bytes = blocks_per_row * 2;

    let qs_total_bytes = total_rows * qs_stride_bytes;
    let sc_total_bytes = total_rows * sc_stride_bytes;
    qs_buf.clear();
    if qs_buf.capacity() < qs_total_bytes {
        qs_buf.reserve_exact(qs_total_bytes);
    }
    sc_buf.clear();
    if sc_buf.capacity() < sc_total_bytes {
        sc_buf.reserve_exact(sc_total_bytes);
    }

    {
        let mut qs_rest = &mut qs_buf.spare_capacity_mut()[..qs_total_bytes];
        let mut sc_rest = &mut sc_buf.spare_capacity_mut()[..sc_total_bytes];
        for &(raw, rows) in parts {
            if rows == 0 {
                continue;
            }
            let expected = rows * row_bytes;
            let (qs_part, qs_tail) = qs_rest.split_at_mut(rows * qs_stride_bytes);
            let (sc_part, sc_tail) = sc_rest.split_at_mut(rows * sc_stride_bytes);
            qs_rest = qs_tail;
            sc_rest = sc_tail;

            qs_part
                .par_chunks_exact_mut(qs_stride_bytes)
                .zip(sc_part.par_chunks_exact_mut(sc_stride_bytes))
                .zip(raw[..expected].par_chunks_exact(row_bytes))
                .for_each(|((row_qs, row_sc), row_raw)| {
                    for b in 0..blocks_per_row {
                        let off = b * 34;
                        #[cfg(target_endian = "little")]
                        // SAFETY: source and destination are valid, non-overlapping byte ranges inside each row.
                        unsafe {
                            std::ptr::copy_nonoverlapping(
                                row_raw.as_ptr().add(off),
                                row_sc.as_mut_ptr().add(b * 2) as *mut u8,
                                2,
                            );
                            std::ptr::copy_nonoverlapping(
                                row_raw.as_ptr().add(off + 2),
                                row_qs.as_mut_ptr().add(b * 32) as *mut u8,
                                32,
                            );
                        }
                        #[cfg(not(target_endian = "little"))]
                        {
                            let d_bits = u16::from_le_bytes([row_raw[off], row_raw[off + 1]]);
                            let d_bytes = d_bits.to_ne_bytes();
                            row_sc[b * 2].write(d_bytes[0]);
                            row_sc[b * 2 + 1].write(d_bytes[1]);
                            for i in 0..32 {
                                row_qs[b * 32 + i].write(row_raw[off + 2 + i]);
                            }
                        }
                    }
                    for slot in &mut row_qs[qs_used_bytes..] {
                        slot.write(0);
                    }
                    for slot in &mut row_sc[sc_used_bytes..] {
                        slot.write(0);
                    }
                });
        }
    }

    // SAFETY: every byte in `..qs_total_bytes` and `..sc_total_bytes` was initialized above.
    unsafe {
        qs_buf.set_len(qs_total_bytes);
        sc_buf.set_len(sc_total_bytes);
    }

    Ok(RepackedQ8_0Bytes {
        rows: total_rows,
        cols,
        qs: qs_buf,
        scales: sc_buf,
        qs_row_stride_u32,
        scales_per_row_u32,
    })
}

/// Parallel-repack one or more vertically stacked GGML `Q8_0` slices `(&[u8], rows)` directly
/// into uninitialized page-fault-free `Vec<u8>` buffers suitable for `Bytes::from_bytes_vec`.
pub fn repack_q8_0_multi_bytes(
    parts: &[(&[u8], usize)],
    cols: usize,
    pad_pow2: bool,
) -> Result<RepackedQ8_0Bytes> {
    repack_q8_0_multi_into(parts, cols, pad_pow2, Vec::new(), Vec::new())
}

/// Repack a single GGML `Q8_0` matrix `[rows, cols]` into zero-copy byte buffers.
pub fn repack_q8_0_bytes(
    raw: &[u8],
    rows: usize,
    cols: usize,
    pad_pow2: bool,
) -> Result<RepackedQ8_0Bytes> {
    repack_q8_0_multi_bytes(&[(raw, rows)], cols, pad_pow2)
}

/// Entry describing a pre-repacked UMA SoA tensor stored inside a `.dubu-cache` file.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct DubuCacheTensorEntry {
    pub name: String,
    pub dtype: DType,
    pub rows: usize,
    pub cols: usize,
    pub qs_offset: usize,
    pub qs_len_bytes: usize,
    pub scales_offset: usize,
    pub scales_len_bytes: usize,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct DubuCacheHeader {
    pub source_fingerprint: u64,
    pub tensors: Vec<DubuCacheTensorEntry>,
}

/// In-memory payload to write into `.dubu-cache`.
pub struct DubuCacheTensorData<'a> {
    pub name: String,
    pub dtype: DType,
    pub rows: usize,
    pub cols: usize,
    pub qs: &'a [u32],
    pub scales: &'a [u32],
}

/// Metadata describing a tensor to be written via [`DubuCacheStreamWriter`].
pub struct DubuCacheTensorSpec {
    pub name: String,
    pub dtype: DType,
    pub rows: usize,
    pub cols: usize,
    pub qs_len_bytes: usize,
    pub scales_len_bytes: usize,
}

/// Streaming `.dubu-cache` writer that writes the header upfront and appends each tensor
/// sequentially so callers do not have to hold all repacked tensors in RAM simultaneously.
pub struct DubuCacheStreamWriter {
    writer: BufWriter<File>,
    header: DubuCacheHeader,
    data_base: usize,
    cursor: usize,
    next_idx: usize,
}

impl DubuCacheStreamWriter {
    pub fn create(
        path: &Path,
        source_fingerprint: u64,
        specs: &[DubuCacheTensorSpec],
    ) -> Result<Self> {
        let mut entries = Vec::with_capacity(specs.len());
        let mut data_offset = 0usize;
        for s in specs {
            let qs_offset = align_up(data_offset, 64);
            let scales_offset = align_up(qs_offset + s.qs_len_bytes, 64);
            data_offset = scales_offset + s.scales_len_bytes;
            entries.push(DubuCacheTensorEntry {
                name: s.name.clone(),
                dtype: s.dtype,
                rows: s.rows,
                cols: s.cols,
                qs_offset,
                qs_len_bytes: s.qs_len_bytes,
                scales_offset,
                scales_len_bytes: s.scales_len_bytes,
            });
        }

        let header = DubuCacheHeader {
            source_fingerprint,
            tensors: entries,
        };
        let header_bytes = serde_json::to_vec(&header)
            .map_err(|e| CoreError::CacheError(format!("serialize header: {e}")))?;

        let file = File::create(path)
            .map_err(|e| CoreError::CacheError(format!("create {}: {e}", path.display())))?;
        let mut writer = BufWriter::new(file);
        writer
            .write_all(CACHE_MAGIC)
            .map_err(|e| CoreError::CacheError(e.to_string()))?;
        writer
            .write_all(&CACHE_VERSION.to_le_bytes())
            .map_err(|e| CoreError::CacheError(e.to_string()))?;
        writer
            .write_all(&(header_bytes.len() as u64).to_le_bytes())
            .map_err(|e| CoreError::CacheError(e.to_string()))?;
        writer
            .write_all(&header_bytes)
            .map_err(|e| CoreError::CacheError(e.to_string()))?;

        let header_end = 16 + header_bytes.len();
        let data_base = align_up(header_end, 64);
        let mut cursor = header_end;
        let pad = [0u8; 64];
        if data_base > cursor {
            writer
                .write_all(&pad[..data_base - cursor])
                .map_err(|e| CoreError::CacheError(e.to_string()))?;
            cursor = data_base;
        }

        Ok(Self {
            writer,
            header,
            data_base,
            cursor,
            next_idx: 0,
        })
    }

    pub fn write_next(&mut self, name: &str, qs: &[u32], scales: &[u32]) -> Result<()> {
        let entry =
            self.header.tensors.get(self.next_idx).ok_or_else(|| {
                CoreError::CacheError("stream cache write past end of specs".into())
            })?;
        if entry.name != name {
            return Err(CoreError::CacheError(format!(
                "stream cache tensor order mismatch: expected {}, got {name}",
                entry.name
            )));
        }
        let qs_bytes: &[u8] = bytemuck::cast_slice(qs);
        let sc_bytes: &[u8] = bytemuck::cast_slice(scales);
        if qs_bytes.len() != entry.qs_len_bytes || sc_bytes.len() != entry.scales_len_bytes {
            return Err(CoreError::CacheError(format!(
                "stream cache tensor byte size mismatch for {name}"
            )));
        }
        let pad = [0u8; 64];
        let abs_qs = self.data_base + entry.qs_offset;
        if abs_qs > self.cursor {
            self.writer
                .write_all(&pad[..abs_qs - self.cursor])
                .map_err(|e| CoreError::CacheError(e.to_string()))?;
            self.cursor = abs_qs;
        }
        self.writer
            .write_all(qs_bytes)
            .map_err(|e| CoreError::CacheError(e.to_string()))?;
        self.cursor += entry.qs_len_bytes;

        let abs_sc = self.data_base + entry.scales_offset;
        if abs_sc > self.cursor {
            self.writer
                .write_all(&pad[..abs_sc - self.cursor])
                .map_err(|e| CoreError::CacheError(e.to_string()))?;
            self.cursor = abs_sc;
        }
        self.writer
            .write_all(sc_bytes)
            .map_err(|e| CoreError::CacheError(e.to_string()))?;
        self.cursor += entry.scales_len_bytes;
        self.next_idx += 1;
        Ok(())
    }

    pub fn finish(mut self) -> Result<()> {
        if self.next_idx != self.header.tensors.len() {
            return Err(CoreError::CacheError(format!(
                "stream cache incomplete: wrote {}/{} tensors",
                self.next_idx,
                self.header.tensors.len()
            )));
        }
        self.writer
            .flush()
            .map_err(|e| CoreError::CacheError(e.to_string()))?;
        Ok(())
    }
}

/// Write a `.dubu-cache` file with 64-byte aligned SoA tensor streams for zero-copy mmap reload.
pub fn write_dubu_cache(
    path: &Path,
    source_fingerprint: u64,
    tensors: &[DubuCacheTensorData<'_>],
) -> Result<()> {
    let mut entries = Vec::with_capacity(tensors.len());
    let mut data_offset = 0usize;
    for t in tensors {
        let qs_offset = align_up(data_offset, 64);
        let qs_len_bytes = std::mem::size_of_val(t.qs);
        let scales_offset = align_up(qs_offset + qs_len_bytes, 64);
        let scales_len_bytes = std::mem::size_of_val(t.scales);
        data_offset = scales_offset + scales_len_bytes;
        entries.push(DubuCacheTensorEntry {
            name: t.name.clone(),
            dtype: t.dtype,
            rows: t.rows,
            cols: t.cols,
            qs_offset,
            qs_len_bytes,
            scales_offset,
            scales_len_bytes,
        });
    }

    let header = DubuCacheHeader {
        source_fingerprint,
        tensors: entries,
    };
    let header_bytes = serde_json::to_vec(&header)
        .map_err(|e| CoreError::CacheError(format!("serialize header: {e}")))?;

    let file = File::create(path)
        .map_err(|e| CoreError::CacheError(format!("create {}: {e}", path.display())))?;
    let mut w = BufWriter::new(file);
    w.write_all(CACHE_MAGIC)
        .map_err(|e| CoreError::CacheError(e.to_string()))?;
    w.write_all(&CACHE_VERSION.to_le_bytes())
        .map_err(|e| CoreError::CacheError(e.to_string()))?;
    w.write_all(&(header_bytes.len() as u64).to_le_bytes())
        .map_err(|e| CoreError::CacheError(e.to_string()))?;
    w.write_all(&header_bytes)
        .map_err(|e| CoreError::CacheError(e.to_string()))?;

    let header_end = 16 + header_bytes.len();
    let data_base = align_up(header_end, 64);
    let mut cursor = header_end;
    let pad = [0u8; 64];
    if data_base > cursor {
        w.write_all(&pad[..data_base - cursor])
            .map_err(|e| CoreError::CacheError(e.to_string()))?;
        cursor = data_base;
    }

    for (t, entry) in tensors.iter().zip(header.tensors.iter()) {
        let abs_qs = data_base + entry.qs_offset;
        if abs_qs > cursor {
            w.write_all(&pad[..abs_qs - cursor])
                .map_err(|e| CoreError::CacheError(e.to_string()))?;
            cursor = abs_qs;
        }
        w.write_all(bytemuck::cast_slice(t.qs))
            .map_err(|e| CoreError::CacheError(e.to_string()))?;
        cursor += entry.qs_len_bytes;

        let abs_sc = data_base + entry.scales_offset;
        if abs_sc > cursor {
            w.write_all(&pad[..abs_sc - cursor])
                .map_err(|e| CoreError::CacheError(e.to_string()))?;
            cursor = abs_sc;
        }
        w.write_all(bytemuck::cast_slice(t.scales))
            .map_err(|e| CoreError::CacheError(e.to_string()))?;
        cursor += entry.scales_len_bytes;
    }

    w.flush()
        .map_err(|e| CoreError::CacheError(e.to_string()))?;
    Ok(())
}

/// Memory-mapped `.dubu-cache` reader providing zero-copy slices to pre-repacked SoA tensors.
pub struct DubuCacheFile {
    mmap: Mmap,
    pub header: DubuCacheHeader,
    data_base: usize,
}

impl DubuCacheFile {
    pub fn open(path: &Path) -> Result<Self> {
        let file = File::open(path)
            .map_err(|e| CoreError::CacheError(format!("open {}: {e}", path.display())))?;
        // Safety: cache file is immutable while mapped by the engine.
        let mmap = unsafe { Mmap::map(&file) }
            .map_err(|e| CoreError::CacheError(format!("mmap {}: {e}", path.display())))?;
        if mmap.len() < 16 || &mmap[..4] != CACHE_MAGIC {
            return Err(CoreError::CacheError("invalid UMAC magic".into()));
        }
        let version = u32::from_le_bytes([mmap[4], mmap[5], mmap[6], mmap[7]]);
        if version != CACHE_VERSION {
            return Err(CoreError::CacheError(format!(
                "unsupported UMAC version {version}"
            )));
        }
        let header_len = u64::from_le_bytes([
            mmap[8], mmap[9], mmap[10], mmap[11], mmap[12], mmap[13], mmap[14], mmap[15],
        ]) as usize;
        if mmap.len() < 16 + header_len {
            return Err(CoreError::CacheError("truncated UMAC header".into()));
        }
        let header: DubuCacheHeader = serde_json::from_slice(&mmap[16..16 + header_len])
            .map_err(|e| CoreError::CacheError(format!("parse UMAC header: {e}")))?;
        let data_base = align_up(16 + header_len, 64);
        Ok(Self {
            mmap,
            header,
            data_base,
        })
    }

    pub fn tensor_slices(&self, entry: &DubuCacheTensorEntry) -> Result<(&[u8], &[u8])> {
        let qs_start = self.data_base + entry.qs_offset;
        let qs_end = qs_start + entry.qs_len_bytes;
        let sc_start = self.data_base + entry.scales_offset;
        let sc_end = sc_start + entry.scales_len_bytes;
        if qs_end > self.mmap.len() || sc_end > self.mmap.len() {
            return Err(CoreError::CacheError(format!(
                "tensor {} out of bounds in UMAC file",
                entry.name
            )));
        }
        Ok((&self.mmap[qs_start..qs_end], &self.mmap[sc_start..sc_end]))
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn stream_writer_matches_mmap_reader() {
        let dir = std::env::temp_dir().join("dubu_core_repack_stream_test");
        let _ = std::fs::create_dir_all(&dir);
        let cache_path = dir.join("stream_test.dubu-cache");
        let _ = std::fs::remove_file(&cache_path);

        let qs0 = vec![0x1122_3344u32, 0x5566_7788, 0x99aa_bbcc, 0xddee_ff00];
        let sc0 = vec![0x3c00_3c00u32];
        let qs1 = vec![0x0102_0304u32, 0x0506_0708];
        let sc1 = vec![0x4000_4000u32, 0x4100_4100];

        let specs = vec![
            DubuCacheTensorSpec {
                name: "blk.0.attn_q.weight".into(),
                dtype: DType::Q4_0,
                rows: 1,
                cols: 32,
                qs_len_bytes: std::mem::size_of_val(qs0.as_slice()),
                scales_len_bytes: std::mem::size_of_val(sc0.as_slice()),
            },
            DubuCacheTensorSpec {
                name: "blk.0.attn_k.weight".into(),
                dtype: DType::Q4_K,
                rows: 1,
                cols: 16,
                qs_len_bytes: std::mem::size_of_val(qs1.as_slice()),
                scales_len_bytes: std::mem::size_of_val(sc1.as_slice()),
            },
        ];

        let mut writer = DubuCacheStreamWriter::create(&cache_path, 0xdead_beef, &specs)
            .expect("create stream cache");
        writer
            .write_next("blk.0.attn_q.weight", &qs0, &sc0)
            .expect("write t0");
        writer
            .write_next("blk.0.attn_k.weight", &qs1, &sc1)
            .expect("write t1");
        writer.finish().expect("finish stream cache");

        {
            let mapped = DubuCacheFile::open(&cache_path).expect("open stream cache");
            assert_eq!(mapped.header.source_fingerprint, 0xdead_beef);
            assert_eq!(mapped.header.tensors.len(), 2);

            let (r_qs0, r_sc0) = mapped
                .tensor_slices(&mapped.header.tensors[0])
                .expect("read t0");
            assert_eq!(r_qs0, bytemuck::cast_slice::<u32, u8>(&qs0));
            assert_eq!(r_sc0, bytemuck::cast_slice::<u32, u8>(&sc0));

            let (r_qs1, r_sc1) = mapped
                .tensor_slices(&mapped.header.tensors[1])
                .expect("read t1");
            assert_eq!(r_qs1, bytemuck::cast_slice::<u32, u8>(&qs1));
            assert_eq!(r_sc1, bytemuck::cast_slice::<u32, u8>(&sc1));
        }

        let _ = std::fs::remove_file(&cache_path);
        let _ = std::fs::remove_dir(&dir);
    }
}
