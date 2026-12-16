use rayon::prelude::*;

use crate::dtype::{CoreError, Result};
use crate::uma_quant::{
    GAUSS_2BIT_MAGS, GAUSS_2BIT_THRESH, GAUSS_3BIT_MAGS, bf16_bits_to_f32, block32_symmetric_q_err,
    f32_to_bf16_bits, f32_to_ue5m3, fwht_block32_inplace, pack_rowquad_ue5m3_scales,
    refine_fwht_block32_with_imatrix, search_best_ue5m3_byte, ue5m3_to_f32, unpack_rowquad_ue5m3,
    validate_imatrix, validate_quant_shape,
};

// Row-Quad 128-bit `vec4<u32>` planar SoA helpers and canonical `.dubu-shard` v3 formats.
//
// Every format packs 4 rows × 32 weights (= 128 weights, or 4 rows × 64 weights for `U2_I8_64`)
// into aligned `vec4<u32>` slices with Row-Quad `UE5M3` scales (`1 u32` per 4 rows per block).
// All integer formats use offset-binary mid-riser coding `(u - (2^b - 1)/2) * s` (no Gray code)
// so prefix bit-planes remain strictly contiguous and zero-symmetric.

#[inline]
pub(crate) fn pack_b1_rowquad(bits_row_major: &[u32], rows: usize, bpr: usize) -> Vec<u32> {
    let row_quads = rows.div_ceil(4);
    let mut out = vec![0u32; row_quads * bpr * 4];
    for rq in 0..row_quads {
        for b in 0..bpr {
            let dst = (rq * bpr + b) * 4;
            for r in 0..4 {
                let row = rq * 4 + r;
                if row < rows {
                    out[dst + r] = bits_row_major[row * bpr + b];
                }
            }
        }
    }
    out
}

#[inline]
pub(crate) fn unpack_b1_rowquad(plane_b1: &[u32], bpr: usize, row: usize, b: usize) -> u32 {
    let rq = row / 4;
    let r = row % 4;
    plane_b1[(rq * bpr + b) * 4 + r]
}

#[inline]
pub(crate) fn pack_b2_rowquad(words_row_major: &[u32], rows: usize, bpr: usize) -> Vec<u32> {
    let row_quads = rows.div_ceil(4);
    let mut out = vec![0u32; row_quads * bpr * 8];
    for rq in 0..row_quads {
        for b in 0..bpr {
            for half in 0..2 {
                let dst = ((rq * bpr + b) * 2 + half) * 4;
                for r in 0..4 {
                    let row = rq * 4 + r;
                    if row < rows {
                        out[dst + r] = words_row_major[(row * bpr + b) * 2 + half];
                    }
                }
            }
        }
    }
    out
}

#[inline]
pub(crate) fn unpack_b2_rowquad(
    plane_b2: &[u32],
    bpr: usize,
    row: usize,
    b: usize,
    half: usize,
) -> u32 {
    let rq = row / 4;
    let r = row % 4;
    plane_b2[((rq * bpr + b) * 2 + half) * 4 + r]
}

#[inline]
pub(crate) fn pack_b4_rowquad(words_row_major: &[u32], rows: usize, bpr: usize) -> Vec<u32> {
    let row_quads = rows.div_ceil(4);
    let mut out = vec![0u32; row_quads * bpr * 16];
    for rq in 0..row_quads {
        for b in 0..bpr {
            for chunk in 0..4 {
                let dst = ((rq * bpr + b) * 4 + chunk) * 4;
                for r in 0..4 {
                    let row = rq * 4 + r;
                    if row < rows {
                        out[dst + r] = words_row_major[(row * bpr + b) * 4 + chunk];
                    }
                }
            }
        }
    }
    out
}

#[inline]
pub(crate) fn unpack_b4_rowquad(
    plane_b4: &[u32],
    bpr: usize,
    row: usize,
    b: usize,
    chunk: usize,
) -> u32 {
    let rq = row / 4;
    let r = row % 4;
    plane_b4[((rq * bpr + b) * 4 + chunk) * 4 + r]
}

#[inline]
pub(crate) fn pack_i8_rowquad(words_row_major: &[u32], rows: usize, bpr: usize) -> Vec<u32> {
    let row_quads = rows.div_ceil(4);
    let mut out = vec![0u32; row_quads * bpr * 32];
    for rq in 0..row_quads {
        for b in 0..bpr {
            for chunk in 0..8 {
                let dst = ((rq * bpr + b) * 8 + chunk) * 4;
                for r in 0..4 {
                    let row = rq * 4 + r;
                    if row < rows {
                        out[dst + r] = words_row_major[(row * bpr + b) * 8 + chunk];
                    }
                }
            }
        }
    }
    out
}

#[inline]
pub(crate) fn unpack_i8_rowquad(qs: &[u32], bpr: usize, row: usize, b: usize, chunk: usize) -> u32 {
    let rq = row / 4;
    let r = row % 4;
    qs[((rq * bpr + b) * 8 + chunk) * 4 + r]
}

#[inline]
fn encode_b2_block32(q_idx: &[u8; 32], shift_right: u32) -> [u32; 2] {
    let mut w0 = 0u32;
    let mut w1 = 0u32;
    for i in 0..16 {
        let q0 = ((q_idx[i] as u32) >> shift_right) & 3;
        let q1 = ((q_idx[i + 16] as u32) >> shift_right) & 3;
        w0 |= q0 << (i * 2);
        w1 |= q1 << (i * 2);
    }
    [w0, w1]
}

#[inline]
fn encode_b1_block32(q_idx: &[u8; 32], shift_right: u32) -> u32 {
    let mut w = 0u32;
    for (i, &q) in q_idx.iter().enumerate() {
        w |= (((q as u32) >> shift_right) & 1) << i;
    }
    w
}

#[inline]
fn encode_b4_block32(q_idx: &[u8; 32], shift_right: u32) -> [u32; 4] {
    let mut out = [0u32; 4];
    for chunk in 0..4 {
        let mut w = 0u32;
        for j in 0..8 {
            let nib = ((q_idx[chunk * 8 + j] as u32) >> shift_right) & 0x0F;
            w |= nib << (j * 4);
        }
        out[chunk] = w;
    }
    out
}

const U2_I8_LEVELS: [f32; 4] = [-1.5, -0.5, 0.5, 1.5];
const U3_SLICED_LEVELS: [f32; 8] = [-3.5, -2.5, -1.5, -0.5, 0.5, 1.5, 2.5, 3.5];

// ============================================================================
// 1. U2_I8 (2.25 bpw) and U2_I8_64 (2.125 bpw)
// ============================================================================

/// Row-Quad 128-bit `U2_I8` (`2.25 bpw`): offset-binary 2-bit `(u - 1.5) * s` in FWHT-32 domain.
#[derive(Debug, Clone)]
pub struct RepackedU2I8 {
    pub rows: usize,
    pub cols: usize,
    pub padded_rows: usize,
    /// `2 * vec4<u32>` per Row-Quad per 32-weight block (`row_quads * (cols/32) * 8`).
    pub plane_b2: Vec<u32>,
    /// Row-Quad `UE5M3` scales (`row_quads * (cols/32)`).
    pub scales: Vec<u32>,
}

impl RepackedU2I8 {
    pub fn bits_per_weight(&self) -> f64 {
        let bytes = (self.plane_b2.len() + self.scales.len()) * 4;
        (bytes as f64 * 8.0) / (self.rows * self.cols) as f64
    }

    pub fn byte_len(&self) -> usize {
        (self.plane_b2.len() + self.scales.len()) * 4
    }
}

pub fn quantize_u2_i8(weights: &[f32], rows: usize, cols: usize) -> Result<RepackedU2I8> {
    quantize_u2_i8_with_imatrix(weights, rows, cols, None)
}

pub fn quantize_u2_i8_with_imatrix(
    weights: &[f32],
    rows: usize,
    cols: usize,
    imp: Option<&[f32]>,
) -> Result<RepackedU2I8> {
    validate_quant_shape("u2_i8", weights, rows, cols, 32)?;
    validate_imatrix("u2_i8", cols, imp)?;
    let padded_rows = rows.div_ceil(4) * 4;
    let bpr = cols / 32;
    let mut rm_b2 = vec![0u32; rows * bpr * 2];
    let mut raw_scales = vec![0u8; rows * bpr];

    rm_b2
        .par_chunks_mut(bpr * 2)
        .zip(raw_scales.par_chunks_mut(bpr))
        .enumerate()
        .for_each(|(row, (b2_row, sc_row))| {
            let src_row = &weights[row * cols..(row + 1) * cols];
            let mut buf = [0.0f32; 32];
            for b in 0..bpr {
                let orig = &src_row[b * 32..(b + 1) * 32];
                buf.copy_from_slice(orig);
                fwht_block32_inplace(&mut buf);
                let mut sum_sq = 0.0f32;
                let mut amax = 0.0f32;
                for &v in &buf {
                    sum_sq += v * v;
                    amax = amax.max(v.abs());
                }
                let rms = (sum_sq / 32.0).sqrt();
                let imp_blk = imp.map(|im| &im[b * 32..(b + 1) * 32]);
                let s_byte = search_best_ue5m3_byte(rms * 0.996, amax / 1.5, |s| {
                    block32_symmetric_q_err(orig, &buf, s, 1.5, 3.0, imp_blk)
                });
                let s_eff = ue5m3_to_f32(s_byte);
                sc_row[b] = s_byte;
                let inv = if s_eff > 0.0 { 1.0 / s_eff } else { 0.0 };
                let mut q_idx = [0u8; 32];
                for i in 0..32 {
                    q_idx[i] = (buf[i] * inv + 1.5).round().clamp(0.0, 3.0) as u8;
                }
                if let Some(im32) = imp_blk {
                    refine_fwht_block32_with_imatrix(orig, im32, s_eff, &U2_I8_LEVELS, &mut q_idx);
                }
                let words = encode_b2_block32(&q_idx, 0);
                b2_row[b * 2] = words[0];
                b2_row[b * 2 + 1] = words[1];
            }
        });

    let plane_b2 = pack_b2_rowquad(&rm_b2, rows, bpr);
    let scales = pack_rowquad_ue5m3_scales(&raw_scales, rows, bpr);
    Ok(RepackedU2I8 {
        rows,
        cols,
        padded_rows,
        plane_b2,
        scales,
    })
}

pub fn dequantize_u2_i8_row(q: &RepackedU2I8, row: usize, dst: &mut [f32]) -> Result<()> {
    if row >= q.rows || dst.len() != q.cols {
        return Err(CoreError::ShapeMismatch("u2_i8 row/col mismatch".into()));
    }
    let bpr = q.cols / 32;
    for b in 0..bpr {
        let scale = unpack_rowquad_ue5m3(&q.scales, bpr, row, b);
        let w0 = unpack_b2_rowquad(&q.plane_b2, bpr, row, b, 0);
        let w1 = unpack_b2_rowquad(&q.plane_b2, bpr, row, b, 1);
        let out = &mut dst[b * 32..(b + 1) * 32];
        for i in 0..16 {
            let u0 = ((w0 >> (i * 2)) & 3) as f32;
            let u1 = ((w1 >> (i * 2)) & 3) as f32;
            out[i] = (u0 - 1.5) * scale;
            out[i + 16] = (u1 - 1.5) * scale;
        }
        fwht_block32_inplace(out);
    }
    Ok(())
}

/// Row-Quad `U2_I8_64` (`2.125 bpw`): 2 consecutive FWHT-32 blocks sharing one `UE5M3` scale.
#[derive(Debug, Clone)]
pub struct RepackedU2I8_64 {
    pub rows: usize,
    pub cols: usize,
    pub padded_rows: usize,
    /// `2 * vec4<u32>` per Row-Quad per 32-weight sub-block (`row_quads * (cols/32) * 8`).
    pub plane_b2: Vec<u32>,
    /// Row-Quad `UE5M3` scales (`row_quads * (cols/64)`).
    pub scales: Vec<u32>,
}

impl RepackedU2I8_64 {
    pub fn bits_per_weight(&self) -> f64 {
        let bytes = (self.plane_b2.len() + self.scales.len()) * 4;
        (bytes as f64 * 8.0) / (self.rows * self.cols) as f64
    }

    pub fn byte_len(&self) -> usize {
        (self.plane_b2.len() + self.scales.len()) * 4
    }
}

pub fn quantize_u2_i8_64(weights: &[f32], rows: usize, cols: usize) -> Result<RepackedU2I8_64> {
    quantize_u2_i8_64_with_imatrix(weights, rows, cols, None)
}

pub fn quantize_u2_i8_64_with_imatrix(
    weights: &[f32],
    rows: usize,
    cols: usize,
    imp: Option<&[f32]>,
) -> Result<RepackedU2I8_64> {
    validate_quant_shape("u2_i8_64", weights, rows, cols, 64)?;
    validate_imatrix("u2_i8_64", cols, imp)?;
    let padded_rows = rows.div_ceil(4) * 4;
    let bpr32 = cols / 32;
    let bpr64 = cols / 64;
    let mut rm_b2 = vec![0u32; rows * bpr32 * 2];
    let mut raw_scales = vec![0u8; rows * bpr64];

    rm_b2
        .par_chunks_mut(bpr32 * 2)
        .zip(raw_scales.par_chunks_mut(bpr64))
        .enumerate()
        .for_each(|(row, (b2_row, sc_row))| {
            let src_row = &weights[row * cols..(row + 1) * cols];
            let mut buf_lo = [0.0f32; 32];
            let mut buf_hi = [0.0f32; 32];
            for b in 0..bpr64 {
                let orig_lo = &src_row[b * 64..b * 64 + 32];
                let orig_hi = &src_row[b * 64 + 32..(b + 1) * 64];
                buf_lo.copy_from_slice(orig_lo);
                buf_hi.copy_from_slice(orig_hi);
                fwht_block32_inplace(&mut buf_lo);
                fwht_block32_inplace(&mut buf_hi);

                let mut sum_sq = 0.0f32;
                let mut amax = 0.0f32;
                for &v in buf_lo.iter().chain(buf_hi.iter()) {
                    sum_sq += v * v;
                    amax = amax.max(v.abs());
                }
                let rms = (sum_sq / 64.0).sqrt();
                let imp_lo = imp.map(|im| &im[b * 64..b * 64 + 32]);
                let imp_hi = imp.map(|im| &im[b * 64 + 32..(b + 1) * 64]);
                let s_byte = search_best_ue5m3_byte(rms * 0.996, amax / 1.5, |s| {
                    block32_symmetric_q_err(orig_lo, &buf_lo, s, 1.5, 3.0, imp_lo)
                        + block32_symmetric_q_err(orig_hi, &buf_hi, s, 1.5, 3.0, imp_hi)
                });
                let s_eff = ue5m3_to_f32(s_byte);
                sc_row[b] = s_byte;
                let inv = if s_eff > 0.0 { 1.0 / s_eff } else { 0.0 };

                let mut q_lo = [0u8; 32];
                let mut q_hi = [0u8; 32];
                for i in 0..32 {
                    q_lo[i] = (buf_lo[i] * inv + 1.5).round().clamp(0.0, 3.0) as u8;
                    q_hi[i] = (buf_hi[i] * inv + 1.5).round().clamp(0.0, 3.0) as u8;
                }
                if let Some(im32) = imp_lo {
                    refine_fwht_block32_with_imatrix(
                        orig_lo,
                        im32,
                        s_eff,
                        &U2_I8_LEVELS,
                        &mut q_lo,
                    );
                }
                if let Some(im32) = imp_hi {
                    refine_fwht_block32_with_imatrix(
                        orig_hi,
                        im32,
                        s_eff,
                        &U2_I8_LEVELS,
                        &mut q_hi,
                    );
                }
                let w_lo = encode_b2_block32(&q_lo, 0);
                let w_hi = encode_b2_block32(&q_hi, 0);
                let base = b * 4;
                b2_row[base] = w_lo[0];
                b2_row[base + 1] = w_lo[1];
                b2_row[base + 2] = w_hi[0];
                b2_row[base + 3] = w_hi[1];
            }
        });

    let plane_b2 = pack_b2_rowquad(&rm_b2, rows, bpr32);
    let scales = pack_rowquad_ue5m3_scales(&raw_scales, rows, bpr64);
    Ok(RepackedU2I8_64 {
        rows,
        cols,
        padded_rows,
        plane_b2,
        scales,
    })
}

pub fn dequantize_u2_i8_64_row(q: &RepackedU2I8_64, row: usize, dst: &mut [f32]) -> Result<()> {
    if row >= q.rows || dst.len() != q.cols {
        return Err(CoreError::ShapeMismatch("u2_i8_64 row/col mismatch".into()));
    }
    let bpr32 = q.cols / 32;
    let bpr64 = q.cols / 64;
    for b in 0..bpr64 {
        let scale = unpack_rowquad_ue5m3(&q.scales, bpr64, row, b);
        for half in 0..2 {
            let b32 = b * 2 + half;
            let w0 = unpack_b2_rowquad(&q.plane_b2, bpr32, row, b32, 0);
            let w1 = unpack_b2_rowquad(&q.plane_b2, bpr32, row, b32, 1);
            let out = &mut dst[b32 * 32..(b32 + 1) * 32];
            for i in 0..16 {
                let u0 = ((w0 >> (i * 2)) & 3) as f32;
                let u1 = ((w1 >> (i * 2)) & 3) as f32;
                out[i] = (u0 - 1.5) * scale;
                out[i + 16] = (u1 - 1.5) * scale;
            }
            fwht_block32_inplace(out);
        }
    }
    Ok(())
}

// ============================================================================
// 2. U3_SLICED (3.25 bpw, progressive 2+1 offset-binary)
// ============================================================================

/// Row-Quad 128-bit `U3_SLICED` (`3.25 bpw`): `plane_b2` (MSBs) + `plane_b1` (LSB) + `UE5M3` scales.
///
/// Full 3-bit code `u = (b2 << 1) | b1 in 0..=7`, `w = (u - 3.5) * s`.
/// 2-bit prefix (`prefix_2bit = true`) reads only `plane_b2` + `scales`: `w_2b = (2 * b2 - 3.0) * s`.
#[derive(Debug, Clone)]
pub struct RepackedU3Sliced {
    pub rows: usize,
    pub cols: usize,
    pub padded_rows: usize,
    /// `2 * vec4<u32>` per Row-Quad per 32-weight block.
    pub plane_b2: Vec<u32>,
    /// `1 * vec4<u32>` per Row-Quad per 32-weight block.
    pub plane_b1: Vec<u32>,
    pub scales: Vec<u32>,
}

impl RepackedU3Sliced {
    pub fn bits_per_weight(&self) -> f64 {
        let bytes = (self.plane_b2.len() + self.plane_b1.len() + self.scales.len()) * 4;
        (bytes as f64 * 8.0) / (self.rows * self.cols) as f64
    }

    pub fn byte_len(&self) -> usize {
        (self.plane_b2.len() + self.plane_b1.len() + self.scales.len()) * 4
    }
}

pub fn quantize_u3_sliced(weights: &[f32], rows: usize, cols: usize) -> Result<RepackedU3Sliced> {
    quantize_u3_sliced_with_imatrix(weights, rows, cols, None)
}

pub fn quantize_u3_sliced_with_imatrix(
    weights: &[f32],
    rows: usize,
    cols: usize,
    imp: Option<&[f32]>,
) -> Result<RepackedU3Sliced> {
    validate_quant_shape("u3_sliced", weights, rows, cols, 32)?;
    validate_imatrix("u3_sliced", cols, imp)?;
    let padded_rows = rows.div_ceil(4) * 4;
    let bpr = cols / 32;
    let mut rm_b2 = vec![0u32; rows * bpr * 2];
    let mut rm_b1 = vec![0u32; rows * bpr];
    let mut raw_scales = vec![0u8; rows * bpr];

    rm_b2
        .par_chunks_mut(bpr * 2)
        .zip(rm_b1.par_chunks_mut(bpr))
        .zip(raw_scales.par_chunks_mut(bpr))
        .enumerate()
        .for_each(|(row, ((b2_row, b1_row), sc_row))| {
            let src_row = &weights[row * cols..(row + 1) * cols];
            let mut buf = [0.0f32; 32];
            for b in 0..bpr {
                let orig = &src_row[b * 32..(b + 1) * 32];
                buf.copy_from_slice(orig);
                fwht_block32_inplace(&mut buf);

                let mut sum_sq = 0.0f32;
                let mut amax = 0.0f32;
                for &v in &buf {
                    sum_sq += v * v;
                    amax = amax.max(v.abs());
                }
                let rms = (sum_sq / 32.0).sqrt();
                let imp_blk = imp.map(|im| &im[b * 32..(b + 1) * 32]);
                let s_byte = search_best_ue5m3_byte(rms * 0.586, amax / 3.5, |s| {
                    block32_symmetric_q_err(orig, &buf, s, 3.5, 7.0, imp_blk)
                });
                let s_eff = ue5m3_to_f32(s_byte);
                sc_row[b] = s_byte;

                let inv = if s_eff > 0.0 { 1.0 / s_eff } else { 0.0 };
                let mut q_idx = [0u8; 32];
                for i in 0..32 {
                    q_idx[i] = (buf[i] * inv + 3.5).round().clamp(0.0, 7.0) as u8;
                }
                if let Some(im32) = imp_blk {
                    refine_fwht_block32_with_imatrix(
                        orig,
                        im32,
                        s_eff,
                        &U3_SLICED_LEVELS,
                        &mut q_idx,
                    );
                }
                let w2 = encode_b2_block32(&q_idx, 1);
                let w1 = encode_b1_block32(&q_idx, 0);
                b2_row[b * 2] = w2[0];
                b2_row[b * 2 + 1] = w2[1];
                b1_row[b] = w1;
            }
        });

    let plane_b2 = pack_b2_rowquad(&rm_b2, rows, bpr);
    let plane_b1 = pack_b1_rowquad(&rm_b1, rows, bpr);
    let scales = pack_rowquad_ue5m3_scales(&raw_scales, rows, bpr);
    Ok(RepackedU3Sliced {
        rows,
        cols,
        padded_rows,
        plane_b2,
        plane_b1,
        scales,
    })
}

pub fn dequantize_u3_sliced_row(
    q: &RepackedU3Sliced,
    row: usize,
    dst: &mut [f32],
    prefix_2bit: bool,
) -> Result<()> {
    if row >= q.rows || dst.len() != q.cols {
        return Err(CoreError::ShapeMismatch(
            "u3_sliced row/col mismatch".into(),
        ));
    }
    let bpr = q.cols / 32;
    for b in 0..bpr {
        let scale = unpack_rowquad_ue5m3(&q.scales, bpr, row, b);
        let w2_0 = unpack_b2_rowquad(&q.plane_b2, bpr, row, b, 0);
        let w2_1 = unpack_b2_rowquad(&q.plane_b2, bpr, row, b, 1);
        let w1 = if prefix_2bit {
            0
        } else {
            unpack_b1_rowquad(&q.plane_b1, bpr, row, b)
        };
        let out = &mut dst[b * 32..(b + 1) * 32];
        for i in 0..16 {
            let b2_0 = (w2_0 >> (i * 2)) & 3;
            let b2_1 = (w2_1 >> (i * 2)) & 3;
            if prefix_2bit {
                out[i] = ((b2_0 as f32) * 2.0 - 3.0) * scale;
                out[i + 16] = ((b2_1 as f32) * 2.0 - 3.0) * scale;
            } else {
                let u0 = (b2_0 << 1) | ((w1 >> i) & 1);
                let u1 = (b2_1 << 1) | ((w1 >> (i + 16)) & 1);
                out[i] = (u0 as f32 - 3.5) * scale;
                out[i + 16] = (u1 as f32 - 3.5) * scale;
            }
        }
        fwht_block32_inplace(out);
    }
    Ok(())
}

// ============================================================================
// 3. U_SPQ3_LDLQ (Rotation-Compatible U3_SLICED + 16 Sorted Rotated BF16 Outliers/Row)
// ============================================================================

/// 16 outliers per row (= 64 per Row-Quad -> 1 per Wave64 lane, 2 loops on Wave32, 0 divergence).
pub const SPQ3_LDLQ_OUTLIERS_PER_ROW: usize = 16;

/// Rotation-compatible 3-bit `U3_SLICED` + 16 sorted rotated-domain BF16 residual outliers per row.
///
/// Outlier words (`padded_rows * 16` = `row_quads * 64` `u32`s) store `(col_u16) | ((bf16_delta_rot) << 16)`
/// sorted by `col` inside each row, rescuing residual peaks in the `FWHT_32` rotated space.
#[derive(Debug, Clone)]
pub struct RepackedUSpq3Ldlq {
    pub dense: RepackedU3Sliced,
    /// `padded_rows * 16` `u32` words: `(col_idx as u32) | ((bf16_delta_rot as u32) << 16)`.
    pub outliers: Vec<u32>,
}

impl RepackedUSpq3Ldlq {
    pub fn bits_per_weight(&self) -> f64 {
        let bytes = self.byte_len();
        (bytes as f64 * 8.0) / (self.dense.rows * self.dense.cols) as f64
    }

    pub fn byte_len(&self) -> usize {
        self.dense.byte_len() + self.outliers.len() * 4
    }
}

pub fn quantize_uspq3_ldlq(weights: &[f32], rows: usize, cols: usize) -> Result<RepackedUSpq3Ldlq> {
    quantize_uspq3_ldlq_with_imatrix(weights, rows, cols, None)
}

pub fn quantize_uspq3_ldlq_with_imatrix(
    weights: &[f32],
    rows: usize,
    cols: usize,
    imp: Option<&[f32]>,
) -> Result<RepackedUSpq3Ldlq> {
    if cols > 65535 {
        return Err(CoreError::ShapeMismatch(format!(
            "uspq3_ldlq cols {cols} must be <= 65535"
        )));
    }
    validate_quant_shape("uspq3_ldlq", weights, rows, cols, 32)?;
    validate_imatrix("uspq3_ldlq", cols, imp)?;

    // Transform weights into FWHT-32 domain, extract top-16 rotated residual outliers per row,
    // scrub them so dense scales aren't inflated, quantize scrubbed rotated weights into U3_SLICED,
    // and store exact rotated BF16 residual deltas sorted by column index.
    let bpr = cols / 32;
    let k_keep = SPQ3_LDLQ_OUTLIERS_PER_ROW.min(cols);
    let mut w_rot_orig = weights.to_vec();
    w_rot_orig.par_chunks_mut(cols).for_each(|row_slice| {
        for b in 0..bpr {
            fwht_block32_inplace(&mut row_slice[b * 32..(b + 1) * 32]);
        }
    });

    let mut w_rot_scrubbed = w_rot_orig.clone();
    let mut outlier_cols = vec![0usize; rows * SPQ3_LDLQ_OUTLIERS_PER_ROW];
    w_rot_scrubbed
        .par_chunks_mut(cols)
        .zip(outlier_cols.par_chunks_mut(SPQ3_LDLQ_OUTLIERS_PER_ROW))
        .for_each(|(r_slice, out_cols)| {
            let mut top_idx: Vec<usize> = (0..cols).collect();
            top_idx.select_nth_unstable_by(k_keep - 1, |&a, &b| {
                let wa = r_slice[a] * r_slice[a];
                let wb = r_slice[b] * r_slice[b];
                wb.total_cmp(&wa)
            });
            let mut chosen = top_idx[..k_keep].to_vec();
            chosen.sort_unstable();
            for (slot, &c) in chosen.iter().enumerate() {
                out_cols[slot] = c;
                r_slice[c] = 0.0;
            }
        });

    // Convert scrubbed rotated weights back to spatial domain if imatrix is supplied, or quantize
    // directly in rotated space.
    let mut w_scrubbed_spatial = w_rot_scrubbed.clone();
    w_scrubbed_spatial
        .par_chunks_mut(cols)
        .for_each(|row_slice| {
            for b in 0..bpr {
                fwht_block32_inplace(&mut row_slice[b * 32..(b + 1) * 32]);
            }
        });
    let dense = quantize_u3_sliced_with_imatrix(&w_scrubbed_spatial, rows, cols, imp)?;

    let padded_rows = dense.padded_rows;
    let mut outliers = vec![0u32; padded_rows * SPQ3_LDLQ_OUTLIERS_PER_ROW];
    outliers[..rows * SPQ3_LDLQ_OUTLIERS_PER_ROW]
        .par_chunks_mut(SPQ3_LDLQ_OUTLIERS_PER_ROW)
        .enumerate()
        .for_each(|(row, out_row)| {
            let mut dense_rot = vec![0.0f32; cols];
            for b in 0..bpr {
                let scale = unpack_rowquad_ue5m3(&dense.scales, bpr, row, b);
                let w2_0 = unpack_b2_rowquad(&dense.plane_b2, bpr, row, b, 0);
                let w2_1 = unpack_b2_rowquad(&dense.plane_b2, bpr, row, b, 1);
                let w1 = unpack_b1_rowquad(&dense.plane_b1, bpr, row, b);
                for i in 0..16 {
                    let u0 = (((w2_0 >> (i * 2)) & 3) << 1) | ((w1 >> i) & 1);
                    let u1 = (((w2_1 >> (i * 2)) & 3) << 1) | ((w1 >> (i + 16)) & 1);
                    dense_rot[b * 32 + i] = (u0 as f32 - 3.5) * scale;
                    dense_rot[b * 32 + i + 16] = (u1 as f32 - 3.5) * scale;
                }
            }
            let orig_rot = &w_rot_orig[row * cols..(row + 1) * cols];
            let row_cols = &outlier_cols
                [row * SPQ3_LDLQ_OUTLIERS_PER_ROW..(row + 1) * SPQ3_LDLQ_OUTLIERS_PER_ROW];
            for slot in 0..k_keep {
                let c = row_cols[slot];
                let delta = orig_rot[c] - dense_rot[c];
                let bf_bits = f32_to_bf16_bits(delta) as u32;
                out_row[slot] = (c as u32) | (bf_bits << 16);
            }
        });

    Ok(RepackedUSpq3Ldlq { dense, outliers })
}

pub fn dequantize_uspq3_ldlq_row(q: &RepackedUSpq3Ldlq, row: usize, dst: &mut [f32]) -> Result<()> {
    if row >= q.dense.rows || dst.len() != q.dense.cols {
        return Err(CoreError::ShapeMismatch(
            "uspq3_ldlq row/col mismatch".into(),
        ));
    }
    let bpr = q.dense.cols / 32;
    for b in 0..bpr {
        let scale = unpack_rowquad_ue5m3(&q.dense.scales, bpr, row, b);
        let w2_0 = unpack_b2_rowquad(&q.dense.plane_b2, bpr, row, b, 0);
        let w2_1 = unpack_b2_rowquad(&q.dense.plane_b2, bpr, row, b, 1);
        let w1 = unpack_b1_rowquad(&q.dense.plane_b1, bpr, row, b);
        for i in 0..16 {
            let u0 = (((w2_0 >> (i * 2)) & 3) << 1) | ((w1 >> i) & 1);
            let u1 = (((w2_1 >> (i * 2)) & 3) << 1) | ((w1 >> (i + 16)) & 1);
            dst[b * 32 + i] = (u0 as f32 - 3.5) * scale;
            dst[b * 32 + i + 16] = (u1 as f32 - 3.5) * scale;
        }
    }
    let out_base = row * SPQ3_LDLQ_OUTLIERS_PER_ROW;
    for slot in 0..SPQ3_LDLQ_OUTLIERS_PER_ROW {
        let entry = q.outliers[out_base + slot];
        let col = (entry & 0xFFFF) as usize;
        let delta = bf16_bits_to_f32((entry >> 16) as u16);
        if col < dst.len() {
            dst[col] += delta;
        }
    }
    for b in 0..bpr {
        fwht_block32_inplace(&mut dst[b * 32..(b + 1) * 32]);
    }
    Ok(())
}

// ============================================================================
// 4. U_RES24 (4.50 bpw, Decoupled Dual-Scale 2-Bit Base + 2-Bit Residual)
// ============================================================================

/// Decoupled Dual-Scale 2+2-bit format (`U_RES24`, `4.50 bpw`).
///
/// Base plane (`2.25 bpw`) uses an independent `UE5M3` scale `scales_base` optimized for 2-bit
/// Gaussian reconstruction; residual plane (`2.25 bpw`) quantizes `W_rot - W_base` with an
/// independent `UE5M3` scale `scales_res`.
#[derive(Debug, Clone)]
pub struct RepackedURes24 {
    pub rows: usize,
    pub cols: usize,
    pub padded_rows: usize,
    pub plane_base: Vec<u32>,
    pub scales_base: Vec<u32>,
    pub plane_res: Vec<u32>,
    pub scales_res: Vec<u32>,
}

impl RepackedURes24 {
    pub fn draft_bits_per_weight(&self) -> f64 {
        let bytes = (self.plane_base.len() + self.scales_base.len()) * 4;
        (bytes as f64 * 8.0) / (self.rows * self.cols) as f64
    }

    pub fn full_bits_per_weight(&self) -> f64 {
        (self.byte_len() as f64 * 8.0) / (self.rows * self.cols) as f64
    }

    pub fn draft_byte_len(&self) -> usize {
        (self.plane_base.len() + self.scales_base.len()) * 4
    }

    pub fn byte_len(&self) -> usize {
        (self.plane_base.len()
            + self.scales_base.len()
            + self.plane_res.len()
            + self.scales_res.len())
            * 4
    }
}

pub fn quantize_ures24(weights: &[f32], rows: usize, cols: usize) -> Result<RepackedURes24> {
    quantize_ures24_with_imatrix(weights, rows, cols, None)
}

pub fn quantize_ures24_with_imatrix(
    weights: &[f32],
    rows: usize,
    cols: usize,
    imp: Option<&[f32]>,
) -> Result<RepackedURes24> {
    validate_quant_shape("ures24", weights, rows, cols, 32)?;
    validate_imatrix("ures24", cols, imp)?;
    let padded_rows = rows.div_ceil(4) * 4;
    let bpr = cols / 32;
    let mut rm_base = vec![0u32; rows * bpr * 2];
    let mut rm_res = vec![0u32; rows * bpr * 2];
    let mut raw_sb = vec![0u8; rows * bpr];
    let mut raw_sr = vec![0u8; rows * bpr];

    rm_base
        .par_chunks_mut(bpr * 2)
        .zip(rm_res.par_chunks_mut(bpr * 2))
        .zip(raw_sb.par_chunks_mut(bpr))
        .zip(raw_sr.par_chunks_mut(bpr))
        .enumerate()
        .for_each(|(row, (((b_row, r_row), sb_row), sr_row))| {
            let src_row = &weights[row * cols..(row + 1) * cols];
            let mut buf = [0.0f32; 32];
            for b in 0..bpr {
                let orig = &src_row[b * 32..(b + 1) * 32];
                buf.copy_from_slice(orig);
                fwht_block32_inplace(&mut buf);

                let mut sum_sq = 0.0f32;
                let mut amax = 0.0f32;
                for &v in &buf {
                    sum_sq += v * v;
                    amax = amax.max(v.abs());
                }
                let rms = (sum_sq / 32.0).sqrt();
                let imp_blk = imp.map(|im| &im[b * 32..(b + 1) * 32]);

                // Jointly pick s_base (in [0.95 * rms .. amax / 1.85]) and s_res so that the
                // 2-bit base stays accurate while covering tail residuals for the 2-bit residual stage.
                let sb_lo = f32_to_ue5m3(rms * 0.90).max(8);
                let sb_hi = f32_to_ue5m3(amax / 1.80).max(sb_lo);
                let mut best_sb = sb_lo;
                let mut best_sr = 0u8;
                let mut best_qb = [0u8; 32];
                let mut best_qr = [0u8; 32];
                let mut best_loss = f32::INFINITY;

                let step = ((sb_hi - sb_lo) / 12).max(1);
                let mut sb_cand = sb_lo;
                loop {
                    let sb = ue5m3_to_f32(sb_cand);
                    let inv_b = if sb > 0.0 { 1.0 / sb } else { 0.0 };
                    let mut qb = [0u8; 32];
                    let mut res_buf = [0.0f32; 32];
                    let mut err_draft = 0.0f32;
                    let mut res_rms_sq = 0.0f32;
                    let mut res_amax = 0.0f32;
                    for i in 0..32 {
                        let u = (buf[i] * inv_b + 1.5).round().clamp(0.0, 3.0) as u8;
                        qb[i] = u;
                        let rec_b = (u as f32 - 1.5) * sb;
                        let rv = buf[i] - rec_b;
                        res_buf[i] = rv;
                        err_draft += rv * rv;
                        res_rms_sq += rv * rv;
                        res_amax = res_amax.max(rv.abs());
                    }
                    let res_rms = (res_rms_sq / 32.0).sqrt();
                    let sr_cand = search_best_ue5m3_byte(res_rms * 0.996, res_amax / 1.5, |sr| {
                        let inv_r = if sr > 0.0 { 1.0 / sr } else { 0.0 };
                        let mut e = 0.0f32;
                        for &rv in &res_buf {
                            let ur = (rv * inv_r + 1.5).round().clamp(0.0, 3.0);
                            let d = (ur - 1.5) * sr - rv;
                            e += d * d;
                        }
                        e
                    });
                    let sr = ue5m3_to_f32(sr_cand);
                    let inv_r = if sr > 0.0 { 1.0 / sr } else { 0.0 };
                    let mut qr = [0u8; 32];
                    let err_full = if let Some(im32) = imp_blk {
                        let mut rec = [0.0f32; 32];
                        for i in 0..32 {
                            let ur = (res_buf[i] * inv_r + 1.5).round().clamp(0.0, 3.0) as u8;
                            qr[i] = ur;
                            rec[i] = (qb[i] as f32 - 1.5) * sb + (ur as f32 - 1.5) * sr;
                        }
                        fwht_block32_inplace(&mut rec);
                        let mut e = 0.0f32;
                        for i in 0..32 {
                            let d = rec[i] - orig[i];
                            e += im32[i] * d * d;
                        }
                        e
                    } else {
                        let mut e = 0.0f32;
                        for i in 0..32 {
                            let ur = (res_buf[i] * inv_r + 1.5).round().clamp(0.0, 3.0) as u8;
                            qr[i] = ur;
                            let d = (ur as f32 - 1.5) * sr - res_buf[i];
                            e += d * d;
                        }
                        e
                    };
                    // Weight full-precision MSE 8x over draft MSE so 4.5-bpw view hits ~20+ dB
                    let loss = err_full + 0.125 * err_draft;
                    if loss < best_loss {
                        best_loss = loss;
                        best_sb = sb_cand;
                        best_sr = sr_cand;
                        best_qb = qb;
                        best_qr = qr;
                    }
                    if sb_cand >= sb_hi {
                        break;
                    }
                    sb_cand = (sb_cand.saturating_add(step)).min(sb_hi);
                }

                sb_row[b] = best_sb;
                sr_row[b] = best_sr;
                let wb = encode_b2_block32(&best_qb, 0);
                let wr = encode_b2_block32(&best_qr, 0);
                b_row[b * 2] = wb[0];
                b_row[b * 2 + 1] = wb[1];
                r_row[b * 2] = wr[0];
                r_row[b * 2 + 1] = wr[1];
            }
        });

    let plane_base = pack_b2_rowquad(&rm_base, rows, bpr);
    let plane_res = pack_b2_rowquad(&rm_res, rows, bpr);
    let scales_base = pack_rowquad_ue5m3_scales(&raw_sb, rows, bpr);
    let scales_res = pack_rowquad_ue5m3_scales(&raw_sr, rows, bpr);
    Ok(RepackedURes24 {
        rows,
        cols,
        padded_rows,
        plane_base,
        scales_base,
        plane_res,
        scales_res,
    })
}

pub fn dequantize_ures24_row(
    q: &RepackedURes24,
    row: usize,
    dst: &mut [f32],
    draft_only: bool,
) -> Result<()> {
    if row >= q.rows || dst.len() != q.cols {
        return Err(CoreError::ShapeMismatch("ures24 row/col mismatch".into()));
    }
    let bpr = q.cols / 32;
    for b in 0..bpr {
        let sb = unpack_rowquad_ue5m3(&q.scales_base, bpr, row, b);
        let wb0 = unpack_b2_rowquad(&q.plane_base, bpr, row, b, 0);
        let wb1 = unpack_b2_rowquad(&q.plane_base, bpr, row, b, 1);
        let (sr, wr0, wr1) = if draft_only {
            (0.0f32, 0u32, 0u32)
        } else {
            (
                unpack_rowquad_ue5m3(&q.scales_res, bpr, row, b),
                unpack_b2_rowquad(&q.plane_res, bpr, row, b, 0),
                unpack_b2_rowquad(&q.plane_res, bpr, row, b, 1),
            )
        };
        let out = &mut dst[b * 32..(b + 1) * 32];
        for i in 0..16 {
            let ub0 = ((wb0 >> (i * 2)) & 3) as f32;
            let ub1 = ((wb1 >> (i * 2)) & 3) as f32;
            let mut v0 = (ub0 - 1.5) * sb;
            let mut v1 = (ub1 - 1.5) * sb;
            if !draft_only {
                let ur0 = ((wr0 >> (i * 2)) & 3) as f32;
                let ur1 = ((wr1 >> (i * 2)) & 3) as f32;
                v0 += (ur0 - 1.5) * sr;
                v1 += (ur1 - 1.5) * sr;
            }
            out[i] = v0;
            out[i + 16] = v1;
        }
        fwht_block32_inplace(out);
    }
    Ok(())
}

// ============================================================================
// 5. U_PROG45 (5.25 bpw: 4-bit base + 1-bit LSB)
// ============================================================================

/// Progressive 4+1-bit offset-binary format (`U_PROG45`, `5.25 bpw`).
///
/// Full 5-bit code `u = (b4 << 1) | b1 in 0..=31`, `w = (u - 15.5) * s`.
/// 4-bit prefix (`prefix_4bit = true`) reads only `plane_b4` + `scales`: `w_4b = 2.0 * (b4 - 7.5) * s`.
#[derive(Debug, Clone)]
pub struct RepackedUProg45 {
    pub rows: usize,
    pub cols: usize,
    pub padded_rows: usize,
    /// `4 * vec4<u32>` per Row-Quad per 32-weight block.
    pub plane_b4: Vec<u32>,
    /// `1 * vec4<u32>` per Row-Quad per 32-weight block.
    pub plane_b1: Vec<u32>,
    pub scales: Vec<u32>,
}

impl RepackedUProg45 {
    pub fn bits_per_weight(&self) -> f64 {
        (self.byte_len() as f64 * 8.0) / (self.rows * self.cols) as f64
    }

    pub fn byte_len(&self) -> usize {
        (self.plane_b4.len() + self.plane_b1.len() + self.scales.len()) * 4
    }
}

pub fn quantize_uprog45(weights: &[f32], rows: usize, cols: usize) -> Result<RepackedUProg45> {
    quantize_uprog45_with_imatrix(weights, rows, cols, None)
}

pub fn quantize_uprog45_with_imatrix(
    weights: &[f32],
    rows: usize,
    cols: usize,
    imp: Option<&[f32]>,
) -> Result<RepackedUProg45> {
    validate_quant_shape("uprog45", weights, rows, cols, 32)?;
    validate_imatrix("uprog45", cols, imp)?;
    let padded_rows = rows.div_ceil(4) * 4;
    let bpr = cols / 32;
    let mut rm_b4 = vec![0u32; rows * bpr * 4];
    let mut rm_b1 = vec![0u32; rows * bpr];
    let mut raw_scales = vec![0u8; rows * bpr];
    let levels: [f32; 32] = std::array::from_fn(|i| i as f32 - 15.5);

    rm_b4
        .par_chunks_mut(bpr * 4)
        .zip(rm_b1.par_chunks_mut(bpr))
        .zip(raw_scales.par_chunks_mut(bpr))
        .enumerate()
        .for_each(|(row, ((b4_row, b1_row), sc_row))| {
            let src_row = &weights[row * cols..(row + 1) * cols];
            let mut buf = [0.0f32; 32];
            for b in 0..bpr {
                let orig = &src_row[b * 32..(b + 1) * 32];
                buf.copy_from_slice(orig);
                fwht_block32_inplace(&mut buf);

                let mut sum_sq = 0.0f32;
                let mut amax = 0.0f32;
                for &v in &buf {
                    sum_sq += v * v;
                    amax = amax.max(v.abs());
                }
                let rms = (sum_sq / 32.0).sqrt();
                let imp_blk = imp.map(|im| &im[b * 32..(b + 1) * 32]);
                let s_byte = search_best_ue5m3_byte(rms * 0.145, amax / 15.5, |s| {
                    block32_symmetric_q_err(orig, &buf, s, 15.5, 31.0, imp_blk)
                });
                let s_eff = ue5m3_to_f32(s_byte);
                sc_row[b] = s_byte;

                let inv = if s_eff > 0.0 { 1.0 / s_eff } else { 0.0 };
                let mut q_idx = [0u8; 32];
                for i in 0..32 {
                    q_idx[i] = (buf[i] * inv + 15.5).round().clamp(0.0, 31.0) as u8;
                }
                if let Some(im32) = imp_blk {
                    refine_fwht_block32_with_imatrix(orig, im32, s_eff, &levels, &mut q_idx);
                }
                let w4 = encode_b4_block32(&q_idx, 1);
                let w1 = encode_b1_block32(&q_idx, 0);
                b4_row[b * 4..b * 4 + 4].copy_from_slice(&w4);
                b1_row[b] = w1;
            }
        });

    let plane_b4 = pack_b4_rowquad(&rm_b4, rows, bpr);
    let plane_b1 = pack_b1_rowquad(&rm_b1, rows, bpr);
    let scales = pack_rowquad_ue5m3_scales(&raw_scales, rows, bpr);
    Ok(RepackedUProg45 {
        rows,
        cols,
        padded_rows,
        plane_b4,
        plane_b1,
        scales,
    })
}

pub fn dequantize_uprog45_row(
    q: &RepackedUProg45,
    row: usize,
    dst: &mut [f32],
    prefix_4bit: bool,
) -> Result<()> {
    if row >= q.rows || dst.len() != q.cols {
        return Err(CoreError::ShapeMismatch("uprog45 row/col mismatch".into()));
    }
    let bpr = q.cols / 32;
    for b in 0..bpr {
        let scale = unpack_rowquad_ue5m3(&q.scales, bpr, row, b);
        let w1 = if prefix_4bit {
            0
        } else {
            unpack_b1_rowquad(&q.plane_b1, bpr, row, b)
        };
        let out = &mut dst[b * 32..(b + 1) * 32];
        for chunk in 0..4 {
            let w4 = unpack_b4_rowquad(&q.plane_b4, bpr, row, b, chunk);
            for j in 0..8 {
                let idx = chunk * 8 + j;
                let b4 = (w4 >> (j * 4)) & 0x0F;
                if prefix_4bit {
                    out[idx] = 2.0 * (b4 as f32 - 7.5) * scale;
                } else {
                    let u = (b4 << 1) | ((w1 >> idx) & 1);
                    out[idx] = (u as f32 - 15.5) * scale;
                }
            }
        }
        fwht_block32_inplace(out);
    }
    Ok(())
}

// ============================================================================
// 6. U_PROG46 (6.25 bpw: 4-bit base + 2-bit LSB -> 4b/5b/6b views)
// ============================================================================

/// Progressive 4+2-bit offset-binary format (`U_PROG46`, `6.25 bpw`).
///
/// Full 6-bit code `u = (b4 << 2) | b2 in 0..=63`, `w = (u - 31.5) * s`.
/// Supports `prefix_bits = 4` (`4*(b4 - 7.5)*s`), `5` (`2*(u5 - 15.5)*s`), or `6` (`(u - 31.5)*s`).
#[derive(Debug, Clone)]
pub struct RepackedUProg46 {
    pub rows: usize,
    pub cols: usize,
    pub padded_rows: usize,
    pub plane_b4: Vec<u32>,
    pub plane_b2: Vec<u32>,
    pub scales: Vec<u32>,
}

impl RepackedUProg46 {
    pub fn bits_per_weight(&self) -> f64 {
        (self.byte_len() as f64 * 8.0) / (self.rows * self.cols) as f64
    }

    pub fn byte_len(&self) -> usize {
        (self.plane_b4.len() + self.plane_b2.len() + self.scales.len()) * 4
    }
}

pub fn quantize_uprog46(weights: &[f32], rows: usize, cols: usize) -> Result<RepackedUProg46> {
    quantize_uprog46_with_imatrix(weights, rows, cols, None)
}

pub fn quantize_uprog46_with_imatrix(
    weights: &[f32],
    rows: usize,
    cols: usize,
    imp: Option<&[f32]>,
) -> Result<RepackedUProg46> {
    validate_quant_shape("uprog46", weights, rows, cols, 32)?;
    validate_imatrix("uprog46", cols, imp)?;
    let padded_rows = rows.div_ceil(4) * 4;
    let bpr = cols / 32;
    let mut rm_b4 = vec![0u32; rows * bpr * 4];
    let mut rm_b2 = vec![0u32; rows * bpr * 2];
    let mut raw_scales = vec![0u8; rows * bpr];
    let levels: [f32; 64] = std::array::from_fn(|i| i as f32 - 31.5);

    rm_b4
        .par_chunks_mut(bpr * 4)
        .zip(rm_b2.par_chunks_mut(bpr * 2))
        .zip(raw_scales.par_chunks_mut(bpr))
        .enumerate()
        .for_each(|(row, ((b4_row, b2_row), sc_row))| {
            let src_row = &weights[row * cols..(row + 1) * cols];
            let mut buf = [0.0f32; 32];
            for b in 0..bpr {
                let orig = &src_row[b * 32..(b + 1) * 32];
                buf.copy_from_slice(orig);
                fwht_block32_inplace(&mut buf);

                let mut sum_sq = 0.0f32;
                let mut amax = 0.0f32;
                for &v in &buf {
                    sum_sq += v * v;
                    amax = amax.max(v.abs());
                }
                let rms = (sum_sq / 32.0).sqrt();
                let imp_blk = imp.map(|im| &im[b * 32..(b + 1) * 32]);
                let s_byte = search_best_ue5m3_byte(rms * 0.0725, amax / 31.5, |s| {
                    block32_symmetric_q_err(orig, &buf, s, 31.5, 63.0, imp_blk)
                });
                let s_eff = ue5m3_to_f32(s_byte);
                sc_row[b] = s_byte;

                let inv = if s_eff > 0.0 { 1.0 / s_eff } else { 0.0 };
                let mut q_idx = [0u8; 32];
                for i in 0..32 {
                    q_idx[i] = (buf[i] * inv + 31.5).round().clamp(0.0, 63.0) as u8;
                }
                if let Some(im32) = imp_blk {
                    refine_fwht_block32_with_imatrix(orig, im32, s_eff, &levels, &mut q_idx);
                }
                let w4 = encode_b4_block32(&q_idx, 2);
                let w2 = encode_b2_block32(&q_idx, 0);
                b4_row[b * 4..b * 4 + 4].copy_from_slice(&w4);
                b2_row[b * 2] = w2[0];
                b2_row[b * 2 + 1] = w2[1];
            }
        });

    let plane_b4 = pack_b4_rowquad(&rm_b4, rows, bpr);
    let plane_b2 = pack_b2_rowquad(&rm_b2, rows, bpr);
    let scales = pack_rowquad_ue5m3_scales(&raw_scales, rows, bpr);
    Ok(RepackedUProg46 {
        rows,
        cols,
        padded_rows,
        plane_b4,
        plane_b2,
        scales,
    })
}

pub fn dequantize_uprog46_row(
    q: &RepackedUProg46,
    row: usize,
    dst: &mut [f32],
    prefix_bits: u8,
) -> Result<()> {
    if row >= q.rows || dst.len() != q.cols {
        return Err(CoreError::ShapeMismatch("uprog46 row/col mismatch".into()));
    }
    let bpr = q.cols / 32;
    for b in 0..bpr {
        let scale = unpack_rowquad_ue5m3(&q.scales, bpr, row, b);
        let (w2_0, w2_1) = if prefix_bits <= 4 {
            (0u32, 0u32)
        } else {
            (
                unpack_b2_rowquad(&q.plane_b2, bpr, row, b, 0),
                unpack_b2_rowquad(&q.plane_b2, bpr, row, b, 1),
            )
        };
        let out = &mut dst[b * 32..(b + 1) * 32];
        for chunk in 0..4 {
            let w4 = unpack_b4_rowquad(&q.plane_b4, bpr, row, b, chunk);
            for j in 0..8 {
                let idx = chunk * 8 + j;
                let b4 = (w4 >> (j * 4)) & 0x0F;
                if prefix_bits <= 4 {
                    out[idx] = 4.0 * (b4 as f32 - 7.5) * scale;
                } else {
                    let b2_word = if idx < 16 { w2_0 } else { w2_1 };
                    let b2 = (b2_word >> ((idx % 16) * 2)) & 3;
                    if prefix_bits == 5 {
                        let u5 = (b4 << 1) | (b2 >> 1);
                        out[idx] = 2.0 * (u5 as f32 - 15.5) * scale;
                    } else {
                        let u6 = (b4 << 2) | b2;
                        out[idx] = (u6 as f32 - 31.5) * scale;
                    }
                }
            }
        }
        fwht_block32_inplace(out);
    }
    Ok(())
}

// ============================================================================
// 7. U8_H (8.25 bpw: Hadamard-Rotated INT8 + UE5M3 per-32)
// ============================================================================

/// Row-Quad 128-bit `U8_H` (`8.25 bpw`): signed `i8` (`-127..=127`) in FWHT-32 domain + `UE5M3` scale.
#[derive(Debug, Clone)]
pub struct RepackedU8H {
    pub rows: usize,
    pub cols: usize,
    pub padded_rows: usize,
    /// `8 * vec4<u32>` per Row-Quad per 32-weight block.
    pub qs: Vec<u32>,
    pub scales: Vec<u32>,
}

impl RepackedU8H {
    pub fn bits_per_weight(&self) -> f64 {
        (self.byte_len() as f64 * 8.0) / (self.rows * self.cols) as f64
    }

    pub fn byte_len(&self) -> usize {
        (self.qs.len() + self.scales.len()) * 4
    }
}

pub fn quantize_u8_h(weights: &[f32], rows: usize, cols: usize) -> Result<RepackedU8H> {
    quantize_u8_h_with_imatrix(weights, rows, cols, None)
}

pub fn quantize_u8_h_with_imatrix(
    weights: &[f32],
    rows: usize,
    cols: usize,
    imp: Option<&[f32]>,
) -> Result<RepackedU8H> {
    validate_quant_shape("u8_h", weights, rows, cols, 32)?;
    validate_imatrix("u8_h", cols, imp)?;
    let padded_rows = rows.div_ceil(4) * 4;
    let bpr = cols / 32;
    let mut rm_qs = vec![0u32; rows * bpr * 8];
    let mut raw_scales = vec![0u8; rows * bpr];

    rm_qs
        .par_chunks_mut(bpr * 8)
        .zip(raw_scales.par_chunks_mut(bpr))
        .enumerate()
        .for_each(|(row, (qs_row, sc_row))| {
            let src_row = &weights[row * cols..(row + 1) * cols];
            let mut buf = [0.0f32; 32];
            for b in 0..bpr {
                let orig = &src_row[b * 32..(b + 1) * 32];
                buf.copy_from_slice(orig);
                fwht_block32_inplace(&mut buf);

                let amax = buf.iter().fold(0.0f32, |m, &v| m.max(v.abs()));
                let mut s_byte = f32_to_ue5m3(amax / 127.0);
                if amax > 0.0 && ue5m3_to_f32(s_byte) * 127.0 < amax && s_byte < 255 {
                    s_byte += 1;
                }
                let s_eff = ue5m3_to_f32(s_byte);
                sc_row[b] = s_byte;

                let inv = if s_eff > 0.0 { 1.0 / s_eff } else { 0.0 };
                for chunk in 0..8 {
                    let mut word = 0u32;
                    for j in 0..4 {
                        let q = (buf[chunk * 4 + j] * inv).round().clamp(-127.0, 127.0) as i8;
                        word |= ((q as u8) as u32) << (j * 8);
                    }
                    qs_row[b * 8 + chunk] = word;
                }
            }
        });

    let qs = pack_i8_rowquad(&rm_qs, rows, bpr);
    let scales = pack_rowquad_ue5m3_scales(&raw_scales, rows, bpr);
    Ok(RepackedU8H {
        rows,
        cols,
        padded_rows,
        qs,
        scales,
    })
}

pub fn dequantize_u8_h_row(q: &RepackedU8H, row: usize, dst: &mut [f32]) -> Result<()> {
    if row >= q.rows || dst.len() != q.cols {
        return Err(CoreError::ShapeMismatch("u8_h row/col mismatch".into()));
    }
    let bpr = q.cols / 32;
    for b in 0..bpr {
        let scale = unpack_rowquad_ue5m3(&q.scales, bpr, row, b);
        let out = &mut dst[b * 32..(b + 1) * 32];
        for chunk in 0..8 {
            let word = unpack_i8_rowquad(&q.qs, bpr, row, b, chunk);
            for j in 0..4 {
                let qi = ((word >> (j * 8)) & 0xFF) as u8 as i8;
                out[chunk * 4 + j] = (qi as f32) * scale;
            }
        }
        fwht_block32_inplace(out);
    }
    Ok(())
}

// ============================================================================
// 8. U_XSH_TCQ (Quant Lab Hypothesis: Register-Only 3-Op XOR-Shift Trellis, 3.25 bpw)
// ============================================================================

/// Lookup-free 3-op XOR-shift trellis state decoder (0 SMEM, 0 `v_mul_lo_u32`).
///
/// Maps a 16-bit trellis window `state16` through a 3-instruction xorshift permutation and
/// Box-Muller-approximating central-limit sum of 4 uniform bytes in `[-1.732, +1.732]` -> `~N(0, 1)`.
#[inline]
pub fn decode_xsh_tcq_state(state16: u32) -> f32 {
    let mut z = (state16 & 0xFFFF) | ((state16 ^ 0xA55A) << 16);
    z ^= z << 13;
    z ^= z >> 17;
    z ^= z << 5;
    // Sum 4 centered 8-bit uniform variates -> Irwin-Hall(4) approx N(0, 1) with std=1.0
    // Each byte in 0..=255 centered at 127.5 has variance (256^2 - 1)/12 = 5461.25;
    // sum of 4 has variance 21845 -> std = 147.80.
    let b0 = (z & 0xFF) as i32;
    let b1 = ((z >> 8) & 0xFF) as i32;
    let b2 = ((z >> 16) & 0xFF) as i32;
    let b3 = ((z >> 24) & 0xFF) as i32;
    ((b0 + b1 + b2 + b3 - 510) as f32) * (1.0 / 147.80)
}

/// Quant Lab hypothesis format `U_XSH_TCQ` (`3.25 bpw`): 32-weight FWHT blocks encoded via
/// beam-Viterbi over a 16-bit sliding-window XOR-shift trellis (`3` bits/weight, 0 SMEM, 0 `v_mul_lo_u32`).
#[derive(Debug, Clone)]
pub struct RepackedUXshTcq {
    pub rows: usize,
    pub cols: usize,
    pub padded_rows: usize,
    /// `3` `u32` words per row per 32-weight block (`96` bits = 32 × 3-bit symbols, Row-Quad `[b][word][r]`).
    pub trellis_words: Vec<u32>,
    pub scales: Vec<u32>,
}

impl RepackedUXshTcq {
    pub fn bits_per_weight(&self) -> f64 {
        (self.byte_len() as f64 * 8.0) / (self.rows * self.cols) as f64
    }

    pub fn byte_len(&self) -> usize {
        (self.trellis_words.len() + self.scales.len()) * 4
    }
}

pub fn quantize_uxsh_tcq(weights: &[f32], rows: usize, cols: usize) -> Result<RepackedUXshTcq> {
    validate_quant_shape("u_xsh_tcq", weights, rows, cols, 32)?;
    let padded_rows = rows.div_ceil(4) * 4;
    let row_quads = padded_rows / 4;
    let bpr = cols / 32;
    let mut rm_words = vec![0u32; rows * bpr * 3];
    let mut raw_scales = vec![0u8; rows * bpr];

    const BEAM: usize = 32;
    rm_words
        .par_chunks_mut(bpr * 3)
        .zip(raw_scales.par_chunks_mut(bpr))
        .enumerate()
        .for_each(|(row, (w_row, sc_row))| {
            let src_row = &weights[row * cols..(row + 1) * cols];
            let mut buf = [0.0f32; 32];
            for b in 0..bpr {
                buf.copy_from_slice(&src_row[b * 32..(b + 1) * 32]);
                fwht_block32_inplace(&mut buf);
                let rms = (buf.iter().map(|&v| v * v).sum::<f32>() / 32.0)
                    .sqrt()
                    .max(1e-7);
                let s_byte = f32_to_ue5m3(rms);
                let s_eff = ue5m3_to_f32(s_byte).max(1e-7);
                sc_row[b] = s_byte;

                // Beam-Viterbi search over 3-bit symbols (state = ((prev << 3) | sym) & 0xFFFF)
                let mut beam: Vec<(f32, u16, [u8; 32])> = vec![(0.0, 0x1357u16, [0u8; 32])];
                for t in 0..32 {
                    let target = buf[t];
                    let mut cands: Vec<(f32, u16, [u8; 32])> = Vec::with_capacity(beam.len() * 8);
                    for &(cost, st, path) in &beam {
                        for sym in 0u8..8 {
                            let next_st = (st << 3) | (sym as u16);
                            let dec = decode_xsh_tcq_state(next_st as u32) * s_eff;
                            let diff = target - dec;
                            let mut npath = path;
                            npath[t] = sym;
                            cands.push((cost + diff * diff, next_st, npath));
                        }
                    }
                    cands.sort_by(|a, b| a.0.total_cmp(&b.0));
                    cands.truncate(BEAM);
                    beam = cands;
                }
                let best_path = beam[0].2;
                let mut p0 = 0u32;
                let mut p1 = 0u32;
                let mut p2 = 0u32;
                for (i, &sym) in best_path.iter().enumerate() {
                    let s = sym as u32;
                    p0 |= (s & 1) << i;
                    p1 |= ((s >> 1) & 1) << i;
                    p2 |= ((s >> 2) & 1) << i;
                }
                w_row[b * 3] = p0;
                w_row[b * 3 + 1] = p1;
                w_row[b * 3 + 2] = p2;
            }
        });

    let mut trellis_words = vec![0u32; row_quads * bpr * 12];
    for rq in 0..row_quads {
        for b in 0..bpr {
            for plane in 0..3 {
                let dst = ((rq * bpr + b) * 3 + plane) * 4;
                for r in 0..4 {
                    let row = rq * 4 + r;
                    if row < rows {
                        trellis_words[dst + r] = rm_words[(row * bpr + b) * 3 + plane];
                    }
                }
            }
        }
    }
    let scales = pack_rowquad_ue5m3_scales(&raw_scales, rows, bpr);
    Ok(RepackedUXshTcq {
        rows,
        cols,
        padded_rows,
        trellis_words,
        scales,
    })
}

pub fn dequantize_uxsh_tcq_row(q: &RepackedUXshTcq, row: usize, dst: &mut [f32]) -> Result<()> {
    if row >= q.rows || dst.len() != q.cols {
        return Err(CoreError::ShapeMismatch(
            "u_xsh_tcq row/col mismatch".into(),
        ));
    }
    let bpr = q.cols / 32;
    let rq = row / 4;
    let r = row % 4;
    for b in 0..bpr {
        let scale = unpack_rowquad_ue5m3(&q.scales, bpr, row, b);
        let base = (rq * bpr + b) * 12;
        let p0 = q.trellis_words[base + r];
        let p1 = q.trellis_words[base + 4 + r];
        let p2 = q.trellis_words[base + 8 + r];
        let out = &mut dst[b * 32..(b + 1) * 32];
        let mut st = 0x1357u32;
        for (i, slot) in out.iter_mut().enumerate() {
            let sym = ((p0 >> i) & 1) | (((p1 >> i) & 1) << 1) | (((p2 >> i) & 1) << 2);
            st = ((st << 3) | sym) & 0xFFFF;
            *slot = decode_xsh_tcq_state(st) * scale;
        }
        fwht_block32_inplace(out);
    }
    Ok(())
}

// ============================================================================
// 9. KV_Q3_H (3.25 bpw) and KV_Q2_H (2.25 bpw) — Fixed Lloyd-Max + UE5M3, Zero QJL
// ============================================================================

/// 8-centroid symmetric Gaussian Lloyd-Max codebook for `KV_Q3_H` (ordered `0..=7`).
pub const KV_Q3_CENTROIDS: [f32; 8] = [
    -2.1519, -1.3440, -0.7560, -0.2451, 0.2451, 0.7560, 1.3440, 2.1519,
];

/// 4-centroid symmetric Gaussian Lloyd-Max codebook for `KV_Q2_H` (ordered `0..=3`).
pub const KV_Q2_CENTROIDS: [f32; 4] = [-1.5104, -0.4528, 0.4528, 1.5104];

/// Quantize one `[head_dim]` KV row into Hadamard-rotated 3-bit Gaussian Lloyd-Max + `UE5M3` per-128.
///
/// Layout (`13 u32` = `52 B` per 128-dim head):
/// - First `hd.div_ceil(128)` `u32` words: 1 `UE5M3` scale byte per 128 elements.
/// - Followed by `(hd / 32) * 3` `u32` words: `[bp2, bp1, bp0]` per 32 elements.
pub fn quantize_kv_q3_h_row(src: &[f32]) -> Result<Vec<u32>> {
    let hd = src.len();
    if !hd.is_multiple_of(32) {
        return Err(CoreError::ShapeMismatch(format!(
            "kv_q3_h head_dim {hd} must be divisible by 32"
        )));
    }
    let n_blocks32 = hd / 32;
    let n_groups128 = hd.div_ceil(128);
    let scale_words = n_groups128.div_ceil(4);
    let mut out = vec![0u32; scale_words + n_blocks32 * 3];
    let mut rot = vec![0.0f32; hd];
    rot.copy_from_slice(src);
    for b in 0..n_blocks32 {
        fwht_block32_inplace(&mut rot[b * 32..(b + 1) * 32]);
    }
    for g in 0..n_groups128 {
        let start = g * 128;
        let end = (start + 128).min(hd);
        let len = (end - start) as f32;
        let rms = (rot[start..end].iter().map(|&v| v * v).sum::<f32>() / len).sqrt();
        let amax = rot[start..end].iter().fold(0.0f32, |m, &v| m.max(v.abs()));
        let s_byte = search_best_ue5m3_byte(rms, amax / 2.1519, |s| {
            let inv_s = if s > 0.0 { 1.0 / s } else { 0.0 };
            let mut e = 0.0f32;
            for &rv in &rot[start..end] {
                let v = rv * inv_s;
                let av = v.abs();
                let mag_idx = if av < (GAUSS_3BIT_MAGS[0] + GAUSS_3BIT_MAGS[1]) * 0.5 {
                    0
                } else if av < (GAUSS_3BIT_MAGS[1] + GAUSS_3BIT_MAGS[2]) * 0.5 {
                    1
                } else if av < (GAUSS_3BIT_MAGS[2] + GAUSS_3BIT_MAGS[3]) * 0.5 {
                    2
                } else {
                    3
                };
                let qv = if v >= 0.0 {
                    GAUSS_3BIT_MAGS[mag_idx] * s
                } else {
                    -GAUSS_3BIT_MAGS[mag_idx] * s
                };
                let d = qv - rv;
                e += d * d;
            }
            e
        });
        let s_eff = ue5m3_to_f32(s_byte);
        let inv = if s_eff > 0.0 { 1.0 / s_eff } else { 0.0 };
        out[g / 4] |= (s_byte as u32) << ((g % 4) * 8);

        let b_start = start / 32;
        let b_end = end / 32;
        for b in b_start..b_end {
            let mut bp2 = 0u32;
            let mut bp1 = 0u32;
            let mut bp0 = 0u32;
            for i in 0..32 {
                let v = rot[b * 32 + i] * inv;
                let sign_pos = v >= 0.0;
                let av = v.abs();
                let mag_idx = if av < (GAUSS_3BIT_MAGS[0] + GAUSS_3BIT_MAGS[1]) * 0.5 {
                    0u32
                } else if av < (GAUSS_3BIT_MAGS[1] + GAUSS_3BIT_MAGS[2]) * 0.5 {
                    1u32
                } else if av < (GAUSS_3BIT_MAGS[2] + GAUSS_3BIT_MAGS[3]) * 0.5 {
                    2u32
                } else {
                    3u32
                };
                let code = if sign_pos { 4 + mag_idx } else { 3 - mag_idx };
                bp2 |= ((code >> 2) & 1) << i;
                bp1 |= ((code >> 1) & 1) << i;
                bp0 |= (code & 1) << i;
            }
            let base = scale_words + b * 3;
            out[base] = bp2;
            out[base + 1] = bp1;
            out[base + 2] = bp0;
        }
    }
    Ok(out)
}

pub fn dequantize_kv_q3_h_row(words: &[u32], dst: &mut [f32]) -> Result<()> {
    let hd = dst.len();
    if !hd.is_multiple_of(32) {
        return Err(CoreError::ShapeMismatch("kv_q3_h head_dim mismatch".into()));
    }
    let n_blocks32 = hd / 32;
    let n_groups128 = hd.div_ceil(128);
    let scale_words = n_groups128.div_ceil(4);
    if words.len() < scale_words + n_blocks32 * 3 {
        return Err(CoreError::ShapeMismatch("kv_q3_h buffer too short".into()));
    }
    for b in 0..n_blocks32 {
        let g = b / 4;
        let s_byte = ((words[g / 4] >> ((g % 4) * 8)) & 0xFF) as u8;
        let scale = ue5m3_to_f32(s_byte);
        let base = scale_words + b * 3;
        let bp2 = words[base];
        let bp1 = words[base + 1];
        let bp0 = words[base + 2];
        let out = &mut dst[b * 32..(b + 1) * 32];
        for (i, slot) in out.iter_mut().enumerate() {
            let code = (((bp2 >> i) & 1) << 2) | (((bp1 >> i) & 1) << 1) | ((bp0 >> i) & 1);
            *slot = KV_Q3_CENTROIDS[code as usize] * scale;
        }
        fwht_block32_inplace(out);
    }
    Ok(())
}

/// Quantize one `[head_dim]` KV row into Hadamard-rotated 2-bit Gaussian Lloyd-Max + `UE5M3` per-128.
///
/// Layout (`9 u32` = `36 B` per 128-dim head).
pub fn quantize_kv_q2_h_row(src: &[f32]) -> Result<Vec<u32>> {
    let hd = src.len();
    if !hd.is_multiple_of(32) {
        return Err(CoreError::ShapeMismatch(format!(
            "kv_q2_h head_dim {hd} must be divisible by 32"
        )));
    }
    let n_blocks32 = hd / 32;
    let n_groups128 = hd.div_ceil(128);
    let scale_words = n_groups128.div_ceil(4);
    let mut out = vec![0u32; scale_words + n_blocks32 * 2];
    let mut rot = vec![0.0f32; hd];
    rot.copy_from_slice(src);
    for b in 0..n_blocks32 {
        fwht_block32_inplace(&mut rot[b * 32..(b + 1) * 32]);
    }
    for g in 0..n_groups128 {
        let start = g * 128;
        let end = (start + 128).min(hd);
        let len = (end - start) as f32;
        let rms = (rot[start..end].iter().map(|&v| v * v).sum::<f32>() / len).sqrt();
        let amax = rot[start..end].iter().fold(0.0f32, |m, &v| m.max(v.abs()));
        let s_byte = search_best_ue5m3_byte(rms, amax / 1.5104, |s| {
            let inv_s = if s > 0.0 { 1.0 / s } else { 0.0 };
            let mut e = 0.0f32;
            for &rv in &rot[start..end] {
                let v = rv * inv_s;
                let mag = if v.abs() >= GAUSS_2BIT_THRESH {
                    GAUSS_2BIT_MAGS[1]
                } else {
                    GAUSS_2BIT_MAGS[0]
                };
                let qv = if v >= 0.0 { mag * s } else { -mag * s };
                let d = qv - rv;
                e += d * d;
            }
            e
        });
        let s_eff = ue5m3_to_f32(s_byte);
        let inv = if s_eff > 0.0 { 1.0 / s_eff } else { 0.0 };
        out[g / 4] |= (s_byte as u32) << ((g % 4) * 8);

        let b_start = start / 32;
        let b_end = end / 32;
        for b in b_start..b_end {
            let mut bp1 = 0u32;
            let mut bp0 = 0u32;
            for i in 0..32 {
                let v = rot[b * 32 + i] * inv;
                let sign_pos = v >= 0.0;
                let outer = v.abs() >= GAUSS_2BIT_THRESH;
                let code = match (sign_pos, outer) {
                    (false, true) => 0u32,
                    (false, false) => 1u32,
                    (true, false) => 2u32,
                    (true, true) => 3u32,
                };
                bp1 |= ((code >> 1) & 1) << i;
                bp0 |= (code & 1) << i;
            }
            let base = scale_words + b * 2;
            out[base] = bp1;
            out[base + 1] = bp0;
        }
    }
    Ok(out)
}

pub fn dequantize_kv_q2_h_row(words: &[u32], dst: &mut [f32]) -> Result<()> {
    let hd = dst.len();
    if !hd.is_multiple_of(32) {
        return Err(CoreError::ShapeMismatch("kv_q2_h head_dim mismatch".into()));
    }
    let n_blocks32 = hd / 32;
    let n_groups128 = hd.div_ceil(128);
    let scale_words = n_groups128.div_ceil(4);
    if words.len() < scale_words + n_blocks32 * 2 {
        return Err(CoreError::ShapeMismatch("kv_q2_h buffer too short".into()));
    }
    for b in 0..n_blocks32 {
        let g = b / 4;
        let s_byte = ((words[g / 4] >> ((g % 4) * 8)) & 0xFF) as u8;
        let scale = ue5m3_to_f32(s_byte);
        let base = scale_words + b * 2;
        let bp1 = words[base];
        let bp0 = words[base + 1];
        let out = &mut dst[b * 32..(b + 1) * 32];
        for (i, slot) in out.iter_mut().enumerate() {
            let code = (((bp1 >> i) & 1) << 1) | ((bp0 >> i) & 1);
            *slot = KV_Q2_CENTROIDS[code as usize] * scale;
        }
        fwht_block32_inplace(out);
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::uma_quant::evaluate_quant_quality;

    #[test]
    fn canonical_v3_ladder_roundtrips_and_prefix_consistency() {
        let rows = 8usize;
        let cols = 256usize;
        let mut w = Vec::with_capacity(rows * cols);
        for i in 0..(rows * cols) {
            let base = ((i as f32) * 0.0173).sin() * 0.04 + ((i as f32) * 0.041).cos() * 0.02;
            w.push(if i % 97 == 11 { base * 10.0 } else { base });
        }
        let x: Vec<f32> = (0..cols).map(|c| ((c as f32) * 0.031).sin()).collect();
        let mut rec = vec![0.0f32; rows * cols];

        // U2_I8 (2.25 bpw) & U2_I8_64 (2.125 bpw)
        let u2 = quantize_u2_i8(&w, rows, cols).unwrap();
        assert!((u2.bits_per_weight() - 2.25).abs() < 1e-6);
        for r in 0..rows {
            dequantize_u2_i8_row(&u2, r, &mut rec[r * cols..(r + 1) * cols]).unwrap();
        }
        let m_u2 = evaluate_quant_quality(&w, &rec, &x, rows, cols);
        assert!(
            m_u2.output_cosine_sim >= 0.90,
            "u2_i8 cos={}",
            m_u2.output_cosine_sim
        );

        let u2_64 = quantize_u2_i8_64(&w, rows, cols).unwrap();
        assert!((u2_64.bits_per_weight() - 2.125).abs() < 1e-6);
        for r in 0..rows {
            dequantize_u2_i8_64_row(&u2_64, r, &mut rec[r * cols..(r + 1) * cols]).unwrap();
        }
        let m_u2_64 = evaluate_quant_quality(&w, &rec, &x, rows, cols);
        assert!(
            m_u2_64.output_cosine_sim >= 0.89,
            "u2_i8_64 cos={}",
            m_u2_64.output_cosine_sim
        );

        // U3_SLICED (3.25 bpw full & 2-bit prefix)
        let u3 = quantize_u3_sliced(&w, rows, cols).unwrap();
        assert!((u3.bits_per_weight() - 3.25).abs() < 1e-6);
        for r in 0..rows {
            dequantize_u3_sliced_row(&u3, r, &mut rec[r * cols..(r + 1) * cols], false).unwrap();
        }
        let m_u3 = evaluate_quant_quality(&w, &rec, &x, rows, cols);
        assert!(
            m_u3.output_cosine_sim >= 0.97,
            "u3_sliced full cos={}",
            m_u3.output_cosine_sim
        );
        for r in 0..rows {
            dequantize_u3_sliced_row(&u3, r, &mut rec[r * cols..(r + 1) * cols], true).unwrap();
        }
        let m_u3_p2 = evaluate_quant_quality(&w, &rec, &x, rows, cols);
        assert!(
            m_u3_p2.output_cosine_sim >= 0.88,
            "u3_sliced 2b prefix cos={}",
            m_u3_p2.output_cosine_sim
        );

        // U_SPQ3_LDLQ
        let spq = quantize_uspq3_ldlq(&w, rows, cols).unwrap();
        for r in 0..rows {
            dequantize_uspq3_ldlq_row(&spq, r, &mut rec[r * cols..(r + 1) * cols]).unwrap();
        }
        let m_spq = evaluate_quant_quality(&w, &rec, &x, rows, cols);
        assert!(
            m_spq.weight_sqnr_db > m_u3.weight_sqnr_db,
            "uspq3_ldlq SQNR {} <= u3_sliced {}",
            m_spq.weight_sqnr_db,
            m_u3.weight_sqnr_db
        );

        // U_RES24 (4.50 bpw full & 2.25 bpw draft)
        let res24 = quantize_ures24(&w, rows, cols).unwrap();
        assert!((res24.full_bits_per_weight() - 4.50).abs() < 1e-6);
        assert!((res24.draft_bits_per_weight() - 2.25).abs() < 1e-6);
        for r in 0..rows {
            dequantize_ures24_row(&res24, r, &mut rec[r * cols..(r + 1) * cols], true).unwrap();
        }
        let m_res_d = evaluate_quant_quality(&w, &rec, &x, rows, cols);
        assert!(m_res_d.output_cosine_sim >= 0.90);
        for r in 0..rows {
            dequantize_ures24_row(&res24, r, &mut rec[r * cols..(r + 1) * cols], false).unwrap();
        }
        let m_res_f = evaluate_quant_quality(&w, &rec, &x, rows, cols);
        assert!(
            m_res_f.weight_sqnr_db >= 19.0,
            "ures24 full SQNR {}",
            m_res_f.weight_sqnr_db
        );

        // U_PROG45 (5.25 bpw full & 4-bit prefix)
        let p45 = quantize_uprog45(&w, rows, cols).unwrap();
        assert!((p45.bits_per_weight() - 5.25).abs() < 1e-6);
        for r in 0..rows {
            dequantize_uprog45_row(&p45, r, &mut rec[r * cols..(r + 1) * cols], true).unwrap();
        }
        let m_p45_4 = evaluate_quant_quality(&w, &rec, &x, rows, cols);
        assert!(
            m_p45_4.output_cosine_sim >= 0.995,
            "uprog45 4b cos {}",
            m_p45_4.output_cosine_sim
        );
        for r in 0..rows {
            dequantize_uprog45_row(&p45, r, &mut rec[r * cols..(r + 1) * cols], false).unwrap();
        }
        let m_p45_5 = evaluate_quant_quality(&w, &rec, &x, rows, cols);
        assert!(
            m_p45_5.output_cosine_sim >= 0.998,
            "uprog45 5b cos {}",
            m_p45_5.output_cosine_sim
        );
        assert!(m_p45_5.weight_sqnr_db > m_p45_4.weight_sqnr_db + 5.0);

        // U_PROG46 (6.25 bpw -> 4b, 5b, 6b views)
        let p46 = quantize_uprog46(&w, rows, cols).unwrap();
        assert!((p46.bits_per_weight() - 6.25).abs() < 1e-6);
        let mut prev_sqnr = 0.0f64;
        for (bits, min_cos) in [(4u8, 0.995), (5u8, 0.998), (6u8, 0.999)] {
            for r in 0..rows {
                dequantize_uprog46_row(&p46, r, &mut rec[r * cols..(r + 1) * cols], bits).unwrap();
            }
            let m = evaluate_quant_quality(&w, &rec, &x, rows, cols);
            assert!(
                m.output_cosine_sim >= min_cos,
                "uprog46 {bits}b cos {} < {min_cos}",
                m.output_cosine_sim
            );
            assert!(
                m.weight_sqnr_db > prev_sqnr,
                "uprog46 {bits}b SQNR non-monotonic"
            );
            prev_sqnr = m.weight_sqnr_db;
        }

        // Verify Gaussian SQNR ladder matches theoretical bounds on normal weights
        let mut rng = 0x517CC1B727220A95u64;
        let mut next_u01 = || -> f32 {
            rng = rng.wrapping_add(0x9E37_79B9_7F4A_7C15);
            let mut z = rng;
            z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
            z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
            z ^= z >> 31;
            (((z >> 40) as f32) + 0.5) / 16_777_216.0f32
        };
        let mut wg = vec![0.0f32; rows * cols];
        for chunk in wg.as_chunks_mut::<2>().0 {
            let u1 = next_u01().clamp(1e-6, 1.0 - 1e-6);
            let u2 = next_u01();
            let r = (-2.0 * u1.ln()).sqrt() * 0.02;
            let th = std::f32::consts::TAU * u2;
            chunk[0] = r * th.cos();
            chunk[1] = r * th.sin();
        }
        let g45 = quantize_uprog45(&wg, rows, cols).unwrap();
        for r in 0..rows {
            dequantize_uprog45_row(&g45, r, &mut rec[r * cols..(r + 1) * cols], false).unwrap();
        }
        let mg45 = evaluate_quant_quality(&wg, &rec, &x, rows, cols);
        assert!(
            mg45.weight_sqnr_db >= 25.0,
            "gaussian uprog45 SQNR {}",
            mg45.weight_sqnr_db
        );

        let g46 = quantize_uprog46(&wg, rows, cols).unwrap();
        for r in 0..rows {
            dequantize_uprog46_row(&g46, r, &mut rec[r * cols..(r + 1) * cols], 6).unwrap();
        }
        let mg46 = evaluate_quant_quality(&wg, &rec, &x, rows, cols);
        assert!(
            mg46.weight_sqnr_db >= 31.0,
            "gaussian uprog46 SQNR {}",
            mg46.weight_sqnr_db
        );

        // U8_H (8.25 bpw) on Gaussian & outlier weights
        let g8h = quantize_u8_h(&wg, rows, cols).unwrap();
        for r in 0..rows {
            dequantize_u8_h_row(&g8h, r, &mut rec[r * cols..(r + 1) * cols]).unwrap();
        }
        let mg8 = evaluate_quant_quality(&wg, &rec, &x, rows, cols);
        assert!(
            mg8.weight_sqnr_db >= 39.0,
            "gaussian u8_h SQNR {}",
            mg8.weight_sqnr_db
        );

        let u8h = quantize_u8_h(&w, rows, cols).unwrap();
        assert!((u8h.bits_per_weight() - 8.25).abs() < 1e-6);
        for r in 0..rows {
            dequantize_u8_h_row(&u8h, r, &mut rec[r * cols..(r + 1) * cols]).unwrap();
        }
        let m_u8 = evaluate_quant_quality(&w, &rec, &x, rows, cols);
        assert!(
            m_u8.weight_sqnr_db >= 34.0,
            "u8_h SQNR {}",
            m_u8.weight_sqnr_db
        );
        assert!(
            m_u8.output_cosine_sim >= 0.9998,
            "u8_h cos {}",
            m_u8.output_cosine_sim
        );

        // U_XSH_TCQ (3.25 bpw Quant Lab hypothesis)
        let xsh = quantize_uxsh_tcq(&w, rows, cols).unwrap();
        assert!((xsh.bits_per_weight() - 3.25).abs() < 1e-6);
        for r in 0..rows {
            dequantize_uxsh_tcq_row(&xsh, r, &mut rec[r * cols..(r + 1) * cols]).unwrap();
        }
        let m_xsh = evaluate_quant_quality(&w, &rec, &x, rows, cols);
        assert!(
            m_xsh.output_cosine_sim >= 0.94,
            "u_xsh_tcq cos={}",
            m_xsh.output_cosine_sim
        );

        // KV_Q3_H and KV_Q2_H on realistic pseudo-normal 128-dim KV activations
        let kv_src = &wg[..128];
        let kv3 = quantize_kv_q3_h_row(kv_src).unwrap();
        assert_eq!(kv3.len(), 13);
        let mut kv3_rec = vec![0.0f32; 128];
        dequantize_kv_q3_h_row(&kv3, &mut kv3_rec).unwrap();
        let ref_e: f32 = kv_src.iter().map(|v| v * v).sum();
        let err3: f32 = kv_src
            .iter()
            .zip(kv3_rec.iter())
            .map(|(a, b)| (a - b) * (a - b))
            .sum();
        assert!(err3 / ref_e < 0.05, "kv_q3_h rel err {}", err3 / ref_e);

        let kv2 = quantize_kv_q2_h_row(kv_src).unwrap();
        assert_eq!(kv2.len(), 9);
        let mut kv2_rec = vec![0.0f32; 128];
        dequantize_kv_q2_h_row(&kv2, &mut kv2_rec).unwrap();
        let err2: f32 = kv_src
            .iter()
            .zip(kv2_rec.iter())
            .map(|(a, b)| (a - b) * (a - b))
            .sum();
        assert!(err2 / ref_e < 0.16, "kv_q2_h rel err {}", err2 / ref_e);
    }
}
