use crate::dtype::{CoreError, Result};

#[allow(unused_imports)]
use super::kv_quant::*;
#[allow(unused_imports)]
use super::uprog::*;
#[allow(unused_imports)]
use super::*;

// ============================================================================
// Row-Quad 128-bit vec4<u32> Planar SoA Formats (canonical unversioned ladder)
// ============================================================================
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
pub(super) fn encode_b2_block32(q_idx: &[u8; 32], shift_right: u32) -> [u32; 2] {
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
pub(super) fn encode_b1_block32(q_idx: &[u8; 32], shift_right: u32) -> u32 {
    let mut w = 0u32;
    for (i, &q) in q_idx.iter().enumerate() {
        w |= (((q as u32) >> shift_right) & 1) << i;
    }
    w
}

#[inline]
pub(super) fn encode_b4_block32(q_idx: &[u8; 32], shift_right: u32) -> [u32; 4] {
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

pub(super) const U2_I8_LEVELS: [f32; 4] = [-1.5, -0.5, 0.5, 1.5];

pub(super) const U3_SLICED_LEVELS: [f32; 8] = [-3.5, -2.5, -1.5, -0.5, 0.5, 1.5, 2.5, 3.5];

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
