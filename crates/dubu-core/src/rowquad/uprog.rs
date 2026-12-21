use crate::dtype::{CoreError, Result};

#[allow(unused_imports)]
use super::kv_quant::*;
#[allow(unused_imports)]
use super::u2_u3::*;
#[allow(unused_imports)]
use super::*;

// Hack 5: U_PROG24 (Self-Speculative Progressive 2+2-Bit Quantization)
// ============================================================================

/// Progressive 2+2-bit Hadamard quantization (`U_PROG24`).
///
/// - **Plane A (`plane_hi` + `scales`)**: 2-bit MSBs + UE5M3 scale = **2.25 bpw** (fast draft path!).
/// - **Plane B (`plane_lo`)**: 2-bit LSBs = **2.00 bpw** (refinement path!).
/// - **Combined**: Exact 4-bit mid-riser symmetric quantization `(q - 7.5) * scale` = **4.25 bpw**!
#[derive(Debug, Clone)]
pub struct RepackedUProg24 {
    pub rows: usize,
    pub cols: usize,
    pub padded_rows: usize,
    /// `2 u32` words per 32-weight block holding 2-bit MSBs (`q_hi in 0..4`).
    pub plane_hi: Vec<u32>,
    /// `2 u32` words per 32-weight block holding 2-bit LSBs (`q_lo in 0..4`).
    pub plane_lo: Vec<u32>,
    pub scales: Vec<u32>,
}

impl RepackedUProg24 {
    pub fn draft_bits_per_weight(&self) -> f64 {
        let bytes = (self.plane_hi.len() + self.scales.len()) * 4;
        (bytes as f64 * 8.0) / (self.rows * self.cols) as f64
    }

    pub fn full_bits_per_weight(&self) -> f64 {
        let bytes = (self.plane_hi.len() + self.plane_lo.len() + self.scales.len()) * 4;
        (bytes as f64 * 8.0) / (self.rows * self.cols) as f64
    }

    pub fn draft_byte_len(&self) -> usize {
        (self.plane_hi.len() + self.scales.len()) * 4
    }

    pub fn full_byte_len(&self) -> usize {
        (self.plane_hi.len() + self.plane_lo.len() + self.scales.len()) * 4
    }
}

pub fn quantize_uprog24(weights: &[f32], rows: usize, cols: usize) -> Result<RepackedUProg24> {
    quantize_uprog24_with_imatrix(weights, rows, cols, None)
}

/// Quantize weights into progressive 4-bit FWHT planes (`plane_hi` + `plane_lo`),
/// optionally weighting block-scale selection by column importance `imp`.
pub fn quantize_uprog24_with_imatrix(
    weights: &[f32],
    rows: usize,
    cols: usize,
    imp: Option<&[f32]>,
) -> Result<RepackedUProg24> {
    validate_quant_shape("uprog24", weights, rows, cols, 32)?;
    if let Some(im) = imp
        && im.len() != cols
    {
        return Err(CoreError::ShapeMismatch(format!(
            "uprog24 imatrix length {} != cols {cols}",
            im.len()
        )));
    }
    let padded_rows = rows.div_ceil(4) * 4;
    let blocks_per_row = cols / 32;
    let mut plane_hi = vec![0u32; padded_rows * blocks_per_row * 2];
    let mut plane_lo = vec![0u32; padded_rows * blocks_per_row * 2];
    let mut raw_scales = vec![0u8; rows * blocks_per_row];

    plane_hi[..rows * blocks_per_row * 2]
        .par_chunks_mut(blocks_per_row * 2)
        .zip(plane_lo[..rows * blocks_per_row * 2].par_chunks_mut(blocks_per_row * 2))
        .zip(raw_scales.par_chunks_mut(blocks_per_row))
        .enumerate()
        .for_each(|(row, ((hi_row, lo_row), sc_row))| {
            let src_row = &weights[row * cols..(row + 1) * cols];
            let mut buf = [0.0f32; 32];
            for b in 0..blocks_per_row {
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
                let best_s = search_best_ue5m3_byte(rms * 0.29, amax / 7.5, |s| {
                    block32_symmetric_q_err(orig, &buf, s, 7.5, 15.0, imp_blk)
                });
                let s_eff = ue5m3_to_f32(best_s);
                sc_row[b] = best_s;
                let inv = if s_eff > 0.0 { 1.0 / s_eff } else { 0.0 };

                let mut q_idx = [0u8; 32];
                for i in 0..32 {
                    q_idx[i] = (buf[i] * inv + 7.5).round().clamp(0.0, 15.0) as u8;
                }
                if let Some(im32) = imp_blk {
                    refine_fwht_block32_with_imatrix(
                        orig,
                        im32,
                        s_eff,
                        &UPROG24_LEVELS,
                        &mut q_idx,
                    );
                }

                let mut w_hi0 = 0u32;
                let mut w_hi1 = 0u32;
                let mut w_lo0 = 0u32;
                let mut w_lo1 = 0u32;
                for i in 0..16 {
                    let q0 = q_idx[i] as u32;
                    let q1 = q_idx[i + 16] as u32;
                    w_hi0 |= (q0 >> 2) << (i * 2);
                    w_hi1 |= (q1 >> 2) << (i * 2);
                    w_lo0 |= (q0 & 3) << (i * 2);
                    w_lo1 |= (q1 & 3) << (i * 2);
                }
                hi_row[b * 2] = w_hi0;
                hi_row[b * 2 + 1] = w_hi1;
                lo_row[b * 2] = w_lo0;
                lo_row[b * 2 + 1] = w_lo1;
            }
        });

    let scales = pack_rowquad_ue5m3_scales(&raw_scales, rows, blocks_per_row);
    Ok(RepackedUProg24 {
        rows,
        cols,
        padded_rows,
        plane_hi,
        plane_lo,
        scales,
    })
}

pub fn dequantize_uprog24_row(
    q: &RepackedUProg24,
    row: usize,
    dst: &mut [f32],
    draft_only: bool,
) -> Result<()> {
    if row >= q.rows || dst.len() != q.cols {
        return Err(CoreError::ShapeMismatch("uprog24 row/col mismatch".into()));
    }
    let blocks_per_row = q.cols / 32;
    for b in 0..blocks_per_row {
        let scale = unpack_rowquad_ue5m3(&q.scales, blocks_per_row, row, b);
        let base = (row * blocks_per_row + b) * 2;
        let hi0 = q.plane_hi[base];
        let hi1 = q.plane_hi[base + 1];
        let lo0 = q.plane_lo[base];
        let lo1 = q.plane_lo[base + 1];
        let out = &mut dst[b * 32..(b + 1) * 32];
        for i in 0..16 {
            let h0 = (hi0 >> (i * 2)) & 3;
            let h1 = (hi1 >> (i * 2)) & 3;
            if draft_only {
                // Conditional expectation of the 4 sub-levels inside each 2-bit bin: (4*h + 1.5) - 7.5 = 4*h - 6.0
                out[i] = ((h0 as f32) * 4.0 - 6.0) * scale;
                out[i + 16] = ((h1 as f32) * 4.0 - 6.0) * scale;
            } else {
                let q0 = (h0 << 2) | ((lo0 >> (i * 2)) & 3);
                let q1 = (h1 << 2) | ((lo1 >> (i * 2)) & 3);
                out[i] = (q0 as f32 - 7.5) * scale;
                out[i + 16] = (q1 as f32 - 7.5) * scale;
            }
        }
        fwht_block32_inplace(out);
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
