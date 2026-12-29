use crate::core::rowquad::{
    RepackedU2I8, RepackedU3Sliced, RepackedUProg24, RepackedUProg45, RepackedUProg46,
    RepackedUSpq3Ldlq, SPQ3_LDLQ_OUTLIERS_PER_ROW, f32_to_bf16_bits, fwht_block32_inplace,
    pack_b1_rowquad, pack_b2_rowquad, pack_b4_rowquad, pack_rowquad_ue5m3_scales,
    search_best_ue5m3_byte, ue5m3_to_f32,
};
use crate::core::{
    DType, GsqConfig, HessianArchive, HessianMatrix, ImatrixTable, SHARD_SSD_ALIGN, ShardWriter,
    StorageTier, dequantize_row, f32_to_f16_bits, quantize_q8_0_row, quantize_u2_i8_64_gsq,
    quantize_u2_i8_64_with_imatrix, quantize_u2_i8_block_ldlq, quantize_u2_i8_block32_diag_ldlq,
    quantize_u2_i8_gsq, quantize_u2_i8_gsq_hessian, quantize_u2_i8_with_imatrix,
    quantize_u3_sliced_block_ldlq, quantize_u3_sliced_block32_diag_ldlq, quantize_u3_sliced_gsq,
    quantize_u3_sliced_gsq_hessian, quantize_u3_sliced_with_imatrix, quantize_u8_h_with_imatrix,
    quantize_uprog24_block_ldlq, quantize_uprog24_block32_diag_ldlq, quantize_uprog24_gsq,
    quantize_uprog24_gsq_hessian, quantize_uprog24_with_imatrix, quantize_uprog45_block_ldlq,
    quantize_uprog45_block32_diag_ldlq, quantize_uprog45_gsq, quantize_uprog45_gsq_hessian,
    quantize_uprog45_with_imatrix, quantize_uprog46_block_ldlq, quantize_uprog46_block32_diag_ldlq,
    quantize_uprog46_gsq, quantize_uprog46_gsq_hessian, quantize_uprog46_with_imatrix,
    quantize_ures24_with_imatrix, quantize_uspq3_ldlq_block_ldlq,
    quantize_uspq3_ldlq_block32_diag_ldlq, quantize_uspq3_ldlq_gsq,
    quantize_uspq3_ldlq_gsq_hessian, quantize_uspq3_ldlq_with_imatrix, repack_q8_0_multi_bytes,
};
use crate::gguf::GgufFile;
use anyhow::{Result, bail};
use half::{bf16, f16};

use super::calibrate::Block32RotatedHessian;
use super::gguf::*;
use super::*;

#[inline]
pub(super) fn e8m0_scale(sb: u8) -> f32 {
    if sb == 255 {
        0.0
    } else if sb == 0 {
        f32::from_bits(0x0040_0000)
    } else {
        f32::from_bits((sb as u32) << 23)
    }
}

pub(super) fn decode_float_bytes(dtype: &str, bytes: &[u8], name: &str) -> Result<Vec<f32>> {
    Ok(match dtype {
        "F32" => bytes
            .par_chunks_exact(4)
            .map(|c| f32::from_le_bytes([c[0], c[1], c[2], c[3]]))
            .collect(),
        "BF16" => bytes
            .par_chunks_exact(2)
            .map(|c| bf16::from_le_bytes([c[0], c[1]]).to_f32())
            .collect(),
        "F16" => bytes
            .par_chunks_exact(2)
            .map(|c| f16::from_le_bytes([c[0], c[1]]).to_f32())
            .collect(),
        other => bail!("unsupported float dtype {other} for {name}"),
    })
}

pub(super) fn unpack_int4_i32_matrix(
    packed_bytes: &[u8],
    rows: usize,
    packed_cols: usize,
    scale_dtype: &str,
    scale_bytes: &[u8],
    scale_cols: usize,
) -> Result<Vec<f32>> {
    let cols = packed_cols * 8;
    let expected_packed = rows * packed_cols * 4;
    if packed_bytes.len() != expected_packed {
        bail!(
            "INT4 packed byte length mismatch: got {}, expected {expected_packed}",
            packed_bytes.len()
        );
    }
    if scale_cols == 0 || !cols.is_multiple_of(scale_cols) {
        bail!("INT4 invalid scale_cols {scale_cols} for cols {cols}");
    }
    let group_size = cols / scale_cols;
    let scales = decode_float_bytes(scale_dtype, scale_bytes, "int4_scale")?;
    if scales.len() != rows * scale_cols {
        bail!(
            "INT4 scale length mismatch: got {}, expected {}",
            scales.len(),
            rows * scale_cols
        );
    }
    let mut out = vec![0.0f32; rows * cols];
    let row_packed_bytes = packed_cols * 4;
    out.par_chunks_mut(cols).enumerate().for_each(|(r, dst)| {
        let p_row = &packed_bytes[r * row_packed_bytes..(r + 1) * row_packed_bytes];
        let s_row = &scales[r * scale_cols..(r + 1) * scale_cols];
        for p in 0..packed_cols {
            let word = u32::from_le_bytes([
                p_row[p * 4],
                p_row[p * 4 + 1],
                p_row[p * 4 + 2],
                p_row[p * 4 + 3],
            ]);
            for k in 0..8 {
                let c = p * 8 + k;
                let q = (((word >> (4 * k)) & 0xF) as i32 - 8) as f32;
                dst[c] = q * s_row[c / group_size];
            }
        }
    });
    Ok(out)
}

pub(super) fn dequant_linear_bytes(
    w_name: &str,
    w_meta: &StTensorMeta,
    w_bytes: &[u8],
    scale_opt: Option<&(StTensorMeta, Vec<u8>)>,
) -> Result<(usize, usize, Vec<f32>)> {
    if w_meta.shape.len() != 2 {
        bail!(
            "expected 2D tensor for {w_name}, got shape {:?}",
            w_meta.shape
        );
    }
    if w_meta.dtype == "F8_E4M3"
        && let Some((s_meta, s_bytes)) = scale_opt
    {
        let rows = w_meta.shape[0];
        let cols = w_meta.shape[1];
        let (s_rows, s_cols) = if s_meta.shape.len() == 2 {
            (s_meta.shape[0].max(1), s_meta.shape[1].max(1))
        } else {
            (
                rows.max(1),
                s_meta.shape.first().copied().unwrap_or(1).max(1),
            )
        };
        let r_grp = if !rows.is_multiple_of(s_rows) && s_rows == rows.div_ceil(128) {
            128
        } else {
            rows.div_ceil(s_rows).max(1)
        };
        let c_grp = if !cols.is_multiple_of(s_cols) && s_cols == cols.div_ceil(128) {
            128
        } else {
            cols.div_ceil(s_cols).max(1)
        };
        let mut out = vec![0.0f32; rows * cols];
        if matches!(s_meta.dtype.as_str(), "F32" | "BF16" | "F16") {
            let scales = decode_float_bytes(&s_meta.dtype, s_bytes, &format!("{w_name}.scale"))?;
            if scales.len() < s_rows * s_cols {
                bail!(
                    "FP8 scale length mismatch for {w_name}: got {}, expected {}",
                    scales.len(),
                    s_rows * s_cols
                );
            }
            out.par_chunks_mut(cols).enumerate().for_each(|(r, dst)| {
                let wr = &w_bytes[r * cols..(r + 1) * cols];
                let sr = &scales[(r / r_grp) * s_cols..][..s_cols];
                for (c, dv) in dst.iter_mut().enumerate() {
                    *dv = fp8_e4m3fn_to_f32(wr[c]) * sr[c / c_grp];
                }
            });
        } else {
            out.par_chunks_mut(cols).enumerate().for_each(|(r, dst)| {
                let wr = &w_bytes[r * cols..(r + 1) * cols];
                let sr = &s_bytes[(r / r_grp) * s_cols..][..s_cols];
                for (c, dv) in dst.iter_mut().enumerate() {
                    *dv = fp8_e4m3fn_to_f32(wr[c]) * e8m0_scale(sr[c / c_grp]);
                }
            });
        }
        return Ok((rows, cols, out));
    }

    if (w_meta.dtype == "I8" || w_meta.dtype == "U8")
        && let Some((s_meta, s_bytes)) = scale_opt
    {
        // MXFP4 packed E2M1 nibbles (low = even col, high = odd col) matching convert.py FP4_TABLE.
        const FP4_LUT: [f32; 16] = [
            0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0, 0.0, -0.5, -1.0, -1.5, -2.0, -3.0, -4.0, -6.0,
        ];
        let rows = w_meta.shape[0];
        let half_cols = w_meta.shape[1];
        let cols = half_cols * 2;
        let (s_rows, s_cols) = if s_meta.shape.len() == 2 {
            (s_meta.shape[0].max(1), s_meta.shape[1].max(1))
        } else {
            (rows.max(1), (cols / 32).max(1))
        };
        let r_grp = rows.div_ceil(s_rows).max(1);
        let c_grp = cols.div_ceil(s_cols).max(1);
        let mut out = vec![0.0f32; rows * cols];
        out.par_chunks_mut(cols).enumerate().for_each(|(r, dst)| {
            let pr = &w_bytes[r * half_cols..(r + 1) * half_cols];
            let sr = &s_bytes[(r / r_grp) * s_cols..][..s_cols];
            for j in 0..half_cols {
                let b = pr[j];
                let s0 = e8m0_scale(sr[(2 * j) / c_grp]);
                let s1 = e8m0_scale(sr[(2 * j + 1) / c_grp]);
                dst[2 * j] = FP4_LUT[(b & 0x0F) as usize] * s0;
                dst[2 * j + 1] = FP4_LUT[((b >> 4) & 0x0F) as usize] * s1;
            }
        });
        return Ok((rows, cols, out));
    }

    let rows = w_meta.shape[0];
    let cols = w_meta.shape[1];
    let out = decode_float_bytes(&w_meta.dtype, w_bytes, w_name)?;
    Ok((rows, cols, out))
}

pub(super) type EncodedPlanes = (usize, Vec<(&'static str, Vec<u8>)>);

/// Condition a diagonal importance vector around its robust median so extreme activation spikes
/// cannot cause float32 FWHT cancellation or singular 32x32 Hessians in BlockLDLQ / GSQ while
/// still preserving up to 32x per-channel outlier emphasis.
pub(super) fn condition_importance_diag(imp: &[f32]) -> Vec<f32> {
    let mut pos: Vec<f32> = imp
        .iter()
        .copied()
        .filter(|v| v.is_finite() && *v > 0.0)
        .collect();
    if pos.is_empty() {
        return vec![1.0f32; imp.len()];
    }
    pos.sort_by(f32::total_cmp);
    let median = pos[pos.len() / 2].max(1e-12);
    let inv_med = 1.0 / median;
    imp.iter()
        .map(|&v| {
            if !v.is_finite() || v <= 0.0 {
                0.1
            } else {
                (v * inv_med).clamp(0.1, 32.0)
            }
        })
        .collect()
}

#[inline]
fn quad_form_32(h_b: &[f32; 1024], e: &[f32; 32]) -> f32 {
    let mut total = 0.0f32;
    for k in 0..32 {
        let row = &h_b[k * 32..(k + 1) * 32];
        let mut dot = 0.0f32;
        for m in 0..32 {
            dot += row[m] * e[m];
        }
        total += e[k] * dot;
    }
    total
}

/// Factor a conditioned symmetric `32 x 32` block `H_b = U * diag(D) * U^T` (reverse upper-LDL)
/// for forward-column LDLQ error feedback inside each 32-element FWHT block.
fn factor_block32_upper_u(h_b: &[f32; 1024]) -> [f32; 1024] {
    let mut diag_mean = 0.0f64;
    for i in 0..32 {
        diag_mean += (h_b[i * 32 + i] as f64).max(0.0);
    }
    diag_mean = (diag_mean / 32.0).max(1e-8);

    for attempt in 0..6 {
        let damp = diag_mean * (1e-4 * 10.0f64.powi(attempt));
        let mut a = [0.0f64; 1024];
        for i in 0..1024 {
            a[i] = h_b[i] as f64;
        }
        for i in 0..32 {
            a[i * 32 + i] += damp;
        }
        let mut u = [0.0f64; 1024];
        let mut d = [0.0f64; 32];
        let mut ok = true;
        for k in (0..32).rev() {
            let mut sum_d = 0.0f64;
            for m in (k + 1)..32 {
                let u_km = u[k * 32 + m];
                sum_d += u_km * u_km * d[m];
            }
            let dk = a[k * 32 + k] - sum_d;
            if !dk.is_finite() || dk <= 1e-10 * diag_mean {
                ok = false;
                break;
            }
            d[k] = dk;
            u[k * 32 + k] = 1.0;
            let inv_dk = 1.0 / dk;
            for i in 0..k {
                let mut sum = 0.0f64;
                for m in (k + 1)..32 {
                    sum += u[i * 32 + m] * u[k * 32 + m] * d[m];
                }
                u[i * 32 + k] = (a[i * 32 + k] - sum) * inv_dk;
            }
        }
        if ok {
            let mut out = [0.0f32; 1024];
            for i in 0..1024 {
                out[i] = u[i] as f32;
            }
            return out;
        }
    }

    let mut eye = [0.0f32; 1024];
    for i in 0..32 {
        eye[i * 32 + i] = 1.0;
    }
    eye
}

/// Quantize a single 32-element FWHT-rotated weight block using exact empirical `32 x 32`
/// rotated Hessian `h_b` and upper-LDL factor `u_b`:
/// 1. Hessian-weighted `UE5M3` scale search,
/// 2. Intra-block LDLQ error feedback (guarded against RTN),
/// 3. Exact `cd_sweeps` coordinate-descent passes strictly reducing `e^T H_b e`,
/// 4. Exact E2E-QP `UE5M3` scale polish (`±2` steps).
#[allow(clippy::too_many_arguments)]
fn quantize_rot_block32_with_hessian(
    w_rot: &[f32; 32],
    h_b: &[f32; 1024],
    u_b: &[f32; 1024],
    half_offset: f32,
    max_code: u8,
    rms_scale_mult: f32,
    cd_sweeps: usize,
) -> (u8, [u8; 32]) {
    let max_code_f = max_code as f32;
    let mut sum_sq = 0.0f32;
    let mut amax = 0.0f32;
    for &v in w_rot {
        sum_sq += v * v;
        amax = amax.max(v.abs());
    }
    let rms = (sum_sq / 32.0).sqrt();
    let s_byte = search_best_ue5m3_byte(rms * rms_scale_mult, amax / half_offset, |s| {
        let inv_s = if s > 0.0 { 1.0 / s } else { 0.0 };
        let mut e = [0.0f32; 32];
        for k in 0..32 {
            let q = (w_rot[k] * inv_s + half_offset)
                .round()
                .clamp(0.0, max_code_f);
            e[k] = (q - half_offset) * s - w_rot[k];
        }
        quad_form_32(h_b, &e)
    });
    let mut best_s_byte = s_byte;
    let s_eff = ue5m3_to_f32(best_s_byte);
    let inv_s = if s_eff > 0.0 { 1.0 / s_eff } else { 0.0 };

    // Intra-block LDLQ forward error feedback + RTN baseline guard.
    let mut q_ldlq = [0u8; 32];
    let mut q_rtn = [0u8; 32];
    let mut err_fb = [0.0f32; 32];
    let mut e_ldlq = [0.0f32; 32];
    let mut e_rtn = [0.0f32; 32];
    for k in 0..32 {
        let qr = (w_rot[k] * inv_s + half_offset)
            .round()
            .clamp(0.0, max_code_f) as u8;
        q_rtn[k] = qr;
        e_rtn[k] = (qr as f32 - half_offset) * s_eff - w_rot[k];

        let mut fb = 0.0f32;
        for i in 0..k {
            fb += err_fb[i] * u_b[i * 32 + k];
        }
        let target = w_rot[k] + fb;
        let ql = (target * inv_s + half_offset)
            .round()
            .clamp(0.0, max_code_f) as u8;
        q_ldlq[k] = ql;
        let w_hat = (ql as f32 - half_offset) * s_eff;
        err_fb[k] = w_rot[k] - w_hat;
        e_ldlq[k] = w_hat - w_rot[k];
    }

    let (mut q_blk, mut e_cur) = if quad_form_32(h_b, &e_ldlq) <= quad_form_32(h_b, &e_rtn) {
        (q_ldlq, e_ldlq)
    } else {
        (q_rtn, e_rtn)
    };

    // Exact block-32 rotated Hessian coordinate descent (strictly monotonic decrease in e^T H_b e).
    if s_eff > 0.0 && cd_sweeps > 0 {
        let mut grad = [0.0f32; 32];
        for k in 0..32 {
            let row = &h_b[k * 32..(k + 1) * 32];
            let mut g = 0.0f32;
            for m in 0..32 {
                g += row[m] * e_cur[m];
            }
            grad[k] = g;
        }
        let s2 = s_eff * s_eff;
        for _sweep in 0..cd_sweeps {
            let mut improved = false;
            for k in 0..32 {
                let h_kk = h_b[k * 32 + k];
                let gk = grad[k];
                let cur_q = q_blk[k];
                let mut best_dq = 0i8;
                let mut best_de = -1e-9 * h_kk * s2;
                if cur_q > 0 {
                    let de = -2.0 * s_eff * gk + s2 * h_kk;
                    if de < best_de {
                        best_de = de;
                        best_dq = -1;
                    }
                }
                if cur_q < max_code {
                    let de = 2.0 * s_eff * gk + s2 * h_kk;
                    if de < best_de {
                        best_dq = 1;
                    }
                }
                if best_dq != 0 {
                    let delta = (best_dq as f32) * s_eff;
                    q_blk[k] = ((cur_q as i16) + (best_dq as i16)) as u8;
                    e_cur[k] += delta;
                    let row = &h_b[k * 32..(k + 1) * 32];
                    for j in 0..32 {
                        grad[j] += delta * row[j];
                    }
                    improved = true;
                }
            }
            if !improved {
                break;
            }
        }
    }

    // Exact E2E-QP UE5M3 scale polish (±2 steps) minimizing e^T H_b e for frozen codes q_blk.
    if best_s_byte > 0 {
        let orig_s_byte = best_s_byte;
        let lo = best_s_byte.saturating_sub(2).max(8);
        let hi = best_s_byte.saturating_add(2);
        let mut best_loss = quad_form_32(h_b, &e_cur);
        for cand in lo..=hi {
            if cand == best_s_byte {
                continue;
            }
            let s = ue5m3_to_f32(cand);
            let mut e_cand = [0.0f32; 32];
            for k in 0..32 {
                e_cand[k] = (q_blk[k] as f32 - half_offset) * s - w_rot[k];
            }
            let loss = quad_form_32(h_b, &e_cand);
            if loss < best_loss {
                best_loss = loss;
                best_s_byte = cand;
            }
        }
        // If scale polish found a tighter UE5M3 step, run one follow-up exact Hessian CD sweep
        // at the polished scale to jointly lower e^T H_b e further.
        if best_s_byte != orig_s_byte && cd_sweeps > 0 {
            let s_new = ue5m3_to_f32(best_s_byte);
            let s2 = s_new * s_new;
            for k in 0..32 {
                e_cur[k] = (q_blk[k] as f32 - half_offset) * s_new - w_rot[k];
            }
            let mut grad = [0.0f32; 32];
            for k in 0..32 {
                let row = &h_b[k * 32..(k + 1) * 32];
                let mut g = 0.0f32;
                for m in 0..32 {
                    g += row[m] * e_cur[m];
                }
                grad[k] = g;
            }
            for k in 0..32 {
                let h_kk = h_b[k * 32 + k];
                let gk = grad[k];
                let cur_q = q_blk[k];
                let mut best_dq = 0i8;
                let mut best_de = -1e-9 * h_kk * s2;
                if cur_q > 0 {
                    let de = -2.0 * s_new * gk + s2 * h_kk;
                    if de < best_de {
                        best_de = de;
                        best_dq = -1;
                    }
                }
                if cur_q < max_code {
                    let de = 2.0 * s_new * gk + s2 * h_kk;
                    if de < best_de {
                        best_dq = 1;
                    }
                }
                if best_dq != 0 {
                    let delta = (best_dq as f32) * s_new;
                    q_blk[k] = ((cur_q as i16) + (best_dq as i16)) as u8;
                    e_cur[k] += delta;
                    let row = &h_b[k * 32..(k + 1) * 32];
                    for j in 0..32 {
                        grad[j] += delta * row[j];
                    }
                }
            }
        }
    }

    (best_s_byte, q_blk)
}

#[inline]
fn encode_b1_block32(q: &[u8; 32], shift: u8) -> u32 {
    let mut w = 0u32;
    for (i, &qv) in q.iter().enumerate() {
        w |= (((qv >> shift) & 1) as u32) << i;
    }
    w
}

#[inline]
fn encode_b2_block32(q: &[u8; 32], shift: u8) -> [u32; 2] {
    let mut w0 = 0u32;
    let mut w1 = 0u32;
    for i in 0..16 {
        w0 |= (((q[i] >> shift) & 3) as u32) << (i * 2);
        w1 |= (((q[i + 16] >> shift) & 3) as u32) << (i * 2);
    }
    [w0, w1]
}

#[inline]
fn encode_b4_block32(q: &[u8; 32], shift: u8) -> [u32; 4] {
    let mut out = [0u32; 4];
    for (chunk, word) in out.iter_mut().enumerate() {
        let mut w = 0u32;
        for j in 0..8 {
            w |= (((q[chunk * 8 + j] >> shift) & 0x0F) as u32) << (j * 4);
        }
        *word = w;
    }
    out
}

fn prepare_block32_factors(h: &Block32RotatedHessian) -> (Vec<[f32; 1024]>, Vec<[f32; 1024]>) {
    let bpr = h.n_blocks();
    let h_blocks: Vec<[f32; 1024]> = (0..bpr).map(|b| h.expand_block_f32(b)).collect();
    let u_blocks: Vec<[f32; 1024]> = h_blocks.iter().map(factor_block32_upper_u).collect();
    (h_blocks, u_blocks)
}

pub(crate) fn quantize_uprog24_block32_hessian(
    weights: &[f32],
    rows: usize,
    cols: usize,
    h: &Block32RotatedHessian,
) -> Result<RepackedUProg24> {
    if h.cols != cols || !cols.is_multiple_of(32) || weights.len() != rows * cols {
        bail!(
            "uprog24 block32_hessian shape mismatch: weights=({rows},{cols}), h_cols={}",
            h.cols
        );
    }
    let (h_blocks, u_blocks) = prepare_block32_factors(h);
    let padded_rows = rows.div_ceil(4) * 4;
    let bpr = cols / 32;
    let mut plane_hi = vec![0u32; padded_rows * bpr * 2];
    let mut plane_lo = vec![0u32; padded_rows * bpr * 2];
    let mut raw_scales = vec![0u8; rows * bpr];

    plane_hi[..rows * bpr * 2]
        .par_chunks_mut(bpr * 2)
        .zip(plane_lo[..rows * bpr * 2].par_chunks_mut(bpr * 2))
        .zip(raw_scales.par_chunks_mut(bpr))
        .enumerate()
        .for_each(|(row, ((hi_row, lo_row), sc_row))| {
            let src_row = &weights[row * cols..(row + 1) * cols];
            let mut w_rot = [0.0f32; 32];
            for b in 0..bpr {
                w_rot.copy_from_slice(&src_row[b * 32..(b + 1) * 32]);
                fwht_block32_inplace(&mut w_rot);
                let (sb, q_blk) = quantize_rot_block32_with_hessian(
                    &w_rot,
                    &h_blocks[b],
                    &u_blocks[b],
                    7.5,
                    15,
                    0.29,
                    3,
                );
                sc_row[b] = sb;
                let hi = encode_b2_block32(&q_blk, 2);
                let lo = encode_b2_block32(&q_blk, 0);
                hi_row[b * 2] = hi[0];
                hi_row[b * 2 + 1] = hi[1];
                lo_row[b * 2] = lo[0];
                lo_row[b * 2 + 1] = lo[1];
            }
        });

    let scales = pack_rowquad_ue5m3_scales(&raw_scales, rows, bpr);
    Ok(RepackedUProg24 {
        rows,
        cols,
        padded_rows,
        plane_hi,
        plane_lo,
        scales,
    })
}

pub(crate) fn quantize_uprog45_block32_hessian(
    weights: &[f32],
    rows: usize,
    cols: usize,
    h: &Block32RotatedHessian,
) -> Result<RepackedUProg45> {
    if h.cols != cols || !cols.is_multiple_of(32) || weights.len() != rows * cols {
        bail!(
            "uprog45 block32_hessian shape mismatch: weights=({rows},{cols}), h_cols={}",
            h.cols
        );
    }
    let (h_blocks, u_blocks) = prepare_block32_factors(h);
    let padded_rows = rows.div_ceil(4) * 4;
    let bpr = cols / 32;
    let mut rm_b4 = vec![0u32; rows * bpr * 4];
    let mut rm_b1 = vec![0u32; rows * bpr];
    let mut raw_scales = vec![0u8; rows * bpr];

    rm_b4
        .par_chunks_mut(bpr * 4)
        .zip(rm_b1.par_chunks_mut(bpr))
        .zip(raw_scales.par_chunks_mut(bpr))
        .enumerate()
        .for_each(|(row, ((b4_row, b1_row), sc_row))| {
            let src_row = &weights[row * cols..(row + 1) * cols];
            let mut w_rot = [0.0f32; 32];
            for b in 0..bpr {
                w_rot.copy_from_slice(&src_row[b * 32..(b + 1) * 32]);
                fwht_block32_inplace(&mut w_rot);
                let (sb, q_blk) = quantize_rot_block32_with_hessian(
                    &w_rot,
                    &h_blocks[b],
                    &u_blocks[b],
                    15.5,
                    31,
                    0.145,
                    3,
                );
                sc_row[b] = sb;
                let w4 = encode_b4_block32(&q_blk, 1);
                b4_row[b * 4..b * 4 + 4].copy_from_slice(&w4);
                b1_row[b] = encode_b1_block32(&q_blk, 0);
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

pub(crate) fn quantize_uprog46_block32_hessian(
    weights: &[f32],
    rows: usize,
    cols: usize,
    h: &Block32RotatedHessian,
) -> Result<RepackedUProg46> {
    if h.cols != cols || !cols.is_multiple_of(32) || weights.len() != rows * cols {
        bail!(
            "uprog46 block32_hessian shape mismatch: weights=({rows},{cols}), h_cols={}",
            h.cols
        );
    }
    let (h_blocks, u_blocks) = prepare_block32_factors(h);
    let padded_rows = rows.div_ceil(4) * 4;
    let bpr = cols / 32;
    let mut rm_b4 = vec![0u32; rows * bpr * 4];
    let mut rm_b2 = vec![0u32; rows * bpr * 2];
    let mut raw_scales = vec![0u8; rows * bpr];

    rm_b4
        .par_chunks_mut(bpr * 4)
        .zip(rm_b2.par_chunks_mut(bpr * 2))
        .zip(raw_scales.par_chunks_mut(bpr))
        .enumerate()
        .for_each(|(row, ((b4_row, b2_row), sc_row))| {
            let src_row = &weights[row * cols..(row + 1) * cols];
            let mut w_rot = [0.0f32; 32];
            for b in 0..bpr {
                w_rot.copy_from_slice(&src_row[b * 32..(b + 1) * 32]);
                fwht_block32_inplace(&mut w_rot);
                let (sb, q_blk) = quantize_rot_block32_with_hessian(
                    &w_rot,
                    &h_blocks[b],
                    &u_blocks[b],
                    31.5,
                    63,
                    0.0725,
                    3,
                );
                sc_row[b] = sb;
                let w4 = encode_b4_block32(&q_blk, 2);
                let w2 = encode_b2_block32(&q_blk, 0);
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

pub(crate) fn quantize_u3_sliced_block32_hessian(
    weights: &[f32],
    rows: usize,
    cols: usize,
    h: &Block32RotatedHessian,
) -> Result<RepackedU3Sliced> {
    if h.cols != cols || !cols.is_multiple_of(32) || weights.len() != rows * cols {
        bail!(
            "u3_sliced block32_hessian shape mismatch: weights=({rows},{cols}), h_cols={}",
            h.cols
        );
    }
    let (h_blocks, u_blocks) = prepare_block32_factors(h);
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
            let mut w_rot = [0.0f32; 32];
            for b in 0..bpr {
                w_rot.copy_from_slice(&src_row[b * 32..(b + 1) * 32]);
                fwht_block32_inplace(&mut w_rot);
                let (sb, q_blk) = quantize_rot_block32_with_hessian(
                    &w_rot,
                    &h_blocks[b],
                    &u_blocks[b],
                    3.5,
                    7,
                    0.586,
                    4,
                );
                sc_row[b] = sb;
                let w2 = encode_b2_block32(&q_blk, 1);
                b2_row[b * 2] = w2[0];
                b2_row[b * 2 + 1] = w2[1];
                b1_row[b] = encode_b1_block32(&q_blk, 0);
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

pub(crate) fn quantize_uspq3_ldlq_block32_hessian(
    weights: &[f32],
    rows: usize,
    cols: usize,
    h: &Block32RotatedHessian,
) -> Result<RepackedUSpq3Ldlq> {
    if cols > 65535 || h.cols != cols || !cols.is_multiple_of(32) || weights.len() != rows * cols {
        bail!(
            "uspq3_ldlq block32_hessian shape mismatch: weights=({rows},{cols}), h_cols={}",
            h.cols
        );
    }
    let (h_blocks, u_blocks) = prepare_block32_factors(h);
    let padded_rows = rows.div_ceil(4) * 4;
    let bpr = cols / 32;
    let k_keep = SPQ3_LDLQ_OUTLIERS_PER_ROW.min(cols);

    // Precompute rotated Hessian diagonal for Hessian-weighted outlier selection.
    let mut h_diag = vec![1.0f32; cols];
    for b in 0..bpr {
        for k in 0..32 {
            h_diag[b * 32 + k] = h_blocks[b][k * 32 + k].max(1e-6);
        }
    }

    let mut rm_b2 = vec![0u32; rows * bpr * 2];
    let mut rm_b1 = vec![0u32; rows * bpr];
    let mut raw_scales = vec![0u8; rows * bpr];
    let mut outliers = vec![0u32; padded_rows * SPQ3_LDLQ_OUTLIERS_PER_ROW];

    rm_b2
        .par_chunks_mut(bpr * 2)
        .zip(rm_b1.par_chunks_mut(bpr))
        .zip(raw_scales.par_chunks_mut(bpr))
        .zip(
            outliers[..rows * SPQ3_LDLQ_OUTLIERS_PER_ROW]
                .par_chunks_mut(SPQ3_LDLQ_OUTLIERS_PER_ROW),
        )
        .enumerate()
        .for_each(|(row, (((b2_row, b1_row), sc_row), out_row))| {
            let src_row = &weights[row * cols..(row + 1) * cols];
            let mut w_rot_orig = src_row.to_vec();
            for b in 0..bpr {
                fwht_block32_inplace(&mut w_rot_orig[b * 32..(b + 1) * 32]);
            }

            // Pick top-16 rotated columns by Hessian-weighted energy `h_diag[c] * w_rot[c]^2`.
            let mut top_idx: Vec<usize> = (0..cols).collect();
            top_idx.select_nth_unstable_by(k_keep - 1, |&a, &b| {
                let wa = h_diag[a] * w_rot_orig[a] * w_rot_orig[a];
                let wb = h_diag[b] * w_rot_orig[b] * w_rot_orig[b];
                wb.total_cmp(&wa)
            });
            let mut chosen = top_idx[..k_keep].to_vec();
            chosen.sort_unstable();

            let mut w_rot_scrubbed = w_rot_orig.clone();
            for &c in &chosen {
                w_rot_scrubbed[c] = 0.0;
            }

            let mut dense_rot = vec![0.0f32; cols];
            let mut blk = [0.0f32; 32];
            for b in 0..bpr {
                blk.copy_from_slice(&w_rot_scrubbed[b * 32..(b + 1) * 32]);
                let (sb, q_blk) = quantize_rot_block32_with_hessian(
                    &blk,
                    &h_blocks[b],
                    &u_blocks[b],
                    3.5,
                    7,
                    0.586,
                    4,
                );
                sc_row[b] = sb;
                let s_eff = ue5m3_to_f32(sb);
                for k in 0..32 {
                    dense_rot[b * 32 + k] = (q_blk[k] as f32 - 3.5) * s_eff;
                }
                let w2 = encode_b2_block32(&q_blk, 1);
                b2_row[b * 2] = w2[0];
                b2_row[b * 2 + 1] = w2[1];
                b1_row[b] = encode_b1_block32(&q_blk, 0);
            }

            for (slot, &c) in chosen.iter().enumerate() {
                let delta = w_rot_orig[c] - dense_rot[c];
                let bf_bits = f32_to_bf16_bits(delta) as u32;
                out_row[slot] = (c as u32) | (bf_bits << 16);
            }
        });

    let plane_b2 = pack_b2_rowquad(&rm_b2, rows, bpr);
    let plane_b1 = pack_b1_rowquad(&rm_b1, rows, bpr);
    let scales = pack_rowquad_ue5m3_scales(&raw_scales, rows, bpr);
    Ok(RepackedUSpq3Ldlq {
        dense: RepackedU3Sliced {
            rows,
            cols,
            padded_rows,
            plane_b2,
            plane_b1,
            scales,
        },
        outliers,
    })
}

pub(crate) fn quantize_u2_i8_block32_hessian(
    weights: &[f32],
    rows: usize,
    cols: usize,
    h: &Block32RotatedHessian,
) -> Result<RepackedU2I8> {
    if h.cols != cols || !cols.is_multiple_of(32) || weights.len() != rows * cols {
        bail!(
            "u2_i8 block32_hessian shape mismatch: weights=({rows},{cols}), h_cols={}",
            h.cols
        );
    }
    let (h_blocks, u_blocks) = prepare_block32_factors(h);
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
            let mut w_rot = [0.0f32; 32];
            for b in 0..bpr {
                w_rot.copy_from_slice(&src_row[b * 32..(b + 1) * 32]);
                fwht_block32_inplace(&mut w_rot);
                let (sb, q_blk) = quantize_rot_block32_with_hessian(
                    &w_rot,
                    &h_blocks[b],
                    &u_blocks[b],
                    1.5,
                    3,
                    0.996,
                    4,
                );
                sc_row[b] = sb;
                let w2 = encode_b2_block32(&q_blk, 0);
                b2_row[b * 2] = w2[0];
                b2_row[b * 2 + 1] = w2[1];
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

pub(super) fn encode_plane_matrix(
    weights: &[f32],
    rows: usize,
    cols: usize,
    dtype: DType,
    imp: Option<&[f32]>,
    hessian: Option<&HessianMatrix>,
) -> Result<EncodedPlanes> {
    encode_plane_matrix_with_block32(weights, rows, cols, dtype, imp, hessian, None)
}

pub(super) fn encode_plane_matrix_with_block32(
    weights: &[f32],
    rows: usize,
    cols: usize,
    dtype: DType,
    imp: Option<&[f32]>,
    hessian: Option<&HessianMatrix>,
    block32_hessian: Option<&Block32RotatedHessian>,
) -> Result<EncodedPlanes> {
    let conditioned_imp = imp.map(condition_importance_diag);
    let imp = conditioned_imp.as_deref();
    let gsq_cfg = GsqConfig::default();
    let b32 = block32_hessian.filter(|h| h.cols == cols && cols.is_multiple_of(32));
    Ok(match dtype {
        DType::Q8_0 => {
            if !cols.is_multiple_of(32) {
                bail!("Q8_0 requires cols divisible by 32, got {cols}");
            }
            let row_chunks: Vec<Vec<u8>> = weights
                .par_chunks_exact(cols)
                .map(quantize_q8_0_row)
                .collect::<std::result::Result<Vec<_>, _>>()?;
            let flat_size: usize = row_chunks.iter().map(|v| v.len()).sum();
            let mut raw = Vec::with_capacity(flat_size);
            for rc in row_chunks {
                raw.extend_from_slice(&rc);
            }
            let rep = repack_q8_0_multi_bytes(&[(&raw, rows)], cols, false)?;
            (
                rows,
                vec![
                    ("qs", bytemuck::cast_slice(&rep.qs).to_vec()),
                    ("scales", bytemuck::cast_slice(&rep.scales).to_vec()),
                ],
            )
        }
        DType::DQ4 => {
            let rep = if use_gsq_for(DType::DQ4, cols) {
                if let Some(h) = hessian {
                    quantize_uprog24_gsq_hessian(weights, rows, cols, h, &gsq_cfg)?
                } else if let Some(hb) = b32 {
                    quantize_uprog24_block32_hessian(weights, rows, cols, hb)?
                } else {
                    quantize_uprog24_gsq(weights, rows, cols, imp, &gsq_cfg)?
                }
            } else if use_block_ldlq_or_e2e_qp_for(DType::DQ4, cols) {
                if let Some(h) = hessian {
                    quantize_uprog24_block_ldlq(weights, rows, cols, h, true)?
                } else if let Some(hb) = b32 {
                    quantize_uprog24_block32_hessian(weights, rows, cols, hb)?
                } else {
                    quantize_uprog24_block32_diag_ldlq(weights, rows, cols, imp, true)?
                }
            } else {
                quantize_uprog24_with_imatrix(weights, rows, cols, imp)?
            };
            (
                rep.padded_rows,
                vec![
                    ("plane_hi", bytemuck::cast_slice(&rep.plane_hi).to_vec()),
                    ("plane_lo", bytemuck::cast_slice(&rep.plane_lo).to_vec()),
                    ("scales", bytemuck::cast_slice(&rep.scales).to_vec()),
                ],
            )
        }
        DType::DQ2 => {
            let rep = if use_gsq_for(DType::DQ2, cols) {
                if let Some(h) = hessian {
                    quantize_u2_i8_gsq_hessian(weights, rows, cols, h, &gsq_cfg)?
                } else if let Some(hb) = b32 {
                    quantize_u2_i8_block32_hessian(weights, rows, cols, hb)?
                } else {
                    quantize_u2_i8_gsq(weights, rows, cols, imp, &gsq_cfg)?
                }
            } else if use_block_ldlq_or_e2e_qp_for(DType::DQ2, cols) {
                if let Some(h) = hessian {
                    quantize_u2_i8_block_ldlq(weights, rows, cols, h, true)?
                } else if let Some(hb) = b32 {
                    quantize_u2_i8_block32_hessian(weights, rows, cols, hb)?
                } else {
                    quantize_u2_i8_block32_diag_ldlq(weights, rows, cols, imp, true)?
                }
            } else {
                quantize_u2_i8_with_imatrix(weights, rows, cols, imp)?
            };
            (
                rep.padded_rows,
                vec![
                    ("plane_b2", bytemuck::cast_slice(&rep.plane_b2).to_vec()),
                    ("scales", bytemuck::cast_slice(&rep.scales).to_vec()),
                ],
            )
        }
        DType::DQ2_64 => {
            let rep = if use_gsq_for(DType::DQ2_64, cols) && cols.is_multiple_of(64) {
                quantize_u2_i8_64_gsq(weights, rows, cols, imp, &gsq_cfg)?
            } else {
                quantize_u2_i8_64_with_imatrix(weights, rows, cols, imp)?
            };
            (
                rep.padded_rows,
                vec![
                    ("plane_b2", bytemuck::cast_slice(&rep.plane_b2).to_vec()),
                    ("scales", bytemuck::cast_slice(&rep.scales).to_vec()),
                ],
            )
        }
        DType::DQ3 => {
            let rep = if use_gsq_for(DType::DQ3, cols) {
                if let Some(h) = hessian {
                    quantize_u3_sliced_gsq_hessian(weights, rows, cols, h, &gsq_cfg)?
                } else if let Some(hb) = b32 {
                    quantize_u3_sliced_block32_hessian(weights, rows, cols, hb)?
                } else {
                    quantize_u3_sliced_gsq(weights, rows, cols, imp, &gsq_cfg)?
                }
            } else if use_block_ldlq_or_e2e_qp_for(DType::DQ3, cols) {
                if let Some(h) = hessian {
                    quantize_u3_sliced_block_ldlq(weights, rows, cols, h, true)?
                } else if let Some(hb) = b32 {
                    quantize_u3_sliced_block32_hessian(weights, rows, cols, hb)?
                } else {
                    quantize_u3_sliced_block32_diag_ldlq(weights, rows, cols, imp, true)?
                }
            } else {
                quantize_u3_sliced_with_imatrix(weights, rows, cols, imp)?
            };
            (
                rep.padded_rows,
                vec![
                    ("plane_b2", bytemuck::cast_slice(&rep.plane_b2).to_vec()),
                    ("plane_b1", bytemuck::cast_slice(&rep.plane_b1).to_vec()),
                    ("scales", bytemuck::cast_slice(&rep.scales).to_vec()),
                ],
            )
        }
        DType::DQ3X => {
            let rep = if use_gsq_for(DType::DQ3X, cols) {
                if let Some(h) = hessian {
                    quantize_uspq3_ldlq_gsq_hessian(weights, rows, cols, h, &gsq_cfg)?
                } else if let Some(hb) = b32 {
                    quantize_uspq3_ldlq_block32_hessian(weights, rows, cols, hb)?
                } else {
                    quantize_uspq3_ldlq_gsq(weights, rows, cols, imp, &gsq_cfg)?
                }
            } else if use_block_ldlq_or_e2e_qp_for(DType::DQ3X, cols) {
                if let Some(h) = hessian {
                    quantize_uspq3_ldlq_block_ldlq(weights, rows, cols, h, true)?
                } else if let Some(hb) = b32 {
                    quantize_uspq3_ldlq_block32_hessian(weights, rows, cols, hb)?
                } else {
                    quantize_uspq3_ldlq_block32_diag_ldlq(weights, rows, cols, imp, true)?
                }
            } else {
                quantize_uspq3_ldlq_with_imatrix(weights, rows, cols, imp)?
            };
            (
                rep.dense.padded_rows,
                vec![
                    (
                        "plane_b2",
                        bytemuck::cast_slice(&rep.dense.plane_b2).to_vec(),
                    ),
                    (
                        "plane_b1",
                        bytemuck::cast_slice(&rep.dense.plane_b1).to_vec(),
                    ),
                    ("scales", bytemuck::cast_slice(&rep.dense.scales).to_vec()),
                    ("outliers", bytemuck::cast_slice(&rep.outliers).to_vec()),
                ],
            )
        }
        DType::DQ4R => {
            let rep = quantize_ures24_with_imatrix(weights, rows, cols, imp)?;
            (
                rep.padded_rows,
                vec![
                    ("plane_base", bytemuck::cast_slice(&rep.plane_base).to_vec()),
                    (
                        "scales_base",
                        bytemuck::cast_slice(&rep.scales_base).to_vec(),
                    ),
                    ("plane_res", bytemuck::cast_slice(&rep.plane_res).to_vec()),
                    ("scales_res", bytemuck::cast_slice(&rep.scales_res).to_vec()),
                ],
            )
        }
        DType::DQ5 => {
            let rep = if use_gsq_for(DType::DQ5, cols) {
                if let Some(h) = hessian {
                    quantize_uprog45_gsq_hessian(weights, rows, cols, h, &gsq_cfg)?
                } else if let Some(hb) = b32 {
                    quantize_uprog45_block32_hessian(weights, rows, cols, hb)?
                } else {
                    quantize_uprog45_gsq(weights, rows, cols, imp, &gsq_cfg)?
                }
            } else if use_block_ldlq_or_e2e_qp_for(DType::DQ5, cols) {
                if let Some(h) = hessian {
                    quantize_uprog45_block_ldlq(weights, rows, cols, h, true)?
                } else if let Some(hb) = b32 {
                    quantize_uprog45_block32_hessian(weights, rows, cols, hb)?
                } else {
                    quantize_uprog45_block32_diag_ldlq(weights, rows, cols, imp, true)?
                }
            } else {
                quantize_uprog45_with_imatrix(weights, rows, cols, imp)?
            };
            (
                rep.padded_rows,
                vec![
                    ("plane_b4", bytemuck::cast_slice(&rep.plane_b4).to_vec()),
                    ("plane_b1", bytemuck::cast_slice(&rep.plane_b1).to_vec()),
                    ("scales", bytemuck::cast_slice(&rep.scales).to_vec()),
                ],
            )
        }
        DType::DQ6 => {
            let rep = if use_gsq_for(DType::DQ6, cols) {
                if let Some(h) = hessian {
                    quantize_uprog46_gsq_hessian(weights, rows, cols, h, &gsq_cfg)?
                } else if let Some(hb) = b32 {
                    quantize_uprog46_block32_hessian(weights, rows, cols, hb)?
                } else {
                    quantize_uprog46_gsq(weights, rows, cols, imp, &gsq_cfg)?
                }
            } else if use_block_ldlq_or_e2e_qp_for(DType::DQ6, cols) {
                if let Some(h) = hessian {
                    quantize_uprog46_block_ldlq(weights, rows, cols, h, true)?
                } else if let Some(hb) = b32 {
                    quantize_uprog46_block32_hessian(weights, rows, cols, hb)?
                } else {
                    quantize_uprog46_block32_diag_ldlq(weights, rows, cols, imp, true)?
                }
            } else {
                quantize_uprog46_with_imatrix(weights, rows, cols, imp)?
            };
            (
                rep.padded_rows,
                vec![
                    ("plane_b4", bytemuck::cast_slice(&rep.plane_b4).to_vec()),
                    ("plane_b2", bytemuck::cast_slice(&rep.plane_b2).to_vec()),
                    ("scales", bytemuck::cast_slice(&rep.scales).to_vec()),
                ],
            )
        }
        DType::DQ8 => {
            let rep = quantize_u8_h_with_imatrix(weights, rows, cols, imp)?;
            (
                rep.padded_rows,
                vec![
                    ("qs", bytemuck::cast_slice(&rep.qs).to_vec()),
                    ("scales", bytemuck::cast_slice(&rep.scales).to_vec()),
                ],
            )
        }
        DType::BF16 => {
            let mut bytes = Vec::with_capacity(weights.len() * 2);
            for &v in weights {
                bytes.extend_from_slice(&bf16::from_f32(v).to_le_bytes());
            }
            (rows, vec![("data", bytes)])
        }
        DType::F16 => {
            let mut bytes = Vec::with_capacity(weights.len() * 2);
            for &v in weights {
                bytes.extend_from_slice(&f32_to_f16_bits(v).to_le_bytes());
            }
            (rows, vec![("data", bytes)])
        }
        DType::F32 => (rows, vec![("data", bytemuck::cast_slice(weights).to_vec())]),
        other => bail!("encode_plane_matrix does not support target dtype {other:?}"),
    })
}

pub(super) fn slice_cols(
    weights: &[f32],
    rows: usize,
    total_cols: usize,
    c0: usize,
    c_len: usize,
) -> Vec<f32> {
    let mut out = vec![0.0f32; rows * c_len];
    out.par_chunks_mut(c_len).enumerate().for_each(|(r, dst)| {
        let src = &weights[r * total_cols + c0..r * total_cols + c0 + c_len];
        dst.copy_from_slice(src);
    });
    out
}

pub(super) fn safe_2d_dtype(dt: DType, rows: usize, cols: usize) -> DType {
    match dt {
        DType::DQ4
        | DType::DQ2
        | DType::DQ3
        | DType::DQ3X
        | DType::DQ4R
        | DType::DQ5
        | DType::DQ6
        | DType::DQ8 => {
            if rows >= 4 && cols.is_multiple_of(32) {
                dt
            } else {
                DType::BF16
            }
        }
        DType::DQ2_64 => {
            if rows >= 4 && cols.is_multiple_of(64) {
                dt
            } else if rows >= 4 && cols.is_multiple_of(32) {
                DType::DQ2
            } else {
                DType::BF16
            }
        }
        DType::Q8_0 => {
            if cols.is_multiple_of(32) {
                DType::Q8_0
            } else {
                DType::BF16
            }
        }
        other => other,
    }
}

pub(super) fn repack_q8_0_rows(
    src_dt: DType,
    src_chunk: &[u8],
    src_row_bytes: usize,
    n_r: usize,
    cols: usize,
    col_start: usize,
    shard_cols: usize,
) -> Result<crate::core::repack::RepackedQ8_0Bytes> {
    if src_dt == DType::Q8_0 && col_start == 0 && shard_cols == cols {
        return Ok(repack_q8_0_multi_bytes(&[(src_chunk, n_r)], cols, false)?);
    }
    if src_dt == DType::Q8_0 && col_start.is_multiple_of(32) && shard_cols.is_multiple_of(32) {
        let blk_off = (col_start / 32) * 34;
        let blk_len = (shard_cols / 32) * 34;
        let mut flat = Vec::with_capacity(n_r * blk_len);
        for r in 0..n_r {
            let row_off = r * src_row_bytes + blk_off;
            flat.extend_from_slice(&src_chunk[row_off..row_off + blk_len]);
        }
        return Ok(repack_q8_0_multi_bytes(&[(&flat, n_r)], shard_cols, false)?);
    }
    let row_chunks: Vec<Vec<u8>> = (0..n_r)
        .into_par_iter()
        .map(|r| -> Result<Vec<u8>> {
            let mut f32_row = vec![0.0f32; cols];
            dequantize_row(
                src_dt,
                &src_chunk[r * src_row_bytes..(r + 1) * src_row_bytes],
                &mut f32_row,
            )?;
            Ok(quantize_q8_0_row(
                &f32_row[col_start..col_start + shard_cols],
            )?)
        })
        .collect::<Result<Vec<_>>>()?;
    let mut flat = Vec::with_capacity(row_chunks.iter().map(|v| v.len()).sum());
    for rc in row_chunks {
        flat.extend_from_slice(&rc);
    }
    Ok(repack_q8_0_multi_bytes(&[(&flat, n_r)], shard_cols, false)?)
}

#[allow(clippy::too_many_arguments)]
pub(super) fn write_streaming_host_2d(
    writers: &mut [ShardWriter],
    gguf: &GgufFile,
    name: &str,
    rows: usize,
    cols: usize,
    target_dt: DType,
    shard_axis: Option<u8>,
    imatrix: Option<&ImatrixTable>,
    hessians: Option<&HessianArchive>,
) -> Result<()> {
    let info = gguf.tensor_info(name)?;
    let src_dt = info.ggml_type.to_dtype()?;
    let raw = gguf.tensor_bytes(name)?;
    let src_row_bytes = src_dt.row_bytes(cols)?;
    let tp = writers.len();
    let (eff_rows, eff_cols) = match shard_axis {
        None => (rows, cols),
        Some(0) if tp > 1 => {
            if !rows.is_multiple_of(tp) {
                bail!("tensor {name} rows {rows} not divisible by TP={tp}");
            }
            (rows / tp, cols)
        }
        Some(1) if tp > 1 => {
            if !cols.is_multiple_of(tp) {
                bail!("tensor {name} cols {cols} not divisible by TP={tp}");
            }
            (rows, cols / tp)
        }
        Some(0 | 1) => (rows, cols),
        Some(other) => bail!("unsupported shard_axis {other} for {name}"),
    };
    let eff_dt = safe_2d_dtype(target_dt, eff_rows, eff_cols);

    // The host reads whole PLE rows. Keep scales next to their values so a
    // cold lookup needs one range and conversion needs no table-sized repack.
    if matches!(
        name,
        "per_layer_token_embd.weight" | "per_layer_tok_embd.weight"
    ) && shard_axis.is_none()
        && src_dt == DType::Q8_0
        && eff_dt == DType::Q8_0
    {
        for writer in writers {
            writer.add_tensor(name, eff_dt, vec![rows, cols], rows, None, &[("data", raw)])?;
        }
        return Ok(());
    }

    if eff_dt == DType::BF16 && src_dt == DType::BF16 {
        if tp > 1 && shard_axis == Some(0) {
            let sr = rows / tp;
            let rb = sr * cols * 2;
            for (rank, w) in writers.iter_mut().enumerate() {
                w.add_tensor(
                    name,
                    DType::BF16,
                    vec![sr, cols],
                    sr,
                    Some(0),
                    &[("data", &raw[rank * rb..(rank + 1) * rb])],
                )?;
            }
        } else if tp > 1 && shard_axis == Some(1) {
            let sc = cols / tp;
            let src_rb = cols * 2;
            let dst_rb = sc * 2;
            for (rank, w) in writers.iter_mut().enumerate() {
                let c0_b = rank * dst_rb;
                let mut rank_raw = Vec::<u8>::with_capacity(rows * dst_rb);
                for r in 0..rows {
                    let row_off = r * src_rb + c0_b;
                    rank_raw.extend_from_slice(&raw[row_off..row_off + dst_rb]);
                }
                w.add_tensor(
                    name,
                    DType::BF16,
                    vec![rows, sc],
                    rows,
                    Some(1),
                    &[("data", &rank_raw)],
                )?;
            }
        } else {
            for w in writers {
                w.add_tensor(
                    name,
                    DType::BF16,
                    vec![rows, cols],
                    rows,
                    None,
                    &[("data", raw)],
                )?;
            }
        }
        return Ok(());
    }

    if eff_dt == DType::Q8_0 {
        let chunk_rows = 4096usize;
        if tp > 1 && shard_axis == Some(0) {
            let sr = rows / tp;
            let (qs_u32, sc_u32) = crate::core::repack::q8_0_row_strides(cols, false);
            for (rank, w) in writers.iter_mut().enumerate() {
                let rank_r0 = rank * sr;
                let mut rank_qs = Vec::<u8>::with_capacity(sr * qs_u32 * 4);
                let mut rank_sc = Vec::<u8>::with_capacity(sr * sc_u32 * 4);
                for off in (0..sr).step_by(chunk_rows) {
                    let n_r = (sr - off).min(chunk_rows);
                    let g_r0 = rank_r0 + off;
                    let src_chunk = &raw[g_r0 * src_row_bytes..(g_r0 + n_r) * src_row_bytes];
                    let rep =
                        repack_q8_0_rows(src_dt, src_chunk, src_row_bytes, n_r, cols, 0, cols)?;
                    rank_qs.extend_from_slice(&rep.qs);
                    rank_sc.extend_from_slice(&rep.scales);
                }
                w.add_tensor(
                    name,
                    DType::Q8_0,
                    vec![sr, cols],
                    sr,
                    Some(0),
                    &[("qs", &rank_qs), ("scales", &rank_sc)],
                )?;
            }
        } else if tp > 1 && shard_axis == Some(1) {
            let sc = cols / tp;
            let (qs_u32, sc_u32) = crate::core::repack::q8_0_row_strides(sc, false);
            for (rank, w) in writers.iter_mut().enumerate() {
                let c0 = rank * sc;
                let mut rank_qs = Vec::<u8>::with_capacity(rows * qs_u32 * 4);
                let mut rank_sc = Vec::<u8>::with_capacity(rows * sc_u32 * 4);
                for r0 in (0..rows).step_by(chunk_rows) {
                    let n_r = (rows - r0).min(chunk_rows);
                    let src_chunk = &raw[r0 * src_row_bytes..(r0 + n_r) * src_row_bytes];
                    let rep =
                        repack_q8_0_rows(src_dt, src_chunk, src_row_bytes, n_r, cols, c0, sc)?;
                    rank_qs.extend_from_slice(&rep.qs);
                    rank_sc.extend_from_slice(&rep.scales);
                }
                w.add_tensor(
                    name,
                    DType::Q8_0,
                    vec![rows, sc],
                    rows,
                    Some(1),
                    &[("qs", &rank_qs), ("scales", &rank_sc)],
                )?;
            }
        } else {
            let (qs_u32, sc_u32) = crate::core::repack::q8_0_row_strides(cols, false);
            let mut all_qs = Vec::<u8>::with_capacity(rows * qs_u32 * 4);
            let mut all_sc = Vec::<u8>::with_capacity(rows * sc_u32 * 4);
            for r0 in (0..rows).step_by(chunk_rows) {
                let n_r = (rows - r0).min(chunk_rows);
                let src_chunk = &raw[r0 * src_row_bytes..(r0 + n_r) * src_row_bytes];
                let rep = repack_q8_0_rows(src_dt, src_chunk, src_row_bytes, n_r, cols, 0, cols)?;
                all_qs.extend_from_slice(&rep.qs);
                all_sc.extend_from_slice(&rep.scales);
            }
            for w in writers {
                w.add_tensor(
                    name,
                    DType::Q8_0,
                    vec![rows, cols],
                    rows,
                    None,
                    &[("qs", &all_qs), ("scales", &all_sc)],
                )?;
            }
        }
        return Ok(());
    }

    let (r, c, mat) = load_gguf_2d_f32(gguf, name)?;
    write_sharded_2d(
        writers, name, r, c, &mat, eff_dt, shard_axis, imatrix, hessians,
    )
}

pub(super) fn write_2d_tensor_entry(
    w: &mut ShardWriter,
    name: &str,
    eff_dt: DType,
    shape: Vec<usize>,
    padded: usize,
    shard_axis: Option<u8>,
    refs: &[(&str, &[u8])],
) -> Result<()> {
    let ssd_tierable =
        matches!(
            eff_dt,
            DType::DQ2 | DType::DQ2_64 | DType::DQ3 | DType::DQ3X | DType::DQ4R
        ) && (name.contains("ffn_") || name.contains("engram") || name.contains("per_layer_"));
    if ssd_tierable {
        w.add_tensor_aligned(
            name,
            eff_dt,
            shape,
            padded,
            shard_axis,
            SHARD_SSD_ALIGN,
            StorageTier::SsdColdTail,
            refs,
        )?;
    } else {
        w.add_tensor(name, eff_dt, shape, padded, shard_axis, refs)?;
    }
    Ok(())
}

/// Emit 4 KiB-aligned coalesced `(gate+up+down)` cold-tail MoE clusters for [`StorageTier::SsdColdTail`].
#[cfg_attr(not(test), allow(dead_code))]
pub(crate) fn write_coalesced_cold_expert_clusters(
    writer: &mut ShardWriter,
    layer_idx: usize,
    clusters: &[(usize, DType, usize, usize, Vec<u8>)],
) -> Result<usize> {
    let mut written = 0usize;
    for (exp_id, dt, rows, cols, cluster_bytes) in clusters {
        writer.add_coalesced_expert_cluster(
            format!("blk.{layer_idx}.ffn_exps.{exp_id}"),
            *dt,
            vec![1, *rows, *cols],
            *rows,
            Some(0),
            StorageTier::SsdColdTail,
            cluster_bytes,
        )?;
        written += 1;
    }
    Ok(written)
}

#[allow(clippy::too_many_arguments)]
pub(super) fn write_sharded_2d(
    writers: &mut [ShardWriter],
    name: &str,
    rows: usize,
    cols: usize,
    weights: &[f32],
    dtype: DType,
    shard_axis: Option<u8>,
    imatrix: Option<&ImatrixTable>,
    hessians: Option<&HessianArchive>,
) -> Result<()> {
    let tp = writers.len();
    let h_full = if tp == 1 || shard_axis != Some(1) {
        hessians
            .and_then(|ha| ha.get_rotated(name, cols).transpose())
            .transpose()?
    } else {
        None
    };
    let b32_full = active_block32_hessian_for(name, cols);
    for (rank, w) in writers.iter_mut().enumerate() {
        match shard_axis {
            None => {
                let eff_dt = safe_2d_dtype(dtype, rows, cols);
                let imp = imatrix.and_then(|t| t.row_importance(name, cols, None));
                let (padded, planes) = encode_plane_matrix_with_block32(
                    weights,
                    rows,
                    cols,
                    eff_dt,
                    imp.as_deref(),
                    h_full.as_ref(),
                    b32_full.as_ref(),
                )?;
                let refs: Vec<(&str, &[u8])> =
                    planes.iter().map(|(n, b)| (*n, b.as_slice())).collect();
                write_2d_tensor_entry(w, name, eff_dt, vec![rows, cols], padded, None, &refs)?;
            }
            Some(0) => {
                let shard_rows = rows / tp;
                let eff_dt = safe_2d_dtype(dtype, shard_rows, cols);
                let r0 = rank * shard_rows;
                let sub = &weights[r0 * cols..(r0 + shard_rows) * cols];
                let imp = imatrix.and_then(|t| t.row_importance(name, cols, None));
                let (padded, planes) = encode_plane_matrix_with_block32(
                    sub,
                    shard_rows,
                    cols,
                    eff_dt,
                    imp.as_deref(),
                    h_full.as_ref(),
                    b32_full.as_ref(),
                )?;
                let refs: Vec<(&str, &[u8])> =
                    planes.iter().map(|(n, b)| (*n, b.as_slice())).collect();
                write_2d_tensor_entry(
                    w,
                    name,
                    eff_dt,
                    vec![shard_rows, cols],
                    padded,
                    Some(0),
                    &refs,
                )?;
            }
            Some(1) => {
                let shard_cols = cols / tp;
                let eff_dt = safe_2d_dtype(dtype, rows, shard_cols);
                let c0 = rank * shard_cols;
                let sub = slice_cols(weights, rows, cols, c0, shard_cols);
                let imp =
                    imatrix.and_then(|t| t.shard_importance(name, cols, c0, shard_cols, None));
                let h_sub = if tp == 1 { h_full.as_ref() } else { None };
                let b32_sub = if tp == 1 {
                    b32_full.clone()
                } else {
                    b32_full
                        .as_ref()
                        .and_then(|hb| hb.slice_col_blocks(c0, shard_cols))
                };
                let (padded, planes) = encode_plane_matrix_with_block32(
                    &sub,
                    rows,
                    shard_cols,
                    eff_dt,
                    imp.as_deref(),
                    h_sub,
                    b32_sub.as_ref(),
                )?;
                let refs: Vec<(&str, &[u8])> =
                    planes.iter().map(|(n, b)| (*n, b.as_slice())).collect();
                write_2d_tensor_entry(
                    w,
                    name,
                    eff_dt,
                    vec![rows, shard_cols],
                    padded,
                    Some(1),
                    &refs,
                )?;
            }
            Some(other) => bail!("unsupported shard_axis {other}"),
        }
    }
    Ok(())
}

pub(super) fn write_replicated_1d(
    writers: &mut [ShardWriter],
    name: &str,
    vals: &[f32],
) -> Result<()> {
    let bytes = bytemuck::cast_slice::<f32, u8>(vals);
    for w in writers {
        w.add_tensor(
            name,
            DType::F32,
            vec![vals.len()],
            vals.len(),
            None,
            &[("data", bytes)],
        )?;
    }
    Ok(())
}
