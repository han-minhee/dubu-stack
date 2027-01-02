use anyhow::{Result, bail};
use dubu_core::core::block_ldlq::{
    quantize_u2_i8_block32_hessian_ldlq, quantize_u3_sliced_block32_hessian_ldlq,
    quantize_uprog24_block32_hessian_ldlq, quantize_uprog45_block32_hessian_ldlq,
    quantize_uprog46_block32_hessian_ldlq, quantize_uspq3_ldlq_block32_hessian_ldlq,
};
use dubu_core::core::gsq::{
    quantize_u2_i8_64_gsq_block32_hessian, quantize_u2_i8_gsq_block32_hessian,
    quantize_u3_sliced_gsq_block32_hessian, quantize_uprog24_gsq_block32_hessian,
    quantize_uprog45_gsq_block32_hessian, quantize_uprog46_gsq_block32_hessian,
    quantize_uspq3_ldlq_gsq_block32_hessian,
};
use dubu_core::core::{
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
use dubu_core::gguf::GgufFile;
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
        "F32" => {
            if !bytes.len().is_multiple_of(4) {
                bail!(
                    "unaligned F32 byte length {} for {name} (must be a multiple of 4)",
                    bytes.len()
                );
            }
            bytes
                .par_chunks_exact(4)
                .map(|c| f32::from_le_bytes([c[0], c[1], c[2], c[3]]))
                .collect()
        }
        "BF16" => {
            if !bytes.len().is_multiple_of(2) {
                bail!(
                    "unaligned BF16 byte length {} for {name} (must be a multiple of 2)",
                    bytes.len()
                );
            }
            bytes
                .par_chunks_exact(2)
                .map(|c| bf16::from_le_bytes([c[0], c[1]]).to_f32())
                .collect()
        }
        "F16" => {
            if !bytes.len().is_multiple_of(2) {
                bail!(
                    "unaligned F16 byte length {} for {name} (must be a multiple of 2)",
                    bytes.len()
                );
            }
            bytes
                .par_chunks_exact(2)
                .map(|c| f16::from_le_bytes([c[0], c[1]]).to_f32())
                .collect()
        }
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
    let Some(cols) = packed_cols.checked_mul(8) else {
        bail!("INT4 column count overflow: packed_cols={packed_cols}");
    };
    let Some(expected_packed) = rows.checked_mul(packed_cols).and_then(|v| v.checked_mul(4)) else {
        bail!("INT4 packed byte length overflow for {rows}x{packed_cols}");
    };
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
    let Some(expected_scales) = rows.checked_mul(scale_cols) else {
        bail!("INT4 scale length overflow for {rows}x{scale_cols}");
    };
    if scales.len() != expected_scales {
        bail!(
            "INT4 scale length mismatch: got {}, expected {expected_scales}",
            scales.len()
        );
    }
    let Some(out_len) = rows.checked_mul(cols) else {
        bail!("INT4 output length overflow for {rows}x{cols}");
    };
    let Some(row_packed_bytes) = packed_cols.checked_mul(4) else {
        bail!("INT4 row byte stride overflow: packed_cols={packed_cols}");
    };
    let mut out = vec![0.0f32; out_len];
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
        let Some(weight_elems) = rows.checked_mul(cols) else {
            bail!("FP8 tensor {w_name} element count overflow for {rows}x{cols}");
        };
        if w_bytes.len() != weight_elems {
            bail!(
                "FP8 weight length mismatch for {w_name}: got {}, expected {weight_elems}",
                w_bytes.len()
            );
        }
        let Some(scale_elems) = s_rows.checked_mul(s_cols) else {
            bail!("FP8 scale count overflow for {w_name}: {s_rows}x{s_cols}");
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
        let mut out = vec![0.0f32; weight_elems];
        if matches!(s_meta.dtype.as_str(), "F32" | "BF16" | "F16") {
            let scales = decode_float_bytes(&s_meta.dtype, s_bytes, &format!("{w_name}.scale"))?;
            if scales.len() != scale_elems {
                bail!(
                    "FP8 scale length mismatch for {w_name}: got {}, expected {scale_elems}",
                    scales.len()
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
            if s_bytes.len() != scale_elems {
                bail!(
                    "FP8 E8M0 scale length mismatch for {w_name}: got {}, expected {scale_elems}",
                    s_bytes.len()
                );
            }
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
        let Some(cols) = half_cols.checked_mul(2) else {
            bail!("MXFP4 tensor {w_name} column count overflow: half_cols={half_cols}");
        };
        let Some(weight_elems) = rows.checked_mul(cols) else {
            bail!("MXFP4 tensor {w_name} element count overflow for {rows}x{cols}");
        };
        let Some(packed_elems) = rows.checked_mul(half_cols) else {
            bail!("MXFP4 tensor {w_name} packed byte count overflow for {rows}x{half_cols}");
        };
        if w_bytes.len() != packed_elems {
            bail!(
                "MXFP4 packed weight length mismatch for {w_name}: got {}, expected {packed_elems}",
                w_bytes.len()
            );
        }
        let (s_rows, s_cols) = if s_meta.shape.len() == 2 {
            (s_meta.shape[0].max(1), s_meta.shape[1].max(1))
        } else {
            (rows.max(1), (cols / 32).max(1))
        };
        let Some(scale_elems) = s_rows.checked_mul(s_cols) else {
            bail!("MXFP4 scale count overflow for {w_name}: {s_rows}x{s_cols}");
        };
        if s_bytes.len() != scale_elems {
            bail!(
                "MXFP4 scale length mismatch for {w_name}: got {}, expected {scale_elems}",
                s_bytes.len()
            );
        }
        let r_grp = rows.div_ceil(s_rows).max(1);
        let c_grp = cols.div_ceil(s_cols).max(1);
        let mut out = vec![0.0f32; weight_elems];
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

pub(super) fn audit_and_warn_ue5m3_scales(
    tensor_name: &str,
    weights: &[f32],
    rows: usize,
    cols: usize,
    dtype: DType,
) -> Option<dubu_core::core::Ue5m3RangeStats> {
    if !matches!(
        dtype,
        DType::DQ2
            | DType::DQ2_64
            | DType::DQ3
            | DType::DQ3X
            | DType::DQ4
            | DType::DQ4R
            | DType::DQ5
            | DType::DQ6
            | DType::DQ8
    ) {
        return None;
    }
    let bs = dtype.block_size();
    if bs == 0 {
        return None;
    }
    let stats = dubu_core::core::audit_rowquad_ue5m3_scales(weights, rows, cols, bs);
    if stats.clamped_max_count > 0 || stats.non_finite_count > 0 || stats.underflow_zero_count > 0 {
        tracing::warn!(
            tensor = tensor_name,
            dtype = dtype.name(),
            total_blocks = stats.total_blocks,
            clamped_max_count = stats.clamped_max_count,
            non_finite_count = stats.non_finite_count,
            underflow_zero_count = stats.underflow_zero_count,
            min_nonzero_scale = stats.min_nonzero_scale,
            max_scale = stats.max_scale,
            "Row-Quad UE5M3 scale boundary condition detected; keeping requested shard dtype"
        );
    }
    Some(stats)
}

#[allow(clippy::too_many_arguments)]
pub(super) fn encode_plane_matrix(
    ctx: &QuantContext,
    tensor_name: &str,
    weights: &[f32],
    rows: usize,
    cols: usize,
    dtype: DType,
    imp: Option<&[f32]>,
    hessian: Option<&HessianMatrix>,
) -> Result<EncodedPlanes> {
    encode_plane_matrix_with_block32(
        ctx,
        tensor_name,
        weights,
        rows,
        cols,
        dtype,
        imp,
        hessian,
        None,
    )
}

/// Select the `GsqConfig` for block-32 rotated Hessian GSQ:
/// - Explicit `--gsq` runs the full 36-step Gumbel-Softmax relaxation.
/// - Default `dynamic-hq` sub-4-bit (`DQ2`/`DQ2_64`/`DQ3`/`DQ3X`) runs 4 annealed
///   steps on top of SIMD `f64` RTN/LDLQ coordinate descent + `(scale ± 1, code CD)`
///   neighbor polishing, matching 36-step distortion on `DQ3X` at ~8× lower cost.
#[inline]
pub(super) fn active_block32_gsq_cfg(ctx: &QuantContext) -> GsqConfig {
    if ctx.gsq {
        GsqConfig::default()
    } else {
        GsqConfig {
            steps: 4,
            ..GsqConfig::default()
        }
    }
}

/// Discrete-only SIMD `f64` RTN-vs-LDLQ + 3-pass coordinate descent + analytic E2E-QP
/// scale snap (`steps = 0` skips the stochastic Gumbel-Softmax Adam loop).
#[inline]
pub(super) fn block32_cd_polish_cfg() -> GsqConfig {
    GsqConfig {
        steps: 0,
        ..GsqConfig::default()
    }
}

#[allow(clippy::too_many_arguments)]
pub(super) fn encode_plane_matrix_with_block32(
    ctx: &QuantContext,
    tensor_name: &str,
    weights: &[f32],
    rows: usize,
    cols: usize,
    dtype: DType,
    imp: Option<&[f32]>,
    hessian: Option<&HessianMatrix>,
    block32_hessian: Option<&Block32RotatedHessian>,
) -> Result<EncodedPlanes> {
    let _ = audit_and_warn_ue5m3_scales(tensor_name, weights, rows, cols, dtype);
    let conditioned_imp = imp.map(condition_importance_diag);
    let imp = conditioned_imp.as_deref();
    let gsq_cfg = GsqConfig::default();
    let b32_gsq_cfg = active_block32_gsq_cfg(ctx);
    let b32_cd_cfg = block32_cd_polish_cfg();
    let b32_e2e_qp = ctx.e2e_qp;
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
            let rep = if ctx.use_gsq_for(DType::DQ4, cols) {
                if let Some(h) = hessian {
                    quantize_uprog24_gsq_hessian(weights, rows, cols, h, &gsq_cfg)?
                } else if let Some(hb) = b32 {
                    quantize_uprog24_gsq_block32_hessian(
                        weights,
                        rows,
                        cols,
                        &hb.upper_blocks,
                        &b32_gsq_cfg,
                    )?
                } else {
                    quantize_uprog24_gsq(weights, rows, cols, imp, &gsq_cfg)?
                }
            } else if ctx.use_block_ldlq_or_e2e_qp_for(DType::DQ4, cols) {
                if let Some(h) = hessian {
                    quantize_uprog24_block_ldlq(weights, rows, cols, h, true)?
                } else if let Some(hb) = b32 {
                    if b32_e2e_qp {
                        quantize_uprog24_gsq_block32_hessian(
                            weights,
                            rows,
                            cols,
                            &hb.upper_blocks,
                            &b32_cd_cfg,
                        )?
                    } else {
                        quantize_uprog24_block32_hessian_ldlq(
                            weights,
                            rows,
                            cols,
                            &hb.upper_blocks,
                            false,
                        )?
                    }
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
            let rep = if ctx.use_gsq_for(DType::DQ2, cols) {
                if let Some(h) = hessian {
                    quantize_u2_i8_gsq_hessian(weights, rows, cols, h, &gsq_cfg)?
                } else if let Some(hb) = b32 {
                    quantize_u2_i8_gsq_block32_hessian(
                        weights,
                        rows,
                        cols,
                        &hb.upper_blocks,
                        &b32_gsq_cfg,
                    )?
                } else {
                    quantize_u2_i8_gsq(weights, rows, cols, imp, &gsq_cfg)?
                }
            } else if ctx.use_block_ldlq_or_e2e_qp_for(DType::DQ2, cols) {
                if let Some(h) = hessian {
                    quantize_u2_i8_block_ldlq(weights, rows, cols, h, true)?
                } else if let Some(hb) = b32 {
                    if b32_e2e_qp {
                        quantize_u2_i8_gsq_block32_hessian(
                            weights,
                            rows,
                            cols,
                            &hb.upper_blocks,
                            &b32_cd_cfg,
                        )?
                    } else {
                        quantize_u2_i8_block32_hessian_ldlq(
                            weights,
                            rows,
                            cols,
                            &hb.upper_blocks,
                            false,
                        )?
                    }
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
            let use_b32 =
                ctx.use_gsq_for(DType::DQ2_64, cols) && cols.is_multiple_of(64) && b32.is_some();
            if hessian.is_some() && !use_b32 {
                bail!(
                    "DQ2_64 full-Hessian quantization is not supported; use DQ2 or block32 Hessian"
                );
            }
            let rep = if ctx.use_gsq_for(DType::DQ2_64, cols) && cols.is_multiple_of(64) {
                if let Some(hb) = b32 {
                    quantize_u2_i8_64_gsq_block32_hessian(
                        weights,
                        rows,
                        cols,
                        &hb.upper_blocks,
                        &b32_gsq_cfg,
                    )?
                } else {
                    quantize_u2_i8_64_gsq(weights, rows, cols, imp, &gsq_cfg)?
                }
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
            let rep = if ctx.use_gsq_for(DType::DQ3, cols) {
                if let Some(h) = hessian {
                    quantize_u3_sliced_gsq_hessian(weights, rows, cols, h, &gsq_cfg)?
                } else if let Some(hb) = b32 {
                    quantize_u3_sliced_gsq_block32_hessian(
                        weights,
                        rows,
                        cols,
                        &hb.upper_blocks,
                        &b32_gsq_cfg,
                    )?
                } else {
                    quantize_u3_sliced_gsq(weights, rows, cols, imp, &gsq_cfg)?
                }
            } else if ctx.use_block_ldlq_or_e2e_qp_for(DType::DQ3, cols) {
                if let Some(h) = hessian {
                    quantize_u3_sliced_block_ldlq(weights, rows, cols, h, true)?
                } else if let Some(hb) = b32 {
                    if b32_e2e_qp {
                        quantize_u3_sliced_gsq_block32_hessian(
                            weights,
                            rows,
                            cols,
                            &hb.upper_blocks,
                            &b32_cd_cfg,
                        )?
                    } else {
                        quantize_u3_sliced_block32_hessian_ldlq(
                            weights,
                            rows,
                            cols,
                            &hb.upper_blocks,
                            false,
                        )?
                    }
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
            let rep = if ctx.use_gsq_for(DType::DQ3X, cols) {
                if let Some(h) = hessian {
                    quantize_uspq3_ldlq_gsq_hessian(weights, rows, cols, h, &gsq_cfg)?
                } else if let Some(hb) = b32 {
                    quantize_uspq3_ldlq_gsq_block32_hessian(
                        weights,
                        rows,
                        cols,
                        &hb.upper_blocks,
                        &b32_gsq_cfg,
                    )?
                } else {
                    quantize_uspq3_ldlq_gsq(weights, rows, cols, imp, &gsq_cfg)?
                }
            } else if ctx.use_block_ldlq_or_e2e_qp_for(DType::DQ3X, cols) {
                if let Some(h) = hessian {
                    quantize_uspq3_ldlq_block_ldlq(weights, rows, cols, h, true)?
                } else if let Some(hb) = b32 {
                    quantize_uspq3_ldlq_block32_hessian_ldlq(
                        weights,
                        rows,
                        cols,
                        &hb.upper_blocks,
                        b32_e2e_qp,
                    )?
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
            let rep = if ctx.use_gsq_for(DType::DQ5, cols) {
                if let Some(h) = hessian {
                    quantize_uprog45_gsq_hessian(weights, rows, cols, h, &gsq_cfg)?
                } else if let Some(hb) = b32 {
                    quantize_uprog45_gsq_block32_hessian(
                        weights,
                        rows,
                        cols,
                        &hb.upper_blocks,
                        &b32_gsq_cfg,
                    )?
                } else {
                    quantize_uprog45_gsq(weights, rows, cols, imp, &gsq_cfg)?
                }
            } else if ctx.use_block_ldlq_or_e2e_qp_for(DType::DQ5, cols) {
                if let Some(h) = hessian {
                    quantize_uprog45_block_ldlq(weights, rows, cols, h, true)?
                } else if let Some(hb) = b32 {
                    if b32_e2e_qp {
                        quantize_uprog45_gsq_block32_hessian(
                            weights,
                            rows,
                            cols,
                            &hb.upper_blocks,
                            &b32_cd_cfg,
                        )?
                    } else {
                        quantize_uprog45_block32_hessian_ldlq(
                            weights,
                            rows,
                            cols,
                            &hb.upper_blocks,
                            false,
                        )?
                    }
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
            let rep = if ctx.use_gsq_for(DType::DQ6, cols) {
                if let Some(h) = hessian {
                    quantize_uprog46_gsq_hessian(weights, rows, cols, h, &gsq_cfg)?
                } else if let Some(hb) = b32 {
                    quantize_uprog46_gsq_block32_hessian(
                        weights,
                        rows,
                        cols,
                        &hb.upper_blocks,
                        &b32_gsq_cfg,
                    )?
                } else {
                    quantize_uprog46_gsq(weights, rows, cols, imp, &gsq_cfg)?
                }
            } else if ctx.use_block_ldlq_or_e2e_qp_for(DType::DQ6, cols) {
                if let Some(h) = hessian {
                    quantize_uprog46_block_ldlq(weights, rows, cols, h, true)?
                } else if let Some(hb) = b32 {
                    if b32_e2e_qp {
                        quantize_uprog46_gsq_block32_hessian(
                            weights,
                            rows,
                            cols,
                            &hb.upper_blocks,
                            &b32_cd_cfg,
                        )?
                    } else {
                        quantize_uprog46_block32_hessian_ldlq(
                            weights,
                            rows,
                            cols,
                            &hb.upper_blocks,
                            false,
                        )?
                    }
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
) -> Result<dubu_core::core::repack::RepackedQ8_0Bytes> {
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
    qctx: &QuantContext,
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
            let (qs_u32, sc_u32) = dubu_core::core::repack::q8_0_row_strides(cols, false);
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
            let (qs_u32, sc_u32) = dubu_core::core::repack::q8_0_row_strides(sc, false);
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
            let (qs_u32, sc_u32) = dubu_core::core::repack::q8_0_row_strides(cols, false);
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
        qctx, writers, name, r, c, &mat, eff_dt, shard_axis, imatrix, hessians,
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
pub fn write_coalesced_cold_expert_clusters(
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
    ctx: &QuantContext,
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
    match shard_axis {
        Some(0) if tp > 1 && !rows.is_multiple_of(tp) => {
            bail!("tensor {name} rows {rows} not divisible by TP={tp}");
        }
        Some(1) if tp > 1 && !cols.is_multiple_of(tp) => {
            bail!("tensor {name} cols {cols} not divisible by TP={tp}");
        }
        _ => {}
    }
    let h_full = if tp == 1 || shard_axis != Some(1) {
        hessians
            .and_then(|ha| ha.get_rotated(name, cols).transpose())
            .transpose()?
    } else {
        None
    };
    let b32_full = ctx.block32_hessian_for(name, cols);
    for (rank, w) in writers.iter_mut().enumerate() {
        match shard_axis {
            None => {
                let eff_dt = safe_2d_dtype(dtype, rows, cols);
                let imp = imatrix.and_then(|t| t.row_importance(name, cols, None));
                let (padded, planes) = encode_plane_matrix_with_block32(
                    ctx,
                    name,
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
                    ctx,
                    name,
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
                    ctx,
                    name,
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
