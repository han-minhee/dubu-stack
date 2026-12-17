//! Zero-readback bounded-RAM bridge between `dubu-models` [`WeightMatrix`] formats and `dubu-npu`.
//!
//! Converts any quantized or packed `WeightMatrix` (including v3 Row-Quad Hadamard formats) into
//! transposed `[K, N]` FP16 weights cached inside `NpuSession`'s bounded `HostFp16WeightCache`,
//! and provides [`linear_pair_gpu_npu`] for concurrent GPU||NPU branch execution.

use std::sync::Arc;

use dubu_core::{
    DType, RepackedQ4K, RepackedQ5K, RepackedQ6K, RepackedU2I8, RepackedU2I8_64, RepackedU2Tmac,
    RepackedU3Bp, RepackedU3Sliced, RepackedU3Tmac64, RepackedU8H, RepackedUProg24,
    RepackedUProg45, RepackedUProg46, RepackedUQ4Bf, RepackedURes24, RepackedUSpq3Ldlq,
    RepackedUXshTcq, dequantize_q4_0_row, dequantize_q4_k_row, dequantize_q8_0_row,
    dequantize_repacked_q4_k_row, dequantize_repacked_q5_k_row, dequantize_repacked_q6_k_row,
    dequantize_u2_i8_64_row, dequantize_u2_i8_row, dequantize_u2_tmac_row,
    dequantize_u3_sliced_row, dequantize_u3_tmac_64_row, dequantize_u3_tmac_row,
    dequantize_u8_h_row, dequantize_uprog24_row, dequantize_uprog45_row, dequantize_uprog46_row,
    dequantize_uq4_bf_row, dequantize_ures24_row, dequantize_uspq3_ldlq_row,
    dequantize_uxsh_tcq_row, f16_bits_to_f32, f32_to_f16_bits, fwht_blocks32,
};
use dubu_kernels::{GpuBuffer, UmaDevice};
use dubu_npu::NpuSession;
use half::bf16;
use rayon::prelude::*;

use crate::scratch::WeightMatrix;

fn weight_cache_key(weight: &WeightMatrix) -> u64 {
    let ptr = (weight as *const WeightMatrix as usize) as u64;
    let rows = weight.rows() as u64;
    let cols = weight.cols() as u64;
    let dt = weight.dtype() as u64;
    // Mix pointer, shape, and dtype (splitmix64 finalizer).
    let mut h = ptr ^ (rows.rotate_left(17)) ^ (cols.rotate_left(37)) ^ (dt.rotate_left(53));
    h = (h ^ (h >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
    h = (h ^ (h >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
    h ^ (h >> 31)
}

fn transpose_f32_rows_to_kn_f16(rows_f32: &[f32], rows: usize, cols: usize) -> Vec<u16> {
    let mut w_kn = vec![0u16; cols * rows];
    w_kn.par_chunks_mut(rows)
        .enumerate()
        .for_each(|(c, dst_col)| {
            for r in 0..rows {
                dst_col[r] = f32_to_f16_bits(rows_f32[r * cols + c]);
            }
        });
    w_kn
}

fn dequant_rows_via_fn<F>(rows: usize, cols: usize, f: F) -> Result<Vec<u16>, String>
where
    F: Fn(usize, &mut [f32]) -> dubu_core::Result<()> + Sync,
{
    // Process in 64-row strips so temporary F32 scratch stays tiny (~1-2 MiB instead of hundreds of MiB).
    const STRIP_ROWS: usize = 64;
    let mut w_kn = vec![0u16; cols * rows];
    let err: std::sync::Mutex<Option<String>> = std::sync::Mutex::new(None);
    let mut strip_buf = vec![0.0f32; rows.min(STRIP_ROWS) * cols];

    let mut r0 = 0usize;
    while r0 < rows {
        let cur = (rows - r0).min(STRIP_ROWS);
        let strip = &mut strip_buf[..cur * cols];
        strip
            .par_chunks_mut(cols)
            .enumerate()
            .for_each(|(dr, dst)| {
                if let Err(e) = f(r0 + dr, dst)
                    && let Ok(mut g) = err.lock()
                    && g.is_none()
                {
                    *g = Some(e.to_string());
                }
            });
        if let Some(msg) = err.lock().unwrap().take() {
            return Err(msg);
        }
        w_kn.par_chunks_mut(rows)
            .enumerate()
            .for_each(|(c, dst_col)| {
                let dst = &mut dst_col[r0..r0 + cur];
                for dr in 0..cur {
                    dst[dr] = f32_to_f16_bits(strip[dr * cols + c]);
                }
            });
        r0 += cur;
    }
    Ok(w_kn)
}

/// Dequantize any [`WeightMatrix`] variant into transposed `[K (cols), N (rows)]` IEEE-754 `f16` bits
/// in the unrotated spatial domain.
pub fn dequantize_weight_to_kn_f16(
    dev: &UmaDevice,
    weight: &WeightMatrix,
) -> Result<Vec<u16>, String> {
    match weight {
        WeightMatrix::F32 { buf, rows, cols } => {
            let data = dev.read_f32(buf).map_err(|e| e.to_string())?;
            if data.len() < rows * cols {
                return Err("F32 buffer smaller than matrix".into());
            }
            Ok(transpose_f32_rows_to_kn_f16(
                &data[..rows * cols],
                *rows,
                *cols,
            ))
        }
        WeightMatrix::F16Packed { buf, rows, cols } => {
            let words = dev.read_u32(buf).map_err(|e| e.to_string())?;
            let mut w_kn = vec![0u16; (*cols) * (*rows)];
            w_kn.par_chunks_mut(*rows).enumerate().for_each(|(c, dst)| {
                for (r, out_cell) in dst.iter_mut().enumerate().take(*rows) {
                    let idx = r * (*cols) + c;
                    let w = words[idx / 2];
                    *out_cell = if idx % 2 == 0 {
                        (w & 0xFFFF) as u16
                    } else {
                        (w >> 16) as u16
                    };
                }
            });
            Ok(w_kn)
        }
        WeightMatrix::Bf16Packed { buf, rows, cols } => {
            let words = dev.read_u32(buf).map_err(|e| e.to_string())?;
            let mut w_kn = vec![0u16; (*cols) * (*rows)];
            w_kn.par_chunks_mut(*rows).enumerate().for_each(|(c, dst)| {
                for (r, out_cell) in dst.iter_mut().enumerate().take(*rows) {
                    let idx = r * (*cols) + c;
                    let w = words[idx / 2];
                    let bits = if idx % 2 == 0 {
                        (w & 0xFFFF) as u16
                    } else {
                        (w >> 16) as u16
                    };
                    *out_cell = f32_to_f16_bits(bf16::from_bits(bits).to_f32());
                }
            });
            Ok(w_kn)
        }
        WeightMatrix::Q8_0SoA {
            qs,
            scales,
            rows,
            cols,
            qs_row_stride_u32,
            scales_per_row_u32,
        } => {
            let qs_h = dev.read_u32(qs).map_err(|e| e.to_string())?;
            let sc_h = dev.read_u32(scales).map_err(|e| e.to_string())?;
            let blocks_per_row = *cols / 32;
            let mut w_kn = vec![0u16; (*cols) * (*rows)];
            w_kn.par_chunks_mut(*rows)
                .enumerate()
                .for_each(|(c, dst_col)| {
                    let blk = c / 32;
                    let within = c % 32;
                    let word_idx = blk * 8 + (within / 4);
                    let byte_shift = (within % 4) * 8;
                    for (r, dst) in dst_col.iter_mut().enumerate() {
                        let sw = sc_h[r * (*scales_per_row_u32) + (blk / 2)];
                        let s_bits = if blk % 2 == 0 {
                            (sw & 0xFFFF) as u16
                        } else {
                            (sw >> 16) as u16
                        };
                        let d = f16_bits_to_f32(s_bits);
                        let q_word = qs_h[r * (*qs_row_stride_u32) + word_idx];
                        let q = ((q_word >> byte_shift) as u8) as i8;
                        *dst = f32_to_f16_bits(d * (q as f32));
                    }
                });
            let _ = blocks_per_row;
            let _ = dequantize_q8_0_row;
            Ok(w_kn)
        }
        WeightMatrix::Q4_0SoA {
            qs,
            scales,
            rows,
            cols,
            scales_per_row_u32,
        } => {
            let qs_h = dev.read_u32(qs).map_err(|e| e.to_string())?;
            let sc_h = dev.read_u32(scales).map_err(|e| e.to_string())?;
            let blocks_per_row = *cols / 32;
            let mut w_kn = vec![0u16; (*cols) * (*rows)];
            w_kn.par_chunks_mut(*rows)
                .enumerate()
                .for_each(|(c, dst_col)| {
                    let blk = c / 32;
                    let within = c % 32;
                    let half_idx = within & 15;
                    let word_idx = blk * 4 + (half_idx / 4);
                    let byte_shift = (half_idx % 4) * 8;
                    let hi_nibble = within >= 16;
                    for (r, dst) in dst_col.iter_mut().enumerate() {
                        let sw = sc_h[r * (*scales_per_row_u32) + (blk / 2)];
                        let s_bits = if blk % 2 == 0 {
                            (sw & 0xFFFF) as u16
                        } else {
                            (sw >> 16) as u16
                        };
                        let d = f16_bits_to_f32(s_bits);
                        let byte =
                            ((qs_h[r * blocks_per_row * 4 + word_idx] >> byte_shift) & 0xFF) as u8;
                        let nib = if hi_nibble { byte >> 4 } else { byte & 0x0F };
                        *dst = f32_to_f16_bits(d * ((nib as i32 - 8) as f32));
                    }
                });
            let _ = dequantize_q4_0_row;
            Ok(w_kn)
        }
        WeightMatrix::Q4KSoA {
            qs,
            scales_mins,
            rows,
            cols,
        } => {
            let rep = RepackedQ4K {
                rows: *rows,
                cols: *cols,
                qs: dev.read_u32(qs).map_err(|e| e.to_string())?,
                scales_mins: dev.read_u32(scales_mins).map_err(|e| e.to_string())?,
            };
            dequant_rows_via_fn(*rows, *cols, |r, dst| {
                dequantize_repacked_q4_k_row(&rep, r, dst)
            })
        }
        WeightMatrix::Q5KSoA {
            qs,
            qh,
            scales_mins,
            rows,
            cols,
        } => {
            let rep = RepackedQ5K {
                rows: *rows,
                cols: *cols,
                qs: dev.read_u32(qs).map_err(|e| e.to_string())?,
                qh: dev.read_u32(qh).map_err(|e| e.to_string())?,
                scales_mins: dev.read_u32(scales_mins).map_err(|e| e.to_string())?,
            };
            dequant_rows_via_fn(*rows, *cols, |r, dst| {
                dequantize_repacked_q5_k_row(&rep, r, dst)
            })
        }
        WeightMatrix::Q6KSoA {
            ql,
            qh,
            scales,
            rows,
            cols,
        } => {
            let rep = RepackedQ6K {
                rows: *rows,
                cols: *cols,
                ql: dev.read_u32(ql).map_err(|e| e.to_string())?,
                qh: dev.read_u32(qh).map_err(|e| e.to_string())?,
                scales: dev.read_u32(scales).map_err(|e| e.to_string())?,
            };
            dequant_rows_via_fn(*rows, *cols, |r, dst| {
                dequantize_repacked_q6_k_row(&rep, r, dst)
            })
        }
        WeightMatrix::Q4KDirect {
            raw_u32,
            rows,
            cols,
        } => {
            let words = dev.read_u32(raw_u32).map_err(|e| e.to_string())?;
            let raw_bytes: &[u8] = bytemuck::cast_slice(&words);
            let row_bytes = DType::Q4_K.row_bytes(*cols).map_err(|e| e.to_string())?;
            dequant_rows_via_fn(*rows, *cols, |r, dst| {
                dequantize_q4_k_row(&raw_bytes[r * row_bytes..(r + 1) * row_bytes], dst)
            })
        }
        WeightMatrix::Uq4Bf {
            qs,
            scales_mins,
            rows,
            cols,
            padded_rows,
        } => {
            let rep = RepackedUQ4Bf {
                rows: *rows,
                cols: *cols,
                padded_rows: *padded_rows,
                qs: dev.read_u32(qs).map_err(|e| e.to_string())?,
                scales_mins: dev.read_u32(scales_mins).map_err(|e| e.to_string())?,
            };
            dequant_rows_via_fn(*rows, *cols, |r, dst| dequantize_uq4_bf_row(&rep, r, dst))
        }
        WeightMatrix::UProg24 {
            plane_hi,
            plane_lo,
            scales,
            rows,
            cols,
            padded_rows,
        } => {
            let rep = RepackedUProg24 {
                rows: *rows,
                cols: *cols,
                padded_rows: *padded_rows,
                plane_hi: dev.read_u32(plane_hi).map_err(|e| e.to_string())?,
                plane_lo: dev.read_u32(plane_lo).map_err(|e| e.to_string())?,
                scales: dev.read_u32(scales).map_err(|e| e.to_string())?,
            };
            dequant_rows_via_fn(*rows, *cols, |r, dst| {
                dequantize_uprog24_row(&rep, r, dst, false)
            })
        }
        WeightMatrix::U3Tmac {
            bitplanes,
            scales,
            rows,
            cols,
            padded_rows,
        } => {
            let rep = RepackedU3Bp {
                rows: *rows,
                cols: *cols,
                padded_rows: *padded_rows,
                bitplanes: dev.read_u32(bitplanes).map_err(|e| e.to_string())?,
                scales: dev.read_u32(scales).map_err(|e| e.to_string())?,
            };
            dequant_rows_via_fn(*rows, *cols, |r, dst| dequantize_u3_tmac_row(&rep, r, dst))
        }
        WeightMatrix::U3Tmac64 {
            bitplanes,
            scales,
            rows,
            cols,
            padded_rows,
        } => {
            let rep = RepackedU3Tmac64 {
                rows: *rows,
                cols: *cols,
                padded_rows: *padded_rows,
                bitplanes: dev.read_u32(bitplanes).map_err(|e| e.to_string())?,
                scales: dev.read_u32(scales).map_err(|e| e.to_string())?,
            };
            dequant_rows_via_fn(*rows, *cols, |r, dst| {
                dequantize_u3_tmac_64_row(&rep, r, dst)
            })
        }
        WeightMatrix::U2Tmac {
            bitplanes,
            scales,
            rows,
            cols,
            padded_rows,
        } => {
            let rep = RepackedU2Tmac {
                rows: *rows,
                cols: *cols,
                padded_rows: *padded_rows,
                bitplanes: dev.read_u32(bitplanes).map_err(|e| e.to_string())?,
                scales: dev.read_u32(scales).map_err(|e| e.to_string())?,
            };
            dequant_rows_via_fn(*rows, *cols, |r, dst| dequantize_u2_tmac_row(&rep, r, dst))
        }
        WeightMatrix::U2I8 {
            plane_b2,
            scales,
            rows,
            cols,
            padded_rows,
        } => {
            let rep = RepackedU2I8 {
                rows: *rows,
                cols: *cols,
                padded_rows: *padded_rows,
                plane_b2: dev.read_u32(plane_b2).map_err(|e| e.to_string())?,
                scales: dev.read_u32(scales).map_err(|e| e.to_string())?,
            };
            dequant_rows_via_fn(*rows, *cols, |r, dst| dequantize_u2_i8_row(&rep, r, dst))
        }
        WeightMatrix::U2I8_64 {
            plane_b2,
            scales,
            rows,
            cols,
            padded_rows,
        } => {
            let rep = RepackedU2I8_64 {
                rows: *rows,
                cols: *cols,
                padded_rows: *padded_rows,
                plane_b2: dev.read_u32(plane_b2).map_err(|e| e.to_string())?,
                scales: dev.read_u32(scales).map_err(|e| e.to_string())?,
            };
            dequant_rows_via_fn(*rows, *cols, |r, dst| dequantize_u2_i8_64_row(&rep, r, dst))
        }
        WeightMatrix::U3Sliced {
            plane_b2,
            plane_b1,
            scales,
            rows,
            cols,
            padded_rows,
        } => {
            let rep = RepackedU3Sliced {
                rows: *rows,
                cols: *cols,
                padded_rows: *padded_rows,
                plane_b2: dev.read_u32(plane_b2).map_err(|e| e.to_string())?,
                plane_b1: dev.read_u32(plane_b1).map_err(|e| e.to_string())?,
                scales: dev.read_u32(scales).map_err(|e| e.to_string())?,
            };
            dequant_rows_via_fn(*rows, *cols, |r, dst| {
                dequantize_u3_sliced_row(&rep, r, dst, false)
            })
        }
        WeightMatrix::USpq3Ldlq {
            plane_b2,
            plane_b1,
            scales,
            outliers,
            rows,
            cols,
            padded_rows,
        } => {
            let rep = RepackedUSpq3Ldlq {
                dense: RepackedU3Sliced {
                    rows: *rows,
                    cols: *cols,
                    padded_rows: *padded_rows,
                    plane_b2: dev.read_u32(plane_b2).map_err(|e| e.to_string())?,
                    plane_b1: dev.read_u32(plane_b1).map_err(|e| e.to_string())?,
                    scales: dev.read_u32(scales).map_err(|e| e.to_string())?,
                },
                outliers: dev.read_u32(outliers).map_err(|e| e.to_string())?,
            };
            dequant_rows_via_fn(*rows, *cols, |r, dst| {
                dequantize_uspq3_ldlq_row(&rep, r, dst)
            })
        }
        WeightMatrix::URes24 {
            plane_base,
            scales_base,
            plane_res,
            scales_res,
            rows,
            cols,
            padded_rows,
        } => {
            let rep = RepackedURes24 {
                rows: *rows,
                cols: *cols,
                padded_rows: *padded_rows,
                plane_base: dev.read_u32(plane_base).map_err(|e| e.to_string())?,
                scales_base: dev.read_u32(scales_base).map_err(|e| e.to_string())?,
                plane_res: dev.read_u32(plane_res).map_err(|e| e.to_string())?,
                scales_res: dev.read_u32(scales_res).map_err(|e| e.to_string())?,
            };
            dequant_rows_via_fn(*rows, *cols, |r, dst| {
                dequantize_ures24_row(&rep, r, dst, false)
            })
        }
        WeightMatrix::UProg45 {
            plane_b4,
            plane_b1,
            scales,
            rows,
            cols,
            padded_rows,
        } => {
            let rep = RepackedUProg45 {
                rows: *rows,
                cols: *cols,
                padded_rows: *padded_rows,
                plane_b4: dev.read_u32(plane_b4).map_err(|e| e.to_string())?,
                plane_b1: dev.read_u32(plane_b1).map_err(|e| e.to_string())?,
                scales: dev.read_u32(scales).map_err(|e| e.to_string())?,
            };
            dequant_rows_via_fn(*rows, *cols, |r, dst| {
                dequantize_uprog45_row(&rep, r, dst, false)
            })
        }
        WeightMatrix::UProg46 {
            plane_b4,
            plane_b2,
            scales,
            rows,
            cols,
            padded_rows,
        } => {
            let rep = RepackedUProg46 {
                rows: *rows,
                cols: *cols,
                padded_rows: *padded_rows,
                plane_b4: dev.read_u32(plane_b4).map_err(|e| e.to_string())?,
                plane_b2: dev.read_u32(plane_b2).map_err(|e| e.to_string())?,
                scales: dev.read_u32(scales).map_err(|e| e.to_string())?,
            };
            dequant_rows_via_fn(*rows, *cols, |r, dst| {
                dequantize_uprog46_row(&rep, r, dst, 6)
            })
        }
        WeightMatrix::U8H {
            qs,
            scales,
            rows,
            cols,
            padded_rows,
        } => {
            let rep = RepackedU8H {
                rows: *rows,
                cols: *cols,
                padded_rows: *padded_rows,
                qs: dev.read_u32(qs).map_err(|e| e.to_string())?,
                scales: dev.read_u32(scales).map_err(|e| e.to_string())?,
            };
            dequant_rows_via_fn(*rows, *cols, |r, dst| dequantize_u8_h_row(&rep, r, dst))
        }
        WeightMatrix::UXshTcq {
            trellis_words,
            scales,
            rows,
            cols,
            padded_rows,
        } => {
            let rep = RepackedUXshTcq {
                rows: *rows,
                cols: *cols,
                padded_rows: *padded_rows,
                trellis_words: dev.read_u32(trellis_words).map_err(|e| e.to_string())?,
                scales: dev.read_u32(scales).map_err(|e| e.to_string())?,
            };
            dequant_rows_via_fn(*rows, *cols, |r, dst| dequantize_uxsh_tcq_row(&rep, r, dst))
        }
        WeightMatrix::RowChunked {
            chunks, rows, cols, ..
        } => {
            let mut full = vec![0u16; (*cols) * (*rows)];
            let mut row_off = 0usize;
            for chunk in chunks {
                let c_rows = chunk.rows();
                let c_kn = dequantize_weight_to_kn_f16(dev, chunk)?;
                for k in 0..*cols {
                    let dst = &mut full[k * (*rows) + row_off..k * (*rows) + row_off + c_rows];
                    let src = &c_kn[k * c_rows..(k + 1) * c_rows];
                    dst.copy_from_slice(src);
                }
                row_off += c_rows;
            }
            Ok(full)
        }
        WeightMatrix::HostSpilled(h) => {
            let staged = h.materialize_staged(dev);
            dequantize_weight_to_kn_f16(dev, &staged)
        }
    }
}

fn get_cached_kn_f16(
    dev: &UmaDevice,
    session: &NpuSession,
    weight: &WeightMatrix,
) -> Option<Arc<Vec<u16>>> {
    let key = weight_cache_key(weight);
    let expected_bytes = (weight.rows() as u64)
        .saturating_mul(weight.cols() as u64)
        .saturating_mul(2);
    match session.get_or_pin_f16_weights(key, expected_bytes, || {
        dequantize_weight_to_kn_f16(dev, weight)
    }) {
        Ok(opt) => opt,
        Err(e) => {
            session.record_fallback(format!("npu weight bridge error: {e}"));
            None
        }
    }
}

fn read_x_for_npu(
    dev: &UmaDevice,
    x: &GpuBuffer,
    batch: usize,
    cols: usize,
    x_is_pre_fwht: bool,
    weight_expects_fwht: bool,
) -> Option<Vec<f32>> {
    let needed = batch * cols;
    let mut x_h = dev.read_f32(x).ok()?;
    if x_h.len() < needed {
        return None;
    }
    x_h.truncate(needed);
    // `dequantize_weight_to_kn_f16` returns weights in the spatial domain; if the caller passed
    // block-32 FWHT-rotated activations (`x_is_pre_fwht && weight_expects_fwht`), invert the
    // self-inverse FWHT on the small `[batch, cols]` activation buffer so `x * W^T` matches exactly.
    if x_is_pre_fwht && weight_expects_fwht {
        fwht_blocks32(&mut x_h).ok()?;
    }
    Some(x_h)
}

/// Attempt to execute `out = x * weight^T` on the active [`NpuSession`], returning `true` if
/// NPU execution succeeded and wrote `out` back to GPU.
pub fn try_linear_npu(
    dev: &UmaDevice,
    session: &NpuSession,
    weight: &WeightMatrix,
    x: &GpuBuffer,
    out: &GpuBuffer,
    batch: usize,
    x_is_pre_fwht: bool,
) -> bool {
    let rows = weight.rows();
    let cols = weight.cols();
    let check_dtype = if session.supports_f16_gemm() {
        DType::F16
    } else {
        weight.dtype()
    };
    if !session.should_offload_prefill_gemm(check_dtype, batch, rows, cols) {
        return false;
    }

    if session.supports_f16_gemm() {
        let Some(w_kn) = get_cached_kn_f16(dev, session, weight) else {
            return false;
        };
        let Some(x_h) = read_x_for_npu(
            dev,
            x,
            batch,
            cols,
            x_is_pre_fwht,
            weight.expects_fwht_input(),
        ) else {
            return false;
        };
        if let Some(res) =
            session.try_gemm_f32_with_f16_weights(weight.dtype(), &x_h, &w_kn, batch, rows, cols)
        {
            let tmp = dev.create_f32(&res);
            crate::arch::copy_slice(dev, &tmp, out, 0, 0, res.len());
            return true;
        }
        return false;
    }

    // Legacy raw SoA path (used e.g. by ReferenceNpuGemm or raw integer backends without f16 graph).
    if x_is_pre_fwht && weight.expects_fwht_input() {
        return false;
    }
    match weight {
        WeightMatrix::Q8_0SoA {
            qs,
            scales,
            rows,
            cols,
            qs_row_stride_u32,
            scales_per_row_u32,
        } => {
            if let (Ok(qs_h), Ok(sc_h), Ok(x_h)) =
                (dev.read_u32(qs), dev.read_u32(scales), dev.read_f32(x))
                && let Some(res) = session.try_gemm_q8_0_soa(
                    &qs_h,
                    &sc_h,
                    &x_h,
                    batch,
                    *rows,
                    *cols,
                    *qs_row_stride_u32,
                    *scales_per_row_u32,
                )
            {
                let tmp = dev.create_f32(&res);
                crate::arch::copy_slice(dev, &tmp, out, 0, 0, res.len());
                return true;
            }
        }
        WeightMatrix::Q4_0SoA {
            qs,
            scales,
            rows,
            cols,
            scales_per_row_u32,
        } => {
            if let (Ok(qs_h), Ok(sc_h), Ok(x_h)) =
                (dev.read_u32(qs), dev.read_u32(scales), dev.read_f32(x))
                && let Some(res) = session.try_gemm_q4_0_soa(
                    &qs_h,
                    &sc_h,
                    &x_h,
                    batch,
                    *rows,
                    *cols,
                    *scales_per_row_u32,
                )
            {
                let tmp = dev.create_f32(&res);
                crate::arch::copy_slice(dev, &tmp, out, 0, 0, res.len());
                return true;
            }
        }
        _ => {}
    }
    false
}

/// Dispatch a pair of linear projections (`w_a`, `w_b`) sharing input `x`:
/// - When `npu` is active, `parallel_split` is enabled, and GPU is competitive (`gpu_gflops >= 0.30 * npu_gflops`),
///   execute `w_a` on GPU concurrently with `w_b` on NPU inside `std::thread::scope`.
/// - When NPU strongly dominates GPU (e.g. `win01` Hexagon V81 vs `Adreno wgpu`), fuse both through
///   `try_gemm_dual_f32_with_f16_weights` (sharing `X` in NPU SRAM/VTCM) when shapes match, or offload
///   each independently to NPU.
/// - Otherwise execute both on GPU cleanly.
#[allow(clippy::too_many_arguments)]
pub fn linear_pair_gpu_npu(
    dev: &UmaDevice,
    npu: Option<&NpuSession>,
    w_a: &WeightMatrix,
    w_b: &WeightMatrix,
    x: &GpuBuffer,
    out_a: &GpuBuffer,
    out_b: &GpuBuffer,
    partial_scratch: &GpuBuffer,
    batch: usize,
    x_is_pre_fwht: bool,
) {
    if let Some(session) = npu
        && session.supports_f16_gemm()
        && (session.should_parallel_split_gemm(DType::F16, batch, w_b.rows(), w_b.cols())
            || session.should_offload_prefill_gemm(DType::F16, batch, w_b.rows(), w_b.cols()))
    {
        let gpu_competitive = session.config.parallel_split
            && session.should_parallel_split_gemm(DType::F16, batch, w_b.rows(), w_b.cols())
            && session.calibration.gpu_prefill_gflops
                >= session.calibration.npu_prefill_gflops * 0.30;

        if gpu_competitive {
            if let (Some(wb_kn), Some(x_h)) = (
                get_cached_kn_f16(dev, session, w_b),
                read_x_for_npu(
                    dev,
                    x,
                    batch,
                    w_b.cols(),
                    x_is_pre_fwht,
                    w_b.expects_fwht_input(),
                ),
            ) {
                let npu_res: Option<Vec<f32>> = std::thread::scope(|s| {
                    let handle = s.spawn(|| {
                        session.try_gemm_f32_with_f16_weights_split(
                            w_b.dtype(),
                            &x_h,
                            &wb_kn,
                            batch,
                            w_b.rows(),
                            w_b.cols(),
                        )
                    });
                    if x_is_pre_fwht {
                        w_a.linear_pre_fwht(dev, x, out_a, partial_scratch, batch);
                    } else {
                        w_a.linear(dev, x, out_a, partial_scratch, batch);
                    }
                    let _ = dev.sync();
                    handle.join().ok().flatten()
                });
                if let Some(res_b) = npu_res {
                    let tmp_b = dev.create_f32(&res_b);
                    crate::arch::copy_slice(dev, &tmp_b, out_b, 0, 0, res_b.len());
                    session.record_concurrent_branch_op();
                    return;
                }
                // `w_a` already executed on GPU; finish `w_b` on GPU and return.
                if x_is_pre_fwht {
                    w_b.linear_pre_fwht(dev, x, out_b, partial_scratch, batch);
                } else {
                    w_b.linear(dev, x, out_b, partial_scratch, batch);
                }
                return;
            }
        } else if w_a.rows() == w_b.rows()
            && w_a.cols() == w_b.cols()
            && w_a.expects_fwht_input() == w_b.expects_fwht_input()
            && let (Some(wa_kn), Some(wb_kn), Some(x_h)) = (
                get_cached_kn_f16(dev, session, w_a),
                get_cached_kn_f16(dev, session, w_b),
                read_x_for_npu(
                    dev,
                    x,
                    batch,
                    w_a.cols(),
                    x_is_pre_fwht,
                    w_a.expects_fwht_input(),
                ),
            )
            && let Some((res_a, res_b)) = session.try_gemm_dual_f32_with_f16_weights(
                &x_h,
                &wa_kn,
                &wb_kn,
                batch,
                w_a.rows(),
                w_a.cols(),
            )
        {
            let tmp_a = dev.create_f32(&res_a);
            let tmp_b = dev.create_f32(&res_b);
            crate::arch::copy_slice(dev, &tmp_a, out_a, 0, 0, res_a.len());
            crate::arch::copy_slice(dev, &tmp_b, out_b, 0, 0, res_b.len());
            return;
        }
    }

    if x_is_pre_fwht {
        w_a.linear_pre_fwht_maybe_npu(dev, npu, x, out_a, partial_scratch, batch);
        w_b.linear_pre_fwht_maybe_npu(dev, npu, x, out_b, partial_scratch, batch);
    } else {
        w_a.linear_maybe_npu(dev, npu, x, out_a, partial_scratch, batch);
        w_b.linear_maybe_npu(dev, npu, x, out_b, partial_scratch, batch);
    }
}

/// Cached FP16 `[K, N]` host weight matrices `(gate, up, down)` for an MoE shared expert.
pub type SharedExpertWeights = (Arc<Vec<u16>>, Arc<Vec<u16>>, Arc<Vec<u16>>);

/// Pre-fetch (or dequantize & cache) FP16 `[K, N]` host weights for `(gate, up, down)`
/// before launching a scoped background NPU thread concurrently with GPU routed MoE.
pub fn prepare_shared_expert_weights(
    dev: &UmaDevice,
    session: &NpuSession,
    gate: &WeightMatrix,
    up: &WeightMatrix,
    down: &WeightMatrix,
) -> Option<SharedExpertWeights> {
    if !session.supports_f16_gemm() {
        return None;
    }
    if gate.rows() != up.rows() || gate.cols() != up.cols() || down.cols() != gate.rows() {
        return None;
    }
    let wg = get_cached_kn_f16(dev, session, gate)?;
    let wu = get_cached_kn_f16(dev, session, up)?;
    let wd = get_cached_kn_f16(dev, session, down)?;
    Some((wg, wu, wd))
}

#[inline]
fn gelu_tanh_f32(x: f32) -> f32 {
    const SQRT_2_OVER_PI: f32 = 0.797_884_6;
    const COEFF: f32 = 0.044_715;
    0.5 * x * (1.0 + (SQRT_2_OVER_PI * (x + COEFF * x * x * x)).tanh())
}

/// Execute `(gate, up) -> SwiGLU/GeGLU -> down` for an MoE shared expert purely on host/NPU
/// using pre-fetched `SharedExpertWeights` and unrotated spatial `x_host` (`[batch, h]`),
/// returning `[batch, h]` `Vec<f32>` without touching GPU `ExecutionScratch` (zero aliasing when
/// executed concurrently with GPU routed MoE inside `std::thread::scope`).
#[allow(clippy::too_many_arguments)]
pub fn run_shared_expert_host(
    session: &NpuSession,
    x_host: &[f32],
    gate: &WeightMatrix,
    up: &WeightMatrix,
    down: &WeightMatrix,
    weights: &SharedExpertWeights,
    batch: usize,
    use_geglu: bool,
) -> Option<Vec<f32>> {
    let (inter, h) = (gate.rows(), gate.cols());
    if x_host.len() != batch * h || up.rows() != inter || up.cols() != h || down.cols() != inter {
        return None;
    }
    let (wg, wu, wd) = weights;
    let (mut g_out, u_out) =
        session.try_gemm_dual_f32_with_f16_weights_split(x_host, wg, wu, batch, inter, h)?;
    if use_geglu {
        for (g, &u) in g_out.iter_mut().zip(u_out.iter()) {
            *g = gelu_tanh_f32(*g) * u;
        }
    } else {
        for (g, &u) in g_out.iter_mut().zip(u_out.iter()) {
            let silu = *g / (1.0 + (-*g).exp());
            *g = silu * u;
        }
    }
    let out = session.try_gemm_f32_with_f16_weights_split(
        down.dtype(),
        &g_out,
        wd,
        batch,
        down.rows(),
        down.cols(),
    )?;
    session.record_shared_expert_op();
    session.record_concurrent_branch_op();
    Some(out)
}

#[cfg(test)]
mod tests {
    use super::*;
    use dubu_core::{
        NpuMode, NpuOffloadConfig, quantize_u3_sliced, quantize_u8_h, quantize_uprog24,
    };
    use dubu_kernels::BackendPreference;

    fn upload_uprog24(dev: &UmaDevice, w: &[f32], rows: usize, cols: usize) -> WeightMatrix {
        let rep = quantize_uprog24(w, rows, cols).unwrap();
        WeightMatrix::UProg24 {
            plane_hi: dev.create_u32(&rep.plane_hi),
            plane_lo: dev.create_u32(&rep.plane_lo),
            scales: dev.create_u32(&rep.scales),
            rows,
            cols,
            padded_rows: rep.padded_rows,
        }
    }

    fn upload_u3_sliced(dev: &UmaDevice, w: &[f32], rows: usize, cols: usize) -> WeightMatrix {
        let rep = quantize_u3_sliced(w, rows, cols).unwrap();
        WeightMatrix::U3Sliced {
            plane_b2: dev.create_u32(&rep.plane_b2),
            plane_b1: dev.create_u32(&rep.plane_b1),
            scales: dev.create_u32(&rep.scales),
            rows,
            cols,
            padded_rows: rep.padded_rows,
        }
    }

    fn upload_u8_h(dev: &UmaDevice, w: &[f32], rows: usize, cols: usize) -> WeightMatrix {
        let rep = quantize_u8_h(w, rows, cols).unwrap();
        WeightMatrix::U8H {
            qs: dev.create_u32(&rep.qs),
            scales: dev.create_u32(&rep.scales),
            rows,
            cols,
            padded_rows: rep.padded_rows,
        }
    }

    #[test]
    fn fwht_v3_weights_npu_bridge_matches_gpu_linear_and_concurrent_split() {
        let dev = UmaDevice::init(BackendPreference::Auto).unwrap();
        let (batch, rows, cols) = (32usize, 64usize, 128usize);
        let w1: Vec<f32> = (0..rows * cols)
            .map(|i| (((i * 13) % 41) as f32 - 20.0) * 0.015)
            .collect();
        let w2: Vec<f32> = (0..rows * cols)
            .map(|i| (((i * 17) % 37) as f32 - 18.0) * 0.015)
            .collect();
        let x: Vec<f32> = (0..batch * cols)
            .map(|i| (((i * 7) % 31) as f32 - 15.0) * 0.02)
            .collect();

        let x_buf = dev.create_f32(&x);
        let partial = dev.empty_f32(batch * cols.max(rows) * 4);
        let gpu_out = dev.empty_f32(batch * rows);
        let npu_out = dev.empty_f32(batch * rows);

        let session = NpuSession::with_reference_executor(NpuOffloadConfig {
            mode: NpuMode::Hybrid,
            prefill_min_batch: 16,
            min_speedup_ratio: 1.0,
            ..NpuOffloadConfig::default()
        });

        for wm in [
            upload_uprog24(&dev, &w1, rows, cols),
            upload_u3_sliced(&dev, &w1, rows, cols),
            upload_u8_h(&dev, &w1, rows, cols),
        ] {
            wm.linear(&dev, &x_buf, &gpu_out, &partial, batch);
            wm.linear_maybe_npu(&dev, Some(&session), &x_buf, &npu_out, &partial, batch);
            let g = dev.read_f32(&gpu_out).unwrap();
            let n = dev.read_f32(&npu_out).unwrap();
            let max_err = g
                .iter()
                .zip(n.iter())
                .map(|(a, b)| (a - b).abs())
                .fold(0.0f32, f32::max);
            assert!(
                max_err < 1e-2,
                "{:?} NPU bridge vs GPU linear max_err={max_err}",
                wm.dtype()
            );
        }

        // Concurrent GPU || NPU dual-branch parity.
        let wa = upload_uprog24(&dev, &w1, rows, cols);
        let wb = upload_uprog24(&dev, &w2, rows, cols);
        let ref_a = dev.empty_f32(batch * rows);
        let ref_b = dev.empty_f32(batch * rows);
        wa.linear(&dev, &x_buf, &ref_a, &partial, batch);
        wb.linear(&dev, &x_buf, &ref_b, &partial, batch);

        let out_a = dev.empty_f32(batch * rows);
        let out_b = dev.empty_f32(batch * rows);
        let mut session_conc = NpuSession::with_reference_executor(NpuOffloadConfig {
            mode: NpuMode::Prefill,
            prefill_min_batch: 16,
            parallel_split: true,
            min_speedup_ratio: 1.0,
            ..NpuOffloadConfig::default()
        });
        session_conc.calibration.gpu_prefill_gflops = 2000.0;
        session_conc.calibration.npu_prefill_gflops = 4000.0;
        session_conc.calibration.handoff_overhead_us = 0.0;

        linear_pair_gpu_npu(
            &dev,
            Some(&session_conc),
            &wa,
            &wb,
            &x_buf,
            &out_a,
            &out_b,
            &partial,
            batch,
            false,
        );
        let ga = dev.read_f32(&ref_a).unwrap();
        let gb = dev.read_f32(&ref_b).unwrap();
        let ca = dev.read_f32(&out_a).unwrap();
        let cb = dev.read_f32(&out_b).unwrap();
        let err_a = ga
            .iter()
            .zip(ca.iter())
            .map(|(u, v)| (u - v).abs())
            .fold(0.0f32, f32::max);
        let err_b = gb
            .iter()
            .zip(cb.iter())
            .map(|(u, v)| (u - v).abs())
            .fold(0.0f32, f32::max);
        assert!(err_a < 1e-2 && err_b < 1e-2, "err_a={err_a} err_b={err_b}");
        assert!(session_conc.stats().concurrent_branch_ops >= 1);
        assert!(session_conc.weight_cache_used_bytes() > 0);
    }
}
