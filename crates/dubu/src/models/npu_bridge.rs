//! Zero-readback bounded-RAM bridge between `dubu-models` [`WeightMatrix`] formats and `dubu-npu`.
//!
//! Converts any quantized or packed `WeightMatrix` (including Row-Quad Hadamard formats) into
//! transposed `[K, N]` FP16 weights cached inside `NpuSession`'s bounded `HostFp16WeightCache`,
//! and provides [`linear_pair_gpu_npu`] for concurrent GPU||NPU branch execution.

use std::sync::Arc;

use crate::core::{
    DType, NpuZeroCopyKind, RepackedQ4K, RepackedQ5K, RepackedQ6K, RepackedU2I8, RepackedU2I8_64,
    RepackedU3Sliced, RepackedU8H, RepackedUProg24, RepackedUProg45, RepackedUProg46,
    RepackedURes24, RepackedUSpq3Ldlq, dequantize_q4_0_row, dequantize_q4_k_row,
    dequantize_q8_0_row, dequantize_repacked_q4_k_row, dequantize_repacked_q5_k_row,
    dequantize_repacked_q6_k_row, dequantize_u2_i8_64_row, dequantize_u2_i8_row,
    dequantize_u3_sliced_row, dequantize_u8_h_row, dequantize_uprog24_row, dequantize_uprog45_row,
    dequantize_uprog46_row, dequantize_ures24_row, dequantize_uspq3_ldlq_row, f16_bits_to_f32,
    f32_to_f16_bits, fwht_blocks32,
};
use crate::kernels::{Device, GpuBuffer};
use crate::models::config::{FfnActivation, ModelConfig};
use crate::npu::NpuSession;
use half::bf16;
use rayon::prelude::*;
use std::collections::{HashMap, VecDeque};
use std::sync::{Mutex, OnceLock};
use std::time::Instant;

use crate::models::scratch::WeightMatrix;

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
    F: Fn(usize, &mut [f32]) -> crate::core::Result<()> + Sync,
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
    dev: &Device,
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
    dev: &Device,
    session: &NpuSession,
    weight: &WeightMatrix,
) -> Option<Arc<Vec<u16>>> {
    let key = weight_cache_key(weight);
    if session.should_use_nonblocking_weight_cache() {
        return session.get_cached_f16_object_if_ready(crate::objects::ObjectId(key));
    }
    let expected_bytes = (weight.rows() as u64)
        .saturating_mul(weight.cols() as u64)
        .saturating_mul(2);
    match session.get_or_pin_f16_object(crate::objects::ObjectId(key), expected_bytes, || {
        dequantize_weight_to_kn_f16(dev, weight)
    }) {
        Ok(opt) => opt,
        Err(e) => {
            session.record_fallback(format!("npu weight bridge error: {e}"));
            None
        }
    }
}

/// Synchronously pre-warm and pin transposed `[K, N]` FP16 weights for the given matrices inside
/// `session`'s bounded `HostFp16WeightCache` (`max_npu_ram_bytes`).
pub fn prewarm_layer_weights_bounded(
    dev: &Device,
    session: &NpuSession,
    weights: &[&WeightMatrix],
) -> usize {
    prewarm_layer_weights_bounded_timed(dev, session, weights, None)
}

/// Time-capped variant of [`prewarm_layer_weights_bounded`]. Stops immediately once `max_duration`
/// elapses or `max_npu_ram_bytes` cannot fit the next matrix.
pub fn prewarm_layer_weights_bounded_timed(
    dev: &Device,
    session: &NpuSession,
    weights: &[&WeightMatrix],
    max_duration: Option<std::time::Duration>,
) -> usize {
    if !session.supports_f16_gemm() || session.is_circuit_open() {
        return 0;
    }
    let max_bytes = session
        .config
        .max_npu_ram_bytes
        .unwrap_or(2 * 1024 * 1024 * 1024);
    if max_bytes == 0 {
        return 0;
    }
    let t0 = Instant::now();
    let mut warmed = 0usize;
    for &weight in weights {
        if max_duration.is_some_and(|limit| t0.elapsed() >= limit) {
            break;
        }
        let rows = weight.rows();
        let cols = weight.cols();
        if rows == 0 || cols == 0 {
            continue;
        }
        let expected_bytes = (rows as u64).saturating_mul(cols as u64).saturating_mul(2);
        if expected_bytes == 0 {
            continue;
        }
        let key = weight_cache_key(weight);
        if session
            .get_cached_f16_object_if_ready(crate::objects::ObjectId(key))
            .is_some()
        {
            warmed += 1;
            continue;
        }
        if session
            .weight_cache_used_bytes()
            .saturating_add(expected_bytes)
            > max_bytes
        {
            break;
        }
        match session.get_or_pin_f16_object(crate::objects::ObjectId(key), expected_bytes, || {
            dequantize_weight_to_kn_f16(dev, weight)
        }) {
            Ok(Some(_)) => {
                warmed += 1;
            }
            Ok(None) => {
                break;
            }
            Err(e) => {
                tracing::debug!(error = %e, rows, cols, "NPU weight pre-warm skipped matrix");
            }
        }
    }
    warmed
}

fn read_x_for_npu(
    dev: &Device,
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

fn quant_graphs_enabled() -> bool {
    std::env::var_os("DUBU_NPU_QUANT_GRAPHS").is_none_or(|v| v != "0")
}

enum QuantWeightPayload {
    Q4 {
        q4_packed: Arc<Vec<u8>>,
        scales_f16: Arc<Vec<u16>>,
        block_size: usize,
    },
    Q8 {
        q8: Arc<Vec<i8>>,
        scales_f16: Arc<Vec<u16>>,
        block_size: usize,
    },
}

impl QuantWeightPayload {
    fn byte_len(&self) -> u64 {
        match self {
            Self::Q4 {
                q4_packed,
                scales_f16,
                ..
            } => (q4_packed.len() as u64).saturating_add((scales_f16.len() as u64) * 2),
            Self::Q8 { q8, scales_f16, .. } => {
                (q8.len() as u64).saturating_add((scales_f16.len() as u64) * 2)
            }
        }
    }

    fn clone_handles(&self) -> Self {
        match self {
            Self::Q4 {
                q4_packed,
                scales_f16,
                block_size,
            } => Self::Q4 {
                q4_packed: Arc::clone(q4_packed),
                scales_f16: Arc::clone(scales_f16),
                block_size: *block_size,
            },
            Self::Q8 {
                q8,
                scales_f16,
                block_size,
            } => Self::Q8 {
                q8: Arc::clone(q8),
                scales_f16: Arc::clone(scales_f16),
                block_size: *block_size,
            },
        }
    }
}

struct QuantWeightCache {
    used_bytes: u64,
    entries: HashMap<u64, QuantWeightPayload>,
    order: VecDeque<u64>,
}

impl QuantWeightCache {
    fn get(&mut self, key: u64) -> Option<QuantWeightPayload> {
        let val = self.entries.get(&key)?.clone_handles();
        if let Some(pos) = self.order.iter().position(|&k| k == key) {
            self.order.remove(pos);
            self.order.push_back(key);
        }
        Some(val)
    }

    fn insert(&mut self, key: u64, payload: QuantWeightPayload, max_bytes: u64) {
        let bytes = payload.byte_len();
        if max_bytes == 0 || bytes > max_bytes {
            return;
        }
        if let Some(prev) = self.entries.remove(&key) {
            self.used_bytes = self.used_bytes.saturating_sub(prev.byte_len());
            if let Some(pos) = self.order.iter().position(|&k| k == key) {
                self.order.remove(pos);
            }
        }
        while self.used_bytes.saturating_add(bytes) > max_bytes {
            let Some(oldest) = self.order.pop_front() else {
                break;
            };
            if let Some(removed) = self.entries.remove(&oldest) {
                self.used_bytes = self.used_bytes.saturating_sub(removed.byte_len());
            }
        }
        self.used_bytes = self.used_bytes.saturating_add(bytes);
        self.entries.insert(key, payload);
        self.order.push_back(key);
    }
}

fn extract_q8_0_compact(
    dev: &Device,
    qs: &GpuBuffer,
    scales: &GpuBuffer,
    rows: usize,
    cols: usize,
    qs_row_stride_u32: usize,
    scales_per_row_u32: usize,
) -> Result<(Vec<i8>, Vec<u16>), String> {
    if !cols.is_multiple_of(32) {
        return Err("Q8_0 cols must be divisible by 32".into());
    }
    let blocks_per_row = cols / 32;
    if qs_row_stride_u32 < blocks_per_row * 8 || scales_per_row_u32 < blocks_per_row.div_ceil(2) {
        return Err("Q8_0SoA stride smaller than row layout".into());
    }
    let qs_h = dev.read_u32(qs).map_err(|e| e.to_string())?;
    let sc_h = dev.read_u32(scales).map_err(|e| e.to_string())?;
    if qs_h.len() < rows * qs_row_stride_u32 || sc_h.len() < rows * scales_per_row_u32 {
        return Err("Q8_0SoA buffer smaller than declared matrix".into());
    }
    let mut w_q8 = vec![0i8; rows * cols];
    let mut w_scales = vec![0u16; rows * blocks_per_row];
    w_q8.par_chunks_mut(cols)
        .zip(w_scales.par_chunks_mut(blocks_per_row))
        .enumerate()
        .for_each(|(r, (q_dst, s_dst))| {
            let q_row = &qs_h[r * qs_row_stride_u32..];
            let s_row = &sc_h[r * scales_per_row_u32..];
            for blk in 0..blocks_per_row {
                let sw = s_row[blk / 2];
                s_dst[blk] = if blk % 2 == 0 {
                    (sw & 0xFFFF) as u16
                } else {
                    (sw >> 16) as u16
                };
                let dst_blk = &mut q_dst[blk * 32..(blk + 1) * 32];
                for w in 0..8 {
                    let bytes = q_row[blk * 8 + w].to_le_bytes();
                    dst_blk[w * 4] = bytes[0] as i8;
                    dst_blk[w * 4 + 1] = bytes[1] as i8;
                    dst_blk[w * 4 + 2] = bytes[2] as i8;
                    dst_blk[w * 4 + 3] = bytes[3] as i8;
                }
            }
        });
    Ok((w_q8, w_scales))
}

fn extract_q4_0_compact(
    dev: &Device,
    qs: &GpuBuffer,
    scales: &GpuBuffer,
    rows: usize,
    cols: usize,
    scales_per_row_u32: usize,
) -> Result<(Vec<u8>, Vec<u16>), String> {
    if !cols.is_multiple_of(32) {
        return Err("Q4_0 cols must be divisible by 32".into());
    }
    let blocks_per_row = cols / 32;
    if scales_per_row_u32 < blocks_per_row.div_ceil(2) {
        return Err("Q4_0SoA scale stride smaller than row layout".into());
    }
    let qs_h = dev.read_u32(qs).map_err(|e| e.to_string())?;
    let sc_h = dev.read_u32(scales).map_err(|e| e.to_string())?;
    if qs_h.len() < rows * blocks_per_row * 4 || sc_h.len() < rows * scales_per_row_u32 {
        return Err("Q4_0SoA buffer smaller than declared matrix".into());
    }
    let mut w_q4 = vec![0u8; rows * blocks_per_row * 16];
    let mut w_scales = vec![0u16; rows * blocks_per_row];
    w_q4.par_chunks_mut(blocks_per_row * 16)
        .zip(w_scales.par_chunks_mut(blocks_per_row))
        .enumerate()
        .for_each(|(r, (q_dst, s_dst))| {
            let q_row = &qs_h[r * blocks_per_row * 4..];
            let s_row = &sc_h[r * scales_per_row_u32..];
            for blk in 0..blocks_per_row {
                let sw = s_row[blk / 2];
                s_dst[blk] = if blk % 2 == 0 {
                    (sw & 0xFFFF) as u16
                } else {
                    (sw >> 16) as u16
                };
                let dst_blk = &mut q_dst[blk * 16..(blk + 1) * 16];
                for w in 0..4 {
                    let bytes = q_row[blk * 4 + w].to_le_bytes();
                    dst_blk[w * 4..w * 4 + 4].copy_from_slice(&bytes);
                }
            }
        });
    Ok((w_q4, w_scales))
}

fn get_cached_quant_payload(
    dev: &Device,
    session: &NpuSession,
    weight: &WeightMatrix,
) -> Option<QuantWeightPayload> {
    static QUANT_CACHE: OnceLock<Mutex<QuantWeightCache>> = OnceLock::new();
    let max_bytes = session
        .config
        .max_npu_ram_bytes
        .unwrap_or(2 * 1024 * 1024 * 1024);
    let key = weight_cache_key(weight);
    let cache = QUANT_CACHE.get_or_init(|| {
        Mutex::new(QuantWeightCache {
            used_bytes: 0,
            entries: HashMap::new(),
            order: VecDeque::new(),
        })
    });
    if let Ok(mut guard) = cache.lock()
        && let Some(hit) = guard.get(key)
    {
        return Some(hit);
    }
    let built = match weight {
        WeightMatrix::Q4_0SoA {
            qs,
            scales,
            rows,
            cols,
            scales_per_row_u32,
        } => {
            let (q4, sc) =
                extract_q4_0_compact(dev, qs, scales, *rows, *cols, *scales_per_row_u32).ok()?;
            QuantWeightPayload::Q4 {
                q4_packed: Arc::new(q4),
                scales_f16: Arc::new(sc),
                block_size: 32,
            }
        }
        WeightMatrix::Q8_0SoA {
            qs,
            scales,
            rows,
            cols,
            qs_row_stride_u32,
            scales_per_row_u32,
        } => {
            let (q8, sc) = extract_q8_0_compact(
                dev,
                qs,
                scales,
                *rows,
                *cols,
                *qs_row_stride_u32,
                *scales_per_row_u32,
            )
            .ok()?;
            QuantWeightPayload::Q8 {
                q8: Arc::new(q8),
                scales_f16: Arc::new(sc),
                block_size: 32,
            }
        }
        _ => return None,
    };
    if max_bytes > 0
        && built.byte_len() <= max_bytes
        && let Ok(mut guard) = cache.lock()
    {
        guard.insert(key, built.clone_handles(), max_bytes);
    }
    Some(built)
}

struct NpuSliceScratch {
    dev_id: usize,
    x_gpu: GpuBuffer,
    out_gpu: GpuBuffer,
    x_npu: GpuBuffer,
    out_npu: GpuBuffer,
}

fn acquire_m_split_scratch(
    dev: &Device,
    x_gpu_len: usize,
    out_gpu_len: usize,
    x_npu_len: usize,
    out_npu_len: usize,
) -> (GpuBuffer, GpuBuffer, GpuBuffer, GpuBuffer) {
    static SCRATCH: OnceLock<Mutex<Option<NpuSliceScratch>>> = OnceLock::new();
    let dev_id = dev as *const Device as usize;
    let pool = SCRATCH.get_or_init(|| Mutex::new(None));
    if let Ok(mut guard) = pool.lock() {
        let reuse = guard.as_ref().is_some_and(|s| s.dev_id == dev_id);
        if !reuse {
            *guard = Some(NpuSliceScratch {
                dev_id,
                x_gpu: dev.empty_f32(x_gpu_len.next_power_of_two()),
                out_gpu: dev.empty_f32(out_gpu_len.next_power_of_two()),
                x_npu: dev.empty_f32(x_npu_len.max(1).next_power_of_two()),
                out_npu: dev.empty_f32(out_npu_len.max(1).next_power_of_two()),
            });
        }
        if let Some(s) = guard.as_mut() {
            if s.x_gpu.len < x_gpu_len {
                s.x_gpu = dev.empty_f32(x_gpu_len.next_power_of_two());
            }
            if s.out_gpu.len < out_gpu_len {
                s.out_gpu = dev.empty_f32(out_gpu_len.next_power_of_two());
            }
            if s.x_npu.len < x_npu_len {
                s.x_npu = dev.empty_f32(x_npu_len.max(1).next_power_of_two());
            }
            if s.out_npu.len < out_npu_len {
                s.out_npu = dev.empty_f32(out_npu_len.max(1).next_power_of_two());
            }
            return (
                s.x_gpu.slice_elems(0, x_gpu_len),
                s.out_gpu.slice_elems(0, out_gpu_len),
                s.x_npu.slice_elems(0, x_npu_len.max(1)),
                s.out_npu.slice_elems(0, out_npu_len.max(1)),
            );
        }
    }
    (
        dev.empty_f32(x_gpu_len),
        dev.empty_f32(out_gpu_len),
        dev.empty_f32(x_npu_len.max(1)),
        dev.empty_f32(out_npu_len.max(1)),
    )
}

/// Execute a single linear projection split along the token (`M`) dimension concurrently across
/// GPU (`[0..m_gpu]`) and NPU (`[m_gpu..batch]`) when calibrated throughput predicts overlap speedup.
/// Returns `true` when executed via `M`-split, or `false` so the caller falls through cleanly.
#[allow(clippy::too_many_arguments)]
pub fn try_linear_m_split_gpu_npu(
    dev: &Device,
    npu: Option<&NpuSession>,
    weight: &WeightMatrix,
    x: &GpuBuffer,
    out: &GpuBuffer,
    partial_scratch: &GpuBuffer,
    batch: usize,
    x_is_pre_fwht: bool,
) -> bool {
    let Some(session) = npu else {
        return false;
    };
    if !session.supports_f16_gemm() {
        return false;
    }
    let rows = weight.rows();
    let cols = weight.cols();
    let zero_copy_capable = !(x_is_pre_fwht && weight.expects_fwht_input())
        && session.capability.zero_copy != NpuZeroCopyKind::None;
    let split = if session.config.mode == crate::core::NpuMode::Auto {
        session.plan_hetero_m_split(batch, rows, cols, zero_copy_capable)
    } else {
        session.compute_m_split(DType::F16, batch, rows, cols)
    };
    let Some((m_gpu, m_npu)) = split else {
        return false;
    };
    let Some(w_kn) = get_cached_kn_f16(dev, session, weight) else {
        return false;
    };
    let (x_gpu_slice, out_gpu_slice, x_npu_slice, out_npu_slice) =
        acquire_m_split_scratch(dev, m_gpu * cols, m_gpu * rows, m_npu * cols, m_npu * rows);
    crate::models::arch::copy_slice(dev, x, &x_gpu_slice, 0, 0, m_gpu * cols);

    enum MSplitOutcome {
        ZeroCopy(u64),
        Host(Vec<f32>),
        NumericalDecline,
        Failed,
    }

    let can_zero_copy = !(x_is_pre_fwht && weight.expects_fwht_input());
    if can_zero_copy {
        crate::models::arch::copy_slice(dev, x, &x_npu_slice, m_gpu * cols, 0, m_npu * cols);
        // Ensure slice copies are visible before NPU reads `x_npu_slice` on the scoped thread.
        let _ = dev.sync();
        let outcome = std::thread::scope(|s| {
            let h = s.spawn(|| {
                let t_zc = Instant::now();
                match session.try_gemm_gpu_buffers_ex(
                    dev,
                    &x_npu_slice,
                    &out_npu_slice,
                    &w_kn,
                    m_npu,
                    rows,
                    cols,
                ) {
                    crate::npu::ZeroCopyGemmStatus::Executed => {
                        return MSplitOutcome::ZeroCopy(t_zc.elapsed().as_micros() as u64);
                    }
                    crate::npu::ZeroCopyGemmStatus::NumericalDecline => {
                        // Do NOT waste a GPU->CPU readback retrying a tensor rejected by guard.
                        return MSplitOutcome::NumericalDecline;
                    }
                    crate::npu::ZeroCopyGemmStatus::Unavailable => {}
                }
                let t_rd = Instant::now();
                let x_npu = read_x_for_npu(dev, &x_npu_slice, m_npu, cols, false, false);
                session.record_handoff_us(t_rd.elapsed().as_micros() as u64);
                let Some(x_npu) = x_npu else {
                    return MSplitOutcome::Failed;
                };
                match session.try_gemm_f32_with_f16_weights_split(
                    weight.dtype(),
                    &x_npu,
                    &w_kn,
                    m_npu,
                    rows,
                    cols,
                ) {
                    Some(res) => MSplitOutcome::Host(res),
                    None => MSplitOutcome::Failed,
                }
            });
            if x_is_pre_fwht {
                weight.linear_pre_fwht(dev, &x_gpu_slice, &out_gpu_slice, partial_scratch, m_gpu);
            } else {
                weight.linear(dev, &x_gpu_slice, &out_gpu_slice, partial_scratch, m_gpu);
            }
            let _ = dev.sync();
            h.join().unwrap_or(MSplitOutcome::Failed)
        });
        return match outcome {
            MSplitOutcome::ZeroCopy(_us) => {
                crate::models::arch::copy_slice(dev, &out_gpu_slice, out, 0, 0, m_gpu * rows);
                crate::models::arch::copy_slice(
                    dev,
                    &out_npu_slice,
                    out,
                    0,
                    m_gpu * rows,
                    m_npu * rows,
                );
                session.record_concurrent_branch_op();
                true
            }
            MSplitOutcome::Host(res_npu) => {
                crate::models::arch::copy_slice(dev, &out_gpu_slice, out, 0, 0, m_gpu * rows);
                let t_up = Instant::now();
                let tmp_npu = dev.create_f32(&res_npu);
                crate::models::arch::copy_slice(dev, &tmp_npu, out, 0, m_gpu * rows, res_npu.len());
                session.record_handoff_us(t_up.elapsed().as_micros() as u64);
                session.record_concurrent_branch_op();
                true
            }
            MSplitOutcome::NumericalDecline => {
                // `m_gpu` slice already computed on GPU; finish `m_npu` directly on GPU.
                if x_is_pre_fwht {
                    weight.linear_pre_fwht(
                        dev,
                        &x_npu_slice,
                        &out_npu_slice,
                        partial_scratch,
                        m_npu,
                    );
                } else {
                    weight.linear(dev, &x_npu_slice, &out_npu_slice, partial_scratch, m_npu);
                }
                crate::models::arch::copy_slice(dev, &out_gpu_slice, out, 0, 0, m_gpu * rows);
                crate::models::arch::copy_slice(
                    dev,
                    &out_npu_slice,
                    out,
                    0,
                    m_gpu * rows,
                    m_npu * rows,
                );
                true
            }
            MSplitOutcome::Failed => false,
        };
    }

    let t_rd = Instant::now();
    let x_full = read_x_for_npu(
        dev,
        x,
        batch,
        cols,
        x_is_pre_fwht,
        weight.expects_fwht_input(),
    );
    session.record_handoff_us(t_rd.elapsed().as_micros() as u64);
    let Some(x_full) = x_full else {
        return false;
    };
    let x_npu = &x_full[m_gpu * cols..batch * cols];

    let npu_res: Option<Vec<f32>> = std::thread::scope(|s| {
        let h = s.spawn(|| {
            session.try_gemm_f32_with_f16_weights_split(
                weight.dtype(),
                x_npu,
                &w_kn,
                m_npu,
                rows,
                cols,
            )
        });
        if x_is_pre_fwht {
            weight.linear_pre_fwht(dev, &x_gpu_slice, &out_gpu_slice, partial_scratch, m_gpu);
        } else {
            weight.linear(dev, &x_gpu_slice, &out_gpu_slice, partial_scratch, m_gpu);
        }
        let _ = dev.sync();
        h.join().ok().flatten()
    });
    let Some(res_npu) = npu_res else {
        return false;
    };
    crate::models::arch::copy_slice(dev, &out_gpu_slice, out, 0, 0, m_gpu * rows);
    let t_up = Instant::now();
    let tmp_npu = dev.create_f32(&res_npu);
    crate::models::arch::copy_slice(dev, &tmp_npu, out, 0, m_gpu * rows, res_npu.len());
    session.record_handoff_us(t_up.elapsed().as_micros() as u64);
    session.record_concurrent_branch_op();
    true
}

/// Attempt to execute `out = x * weight^T` on the active [`NpuSession`], returning `true` if
/// NPU execution succeeded and wrote `out` back to GPU.
pub fn try_linear_npu(
    dev: &Device,
    session: &NpuSession,
    weight: &WeightMatrix,
    x: &GpuBuffer,
    out: &GpuBuffer,
    batch: usize,
    x_is_pre_fwht: bool,
) -> bool {
    let rows = weight.rows();
    let cols = weight.cols();

    // Native quantized weight path (avoids 4x FP16 weight expansion when backend supports it).
    if !x_is_pre_fwht
        && quant_graphs_enabled()
        && matches!(
            weight,
            WeightMatrix::Q4_0SoA { .. } | WeightMatrix::Q8_0SoA { .. }
        )
        && session.supports_quantized_gemm(weight.dtype())
        && session.should_offload_prefill_gemm(weight.dtype(), batch, rows, cols)
        && let Some(payload) = get_cached_quant_payload(dev, session, weight)
    {
        let t_rd = Instant::now();
        let x_h = read_x_for_npu(dev, x, batch, cols, false, false);
        session.record_handoff_us(t_rd.elapsed().as_micros() as u64);
        if let Some(x_h) = x_h {
            let res = match payload {
                QuantWeightPayload::Q4 {
                    q4_packed,
                    scales_f16,
                    block_size,
                } => session.try_gemm_f32_with_q4_weights(
                    &x_h,
                    &q4_packed,
                    &scales_f16,
                    batch,
                    rows,
                    cols,
                    block_size,
                ),
                QuantWeightPayload::Q8 {
                    q8,
                    scales_f16,
                    block_size,
                } => session.try_gemm_f32_with_q8_weights(
                    &x_h,
                    &q8,
                    &scales_f16,
                    batch,
                    rows,
                    cols,
                    block_size,
                ),
            };
            if let Some(res) = res {
                let t_up = Instant::now();
                let tmp = dev.create_f32(&res);
                crate::models::arch::copy_slice(dev, &tmp, out, 0, 0, res.len());
                session.record_handoff_us(t_up.elapsed().as_micros() as u64);
                return true;
            }
        }
    }

    let check_dtype = if session.supports_f16_gemm() {
        DType::F16
    } else {
        weight.dtype()
    };
    if !session.should_offload_prefill_gemm(check_dtype, batch, rows, cols) {
        return false;
    }

    if session.supports_f16_gemm() {
        let wkey = weight_cache_key(weight);
        if session.is_weight_rejected(wkey) {
            return false;
        }
        let Some(w_kn) = get_cached_kn_f16(dev, session, weight) else {
            return false;
        };
        if !(x_is_pre_fwht && weight.expects_fwht_input())
            && session
                .try_gemm_gpu_buffers(dev, x, out, &w_kn, batch, rows, cols)
                .is_some_and(|ok| ok)
        {
            return true;
        }
        let t_rd = Instant::now();
        let x_h = read_x_for_npu(
            dev,
            x,
            batch,
            cols,
            x_is_pre_fwht,
            weight.expects_fwht_input(),
        );
        session.record_handoff_us(t_rd.elapsed().as_micros() as u64);
        let Some(x_h) = x_h else {
            return false;
        };
        if let Some(res) =
            session.try_gemm_f32_with_f16_weights(weight.dtype(), &x_h, &w_kn, batch, rows, cols)
        {
            let t_up = Instant::now();
            let tmp = dev.create_f32(&res);
            crate::models::arch::copy_slice(dev, &tmp, out, 0, 0, res.len());
            session.record_handoff_us(t_up.elapsed().as_micros() as u64);
            return true;
        }
        if !session.is_circuit_open() {
            session.mark_weight_rejected(wkey);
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
                crate::models::arch::copy_slice(dev, &tmp, out, 0, 0, res.len());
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
                crate::models::arch::copy_slice(dev, &tmp, out, 0, 0, res.len());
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
/// - When NPU strongly dominates GPU (e.g. Snapdragon X2 Hexagon V81 vs `Adreno wgpu`), fuse both through
///   `try_gemm_dual_f32_with_f16_weights` (sharing `X` in NPU SRAM/VTCM) when shapes match, or offload
///   each independently to NPU.
/// - Otherwise execute both on GPU cleanly.
#[allow(clippy::too_many_arguments)]
pub fn linear_pair_gpu_npu(
    dev: &Device,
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
        // Under non-blocking weight caching (e.g. `NpuMode::Auto`), skip straight to GPU on cache
        // miss so we never stall TTFT on lazy CPU FP16 dequantization or host activation readback.
        let nonblocking_miss = session.should_use_nonblocking_weight_cache()
            && session
                .get_cached_f16_object_if_ready(crate::objects::ObjectId(weight_cache_key(w_b)))
                .is_none();
        if nonblocking_miss {
            if x_is_pre_fwht {
                w_a.linear_pre_fwht(dev, x, out_a, partial_scratch, batch);
                w_b.linear_pre_fwht(dev, x, out_b, partial_scratch, batch);
            } else {
                w_a.linear(dev, x, out_a, partial_scratch, batch);
                w_b.linear(dev, x, out_b, partial_scratch, batch);
            }
            return;
        }
        let cal = session.calibration_snapshot();
        let gpu_competitive = session.config.parallel_split
            && session.should_parallel_split_gemm(DType::F16, batch, w_b.rows(), w_b.cols())
            && cal.gpu_prefill_gflops >= cal.npu_prefill_gflops * 0.30;

        if gpu_competitive {
            if let Some(wb_kn) = get_cached_kn_f16(dev, session, w_b) {
                let can_zero_copy = !(x_is_pre_fwht && w_b.expects_fwht_input());
                if can_zero_copy && session.capability.zero_copy != NpuZeroCopyKind::None {
                    let _ = dev.sync();
                    enum BranchOutcome {
                        ZeroCopy(u64),
                        Host(Vec<f32>),
                        Failed,
                    }
                    let outcome = std::thread::scope(|s| {
                        let handle = s.spawn(|| {
                            let t_zc = Instant::now();
                            match session.try_gemm_gpu_buffers_ex(
                                dev,
                                x,
                                out_b,
                                &wb_kn,
                                batch,
                                w_b.rows(),
                                w_b.cols(),
                            ) {
                                crate::npu::ZeroCopyGemmStatus::Executed => {
                                    return BranchOutcome::ZeroCopy(
                                        t_zc.elapsed().as_micros() as u64
                                    );
                                }
                                crate::npu::ZeroCopyGemmStatus::NumericalDecline => {
                                    return BranchOutcome::Failed;
                                }
                                crate::npu::ZeroCopyGemmStatus::Unavailable => {}
                            }
                            let t_rd = Instant::now();
                            let x_h = read_x_for_npu(dev, x, batch, w_b.cols(), false, false);
                            session.record_handoff_us(t_rd.elapsed().as_micros() as u64);
                            let Some(x_h) = x_h else {
                                return BranchOutcome::Failed;
                            };
                            match session.try_gemm_f32_with_f16_weights_split(
                                w_b.dtype(),
                                &x_h,
                                &wb_kn,
                                batch,
                                w_b.rows(),
                                w_b.cols(),
                            ) {
                                Some(res_b) => BranchOutcome::Host(res_b),
                                None => BranchOutcome::Failed,
                            }
                        });
                        if x_is_pre_fwht {
                            w_a.linear_pre_fwht(dev, x, out_a, partial_scratch, batch);
                        } else {
                            w_a.linear(dev, x, out_a, partial_scratch, batch);
                        }
                        let _ = dev.sync();
                        handle.join().unwrap_or(BranchOutcome::Failed)
                    });
                    match outcome {
                        BranchOutcome::ZeroCopy(_us) => {
                            session.record_concurrent_branch_op();
                            return;
                        }
                        BranchOutcome::Host(res_b) => {
                            let t_up = Instant::now();
                            let tmp_b = dev.create_f32(&res_b);
                            crate::models::arch::copy_slice(dev, &tmp_b, out_b, 0, 0, res_b.len());
                            session.record_handoff_us(t_up.elapsed().as_micros() as u64);
                            session.record_concurrent_branch_op();
                            return;
                        }
                        BranchOutcome::Failed => {
                            // `w_a` already executed on GPU; finish `w_b` on GPU and return.
                            if x_is_pre_fwht {
                                w_b.linear_pre_fwht(dev, x, out_b, partial_scratch, batch);
                            } else {
                                w_b.linear(dev, x, out_b, partial_scratch, batch);
                            }
                            return;
                        }
                    }
                }
                let t_rd = Instant::now();
                let x_h = read_x_for_npu(
                    dev,
                    x,
                    batch,
                    w_b.cols(),
                    x_is_pre_fwht,
                    w_b.expects_fwht_input(),
                );
                session.record_handoff_us(t_rd.elapsed().as_micros() as u64);
                if let Some(x_h) = x_h {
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
                        let t_up = Instant::now();
                        let tmp_b = dev.create_f32(&res_b);
                        crate::models::arch::copy_slice(dev, &tmp_b, out_b, 0, 0, res_b.len());
                        session.record_handoff_us(t_up.elapsed().as_micros() as u64);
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
            }
        } else if w_a.rows() == w_b.rows()
            && w_a.cols() == w_b.cols()
            && w_a.expects_fwht_input() == w_b.expects_fwht_input()
            && let Some(wa_kn) = get_cached_kn_f16(dev, session, w_a)
            && let Some(wb_kn) = get_cached_kn_f16(dev, session, w_b)
            && let Some(x_h) = read_x_for_npu(
                dev,
                x,
                batch,
                w_a.cols(),
                x_is_pre_fwht,
                w_a.expects_fwht_input(),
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
            crate::models::arch::copy_slice(dev, &tmp_a, out_a, 0, 0, res_a.len());
            crate::models::arch::copy_slice(dev, &tmp_b, out_b, 0, 0, res_b.len());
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
    dev: &Device,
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

/// Execute a dense FFN (`Gate + Up -> SwiGLU/GeGLU -> Down`) in a single host/NPU round-trip
/// (one activation read, one output upload) backed by [`crate::npu::subgraph::NpuFusedFfnSubgraph`].
///
/// Returns `true` when executed on the NPU and written into `out_buf`, or `false` to fall back.
#[allow(clippy::too_many_arguments)]
pub fn try_ffn_npu_fused(
    dev: &Device,
    session: &NpuSession,
    cfg: &ModelConfig,
    gate: &WeightMatrix,
    up: &WeightMatrix,
    down: &WeightMatrix,
    inp: &GpuBuffer,
    out_buf: &GpuBuffer,
    batch: usize,
    x_is_pre_fwht: bool,
) -> bool {
    let use_geglu = match cfg.frontier.ffn_activation {
        FfnActivation::SwiGlu => false,
        FfnActivation::GeGlu => true,
        _ => return false,
    };
    let inter = gate.rows();
    let hidden = gate.cols();
    if batch <= 1
        || hidden == 0
        || inter == 0
        || !session.supports_f16_gemm()
        || up.rows() != inter
        || up.cols() != hidden
        || down.cols() != inter
        || down.rows() == 0
        || gate.expects_fwht_input() != up.expects_fwht_input()
        || !session.should_offload_prefill_gemm(DType::F16, batch, inter, hidden)
        || !session.should_offload_prefill_gemm(DType::F16, batch, inter * 2, hidden)
        || !session.should_offload_prefill_gemm(DType::F16, batch, down.rows(), inter)
        || out_buf.len < batch * down.rows()
    {
        return false;
    }
    let _subgraph = crate::npu::subgraph::NpuFusedFfnSubgraph::for_ffn_block(
        "fused_ffn",
        hidden as u32,
        inter as u32,
        &session.capability.arch_id,
        session.capability.estimated_tops.max(0.1),
        dev.profile.effective_bandwidth_gbs().max(1.0) * 1.0e9,
    );
    let (Some(wg), Some(wu), Some(wd)) = (
        get_cached_kn_f16(dev, session, gate),
        get_cached_kn_f16(dev, session, up),
        get_cached_kn_f16(dev, session, down),
    ) else {
        return false;
    };
    let t_rd = Instant::now();
    let x_h = read_x_for_npu(
        dev,
        inp,
        batch,
        hidden,
        x_is_pre_fwht,
        gate.expects_fwht_input(),
    );
    session.record_handoff_us(t_rd.elapsed().as_micros() as u64);
    let Some(x_h) = x_h else {
        return false;
    };
    let Some((mut g_out, u_out)) =
        session.try_gemm_dual_f32_with_f16_weights(&x_h, &wg, &wu, batch, inter, hidden)
    else {
        return false;
    };
    if use_geglu {
        g_out
            .par_iter_mut()
            .zip(u_out.par_iter())
            .for_each(|(g, &u)| {
                *g = gelu_tanh_f32(*g) * u;
            });
    } else {
        g_out
            .par_iter_mut()
            .zip(u_out.par_iter())
            .for_each(|(g, &u)| {
                let gv = *g;
                *g = (gv / (1.0 + (-gv).exp())) * u;
            });
    }
    let Some(out_h) =
        session.try_gemm_f32_with_f16_weights(down.dtype(), &g_out, &wd, batch, down.rows(), inter)
    else {
        return false;
    };
    if out_h.len() > out_buf.len {
        return false;
    }
    let t_up = Instant::now();
    let tmp = dev.create_f32(&out_h);
    crate::models::arch::copy_slice(dev, &tmp, out_buf, 0, 0, out_h.len());
    session.record_handoff_us(t_up.elapsed().as_micros() as u64);
    session.record_fused_ffn_op();
    true
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::core::{
        NpuMode, NpuOffloadConfig, quantize_u3_sliced, quantize_u8_h, quantize_uprog24,
    };
    use crate::kernels::{BackendPreference, activation};
    use crate::models::config::{FrontierConfig, ModelArch};
    use crate::npu::subgraph::NpuFusedFfnSubgraph;

    fn test_ffn_cfg(hidden: usize, inter: usize, act: FfnActivation) -> ModelConfig {
        let frontier = FrontierConfig {
            ffn_activation: act,
            ..FrontierConfig::default()
        };
        ModelConfig {
            arch: ModelArch::Qwen4,
            n_layers: 1,
            hidden_size: hidden,
            intermediate_size: inter,
            expert_intermediate_size: 0,
            n_heads: 4,
            n_kv_heads: 4,
            head_dim: hidden / 4,
            vocab_size: 16,
            max_context_len: 128,
            rms_norm_eps: 1e-6,
            rope_theta: 10000.0,
            rope_neox: true,
            tie_word_embeddings: false,
            has_qkv_bias: false,
            has_qk_norm: false,
            n_experts: 0,
            n_experts_used: 0,
            frontier,
        }
    }

    #[test]
    fn try_ffn_npu_fused_matches_reference_and_gpu_swiglu_and_geglu() {
        let dev = Device::init(BackendPreference::Auto).unwrap();
        let (batch, hidden, inter) = (16usize, 64usize, 128usize);
        let wg: Vec<f32> = (0..inter * hidden)
            .map(|i| (((i * 11 + 3) % 37) as f32 - 18.0) * 0.02)
            .collect();
        let wu: Vec<f32> = (0..inter * hidden)
            .map(|i| (((i * 17 + 5) % 41) as f32 - 20.0) * 0.02)
            .collect();
        let wd: Vec<f32> = (0..hidden * inter)
            .map(|i| (((i * 13 + 7) % 31) as f32 - 15.0) * 0.02)
            .collect();
        let x: Vec<f32> = (0..batch * hidden)
            .map(|i| (((i * 7 + 1) % 29) as f32 - 14.0) * 0.03)
            .collect();

        let wg_m = WeightMatrix::F32 {
            buf: dev.create_f32(&wg),
            rows: inter,
            cols: hidden,
        };
        let wu_m = WeightMatrix::F32 {
            buf: dev.create_f32(&wu),
            rows: inter,
            cols: hidden,
        };
        let wd_m = WeightMatrix::F32 {
            buf: dev.create_f32(&wd),
            rows: hidden,
            cols: inter,
        };
        let x_buf = dev.create_f32(&x);
        let out_npu = dev.empty_f32(batch * hidden);
        let out_gpu = dev.empty_f32(batch * hidden);
        let g_buf = dev.empty_f32(batch * inter);
        let u_buf = dev.empty_f32(batch * inter);
        let partial = dev.empty_f32(batch * inter.max(hidden) * 4);

        let session = NpuSession::with_reference_executor(NpuOffloadConfig {
            mode: NpuMode::Prefill,
            prefill_min_batch: 8,
            min_speedup_ratio: 1.0,
            ..NpuOffloadConfig::default()
        });

        // SwiGLU parity against NpuFusedFfnSubgraph::eval_reference (identity RMSNorm via unit rows)
        // and against GPU dense FFN.
        let cfg_swiglu = test_ffn_cfg(hidden, inter, FfnActivation::SwiGlu);
        assert!(try_ffn_npu_fused(
            &dev,
            &session,
            &cfg_swiglu,
            &wg_m,
            &wu_m,
            &wd_m,
            &x_buf,
            &out_npu,
            batch,
            false,
        ));
        wg_m.linear(&dev, &x_buf, &g_buf, &partial, batch);
        wu_m.linear(&dev, &x_buf, &u_buf, &partial, batch);
        activation::fused_swiglu(&dev, &g_buf, &u_buf, &g_buf, batch * inter);
        wd_m.linear(&dev, &g_buf, &out_gpu, &partial, batch);

        let y_npu = dev.read_f32(&out_npu).unwrap();
        let y_gpu = dev.read_f32(&out_gpu).unwrap();
        let max_err_swiglu = y_npu
            .iter()
            .zip(y_gpu.iter())
            .map(|(a, b)| (a - b).abs())
            .fold(0.0f32, f32::max);
        assert!(
            max_err_swiglu < 5e-3,
            "SwiGLU fused FFN NPU vs GPU max_err={max_err_swiglu}"
        );

        // Also cross-check against NpuFusedFfnSubgraph::eval_reference on normalized input.
        let ones = vec![1.0f32; hidden];
        let mut x_normed = x.clone();
        for row in x_normed.chunks_mut(hidden) {
            let ms = row.iter().map(|v| v * v).sum::<f32>() / (hidden as f32);
            let inv = 1.0 / (ms + 1e-6).sqrt();
            for v in row.iter_mut() {
                *v *= inv;
            }
        }
        let xn_buf = dev.create_f32(&x_normed);
        assert!(try_ffn_npu_fused(
            &dev,
            &session,
            &cfg_swiglu,
            &wg_m,
            &wu_m,
            &wd_m,
            &xn_buf,
            &out_npu,
            batch,
            false,
        ));
        let y_npu_norm = dev.read_f32(&out_npu).unwrap();
        let y_ref = NpuFusedFfnSubgraph::eval_reference(&x, &ones, &wg, &wu, &wd, batch, 1e-6);
        let ref_err = y_npu_norm
            .iter()
            .zip(y_ref.iter())
            .map(|(a, b)| (a - b).abs())
            .fold(0.0f32, f32::max);
        assert!(
            ref_err < 2e-2,
            "SwiGLU fused FFN NPU vs eval_reference max_err={ref_err}"
        );

        // GeGLU parity against GPU dense FFN.
        let cfg_geglu = test_ffn_cfg(hidden, inter, FfnActivation::GeGlu);
        assert!(try_ffn_npu_fused(
            &dev, &session, &cfg_geglu, &wg_m, &wu_m, &wd_m, &x_buf, &out_npu, batch, false,
        ));
        wg_m.linear(&dev, &x_buf, &g_buf, &partial, batch);
        wu_m.linear(&dev, &x_buf, &u_buf, &partial, batch);
        activation::fused_geglu(&dev, &g_buf, &u_buf, &g_buf, batch * inter);
        wd_m.linear(&dev, &g_buf, &out_gpu, &partial, batch);

        let yg_npu = dev.read_f32(&out_npu).unwrap();
        let yg_gpu = dev.read_f32(&out_gpu).unwrap();
        let max_err_geglu = yg_npu
            .iter()
            .zip(yg_gpu.iter())
            .map(|(a, b)| (a - b).abs())
            .fold(0.0f32, f32::max);
        assert!(
            max_err_geglu < 5e-3,
            "GeGLU fused FFN NPU vs GPU max_err={max_err_geglu}"
        );
        assert_eq!(session.stats().fused_ffn_ops, 3);
    }

    fn upload_uprog24(dev: &Device, w: &[f32], rows: usize, cols: usize) -> WeightMatrix {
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

    fn upload_u3_sliced(dev: &Device, w: &[f32], rows: usize, cols: usize) -> WeightMatrix {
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

    fn upload_u8_h(dev: &Device, w: &[f32], rows: usize, cols: usize) -> WeightMatrix {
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
        let dev = Device::init(BackendPreference::Auto).unwrap();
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
        let session_conc = NpuSession::with_reference_executor(NpuOffloadConfig {
            mode: NpuMode::Prefill,
            prefill_min_batch: 16,
            parallel_split: true,
            min_speedup_ratio: 1.0,
            ..NpuOffloadConfig::default()
        });
        session_conc.mutate_calibration(|c| {
            c.gpu_prefill_gflops = 2000.0;
            c.npu_prefill_gflops = 4000.0;
            c.handoff_overhead_us = 0.0;
        });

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

    #[test]
    fn auto_mode_nonblocking_cache_miss_skips_fast_and_hit_executes() {
        if std::env::var_os("DUBU_NPU_SYNC_DEQUANT").is_some_and(|v| v == "1") {
            return;
        }
        let dev = Device::init(BackendPreference::Auto).unwrap();
        let (batch, rows, cols) = (64usize, 64usize, 64usize);
        let w1: Vec<f32> = (0..rows * cols)
            .map(|i| (((i * 11 + 3) % 37) as f32 - 18.0) * 0.02)
            .collect();
        let w2: Vec<f32> = (0..rows * cols)
            .map(|i| (((i * 17 + 5) % 41) as f32 - 20.0) * 0.02)
            .collect();
        let x: Vec<f32> = (0..batch * cols)
            .map(|i| (((i * 7 + 1) % 29) as f32 - 14.0) * 0.03)
            .collect();

        let wa = WeightMatrix::F32 {
            buf: dev.create_f32(&w1),
            rows,
            cols,
        };
        let wb = WeightMatrix::F32 {
            buf: dev.create_f32(&w2),
            rows,
            cols,
        };
        let x_buf = dev.create_f32(&x);
        let out_a = dev.empty_f32(batch * rows);
        let out_b = dev.empty_f32(batch * rows);
        let ref_a = dev.empty_f32(batch * rows);
        let ref_b = dev.empty_f32(batch * rows);
        let partial = dev.empty_f32(batch * cols.max(rows) * 4);

        let session = NpuSession::with_reference_executor(NpuOffloadConfig {
            mode: NpuMode::Auto,
            prefill_min_batch: 16,
            parallel_split: true,
            min_speedup_ratio: 1.0,
            ..NpuOffloadConfig::default()
        });
        session.mutate_calibration(|c| {
            c.gpu_prefill_gflops = 1000.0;
            c.npu_prefill_gflops = 4000.0;
            c.handoff_overhead_us = 0.0;
            c.recommended_prefill_min_batch = 16;
        });

        assert!(session.should_use_nonblocking_weight_cache());

        // Cold cache: non-blocking miss skips immediately without pinning or running NPU.
        assert!(!try_linear_npu(
            &dev, &session, &wa, &x_buf, &out_a, batch, false
        ));
        assert_eq!(session.weight_cache_used_bytes(), 0);
        assert_eq!(session.stats().gemm_ops_offloaded, 0);

        wa.linear(&dev, &x_buf, &ref_a, &partial, batch);
        wb.linear(&dev, &x_buf, &ref_b, &partial, batch);
        linear_pair_gpu_npu(
            &dev,
            Some(&session),
            &wa,
            &wb,
            &x_buf,
            &out_a,
            &out_b,
            &partial,
            batch,
            false,
        );
        assert_eq!(session.weight_cache_used_bytes(), 0);
        assert_eq!(session.stats().gemm_ops_offloaded, 0);

        // Pre-warm bounded cache and confirm subsequent Auto calls hit and execute on NPU.
        let warmed = prewarm_layer_weights_bounded(&dev, &session, &[&wa, &wb]);
        assert_eq!(warmed, 2);
        assert!(session.weight_cache_used_bytes() > 0);
        assert!(try_linear_npu(
            &dev, &session, &wa, &x_buf, &out_a, batch, false
        ));
        assert!(session.stats().gemm_ops_offloaded >= 1);

        let before_ops = session.stats().gemm_ops_offloaded;
        linear_pair_gpu_npu(
            &dev,
            Some(&session),
            &wa,
            &wb,
            &x_buf,
            &out_a,
            &out_b,
            &partial,
            batch,
            false,
        );
        assert!(session.stats().gemm_ops_offloaded >= before_ops + 2);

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
    }

    #[test]
    fn plan_hetero_m_split_enforces_no_regression_floor() {
        let session = NpuSession::with_reference_executor(NpuOffloadConfig {
            mode: NpuMode::Auto,
            parallel_split: true,
            prefill_min_batch: 16,
            ..NpuOffloadConfig::default()
        });
        session.mutate_calibration(|c| {
            c.gpu_prefill_gflops = 4000.0;
            c.npu_prefill_gflops = 2000.0;
            c.handoff_overhead_us = 350.0;
            c.gpu_avg_watts = 0.0;
            c.npu_avg_watts = 0.0;
            c.package_tdp_watts = 0.0;
            c.concurrent_contention_eta = 1.0;
        });

        // Small prompts with host handoff overhead must never split/regress.
        assert_eq!(session.plan_hetero_m_split(55, 4096, 4096, false), None);
        assert_eq!(session.plan_hetero_m_split(76, 4096, 4096, false), None);

        // Marginal speedup below 1.04x must be rejected even with zero-copy overhead.
        session.mutate_calibration(|c| c.npu_prefill_gflops = 100.0);
        assert_eq!(session.plan_hetero_m_split(512, 4096, 4096, true), None);

        // Large compute-bound prompt with meaningful NPU throughput splits cleanly aligned to 16.
        session.mutate_calibration(|c| c.npu_prefill_gflops = 2000.0);
        let (mg, mn) = session
            .plan_hetero_m_split(512, 4096, 4096, true)
            .expect("zero-copy large prompt should split");
        assert_eq!(mg + mn, 512);
        assert_eq!(mn % 16, 0);
        assert!(mg > 0 && mn > 0);
        let flop_per_tok = 2.0 * 4096.0 * 4096.0;
        let t_gpu_only = flop_per_tok * 512.0 / (4000.0 * 1.0e3);
        let t_split = (flop_per_tok * (mg as f64) / (4000.0 * 1.0e3))
            .max(flop_per_tok * (mn as f64) / (2000.0 * 1.0e3) + 25.0);
        assert!(t_split * 1.04 <= t_gpu_only);

        let (mg_odd, mn_odd) = session
            .plan_hetero_m_split(525, 4096, 4096, true)
            .expect("non-multiple batch should still align m_npu to 16");
        assert_eq!(mg_odd + mn_odd, 525);
        assert_eq!(mn_odd % 16, 0);

        let (mg_host, mn_host) = session
            .plan_hetero_m_split(1024, 4096, 4096, false)
            .expect("very large host-copy prompt should split");
        assert_eq!(mg_host + mn_host, 1024);
        assert_eq!(mn_host % 16, 0);
    }
}
