//! Bounded-RAM NPU weight caches and prewarm helpers for `dubu-models`.

use std::collections::{HashMap, VecDeque};
use std::sync::{Arc, Mutex, OnceLock};
use std::time::Instant;

use rayon::prelude::*;

use crate::models::scratch::WeightMatrix;
use dubu_core::core::{
    DType, RepackedQ4K, RepackedQ5K, RepackedQ6K, RepackedU2I8, RepackedU2I8_64, RepackedU3Sliced,
    RepackedU8H, RepackedUProg24, RepackedUProg45, RepackedUProg46, RepackedURes24,
    RepackedUSpq3Ldlq, dequantize_q4_0_row, dequantize_q4_k_row, dequantize_q8_0_row,
    dequantize_repacked_q4_k_row, dequantize_repacked_q5_k_row, dequantize_repacked_q6_k_row,
    dequantize_u2_i8_64_row, dequantize_u2_i8_row, dequantize_u3_sliced_row, dequantize_u8_h_row,
    dequantize_uprog24_row, dequantize_uprog45_row, dequantize_uprog46_row, dequantize_ures24_row,
    dequantize_uspq3_ldlq_row, f16_bits_to_f32, f32_to_f16_bits,
};
use dubu_kernels::kernels::{Device, GpuBuffer};
use dubu_npu::npu::NpuSession;
use half::bf16;

/// Stable mix of pointer, shape, and dtype used as the bounded host FP16 weight cache key.
pub fn weight_cache_key(weight: &WeightMatrix) -> u64 {
    let ptr = (weight as *const WeightMatrix as usize) as u64;
    let rows = weight.rows() as u64;
    let cols = weight.cols() as u64;
    let dt = weight.dtype() as u64;
    let mut h = ptr ^ (rows.rotate_left(17)) ^ (cols.rotate_left(37)) ^ (dt.rotate_left(53));
    h = (h ^ (h >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
    h = (h ^ (h >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
    h ^ (h >> 31)
}

/// Stable mix of a raw GPU buffer identity and matrix shape for diffusion/non-`WeightMatrix` tensors.
pub fn raw_buf_cache_key(buf: &GpuBuffer, rows: usize, cols: usize, tag: u64) -> u64 {
    let addr = (buf as *const GpuBuffer as usize) as u64;
    let mut h =
        addr ^ (rows as u64).rotate_left(13) ^ (cols as u64).rotate_left(31) ^ tag.rotate_left(49);
    h = (h ^ (h >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
    h = (h ^ (h >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
    h ^ (h >> 31)
}

pub fn transpose_f32_rows_to_kn_f16(rows_f32: &[f32], rows: usize, cols: usize) -> Vec<u16> {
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
    F: Fn(usize, &mut [f32]) -> dubu_core::core::Result<()> + Sync,
{
    // Process in 64-row strips so temporary F32 scratch stays tiny (~1-2 MiB instead of hundreds of MiB).
    const STRIP_ROWS: usize = 64;
    let mut w_kn = vec![0u16; cols * rows];
    let err: Mutex<Option<String>> = Mutex::new(None);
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

pub fn get_cached_kn_f16(
    dev: &Device,
    session: &NpuSession,
    weight: &WeightMatrix,
) -> Option<Arc<Vec<u16>>> {
    let key = weight_cache_key(weight);
    if session.should_use_nonblocking_weight_cache() {
        return session.get_cached_f16_object_if_ready(dubu_core::objects::ObjectId(key));
    }
    let expected_bytes = (weight.rows() as u64)
        .saturating_mul(weight.cols() as u64)
        .saturating_mul(2);
    match session.get_or_pin_f16_object(dubu_core::objects::ObjectId(key), expected_bytes, || {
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
        .unwrap_or(512 * 1024 * 1024);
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
            .get_cached_f16_object_if_ready(dubu_core::objects::ObjectId(key))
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
        match session.get_or_pin_f16_object(
            dubu_core::objects::ObjectId(key),
            expected_bytes,
            || dequantize_weight_to_kn_f16(dev, weight),
        ) {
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

pub fn quant_graphs_enabled() -> bool {
    dubu_npu::npu::backend::quant_graphs_enabled()
}

pub enum QuantWeightPayload {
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

pub fn get_cached_quant_payload(
    dev: &Device,
    session: &NpuSession,
    weight: &WeightMatrix,
) -> Option<QuantWeightPayload> {
    static QUANT_CACHE: OnceLock<Mutex<QuantWeightCache>> = OnceLock::new();
    let max_bytes = session
        .config
        .max_npu_ram_bytes
        .unwrap_or(512 * 1024 * 1024);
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
    if session.should_use_nonblocking_weight_cache() {
        return None;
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
