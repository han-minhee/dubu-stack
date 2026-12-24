use crate::core::{
    DType, RepackedQ4K, RepackedQ5K, RepackedQ6K, RepackedU2I8, RepackedU2I8_64, RepackedU3Sliced,
    RepackedU8H, RepackedUProg24, RepackedUProg45, RepackedUProg46, RepackedURes24,
    RepackedUSpq3Ldlq, dequantize_repacked_q4_k_row, dequantize_repacked_q5_k_row,
    dequantize_repacked_q6_k_row, dequantize_row, dequantize_u2_i8_64_row, dequantize_u2_i8_row,
    dequantize_u3_sliced_row, dequantize_u8_h_row, dequantize_uprog24_row, dequantize_uprog45_row,
    dequantize_uprog46_row, dequantize_ures24_row, dequantize_uspq3_ldlq_row, f16_bits_to_f32,
};
use crate::kernels::Device;
use crate::models::config::{ModelError, Result};
use crate::models::scratch::{HostMatrixLayout, HostSpilledMatrix, WeightMatrix};
use half::bf16;
use rayon::prelude::*;

fn bytes_to_u32_vec(bytes: &[u8]) -> Vec<u32> {
    let mut out = vec![0u32; bytes.len().div_ceil(4)];
    for (i, chunk) in bytes.chunks(4).enumerate() {
        let mut buf = [0u8; 4];
        buf[..chunk.len()].copy_from_slice(chunk);
        out[i] = u32::from_le_bytes(buf);
    }
    out
}

fn decode_q8_0_soa(
    qs: &[u32],
    scales: &[u32],
    rows: usize,
    cols: usize,
    qs_row_stride_u32: usize,
    scales_per_row_u32: usize,
) -> Vec<f32> {
    let blocks = cols / 32;
    let mut out = vec![0.0f32; rows * cols];
    out.par_chunks_mut(cols).enumerate().for_each(|(row, dst)| {
        let qs_off = row * qs_row_stride_u32;
        let sc_off = row * scales_per_row_u32;
        for blk in 0..blocks {
            let sw = scales[sc_off + blk / 2];
            let d_bits = if (blk & 1) == 0 {
                (sw & 0xFFFF) as u16
            } else {
                (sw >> 16) as u16
            };
            let d = f16_bits_to_f32(d_bits);
            for wi in 0..8 {
                let qw = qs[qs_off + blk * 8 + wi];
                for b in 0..4 {
                    dst[blk * 32 + wi * 4 + b] = ((qw >> (b * 8)) & 0xFF) as i8 as f32 * d;
                }
            }
        }
    });
    out
}

fn decode_q4_0_soa(
    qs: &[u32],
    scales: &[u32],
    rows: usize,
    cols: usize,
    scales_per_row_u32: usize,
) -> Vec<f32> {
    let blocks = cols / 32;
    let mut out = vec![0.0f32; rows * cols];
    out.par_chunks_mut(cols).enumerate().for_each(|(row, dst)| {
        let qs_off = row * blocks * 4;
        let sc_off = row * scales_per_row_u32;
        for blk in 0..blocks {
            let sw = scales[sc_off + blk / 2];
            let d_bits = if (blk & 1) == 0 {
                (sw & 0xFFFF) as u16
            } else {
                (sw >> 16) as u16
            };
            let d = f16_bits_to_f32(d_bits);
            for wi in 0..4 {
                let qw = qs[qs_off + blk * 4 + wi];
                for b in 0..4 {
                    let byte = ((qw >> (b * 8)) & 0xFF) as u8;
                    let lo = (byte & 0x0F) as i32 - 8;
                    let hi = (byte >> 4) as i32 - 8;
                    let idx = wi * 4 + b;
                    dst[blk * 32 + idx] = lo as f32 * d;
                    dst[blk * 32 + 16 + idx] = hi as f32 * d;
                }
            }
        }
    });
    out
}

fn decode_f16_packed(words: &[u32], total: usize) -> Vec<f32> {
    (0..total)
        .into_par_iter()
        .map(|i| {
            let w = words[i / 2];
            let bits = if (i & 1) == 0 {
                (w & 0xFFFF) as u16
            } else {
                (w >> 16) as u16
            };
            f16_bits_to_f32(bits)
        })
        .collect()
}

fn decode_bf16_packed(words: &[u32], total: usize) -> Vec<f32> {
    (0..total)
        .into_par_iter()
        .map(|i| {
            let w = words[i / 2];
            let bits = if (i & 1) == 0 {
                (w & 0xFFFF) as u16
            } else {
                (w >> 16) as u16
            };
            bf16::from_bits(bits).to_f32()
        })
        .collect()
}

fn decode_ggml_direct(dtype: DType, words: &[u32], rows: usize, cols: usize) -> Result<Vec<f32>> {
    let raw: &[u8] = bytemuck::cast_slice(words);
    let rb = dtype.row_bytes(cols)?;
    let mut out = vec![0.0f32; rows * cols];
    out.par_chunks_mut(cols)
        .enumerate()
        .try_for_each(|(r, dst)| dequantize_row(dtype, &raw[r * rb..(r + 1) * rb], dst))?;
    Ok(out)
}

fn decode_rows_parallel<F>(rows: usize, cols: usize, f: F) -> Result<Vec<f32>>
where
    F: Fn(usize, &mut [f32]) -> crate::core::Result<()> + Sync,
{
    let mut out = vec![0.0f32; rows * cols];
    out.par_chunks_mut(cols)
        .enumerate()
        .try_for_each(|(r, dst)| f(r, dst))?;
    Ok(out)
}

fn decode_host_spilled(h: &HostSpilledMatrix) -> Result<Vec<f32>> {
    let (rows, cols, padded_rows) = (h.rows, h.cols, h.padded_rows);
    let p_u32 = |idx: usize| -> Result<Vec<u32>> {
        h.planes
            .get(idx)
            .map(|b| bytes_to_u32_vec(b))
            .ok_or_else(|| ModelError::Unsupported(format!("missing host-spilled plane {idx}")))
    };
    match h.layout {
        HostMatrixLayout::F32 => {
            let w = p_u32(0)?;
            Ok(w[..rows * cols]
                .iter()
                .map(|&b| f32::from_bits(b))
                .collect())
        }
        HostMatrixLayout::F16Packed => Ok(decode_f16_packed(&p_u32(0)?, rows * cols)),
        HostMatrixLayout::Bf16Packed => Ok(decode_bf16_packed(&p_u32(0)?, rows * cols)),
        HostMatrixLayout::Q4_0SoA { scales_per_row_u32 } => Ok(decode_q4_0_soa(
            &p_u32(0)?,
            &p_u32(1)?,
            rows,
            cols,
            scales_per_row_u32,
        )),
        HostMatrixLayout::Q8_0SoA {
            qs_row_stride_u32,
            scales_per_row_u32,
        } => Ok(decode_q8_0_soa(
            &p_u32(0)?,
            &p_u32(1)?,
            rows,
            cols,
            qs_row_stride_u32,
            scales_per_row_u32,
        )),
        HostMatrixLayout::Q4KSoA => {
            let rep = RepackedQ4K {
                rows,
                cols,
                qs: p_u32(0)?,
                scales_mins: p_u32(1)?,
            };
            decode_rows_parallel(rows, cols, |r, d| dequantize_repacked_q4_k_row(&rep, r, d))
        }
        HostMatrixLayout::Q5KSoA => {
            let rep = RepackedQ5K {
                rows,
                cols,
                qs: p_u32(0)?,
                qh: p_u32(1)?,
                scales_mins: p_u32(2)?,
            };
            decode_rows_parallel(rows, cols, |r, d| dequantize_repacked_q5_k_row(&rep, r, d))
        }
        HostMatrixLayout::Q6KSoA => {
            let rep = RepackedQ6K {
                rows,
                cols,
                ql: p_u32(0)?,
                qh: p_u32(1)?,
                scales: p_u32(2)?,
            };
            decode_rows_parallel(rows, cols, |r, d| dequantize_repacked_q6_k_row(&rep, r, d))
        }
        HostMatrixLayout::Q4KDirect => decode_ggml_direct(DType::Q4_K, &p_u32(0)?, rows, cols),
        HostMatrixLayout::Q6KDirect => decode_ggml_direct(DType::Q6_K, &p_u32(0)?, rows, cols),
        HostMatrixLayout::UProg24 => {
            let rep = RepackedUProg24 {
                rows,
                cols,
                padded_rows,
                plane_hi: p_u32(0)?,
                plane_lo: p_u32(1)?,
                scales: p_u32(2)?,
            };
            decode_rows_parallel(rows, cols, |r, d| dequantize_uprog24_row(&rep, r, d, false))
        }
        HostMatrixLayout::U2I8 => {
            let rep = RepackedU2I8 {
                rows,
                cols,
                padded_rows,
                plane_b2: p_u32(0)?,
                scales: p_u32(1)?,
            };
            decode_rows_parallel(rows, cols, |r, d| dequantize_u2_i8_row(&rep, r, d))
        }
        HostMatrixLayout::U2I8_64 => {
            let rep = RepackedU2I8_64 {
                rows,
                cols,
                padded_rows,
                plane_b2: p_u32(0)?,
                scales: p_u32(1)?,
            };
            decode_rows_parallel(rows, cols, |r, d| dequantize_u2_i8_64_row(&rep, r, d))
        }
        HostMatrixLayout::U3Sliced => {
            let rep = RepackedU3Sliced {
                rows,
                cols,
                padded_rows,
                plane_b2: p_u32(0)?,
                plane_b1: p_u32(1)?,
                scales: p_u32(2)?,
            };
            decode_rows_parallel(rows, cols, |r, d| {
                dequantize_u3_sliced_row(&rep, r, d, false)
            })
        }
        HostMatrixLayout::USpq3Ldlq => {
            let rep = RepackedUSpq3Ldlq {
                dense: RepackedU3Sliced {
                    rows,
                    cols,
                    padded_rows,
                    plane_b2: p_u32(0)?,
                    plane_b1: p_u32(1)?,
                    scales: p_u32(2)?,
                },
                outliers: p_u32(3)?,
            };
            decode_rows_parallel(rows, cols, |r, d| dequantize_uspq3_ldlq_row(&rep, r, d))
        }
        HostMatrixLayout::URes24 => {
            let rep = RepackedURes24 {
                rows,
                cols,
                padded_rows,
                plane_base: p_u32(0)?,
                scales_base: p_u32(1)?,
                plane_res: p_u32(2)?,
                scales_res: p_u32(3)?,
            };
            decode_rows_parallel(rows, cols, |r, d| dequantize_ures24_row(&rep, r, d, false))
        }
        HostMatrixLayout::UProg45 => {
            let rep = RepackedUProg45 {
                rows,
                cols,
                padded_rows,
                plane_b4: p_u32(0)?,
                plane_b1: p_u32(1)?,
                scales: p_u32(2)?,
            };
            decode_rows_parallel(rows, cols, |r, d| dequantize_uprog45_row(&rep, r, d, false))
        }
        HostMatrixLayout::UProg46 => {
            let rep = RepackedUProg46 {
                rows,
                cols,
                padded_rows,
                plane_b4: p_u32(0)?,
                plane_b2: p_u32(1)?,
                scales: p_u32(2)?,
            };
            decode_rows_parallel(rows, cols, |r, d| dequantize_uprog46_row(&rep, r, d, 6))
        }
        HostMatrixLayout::U8H => {
            let rep = RepackedU8H {
                rows,
                cols,
                padded_rows,
                qs: p_u32(0)?,
                scales: p_u32(1)?,
            };
            decode_rows_parallel(rows, cols, |r, d| dequantize_u8_h_row(&rep, r, d))
        }
    }
}

impl WeightMatrix {
    /// Dequantize this matrix to row-major `[rows, cols]` `f32` in standard (un-rotated)
    /// activation space. All `dubu_core` FWHT-rotated quant decoders already apply the inverse
    /// block-32 Walsh-Hadamard transform, so the returned matrix matches `y = x @ W^T` directly.
    pub fn to_host_f32(&self, dev: &Device) -> Result<Vec<f32>> {
        match self {
            Self::F32 { buf, rows, cols } => {
                let mut v = dev.read_f32(buf)?;
                v.truncate(rows * cols);
                Ok(v)
            }
            Self::F16Packed { buf, rows, cols } => {
                Ok(decode_f16_packed(&dev.read_u32(buf)?, rows * cols))
            }
            Self::Bf16Packed { buf, rows, cols } => {
                Ok(decode_bf16_packed(&dev.read_u32(buf)?, rows * cols))
            }
            Self::Q4_0SoA {
                qs,
                scales,
                rows,
                cols,
                scales_per_row_u32,
            } => Ok(decode_q4_0_soa(
                &dev.read_u32(qs)?,
                &dev.read_u32(scales)?,
                *rows,
                *cols,
                *scales_per_row_u32,
            )),
            Self::Q8_0SoA {
                qs,
                scales,
                rows,
                cols,
                qs_row_stride_u32,
                scales_per_row_u32,
            } => Ok(decode_q8_0_soa(
                &dev.read_u32(qs)?,
                &dev.read_u32(scales)?,
                *rows,
                *cols,
                *qs_row_stride_u32,
                *scales_per_row_u32,
            )),
            Self::Q4KSoA {
                qs,
                scales_mins,
                rows,
                cols,
            } => {
                let rep = RepackedQ4K {
                    rows: *rows,
                    cols: *cols,
                    qs: dev.read_u32(qs)?,
                    scales_mins: dev.read_u32(scales_mins)?,
                };
                decode_rows_parallel(*rows, *cols, |r, d| {
                    dequantize_repacked_q4_k_row(&rep, r, d)
                })
            }
            Self::Q5KSoA {
                qs,
                qh,
                scales_mins,
                rows,
                cols,
            } => {
                let rep = RepackedQ5K {
                    rows: *rows,
                    cols: *cols,
                    qs: dev.read_u32(qs)?,
                    qh: dev.read_u32(qh)?,
                    scales_mins: dev.read_u32(scales_mins)?,
                };
                decode_rows_parallel(*rows, *cols, |r, d| {
                    dequantize_repacked_q5_k_row(&rep, r, d)
                })
            }
            Self::Q6KSoA {
                ql,
                qh,
                scales,
                rows,
                cols,
            } => {
                let rep = RepackedQ6K {
                    rows: *rows,
                    cols: *cols,
                    ql: dev.read_u32(ql)?,
                    qh: dev.read_u32(qh)?,
                    scales: dev.read_u32(scales)?,
                };
                decode_rows_parallel(*rows, *cols, |r, d| {
                    dequantize_repacked_q6_k_row(&rep, r, d)
                })
            }
            Self::Q4KDirect {
                raw_u32,
                rows,
                cols,
            } => decode_ggml_direct(DType::Q4_K, &dev.read_u32(raw_u32)?, *rows, *cols),
            Self::Q6KDirect {
                raw_u32,
                rows,
                cols,
            } => decode_ggml_direct(DType::Q6_K, &dev.read_u32(raw_u32)?, *rows, *cols),
            Self::UProg24 {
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
                    plane_hi: dev.read_u32(plane_hi)?,
                    plane_lo: dev.read_u32(plane_lo)?,
                    scales: dev.read_u32(scales)?,
                };
                decode_rows_parallel(*rows, *cols, |r, d| {
                    dequantize_uprog24_row(&rep, r, d, false)
                })
            }
            Self::U2I8 {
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
                    plane_b2: dev.read_u32(plane_b2)?,
                    scales: dev.read_u32(scales)?,
                };
                decode_rows_parallel(*rows, *cols, |r, d| dequantize_u2_i8_row(&rep, r, d))
            }
            Self::U2I8_64 {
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
                    plane_b2: dev.read_u32(plane_b2)?,
                    scales: dev.read_u32(scales)?,
                };
                decode_rows_parallel(*rows, *cols, |r, d| dequantize_u2_i8_64_row(&rep, r, d))
            }
            Self::U3Sliced {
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
                    plane_b2: dev.read_u32(plane_b2)?,
                    plane_b1: dev.read_u32(plane_b1)?,
                    scales: dev.read_u32(scales)?,
                };
                decode_rows_parallel(*rows, *cols, |r, d| {
                    dequantize_u3_sliced_row(&rep, r, d, false)
                })
            }
            Self::USpq3Ldlq {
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
                        plane_b2: dev.read_u32(plane_b2)?,
                        plane_b1: dev.read_u32(plane_b1)?,
                        scales: dev.read_u32(scales)?,
                    },
                    outliers: dev.read_u32(outliers)?,
                };
                decode_rows_parallel(*rows, *cols, |r, d| dequantize_uspq3_ldlq_row(&rep, r, d))
            }
            Self::URes24 {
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
                    plane_base: dev.read_u32(plane_base)?,
                    scales_base: dev.read_u32(scales_base)?,
                    plane_res: dev.read_u32(plane_res)?,
                    scales_res: dev.read_u32(scales_res)?,
                };
                decode_rows_parallel(*rows, *cols, |r, d| {
                    dequantize_ures24_row(&rep, r, d, false)
                })
            }
            Self::UProg45 {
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
                    plane_b4: dev.read_u32(plane_b4)?,
                    plane_b1: dev.read_u32(plane_b1)?,
                    scales: dev.read_u32(scales)?,
                };
                decode_rows_parallel(*rows, *cols, |r, d| {
                    dequantize_uprog45_row(&rep, r, d, false)
                })
            }
            Self::UProg46 {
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
                    plane_b4: dev.read_u32(plane_b4)?,
                    plane_b2: dev.read_u32(plane_b2)?,
                    scales: dev.read_u32(scales)?,
                };
                decode_rows_parallel(*rows, *cols, |r, d| dequantize_uprog46_row(&rep, r, d, 6))
            }
            Self::U8H {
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
                    qs: dev.read_u32(qs)?,
                    scales: dev.read_u32(scales)?,
                };
                decode_rows_parallel(*rows, *cols, |r, d| dequantize_u8_h_row(&rep, r, d))
            }
            Self::RowChunked {
                chunks, rows, cols, ..
            } => {
                let mut out = Vec::with_capacity(rows * cols);
                for ch in chunks {
                    out.extend_from_slice(&ch.to_host_f32(dev)?);
                }
                Ok(out)
            }
            Self::HostSpilled(h) => decode_host_spilled(h),
        }
    }
}
