use crate::core::dtype::{CoreError, DType, Result};
use rayon::prelude::*;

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
