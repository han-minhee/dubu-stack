use crate::core::dtype::{CoreError, DType, Result};
use crate::core::quant::{f16_bits_to_f32, f32_to_f16_bits, get_scale_min_k4};
use rayon::prelude::*;
use std::sync::OnceLock;
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};

/// Compact Q4_K scale record (20 B = 5 `u32` words per 256-weight super-block) used when
/// `DUBU_Q4K_COMPACT=1` on Qualcomm Adreno: `d:f16 | dmin:f16<<16`, then four words holding
/// two 6-bit `(sc, m)` byte pairs each. Together with 128 B of `qs` this is 148 B/block
/// instead of the legacy pre-multiplied F16 SoA layout's 160 B/block.
pub const Q4K_COMPACT_SCALE_WORDS_PER_BLOCK: usize = 5;
/// Legacy SoA scale words per super-block (8 x packed `(f16(d*sc), f16(dmin*m))`).
pub const Q4K_LEGACY_SCALE_WORDS_PER_BLOCK: usize = 8;
/// Repacked bytes per super-block: compact = 128 B `qs` + 20 B scales = 148 B.
pub const Q4K_COMPACT_BYTES_PER_BLOCK: usize = 148;
/// Legacy repacked bytes per super-block: 128 B `qs` + 32 B scales = 160 B.
pub const Q4K_LEGACY_BYTES_PER_BLOCK: usize = 160;

static Q4K_ADRENO_FAMILY: AtomicBool = AtomicBool::new(false);
static Q4K_COMPACT_BLOCKS: AtomicU64 = AtomicU64::new(0);
static Q4K_COMPACT_SAVED_BYTES: AtomicU64 = AtomicU64::new(0);

fn q4k_compact_env_requested() -> bool {
    static REQUESTED: OnceLock<bool> = OnceLock::new();
    *REQUESTED.get_or_init(|| match std::env::var("DUBU_Q4K_COMPACT") {
        Ok(v) => matches!(
            v.trim().to_ascii_lowercase().as_str(),
            "1" | "true" | "on" | "yes"
        ),
        Err(_) => false,
    })
}

/// Record whether the active device belongs to the Qualcomm Adreno family so the compact
/// Q4_K scale layout can be gated on `DUBU_Q4K_COMPACT=1` + Adreno (160 B path otherwise).
pub fn set_q4k_adreno_family_default(is_adreno: bool) {
    Q4K_ADRENO_FAMILY.store(is_adreno, Ordering::Relaxed);
}

/// Whether repacking should emit the compact 148 B/block Q4_K layout.
pub fn q4k_compact_layout_enabled() -> bool {
    q4k_compact_env_requested() && Q4K_ADRENO_FAMILY.load(Ordering::Relaxed)
}

/// Cumulative `(blocks, saved_bytes)` repacked in the compact Q4_K layout in this process.
pub fn q4k_compact_stats() -> (u64, u64) {
    (
        Q4K_COMPACT_BLOCKS.load(Ordering::Relaxed),
        Q4K_COMPACT_SAVED_BYTES.load(Ordering::Relaxed),
    )
}

/// UMA-aligned Structure-of-Arrays (SoA) repacked `Q4_K` weight matrix.
///
/// Instead of GGML's unaligned 144-byte interleaved super-blocks (`BlockQ4K`),
/// we split weights into two 16-byte-aligned `u32` arrays:
/// - `qs`: 32 `u32` words per 256-element super-block (128 bytes: exact 128-bit coalesced load stride).
/// - `scales_mins`: 8 `u32` words per 256-element super-block, each packing
///   `(d * sc_j as f16, dmin * m_j as f16)` for sub-block `j in 0..8`.
///
/// This removes all 6-bit scale unpacking bit-twiddling and `d`/`dmin` multiplications
/// from the GPU inner loop while aligning every super-block to power-of-two boundaries.
#[derive(Debug, Clone)]
pub struct RepackedQ4K {
    pub rows: usize,
    pub cols: usize,
    pub qs: Vec<u32>,
    /// Legacy: 8 `u32`/block of packed `(f16(d*sc), f16(dmin*m))`; compact: 5 `u32`/block.
    pub scales_mins: Vec<u32>,
}
/// Repack a GGML `Q4_K` matrix `[rows, cols]` (144 bytes per 256 weights) into UMA SoA layout in parallel.
/// Emits the compact 148 B/block scale layout when `DUBU_Q4K_COMPACT=1` is active on Adreno,
/// otherwise the default legacy 160 B/block pre-multiplied F16 SoA layout.
pub fn repack_q4_k(raw: &[u8], rows: usize, cols: usize) -> Result<RepackedQ4K> {
    repack_q4_k_impl(raw, rows, cols, q4k_compact_layout_enabled())
}
/// Repack a GGML `Q4_K` matrix into the compact 148 B/block scale layout unconditionally.
pub fn repack_q4_k_compact(raw: &[u8], rows: usize, cols: usize) -> Result<RepackedQ4K> {
    repack_q4_k_impl(raw, rows, cols, true)
}
/// Repack a GGML `Q4_K` matrix into the legacy 160 B/block F16 scale layout unconditionally.
pub fn repack_q4_k_legacy(raw: &[u8], rows: usize, cols: usize) -> Result<RepackedQ4K> {
    repack_q4_k_impl(raw, rows, cols, false)
}
fn repack_q4_k_impl(raw: &[u8], rows: usize, cols: usize, compact: bool) -> Result<RepackedQ4K> {
    let row_bytes = DType::Q4_K.row_bytes(cols)?;
    let expected = rows * row_bytes;
    if raw.len() < expected {
        return Err(CoreError::ShapeMismatch(format!(
            "q4_k buffer needs {expected} bytes for [{rows}, {cols}], got {}",
            raw.len()
        )));
    }
    let blocks_per_row = cols / 256;
    let total_blocks = rows * blocks_per_row;
    let mut qs = vec![0u32; total_blocks * 32];

    if compact {
        let mut scales_mins = vec![0u32; total_blocks * Q4K_COMPACT_SCALE_WORDS_PER_BLOCK];
        qs.par_chunks_mut(blocks_per_row * 32)
            .zip(scales_mins.par_chunks_mut(blocks_per_row * Q4K_COMPACT_SCALE_WORDS_PER_BLOCK))
            .zip(raw[..expected].par_chunks_exact(row_bytes))
            .for_each(|((row_qs, row_sm), row_raw)| {
                for b in 0..blocks_per_row {
                    let off = b * 144;
                    let d_bits = u16::from_le_bytes([row_raw[off], row_raw[off + 1]]);
                    let dmin_bits = u16::from_le_bytes([row_raw[off + 2], row_raw[off + 3]]);
                    let mut sc_bytes = [0u8; 12];
                    sc_bytes.copy_from_slice(&row_raw[off + 4..off + 16]);
                    let raw_qs = &row_raw[off + 16..off + 144];

                    let sm_dst = &mut row_sm[b * 5..(b + 1) * 5];
                    sm_dst[0] = (d_bits as u32) | ((dmin_bits as u32) << 16);
                    for chunk in 0..4 {
                        let (sc0, m0) = get_scale_min_k4(chunk * 2, &sc_bytes);
                        let (sc1, m1) = get_scale_min_k4(chunk * 2 + 1, &sc_bytes);
                        sm_dst[1 + chunk] = (sc0 as u32)
                            | ((m0 as u32) << 8)
                            | ((sc1 as u32) << 16)
                            | ((m1 as u32) << 24);
                    }

                    let qs_dst = &mut row_qs[b * 32..(b + 1) * 32];
                    for (w, chunk) in raw_qs.as_chunks::<4>().0.iter().enumerate() {
                        qs_dst[w] = u32::from_le_bytes(*chunk);
                    }
                }
            });
        if total_blocks > 0 {
            let blocks = total_blocks as u64;
            Q4K_COMPACT_BLOCKS.fetch_add(blocks, Ordering::Relaxed);
            Q4K_COMPACT_SAVED_BYTES.fetch_add(
                blocks * (Q4K_LEGACY_BYTES_PER_BLOCK - Q4K_COMPACT_BYTES_PER_BLOCK) as u64,
                Ordering::Relaxed,
            );
        }
        return Ok(RepackedQ4K {
            rows,
            cols,
            qs,
            scales_mins,
        });
    }

    let mut scales_mins = vec![0u32; total_blocks * Q4K_LEGACY_SCALE_WORDS_PER_BLOCK];

    qs.par_chunks_mut(blocks_per_row * 32)
        .zip(scales_mins.par_chunks_mut(blocks_per_row * 8))
        .zip(raw[..expected].par_chunks_exact(row_bytes))
        .for_each(|((row_qs, row_sm), row_raw)| {
            for b in 0..blocks_per_row {
                let off = b * 144;
                let d = f16_bits_to_f32(u16::from_le_bytes([row_raw[off], row_raw[off + 1]]));
                let dmin =
                    f16_bits_to_f32(u16::from_le_bytes([row_raw[off + 2], row_raw[off + 3]]));
                let mut sc_bytes = [0u8; 12];
                sc_bytes.copy_from_slice(&row_raw[off + 4..off + 16]);
                let raw_qs = &row_raw[off + 16..off + 144];

                let sm_dst = &mut row_sm[b * 8..(b + 1) * 8];
                for (j, slot) in sm_dst.iter_mut().enumerate() {
                    let (sc, m) = get_scale_min_k4(j, &sc_bytes);
                    let eff_scale = f32_to_f16_bits(d * (sc as f32)) as u32;
                    let eff_min = f32_to_f16_bits(dmin * (m as f32)) as u32;
                    *slot = eff_scale | (eff_min << 16);
                }

                let qs_dst = &mut row_qs[b * 32..(b + 1) * 32];
                for (w, chunk) in raw_qs.as_chunks::<4>().0.iter().enumerate() {
                    qs_dst[w] = u32::from_le_bytes(*chunk);
                }
            }
        });

    Ok(RepackedQ4K {
        rows,
        cols,
        qs,
        scales_mins,
    })
}
/// CPU reference dequantization of `RepackedQ4K` for parity testing.
pub fn dequantize_repacked_q4_k_row(
    repacked: &RepackedQ4K,
    row: usize,
    dst: &mut [f32],
) -> Result<()> {
    if row >= repacked.rows || dst.len() != repacked.cols {
        return Err(CoreError::ShapeMismatch(
            "repacked q4_k row/col mismatch".into(),
        ));
    }
    let blocks_per_row = repacked.cols / 256;
    let qs_row = &repacked.qs[row * blocks_per_row * 32..(row + 1) * blocks_per_row * 32];
    let compact = repacked.scales_mins.len()
        == repacked.rows * blocks_per_row * Q4K_COMPACT_SCALE_WORDS_PER_BLOCK;
    let sm_stride = if compact {
        Q4K_COMPACT_SCALE_WORDS_PER_BLOCK
    } else {
        Q4K_LEGACY_SCALE_WORDS_PER_BLOCK
    };
    let sm_row = &repacked.scales_mins
        [row * blocks_per_row * sm_stride..(row + 1) * blocks_per_row * sm_stride];

    for b in 0..blocks_per_row {
        let qs = &qs_row[b * 32..(b + 1) * 32];
        let sm = &sm_row[b * sm_stride..(b + 1) * sm_stride];
        let out = &mut dst[b * 256..(b + 1) * 256];

        for chunk in 0..4 {
            let (d1, min1, d2, min2) = if compact {
                let d = f16_bits_to_f32((sm[0] & 0xFFFF) as u16);
                let dmin = f16_bits_to_f32((sm[0] >> 16) as u16);
                let sw = sm[1 + chunk];
                let sc0 = (sw & 0xFF) as f32;
                let m0 = ((sw >> 8) & 0xFF) as f32;
                let sc1 = ((sw >> 16) & 0xFF) as f32;
                let m1 = (sw >> 24) as f32;
                (d * sc0, dmin * m0, d * sc1, dmin * m1)
            } else {
                let sm0 = sm[chunk * 2];
                let sm1 = sm[chunk * 2 + 1];
                (
                    f16_bits_to_f32((sm0 & 0xFFFF) as u16),
                    f16_bits_to_f32((sm0 >> 16) as u16),
                    f16_bits_to_f32((sm1 & 0xFFFF) as u16),
                    f16_bits_to_f32((sm1 >> 16) as u16),
                )
            };

            let base_out = chunk * 64;
            let base_w = chunk * 8;
            for w in 0..8 {
                let word = qs[base_w + w];
                for byte_i in 0..4 {
                    let byte = ((word >> (byte_i * 8)) & 0xFF) as u8;
                    let idx = w * 4 + byte_i;
                    out[base_out + idx] = d1 * ((byte & 0x0F) as f32) - min1;
                    out[base_out + 32 + idx] = d2 * ((byte >> 4) as f32) - min2;
                }
            }
        }
    }
    Ok(())
}
/// UMA-aligned Structure-of-Arrays (SoA) repacked `Q6_K` weight matrix (linear 256-element order).
///
/// Splits GGML's 210-byte `Q6_K` super-blocks into 16-byte-aligned `u32` arrays:
/// - `ql`: 32 `u32` words per 256-element super-block (8 low-4-bit nibbles packed linearly per `u32`).
/// - `qh`: 16 `u32` words per 256-element super-block (16 high-2-bit pairs packed linearly per `u32`, 1 word per 16-elem sub-block).
/// - `scales`: 8 `u32` words per 256-element super-block, packing 16 pre-multiplied `f16(d * sc[s])` scales (2 per `u32`).
#[derive(Debug, Clone)]
pub struct RepackedQ6K {
    pub rows: usize,
    pub cols: usize,
    pub ql: Vec<u32>,
    pub qh: Vec<u32>,
    pub scales: Vec<u32>,
}
/// UMA-aligned Structure-of-Arrays (SoA) repacked `Q5_K` weight matrix (linear 256-element order).
///
/// Splits GGML's 176-byte `Q5_K` super-blocks into 16-byte-aligned `u32` arrays:
/// - `qs`: 32 `u32` words per 256-element super-block (8 low-4-bit nibbles packed linearly per `u32`).
/// - `qh`: 8 `u32` words per 256-element super-block (32 high bits per `u32`, 1 word per 32-elem sub-block).
/// - `scales_mins`: 8 `u32` words per 256-element super-block packing `(f16(d * sc_j), f16(dmin * m_j))`.
#[derive(Debug, Clone)]
pub struct RepackedQ5K {
    pub rows: usize,
    pub cols: usize,
    pub qs: Vec<u32>,
    pub qh: Vec<u32>,
    pub scales_mins: Vec<u32>,
}
/// Repack GGML `Q6_K` matrix `[rows, cols]` (210 bytes per 256 weights) into linear UMA SoA layout.
pub fn repack_q6_k(raw: &[u8], rows: usize, cols: usize) -> Result<RepackedQ6K> {
    let row_bytes = DType::Q6_K.row_bytes(cols)?;
    let expected = rows * row_bytes;
    if raw.len() < expected {
        return Err(CoreError::ShapeMismatch(format!(
            "q6_k buffer needs {expected} bytes for [{rows}, {cols}], got {}",
            raw.len()
        )));
    }
    let blocks_per_row = cols / 256;
    let total_blocks = rows * blocks_per_row;
    let mut ql = vec![0u32; total_blocks * 32];
    let mut qh = vec![0u32; total_blocks * 16];
    let mut scales = vec![0u32; total_blocks * 8];

    ql.par_chunks_mut(blocks_per_row * 32)
        .zip(qh.par_chunks_mut(blocks_per_row * 16))
        .zip(scales.par_chunks_mut(blocks_per_row * 8))
        .zip(raw[..expected].par_chunks_exact(row_bytes))
        .for_each(|(((row_ql, row_qh), row_sc), row_raw)| {
            for b in 0..blocks_per_row {
                let off = b * 210;
                let src_ql = &row_raw[off..off + 128];
                let src_qh = &row_raw[off + 128..off + 192];
                let src_sc = &row_raw[off + 192..off + 208];
                let d =
                    f16_bits_to_f32(u16::from_le_bytes([row_raw[off + 208], row_raw[off + 209]]));

                let sc_dst = &mut row_sc[b * 8..(b + 1) * 8];
                for (w, slot) in sc_dst.iter_mut().enumerate() {
                    let s0 = f32_to_f16_bits(d * ((src_sc[2 * w] as i8) as f32)) as u32;
                    let s1 = f32_to_f16_bits(d * ((src_sc[2 * w + 1] as i8) as f32)) as u32;
                    *slot = s0 | (s1 << 16);
                }

                let mut lo4 = [0u8; 256];
                let mut hi2 = [0u8; 256];
                for n_half in 0..2 {
                    let ql_h = &src_ql[n_half * 64..];
                    let qh_h = &src_qh[n_half * 32..];
                    let y_base = n_half * 128;
                    for l in 0..32 {
                        let e0 = y_base + l;
                        let e1 = e0 + 32;
                        let e2 = e0 + 64;
                        let e3 = e0 + 96;
                        lo4[e0] = ql_h[l] & 0x0F;
                        hi2[e0] = qh_h[l] & 3;
                        lo4[e1] = ql_h[l + 32] & 0x0F;
                        hi2[e1] = (qh_h[l] >> 2) & 3;
                        lo4[e2] = ql_h[l] >> 4;
                        hi2[e2] = (qh_h[l] >> 4) & 3;
                        lo4[e3] = ql_h[l + 32] >> 4;
                        hi2[e3] = (qh_h[l] >> 6) & 3;
                    }
                }

                let ql_dst = &mut row_ql[b * 32..(b + 1) * 32];
                for (w, slot) in ql_dst.iter_mut().enumerate() {
                    let base = w * 8;
                    let mut word = 0u32;
                    for i in 0..8 {
                        word |= (lo4[base + i] as u32) << (i * 4);
                    }
                    *slot = word;
                }

                let qh_dst = &mut row_qh[b * 16..(b + 1) * 16];
                for (w, slot) in qh_dst.iter_mut().enumerate() {
                    let base = w * 16;
                    let mut word = 0u32;
                    for i in 0..16 {
                        word |= (hi2[base + i] as u32) << (i * 2);
                    }
                    *slot = word;
                }
            }
        });

    Ok(RepackedQ6K {
        rows,
        cols,
        ql,
        qh,
        scales,
    })
}
/// CPU reference dequantization of `RepackedQ6K` for parity testing.
pub fn dequantize_repacked_q6_k_row(
    repacked: &RepackedQ6K,
    row: usize,
    dst: &mut [f32],
) -> Result<()> {
    if row >= repacked.rows || dst.len() != repacked.cols {
        return Err(CoreError::ShapeMismatch(
            "repacked q6_k row/col mismatch".into(),
        ));
    }
    let blocks_per_row = repacked.cols / 256;
    let ql_row = &repacked.ql[row * blocks_per_row * 32..(row + 1) * blocks_per_row * 32];
    let qh_row = &repacked.qh[row * blocks_per_row * 16..(row + 1) * blocks_per_row * 16];
    let sc_row = &repacked.scales[row * blocks_per_row * 8..(row + 1) * blocks_per_row * 8];

    for b in 0..blocks_per_row {
        let ql = &ql_row[b * 32..(b + 1) * 32];
        let qh = &qh_row[b * 16..(b + 1) * 16];
        let sc = &sc_row[b * 8..(b + 1) * 8];
        let out = &mut dst[b * 256..(b + 1) * 256];
        for s in 0..16 {
            let sc_word = sc[s / 2];
            let d = f16_bits_to_f32(if s % 2 == 0 {
                (sc_word & 0xFFFF) as u16
            } else {
                (sc_word >> 16) as u16
            });
            let qh_word = qh[s];
            for e in 0..16 {
                let g = s * 16 + e;
                let lo = (ql[g / 8] >> ((g % 8) * 4)) & 0x0F;
                let hi = (qh_word >> (e * 2)) & 3;
                let q = (lo | (hi << 4)) as i32 - 32;
                out[g] = d * (q as f32);
            }
        }
    }
    Ok(())
}
/// Repack GGML `Q5_K` matrix `[rows, cols]` (176 bytes per 256 weights) into linear UMA SoA layout.
pub fn repack_q5_k(raw: &[u8], rows: usize, cols: usize) -> Result<RepackedQ5K> {
    let row_bytes = DType::Q5_K.row_bytes(cols)?;
    let expected = rows * row_bytes;
    if raw.len() < expected {
        return Err(CoreError::ShapeMismatch(format!(
            "q5_k buffer needs {expected} bytes for [{rows}, {cols}], got {}",
            raw.len()
        )));
    }
    let blocks_per_row = cols / 256;
    let total_blocks = rows * blocks_per_row;
    let mut qs = vec![0u32; total_blocks * 32];
    let mut qh = vec![0u32; total_blocks * 8];
    let mut scales_mins = vec![0u32; total_blocks * 8];

    qs.par_chunks_mut(blocks_per_row * 32)
        .zip(qh.par_chunks_mut(blocks_per_row * 8))
        .zip(scales_mins.par_chunks_mut(blocks_per_row * 8))
        .zip(raw[..expected].par_chunks_exact(row_bytes))
        .for_each(|(((row_qs, row_qh), row_sm), row_raw)| {
            for b in 0..blocks_per_row {
                let off = b * 176;
                let d = f16_bits_to_f32(u16::from_le_bytes([row_raw[off], row_raw[off + 1]]));
                let dmin =
                    f16_bits_to_f32(u16::from_le_bytes([row_raw[off + 2], row_raw[off + 3]]));
                let mut sc_bytes = [0u8; 12];
                sc_bytes.copy_from_slice(&row_raw[off + 4..off + 16]);
                let raw_qh = &row_raw[off + 16..off + 48];
                let raw_qs = &row_raw[off + 48..off + 176];

                let sm_dst = &mut row_sm[b * 8..(b + 1) * 8];
                for (j, slot) in sm_dst.iter_mut().enumerate() {
                    let (sc, m) = get_scale_min_k4(j, &sc_bytes);
                    let eff_scale = f32_to_f16_bits(d * (sc as f32)) as u32;
                    let eff_min = f32_to_f16_bits(dmin * (m as f32)) as u32;
                    *slot = eff_scale | (eff_min << 16);
                }

                let qs_dst = &mut row_qs[b * 32..(b + 1) * 32];
                let qh_dst = &mut row_qh[b * 8..(b + 1) * 8];
                for chunk in 0..4 {
                    let ql = &raw_qs[chunk * 32..(chunk + 1) * 32];
                    let u1 = 1u8 << (chunk * 2);
                    let u2 = 2u8 << (chunk * 2);
                    let mut hi_w0 = 0u32;
                    let mut hi_w1 = 0u32;
                    for w in 0..4 {
                        let mut lo_w0 = 0u32;
                        let mut lo_w1 = 0u32;
                        for i in 0..8 {
                            let l = w * 8 + i;
                            lo_w0 |= ((ql[l] & 0x0F) as u32) << (i * 4);
                            lo_w1 |= ((ql[l] >> 4) as u32) << (i * 4);
                            if (raw_qh[l] & u1) != 0 {
                                hi_w0 |= 1u32 << l;
                            }
                            if (raw_qh[l] & u2) != 0 {
                                hi_w1 |= 1u32 << l;
                            }
                        }
                        qs_dst[chunk * 8 + w] = lo_w0;
                        qs_dst[chunk * 8 + 4 + w] = lo_w1;
                    }
                    qh_dst[chunk * 2] = hi_w0;
                    qh_dst[chunk * 2 + 1] = hi_w1;
                }
            }
        });

    Ok(RepackedQ5K {
        rows,
        cols,
        qs,
        qh,
        scales_mins,
    })
}
/// CPU reference dequantization of `RepackedQ5K` for parity testing.
pub fn dequantize_repacked_q5_k_row(
    repacked: &RepackedQ5K,
    row: usize,
    dst: &mut [f32],
) -> Result<()> {
    if row >= repacked.rows || dst.len() != repacked.cols {
        return Err(CoreError::ShapeMismatch(
            "repacked q5_k row/col mismatch".into(),
        ));
    }
    let blocks_per_row = repacked.cols / 256;
    let qs_row = &repacked.qs[row * blocks_per_row * 32..(row + 1) * blocks_per_row * 32];
    let qh_row = &repacked.qh[row * blocks_per_row * 8..(row + 1) * blocks_per_row * 8];
    let sm_row = &repacked.scales_mins[row * blocks_per_row * 8..(row + 1) * blocks_per_row * 8];

    for b in 0..blocks_per_row {
        let qs = &qs_row[b * 32..(b + 1) * 32];
        let qh = &qh_row[b * 8..(b + 1) * 8];
        let sm = &sm_row[b * 8..(b + 1) * 8];
        let out = &mut dst[b * 256..(b + 1) * 256];
        for j in 0..8 {
            let sm_w = sm[j];
            let d = f16_bits_to_f32((sm_w & 0xFFFF) as u16);
            let min = f16_bits_to_f32((sm_w >> 16) as u16);
            let qh_w = qh[j];
            for l in 0..32 {
                let lo = (qs[j * 4 + l / 8] >> ((l % 8) * 4)) & 0x0F;
                let hi = ((qh_w >> l) & 1) << 4;
                out[j * 32 + l] = d * ((lo | hi) as f32) - min;
            }
        }
    }
    Ok(())
}
