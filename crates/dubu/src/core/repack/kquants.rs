use crate::core::dtype::{CoreError, DType, Result};
use crate::core::quant::{f16_bits_to_f32, f32_to_f16_bits, get_scale_min_k4};
use rayon::prelude::*;
use std::sync::OnceLock;
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};

/// Compact Q4_K scale record (20 B = 5 `u32` words per 256-weight super-block) used on
/// Qualcomm Adreno (or when `DUBU_Q4K_COMPACT=1` requests it): `d:f16 | dmin:f16<<16`, then
/// four words holding two 6-bit `(sc, m)` byte pairs each. Together with 128 B of `qs` this
/// is 148 B/block instead of the legacy pre-multiplied F16 SoA layout's 160 B/block.
pub const Q4K_COMPACT_SCALE_WORDS_PER_BLOCK: usize = 5;
/// Legacy SoA scale words per super-block (8 x packed `(f16(d*sc), f16(dmin*m))`).
pub const Q4K_LEGACY_SCALE_WORDS_PER_BLOCK: usize = 8;
/// Repacked bytes per super-block: compact = 128 B `qs` + 20 B scales = 148 B.
pub const Q4K_COMPACT_BYTES_PER_BLOCK: usize = 148;
/// Legacy repacked bytes per super-block: 128 B `qs` + 32 B scales = 160 B.
pub const Q4K_LEGACY_BYTES_PER_BLOCK: usize = 160;

static Q4K_ADRENO_FAMILY: AtomicBool = AtomicBool::new(false);
static Q6K_COMPACT_DEFAULT: AtomicBool = AtomicBool::new(false);
static Q4K_COMPACT_BLOCKS: AtomicU64 = AtomicU64::new(0);
static Q4K_COMPACT_SAVED_BYTES: AtomicU64 = AtomicU64::new(0);

/// Enable compact 212 B/block `Q6_K` SoA (`d:f16` + `16 x i8` = 5 words/block) by default.
pub(crate) fn set_q6k_compact_default(enable: bool) {
    Q6K_COMPACT_DEFAULT.store(enable, Ordering::Relaxed);
}

pub(crate) fn q6k_compact_layout_enabled() -> bool {
    static OVERRIDE: OnceLock<Option<bool>> = OnceLock::new();
    match *OVERRIDE.get_or_init(|| {
        std::env::var("DUBU_Q6K_COMPACT")
            .ok()
            .as_deref()
            .and_then(|raw| parse_q4k_compact_override(Some(raw)))
    }) {
        Some(v) => v,
        None => Q6K_COMPACT_DEFAULT.load(Ordering::Relaxed),
    }
}

/// Parse the raw `DUBU_Q4K_COMPACT` value into an explicit override: `Some(true)` for
/// `1/true/on/yes`, `Some(false)` for any other value, and `None` when the variable is unset
/// so the Qualcomm Adreno default applies.
fn parse_q4k_compact_override(raw: Option<&str>) -> Option<bool> {
    raw.map(|v| {
        matches!(
            v.trim().to_ascii_lowercase().as_str(),
            "1" | "true" | "on" | "yes"
        )
    })
}

fn q4k_compact_env_override() -> Option<bool> {
    static OVERRIDE: OnceLock<Option<bool>> = OnceLock::new();
    *OVERRIDE.get_or_init(|| {
        std::env::var("DUBU_Q4K_COMPACT")
            .ok()
            .as_deref()
            .and_then(|raw| parse_q4k_compact_override(Some(raw)))
    })
}

/// Whether the compiled `Q4KSoA` kernels can decode the compact 148 B/block scale records.
/// Every Q4_K SoA dispatch path (GEMV row/row-pair/row4, fused gate/up, Q8_1 DP4A, embedding,
/// and the f32 prefill GEMM) decodes compact records, and dispatch auto-detects the layout from
/// `scales_mins.len`, so the layout is available on every supported backend.
const Q4K_COMPACT_LAYOUT_SUPPORTED: bool = true;

/// Resolve whether repacking should emit the compact 148 B/block Q4_K scale layout.
///
/// - unset (`None`): on for Qualcomm Adreno devices that support the layout, off otherwise;
/// - explicit `DUBU_Q4K_COMPACT=1` (or `true`/`on`/`yes`): on wherever the layout is
///   supported;
/// - explicit `DUBU_Q4K_COMPACT=0` (or any other set value): always off.
fn resolve_q4k_compact_layout(
    is_adreno: bool,
    layout_supported: bool,
    env_override: Option<bool>,
) -> bool {
    match env_override {
        Some(force) => force && layout_supported,
        None => is_adreno && layout_supported,
    }
}

/// Record whether the active device belongs to the Qualcomm Adreno family so the compact
/// Q4_K scale layout defaults on for Adreno (legacy 160 B path otherwise).
pub fn set_q4k_adreno_family_default(is_adreno: bool) {
    Q4K_ADRENO_FAMILY.store(is_adreno, Ordering::Relaxed);
}

/// Whether repacking should emit the compact 148 B/block Q4_K layout.
///
/// Defaults on for Qualcomm Adreno devices; `DUBU_Q4K_COMPACT=0` opts out and
/// `DUBU_Q4K_COMPACT=1` forces it on wherever the layout is supported.
pub fn q4k_compact_layout_enabled() -> bool {
    resolve_q4k_compact_layout(
        Q4K_ADRENO_FAMILY.load(Ordering::Relaxed),
        Q4K_COMPACT_LAYOUT_SUPPORTED,
        q4k_compact_env_override(),
    )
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
/// - `scales_mins`: legacy 8 `u32` words per 256-element super-block, each packing
///   `(d * sc_j as f16, dmin * m_j as f16)` for sub-block `j in 0..8`; compact 5 `u32` words
///   holding the raw `d`/`dmin` f16 pair and eight 6-bit `(sc, m)` byte pairs.
///
/// This removes 6-bit scale unpacking bit-twiddling and `d`/`dmin` multiplications from the
/// GPU inner loop (legacy) or halves scale storage while decoding once per half-chunk (compact),
/// while aligning every super-block to power-of-two boundaries. Dispatch detects the layout from
/// `scales_mins.len`.
#[derive(Debug, Clone)]
pub struct RepackedQ4K {
    pub rows: usize,
    pub cols: usize,
    pub qs: Vec<u32>,
    /// Legacy: 8 `u32`/block of packed `(f16(d*sc), f16(dmin*m))`; compact: 5 `u32`/block.
    pub scales_mins: Vec<u32>,
}
/// Repack a GGML `Q4_K` matrix `[rows, cols]` (144 bytes per 256 weights) into UMA SoA layout in parallel.
/// Emits the compact 148 B/block scale layout by default on Qualcomm Adreno (opt out with
/// `DUBU_Q4K_COMPACT=0`), otherwise the legacy 160 B/block pre-multiplied F16 SoA layout.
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

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn q4k_compact_env_override_parses_values() {
        assert_eq!(parse_q4k_compact_override(None), None);
        for on in ["1", "true", "on", "yes", " TRUE ", "On"] {
            assert_eq!(
                parse_q4k_compact_override(Some(on)),
                Some(true),
                "raw={on:?}"
            );
        }
        for off in ["0", "false", "off", "no", "2", ""] {
            assert_eq!(
                parse_q4k_compact_override(Some(off)),
                Some(false),
                "raw={off:?}"
            );
        }
    }

    #[test]
    fn q4k_compact_default_resolution_is_adreno_only() {
        // Adreno with a supported layout and DUBU_Q4K_COMPACT unset -> compact on.
        assert!(resolve_q4k_compact_layout(true, true, None));
        // Non-Adreno unset -> legacy 160 B default.
        assert!(!resolve_q4k_compact_layout(false, true, None));
        // Unsupported layout stays legacy even on Adreno.
        assert!(!resolve_q4k_compact_layout(true, false, None));
    }

    #[test]
    fn q4k_compact_env_overrides_resolution() {
        // Explicit 0 disables even on eligible Adreno.
        assert!(!resolve_q4k_compact_layout(true, true, Some(false)));
        // Explicit 1 forces on where eligible.
        assert!(resolve_q4k_compact_layout(true, true, Some(true)));
        // Explicit 1 enables on non-Adreno devices whenever the layout is supported.
        assert!(resolve_q4k_compact_layout(false, true, Some(true)));
        // Explicit 1 cannot bypass an unsupported layout.
        assert!(!resolve_q4k_compact_layout(true, false, Some(true)));
        assert!(!resolve_q4k_compact_layout(false, false, Some(true)));
    }

    #[test]
    fn q4k_soa_layout_detection_from_scales_len() {
        let rows = 4usize;
        let cols = 512usize;
        let blocks = rows * (cols / 256);
        // Compact 5 words/block vs legacy 8 words/block lengths are distinct.
        assert!(crate::kernels::q4k_scales::q4k_soa_is_compact(
            blocks * Q4K_COMPACT_SCALE_WORDS_PER_BLOCK,
            rows,
            cols
        ));
        assert!(!crate::kernels::q4k_scales::q4k_soa_is_compact(
            blocks * Q4K_LEGACY_SCALE_WORDS_PER_BLOCK,
            rows,
            cols
        ));
        // Malformed or degenerate buffers fall back to the legacy path.
        assert!(!crate::kernels::q4k_scales::q4k_soa_is_compact(0, 0, 0));
        assert!(!crate::kernels::q4k_scales::q4k_soa_is_compact(
            blocks, rows, cols
        ));
        assert!(!crate::kernels::q4k_scales::q4k_soa_is_compact(
            blocks * 6,
            rows,
            cols
        ));
    }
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
    let compact = q6k_compact_layout_enabled();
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
    let sc_words = if compact {
        Q4K_COMPACT_SCALE_WORDS_PER_BLOCK
    } else {
        Q4K_LEGACY_SCALE_WORDS_PER_BLOCK
    };
    let mut ql = vec![0u32; total_blocks * 32];
    let mut qh = vec![0u32; total_blocks * 16];
    let mut scales = vec![0u32; total_blocks * sc_words];

    ql.par_chunks_mut(blocks_per_row * 32)
        .zip(qh.par_chunks_mut(blocks_per_row * 16))
        .zip(scales.par_chunks_mut(blocks_per_row * sc_words))
        .zip(raw[..expected].par_chunks_exact(row_bytes))
        .for_each(|(((row_ql, row_qh), row_sc), row_raw)| {
            for b in 0..blocks_per_row {
                let off = b * 210;
                let src_ql = &row_raw[off..off + 128];
                let src_qh = &row_raw[off + 128..off + 192];
                let src_sc = &row_raw[off + 192..off + 208];
                let d_bits = u16::from_le_bytes([row_raw[off + 208], row_raw[off + 209]]);

                if compact {
                    let sc_dst = &mut row_sc[b * 5..(b + 1) * 5];
                    sc_dst[0] = d_bits as u32;
                    for w in 0..4 {
                        sc_dst[1 + w] = u32::from_le_bytes([
                            src_sc[w * 4],
                            src_sc[w * 4 + 1],
                            src_sc[w * 4 + 2],
                            src_sc[w * 4 + 3],
                        ]);
                    }
                } else {
                    let d = f16_bits_to_f32(d_bits);
                    let sc_dst = &mut row_sc[b * 8..(b + 1) * 8];
                    for (w, slot) in sc_dst.iter_mut().enumerate() {
                        let s0 = f32_to_f16_bits(d * ((src_sc[2 * w] as i8) as f32)) as u32;
                        let s1 = f32_to_f16_bits(d * ((src_sc[2 * w + 1] as i8) as f32)) as u32;
                        *slot = s0 | (s1 << 16);
                    }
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
    let compact = repacked.scales.len()
        == repacked.rows * blocks_per_row * Q4K_COMPACT_SCALE_WORDS_PER_BLOCK
        && repacked.scales.len()
            != repacked.rows * blocks_per_row * Q4K_LEGACY_SCALE_WORDS_PER_BLOCK;
    let sc_stride = if compact {
        Q4K_COMPACT_SCALE_WORDS_PER_BLOCK
    } else {
        Q4K_LEGACY_SCALE_WORDS_PER_BLOCK
    };
    let ql_row = &repacked.ql[row * blocks_per_row * 32..(row + 1) * blocks_per_row * 32];
    let qh_row = &repacked.qh[row * blocks_per_row * 16..(row + 1) * blocks_per_row * 16];
    let sc_row =
        &repacked.scales[row * blocks_per_row * sc_stride..(row + 1) * blocks_per_row * sc_stride];

    for b in 0..blocks_per_row {
        let ql = &ql_row[b * 32..(b + 1) * 32];
        let qh = &qh_row[b * 16..(b + 1) * 16];
        let sc = &sc_row[b * sc_stride..(b + 1) * sc_stride];
        let out = &mut dst[b * 256..(b + 1) * 256];
        let d_block = if compact {
            f16_bits_to_f32((sc[0] & 0xFFFF) as u16)
        } else {
            0.0
        };
        for s in 0..16 {
            let d = if compact {
                let sw = sc[1 + (s >> 2)];
                let raw_sc = ((sw >> ((s & 3) * 8)) & 0xFF) as u8 as i8;
                d_block * (raw_sc as f32)
            } else {
                let sc_word = sc[s / 2];
                f16_bits_to_f32(if s % 2 == 0 {
                    (sc_word & 0xFFFF) as u16
                } else {
                    (sc_word >> 16) as u16
                })
            };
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
