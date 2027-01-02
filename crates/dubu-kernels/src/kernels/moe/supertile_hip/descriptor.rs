//! GPU-built super-tile descriptor layout, MALL tile swizzle, and regime selection.

use std::sync::OnceLock;

/// `u32` words per GPU-built super-tile descriptor: `[expert, cnt, (tok, slot)*32, 0, 0]`.
pub const SUPERTILE_DESCRIPTOR_WORDS: usize = 68;
/// Header words at the start of each super-tile descriptor.
pub const SUPERTILE_DESCRIPTOR_HEADER_WORDS: usize = 2;
/// Maximum routed slots packed into one super-tile descriptor.
pub const SUPERTILE_DESCRIPTOR_SLOTS: usize = 32;
/// `u32` words per legacy tile16 metadata record.
#[allow(dead_code)]
pub const LEGACY_DESCRIPTOR_WORDS: usize = 34;

#[cfg(all(feature = "hip", target_os = "linux"))]
pub(super) const SUPER_META_STRIDE: usize = SUPERTILE_DESCRIPTOR_WORDS;
#[cfg(all(feature = "hip", target_os = "linux"))]
pub(super) const LEGACY_META_STRIDE: usize = LEGACY_DESCRIPTOR_WORDS;

/// Valid `n_first` swizzle choices for MALL-aware tile coordinate ordering.
#[allow(dead_code)]
pub const N_FIRST_CHOICES: [usize; 5] = [1, 2, 4, 8, 16];
/// Environment override selecting the validated `n_first` swizzle choice.
#[allow(dead_code)]
pub const N_FIRST_ENV: &str = "DUBU_QWEN4_MOE_N_FIRST";
/// Default `n_first` when the environment override is unset or invalid.
#[allow(dead_code)]
pub const N_FIRST_DEFAULT: usize = 8;

/// One GPU-built indirect super-tile descriptor decoded from `super_meta`.
#[allow(dead_code)]
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct SupertileDescriptor {
    pub expert: u32,
    pub count: u32,
    pub rows: Vec<(u32, u32)>,
}

/// Word offset of super-tile `tile_idx` in the GPU-built descriptor array.
///
/// Returns `None` on `usize` overflow so callers can bounds-check safely.
pub fn supertile_descriptor_offset(tile_idx: usize) -> Option<usize> {
    tile_idx.checked_mul(SUPERTILE_DESCRIPTOR_WORDS)
}

/// Word offset of row `row` `(tok, slot)` pair relative to a descriptor start.
pub fn supertile_descriptor_row_word(row: usize) -> Option<usize> {
    SUPERTILE_DESCRIPTOR_HEADER_WORDS.checked_add(row.checked_mul(2)?)
}

/// Decode one GPU-built super-tile descriptor, validating header and row bounds.
#[allow(dead_code)]
pub fn decode_supertile_descriptor(meta: &[u32], tile_idx: usize) -> Option<SupertileDescriptor> {
    let base = supertile_descriptor_offset(tile_idx)?;
    let end = base.checked_add(SUPERTILE_DESCRIPTOR_WORDS)?;
    if end > meta.len() {
        return None;
    }
    let expert = meta[base];
    let count = meta[base + 1];
    if count == 0 || count as usize > SUPERTILE_DESCRIPTOR_SLOTS {
        return None;
    }
    let mut rows = Vec::with_capacity(count as usize);
    for r in 0..count as usize {
        let off = base.checked_add(supertile_descriptor_row_word(r)?)?;
        let slot_off = off.checked_add(1)?;
        if slot_off >= end {
            return None;
        }
        rows.push((meta[off], meta[slot_off]));
    }
    Some(SupertileDescriptor {
        expert,
        count,
        rows,
    })
}

/// Encode one super-tile descriptor into the exact GPU `super_meta` layout.
#[allow(dead_code)]
pub fn encode_supertile_descriptor(expert: u32, rows: &[(u32, u32)]) -> Vec<u32> {
    assert!(!rows.is_empty() && rows.len() <= SUPERTILE_DESCRIPTOR_SLOTS);
    let mut out = vec![0u32; SUPERTILE_DESCRIPTOR_WORDS];
    out[0] = expert;
    out[1] = rows.len() as u32;
    for (i, &(tok, slot)) in rows.iter().enumerate() {
        let off = supertile_descriptor_row_word(i).expect("descriptor row offset overflow");
        let slot_off = off.checked_add(1).expect("descriptor slot offset overflow");
        out[off] = tok;
        out[slot_off] = slot;
    }
    out
}

/// Balanced contiguous Stream-K task range for one worker over `total_tasks`.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
#[allow(dead_code)]
pub struct StreamKRange {
    pub start: usize,
    pub count: usize,
}

#[allow(dead_code)]
impl StreamKRange {
    pub fn end(&self) -> usize {
        self.start + self.count
    }

    pub fn is_empty(&self) -> bool {
        self.count == 0
    }
}

/// Partition `total_tasks` work units across `workers` persistent CTAs.
///
/// Ranges are disjoint, cover `0..total_tasks`, and differ in size by at most one.
#[allow(dead_code)]
pub fn streamk_partition(total_tasks: usize, workers: usize, worker: usize) -> StreamKRange {
    if total_tasks == 0 || workers == 0 || worker >= workers {
        return StreamKRange { start: 0, count: 0 };
    }
    let q = total_tasks / workers;
    let r = total_tasks % workers;
    let start = worker * q + worker.min(r);
    let count = q + usize::from(worker < r);
    StreamKRange { start, count }
}

/// Parse a raw `DUBU_QWEN4_MOE_N_FIRST` value, accepting only `{1, 2, 4, 8, 16}`.
#[allow(dead_code)]
pub fn parse_n_first_selector(raw: &str) -> Option<usize> {
    raw.trim()
        .parse::<usize>()
        .ok()
        .filter(|v| N_FIRST_CHOICES.contains(v))
}

/// Validated `n_first` selector with environment override.
#[allow(dead_code)]
pub fn n_first_selector() -> usize {
    static N_FIRST: OnceLock<usize> = OnceLock::new();
    *N_FIRST.get_or_init(|| {
        std::env::var(N_FIRST_ENV)
            .ok()
            .and_then(|s| parse_n_first_selector(&s))
            .unwrap_or(N_FIRST_DEFAULT)
    })
}

/// Index of a validated `n_first` choice within `N_FIRST_CHOICES`.
#[allow(dead_code)]
pub fn n_first_choice_index(n_first: usize) -> usize {
    N_FIRST_CHOICES
        .iter()
        .position(|&v| v == n_first)
        .unwrap_or(3)
}

/// Decode the low-3-bit `n_first` code carried in `gridDim.x / nb_blocks`.
#[allow(dead_code)]
pub fn decode_n_first_code(code: usize) -> usize {
    N_FIRST_CHOICES[code.min(N_FIRST_CHOICES.len() - 1)]
}

/// Clamp a requested `n_first` to `{1,2,4,8,16}`, `<= n_blocks`, and a divisor of
/// `n_blocks` so the MALL swizzle remains a bijection over every tile coordinate.
#[allow(dead_code)]
pub fn clamp_n_first(requested: usize, n_blocks: usize) -> usize {
    if n_blocks == 0 {
        return 1;
    }
    let cap = requested.clamp(1, 16);
    for &c in N_FIRST_CHOICES.iter().rev() {
        if c <= cap && c <= n_blocks && n_blocks % c == 0 {
            return c;
        }
    }
    1
}

/// MALL-aware tile coordinate swizzle: `n_first` adjacent N-blocks of a tile are
/// visited before advancing within the tile chunk, improving MALL slice locality.
///
/// Returns `None` when `linear` is outside `n_tiles * n_blocks`.
#[allow(dead_code)]
pub fn mall_swizzle_tile_coord(
    linear: usize,
    n_tiles: usize,
    n_blocks: usize,
    n_first: usize,
) -> Option<(usize, usize)> {
    if n_tiles == 0 || n_blocks == 0 || linear >= n_tiles * n_blocks {
        return None;
    }
    let nf = clamp_n_first(n_first, n_blocks).max(1);
    let chunk = n_tiles * nf;
    let chunk_idx = linear / chunk;
    let within = linear % chunk;
    let tile = within / nf;
    let nb_in_chunk = within % nf;
    let nb = chunk_idx * nf + nb_in_chunk;
    debug_assert!(tile < n_tiles && nb < n_blocks);
    Some((tile, nb))
}

/// Decode a Stream-K task index into a swizzled `(tile, nb_block)` via the descriptor
/// array geometry.
#[allow(dead_code)]
pub fn streamk_task_coord(
    task: usize,
    total_tiles: usize,
    nb_blocks: usize,
    n_first: usize,
) -> Option<(usize, usize)> {
    mall_swizzle_tile_coord(task, total_tiles, nb_blocks, n_first)
}

/// Encode a Stream-K worker grid (`gridDim.x / nb_blocks`) carrying the validated
/// `n_first` choice in its low 3 bits. Base grid tiles are a multiple of 8 so the
/// device kernel can decode the choice without an extra ABI parameter.
#[allow(dead_code)]
pub fn encode_streamk_grid_tiles(target_ctas: usize, nb_blocks: usize, n_first: usize) -> usize {
    let nb = nb_blocks.max(1);
    let code = n_first_choice_index(clamp_n_first(n_first, 16)) as usize;
    let desired = target_ctas.max(1).div_ceil(nb).max(8);
    let base = desired.div_ceil(8) * 8;
    base + code
}

/// Decode the `n_first` choice from an encoded Stream-K grid tiles value.
#[allow(dead_code)]
pub fn decode_streamk_n_first(grid_tiles: usize) -> usize {
    decode_n_first_code(grid_tiles & 7)
}

/// Kernel regime selected for a super-tile gate/up or down projection.
#[allow(dead_code)]
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum SupertileRegime {
    /// Small-M flat 16x64 Stream-K kernel with split-K in `2..=4`.
    Flat16x64StreamK { split_k: u32 },
    /// Large-M 64x128 double-buffered LDS tile kernel.
    Lds64x128,
}

/// Split-K factor for the flat 16x64 Stream-K small-M regime, always in `2..=4`.
#[allow(dead_code)]
pub fn flat_streamk_split_k(m: usize) -> u32 {
    match m {
        0..=8 => 4,
        9..=12 => 3,
        _ => 2,
    }
}

/// Dual-regime dispatch: `M <= 16` selects flat 16x64 Stream-K (`split_k` 2..=4),
/// `M >= 32` (and the 17..=31 transition band) selects 64x128 LDS tiles.
#[allow(dead_code)]
pub fn select_supertile_regime(m: usize) -> SupertileRegime {
    if m <= 16 {
        SupertileRegime::Flat16x64StreamK {
            split_k: flat_streamk_split_k(m),
        }
    } else {
        SupertileRegime::Lds64x128
    }
}
