//! Qwen4 MoE prefill "expert super-tile" dispatch (HIPRTC fast path).
//!
//! Controlled via `DUBU_QWEN4_MOE_SUPERTILE=<level>`:
//!   0: legacy CubeCL tile16 path
//!   1: parallel super-tile + legacy tile16 metadata builder only (legacy WMMA kernels)
//!   2: + HIPRTC FP16 super-tile stage 1 (gate+up+SwiGLU+FWHT-32), legacy stage 2
//!   3: + HIPRTC FP16 super-tile stage 2 (DQ4 and DQ3 down_proj), fused reduce
//!      [default on HIP for `batch >= 128`]
//!   4: HIPRTC INT8 WMMA super-tile (BM=32, 21.0 KiB LDS -> 3 WGs/CU, fused FWHT-32+Q8_1)
//!      [opt-in via `DUBU_QWEN4_MOE_SUPERTILE=4`]
//!
//! `DUBU_QWEN4_MOE_SUPERTILE_MIN_BATCH` overrides the `128` batch cutoff.
//! `DUBU_QWEN4_MOE_SUPERTILE_ATOMIC=1` enables fused weighted `atomicAdd` reduce in stage 2.
//! `DUBU_QWEN4_MOE_SUB_PROFILE=1` enables synced per-sub-stage timers printed to stderr
//! (`[moe-sub ...]`).

use crate::kernels::backend::{Device, GpuBuffer};
use std::sync::OnceLock;
use std::sync::atomic::{AtomicU64, Ordering};
#[cfg(all(feature = "hip", target_os = "linux"))]
use std::time::Instant;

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
const SUPER_META_STRIDE: usize = SUPERTILE_DESCRIPTOR_WORDS;
#[cfg(all(feature = "hip", target_os = "linux"))]
const LEGACY_META_STRIDE: usize = LEGACY_DESCRIPTOR_WORDS;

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
pub fn supertile_descriptor_offset(tile_idx: usize) -> usize {
    tile_idx * SUPERTILE_DESCRIPTOR_WORDS
}

/// Word offset of row `row` `(tok, slot)` pair relative to a descriptor start.
pub fn supertile_descriptor_row_word(row: usize) -> usize {
    SUPERTILE_DESCRIPTOR_HEADER_WORDS + row * 2
}

/// Decode one GPU-built super-tile descriptor, validating header and row bounds.
#[allow(dead_code)]
pub fn decode_supertile_descriptor(meta: &[u32], tile_idx: usize) -> Option<SupertileDescriptor> {
    let base = supertile_descriptor_offset(tile_idx);
    if base + SUPERTILE_DESCRIPTOR_WORDS > meta.len() {
        return None;
    }
    let expert = meta[base];
    let count = meta[base + 1];
    if count == 0 || count as usize > SUPERTILE_DESCRIPTOR_SLOTS {
        return None;
    }
    let mut rows = Vec::with_capacity(count as usize);
    for r in 0..count as usize {
        let off = base + supertile_descriptor_row_word(r);
        rows.push((meta[off], meta[off + 1]));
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
        let off = supertile_descriptor_row_word(i);
        out[off] = tok;
        out[off + 1] = slot;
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

/// MoE WMMA K-block width.
#[allow(dead_code)]
pub const MOE_BK: usize = 64;
/// K-loop macro step in units of `MOE_BK`.
#[allow(dead_code)]
pub const MOE_BK_STEP: usize = 2;

/// Next block prefetch bounds check: the full `[next_k, next_k + bk)` block must
/// lie within `end_k`, preventing partial-tail out-of-bounds reads.
#[allow(dead_code)]
pub fn prefetch_block_in_bounds(next_k: usize, end_k: usize, bk: usize) -> bool {
    next_k
        .checked_add(bk)
        .is_some_and(|block_end| block_end <= end_k)
}

/// Macro-step prefetch bounds guard for an `end_k` that may not be a multiple of
/// `BK * BK_STEP`. Both A and B operands use the same guard.
#[allow(dead_code)]
pub fn macro_prefetch_in_bounds(k0: usize, end_k: usize, bk: usize, bk_step: usize) -> bool {
    let Some(step) = bk.checked_mul(bk_step.max(1)) else {
        return false;
    };
    let Some(next) = k0.checked_add(step) else {
        return false;
    };
    prefetch_block_in_bounds(next, end_k, bk)
}

/// Symmetric A/B prefetch guards; both operands get identical bounds decisions.
#[allow(dead_code)]
pub fn symmetric_prefetch_guards(
    k0: usize,
    end_k: usize,
    bk: usize,
    bk_step: usize,
) -> (bool, bool) {
    let ok = macro_prefetch_in_bounds(k0, end_k, bk, bk_step);
    (ok, ok)
}

/// Cached `DUBU_QWEN4_MOE_SUPERTILE` level (0..=4). Defaults to `3` (FP16 super-tile) on HIP.
pub fn qwen4_supertile_level() -> u8 {
    static LEVEL: OnceLock<u8> = OnceLock::new();
    *LEVEL.get_or_init(|| {
        std::env::var("DUBU_QWEN4_MOE_SUPERTILE")
            .ok()
            .and_then(|s| s.trim().parse::<u8>().ok())
            .unwrap_or(if cfg!(all(feature = "hip", target_os = "linux")) {
                3
            } else {
                0
            })
            .min(4)
    })
}

/// Minimum batch size for M=32 super-tile dispatch (default 128 -> `n_slots / n_experts >= 4`
/// on Qwen4 256 experts `k=8`).
#[cfg(all(feature = "hip", target_os = "linux"))]
fn qwen4_supertile_min_batch() -> usize {
    static MIN_B: OnceLock<usize> = OnceLock::new();
    *MIN_B.get_or_init(|| {
        std::env::var("DUBU_QWEN4_MOE_SUPERTILE_MIN_BATCH")
            .ok()
            .and_then(|s| s.trim().parse::<usize>().ok())
            .unwrap_or(128)
            .max(1)
    })
}

#[cfg(all(feature = "hip", target_os = "linux"))]
fn supertile_atomic_reduce() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| {
        std::env::var("DUBU_QWEN4_MOE_SUPERTILE_ATOMIC")
            .ok()
            .is_some_and(|s| s.trim() == "1")
    })
}

/// Cached `DUBU_QWEN4_MOE_SUB_PROFILE` flag.
pub fn moe_subprofile_enabled() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| std::env::var_os("DUBU_QWEN4_MOE_SUB_PROFILE").is_some())
}

static SUBPROFILE_SEQ: AtomicU64 = AtomicU64::new(0);

/// Monotonic sequence number for `[moe-sub]` diagnostic lines.
pub fn moe_subprofile_next_seq() -> u64 {
    SUBPROFILE_SEQ.fetch_add(1, Ordering::Relaxed)
}

#[cfg(all(feature = "hip", target_os = "linux"))]
fn supertile_eligible(
    dev: &Device,
    batch: usize,
    h: usize,
    d_ff: usize,
    k_used: usize,
    n_experts: usize,
) -> bool {
    dev.supports_cmma_f16_f32
        && dev.profile.plane_dim == 32
        && batch >= qwen4_supertile_min_batch()
        && k_used > 0
        && (1..=512).contains(&n_experts)
        && h.is_multiple_of(128)
        && d_ff.is_multiple_of(128)
}

#[cfg(all(feature = "hip", target_os = "linux"))]
fn max_tiles_super(n_slots: usize, n_experts: usize) -> usize {
    (n_experts + n_slots / 32).min(n_slots).max(1)
}

#[cfg(all(feature = "hip", target_os = "linux"))]
fn max_tiles_legacy(n_slots: usize, n_experts: usize) -> usize {
    let ne = n_experts.min(512);
    (n_slots / 16 + ne).min(n_slots).max(1)
}

/// Grid tiles for a stage with `nb_blocks` N tiles: keeps the legacy
/// `max_super` upper bound coverage while encoding the validated `n_first`
/// selector in the low 3 bits (see `decode_streamk_n_first`).
#[cfg(all(feature = "hip", target_os = "linux"))]
fn supertile_stage_grid_tiles(_dev: &Device, nb_blocks: usize, max_super: usize) -> usize {
    let target_ctas = max_super.max(1).saturating_mul(nb_blocks.max(1));
    encode_streamk_grid_tiles(target_ctas, nb_blocks, n_first_selector())
}

#[cfg(all(feature = "hip", target_os = "linux"))]
#[allow(clippy::too_many_arguments)]
fn meta_buffers_ok(
    batch: usize,
    h: usize,
    n_slots: usize,
    n_experts: usize,
    super_meta: &GpuBuffer,
    super_count: &GpuBuffer,
    legacy_meta: &GpuBuffer,
    legacy_count: &GpuBuffer,
    act_rot: &GpuBuffer,
    act_len: usize,
    x_rot: Option<&GpuBuffer>,
) -> bool {
    let max_super = max_tiles_super(n_slots, n_experts);
    let max_legacy = max_tiles_legacy(n_slots, n_experts);
    super_meta.len >= max_super * SUPER_META_STRIDE
        && super_count.len >= 1
        && legacy_meta.len >= max_legacy * LEGACY_META_STRIDE
        && legacy_count.len >= 1
        && act_rot.len >= act_len
        && x_rot.is_none_or(|b| b.len >= batch * h)
}

/// Qwen4 DQ4 (UProg24 gate/up + UProg24 down) routed MoE forward with super-tiles.
/// Returns `false` if the path is unavailable or ineligible (caller falls back to legacy).
#[allow(clippy::too_many_arguments)]
#[cfg_attr(
    not(all(feature = "hip", target_os = "linux")),
    allow(unused_variables)
)]
pub fn qwen4_dq4_moe_forward_supertile(
    dev: &Device,
    gate_hi: &GpuBuffer,
    gate_lo: &GpuBuffer,
    gate_sc: &GpuBuffer,
    up_hi: &GpuBuffer,
    up_lo: &GpuBuffer,
    up_sc: &GpuBuffer,
    down_hi: &GpuBuffer,
    down_lo: &GpuBuffer,
    down_sc: &GpuBuffer,
    x_rot: &GpuBuffer,
    top_idx: &GpuBuffer,
    top_w: &GpuBuffer,
    act_rot_scratch: &GpuBuffer,
    slot_scratch: Option<&GpuBuffer>,
    x_q8: Option<(&GpuBuffer, &GpuBuffer)>,
    act_q8: Option<(&GpuBuffer, &GpuBuffer)>,
    super_meta: &GpuBuffer,
    super_count: &GpuBuffer,
    legacy_meta: &GpuBuffer,
    legacy_count: &GpuBuffer,
    out: &GpuBuffer,
    batch: usize,
    h: usize,
    d_ff: usize,
    k_used: usize,
) -> bool {
    #[cfg(all(feature = "hip", target_os = "linux"))]
    {
        dq4_supertile_impl(
            dev,
            gate_hi,
            gate_lo,
            gate_sc,
            up_hi,
            up_lo,
            up_sc,
            down_hi,
            down_lo,
            down_sc,
            x_rot,
            top_idx,
            top_w,
            act_rot_scratch,
            slot_scratch,
            x_q8,
            act_q8,
            super_meta,
            super_count,
            legacy_meta,
            legacy_count,
            out,
            batch,
            h,
            d_ff,
            k_used,
        )
    }
    #[cfg(not(all(feature = "hip", target_os = "linux")))]
    {
        false
    }
}

#[cfg(all(feature = "hip", target_os = "linux"))]
#[allow(clippy::too_many_arguments)]
fn dq4_supertile_impl(
    dev: &Device,
    gate_hi: &GpuBuffer,
    gate_lo: &GpuBuffer,
    gate_sc: &GpuBuffer,
    up_hi: &GpuBuffer,
    up_lo: &GpuBuffer,
    up_sc: &GpuBuffer,
    down_hi: &GpuBuffer,
    down_lo: &GpuBuffer,
    down_sc: &GpuBuffer,
    x_rot: &GpuBuffer,
    top_idx: &GpuBuffer,
    top_w: &GpuBuffer,
    act_rot_scratch: &GpuBuffer,
    slot_scratch: Option<&GpuBuffer>,
    x_q8: Option<(&GpuBuffer, &GpuBuffer)>,
    act_q8: Option<(&GpuBuffer, &GpuBuffer)>,
    super_meta: &GpuBuffer,
    super_count: &GpuBuffer,
    legacy_meta: &GpuBuffer,
    legacy_count: &GpuBuffer,
    out: &GpuBuffer,
    batch: usize,
    h: usize,
    d_ff: usize,
    k_used: usize,
) -> bool {
    use crate::kernels::hiprtc;
    let level = qwen4_supertile_level();
    if level == 0 {
        return false;
    }
    let gu_sc_stride = d_ff.div_ceil(4) * (h / 32);
    let n_experts = gate_sc.len / gu_sc_stride.max(1);
    if !supertile_eligible(dev, batch, h, d_ff, k_used, n_experts) {
        return false;
    }
    let n_slots = batch * k_used;
    if !meta_buffers_ok(
        batch,
        h,
        n_slots,
        n_experts,
        super_meta,
        super_count,
        legacy_meta,
        legacy_count,
        act_rot_scratch,
        n_slots * d_ff,
        Some(x_rot),
    ) {
        return false;
    }
    let max_super = max_tiles_super(n_slots, n_experts);
    let gu_bp_stride = d_ff.div_ceil(4) * 4 * (h / 32) * 2;
    let dn_bp_stride = h.div_ceil(4) * 4 * (d_ff / 32) * 2;
    let dn_sc_stride = h.div_ceil(4) * (d_ff / 32);
    let subprof = moe_subprofile_enabled();

    let t_b = Instant::now();
    if !hiprtc::try_moe_supertile_build(
        dev,
        top_idx,
        super_meta,
        super_count,
        legacy_meta,
        legacy_count,
        n_slots,
        k_used,
        n_experts,
    ) {
        return false;
    }
    if subprof {
        let _ = dev.sync();
    }
    let builder_ms = t_b.elapsed().as_secs_f64() * 1e3;

    // Level 4: INT8 WMMA super-tiles with fused FWHT-32 + Q8_1 epilogue.
    if level >= 4 {
        let x_blocks = batch * (h / 32);
        let act_blocks = n_slots * (d_ff / 32);
        let owned_xq;
        let owned_xs;
        let (xq, xs) = match x_q8 {
            Some((q, s)) if q.len >= x_blocks * 8 && s.len >= x_blocks => (q, s),
            _ => {
                owned_xq = dev.empty_u32((x_blocks * 8).next_multiple_of(4));
                owned_xs = dev.empty_f32(x_blocks);
                (&owned_xq, &owned_xs)
            }
        };
        let owned_aq;
        let owned_as;
        let (aq, as_) = match act_q8 {
            Some((q, s)) if q.len >= act_blocks * 8 && s.len >= act_blocks => (q, s),
            _ => {
                owned_aq = dev.empty_u32((act_blocks * 8).next_multiple_of(4));
                owned_as = dev.empty_f32(act_blocks);
                (&owned_aq, &owned_as)
            }
        };
        let t_s1 = Instant::now();
        if !hiprtc::try_quantize_f32_to_q8_1_w32(dev, x_rot, xq, xs, x_blocks) {
            return false;
        }
        if !hiprtc::try_moe_supertile_stage1_uprog24_i8(
            dev,
            gate_hi,
            gate_lo,
            gate_sc,
            up_hi,
            up_lo,
            up_sc,
            xq,
            xs,
            super_meta,
            super_count,
            aq,
            as_,
            d_ff,
            h,
            k_used,
            d_ff / 32,
            gu_bp_stride,
            gu_sc_stride,
            supertile_stage_grid_tiles(dev, d_ff / 64, max_super),
        ) {
            return false;
        }
        if subprof {
            let _ = dev.sync();
        }
        let stage1_ms = t_s1.elapsed().as_secs_f64() * 1e3;

        let atomic = supertile_atomic_reduce();
        let t_s2 = Instant::now();
        let reduce_ms;
        if atomic {
            crate::kernels::sampling::zero_f32(dev, out, batch * h);
            if !hiprtc::try_moe_supertile_stage2_uprog24_i8(
                dev,
                down_hi,
                down_lo,
                down_sc,
                aq,
                as_,
                super_meta,
                super_count,
                top_w,
                out,
                h,
                d_ff,
                k_used,
                h / 128,
                dn_bp_stride,
                dn_sc_stride,
                supertile_stage_grid_tiles(dev, h / 128, max_super),
                true,
            ) {
                return false;
            }
            if subprof {
                let _ = dev.sync();
            }
            reduce_ms = 0.0;
        } else {
            let owned_slot;
            let slot_out: &GpuBuffer = match slot_scratch {
                Some(s) if s.len >= n_slots * h => s,
                _ => {
                    owned_slot = dev.empty_f32(n_slots * h);
                    &owned_slot
                }
            };
            if !hiprtc::try_moe_supertile_stage2_uprog24_i8(
                dev,
                down_hi,
                down_lo,
                down_sc,
                aq,
                as_,
                super_meta,
                super_count,
                top_w,
                slot_out,
                h,
                d_ff,
                k_used,
                h / 128,
                dn_bp_stride,
                dn_sc_stride,
                supertile_stage_grid_tiles(dev, h / 128, max_super),
                false,
            ) {
                return false;
            }
            if subprof {
                let _ = dev.sync();
            }
            let t_r = Instant::now();
            super::router::launch_moe_reduce_slots_with_shared(
                dev, slot_out, top_w, out, out, batch, h, k_used, false,
            );
            if subprof {
                let _ = dev.sync();
            }
            reduce_ms = t_r.elapsed().as_secs_f64() * 1e3;
        }
        let stage2_ms = t_s2.elapsed().as_secs_f64() * 1e3 - reduce_ms;
        if subprof {
            let sc = dev
                .read_u32(super_count)
                .ok()
                .and_then(|v| v.first().copied())
                .unwrap_or(0);
            let lc = dev
                .read_u32(legacy_count)
                .ok()
                .and_then(|v| v.first().copied())
                .unwrap_or(0);
            let seq = moe_subprofile_next_seq();
            eprintln!(
                "[moe-sub #{seq}] dq4 lvl={level} atomic={atomic} builder={builder_ms:.3} stage1={stage1_ms:.3} stage2={stage2_ms:.3} reduce={reduce_ms:.3} supertiles={sc} tiles16={lc} slots={n_slots}"
            );
        }
        return true;
    }

    let t_s1 = Instant::now();
    if level >= 2 {
        if !hiprtc::try_moe_supertile_stage1_uprog24(
            dev,
            gate_hi,
            gate_lo,
            gate_sc,
            up_hi,
            up_lo,
            up_sc,
            x_rot,
            super_meta,
            super_count,
            act_rot_scratch,
            d_ff,
            h,
            k_used,
            d_ff / 64,
            gu_bp_stride,
            gu_sc_stride,
            max_super,
        ) {
            return false;
        }
    } else {
        super::moe_stage1_uprog24_with_tiles(
            dev,
            gate_hi,
            gate_lo,
            gate_sc,
            up_hi,
            up_lo,
            up_sc,
            x_rot,
            top_idx,
            Some((legacy_meta, legacy_count)),
            true,
            act_rot_scratch,
            batch,
            h,
            d_ff,
            k_used,
            0,
            1.0,
            0.0,
            false,
            true,
        );
    }
    if subprof {
        let _ = dev.sync();
    }
    let stage1_ms = t_s1.elapsed().as_secs_f64() * 1e3;

    let stage2_ms;
    let reduce_ms;
    if level >= 3 {
        let owned_slot;
        let slot_out: &GpuBuffer = match slot_scratch {
            Some(s) if s.len >= n_slots * h => s,
            _ => {
                owned_slot = dev.empty_f32(n_slots * h);
                &owned_slot
            }
        };
        let t_s2 = Instant::now();
        if !hiprtc::try_moe_supertile_stage2_uprog24(
            dev,
            down_hi,
            down_lo,
            down_sc,
            act_rot_scratch,
            super_meta,
            super_count,
            slot_out,
            h,
            d_ff,
            k_used,
            h / 128,
            dn_bp_stride,
            dn_sc_stride,
            max_super,
        ) {
            return false;
        }
        if subprof {
            let _ = dev.sync();
        }
        stage2_ms = t_s2.elapsed().as_secs_f64() * 1e3;
        let t_r = Instant::now();
        super::router::launch_moe_reduce_slots_with_shared(
            dev, slot_out, top_w, out, out, batch, h, k_used, false,
        );
        if subprof {
            let _ = dev.sync();
        }
        reduce_ms = t_r.elapsed().as_secs_f64() * 1e3;
    } else {
        let t_s2 = Instant::now();
        super::moe_stage2_uprog24_with_tiles(
            dev,
            down_hi,
            down_lo,
            down_sc,
            act_rot_scratch,
            top_idx,
            top_w,
            None,
            slot_scratch,
            Some((legacy_meta, legacy_count)),
            true,
            out,
            batch,
            h,
            d_ff,
            k_used,
            false,
        );
        if subprof {
            let _ = dev.sync();
        }
        stage2_ms = t_s2.elapsed().as_secs_f64() * 1e3;
        reduce_ms = 0.0;
    }

    if subprof {
        let sc = dev
            .read_u32(super_count)
            .ok()
            .and_then(|v| v.first().copied())
            .unwrap_or(0);
        let lc = dev
            .read_u32(legacy_count)
            .ok()
            .and_then(|v| v.first().copied())
            .unwrap_or(0);
        let seq = moe_subprofile_next_seq();
        eprintln!(
            "[moe-sub #{seq}] dq4 lvl={level} builder={builder_ms:.3} stage1={stage1_ms:.3} stage2={stage2_ms:.3} reduce={reduce_ms:.3} supertiles={sc} tiles16={lc} slots={n_slots}"
        );
    }
    true
}

/// Qwen4 DQ3 (`UProg24` gate/up + `U3Sliced` down) routed MoE forward with super-tiles.
#[allow(clippy::too_many_arguments)]
#[cfg_attr(
    not(all(feature = "hip", target_os = "linux")),
    allow(unused_variables)
)]
pub fn qwen4_dq3_moe_forward_supertile(
    dev: &Device,
    gate_hi: &GpuBuffer,
    gate_lo: &GpuBuffer,
    gate_sc: &GpuBuffer,
    up_hi: &GpuBuffer,
    up_lo: &GpuBuffer,
    up_sc: &GpuBuffer,
    down_b2: &GpuBuffer,
    down_b1: &GpuBuffer,
    down_sc: &GpuBuffer,
    x_rot: &GpuBuffer,
    top_idx: &GpuBuffer,
    top_w: &GpuBuffer,
    act_rot_scratch: &GpuBuffer,
    slot_scratch: Option<&GpuBuffer>,
    x_q8: Option<(&GpuBuffer, &GpuBuffer)>,
    act_q8: Option<(&GpuBuffer, &GpuBuffer)>,
    super_meta: &GpuBuffer,
    super_count: &GpuBuffer,
    legacy_meta: &GpuBuffer,
    legacy_count: &GpuBuffer,
    out: &GpuBuffer,
    batch: usize,
    h: usize,
    d_ff: usize,
    k_used: usize,
) -> bool {
    #[cfg(all(feature = "hip", target_os = "linux"))]
    {
        dq3_supertile_impl(
            dev,
            gate_hi,
            gate_lo,
            gate_sc,
            up_hi,
            up_lo,
            up_sc,
            down_b2,
            down_b1,
            down_sc,
            x_rot,
            top_idx,
            top_w,
            act_rot_scratch,
            slot_scratch,
            x_q8,
            act_q8,
            super_meta,
            super_count,
            legacy_meta,
            legacy_count,
            out,
            batch,
            h,
            d_ff,
            k_used,
        )
    }
    #[cfg(not(all(feature = "hip", target_os = "linux")))]
    {
        false
    }
}

#[cfg(all(feature = "hip", target_os = "linux"))]
#[allow(clippy::too_many_arguments)]
fn dq3_supertile_impl(
    dev: &Device,
    gate_hi: &GpuBuffer,
    gate_lo: &GpuBuffer,
    gate_sc: &GpuBuffer,
    up_hi: &GpuBuffer,
    up_lo: &GpuBuffer,
    up_sc: &GpuBuffer,
    down_b2: &GpuBuffer,
    down_b1: &GpuBuffer,
    down_sc: &GpuBuffer,
    x_rot: &GpuBuffer,
    top_idx: &GpuBuffer,
    top_w: &GpuBuffer,
    act_rot_scratch: &GpuBuffer,
    slot_scratch: Option<&GpuBuffer>,
    x_q8: Option<(&GpuBuffer, &GpuBuffer)>,
    act_q8: Option<(&GpuBuffer, &GpuBuffer)>,
    super_meta: &GpuBuffer,
    super_count: &GpuBuffer,
    legacy_meta: &GpuBuffer,
    legacy_count: &GpuBuffer,
    out: &GpuBuffer,
    batch: usize,
    h: usize,
    d_ff: usize,
    k_used: usize,
) -> bool {
    use crate::kernels::hiprtc;
    let level = qwen4_supertile_level();
    if level == 0 {
        return false;
    }
    let gu_sc_stride = d_ff.div_ceil(4) * (h / 32);
    let n_experts = gate_sc.len / gu_sc_stride.max(1);
    if !supertile_eligible(dev, batch, h, d_ff, k_used, n_experts) {
        return false;
    }
    let dn_sc_stride = h.div_ceil(4) * (d_ff / 32);
    if dev.plane_size_min < 32
        || !dn_sc_stride.is_multiple_of(4)
        || !act_rot_scratch.len.is_multiple_of(4)
        || !down_b2.len.is_multiple_of(4)
        || !down_b1.len.is_multiple_of(4)
    {
        return false;
    }
    let n_slots = batch * k_used;
    if !meta_buffers_ok(
        batch,
        h,
        n_slots,
        n_experts,
        super_meta,
        super_count,
        legacy_meta,
        legacy_count,
        act_rot_scratch,
        n_slots * d_ff,
        Some(x_rot),
    ) {
        return false;
    }
    let max_super = max_tiles_super(n_slots, n_experts);
    let gu_bp_stride = d_ff.div_ceil(4) * 4 * (h / 32) * 2;
    let subprof = moe_subprofile_enabled();

    let t_b = Instant::now();
    if !hiprtc::try_moe_supertile_build(
        dev,
        top_idx,
        super_meta,
        super_count,
        legacy_meta,
        legacy_count,
        n_slots,
        k_used,
        n_experts,
    ) {
        return false;
    }
    if subprof {
        let _ = dev.sync();
    }
    let builder_ms = t_b.elapsed().as_secs_f64() * 1e3;

    // Level 4: INT8 WMMA super-tiles with fused FWHT-32 + Q8_1 epilogue.
    if level >= 4 {
        let x_blocks = batch * (h / 32);
        let act_blocks = n_slots * (d_ff / 32);
        let owned_xq;
        let owned_xs;
        let (xq, xs) = match x_q8 {
            Some((q, s)) if q.len >= x_blocks * 8 && s.len >= x_blocks => (q, s),
            _ => {
                owned_xq = dev.empty_u32((x_blocks * 8).next_multiple_of(4));
                owned_xs = dev.empty_f32(x_blocks);
                (&owned_xq, &owned_xs)
            }
        };
        let owned_aq;
        let owned_as;
        let (aq, as_) = match act_q8 {
            Some((q, s)) if q.len >= act_blocks * 8 && s.len >= act_blocks => (q, s),
            _ => {
                owned_aq = dev.empty_u32((act_blocks * 8).next_multiple_of(4));
                owned_as = dev.empty_f32(act_blocks);
                (&owned_aq, &owned_as)
            }
        };
        let t_s1 = Instant::now();
        if !hiprtc::try_quantize_f32_to_q8_1_w32(dev, x_rot, xq, xs, x_blocks) {
            return false;
        }
        if !hiprtc::try_moe_supertile_stage1_uprog24_i8(
            dev,
            gate_hi,
            gate_lo,
            gate_sc,
            up_hi,
            up_lo,
            up_sc,
            xq,
            xs,
            super_meta,
            super_count,
            aq,
            as_,
            d_ff,
            h,
            k_used,
            d_ff / 32,
            gu_bp_stride,
            gu_sc_stride,
            supertile_stage_grid_tiles(dev, d_ff / 64, max_super),
        ) {
            return false;
        }
        if subprof {
            let _ = dev.sync();
        }
        let stage1_ms = t_s1.elapsed().as_secs_f64() * 1e3;

        let b1_u32_stride = 4 * dn_sc_stride;
        let b2_u32_stride = 8 * dn_sc_stride;
        let atomic = supertile_atomic_reduce();
        let t_s2 = Instant::now();
        let reduce_ms;
        if atomic {
            crate::kernels::sampling::zero_f32(dev, out, batch * h);
            if !hiprtc::try_moe_supertile_stage2_u3_i8(
                dev,
                down_b2,
                down_b1,
                down_sc,
                aq,
                as_,
                super_meta,
                super_count,
                top_w,
                out,
                h,
                d_ff,
                k_used,
                h / 128,
                b2_u32_stride,
                b1_u32_stride,
                dn_sc_stride,
                supertile_stage_grid_tiles(dev, h / 128, max_super),
                true,
            ) {
                return false;
            }
            if subprof {
                let _ = dev.sync();
            }
            reduce_ms = 0.0;
        } else {
            let owned_slot;
            let slot_out: &GpuBuffer = match slot_scratch {
                Some(s) if s.len >= n_slots * h => s,
                _ => {
                    owned_slot = dev.empty_f32(n_slots * h);
                    &owned_slot
                }
            };
            if !hiprtc::try_moe_supertile_stage2_u3_i8(
                dev,
                down_b2,
                down_b1,
                down_sc,
                aq,
                as_,
                super_meta,
                super_count,
                top_w,
                slot_out,
                h,
                d_ff,
                k_used,
                h / 128,
                b2_u32_stride,
                b1_u32_stride,
                dn_sc_stride,
                supertile_stage_grid_tiles(dev, h / 128, max_super),
                false,
            ) {
                return false;
            }
            if subprof {
                let _ = dev.sync();
            }
            let t_r = Instant::now();
            super::router::launch_moe_reduce_slots_with_shared(
                dev, slot_out, top_w, out, out, batch, h, k_used, false,
            );
            if subprof {
                let _ = dev.sync();
            }
            reduce_ms = t_r.elapsed().as_secs_f64() * 1e3;
        }
        let stage2_ms = t_s2.elapsed().as_secs_f64() * 1e3 - reduce_ms;
        if subprof {
            let sc = dev
                .read_u32(super_count)
                .ok()
                .and_then(|v| v.first().copied())
                .unwrap_or(0);
            let lc = dev
                .read_u32(legacy_count)
                .ok()
                .and_then(|v| v.first().copied())
                .unwrap_or(0);
            let seq = moe_subprofile_next_seq();
            eprintln!(
                "[moe-sub #{seq}] dq3 lvl={level} atomic={atomic} builder={builder_ms:.3} stage1={stage1_ms:.3} stage2={stage2_ms:.3} reduce={reduce_ms:.3} supertiles={sc} tiles16={lc} slots={n_slots}"
            );
        }
        return true;
    }

    let t_s1 = Instant::now();
    if level >= 2 {
        if !hiprtc::try_moe_supertile_stage1_uprog24(
            dev,
            gate_hi,
            gate_lo,
            gate_sc,
            up_hi,
            up_lo,
            up_sc,
            x_rot,
            super_meta,
            super_count,
            act_rot_scratch,
            d_ff,
            h,
            k_used,
            d_ff / 64,
            gu_bp_stride,
            gu_sc_stride,
            max_super,
        ) {
            return false;
        }
    } else {
        super::moe_stage1_uprog24_with_tiles(
            dev,
            gate_hi,
            gate_lo,
            gate_sc,
            up_hi,
            up_lo,
            up_sc,
            x_rot,
            top_idx,
            Some((legacy_meta, legacy_count)),
            true,
            act_rot_scratch,
            batch,
            h,
            d_ff,
            k_used,
            0,
            1.0,
            0.0,
            false,
            true,
        );
    }
    if subprof {
        let _ = dev.sync();
    }
    let stage1_ms = t_s1.elapsed().as_secs_f64() * 1e3;

    let stage2_ms;
    let reduce_ms;
    if level >= 3 {
        let owned_slot;
        let slot_out: &GpuBuffer = match slot_scratch {
            Some(s) if s.len >= n_slots * h => s,
            _ => {
                owned_slot = dev.empty_f32(n_slots * h);
                &owned_slot
            }
        };
        let b1_u32_stride = 4 * dn_sc_stride;
        let b2_u32_stride = 8 * dn_sc_stride;
        let t_s2 = Instant::now();
        if !hiprtc::try_moe_supertile_stage2_u3(
            dev,
            down_b2,
            down_b1,
            down_sc,
            act_rot_scratch,
            super_meta,
            super_count,
            slot_out,
            h,
            d_ff,
            k_used,
            h / 128,
            b2_u32_stride,
            b1_u32_stride,
            dn_sc_stride,
            max_super,
        ) {
            return false;
        }
        if subprof {
            let _ = dev.sync();
        }
        stage2_ms = t_s2.elapsed().as_secs_f64() * 1e3;
        let t_r = Instant::now();
        super::router::launch_moe_reduce_slots_with_shared(
            dev, slot_out, top_w, out, out, batch, h, k_used, false,
        );
        if subprof {
            let _ = dev.sync();
        }
        reduce_ms = t_r.elapsed().as_secs_f64() * 1e3;
    } else {
        let t_s2 = Instant::now();
        let ok = super::moe_stage2_u3_sliced_grouped_wmma(
            dev,
            down_b2,
            down_b1,
            down_sc,
            act_rot_scratch,
            top_idx,
            top_w,
            None,
            slot_scratch,
            Some((legacy_meta, legacy_count)),
            true,
            out,
            batch,
            h,
            d_ff,
            k_used,
        );
        if subprof {
            let _ = dev.sync();
        }
        if !ok {
            return false;
        }
        stage2_ms = t_s2.elapsed().as_secs_f64() * 1e3;
        reduce_ms = 0.0;
    }

    if subprof {
        let sc = dev
            .read_u32(super_count)
            .ok()
            .and_then(|v| v.first().copied())
            .unwrap_or(0);
        let lc = dev
            .read_u32(legacy_count)
            .ok()
            .and_then(|v| v.first().copied())
            .unwrap_or(0);
        let seq = moe_subprofile_next_seq();
        eprintln!(
            "[moe-sub #{seq}] dq3 lvl={level} builder={builder_ms:.3} stage1={stage1_ms:.3} stage2={stage2_ms:.3} reduce={reduce_ms:.3} supertiles={sc} tiles16={lc} slots={n_slots}"
        );
    }
    true
}

/// NemoChonk ungated DQ3 (`U3Sliced` up_proj + `relu_sqr_tanh_clamp`) + DQ4/DQ3 (`UProg24` or
/// `U3Sliced` down_proj) routed MoE forward with HIPRTC M=32 INT8 WMMA super-tiles.
/// When `down_is_u3` is true, `(down_a, down_b, down_sc)` are `(down_b2, down_b1, down_sc)`;
/// otherwise they are `(down_hi, down_lo, down_sc)`.
#[allow(clippy::too_many_arguments)]
#[cfg_attr(
    not(all(feature = "hip", target_os = "linux")),
    allow(unused_variables)
)]
pub fn nemochonk_dq3_dq4_moe_forward_supertile(
    dev: &Device,
    up_b2: &GpuBuffer,
    up_b1: &GpuBuffer,
    up_sc: &GpuBuffer,
    down_a: &GpuBuffer,
    down_b: &GpuBuffer,
    down_sc: &GpuBuffer,
    down_is_u3: bool,
    x_rot: &GpuBuffer,
    top_idx: &GpuBuffer,
    top_w: &GpuBuffer,
    slot_scratch: Option<&GpuBuffer>,
    x_q8: Option<(&GpuBuffer, &GpuBuffer)>,
    act_q8: Option<(&GpuBuffer, &GpuBuffer)>,
    super_meta: &GpuBuffer,
    super_count: &GpuBuffer,
    legacy_meta: &GpuBuffer,
    legacy_count: &GpuBuffer,
    out: &GpuBuffer,
    batch: usize,
    h: usize,
    d_ff: usize,
    k_used: usize,
    limit: f32,
) -> bool {
    #[cfg(all(feature = "hip", target_os = "linux"))]
    {
        nemochonk_dq3_dq4_supertile_impl(
            dev,
            up_b2,
            up_b1,
            up_sc,
            down_a,
            down_b,
            down_sc,
            down_is_u3,
            x_rot,
            top_idx,
            top_w,
            slot_scratch,
            x_q8,
            act_q8,
            super_meta,
            super_count,
            legacy_meta,
            legacy_count,
            out,
            batch,
            h,
            d_ff,
            k_used,
            limit,
        )
    }
    #[cfg(not(all(feature = "hip", target_os = "linux")))]
    {
        false
    }
}

#[cfg(all(feature = "hip", target_os = "linux"))]
#[allow(clippy::too_many_arguments)]
fn nemochonk_dq3_dq4_supertile_impl(
    dev: &Device,
    up_b2: &GpuBuffer,
    up_b1: &GpuBuffer,
    up_sc: &GpuBuffer,
    down_a: &GpuBuffer,
    down_b: &GpuBuffer,
    down_sc: &GpuBuffer,
    down_is_u3: bool,
    x_rot: &GpuBuffer,
    top_idx: &GpuBuffer,
    top_w: &GpuBuffer,
    slot_scratch: Option<&GpuBuffer>,
    x_q8: Option<(&GpuBuffer, &GpuBuffer)>,
    act_q8: Option<(&GpuBuffer, &GpuBuffer)>,
    super_meta: &GpuBuffer,
    super_count: &GpuBuffer,
    legacy_meta: &GpuBuffer,
    legacy_count: &GpuBuffer,
    out: &GpuBuffer,
    batch: usize,
    h: usize,
    d_ff: usize,
    k_used: usize,
    limit: f32,
) -> bool {
    use crate::kernels::hiprtc;
    if qwen4_supertile_level() == 0
        || dev.recipe_rq_wmma_policy() == crate::core::RqWmmaPolicy::Fp16Only
        || std::env::var_os("DUBU_DEV_NO_I8_RQ_WMMA").is_some()
    {
        return false;
    }
    let up_sc_stride = d_ff.div_ceil(4) * (h / 32);
    let n_experts = up_sc.len / up_sc_stride.max(1);
    let dn_sc_stride = h.div_ceil(4) * (d_ff / 32);
    if !supertile_eligible(dev, batch, h, d_ff, k_used, n_experts)
        || !up_sc_stride.is_multiple_of(2)
        || !up_b2.len.is_multiple_of(4)
        || !up_b1.len.is_multiple_of(4)
        || (down_is_u3
            && (!dn_sc_stride.is_multiple_of(2)
                || !down_a.len.is_multiple_of(4)
                || !down_b.len.is_multiple_of(4)))
    {
        return false;
    }
    let n_slots = batch * k_used;
    let max_super = max_tiles_super(n_slots, n_experts);
    let max_legacy = max_tiles_legacy(n_slots, n_experts);
    if super_meta.len < max_super * SUPER_META_STRIDE
        || super_count.len < 1
        || legacy_meta.len < max_legacy * LEGACY_META_STRIDE
        || legacy_count.len < 1
        || x_rot.len < batch * h
    {
        return false;
    }
    let up_b1_stride = 4 * up_sc_stride;
    let up_b2_stride = 8 * up_sc_stride;
    let dn_bp_stride = h.div_ceil(4) * 4 * (d_ff / 32) * 2;
    let dn_b1_stride = 4 * dn_sc_stride;
    let dn_b2_stride = 8 * dn_sc_stride;

    if !hiprtc::try_moe_supertile_build(
        dev,
        top_idx,
        super_meta,
        super_count,
        legacy_meta,
        legacy_count,
        n_slots,
        k_used,
        n_experts,
    ) {
        return false;
    }

    let x_blocks = batch * (h / 32);
    let act_blocks = n_slots * (d_ff / 32);
    let owned_xq;
    let owned_xs;
    let (xq, xs) = match x_q8 {
        Some((q, s)) if q.len >= x_blocks * 8 && s.len >= x_blocks => (q, s),
        _ => {
            owned_xq = dev.empty_u32((x_blocks * 8).next_multiple_of(4));
            owned_xs = dev.empty_f32(x_blocks);
            (&owned_xq, &owned_xs)
        }
    };
    let owned_aq;
    let owned_as;
    let (aq, as_) = match act_q8 {
        Some((q, s)) if q.len >= act_blocks * 8 && s.len >= act_blocks => (q, s),
        _ => {
            owned_aq = dev.empty_u32((act_blocks * 8).next_multiple_of(4));
            owned_as = dev.empty_f32(act_blocks);
            (&owned_aq, &owned_as)
        }
    };

    if !hiprtc::try_quantize_f32_to_q8_1_w32(dev, x_rot, xq, xs, x_blocks) {
        return false;
    }
    if !hiprtc::try_moe_supertile_stage1_u3_ungated_i8(
        dev,
        up_b2,
        up_b1,
        up_sc,
        xq,
        xs,
        super_meta,
        super_count,
        aq,
        as_,
        d_ff,
        h,
        k_used,
        d_ff / 128,
        up_b2_stride,
        up_b1_stride,
        up_sc_stride,
        supertile_stage_grid_tiles(dev, d_ff / 128, max_super),
        limit,
    ) {
        return false;
    }

    let atomic = supertile_atomic_reduce();
    let launch_stage2 = |dst: &GpuBuffer, use_atomic: bool| -> bool {
        if down_is_u3 {
            hiprtc::try_moe_supertile_stage2_u3_i8(
                dev,
                down_a,
                down_b,
                down_sc,
                aq,
                as_,
                super_meta,
                super_count,
                top_w,
                dst,
                h,
                d_ff,
                k_used,
                h / 128,
                dn_b2_stride,
                dn_b1_stride,
                dn_sc_stride,
                supertile_stage_grid_tiles(dev, h / 128, max_super),
                use_atomic,
            )
        } else {
            hiprtc::try_moe_supertile_stage2_uprog24_i8(
                dev,
                down_a,
                down_b,
                down_sc,
                aq,
                as_,
                super_meta,
                super_count,
                top_w,
                dst,
                h,
                d_ff,
                k_used,
                h / 128,
                dn_bp_stride,
                dn_sc_stride,
                supertile_stage_grid_tiles(dev, h / 128, max_super),
                use_atomic,
            )
        }
    };
    if atomic {
        crate::kernels::sampling::zero_f32(dev, out, batch * h);
        launch_stage2(out, true)
    } else {
        let owned_slot;
        let slot_out: &GpuBuffer = match slot_scratch {
            Some(s) if s.len >= n_slots * h => s,
            _ => {
                owned_slot = dev.empty_f32(n_slots * h);
                &owned_slot
            }
        };
        if !launch_stage2(slot_out, false) {
            return false;
        }
        super::router::launch_moe_reduce_slots_with_shared(
            dev, slot_out, top_w, out, out, batch, h, k_used, false,
        );
        true
    }
}

#[cfg(test)]
mod supertile_streamk_tests {
    use super::*;

    #[test]
    fn descriptor_layout_matches_gpu_super_meta() {
        assert_eq!(SUPERTILE_DESCRIPTOR_WORDS, 68);
        assert_eq!(SUPERTILE_DESCRIPTOR_HEADER_WORDS, 2);
        assert_eq!(SUPERTILE_DESCRIPTOR_SLOTS, 32);
        assert_eq!(supertile_descriptor_offset(0), 0);
        assert_eq!(supertile_descriptor_offset(3), 204);
        assert_eq!(supertile_descriptor_row_word(0), 2);
        assert_eq!(supertile_descriptor_row_word(31), 64);

        let rows: Vec<(u32, u32)> = (0..32).map(|r| (r + 100, r % 8)).collect();
        let encoded = encode_supertile_descriptor(7, &rows);
        assert_eq!(encoded.len(), SUPERTILE_DESCRIPTOR_WORDS);
        assert_eq!(encoded[0], 7);
        assert_eq!(encoded[1], 32);
        assert_eq!(encoded[2], 100);
        assert_eq!(encoded[3], 0);
        assert_eq!(encoded[64], 131);
        assert_eq!(encoded[65], 7);
        assert_eq!(encoded[66], 0);
        assert_eq!(encoded[67], 0);

        let mut meta = vec![0u32; SUPERTILE_DESCRIPTOR_WORDS * 2 + 4];
        meta[..SUPERTILE_DESCRIPTOR_WORDS].copy_from_slice(&encoded);
        let decoded = decode_supertile_descriptor(&meta, 0).unwrap();
        assert_eq!(decoded.expert, 7);
        assert_eq!(decoded.count, 32);
        assert_eq!(decoded.rows, rows);
        assert!(decode_supertile_descriptor(&meta, 1).is_none());
        assert!(decode_supertile_descriptor(&meta, 2).is_none());
    }

    #[test]
    fn streamk_tile_range_partition_is_balanced_and_disjoint() {
        for &(total, workers) in &[(0usize, 4usize), (1, 4), (7, 3), (100, 8), (4096, 128)] {
            let mut covered = vec![false; total];
            let mut counts = Vec::with_capacity(workers);
            for w in 0..workers {
                let range = streamk_partition(total, workers, w);
                counts.push(range.count);
                for t in range.start..range.end() {
                    assert!(t < total);
                    assert!(!covered[t], "task {t} assigned twice");
                    covered[t] = true;
                }
            }
            assert!(covered.into_iter().all(|v| v));
            let min = *counts.iter().min().unwrap();
            let max = *counts.iter().max().unwrap();
            assert!(max - min <= 1, "imbalanced {min}..{max}");
        }
        // Extra workers receive empty ranges.
        assert!(streamk_partition(5, 8, 7).is_empty());
        assert!(streamk_partition(5, 0, 0).is_empty());
        assert!(streamk_partition(5, 8, 8).is_empty());

        // Stream-K task decode is a bijection over the descriptor tile grid.
        let (tiles, nbs) = (9usize, 8usize);
        for &nf in &N_FIRST_CHOICES {
            let mut seen = vec![false; tiles * nbs];
            for task in 0..tiles * nbs {
                let (tile, nb) = streamk_task_coord(task, tiles, nbs, nf).unwrap();
                assert!(tile < tiles && nb < nbs);
                let idx = tile * nbs + nb;
                assert!(!seen[idx], "duplicate coord at task {task} nf={nf}");
                seen[idx] = true;
            }
            assert!(seen.into_iter().all(|v| v));
        }
    }

    #[test]
    fn n_first_selector_clamps_and_swizzle_is_bijective() {
        assert_eq!(parse_n_first_selector("1"), Some(1));
        assert_eq!(parse_n_first_selector(" 16 "), Some(16));
        assert_eq!(parse_n_first_selector("3"), None);
        assert_eq!(parse_n_first_selector("32"), None);
        assert_eq!(parse_n_first_selector("nope"), None);

        assert_eq!(clamp_n_first(0, 8), 1);
        assert_eq!(clamp_n_first(3, 8), 2);
        assert_eq!(clamp_n_first(32, 8), 8);
        assert_eq!(clamp_n_first(16, 12), 4);
        assert_eq!(clamp_n_first(16, 24), 8);
        assert_eq!(clamp_n_first(16, 0), 1);
        for &nf in &N_FIRST_CHOICES {
            assert_eq!(decode_n_first_code(n_first_choice_index(nf)), nf);
        }
        let grid = encode_streamk_grid_tiles(120, 8, 16);
        assert_eq!(grid % 8, n_first_choice_index(16));
        assert_eq!(decode_streamk_n_first(grid), 16);
        assert_eq!(decode_streamk_n_first(384), decode_n_first_code(0));

        for &(tiles, nbs) in &[(1usize, 8usize), (5, 8), (11, 16), (7, 24)] {
            for &requested in &[0usize, 1, 2, 3, 4, 8, 16, 32, 100] {
                let mut seen = vec![false; tiles * nbs];
                for linear in 0..tiles * nbs {
                    let (tile, nb) =
                        mall_swizzle_tile_coord(linear, tiles, nbs, requested).unwrap();
                    assert!(tile < tiles && nb < nbs);
                    let idx = tile * nbs + nb;
                    assert!(!seen[idx], "swizzle duplicate linear={linear}");
                    seen[idx] = true;
                }
                assert!(seen.into_iter().all(|v| v));
            }
            assert!(mall_swizzle_tile_coord(tiles * nbs, tiles, nbs, 8).is_none());
        }
    }

    #[test]
    fn dual_regime_dispatch_selects_flat_streamk_or_lds() {
        for m in [0usize, 1, 4, 8, 12, 16] {
            match select_supertile_regime(m) {
                SupertileRegime::Flat16x64StreamK { split_k } => {
                    assert!((2..=4).contains(&split_k), "m={m} split_k={split_k}");
                }
                other => panic!("m={m} unexpectedly selected {other:?}"),
            }
        }
        for m in [17usize, 31, 32, 64, 128, 512] {
            assert_eq!(select_supertile_regime(m), SupertileRegime::Lds64x128);
        }
        assert_eq!(flat_streamk_split_k(1), 4);
        assert_eq!(flat_streamk_split_k(16), 2);
    }

    #[test]
    fn non_multiple_end_k_prefetch_guards_are_symmetric() {
        // end_k=192 is not a multiple of BK*BK_STEP=128: only the first macro
        // prefetch [128,192) is safe; the next one would read past end_k.
        assert!(macro_prefetch_in_bounds(0, 192, MOE_BK, MOE_BK_STEP));
        assert!(!macro_prefetch_in_bounds(64, 192, MOE_BK, MOE_BK_STEP));
        assert_eq!(
            symmetric_prefetch_guards(0, 192, MOE_BK, MOE_BK_STEP),
            (true, true)
        );
        assert_eq!(
            symmetric_prefetch_guards(64, 192, MOE_BK, MOE_BK_STEP),
            (false, false)
        );

        // end_k=160 has a 32-token tail: a full 64-wide prefetch from 128 would
        // exceed end_k, so both A and B operands must skip it.
        assert!(!macro_prefetch_in_bounds(0, 160, MOE_BK, MOE_BK_STEP));
        assert!(!prefetch_block_in_bounds(128, 160, MOE_BK));
        assert!(prefetch_block_in_bounds(96, 160, MOE_BK));

        // Exact multiple stays safe up to the final block.
        assert!(macro_prefetch_in_bounds(0, 256, MOE_BK, MOE_BK_STEP));
        assert!(!macro_prefetch_in_bounds(128, 256, MOE_BK, MOE_BK_STEP));
        assert!(prefetch_block_in_bounds(192, 256, MOE_BK));
        assert!(!prefetch_block_in_bounds(256, 256, MOE_BK));

        // Guard math must never permit reading past end_k even with saturating near usize::MAX.
        let huge = usize::MAX;
        assert!(!macro_prefetch_in_bounds(huge, huge, MOE_BK, MOE_BK_STEP));
    }
}
