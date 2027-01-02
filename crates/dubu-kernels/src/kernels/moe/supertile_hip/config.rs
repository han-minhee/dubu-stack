//! Environment flags, eligibility checks, and Stream-K routing for MoE super-tiles.

#[cfg(all(feature = "hip", target_os = "linux"))]
use crate::kernels::backend::{Device, GpuBuffer};
use std::sync::OnceLock;
use std::sync::atomic::{AtomicU64, Ordering};

use super::descriptor::*;

/// Opt-in Stream-K regime selection for a super-tile stage pair.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
#[allow(dead_code)]
pub struct SupertileStreamkRoute {
    /// Use the flat 16x64 Stream-K stage1 kernel (small-M regime).
    pub stage1_flat: bool,
    /// Use the 64x128 LDS Stream-K stage2 kernel (large-M regime).
    pub stage2_lds: bool,
}

/// Pure host routing for level-4 Stream-K opt-in.
///
/// NemoChonk has a single ungated U3 stage1 (no flat Stream-K kernel), so
/// `has_stage1_gate_up` is false and it only uses Stream-K on UProg24 stage2.
/// Qwen4 provides UProg24 gate/up stage1 and supports both regimes.
#[allow(dead_code)]
pub fn select_supertile_streamk_route(
    level: u8,
    streamk: bool,
    batch: usize,
    has_stage1_gate_up: bool,
    has_stage2_uprog24_down: bool,
) -> SupertileStreamkRoute {
    if level < 4 || !streamk {
        return SupertileStreamkRoute::default();
    }
    match select_supertile_regime(batch) {
        SupertileRegime::Flat16x64StreamK { .. } => SupertileStreamkRoute {
            stage1_flat: has_stage1_gate_up,
            stage2_lds: false,
        },
        SupertileRegime::Lds64x128 => SupertileStreamkRoute {
            stage1_flat: false,
            stage2_lds: has_stage2_uprog24_down,
        },
    }
}

/// Pure shape eligibility shared by device-gated super-tile dispatch and tests.
#[allow(dead_code)]
pub fn supertile_shape_eligible(
    batch: usize,
    h: usize,
    d_ff: usize,
    k_used: usize,
    n_experts: usize,
    min_batch: usize,
) -> bool {
    batch >= min_batch
        && k_used > 0
        && (1..=512).contains(&n_experts)
        && h.is_multiple_of(128)
        && d_ff.is_multiple_of(128)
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
pub fn qwen4_supertile_min_batch() -> usize {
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
pub(super) fn supertile_atomic_reduce() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| {
        std::env::var("DUBU_QWEN4_MOE_SUPERTILE_ATOMIC")
            .ok()
            .is_some_and(|s| s.trim() == "1")
    })
}

/// Environment override enabling the dual-regime Stream-K / LDS super-tile dispatch.
#[allow(dead_code)]
pub const MOE_STREAMK_ENV: &str = "DUBU_MOE_STREAMK";

/// Parse a `DUBU_MOE_STREAMK` selector flag (`1`/`true`/`on`/`yes`/`dual`).
#[allow(dead_code)]
pub fn parse_streamk_flag(raw: &str) -> bool {
    matches!(
        raw.trim().to_ascii_lowercase().as_str(),
        "1" | "true" | "on" | "yes" | "dual"
    )
}

/// Cached `DUBU_MOE_STREAMK` flag. Off by default so legacy level-4 paths stay intact.
#[allow(dead_code)]
pub fn moe_streamk_enabled() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| {
        std::env::var(MOE_STREAMK_ENV)
            .ok()
            .is_some_and(|s| parse_streamk_flag(&s))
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
pub(super) fn supertile_eligible(
    dev: &Device,
    batch: usize,
    h: usize,
    d_ff: usize,
    k_used: usize,
    n_experts: usize,
) -> bool {
    dev.supports_cmma_f16_f32
        && dev.profile.plane_dim == 32
        && supertile_shape_eligible(
            batch,
            h,
            d_ff,
            k_used,
            n_experts,
            qwen4_supertile_min_batch(),
        )
}

#[cfg(all(feature = "hip", target_os = "linux"))]
pub(super) fn max_tiles_super(n_slots: usize, n_experts: usize) -> usize {
    (n_experts + n_slots / 32).min(n_slots).max(1)
}

#[cfg(all(feature = "hip", target_os = "linux"))]
pub(super) fn max_tiles_legacy(n_slots: usize, n_experts: usize) -> usize {
    let ne = n_experts.min(512);
    (n_slots / 16 + ne).min(n_slots).max(1)
}

/// Grid tiles for a stage with `nb_blocks` N tiles: keeps the legacy
/// `max_super` upper bound coverage while encoding the validated `n_first`
/// selector in the low 3 bits (see `decode_streamk_n_first`).
#[cfg(all(feature = "hip", target_os = "linux"))]
pub(super) fn supertile_stage_grid_tiles(
    _dev: &Device,
    nb_blocks: usize,
    max_super: usize,
) -> usize {
    let target_ctas = max_super.max(1).saturating_mul(nb_blocks.max(1));
    encode_streamk_grid_tiles(target_ctas, nb_blocks, n_first_selector())
}

#[cfg(all(feature = "hip", target_os = "linux"))]
#[allow(clippy::too_many_arguments)]
pub(super) fn meta_buffers_ok(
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
