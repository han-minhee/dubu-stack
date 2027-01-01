//! Q4_K SoA prefill GEMM paths for Qualcomm Adreno (`DUBU_Q4K_PREFILL_DP4A`).
//!
//! `Dp4a` (default on non-Gemma4, or explicit `=1`) uses `Q4_K` weights (nibble-packed SoA) x `Q8_1`
//! activations with integer `dp4a` (`dot4I8Packed` -> `OpSDot`) tiles, one 64-K Q4_K
//! chunk per barrier step. `F32Exact` (`=2`) is the exact-parity f32 fallback
//! (`gemm_64x64_q4k_f32_nib_kernel`).
//!
//! Default (env unset/empty) is `Dp4a` on non-Gemma4 models (Qwen3 verified exact
//! vs CPU Q8_1 ref at `0.000000` `ks=1` / `<= 9.5e-6` `ks=2`, `b=128` mean KLD
//! `0.00071` nats, 8/8 greedy prompts exact) and `Off` on Gemma4 (`b=128` chunk KLD
//! `0.0085-0.1562` nats on `code`/`reasoning`). `=0` disables, `=1` forces `Dp4a`,
//! `=2` selects the exact f32 fallback. Diagnostic layer/projection filters live in
//! `DUBU_Q4K_PREFILL_DP4A_{LAYERS,EXACT_LAYERS,PROJ,EXACT_PROJ}`.
//!
//! The device predicate is `Adreno && plane_dim == 64 && wgpu* && !wasm` and is scoped
//! to Q4_K SoA only.

mod exact;
mod kernels;
mod policy;
#[cfg(test)]
mod tests;

use kernels::{
    compute_q4k_activation_row_rms_kernel, gemm_q4k_q8_1_dp4a_32x64_kernel,
    gemm_q4k_q8_1_dp4a_64x32_kernel, gemm_q4k_q8_1_dp4a_64x64_kernel,
    gemm_q4k_q8_1_dp4a_128x64_kernel, gemm_q4k_q8_1_dp4a_adaptive_64x64_kernel,
    q4k_dp4a_outlier_sideband_kernel, quantize_f32_to_q8_1_adaptive_kernel,
};
pub use policy::{
    Q4kPrefillDp4aMode, Q4kPrefillModel, Q4kPrefillModelGuard, Q4kPrefillProj, Q4kPrefillSite,
    q4k_prefill_dp4a_adaptive_enabled, q4k_prefill_dp4a_mode, q4k_prefill_dp4a_mode_for,
    q4k_prefill_dp4a_site_allowed,
};

use crate::kernels::backend::{Device, GpuBuffer};
use crate::kernels::gemm::{CubeCount, CubeDim, pick_gemm_ksplit, reduce_gemm_ksplit};
use crate::kernels::q4k_scales::q4k_soa_is_compact;
use std::sync::OnceLock;

/// Shape/buffer gate for the Q4_K SoA DP4A prefill GEMM (`cols % 256 == 0`, `batch >= 8`,
/// vec4-aligned `qs`/`x_q8_qs`, and sized Q8_1 scratch).
#[allow(clippy::too_many_arguments)]
pub(crate) fn q4k_prefill_dp4a_shape_ok(
    batch: usize,
    rows: usize,
    cols: usize,
    qs_len: usize,
    scales_len: usize,
    x_len: usize,
    x_qs_len: usize,
    x_scales_len: usize,
    x_sums_len: usize,
) -> bool {
    if batch < 8 || rows == 0 || cols < 256 || !cols.is_multiple_of(256) {
        return false;
    }
    let total = batch * cols;
    let blocks = total / 32;
    x_len >= total
        && x_len.is_multiple_of(4)
        && qs_len >= rows * (cols / 8)
        && qs_len.is_multiple_of(4)
        && scales_len >= rows * (cols / 256) * 5
        && x_qs_len >= total / 4
        && x_qs_len.is_multiple_of(4)
        && x_scales_len >= blocks
        && x_sums_len >= blocks
}

/// Whether the Q4_K SoA DP4A prefill dispatch applies to a matrix of kind `is_q4k_soa` with
/// an already-successful device predicate and shape check.
pub(crate) fn q4k_prefill_dp4a_dispatch_enabled(
    device_supported: bool,
    mode: Q4kPrefillDp4aMode,
    is_q4k_soa: bool,
    shape_ok: bool,
) -> bool {
    device_supported && mode == Q4kPrefillDp4aMode::Dp4a && is_q4k_soa && shape_ok
}

/// Whether a `WeightMatrix::Q4KSoA` prefill call can try the DP4A path right now.
#[allow(clippy::too_many_arguments)]
pub(crate) fn q4k_prefill_dp4a_ready(
    dev: &Device,
    batch: usize,
    rows: usize,
    cols: usize,
    qs_len: usize,
    scales_len: usize,
    x_len: usize,
    x_qs_len: usize,
    x_scales_len: usize,
    x_sums_len: usize,
    site: Q4kPrefillSite,
) -> bool {
    q4k_prefill_dp4a_dispatch_enabled(
        dev.supports_q4k_soa_dp4a(),
        q4k_prefill_dp4a_mode_for(dev, site.effective_model()),
        true,
        q4k_prefill_dp4a_shape_ok(
            batch,
            rows,
            cols,
            qs_len,
            scales_len,
            x_len,
            x_qs_len,
            x_scales_len,
            x_sums_len,
        ),
    )
}

/// Tile shape for the Q4_K SoA DP4A prefill GEMM.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum Q4kPrefillTile {
    T64x64,
    T64x32,
    T32x64,
    T128x64,
}

impl Q4kPrefillTile {
    /// `(rows_tile, tokens_tile)`.
    pub(crate) const fn dims(self) -> (usize, usize) {
        match self {
            Self::T64x64 => (64, 64),
            Self::T64x32 => (64, 32),
            Self::T32x64 => (32, 64),
            Self::T128x64 => (128, 64),
        }
    }

    pub(crate) const fn cube_dim(self) -> u32 {
        match self {
            Self::T128x64 => 256,
            _ => 128,
        }
    }

    /// Shared memory bytes per 64-K chunk:
    /// `rows_tile * (16 + 4) * 4` (`sh_wlo` + `sh_whi` + `sh_wdm`) + `tokens_tile * (16 + 4) * 4`.
    pub(crate) const fn shared_bytes(self) -> usize {
        let (rows_tile, tokens_tile) = self.dims();
        rows_tile * (16 + 4) * 4 + tokens_tile * (16 + 4) * 4
    }
}

pub(crate) fn parse_q4k_prefill_tile(raw: Option<&str>) -> Option<Q4kPrefillTile> {
    match raw.map(str::trim) {
        Some("64x64") => Some(Q4kPrefillTile::T64x64),
        Some("64x32") => Some(Q4kPrefillTile::T64x32),
        Some("32x64") => Some(Q4kPrefillTile::T32x64),
        Some("128x64") => Some(Q4kPrefillTile::T128x64),
        _ => None,
    }
}

fn q4k_prefill_tile_env() -> Option<Q4kPrefillTile> {
    static TILE: OnceLock<Option<Q4kPrefillTile>> = OnceLock::new();
    *TILE.get_or_init(|| {
        std::env::var("DUBU_DEV_Q4K_PREFILL_TILE")
            .ok()
            .as_deref()
            .and_then(|raw| parse_q4k_prefill_tile(Some(raw)))
    })
}

/// Pick the DP4A tile variant: defaults to `64x64` for all `batch >= 8` (beats `128x64`
/// on X2-90 `pp128` by `+4.9%` on Qwen3, `+5.8%` on Gemma4, `+21.4%` at `B=64`, and keeps
/// one compiled pipeline across `warmup_len=16` and `pp64`/`pp128` chunks to avoid a
/// ~770 ms cold-JIT stall). `64x32`, `32x64`, and `128x64` stay available via
/// `DUBU_DEV_Q4K_PREFILL_TILE`.
pub(crate) fn select_q4k_prefill_tile(
    _batch: usize,
    _rows: usize,
    override_tile: Option<Q4kPrefillTile>,
) -> Q4kPrefillTile {
    override_tile.unwrap_or(Q4kPrefillTile::T64x64)
}

/// Grid + split-K geometry for a tile variant.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct Q4kPrefillGrid {
    pub n_tiles: usize,
    pub m_tiles: usize,
    pub k_units: usize,
}

pub(crate) fn q4k_prefill_grid(
    batch: usize,
    rows: usize,
    cols: usize,
    tile: Q4kPrefillTile,
) -> Q4kPrefillGrid {
    let (rows_tile, tokens_tile) = tile.dims();
    Q4kPrefillGrid {
        n_tiles: rows.div_ceil(rows_tile),
        m_tiles: batch.div_ceil(tokens_tile),
        k_units: cols / 64,
    }
}

/// Launch the Q4_K SoA x Q8_1 `dp4a` prefill GEMM when the device/shape gate holds.
/// Consumes pre-quantized `(x_q8_qs, x_q8_scales, x_q8_sums)` (see `moe::quantize_f32_to_q8_1_sums`).
/// Returns `false` if the dispatch predicate does not hold (caller falls back).
#[allow(clippy::too_many_arguments)]
pub(crate) fn gemm_q4k_soa_dp4a(
    dev: &Device,
    qs: &GpuBuffer,
    scales_mins: &GpuBuffer,
    x_q8_qs: &GpuBuffer,
    x_q8_scales: &GpuBuffer,
    x_q8_sums: &GpuBuffer,
    out: &GpuBuffer,
    partial_scratch: Option<&GpuBuffer>,
    batch: usize,
    rows: usize,
    cols: usize,
) -> bool {
    if !q4k_prefill_dp4a_ready(
        dev,
        batch,
        rows,
        cols,
        qs.len,
        scales_mins.len,
        batch * cols,
        x_q8_qs.len,
        x_q8_scales.len,
        x_q8_sums.len,
        Q4kPrefillSite::unspecified(),
    ) {
        return false;
    }
    let compact = q4k_soa_is_compact(scales_mins.len, rows, cols);
    let tile = select_q4k_prefill_tile(batch, rows, q4k_prefill_tile_env());
    debug_assert!(tile.shared_bytes() <= 16 * 1024);
    let grid = q4k_prefill_grid(batch, rows, cols, tile);
    let k_split = pick_gemm_ksplit(
        partial_scratch,
        grid.m_tiles,
        grid.n_tiles,
        grid.k_units,
        batch,
        rows,
        cols,
    );
    let target = if k_split > 1 {
        match partial_scratch {
            Some(ps) => ps,
            None => return false,
        }
    } else {
        out
    };
    let count = CubeCount::Static(grid.n_tiles as u32, grid.m_tiles as u32, k_split);
    let dim = CubeDim::new_1d(tile.cube_dim());
    unsafe {
        match tile {
            Q4kPrefillTile::T64x64 => gemm_q4k_q8_1_dp4a_64x64_kernel::launch_unchecked(
                &dev.client,
                count,
                dim,
                qs.as_vec4_arg(),
                scales_mins.as_arg(),
                x_q8_qs.as_vec4_arg(),
                x_q8_scales.as_arg(),
                x_q8_sums.as_arg(),
                target.as_arg(),
                batch as u32,
                rows as u32,
                cols as u32,
                k_split,
                compact,
            ),
            Q4kPrefillTile::T64x32 => gemm_q4k_q8_1_dp4a_64x32_kernel::launch_unchecked(
                &dev.client,
                count,
                dim,
                qs.as_vec4_arg(),
                scales_mins.as_arg(),
                x_q8_qs.as_vec4_arg(),
                x_q8_scales.as_arg(),
                x_q8_sums.as_arg(),
                target.as_arg(),
                batch as u32,
                rows as u32,
                cols as u32,
                k_split,
                compact,
            ),
            Q4kPrefillTile::T32x64 => gemm_q4k_q8_1_dp4a_32x64_kernel::launch_unchecked(
                &dev.client,
                count,
                dim,
                qs.as_vec4_arg(),
                scales_mins.as_arg(),
                x_q8_qs.as_vec4_arg(),
                x_q8_scales.as_arg(),
                x_q8_sums.as_arg(),
                target.as_arg(),
                batch as u32,
                rows as u32,
                cols as u32,
                k_split,
                compact,
            ),
            Q4kPrefillTile::T128x64 => gemm_q4k_q8_1_dp4a_128x64_kernel::launch_unchecked(
                &dev.client,
                count,
                dim,
                qs.as_vec4_arg(),
                scales_mins.as_arg(),
                x_q8_qs.as_vec4_arg(),
                x_q8_scales.as_arg(),
                x_q8_sums.as_arg(),
                target.as_arg(),
                batch as u32,
                rows as u32,
                cols as u32,
                k_split,
                compact,
            ),
        }
    }
    dev.record_launch();
    if k_split > 1 {
        reduce_gemm_ksplit(dev, target, out, batch, rows, k_split);
    }
    true
}

/// Outlier crest-factor threshold squared (`amax^2 > ratio_sq * mean_sq`) for the adaptive
/// dual-level (`Q8_hi + Q8_lo`) DP4A prefill kernel. Default `6.25` (`amax > 2.5 * rms`),
/// overrideable via `DUBU_Q4K_DP4A_OUTLIER_RATIO` (`0` forces 15-bit on every block).
fn q4k_dp4a_outlier_ratio_sq() -> f32 {
    static RATIO_SQ: OnceLock<f32> = OnceLock::new();
    *RATIO_SQ.get_or_init(|| {
        std::env::var("DUBU_Q4K_DP4A_OUTLIER_RATIO")
            .ok()
            .and_then(|raw| raw.trim().parse::<f32>().ok())
            .filter(|v| v.is_finite() && *v >= 0.0)
            .map(|r| r * r)
            .unwrap_or(6.25f32)
    })
}

/// Launch the pre-quantized adaptive dual-level (`Q8_hi + sparse Q8_lo`) Q4_K SoA DP4A prefill
/// GEMM (`11.0 KiB` shared, `CubeDim = 128`). Quantizes `x` once per projection (not per row tile)
/// and applies sparse L2/AHPM `Q8_lo` residuals ONLY on outlier tokens (`xs_lo > 0.0`).
#[allow(clippy::too_many_arguments)]
pub(crate) fn try_gemm_q4k_soa_dp4a_adaptive_f32(
    dev: &Device,
    qs: &GpuBuffer,
    scales_mins: &GpuBuffer,
    x: &GpuBuffer,
    out: &GpuBuffer,
    batch: usize,
    rows: usize,
    cols: usize,
) -> bool {
    if !q4k_prefill_dp4a_adaptive_enabled(dev)
        || batch < 8
        || rows == 0
        || cols < 256
        || !cols.is_multiple_of(256)
        || !qs.len.is_multiple_of(4)
        || !x.len.is_multiple_of(4)
        || dev.profile.max_shared_mem_bytes < 16 * 1024
        || dev.max_units_per_cube < 128
    {
        return false;
    }
    let total = batch * cols;
    let total_blocks = total / 32;
    let q_u32_len = (total / 4).next_multiple_of(4);
    let x_qs_hi = dev.empty_u32(q_u32_len);
    let x_sc_hi = dev.empty_f32(total_blocks);
    let x_sums_hi = dev.empty_u32(total_blocks);
    let x_qs_lo = dev.empty_u32(q_u32_len);
    let x_sc_lo = dev.empty_f32(total_blocks);
    let x_sums_lo = dev.empty_u32(total_blocks);
    let x_row_rms = dev.empty_f32(batch);
    let x_out_mask = dev.empty_u32(total_blocks);

    let rms_cubes = (batch as u32).div_ceil(128).max(1);
    let q_cubes = (total_blocks as u32).div_ceil(128).max(1);
    let ratio_sq = q4k_dp4a_outlier_ratio_sq();
    unsafe {
        compute_q4k_activation_row_rms_kernel::launch_unchecked(
            &dev.client,
            CubeCount::Static(rms_cubes, 1, 1),
            CubeDim::new_1d(128),
            x.as_vec4_arg(),
            x_row_rms.as_arg(),
            batch as u32,
            cols as u32,
        );
        quantize_f32_to_q8_1_adaptive_kernel::launch_unchecked(
            &dev.client,
            CubeCount::Static(q_cubes, 1, 1),
            CubeDim::new_1d(128),
            x.as_vec4_arg(),
            x_qs_hi.as_vec4_arg(),
            x_sc_hi.as_arg(),
            x_sums_hi.as_arg(),
            x_qs_lo.as_vec4_arg(),
            x_sc_lo.as_arg(),
            x_sums_lo.as_arg(),
            x_row_rms.as_arg(),
            x_out_mask.as_arg(),
            total_blocks as u32,
            cols as u32,
            ratio_sq,
        );
    }
    dev.record_launch();

    let compact = q4k_soa_is_compact(scales_mins.len, rows, cols);
    let n_tiles = rows.div_ceil(64) as u32;
    let m_tiles = batch.div_ceil(64) as u32;
    unsafe {
        gemm_q4k_q8_1_dp4a_adaptive_64x64_kernel::launch_unchecked(
            &dev.client,
            CubeCount::Static(n_tiles, m_tiles, 1),
            CubeDim::new_1d(128),
            qs.as_vec4_arg(),
            scales_mins.as_arg(),
            x_qs_hi.as_vec4_arg(),
            x_sc_hi.as_arg(),
            x_sums_hi.as_arg(),
            x_qs_lo.as_vec4_arg(),
            x_sc_lo.as_arg(),
            x_sums_lo.as_arg(),
            out.as_arg(),
            batch as u32,
            rows as u32,
            cols as u32,
            compact,
        );
        let side_cubes = ((batch * rows) as u32).div_ceil(128).max(1);
        q4k_dp4a_outlier_sideband_kernel::launch_unchecked(
            &dev.client,
            CubeCount::Static(side_cubes, 1, 1),
            CubeDim::new_1d(128),
            qs.as_vec4_arg(),
            scales_mins.as_arg(),
            x.as_vec4_arg(),
            x_out_mask.as_arg(),
            out.as_arg(),
            batch as u32,
            rows as u32,
            cols as u32,
            compact,
        );
    }
    dev.record_launch();
    true
}
