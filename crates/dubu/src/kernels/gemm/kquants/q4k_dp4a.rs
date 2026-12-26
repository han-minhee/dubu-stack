//! Q4_K SoA prefill GEMM paths for Qualcomm Adreno (`DUBU_Q4K_PREFILL_DP4A`).
//!
//! - `Dp4a` (`=1`): `Q4_K` weights (nibble-packed SoA) x `Q8_1` activations with integer
//!   `dp4a` (`dot4I8Packed` -> `OpSDot`) tiles, one 64-K Q4_K chunk per barrier step.
//! - `F32Exact` (`=2`): exact-parity f32 fallback (`gemm_64x64_q4k_f32_nib_kernel`).
//!
//! Default is `Off` (legacy `gemm_64x64_q4k_f32_vec4_kernel`). The device predicate is
//! `Adreno && plane_dim == 64 && wgpu* && !wasm` and is scoped to Q4_K SoA only.

use super::super::*;
use crate::kernels::backend::{Device, GpuBuffer};
use crate::kernels::fp16_util::{unpack_f16_hi, unpack_f16_lo};
use crate::kernels::q4k_scales::{decode_q4k_compact_words, q4k_soa_is_compact};
use std::sync::OnceLock;

/// Q4_K SoA prefill GEMM path selector (`DUBU_Q4K_PREFILL_DP4A`).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Q4kPrefillDp4aMode {
    /// Default: legacy f32 vec4 kernel (env unset / `0`).
    Off,
    /// Q8_1 activation DP4A (`dot4I8Packed`) tile kernel (`=1`).
    Dp4a,
    /// Exact-parity f32 nibble-staged fallback (`=2`).
    F32Exact,
}

/// Parse `DUBU_Q4K_PREFILL_DP4A` into `0` (off), `1` (DP4A) or `2` (exact f32 fallback).
pub(crate) fn parse_q4k_prefill_dp4a_env(raw: Option<&str>) -> u8 {
    match raw.map(|v| v.trim().to_ascii_lowercase()).as_deref() {
        Some("1") | Some("true") | Some("on") | Some("yes") => 1,
        Some("2") => 2,
        _ => 0,
    }
}

/// Resolve the prefill GEMM path; any requested mode stays off unless the Adreno/wgpu
/// Q4_K-SoA predicate holds, and the default (unset/0/invalid) is always `Off`.
pub(crate) fn resolve_q4k_prefill_dp4a_mode(
    device_supported: bool,
    raw: Option<&str>,
) -> Q4kPrefillDp4aMode {
    if !device_supported {
        return Q4kPrefillDp4aMode::Off;
    }
    match parse_q4k_prefill_dp4a_env(raw) {
        1 => Q4kPrefillDp4aMode::Dp4a,
        2 => Q4kPrefillDp4aMode::F32Exact,
        _ => Q4kPrefillDp4aMode::Off,
    }
}

/// Cached process-wide mode for the active device.
pub fn q4k_prefill_dp4a_mode(dev: &Device) -> Q4kPrefillDp4aMode {
    static MODE: OnceLock<Q4kPrefillDp4aMode> = OnceLock::new();
    *MODE.get_or_init(|| {
        let raw = std::env::var("DUBU_Q4K_PREFILL_DP4A").ok();
        resolve_q4k_prefill_dp4a_mode(dev.supports_q4k_soa_dp4a(), raw.as_deref())
    })
}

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
) -> bool {
    q4k_prefill_dp4a_dispatch_enabled(
        dev.supports_q4k_soa_dp4a(),
        q4k_prefill_dp4a_mode(dev),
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
}

impl Q4kPrefillTile {
    /// `(rows_tile, tokens_tile)`.
    pub(crate) const fn dims(self) -> (usize, usize) {
        match self {
            Self::T64x64 => (64, 64),
            Self::T64x32 => (64, 32),
            Self::T32x64 => (32, 64),
        }
    }

    /// Shared memory bytes per 64-K chunk: `rows_tile * (32 + 16) + tokens_tile * (64 + 16)`.
    pub(crate) const fn shared_bytes(self) -> usize {
        let (rows_tile, tokens_tile) = self.dims();
        rows_tile * (8 + 4) * 4 + tokens_tile * (16 + 4) * 4
    }
}

pub(crate) fn parse_q4k_prefill_tile(raw: Option<&str>) -> Option<Q4kPrefillTile> {
    match raw.map(str::trim) {
        Some("64x64") => Some(Q4kPrefillTile::T64x64),
        Some("64x32") => Some(Q4kPrefillTile::T64x32),
        Some("32x64") => Some(Q4kPrefillTile::T32x64),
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

/// Pick the DP4A tile variant: `batch <= 32` uses the narrower token tile (`64x32`),
/// otherwise the full `64x64` tile (the `32x64` variant stays available via
/// `DUBU_DEV_Q4K_PREFILL_TILE=32x64` sweep override; it measured much slower on X2-90).
pub(crate) fn select_q4k_prefill_tile(
    batch: usize,
    _rows: usize,
    override_tile: Option<Q4kPrefillTile>,
) -> Q4kPrefillTile {
    if let Some(tile) = override_tile {
        return tile;
    }
    if batch <= 32 {
        Q4kPrefillTile::T64x32
    } else {
        Q4kPrefillTile::T64x64
    }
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

/// Shared Q4_K x Q8_1 DP4A tile body (`CubeDim = 128`, 16 or 8 row-groups x 4 rows,
/// 8 or 16 token-groups x `tok_pt` tokens). One 64-K Q4_K chunk (`BK_STEP = 2` legacy
/// 32-K blocks) per loop iteration, two `sync_cube()` per chunk.
#[cube]
#[allow(clippy::too_many_arguments)]
fn gemm_q4k_q8_1_dp4a_tile_body(
    qs: &[Vector<u32, Const<4>>],
    scales_mins: &[u32],
    x_q8_qs: &[Vector<u32, Const<4>>],
    x_q8_scales: &[f32],
    x_q8_sums: &[u32],
    out: &mut [f32],
    batch: u32,
    rows: u32,
    cols: u32,
    k_split: u32,
    #[comptime] rows_tile: usize,
    #[comptime] tokens_tile: usize,
    #[comptime] compact: bool,
) {
    let tid = UNIT_POS_X as usize;
    let r_base = (CUBE_POS_X as usize) * rows_tile;
    let b_base = (CUBE_POS_Y as usize) * tokens_tile;
    let split_id = CUBE_POS_Z as usize;
    let ks = k_split as usize;
    let batch_u = batch as usize;
    let rows_u = rows as usize;
    let cols_u = cols as usize;
    let qk_blocks = cols_u / 256usize;
    let x_blocks = cols_u / 32usize;
    let k_chunks = qk_blocks * 4usize;
    let chunks_per_split = k_chunks.div_ceil(ks);
    let c_start = split_id * chunks_per_split;
    let c_end_raw = c_start + chunks_per_split;
    let c_end = select(c_end_raw < k_chunks, c_end_raw, k_chunks);
    let qs_vec4_stride = qk_blocks * 8usize;
    let x_vec4_stride = x_blocks * 2usize;

    let tr_count = comptime!(rows_tile / 4usize);
    let tg_count = comptime!(128usize / tr_count);
    let tok_pt = comptime!(tokens_tile / tg_count);
    let x_passes = comptime!((tokens_tile * 4usize) / 128usize);
    let acc_len = comptime!(4usize * tok_pt);

    // Transposed weight layout `[qword 0..8][row]` (scalar u32) puts the 16/8 lanes of a
    // wave that differ in `tr` on consecutive words (conflict-free LDS reads); scales stay
    // `sh_wdm[row]` as vec4 over consecutive rows. Activations are stored transposed as
    // `[qidx 0..4][token]` (vec4) so lanes that differ in `tg` hit consecutive vec4s.
    let mut sh_wq = Shared::<[u32]>::new_slice(comptime!(rows_tile * 8usize));
    let mut sh_wdm = Shared::<[Vector<f32, Const<4>>]>::new_slice(comptime!(rows_tile));
    let mut sh_xq = Shared::<[Vector<u32, Const<4>>]>::new_slice(comptime!(tokens_tile * 4usize));
    let mut sh_xds = Shared::<[Vector<f32, Const<4>>]>::new_slice(comptime!(tokens_tile));

    let tr = tid % tr_count;
    let tg = tid / tr_count;

    let mut acc = Array::<f32>::new(32usize);
    #[unroll]
    for i in 0..acc_len {
        acc[i] = 0.0f32;
    }

    if c_start < c_end {
        for cc in c_start..c_end {
            let sb = cc / 4usize;
            let chunk = cc % 4usize;

            // Weight qwords: one vec4 per thread (64-row tiles: 128 threads; 32-row: 64).
            if tid < rows_tile * 2usize {
                let lrow = tid / 2usize;
                let half = tid % 2usize;
                let gr = r_base + lrow;
                let qv = if gr < rows_u {
                    qs[gr * qs_vec4_stride + sb * 8usize + chunk * 2usize + half]
                } else {
                    Vector::new(0u32)
                };
                #[unroll]
                for i in 0..4usize {
                    sh_wq[(half * 4usize + i) * rows_tile + lrow] = qv.extract(i);
                }
            }
            // Weight scales: `(d1, m1, d2, m2)` per row per chunk.
            if tid < rows_tile {
                let lrow = tid;
                let gr = r_base + lrow;
                let (d1, m1, d2, m2) = if gr < rows_u {
                    if compact {
                        let rec = gr * (qk_blocks * 5usize) + sb * 5usize;
                        decode_q4k_compact_words(
                            scales_mins[rec],
                            scales_mins[rec + 1usize + chunk],
                        )
                    } else {
                        let sm_base = gr * (qk_blocks * 8usize) + sb * 8usize + chunk * 2usize;
                        let sm0 = scales_mins[sm_base];
                        let sm1 = scales_mins[sm_base + 1usize];
                        (
                            unpack_f16_lo(sm0),
                            unpack_f16_hi(sm0),
                            unpack_f16_lo(sm1),
                            unpack_f16_hi(sm1),
                        )
                    }
                } else {
                    (0.0f32, 0.0f32, 0.0f32, 0.0f32)
                };
                sh_wdm[tid] = pack_f32_vec4(d1, m1, d2, m2);
            }
            // Activation qwords: 4 vec4 per token (2 Q8_1 blocks: lo 32 values, hi 32 values).
            #[unroll]
            for pass in 0..x_passes {
                let idx = tid + pass * 128usize;
                let tok_loc = idx / 4usize;
                let qidx = idx % 4usize;
                let gt = b_base + tok_loc;
                sh_xq[qidx * tokens_tile + tok_loc] = if gt < batch_u {
                    x_q8_qs[gt * x_vec4_stride + sb * 16usize + chunk * 4usize + qidx]
                } else {
                    Vector::new(0u32)
                };
            }
            // Activation scales + folded `x_scale * sum(q)` for both Q8_1 blocks.
            if tid < tokens_tile {
                let tok_loc = tid;
                let gt = b_base + tok_loc;
                let (xs_lo, xs_hi, xs_sum_lo, xs_sum_hi) = if gt < batch_u {
                    let blk = sb * 8usize + chunk * 2usize;
                    let sc_off = gt * x_blocks + blk;
                    let s_lo = x_q8_scales[sc_off];
                    let s_hi = x_q8_scales[sc_off + 1usize];
                    let sum_lo = f32::cast_from(i32::reinterpret(x_q8_sums[sc_off]));
                    let sum_hi = f32::cast_from(i32::reinterpret(x_q8_sums[sc_off + 1usize]));
                    (s_lo, s_hi, s_lo * sum_lo, s_hi * sum_hi)
                } else {
                    (0.0f32, 0.0f32, 0.0f32, 0.0f32)
                };
                sh_xds[tid] = pack_f32_vec4(xs_lo, xs_hi, xs_sum_lo, xs_sum_hi);
            }
            sync_cube();

            let mut qreg = Array::<u32>::new(32usize);
            let mut wds = Array::<Vector<f32, Const<4>>>::new(4usize);
            #[unroll]
            for r in 0..4usize {
                let rl = tr + r * tr_count;
                wds[r] = sh_wdm[rl];
                #[unroll]
                for j in 0..8usize {
                    qreg[r * 8usize + j] = sh_wq[j * rows_tile + rl];
                }
            }
            #[unroll]
            for t in 0..tok_pt {
                let tl = tg + t * tg_count;
                let xl0 = sh_xq[tl];
                let xl1 = sh_xq[tokens_tile + tl];
                let xh0 = sh_xq[2usize * tokens_tile + tl];
                let xh1 = sh_xq[3usize * tokens_tile + tl];
                let xd = sh_xds[tl];
                let xs_lo = xd.extract(0usize);
                let xs_hi = xd.extract(1usize);
                let xs_sum_lo = xd.extract(2usize);
                let xs_sum_hi = xd.extract(3usize);
                #[unroll]
                for r in 0..4usize {
                    let mut s_lo = 0i32;
                    let mut s_hi = 0i32;
                    #[unroll]
                    for wi in 0..4usize {
                        let q = qreg[r * 8usize + wi];
                        let lo = q & 0x0F0F_0F0Fu32;
                        let hi = (q >> 4u32) & 0x0F0F_0F0Fu32;
                        s_lo = dp4a(
                            i32::reinterpret(lo),
                            i32::reinterpret(xl0.extract(wi)),
                            s_lo,
                        );
                        s_hi = dp4a(
                            i32::reinterpret(hi),
                            i32::reinterpret(xh0.extract(wi)),
                            s_hi,
                        );
                    }
                    #[unroll]
                    for wi in 0..4usize {
                        let q = qreg[r * 8usize + 4usize + wi];
                        let lo = q & 0x0F0F_0F0Fu32;
                        let hi = (q >> 4u32) & 0x0F0F_0F0Fu32;
                        s_lo = dp4a(
                            i32::reinterpret(lo),
                            i32::reinterpret(xl1.extract(wi)),
                            s_lo,
                        );
                        s_hi = dp4a(
                            i32::reinterpret(hi),
                            i32::reinterpret(xh1.extract(wi)),
                            s_hi,
                        );
                    }
                    let wd = wds[r];
                    let d1 = wd.extract(0usize);
                    let m1 = wd.extract(1usize);
                    let d2 = wd.extract(2usize);
                    let m2 = wd.extract(3usize);
                    let ai = r * tok_pt + t;
                    let mut a = acc[ai];
                    a = fma(xs_lo * d1, f32::cast_from(s_lo), a);
                    a = fma(xs_hi * d2, f32::cast_from(s_hi), a);
                    a = fma(-m1, xs_sum_lo, a);
                    a = fma(-m2, xs_sum_hi, a);
                    acc[ai] = a;
                }
            }
            sync_cube();
        }
    }

    let out_base = split_id * batch_u * rows_u;
    #[unroll]
    for r in 0..4usize {
        let gr = r_base + tr + r * tr_count;
        if gr < rows_u {
            #[unroll]
            for t in 0..tok_pt {
                let gt = b_base + tg + t * tg_count;
                if gt < batch_u {
                    out[out_base + gt * rows_u + gr] = acc[r * tok_pt + t];
                }
            }
        }
    }
}

/// `64x64` Q4_K SoA x Q8_1 `dp4a` prefill tile (`8 KiB` shared, `CubeDim = 128`,
/// 4 rows x 8 tokens = 32 f32 accumulators per thread).
#[cube(launch_unchecked)]
#[allow(clippy::too_many_arguments)]
pub(crate) fn gemm_q4k_q8_1_dp4a_64x64_kernel(
    qs: &[Vector<u32, Const<4>>],
    scales_mins: &[u32],
    x_q8_qs: &[Vector<u32, Const<4>>],
    x_q8_scales: &[f32],
    x_q8_sums: &[u32],
    out: &mut [f32],
    batch: u32,
    rows: u32,
    cols: u32,
    k_split: u32,
    #[comptime] compact: bool,
) {
    gemm_q4k_q8_1_dp4a_tile_body(
        qs,
        scales_mins,
        x_q8_qs,
        x_q8_scales,
        x_q8_sums,
        out,
        batch,
        rows,
        cols,
        k_split,
        64usize,
        64usize,
        compact,
    );
}

/// `64x32` Q4_K SoA x Q8_1 `dp4a` tile for small batches (`5.5 KiB` shared, 4 rows x 4 tokens).
#[cube(launch_unchecked)]
#[allow(clippy::too_many_arguments)]
pub(crate) fn gemm_q4k_q8_1_dp4a_64x32_kernel(
    qs: &[Vector<u32, Const<4>>],
    scales_mins: &[u32],
    x_q8_qs: &[Vector<u32, Const<4>>],
    x_q8_scales: &[f32],
    x_q8_sums: &[u32],
    out: &mut [f32],
    batch: u32,
    rows: u32,
    cols: u32,
    k_split: u32,
    #[comptime] compact: bool,
) {
    gemm_q4k_q8_1_dp4a_tile_body(
        qs,
        scales_mins,
        x_q8_qs,
        x_q8_scales,
        x_q8_sums,
        out,
        batch,
        rows,
        cols,
        k_split,
        64usize,
        32usize,
        compact,
    );
}

/// `32x64` Q4_K SoA x Q8_1 `dp4a` tile for underfilled row grids (`6.5 KiB` shared, 4 rows x 4 tokens).
#[cube(launch_unchecked)]
#[allow(clippy::too_many_arguments)]
pub(crate) fn gemm_q4k_q8_1_dp4a_32x64_kernel(
    qs: &[Vector<u32, Const<4>>],
    scales_mins: &[u32],
    x_q8_qs: &[Vector<u32, Const<4>>],
    x_q8_scales: &[f32],
    x_q8_sums: &[u32],
    out: &mut [f32],
    batch: u32,
    rows: u32,
    cols: u32,
    k_split: u32,
    #[comptime] compact: bool,
) {
    gemm_q4k_q8_1_dp4a_tile_body(
        qs,
        scales_mins,
        x_q8_qs,
        x_q8_scales,
        x_q8_sums,
        out,
        batch,
        rows,
        cols,
        k_split,
        32usize,
        64usize,
        compact,
    );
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
    ) {
        return false;
    }
    let compact = q4k_soa_is_compact(scales_mins.len, rows, cols);
    let tile = select_q4k_prefill_tile(batch, rows, q4k_prefill_tile_env());
    debug_assert!(tile.shared_bytes() <= 8 * 1024);
    let grid = q4k_prefill_grid(batch, rows, cols, tile);
    let k_split = super::super::pick_gemm_ksplit(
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
    let dim = CubeDim::new_1d(128);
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
        }
    }
    dev.record_launch();
    if k_split > 1 {
        super::super::reduce_gemm_ksplit(dev, target, out, batch, rows, k_split);
    }
    true
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn q4k_prefill_dp4a_env_mode_resolution() {
        // Unset / zero / invalid -> Off even on eligible Adreno.
        for raw in [
            None,
            Some("0"),
            Some("false"),
            Some("off"),
            Some(""),
            Some("3"),
        ] {
            assert_eq!(
                resolve_q4k_prefill_dp4a_mode(true, raw),
                Q4kPrefillDp4aMode::Off,
                "raw={raw:?}"
            );
        }
        for raw in [Some("1"), Some("true"), Some(" ON "), Some("yes")] {
            assert_eq!(
                resolve_q4k_prefill_dp4a_mode(true, raw),
                Q4kPrefillDp4aMode::Dp4a,
                "raw={raw:?}"
            );
        }
        assert_eq!(
            resolve_q4k_prefill_dp4a_mode(true, Some("2")),
            Q4kPrefillDp4aMode::F32Exact
        );
        // Non-eligible device never enables any requested mode.
        for raw in [Some("1"), Some("2"), None] {
            assert_eq!(
                resolve_q4k_prefill_dp4a_mode(false, raw),
                Q4kPrefillDp4aMode::Off,
                "raw={raw:?}"
            );
        }
    }

    #[test]
    fn q4k_prefill_dp4a_requires_q4k_soa_and_shape() {
        // Device + mode + Q4_K SoA kind + shape all required.
        assert!(q4k_prefill_dp4a_dispatch_enabled(
            true,
            Q4kPrefillDp4aMode::Dp4a,
            true,
            true
        ));
        assert!(!q4k_prefill_dp4a_dispatch_enabled(
            false,
            Q4kPrefillDp4aMode::Dp4a,
            true,
            true
        ));
        assert!(!q4k_prefill_dp4a_dispatch_enabled(
            true,
            Q4kPrefillDp4aMode::Off,
            true,
            true
        ));
        assert!(!q4k_prefill_dp4a_dispatch_enabled(
            true,
            Q4kPrefillDp4aMode::F32Exact,
            true,
            true
        ));
        // Only `WeightMatrix::Q4KSoA` (not Q4KDirect/Q5K/Q6K/Q8_0) may dispatch.
        assert!(!q4k_prefill_dp4a_dispatch_enabled(
            true,
            Q4kPrefillDp4aMode::Dp4a,
            false,
            true
        ));
        assert!(!q4k_prefill_dp4a_dispatch_enabled(
            true,
            Q4kPrefillDp4aMode::Dp4a,
            true,
            false
        ));

        let (batch, rows, cols) = (64usize, 128usize, 512usize);
        let total = batch * cols;
        let ok = |b, r, c, ql, sl, xl, qsl, scl, suml| {
            q4k_prefill_dp4a_shape_ok(b, r, c, ql, sl, xl, qsl, scl, suml)
        };
        let good = (
            rows * cols / 8,
            rows * (cols / 256) * 5,
            total,
            total / 4,
            total / 32,
            total / 32,
        );
        assert!(ok(
            batch, rows, cols, good.0, good.1, good.2, good.3, good.4, good.5
        ));
        // batch >= 8, cols multiple of 256, rows > 0.
        assert!(!ok(
            7, rows, cols, good.0, good.1, good.2, good.3, good.4, good.5
        ));
        assert!(!ok(
            batch, rows, 384, good.0, 0, good.2, good.3, good.4, good.5
        ));
        assert!(!ok(batch, 0, cols, 0, 0, good.2, good.3, good.4, good.5));
        // Vec4 alignment + scratch sizing.
        assert!(!ok(
            batch,
            rows,
            cols,
            good.0 + 1,
            good.1,
            good.2,
            good.3,
            good.4,
            good.5
        ));
        assert!(!ok(
            batch,
            rows,
            cols,
            good.0,
            good.1,
            total - 1,
            good.3,
            good.4,
            good.5
        ));
        assert!(!ok(
            batch,
            rows,
            cols,
            good.0,
            good.1,
            total,
            good.3 + 1,
            good.4,
            good.5
        ));
        assert!(!ok(
            batch,
            rows,
            cols,
            good.0,
            good.1,
            total,
            good.3,
            good.4 - 1,
            good.5
        ));
        assert!(!ok(
            batch,
            rows,
            cols,
            good.0,
            good.1,
            total,
            good.3,
            good.4,
            good.5 - 1
        ));
    }

    #[test]
    fn q4k_prefill_dp4a_tile_geometry_and_shared_budget() {
        assert_eq!(Q4kPrefillTile::T64x64.dims(), (64, 64));
        assert_eq!(Q4kPrefillTile::T64x32.dims(), (64, 32));
        assert_eq!(Q4kPrefillTile::T32x64.dims(), (32, 64));
        // 4 KiB per 32-K unit -> 4 WGs per 32 KiB shared budget on 64x64.
        assert_eq!(Q4kPrefillTile::T64x64.shared_bytes(), 8192);
        assert_eq!(Q4kPrefillTile::T64x32.shared_bytes(), 5632);
        assert_eq!(Q4kPrefillTile::T32x64.shared_bytes(), 6656);
        assert_eq!(
            parse_q4k_prefill_tile(Some("64x64")),
            Some(Q4kPrefillTile::T64x64)
        );
        assert_eq!(
            parse_q4k_prefill_tile(Some("64x32")),
            Some(Q4kPrefillTile::T64x32)
        );
        assert_eq!(
            parse_q4k_prefill_tile(Some("32x64")),
            Some(Q4kPrefillTile::T32x64)
        );
        assert_eq!(parse_q4k_prefill_tile(Some("bogus")), None);
        assert_eq!(parse_q4k_prefill_tile(None), None);

        // Auto selection: small batches use 64x32; prefill batches use 64x64.
        assert_eq!(
            select_q4k_prefill_tile(32, 4096, None),
            Q4kPrefillTile::T64x32
        );
        assert_eq!(
            select_q4k_prefill_tile(64, 4096, None),
            Q4kPrefillTile::T64x64
        );
        assert_eq!(
            select_q4k_prefill_tile(64, 5376, None),
            Q4kPrefillTile::T64x64
        );
        assert_eq!(
            select_q4k_prefill_tile(64, 21504, None),
            Q4kPrefillTile::T64x64
        );
        assert_eq!(
            select_q4k_prefill_tile(128, 4096, None),
            Q4kPrefillTile::T64x64
        );
        assert_eq!(
            select_q4k_prefill_tile(128, 5376, None),
            Q4kPrefillTile::T64x64
        );
        assert_eq!(
            select_q4k_prefill_tile(16, 5376, None),
            Q4kPrefillTile::T64x32
        );
        // Explicit override wins.
        assert_eq!(
            select_q4k_prefill_tile(128, 4096, Some(Q4kPrefillTile::T64x32)),
            Q4kPrefillTile::T64x32
        );

        // Grid geometry: gemma-4-31B down shape pp64 / pp128 and 32x64 row doubling.
        let g64 = q4k_prefill_grid(64, 5376, 5376, Q4kPrefillTile::T64x64);
        assert_eq!(g64.n_tiles, 84);
        assert_eq!(g64.m_tiles, 1);
        assert_eq!(g64.k_units, 5376 / 64);
        let g32 = q4k_prefill_grid(64, 5376, 5376, Q4kPrefillTile::T32x64);
        assert_eq!(g32.n_tiles, 168);
        assert_eq!(g32.k_units, 84);
        let p128 = q4k_prefill_grid(128, 5376, 5376, Q4kPrefillTile::T64x64);
        assert_eq!(p128.m_tiles, 2);
        assert_eq!(p128.n_tiles, 84);
        // 64x32 small-batch tile covers batch 32 in one token tile.
        let small = q4k_prefill_grid(32, 4096, 4096, Q4kPrefillTile::T64x32);
        assert_eq!(small.m_tiles, 1);
        assert_eq!(small.n_tiles, 64);
    }

    /// CPU reference of Q8_1 quantization + integer sums and the Q4_K chunk dot math.
    /// `(q_sum, dot_low, dot_high)` per block.
    fn q8_1_ref(x: &[f32]) -> (i32, Vec<i32>, f32) {
        let amax = x.iter().fold(0.0f32, |m, v| f32::max(m, v.abs()));
        let d = amax / 127.0f32;
        let inv_d = if amax > 0.0 { 127.0 / amax } else { 0.0 };
        let q: Vec<i32> = x
            .iter()
            .map(|v| (v * inv_d).round_ties_even().clamp(-127.0, 127.0) as i32)
            .collect();
        let sum: i32 = q.iter().sum();
        (sum, q, d)
    }

    #[test]
    fn q8_1_sums_and_q4k_chunk_scale_math_reference() {
        let x: Vec<f32> = (0..32usize)
            .map(|i| ((i as f32) * 0.37).sin() * 1.7)
            .collect();
        let (sum, q, xs) = q8_1_ref(&x);
        assert_eq!(sum, q.iter().sum::<i32>());
        assert!(q.iter().all(|&v| (-127..=127).contains(&v)));
        assert!((xs - x.iter().map(|v| v.abs()).fold(0.0f32, f32::max) / 127.0).abs() < 1e-7);

        // One 32-value nibble half: int dot and min correction vs dequantized reference.
        let nibbles: Vec<u32> = (0..32usize).map(|i| ((i * 5 + 3) % 16) as u32).collect();
        let d = 0.031f32;
        let m = 0.17f32;
        let dot: i32 = nibbles
            .iter()
            .zip(q.iter())
            .map(|(&n, &qv)| n as i32 * qv)
            .sum();
        let folded = xs * sum as f32;
        let kernel_style = xs * d * dot as f32 - m * folded;
        let dequant: f32 = nibbles
            .iter()
            .zip(q.iter())
            .map(|(&n, &qv)| (d * n as f32 - m) * qv as f32)
            .sum();
        let reference = dequant * xs;
        assert!(
            (kernel_style - reference).abs() < 1e-4,
            "kernel-style {kernel_style} vs reference {reference}"
        );

        // Packed 4-byte dp4a order matches `q & 0x0F0F0F0F` / `(q >> 4) & 0x0F0F0F0F`.
        let mut lo_words = [0u32; 8];
        let mut hi_words = [0u32; 8];
        for j in 0..8usize {
            for b in 0..4usize {
                lo_words[j] |= nibbles[j * 4 + b] << (b * 8);
                hi_words[j] |= ((j * 4 + b) as u32 % 16) << (b * 8 + 4);
            }
        }
        let packed_lo: u32 = lo_words[0] & 0x0F0F_0F0Fu32;
        assert_eq!(packed_lo & 0xFF, nibbles[0]);
        assert_eq!((packed_lo >> 8) & 0xFF, nibbles[1]);
        assert_eq!((packed_lo >> 16) & 0xFF, nibbles[2]);
        assert_eq!((packed_lo >> 24) & 0xFF, nibbles[3]);
        let packed_hi = (hi_words[0] >> 4u32) & 0x0F0F_0F0Fu32;
        assert_eq!(packed_hi & 0xFF, 0);
        assert_eq!((packed_hi >> 8) & 0xFF, 1);
        assert_eq!((packed_hi >> 16) & 0xFF, 2);
        assert_eq!((packed_hi >> 24) & 0xFF, 3);
    }

    #[cfg(feature = "wgpu")]
    fn compile_kernel_wgsl(kernel: impl cubecl::CubeKernel, supports_wgsl_dp4a: bool) -> String {
        use cubecl::wgpu::WgslCompiler;
        use cubecl::{Compiler, WgpuCompilationOptions};

        let options = WgpuCompilationOptions {
            supports_wgsl_dp4a,
            ..Default::default()
        };
        WgslCompiler
            .compile(kernel.define(), &options)
            .expect("kernel compiles")
            .to_string()
    }

    #[cfg(feature = "wgpu")]
    fn offline_properties() -> cubecl::prelude::DeviceProperties {
        use cubecl::ir::{
            DeviceIdentity, HardwareProperties, MemoryDeviceProperties, VectorSize,
            features::Features,
        };
        use cubecl::prelude::DeviceProperties;
        use cubecl::profile::TimingMethod;

        let hardware = HardwareProperties {
            load_width: 128,
            vector_register_count: None,
            max_unit_register_count: None,
            plane_size_min: 64,
            plane_size_max: 64,
            max_bindings: 32,
            max_shared_memory_size: 65536,
            max_cube_count: (u32::MAX, u32::from(u16::MAX), u32::from(u16::MAX)),
            max_units_per_cube: 1024,
            max_cube_dim: (1024, 1024, 1024),
            num_streaming_multiprocessors: None,
            num_tensor_cores: None,
            min_tensor_cores_dim: None,
            num_cpu_cores: None,
            num_cpu_physical_cores: None,
            last_level_cache_size: None,
            max_vector_size: VectorSize::MAX,
            cube_mma_reserved_shared_memory: 0,
        };
        DeviceProperties::new(
            Features::default(),
            MemoryDeviceProperties::new(u64::MAX, 256),
            hardware,
            TimingMethod::Device,
            DeviceIdentity {
                name: "offline".to_string(),
                fingerprint: "offline".to_string(),
                physical: None,
            },
        )
    }

    #[cfg(feature = "wgpu")]
    fn compile_d1_wgsl(tile: Q4kPrefillTile, compact: bool) -> String {
        use std::sync::Arc;

        use cubecl::ir::{
            ElemType, FloatKind, IntKind, UIntKind,
            features::TypeUsage,
            settings::{ExecutionMode, KernelSettings},
        };
        use cubecl::prelude::{AddressType, BufferCompilationArg, CubeDim, TargetProperties};

        let mut props = offline_properties();
        props.register_address_type(AddressType::U32);
        for ty in [
            ElemType::Index,
            ElemType::Int(IntKind::I32),
            ElemType::UInt(UIntKind::U32),
            ElemType::Float(FloatKind::F32),
            ElemType::Bool,
        ] {
            props.register_type_usage(ty, TypeUsage::all());
        }
        let settings = KernelSettings::new(
            *CubeDim::new_1d(128),
            ExecutionMode::Unchecked,
            AddressType::U32,
        );
        let buf = || BufferCompilationArg { inplace: None };
        let props = Arc::new(props);
        let target = Arc::new(TargetProperties::default());
        match tile {
            Q4kPrefillTile::T64x64 => {
                let kernel = gemm_q4k_q8_1_dp4a_64x64_kernel::GemmQ4kQ81Dp4a64x64Kernel::new(
                    settings,
                    props,
                    target,
                    buf(),
                    buf(),
                    buf(),
                    buf(),
                    buf(),
                    buf(),
                    (),
                    (),
                    (),
                    (),
                    compact,
                );
                compile_kernel_wgsl(kernel, true)
            }
            Q4kPrefillTile::T64x32 => {
                let kernel = gemm_q4k_q8_1_dp4a_64x32_kernel::GemmQ4kQ81Dp4a64x32Kernel::new(
                    settings,
                    props,
                    target,
                    buf(),
                    buf(),
                    buf(),
                    buf(),
                    buf(),
                    buf(),
                    (),
                    (),
                    (),
                    (),
                    compact,
                );
                compile_kernel_wgsl(kernel, true)
            }
            Q4kPrefillTile::T32x64 => {
                let kernel = gemm_q4k_q8_1_dp4a_32x64_kernel::GemmQ4kQ81Dp4a32x64Kernel::new(
                    settings,
                    props,
                    target,
                    buf(),
                    buf(),
                    buf(),
                    buf(),
                    buf(),
                    buf(),
                    (),
                    (),
                    (),
                    (),
                    compact,
                );
                compile_kernel_wgsl(kernel, true)
            }
        }
    }

    #[cfg(feature = "wgpu")]
    #[test]
    fn q4k_prefill_dp4a_wgsl_uses_dot4_i8_packed() {
        let wgsl_64 = compile_d1_wgsl(Q4kPrefillTile::T64x64, true);
        // 4 rows x 8 tokens x (2 vec4 x 4 lanes x 2 halves) = 512 packed dots.
        assert_eq!(
            wgsl_64.matches("dot4I8Packed(").count(),
            512,
            "expected 512 native dp4a per 64x64 kernel"
        );
        assert!(
            !wgsl_64.contains("0x80u"),
            "dp4a polyfill must not be emitted"
        );
        assert!(
            !wgsl_64.contains("var<private>"),
            "transposed weight/accumulator arrays must scalarize into registers"
        );
        // Tile variants halve tokens/rows -> 256 packed dots each.
        for tile in [Q4kPrefillTile::T64x32, Q4kPrefillTile::T32x64] {
            let wgsl = compile_d1_wgsl(tile, true);
            assert_eq!(
                wgsl.matches("dot4I8Packed(").count(),
                256,
                "expected 256 packed dots for {tile:?}"
            );
            assert!(!wgsl.contains("0x80u"));
            assert!(
                !wgsl.contains("var<private>"),
                "arrays must scalarize for {tile:?}"
            );
        }
        // Legacy scale path compiles too and still uses native dp4a (compact switches only loader).
        let wgsl_legacy = compile_d1_wgsl(Q4kPrefillTile::T64x64, false);
        assert!(wgsl_legacy.contains("dot4I8Packed("));
        // Without native dp4a support the WGSL polyfill is emitted instead.
        let mut props = offline_properties();
        props.register_address_type(cubecl::prelude::AddressType::U32);
        for ty in [
            cubecl::ir::ElemType::Index,
            cubecl::ir::ElemType::Int(cubecl::ir::IntKind::I32),
            cubecl::ir::ElemType::UInt(cubecl::ir::UIntKind::U32),
            cubecl::ir::ElemType::Float(cubecl::ir::FloatKind::F32),
            cubecl::ir::ElemType::Bool,
        ] {
            props.register_type_usage(ty, cubecl::ir::features::TypeUsage::all());
        }
        let settings = cubecl::ir::settings::KernelSettings::new(
            *cubecl::prelude::CubeDim::new_1d(128),
            cubecl::ir::settings::ExecutionMode::Unchecked,
            cubecl::prelude::AddressType::U32,
        );
        let kernel = gemm_q4k_q8_1_dp4a_64x64_kernel::GemmQ4kQ81Dp4a64x64Kernel::new(
            settings,
            std::sync::Arc::new(props),
            std::sync::Arc::new(cubecl::prelude::TargetProperties::default()),
            cubecl::prelude::BufferCompilationArg { inplace: None },
            cubecl::prelude::BufferCompilationArg { inplace: None },
            cubecl::prelude::BufferCompilationArg { inplace: None },
            cubecl::prelude::BufferCompilationArg { inplace: None },
            cubecl::prelude::BufferCompilationArg { inplace: None },
            cubecl::prelude::BufferCompilationArg { inplace: None },
            (),
            (),
            (),
            (),
            true,
        );
        let polyfill = compile_kernel_wgsl(kernel, false);
        assert!(!polyfill.contains("dot4I8Packed("));
    }

    #[cfg(feature = "wgpu")]
    #[test]
    fn q4k_prefill_d2_wgsl_compiles_exact_no_contraction() {
        use std::sync::Arc;

        use cubecl::ir::{
            ElemType, FloatKind, IntKind, UIntKind,
            features::TypeUsage,
            settings::{ExecutionMode, KernelSettings},
        };
        use cubecl::prelude::{AddressType, BufferCompilationArg, CubeDim, TargetProperties};
        use cubecl::wgpu::WgslCompiler;
        use cubecl::{Compiler, WgpuCompilationOptions};

        let mut props = offline_properties();
        props.register_address_type(AddressType::U32);
        for ty in [
            ElemType::Index,
            ElemType::Int(IntKind::I32),
            ElemType::UInt(UIntKind::U32),
            ElemType::Float(FloatKind::F32),
            ElemType::Bool,
        ] {
            props.register_type_usage(ty, TypeUsage::all());
        }
        let settings = KernelSettings::new(
            *CubeDim::new_1d(128),
            ExecutionMode::Unchecked,
            AddressType::U32,
        );
        let buf = || BufferCompilationArg { inplace: None };
        let kernel =
            super::super::q4k::gemm_64x64_q4k_f32_nib_kernel::Gemm64x64Q4kF32NibKernel::new(
                settings,
                Arc::new(props),
                Arc::new(TargetProperties::default()),
                buf(),
                buf(),
                buf(),
                buf(),
                (),
                (),
                (),
                true,
            );
        let wgsl = WgslCompiler
            .compile(
                kernel.define(),
                &WgpuCompilationOptions {
                    supports_wgsl_dp4a: true,
                    ..Default::default()
                },
            )
            .expect("D2 kernel compiles")
            .to_string();
        // 2 KiB nibble qwords + 1 KiB f32 scales per 64-K chunk.
        assert!(wgsl.contains("array<u32, 512>"), "expected 512-u32 sh_wq");
        assert!(
            wgsl.contains("array<vec4<f32>, 64>"),
            "expected 64-vec4 sh_wdm"
        );
        assert!(
            !wgsl.contains("var<private>"),
            "all accumulators should scalarize"
        );
    }
}
