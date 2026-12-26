//! Host-testable geometry and dispatch gate for the AMD `gfx1151` T1 prefill GEMM
//! family (`crates/dubu/src/kernels/hiprtc/kernels.rs`, `gemm_q8_0_t1_128x128_bk64*`).
//!
//! The kernel is a Wave32 WMMA `Q8_0` SoA weight x activation GEMM with:
//! - output tile `128 x 128`, `BK = 64`, `256` threads (8 waves), single LDS buffer
//!   `(128 + 128) * (64 + 8) * 2 = 36,864 B` (`LDK = BK + 8` f16 = 16 B row pad),
//! - wave grid `2 (M) x 4 (N)`: each wave owns `64 x 32` = `4 x 2` WMMA `16x16` tiles,
//! - block raster: dense `GroupSize = 8` M-group swizzle or row-innermost (MoE),
//! - branchless clamped-row loads, register-staged next-tile prefetch, `s_setprio(1)`
//!   around WMMA, 128-bit LDS commits (one `uint4` per 8 f16),
//! - optional paired gate/up row permutation in groups of 8 (deferred epilogue, verified here).
//!
//! The original 128x96 / 128-thread (4-wave, 32,256 B) shape exceeded the 256-VGPR budget
//! once the full next-tile prefetch was staged (96 accumulator VGPRs + 32 A + 18 B); the
//! 128x128 / 256-thread fallback uses 64 accumulator VGPRs and stays zero-spill.
//! All formulas mirror the device code and are unit-tested on the host without a GPU.

/// Output tile rows (activations / tokens).
pub const T1_BM: usize = 128;
/// Output tile cols (weight rows / features).
pub const T1_BN: usize = 128;
/// K depth staged in LDS per tile.
pub const T1_BK: usize = 64;
/// LDS row stride in f16 elements: `BK + 8` (16 B pad = 4 banks on 64-bank LDS).
pub const T1_LDK: usize = T1_BK + 8;
/// Threads per workgroup (8 waves).
pub const T1_THREADS: usize = 256;
/// Waves per workgroup.
pub const T1_WAVES: usize = T1_THREADS / 32;
/// Dense raster M-group size.
pub const T1_GROUP_M: usize = 8;
/// Waves along M (`wm = wave & 1`, 64 rows each).
pub const T1_WAVES_M: usize = 2;
/// Waves along N (`wn = wave >> 1`, 32 cols each).
pub const T1_WAVES_N: usize = 4;
/// 16-row M tiles per wave (`64 / 16`).
pub const T1_WAVE_M_TILES: usize = 4;
/// 16-row N tiles per wave (`32 / 16`).
pub const T1_WAVE_N_TILES: usize = 2;
/// Accumulator VGPRs per lane (`4 * 2` tiles x 8 f32).
pub const T1_ACC_VGPRS: usize = T1_WAVE_M_TILES * T1_WAVE_N_TILES * 8;
/// Static LDS usage of `sA` + `sB` in bytes.
pub const T1_LDS_BYTES: usize = (T1_BM + T1_BN) * T1_LDK * 2;

/// Block-to-tile raster mode.
#[derive(Copy, Clone, Debug, Eq, PartialEq)]
pub enum T1Raster {
    /// Dense: M-groups of `T1_GROUP_M` tiles, M tile innermost within a group.
    Dense,
    /// MoE: M (row) tile innermost across the whole grid.
    RowInnermost,
}

/// Minimum prefill batch for the default-on T1 dispatch gate.
///
/// At `batch <= 32` the 128x128 T1 tile wastes 4x rows on the wide-N
/// `32x21504x5376` shape (measured 0.873x vs the baseline 64x128 BK64 kernel).
/// A 64-row T1 tile would need a new kernel shape with its own zero-spill ISA
/// validation, so dispatch stays gated on `batch >= 64`.
pub const Q8_GEMM_T1_MIN_BATCH: usize = 64;

/// Call path that reaches the T1 Q8_0SoA prefill GEMM.
#[derive(Copy, Clone, Debug, Eq, PartialEq)]
pub enum Q8GemmT1Path {
    /// Q8_0SoA prefill `with_scratch` / `with_prequantized_scratch` path. Its
    /// baseline is CubeCL f16 WMMA, which T1 f32 matches bit-for-bit when
    /// `k_split == 1`, so T1 is default-on when the guards below hold.
    WithScratch,
    /// Generic `linear()` / `gemm_q8_0_soa_strided` path. Its baseline is the
    /// legacy HIPRTC i8 WMMA and T1 f32 differs numerically (rel_l2 ~0.53%),
    /// so T1 stays opt-in via `DUBU_DEV_Q8_GEMM_T1=1`.
    Strided,
}

/// Tri-state for `DUBU_DEV_Q8_GEMM_T1`.
#[derive(Copy, Clone, Debug, Eq, PartialEq)]
pub enum Q8GemmT1Mode {
    /// `0`, `false`, `no` or `off`: T1 disabled on every path.
    Off,
    /// Unset or unrecognized: default-on gate for [`Q8GemmT1Path::WithScratch`].
    Auto,
    /// `1`, `true`, `yes` or `on`: forces T1 on, including the opt-in
    /// [`Q8GemmT1Path::Strided`] path; still subject to the `k_split` and
    /// `batch` guards (no force-all override).
    Force,
}

/// Parse the `DUBU_DEV_Q8_GEMM_T1` value into a dispatch mode.
#[inline]
pub fn q8_gemm_t1_mode_from(value: Option<&str>) -> Q8GemmT1Mode {
    match value.map(str::trim) {
        Some("0") | Some("false") | Some("no") | Some("off") => Q8GemmT1Mode::Off,
        Some("1") | Some("true") | Some("yes") | Some("on") => Q8GemmT1Mode::Force,
        _ => Q8GemmT1Mode::Auto,
    }
}

/// Current `DUBU_DEV_Q8_GEMM_T1` mode, cached once per process.
#[inline]
pub fn q8_gemm_t1_mode() -> Q8GemmT1Mode {
    static MODE: std::sync::OnceLock<Q8GemmT1Mode> = std::sync::OnceLock::new();
    *MODE.get_or_init(|| {
        let value = std::env::var("DUBU_DEV_Q8_GEMM_T1").ok();
        q8_gemm_t1_mode_from(value.as_deref())
    })
}

/// T1 Q8_0SoA prefill GEMM dispatch gate.
///
/// T1 runs the full K reduction per output tile with f32 math that is
/// bit-identical to the CubeCL f16 WMMA `with_scratch` baseline when the
/// baseline picks `k_split == 1`. The gate requires:
/// - mode is not [`Q8GemmT1Mode::Off`],
/// - `k_split == 1` (split-K shapes fall back to the baseline GEMM + reduce),
/// - `batch >= Q8_GEMM_T1_MIN_BATCH` (64),
/// - `path == Q8GemmT1Path::WithScratch`, or mode is
///   [`Q8GemmT1Mode::Force`] for the opt-in strided path.
#[inline]
pub fn q8_gemm_t1_dispatch(
    mode: Q8GemmT1Mode,
    path: Q8GemmT1Path,
    k_split: u32,
    batch: usize,
) -> bool {
    if mode == Q8GemmT1Mode::Off || k_split != 1 || batch < Q8_GEMM_T1_MIN_BATCH {
        return false;
    }
    match path {
        Q8GemmT1Path::WithScratch => true,
        Q8GemmT1Path::Strided => mode == Q8GemmT1Mode::Force,
    }
}

/// Minimum number of T1 thread blocks (`t1_tiles * k_split`) for the default-on
/// split-K gate.
///
/// Small-grid tails such as `100x300x5376` (3 T1 tiles x 4-way = 12 blocks)
/// underutilize the 128x128 T1 tile and regress against the baseline 64x128
/// split-K kernel; they stay on the baseline split-K fallback.
pub const Q8_GEMM_T1_MIN_SPLIT_BLOCKS: usize = 48;

/// Baseline gfx11 tile/ksplit geometry mirrored from `launch_wmma_q8_0`.
#[derive(Copy, Clone, Debug, Eq, PartialEq)]
pub struct Q8GemmBaselineGeom {
    pub use_128: bool,
    pub use_bk64: bool,
    pub m_tiles: usize,
    pub n_tiles: usize,
    /// K tiles per full K (`cols / k_unit`).
    pub k_units: usize,
    /// K elements per baseline k tile: `32`, or `64` for the 64x128 BK64 kernel.
    pub k_unit: usize,
}

/// Mirror the baseline `gfx1151` tile selection (`tile_m`, `use_bk64`, tile grid,
/// `k_units`) used by `launch_wmma_q8_0`.
#[inline]
pub fn q8_gemm_baseline_geom(
    batch: usize,
    rows: usize,
    cols: usize,
    is_w32: bool,
    is_w64_uma: bool,
    max_shared_mem_bytes: usize,
) -> Q8GemmBaselineGeom {
    let use_128 = if is_w32 {
        batch >= 192
    } else {
        batch >= 65 && is_w64_uma
    };
    let tile_m = if use_128 { 128 } else { 64 };
    let use_bk64 =
        !use_128 && is_w32 && cols.is_multiple_of(64) && max_shared_mem_bytes >= 48 * 1024;
    let m_tiles = batch.div_ceil(tile_m);
    let n_tiles = rows.div_ceil(128);
    let k_unit = if use_bk64 { 64 } else { 32 };
    let k_units = cols / k_unit;
    Q8GemmBaselineGeom {
        use_128,
        use_bk64,
        m_tiles,
        n_tiles,
        k_units,
        k_unit,
    }
}

/// T1 split-K dispatch gate (for `k_split > 1`).
///
/// Split-K T1 is default-on for the Q8_0SoA with_scratch path when:
/// - mode is not [`Q8GemmT1Mode::Off`],
/// - path is [`Q8GemmT1Path::WithScratch`], or mode is [`Q8GemmT1Mode::Force`],
/// - `batch >= Q8_GEMM_T1_MIN_BATCH` (64),
/// - `t1_tiles * k_split >= Q8_GEMM_T1_MIN_SPLIT_BLOCKS` (filters small-grid tails),
/// - the K ranges are bit-exact representable (see [`q8_gemm_t1_split_plan`]).
#[inline]
pub fn q8_gemm_t1_split_dispatch(
    mode: Q8GemmT1Mode,
    path: Q8GemmT1Path,
    k_split: u32,
    batch: usize,
    t1_tiles: usize,
) -> bool {
    if mode == Q8GemmT1Mode::Off || batch < Q8_GEMM_T1_MIN_BATCH || k_split < 2 {
        return false;
    }
    if path == Q8GemmT1Path::Strided && mode != Q8GemmT1Mode::Force {
        return false;
    }
    t1_tiles * k_split as usize >= Q8_GEMM_T1_MIN_SPLIT_BLOCKS
}

/// T1 split-K K partition matching the baseline split-K accumulation order.
#[derive(Clone, Debug, Eq, PartialEq)]
pub struct T1SplitKPlan {
    pub k_split: u32,
    /// K elements per split (`blockIdx.z * k_step`), a multiple of [`T1_BK`].
    pub k_step: usize,
    /// `(k_begin, k_end)` per split. Contiguous, non-overlapping, covering
    /// `[0, cols)`; all boundaries are multiples of [`T1_BK`].
    pub ranges: Vec<(usize, usize)>,
}

/// Compute the T1 split-K ranges that reproduce the baseline `pick_gemm_ksplit`
/// partition bit-exactly.
///
/// The baseline kernel splits `k_tiles = cols / k_unit` into
/// `chunk = ceil(k_tiles / k_split)` k-unit tiles per split, where `k_unit` is
/// the baseline k tile depth (`32` for 128x128 BK32, `64` for 64x128 BK64).
/// T1 consumes `BK = 64` K elements per loop tile and its WMMA accumulation
/// order matches the baseline per 16-element step, so a range is bit-exact iff
/// every range boundary is a multiple of `T1_BK` and every split is non-empty.
/// Returns `None` otherwise (fall back to the baseline split-K).
#[inline]
pub fn q8_gemm_t1_split_plan(k_split: u32, cols: usize, k_unit: usize) -> Option<T1SplitKPlan> {
    let ks = k_split as usize;
    if ks < 2 || cols == 0 || !matches!(k_unit, 32 | 64) || !cols.is_multiple_of(k_unit) {
        return None;
    }
    let k_tiles = cols / k_unit;
    let chunk = k_tiles.div_ceil(ks);
    let k_step = chunk * k_unit;
    if k_step == 0 || !k_step.is_multiple_of(T1_BK) || !cols.is_multiple_of(T1_BK) {
        return None;
    }
    let mut ranges = Vec::with_capacity(ks);
    for s in 0..ks {
        let begin = s * k_step;
        let end = (begin + k_step).min(cols);
        if begin >= end || !begin.is_multiple_of(T1_BK) || !end.is_multiple_of(T1_BK) {
            return None;
        }
        ranges.push((begin, end));
    }
    if ranges.first()?.0 != 0 || ranges.last()?.1 != cols {
        return None;
    }
    Some(T1SplitKPlan {
        k_split,
        k_step,
        ranges,
    })
}

/// Number of output tiles `(num_m, num_n)` for an `M x N` problem.
#[inline]
pub fn t1_tile_grid(m: usize, n: usize) -> (usize, usize) {
    (m.div_ceil(T1_BM), n.div_ceil(T1_BN))
}

/// Number of thread blocks (one per output tile) for an `M x N` problem.
#[inline]
pub fn t1_grid_blocks(m: usize, n: usize) -> usize {
    let (num_m, num_n) = t1_tile_grid(m, n);
    num_m * num_n
}

/// Map `blockIdx.x` to `(m_tile, n_tile)` for the requested raster.
///
/// Mirrors `t1_gemm_q8_128x128_bk64_impl` in `kernels.rs`:
/// - `Dense`: `group = b / (GM * num_n)`, `gsize = min(GM, num_m - first_m)`,
///   `m = first_m + (b % (GM * num_n)) % gsize`, `n = (b % (GM * num_n)) / gsize`.
/// - `RowInnermost`: `m = b % num_m`, `n = b / num_m`.
#[inline]
pub fn t1_tile_coords(
    block: usize,
    num_m: usize,
    num_n: usize,
    raster: T1Raster,
) -> (usize, usize) {
    debug_assert!(num_m > 0 && num_n > 0);
    match raster {
        T1Raster::Dense => {
            let group = block / (T1_GROUP_M * num_n);
            let first_m = group * T1_GROUP_M;
            let gsize = T1_GROUP_M.min(num_m - first_m);
            let rem = block % (T1_GROUP_M * num_n);
            (first_m + rem % gsize, rem / gsize)
        }
        T1Raster::RowInnermost => (block % num_m, block / num_m),
    }
}

/// gfx11 Wave32 WMMA accumulator row within a `16x16` C tile for entry `e in 0..8`
/// and lane-half `hi = lane >> 4`.
#[inline]
pub fn wmma_d_row_t1(e: usize, hi: usize) -> usize {
    2 * e + hi
}

/// Final `(m, n)` offset inside the `128 x 128` output tile written by
/// `(wave, lane, i, j, e)` where `i` is the M tile, `j` the N tile and `e` the
/// accumulator entry. Mirrors the epilogue in the T1 kernel.
#[inline]
pub fn t1_output_coords(wave: usize, lane: usize, i: usize, j: usize, e: usize) -> (usize, usize) {
    let l16 = lane & 15;
    let hi = lane >> 4;
    let wm = wave & 1;
    let wn = wave >> 1;
    let m = 64 * wm + 16 * i + wmma_d_row_t1(e, hi);
    let n = 32 * wn + 16 * j + l16;
    (m, n)
}

/// Staged f32 activation load slot for thread `tid` and row-pass `i in 0..4`:
/// returns `(row_in_tile, k_chunk_start)` where each thread loads 8 f32 from
/// `X[m0 + row][k0 + k_chunk_start .. +8]` and converts them to one `uint4` of f16.
#[inline]
pub fn t1_x_f32_load_slot(tid: usize, i: usize) -> (usize, usize) {
    debug_assert!(tid < T1_THREADS && i < 4);
    let sr = tid >> 3; // 0..31
    let sq = tid & 7; // 0..7
    (sr + 32 * i, 8 * sq)
}

/// Staged Q8_0 weight load slot for thread `tid` and row-pass `i in 0..4`:
/// returns `(row_in_tile, qs_u32_index_word0, scales_f16_index)` in the absolute
/// weight arrays for output row tile base `n0` and K tile `k0`.
///
/// Each slot loads `uint2` (`qs_u32_index_word0` and `+1`, 8 int8) and one f16 scale.
#[inline]
pub fn t1_w_q8_load_slot(
    tid: usize,
    i: usize,
    n0: usize,
    k0: usize,
    qs_row_stride_u32: usize,
    scales_per_row_f16: usize,
) -> (usize, usize, usize) {
    debug_assert!(tid < T1_THREADS && i < 4 && k0 % T1_BK == 0);
    let sr = tid >> 3; // 0..31
    let sq = tid & 7; // 0..7
    let row = sr + 32 * i;
    let grow = n0 + row;
    let qs_word0 = grow * qs_row_stride_u32 + (k0 >> 2) + 2 * sq;
    let scale_f16 = grow * scales_per_row_f16 + (k0 >> 5) + (sq >> 2);
    (row, qs_word0, scale_f16)
}

/// LDS destination `(row, lds_k)` in `sA` for the staged activation chunk of
/// thread `tid` pass `i` (`XMODE = 0`, f32 path): `sA[row][lds_k..+8] = uint4`.
#[inline]
pub fn t1_x_f32_store_slot(tid: usize, i: usize) -> (usize, usize) {
    t1_x_f32_load_slot(tid, i)
}

/// LDS destination `(row, lds_k)` in `sB` for the staged weight chunk of
/// thread `tid` pass `i`: `sB[row][lds_k..+8] = uint4`.
#[inline]
pub fn t1_w_q8_store_slot(tid: usize, i: usize) -> (usize, usize) {
    debug_assert!(tid < T1_THREADS && i < 4);
    let sr = tid >> 3;
    let sq = tid & 7;
    (sr + 32 * i, 8 * sq)
}

/// Prequantized (`XMODE = 1`) activation load slot: one 32-element block per
/// thread for K tile `k0`. Returns `(row_abs, word_offset, scale_index)` into
/// `x_q8_qs` / `x_q8_scales` for an `M x cols` activation (row stride
/// `cols / 4` u32, `cols / 32` f32 scales).
///
/// A block of 32 int8 is 8 consecutive u32 words (`word_offset .. +8`), packed
/// little-endian (`word = (x[4c] | x[4c+1]<<8 | x[4c+2]<<16 | x[4c+3]<<24)`),
/// exactly as written by `quantize_f32_to_q8_1_kernel`.
#[inline]
pub fn t1_x_q8_load_slot(tid: usize, m0: usize, k0: usize, cols: usize) -> (usize, usize, usize) {
    debug_assert!(tid < T1_THREADS && k0 % T1_BK == 0 && cols % 32 == 0);
    let bpr = cols >> 5; // 32-element blocks per row
    let row_in_tile = tid >> 1; // 0..127
    let row_abs = m0 + row_in_tile;
    let blk = (k0 >> 5) + (tid & 1); // 0..1 (which 32-block of BK=64)
    let word_offset = (row_abs * bpr + blk) * 8;
    let scale_index = row_abs * bpr + blk;
    (row_abs, word_offset, scale_index)
}

/// LDS destination `(row_in_tile, lds_k_start)` in `sA` for a prequantized block
/// loaded by thread `tid`: 32 f16 values at `lds_k_start .. +32`
/// (4 x `uint4` stores).
#[inline]
pub fn t1_x_q8_store_slot(tid: usize) -> (usize, usize) {
    debug_assert!(tid < T1_THREADS);
    (tid >> 1, (tid & 1) * 32)
}

/// Element position inside a 32-element `x_q8` block: returns the word index
/// within the block (`0..8`) and the byte shift within the 32-bit word.
#[inline]
pub fn xq8_block_word_byte(k_in_block: usize) -> (usize, u32) {
    debug_assert!(k_in_block < 32);
    (k_in_block >> 2, ((k_in_block & 3) * 8) as u32)
}

/// Paired gate/up row permutation slot for the future fused GeGLU/SwiGLU epilogue.
///
/// Weight rows of two matrices each with `rows` features (`rows % 8 == 0`) are
/// interleaved in 16-row WMMA tiles: rows `0..7` hold up features `8b..8b+8`,
/// rows `8..15` hold gate features `8b..8b+8` (so feature pairs `(r, r+8)` land
/// in the same lane's accumulator VGPRs `g` and `g+4` when features are the
/// WMMA M dimension: `wmma_d_row(e, hi) = 2e + hi`, `e+4` differs by 8).
#[inline]
pub fn gate_up_pair_slot(gate: bool, feature: usize) -> usize {
    let block = feature / 8;
    let sub = feature % 8;
    16 * block + sub + if gate { 8 } else { 0 }
}

/// Inverse of [`gate_up_pair_slot`]: `(is_gate, feature_index)` for interleaved `slot`.
#[inline]
pub fn gate_up_pair_decode(slot: usize) -> (bool, usize) {
    let block = slot / 16;
    let sub = slot % 16;
    let is_gate = sub >= 8;
    let feature = 8 * block + (sub % 8);
    (is_gate, feature)
}

/// Scalar (non-device) accumulator rows of one `16x16` tile per lane for the fused
/// gate/up epilogue: `e` and `e + 4` are the paired feature rows `r` and `r + 8`.
#[inline]
pub fn gate_up_vgpr_pair(e: usize) -> (usize, usize) {
    debug_assert!(e < 4);
    (e, e + 4)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn q8_gemm_t1_mode_parses_env_values() {
        for value in ["0", "false", "no", "off", " 0 "] {
            assert_eq!(
                q8_gemm_t1_mode_from(Some(value)),
                Q8GemmT1Mode::Off,
                "value={value:?}"
            );
        }
        for value in ["1", "true", "yes", "on", " 1 "] {
            assert_eq!(
                q8_gemm_t1_mode_from(Some(value)),
                Q8GemmT1Mode::Force,
                "value={value:?}"
            );
        }
        for value in [None, Some(""), Some("  "), Some("2"), Some("auto")] {
            assert_eq!(
                q8_gemm_t1_mode_from(value),
                Q8GemmT1Mode::Auto,
                "value={value:?}"
            );
        }
    }

    #[test]
    fn q8_gemm_t1_dispatch_gate_matrix() {
        use Q8GemmT1Mode::{Auto, Force, Off};
        use Q8GemmT1Path::{Strided, WithScratch};
        for &batch in &[32usize, 63, 64, 512] {
            for &k_split in &[1u32, 2, 4] {
                for &path in &[WithScratch, Strided] {
                    // Env=0: disabled everywhere.
                    assert!(
                        !q8_gemm_t1_dispatch(Off, path, k_split, batch),
                        "off path={path:?} k_split={k_split} batch={batch}"
                    );
                    // Env unset (Auto): default-on only for the Q8_0SoA
                    // with_scratch path, k_split == 1, batch >= 64.
                    let auto = path == WithScratch && k_split == 1 && batch >= 64;
                    assert_eq!(
                        q8_gemm_t1_dispatch(Auto, path, k_split, batch),
                        auto,
                        "auto path={path:?} k_split={k_split} batch={batch}"
                    );
                    // Env=1 (Force): opts in strided too, still subject to the
                    // k_split == 1 and batch >= 64 guards.
                    let force = k_split == 1 && batch >= 64;
                    assert_eq!(
                        q8_gemm_t1_dispatch(Force, path, k_split, batch),
                        force,
                        "force path={path:?} k_split={k_split} batch={batch}"
                    );
                }
            }
        }
        // Explicit boundary checks: batch 32/63/64, k_split 1/2/4, SoA/strided.
        assert!(!q8_gemm_t1_dispatch(Auto, WithScratch, 1, 32));
        assert!(!q8_gemm_t1_dispatch(Auto, WithScratch, 1, 63));
        assert!(q8_gemm_t1_dispatch(Auto, WithScratch, 1, 64));
        assert!(q8_gemm_t1_dispatch(Auto, WithScratch, 1, 512));
        assert!(!q8_gemm_t1_dispatch(Auto, WithScratch, 2, 512));
        assert!(!q8_gemm_t1_dispatch(Auto, WithScratch, 4, 512));
        assert!(!q8_gemm_t1_dispatch(Auto, Strided, 1, 512));
        assert!(!q8_gemm_t1_dispatch(Force, Strided, 1, 63));
        assert!(q8_gemm_t1_dispatch(Force, Strided, 1, 64));
        assert!(!q8_gemm_t1_dispatch(Force, Strided, 2, 512));
        assert!(!q8_gemm_t1_dispatch(Off, WithScratch, 1, 512));
    }

    #[test]
    fn geometry_constants_match_budget() {
        assert_eq!(T1_LDK, 72);
        assert_eq!(T1_LDS_BYTES, 36_864);
        assert_eq!(T1_WAVES, 8);
        assert_eq!(T1_WAVES_M * 64, T1_BM);
        assert_eq!(T1_WAVES_N * 32, T1_BN);
        assert_eq!(T1_WAVE_M_TILES * 16, 64);
        assert_eq!(T1_WAVE_N_TILES * 16, 32);
        assert_eq!(T1_ACC_VGPRS, 64);
    }

    #[test]
    fn dense_raster_is_bijection_and_m_groups_of_8() {
        for &(num_m, num_n) in &[
            (1usize, 10usize),
            (2, 4),
            (4, 19),
            (5, 8),
            (7, 13),
            (8, 8),
            (9, 11),
            (13, 33),
        ] {
            let total = num_m * num_n;
            let mut seen = vec![false; total];
            for b in 0..total {
                let (mt, nt) = t1_tile_coords(b, num_m, num_n, T1Raster::Dense);
                assert!(mt < num_m && nt < num_n, "oob ({mt},{nt}) b={b}");
                let lin = mt * num_n + nt;
                assert!(!seen[lin], "dup tile {lin} b={b}");
                seen[lin] = true;
            }
            assert!(seen.into_iter().all(|v| v));

            // Group invariant: within a group, gsize M tiles are walked for each n.
            let group_blocks = T1_GROUP_M * num_n;
            for g in 0..num_m.div_ceil(T1_GROUP_M) {
                let first_m = g * T1_GROUP_M;
                let gsize = T1_GROUP_M.min(num_m - first_m);
                for rem in 0..gsize * num_n {
                    let b = g * group_blocks + rem;
                    let (mt, nt) = t1_tile_coords(b, num_m, num_n, T1Raster::Dense);
                    assert_eq!(mt, first_m + rem % gsize);
                    assert_eq!(nt, rem / gsize);
                }
            }
        }
    }

    #[test]
    fn row_innermost_raster_is_bijection_and_m_inner() {
        for &(num_m, num_n) in &[(1usize, 5usize), (4, 7), (9, 13), (16, 3)] {
            let total = num_m * num_n;
            let mut seen = vec![false; total];
            for b in 0..total {
                let (mt, nt) = t1_tile_coords(b, num_m, num_n, T1Raster::RowInnermost);
                assert_eq!(mt, b % num_m);
                assert_eq!(nt, b / num_m);
                let lin = mt * num_n + nt;
                assert!(!seen[lin]);
                seen[lin] = true;
            }
            assert!(seen.into_iter().all(|v| v));
            // Consecutive blocks keep n fixed while m advances.
            if num_m >= 2 {
                let (m0, n0) = t1_tile_coords(0, num_m, num_n, T1Raster::RowInnermost);
                let (m1, n1) = t1_tile_coords(1, num_m, num_n, T1Raster::RowInnermost);
                assert_eq!(n0, n1);
                assert_eq!(m1, m0 + 1);
            }
        }
    }

    #[test]
    fn output_epilogue_covers_128x128_tile_exactly_once() {
        let mut seen = vec![0u16; T1_BM * T1_BN];
        for wave in 0..T1_WAVES {
            for lane in 0..32 {
                for i in 0..T1_WAVE_M_TILES {
                    for j in 0..T1_WAVE_N_TILES {
                        for e in 0..8 {
                            let (m, n) = t1_output_coords(wave, lane, i, j, e);
                            assert!(m < T1_BM && n < T1_BN, "oob ({m},{n})");
                            seen[m * T1_BN + n] += 1;
                        }
                    }
                }
            }
        }
        assert!(
            seen.iter().all(|&c| c == 1),
            "epilogue mapping not bijective"
        );
    }

    #[test]
    fn wmma_d_row_row_pairs_are_plus8() {
        for hi in 0..2 {
            let mut rows: Vec<usize> = (0..8).map(|e| wmma_d_row_t1(e, hi)).collect();
            rows.sort_unstable();
            assert_eq!(rows, (0..16).filter(|r| r % 2 == hi).collect::<Vec<_>>());
        }
        for hi in 0..2 {
            for e in 0..4 {
                assert_eq!(wmma_d_row_t1(e + 4, hi), wmma_d_row_t1(e, hi) + 8);
            }
        }
    }

    #[test]
    fn gate_up_pair_permutation_is_bijection_and_glues_rows() {
        for rows in [8usize, 16, 24, 64, 256, 2048] {
            let total = 2 * rows;
            let mut seen = vec![false; total];
            for feature in 0..rows {
                let up = gate_up_pair_slot(false, feature);
                let gate = gate_up_pair_slot(true, feature);
                assert_eq!(gate, up + 8);
                assert_eq!(
                    up / 16,
                    gate / 16,
                    "gate/up pair must share a 16-row N tile"
                );
                for slot in [up, gate] {
                    assert!(slot < total);
                    assert!(!seen[slot], "duplicate slot {slot}");
                    seen[slot] = true;
                    let (is_gate, f) = gate_up_pair_decode(slot);
                    assert_eq!(f, feature);
                    assert_eq!(is_gate, slot == gate);
                }
            }
            assert!(seen.into_iter().all(|v| v));
            // Every 16-row block holds 8 up rows then 8 gate rows.
            let block_seen: Vec<(bool, usize)> = (0..16).map(gate_up_pair_decode).collect();
            for (sub, &(is_gate, f)) in block_seen.iter().enumerate() {
                assert_eq!(is_gate, sub >= 8);
                assert_eq!(f, sub % 8);
            }
            assert_eq!(gate_up_pair_decode(16), (false, 8));
            assert_eq!(gate_up_pair_decode(24), (true, 8));
            // GLU pairs land in accumulator VGPR pairs (e, e+4) per lane.
            for e in 0..4 {
                let (lo, hi_e) = gate_up_vgpr_pair(e);
                assert_eq!(hi_e, lo + 4);
            }
        }
    }

    #[test]
    fn x_f32_staged_load_covers_128x64() {
        let mut seen = vec![false; T1_BM * T1_BK];
        for tid in 0..T1_THREADS {
            for i in 0..4 {
                let (row, k) = t1_x_f32_load_slot(tid, i);
                let (srow, sk) = t1_x_f32_store_slot(tid, i);
                assert_eq!((row, k), (srow, sk));
                assert!(row < T1_BM && k % 8 == 0 && k + 8 <= T1_BK);
                for kk in k..k + 8 {
                    let idx = row * T1_BK + kk;
                    assert!(!seen[idx], "dup ({row},{kk})");
                    seen[idx] = true;
                }
            }
        }
        assert!(seen.into_iter().all(|v| v));
    }

    #[test]
    fn weight_q8_staged_load_covers_128x64() {
        let cols = 2048usize;
        let qs_row_stride_u32 = (cols / 4).max(16);
        let scales_per_row_u32 = cols / 32 / 2;
        let scales_per_row_f16 = scales_per_row_u32 * 2;
        for &k0 in &[0usize, 64, 256] {
            let mut qs_seen = vec![false; T1_BN * (T1_BK / 4)];
            let mut scale_hits = vec![0u8; T1_BN * 2];
            for tid in 0..T1_THREADS {
                for i in 0..4 {
                    let (row, qs_word0, scale_f16) =
                        t1_w_q8_load_slot(tid, i, T1_BN, k0, qs_row_stride_u32, scales_per_row_f16);
                    let (srow, sk) = t1_w_q8_store_slot(tid, i);
                    assert_eq!(row, srow);
                    assert_eq!(sk, 8 * (tid & 7));
                    assert!(row < T1_BN && sk + 8 <= T1_BK);
                    let grow = T1_BN + row;
                    assert_eq!(
                        qs_word0,
                        grow * qs_row_stride_u32 + (k0 >> 2) + 2 * (tid & 7)
                    );
                    assert!(qs_word0 + 1 < (grow + 1) * qs_row_stride_u32);
                    // 8 int8 per uint2 -> two consecutive u32 words of the 16-word K tile.
                    for w in 0..2 {
                        let idx = row * (T1_BK / 4) + 2 * (tid & 7) + w;
                        assert!(!qs_seen[idx], "dup qs word ({row},{idx})");
                        qs_seen[idx] = true;
                    }
                    // Each 32-element block scale is broadcast to the 4 sq lanes of its half.
                    let blk_in = (tid & 7) >> 2;
                    assert_eq!(scale_f16, grow * scales_per_row_f16 + (k0 >> 5) + blk_in);
                    scale_hits[row * 2 + blk_in] += 1;
                }
            }
            assert!(qs_seen.into_iter().all(|v| v));
            assert!(
                scale_hits.into_iter().all(|c| c == 4),
                "each row/blk32 scale must be loaded by 4 lanes"
            );
        }
    }

    #[test]
    fn x_q8_staged_load_covers_128x64_and_matches_quantize_layout() {
        for &cols in &[64usize, 5376] {
            let bpr = cols / 32;
            for &k0 in &[0usize, 64, 512] {
                for &m0 in &[0usize, 128] {
                    let mut seen = vec![false; T1_BM * T1_BK];
                    for tid in 0..T1_THREADS {
                        let (row_abs, word_off, scale_idx) = t1_x_q8_load_slot(tid, m0, k0, cols);
                        assert_eq!(row_abs, m0 + (tid >> 1));
                        let blk = (k0 >> 5) + (tid & 1);
                        assert_eq!(word_off, (row_abs * bpr + blk) * 8);
                        assert_eq!(scale_idx, row_abs * bpr + blk);
                        // Every source word maps to the LDS slot [row, lds_k..lds_k+32).
                        let (row_in_tile, lds_k) = t1_x_q8_store_slot(tid);
                        assert_eq!(row_in_tile, tid >> 1);
                        assert_eq!(lds_k, (tid & 1) * 32);
                        assert!(row_in_tile < T1_BM && lds_k + 32 <= T1_BK);
                        // quantize_f32_to_q8_1 pack: q[e] -> word (e/4), byte (e%4).
                        for k_in_blk in 0..32 {
                            let (w, byte_shift) = xq8_block_word_byte(k_in_blk);
                            assert_eq!(w * 4 + (byte_shift as usize) / 8, k_in_blk);
                            let _ = word_off + w;
                            let k_in_tile = lds_k + k_in_blk;
                            let idx = row_in_tile * T1_BK + k_in_tile;
                            assert!(!seen[idx], "dup ({row_in_tile},{k_in_tile})");
                            seen[idx] = true;
                        }
                    }
                    assert!(seen.into_iter().all(|v| v), "x_q8 tile not covered");
                }
            }
        }
    }

    /// Split-K shapes from the W4/W5 gemma microbench with the baseline
    /// `pick_gemm_ksplit` result (gfx11 Wave32, 64 KiB LDS, lenient scratch).
    const SPLIT_SHAPES: &[(usize, usize, usize, u32)] = &[
        (32, 8192, 5376, 2),
        (100, 300, 5376, 4),
        (100, 2048, 5376, 4),
        (191, 2048, 5376, 4),
        (192, 2048, 5376, 4),
        (512, 260, 8192, 4),
        (512, 1536, 4096, 4),
        (512, 1664, 4096, 2),
        (512, 2048, 4096, 2),
        (512, 2048, 5376, 2),
        (512, 2048, 8192, 2),
        (512, 2048, 21504, 2),
        (100, 5376, 21504, 2),
        (192, 5376, 21504, 2),
        (32, 5376, 21504, 4),
        (100, 4096, 5376, 2),
        (191, 5376, 21504, 1),
    ];

    fn baseline_geom_gfx1151(batch: usize, rows: usize, cols: usize) -> Q8GemmBaselineGeom {
        q8_gemm_baseline_geom(batch, rows, cols, true, false, 64 * 1024)
    }

    #[test]
    fn baseline_geom_matches_pick_gemm_ksplit_on_split_shapes() {
        for &(m, n, k, expected) in SPLIT_SHAPES {
            let geom = baseline_geom_gfx1151(m, n, k);
            assert_eq!(geom.k_unit, if geom.use_bk64 { 64 } else { 32 });
            assert_eq!(geom.k_units, k / geom.k_unit);
            let partial_len = m * n * 4;
            let k_split = crate::kernels::gemm::pick_gemm_ksplit_elems(
                Some(partial_len),
                geom.m_tiles,
                geom.n_tiles,
                geom.k_units,
                m,
                n,
                k,
            );
            assert_eq!(
                k_split,
                expected,
                "M={m} N={n} K={k} geom={geom:?} tiles={}",
                geom.m_tiles * geom.n_tiles
            );
        }
    }

    #[test]
    fn split_plan_covers_full_k_without_overlap_and_matches_baseline() {
        for &(m, n, k, k_split) in SPLIT_SHAPES {
            let geom = baseline_geom_gfx1151(m, n, k);
            let Some(plan) = q8_gemm_t1_split_plan(k_split, k, geom.k_unit) else {
                // Only the parity-representable split shapes should have a plan;
                // split shapes here all land on multiples of 64.
                assert_eq!(k_split, 1, "M={m} N={n} K={k} k_split={k_split}");
                continue;
            };
            assert_eq!(plan.k_split, k_split);
            assert_eq!(plan.ranges.len() as u32, k_split);
            assert!(plan.k_step.is_multiple_of(T1_BK));
            assert!(plan.k_step > 0);

            // Independent baseline partition in K elements.
            let k_tiles = k / geom.k_unit;
            let chunk = k_tiles.div_ceil(k_split as usize);
            let baseline_step = chunk * geom.k_unit;

            // Coverage: contiguous, non-overlapping, union == [0, k).
            let mut cursor = 0usize;
            let mut covered = 0usize;
            for (s, &(begin, end)) in plan.ranges.iter().enumerate() {
                assert_eq!(begin, cursor, "gap/overlap at split {s} M={m} N={n} K={k}");
                assert!(end > begin, "empty split {s}");
                assert_eq!(begin % T1_BK, 0, "begin not T1 tile aligned");
                assert_eq!(end % T1_BK, 0, "end not T1 tile aligned");
                assert_eq!(begin, s * baseline_step, "begin != baseline partition");
                assert_eq!(
                    end,
                    ((s + 1) * baseline_step).min(k),
                    "end != baseline partition"
                );
                assert_eq!(end - begin, (end - begin) / T1_BK * T1_BK);
                covered += end - begin;
                cursor = end;
            }
            assert_eq!(cursor, k);
            assert_eq!(covered, k, "ranges must cover full K exactly once");
            assert_eq!(plan.k_step, baseline_step);
        }
    }

    #[test]
    fn split_plan_rejects_unrepresentable_boundaries_and_empty_splits() {
        // 128x128 BK32 baseline: 4160/32 = 130 k-tiles, chunk 65 -> 2080 K
        // per split, not a multiple of the T1 BK=64.
        assert_eq!(q8_gemm_t1_split_plan(2, 4160, 32), None);
        // 4-way on 130 k-tiles: chunk 33 -> 1056 K, not a multiple of 64.
        assert_eq!(q8_gemm_t1_split_plan(4, 4160, 32), None);
        // 64x128 BK64 baseline: 4160/64 = 65 k-tiles, chunk 33 -> 2112 K
        // (33 x 64) with a shorter tail split, both T1-aligned.
        let plan = q8_gemm_t1_split_plan(2, 4160, 64).expect("bk64 tail should be representable");
        assert_eq!(plan.k_step, 2112);
        assert_eq!(plan.ranges, vec![(0, 2112), (2112, 4160)]);
        // Empty last split -> fallback.
        assert_eq!(q8_gemm_t1_split_plan(4, 192, 64), None);
        // Non-split, zero cols, unknown k_unit, cols not a k-unit multiple.
        assert_eq!(q8_gemm_t1_split_plan(1, 4096, 32), None);
        assert_eq!(q8_gemm_t1_split_plan(2, 0, 32), None);
        assert_eq!(q8_gemm_t1_split_plan(2, 4096, 16), None);
        assert_eq!(q8_gemm_t1_split_plan(2, 4128, 64), None);
        // Plain 2-way on k_tiles=128 (BK32) -> 2048 K each.
        let plan = q8_gemm_t1_split_plan(2, 4096, 32).unwrap();
        assert_eq!(plan.ranges, vec![(0, 2048), (2048, 4096)]);
    }

    #[test]
    fn q8_gemm_t1_split_dispatch_gate_matrix() {
        use Q8GemmT1Mode::{Auto, Force, Off};
        use Q8GemmT1Path::{Strided, WithScratch};
        for &batch in &[32usize, 63, 64, 100, 512] {
            for &k_split in &[1u32, 2, 3, 4] {
                for &t1_tiles in &[3usize, 12, 16, 24, 32, 64] {
                    for &path in &[WithScratch, Strided] {
                        assert!(!q8_gemm_t1_split_dispatch(
                            Off, path, k_split, batch, t1_tiles
                        ));
                        let auto = path == WithScratch
                            && k_split >= 2
                            && batch >= Q8_GEMM_T1_MIN_BATCH
                            && t1_tiles * k_split as usize >= Q8_GEMM_T1_MIN_SPLIT_BLOCKS;
                        assert_eq!(
                            q8_gemm_t1_split_dispatch(Auto, path, k_split, batch, t1_tiles),
                            auto,
                            "auto path={path:?} k={k_split} batch={batch} tiles={t1_tiles}"
                        );
                        let force = k_split >= 2
                            && batch >= Q8_GEMM_T1_MIN_BATCH
                            && t1_tiles * k_split as usize >= Q8_GEMM_T1_MIN_SPLIT_BLOCKS;
                        assert_eq!(
                            q8_gemm_t1_split_dispatch(Force, path, k_split, batch, t1_tiles),
                            force,
                            "force path={path:?} k={k_split} batch={batch} tiles={t1_tiles}"
                        );
                    }
                }
            }
        }
        // Real split shapes: default-on for the good ones, gated off for the
        // small-grid and small-batch tails.
        for &(m, n, k, k_split) in SPLIT_SHAPES {
            if k_split < 2 {
                continue;
            }
            let geom = baseline_geom_gfx1151(m, n, k);
            let t1_tiles = t1_grid_blocks(m, n);
            let on = q8_gemm_t1_split_dispatch(Auto, WithScratch, k_split, m, t1_tiles);
            // 100x300x5376: 1x3 tiles x 4-way = 12 blocks < 48 -> off.
            // 32x8192x5376 / 32x5376x21504: batch 32 < 64 -> off.
            let expected = m >= Q8_GEMM_T1_MIN_BATCH
                && t1_tiles * k_split as usize >= Q8_GEMM_T1_MIN_SPLIT_BLOCKS;
            assert_eq!(on, expected, "M={m} N={n} K={k} geom={geom:?}");
            assert!(
                q8_gemm_t1_split_plan(k_split, k, geom.k_unit).is_some(),
                "split shapes must be parity-representable: M={m} N={n} K={k}"
            );
        }
        assert!(!q8_gemm_t1_split_dispatch(Auto, WithScratch, 4, 100, 3));
        assert!(!q8_gemm_t1_split_dispatch(Auto, WithScratch, 4, 100, 11));
        assert!(q8_gemm_t1_split_dispatch(Auto, WithScratch, 4, 100, 12));
        assert!(!q8_gemm_t1_split_dispatch(Auto, WithScratch, 2, 63, 64));
        assert!(q8_gemm_t1_split_dispatch(Auto, WithScratch, 2, 64, 24));
        assert!(!q8_gemm_t1_split_dispatch(Auto, WithScratch, 2, 64, 23));
        assert!(!q8_gemm_t1_split_dispatch(Auto, WithScratch, 1, 512, 64));
        assert!(!q8_gemm_t1_split_dispatch(Auto, Strided, 2, 512, 64));
        assert!(q8_gemm_t1_split_dispatch(Force, Strided, 2, 512, 64));
    }

    #[test]
    fn reduce_input_layout_matches_split_ranges_and_order() {
        // Simulate the partial scratch write and reduce for a scalar output
        // element. Each partial split accumulates its K range in ascending
        // order; the shared reduce kernel sums partial[k * tot + idx] in split
        // order. Baseline split-K uses the same ranges and order, so the bits
        // must match exactly.
        let (batch, rows) = (3usize, 5usize);
        let tot = batch * rows;
        let (cols, k_unit, k_split) = (5376usize, 64usize, 4u32);
        let plan = q8_gemm_t1_split_plan(k_split, cols, k_unit).unwrap();
        let geom = baseline_geom_gfx1151(100, 2048, cols);
        let k_tiles = cols / geom.k_unit;
        let chunk = k_tiles.div_ceil(k_split as usize);
        let ks = k_split as usize;

        // A K-dependent term whose addition order is observable in f32.
        let f = |k: usize| 1.0f32 + (k as f32) * 1e-3f32;
        let sum_range = |ranges: &[(usize, usize)]| -> Vec<f32> {
            ranges
                .iter()
                .map(|&(b, e)| {
                    let mut acc = 0.0f32;
                    for k in b..e {
                        acc += f(k);
                    }
                    acc
                })
                .collect()
        };
        let partials_t1 = sum_range(&plan.ranges);
        let baseline_ranges: Vec<(usize, usize)> = (0..ks)
            .map(|s| {
                (
                    s * chunk * geom.k_unit,
                    ((s + 1) * chunk * geom.k_unit).min(cols),
                )
            })
            .collect();
        let partials_base = sum_range(&baseline_ranges);
        assert_eq!(partials_t1, partials_base, "partial f32 bits must match");

        // Write partials with the kernel layout partial[s * tot + idx] and
        // run the reduce kernel's inner loop (unrolled in split order).
        let mut scratch = vec![f32::NAN; ks * tot];
        for idx in 0..tot {
            for (s, &val) in partials_t1.iter().enumerate() {
                let pos = s * tot + idx;
                assert!(scratch[pos].is_nan(), "duplicate partial slot {pos}");
                scratch[pos] = val;
            }
        }
        assert!(scratch.iter().all(|v| !v.is_nan()));
        let mut reduced = Vec::with_capacity(tot);
        for idx in 0..tot {
            let mut sum = 0.0f32;
            for s in 0..ks {
                sum += scratch[s * tot + idx];
            }
            reduced.push(sum);
        }
        let expected: Vec<f32> = (0..tot)
            .map(|_| {
                let mut sum = 0.0f32;
                for &partial in &partials_base {
                    sum += partial;
                }
                sum
            })
            .collect();
        assert_eq!(
            reduced.iter().map(|v| v.to_bits()).collect::<Vec<_>>(),
            expected.iter().map(|v| v.to_bits()).collect::<Vec<_>>(),
            "reduce order must match baseline split-K"
        );
        // Layout is dense and unique across all splits.
        let unique: std::collections::HashSet<usize> = (0..ks)
            .flat_map(|s| (0..tot).map(move |idx| s * tot + idx))
            .collect();
        assert_eq!(unique.len(), ks * tot);
    }
}
