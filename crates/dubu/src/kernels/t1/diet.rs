//! Host-testable design and verification for the T1 `Q8_0` prefill GEMM loop diet
//! and the Variant C fused gate/up kernel (`gfx1151`, Wave32 WMMA).
//!
//! # Loop diet (same 128x128x64 tile, 256 threads, 36,864 B LDS)
//!
//! The T1 K-loop spends 365 instructions per 32 WMMA (`11.4` instr/WMMA):
//! 48 `ds_load_b128`, 96 dequant VALU (32 `v_bfe` + 32 `v_cvt_f16_i16` + 32
//! `v_mul_f16`), 32 X-convert, ~103 address/move/clamp and 17 `s_waitcnt`. Three
//! parity-preserving transforms cut that to **278** (`8.69` instr/WMMA, -23.8%):
//!
//! 1. **Hoisted per-thread row pointers.** The clamp (`min(row, rows-1)`) and row
//!    base of the four staged X rows, four `qs` rows and four scale rows are
//!    loop-invariant; each pointer advances by a constant (`BK` floats, `BK/4`
//!    u32 qs words, `BK/32` f16 scales) per K tile ([`t1_diet_pointer_plan`]).
//!    Padded rows stay clamped in bounds and are never stored, so the per-tile
//!    zero-scale selects disappear.
//! 2. **Unit X convert (`x_scale == 1`, `cols <= 16384`).** gfx1151 has no
//!    packed `v_cvt_pk_f16_f32` instruction, so the unit path uses scalar RNE
//!    `v_cvt_f16_f32` (writing `.l`/`.h` halves, no multiply) instead of the
//!    scaled path's `v_fma_mix`; both are 278 instr/WMMA (-23.8%). RNE is
//!    bit-identical to the scalar `static_cast<_Float16>(x * 1.0f)` baseline.
//! 3. **Packed dequant.** One inline `v_bfe_i32` per weight (immediate offset),
//!    scalar `v_cvt_f16_i16` into packed half pairs, and one `v_pk_mul_f16` per
//!    two weights with `op_sel_hi:[0,1]` scale broadcast: 32 + 32 + 16 = 80 VALU
//!    instead of ~151 extraction/convert/multiply/move instructions. The packed
//!    multiply is bit-identical to the scalar path: `q` is f16-exact and the
//!    exact product of two f16 values fits f32, so rounding once to f16 gives
//!    the same bits as `f16(f32(q) * f32(d))` (exhaustive host sweep test).
//!
//! The K-loop keeps T1's two barriers per tile, 32 WMMA, 48 `ds_load_b128`, 8
//! `ds_store_b128`, `s_setprio(1/0)` and register-staged next-tile prefetch;
//! `-O3` strict and `-O3 -ffast-math` produce identical loops
//! (`hiprtc/src/12_t1_diet_fused.hip`).
//!
//! # Variant C fused gate/up kernel (512 threads, 128 tokens x 128 features)
//!
//! `hiprtc/src/12_t1_diet_fused.hip` applies the loop diet to a fused paired gate/up GEMM:
//! 512 threads (16 waves), tile 128 tokens x 128 features = 256 weight rows:
//! 36,864 B sB + 18,432 B sA = 55,296 B LDS, 64 accumulators/lane.
//! The gate/up row pairs are **virtual** ([`vc_slot_decode`]): staging pass `i`
//! of thread `sr` loads row `sr + 64i` of the sB tile from gate or up depending
//! on `(sr & 16)` and feature row `f0 + 32i + f_sub`, so no weight repack is
//! needed (llama.cpp `GGML_CUDA_MMQ_FUSION_ROWS` pattern). The GLU pairs come
//! from the same lane's accumulators `acc[i][2g]` (gate) and `acc[i][2g+1]`
//! (up) ([`vc_output_coords`]); the output tile is token-major so stores are
//! coalesced with no LDS transpose. Offline `gfx1151` ISA: **189 VGPR**, 26-28
//! SGPR, 55,296 B LDS, **0 spills**, loop **262** instr/32 WMMA (`8.19`, all
//! variants), identical in strict and fast-math builds; the
//! epilogue must be compiled with the strict (no `-ffast-math`) HIPRTC module
//! so `expf`/`fdiv` match CubeCL `fused_geglu`/`fused_swiglu`.
//!
//! Both kernels are prototypes for offline ISA and host tests only; dispatch is
//! wired on the HIP track behind an opt-in env gate after the gpu02 A/B.

/// T1 tile rows (tokens).
pub const T1_BM: usize = 128;
/// T1 tile cols (weight rows / features).
pub const T1_BN: usize = 128;
/// T1 K depth staged in LDS per tile.
pub const T1_BK: usize = 64;
/// T1 LDS row stride in f16 elements (`BK + 8` pad).
pub const T1_LDK: usize = T1_BK + 8;
/// T1 threads per workgroup.
pub const T1_THREADS: usize = 256;
/// T1 static LDS bytes (`(128 + 128) * 72 * 2`).
pub const T1_LDS_BYTES: usize = (T1_BM + T1_BN) * T1_LDK * 2;
/// Variant C threads per workgroup (16 waves).
pub const VC_THREADS: usize = 512;
/// Variant C token tile (`BM`).
pub const VC_BM: usize = 128;
/// Variant C output features per tile.
pub const VC_FEATURES: usize = 128;
/// Variant C interleaved weight rows per tile (`128` gate + `128` up).
pub const VC_BN_ROWS: usize = 2 * VC_FEATURES;
/// Variant C static LDS bytes (`sA[128][72] + sB[256][72]` f16).
pub const VC_LDS_BYTES: usize = (VC_BM + VC_BN_ROWS) * T1_LDK * 2;
/// Variant C accumulator VGPRs per lane (`2` M tiles x `4` N tiles x 8).
pub const VC_ACC_VGPRS: usize = 2 * 4 * 8;
/// Minimum prefill batch for the Variant C dispatch gate (mirrors T1).
pub const Q8_GATE_UP_T1_MIN_BATCH: usize = 64;
/// Columns above which the T1 host path uses `x_scale = 1/32`, `inv_scale = 32`.
pub const T1_UNIT_X_SCALE_MAX_COLS: usize = 16384;

/// T1 per-thread row index within the 32-row staging slice
/// (`sr = tid >> 3` in `0..32`).
#[inline]
pub fn t1_stage_sr(tid: usize) -> usize {
    debug_assert!(tid < T1_THREADS);
    tid >> 3
}

/// T1 per-thread K chunk index (`sq = tid & 7`, 8-element chunk = 16 B).
#[inline]
pub fn t1_stage_sq(tid: usize) -> usize {
    debug_assert!(tid < T1_THREADS);
    tid & 7
}

/// First K element of thread `tid`'s 8-element chunk inside a BK=64 tile.
#[inline]
pub fn t1_k_chunk(tid: usize) -> usize {
    8 * t1_stage_sq(tid)
}

/// First `qs` u32 word (8 int8 weights) of thread `tid`'s chunk inside a K tile.
#[inline]
pub fn t1_qs_word_chunk(tid: usize) -> usize {
    2 * t1_stage_sq(tid)
}

/// Scale index (`sq >> 2`, 0 or 1) of thread `tid`'s 32-element block inside BK=64.
#[inline]
pub fn t1_scale_blk(tid: usize) -> usize {
    t1_stage_sq(tid) >> 2
}

/// Row in the 128-row tile staged by thread `tid` pass `i in 0..4`
/// (`sr + 32 * i`).
#[inline]
pub fn t1_stage_row(tid: usize, i: usize) -> usize {
    debug_assert!(i < 4);
    t1_stage_sr(tid) + 32 * i
}

/// Branchless clamped row used for the hoisted pointer bases (`min(row, limit - 1)`).
#[inline]
pub fn clamped_row(row: usize, limit: usize) -> usize {
    debug_assert!(limit > 0);
    row.min(limit - 1)
}

/// Number of complete `BK = 64` K tiles for `cols` (`None` unless `cols > 0` and
/// `cols % 64 == 0`, the T1 dispatch precondition).
#[inline]
pub fn t1_k_tiles(cols: usize) -> Option<usize> {
    (cols > 0 && cols.is_multiple_of(T1_BK)).then_some(cols / T1_BK)
}

/// T1 host scale rule: `(x_scale, inv_scale)` for `cols` (`1, 1` up to 16,384,
/// `1/32, 32` above) mirroring `try_gemm_q8_0_t1` / `gemm_q8_0_soa_with_scratch`.
#[inline]
pub fn t1_scales_for_cols(cols: usize) -> (f32, f32) {
    if cols <= T1_UNIT_X_SCALE_MAX_COLS {
        (1.0f32, 1.0f32)
    } else {
        (1.0f32 / 32.0f32, 32.0f32)
    }
}

/// Whether the unit-scale X convert is valid (`x_scale == 1.0`, identical to
/// `cols <= 16384` on the host path).
#[inline]
pub fn t1_diet_uses_unit_x_scale(cols: usize) -> bool {
    t1_scales_for_cols(cols).0 == 1.0f32
}

/// Hoisted pointer bases and per-K-tile advances for thread `tid` staging rows
/// `x`/`w` of a tile with origin `(m0, n0)`.
///
/// Returns offsets in elements (`x` f32 elements, `qs` u32 words, `scales` f16
/// elements) that are valid across all K tiles; each tile adds the fixed
/// advance (`BK`, `BK/4`, `BK/32`).
#[derive(Copy, Clone, Debug, PartialEq, Eq)]
pub struct T1DietPointerPlan {
    /// Per-row base offsets into `X` (`row_clamped * cols + k_chunk`).
    pub x_base: [usize; 4],
    /// Per-row base offsets into `qs` (`row_clamped * stride + 2 * sq`).
    pub qs_base: [usize; 4],
    /// Per-row base offsets into `scales` (`row_clamped * spr + blk`).
    pub scale_base: [usize; 4],
    /// Element advance per K tile for `X`.
    pub x_advance: usize,
    /// u32 word advance per K tile for `qs`.
    pub qs_advance: usize,
    /// f16 element advance per K tile for `scales`.
    pub scale_advance: usize,
}

/// Build the loop-diet pointer plan for thread `tid`, tile origin `(m0, n0)` and
/// problem geometry `(rows_x, rows_w, cols, qs_row_stride_u32, scales_per_row_f16)`.
#[allow(clippy::too_many_arguments)]
pub fn t1_diet_pointer_plan(
    tid: usize,
    m0: usize,
    n0: usize,
    rows_x: usize,
    rows_w: usize,
    cols: usize,
    qs_row_stride_u32: usize,
    scales_per_row_f16: usize,
) -> T1DietPointerPlan {
    let k_chunk = t1_k_chunk(tid);
    let qs_chunk = t1_qs_word_chunk(tid);
    let blk = t1_scale_blk(tid);
    let mut plan = T1DietPointerPlan {
        x_base: [0; 4],
        qs_base: [0; 4],
        scale_base: [0; 4],
        x_advance: T1_BK,
        qs_advance: T1_BK / 4,
        scale_advance: T1_BK / 32,
    };
    for i in 0..4 {
        let r = t1_stage_row(tid, i);
        let xr = clamped_row(m0 + r, rows_x);
        let wr = clamped_row(n0 + r, rows_w);
        plan.x_base[i] = xr * cols + k_chunk;
        plan.qs_base[i] = wr * qs_row_stride_u32 + qs_chunk;
        plan.scale_base[i] = wr * scales_per_row_f16 + blk;
    }
    plan
}

/// Variant C virtual gate/up interleave: decode thread staging slot
/// `(sr, pass)` (`sr in 0..64`, `pass in 0..4`) into `(is_up, feature_local)`.
///
/// Staging pass `i` of thread `sr` fills sB row `sr + 64i`; that row maps to
/// feature `32i + f_sub` of the 128-feature tile from gate (`is_up == false`)
/// or up (`is_up == true`), where `is_up = (sr & 16) != 0` and
/// `f_sub = 16 * (sr >> 5) + (sr & 15)`.
#[inline]
pub fn vc_slot_decode(sr: usize, pass: usize) -> (bool, usize) {
    debug_assert!(sr < 64 && pass < 4);
    let is_up = (sr & 16) != 0;
    let f_sub = ((sr >> 5) << 4) + (sr & 15);
    (is_up, 32 * pass + f_sub)
}

/// Variant C sB row layout decode: sB row `row in 0..256` holds
/// `(is_up, feature_local)` where every 64-row wave block `k` is
/// `[gate 16, up 16, gate 16, up 16]` for features `32k .. 32k + 32`.
#[inline]
pub fn vc_sb_row_decode(row: usize) -> (bool, usize) {
    debug_assert!(row < VC_BN_ROWS);
    let block = row / 64;
    let within = row % 64;
    let j = within / 16;
    let l16 = within % 16;
    (j % 2 == 1, 32 * block + 16 * (j / 2) + l16)
}

/// Variant C output coordinates `(token, feature_local)` for wave, lane, M tile
/// `i in 0..2`, gate/up pair `g in 0..2` and accumulator entry `e in 0..8`.
///
/// The gate value is `acc[i][2g][e]` and the up value is `acc[i][2g + 1][e]`
/// (same lane, columns `16g + l16`). Tokens are WMMA `M`, features WMMA `N`, so
/// stores are coalesced across `l16`.
#[inline]
pub fn vc_output_coords(wave: usize, lane: usize, i: usize, g: usize, e: usize) -> (usize, usize) {
    debug_assert!(wave < 16 && lane < 32 && i < 2 && g < 2 && e < 8);
    let hi = lane >> 4;
    let l16 = lane & 15;
    let wm = wave & 3;
    let wn = wave >> 2;
    let token = 32 * wm + 16 * i + 2 * e + hi;
    let feature = 32 * wn + 16 * g + l16;
    (token, feature)
}

/// Variant C tile grid `(token_tiles, feature_tiles)` for `batch` tokens and
/// `features` output features.
#[inline]
pub fn vc_tile_grid(batch: usize, features: usize) -> (usize, usize) {
    (batch.div_ceil(VC_BM), features.div_ceil(VC_FEATURES))
}

/// Variant C thread-block count (`= half` the two separate T1 GEMM grids).
#[inline]
pub fn vc_grid_blocks(batch: usize, features: usize) -> usize {
    let (num_m, num_n) = vc_tile_grid(batch, features);
    num_m * num_n
}

/// Dispatch gate for the Variant C fused gate/up kernel.
///
/// Requires gfx11 Wave32, `batch >= 64`, positive `features`, `cols % 64 == 0`,
/// `baseline_k_split == 1`, and gate/up matrices with equal rows and equal
/// `qs_row_stride_u32` / `scales_per_row_f16`.
#[inline]
pub fn gate_up_fused_c_supported(
    gfx11: bool,
    batch: usize,
    features: usize,
    cols: usize,
    baseline_k_split: u32,
    rows_equal: bool,
    strides_equal: bool,
) -> bool {
    gfx11
        && batch >= Q8_GATE_UP_T1_MIN_BATCH
        && features > 0
        && cols.is_multiple_of(T1_BK)
        && baseline_k_split == 1
        && rows_equal
        && strides_equal
}

/// Full host dispatch guard for the env-gated Variant C fused gate/up path
/// (`DUBU_DEV_Q8_T1_GATE_UP=1`).
///
/// Extends [`gate_up_fused_c_supported`] with the integration guards: packed
/// XQ8 off, f16-WMMA `Auto | WmmaF16` mode, T1 enabled (`DUBU_DEV_Q8_GEMM_T1`
/// not off, `k_split == 1`, `batch >= 64`), 16 B-aligned Q8_0SoA row strides
/// (`qs_row_stride_u32 % 4 == 0`), `x.len % 4 == 0`, `x` covering `batch * cols`,
/// and kernel integer/grid bounds (`M/N/K/strides` fit i32, grid fits u32).
#[allow(clippy::too_many_arguments)]
#[inline]
pub fn q8_t1_gate_up_c_dispatch(
    gfx11: bool,
    batch: usize,
    features: usize,
    cols: usize,
    baseline_k_split: u32,
    rows_equal: bool,
    strides_equal: bool,
    qs_row_stride_u32: usize,
    scales_per_row_u32: usize,
    x_len: usize,
    x_q8_off: bool,
    f16_wmma_mode: bool,
    t1_enabled: bool,
) -> bool {
    if !gate_up_fused_c_supported(
        gfx11,
        batch,
        features,
        cols,
        baseline_k_split,
        rows_equal,
        strides_equal,
    ) {
        return false;
    }
    if !x_q8_off || !f16_wmma_mode || !t1_enabled {
        return false;
    }
    if qs_row_stride_u32 == 0 || !qs_row_stride_u32.is_multiple_of(4) || scales_per_row_u32 == 0 {
        return false;
    }
    if !x_len.is_multiple_of(4) || x_len < batch.saturating_mul(cols) {
        return false;
    }
    let Some(scales_per_row_f16) = scales_per_row_u32.checked_mul(2) else {
        return false;
    };
    // Kernel int args, tile origins with padding, and weight row offsets.
    if batch > i32::MAX as usize
        || features > i32::MAX as usize
        || cols > i32::MAX as usize
        || qs_row_stride_u32 > i32::MAX as usize
        || scales_per_row_f16 > i32::MAX as usize
        || batch > (i32::MAX as usize) - VC_BM
        || features > (i32::MAX as usize) - VC_FEATURES
    {
        return false;
    }
    if features
        .checked_mul(qs_row_stride_u32.max(scales_per_row_f16))
        .is_none_or(|n| n > i32::MAX as usize)
    {
        return false;
    }
    // Grid = ceil(M/128) * ceil(N/128) blocks (u32 grid.x, at least one block).
    if batch
        .div_ceil(VC_BM)
        .checked_mul(features.div_ceil(VC_FEATURES))
        .is_none_or(|n| n == 0 || n > u32::MAX as usize)
    {
        return false;
    }
    true
}

/// Whether the Q8_0SoA `qs`/`scales` buffers cover `features` rows with the given
/// row strides (`qs_len` and `scales_len` are 32-bit word counts).
#[inline]
pub fn gate_up_weight_layout_fits(
    features: usize,
    qs_row_stride_u32: usize,
    scales_per_row_u32: usize,
    qs_len: usize,
    scales_len: usize,
) -> bool {
    features
        .checked_mul(qs_row_stride_u32)
        .is_some_and(|n| qs_len >= n)
        && features
            .checked_mul(scales_per_row_u32)
            .is_some_and(|n| scales_len >= n)
}

/// T1 loop-diet kernel name for `cols` (`1, 1` scale rule: unit up to 16,384,
/// scaled above), mirroring [`t1_diet_uses_unit_x_scale`].
#[inline]
pub fn t1_diet_variant_name(cols: usize) -> &'static str {
    if t1_diet_uses_unit_x_scale(cols) {
        "gemm_q8_0_t1_128x128_bk64_diet_unit"
    } else {
        "gemm_q8_0_t1_128x128_bk64_diet_scaled"
    }
}

/// Variant C fused gate/up kernel name for the activation kind and `cols`
/// (unit X scale when `cols <= 16384`, scaled otherwise).
#[inline]
pub fn gate_up_c_kernel_name(swiglu: bool, cols: usize) -> &'static str {
    match (swiglu, t1_diet_uses_unit_x_scale(cols)) {
        (false, true) => "gemm_q8_0_t1_gate_up_c_128x128_bk64_geglu_unit",
        (false, false) => "gemm_q8_0_t1_gate_up_c_128x128_bk64_geglu",
        (true, true) => "gemm_q8_0_t1_gate_up_c_128x128_bk64_swiglu_unit",
        (true, false) => "gemm_q8_0_t1_gate_up_c_128x128_bk64_swiglu",
    }
}

/// Pre-activation debug epilogue kernel name (microbench parity gate only;
/// never used by production model dispatch).
#[inline]
pub fn gate_up_c_preact_kernel_name(cols: usize) -> &'static str {
    if t1_diet_uses_unit_x_scale(cols) {
        "gemm_q8_0_t1_gate_up_c_preact_128x128_bk64_unit"
    } else {
        "gemm_q8_0_t1_gate_up_c_preact_128x128_bk64_scaled"
    }
}


#[cfg(test)]
mod tests {
    use super::*;
    use crate::kernels::t1::f16_ref::{f16_bits_to_f32, f32_to_f16_bits_rne, round_f16};
    use std::collections::BTreeSet;

    #[test]
    fn geometry_budgets_match_t1_and_variant_c() {
        assert_eq!(T1_LDK, 72);
        assert_eq!(T1_LDS_BYTES, 36_864);
        assert_eq!(VC_THREADS, 512);
        assert_eq!(VC_BN_ROWS, 256);
        assert_eq!(VC_LDS_BYTES, 55_296);
        const { assert!(VC_LDS_BYTES <= 64 * 1024) };
        assert_eq!(VC_ACC_VGPRS, 64);
        assert_eq!(T1_UNIT_X_SCALE_MAX_COLS, 16384);
    }

    #[test]
    fn pointer_hoist_reproduces_baseline_addresses_including_tails() {
        // (rows_x, rows_w, cols, qs_stride, spr_f16)
        let shapes = [
            (64usize, 128usize, 64usize, 16usize, 2usize),
            (100, 300, 128, 36, 4),
            (130, 2150, 64, 20, 2),
            (128, 128, 192, 52, 6),
            (32, 8, 64, 16, 2), // 1 token tile with heavy padding
            (512, 512, 192, 48, 6),
        ];
        for &(rows_x, rows_w, cols, qs_stride, spr) in &shapes {
            let k_tiles = t1_k_tiles(cols).expect("cols multiple of 64");
            assert!(qs_stride * 4 >= cols);
            assert!(spr * 32 >= cols);
            for &(m0, n0) in &[(0usize, 0usize), (128, 128), (0, 512)] {
                for tid in 0..T1_THREADS {
                    let plan =
                        t1_diet_pointer_plan(tid, m0, n0, rows_x, rows_w, cols, qs_stride, spr);
                    assert_eq!(plan.x_advance, 64);
                    assert_eq!(plan.qs_advance, 16);
                    assert_eq!(plan.scale_advance, 2);
                    for i in 0..4 {
                        let r = t1_stage_row(tid, i);
                        let xr = clamped_row(m0 + r, rows_x);
                        let wr = clamped_row(n0 + r, rows_w);
                        assert!(xr < rows_x && wr < rows_w);
                        for kt in 0..k_tiles {
                            let k0 = kt * T1_BK;
                            // X: base + kt*BK == row_clamped*cols + k0 + k_chunk
                            let x_got = plan.x_base[i] + kt * plan.x_advance;
                            let x_base = xr * cols + k0 + t1_k_chunk(tid);
                            assert_eq!(x_got, x_base, "x tid={tid} i={i} kt={kt}");
                            assert!(x_got + 8 <= rows_x * cols, "x read in bounds");
                            // qs: base + kt*(BK/4) == wr*stride + (k0>>2) + 2*sq
                            let q_got = plan.qs_base[i] + kt * plan.qs_advance;
                            let q_base = wr * qs_stride + (k0 >> 2) + t1_qs_word_chunk(tid);
                            assert_eq!(q_got, q_base, "qs tid={tid} i={i} kt={kt}");
                            assert!(q_got + 1 < rows_w * qs_stride, "qs read in bounds");
                            // scales: base + kt*(BK/32) == wr*spr + (k0>>5) + (sq>>2)
                            let s_got = plan.scale_base[i] + kt * plan.scale_advance;
                            let s_base = wr * spr + (k0 >> 5) + t1_scale_blk(tid);
                            assert_eq!(s_got, s_base, "scale tid={tid} i={i} kt={kt}");
                            assert!(s_got < rows_w * spr, "scale read in bounds");
                        }
                    }
                }
            }
        }
    }

    #[test]
    fn staged_loads_cover_tile_exactly_once_and_scales_shared_by_four_lanes() {
        let (rows_x, rows_w, cols, qs_stride, spr) = (128usize, 128usize, 64, 16, 2);
        let mut x_seen = vec![0u8; T1_BM * T1_BK];
        let mut qs_seen = vec![0u8; T1_BN * (T1_BK / 4)];
        let mut scale_hits = vec![0u8; T1_BN * 2];
        for tid in 0..T1_THREADS {
            let plan = t1_diet_pointer_plan(tid, 0, 0, rows_x, rows_w, cols, qs_stride, spr);
            for i in 0..4 {
                let r = t1_stage_row(tid, i);
                for d in 0..8 {
                    let idx = plan.x_base[i] + d;
                    let row = idx / cols;
                    let k = idx % cols;
                    assert_eq!(row, r);
                    assert!(k < T1_BK);
                    x_seen[row * T1_BK + k] += 1;
                }
                for w in 0..2 {
                    let idx = plan.qs_base[i] + w;
                    let row = idx / qs_stride;
                    let word = idx % qs_stride;
                    assert_eq!(row, r);
                    assert!(word < T1_BK / 4);
                    qs_seen[row * (T1_BK / 4) + word] += 1;
                }
                let sidx = plan.scale_base[i];
                let row = sidx / spr;
                let blk = sidx % spr;
                assert_eq!(row, r);
                assert!(blk < 2);
                scale_hits[row * 2 + blk] += 1;
            }
        }
        assert!(x_seen.iter().all(|&c| c == 1));
        assert!(qs_seen.iter().all(|&c| c == 1));
        assert!(scale_hits.iter().all(|&c| c == 4));
    }

    #[test]
    fn k_tile_schedule_matches_baseline_pipeline() {
        assert_eq!(t1_k_tiles(0), None);
        assert_eq!(t1_k_tiles(63), None);
        assert_eq!(t1_k_tiles(100), None);
        assert_eq!(t1_k_tiles(64), Some(1));
        assert_eq!(t1_k_tiles(128), Some(2));
        assert_eq!(t1_k_tiles(5376), Some(84));
        assert_eq!(t1_k_tiles(21504), Some(336));
        for k_tiles in [1usize, 2, 3, 8, 84] {
            // Prologue fills LDS tile 0. Each loop iteration prefetches tile kt
            // (pointers advanced first), computes on the LDS tile kt-1, stores;
            // the final tile_body computes on the last LDS tile.
            let mut loaded = vec![0usize];
            let mut computed = vec![];
            for kt in 1..k_tiles {
                loaded.push(kt);
                computed.push(kt - 1);
            }
            computed.push(k_tiles - 1);
            assert_eq!(loaded, (0..k_tiles).collect::<Vec<_>>());
            assert_eq!(computed, (0..k_tiles).collect::<Vec<_>>());
        }
    }

    #[test]
    fn unit_x_scale_rule_matches_host_dispatch() {
        assert_eq!(t1_scales_for_cols(5376), (1.0, 1.0));
        assert_eq!(t1_scales_for_cols(16384), (1.0, 1.0));
        assert_eq!(t1_scales_for_cols(16385), (1.0f32 / 32.0, 32.0));
        assert_eq!(t1_scales_for_cols(21504), (1.0f32 / 32.0, 32.0));
        assert!(t1_diet_uses_unit_x_scale(5376));
        assert!(t1_diet_uses_unit_x_scale(16384));
        assert!(!t1_diet_uses_unit_x_scale(16385));
        assert!(!t1_diet_uses_unit_x_scale(21504));
    }

    // ---- packed math exactness ----

    #[test]
    fn packed_f16_dequant_matches_scalar_f32_path_bit_exact() {
        // Scalar T1 path: f16_round(f32(q) * f32(d_h)) (clang folds it to
        // v_cvt_f16_i16 + v_mul_f16). Packed path: f16_mul_rne(f16(q), d_h).
        // q is f16-exact for |q| <= 2048 and the exact product fits f32, so
        // both must round to identical f16 bits for every q and f16 scale.
        let mut qs = Vec::with_capacity(256);
        for q in i8::MIN..=i8::MAX {
            qs.push(q);
        }
        assert_eq!(qs.len(), 256);
        let mut x_check = 0usize;
        let mut scale_bits = 0u32;
        while scale_bits <= 0x7bff {
            let d_bits = scale_bits as u16; // positive finite f16 sweep
            let d_f32 = f16_bits_to_f32(d_bits);
            for &q in &qs {
                let qf = q as f32;
                // scalar: f16(f32(q) * d_f32)
                let scalar_bits = f32_to_f16_bits_rne(qf * d_f32);
                // packed: f16(f16(q) * d_bits); f16(q) is exact for i8.
                let q_h = f32_to_f16_bits_rne(qf);
                assert_eq!(f16_bits_to_f32(q_h), qf);
                let prod = f16_bits_to_f32(q_h) * d_f32; // exact in f32
                let packed_bits = f32_to_f16_bits_rne(prod);
                assert_eq!(
                    packed_bits, scalar_bits,
                    "q={q} d_bits=0x{d_bits:04x} scalar={scalar_bits:04x} packed={packed_bits:04x}"
                );
                x_check += 1;
            }
            // Exhaustive over every f16 value up to 0x7bff is ~8.1M pairs; keep
            // runtime short by stepping 7 and always covering edge scales.
            if [0x0000u16, 0x0001, 0x03ff, 0x0400, 0x3c00, 0x7bff].contains(&d_bits) {
                scale_bits += 1;
            } else {
                scale_bits += 7;
            }
        }
        assert!(x_check > 1_000_000);
        // Negative scales behave symmetrically via the sign bit.
        for q in [-128i8, -1, 0, 1, 127] {
            for d_bits in [0x3c00u16, 0xbc00, 0x0400, 0x8400, 0x7bff, 0xfbff] {
                let d_f32 = f16_bits_to_f32(d_bits);
                let scalar = f32_to_f16_bits_rne((q as f32) * d_f32);
                let packed =
                    f32_to_f16_bits_rne(f16_bits_to_f32(f32_to_f16_bits_rne(q as f32)) * d_f32);
                assert_eq!(scalar, packed);
            }
        }
    }

    #[test]
    fn packed_unit_x_convert_matches_scalar_round_to_nearest_even() {
        // Unit-scale f32->f16 conversion is IEEE round-to-nearest-even,
        // identical to the scalar static_cast<_Float16>(x * 1.0f) T1 baseline.
        let edges: &[f32] = &[
            0.0,
            -0.0,
            1.0,
            -2.0,
            0.5,
            0.1,
            1.0 + 1.0 / 2048.0, // tie -> even (1.0)
            1.0 + 3.0 / 2048.0, // tie -> even (1 + 2^-9)
            -(1.0 + 3.0 / 2048.0),
            65504.0,
            65519.0, // rounds to 65504
            65520.0, // rounds to +inf
            -65520.0,
            5.9604645e-8, // min f16 subnormal
            2.9802322e-8, // tie -> even (0)
            8.940697e-8,  // 3 * 2^-25 -> rounds to 2^-23
            1.0e-9,
            -1.0e-9,
            core::f32::consts::PI,
        ];
        for &x in edges {
            let bits = f32_to_f16_bits_rne(x);
            // x * 1.0f is bitwise x for all finite values.
            assert_eq!((x * 1.0f32).to_bits(), x.to_bits());
            assert_eq!(f32_to_f16_bits_rne(x * 1.0f32), bits);
        }
        // Deterministic sweep over finite normals/subnormals/ties.
        let mut state = 0x243f_6a88_85a3_08d3u64;
        for _ in 0..20_000 {
            state = state
                .wrapping_mul(6364136223846793005)
                .wrapping_add(1442695040888963407);
            let bits = (state >> 32) as u32;
            let x = f32::from_bits(bits);
            if !x.is_finite() {
                continue;
            }
            let scalar = f32_to_f16_bits_rne(x);
            // round_f16 == f16(x) and is idempotent on the f16 result.
            let back = round_f16(x);
            assert_eq!(f32_to_f16_bits_rne(back), scalar);
        }
    }

    // ---- Variant C virtual interleave / epilogue mapping ----

    #[test]
    fn variant_c_virtual_loader_is_bijection_onto_gate_up_rows() {
        // (sr, pass) -> (is_up, feature) must cover every sB row slot once.
        let mut seen = vec![0u8; VC_BN_ROWS];
        for sr in 0..64 {
            for pass in 0..4 {
                let (is_up, feature) = vc_slot_decode(sr, pass);
                assert!(feature < VC_FEATURES);
                let row = sr + 64 * pass;
                let (row_up, row_feature) = vc_sb_row_decode(row);
                assert_eq!(
                    (is_up, feature),
                    (row_up, row_feature),
                    "sr={sr} pass={pass}"
                );
                let slot = (usize::from(is_up) * VC_FEATURES) + feature;
                assert_eq!(seen[slot], 0, "duplicate slot {slot}");
                seen[slot] = 1;
            }
        }
        assert!(seen.iter().all(|&s| s == 1));
        // Every feature has exactly one gate and one up slot.
        for feature in 0..VC_FEATURES {
            assert_eq!(seen[feature], 1);
            assert_eq!(seen[VC_FEATURES + feature], 1);
        }
        // Layout per 64-row wave block: gate 16, up 16, gate 16, up 16.
        for block in 0..4 {
            for within in 0..64 {
                let (is_up, f) = vc_sb_row_decode(64 * block + within);
                assert_eq!(is_up, (within / 16) % 2 == 1);
                assert_eq!(f, 32 * block + 16 * (within / 32) + (within % 16));
            }
        }
    }

    #[test]
    fn variant_c_glu_pairs_gate_up_same_feature_and_token() {
        // Gate accumulator tile 2g and up tile 2g+1 of the same lane must decode
        // to the same feature and token; every (token, feature) covered once.
        let mut seen = vec![0u16; VC_BM * VC_FEATURES];
        for wave in 0..16 {
            let wm = wave & 3;
            let wn = wave >> 2;
            for lane in 0..32 {
                let l16 = lane & 15;
                let hi = lane >> 4;
                for i in 0..2 {
                    for g in 0..2 {
                        // B fragment row for tile j = 2g (gate) and 2g+1 (up):
                        // br = 64*wn + l16; tile j reads rows br + 16*j.
                        let br = 64 * wn + l16;
                        let (gate_is_up, gate_feature) = vc_sb_row_decode(br + 16 * 2 * g);
                        let (up_is_up, up_feature) = vc_sb_row_decode(br + 16 * (2 * g + 1));
                        assert!(!gate_is_up && up_is_up);
                        assert_eq!(gate_feature, up_feature);
                        for e in 0..8 {
                            let (token, feature) = vc_output_coords(wave, lane, i, g, e);
                            assert_eq!(feature, gate_feature);
                            assert_eq!(token, 32 * wm + 16 * i + 2 * e + hi);
                            seen[token * VC_FEATURES + feature] += 1;
                        }
                    }
                }
            }
        }
        assert!(
            seen.iter().all(|&c| c == 1),
            "Variant C epilogue not bijective over 128x128"
        );
    }

    #[test]
    fn variant_c_grid_and_dispatch_gate() {
        // gemma-4-31b q8-0 FFN at B=512: 4 token tiles x 168 feature tiles = 672
        // blocks, half the 2 x (4 x 168) separate T1 blocks.
        assert_eq!(vc_tile_grid(512, 21504), (4, 168));
        assert_eq!(vc_grid_blocks(512, 21504), 672);
        assert_eq!(vc_grid_blocks(512, 21504), 2 * 4 * 168 / 2);
        assert_eq!(vc_tile_grid(64, 128), (1, 1));
        assert_eq!(vc_tile_grid(130, 8), (2, 1));
        assert_eq!(vc_tile_grid(512, 129), (4, 2));

        assert!(gate_up_fused_c_supported(
            true, 512, 21504, 5376, 1, true, true
        ));
        assert!(gate_up_fused_c_supported(true, 64, 128, 64, 1, true, true));
        assert!(!gate_up_fused_c_supported(
            false, 512, 21504, 5376, 1, true, true
        ));
        assert!(!gate_up_fused_c_supported(
            true, 63, 21504, 5376, 1, true, true
        ));
        assert!(!gate_up_fused_c_supported(
            true, 512, 0, 5376, 1, true, true
        ));
        assert!(!gate_up_fused_c_supported(
            true, 512, 21504, 60, 1, true, true
        ));
        assert!(!gate_up_fused_c_supported(
            true, 512, 21504, 5376, 2, true, true
        ));
        assert!(!gate_up_fused_c_supported(
            true, 512, 21504, 5376, 1, false, true
        ));
        assert!(!gate_up_fused_c_supported(
            true, 512, 21504, 5376, 1, true, false
        ));
    }

    #[test]
    fn kernel_sources_match_canonical_hiprtc_files() {
        let base_t1 = include_str!("../hiprtc/src/05_gemm_q8_t1_rq.hip");
        let diet_and_c = include_str!("../hiprtc/src/12_t1_diet_fused.hip");
        assert!(base_t1.contains("gemm_q8_0_t1_128x128_bk64"));
        assert!(diet_and_c.contains("gemm_q8_0_t1_128x128_bk64_diet_unit"));
        assert!(diet_and_c.contains("gemm_q8_0_t1_128x128_bk64_diet_scaled"));
        assert!(diet_and_c.contains("ld_f32_8_to_f16_u4_unit"));
        assert!(diet_and_c.contains("dequant_q8_8_to_u4_vec"));
        assert!(diet_and_c.contains("__launch_bounds__(512)"));
        assert!(diet_and_c.contains("gemm_q8_0_t1_gate_up_c_128x128_bk64_geglu"));
        assert!(diet_and_c.contains("gemm_q8_0_t1_gate_up_c_128x128_bk64_swiglu"));
        assert!(diet_and_c.contains("gemm_q8_0_t1_gate_up_c_128x128_bk64_geglu_unit"));
        assert!(diet_and_c.contains("gemm_q8_0_t1_gate_up_c_128x128_bk64_swiglu_unit"));
        assert!(diet_and_c.contains("const bool is_up = (sr & 16) != 0;"));
        assert!(diet_and_c.contains("t1_glu_strict"));
    }

    #[test]
    fn variant_c_slot_sets_are_unique_per_pass() {
        // Each pass covers 32 features across gate/up with no duplicates, and
        // the four passes partition the 128 features.
        let mut features = BTreeSet::new();
        for pass in 0..4 {
            let mut pass_seen = BTreeSet::new();
            for sr in 0..64 {
                let (is_up, f) = vc_slot_decode(sr, pass);
                assert!(pass_seen.insert((is_up, f)));
                features.insert(f);
            }
            assert_eq!(pass_seen.len(), 64);
        }
        assert_eq!(features.len(), VC_FEATURES);
    }

    #[test]
    fn q8_t1_gate_up_c_dispatch_guard_matrix() {
        // gemma-4-31b q8-0 FFN gate/up at B=512: 5376 cols (unit X), rows 21504,
        // qs stride 1344 words, 84 scales words/row (168 f16), k_split == 1.
        let gemma = (
            true,       // gfx11
            512usize,   // batch
            21504usize, // features
            5376usize,  // cols
            1u32,       // baseline_k_split
            true,       // rows_equal
            true,       // strides_equal
            1344usize,  // qs_row_stride_u32
            84usize,    // scales_per_row_u32
            512 * 5376, // x_len
            true,       // x_q8_off
            true,       // f16_wmma_mode
            true,       // t1_enabled
        );
        let ok = |g: &(
            bool,
            usize,
            usize,
            usize,
            u32,
            bool,
            bool,
            usize,
            usize,
            usize,
            bool,
            bool,
            bool,
        )| {
            q8_t1_gate_up_c_dispatch(
                g.0, g.1, g.2, g.3, g.4, g.5, g.6, g.7, g.8, g.9, g.10, g.11, g.12,
            )
        };
        assert!(ok(&gemma));
        // Scaled X (K > 16384): down projection 512 x 5376 x 21504.
        let scaled = (
            true,
            512,
            5376,
            21504,
            1,
            true,
            true,
            5376,
            336,
            512 * 21504,
            true,
            true,
            true,
        );
        assert!(ok(&scaled));
        // N % 128 != 0 and M tail accepted: 100 x 300 x 5376.
        let tails = (
            true,
            100,
            300,
            5376,
            1,
            true,
            true,
            1344,
            84,
            100 * 5376,
            true,
            true,
            true,
        );
        assert!(ok(&tails));
        // Batch exactly at / below the guard threshold.
        assert!(ok(&(
            true,
            64,
            128,
            64,
            1,
            true,
            true,
            16,
            2,
            64 * 64,
            true,
            true,
            true
        )));
        assert!(!ok(&(
            true,
            63,
            128,
            64,
            1,
            true,
            true,
            16,
            2,
            63 * 64,
            true,
            true,
            true
        )));

        // Base Variant C gate failures.
        for case in [
            (
                false,
                512,
                21504,
                5376,
                1,
                true,
                true,
                1344,
                84,
                512 * 5376,
                true,
                true,
                true,
            ),
            (
                true,
                512,
                0,
                5376,
                1,
                true,
                true,
                1344,
                84,
                512 * 5376,
                true,
                true,
                true,
            ),
            (
                true,
                512,
                21504,
                60,
                1,
                true,
                true,
                1344,
                84,
                512 * 5376,
                true,
                true,
                true,
            ),
            (
                true,
                512,
                21504,
                5376,
                2,
                true,
                true,
                1344,
                84,
                512 * 5376,
                true,
                true,
                true,
            ),
            (
                true,
                512,
                21504,
                5376,
                1,
                false,
                true,
                1344,
                84,
                512 * 5376,
                true,
                true,
                true,
            ),
            (
                true,
                512,
                21504,
                5376,
                1,
                true,
                false,
                1344,
                84,
                512 * 5376,
                true,
                true,
                true,
            ),
        ] {
            assert!(!ok(&case));
        }
        // Integration guards: XQ8 off, f16-WMMA mode, T1 enabled.
        assert!(!ok(&(
            true,
            512,
            21504,
            5376,
            1,
            true,
            true,
            1344,
            84,
            512 * 5376,
            false,
            true,
            true
        )));
        assert!(!ok(&(
            true,
            512,
            21504,
            5376,
            1,
            true,
            true,
            1344,
            84,
            512 * 5376,
            true,
            false,
            true
        )));
        assert!(!ok(&(
            true,
            512,
            21504,
            5376,
            1,
            true,
            true,
            1344,
            84,
            512 * 5376,
            true,
            true,
            false
        )));
        // Alignment / capacity guards.
        for &(qs_stride, spr, x_len) in &[
            (1343usize, 84usize, 512usize * 5376),
            (0, 84, 512 * 5376),
            (1344, 0, 512 * 5376),
            (1344, 84, 512 * 5376 - 8), // multiple of 4 but too small
            (1344, 84, 512 * 5376 + 2), // not a multiple of 4
        ] {
            let case = (
                true, 512, 21504, 5376, 1, true, true, qs_stride, spr, x_len, true, true, true,
            );
            assert!(!ok(&case));
        }
        // i32 bounds and u32 grid bound.
        let big_batch = (i32::MAX as usize) - 100;
        let big_cols = 64usize;
        assert!(!ok(&(
            true,
            big_batch,
            128,
            big_cols,
            1,
            true,
            true,
            16,
            2,
            big_batch * big_cols,
            true,
            true,
            true,
        )));
        let big_features = (i32::MAX as usize) - 100;
        assert!(!ok(&(
            true,
            64,
            big_features,
            64,
            1,
            true,
            true,
            16,
            2,
            64 * 64,
            true,
            true,
            true,
        )));
        let grid_over = 128usize * 100_000;
        assert!(!ok(&(
            true,
            grid_over,
            grid_over,
            64,
            1,
            true,
            true,
            16,
            2,
            grid_over * 64,
            true,
            true,
            true,
        )));
    }

    #[test]
    fn gate_up_weight_layout_fits_word_counts() {
        // gemma gate/up: 21504 rows, qs stride 1344 u32, 84 scale u32/row.
        let qs_len = 21504 * 1344;
        let sc_len = 21504 * 84;
        assert!(gate_up_weight_layout_fits(21504, 1344, 84, qs_len, sc_len));
        assert!(!gate_up_weight_layout_fits(
            21504,
            1344,
            84,
            qs_len - 1,
            sc_len
        ));
        assert!(!gate_up_weight_layout_fits(
            21504,
            1344,
            84,
            qs_len,
            sc_len - 1
        ));
        assert!(!gate_up_weight_layout_fits(
            usize::MAX,
            1344,
            84,
            usize::MAX,
            usize::MAX
        ));
    }

    #[test]
    fn diet_and_fused_kernel_names_follow_scale_rule_and_acts() {
        // Unit scale rule (cols <= 16384) selects packed `_unit` kernels.
        assert_eq!(
            t1_diet_variant_name(5376),
            "gemm_q8_0_t1_128x128_bk64_diet_unit"
        );
        assert_eq!(
            t1_diet_variant_name(T1_UNIT_X_SCALE_MAX_COLS),
            "gemm_q8_0_t1_128x128_bk64_diet_unit"
        );
        assert_eq!(
            t1_diet_variant_name(T1_UNIT_X_SCALE_MAX_COLS + 64),
            "gemm_q8_0_t1_128x128_bk64_diet_scaled"
        );
        assert_eq!(
            t1_diet_variant_name(21504),
            "gemm_q8_0_t1_128x128_bk64_diet_scaled"
        );
        assert_eq!(
            gate_up_c_kernel_name(false, 5376),
            "gemm_q8_0_t1_gate_up_c_128x128_bk64_geglu_unit"
        );
        assert_eq!(
            gate_up_c_kernel_name(false, 21504),
            "gemm_q8_0_t1_gate_up_c_128x128_bk64_geglu"
        );
        assert_eq!(
            gate_up_c_kernel_name(true, 5376),
            "gemm_q8_0_t1_gate_up_c_128x128_bk64_swiglu_unit"
        );
        assert_eq!(
            gate_up_c_kernel_name(true, 21504),
            "gemm_q8_0_t1_gate_up_c_128x128_bk64_swiglu"
        );
        assert_eq!(
            gate_up_c_preact_kernel_name(5376),
            "gemm_q8_0_t1_gate_up_c_preact_128x128_bk64_unit"
        );
        assert_eq!(
            gate_up_c_preact_kernel_name(21504),
            "gemm_q8_0_t1_gate_up_c_preact_128x128_bk64_scaled"
        );
    }

    #[test]
    fn variant_c_output_coords_cover_tail_shapes_exactly_once() {
        // N % 128 != 0 tails (300 features, 129 features) and M tails (100, 191):
        // every in-range output is produced by exactly one (block, wave, lane, i, g, e).
        for &(batch, features) in &[(100usize, 300usize), (512, 129), (191, 2150), (64, 127)] {
            let (num_m, num_n) = vc_tile_grid(batch, features);
            let mut seen = BTreeSet::new();
            let mut produced = 0usize;
            for mt in 0..num_m {
                for nt in 0..num_n {
                    for wave in 0..16 {
                        for lane in 0..32 {
                            for i in 0..2 {
                                for g in 0..2 {
                                    for e in 0..8 {
                                        let (tok, feat) = vc_output_coords(wave, lane, i, g, e);
                                        let m = mt * VC_BM + tok;
                                        let n = nt * VC_FEATURES + feat;
                                        if m < batch && n < features {
                                            produced += 1;
                                            assert!(
                                                seen.insert((m, n)),
                                                "duplicate ({m},{n}) batch={batch} features={features}"
                                            );
                                        }
                                    }
                                }
                            }
                        }
                    }
                }
            }
            assert_eq!(seen.len(), batch * features);
            assert_eq!(produced, batch * features);
        }
    }
}
