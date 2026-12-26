//! Host-testable design, geometry and epilogue math for the T1-style fused paired
//! gate/up GeGLU/SwiGLU prefill GEMM (`gemm_q8_0_t1_gate_up_128x128_bk64_{geglu,swiglu}`).
//!
//! # Design
//!
//! The existing T1 prefill GEMM (`gemm_q8_0_t1_128x128_bk64`) runs the activation
//! rows on WMMA `M` and the weight rows on WMMA `N`; in that orientation the two
//! accumulator entries `(e, e + 4)` of one lane are two *tokens* eight rows apart,
//! so gate and up outputs for one feature/token can only be paired across lanes.
//! The fused kernel transposes the roles ("features-as-M"): the interleaved weight
//! rows are WMMA `M` and the tokens are WMMA `N`. Because gfx11 Wave32 WMMA keeps
//! `C` rows `2e + hi` and `2e + 8 + hi` in the same lane's accumulator entries `e`
//! and `e + 4`, interleaving the two weight matrices in groups of eight rows puts
//! `up(feature)` and `gate(feature)` of the same feature *and* token in those two
//! VGPRs:
//!
//! - load-time row permutation (bijective, bit-exact row copy): for every 16-row
//!   block `b`, rows `16b .. 16b + 8` hold up features `8b .. 8b + 8` and rows
//!   `16b + 8 .. 16b + 16` hold gate features `8b .. 8b + 8` ([`gate_up_row_slot`]);
//! - the kernel consumes `2 * features` interleaved weight rows and writes
//!   `features` activated outputs: [`GU_ROWS_PER_TILE`] = 128 interleaved rows
//!   (64 feature pairs) x [`GU_TOKENS_PER_TILE`] = 128 tokens per block, so the
//!   block grid and the `Q8_0` staging/dequant loop are identical to running two
//!   separate T1 GEMMs (same 36,864 B LDS, same 64 accumulator VGPRs, same
//!   32 WMMA / 365-instruction K-tile loop);
//! - the epilogue computes GeGLU/SwiGLU directly from the `(e, e + 4)` VGPR pair
//!   ([`gate_up_act_f32`]) with no cross-lane exchange, then transposes the
//!   activated half-size tile through the dead MMA LDS buffer ([`GU_OUT_STRIDE`])
//!   for coalesced `float4` stores; the K loop keeps T1's two barriers per tile.
//!
//! Parity: the K-loop accumulation order, f16 rounding order and per-output dot
//! products are unchanged (the permutation only moves whole weight rows), so the
//! pre-activation sums are bit-identical to separate gate/up T1 GEMMs and the
//! activation matches the CubeCL `fused_geglu`/`fused_swiglu` formulas within f32
//! tolerance (see the host simulation tests).
//!
//! `T1_GATE_UP_FUSED_KERNEL_SRC` is the standalone HIPRTC prototype compiled
//! offline for `gfx1151` (`clang++ -x hip --offload-arch=gfx1151 -O3 -ffast-math
//! --cuda-device-only -S`): zero VGPR/SGPR spills, 229 VGPR (WGP), 36,864 B LDS,
//! K loop identical to T1 dense (365 instructions / 32 WMMA = 11.4 per WMMA).
//! Wiring into the gemma4 FFN dispatch is a follow-up step (see the W7 report).

/// Interleaved weight rows staged per 128x128 tile (64 gate/up feature pairs).
pub const GU_ROWS_PER_TILE: usize = 128;
/// Output features produced per tile (`GU_ROWS_PER_TILE / 2`).
pub const GU_FEATURES_PER_TILE: usize = GU_ROWS_PER_TILE / 2;
/// Activation tokens per tile (WMMA `N`).
pub const GU_TOKENS_PER_TILE: usize = 128;
/// K depth staged in LDS per tile.
pub const GU_BK: usize = 64;
/// LDS row stride in f16 elements: `BK + 8` (16 B pad = 4 banks).
pub const GU_LDK: usize = GU_BK + 8;
/// Threads per workgroup (8 waves).
pub const GU_THREADS: usize = 256;
/// Waves per workgroup.
pub const GU_WAVES: usize = GU_THREADS / 32;
/// Waves along interleaved weight rows (`64` rows = 32 features each).
pub const GU_WAVES_M: usize = 2;
/// Waves along tokens (`32` tokens each).
pub const GU_WAVES_N: usize = 4;
/// 16-row weight tiles per wave along `M` (`64 / 16`).
pub const GU_WAVE_M_TILES: usize = 4;
/// 16-token tiles per wave along `N` (`32 / 16`).
pub const GU_WAVE_N_TILES: usize = 2;
/// Accumulator VGPRs per lane (`4 * 2` tiles x 8 f32, same as T1).
pub const GU_ACC_VGPRS: usize = GU_WAVE_M_TILES * GU_WAVE_N_TILES * 8;
/// Static LDS usage of the MMA `sA` + `sB` buffers in bytes (same as T1).
pub const GU_LDS_BYTES: usize = (GU_ROWS_PER_TILE + GU_TOKENS_PER_TILE) * GU_LDK * 2;
/// f32 row stride of the epilogue `[token][feature]` transpose buffer (8 B aligned;
/// `70 mod 32 = 6` spreads the 32 lanes of a warp over 32 distinct LDS banks).
pub const GU_OUT_STRIDE: usize = 70;
/// Bytes of the epilogue transpose buffer (`128 * 70 * 4 = 35,840 <= 36,864`).
pub const GU_EPILOGUE_LDS_BYTES: usize = GU_TOKENS_PER_TILE * GU_OUT_STRIDE * 4;
/// Dense block-raster M-group size (same as T1).
pub const GU_GROUP_M: usize = 8;
/// Minimum prefill batch for the fused dispatch gate (mirrors T1's guard).
pub const Q8_GATE_UP_T1_MIN_BATCH: usize = 64;

/// Gate/up pair row permutation: interleaved weight row slot for `feature` of the
/// up (`is_gate == false`) or gate (`is_gate == true`) matrix.
///
/// Every 16-row block `b = feature / 8` holds up features in rows `0..8` and gate
/// features in rows `8..16`, so the up and gate rows of one feature are `+8` apart.
#[inline]
pub fn gate_up_row_slot(is_gate: bool, feature: usize) -> usize {
    let block = feature / 8;
    let sub = feature % 8;
    16 * block + sub + if is_gate { 8 } else { 0 }
}

/// Inverse of [`gate_up_row_slot`]: `(is_gate, feature)` for interleaved `slot`.
#[inline]
pub fn gate_up_row_decode(slot: usize) -> (bool, usize) {
    let block = slot / 16;
    let sub = slot % 16;
    let is_gate = sub >= 8;
    let feature = 8 * block + (sub % 8);
    (is_gate, feature)
}

/// Load-time row permutation for two `Q8_0` SoA weight matrices: interleave the
/// `rows = up.len() / row_len` rows of `up` and `gate` into the paired order.
///
/// Returns `None` unless both inputs are equal non-empty whole-row slices and the
/// row count is a multiple of 8 (so every gate/up feature pair stays complete).
/// Rows are copied verbatim, so the permutation is bit-exact and can be applied to
/// `qs`, `scales`, or any row-major weight representation.
pub fn interleave_gate_up_soa<T: Copy>(up: &[T], gate: &[T], row_len: usize) -> Option<Vec<T>> {
    if row_len == 0 || up.len() != gate.len() || !up.len().is_multiple_of(row_len) {
        return None;
    }
    let rows = up.len() / row_len;
    if rows == 0 || !rows.is_multiple_of(8) {
        return None;
    }
    let mut out = Vec::with_capacity(2 * up.len());
    out.resize(2 * up.len(), up[0]);
    for feature in 0..rows {
        let up_it = gate_up_row_slot(false, feature) * row_len;
        let gate_it = gate_up_row_slot(true, feature) * row_len;
        let src = feature * row_len;
        out[up_it..up_it + row_len].copy_from_slice(&up[src..src + row_len]);
        out[gate_it..gate_it + row_len].copy_from_slice(&gate[src..src + row_len]);
    }
    Some(out)
}

/// Tile grid `(token_tiles, feature_tiles)` for `batch` tokens and `features`
/// output features (`2 * features` interleaved weight rows).
#[inline]
pub fn fused_tile_grid(batch: usize, features: usize) -> (usize, usize) {
    (
        batch.div_ceil(GU_TOKENS_PER_TILE),
        (2 * features).div_ceil(GU_ROWS_PER_TILE),
    )
}

/// Number of thread blocks for `batch` tokens and `features` output features.
#[inline]
pub fn fused_grid_blocks(batch: usize, features: usize) -> usize {
    let (num_token_tiles, num_feature_tiles) = fused_tile_grid(batch, features);
    num_token_tiles * num_feature_tiles
}

/// Dispatch gate for the fused T1 gate/up kernel.
///
/// Requires a gfx11 Wave32 device, `batch >= 64` (the T1 small-batch guard),
/// `features` a positive multiple of 8 (complete gate/up row pairs), `cols` a
/// multiple of 64 (BK = 64), and `baseline_k_split == 1` so the full-K reduction
/// order matches the baseline GEMMs bit-for-bit.
#[inline]
pub fn gate_up_fused_supported(
    gfx11: bool,
    batch: usize,
    features: usize,
    cols: usize,
    baseline_k_split: u32,
) -> bool {
    gfx11
        && batch >= Q8_GATE_UP_T1_MIN_BATCH
        && features > 0
        && features.is_multiple_of(8)
        && cols.is_multiple_of(GU_BK)
        && baseline_k_split == 1
}

/// gfx11 Wave32 WMMA `C` accumulator row within a `16x16` tile for entry `e` and
/// lane half `hi = lane >> 4` (`row = 2e + hi`).
#[inline]
pub fn gu_wmma_d_row(e: usize, hi: usize) -> usize {
    debug_assert!(e < 8 && hi < 2);
    2 * e + hi
}

/// Interleaved weight rows `(up_row, gate_row)` inside a 16-row tile that pair
/// into accumulator entries `(e, e + 4)` for pair index `e in 0..4`.
#[inline]
pub fn gu_row_pair(e: usize, hi: usize) -> (usize, usize) {
    debug_assert!(e < 4);
    (gu_wmma_d_row(e, hi), gu_wmma_d_row(e + 4, hi))
}

/// `(feature_in_tile, token_in_tile)` produced by accumulator entry `e in 0..4`
/// (pair index; entry `e` = up, entry `e + 4` = gate) for
/// `(wave, lane, i, j, e)` in the features-as-M 128x128 tile.
///
/// Mirrors the kernel epilogue:
/// `feature = 8 * (4 * wm + i) + 2 * e + hi`, `token = 32 * wn + 16 * j + l16`.
#[inline]
pub fn gu_output_coords(wave: usize, lane: usize, i: usize, j: usize, e: usize) -> (usize, usize) {
    debug_assert!(wave < GU_WAVES && lane < 32 && i < GU_WAVE_M_TILES && j < GU_WAVE_N_TILES);
    debug_assert!(e < 4);
    let l16 = lane & 15;
    let hi = lane >> 4;
    let wm = wave & 1;
    let wn = wave >> 1;
    let feature = 8 * (4 * wm + i) + 2 * e + hi;
    let token = 32 * wn + 16 * j + l16;
    (feature, token)
}

/// f32 index into the epilogue transpose buffer for `(token_in_tile, feature_in_tile)`.
#[inline]
pub fn gu_epilogue_lds_index(token_in_tile: usize, feature_in_tile: usize) -> usize {
    debug_assert!(token_in_tile < GU_TOKENS_PER_TILE && feature_in_tile < GU_FEATURES_PER_TILE);
    token_in_tile * GU_OUT_STRIDE + feature_in_tile
}

/// Coalesced global-store slot for thread `tid` and pass `pass in 0..8`:
/// returns `(token_in_tile, feature_off)` for one `float4` (4 consecutive features).
/// Each pass covers 16 token rows x 16 `float4` groups (64 features = 256 B/row).
#[inline]
pub fn gu_epilogue_store_slot(tid: usize, pass: usize) -> (usize, usize) {
    debug_assert!(tid < GU_THREADS && pass < 8);
    let row_in_pass = tid >> 4; // 0..15
    let vec_col = tid & 15; // 0..15
    (16 * pass + row_in_pass, 4 * vec_col)
}

/// Overflow-safe `tanh(x)` mirroring `kernels::activation::tanh_safe`.
#[inline]
pub fn tanh_safe_f32(x: f32) -> f32 {
    let ax = x.abs();
    let e = (-2.0f32 * ax).exp();
    let mag = (1.0f32 - e) / (1.0f32 + e);
    if x < 0.0f32 { -mag } else { mag }
}

/// Gemma-4 tanh-GELU gate scalar mirroring `kernels::activation::gelu_tanh_scalar`.
#[inline]
pub fn gelu_tanh_f32(g: f32) -> f32 {
    let k = 0.797_884_6f32; // sqrt(2 / pi)
    let inner = k * (g + 0.044715f32 * g * g * g);
    0.5f32 * g * (1.0f32 + tanh_safe_f32(inner))
}

/// `silu(g) = g / (1 + exp(-g))` (CubeCL `fused_swiglu` f32 formula).
#[inline]
pub fn silu_f32(g: f32) -> f32 {
    g / (1.0f32 + (-g).exp())
}

/// Gate/up activation kind fused into the T1 epilogue.
#[derive(Copy, Clone, Debug, Eq, PartialEq)]
pub enum GateUpAct {
    /// `silu(gate) * up` (muse / qwen / llama FFN).
    SwiGlu,
    /// `gelu_tanh(gate) * up` (gemma-4 FFN).
    GeGlu,
}

/// Fused gate/up epilogue: `act(gate) * up` in f32.
#[inline]
pub fn gate_up_act_f32(act: GateUpAct, gate: f32, up: f32) -> f32 {
    match act {
        GateUpAct::SwiGlu => silu_f32(gate) * up,
        GateUpAct::GeGlu => gelu_tanh_f32(gate) * up,
    }
}

/// Standalone HIPRTC prototype of the fused paired gate/up kernel (offline
/// `gfx1151` ISA: zero spills, 229 VGPR WGP / 245 VGPR `-mcumode`, 36,864 B LDS,
/// K loop 365 instructions / 32 WMMA). Entry points:
/// `gemm_q8_0_t1_gate_up_128x128_bk64_geglu` and `..._swiglu`.
pub const T1_GATE_UP_FUSED_KERNEL_SRC: &str = r##"// Standalone offline-ISA prototype: T1-style fused paired gate/up GeGLU/SwiGLU
// prefill GEMM (features-as-M orientation, interleaved 8 up + 8 gate weight rows per
// 16-row tile). Clean-room prototype for wt-oc-exp-1 W7; not wired into dubu yet.
//
// Weight layout: interleaved Q8_0SoA with rows = 2 * N (N = features). In every
// 16-row block b: rows 16b..16b+7 hold up features 8b..8b+7 and rows 16b+8..16b+15
// hold gate features 8b..8b+7 (gate_up_row_slot in t1_gate_up.rs).
// WMMA M = interleaved weight rows (features), WMMA N = tokens. Lane accumulator
// pair (e, e+4) is row 2e+hi and row 2e+8+hi = up/gate of the same feature and token.
#ifdef __HIPCC_RTC__
using __hip_internal::int8_t;
using __hip_internal::int32_t;
using __hip_internal::int64_t;
using __hip_internal::uint8_t;
using __hip_internal::uint16_t;
using __hip_internal::uint32_t;
using __hip_internal::uint64_t;
#else
#include <stdint.h>
#endif

#if defined(__gfx1100__) || defined(__gfx1101__) || defined(__gfx1102__) || \
    defined(__gfx1103__) || defined(__gfx1150__) || defined(__gfx1151__)
#define DUBU_WMMA_GFX11 1
#else
#define DUBU_WMMA_GFX11 0
#endif

#define DUBU_HAS_WMMA DUBU_WMMA_GFX11

typedef float f32x8_t __attribute__((ext_vector_type(8)));
typedef _Float16 f16x16_t __attribute__((ext_vector_type(16)));

static __device__ __forceinline__ void lds_barrier() {
#if DUBU_WMMA_GFX11
    __builtin_amdgcn_fence(__ATOMIC_RELEASE, "workgroup", "local");
    __builtin_amdgcn_s_waitcnt(0x7 | (0x3f << 10));
    __builtin_amdgcn_s_barrier();
    __builtin_amdgcn_fence(__ATOMIC_ACQUIRE, "workgroup", "local");
#else
    __syncthreads();
#endif
}

static __device__ __forceinline__ int wmma_d_row(int i, int hi) {
    return 2 * i + hi;
}

template <typename T>
struct WmmaOps;

template <>
struct WmmaOps<_Float16> {
    using frag_t = f16x16_t;
    static __device__ __forceinline__ frag_t load_frag(const _Float16* p) {
        const uint4 a = *reinterpret_cast<const uint4*>(p);
        const uint4 b = *reinterpret_cast<const uint4*>(p + 8);
        const uint32_t w[8] = {a.x, a.y, a.z, a.w, b.x, b.y, b.z, b.w};
        return __builtin_bit_cast(frag_t, w);
    }
    static __device__ __forceinline__ f32x8_t mma(frag_t a, frag_t b, f32x8_t c) {
        return __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(a, b, c);
    }
};

static __device__ __forceinline__ float silu_expf_f32(float x) {
    return x / (1.0f + expf(-x));
}

static __device__ __forceinline__ float tanh_safe_expf_f32(float x) {
    float ax = fabsf(x);
    float e = expf(-2.0f * ax);
    float mag = (1.0f - e) / (1.0f + e);
    return (x < 0.0f) ? -mag : mag;
}

// Same f32 multiply -> f16 cast order as the T1 / CubeCL f16 WMMA loader.
static __device__ __forceinline__ uint4 ld_f32_8_to_f16_u4_scaled(const float* p, float scale) {
    const float4 v0 = *reinterpret_cast<const float4*>(p);
    const float4 v1 = *reinterpret_cast<const float4*>(p + 4);
    _Float16 h[8] = {
        static_cast<_Float16>(v0.x * scale), static_cast<_Float16>(v0.y * scale),
        static_cast<_Float16>(v0.z * scale), static_cast<_Float16>(v0.w * scale),
        static_cast<_Float16>(v1.x * scale), static_cast<_Float16>(v1.y * scale),
        static_cast<_Float16>(v1.z * scale), static_cast<_Float16>(v1.w * scale),
    };
    return *reinterpret_cast<const uint4*>(h);
}

// Same Q8_0 dequant order as T1: f16(f32(int8 q) * f32(f16 scale)).
static __device__ __forceinline__ uint4 dequant_q8_8_to_u4(uint2 q2, _Float16 d_h) {
    const int8_t* q = reinterpret_cast<const int8_t*>(&q2);
    const float d = static_cast<float>(d_h);
    _Float16 h[8];
#pragma unroll
    for (int i = 0; i < 8; ++i) {
        h[i] = static_cast<_Float16>(static_cast<float>(q[i]) * d);
    }
    return *reinterpret_cast<const uint4*>(h);
}

#define DUBU_T1_SETPRIO_HIGH() asm volatile("s_setprio 1")
#define DUBU_T1_SETPRIO_LOW() asm volatile("s_setprio 0")

template <bool B>
struct T1PrefetchTag {
    static constexpr bool value = B;
};

// ACTTYPE: 0 = SwiGLU (silu(gate) * up), 1 = GeGLU (tanh-GELU(gate) * up).
// X: [M, K] f32 activations. qs/scales: interleaved Q8_0SoA rows = 2*N.
// Y: [M, N] f32 activated output. N must be a multiple of 8 (row-pair blocks).
template <int ACTTYPE>
static __device__ __forceinline__ void t1_gate_up_128x128_bk64_impl(
    const float* __restrict__ X,
    const uint32_t* __restrict__ qs,
    const _Float16* __restrict__ scales,
    float* __restrict__ Y,
    int M, int N, int K,
    int qs_row_stride_u32,
    int scales_per_row_f16,
    float x_scale,
    float inv_scale)
{
#if DUBU_WMMA_GFX11
    constexpr int BM = 128;  // interleaved weight rows per tile (64 gate/up features)
    constexpr int BN = 128;  // tokens per tile
    constexpr int BK = 64, LDK = BK + 8, GM = 8;
    constexpr int WM_TILES = 4, WN_TILES = 2;
    // f32 stride per token row in the epilogue transpose buffer: 70*4 = 280 B
    // (8 B aligned, 128*70*4 = 35,840 B <= 36,864 B MMA LDS). 70 mod 32 = 6,
    // so the 32 lanes' scalar residue stores hit 32 distinct banks.
    constexpr int OUT_STRIDE = 70;
    static_assert(BN * OUT_STRIDE * 4 <= (BM + BN) * LDK * 2, "epilogue transpose must fit LDS");
    using Ops = WmmaOps<_Float16>;
    using frag_t = f16x16_t;

    const int NINT = 2 * N;
    union SharedTile {
        struct {
            _Float16 a[BM][LDK];
            _Float16 b[BN][LDK];
        } mma;
        float out[BN][OUT_STRIDE];
    };
    __shared__ __attribute__((aligned(16))) SharedTile sh;
    _Float16(*sA)[LDK] = sh.mma.a;  // interleaved weights (WMMA M)
    _Float16(*sB)[LDK] = sh.mma.b;  // activations / tokens (WMMA N)

    const int tid = static_cast<int>(threadIdx.x);
    const int lane = tid & 31;
    const int wave = tid >> 5;  // 0..7
    const int l16 = lane & 15;
    const int hi = lane >> 4;
    const int wm = wave & 1;    // 2 waves along interleaved rows (64 rows = 32 features each)
    const int wn = wave >> 1;   // 4 waves along tokens (32 tokens each)

    const int num_m = (M + BN - 1) / BN;     // token tiles (raster M)
    const int num_n = (NINT + BM - 1) / BM;  // feature-pair tiles (raster N)
    const int b = static_cast<int>(blockIdx.x);
    const int group = b / (GM * num_n);
    const int first_m = group * GM;
    const int gsize = min(GM, num_m - first_m);
    const int rem = b % (GM * num_n);
    const int mt = first_m + (rem % gsize);  // token tile
    const int nt = rem / gsize;              // feature-pair tile
    const int m0 = mt * BN;
    const int n0 = nt * BM;
    const int f0 = nt * (BM / 2);

    const int sr = tid >> 3;  // 0..31
    const int sq = tid & 7;   // 0..7
    const int k_chunk = 8 * sq;

    // ---- weight staging into sA (interleaved rows, T1 load_b slot map) ----
    uint2 bq0, bq1, bq2, bq3;
    _Float16 bd0, bd1, bd2, bd3;
    auto ldb = [&](int k0, int r, uint2& q_out, _Float16& d_out) {
        const int grow = n0 + r;
        const int gc = min(grow, NINT - 1);
        const int qoff = gc * qs_row_stride_u32 + (k0 >> 2) + 2 * sq;
        q_out = *reinterpret_cast<const uint2*>(qs + qoff);
        const _Float16 d_raw = scales[gc * scales_per_row_f16 + (k0 >> 5) + (sq >> 2)];
        d_out = (grow < NINT) ? d_raw : static_cast<_Float16>(0.0f);
    };
    auto store_a = [&]() {
        *reinterpret_cast<uint4*>(&sA[sr + 0][k_chunk]) = dequant_q8_8_to_u4(bq0, bd0);
        *reinterpret_cast<uint4*>(&sA[sr + 32][k_chunk]) = dequant_q8_8_to_u4(bq1, bd1);
        *reinterpret_cast<uint4*>(&sA[sr + 64][k_chunk]) = dequant_q8_8_to_u4(bq2, bd2);
        *reinterpret_cast<uint4*>(&sA[sr + 96][k_chunk]) = dequant_q8_8_to_u4(bq3, bd3);
    };
    auto load_a = [&](int k0) {
        ldb(k0, sr + 0, bq0, bd0);
        ldb(k0, sr + 32, bq1, bd1);
        ldb(k0, sr + 64, bq2, bd2);
        ldb(k0, sr + 96, bq3, bd3);
    };

    // ---- activation staging into sB (tokens, T1 load_x slot map) ----
    uint4 ra0, ra1, ra2, ra3;
    auto ldx = [&](int k0, int r) -> uint4 {
        const int grow = m0 + r;
        const int gc = min(grow, M - 1);
        const float sc = (grow < M) ? x_scale : 0.0f;
        return ld_f32_8_to_f16_u4_scaled(X + gc * K + k0 + k_chunk, sc);
    };
    auto store_b = [&]() {
        *reinterpret_cast<uint4*>(&sB[sr + 0][k_chunk]) = ra0;
        *reinterpret_cast<uint4*>(&sB[sr + 32][k_chunk]) = ra1;
        *reinterpret_cast<uint4*>(&sB[sr + 64][k_chunk]) = ra2;
        *reinterpret_cast<uint4*>(&sB[sr + 96][k_chunk]) = ra3;
    };
    auto load_b = [&](int k0) {
        ra0 = ldx(k0, sr + 0);
        ra1 = ldx(k0, sr + 32);
        ra2 = ldx(k0, sr + 64);
        ra3 = ldx(k0, sr + 96);
    };

    {
        load_a(0);
        store_a();
        load_b(0);
        store_b();
        lds_barrier();
    }

    f32x8_t acc[WM_TILES][WN_TILES];
#pragma unroll
    for (int i = 0; i < WM_TILES; ++i)
#pragma unroll
        for (int j = 0; j < WN_TILES; ++j)
            acc[i][j] = f32x8_t{0, 0, 0, 0, 0, 0, 0, 0};

    const int ar = 64 * wm + l16;  // A row base (interleaved weight rows)
    const int br = 32 * wn + l16;  // B row base (token rows)

    auto tile_body = [&](int kn, auto pf_tag) {
        constexpr bool PF = decltype(pf_tag)::value;
        if constexpr (PF) { DUBU_T1_SETPRIO_HIGH(); }
#pragma unroll
        for (int ks = 0; ks < BK; ks += 16) {
            const frag_t b0 = Ops::load_frag(&sB[br + 0][ks]);
            const frag_t b1 = Ops::load_frag(&sB[br + 16][ks]);

            const frag_t a0 = Ops::load_frag(&sA[ar + 0][ks]);
            acc[0][0] = Ops::mma(a0, b0, acc[0][0]);
            acc[0][1] = Ops::mma(a0, b1, acc[0][1]);
            if constexpr (PF) {
                if (ks == 0) { ra0 = ldx(kn, sr + 0); ldb(kn, sr + 0, bq0, bd0); }
                else if (ks == 16) { ra1 = ldx(kn, sr + 32); ldb(kn, sr + 32, bq1, bd1); }
                else if (ks == 32) { ra2 = ldx(kn, sr + 64); ldb(kn, sr + 64, bq2, bd2); }
                else { ra3 = ldx(kn, sr + 96); ldb(kn, sr + 96, bq3, bd3); }
            }

            const frag_t a1 = Ops::load_frag(&sA[ar + 16][ks]);
            acc[1][0] = Ops::mma(a1, b0, acc[1][0]);
            acc[1][1] = Ops::mma(a1, b1, acc[1][1]);

            const frag_t a2 = Ops::load_frag(&sA[ar + 32][ks]);
            acc[2][0] = Ops::mma(a2, b0, acc[2][0]);
            acc[2][1] = Ops::mma(a2, b1, acc[2][1]);

            const frag_t a3 = Ops::load_frag(&sA[ar + 48][ks]);
            acc[3][0] = Ops::mma(a3, b0, acc[3][0]);
            acc[3][1] = Ops::mma(a3, b1, acc[3][1]);
        }
        if constexpr (PF) { DUBU_T1_SETPRIO_LOW(); }
    };

    int k0 = 0;
    for (; k0 + BK < K; k0 += BK) {
        tile_body(k0 + BK, T1PrefetchTag<true>{});
        lds_barrier();
        store_a();
        store_b();
        lds_barrier();
    }
    tile_body(k0, T1PrefetchTag<false>{});

    // ---- fused epilogue: GLU from accumulator VGPR pairs (e, e+4), LDS transpose ----
    // sA/sB are dead; the same LDS storage becomes the [token][feature] transpose tile.
    lds_barrier();
    float(*sh_out)[OUT_STRIDE] = sh.out;
#pragma unroll
    for (int i = 0; i < WM_TILES; ++i) {
#pragma unroll
        for (int j = 0; j < WN_TILES; ++j) {
            const int t_local = 32 * wn + 16 * j + l16;
#pragma unroll
            for (int e = 0; e < 4; ++e) {
                const float u = acc[i][j][e] * inv_scale;      // rows 0..7: up
                const float g = acc[i][j][e + 4] * inv_scale;  // rows 8..15: gate
                float res;
                if constexpr (ACTTYPE == 1) {
                    const float inner = 0.7978846f * (g + 0.044715f * g * g * g);
                    res = 0.5f * g * (1.0f + tanh_safe_expf_f32(inner)) * u;
                } else {
                    res = silu_expf_f32(g) * u;
                }
                const int f_local = 8 * (4 * wm + i) + (2 * e + hi);
                sh_out[t_local][f_local] = res;
            }
        }
    }
    lds_barrier();
    const int row_in_pass = tid >> 4;  // 0..15
    const int vec_col = tid & 15;      // 0..15
    const int f_valid = min(f0 + 64, N) - f0;
#pragma unroll
    for (int p = 0; p < 8; ++p) {
        const int t_local = 16 * p + row_in_pass;
        const int tg = m0 + t_local;
        const int f_off = 4 * vec_col;
        if (tg < M && f_off < f_valid) {
            const float2 lo = *reinterpret_cast<const float2*>(&sh_out[t_local][f_off]);
            const float2 hi = *reinterpret_cast<const float2*>(&sh_out[t_local][f_off + 2]);
            *reinterpret_cast<float4*>(&Y[static_cast<int64_t>(tg) * N + f0 + f_off]) =
                make_float4(lo.x, lo.y, hi.x, hi.y);
        }
    }
#else
    (void)X; (void)qs; (void)scales; (void)Y;
    (void)M; (void)N; (void)K; (void)qs_row_stride_u32; (void)scales_per_row_f16;
    (void)x_scale; (void)inv_scale;
#endif
}

extern "C" __global__ void __launch_bounds__(256)
gemm_q8_0_t1_gate_up_128x128_bk64_geglu(
    const float* __restrict__ X,
    const uint32_t* __restrict__ qs,
    const _Float16* __restrict__ scales,
    float* __restrict__ Y,
    int M, int N, int K,
    int qs_row_stride_u32,
    int scales_per_row_f16,
    float x_scale,
    float inv_scale)
{
    t1_gate_up_128x128_bk64_impl<1>(
        X, qs, scales, Y, M, N, K,
        qs_row_stride_u32, scales_per_row_f16, x_scale, inv_scale);
}

extern "C" __global__ void __launch_bounds__(256)
gemm_q8_0_t1_gate_up_128x128_bk64_swiglu(
    const float* __restrict__ X,
    const uint32_t* __restrict__ qs,
    const _Float16* __restrict__ scales,
    float* __restrict__ Y,
    int M, int N, int K,
    int qs_row_stride_u32,
    int scales_per_row_f16,
    float x_scale,
    float inv_scale)
{
    t1_gate_up_128x128_bk64_impl<0>(
        X, qs, scales, Y, M, N, K,
        qs_row_stride_u32, scales_per_row_f16, x_scale, inv_scale);
}
"##;

#[cfg(test)]
mod tests {
    use super::*;
    use std::collections::BTreeSet;

    // ---- software IEEE f16 rounding (host only, no external crates) ----

    fn f32_to_f16_bits_rne(x: f32) -> u16 {
        let b = x.to_bits();
        let sign = ((b >> 16) & 0x8000) as u16;
        let exp = ((b >> 23) & 0xff) as i32;
        let man = b & 0x007f_ffff;
        if exp == 0xff {
            return if man != 0 {
                sign | 0x7e00
            } else {
                sign | 0x7c00
            };
        }
        let mut e = exp - 127 + 15;
        if e >= 0x1f {
            return sign | 0x7c00;
        }
        if e <= 0 {
            if e < -10 {
                return sign;
            }
            let m = man | 0x0080_0000;
            let shift = (14 - e) as u32;
            let half = 1u32 << (shift - 1);
            let mut rounded = m >> shift;
            let rem = m & ((1 << shift) - 1);
            if rem > half || (rem == half && (rounded & 1) == 1) {
                rounded += 1;
            }
            return sign | (rounded as u16);
        }
        let mut m = man >> 13;
        let rem = man & 0x1fff;
        if rem > 0x1000 || (rem == 0x1000 && (m & 1) == 1) {
            m += 1;
            if m == 0x400 {
                m = 0;
                e += 1;
                if e >= 0x1f {
                    return sign | 0x7c00;
                }
            }
        }
        sign | ((e as u16) << 10) | (m as u16)
    }

    fn f16_bits_to_f32(b: u16) -> f32 {
        let sign = ((b >> 15) & 1) as u32;
        let exp = ((b >> 10) & 0x1f) as u32;
        let man = (b & 0x3ff) as u32;
        let bits = if exp == 0 {
            if man == 0 {
                sign << 31
            } else {
                // subnormal: normalize
                let mut m = man;
                let mut e = 127 - 15 + 1;
                while m & 0x400 == 0 {
                    m <<= 1;
                    e -= 1;
                }
                m &= 0x3ff;
                (sign << 31) | ((e as u32) << 23) | (m << 13)
            }
        } else if exp == 0x1f {
            (sign << 31) | (0xff << 23) | (man << 13)
        } else {
            (sign << 31) | ((exp + 127 - 15) << 23) | (man << 13)
        };
        f32::from_bits(bits)
    }

    fn round_f16(x: f32) -> f32 {
        f16_bits_to_f32(f32_to_f16_bits_rne(x))
    }

    #[test]
    fn f16_conversion_rounds_to_nearest_even() {
        assert_eq!(f32_to_f16_bits_rne(0.0), 0x0000);
        assert_eq!(f32_to_f16_bits_rne(-0.0), 0x8000);
        assert_eq!(f32_to_f16_bits_rne(1.0), 0x3c00);
        assert_eq!(f32_to_f16_bits_rne(-2.0), 0xc000);
        assert_eq!(f32_to_f16_bits_rne(0.5), 0x3800);
        assert_eq!(f32_to_f16_bits_rne(65504.0), 0x7bff);
        assert_eq!(f32_to_f16_bits_rne(1.0e9), 0x7c00);
        // 1 + 2^-11 is a tie between 1.0 and 1 + 2^-10 -> rounds to even (1.0).
        assert_eq!(f32_to_f16_bits_rne(1.0 + 1.0 / 2048.0), 0x3c00);
        // 1 + 3 * 2^-11 is a tie between 1 + 2^-10 and 1 + 2^-9 -> even upper.
        assert_eq!(f32_to_f16_bits_rne(1.0 + 3.0 / 2048.0), 0x3c02);
        for &v in &[0.0f32, 1.0, -1.5, 0.125, 23.5, -65504.0, 5.9604645e-8] {
            assert_eq!(f16_bits_to_f32(f32_to_f16_bits_rne(v)), round_f16(v));
        }
        assert_eq!(
            f16_bits_to_f32(f32_to_f16_bits_rne(5.9604645e-8)),
            5.9604645e-8
        );
        for bits in [0x0001u16, 0x03ff, 0x0400, 0x3c00, 0xbc00, 0x7bff, 0xfbff] {
            assert_eq!(f32_to_f16_bits_rne(f16_bits_to_f32(bits)), bits);
        }
    }

    // ---- geometry / permutation tests ----

    #[test]
    fn geometry_constants_match_t1_budget() {
        assert_eq!(GU_ROWS_PER_TILE, 128);
        assert_eq!(GU_FEATURES_PER_TILE, 64);
        assert_eq!(GU_TOKENS_PER_TILE, 128);
        assert_eq!(GU_LDK, 72);
        assert_eq!(GU_WAVES, 8);
        assert_eq!(GU_WAVES_M * 64, GU_ROWS_PER_TILE);
        assert_eq!(GU_WAVES_N * 32, GU_TOKENS_PER_TILE);
        assert_eq!(GU_WAVE_M_TILES * 16 * GU_WAVES_M, GU_ROWS_PER_TILE);
        assert_eq!(GU_WAVE_N_TILES * 16 * GU_WAVES_N, GU_TOKENS_PER_TILE);
        assert_eq!(GU_ACC_VGPRS, 64);
        assert_eq!(GU_LDS_BYTES, 36_864);
        assert_eq!(GU_EPILOGUE_LDS_BYTES, 35_840);
        const { assert!(GU_EPILOGUE_LDS_BYTES <= GU_LDS_BYTES) };
        assert_eq!(
            (GU_OUT_STRIDE * 4) % 8,
            0,
            "float2 reads must be 8 B aligned"
        );
        assert_eq!(GU_OUT_STRIDE % 32, 6);
    }

    #[test]
    fn gate_up_pair_permutation_is_bijection_and_pairs_plus8() {
        for rows in [8usize, 16, 24, 64, 256, 21504] {
            let total = 2 * rows;
            let mut seen = vec![false; total];
            for feature in 0..rows {
                let up = gate_up_row_slot(false, feature);
                let gate = gate_up_row_slot(true, feature);
                assert_eq!(gate, up + 8, "gate row must be up row + 8");
                assert_eq!(up / 16, gate / 16, "pair must share a 16-row block");
                for slot in [up, gate] {
                    assert!(slot < total);
                    assert!(!seen[slot], "duplicate slot {slot}");
                    seen[slot] = true;
                    let (is_gate, f) = gate_up_row_decode(slot);
                    assert_eq!(f, feature);
                    assert_eq!(is_gate, slot == gate);
                }
            }
            assert!(seen.into_iter().all(|v| v));
            // Every 16-row block holds 8 up rows then 8 gate rows.
            for sub in 0..16 {
                let (is_gate, f) = gate_up_row_decode(sub);
                assert_eq!(is_gate, sub >= 8);
                assert_eq!(f, sub % 8);
            }
            assert_eq!(gate_up_row_decode(16), (false, 8));
            assert_eq!(gate_up_row_decode(24), (true, 8));
        }
        // The first feature pair of gemma-4's 21504-feature FFN.
        assert_eq!(gate_up_row_slot(false, 0), 0);
        assert_eq!(gate_up_row_slot(true, 0), 8);
        assert_eq!(gate_up_row_slot(false, 7), 7);
        assert_eq!(gate_up_row_slot(true, 7), 15);
        assert_eq!(gate_up_row_slot(false, 8), 16);
        assert_eq!(gate_up_row_slot(true, 21503), 43007);
    }

    #[test]
    fn interleave_gate_up_soa_copies_rows_verbatim() {
        for &(rows, row_len) in &[(8usize, 4usize), (24, 16), (64, 8), (21504 / 8, 12)] {
            let up: Vec<u32> = (0..rows * row_len)
                .map(|i| (i as u32).wrapping_mul(0x9e37_79b9) ^ 0x1111_0000)
                .collect();
            let gate: Vec<u32> = (0..rows * row_len)
                .map(|i| (i as u32).wrapping_mul(0x85eb_ca6b) ^ 0x2222_0000)
                .collect();
            let out = interleave_gate_up_soa(&up, &gate, row_len).expect("valid rows");
            assert_eq!(out.len(), 2 * rows * row_len);
            for slot in 0..2 * rows {
                let (is_gate, feature) = gate_up_row_decode(slot);
                let src = if is_gate { &gate } else { &up };
                let row = &src[feature * row_len..(feature + 1) * row_len];
                assert_eq!(&out[slot * row_len..(slot + 1) * row_len], row);
                assert_eq!(slot, gate_up_row_slot(is_gate, feature));
            }
            // Row count composes: features decode back exactly once.
            let mut features = BTreeSet::new();
            for slot in 0..2 * rows {
                features.insert(gate_up_row_decode(slot).1);
            }
            assert_eq!(features.len(), rows);
        }
        // Invalid shapes are rejected.
        assert!(interleave_gate_up_soa::<u8>(&[], &[], 4).is_none());
        assert!(interleave_gate_up_soa::<u8>(&[0; 8], &[0; 8], 0).is_none());
        assert!(interleave_gate_up_soa::<u8>(&[0; 8], &[0; 4], 4).is_none());
        assert!(interleave_gate_up_soa::<u8>(&[0; 12], &[0; 12], 4).is_none());
        // 16 rows / row_len 4 = 4 features (not a multiple of 8 blocks? rows=4 -> rejected).
        assert!(interleave_gate_up_soa::<u8>(&[0; 16], &[0; 16], 4).is_none());
        // 32 rows / row_len 4 = 8 features -> accepted.
        assert!(interleave_gate_up_soa::<u8>(&[7; 32], &[9; 32], 4).is_some());
    }

    #[test]
    fn wmma_accumulator_pairs_e_p4_are_gate_up_of_same_output() {
        for wave in 0..GU_WAVES {
            for lane in 0..32 {
                let hi = lane >> 4;
                let wm = wave & 1;
                let wn = wave >> 1;
                for i in 0..GU_WAVE_M_TILES {
                    let (up_row, gate_row) = gu_row_pair(0, hi);
                    assert_eq!(gate_row, up_row + 8);
                    for e in 0..4 {
                        let (r_up, r_gate) = gu_row_pair(e, hi);
                        assert_eq!(r_up, gu_wmma_d_row(e, hi));
                        assert_eq!(r_gate, gu_wmma_d_row(e + 4, hi));
                        assert_eq!(r_gate, r_up + 8);
                        // Both rows live in the wave's 64-row slice and same 16-row tile.
                        for r in [r_up, r_gate] {
                            assert!(r < 16);
                            let wave_row = 16 * i + r;
                            assert_eq!(wave_row / 16, i);
                            assert!(64 * wm + wave_row < GU_ROWS_PER_TILE);
                        }
                        // Global interleaved row -> (is_gate, feature) matches the epilogue.
                        let n0 = 128 * 3; // arbitrary feature tile
                        let f0 = 64 * 3;
                        let (is_gate_up, f_up) = gate_up_row_decode(n0 + 64 * wm + 16 * i + r_up);
                        let (is_gate_gate, f_gate) =
                            gate_up_row_decode(n0 + 64 * wm + 16 * i + r_gate);
                        assert!(!is_gate_up && is_gate_gate);
                        assert_eq!(f_up, f_gate);
                        assert_eq!(f_up, f0 + 8 * (4 * wm + i) + 2 * e + hi);
                        for j in 0..GU_WAVE_N_TILES {
                            let (feature, token) = gu_output_coords(wave, lane, i, j, e);
                            assert_eq!(feature, f_up - f0);
                            assert_eq!(token, 32 * wn + 16 * j + (lane & 15));
                        }
                    }
                }
            }
        }
    }

    #[test]
    fn output_coords_cover_64_features_x_128_tokens_exactly_once() {
        let mut seen = vec![0u16; GU_FEATURES_PER_TILE * GU_TOKENS_PER_TILE];
        for wave in 0..GU_WAVES {
            for lane in 0..32 {
                for i in 0..GU_WAVE_M_TILES {
                    for j in 0..GU_WAVE_N_TILES {
                        for e in 0..4 {
                            let (f, t) = gu_output_coords(wave, lane, i, j, e);
                            assert!(f < GU_FEATURES_PER_TILE && t < GU_TOKENS_PER_TILE);
                            seen[t * GU_FEATURES_PER_TILE + f] += 1;
                        }
                    }
                }
            }
        }
        assert!(
            seen.iter().all(|&c| c == 1),
            "epilogue pairing not bijective"
        );
    }

    #[test]
    fn fused_tile_grid_matches_two_t1_grids_and_dispatch_gate() {
        // gemma-4-31b q8-0 FFN gate/up at B=512: 4 token tiles x 336 feature-pair
        // tiles = 1344 blocks = 2 x (4 x 168) separate T1 blocks.
        assert_eq!(fused_tile_grid(512, 21504), (4, 336));
        assert_eq!(fused_grid_blocks(512, 21504), 1344);
        assert_eq!(fused_grid_blocks(512, 21504), 2 * 4 * 168);
        // Tail shapes.
        assert_eq!(fused_tile_grid(130, 24), (2, 1));
        assert_eq!(fused_tile_grid(64, 8), (1, 1));
        assert_eq!(fused_tile_grid(512, 64), (4, 1));
        assert_eq!(fused_tile_grid(512, 65), (4, 2));

        // Dispatch gate matrix.
        assert!(gate_up_fused_supported(true, 512, 21504, 5376, 1));
        assert!(gate_up_fused_supported(true, 64, 8, 64, 1));
        assert!(!gate_up_fused_supported(false, 512, 21504, 5376, 1)); // gfx12 etc.
        assert!(!gate_up_fused_supported(true, 63, 21504, 5376, 1)); // batch guard
        assert!(!gate_up_fused_supported(true, 32, 21504, 5376, 1));
        assert!(!gate_up_fused_supported(true, 512, 21500, 5376, 1)); // rows % 8
        assert!(!gate_up_fused_supported(true, 512, 0, 5376, 1));
        assert!(!gate_up_fused_supported(true, 512, 21504, 60, 1)); // cols % 64
        assert!(!gate_up_fused_supported(true, 512, 21504, 5376, 2)); // split-K baseline
        assert!(!gate_up_fused_supported(true, 512, 21504, 5376, 4));
    }

    #[test]
    fn epilogue_transpose_is_coalesced_and_spreads_all_32_lds_banks() {
        // Write-side: fixed (wave, i, j, e) scalar store across the 32 lanes of a
        // warp hits 32 distinct LDS banks (GU_OUT_STRIDE = 70, 70 % 32 = 6).
        for wave in 0..GU_WAVES {
            for i in 0..GU_WAVE_M_TILES {
                for j in 0..GU_WAVE_N_TILES {
                    for e in 0..4 {
                        let mut banks = BTreeSet::new();
                        for lane in 0..32 {
                            let (f, t) = gu_output_coords(wave, lane, i, j, e);
                            let idx = gu_epilogue_lds_index(t, f);
                            assert!(idx < GU_TOKENS_PER_TILE * GU_OUT_STRIDE);
                            banks.insert(idx % 32);
                        }
                        assert_eq!(banks.len(), 32, "warp store bank spread");
                    }
                }
            }
        }
        // Every (token, feature) slot is unique.
        let mut seen = vec![0u8; GU_TOKENS_PER_TILE * GU_OUT_STRIDE];
        for wave in 0..GU_WAVES {
            for lane in 0..32 {
                for i in 0..GU_WAVE_M_TILES {
                    for j in 0..GU_WAVE_N_TILES {
                        for e in 0..4 {
                            let (f, t) = gu_output_coords(wave, lane, i, j, e);
                            let idx = gu_epilogue_lds_index(t, f);
                            assert_eq!(seen[idx], 0, "duplicate LDS slot");
                            seen[idx] = 1;
                        }
                    }
                }
            }
        }
        // Read-side: 8 passes x 256 threads x 4 features cover the 8192 outputs once
        // with 16-thread contiguous float4 groups and 8 B-aligned float2 reads.
        let mut cover = vec![0u8; GU_TOKENS_PER_TILE * GU_FEATURES_PER_TILE];
        for tid in 0..GU_THREADS {
            let mut last_row: Option<usize> = None;
            for pass in 0..8 {
                let (t, f_off) = gu_epilogue_store_slot(tid, pass);
                assert!(t < GU_TOKENS_PER_TILE);
                assert!(f_off % 4 == 0 && f_off + 4 <= GU_FEATURES_PER_TILE);
                if let Some(prev) = last_row {
                    assert_eq!(t, prev + 16, "pass advances 16 token rows");
                }
                last_row = Some(t);
                // float2 reads at f_off and f_off + 2 must be 8 B aligned.
                for f2 in [f_off, f_off + 2] {
                    assert_eq!((gu_epilogue_lds_index(t, f2) * 4) % 8, 0);
                }
                for d in 0..4 {
                    cover[t * GU_FEATURES_PER_TILE + f_off + d] += 1;
                }
            }
        }
        assert!(cover.iter().all(|&c| c == 1));
        // Consecutive lanes cover consecutive float4 groups of the same token row.
        let (t0, f0) = gu_epilogue_store_slot(0, 3);
        let (t1, f1) = gu_epilogue_store_slot(15, 3);
        assert_eq!(t0, t1);
        assert_eq!(f0, 0);
        assert_eq!(f1, 60);
        let (t16, f16) = gu_epilogue_store_slot(16, 3);
        assert_eq!(t16, t0 + 1);
        assert_eq!(f16, 0);
    }

    // ---- activation math tests ----

    #[test]
    fn activation_formulas_match_reference_within_f32_tolerance() {
        let mut g = -12.0f32;
        while g <= 12.0 {
            // tanh_safe vs libm tanh.
            let libm = g.tanh();
            let safe = tanh_safe_f32(g);
            assert!((safe - libm).abs() <= 1.0e-6 + 1.0e-6 * libm.abs(), "g={g}");
            // gelu_tanh_f32 vs naive 0.5 g (1 + tanh(k (g + 0.044715 g^3))).
            let k = 0.797_884_6f32;
            let naive = 0.5f32 * g * (1.0f32 + (k * (g + 0.044715f32 * g * g * g)).tanh());
            let got = gelu_tanh_f32(g);
            assert!(
                (got - naive).abs() <= 2.0e-5 + 2.0e-5 * naive.abs(),
                "g={g} got={got} naive={naive}"
            );
            // silu vs explicit sigmoid form.
            let sig = g * (1.0f32 / (1.0f32 + (-g).exp()));
            let silu = silu_f32(g);
            assert!((silu - sig).abs() <= 1.0e-6 + 1.0e-6 * sig.abs(), "g={g}");
            g += 0.0625;
        }
        // Special values stay finite and ordered.
        assert_eq!(gelu_tanh_f32(0.0), 0.0);
        assert_eq!(silu_f32(0.0), 0.0);
        assert!(gelu_tanh_f32(-30.0).abs() < 1.0e-10);
        assert!((gelu_tanh_f32(30.0) - 30.0).abs() < 1.0e-4);
        assert!((silu_f32(30.0) - 30.0).abs() < 1.0e-4);
        let swiglu = gate_up_act_f32(GateUpAct::SwiGlu, 2.0, 3.0);
        assert_eq!(swiglu, silu_f32(2.0) * 3.0);
        let geglu = gate_up_act_f32(GateUpAct::GeGlu, 2.0, 3.0);
        assert_eq!(geglu, gelu_tanh_f32(2.0) * 3.0);
    }

    // ---- end-to-end host simulation: fused tile vs separate gate/up + activation ----

    struct Synthetic {
        features: usize,
        cols: usize,
        batch: usize,
        x: Vec<f32>,
        x_scale: f32,
        inv_scale: f32,
        up_qs: Vec<u8>,
        up_scales: Vec<u16>,
        gate_qs: Vec<u8>,
        gate_scales: Vec<u16>,
    }

    fn lcg(state: &mut u64) -> u32 {
        *state = state
            .wrapping_mul(6364136223846793005)
            .wrapping_add(1442695040888963407);
        (*state >> 32) as u32
    }

    fn make_synthetic(features: usize, cols: usize, batch: usize, seed: u64) -> Synthetic {
        let mut s = seed;
        let next_f = |state: &mut u64| -> f32 {
            let u = lcg(state) as f32 / u32::MAX as f32;
            (u - 0.5) * 2.0
        };
        let quant_row = |state: &mut u64, rows: usize, qs: &mut Vec<u8>, scales: &mut Vec<u16>| {
            for _ in 0..rows {
                for _ in 0..cols {
                    // int8 in -127..=127
                    let q = ((lcg(state) % 255) as i32 - 127) as i8;
                    qs.push(q as u8);
                }
                for _ in 0..cols / 32 {
                    // small positive f16-safe block scale
                    let sc = 0.001f32 + (lcg(state) % 20) as f32 * 0.001f32;
                    scales.push(f32_to_f16_bits_rne(sc));
                }
            }
        };
        let mut up_qs = Vec::with_capacity(features * cols);
        let mut up_scales = Vec::with_capacity(features * cols / 32);
        quant_row(&mut s, features, &mut up_qs, &mut up_scales);
        let mut gate_qs = Vec::with_capacity(features * cols);
        let mut gate_scales = Vec::with_capacity(features * cols / 32);
        quant_row(&mut s, features, &mut gate_qs, &mut gate_scales);
        let x: Vec<f32> = (0..batch * cols).map(|_| next_f(&mut s) * 1.5).collect();
        Synthetic {
            features,
            cols,
            batch,
            x,
            x_scale: 1.0,
            inv_scale: 1.0,
            up_qs,
            up_scales,
            gate_qs,
            gate_scales,
        }
    }

    fn dequant_rows(qs: &[u8], scales: &[u16], rows: usize, cols: usize) -> Vec<Vec<f32>> {
        (0..rows)
            .map(|row| {
                (0..cols)
                    .map(|k| {
                        let q = qs[row * cols + k] as i8 as f32;
                        let d = f16_bits_to_f32(scales[row * (cols / 32) + k / 32]);
                        round_f16(q * d)
                    })
                    .collect()
            })
            .collect()
    }

    fn x_f16_rows(s: &Synthetic) -> Vec<Vec<f32>> {
        (0..s.batch)
            .map(|t| {
                (0..s.cols)
                    .map(|k| round_f16(s.x[t * s.cols + k] * s.x_scale))
                    .collect()
            })
            .collect()
    }

    /// Canonical WMMA-like accumulation order: BK=64 tiles, 16-wide k substeps,
    /// ascending k inside each substep (identical for both paths).
    fn dot_tile_order(w: &[f32], x: &[f32], cols: usize) -> f32 {
        let mut acc = 0.0f32;
        let mut k0 = 0;
        while k0 < cols {
            let tile_end = (k0 + GU_BK).min(cols);
            let mut ks = k0;
            while ks < tile_end {
                let end = (ks + 16).min(tile_end);
                for k in ks..end {
                    acc += w[k] * x[k];
                }
                ks += 16;
            }
            k0 += GU_BK;
        }
        acc
    }

    fn separate_reference(s: &Synthetic, act: GateUpAct) -> Vec<f32> {
        let up_w = dequant_rows(&s.up_qs, &s.up_scales, s.features, s.cols);
        let gate_w = dequant_rows(&s.gate_qs, &s.gate_scales, s.features, s.cols);
        let xf = x_f16_rows(s);
        let mut y = vec![0.0f32; s.batch * s.features];
        for t in 0..s.batch {
            for f in 0..s.features {
                let up_acc = dot_tile_order(&up_w[f], &xf[t], s.cols);
                let gate_acc = dot_tile_order(&gate_w[f], &xf[t], s.cols);
                y[t * s.features + f] =
                    gate_up_act_f32(act, gate_acc * s.inv_scale, up_acc * s.inv_scale);
            }
        }
        y
    }

    /// Simulates the fused kernel block/wave/lane/i/j/e mapping from the interleaved
    /// weight buffers (permutation applied via `interleave_gate_up_soa`).
    fn fused_tile_reference(s: &Synthetic, act: GateUpAct) -> (Vec<f32>, Vec<u32>) {
        let up_qs_t = interleave_gate_up_soa(&s.up_qs, &s.gate_qs, s.cols).expect("interleave qs");
        let sc_t = interleave_gate_up_soa(&s.up_scales, &s.gate_scales, s.cols / 32)
            .expect("interleave scales");
        let inter_rows = 2 * s.features;
        let w_t = dequant_rows(&up_qs_t, &sc_t, inter_rows, s.cols);
        let xf = x_f16_rows(s);
        let mut y = vec![0.0f32; s.batch * s.features];
        let mut writes = vec![0u32; s.batch * s.features];
        let (num_token_tiles, num_feature_tiles) = fused_tile_grid(s.batch, s.features);
        for nt in 0..num_token_tiles {
            for nf in 0..num_feature_tiles {
                let m0 = nt * GU_TOKENS_PER_TILE;
                let n0 = nf * GU_ROWS_PER_TILE;
                let f0 = nf * GU_FEATURES_PER_TILE;
                for wave in 0..GU_WAVES {
                    let wm = wave & 1;
                    for lane in 0..32 {
                        let hi = lane >> 4;
                        for i in 0..GU_WAVE_M_TILES {
                            for j in 0..GU_WAVE_N_TILES {
                                for e in 0..4 {
                                    let (f_local, t_local) = gu_output_coords(wave, lane, i, j, e);
                                    let feature = f0 + f_local;
                                    let token = m0 + t_local;
                                    if token >= s.batch || feature >= s.features {
                                        continue;
                                    }
                                    let up_row = n0 + 64 * wm + 16 * i + gu_wmma_d_row(e, hi);
                                    let gate_row = up_row + 8;
                                    assert_eq!(gate_up_row_decode(up_row), (false, feature));
                                    assert_eq!(gate_up_row_decode(gate_row), (true, feature));
                                    let up_acc = dot_tile_order(&w_t[up_row], &xf[token], s.cols);
                                    let gate_acc =
                                        dot_tile_order(&w_t[gate_row], &xf[token], s.cols);
                                    y[token * s.features + feature] = gate_up_act_f32(
                                        act,
                                        gate_acc * s.inv_scale,
                                        up_acc * s.inv_scale,
                                    );
                                    writes[token * s.features + feature] += 1;
                                }
                            }
                        }
                    }
                }
            }
        }
        (y, writes)
    }

    /// f64 reference with the same f16-rounded operands and activation formula to
    /// bound the f32 accumulation tolerance.
    fn f64_reference(s: &Synthetic, act: GateUpAct) -> Vec<f64> {
        let up_w = dequant_rows(&s.up_qs, &s.up_scales, s.features, s.cols);
        let gate_w = dequant_rows(&s.gate_qs, &s.gate_scales, s.features, s.cols);
        let xf = x_f16_rows(s);
        let mut y = vec![0.0f64; s.batch * s.features];
        let tanh_safe64 = |x: f64| -> f64 {
            let ax = x.abs();
            let e = (-2.0f64 * ax).exp();
            let mag = (1.0f64 - e) / (1.0f64 + e);
            if x < 0.0 { -mag } else { mag }
        };
        let act64 = |g: f64, u: f64| -> f64 {
            match act {
                GateUpAct::SwiGlu => (g / (1.0 + (-g).exp())) * u,
                GateUpAct::GeGlu => {
                    let k = 0.797_884_6f64;
                    let inner = k * (g + 0.044715f64 * g * g * g);
                    0.5 * g * (1.0 + tanh_safe64(inner)) * u
                }
            }
        };
        for t in 0..s.batch {
            for f in 0..s.features {
                let mut up = 0.0f64;
                let mut gate = 0.0f64;
                for k in 0..s.cols {
                    up += up_w[f][k] as f64 * xf[t][k] as f64;
                    gate += gate_w[f][k] as f64 * xf[t][k] as f64;
                }
                y[t * s.features + f] = act64(gate * s.inv_scale as f64, up * s.inv_scale as f64);
            }
        }
        y
    }

    fn run_simulation(
        features: usize,
        cols: usize,
        batch: usize,
        act: GateUpAct,
        x_scale: f32,
        inv_scale: f32,
    ) {
        let mut s = make_synthetic(
            features,
            cols,
            batch,
            0x1234_5678_9abc_def1 ^ features as u64,
        );
        s.x_scale = x_scale;
        s.inv_scale = inv_scale;
        let y_sep = separate_reference(&s, act);
        let (y_fused, writes) = fused_tile_reference(&s, act);
        assert!(writes.iter().all(|&c| c == 1), "fused epilogue coverage");
        let mut bit_mismatch = 0usize;
        let mut max_abs = 0.0f32;
        for (a, b) in y_sep.iter().zip(y_fused.iter()) {
            if a.to_bits() != b.to_bits() {
                bit_mismatch += 1;
                max_abs = max_abs.max((a - b).abs());
            }
        }
        assert_eq!(
            bit_mismatch, 0,
            "fused vs separate must be bit-identical (act={act:?}, max_abs={max_abs})"
        );
        // Tolerance against the f64 reference over the same f16 operands.
        let y64 = f64_reference(&s, act);
        let mut max_rel = 0.0f64;
        let mut max_abs_err = 0.0f64;
        for (got, want) in y_fused.iter().zip(y64.iter()) {
            let err = (*got as f64 - *want).abs();
            max_abs_err = max_abs_err.max(err);
            if want.abs() > 1.0 {
                max_rel = max_rel.max(err / want.abs());
            }
        }
        assert!(
            max_rel < 2.0e-5,
            "relative error vs f64 {max_rel} (act={act:?})"
        );
        assert!(
            max_abs_err < 5.0e-4,
            "absolute error vs f64 {max_abs_err} (act={act:?})"
        );
    }

    #[test]
    fn fused_tile_matches_separate_gate_up_geglu_bit_exact() {
        run_simulation(24, 128, 130, GateUpAct::GeGlu, 1.0, 1.0);
        run_simulation(8, 128, 64, GateUpAct::GeGlu, 1.0, 1.0);
        run_simulation(24, 128, 130, GateUpAct::GeGlu, 1.0 / 32.0, 32.0);
    }

    #[test]
    fn fused_tile_matches_separate_gate_up_swiglu_bit_exact() {
        run_simulation(24, 128, 130, GateUpAct::SwiGlu, 1.0, 1.0);
        run_simulation(8, 128, 64, GateUpAct::SwiGlu, 1.0, 1.0);
        run_simulation(24, 128, 130, GateUpAct::SwiGlu, 1.0 / 32.0, 32.0);
    }

    #[test]
    fn kernel_source_is_the_compiled_prototype() {
        let src = T1_GATE_UP_FUSED_KERNEL_SRC;
        assert!(src.len() > 4000);
        assert!(src.contains("gemm_q8_0_t1_gate_up_128x128_bk64_geglu"));
        assert!(src.contains("gemm_q8_0_t1_gate_up_128x128_bk64_swiglu"));
        assert!(src.contains("t1_gate_up_128x128_bk64_impl"));
        assert!(src.contains("constexpr int OUT_STRIDE = 70;"));
        assert!(src.contains("0.7978846f"));
    }
}
