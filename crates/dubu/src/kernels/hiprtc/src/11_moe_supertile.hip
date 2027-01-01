// ---------------------------------------------------------------------------
// Qwen4 MoE prefill "expert super-tile" kernels (Wave 2A: T1-01 + T2-08).
// Metadata: GPU-built indirect descriptor array; each record is 68 u32 =
// [expert, cnt, (tok, slot)*32, 0, 0]; legacy tile16 records are 34 u32 =
// [expert, cnt, (tok, slot)*16].
// Scheduling: CTAs decode MALL-swizzled (tile, nb) coordinates from the GPU-built
// descriptor array; gridDim.x / nb_blocks carries n_first in its low 3 bits
// (legacy grids remain valid via clamping).
// ---------------------------------------------------------------------------
static __device__ __forceinline__ int st_clamp_n_first(int requested, int nb_blocks) {
    if (nb_blocks <= 0) return 1;
    int cap = requested < 1 ? 1 : (requested > 16 ? 16 : requested);
    int nf = 16;
    if (cap < 16) nf = (cap >= 8) ? 8 : ((cap >= 4) ? 4 : ((cap >= 2) ? 2 : 1));
    while (nf > 1 && (nf > nb_blocks || (nb_blocks % nf) != 0)) nf >>= 1;
    return nf;
}

static __device__ __forceinline__ int st_decode_n_first(int grid_tiles) {
    const int code = grid_tiles & 7;
    return (code == 0) ? 1 : ((code == 1) ? 2 : ((code == 2) ? 4 : ((code == 3) ? 8 : 16)));
}

// MALL-aware N-first tile coordinate swizzle matching the host-side bijection.
static __device__ __forceinline__ void st_mall_swizzle(
    int linear, int n_tiles, int nb_blocks, int n_first, int* tile_out, int* nb_out)
{
    if (n_tiles <= 0 || nb_blocks <= 0 || linear < 0 || linear >= n_tiles * nb_blocks) {
        *tile_out = 0;
        *nb_out = 0;
        return;
    }
    const int nf = st_clamp_n_first(n_first, nb_blocks);
    const int chunk = n_tiles * nf;
    const int chunk_idx = linear / chunk;
    const int within = linear - chunk_idx * chunk;
    *tile_out = within / nf;
    *nb_out = chunk_idx * nf + (within - (*tile_out) * nf);
}

// Symmetric A/B operand prefetch bound: the whole next block must fit in end_k.
static __device__ __forceinline__ bool st_prefetch_block_ok(int next_k, int end_k, int bk) {
    return next_k >= 0 && next_k <= end_k && (end_k - next_k) >= bk;
}

// Macro-step prefetch guard for a non-multiple end_k (BK * BK_STEP boundary).
static __device__ __forceinline__ bool st_macro_prefetch_ok(int k0, int end_k, int bk, int bk_step) {
    const int step = bk * (bk_step > 0 ? bk_step : 1);
    const long long next = static_cast<long long>(k0) + static_cast<long long>(step);
    if (next < 0 || next > static_cast<long long>(end_k)) return false;
    return static_cast<long long>(end_k) - next >= static_cast<long long>(bk);
}

// Balanced contiguous Stream-K task partition (q + r, first r workers get +1).
static __device__ __forceinline__ void st_streamk_range(
    int total_tasks, int workers, int worker, int* start_out, int* count_out)
{
    if (total_tasks <= 0 || workers <= 0 || worker < 0 || worker >= workers) {
        *start_out = 0;
        *count_out = 0;
        return;
    }
    const int q = total_tasks / workers;
    const int r = total_tasks % workers;
    *start_out = worker * q + (worker < r ? worker : r);
    *count_out = q + (worker < r ? 1 : 0);
}

static __device__ __forceinline__ float st_swiglu_val(float g, float u) {
    return (g / (1.0f + expf(-g))) * u;
}

static __device__ __forceinline__ float st_relu_sqr_tanh_clamp_val(float x, float limit) {
    if (x <= 0.0f) return 0.0f;
    const float c = (limit > 0.0f) ? (limit * tanh_safe_f32(x / limit)) : x;
    return c * c;
}

static __device__ __forceinline__ float st_fwht32_lane(float v, uint32_t lane) {
    float p1 = __shfl_xor(v, 1, 32);
    v = (lane & 1u) ? (p1 - v) : (v + p1);
    float p2 = __shfl_xor(v, 2, 32);
    v = (lane & 2u) ? (p2 - v) : (v + p2);
    float p4 = __shfl_xor(v, 4, 32);
    v = (lane & 4u) ? (p4 - v) : (v + p4);
    float p8 = __shfl_xor(v, 8, 32);
    v = (lane & 8u) ? (p8 - v) : (v + p8);
    float p16 = __shfl_xor(v, 16, 32);
    v = (lane & 16u) ? (p16 - v) : (v + p16);
    return v * 0.1767766952966369f;
}

static __device__ __forceinline__ void st_wave32_fwht32_q8_1_nosum_val(
    float v,
    int lane,
    size_t out_blk,
    uint32_t* act_q8_qs,
    float* act_q8_scales)
{
    v = st_fwht32_lane(v, static_cast<uint32_t>(lane));

    float amax = fabsf(v);
    amax = fmaxf(amax, __shfl_xor(amax, 1, 32));
    amax = fmaxf(amax, __shfl_xor(amax, 2, 32));
    amax = fmaxf(amax, __shfl_xor(amax, 4, 32));
    amax = fmaxf(amax, __shfl_xor(amax, 8, 32));
    amax = fmaxf(amax, __shfl_xor(amax, 16, 32));

    const float d = amax * (1.0f / 127.0f);
    const float inv_d = (amax > 0.0f) ? (127.0f / amax) : 0.0f;
    int32_t q = __float2int_rn(v * inv_d);
    if (q > 127) q = 127;
    if (q < -127) q = -127;

    uint32_t packed = static_cast<uint32_t>(static_cast<uint8_t>(q)) << ((lane & 3) * 8);
    packed |= __shfl_xor(packed, 1, 32);
    packed |= __shfl_xor(packed, 2, 32);
    if ((lane & 3) == 0) {
        act_q8_qs[out_blk * 8u + static_cast<size_t>(lane >> 2)] = packed;
    }
    if (lane == 0) {
        act_q8_scales[out_blk] = d;
    }
}

// Exact branchless SWAR unpack for 4 consecutive UProg24 weights: q in 0..15 -> 2*q - 15 (i8).
static __device__ __forceinline__ uint32_t st_swar_uprog24_4(uint32_t ph_b, uint32_t pl_b) {
    const uint32_t mh = (ph_b & 0x03u) | ((ph_b & 0x0Cu) << 6)
                      | ((ph_b & 0x30u) << 12) | ((ph_b & 0xC0u) << 18);
    const uint32_t ml = (pl_b & 0x03u) | ((pl_b & 0x0Cu) << 6)
                      | ((pl_b & 0x30u) << 12) | ((pl_b & 0xC0u) << 18);
    const uint32_t t = (mh << 3) | (ml << 1) | 0x01010101u;
    return (t & 0x0F0F0F0Fu) | (((~t) & 0x10101010u) * 0x0Fu);
}

static __device__ __forceinline__ uint4 st_unpack_uprog24_half_i8(uint32_t ph, uint32_t pl) {
    return make_uint4(
        st_swar_uprog24_4(ph, pl),
        st_swar_uprog24_4(ph >> 8, pl >> 8),
        st_swar_uprog24_4(ph >> 16, pl >> 16),
        st_swar_uprog24_4(ph >> 24, pl >> 24));
}

// Exact branchless SWAR unpack for 4 consecutive U3Sliced weights: u in 0..7 -> 2*u - 7 (i8).
static __device__ __forceinline__ uint32_t st_swar_u3_4(uint32_t w2_b, uint32_t w1_n) {
    const uint32_t mh = (w2_b & 0x03u) | ((w2_b & 0x0Cu) << 6)
                      | ((w2_b & 0x30u) << 12) | ((w2_b & 0xC0u) << 18);
    const uint32_t ml = (w1_n & 0x01u) | ((w1_n & 0x02u) << 7)
                      | ((w1_n & 0x04u) << 14) | ((w1_n & 0x08u) << 21);
    const uint32_t t = (mh << 2) | (ml << 1) | 0x01010101u;
    return (t & 0x07070707u) | (((~t) & 0x08080808u) * 0x1Fu);
}

static __device__ __forceinline__ uint4 st_unpack_u3_half_i8(uint32_t w2, uint32_t w1h) {
    return make_uint4(
        st_swar_u3_4(w2, w1h),
        st_swar_u3_4(w2 >> 8, w1h >> 4),
        st_swar_u3_4(w2 >> 16, w1h >> 8),
        st_swar_u3_4(w2 >> 24, w1h >> 12));
}

static __device__ __forceinline__ uint32_t st_dequant_q2_pk_f16(
    uint32_t q0, uint32_t q1, f16x2_t v_s, f16x2_t v_neg_bias_s)
{
    const uint32_t bits = 0x64006400u | q0 | (q1 << 16);
    const f16x2_t q_h2 = __builtin_bit_cast(f16x2_t, bits)
        - f16x2_t{static_cast<_Float16>(1024.0f), static_cast<_Float16>(1024.0f)};
    const f16x2_t res = q_h2 * v_s + v_neg_bias_s;
    return __builtin_bit_cast(uint32_t, res);
}

static __device__ __forceinline__ void st_dequant_uprog24_blk32_regs(
    uint32_t ph0, uint32_t ph1, uint32_t pl0, uint32_t pl1, float s, uint4 out[4])
{
    const f16x2_t vs = f16x2_t{static_cast<_Float16>(s), static_cast<_Float16>(s)};
    const f16x2_t vnb = f16x2_t{static_cast<_Float16>(-7.5f * s), static_cast<_Float16>(-7.5f * s)};
    const uint32_t ph_a[2] = {ph0, ph1};
    const uint32_t pl_a[2] = {pl0, pl1};
#pragma unroll
    for (int hf = 0; hf < 2; ++hf) {
        const uint32_t ph = ph_a[hf];
        const uint32_t pl = pl_a[hf];
        const uint32_t p0 = st_dequant_q2_pk_f16(((ph & 3u) << 2) | (pl & 3u),
                                                 (((ph >> 2) & 3u) << 2) | ((pl >> 2) & 3u), vs, vnb);
        const uint32_t p1 = st_dequant_q2_pk_f16((((ph >> 4) & 3u) << 2) | ((pl >> 4) & 3u),
                                                 (((ph >> 6) & 3u) << 2) | ((pl >> 6) & 3u), vs, vnb);
        const uint32_t p2 = st_dequant_q2_pk_f16((((ph >> 8) & 3u) << 2) | ((pl >> 8) & 3u),
                                                 (((ph >> 10) & 3u) << 2) | ((pl >> 10) & 3u), vs, vnb);
        const uint32_t p3 = st_dequant_q2_pk_f16((((ph >> 12) & 3u) << 2) | ((pl >> 12) & 3u),
                                                 (((ph >> 14) & 3u) << 2) | ((pl >> 14) & 3u), vs, vnb);
        const uint32_t p4 = st_dequant_q2_pk_f16((((ph >> 16) & 3u) << 2) | ((pl >> 16) & 3u),
                                                 (((ph >> 18) & 3u) << 2) | ((pl >> 18) & 3u), vs, vnb);
        const uint32_t p5 = st_dequant_q2_pk_f16((((ph >> 20) & 3u) << 2) | ((pl >> 20) & 3u),
                                                 (((ph >> 22) & 3u) << 2) | ((pl >> 22) & 3u), vs, vnb);
        const uint32_t p6 = st_dequant_q2_pk_f16((((ph >> 24) & 3u) << 2) | ((pl >> 24) & 3u),
                                                 (((ph >> 26) & 3u) << 2) | ((pl >> 26) & 3u), vs, vnb);
        const uint32_t p7 = st_dequant_q2_pk_f16((((ph >> 28) & 3u) << 2) | ((pl >> 28) & 3u),
                                                 (((ph >> 30) & 3u) << 2) | ((pl >> 30) & 3u), vs, vnb);
        out[hf * 2 + 0] = make_uint4(p0, p1, p2, p3);
        out[hf * 2 + 1] = make_uint4(p4, p5, p6, p7);
    }
}

static __device__ __forceinline__ uint32_t st_warp_inclusive_scan_u32(uint32_t v, int lane) {
    uint32_t t;
    t = __shfl_up(v, 1, 32);  if (lane >= 1)  v += t;
    t = __shfl_up(v, 2, 32);  if (lane >= 2)  v += t;
    t = __shfl_up(v, 4, 32);  if (lane >= 4)  v += t;
    t = __shfl_up(v, 8, 32);  if (lane >= 8)  v += t;
    t = __shfl_up(v, 16, 32); if (lane >= 16) v += t;
    return v;
}

// Single-CTA O(n_slots + n_experts) parallel builder:
// histogram -> 256-thread warp prefix scan -> parallel tile header write -> shared-atomic scatter.
// Writes both super-tile (68-stride) and legacy tile16 (34-stride) metadata + counts.
extern "C" __global__ void __launch_bounds__(256)
moe_supertile_build_kernel(
    const uint32_t* __restrict__ top_idx,
    uint32_t* __restrict__ super_meta,
    uint32_t* __restrict__ super_count,
    uint32_t* __restrict__ legacy_meta,
    uint32_t* __restrict__ legacy_count,
    int n_slots, int k_used, int n_experts)
{
    __shared__ uint32_t sh_cnt[512];
    __shared__ uint32_t sh_off_s[512];
    __shared__ uint32_t sh_cur_s[512];
    __shared__ uint32_t sh_off16[512];
    __shared__ uint32_t sh_cur16[512];
    __shared__ uint32_t sh_ws[16];
    __shared__ uint32_t sh_w16[16];

    const int tid = static_cast<int>(threadIdx.x);
    const int lane = tid & 31;
    const int wave = tid >> 5;

    sh_cnt[tid] = 0u;
    sh_cnt[tid + 256] = 0u;
    sh_cur_s[tid] = 0u;
    sh_cur_s[tid + 256] = 0u;
    sh_cur16[tid] = 0u;
    sh_cur16[tid + 256] = 0u;
    __syncthreads();

    for (int g = tid; g < n_slots; g += 256) {
        const uint32_t e = top_idx[g];
        if (e < 512u) atomicAdd(&sh_cnt[e], 1u);
    }
    __syncthreads();

    // Two 256-expert passes -> 16 warp sums scanned in warp 0.
    const uint32_t c0 = (tid < n_experts) ? sh_cnt[tid] : 0u;
    const uint32_t c1 = (tid + 256 < n_experts) ? sh_cnt[tid + 256] : 0u;
    const uint32_t ns0 = (c0 + 31u) >> 5;
    const uint32_t nt0 = (c0 + 15u) >> 4;
    const uint32_t ns1 = (c1 + 31u) >> 5;
    const uint32_t nt1 = (c1 + 15u) >> 4;

    const uint32_t ps0 = st_warp_inclusive_scan_u32(ns0, lane);
    const uint32_t pt0 = st_warp_inclusive_scan_u32(nt0, lane);
    const uint32_t ps1 = st_warp_inclusive_scan_u32(ns1, lane);
    const uint32_t pt1 = st_warp_inclusive_scan_u32(nt1, lane);

    if (lane == 31) {
        sh_ws[wave] = ps0;
        sh_w16[wave] = pt0;
        sh_ws[wave + 8] = ps1;
        sh_w16[wave + 8] = pt1;
    }
    __syncthreads();

    if (wave == 0) {
        const uint32_t ws_in = (lane < 16) ? sh_ws[lane] : 0u;
        const uint32_t wt_in = (lane < 16) ? sh_w16[lane] : 0u;
        const uint32_t ws_sc = st_warp_inclusive_scan_u32(ws_in, lane);
        const uint32_t wt_sc = st_warp_inclusive_scan_u32(wt_in, lane);
        if (lane < 16) {
            sh_ws[lane] = ws_sc - ws_in;
            sh_w16[lane] = wt_sc - wt_in;
        }
        if (lane == 15) {
            super_count[0] = ws_sc;
            legacy_count[0] = wt_sc;
        }
    }
    __syncthreads();

    const uint32_t off_s0 = sh_ws[wave] + (ps0 - ns0);
    const uint32_t off_t0 = sh_w16[wave] + (pt0 - nt0);
    const uint32_t off_s1 = sh_ws[wave + 8] + (ps1 - ns1);
    const uint32_t off_t1 = sh_w16[wave + 8] + (pt1 - nt1);

    sh_off_s[tid] = off_s0;
    sh_off16[tid] = off_t0;
    sh_off_s[tid + 256] = off_s1;
    sh_off16[tid + 256] = off_t1;

    if (tid < n_experts) {
        for (uint32_t j = 0; j < ns0; ++j) {
            uint32_t cnt = c0 - j * 32u;
            if (cnt > 32u) cnt = 32u;
            const uint32_t tm = (off_s0 + j) * 68u;
            super_meta[tm] = static_cast<uint32_t>(tid);
            super_meta[tm + 1u] = cnt;
        }
        for (uint32_t j = 0; j < nt0; ++j) {
            uint32_t cnt = c0 - j * 16u;
            if (cnt > 16u) cnt = 16u;
            const uint32_t tm = (off_t0 + j) * 34u;
            legacy_meta[tm] = static_cast<uint32_t>(tid);
            legacy_meta[tm + 1u] = cnt;
        }
    }
    if (tid + 256 < n_experts) {
        const uint32_t e = static_cast<uint32_t>(tid + 256);
        for (uint32_t j = 0; j < ns1; ++j) {
            uint32_t cnt = c1 - j * 32u;
            if (cnt > 32u) cnt = 32u;
            const uint32_t tm = (off_s1 + j) * 68u;
            super_meta[tm] = e;
            super_meta[tm + 1u] = cnt;
        }
        for (uint32_t j = 0; j < nt1; ++j) {
            uint32_t cnt = c1 - j * 16u;
            if (cnt > 16u) cnt = 16u;
            const uint32_t tm = (off_t1 + j) * 34u;
            legacy_meta[tm] = e;
            legacy_meta[tm + 1u] = cnt;
        }
    }
    __syncthreads();

    for (int g = tid; g < n_slots; g += 256) {
        const uint32_t e = top_idx[g];
        if (e < static_cast<uint32_t>(n_experts)) {
            const uint32_t tok = static_cast<uint32_t>(g / k_used);
            const uint32_t slot = static_cast<uint32_t>(g % k_used);
            const uint32_t ps = atomicAdd(&sh_cur_s[e], 1u);
            const uint32_t ts = sh_off_s[e] + (ps >> 5);
            const uint32_t ws = ts * 68u + 2u + (ps & 31u) * 2u;
            super_meta[ws] = tok;
            super_meta[ws + 1u] = slot;
            const uint32_t p16 = atomicAdd(&sh_cur16[e], 1u);
            const uint32_t t16 = sh_off16[e] + (p16 >> 4);
            const uint32_t w16 = t16 * 34u + 2u + (p16 & 15u) * 2u;
            legacy_meta[w16] = tok;
            legacy_meta[w16 + 1u] = slot;
        }
    }
}

// ---------------------------------------------------------------------------
// Wave 2A (T1-01): Double-buffered XOR-swizzled INT8 WMMA Super-Tile MoE
// (BM=32, BK=64, 256 threads = 8 Wave32s, 21.0 KiB LDS -> 3 WGs/CU on gfx11*).
// ---------------------------------------------------------------------------

// Stage 1: gate + up + SwiGLU + fused FWHT-32 + Q8_1 (no blocksum), DQ4 (UProg24).
// Coalesced 64 B sector layout: BM=32, BN=32, K_BIG=256 (4 threads/row x uint4 = 64 B/row).
// LDS: sG[32][256] (8K) + sU[32][256] (8K) + sX[32][128] (4K)
//    + sX_sc[32][4] f32 (512B) + sG_sc[32][8] u8 (256B) + sU_sc[32][8] u8 (256B)
//    = 21,504 B <= 21,845 B -> 3 WGs/CU (24 waves/CU).
// Epilogue reuses sG (8 KiB = [2][32][32] f32) and sU (8 KiB) to reduce k_half=0,1 and
// run fused SwiGLU + FWHT-32 + Q8_1 (1 block32 per tile row, zero extra LDS).
extern "C" __global__ void __launch_bounds__(256, 3)
moe_supertile_stage1_uprog24_wmma_i8(
    const uint32_t* __restrict__ gate_hi,
    const uint32_t* __restrict__ gate_lo,
    const uint32_t* __restrict__ gate_sc,
    const uint32_t* __restrict__ up_hi,
    const uint32_t* __restrict__ up_lo,
    const uint32_t* __restrict__ up_sc,
    const uint32_t* __restrict__ x_q8_qs,
    const float* __restrict__ x_q8_scales,
    const uint32_t* __restrict__ super_meta,
    const uint32_t* __restrict__ tile_count,
    uint32_t* __restrict__ act_q8_qs,
    float* __restrict__ act_q8_scales,
    int d_ff, int h, int k_used, int nb_blocks,
    uint32_t gu_bp_stride_u32, uint32_t gu_sc_stride_u32)
{
#if DUBU_HAS_WMMA
    const int grid_tiles = static_cast<int>(gridDim.x) / nb_blocks;
    const int n_first = st_decode_n_first(grid_tiles);
    int sw_tile = 0, sw_nb = 0;
    st_mall_swizzle(static_cast<int>(blockIdx.x), grid_tiles, nb_blocks, n_first, &sw_tile, &sw_nb);
    const int tile = sw_tile;
    const int nb = sw_nb;
    if (tile >= static_cast<int>(tile_count[0])) return;

    // Double-buffered BM=32, BN=64, BK=64 (8 Wave32s = 4 gate + 4 up, zero k_half split).
    // LDS: sX[2][32][64] (4 KiB) + sG[2][64][64] (8 KiB) + sU[2][64][64] (8 KiB)
    //    + sX_sc[2][32][2] (512 B) + sG_sc[2][64][2] (256 B) + sU_sc[2][64][2] (256 B)
    //    = 21,504 B <= 21,845 B -> 3 WGs/CU (24 waves/CU) on RDNA3/3.5/4.
    constexpr int BM = 32, BN = 64, BK = 64;
    __shared__ int8_t sX[2][BM][BK] __attribute__((aligned(16)));
    __shared__ int8_t sG[2][BN][BK] __attribute__((aligned(16)));
    __shared__ int8_t sU[2][BN][BK] __attribute__((aligned(16)));
    __shared__ float sX_sc[2][BM][2];
    __shared__ uint8_t sG_sc[2][BN][2];
    __shared__ uint8_t sU_sc[2][BN][2];

    const int n0 = nb * BN;
    const int tid = static_cast<int>(threadIdx.x);
    const int lane = tid & 31;
    const int wave = tid >> 5;
    const int l16 = lane & 15;
    const int hi = lane >> 4;

    const int tm = tile * 68;
    const size_t exp_id = static_cast<size_t>(super_meta[tm]);
    const int cnt = static_cast<int>(super_meta[tm + 1]);
    const bool has_s1 = (cnt > 16);

    const size_t bp_exp = exp_id * static_cast<size_t>(gu_bp_stride_u32);
    const size_t sc_exp = exp_id * static_cast<size_t>(gu_sc_stride_u32);
    const int bpr = h >> 5;
    const int x_qs_stride = h >> 2;

    // X loader (tid < 128): 32 rows x 4 uint4 = 64 B/row.
    const int sr = tid >> 2;
    const int sq4 = tid & 3;
    const int bh_x = sq4 >> 1;
    const int half_x = sq4 & 1;
    const int sw_x = (sq4 ^ (sr & 3)) << 4;
    const bool x_loader = (tid < 128);
    const bool x_valid = x_loader && (sr < cnt);
    const size_t tok_id = x_valid ? static_cast<size_t>(super_meta[tm + 2 + sr * 2]) : 0u;

    // Weight loader (all 256 threads): 128 threads/matrix = 64 rows x 2 blk32.
    const bool is_up = (tid >= 128);
    const int t2 = tid & 127;
    const int wr = t2 >> 1;      // 0..63
    const int bh_w = t2 & 1;     // 0..1
    const int grow = n0 + wr;
    const bool r_valid = (grow < d_ff);
    const int rq = grow >> 2;
    const uint32_t s_sh = static_cast<uint32_t>((grow & 3) * 8);
    const int sw_w0 = ((bh_w * 2 + 0) ^ (wr & 3)) << 4;
    const int sw_w1 = ((bh_w * 2 + 1) ^ (wr & 3)) << 4;
    const uint32_t* my_hi = (is_up ? up_hi : gate_hi) + bp_exp;
    const uint32_t* my_lo = (is_up ? up_lo : gate_lo) + bp_exp;
    const uint32_t* my_sc = (is_up ? up_sc : gate_sc) + sc_exp;

    uint4 qx = make_uint4(0u, 0u, 0u, 0u);
    float dx = 0.0f;
    uint32_t ph0 = 0u, ph1 = 0u, pl0 = 0u, pl1 = 0u, sc_raw = 0u;

    auto load_tile = [&](int k0) {
        if (x_valid) {
            qx = *reinterpret_cast<const uint4*>(
                x_q8_qs + tok_id * x_qs_stride + (k0 >> 2) + sq4 * 4);
            if (half_x == 0) dx = x_q8_scales[tok_id * bpr + (k0 >> 5) + bh_x];
        }
        if (r_valid) {
            const int blk = (k0 >> 5) + bh_w;
            sc_raw = my_sc[static_cast<size_t>(rq * bpr + blk)];
            const size_t bp_off = static_cast<size_t>(grow * bpr + blk) * 2u;
            ph0 = my_hi[bp_off];
            ph1 = my_hi[bp_off + 1u];
            pl0 = my_lo[bp_off];
            pl1 = my_lo[bp_off + 1u];
        }
    };

    auto store_tile = [&](int buf) {
        const uint4 z4 = make_uint4(0u, 0u, 0u, 0u);
        if (x_loader) {
            if (x_valid) {
                *reinterpret_cast<uint4*>(&sX[buf][sr][sw_x]) = qx;
            } else {
                *reinterpret_cast<uint4*>(&sX[buf][sr][sw_x]) = z4;
            }
            if (half_x == 0) sX_sc[buf][sr][bh_x] = x_valid ? dx : 0.0f;
        }
        int8_t (*dstW)[BK] = is_up ? sU[buf] : sG[buf];
        uint8_t (*dstS)[2] = is_up ? sU_sc[buf] : sG_sc[buf];
        if (r_valid) {
            *reinterpret_cast<uint4*>(&dstW[wr][sw_w0]) = st_unpack_uprog24_half_i8(ph0, pl0);
            *reinterpret_cast<uint4*>(&dstW[wr][sw_w1]) = st_unpack_uprog24_half_i8(ph1, pl1);
            dstS[wr][bh_w] = static_cast<uint8_t>((sc_raw >> s_sh) & 0xFFu);
        } else {
            *reinterpret_cast<uint4*>(&dstW[wr][sw_w0]) = z4;
            *reinterpret_cast<uint4*>(&dstW[wr][sw_w1]) = z4;
            dstS[wr][bh_w] = 0u;
        }
    };

    f32x8_t acc0 = f32x8_t{0, 0, 0, 0, 0, 0, 0, 0};
    f32x8_t acc1 = f32x8_t{0, 0, 0, 0, 0, 0, 0, 0};

    load_tile(0);
    store_tile(0);
    lds_barrier();

    const int is_up_w = wave >> 2;
    const int wn = wave & 3;
    const int br = wn * 16 + l16;
    const int r_mask = l16 & 3;
    int buf = 0;

    for (int k0 = 0; k0 < h; k0 += BK) {
        const int next_k = k0 + BK;
        const bool pf_a = st_prefetch_block_ok(next_k, h, BK);
        const bool pf_b = st_prefetch_block_ok(next_k, h, BK);
        const bool more = pf_a && pf_b;
        const int nbuf = buf ^ 1;
        if (more) load_tile(k0 + BK);

        int8_t (*myW)[BK] = is_up_w ? sU[buf] : sG[buf];
        uint8_t (*myS)[2] = is_up_w ? sU_sc[buf] : sG_sc[buf];
#pragma clang loop unroll(disable)
        for (int b_sub = 0; b_sub < 2; ++b_sub) {
            i32x8_t iw0 = {0, 0, 0, 0, 0, 0, 0, 0};
            i32x8_t iw1 = {0, 0, 0, 0, 0, 0, 0, 0};
#pragma unroll
            for (int ks = 0; ks < 2; ++ks) {
                const int c = (b_sub << 1) | ks;
                const int sw_k = ((c ^ r_mask) << 4) + wmma_k_offset(hi);
                const WmmaI8Ops::frag_t wv = WmmaI8Ops::load_frag(&myW[br][sw_k]);
                const WmmaI8Ops::frag_t x0 = WmmaI8Ops::load_frag(&sX[buf][l16][sw_k]);
                iw0 = WmmaI8Ops::mma(x0, wv, iw0);
                if (has_s1) {
                    const WmmaI8Ops::frag_t x1 = WmmaI8Ops::load_frag(&sX[buf][16 + l16][sw_k]);
                    iw1 = WmmaI8Ops::mma(x1, wv, iw1);
                }
            }
            const float swf = 0.5f * unpack_ue5m3_f32(myS[br][b_sub]);
#pragma unroll
            for (int e = 0; e < 8; ++e) {
                const int mr = wmma_d_row(e, hi);
                acc0[e] = fmaf(static_cast<float>(iw0[e]), sX_sc[buf][mr][b_sub] * swf, acc0[e]);
                if (has_s1) {
                    acc1[e] = fmaf(static_cast<float>(iw1[e]), sX_sc[buf][16 + mr][b_sub] * swf, acc1[e]);
                }
            }
        }
        if (more) {
            store_tile(nbuf);
            lds_barrier();
            buf = nbuf;
        }
    }

    // Reuse sG (8 KiB = 32 x 64 f32) and sU (8 KiB = 32 x 64 f32) for SwiGLU + FWHT-32 + Q8_1.
    lds_barrier();
    float* sh_g = reinterpret_cast<float*>(&sG[0][0][0]);
    float* sh_u = reinterpret_cast<float*>(&sU[0][0][0]);
    float* my_sh = is_up_w ? sh_u : sh_g;
    const int col_local = wn * 16 + l16;
    const int col_global = n0 + col_local;
#pragma unroll
    for (int e = 0; e < 8; ++e) {
        const int lm = wmma_d_row(e, hi);
        my_sh[lm * 64 + col_local] = (lm < cnt && col_global < d_ff) ? acc0[e] : 0.0f;
    }
    if (has_s1) {
#pragma unroll
        for (int e = 0; e < 8; ++e) {
            const int lm = 16 + wmma_d_row(e, hi);
            my_sh[lm * 64 + col_local] = (lm < cnt && col_global < d_ff) ? acc1[e] : 0.0f;
        }
    }
    lds_barrier();

    const int n_blks_dff = d_ff >> 5;
    const int blk_x0 = n0 >> 5;
    for (int idx = wave; idx < cnt * 2; idx += 8) {
        const int lm = idx >> 1;
        const int b_loc = idx & 1;
        const size_t sl = static_cast<size_t>(super_meta[tm + 2 + lm * 2]) * static_cast<size_t>(k_used)
            + static_cast<size_t>(super_meta[tm + 3 + lm * 2]);
        const int off = lm * 64 + b_loc * 32 + lane;
        const float g = sh_g[off];
        const float u = sh_u[off];
        st_wave32_fwht32_q8_1_nosum_val(st_swiglu_val(g, u), lane, sl * n_blks_dff + blk_x0 + b_loc, act_q8_qs, act_q8_scales);
    }
#endif
}

// Stage 1 (ungated): up_proj DQ3 (U3Sliced) + relu_sqr_tanh_clamp + fused FWHT-32 + Q8_1 (NemoChonk).
// Tile geometry: BM=32, BN=128, BK=64 double-buffered (8 Wave32s = 256 threads, zero k_half split).
// Coalesced Row-Quad U3Sliced load: r_in_q = tid & 3 reads 4 adjacent rows contiguously (16 B uint4).
// LDS: sW[2][128][64] (16 KiB) + sX[2][32][64] (4 KiB) + sX_sc[2][32][2] (512 B) + sW_sc[2][128][2] (512 B)
//    = 21,504 B <= 21,845 B -> 3 WGs/CU (24 waves/CU) on RDNA3/3.5/4.
// Epilogue reuses sW (16 KiB = 32 x 128 f32) to emit 4 block32s per row via fused FWHT-32 + Q8_1.
extern "C" __global__ void __launch_bounds__(256, 3)
moe_supertile_stage1_u3_ungated_wmma_i8(
    const uint32_t* __restrict__ up_b2,
    const uint32_t* __restrict__ up_b1,
    const uint32_t* __restrict__ up_sc,
    const uint32_t* __restrict__ x_q8_qs,
    const float* __restrict__ x_q8_scales,
    const uint32_t* __restrict__ super_meta,
    const uint32_t* __restrict__ tile_count,
    uint32_t* __restrict__ act_q8_qs,
    float* __restrict__ act_q8_scales,
    int d_ff, int h, int k_used, int nb_blocks,
    uint32_t up_b2_u32_stride, uint32_t up_b1_u32_stride, uint32_t up_sc_stride_u32,
    float limit)
{
#if DUBU_HAS_WMMA
    const int grid_tiles = static_cast<int>(gridDim.x) / nb_blocks;
    const int n_first = st_decode_n_first(grid_tiles);
    int sw_tile = 0, sw_nb = 0;
    st_mall_swizzle(static_cast<int>(blockIdx.x), grid_tiles, nb_blocks, n_first, &sw_tile, &sw_nb);
    const int tile = sw_tile;
    const int nb = sw_nb;
    if (tile >= static_cast<int>(tile_count[0])) return;

    constexpr int BM = 32, BN = 128, BK = 64;
    __shared__ int8_t sX[2][BM][BK] __attribute__((aligned(16)));
    __shared__ int8_t sW[2][BN][BK] __attribute__((aligned(16)));
    __shared__ float sX_sc[2][BM][2];
    __shared__ uint8_t sW_sc[2][BN][2];

    const int n0 = nb * BN;
    const int tid = static_cast<int>(threadIdx.x);
    const int lane = tid & 31;
    const int wave = tid >> 5;
    const int l16 = lane & 15;
    const int hi = lane >> 4;

    const int tm = tile * 68;
    const size_t exp_id = static_cast<size_t>(super_meta[tm]);
    const int cnt = static_cast<int>(super_meta[tm + 1]);
    const bool has_s1 = (cnt > 16);

    const size_t b2_exp = exp_id * static_cast<size_t>(up_b2_u32_stride);
    const size_t b1_exp = exp_id * static_cast<size_t>(up_b1_u32_stride);
    const size_t sc_exp = exp_id * static_cast<size_t>(up_sc_stride_u32);
    const int bpr = h >> 5;
    const int x_qs_stride = h >> 2;

    // X loader (tid < 128): 32 rows x 4 uint4 = 64 B/row.
    const int sr = tid >> 2;
    const int sq4 = tid & 3;
    const int bh_x = sq4 >> 1;
    const int half_x = sq4 & 1;
    const int sw_x = (sq4 ^ (sr & 3)) << 4;
    const bool x_loader = (tid < 128);
    const bool x_valid = x_loader && (sr < cnt);
    const size_t tok_id = x_valid ? static_cast<size_t>(super_meta[tm + 2 + sr * 2]) : 0u;

    // Coalesced Row-Quad weight loader (all 256 threads): 32 row-quads (128 rows) x 2 blk32.
    // Adjacent lanes (tid & 3) hold r_in_q = 0..3 -> contiguous 16 B reads from up_b2 and up_b1.
    const int rq_local = tid >> 3;         // 0..31
    const int bh_w = (tid >> 2) & 1;       // 0..1
    const int r_in_q = tid & 3;            // 0..3
    const int wr = (rq_local << 2) | r_in_q;
    const int grow = n0 + wr;
    const bool r_valid = (grow < d_ff);
    const int rq = grow >> 2;
    const uint32_t s_sh = static_cast<uint32_t>(r_in_q * 8);
    const int sw_w0 = ((bh_w * 2 + 0) ^ r_in_q) << 4;
    const int sw_w1 = ((bh_w * 2 + 1) ^ r_in_q) << 4;

    uint4 qx = make_uint4(0u, 0u, 0u, 0u);
    float dx = 0.0f;
    uint32_t w2_0 = 0, w2_1 = 0, w1 = 0, sc_raw = 0;

    auto load_tile = [&](int k0) {
        if (x_valid) {
            qx = *reinterpret_cast<const uint4*>(
                x_q8_qs + tok_id * x_qs_stride + (k0 >> 2) + sq4 * 4);
            if (half_x == 0) dx = x_q8_scales[tok_id * bpr + (k0 >> 5) + bh_x];
        }
        if (r_valid) {
            const int blk = (k0 >> 5) + bh_w;
            const size_t q_blk = static_cast<size_t>(rq * bpr + blk);
            sc_raw = up_sc[sc_exp + q_blk];
            w2_0 = up_b2[b2_exp + q_blk * 8u + static_cast<size_t>(r_in_q)];
            w2_1 = up_b2[b2_exp + q_blk * 8u + 4u + static_cast<size_t>(r_in_q)];
            w1   = up_b1[b1_exp + q_blk * 4u + static_cast<size_t>(r_in_q)];
        }
    };

    auto store_tile = [&](int buf) {
        const uint4 z4 = make_uint4(0u, 0u, 0u, 0u);
        if (x_loader) {
            if (x_valid) {
                *reinterpret_cast<uint4*>(&sX[buf][sr][sw_x]) = qx;
            } else {
                *reinterpret_cast<uint4*>(&sX[buf][sr][sw_x]) = z4;
            }
            if (half_x == 0) sX_sc[buf][sr][bh_x] = x_valid ? dx : 0.0f;
        }
        if (r_valid) {
            *reinterpret_cast<uint4*>(&sW[buf][wr][sw_w0]) = st_unpack_u3_half_i8(w2_0, w1);
            *reinterpret_cast<uint4*>(&sW[buf][wr][sw_w1]) = st_unpack_u3_half_i8(w2_1, w1 >> 16);
            sW_sc[buf][wr][bh_w] = static_cast<uint8_t>((sc_raw >> s_sh) & 0xFFu);
        } else {
            *reinterpret_cast<uint4*>(&sW[buf][wr][sw_w0]) = z4;
            *reinterpret_cast<uint4*>(&sW[buf][wr][sw_w1]) = z4;
            sW_sc[buf][wr][bh_w] = 0u;
        }
    };

    f32x8_t acc0 = f32x8_t{0, 0, 0, 0, 0, 0, 0, 0};
    f32x8_t acc1 = f32x8_t{0, 0, 0, 0, 0, 0, 0, 0};

    load_tile(0);
    store_tile(0);
    lds_barrier();

    const int br = wave * 16 + l16;
    const int r_mask = l16 & 3;
    int buf = 0;

    for (int k0 = 0; k0 < h; k0 += BK) {
        const int next_k = k0 + BK;
        const bool pf_a = st_prefetch_block_ok(next_k, h, BK);
        const bool pf_b = st_prefetch_block_ok(next_k, h, BK);
        const bool more = pf_a && pf_b;
        const int nbuf = buf ^ 1;
        if (more) load_tile(k0 + BK);

#pragma clang loop unroll(disable)
        for (int b_sub = 0; b_sub < 2; ++b_sub) {
            i32x8_t iw0 = {0, 0, 0, 0, 0, 0, 0, 0};
            i32x8_t iw1 = {0, 0, 0, 0, 0, 0, 0, 0};
#pragma unroll
            for (int ks = 0; ks < 2; ++ks) {
                const int c = (b_sub << 1) | ks;
                const int sw_k = ((c ^ r_mask) << 4) + wmma_k_offset(hi);
                const WmmaI8Ops::frag_t wv = WmmaI8Ops::load_frag(&sW[buf][br][sw_k]);
                const WmmaI8Ops::frag_t x0 = WmmaI8Ops::load_frag(&sX[buf][l16][sw_k]);
                iw0 = WmmaI8Ops::mma(x0, wv, iw0);
                if (has_s1) {
                    const WmmaI8Ops::frag_t x1 = WmmaI8Ops::load_frag(&sX[buf][16 + l16][sw_k]);
                    iw1 = WmmaI8Ops::mma(x1, wv, iw1);
                }
            }
            const float sw = 0.5f * unpack_ue5m3_f32(sW_sc[buf][br][b_sub]);
#pragma unroll
            for (int e = 0; e < 8; ++e) {
                const int mr = wmma_d_row(e, hi);
                acc0[e] = fmaf(static_cast<float>(iw0[e]), sX_sc[buf][mr][b_sub] * sw, acc0[e]);
                if (has_s1) {
                    acc1[e] = fmaf(static_cast<float>(iw1[e]), sX_sc[buf][16 + mr][b_sub] * sw, acc1[e]);
                }
            }
        }

        if (more) {
            store_tile(nbuf);
            lds_barrier();
        }
        buf = nbuf;
    }

    // Reuse sW (16 KiB = 32 x 128 f32) to store raw accumulators, then apply activation + FWHT-32 + Q8_1
    // after acc0/acc1 are dead (keeps VGPRs <= 96 with priv=0 under __launch_bounds__(256, 3)).
    lds_barrier();
    float* sh_u = reinterpret_cast<float*>(&sW[0][0][0]);
    const int col_local = wave * 16 + l16;
    const int col_global = n0 + col_local;
#pragma unroll
    for (int e = 0; e < 8; ++e) {
        const int lm = wmma_d_row(e, hi);
        sh_u[lm * 128 + col_local] = (lm < cnt && col_global < d_ff) ? acc0[e] : 0.0f;
    }
    if (has_s1) {
#pragma unroll
        for (int e = 0; e < 8; ++e) {
            const int lm = 16 + wmma_d_row(e, hi);
            sh_u[lm * 128 + col_local] = (lm < cnt && col_global < d_ff) ? acc1[e] : 0.0f;
        }
    }
    lds_barrier();

    const int n_blks_dff = d_ff >> 5;
    const int blk_x0 = n0 >> 5;
    for (int idx = wave; idx < cnt * 4; idx += 8) {
        const int lm = idx >> 2;
        const int blk_sub = idx & 3;
        const size_t sl = static_cast<size_t>(super_meta[tm + 2 + lm * 2]) * static_cast<size_t>(k_used)
            + static_cast<size_t>(super_meta[tm + 3 + lm * 2]);
        const float v = st_relu_sqr_tanh_clamp_val(sh_u[lm * 128 + blk_sub * 32 + lane], limit);
        st_wave32_fwht32_q8_1_nosum_val(
            v, lane, sl * n_blks_dff + blk_x0 + blk_sub, act_q8_qs, act_q8_scales);
    }
#else
    (void)up_b2; (void)up_b1; (void)up_sc; (void)x_q8_qs; (void)x_q8_scales;
    (void)super_meta; (void)tile_count; (void)act_q8_qs; (void)act_q8_scales;
    (void)d_ff; (void)h; (void)k_used; (void)nb_blocks;
    (void)up_b2_u32_stride; (void)up_b1_u32_stride; (void)up_sc_stride_u32; (void)limit;
#endif
}

// Stage 2 (wide-K): down_proj DQ4 (UProg24), M32xN64xK256 INT8 WMMA (8 Wave32s, 21.0 KiB LDS -> 3 WGs/CU).
// 4 threads/row x uint4 = full 64 B L2 sector coalescing on down_hi/down_lo for large d_ff (>= 1024, e.g. NemoChonk d_ff=4096).
extern "C" __global__ void __launch_bounds__(256, 3)
moe_supertile_stage2_uprog24_k256_wmma_i8(
    const uint32_t* __restrict__ down_hi,
    const uint32_t* __restrict__ down_lo,
    const uint32_t* __restrict__ down_sc,
    const uint32_t* __restrict__ act_q8_qs,
    const float* __restrict__ act_q8_scales,
    const uint32_t* __restrict__ super_meta,
    const uint32_t* __restrict__ tile_count,
    const float* __restrict__ top_w,
    float* __restrict__ out_buf,
    int h, int d_ff, int k_used, int nb_blocks,
    uint32_t dn_bp_stride_u32, uint32_t dn_sc_stride_u32,
    int use_atomic_reduce)
{
#if DUBU_HAS_WMMA
    const int grid_tiles = static_cast<int>(gridDim.x) / nb_blocks;
    const int n_first = st_decode_n_first(grid_tiles);
    int sw_tile = 0, sw_nb = 0;
    st_mall_swizzle(static_cast<int>(blockIdx.x), grid_tiles, nb_blocks, n_first, &sw_tile, &sw_nb);
    const int tile = sw_tile;
    const int nb = sw_nb;
    if (tile >= static_cast<int>(tile_count[0])) return;

    constexpr int BM = 32, BN = 64;
    __shared__ int8_t sW[BN][256] __attribute__((aligned(16)));
    __shared__ int8_t sX[BM][128] __attribute__((aligned(16)));
    __shared__ float sX_sc[BM][4];
    __shared__ uint8_t sW_sc[BN][8];

    const int n0 = nb * BN;
    const int tid = static_cast<int>(threadIdx.x);
    const int lane = tid & 31;
    const int wave = tid >> 5;
    const int l16 = lane & 15;
    const int hi = lane >> 4;

    const int tm = tile * 68;
    const size_t exp_id = static_cast<size_t>(super_meta[tm]);
    const int cnt = static_cast<int>(super_meta[tm + 1]);
    const bool has_s1 = (cnt > 16);

    const size_t bp_exp_v4 = (exp_id * static_cast<size_t>(dn_bp_stride_u32)) >> 2;
    const size_t sc_exp = exp_id * static_cast<size_t>(dn_sc_stride_u32);
    const int bpr = d_ff >> 5;
    const int bpr_v4 = d_ff >> 6;
    const int x_qs_stride = d_ff >> 2;

    // 256 threads = 64 rows x 4 c4 (uint4 = 16 B/thread -> 64 B full sector per row).
    const int wr = tid >> 2;
    const int c4 = tid & 3;
    const int grow = n0 + wr;
    const bool r_valid = (grow < h);
    const int rq = grow >> 2;
    const uint32_t s_sh = static_cast<uint32_t>((grow & 3) * 8);
    const int wr_m = wr & 3;
    const uint4* hi_v4 = reinterpret_cast<const uint4*>(down_hi) + bp_exp_v4;
    const uint4* lo_v4 = reinterpret_cast<const uint4*>(down_lo) + bp_exp_v4;
    const uint32_t* sc_ptr = down_sc + sc_exp;

    const int xr = tid >> 3;
    const int xq8 = tid & 7;
    const bool x_valid = (xr < cnt);
    const size_t slot_id = x_valid
        ? (static_cast<size_t>(super_meta[tm + 2 + xr * 2]) * static_cast<size_t>(k_used)
            + static_cast<size_t>(super_meta[tm + 3 + xr * 2]))
        : 0u;
    const int sxo = (xq8 & 4) * 16 + (((xq8 & 3) ^ (xr & 3)) << 4);

    const int wn = wave >> 1;      // 0..3 -> 4 x 16 = 64 N-cols
    const int k_half = wave & 1;   // 0..1 -> K64
    const int br = wn * 16 + l16;
    const int r_mask = l16 & 3;

    f32x8_t acc0 = f32x8_t{0, 0, 0, 0, 0, 0, 0, 0};
    f32x8_t acc1 = f32x8_t{0, 0, 0, 0, 0, 0, 0, 0};

    for (int k_big = 0; k_big < d_ff; k_big += 256) {
        const int kb = c4 * 64;
        const int sc_col = (k_big >> 5) + c4 * 2;
        if (r_valid && sc_col + 1 < bpr) {
            const size_t off_v4 = static_cast<size_t>(grow) * bpr_v4 + (k_big >> 6) + c4;
            const uint4 ph = hi_v4[off_v4];
            const uint4 pl = lo_v4[off_v4];
            const uint2 sv = *reinterpret_cast<const uint2*>(sc_ptr + static_cast<size_t>(rq) * bpr + sc_col);
            *reinterpret_cast<uint4*>(&sW[wr][kb + ((0 ^ wr_m) << 4)]) = st_unpack_uprog24_half_i8(ph.x, pl.x);
            *reinterpret_cast<uint4*>(&sW[wr][kb + ((1 ^ wr_m) << 4)]) = st_unpack_uprog24_half_i8(ph.y, pl.y);
            *reinterpret_cast<uint4*>(&sW[wr][kb + ((2 ^ wr_m) << 4)]) = st_unpack_uprog24_half_i8(ph.z, pl.z);
            *reinterpret_cast<uint4*>(&sW[wr][kb + ((3 ^ wr_m) << 4)]) = st_unpack_uprog24_half_i8(ph.w, pl.w);
            sW_sc[wr][c4 * 2 + 0] = static_cast<uint8_t>((sv.x >> s_sh) & 0xFFu);
            sW_sc[wr][c4 * 2 + 1] = static_cast<uint8_t>((sv.y >> s_sh) & 0xFFu);
        } else {
            const uint4 z4 = make_uint4(0u, 0u, 0u, 0u);
            *reinterpret_cast<uint4*>(&sW[wr][kb + ((0 ^ wr_m) << 4)]) = z4;
            *reinterpret_cast<uint4*>(&sW[wr][kb + ((1 ^ wr_m) << 4)]) = z4;
            *reinterpret_cast<uint4*>(&sW[wr][kb + ((2 ^ wr_m) << 4)]) = z4;
            *reinterpret_cast<uint4*>(&sW[wr][kb + ((3 ^ wr_m) << 4)]) = z4;
            sW_sc[wr][c4 * 2 + 0] = 0u;
            sW_sc[wr][c4 * 2 + 1] = 0u;
        }

#pragma clang loop unroll(disable)
        for (int s = 0; s < 2; ++s) {
            const int k0 = k_big + s * 128;
            if (k0 < d_ff) {
                if (x_valid && (k0 + xq8 * 16 < d_ff)) {
                    *reinterpret_cast<uint4*>(&sX[xr][sxo]) = *reinterpret_cast<const uint4*>(
                        act_q8_qs + slot_id * x_qs_stride + (k0 >> 2) + xq8 * 4);
                    if ((xq8 & 1) == 0) {
                        sX_sc[xr][xq8 >> 1] = act_q8_scales[slot_id * bpr + (k0 >> 5) + (xq8 >> 1)];
                    }
                } else {
                    *reinterpret_cast<uint4*>(&sX[xr][sxo]) = make_uint4(0u, 0u, 0u, 0u);
                    if ((xq8 & 1) == 0) sX_sc[xr][xq8 >> 1] = 0.0f;
                }
                lds_barrier();

                const int w_blk = s * 4 + k_half * 2;
                const int wk = s * 128 + k_half * 64;
                const int xk = k_half * 64;
#pragma unroll
                for (int bs = 0; bs < 2; ++bs) {
                    i32x8_t iw0 = {0, 0, 0, 0, 0, 0, 0, 0};
                    i32x8_t iw1 = {0, 0, 0, 0, 0, 0, 0, 0};
#pragma unroll
                    for (int ks = 0; ks < 2; ++ks) {
                        const int sw = ((((bs << 1) | ks) ^ r_mask) << 4) + wmma_k_offset(hi);
                        const WmmaI8Ops::frag_t wv = WmmaI8Ops::load_frag(&sW[br][wk + sw]);
                        const WmmaI8Ops::frag_t x0 = WmmaI8Ops::load_frag(&sX[l16][xk + sw]);
                        iw0 = WmmaI8Ops::mma(x0, wv, iw0);
                        if (has_s1) {
                            const WmmaI8Ops::frag_t x1 = WmmaI8Ops::load_frag(&sX[16 + l16][xk + sw]);
                            iw1 = WmmaI8Ops::mma(x1, wv, iw1);
                        }
                    }
                    const float swf = 0.5f * unpack_ue5m3_f32(sW_sc[br][w_blk + bs]);
#pragma unroll
                    for (int e = 0; e < 8; ++e) {
                        const int mr = wmma_d_row(e, hi);
                        acc0[e] = fmaf(static_cast<float>(iw0[e]), sX_sc[mr][k_half * 2 + bs] * swf, acc0[e]);
                        if (has_s1) {
                            acc1[e] = fmaf(static_cast<float>(iw1[e]), sX_sc[16 + mr][k_half * 2 + bs] * swf, acc1[e]);
                        }
                    }
                }
                lds_barrier();
            }
        }
    }

    // Reuse sW (16 KiB = 2 * 32 * 64 f32) to reduce k_half=0,1 and emit output.
    float* sh_out = reinterpret_cast<float*>(&sW[0][0]);
    float* my_sh = sh_out + k_half * 2048;
    const int col_local = wn * 16 + l16;
    const int col_global = n0 + col_local;
#pragma unroll
    for (int e = 0; e < 8; ++e) {
        const int lm = wmma_d_row(e, hi);
        my_sh[lm * 64 + col_local] = (lm < cnt && col_global < h) ? acc0[e] : 0.0f;
    }
    if (has_s1) {
#pragma unroll
        for (int e = 0; e < 8; ++e) {
            const int lm = 16 + wmma_d_row(e, hi);
            my_sh[lm * 64 + col_local] = (lm < cnt && col_global < h) ? acc1[e] : 0.0f;
        }
    }
    lds_barrier();

    for (int idx = wave; idx < cnt * 2; idx += 8) {
        const int lm = idx >> 1;
        const int half_c = idx & 1;
        const int out_col = n0 + half_c * 32 + lane;
        if (out_col < h) {
            const int off = lm * 64 + half_c * 32 + lane;
            const float val = sh_out[off] + sh_out[2048 + off];
            const size_t tok = static_cast<size_t>(super_meta[tm + 2 + lm * 2]);
            const size_t sl = tok * static_cast<size_t>(k_used)
                + static_cast<size_t>(super_meta[tm + 3 + lm * 2]);
            if (use_atomic_reduce) {
                atomicAdd(out_buf + tok * static_cast<size_t>(h) + out_col, top_w[sl] * val);
            } else {
                out_buf[sl * static_cast<size_t>(h) + out_col] = val;
            }
        }
    }
#else
    (void)down_hi; (void)down_lo; (void)down_sc; (void)act_q8_qs; (void)act_q8_scales;
    (void)super_meta; (void)tile_count; (void)top_w; (void)out_buf;
    (void)h; (void)d_ff; (void)k_used; (void)nb_blocks;
    (void)dn_bp_stride_u32; (void)dn_sc_stride_u32; (void)use_atomic_reduce;
#endif
}

// Stage 2: down_proj DQ4 (UProg24), M32xN128xK64 INT8 WMMA (8 Wave32s, 21.0 KiB LDS -> 3 WGs/CU).
// Double-buffered XOR-swizzled; each wave owns 16 N-cols and reuses loaded weight fragment
// across both M-subtiles (84 VGPRs -> max occupancy; beats BN=64 K256 181-VGPR on d_ff=512).
extern "C" __global__ void __launch_bounds__(256, 3)
moe_supertile_stage2_uprog24_wmma_i8(
    const uint32_t* __restrict__ down_hi,
    const uint32_t* __restrict__ down_lo,
    const uint32_t* __restrict__ down_sc,
    const uint32_t* __restrict__ act_q8_qs,
    const float* __restrict__ act_q8_scales,
    const uint32_t* __restrict__ super_meta,
    const uint32_t* __restrict__ tile_count,
    const float* __restrict__ top_w,
    float* __restrict__ out_buf,
    int h, int d_ff, int k_used, int nb_blocks,
    uint32_t dn_bp_stride_u32, uint32_t dn_sc_stride_u32,
    int use_atomic_reduce)
{
#if DUBU_HAS_WMMA
    const int grid_tiles = static_cast<int>(gridDim.x) / nb_blocks;
    const int n_first = st_decode_n_first(grid_tiles);
    int sw_tile = 0, sw_nb = 0;
    st_mall_swizzle(static_cast<int>(blockIdx.x), grid_tiles, nb_blocks, n_first, &sw_tile, &sw_nb);
    const int tile = sw_tile;
    const int nb = sw_nb;
    if (tile >= static_cast<int>(tile_count[0])) return;

    constexpr int BM = 32, BN = 128, BK = 64;
    __shared__ int8_t sX[2][BM][BK] __attribute__((aligned(16)));
    __shared__ int8_t sW[2][BN][BK] __attribute__((aligned(16)));
    __shared__ float sX_sc[2][BM][2];
    __shared__ uint8_t sW_sc[2][BN][2];

    const int n0 = nb * BN;
    const int tid = static_cast<int>(threadIdx.x);
    const int lane = tid & 31;
    const int wave = tid >> 5;
    const int l16 = lane & 15;
    const int hi = lane >> 4;

    const int tm = tile * 68;
    const size_t exp_id = static_cast<size_t>(super_meta[tm]);
    const int cnt = static_cast<int>(super_meta[tm + 1]);
    const bool has_s1 = (cnt > 16);

    const size_t bp_exp = exp_id * static_cast<size_t>(dn_bp_stride_u32);
    const size_t sc_exp = exp_id * static_cast<size_t>(dn_sc_stride_u32);
    const int bpr = d_ff >> 5;
    const int x_qs_stride = d_ff >> 2;

    const int sr = tid >> 2;
    const int sq4 = tid & 3;
    const int bh_x = sq4 >> 1;
    const int half_x = sq4 & 1;
    const int sw_x = (sq4 ^ (sr & 3)) << 4;
    const bool x_loader = (tid < 128);
    const bool x_valid = x_loader && (sr < cnt);
    const size_t slot_id = x_valid
        ? (static_cast<size_t>(super_meta[tm + 2 + sr * 2]) * static_cast<size_t>(k_used)
            + static_cast<size_t>(super_meta[tm + 3 + sr * 2]))
        : 0u;

    const int wr = tid >> 1;
    const int bh_w = tid & 1;
    const int grow = n0 + wr;
    const bool r_valid = (grow < h);
    const int rq = grow >> 2;
    const uint32_t s_sh = static_cast<uint32_t>((grow & 3) * 8);
    const int sw_w0 = ((bh_w * 2 + 0) ^ (wr & 3)) << 4;
    const int sw_w1 = ((bh_w * 2 + 1) ^ (wr & 3)) << 4;

    uint4 qx = make_uint4(0u, 0u, 0u, 0u);
    float dx = 0.0f;
    uint32_t ph0 = 0, ph1 = 0, pl0 = 0, pl1 = 0, sc_raw = 0;

    auto load_tile = [&](int k0) {
        if (x_valid) {
            qx = *reinterpret_cast<const uint4*>(
                act_q8_qs + slot_id * x_qs_stride + (k0 >> 2) + sq4 * 4);
            if (half_x == 0) dx = act_q8_scales[slot_id * bpr + (k0 >> 5) + bh_x];
        }
        if (r_valid) {
            const int blk = (k0 >> 5) + bh_w;
            sc_raw = down_sc[sc_exp + static_cast<size_t>(rq * bpr + blk)];
            const size_t bp_off = bp_exp + static_cast<size_t>(grow * bpr + blk) * 2u;
            ph0 = down_hi[bp_off];
            ph1 = down_hi[bp_off + 1u];
            pl0 = down_lo[bp_off];
            pl1 = down_lo[bp_off + 1u];
        }
    };

    auto store_tile = [&](int buf) {
        const uint4 z4 = make_uint4(0u, 0u, 0u, 0u);
        if (x_loader) {
            if (x_valid) {
                *reinterpret_cast<uint4*>(&sX[buf][sr][sw_x]) = qx;
            } else {
                *reinterpret_cast<uint4*>(&sX[buf][sr][sw_x]) = z4;
            }
            if (half_x == 0) sX_sc[buf][sr][bh_x] = x_valid ? dx : 0.0f;
        }
        if (r_valid) {
            *reinterpret_cast<uint4*>(&sW[buf][wr][sw_w0]) = st_unpack_uprog24_half_i8(ph0, pl0);
            *reinterpret_cast<uint4*>(&sW[buf][wr][sw_w1]) = st_unpack_uprog24_half_i8(ph1, pl1);
            sW_sc[buf][wr][bh_w] = static_cast<uint8_t>((sc_raw >> s_sh) & 0xFFu);
        } else {
            *reinterpret_cast<uint4*>(&sW[buf][wr][sw_w0]) = z4;
            *reinterpret_cast<uint4*>(&sW[buf][wr][sw_w1]) = z4;
            sW_sc[buf][wr][bh_w] = 0u;
        }
    };

    f32x8_t acc0 = f32x8_t{0, 0, 0, 0, 0, 0, 0, 0};
    f32x8_t acc1 = f32x8_t{0, 0, 0, 0, 0, 0, 0, 0};

    load_tile(0);
    store_tile(0);
    lds_barrier();

    const int br = wave * 16 + l16;
    const int r_mask = l16 & 3;
    int buf = 0;

    for (int k0 = 0; k0 < d_ff; k0 += BK) {
        const int next_k = k0 + BK;
        const bool pf_a = st_prefetch_block_ok(next_k, d_ff, BK);
        const bool pf_b = st_prefetch_block_ok(next_k, d_ff, BK);
        const bool more = pf_a && pf_b;
        const int nbuf = buf ^ 1;
        if (more) load_tile(k0 + BK);

#pragma clang loop unroll(disable)
        for (int b_sub = 0; b_sub < 2; ++b_sub) {
            i32x8_t iw0 = {0, 0, 0, 0, 0, 0, 0, 0};
            i32x8_t iw1 = {0, 0, 0, 0, 0, 0, 0, 0};
#pragma unroll
            for (int ks = 0; ks < 2; ++ks) {
                const int c = (b_sub << 1) | ks;
                const int sw_k = ((c ^ r_mask) << 4) + wmma_k_offset(hi);
                const WmmaI8Ops::frag_t wv = WmmaI8Ops::load_frag(&sW[buf][br][sw_k]);
                const WmmaI8Ops::frag_t x0 = WmmaI8Ops::load_frag(&sX[buf][l16][sw_k]);
                iw0 = WmmaI8Ops::mma(x0, wv, iw0);
                if (has_s1) {
                    const WmmaI8Ops::frag_t x1 = WmmaI8Ops::load_frag(&sX[buf][16 + l16][sw_k]);
                    iw1 = WmmaI8Ops::mma(x1, wv, iw1);
                }
            }
            const float sw = 0.5f * unpack_ue5m3_f32(sW_sc[buf][br][b_sub]);
#pragma unroll
            for (int e = 0; e < 8; ++e) {
                const int mr = wmma_d_row(e, hi);
                acc0[e] = fmaf(static_cast<float>(iw0[e]), sX_sc[buf][mr][b_sub] * sw, acc0[e]);
                if (has_s1) {
                    acc1[e] = fmaf(static_cast<float>(iw1[e]), sX_sc[buf][16 + mr][b_sub] * sw, acc1[e]);
                }
            }
        }

        if (more) {
            store_tile(nbuf);
            lds_barrier();
        }
        buf = nbuf;
    }

    const int out_col = n0 + wave * 16 + l16;
    if (out_col < h) {
#pragma unroll
        for (int e = 0; e < 8; ++e) {
            const int mr = wmma_d_row(e, hi);
            if (mr < cnt) {
                const size_t tok = static_cast<size_t>(super_meta[tm + 2 + mr * 2]);
                const size_t sl = tok * static_cast<size_t>(k_used)
                    + static_cast<size_t>(super_meta[tm + 3 + mr * 2]);
                if (use_atomic_reduce) {
                    atomicAdd(out_buf + tok * static_cast<size_t>(h) + out_col, top_w[sl] * acc0[e]);
                } else {
                    out_buf[sl * static_cast<size_t>(h) + out_col] = acc0[e];
                }
            }
        }
        if (has_s1) {
#pragma unroll
            for (int e = 0; e < 8; ++e) {
                const int mr = 16 + wmma_d_row(e, hi);
                if (mr < cnt) {
                    const size_t tok = static_cast<size_t>(super_meta[tm + 2 + mr * 2]);
                    const size_t sl = tok * static_cast<size_t>(k_used)
                        + static_cast<size_t>(super_meta[tm + 3 + mr * 2]);
                    if (use_atomic_reduce) {
                        atomicAdd(out_buf + tok * static_cast<size_t>(h) + out_col, top_w[sl] * acc1[e]);
                    } else {
                        out_buf[sl * static_cast<size_t>(h) + out_col] = acc1[e];
                    }
                }
            }
        }
    }
#endif
}

// Stage 2: down_proj DQ3 (U3Sliced), M32xN128xK64 INT8 WMMA (8 Wave32s, 21.0 KiB LDS -> 3 WGs/CU).
extern "C" __global__ void __launch_bounds__(256, 3)
moe_supertile_stage2_u3_wmma_i8(
    const uint32_t* __restrict__ down_b2,
    const uint32_t* __restrict__ down_b1,
    const uint32_t* __restrict__ down_sc,
    const uint32_t* __restrict__ act_q8_qs,
    const float* __restrict__ act_q8_scales,
    const uint32_t* __restrict__ super_meta,
    const uint32_t* __restrict__ tile_count,
    const float* __restrict__ top_w,
    float* __restrict__ out_buf,
    int h, int d_ff, int k_used, int nb_blocks,
    uint32_t dn_b2_u32_stride, uint32_t dn_b1_u32_stride, uint32_t dn_sc_stride_u32,
    int use_atomic_reduce)
{
#if DUBU_HAS_WMMA
    const int grid_tiles = static_cast<int>(gridDim.x) / nb_blocks;
    const int n_first = st_decode_n_first(grid_tiles);
    int sw_tile = 0, sw_nb = 0;
    st_mall_swizzle(static_cast<int>(blockIdx.x), grid_tiles, nb_blocks, n_first, &sw_tile, &sw_nb);
    const int tile = sw_tile;
    const int nb = sw_nb;
    if (tile >= static_cast<int>(tile_count[0])) return;

    constexpr int BM = 32, BN = 128, BK = 64;
    __shared__ int8_t sX[2][BM][BK] __attribute__((aligned(16)));
    __shared__ int8_t sW[2][BN][BK] __attribute__((aligned(16)));
    __shared__ float sX_sc[2][BM][2];
    __shared__ uint8_t sW_sc[2][BN][2];

    const int n0 = nb * BN;
    const int tid = static_cast<int>(threadIdx.x);
    const int lane = tid & 31;
    const int wave = tid >> 5;
    const int l16 = lane & 15;
    const int hi = lane >> 4;

    const int tm = tile * 68;
    const size_t exp_id = static_cast<size_t>(super_meta[tm]);
    const int cnt = static_cast<int>(super_meta[tm + 1]);
    const bool has_s1 = (cnt > 16);

    const size_t b2_exp = exp_id * static_cast<size_t>(dn_b2_u32_stride);
    const size_t b1_exp = exp_id * static_cast<size_t>(dn_b1_u32_stride);
    const size_t sc_exp = exp_id * static_cast<size_t>(dn_sc_stride_u32);
    const int bpr = d_ff >> 5;
    const int x_qs_stride = d_ff >> 2;

    const int sr = tid >> 2;
    const int sq4 = tid & 3;
    const int bh_x = sq4 >> 1;
    const int half_x = sq4 & 1;
    const int sw_x = (sq4 ^ (sr & 3)) << 4;
    const bool x_loader = (tid < 128);
    const bool x_valid = x_loader && (sr < cnt);
    const size_t slot_id = x_valid
        ? (static_cast<size_t>(super_meta[tm + 2 + sr * 2]) * static_cast<size_t>(k_used)
            + static_cast<size_t>(super_meta[tm + 3 + sr * 2]))
        : 0u;

    // Coalesced Row-Quad weight loader: r_in_q = tid & 3 reads 4 adjacent rows contiguously.
    const int rq_local = tid >> 3;
    const int bh_w = (tid >> 2) & 1;
    const int r_in_q = tid & 3;
    const int wr = (rq_local << 2) | r_in_q;
    const int grow = n0 + wr;
    const bool r_valid = (grow < h);
    const int rq = grow >> 2;
    const uint32_t s_sh = static_cast<uint32_t>(r_in_q * 8);
    const int sw_w0 = ((bh_w * 2 + 0) ^ r_in_q) << 4;
    const int sw_w1 = ((bh_w * 2 + 1) ^ r_in_q) << 4;

    uint4 qx = make_uint4(0u, 0u, 0u, 0u);
    float dx = 0.0f;
    uint32_t w2_0 = 0, w2_1 = 0, w1 = 0, sc_raw = 0;

    auto load_tile = [&](int k0) {
        if (x_valid) {
            qx = *reinterpret_cast<const uint4*>(
                act_q8_qs + slot_id * x_qs_stride + (k0 >> 2) + sq4 * 4);
            if (half_x == 0) dx = act_q8_scales[slot_id * bpr + (k0 >> 5) + bh_x];
        }
        if (r_valid) {
            const int blk = (k0 >> 5) + bh_w;
            const size_t q_blk = static_cast<size_t>(rq * bpr + blk);
            sc_raw = down_sc[sc_exp + q_blk];
            w2_0 = down_b2[b2_exp + q_blk * 8u + static_cast<size_t>(r_in_q)];
            w2_1 = down_b2[b2_exp + q_blk * 8u + 4u + static_cast<size_t>(r_in_q)];
            w1   = down_b1[b1_exp + q_blk * 4u + static_cast<size_t>(r_in_q)];
        }
    };

    auto store_tile = [&](int buf) {
        const uint4 z4 = make_uint4(0u, 0u, 0u, 0u);
        if (x_loader) {
            if (x_valid) {
                *reinterpret_cast<uint4*>(&sX[buf][sr][sw_x]) = qx;
            } else {
                *reinterpret_cast<uint4*>(&sX[buf][sr][sw_x]) = z4;
            }
            if (half_x == 0) sX_sc[buf][sr][bh_x] = x_valid ? dx : 0.0f;
        }
        if (r_valid) {
            *reinterpret_cast<uint4*>(&sW[buf][wr][sw_w0]) = st_unpack_u3_half_i8(w2_0, w1);
            *reinterpret_cast<uint4*>(&sW[buf][wr][sw_w1]) = st_unpack_u3_half_i8(w2_1, w1 >> 16);
            sW_sc[buf][wr][bh_w] = static_cast<uint8_t>((sc_raw >> s_sh) & 0xFFu);
        } else {
            *reinterpret_cast<uint4*>(&sW[buf][wr][sw_w0]) = z4;
            *reinterpret_cast<uint4*>(&sW[buf][wr][sw_w1]) = z4;
            sW_sc[buf][wr][bh_w] = 0u;
        }
    };

    f32x8_t acc0 = f32x8_t{0, 0, 0, 0, 0, 0, 0, 0};
    f32x8_t acc1 = f32x8_t{0, 0, 0, 0, 0, 0, 0, 0};

    load_tile(0);
    store_tile(0);
    lds_barrier();

    const int br = wave * 16 + l16;
    const int r_mask = l16 & 3;
    int buf = 0;

    for (int k0 = 0; k0 < d_ff; k0 += BK) {
        const int next_k = k0 + BK;
        const bool pf_a = st_prefetch_block_ok(next_k, d_ff, BK);
        const bool pf_b = st_prefetch_block_ok(next_k, d_ff, BK);
        const bool more = pf_a && pf_b;
        const int nbuf = buf ^ 1;
        if (more) load_tile(k0 + BK);

#pragma clang loop unroll(disable)
        for (int b_sub = 0; b_sub < 2; ++b_sub) {
            i32x8_t iw0 = {0, 0, 0, 0, 0, 0, 0, 0};
            i32x8_t iw1 = {0, 0, 0, 0, 0, 0, 0, 0};
#pragma unroll
            for (int ks = 0; ks < 2; ++ks) {
                const int c = (b_sub << 1) | ks;
                const int sw_k = ((c ^ r_mask) << 4) + wmma_k_offset(hi);
                const WmmaI8Ops::frag_t wv = WmmaI8Ops::load_frag(&sW[buf][br][sw_k]);
                const WmmaI8Ops::frag_t x0 = WmmaI8Ops::load_frag(&sX[buf][l16][sw_k]);
                iw0 = WmmaI8Ops::mma(x0, wv, iw0);
                if (has_s1) {
                    const WmmaI8Ops::frag_t x1 = WmmaI8Ops::load_frag(&sX[buf][16 + l16][sw_k]);
                    iw1 = WmmaI8Ops::mma(x1, wv, iw1);
                }
            }
            const float sw = 0.5f * unpack_ue5m3_f32(sW_sc[buf][br][b_sub]);
#pragma unroll
            for (int e = 0; e < 8; ++e) {
                const int mr = wmma_d_row(e, hi);
                acc0[e] = fmaf(static_cast<float>(iw0[e]), sX_sc[buf][mr][b_sub] * sw, acc0[e]);
                if (has_s1) {
                    acc1[e] = fmaf(static_cast<float>(iw1[e]), sX_sc[buf][16 + mr][b_sub] * sw, acc1[e]);
                }
            }
        }

        if (more) {
            store_tile(nbuf);
            lds_barrier();
        }
        buf = nbuf;
    }

    const int out_col = n0 + wave * 16 + l16;
    if (out_col < h) {
#pragma unroll
        for (int e = 0; e < 8; ++e) {
            const int mr = wmma_d_row(e, hi);
            if (mr < cnt) {
                const size_t tok = static_cast<size_t>(super_meta[tm + 2 + mr * 2]);
                const size_t sl = tok * static_cast<size_t>(k_used)
                    + static_cast<size_t>(super_meta[tm + 3 + mr * 2]);
                if (use_atomic_reduce) {
                    atomicAdd(out_buf + tok * static_cast<size_t>(h) + out_col, top_w[sl] * acc0[e]);
                } else {
                    out_buf[sl * static_cast<size_t>(h) + out_col] = acc0[e];
                }
            }
        }
        if (has_s1) {
#pragma unroll
            for (int e = 0; e < 8; ++e) {
                const int mr = 16 + wmma_d_row(e, hi);
                if (mr < cnt) {
                    const size_t tok = static_cast<size_t>(super_meta[tm + 2 + mr * 2]);
                    const size_t sl = tok * static_cast<size_t>(k_used)
                        + static_cast<size_t>(super_meta[tm + 3 + mr * 2]);
                    if (use_atomic_reduce) {
                        atomicAdd(out_buf + tok * static_cast<size_t>(h) + out_col, top_w[sl] * acc1[e]);
                    } else {
                        out_buf[sl * static_cast<size_t>(h) + out_col] = acc1[e];
                    }
                }
            }
        }
    }
#endif
}

// Legacy FP16 super-tile kernels (kept for A/B comparison and fallback; expf fixed).
// Stage 1: gate + up + SwiGLU + fused FWHT-32, DQ4 (UProg24), qwen4 geometry.
// N=64 per CTA (grid.x = d_ff/64 = 8), fused single-phase sB[128][72] (gate rows 0..63,
// up rows 64..127) + sA[32][72] = 23,040 B, 2 barriers per K64 chunk, flattened 1D grid.
extern "C" __global__ void __launch_bounds__(256, 2)
moe_supertile_stage1_uprog24_wmma(
    const uint32_t* __restrict__ gate_hi,
    const uint32_t* __restrict__ gate_lo,
    const uint32_t* __restrict__ gate_sc,
    const uint32_t* __restrict__ up_hi,
    const uint32_t* __restrict__ up_lo,
    const uint32_t* __restrict__ up_sc,
    const float* __restrict__ x_rot,
    const uint32_t* __restrict__ super_meta,
    const uint32_t* __restrict__ tile_count,
    float* __restrict__ act_out,
    int d_ff, int h, int k_used, int nb_blocks,
    uint32_t gu_bp_stride_u32, uint32_t gu_sc_stride_u32)
{
#if DUBU_HAS_WMMA
    using Ops = WmmaOps<_Float16>;
    using frag_t = typename Ops::frag_t;
    constexpr int BK = 64, LDK = BK + 8, BN = 64;
    __shared__ _Float16 sA[32][LDK] __attribute__((aligned(16)));
    __shared__ _Float16 sB[2 * BN][LDK] __attribute__((aligned(16)));

    const int bid = static_cast<int>(blockIdx.x);
    const int nb = bid % nb_blocks;
    const int tile = bid / nb_blocks;
    if (tile >= static_cast<int>(tile_count[0])) return;
    const int r_base = nb * BN;

    const int tid = static_cast<int>(threadIdx.x);
    const int lane = tid & 31;
    const int wave = tid >> 5;
    const int l16 = lane & 15;
    const int hi = lane >> 4;
    const int k_sub = wmma_k_offset(hi);
    const int wn = wave & 3;
    const int sub = wave >> 2;

    const int tm = tile * 68;
    const int exp_id = static_cast<int>(super_meta[tm]);
    const int cnt = static_cast<int>(super_meta[tm + 1]);
    const int n_sub = (cnt > 16) ? 2 : 1;
    const bool sub_active = sub < n_sub;

    const int h_u = h;
    const int bpr = h_u >> 5;
    const uint32_t bp_base = static_cast<uint32_t>(exp_id) * gu_bp_stride_u32;
    const uint32_t sc_base = static_cast<uint32_t>(exp_id) * gu_sc_stride_u32;

    const int xr = tid >> 3;
    const int xq = tid & 7;
    const bool x_valid = xr < cnt;
    const int x_sl = x_valid ? static_cast<int>(super_meta[tm + 2 + xr * 2]) : 0;

    const bool is_up = tid >= 128;
    const int t2 = tid & 127;
    const int wr = t2 >> 1;
    const int bh = t2 & 1;
    const int g_row = r_base + wr;
    const bool r_valid = g_row < d_ff;
    const int rq = g_row >> 2;
    const uint32_t s_sh = static_cast<uint32_t>((g_row & 3) * 8);
    const uint32_t row_bp_base = bp_base + static_cast<uint32_t>(g_row * bpr * 2);
    const uint32_t row_sc_base = sc_base + static_cast<uint32_t>(rq * bpr);
    const uint32_t* my_hi = is_up ? up_hi : gate_hi;
    const uint32_t* my_lo = is_up ? up_lo : gate_lo;
    const uint32_t* my_sc = is_up ? up_sc : gate_sc;

    f32x8_t acc_g[2] = {f32x8_t{0, 0, 0, 0, 0, 0, 0, 0}, f32x8_t{0, 0, 0, 0, 0, 0, 0, 0}};
    f32x8_t acc_u[2] = {f32x8_t{0, 0, 0, 0, 0, 0, 0, 0}, f32x8_t{0, 0, 0, 0, 0, 0, 0, 0}};
    uint4 x_reg;
    uint4 w_reg[4];

    auto load_x = [&](int k0) {
        if (x_valid) {
            x_reg = ld_f32_8_to_f16_u4(x_rot + static_cast<size_t>(x_sl) * h_u + k0 + 8 * xq);
        } else {
            x_reg = make_uint4(0, 0, 0, 0);
        }
    };
    auto store_x = [&]() {
        *reinterpret_cast<uint4*>(&sA[xr][8 * xq]) = x_reg;
    };
    auto load_w = [&](int k0) {
        if (r_valid) {
            const int blk = (k0 >> 5) + bh;
            const uint32_t off = row_bp_base + static_cast<uint32_t>(blk * 2);
            const uint2 ph = *reinterpret_cast<const uint2*>(my_hi + off);
            const uint2 pl = *reinterpret_cast<const uint2*>(my_lo + off);
            const float s = unpack_ue5m3_f32(my_sc[row_sc_base + blk] >> s_sh);
            st_dequant_uprog24_blk32_regs(ph.x, ph.y, pl.x, pl.y, s, w_reg);
        } else {
            w_reg[0] = w_reg[1] = w_reg[2] = w_reg[3] = make_uint4(0, 0, 0, 0);
        }
    };
    auto store_w = [&]() {
        const int w_off = bh * 32;
        const int dst_row = (is_up ? BN : 0) + wr;
        *reinterpret_cast<uint4*>(&sB[dst_row][w_off + 0]) = w_reg[0];
        *reinterpret_cast<uint4*>(&sB[dst_row][w_off + 8]) = w_reg[1];
        *reinterpret_cast<uint4*>(&sB[dst_row][w_off + 16]) = w_reg[2];
        *reinterpret_cast<uint4*>(&sB[dst_row][w_off + 24]) = w_reg[3];
    };

    load_x(0);
    load_w(0);
    store_x();
    store_w();
    lds_barrier();

    const int a_row = sub * 16 + l16;
    const int b_row = 16 * wn + l16;

    for (int k0 = 0; k0 < h_u; k0 += BK) {
        const bool more = (k0 + BK) < h_u;
        if (more) {
            load_x(k0 + BK);
            load_w(k0 + BK);
        }
        if (sub_active) {
            const int par = (k0 >> 6) & 1;
            if (par == 0) {
#pragma unroll 1
                for (int ks = 0; ks < BK; ks += 16) {
                    const frag_t a = Ops::load_frag(&sA[a_row][ks + k_sub]);
                    const frag_t bg = Ops::load_frag(&sB[b_row][ks + k_sub]);
                    const frag_t bu = Ops::load_frag(&sB[BN + b_row][ks + k_sub]);
                    acc_g[0] = Ops::mma(a, bg, acc_g[0]);
                    acc_u[0] = Ops::mma(a, bu, acc_u[0]);
                }
            } else {
#pragma unroll 1
                for (int ks = 0; ks < BK; ks += 16) {
                    const frag_t a = Ops::load_frag(&sA[a_row][ks + k_sub]);
                    const frag_t bg = Ops::load_frag(&sB[b_row][ks + k_sub]);
                    const frag_t bu = Ops::load_frag(&sB[BN + b_row][ks + k_sub]);
                    acc_g[1] = Ops::mma(a, bg, acc_g[1]);
                    acc_u[1] = Ops::mma(a, bu, acc_u[1]);
                }
            }
        }
        if (more) {
            lds_barrier();
            store_x();
            store_w();
            lds_barrier();
        }
    }
    lds_barrier();

    float* sh_epi = reinterpret_cast<float*>(&sB[0][0]);
    const int col_l = 16 * wn + l16;
    if (sub_active) {
#pragma unroll
        for (int e = 0; e < 8; ++e) {
            const int row = 16 * sub + wmma_d_row(e, hi);
            if (row < cnt) {
                sh_epi[row * 80 + col_l] =
                    st_swiglu_val(acc_g[0][e] + acc_g[1][e], acc_u[0][e] + acc_u[1][e]);
            }
        }
    }
    lds_barrier();
    const int blk32 = wave & 1;
    const int row_grp = wave >> 1;
    const int out_col = r_base + blk32 * 32 + lane;
    const bool col_ok = out_col < d_ff;
#pragma unroll
    for (int pass = 0; pass < 8; ++pass) {
        const int row = row_grp * 8 + pass;
        if (row < cnt && col_ok) {
            const float v = sh_epi[row * 80 + blk32 * 32 + lane];
            const float rv = st_fwht32_lane(v, static_cast<uint32_t>(lane));
            const int col_sl = static_cast<int>(super_meta[tm + 2 + row * 2]) * k_used
                + static_cast<int>(super_meta[tm + 3 + row * 2]);
            act_out[static_cast<size_t>(col_sl) * d_ff + out_col] = rv;
        }
    }
#else
    (void)gate_hi; (void)gate_lo; (void)gate_sc; (void)up_hi; (void)up_lo; (void)up_sc;
    (void)x_rot; (void)super_meta; (void)tile_count; (void)act_out;
    (void)d_ff; (void)h; (void)k_used; (void)nb_blocks;
    (void)gu_bp_stride_u32; (void)gu_sc_stride_u32;
#endif
}

// Stage 2: down_proj DQ4 (UProg24), qwen4 geometry, direct slot_out write.
extern "C" __global__ void __launch_bounds__(256, 2)
moe_supertile_stage2_uprog24_wmma(
    const uint32_t* __restrict__ down_hi,
    const uint32_t* __restrict__ down_lo,
    const uint32_t* __restrict__ down_sc,
    const float* __restrict__ act_rot,
    const uint32_t* __restrict__ super_meta,
    const uint32_t* __restrict__ tile_count,
    float* __restrict__ slot_out,
    int h, int d_ff, int k_used, int nb_blocks,
    uint32_t dn_bp_stride_u32, uint32_t dn_sc_stride_u32)
{
#if DUBU_HAS_WMMA
    using Ops = WmmaOps<_Float16>;
    using frag_t = typename Ops::frag_t;

    constexpr int BK = 64, LDK = BK + 8, BM = 32, BN = 128;
    __shared__ _Float16 sA[BM][LDK] __attribute__((aligned(16)));
    __shared__ _Float16 sB[BN][LDK] __attribute__((aligned(16)));

    const int bid = static_cast<int>(blockIdx.x);
    const int nb = bid % nb_blocks;
    const int tile = bid / nb_blocks;
    if (tile >= static_cast<int>(tile_count[0])) return;
    const int r_base = nb * BN;

    const int tid = static_cast<int>(threadIdx.x);
    const int lane = tid & 31;
    const int wave = tid >> 5;
    const int l16 = lane & 15;
    const int hi = lane >> 4;
    const int k_sub = wmma_k_offset(hi);

    const int tm = tile * 68;
    const int exp_id = static_cast<int>(super_meta[tm]);
    const int cnt = static_cast<int>(super_meta[tm + 1]);
    const int n_sub = (cnt > 16) ? 2 : 1;

    const int bpr = d_ff >> 5;
    const uint32_t bp_base = static_cast<uint32_t>(exp_id) * dn_bp_stride_u32;
    const uint32_t sc_base = static_cast<uint32_t>(exp_id) * dn_sc_stride_u32;

    const int xr = tid >> 3;
    const int xq = tid & 7;
    const bool x_valid = xr < cnt;
    const int x_sl = x_valid
        ? (static_cast<int>(super_meta[tm + 2 + xr * 2]) * k_used
           + static_cast<int>(super_meta[tm + 3 + xr * 2]))
        : 0;

    const int wr = tid >> 1;
    const int bh = tid & 1;
    const int g_row = r_base + wr;
    const bool r_valid = g_row < h;
    const int rq = g_row >> 2;
    const uint32_t s_sh = static_cast<uint32_t>((g_row & 3) * 8);
    const uint32_t row_bp_base = bp_base + static_cast<uint32_t>(g_row * bpr * 2);
    const uint32_t row_sc_base = sc_base + static_cast<uint32_t>(rq * bpr);

    f32x8_t acc[2][2];
#pragma unroll
    for (int s = 0; s < 2; ++s)
#pragma unroll
        for (int p = 0; p < 2; ++p) acc[s][p] = f32x8_t{0, 0, 0, 0, 0, 0, 0, 0};

    uint4 x_reg;
    uint4 w_reg[4];

    auto load_x = [&](int k0) {
        if (x_valid) {
            x_reg = ld_f32_8_to_f16_u4(act_rot + static_cast<size_t>(x_sl) * d_ff + k0 + 8 * xq);
        } else {
            x_reg = make_uint4(0, 0, 0, 0);
        }
    };
    auto store_x = [&]() {
        *reinterpret_cast<uint4*>(&sA[xr][8 * xq]) = x_reg;
    };
    auto load_w = [&](int k0) {
        if (r_valid) {
            const int blk = (k0 >> 5) + bh;
            const uint32_t off = row_bp_base + static_cast<uint32_t>(blk * 2);
            const uint2 ph = *reinterpret_cast<const uint2*>(down_hi + off);
            const uint2 pl = *reinterpret_cast<const uint2*>(down_lo + off);
            const float s = unpack_ue5m3_f32(down_sc[row_sc_base + blk] >> s_sh);
            st_dequant_uprog24_blk32_regs(ph.x, ph.y, pl.x, pl.y, s, w_reg);
        } else {
            w_reg[0] = w_reg[1] = w_reg[2] = w_reg[3] = make_uint4(0, 0, 0, 0);
        }
    };
    auto store_w = [&]() {
        const int w_off = bh * 32;
        *reinterpret_cast<uint4*>(&sB[wr][w_off + 0]) = w_reg[0];
        *reinterpret_cast<uint4*>(&sB[wr][w_off + 8]) = w_reg[1];
        *reinterpret_cast<uint4*>(&sB[wr][w_off + 16]) = w_reg[2];
        *reinterpret_cast<uint4*>(&sB[wr][w_off + 24]) = w_reg[3];
    };

    load_x(0);
    load_w(0);
    store_x();
    store_w();
    lds_barrier();

    const int a_row0 = l16;
    const int a_row1 = 16 + l16;
    const int b_row = 16 * wave + l16;

    for (int k0 = 0; k0 < d_ff; k0 += BK) {
        const bool more = (k0 + BK) < d_ff;
        if (more) {
            load_x(k0 + BK);
            load_w(k0 + BK);
        }
        const int par = (k0 >> 6) & 1;
        if (par == 0) {
#pragma unroll 1
            for (int ks = 0; ks < BK; ks += 16) {
                const frag_t b = Ops::load_frag(&sB[b_row][ks + k_sub]);
                const frag_t a0 = Ops::load_frag(&sA[a_row0][ks + k_sub]);
                acc[0][0] = Ops::mma(a0, b, acc[0][0]);
                if (n_sub > 1) {
                    const frag_t a1 = Ops::load_frag(&sA[a_row1][ks + k_sub]);
                    acc[1][0] = Ops::mma(a1, b, acc[1][0]);
                }
            }
        } else {
#pragma unroll 1
            for (int ks = 0; ks < BK; ks += 16) {
                const frag_t b = Ops::load_frag(&sB[b_row][ks + k_sub]);
                const frag_t a0 = Ops::load_frag(&sA[a_row0][ks + k_sub]);
                acc[0][1] = Ops::mma(a0, b, acc[0][1]);
                if (n_sub > 1) {
                    const frag_t a1 = Ops::load_frag(&sA[a_row1][ks + k_sub]);
                    acc[1][1] = Ops::mma(a1, b, acc[1][1]);
                }
            }
        }
        if (more) {
            lds_barrier();
            store_x();
            store_w();
            lds_barrier();
        }
    }

    const int out_row = r_base + 16 * wave + l16;
    const bool row_ok = out_row < h;
#pragma unroll
    for (int s = 0; s < 2; ++s) {
        if (s < n_sub) {
#pragma unroll
            for (int e = 0; e < 8; ++e) {
                const int tokrow = 16 * s + wmma_d_row(e, hi);
                if (tokrow < cnt && row_ok) {
                    const int sl = static_cast<int>(super_meta[tm + 2 + tokrow * 2]) * k_used
                        + static_cast<int>(super_meta[tm + 3 + tokrow * 2]);
                    slot_out[static_cast<size_t>(sl) * h + out_row] =
                        acc[s][0][e] + acc[s][1][e];
                }
            }
        }
    }
#endif
}

// Stage 2: down_proj DQ3 (U3Sliced), row-quad b2/b1 layout, qwen4 geometry.
extern "C" __global__ void __launch_bounds__(256, 2)
moe_supertile_stage2_u3_wmma(
    const uint32_t* __restrict__ down_b2,
    const uint32_t* __restrict__ down_b1,
    const uint32_t* __restrict__ down_sc,
    const float* __restrict__ act_rot,
    const uint32_t* __restrict__ super_meta,
    const uint32_t* __restrict__ tile_count,
    float* __restrict__ slot_out,
    int h, int d_ff, int k_used, int nb_blocks,
    uint32_t dn_b2_u32_stride, uint32_t dn_b1_u32_stride, uint32_t dn_sc_stride_u32)
{
#if DUBU_HAS_WMMA
    using Ops = WmmaOps<_Float16>;
    using frag_t = typename Ops::frag_t;

    constexpr int BK = 64, LDK = BK + 8, BM = 32, BN = 128;
    __shared__ _Float16 sA[BM][LDK] __attribute__((aligned(16)));
    __shared__ _Float16 sB[BN][LDK] __attribute__((aligned(16)));

    const int bid = static_cast<int>(blockIdx.x);
    const int nb = bid % nb_blocks;
    const int tile = bid / nb_blocks;
    if (tile >= static_cast<int>(tile_count[0])) return;
    const int r_base = nb * BN;

    const int tid = static_cast<int>(threadIdx.x);
    const int lane = tid & 31;
    const int wave = tid >> 5;
    const int l16 = lane & 15;
    const int hi = lane >> 4;
    const int k_sub = wmma_k_offset(hi);

    const int tm = tile * 68;
    const int exp_id = static_cast<int>(super_meta[tm]);
    const int cnt = static_cast<int>(super_meta[tm + 1]);
    const int n_sub = (cnt > 16) ? 2 : 1;

    const int bpr = d_ff >> 5;
    const uint32_t b2_base = static_cast<uint32_t>(exp_id) * dn_b2_u32_stride;
    const uint32_t b1_base = static_cast<uint32_t>(exp_id) * dn_b1_u32_stride;
    const uint32_t sc_base = static_cast<uint32_t>(exp_id) * dn_sc_stride_u32;

    const int xr = tid >> 3;
    const int xq = tid & 7;
    const bool x_valid = xr < cnt;
    const int x_sl = x_valid
        ? (static_cast<int>(super_meta[tm + 2 + xr * 2]) * k_used
           + static_cast<int>(super_meta[tm + 3 + xr * 2]))
        : 0;

    // Coalesced Row-Quad mapping: adjacent lanes (tid & 3) read 4 contiguous rows per quad.
    const int rq_loc = tid >> 3;
    const int bh = (tid >> 2) & 1;
    const int r_in_q = tid & 3;
    const int wr = (rq_loc << 2) | r_in_q;
    const int g_row = r_base + wr;
    const bool r_valid = g_row < h;
    const int rq = g_row >> 2;
    const uint32_t s_sh = static_cast<uint32_t>(r_in_q * 8);
    const uint32_t sc_row_base = sc_base + static_cast<uint32_t>(rq * bpr);

    f32x8_t acc[2][2];
#pragma unroll
    for (int s = 0; s < 2; ++s)
#pragma unroll
        for (int p = 0; p < 2; ++p) acc[s][p] = f32x8_t{0, 0, 0, 0, 0, 0, 0, 0};

    uint4 x_reg;
    uint32_t w2_0 = 0u, w2_1 = 0u, w1_r = 0u, sc_r = 0u;

    auto load_x = [&](int k0) {
        if (x_valid) {
            x_reg = ld_f32_8_to_f16_u4(act_rot + static_cast<size_t>(x_sl) * d_ff + k0 + 8 * xq);
        } else {
            x_reg = make_uint4(0, 0, 0, 0);
        }
    };
    auto store_x = [&]() {
        *reinterpret_cast<uint4*>(&sA[xr][8 * xq]) = x_reg;
    };
    auto load_w = [&](int k0) {
        if (r_valid) {
            const int blk = (k0 >> 5) + bh;
            const int q_blk = rq * bpr + blk;
            sc_r = down_sc[sc_row_base + blk];
            w2_0 = down_b2[b2_base + static_cast<uint32_t>(q_blk * 8 + r_in_q)];
            w2_1 = down_b2[b2_base + static_cast<uint32_t>(q_blk * 8 + 4 + r_in_q)];
            w1_r = down_b1[b1_base + static_cast<uint32_t>(q_blk * 4 + r_in_q)];
        }
    };
    auto store_w = [&]() {
        const int w_off = bh * 32;
        if (r_valid) {
            const float s = unpack_ue5m3_f32(sc_r >> s_sh);
            const f16x2_t vs = f16x2_t{static_cast<_Float16>(s), static_cast<_Float16>(s)};
            const f16x2_t vnb = f16x2_t{static_cast<_Float16>(-3.5f * s), static_cast<_Float16>(-3.5f * s)};
            const uint32_t w2a[2] = {w2_0, w2_1};
#pragma unroll
            for (int hf = 0; hf < 2; ++hf) {
                const uint32_t w2 = w2a[hf];
                const uint32_t mb = w1_r >> (hf * 16);
                const uint32_t p0 = st_dequant_q2_pk_f16(((w2 & 3u) << 1) | (mb & 1u),
                                                         (((w2 >> 2) & 3u) << 1) | ((mb >> 1) & 1u), vs, vnb);
                const uint32_t p1 = st_dequant_q2_pk_f16((((w2 >> 4) & 3u) << 1) | ((mb >> 2) & 1u),
                                                         (((w2 >> 6) & 3u) << 1) | ((mb >> 3) & 1u), vs, vnb);
                const uint32_t p2 = st_dequant_q2_pk_f16((((w2 >> 8) & 3u) << 1) | ((mb >> 4) & 1u),
                                                         (((w2 >> 10) & 3u) << 1) | ((mb >> 5) & 1u), vs, vnb);
                const uint32_t p3 = st_dequant_q2_pk_f16((((w2 >> 12) & 3u) << 1) | ((mb >> 6) & 1u),
                                                         (((w2 >> 14) & 3u) << 1) | ((mb >> 7) & 1u), vs, vnb);
                const uint32_t p4 = st_dequant_q2_pk_f16((((w2 >> 16) & 3u) << 1) | ((mb >> 8) & 1u),
                                                         (((w2 >> 18) & 3u) << 1) | ((mb >> 9) & 1u), vs, vnb);
                const uint32_t p5 = st_dequant_q2_pk_f16((((w2 >> 20) & 3u) << 1) | ((mb >> 10) & 1u),
                                                         (((w2 >> 22) & 3u) << 1) | ((mb >> 11) & 1u), vs, vnb);
                const uint32_t p6 = st_dequant_q2_pk_f16((((w2 >> 24) & 3u) << 1) | ((mb >> 12) & 1u),
                                                         (((w2 >> 26) & 3u) << 1) | ((mb >> 13) & 1u), vs, vnb);
                const uint32_t p7 = st_dequant_q2_pk_f16((((w2 >> 28) & 3u) << 1) | ((mb >> 14) & 1u),
                                                         (((w2 >> 30) & 3u) << 1) | ((mb >> 15) & 1u), vs, vnb);
                *reinterpret_cast<uint4*>(&sB[wr][w_off + hf * 16 + 0]) = make_uint4(p0, p1, p2, p3);
                *reinterpret_cast<uint4*>(&sB[wr][w_off + hf * 16 + 8]) = make_uint4(p4, p5, p6, p7);
            }
        } else {
            const uint4 z4 = make_uint4(0u, 0u, 0u, 0u);
            *reinterpret_cast<uint4*>(&sB[wr][w_off + 0]) = z4;
            *reinterpret_cast<uint4*>(&sB[wr][w_off + 8]) = z4;
            *reinterpret_cast<uint4*>(&sB[wr][w_off + 16]) = z4;
            *reinterpret_cast<uint4*>(&sB[wr][w_off + 24]) = z4;
        }
    };

    load_x(0);
    load_w(0);
    store_x();
    store_w();
    lds_barrier();

    const int a_row0 = l16;
    const int a_row1 = 16 + l16;
    const int b_row = 16 * wave + l16;

    for (int k0 = 0; k0 < d_ff; k0 += BK) {
        const bool more = (k0 + BK) < d_ff;
        if (more) {
            load_x(k0 + BK);
            load_w(k0 + BK);
        }
        const int par = (k0 >> 6) & 1;
        if (par == 0) {
#pragma unroll 1
            for (int ks = 0; ks < BK; ks += 16) {
                const frag_t b = Ops::load_frag(&sB[b_row][ks + k_sub]);
                const frag_t a0 = Ops::load_frag(&sA[a_row0][ks + k_sub]);
                acc[0][0] = Ops::mma(a0, b, acc[0][0]);
                if (n_sub > 1) {
                    const frag_t a1 = Ops::load_frag(&sA[a_row1][ks + k_sub]);
                    acc[1][0] = Ops::mma(a1, b, acc[1][0]);
                }
            }
        } else {
#pragma unroll 1
            for (int ks = 0; ks < BK; ks += 16) {
                const frag_t b = Ops::load_frag(&sB[b_row][ks + k_sub]);
                const frag_t a0 = Ops::load_frag(&sA[a_row0][ks + k_sub]);
                acc[0][1] = Ops::mma(a0, b, acc[0][1]);
                if (n_sub > 1) {
                    const frag_t a1 = Ops::load_frag(&sA[a_row1][ks + k_sub]);
                    acc[1][1] = Ops::mma(a1, b, acc[1][1]);
                }
            }
        }
        if (more) {
            lds_barrier();
            store_x();
            store_w();
            lds_barrier();
        }
    }

    const int out_row = r_base + 16 * wave + l16;
    const bool row_ok = out_row < h;
#pragma unroll
    for (int s = 0; s < 2; ++s) {
        if (s < n_sub) {
#pragma unroll
            for (int e = 0; e < 8; ++e) {
                const int tokrow = 16 * s + wmma_d_row(e, hi);
                if (tokrow < cnt && row_ok) {
                    const int sl = static_cast<int>(super_meta[tm + 2 + tokrow * 2]) * k_used
                        + static_cast<int>(super_meta[tm + 3 + tokrow * 2]);
                    slot_out[static_cast<size_t>(sl) * h + out_row] =
                        acc[s][0][e] + acc[s][1][e];
                }
            }
        }
    }
#endif
}



// exp-1 W7: T1 loop-diet and Variant C fused gate/up helpers. Shared prelude
// types/functions (f32x8_t, f16x2_t, f16x16_t, lds_barrier, wmma_d_row, WmmaOps,
// ld_f32_8_to_f16_u4_scaled, tanh_safe_f32, DUBU_T1_SETPRIO_*, T1PrefetchTag)
// are defined earlier in this source.
template <int OFF>
static __device__ __forceinline__ int t1_bfe_i8(uint32_t w) {
    int r;
    asm("v_bfe_i32 %0, %1, %2, 8" : "=v"(r) : "v"(w), "n"(OFF));
    return r;
}

// gfx1151 HIPRTC rejects the packed `v_cvt_pk_f16_f32` mnemonic (not supported
// on this GPU); scalar RNE converts write the `.l`/`.h` halves of one register
// and are bit-identical to `static_cast<_Float16>(x * 1.0f)`.
static __device__ __forceinline__ uint4 ld_f32_8_to_f16_u4_unit(const float* p) {
    const float4 v0 = *reinterpret_cast<const float4*>(p);
    const float4 v1 = *reinterpret_cast<const float4*>(p + 4);
    _Float16 h[8] = {
        static_cast<_Float16>(v0.x), static_cast<_Float16>(v0.y),
        static_cast<_Float16>(v0.z), static_cast<_Float16>(v0.w),
        static_cast<_Float16>(v1.x), static_cast<_Float16>(v1.y),
        static_cast<_Float16>(v1.z), static_cast<_Float16>(v1.w),
    };
    return *reinterpret_cast<const uint4*>(h);
}

// 8 signed int8 (two u32 words) * f16 scale -> 8 f16 (4 packed half2 pairs).
// Same value as dequant_q8_8_to_u4: f16(f32(q) * f32(d_h)) == f16_mul(f16(q), d_h)
// because q is f16-exact and the exact product rounds once to f16 either way.
static __device__ __forceinline__ uint4 dequant_q8_8_to_u4_vec(uint2 q2, _Float16 d_h) {
    const int b0 = t1_bfe_i8<0>(q2.x), b1 = t1_bfe_i8<8>(q2.x);
    const int b2 = t1_bfe_i8<16>(q2.x), b3 = t1_bfe_i8<24>(q2.x);
    const int b4 = t1_bfe_i8<0>(q2.y), b5 = t1_bfe_i8<8>(q2.y);
    const int b6 = t1_bfe_i8<16>(q2.y), b7 = t1_bfe_i8<24>(q2.y);
    const f16x2_t d2 = {d_h, d_h};
    const f16x2_t p0 =
        f16x2_t{static_cast<_Float16>(static_cast<short>(b0)),
                static_cast<_Float16>(static_cast<short>(b1))} *
        d2;
    const f16x2_t p1 =
        f16x2_t{static_cast<_Float16>(static_cast<short>(b2)),
                static_cast<_Float16>(static_cast<short>(b3))} *
        d2;
    const f16x2_t p2 =
        f16x2_t{static_cast<_Float16>(static_cast<short>(b4)),
                static_cast<_Float16>(static_cast<short>(b5))} *
        d2;
    const f16x2_t p3 =
        f16x2_t{static_cast<_Float16>(static_cast<short>(b6)),
                static_cast<_Float16>(static_cast<short>(b7))} *
        d2;
    uint4 o;
    o.x = __builtin_bit_cast(uint32_t, p0);
    o.y = __builtin_bit_cast(uint32_t, p1);
    o.z = __builtin_bit_cast(uint32_t, p2);
    o.w = __builtin_bit_cast(uint32_t, p3);
    return o;
}

// Strict-math activation expressions mirroring kernels::activation:
// gelu_tanh(g): 0.5*g*(1 + tanh_safe(0.7978846*(g + 0.044715*g^3))).
// silu(g): g/(1 + exp(-g)). All f32, multiply by up last.
static __device__ __forceinline__ float t1_glu_strict(float g, float u, int act_type) {
    if (act_type == 1) {
        const float inner = 0.7978846f * (g + 0.044715f * g * g * g);
        return 0.5f * g * (1.0f + tanh_safe_f32(inner)) * u;
    }
    return (g / (1.0f + expf(-g))) * u;
}


// ---------------------------------------------------------------------------
// Grouped Stream-K WMMA super-tile kernels with GPU-built indirect descriptor
// scheduling, tunable n_first MALL swizzle, dual-regime dispatch and symmetric
// A/B prefetch bounds guards. New entrypoints are additive; existing supertile
// entrypoints above keep their ABI unchanged.
// ---------------------------------------------------------------------------

static __device__ __forceinline__ int st_flat_split_k(int m) {
    if (m <= 8) return 4;
    if (m <= 12) return 3;
    return 2;
}

// Grouped Stream-K worker over descriptor `(tile, nb)` tasks with a flat
// 16x64 tile regime for small per-expert M (split_k 2..=4).
//
// Layout: 8 Wave32s = n_lanes (4 for split_k=2, 2 for split_k=3/4) x split_k
// K-slicers. Every K 32-block is owned by exactly one k_lane
// (`global_block % split_k == k_lane`), so the union of all k_lanes covers the
// full K range with zero skipped blocks. A 128-wide macro tile is cooperatively
// loaded into LDS (16-byte segments; gate/up/X have disjoint regions) and each
// k_lane computes only its owned 32-blocks. Gate and up partials are reduced
// through the two 8 KiB buffers (reusing sG and sU after the K loop), with
// exactly one atomicAdd contribution per k_lane per output cell.
extern "C" __global__ void __launch_bounds__(256, 3)
moe_supertile_streamk_stage1_flat16x64_wmma_i8(
    const uint32_t* __restrict__ gate_hi,
    const uint32_t* __restrict__ gate_lo,
    const uint32_t* __restrict__ gate_sc,
    const uint32_t* __restrict__ up_hi,
    const uint32_t* __restrict__ up_lo,
    const uint32_t* __restrict__ up_sc,
    const uint32_t* __restrict__ x_q8_qs,
    const float* __restrict__ x_q8_scales,
    const uint32_t* __restrict__ super_meta,
    const uint32_t* __restrict__ tile_count,
    uint32_t* __restrict__ act_q8_qs,
    float* __restrict__ act_q8_scales,
    int d_ff, int h, int k_used, int nb_blocks,
    uint32_t gu_bp_stride_u32, uint32_t gu_sc_stride_u32)
{
#if DUBU_HAS_WMMA
    constexpr int BN = 64, BK = 64, BK_STEP = 2, MACRO_K = BK * BK_STEP;
    constexpr int MAX_M = 32;
    // sG/sU are reused as 8 KiB (2048 f32 = 32 rows x 64 cols) gate/up
    // reduction buffers after the K loop. Total LDS = 21,504 B.
    __shared__ int8_t sX[MAX_M][MACRO_K] __attribute__((aligned(16)));
    __shared__ int8_t sG[BN][MACRO_K] __attribute__((aligned(16)));
    __shared__ int8_t sU[BN][MACRO_K] __attribute__((aligned(16)));
    __shared__ float sX_sc[MAX_M][4];
    __shared__ uint8_t sG_sc[BN][4];
    __shared__ uint8_t sU_sc[BN][4];

    const int tid = static_cast<int>(threadIdx.x);
    const int lane = tid & 31;
    const int wave = tid >> 5;
    const int l16 = lane & 15;
    const int hi = lane >> 4;
    const int total_tiles = static_cast<int>(tile_count[0]);
    const int workers = static_cast<int>(gridDim.x);
    const int grid_tiles = workers / nb_blocks;
    const int n_first = st_decode_n_first(grid_tiles);
    const int total_tasks = total_tiles * nb_blocks;
    int sk_start = 0, sk_count = 0;
    st_streamk_range(total_tasks, workers, static_cast<int>(blockIdx.x), &sk_start, &sk_count);

    const int bpr = h >> 5;
    const int x_qs_stride = h >> 2;
    const int x_row = tid >> 3;         // 0..31, one 16-byte segment per thread
    const int xq8 = tid & 7;            // 0..7 within a 128-K macro tile
    const int wr = tid >> 2;            // 0..63 weight row
    const int wj = tid & 3;             // 0..3 32-block within macro
    const int srow = tid >> 2;          // 0..31 (used when tid < 128)
    const int sj = tid & 3;             // 0..3 (used when tid < 128)

    for (int sk_task = sk_start; sk_task < sk_start + sk_count; ++sk_task) {
        int tile = 0, nb = 0;
        st_mall_swizzle(sk_task, total_tiles, nb_blocks, n_first, &tile, &nb);
        const int n0 = nb * BN;
        const int tm = tile * 68;
        const size_t exp_id = static_cast<size_t>(super_meta[tm]);
        const int cnt = static_cast<int>(super_meta[tm + 1]);
        const bool has_s1 = (cnt > 16);
        const int split_k = st_flat_split_k(cnt);
        const int n_lanes = (split_k == 2) ? 4 : 2;
        const int chunks_per_wave = (split_k == 2) ? 1 : 2;
        const int active_waves = n_lanes * split_k;
        const bool active = (wave < active_waves);
        const int n_lane = wave & (n_lanes - 1);
        const int k_lane = wave / n_lanes;

        const size_t bp_exp = exp_id * static_cast<size_t>(gu_bp_stride_u32);
        const size_t sc_exp = exp_id * static_cast<size_t>(gu_sc_stride_u32);

        const bool x_valid = (x_row < cnt) && (x_row < MAX_M);
        const size_t x_tok = x_valid
            ? static_cast<size_t>(super_meta[tm + 2 + x_row * 2])
            : 0u;
        const bool xs_valid = (tid < 128) && (srow < cnt) && (srow < MAX_M);
        const size_t xs_tok = xs_valid
            ? static_cast<size_t>(super_meta[tm + 2 + srow * 2])
            : 0u;
        const int grow = n0 + wr;
        const bool r_valid = grow < d_ff;
        const int rq = grow >> 2;
        const uint32_t s_sh = static_cast<uint32_t>((grow & 3) * 8);

        f32x8_t acc_g[2][2];
        f32x8_t acc_u[2][2];
#pragma unroll
        for (int ci = 0; ci < 2; ++ci) {
#pragma unroll
            for (int s = 0; s < 2; ++s) {
                acc_g[ci][s] = f32x8_t{0, 0, 0, 0, 0, 0, 0, 0};
                acc_u[ci][s] = f32x8_t{0, 0, 0, 0, 0, 0, 0, 0};
            }
        }

        for (int k0 = 0; k0 < h; k0 += MACRO_K) {
            // Load X: 32 rows x 8 x 16-byte segments (unique writer per segment).
            const int x_gblk = (k0 >> 5) + (xq8 >> 1);
            const bool pf_x = st_prefetch_block_ok(x_gblk * 32, h, 32);
            const bool pf_x_sym = st_prefetch_block_ok(x_gblk * 32, h, 32);
            if (pf_x && pf_x_sym && x_valid) {
                const uint4 qx = *reinterpret_cast<const uint4*>(
                    x_q8_qs + x_tok * x_qs_stride + (k0 >> 2) + xq8 * 4);
                *reinterpret_cast<uint4*>(&sX[x_row][xq8 * 16]) = qx;
            } else {
                *reinterpret_cast<uint4*>(&sX[x_row][xq8 * 16]) = make_uint4(0u, 0u, 0u, 0u);
            }

            // X scales: 32 rows x 4 32-blocks, written by tid < 128 uniquely.
            const int xs_gblk = (k0 >> 5) + sj;
            const bool pf_xs = st_prefetch_block_ok(xs_gblk * 32, h, 32);
            if (tid < 128) {
                sX_sc[srow][sj] = (pf_xs && xs_valid)
                    ? x_q8_scales[xs_tok * static_cast<size_t>(bpr) + static_cast<size_t>(xs_gblk)]
                    : 0.0f;
            }

            // Load gate/up weights: 64 rows x 4 32-blocks; unique (wr, wj).
            const int w_gblk = (k0 >> 5) + wj;
            const bool pf_b = st_prefetch_block_ok(w_gblk * 32, h, 32);
            if (pf_b && r_valid) {
                const size_t bp_off = static_cast<size_t>(grow * bpr + w_gblk) * 2u;
                const uint32_t gph0 = gate_hi[bp_exp + bp_off];
                const uint32_t gph1 = gate_hi[bp_exp + bp_off + 1u];
                const uint32_t gpl0 = gate_lo[bp_exp + bp_off];
                const uint32_t gpl1 = gate_lo[bp_exp + bp_off + 1u];
                *reinterpret_cast<uint4*>(&sG[wr][wj * 32]) =
                    st_unpack_uprog24_half_i8(gph0, gpl0);
                *reinterpret_cast<uint4*>(&sG[wr][wj * 32 + 16]) =
                    st_unpack_uprog24_half_i8(gph1, gpl1);
                const uint32_t uph0 = up_hi[bp_exp + bp_off];
                const uint32_t uph1 = up_hi[bp_exp + bp_off + 1u];
                const uint32_t upl0 = up_lo[bp_exp + bp_off];
                const uint32_t upl1 = up_lo[bp_exp + bp_off + 1u];
                *reinterpret_cast<uint4*>(&sU[wr][wj * 32]) =
                    st_unpack_uprog24_half_i8(uph0, upl0);
                *reinterpret_cast<uint4*>(&sU[wr][wj * 32 + 16]) =
                    st_unpack_uprog24_half_i8(uph1, upl1);
                const size_t sc_off = sc_exp + static_cast<size_t>(rq * bpr + w_gblk);
                sG_sc[wr][wj] = static_cast<uint8_t>((gate_sc[sc_off] >> s_sh) & 0xFFu);
                sU_sc[wr][wj] = static_cast<uint8_t>((up_sc[sc_off] >> s_sh) & 0xFFu);
            } else {
                const uint4 z4 = make_uint4(0u, 0u, 0u, 0u);
                *reinterpret_cast<uint4*>(&sG[wr][wj * 32]) = z4;
                *reinterpret_cast<uint4*>(&sG[wr][wj * 32 + 16]) = z4;
                *reinterpret_cast<uint4*>(&sU[wr][wj * 32]) = z4;
                *reinterpret_cast<uint4*>(&sU[wr][wj * 32 + 16]) = z4;
                sG_sc[wr][wj] = 0u;
                sU_sc[wr][wj] = 0u;
            }
            lds_barrier();

            if (active) {
#pragma unroll
                for (int ci = 0; ci < 2; ++ci) {
                    if (ci < chunks_per_wave) {
                        const int chunk = n_lane * chunks_per_wave + ci;
                        const int br = chunk * 16 + l16;
                        const int out_col = n0 + br;
                        const bool col_valid = out_col < d_ff;
#pragma unroll
                        for (int j = 0; j < 4; ++j) {
                            const int gblk = (k0 >> 5) + j;
                            const bool blk_ok = st_prefetch_block_ok(gblk * 32, h, 32);
                            if (blk_ok && col_valid && ((gblk % split_k) == k_lane)) {
                                const float wg_s = 0.5f * unpack_ue5m3_f32(sG_sc[br][j]);
                                const float wu_s = 0.5f * unpack_ue5m3_f32(sU_sc[br][j]);
                                const int koff = j * 32;
                                i32x8_t ig0 = {0, 0, 0, 0, 0, 0, 0, 0};
                                i32x8_t iu0 = {0, 0, 0, 0, 0, 0, 0, 0};
                                i32x8_t ig1 = {0, 0, 0, 0, 0, 0, 0, 0};
                                i32x8_t iu1 = {0, 0, 0, 0, 0, 0, 0, 0};
#pragma unroll
                                for (int ks = 0; ks < 2; ++ks) {
                                    const int kk = koff + ks * 16 + wmma_k_offset(hi);
                                    const WmmaI8Ops::frag_t wg = WmmaI8Ops::load_frag(&sG[br][kk]);
                                    const WmmaI8Ops::frag_t wu = WmmaI8Ops::load_frag(&sU[br][kk]);
                                    const WmmaI8Ops::frag_t x0 = WmmaI8Ops::load_frag(&sX[l16][kk]);
                                    ig0 = WmmaI8Ops::mma(x0, wg, ig0);
                                    iu0 = WmmaI8Ops::mma(x0, wu, iu0);
                                    if (has_s1) {
                                        const WmmaI8Ops::frag_t x1 =
                                            WmmaI8Ops::load_frag(&sX[16 + l16][kk]);
                                        ig1 = WmmaI8Ops::mma(x1, wg, ig1);
                                        iu1 = WmmaI8Ops::mma(x1, wu, iu1);
                                    }
                                }
#pragma unroll
                                for (int e = 0; e < 8; ++e) {
                                    const int mr = wmma_d_row(e, hi);
                                    acc_g[ci][0][e] = fmaf(
                                        static_cast<float>(ig0[e]),
                                        sX_sc[mr][j] * wg_s,
                                        acc_g[ci][0][e]);
                                    acc_u[ci][0][e] = fmaf(
                                        static_cast<float>(iu0[e]),
                                        sX_sc[mr][j] * wu_s,
                                        acc_u[ci][0][e]);
                                    if (has_s1) {
                                        acc_g[ci][1][e] = fmaf(
                                            static_cast<float>(ig1[e]),
                                            sX_sc[16 + mr][j] * wg_s,
                                            acc_g[ci][1][e]);
                                        acc_u[ci][1][e] = fmaf(
                                            static_cast<float>(iu1[e]),
                                            sX_sc[16 + mr][j] * wu_s,
                                            acc_u[ci][1][e]);
                                    }
                                }
                            }
                        }
                    }
                }
            }
            lds_barrier();
        }

        // Reuse sG/sU as 32x64 f32 gate/up reduction buffers.
        float* sh_g = reinterpret_cast<float*>(&sG[0][0]);
        float* sh_u = reinterpret_cast<float*>(&sU[0][0]);
        for (int i = tid; i < MAX_M * BN; i += 256) {
            sh_g[i] = 0.0f;
            sh_u[i] = 0.0f;
        }
        lds_barrier();
        if (active) {
#pragma unroll
            for (int ci = 0; ci < 2; ++ci) {
                if (ci < chunks_per_wave) {
                    const int chunk = n_lane * chunks_per_wave + ci;
                    const int col_local = chunk * 16 + l16;
                    if (n0 + col_local < d_ff) {
#pragma unroll
                        for (int s = 0; s < 2; ++s) {
                            if (s == 0 || has_s1) {
#pragma unroll
                                for (int e = 0; e < 8; ++e) {
                                    const int mr = s * 16 + wmma_d_row(e, hi);
                                    if (mr < cnt) {
                                        const int idx = mr * BN + col_local;
                                        atomicAdd(&sh_g[idx], acc_g[ci][s][e]);
                                        atomicAdd(&sh_u[idx], acc_u[ci][s][e]);
                                    }
                                }
                            }
                        }
                    }
                }
            }
        }
        lds_barrier();

        const int n_blks_dff = d_ff >> 5;
        const int blk_x0 = n0 >> 5;
        for (int idx = wave; idx < cnt * 2; idx += 8) {
            const int lm = idx >> 1;
            const int b_loc = idx & 1;
            const int col0 = b_loc * 32 + lane;
            const int out_col = n0 + col0;
            const bool col_ok = out_col < d_ff;
            const float g = col_ok ? sh_g[lm * BN + col0] : 0.0f;
            const float u = col_ok ? sh_u[lm * BN + col0] : 0.0f;
            const size_t tok = static_cast<size_t>(super_meta[tm + 2 + lm * 2]);
            const size_t sl = tok * static_cast<size_t>(k_used)
                + static_cast<size_t>(super_meta[tm + 3 + lm * 2]);
            st_wave32_fwht32_q8_1_nosum_val(
                st_swiglu_val(g, u),
                lane,
                sl * static_cast<size_t>(n_blks_dff) + static_cast<size_t>(blk_x0 + b_loc),
                act_q8_qs,
                act_q8_scales);
        }
        lds_barrier();
    }
#endif
}

// Grouped Stream-K 64x128 LDS tile kernel for the large-M regime.
extern "C" __global__ void __launch_bounds__(256, 3)
moe_supertile_streamk_stage2_lds64x128_wmma_i8(
    const uint32_t* __restrict__ down_hi,
    const uint32_t* __restrict__ down_lo,
    const uint32_t* __restrict__ down_sc,
    const uint32_t* __restrict__ act_q8_qs,
    const float* __restrict__ act_q8_scales,
    const uint32_t* __restrict__ super_meta,
    const uint32_t* __restrict__ tile_count,
    const float* __restrict__ top_w,
    float* __restrict__ out_buf,
    int h, int d_ff, int k_used, int nb_blocks,
    uint32_t dn_bp_stride_u32, uint32_t dn_sc_stride_u32,
    int use_atomic_reduce)
{
#if DUBU_HAS_WMMA
    constexpr int BM = 64, BN = 128, BK = 64;
    constexpr int ACTIVE_M = 32;
    __shared__ int8_t sX[BM][BK] __attribute__((aligned(16)));
    __shared__ int8_t sW[BN][BK] __attribute__((aligned(16)));
    __shared__ float sX_sc[BM][2];
    __shared__ uint8_t sW_sc[BN][2];

    const int tid = static_cast<int>(threadIdx.x);
    const int lane = tid & 31;
    const int wave = tid >> 5;
    const int l16 = lane & 15;
    const int hi = lane >> 4;
    const int total_tiles = static_cast<int>(tile_count[0]);
    const int workers = static_cast<int>(gridDim.x);
    const int grid_tiles = workers / nb_blocks;
    const int n_first = st_decode_n_first(grid_tiles);
    const int total_tasks = total_tiles * nb_blocks;
    int sk_start = 0, sk_count = 0;
    st_streamk_range(total_tasks, workers, static_cast<int>(blockIdx.x), &sk_start, &sk_count);

    const int bpr = d_ff >> 5;
    const int x_qs_stride = d_ff >> 2;
    const int x_row = tid >> 2;         // 0..63, one 16-byte segment per thread
    const int xq4 = tid & 3;            // 0..3 within a 64-K block
    const int wr = tid >> 1;            // 0..127 weight row within BN
    const int bh = tid & 1;             // 0..1 32-block within BK=64

    for (int sk_task = sk_start; sk_task < sk_start + sk_count; ++sk_task) {
        int tile = 0, nb = 128;
        st_mall_swizzle(sk_task, total_tiles, nb_blocks, n_first, &tile, &nb);
        const int n0 = nb * BN;
        const int tm = tile * 68;
        const size_t exp_id = static_cast<size_t>(super_meta[tm]);
        const int cnt = static_cast<int>(super_meta[tm + 1]);
        const size_t bp_exp = exp_id * static_cast<size_t>(dn_bp_stride_u32);
        const size_t sc_exp = exp_id * static_cast<size_t>(dn_sc_stride_u32);

        const bool x_row_valid = (x_row < ACTIVE_M) && (x_row < cnt);
        const size_t slot_id = x_row_valid
            ? (static_cast<size_t>(super_meta[tm + 2 + x_row * 2]) * static_cast<size_t>(k_used)
                + static_cast<size_t>(super_meta[tm + 3 + x_row * 2]))
            : 0u;
        const int grow = n0 + wr;
        const bool r_valid = grow < h;
        const int rq = grow >> 2;
        const uint32_t s_sh = static_cast<uint32_t>((grow & 3) * 8);

        f32x8_t acc0 = f32x8_t{0, 0, 0, 0, 0, 0, 0, 0};
        f32x8_t acc1 = f32x8_t{0, 0, 0, 0, 0, 0, 0, 0};

        for (int k0 = 0; k0 < d_ff; k0 += BK) {
            // The symmetric A/B bounds guard checks the actual 32-block being
            // loaded in this 64-K iteration (never k0+128), including valid
            // partial tails while zeroing any block past end_k.
            const int x_blk = (k0 >> 5) + (xq4 >> 1);
            const bool pf_a = st_prefetch_block_ok(x_blk * 32, d_ff, 32);

            // Activation load: rows 0..31 only (descriptor slots max 32), rows
            // 32..63 zeroed so stale LDS is never consumed.
            const bool x_ok = pf_a && x_row_valid;
            if (x_ok) {
                const uint4 qx = *reinterpret_cast<const uint4*>(
                    act_q8_qs + slot_id * x_qs_stride + (k0 >> 2) + xq4 * 4);
                *reinterpret_cast<uint4*>(&sX[x_row][xq4 * 16]) = qx;
            } else {
                *reinterpret_cast<uint4*>(&sX[x_row][xq4 * 16]) = make_uint4(0u, 0u, 0u, 0u);
            }
            if ((xq4 & 1) == 0) {
                sX_sc[x_row][xq4 >> 1] = x_ok
                    ? act_q8_scales[slot_id * static_cast<size_t>(bpr)
                        + static_cast<size_t>(x_blk)]
                    : 0.0f;
            }

            // Weight load: 128 N rows x 2 32-K blocks; symmetric guard on B.
            const int blk = (k0 >> 5) + bh;
            const bool pf_b = st_prefetch_block_ok(blk * 32, d_ff, 32);
            if (pf_b && r_valid) {
                const size_t bp_off = bp_exp + static_cast<size_t>(grow * bpr + blk) * 2u;
                const uint32_t ph0 = down_hi[bp_off];
                const uint32_t ph1 = down_hi[bp_off + 1u];
                const uint32_t pl0 = down_lo[bp_off];
                const uint32_t pl1 = down_lo[bp_off + 1u];
                *reinterpret_cast<uint4*>(&sW[wr][bh * 32]) =
                    st_unpack_uprog24_half_i8(ph0, pl0);
                *reinterpret_cast<uint4*>(&sW[wr][bh * 32 + 16]) =
                    st_unpack_uprog24_half_i8(ph1, pl1);
                const uint32_t sc_raw = down_sc[sc_exp + static_cast<size_t>(rq * bpr + blk)];
                sW_sc[wr][bh] = static_cast<uint8_t>((sc_raw >> s_sh) & 0xFFu);
            } else {
                const uint4 z4 = make_uint4(0u, 0u, 0u, 0u);
                *reinterpret_cast<uint4*>(&sW[wr][bh * 32]) = z4;
                *reinterpret_cast<uint4*>(&sW[wr][bh * 32 + 16]) = z4;
                sW_sc[wr][bh] = 0u;
            }
            lds_barrier();

            const int br = wave * 16 + l16;
#pragma unroll
            for (int b_sub = 0; b_sub < 2; ++b_sub) {
                i32x8_t ig0 = {0, 0, 0, 0, 0, 0, 0, 0};
                i32x8_t ig1 = {0, 0, 0, 0, 0, 0, 0, 0};
                const int kbase = b_sub * 32;
#pragma unroll
                for (int ks = 0; ks < 2; ++ks) {
                    const int koff = kbase + ks * 16 + wmma_k_offset(hi);
                    const WmmaI8Ops::frag_t wv = WmmaI8Ops::load_frag(&sW[br][koff]);
                    const WmmaI8Ops::frag_t x0 = WmmaI8Ops::load_frag(&sX[l16][koff]);
                    const WmmaI8Ops::frag_t x1 =
                        WmmaI8Ops::load_frag(&sX[16 + l16][koff]);
                    ig0 = WmmaI8Ops::mma(x0, wv, ig0);
                    ig1 = WmmaI8Ops::mma(x1, wv, ig1);
                }
                const float sw = 0.5f * unpack_ue5m3_f32(sW_sc[br][b_sub]);
#pragma unroll
                for (int e = 0; e < 8; ++e) {
                    const int mr = wmma_d_row(e, hi);
                    acc0[e] = fmaf(
                        static_cast<float>(ig0[e]), sX_sc[mr][b_sub] * sw, acc0[e]);
                    acc1[e] = fmaf(
                        static_cast<float>(ig1[e]), sX_sc[16 + mr][b_sub] * sw, acc1[e]);
                }
            }
            lds_barrier();
        }

        const int out_col = n0 + wave * 16 + l16;
        if (out_col < h) {
#pragma unroll
            for (int e = 0; e < 8; ++e) {
                const int mr = wmma_d_row(e, hi);
                if (mr < cnt) {
                    const size_t tok = static_cast<size_t>(super_meta[tm + 2 + mr * 2]);
                    const size_t sl = tok * static_cast<size_t>(k_used)
                        + static_cast<size_t>(super_meta[tm + 3 + mr * 2]);
                    if (use_atomic_reduce) {
                        atomicAdd(out_buf + tok * static_cast<size_t>(h) + out_col,
                                  top_w[sl] * acc0[e]);
                    } else {
                        out_buf[sl * static_cast<size_t>(h) + out_col] = acc0[e];
                    }
                }
                const int mr1 = 16 + mr;
                if (mr1 < cnt) {
                    const size_t tok = static_cast<size_t>(super_meta[tm + 2 + mr1 * 2]);
                    const size_t sl = tok * static_cast<size_t>(k_used)
                        + static_cast<size_t>(super_meta[tm + 3 + mr1 * 2]);
                    if (use_atomic_reduce) {
                        atomicAdd(out_buf + tok * static_cast<size_t>(h) + out_col,
                                  top_w[sl] * acc1[e]);
                    } else {
                        out_buf[sl * static_cast<size_t>(h) + out_col] = acc1[e];
                    }
                }
            }
        }
        lds_barrier();
    }
#endif
}
