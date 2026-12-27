// =========================================================================
// Wave 2D-2: Paged-KV LDS FlashAttention-2 (D = 64, 128, 256, 512)
// Eliminates pack_paged_kv kernel & 2x kv_bytes scratch; D=512 computes Q@K^T once.
// =========================================================================

#if DUBU_HAS_WMMA
static __device__ __forceinline__ WmmaOps<_Float16>::frag_t load_frag_sw32(
    const _Float16* row_ptr, int t, int row, int hi)
{
#if DUBU_WMMA_GFX12
    const int chunk8 = (2 * t + hi) ^ (row & 3);
    const uint4 v = *reinterpret_cast<const uint4*>(row_ptr + chunk8 * 8);
    const uint32_t w[4] = {v.x, v.y, v.z, v.w};
    return __builtin_bit_cast(f16x8_t, w);
#else
    (void)hi;
    const int c0 = (2 * t) ^ (row & 3);
    const int c1 = (2 * t + 1) ^ (row & 3);
    const uint4 a = *reinterpret_cast<const uint4*>(row_ptr + c0 * 8);
    const uint4 b = *reinterpret_cast<const uint4*>(row_ptr + c1 * 8);
    const uint32_t w[8] = {a.x, a.y, a.z, a.w, b.x, b.y, b.z, b.w};
    return __builtin_bit_cast(f16x16_t, w);
#endif
}
#endif

template <int D, bool USE_VT>
static __device__ __forceinline__ void load_paged_kv_to_lds_sw(
    const uint32_t* __restrict__ cache,
    const uint64_t* __restrict__ sh_row_base,
    _Float16* __restrict__ dst_k,
    _Float16* __restrict__ dst_vt,
    int n_threads,
    int kv_q8)
{
    const int tid = static_cast<int>(threadIdx.x);
    if (kv_q8) {
        // 8 threads per 32-element Q8_0 block (each thread loads 1 u32 = 4 int8s).
        constexpr int BLKS_PER_ROW = D / 32;
        constexpr int TOTAL_UNITS = 32 * BLKS_PER_ROW * 8;
        for (int u = tid; u < TOTAL_UNITS; u += n_threads) {
            const int in_blk = u & 7;
            const int blk_glob = u >> 3;
            const int r = blk_glob / BLKS_PER_ROW;
            const int blk = blk_glob % BLKS_PER_ROW;
            const uint64_t row_base = sh_row_base[r];
            _Float16 h0 = static_cast<_Float16>(0.0f);
            _Float16 h1 = static_cast<_Float16>(0.0f);
            _Float16 h2 = static_cast<_Float16>(0.0f);
            _Float16 h3 = static_cast<_Float16>(0.0f);
            if (row_base != ~uint64_t{0}) {
                const size_t sub_off = static_cast<size_t>(row_base) + static_cast<size_t>(blk) * 9u;
                const uint16_t sc_h = static_cast<uint16_t>(cache[sub_off] & 0xFFFFu);
                const float sc = f16_bits_to_f32(sc_h);
                const uint32_t qw = cache[sub_off + 1u + static_cast<size_t>(in_blk)];
                h0 = static_cast<_Float16>(sc * static_cast<float>(static_cast<int8_t>(qw & 0xFFu)));
                h1 = static_cast<_Float16>(sc * static_cast<float>(static_cast<int8_t>((qw >> 8) & 0xFFu)));
                h2 = static_cast<_Float16>(sc * static_cast<float>(static_cast<int8_t>((qw >> 16) & 0xFFu)));
                h3 = static_cast<_Float16>(sc * static_cast<float>(static_cast<int8_t>((qw >> 24) & 0xFFu)));
            }
            const int d0 = blk * 32 + in_blk * 4;
            if (!USE_VT) {
                const int dt = d0 >> 4;
                const int in16 = d0 & 15;
                const int col_sw = ((dt ^ (r & 3)) << 4) + in16;
                _Float16 h[4] = {h0, h1, h2, h3};
                *reinterpret_cast<uint2*>(dst_k + r * D + col_sw) = *reinterpret_cast<const uint2*>(h);
            } else {
                dst_vt[d0 * 32 + (r ^ ((d0 & 3) << 3))] = h0;
                dst_vt[(d0 + 1) * 32 + (r ^ (((d0 + 1) & 3) << 3))] = h1;
                dst_vt[(d0 + 2) * 32 + (r ^ (((d0 + 2) & 3) << 3))] = h2;
                dst_vt[(d0 + 3) * 32 + (r ^ (((d0 + 3) & 3) << 3))] = h3;
            }
        }
    } else {
        // FP16 KV: 8 halfs = 4 u32 = uint4 per unit.
        constexpr int U4_PER_ROW = D / 8;
        constexpr int TOTAL_U4 = 32 * U4_PER_ROW;
        for (int u = tid; u < TOTAL_U4; u += n_threads) {
            const int r = u / U4_PER_ROW;
            const int u4_idx = u % U4_PER_ROW;
            const uint64_t row_base = sh_row_base[r];
            uint4 v = make_uint4(0, 0, 0, 0);
            if (row_base != ~uint64_t{0}) {
                const uint32_t* p = cache + static_cast<size_t>(row_base) + static_cast<size_t>(u4_idx) * 4u;
                v = *reinterpret_cast<const uint4*>(p);
            }
            if (!USE_VT) {
                const int dt = u4_idx >> 1;
                const int half_in_dt = u4_idx & 1;
                const int col_sw = ((dt ^ (r & 3)) << 4) + (half_in_dt << 3);
                *reinterpret_cast<uint4*>(dst_k + r * D + col_sw) = v;
            } else {
                const _Float16* hv = reinterpret_cast<const _Float16*>(&v);
                const int d0 = u4_idx * 8;
                #pragma unroll
                for (int i = 0; i < 8; ++i) {
                    const int d = d0 + i;
                    dst_vt[d * 32 + (r ^ ((d & 3) << 3))] = hv[i];
                }
            }
        }
    }
}

template <int D, bool SPLIT_KV_LDS>
struct PagedKvLds {
    _Float16 k[32][D];
    _Float16 vt[D][32];
    __device__ __forceinline__ _Float16* k_ptr() { return &k[0][0]; }
    __device__ __forceinline__ _Float16* vt_ptr() { return &vt[0][0]; }
};

template <int D>
struct PagedKvLds<D, false> {
    union {
        _Float16 k[32][D];
        _Float16 vt[D][32];
    } u;
    __device__ __forceinline__ _Float16* k_ptr() { return &u.k[0][0]; }
    __device__ __forceinline__ _Float16* vt_ptr() { return &u.vt[0][0]; }
};

template <int D, bool SPLIT_KV_LDS>
static __device__ __forceinline__ void causal_flash_attn_paged_impl(
    const _Float16* __restrict__ Qp,
    const uint32_t* __restrict__ block_table,
    const uint32_t* __restrict__ k_cache,
    const uint32_t* __restrict__ v_cache,
    const float* __restrict__ sinks,
    float* __restrict__ Out,
    int m_q, int t_min, int max_kv, int nq_pad,
    int n_heads, int n_kv_heads, int block_size, int row_stride_u32,
    int pos_start, int window_size, int has_sinks, int kv_q8, float scale)
{
#if DUBU_HAS_WMMA
    using Ops = WmmaOps<_Float16>;
    using frag_t = typename Ops::frag_t;

    constexpr int DT = D / 16;
    constexpr int TILES = 2; // BC = 32
    constexpr float LOG2E = 1.4426950408889634f;

    __shared__ PagedKvLds<D, SPLIT_KV_LDS> sh_kv __attribute__((aligned(16)));
    __shared__ uint64_t sh_row_base[32];

    const int tid = static_cast<int>(threadIdx.x);
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int l16 = lane & 15;
    const int hi = lane >> 4;
    const int k_sub = wmma_k_offset(hi);
    const int q_tile = static_cast<int>(blockIdx.x) * 4 + warp;
    const int nq_tiles = nq_pad / 16;
    const bool warp_active = (q_tile < nq_tiles);

    const int row = q_tile * 16 + l16;
    const int row_abs = pos_start + row;
    const int tile_first_abs = pos_start + q_tile * 16;
    const int tile_last_abs = tile_first_abs + 15;
    const int tile_min_key = (window_size > 0 && tile_first_abs + 1 > window_size)
        ? (tile_first_abs + 1 - window_size)
        : 0;

    // Workgroup-uniform loop bounds so every warp hits every lds_barrier().
    const int wg_first_q = static_cast<int>(blockIdx.x) * 64;
    const int wg_last_q = min(wg_first_q + 63, m_q - 1);
    const int wg_last_abs = pos_start + wg_last_q;
    const int wg_first_abs = pos_start + wg_first_q;
    const int wg_base_limit = min(wg_last_abs + 1, max_kv) - t_min;
    const int wg_min_key = (window_size > 0 && wg_first_abs + 1 > window_size)
        ? (wg_first_abs + 1 - window_size)
        : 0;

    const int h = static_cast<int>(blockIdx.y);
    const int kv_h = h / (n_heads / n_kv_heads);
    const float scale_log2 = scale * LOG2E;

    f32x8_t out[DT];
    #pragma unroll
    for (int d = 0; d < DT; ++d) {
        out[d] = f32x8_t{0, 0, 0, 0, 0, 0, 0, 0};
    }
    const _Float16* q_base = warp_active
        ? (Qp + (static_cast<size_t>(h * nq_tiles + q_tile) * DT) * 256u + l16 * 16 + k_sub)
        : Qp;

    float maximum = has_sinks ? (sinks[h] * LOG2E) : -1.0e30f;
    float sum = has_sinks ? 1.0f : 0.0f;

    _Float16* sh_k_ptr = sh_kv.k_ptr();
    _Float16* sh_vt_ptr = sh_kv.vt_ptr();

    for (int base = 0; base < wg_base_limit; base += 32) {
        if (window_size > 0 && (t_min + base + 32) <= wg_min_key) {
            continue;
        }
        if (tid < 32) {
            const int kv_pos = t_min + base + tid;
            if (kv_pos < max_kv) {
                const int blk_idx = kv_pos / block_size;
                const int slot = kv_pos % block_size;
                const uint64_t phys_blk = static_cast<uint64_t>(block_table[blk_idx]);
                sh_row_base[tid] = ((phys_blk * static_cast<uint64_t>(block_size) + static_cast<uint64_t>(slot))
                    * static_cast<uint64_t>(n_kv_heads) + static_cast<uint64_t>(kv_h))
                    * static_cast<uint64_t>(row_stride_u32);
            } else {
                sh_row_base[tid] = ~uint64_t{0};
            }
        }
        lds_barrier();

        load_paged_kv_to_lds_sw<D, false>(k_cache, sh_row_base, sh_k_ptr, nullptr, 128, kv_q8);
        if (SPLIT_KV_LDS) {
            load_paged_kv_to_lds_sw<D, true>(v_cache, sh_row_base, nullptr, sh_vt_ptr, 128, kv_q8);
        }
        lds_barrier();

        const bool warp_work = warp_active
            && (t_min + base < tile_last_abs + 1)
            && (window_size == 0 || (t_min + base + 32) > tile_min_key);

        float rescale = 1.0f;
        frag_t pf[TILES];
        float tile_sum = 0.0f;

        if (warp_work) {
            f32x8_t scores[TILES];
            #pragma unroll
            for (int t = 0; t < TILES; ++t) {
                scores[t] = f32x8_t{0, 0, 0, 0, 0, 0, 0, 0};
            }
            #pragma clang loop unroll(disable)
            for (int dt = 0; dt < DT; ++dt) {
                const frag_t qf = Ops::load_frag(q_base + dt * 256);
                #pragma unroll
                for (int t = 0; t < TILES; ++t) {
                    const int k_row = t * 16 + l16;
                    const frag_t kf = Ops::load_frag(sh_k_ptr + k_row * D + ((dt ^ (k_row & 3)) << 4) + k_sub);
                    scores[t] = Ops::mma(kf, qf, scores[t]);
                }
            }

            const bool need_mask = (t_min + base + 32 > tile_first_abs + 1)
                || (t_min + base + 32 > max_kv)
                || (window_size > 0 && t_min + base < tile_first_abs + 17 - window_size);
            if (need_mask) {
                #pragma unroll
                for (int t = 0; t < TILES; ++t) {
                    #pragma unroll
                    for (int i = 0; i < 8; ++i) {
                        const int key_abs = t_min + base + t * 16 + wmma_d_row(i, hi);
                        const bool ok = (key_abs < max_kv)
                            && (key_abs <= row_abs)
                            && (window_size == 0 || (key_abs + window_size > row_abs));
                        if (!ok) scores[t][i] = -1.0e30f;
                    }
                }
            }

            float peak = -1.0e30f;
            #pragma unroll
            for (int t = 0; t < TILES; ++t) {
                #pragma unroll
                for (int i = 0; i < 8; ++i) {
                    peak = fmaxf(peak, scores[t][i]);
                }
            }
            peak *= scale_log2;
            peak = fmaxf(peak, __shfl_xor(peak, 16, 32));
            const float old_max = maximum;
            const float next_max = fmaxf(old_max, peak);
            rescale = (old_max > -1.0e29f) ? fast_exp2(old_max - next_max) : 0.0f;
            maximum = next_max;
            const bool m_ok = (maximum > -1.0e29f);

            #pragma unroll
            for (int t = 0; t < TILES; ++t) {
                float vals[8];
                #pragma unroll
                for (int i = 0; i < 8; ++i) {
                    const int key_abs = t_min + base + t * 16 + wmma_d_row(i, hi);
                    const bool ok = m_ok
                        && (key_abs < max_kv)
                        && (key_abs <= row_abs)
                        && (window_size == 0 || (key_abs + window_size > row_abs));
                    const float p = ok ? fast_exp2(fmaf(scores[t][i], scale_log2, -maximum)) : 0.0f;
                    tile_sum += p;
                    vals[i] = p;
                }
#if DUBU_WMMA_GFX12
                #pragma unroll
                for (int i = 0; i < 8; ++i) {
                    pf[t][i] = static_cast<_Float16>(vals[i]);
                }
#else
                #pragma unroll
                for (int i = 0; i < 8; ++i) {
                    const float peer = __shfl_xor(vals[i], 16, 32);
                    pf[t][2 * i] = static_cast<_Float16>(hi ? peer : vals[i]);
                    pf[t][2 * i + 1] = static_cast<_Float16>(hi ? vals[i] : peer);
                }
#endif
            }
        }

        if (!SPLIT_KV_LDS) {
            lds_barrier();
            load_paged_kv_to_lds_sw<D, true>(v_cache, sh_row_base, nullptr, sh_vt_ptr, 128, kv_q8);
            lds_barrier();
        }

        if (warp_work) {
            #pragma unroll
            for (int d = 0; d < DT; ++d) {
                out[d] *= rescale;
            }
            #pragma unroll
            for (int t = 0; t < TILES; ++t) {
                #pragma unroll
                for (int d = 0; d < DT; ++d) {
                    const int d_row = d * 16 + l16;
                    const frag_t vf = load_frag_sw32(sh_vt_ptr + d_row * 32, t, d_row, hi);
                    out[d] = Ops::mma(vf, pf[t], out[d]);
                }
            }
            sum = sum * rescale + tile_sum;
        }
        lds_barrier();
    }

    if (warp_active) {
        sum += __shfl_xor(sum, 16, 32);
        if (row < m_q) {
            const float inv = (sum > 0.0f) ? (1.0f / sum) : 0.0f;
            float* dst = Out + (static_cast<int64_t>(row) * n_heads + h) * D;
            #pragma unroll
            for (int d = 0; d < DT; ++d) {
                #pragma unroll
                for (int i = 0; i < 8; ++i) {
                    dst[d * 16 + wmma_d_row(i, hi)] = out[d][i] * inv;
                }
            }
        }
    }
#endif
}

// D=512 split-D paged-KV FlashAttention: 8 warps = 4 Q-tiles x 2 D-halves, grid.z=1.
// Computes Q@K^T ONCE per KV tile (half the work vs old grid.z=2 kernel).
extern "C" __global__ void __launch_bounds__(256)
causal_flash_attn_paged_wmma_d512(
    const _Float16* __restrict__ Qp,
    const uint32_t* __restrict__ block_table,
    const uint32_t* __restrict__ k_cache,
    const uint32_t* __restrict__ v_cache,
    const float* __restrict__ sinks,
    float* __restrict__ Out,
    int m_q, int t_min, int max_kv, int nq_pad,
    int n_heads, int n_kv_heads, int block_size, int row_stride_u32,
    int pos_start, int window_size, int has_sinks, int kv_q8, float scale)
{
#if DUBU_HAS_WMMA
    using Ops = WmmaOps<_Float16>;
    using frag_t = typename Ops::frag_t;

    constexpr int D = 512;
    constexpr int DT = 32;
    constexpr int DT_HALF = 16;
    constexpr int TILES = 2; // BC = 32
    constexpr float LOG2E = 1.4426950408889634f;

    __shared__ union {
        _Float16 k[32][512];
        _Float16 vt[512][32];
        float sc[2][4][2][256]; // [d_half][q_slot][tile][i*32+lane] = 16 KiB
    } sh_buf __attribute__((aligned(16)));
    __shared__ uint64_t sh_row_base[32];

    const int tid = static_cast<int>(threadIdx.x);
    const int warp = tid >> 5;
    const int q_slot = warp & 3;
    const int d_half = warp >> 2;
    const int d_tile_base = d_half * DT_HALF;
    const int lane = tid & 31;
    const int l16 = lane & 15;
    const int hi = lane >> 4;
    const int k_sub = wmma_k_offset(hi);
    const int q_tile = static_cast<int>(blockIdx.x) * 4 + q_slot;
    const int nq_tiles = nq_pad / 16;
    const bool warp_active = (q_tile < nq_tiles);

    const int row = q_tile * 16 + l16;
    const int row_abs = pos_start + row;
    const int tile_first_abs = pos_start + q_tile * 16;
    const int tile_last_abs = tile_first_abs + 15;
    const int tile_min_key = (window_size > 0 && tile_first_abs + 1 > window_size)
        ? (tile_first_abs + 1 - window_size)
        : 0;

    const int wg_first_q = static_cast<int>(blockIdx.x) * 64;
    const int wg_last_q = min(wg_first_q + 63, m_q - 1);
    const int wg_last_abs = pos_start + wg_last_q;
    const int wg_first_abs = pos_start + wg_first_q;
    const int wg_base_limit = min(wg_last_abs + 1, max_kv) - t_min;
    const int wg_min_key = (window_size > 0 && wg_first_abs + 1 > window_size)
        ? (wg_first_abs + 1 - window_size)
        : 0;

    const int h = static_cast<int>(blockIdx.y);
    const int kv_h = h / (n_heads / n_kv_heads);
    const float scale_log2 = scale * LOG2E;

    f32x8_t out[DT_HALF];
    #pragma unroll
    for (int d = 0; d < DT_HALF; ++d) {
        out[d] = f32x8_t{0, 0, 0, 0, 0, 0, 0, 0};
    }
    const _Float16* q_base = warp_active
        ? (Qp + (static_cast<size_t>(h * nq_tiles + q_tile) * DT + d_tile_base) * 256u + l16 * 16 + k_sub)
        : Qp;

    float maximum = has_sinks ? (sinks[h] * LOG2E) : -1.0e30f;
    float sum = has_sinks ? 1.0f : 0.0f;

    for (int base = 0; base < wg_base_limit; base += 32) {
        if (window_size > 0 && (t_min + base + 32) <= wg_min_key) {
            continue;
        }
        if (tid < 32) {
            const int kv_pos = t_min + base + tid;
            if (kv_pos < max_kv) {
                const int blk_idx = kv_pos / block_size;
                const int slot = kv_pos % block_size;
                const uint64_t phys_blk = static_cast<uint64_t>(block_table[blk_idx]);
                sh_row_base[tid] = ((phys_blk * static_cast<uint64_t>(block_size) + static_cast<uint64_t>(slot))
                    * static_cast<uint64_t>(n_kv_heads) + static_cast<uint64_t>(kv_h))
                    * static_cast<uint64_t>(row_stride_u32);
            } else {
                sh_row_base[tid] = ~uint64_t{0};
            }
        }
        lds_barrier();

        // Step 1: Load K[32][512] cooperatively across all 8 warps.
        load_paged_kv_to_lds_sw<D, false>(k_cache, sh_row_base, &sh_buf.k[0][0], nullptr, 256, kv_q8);
        lds_barrier();

        const bool warp_work = warp_active
            && (t_min + base < tile_last_abs + 1)
            && (window_size == 0 || (t_min + base + 32) > tile_min_key);

        // Step 2: Each D-half computes its half of Q@K^T.
        f32x8_t scores[TILES];
        #pragma unroll
        for (int t = 0; t < TILES; ++t) {
            scores[t] = f32x8_t{0, 0, 0, 0, 0, 0, 0, 0};
        }
        if (warp_work) {
            #pragma clang loop unroll(disable)
            for (int dt = 0; dt < DT_HALF; ++dt) {
                const int d_abs = d_tile_base + dt;
                const frag_t qf = Ops::load_frag(q_base + dt * 256);
                #pragma unroll
                for (int t = 0; t < TILES; ++t) {
                    const int k_row = t * 16 + l16;
                    const frag_t kf = Ops::load_frag(&sh_buf.k[k_row][((d_abs ^ (k_row & 3)) << 4) + k_sub]);
                    scores[t] = Ops::mma(kf, qf, scores[t]);
                }
            }
        }
        lds_barrier();

        // Step 3: Combine both D-halves via sh_buf.sc (reuses sh_buf after K is done).
        if (warp_work) {
            #pragma unroll
            for (int t = 0; t < TILES; ++t) {
                #pragma unroll
                for (int i = 0; i < 8; ++i) {
                    sh_buf.sc[d_half][q_slot][t][i * 32 + lane] = scores[t][i];
                }
            }
        }
        lds_barrier();

        float rescale = 1.0f;
        frag_t pf[TILES];
        float tile_sum = 0.0f;
        if (warp_work) {
            #pragma unroll
            for (int t = 0; t < TILES; ++t) {
                #pragma unroll
                for (int i = 0; i < 8; ++i) {
                    scores[t][i] = sh_buf.sc[0][q_slot][t][i * 32 + lane]
                        + sh_buf.sc[1][q_slot][t][i * 32 + lane];
                }
            }
            const bool need_mask = (t_min + base + 32 > tile_first_abs + 1)
                || (t_min + base + 32 > max_kv)
                || (window_size > 0 && t_min + base < tile_first_abs + 17 - window_size);
            if (need_mask) {
                #pragma unroll
                for (int t = 0; t < TILES; ++t) {
                    #pragma unroll
                    for (int i = 0; i < 8; ++i) {
                        const int key_abs = t_min + base + t * 16 + wmma_d_row(i, hi);
                        const bool ok = (key_abs < max_kv)
                            && (key_abs <= row_abs)
                            && (window_size == 0 || (key_abs + window_size > row_abs));
                        if (!ok) scores[t][i] = -1.0e30f;
                    }
                }
            }
            float peak = -1.0e30f;
            #pragma unroll
            for (int t = 0; t < TILES; ++t) {
                #pragma unroll
                for (int i = 0; i < 8; ++i) {
                    peak = fmaxf(peak, scores[t][i]);
                }
            }
            peak *= scale_log2;
            peak = fmaxf(peak, __shfl_xor(peak, 16, 32));
            const float old_max = maximum;
            const float next_max = fmaxf(old_max, peak);
            rescale = (old_max > -1.0e29f) ? fast_exp2(old_max - next_max) : 0.0f;
            maximum = next_max;
            const bool m_ok = (maximum > -1.0e29f);
            #pragma unroll
            for (int t = 0; t < TILES; ++t) {
                float vals[8];
                #pragma unroll
                for (int i = 0; i < 8; ++i) {
                    const int key_abs = t_min + base + t * 16 + wmma_d_row(i, hi);
                    const bool ok = m_ok
                        && (key_abs < max_kv)
                        && (key_abs <= row_abs)
                        && (window_size == 0 || (key_abs + window_size > row_abs));
                    const float p = ok ? fast_exp2(fmaf(scores[t][i], scale_log2, -maximum)) : 0.0f;
                    tile_sum += p;
                    vals[i] = p;
                }
#if DUBU_WMMA_GFX12
                #pragma unroll
                for (int i = 0; i < 8; ++i) {
                    pf[t][i] = static_cast<_Float16>(vals[i]);
                }
#else
                #pragma unroll
                for (int i = 0; i < 8; ++i) {
                    const float peer = __shfl_xor(vals[i], 16, 32);
                    pf[t][2 * i] = static_cast<_Float16>(hi ? peer : vals[i]);
                    pf[t][2 * i + 1] = static_cast<_Float16>(hi ? vals[i] : peer);
                }
#endif
            }
        }
        lds_barrier();

        // Step 4: Load V^T[512][32] cooperatively and accumulate own D-half.
        load_paged_kv_to_lds_sw<D, true>(v_cache, sh_row_base, nullptr, &sh_buf.vt[0][0], 256, kv_q8);
        lds_barrier();

        if (warp_work) {
            #pragma unroll
            for (int d = 0; d < DT_HALF; ++d) {
                out[d] *= rescale;
            }
            #pragma unroll
            for (int t = 0; t < TILES; ++t) {
                #pragma unroll
                for (int d = 0; d < DT_HALF; ++d) {
                    const int d_row = (d_tile_base + d) * 16 + l16;
                    const frag_t vf = load_frag_sw32(&sh_buf.vt[d_row][0], t, d_row, hi);
                    out[d] = Ops::mma(vf, pf[t], out[d]);
                }
            }
            sum = sum * rescale + tile_sum;
        }
        lds_barrier();
    }

    if (warp_active) {
        sum += __shfl_xor(sum, 16, 32);
        if (row < m_q) {
            const float inv = (sum > 0.0f) ? (1.0f / sum) : 0.0f;
            float* dst = Out + (static_cast<int64_t>(row) * n_heads + h) * D + d_tile_base * 16;
            #pragma unroll
            for (int d = 0; d < DT_HALF; ++d) {
                #pragma unroll
                for (int i = 0; i < 8; ++i) {
                    dst[d * 16 + wmma_d_row(i, hi)] = out[d][i] * inv;
                }
            }
        }
    }
#endif
}

extern "C" __global__ void __launch_bounds__(128)
causal_flash_attn_paged_wmma_d64(
    const _Float16* Qp, const uint32_t* block_table, const uint32_t* k_cache, const uint32_t* v_cache,
    const float* sinks, float* Out,
    int m_q, int t_min, int max_kv, int nq_pad, int n_heads, int n_kv_heads,
    int block_size, int row_stride_u32, int pos_start, int window_size, int has_sinks, int kv_q8, float scale)
{
    causal_flash_attn_paged_impl<64, true>(Qp, block_table, k_cache, v_cache, sinks, Out, m_q, t_min, max_kv, nq_pad, n_heads, n_kv_heads, block_size, row_stride_u32, pos_start, window_size, has_sinks, kv_q8, scale);
}

extern "C" __global__ void __launch_bounds__(128)
causal_flash_attn_paged_wmma_d128(
    const _Float16* Qp, const uint32_t* block_table, const uint32_t* k_cache, const uint32_t* v_cache,
    const float* sinks, float* Out,
    int m_q, int t_min, int max_kv, int nq_pad, int n_heads, int n_kv_heads,
    int block_size, int row_stride_u32, int pos_start, int window_size, int has_sinks, int kv_q8, float scale)
{
    causal_flash_attn_paged_impl<128, true>(Qp, block_table, k_cache, v_cache, sinks, Out, m_q, t_min, max_kv, nq_pad, n_heads, n_kv_heads, block_size, row_stride_u32, pos_start, window_size, has_sinks, kv_q8, scale);
}

extern "C" __global__ void __launch_bounds__(128)
causal_flash_attn_paged_wmma_d256(
    const _Float16* Qp, const uint32_t* block_table, const uint32_t* k_cache, const uint32_t* v_cache,
    const float* sinks, float* Out,
    int m_q, int t_min, int max_kv, int nq_pad, int n_heads, int n_kv_heads,
    int block_size, int row_stride_u32, int pos_start, int window_size, int has_sinks, int kv_q8, float scale)
{
    causal_flash_attn_paged_impl<256, false>(Qp, block_table, k_cache, v_cache, sinks, Out, m_q, t_min, max_kv, nq_pad, n_heads, n_kv_heads, block_size, row_stride_u32, pos_start, window_size, has_sinks, kv_q8, scale);
}

