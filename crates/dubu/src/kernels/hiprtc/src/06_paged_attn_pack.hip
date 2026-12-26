    const uint32_t* __restrict__ cache,
    size_t row_base,
    int d,
    int kv_q8)
{
    if (kv_q8) {
        const int sub = d >> 5;
        const int in_sub = d & 31;
        const size_t sub_off = row_base + static_cast<size_t>(sub) * 9u;
        const uint32_t sc_w = cache[sub_off];
        const uint16_t sc_h = static_cast<uint16_t>(sc_w & 0xFFFFu);
        const float sc = static_cast<float>(*reinterpret_cast<const _Float16*>(&sc_h));
        const uint32_t qw = cache[sub_off + 1u + static_cast<size_t>(in_sub >> 2)];
        const int8_t q = static_cast<int8_t>((qw >> ((in_sub & 3) * 8)) & 0xFFu);
        return sc * static_cast<float>(q);
    } else {
        const uint32_t w = cache[row_base + static_cast<size_t>(d >> 1)];
        const uint16_t h = static_cast<uint16_t>((d & 1) ? (w >> 16) : (w & 0xFFFFu));
        return static_cast<float>(*reinterpret_cast<const _Float16*>(&h));
    }
}

template <int D>
static __device__ __forceinline__ void pack_q_wmma_f16_impl(
    const float* __restrict__ src,
    _Float16* __restrict__ dst,
    int seq, int seq_pad, int n_heads)
{
    constexpr int DT = D / 16;
    const int m_tile = static_cast<int>(blockIdx.x);
    const int h = static_cast<int>(blockIdx.y);
    const int n_tiles = seq_pad / 16;
    const int v4_total = (16 * D) / 4;
    _Float16* tile_base = dst + (static_cast<size_t>(h * n_tiles + m_tile) * DT) * 256;

    for (int i = static_cast<int>(threadIdx.x); i < v4_total; i += 256) {
        const int r = (i * 4) / D;
        const int c = (i * 4) % D;
        const int gm = m_tile * 16 + r;
        _Float16 hh[4] = {0, 0, 0, 0};
        if (gm < seq) {
            const float4 v = *reinterpret_cast<const float4*>(
                src + (static_cast<int64_t>(gm) * n_heads + h) * D + c);
            hh[0] = static_cast<_Float16>(v.x);
            hh[1] = static_cast<_Float16>(v.y);
            hh[2] = static_cast<_Float16>(v.z);
            hh[3] = static_cast<_Float16>(v.w);
        }
        const int d_tile = c / 16;
        const int dc = c % 16;
        *reinterpret_cast<uint2*>(tile_base + d_tile * 256 + r * 16 + dc) =
            *reinterpret_cast<const uint2*>(hh);
    }
}

extern "C" __global__ void __launch_bounds__(256)
pack_q_wmma_f16_d256(const float* src, _Float16* dst, int seq, int seq_pad, int n_heads)
{
    pack_q_wmma_f16_impl<256>(src, dst, seq, seq_pad, n_heads);
}

extern "C" __global__ void __launch_bounds__(256)
pack_q_wmma_f16_d512(const float* src, _Float16* dst, int seq, int seq_pad, int n_heads)
{
    pack_q_wmma_f16_impl<512>(src, dst, seq, seq_pad, n_heads);
}

template <int D>
static __device__ __forceinline__ void pack_paged_kv_wmma_f16_impl(
    const uint32_t* __restrict__ block_table,
    const uint32_t* __restrict__ k_cache,
    const uint32_t* __restrict__ v_cache,
    _Float16* __restrict__ kp_dst,
    _Float16* __restrict__ vtp_dst,
    int t_min, int max_kv, int nk_pad, int n_kv_heads, int block_size, int row_stride_u32, int kv_q8)
{
    __shared__ _Float16 sh_vt[2][16 * 17];
    constexpr int DT = D / 16;
    const int k_tile = static_cast<int>(blockIdx.x);
    const int kv_h = static_cast<int>(blockIdx.y);
    const int tid = static_cast<int>(threadIdx.x);
    const int k_loc = tid >> 4;
    const int d_loc = tid & 15;
    const int nk_tiles = nk_pad / 16;
    const int kv_pos = t_min + k_tile * 16 + k_loc;
    const bool valid = (kv_pos < max_kv);
    size_t row_base = 0;
    if (valid) {
        const int blk_idx = kv_pos / block_size;
        const int slot = kv_pos % block_size;
        const size_t phys_blk = static_cast<size_t>(block_table[blk_idx]);
        row_base = ((phys_blk * static_cast<size_t>(block_size) + static_cast<size_t>(slot))
            * static_cast<size_t>(n_kv_heads) + static_cast<size_t>(kv_h))
            * static_cast<size_t>(row_stride_u32);
    }
    const size_t base_tile = (static_cast<size_t>(kv_h * nk_tiles + k_tile) * DT) * 256;
    for (int dt = 0; dt < DT; ++dt) {
        const int buf = dt & 1;
        const int d = dt * 16 + d_loc;
        _Float16 k_val = static_cast<_Float16>(0.0f);
        _Float16 v_val = static_cast<_Float16>(0.0f);
        if (valid) {
            if (kv_q8) {
                const int sub = d >> 5;
                const int in_sub = d & 31;
                const size_t sub_off = row_base + static_cast<size_t>(sub) * 9u;
                const uint32_t w_idx = 1u + static_cast<size_t>(in_sub >> 2);
                const uint32_t byte_sh = static_cast<uint32_t>((in_sub & 3) * 8);
                // Broadcast scale & packed u32 across 4/16 lanes in the same row half.
                const uint16_t ksc_h = static_cast<uint16_t>(k_cache[sub_off] & 0xFFFFu);
                const uint16_t vsc_h = static_cast<uint16_t>(v_cache[sub_off] & 0xFFFFu);
                const float ksc = f16_bits_to_f32(ksc_h);
                const float vsc = f16_bits_to_f32(vsc_h);
                const uint32_t kqw = k_cache[sub_off + w_idx];
                const uint32_t vqw = v_cache[sub_off + w_idx];
                k_val = static_cast<_Float16>(ksc * static_cast<float>(static_cast<int8_t>((kqw >> byte_sh) & 0xFFu)));
                v_val = static_cast<_Float16>(vsc * static_cast<float>(static_cast<int8_t>((vqw >> byte_sh) & 0xFFu)));
            } else {
                const uint32_t kw = k_cache[row_base + static_cast<size_t>(d >> 1)];
                const uint32_t vw = v_cache[row_base + static_cast<size_t>(d >> 1)];
                const uint16_t kh = static_cast<uint16_t>((d & 1) ? (kw >> 16) : (kw & 0xFFFFu));
                const uint16_t vh = static_cast<uint16_t>((d & 1) ? (vw >> 16) : (vw & 0xFFFFu));
                k_val = __builtin_bit_cast(_Float16, kh);
                v_val = __builtin_bit_cast(_Float16, vh);
            }
        }
        kp_dst[base_tile + static_cast<size_t>(dt) * 256 + k_loc * 16 + d_loc] = k_val;
        sh_vt[buf][d_loc * 17 + k_loc] = v_val;
        __syncthreads();
        // Coalesced write of V^T [d_out, k_out] using double-buffered LDS (1 barrier/tile).
        vtp_dst[base_tile + static_cast<size_t>(dt) * 256 + k_loc * 16 + d_loc] = sh_vt[buf][k_loc * 17 + d_loc];
    }
}

extern "C" __global__ void __launch_bounds__(256)
pack_paged_kv_wmma_f16_d64(
    const uint32_t* block_table, const uint32_t* k_cache, const uint32_t* v_cache,
    _Float16* kp_dst, _Float16* vtp_dst,
    int t_min, int max_kv, int nk_pad, int n_kv_heads, int block_size, int row_stride_u32, int kv_q8)
{
    pack_paged_kv_wmma_f16_impl<64>(block_table, k_cache, v_cache, kp_dst, vtp_dst, t_min, max_kv, nk_pad, n_kv_heads, block_size, row_stride_u32, kv_q8);
}

extern "C" __global__ void __launch_bounds__(256)
pack_paged_kv_wmma_f16_d128(
    const uint32_t* block_table, const uint32_t* k_cache, const uint32_t* v_cache,
    _Float16* kp_dst, _Float16* vtp_dst,
    int t_min, int max_kv, int nk_pad, int n_kv_heads, int block_size, int row_stride_u32, int kv_q8)
{
    pack_paged_kv_wmma_f16_impl<128>(block_table, k_cache, v_cache, kp_dst, vtp_dst, t_min, max_kv, nk_pad, n_kv_heads, block_size, row_stride_u32, kv_q8);
}

extern "C" __global__ void __launch_bounds__(256)
pack_paged_kv_wmma_f16_d256(
    const uint32_t* block_table, const uint32_t* k_cache, const uint32_t* v_cache,
    _Float16* kp_dst, _Float16* vtp_dst,
    int t_min, int max_kv, int nk_pad, int n_kv_heads, int block_size, int row_stride_u32, int kv_q8)
{
    pack_paged_kv_wmma_f16_impl<256>(block_table, k_cache, v_cache, kp_dst, vtp_dst, t_min, max_kv, nk_pad, n_kv_heads, block_size, row_stride_u32, kv_q8);
}

extern "C" __global__ void __launch_bounds__(256)
pack_paged_kv_wmma_f16_d512(
    const uint32_t* block_table, const uint32_t* k_cache, const uint32_t* v_cache,
    _Float16* kp_dst, _Float16* vtp_dst,
    int t_min, int max_kv, int nk_pad, int n_kv_heads, int block_size, int row_stride_u32, int kv_q8)
{
    pack_paged_kv_wmma_f16_impl<512>(block_table, k_cache, v_cache, kp_dst, vtp_dst, t_min, max_kv, nk_pad, n_kv_heads, block_size, row_stride_u32, kv_q8);
}

template <int D, int DT_OUT, int TILES>
static __device__ __forceinline__ void causal_flash_attn_impl(
    const _Float16* __restrict__ Qp,
    const _Float16* __restrict__ Kp,
    const _Float16* __restrict__ Vtp,
    const float* __restrict__ sinks,
    float* __restrict__ Out,
    int m_q, int t_min, int max_kv, int nq_pad, int nk_pad,
    int n_heads, int n_kv_heads, int pos_start, int window_size, int has_sinks, float scale)
{
#if DUBU_HAS_WMMA
    using Ops = WmmaOps<_Float16>;
    using frag_t = typename Ops::frag_t;

    constexpr int DT = D / 16;
    constexpr float LOG2E = 1.4426950408889634f;

    const int warp = static_cast<int>(threadIdx.x) >> 5;
    const int lane = static_cast<int>(threadIdx.x) & 31;
    const int l16 = lane & 15;
    const int hi = lane >> 4;
    const int k_sub = wmma_k_offset(hi);
    const int q_tile = static_cast<int>(blockIdx.x) * 4 + warp;
    if (q_tile >= nq_pad / 16) return;

    const int d_out_base = static_cast<int>(blockIdx.z) * DT_OUT;
    const int row = q_tile * 16 + l16;
    const int row_abs = pos_start + row;
    const int tile_last_abs = pos_start + q_tile * 16 + 15;
    const int tile_first_abs = pos_start + q_tile * 16;
    const int tile_min_key = (window_size > 0 && tile_first_abs + 1 > window_size)
        ? (tile_first_abs + 1 - window_size)
        : 0;

    const int h = static_cast<int>(blockIdx.y);
    const int kv_h = h / (n_heads / n_kv_heads);
    const int nq_tiles = nq_pad / 16;
    const int nk_tiles = nk_pad / 16;
    const float scale_log2 = scale * LOG2E;

    f32x8_t out[DT_OUT];
    const _Float16* q_base = Qp + (static_cast<size_t>(h * nq_tiles + q_tile) * DT) * 256 + l16 * 16 + k_sub;
#pragma unroll
    for (int d = 0; d < DT_OUT; ++d) {
        out[d] = f32x8_t{0, 0, 0, 0, 0, 0, 0, 0};
    }

    float maximum = has_sinks ? (sinks[h] * LOG2E) : -1.0e30f;
    float sum = has_sinks ? 1.0f : 0.0f;
    const size_t kv_head_off = static_cast<size_t>(kv_h * nk_tiles) * DT * 256;
    const int kv_span = max_kv - t_min;
    const int base_limit = (tile_last_abs + 1 < max_kv) ? (tile_last_abs + 1 - t_min) : kv_span;

    for (int base = 0; base < base_limit; base += TILES * 16) {
        const int abs_tile_end = t_min + base + TILES * 16;
        if (window_size > 0 && abs_tile_end <= tile_min_key) {
            continue;
        }
        const size_t k_base_off = kv_head_off + (static_cast<size_t>(base / 16) * DT) * 256 + l16 * 16 + k_sub;
        f32x8_t scores[TILES];
        float peak = -1.0e30f;

#pragma unroll
        for (int t = 0; t < TILES; ++t) {
            scores[t] = f32x8_t{0, 0, 0, 0, 0, 0, 0, 0};
        }
#pragma clang loop unroll(disable)
        for (int d = 0; d < DT; ++d) {
            const frag_t qf = Ops::load_frag(q_base + d * 256);
#pragma unroll
            for (int t = 0; t < TILES; ++t) {
                const _Float16* kt_ptr = Kp + k_base_off + (static_cast<size_t>(t) * DT + d) * 256;
                const frag_t kf = Ops::load_frag(kt_ptr);
                scores[t] = Ops::mma(kf, qf, scores[t]);
            }
        }

        const bool need_mask = (t_min + base + TILES * 16 > tile_first_abs + 1)
            || (t_min + base + TILES * 16 > max_kv)
            || (window_size > 0 && t_min + base < tile_first_abs + 16 + 1 - window_size);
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

#pragma unroll
        for (int t = 0; t < TILES; ++t) {
#pragma unroll
            for (int i = 0; i < 8; ++i) {
                peak = fmaxf(peak, scores[t][i]);
            }
        }
        peak = peak * scale_log2;
        peak = fmaxf(peak, __shfl_xor(peak, 16, 32));
        const float old_max = maximum;
        const float next_max = fmaxf(old_max, peak);
        const float rescale = (old_max > -1.0e29f) ? fast_exp2(old_max - next_max) : 0.0f;
        maximum = next_max;
        const bool m_ok = (maximum > -1.0e29f);

        const _Float16* v_base = Vtp + k_base_off + static_cast<size_t>(d_out_base) * 256;
#pragma unroll
        for (int d = 0; d < DT_OUT; ++d) {
            out[d] *= rescale;
        }
        float tile_sum = 0.0f;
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
            frag_t pf;
#if DUBU_WMMA_GFX12
#pragma unroll
            for (int i = 0; i < 8; ++i) {
                pf[i] = static_cast<_Float16>(vals[i]);
            }
#else
#pragma unroll
            for (int i = 0; i < 8; ++i) {
                const float peer = __shfl_xor(vals[i], 16, 32);
                pf[2 * i] = static_cast<_Float16>(hi ? peer : vals[i]);
                pf[2 * i + 1] = static_cast<_Float16>(hi ? vals[i] : peer);
            }
#endif
#pragma unroll
            for (int d = 0; d < DT_OUT; ++d) {
                const frag_t vf = Ops::load_frag(v_base + (static_cast<size_t>(t) * DT + d) * 256);
                out[d] = Ops::mma(vf, pf, out[d]);
            }
        }
        sum = sum * rescale + tile_sum;
    }

    sum += __shfl_xor(sum, 16, 32);
    if (row < m_q) {
        const float inv = (sum > 0.0f) ? (1.0f / sum) : 0.0f;
        float* dst = Out + (static_cast<int64_t>(row) * n_heads + h) * D + d_out_base * 16;
#pragma unroll
        for (int d = 0; d < DT_OUT; ++d) {
#pragma unroll
            for (int i = 0; i < 8; ++i) {
                dst[d * 16 + wmma_d_row(i, hi)] = out[d][i] * inv;
            }
        }
    }
#endif
}

extern "C" __global__ void __launch_bounds__(128)
causal_flash_attn_wmma_d64(
    const _Float16* Qp, const _Float16* Kp, const _Float16* Vtp, const float* sinks, float* Out,
    int m_q, int t_min, int max_kv, int nq_pad, int nk_pad, int n_heads, int n_kv_heads,
    int pos_start, int window_size, int has_sinks, float scale)
{
    causal_flash_attn_impl<64, 4, 2>(Qp, Kp, Vtp, sinks, Out, m_q, t_min, max_kv, nq_pad, nk_pad, n_heads, n_kv_heads, pos_start, window_size, has_sinks, scale);
}

extern "C" __global__ void __launch_bounds__(128)
causal_flash_attn_wmma_d128(
    const _Float16* Qp, const _Float16* Kp, const _Float16* Vtp, const float* sinks, float* Out,
    int m_q, int t_min, int max_kv, int nq_pad, int nk_pad, int n_heads, int n_kv_heads,
    int pos_start, int window_size, int has_sinks, float scale)
{
    causal_flash_attn_impl<128, 8, 2>(Qp, Kp, Vtp, sinks, Out, m_q, t_min, max_kv, nq_pad, nk_pad, n_heads, n_kv_heads, pos_start, window_size, has_sinks, scale);
}

extern "C" __global__ void __launch_bounds__(128)
causal_flash_attn_wmma_d256(
    const _Float16* Qp, const _Float16* Kp, const _Float16* Vtp, const float* sinks, float* Out,
    int m_q, int t_min, int max_kv, int nq_pad, int nk_pad, int n_heads, int n_kv_heads,
    int pos_start, int window_size, int has_sinks, float scale)
{
    causal_flash_attn_impl<256, 16, 1>(Qp, Kp, Vtp, sinks, Out, m_q, t_min, max_kv, nq_pad, nk_pad, n_heads, n_kv_heads, pos_start, window_size, has_sinks, scale);
}

extern "C" __global__ void __launch_bounds__(128)
causal_flash_attn_wmma_d512(
    const _Float16* Qp, const _Float16* Kp, const _Float16* Vtp, const float* sinks, float* Out,
    int m_q, int t_min, int max_kv, int nq_pad, int nk_pad, int n_heads, int n_kv_heads,
    int pos_start, int window_size, int has_sinks, float scale)
{
    causal_flash_attn_impl<512, 16, 1>(Qp, Kp, Vtp, sinks, Out, m_q, t_min, max_kv, nq_pad, nk_pad, n_heads, n_kv_heads, pos_start, window_size, has_sinks, scale);
}

