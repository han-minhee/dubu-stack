#if __has_builtin(__builtin_amdgcn_exp2f)
    return __builtin_amdgcn_exp2f(x);
#else
    return exp2f(x);
#endif
}

// Bidirectional Zero-LDS Wave32 WMMA FlashAttention-2
// Pre-packs Q/K as [head, tile, D/16, 16(row), 16(d)] and V as [kv_head, k_tile, D/16, 16(d), 16(k)].
// Computes S^T = K @ Q^T and O^T = V^T @ P^T entirely in registers (0 B LDS, 0 barriers).
template <int D>
static __device__ __forceinline__ void pack_qk_wmma_f16_impl(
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
pack_qk_wmma_f16_d64(const float* src, _Float16* dst, int seq, int seq_pad, int n_heads)
{
    pack_qk_wmma_f16_impl<64>(src, dst, seq, seq_pad, n_heads);
}

extern "C" __global__ void __launch_bounds__(256)
pack_qk_wmma_f16_d128(const float* src, _Float16* dst, int seq, int seq_pad, int n_heads)
{
    pack_qk_wmma_f16_impl<128>(src, dst, seq, seq_pad, n_heads);
}

template <int D>
static __device__ __forceinline__ void pack_vt_wmma_f16_impl(
    const float* __restrict__ src,
    _Float16* __restrict__ dst,
    int m_kv, int kv_pad, int n_kv_heads)
{
    constexpr int DT = D / 16;
    const int k_tile = static_cast<int>(blockIdx.x) / (D / 32);
    const int d_blk = static_cast<int>(blockIdx.x) % (D / 32);
    const int kv_h = static_cast<int>(blockIdx.y);
    const int c = d_blk * 32 + (static_cast<int>(threadIdx.x) & 31);
    const int y = static_cast<int>(threadIdx.x) >> 5;
    const int n_tiles = kv_pad / 16;
    const int d_tile = c / 16;
    const int dc = c % 16;

    _Float16 hh[8];
#pragma unroll
    for (int i = 0; i < 8; ++i) {
        const int tk = k_tile * 16 + y * 8 + i;
        const float val = (tk < m_kv)
            ? src[(static_cast<int64_t>(tk) * n_kv_heads + kv_h) * D + c]
            : 0.0f;
        hh[i] = static_cast<_Float16>(val);
    }
    _Float16* out_ptr = dst + (static_cast<size_t>(kv_h * n_tiles + k_tile) * DT + d_tile) * 256
        + dc * 16 + y * 8;
    *reinterpret_cast<uint4*>(out_ptr) = *reinterpret_cast<const uint4*>(hh);
}

extern "C" __global__ void __launch_bounds__(64)
pack_vt_wmma_f16_d64(const float* src, _Float16* dst, int m_kv, int kv_pad, int n_kv_heads)
{
    pack_vt_wmma_f16_impl<64>(src, dst, m_kv, kv_pad, n_kv_heads);
}

extern "C" __global__ void __launch_bounds__(64)
pack_vt_wmma_f16_d128(const float* src, _Float16* dst, int m_kv, int kv_pad, int n_kv_heads)
{
    pack_vt_wmma_f16_impl<128>(src, dst, m_kv, kv_pad, n_kv_heads);
}

template <int D>
static __device__ __forceinline__ void bidir_flash_attn_impl(
    const _Float16* __restrict__ Qp,
    const _Float16* __restrict__ Kp,
    const _Float16* __restrict__ Vtp,
    float* __restrict__ Out,
    int m_q, int m_kv, int nq_pad, int nk_pad, int n_heads, int n_kv_heads, float scale)
{
#if DUBU_HAS_WMMA
    using Ops = WmmaOps<_Float16>;
    using frag_t = typename Ops::frag_t;

    constexpr int DT = D / 16;
    constexpr int TILES = (D == 128) ? 2 : 4;
    constexpr float LOG2E = 1.4426950408889634f;

    const int warp = static_cast<int>(threadIdx.x) >> 5;
    const int lane = static_cast<int>(threadIdx.x) & 31;
    const int l16 = lane & 15;
    const int hi = lane >> 4;
    const int k_sub = wmma_k_offset(hi);
    const int q_tile = static_cast<int>(blockIdx.x) * 4 + warp;
    if (q_tile >= nq_pad / 16) return;

    const int row = q_tile * 16 + l16;
    const int h = static_cast<int>(blockIdx.y);
    const int kv_h = h / (n_heads / n_kv_heads);
    const int nq_tiles = nq_pad / 16;
    const int nk_tiles = nk_pad / 16;
    const float scale_log2 = scale * LOG2E;

    f32x8_t out[DT];
    const _Float16* q_base = Qp + (static_cast<size_t>(h * nq_tiles + q_tile) * DT) * 256 + l16 * 16 + k_sub;
#pragma unroll
    for (int d = 0; d < DT; ++d) {
        out[d] = f32x8_t{0, 0, 0, 0, 0, 0, 0, 0};
    }

    float maximum = -1.0e30f;
    float sum = 0.0f;
    const size_t kv_head_off = static_cast<size_t>(kv_h * nk_tiles) * DT * 256;

    for (int base = 0; base < m_kv; base += TILES * 16) {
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

        if (base + TILES * 16 > m_kv) {
#pragma unroll
            for (int t = 0; t < TILES; ++t) {
#pragma unroll
                for (int i = 0; i < 8; ++i) {
                    if (base + t * 16 + wmma_d_row(i, hi) >= m_kv) {
                        scores[t][i] = -1.0e30f;
                    }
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

        const _Float16* v_base = Vtp + k_base_off;
#pragma unroll
        for (int d = 0; d < DT; ++d) {
            out[d] *= rescale;
        }
        float tile_sum = 0.0f;
#pragma unroll
        for (int t = 0; t < TILES; ++t) {
            float vals[8];
#pragma unroll
            for (int i = 0; i < 8; ++i) {
                const int key_idx = base + t * 16 + wmma_d_row(i, hi);
                const float p = (m_ok && key_idx < m_kv)
                    ? fast_exp2(fmaf(scores[t][i], scale_log2, -maximum))
                    : 0.0f;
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
            for (int d = 0; d < DT; ++d) {
                const frag_t vf = Ops::load_frag(v_base + (static_cast<size_t>(t) * DT + d) * 256);
                out[d] = Ops::mma(vf, pf, out[d]);
            }
        }
        sum = sum * rescale + tile_sum;
    }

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
#endif
}

extern "C" __global__ void __launch_bounds__(128)
bidirectional_flash_attn_wmma_d64(
    const _Float16* Qp, const _Float16* Kp, const _Float16* Vtp, float* Out,
    int m_q, int m_kv, int nq_pad, int nk_pad, int n_heads, int n_kv_heads, float scale)
{
    bidir_flash_attn_impl<64>(Qp, Kp, Vtp, Out, m_q, m_kv, nq_pad, nk_pad, n_heads, n_kv_heads, scale);
}

extern "C" __global__ void __launch_bounds__(128)
bidirectional_flash_attn_wmma_d128(
    const _Float16* Qp, const _Float16* Kp, const _Float16* Vtp, float* Out,
    int m_q, int m_kv, int nq_pad, int nk_pad, int n_heads, int n_kv_heads, float scale)
{
    bidir_flash_attn_impl<128>(Qp, Kp, Vtp, Out, m_q, m_kv, nq_pad, nk_pad, n_heads, n_kv_heads, scale);
}

__device__ __forceinline__ unsigned int f32_to_bf16_rne(float x) {
