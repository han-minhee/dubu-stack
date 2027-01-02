// Sol-Attn2 Bidirectional Wave32 WMMA FlashAttention (NVlabs/Sana, arXiv:2612.45446v1).
//
// Two-stage zero-proxy-map pipeline:
// 1. `sol_attn2_pool_kv_wmma_f16_d{64,128}` pools each key/value block of size `block_k`
//    into WMMA-packed mean vectors `K_bar_p` ([kv_h, kb_tile, D/16, 16(jb), 16(d)]) and
//    transposed `V_bar_tp` ([kv_h, kb_tile, D/16, 16(d), 16(jb)]).
// 2. `sol_attn2_wmma_d{64,128}` computes coarse scores S_tilde = K_bar @ Q^T via Wave32 WMMA,
//    derives per-query-tile routing score s_hat_{I,j} = Mean_i(S_tilde_{i,j}) and on-chip
//    Welford cutoff tau_I = mu_I + beta * sigma_I (zero HBM proxy map), then in one
//    online-softmax sweep:
//      - folds all unselected blocks in each 16-block chunk with a single P_approx @ V_bar WMMA
//        weighted by exact block length `log2(len_j)` (`approximation-as-smoothing` / O(1) mass);
//      - evaluates exact Wave32 16x16x16 WMMA Q @ K^T & P @ V only for selected blocks.

template <int D>
static __device__ __forceinline__ void sol_attn2_pool_kv_wmma_f16_impl(
    const float* __restrict__ K,
    const float* __restrict__ V,
    _Float16* __restrict__ K_bar_p,
    _Float16* __restrict__ V_bar_tp,
    int m_kv,
    int n_kv_heads,
    int block_k,
    int num_kb,
    int num_kb_pad)
{
    constexpr int DT = D / 16;
    const int jb = static_cast<int>(blockIdx.x);
    const int kv_h = static_cast<int>(blockIdx.y);
    const int d = static_cast<int>(threadIdx.x);
    if (d >= D || jb >= num_kb_pad) {
        return;
    }

    _Float16 k_val = static_cast<_Float16>(0.0f);
    _Float16 v_val = static_cast<_Float16>(0.0f);
    if (jb < num_kb) {
        const int k_start = jb * block_k;
        const int k_end = min(k_start + block_k, m_kv);
        const int len = k_end - k_start;
        float sum_k = 0.0f;
        float sum_v = 0.0f;
        const size_t stride = static_cast<size_t>(n_kv_heads) * static_cast<size_t>(D);
        size_t off = static_cast<size_t>(k_start) * stride + static_cast<size_t>(kv_h) * D + d;
        for (int t = k_start; t < k_end; ++t, off += stride) {
            sum_k += K[off];
            sum_v += V[off];
        }
        const float inv = (len > 0) ? (1.0f / static_cast<float>(len)) : 0.0f;
        k_val = static_cast<_Float16>(sum_k * inv);
        v_val = static_cast<_Float16>(sum_v * inv);
    }

    const int n_kb_tiles = num_kb_pad >> 4;
    const int kb_tile = jb >> 4;
    const int jr = jb & 15;
    const int d_tile = d >> 4;
    const int dc = d & 15;
    const size_t base = (static_cast<size_t>(kv_h * n_kb_tiles + kb_tile) * DT + d_tile) * 256;
    K_bar_p[base + jr * 16 + dc] = k_val;
    V_bar_tp[base + dc * 16 + jr] = v_val;
}

extern "C" __global__ void __launch_bounds__(64)
sol_attn2_pool_kv_wmma_f16_d64(
    const float* K, const float* V, _Float16* K_bar_p, _Float16* V_bar_tp,
    int m_kv, int n_kv_heads, int block_k, int num_kb, int num_kb_pad)
{
    sol_attn2_pool_kv_wmma_f16_impl<64>(K, V, K_bar_p, V_bar_tp, m_kv, n_kv_heads, block_k, num_kb, num_kb_pad);
}

extern "C" __global__ void __launch_bounds__(128)
sol_attn2_pool_kv_wmma_f16_d128(
    const float* K, const float* V, _Float16* K_bar_p, _Float16* V_bar_tp,
    int m_kv, int n_kv_heads, int block_k, int num_kb, int num_kb_pad)
{
    sol_attn2_pool_kv_wmma_f16_impl<128>(K, V, K_bar_p, V_bar_tp, m_kv, n_kv_heads, block_k, num_kb, num_kb_pad);
}

template <int D>
static __device__ __forceinline__ void sol_attn2_wmma_impl(
    const _Float16* __restrict__ Qp,
    const _Float16* __restrict__ Kp,
    const _Float16* __restrict__ Vtp,
    const _Float16* __restrict__ K_bar_p,
    const _Float16* __restrict__ V_bar_tp,
    float* __restrict__ Out,
    uint32_t* __restrict__ out_selected_count,
    int m_q,
    int m_kv,
    int nq_pad,
    int nk_pad,
    int n_heads,
    int n_kv_heads,
    int block_k,
    int num_kb,
    int num_kb_pad,
    float scale,
    float beta)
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
    if (q_tile >= nq_pad / 16) {
        return;
    }

    const int q_start = q_tile * 16;
    const int row = q_start + l16;
    const bool q_valid = row < m_q;
    const int valid_q = min(16, m_q - q_start);
    const float inv_valid_q = (valid_q > 0) ? (1.0f / static_cast<float>(valid_q)) : 0.0f;

    const int h = static_cast<int>(blockIdx.y);
    const int kv_h = h / (n_heads / n_kv_heads);
    const int nq_tiles = nq_pad / 16;
    const int nk_tiles = nk_pad / 16;
    const int n_kb_tiles = num_kb_pad >> 4;
    const float scale_log2 = scale * LOG2E;
    const float log2_bk = log2f(static_cast<float>(block_k));

    const _Float16* q_base = Qp + (static_cast<size_t>(h * nq_tiles + q_tile) * DT) * 256 + l16 * 16 + k_sub;
    const size_t kb_head_off = static_cast<size_t>(kv_h * n_kb_tiles) * DT * 256;
    const size_t kv_head_off = static_cast<size_t>(kv_h * nk_tiles) * DT * 256;

    auto compute_coarse = [&](int kb_tile, f32x8_t& st, f32x8_t& s_hat) {
        st = f32x8_t{0, 0, 0, 0, 0, 0, 0, 0};
        const size_t kbt_off = kb_head_off + (static_cast<size_t>(kb_tile) * DT) * 256 + l16 * 16 + k_sub;
#pragma clang loop unroll(disable)
        for (int d = 0; d < DT; ++d) {
            const frag_t qf = Ops::load_frag(q_base + d * 256);
            const frag_t kbf = Ops::load_frag(K_bar_p + kbt_off + d * 256);
            st = Ops::mma(kbf, qf, st);
        }
#pragma unroll
        for (int i = 0; i < 8; ++i) {
            st[i] *= scale_log2;
            float c = q_valid ? st[i] : 0.0f;
            c += __shfl_xor(c, 1, 32);
            c += __shfl_xor(c, 2, 32);
            c += __shfl_xor(c, 4, 32);
            c += __shfl_xor(c, 8, 32);
            s_hat[i] = c * inv_valid_q;
        }
    };

    // Pass 1: on-chip Welford (mu, sigma) over coarse routing scores s_hat_{I,j} (zero HBM proxy).
    float w_count = 0.0f;
    float w_mean = 0.0f;
    float w_m2 = 0.0f;
    for (int kb_tile = 0; kb_tile < n_kb_tiles; ++kb_tile) {
        f32x8_t st;
        f32x8_t s_hat;
        compute_coarse(kb_tile, st, s_hat);
#pragma unroll
        for (int i = 0; i < 8; ++i) {
            const int jb = kb_tile * 16 + wmma_d_row(i, hi);
            if (jb < num_kb) {
                w_count += 1.0f;
                const float delta = s_hat[i] - w_mean;
                w_mean += delta / w_count;
                w_m2 += delta * (s_hat[i] - w_mean);
            }
        }
    }
    const float o_count = __shfl_xor(w_count, 16, 32);
    const float o_mean = __shfl_xor(w_mean, 16, 32);
    const float o_m2 = __shfl_xor(w_m2, 16, 32);
    const float total_kb = w_count + o_count;
    float mu = w_mean;
    float m2 = w_m2;
    if (o_count > 0.0f && total_kb > 0.0f) {
        const float delta = o_mean - w_mean;
        mu = (w_count * w_mean + o_count * o_mean) / total_kb;
        m2 = w_m2 + o_m2 + delta * delta * (w_count * o_count / total_kb);
    }
    const float var = (total_kb > 0.0f) ? (m2 / total_kb) : 0.0f;
    const float tau = mu + beta * sqrtf(fmaxf(var, 0.0f));

    // Pass 2: single-pass online softmax combining O(1) pooled WMMA and exact selected WMMA.
    f32x8_t out[DT];
#pragma unroll
    for (int d = 0; d < DT; ++d) {
        out[d] = f32x8_t{0, 0, 0, 0, 0, 0, 0, 0};
    }
    float maximum = -1.0e30f;
    float sum = 0.0f;
    uint32_t selected_total = 0u;

    for (int kb_tile = 0; kb_tile < n_kb_tiles; ++kb_tile) {
        f32x8_t st;
        f32x8_t s_hat;
        compute_coarse(kb_tile, st, s_hat);

        uint32_t sel_mask = 0u;
        float approx_logits[8];
        float approx_peak = -1.0e30f;
#pragma unroll
        for (int i = 0; i < 8; ++i) {
            const int d_r = wmma_d_row(i, hi);
            const int jb = kb_tile * 16 + d_r;
            if (jb < num_kb) {
                if (s_hat[i] > tau) {
                    sel_mask |= (1u << d_r);
                    approx_logits[i] = -1.0e30f;
                } else {
                    const float lb = (jb + 1 < num_kb)
                        ? log2_bk
                        : log2f(static_cast<float>(m_kv - jb * block_k));
                    const float mc = st[i] + lb;
                    approx_logits[i] = mc;
                    approx_peak = fmaxf(approx_peak, mc);
                }
            } else {
                approx_logits[i] = -1.0e30f;
            }
        }
        sel_mask |= __shfl_xor(sel_mask, 16, 32);
        approx_peak = fmaxf(approx_peak, __shfl_xor(approx_peak, 16, 32));
        selected_total += static_cast<uint32_t>(__popc(sel_mask));

        // 2a. Fold all unselected blocks in this 16-block chunk via a single P_approx @ V_bar WMMA.
        if (approx_peak > -1.0e29f) {
            const float old_max = maximum;
            const float next_max = fmaxf(old_max, approx_peak);
            const float rescale = (old_max > -1.0e29f) ? fast_exp2(old_max - next_max) : 0.0f;
            maximum = next_max;
#pragma unroll
            for (int d = 0; d < DT; ++d) {
                out[d] *= rescale;
            }
            float vals[8];
            float tile_sum = 0.0f;
#pragma unroll
            for (int i = 0; i < 8; ++i) {
                const float p = (approx_logits[i] > -1.0e29f)
                    ? fast_exp2(approx_logits[i] - maximum)
                    : 0.0f;
                vals[i] = p;
                tile_sum += p;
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
            const size_t vb_off = kb_head_off + (static_cast<size_t>(kb_tile) * DT) * 256 + l16 * 16 + k_sub;
#pragma unroll
            for (int d = 0; d < DT; ++d) {
                const frag_t vf = Ops::load_frag(V_bar_tp + vb_off + d * 256);
                out[d] = Ops::mma(vf, pf, out[d]);
            }
            sum = sum * rescale + tile_sum;
        }

        // 2b. Exact Wave32 WMMA attention over each selected K-block.
        uint32_t rem_mask = sel_mask;
        while (rem_mask != 0u) {
            const int j = __ffs(static_cast<int>(rem_mask)) - 1;
            rem_mask &= (rem_mask - 1u);
            const int jb = kb_tile * 16 + j;
            const int k_blk_start = jb * block_k;
            const int k_blk_end = min(k_blk_start + block_k, m_kv);

            for (int base = k_blk_start; base < k_blk_end; base += TILES * 16) {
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
                        if (base + t * 16 < nk_pad) {
                            const _Float16* kt_ptr = Kp + k_base_off + (static_cast<size_t>(t) * DT + d) * 256;
                            const frag_t kf = Ops::load_frag(kt_ptr);
                            scores[t] = Ops::mma(kf, qf, scores[t]);
                        }
                    }
                }

                if (base + TILES * 16 > k_blk_end) {
#pragma unroll
                    for (int t = 0; t < TILES; ++t) {
#pragma unroll
                        for (int i = 0; i < 8; ++i) {
                            if (base + t * 16 + wmma_d_row(i, hi) >= k_blk_end) {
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

#pragma unroll
                for (int d = 0; d < DT; ++d) {
                    out[d] *= rescale;
                }
                float tile_sum = 0.0f;
#pragma unroll
                for (int t = 0; t < TILES; ++t) {
                    if (base + t * 16 >= nk_pad) {
                        continue;
                    }
                    float vals[8];
#pragma unroll
                    for (int i = 0; i < 8; ++i) {
                        const int key_idx = base + t * 16 + wmma_d_row(i, hi);
                        const float p = (m_ok && key_idx < k_blk_end)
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
                        const frag_t vf = Ops::load_frag(Vtp + k_base_off + (static_cast<size_t>(t) * DT + d) * 256);
                        out[d] = Ops::mma(vf, pf, out[d]);
                    }
                }
                sum = sum * rescale + tile_sum;
            }
        }
    }

    sum += __shfl_xor(sum, 16, 32);
    if (q_valid) {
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
    if (out_selected_count != nullptr && lane == 0) {
        atomicAdd(out_selected_count, selected_total);
    }
#endif
}

extern "C" __global__ void __launch_bounds__(128)
sol_attn2_wmma_d64(
    const _Float16* Qp, const _Float16* Kp, const _Float16* Vtp,
    const _Float16* K_bar_p, const _Float16* V_bar_tp, float* Out,
    uint32_t* out_selected_count,
    int m_q, int m_kv, int nq_pad, int nk_pad,
    int n_heads, int n_kv_heads, int block_k, int num_kb, int num_kb_pad,
    float scale, float beta)
{
    sol_attn2_wmma_impl<64>(
        Qp, Kp, Vtp, K_bar_p, V_bar_tp, Out, out_selected_count,
        m_q, m_kv, nq_pad, nk_pad, n_heads, n_kv_heads,
        block_k, num_kb, num_kb_pad, scale, beta);
}

extern "C" __global__ void __launch_bounds__(128)
sol_attn2_wmma_d128(
    const _Float16* Qp, const _Float16* Kp, const _Float16* Vtp,
    const _Float16* K_bar_p, const _Float16* V_bar_tp, float* Out,
    uint32_t* out_selected_count,
    int m_q, int m_kv, int nq_pad, int nk_pad,
    int n_heads, int n_kv_heads, int block_k, int num_kb, int num_kb_pad,
    float scale, float beta)
{
    sol_attn2_wmma_impl<128>(
        Qp, Kp, Vtp, K_bar_p, V_bar_tp, Out, out_selected_count,
        m_q, m_kv, nq_pad, nk_pad, n_heads, n_kv_heads,
        block_k, num_kb, num_kb_pad, scale, beta);
}
