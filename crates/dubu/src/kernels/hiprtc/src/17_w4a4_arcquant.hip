// =========================================================================
// Wave 2 W2-1: gfx1151 W4A4 INT4 WMMA 64x128x64 + ARCQuant FP16 Residual
// =========================================================================
//
// Main path:
//   - Packed signed 4-bit nibbles in [0, K/2) bytes per row (low nibble = even K,
//     high nibble = odd K). gfx11 `v_wmma_i32_16x16x16_iu4` interprets them as
//     signed i4 in [-8, +7].
//   - Each K-group of 32 elements (two 16x16x16 WMMA steps) is promoted to f32
//     exactly once after the group's i32 accumulator has zero-point bias
//     correction applied in i32:
//
//       signed_acc = sum_k s_a[k] * s_b[k]          (s in [-8, +7])
//       u_a = s_a + off_a, u_b = s_b + off_b        (off in {0, 8})
//       sum(u_a * u_b) = signed_acc
//                      + off_b * sum(s_a)
//                      + off_a * sum(s_b)
//                      + G_eff * off_a * off_b
//
//     `G_eff` is the actual element count of the (possibly partial) K-group so
//     zero-padded nibbles beyond K never contribute, even in offset mode.
//
// ARCQuant dual-stage FP16 residual invariant:
//   The K dimension is partitioned into a non-residual set S and an outlier/
//   residual set R with |R| in {32, 64}. Host packing zeroes every channel in R
//   before quantizing the INT4 main matrices, so the W4A4 stage computes only
//   sum_{k in S} x_int4[k] * w_int4[k]. The residual FP16 stage computes
//   sum_{k in R} x_f16[k] * w_f16[k] from compact [*, R] residual buffers that
//   are gathered by the host using the selected residual channel indices.
//   Hence W = W_main(on S) + W_res(on R) with disjoint supports: zero
//   double-counting.
#if DUBU_WMMA_GFX11

struct WmmaI4Ops {
    using frag_t = i32x2_t;
    static __device__ __forceinline__ frag_t load_frag(const uint8_t* p) {
        const uint2 v = *reinterpret_cast<const uint2*>(p);
        const uint32_t w[2] = {v.x, v.y};
        return __builtin_bit_cast(frag_t, w);
    }
    static __device__ __forceinline__ i32x8_t mma(frag_t a, frag_t b, i32x8_t c) {
        return __builtin_amdgcn_wmma_i32_16x16x16_iu4_w32(true, a, true, b, c, false);
    }
};

static __device__ __forceinline__ uint2 arcquant_load_i4_chunk8(
    const uint8_t* __restrict__ q,
    int stride_bytes,
    int row,
    int row_count,
    int byte_start,
    int K)
{
    if (row < 0 || row >= row_count || K <= 0) {
        return make_uint2(0u, 0u);
    }
    const int row_bytes = (K + 1) >> 1;
    const uint8_t* p = q + static_cast<size_t>(row) * static_cast<size_t>(stride_bytes);
    if (byte_start >= 0 && byte_start + 8 <= row_bytes &&
        ((reinterpret_cast<uint64_t>(p + byte_start)) & 7ull) == 0ull) {
        return *reinterpret_cast<const uint2*>(p + byte_start);
    }
    uint32_t lo = 0u;
    uint32_t hi = 0u;
#pragma unroll
    for (int j = 0; j < 8; ++j) {
        uint8_t b = 0u;
        const int bi = byte_start + j;
        if (bi >= 0 && bi < row_bytes) {
            b = p[bi];
            const int k_lo = bi << 1;
            if (k_lo >= K) {
                b = 0u;
            } else if (k_lo + 1 >= K) {
                b &= 0x0Fu;
            }
        }
        const uint32_t part = static_cast<uint32_t>(b) << static_cast<uint32_t>((j & 3) * 8);
        if (j < 4) {
            lo |= part;
        } else {
            hi |= part;
        }
    }
    return make_uint2(lo, hi);
}

struct ArcquantMainTile {
    uint8_t sA[2][64][32] __attribute__((aligned(16)));
    uint8_t sB[2][128][32] __attribute__((aligned(16)));
    float sA_sc[2][64][2];
    int32_t sA_sum[2][64][2];
    float sB_sc[2][128][2];
    int32_t sB_sum[2][128][2];
};

struct ArcquantResidualTile {
    _Float16 sX[64][64] __attribute__((aligned(16)));
    _Float16 sW[128][64] __attribute__((aligned(16)));
};

union ArcquantShared {
    ArcquantMainTile m;
    ArcquantResidualTile r;
};

#endif

extern "C" __global__ void __launch_bounds__(256)
gemm_w4a4_arcquant_64x128_bk64(
    const uint8_t* __restrict__ x_q,
    const float* __restrict__ x_scales,
    const int32_t* __restrict__ x_sums,
    const uint8_t* __restrict__ w_q,
    const float* __restrict__ w_scales,
    const int32_t* __restrict__ w_sums,
    const _Float16* __restrict__ x_res,
    const _Float16* __restrict__ w_res,
    float* __restrict__ Y,
    int M, int N, int K,
    int x_stride_bytes, int w_stride_bytes,
    int n_groups, int R, int off_a, int off_b)
{
#if DUBU_WMMA_GFX11
    constexpr int BM = 64, BN = 128, BK = 64, GM = 8;
    __shared__ ArcquantShared sh;

    if (M <= 0 || N <= 0 || K <= 0 || n_groups <= 0) {
        return;
    }

    const int num_m = (M + BM - 1) / BM;
    const int num_n = (N + BN - 1) / BN;
    if (num_m <= 0 || num_n <= 0) {
        return;
    }
    const int b = static_cast<int>(blockIdx.x);
    const int group = b / (GM * num_n);
    const int first_m = group * GM;
    const int gsize = min(GM, num_m - first_m);
    const int rem = b % (GM * num_n);
    if (gsize <= 0) {
        return;
    }
    const int m0 = (first_m + rem % gsize) * BM;
    const int n0 = (rem / gsize) * BN;
    if (m0 >= M || n0 >= N) {
        return;
    }

    const int tid = static_cast<int>(threadIdx.x);
    const int lane = tid & 31;
    const int wave = tid >> 5;
    const int l16 = lane & 15;
    const int hi = lane >> 4;
    const int wm = wave & 1;   // 2 along M (32 rows each)
    const int wn = wave >> 1;  // 4 along N (32 cols each)

    const int sr = tid >> 2;   // 0..63
    const int sq4 = tid & 3;   // 0..3 (8-byte packed i4 chunk)
    const int bh = sq4 >> 1;   // 0..1 K-group inside BK=64
    const int half = sq4 & 1;
    const int sw_sr = (sq4 ^ (sr & 3)) << 3;

    const int rowA = m0 + sr;
    const int rowB0 = n0 + sr;
    const int rowB1 = n0 + sr + 64;

    uint2 qa = make_uint2(0u, 0u);
    uint2 qb0 = make_uint2(0u, 0u);
    uint2 qb1 = make_uint2(0u, 0u);
    float a_sc = 0.0f;
    float b_sc0 = 0.0f;
    float b_sc1 = 0.0f;
    int32_t a_sum = 0;
    int32_t b_sum0 = 0;
    int32_t b_sum1 = 0;

    auto load_tile = [&](int k0) {
        const int byte_off = (k0 >> 1) + (sq4 << 3);
        qa = arcquant_load_i4_chunk8(x_q, x_stride_bytes, rowA, M, byte_off, K);
        qb0 = arcquant_load_i4_chunk8(w_q, w_stride_bytes, rowB0, N, byte_off, K);
        qb1 = arcquant_load_i4_chunk8(w_q, w_stride_bytes, rowB1, N, byte_off, K);
        if (half == 0) {
            a_sc = 0.0f;
            b_sc0 = 0.0f;
            b_sc1 = 0.0f;
            a_sum = 0;
            b_sum0 = 0;
            b_sum1 = 0;
            const int g = (k0 >> 5) + bh;
            if (g >= 0 && g < n_groups) {
                const size_t gsel = static_cast<size_t>(g);
                if (rowA < M) {
                    const size_t idx = static_cast<size_t>(rowA) * static_cast<size_t>(n_groups) + gsel;
                    a_sc = x_scales[idx];
                    a_sum = x_sums[idx];
                }
                if (rowB0 < N) {
                    const size_t idx = static_cast<size_t>(rowB0) * static_cast<size_t>(n_groups) + gsel;
                    b_sc0 = w_scales[idx];
                    b_sum0 = w_sums[idx];
                }
                if (rowB1 < N) {
                    const size_t idx = static_cast<size_t>(rowB1) * static_cast<size_t>(n_groups) + gsel;
                    b_sc1 = w_scales[idx];
                    b_sum1 = w_sums[idx];
                }
            }
        }
    };

    auto store_tile = [&](int buf) {
        *reinterpret_cast<uint2*>(&sh.m.sA[buf][sr][sw_sr]) = qa;
        *reinterpret_cast<uint2*>(&sh.m.sB[buf][sr][sw_sr]) = qb0;
        *reinterpret_cast<uint2*>(&sh.m.sB[buf][sr + 64][sw_sr]) = qb1;
        if (half == 0) {
            sh.m.sA_sc[buf][sr][bh] = a_sc;
            sh.m.sA_sum[buf][sr][bh] = a_sum;
            sh.m.sB_sc[buf][sr][bh] = b_sc0;
            sh.m.sB_sum[buf][sr][bh] = b_sum0;
            sh.m.sB_sc[buf][sr + 64][bh] = b_sc1;
            sh.m.sB_sum[buf][sr + 64][bh] = b_sum1;
        }
    };

    f32x8_t acc[2][2];
#pragma unroll
    for (int i = 0; i < 2; ++i) {
#pragma unroll
        for (int j = 0; j < 2; ++j) {
            acc[i][j] = f32x8_t{0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
        }
    }

    load_tile(0);
    store_tile(0);
    lds_barrier();

    const int ar = 32 * wm + l16;
    const int br = 32 * wn + l16;
    const int rmask = l16 & 3;
    int buf = 0;

    for (int k0 = 0; k0 < K; k0 += BK) {
        const bool more = (k0 + BK) < K;
        const int nbuf = buf ^ 1;
        if (more) {
            load_tile(k0 + BK);
        }

#pragma clang loop unroll(disable)
        for (int b_sub = 0; b_sub < 2; ++b_sub) {
            i32x8_t iacc00 = {0, 0, 0, 0, 0, 0, 0, 0};
            i32x8_t iacc10 = {0, 0, 0, 0, 0, 0, 0, 0};
            i32x8_t iacc01 = {0, 0, 0, 0, 0, 0, 0, 0};
            i32x8_t iacc11 = {0, 0, 0, 0, 0, 0, 0, 0};
#pragma unroll
            for (int sub = 0; sub < 2; ++sub) {
                const int c = (b_sub << 1) | sub;
                const int off = ((c ^ rmask) << 3);
                const WmmaI4Ops::frag_t a0 = WmmaI4Ops::load_frag(&sh.m.sA[buf][ar + 0][off]);
                const WmmaI4Ops::frag_t a1 = WmmaI4Ops::load_frag(&sh.m.sA[buf][ar + 16][off]);
                const WmmaI4Ops::frag_t b0 = WmmaI4Ops::load_frag(&sh.m.sB[buf][br + 0][off]);
                const WmmaI4Ops::frag_t b1 = WmmaI4Ops::load_frag(&sh.m.sB[buf][br + 16][off]);
                iacc00 = WmmaI4Ops::mma(a0, b0, iacc00);
                iacc10 = WmmaI4Ops::mma(a1, b0, iacc10);
                iacc01 = WmmaI4Ops::mma(a0, b1, iacc01);
                iacc11 = WmmaI4Ops::mma(a1, b1, iacc11);
            }

            const int g = (k0 >> 5) + b_sub;
            int gl = K - (g << 5);
            if (gl > 32) {
                gl = 32;
            }
            if (gl < 0) {
                gl = 0;
            }
            const int32_t bias_ab =
                static_cast<int32_t>(gl) * static_cast<int32_t>(off_a) * static_cast<int32_t>(off_b);

            const float sb0 = sh.m.sB_sc[buf][br + 0][b_sub];
            const float sb1 = sh.m.sB_sc[buf][br + 16][b_sub];
            const int32_t bsum0 = sh.m.sB_sum[buf][br + 0][b_sub];
            const int32_t bsum1 = sh.m.sB_sum[buf][br + 16][b_sub];
#pragma unroll
            for (int e = 0; e < 8; ++e) {
                const int mr = 32 * wm + wmma_d_row(e, hi);
                const float sa0 = sh.m.sA_sc[buf][mr][b_sub];
                const float sa1 = sh.m.sA_sc[buf][mr + 16][b_sub];
                const int32_t asum0 = sh.m.sA_sum[buf][mr][b_sub];
                const int32_t asum1 = sh.m.sA_sum[buf][mr + 16][b_sub];
                const int32_t c00 = iacc00[e] + off_b * asum0 + off_a * bsum0 + bias_ab;
                const int32_t c10 = iacc10[e] + off_b * asum1 + off_a * bsum0 + bias_ab;
                const int32_t c01 = iacc01[e] + off_b * asum0 + off_a * bsum1 + bias_ab;
                const int32_t c11 = iacc11[e] + off_b * asum1 + off_a * bsum1 + bias_ab;
                acc[0][0][e] = fmaf(static_cast<float>(c00), sa0 * sb0, acc[0][0][e]);
                acc[1][0][e] = fmaf(static_cast<float>(c10), sa1 * sb0, acc[1][0][e]);
                acc[0][1][e] = fmaf(static_cast<float>(c01), sa0 * sb1, acc[0][1][e]);
                acc[1][1][e] = fmaf(static_cast<float>(c11), sa1 * sb1, acc[1][1][e]);
            }
        }

        if (more) {
            store_tile(nbuf);
            lds_barrier();
        }
        buf = nbuf;
    }

    // Barrier before reusing the union shared memory for the FP16 residual stage.
    lds_barrier();

    if (R > 0 && R <= 64) {
        const int r_chunk_off = sq4 << 4;           // 16 halfs per chunk
        const int r_sw_half = (sq4 ^ (sr & 3)) << 4;

        auto load_res_chunk = [&](const _Float16* src, int row, int row_count, _Float16* dst, int sw_half) {
            uint4 v0 = make_uint4(0u, 0u, 0u, 0u);
            uint4 v1 = make_uint4(0u, 0u, 0u, 0u);
            if (row >= 0 && row < row_count && r_chunk_off < R) {
                const size_t idx = static_cast<size_t>(row) * static_cast<size_t>(R) +
                                   static_cast<size_t>(r_chunk_off);
                const uint4* p = reinterpret_cast<const uint4*>(src + idx);
                v0 = p[0];
                v1 = p[1];
            }
            uint4* d = reinterpret_cast<uint4*>(dst + sw_half);
            d[0] = v0;
            d[1] = v1;
        };

        load_res_chunk(x_res, rowA, M, &sh.r.sX[sr][0], r_sw_half);
        load_res_chunk(w_res, rowB0, N, &sh.r.sW[sr][0], r_sw_half);
        load_res_chunk(w_res, rowB1, N, &sh.r.sW[sr + 64][0], r_sw_half);
        lds_barrier();

#pragma clang loop unroll(disable)
        for (int r0 = 0; r0 < R; r0 += 16) {
            const int c = r0 >> 4;
            const int off = ((c ^ rmask) << 4);
            const WmmaOps<_Float16>::frag_t a0 =
                WmmaOps<_Float16>::load_frag(&sh.r.sX[ar + 0][off]);
            const WmmaOps<_Float16>::frag_t a1 =
                WmmaOps<_Float16>::load_frag(&sh.r.sX[ar + 16][off]);
            const WmmaOps<_Float16>::frag_t b0 =
                WmmaOps<_Float16>::load_frag(&sh.r.sW[br + 0][off]);
            const WmmaOps<_Float16>::frag_t b1 =
                WmmaOps<_Float16>::load_frag(&sh.r.sW[br + 16][off]);
            acc[0][0] = WmmaOps<_Float16>::mma(a0, b0, acc[0][0]);
            acc[1][0] = WmmaOps<_Float16>::mma(a1, b0, acc[1][0]);
            acc[0][1] = WmmaOps<_Float16>::mma(a0, b1, acc[0][1]);
            acc[1][1] = WmmaOps<_Float16>::mma(a1, b1, acc[1][1]);
        }
    }

#pragma unroll
    for (int i = 0; i < 2; ++i) {
#pragma unroll
        for (int j = 0; j < 2; ++j) {
            const int n = n0 + 32 * wn + 16 * j + l16;
            if (n >= N) {
                continue;
            }
#pragma unroll
            for (int e = 0; e < 8; ++e) {
                const int m = m0 + 32 * wm + 16 * i + wmma_d_row(e, hi);
                if (m < M) {
                    Y[static_cast<size_t>(m) * static_cast<size_t>(N) + static_cast<size_t>(n)] =
                        acc[i][j][e];
                }
            }
        }
    }
#endif
}
