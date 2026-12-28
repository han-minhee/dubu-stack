// ---------------------------------------------------------------------------
// Native AMD CDNA 3 / CDNA 4 (gfx942 / gfx950) Wave64 MFMA kernels.
// Strictly compiled and dispatched only on CDNA targets (DUBU_MFMA_CDNA == 1);
// RDNA Wave32 kernels never execute on CDNA.
// ---------------------------------------------------------------------------

// Wave64 block-32 F32 -> Q8_1 quantizer (no blocksums): 2 blocks of 32 per Wave64,
// 8 blocks per 256-thread workgroup (identical grid sizing to quantize_f32_to_q8_1_w32).
extern "C" __global__ void __launch_bounds__(256)
quantize_f32_to_q8_1_w64(
    const float* __restrict__ x,
    uint32_t* __restrict__ q8_qs,
    float* __restrict__ q8_scales,
    int total_blocks)
{
#if DUBU_MFMA_CDNA
    const int tid = static_cast<int>(threadIdx.x);
    const int sub_lane = tid & 31;
    const int blk = static_cast<int>(blockIdx.x) * 8 + (tid >> 5);
    if (blk >= total_blocks) return;

    const float v = x[static_cast<size_t>(blk) * 32u + static_cast<size_t>(sub_lane)];
    float amax = fabsf(v);
    amax = fmaxf(amax, __shfl_xor(amax, 16, 32));
    amax = fmaxf(amax, __shfl_xor(amax, 8, 32));
    amax = fmaxf(amax, __shfl_xor(amax, 4, 32));
    amax = fmaxf(amax, __shfl_xor(amax, 2, 32));
    amax = fmaxf(amax, __shfl_xor(amax, 1, 32));

    const float d = amax * (1.0f / 127.0f);
    const float inv_d = (amax > 0.0f) ? (127.0f / amax) : 0.0f;
    int32_t q = __float2int_rn(v * inv_d);
    if (q > 127) q = 127;
    if (q < -127) q = -127;

    uint32_t packed = static_cast<uint32_t>(static_cast<uint8_t>(q)) << ((sub_lane & 3) * 8);
    packed |= __shfl_xor(packed, 1, 32);
    packed |= __shfl_xor(packed, 2, 32);
    if ((sub_lane & 3) == 0) {
        q8_qs[static_cast<size_t>(blk) * 8u + static_cast<size_t>(sub_lane >> 2)] = packed;
    }
    if (sub_lane == 0) {
        q8_scales[blk] = d;
    }
#else
    (void)x; (void)q8_qs; (void)q8_scales; (void)total_blocks;
#endif
}

// Native CDNA Wave64 MFMA FP16 GEMM (64x64x32, 4 Wave64s = 256 threads, double-buffered LDS).
// Computes Y[M, N] = X_f16[M, K] * W_f16[N, K]^T * inv_scale using v_mfma_f32_16x16x16f16.
extern "C" __global__ void __launch_bounds__(256)
gemm_f16_cdna_mfma_64x64_bk32(
    const _Float16* __restrict__ X,
    const _Float16* __restrict__ W,
    float* __restrict__ Y,
    int M, int N, int K,
    float inv_scale)
{
#if DUBU_MFMA_CDNA
    constexpr int BM = 64, BN = 64, BK = 32, LDK = BK + 8;
    __shared__ _Float16 sA[2][BM][LDK] __attribute__((aligned(16)));
    __shared__ _Float16 sB[2][BN][LDK] __attribute__((aligned(16)));

    const int tid = static_cast<int>(threadIdx.x);
    const int wave = tid >> 6;   // 0..3 (4 Wave64s)
    const int lane = tid & 63;   // 0..63
    const int l16 = lane & 15;
    const int grp = lane >> 4;   // 0..3
    const int wm = wave & 1;     // 2 waves along M (32 each)
    const int wn = wave >> 1;    // 2 waves along N (32 each)

    const int num_n = (N + BN - 1) / BN;
    const int b = static_cast<int>(blockIdx.x);
    const int m0 = (b / num_n) * BM;
    const int n0 = (b % num_n) * BN;

    // 256 threads load 64 rows x 32 f16 (4 threads/row x 8 f16 = 16 B uint4).
    const int sr = tid >> 2;         // 0..63
    const int sq = (tid & 3) * 8;    // 0, 8, 16, 24
    const int gm = m0 + sr;
    const int gn = n0 + sr;
    const bool m_ok = gm < M;
    const bool n_ok = gn < N;

    uint4 a_reg = make_uint4(0u, 0u, 0u, 0u);
    uint4 b_reg = make_uint4(0u, 0u, 0u, 0u);

    auto load_tile = [&](int k0) {
        if (m_ok) {
            a_reg = *reinterpret_cast<const uint4*>(X + static_cast<size_t>(gm) * K + k0 + sq);
        } else {
            a_reg = make_uint4(0u, 0u, 0u, 0u);
        }
        if (n_ok) {
            b_reg = *reinterpret_cast<const uint4*>(W + static_cast<size_t>(gn) * K + k0 + sq);
        } else {
            b_reg = make_uint4(0u, 0u, 0u, 0u);
        }
    };
    auto store_tile = [&](int buf) {
        *reinterpret_cast<uint4*>(&sA[buf][sr][sq]) = a_reg;
        *reinterpret_cast<uint4*>(&sB[buf][sr][sq]) = b_reg;
    };

    f32x4_t acc[2][2];
#pragma unroll
    for (int i = 0; i < 2; ++i)
#pragma unroll
        for (int j = 0; j < 2; ++j)
            acc[i][j] = f32x4_t{0.0f, 0.0f, 0.0f, 0.0f};

    load_tile(0);
    store_tile(0);
    __syncthreads();

    const int ar = wm * 32 + l16;
    const int br = wn * 32 + l16;
    const int k_grp = grp * 4;
    int buf = 0;

    for (int k0 = 0; k0 < K; k0 += BK) {
        const bool more = (k0 + BK) < K;
        const int nbuf = buf ^ 1;
        if (more) load_tile(k0 + BK);

#pragma unroll
        for (int ks = 0; ks < BK; ks += 16) {
            const uint2 av0 = *reinterpret_cast<const uint2*>(&sA[buf][ar + 0][ks + k_grp]);
            const uint2 av1 = *reinterpret_cast<const uint2*>(&sA[buf][ar + 16][ks + k_grp]);
            const uint2 bv0 = *reinterpret_cast<const uint2*>(&sB[buf][br + 0][ks + k_grp]);
            const uint2 bv1 = *reinterpret_cast<const uint2*>(&sB[buf][br + 16][ks + k_grp]);
            const f16x4_t a0 = __builtin_bit_cast(f16x4_t, av0);
            const f16x4_t a1 = __builtin_bit_cast(f16x4_t, av1);
            const f16x4_t b0 = __builtin_bit_cast(f16x4_t, bv0);
            const f16x4_t b1 = __builtin_bit_cast(f16x4_t, bv1);
            acc[0][0] = __builtin_amdgcn_mfma_f32_16x16x16f16(a0, b0, acc[0][0], 0, 0, 0);
            acc[0][1] = __builtin_amdgcn_mfma_f32_16x16x16f16(a0, b1, acc[0][1], 0, 0, 0);
            acc[1][0] = __builtin_amdgcn_mfma_f32_16x16x16f16(a1, b0, acc[1][0], 0, 0, 0);
            acc[1][1] = __builtin_amdgcn_mfma_f32_16x16x16f16(a1, b1, acc[1][1], 0, 0, 0);
        }

        if (more) {
            store_tile(nbuf);
            __syncthreads();
        }
        buf = nbuf;
    }

#pragma unroll
    for (int i = 0; i < 2; ++i) {
#pragma unroll
        for (int j = 0; j < 2; ++j) {
            const int n = n0 + wn * 32 + j * 16 + l16;
            if (n >= N) continue;
#pragma unroll
            for (int e = 0; e < 4; ++e) {
                const int m = m0 + wm * 32 + i * 16 + grp * 4 + e;
                if (m < M) {
                    Y[static_cast<size_t>(m) * N + n] = acc[i][j][e] * inv_scale;
                }
            }
        }
    }
#else
    (void)X; (void)W; (void)Y; (void)M; (void)N; (void)K; (void)inv_scale;
#endif
}

// Native CDNA Wave64 MFMA BF16 GEMM (64x64x32, 4 Wave64s = 256 threads, double-buffered LDS).
// Computes Y[M, N] = X_bf16[M, K] * W_bf16[N, K]^T * inv_scale using v_mfma_f32_16x16x16bf16_1k.
extern "C" __global__ void __launch_bounds__(256)
gemm_bf16_cdna_mfma_64x64_bk32(
    const uint16_t* __restrict__ X,
    const uint16_t* __restrict__ W,
    float* __restrict__ Y,
    int M, int N, int K,
    float inv_scale)
{
#if DUBU_MFMA_CDNA
    constexpr int BM = 64, BN = 64, BK = 32, LDK = BK + 8;
    __shared__ uint16_t sA[2][BM][LDK] __attribute__((aligned(16)));
    __shared__ uint16_t sB[2][BN][LDK] __attribute__((aligned(16)));

    const int tid = static_cast<int>(threadIdx.x);
    const int wave = tid >> 6;
    const int lane = tid & 63;
    const int l16 = lane & 15;
    const int grp = lane >> 4;
    const int wm = wave & 1;
    const int wn = wave >> 1;

    const int num_n = (N + BN - 1) / BN;
    const int b = static_cast<int>(blockIdx.x);
    const int m0 = (b / num_n) * BM;
    const int n0 = (b % num_n) * BN;

    const int sr = tid >> 2;
    const int sq = (tid & 3) * 8;
    const int gm = m0 + sr;
    const int gn = n0 + sr;
    const bool m_ok = gm < M;
    const bool n_ok = gn < N;

    uint4 a_reg = make_uint4(0u, 0u, 0u, 0u);
    uint4 b_reg = make_uint4(0u, 0u, 0u, 0u);

    auto load_tile = [&](int k0) {
        if (m_ok) {
            a_reg = *reinterpret_cast<const uint4*>(X + static_cast<size_t>(gm) * K + k0 + sq);
        } else {
            a_reg = make_uint4(0u, 0u, 0u, 0u);
        }
        if (n_ok) {
            b_reg = *reinterpret_cast<const uint4*>(W + static_cast<size_t>(gn) * K + k0 + sq);
        } else {
            b_reg = make_uint4(0u, 0u, 0u, 0u);
        }
    };
    auto store_tile = [&](int buf) {
        *reinterpret_cast<uint4*>(&sA[buf][sr][sq]) = a_reg;
        *reinterpret_cast<uint4*>(&sB[buf][sr][sq]) = b_reg;
    };

    f32x4_t acc[2][2];
#pragma unroll
    for (int i = 0; i < 2; ++i)
#pragma unroll
        for (int j = 0; j < 2; ++j)
            acc[i][j] = f32x4_t{0.0f, 0.0f, 0.0f, 0.0f};

    load_tile(0);
    store_tile(0);
    __syncthreads();

    const int ar = wm * 32 + l16;
    const int br = wn * 32 + l16;
    const int k_grp = grp * 4;
    int buf = 0;

    for (int k0 = 0; k0 < K; k0 += BK) {
        const bool more = (k0 + BK) < K;
        const int nbuf = buf ^ 1;
        if (more) load_tile(k0 + BK);

#pragma unroll
        for (int ks = 0; ks < BK; ks += 16) {
            const uint2 av0 = *reinterpret_cast<const uint2*>(&sA[buf][ar + 0][ks + k_grp]);
            const uint2 av1 = *reinterpret_cast<const uint2*>(&sA[buf][ar + 16][ks + k_grp]);
            const uint2 bv0 = *reinterpret_cast<const uint2*>(&sB[buf][br + 0][ks + k_grp]);
            const uint2 bv1 = *reinterpret_cast<const uint2*>(&sB[buf][br + 16][ks + k_grp]);
            const s16x4_t a0 = __builtin_bit_cast(s16x4_t, av0);
            const s16x4_t a1 = __builtin_bit_cast(s16x4_t, av1);
            const s16x4_t b0 = __builtin_bit_cast(s16x4_t, bv0);
            const s16x4_t b1 = __builtin_bit_cast(s16x4_t, bv1);
            acc[0][0] = __builtin_amdgcn_mfma_f32_16x16x16bf16_1k(a0, b0, acc[0][0], 0, 0, 0);
            acc[0][1] = __builtin_amdgcn_mfma_f32_16x16x16bf16_1k(a0, b1, acc[0][1], 0, 0, 0);
            acc[1][0] = __builtin_amdgcn_mfma_f32_16x16x16bf16_1k(a1, b0, acc[1][0], 0, 0, 0);
            acc[1][1] = __builtin_amdgcn_mfma_f32_16x16x16bf16_1k(a1, b1, acc[1][1], 0, 0, 0);
        }

        if (more) {
            store_tile(nbuf);
            __syncthreads();
        }
        buf = nbuf;
    }

#pragma unroll
    for (int i = 0; i < 2; ++i) {
#pragma unroll
        for (int j = 0; j < 2; ++j) {
            const int n = n0 + wn * 32 + j * 16 + l16;
            if (n >= N) continue;
#pragma unroll
            for (int e = 0; e < 4; ++e) {
                const int m = m0 + wm * 32 + i * 16 + grp * 4 + e;
                if (m < M) {
                    Y[static_cast<size_t>(m) * N + n] = acc[i][j][e] * inv_scale;
                }
            }
        }
    }
#else
    (void)X; (void)W; (void)Y; (void)M; (void)N; (void)K; (void)inv_scale;
#endif
}

// Native CDNA Wave64 INT8 MFMA Q8_0 SoA x Q8_1 GEMM (64x64x64, 4 Wave64s, double-buffered LDS).
// Each v_mfma_i32_16x16x32_i8 executes an entire 32-element Q8_0/Q8_1 block in one instruction.
extern "C" __global__ void __launch_bounds__(256)
gemm_q8_0_soa_cdna_mfma_64x64_bk64_i8(
    const uint32_t* __restrict__ x_q8_qs,
    const float* __restrict__ x_q8_scales,
    const uint32_t* __restrict__ w_qs,
    const _Float16* __restrict__ w_scales,
    float* __restrict__ Y,
    int M, int N, int K,
    int qs_row_stride_u32,
    int scales_per_row_f16)
{
#if DUBU_MFMA_CDNA
    constexpr int BM = 64, BN = 64, BK = 64, LDK = BK + 16;
    __shared__ int8_t sA[2][BM][LDK] __attribute__((aligned(16)));
    __shared__ int8_t sB[2][BN][LDK] __attribute__((aligned(16)));
    __shared__ float sA_sc[2][BM][2];
    __shared__ float sB_sc[2][BN][2];

    const int tid = static_cast<int>(threadIdx.x);
    const int wave = tid >> 6;
    const int lane = tid & 63;
    const int l16 = lane & 15;
    const int grp = lane >> 4;
    const int wm = wave & 1;
    const int wn = wave >> 1;

    const int num_n = (N + BN - 1) / BN;
    const int b = static_cast<int>(blockIdx.x);
    const int m0 = (b / num_n) * BM;
    const int n0 = (b % num_n) * BN;

    const int sr = tid >> 2;       // 0..63
    const int sq4 = tid & 3;       // 0..3 -> 16 B (16 int8) each = 64 B/row
    const int bh = sq4 >> 1;       // 0..1 (block32 half)
    const int gm = m0 + sr;
    const int gn = n0 + sr;
    const bool m_ok = gm < M;
    const bool n_ok = gn < N;
    const int x_qs_stride = K >> 2;
    const int x_sc_stride = K >> 5;

    uint4 ax = make_uint4(0u, 0u, 0u, 0u);
    uint4 bw = make_uint4(0u, 0u, 0u, 0u);
    float dx = 0.0f, dw = 0.0f;

    auto load_tile = [&](int k0) {
        if (m_ok) {
            ax = *reinterpret_cast<const uint4*>(
                x_q8_qs + static_cast<size_t>(gm) * x_qs_stride + (k0 >> 2) + sq4 * 4);
            if ((sq4 & 1) == 0) {
                dx = x_q8_scales[static_cast<size_t>(gm) * x_sc_stride + (k0 >> 5) + bh];
            }
        } else {
            ax = make_uint4(0u, 0u, 0u, 0u);
            dx = 0.0f;
        }
        if (n_ok) {
            bw = *reinterpret_cast<const uint4*>(
                w_qs + static_cast<size_t>(gn) * qs_row_stride_u32 + (k0 >> 2) + sq4 * 4);
            if ((sq4 & 1) == 0) {
                dw = static_cast<float>(
                    w_scales[static_cast<size_t>(gn) * scales_per_row_f16 + (k0 >> 5) + bh]);
            }
        } else {
            bw = make_uint4(0u, 0u, 0u, 0u);
            dw = 0.0f;
        }
    };
    auto store_tile = [&](int buf) {
        *reinterpret_cast<uint4*>(&sA[buf][sr][sq4 * 16]) = ax;
        *reinterpret_cast<uint4*>(&sB[buf][sr][sq4 * 16]) = bw;
        if ((sq4 & 1) == 0) {
            sA_sc[buf][sr][bh] = dx;
            sB_sc[buf][sr][bh] = dw;
        }
    };

    f32x4_t acc[2][2];
#pragma unroll
    for (int i = 0; i < 2; ++i)
#pragma unroll
        for (int j = 0; j < 2; ++j)
            acc[i][j] = f32x4_t{0.0f, 0.0f, 0.0f, 0.0f};

    load_tile(0);
    store_tile(0);
    __syncthreads();

    const int ar = wm * 32 + l16;
    const int br = wn * 32 + l16;
    const int k_grp = grp * 8;
    int buf = 0;

    for (int k0 = 0; k0 < K; k0 += BK) {
        const bool more = (k0 + BK) < K;
        const int nbuf = buf ^ 1;
        if (more) load_tile(k0 + BK);

#pragma unroll
        for (int b_sub = 0; b_sub < 2; ++b_sub) {
            const int koff = b_sub * 32 + k_grp;
            const int64_t a0 = *reinterpret_cast<const int64_t*>(&sA[buf][ar + 0][koff]);
            const int64_t a1 = *reinterpret_cast<const int64_t*>(&sA[buf][ar + 16][koff]);
            const int64_t b0 = *reinterpret_cast<const int64_t*>(&sB[buf][br + 0][koff]);
            const int64_t b1 = *reinterpret_cast<const int64_t*>(&sB[buf][br + 16][koff]);
            const i32x4_t z = {0, 0, 0, 0};
            const i32x4_t i00 = __builtin_amdgcn_mfma_i32_16x16x32_i8(a0, b0, z, 0, 0, 0);
            const i32x4_t i01 = __builtin_amdgcn_mfma_i32_16x16x32_i8(a0, b1, z, 0, 0, 0);
            const i32x4_t i10 = __builtin_amdgcn_mfma_i32_16x16x32_i8(a1, b0, z, 0, 0, 0);
            const i32x4_t i11 = __builtin_amdgcn_mfma_i32_16x16x32_i8(a1, b1, z, 0, 0, 0);

            const float sb0 = sB_sc[buf][br + 0][b_sub];
            const float sb1 = sB_sc[buf][br + 16][b_sub];
#pragma unroll
            for (int e = 0; e < 4; ++e) {
                const float sa0 = sA_sc[buf][wm * 32 + grp * 4 + e][b_sub];
                const float sa1 = sA_sc[buf][wm * 32 + 16 + grp * 4 + e][b_sub];
                acc[0][0][e] = fmaf(static_cast<float>(i00[e]), sa0 * sb0, acc[0][0][e]);
                acc[0][1][e] = fmaf(static_cast<float>(i01[e]), sa0 * sb1, acc[0][1][e]);
                acc[1][0][e] = fmaf(static_cast<float>(i10[e]), sa1 * sb0, acc[1][0][e]);
                acc[1][1][e] = fmaf(static_cast<float>(i11[e]), sa1 * sb1, acc[1][1][e]);
            }
        }

        if (more) {
            store_tile(nbuf);
            __syncthreads();
        }
        buf = nbuf;
    }

#pragma unroll
    for (int i = 0; i < 2; ++i) {
#pragma unroll
        for (int j = 0; j < 2; ++j) {
            const int n = n0 + wn * 32 + j * 16 + l16;
            if (n >= N) continue;
#pragma unroll
            for (int e = 0; e < 4; ++e) {
                const int m = m0 + wm * 32 + i * 16 + grp * 4 + e;
                if (m < M) {
                    Y[static_cast<size_t>(m) * N + n] = acc[i][j][e];
                }
            }
        }
    }
#else
    (void)x_q8_qs; (void)x_q8_scales; (void)w_qs; (void)w_scales; (void)Y;
    (void)M; (void)N; (void)K; (void)qs_row_stride_u32; (void)scales_per_row_f16;
#endif
}
