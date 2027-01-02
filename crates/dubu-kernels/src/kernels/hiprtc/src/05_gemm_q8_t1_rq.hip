    const float4 v0 = *reinterpret_cast<const float4*>(p);
    const float4 v1 = *reinterpret_cast<const float4*>(p + 4);
    _Float16 h[8] = {
        static_cast<_Float16>(v0.x), static_cast<_Float16>(v0.y),
        static_cast<_Float16>(v0.z), static_cast<_Float16>(v0.w),
        static_cast<_Float16>(v1.x), static_cast<_Float16>(v1.y),
        static_cast<_Float16>(v1.z), static_cast<_Float16>(v1.w),
    };
    return pack_8_f16_from_half(h);
}

// 10. Q8_0 SoA 64x128x64 Wave32 WMMA GEMM (27,648 B LDS <= 32 KiB -> 2 WGs/CU)
extern "C" __global__ void __launch_bounds__(256)
gemm_q8_0_soa_64x128_bk64(
    const _Float16* __restrict__ X,
    const uint32_t* __restrict__ qs,
    const _Float16* __restrict__ scales,
    float* __restrict__ Y,
    int M, int N, int K,
    int qs_row_stride_u32,
    int scales_per_row_f16,
    float inv_scale)
{
#if DUBU_HAS_WMMA
    using Ops = WmmaOps<_Float16>;
    using frag_t = typename Ops::frag_t;

    constexpr int BM = 64, BN = 128, BK = 64, LDK = BK + 8, GM = 8;
    __shared__ _Float16 sA[BM][LDK] __attribute__((aligned(16)));
    __shared__ _Float16 sB[BN][LDK] __attribute__((aligned(16)));

    const int tid = threadIdx.x;
    const int lane = tid & 31;
    const int wave = tid >> 5;
    const int l16 = lane & 15;
    const int hi = lane >> 4;
    const int k_sub = wmma_k_offset(hi);
    const int wm = wave & 1;   // 2 along M (32 rows each)
    const int wn = wave >> 1;  // 4 along N (32 cols each)

    const int num_m = (M + BM - 1) / BM;
    const int num_n = (N + BN - 1) / BN;
    const int b = static_cast<int>(blockIdx.x);
    const int group = b / (GM * num_n);
    const int first_m = group * GM;
    const int gsize = min(GM, num_m - first_m);
    const int rem = b % (GM * num_n);
    const int m0 = (first_m + rem % gsize) * BM;
    const int n0 = (rem / gsize) * BN;

    const int sr = tid >> 3;
    const int sq = tid & 7;

    auto ldA = [&](int k0, int r) -> uint4 {
        const int row = m0 + r;
        if (row < M) return *reinterpret_cast<const uint4*>(X + static_cast<int64_t>(row) * K + k0 + 8 * sq);
        return make_uint4(0, 0, 0, 0);
    };
    auto ldB_q = [&](int k0, int r, uint2& q_out, _Float16& d_out) {
        const int row = n0 + r;
        if (row < N) {
            const int blk32 = (k0 >> 5) + (sq >> 2);
            const uint32_t* qp = qs + static_cast<int64_t>(row) * qs_row_stride_u32 + (k0 >> 2) + sq * 2;
            q_out = *reinterpret_cast<const uint2*>(qp);
            d_out = scales[static_cast<int64_t>(row) * scales_per_row_f16 + blk32];
        } else {
            q_out = make_uint2(0, 0);
            d_out = static_cast<_Float16>(0.0f);
        }
    };

    uint4 ra0, ra1;
    uint2 q0, q1, q2, q3;
    _Float16 d0, d1, d2, d3;
    auto load_tile = [&](int k0) {
        ra0 = ldA(k0, sr);
        ra1 = ldA(k0, sr + 32);
        ldB_q(k0, sr, q0, d0);
        ldB_q(k0, sr + 32, q1, d1);
        ldB_q(k0, sr + 64, q2, d2);
        ldB_q(k0, sr + 96, q3, d3);
    };
    auto store_tile = [&]() {
        *reinterpret_cast<uint4*>(&sA[sr][8 * sq]) = ra0;
        *reinterpret_cast<uint4*>(&sA[sr + 32][8 * sq]) = ra1;
        *reinterpret_cast<uint4*>(&sB[sr][8 * sq]) = dequant_q8_8_to_u4(q0, d0);
        *reinterpret_cast<uint4*>(&sB[sr + 32][8 * sq]) = dequant_q8_8_to_u4(q1, d1);
        *reinterpret_cast<uint4*>(&sB[sr + 64][8 * sq]) = dequant_q8_8_to_u4(q2, d2);
        *reinterpret_cast<uint4*>(&sB[sr + 96][8 * sq]) = dequant_q8_8_to_u4(q3, d3);
    };

    f32x8_t acc[2][2];
#pragma unroll
    for (int i = 0; i < 2; ++i)
#pragma unroll
        for (int j = 0; j < 2; ++j)
            acc[i][j] = f32x8_t{0, 0, 0, 0, 0, 0, 0, 0};

    load_tile(0);
    store_tile();
    lds_barrier();

    const int ar = 32 * wm + l16;
    const int br = 32 * wn + l16;

    for (int k0 = 0; k0 < K; k0 += BK) {
        const bool more = (k0 + BK) < K;
        if (more) load_tile(k0 + BK);

#pragma unroll
        for (int ks = 0; ks < BK; ks += 16) {
            const frag_t a0 = Ops::load_frag(&sA[ar + 0][ks + k_sub]);
            const frag_t a1 = Ops::load_frag(&sA[ar + 16][ks + k_sub]);
            const frag_t b0 = Ops::load_frag(&sB[br + 0][ks + k_sub]);
            const frag_t b1 = Ops::load_frag(&sB[br + 16][ks + k_sub]);
            acc[0][0] = Ops::mma(a0, b0, acc[0][0]);
            acc[1][0] = Ops::mma(a1, b0, acc[1][0]);
            acc[0][1] = Ops::mma(a0, b1, acc[0][1]);
            acc[1][1] = Ops::mma(a1, b1, acc[1][1]);
        }

        if (more) {
            lds_barrier();
            store_tile();
            lds_barrier();
        }
    }

#pragma unroll
    for (int i = 0; i < 2; ++i) {
#pragma unroll
        for (int j = 0; j < 2; ++j) {
            const int n = n0 + 32 * wn + 16 * j + l16;
            if (n >= N) continue;
#pragma unroll
            for (int e = 0; e < 8; ++e) {
                const int m = m0 + 32 * wm + 16 * i + wmma_d_row(e, hi);
                if (m < M) {
                    Y[static_cast<int64_t>(m) * N + n] = acc[i][j][e] * inv_scale;
                }
            }
        }
    }
#endif
}

// 10b. W8A8 INT8 WMMA Q8_0 SoA 64x128x64 Wave32 (118 TOPS on gfx1151, direct float32 X, ~16.9 KiB LDS)
extern "C" __global__ void __launch_bounds__(256, 2)
gemm_q8_0_soa_64x128_bk64_i8(
    const float* __restrict__ X,
    const uint32_t* __restrict__ qs,
    const _Float16* __restrict__ scales,
    float* __restrict__ Y,
    int M, int N, int K,
    int qs_row_stride_u32,
    int scales_per_row_f16)
{
#if DUBU_HAS_WMMA
    constexpr int BM = 64, BN = 128, BK = 64, LDK = BK + 16, GM = 8;
    __shared__ int8_t sA[BM][LDK] __attribute__((aligned(16)));
    __shared__ int8_t sB[BN][LDK] __attribute__((aligned(16)));
    __shared__ float sA_sc[BM][2];
    __shared__ float sB_sc[BN][2];

    const int tid = static_cast<int>(threadIdx.x);
    const int lane = tid & 31;
    const int wave = tid >> 5;
    const int l16 = lane & 15;
    const int hi = lane >> 4;
    const int k_sub = wmma_k_offset(hi);
    const int wm = wave & 1;   // 2 along M (32 rows each)
    const int wn = wave >> 1;  // 4 along N (32 cols each)

    const int num_m = (M + BM - 1) / BM;
    const int num_n = (N + BN - 1) / BN;
    const int b = static_cast<int>(blockIdx.x);
    const int group = b / (GM * num_n);
    const int first_m = group * GM;
    const int gsize = min(GM, num_m - first_m);
    const int rem = b % (GM * num_n);
    const int m0 = (first_m + rem % gsize) * BM;
    const int n0 = (rem / gsize) * BN;

    const int sr = tid >> 2;      // 0..63
    const int sq4 = tid & 3;      // 0..3 (16 elems each along BK=64)
    const int bh = sq4 >> 1;      // 0..1 (blk32 within BK=64)
    const int half = sq4 & 1;     // 0..1 (16-elem half of blk32)

    uint4 qa;
    float da = 0.0f;
    uint4 qb0, qb1;
    float db0 = 0.0f, db1 = 0.0f;

    auto load_tile = [&](int k0) {
        // Dynamic per-blk32 symmetric INT8 quantization of X directly from f32
        const int a_row = m0 + sr;
        if (a_row < M) {
            const float* xp = X + static_cast<int64_t>(a_row) * K + k0 + sq4 * 16;
            const float4 v0 = *reinterpret_cast<const float4*>(xp);
            const float4 v1 = *reinterpret_cast<const float4*>(xp + 4);
            const float4 v2 = *reinterpret_cast<const float4*>(xp + 8);
            const float4 v3 = *reinterpret_cast<const float4*>(xp + 12);
            float amax = fmaxf(fmaxf(fabsf(v0.x), fabsf(v0.y)), fmaxf(fabsf(v0.z), fabsf(v0.w)));
            amax = fmaxf(amax, fmaxf(fmaxf(fabsf(v1.x), fabsf(v1.y)), fmaxf(fabsf(v1.z), fabsf(v1.w))));
            amax = fmaxf(amax, fmaxf(fmaxf(fabsf(v2.x), fabsf(v2.y)), fmaxf(fabsf(v2.z), fabsf(v2.w))));
            amax = fmaxf(amax, fmaxf(fmaxf(fabsf(v3.x), fabsf(v3.y)), fmaxf(fabsf(v3.z), fabsf(v3.w))));
            amax = fmaxf(amax, __shfl_xor(amax, 1, 32));
            da = amax * (1.0f / 127.0f);
            const float inv_d = (amax > 0.0f) ? (127.0f / amax) : 0.0f;
            int8_t qi[16];
            auto q_i8 = [&](float val) -> int8_t {
                int32_t q = __float2int_rn(val * inv_d);
                if (q < -127) q = -127;
                if (q > 127) q = 127;
                return static_cast<int8_t>(q);
            };
            qi[0] = q_i8(v0.x); qi[1] = q_i8(v0.y); qi[2] = q_i8(v0.z); qi[3] = q_i8(v0.w);
            qi[4] = q_i8(v1.x); qi[5] = q_i8(v1.y); qi[6] = q_i8(v1.z); qi[7] = q_i8(v1.w);
            qi[8] = q_i8(v2.x); qi[9] = q_i8(v2.y); qi[10] = q_i8(v2.z); qi[11] = q_i8(v2.w);
            qi[12] = q_i8(v3.x); qi[13] = q_i8(v3.y); qi[14] = q_i8(v3.z); qi[15] = q_i8(v3.w);
            qa = pack_16_i8_to_uint4(qi);
        } else {
            // Still execute matching shuffle across both lanes of the pair
            float amax = 0.0f;
            amax = fmaxf(amax, __shfl_xor(amax, 1, 32));
            (void)amax;
            da = 0.0f;
            qa = make_uint4(0u, 0u, 0u, 0u);
        }

        const int blk32 = (k0 >> 5) + bh;
        const int b_row0 = n0 + sr;
        if (b_row0 < N) {
            qb0 = *reinterpret_cast<const uint4*>(qs + static_cast<int64_t>(b_row0) * qs_row_stride_u32 + (k0 >> 2) + sq4 * 4);
            if (half == 0) db0 = static_cast<float>(scales[static_cast<int64_t>(b_row0) * scales_per_row_f16 + blk32]);
        } else {
            qb0 = make_uint4(0u, 0u, 0u, 0u);
            if (half == 0) db0 = 0.0f;
        }
        const int b_row1 = n0 + sr + 64;
        if (b_row1 < N) {
            qb1 = *reinterpret_cast<const uint4*>(qs + static_cast<int64_t>(b_row1) * qs_row_stride_u32 + (k0 >> 2) + sq4 * 4);
            if (half == 0) db1 = static_cast<float>(scales[static_cast<int64_t>(b_row1) * scales_per_row_f16 + blk32]);
        } else {
            qb1 = make_uint4(0u, 0u, 0u, 0u);
            if (half == 0) db1 = 0.0f;
        }
    };

    auto store_tile = [&]() {
        *reinterpret_cast<uint4*>(&sA[sr][sq4 * 16]) = qa;
        *reinterpret_cast<uint4*>(&sB[sr][sq4 * 16]) = qb0;
        *reinterpret_cast<uint4*>(&sB[sr + 64][sq4 * 16]) = qb1;
        if (half == 0) {
            sA_sc[sr][bh] = da;
            sB_sc[sr][bh] = db0;
            sB_sc[sr + 64][bh] = db1;
        }
    };

    auto load_i8_16 = [](const int8_t* p) -> i8x16_t {
        const uint4 v = *reinterpret_cast<const uint4*>(p);
        const uint32_t w[4] = {v.x, v.y, v.z, v.w};
        return __builtin_bit_cast(i8x16_t, w);
    };

    f32x8_t acc[2][2];
#pragma unroll
    for (int i = 0; i < 2; ++i)
#pragma unroll
        for (int j = 0; j < 2; ++j)
            acc[i][j] = f32x8_t{0, 0, 0, 0, 0, 0, 0, 0};

    load_tile(0);
    store_tile();
    lds_barrier();

    const int ar = 32 * wm + l16;
    const int br = 32 * wn + l16;

    for (int k0 = 0; k0 < K; k0 += BK) {
        const bool more = (k0 + BK) < K;
        if (more) load_tile(k0 + BK);

#pragma unroll
        for (int b_sub = 0; b_sub < 2; ++b_sub) {
            i32x8_t iacc00 = {0, 0, 0, 0, 0, 0, 0, 0};
            i32x8_t iacc10 = {0, 0, 0, 0, 0, 0, 0, 0};
            i32x8_t iacc01 = {0, 0, 0, 0, 0, 0, 0, 0};
            i32x8_t iacc11 = {0, 0, 0, 0, 0, 0, 0, 0};
#pragma unroll
            for (int sub = 0; sub < 2; ++sub) {
                const int koff = b_sub * 32 + sub * 16 + k_sub;
                const WmmaI8Ops::frag_t a0 = WmmaI8Ops::load_frag(&sA[ar + 0][koff]);
                const WmmaI8Ops::frag_t a1 = WmmaI8Ops::load_frag(&sA[ar + 16][koff]);
                const WmmaI8Ops::frag_t b0 = WmmaI8Ops::load_frag(&sB[br + 0][koff]);
                const WmmaI8Ops::frag_t b1 = WmmaI8Ops::load_frag(&sB[br + 16][koff]);
                iacc00 = WmmaI8Ops::mma(a0, b0, iacc00);
                iacc10 = WmmaI8Ops::mma(a1, b0, iacc10);
                iacc01 = WmmaI8Ops::mma(a0, b1, iacc01);
                iacc11 = WmmaI8Ops::mma(a1, b1, iacc11);
            }
            const float sb0 = sB_sc[br + 0][b_sub];
            const float sb1 = sB_sc[br + 16][b_sub];
#pragma unroll
            for (int e = 0; e < 8; ++e) {
                const int mr = 32 * wm + wmma_d_row(e, hi);
                const float sa0 = sA_sc[mr][b_sub];
                const float sa1 = sA_sc[mr + 16][b_sub];
                acc[0][0][e] = fmaf(static_cast<float>(iacc00[e]), sa0 * sb0, acc[0][0][e]);
                acc[1][0][e] = fmaf(static_cast<float>(iacc10[e]), sa1 * sb0, acc[1][0][e]);
                acc[0][1][e] = fmaf(static_cast<float>(iacc01[e]), sa0 * sb1, acc[0][1][e]);
                acc[1][1][e] = fmaf(static_cast<float>(iacc11[e]), sa1 * sb1, acc[1][1][e]);
            }
        }

        if (more) {
            lds_barrier();
            store_tile();
            lds_barrier();
        }
    }

#pragma unroll
    for (int i = 0; i < 2; ++i) {
#pragma unroll
        for (int j = 0; j < 2; ++j) {
            const int n = n0 + 32 * wn + 16 * j + l16;
            if (n >= N) continue;
#pragma unroll
            for (int e = 0; e < 8; ++e) {
                const int m = m0 + 32 * wm + 16 * i + wmma_d_row(e, hi);
                if (m < M) {
                    Y[static_cast<int64_t>(m) * N + n] = acc[i][j][e];
                }
            }
        }
    }
#endif
}

// 11. Q8_0 SoA Fused Gate+Up+Act (0=SwiGLU, 1=GeGLU) 64x64x64 Wave32 WMMA (27,648 B LDS -> 2 WGs/CU)
extern "C" __global__ void __launch_bounds__(256, 2)
gemm_q8_0_soa_gate_up_act_64x64_bk64(
    const _Float16* __restrict__ X,
    const uint32_t* __restrict__ g_qs,
    const _Float16* __restrict__ g_scales,
    const uint32_t* __restrict__ u_qs,
    const _Float16* __restrict__ u_scales,
    float* __restrict__ Y,
    int M, int N, int K,
    int qs_row_stride_u32,
    int scales_per_row_f16,
    float inv_scale,
    int act_type)
{
#if DUBU_HAS_WMMA
    using Ops = WmmaOps<_Float16>;
    using frag_t = typename Ops::frag_t;

    constexpr int BM = 64, BN = 64, BK = 64, LDK = BK + 8, GM = 8;
    __shared__ _Float16 sA[BM][LDK] __attribute__((aligned(16)));
    __shared__ _Float16 sBG[BN][LDK] __attribute__((aligned(16)));
    __shared__ _Float16 sBU[BN][LDK] __attribute__((aligned(16)));

    const int tid = threadIdx.x;
    const int lane = tid & 31;
    const int wave = tid >> 5;
    const int l16 = lane & 15;
    const int hi = lane >> 4;
    const int k_sub = wmma_k_offset(hi);
    const int wm = wave & 1;   // 2 along M (32 rows each)
    const int wn = wave >> 1;  // 4 along N (16 cols each)

    const int num_m = (M + BM - 1) / BM;
    const int num_n = (N + BN - 1) / BN;
    const int b = static_cast<int>(blockIdx.x);
    const int group = b / (GM * num_n);
    const int first_m = group * GM;
    const int gsize = min(GM, num_m - first_m);
    const int rem = b % (GM * num_n);
    const int m0 = (first_m + rem % gsize) * BM;
    const int n0 = (rem / gsize) * BN;

    const int sr = tid >> 3;
    const int sq = tid & 7;

    auto ldA = [&](int k0, int r) -> uint4 {
        const int row = m0 + r;
        if (row < M) return *reinterpret_cast<const uint4*>(X + static_cast<int64_t>(row) * K + k0 + 8 * sq);
        return make_uint4(0, 0, 0, 0);
    };
    auto ldB_q = [&](const uint32_t* qs, const _Float16* scales, int k0, int r, uint2& q_out, _Float16& d_out) {
        const int row = n0 + r;
        if (row < N) {
            const int blk32 = (k0 >> 5) + (sq >> 2);
            const uint32_t* qp = qs + static_cast<int64_t>(row) * qs_row_stride_u32 + (k0 >> 2) + sq * 2;
            q_out = *reinterpret_cast<const uint2*>(qp);
            d_out = scales[static_cast<int64_t>(row) * scales_per_row_f16 + blk32];
        } else {
            q_out = make_uint2(0, 0);
            d_out = static_cast<_Float16>(0.0f);
        }
    };

    uint4 ra0, ra1;
    uint2 qg0, qg1, qu0, qu1;
    _Float16 dg0, dg1, du0, du1;
    auto load_tile = [&](int k0) {
        ra0 = ldA(k0, sr);
        ra1 = ldA(k0, sr + 32);
        ldB_q(g_qs, g_scales, k0, sr, qg0, dg0);
        ldB_q(g_qs, g_scales, k0, sr + 32, qg1, dg1);
        ldB_q(u_qs, u_scales, k0, sr, qu0, du0);
        ldB_q(u_qs, u_scales, k0, sr + 32, qu1, du1);
    };
    auto store_tile = [&]() {
        *reinterpret_cast<uint4*>(&sA[sr][8 * sq]) = ra0;
        *reinterpret_cast<uint4*>(&sA[sr + 32][8 * sq]) = ra1;
        *reinterpret_cast<uint4*>(&sBG[sr][8 * sq]) = dequant_q8_8_to_u4(qg0, dg0);
        *reinterpret_cast<uint4*>(&sBG[sr + 32][8 * sq]) = dequant_q8_8_to_u4(qg1, dg1);
        *reinterpret_cast<uint4*>(&sBU[sr][8 * sq]) = dequant_q8_8_to_u4(qu0, du0);
        *reinterpret_cast<uint4*>(&sBU[sr + 32][8 * sq]) = dequant_q8_8_to_u4(qu1, du1);
    };

    f32x8_t acc_g[2] = {f32x8_t{0, 0, 0, 0, 0, 0, 0, 0}, f32x8_t{0, 0, 0, 0, 0, 0, 0, 0}};
    f32x8_t acc_u[2] = {f32x8_t{0, 0, 0, 0, 0, 0, 0, 0}, f32x8_t{0, 0, 0, 0, 0, 0, 0, 0}};

    load_tile(0);
    store_tile();
    lds_barrier();

    const int ar = 32 * wm + l16;
    const int br = 16 * wn + l16;

    for (int k0 = 0; k0 < K; k0 += BK) {
        const bool more = (k0 + BK) < K;
        if (more) load_tile(k0 + BK);

#pragma unroll
        for (int ks = 0; ks < BK; ks += 16) {
            const frag_t a0 = Ops::load_frag(&sA[ar + 0][ks + k_sub]);
            const frag_t a1 = Ops::load_frag(&sA[ar + 16][ks + k_sub]);
            const frag_t bg = Ops::load_frag(&sBG[br][ks + k_sub]);
            const frag_t bu = Ops::load_frag(&sBU[br][ks + k_sub]);
            acc_g[0] = Ops::mma(a0, bg, acc_g[0]);
            acc_g[1] = Ops::mma(a1, bg, acc_g[1]);
            acc_u[0] = Ops::mma(a0, bu, acc_u[0]);
            acc_u[1] = Ops::mma(a1, bu, acc_u[1]);
        }

        if (more) {
            lds_barrier();
            store_tile();
            lds_barrier();
        }
    }

    const int n = n0 + 16 * wn + l16;
    if (n >= N) return;
#pragma unroll
    for (int i = 0; i < 2; ++i) {
#pragma unroll
        for (int e = 0; e < 8; ++e) {
            const int m = m0 + 32 * wm + 16 * i + wmma_d_row(e, hi);
            if (m < M) {
                const float g = acc_g[i][e] * inv_scale;
                const float u = acc_u[i][e] * inv_scale;
                float res;
                if (act_type == 1) {
                    const float inner = 0.7978845608f * g * (1.0f + 0.044715f * g * g);
                    res = 0.5f * g * (1.0f + tanh_safe_f32(inner)) * u;
                } else {
                    res = silu_f32(g) * u;
                }
                Y[static_cast<int64_t>(m) * N + n] = res;
            }
        }
    }
#endif
}

// 11b. T1 prefill GEMM: Q8_0 SoA weights, 128x128x64 output tile, 256 threads (8 waves),
// single 36,864 B LDS buffer (LDK = 64 + 8 f16 = 16 B pad), dense GroupSize=8 / row-innermost
// raster, branchless clamped-row loads, register-staged next-tile prefetch interleaved with
// WMMA, s_setprio(1) around WMMA, and 128-bit LDS commits (one uint4 per 8 f16).
//
// The preferred 128x96x64 / 128-thread (4-wave, 32,256 B) shape exceeded the 256-VGPR budget
// once the full next-tile register prefetch (8 A rows + 6 B rows, 96 accumulator VGPRs) was
// staged (clang emitted `private_segment_fixed_size 128` spills); the 128x128 / 256-thread
// fallback needs 64 accumulator VGPRs and stays zero-spill (no scratch) under the same schedule.
// gfx11 Wave32 only (gfx12 fragment layout differs). Geometry is mirrored and unit-tested in
// crates/dubu/src/kernels/t1_layout.rs.
#if DUBU_WMMA_GFX11
#define DUBU_T1_SETPRIO_HIGH() asm volatile("s_setprio 1")
#define DUBU_T1_SETPRIO_LOW() asm volatile("s_setprio 0")
#else
#define DUBU_T1_SETPRIO_HIGH()
#define DUBU_T1_SETPRIO_LOW()
#endif

template <bool B>
struct T1PrefetchTag {
    static constexpr bool value = B;
};

// SPLIT: false = full K [0, K); true = baseline split-K partial over [k_begin, k_end)
//        written to Y + split_id * M * N (the reduce_gemm_ksplit partial layout).
template <bool SPLIT>
static __device__ __forceinline__ void t1_gemm_q8_128x128_bk64_impl(
    const float* __restrict__ X,
    const uint32_t* __restrict__ qs,
    const _Float16* __restrict__ scales,
    float* __restrict__ Y,
    int M, int N, int K,
    int qs_row_stride_u32,
    int scales_per_row_f16,
    float x_scale,
    float inv_scale,
    int k_begin,
    int k_end,
    int split_id)
{
#if DUBU_HAS_WMMA
    constexpr int BM = 128, BN = 128, BK = 64, LDK = BK + 8, GM = 8;
    constexpr int WM_TILES = 4, WN_TILES = 2;
    static_assert(BM == 128 && BN == 128 && BK == 64, "T1 fallback tile is 128x128x64");
    using Ops = WmmaOps<_Float16>;
    using frag_t = typename Ops::frag_t;
    // Full-K kernels pass k_begin = 0, k_end = K, split_id = 0 and fold all three away.
    // Split-K rebases the global pointers to k_begin and runs a local zero-based k0 over
    // [0, k_len) so the K loop keeps the full-K affine structure and instruction schedule
    // (clang otherwise regresses the loop from 370 to 407 instr / 28 vs 17 waitcnt).
    const int k_len = SPLIT ? (k_end - k_begin) : K;
    const float* __restrict__ Xb = SPLIT ? (X + k_begin) : X;
    const uint32_t* __restrict__ qsb = SPLIT ? (qs + (k_begin >> 2)) : qs;
    const _Float16* __restrict__ scalesb = SPLIT ? (scales + (k_begin >> 5)) : scales;
    const int64_t y_split_off = SPLIT ? static_cast<int64_t>(split_id) * M * N : 0;

    __shared__ _Float16 sA[BM][LDK] __attribute__((aligned(16)));
    __shared__ _Float16 sB[BN][LDK] __attribute__((aligned(16)));

    const int tid = static_cast<int>(threadIdx.x);
    const int lane = tid & 31;
    const int wave = tid >> 5;  // 0..7
    const int l16 = lane & 15;
    const int hi = lane >> 4;
    const int k_sub = wmma_k_offset(hi);
    const int wm = wave & 1;    // 2 waves along M (64 rows each)
    const int wn = wave >> 1;   // 4 waves along N (32 cols each)

    const int num_m = (M + BM - 1) / BM;
    const int num_n = (N + BN - 1) / BN;
    const int b = static_cast<int>(blockIdx.x);
    const int group = b / (GM * num_n);
    const int first_m = group * GM;
    const int gsize = min(GM, num_m - first_m);
    const int rem = b % (GM * num_n);
    const int mt = first_m + (rem % gsize);
    const int nt = rem / gsize;
    const int m0 = mt * BM;
    const int n0 = nt * BN;

    const int sr = tid >> 3;  // 0..31
    const int sq = tid & 7;   // 0..7 (8-element K chunk = 16 B)
    const int k_chunk = 8 * sq;

    // ---- weight staging (4 rows x 8 q8 per thread; segment-safe 32-bit offsets) ----
    uint2 bq0, bq1, bq2, bq3;
    _Float16 bd0, bd1, bd2, bd3;
    // Branchless boundary handling: clamp the row to a valid row and zero the scale when
    // out of range, avoiding per-load divergent branches / waitcnt joins in the K loop.
    auto ldb = [&](int k0, int r, uint2& q_out, _Float16& d_out) {
        const int grow = n0 + r;
        const int gc = min(grow, N - 1);
        const int qoff = gc * qs_row_stride_u32 + (k0 >> 2) + 2 * sq;
        q_out = *reinterpret_cast<const uint2*>(qsb + qoff);
        const _Float16 d_raw =
            scalesb[gc * scales_per_row_f16 + (k0 >> 5) + (sq >> 2)];
        d_out = (grow < N) ? d_raw : static_cast<_Float16>(0.0f);
    };
    auto store_b = [&]() {
        *reinterpret_cast<uint4*>(&sB[sr + 0][k_chunk]) = dequant_q8_8_to_u4(bq0, bd0);
        *reinterpret_cast<uint4*>(&sB[sr + 32][k_chunk]) = dequant_q8_8_to_u4(bq1, bd1);
        *reinterpret_cast<uint4*>(&sB[sr + 64][k_chunk]) = dequant_q8_8_to_u4(bq2, bd2);
        *reinterpret_cast<uint4*>(&sB[sr + 96][k_chunk]) = dequant_q8_8_to_u4(bq3, bd3);
    };
    auto load_b = [&](int k0) {
        ldb(k0, sr + 0, bq0, bd0);
        ldb(k0, sr + 32, bq1, bd1);
        ldb(k0, sr + 64, bq2, bd2);
        ldb(k0, sr + 96, bq3, bd3);
    };

    // ---- activation staging ----
    uint4 ra0, ra1, ra2, ra3;
    // Branchless: clamp row to M-1 and zero the per-load scale for padded rows.
    auto ldx = [&](int k0, int r) -> uint4 {
        const int grow = m0 + r;
        const int gc = min(grow, M - 1);
        const float sc = (grow < M) ? x_scale : 0.0f;
        return ld_f32_8_to_f16_u4_scaled(Xb + gc * K + k0 + k_chunk, sc);
    };
    auto store_x = [&]() {
        *reinterpret_cast<uint4*>(&sA[sr + 0][k_chunk]) = ra0;
        *reinterpret_cast<uint4*>(&sA[sr + 32][k_chunk]) = ra1;
        *reinterpret_cast<uint4*>(&sA[sr + 64][k_chunk]) = ra2;
        *reinterpret_cast<uint4*>(&sA[sr + 96][k_chunk]) = ra3;
    };

    const int ar = 64 * wm + l16;  // A row base for this wave (4 x 16 rows)
    const int br = 32 * wn + l16;  // B row base for this wave (2 x 16 cols)

    // Prologue: fill LDS tile 0 directly (no staged regs live here, so the accumulator
    // zero-init below does not compete with the initial load/convert peak).
    {
#pragma unroll
        for (int i = 0; i < 4; ++i) {
            const int r = sr + 32 * i;
            *reinterpret_cast<uint4*>(&sA[r][k_chunk]) = ldx(0, r);
        }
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

    // One K tile: 4 k-substeps x 8 WMMAs per wave while next-tile global loads are staged
    // into registers between WMMA pairs (PF = true on all but the final tile).
    auto tile_body = [&](int kn, auto pf_tag) {
        constexpr bool PF = decltype(pf_tag)::value;
        if constexpr (PF) { DUBU_T1_SETPRIO_HIGH(); }
#pragma unroll
        for (int ks = 0; ks < BK; ks += 16) {
            const frag_t b0 = Ops::load_frag(&sB[br + 0][ks + k_sub]);
            const frag_t b1 = Ops::load_frag(&sB[br + 16][ks + k_sub]);

            const frag_t a0 = Ops::load_frag(&sA[ar + 0][ks + k_sub]);
            acc[0][0] = Ops::mma(a0, b0, acc[0][0]);
            acc[0][1] = Ops::mma(a0, b1, acc[0][1]);
            if constexpr (PF) {
                if (ks == 0) { ra0 = ldx(kn, sr + 0); ldb(kn, sr + 0, bq0, bd0); }
                else if (ks == 16) { ra1 = ldx(kn, sr + 32); ldb(kn, sr + 32, bq1, bd1); }
                else if (ks == 32) { ra2 = ldx(kn, sr + 64); ldb(kn, sr + 64, bq2, bd2); }
                else { ra3 = ldx(kn, sr + 96); ldb(kn, sr + 96, bq3, bd3); }
            }

            const frag_t a1 = Ops::load_frag(&sA[ar + 16][ks + k_sub]);
            acc[1][0] = Ops::mma(a1, b0, acc[1][0]);
            acc[1][1] = Ops::mma(a1, b1, acc[1][1]);

            const frag_t a2 = Ops::load_frag(&sA[ar + 32][ks + k_sub]);
            acc[2][0] = Ops::mma(a2, b0, acc[2][0]);
            acc[2][1] = Ops::mma(a2, b1, acc[2][1]);

            const frag_t a3 = Ops::load_frag(&sA[ar + 48][ks + k_sub]);
            acc[3][0] = Ops::mma(a3, b0, acc[3][0]);
            acc[3][1] = Ops::mma(a3, b1, acc[3][1]);
        }
        if constexpr (PF) { DUBU_T1_SETPRIO_LOW(); }
    };

    int k0 = 0;
    for (; k0 + BK < k_len; k0 += BK) {
        tile_body(k0 + BK, T1PrefetchTag<true>{});
        lds_barrier();
        store_x();
        store_b();
        lds_barrier();
    }
    tile_body(k0, T1PrefetchTag<false>{});

#pragma unroll
    for (int i = 0; i < WM_TILES; ++i) {
#pragma unroll
        for (int j = 0; j < WN_TILES; ++j) {
            const int n = n0 + 32 * wn + 16 * j + l16;
            if (n >= N) continue;
#pragma unroll
            for (int e = 0; e < 8; ++e) {
                const int m = m0 + 64 * wm + 16 * i + wmma_d_row(e, hi);
                if (m < M) {
                    Y[y_split_off + static_cast<int64_t>(m) * N + n] =
                        acc[i][j][e] * inv_scale;
                }
            }
        }
    }
#else
    (void)X; (void)qs; (void)scales; (void)Y;
    (void)M; (void)N; (void)K; (void)qs_row_stride_u32; (void)scales_per_row_f16;
    (void)x_scale; (void)inv_scale;
    (void)k_begin; (void)k_end; (void)split_id;
#endif
}

extern "C" __global__ void __launch_bounds__(256)
gemm_q8_0_t1_128x128_bk64(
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
    t1_gemm_q8_128x128_bk64_impl<false>(
        X, qs, scales, Y, M, N, K,
        qs_row_stride_u32, scales_per_row_f16, x_scale, inv_scale, 0, K, 0);
}

// T1 split-K partial GEMM: grid = (dense tiles, 1, k_split); blockIdx.z selects the
// baseline split-K range [split*z * k_step, min(..., K)) and writes to the partial
// buffer at Y + split_id * M * N so the shared reduce_gemm_ksplit sums partials in
// the same order as the baseline split-K path. Requires k_step % 64 == 0.
extern "C" __global__ void __launch_bounds__(256)
gemm_q8_0_t1_128x128_bk64_split(
    const float* __restrict__ X,
    const uint32_t* __restrict__ qs,
    const _Float16* __restrict__ scales,
    float* __restrict__ Y,
    int M, int N, int K,
    int qs_row_stride_u32,
    int scales_per_row_f16,
    float x_scale,
    float inv_scale,
    int k_step)
{
    const int split_id = static_cast<int>(blockIdx.z);
    const int k_begin = split_id * k_step;
    const int k_end = min(k_begin + k_step, K);
    t1_gemm_q8_128x128_bk64_impl<true>(
        X, qs, scales, Y, M, N, K,
        qs_row_stride_u32, scales_per_row_f16, x_scale, inv_scale,
        k_begin, k_end, split_id);
}

static __device__ __forceinline__ uint32_t dequant_q2_pk_f16(
    uint32_t q0, uint32_t q1, f16x2_t v_s, f16x2_t v_neg_bias_s)
{
    const uint32_t bits = 0x64006400u | q0 | (q1 << 16);
    const f16x2_t q_h2 = __builtin_bit_cast(f16x2_t, bits)
        - f16x2_t{static_cast<_Float16>(1024.0f), static_cast<_Float16>(1024.0f)};
    const f16x2_t res = q_h2 * v_s + v_neg_bias_s;
    return __builtin_bit_cast(uint32_t, res);
}

static __device__ __forceinline__ void dequant_uprog24_regs_to_lds_pk(
    uint32_t ph0, uint32_t ph1, uint32_t pl0, uint32_t pl1, float s, _Float16* dst)
{
    const _Float16 sh = static_cast<_Float16>(s);
    const _Float16 nbh = static_cast<_Float16>(-7.5f * s);
    const f16x2_t vs = f16x2_t{sh, sh};
    const f16x2_t vnb = f16x2_t{nbh, nbh};
    const uint32_t ph_a[2] = {ph0, ph1};
    const uint32_t pl_a[2] = {pl0, pl1};
#pragma unroll
    for (int hf = 0; hf < 2; ++hf) {
        const uint32_t ph = ph_a[hf];
        const uint32_t pl = pl_a[hf];
        const uint32_t p0 = dequant_q2_pk_f16(((ph & 3u) << 2) | (pl & 3u),
                                              (((ph >> 2) & 3u) << 2) | ((pl >> 2) & 3u), vs, vnb);
        const uint32_t p1 = dequant_q2_pk_f16((((ph >> 4) & 3u) << 2) | ((pl >> 4) & 3u),
                                              (((ph >> 6) & 3u) << 2) | ((pl >> 6) & 3u), vs, vnb);
        const uint32_t p2 = dequant_q2_pk_f16((((ph >> 8) & 3u) << 2) | ((pl >> 8) & 3u),
                                              (((ph >> 10) & 3u) << 2) | ((pl >> 10) & 3u), vs, vnb);
        const uint32_t p3 = dequant_q2_pk_f16((((ph >> 12) & 3u) << 2) | ((pl >> 12) & 3u),
                                              (((ph >> 14) & 3u) << 2) | ((pl >> 14) & 3u), vs, vnb);
        const uint32_t p4 = dequant_q2_pk_f16((((ph >> 16) & 3u) << 2) | ((pl >> 16) & 3u),
                                              (((ph >> 18) & 3u) << 2) | ((pl >> 18) & 3u), vs, vnb);
        const uint32_t p5 = dequant_q2_pk_f16((((ph >> 20) & 3u) << 2) | ((pl >> 20) & 3u),
                                              (((ph >> 22) & 3u) << 2) | ((pl >> 22) & 3u), vs, vnb);
        const uint32_t p6 = dequant_q2_pk_f16((((ph >> 24) & 3u) << 2) | ((pl >> 24) & 3u),
                                              (((ph >> 26) & 3u) << 2) | ((pl >> 26) & 3u), vs, vnb);
        const uint32_t p7 = dequant_q2_pk_f16((((ph >> 28) & 3u) << 2) | ((pl >> 28) & 3u),
                                              (((ph >> 30) & 3u) << 2) | ((pl >> 30) & 3u), vs, vnb);
        *reinterpret_cast<uint4*>(dst + hf * 16) = make_uint4(p0, p1, p2, p3);
        *reinterpret_cast<uint4*>(dst + hf * 16 + 8) = make_uint4(p4, p5, p6, p7);
    }
}

// 12. UProg24 64x128x64 Wave32 WMMA GEMM (direct float4 X_rot, 27,648 B LDS -> 2 WGs/CU)
extern "C" __global__ void __launch_bounds__(256, 2)
gemm_uprog24_64x128_bk64(
    const uint32_t* __restrict__ plane_hi,
    const uint32_t* __restrict__ plane_lo,
    const uint32_t* __restrict__ scales,
    const float* __restrict__ X_rot,
    float* __restrict__ Y,
    int M, int N, int K)
{
#if DUBU_HAS_WMMA
    using Ops = WmmaOps<_Float16>;
    using frag_t = typename Ops::frag_t;

    constexpr int BM = 64, BN = 128, BK = 64, LDK = BK + 8, GM = 8;
    __shared__ _Float16 sA[BM][LDK] __attribute__((aligned(16)));
    __shared__ _Float16 sB[BN][LDK] __attribute__((aligned(16)));

    const int tid = threadIdx.x;
    const int lane = tid & 31;
    const int wave = tid >> 5;
    const int l16 = lane & 15;
    const int hi = lane >> 4;
    const int k_sub = wmma_k_offset(hi);
    const int wm = wave & 1;
    const int wn = wave >> 1;

    const int num_m = (M + BM - 1) / BM;
    const int num_n = (N + BN - 1) / BN;
    const int b = static_cast<int>(blockIdx.x);
    const int group = b / (GM * num_n);
    const int first_m = group * GM;
    const int gsize = min(GM, num_m - first_m);
    const int rem = b % (GM * num_n);
    const int m0 = (first_m + rem % gsize) * BM;
    const int n0 = (rem / gsize) * BN;

    const int bpr = K >> 5;
    const int sr = tid >> 3;
    const int sq = tid & 7;
    const int wr = tid >> 1;  // 0..127
    const int bh = tid & 1;   // 0..1 (blk32 within BK=64)

    f32x8_t acc[2][2];
#pragma unroll
    for (int i = 0; i < 2; ++i)
#pragma unroll
        for (int j = 0; j < 2; ++j)
            acc[i][j] = f32x8_t{0, 0, 0, 0, 0, 0, 0, 0};

    const int ar = 32 * wm + l16;
    const int br = 32 * wn + l16;
    const int grow = n0 + wr;
    const bool r_valid = (grow < N);
    const int rq = grow >> 2;
    const uint32_t s_sh = static_cast<uint32_t>((grow & 3) * 8);

    uint4 ra0, ra1;
    uint32_t ph0 = 0, ph1 = 0, pl0 = 0, pl1 = 0;
    float sc_b = 0.0f;
    auto load_tile = [&](int k0) {
        ra0 = (m0 + sr < M) ? ld_f32_8_to_f16_u4(X_rot + static_cast<int64_t>(m0 + sr) * K + k0 + 8 * sq) : make_uint4(0, 0, 0, 0);
        ra1 = (m0 + sr + 32 < M) ? ld_f32_8_to_f16_u4(X_rot + static_cast<int64_t>(m0 + sr + 32) * K + k0 + 8 * sq) : make_uint4(0, 0, 0, 0);
        if (r_valid) {
            const int blk = (k0 >> 5) + bh;
            sc_b = unpack_ue5m3_f32(scales[static_cast<size_t>(rq * bpr + blk)] >> s_sh);
            const size_t off = static_cast<size_t>(grow * bpr + blk) * 2u;
            const uint2 phi = *reinterpret_cast<const uint2*>(plane_hi + off);
            const uint2 plo = *reinterpret_cast<const uint2*>(plane_lo + off);
            ph0 = phi.x;
            ph1 = phi.y;
            pl0 = plo.x;
            pl1 = plo.y;
        }
    };
    auto store_tile = [&]() {
        *reinterpret_cast<uint4*>(&sA[sr][8 * sq]) = ra0;
        *reinterpret_cast<uint4*>(&sA[sr + 32][8 * sq]) = ra1;
        if (r_valid) {
            dequant_uprog24_regs_to_lds_pk(ph0, ph1, pl0, pl1, sc_b, &sB[wr][bh * 32]);
        } else {
            const uint4 z4 = make_uint4(0, 0, 0, 0);
            *reinterpret_cast<uint4*>(&sB[wr][bh * 32]) = z4;
            *reinterpret_cast<uint4*>(&sB[wr][bh * 32 + 8]) = z4;
            *reinterpret_cast<uint4*>(&sB[wr][bh * 32 + 16]) = z4;
            *reinterpret_cast<uint4*>(&sB[wr][bh * 32 + 24]) = z4;
        }
    };

    load_tile(0);
    store_tile();
    lds_barrier();

    for (int k0 = 0; k0 < K; k0 += BK) {
        const bool more = (k0 + BK) < K;
        if (more) load_tile(k0 + BK);

#pragma unroll
        for (int ks = 0; ks < BK; ks += 16) {
            const frag_t a0 = Ops::load_frag(&sA[ar + 0][ks + k_sub]);
            const frag_t a1 = Ops::load_frag(&sA[ar + 16][ks + k_sub]);
            const frag_t b0 = Ops::load_frag(&sB[br + 0][ks + k_sub]);
            const frag_t b1 = Ops::load_frag(&sB[br + 16][ks + k_sub]);
            acc[0][0] = Ops::mma(a0, b0, acc[0][0]);
            acc[1][0] = Ops::mma(a1, b0, acc[1][0]);
            acc[0][1] = Ops::mma(a0, b1, acc[0][1]);
            acc[1][1] = Ops::mma(a1, b1, acc[1][1]);
        }
        if (more) {
            lds_barrier();
            store_tile();
            lds_barrier();
        }
    }

#pragma unroll
    for (int i = 0; i < 2; ++i) {
#pragma unroll
        for (int j = 0; j < 2; ++j) {
            const int n = n0 + 32 * wn + 16 * j + l16;
            if (n >= N) continue;
#pragma unroll
            for (int e = 0; e < 8; ++e) {
                const int m = m0 + 32 * wm + 16 * i + wmma_d_row(e, hi);
                if (m < M) {
                    Y[static_cast<int64_t>(m) * N + n] = acc[i][j][e];
                }
            }
        }
    }
#endif
}

// 13. Row-Quad 64x128x64 Wave32 WMMA GEMM template (FMT = 0..6, direct float4 X_rot, 27,648 B LDS -> 2 WGs/CU)
static __device__ __forceinline__ uint32_t rq_extract_u4(uint4 v, int r) {
    return (r == 0) ? v.x : ((r == 1) ? v.y : ((r == 2) ? v.z : v.w));
}

template <int FMT>
static __device__ __forceinline__ void dequant_rq_blk32_to_lds(
    const uint4* __restrict__ pa,
    const uint4* __restrict__ pb,
    const uint32_t* __restrict__ scales_a,
    const uint32_t* __restrict__ scales_b,
    int rq, int r_in_q, int bpr, int blk,
    _Float16* dst)
{
    const int sc_bpr = (FMT == 6) ? (bpr >> 1) : bpr;
    const int sc_idx = (FMT == 6) ? (blk >> 1) : blk;
    const uint32_t s_sh = static_cast<uint32_t>(r_in_q * 8);
    const float s = unpack_ue5m3_f32(scales_a[static_cast<size_t>(rq * sc_bpr + sc_idx)] >> s_sh);
    const size_t base = static_cast<size_t>(rq * bpr + blk);

    if constexpr (FMT == 0 || FMT == 6) {
#pragma unroll
        for (int hf = 0; hf < 2; ++hf) {
            uint32_t w = rq_extract_u4(pa[base * 2u + static_cast<size_t>(hf)], r_in_q);
            _Float16 h0[8], h1[8];
#pragma unroll
            for (int i = 0; i < 8; ++i) { h0[i] = static_cast<_Float16>((static_cast<float>(w & 3u) - 1.5f) * s); w >>= 2; }
#pragma unroll
            for (int i = 0; i < 8; ++i) { h1[i] = static_cast<_Float16>((static_cast<float>(w & 3u) - 1.5f) * s); w >>= 2; }
            *reinterpret_cast<uint4*>(dst + hf * 16) = pack_8_f16_from_half(h0);
            *reinterpret_cast<uint4*>(dst + hf * 16 + 8) = pack_8_f16_from_half(h1);
        }
    } else if constexpr (FMT == 1) {
        const uint32_t m1 = rq_extract_u4(pb[base], r_in_q);
#pragma unroll
        for (int hf = 0; hf < 2; ++hf) {
            uint32_t w2 = rq_extract_u4(pa[base * 2u + static_cast<size_t>(hf)], r_in_q);
            uint32_t mb = m1 >> (hf * 16);
            _Float16 h0[8], h1[8];
#pragma unroll
            for (int i = 0; i < 8; ++i) {
                const uint32_t q = ((w2 & 3u) << 1) | (mb & 1u);
                h0[i] = static_cast<_Float16>((static_cast<float>(q) - 3.5f) * s);
                w2 >>= 2; mb >>= 1;
            }
#pragma unroll
            for (int i = 0; i < 8; ++i) {
                const uint32_t q = ((w2 & 3u) << 1) | (mb & 1u);
                h1[i] = static_cast<_Float16>((static_cast<float>(q) - 3.5f) * s);
                w2 >>= 2; mb >>= 1;
            }
            *reinterpret_cast<uint4*>(dst + hf * 16) = pack_8_f16_from_half(h0);
            *reinterpret_cast<uint4*>(dst + hf * 16 + 8) = pack_8_f16_from_half(h1);
        }
    } else if constexpr (FMT == 2) {
        const float sr = unpack_ue5m3_f32(scales_b[base] >> s_sh);
#pragma unroll
        for (int hf = 0; hf < 2; ++hf) {
            uint32_t wb = rq_extract_u4(pa[base * 2u + static_cast<size_t>(hf)], r_in_q);
            uint32_t wr = rq_extract_u4(pb[base * 2u + static_cast<size_t>(hf)], r_in_q);
            _Float16 h0[8], h1[8];
#pragma unroll
            for (int i = 0; i < 8; ++i) {
                h0[i] = static_cast<_Float16>((static_cast<float>(wb & 3u) - 1.5f) * s + (static_cast<float>(wr & 3u) - 1.5f) * sr);
                wb >>= 2; wr >>= 2;
            }
#pragma unroll
            for (int i = 0; i < 8; ++i) {
                h1[i] = static_cast<_Float16>((static_cast<float>(wb & 3u) - 1.5f) * s + (static_cast<float>(wr & 3u) - 1.5f) * sr);
                wb >>= 2; wr >>= 2;
            }
            *reinterpret_cast<uint4*>(dst + hf * 16) = pack_8_f16_from_half(h0);
            *reinterpret_cast<uint4*>(dst + hf * 16 + 8) = pack_8_f16_from_half(h1);
        }
    } else if constexpr (FMT == 3) {
        const uint32_t m1 = rq_extract_u4(pb[base], r_in_q);
#pragma unroll
        for (int c = 0; c < 4; ++c) {
            uint32_t w4 = rq_extract_u4(pa[base * 4u + static_cast<size_t>(c)], r_in_q);
            uint32_t mb = m1 >> (c * 8);
            _Float16 h[8];
#pragma unroll
            for (int j = 0; j < 8; ++j) {
                const uint32_t q = ((w4 & 15u) << 1) | (mb & 1u);
                h[j] = static_cast<_Float16>((static_cast<float>(q) - 15.5f) * s);
                w4 >>= 4; mb >>= 1;
            }
            *reinterpret_cast<uint4*>(dst + c * 8) = pack_8_f16_from_half(h);
        }
    } else if constexpr (FMT == 4) {
        const uint32_t b2_0 = rq_extract_u4(pb[base * 2u], r_in_q);
        const uint32_t b2_1 = rq_extract_u4(pb[base * 2u + 1u], r_in_q);
#pragma unroll
        for (int c = 0; c < 4; ++c) {
            uint32_t w4 = rq_extract_u4(pa[base * 4u + static_cast<size_t>(c)], r_in_q);
            uint32_t mb = ((c < 2) ? b2_0 : b2_1) >> ((c & 1) * 16);
            _Float16 h[8];
#pragma unroll
            for (int j = 0; j < 8; ++j) {
                const uint32_t q = ((w4 & 15u) << 2) | (mb & 3u);
                h[j] = static_cast<_Float16>((static_cast<float>(q) - 31.5f) * s);
                w4 >>= 4; mb >>= 2;
            }
            *reinterpret_cast<uint4*>(dst + c * 8) = pack_8_f16_from_half(h);
        }
    }
}

static __device__ __forceinline__ void dequant_rq_blk32_u8h_to_lds(
    const uint4* __restrict__ pa,
    const uint32_t* __restrict__ scales_a,
    int rq, int r_in_q, int bpr, int blk,
    _Float16* dst)
{
    const float s = unpack_ue5m3_f32(scales_a[static_cast<size_t>(rq * bpr + blk)] >> static_cast<uint32_t>(r_in_q * 8));
    const size_t base = static_cast<size_t>(rq * bpr + blk) * 8u;
#pragma unroll
    for (int pair = 0; pair < 4; ++pair) {
        const uint32_t w0 = rq_extract_u4(pa[base + static_cast<size_t>(pair * 2)], r_in_q);
        const uint32_t w1 = rq_extract_u4(pa[base + static_cast<size_t>(pair * 2 + 1)], r_in_q);
        _Float16 h[8];
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            h[j]     = static_cast<_Float16>(static_cast<float>(static_cast<int8_t>((w0 >> (j * 8)) & 0xFFu)) * s);
            h[j + 4] = static_cast<_Float16>(static_cast<float>(static_cast<int8_t>((w1 >> (j * 8)) & 0xFFu)) * s);
        }
        *reinterpret_cast<uint4*>(dst + pair * 8) = pack_8_f16_from_half(h);
    }
}

template <int FMT>
struct RqTileRegs {
    uint32_t a[4];
    uint32_t b[2];
    uint32_t s_word;
    uint32_t sr_word;
};

template <>
struct RqTileRegs<5> {
    uint32_t a[8];
    uint32_t s_word;
};

// Coalesced Row-Quad load: adjacent lanes (r_in_q = 0..3) share the same rq & blk,
// issuing ONE 128-bit transaction per quad (4x less global memory traffic vs uint4 broadcast).
template <int FMT>
static __device__ __forceinline__ void load_rq_blk32_coalesced(
    const uint4* __restrict__ pa,
    const uint4* __restrict__ pb,
    const uint32_t* __restrict__ scales_a,
    const uint32_t* __restrict__ scales_b,
    int rq, int r_in_q, int bpr, int blk,
    RqTileRegs<FMT>& out)
{
    const uint32_t* pa_u32 = reinterpret_cast<const uint32_t*>(pa);
    const uint32_t* pb_u32 = reinterpret_cast<const uint32_t*>(pb);
    const int sc_bpr = (FMT == 6) ? (bpr >> 1) : bpr;
    const int sc_idx = (FMT == 6) ? (blk >> 1) : blk;
    out.s_word = scales_a[static_cast<size_t>(rq * sc_bpr + sc_idx)];
    const size_t base = static_cast<size_t>(rq * bpr + blk);

    if constexpr (FMT == 0 || FMT == 6) {
        out.a[0] = pa_u32[(base * 2u + 0u) * 4u + static_cast<size_t>(r_in_q)];
        out.a[1] = pa_u32[(base * 2u + 1u) * 4u + static_cast<size_t>(r_in_q)];
    } else if constexpr (FMT == 1) {
        out.b[0] = pb_u32[base * 4u + static_cast<size_t>(r_in_q)];
        out.a[0] = pa_u32[(base * 2u + 0u) * 4u + static_cast<size_t>(r_in_q)];
        out.a[1] = pa_u32[(base * 2u + 1u) * 4u + static_cast<size_t>(r_in_q)];
    } else if constexpr (FMT == 2) {
        out.sr_word = scales_b[base];
        out.a[0] = pa_u32[(base * 2u + 0u) * 4u + static_cast<size_t>(r_in_q)];
        out.a[1] = pa_u32[(base * 2u + 1u) * 4u + static_cast<size_t>(r_in_q)];
        out.b[0] = pb_u32[(base * 2u + 0u) * 4u + static_cast<size_t>(r_in_q)];
        out.b[1] = pb_u32[(base * 2u + 1u) * 4u + static_cast<size_t>(r_in_q)];
    } else if constexpr (FMT == 3) {
        out.b[0] = pb_u32[base * 4u + static_cast<size_t>(r_in_q)];
#pragma unroll
        for (int c = 0; c < 4; ++c) {
            out.a[c] = pa_u32[(base * 4u + static_cast<size_t>(c)) * 4u + static_cast<size_t>(r_in_q)];
        }
    } else if constexpr (FMT == 4) {
        out.b[0] = pb_u32[(base * 2u + 0u) * 4u + static_cast<size_t>(r_in_q)];
        out.b[1] = pb_u32[(base * 2u + 1u) * 4u + static_cast<size_t>(r_in_q)];
#pragma unroll
        for (int c = 0; c < 4; ++c) {
            out.a[c] = pa_u32[(base * 4u + static_cast<size_t>(c)) * 4u + static_cast<size_t>(r_in_q)];
        }
    } else if constexpr (FMT == 5) {
#pragma unroll
        for (int k = 0; k < 8; ++k) {
            out.a[k] = pa_u32[(base * 8u + static_cast<size_t>(k)) * 4u + static_cast<size_t>(r_in_q)];
        }
    }
}

template <int FMT>
static __device__ __forceinline__ void dequant_rq_regs_to_lds(
    const RqTileRegs<FMT>& reg,
    uint32_t s_sh,
    _Float16* dst)
{
    const float s = unpack_ue5m3_f32(reg.s_word >> s_sh);
    if constexpr (FMT == 0 || FMT == 6) {
        const f16x2_t vs = f16x2_t{static_cast<_Float16>(s), static_cast<_Float16>(s)};
        const f16x2_t vnb = f16x2_t{static_cast<_Float16>(-1.5f * s), static_cast<_Float16>(-1.5f * s)};
#pragma unroll
        for (int hf = 0; hf < 2; ++hf) {
            const uint32_t w = reg.a[hf];
            const uint32_t p0 = dequant_q2_pk_f16(w & 3u, (w >> 2) & 3u, vs, vnb);
            const uint32_t p1 = dequant_q2_pk_f16((w >> 4) & 3u, (w >> 6) & 3u, vs, vnb);
            const uint32_t p2 = dequant_q2_pk_f16((w >> 8) & 3u, (w >> 10) & 3u, vs, vnb);
            const uint32_t p3 = dequant_q2_pk_f16((w >> 12) & 3u, (w >> 14) & 3u, vs, vnb);
            const uint32_t p4 = dequant_q2_pk_f16((w >> 16) & 3u, (w >> 18) & 3u, vs, vnb);
            const uint32_t p5 = dequant_q2_pk_f16((w >> 20) & 3u, (w >> 22) & 3u, vs, vnb);
            const uint32_t p6 = dequant_q2_pk_f16((w >> 24) & 3u, (w >> 26) & 3u, vs, vnb);
            const uint32_t p7 = dequant_q2_pk_f16((w >> 28) & 3u, (w >> 30) & 3u, vs, vnb);
            *reinterpret_cast<uint4*>(dst + hf * 16) = make_uint4(p0, p1, p2, p3);
            *reinterpret_cast<uint4*>(dst + hf * 16 + 8) = make_uint4(p4, p5, p6, p7);
        }
    } else if constexpr (FMT == 1) {
        const f16x2_t vs = f16x2_t{static_cast<_Float16>(s), static_cast<_Float16>(s)};
        const f16x2_t vnb = f16x2_t{static_cast<_Float16>(-3.5f * s), static_cast<_Float16>(-3.5f * s)};
        const uint32_t m1 = reg.b[0];
#pragma unroll
        for (int hf = 0; hf < 2; ++hf) {
            const uint32_t w2 = reg.a[hf];
            const uint32_t mb = m1 >> (hf * 16);
            const uint32_t p0 = dequant_q2_pk_f16(((w2 & 3u) << 1) | (mb & 1u),
                                                  (((w2 >> 2) & 3u) << 1) | ((mb >> 1) & 1u), vs, vnb);
            const uint32_t p1 = dequant_q2_pk_f16((((w2 >> 4) & 3u) << 1) | ((mb >> 2) & 1u),
                                                  (((w2 >> 6) & 3u) << 1) | ((mb >> 3) & 1u), vs, vnb);
            const uint32_t p2 = dequant_q2_pk_f16((((w2 >> 8) & 3u) << 1) | ((mb >> 4) & 1u),
                                                  (((w2 >> 10) & 3u) << 1) | ((mb >> 5) & 1u), vs, vnb);
            const uint32_t p3 = dequant_q2_pk_f16((((w2 >> 12) & 3u) << 1) | ((mb >> 6) & 1u),
                                                  (((w2 >> 14) & 3u) << 1) | ((mb >> 7) & 1u), vs, vnb);
            const uint32_t p4 = dequant_q2_pk_f16((((w2 >> 16) & 3u) << 1) | ((mb >> 8) & 1u),
                                                  (((w2 >> 18) & 3u) << 1) | ((mb >> 9) & 1u), vs, vnb);
            const uint32_t p5 = dequant_q2_pk_f16((((w2 >> 20) & 3u) << 1) | ((mb >> 10) & 1u),
                                                  (((w2 >> 22) & 3u) << 1) | ((mb >> 11) & 1u), vs, vnb);
            const uint32_t p6 = dequant_q2_pk_f16((((w2 >> 24) & 3u) << 1) | ((mb >> 12) & 1u),
                                                  (((w2 >> 26) & 3u) << 1) | ((mb >> 13) & 1u), vs, vnb);
            const uint32_t p7 = dequant_q2_pk_f16((((w2 >> 28) & 3u) << 1) | ((mb >> 14) & 1u),
                                                  (((w2 >> 30) & 3u) << 1) | ((mb >> 15) & 1u), vs, vnb);
            *reinterpret_cast<uint4*>(dst + hf * 16) = make_uint4(p0, p1, p2, p3);
            *reinterpret_cast<uint4*>(dst + hf * 16 + 8) = make_uint4(p4, p5, p6, p7);
        }
    } else if constexpr (FMT == 2) {
        const float sr = unpack_ue5m3_f32(reg.sr_word >> s_sh);
        const float neg_bias = -1.5f * (s + sr);
#pragma unroll
        for (int hf = 0; hf < 2; ++hf) {
            uint32_t wb = reg.a[hf];
            uint32_t wr = reg.b[hf];
            _Float16 h0[8], h1[8];
#pragma unroll
            for (int i = 0; i < 8; ++i) {
                h0[i] = static_cast<_Float16>(fmaf(static_cast<float>(wb & 3u), s, fmaf(static_cast<float>(wr & 3u), sr, neg_bias)));
                wb >>= 2; wr >>= 2;
            }
#pragma unroll
            for (int i = 0; i < 8; ++i) {
                h1[i] = static_cast<_Float16>(fmaf(static_cast<float>(wb & 3u), s, fmaf(static_cast<float>(wr & 3u), sr, neg_bias)));
                wb >>= 2; wr >>= 2;
            }
            *reinterpret_cast<uint4*>(dst + hf * 16) = pack_8_f16_from_half(h0);
            *reinterpret_cast<uint4*>(dst + hf * 16 + 8) = pack_8_f16_from_half(h1);
        }
    } else if constexpr (FMT == 3) {
        const f16x2_t vs = f16x2_t{static_cast<_Float16>(s), static_cast<_Float16>(s)};
        const f16x2_t vnb = f16x2_t{static_cast<_Float16>(-15.5f * s), static_cast<_Float16>(-15.5f * s)};
        const uint32_t m1 = reg.b[0];
#pragma unroll
        for (int c = 0; c < 4; ++c) {
            const uint32_t w4 = reg.a[c];
            const uint32_t mb = m1 >> (c * 8);
            const uint32_t p0 = dequant_q2_pk_f16(((w4 & 15u) << 1) | (mb & 1u),
                                                  (((w4 >> 4) & 15u) << 1) | ((mb >> 1) & 1u), vs, vnb);
            const uint32_t p1 = dequant_q2_pk_f16((((w4 >> 8) & 15u) << 1) | ((mb >> 2) & 1u),
                                                  (((w4 >> 12) & 15u) << 1) | ((mb >> 3) & 1u), vs, vnb);
            const uint32_t p2 = dequant_q2_pk_f16((((w4 >> 16) & 15u) << 1) | ((mb >> 4) & 1u),
                                                  (((w4 >> 20) & 15u) << 1) | ((mb >> 5) & 1u), vs, vnb);
            const uint32_t p3 = dequant_q2_pk_f16((((w4 >> 24) & 15u) << 1) | ((mb >> 6) & 1u),
                                                  (((w4 >> 28) & 15u) << 1) | ((mb >> 7) & 1u), vs, vnb);
            *reinterpret_cast<uint4*>(dst + c * 8) = make_uint4(p0, p1, p2, p3);
        }
    } else if constexpr (FMT == 4) {
        const f16x2_t vs = f16x2_t{static_cast<_Float16>(s), static_cast<_Float16>(s)};
        const f16x2_t vnb = f16x2_t{static_cast<_Float16>(-31.5f * s), static_cast<_Float16>(-31.5f * s)};
        const uint32_t b2_0 = reg.b[0];
        const uint32_t b2_1 = reg.b[1];
#pragma unroll
        for (int c = 0; c < 4; ++c) {
            const uint32_t w4 = reg.a[c];
            const uint32_t mb = ((c < 2) ? b2_0 : b2_1) >> ((c & 1) * 16);
            const uint32_t p0 = dequant_q2_pk_f16(((w4 & 15u) << 2) | (mb & 3u),
                                                  (((w4 >> 4) & 15u) << 2) | ((mb >> 2) & 3u), vs, vnb);
            const uint32_t p1 = dequant_q2_pk_f16((((w4 >> 8) & 15u) << 2) | ((mb >> 4) & 3u),
                                                  (((w4 >> 12) & 15u) << 2) | ((mb >> 6) & 3u), vs, vnb);
            const uint32_t p2 = dequant_q2_pk_f16((((w4 >> 16) & 15u) << 2) | ((mb >> 8) & 3u),
                                                  (((w4 >> 20) & 15u) << 2) | ((mb >> 10) & 3u), vs, vnb);
            const uint32_t p3 = dequant_q2_pk_f16((((w4 >> 24) & 15u) << 2) | ((mb >> 12) & 3u),
                                                  (((w4 >> 28) & 15u) << 2) | ((mb >> 14) & 3u), vs, vnb);
            *reinterpret_cast<uint4*>(dst + c * 8) = make_uint4(p0, p1, p2, p3);
        }
    } else if constexpr (FMT == 5) {
#pragma unroll
        for (int pair = 0; pair < 4; ++pair) {
            const uint32_t w0 = reg.a[pair * 2];
            const uint32_t w1 = reg.a[pair * 2 + 1];
            _Float16 h[8];
#pragma unroll
            for (int j = 0; j < 4; ++j) {
                h[j]     = static_cast<_Float16>(static_cast<float>(static_cast<int8_t>((w0 >> (j * 8)) & 0xFFu)) * s);
                h[j + 4] = static_cast<_Float16>(static_cast<float>(static_cast<int8_t>((w1 >> (j * 8)) & 0xFFu)) * s);
            }
            *reinterpret_cast<uint4*>(dst + pair * 8) = pack_8_f16_from_half(h);
        }
    }
}

template <int FMT>
static __device__ __forceinline__ void gemm_rq_64x128_bk64_impl(
    const uint4* __restrict__ pa,
    const uint4* __restrict__ pb,
    const uint32_t* __restrict__ scales_a,
    const uint32_t* __restrict__ scales_b,
    const float* __restrict__ X_rot,
    float* __restrict__ Y,
    int M, int N, int K)
{
#if DUBU_HAS_WMMA
    using Ops = WmmaOps<_Float16>;
    using frag_t = typename Ops::frag_t;

    constexpr int BM = 64, BN = 128, BK = 64, LDK = BK + 8, GM = 8;
    __shared__ _Float16 sA[BM][LDK] __attribute__((aligned(16)));
    __shared__ _Float16 sB[BN][LDK] __attribute__((aligned(16)));

    const int tid = threadIdx.x;
    const int lane = tid & 31;
    const int wave = tid >> 5;
    const int l16 = lane & 15;
    const int hi = lane >> 4;
    const int k_sub = wmma_k_offset(hi);
    const int wm = wave & 1;
    const int wn = wave >> 1;

    const int num_m = (M + BM - 1) / BM;
    const int num_n = (N + BN - 1) / BN;
    const int b = static_cast<int>(blockIdx.x);
    const int group = b / (GM * num_n);
    const int first_m = group * GM;
    const int gsize = min(GM, num_m - first_m);
    const int rem = b % (GM * num_n);
    const int m0 = (first_m + rem % gsize) * BM;
    const int n0 = (rem / gsize) * BN;

    const int bpr = K >> 5;
    const int sr = tid >> 3;
    const int sq = tid & 7;
    // Coalesced Row-Quad mapping: BN=128 is always divisible by 4
    const int r_in_q = tid & 3;
    const int bh = (tid >> 2) & 1;
    const int rq_loc = tid >> 3;
    const int wr = rq_loc * 4 + r_in_q;

    f32x8_t acc[2][2];
#pragma unroll
    for (int i = 0; i < 2; ++i)
#pragma unroll
        for (int j = 0; j < 2; ++j)
            acc[i][j] = f32x8_t{0, 0, 0, 0, 0, 0, 0, 0};

    const int ar = 32 * wm + l16;
    const int br = 32 * wn + l16;
    const int grow = n0 + wr;
    const bool r_valid = (grow < N);
    const int rq = (n0 >> 2) + rq_loc;

    uint4 ra0, ra1;
    RqTileRegs<FMT> rb;
    auto load_tile = [&](int k0) {
        ra0 = (m0 + sr < M) ? ld_f32_8_to_f16_u4(X_rot + static_cast<int64_t>(m0 + sr) * K + k0 + 8 * sq) : make_uint4(0, 0, 0, 0);
        ra1 = (m0 + sr + 32 < M) ? ld_f32_8_to_f16_u4(X_rot + static_cast<int64_t>(m0 + sr + 32) * K + k0 + 8 * sq) : make_uint4(0, 0, 0, 0);
        if (r_valid) {
            const int blk = (k0 >> 5) + bh;
            load_rq_blk32_coalesced<FMT>(pa, pb, scales_a, scales_b, rq, r_in_q, bpr, blk, rb);
        }
    };
    auto store_tile = [&]() {
        *reinterpret_cast<uint4*>(&sA[sr][8 * sq]) = ra0;
        *reinterpret_cast<uint4*>(&sA[sr + 32][8 * sq]) = ra1;
        if (r_valid) {
            dequant_rq_regs_to_lds<FMT>(rb, static_cast<uint32_t>(r_in_q * 8), &sB[wr][bh * 32]);
        } else {
            const uint4 z4 = make_uint4(0, 0, 0, 0);
            *reinterpret_cast<uint4*>(&sB[wr][bh * 32]) = z4;
            *reinterpret_cast<uint4*>(&sB[wr][bh * 32 + 8]) = z4;
            *reinterpret_cast<uint4*>(&sB[wr][bh * 32 + 16]) = z4;
            *reinterpret_cast<uint4*>(&sB[wr][bh * 32 + 24]) = z4;
        }
    };

    load_tile(0);
    store_tile();
    lds_barrier();

    for (int k0 = 0; k0 < K; k0 += BK) {
        const bool more = (k0 + BK) < K;
        if (more) load_tile(k0 + BK);

#pragma unroll
        for (int ks = 0; ks < BK; ks += 16) {
            const frag_t a0 = Ops::load_frag(&sA[ar + 0][ks + k_sub]);
            const frag_t a1 = Ops::load_frag(&sA[ar + 16][ks + k_sub]);
            const frag_t b0 = Ops::load_frag(&sB[br + 0][ks + k_sub]);
            const frag_t b1 = Ops::load_frag(&sB[br + 16][ks + k_sub]);
            acc[0][0] = Ops::mma(a0, b0, acc[0][0]);
            acc[1][0] = Ops::mma(a1, b0, acc[1][0]);
            acc[0][1] = Ops::mma(a0, b1, acc[0][1]);
            acc[1][1] = Ops::mma(a1, b1, acc[1][1]);
        }
        if (more) {
            lds_barrier();
            store_tile();
            lds_barrier();
        }
    }

#pragma unroll
    for (int i = 0; i < 2; ++i) {
#pragma unroll
        for (int j = 0; j < 2; ++j) {
            const int n = n0 + 32 * wn + 16 * j + l16;
            if (n >= N) continue;
#pragma unroll
            for (int e = 0; e < 8; ++e) {
                const int m = m0 + 32 * wm + 16 * i + wmma_d_row(e, hi);
                if (m < M) {
                    Y[static_cast<int64_t>(m) * N + n] = acc[i][j][e];
                }
            }
        }
    }
#endif
}

#define DEFINE_RQ_64X128_KERNEL(FMT_ID) \
extern "C" __global__ void __launch_bounds__(256, 2) \
gemm_rq_fmt##FMT_ID##_64x128_bk64( \
    const uint4* __restrict__ pa, \
    const uint4* __restrict__ pb, \
    const uint32_t* __restrict__ scales_a, \
    const uint32_t* __restrict__ scales_b, \
    const float* __restrict__ X_rot, \
    float* __restrict__ Y, \
    int M, int N, int K) { \
    gemm_rq_64x128_bk64_impl<FMT_ID>(pa, pb, scales_a, scales_b, X_rot, Y, M, N, K); \
}

DEFINE_RQ_64X128_KERNEL(0)
DEFINE_RQ_64X128_KERNEL(1)
DEFINE_RQ_64X128_KERNEL(2)
DEFINE_RQ_64X128_KERNEL(3)
DEFINE_RQ_64X128_KERNEL(4)
DEFINE_RQ_64X128_KERNEL(5)
DEFINE_RQ_64X128_KERNEL(6)
#undef DEFINE_RQ_64X128_KERNEL

// 14. Pure FP16 WMMA Fused Gate + Up + SwiGLU (+ optional FWHT-32) for UProg24 & Row-Quad DQ5/DQ6.
// Tile: BM=64, BN=64, BK=64, 8 Wave32s (4 gate + 4 up), 32 KiB union LDS -> 2 WGs/CU on RDNA3/3.5/4.
// Eliminates gate/up DRAM traffic and fused_swiglu_fwht launch while preserving 100% FP16 precision.
static __device__ __forceinline__ float rq_fwht32_lane(float v, int lane) {
    float p1 = __shfl_xor(v, 1, 32);
    v = (lane & 1) ? (p1 - v) : (v + p1);
    float p2 = __shfl_xor(v, 2, 32);
    v = (lane & 2) ? (p2 - v) : (v + p2);
    float p4 = __shfl_xor(v, 4, 32);
    v = (lane & 4) ? (p4 - v) : (v + p4);
    float p8 = __shfl_xor(v, 8, 32);
    v = (lane & 8) ? (p8 - v) : (v + p8);
    float p16 = __shfl_xor(v, 16, 32);
    v = (lane & 16) ? (p16 - v) : (v + p16);
    return v * 0.1767766952966369f;
}

extern "C" __global__ void __launch_bounds__(256, 2)
gemm_uprog24_gate_up_swiglu_64x64_bk64(
    const uint32_t* __restrict__ g_hi,
    const uint32_t* __restrict__ g_lo,
    const uint32_t* __restrict__ g_sc,
    const uint32_t* __restrict__ u_hi,
    const uint32_t* __restrict__ u_lo,
    const uint32_t* __restrict__ u_sc,
    const float* __restrict__ X_rot,
    float* __restrict__ Y,
    int M, int N, int K, int fuse_fwht)
{
#if DUBU_HAS_WMMA
    using Ops = WmmaOps<_Float16>;
    using frag_t = typename Ops::frag_t;

    constexpr int BM = 64, BN = 64, BK = 64, LDK = BK + 8, GM = 8;
    __shared__ union {
        struct {
            _Float16 sA[BM][LDK];
            _Float16 sG[BN][LDK];
            _Float16 sU[BN][LDK];
        } m;
        float ep[2][BM][BN];
    } smem __attribute__((aligned(16)));

    const int tid = static_cast<int>(threadIdx.x);
    const int lane = tid & 31;
    const int wave = tid >> 5;
    const int l16 = lane & 15;
    const int hi = lane >> 4;
    const int k_sub = wmma_k_offset(hi);
    const int is_up_w = wave >> 2;
    const int wm = wave & 1;
    const int wn = (wave >> 1) & 1;

    const int num_m = (M + BM - 1) / BM;
    const int num_n = (N + BN - 1) / BN;
    const int b = static_cast<int>(blockIdx.x);
    const int group = b / (GM * num_n);
    const int first_m = group * GM;
    const int gsize = min(GM, num_m - first_m);
    const int rem = b % (GM * num_n);
    const int m0 = (first_m + rem % gsize) * BM;
    const int n0 = (rem / gsize) * BN;

    const int bpr = K >> 5;
    const int sr = tid >> 3;
    const int sq = tid & 7;
    const bool is_up_ld = (tid >= 128);
    const int t2 = tid & 127;
    const int wr = t2 >> 1;   // 0..63
    const int bh = t2 & 1;    // 0..1
    const int grow = n0 + wr;
    const bool r_valid = (grow < N);
    const int rq = grow >> 2;
    const uint32_t s_sh = static_cast<uint32_t>((grow & 3) * 8);
    const uint32_t* my_hi = is_up_ld ? u_hi : g_hi;
    const uint32_t* my_lo = is_up_ld ? u_lo : g_lo;
    const uint32_t* my_sc = is_up_ld ? u_sc : g_sc;

    f32x8_t acc[2][2];
#pragma unroll
    for (int i = 0; i < 2; ++i)
#pragma unroll
        for (int j = 0; j < 2; ++j)
            acc[i][j] = f32x8_t{0, 0, 0, 0, 0, 0, 0, 0};

    uint4 ra0, ra1;
    uint32_t ph0 = 0, ph1 = 0, pl0 = 0, pl1 = 0;
    float sc_b = 0.0f;
    auto load_tile = [&](int k0) {
        ra0 = (m0 + sr < M) ? ld_f32_8_to_f16_u4(X_rot + static_cast<int64_t>(m0 + sr) * K + k0 + 8 * sq) : make_uint4(0, 0, 0, 0);
        ra1 = (m0 + sr + 32 < M) ? ld_f32_8_to_f16_u4(X_rot + static_cast<int64_t>(m0 + sr + 32) * K + k0 + 8 * sq) : make_uint4(0, 0, 0, 0);
        if (r_valid) {
            const int blk = (k0 >> 5) + bh;
            sc_b = unpack_ue5m3_f32(my_sc[static_cast<size_t>(rq * bpr + blk)] >> s_sh);
            const size_t off = static_cast<size_t>(grow * bpr + blk) * 2u;
            ph0 = my_hi[off];
            ph1 = my_hi[off + 1u];
            pl0 = my_lo[off];
            pl1 = my_lo[off + 1u];
        }
    };
    auto store_tile = [&]() {
        *reinterpret_cast<uint4*>(&smem.m.sA[sr][8 * sq]) = ra0;
        *reinterpret_cast<uint4*>(&smem.m.sA[sr + 32][8 * sq]) = ra1;
        _Float16* dst = is_up_ld ? &smem.m.sU[wr][bh * 32] : &smem.m.sG[wr][bh * 32];
        if (r_valid) {
            const float s = sc_b;
            const float neg_bias_s = -7.5f * s;
            uint32_t ph_a[2] = {ph0, ph1};
            uint32_t pl_a[2] = {pl0, pl1};
#pragma unroll
            for (int hf = 0; hf < 2; ++hf) {
                uint32_t ph = ph_a[hf];
                uint32_t pl = pl_a[hf];
                _Float16 h0[8], h1[8];
#pragma unroll
                for (int i = 0; i < 8; ++i) {
                    const uint32_t q = ((ph & 3u) << 2) | (pl & 3u);
                    h0[i] = static_cast<_Float16>(fmaf(static_cast<float>(q), s, neg_bias_s));
                    ph >>= 2; pl >>= 2;
                }
#pragma unroll
                for (int i = 0; i < 8; ++i) {
                    const uint32_t q = ((ph & 3u) << 2) | (pl & 3u);
                    h1[i] = static_cast<_Float16>(fmaf(static_cast<float>(q), s, neg_bias_s));
                    ph >>= 2; pl >>= 2;
                }
                *reinterpret_cast<uint4*>(dst + hf * 16) = pack_8_f16_from_half(h0);
                *reinterpret_cast<uint4*>(dst + hf * 16 + 8) = pack_8_f16_from_half(h1);
            }
        } else {
            const uint4 z4 = make_uint4(0, 0, 0, 0);
            *reinterpret_cast<uint4*>(dst) = z4;
            *reinterpret_cast<uint4*>(dst + 8) = z4;
            *reinterpret_cast<uint4*>(dst + 16) = z4;
            *reinterpret_cast<uint4*>(dst + 24) = z4;
        }
    };

    const int ar = 32 * wm + l16;
    const int br = 32 * wn + l16;

    load_tile(0);
    store_tile();
    lds_barrier();

    for (int k0 = 0; k0 < K; k0 += BK) {
        const bool more = (k0 + BK) < K;
        if (more) load_tile(k0 + BK);

#pragma unroll
        for (int ks = 0; ks < BK; ks += 16) {
            const frag_t a0 = Ops::load_frag(&smem.m.sA[ar + 0][ks + k_sub]);
            const frag_t a1 = Ops::load_frag(&smem.m.sA[ar + 16][ks + k_sub]);
            const frag_t b0 = is_up_w
                ? Ops::load_frag(&smem.m.sU[br + 0][ks + k_sub])
                : Ops::load_frag(&smem.m.sG[br + 0][ks + k_sub]);
            const frag_t b1 = is_up_w
                ? Ops::load_frag(&smem.m.sU[br + 16][ks + k_sub])
                : Ops::load_frag(&smem.m.sG[br + 16][ks + k_sub]);
            acc[0][0] = Ops::mma(a0, b0, acc[0][0]);
            acc[1][0] = Ops::mma(a1, b0, acc[1][0]);
            acc[0][1] = Ops::mma(a0, b1, acc[0][1]);
            acc[1][1] = Ops::mma(a1, b1, acc[1][1]);
        }
        if (more) {
            lds_barrier();
            store_tile();
            lds_barrier();
        }
    }
    lds_barrier();

#pragma unroll
    for (int i = 0; i < 2; ++i) {
#pragma unroll
        for (int j = 0; j < 2; ++j) {
            const int nc = 32 * wn + 16 * j + l16;
#pragma unroll
            for (int e = 0; e < 8; ++e) {
                const int mr = 32 * wm + 16 * i + wmma_d_row(e, hi);
                smem.ep[is_up_w][mr][nc] = acc[i][j][e];
            }
        }
    }
    lds_barrier();

    for (int idx = wave; idx < BM * 2; idx += 8) {
        const int mr = idx >> 1;
        const int m = m0 + mr;
        if (m >= M) continue;
        const int nc = ((idx & 1) << 5) + lane;
        const int n = n0 + nc;
        float v = (n < N) ? (silu_f32(smem.ep[0][mr][nc]) * smem.ep[1][mr][nc]) : 0.0f;
        if (fuse_fwht) {
            v = rq_fwht32_lane(v, lane);
        }
        if (n < N) {
            Y[static_cast<int64_t>(m) * N + n] = v;
        }
    }
#else
    (void)g_hi; (void)g_lo; (void)g_sc; (void)u_hi; (void)u_lo; (void)u_sc;
    (void)X_rot; (void)Y; (void)M; (void)N; (void)K; (void)fuse_fwht;
#endif
}

template <int FMT>
static __device__ __forceinline__ void gemm_rq_gate_up_swiglu_64x64_bk64_impl(
    const uint4* __restrict__ g_pa,
    const uint4* __restrict__ g_pb,
    const uint32_t* __restrict__ g_sa,
    const uint32_t* __restrict__ g_sb,
    const uint4* __restrict__ u_pa,
    const uint4* __restrict__ u_pb,
    const uint32_t* __restrict__ u_sa,
    const uint32_t* __restrict__ u_sb,
    const float* __restrict__ X_rot,
    float* __restrict__ Y,
    int M, int N, int K, int fuse_fwht)
{
#if DUBU_HAS_WMMA
    using Ops = WmmaOps<_Float16>;
    using frag_t = typename Ops::frag_t;

    constexpr int BM = 64, BN = 64, BK = 64, LDK = BK + 8, GM = 8;
    __shared__ union {
        struct {
            _Float16 sA[BM][LDK];
            _Float16 sG[BN][LDK];
            _Float16 sU[BN][LDK];
        } m;
        float ep[2][BM][BN];
    } smem __attribute__((aligned(16)));

    const int tid = static_cast<int>(threadIdx.x);
    const int lane = tid & 31;
    const int wave = tid >> 5;
    const int l16 = lane & 15;
    const int hi = lane >> 4;
    const int k_sub = wmma_k_offset(hi);
    const int is_up_w = wave >> 2;
    const int wm = wave & 1;
    const int wn = (wave >> 1) & 1;

    const int num_m = (M + BM - 1) / BM;
    const int num_n = (N + BN - 1) / BN;
    const int b = static_cast<int>(blockIdx.x);
    const int group = b / (GM * num_n);
    const int first_m = group * GM;
    const int gsize = min(GM, num_m - first_m);
    const int rem = b % (GM * num_n);
    const int m0 = (first_m + rem % gsize) * BM;
    const int n0 = (rem / gsize) * BN;

    const int bpr = K >> 5;
    const int sr = tid >> 3;
    const int sq = tid & 7;
    const bool is_up_ld = (tid >= 128);
    const int t2 = tid & 127;
    // Coalesced Row-Quad mapping: 16 row-quads (64 rows) x 2 blk32 x 4 r_in_q = 128 threads/matrix.
    const int r_in_q = t2 & 3;
    const int bh = (t2 >> 2) & 1;
    const int rq_loc = t2 >> 3;
    const int wr = rq_loc * 4 + r_in_q;
    const int grow = n0 + wr;
    const bool r_valid = (grow < N);
    const int rq = (n0 >> 2) + rq_loc;

    const uint4* my_pa = is_up_ld ? u_pa : g_pa;
    const uint4* my_pb = is_up_ld ? u_pb : g_pb;
    const uint32_t* my_sa = is_up_ld ? u_sa : g_sa;
    const uint32_t* my_sb = is_up_ld ? u_sb : g_sb;

    f32x8_t acc[2][2];
#pragma unroll
    for (int i = 0; i < 2; ++i)
#pragma unroll
        for (int j = 0; j < 2; ++j)
            acc[i][j] = f32x8_t{0, 0, 0, 0, 0, 0, 0, 0};

    uint4 ra0, ra1;
    RqTileRegs<FMT> rb;
    auto load_tile = [&](int k0) {
        ra0 = (m0 + sr < M) ? ld_f32_8_to_f16_u4(X_rot + static_cast<int64_t>(m0 + sr) * K + k0 + 8 * sq) : make_uint4(0, 0, 0, 0);
        ra1 = (m0 + sr + 32 < M) ? ld_f32_8_to_f16_u4(X_rot + static_cast<int64_t>(m0 + sr + 32) * K + k0 + 8 * sq) : make_uint4(0, 0, 0, 0);
        if (r_valid) {
            const int blk = (k0 >> 5) + bh;
            load_rq_blk32_coalesced<FMT>(my_pa, my_pb, my_sa, my_sb, rq, r_in_q, bpr, blk, rb);
        }
    };
    auto store_tile = [&]() {
        *reinterpret_cast<uint4*>(&smem.m.sA[sr][8 * sq]) = ra0;
        *reinterpret_cast<uint4*>(&smem.m.sA[sr + 32][8 * sq]) = ra1;
        _Float16* dst = is_up_ld ? &smem.m.sU[wr][bh * 32] : &smem.m.sG[wr][bh * 32];
        if (r_valid) {
            dequant_rq_regs_to_lds<FMT>(rb, static_cast<uint32_t>(r_in_q * 8), dst);
        } else {
            const uint4 z4 = make_uint4(0, 0, 0, 0);
            *reinterpret_cast<uint4*>(dst) = z4;
            *reinterpret_cast<uint4*>(dst + 8) = z4;
            *reinterpret_cast<uint4*>(dst + 16) = z4;
            *reinterpret_cast<uint4*>(dst + 24) = z4;
        }
    };

    const int ar = 32 * wm + l16;
    const int br = 32 * wn + l16;

    load_tile(0);
    store_tile();
    lds_barrier();

    for (int k0 = 0; k0 < K; k0 += BK) {
        const bool more = (k0 + BK) < K;
        if (more) load_tile(k0 + BK);

#pragma unroll
        for (int ks = 0; ks < BK; ks += 16) {
            const frag_t a0 = Ops::load_frag(&smem.m.sA[ar + 0][ks + k_sub]);
            const frag_t a1 = Ops::load_frag(&smem.m.sA[ar + 16][ks + k_sub]);
            const frag_t b0 = is_up_w
                ? Ops::load_frag(&smem.m.sU[br + 0][ks + k_sub])
                : Ops::load_frag(&smem.m.sG[br + 0][ks + k_sub]);
            const frag_t b1 = is_up_w
                ? Ops::load_frag(&smem.m.sU[br + 16][ks + k_sub])
                : Ops::load_frag(&smem.m.sG[br + 16][ks + k_sub]);
            acc[0][0] = Ops::mma(a0, b0, acc[0][0]);
            acc[1][0] = Ops::mma(a1, b0, acc[1][0]);
            acc[0][1] = Ops::mma(a0, b1, acc[0][1]);
            acc[1][1] = Ops::mma(a1, b1, acc[1][1]);
        }
        if (more) {
            lds_barrier();
            store_tile();
            lds_barrier();
        }
    }
    lds_barrier();

#pragma unroll
    for (int i = 0; i < 2; ++i) {
#pragma unroll
        for (int j = 0; j < 2; ++j) {
            const int nc = 32 * wn + 16 * j + l16;
#pragma unroll
            for (int e = 0; e < 8; ++e) {
                const int mr = 32 * wm + 16 * i + wmma_d_row(e, hi);
                smem.ep[is_up_w][mr][nc] = acc[i][j][e];
            }
        }
    }
    lds_barrier();

    for (int idx = wave; idx < BM * 2; idx += 8) {
        const int mr = idx >> 1;
        const int m = m0 + mr;
        if (m >= M) continue;
        const int nc = ((idx & 1) << 5) + lane;
        const int n = n0 + nc;
        float v = (n < N) ? (silu_f32(smem.ep[0][mr][nc]) * smem.ep[1][mr][nc]) : 0.0f;
        if (fuse_fwht) {
            v = rq_fwht32_lane(v, lane);
        }
        if (n < N) {
            Y[static_cast<int64_t>(m) * N + n] = v;
        }
    }
#else
    (void)g_pa; (void)g_pb; (void)g_sa; (void)g_sb;
    (void)u_pa; (void)u_pb; (void)u_sa; (void)u_sb;
    (void)X_rot; (void)Y; (void)M; (void)N; (void)K; (void)fuse_fwht;
#endif
}

#define DEFINE_RQ_GATE_UP_SWIGLU_64X64(FMT_ID) \
extern "C" __global__ void __launch_bounds__(256, 2) \
gemm_rq_fmt##FMT_ID##_gate_up_swiglu_64x64_bk64( \
    const uint4* __restrict__ g_pa, \
    const uint4* __restrict__ g_pb, \
    const uint32_t* __restrict__ g_sa, \
    const uint32_t* __restrict__ g_sb, \
    const uint4* __restrict__ u_pa, \
    const uint4* __restrict__ u_pb, \
    const uint32_t* __restrict__ u_sa, \
    const uint32_t* __restrict__ u_sb, \
    const float* __restrict__ X_rot, \
    float* __restrict__ Y, \
    int M, int N, int K, int fuse_fwht) { \
    gemm_rq_gate_up_swiglu_64x64_bk64_impl<FMT_ID>(g_pa, g_pb, g_sa, g_sb, u_pa, u_pb, u_sa, u_sb, X_rot, Y, M, N, K, fuse_fwht); \
}

DEFINE_RQ_GATE_UP_SWIGLU_64X64(3)
DEFINE_RQ_GATE_UP_SWIGLU_64X64(4)
#undef DEFINE_RQ_GATE_UP_SWIGLU_64X64

// 13c. High-intensity 128x128x64 Pure-FP16 WMMA GEMMs (pre-converted X_f16 + packed f16x2 dequant).
// Exact zero-spill BM=128, BN=128, BK=64 layout (32 WMMA ops per BK=64 tile) with T1-style
// streaming b0/b1 -> a0..a3 WMMA schedule, interleaved next-tile prefetches, and s_setprio(1).
// For UProg24 when K % 256 == 0 (all Gemma 4 shapes), 17,408 B of otherwise-unused LDS (total
// 54,272 B <= 64 KiB, identical 1 WG/CU occupancy) stages raw BK_SUPER=256 weight blocks via
// 100%-coalesced 64B L1D loads drip-fed one plane-half per BK=64 sub-tile (zero __shfl,
// XOR-swizzled bank-conflict-free LDS, no simultaneous plane_hi/plane_lo L1D set collisions).
extern "C" __global__ void __launch_bounds__(256)
gemm_uprog24_128x128_bk64(
    const uint32_t* __restrict__ plane_hi,
    const uint32_t* __restrict__ plane_lo,
    const uint32_t* __restrict__ scales,
    const _Float16* __restrict__ X_f16,
    float* __restrict__ Y,
    int M, int N, int K, int ldx)
{
#if DUBU_HAS_WMMA
    using Ops = WmmaOps<_Float16>;
    using frag_t = typename Ops::frag_t;

    constexpr int BM = 128, BN = 128, BK = 64, LDK = BK + 8, GM = 8;
    __shared__ _Float16 sA[BM][LDK] __attribute__((aligned(16)));
    __shared__ _Float16 sB[BN][LDK] __attribute__((aligned(16)));
    __shared__ uint32_t sPhi[BN][16] __attribute__((aligned(16)));
    __shared__ uint32_t sPlo[BN][16] __attribute__((aligned(16)));
    __shared__ uint32_t sSc[BN / 4][8] __attribute__((aligned(16)));

    const int tid = static_cast<int>(threadIdx.x);
    const int lane = tid & 31;
    const int wave = tid >> 5;
    const int l16 = lane & 15;
    const int hi = lane >> 4;
    const int k_sub = wmma_k_offset(hi);
    const int wm = wave & 1;
    const int wn = wave >> 1;

    const int num_m = (M + BM - 1) / BM;
    const int num_n = (N + BN - 1) / BN;
    const int b = static_cast<int>(blockIdx.x);
    const int group = b / (GM * num_n);
    const int first_m = group * GM;
    const int gsize = min(GM, num_m - first_m);
    const int rem = b % (GM * num_n);
    const int m0 = (first_m + rem % gsize) * BM;
    const int n0 = (rem / gsize) * BN;

    const int bpr = K >> 5;
    const int sr = tid >> 3;
    const int sq = tid & 7;
    const int wr = tid >> 1;
    const int bh = tid & 1;
    const int grow = n0 + wr;
    const bool r_valid = (grow < N);
    const int rq = grow >> 2;
    const uint32_t s_sh = static_cast<uint32_t>((grow & 3) * 8);

    auto ldA = [&](int k0, int r) -> uint4 {
        const int row = m0 + r;
        if (row < M) return *reinterpret_cast<const uint4*>(X_f16 + static_cast<int64_t>(row) * ldx + k0 + 8 * sq);
        return make_uint4(0u, 0u, 0u, 0u);
    };

    f32x8_t acc[4][2];
#pragma unroll
    for (int i = 0; i < 4; ++i)
#pragma unroll
        for (int j = 0; j < 2; ++j)
            acc[i][j] = f32x8_t{0, 0, 0, 0, 0, 0, 0, 0};

    const int ar = 64 * wm + l16;
    const int br = 32 * wn + l16;

    if ((K & 255) == 0) {
        // 4-way 64B-coalesced LDS-staged BK_SUPER=256 fast path.
        const int num_super = K >> 8;
        int s_idx = ((n0 >> 7) * 5) % num_super;

        // Global weight loader mapping: 64 rows x 4 uint4 (64B = 1 full L1D line/row), 2 row halves.
        const int r_ld = tid >> 2;  // 0..63
        const int c4 = tid & 3;     // 0..3 (each uint4 = 4 u32 = 2 blk32 = 1 BK=64 sub-tile)
        const int gr0 = n0 + r_ld;
        const int gr1 = n0 + r_ld + 64;
        const bool v0 = (gr0 < N);
        const bool v1 = (gr1 < N);
        const int col_swz = (c4 ^ (r_ld & 3)) << 2;

        // Scales loader mapping: 32 row-quads x 8 blk32 = 256 u32 (1 u32/thread).
        const int sc_rq = tid >> 3;
        const int sc_b = tid & 7;
        const int grq = (n0 >> 2) + sc_rq;
        const bool sc_valid = (n0 + sc_rq * 4) < N;

        uint4 ra0, ra1, ra2, ra3;
        uint4 pref_hi0 = make_uint4(0u, 0u, 0u, 0u);
        uint4 pref_hi1 = make_uint4(0u, 0u, 0u, 0u);
        uint4 pref_lo0 = make_uint4(0u, 0u, 0u, 0u);
        uint4 pref_lo1 = make_uint4(0u, 0u, 0u, 0u);
        uint32_t pref_sc = 0u;

        auto ld_hi = [&](int s_i, int gr, bool valid) -> uint4 {
            if (!valid) return make_uint4(0u, 0u, 0u, 0u);
            const size_t off = static_cast<size_t>(gr * bpr + (s_i << 3)) * 2u + static_cast<size_t>(c4 << 2);
            return *reinterpret_cast<const uint4*>(plane_hi + off);
        };
        auto ld_lo = [&](int s_i, int gr, bool valid) -> uint4 {
            if (!valid) return make_uint4(0u, 0u, 0u, 0u);
            const size_t off = static_cast<size_t>(gr * bpr + (s_i << 3)) * 2u + static_cast<size_t>(c4 << 2);
            return *reinterpret_cast<const uint4*>(plane_lo + off);
        };
        auto ld_sc = [&](int s_i) -> uint32_t {
            if (!sc_valid) return 0u;
            return scales[static_cast<size_t>(grq * bpr + (s_i << 3) + sc_b)];
        };
        auto commit_super_lds = [&]() {
            *reinterpret_cast<uint4*>(&sPhi[r_ld][col_swz]) = pref_hi0;
            *reinterpret_cast<uint4*>(&sPhi[r_ld + 64][col_swz]) = pref_hi1;
            *reinterpret_cast<uint4*>(&sPlo[r_ld][col_swz]) = pref_lo0;
            *reinterpret_cast<uint4*>(&sPlo[r_ld + 64][col_swz]) = pref_lo1;
            sSc[sc_rq][sc_b] = pref_sc;
        };
        auto store_a_and_dequant_b = [&](int sub) {
            *reinterpret_cast<uint4*>(&sA[sr][8 * sq]) = ra0;
            *reinterpret_cast<uint4*>(&sA[sr + 32][8 * sq]) = ra1;
            *reinterpret_cast<uint4*>(&sA[sr + 64][8 * sq]) = ra2;
            *reinterpret_cast<uint4*>(&sA[sr + 96][8 * sq]) = ra3;
            if (r_valid) {
                const int base_u32 = ((sub ^ (wr & 3)) << 2) + bh * 2;
                const uint2 phi = *reinterpret_cast<const uint2*>(&sPhi[wr][base_u32]);
                const uint2 plo = *reinterpret_cast<const uint2*>(&sPlo[wr][base_u32]);
                const uint32_t sw = sSc[wr >> 2][sub * 2 + bh];
                dequant_uprog24_regs_to_lds_pk(phi.x, phi.y, plo.x, plo.y, unpack_ue5m3_f32(sw >> s_sh), &sB[wr][bh * 32]);
            } else {
                const uint4 z4 = make_uint4(0u, 0u, 0u, 0u);
                *reinterpret_cast<uint4*>(&sB[wr][bh * 32]) = z4;
                *reinterpret_cast<uint4*>(&sB[wr][bh * 32 + 8]) = z4;
                *reinterpret_cast<uint4*>(&sB[wr][bh * 32 + 16]) = z4;
                *reinterpret_cast<uint4*>(&sB[wr][bh * 32 + 24]) = z4;
            }
        };

        // Prologue: stage super-tile 0 into sPhi/sPlo/sSc, then populate sA/sB for sub=0.
        ra0 = ldA(s_idx << 8, sr);
        ra1 = ldA(s_idx << 8, sr + 32);
        ra2 = ldA(s_idx << 8, sr + 64);
        ra3 = ldA(s_idx << 8, sr + 96);
        pref_hi0 = ld_hi(s_idx, gr0, v0);
        pref_hi1 = ld_hi(s_idx, gr1, v1);
        pref_lo0 = ld_lo(s_idx, gr0, v0);
        pref_lo1 = ld_lo(s_idx, gr1, v1);
        pref_sc = ld_sc(s_idx);
        commit_super_lds();
        lds_barrier();
        store_a_and_dequant_b(0);
        lds_barrier();

        for (int s_step = 0; s_step < num_super; ++s_step) {
            const int k_base = s_idx << 8;
            int next_s = s_idx + 1;
            if (next_s == num_super) next_s = 0;
            const bool has_next_super = (s_step + 1) < num_super;

#if DUBU_CLANG_PRE_23
#pragma clang loop unroll(disable)
#else
#pragma unroll
#endif
            for (int sub = 0; sub < 4; ++sub) {
                const bool need_next_a = (sub < 3) || has_next_super;
                const int next_ka = (sub < 3) ? (k_base + (sub + 1) * BK) : (next_s << 8);
                DUBU_T1_SETPRIO_HIGH();
#if DUBU_CLANG_PRE_23
#pragma clang loop unroll(disable)
#else
#pragma unroll
#endif
                for (int ks = 0; ks < BK; ks += 16) {
                    const frag_t b0 = Ops::load_frag(&sB[br + 0][ks + k_sub]);
                    const frag_t b1 = Ops::load_frag(&sB[br + 16][ks + k_sub]);

                    const frag_t a0 = Ops::load_frag(&sA[ar + 0][ks + k_sub]);
                    acc[0][0] = Ops::mma(a0, b0, acc[0][0]);
                    acc[0][1] = Ops::mma(a0, b1, acc[0][1]);
                    if (need_next_a) {
                        if (ks == 0) {
                            ra0 = ldA(next_ka, sr);
                            if (has_next_super) {
                                if (sub == 0) pref_hi0 = ld_hi(next_s, gr0, v0);
                                else if (sub == 1) pref_lo0 = ld_lo(next_s, gr0, v0);
                                else if (sub == 2) pref_hi1 = ld_hi(next_s, gr1, v1);
                                else {
                                    pref_lo1 = ld_lo(next_s, gr1, v1);
                                    pref_sc = ld_sc(next_s);
                                }
                            }
                        } else if (ks == 16) {
                            ra1 = ldA(next_ka, sr + 32);
                        } else if (ks == 32) {
                            ra2 = ldA(next_ka, sr + 64);
                        } else {
                            ra3 = ldA(next_ka, sr + 96);
                        }
                    }

                    const frag_t a1 = Ops::load_frag(&sA[ar + 16][ks + k_sub]);
                    acc[1][0] = Ops::mma(a1, b0, acc[1][0]);
                    acc[1][1] = Ops::mma(a1, b1, acc[1][1]);

                    const frag_t a2 = Ops::load_frag(&sA[ar + 32][ks + k_sub]);
                    acc[2][0] = Ops::mma(a2, b0, acc[2][0]);
                    acc[2][1] = Ops::mma(a2, b1, acc[2][1]);

                    const frag_t a3 = Ops::load_frag(&sA[ar + 48][ks + k_sub]);
                    acc[3][0] = Ops::mma(a3, b0, acc[3][0]);
                    acc[3][1] = Ops::mma(a3, b1, acc[3][1]);
                }
                DUBU_T1_SETPRIO_LOW();
                if (sub < 3) {
                    lds_barrier();
                    store_a_and_dequant_b(sub + 1);
                    lds_barrier();
                } else if (has_next_super) {
                    // Safe to overwrite sPhi/sPlo/sSc here: sub=2's trailing lds_barrier
                    // already retired all sPhi/sPlo/sSc reads for the current super-tile.
                    commit_super_lds();
                    lds_barrier();
                    store_a_and_dequant_b(0);
                    lds_barrier();
                }
            }
            s_idx = next_s;
        }
    } else {
        uint4 ra0, ra1, ra2, ra3;
        uint32_t ph0 = 0u, ph1 = 0u, pl0 = 0u, pl1 = 0u;
        float sc_b = 0.0f;
        auto load_b = [&](int k0) {
            if (r_valid) {
                const int blk = (k0 >> 5) + bh;
                sc_b = unpack_ue5m3_f32(scales[static_cast<size_t>(rq * bpr + blk)] >> s_sh);
                const size_t off = static_cast<size_t>(grow * bpr + blk) * 2u;
                const uint2 phi = *reinterpret_cast<const uint2*>(plane_hi + off);
                const uint2 plo = *reinterpret_cast<const uint2*>(plane_lo + off);
                ph0 = phi.x;
                ph1 = phi.y;
                pl0 = plo.x;
                pl1 = plo.y;
            }
        };
        auto store_tile = [&]() {
            *reinterpret_cast<uint4*>(&sA[sr][8 * sq]) = ra0;
            *reinterpret_cast<uint4*>(&sA[sr + 32][8 * sq]) = ra1;
            *reinterpret_cast<uint4*>(&sA[sr + 64][8 * sq]) = ra2;
            *reinterpret_cast<uint4*>(&sA[sr + 96][8 * sq]) = ra3;
            if (r_valid) {
                dequant_uprog24_regs_to_lds_pk(ph0, ph1, pl0, pl1, sc_b, &sB[wr][bh * 32]);
            } else {
                const uint4 z4 = make_uint4(0u, 0u, 0u, 0u);
                *reinterpret_cast<uint4*>(&sB[wr][bh * 32]) = z4;
                *reinterpret_cast<uint4*>(&sB[wr][bh * 32 + 8]) = z4;
                *reinterpret_cast<uint4*>(&sB[wr][bh * 32 + 16]) = z4;
                *reinterpret_cast<uint4*>(&sB[wr][bh * 32 + 24]) = z4;
            }
        };

        const int num_k = K >> 6;
        int k_idx = ((n0 >> 7) * 5) % num_k;
        ra0 = ldA(k_idx << 6, sr);
        ra1 = ldA(k_idx << 6, sr + 32);
        ra2 = ldA(k_idx << 6, sr + 64);
        ra3 = ldA(k_idx << 6, sr + 96);
        load_b(k_idx << 6);
        store_tile();
        lds_barrier();

        for (int step = 0; step < num_k; ++step) {
            const bool more = (step + 1) < num_k;
            int kn = 0;
            if (more) {
                if (++k_idx == num_k) k_idx = 0;
                kn = k_idx << 6;
            }

            DUBU_T1_SETPRIO_HIGH();
#if DUBU_CLANG_PRE_23
#pragma clang loop unroll(disable)
#else
#pragma unroll
#endif
            for (int ks = 0; ks < BK; ks += 16) {
                const frag_t b0 = Ops::load_frag(&sB[br + 0][ks + k_sub]);
                const frag_t b1 = Ops::load_frag(&sB[br + 16][ks + k_sub]);

                const frag_t a0 = Ops::load_frag(&sA[ar + 0][ks + k_sub]);
                acc[0][0] = Ops::mma(a0, b0, acc[0][0]);
                acc[0][1] = Ops::mma(a0, b1, acc[0][1]);
                if (more) {
                    if (ks == 0) { ra0 = ldA(kn, sr); load_b(kn); }
                    else if (ks == 16) { ra1 = ldA(kn, sr + 32); }
                    else if (ks == 32) { ra2 = ldA(kn, sr + 64); }
                    else { ra3 = ldA(kn, sr + 96); }
                }

                const frag_t a1 = Ops::load_frag(&sA[ar + 16][ks + k_sub]);
                acc[1][0] = Ops::mma(a1, b0, acc[1][0]);
                acc[1][1] = Ops::mma(a1, b1, acc[1][1]);

                const frag_t a2 = Ops::load_frag(&sA[ar + 32][ks + k_sub]);
                acc[2][0] = Ops::mma(a2, b0, acc[2][0]);
                acc[2][1] = Ops::mma(a2, b1, acc[2][1]);

                const frag_t a3 = Ops::load_frag(&sA[ar + 48][ks + k_sub]);
                acc[3][0] = Ops::mma(a3, b0, acc[3][0]);
                acc[3][1] = Ops::mma(a3, b1, acc[3][1]);
            }
            DUBU_T1_SETPRIO_LOW();
            if (more) {
                lds_barrier();
                store_tile();
                lds_barrier();
            }
        }
    }

#pragma unroll
    for (int i = 0; i < 4; ++i) {
#pragma unroll
        for (int j = 0; j < 2; ++j) {
            const int n = n0 + 32 * wn + 16 * j + l16;
            if (n >= N) continue;
#pragma unroll
            for (int e = 0; e < 8; ++e) {
                const int m = m0 + 64 * wm + 16 * i + wmma_d_row(e, hi);
                if (m < M) {
                    Y[static_cast<int64_t>(m) * N + n] = acc[i][j][e];
                }
            }
        }
    }
#else
    (void)plane_hi; (void)plane_lo; (void)scales; (void)X_f16; (void)Y; (void)M; (void)N; (void)K; (void)ldx;
#endif
}

template <int FMT>
static __device__ __forceinline__ void gemm_rq_128x128_bk64_impl(
    const uint4* __restrict__ pa,
    const uint4* __restrict__ pb,
    const uint32_t* __restrict__ scales_a,
    const uint32_t* __restrict__ scales_b,
    const _Float16* __restrict__ X_f16,
    float* __restrict__ Y,
    int M, int N, int K, int ldx)
{
#if DUBU_HAS_WMMA
    using Ops = WmmaOps<_Float16>;
    using frag_t = typename Ops::frag_t;

    constexpr int BM = 128, BN = 128, BK = 64, LDK = BK + 8, GM = 8;
    __shared__ _Float16 sA[BM][LDK] __attribute__((aligned(16)));
    __shared__ _Float16 sB[BN][LDK] __attribute__((aligned(16)));

    const int tid = static_cast<int>(threadIdx.x);
    const int lane = tid & 31;
    const int wave = tid >> 5;
    const int l16 = lane & 15;
    const int hi = lane >> 4;
    const int k_sub = wmma_k_offset(hi);
    const int wm = wave & 1;
    const int wn = wave >> 1;

    const int num_m = (M + BM - 1) / BM;
    const int num_n = (N + BN - 1) / BN;
    const int b = static_cast<int>(blockIdx.x);
    const int group = b / (GM * num_n);
    const int first_m = group * GM;
    const int gsize = min(GM, num_m - first_m);
    const int rem = b % (GM * num_n);
    const int m0 = (first_m + rem % gsize) * BM;
    const int n0 = (rem / gsize) * BN;

    const int bpr = K >> 5;
    const int sr = tid >> 3;
    const int sq = tid & 7;
    const int r_in_q = tid & 3;
    const int bh = (tid >> 2) & 1;
    const int rq_loc = tid >> 3;
    const int wr = rq_loc * 4 + r_in_q;
    const int grow = n0 + wr;
    const bool r_valid = (grow < N);
    const int rq = (n0 >> 2) + rq_loc;

    auto ldA = [&](int k0, int r) -> uint4 {
        const int row = m0 + r;
        if (row < M) return *reinterpret_cast<const uint4*>(X_f16 + static_cast<int64_t>(row) * ldx + k0 + 8 * sq);
        return make_uint4(0u, 0u, 0u, 0u);
    };

    uint4 ra0, ra1, ra2, ra3;
    RqTileRegs<FMT> rb;
    auto load_b = [&](int k0) {
        if (r_valid) {
            const int blk = (k0 >> 5) + bh;
            load_rq_blk32_coalesced<FMT>(pa, pb, scales_a, scales_b, rq, r_in_q, bpr, blk, rb);
        }
    };
    auto store_tile = [&]() {
        *reinterpret_cast<uint4*>(&sA[sr][8 * sq]) = ra0;
        *reinterpret_cast<uint4*>(&sA[sr + 32][8 * sq]) = ra1;
        *reinterpret_cast<uint4*>(&sA[sr + 64][8 * sq]) = ra2;
        *reinterpret_cast<uint4*>(&sA[sr + 96][8 * sq]) = ra3;
        if (r_valid) {
            dequant_rq_regs_to_lds<FMT>(rb, static_cast<uint32_t>(r_in_q * 8), &sB[wr][bh * 32]);
        } else {
            const uint4 z4 = make_uint4(0u, 0u, 0u, 0u);
            *reinterpret_cast<uint4*>(&sB[wr][bh * 32]) = z4;
            *reinterpret_cast<uint4*>(&sB[wr][bh * 32 + 8]) = z4;
            *reinterpret_cast<uint4*>(&sB[wr][bh * 32 + 16]) = z4;
            *reinterpret_cast<uint4*>(&sB[wr][bh * 32 + 24]) = z4;
        }
    };

    f32x8_t acc[4][2];
#pragma unroll
    for (int i = 0; i < 4; ++i)
#pragma unroll
        for (int j = 0; j < 2; ++j)
            acc[i][j] = f32x8_t{0, 0, 0, 0, 0, 0, 0, 0};

    const int num_k = K >> 6;
    int k_idx = ((n0 >> 7) * 5) % num_k;
    ra0 = ldA(k_idx << 6, sr);
    ra1 = ldA(k_idx << 6, sr + 32);
    ra2 = ldA(k_idx << 6, sr + 64);
    ra3 = ldA(k_idx << 6, sr + 96);
    load_b(k_idx << 6);
    store_tile();
    lds_barrier();

    const int ar = 64 * wm + l16;
    const int br = 32 * wn + l16;

    for (int step = 0; step < num_k; ++step) {
        const bool more = (step + 1) < num_k;
        int kn = 0;
        if (more) {
            if (++k_idx == num_k) k_idx = 0;
            kn = k_idx << 6;
        }

        DUBU_T1_SETPRIO_HIGH();
#if DUBU_CLANG_PRE_23
#pragma clang loop unroll(disable)
#else
#pragma unroll
#endif
        for (int ks = 0; ks < BK; ks += 16) {
            const frag_t b0 = Ops::load_frag(&sB[br + 0][ks + k_sub]);
            const frag_t b1 = Ops::load_frag(&sB[br + 16][ks + k_sub]);

            const frag_t a0 = Ops::load_frag(&sA[ar + 0][ks + k_sub]);
            acc[0][0] = Ops::mma(a0, b0, acc[0][0]);
            acc[0][1] = Ops::mma(a0, b1, acc[0][1]);
            if (more) {
                if (ks == 0) { ra0 = ldA(kn, sr); load_b(kn); }
                else if (ks == 16) { ra1 = ldA(kn, sr + 32); }
                else if (ks == 32) { ra2 = ldA(kn, sr + 64); }
                else { ra3 = ldA(kn, sr + 96); }
            }

            const frag_t a1 = Ops::load_frag(&sA[ar + 16][ks + k_sub]);
            acc[1][0] = Ops::mma(a1, b0, acc[1][0]);
            acc[1][1] = Ops::mma(a1, b1, acc[1][1]);

            const frag_t a2 = Ops::load_frag(&sA[ar + 32][ks + k_sub]);
            acc[2][0] = Ops::mma(a2, b0, acc[2][0]);
            acc[2][1] = Ops::mma(a2, b1, acc[2][1]);

            const frag_t a3 = Ops::load_frag(&sA[ar + 48][ks + k_sub]);
            acc[3][0] = Ops::mma(a3, b0, acc[3][0]);
            acc[3][1] = Ops::mma(a3, b1, acc[3][1]);
        }
        DUBU_T1_SETPRIO_LOW();
        if (more) {
            lds_barrier();
            store_tile();
            lds_barrier();
        }
    }

#pragma unroll
    for (int i = 0; i < 4; ++i) {
#pragma unroll
        for (int j = 0; j < 2; ++j) {
            const int n = n0 + 32 * wn + 16 * j + l16;
            if (n >= N) continue;
#pragma unroll
            for (int e = 0; e < 8; ++e) {
                const int m = m0 + 64 * wm + 16 * i + wmma_d_row(e, hi);
                if (m < M) {
                    Y[static_cast<int64_t>(m) * N + n] = acc[i][j][e];
                }
            }
        }
    }
#else
    (void)pa; (void)pb; (void)scales_a; (void)scales_b;
    (void)X_f16; (void)Y; (void)M; (void)N; (void)K; (void)ldx;
#endif
}

#define DEFINE_RQ_128X128_KERNEL(FMT_ID) \
extern "C" __global__ void __launch_bounds__(256) \
gemm_rq_fmt##FMT_ID##_128x128_bk64( \
    const uint4* __restrict__ pa, \
    const uint4* __restrict__ pb, \
    const uint32_t* __restrict__ scales_a, \
    const uint32_t* __restrict__ scales_b, \
    const _Float16* __restrict__ X_f16, \
    float* __restrict__ Y, \
    int M, int N, int K, int ldx) { \
    gemm_rq_128x128_bk64_impl<FMT_ID>(pa, pb, scales_a, scales_b, X_f16, Y, M, N, K, ldx); \
}

DEFINE_RQ_128X128_KERNEL(1)
DEFINE_RQ_128X128_KERNEL(3)
DEFINE_RQ_128X128_KERNEL(4)
DEFINE_RQ_128X128_KERNEL(5)
#undef DEFINE_RQ_128X128_KERNEL

// High-occupancy thread-per-row DQ3X (U_SPQ3_LDLQ) rotated BF16 outlier rescue adder consuming
// pre-packed X_f16 directly (2x smaller L1D footprint vs f32, 3 WGs/CU, zero x_rot f32 write).
extern "C" __global__ void __launch_bounds__(256)
uspq3_outlier_add_f16_w32(
    const uint32_t* __restrict__ outliers,
    const _Float16* __restrict__ x_f16,
    float* __restrict__ out,
    int rows, int cols, int ldx, int batch)
{
    __shared__ uint32_t s_ol[256][17];
    const int tid = static_cast<int>(threadIdx.x);
    const int r0 = static_cast<int>(blockIdx.x) * 256;
    const int row = r0 + tid;
    const int tok_start = static_cast<int>(blockIdx.y) * 32;
    const int tok_end = (tok_start + 32 < batch) ? (tok_start + 32) : batch;

    const bool ol_aligned = (reinterpret_cast<uint64_t>(outliers) & 15u) == 0u;
#pragma unroll
    for (int c = 0; c < 4; ++c) {
        const int idx4 = c * 256 + tid;
        const int r_loc = idx4 >> 2;
        const int q_loc = idx4 & 3;
        const int g_row = r0 + r_loc;
        if (g_row < rows) {
            const uint32_t* src = outliers + static_cast<size_t>(g_row) * 16u + static_cast<size_t>(q_loc * 4);
            if (ol_aligned) {
                const uint4 v = *reinterpret_cast<const uint4*>(src);
                s_ol[r_loc][q_loc * 4 + 0] = v.x;
                s_ol[r_loc][q_loc * 4 + 1] = v.y;
                s_ol[r_loc][q_loc * 4 + 2] = v.z;
                s_ol[r_loc][q_loc * 4 + 3] = v.w;
            } else {
                s_ol[r_loc][q_loc * 4 + 0] = src[0];
                s_ol[r_loc][q_loc * 4 + 1] = src[1];
                s_ol[r_loc][q_loc * 4 + 2] = src[2];
                s_ol[r_loc][q_loc * 4 + 3] = src[3];
            }
        }
    }
    __syncthreads();

    if (row >= rows) return;

    uint32_t raw[16];
#pragma unroll
    for (int k = 0; k < 16; ++k) {
        raw[k] = s_ol[tid][k];
    }

    for (int tok = tok_start; tok < tok_end; ++tok) {
        const _Float16* xr = x_f16 + static_cast<size_t>(tok) * static_cast<size_t>(ldx);
        float sum = 0.0f;
#pragma unroll
        for (int k = 0; k < 16; ++k) {
            const uint32_t entry = raw[k];
            const int col = static_cast<int>(entry & 0xFFFFu);
            const float delta = __uint_as_float(entry & 0xFFFF0000u);
            if (col < cols && delta != 0.0f) {
                sum = fmaf(delta, static_cast<float>(xr[col]), sum);
            }
        }
        out[static_cast<size_t>(tok) * static_cast<size_t>(rows) + static_cast<size_t>(row)] += sum;
    }
}

// Fused Wave32 Block-32 FWHT + f32->f16 pack (8 waves/WG = 8 blocks of 32).
// Supports optional padded row stride `ldx` (>= cols, multiple of 32) to break power-of-2 L1D conflicts.
// When write_rot != 0, also writes rotated f32 to `dst_rot` (stride `cols`).
extern "C" __global__ void __launch_bounds__(256)
fwht32_f32_to_f16_w32(
    const float* __restrict__ src,
    uint32_t* __restrict__ dst_f16_u32,
    float* dst_rot,
    int total_blocks,
    int bpr,
    int ldx_u32,
    int write_rot)
{
    const int tid = static_cast<int>(threadIdx.x);
    const int lane = tid & 31;
    const int wave = tid >> 5;
    const int b = static_cast<int>(blockIdx.x) * 8 + wave;
    if (b >= total_blocks) return;
    const size_t idx = static_cast<size_t>(b) * 32u + static_cast<size_t>(lane);
    float v = rq_fwht32_lane(src[idx], lane);
    if (write_rot) {
        dst_rot[idx] = v;
    }
    const uint32_t h0 = static_cast<uint32_t>(__builtin_bit_cast(uint16_t, static_cast<_Float16>(v)));
    const uint32_t h1 = __shfl_xor(h0, 1, 32);
    if ((lane & 1) == 0) {
        const size_t dst_off = (ldx_u32 == bpr * 16)
            ? (static_cast<size_t>(b) * 16u + static_cast<size_t>(lane >> 1))
            : (static_cast<size_t>(b / bpr) * static_cast<size_t>(ldx_u32)
                + static_cast<size_t>(b % bpr) * 16u + static_cast<size_t>(lane >> 1));
        dst_f16_u32[dst_off] = h0 | (h1 << 16);
    }
}

// Fused Wave32 GeGLU + Block-32 FWHT + f32->f16 pack (8 waves/WG = 8 blocks of 32).
// Eliminates intermediate gate write + fwht pass + f32->f16 conversion before FFN down GEMM.
// When write_rot != 0, writes rotated f32 back into `gate` in-place (lockstep per-wave, race-free).
extern "C" __global__ void __launch_bounds__(256)
geglu_fwht32_f32_to_f16_w32(
    float* gate,
    const float* __restrict__ up,
    uint32_t* __restrict__ dst_f16_u32,
    int total_blocks,
    int bpr,
    int ldx_u32,
    int write_rot)
{
    const int tid = static_cast<int>(threadIdx.x);
    const int lane = tid & 31;
    const int wave = tid >> 5;
    const int b = static_cast<int>(blockIdx.x) * 8 + wave;
    if (b >= total_blocks) return;
    const size_t idx = static_cast<size_t>(b) * 32u + static_cast<size_t>(lane);
    float v = rq_fwht32_lane(gelu_tanh_f32(gate[idx]) * up[idx], lane);
    if (write_rot) {
        gate[idx] = v;
    }
    const uint32_t h0 = static_cast<uint32_t>(__builtin_bit_cast(uint16_t, static_cast<_Float16>(v)));
    const uint32_t h1 = __shfl_xor(h0, 1, 32);
    if ((lane & 1) == 0) {
        const size_t dst_off = (ldx_u32 == bpr * 16)
            ? (static_cast<size_t>(b) * 16u + static_cast<size_t>(lane >> 1))
            : (static_cast<size_t>(b / bpr) * static_cast<size_t>(ldx_u32)
                + static_cast<size_t>(b % bpr) * 16u + static_cast<size_t>(lane >> 1));
        dst_f16_u32[dst_off] = h0 | (h1 << 16);
    }
}

// Phase 2: Zero-LDS Causal Paged FlashAttention-2 Prefill (D = 64, 128, 256, 512)

__device__ __forceinline__ float read_paged_kv_f32(
