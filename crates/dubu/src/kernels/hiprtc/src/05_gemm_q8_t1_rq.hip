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
#if DUBU_WMMA_GFX11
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
            qa = *reinterpret_cast<const uint4*>(qi);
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
                const int koff = b_sub * 32 + sub * 16;
                const i8x16_t a0 = load_i8_16(&sA[ar + 0][koff]);
                const i8x16_t a1 = load_i8_16(&sA[ar + 16][koff]);
                const i8x16_t b0 = load_i8_16(&sB[br + 0][koff]);
                const i8x16_t b1 = load_i8_16(&sB[br + 16][koff]);
                iacc00 = __builtin_amdgcn_wmma_i32_16x16x16_iu8_w32(true, a0, true, b0, iacc00, false);
                iacc10 = __builtin_amdgcn_wmma_i32_16x16x16_iu8_w32(true, a1, true, b0, iacc10, false);
                iacc01 = __builtin_amdgcn_wmma_i32_16x16x16_iu8_w32(true, a0, true, b1, iacc01, false);
                iacc11 = __builtin_amdgcn_wmma_i32_16x16x16_iu8_w32(true, a1, true, b1, iacc11, false);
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

// RASTER: 0 = dense GroupSize=8 M-group swizzle, 1 = row-innermost (MoE).
// XMODE: 0 = f32 X -> f16 (x_scale * x then f16 cast, same rounding order as CubeCL f16 WMMA),
//        1 = prequantized Q8_1 X (x_q8_qs/x_q8_scales, dequant f32 q*d -> f16).
// SPLIT: false = full K [0, K); true = baseline split-K partial over [k_begin, k_end)
//        written to Y + split_id * M * N (the reduce_gemm_ksplit partial layout).
template <int RASTER, int XMODE, bool SPLIT>
static __device__ __forceinline__ void t1_gemm_q8_128x128_bk64_impl(
    const float* __restrict__ X,
    const uint32_t* __restrict__ x_q8_qs,
    const float* __restrict__ x_q8_scales,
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
#if DUBU_WMMA_GFX11
    constexpr int BM = 128, BN = 128, BK = 64, LDK = BK + 8, GM = 8;
    constexpr int WM_TILES = 4, WN_TILES = 2;
    static_assert(BM == 128 && BN == 128 && BK == 64, "T1 gfx11 fallback tile is 128x128x64");
    using Ops = WmmaOps<_Float16>;
    using frag_t = f16x16_t;
    // Full-K kernels pass k_begin = 0, k_end = K, split_id = 0 and fold all three away.
    // Split-K rebases the global pointers to k_begin and runs a local zero-based k0 over
    // [0, k_len) so the K loop keeps the full-K affine structure and instruction schedule
    // (clang otherwise regresses the loop from 370 to 407 instr / 28 vs 17 waitcnt).
    const int k_len = SPLIT ? (k_end - k_begin) : K;
    const float* __restrict__ Xb = SPLIT ? (X + k_begin) : X;
    const uint32_t* __restrict__ xq_qsb =
        (SPLIT && XMODE == 1) ? (x_q8_qs + (k_begin >> 2)) : x_q8_qs;
    const float* __restrict__ xq_scalesb =
        (SPLIT && XMODE == 1) ? (x_q8_scales + (k_begin >> 5)) : x_q8_scales;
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
    const int wm = wave & 1;    // 2 waves along M (64 rows each)
    const int wn = wave >> 1;   // 4 waves along N (32 cols each)

    const int num_m = (M + BM - 1) / BM;
    const int num_n = (N + BN - 1) / BN;
    const int b = static_cast<int>(blockIdx.x);
    int mt, nt;
    if (RASTER == 0) {
        const int group = b / (GM * num_n);
        const int first_m = group * GM;
        const int gsize = min(GM, num_m - first_m);
        const int rem = b % (GM * num_n);
        mt = first_m + (rem % gsize);
        nt = rem / gsize;
    } else {
        mt = b % num_m;
        nt = b / num_m;
    }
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
    uint4 ra0, ra1, ra2, ra3;  // XMODE == 0: staged f16 f32->f16 rows
    uint4 xa_lo, xa_hi;        // XMODE == 1: one Q8_1 block per thread (2 x uint4)
    float xd = 0.0f;
    const int x_row = tid >> 1;  // 0..127
    const int x_blk_in = tid & 1;  // 0..1 (which 32-block of BK=64)
    const int bpr = K >> 5;
    // Branchless: clamp row to M-1 and zero the per-load scale for padded rows.
    auto ldx = [&](int k0, int r) -> uint4 {
        const int grow = m0 + r;
        const int gc = min(grow, M - 1);
        const float sc = (grow < M) ? x_scale : 0.0f;
        return ld_f32_8_to_f16_u4_scaled(Xb + gc * K + k0 + k_chunk, sc);
    };
    auto ldx_blk = [&](int k0, uint4& lo, uint4& hi_v, float& d) {
        const int grow = m0 + x_row;
        const int gc = min(grow, M - 1);
        const int xblk = (k0 >> 5) + x_blk_in;
        const int off = (gc * bpr + xblk) * 8;
        lo = *reinterpret_cast<const uint4*>(xq_qsb + off);
        hi_v = *reinterpret_cast<const uint4*>(xq_qsb + off + 4);
        const float d_raw = xq_scalesb[gc * bpr + xblk];
        d = (grow < M) ? d_raw : 0.0f;
    };
    auto store_x = [&]() {
        if constexpr (XMODE == 0) {
            *reinterpret_cast<uint4*>(&sA[sr + 0][k_chunk]) = ra0;
            *reinterpret_cast<uint4*>(&sA[sr + 32][k_chunk]) = ra1;
            *reinterpret_cast<uint4*>(&sA[sr + 64][k_chunk]) = ra2;
            *reinterpret_cast<uint4*>(&sA[sr + 96][k_chunk]) = ra3;
        } else {
            const int col = x_blk_in * 32;
            *reinterpret_cast<uint4*>(&sA[x_row][col + 0]) =
                dequant_q8_8_to_u4_f32d(make_uint2(xa_lo.x, xa_lo.y), xd);
            *reinterpret_cast<uint4*>(&sA[x_row][col + 8]) =
                dequant_q8_8_to_u4_f32d(make_uint2(xa_lo.z, xa_lo.w), xd);
            *reinterpret_cast<uint4*>(&sA[x_row][col + 16]) =
                dequant_q8_8_to_u4_f32d(make_uint2(xa_hi.x, xa_hi.y), xd);
            *reinterpret_cast<uint4*>(&sA[x_row][col + 24]) =
                dequant_q8_8_to_u4_f32d(make_uint2(xa_hi.z, xa_hi.w), xd);
        }
    };

    const int ar = 64 * wm + l16;  // A row base for this wave (4 x 16 rows)
    const int br = 32 * wn + l16;  // B row base for this wave (2 x 16 cols)

    // Prologue: fill LDS tile 0 directly (no staged regs live here, so the accumulator
    // zero-init below does not compete with the initial load/convert peak).
    {
        if constexpr (XMODE == 0) {
#pragma unroll
            for (int i = 0; i < 4; ++i) {
                const int r = sr + 32 * i;
                *reinterpret_cast<uint4*>(&sA[r][k_chunk]) = ldx(0, r);
            }
        } else {
            ldx_blk(0, xa_lo, xa_hi, xd);
            store_x();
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
            const frag_t b0 = Ops::load_frag(&sB[br + 0][ks]);
            const frag_t b1 = Ops::load_frag(&sB[br + 16][ks]);

            const frag_t a0 = Ops::load_frag(&sA[ar + 0][ks]);
            acc[0][0] = Ops::mma(a0, b0, acc[0][0]);
            acc[0][1] = Ops::mma(a0, b1, acc[0][1]);
            if constexpr (PF) {
                if constexpr (XMODE == 0) {
                    if (ks == 0) { ra0 = ldx(kn, sr + 0); ldb(kn, sr + 0, bq0, bd0); }
                    else if (ks == 16) { ra1 = ldx(kn, sr + 32); ldb(kn, sr + 32, bq1, bd1); }
                    else if (ks == 32) { ra2 = ldx(kn, sr + 64); ldb(kn, sr + 64, bq2, bd2); }
                    else { ra3 = ldx(kn, sr + 96); ldb(kn, sr + 96, bq3, bd3); }
                } else {
                    if (ks == 0) { ldx_blk(kn, xa_lo, xa_hi, xd); ldb(kn, sr + 0, bq0, bd0); }
                    else if (ks == 16) { ldb(kn, sr + 32, bq1, bd1); }
                    else if (ks == 32) { ldb(kn, sr + 64, bq2, bd2); }
                    else { ldb(kn, sr + 96, bq3, bd3); }
                }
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
    (void)X; (void)x_q8_qs; (void)x_q8_scales; (void)qs; (void)scales; (void)Y;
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
    t1_gemm_q8_128x128_bk64_impl<0, 0, false>(
        X, nullptr, nullptr, qs, scales, Y, M, N, K,
        qs_row_stride_u32, scales_per_row_f16, x_scale, inv_scale, 0, K, 0);
}

extern "C" __global__ void __launch_bounds__(256)
gemm_q8_0_t1_128x128_bk64_moe(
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
    t1_gemm_q8_128x128_bk64_impl<1, 0, false>(
        X, nullptr, nullptr, qs, scales, Y, M, N, K,
        qs_row_stride_u32, scales_per_row_f16, x_scale, inv_scale, 0, K, 0);
}

extern "C" __global__ void __launch_bounds__(256)
gemm_q8_0_t1_128x128_bk64_xq8(
    const uint32_t* __restrict__ x_q8_qs,
    const float* __restrict__ x_q8_scales,
    const uint32_t* __restrict__ qs,
    const _Float16* __restrict__ scales,
    float* __restrict__ Y,
    int M, int N, int K,
    int qs_row_stride_u32,
    int scales_per_row_f16,
    float inv_scale)
{
    t1_gemm_q8_128x128_bk64_impl<0, 1, false>(
        nullptr, x_q8_qs, x_q8_scales, qs, scales, Y, M, N, K,
        qs_row_stride_u32, scales_per_row_f16, 1.0f, inv_scale, 0, K, 0);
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
    t1_gemm_q8_128x128_bk64_impl<0, 0, true>(
        X, nullptr, nullptr, qs, scales, Y, M, N, K,
        qs_row_stride_u32, scales_per_row_f16, x_scale, inv_scale,
        k_begin, k_end, split_id);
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
            ph0 = plane_hi[off];
            ph1 = plane_hi[off + 1u];
            pl0 = plane_lo[off];
            pl1 = plane_lo[off + 1u];
        }
    };
    auto store_tile = [&]() {
        *reinterpret_cast<uint4*>(&sA[sr][8 * sq]) = ra0;
        *reinterpret_cast<uint4*>(&sA[sr + 32][8 * sq]) = ra1;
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
                *reinterpret_cast<uint4*>(&sB[wr][bh * 32 + hf * 16]) = *reinterpret_cast<const uint4*>(h0);
                *reinterpret_cast<uint4*>(&sB[wr][bh * 32 + hf * 16 + 8]) = *reinterpret_cast<const uint4*>(h1);
            }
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
            *reinterpret_cast<uint4*>(dst + hf * 16) = *reinterpret_cast<const uint4*>(h0);
            *reinterpret_cast<uint4*>(dst + hf * 16 + 8) = *reinterpret_cast<const uint4*>(h1);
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
            *reinterpret_cast<uint4*>(dst + hf * 16) = *reinterpret_cast<const uint4*>(h0);
            *reinterpret_cast<uint4*>(dst + hf * 16 + 8) = *reinterpret_cast<const uint4*>(h1);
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
            *reinterpret_cast<uint4*>(dst + hf * 16) = *reinterpret_cast<const uint4*>(h0);
            *reinterpret_cast<uint4*>(dst + hf * 16 + 8) = *reinterpret_cast<const uint4*>(h1);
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
            *reinterpret_cast<uint4*>(dst + c * 8) = *reinterpret_cast<const uint4*>(h);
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
            *reinterpret_cast<uint4*>(dst + c * 8) = *reinterpret_cast<const uint4*>(h);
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
        *reinterpret_cast<uint4*>(dst + pair * 8) = *reinterpret_cast<const uint4*>(h);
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
        const float neg_bias_s = -1.5f * s;
#pragma unroll
        for (int hf = 0; hf < 2; ++hf) {
            uint32_t w = reg.a[hf];
            _Float16 h0[8], h1[8];
#pragma unroll
            for (int i = 0; i < 8; ++i) { h0[i] = static_cast<_Float16>(fmaf(static_cast<float>(w & 3u), s, neg_bias_s)); w >>= 2; }
#pragma unroll
            for (int i = 0; i < 8; ++i) { h1[i] = static_cast<_Float16>(fmaf(static_cast<float>(w & 3u), s, neg_bias_s)); w >>= 2; }
            *reinterpret_cast<uint4*>(dst + hf * 16) = *reinterpret_cast<const uint4*>(h0);
            *reinterpret_cast<uint4*>(dst + hf * 16 + 8) = *reinterpret_cast<const uint4*>(h1);
        }
    } else if constexpr (FMT == 1) {
        const float neg_bias_s = -3.5f * s;
        const uint32_t m1 = reg.b[0];
#pragma unroll
        for (int hf = 0; hf < 2; ++hf) {
            uint32_t w2 = reg.a[hf];
            uint32_t mb = m1 >> (hf * 16);
            _Float16 h0[8], h1[8];
#pragma unroll
            for (int i = 0; i < 8; ++i) {
                const uint32_t q = ((w2 & 3u) << 1) | (mb & 1u);
                h0[i] = static_cast<_Float16>(fmaf(static_cast<float>(q), s, neg_bias_s));
                w2 >>= 2; mb >>= 1;
            }
#pragma unroll
            for (int i = 0; i < 8; ++i) {
                const uint32_t q = ((w2 & 3u) << 1) | (mb & 1u);
                h1[i] = static_cast<_Float16>(fmaf(static_cast<float>(q), s, neg_bias_s));
                w2 >>= 2; mb >>= 1;
            }
            *reinterpret_cast<uint4*>(dst + hf * 16) = *reinterpret_cast<const uint4*>(h0);
            *reinterpret_cast<uint4*>(dst + hf * 16 + 8) = *reinterpret_cast<const uint4*>(h1);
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
            *reinterpret_cast<uint4*>(dst + hf * 16) = *reinterpret_cast<const uint4*>(h0);
            *reinterpret_cast<uint4*>(dst + hf * 16 + 8) = *reinterpret_cast<const uint4*>(h1);
        }
    } else if constexpr (FMT == 3) {
        const float neg_bias_s = -15.5f * s;
        const uint32_t m1 = reg.b[0];
#pragma unroll
        for (int c = 0; c < 4; ++c) {
            uint32_t w4 = reg.a[c];
            uint32_t mb = m1 >> (c * 8);
            _Float16 h[8];
#pragma unroll
            for (int j = 0; j < 8; ++j) {
                const uint32_t q = ((w4 & 15u) << 1) | (mb & 1u);
                h[j] = static_cast<_Float16>(fmaf(static_cast<float>(q), s, neg_bias_s));
                w4 >>= 4; mb >>= 1;
            }
            *reinterpret_cast<uint4*>(dst + c * 8) = *reinterpret_cast<const uint4*>(h);
        }
    } else if constexpr (FMT == 4) {
        const float neg_bias_s = -31.5f * s;
        const uint32_t b2_0 = reg.b[0];
        const uint32_t b2_1 = reg.b[1];
#pragma unroll
        for (int c = 0; c < 4; ++c) {
            uint32_t w4 = reg.a[c];
            uint32_t mb = ((c < 2) ? b2_0 : b2_1) >> ((c & 1) * 16);
            _Float16 h[8];
#pragma unroll
            for (int j = 0; j < 8; ++j) {
                const uint32_t q = ((w4 & 15u) << 2) | (mb & 3u);
                h[j] = static_cast<_Float16>(fmaf(static_cast<float>(q), s, neg_bias_s));
                w4 >>= 4; mb >>= 2;
            }
            *reinterpret_cast<uint4*>(dst + c * 8) = *reinterpret_cast<const uint4*>(h);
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
            *reinterpret_cast<uint4*>(dst + pair * 8) = *reinterpret_cast<const uint4*>(h);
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

// Phase 2: Zero-LDS Causal Paged FlashAttention-2 Prefill (D = 64, 128, 256, 512)

__device__ __forceinline__ float read_paged_kv_f32(
