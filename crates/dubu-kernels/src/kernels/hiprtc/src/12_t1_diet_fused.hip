// ---------------- T1 loop-diet kernels (env DUBU_DEV_Q8_T1_DIET) ----------------
template <bool UNIT_SCALE>
static __device__ __forceinline__ void t1_gemm_q8_128x128_bk64_diet_impl(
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
#if DUBU_HAS_WMMA
    constexpr int BM = 128, BN = 128, BK = 64, LDK = BK + 8, GM = 8;
    constexpr int WM_TILES = 4, WN_TILES = 2;
    using Ops = WmmaOps<_Float16>;
    using frag_t = typename Ops::frag_t;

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
    const int m0 = (first_m + (rem % gsize)) * BM;
    const int n0 = (rem / gsize) * BN;

    const int sr = tid >> 3;
    const int sq = tid & 7;
    const int k_chunk = 8 * sq;

    // Per-thread loop-invariant row bases. Clamped rows keep every load in bounds;
    // padded outputs are skipped in the epilogue, so no zero-scale selects are needed.
    const int xc0 = min(m0 + sr, M - 1), xc1 = min(m0 + sr + 32, M - 1);
    const int xc2 = min(m0 + sr + 64, M - 1), xc3 = min(m0 + sr + 96, M - 1);
    const int wc0 = min(n0 + sr, N - 1), wc1 = min(n0 + sr + 32, N - 1);
    const int wc2 = min(n0 + sr + 64, N - 1), wc3 = min(n0 + sr + 96, N - 1);

    const float* xp0 = X + static_cast<int64_t>(xc0) * K + k_chunk;
    const float* xp1 = X + static_cast<int64_t>(xc1) * K + k_chunk;
    const float* xp2 = X + static_cast<int64_t>(xc2) * K + k_chunk;
    const float* xp3 = X + static_cast<int64_t>(xc3) * K + k_chunk;
    const uint32_t* qp0 = qs + static_cast<int64_t>(wc0) * qs_row_stride_u32 + 2 * sq;
    const uint32_t* qp1 = qs + static_cast<int64_t>(wc1) * qs_row_stride_u32 + 2 * sq;
    const uint32_t* qp2 = qs + static_cast<int64_t>(wc2) * qs_row_stride_u32 + 2 * sq;
    const uint32_t* qp3 = qs + static_cast<int64_t>(wc3) * qs_row_stride_u32 + 2 * sq;
    const _Float16* sp0 = scales + static_cast<int64_t>(wc0) * scales_per_row_f16 + (sq >> 2);
    const _Float16* sp1 = scales + static_cast<int64_t>(wc1) * scales_per_row_f16 + (sq >> 2);
    const _Float16* sp2 = scales + static_cast<int64_t>(wc2) * scales_per_row_f16 + (sq >> 2);
    const _Float16* sp3 = scales + static_cast<int64_t>(wc3) * scales_per_row_f16 + (sq >> 2);

    const int ar = 64 * wm + l16;
    const int br = 32 * wn + l16;

    uint4 ra0, ra1, ra2, ra3;
    uint2 bq0, bq1, bq2, bq3;
    _Float16 bd0, bd1, bd2, bd3;

    auto ldx_p = [&](const float* p) -> uint4 {
        if constexpr (UNIT_SCALE) {
            return ld_f32_8_to_f16_u4_unit(p);
        } else {
            return ld_f32_8_to_f16_u4_scaled(p, x_scale);
        }
    };
    auto store_x = [&]() {
        *reinterpret_cast<uint4*>(&sA[sr + 0][k_chunk]) = ra0;
        *reinterpret_cast<uint4*>(&sA[sr + 32][k_chunk]) = ra1;
        *reinterpret_cast<uint4*>(&sA[sr + 64][k_chunk]) = ra2;
        *reinterpret_cast<uint4*>(&sA[sr + 96][k_chunk]) = ra3;
    };
    auto store_b = [&]() {
        *reinterpret_cast<uint4*>(&sB[sr + 0][k_chunk]) = dequant_q8_8_to_u4_vec(bq0, bd0);
        *reinterpret_cast<uint4*>(&sB[sr + 32][k_chunk]) = dequant_q8_8_to_u4_vec(bq1, bd1);
        *reinterpret_cast<uint4*>(&sB[sr + 64][k_chunk]) = dequant_q8_8_to_u4_vec(bq2, bd2);
        *reinterpret_cast<uint4*>(&sB[sr + 96][k_chunk]) = dequant_q8_8_to_u4_vec(bq3, bd3);
    };

    // Prologue: tile 0.
    {
        ra0 = ldx_p(xp0);
        ra1 = ldx_p(xp1);
        ra2 = ldx_p(xp2);
        ra3 = ldx_p(xp3);
        bq0 = *reinterpret_cast<const uint2*>(qp0);
        bq1 = *reinterpret_cast<const uint2*>(qp1);
        bq2 = *reinterpret_cast<const uint2*>(qp2);
        bq3 = *reinterpret_cast<const uint2*>(qp3);
        bd0 = *sp0;
        bd1 = *sp1;
        bd2 = *sp2;
        bd3 = *sp3;
        store_x();
        store_b();
        lds_barrier();
    }

    f32x8_t acc[WM_TILES][WN_TILES];
#pragma unroll
    for (int i = 0; i < WM_TILES; ++i)
#pragma unroll
        for (int j = 0; j < WN_TILES; ++j)
            acc[i][j] = f32x8_t{0, 0, 0, 0, 0, 0, 0, 0};

    auto tile_body = [&](auto pf_tag) {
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
                if (ks == 0) {
                    ra0 = ldx_p(xp0);
                    bq0 = *reinterpret_cast<const uint2*>(qp0);
                    bd0 = *sp0;
                } else if (ks == 16) {
                    ra1 = ldx_p(xp1);
                    bq1 = *reinterpret_cast<const uint2*>(qp1);
                    bd1 = *sp1;
                } else if (ks == 32) {
                    ra2 = ldx_p(xp2);
                    bq2 = *reinterpret_cast<const uint2*>(qp2);
                    bd2 = *sp2;
                } else {
                    ra3 = ldx_p(xp3);
                    bq3 = *reinterpret_cast<const uint2*>(qp3);
                    bd3 = *sp3;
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
        if constexpr (PF) { DUBU_T1_SETPRIO_LOW(); }
    };

    const int k_tiles = K / BK;
    for (int kt = 1; kt < k_tiles; ++kt) {
        xp0 += BK; xp1 += BK; xp2 += BK; xp3 += BK;
        qp0 += BK / 4; qp1 += BK / 4; qp2 += BK / 4; qp3 += BK / 4;
        sp0 += BK / 32; sp1 += BK / 32; sp2 += BK / 32; sp3 += BK / 32;
        tile_body(T1PrefetchTag<true>{});
        lds_barrier();
        store_x();
        store_b();
        lds_barrier();
    }
    tile_body(T1PrefetchTag<false>{});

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
                    Y[static_cast<int64_t>(m) * N + n] = acc[i][j][e] * inv_scale;
                }
            }
        }
    }
#else
    (void)X; (void)qs; (void)scales; (void)Y;
    (void)M; (void)N; (void)K; (void)qs_row_stride_u32; (void)scales_per_row_f16;
    (void)x_scale; (void)inv_scale;
#endif
}

extern "C" __global__ void __launch_bounds__(256)
gemm_q8_0_t1_128x128_bk64_diet_unit(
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
    t1_gemm_q8_128x128_bk64_diet_impl<true>(
        X, qs, scales, Y, M, N, K,
        qs_row_stride_u32, scales_per_row_f16, x_scale, inv_scale);
}

extern "C" __global__ void __launch_bounds__(256)
gemm_q8_0_t1_128x128_bk64_diet_scaled(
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
    t1_gemm_q8_128x128_bk64_diet_impl<false>(
        X, qs, scales, Y, M, N, K,
        qs_row_stride_u32, scales_per_row_f16, x_scale, inv_scale);
}


// ---------------- Variant C fused gate/up + GLU kernels (env DUBU_DEV_Q8_T1_GATE_UP) ----------------
template <int ACTTYPE, int XMODE, int PREACT>
static __device__ __forceinline__ void t1_gate_up_128x128_bk64_c_impl(
    const float* __restrict__ X,
    const uint32_t* __restrict__ g_qs,
    const _Float16* __restrict__ g_scales,
    const uint32_t* __restrict__ u_qs,
    const _Float16* __restrict__ u_scales,
    float* __restrict__ Yg,
    float* __restrict__ Yu,
    int M, int N, int K,
    int qs_row_stride_u32,
    int scales_per_row_f16,
    float x_scale,
    float inv_scale)
{
#if DUBU_HAS_WMMA
    constexpr int BM = 128;   // tokens
    constexpr int BN = 256;   // interleaved weight rows (128 gate + 128 up)
    constexpr int BK = 64, LDK = BK + 8, GM = 8;
    constexpr int WM_TILES = 2, WN_TILES = 4;
    using Ops = WmmaOps<_Float16>;
    using frag_t = typename Ops::frag_t;

    __shared__ _Float16 sA[BM][LDK] __attribute__((aligned(16)));
    __shared__ _Float16 sB[BN][LDK] __attribute__((aligned(16)));

    const int tid = static_cast<int>(threadIdx.x);
    const int lane = tid & 31;
    const int wave = tid >> 5;  // 0..15
    const int l16 = lane & 15;
    const int hi = lane >> 4;
    const int k_sub = wmma_k_offset(hi);
    const int wm = wave & 3;    // 4 waves along tokens (32 tokens each)
    const int wn = wave >> 2;   // 4 waves along rows (64 rows = 32 features each)

    const int num_m = (M + BM - 1) / BM;
    const int num_n = (N + 127) / 128;  // 128 output features per block
    const int b = static_cast<int>(blockIdx.x);
    const int group = b / (GM * num_n);
    const int first_m = group * GM;
    const int gsize = min(GM, num_m - first_m);
    const int rem = b % (GM * num_n);
    const int m0 = (first_m + (rem % gsize)) * BM;
    const int f0 = (rem / gsize) * 128;

    const int sr = tid >> 3;  // 0..63
    const int sq = tid & 7;   // 0..7
    const int k_chunk = 8 * sq;

    // ---- hoisted per-thread row pointers ----
    // X: 2 token rows per thread (sr, sr + 64).
    const int xc0 = min(m0 + sr, M - 1);
    const int xc1 = min(m0 + sr + 64, M - 1);
    const float* xp0 = X + static_cast<int64_t>(xc0) * K + k_chunk;
    const float* xp1 = X + static_cast<int64_t>(xc1) * K + k_chunk;

    // Weights: 4 passes; matrix (gate/up) and feature row are per-thread invariant.
    const bool is_up = (sr & 16) != 0;
    const int f_sub = ((sr >> 5) << 4) + (sr & 15);  // 0..31 within wave block
    const uint32_t* wqs = is_up ? u_qs : g_qs;
    const _Float16* wsc = is_up ? u_scales : g_scales;
    const int wr0 = min(f0 + 0 + f_sub, N - 1);
    const int wr1 = min(f0 + 32 + f_sub, N - 1);
    const int wr2 = min(f0 + 64 + f_sub, N - 1);
    const int wr3 = min(f0 + 96 + f_sub, N - 1);
    const uint32_t* qp0 = wqs + static_cast<int64_t>(wr0) * qs_row_stride_u32 + 2 * sq;
    const uint32_t* qp1 = wqs + static_cast<int64_t>(wr1) * qs_row_stride_u32 + 2 * sq;
    const uint32_t* qp2 = wqs + static_cast<int64_t>(wr2) * qs_row_stride_u32 + 2 * sq;
    const uint32_t* qp3 = wqs + static_cast<int64_t>(wr3) * qs_row_stride_u32 + 2 * sq;
    const _Float16* sp0 = wsc + static_cast<int64_t>(wr0) * scales_per_row_f16 + (sq >> 2);
    const _Float16* sp1 = wsc + static_cast<int64_t>(wr1) * scales_per_row_f16 + (sq >> 2);
    const _Float16* sp2 = wsc + static_cast<int64_t>(wr2) * scales_per_row_f16 + (sq >> 2);
    const _Float16* sp3 = wsc + static_cast<int64_t>(wr3) * scales_per_row_f16 + (sq >> 2);

    const int ar = 32 * wm + l16;  // A token row base (2 x 16 rows)
    const int br = 64 * wn + l16;  // B row base (4 x 16 rows)

    uint4 ra0, ra1;
    uint2 bq0, bq1, bq2, bq3;
    _Float16 bd0, bd1, bd2, bd3;

    auto ldx_p = [&](const float* p) -> uint4 {
        if constexpr (XMODE == 1) {
            return ld_f32_8_to_f16_u4_unit(p);
        } else {
            return ld_f32_8_to_f16_u4_scaled(p, x_scale);
        }
    };
    auto store_x = [&]() {
        *reinterpret_cast<uint4*>(&sA[sr + 0][k_chunk]) = ra0;
        *reinterpret_cast<uint4*>(&sA[sr + 64][k_chunk]) = ra1;
    };
    auto store_b = [&]() {
        *reinterpret_cast<uint4*>(&sB[sr + 0][k_chunk]) = dequant_q8_8_to_u4_vec(bq0, bd0);
        *reinterpret_cast<uint4*>(&sB[sr + 64][k_chunk]) = dequant_q8_8_to_u4_vec(bq1, bd1);
        *reinterpret_cast<uint4*>(&sB[sr + 128][k_chunk]) = dequant_q8_8_to_u4_vec(bq2, bd2);
        *reinterpret_cast<uint4*>(&sB[sr + 192][k_chunk]) = dequant_q8_8_to_u4_vec(bq3, bd3);
    };

    // Prologue: tile 0.
    {
        ra0 = ldx_p(xp0);
        ra1 = ldx_p(xp1);
        bq0 = *reinterpret_cast<const uint2*>(qp0);
        bq1 = *reinterpret_cast<const uint2*>(qp1);
        bq2 = *reinterpret_cast<const uint2*>(qp2);
        bq3 = *reinterpret_cast<const uint2*>(qp3);
        bd0 = *sp0;
        bd1 = *sp1;
        bd2 = *sp2;
        bd3 = *sp3;
        store_x();
        store_b();
        lds_barrier();
    }

    f32x8_t acc[WM_TILES][WN_TILES];
#pragma unroll
    for (int i = 0; i < WM_TILES; ++i)
#pragma unroll
        for (int j = 0; j < WN_TILES; ++j)
            acc[i][j] = f32x8_t{0, 0, 0, 0, 0, 0, 0, 0};

    auto tile_body = [&](auto pf_tag) {
        constexpr bool PF = decltype(pf_tag)::value;
        if constexpr (PF) { DUBU_T1_SETPRIO_HIGH(); }
#pragma unroll
        for (int ks = 0; ks < BK; ks += 16) {
            const frag_t a0 = Ops::load_frag(&sA[ar + 0][ks + k_sub]);
            const frag_t a1 = Ops::load_frag(&sA[ar + 16][ks + k_sub]);
            const frag_t b0 = Ops::load_frag(&sB[br + 0][ks + k_sub]);
            const frag_t b1 = Ops::load_frag(&sB[br + 16][ks + k_sub]);
            const frag_t b2 = Ops::load_frag(&sB[br + 32][ks + k_sub]);
            const frag_t b3 = Ops::load_frag(&sB[br + 48][ks + k_sub]);
            acc[0][0] = Ops::mma(a0, b0, acc[0][0]);
            acc[0][1] = Ops::mma(a0, b1, acc[0][1]);
            acc[0][2] = Ops::mma(a0, b2, acc[0][2]);
            acc[0][3] = Ops::mma(a0, b3, acc[0][3]);
            acc[1][0] = Ops::mma(a1, b0, acc[1][0]);
            acc[1][1] = Ops::mma(a1, b1, acc[1][1]);
            acc[1][2] = Ops::mma(a1, b2, acc[1][2]);
            acc[1][3] = Ops::mma(a1, b3, acc[1][3]);
            if constexpr (PF) {
                if (ks == 0) {
                    ra0 = ldx_p(xp0);
                    bq0 = *reinterpret_cast<const uint2*>(qp0);
                    bd0 = *sp0;
                } else if (ks == 16) {
                    ra1 = ldx_p(xp1);
                    bq1 = *reinterpret_cast<const uint2*>(qp1);
                    bd1 = *sp1;
                } else if (ks == 32) {
                    bq2 = *reinterpret_cast<const uint2*>(qp2);
                    bd2 = *sp2;
                } else {
                    bq3 = *reinterpret_cast<const uint2*>(qp3);
                    bd3 = *sp3;
                }
            }
        }
        if constexpr (PF) { DUBU_T1_SETPRIO_LOW(); }
    };

    const int k_tiles = K / BK;
    for (int kt = 1; kt < k_tiles; ++kt) {
        xp0 += BK; xp1 += BK;
        qp0 += BK / 4; qp1 += BK / 4; qp2 += BK / 4; qp3 += BK / 4;
        sp0 += BK / 32; sp1 += BK / 32; sp2 += BK / 32; sp3 += BK / 32;
        tile_body(T1PrefetchTag<true>{});
        lds_barrier();
        store_x();
        store_b();
        lds_barrier();
    }
    tile_body(T1PrefetchTag<false>{});

    // ---- in-register GLU epilogue: (j=2g gate, j=2g+1 up) per lane ----
#pragma unroll
    for (int i = 0; i < WM_TILES; ++i) {
#pragma unroll
        for (int g = 0; g < 2; ++g) {
            const int n = f0 + 32 * wn + 16 * g + l16;
            if (n >= N) continue;
#pragma unroll
            for (int e = 0; e < 8; ++e) {
                const int m = m0 + 32 * wm + 16 * i + wmma_d_row(e, hi);
                if (m < M) {
                    const float gate = acc[i][2 * g][e] * inv_scale;
                    const float up = acc[i][2 * g + 1][e] * inv_scale;
                    const int64_t idx = static_cast<int64_t>(m) * N + n;
                    if constexpr (PREACT) {
                        Yg[idx] = gate;
                        Yu[idx] = up;
                    } else {
                        Yg[idx] = t1_glu_strict(gate, up, ACTTYPE);
                    }
                }
            }
        }
    }
#else
    (void)X; (void)g_qs; (void)g_scales; (void)u_qs; (void)u_scales; (void)Yg;
    (void)Yu; (void)M; (void)N; (void)K; (void)qs_row_stride_u32;
    (void)scales_per_row_f16; (void)x_scale; (void)inv_scale;
#endif
}

extern "C" __global__ void __launch_bounds__(512)
gemm_q8_0_t1_gate_up_c_128x128_bk64_geglu(
    const float* __restrict__ X,
    const uint32_t* __restrict__ g_qs,
    const _Float16* __restrict__ g_scales,
    const uint32_t* __restrict__ u_qs,
    const _Float16* __restrict__ u_scales,
    float* __restrict__ Y,
    int M, int N, int K,
    int qs_row_stride_u32,
    int scales_per_row_f16,
    float x_scale,
    float inv_scale)
{
    t1_gate_up_128x128_bk64_c_impl<1, 0, 0>(
        X, g_qs, g_scales, u_qs, u_scales, Y, nullptr, M, N, K,
        qs_row_stride_u32, scales_per_row_f16, x_scale, inv_scale);
}

extern "C" __global__ void __launch_bounds__(512)
gemm_q8_0_t1_gate_up_c_128x128_bk64_swiglu(
    const float* __restrict__ X,
    const uint32_t* __restrict__ g_qs,
    const _Float16* __restrict__ g_scales,
    const uint32_t* __restrict__ u_qs,
    const _Float16* __restrict__ u_scales,
    float* __restrict__ Y,
    int M, int N, int K,
    int qs_row_stride_u32,
    int scales_per_row_f16,
    float x_scale,
    float inv_scale)
{
    t1_gate_up_128x128_bk64_c_impl<0, 0, 0>(
        X, g_qs, g_scales, u_qs, u_scales, Y, nullptr, M, N, K,
        qs_row_stride_u32, scales_per_row_f16, x_scale, inv_scale);
}

extern "C" __global__ void __launch_bounds__(512)
gemm_q8_0_t1_gate_up_c_128x128_bk64_geglu_unit(
    const float* __restrict__ X,
    const uint32_t* __restrict__ g_qs,
    const _Float16* __restrict__ g_scales,
    const uint32_t* __restrict__ u_qs,
    const _Float16* __restrict__ u_scales,
    float* __restrict__ Y,
    int M, int N, int K,
    int qs_row_stride_u32,
    int scales_per_row_f16,
    float x_scale,
    float inv_scale)
{
    t1_gate_up_128x128_bk64_c_impl<1, 1, 0>(
        X, g_qs, g_scales, u_qs, u_scales, Y, nullptr, M, N, K,
        qs_row_stride_u32, scales_per_row_f16, x_scale, inv_scale);
}

extern "C" __global__ void __launch_bounds__(512)
gemm_q8_0_t1_gate_up_c_128x128_bk64_swiglu_unit(
    const float* __restrict__ X,
    const uint32_t* __restrict__ g_qs,
    const _Float16* __restrict__ g_scales,
    const uint32_t* __restrict__ u_qs,
    const _Float16* __restrict__ u_scales,
    float* __restrict__ Y,
    int M, int N, int K,
    int qs_row_stride_u32,
    int scales_per_row_f16,
    float x_scale,
    float inv_scale)
{
    t1_gate_up_128x128_bk64_c_impl<0, 1, 0>(
        X, g_qs, g_scales, u_qs, u_scales, Y, nullptr, M, N, K,
        qs_row_stride_u32, scales_per_row_f16, x_scale, inv_scale);
}

// Pre-activation debug epilogue (microbench parity gate only; never dispatched in
// production model paths): writes raw gate/up accumulators (scaled by inv_scale)
// to separate outputs so fused C can be compared bit-exactly vs the separate
// T1 gate/up GEMMs.
extern "C" __global__ void __launch_bounds__(512)
gemm_q8_0_t1_gate_up_c_preact_128x128_bk64_unit(
    const float* __restrict__ X,
    const uint32_t* __restrict__ g_qs,
    const _Float16* __restrict__ g_scales,
    const uint32_t* __restrict__ u_qs,
    const _Float16* __restrict__ u_scales,
    float* __restrict__ Yg,
    float* __restrict__ Yu,
    int M, int N, int K,
    int qs_row_stride_u32,
    int scales_per_row_f16,
    float x_scale,
    float inv_scale)
{
    t1_gate_up_128x128_bk64_c_impl<0, 1, 1>(
        X, g_qs, g_scales, u_qs, u_scales, Yg, Yu, M, N, K,
        qs_row_stride_u32, scales_per_row_f16, x_scale, inv_scale);
}

extern "C" __global__ void __launch_bounds__(512)
gemm_q8_0_t1_gate_up_c_preact_128x128_bk64_scaled(
    const float* __restrict__ X,
    const uint32_t* __restrict__ g_qs,
    const _Float16* __restrict__ g_scales,
    const uint32_t* __restrict__ u_qs,
    const _Float16* __restrict__ u_scales,
    float* __restrict__ Yg,
    float* __restrict__ Yu,
    int M, int N, int K,
    int qs_row_stride_u32,
    int scales_per_row_f16,
    float x_scale,
    float inv_scale)
{
    t1_gate_up_128x128_bk64_c_impl<0, 0, 1>(
        X, g_qs, g_scales, u_qs, u_scales, Yg, Yu, M, N, K,
        qs_row_stride_u32, scales_per_row_f16, x_scale, inv_scale);
}

