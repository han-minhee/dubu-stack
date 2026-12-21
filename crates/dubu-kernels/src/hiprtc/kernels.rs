/// Clean-room Wave32 RDNA3/3.5 (gfx11*) and RDNA4 (gfx12*) HIP C++ kernels compiled via `hiprtc`.
pub const HIPRTC_KERNEL_SRC: &str = r#"
#ifdef __HIPCC_RTC__
using __hip_internal::int8_t;
using __hip_internal::int32_t;
using __hip_internal::int64_t;
using __hip_internal::uint8_t;
using __hip_internal::uint16_t;
using __hip_internal::uint32_t;
using __hip_internal::uint64_t;
#else
#include <stdint.h>
#endif

#if defined(__gfx1100__) || defined(__gfx1101__) || defined(__gfx1102__) || \
    defined(__gfx1103__) || defined(__gfx1150__) || defined(__gfx1151__)
#define DUBU_WMMA_GFX11 1
#else
#define DUBU_WMMA_GFX11 0
#endif

#if defined(__gfx1200__) || defined(__gfx1201__)
#define DUBU_WMMA_GFX12 1
#else
#define DUBU_WMMA_GFX12 0
#endif

#define DUBU_HAS_WMMA (DUBU_WMMA_GFX11 || DUBU_WMMA_GFX12)

typedef float f32x8_t __attribute__((ext_vector_type(8)));
typedef _Float16 f16x8_t __attribute__((ext_vector_type(8)));
typedef _Float16 f16x16_t __attribute__((ext_vector_type(16)));
typedef __bf16 bf16x8_t __attribute__((ext_vector_type(8)));
typedef __bf16 bf16x16_t __attribute__((ext_vector_type(16)));

static __device__ __forceinline__ void lds_barrier() {
#if DUBU_WMMA_GFX12
    __builtin_amdgcn_fence(__ATOMIC_RELEASE, "workgroup", "local");
    asm volatile("s_wait_dscnt 0x0" ::: "memory");
    __builtin_amdgcn_s_barrier();
    __builtin_amdgcn_fence(__ATOMIC_ACQUIRE, "workgroup", "local");
#elif DUBU_WMMA_GFX11
    __builtin_amdgcn_fence(__ATOMIC_RELEASE, "workgroup", "local");
    __builtin_amdgcn_s_waitcnt(0x7 | (0x3f << 10));
    __builtin_amdgcn_s_barrier();
    __builtin_amdgcn_fence(__ATOMIC_ACQUIRE, "workgroup", "local");
#else
    __syncthreads();
#endif
}

static __device__ __forceinline__ void warp_lds_sync() {
#if DUBU_WMMA_GFX12
    __builtin_amdgcn_fence(__ATOMIC_RELEASE, "workgroup", "local");
    asm volatile("s_wait_dscnt 0x0" ::: "memory");
    __builtin_amdgcn_fence(__ATOMIC_ACQUIRE, "workgroup", "local");
#elif DUBU_WMMA_GFX11
    __builtin_amdgcn_fence(__ATOMIC_RELEASE, "workgroup", "local");
    __builtin_amdgcn_s_waitcnt(0x7 | (0x3f << 10));
    __builtin_amdgcn_fence(__ATOMIC_ACQUIRE, "workgroup", "local");
#endif
}

static __device__ __forceinline__ int wmma_d_row(int i, int hi) {
#if DUBU_WMMA_GFX12
    return 8 * hi + i;
#else
    return 2 * i + hi;
#endif
}

static __device__ __forceinline__ int wmma_k_offset(int hi) {
#if DUBU_WMMA_GFX12
    return 8 * hi;
#else
    (void)hi;
    return 0;
#endif
}

static __device__ __forceinline__ float f16_bits_to_f32(uint16_t bits) {
    _Float16 h = __builtin_bit_cast(_Float16, bits);
    return static_cast<float>(h);
}

static __device__ __forceinline__ uint16_t f32_to_bf16_bits(float v) {
    uint32_t u = __builtin_bit_cast(uint32_t, v);
    uint32_t bias = 0x7FFFu + ((u >> 16) & 1u);
    return static_cast<uint16_t>((u + bias) >> 16);
}

static __device__ __forceinline__ __bf16 f32_to_bf16(float v) {
    return __builtin_bit_cast(__bf16, f32_to_bf16_bits(v));
}

template <typename T>
struct WmmaOps;

template <>
struct WmmaOps<_Float16> {
#if DUBU_WMMA_GFX12
    using frag_t = f16x8_t;
    static __device__ __forceinline__ frag_t load_frag(const _Float16* p) {
        const uint4 v = *reinterpret_cast<const uint4*>(p);
        const uint32_t w[4] = {v.x, v.y, v.z, v.w};
        return __builtin_bit_cast(frag_t, w);
    }
    static __device__ __forceinline__ f32x8_t mma(frag_t a, frag_t b, f32x8_t c) {
        return __builtin_amdgcn_wmma_f32_16x16x16_f16_w32_gfx12(a, b, c);
    }
#elif DUBU_WMMA_GFX11
    using frag_t = f16x16_t;
    static __device__ __forceinline__ frag_t load_frag(const _Float16* p) {
        const uint4 a = *reinterpret_cast<const uint4*>(p);
        const uint4 b = *reinterpret_cast<const uint4*>(p + 8);
        const uint32_t w[8] = {a.x, a.y, a.z, a.w, b.x, b.y, b.z, b.w};
        return __builtin_bit_cast(frag_t, w);
    }
    static __device__ __forceinline__ f32x8_t mma(frag_t a, frag_t b, f32x8_t c) {
        return __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(a, b, c);
    }
#endif
};

template <>
struct WmmaOps<__bf16> {
#if DUBU_WMMA_GFX12
    using frag_t = bf16x8_t;
    static __device__ __forceinline__ frag_t load_frag(const __bf16* p) {
        const uint4 v = *reinterpret_cast<const uint4*>(p);
        const uint32_t w[4] = {v.x, v.y, v.z, v.w};
        return __builtin_bit_cast(frag_t, w);
    }
    static __device__ __forceinline__ f32x8_t mma(frag_t a, frag_t b, f32x8_t c) {
        return __builtin_amdgcn_wmma_f32_16x16x16_bf16_w32_gfx12(a, b, c);
    }
#elif DUBU_WMMA_GFX11
    using frag_t = bf16x16_t;
    static __device__ __forceinline__ frag_t load_frag(const __bf16* p) {
        const uint4 a = *reinterpret_cast<const uint4*>(p);
        const uint4 b = *reinterpret_cast<const uint4*>(p + 8);
        const uint32_t w[8] = {a.x, a.y, a.z, a.w, b.x, b.y, b.z, b.w};
        return __builtin_bit_cast(frag_t, w);
    }
    static __device__ __forceinline__ f32x8_t mma(frag_t a, frag_t b, f32x8_t c) {
        return __builtin_amdgcn_wmma_f32_16x16x16_bf16_w32(a, b, c);
    }
#endif
};

static __device__ __forceinline__ float silu_f32(float x) {
    return x / (1.0f + __expf(-x));
}

static __device__ __forceinline__ uint4 pack_8_f16_to_uint4(const float v[8]) {
    _Float16 h[8];
#pragma unroll
    for (int i = 0; i < 8; ++i) h[i] = static_cast<_Float16>(v[i]);
    return *reinterpret_cast<const uint4*>(h);
}

static __device__ __forceinline__ uint4 pack_8_f16_from_half(const _Float16 h[8]) {
    return *reinterpret_cast<const uint4*>(h);
}

// =============================================================================
// Conversion kernels: float4 -> 4 x f16 / 4 x bf16
// =============================================================================
extern "C" __global__ void __launch_bounds__(256)
cvt_f32_to_f16_vec4(const float4* __restrict__ src, uint2* __restrict__ dst, uint32_t n_vec4, float scale) {
    const uint32_t idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= n_vec4) return;
    const float4 v = src[idx];
    _Float16 h[4] = {
        static_cast<_Float16>(v.x * scale),
        static_cast<_Float16>(v.y * scale),
        static_cast<_Float16>(v.z * scale),
        static_cast<_Float16>(v.w * scale),
    };
    dst[idx] = *reinterpret_cast<const uint2*>(h);
}

extern "C" __global__ void __launch_bounds__(256)
cvt_f32_to_bf16_vec4(const float4* __restrict__ src, uint2* __restrict__ dst, uint32_t n_vec4, float scale) {
    const uint32_t idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= n_vec4) return;
    const float4 v = src[idx];
    uint16_t b[4] = {
        f32_to_bf16_bits(v.x * scale),
        f32_to_bf16_bits(v.y * scale),
        f32_to_bf16_bits(v.z * scale),
        f32_to_bf16_bits(v.w * scale),
    };
    dst[idx] = *reinterpret_cast<const uint2*>(b);
}

// =============================================================================
// Dense 128x128x64 Wave32 WMMA GEMM template (FP16 / BF16 native)
// Y[M, N] = inv_scale * X[M, K] @ W[N, K]^T
// =============================================================================
template <typename ElemT>
static __device__ __forceinline__ void dense_gemm_128x128_bk64(
    const ElemT* __restrict__ X,
    const ElemT* __restrict__ W,
    float* __restrict__ Y,
    int M, int N, int K, float inv_scale)
{
#if DUBU_HAS_WMMA
    using Ops = WmmaOps<ElemT>;
    using frag_t = typename Ops::frag_t;

    constexpr int BM = 128, BN = 128, BK = 64, LDK = BK + 8, GM = 8;
    __shared__ ElemT sA[BM][LDK] __attribute__((aligned(16)));
    __shared__ ElemT sB[BN][LDK] __attribute__((aligned(16)));

    const int tid = threadIdx.x;
    const int lane = tid & 31;
    const int wave = tid >> 5;
    const int l16 = lane & 15;
    const int hi = lane >> 4;
    const int k_sub = wmma_k_offset(hi);
    const int wm = wave & 1;   // 2 along M (64 rows each)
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

    const int sr = tid >> 3;  // 0..31
    const int sq = tid & 7;   // 0..7 (8 elems = 16 B uint4)

    auto ldA = [&](int k0, int r) -> uint4 {
        const int row = m0 + r;
        if (row < M) return *reinterpret_cast<const uint4*>(X + static_cast<int64_t>(row) * K + k0 + 8 * sq);
        return make_uint4(0, 0, 0, 0);
    };
    auto ldB = [&](int k0, int r) -> uint4 {
        const int row = n0 + r;
        if (row < N) return *reinterpret_cast<const uint4*>(W + static_cast<int64_t>(row) * K + k0 + 8 * sq);
        return make_uint4(0, 0, 0, 0);
    };

    uint4 ra0, ra1, ra2, ra3, rb0, rb1, rb2, rb3;
    auto load_tile = [&](int k0) {
        ra0 = ldA(k0, sr); ra1 = ldA(k0, sr + 32); ra2 = ldA(k0, sr + 64); ra3 = ldA(k0, sr + 96);
        rb0 = ldB(k0, sr); rb1 = ldB(k0, sr + 32); rb2 = ldB(k0, sr + 64); rb3 = ldB(k0, sr + 96);
    };
    auto store_tile = [&]() {
        *reinterpret_cast<uint4*>(&sA[sr][8 * sq]) = ra0;
        *reinterpret_cast<uint4*>(&sA[sr + 32][8 * sq]) = ra1;
        *reinterpret_cast<uint4*>(&sA[sr + 64][8 * sq]) = ra2;
        *reinterpret_cast<uint4*>(&sA[sr + 96][8 * sq]) = ra3;
        *reinterpret_cast<uint4*>(&sB[sr][8 * sq]) = rb0;
        *reinterpret_cast<uint4*>(&sB[sr + 32][8 * sq]) = rb1;
        *reinterpret_cast<uint4*>(&sB[sr + 64][8 * sq]) = rb2;
        *reinterpret_cast<uint4*>(&sB[sr + 96][8 * sq]) = rb3;
    };

    f32x8_t acc[4][2];
#pragma unroll
    for (int i = 0; i < 4; ++i)
#pragma unroll
        for (int j = 0; j < 2; ++j)
            acc[i][j] = f32x8_t{0, 0, 0, 0, 0, 0, 0, 0};

    load_tile(0);
    store_tile();
    lds_barrier();

    const int ar = 64 * wm + l16;
    const int br = 32 * wn + l16;

    for (int k0 = 0; k0 < K; k0 += BK) {
        const bool more = (k0 + BK) < K;
        if (more) load_tile(k0 + BK);

#pragma unroll
        for (int ks = 0; ks < BK; ks += 16) {
            const frag_t a0 = Ops::load_frag(&sA[ar + 0][ks + k_sub]);
            const frag_t a1 = Ops::load_frag(&sA[ar + 16][ks + k_sub]);
            const frag_t a2 = Ops::load_frag(&sA[ar + 32][ks + k_sub]);
            const frag_t a3 = Ops::load_frag(&sA[ar + 48][ks + k_sub]);
            const frag_t b0 = Ops::load_frag(&sB[br + 0][ks + k_sub]);
            const frag_t b1 = Ops::load_frag(&sB[br + 16][ks + k_sub]);

            acc[0][0] = Ops::mma(a0, b0, acc[0][0]);
            acc[1][0] = Ops::mma(a1, b0, acc[1][0]);
            acc[2][0] = Ops::mma(a2, b0, acc[2][0]);
            acc[3][0] = Ops::mma(a3, b0, acc[3][0]);
            acc[0][1] = Ops::mma(a0, b1, acc[0][1]);
            acc[1][1] = Ops::mma(a1, b1, acc[1][1]);
            acc[2][1] = Ops::mma(a2, b1, acc[2][1]);
            acc[3][1] = Ops::mma(a3, b1, acc[3][1]);
        }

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
                    Y[static_cast<int64_t>(m) * N + n] = acc[i][j][e] * inv_scale;
                }
            }
        }
    }
#endif
}

extern "C" __global__ void __launch_bounds__(256)
gemm_f16_128x128_bk64(const _Float16* X, const _Float16* W, float* Y, int M, int N, int K, float inv_scale) {
    dense_gemm_128x128_bk64<_Float16>(X, W, Y, M, N, K, inv_scale);
}

extern "C" __global__ void __launch_bounds__(256)
gemm_bf16_128x128_bk64(const __bf16* X, const __bf16* W, float* Y, int M, int N, int K, float inv_scale) {
    dense_gemm_128x128_bk64<__bf16>(X, W, Y, M, N, K, inv_scale);
}

// =============================================================================
// Q8_0 SoA 128x128x64 Wave32 WMMA GEMM
// =============================================================================
static __device__ __forceinline__ uint4 dequant_q8_8_to_u4(uint2 q2, _Float16 d_h) {
    const int8_t* q = reinterpret_cast<const int8_t*>(&q2);
    const float d = static_cast<float>(d_h);
    _Float16 h[8];
#pragma unroll
    for (int i = 0; i < 8; ++i) {
        h[i] = static_cast<_Float16>(static_cast<float>(q[i]) * d);
    }
    return *reinterpret_cast<const uint4*>(h);
}

extern "C" __global__ void __launch_bounds__(256)
gemm_q8_0_soa_128x128_bk64(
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

    constexpr int BM = 128, BN = 128, BK = 64, LDK = BK + 8, GM = 8;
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

    const int sr = tid >> 3;  // 0..31
    const int sq = tid & 7;   // 0..7 (8 elems/uint4)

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

    uint4 ra0, ra1, ra2, ra3;
    uint2 q0, q1, q2, q3;
    _Float16 d0, d1, d2, d3;
    auto load_tile = [&](int k0) {
        ra0 = ldA(k0, sr); ra1 = ldA(k0, sr + 32); ra2 = ldA(k0, sr + 64); ra3 = ldA(k0, sr + 96);
        ldB_q(k0, sr, q0, d0);
        ldB_q(k0, sr + 32, q1, d1);
        ldB_q(k0, sr + 64, q2, d2);
        ldB_q(k0, sr + 96, q3, d3);
    };
    auto store_tile = [&]() {
        *reinterpret_cast<uint4*>(&sA[sr][8 * sq]) = ra0;
        *reinterpret_cast<uint4*>(&sA[sr + 32][8 * sq]) = ra1;
        *reinterpret_cast<uint4*>(&sA[sr + 64][8 * sq]) = ra2;
        *reinterpret_cast<uint4*>(&sA[sr + 96][8 * sq]) = ra3;
        *reinterpret_cast<uint4*>(&sB[sr][8 * sq]) = dequant_q8_8_to_u4(q0, d0);
        *reinterpret_cast<uint4*>(&sB[sr + 32][8 * sq]) = dequant_q8_8_to_u4(q1, d1);
        *reinterpret_cast<uint4*>(&sB[sr + 64][8 * sq]) = dequant_q8_8_to_u4(q2, d2);
        *reinterpret_cast<uint4*>(&sB[sr + 96][8 * sq]) = dequant_q8_8_to_u4(q3, d3);
    };

    f32x8_t acc[4][2];
#pragma unroll
    for (int i = 0; i < 4; ++i)
#pragma unroll
        for (int j = 0; j < 2; ++j)
            acc[i][j] = f32x8_t{0, 0, 0, 0, 0, 0, 0, 0};

    load_tile(0);
    store_tile();
    lds_barrier();

    const int ar = 64 * wm + l16;
    const int br = 32 * wn + l16;

    for (int k0 = 0; k0 < K; k0 += BK) {
        const bool more = (k0 + BK) < K;
        if (more) load_tile(k0 + BK);

#pragma unroll
        for (int ks = 0; ks < BK; ks += 16) {
            const frag_t a0 = Ops::load_frag(&sA[ar + 0][ks + k_sub]);
            const frag_t a1 = Ops::load_frag(&sA[ar + 16][ks + k_sub]);
            const frag_t a2 = Ops::load_frag(&sA[ar + 32][ks + k_sub]);
            const frag_t a3 = Ops::load_frag(&sA[ar + 48][ks + k_sub]);
            const frag_t b0 = Ops::load_frag(&sB[br + 0][ks + k_sub]);
            const frag_t b1 = Ops::load_frag(&sB[br + 16][ks + k_sub]);

            acc[0][0] = Ops::mma(a0, b0, acc[0][0]);
            acc[1][0] = Ops::mma(a1, b0, acc[1][0]);
            acc[2][0] = Ops::mma(a2, b0, acc[2][0]);
            acc[3][0] = Ops::mma(a3, b0, acc[3][0]);
            acc[0][1] = Ops::mma(a0, b1, acc[0][1]);
            acc[1][1] = Ops::mma(a1, b1, acc[1][1]);
            acc[2][1] = Ops::mma(a2, b1, acc[2][1]);
            acc[3][1] = Ops::mma(a3, b1, acc[3][1]);
        }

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
                    Y[static_cast<int64_t>(m) * N + n] = acc[i][j][e] * inv_scale;
                }
            }
        }
    }
#endif
}

// =============================================================================
// Q4KDirect helpers (144 B/sb = 36 u32/sb, 256 cols/sb)
// =============================================================================
static __device__ __forceinline__ void decode_q4k_scales(
    uint32_t sw0, uint32_t sw1, uint32_t sw2, int chunk,
    uint32_t& sc0, uint32_t& m0, uint32_t& sc1, uint32_t& m1)
{
    const bool is_hi = (chunk >= 2);
    const uint32_t sh = static_cast<uint32_t>((chunk & 1) * 16);
    const uint32_t s0_lo = (sw0 >> sh) & 63u;
    const uint32_t m0_lo = (sw1 >> sh) & 63u;
    const uint32_t s1_lo = (sw0 >> (sh + 8u)) & 63u;
    const uint32_t m1_lo = (sw1 >> (sh + 8u)) & 63u;
    const uint32_t sw2_h = sw2 >> sh;
    const uint32_t s0_hi = (sw2_h & 0x0Fu) | (((sw0 >> (sh + 6u)) & 3u) << 4);
    const uint32_t m0_hi = ((sw2_h >> 4) & 0x0Fu) | (((sw1 >> (sh + 6u)) & 3u) << 4);
    const uint32_t s1_hi = ((sw2_h >> 8) & 0x0Fu) | (((sw0 >> (sh + 14u)) & 3u) << 4);
    const uint32_t m1_hi = ((sw2_h >> 12) & 0x0Fu) | (((sw1 >> (sh + 14u)) & 3u) << 4);
    sc0 = is_hi ? s0_hi : s0_lo;
    m0 = is_hi ? m0_hi : m0_lo;
    sc1 = is_hi ? s1_hi : s1_lo;
    m1 = is_hi ? m1_hi : m1_lo;
}

static __device__ __forceinline__ void dequant_q4k_u4_to_lds(
    uint4 q4, uint4 hdr, int chunk, _Float16* dst_lo, _Float16* dst_hi)
{
    const float d = f16_bits_to_f32(static_cast<uint16_t>(hdr.x & 0xFFFFu));
    const float dmin = f16_bits_to_f32(static_cast<uint16_t>(hdr.x >> 16));
    uint32_t sc0, m0, sc1, m1;
    decode_q4k_scales(hdr.y, hdr.z, hdr.w, chunk, sc0, m0, sc1, m1);
    const float d0 = d * static_cast<float>(sc0);
    const float min0 = dmin * static_cast<float>(m0);
    const float d1 = d * static_cast<float>(sc1);
    const float min1 = dmin * static_cast<float>(m1);

    const uint32_t qw[4] = {q4.x, q4.y, q4.z, q4.w};
    _Float16 hlo0[8], hlo1[8], hhi0[8], hhi1[8];
#pragma unroll
    for (int i = 0; i < 2; ++i) {
#pragma unroll
        for (int b = 0; b < 4; ++b) {
            uint32_t byte_v = (qw[i] >> (b * 8)) & 0xFFu;
            hlo0[i * 4 + b] = static_cast<_Float16>(static_cast<float>(byte_v & 0x0Fu) * d0 - min0);
            hhi0[i * 4 + b] = static_cast<_Float16>(static_cast<float>(byte_v >> 4) * d1 - min1);
        }
    }
#pragma unroll
    for (int i = 0; i < 2; ++i) {
#pragma unroll
        for (int b = 0; b < 4; ++b) {
            uint32_t byte_v = (qw[i + 2] >> (b * 8)) & 0xFFu;
            hlo1[i * 4 + b] = static_cast<_Float16>(static_cast<float>(byte_v & 0x0Fu) * d0 - min0);
            hhi1[i * 4 + b] = static_cast<_Float16>(static_cast<float>(byte_v >> 4) * d1 - min1);
        }
    }
    *reinterpret_cast<uint4*>(dst_lo) = pack_8_f16_from_half(hlo0);
    *reinterpret_cast<uint4*>(dst_lo + 8) = pack_8_f16_from_half(hlo1);
    *reinterpret_cast<uint4*>(dst_hi) = pack_8_f16_from_half(hhi0);
    *reinterpret_cast<uint4*>(dst_hi + 8) = pack_8_f16_from_half(hhi1);
}

// =============================================================================
// Q4KDirect 128x128x64 Wave32 WMMA GEMM
// =============================================================================
extern "C" __global__ void __launch_bounds__(256)
gemm_q4k_direct_128x128_bk64(
    const _Float16* __restrict__ X,
    const uint32_t* __restrict__ W,
    float* __restrict__ Y,
    int M, int N, int K)
{
#if DUBU_HAS_WMMA
    using Ops = WmmaOps<_Float16>;
    using frag_t = typename Ops::frag_t;

    constexpr int BM = 128, BN = 128, BK = 64, LDK = BK + 8, GM = 8;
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

    const int row_stride_u32 = (K >> 8) * 36;
    const int sr = tid >> 3;  // 0..31
    const int sq = tid & 7;   // 0..7
    const int br_row = tid >> 1;  // 0..127 (2 threads/row, each loads 1 uint4 = 16 B -> 32 cols!)
    const int br_half = tid & 1;  // 0 or 1

    auto ldA = [&](int k0, int r) -> uint4 {
        const int row = m0 + r;
        if (row < M) return *reinterpret_cast<const uint4*>(X + static_cast<int64_t>(row) * K + k0 + 8 * sq);
        return make_uint4(0, 0, 0, 0);
    };

    const int wrow = n0 + br_row;
    const bool w_ok = (wrow < N);
    const uint32_t* w_row_ptr = W + static_cast<int64_t>(wrow) * row_stride_u32;

    uint4 ra0, ra1, ra2, ra3, w_hdr, w_q;
    auto load_tile = [&](int k0) {
        ra0 = ldA(k0, sr); ra1 = ldA(k0, sr + 32); ra2 = ldA(k0, sr + 64); ra3 = ldA(k0, sr + 96);
        const int sb = k0 >> 8;
        const int chunk = (k0 >> 6) & 3;
        const int sb_off = sb * 36;
        if (w_ok) {
            w_hdr = *reinterpret_cast<const uint4*>(w_row_ptr + sb_off);
            w_q = *reinterpret_cast<const uint4*>(w_row_ptr + sb_off + 4 + chunk * 8 + br_half * 4);
        } else {
            w_hdr = make_uint4(0, 0, 0, 0);
            w_q = make_uint4(0, 0, 0, 0);
        }
    };
    auto store_tile = [&](int chunk) {
        *reinterpret_cast<uint4*>(&sA[sr][8 * sq]) = ra0;
        *reinterpret_cast<uint4*>(&sA[sr + 32][8 * sq]) = ra1;
        *reinterpret_cast<uint4*>(&sA[sr + 64][8 * sq]) = ra2;
        *reinterpret_cast<uint4*>(&sA[sr + 96][8 * sq]) = ra3;
        dequant_q4k_u4_to_lds(
            w_q, w_hdr, chunk,
            &sB[br_row][br_half * 16],
            &sB[br_row][32 + br_half * 16]);
    };

    f32x8_t acc[4][2];
#pragma unroll
    for (int i = 0; i < 4; ++i)
#pragma unroll
        for (int j = 0; j < 2; ++j)
            acc[i][j] = f32x8_t{0, 0, 0, 0, 0, 0, 0, 0};

    load_tile(0);
    store_tile(0);
    lds_barrier();

    const int ar = 64 * wm + l16;
    const int br = 32 * wn + l16;

    for (int k0 = 0; k0 < K; k0 += BK) {
        const bool more = (k0 + BK) < K;
        if (more) load_tile(k0 + BK);

#pragma unroll
        for (int ks = 0; ks < BK; ks += 16) {
            const frag_t a0 = Ops::load_frag(&sA[ar + 0][ks + k_sub]);
            const frag_t a1 = Ops::load_frag(&sA[ar + 16][ks + k_sub]);
            const frag_t a2 = Ops::load_frag(&sA[ar + 32][ks + k_sub]);
            const frag_t a3 = Ops::load_frag(&sA[ar + 48][ks + k_sub]);
            const frag_t b0 = Ops::load_frag(&sB[br + 0][ks + k_sub]);
            const frag_t b1 = Ops::load_frag(&sB[br + 16][ks + k_sub]);

            acc[0][0] = Ops::mma(a0, b0, acc[0][0]);
            acc[1][0] = Ops::mma(a1, b0, acc[1][0]);
            acc[2][0] = Ops::mma(a2, b0, acc[2][0]);
            acc[3][0] = Ops::mma(a3, b0, acc[3][0]);
            acc[0][1] = Ops::mma(a0, b1, acc[0][1]);
            acc[1][1] = Ops::mma(a1, b1, acc[1][1]);
            acc[2][1] = Ops::mma(a2, b1, acc[2][1]);
            acc[3][1] = Ops::mma(a3, b1, acc[3][1]);
        }

        if (more) {
            lds_barrier();
            store_tile(((k0 + BK) >> 6) & 3);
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
#endif
}

// =============================================================================
// Fused Q4KDirect 128x64x64 Wave32 WMMA Gate + Up + SwiGLU
// sB[0..64] = gate, sB[64..128] = up -> reuses sA once for both!
// =============================================================================
extern "C" __global__ void __launch_bounds__(256)
gemm_q4k_direct_gate_up_swiglu_128x64_bk64(
    const _Float16* __restrict__ X,
    const uint32_t* __restrict__ G,
    const uint32_t* __restrict__ U,
    float* __restrict__ Y,
    int M, int N, int K)
{
#if DUBU_HAS_WMMA
    using Ops = WmmaOps<_Float16>;
    using frag_t = typename Ops::frag_t;

    constexpr int BM = 128, BN = 64, BK = 64, LDK = BK + 8, GM = 8;
    __shared__ _Float16 sA[BM][LDK] __attribute__((aligned(16)));
    __shared__ _Float16 sB[128][LDK] __attribute__((aligned(16)));

    const int tid = threadIdx.x;
    const int lane = tid & 31;
    const int wave = tid >> 5;
    const int l16 = lane & 15;
    const int hi = lane >> 4;
    const int k_sub = wmma_k_offset(hi);
    const int wm = wave & 3;   // 4 along M (32 rows each = 2x16)
    const int wn = wave >> 2;  // 2 along N (32 cols each = 2x16)

    const int num_m = (M + BM - 1) / BM;
    const int num_n = (N + BN - 1) / BN;
    const int b = static_cast<int>(blockIdx.x);
    const int group = b / (GM * num_n);
    const int first_m = group * GM;
    const int gsize = min(GM, num_m - first_m);
    const int rem = b % (GM * num_n);
    const int m0 = (first_m + rem % gsize) * BM;
    const int n0 = (rem / gsize) * BN;

    const int row_stride_u32 = (K >> 8) * 36;
    const int sr = tid >> 3;  // 0..31
    const int sq = tid & 7;   // 0..7
    const int br_idx = tid >> 1;  // 0..127 (0..63 gate, 64..127 up)
    const int br_half = tid & 1;
    const bool is_up = (br_idx >= 64);
    const int wrow = n0 + (br_idx & 63);
    const bool w_ok = (wrow < N);
    const uint32_t* w_row_ptr = (is_up ? U : G) + static_cast<int64_t>(wrow) * row_stride_u32;

    auto ldA = [&](int k0, int r) -> uint4 {
        const int row = m0 + r;
        if (row < M) return *reinterpret_cast<const uint4*>(X + static_cast<int64_t>(row) * K + k0 + 8 * sq);
        return make_uint4(0, 0, 0, 0);
    };

    uint4 ra0, ra1, ra2, ra3, w_hdr, w_q;
    auto load_tile = [&](int k0) {
        ra0 = ldA(k0, sr); ra1 = ldA(k0, sr + 32); ra2 = ldA(k0, sr + 64); ra3 = ldA(k0, sr + 96);
        const int sb = k0 >> 8;
        const int chunk = (k0 >> 6) & 3;
        const int sb_off = sb * 36;
        if (w_ok) {
            w_hdr = *reinterpret_cast<const uint4*>(w_row_ptr + sb_off);
            w_q = *reinterpret_cast<const uint4*>(w_row_ptr + sb_off + 4 + chunk * 8 + br_half * 4);
        } else {
            w_hdr = make_uint4(0, 0, 0, 0);
            w_q = make_uint4(0, 0, 0, 0);
        }
    };
    auto store_tile = [&](int chunk) {
        *reinterpret_cast<uint4*>(&sA[sr][8 * sq]) = ra0;
        *reinterpret_cast<uint4*>(&sA[sr + 32][8 * sq]) = ra1;
        *reinterpret_cast<uint4*>(&sA[sr + 64][8 * sq]) = ra2;
        *reinterpret_cast<uint4*>(&sA[sr + 96][8 * sq]) = ra3;
        dequant_q4k_u4_to_lds(
            w_q, w_hdr, chunk,
            &sB[br_idx][br_half * 16],
            &sB[br_idx][32 + br_half * 16]);
    };

    f32x8_t g_acc[2][2], u_acc[2][2];
#pragma unroll
    for (int i = 0; i < 2; ++i)
#pragma unroll
        for (int j = 0; j < 2; ++j) {
            g_acc[i][j] = f32x8_t{0, 0, 0, 0, 0, 0, 0, 0};
            u_acc[i][j] = f32x8_t{0, 0, 0, 0, 0, 0, 0, 0};
        }

    load_tile(0);
    store_tile(0);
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
            const frag_t g0 = Ops::load_frag(&sB[br + 0][ks + k_sub]);
            const frag_t g1 = Ops::load_frag(&sB[br + 16][ks + k_sub]);
            const frag_t u0 = Ops::load_frag(&sB[64 + br + 0][ks + k_sub]);
            const frag_t u1 = Ops::load_frag(&sB[64 + br + 16][ks + k_sub]);

            g_acc[0][0] = Ops::mma(a0, g0, g_acc[0][0]);
            g_acc[1][0] = Ops::mma(a1, g0, g_acc[1][0]);
            g_acc[0][1] = Ops::mma(a0, g1, g_acc[0][1]);
            g_acc[1][1] = Ops::mma(a1, g1, g_acc[1][1]);
            u_acc[0][0] = Ops::mma(a0, u0, u_acc[0][0]);
            u_acc[1][0] = Ops::mma(a1, u0, u_acc[1][0]);
            u_acc[0][1] = Ops::mma(a0, u1, u_acc[0][1]);
            u_acc[1][1] = Ops::mma(a1, u1, u_acc[1][1]);
        }

        if (more) {
            lds_barrier();
            store_tile(((k0 + BK) >> 6) & 3);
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
                    Y[static_cast<int64_t>(m) * N + n] = silu_f32(g_acc[i][j][e]) * u_acc[i][j][e];
                }
            }
        }
    }
#endif
}

// =============================================================================
// Q6KSoA helpers (ql: n_sub*2 u32/row, qh: n_sub u32/row, scales: n_sub/2 u32/row)
// =============================================================================
static __device__ __forceinline__ void dequant_q6k_16_to_lds(
    uint2 ql2, uint32_t qh_w, float d, _Float16* dst16)
{
    _Float16 h0[8], h1[8];
#pragma unroll
    for (int wi = 0; wi < 2; ++wi) {
        const uint32_t ql_w = (wi == 0) ? ql2.x : ql2.y;
        const uint32_t qh_base = static_cast<uint32_t>(wi * 16);
        _Float16* hd = (wi == 0) ? h0 : h1;
#pragma unroll
        for (int i = 0; i < 8; ++i) {
            const uint32_t q_u6 = ((ql_w >> (i * 4)) & 0x0Fu) | (((qh_w >> (qh_base + i * 2)) & 0x03u) << 4);
            hd[i] = static_cast<_Float16>((static_cast<float>(q_u6) - 32.0f) * d);
        }
    }
    *reinterpret_cast<uint4*>(dst16) = pack_8_f16_from_half(h0);
    *reinterpret_cast<uint4*>(dst16 + 8) = pack_8_f16_from_half(h1);
}

static __device__ __forceinline__ void load_q6k_32(
    const uint32_t* ql_row, const uint32_t* qh_row, const uint32_t* sc_row,
    bool ok, int s_blk32, uint4& ql_out, uint2& qh_out, uint32_t& sc_out)
{
    if (ok) {
        ql_out = *reinterpret_cast<const uint4*>(ql_row + s_blk32 * 4);
        qh_out = *reinterpret_cast<const uint2*>(qh_row + s_blk32 * 2);
        sc_out = sc_row[s_blk32];
    } else {
        ql_out = make_uint4(0, 0, 0, 0);
        qh_out = make_uint2(0, 0);
        sc_out = 0u;
    }
}

extern "C" __global__ void __launch_bounds__(256)
gemm_q6k_soa_128x128_bk64(
    const _Float16* __restrict__ X,
    const uint32_t* __restrict__ ql,
    const uint32_t* __restrict__ qh,
    const uint32_t* __restrict__ scales,
    float* __restrict__ Y,
    int M, int N, int K)
{
#if DUBU_HAS_WMMA
    using Ops = WmmaOps<_Float16>;
    using frag_t = typename Ops::frag_t;

    constexpr int BM = 128, BN = 128, BK = 64, LDK = BK + 8, GM = 8;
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

    const int n_sub = (K >> 8) * 16;
    const int ql_stride = n_sub * 2;
    const int sc_stride = n_sub >> 1;
    const int sr = tid >> 3;
    const int sq = tid & 7;
    const int br_row = tid >> 1;   // 0..127
    const int br_half = tid & 1;   // 0..1 -> 32 cols each
    const int wrow = n0 + br_row;
    const bool w_ok = (wrow < N);
    const uint32_t* ql_row = ql + static_cast<int64_t>(wrow) * ql_stride;
    const uint32_t* qh_row = qh + static_cast<int64_t>(wrow) * n_sub;
    const uint32_t* sc_row = scales + static_cast<int64_t>(wrow) * sc_stride;

    auto ldA = [&](int k0, int r) -> uint4 {
        const int row = m0 + r;
        if (row < M) return *reinterpret_cast<const uint4*>(X + static_cast<int64_t>(row) * K + k0 + 8 * sq);
        return make_uint4(0, 0, 0, 0);
    };

    uint4 ra0, ra1, ra2, ra3, w_ql;
    uint2 w_qh;
    uint32_t w_sc;
    auto load_tile = [&](int k0) {
        ra0 = ldA(k0, sr); ra1 = ldA(k0, sr + 32); ra2 = ldA(k0, sr + 64); ra3 = ldA(k0, sr + 96);
        load_q6k_32(ql_row, qh_row, sc_row, w_ok, (k0 >> 5) + br_half, w_ql, w_qh, w_sc);
    };
    auto store_tile = [&]() {
        *reinterpret_cast<uint4*>(&sA[sr][8 * sq]) = ra0;
        *reinterpret_cast<uint4*>(&sA[sr + 32][8 * sq]) = ra1;
        *reinterpret_cast<uint4*>(&sA[sr + 64][8 * sq]) = ra2;
        *reinterpret_cast<uint4*>(&sA[sr + 96][8 * sq]) = ra3;
        const float d0 = f16_bits_to_f32(static_cast<uint16_t>(w_sc & 0xFFFFu));
        const float d1 = f16_bits_to_f32(static_cast<uint16_t>(w_sc >> 16));
        dequant_q6k_16_to_lds(make_uint2(w_ql.x, w_ql.y), w_qh.x, d0, &sB[br_row][br_half * 32]);
        dequant_q6k_16_to_lds(make_uint2(w_ql.z, w_ql.w), w_qh.y, d1, &sB[br_row][br_half * 32 + 16]);
    };

    f32x8_t acc[4][2];
#pragma unroll
    for (int i = 0; i < 4; ++i)
#pragma unroll
        for (int j = 0; j < 2; ++j)
            acc[i][j] = f32x8_t{0, 0, 0, 0, 0, 0, 0, 0};

    load_tile(0);
    store_tile();
    lds_barrier();

    const int ar = 64 * wm + l16;
    const int br = 32 * wn + l16;

    for (int k0 = 0; k0 < K; k0 += BK) {
        const bool more = (k0 + BK) < K;
        if (more) load_tile(k0 + BK);

#pragma unroll
        for (int ks = 0; ks < BK; ks += 16) {
            const frag_t a0 = Ops::load_frag(&sA[ar + 0][ks + k_sub]);
            const frag_t a1 = Ops::load_frag(&sA[ar + 16][ks + k_sub]);
            const frag_t a2 = Ops::load_frag(&sA[ar + 32][ks + k_sub]);
            const frag_t a3 = Ops::load_frag(&sA[ar + 48][ks + k_sub]);
            const frag_t b0 = Ops::load_frag(&sB[br + 0][ks + k_sub]);
            const frag_t b1 = Ops::load_frag(&sB[br + 16][ks + k_sub]);

            acc[0][0] = Ops::mma(a0, b0, acc[0][0]);
            acc[1][0] = Ops::mma(a1, b0, acc[1][0]);
            acc[2][0] = Ops::mma(a2, b0, acc[2][0]);
            acc[3][0] = Ops::mma(a3, b0, acc[3][0]);
            acc[0][1] = Ops::mma(a0, b1, acc[0][1]);
            acc[1][1] = Ops::mma(a1, b1, acc[1][1]);
            acc[2][1] = Ops::mma(a2, b1, acc[2][1]);
            acc[3][1] = Ops::mma(a3, b1, acc[3][1]);
        }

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
#endif
}

extern "C" __global__ void __launch_bounds__(256)
gemm_q6k_soa_gate_up_swiglu_128x64_bk64(
    const _Float16* __restrict__ X,
    const uint32_t* __restrict__ g_ql,
    const uint32_t* __restrict__ g_qh,
    const uint32_t* __restrict__ g_sc,
    const uint32_t* __restrict__ u_ql,
    const uint32_t* __restrict__ u_qh,
    const uint32_t* __restrict__ u_sc,
    float* __restrict__ Y,
    int M, int N, int K)
{
#if DUBU_HAS_WMMA
    using Ops = WmmaOps<_Float16>;
    using frag_t = typename Ops::frag_t;

    constexpr int BM = 128, BN = 64, BK = 64, LDK = BK + 8, GM = 8;
    __shared__ _Float16 sA[BM][LDK] __attribute__((aligned(16)));
    __shared__ _Float16 sB[128][LDK] __attribute__((aligned(16)));

    const int tid = threadIdx.x;
    const int lane = tid & 31;
    const int wave = tid >> 5;
    const int l16 = lane & 15;
    const int hi = lane >> 4;
    const int k_sub = wmma_k_offset(hi);
    const int wm = wave & 3;
    const int wn = wave >> 2;

    const int num_m = (M + BM - 1) / BM;
    const int num_n = (N + BN - 1) / BN;
    const int b = static_cast<int>(blockIdx.x);
    const int group = b / (GM * num_n);
    const int first_m = group * GM;
    const int gsize = min(GM, num_m - first_m);
    const int rem = b % (GM * num_n);
    const int m0 = (first_m + rem % gsize) * BM;
    const int n0 = (rem / gsize) * BN;

    const int n_sub = (K >> 8) * 16;
    const int ql_stride = n_sub * 2;
    const int sc_stride = n_sub >> 1;
    const int sr = tid >> 3;
    const int sq = tid & 7;
    const int br_idx = tid >> 1;   // 0..63 gate, 64..127 up
    const int br_half = tid & 1;
    const bool is_up = (br_idx >= 64);
    const int wrow = n0 + (br_idx & 63);
    const bool w_ok = (wrow < N);
    const uint32_t* ql_row = (is_up ? u_ql : g_ql) + static_cast<int64_t>(wrow) * ql_stride;
    const uint32_t* qh_row = (is_up ? u_qh : g_qh) + static_cast<int64_t>(wrow) * n_sub;
    const uint32_t* sc_row = (is_up ? u_sc : g_sc) + static_cast<int64_t>(wrow) * sc_stride;

    auto ldA = [&](int k0, int r) -> uint4 {
        const int row = m0 + r;
        if (row < M) return *reinterpret_cast<const uint4*>(X + static_cast<int64_t>(row) * K + k0 + 8 * sq);
        return make_uint4(0, 0, 0, 0);
    };

    uint4 ra0, ra1, ra2, ra3, w_ql;
    uint2 w_qh;
    uint32_t w_sc;
    auto load_tile = [&](int k0) {
        ra0 = ldA(k0, sr); ra1 = ldA(k0, sr + 32); ra2 = ldA(k0, sr + 64); ra3 = ldA(k0, sr + 96);
        load_q6k_32(ql_row, qh_row, sc_row, w_ok, (k0 >> 5) + br_half, w_ql, w_qh, w_sc);
    };
    auto store_tile = [&]() {
        *reinterpret_cast<uint4*>(&sA[sr][8 * sq]) = ra0;
        *reinterpret_cast<uint4*>(&sA[sr + 32][8 * sq]) = ra1;
        *reinterpret_cast<uint4*>(&sA[sr + 64][8 * sq]) = ra2;
        *reinterpret_cast<uint4*>(&sA[sr + 96][8 * sq]) = ra3;
        const float d0 = f16_bits_to_f32(static_cast<uint16_t>(w_sc & 0xFFFFu));
        const float d1 = f16_bits_to_f32(static_cast<uint16_t>(w_sc >> 16));
        dequant_q6k_16_to_lds(make_uint2(w_ql.x, w_ql.y), w_qh.x, d0, &sB[br_idx][br_half * 32]);
        dequant_q6k_16_to_lds(make_uint2(w_ql.z, w_ql.w), w_qh.y, d1, &sB[br_idx][br_half * 32 + 16]);
    };

    f32x8_t g_acc[2][2], u_acc[2][2];
#pragma unroll
    for (int i = 0; i < 2; ++i)
#pragma unroll
        for (int j = 0; j < 2; ++j) {
            g_acc[i][j] = f32x8_t{0, 0, 0, 0, 0, 0, 0, 0};
            u_acc[i][j] = f32x8_t{0, 0, 0, 0, 0, 0, 0, 0};
        }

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
            const frag_t g0 = Ops::load_frag(&sB[br + 0][ks + k_sub]);
            const frag_t g1 = Ops::load_frag(&sB[br + 16][ks + k_sub]);
            const frag_t u0 = Ops::load_frag(&sB[64 + br + 0][ks + k_sub]);
            const frag_t u1 = Ops::load_frag(&sB[64 + br + 16][ks + k_sub]);

            g_acc[0][0] = Ops::mma(a0, g0, g_acc[0][0]);
            g_acc[1][0] = Ops::mma(a1, g0, g_acc[1][0]);
            g_acc[0][1] = Ops::mma(a0, g1, g_acc[0][1]);
            g_acc[1][1] = Ops::mma(a1, g1, g_acc[1][1]);
            u_acc[0][0] = Ops::mma(a0, u0, u_acc[0][0]);
            u_acc[1][0] = Ops::mma(a1, u0, u_acc[1][0]);
            u_acc[0][1] = Ops::mma(a0, u1, u_acc[0][1]);
            u_acc[1][1] = Ops::mma(a1, u1, u_acc[1][1]);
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
                    Y[static_cast<int64_t>(m) * N + n] = silu_f32(g_acc[i][j][e]) * u_acc[i][j][e];
                }
            }
        }
    }
#endif
}

static __device__ __forceinline__ float fast_exp2(float x) {
#if __has_builtin(__builtin_amdgcn_exp2f)
    return __builtin_amdgcn_exp2f(x);
#else
    return exp2f(x);
#endif
}

// =============================================================================
// Bidirectional Zero-LDS Wave32 WMMA FlashAttention-2
// Pre-packs Q/K as [head, tile, D/16, 16(row), 16(d)] and V as [kv_head, k_tile, D/16, 16(d), 16(k)].
// Computes S^T = K @ Q^T and O^T = V^T @ P^T entirely in registers (0 B LDS, 0 barriers).
// =============================================================================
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
"#;
