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
typedef int32_t i32x8_t __attribute__((ext_vector_type(8)));
typedef int8_t i8x16_t __attribute__((ext_vector_type(16)));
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

// Conversion kernels: float4 -> 4 x f16 / 4 x bf16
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

// Dense 128x128x64 Wave32 WMMA GEMM template (FP16 / BF16 native)
// Y[M, N] = inv_scale * X[M, K] @ W[N, K]^T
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

// Q8_0 SoA 128x128x64 Wave32 WMMA GEMM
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

// Q4KDirect helpers (144 B/sb = 36 u32/sb, 256 cols/sb)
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

// Q4KDirect 128x128x64 Wave32 WMMA GEMM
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

// Fused Q4KDirect 128x64x64 Wave32 WMMA Gate + Up + SwiGLU
// sB[0..64] = gate, sB[64..128] = up -> reuses sA once for both!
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

// Q6KSoA helpers (ql: n_sub*2 u32/row, qh: n_sub u32/row, scales: n_sub/2 u32/row)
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
    unsigned int u = __float_as_uint(x);
    return ((u & 0x7FFFFFFFu) < 0x7F800000u)
        ? ((u + 0x7FFFu + ((u >> 16) & 1u)) >> 16)
        : (u >> 16);
}

__device__ __forceinline__ unsigned int pack_bf16_pair_rne(float a, float b) {
    unsigned int ra = f32_to_bf16_rne(a);
    unsigned int rb = f32_to_bf16_rne(b);
    return (ra & 0xFFFFu) | ((rb & 0xFFFFu) << 16);
}

extern "C" __global__ void __launch_bounds__(256)
pack_f32_to_bf16_u32_fast(
    const float* __restrict__ src,
    unsigned int* __restrict__ dst,
    int n_pairs)
{
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if ((n_pairs & 3) == 0 && ((reinterpret_cast<uint64_t>(src) & 15u) == 0)
        && ((reinterpret_cast<uint64_t>(dst) & 15u) == 0)) {
        int n_vec4 = n_pairs >> 2;
        if (idx < n_vec4) {
            const float4* src4 = reinterpret_cast<const float4*>(src);
            float4 v0 = src4[idx * 2];
            float4 v1 = src4[idx * 2 + 1];
            uint4 o;
            o.x = pack_bf16_pair_rne(v0.x, v0.y);
            o.y = pack_bf16_pair_rne(v0.z, v0.w);
            o.z = pack_bf16_pair_rne(v1.x, v1.y);
            o.w = pack_bf16_pair_rne(v1.z, v1.w);
            reinterpret_cast<uint4*>(dst)[idx] = o;
        }
        return;
    }
    if (idx < n_pairs) {
        dst[idx] = pack_bf16_pair_rne(src[idx * 2], src[idx * 2 + 1]);
    }
}

extern "C" __global__ void __launch_bounds__(256)
pack_f32_to_bf16_u32_fast_doorbell(
    const float* __restrict__ src,
    unsigned int* __restrict__ dst,
    int n_pairs,
    unsigned int* done_counter,
    unsigned long long* doorbell,
    unsigned long long seq,
    unsigned int target_done)
{
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if ((n_pairs & 3) == 0 && ((reinterpret_cast<uint64_t>(src) & 15u) == 0)
        && ((reinterpret_cast<uint64_t>(dst) & 15u) == 0)) {
        int n_vec4 = n_pairs >> 2;
        if (idx < n_vec4) {
            const float4* src4 = reinterpret_cast<const float4*>(src);
            float4 v0 = src4[idx * 2];
            float4 v1 = src4[idx * 2 + 1];
            uint4 o;
            o.x = pack_bf16_pair_rne(v0.x, v0.y);
            o.y = pack_bf16_pair_rne(v0.z, v0.w);
            o.z = pack_bf16_pair_rne(v1.x, v1.y);
            o.w = pack_bf16_pair_rne(v1.z, v1.w);
            reinterpret_cast<uint4*>(dst)[idx] = o;
        }
    } else if (idx < n_pairs) {
        dst[idx] = pack_bf16_pair_rne(src[idx * 2], src[idx * 2 + 1]);
    }
    __syncthreads();
    if (threadIdx.x == 0) {
        __threadfence_system();
        if (atomicAdd_system(done_counter, 1u) + 1u == target_done) {
            __threadfence_system();
            __atomic_store_n(doorbell, seq, __ATOMIC_RELEASE);
        }
    }
}

extern "C" __global__ void __launch_bounds__(256)
add_f32_with_bf16_u32_fast(
    float* __restrict__ dst,
    const unsigned int* __restrict__ peer_bf16,
    int n_pairs)
{
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if ((n_pairs & 3) == 0 && ((reinterpret_cast<uint64_t>(dst) & 15u) == 0)
        && ((reinterpret_cast<uint64_t>(peer_bf16) & 15u) == 0)) {
        int n_vec4 = n_pairs >> 2;
        if (idx < n_vec4) {
            uint4 p = reinterpret_cast<const uint4*>(peer_bf16)[idx];
            float4* dst4 = reinterpret_cast<float4*>(dst);
            float4 d0 = dst4[idx * 2];
            float4 d1 = dst4[idx * 2 + 1];
            d0.x += __uint_as_float((p.x & 0xFFFFu) << 16);
            d0.y += __uint_as_float(p.x & 0xFFFF0000u);
            d0.z += __uint_as_float((p.y & 0xFFFFu) << 16);
            d0.w += __uint_as_float(p.y & 0xFFFF0000u);
            d1.x += __uint_as_float((p.z & 0xFFFFu) << 16);
            d1.y += __uint_as_float(p.z & 0xFFFF0000u);
            d1.z += __uint_as_float((p.w & 0xFFFFu) << 16);
            d1.w += __uint_as_float(p.w & 0xFFFF0000u);
            dst4[idx * 2] = d0;
            dst4[idx * 2 + 1] = d1;
        }
        return;
    }
    if (idx < n_pairs) {
        unsigned int p = peer_bf16[idx];
        dst[idx * 2] += __uint_as_float((p & 0xFFFFu) << 16);
        dst[idx * 2 + 1] += __uint_as_float(p & 0xFFFF0000u);
    }
}

extern "C" __global__ void __launch_bounds__(256)
copy_u32_fast(
    const unsigned int* __restrict__ src,
    unsigned int* __restrict__ dst,
    int n_u32)
{
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if ((n_u32 & 3) == 0 && ((reinterpret_cast<uint64_t>(src) & 15u) == 0)
        && ((reinterpret_cast<uint64_t>(dst) & 15u) == 0)) {
        int n_vec4 = n_u32 >> 2;
        if (idx < n_vec4) {
            reinterpret_cast<uint4*>(dst)[idx] = reinterpret_cast<const uint4*>(src)[idx];
        }
        return;
    }
    if (idx < n_u32) {
        dst[idx] = src[idx];
    }
}

// Phase 2: Single-Pass Combined-sdot4 Wave32 Decode GEMV & MoE Kernels

__device__ __forceinline__ uint32_t spread2_x4(uint32_t w) {
    uint32_t v = w & 0xFFu;
    v = (v | (v << 12)) & 0x000F000Fu;
    v = (v | (v << 6)) & 0x03030303u;
    return v;
}

__device__ __forceinline__ uint32_t spread1_x4(uint32_t w) {
    uint32_t v = w & 0x0Fu;
    v = (v | (v << 14)) & 0x00030003u;
    v = (v | (v << 7)) & 0x01010101u;
    return v;
}

__device__ __forceinline__ int32_t sdot4_i8(uint32_t a, uint32_t b, int32_t c) {
#if DUBU_HAS_WMMA
    return __builtin_amdgcn_sudot4(true, static_cast<int32_t>(a), true, static_cast<int32_t>(b), c, false);
#else
    int32_t acc = c;
#pragma unroll
    for (int i = 0; i < 4; ++i) {
        int8_t ai = static_cast<int8_t>((a >> (i * 8)) & 0xFFu);
        int8_t bi = static_cast<int8_t>((b >> (i * 8)) & 0xFFu);
        acc += static_cast<int32_t>(ai) * static_cast<int32_t>(bi);
    }
    return acc;
#endif
}

__device__ __forceinline__ float unpack_ue5m3_f32(uint32_t byte) {
    uint32_t b = byte & 0xFFu;
    uint32_t bits = (((b >> 3) + 110u) << 23) | ((b & 7u) << 20);
    return (b == 0u) ? 0.0f : __uint_as_float(bits);
}

__device__ __forceinline__ float wave32_sum(float v) {
    v += __shfl_xor(v, 16, 32);
    v += __shfl_xor(v, 8, 32);
    v += __shfl_xor(v, 4, 32);
    v += __shfl_xor(v, 2, 32);
    v += __shfl_xor(v, 1, 32);
    return v;
}

__device__ __forceinline__ int32_t wave32_sum_i32(int32_t v) {
    v += __shfl_xor(v, 16, 32);
    v += __shfl_xor(v, 8, 32);
    v += __shfl_xor(v, 4, 32);
    v += __shfl_xor(v, 2, 32);
    v += __shfl_xor(v, 1, 32);
    return v;
}

__device__ __forceinline__ float tanh_safe_f32(float x) {
    float ax = fabsf(x);
    float e = expf(-2.0f * ax);
    float mag = (1.0f - e) / (1.0f + e);
    return (x < 0.0f) ? -mag : mag;
}

__device__ __forceinline__ float moe_act_val_f32(float g, float u, float p0, float p1, int act_type) {
    if (act_type == 0) {
        return (g / (1.0f + expf(-g))) * u;
    } else if (act_type == 1) {
        float gc = fminf(g, p1);
        float uc = fmaxf(fminf(u, p1), -p1);
        float glu = gc / (1.0f + expf(-gc * p0));
        return (uc + 1.0f) * glu;
    } else if (act_type == 2) {
        float sig = 1.0f / (1.0f + expf(-g));
        float safe_p0 = fmaxf(p0, 1.0e-6f);
        float act = ((p0 > 0.0f) ? (p0 * tanh_safe_f32(g / safe_p0)) : g) * sig;
        float lin = (p1 > 0.0f) ? (p1 * tanh_safe_f32(u / p1)) : u;
        return act * lin;
    } else if (act_type == 3) {
        float gc = fminf(g, p1);
        float uc = fmaxf(fminf(u, p1), -p1);
        return (gc / (1.0f + expf(-gc))) * uc;
    } else {
        if (u <= 0.0f) return 0.0f;
        float c = (p1 > 0.0f) ? (p1 * tanh_safe_f32(u / p1)) : u;
        return c * c;
    }
}

__device__ __forceinline__ void wave32_fwht32_q8_1_blocksum(
    const float* sh_fwht,
    int lane,
    size_t out_blk,
    uint32_t* act_q8_qs,
    float* act_q8_scales,
    int32_t* act_q8_sums)
{
    float v = sh_fwht[lane];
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
    v *= 0.1767766952966369f;

    float amax = fabsf(v);
    amax = fmaxf(amax, __shfl_xor(amax, 1, 32));
    amax = fmaxf(amax, __shfl_xor(amax, 2, 32));
    amax = fmaxf(amax, __shfl_xor(amax, 4, 32));
    amax = fmaxf(amax, __shfl_xor(amax, 8, 32));
    amax = fmaxf(amax, __shfl_xor(amax, 16, 32));

    float d = amax / 127.0f;
    float inv_d = (amax > 0.0f) ? (127.0f / amax) : 0.0f;
    float r = rintf(v * inv_d);
    if (r > 127.0f) r = 127.0f;
    if (r < -127.0f) r = -127.0f;
    int32_t q = static_cast<int32_t>(r);

    uint32_t b0 = static_cast<uint32_t>(q) & 0xFFu;
    uint32_t b1 = __shfl_xor(b0, 1, 32);
    uint32_t pair = b0 | (b1 << 8);
    uint32_t pair_hi = __shfl_xor(pair, 2, 32);
    int32_t qsum = wave32_sum_i32(q);
    if ((lane & 3) == 0) {
        act_q8_qs[out_blk * 8u + static_cast<size_t>(lane >> 2)] = pair | (pair_hi << 16);
    }
    if (lane == 0) {
        act_q8_scales[out_blk] = d;
        act_q8_sums[out_blk] = qsum;
    }
}

__device__ __forceinline__ int32_t u3_u2_dot_blk32(
    uint4 v2_0, uint4 v2_1, uint4 v1,
    uint4 xv0, uint4 xv1,
    int r, int has_b1)
{
    uint32_t w0 = (r == 0) ? v2_0.x : ((r == 1) ? v2_0.y : ((r == 2) ? v2_0.z : v2_0.w));
    uint32_t w1 = (r == 0) ? v2_1.x : ((r == 1) ? v2_1.y : ((r == 2) ? v2_1.z : v2_1.w));
    uint32_t m  = has_b1 ? ((r == 0) ? v1.x : ((r == 1) ? v1.y : ((r == 2) ? v1.z : v1.w))) : 0u;
    int32_t acc = 0;
    if (has_b1) {
        acc = sdot4_i8((spread2_x4(w0)       << 1) | spread1_x4(m),       xv0.x, acc);
        acc = sdot4_i8((spread2_x4(w0 >> 8)  << 1) | spread1_x4(m >> 4),  xv0.y, acc);
        acc = sdot4_i8((spread2_x4(w0 >> 16) << 1) | spread1_x4(m >> 8),  xv0.z, acc);
        acc = sdot4_i8((spread2_x4(w0 >> 24) << 1) | spread1_x4(m >> 12), xv0.w, acc);
        acc = sdot4_i8((spread2_x4(w1)       << 1) | spread1_x4(m >> 16), xv1.x, acc);
        acc = sdot4_i8((spread2_x4(w1 >> 8)  << 1) | spread1_x4(m >> 20), xv1.y, acc);
        acc = sdot4_i8((spread2_x4(w1 >> 16) << 1) | spread1_x4(m >> 24), xv1.z, acc);
        acc = sdot4_i8((spread2_x4(w1 >> 24) << 1) | spread1_x4(m >> 28), xv1.w, acc);
    } else {
        acc = sdot4_i8(spread2_x4(w0),       xv0.x, acc);
        acc = sdot4_i8(spread2_x4(w0 >> 8),  xv0.y, acc);
        acc = sdot4_i8(spread2_x4(w0 >> 16), xv0.z, acc);
        acc = sdot4_i8(spread2_x4(w0 >> 24), xv0.w, acc);
        acc = sdot4_i8(spread2_x4(w1),       xv1.x, acc);
        acc = sdot4_i8(spread2_x4(w1 >> 8),  xv1.y, acc);
        acc = sdot4_i8(spread2_x4(w1 >> 16), xv1.z, acc);
        acc = sdot4_i8(spread2_x4(w1 >> 24), xv1.w, acc);
    }
    return acc;
}

__device__ __forceinline__ int32_t uprog24_dot_blk32(
    uint2 h, uint2 l, uint4 xv0, uint4 xv1)
{
    int32_t acc = 0;
    acc = sdot4_i8((spread2_x4(h.x)       << 2) | spread2_x4(l.x),       xv0.x, acc);
    acc = sdot4_i8((spread2_x4(h.x >> 8)  << 2) | spread2_x4(l.x >> 8),  xv0.y, acc);
    acc = sdot4_i8((spread2_x4(h.x >> 16) << 2) | spread2_x4(l.x >> 16), xv0.z, acc);
    acc = sdot4_i8((spread2_x4(h.x >> 24) << 2) | spread2_x4(l.x >> 24), xv0.w, acc);
    acc = sdot4_i8((spread2_x4(h.y)       << 2) | spread2_x4(l.y),       xv1.x, acc);
    acc = sdot4_i8((spread2_x4(h.y >> 8)  << 2) | spread2_x4(l.y >> 8),  xv1.y, acc);
    acc = sdot4_i8((spread2_x4(h.y >> 16) << 2) | spread2_x4(l.y >> 16), xv1.z, acc);
    acc = sdot4_i8((spread2_x4(h.y >> 24) << 2) | spread2_x4(l.y >> 24), xv1.w, acc);
    return acc;
}

// 1. MoE Stage-1 U3Sliced/U2I8 single-pass sdot4 (8 waves/WG = 32 output rows, 0 rq loop)
extern "C" __global__ void __launch_bounds__(256)
moe_stage1_u3_u2_sdot4_w32(
    const uint4* __restrict__ gate_b2,
    const uint4* __restrict__ gate_b1,
    const uint32_t* __restrict__ gate_sc,
    const uint4* __restrict__ up_b2,
    const uint4* __restrict__ up_b1,
    const uint32_t* __restrict__ up_sc,
    const uint4* __restrict__ x_q8_qs,
    const float* __restrict__ x_q8_scales,
    const int32_t* __restrict__ x_q8_sums,
    const uint32_t* __restrict__ top_idx,
    uint32_t* __restrict__ act_q8_qs,
    float* __restrict__ act_q8_scales,
    int32_t* __restrict__ act_q8_sums,
    int d_ff, int h, int k_used,
    uint32_t gu_b2_stride, uint32_t gu_b1_stride, uint32_t gu_sc_stride,
    float alpha, float limit,
    int has_b1, int act_type)
{
    __shared__ float sh_fwht[32];
    const int blk_x = static_cast<int>(blockIdx.x);
    const int tk = static_cast<int>(blockIdx.y);
    const int t = tk / k_used;
    const size_t exp = static_cast<size_t>(top_idx[tk]);
    const int wave = static_cast<int>(threadIdx.x) >> 5;
    const int lane = static_cast<int>(threadIdx.x) & 31;
    const int rq = blk_x * 8 + wave;
    const int row0 = rq * 4;
    const int bpr = h >> 5;

    float g0 = 0.0f, g1 = 0.0f, g2 = 0.0f, g3 = 0.0f;
    float u0 = 0.0f, u1 = 0.0f, u2 = 0.0f, u3 = 0.0f;

    if (row0 < d_ff) {
        const size_t gb2_off = exp * static_cast<size_t>(gu_b2_stride);
        const size_t gb1_off = exp * static_cast<size_t>(gu_b1_stride);
        const size_t gsc_off = exp * static_cast<size_t>(gu_sc_stride);
        const size_t x_qs_off = static_cast<size_t>(t * bpr) * 2u;
        const size_t x_sc_off = static_cast<size_t>(t * bpr);
        const float bias_mul = has_b1 ? 3.5f : 1.5f;
        const uint4 z4 = make_uint4(0u, 0u, 0u, 0u);

        for (int b_idx = lane; b_idx < bpr; b_idx += 32) {
            const size_t blk_off = static_cast<size_t>(rq * bpr + b_idx);
            const uint4 xv0 = x_q8_qs[x_qs_off + static_cast<size_t>(b_idx) * 2u];
            const uint4 xv1 = x_q8_qs[x_qs_off + static_cast<size_t>(b_idx) * 2u + 1u];
            const float xd = x_q8_scales[x_sc_off + static_cast<size_t>(b_idx)];
            const float x_bias = bias_mul * static_cast<float>(x_q8_sums[x_sc_off + static_cast<size_t>(b_idx)]);

            if (act_type != 4) {
                const uint4 v2_0 = gate_b2[gb2_off + blk_off * 2u];
                const uint4 v2_1 = gate_b2[gb2_off + blk_off * 2u + 1u];
                const uint4 v1 = has_b1 ? gate_b1[gb1_off + blk_off] : z4;
                const uint32_t sp = gate_sc[gsc_off + blk_off];
                g0 = fmaf(unpack_ue5m3_f32(sp)       * xd, static_cast<float>(u3_u2_dot_blk32(v2_0, v2_1, v1, xv0, xv1, 0, has_b1)) - x_bias, g0);
                g1 = fmaf(unpack_ue5m3_f32(sp >> 8)  * xd, static_cast<float>(u3_u2_dot_blk32(v2_0, v2_1, v1, xv0, xv1, 1, has_b1)) - x_bias, g1);
                g2 = fmaf(unpack_ue5m3_f32(sp >> 16) * xd, static_cast<float>(u3_u2_dot_blk32(v2_0, v2_1, v1, xv0, xv1, 2, has_b1)) - x_bias, g2);
                g3 = fmaf(unpack_ue5m3_f32(sp >> 24) * xd, static_cast<float>(u3_u2_dot_blk32(v2_0, v2_1, v1, xv0, xv1, 3, has_b1)) - x_bias, g3);
            }

            {
                const uint4 v2_0 = up_b2[gb2_off + blk_off * 2u];
                const uint4 v2_1 = up_b2[gb2_off + blk_off * 2u + 1u];
                const uint4 v1 = has_b1 ? up_b1[gb1_off + blk_off] : z4;
                const uint32_t sp = up_sc[gsc_off + blk_off];
                u0 = fmaf(unpack_ue5m3_f32(sp)       * xd, static_cast<float>(u3_u2_dot_blk32(v2_0, v2_1, v1, xv0, xv1, 0, has_b1)) - x_bias, u0);
                u1 = fmaf(unpack_ue5m3_f32(sp >> 8)  * xd, static_cast<float>(u3_u2_dot_blk32(v2_0, v2_1, v1, xv0, xv1, 1, has_b1)) - x_bias, u1);
                u2 = fmaf(unpack_ue5m3_f32(sp >> 16) * xd, static_cast<float>(u3_u2_dot_blk32(v2_0, v2_1, v1, xv0, xv1, 2, has_b1)) - x_bias, u2);
                u3 = fmaf(unpack_ue5m3_f32(sp >> 24) * xd, static_cast<float>(u3_u2_dot_blk32(v2_0, v2_1, v1, xv0, xv1, 3, has_b1)) - x_bias, u3);
            }
        }
    }

    const float sg0 = (act_type != 4) ? wave32_sum(g0) : 0.0f;
    const float sg1 = (act_type != 4) ? wave32_sum(g1) : 0.0f;
    const float sg2 = (act_type != 4) ? wave32_sum(g2) : 0.0f;
    const float sg3 = (act_type != 4) ? wave32_sum(g3) : 0.0f;
    const float su0 = wave32_sum(u0);
    const float su1 = wave32_sum(u1);
    const float su2 = wave32_sum(u2);
    const float su3 = wave32_sum(u3);
    if (lane == 0) {
        const int fb = wave * 4;
        sh_fwht[fb]     = (row0     < d_ff) ? moe_act_val_f32(sg0, su0, alpha, limit, act_type) : 0.0f;
        sh_fwht[fb + 1] = (row0 + 1 < d_ff) ? moe_act_val_f32(sg1, su1, alpha, limit, act_type) : 0.0f;
        sh_fwht[fb + 2] = (row0 + 2 < d_ff) ? moe_act_val_f32(sg2, su2, alpha, limit, act_type) : 0.0f;
        sh_fwht[fb + 3] = (row0 + 3 < d_ff) ? moe_act_val_f32(sg3, su3, alpha, limit, act_type) : 0.0f;
    }
    __syncthreads();
    if (wave == 0) {
        const size_t out_blk = static_cast<size_t>(tk * (d_ff >> 5) + blk_x);
        wave32_fwht32_q8_1_blocksum(sh_fwht, lane, out_blk, act_q8_qs, act_q8_scales, act_q8_sums);
    }
}

// 2. MoE Stage-2 U3Sliced/U2I8 coalesced Row-Quad uint4 single-pass sdot4 (4 waves/WG = 16 rows)
extern "C" __global__ void __launch_bounds__(128)
moe_stage2_u3_u2_sdot4_w32(
    const uint4* __restrict__ down_b2,
    const uint4* __restrict__ down_b1,
    const uint32_t* __restrict__ down_sc,
    const uint4* __restrict__ act_q8_qs,
    const float* __restrict__ act_q8_scales,
    const int32_t* __restrict__ act_q8_sums,
    const uint32_t* __restrict__ top_idx,
    const float* __restrict__ top_w,
    const float* __restrict__ shared_out,
    const float* __restrict__ shared_gate,
    float* __restrict__ out,
    int h, int d_ff, int k_used,
    uint32_t dn_b2_v4_stride, uint32_t dn_b1_v4_stride, uint32_t dn_sc_stride,
    int has_b1, int has_shared, int has_shared_gate)
{
    const int wave = static_cast<int>(threadIdx.x) >> 5;
    const int lane = static_cast<int>(threadIdx.x) & 31;
    const int rq = static_cast<int>(blockIdx.x) * 4 + wave;
    const int t = static_cast<int>(blockIdx.z);
    const int row0 = rq * 4;
    const int bpr = d_ff >> 5;

    float tot0 = 0.0f, tot1 = 0.0f, tot2 = 0.0f, tot3 = 0.0f;
    if (row0 < h) {
        const bool two_per_wave = (bpr <= 16);
        const int slot_step = two_per_wave ? 2 : 1;
        const int lane_b = two_per_wave ? (lane & 15) : lane;
        const int b_step = two_per_wave ? 16 : 32;
        const float bias_mul = has_b1 ? 3.5f : 1.5f;
        const uint4 z4 = make_uint4(0u, 0u, 0u, 0u);

        for (int slot_base = 0; slot_base < k_used; slot_base += slot_step) {
            const int slot = two_per_wave ? (slot_base + (lane >> 4)) : slot_base;
            if (slot < k_used) {
                const int tk = t * k_used + slot;
                const float tw = top_w[tk];
                if (tw != 0.0f) {
                    const size_t exp = static_cast<size_t>(top_idx[tk]);
                    const size_t db2_off = exp * static_cast<size_t>(dn_b2_v4_stride);
                    const size_t db1_off = exp * static_cast<size_t>(dn_b1_v4_stride);
                    const size_t dsc_off = exp * static_cast<size_t>(dn_sc_stride);
                    const size_t act_qs_off = static_cast<size_t>(tk * bpr) * 2u;
                    const size_t act_sc_off = static_cast<size_t>(tk * bpr);

                    for (int b_idx = lane_b; b_idx < bpr; b_idx += b_step) {
                        const size_t blk_off = static_cast<size_t>(rq * bpr + b_idx);
                        const uint4 xv0 = act_q8_qs[act_qs_off + static_cast<size_t>(b_idx) * 2u];
                        const uint4 xv1 = act_q8_qs[act_qs_off + static_cast<size_t>(b_idx) * 2u + 1u];
                        const uint4 v2_0 = down_b2[db2_off + blk_off * 2u];
                        const uint4 v2_1 = down_b2[db2_off + blk_off * 2u + 1u];
                        const uint4 v1 = has_b1 ? down_b1[db1_off + blk_off] : z4;
                        const uint32_t sp = down_sc[dsc_off + blk_off];
                        const float tw_xd = tw * act_q8_scales[act_sc_off + static_cast<size_t>(b_idx)];
                        const float x_bias = bias_mul * static_cast<float>(act_q8_sums[act_sc_off + static_cast<size_t>(b_idx)]);
                        tot0 = fmaf(tw_xd * unpack_ue5m3_f32(sp),       static_cast<float>(u3_u2_dot_blk32(v2_0, v2_1, v1, xv0, xv1, 0, has_b1)) - x_bias, tot0);
                        tot1 = fmaf(tw_xd * unpack_ue5m3_f32(sp >> 8),  static_cast<float>(u3_u2_dot_blk32(v2_0, v2_1, v1, xv0, xv1, 1, has_b1)) - x_bias, tot1);
                        tot2 = fmaf(tw_xd * unpack_ue5m3_f32(sp >> 16), static_cast<float>(u3_u2_dot_blk32(v2_0, v2_1, v1, xv0, xv1, 2, has_b1)) - x_bias, tot2);
                        tot3 = fmaf(tw_xd * unpack_ue5m3_f32(sp >> 24), static_cast<float>(u3_u2_dot_blk32(v2_0, v2_1, v1, xv0, xv1, 3, has_b1)) - x_bias, tot3);
                    }
                }
            }
        }
    }

    const float r0 = wave32_sum(tot0);
    const float r1 = wave32_sum(tot1);
    const float r2 = wave32_sum(tot2);
    const float r3 = wave32_sum(tot3);
    if (lane == 0 && row0 < h) {
        const size_t off = static_cast<size_t>(t * h + row0);
        const float sg = (has_shared && has_shared_gate) ? (1.0f / (1.0f + expf(-shared_gate[t]))) : 1.0f;
        out[off] = has_shared ? (r0 + shared_out[off] * sg) : r0;
        if (row0 + 1 < h) out[off + 1] = has_shared ? (r1 + shared_out[off + 1] * sg) : r1;
        if (row0 + 2 < h) out[off + 2] = has_shared ? (r2 + shared_out[off + 2] * sg) : r2;
        if (row0 + 3 < h) out[off + 3] = has_shared ? (r3 + shared_out[off + 3] * sg) : r3;
    }
}

// 3. MoE Stage-1 UProg24 single-pass combined sdot4 (8 waves/WG = 32 rows)
extern "C" __global__ void __launch_bounds__(256, 3)
moe_stage1_uprog24_sdot4_w32(
    const uint2* __restrict__ gate_hi,
    const uint2* __restrict__ gate_lo,
    const uint32_t* __restrict__ gate_sc,
    const uint2* __restrict__ up_hi,
    const uint2* __restrict__ up_lo,
    const uint32_t* __restrict__ up_sc,
    const uint4* __restrict__ x_q8_qs,
    const float* __restrict__ x_q8_scales,
    const int32_t* __restrict__ x_q8_sums,
    const uint32_t* __restrict__ top_idx,
    uint32_t* __restrict__ act_q8_qs,
    float* __restrict__ act_q8_scales,
    int32_t* __restrict__ act_q8_sums,
    int d_ff, int h, int k_used,
    uint32_t gu_bp_v2_stride, uint32_t gu_sc_stride,
    float alpha, float limit, int act_type)
{
    __shared__ float sh_fwht[32];
    const int blk_x = static_cast<int>(blockIdx.x);
    const int tk = static_cast<int>(blockIdx.y);
    const int t = tk / k_used;
    const size_t exp = static_cast<size_t>(top_idx[tk]);
    const int wave = static_cast<int>(threadIdx.x) >> 5;
    const int lane = static_cast<int>(threadIdx.x) & 31;
    const int rq = blk_x * 8 + wave;
    const int row0 = rq * 4;
    const int bpr = h >> 5;

    float g0 = 0.0f, g1 = 0.0f, u0 = 0.0f, u1 = 0.0f;
    const int r0_base = row0;
    const size_t gbp_off = exp * static_cast<size_t>(gu_bp_v2_stride);
    const size_t gsc_off = exp * static_cast<size_t>(gu_sc_stride);
    const size_t x_qs_off = static_cast<size_t>(t * bpr) * 2u;
    const size_t x_sc_off = static_cast<size_t>(t * bpr);

    // Split into 2 sequential row-pairs to halve live VGPR pressure (2x occupancy on gfx1151).
#pragma unroll 1
    for (int pair = 0; pair < 2; ++pair) {
        g0 = 0.0f; g1 = 0.0f; u0 = 0.0f; u1 = 0.0f;
        const int pr0 = r0_base + pair * 2;
        if (pr0 < d_ff) {
            const int pr1 = (pr0 + 1 < d_ff) ? (pr0 + 1) : pr0;
            const uint32_t s_sh = static_cast<uint32_t>(pair * 16);
            for (int b_idx = lane; b_idx < bpr; b_idx += 32) {
                const uint4 xv0 = x_q8_qs[x_qs_off + static_cast<size_t>(b_idx) * 2u];
                const uint4 xv1 = x_q8_qs[x_qs_off + static_cast<size_t>(b_idx) * 2u + 1u];
                const float xd = x_q8_scales[x_sc_off + static_cast<size_t>(b_idx)];
                const float x_bias = 7.5f * static_cast<float>(x_q8_sums[x_sc_off + static_cast<size_t>(b_idx)]);
                const size_t o0 = gbp_off + static_cast<size_t>(pr0 * bpr + b_idx);
                const size_t o1 = gbp_off + static_cast<size_t>(pr1 * bpr + b_idx);

                if (act_type != 4) {
                    const uint32_t gsp = gate_sc[gsc_off + static_cast<size_t>(rq * bpr + b_idx)];
                    g0 = fmaf(unpack_ue5m3_f32(gsp >> s_sh)       * xd, static_cast<float>(uprog24_dot_blk32(gate_hi[o0], gate_lo[o0], xv0, xv1)) - x_bias, g0);
                    g1 = fmaf(unpack_ue5m3_f32(gsp >> (s_sh + 8)) * xd, static_cast<float>(uprog24_dot_blk32(gate_hi[o1], gate_lo[o1], xv0, xv1)) - x_bias, g1);
                }
                {
                    const uint32_t usp = up_sc[gsc_off + static_cast<size_t>(rq * bpr + b_idx)];
                    u0 = fmaf(unpack_ue5m3_f32(usp >> s_sh)       * xd, static_cast<float>(uprog24_dot_blk32(up_hi[o0], up_lo[o0], xv0, xv1)) - x_bias, u0);
                    u1 = fmaf(unpack_ue5m3_f32(usp >> (s_sh + 8)) * xd, static_cast<float>(uprog24_dot_blk32(up_hi[o1], up_lo[o1], xv0, xv1)) - x_bias, u1);
                }
            }
        }
        const float sg0 = (act_type != 4) ? wave32_sum(g0) : 0.0f;
        const float sg1 = (act_type != 4) ? wave32_sum(g1) : 0.0f;
        const float su0 = wave32_sum(u0);
        const float su1 = wave32_sum(u1);
        if (lane == 0) {
            const int fb = wave * 4 + pair * 2;
            sh_fwht[fb]     = (pr0     < d_ff) ? moe_act_val_f32(sg0, su0, alpha, limit, act_type) : 0.0f;
            sh_fwht[fb + 1] = (pr0 + 1 < d_ff) ? moe_act_val_f32(sg1, su1, alpha, limit, act_type) : 0.0f;
        }
    }
    __syncthreads();
    if (wave == 0) {
        const size_t out_blk = static_cast<size_t>(tk * (d_ff >> 5) + blk_x);
        wave32_fwht32_q8_1_blocksum(sh_fwht, lane, out_blk, act_q8_qs, act_q8_scales, act_q8_sums);
    }
}

// 4. MoE Stage-2 UProg24 single-pass combined sdot4 (4 waves/WG = 8 rows, Row-Pair + 2-slot split)
extern "C" __global__ void __launch_bounds__(128)
moe_stage2_uprog24_sdot4_w32(
    const uint2* __restrict__ down_hi,
    const uint2* __restrict__ down_lo,
    const uint32_t* __restrict__ down_sc,
    const uint4* __restrict__ act_q8_qs,
    const float* __restrict__ act_q8_scales,
    const int32_t* __restrict__ act_q8_sums,
    const uint32_t* __restrict__ top_idx,
    const float* __restrict__ top_w,
    const float* __restrict__ shared_out,
    const float* __restrict__ shared_gate,
    float* __restrict__ out,
    int h, int d_ff, int k_used,
    uint32_t dn_bp_v2_stride, uint32_t dn_sc_stride,
    int has_shared, int has_shared_gate)
{
    const int wave = static_cast<int>(threadIdx.x) >> 5;
    const int lane = static_cast<int>(threadIdx.x) & 31;
    const int rp = static_cast<int>(blockIdx.x) * 4 + wave;
    const int rq = rp >> 1;
    const int sub = rp & 1;
    const int row0 = rp * 2;
    const int t = static_cast<int>(blockIdx.z);
    const int bpr = d_ff >> 5;

    float tot0 = 0.0f, tot1 = 0.0f;
    if (row0 < h) {
        const int r1 = (row0 + 1 < h) ? (row0 + 1) : row0;
        const bool two_per_wave = (bpr <= 16);
        const int slot_step = two_per_wave ? 2 : 1;
        const int lane_b = two_per_wave ? (lane & 15) : lane;
        const int b_step = two_per_wave ? 16 : 32;
        const uint32_t s_sh = static_cast<uint32_t>(sub * 16);

        for (int slot_base = 0; slot_base < k_used; slot_base += slot_step) {
            const int slot = two_per_wave ? (slot_base + (lane >> 4)) : slot_base;
            if (slot < k_used) {
                const int tk = t * k_used + slot;
                const float tw = top_w[tk];
                if (tw != 0.0f) {
                    const size_t exp = static_cast<size_t>(top_idx[tk]);
                    const size_t dbp_off = exp * static_cast<size_t>(dn_bp_v2_stride);
                    const size_t dsc_off = exp * static_cast<size_t>(dn_sc_stride);
                    const size_t act_qs_off = static_cast<size_t>(tk * bpr) * 2u;
                    const size_t act_sc_off = static_cast<size_t>(tk * bpr);

                    for (int b_idx = lane_b; b_idx < bpr; b_idx += b_step) {
                        const uint4 xv0 = act_q8_qs[act_qs_off + static_cast<size_t>(b_idx) * 2u];
                        const uint4 xv1 = act_q8_qs[act_qs_off + static_cast<size_t>(b_idx) * 2u + 1u];
                        const size_t o0 = dbp_off + static_cast<size_t>(row0 * bpr + b_idx);
                        const size_t o1 = dbp_off + static_cast<size_t>(r1 * bpr + b_idx);
                        const int32_t d0 = uprog24_dot_blk32(down_hi[o0], down_lo[o0], xv0, xv1);
                        const int32_t d1 = uprog24_dot_blk32(down_hi[o1], down_lo[o1], xv0, xv1);
                        const uint32_t sp = down_sc[dsc_off + static_cast<size_t>(rq * bpr + b_idx)];
                        const float tw_xd = tw * act_q8_scales[act_sc_off + static_cast<size_t>(b_idx)];
                        const float x_bias = 7.5f * static_cast<float>(act_q8_sums[act_sc_off + static_cast<size_t>(b_idx)]);
                        tot0 = fmaf(tw_xd * unpack_ue5m3_f32(sp >> s_sh),       static_cast<float>(d0) - x_bias, tot0);
                        tot1 = fmaf(tw_xd * unpack_ue5m3_f32(sp >> (s_sh + 8)), static_cast<float>(d1) - x_bias, tot1);
                    }
                }
            }
        }
    }

    const float r0_v = wave32_sum(tot0);
    const float r1_v = wave32_sum(tot1);
    if (lane == 0 && row0 < h) {
        const size_t off = static_cast<size_t>(t * h + row0);
        const float sg = (has_shared && has_shared_gate) ? (1.0f / (1.0f + expf(-shared_gate[t]))) : 1.0f;
        out[off] = has_shared ? (r0_v + shared_out[off] * sg) : r0_v;
        if (row0 + 1 < h) out[off + 1] = has_shared ? (r1_v + shared_out[off + 1] * sg) : r1_v;
    }
}

// 5. Dense B=1 Row-Quad uint4 U3Sliced/U2I8 single-pass sdot4 GEMV (4 waves/WG = 16 rows)
extern "C" __global__ void __launch_bounds__(128)
gemv_u3_u2_sdot4_w32(
    const uint4* __restrict__ plane_b2,
    const uint4* __restrict__ plane_b1,
    const uint32_t* __restrict__ scales,
    const uint4* __restrict__ x_qs,
    const float* __restrict__ x_scales,
    const int32_t* __restrict__ x_sums,
    float* __restrict__ out,
    int rows, int cols, int has_b1, int group64, int prefix_2bit)
{
    const int wave = static_cast<int>(threadIdx.x) >> 5;
    const int lane = static_cast<int>(threadIdx.x) & 31;
    const int rq = static_cast<int>(blockIdx.x) * 4 + wave;
    const int row0 = rq * 4;
    const int bpr = cols >> 5;
    const int sc_bpr = group64 ? (bpr >> 1) : bpr;
    const int eff_b1 = prefix_2bit ? 0 : has_b1;
    const float bias_mul = prefix_2bit ? 3.0f : (eff_b1 ? 3.5f : 1.5f);
    const float dot_mul = prefix_2bit ? 2.0f : 1.0f;
    const uint4 z4 = make_uint4(0u, 0u, 0u, 0u);

    float a0 = 0.0f, a1 = 0.0f, a2 = 0.0f, a3 = 0.0f;
    if (row0 < rows) {
        for (int b_idx = lane; b_idx < bpr; b_idx += 32) {
            const size_t blk_off = static_cast<size_t>(rq * bpr + b_idx);
            const uint4 xv0 = x_qs[static_cast<size_t>(b_idx) * 2u];
            const uint4 xv1 = x_qs[static_cast<size_t>(b_idx) * 2u + 1u];
            const uint4 v2_0 = plane_b2[blk_off * 2u];
            const uint4 v2_1 = plane_b2[blk_off * 2u + 1u];
            const uint4 v1 = eff_b1 ? plane_b1[blk_off] : z4;
            const int sc_idx = group64 ? (b_idx >> 1) : b_idx;
            const uint32_t sp = scales[static_cast<size_t>(rq * sc_bpr + sc_idx)];
            const float xd = x_scales[b_idx];
            const float x_bias = bias_mul * static_cast<float>(x_sums[b_idx]);
            a0 = fmaf(unpack_ue5m3_f32(sp)       * xd, dot_mul * static_cast<float>(u3_u2_dot_blk32(v2_0, v2_1, v1, xv0, xv1, 0, eff_b1)) - x_bias, a0);
            a1 = fmaf(unpack_ue5m3_f32(sp >> 8)  * xd, dot_mul * static_cast<float>(u3_u2_dot_blk32(v2_0, v2_1, v1, xv0, xv1, 1, eff_b1)) - x_bias, a1);
            a2 = fmaf(unpack_ue5m3_f32(sp >> 16) * xd, dot_mul * static_cast<float>(u3_u2_dot_blk32(v2_0, v2_1, v1, xv0, xv1, 2, eff_b1)) - x_bias, a2);
            a3 = fmaf(unpack_ue5m3_f32(sp >> 24) * xd, dot_mul * static_cast<float>(u3_u2_dot_blk32(v2_0, v2_1, v1, xv0, xv1, 3, eff_b1)) - x_bias, a3);
        }
    }

    const float r0 = wave32_sum(a0);
    const float r1 = wave32_sum(a1);
    const float r2 = wave32_sum(a2);
    const float r3 = wave32_sum(a3);
    if (lane == 0 && row0 < rows) {
        out[row0] = r0;
        if (row0 + 1 < rows) out[row0 + 1] = r1;
        if (row0 + 2 < rows) out[row0 + 2] = r2;
        if (row0 + 3 < rows) out[row0 + 3] = r3;
    }
}

// 5b. Multi-wave-per-row U3Sliced/U2I8 single-pass sdot4 GEMV for small-row/wide-col matrices
// (e.g., DeepSeek V4.1 mhc.fn_w [24 x 28672]: 24 WGs = 60% CU occupancy vs 2 WGs = 5%).
extern "C" __global__ void __launch_bounds__(256)
gemv_u3_u2_sdot4_mw_w32(
    const uint4* __restrict__ plane_b2,
    const uint4* __restrict__ plane_b1,
    const uint32_t* __restrict__ scales,
    const uint4* __restrict__ x_qs,
    const float* __restrict__ x_scales,
    const int32_t* __restrict__ x_sums,
    float* __restrict__ out,
    int rows, int cols, int has_b1, int group64, int prefix_2bit)
{
    const int row = static_cast<int>(blockIdx.x);
    if (row >= rows) return;
    const int tid = static_cast<int>(threadIdx.x);
    const int wave = tid >> 5;
    const int lane = tid & 31;
    const int rq = row >> 2;
    const int ri = row & 3;
    const int bpr = cols >> 5;
    const int sc_bpr = group64 ? (bpr >> 1) : bpr;
    const int eff_b1 = prefix_2bit ? 0 : has_b1;
    const float bias_mul = prefix_2bit ? 3.0f : (eff_b1 ? 3.5f : 1.5f);
    const float dot_mul = prefix_2bit ? 2.0f : 1.0f;
    const uint32_t s_sh = static_cast<uint32_t>(ri * 8);
    const uint4 z4 = make_uint4(0u, 0u, 0u, 0u);

    float acc = 0.0f;
    for (int b_idx = tid; b_idx < bpr; b_idx += 256) {
        const size_t blk_off = static_cast<size_t>(rq * bpr + b_idx);
        const uint4 xv0 = x_qs[static_cast<size_t>(b_idx) * 2u];
        const uint4 xv1 = x_qs[static_cast<size_t>(b_idx) * 2u + 1u];
        const uint4 v2_0 = plane_b2[blk_off * 2u];
        const uint4 v2_1 = plane_b2[blk_off * 2u + 1u];
        const uint4 v1 = eff_b1 ? plane_b1[blk_off] : z4;
        const int sc_idx = group64 ? (b_idx >> 1) : b_idx;
        const uint32_t sp = scales[static_cast<size_t>(rq * sc_bpr + sc_idx)];
        const float xd = x_scales[b_idx];
        const float x_bias = bias_mul * static_cast<float>(x_sums[b_idx]);
        const int32_t d = u3_u2_dot_blk32(v2_0, v2_1, v1, xv0, xv1, ri, eff_b1);
        acc = fmaf(unpack_ue5m3_f32(sp >> s_sh) * xd, dot_mul * static_cast<float>(d) - x_bias, acc);
    }

    const float wsum = wave32_sum(acc);
    __shared__ float sh_w[8];
    if (lane == 0) sh_w[wave] = wsum;
    lds_barrier();
    if (tid == 0) {
        float tot = sh_w[0] + sh_w[1] + sh_w[2] + sh_w[3] + sh_w[4] + sh_w[5] + sh_w[6] + sh_w[7];
        out[row] = tot;
    }
}

// 5c. Fused DeepSeek V4.1 mHC post update reading zero-copy BF16 peer contribution directly
// from UMA RDMA recv_mr (eliminates copy_u32_fast launch and 4x redundant reads for hc <= 4).
extern "C" __global__ void __launch_bounds__(256)
dsv41_mhc_post_add_peer_bf16_w32(
    const float* __restrict__ block_out,
    const uint32_t* __restrict__ peer_bf16_u32,
    const float* __restrict__ residual,
    const float* __restrict__ post_w,
    const float* __restrict__ comb_w,
    float* __restrict__ out_streams,
    int batch, int hc, int hidden)
{
    const int pos = static_cast<int>(blockIdx.x) * 256 + static_cast<int>(threadIdx.x);
    const int total = batch * hidden;
    if (pos >= total) return;
    const int t = pos / hidden;
    const int d = pos - t * hidden;

    const uint32_t pw = peer_bf16_u32[pos >> 1];
    const uint32_t bits = (pos & 1) ? (pw & 0xFFFF0000u) : (pw << 16);
    const float block = block_out[pos] + __uint_as_float(bits);

    const int res_t = t * hc * hidden + d;
    const int w_t = t * hc;
    const int c_t = t * hc * hc;

    if (hc == 4) {
        const float r0 = residual[res_t];
        const float r1 = residual[res_t + hidden];
        const float r2 = residual[res_t + 2 * hidden];
        const float r3 = residual[res_t + 3 * hidden];
#pragma unroll
        for (int dst = 0; dst < 4; ++dst) {
            float acc = block * post_w[w_t + dst];
            acc = fmaf(r0, comb_w[c_t + dst], acc);
            acc = fmaf(r1, comb_w[c_t + 4 + dst], acc);
            acc = fmaf(r2, comb_w[c_t + 8 + dst], acc);
            acc = fmaf(r3, comb_w[c_t + 12 + dst], acc);
            out_streams[res_t + dst * hidden] = acc;
        }
    } else {
        for (int dst = 0; dst < hc; ++dst) {
            float acc = block * post_w[w_t + dst];
            for (int src = 0; src < hc; ++src) {
                acc = fmaf(residual[res_t + src * hidden], comb_w[c_t + src * hc + dst], acc);
            }
            out_streams[res_t + dst * hidden] = acc;
        }
    }
}

// 6. Dense B=1 Row-Pair UProg24 single-pass combined sdot4 GEMV (4 waves/WG = 8 rows)
extern "C" __global__ void __launch_bounds__(128)
gemv_uprog24_sdot4_w32(
    const uint2* __restrict__ plane_hi,
    const uint2* __restrict__ plane_lo,
    const uint32_t* __restrict__ scales,
    const uint4* __restrict__ x_qs,
    const float* __restrict__ x_scales,
    const int32_t* __restrict__ x_sums,
    float* __restrict__ out,
    int rows, int cols, int x_blk_offset, int y_offset)
{
    const int wave = static_cast<int>(threadIdx.x) >> 5;
    const int lane = static_cast<int>(threadIdx.x) & 31;
    const int rp = static_cast<int>(blockIdx.x) * 4 + wave;
    const int rq = rp >> 1;
    const int sub = rp & 1;
    const int row0 = rp * 2;
    const int bpr = cols >> 5;
    const uint32_t s_sh = static_cast<uint32_t>(sub * 16);

    float a0 = 0.0f, a1 = 0.0f;
    if (row0 < rows) {
        const int r1 = (row0 + 1 < rows) ? (row0 + 1) : row0;
        const size_t o0 = static_cast<size_t>(row0 * bpr);
        const size_t o1 = static_cast<size_t>(r1 * bpr);
        for (int b_idx = lane; b_idx < bpr; b_idx += 32) {
            const int xb = x_blk_offset + b_idx;
            const uint4 xv0 = x_qs[static_cast<size_t>(xb) * 2u];
            const uint4 xv1 = x_qs[static_cast<size_t>(xb) * 2u + 1u];
            const int32_t d0 = uprog24_dot_blk32(plane_hi[o0 + b_idx], plane_lo[o0 + b_idx], xv0, xv1);
            const int32_t d1 = uprog24_dot_blk32(plane_hi[o1 + b_idx], plane_lo[o1 + b_idx], xv0, xv1);
            const uint32_t sp = scales[static_cast<size_t>(rq * bpr + b_idx)];
            const float xd = x_scales[xb];
            const float x_bias = 7.5f * static_cast<float>(x_sums[xb]);
            a0 = fmaf(unpack_ue5m3_f32(sp >> s_sh)       * xd, static_cast<float>(d0) - x_bias, a0);
            a1 = fmaf(unpack_ue5m3_f32(sp >> (s_sh + 8)) * xd, static_cast<float>(d1) - x_bias, a1);
        }
    }

    const float r0 = wave32_sum(a0);
    const float r1 = wave32_sum(a1);
    if (lane == 0 && row0 < rows) {
        out[y_offset + row0] = r0;
        if (row0 + 1 < rows) out[y_offset + row0 + 1] = r1;
    }
}

// Phase 3 Track 3B: Single-pass combined sudot4 Wave32 GEMV for UProg46, UProg45, U8H
__device__ __forceinline__ uint32_t spread4_x4(uint32_t w) {
    return (w & 0xFu)
        | (((w >> 4) & 0xFu) << 8)
        | (((w >> 8) & 0xFu) << 16)
        | (((w >> 12) & 0xFu) << 24);
}

// 7. Dense B=1 Row-Pair UProg46 single-pass combined sudot4 GEMV (4 waves/WG = 8 rows)
extern "C" __global__ void __launch_bounds__(128)
gemv_uprog46_sdot4_w32(
    const uint2* __restrict__ plane_b4,
    const uint2* __restrict__ plane_b2,
    const uint32_t* __restrict__ scales,
    const uint4* __restrict__ x_qs,
    const float* __restrict__ x_scales,
    const int32_t* __restrict__ x_sums,
    float* __restrict__ out,
    int rows, int cols, int prefix_bits)
{
    const int wave = static_cast<int>(threadIdx.x) >> 5;
    const int lane = static_cast<int>(threadIdx.x) & 31;
    const int rp = static_cast<int>(blockIdx.x) * 4 + wave;
    const int rq = rp >> 1;
    const int sub = rp & 1;
    const int row0 = rp * 2;
    const int bpr = cols >> 5;
    const uint32_t s_sh = static_cast<uint32_t>(sub * 16);

    float acc0 = 0.0f, acc1 = 0.0f;
    if (row0 < rows) {
        for (int b_idx = lane; b_idx < bpr; b_idx += 32) {
            const size_t base = static_cast<size_t>(rq * bpr + b_idx);
            int32_t d0 = 0, d1 = 0;

            if (prefix_bits >= 6) {
#pragma unroll
                for (int half = 0; half < 2; ++half) {
                    const uint4 xv = x_qs[static_cast<size_t>(b_idx) * 2u + static_cast<size_t>(half)];
                    const uint32_t xarr[4] = {xv.x, xv.y, xv.z, xv.w};
                    const uint2 v2 = plane_b2[(base * 2u + static_cast<size_t>(half)) * 2u + static_cast<size_t>(sub)];
#pragma unroll
                    for (int c_sub = 0; c_sub < 2; ++c_sub) {
                        const int chunk = half * 2 + c_sub;
                        const uint2 v4 = plane_b4[(base * 4u + static_cast<size_t>(chunk)) * 2u + static_cast<size_t>(sub)];
#pragma unroll
                        for (int hc = 0; hc < 2; ++hc) {
                            const uint32_t sh4 = static_cast<uint32_t>(hc * 16);
                            const uint32_t sh2 = static_cast<uint32_t>((c_sub * 2 + hc) * 8);
                            const uint32_t xw = xarr[c_sub * 2 + hc];
                            d0 = sdot4_i8((spread4_x4(v4.x >> sh4) << 2) | spread2_x4(v2.x >> sh2), xw, d0);
                            d1 = sdot4_i8((spread4_x4(v4.y >> sh4) << 2) | spread2_x4(v2.y >> sh2), xw, d1);
                        }
                    }
                }
                const uint32_t sp = scales[base];
                const float xd = x_scales[b_idx];
                const float x_bias = 31.5f * static_cast<float>(x_sums[b_idx]);
                acc0 = fmaf(unpack_ue5m3_f32(sp >> s_sh)       * xd, static_cast<float>(d0) - x_bias, acc0);
                acc1 = fmaf(unpack_ue5m3_f32(sp >> (s_sh + 8)) * xd, static_cast<float>(d1) - x_bias, acc1);
            } else if (prefix_bits == 5) {
#pragma unroll
                for (int half = 0; half < 2; ++half) {
                    const uint4 xv = x_qs[static_cast<size_t>(b_idx) * 2u + static_cast<size_t>(half)];
                    const uint32_t xarr[4] = {xv.x, xv.y, xv.z, xv.w};
                    const uint2 v2 = plane_b2[(base * 2u + static_cast<size_t>(half)) * 2u + static_cast<size_t>(sub)];
#pragma unroll
                    for (int c_sub = 0; c_sub < 2; ++c_sub) {
                        const int chunk = half * 2 + c_sub;
                        const uint2 v4 = plane_b4[(base * 4u + static_cast<size_t>(chunk)) * 2u + static_cast<size_t>(sub)];
#pragma unroll
                        for (int hc = 0; hc < 2; ++hc) {
                            const uint32_t sh4 = static_cast<uint32_t>(hc * 16);
                            const uint32_t sh2 = static_cast<uint32_t>((c_sub * 2 + hc) * 8);
                            const uint32_t xw = xarr[c_sub * 2 + hc];
                            d0 = sdot4_i8((spread4_x4(v4.x >> sh4) << 1) | (spread2_x4((v2.x >> sh2) & 0xAAu) >> 1), xw, d0);
                            d1 = sdot4_i8((spread4_x4(v4.y >> sh4) << 1) | (spread2_x4((v2.y >> sh2) & 0xAAu) >> 1), xw, d1);
                        }
                    }
                }
                const uint32_t sp = scales[base];
                const float xd = x_scales[b_idx];
                const float x_bias = 31.0f * static_cast<float>(x_sums[b_idx]);
                acc0 = fmaf(unpack_ue5m3_f32(sp >> s_sh)       * xd, 2.0f * static_cast<float>(d0) - x_bias, acc0);
                acc1 = fmaf(unpack_ue5m3_f32(sp >> (s_sh + 8)) * xd, 2.0f * static_cast<float>(d1) - x_bias, acc1);
            } else {
#pragma unroll
                for (int half = 0; half < 2; ++half) {
                    const uint4 xv = x_qs[static_cast<size_t>(b_idx) * 2u + static_cast<size_t>(half)];
                    const uint32_t xarr[4] = {xv.x, xv.y, xv.z, xv.w};
#pragma unroll
                    for (int c_sub = 0; c_sub < 2; ++c_sub) {
                        const int chunk = half * 2 + c_sub;
                        const uint2 v4 = plane_b4[(base * 4u + static_cast<size_t>(chunk)) * 2u + static_cast<size_t>(sub)];
#pragma unroll
                        for (int hc = 0; hc < 2; ++hc) {
                            const uint32_t sh4 = static_cast<uint32_t>(hc * 16);
                            const uint32_t xw = xarr[c_sub * 2 + hc];
                            d0 = sdot4_i8(spread4_x4(v4.x >> sh4), xw, d0);
                            d1 = sdot4_i8(spread4_x4(v4.y >> sh4), xw, d1);
                        }
                    }
                }
                const uint32_t sp = scales[base];
                const float xd = x_scales[b_idx];
                const float x_bias = 30.0f * static_cast<float>(x_sums[b_idx]);
                acc0 = fmaf(unpack_ue5m3_f32(sp >> s_sh)       * xd, 4.0f * static_cast<float>(d0) - x_bias, acc0);
                acc1 = fmaf(unpack_ue5m3_f32(sp >> (s_sh + 8)) * xd, 4.0f * static_cast<float>(d1) - x_bias, acc1);
            }
        }
    }

    const float r0 = wave32_sum(acc0);
    const float r1 = wave32_sum(acc1);
    if (lane == 0 && row0 < rows) {
        out[row0] = r0;
        if (row0 + 1 < rows) out[row0 + 1] = r1;
    }
}

// 8. Dense B=1 Row-Pair UProg45 single-pass combined sudot4 GEMV (4 waves/WG = 8 rows)
extern "C" __global__ void __launch_bounds__(128)
gemv_uprog45_sdot4_w32(
    const uint2* __restrict__ plane_b4,
    const uint2* __restrict__ plane_b1,
    const uint32_t* __restrict__ scales,
    const uint4* __restrict__ x_qs,
    const float* __restrict__ x_scales,
    const int32_t* __restrict__ x_sums,
    float* __restrict__ out,
    int rows, int cols, int prefix_4bit)
{
    const int wave = static_cast<int>(threadIdx.x) >> 5;
    const int lane = static_cast<int>(threadIdx.x) & 31;
    const int rp = static_cast<int>(blockIdx.x) * 4 + wave;
    const int rq = rp >> 1;
    const int sub = rp & 1;
    const int row0 = rp * 2;
    const int bpr = cols >> 5;
    const uint32_t s_sh = static_cast<uint32_t>(sub * 16);

    float acc0 = 0.0f, acc1 = 0.0f;
    if (row0 < rows) {
        for (int b_idx = lane; b_idx < bpr; b_idx += 32) {
            const size_t base = static_cast<size_t>(rq * bpr + b_idx);
            int32_t d0 = 0, d1 = 0;

            if (prefix_4bit) {
#pragma unroll
                for (int half = 0; half < 2; ++half) {
                    const uint4 xv = x_qs[static_cast<size_t>(b_idx) * 2u + static_cast<size_t>(half)];
                    const uint32_t xarr[4] = {xv.x, xv.y, xv.z, xv.w};
#pragma unroll
                    for (int c_sub = 0; c_sub < 2; ++c_sub) {
                        const int chunk = half * 2 + c_sub;
                        const uint2 v4 = plane_b4[(base * 4u + static_cast<size_t>(chunk)) * 2u + static_cast<size_t>(sub)];
#pragma unroll
                        for (int hc = 0; hc < 2; ++hc) {
                            const uint32_t sh4 = static_cast<uint32_t>(hc * 16);
                            const uint32_t xw = xarr[c_sub * 2 + hc];
                            d0 = sdot4_i8(spread4_x4(v4.x >> sh4), xw, d0);
                            d1 = sdot4_i8(spread4_x4(v4.y >> sh4), xw, d1);
                        }
                    }
                }
                const uint32_t sp = scales[base];
                const float xd = x_scales[b_idx];
                const float x_bias = 15.0f * static_cast<float>(x_sums[b_idx]);
                acc0 = fmaf(unpack_ue5m3_f32(sp >> s_sh)       * xd, 2.0f * static_cast<float>(d0) - x_bias, acc0);
                acc1 = fmaf(unpack_ue5m3_f32(sp >> (s_sh + 8)) * xd, 2.0f * static_cast<float>(d1) - x_bias, acc1);
            } else {
                const uint2 v1 = plane_b1[base * 2u + static_cast<size_t>(sub)];
#pragma unroll
                for (int half = 0; half < 2; ++half) {
                    const uint4 xv = x_qs[static_cast<size_t>(b_idx) * 2u + static_cast<size_t>(half)];
                    const uint32_t xarr[4] = {xv.x, xv.y, xv.z, xv.w};
                    const uint32_t hb = static_cast<uint32_t>(half * 16);
#pragma unroll
                    for (int c_sub = 0; c_sub < 2; ++c_sub) {
                        const int chunk = half * 2 + c_sub;
                        const uint2 v4 = plane_b4[(base * 4u + static_cast<size_t>(chunk)) * 2u + static_cast<size_t>(sub)];
#pragma unroll
                        for (int hc = 0; hc < 2; ++hc) {
                            const int k4 = c_sub * 2 + hc;
                            const uint32_t sh4 = static_cast<uint32_t>(hc * 16);
                            const uint32_t sh1 = hb + static_cast<uint32_t>(k4 * 4);
                            const uint32_t xw = xarr[k4];
                            d0 = sdot4_i8((spread4_x4(v4.x >> sh4) << 1) | spread1_x4(v1.x >> sh1), xw, d0);
                            d1 = sdot4_i8((spread4_x4(v4.y >> sh4) << 1) | spread1_x4(v1.y >> sh1), xw, d1);
                        }
                    }
                }
                const uint32_t sp = scales[base];
                const float xd = x_scales[b_idx];
                const float x_bias = 15.5f * static_cast<float>(x_sums[b_idx]);
                acc0 = fmaf(unpack_ue5m3_f32(sp >> s_sh)       * xd, static_cast<float>(d0) - x_bias, acc0);
                acc1 = fmaf(unpack_ue5m3_f32(sp >> (s_sh + 8)) * xd, static_cast<float>(d1) - x_bias, acc1);
            }
        }
    }

    const float r0 = wave32_sum(acc0);
    const float r1 = wave32_sum(acc1);
    if (lane == 0 && row0 < rows) {
        out[row0] = r0;
        if (row0 + 1 < rows) out[row0 + 1] = r1;
    }
}

// 9. Dense B=1 Row-Pair U8H single-pass sudot4 GEMV (4 waves/WG = 8 rows)
extern "C" __global__ void __launch_bounds__(128)
gemv_u8_h_sdot4_w32(
    const uint2* __restrict__ qs,
    const uint32_t* __restrict__ scales,
    const uint4* __restrict__ x_qs,
    const float* __restrict__ x_scales,
    float* __restrict__ out,
    int rows, int cols)
{
    const int wave = static_cast<int>(threadIdx.x) >> 5;
    const int lane = static_cast<int>(threadIdx.x) & 31;
    const int rp = static_cast<int>(blockIdx.x) * 4 + wave;
    const int rq = rp >> 1;
    const int sub = rp & 1;
    const int row0 = rp * 2;
    const int bpr = cols >> 5;
    const uint32_t s_sh = static_cast<uint32_t>(sub * 16);

    float acc0 = 0.0f, acc1 = 0.0f;
    if (row0 < rows) {
        for (int b_idx = lane; b_idx < bpr; b_idx += 32) {
            const size_t base = static_cast<size_t>(rq * bpr + b_idx) * 8u;
            int32_t d0 = 0, d1 = 0;
#pragma unroll
            for (int half = 0; half < 2; ++half) {
                const uint4 xv = x_qs[static_cast<size_t>(b_idx) * 2u + static_cast<size_t>(half)];
                const uint32_t xarr[4] = {xv.x, xv.y, xv.z, xv.w};
#pragma unroll
                for (int c4 = 0; c4 < 4; ++c4) {
                    const size_t chunk = static_cast<size_t>(half * 4 + c4);
                    const uint2 vq = qs[(base + chunk) * 2u + static_cast<size_t>(sub)];
                    const uint32_t xw = xarr[c4];
                    d0 = sdot4_i8(vq.x, xw, d0);
                    d1 = sdot4_i8(vq.y, xw, d1);
                }
            }
            const uint32_t sp = scales[static_cast<size_t>(rq * bpr + b_idx)];
            const float xd = x_scales[b_idx];
            acc0 = fmaf(unpack_ue5m3_f32(sp >> s_sh)       * xd, static_cast<float>(d0), acc0);
            acc1 = fmaf(unpack_ue5m3_f32(sp >> (s_sh + 8)) * xd, static_cast<float>(d1), acc1);
        }
    }

    const float r0 = wave32_sum(acc0);
    const float r1 = wave32_sum(acc1);
    if (lane == 0 && row0 < rows) {
        out[row0] = r0;
        if (row0 + 1 < rows) out[row0 + 1] = r1;
    }
}

// Phase 3 Track 3C: High-Occupancy 64x128x64 (27,648 B LDS -> 2 WGs/CU) & Fused Gate+Up+Act 64x64x64 WMMA GEMMs

// Helper: load 8 consecutive f32 as packed uint4 of 8 _Float16
static __device__ __forceinline__ uint4 ld_f32_8_to_f16_u4(const float* p) {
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
    float s;
    float sr;
};

template <>
struct RqTileRegs<5> {
    uint32_t a[8];
    float s;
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
    const uint32_t s_sh = static_cast<uint32_t>(r_in_q * 8);
    out.s = unpack_ue5m3_f32(scales_a[static_cast<size_t>(rq * sc_bpr + sc_idx)] >> s_sh);
    const size_t base = static_cast<size_t>(rq * bpr + blk);

    if constexpr (FMT == 0 || FMT == 6) {
        out.a[0] = pa_u32[(base * 2u + 0u) * 4u + static_cast<size_t>(r_in_q)];
        out.a[1] = pa_u32[(base * 2u + 1u) * 4u + static_cast<size_t>(r_in_q)];
    } else if constexpr (FMT == 1) {
        out.b[0] = pb_u32[base * 4u + static_cast<size_t>(r_in_q)];
        out.a[0] = pa_u32[(base * 2u + 0u) * 4u + static_cast<size_t>(r_in_q)];
        out.a[1] = pa_u32[(base * 2u + 1u) * 4u + static_cast<size_t>(r_in_q)];
    } else if constexpr (FMT == 2) {
        out.sr = unpack_ue5m3_f32(scales_b[base] >> s_sh);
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
    _Float16* dst)
{
    const float s = reg.s;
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
        const float sr = reg.sr;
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
            dequant_rq_regs_to_lds<FMT>(rb, &sB[wr][bh * 32]);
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
    __shared__ _Float16 sh_vt[16 * 17];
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
        const int d = dt * 16 + d_loc;
        const _Float16 k_val = valid ? static_cast<_Float16>(read_paged_kv_f32(k_cache, row_base, d, kv_q8)) : static_cast<_Float16>(0.0f);
        const _Float16 v_val = valid ? static_cast<_Float16>(read_paged_kv_f32(v_cache, row_base, d, kv_q8)) : static_cast<_Float16>(0.0f);
        kp_dst[base_tile + static_cast<size_t>(dt) * 256 + k_loc * 16 + d_loc] = k_val;
        sh_vt[d_loc * 17 + k_loc] = v_val;
        __syncthreads();
        // Coalesced write of V^T [d_out, k_out]
        vtp_dst[base_tile + static_cast<size_t>(dt) * 256 + k_loc * 16 + d_loc] = sh_vt[k_loc * 17 + d_loc];
        __syncthreads();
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

// =========================================================================
// Wave 1B / 3B Fused Decode Kernels (RDNA3/3.5/4 Wave32)
// =========================================================================

// Single-pass Engram conditional memory gate:
// Fuses 2x extract_strided_cols + 2x rms_norm_no_weight + signed_sqrt_dot_gate into 1 launch.
// Grid: (batch, hc, 1), Block: (256, 1, 1)
extern "C" __global__ void __launch_bounds__(256)
dsv41_engram_gate_fused_w32(
    const float* __restrict__ eg_kv,
    const float* __restrict__ eg_gate_w,
    float* __restrict__ res_streams,
    int hc, int hidden, float eps, int has_w)
{
    const int t = static_cast<int>(blockIdx.x);
    const int s = static_cast<int>(blockIdx.y);
    const int tid = static_cast<int>(threadIdx.x);
    const int lane = tid & 31;
    const int wave = tid >> 5;
    const int kv_stride = (hc + 1) * hidden;
    const size_t k_off = static_cast<size_t>(t) * kv_stride + static_cast<size_t>(s) * hidden;
    const size_t v_off = static_cast<size_t>(t) * kv_stride + static_cast<size_t>(hc) * hidden;
    const size_t x_off = static_cast<size_t>(t * hc + s) * hidden;
    const size_t w_off = static_cast<size_t>(s) * hidden;

    float sx2 = 0.0f;
    float sk2 = 0.0f;
    float sxkw = 0.0f;
    for (int d = tid; d < hidden; d += 256) {
        const float xv = res_streams[x_off + d];
        const float kv = eg_kv[k_off + d];
        const float p = xv * kv;
        sx2 = fmaf(xv, xv, sx2);
        sk2 = fmaf(kv, kv, sk2);
        sxkw += has_w ? (p * eg_gate_w[w_off + d]) : p;
    }

    sx2 = wave32_sum(sx2);
    sk2 = wave32_sum(sk2);
    sxkw = wave32_sum(sxkw);

    __shared__ float sh_x[8];
    __shared__ float sh_k[8];
    __shared__ float sh_d[8];
    if (lane == 0) {
        sh_x[wave] = sx2;
        sh_k[wave] = sk2;
        sh_d[wave] = sxkw;
    }
    lds_barrier();

    __shared__ float sh_gate;
    if (tid == 0) {
        float tx = 0.0f, tk = 0.0f, td = 0.0f;
#pragma unroll
        for (int i = 0; i < 8; ++i) {
            tx += sh_x[i];
            tk += sh_k[i];
            td += sh_d[i];
        }
        const float inv_h = 1.0f / static_cast<float>(hidden);
        const float inv_x = rsqrtf(tx * inv_h + eps);
        const float inv_k = rsqrtf(tk * inv_h + eps);
        const float dot = td * inv_x * inv_k * rsqrtf(static_cast<float>(hidden));
        const float mag = sqrtf(fmaxf(fabsf(dot), 1.0e-6f));
        const float signed_mag = (dot < 0.0f) ? -mag : mag;
        sh_gate = 1.0f / (1.0f + __expf(-signed_mag));
    }
    lds_barrier();

    const float gate = sh_gate;
    for (int d = tid; d < hidden; d += 256) {
        res_streams[x_off + d] = fmaf(eg_kv[v_off + d], gate, res_streams[x_off + d]);
    }
}

// Fused TP2 NemoChonk wide residual write reading zero-copy BF16 peer directly from UMA recv_mr.
extern "C" __global__ void __launch_bounds__(256)
nemochonk_wide_res_write_add_peer_bf16_w32(
    float* __restrict__ streams,
    const float* __restrict__ mix,
    const float* __restrict__ write_w,
    const float* __restrict__ update,
    const uint32_t* __restrict__ peer_bf16_u32,
    int batch, int hidden, int hc)
{
    const int pos = static_cast<int>(blockIdx.x) * 256 + static_cast<int>(threadIdx.x);
    const int total = batch * hidden;
    if (pos >= total) return;
    const int t = pos / hidden;
    const int d = pos - t * hidden;

    const uint32_t pw = peer_bf16_u32[pos >> 1];
    const uint32_t bits = (pos & 1) ? (pw & 0xFFFF0000u) : (pw << 16);
    const float u = update[pos] + __uint_as_float(bits);
    const size_t base = static_cast<size_t>(t * hc) * hidden + d;

    if (hc == 3) {
        const float c0 = streams[base];
        const float c1 = streams[base + hidden];
        const float c2 = streams[base + 2 * hidden];
        streams[base]              = fmaf(mix[0], c0, fmaf(mix[1], c1, fmaf(mix[2], c2, write_w[0] * u)));
        streams[base + hidden]     = fmaf(mix[3], c0, fmaf(mix[4], c1, fmaf(mix[5], c2, write_w[1] * u)));
        streams[base + 2 * hidden] = fmaf(mix[6], c0, fmaf(mix[7], c1, fmaf(mix[8], c2, write_w[2] * u)));
    } else if (hc == 4) {
        const float c0 = streams[base];
        const float c1 = streams[base + hidden];
        const float c2 = streams[base + 2 * hidden];
        const float c3 = streams[base + 3 * hidden];
#pragma unroll
        for (int s = 0; s < 4; ++s) {
            const int mr = s * 4;
            streams[base + s * hidden] = fmaf(mix[mr], c0, fmaf(mix[mr + 1], c1, fmaf(mix[mr + 2], c2, fmaf(mix[mr + 3], c3, write_w[s] * u))));
        }
    } else {
        float cur[8];
        for (int s = 0; s < hc; ++s) cur[s] = streams[base + s * hidden];
        for (int s = 0; s < hc; ++s) {
            float acc = write_w[s] * u;
            const int mr = s * hc;
            for (int k = 0; k < hc; ++k) acc = fmaf(mix[mr + k], cur[k], acc);
            streams[base + s * hidden] = acc;
        }
    }
}

// Fused DeepSeek V4.1 mHC pre collapse + RMSNorm + FWHT-32 + Q8_1 blocksum (B=1, hidden % 32 == 0).
// Eliminates dsv41_mhc_pre launch and its intermediate global memory round-trip.
extern "C" __global__ void __launch_bounds__(256)
dsv41_mhc_pre_rms_norm_fwht_q8_1_w32(
    const float* __restrict__ streams,
    const float* __restrict__ pre_w,
    const float* __restrict__ norm_w,
    float* __restrict__ cur_out,
    float* __restrict__ normed_out,
    uint32_t* __restrict__ q8_qs,
    float* __restrict__ q8_scales,
    int32_t* __restrict__ q8_sums,
    int hc, int hidden, float eps)
{
    const int tid = static_cast<int>(threadIdx.x);
    const int lane = tid & 31;
    const int wave = tid >> 5;
    const int n_blk = hidden >> 5;

    float pw0 = 0.0f, pw1 = 0.0f, pw2 = 0.0f, pw3 = 0.0f;
    if (hc == 4) {
        pw0 = pre_w[0]; pw1 = pre_w[1]; pw2 = pre_w[2]; pw3 = pre_w[3];
    }

    float ss = 0.0f;
    for (int d = tid; d < hidden; d += 256) {
        float acc = 0.0f;
        if (hc == 4) {
            acc = fmaf(streams[d], pw0,
                  fmaf(streams[d + hidden], pw1,
                  fmaf(streams[d + 2 * hidden], pw2, streams[d + 3 * hidden] * pw3)));
        } else {
            for (int s = 0; s < hc; ++s) acc = fmaf(streams[s * hidden + d], pre_w[s], acc);
        }
        cur_out[d] = acc;
        ss = fmaf(acc, acc, ss);
    }
    ss = wave32_sum(ss);
    __shared__ float sh_ss[8];
    if (lane == 0) sh_ss[wave] = ss;
    lds_barrier();
    __shared__ float sh_inv;
    if (tid == 0) {
        float tot = 0.0f;
#pragma unroll
        for (int i = 0; i < 8; ++i) tot += sh_ss[i];
        sh_inv = rsqrtf(tot / static_cast<float>(hidden) + eps);
    }
    lds_barrier();
    const float inv_rms = sh_inv;

    // Register-only FWHT-32 + Q8_1 blocksum (1 block of 32 elems per wave!)
    const float fwht_norm = 0.17677669529663689f; // 1 / sqrt(32)
    for (int b = wave; b < n_blk; b += 8) {
        const int d = (b << 5) + lane;
        const float y = cur_out[d] * inv_rms * norm_w[d];
        normed_out[d] = y;
        float v = y;
        v = (lane & 1)  ? (__shfl_xor(v, 1, 32) - v)  : (v + __shfl_xor(v, 1, 32));
        v = (lane & 2)  ? (__shfl_xor(v, 2, 32) - v)  : (v + __shfl_xor(v, 2, 32));
        v = (lane & 4)  ? (__shfl_xor(v, 4, 32) - v)  : (v + __shfl_xor(v, 4, 32));
        v = (lane & 8)  ? (__shfl_xor(v, 8, 32) - v)  : (v + __shfl_xor(v, 8, 32));
        v = (lane & 16) ? (__shfl_xor(v, 16, 32) - v) : (v + __shfl_xor(v, 16, 32));
        v *= fwht_norm;

        float amax = fabsf(v);
        amax = fmaxf(amax, __shfl_xor(amax, 16, 32));
        amax = fmaxf(amax, __shfl_xor(amax, 8, 32));
        amax = fmaxf(amax, __shfl_xor(amax, 4, 32));
        amax = fmaxf(amax, __shfl_xor(amax, 2, 32));
        amax = fmaxf(amax, __shfl_xor(amax, 1, 32));
        const float d_q = amax / 127.0f;
        const float inv_d = (amax > 0.0f) ? (127.0f / amax) : 0.0f;
        int32_t q = __float2int_rn(v * inv_d);
        if (q < -127) q = -127;
        if (q > 127) q = 127;
        int32_t qsum = q;
        qsum += __shfl_xor(qsum, 1, 32);
        qsum += __shfl_xor(qsum, 2, 32);
        qsum += __shfl_xor(qsum, 4, 32);
        qsum += __shfl_xor(qsum, 8, 32);
        qsum += __shfl_xor(qsum, 16, 32);
        uint32_t packed = static_cast<uint32_t>(static_cast<uint8_t>(q)) << ((lane & 3) * 8);
        packed |= __shfl_xor(packed, 1, 32);
        packed |= __shfl_xor(packed, 2, 32);
        if ((lane & 3) == 0) {
            q8_qs[static_cast<size_t>(b) * 8u + static_cast<size_t>(lane >> 2)] = packed;
        }
        if (lane == 0) {
            q8_scales[b] = d_q;
            q8_sums[b] = qsum;
        }
    }
}
"#;
