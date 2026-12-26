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
typedef _Float16 f16x2_t __attribute__((ext_vector_type(2)));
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

// T1 prefill helpers: scaled f32 -> packed f16 (same f32 multiply + f16 cast order as the
// CubeCL f16 WMMA loader) and prequantized Q8_1 -> 8 f16 (f32 q*d then f16 cast).
static __device__ __forceinline__ uint4 ld_f32_8_to_f16_u4_scaled(const float* p, float scale) {
    const float4 v0 = *reinterpret_cast<const float4*>(p);
    const float4 v1 = *reinterpret_cast<const float4*>(p + 4);
    _Float16 h[8] = {
        static_cast<_Float16>(v0.x * scale), static_cast<_Float16>(v0.y * scale),
        static_cast<_Float16>(v0.z * scale), static_cast<_Float16>(v0.w * scale),
        static_cast<_Float16>(v1.x * scale), static_cast<_Float16>(v1.y * scale),
        static_cast<_Float16>(v1.z * scale), static_cast<_Float16>(v1.w * scale),
    };
    return *reinterpret_cast<const uint4*>(h);
}

static __device__ __forceinline__ uint4 dequant_q8_8_to_u4_f32d(uint2 q2, float d) {
    const int8_t* q = reinterpret_cast<const int8_t*>(&q2);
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

// =========================================================================
// Wave 2A/2B: Pre-quantized Double-Buffered XOR-Swizzled INT8 WMMA (gfx11*)
// =========================================================================

// One Wave32 per 32-element block (matches `quantize_f32_to_q8_1_kernel` layout exactly:
// q8_qs = [total_blocks * 8] u32 (4 signed i8/u32), q8_scales = [total_blocks] float).
extern "C" __global__ void __launch_bounds__(256)
quantize_f32_to_q8_1_w32(
    const float* __restrict__ x,
    uint32_t* __restrict__ q8_qs,
    float* __restrict__ q8_scales,
    int total_blocks)
{
    const int tid = static_cast<int>(threadIdx.x);
    const int lane = tid & 31;
    const int wave = tid >> 5;
    const int b = static_cast<int>(blockIdx.x) * 8 + wave;
    if (b >= total_blocks) return;
    const float v = x[static_cast<size_t>(b) * 32u + static_cast<size_t>(lane)];
    float amax = fabsf(v);
    amax = fmaxf(amax, __shfl_xor(amax, 16, 32));
    amax = fmaxf(amax, __shfl_xor(amax, 8, 32));
    amax = fmaxf(amax, __shfl_xor(amax, 4, 32));
    amax = fmaxf(amax, __shfl_xor(amax, 2, 32));
    amax = fmaxf(amax, __shfl_xor(amax, 1, 32));
    const float d_q = amax * (1.0f / 127.0f);
    const float inv_d = (amax > 0.0f) ? (127.0f / amax) : 0.0f;
    int32_t q = __float2int_rn(v * inv_d);
    if (q < -127) q = -127;
    if (q > 127) q = 127;
    uint32_t packed = static_cast<uint32_t>(static_cast<uint8_t>(q)) << ((lane & 3) * 8);
    packed |= __shfl_xor(packed, 1, 32);
    packed |= __shfl_xor(packed, 2, 32);
    if ((lane & 3) == 0) {
        q8_qs[static_cast<size_t>(b) * 8u + static_cast<size_t>(lane >> 2)] = packed;
    }
    if (lane == 0) {
        q8_scales[b] = d_q;
    }
}

static __device__ __forceinline__ i8x16_t load_i8_16_u4(const int8_t* p) {
    const uint4 v = *reinterpret_cast<const uint4*>(p);
    const uint32_t w[4] = {v.x, v.y, v.z, v.w};
    return __builtin_bit_cast(i8x16_t, w);
}

// 2A-1: Pre-quantized double-buffered XOR-swizzled Q8_0 SoA 64x128x64 INT8 WMMA
// LDS: 2 * (64*64 + 128*64 + 64*8 + 128*8) = 27.6 KiB -> 2 WGs/CU on gfx1151, 1 barrier/K-step.
extern "C" __global__ void __launch_bounds__(256, 2)
gemm_q8_0_soa_preq_64x128_bk64_i8(
    const uint32_t* __restrict__ x_qs,
    const float* __restrict__ x_scales,
    const uint32_t* __restrict__ w_qs,
    const _Float16* __restrict__ w_scales,
    float* __restrict__ Y,
    int M, int N, int K,
    int w_qs_stride_u32,
    int w_spr_f16)
{
#if DUBU_WMMA_GFX11
    constexpr int BM = 64, BN = 128, BK = 64, GM = 8;
    __shared__ int8_t sA[2][BM][BK] __attribute__((aligned(16)));
    __shared__ int8_t sB[2][BN][BK] __attribute__((aligned(16)));
    __shared__ float sA_sc[2][BM][2];
    __shared__ float sB_sc[2][BN][2];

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

    const int x_qs_stride = K >> 2;
    const int x_spr = K >> 5;
    const int sr = tid >> 2;      // 0..63
    const int sq4 = tid & 3;      // 0..3 (16 i8 = uint4)
    const int bh = sq4 >> 1;      // 0..1
    const int half = sq4 & 1;     // 0..1
    const int sw_sr = (sq4 ^ (sr & 3)) << 4;

    const bool a_valid = (m0 + sr) < M;
    const bool b0_valid = (n0 + sr) < N;
    const bool b1_valid = (n0 + sr + 64) < N;

    uint4 qa, qb0, qb1;
    float da = 0.0f;
    uint16_t db0_bits = 0, db1_bits = 0;

    auto load_tile = [&](int k0) {
        const int blk32 = (k0 >> 5) + bh;
        if (a_valid) {
            const int a_row = m0 + sr;
            qa = *reinterpret_cast<const uint4*>(
                x_qs + static_cast<int64_t>(a_row) * x_qs_stride + (k0 >> 2) + sq4 * 4);
            if (half == 0) da = x_scales[static_cast<int64_t>(a_row) * x_spr + blk32];
        }
        const uint16_t* w_sc_u16 = reinterpret_cast<const uint16_t*>(w_scales);
        if (b0_valid) {
            const int b_row0 = n0 + sr;
            qb0 = *reinterpret_cast<const uint4*>(
                w_qs + static_cast<int64_t>(b_row0) * w_qs_stride_u32 + (k0 >> 2) + sq4 * 4);
            if (half == 0) db0_bits = w_sc_u16[static_cast<int64_t>(b_row0) * w_spr_f16 + blk32];
        }
        if (b1_valid) {
            const int b_row1 = n0 + sr + 64;
            qb1 = *reinterpret_cast<const uint4*>(
                w_qs + static_cast<int64_t>(b_row1) * w_qs_stride_u32 + (k0 >> 2) + sq4 * 4);
            if (half == 0) db1_bits = w_sc_u16[static_cast<int64_t>(b_row1) * w_spr_f16 + blk32];
        }
    };

    auto store_tile = [&](int buf) {
        const uint4 z4 = make_uint4(0u, 0u, 0u, 0u);
        if (a_valid) { *reinterpret_cast<uint4*>(&sA[buf][sr][sw_sr]) = qa; } else { *reinterpret_cast<uint4*>(&sA[buf][sr][sw_sr]) = z4; }
        if (b0_valid) { *reinterpret_cast<uint4*>(&sB[buf][sr][sw_sr]) = qb0; } else { *reinterpret_cast<uint4*>(&sB[buf][sr][sw_sr]) = z4; }
        if (b1_valid) { *reinterpret_cast<uint4*>(&sB[buf][sr + 64][sw_sr]) = qb1; } else { *reinterpret_cast<uint4*>(&sB[buf][sr + 64][sw_sr]) = z4; }
        if (half == 0) {
            sA_sc[buf][sr][bh] = a_valid ? da : 0.0f;
            sB_sc[buf][sr][bh] = b0_valid ? f16_bits_to_f32(db0_bits) : 0.0f;
            sB_sc[buf][sr + 64][bh] = b1_valid ? f16_bits_to_f32(db1_bits) : 0.0f;
        }
    };

    f32x8_t acc[2][2];
#pragma unroll
    for (int i = 0; i < 2; ++i)
#pragma unroll
        for (int j = 0; j < 2; ++j)
            acc[i][j] = f32x8_t{0, 0, 0, 0, 0, 0, 0, 0};

    load_tile(0);
    store_tile(0);
    lds_barrier();

    const int ar = 32 * wm + l16;
    const int br = 32 * wn + l16;
    const int r_mask = l16 & 3;
    int buf = 0;

    for (int k0 = 0; k0 < K; k0 += BK) {
        const bool more = (k0 + BK) < K;
        const int nbuf = buf ^ 1;
        if (more) load_tile(k0 + BK);

#pragma clang loop unroll(disable)
        for (int b_sub = 0; b_sub < 2; ++b_sub) {
            i32x8_t iacc00 = {0, 0, 0, 0, 0, 0, 0, 0};
            i32x8_t iacc10 = {0, 0, 0, 0, 0, 0, 0, 0};
            i32x8_t iacc01 = {0, 0, 0, 0, 0, 0, 0, 0};
            i32x8_t iacc11 = {0, 0, 0, 0, 0, 0, 0, 0};
#pragma unroll
            for (int sub = 0; sub < 2; ++sub) {
                const int c = (b_sub << 1) | sub;
                const int sw_k = (c ^ r_mask) << 4;
                const i8x16_t a0 = load_i8_16_u4(&sA[buf][ar + 0][sw_k]);
                const i8x16_t a1 = load_i8_16_u4(&sA[buf][ar + 16][sw_k]);
                const i8x16_t b0 = load_i8_16_u4(&sB[buf][br + 0][sw_k]);
                const i8x16_t b1 = load_i8_16_u4(&sB[buf][br + 16][sw_k]);
                iacc00 = __builtin_amdgcn_wmma_i32_16x16x16_iu8_w32(true, a0, true, b0, iacc00, false);
                iacc10 = __builtin_amdgcn_wmma_i32_16x16x16_iu8_w32(true, a1, true, b0, iacc10, false);
                iacc01 = __builtin_amdgcn_wmma_i32_16x16x16_iu8_w32(true, a0, true, b1, iacc01, false);
                iacc11 = __builtin_amdgcn_wmma_i32_16x16x16_iu8_w32(true, a1, true, b1, iacc11, false);
            }
            const float sb0 = sB_sc[buf][br + 0][b_sub];
            const float sb1 = sB_sc[buf][br + 16][b_sub];
#pragma unroll
            for (int e = 0; e < 8; ++e) {
                const int mr = 32 * wm + wmma_d_row(e, hi);
                const float sa0 = sA_sc[buf][mr][b_sub];
                const float sa1 = sA_sc[buf][mr + 16][b_sub];
                acc[0][0][e] = fmaf(static_cast<float>(iacc00[e]), sa0 * sb0, acc[0][0][e]);
                acc[1][0][e] = fmaf(static_cast<float>(iacc10[e]), sa1 * sb0, acc[1][0][e]);
                acc[0][1][e] = fmaf(static_cast<float>(iacc01[e]), sa0 * sb1, acc[0][1][e]);
                acc[1][1][e] = fmaf(static_cast<float>(iacc11[e]), sa1 * sb1, acc[1][1][e]);
            }
        }

        if (more) {
            store_tile(nbuf);
            lds_barrier();
        }
        buf = nbuf;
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
                if (m < M) Y[static_cast<int64_t>(m) * N + n] = acc[i][j][e];
            }
        }
    }
#endif
}

// 2A-2: Pre-quantized double-buffered XOR-swizzled Q8_0 SoA 128x128x64 INT8 WMMA
// LDS: 2 * (128*64 + 128*64 + 128*8 + 128*8) = 36.0 KiB -> 1 WG/CU, 32 WMMAs/wave/K-step.
extern "C" __global__ void __launch_bounds__(256, 1)
gemm_q8_0_soa_preq_128x128_bk64_i8(
    const uint32_t* __restrict__ x_qs,
    const float* __restrict__ x_scales,
    const uint32_t* __restrict__ w_qs,
    const _Float16* __restrict__ w_scales,
    float* __restrict__ Y,
    int M, int N, int K,
    int w_qs_stride_u32,
    int w_spr_f16)
{
#if DUBU_WMMA_GFX11
    constexpr int BM = 128, BN = 128, BK = 64, GM = 8;
    __shared__ int8_t sA[2][BM][BK] __attribute__((aligned(16)));
    __shared__ int8_t sB[2][BN][BK] __attribute__((aligned(16)));
    __shared__ float sA_sc[2][BM][2];
    __shared__ float sB_sc[2][BN][2];

    const int tid = static_cast<int>(threadIdx.x);
    const int lane = tid & 31;
    const int wave = tid >> 5;
    const int l16 = lane & 15;
    const int hi = lane >> 4;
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

    const int x_qs_stride = K >> 2;
    const int x_spr = K >> 5;
    const int sr = tid >> 2;
    const int sq4 = tid & 3;
    const int bh = sq4 >> 1;
    const int half = sq4 & 1;
    const int sw_sr = (sq4 ^ (sr & 3)) << 4;

    uint4 qa0, qa1, qb0, qb1;
    float da0 = 0.0f, da1 = 0.0f;
    uint16_t db0_bits = 0, db1_bits = 0;

    auto load_tile = [&](int k0) {
        const int blk32 = (k0 >> 5) + bh;
        const uint16_t* w_sc_u16 = reinterpret_cast<const uint16_t*>(w_scales);
        const int a_row0 = m0 + sr;
        if (a_row0 < M) {
            qa0 = *reinterpret_cast<const uint4*>(x_qs + static_cast<int64_t>(a_row0) * x_qs_stride + (k0 >> 2) + sq4 * 4);
            if (half == 0) da0 = x_scales[static_cast<int64_t>(a_row0) * x_spr + blk32];
        } else { qa0 = make_uint4(0u,0u,0u,0u); if (half == 0) da0 = 0.0f; }
        const int a_row1 = m0 + sr + 64;
        if (a_row1 < M) {
            qa1 = *reinterpret_cast<const uint4*>(x_qs + static_cast<int64_t>(a_row1) * x_qs_stride + (k0 >> 2) + sq4 * 4);
            if (half == 0) da1 = x_scales[static_cast<int64_t>(a_row1) * x_spr + blk32];
        } else { qa1 = make_uint4(0u,0u,0u,0u); if (half == 0) da1 = 0.0f; }
        const int b_row0 = n0 + sr;
        if (b_row0 < N) {
            qb0 = *reinterpret_cast<const uint4*>(w_qs + static_cast<int64_t>(b_row0) * w_qs_stride_u32 + (k0 >> 2) + sq4 * 4);
            if (half == 0) db0_bits = w_sc_u16[static_cast<int64_t>(b_row0) * w_spr_f16 + blk32];
        } else { qb0 = make_uint4(0u,0u,0u,0u); if (half == 0) db0_bits = 0; }
        const int b_row1 = n0 + sr + 64;
        if (b_row1 < N) {
            qb1 = *reinterpret_cast<const uint4*>(w_qs + static_cast<int64_t>(b_row1) * w_qs_stride_u32 + (k0 >> 2) + sq4 * 4);
            if (half == 0) db1_bits = w_sc_u16[static_cast<int64_t>(b_row1) * w_spr_f16 + blk32];
        } else { qb1 = make_uint4(0u,0u,0u,0u); if (half == 0) db1_bits = 0; }
    };

    auto store_tile = [&](int buf) {
        *reinterpret_cast<uint4*>(&sA[buf][sr][sw_sr]) = qa0;
        *reinterpret_cast<uint4*>(&sA[buf][sr + 64][sw_sr]) = qa1;
        *reinterpret_cast<uint4*>(&sB[buf][sr][sw_sr]) = qb0;
        *reinterpret_cast<uint4*>(&sB[buf][sr + 64][sw_sr]) = qb1;
        if (half == 0) {
            sA_sc[buf][sr][bh] = da0;
            sA_sc[buf][sr + 64][bh] = da1;
            sB_sc[buf][sr][bh] = f16_bits_to_f32(db0_bits);
            sB_sc[buf][sr + 64][bh] = f16_bits_to_f32(db1_bits);
        }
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
    const int r_mask = l16 & 3;
    int buf = 0;

    for (int k0 = 0; k0 < K; k0 += BK) {
        const bool more = (k0 + BK) < K;
        const int nbuf = buf ^ 1;
        if (more) load_tile(k0 + BK);

#pragma clang loop unroll(disable)
        for (int b_sub = 0; b_sub < 2; ++b_sub) {
            const float sb0 = sB_sc[buf][br + 0][b_sub];
            const float sb1 = sB_sc[buf][br + 16][b_sub];
            {
                i32x8_t iacc00 = {0, 0, 0, 0, 0, 0, 0, 0};
                i32x8_t iacc10 = {0, 0, 0, 0, 0, 0, 0, 0};
                i32x8_t iacc01 = {0, 0, 0, 0, 0, 0, 0, 0};
                i32x8_t iacc11 = {0, 0, 0, 0, 0, 0, 0, 0};
#pragma unroll
                for (int sub = 0; sub < 2; ++sub) {
                    const int c = (b_sub << 1) | sub;
                    const int sw_k = (c ^ r_mask) << 4;
                    const i8x16_t a0 = load_i8_16_u4(&sA[buf][ar + 0][sw_k]);
                    const i8x16_t a1 = load_i8_16_u4(&sA[buf][ar + 16][sw_k]);
                    const i8x16_t b0 = load_i8_16_u4(&sB[buf][br + 0][sw_k]);
                    const i8x16_t b1 = load_i8_16_u4(&sB[buf][br + 16][sw_k]);
                    iacc00 = __builtin_amdgcn_wmma_i32_16x16x16_iu8_w32(true, a0, true, b0, iacc00, false);
                    iacc10 = __builtin_amdgcn_wmma_i32_16x16x16_iu8_w32(true, a1, true, b0, iacc10, false);
                    iacc01 = __builtin_amdgcn_wmma_i32_16x16x16_iu8_w32(true, a0, true, b1, iacc01, false);
                    iacc11 = __builtin_amdgcn_wmma_i32_16x16x16_iu8_w32(true, a1, true, b1, iacc11, false);
                }
#pragma unroll
                for (int e = 0; e < 8; ++e) {
                    const int mr = 64 * wm + wmma_d_row(e, hi);
                    const float sa0 = sA_sc[buf][mr][b_sub];
                    const float sa1 = sA_sc[buf][mr + 16][b_sub];
                    acc[0][0][e] = fmaf(static_cast<float>(iacc00[e]), sa0 * sb0, acc[0][0][e]);
                    acc[1][0][e] = fmaf(static_cast<float>(iacc10[e]), sa1 * sb0, acc[1][0][e]);
                    acc[0][1][e] = fmaf(static_cast<float>(iacc01[e]), sa0 * sb1, acc[0][1][e]);
                    acc[1][1][e] = fmaf(static_cast<float>(iacc11[e]), sa1 * sb1, acc[1][1][e]);
                }
            }
            {
                i32x8_t iacc00 = {0, 0, 0, 0, 0, 0, 0, 0};
                i32x8_t iacc10 = {0, 0, 0, 0, 0, 0, 0, 0};
                i32x8_t iacc01 = {0, 0, 0, 0, 0, 0, 0, 0};
                i32x8_t iacc11 = {0, 0, 0, 0, 0, 0, 0, 0};
#pragma unroll
                for (int sub = 0; sub < 2; ++sub) {
                    const int c = (b_sub << 1) | sub;
                    const int sw_k = (c ^ r_mask) << 4;
                    const i8x16_t a0 = load_i8_16_u4(&sA[buf][ar + 32][sw_k]);
                    const i8x16_t a1 = load_i8_16_u4(&sA[buf][ar + 48][sw_k]);
                    const i8x16_t b0 = load_i8_16_u4(&sB[buf][br + 0][sw_k]);
                    const i8x16_t b1 = load_i8_16_u4(&sB[buf][br + 16][sw_k]);
                    iacc00 = __builtin_amdgcn_wmma_i32_16x16x16_iu8_w32(true, a0, true, b0, iacc00, false);
                    iacc10 = __builtin_amdgcn_wmma_i32_16x16x16_iu8_w32(true, a1, true, b0, iacc10, false);
                    iacc01 = __builtin_amdgcn_wmma_i32_16x16x16_iu8_w32(true, a0, true, b1, iacc01, false);
                    iacc11 = __builtin_amdgcn_wmma_i32_16x16x16_iu8_w32(true, a1, true, b1, iacc11, false);
                }
#pragma unroll
                for (int e = 0; e < 8; ++e) {
                    const int mr = 64 * wm + 32 + wmma_d_row(e, hi);
                    const float sa0 = sA_sc[buf][mr][b_sub];
                    const float sa1 = sA_sc[buf][mr + 16][b_sub];
                    acc[2][0][e] = fmaf(static_cast<float>(iacc00[e]), sa0 * sb0, acc[2][0][e]);
                    acc[3][0][e] = fmaf(static_cast<float>(iacc10[e]), sa1 * sb0, acc[3][0][e]);
                    acc[2][1][e] = fmaf(static_cast<float>(iacc01[e]), sa0 * sb1, acc[2][1][e]);
                    acc[3][1][e] = fmaf(static_cast<float>(iacc11[e]), sa1 * sb1, acc[3][1][e]);
                }
            }
        }

        if (more) {
            store_tile(nbuf);
            lds_barrier();
        }
        buf = nbuf;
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
                if (m < M) Y[static_cast<int64_t>(m) * N + n] = acc[i][j][e];
            }
        }
    }
#endif
}

// 2A-3: Pre-quantized double-buffered XOR-swizzled Q8_0 SoA Fused Gate+Up+Act 128x64x64 INT8 WMMA
extern "C" __global__ void __launch_bounds__(256, 1)
gemm_q8_0_soa_gate_up_act_preq_128x64_bk64_i8(
    const uint32_t* __restrict__ x_qs,
    const float* __restrict__ x_scales,
    const uint32_t* __restrict__ g_qs,
    const _Float16* __restrict__ g_scales,
    const uint32_t* __restrict__ u_qs,
    const _Float16* __restrict__ u_scales,
    float* __restrict__ Y,
    int M, int N, int K,
    int w_qs_stride_u32,
    int w_spr_f16,
    int act_type)
{
#if DUBU_WMMA_GFX11
    constexpr int BM = 128, BN = 64, BK = 64, GM = 8;
    __shared__ int8_t sA[2][BM][BK] __attribute__((aligned(16)));
    __shared__ int8_t sG[2][BN][BK] __attribute__((aligned(16)));
    __shared__ int8_t sU[2][BN][BK] __attribute__((aligned(16)));
    __shared__ float sA_sc[2][BM][2];
    __shared__ float sG_sc[2][BN][2];
    __shared__ float sU_sc[2][BN][2];

    const int tid = static_cast<int>(threadIdx.x);
    const int lane = tid & 31;
    const int wave = tid >> 5;
    const int l16 = lane & 15;
    const int hi = lane >> 4;
    const int wm = wave & 3;   // 4 along M (32 rows each)
    const int wn = wave >> 2;  // 2 along N (32 cols each)

    const int num_m = (M + BM - 1) / BM;
    const int num_n = (N + BN - 1) / BN;
    const int b = static_cast<int>(blockIdx.x);
    const int group = b / (GM * num_n);
    const int first_m = group * GM;
    const int gsize = min(GM, num_m - first_m);
    const int rem = b % (GM * num_n);
    const int m0 = (first_m + rem % gsize) * BM;
    const int n0 = (rem / gsize) * BN;

    const int x_qs_stride = K >> 2;
    const int x_spr = K >> 5;
    const int sr = tid >> 2;
    const int sq4 = tid & 3;
    const int bh = sq4 >> 1;
    const int half = sq4 & 1;
    const int sw_sr = (sq4 ^ (sr & 3)) << 4;

    uint4 qa0, qa1, qg, qu;
    float da0 = 0.0f, da1 = 0.0f;
    uint16_t dg_bits = 0, du_bits = 0;

    auto load_tile = [&](int k0) {
        const int blk32 = (k0 >> 5) + bh;
        const uint16_t* g_sc_u16 = reinterpret_cast<const uint16_t*>(g_scales);
        const uint16_t* u_sc_u16 = reinterpret_cast<const uint16_t*>(u_scales);
        const int a_row0 = m0 + sr;
        if (a_row0 < M) {
            qa0 = *reinterpret_cast<const uint4*>(x_qs + static_cast<int64_t>(a_row0) * x_qs_stride + (k0 >> 2) + sq4 * 4);
            if (half == 0) da0 = x_scales[static_cast<int64_t>(a_row0) * x_spr + blk32];
        } else { qa0 = make_uint4(0u,0u,0u,0u); if (half == 0) da0 = 0.0f; }
        const int a_row1 = m0 + sr + 64;
        if (a_row1 < M) {
            qa1 = *reinterpret_cast<const uint4*>(x_qs + static_cast<int64_t>(a_row1) * x_qs_stride + (k0 >> 2) + sq4 * 4);
            if (half == 0) da1 = x_scales[static_cast<int64_t>(a_row1) * x_spr + blk32];
        } else { qa1 = make_uint4(0u,0u,0u,0u); if (half == 0) da1 = 0.0f; }
        const int b_row = n0 + sr;
        if (b_row < N) {
            qg = *reinterpret_cast<const uint4*>(g_qs + static_cast<int64_t>(b_row) * w_qs_stride_u32 + (k0 >> 2) + sq4 * 4);
            qu = *reinterpret_cast<const uint4*>(u_qs + static_cast<int64_t>(b_row) * w_qs_stride_u32 + (k0 >> 2) + sq4 * 4);
            if (half == 0) {
                dg_bits = g_sc_u16[static_cast<int64_t>(b_row) * w_spr_f16 + blk32];
                du_bits = u_sc_u16[static_cast<int64_t>(b_row) * w_spr_f16 + blk32];
            }
        } else {
            qg = make_uint4(0u,0u,0u,0u); qu = make_uint4(0u,0u,0u,0u);
            if (half == 0) { dg_bits = 0; du_bits = 0; }
        }
    };

    auto store_tile = [&](int buf) {
        *reinterpret_cast<uint4*>(&sA[buf][sr][sw_sr]) = qa0;
        *reinterpret_cast<uint4*>(&sA[buf][sr + 64][sw_sr]) = qa1;
        *reinterpret_cast<uint4*>(&sG[buf][sr][sw_sr]) = qg;
        *reinterpret_cast<uint4*>(&sU[buf][sr][sw_sr]) = qu;
        if (half == 0) {
            sA_sc[buf][sr][bh] = da0;
            sA_sc[buf][sr + 64][bh] = da1;
            sG_sc[buf][sr][bh] = f16_bits_to_f32(dg_bits);
            sU_sc[buf][sr][bh] = f16_bits_to_f32(du_bits);
        }
    };

    f32x8_t acc_g[2][2], acc_u[2][2];
#pragma unroll
    for (int i = 0; i < 2; ++i)
#pragma unroll
        for (int j = 0; j < 2; ++j) {
            acc_g[i][j] = f32x8_t{0, 0, 0, 0, 0, 0, 0, 0};
            acc_u[i][j] = f32x8_t{0, 0, 0, 0, 0, 0, 0, 0};
        }

    load_tile(0);
    store_tile(0);
    lds_barrier();

    const int ar = 32 * wm + l16;
    const int br = 32 * wn + l16;
    const int r_mask = l16 & 3;
    int buf = 0;

    for (int k0 = 0; k0 < K; k0 += BK) {
        const bool more = (k0 + BK) < K;
        const int nbuf = buf ^ 1;
        if (more) load_tile(k0 + BK);

#pragma clang loop unroll(disable)
        for (int b_sub = 0; b_sub < 2; ++b_sub) {
            const float sg0 = sG_sc[buf][br + 0][b_sub], sg1 = sG_sc[buf][br + 16][b_sub];
            const float su0 = sU_sc[buf][br + 0][b_sub], su1 = sU_sc[buf][br + 16][b_sub];
            {
                i32x8_t g00 = {0,0,0,0,0,0,0,0}, g10 = {0,0,0,0,0,0,0,0};
                i32x8_t g01 = {0,0,0,0,0,0,0,0}, g11 = {0,0,0,0,0,0,0,0};
#pragma unroll
                for (int sub = 0; sub < 2; ++sub) {
                    const int c = (b_sub << 1) | sub;
                    const int sw_k = (c ^ r_mask) << 4;
                    const i8x16_t a0 = load_i8_16_u4(&sA[buf][ar + 0][sw_k]);
                    const i8x16_t a1 = load_i8_16_u4(&sA[buf][ar + 16][sw_k]);
                    const i8x16_t bg0 = load_i8_16_u4(&sG[buf][br + 0][sw_k]);
                    const i8x16_t bg1 = load_i8_16_u4(&sG[buf][br + 16][sw_k]);
                    g00 = __builtin_amdgcn_wmma_i32_16x16x16_iu8_w32(true, a0, true, bg0, g00, false);
                    g10 = __builtin_amdgcn_wmma_i32_16x16x16_iu8_w32(true, a1, true, bg0, g10, false);
                    g01 = __builtin_amdgcn_wmma_i32_16x16x16_iu8_w32(true, a0, true, bg1, g01, false);
                    g11 = __builtin_amdgcn_wmma_i32_16x16x16_iu8_w32(true, a1, true, bg1, g11, false);
                }
#pragma unroll
                for (int e = 0; e < 8; ++e) {
                    const int mr = 32 * wm + wmma_d_row(e, hi);
                    const float sa0 = sA_sc[buf][mr][b_sub], sa1 = sA_sc[buf][mr + 16][b_sub];
                    acc_g[0][0][e] = fmaf(static_cast<float>(g00[e]), sa0 * sg0, acc_g[0][0][e]);
                    acc_g[1][0][e] = fmaf(static_cast<float>(g10[e]), sa1 * sg0, acc_g[1][0][e]);
                    acc_g[0][1][e] = fmaf(static_cast<float>(g01[e]), sa0 * sg1, acc_g[0][1][e]);
                    acc_g[1][1][e] = fmaf(static_cast<float>(g11[e]), sa1 * sg1, acc_g[1][1][e]);
                }
            }
            {
                i32x8_t u00 = {0,0,0,0,0,0,0,0}, u10 = {0,0,0,0,0,0,0,0};
                i32x8_t u01 = {0,0,0,0,0,0,0,0}, u11 = {0,0,0,0,0,0,0,0};
#pragma unroll
                for (int sub = 0; sub < 2; ++sub) {
                    const int c = (b_sub << 1) | sub;
                    const int sw_k = (c ^ r_mask) << 4;
                    const i8x16_t a0 = load_i8_16_u4(&sA[buf][ar + 0][sw_k]);
                    const i8x16_t a1 = load_i8_16_u4(&sA[buf][ar + 16][sw_k]);
                    const i8x16_t bu0 = load_i8_16_u4(&sU[buf][br + 0][sw_k]);
                    const i8x16_t bu1 = load_i8_16_u4(&sU[buf][br + 16][sw_k]);
                    u00 = __builtin_amdgcn_wmma_i32_16x16x16_iu8_w32(true, a0, true, bu0, u00, false);
                    u10 = __builtin_amdgcn_wmma_i32_16x16x16_iu8_w32(true, a1, true, bu0, u10, false);
                    u01 = __builtin_amdgcn_wmma_i32_16x16x16_iu8_w32(true, a0, true, bu1, u01, false);
                    u11 = __builtin_amdgcn_wmma_i32_16x16x16_iu8_w32(true, a1, true, bu1, u11, false);
                }
#pragma unroll
                for (int e = 0; e < 8; ++e) {
                    const int mr = 32 * wm + wmma_d_row(e, hi);
                    const float sa0 = sA_sc[buf][mr][b_sub], sa1 = sA_sc[buf][mr + 16][b_sub];
                    acc_u[0][0][e] = fmaf(static_cast<float>(u00[e]), sa0 * su0, acc_u[0][0][e]);
                    acc_u[1][0][e] = fmaf(static_cast<float>(u10[e]), sa1 * su0, acc_u[1][0][e]);
                    acc_u[0][1][e] = fmaf(static_cast<float>(u01[e]), sa0 * su1, acc_u[0][1][e]);
                    acc_u[1][1][e] = fmaf(static_cast<float>(u11[e]), sa1 * su1, acc_u[1][1][e]);
                }
            }
        }

        if (more) {
            store_tile(nbuf);
            lds_barrier();
        }
        buf = nbuf;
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
                    const float g = acc_g[i][j][e];
                    const float u = acc_u[i][j][e];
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
    }
#endif
}

static __device__ __forceinline__ uint4 unpack_uprog24_half_i8(uint32_t ph, uint32_t pl) {
    int8_t qi[16];
#pragma unroll
    for (int i = 0; i < 16; ++i) {
        const int q = static_cast<int>(((ph & 3u) << 2) | (pl & 3u));
        qi[i] = static_cast<int8_t>((q << 1) - 15);
        ph >>= 2; pl >>= 2;
    }
    return *reinterpret_cast<const uint4*>(qi);
}

// 2B-1: W4A8 INT8 WMMA UProg24 64x128x64 (exact: w_i8 = (q<<1)-15, scale = 0.5 * s)
extern "C" __global__ void __launch_bounds__(256, 2)
gemm_uprog24_preq_64x128_bk64_i8(
    const uint32_t* __restrict__ plane_hi,
    const uint32_t* __restrict__ plane_lo,
    const uint32_t* __restrict__ scales,
    const uint32_t* __restrict__ x_qs,
    const float* __restrict__ x_scales,
    float* __restrict__ Y,
    int M, int N, int K)
{
#if DUBU_WMMA_GFX11
    constexpr int BM = 64, BN = 128, BK = 64, GM = 8;
    __shared__ int8_t sA[2][BM][BK] __attribute__((aligned(16)));
    __shared__ int8_t sB[2][BN][BK] __attribute__((aligned(16)));
    __shared__ float sA_sc[2][BM][2];
    __shared__ float sB_sc[2][BN][2];

    const int tid = static_cast<int>(threadIdx.x);
    const int lane = tid & 31;
    const int wave = tid >> 5;
    const int l16 = lane & 15;
    const int hi = lane >> 4;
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
    const int x_qs_stride = K >> 2;
    const int sr = tid >> 2;
    const int sq4 = tid & 3;
    const int bh_a = sq4 >> 1;
    const int half_a = sq4 & 1;
    const int sw_a = (sq4 ^ (sr & 3)) << 4;

    const int wr = tid >> 1;  // 0..127
    const int bh_b = tid & 1; // 0..1
    const int grow = n0 + wr;
    const bool r_valid = (grow < N);
    const int rq = grow >> 2;
    const uint32_t s_sh = static_cast<uint32_t>((grow & 3) * 8);
    const int sw_b0 = ((bh_b * 2 + 0) ^ (wr & 3)) << 4;
    const int sw_b1 = ((bh_b * 2 + 1) ^ (wr & 3)) << 4;

    const bool a_valid = (m0 + sr) < M;
    uint4 qa;
    float da = 0.0f;
    uint32_t ph0 = 0, ph1 = 0, pl0 = 0, pl1 = 0;
    uint32_t sc_b_raw = 0;

    auto load_tile = [&](int k0) {
        if (a_valid) {
            const int a_row = m0 + sr;
            qa = *reinterpret_cast<const uint4*>(x_qs + static_cast<int64_t>(a_row) * x_qs_stride + (k0 >> 2) + sq4 * 4);
            if (half_a == 0) da = x_scales[static_cast<int64_t>(a_row) * bpr + (k0 >> 5) + bh_a];
        }
        if (r_valid) {
            const int blk = (k0 >> 5) + bh_b;
            sc_b_raw = scales[static_cast<size_t>(rq * bpr + blk)];
            const size_t off = static_cast<size_t>(grow * bpr + blk) * 2u;
            ph0 = plane_hi[off]; ph1 = plane_hi[off + 1u];
            pl0 = plane_lo[off]; pl1 = plane_lo[off + 1u];
        }
    };

    auto store_tile = [&](int buf) {
        const uint4 z4 = make_uint4(0u, 0u, 0u, 0u);
        if (a_valid) { *reinterpret_cast<uint4*>(&sA[buf][sr][sw_a]) = qa; } else { *reinterpret_cast<uint4*>(&sA[buf][sr][sw_a]) = z4; }
        if (half_a == 0) sA_sc[buf][sr][bh_a] = a_valid ? da : 0.0f;
        if (r_valid) {
            *reinterpret_cast<uint4*>(&sB[buf][wr][sw_b0]) = unpack_uprog24_half_i8(ph0, pl0);
            *reinterpret_cast<uint4*>(&sB[buf][wr][sw_b1]) = unpack_uprog24_half_i8(ph1, pl1);
            sB_sc[buf][wr][bh_b] = 0.5f * unpack_ue5m3_f32(sc_b_raw >> s_sh);
        } else {
            *reinterpret_cast<uint4*>(&sB[buf][wr][sw_b0]) = z4;
            *reinterpret_cast<uint4*>(&sB[buf][wr][sw_b1]) = z4;
            sB_sc[buf][wr][bh_b] = 0.0f;
        }
    };

    f32x8_t acc[2][2];
#pragma unroll
    for (int i = 0; i < 2; ++i)
#pragma unroll
        for (int j = 0; j < 2; ++j)
            acc[i][j] = f32x8_t{0, 0, 0, 0, 0, 0, 0, 0};

    load_tile(0);
    store_tile(0);
    lds_barrier();

    const int ar = 32 * wm + l16;
    const int br = 32 * wn + l16;
    const int r_mask = l16 & 3;
    int buf = 0;

    for (int k0 = 0; k0 < K; k0 += BK) {
        const bool more = (k0 + BK) < K;
        const int nbuf = buf ^ 1;
        if (more) load_tile(k0 + BK);

#pragma clang loop unroll(disable)
        for (int b_sub = 0; b_sub < 2; ++b_sub) {
            i32x8_t iacc00 = {0,0,0,0,0,0,0,0}, iacc10 = {0,0,0,0,0,0,0,0};
            i32x8_t iacc01 = {0,0,0,0,0,0,0,0}, iacc11 = {0,0,0,0,0,0,0,0};
#pragma unroll
            for (int sub = 0; sub < 2; ++sub) {
                const int c = (b_sub << 1) | sub;
                const int sw_k = (c ^ r_mask) << 4;
                const i8x16_t a0 = load_i8_16_u4(&sA[buf][ar + 0][sw_k]);
                const i8x16_t a1 = load_i8_16_u4(&sA[buf][ar + 16][sw_k]);
                const i8x16_t b0 = load_i8_16_u4(&sB[buf][br + 0][sw_k]);
                const i8x16_t b1 = load_i8_16_u4(&sB[buf][br + 16][sw_k]);
                iacc00 = __builtin_amdgcn_wmma_i32_16x16x16_iu8_w32(true, a0, true, b0, iacc00, false);
                iacc10 = __builtin_amdgcn_wmma_i32_16x16x16_iu8_w32(true, a1, true, b0, iacc10, false);
                iacc01 = __builtin_amdgcn_wmma_i32_16x16x16_iu8_w32(true, a0, true, b1, iacc01, false);
                iacc11 = __builtin_amdgcn_wmma_i32_16x16x16_iu8_w32(true, a1, true, b1, iacc11, false);
            }
            const float sb0 = sB_sc[buf][br + 0][b_sub];
            const float sb1 = sB_sc[buf][br + 16][b_sub];
#pragma unroll
            for (int e = 0; e < 8; ++e) {
                const int mr = 32 * wm + wmma_d_row(e, hi);
                const float sa0 = sA_sc[buf][mr][b_sub];
                const float sa1 = sA_sc[buf][mr + 16][b_sub];
                acc[0][0][e] = fmaf(static_cast<float>(iacc00[e]), sa0 * sb0, acc[0][0][e]);
                acc[1][0][e] = fmaf(static_cast<float>(iacc10[e]), sa1 * sb0, acc[1][0][e]);
                acc[0][1][e] = fmaf(static_cast<float>(iacc01[e]), sa0 * sb1, acc[0][1][e]);
                acc[1][1][e] = fmaf(static_cast<float>(iacc11[e]), sa1 * sb1, acc[1][1][e]);
            }
        }

        if (more) {
            store_tile(nbuf);
            lds_barrier();
        }
        buf = nbuf;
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
                if (m < M) Y[static_cast<int64_t>(m) * N + n] = acc[i][j][e];
            }
        }
    }
#endif
}

// 2B-2: Exact W{2,3,5,6,8}A8 Row-Quad INT8 WMMA unpacking (FMT in {0, 1, 3, 4, 5, 6})
template <int FMT>
static __device__ __forceinline__ void dequant_rq_regs_to_i8_pair(
    const RqTileRegs<FMT>& reg,
    uint32_t s_sh,
    uint4& out0,
    uint4& out1,
    float& out_sc)
{
    const float s = unpack_ue5m3_f32(reg.s_word >> s_sh);
    if constexpr (FMT == 0 || FMT == 6) {
        out_sc = 0.5f * s;
        int8_t q0[16], q1[16];
        uint32_t w0 = reg.a[0], w1 = reg.a[1];
#pragma unroll
        for (int i = 0; i < 16; ++i) {
            q0[i] = static_cast<int8_t>((static_cast<int>(w0 & 3u) << 1) - 3);
            q1[i] = static_cast<int8_t>((static_cast<int>(w1 & 3u) << 1) - 3);
            w0 >>= 2; w1 >>= 2;
        }
        out0 = *reinterpret_cast<const uint4*>(q0);
        out1 = *reinterpret_cast<const uint4*>(q1);
    } else if constexpr (FMT == 1) {
        out_sc = 0.5f * s;
        int8_t q0[16], q1[16];
        uint32_t w0 = reg.a[0], w1 = reg.a[1];
        uint32_t m0 = reg.b[0], m1 = reg.b[0] >> 16;
#pragma unroll
        for (int i = 0; i < 16; ++i) {
            const int v0 = static_cast<int>(((w0 & 3u) << 1) | (m0 & 1u));
            const int v1 = static_cast<int>(((w1 & 3u) << 1) | (m1 & 1u));
            q0[i] = static_cast<int8_t>((v0 << 1) - 7);
            q1[i] = static_cast<int8_t>((v1 << 1) - 7);
            w0 >>= 2; w1 >>= 2; m0 >>= 1; m1 >>= 1;
        }
        out0 = *reinterpret_cast<const uint4*>(q0);
        out1 = *reinterpret_cast<const uint4*>(q1);
    } else if constexpr (FMT == 3) {
        out_sc = 0.5f * s;
        int8_t q0[16], q1[16];
        uint32_t mb = reg.b[0];
#pragma unroll
        for (int c = 0; c < 2; ++c) {
            uint32_t w = reg.a[c];
            uint32_t m = mb >> (c * 8);
#pragma unroll
            for (int j = 0; j < 8; ++j) {
                const int v = static_cast<int>(((w & 15u) << 1) | (m & 1u));
                q0[c * 8 + j] = static_cast<int8_t>((v << 1) - 31);
                w >>= 4; m >>= 1;
            }
        }
#pragma unroll
        for (int c = 0; c < 2; ++c) {
            uint32_t w = reg.a[c + 2];
            uint32_t m = mb >> ((c + 2) * 8);
#pragma unroll
            for (int j = 0; j < 8; ++j) {
                const int v = static_cast<int>(((w & 15u) << 1) | (m & 1u));
                q1[c * 8 + j] = static_cast<int8_t>((v << 1) - 31);
                w >>= 4; m >>= 1;
            }
        }
        out0 = *reinterpret_cast<const uint4*>(q0);
        out1 = *reinterpret_cast<const uint4*>(q1);
    } else if constexpr (FMT == 4) {
        out_sc = 0.5f * s;
        int8_t q0[16], q1[16];
        uint32_t mb0 = reg.b[0], mb1 = reg.b[1];
#pragma unroll
        for (int c = 0; c < 2; ++c) {
            uint32_t w = reg.a[c];
            uint32_t m = mb0 >> (c * 16);
#pragma unroll
            for (int j = 0; j < 8; ++j) {
                const int v = static_cast<int>(((w & 15u) << 2) | (m & 3u));
                q0[c * 8 + j] = static_cast<int8_t>((v << 1) - 63);
                w >>= 4; m >>= 2;
            }
        }
#pragma unroll
        for (int c = 0; c < 2; ++c) {
            uint32_t w = reg.a[c + 2];
            uint32_t m = mb1 >> (c * 16);
#pragma unroll
            for (int j = 0; j < 8; ++j) {
                const int v = static_cast<int>(((w & 15u) << 2) | (m & 3u));
                q1[c * 8 + j] = static_cast<int8_t>((v << 1) - 63);
                w >>= 4; m >>= 2;
            }
        }
        out0 = *reinterpret_cast<const uint4*>(q0);
        out1 = *reinterpret_cast<const uint4*>(q1);
    } else if constexpr (FMT == 5) {
        out_sc = s;
        out0 = make_uint4(reg.a[0], reg.a[1], reg.a[2], reg.a[3]);
        out1 = make_uint4(reg.a[4], reg.a[5], reg.a[6], reg.a[7]);
    }
}

template <int FMT>
static __device__ __forceinline__ void gemm_rq_preq_64x128_bk64_i8_impl(
    const uint4* __restrict__ pa,
    const uint4* __restrict__ pb,
    const uint32_t* __restrict__ scales_a,
    const uint32_t* __restrict__ scales_b,
    const uint32_t* __restrict__ x_qs,
    const float* __restrict__ x_scales,
    float* __restrict__ Y,
    int M, int N, int K)
{
#if DUBU_WMMA_GFX11
    constexpr int BM = 64, BN = 128, BK = 64, GM = 8;
    __shared__ int8_t sA[2][BM][BK] __attribute__((aligned(16)));
    __shared__ int8_t sB[2][BN][BK] __attribute__((aligned(16)));
    __shared__ float sA_sc[2][BM][2];
    __shared__ float sB_sc[2][BN][2];

    const int tid = static_cast<int>(threadIdx.x);
    const int lane = tid & 31;
    const int wave = tid >> 5;
    const int l16 = lane & 15;
    const int hi = lane >> 4;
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
    const int x_qs_stride = K >> 2;
    const int sr = tid >> 2;
    const int sq4 = tid & 3;
    const int bh_a = sq4 >> 1;
    const int half_a = sq4 & 1;
    const int sw_a = (sq4 ^ (sr & 3)) << 4;

    const int r_in_q = tid & 3;
    const int bh_b = (tid >> 2) & 1;
    const int rq_loc = tid >> 3;
    const int wr = rq_loc * 4 + r_in_q;
    const int grow = n0 + wr;
    const bool r_valid = (grow < N);
    const int rq = (n0 >> 2) + rq_loc;
    const int sw_b0 = ((bh_b * 2 + 0) ^ (wr & 3)) << 4;
    const int sw_b1 = ((bh_b * 2 + 1) ^ (wr & 3)) << 4;

    const bool a_valid = (m0 + sr) < M;
    uint4 qa;
    float da = 0.0f;
    RqTileRegs<FMT> rb;

    auto load_tile = [&](int k0) {
        if (a_valid) {
            const int a_row = m0 + sr;
            qa = *reinterpret_cast<const uint4*>(x_qs + static_cast<int64_t>(a_row) * x_qs_stride + (k0 >> 2) + sq4 * 4);
            if (half_a == 0) da = x_scales[static_cast<int64_t>(a_row) * bpr + (k0 >> 5) + bh_a];
        }
        if (r_valid) {
            const int blk = (k0 >> 5) + bh_b;
            load_rq_blk32_coalesced<FMT>(pa, pb, scales_a, scales_b, rq, r_in_q, bpr, blk, rb);
        }
    };

    auto store_tile = [&](int buf) {
        const uint4 z4 = make_uint4(0u, 0u, 0u, 0u);
        if (a_valid) { *reinterpret_cast<uint4*>(&sA[buf][sr][sw_a]) = qa; } else { *reinterpret_cast<uint4*>(&sA[buf][sr][sw_a]) = z4; }
        if (half_a == 0) sA_sc[buf][sr][bh_a] = a_valid ? da : 0.0f;
        if (r_valid) {
            uint4 q0, q1;
            float sc;
            dequant_rq_regs_to_i8_pair<FMT>(rb, static_cast<uint32_t>(r_in_q * 8), q0, q1, sc);
            *reinterpret_cast<uint4*>(&sB[buf][wr][sw_b0]) = q0;
            *reinterpret_cast<uint4*>(&sB[buf][wr][sw_b1]) = q1;
            sB_sc[buf][wr][bh_b] = sc;
        } else {
            *reinterpret_cast<uint4*>(&sB[buf][wr][sw_b0]) = z4;
            *reinterpret_cast<uint4*>(&sB[buf][wr][sw_b1]) = z4;
            sB_sc[buf][wr][bh_b] = 0.0f;
        }
    };

    f32x8_t acc[2][2];
#pragma unroll
    for (int i = 0; i < 2; ++i)
#pragma unroll
        for (int j = 0; j < 2; ++j)
            acc[i][j] = f32x8_t{0, 0, 0, 0, 0, 0, 0, 0};

    load_tile(0);
    store_tile(0);
    lds_barrier();

    const int ar = 32 * wm + l16;
    const int br = 32 * wn + l16;
    const int r_mask = l16 & 3;
    int buf = 0;

    for (int k0 = 0; k0 < K; k0 += BK) {
        const bool more = (k0 + BK) < K;
        const int nbuf = buf ^ 1;
        if (more) load_tile(k0 + BK);

#pragma clang loop unroll(disable)
        for (int b_sub = 0; b_sub < 2; ++b_sub) {
            i32x8_t iacc00 = {0,0,0,0,0,0,0,0}, iacc10 = {0,0,0,0,0,0,0,0};
            i32x8_t iacc01 = {0,0,0,0,0,0,0,0}, iacc11 = {0,0,0,0,0,0,0,0};
#pragma unroll
            for (int sub = 0; sub < 2; ++sub) {
                const int c = (b_sub << 1) | sub;
                const int sw_k = (c ^ r_mask) << 4;
                const i8x16_t a0 = load_i8_16_u4(&sA[buf][ar + 0][sw_k]);
                const i8x16_t a1 = load_i8_16_u4(&sA[buf][ar + 16][sw_k]);
                const i8x16_t b0 = load_i8_16_u4(&sB[buf][br + 0][sw_k]);
                const i8x16_t b1 = load_i8_16_u4(&sB[buf][br + 16][sw_k]);
                iacc00 = __builtin_amdgcn_wmma_i32_16x16x16_iu8_w32(true, a0, true, b0, iacc00, false);
                iacc10 = __builtin_amdgcn_wmma_i32_16x16x16_iu8_w32(true, a1, true, b0, iacc10, false);
                iacc01 = __builtin_amdgcn_wmma_i32_16x16x16_iu8_w32(true, a0, true, b1, iacc01, false);
                iacc11 = __builtin_amdgcn_wmma_i32_16x16x16_iu8_w32(true, a1, true, b1, iacc11, false);
            }
            const float sb0 = sB_sc[buf][br + 0][b_sub];
            const float sb1 = sB_sc[buf][br + 16][b_sub];
#pragma unroll
            for (int e = 0; e < 8; ++e) {
                const int mr = 32 * wm + wmma_d_row(e, hi);
                const float sa0 = sA_sc[buf][mr][b_sub];
                const float sa1 = sA_sc[buf][mr + 16][b_sub];
                acc[0][0][e] = fmaf(static_cast<float>(iacc00[e]), sa0 * sb0, acc[0][0][e]);
                acc[1][0][e] = fmaf(static_cast<float>(iacc10[e]), sa1 * sb0, acc[1][0][e]);
                acc[0][1][e] = fmaf(static_cast<float>(iacc01[e]), sa0 * sb1, acc[0][1][e]);
                acc[1][1][e] = fmaf(static_cast<float>(iacc11[e]), sa1 * sb1, acc[1][1][e]);
            }
        }

        if (more) {
            store_tile(nbuf);
            lds_barrier();
        }
        buf = nbuf;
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
                if (m < M) Y[static_cast<int64_t>(m) * N + n] = acc[i][j][e];
            }
        }
    }
#endif
}

#define DEFINE_RQ_PREQ_64X128_I8_KERNEL(FMT_ID) \
extern "C" __global__ void __launch_bounds__(256, 2) \
gemm_rq_fmt##FMT_ID##_preq_64x128_bk64_i8( \
    const uint4* __restrict__ pa, \
    const uint4* __restrict__ pb, \
    const uint32_t* __restrict__ scales_a, \
    const uint32_t* __restrict__ scales_b, \
    const uint32_t* __restrict__ x_qs, \
    const float* __restrict__ x_scales, \
    float* __restrict__ Y, \
    int M, int N, int K) { \
    gemm_rq_preq_64x128_bk64_i8_impl<FMT_ID>(pa, pb, scales_a, scales_b, x_qs, x_scales, Y, M, N, K); \
}

DEFINE_RQ_PREQ_64X128_I8_KERNEL(0)
DEFINE_RQ_PREQ_64X128_I8_KERNEL(1)
DEFINE_RQ_PREQ_64X128_I8_KERNEL(3)
DEFINE_RQ_PREQ_64X128_I8_KERNEL(4)
DEFINE_RQ_PREQ_64X128_I8_KERNEL(5)
DEFINE_RQ_PREQ_64X128_I8_KERNEL(6)

// =========================================================================
// Wave 2B-128: Pre-quantized Double-Buffered 128x128x64 INT8 WMMA (UProg24 & RQ)
// Exact zero-spill pattern matching gemm_q8_0_soa_preq_128x128_bk64_i8 (VGPR=217, priv=0).
// =========================================================================

extern "C" __global__ void __launch_bounds__(256, 1)
gemm_uprog24_preq_128x128_bk64_i8(
    const uint32_t* __restrict__ plane_hi,
    const uint32_t* __restrict__ plane_lo,
    const uint32_t* __restrict__ scales,
    const uint32_t* __restrict__ x_qs,
    const float* __restrict__ x_scales,
    float* __restrict__ Y,
    int M, int N, int K)
{
#if DUBU_WMMA_GFX11
    constexpr int BM = 128, BN = 128, BK = 64, GM = 8;
    __shared__ int8_t sA[2][BM][BK] __attribute__((aligned(16)));
    __shared__ int8_t sB[2][BN][BK] __attribute__((aligned(16)));
    __shared__ float sA_sc[2][BM][2];
    __shared__ float sB_sc[2][BN][2];

    const int tid = static_cast<int>(threadIdx.x);
    const int lane = tid & 31;
    const int wave = tid >> 5;
    const int l16 = lane & 15;
    const int hi = lane >> 4;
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

    const int bpr = K >> 5;
    const int x_qs_stride = K >> 2;
    const int sr = tid >> 2;
    const int sq4 = tid & 3;
    const int bh_a = sq4 >> 1;
    const int half_a = sq4 & 1;
    const int sw_a = (sq4 ^ (sr & 3)) << 4;

    const int wr = tid >> 1;
    const int bh_b = tid & 1;
    const int grow = n0 + wr;
    const bool r_valid = (grow < N);
    const int rq = grow >> 2;
    const uint32_t s_sh = static_cast<uint32_t>((grow & 3) * 8);
    const int sw_b0 = ((bh_b * 2 + 0) ^ (wr & 3)) << 4;
    const int sw_b1 = ((bh_b * 2 + 1) ^ (wr & 3)) << 4;

    const bool a0_valid = (m0 + sr) < M;
    const bool a1_valid = (m0 + sr + 64) < M;
    uint4 qa0, qa1;
    float da0 = 0.0f, da1 = 0.0f;
    uint32_t ph0 = 0, ph1 = 0, pl0 = 0, pl1 = 0;
    uint32_t sc_b_raw = 0;

    auto load_tile = [&](int k0) {
        const int blk_a = (k0 >> 5) + bh_a;
        const int kq_a = (k0 >> 2) + sq4 * 4;
        if (a0_valid) {
            const int a_row0 = m0 + sr;
            qa0 = *reinterpret_cast<const uint4*>(x_qs + static_cast<int64_t>(a_row0) * x_qs_stride + kq_a);
            if (half_a == 0) da0 = x_scales[static_cast<int64_t>(a_row0) * bpr + blk_a];
        }
        if (a1_valid) {
            const int a_row1 = m0 + sr + 64;
            qa1 = *reinterpret_cast<const uint4*>(x_qs + static_cast<int64_t>(a_row1) * x_qs_stride + kq_a);
            if (half_a == 0) da1 = x_scales[static_cast<int64_t>(a_row1) * bpr + blk_a];
        }
        if (r_valid) {
            const int blk = (k0 >> 5) + bh_b;
            sc_b_raw = scales[static_cast<size_t>(rq * bpr + blk)];
            const size_t off = static_cast<size_t>(grow * bpr + blk) * 2u;
            ph0 = plane_hi[off]; ph1 = plane_hi[off + 1u];
            pl0 = plane_lo[off]; pl1 = plane_lo[off + 1u];
        }
    };

    auto store_tile = [&](int buf) {
        const uint4 z4 = make_uint4(0u, 0u, 0u, 0u);
        if (a0_valid) { *reinterpret_cast<uint4*>(&sA[buf][sr][sw_a]) = qa0; } else { *reinterpret_cast<uint4*>(&sA[buf][sr][sw_a]) = z4; }
        if (a1_valid) { *reinterpret_cast<uint4*>(&sA[buf][sr + 64][sw_a]) = qa1; } else { *reinterpret_cast<uint4*>(&sA[buf][sr + 64][sw_a]) = z4; }
        if (half_a == 0) {
            sA_sc[buf][sr][bh_a] = a0_valid ? da0 : 0.0f;
            sA_sc[buf][sr + 64][bh_a] = a1_valid ? da1 : 0.0f;
        }
        if (r_valid) {
            *reinterpret_cast<uint4*>(&sB[buf][wr][sw_b0]) = unpack_uprog24_half_i8(ph0, pl0);
            *reinterpret_cast<uint4*>(&sB[buf][wr][sw_b1]) = unpack_uprog24_half_i8(ph1, pl1);
            sB_sc[buf][wr][bh_b] = 0.5f * unpack_ue5m3_f32(sc_b_raw >> s_sh);
        } else {
            *reinterpret_cast<uint4*>(&sB[buf][wr][sw_b0]) = z4;
            *reinterpret_cast<uint4*>(&sB[buf][wr][sw_b1]) = z4;
            sB_sc[buf][wr][bh_b] = 0.0f;
        }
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
    const int r_mask = l16 & 3;
    int buf = 0;

    for (int k0 = 0; k0 < K; k0 += BK) {
        const bool more = (k0 + BK) < K;
        const int nbuf = buf ^ 1;
        if (more) load_tile(k0 + BK);

#pragma clang loop unroll(disable)
        for (int b_sub = 0; b_sub < 2; ++b_sub) {
            const float sb0 = sB_sc[buf][br + 0][b_sub];
            const float sb1 = sB_sc[buf][br + 16][b_sub];
            {
                i32x8_t iacc00 = {0,0,0,0,0,0,0,0}, iacc10 = {0,0,0,0,0,0,0,0};
                i32x8_t iacc01 = {0,0,0,0,0,0,0,0}, iacc11 = {0,0,0,0,0,0,0,0};
#pragma unroll
                for (int sub = 0; sub < 2; ++sub) {
                    const int c = (b_sub << 1) | sub;
                    const int sw_k = (c ^ r_mask) << 4;
                    const i8x16_t a0 = load_i8_16_u4(&sA[buf][ar + 0][sw_k]);
                    const i8x16_t a1 = load_i8_16_u4(&sA[buf][ar + 16][sw_k]);
                    const i8x16_t b0 = load_i8_16_u4(&sB[buf][br + 0][sw_k]);
                    const i8x16_t b1 = load_i8_16_u4(&sB[buf][br + 16][sw_k]);
                    iacc00 = __builtin_amdgcn_wmma_i32_16x16x16_iu8_w32(true, a0, true, b0, iacc00, false);
                    iacc10 = __builtin_amdgcn_wmma_i32_16x16x16_iu8_w32(true, a1, true, b0, iacc10, false);
                    iacc01 = __builtin_amdgcn_wmma_i32_16x16x16_iu8_w32(true, a0, true, b1, iacc01, false);
                    iacc11 = __builtin_amdgcn_wmma_i32_16x16x16_iu8_w32(true, a1, true, b1, iacc11, false);
                }
#pragma unroll
                for (int e = 0; e < 8; ++e) {
                    const int mr = 64 * wm + wmma_d_row(e, hi);
                    const float sa0 = sA_sc[buf][mr][b_sub];
                    const float sa1 = sA_sc[buf][mr + 16][b_sub];
                    acc[0][0][e] = fmaf(static_cast<float>(iacc00[e]), sa0 * sb0, acc[0][0][e]);
                    acc[1][0][e] = fmaf(static_cast<float>(iacc10[e]), sa1 * sb0, acc[1][0][e]);
                    acc[0][1][e] = fmaf(static_cast<float>(iacc01[e]), sa0 * sb1, acc[0][1][e]);
                    acc[1][1][e] = fmaf(static_cast<float>(iacc11[e]), sa1 * sb1, acc[1][1][e]);
                }
            }
            {
                i32x8_t iacc00 = {0,0,0,0,0,0,0,0}, iacc10 = {0,0,0,0,0,0,0,0};
                i32x8_t iacc01 = {0,0,0,0,0,0,0,0}, iacc11 = {0,0,0,0,0,0,0,0};
#pragma unroll
                for (int sub = 0; sub < 2; ++sub) {
                    const int c = (b_sub << 1) | sub;
                    const int sw_k = (c ^ r_mask) << 4;
                    const i8x16_t a0 = load_i8_16_u4(&sA[buf][ar + 32][sw_k]);
                    const i8x16_t a1 = load_i8_16_u4(&sA[buf][ar + 48][sw_k]);
                    const i8x16_t b0 = load_i8_16_u4(&sB[buf][br + 0][sw_k]);
                    const i8x16_t b1 = load_i8_16_u4(&sB[buf][br + 16][sw_k]);
                    iacc00 = __builtin_amdgcn_wmma_i32_16x16x16_iu8_w32(true, a0, true, b0, iacc00, false);
                    iacc10 = __builtin_amdgcn_wmma_i32_16x16x16_iu8_w32(true, a1, true, b0, iacc10, false);
                    iacc01 = __builtin_amdgcn_wmma_i32_16x16x16_iu8_w32(true, a0, true, b1, iacc01, false);
                    iacc11 = __builtin_amdgcn_wmma_i32_16x16x16_iu8_w32(true, a1, true, b1, iacc11, false);
                }
#pragma unroll
                for (int e = 0; e < 8; ++e) {
                    const int mr = 64 * wm + 32 + wmma_d_row(e, hi);
                    const float sa0 = sA_sc[buf][mr][b_sub];
                    const float sa1 = sA_sc[buf][mr + 16][b_sub];
                    acc[2][0][e] = fmaf(static_cast<float>(iacc00[e]), sa0 * sb0, acc[2][0][e]);
                    acc[3][0][e] = fmaf(static_cast<float>(iacc10[e]), sa1 * sb0, acc[3][0][e]);
                    acc[2][1][e] = fmaf(static_cast<float>(iacc01[e]), sa0 * sb1, acc[2][1][e]);
                    acc[3][1][e] = fmaf(static_cast<float>(iacc11[e]), sa1 * sb1, acc[3][1][e]);
                }
            }
        }

        if (more) {
            store_tile(nbuf);
            lds_barrier();
        }
        buf = nbuf;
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
                if (m < M) Y[static_cast<int64_t>(m) * N + n] = acc[i][j][e];
            }
        }
    }
#endif
}

template <int FMT>
static __device__ __forceinline__ void gemm_rq_preq_128x128_bk64_i8_impl(
    const uint4* __restrict__ pa,
    const uint4* __restrict__ pb,
    const uint32_t* __restrict__ scales_a,
    const uint32_t* __restrict__ scales_b,
    const uint32_t* __restrict__ x_qs,
    const float* __restrict__ x_scales,
    float* __restrict__ Y,
    int M, int N, int K)
{
#if DUBU_WMMA_GFX11
    constexpr int BM = 128, BN = 128, BK = 64, GM = 8;
    __shared__ int8_t sA[2][BM][BK] __attribute__((aligned(16)));
    __shared__ int8_t sB[2][BN][BK] __attribute__((aligned(16)));
    __shared__ float sA_sc[2][BM][2];
    __shared__ float sB_sc[2][BN][2];

    const int tid = static_cast<int>(threadIdx.x);
    const int lane = tid & 31;
    const int wave = tid >> 5;
    const int l16 = lane & 15;
    const int hi = lane >> 4;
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
    const int x_qs_stride = K >> 2;
    const int sr = tid >> 2;
    const int sq4 = tid & 3;
    const int bh_a = sq4 >> 1;
    const int half_a = sq4 & 1;
    const int sw_a = (sq4 ^ (sr & 3)) << 4;

    const int r_in_q = tid & 3;
    const int bh_b = (tid >> 2) & 1;
    const int rq_loc = tid >> 3;
    const int wr = rq_loc * 4 + r_in_q;
    const int grow = n0 + wr;
    const bool r_valid = (grow < N);
    const int rq = (n0 >> 2) + rq_loc;
    const int sw_b0 = ((bh_b * 2 + 0) ^ (wr & 3)) << 4;
    const int sw_b1 = ((bh_b * 2 + 1) ^ (wr & 3)) << 4;

    const bool a0_valid = (m0 + sr) < M;
    const bool a1_valid = (m0 + sr + 64) < M;
    uint4 qa0, qa1;
    float da0 = 0.0f, da1 = 0.0f;
    RqTileRegs<FMT> rb;

    auto load_tile = [&](int k0) {
        const int blk_a = (k0 >> 5) + bh_a;
        const int kq_a = (k0 >> 2) + sq4 * 4;
        if (a0_valid) {
            const int a_row0 = m0 + sr;
            qa0 = *reinterpret_cast<const uint4*>(x_qs + static_cast<int64_t>(a_row0) * x_qs_stride + kq_a);
            if (half_a == 0) da0 = x_scales[static_cast<int64_t>(a_row0) * bpr + blk_a];
        }
        if (a1_valid) {
            const int a_row1 = m0 + sr + 64;
            qa1 = *reinterpret_cast<const uint4*>(x_qs + static_cast<int64_t>(a_row1) * x_qs_stride + kq_a);
            if (half_a == 0) da1 = x_scales[static_cast<int64_t>(a_row1) * bpr + blk_a];
        }
        if (r_valid) {
            const int blk = (k0 >> 5) + bh_b;
            load_rq_blk32_coalesced<FMT>(pa, pb, scales_a, scales_b, rq, r_in_q, bpr, blk, rb);
        }
    };

    auto store_tile = [&](int buf) {
        const uint4 z4 = make_uint4(0u, 0u, 0u, 0u);
        if (a0_valid) { *reinterpret_cast<uint4*>(&sA[buf][sr][sw_a]) = qa0; } else { *reinterpret_cast<uint4*>(&sA[buf][sr][sw_a]) = z4; }
        if (a1_valid) { *reinterpret_cast<uint4*>(&sA[buf][sr + 64][sw_a]) = qa1; } else { *reinterpret_cast<uint4*>(&sA[buf][sr + 64][sw_a]) = z4; }
        if (half_a == 0) {
            sA_sc[buf][sr][bh_a] = a0_valid ? da0 : 0.0f;
            sA_sc[buf][sr + 64][bh_a] = a1_valid ? da1 : 0.0f;
        }
        if (r_valid) {
            uint4 q0, q1;
            float sc;
            dequant_rq_regs_to_i8_pair<FMT>(rb, static_cast<uint32_t>(r_in_q * 8), q0, q1, sc);
            *reinterpret_cast<uint4*>(&sB[buf][wr][sw_b0]) = q0;
            *reinterpret_cast<uint4*>(&sB[buf][wr][sw_b1]) = q1;
            sB_sc[buf][wr][bh_b] = sc;
        } else {
            *reinterpret_cast<uint4*>(&sB[buf][wr][sw_b0]) = z4;
            *reinterpret_cast<uint4*>(&sB[buf][wr][sw_b1]) = z4;
            sB_sc[buf][wr][bh_b] = 0.0f;
        }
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
    const int r_mask = l16 & 3;
    int buf = 0;

    for (int k0 = 0; k0 < K; k0 += BK) {
        const bool more = (k0 + BK) < K;
        const int nbuf = buf ^ 1;
        if (more) load_tile(k0 + BK);

#pragma clang loop unroll(disable)
        for (int b_sub = 0; b_sub < 2; ++b_sub) {
            const float sb0 = sB_sc[buf][br + 0][b_sub];
            const float sb1 = sB_sc[buf][br + 16][b_sub];
            {
                i32x8_t iacc00 = {0,0,0,0,0,0,0,0}, iacc10 = {0,0,0,0,0,0,0,0};
                i32x8_t iacc01 = {0,0,0,0,0,0,0,0}, iacc11 = {0,0,0,0,0,0,0,0};
#pragma unroll
                for (int sub = 0; sub < 2; ++sub) {
                    const int c = (b_sub << 1) | sub;
                    const int sw_k = (c ^ r_mask) << 4;
                    const i8x16_t a0 = load_i8_16_u4(&sA[buf][ar + 0][sw_k]);
                    const i8x16_t a1 = load_i8_16_u4(&sA[buf][ar + 16][sw_k]);
                    const i8x16_t b0 = load_i8_16_u4(&sB[buf][br + 0][sw_k]);
                    const i8x16_t b1 = load_i8_16_u4(&sB[buf][br + 16][sw_k]);
                    iacc00 = __builtin_amdgcn_wmma_i32_16x16x16_iu8_w32(true, a0, true, b0, iacc00, false);
                    iacc10 = __builtin_amdgcn_wmma_i32_16x16x16_iu8_w32(true, a1, true, b0, iacc10, false);
                    iacc01 = __builtin_amdgcn_wmma_i32_16x16x16_iu8_w32(true, a0, true, b1, iacc01, false);
                    iacc11 = __builtin_amdgcn_wmma_i32_16x16x16_iu8_w32(true, a1, true, b1, iacc11, false);
                }
#pragma unroll
                for (int e = 0; e < 8; ++e) {
                    const int mr = 64 * wm + wmma_d_row(e, hi);
                    const float sa0 = sA_sc[buf][mr][b_sub];
                    const float sa1 = sA_sc[buf][mr + 16][b_sub];
                    acc[0][0][e] = fmaf(static_cast<float>(iacc00[e]), sa0 * sb0, acc[0][0][e]);
                    acc[1][0][e] = fmaf(static_cast<float>(iacc10[e]), sa1 * sb0, acc[1][0][e]);
                    acc[0][1][e] = fmaf(static_cast<float>(iacc01[e]), sa0 * sb1, acc[0][1][e]);
                    acc[1][1][e] = fmaf(static_cast<float>(iacc11[e]), sa1 * sb1, acc[1][1][e]);
                }
            }
            {
                i32x8_t iacc00 = {0,0,0,0,0,0,0,0}, iacc10 = {0,0,0,0,0,0,0,0};
                i32x8_t iacc01 = {0,0,0,0,0,0,0,0}, iacc11 = {0,0,0,0,0,0,0,0};
#pragma unroll
                for (int sub = 0; sub < 2; ++sub) {
                    const int c = (b_sub << 1) | sub;
                    const int sw_k = (c ^ r_mask) << 4;
                    const i8x16_t a0 = load_i8_16_u4(&sA[buf][ar + 32][sw_k]);
                    const i8x16_t a1 = load_i8_16_u4(&sA[buf][ar + 48][sw_k]);
                    const i8x16_t b0 = load_i8_16_u4(&sB[buf][br + 0][sw_k]);
                    const i8x16_t b1 = load_i8_16_u4(&sB[buf][br + 16][sw_k]);
                    iacc00 = __builtin_amdgcn_wmma_i32_16x16x16_iu8_w32(true, a0, true, b0, iacc00, false);
                    iacc10 = __builtin_amdgcn_wmma_i32_16x16x16_iu8_w32(true, a1, true, b0, iacc10, false);
                    iacc01 = __builtin_amdgcn_wmma_i32_16x16x16_iu8_w32(true, a0, true, b1, iacc01, false);
                    iacc11 = __builtin_amdgcn_wmma_i32_16x16x16_iu8_w32(true, a1, true, b1, iacc11, false);
                }
#pragma unroll
                for (int e = 0; e < 8; ++e) {
                    const int mr = 64 * wm + 32 + wmma_d_row(e, hi);
                    const float sa0 = sA_sc[buf][mr][b_sub];
                    const float sa1 = sA_sc[buf][mr + 16][b_sub];
                    acc[2][0][e] = fmaf(static_cast<float>(iacc00[e]), sa0 * sb0, acc[2][0][e]);
                    acc[3][0][e] = fmaf(static_cast<float>(iacc10[e]), sa1 * sb0, acc[3][0][e]);
                    acc[2][1][e] = fmaf(static_cast<float>(iacc01[e]), sa0 * sb1, acc[2][1][e]);
                    acc[3][1][e] = fmaf(static_cast<float>(iacc11[e]), sa1 * sb1, acc[3][1][e]);
                }
            }
        }

        if (more) {
            store_tile(nbuf);
            lds_barrier();
        }
        buf = nbuf;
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
                if (m < M) Y[static_cast<int64_t>(m) * N + n] = acc[i][j][e];
            }
        }
    }
#endif
}

#define DEFINE_RQ_PREQ_128X128_I8_KERNEL(FMT_ID) \
extern "C" __global__ void __launch_bounds__(256, 1) \
gemm_rq_fmt##FMT_ID##_preq_128x128_bk64_i8( \
    const uint4* __restrict__ pa, \
    const uint4* __restrict__ pb, \
    const uint32_t* __restrict__ scales_a, \
    const uint32_t* __restrict__ scales_b, \
    const uint32_t* __restrict__ x_qs, \
    const float* __restrict__ x_scales, \
    float* __restrict__ Y, \
    int M, int N, int K) { \
    gemm_rq_preq_128x128_bk64_i8_impl<FMT_ID>(pa, pb, scales_a, scales_b, x_qs, x_scales, Y, M, N, K); \
}

DEFINE_RQ_PREQ_128X128_I8_KERNEL(0)
DEFINE_RQ_PREQ_128X128_I8_KERNEL(1)
DEFINE_RQ_PREQ_128X128_I8_KERNEL(3)
DEFINE_RQ_PREQ_128X128_I8_KERNEL(4)
DEFINE_RQ_PREQ_128X128_I8_KERNEL(5)
DEFINE_RQ_PREQ_128X128_I8_KERNEL(6)

// =========================================================================
// Wave 2C: Grouped Tile-16 Double-Buffered INT8 WMMA MoE (gfx11*, 0 Split-K2)
// =========================================================================

__device__ __forceinline__ void wave32_fwht32_q8_1_nosum(
    const float* sh_fwht,
    int lane,
    size_t out_blk,
    uint32_t* act_q8_qs,
    float* act_q8_scales)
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
    if ((lane & 3) == 0) {
        act_q8_qs[out_blk * 8u + static_cast<size_t>(lane >> 2)] = pair | (pair_hi << 16);
    }
    if (lane == 0) {
        act_q8_scales[out_blk] = d;
    }
}

__device__ __forceinline__ void wave32_fwht32_f32_store(
    const float* sh_fwht,
    int lane,
    float* dst)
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
    dst[lane] = v * 0.1767766952966369f;
}

// 2C-1: MoE Stage-1 UProg24 M16xN64xK64 INT8 WMMA (4 Wave32s, 20.25 KiB LDS -> 3 WGs/CU)
// out_mode: 0 = f32 (with optional FWHT_32), 1 = fused FWHT_32 + Q8_1 (act_out=qs, act_sc=scales)
extern "C" __global__ void __launch_bounds__(128, 3)
moe_stage1_uprog24_wmma_tile16_k64_i8(
    const uint32_t* __restrict__ gate_hi,
    const uint32_t* __restrict__ gate_lo,
    const uint32_t* __restrict__ gate_sc,
    const uint32_t* __restrict__ up_hi,
    const uint32_t* __restrict__ up_lo,
    const uint32_t* __restrict__ up_sc,
    const uint32_t* __restrict__ x_q8_qs,
    const float* __restrict__ x_q8_scales,
    const uint32_t* __restrict__ tile_meta,
    const uint32_t* __restrict__ tile_count,
    float* __restrict__ act_out_f32,
    uint32_t* __restrict__ act_q8_qs,
    float* __restrict__ act_q8_scales,
    int d_ff, int h, int k_used,
    uint32_t gu_bp_stride, uint32_t gu_sc_stride,
    float alpha, float limit,
    int act_type, int fuse_fwht, int out_mode)
{
#if DUBU_WMMA_GFX11
    const int tile = static_cast<int>(blockIdx.y);
    if (tile >= static_cast<int>(tile_count[0])) return;

    constexpr int BM = 16, BN = 64, BK = 64;
    __shared__ int8_t sX[2][BM][BK] __attribute__((aligned(16)));
    __shared__ int8_t sG[2][BN][BK] __attribute__((aligned(16)));
    __shared__ int8_t sU[2][BN][BK] __attribute__((aligned(16)));
    __shared__ float sX_sc[2][BM][2];
    __shared__ float sG_sc[2][BN][2];
    __shared__ float sU_sc[2][BN][2];

    const int tid = static_cast<int>(threadIdx.x);
    const int lane = tid & 31;
    const int wave = tid >> 5;   // 0..3 (each owns 16 N-cols)
    const int l16 = lane & 15;
    const int hi = lane >> 4;
    const int n0 = static_cast<int>(blockIdx.x) * BN;

    const int tm = tile * 34;
    const size_t exp_id = static_cast<size_t>(tile_meta[tm]);
    const int cnt = static_cast<int>(tile_meta[tm + 1]);
    const size_t bp_exp = exp_id * static_cast<size_t>(gu_bp_stride);
    const size_t sc_exp = exp_id * static_cast<size_t>(gu_sc_stride);

    const int bpr = h >> 5;
    const int x_qs_stride = h >> 2;
    const int sr = tid >> 2;     // 0..31 (first 16 load X)
    const int sq4 = tid & 3;
    const int bh_x = sq4 >> 1;
    const int half_x = sq4 & 1;
    const int sw_x = (sq4 ^ (sr & 3)) << 4;
    const bool x_valid = (sr < 16) && (sr < cnt);
    const int tok_id = x_valid ? static_cast<int>(tile_meta[tm + 2 + sr * 2]) : 0;

    const int wr = tid >> 1;     // 0..63
    const int bh_w = tid & 1;    // 0..1
    const int grow = n0 + wr;
    const bool r_valid = (grow < d_ff);
    const int rq = grow >> 2;
    const uint32_t s_sh = static_cast<uint32_t>((grow & 3) * 8);
    const int sw_w0 = ((bh_w * 2 + 0) ^ (wr & 3)) << 4;
    const int sw_w1 = ((bh_w * 2 + 1) ^ (wr & 3)) << 4;
    const bool gated = (act_type != 4);

    uint4 qx;
    float dx = 0.0f;
    uint32_t gph0 = 0, gph1 = 0, gpl0 = 0, gpl1 = 0, gsc_raw = 0;
    uint32_t uph0 = 0, uph1 = 0, upl0 = 0, upl1 = 0, usc_raw = 0;

    auto load_tile = [&](int k0) {
        if (x_valid) {
            qx = *reinterpret_cast<const uint4*>(
                x_q8_qs + static_cast<int64_t>(tok_id) * x_qs_stride + (k0 >> 2) + sq4 * 4);
            if (half_x == 0) dx = x_q8_scales[static_cast<int64_t>(tok_id) * bpr + (k0 >> 5) + bh_x];
        }
        if (r_valid) {
            const int blk = (k0 >> 5) + bh_w;
            const size_t sc_off = sc_exp + static_cast<size_t>(rq * bpr + blk);
            const size_t bp_off = bp_exp + static_cast<size_t>(grow * bpr + blk) * 2u;
            if (gated) {
                gsc_raw = gate_sc[sc_off];
                gph0 = gate_hi[bp_off]; gph1 = gate_hi[bp_off + 1u];
                gpl0 = gate_lo[bp_off]; gpl1 = gate_lo[bp_off + 1u];
            }
            usc_raw = up_sc[sc_off];
            uph0 = up_hi[bp_off]; uph1 = up_hi[bp_off + 1u];
            upl0 = up_lo[bp_off]; upl1 = up_lo[bp_off + 1u];
        }
    };

    auto store_tile = [&](int buf) {
        const uint4 z4 = make_uint4(0u, 0u, 0u, 0u);
        if (sr < 16) {
            if (x_valid) { *reinterpret_cast<uint4*>(&sX[buf][sr][sw_x]) = qx; }
            else { *reinterpret_cast<uint4*>(&sX[buf][sr][sw_x]) = z4; }
            if (half_x == 0) sX_sc[buf][sr][bh_x] = x_valid ? dx : 0.0f;
        }
        if (r_valid) {
            if (gated) {
                *reinterpret_cast<uint4*>(&sG[buf][wr][sw_w0]) = unpack_uprog24_half_i8(gph0, gpl0);
                *reinterpret_cast<uint4*>(&sG[buf][wr][sw_w1]) = unpack_uprog24_half_i8(gph1, gpl1);
                sG_sc[buf][wr][bh_w] = 0.5f * unpack_ue5m3_f32(gsc_raw >> s_sh);
            }
            *reinterpret_cast<uint4*>(&sU[buf][wr][sw_w0]) = unpack_uprog24_half_i8(uph0, upl0);
            *reinterpret_cast<uint4*>(&sU[buf][wr][sw_w1]) = unpack_uprog24_half_i8(uph1, upl1);
            sU_sc[buf][wr][bh_w] = 0.5f * unpack_ue5m3_f32(usc_raw >> s_sh);
        } else {
            if (gated) {
                *reinterpret_cast<uint4*>(&sG[buf][wr][sw_w0]) = z4;
                *reinterpret_cast<uint4*>(&sG[buf][wr][sw_w1]) = z4;
                sG_sc[buf][wr][bh_w] = 0.0f;
            }
            *reinterpret_cast<uint4*>(&sU[buf][wr][sw_w0]) = z4;
            *reinterpret_cast<uint4*>(&sU[buf][wr][sw_w1]) = z4;
            sU_sc[buf][wr][bh_w] = 0.0f;
        }
    };

    f32x8_t acc_g = f32x8_t{0, 0, 0, 0, 0, 0, 0, 0};
    f32x8_t acc_u = f32x8_t{0, 0, 0, 0, 0, 0, 0, 0};

    load_tile(0);
    store_tile(0);
    lds_barrier();

    const int br = wave * 16 + l16;
    const int r_mask = l16 & 3;
    int buf = 0;

    for (int k0 = 0; k0 < h; k0 += BK) {
        const bool more = (k0 + BK) < h;
        const int nbuf = buf ^ 1;
        if (more) load_tile(k0 + BK);

#pragma clang loop unroll(disable)
        for (int b_sub = 0; b_sub < 2; ++b_sub) {
            i32x8_t ig = {0,0,0,0,0,0,0,0};
            i32x8_t iu = {0,0,0,0,0,0,0,0};
#pragma unroll
            for (int sub = 0; sub < 2; ++sub) {
                const int c = (b_sub << 1) | sub;
                const int sw_k = (c ^ r_mask) << 4;
                const i8x16_t xv = load_i8_16_u4(&sX[buf][l16][sw_k]);
                if (gated) {
                    const i8x16_t gv = load_i8_16_u4(&sG[buf][br][sw_k]);
                    ig = __builtin_amdgcn_wmma_i32_16x16x16_iu8_w32(true, xv, true, gv, ig, false);
                }
                const i8x16_t uv = load_i8_16_u4(&sU[buf][br][sw_k]);
                iu = __builtin_amdgcn_wmma_i32_16x16x16_iu8_w32(true, xv, true, uv, iu, false);
            }
            const float sg = gated ? sG_sc[buf][br][b_sub] : 0.0f;
            const float su = sU_sc[buf][br][b_sub];
#pragma unroll
            for (int e = 0; e < 8; ++e) {
                const float sx = sX_sc[buf][wmma_d_row(e, hi)][b_sub];
                if (gated) acc_g[e] = fmaf(static_cast<float>(ig[e]), sx * sg, acc_g[e]);
                acc_u[e] = fmaf(static_cast<float>(iu[e]), sx * su, acc_u[e]);
            }
        }

        if (more) {
            store_tile(nbuf);
            lds_barrier();
        }
        buf = nbuf;
    }

    const int col_local = wave * 16 + l16;
    const int col_global = n0 + col_local;
    if (fuse_fwht || out_mode == 1) {
        // Reuse sG (8 KiB = 2048 f32 >= 16*64 = 1024 f32) for in-LDS FWHT_32.
        lds_barrier();
        float* sh_act = reinterpret_cast<float*>(&sG[0][0][0]);
#pragma unroll
        for (int e = 0; e < 8; ++e) {
            const int lm = wmma_d_row(e, hi);
            sh_act[lm * 64 + col_local] = (lm < cnt && col_global < d_ff)
                ? moe_act_val_f32(acc_g[e], acc_u[e], alpha, limit, act_type)
                : 0.0f;
        }
        lds_barrier();
        const int n_blks_dff = d_ff >> 5;
        const int blk_x0 = n0 >> 5;
        for (int lm = wave; lm < cnt; lm += 4) {
            const size_t sl = static_cast<size_t>(tile_meta[tm + 2 + lm * 2]) * static_cast<size_t>(k_used)
                + static_cast<size_t>(tile_meta[tm + 3 + lm * 2]);
            if (out_mode == 1) {
                wave32_fwht32_q8_1_nosum(sh_act + lm * 64, lane, sl * n_blks_dff + blk_x0, act_q8_qs, act_q8_scales);
                if (blk_x0 + 1 < n_blks_dff) {
                    wave32_fwht32_q8_1_nosum(sh_act + lm * 64 + 32, lane, sl * n_blks_dff + blk_x0 + 1, act_q8_qs, act_q8_scales);
                }
            } else {
                wave32_fwht32_f32_store(sh_act + lm * 64, lane, act_out_f32 + sl * d_ff + n0);
                if (n0 + 32 < d_ff) {
                    wave32_fwht32_f32_store(sh_act + lm * 64 + 32, lane, act_out_f32 + sl * d_ff + n0 + 32);
                }
            }
        }
    } else if (col_global < d_ff) {
#pragma unroll
        for (int e = 0; e < 8; ++e) {
            const int lm = wmma_d_row(e, hi);
            if (lm < cnt) {
                const size_t sl = static_cast<size_t>(tile_meta[tm + 2 + lm * 2]) * static_cast<size_t>(k_used)
                    + static_cast<size_t>(tile_meta[tm + 3 + lm * 2]);
                act_out_f32[sl * d_ff + col_global] = moe_act_val_f32(acc_g[e], acc_u[e], alpha, limit, act_type);
            }
        }
    }
#endif
}

// 2C-2: MoE Stage-2 UProg24 M16xN64xK64 INT8 WMMA (4 Wave32s, 11.25 KiB LDS -> 4+ WGs/CU)
extern "C" __global__ void __launch_bounds__(128, 4)
moe_stage2_uprog24_wmma_tile16_k64_i8(
    const uint32_t* __restrict__ down_hi,
    const uint32_t* __restrict__ down_lo,
    const uint32_t* __restrict__ down_sc,
    const uint32_t* __restrict__ act_q8_qs,
    const float* __restrict__ act_q8_scales,
    const uint32_t* __restrict__ tile_meta,
    const uint32_t* __restrict__ tile_count,
    float* __restrict__ slot_out,
    int h, int d_ff, int k_used,
    uint32_t dn_bp_stride, uint32_t dn_sc_stride)
{
#if DUBU_WMMA_GFX11
    const int tile = static_cast<int>(blockIdx.y);
    if (tile >= static_cast<int>(tile_count[0])) return;

    constexpr int BM = 16, BN = 64, BK = 64;
    __shared__ int8_t sX[2][BM][BK] __attribute__((aligned(16)));
    __shared__ int8_t sW[2][BN][BK] __attribute__((aligned(16)));
    __shared__ float sX_sc[2][BM][2];
    __shared__ float sW_sc[2][BN][2];

    const int tid = static_cast<int>(threadIdx.x);
    const int lane = tid & 31;
    const int wave = tid >> 5;
    const int l16 = lane & 15;
    const int hi = lane >> 4;
    const int n0 = static_cast<int>(blockIdx.x) * BN;

    const int tm = tile * 34;
    const size_t exp_id = static_cast<size_t>(tile_meta[tm]);
    const int cnt = static_cast<int>(tile_meta[tm + 1]);
    const size_t bp_exp = exp_id * static_cast<size_t>(dn_bp_stride);
    const size_t sc_exp = exp_id * static_cast<size_t>(dn_sc_stride);

    const int bpr = d_ff >> 5;
    const int x_qs_stride = d_ff >> 2;
    const int sr = tid >> 2;
    const int sq4 = tid & 3;
    const int bh_x = sq4 >> 1;
    const int half_x = sq4 & 1;
    const int sw_x = (sq4 ^ (sr & 3)) << 4;
    const bool x_valid = (sr < 16) && (sr < cnt);
    const size_t slot_id = x_valid
        ? (static_cast<size_t>(tile_meta[tm + 2 + sr * 2]) * static_cast<size_t>(k_used)
            + static_cast<size_t>(tile_meta[tm + 3 + sr * 2]))
        : 0u;

    const int wr = tid >> 1;
    const int bh_w = tid & 1;
    const int grow = n0 + wr;
    const bool r_valid = (grow < h);
    const int rq = grow >> 2;
    const uint32_t s_sh = static_cast<uint32_t>((grow & 3) * 8);
    const int sw_w0 = ((bh_w * 2 + 0) ^ (wr & 3)) << 4;
    const int sw_w1 = ((bh_w * 2 + 1) ^ (wr & 3)) << 4;

    uint4 qx;
    float dx = 0.0f;
    uint32_t ph0 = 0, ph1 = 0, pl0 = 0, pl1 = 0, sc_raw = 0;

    auto load_tile = [&](int k0) {
        if (x_valid) {
            qx = *reinterpret_cast<const uint4*>(
                act_q8_qs + slot_id * x_qs_stride + (k0 >> 2) + sq4 * 4);
            if (half_x == 0) dx = act_q8_scales[slot_id * bpr + (k0 >> 5) + bh_x];
        }
        if (r_valid) {
            const int blk = (k0 >> 5) + bh_w;
            sc_raw = down_sc[sc_exp + static_cast<size_t>(rq * bpr + blk)];
            const size_t bp_off = bp_exp + static_cast<size_t>(grow * bpr + blk) * 2u;
            ph0 = down_hi[bp_off]; ph1 = down_hi[bp_off + 1u];
            pl0 = down_lo[bp_off]; pl1 = down_lo[bp_off + 1u];
        }
    };

    auto store_tile = [&](int buf) {
        const uint4 z4 = make_uint4(0u, 0u, 0u, 0u);
        if (sr < 16) {
            if (x_valid) { *reinterpret_cast<uint4*>(&sX[buf][sr][sw_x]) = qx; }
            else { *reinterpret_cast<uint4*>(&sX[buf][sr][sw_x]) = z4; }
            if (half_x == 0) sX_sc[buf][sr][bh_x] = x_valid ? dx : 0.0f;
        }
        if (r_valid) {
            *reinterpret_cast<uint4*>(&sW[buf][wr][sw_w0]) = unpack_uprog24_half_i8(ph0, pl0);
            *reinterpret_cast<uint4*>(&sW[buf][wr][sw_w1]) = unpack_uprog24_half_i8(ph1, pl1);
            sW_sc[buf][wr][bh_w] = 0.5f * unpack_ue5m3_f32(sc_raw >> s_sh);
        } else {
            *reinterpret_cast<uint4*>(&sW[buf][wr][sw_w0]) = z4;
            *reinterpret_cast<uint4*>(&sW[buf][wr][sw_w1]) = z4;
            sW_sc[buf][wr][bh_w] = 0.0f;
        }
    };

    f32x8_t acc = f32x8_t{0, 0, 0, 0, 0, 0, 0, 0};

    load_tile(0);
    store_tile(0);
    lds_barrier();

    const int br = wave * 16 + l16;
    const int r_mask = l16 & 3;
    int buf = 0;

    for (int k0 = 0; k0 < d_ff; k0 += BK) {
        const bool more = (k0 + BK) < d_ff;
        const int nbuf = buf ^ 1;
        if (more) load_tile(k0 + BK);

#pragma clang loop unroll(disable)
        for (int b_sub = 0; b_sub < 2; ++b_sub) {
            i32x8_t iw = {0,0,0,0,0,0,0,0};
#pragma unroll
            for (int sub = 0; sub < 2; ++sub) {
                const int c = (b_sub << 1) | sub;
                const int sw_k = (c ^ r_mask) << 4;
                const i8x16_t xv = load_i8_16_u4(&sX[buf][l16][sw_k]);
                const i8x16_t wv = load_i8_16_u4(&sW[buf][br][sw_k]);
                iw = __builtin_amdgcn_wmma_i32_16x16x16_iu8_w32(true, xv, true, wv, iw, false);
            }
            const float sw = sW_sc[buf][br][b_sub];
#pragma unroll
            for (int e = 0; e < 8; ++e) {
                const float sx = sX_sc[buf][wmma_d_row(e, hi)][b_sub];
                acc[e] = fmaf(static_cast<float>(iw[e]), sx * sw, acc[e]);
            }
        }

        if (more) {
            store_tile(nbuf);
            lds_barrier();
        }
        buf = nbuf;
    }

    const int col_global = n0 + wave * 16 + l16;
    if (col_global < h) {
#pragma unroll
        for (int e = 0; e < 8; ++e) {
            const int lm = wmma_d_row(e, hi);
            if (lm < cnt) {
                const size_t sl = static_cast<size_t>(tile_meta[tm + 2 + lm * 2]) * static_cast<size_t>(k_used)
                    + static_cast<size_t>(tile_meta[tm + 3 + lm * 2]);
                slot_out[sl * h + col_global] = acc[e];
            }
        }
    }
#endif
}

// 2C-3: MoE Stage-1 Row-Quad U3_SLICED (FMT=1) / U2_I8 (FMT=0) M16xN64xK64 INT8 WMMA
template <int FMT>
static __device__ __forceinline__ void moe_stage1_rq_wmma_tile16_k64_i8_impl(
    const uint4* __restrict__ gate_b2,
    const uint4* __restrict__ gate_b1,
    const uint32_t* __restrict__ gate_sc,
    const uint4* __restrict__ up_b2,
    const uint4* __restrict__ up_b1,
    const uint32_t* __restrict__ up_sc,
    const uint32_t* __restrict__ x_q8_qs,
    const float* __restrict__ x_q8_scales,
    const uint32_t* __restrict__ tile_meta,
    const uint32_t* __restrict__ tile_count,
    float* __restrict__ act_out_f32,
    uint32_t* __restrict__ act_q8_qs,
    float* __restrict__ act_q8_scales,
    int d_ff, int h, int k_used,
    uint32_t gu_b2_v4_stride, uint32_t gu_b1_v4_stride, uint32_t gu_sc_stride,
    float alpha, float limit,
    int act_type, int fuse_fwht, int out_mode)
{
#if DUBU_WMMA_GFX11
    const int tile = static_cast<int>(blockIdx.y);
    if (tile >= static_cast<int>(tile_count[0])) return;

    constexpr int BM = 16, BN = 64, BK = 64;
    __shared__ int8_t sX[2][BM][BK] __attribute__((aligned(16)));
    __shared__ int8_t sG[2][BN][BK] __attribute__((aligned(16)));
    __shared__ int8_t sU[2][BN][BK] __attribute__((aligned(16)));
    __shared__ float sX_sc[2][BM][2];
    __shared__ float sG_sc[2][BN][2];
    __shared__ float sU_sc[2][BN][2];

    const int tid = static_cast<int>(threadIdx.x);
    const int lane = tid & 31;
    const int wave = tid >> 5;
    const int l16 = lane & 15;
    const int hi = lane >> 4;
    const int n0 = static_cast<int>(blockIdx.x) * BN;

    const int tm = tile * 34;
    const size_t exp_id = static_cast<size_t>(tile_meta[tm]);
    const int cnt = static_cast<int>(tile_meta[tm + 1]);
    const uint4* gb2_e = gate_b2 + exp_id * static_cast<size_t>(gu_b2_v4_stride);
    const uint4* gb1_e = gate_b1 + exp_id * static_cast<size_t>(gu_b1_v4_stride);
    const uint32_t* gsc_e = gate_sc + exp_id * static_cast<size_t>(gu_sc_stride);
    const uint4* ub2_e = up_b2 + exp_id * static_cast<size_t>(gu_b2_v4_stride);
    const uint4* ub1_e = up_b1 + exp_id * static_cast<size_t>(gu_b1_v4_stride);
    const uint32_t* usc_e = up_sc + exp_id * static_cast<size_t>(gu_sc_stride);

    const int bpr = h >> 5;
    const int x_qs_stride = h >> 2;
    const int sr = tid >> 2;
    const int sq4 = tid & 3;
    const int bh_x = sq4 >> 1;
    const int half_x = sq4 & 1;
    const int sw_x = (sq4 ^ (sr & 3)) << 4;
    const bool x_valid = (sr < 16) && (sr < cnt);
    const int tok_id = x_valid ? static_cast<int>(tile_meta[tm + 2 + sr * 2]) : 0;

    const int r_in_q = tid & 3;
    const int bh_w = (tid >> 2) & 1;
    const int rq_loc = tid >> 3;   // 0..15 (16 quads = 64 rows)
    const int wr = rq_loc * 4 + r_in_q;
    const int grow = n0 + wr;
    const bool r_valid = (grow < d_ff);
    const int rq = (n0 >> 2) + rq_loc;
    const int sw_w0 = ((bh_w * 2 + 0) ^ (wr & 3)) << 4;
    const int sw_w1 = ((bh_w * 2 + 1) ^ (wr & 3)) << 4;
    const bool gated = (act_type != 4);

    uint4 qx;
    float dx = 0.0f;
    RqTileRegs<FMT> rg, ru;

    auto load_tile = [&](int k0) {
        if (x_valid) {
            qx = *reinterpret_cast<const uint4*>(
                x_q8_qs + static_cast<int64_t>(tok_id) * x_qs_stride + (k0 >> 2) + sq4 * 4);
            if (half_x == 0) dx = x_q8_scales[static_cast<int64_t>(tok_id) * bpr + (k0 >> 5) + bh_x];
        }
        if (r_valid) {
            const int blk = (k0 >> 5) + bh_w;
            if (gated) load_rq_blk32_coalesced<FMT>(gb2_e, gb1_e, gsc_e, gsc_e, rq, r_in_q, bpr, blk, rg);
            load_rq_blk32_coalesced<FMT>(ub2_e, ub1_e, usc_e, usc_e, rq, r_in_q, bpr, blk, ru);
        }
    };

    auto store_tile = [&](int buf) {
        const uint4 z4 = make_uint4(0u, 0u, 0u, 0u);
        if (sr < 16) {
            if (x_valid) { *reinterpret_cast<uint4*>(&sX[buf][sr][sw_x]) = qx; }
            else { *reinterpret_cast<uint4*>(&sX[buf][sr][sw_x]) = z4; }
            if (half_x == 0) sX_sc[buf][sr][bh_x] = x_valid ? dx : 0.0f;
        }
        if (r_valid) {
            uint4 q0, q1;
            float sc;
            if (gated) {
                dequant_rq_regs_to_i8_pair<FMT>(rg, static_cast<uint32_t>(r_in_q * 8), q0, q1, sc);
                *reinterpret_cast<uint4*>(&sG[buf][wr][sw_w0]) = q0;
                *reinterpret_cast<uint4*>(&sG[buf][wr][sw_w1]) = q1;
                sG_sc[buf][wr][bh_w] = sc;
            }
            dequant_rq_regs_to_i8_pair<FMT>(ru, static_cast<uint32_t>(r_in_q * 8), q0, q1, sc);
            *reinterpret_cast<uint4*>(&sU[buf][wr][sw_w0]) = q0;
            *reinterpret_cast<uint4*>(&sU[buf][wr][sw_w1]) = q1;
            sU_sc[buf][wr][bh_w] = sc;
        } else {
            if (gated) {
                *reinterpret_cast<uint4*>(&sG[buf][wr][sw_w0]) = z4;
                *reinterpret_cast<uint4*>(&sG[buf][wr][sw_w1]) = z4;
                sG_sc[buf][wr][bh_w] = 0.0f;
            }
            *reinterpret_cast<uint4*>(&sU[buf][wr][sw_w0]) = z4;
            *reinterpret_cast<uint4*>(&sU[buf][wr][sw_w1]) = z4;
            sU_sc[buf][wr][bh_w] = 0.0f;
        }
    };

    f32x8_t acc_g = f32x8_t{0, 0, 0, 0, 0, 0, 0, 0};
    f32x8_t acc_u = f32x8_t{0, 0, 0, 0, 0, 0, 0, 0};

    load_tile(0);
    store_tile(0);
    lds_barrier();

    const int br = wave * 16 + l16;
    const int r_mask = l16 & 3;
    int buf = 0;

    for (int k0 = 0; k0 < h; k0 += BK) {
        const bool more = (k0 + BK) < h;
        const int nbuf = buf ^ 1;
        if (more) load_tile(k0 + BK);

#pragma clang loop unroll(disable)
        for (int b_sub = 0; b_sub < 2; ++b_sub) {
            i32x8_t ig = {0,0,0,0,0,0,0,0};
            i32x8_t iu = {0,0,0,0,0,0,0,0};
#pragma unroll
            for (int sub = 0; sub < 2; ++sub) {
                const int c = (b_sub << 1) | sub;
                const int sw_k = (c ^ r_mask) << 4;
                const i8x16_t xv = load_i8_16_u4(&sX[buf][l16][sw_k]);
                if (gated) {
                    const i8x16_t gv = load_i8_16_u4(&sG[buf][br][sw_k]);
                    ig = __builtin_amdgcn_wmma_i32_16x16x16_iu8_w32(true, xv, true, gv, ig, false);
                }
                const i8x16_t uv = load_i8_16_u4(&sU[buf][br][sw_k]);
                iu = __builtin_amdgcn_wmma_i32_16x16x16_iu8_w32(true, xv, true, uv, iu, false);
            }
            const float sg = gated ? sG_sc[buf][br][b_sub] : 0.0f;
            const float su = sU_sc[buf][br][b_sub];
#pragma unroll
            for (int e = 0; e < 8; ++e) {
                const float sx = sX_sc[buf][wmma_d_row(e, hi)][b_sub];
                if (gated) acc_g[e] = fmaf(static_cast<float>(ig[e]), sx * sg, acc_g[e]);
                acc_u[e] = fmaf(static_cast<float>(iu[e]), sx * su, acc_u[e]);
            }
        }

        if (more) {
            store_tile(nbuf);
            lds_barrier();
        }
        buf = nbuf;
    }

    const int col_local = wave * 16 + l16;
    const int col_global = n0 + col_local;
    if (fuse_fwht || out_mode == 1) {
        lds_barrier();
        float* sh_act = reinterpret_cast<float*>(&sG[0][0][0]);
#pragma unroll
        for (int e = 0; e < 8; ++e) {
            const int lm = wmma_d_row(e, hi);
            sh_act[lm * 64 + col_local] = (lm < cnt && col_global < d_ff)
                ? moe_act_val_f32(acc_g[e], acc_u[e], alpha, limit, act_type)
                : 0.0f;
        }
        lds_barrier();
        const int n_blks_dff = d_ff >> 5;
        const int blk_x0 = n0 >> 5;
        for (int lm = wave; lm < cnt; lm += 4) {
            const size_t sl = static_cast<size_t>(tile_meta[tm + 2 + lm * 2]) * static_cast<size_t>(k_used)
                + static_cast<size_t>(tile_meta[tm + 3 + lm * 2]);
            if (out_mode == 1) {
                wave32_fwht32_q8_1_nosum(sh_act + lm * 64, lane, sl * n_blks_dff + blk_x0, act_q8_qs, act_q8_scales);
                if (blk_x0 + 1 < n_blks_dff) {
                    wave32_fwht32_q8_1_nosum(sh_act + lm * 64 + 32, lane, sl * n_blks_dff + blk_x0 + 1, act_q8_qs, act_q8_scales);
                }
            } else {
                wave32_fwht32_f32_store(sh_act + lm * 64, lane, act_out_f32 + sl * d_ff + n0);
                if (n0 + 32 < d_ff) {
                    wave32_fwht32_f32_store(sh_act + lm * 64 + 32, lane, act_out_f32 + sl * d_ff + n0 + 32);
                }
            }
        }
    } else if (col_global < d_ff) {
#pragma unroll
        for (int e = 0; e < 8; ++e) {
            const int lm = wmma_d_row(e, hi);
            if (lm < cnt) {
                const size_t sl = static_cast<size_t>(tile_meta[tm + 2 + lm * 2]) * static_cast<size_t>(k_used)
                    + static_cast<size_t>(tile_meta[tm + 3 + lm * 2]);
                act_out_f32[sl * d_ff + col_global] = moe_act_val_f32(acc_g[e], acc_u[e], alpha, limit, act_type);
            }
        }
    }
#endif
}

template <int FMT>
static __device__ __forceinline__ void moe_stage2_rq_wmma_tile16_k64_i8_impl(
    const uint4* __restrict__ down_b2,
    const uint4* __restrict__ down_b1,
    const uint32_t* __restrict__ down_sc,
    const uint32_t* __restrict__ act_q8_qs,
    const float* __restrict__ act_q8_scales,
    const uint32_t* __restrict__ tile_meta,
    const uint32_t* __restrict__ tile_count,
    float* __restrict__ slot_out,
    int h, int d_ff, int k_used,
    uint32_t dn_b2_v4_stride, uint32_t dn_b1_v4_stride, uint32_t dn_sc_stride)
{
#if DUBU_WMMA_GFX11
    const int tile = static_cast<int>(blockIdx.y);
    if (tile >= static_cast<int>(tile_count[0])) return;

    constexpr int BM = 16, BN = 64, BK = 64;
    __shared__ int8_t sX[2][BM][BK] __attribute__((aligned(16)));
    __shared__ int8_t sW[2][BN][BK] __attribute__((aligned(16)));
    __shared__ float sX_sc[2][BM][2];
    __shared__ float sW_sc[2][BN][2];

    const int tid = static_cast<int>(threadIdx.x);
    const int lane = tid & 31;
    const int wave = tid >> 5;
    const int l16 = lane & 15;
    const int hi = lane >> 4;
    const int n0 = static_cast<int>(blockIdx.x) * BN;

    const int tm = tile * 34;
    const size_t exp_id = static_cast<size_t>(tile_meta[tm]);
    const int cnt = static_cast<int>(tile_meta[tm + 1]);
    const uint4* db2_e = down_b2 + exp_id * static_cast<size_t>(dn_b2_v4_stride);
    const uint4* db1_e = down_b1 + exp_id * static_cast<size_t>(dn_b1_v4_stride);
    const uint32_t* dsc_e = down_sc + exp_id * static_cast<size_t>(dn_sc_stride);

    const int bpr = d_ff >> 5;
    const int x_qs_stride = d_ff >> 2;
    const int sr = tid >> 2;
    const int sq4 = tid & 3;
    const int bh_x = sq4 >> 1;
    const int half_x = sq4 & 1;
    const int sw_x = (sq4 ^ (sr & 3)) << 4;
    const bool x_valid = (sr < 16) && (sr < cnt);
    const size_t slot_id = x_valid
        ? (static_cast<size_t>(tile_meta[tm + 2 + sr * 2]) * static_cast<size_t>(k_used)
            + static_cast<size_t>(tile_meta[tm + 3 + sr * 2]))
        : 0u;

    const int r_in_q = tid & 3;
    const int bh_w = (tid >> 2) & 1;
    const int rq_loc = tid >> 3;
    const int wr = rq_loc * 4 + r_in_q;
    const int grow = n0 + wr;
    const bool r_valid = (grow < h);
    const int rq = (n0 >> 2) + rq_loc;
    const int sw_w0 = ((bh_w * 2 + 0) ^ (wr & 3)) << 4;
    const int sw_w1 = ((bh_w * 2 + 1) ^ (wr & 3)) << 4;

    uint4 qx;
    float dx = 0.0f;
    RqTileRegs<FMT> rw;

    auto load_tile = [&](int k0) {
        if (x_valid) {
            qx = *reinterpret_cast<const uint4*>(
                act_q8_qs + slot_id * x_qs_stride + (k0 >> 2) + sq4 * 4);
            if (half_x == 0) dx = act_q8_scales[slot_id * bpr + (k0 >> 5) + bh_x];
        }
        if (r_valid) {
            const int blk = (k0 >> 5) + bh_w;
            load_rq_blk32_coalesced<FMT>(db2_e, db1_e, dsc_e, dsc_e, rq, r_in_q, bpr, blk, rw);
        }
    };

    auto store_tile = [&](int buf) {
        const uint4 z4 = make_uint4(0u, 0u, 0u, 0u);
        if (sr < 16) {
            if (x_valid) { *reinterpret_cast<uint4*>(&sX[buf][sr][sw_x]) = qx; }
            else { *reinterpret_cast<uint4*>(&sX[buf][sr][sw_x]) = z4; }
            if (half_x == 0) sX_sc[buf][sr][bh_x] = x_valid ? dx : 0.0f;
        }
        if (r_valid) {
            uint4 q0, q1;
            float sc;
            dequant_rq_regs_to_i8_pair<FMT>(rw, static_cast<uint32_t>(r_in_q * 8), q0, q1, sc);
            *reinterpret_cast<uint4*>(&sW[buf][wr][sw_w0]) = q0;
            *reinterpret_cast<uint4*>(&sW[buf][wr][sw_w1]) = q1;
            sW_sc[buf][wr][bh_w] = sc;
        } else {
            *reinterpret_cast<uint4*>(&sW[buf][wr][sw_w0]) = z4;
            *reinterpret_cast<uint4*>(&sW[buf][wr][sw_w1]) = z4;
            sW_sc[buf][wr][bh_w] = 0.0f;
        }
    };

    f32x8_t acc = f32x8_t{0, 0, 0, 0, 0, 0, 0, 0};

    load_tile(0);
    store_tile(0);
    lds_barrier();

    const int br = wave * 16 + l16;
    const int r_mask = l16 & 3;
    int buf = 0;

    for (int k0 = 0; k0 < d_ff; k0 += BK) {
        const bool more = (k0 + BK) < d_ff;
        const int nbuf = buf ^ 1;
        if (more) load_tile(k0 + BK);

#pragma clang loop unroll(disable)
        for (int b_sub = 0; b_sub < 2; ++b_sub) {
            i32x8_t iw = {0,0,0,0,0,0,0,0};
#pragma unroll
            for (int sub = 0; sub < 2; ++sub) {
                const int c = (b_sub << 1) | sub;
                const int sw_k = (c ^ r_mask) << 4;
                const i8x16_t xv = load_i8_16_u4(&sX[buf][l16][sw_k]);
                const i8x16_t wv = load_i8_16_u4(&sW[buf][br][sw_k]);
                iw = __builtin_amdgcn_wmma_i32_16x16x16_iu8_w32(true, xv, true, wv, iw, false);
            }
            const float sw = sW_sc[buf][br][b_sub];
#pragma unroll
            for (int e = 0; e < 8; ++e) {
                const float sx = sX_sc[buf][wmma_d_row(e, hi)][b_sub];
                acc[e] = fmaf(static_cast<float>(iw[e]), sx * sw, acc[e]);
            }
        }

        if (more) {
            store_tile(nbuf);
            lds_barrier();
        }
        buf = nbuf;
    }

    const int col_global = n0 + wave * 16 + l16;
    if (col_global < h) {
#pragma unroll
        for (int e = 0; e < 8; ++e) {
            const int lm = wmma_d_row(e, hi);
            if (lm < cnt) {
                const size_t sl = static_cast<size_t>(tile_meta[tm + 2 + lm * 2]) * static_cast<size_t>(k_used)
                    + static_cast<size_t>(tile_meta[tm + 3 + lm * 2]);
                slot_out[sl * h + col_global] = acc[e];
            }
        }
    }
#endif
}

extern "C" __global__ void __launch_bounds__(128, 3)
moe_stage1_rq_fmt0_wmma_tile16_k64_i8(
    const uint4* __restrict__ gate_b2, const uint4* __restrict__ gate_b1, const uint32_t* __restrict__ gate_sc,
    const uint4* __restrict__ up_b2, const uint4* __restrict__ up_b1, const uint32_t* __restrict__ up_sc,
    const uint32_t* __restrict__ x_q8_qs, const float* __restrict__ x_q8_scales,
    const uint32_t* __restrict__ tile_meta, const uint32_t* __restrict__ tile_count,
    float* __restrict__ act_out_f32, uint32_t* __restrict__ act_q8_qs, float* __restrict__ act_q8_scales,
    int d_ff, int h, int k_used, uint32_t gu_b2_v4_stride, uint32_t gu_b1_v4_stride, uint32_t gu_sc_stride,
    float alpha, float limit, int act_type, int fuse_fwht, int out_mode) {
    moe_stage1_rq_wmma_tile16_k64_i8_impl<0>(gate_b2, gate_b1, gate_sc, up_b2, up_b1, up_sc, x_q8_qs, x_q8_scales, tile_meta, tile_count, act_out_f32, act_q8_qs, act_q8_scales, d_ff, h, k_used, gu_b2_v4_stride, gu_b1_v4_stride, gu_sc_stride, alpha, limit, act_type, fuse_fwht, out_mode);
}

extern "C" __global__ void __launch_bounds__(128, 3)
moe_stage1_rq_fmt1_wmma_tile16_k64_i8(
    const uint4* __restrict__ gate_b2, const uint4* __restrict__ gate_b1, const uint32_t* __restrict__ gate_sc,
    const uint4* __restrict__ up_b2, const uint4* __restrict__ up_b1, const uint32_t* __restrict__ up_sc,
    const uint32_t* __restrict__ x_q8_qs, const float* __restrict__ x_q8_scales,
    const uint32_t* __restrict__ tile_meta, const uint32_t* __restrict__ tile_count,
    float* __restrict__ act_out_f32, uint32_t* __restrict__ act_q8_qs, float* __restrict__ act_q8_scales,
    int d_ff, int h, int k_used, uint32_t gu_b2_v4_stride, uint32_t gu_b1_v4_stride, uint32_t gu_sc_stride,
    float alpha, float limit, int act_type, int fuse_fwht, int out_mode) {
    moe_stage1_rq_wmma_tile16_k64_i8_impl<1>(gate_b2, gate_b1, gate_sc, up_b2, up_b1, up_sc, x_q8_qs, x_q8_scales, tile_meta, tile_count, act_out_f32, act_q8_qs, act_q8_scales, d_ff, h, k_used, gu_b2_v4_stride, gu_b1_v4_stride, gu_sc_stride, alpha, limit, act_type, fuse_fwht, out_mode);
}

extern "C" __global__ void __launch_bounds__(128, 4)
moe_stage2_rq_fmt0_wmma_tile16_k64_i8(
    const uint4* __restrict__ down_b2, const uint4* __restrict__ down_b1, const uint32_t* __restrict__ down_sc,
    const uint32_t* __restrict__ act_q8_qs, const float* __restrict__ act_q8_scales,
    const uint32_t* __restrict__ tile_meta, const uint32_t* __restrict__ tile_count,
    float* __restrict__ slot_out, int h, int d_ff, int k_used,
    uint32_t dn_b2_v4_stride, uint32_t dn_b1_v4_stride, uint32_t dn_sc_stride) {
    moe_stage2_rq_wmma_tile16_k64_i8_impl<0>(down_b2, down_b1, down_sc, act_q8_qs, act_q8_scales, tile_meta, tile_count, slot_out, h, d_ff, k_used, dn_b2_v4_stride, dn_b1_v4_stride, dn_sc_stride);
}

extern "C" __global__ void __launch_bounds__(128, 4)
moe_stage2_rq_fmt1_wmma_tile16_k64_i8(
    const uint4* __restrict__ down_b2, const uint4* __restrict__ down_b1, const uint32_t* __restrict__ down_sc,
    const uint32_t* __restrict__ act_q8_qs, const float* __restrict__ act_q8_scales,
    const uint32_t* __restrict__ tile_meta, const uint32_t* __restrict__ tile_count,
    float* __restrict__ slot_out, int h, int d_ff, int k_used,
    uint32_t dn_b2_v4_stride, uint32_t dn_b1_v4_stride, uint32_t dn_sc_stride) {
    moe_stage2_rq_wmma_tile16_k64_i8_impl<1>(down_b2, down_b1, down_sc, act_q8_qs, act_q8_scales, tile_meta, tile_count, slot_out, h, d_ff, k_used, dn_b2_v4_stride, dn_b1_v4_stride, dn_sc_stride);
}

// =========================================================================
// Wave 2D-1: Clean-Room Wave32 Chunked WY Gated DeltaNet (C=32, dk=128, dv%32==0)
// =========================================================================

#if DUBU_HAS_WMMA
static __device__ __forceinline__ WmmaOps<_Float16>::frag_t load_frag_sw32(
    const _Float16* row_ptr, int t, int row, int hi)
{
#if DUBU_WMMA_GFX12
    const int chunk8 = (2 * t + hi) ^ (row & 3);
    const uint4 v = *reinterpret_cast<const uint4*>(row_ptr + chunk8 * 8);
    const uint32_t w[4] = {v.x, v.y, v.z, v.w};
    return __builtin_bit_cast(f16x8_t, w);
#else
    (void)hi;
    const int c0 = (2 * t) ^ (row & 3);
    const int c1 = (2 * t + 1) ^ (row & 3);
    const uint4 a = *reinterpret_cast<const uint4*>(row_ptr + c0 * 8);
    const uint4 b = *reinterpret_cast<const uint4*>(row_ptr + c1 * 8);
    const uint32_t w[8] = {a.x, a.y, a.z, a.w, b.x, b.y, b.z, b.w};
    return __builtin_bit_cast(f16x16_t, w);
#endif
}
#endif

// Stage 1: Native FP16 WMMA K@K^T & Q@K^T, 0-barrier Wave-0 __shfl triangular solve,
// and exact FP32 W = T@(beta*exp(g_cum)*K) -> f16, U = T@(beta*V) -> f32.
// Total workgroup barriers: 3 (vs 67 in CubeCL). LDS: 21,760 B.
extern "C" __global__ void __launch_bounds__(128, 2)
deltanet_wy_prep_w32(
    const float* __restrict__ q,
    const float* __restrict__ k,
    const float* __restrict__ v,
    const float* __restrict__ beta_in,
    const float* __restrict__ g_or_dt,
    const float* __restrict__ ssm_a,
    _Float16* __restrict__ wy_w_f16,
    float* __restrict__ wy_u,
    float* __restrict__ wy_gcum,
    _Float16* __restrict__ wy_m_f16,
    int batch, int n_k_heads, int n_v_heads, int d_v,
    float q_scale, int ba_off, int ba_str, int fused_gates)
{
#if DUBU_HAS_WMMA
    using Ops = WmmaOps<_Float16>;
    using frag_t = typename Ops::frag_t;

    __shared__ union {
        struct {
            _Float16 sh_k[32][136];
            _Float16 sh_q[32][136];
        } f16_stage;
        float sh_f32[32][128];
    } sh_buf __attribute__((aligned(16)));
    __shared__ float sh_t[32][32];
    __shared__ float sh_beta[32];
    __shared__ float sh_gcum[32];

    const int c = static_cast<int>(blockIdx.x);
    const int vh = static_cast<int>(blockIdx.y);
    const int kh = vh % n_k_heads;
    const int tid = static_cast<int>(threadIdx.x);
    const int wave = tid >> 5;
    const int lane = tid & 31;
    const int t_base = c * 32;
    const int len = min(32, batch - t_base);

    // Phase 1: Load K, Q into FP16 LDS + Wave-0 Hillis-Steele inclusive prefix sum of g_step.
    for (int r = 0; r < len; ++r) {
        const size_t qk_idx = (static_cast<size_t>(t_base + r) * n_k_heads + kh) * 128u + tid;
        sh_buf.f16_stage.sh_k[r][tid] = static_cast<_Float16>(k[qk_idx]);
        sh_buf.f16_stage.sh_q[r][tid] = static_cast<_Float16>(q[qk_idx]);
    }
    for (int r = len; r < 32; ++r) {
        sh_buf.f16_stage.sh_k[r][tid] = static_cast<_Float16>(0.0f);
        sh_buf.f16_stage.sh_q[r][tid] = static_cast<_Float16>(0.0f);
    }

    if (tid < 32) {
        float beta = 0.0f;
        float g_step = 0.0f;
        if (tid < len) {
            const int t = t_base + tid;
            if (fused_gates) {
                const size_t row = static_cast<size_t>(t) * static_cast<size_t>(ba_str) + static_cast<size_t>(ba_off);
                const float b_raw = beta_in[row + vh];
                beta = 1.0f / (1.0f + expf(-b_raw));
                const float a_in = beta_in[row + n_v_heads + vh] + g_or_dt[vh];
                const float sp = fmaxf(a_in, 0.0f) + logf(1.0f + expf(-fabsf(a_in)));
                g_step = sp * ssm_a[vh];
            } else {
                const size_t gi = static_cast<size_t>(t) * static_cast<size_t>(n_v_heads) + vh;
                beta = beta_in[gi];
                g_step = g_or_dt[gi];
            }
        }
        float g_cum = g_step;
        #pragma unroll
        for (int off = 1; off < 32; off <<= 1) {
            const float prev = __shfl_up(g_cum, off, 32);
            if (lane >= off) g_cum += prev;
        }
        sh_beta[tid] = beta;
        sh_gcum[tid] = g_cum;
        if (tid < len) {
            wy_gcum[static_cast<size_t>(t_base + tid) * n_v_heads + vh] = g_cum;
        }
    }
    lds_barrier();

    // Phase 2: Native FP16 WMMA K@K^T and Q@K^T directly from registers (no sh_tmp).
    const int qm = wave >> 1;
    const int qn = wave & 1;
    const int l16 = lane & 15;
    const int hi = lane >> 4;
    const int k_sub = wmma_k_offset(hi);

    f32x8_t c_kk = f32x8_t{0, 0, 0, 0, 0, 0, 0, 0};
    f32x8_t c_qk = f32x8_t{0, 0, 0, 0, 0, 0, 0, 0};
    #pragma unroll
    for (int k_off = 0; k_off < 128; k_off += 16) {
        const frag_t a_k = Ops::load_frag(&sh_buf.f16_stage.sh_k[qm * 16 + l16][k_off + k_sub]);
        const frag_t b_k = Ops::load_frag(&sh_buf.f16_stage.sh_k[qn * 16 + l16][k_off + k_sub]);
        c_kk = Ops::mma(a_k, b_k, c_kk);
        const frag_t a_q = Ops::load_frag(&sh_buf.f16_stage.sh_q[qm * 16 + l16][k_off + k_sub]);
        c_qk = Ops::mma(a_q, b_k, c_qk);
    }

    const int j = qn * 16 + l16;
    const float g_j = sh_gcum[j];
    const size_t m_base = (static_cast<size_t>(c) * n_v_heads + vh) * 1024u;
    #pragma unroll
    for (int i = 0; i < 8; ++i) {
        const int r = qm * 16 + wmma_d_row(i, hi);
        float a_val = (r == j && r < len) ? 1.0f : 0.0f;
        float m_val = 0.0f;
        if (r < len && j <= r) {
            const float decay = expf(sh_gcum[r] - g_j);
            if (j < r) {
                a_val = sh_beta[r] * decay * c_kk[i];
            }
            m_val = c_qk[i] * q_scale * decay;
        }
        sh_t[r][j] = a_val;
        wy_m_f16[m_base + static_cast<size_t>(r) * 32u + j] = static_cast<_Float16>(m_val);
    }
    lds_barrier();

    // Phase 3: 0-barrier Wave-0 __shfl lower-triangular solve T = (I + A)^-1.
    if (tid < 32) {
        for (int r = 1; r < len; ++r) {
            const float a_rj = sh_t[r][lane];
            float sum = -a_rj;
            for (int m = 0; m < r; ++m) {
                const float a_rm = __shfl(a_rj, m, 32);
                if (lane < m) {
                    sum = fmaf(-a_rm, sh_t[m][lane], sum);
                }
            }
            if (lane < r) {
                sh_t[r][lane] = sum;
            }
        }
    }
    lds_barrier();

    // Phase 4: Exact FP32 W = T @ (beta * exp(g_cum) * K) -> f16, U = T @ (beta * V) -> f32.
    // Each thread owns column `tid` exclusively (0 barriers needed).
    for (int r = 0; r < len; ++r) {
        const size_t k_idx = (static_cast<size_t>(t_base + r) * n_k_heads + kh) * 128u + tid;
        sh_buf.sh_f32[r][tid] = k[k_idx] * sh_beta[r] * expf(sh_gcum[r]);
    }
    for (int r = 0; r < len; ++r) {
        float acc = sh_buf.sh_f32[r][tid];
        for (int m = 0; m < r; ++m) {
            acc = fmaf(sh_t[r][m], sh_buf.sh_f32[m][tid], acc);
        }
        wy_w_f16[(static_cast<size_t>(t_base + r) * n_v_heads + vh) * 128u + tid] = static_cast<_Float16>(acc);
    }

    for (int col_base = 0; col_base < d_v; col_base += 128) {
        const int vc = col_base + tid;
        if (vc < d_v) {
            for (int r = 0; r < len; ++r) {
                const size_t v_idx = (static_cast<size_t>(t_base + r) * n_v_heads + vh) * d_v + vc;
                sh_buf.sh_f32[r][tid] = sh_beta[r] * v[v_idx];
            }
            for (int r = 0; r < len; ++r) {
                float acc = sh_buf.sh_f32[r][tid];
                for (int m = 0; m < r; ++m) {
                    acc = fmaf(sh_t[r][m], sh_buf.sh_f32[m][tid], acc);
                }
                wy_u[(static_cast<size_t>(t_base + r) * n_v_heads + vh) * d_v + vc] = acc;
            }
        }
    }
#endif
}

// Stage 2: Native FP16 WMMA chunk recurrence with register-cached g_cum and XOR-swizzled LDS.
// Exact LDS: 32,768 B (2 WGs/CU on gfx1151). 6 barriers/chunk, 0 sh_tmp round-trips.
extern "C" __global__ void __launch_bounds__(128, 2)
deltanet_wy_recurrence_w32(
    const float* __restrict__ q,
    const float* __restrict__ k,
    const _Float16* __restrict__ wy_w_f16,
    const float* __restrict__ wy_u,
    const float* __restrict__ wy_gcum,
    const _Float16* __restrict__ wy_m_f16,
    float* __restrict__ ssm_state,
    float* __restrict__ out,
    int batch, int n_k_heads, int n_v_heads, int d_v, float q_scale)
{
#if DUBU_HAS_WMMA
    using Ops = WmmaOps<_Float16>;
    using frag_t = typename Ops::frag_t;

    __shared__ float sh_s[128][32];
    __shared__ float sh_u[32][32];
    __shared__ union {
        _Float16 b64[32][64];
        struct {
            _Float16 m[32][32];
            _Float16 ut[32][32];
        } step2;
    } sh_b __attribute__((aligned(16)));
    __shared__ union {
        struct {
            _Float16 w[32][64];
            _Float16 q[32][64];
        } step1;
        _Float16 kt[128][32];
    } sh_wq __attribute__((aligned(16)));

    const int vh = static_cast<int>(blockIdx.x);
    const int tv = static_cast<int>(blockIdx.y);
    const int kh = vh % n_k_heads;
    const int tid = static_cast<int>(threadIdx.x);
    const int wave = tid >> 5;
    const int lane = tid & 31;
    const int qm = wave >> 1;
    const int qn = wave & 1;
    const int l16 = lane & 15;
    const int hi = lane >> 4;
    const int k_sub = wmma_k_offset(hi);
    const int v_tile_base = tv * 32;
    const int n_chunks = (batch + 31) >> 5;

    // Coalesced float4 load of initial ssm_state [nvh, dv, 128] -> sh_s [128, 32].
    const int s_k = lane << 2;
    #pragma unroll
    for (int lc_off = 0; lc_off < 8; ++lc_off) {
        const int lc = wave * 8 + lc_off;
        const float4 sv = *reinterpret_cast<const float4*>(
            ssm_state + (static_cast<size_t>(vh) * d_v + v_tile_base + lc) * 128u + s_k);
        sh_s[s_k][lc] = sv.x;
        sh_s[s_k + 1][lc] = sv.y;
        sh_s[s_k + 2][lc] = sv.z;
        sh_s[s_k + 3][lc] = sv.w;
    }
    lds_barrier();

    const int r_ld = tid >> 2;
    const int dt_ld = tid & 3;
    const int rg_u = tid >> 5;

    auto load_stage_ab = [&](int t_base, int len, int k0, float g_lane) {
        // S^T[:, k0..k0+64] -> sh_b.b64[c][dt_sw*16 + 0..15], bank-free read across c=lane.
        const int sw_c = rg_u ^ (lane & 3);
        _Float16 hs[16];
        #pragma unroll
        for (int i = 0; i < 16; ++i) {
            hs[i] = static_cast<_Float16>(sh_s[k0 + rg_u * 16 + i][lane]);
        }
        *reinterpret_cast<uint4*>(&sh_b.b64[lane][sw_c * 16]) = *reinterpret_cast<const uint4*>(&hs[0]);
        *reinterpret_cast<uint4*>(&sh_b.b64[lane][sw_c * 16 + 8]) = *reinterpret_cast<const uint4*>(&hs[8]);

        // W_c[:, k0..k0+64] -> sh_wq.step1.w[r_ld][sw_r*16 + 0..15].
        const int sw_r = dt_ld ^ (r_ld & 3);
        const uint4 z4 = make_uint4(0, 0, 0, 0);
        uint4 w0 = z4, w1 = z4;
        if (r_ld < len) {
            const _Float16* wp = wy_w_f16
                + (static_cast<size_t>(t_base + r_ld) * n_v_heads + vh) * 128u + k0 + dt_ld * 16;
            w0 = *reinterpret_cast<const uint4*>(wp);
            w1 = *reinterpret_cast<const uint4*>(wp + 8);
        }
        *reinterpret_cast<uint4*>(&sh_wq.step1.w[r_ld][sw_r * 16]) = w0;
        *reinterpret_cast<uint4*>(&sh_wq.step1.w[r_ld][sw_r * 16 + 8]) = w1;

        // Q_scaled[:, k0..k0+64] -> sh_wq.step1.q[r_ld][sw_r*16 + 0..15].
        // Note: `__shfl` is kept outside the divergent `if (r_ld < len)` guard.
        const float gr = __shfl(g_lane, r_ld, 32);
        uint4 q0 = z4, q1 = z4;
        if (r_ld < len) {
            const float sq = expf(gr) * q_scale;
            const float* qp = q
                + (static_cast<size_t>(t_base + r_ld) * n_k_heads + kh) * 128u + k0 + dt_ld * 16;
            _Float16 hq[16];
            #pragma unroll
            for (int p4 = 0; p4 < 4; ++p4) {
                const float4 fv = *reinterpret_cast<const float4*>(qp + p4 * 4);
                hq[p4 * 4]     = static_cast<_Float16>(fv.x * sq);
                hq[p4 * 4 + 1] = static_cast<_Float16>(fv.y * sq);
                hq[p4 * 4 + 2] = static_cast<_Float16>(fv.z * sq);
                hq[p4 * 4 + 3] = static_cast<_Float16>(fv.w * sq);
            }
            q0 = *reinterpret_cast<const uint4*>(&hq[0]);
            q1 = *reinterpret_cast<const uint4*>(&hq[8]);
        }
        *reinterpret_cast<uint4*>(&sh_wq.step1.q[r_ld][sw_r * 16]) = q0;
        *reinterpret_cast<uint4*>(&sh_wq.step1.q[r_ld][sw_r * 16 + 8]) = q1;
    };

    for (int c = 0; c < n_chunks; ++c) {
        const int t_base = c * 32;
        const int len = min(32, batch - t_base);
        const float g_lane = (lane < len)
            ? wy_gcum[static_cast<size_t>(t_base + lane) * n_v_heads + vh]
            : 0.0f;
        const float g_end = __shfl(g_lane, len - 1, 32);
        const float ge = expf(g_end);

        // Stage A (k0 = 0): Load U_c + S[0..64] + W[0..64] + Q_scaled[0..64].
        #pragma unroll
        for (int pass = 0; pass < 8; ++pass) {
            const int r = pass * 4 + rg_u;
            sh_u[r][lane] = (r < len)
                ? wy_u[(static_cast<size_t>(t_base + r) * n_v_heads + vh) * d_v + v_tile_base + lane]
                : 0.0f;
        }
        load_stage_ab(t_base, len, 0, g_lane);
        lds_barrier();

        f32x8_t c_ws = f32x8_t{0, 0, 0, 0, 0, 0, 0, 0};
        f32x8_t c_o  = f32x8_t{0, 0, 0, 0, 0, 0, 0, 0};
        const int row_a = qm * 16 + l16;
        const int row_b = qn * 16 + l16;
        #pragma unroll
        for (int dt = 0; dt < 4; ++dt) {
            const frag_t bf = Ops::load_frag(&sh_b.b64[row_b][((dt ^ (row_b & 3)) << 4) + k_sub]);
            const frag_t wf = Ops::load_frag(&sh_wq.step1.w[row_a][((dt ^ (row_a & 3)) << 4) + k_sub]);
            c_ws = Ops::mma(wf, bf, c_ws);
            const frag_t qf = Ops::load_frag(&sh_wq.step1.q[row_a][((dt ^ (row_a & 3)) << 4) + k_sub]);
            c_o = Ops::mma(qf, bf, c_o);
        }
        lds_barrier();

        // Stage B (k0 = 64): Load S[64..128] + W[64..128] + Q_scaled[64..128].
        load_stage_ab(t_base, len, 64, g_lane);
        lds_barrier();

        #pragma unroll
        for (int dt = 0; dt < 4; ++dt) {
            const frag_t bf = Ops::load_frag(&sh_b.b64[row_b][((dt ^ (row_b & 3)) << 4) + k_sub]);
            const frag_t wf = Ops::load_frag(&sh_wq.step1.w[row_a][((dt ^ (row_a & 3)) << 4) + k_sub]);
            c_ws = Ops::mma(wf, bf, c_ws);
            const frag_t qf = Ops::load_frag(&sh_wq.step1.q[row_a][((dt ^ (row_a & 3)) << 4) + k_sub]);
            c_o = Ops::mma(qf, bf, c_o);
        }

        // Update U_new = U_c - W_c @ S directly into sh_u (no sh_tmp!).
        const int u_col = qn * 16 + l16;
        #pragma unroll
        for (int i = 0; i < 8; ++i) {
            const int u_row = qm * 16 + wmma_d_row(i, hi);
            sh_u[u_row][u_col] -= c_ws[i];
        }
        lds_barrier();

        // Stage C: Load M_c -> sh_b.step2.m, U_new^T -> sh_b.step2.ut, K_scaled^T -> sh_wq.kt.
        const size_t m_base = (static_cast<size_t>(c) * n_v_heads + vh) * 1024u;
        const int sw_m = dt_ld ^ (r_ld & 3);
        *reinterpret_cast<uint4*>(&sh_b.step2.m[r_ld][sw_m * 8]) =
            *reinterpret_cast<const uint4*>(wy_m_f16 + m_base + static_cast<size_t>(r_ld) * 32u + dt_ld * 8);

        _Float16 hu[8];
        #pragma unroll
        for (int i = 0; i < 8; ++i) {
            const int ur = rg_u * 8 + i;
            hu[i] = (ur < len) ? static_cast<_Float16>(sh_u[ur][lane]) : static_cast<_Float16>(0.0f);
        }
        *reinterpret_cast<uint4*>(&sh_b.step2.ut[lane][(rg_u ^ (lane & 3)) * 8]) =
            *reinterpret_cast<const uint4*>(hu);

        float dk_arr[8];
        #pragma unroll
        for (int i = 0; i < 8; ++i) {
            const int jr = rg_u * 8 + i;
            const float gj = __shfl(g_lane, jr, 32);
            dk_arr[i] = (jr < len) ? expf(g_end - gj) : 0.0f;
        }
        #pragma unroll
        for (int kp = 0; kp < 4; ++kp) {
            const int kk = kp * 32 + lane;
            _Float16 hk[8];
            #pragma unroll
            for (int i = 0; i < 8; ++i) {
                const int jr = rg_u * 8 + i;
                float kv = 0.0f;
                if (jr < len) {
                    kv = k[(static_cast<size_t>(t_base + jr) * n_k_heads + kh) * 128u + kk] * dk_arr[i];
                }
                hk[i] = static_cast<_Float16>(kv);
            }
            *reinterpret_cast<uint4*>(&sh_wq.kt[kk][(rg_u ^ (kk & 3)) * 8]) =
                *reinterpret_cast<const uint4*>(hk);
        }
        lds_barrier();

        // O_c += M_c @ U_new and write directly from registers.
        #pragma unroll
        for (int jt = 0; jt < 2; ++jt) {
            const frag_t mf = load_frag_sw32(&sh_b.step2.m[row_a][0], jt, row_a, hi);
            const frag_t uf = load_frag_sw32(&sh_b.step2.ut[row_b][0], jt, row_b, hi);
            c_o = Ops::mma(mf, uf, c_o);
        }
        #pragma unroll
        for (int i = 0; i < 8; ++i) {
            const int orow = qm * 16 + wmma_d_row(i, hi);
            if (orow < len) {
                out[(static_cast<size_t>(t_base + orow) * n_v_heads + vh) * d_v + v_tile_base + u_col] = c_o[i];
            }
        }

        // S = ge * S + K_scaled^T @ U_new directly into sh_s (no sh_tmp!).
        #pragma unroll
        for (int k0 = 0; k0 < 128; k0 += 32) {
            f32x8_t c_upd = f32x8_t{0, 0, 0, 0, 0, 0, 0, 0};
            const int krow = k0 + row_a;
            #pragma unroll
            for (int jt = 0; jt < 2; ++jt) {
                const frag_t kf = load_frag_sw32(&sh_wq.kt[krow][0], jt, krow, hi);
                const frag_t uf = load_frag_sw32(&sh_b.step2.ut[row_b][0], jt, row_b, hi);
                c_upd = Ops::mma(kf, uf, c_upd);
            }
            #pragma unroll
            for (int i = 0; i < 8; ++i) {
                const int sk = k0 + qm * 16 + wmma_d_row(i, hi);
                sh_s[sk][u_col] = fmaf(sh_s[sk][u_col], ge, c_upd[i]);
            }
        }
        lds_barrier();
    }

    // Coalesced float4 store of final sh_s [128, 32] -> ssm_state [nvh, dv, 128].
    #pragma unroll
    for (int lc_off = 0; lc_off < 8; ++lc_off) {
        const int lc = wave * 8 + lc_off;
        float4 sv;
        sv.x = sh_s[s_k][lc];
        sv.y = sh_s[s_k + 1][lc];
        sv.z = sh_s[s_k + 2][lc];
        sv.w = sh_s[s_k + 3][lc];
        *reinterpret_cast<float4*>(
            ssm_state + (static_cast<size_t>(vh) * d_v + v_tile_base + lc) * 128u + s_k) = sv;
    }
#endif
}

// =========================================================================
// Wave 2D-2: Paged-KV LDS FlashAttention-2 (D = 64, 128, 256, 512)
// Eliminates pack_paged_kv kernel & 2x kv_bytes scratch; D=512 computes Q@K^T once.
// =========================================================================

template <int D, bool USE_VT>
static __device__ __forceinline__ void load_paged_kv_to_lds_sw(
    const uint32_t* __restrict__ cache,
    const uint64_t* __restrict__ sh_row_base,
    _Float16* __restrict__ dst_k,
    _Float16* __restrict__ dst_vt,
    int n_threads,
    int kv_q8)
{
    const int tid = static_cast<int>(threadIdx.x);
    if (kv_q8) {
        // 8 threads per 32-element Q8_0 block (each thread loads 1 u32 = 4 int8s).
        constexpr int BLKS_PER_ROW = D / 32;
        constexpr int TOTAL_UNITS = 32 * BLKS_PER_ROW * 8;
        for (int u = tid; u < TOTAL_UNITS; u += n_threads) {
            const int in_blk = u & 7;
            const int blk_glob = u >> 3;
            const int r = blk_glob / BLKS_PER_ROW;
            const int blk = blk_glob % BLKS_PER_ROW;
            const uint64_t row_base = sh_row_base[r];
            _Float16 h0 = static_cast<_Float16>(0.0f);
            _Float16 h1 = static_cast<_Float16>(0.0f);
            _Float16 h2 = static_cast<_Float16>(0.0f);
            _Float16 h3 = static_cast<_Float16>(0.0f);
            if (row_base != ~uint64_t{0}) {
                const size_t sub_off = static_cast<size_t>(row_base) + static_cast<size_t>(blk) * 9u;
                const uint16_t sc_h = static_cast<uint16_t>(cache[sub_off] & 0xFFFFu);
                const float sc = f16_bits_to_f32(sc_h);
                const uint32_t qw = cache[sub_off + 1u + static_cast<size_t>(in_blk)];
                h0 = static_cast<_Float16>(sc * static_cast<float>(static_cast<int8_t>(qw & 0xFFu)));
                h1 = static_cast<_Float16>(sc * static_cast<float>(static_cast<int8_t>((qw >> 8) & 0xFFu)));
                h2 = static_cast<_Float16>(sc * static_cast<float>(static_cast<int8_t>((qw >> 16) & 0xFFu)));
                h3 = static_cast<_Float16>(sc * static_cast<float>(static_cast<int8_t>((qw >> 24) & 0xFFu)));
            }
            const int d0 = blk * 32 + in_blk * 4;
            if (!USE_VT) {
                const int dt = d0 >> 4;
                const int in16 = d0 & 15;
                const int col_sw = ((dt ^ (r & 3)) << 4) + in16;
                _Float16 h[4] = {h0, h1, h2, h3};
                *reinterpret_cast<uint2*>(dst_k + r * D + col_sw) = *reinterpret_cast<const uint2*>(h);
            } else {
                dst_vt[d0 * 32 + (r ^ ((d0 & 3) << 3))] = h0;
                dst_vt[(d0 + 1) * 32 + (r ^ (((d0 + 1) & 3) << 3))] = h1;
                dst_vt[(d0 + 2) * 32 + (r ^ (((d0 + 2) & 3) << 3))] = h2;
                dst_vt[(d0 + 3) * 32 + (r ^ (((d0 + 3) & 3) << 3))] = h3;
            }
        }
    } else {
        // FP16 KV: 8 halfs = 4 u32 = uint4 per unit.
        constexpr int U4_PER_ROW = D / 8;
        constexpr int TOTAL_U4 = 32 * U4_PER_ROW;
        for (int u = tid; u < TOTAL_U4; u += n_threads) {
            const int r = u / U4_PER_ROW;
            const int u4_idx = u % U4_PER_ROW;
            const uint64_t row_base = sh_row_base[r];
            uint4 v = make_uint4(0, 0, 0, 0);
            if (row_base != ~uint64_t{0}) {
                const uint32_t* p = cache + static_cast<size_t>(row_base) + static_cast<size_t>(u4_idx) * 4u;
                v = *reinterpret_cast<const uint4*>(p);
            }
            if (!USE_VT) {
                const int dt = u4_idx >> 1;
                const int half_in_dt = u4_idx & 1;
                const int col_sw = ((dt ^ (r & 3)) << 4) + (half_in_dt << 3);
                *reinterpret_cast<uint4*>(dst_k + r * D + col_sw) = v;
            } else {
                const _Float16* hv = reinterpret_cast<const _Float16*>(&v);
                const int d0 = u4_idx * 8;
                #pragma unroll
                for (int i = 0; i < 8; ++i) {
                    const int d = d0 + i;
                    dst_vt[d * 32 + (r ^ ((d & 3) << 3))] = hv[i];
                }
            }
        }
    }
}

template <int D, bool SPLIT_KV_LDS>
struct PagedKvLds {
    _Float16 k[32][D];
    _Float16 vt[D][32];
    __device__ __forceinline__ _Float16* k_ptr() { return &k[0][0]; }
    __device__ __forceinline__ _Float16* vt_ptr() { return &vt[0][0]; }
};

template <int D>
struct PagedKvLds<D, false> {
    union {
        _Float16 k[32][D];
        _Float16 vt[D][32];
    } u;
    __device__ __forceinline__ _Float16* k_ptr() { return &u.k[0][0]; }
    __device__ __forceinline__ _Float16* vt_ptr() { return &u.vt[0][0]; }
};

template <int D, bool SPLIT_KV_LDS>
static __device__ __forceinline__ void causal_flash_attn_paged_impl(
    const _Float16* __restrict__ Qp,
    const uint32_t* __restrict__ block_table,
    const uint32_t* __restrict__ k_cache,
    const uint32_t* __restrict__ v_cache,
    const float* __restrict__ sinks,
    float* __restrict__ Out,
    int m_q, int t_min, int max_kv, int nq_pad,
    int n_heads, int n_kv_heads, int block_size, int row_stride_u32,
    int pos_start, int window_size, int has_sinks, int kv_q8, float scale)
{
#if DUBU_HAS_WMMA
    using Ops = WmmaOps<_Float16>;
    using frag_t = typename Ops::frag_t;

    constexpr int DT = D / 16;
    constexpr int TILES = 2; // BC = 32
    constexpr float LOG2E = 1.4426950408889634f;

    __shared__ PagedKvLds<D, SPLIT_KV_LDS> sh_kv __attribute__((aligned(16)));
    __shared__ uint64_t sh_row_base[32];

    const int tid = static_cast<int>(threadIdx.x);
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int l16 = lane & 15;
    const int hi = lane >> 4;
    const int k_sub = wmma_k_offset(hi);
    const int q_tile = static_cast<int>(blockIdx.x) * 4 + warp;
    const int nq_tiles = nq_pad / 16;
    const bool warp_active = (q_tile < nq_tiles);

    const int row = q_tile * 16 + l16;
    const int row_abs = pos_start + row;
    const int tile_first_abs = pos_start + q_tile * 16;
    const int tile_last_abs = tile_first_abs + 15;
    const int tile_min_key = (window_size > 0 && tile_first_abs + 1 > window_size)
        ? (tile_first_abs + 1 - window_size)
        : 0;

    // Workgroup-uniform loop bounds so every warp hits every lds_barrier().
    const int wg_first_q = static_cast<int>(blockIdx.x) * 64;
    const int wg_last_q = min(wg_first_q + 63, m_q - 1);
    const int wg_last_abs = pos_start + wg_last_q;
    const int wg_first_abs = pos_start + wg_first_q;
    const int wg_base_limit = min(wg_last_abs + 1, max_kv) - t_min;
    const int wg_min_key = (window_size > 0 && wg_first_abs + 1 > window_size)
        ? (wg_first_abs + 1 - window_size)
        : 0;

    const int h = static_cast<int>(blockIdx.y);
    const int kv_h = h / (n_heads / n_kv_heads);
    const float scale_log2 = scale * LOG2E;

    f32x8_t out[DT];
    #pragma unroll
    for (int d = 0; d < DT; ++d) {
        out[d] = f32x8_t{0, 0, 0, 0, 0, 0, 0, 0};
    }
    const _Float16* q_base = warp_active
        ? (Qp + (static_cast<size_t>(h * nq_tiles + q_tile) * DT) * 256u + l16 * 16 + k_sub)
        : Qp;

    float maximum = has_sinks ? (sinks[h] * LOG2E) : -1.0e30f;
    float sum = has_sinks ? 1.0f : 0.0f;

    _Float16* sh_k_ptr = sh_kv.k_ptr();
    _Float16* sh_vt_ptr = sh_kv.vt_ptr();

    for (int base = 0; base < wg_base_limit; base += 32) {
        if (window_size > 0 && (t_min + base + 32) <= wg_min_key) {
            continue;
        }
        if (tid < 32) {
            const int kv_pos = t_min + base + tid;
            if (kv_pos < max_kv) {
                const int blk_idx = kv_pos / block_size;
                const int slot = kv_pos % block_size;
                const uint64_t phys_blk = static_cast<uint64_t>(block_table[blk_idx]);
                sh_row_base[tid] = ((phys_blk * static_cast<uint64_t>(block_size) + static_cast<uint64_t>(slot))
                    * static_cast<uint64_t>(n_kv_heads) + static_cast<uint64_t>(kv_h))
                    * static_cast<uint64_t>(row_stride_u32);
            } else {
                sh_row_base[tid] = ~uint64_t{0};
            }
        }
        lds_barrier();

        load_paged_kv_to_lds_sw<D, false>(k_cache, sh_row_base, sh_k_ptr, nullptr, 128, kv_q8);
        if (SPLIT_KV_LDS) {
            load_paged_kv_to_lds_sw<D, true>(v_cache, sh_row_base, nullptr, sh_vt_ptr, 128, kv_q8);
        }
        lds_barrier();

        const bool warp_work = warp_active
            && (t_min + base < tile_last_abs + 1)
            && (window_size == 0 || (t_min + base + 32) > tile_min_key);

        float rescale = 1.0f;
        frag_t pf[TILES];
        float tile_sum = 0.0f;

        if (warp_work) {
            f32x8_t scores[TILES];
            #pragma unroll
            for (int t = 0; t < TILES; ++t) {
                scores[t] = f32x8_t{0, 0, 0, 0, 0, 0, 0, 0};
            }
            #pragma clang loop unroll(disable)
            for (int dt = 0; dt < DT; ++dt) {
                const frag_t qf = Ops::load_frag(q_base + dt * 256);
                #pragma unroll
                for (int t = 0; t < TILES; ++t) {
                    const int k_row = t * 16 + l16;
                    const frag_t kf = Ops::load_frag(sh_k_ptr + k_row * D + ((dt ^ (k_row & 3)) << 4) + k_sub);
                    scores[t] = Ops::mma(kf, qf, scores[t]);
                }
            }

            const bool need_mask = (t_min + base + 32 > tile_first_abs + 1)
                || (t_min + base + 32 > max_kv)
                || (window_size > 0 && t_min + base < tile_first_abs + 17 - window_size);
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

            float peak = -1.0e30f;
            #pragma unroll
            for (int t = 0; t < TILES; ++t) {
                #pragma unroll
                for (int i = 0; i < 8; ++i) {
                    peak = fmaxf(peak, scores[t][i]);
                }
            }
            peak *= scale_log2;
            peak = fmaxf(peak, __shfl_xor(peak, 16, 32));
            const float old_max = maximum;
            const float next_max = fmaxf(old_max, peak);
            rescale = (old_max > -1.0e29f) ? fast_exp2(old_max - next_max) : 0.0f;
            maximum = next_max;
            const bool m_ok = (maximum > -1.0e29f);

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
#if DUBU_WMMA_GFX12
                #pragma unroll
                for (int i = 0; i < 8; ++i) {
                    pf[t][i] = static_cast<_Float16>(vals[i]);
                }
#else
                #pragma unroll
                for (int i = 0; i < 8; ++i) {
                    const float peer = __shfl_xor(vals[i], 16, 32);
                    pf[t][2 * i] = static_cast<_Float16>(hi ? peer : vals[i]);
                    pf[t][2 * i + 1] = static_cast<_Float16>(hi ? vals[i] : peer);
                }
#endif
            }
        }

        if (!SPLIT_KV_LDS) {
            lds_barrier();
            load_paged_kv_to_lds_sw<D, true>(v_cache, sh_row_base, nullptr, sh_vt_ptr, 128, kv_q8);
            lds_barrier();
        }

        if (warp_work) {
            #pragma unroll
            for (int d = 0; d < DT; ++d) {
                out[d] *= rescale;
            }
            #pragma unroll
            for (int t = 0; t < TILES; ++t) {
                #pragma unroll
                for (int d = 0; d < DT; ++d) {
                    const int d_row = d * 16 + l16;
                    const frag_t vf = load_frag_sw32(sh_vt_ptr + d_row * 32, t, d_row, hi);
                    out[d] = Ops::mma(vf, pf[t], out[d]);
                }
            }
            sum = sum * rescale + tile_sum;
        }
        lds_barrier();
    }

    if (warp_active) {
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
    }
#endif
}

// D=512 split-D paged-KV FlashAttention: 8 warps = 4 Q-tiles x 2 D-halves, grid.z=1.
// Computes Q@K^T ONCE per KV tile (half the work vs old grid.z=2 kernel).
extern "C" __global__ void __launch_bounds__(256)
causal_flash_attn_paged_wmma_d512(
    const _Float16* __restrict__ Qp,
    const uint32_t* __restrict__ block_table,
    const uint32_t* __restrict__ k_cache,
    const uint32_t* __restrict__ v_cache,
    const float* __restrict__ sinks,
    float* __restrict__ Out,
    int m_q, int t_min, int max_kv, int nq_pad,
    int n_heads, int n_kv_heads, int block_size, int row_stride_u32,
    int pos_start, int window_size, int has_sinks, int kv_q8, float scale)
{
#if DUBU_HAS_WMMA
    using Ops = WmmaOps<_Float16>;
    using frag_t = typename Ops::frag_t;

    constexpr int D = 512;
    constexpr int DT = 32;
    constexpr int DT_HALF = 16;
    constexpr int TILES = 2; // BC = 32
    constexpr float LOG2E = 1.4426950408889634f;

    __shared__ union {
        _Float16 k[32][512];
        _Float16 vt[512][32];
        float sc[2][4][2][256]; // [d_half][q_slot][tile][i*32+lane] = 16 KiB
    } sh_buf __attribute__((aligned(16)));
    __shared__ uint64_t sh_row_base[32];

    const int tid = static_cast<int>(threadIdx.x);
    const int warp = tid >> 5;
    const int q_slot = warp & 3;
    const int d_half = warp >> 2;
    const int d_tile_base = d_half * DT_HALF;
    const int lane = tid & 31;
    const int l16 = lane & 15;
    const int hi = lane >> 4;
    const int k_sub = wmma_k_offset(hi);
    const int q_tile = static_cast<int>(blockIdx.x) * 4 + q_slot;
    const int nq_tiles = nq_pad / 16;
    const bool warp_active = (q_tile < nq_tiles);

    const int row = q_tile * 16 + l16;
    const int row_abs = pos_start + row;
    const int tile_first_abs = pos_start + q_tile * 16;
    const int tile_last_abs = tile_first_abs + 15;
    const int tile_min_key = (window_size > 0 && tile_first_abs + 1 > window_size)
        ? (tile_first_abs + 1 - window_size)
        : 0;

    const int wg_first_q = static_cast<int>(blockIdx.x) * 64;
    const int wg_last_q = min(wg_first_q + 63, m_q - 1);
    const int wg_last_abs = pos_start + wg_last_q;
    const int wg_first_abs = pos_start + wg_first_q;
    const int wg_base_limit = min(wg_last_abs + 1, max_kv) - t_min;
    const int wg_min_key = (window_size > 0 && wg_first_abs + 1 > window_size)
        ? (wg_first_abs + 1 - window_size)
        : 0;

    const int h = static_cast<int>(blockIdx.y);
    const int kv_h = h / (n_heads / n_kv_heads);
    const float scale_log2 = scale * LOG2E;

    f32x8_t out[DT_HALF];
    #pragma unroll
    for (int d = 0; d < DT_HALF; ++d) {
        out[d] = f32x8_t{0, 0, 0, 0, 0, 0, 0, 0};
    }
    const _Float16* q_base = warp_active
        ? (Qp + (static_cast<size_t>(h * nq_tiles + q_tile) * DT + d_tile_base) * 256u + l16 * 16 + k_sub)
        : Qp;

    float maximum = has_sinks ? (sinks[h] * LOG2E) : -1.0e30f;
    float sum = has_sinks ? 1.0f : 0.0f;

    for (int base = 0; base < wg_base_limit; base += 32) {
        if (window_size > 0 && (t_min + base + 32) <= wg_min_key) {
            continue;
        }
        if (tid < 32) {
            const int kv_pos = t_min + base + tid;
            if (kv_pos < max_kv) {
                const int blk_idx = kv_pos / block_size;
                const int slot = kv_pos % block_size;
                const uint64_t phys_blk = static_cast<uint64_t>(block_table[blk_idx]);
                sh_row_base[tid] = ((phys_blk * static_cast<uint64_t>(block_size) + static_cast<uint64_t>(slot))
                    * static_cast<uint64_t>(n_kv_heads) + static_cast<uint64_t>(kv_h))
                    * static_cast<uint64_t>(row_stride_u32);
            } else {
                sh_row_base[tid] = ~uint64_t{0};
            }
        }
        lds_barrier();

        // Step 1: Load K[32][512] cooperatively across all 8 warps.
        load_paged_kv_to_lds_sw<D, false>(k_cache, sh_row_base, &sh_buf.k[0][0], nullptr, 256, kv_q8);
        lds_barrier();

        const bool warp_work = warp_active
            && (t_min + base < tile_last_abs + 1)
            && (window_size == 0 || (t_min + base + 32) > tile_min_key);

        // Step 2: Each D-half computes its half of Q@K^T.
        f32x8_t scores[TILES];
        #pragma unroll
        for (int t = 0; t < TILES; ++t) {
            scores[t] = f32x8_t{0, 0, 0, 0, 0, 0, 0, 0};
        }
        if (warp_work) {
            #pragma clang loop unroll(disable)
            for (int dt = 0; dt < DT_HALF; ++dt) {
                const int d_abs = d_tile_base + dt;
                const frag_t qf = Ops::load_frag(q_base + dt * 256);
                #pragma unroll
                for (int t = 0; t < TILES; ++t) {
                    const int k_row = t * 16 + l16;
                    const frag_t kf = Ops::load_frag(&sh_buf.k[k_row][((d_abs ^ (k_row & 3)) << 4) + k_sub]);
                    scores[t] = Ops::mma(kf, qf, scores[t]);
                }
            }
        }
        lds_barrier();

        // Step 3: Combine both D-halves via sh_buf.sc (reuses sh_buf after K is done).
        if (warp_work) {
            #pragma unroll
            for (int t = 0; t < TILES; ++t) {
                #pragma unroll
                for (int i = 0; i < 8; ++i) {
                    sh_buf.sc[d_half][q_slot][t][i * 32 + lane] = scores[t][i];
                }
            }
        }
        lds_barrier();

        float rescale = 1.0f;
        frag_t pf[TILES];
        float tile_sum = 0.0f;
        if (warp_work) {
            #pragma unroll
            for (int t = 0; t < TILES; ++t) {
                #pragma unroll
                for (int i = 0; i < 8; ++i) {
                    scores[t][i] = sh_buf.sc[0][q_slot][t][i * 32 + lane]
                        + sh_buf.sc[1][q_slot][t][i * 32 + lane];
                }
            }
            const bool need_mask = (t_min + base + 32 > tile_first_abs + 1)
                || (t_min + base + 32 > max_kv)
                || (window_size > 0 && t_min + base < tile_first_abs + 17 - window_size);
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
            float peak = -1.0e30f;
            #pragma unroll
            for (int t = 0; t < TILES; ++t) {
                #pragma unroll
                for (int i = 0; i < 8; ++i) {
                    peak = fmaxf(peak, scores[t][i]);
                }
            }
            peak *= scale_log2;
            peak = fmaxf(peak, __shfl_xor(peak, 16, 32));
            const float old_max = maximum;
            const float next_max = fmaxf(old_max, peak);
            rescale = (old_max > -1.0e29f) ? fast_exp2(old_max - next_max) : 0.0f;
            maximum = next_max;
            const bool m_ok = (maximum > -1.0e29f);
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
#if DUBU_WMMA_GFX12
                #pragma unroll
                for (int i = 0; i < 8; ++i) {
                    pf[t][i] = static_cast<_Float16>(vals[i]);
                }
#else
                #pragma unroll
                for (int i = 0; i < 8; ++i) {
                    const float peer = __shfl_xor(vals[i], 16, 32);
                    pf[t][2 * i] = static_cast<_Float16>(hi ? peer : vals[i]);
                    pf[t][2 * i + 1] = static_cast<_Float16>(hi ? vals[i] : peer);
                }
#endif
            }
        }
        lds_barrier();

        // Step 4: Load V^T[512][32] cooperatively and accumulate own D-half.
        load_paged_kv_to_lds_sw<D, true>(v_cache, sh_row_base, nullptr, &sh_buf.vt[0][0], 256, kv_q8);
        lds_barrier();

        if (warp_work) {
            #pragma unroll
            for (int d = 0; d < DT_HALF; ++d) {
                out[d] *= rescale;
            }
            #pragma unroll
            for (int t = 0; t < TILES; ++t) {
                #pragma unroll
                for (int d = 0; d < DT_HALF; ++d) {
                    const int d_row = (d_tile_base + d) * 16 + l16;
                    const frag_t vf = load_frag_sw32(&sh_buf.vt[d_row][0], t, d_row, hi);
                    out[d] = Ops::mma(vf, pf[t], out[d]);
                }
            }
            sum = sum * rescale + tile_sum;
        }
        lds_barrier();
    }

    if (warp_active) {
        sum += __shfl_xor(sum, 16, 32);
        if (row < m_q) {
            const float inv = (sum > 0.0f) ? (1.0f / sum) : 0.0f;
            float* dst = Out + (static_cast<int64_t>(row) * n_heads + h) * D + d_tile_base * 16;
            #pragma unroll
            for (int d = 0; d < DT_HALF; ++d) {
                #pragma unroll
                for (int i = 0; i < 8; ++i) {
                    dst[d * 16 + wmma_d_row(i, hi)] = out[d][i] * inv;
                }
            }
        }
    }
#endif
}

extern "C" __global__ void __launch_bounds__(128)
causal_flash_attn_paged_wmma_d64(
    const _Float16* Qp, const uint32_t* block_table, const uint32_t* k_cache, const uint32_t* v_cache,
    const float* sinks, float* Out,
    int m_q, int t_min, int max_kv, int nq_pad, int n_heads, int n_kv_heads,
    int block_size, int row_stride_u32, int pos_start, int window_size, int has_sinks, int kv_q8, float scale)
{
    causal_flash_attn_paged_impl<64, true>(Qp, block_table, k_cache, v_cache, sinks, Out, m_q, t_min, max_kv, nq_pad, n_heads, n_kv_heads, block_size, row_stride_u32, pos_start, window_size, has_sinks, kv_q8, scale);
}

extern "C" __global__ void __launch_bounds__(128)
causal_flash_attn_paged_wmma_d128(
    const _Float16* Qp, const uint32_t* block_table, const uint32_t* k_cache, const uint32_t* v_cache,
    const float* sinks, float* Out,
    int m_q, int t_min, int max_kv, int nq_pad, int n_heads, int n_kv_heads,
    int block_size, int row_stride_u32, int pos_start, int window_size, int has_sinks, int kv_q8, float scale)
{
    causal_flash_attn_paged_impl<128, true>(Qp, block_table, k_cache, v_cache, sinks, Out, m_q, t_min, max_kv, nq_pad, n_heads, n_kv_heads, block_size, row_stride_u32, pos_start, window_size, has_sinks, kv_q8, scale);
}

extern "C" __global__ void __launch_bounds__(128)
causal_flash_attn_paged_wmma_d256(
    const _Float16* Qp, const uint32_t* block_table, const uint32_t* k_cache, const uint32_t* v_cache,
    const float* sinks, float* Out,
    int m_q, int t_min, int max_kv, int nq_pad, int n_heads, int n_kv_heads,
    int block_size, int row_stride_u32, int pos_start, int window_size, int has_sinks, int kv_q8, float scale)
{
    causal_flash_attn_paged_impl<256, false>(Qp, block_table, k_cache, v_cache, sinks, Out, m_q, t_min, max_kv, nq_pad, n_heads, n_kv_heads, block_size, row_stride_u32, pos_start, window_size, has_sinks, kv_q8, scale);
}

// ---------------------------------------------------------------------------
// Qwen4 MoE prefill "expert super-tile" kernels (exp-2).
// Metadata: super-tile records are 68 u32 = [expert, cnt, (tok, slot)*32, 0, 0];
// legacy tile16 records are 34 u32 = [expert, cnt, (tok, slot)*16].
// Stage 1/2 use N=128 per CTA (8 warps x 1 N16 block), BK=64, LDK=72 f16:
//   sA[32][72] (4,608 B) + sB[128][72] (18,432 B) = 23,040 B -> 2 WGs/CU.
// Grid is flattened 1D: bid = blockIdx.x; nb = bid % nb_blocks; tile = bid / nb_blocks.
// ---------------------------------------------------------------------------
static __device__ __forceinline__ float st_swiglu_val(float g, float u) {
    return (g / (1.0f + exp(-g))) * u;
}

static __device__ __forceinline__ float st_fwht32_lane(float v, uint32_t lane) {
    float p1 = __shfl_xor(v, 1, 32);
    v = (lane & 1u) ? (p1 - v) : (v + p1);
    float p2 = __shfl_xor(v, 2, 32);
    v = (lane & 2u) ? (p2 - v) : (v + p2);
    float p4 = __shfl_xor(v, 4, 32);
    v = (lane & 4u) ? (p4 - v) : (v + p4);
    float p8 = __shfl_xor(v, 8, 32);
    v = (lane & 8u) ? (p8 - v) : (v + p8);
    float p16 = __shfl_xor(v, 16, 32);
    v = (lane & 16u) ? (p16 - v) : (v + p16);
    return v * 0.1767767f;
}

static __device__ __forceinline__ void st_dequant_uprog24_blk32_regs(
    uint32_t ph0, uint32_t ph1, uint32_t pl0, uint32_t pl1, float s, uint4 out[4])
{
    const uint32_t ph_a[2] = {ph0, ph1};
    const uint32_t pl_a[2] = {pl0, pl1};
#pragma unroll
    for (int hf = 0; hf < 2; ++hf) {
        uint32_t ph = ph_a[hf];
        uint32_t pl = pl_a[hf];
        _Float16 h0[8], h1[8];
#pragma unroll
        for (int i = 0; i < 8; ++i) {
            const uint32_t q = ((ph & 3u) << 2) | (pl & 3u);
            h0[i] = static_cast<_Float16>(s * (static_cast<float>(q) - 7.5f));
            ph >>= 2;
            pl >>= 2;
        }
#pragma unroll
        for (int i = 0; i < 8; ++i) {
            const uint32_t q = ((ph & 3u) << 2) | (pl & 3u);
            h1[i] = static_cast<_Float16>(s * (static_cast<float>(q) - 7.5f));
            ph >>= 2;
            pl >>= 2;
        }
        out[hf * 2 + 0] = *reinterpret_cast<const uint4*>(h0);
        out[hf * 2 + 1] = *reinterpret_cast<const uint4*>(h1);
    }
}

// Single-CTA O(n_slots + n_experts) builder: histogram -> scan -> shared-atomic scatter.
// Writes both super-tile (68-stride) and legacy tile16 (34-stride) metadata + counts.
extern "C" __global__ void __launch_bounds__(256)
moe_supertile_build_kernel(
    const uint32_t* __restrict__ top_idx,
    uint32_t* __restrict__ super_meta,
    uint32_t* __restrict__ super_count,
    uint32_t* __restrict__ legacy_meta,
    uint32_t* __restrict__ legacy_count,
    int n_slots, int k_used, int n_experts)
{
    __shared__ uint32_t sh_cnt[512];
    __shared__ uint32_t sh_off_s[512];
    __shared__ uint32_t sh_cur_s[512];
    __shared__ uint32_t sh_off16[512];
    __shared__ uint32_t sh_cur16[512];
    const int tid = static_cast<int>(threadIdx.x);
    sh_cnt[tid] = 0u;
    sh_cnt[tid + 256] = 0u;
    __syncthreads();
    for (int g = tid; g < n_slots; g += 256) {
        const uint32_t e = top_idx[g];
        if (e < 512u) atomicAdd(&sh_cnt[e], 1u);
    }
    __syncthreads();
    if (tid == 0) {
        uint32_t acc_s = 0u;
        uint32_t acc16 = 0u;
        for (int e = 0; e < n_experts; ++e) {
            const uint32_t c = sh_cnt[e];
            sh_off_s[e] = acc_s;
            sh_off16[e] = acc16;
            sh_cur_s[e] = 0u;
            sh_cur16[e] = 0u;
            const uint32_t ns = (c + 31u) >> 5;
            for (uint32_t j = 0; j < ns; ++j) {
                uint32_t cnt = c - j * 32u;
                if (cnt > 32u) cnt = 32u;
                const uint32_t tm = (acc_s + j) * 68u;
                super_meta[tm] = static_cast<uint32_t>(e);
                super_meta[tm + 1u] = cnt;
            }
            acc_s += ns;
            const uint32_t nt = (c + 15u) >> 4;
            for (uint32_t j = 0; j < nt; ++j) {
                uint32_t cnt = c - j * 16u;
                if (cnt > 16u) cnt = 16u;
                const uint32_t tm = (acc16 + j) * 34u;
                legacy_meta[tm] = static_cast<uint32_t>(e);
                legacy_meta[tm + 1u] = cnt;
            }
            acc16 += nt;
        }
        super_count[0] = acc_s;
        legacy_count[0] = acc16;
    }
    __syncthreads();
    for (int g = tid; g < n_slots; g += 256) {
        const uint32_t e = top_idx[g];
        if (e < static_cast<uint32_t>(n_experts)) {
            const uint32_t tok = static_cast<uint32_t>(g / k_used);
            const uint32_t slot = static_cast<uint32_t>(g % k_used);
            const uint32_t ps = atomicAdd(&sh_cur_s[e], 1u);
            const uint32_t ts = sh_off_s[e] + (ps >> 5);
            const uint32_t ws = ts * 68u + 2u + (ps & 31u) * 2u;
            super_meta[ws] = tok;
            super_meta[ws + 1u] = slot;
            const uint32_t p16 = atomicAdd(&sh_cur16[e], 1u);
            const uint32_t t16 = sh_off16[e] + (p16 >> 4);
            const uint32_t w16 = t16 * 34u + 2u + (p16 & 15u) * 2u;
            legacy_meta[w16] = tok;
            legacy_meta[w16 + 1u] = slot;
        }
    }
}

// Stage 1: gate + up + SwiGLU + fused FWHT-32, DQ4 (UProg24), qwen4 geometry.
// N=64 per CTA (grid.x = d_ff/64 = 8), fused single-phase sB[128][72] (gate rows 0..63,
// up rows 64..127) + sA[32][72] = 23,040 B, 2 barriers per K64 chunk, flattened 1D grid.
// Two partial accumulators per output reproduce the legacy tile16 split-K2 summation
// order exactly: even K64 chunks -> partial 0, odd chunks -> partial 1, summed once in
// the epilogue (`acc[0] + acc[1]`).
extern "C" __global__ void __launch_bounds__(256, 2)
moe_supertile_stage1_uprog24_wmma(
    const uint32_t* __restrict__ gate_hi,
    const uint32_t* __restrict__ gate_lo,
    const uint32_t* __restrict__ gate_sc,
    const uint32_t* __restrict__ up_hi,
    const uint32_t* __restrict__ up_lo,
    const uint32_t* __restrict__ up_sc,
    const float* __restrict__ x_rot,
    const uint32_t* __restrict__ super_meta,
    const uint32_t* __restrict__ tile_count,
    float* __restrict__ act_out,
    int d_ff, int h, int k_used, int nb_blocks,
    uint32_t gu_bp_stride_u32, uint32_t gu_sc_stride_u32)
{
    using Ops = WmmaOps<_Float16>;
    using frag_t = typename Ops::frag_t;
    constexpr int BK = 64, LDK = BK + 8, BN = 64;
    __shared__ _Float16 sA[32][LDK] __attribute__((aligned(16)));
    __shared__ _Float16 sB[2 * BN][LDK] __attribute__((aligned(16)));

    const int bid = static_cast<int>(blockIdx.x);
    const int nb = bid % nb_blocks;
    const int tile = bid / nb_blocks;
    if (tile >= static_cast<int>(tile_count[0])) return;
    const int r_base = nb * BN;

    const int tid = static_cast<int>(threadIdx.x);
    const int lane = tid & 31;
    const int wave = tid >> 5;
    const int l16 = lane & 15;
    const int hi = lane >> 4;
    const int k_sub = wmma_k_offset(hi);
    const int wn = wave & 3;
    const int sub = wave >> 2;   // warps 0..3 -> subtile 0, 4..7 -> subtile 1

    const int tm = tile * 68;
    const int exp_id = static_cast<int>(super_meta[tm]);
    const int cnt = static_cast<int>(super_meta[tm + 1]);
    const int n_sub = (cnt > 16) ? 2 : 1;
    const bool sub_active = sub < n_sub;

    const int h_u = h;
    const int bpr = h_u >> 5;
    const uint32_t bp_base = static_cast<uint32_t>(exp_id) * gu_bp_stride_u32;
    const uint32_t sc_base = static_cast<uint32_t>(exp_id) * gu_sc_stride_u32;

    const int xr = tid >> 3;
    const int xq = tid & 7;
    const bool x_valid = xr < cnt;
    // x_rot has `batch` rows (one per token): index by token only, matching legacy stage 1.
    const int x_sl = x_valid
        ? static_cast<int>(super_meta[tm + 2 + xr * 2])
        : 0;

    // Weight loader: tid 0..127 -> gate rows, tid 128..255 -> up rows (1 block32/thread).
    const bool is_up = tid >= 128;
    const int t2 = tid & 127;
    const int wr = t2 >> 1;      // 0..63
    const int bh = t2 & 1;       // block within BK
    const int g_row = r_base + wr;
    const bool r_valid = g_row < d_ff;
    const int rq = g_row >> 2;
    const uint32_t s_sh = static_cast<uint32_t>((g_row & 3) * 8);
    const uint32_t row_bp_base = bp_base + static_cast<uint32_t>(g_row * bpr * 2);
    const uint32_t row_sc_base = sc_base + static_cast<uint32_t>(rq * bpr);
    const uint32_t* my_hi = is_up ? up_hi : gate_hi;
    const uint32_t* my_lo = is_up ? up_lo : gate_lo;
    const uint32_t* my_sc = is_up ? up_sc : gate_sc;

    f32x8_t acc_g[2] = {f32x8_t{0, 0, 0, 0, 0, 0, 0, 0}, f32x8_t{0, 0, 0, 0, 0, 0, 0, 0}};
    f32x8_t acc_u[2] = {f32x8_t{0, 0, 0, 0, 0, 0, 0, 0}, f32x8_t{0, 0, 0, 0, 0, 0, 0, 0}};
    uint4 x_reg;
    uint4 w_reg[4];

    auto load_x = [&](int k0) {
        if (x_valid) {
            x_reg = ld_f32_8_to_f16_u4(x_rot + static_cast<size_t>(x_sl) * h_u + k0 + 8 * xq);
        } else {
            x_reg = make_uint4(0, 0, 0, 0);
        }
    };
    auto store_x = [&]() {
        *reinterpret_cast<uint4*>(&sA[xr][8 * xq]) = x_reg;
    };
    auto load_w = [&](int k0) {
        if (r_valid) {
            const int blk = (k0 >> 5) + bh;
            const uint32_t off = row_bp_base + static_cast<uint32_t>(blk * 2);
            const uint2 ph = *reinterpret_cast<const uint2*>(my_hi + off);
            const uint2 pl = *reinterpret_cast<const uint2*>(my_lo + off);
            const float s = unpack_ue5m3_f32(my_sc[row_sc_base + blk] >> s_sh);
            st_dequant_uprog24_blk32_regs(ph.x, ph.y, pl.x, pl.y, s, w_reg);
        } else {
            w_reg[0] = w_reg[1] = w_reg[2] = w_reg[3] = make_uint4(0, 0, 0, 0);
        }
    };
    auto store_w = [&]() {
        const int w_off = bh * 32;
        const int dst_row = (is_up ? BN : 0) + wr;
        *reinterpret_cast<uint4*>(&sB[dst_row][w_off + 0]) = w_reg[0];
        *reinterpret_cast<uint4*>(&sB[dst_row][w_off + 8]) = w_reg[1];
        *reinterpret_cast<uint4*>(&sB[dst_row][w_off + 16]) = w_reg[2];
        *reinterpret_cast<uint4*>(&sB[dst_row][w_off + 24]) = w_reg[3];
    };

    load_x(0);
    load_w(0);
    store_x();
    store_w();
    lds_barrier();

    const int a_row = sub * 16 + l16;
    const int b_row = 16 * wn + l16;

    for (int k0 = 0; k0 < h_u; k0 += BK) {
        const bool more = (k0 + BK) < h_u;
        if (more) {
            load_x(k0 + BK);
            load_w(k0 + BK);
        }
        if (sub_active) {
            const int par = (k0 >> 6) & 1;
            if (par == 0) {
#pragma unroll 1
                for (int ks = 0; ks < BK; ks += 16) {
                    const frag_t a = Ops::load_frag(&sA[a_row][ks + k_sub]);
                    const frag_t bg = Ops::load_frag(&sB[b_row][ks + k_sub]);
                    const frag_t bu = Ops::load_frag(&sB[BN + b_row][ks + k_sub]);
                    acc_g[0] = Ops::mma(a, bg, acc_g[0]);
                    acc_u[0] = Ops::mma(a, bu, acc_u[0]);
                }
            } else {
#pragma unroll 1
                for (int ks = 0; ks < BK; ks += 16) {
                    const frag_t a = Ops::load_frag(&sA[a_row][ks + k_sub]);
                    const frag_t bg = Ops::load_frag(&sB[b_row][ks + k_sub]);
                    const frag_t bu = Ops::load_frag(&sB[BN + b_row][ks + k_sub]);
                    acc_g[1] = Ops::mma(a, bg, acc_g[1]);
                    acc_u[1] = Ops::mma(a, bu, acc_u[1]);
                }
            }
        }
        if (more) {
            lds_barrier();
            store_x();
            store_w();
            lds_barrier();
        }
    }
    lds_barrier();

    // Epilogue: sB (18,432 B) reused as 32x80 f32 scratch (10,240 B).
    float* sh_epi = reinterpret_cast<float*>(&sB[0][0]);
    const int col_l = 16 * wn + l16;
    if (sub_active) {
#pragma unroll
        for (int e = 0; e < 8; ++e) {
            const int row = 16 * sub + 2 * e + hi;
            if (row < cnt) {
                sh_epi[row * 80 + col_l] =
                    st_swiglu_val(acc_g[0][e] + acc_g[1][e], acc_u[0][e] + acc_u[1][e]);
            }
        }
    }
    lds_barrier();
    // FWHT: 8 warps = 2 col blocks x 4 row groups of 8 rows.
    const int blk32 = wave & 1;
    const int row_grp = wave >> 1;   // 0..3 -> rows row_grp*8 .. +7
    const int out_col = r_base + blk32 * 32 + lane;
    const bool col_ok = out_col < d_ff;
#pragma unroll
    for (int pass = 0; pass < 8; ++pass) {
        const int row = row_grp * 8 + pass;
        if (row < cnt && col_ok) {
            const float v = sh_epi[row * 80 + blk32 * 32 + lane];
            const float rv = st_fwht32_lane(v, static_cast<uint32_t>(lane));
            const int col_sl = static_cast<int>(super_meta[tm + 2 + row * 2]) * k_used
                + static_cast<int>(super_meta[tm + 3 + row * 2]);
            act_out[static_cast<size_t>(col_sl) * d_ff + out_col] = rv;
        }
    }
}


// Stage 2: down_proj DQ4 (UProg24), qwen4 geometry, direct slot_out write.
extern "C" __global__ void __launch_bounds__(256, 2)
moe_supertile_stage2_uprog24_wmma(
    const uint32_t* __restrict__ down_hi,
    const uint32_t* __restrict__ down_lo,
    const uint32_t* __restrict__ down_sc,
    const float* __restrict__ act_rot,
    const uint32_t* __restrict__ super_meta,
    const uint32_t* __restrict__ tile_count,
    float* __restrict__ slot_out,
    int h, int d_ff, int k_used, int nb_blocks,
    uint32_t dn_bp_stride_u32, uint32_t dn_sc_stride_u32)
{
#if DUBU_HAS_WMMA
    using Ops = WmmaOps<_Float16>;
    using frag_t = typename Ops::frag_t;

    constexpr int BK = 64, LDK = BK + 8, BM = 32, BN = 128;
    __shared__ _Float16 sA[BM][LDK] __attribute__((aligned(16)));
    __shared__ _Float16 sB[BN][LDK] __attribute__((aligned(16)));

    const int bid = static_cast<int>(blockIdx.x);
    const int nb = bid % nb_blocks;
    const int tile = bid / nb_blocks;
    if (tile >= static_cast<int>(tile_count[0])) return;
    const int r_base = nb * BN;

    const int tid = static_cast<int>(threadIdx.x);
    const int lane = tid & 31;
    const int wave = tid >> 5;
    const int l16 = lane & 15;
    const int hi = lane >> 4;
    const int k_sub = wmma_k_offset(hi);

    const int tm = tile * 68;
    const int exp_id = static_cast<int>(super_meta[tm]);
    const int cnt = static_cast<int>(super_meta[tm + 1]);
    const int n_sub = (cnt > 16) ? 2 : 1;

    const int bpr = d_ff >> 5;
    const uint32_t bp_base = static_cast<uint32_t>(exp_id) * dn_bp_stride_u32;
    const uint32_t sc_base = static_cast<uint32_t>(exp_id) * dn_sc_stride_u32;

    const int xr = tid >> 3;
    const int xq = tid & 7;
    const bool x_valid = xr < cnt;
    const int x_sl = x_valid
        ? (static_cast<int>(super_meta[tm + 2 + xr * 2]) * k_used
           + static_cast<int>(super_meta[tm + 3 + xr * 2]))
        : 0;

    const int wr = tid >> 1;
    const int bh = tid & 1;
    const int g_row = r_base + wr;
    const bool r_valid = g_row < h;
    const int rq = g_row >> 2;
    const uint32_t s_sh = static_cast<uint32_t>((g_row & 3) * 8);
    const uint32_t row_bp_base = bp_base + static_cast<uint32_t>(g_row * bpr * 2);
    const uint32_t row_sc_base = sc_base + static_cast<uint32_t>(rq * bpr);

    f32x8_t acc[2][2];
#pragma unroll
    for (int s = 0; s < 2; ++s)
#pragma unroll
        for (int p = 0; p < 2; ++p) acc[s][p] = f32x8_t{0, 0, 0, 0, 0, 0, 0, 0};

    uint4 x_reg;
    uint4 w_reg[4];

    auto load_x = [&](int k0) {
        if (x_valid) {
            x_reg = ld_f32_8_to_f16_u4(act_rot + static_cast<size_t>(x_sl) * d_ff + k0 + 8 * xq);
        } else {
            x_reg = make_uint4(0, 0, 0, 0);
        }
    };
    auto store_x = [&]() {
        *reinterpret_cast<uint4*>(&sA[xr][8 * xq]) = x_reg;
    };
    auto load_w = [&](int k0) {
        if (r_valid) {
            const int blk = (k0 >> 5) + bh;
            const uint32_t off = row_bp_base + static_cast<uint32_t>(blk * 2);
            const uint2 ph = *reinterpret_cast<const uint2*>(down_hi + off);
            const uint2 pl = *reinterpret_cast<const uint2*>(down_lo + off);
            const float s = unpack_ue5m3_f32(down_sc[row_sc_base + blk] >> s_sh);
            st_dequant_uprog24_blk32_regs(ph.x, ph.y, pl.x, pl.y, s, w_reg);
        } else {
            w_reg[0] = w_reg[1] = w_reg[2] = w_reg[3] = make_uint4(0, 0, 0, 0);
        }
    };
    auto store_w = [&]() {
        const int w_off = bh * 32;
        *reinterpret_cast<uint4*>(&sB[wr][w_off + 0]) = w_reg[0];
        *reinterpret_cast<uint4*>(&sB[wr][w_off + 8]) = w_reg[1];
        *reinterpret_cast<uint4*>(&sB[wr][w_off + 16]) = w_reg[2];
        *reinterpret_cast<uint4*>(&sB[wr][w_off + 24]) = w_reg[3];
    };

    load_x(0);
    load_w(0);
    store_x();
    store_w();
    lds_barrier();

    const int a_row0 = l16;
    const int a_row1 = 16 + l16;
    const int b_row = 16 * wave + l16;

    for (int k0 = 0; k0 < d_ff; k0 += BK) {
        const bool more = (k0 + BK) < d_ff;
        if (more) {
            load_x(k0 + BK);
            load_w(k0 + BK);
        }
        const int par = (k0 >> 6) & 1;
        if (par == 0) {
#pragma unroll 1
            for (int ks = 0; ks < BK; ks += 16) {
                const frag_t b = Ops::load_frag(&sB[b_row][ks + k_sub]);
                const frag_t a0 = Ops::load_frag(&sA[a_row0][ks + k_sub]);
                acc[0][0] = Ops::mma(a0, b, acc[0][0]);
                if (n_sub > 1) {
                    const frag_t a1 = Ops::load_frag(&sA[a_row1][ks + k_sub]);
                    acc[1][0] = Ops::mma(a1, b, acc[1][0]);
                }
            }
        } else {
#pragma unroll 1
            for (int ks = 0; ks < BK; ks += 16) {
                const frag_t b = Ops::load_frag(&sB[b_row][ks + k_sub]);
                const frag_t a0 = Ops::load_frag(&sA[a_row0][ks + k_sub]);
                acc[0][1] = Ops::mma(a0, b, acc[0][1]);
                if (n_sub > 1) {
                    const frag_t a1 = Ops::load_frag(&sA[a_row1][ks + k_sub]);
                    acc[1][1] = Ops::mma(a1, b, acc[1][1]);
                }
            }
        }
        if (more) {
            lds_barrier();
            store_x();
            store_w();
            lds_barrier();
        }
    }

    const int out_row = r_base + 16 * wave + l16;
    const bool row_ok = out_row < h;
#pragma unroll
    for (int s = 0; s < 2; ++s) {
        if (s < n_sub) {
#pragma unroll
            for (int e = 0; e < 8; ++e) {
                const int tokrow = 16 * s + 2 * e + hi;
                if (tokrow < cnt && row_ok) {
                    const int sl = static_cast<int>(super_meta[tm + 2 + tokrow * 2]) * k_used
                        + static_cast<int>(super_meta[tm + 3 + tokrow * 2]);
                    slot_out[static_cast<size_t>(sl) * h + out_row] =
                        acc[s][0][e] + acc[s][1][e];
                }
            }
        }
    }
#endif
}

// Stage 2: down_proj DQ3 (U3Sliced), row-quad b2/b1 layout, qwen4 geometry.
extern "C" __global__ void __launch_bounds__(256, 2)
moe_supertile_stage2_u3_wmma(
    const uint32_t* __restrict__ down_b2,
    const uint32_t* __restrict__ down_b1,
    const uint32_t* __restrict__ down_sc,
    const float* __restrict__ act_rot,
    const uint32_t* __restrict__ super_meta,
    const uint32_t* __restrict__ tile_count,
    float* __restrict__ slot_out,
    int h, int d_ff, int k_used, int nb_blocks,
    uint32_t dn_b2_u32_stride, uint32_t dn_b1_u32_stride, uint32_t dn_sc_stride_u32)
{
#if DUBU_HAS_WMMA
    using Ops = WmmaOps<_Float16>;
    using frag_t = typename Ops::frag_t;

    constexpr int BK = 64, LDK = BK + 8, BM = 32, BN = 128;
    __shared__ _Float16 sA[BM][LDK] __attribute__((aligned(16)));
    __shared__ _Float16 sB[BN][LDK] __attribute__((aligned(16)));

    const int bid = static_cast<int>(blockIdx.x);
    const int nb = bid % nb_blocks;
    const int tile = bid / nb_blocks;
    if (tile >= static_cast<int>(tile_count[0])) return;
    const int r_base = nb * BN;

    const int tid = static_cast<int>(threadIdx.x);
    const int lane = tid & 31;
    const int wave = tid >> 5;
    const int l16 = lane & 15;
    const int hi = lane >> 4;
    const int k_sub = wmma_k_offset(hi);

    const int tm = tile * 68;
    const int exp_id = static_cast<int>(super_meta[tm]);
    const int cnt = static_cast<int>(super_meta[tm + 1]);
    const int n_sub = (cnt > 16) ? 2 : 1;

    const int bpr = d_ff >> 5;
    const uint32_t b2_base = static_cast<uint32_t>(exp_id) * dn_b2_u32_stride;
    const uint32_t b1_base = static_cast<uint32_t>(exp_id) * dn_b1_u32_stride;
    const uint32_t sc_base = static_cast<uint32_t>(exp_id) * dn_sc_stride_u32;

    const int xr = tid >> 3;
    const int xq = tid & 7;
    const bool x_valid = xr < cnt;
    const int x_sl = x_valid
        ? (static_cast<int>(super_meta[tm + 2 + xr * 2]) * k_used
           + static_cast<int>(super_meta[tm + 3 + xr * 2]))
        : 0;

    const int wr = tid >> 1;
    const int bh = tid & 1;
    const int g_row = r_base + wr;
    const bool r_valid = g_row < h;
    const int rq = g_row >> 2;
    const int r_in_q = g_row & 3;
    const uint32_t s_sh = static_cast<uint32_t>(r_in_q * 8);
    const uint32_t sc_row_base = sc_base + static_cast<uint32_t>(rq * bpr);

    f32x8_t acc[2][2];
#pragma unroll
    for (int s = 0; s < 2; ++s)
#pragma unroll
        for (int p = 0; p < 2; ++p) acc[s][p] = f32x8_t{0, 0, 0, 0, 0, 0, 0, 0};

    uint4 x_reg;
    uint4 w_reg[4];

    auto load_x = [&](int k0) {
        if (x_valid) {
            x_reg = ld_f32_8_to_f16_u4(act_rot + static_cast<size_t>(x_sl) * d_ff + k0 + 8 * xq);
        } else {
            x_reg = make_uint4(0, 0, 0, 0);
        }
    };
    auto store_x = [&]() {
        *reinterpret_cast<uint4*>(&sA[xr][8 * xq]) = x_reg;
    };
    auto load_w = [&](int k0) {
        if (r_valid) {
            const int blk = (k0 >> 5) + bh;
            const int q_blk = rq * bpr + blk;
            const float s = unpack_ue5m3_f32(down_sc[sc_row_base + blk] >> s_sh);
            const float bias = -3.5f * s;
            const uint4 b2v0 = *reinterpret_cast<const uint4*>(
                down_b2 + b2_base + static_cast<uint32_t>(q_blk * 8));
            const uint4 b2v1 = *reinterpret_cast<const uint4*>(
                down_b2 + b2_base + static_cast<uint32_t>(q_blk * 8 + 4));
            const uint4 b1v = *reinterpret_cast<const uint4*>(
                down_b1 + b1_base + static_cast<uint32_t>(q_blk * 4));
            const uint32_t w2_0 = (r_in_q == 0) ? b2v0.x : (r_in_q == 1) ? b2v0.y
                : (r_in_q == 2) ? b2v0.z : b2v0.w;
            const uint32_t w2_1 = (r_in_q == 0) ? b2v1.x : (r_in_q == 1) ? b2v1.y
                : (r_in_q == 2) ? b2v1.z : b2v1.w;
            const uint32_t w1 = (r_in_q == 0) ? b1v.x : (r_in_q == 1) ? b1v.y
                : (r_in_q == 2) ? b1v.z : b1v.w;
            _Float16 hres[32];
            const uint32_t w2a[2] = {w2_0, w2_1};
#pragma unroll
            for (int hf = 0; hf < 2; ++hf) {
                uint32_t w2 = w2a[hf];
                uint32_t w1h = w1 >> (hf * 16);
#pragma unroll
                for (int i = 0; i < 16; ++i) {
                    const uint32_t u = ((w2 & 3u) << 1) | (w1h & 1u);
                    hres[hf * 16 + i] = static_cast<_Float16>(fmaf(static_cast<float>(u), s, bias));
                    w2 >>= 2;
                    w1h >>= 1;
                }
            }
            w_reg[0] = *reinterpret_cast<const uint4*>(&hres[0]);
            w_reg[1] = *reinterpret_cast<const uint4*>(&hres[8]);
            w_reg[2] = *reinterpret_cast<const uint4*>(&hres[16]);
            w_reg[3] = *reinterpret_cast<const uint4*>(&hres[24]);
        } else {
            w_reg[0] = w_reg[1] = w_reg[2] = w_reg[3] = make_uint4(0, 0, 0, 0);
        }
    };
    auto store_w = [&]() {
        const int w_off = bh * 32;
        *reinterpret_cast<uint4*>(&sB[wr][w_off + 0]) = w_reg[0];
        *reinterpret_cast<uint4*>(&sB[wr][w_off + 8]) = w_reg[1];
        *reinterpret_cast<uint4*>(&sB[wr][w_off + 16]) = w_reg[2];
        *reinterpret_cast<uint4*>(&sB[wr][w_off + 24]) = w_reg[3];
    };

    load_x(0);
    load_w(0);
    store_x();
    store_w();
    lds_barrier();

    const int a_row0 = l16;
    const int a_row1 = 16 + l16;
    const int b_row = 16 * wave + l16;

    for (int k0 = 0; k0 < d_ff; k0 += BK) {
        const bool more = (k0 + BK) < d_ff;
        if (more) {
            load_x(k0 + BK);
            load_w(k0 + BK);
        }
        const int par = (k0 >> 6) & 1;
        if (par == 0) {
#pragma unroll 1
            for (int ks = 0; ks < BK; ks += 16) {
                const frag_t b = Ops::load_frag(&sB[b_row][ks + k_sub]);
                const frag_t a0 = Ops::load_frag(&sA[a_row0][ks + k_sub]);
                acc[0][0] = Ops::mma(a0, b, acc[0][0]);
                if (n_sub > 1) {
                    const frag_t a1 = Ops::load_frag(&sA[a_row1][ks + k_sub]);
                    acc[1][0] = Ops::mma(a1, b, acc[1][0]);
                }
            }
        } else {
#pragma unroll 1
            for (int ks = 0; ks < BK; ks += 16) {
                const frag_t b = Ops::load_frag(&sB[b_row][ks + k_sub]);
                const frag_t a0 = Ops::load_frag(&sA[a_row0][ks + k_sub]);
                acc[0][1] = Ops::mma(a0, b, acc[0][1]);
                if (n_sub > 1) {
                    const frag_t a1 = Ops::load_frag(&sA[a_row1][ks + k_sub]);
                    acc[1][1] = Ops::mma(a1, b, acc[1][1]);
                }
            }
        }
        if (more) {
            lds_barrier();
            store_x();
            store_w();
            lds_barrier();
        }
    }

    const int out_row = r_base + 16 * wave + l16;
    const bool row_ok = out_row < h;
#pragma unroll
    for (int s = 0; s < 2; ++s) {
        if (s < n_sub) {
#pragma unroll
            for (int e = 0; e < 8; ++e) {
                const int tokrow = 16 * s + 2 * e + hi;
                if (tokrow < cnt && row_ok) {
                    const int sl = static_cast<int>(super_meta[tm + 2 + tokrow * 2]) * k_used
                        + static_cast<int>(super_meta[tm + 3 + tokrow * 2]);
                    slot_out[static_cast<size_t>(sl) * h + out_row] =
                        acc[s][0][e] + acc[s][1][e];
                }
            }
        }
    }
#endif
}



// exp-1 W7: T1 loop-diet and Variant C fused gate/up helpers. Shared prelude
// types/functions (f32x8_t, f16x2_t, f16x16_t, lds_barrier, wmma_d_row, WmmaOps,
// ld_f32_8_to_f16_u4_scaled, tanh_safe_f32, DUBU_T1_SETPRIO_*, T1PrefetchTag)
// are defined earlier in this source.
template <int OFF>
static __device__ __forceinline__ int t1_bfe_i8(uint32_t w) {
    int r;
    asm("v_bfe_i32 %0, %1, %2, 8" : "=v"(r) : "v"(w), "n"(OFF));
    return r;
}

// gfx1151 HIPRTC rejects the packed `v_cvt_pk_f16_f32` mnemonic (not supported
// on this GPU); scalar RNE converts write the `.l`/`.h` halves of one register
// and are bit-identical to `static_cast<_Float16>(x * 1.0f)`.
static __device__ __forceinline__ uint4 ld_f32_8_to_f16_u4_unit(const float* p) {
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

// 8 signed int8 (two u32 words) * f16 scale -> 8 f16 (4 packed half2 pairs).
// Same value as dequant_q8_8_to_u4: f16(f32(q) * f32(d_h)) == f16_mul(f16(q), d_h)
// because q is f16-exact and the exact product rounds once to f16 either way.
static __device__ __forceinline__ uint4 dequant_q8_8_to_u4_vec(uint2 q2, _Float16 d_h) {
    const int b0 = t1_bfe_i8<0>(q2.x), b1 = t1_bfe_i8<8>(q2.x);
    const int b2 = t1_bfe_i8<16>(q2.x), b3 = t1_bfe_i8<24>(q2.x);
    const int b4 = t1_bfe_i8<0>(q2.y), b5 = t1_bfe_i8<8>(q2.y);
    const int b6 = t1_bfe_i8<16>(q2.y), b7 = t1_bfe_i8<24>(q2.y);
    const f16x2_t d2 = {d_h, d_h};
    const f16x2_t p0 =
        f16x2_t{static_cast<_Float16>(static_cast<short>(b0)),
                static_cast<_Float16>(static_cast<short>(b1))} *
        d2;
    const f16x2_t p1 =
        f16x2_t{static_cast<_Float16>(static_cast<short>(b2)),
                static_cast<_Float16>(static_cast<short>(b3))} *
        d2;
    const f16x2_t p2 =
        f16x2_t{static_cast<_Float16>(static_cast<short>(b4)),
                static_cast<_Float16>(static_cast<short>(b5))} *
        d2;
    const f16x2_t p3 =
        f16x2_t{static_cast<_Float16>(static_cast<short>(b6)),
                static_cast<_Float16>(static_cast<short>(b7))} *
        d2;
    uint4 o;
    o.x = __builtin_bit_cast(uint32_t, p0);
    o.y = __builtin_bit_cast(uint32_t, p1);
    o.z = __builtin_bit_cast(uint32_t, p2);
    o.w = __builtin_bit_cast(uint32_t, p3);
    return o;
}

// Strict-math activation expressions mirroring kernels::activation:
// gelu_tanh(g): 0.5*g*(1 + tanh_safe(0.7978846*(g + 0.044715*g^3))).
// silu(g): g/(1 + exp(-g)). All f32, multiply by up last.
static __device__ __forceinline__ float t1_glu_strict(float g, float u, int act_type) {
    if (act_type == 1) {
        const float inner = 0.7978846f * (g + 0.044715f * g * g * g);
        return 0.5f * g * (1.0f + tanh_safe_f32(inner)) * u;
    }
    return (g / (1.0f + expf(-g))) * u;
}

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
#if DUBU_WMMA_GFX11
    constexpr int BM = 128, BN = 128, BK = 64, LDK = BK + 8, GM = 8;
    constexpr int WM_TILES = 4, WN_TILES = 2;
    using Ops = WmmaOps<_Float16>;
    using frag_t = f16x16_t;

    __shared__ _Float16 sA[BM][LDK] __attribute__((aligned(16)));
    __shared__ _Float16 sB[BN][LDK] __attribute__((aligned(16)));

    const int tid = static_cast<int>(threadIdx.x);
    const int lane = tid & 31;
    const int wave = tid >> 5;
    const int l16 = lane & 15;
    const int hi = lane >> 4;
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
            const frag_t b0 = Ops::load_frag(&sB[br + 0][ks]);
            const frag_t b1 = Ops::load_frag(&sB[br + 16][ks]);
            const frag_t a0 = Ops::load_frag(&sA[ar + 0][ks]);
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
#if DUBU_WMMA_GFX11
    constexpr int BM = 128;   // tokens
    constexpr int BN = 256;   // interleaved weight rows (128 gate + 128 up)
    constexpr int BK = 64, LDK = BK + 8, GM = 8;
    constexpr int WM_TILES = 2, WN_TILES = 4;
    using Ops = WmmaOps<_Float16>;
    using frag_t = f16x16_t;

    __shared__ _Float16 sA[BM][LDK] __attribute__((aligned(16)));
    __shared__ _Float16 sB[BN][LDK] __attribute__((aligned(16)));

    const int tid = static_cast<int>(threadIdx.x);
    const int lane = tid & 31;
    const int wave = tid >> 5;  // 0..15
    const int l16 = lane & 15;
    const int hi = lane >> 4;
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
            const frag_t a0 = Ops::load_frag(&sA[ar + 0][ks]);
            const frag_t a1 = Ops::load_frag(&sA[ar + 16][ks]);
            const frag_t b0 = Ops::load_frag(&sB[br + 0][ks]);
            const frag_t b1 = Ops::load_frag(&sB[br + 16][ks]);
            const frag_t b2 = Ops::load_frag(&sB[br + 32][ks]);
            const frag_t b3 = Ops::load_frag(&sB[br + 48][ks]);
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

"#;
