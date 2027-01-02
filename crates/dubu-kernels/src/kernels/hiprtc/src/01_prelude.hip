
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
    defined(__gfx1103__) || defined(__gfx1150__) || defined(__gfx1151__) || \
    defined(__gfx1152__) || defined(__gfx1153__)
#define DUBU_WMMA_GFX11 1
#else
#define DUBU_WMMA_GFX11 0
#endif

#if defined(__gfx1200__) || defined(__gfx1201__)
#define DUBU_WMMA_GFX12 1
#else
#define DUBU_WMMA_GFX12 0
#endif

#if defined(__GFX12__) || DUBU_WMMA_GFX12
#define DUBU_LDS_GFX12 1
#else
#define DUBU_LDS_GFX12 0
#endif

#if defined(__gfx942__) || defined(__gfx950__) || defined(__gfx951__)
#define DUBU_MFMA_CDNA 1
#else
#define DUBU_MFMA_CDNA 0
#endif

#if defined(__gfx950__) || defined(__gfx951__)
#define DUBU_MFMA_CDNA4 1
#else
#define DUBU_MFMA_CDNA4 0
#endif

// RDNA4 (gfx120x) exposes native FP8/BF8 WMMA; gfx1151 must decode FP8 -> FP16.
#define DUBU_HAS_FP8_WMMA DUBU_WMMA_GFX12
// CDNA4 (gfx950+) exposes Wave64 block-32 E8M0 MXFP4 / MXFP6 MFMA.
#define DUBU_HAS_MXFP4_MFMA DUBU_MFMA_CDNA4
#define DUBU_HAS_MXFP6_MFMA DUBU_MFMA_CDNA4

// LLVM/clang < 23 (ROCm 7.2.x) spills heavily when unrolling nested K-slice loops in
// gemm_uprog24_128x128_bk64, gemm_rq_128x128_bk64_impl, and deltanet_wy_recur_c32_w32,
// whereas clang >= 23 (ROCm 10.x) keeps 0 spills and benefits from unrolled pipelining.
#if defined(__clang_major__) && __clang_major__ < 23
#define DUBU_CLANG_PRE_23 1
#else
#define DUBU_CLANG_PRE_23 0
#endif

#define DUBU_HAS_WMMA (DUBU_WMMA_GFX11 || DUBU_WMMA_GFX12)

// Threshold-gated lazy online-softmax rescale helper (FA-4 / SageAttention pattern):
// returns 1.0f when `m_cur - m_prev` is within `threshold` to avoid redundant O-tile rescaling.
static __device__ __forceinline__ float fa_lazy_rescale_factor(
    float m_prev, float m_cur, float threshold)
{
    const float diff = m_cur - m_prev;
    if (diff <= threshold) {
        return 1.0f;
    }
    return exp2f(-diff);
}

typedef float f32x4_t __attribute__((ext_vector_type(4)));
typedef float f32x8_t __attribute__((ext_vector_type(8)));
typedef int32_t i32x4_t __attribute__((ext_vector_type(4)));
typedef int32_t i32x8_t __attribute__((ext_vector_type(8)));
typedef int32_t i32x2_t __attribute__((ext_vector_type(2)));
typedef int8_t i8x16_t __attribute__((ext_vector_type(16)));
typedef _Float16 f16x4_t __attribute__((ext_vector_type(4)));
typedef _Float16 f16x8_t __attribute__((ext_vector_type(8)));
typedef _Float16 f16x16_t __attribute__((ext_vector_type(16)));
typedef _Float16 f16x2_t __attribute__((ext_vector_type(2)));
typedef short s16x4_t __attribute__((ext_vector_type(4)));
typedef __bf16 bf16x8_t __attribute__((ext_vector_type(8)));
typedef __bf16 bf16x16_t __attribute__((ext_vector_type(16)));

static __device__ __forceinline__ void lds_barrier() {
#if DUBU_LDS_GFX12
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
#if DUBU_LDS_GFX12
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

struct WmmaI8Ops {
#if DUBU_WMMA_GFX12
    using frag_t = i32x2_t;
    static __device__ __forceinline__ frag_t load_frag(const int8_t* p) {
        const uint2 v = *reinterpret_cast<const uint2*>(p);
        const uint32_t w[2] = {v.x, v.y};
        return __builtin_bit_cast(frag_t, w);
    }
    static __device__ __forceinline__ i32x8_t mma(frag_t a, frag_t b, i32x8_t c) {
        return __builtin_amdgcn_wmma_i32_16x16x16_iu8_w32_gfx12(true, a, true, b, c, false);
    }
#elif DUBU_WMMA_GFX11
    using frag_t = i8x16_t;
    static __device__ __forceinline__ frag_t load_frag(const int8_t* p) {
        const uint4 v = *reinterpret_cast<const uint4*>(p);
        const uint32_t w[4] = {v.x, v.y, v.z, v.w};
        return __builtin_bit_cast(frag_t, w);
    }
    static __device__ __forceinline__ i32x8_t mma(frag_t a, frag_t b, i32x8_t c) {
        return __builtin_amdgcn_wmma_i32_16x16x16_iu8_w32(true, a, true, b, c, false);
    }
#endif
};

static __device__ __forceinline__ float silu_f32(float x) {
    return x / (1.0f + __expf(-x));
}

static __device__ __forceinline__ uint4 pack_16_i8_to_uint4(const int8_t v[16]) {
    uint4 out;
    __builtin_memcpy(&out, v, 16);
    return out;
}

static __device__ __forceinline__ uint4 pack_8_f16_to_uint4(const float v[8]) {
    _Float16 h[8];
#pragma unroll
    for (int i = 0; i < 8; ++i) h[i] = static_cast<_Float16>(v[i]);
    uint4 out;
    __builtin_memcpy(&out, h, 16);
    return out;
}

static __device__ __forceinline__ uint4 pack_8_f16_from_half(const _Float16 h[8]) {
    uint4 out;
    __builtin_memcpy(&out, h, 16);
    return out;
}

// Conversion kernels: float4 -> 4 x f16 / 4 x bf16
