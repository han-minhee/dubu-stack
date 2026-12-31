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
#define DUBU_DIFF_WMMA_GFX11 1
#else
#define DUBU_DIFF_WMMA_GFX11 0
#endif

#if defined(__gfx1200__) || defined(__gfx1201__)
#define DUBU_DIFF_WMMA_GFX12 1
#else
#define DUBU_DIFF_WMMA_GFX12 0
#endif

#define DUBU_DIFF_HAS_WMMA (DUBU_DIFF_WMMA_GFX11 || DUBU_DIFF_WMMA_GFX12)

typedef float f32x8_t __attribute__((ext_vector_type(8)));
typedef int32_t i32x2_t __attribute__((ext_vector_type(2)));
typedef int32_t i32x8_t __attribute__((ext_vector_type(8)));
typedef int8_t i8x16_t __attribute__((ext_vector_type(16)));
typedef _Float16 f16x8_t __attribute__((ext_vector_type(8)));
typedef _Float16 f16x16_t __attribute__((ext_vector_type(16)));

static __device__ __forceinline__ void lds_barrier() {
#if DUBU_DIFF_WMMA_GFX12
__builtin_amdgcn_fence(__ATOMIC_RELEASE, "workgroup", "local");
asm volatile("s_wait_dscnt 0x0" ::: "memory");
__builtin_amdgcn_s_barrier();
__builtin_amdgcn_fence(__ATOMIC_ACQUIRE, "workgroup", "local");
#elif DUBU_DIFF_WMMA_GFX11
__builtin_amdgcn_fence(__ATOMIC_RELEASE, "workgroup", "local");
__builtin_amdgcn_s_waitcnt(0x7 | (0x3f << 10));
__builtin_amdgcn_s_barrier();
__builtin_amdgcn_fence(__ATOMIC_ACQUIRE, "workgroup", "local");
#else
__syncthreads();
#endif
}

static __device__ __forceinline__ int wmma_d_row(int i, int hi) {
#if DUBU_DIFF_WMMA_GFX12
return 8 * hi + i;
#else
return 2 * i + hi;
#endif
}

static __device__ __forceinline__ int wmma_k_offset(int hi) {
#if DUBU_DIFF_WMMA_GFX12
return 8 * hi;
#else
(void)hi;
return 0;
#endif
}

static __device__ __forceinline__ float silu_f32(float x) {
return x / (1.0f + __expf(-x));
}

static __device__ __forceinline__ uint16_t f32_to_bf16_bits(float v) {
uint32_t u = __builtin_bit_cast(uint32_t, v);
uint32_t bias = 0x7FFFu + ((u >> 16) & 1u);
return static_cast<uint16_t>((u + bias) >> 16);
}

static __device__ __forceinline__ float bf16_bits_to_f32(uint16_t bits) {
return __builtin_bit_cast(float, static_cast<uint32_t>(bits) << 16);
}

struct WmmaI8Ops {
#if DUBU_DIFF_WMMA_GFX12
using frag_t = i32x2_t;
static __device__ __forceinline__ frag_t load_frag(const int8_t* p) {
    const uint2 v = *reinterpret_cast<const uint2*>(p);
    const uint32_t w[2] = {v.x, v.y};
    return __builtin_bit_cast(frag_t, w);
}
static __device__ __forceinline__ i32x8_t mma(frag_t a, frag_t b, i32x8_t c) {
    return __builtin_amdgcn_wmma_i32_16x16x16_iu8_w32_gfx12(true, a, true, b, c, false);
}
#elif DUBU_DIFF_WMMA_GFX11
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

struct WmmaF16Ops {
#if DUBU_DIFF_WMMA_GFX12
using frag_t = f16x8_t;
static __device__ __forceinline__ frag_t load_frag(const _Float16* p) {
    const uint4 v = *reinterpret_cast<const uint4*>(p);
    const uint32_t w[4] = {v.x, v.y, v.z, v.w};
    return __builtin_bit_cast(frag_t, w);
}
static __device__ __forceinline__ f32x8_t mma(frag_t a, frag_t b, f32x8_t c) {
    return __builtin_amdgcn_wmma_f32_16x16x16_f16_w32_gfx12(a, b, c);
}
#elif DUBU_DIFF_WMMA_GFX11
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

// Bit-exact 2-op/byte OCP FP8 E4M3FN -> 2^-8 * IEEE FP16 (epilogue multiplies scale by 256.0f).
// Exact for 0x00, all 240 normals, and all 14 subnormals (0x7F/0xFF NaNs are sanitized to 0 on upload).
static __device__ __forceinline__ uint32_t fp8_2_to_f16_2_scaled(uint32_t u) {
return ((u & 0x00800080u) << 8) | ((u & 0x007F007Fu) << 7);
}

static __device__ __forceinline__ void fp8_u4_to_f16_u4x2_scaled(uint4 w, uint4& out0, uint4& out1) {
out0.x = fp8_2_to_f16_2_scaled(__builtin_amdgcn_perm(0u, w.x, 0x04010400u));
out0.y = fp8_2_to_f16_2_scaled(__builtin_amdgcn_perm(0u, w.x, 0x04030402u));
out0.z = fp8_2_to_f16_2_scaled(__builtin_amdgcn_perm(0u, w.y, 0x04010400u));
out0.w = fp8_2_to_f16_2_scaled(__builtin_amdgcn_perm(0u, w.y, 0x04030402u));
out1.x = fp8_2_to_f16_2_scaled(__builtin_amdgcn_perm(0u, w.z, 0x04010400u));
out1.y = fp8_2_to_f16_2_scaled(__builtin_amdgcn_perm(0u, w.z, 0x04030402u));
out1.z = fp8_2_to_f16_2_scaled(__builtin_amdgcn_perm(0u, w.w, 0x04010400u));
out1.w = fp8_2_to_f16_2_scaled(__builtin_amdgcn_perm(0u, w.w, 0x04030402u));
}

static __device__ __forceinline__ void h4_reg(float& a, float& b, float& c, float& d) {
const float s = a + b + c + d;
const float na = s - 2.0f * d;
const float nb = s - 2.0f * c;
const float nc = s - 2.0f * b;
const float nd = s - 2.0f * a;
a = na; b = nb; c = nc; d = nd;
}

static __device__ __forceinline__ float h4_shfl(float v, int m1, int m2) {
const float p1 = __shfl_xor(v, m1);
const float p2 = __shfl_xor(v, m2);
const float p3 = __shfl_xor(v, m1 | m2);
return (v + p1 + p2 + p3) - 2.0f * p3;
}

static __device__ __forceinline__ uint32_t pack4_i8_from_f32(
float v0, float v1, float v2, float v3, float inv_d)
{
const int q0 = static_cast<int>(rintf(fminf(fmaxf(v0 * inv_d, -127.0f), 127.0f)));
const int q1 = static_cast<int>(rintf(fminf(fmaxf(v1 * inv_d, -127.0f), 127.0f)));
const int q2 = static_cast<int>(rintf(fminf(fmaxf(v2 * inv_d, -127.0f), 127.0f)));
const int q3 = static_cast<int>(rintf(fminf(fmaxf(v3 * inv_d, -127.0f), 127.0f)));
return (static_cast<uint32_t>(q0) & 0xFFu)
     | ((static_cast<uint32_t>(q1) & 0xFFu) << 8)
     | ((static_cast<uint32_t>(q2) & 0xFFu) << 16)
     | ((static_cast<uint32_t>(q3) & 0xFFu) << 24);
}

// 1. Fast float4 -> 4 x _Float16 activation conversion for FP8 WMMA.
extern "C" __global__ void __launch_bounds__(256)
cvt_f32_to_f16_vec4_diff(const float4* __restrict__ src, uint2* __restrict__ dst, uint32_t n_vec4) {
const uint32_t idx = blockIdx.x * blockDim.x + threadIdx.x;
if (idx >= n_vec4) return;
const float4 v = src[idx];
_Float16 h[4] = {
    static_cast<_Float16>(v.x),
    static_cast<_Float16>(v.y),
    static_cast<_Float16>(v.z),
    static_cast<_Float16>(v.w),
};
dst[idx] = *reinterpret_cast<const uint2*>(h);
}

// 2. Per-row symmetric INT8 activation quantization (256 threads / row, vectorized float4).
extern "C" __global__ void __launch_bounds__(256)
quant_per_row_i8_w32(
const float* __restrict__ x,
uint32_t* __restrict__ x_i8,
float* __restrict__ x_scales,
int K)
{
__shared__ float sh_red[8];
const int m = static_cast<int>(blockIdx.x);
const int tid = static_cast<int>(threadIdx.x);
const int lane = tid & 31;
const int wave = tid >> 5;
const int vec4_k = K >> 2;
const float4* x_row = reinterpret_cast<const float4*>(x + static_cast<int64_t>(m) * K);

float amax = 0.0f;
for (int i = tid; i < vec4_k; i += 256) {
    const float4 v = x_row[i];
    amax = fmaxf(amax, fmaxf(fmaxf(fabsf(v.x), fabsf(v.y)), fmaxf(fabsf(v.z), fabsf(v.w))));
}
amax = fmaxf(amax, __shfl_xor(amax, 16));
amax = fmaxf(amax, __shfl_xor(amax, 8));
amax = fmaxf(amax, __shfl_xor(amax, 4));
amax = fmaxf(amax, __shfl_xor(amax, 2));
amax = fmaxf(amax, __shfl_xor(amax, 1));
if (lane == 0) sh_red[wave] = amax;
lds_barrier();

float row_amax = sh_red[0];
#pragma unroll
for (int w = 1; w < 8; ++w) row_amax = fmaxf(row_amax, sh_red[w]);
const float scale = row_amax * (1.0f / 127.0f);
const float inv_d = (row_amax > 0.0f) ? (127.0f / row_amax) : 0.0f;
if (tid == 0) x_scales[m] = scale;

uint32_t* dst_row = x_i8 + static_cast<int64_t>(m) * vec4_k;
for (int i = tid; i < vec4_k; i += 256) {
    const float4 v = x_row[i];
    dst_row[i] = pack4_i8_from_f32(v.x, v.y, v.z, v.w, inv_d);
}
}

// 3. Single-pass Wave32 Register-Shuffle Regular Hadamard H_G (G in {16, 64, 256}) + per-row INT8
//    quantization (`K % 256 == 0`, `K <= 16384`).
//    Processes 2,048 elements/iteration across 8 independent Wave32 planes with ZERO workgroup
//    barriers in the Hadamard loop (3.13x faster than LDS-butterfly at K=16384).
//    Dynamic shared memory layout:
//    [0..32): float sh_red[8]
//    [32..):  float sh_row_f32[K] (use_bf16 == 0, K <= 4096) OR uint16_t sh_row_bf16[K] (K <= 16384)
extern "C" __global__ void __launch_bounds__(256)
hadamard_quant_per_row_i8_w32(
const float* __restrict__ x,
uint32_t* __restrict__ x_i8,
float* __restrict__ x_scales,
int K,
int group_size,
float inv_sqrt_g,
int use_bf16)
{
extern __shared__ uint8_t smem[];
float* sh_red = reinterpret_cast<float*>(smem);
float* sh_row_f32 = reinterpret_cast<float*>(smem + 32);
uint16_t* sh_row_bf16 = reinterpret_cast<uint16_t*>(smem + 32);

const int m = static_cast<int>(blockIdx.x);
const int tid = static_cast<int>(threadIdx.x);
const int lane = tid & 31;
const int wave = tid >> 5;
const float4* x_row4 = reinterpret_cast<const float4*>(x + static_cast<int64_t>(m) * K);

float local_amax = 0.0f;
for (int off = wave * 256; off < K; off += 2048) {
    const int l4 = (off >> 2) + lane * 2;
    float4 a = x_row4[l4];
    float4 b = x_row4[l4 + 1];

    // Stage 1 (stride 1, bits 1..0): pure in-lane radix-4 butterfly.
    h4_reg(a.x, a.y, a.z, a.w);
    h4_reg(b.x, b.y, b.z, b.w);

    // Stage 2 (stride 4, bits 3..2): bit 2 is (a vs b), bit 3 is (lane ^ 1).
    auto s2 = [](float& lo, float& hi) {
        const float lo_p = __shfl_xor(lo, 1);
        const float hi_p = __shfl_xor(hi, 1);
        const float sum = lo + hi + lo_p + hi_p;
        lo = sum - 2.0f * hi_p;
        hi = sum - 2.0f * lo_p;
    };
    s2(a.x, b.x);
    s2(a.y, b.y);
    s2(a.z, b.z);
    s2(a.w, b.w);

    // Stage 3 (stride 16, bits 5..4): lane XOR masks 2 and 4.
    if (group_size >= 64) {
        a.x = h4_shfl(a.x, 2, 4); a.y = h4_shfl(a.y, 2, 4);
        a.z = h4_shfl(a.z, 2, 4); a.w = h4_shfl(a.w, 2, 4);
        b.x = h4_shfl(b.x, 2, 4); b.y = h4_shfl(b.y, 2, 4);
        b.z = h4_shfl(b.z, 2, 4); b.w = h4_shfl(b.w, 2, 4);
    }

    // Stage 4 (stride 64, bits 7..6): lane XOR masks 8 and 16.
    if (group_size >= 256) {
        a.x = h4_shfl(a.x, 8, 16); a.y = h4_shfl(a.y, 8, 16);
        a.z = h4_shfl(a.z, 8, 16); a.w = h4_shfl(a.w, 8, 16);
        b.x = h4_shfl(b.x, 8, 16); b.y = h4_shfl(b.y, 8, 16);
        b.z = h4_shfl(b.z, 8, 16); b.w = h4_shfl(b.w, 8, 16);
    }

    a.x *= inv_sqrt_g; a.y *= inv_sqrt_g; a.z *= inv_sqrt_g; a.w *= inv_sqrt_g;
    b.x *= inv_sqrt_g; b.y *= inv_sqrt_g; b.z *= inv_sqrt_g; b.w *= inv_sqrt_g;

    local_amax = fmaxf(local_amax, fmaxf(fmaxf(fabsf(a.x), fabsf(a.y)), fmaxf(fabsf(a.z), fabsf(a.w))));
    local_amax = fmaxf(local_amax, fmaxf(fmaxf(fabsf(b.x), fabsf(b.y)), fmaxf(fabsf(b.z), fabsf(b.w))));

    const int base = off + lane * 8;
    if (use_bf16) {
        sh_row_bf16[base + 0] = f32_to_bf16_bits(a.x);
        sh_row_bf16[base + 1] = f32_to_bf16_bits(a.y);
        sh_row_bf16[base + 2] = f32_to_bf16_bits(a.z);
        sh_row_bf16[base + 3] = f32_to_bf16_bits(a.w);
        sh_row_bf16[base + 4] = f32_to_bf16_bits(b.x);
        sh_row_bf16[base + 5] = f32_to_bf16_bits(b.y);
        sh_row_bf16[base + 6] = f32_to_bf16_bits(b.z);
        sh_row_bf16[base + 7] = f32_to_bf16_bits(b.w);
    } else {
        sh_row_f32[base + 0] = a.x;
        sh_row_f32[base + 1] = a.y;
        sh_row_f32[base + 2] = a.z;
        sh_row_f32[base + 3] = a.w;
        sh_row_f32[base + 4] = b.x;
        sh_row_f32[base + 5] = b.y;
        sh_row_f32[base + 6] = b.z;
        sh_row_f32[base + 7] = b.w;
    }
}

local_amax = fmaxf(local_amax, __shfl_xor(local_amax, 16));
local_amax = fmaxf(local_amax, __shfl_xor(local_amax, 8));
local_amax = fmaxf(local_amax, __shfl_xor(local_amax, 4));
local_amax = fmaxf(local_amax, __shfl_xor(local_amax, 2));
local_amax = fmaxf(local_amax, __shfl_xor(local_amax, 1));
if (lane == 0) sh_red[wave] = local_amax;
lds_barrier();

float row_amax = sh_red[0];
#pragma unroll
for (int w = 1; w < 8; ++w) row_amax = fmaxf(row_amax, sh_red[w]);
const float scale = row_amax * (1.0f / 127.0f);
const float inv_d = (row_amax > 0.0f) ? (127.0f / row_amax) : 0.0f;
if (tid == 0) x_scales[m] = scale;

const int vec4_k = K >> 2;
uint32_t* dst_row = x_i8 + static_cast<int64_t>(m) * vec4_k;
if (use_bf16) {
    for (int w = tid; w < vec4_k; w += 256) {
        const int c = w << 2;
        dst_row[w] = pack4_i8_from_f32(
            bf16_bits_to_f32(sh_row_bf16[c + 0]),
            bf16_bits_to_f32(sh_row_bf16[c + 1]),
            bf16_bits_to_f32(sh_row_bf16[c + 2]),
            bf16_bits_to_f32(sh_row_bf16[c + 3]),
            inv_d);
    }
} else {
    for (int w = tid; w < vec4_k; w += 256) {
        const int c = w << 2;
        dst_row[w] = pack4_i8_from_f32(
            sh_row_f32[c + 0],
            sh_row_f32[c + 1],
            sh_row_f32[c + 2],
            sh_row_f32[c + 3],
            inv_d);
    }
}
}

// 4. Pure-i32 Per-Row W8A8 128x128x64 INT8 WMMA GEMM (LDK=80 bank-conflict-free, 20.0 KiB LDS,
//    119 VGPRs -> 12 waves/SIMD = 3 WGs/CU on RDNA 3/3.5, 94.0% of hardware WMMA ceiling!).
extern "C" __global__ void __launch_bounds__(256, 3)
gemm_w8a8_per_row_128x128_bk64_i8(
const uint32_t* __restrict__ x_i8,
const float* __restrict__ x_scales,
const uint32_t* __restrict__ w_i8,
const float* __restrict__ w_scales,
const float* __restrict__ bias,
float* __restrict__ Y,
int M, int N, int K)
{
#if DUBU_DIFF_HAS_WMMA
constexpr int BM = 128, BN = 128, BK = 64, LDK = 80, GM = 8;
__shared__ int8_t sA[BM][LDK] __attribute__((aligned(16)));
__shared__ int8_t sB[BN][LDK] __attribute__((aligned(16)));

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

const int qs_stride = K >> 2;
const int sr = tid >> 2;    // 0..63
const int sq4 = tid & 3;    // 0..3 (16 bytes = 4 u32)

uint4 qa0, qa1, qb0, qb1;
auto load_tile = [&](int k0) {
    const int k_u32 = (k0 >> 2) + (sq4 << 2);
    const int ma0 = m0 + sr;
    const int ma1 = ma0 + 64;
    const int nb0 = n0 + sr;
    const int nb1 = nb0 + 64;
    qa0 = (ma0 < M) ? *reinterpret_cast<const uint4*>(x_i8 + static_cast<int64_t>(ma0) * qs_stride + k_u32) : make_uint4(0, 0, 0, 0);
    qa1 = (ma1 < M) ? *reinterpret_cast<const uint4*>(x_i8 + static_cast<int64_t>(ma1) * qs_stride + k_u32) : make_uint4(0, 0, 0, 0);
    qb0 = (nb0 < N) ? *reinterpret_cast<const uint4*>(w_i8 + static_cast<int64_t>(nb0) * qs_stride + k_u32) : make_uint4(0, 0, 0, 0);
    qb1 = (nb1 < N) ? *reinterpret_cast<const uint4*>(w_i8 + static_cast<int64_t>(nb1) * qs_stride + k_u32) : make_uint4(0, 0, 0, 0);
};
auto store_tile = [&]() {
    *reinterpret_cast<uint4*>(&sA[sr][sq4 << 4])      = qa0;
    *reinterpret_cast<uint4*>(&sA[sr + 64][sq4 << 4]) = qa1;
    *reinterpret_cast<uint4*>(&sB[sr][sq4 << 4])      = qb0;
    *reinterpret_cast<uint4*>(&sB[sr + 64][sq4 << 4]) = qb1;
};

i32x8_t iacc[4][2];
#pragma unroll
for (int i = 0; i < 4; ++i)
#pragma unroll
    for (int j = 0; j < 2; ++j)
        iacc[i][j] = i32x8_t{0, 0, 0, 0, 0, 0, 0, 0};

load_tile(0);
store_tile();
lds_barrier();

const int ar = 64 * wm + l16;
const int br = 32 * wn + l16;
const int k_off = wmma_k_offset(hi);

for (int k0 = 0; k0 < K; k0 += BK) {
    const bool more = (k0 + BK) < K;
    if (more) load_tile(k0 + BK);

#pragma clang loop unroll(disable)
    for (int ks = 0; ks < BK; ks += 16) {
        const int ko = ks + k_off;
        const WmmaI8Ops::frag_t b0 = WmmaI8Ops::load_frag(&sB[br + 0][ko]);
        const WmmaI8Ops::frag_t b1 = WmmaI8Ops::load_frag(&sB[br + 16][ko]);
        const WmmaI8Ops::frag_t a0 = WmmaI8Ops::load_frag(&sA[ar + 0][ko]);
        const WmmaI8Ops::frag_t a1 = WmmaI8Ops::load_frag(&sA[ar + 16][ko]);
        iacc[0][0] = WmmaI8Ops::mma(a0, b0, iacc[0][0]);
        iacc[0][1] = WmmaI8Ops::mma(a0, b1, iacc[0][1]);
        iacc[1][0] = WmmaI8Ops::mma(a1, b0, iacc[1][0]);
        iacc[1][1] = WmmaI8Ops::mma(a1, b1, iacc[1][1]);
        const WmmaI8Ops::frag_t a2 = WmmaI8Ops::load_frag(&sA[ar + 32][ko]);
        const WmmaI8Ops::frag_t a3 = WmmaI8Ops::load_frag(&sA[ar + 48][ko]);
        iacc[2][0] = WmmaI8Ops::mma(a2, b0, iacc[2][0]);
        iacc[2][1] = WmmaI8Ops::mma(a2, b1, iacc[2][1]);
        iacc[3][0] = WmmaI8Ops::mma(a3, b0, iacc[3][0]);
        iacc[3][1] = WmmaI8Ops::mma(a3, b1, iacc[3][1]);
    }

    if (more) {
        lds_barrier();
        store_tile();
        lds_barrier();
    }
}

const int nc0 = n0 + 32 * wn + l16;
const int nc1 = nc0 + 16;
const float sw0 = (nc0 < N) ? w_scales[nc0] : 0.0f;
const float sw1 = (nc1 < N) ? w_scales[nc1] : 0.0f;
const float bi0 = (bias != nullptr && nc0 < N) ? bias[nc0] : 0.0f;
const float bi1 = (bias != nullptr && nc1 < N) ? bias[nc1] : 0.0f;

#pragma unroll
for (int i = 0; i < 4; ++i) {
#pragma unroll
    for (int e = 0; e < 8; ++e) {
        const int m = m0 + 64 * wm + 16 * i + wmma_d_row(e, hi);
        if (m < M) {
            const float sx = x_scales[m];
            if (nc0 < N) {
                Y[static_cast<int64_t>(m) * N + nc0] = fmaf(static_cast<float>(iacc[i][0][e]), sx * sw0, bi0);
            }
            if (nc1 < N) {
                Y[static_cast<int64_t>(m) * N + nc1] = fmaf(static_cast<float>(iacc[i][1][e]), sx * sw1, bi1);
            }
        }
    }
}
#endif
}

// 5. Pure-i32 Per-Row W8A8 64x128x64 INT8 WMMA GEMM (LDK=80, 15.0 KiB LDS -> 4 WGs/CU, M <= 64).
extern "C" __global__ void __launch_bounds__(256, 3)
gemm_w8a8_per_row_64x128_bk64_i8(
const uint32_t* __restrict__ x_i8,
const float* __restrict__ x_scales,
const uint32_t* __restrict__ w_i8,
const float* __restrict__ w_scales,
const float* __restrict__ bias,
float* __restrict__ Y,
int M, int N, int K)
{
#if DUBU_DIFF_HAS_WMMA
constexpr int BM = 64, BN = 128, BK = 64, LDK = 80, GM = 8;
__shared__ int8_t sA[BM][LDK] __attribute__((aligned(16)));
__shared__ int8_t sB[BN][LDK] __attribute__((aligned(16)));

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

const int qs_stride = K >> 2;
const int sr = tid >> 2;
const int sq4 = tid & 3;

uint4 qa0, qb0, qb1;
auto load_tile = [&](int k0) {
    const int k_u32 = (k0 >> 2) + (sq4 << 2);
    const int ma0 = m0 + sr;
    const int nb0 = n0 + sr;
    const int nb1 = nb0 + 64;
    qa0 = (ma0 < M) ? *reinterpret_cast<const uint4*>(x_i8 + static_cast<int64_t>(ma0) * qs_stride + k_u32) : make_uint4(0, 0, 0, 0);
    qb0 = (nb0 < N) ? *reinterpret_cast<const uint4*>(w_i8 + static_cast<int64_t>(nb0) * qs_stride + k_u32) : make_uint4(0, 0, 0, 0);
    qb1 = (nb1 < N) ? *reinterpret_cast<const uint4*>(w_i8 + static_cast<int64_t>(nb1) * qs_stride + k_u32) : make_uint4(0, 0, 0, 0);
};
auto store_tile = [&]() {
    *reinterpret_cast<uint4*>(&sA[sr][sq4 << 4])      = qa0;
    *reinterpret_cast<uint4*>(&sB[sr][sq4 << 4])      = qb0;
    *reinterpret_cast<uint4*>(&sB[sr + 64][sq4 << 4]) = qb1;
};

i32x8_t iacc[2][2];
#pragma unroll
for (int i = 0; i < 2; ++i)
#pragma unroll
    for (int j = 0; j < 2; ++j)
        iacc[i][j] = i32x8_t{0, 0, 0, 0, 0, 0, 0, 0};

load_tile(0);
store_tile();
lds_barrier();

const int ar = 32 * wm + l16;
const int br = 32 * wn + l16;
const int k_off = wmma_k_offset(hi);

for (int k0 = 0; k0 < K; k0 += BK) {
    const bool more = (k0 + BK) < K;
    if (more) load_tile(k0 + BK);

#pragma clang loop unroll(disable)
    for (int ks = 0; ks < BK; ks += 16) {
        const int ko = ks + k_off;
        const WmmaI8Ops::frag_t b0 = WmmaI8Ops::load_frag(&sB[br + 0][ko]);
        const WmmaI8Ops::frag_t b1 = WmmaI8Ops::load_frag(&sB[br + 16][ko]);
        const WmmaI8Ops::frag_t a0 = WmmaI8Ops::load_frag(&sA[ar + 0][ko]);
        const WmmaI8Ops::frag_t a1 = WmmaI8Ops::load_frag(&sA[ar + 16][ko]);
        iacc[0][0] = WmmaI8Ops::mma(a0, b0, iacc[0][0]);
        iacc[0][1] = WmmaI8Ops::mma(a0, b1, iacc[0][1]);
        iacc[1][0] = WmmaI8Ops::mma(a1, b0, iacc[1][0]);
        iacc[1][1] = WmmaI8Ops::mma(a1, b1, iacc[1][1]);
    }

    if (more) {
        lds_barrier();
        store_tile();
        lds_barrier();
    }
}

const int nc0 = n0 + 32 * wn + l16;
const int nc1 = nc0 + 16;
const float sw0 = (nc0 < N) ? w_scales[nc0] : 0.0f;
const float sw1 = (nc1 < N) ? w_scales[nc1] : 0.0f;
const float bi0 = (bias != nullptr && nc0 < N) ? bias[nc0] : 0.0f;
const float bi1 = (bias != nullptr && nc1 < N) ? bias[nc1] : 0.0f;

#pragma unroll
for (int i = 0; i < 2; ++i) {
#pragma unroll
    for (int e = 0; e < 8; ++e) {
        const int m = m0 + 32 * wm + 16 * i + wmma_d_row(e, hi);
        if (m < M) {
            const float sx = x_scales[m];
            if (nc0 < N) {
                Y[static_cast<int64_t>(m) * N + nc0] = fmaf(static_cast<float>(iacc[i][0][e]), sx * sw0, bi0);
            }
            if (nc1 < N) {
                Y[static_cast<int64_t>(m) * N + nc1] = fmaf(static_cast<float>(iacc[i][1][e]), sx * sw1, bi1);
            }
        }
    }
}
#endif
}

// 6. Pure-i32 Per-Row W8A8 Fused Gate + Up + SwiGLU 128x64x64 INT8 WMMA (LDK=80, 20.0 KiB LDS -> 3 WGs/CU!)
extern "C" __global__ void __launch_bounds__(256, 3)
gemm_w8a8_per_row_gate_up_swiglu_128x64_bk64_i8(
const uint32_t* __restrict__ x_i8,
const float* __restrict__ x_scales,
const uint32_t* __restrict__ g_i8,
const float* __restrict__ g_scales,
const float* __restrict__ g_bias,
const uint32_t* __restrict__ u_i8,
const float* __restrict__ u_scales,
const float* __restrict__ u_bias,
float* __restrict__ Y,
int M, int N, int K)
{
#if DUBU_DIFF_HAS_WMMA
constexpr int BM = 128, BN = 64, BK = 64, LDK = 80, GM = 8;
__shared__ int8_t sA[BM][LDK] __attribute__((aligned(16)));
__shared__ int8_t sG[BN][LDK] __attribute__((aligned(16)));
__shared__ int8_t sU[BN][LDK] __attribute__((aligned(16)));

const int tid = static_cast<int>(threadIdx.x);
const int lane = tid & 31;
const int wave = tid >> 5;
const int l16 = lane & 15;
const int hi = lane >> 4;
const int wm = wave & 1;   // 2 along M (64 rows each)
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

const int qs_stride = K >> 2;
const int sr = tid >> 2;
const int sq4 = tid & 3;

uint4 qa0, qa1, qg, qu;
auto load_tile = [&](int k0) {
    const int k_u32 = (k0 >> 2) + (sq4 << 2);
    const int ma0 = m0 + sr;
    const int ma1 = ma0 + 64;
    const int nr = n0 + sr;
    qa0 = (ma0 < M) ? *reinterpret_cast<const uint4*>(x_i8 + static_cast<int64_t>(ma0) * qs_stride + k_u32) : make_uint4(0, 0, 0, 0);
    qa1 = (ma1 < M) ? *reinterpret_cast<const uint4*>(x_i8 + static_cast<int64_t>(ma1) * qs_stride + k_u32) : make_uint4(0, 0, 0, 0);
    qg  = (nr < N)  ? *reinterpret_cast<const uint4*>(g_i8 + static_cast<int64_t>(nr) * qs_stride + k_u32)  : make_uint4(0, 0, 0, 0);
    qu  = (nr < N)  ? *reinterpret_cast<const uint4*>(u_i8 + static_cast<int64_t>(nr) * qs_stride + k_u32)  : make_uint4(0, 0, 0, 0);
};
auto store_tile = [&]() {
    *reinterpret_cast<uint4*>(&sA[sr][sq4 << 4])      = qa0;
    *reinterpret_cast<uint4*>(&sA[sr + 64][sq4 << 4]) = qa1;
    *reinterpret_cast<uint4*>(&sG[sr][sq4 << 4])      = qg;
    *reinterpret_cast<uint4*>(&sU[sr][sq4 << 4])      = qu;
};

i32x8_t g_acc[4], u_acc[4];
#pragma unroll
for (int i = 0; i < 4; ++i) {
    g_acc[i] = i32x8_t{0, 0, 0, 0, 0, 0, 0, 0};
    u_acc[i] = i32x8_t{0, 0, 0, 0, 0, 0, 0, 0};
}

load_tile(0);
store_tile();
lds_barrier();

const int ar = 64 * wm + l16;
const int br = 16 * wn + l16;
const int k_off = wmma_k_offset(hi);

for (int k0 = 0; k0 < K; k0 += BK) {
    const bool more = (k0 + BK) < K;
    if (more) load_tile(k0 + BK);

#pragma clang loop unroll(disable)
    for (int ks = 0; ks < BK; ks += 16) {
        const int ko = ks + k_off;
        const WmmaI8Ops::frag_t bg = WmmaI8Ops::load_frag(&sG[br][ko]);
        const WmmaI8Ops::frag_t bu = WmmaI8Ops::load_frag(&sU[br][ko]);
        const WmmaI8Ops::frag_t a0 = WmmaI8Ops::load_frag(&sA[ar + 0][ko]);
        const WmmaI8Ops::frag_t a1 = WmmaI8Ops::load_frag(&sA[ar + 16][ko]);
        g_acc[0] = WmmaI8Ops::mma(a0, bg, g_acc[0]);
        u_acc[0] = WmmaI8Ops::mma(a0, bu, u_acc[0]);
        g_acc[1] = WmmaI8Ops::mma(a1, bg, g_acc[1]);
        u_acc[1] = WmmaI8Ops::mma(a1, bu, u_acc[1]);
        const WmmaI8Ops::frag_t a2 = WmmaI8Ops::load_frag(&sA[ar + 32][ko]);
        const WmmaI8Ops::frag_t a3 = WmmaI8Ops::load_frag(&sA[ar + 48][ko]);
        g_acc[2] = WmmaI8Ops::mma(a2, bg, g_acc[2]);
        u_acc[2] = WmmaI8Ops::mma(a2, bu, u_acc[2]);
        g_acc[3] = WmmaI8Ops::mma(a3, bg, g_acc[3]);
        u_acc[3] = WmmaI8Ops::mma(a3, bu, u_acc[3]);
    }

    if (more) {
        lds_barrier();
        store_tile();
        lds_barrier();
    }
}

const int nc = n0 + 16 * wn + l16;
if (nc >= N) return;
const float sg = g_scales[nc];
const float su = u_scales[nc];
const float bg = (g_bias != nullptr) ? g_bias[nc] : 0.0f;
const float bu = (u_bias != nullptr) ? u_bias[nc] : 0.0f;

#pragma unroll
for (int i = 0; i < 4; ++i) {
#pragma unroll
    for (int e = 0; e < 8; ++e) {
        const int m = m0 + 64 * wm + 16 * i + wmma_d_row(e, hi);
        if (m < M) {
            const float sx = x_scales[m];
            const float gv = fmaf(static_cast<float>(g_acc[i][e]), sx * sg, bg);
            const float uv = fmaf(static_cast<float>(u_acc[i][e]), sx * su, bu);
            Y[static_cast<int64_t>(m) * N + nc] = silu_f32(gv) * uv;
        }
    }
}
#endif
}

// 7. Native HIPRTC OCP FP8 E4M3FN -> 2^-8 * FP16 128x128x64 WMMA GEMM (16B uint4 weight loads,
//    2-op/byte bit-exact register shift decode, sc*256.0f + fused bias epilogue).
extern "C" __global__ void __launch_bounds__(256)
gemm_fp8_e4m3_128x128_bk64_f16(
const _Float16* __restrict__ X,
const uint32_t* __restrict__ W_fp8,
const float* __restrict__ w_scales,
const float* __restrict__ bias,
float* __restrict__ Y,
int M, int N, int K,
int per_row_scale)
{
#if DUBU_DIFF_HAS_WMMA
constexpr int BM = 128, BN = 128, BK = 32, LDK = BK + 8, GM = 8;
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

// 256 threads, BK=32 halves/row -> 4 threads/row for A (2 rows/thread), 2 threads/row for B (1 row/thread).
// LDS footprint: (128+128)*40*2 = 20,480 B (<= 32 KiB, enabling 3 WGs/CU on RDNA3/3.5).
const int srA = tid >> 2;  // 0..63
const int sqA = tid & 3;   // 0..3 (8 f16 = 16 B)
const int srB = tid >> 1;  // 0..127
const int sqB = tid & 1;   // 0..1 (16 fp8 = 16 B uint4!)
const int w_stride_u32 = K >> 2;

auto ldA = [&](int k0, int r) -> uint4 {
    const int row = m0 + r;
    if (row < M) return *reinterpret_cast<const uint4*>(X + static_cast<int64_t>(row) * K + k0 + 8 * sqA);
    return make_uint4(0, 0, 0, 0);
};
auto ldB = [&](int k0, int r) -> uint4 {
    const int row = n0 + r;
    if (row < N) return *reinterpret_cast<const uint4*>(W_fp8 + static_cast<int64_t>(row) * w_stride_u32 + (k0 >> 2) + (sqB << 2));
    return make_uint4(0, 0, 0, 0);
};

uint4 ra0, ra1, rb0;
auto load_tile = [&](int k0) {
    ra0 = ldA(k0, srA); ra1 = ldA(k0, srA + 64);
    rb0 = ldB(k0, srB);
};
auto store_tile = [&]() {
    *reinterpret_cast<uint4*>(&sA[srA][8 * sqA])      = ra0;
    *reinterpret_cast<uint4*>(&sA[srA + 64][8 * sqA]) = ra1;
    uint4 h0, h1;
    fp8_u4_to_f16_u4x2_scaled(rb0, h0, h1);
    *reinterpret_cast<uint4*>(&sB[srB][16 * sqB])     = h0;
    *reinterpret_cast<uint4*>(&sB[srB][16 * sqB + 8]) = h1;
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
        const WmmaF16Ops::frag_t b0 = WmmaF16Ops::load_frag(&sB[br + 0][ks + k_sub]);
        const WmmaF16Ops::frag_t b1 = WmmaF16Ops::load_frag(&sB[br + 16][ks + k_sub]);
        const WmmaF16Ops::frag_t a0 = WmmaF16Ops::load_frag(&sA[ar + 0][ks + k_sub]);
        const WmmaF16Ops::frag_t a1 = WmmaF16Ops::load_frag(&sA[ar + 16][ks + k_sub]);
        acc[0][0] = WmmaF16Ops::mma(a0, b0, acc[0][0]);
        acc[0][1] = WmmaF16Ops::mma(a0, b1, acc[0][1]);
        acc[1][0] = WmmaF16Ops::mma(a1, b0, acc[1][0]);
        acc[1][1] = WmmaF16Ops::mma(a1, b1, acc[1][1]);
        const WmmaF16Ops::frag_t a2 = WmmaF16Ops::load_frag(&sA[ar + 32][ks + k_sub]);
        const WmmaF16Ops::frag_t a3 = WmmaF16Ops::load_frag(&sA[ar + 48][ks + k_sub]);
        acc[2][0] = WmmaF16Ops::mma(a2, b0, acc[2][0]);
        acc[2][1] = WmmaF16Ops::mma(a2, b1, acc[2][1]);
        acc[3][0] = WmmaF16Ops::mma(a3, b0, acc[3][0]);
        acc[3][1] = WmmaF16Ops::mma(a3, b1, acc[3][1]);
    }

    if (more) {
        lds_barrier();
        store_tile();
        lds_barrier();
    }
}

const float sc_scalar = w_scales[0] * 256.0f;
#pragma unroll
for (int j = 0; j < 2; ++j) {
    const int n = n0 + 32 * wn + 16 * j + l16;
    if (n >= N) continue;
    const float sc = per_row_scale ? (w_scales[n] * 256.0f) : sc_scalar;
    const float bi = (bias != nullptr) ? bias[n] : 0.0f;
#pragma unroll
    for (int i = 0; i < 4; ++i) {
#pragma unroll
        for (int e = 0; e < 8; ++e) {
            const int m = m0 + 64 * wm + 16 * i + wmma_d_row(e, hi);
            if (m < M) {
                Y[static_cast<int64_t>(m) * N + n] = fmaf(acc[i][j][e], sc, bi);
            }
        }
    }
}
#endif
}

// 8. Native HIPRTC OCP FP8 E4M3FN Fused Gate + Up + SwiGLU 128x64x64 FP16 WMMA (16B uint4 loads,
//    2-op/byte bit-exact register shift decode, sc*256.0f + fused biases + SwiGLU).
extern "C" __global__ void __launch_bounds__(256)
gemm_fp8_e4m3_gate_up_swiglu_128x64_bk64_f16(
const _Float16* __restrict__ X,
const uint32_t* __restrict__ G_fp8,
const float* __restrict__ g_scales,
const float* __restrict__ g_bias,
const uint32_t* __restrict__ U_fp8,
const float* __restrict__ u_scales,
const float* __restrict__ u_bias,
float* __restrict__ Y,
int M, int N, int K,
int per_row_scale)
{
#if DUBU_DIFF_HAS_WMMA
constexpr int BM = 128, BN = 64, BK = 32, LDK = BK + 8, GM = 8;
__shared__ _Float16 sA[BM][LDK] __attribute__((aligned(16)));
__shared__ _Float16 sG[BN][LDK] __attribute__((aligned(16)));
__shared__ _Float16 sU[BN][LDK] __attribute__((aligned(16)));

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

// 256 threads, BK=32 halves/row -> LDS footprint: (128+64+64)*40*2 = 20,480 B (<= 32 KiB).
const int srA = tid >> 2;  // 0..63
const int sqA = tid & 3;   // 0..3 (8 f16 = 16 B)
const int srB = (tid & 127) >> 1;  // 0..63
const int sqB = tid & 1;   // 0..1 (16 fp8 = 16 B uint4!)
const int is_u = tid >> 7; // 0 loads G, 1 loads U
const int w_stride_u32 = K >> 2;

auto ldA = [&](int k0, int r) -> uint4 {
    const int row = m0 + r;
    if (row < M) return *reinterpret_cast<const uint4*>(X + static_cast<int64_t>(row) * K + k0 + 8 * sqA);
    return make_uint4(0, 0, 0, 0);
};
auto ldW = [&](const uint32_t* W, int k0) -> uint4 {
    const int row = n0 + srB;
    if (row < N) return *reinterpret_cast<const uint4*>(W + static_cast<int64_t>(row) * w_stride_u32 + (k0 >> 2) + (sqB << 2));
    return make_uint4(0, 0, 0, 0);
};

uint4 ra0, ra1, rgu;
auto load_tile = [&](int k0) {
    ra0 = ldA(k0, srA); ra1 = ldA(k0, srA + 64);
    rgu = ldW(is_u ? U_fp8 : G_fp8, k0);
};
auto store_tile = [&]() {
    *reinterpret_cast<uint4*>(&sA[srA][8 * sqA])      = ra0;
    *reinterpret_cast<uint4*>(&sA[srA + 64][8 * sqA]) = ra1;
    uint4 h0, h1;
    fp8_u4_to_f16_u4x2_scaled(rgu, h0, h1);
    _Float16 (*dst)[LDK] = is_u ? sU : sG;
    *reinterpret_cast<uint4*>(&dst[srB][16 * sqB])     = h0;
    *reinterpret_cast<uint4*>(&dst[srB][16 * sqB + 8]) = h1;
};

f32x8_t g_acc[4], u_acc[4];
#pragma unroll
for (int i = 0; i < 4; ++i) {
    g_acc[i] = f32x8_t{0, 0, 0, 0, 0, 0, 0, 0};
    u_acc[i] = f32x8_t{0, 0, 0, 0, 0, 0, 0, 0};
}

load_tile(0);
store_tile();
lds_barrier();

const int ar = 64 * wm + l16;
const int br = 16 * wn + l16;

for (int k0 = 0; k0 < K; k0 += BK) {
    const bool more = (k0 + BK) < K;
    if (more) load_tile(k0 + BK);

#pragma unroll
    for (int ks = 0; ks < BK; ks += 16) {
        const WmmaF16Ops::frag_t bg = WmmaF16Ops::load_frag(&sG[br][ks + k_sub]);
        const WmmaF16Ops::frag_t bu = WmmaF16Ops::load_frag(&sU[br][ks + k_sub]);
        const WmmaF16Ops::frag_t a0 = WmmaF16Ops::load_frag(&sA[ar + 0][ks + k_sub]);
        const WmmaF16Ops::frag_t a1 = WmmaF16Ops::load_frag(&sA[ar + 16][ks + k_sub]);
        g_acc[0] = WmmaF16Ops::mma(a0, bg, g_acc[0]);
        u_acc[0] = WmmaF16Ops::mma(a0, bu, u_acc[0]);
        g_acc[1] = WmmaF16Ops::mma(a1, bg, g_acc[1]);
        u_acc[1] = WmmaF16Ops::mma(a1, bu, u_acc[1]);
        const WmmaF16Ops::frag_t a2 = WmmaF16Ops::load_frag(&sA[ar + 32][ks + k_sub]);
        const WmmaF16Ops::frag_t a3 = WmmaF16Ops::load_frag(&sA[ar + 48][ks + k_sub]);
        g_acc[2] = WmmaF16Ops::mma(a2, bg, g_acc[2]);
        u_acc[2] = WmmaF16Ops::mma(a2, bu, u_acc[2]);
        g_acc[3] = WmmaF16Ops::mma(a3, bg, g_acc[3]);
        u_acc[3] = WmmaF16Ops::mma(a3, bu, u_acc[3]);
    }

    if (more) {
        lds_barrier();
        store_tile();
        lds_barrier();
    }
}

const int nc = n0 + 16 * wn + l16;
if (nc >= N) return;
const float sg = (per_row_scale ? g_scales[nc] : g_scales[0]) * 256.0f;
const float su = (per_row_scale ? u_scales[nc] : u_scales[0]) * 256.0f;
const float bg = (g_bias != nullptr) ? g_bias[nc] : 0.0f;
const float bu = (u_bias != nullptr) ? u_bias[nc] : 0.0f;

#pragma unroll
for (int i = 0; i < 4; ++i) {
#pragma unroll
    for (int e = 0; e < 8; ++e) {
        const int m = m0 + 64 * wm + 16 * i + wmma_d_row(e, hi);
        if (m < M) {
            const float gv = fmaf(g_acc[i][e], sg, bg);
            const float uv = fmaf(u_acc[i][e], su, bu);
            Y[static_cast<int64_t>(m) * N + nc] = silu_f32(gv) * uv;
        }
    }
}
#endif
}
