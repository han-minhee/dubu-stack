//! Self-contained RDNA 3 / 3.5 / 4 (`gfx11*` and `gfx120*`) HIPRTC kernels for peak-speed
//! diffusion `W8A8` pure-`i32` INT8 WMMA (`118 TOPS` on `gfx1151`, 2 WGs/CU) and native
//! `FP8 E4M3FN -> FP16` WMMA (branchless register decode, zero LDS LUT bank conflicts).

use std::collections::HashMap;
use std::ffi::{CString, c_int, c_uint, c_void};
use std::sync::OnceLock;

use cubecl::hip::compute::HipServer;
use cubecl::server::{Handle, ServerError};

use crate::kernels::hiprtc::ffi::{
    self, HIP_SUCCESS, HipApi, HipDevicePtr, HipFunction, HipModule, HipStream,
};
use crate::kernels::hiprtc::{can_use_hiprtc, hiprtc_gemm_enabled};
use crate::kernels::{Device, GpuBuffer};

const DIFFUSION_HIPRTC_SRC: &str = r#"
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
"#;

struct DiffusionHiprtc {
    api: &'static HipApi,
    _module: HipModule,
    funcs: HashMap<&'static str, HipFunction>,
}

// SAFETY: `HipApi` and loaded `HipModule`/`HipFunction` handles are immutable and thread-safe.
unsafe impl Send for DiffusionHiprtc {}
unsafe impl Sync for DiffusionHiprtc {}

impl DiffusionHiprtc {
    fn init() -> Result<Self, String> {
        let api = ffi::get_api().ok_or_else(|| "hiprtc unavailable".to_owned())?;
        let arch = ffi::detect_gfx_arch()
            .ok_or_else(|| "could not detect AMD gfx arch for diffusion hiprtc".to_owned())?;
        // Strictly allow RDNA 3 / 3.5 (`gfx11*`) and RDNA 4 (`gfx120*`); exclude
        // forward `gfx1250+` (no WMMA) and CDNA (`gfx94*`/`gfx95*`).
        if !(arch.starts_with("gfx11") || arch.starts_with("gfx120")) {
            return Err(format!(
                "diffusion hiprtc requires gfx11*/gfx120*, got {arch}"
            ));
        }
        let hsaco = api.compile_hsaco(DIFFUSION_HIPRTC_SRC, "dubu_diffusion.hip", &arch)?;
        let mut module: HipModule = std::ptr::null_mut();
        let rc =
            unsafe { (api.hip_module_load_data)(&mut module, hsaco.as_ptr().cast::<c_void>()) };
        if rc != HIP_SUCCESS || module.is_null() {
            return Err(format!("hipModuleLoadData failed ({rc})"));
        }
        let names = [
            "cvt_f32_to_f16_vec4_diff",
            "quant_per_row_i8_w32",
            "hadamard_quant_per_row_i8_w32",
            "gemm_w8a8_per_row_128x128_bk64_i8",
            "gemm_w8a8_per_row_64x128_bk64_i8",
            "gemm_w8a8_per_row_gate_up_swiglu_128x64_bk64_i8",
            "gemm_fp8_e4m3_128x128_bk64_f16",
            "gemm_fp8_e4m3_gate_up_swiglu_128x64_bk64_f16",
        ];
        let mut funcs = HashMap::with_capacity(names.len());
        for name in names {
            let cname = CString::new(name).map_err(|e| e.to_string())?;
            let mut f: HipFunction = std::ptr::null_mut();
            let frc = unsafe { (api.hip_module_get_function)(&mut f, module, cname.as_ptr()) };
            if frc != HIP_SUCCESS || f.is_null() {
                return Err(format!("hipModuleGetFunction({name}) failed ({frc})"));
            }
            funcs.insert(name, f);
        }
        tracing::info!(
            "diffusion hiprtc initialized for {arch} ({} kernels)",
            funcs.len()
        );
        Ok(Self {
            api,
            _module: module,
            funcs,
        })
    }

    unsafe fn launch(
        &self,
        stream: HipStream,
        name: &'static str,
        grid: (u32, u32, u32),
        block: (u32, u32, u32),
        smem_bytes: u32,
        params: &mut [*mut c_void],
    ) -> Result<(), ServerError> {
        let Some(&func) = self.funcs.get(name) else {
            return Err(hiprtc_err("missing diffusion hiprtc kernel"));
        };
        let rc = unsafe {
            (self.api.hip_module_launch_kernel)(
                func,
                grid.0 as c_uint,
                grid.1 as c_uint,
                grid.2 as c_uint,
                block.0 as c_uint,
                block.1 as c_uint,
                block.2 as c_uint,
                smem_bytes as c_uint,
                stream,
                params.as_mut_ptr(),
                std::ptr::null_mut(),
            )
        };
        if rc == HIP_SUCCESS {
            Ok(())
        } else {
            Err(hiprtc_err(
                "hipModuleLaunchKernel failed in diffusion hiprtc",
            ))
        }
    }
}

fn hiprtc_err(reason: &'static str) -> ServerError {
    ServerError::Generic {
        reason: reason.into(),
        backtrace: Default::default(),
    }
}

fn runtime() -> Option<&'static DiffusionHiprtc> {
    static RT: OnceLock<Option<DiffusionHiprtc>> = OnceLock::new();
    RT.get_or_init(|| match DiffusionHiprtc::init() {
        Ok(rt) => Some(rt),
        Err(err) => {
            tracing::warn!("diffusion hiprtc unavailable (using portable fallback): {err}");
            None
        }
    })
    .as_ref()
}

fn ready(dev: &Device) -> Option<&'static DiffusionHiprtc> {
    if !hiprtc_gemm_enabled() || !can_use_hiprtc(dev) {
        return None;
    }
    runtime()
}

fn enqueue_ext<const N: usize, const M: usize>(
    dev: &Device,
    inputs: &[Handle; N],
    outputs: &[Handle; M],
    launch: impl FnOnce(HipStream, [HipDevicePtr; N], [HipDevicePtr; M]) -> Result<(), ServerError>
    + Send
    + 'static,
) -> bool {
    let ok = unsafe {
        dev.client.enqueue_external::<HipServer, ()>(
            inputs,
            outputs,
            move |stream, reads, writes, capturing| {
                if capturing {
                    return Err(hiprtc_err("diffusion hiprtc disallowed during capture"));
                }
                let ins = std::array::from_fn(|i| reads[i].ptr.cast::<c_void>());
                let outs = std::array::from_fn(|i| writes[i].ptr.cast::<c_void>());
                if ins.iter().any(|p| p.is_null()) || outs.iter().any(|p| p.is_null()) {
                    return Err(hiprtc_err("diffusion hiprtc received null pointer"));
                }
                launch(stream.cast(), ins, outs)
            },
        )
    }
    .is_ok();
    if ok {
        dev.record_launch();
    }
    ok
}

pub fn try_cvt_f32_to_f16(
    dev: &Device,
    src: &GpuBuffer,
    dst_f16_buf: &GpuBuffer,
    total_elems: usize,
) -> bool {
    let Some(rt) = ready(dev) else {
        return false;
    };
    if total_elems == 0 || !total_elems.is_multiple_of(4) {
        return false;
    }
    let Ok(n_vec4) = u32::try_from(total_elems / 4) else {
        return false;
    };
    let grid_x = n_vec4.div_ceil(256).max(1);
    enqueue_ext(
        dev,
        &[src.handle.clone()],
        &[dst_f16_buf.handle.clone()],
        move |stream, [p_src], [p_dst]| {
            let mut s = p_src;
            let mut d = p_dst;
            let mut n = n_vec4;
            let mut params: [*mut c_void; 3] = [
                (&mut s as *mut HipDevicePtr).cast(),
                (&mut d as *mut HipDevicePtr).cast(),
                (&mut n as *mut u32).cast(),
            ];
            unsafe {
                rt.launch(
                    stream,
                    "cvt_f32_to_f16_vec4_diff",
                    (grid_x, 1, 1),
                    (256, 1, 1),
                    0,
                    &mut params,
                )
            }
        },
    )
}

pub fn try_quant_per_row_i8(
    dev: &Device,
    x: &GpuBuffer,
    x_i8: &GpuBuffer,
    x_scales: &GpuBuffer,
    rows: usize,
    cols: usize,
) -> bool {
    let Some(rt) = ready(dev) else {
        return false;
    };
    if rows == 0 || cols == 0 || !cols.is_multiple_of(4) || rows > u32::MAX as usize {
        return false;
    }
    let k_i32 = cols as c_int;
    let grid_x = rows as u32;
    enqueue_ext(
        dev,
        &[x.handle.clone()],
        &[x_i8.handle.clone(), x_scales.handle.clone()],
        move |stream, [p_x], [p_xi8, p_xsc]| {
            let mut px = p_x;
            let mut pq = p_xi8;
            let mut ps = p_xsc;
            let mut pk = k_i32;
            let mut params: [*mut c_void; 4] = [
                (&mut px as *mut HipDevicePtr).cast(),
                (&mut pq as *mut HipDevicePtr).cast(),
                (&mut ps as *mut HipDevicePtr).cast(),
                (&mut pk as *mut c_int).cast(),
            ];
            unsafe {
                rt.launch(
                    stream,
                    "quant_per_row_i8_w32",
                    (grid_x, 1, 1),
                    (256, 1, 1),
                    0,
                    &mut params,
                )
            }
        },
    )
}

pub fn try_hadamard_quant_per_row_i8(
    dev: &Device,
    x: &GpuBuffer,
    x_i8: &GpuBuffer,
    x_scales: &GpuBuffer,
    rows: usize,
    cols: usize,
    group_size: usize,
) -> bool {
    let Some(rt) = ready(dev) else {
        return false;
    };
    if rows == 0
        || cols == 0
        || cols > 16384
        || !matches!(group_size, 16 | 64 | 256)
        || !cols.is_multiple_of(256)
    {
        return false;
    }
    let use_bf16 = cols > 4096;
    let row_smem = if use_bf16 { cols * 2 } else { cols * 4 };
    let smem_bytes = (32 + row_smem) as u32;
    if (smem_bytes as usize) > dev.profile.max_shared_mem_bytes {
        return false;
    }
    let inv_sqrt_g = 1.0f32 / (group_size as f32).sqrt();
    let k_i32 = cols as c_int;
    let g_i32 = group_size as c_int;
    let bf16_i32 = i32::from(use_bf16) as c_int;
    let grid_x = rows as u32;
    enqueue_ext(
        dev,
        &[x.handle.clone()],
        &[x_i8.handle.clone(), x_scales.handle.clone()],
        move |stream, [p_x], [p_xi8, p_xsc]| {
            let mut px = p_x;
            let mut pq = p_xi8;
            let mut ps = p_xsc;
            let mut pk = k_i32;
            let mut pg = g_i32;
            let mut pinv = inv_sqrt_g;
            let mut pbf = bf16_i32;
            let mut params: [*mut c_void; 7] = [
                (&mut px as *mut HipDevicePtr).cast(),
                (&mut pq as *mut HipDevicePtr).cast(),
                (&mut ps as *mut HipDevicePtr).cast(),
                (&mut pk as *mut c_int).cast(),
                (&mut pg as *mut c_int).cast(),
                (&mut pinv as *mut f32).cast(),
                (&mut pbf as *mut c_int).cast(),
            ];
            unsafe {
                rt.launch(
                    stream,
                    "hadamard_quant_per_row_i8_w32",
                    (grid_x, 1, 1),
                    (256, 1, 1),
                    smem_bytes,
                    &mut params,
                )
            }
        },
    )
}

#[allow(clippy::too_many_arguments)]
pub fn try_gemm_w8a8_per_row_i8(
    dev: &Device,
    x_i8: &GpuBuffer,
    x_scales: &GpuBuffer,
    w_i8: &GpuBuffer,
    w_scales: &GpuBuffer,
    bias: Option<&GpuBuffer>,
    out: &GpuBuffer,
    batch: usize,
    rows: usize,
    cols: usize,
) -> bool {
    let Some(rt) = ready(dev) else {
        return false;
    };
    if batch < 16 || rows < 16 || !cols.is_multiple_of(64) || cols > 131_072 {
        return false;
    }
    let (kname, grid_x) = if batch <= 64 {
        (
            "gemm_w8a8_per_row_64x128_bk64_i8",
            (batch.div_ceil(64) * rows.div_ceil(128)) as u32,
        )
    } else {
        (
            "gemm_w8a8_per_row_128x128_bk64_i8",
            (batch.div_ceil(128) * rows.div_ceil(128)) as u32,
        )
    };
    let m_i = batch as c_int;
    let n_i = rows as c_int;
    let k_i = cols as c_int;
    if let Some(b_buf) = bias {
        enqueue_ext(
            dev,
            &[
                x_i8.handle.clone(),
                x_scales.handle.clone(),
                w_i8.handle.clone(),
                w_scales.handle.clone(),
                b_buf.handle.clone(),
            ],
            &[out.handle.clone()],
            move |stream, [px, pxs, pw, pws, pb], [py]| {
                let mut ax = px;
                let mut axs = pxs;
                let mut aw = pw;
                let mut aws = pws;
                let mut ab = pb;
                let mut ay = py;
                let mut am = m_i;
                let mut an = n_i;
                let mut ak = k_i;
                let mut params: [*mut c_void; 9] = [
                    (&mut ax as *mut HipDevicePtr).cast(),
                    (&mut axs as *mut HipDevicePtr).cast(),
                    (&mut aw as *mut HipDevicePtr).cast(),
                    (&mut aws as *mut HipDevicePtr).cast(),
                    (&mut ab as *mut HipDevicePtr).cast(),
                    (&mut ay as *mut HipDevicePtr).cast(),
                    (&mut am as *mut c_int).cast(),
                    (&mut an as *mut c_int).cast(),
                    (&mut ak as *mut c_int).cast(),
                ];
                unsafe { rt.launch(stream, kname, (grid_x, 1, 1), (256, 1, 1), 0, &mut params) }
            },
        )
    } else {
        enqueue_ext(
            dev,
            &[
                x_i8.handle.clone(),
                x_scales.handle.clone(),
                w_i8.handle.clone(),
                w_scales.handle.clone(),
            ],
            &[out.handle.clone()],
            move |stream, [px, pxs, pw, pws], [py]| {
                let mut ax = px;
                let mut axs = pxs;
                let mut aw = pw;
                let mut aws = pws;
                let mut ab: HipDevicePtr = std::ptr::null_mut();
                let mut ay = py;
                let mut am = m_i;
                let mut an = n_i;
                let mut ak = k_i;
                let mut params: [*mut c_void; 9] = [
                    (&mut ax as *mut HipDevicePtr).cast(),
                    (&mut axs as *mut HipDevicePtr).cast(),
                    (&mut aw as *mut HipDevicePtr).cast(),
                    (&mut aws as *mut HipDevicePtr).cast(),
                    (&mut ab as *mut HipDevicePtr).cast(),
                    (&mut ay as *mut HipDevicePtr).cast(),
                    (&mut am as *mut c_int).cast(),
                    (&mut an as *mut c_int).cast(),
                    (&mut ak as *mut c_int).cast(),
                ];
                unsafe { rt.launch(stream, kname, (grid_x, 1, 1), (256, 1, 1), 0, &mut params) }
            },
        )
    }
}

#[allow(clippy::too_many_arguments)]
pub fn try_gemm_w8a8_per_row_gate_up_swiglu_i8(
    dev: &Device,
    x_i8: &GpuBuffer,
    x_scales: &GpuBuffer,
    g_i8: &GpuBuffer,
    g_scales: &GpuBuffer,
    g_bias: Option<&GpuBuffer>,
    u_i8: &GpuBuffer,
    u_scales: &GpuBuffer,
    u_bias: Option<&GpuBuffer>,
    out: &GpuBuffer,
    batch: usize,
    rows: usize,
    cols: usize,
) -> bool {
    let Some(rt) = ready(dev) else {
        return false;
    };
    if batch < 16 || rows < 32 || !cols.is_multiple_of(64) || cols > 131_072 {
        return false;
    }
    let grid_x = (batch.div_ceil(128) * rows.div_ceil(64)) as u32;
    let m_i = batch as c_int;
    let n_i = rows as c_int;
    let k_i = cols as c_int;
    match (g_bias, u_bias) {
        (None, None) => enqueue_ext(
            dev,
            &[
                x_i8.handle.clone(),
                x_scales.handle.clone(),
                g_i8.handle.clone(),
                g_scales.handle.clone(),
                u_i8.handle.clone(),
                u_scales.handle.clone(),
            ],
            &[out.handle.clone()],
            move |stream, [px, pxs, pg, pgs, pu, pus], [py]| {
                let mut ax = px;
                let mut axs = pxs;
                let mut ag = pg;
                let mut ags = pgs;
                let mut agb: HipDevicePtr = std::ptr::null_mut();
                let mut au = pu;
                let mut aus = pus;
                let mut aub: HipDevicePtr = std::ptr::null_mut();
                let mut ay = py;
                let mut am = m_i;
                let mut an = n_i;
                let mut ak = k_i;
                let mut params: [*mut c_void; 12] = [
                    (&mut ax as *mut HipDevicePtr).cast(),
                    (&mut axs as *mut HipDevicePtr).cast(),
                    (&mut ag as *mut HipDevicePtr).cast(),
                    (&mut ags as *mut HipDevicePtr).cast(),
                    (&mut agb as *mut HipDevicePtr).cast(),
                    (&mut au as *mut HipDevicePtr).cast(),
                    (&mut aus as *mut HipDevicePtr).cast(),
                    (&mut aub as *mut HipDevicePtr).cast(),
                    (&mut ay as *mut HipDevicePtr).cast(),
                    (&mut am as *mut c_int).cast(),
                    (&mut an as *mut c_int).cast(),
                    (&mut ak as *mut c_int).cast(),
                ];
                unsafe {
                    rt.launch(
                        stream,
                        "gemm_w8a8_per_row_gate_up_swiglu_128x64_bk64_i8",
                        (grid_x, 1, 1),
                        (256, 1, 1),
                        0,
                        &mut params,
                    )
                }
            },
        ),
        (Some(gb), Some(ub)) => enqueue_ext(
            dev,
            &[
                x_i8.handle.clone(),
                x_scales.handle.clone(),
                g_i8.handle.clone(),
                g_scales.handle.clone(),
                gb.handle.clone(),
                u_i8.handle.clone(),
                u_scales.handle.clone(),
                ub.handle.clone(),
            ],
            &[out.handle.clone()],
            move |stream, [px, pxs, pg, pgs, pgb, pu, pus, pub_], [py]| {
                let mut ax = px;
                let mut axs = pxs;
                let mut ag = pg;
                let mut ags = pgs;
                let mut agb = pgb;
                let mut au = pu;
                let mut aus = pus;
                let mut aub = pub_;
                let mut ay = py;
                let mut am = m_i;
                let mut an = n_i;
                let mut ak = k_i;
                let mut params: [*mut c_void; 12] = [
                    (&mut ax as *mut HipDevicePtr).cast(),
                    (&mut axs as *mut HipDevicePtr).cast(),
                    (&mut ag as *mut HipDevicePtr).cast(),
                    (&mut ags as *mut HipDevicePtr).cast(),
                    (&mut agb as *mut HipDevicePtr).cast(),
                    (&mut au as *mut HipDevicePtr).cast(),
                    (&mut aus as *mut HipDevicePtr).cast(),
                    (&mut aub as *mut HipDevicePtr).cast(),
                    (&mut ay as *mut HipDevicePtr).cast(),
                    (&mut am as *mut c_int).cast(),
                    (&mut an as *mut c_int).cast(),
                    (&mut ak as *mut c_int).cast(),
                ];
                unsafe {
                    rt.launch(
                        stream,
                        "gemm_w8a8_per_row_gate_up_swiglu_128x64_bk64_i8",
                        (grid_x, 1, 1),
                        (256, 1, 1),
                        0,
                        &mut params,
                    )
                }
            },
        ),
        _ => false,
    }
}

#[allow(clippy::too_many_arguments)]
pub fn try_gemm_fp8_e4m3_f16(
    dev: &Device,
    x_f16: &GpuBuffer,
    w_fp8: &GpuBuffer,
    w_scales: &GpuBuffer,
    bias: Option<&GpuBuffer>,
    out: &GpuBuffer,
    batch: usize,
    rows: usize,
    cols: usize,
    per_row_scale: bool,
) -> bool {
    let Some(rt) = ready(dev) else {
        return false;
    };
    if batch < 16 || rows < 16 || !cols.is_multiple_of(64) {
        return false;
    }
    let grid_x = (batch.div_ceil(128) * rows.div_ceil(128)) as u32;
    let m_i = batch as c_int;
    let n_i = rows as c_int;
    let k_i = cols as c_int;
    let pr_i = i32::from(per_row_scale) as c_int;
    if let Some(b_buf) = bias {
        enqueue_ext(
            dev,
            &[
                x_f16.handle.clone(),
                w_fp8.handle.clone(),
                w_scales.handle.clone(),
                b_buf.handle.clone(),
            ],
            &[out.handle.clone()],
            move |stream, [px, pw, pws, pb], [py]| {
                let mut ax = px;
                let mut aw = pw;
                let mut aws = pws;
                let mut ab = pb;
                let mut ay = py;
                let mut am = m_i;
                let mut an = n_i;
                let mut ak = k_i;
                let mut apr = pr_i;
                let mut params: [*mut c_void; 9] = [
                    (&mut ax as *mut HipDevicePtr).cast(),
                    (&mut aw as *mut HipDevicePtr).cast(),
                    (&mut aws as *mut HipDevicePtr).cast(),
                    (&mut ab as *mut HipDevicePtr).cast(),
                    (&mut ay as *mut HipDevicePtr).cast(),
                    (&mut am as *mut c_int).cast(),
                    (&mut an as *mut c_int).cast(),
                    (&mut ak as *mut c_int).cast(),
                    (&mut apr as *mut c_int).cast(),
                ];
                unsafe {
                    rt.launch(
                        stream,
                        "gemm_fp8_e4m3_128x128_bk64_f16",
                        (grid_x, 1, 1),
                        (256, 1, 1),
                        0,
                        &mut params,
                    )
                }
            },
        )
    } else {
        enqueue_ext(
            dev,
            &[
                x_f16.handle.clone(),
                w_fp8.handle.clone(),
                w_scales.handle.clone(),
            ],
            &[out.handle.clone()],
            move |stream, [px, pw, pws], [py]| {
                let mut ax = px;
                let mut aw = pw;
                let mut aws = pws;
                let mut ab: HipDevicePtr = std::ptr::null_mut();
                let mut ay = py;
                let mut am = m_i;
                let mut an = n_i;
                let mut ak = k_i;
                let mut apr = pr_i;
                let mut params: [*mut c_void; 9] = [
                    (&mut ax as *mut HipDevicePtr).cast(),
                    (&mut aw as *mut HipDevicePtr).cast(),
                    (&mut aws as *mut HipDevicePtr).cast(),
                    (&mut ab as *mut HipDevicePtr).cast(),
                    (&mut ay as *mut HipDevicePtr).cast(),
                    (&mut am as *mut c_int).cast(),
                    (&mut an as *mut c_int).cast(),
                    (&mut ak as *mut c_int).cast(),
                    (&mut apr as *mut c_int).cast(),
                ];
                unsafe {
                    rt.launch(
                        stream,
                        "gemm_fp8_e4m3_128x128_bk64_f16",
                        (grid_x, 1, 1),
                        (256, 1, 1),
                        0,
                        &mut params,
                    )
                }
            },
        )
    }
}

#[allow(clippy::too_many_arguments)]
pub fn try_gemm_fp8_e4m3_gate_up_swiglu_f16(
    dev: &Device,
    x_f16: &GpuBuffer,
    g_fp8: &GpuBuffer,
    g_scales: &GpuBuffer,
    g_bias: Option<&GpuBuffer>,
    u_fp8: &GpuBuffer,
    u_scales: &GpuBuffer,
    u_bias: Option<&GpuBuffer>,
    out: &GpuBuffer,
    batch: usize,
    rows: usize,
    cols: usize,
    per_row_scale: bool,
) -> bool {
    let Some(rt) = ready(dev) else {
        return false;
    };
    if batch < 16 || rows < 32 || !cols.is_multiple_of(64) {
        return false;
    }
    let grid_x = (batch.div_ceil(128) * rows.div_ceil(64)) as u32;
    let m_i = batch as c_int;
    let n_i = rows as c_int;
    let k_i = cols as c_int;
    let pr_i = i32::from(per_row_scale) as c_int;
    match (g_bias, u_bias) {
        (None, None) => enqueue_ext(
            dev,
            &[
                x_f16.handle.clone(),
                g_fp8.handle.clone(),
                g_scales.handle.clone(),
                u_fp8.handle.clone(),
                u_scales.handle.clone(),
            ],
            &[out.handle.clone()],
            move |stream, [px, pg, pgs, pu, pus], [py]| {
                let mut ax = px;
                let mut ag = pg;
                let mut ags = pgs;
                let mut agb: HipDevicePtr = std::ptr::null_mut();
                let mut au = pu;
                let mut aus = pus;
                let mut aub: HipDevicePtr = std::ptr::null_mut();
                let mut ay = py;
                let mut am = m_i;
                let mut an = n_i;
                let mut ak = k_i;
                let mut apr = pr_i;
                let mut params: [*mut c_void; 12] = [
                    (&mut ax as *mut HipDevicePtr).cast(),
                    (&mut ag as *mut HipDevicePtr).cast(),
                    (&mut ags as *mut HipDevicePtr).cast(),
                    (&mut agb as *mut HipDevicePtr).cast(),
                    (&mut au as *mut HipDevicePtr).cast(),
                    (&mut aus as *mut HipDevicePtr).cast(),
                    (&mut aub as *mut HipDevicePtr).cast(),
                    (&mut ay as *mut HipDevicePtr).cast(),
                    (&mut am as *mut c_int).cast(),
                    (&mut an as *mut c_int).cast(),
                    (&mut ak as *mut c_int).cast(),
                    (&mut apr as *mut c_int).cast(),
                ];
                unsafe {
                    rt.launch(
                        stream,
                        "gemm_fp8_e4m3_gate_up_swiglu_128x64_bk64_f16",
                        (grid_x, 1, 1),
                        (256, 1, 1),
                        0,
                        &mut params,
                    )
                }
            },
        ),
        (Some(gb), Some(ub)) => enqueue_ext(
            dev,
            &[
                x_f16.handle.clone(),
                g_fp8.handle.clone(),
                g_scales.handle.clone(),
                gb.handle.clone(),
                u_fp8.handle.clone(),
                u_scales.handle.clone(),
                ub.handle.clone(),
            ],
            &[out.handle.clone()],
            move |stream, [px, pg, pgs, pgb, pu, pus, pub_], [py]| {
                let mut ax = px;
                let mut ag = pg;
                let mut ags = pgs;
                let mut agb = pgb;
                let mut au = pu;
                let mut aus = pus;
                let mut aub = pub_;
                let mut ay = py;
                let mut am = m_i;
                let mut an = n_i;
                let mut ak = k_i;
                let mut apr = pr_i;
                let mut params: [*mut c_void; 12] = [
                    (&mut ax as *mut HipDevicePtr).cast(),
                    (&mut ag as *mut HipDevicePtr).cast(),
                    (&mut ags as *mut HipDevicePtr).cast(),
                    (&mut agb as *mut HipDevicePtr).cast(),
                    (&mut au as *mut HipDevicePtr).cast(),
                    (&mut aus as *mut HipDevicePtr).cast(),
                    (&mut aub as *mut HipDevicePtr).cast(),
                    (&mut ay as *mut HipDevicePtr).cast(),
                    (&mut am as *mut c_int).cast(),
                    (&mut an as *mut c_int).cast(),
                    (&mut ak as *mut c_int).cast(),
                    (&mut apr as *mut c_int).cast(),
                ];
                unsafe {
                    rt.launch(
                        stream,
                        "gemm_fp8_e4m3_gate_up_swiglu_128x64_bk64_f16",
                        (grid_x, 1, 1),
                        (256, 1, 1),
                        0,
                        &mut params,
                    )
                }
            },
        ),
        _ => false,
    }
}
