// Direct implicit-GEMM FP16 WMMA HIPRTC backend (zero im2col, FP16 activations)

use std::ffi::{CString, c_int, c_uint, c_void};
use std::sync::{Arc, OnceLock};

use anyhow::{Result, ensure};
use cubecl::hip::compute::HipServer;
use cubecl::server::ServerError;

use super::cpu::{concat_time, pad_last_latent_frame, slice_time};
use super::gpu::{
    GpuTurboVaedPrecision, pack_f16_u32, reorder_conv2d_to_okc, reorder_conv3d_to_okc,
};
use super::{Conv2dWeights, Conv3dWeights, Magi2TurboVaed, Magi2TurboVaedConfig, ResNet3dWeights};
use crate::kernels::hiprtc::ffi::{HipApi, HipDevicePtr, HipFunction, HipModule, HipStream};
use crate::kernels::{Device, GpuBuffer};
use crate::models::diffusion::magi2::{encode_fp8_e4m3_rows, encode_w8_int8_rows};

const HIP_SUCCESS: c_int = 0;

const KERNEL_BODY: &str = r#"
// Direct channel-last implicit-GEMM FP16 WMMA kernels for MAGI-2-TurboVAED.
// Zero im2col global memory traffic, FP16 activations/weights, FP32 accumulate,
// fused nearest-exact 2x spatial upsample, and fused bias + residual add.

extern "C" __global__ void __launch_bounds__(256)
turbovae_ncthw_f32_to_cl_f16(
const float* __restrict__ inp,
_Float16* __restrict__ out,
uint32_t total,
uint32_t ch,
uint32_t sp)
{
const uint32_t idx = blockIdx.x * blockDim.x + threadIdx.x;
if (idx >= total) return;
const uint32_t ci = idx % ch;
const uint32_t n = idx / ch;
const uint32_t bi = n / sp;
const uint32_t pos = n % sp;
out[idx] = static_cast<_Float16>(inp[(static_cast<int64_t>(bi) * ch + ci) * sp + pos]);
}

extern "C" __global__ void __launch_bounds__(256)
turbovae_unpatchify_cl_f16_to_ncthw_f32(
const _Float16* __restrict__ x,
float* __restrict__ out,
uint32_t total,
uint32_t out_c,
uint32_t t_sz,
uint32_t in_h,
uint32_t in_w,
uint32_t patch)
{
const uint32_t idx = blockIdx.x * blockDim.x + threadIdx.x;
if (idx >= total) return;
const uint32_t nh = in_h * patch;
const uint32_t nw = in_w * patch;
const uint32_t ow = idx % nw;
const uint32_t r1 = idx / nw;
const uint32_t oh = r1 % nh;
const uint32_t r2 = r1 / nh;
const uint32_t ti = r2 % t_sz;
const uint32_t r3 = r2 / t_sz;
const uint32_t ci = r3 % out_c;
const uint32_t bi = r3 / out_c;

const uint32_t hi = oh / patch;
const uint32_t ph = oh % patch;
const uint32_t wi = ow / patch;
const uint32_t pw = ow % patch;
const uint32_t c_in = (ci * patch + pw) * patch + ph;
const int64_t src_n = ((static_cast<int64_t>(bi) * t_sz + ti) * in_h + hi) * in_w + wi;
out[idx] = static_cast<float>(x[src_n * (out_c * patch * patch) + c_in]);
}

extern "C" __global__ void __launch_bounds__(256)
turbovae_time_upsample_cl_f16(
const _Float16* __restrict__ x,
_Float16* __restrict__ out,
uint32_t total_vec4,
uint32_t ch_vec4,
uint32_t in_t,
uint32_t out_t,
uint32_t hw,
uint32_t drop)
{
const uint32_t idx = blockIdx.x * blockDim.x + threadIdx.x;
if (idx >= total_vec4) return;
const uint32_t cv = idx % ch_vec4;
const uint32_t n = idx / ch_vec4;
const uint32_t sp = n % hw;
const uint32_t r1 = n / hw;
const uint32_t ot = r1 % out_t;
const uint32_t bi = r1 / out_t;

const uint32_t src_t = ot + drop;
const uint32_t split = src_t & 1u;
const uint32_t it = src_t >> 1u;
const int64_t src_n = (static_cast<int64_t>(bi) * in_t + it) * hw + sp;
const uint2* x_v = reinterpret_cast<const uint2*>(x);
uint2* o_v = reinterpret_cast<uint2*>(out);
o_v[idx] = x_v[src_n * (2u * ch_vec4) + split * ch_vec4 + cv];
}

// Warp-per-row channel-last RMSNorm + optional SiLU (1) / ReLU (2) for FP16 activations.
// 8 waves per block (256 threads) process 8 rows concurrently with zero LDS / barriers.
extern "C" __global__ void __launch_bounds__(256)
turbovae_rmsnorm_act_cl_f16(
const _Float16* __restrict__ x,
_Float16* __restrict__ out,
uint32_t rows,
uint32_t cols,
float eps,
uint32_t act_mode)
{
const uint32_t tid = threadIdx.x;
const uint32_t lane = tid & 31u;
const uint32_t wave = tid >> 5u;
const uint32_t row = blockIdx.x * 8u + wave;
if (row >= rows) return;

const uint32_t cols_u4 = cols >> 3u;
const uint4* xv = reinterpret_cast<const uint4*>(x + static_cast<int64_t>(row) * cols);
uint4* ov = reinterpret_cast<uint4*>(out + static_cast<int64_t>(row) * cols);

float sum_sq = 0.0f;
for (uint32_t c = lane; c < cols_u4; c += 32u) {
    const uint4 raw = xv[c];
    _Float16 h[8];
    __builtin_memcpy(h, &raw, 16);
#pragma unroll
    for (int i = 0; i < 8; ++i) {
        const float v = static_cast<float>(h[i]);
        sum_sq += v * v;
    }
}
#pragma unroll
for (int off = 16; off > 0; off >>= 1) {
    sum_sq += __shfl_xor(sum_sq, off, 32);
}
const float inv_rms = rsqrtf(sum_sq / static_cast<float>(cols) + eps);

for (uint32_t c = lane; c < cols_u4; c += 32u) {
    const uint4 raw = xv[c];
    _Float16 h[8];
    __builtin_memcpy(h, &raw, 16);
#pragma unroll
    for (int i = 0; i < 8; ++i) {
        float v = static_cast<float>(h[i]) * inv_rms;
        if (act_mode == 1u) {
            v = v / (1.0f + __expf(-v));
        } else if (act_mode == 2u) {
            v = v > 0.0f ? v : 0.0f;
        }
        h[i] = static_cast<_Float16>(v);
    }
    uint4 packed;
    __builtin_memcpy(&packed, h, 16);
    ov[c] = packed;
}
}

// Compute source channel-last row index for output token `gn` at kernel tap `(dt, dh, dw)`.
// Returns -1 when spatially out of zero-padded bounds.
template <bool UPSAMPLE2X>
static __device__ __forceinline__ int64_t resolve_src_row(
int gn, int M,
int t_sz, int in_h, int in_w,
int dt, int dh, int dw,
int pt, int ph, int pw)
{
if (gn >= M) return -1;
const int out_h = UPSAMPLE2X ? (in_h << 1) : in_h;
const int out_w = UPSAMPLE2X ? (in_w << 1) : in_w;
const int ow = gn % out_w;
const int r1 = gn / out_w;
const int oh = r1 % out_h;
const int r2 = r1 / out_h;
const int ot = r2 % t_sz;
const int bi = r2 / t_sz;

const int ih = oh + dh - ph;
const int iw = ow + dw - pw;
if (ih < 0 || ih >= out_h || iw < 0 || iw >= out_w) return -1;

int it = ot + dt - pt;
if (it < 0) it = 0;
if (it >= t_sz) it = t_sz - 1;

const int sh = UPSAMPLE2X ? (ih >> 1) : ih;
const int sw = UPSAMPLE2X ? (iw >> 1) : iw;
return ((static_cast<int64_t>(bi) * t_sz + it) * in_h + sh) * in_w + sw;
}

// Bit-exact 2-op/byte FP8 E4M3FN -> 2^-8 * FP16 unpack (scale * 256.0f in epilogue).
static __device__ __forceinline__ uint4 decode_fp8_u2_to_f16_u4(uint2 packed) {
uint16_t h[8];
const uint8_t* bytes = reinterpret_cast<const uint8_t*>(&packed);
#pragma unroll
for (int i = 0; i < 8; ++i) {
    const uint16_t raw = static_cast<uint16_t>(bytes[i]);
    const uint16_t bits = ((raw & 0x80u) << 8) | ((raw & 0x7Fu) << 7);
    h[i] = ((raw & 0x7Fu) == 0x7Fu) ? 0u : bits;
}
uint4 out;
__builtin_memcpy(&out, h, 16);
return out;
}

// Single-CTA max-abs reduction of FP16 activations into x_scale[0] = max(|x|) / 127.0f.
extern "C" __global__ void __launch_bounds__(256)
turbovae_amax_f16_to_scale(const _Float16* __restrict__ x, float* __restrict__ x_scale, uint32_t total) {
__shared__ float smax[8];
const uint32_t tid = threadIdx.x;
const uint32_t lane = tid & 31u;
const uint32_t wave = tid >> 5u;

const uint32_t n_u4 = total >> 3u;
const uint4* xv = reinterpret_cast<const uint4*>(x);
float m = 0.0f;
for (uint32_t i = tid; i < n_u4; i += 256u) {
    const uint4 raw = xv[i];
    _Float16 h[8];
    __builtin_memcpy(h, &raw, 16);
#pragma unroll
    for (int k = 0; k < 8; ++k) {
        m = fmaxf(m, fabsf(static_cast<float>(h[k])));
    }
}
for (uint32_t i = (n_u4 << 3u) + tid; i < total; i += 256u) {
    m = fmaxf(m, fabsf(static_cast<float>(x[i])));
}
#pragma unroll
for (int off = 16; off > 0; off >>= 1) {
    m = fmaxf(m, __shfl_xor(m, off, 32));
}
if (lane == 0u) smax[wave] = m;
__syncthreads();
if (wave == 0u) {
    float v = (lane < 8u) ? smax[lane] : 0.0f;
#pragma unroll
    for (int off = 4; off > 0; off >>= 1) {
        v = fmaxf(v, __shfl_xor(v, off, 32));
    }
    if (lane == 0u) {
        x_scale[0] = (v > 0.0f) ? (v / 127.0f) : 1.0f;
    }
}
}

extern "C" __global__ void __launch_bounds__(256)
turbovae_quant_f16_to_i8(
const _Float16* __restrict__ x,
const float* __restrict__ x_scale,
int8_t* __restrict__ q,
uint32_t total)
{
const float inv = 1.0f / x_scale[0];
const uint32_t idx = blockIdx.x * blockDim.x + threadIdx.x;
const uint32_t n_u4 = total >> 3u;
if (idx < n_u4) {
    const uint4 raw = reinterpret_cast<const uint4*>(x)[idx];
    _Float16 h[8];
    __builtin_memcpy(h, &raw, 16);
    int8_t out_q[8];
#pragma unroll
    for (int k = 0; k < 8; ++k) {
        out_q[k] = static_cast<int8_t>(
            fmaxf(-127.0f, fminf(127.0f, rintf(static_cast<float>(h[k]) * inv))));
    }
    uint2 packed;
    __builtin_memcpy(&packed, out_q, 8);
    reinterpret_cast<uint2*>(q)[idx] = packed;
    return;
}
const uint32_t rem_start = n_u4 << 3u;
const uint32_t tail_idx = rem_start + (idx - n_u4);
if (tail_idx < total) {
    q[tail_idx] = static_cast<int8_t>(
        fmaxf(-127.0f, fminf(127.0f, rintf(static_cast<float>(x[tail_idx]) * inv))));
}
}

template <int BM, int BN, int WM_CNT, int WN_CNT, bool UPSAMPLE2X, bool ADD_SKIP, bool EXACT_K64, bool FP8_W>
static __device__ __forceinline__ void turbovae_conv_wmma_impl(
const _Float16* __restrict__ X,
const _Float16* __restrict__ W,
const float* __restrict__ w_scale,
const float* __restrict__ bias,
const _Float16* __restrict__ skip,
_Float16* __restrict__ Y,
int M, int N, int in_c,
int t_sz, int in_h, int in_w,
int kt, int kh, int kw)
{
#if DUBU_HAS_WMMA
using Ops = WmmaOps<_Float16>;
using frag_t = typename Ops::frag_t;

constexpr int BK = 64, LDK = BK + 8, GM = 8;
constexpr int TILE_M_W = BM / WM_CNT;      // rows per wave
constexpr int TILE_N_W = BN / WN_CNT;      // cols per wave
constexpr int M_FRAGS = TILE_M_W / 16;
constexpr int N_FRAGS = TILE_N_W / 16;

__shared__ _Float16 sA[BM][LDK] __attribute__((aligned(16)));
__shared__ _Float16 sB[BN][LDK] __attribute__((aligned(16)));

const int tid = threadIdx.x;
const int lane = tid & 31;
const int wave = tid >> 5;
const int l16 = lane & 15;
const int hi = lane >> 4;
const int k_sub = wmma_k_offset(hi);
const int wm = wave & (WM_CNT - 1);
const int wn = wave / WM_CNT;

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
const int sq = tid & 7;   // 0..7 (8 f16 = 16 B)
const int c_off = 8 * sq;

const int pt = kt >> 1;
const int ph = kh >> 1;
const int pw = kw >> 1;
const int k_pos = kt * kh * kw;
const int c_tiles = EXACT_K64 ? (in_c >> 6) : ((in_c + 63) >> 6);
const int total_steps = k_pos * c_tiles;
constexpr int THREADS = WM_CNT * WN_CNT * 32;
constexpr int ROW_STEP = THREADS >> 3;  // 32 for 256 threads, 16 for 128 threads
constexpr int A_ITERS = BM / ROW_STEP;
constexpr int B_ITERS = BN / ROW_STEP;

const int64_t w_pos_stride = static_cast<int64_t>(in_c);
const int64_t w_n_stride = static_cast<int64_t>(k_pos) * in_c;

// Decode step -> (kp, c0) and precompute source rows per thread's A rows.
const uint8_t* W_fp8 = reinterpret_cast<const uint8_t*>(W);
auto decode_and_load = [&](int step, uint4 ra[A_ITERS], uint4 rb[B_ITERS], uint2 rb8[B_ITERS]) {
    const int kp = step / c_tiles;
    const int c0 = (step - kp * c_tiles) << 6;
    const int dw = kp % kw;
    const int r_kp = kp / kw;
    const int dh = r_kp % kh;
    const int dt = r_kp / kh;
    const int c = c0 + c_off;
    const bool c_ok = EXACT_K64 ? true : (c < in_c);

#pragma unroll
    for (int i = 0; i < A_ITERS; ++i) {
        const int64_t src_row = resolve_src_row<UPSAMPLE2X>(
            m0 + sr + i * ROW_STEP, M, t_sz, in_h, in_w, dt, dh, dw, pt, ph, pw);
        if (src_row >= 0 && c_ok) {
            ra[i] = *reinterpret_cast<const uint4*>(X + src_row * in_c + c);
        } else {
            ra[i] = make_uint4(0, 0, 0, 0);
        }
    }
#pragma unroll
    for (int j = 0; j < B_ITERS; ++j) {
        const int n_row = n0 + sr + j * ROW_STEP;
        if (n_row < N && c_ok) {
            const int64_t w_off =
                static_cast<int64_t>(n_row) * w_n_stride + static_cast<int64_t>(kp) * w_pos_stride + c;
            if (FP8_W) {
                rb8[j] = *reinterpret_cast<const uint2*>(W_fp8 + w_off);
            } else {
                rb[j] = *reinterpret_cast<const uint4*>(W + w_off);
            }
        } else if (FP8_W) {
            rb8[j] = make_uint2(0, 0);
        } else {
            rb[j] = make_uint4(0, 0, 0, 0);
        }
    }
};

auto store_tile = [&](const uint4 ra[A_ITERS], const uint4 rb[B_ITERS], const uint2 rb8[B_ITERS]) {
#pragma unroll
    for (int i = 0; i < A_ITERS; ++i) {
        *reinterpret_cast<uint4*>(&sA[sr + i * ROW_STEP][c_off]) = ra[i];
    }
#pragma unroll
    for (int j = 0; j < B_ITERS; ++j) {
        if (FP8_W) {
            *reinterpret_cast<uint4*>(&sB[sr + j * ROW_STEP][c_off]) = decode_fp8_u2_to_f16_u4(rb8[j]);
        } else {
            *reinterpret_cast<uint4*>(&sB[sr + j * ROW_STEP][c_off]) = rb[j];
        }
    }
};

f32x8_t acc[M_FRAGS][N_FRAGS];
#pragma unroll
for (int i = 0; i < M_FRAGS; ++i)
#pragma unroll
    for (int j = 0; j < N_FRAGS; ++j)
        acc[i][j] = f32x8_t{0, 0, 0, 0, 0, 0, 0, 0};

uint4 ra[A_ITERS], rb[B_ITERS];
uint2 rb8[B_ITERS];
if (total_steps > 0) {
    decode_and_load(0, ra, rb, rb8);
    store_tile(ra, rb, rb8);
    lds_barrier();
}

const int ar = TILE_M_W * wm + l16;
const int br = TILE_N_W * wn + l16;

for (int step = 0; step < total_steps; ++step) {
    const bool more = (step + 1) < total_steps;
    if (more) {
        decode_and_load(step + 1, ra, rb, rb8);
    }

#pragma unroll
    for (int ks = 0; ks < BK; ks += 16) {
        frag_t af[M_FRAGS];
        frag_t bf[N_FRAGS];
#pragma unroll
        for (int i = 0; i < M_FRAGS; ++i) {
            af[i] = Ops::load_frag(&sA[ar + 16 * i][ks + k_sub]);
        }
#pragma unroll
        for (int j = 0; j < N_FRAGS; ++j) {
            bf[j] = Ops::load_frag(&sB[br + 16 * j][ks + k_sub]);
        }
#pragma unroll
        for (int i = 0; i < M_FRAGS; ++i) {
#pragma unroll
            for (int j = 0; j < N_FRAGS; ++j) {
                acc[i][j] = Ops::mma(af[i], bf[j], acc[i][j]);
            }
        }
    }

    if (more) {
        lds_barrier();
        store_tile(ra, rb, rb8);
        lds_barrier();
    }
}

#pragma unroll
for (int i = 0; i < M_FRAGS; ++i) {
#pragma unroll
    for (int j = 0; j < N_FRAGS; ++j) {
        const int n = n0 + TILE_N_W * wn + 16 * j + l16;
        if (n >= N) continue;
        const float bv = bias[n];
        const float sc = FP8_W ? (w_scale[n] * 256.0f) : 1.0f;
#pragma unroll
        for (int e = 0; e < 8; ++e) {
            const int m = m0 + TILE_M_W * wm + 16 * i + wmma_d_row(e, hi);
            if (m < M) {
                const int64_t o_idx = static_cast<int64_t>(m) * N + n;
                float v = acc[i][j][e] * sc + bv;
                if (ADD_SKIP) {
                    v += static_cast<float>(skip[o_idx]);
                }
                Y[o_idx] = static_cast<_Float16>(v);
            }
        }
    }
}
#endif
}

// Pure-i32 W8A8 INT8 implicit-GEMM WMMA (LDK=80, 20 KiB LDS -> high occupancy on gfx1151).
template <int BM, int BN, int WM_CNT, int WN_CNT, bool UPSAMPLE2X, bool ADD_SKIP, bool EXACT_K64>
static __device__ __forceinline__ void turbovae_conv_wmma_w8a8_impl(
const int8_t* __restrict__ X_i8,
const float* __restrict__ x_scale,
const int8_t* __restrict__ W_i8,
const float* __restrict__ w_scale,
const float* __restrict__ bias,
const _Float16* __restrict__ skip,
_Float16* __restrict__ Y,
int M, int N, int in_c,
int t_sz, int in_h, int in_w,
int kt, int kh, int kw)
{
#if DUBU_HAS_WMMA
using frag_t = typename WmmaI8Ops::frag_t;

constexpr int BK = 64, LDK = 80, GM = 8;
constexpr int TILE_M_W = BM / WM_CNT;
constexpr int TILE_N_W = BN / WN_CNT;
constexpr int M_FRAGS = TILE_M_W / 16;
constexpr int N_FRAGS = TILE_N_W / 16;

__shared__ int8_t sA[BM][LDK] __attribute__((aligned(16)));
__shared__ int8_t sB[BN][LDK] __attribute__((aligned(16)));

const int tid = threadIdx.x;
const int lane = tid & 31;
const int wave = tid >> 5;
const int l16 = lane & 15;
const int hi = lane >> 4;
const int k_sub = wmma_k_offset(hi);
const int wm = wave & (WM_CNT - 1);
const int wn = wave / WM_CNT;

const int num_m = (M + BM - 1) / BM;
const int num_n = (N + BN - 1) / BN;
const int b = static_cast<int>(blockIdx.x);
const int group = b / (GM * num_n);
const int first_m = group * GM;
const int gsize = min(GM, num_m - first_m);
const int rem = b % (GM * num_n);
const int m0 = (first_m + rem % gsize) * BM;
const int n0 = (rem / gsize) * BN;

const int sr = tid >> 2;  // 0..63 (256t) or 0..31 (128t)
const int sq = tid & 3;   // 0..3 (16 i8 = 16 B uint4)
const int c_off = 16 * sq;

const int pt = kt >> 1;
const int ph = kh >> 1;
const int pw = kw >> 1;
const int k_pos = kt * kh * kw;
const int c_tiles = EXACT_K64 ? (in_c >> 6) : ((in_c + 63) >> 6);
const int total_steps = k_pos * c_tiles;
constexpr int THREADS = WM_CNT * WN_CNT * 32;
constexpr int ROW_STEP = THREADS >> 2;  // 64 for 256t, 32 for 128t
constexpr int A_ITERS = BM / ROW_STEP;
constexpr int B_ITERS = BN / ROW_STEP;

const int64_t w_pos_stride = static_cast<int64_t>(in_c);
const int64_t w_n_stride = static_cast<int64_t>(k_pos) * in_c;

auto decode_and_load = [&](int step, uint4 ra[A_ITERS], uint4 rb[B_ITERS]) {
    const int kp = step / c_tiles;
    const int c0 = (step - kp * c_tiles) << 6;
    const int dw = kp % kw;
    const int r_kp = kp / kw;
    const int dh = r_kp % kh;
    const int dt = r_kp / kh;
    const int c = c0 + c_off;
    const bool c_ok = EXACT_K64 ? true : (c < in_c);

#pragma unroll
    for (int i = 0; i < A_ITERS; ++i) {
        const int64_t src_row = resolve_src_row<UPSAMPLE2X>(
            m0 + sr + i * ROW_STEP, M, t_sz, in_h, in_w, dt, dh, dw, pt, ph, pw);
        if (src_row >= 0 && c_ok) {
            ra[i] = *reinterpret_cast<const uint4*>(X_i8 + src_row * in_c + c);
        } else {
            ra[i] = make_uint4(0, 0, 0, 0);
        }
    }
#pragma unroll
    for (int j = 0; j < B_ITERS; ++j) {
        const int n_row = n0 + sr + j * ROW_STEP;
        if (n_row < N && c_ok) {
            rb[j] = *reinterpret_cast<const uint4*>(
                W_i8 + static_cast<int64_t>(n_row) * w_n_stride + static_cast<int64_t>(kp) * w_pos_stride + c);
        } else {
            rb[j] = make_uint4(0, 0, 0, 0);
        }
    }
};

auto store_tile = [&](const uint4 ra[A_ITERS], const uint4 rb[B_ITERS]) {
#pragma unroll
    for (int i = 0; i < A_ITERS; ++i) {
        *reinterpret_cast<uint4*>(&sA[sr + i * ROW_STEP][c_off]) = ra[i];
    }
#pragma unroll
    for (int j = 0; j < B_ITERS; ++j) {
        *reinterpret_cast<uint4*>(&sB[sr + j * ROW_STEP][c_off]) = rb[j];
    }
};

i32x8_t acc[M_FRAGS][N_FRAGS];
#pragma unroll
for (int i = 0; i < M_FRAGS; ++i)
#pragma unroll
    for (int j = 0; j < N_FRAGS; ++j)
        acc[i][j] = i32x8_t{0, 0, 0, 0, 0, 0, 0, 0};

uint4 ra[A_ITERS], rb[B_ITERS];
if (total_steps > 0) {
    decode_and_load(0, ra, rb);
    store_tile(ra, rb);
    lds_barrier();
}

const int ar = TILE_M_W * wm + l16;
const int br = TILE_N_W * wn + l16;

for (int step = 0; step < total_steps; ++step) {
    const bool more = (step + 1) < total_steps;
    if (more) {
        decode_and_load(step + 1, ra, rb);
    }
#pragma unroll
    for (int ks = 0; ks < BK; ks += 16) {
        frag_t af[M_FRAGS];
        frag_t bf[N_FRAGS];
#pragma unroll
        for (int i = 0; i < M_FRAGS; ++i) {
            af[i] = WmmaI8Ops::load_frag(&sA[ar + 16 * i][ks + k_sub]);
        }
#pragma unroll
        for (int j = 0; j < N_FRAGS; ++j) {
            bf[j] = WmmaI8Ops::load_frag(&sB[br + 16 * j][ks + k_sub]);
        }
#pragma unroll
        for (int i = 0; i < M_FRAGS; ++i) {
#pragma unroll
            for (int j = 0; j < N_FRAGS; ++j) {
                acc[i][j] = WmmaI8Ops::mma(af[i], bf[j], acc[i][j]);
            }
        }
    }
    if (more) {
        lds_barrier();
        store_tile(ra, rb);
        lds_barrier();
    }
}

const float xs = x_scale[0];
#pragma unroll
for (int i = 0; i < M_FRAGS; ++i) {
#pragma unroll
    for (int j = 0; j < N_FRAGS; ++j) {
        const int n = n0 + TILE_N_W * wn + 16 * j + l16;
        if (n >= N) continue;
        const float bv = bias[n];
        const float sc = xs * w_scale[n];
#pragma unroll
        for (int e = 0; e < 8; ++e) {
            const int m = m0 + TILE_M_W * wm + 16 * i + wmma_d_row(e, hi);
            if (m < M) {
                const int64_t o_idx = static_cast<int64_t>(m) * N + n;
                float v = static_cast<float>(acc[i][j][e]) * sc + bv;
                if (ADD_SKIP) {
                    v += static_cast<float>(skip[o_idx]);
                }
                Y[o_idx] = static_cast<_Float16>(v);
            }
        }
    }
}
#endif
}

#define DECL_TURBOVAE_CONV_SET(SUFFIX, FP8_FLAG)                                                      \
extern "C" __global__ void __launch_bounds__(256)                                                     \
turbovae_conv_128x128_k64##SUFFIX(                                                                    \
const _Float16* X, const _Float16* W, const float* ws, const float* bias, const _Float16* skip,   \
_Float16* Y, int M, int N, int in_c, int t_sz, int in_h, int in_w, int kt, int kh, int kw) {      \
turbovae_conv_wmma_impl<128, 128, 2, 4, false, false, true, FP8_FLAG>(                            \
    X, W, ws, bias, skip, Y, M, N, in_c, t_sz, in_h, in_w, kt, kh, kw);                           \
}                                                                                                     \
extern "C" __global__ void __launch_bounds__(256)                                                     \
turbovae_conv_128x128_k64_skip##SUFFIX(                                                               \
const _Float16* X, const _Float16* W, const float* ws, const float* bias, const _Float16* skip,   \
_Float16* Y, int M, int N, int in_c, int t_sz, int in_h, int in_w, int kt, int kh, int kw) {      \
turbovae_conv_wmma_impl<128, 128, 2, 4, false, true, true, FP8_FLAG>(                             \
    X, W, ws, bias, skip, Y, M, N, in_c, t_sz, in_h, in_w, kt, kh, kw);                           \
}                                                                                                     \
extern "C" __global__ void __launch_bounds__(256)                                                     \
turbovae_conv_128x128_k64_up2x##SUFFIX(                                                               \
const _Float16* X, const _Float16* W, const float* ws, const float* bias, const _Float16* skip,   \
_Float16* Y, int M, int N, int in_c, int t_sz, int in_h, int in_w, int kt, int kh, int kw) {      \
turbovae_conv_wmma_impl<128, 128, 2, 4, true, false, true, FP8_FLAG>(                             \
    X, W, ws, bias, skip, Y, M, N, in_c, t_sz, in_h, in_w, kt, kh, kw);                           \
}                                                                                                     \
extern "C" __global__ void __launch_bounds__(256)                                                     \
turbovae_conv_128x128_tail##SUFFIX(                                                                   \
const _Float16* X, const _Float16* W, const float* ws, const float* bias, const _Float16* skip,   \
_Float16* Y, int M, int N, int in_c, int t_sz, int in_h, int in_w, int kt, int kh, int kw) {      \
turbovae_conv_wmma_impl<128, 128, 2, 4, false, false, false, FP8_FLAG>(                           \
    X, W, ws, bias, skip, Y, M, N, in_c, t_sz, in_h, in_w, kt, kh, kw);                           \
}                                                                                                     \
extern "C" __global__ void __launch_bounds__(256)                                                     \
turbovae_conv_128x64_k64##SUFFIX(                                                                     \
const _Float16* X, const _Float16* W, const float* ws, const float* bias, const _Float16* skip,   \
_Float16* Y, int M, int N, int in_c, int t_sz, int in_h, int in_w, int kt, int kh, int kw) {      \
turbovae_conv_wmma_impl<128, 64, 4, 2, false, false, true, FP8_FLAG>(                             \
    X, W, ws, bias, skip, Y, M, N, in_c, t_sz, in_h, in_w, kt, kh, kw);                           \
}                                                                                                     \
extern "C" __global__ void __launch_bounds__(256)                                                     \
turbovae_conv_128x64_k64_skip##SUFFIX(                                                                \
const _Float16* X, const _Float16* W, const float* ws, const float* bias, const _Float16* skip,   \
_Float16* Y, int M, int N, int in_c, int t_sz, int in_h, int in_w, int kt, int kh, int kw) {      \
turbovae_conv_wmma_impl<128, 64, 4, 2, false, true, true, FP8_FLAG>(                              \
    X, W, ws, bias, skip, Y, M, N, in_c, t_sz, in_h, in_w, kt, kh, kw);                           \
}                                                                                                     \
extern "C" __global__ void __launch_bounds__(256)                                                     \
turbovae_conv_128x64_k64_up2x##SUFFIX(                                                                \
const _Float16* X, const _Float16* W, const float* ws, const float* bias, const _Float16* skip,   \
_Float16* Y, int M, int N, int in_c, int t_sz, int in_h, int in_w, int kt, int kh, int kw) {      \
turbovae_conv_wmma_impl<128, 64, 4, 2, true, false, true, FP8_FLAG>(                              \
    X, W, ws, bias, skip, Y, M, N, in_c, t_sz, in_h, in_w, kt, kh, kw);                           \
}                                                                                                     \
extern "C" __global__ void __launch_bounds__(128)                                                     \
turbovae_conv_64x64_k64##SUFFIX(                                                                      \
const _Float16* X, const _Float16* W, const float* ws, const float* bias, const _Float16* skip,   \
_Float16* Y, int M, int N, int in_c, int t_sz, int in_h, int in_w, int kt, int kh, int kw) {      \
turbovae_conv_wmma_impl<64, 64, 2, 2, false, false, true, FP8_FLAG>(                              \
    X, W, ws, bias, skip, Y, M, N, in_c, t_sz, in_h, in_w, kt, kh, kw);                           \
}                                                                                                     \
extern "C" __global__ void __launch_bounds__(128)                                                     \
turbovae_conv_64x64_k64_skip##SUFFIX(                                                                 \
const _Float16* X, const _Float16* W, const float* ws, const float* bias, const _Float16* skip,   \
_Float16* Y, int M, int N, int in_c, int t_sz, int in_h, int in_w, int kt, int kh, int kw) {      \
turbovae_conv_wmma_impl<64, 64, 2, 2, false, true, true, FP8_FLAG>(                               \
    X, W, ws, bias, skip, Y, M, N, in_c, t_sz, in_h, in_w, kt, kh, kw);                           \
}

DECL_TURBOVAE_CONV_SET(, false)
DECL_TURBOVAE_CONV_SET(_fp8, true)

extern "C" __global__ void __launch_bounds__(256)
turbovae_conv_128x128_k64_w8(
const int8_t* X, const float* xs, const int8_t* W, const float* ws, const float* bias,
const _Float16* skip, _Float16* Y, int M, int N, int in_c, int t_sz, int in_h, int in_w, int kt, int kh, int kw) {
turbovae_conv_wmma_w8a8_impl<128, 128, 2, 4, false, false, true>(
    X, xs, W, ws, bias, skip, Y, M, N, in_c, t_sz, in_h, in_w, kt, kh, kw);
}
extern "C" __global__ void __launch_bounds__(256)
turbovae_conv_128x128_k64_skip_w8(
const int8_t* X, const float* xs, const int8_t* W, const float* ws, const float* bias,
const _Float16* skip, _Float16* Y, int M, int N, int in_c, int t_sz, int in_h, int in_w, int kt, int kh, int kw) {
turbovae_conv_wmma_w8a8_impl<128, 128, 2, 4, false, true, true>(
    X, xs, W, ws, bias, skip, Y, M, N, in_c, t_sz, in_h, in_w, kt, kh, kw);
}
extern "C" __global__ void __launch_bounds__(256)
turbovae_conv_128x128_k64_up2x_w8(
const int8_t* X, const float* xs, const int8_t* W, const float* ws, const float* bias,
const _Float16* skip, _Float16* Y, int M, int N, int in_c, int t_sz, int in_h, int in_w, int kt, int kh, int kw) {
turbovae_conv_wmma_w8a8_impl<128, 128, 2, 4, true, false, true>(
    X, xs, W, ws, bias, skip, Y, M, N, in_c, t_sz, in_h, in_w, kt, kh, kw);
}
extern "C" __global__ void __launch_bounds__(256)
turbovae_conv_128x128_tail_w8(
const int8_t* X, const float* xs, const int8_t* W, const float* ws, const float* bias,
const _Float16* skip, _Float16* Y, int M, int N, int in_c, int t_sz, int in_h, int in_w, int kt, int kh, int kw) {
turbovae_conv_wmma_w8a8_impl<128, 128, 2, 4, false, false, false>(
    X, xs, W, ws, bias, skip, Y, M, N, in_c, t_sz, in_h, in_w, kt, kh, kw);
}
extern "C" __global__ void __launch_bounds__(256)
turbovae_conv_128x64_k64_w8(
const int8_t* X, const float* xs, const int8_t* W, const float* ws, const float* bias,
const _Float16* skip, _Float16* Y, int M, int N, int in_c, int t_sz, int in_h, int in_w, int kt, int kh, int kw) {
turbovae_conv_wmma_w8a8_impl<128, 64, 4, 2, false, false, true>(
    X, xs, W, ws, bias, skip, Y, M, N, in_c, t_sz, in_h, in_w, kt, kh, kw);
}
extern "C" __global__ void __launch_bounds__(256)
turbovae_conv_128x64_k64_skip_w8(
const int8_t* X, const float* xs, const int8_t* W, const float* ws, const float* bias,
const _Float16* skip, _Float16* Y, int M, int N, int in_c, int t_sz, int in_h, int in_w, int kt, int kh, int kw) {
turbovae_conv_wmma_w8a8_impl<128, 64, 4, 2, false, true, true>(
    X, xs, W, ws, bias, skip, Y, M, N, in_c, t_sz, in_h, in_w, kt, kh, kw);
}
extern "C" __global__ void __launch_bounds__(256)
turbovae_conv_128x64_k64_up2x_w8(
const int8_t* X, const float* xs, const int8_t* W, const float* ws, const float* bias,
const _Float16* skip, _Float16* Y, int M, int N, int in_c, int t_sz, int in_h, int in_w, int kt, int kh, int kw) {
turbovae_conv_wmma_w8a8_impl<128, 64, 4, 2, true, false, true>(
    X, xs, W, ws, bias, skip, Y, M, N, in_c, t_sz, in_h, in_w, kt, kh, kw);
}
extern "C" __global__ void __launch_bounds__(128)
turbovae_conv_64x64_k64_w8(
const int8_t* X, const float* xs, const int8_t* W, const float* ws, const float* bias,
const _Float16* skip, _Float16* Y, int M, int N, int in_c, int t_sz, int in_h, int in_w, int kt, int kh, int kw) {
turbovae_conv_wmma_w8a8_impl<64, 64, 2, 2, false, false, true>(
    X, xs, W, ws, bias, skip, Y, M, N, in_c, t_sz, in_h, in_w, kt, kh, kw);
}
extern "C" __global__ void __launch_bounds__(128)
turbovae_conv_64x64_k64_skip_w8(
const int8_t* X, const float* xs, const int8_t* W, const float* ws, const float* bias,
const _Float16* skip, _Float16* Y, int M, int N, int in_c, int t_sz, int in_h, int in_w, int kt, int kh, int kw) {
turbovae_conv_wmma_w8a8_impl<64, 64, 2, 2, false, true, true>(
    X, xs, W, ws, bias, skip, Y, M, N, in_c, t_sz, in_h, in_w, kt, kh, kw);
}
"#;

struct ConvFnSet {
    c128x128: HipFunction,
    c128x128_skip: HipFunction,
    c128x128_up2x: HipFunction,
    c128x128_tail: HipFunction,
    c128x64: HipFunction,
    c128x64_skip: HipFunction,
    c128x64_up2x: HipFunction,
    c64x64: HipFunction,
    c64x64_skip: HipFunction,
}

impl ConvFnSet {
    fn load(api: &HipApi, module: HipModule, suffix: &str) -> Result<Self, String> {
        Ok(Self {
            c128x128: get_fn(api, module, &format!("turbovae_conv_128x128_k64{suffix}"))?,
            c128x128_skip: get_fn(
                api,
                module,
                &format!("turbovae_conv_128x128_k64_skip{suffix}"),
            )?,
            c128x128_up2x: get_fn(
                api,
                module,
                &format!("turbovae_conv_128x128_k64_up2x{suffix}"),
            )?,
            c128x128_tail: get_fn(api, module, &format!("turbovae_conv_128x128_tail{suffix}"))?,
            c128x64: get_fn(api, module, &format!("turbovae_conv_128x64_k64{suffix}"))?,
            c128x64_skip: get_fn(
                api,
                module,
                &format!("turbovae_conv_128x64_k64_skip{suffix}"),
            )?,
            c128x64_up2x: get_fn(
                api,
                module,
                &format!("turbovae_conv_128x64_k64_up2x{suffix}"),
            )?,
            c64x64: get_fn(api, module, &format!("turbovae_conv_64x64_k64{suffix}"))?,
            c64x64_skip: get_fn(
                api,
                module,
                &format!("turbovae_conv_64x64_k64_skip{suffix}"),
            )?,
        })
    }

    fn select(
        &self,
        rows: usize,
        out_c: usize,
        in_c: usize,
        upsample2x: bool,
        has_skip: bool,
    ) -> (HipFunction, c_uint, c_uint) {
        if !in_c.is_multiple_of(64) {
            let g = (rows.div_ceil(128) * out_c.div_ceil(128)) as c_uint;
            (self.c128x128_tail, 256, g)
        } else if upsample2x {
            if out_c >= 128 {
                let g = (rows.div_ceil(128) * out_c.div_ceil(128)) as c_uint;
                (self.c128x128_up2x, 256, g)
            } else {
                let g = (rows.div_ceil(128) * out_c.div_ceil(64)) as c_uint;
                (self.c128x64_up2x, 256, g)
            }
        } else if rows <= 1024 && out_c >= 64 {
            let g = (rows.div_ceil(64) * out_c.div_ceil(64)) as c_uint;
            if has_skip {
                (self.c64x64_skip, 128, g)
            } else {
                (self.c64x64, 128, g)
            }
        } else if out_c >= 128 {
            let g = (rows.div_ceil(128) * out_c.div_ceil(128)) as c_uint;
            if has_skip {
                (self.c128x128_skip, 256, g)
            } else {
                (self.c128x128, 256, g)
            }
        } else {
            let g = (rows.div_ceil(128) * out_c.div_ceil(64)) as c_uint;
            if has_skip {
                (self.c128x64_skip, 256, g)
            } else {
                (self.c128x64, 256, g)
            }
        }
    }
}

struct TurboVaeHipModule {
    api: &'static HipApi,
    _module: HipModule,
    ncthw_to_cl_f16: HipFunction,
    unpatchify_cl_f16: HipFunction,
    time_upsample_f16: HipFunction,
    rmsnorm_act_f16: HipFunction,
    amax_f16_to_scale: HipFunction,
    quant_f16_to_i8: HipFunction,
    f16_convs: ConvFnSet,
    fp8_convs: ConvFnSet,
    w8_convs: ConvFnSet,
}

// SAFETY: Compiled HIP module and function handles are process-global and immutable.
unsafe impl Send for TurboVaeHipModule {}
unsafe impl Sync for TurboVaeHipModule {}

fn get_fn(api: &HipApi, module: HipModule, name: &str) -> Result<HipFunction, String> {
    let cname = CString::new(name).map_err(|e| e.to_string())?;
    let mut func: HipFunction = std::ptr::null_mut();
    let rc = unsafe { (api.hip_module_get_function)(&mut func, module, cname.as_ptr()) };
    if rc != HIP_SUCCESS || func.is_null() {
        return Err(format!("hipModuleGetFunction({name}) failed ({rc})"));
    }
    Ok(func)
}

fn get_module() -> Option<&'static TurboVaeHipModule> {
    static MOD: OnceLock<Option<TurboVaeHipModule>> = OnceLock::new();
    MOD.get_or_init(|| {
        let api = crate::kernels::hiprtc::ffi::get_api()?;
        let arch = crate::kernels::hiprtc::ffi::detect_gfx_arch()?;
        if !arch.starts_with("gfx11") && !arch.starts_with("gfx120") {
            return None;
        }
        let prelude = include_str!("../../kernels/hiprtc/src/01_prelude.hip");
        let full_src = format!("{prelude}\n{KERNEL_BODY}");
        let hsaco = match api.compile_hsaco(&full_src, "magi2_turbovae_wmma.hip", &arch) {
            Ok(c) => c,
            Err(e) => {
                tracing::warn!("magi2_turbovae hiprtc compile failed: {e}");
                return None;
            }
        };
        let mut module: HipModule = std::ptr::null_mut();
        let rc = unsafe { (api.hip_module_load_data)(&mut module, hsaco.as_ptr().cast()) };
        if rc != HIP_SUCCESS || module.is_null() {
            tracing::warn!("magi2_turbovae hipModuleLoadData failed ({rc})");
            return None;
        }
        let loaded = (|| -> Result<TurboVaeHipModule, String> {
            Ok(TurboVaeHipModule {
                api,
                _module: module,
                ncthw_to_cl_f16: get_fn(api, module, "turbovae_ncthw_f32_to_cl_f16")?,
                unpatchify_cl_f16: get_fn(api, module, "turbovae_unpatchify_cl_f16_to_ncthw_f32")?,
                time_upsample_f16: get_fn(api, module, "turbovae_time_upsample_cl_f16")?,
                rmsnorm_act_f16: get_fn(api, module, "turbovae_rmsnorm_act_cl_f16")?,
                amax_f16_to_scale: get_fn(api, module, "turbovae_amax_f16_to_scale")?,
                quant_f16_to_i8: get_fn(api, module, "turbovae_quant_f16_to_i8")?,
                f16_convs: ConvFnSet::load(api, module, "")?,
                fp8_convs: ConvFnSet::load(api, module, "_fp8")?,
                w8_convs: ConvFnSet::load(api, module, "_w8")?,
            })
        })();
        match loaded {
            Ok(m) => Some(m),
            Err(e) => {
                tracing::warn!("magi2_turbovae kernel load failed: {e}");
                None
            }
        }
    })
    .as_ref()
}

fn hip_err(msg: &'static str) -> ServerError {
    ServerError::Generic {
        reason: msg.to_string(),
        backtrace: cubecl::backtrace::BackTrace::capture(),
    }
}

unsafe fn launch_hip<const N: usize>(
    dev: &Device,
    inputs: &[cubecl::server::Handle; N],
    output: &GpuBuffer,
    f: impl FnOnce(HipStream, [HipDevicePtr; N], HipDevicePtr) -> Result<(), ServerError>
    + Send
    + 'static,
) -> bool {
    let outs = [output.handle.clone()];
    unsafe {
        dev.client.enqueue_external::<HipServer, ()>(
            inputs,
            &outs,
            move |stream, reads, writes, capturing| {
                if capturing {
                    return Err(hip_err("turbovae hip_wmma unsupported in graph capture"));
                }
                let ins = std::array::from_fn(|i| reads[i].ptr.cast::<c_void>());
                let out = writes[0].ptr.cast::<c_void>();
                if ins.iter().any(|p| p.is_null()) || out.is_null() {
                    return Err(hip_err("turbovae hip_wmma null ptr"));
                }
                f(stream.cast(), ins, out)
            },
        )
    }
    .is_ok()
}

pub fn is_supported(dev: &Device, cpu: &Magi2TurboVaed, precision: GpuTurboVaedPrecision) -> bool {
    if !crate::kernels::hiprtc::can_use_hiprtc(dev) {
        return false;
    }
    let ok_arch = match precision {
        GpuTurboVaedPrecision::F16Packed | GpuTurboVaedPrecision::Fp8E4M3 => {
            dev.supports_cmma_f16_f32
        }
        GpuTurboVaedPrecision::W8A8Int8 => dev.supports_cmma_i8_i32,
        GpuTurboVaedPrecision::F32 => false,
    };
    if !ok_arch {
        return false;
    }
    let align = if precision == GpuTurboVaedPrecision::W8A8Int8 {
        16
    } else {
        8
    };
    if !cpu.weights.conv_in.in_c.is_multiple_of(align) {
        return false;
    }
    for up in &cpu.weights.up_blocks {
        if let Some(us) = &up.upsampler
            && !us.resample_conv.in_c.is_multiple_of(64)
        {
            return false;
        }
        for r in &up.resnets {
            if !r.conv1.in_c.is_multiple_of(64) || !r.conv2.in_c.is_multiple_of(64) {
                return false;
            }
        }
    }
    get_module().is_some()
}

struct HipConv {
    w_q: GpuBuffer,
    w_scale: Option<GpuBuffer>,
    bias: GpuBuffer,
    precision: GpuTurboVaedPrecision,
    out_c: usize,
    in_c: usize,
    kt: usize,
    kh: usize,
    kw: usize,
}

impl HipConv {
    fn upload(
        dev: &Device,
        reord: &[f32],
        bias: &[f32],
        precision: GpuTurboVaedPrecision,
        out_c: usize,
        in_c: usize,
        kt: usize,
        kh: usize,
        kw: usize,
    ) -> Option<Self> {
        let k_total = kt * kh * kw * in_c;
        let (w_q, w_scale) = match precision {
            GpuTurboVaedPrecision::Fp8E4M3 => {
                let (p, s) = encode_fp8_e4m3_rows(reord, out_c, k_total).ok()?;
                (dev.create_u32(&p), Some(dev.create_f32(&s)))
            }
            GpuTurboVaedPrecision::W8A8Int8 => {
                let (p, s) = encode_w8_int8_rows(reord, out_c, k_total).ok()?;
                (dev.create_u32(&p), Some(dev.create_f32(&s)))
            }
            _ => (dev.create_u32(&pack_f16_u32(reord)), None),
        };
        Some(Self {
            w_q,
            w_scale,
            bias: dev.create_f32(bias),
            precision,
            out_c,
            in_c,
            kt,
            kh,
            kw,
        })
    }

    fn from_3d(dev: &Device, c: &Conv3dWeights, precision: GpuTurboVaedPrecision) -> Option<Self> {
        let reord = reorder_conv3d_to_okc(c);
        Self::upload(
            dev, &reord, &c.bias, precision, c.out_c, c.in_c, c.kt, c.kh, c.kw,
        )
    }

    fn from_2d(dev: &Device, c: &Conv2dWeights, precision: GpuTurboVaedPrecision) -> Option<Self> {
        let reord = reorder_conv2d_to_okc(c);
        Self::upload(
            dev, &reord, &c.bias, precision, c.out_c, c.in_c, 1, c.kh, c.kw,
        )
    }

    fn weight_bytes(&self) -> usize {
        self.w_q.byte_len()
            + self.w_scale.as_ref().map_or(0, GpuBuffer::byte_len)
            + self.bias.byte_len()
    }

    #[allow(clippy::too_many_arguments)]
    fn forward(
        &self,
        dev: &Device,
        m: &'static TurboVaeHipModule,
        x_f16: &GpuBuffer,
        b: usize,
        t: usize,
        in_h: usize,
        in_w: usize,
        upsample2x: bool,
        skip_f16: Option<&GpuBuffer>,
    ) -> Result<GpuBuffer> {
        let out_h = if upsample2x { in_h * 2 } else { in_h };
        let out_w = if upsample2x { in_w * 2 } else { in_w };
        let rows = b * t * out_h * out_w;
        let out_elems_f16 = rows * self.out_c;
        let out = dev.empty_u32(out_elems_f16.div_ceil(2));
        let has_skip = skip_f16.is_some();
        let api = m.api;
        let (m_i, n_i, c_i) = (rows as c_int, self.out_c as c_int, self.in_c as c_int);
        let (t_i, h_i, w_i) = (t as c_int, in_h as c_int, in_w as c_int);
        let (kt_i, kh_i, kw_i) = (self.kt as c_int, self.kh as c_int, self.kw as c_int);
        let skip_handle = skip_f16.unwrap_or(x_f16).handle.clone();

        if self.precision == GpuTurboVaedPrecision::W8A8Int8 {
            let x_elems = (b * t * in_h * in_w * self.in_c) as c_uint;
            let x_scale = dev.empty_f32(1);
            let x_i8 = dev.empty_u32((x_elems as usize).div_ceil(4));
            let f_amax = m.amax_f16_to_scale as usize;
            let ok_a = unsafe {
                launch_hip(
                    dev,
                    &[x_f16.handle.clone()],
                    &x_scale,
                    move |stream, [xp], sp| {
                        let mut px = xp;
                        let mut ps = sp;
                        let mut pn = x_elems;
                        let mut params: [*mut c_void; 3] = [
                            (&mut px as *mut HipDevicePtr).cast(),
                            (&mut ps as *mut HipDevicePtr).cast(),
                            (&mut pn as *mut c_uint).cast(),
                        ];
                        let rc = (api.hip_module_launch_kernel)(
                            f_amax as HipFunction,
                            1,
                            1,
                            1,
                            256,
                            1,
                            1,
                            0,
                            stream,
                            params.as_mut_ptr(),
                            std::ptr::null_mut(),
                        );
                        if rc != HIP_SUCCESS {
                            return Err(hip_err("turbovae_amax_f16_to_scale failed"));
                        }
                        Ok(())
                    },
                )
            };
            ensure!(ok_a, "turbovae_amax_f16_to_scale enqueue failed");
            dev.record_launch();

            let f_q = m.quant_f16_to_i8 as usize;
            let total_work = (x_elems / 8) + (x_elems & 7);
            let gx_q = total_work.div_ceil(256).max(1);
            let ok_q = unsafe {
                launch_hip(
                    dev,
                    &[x_f16.handle.clone(), x_scale.handle.clone()],
                    &x_i8,
                    move |stream, [xp, sp], qp| {
                        let mut px = xp;
                        let mut ps = sp;
                        let mut pq = qp;
                        let mut pn = x_elems;
                        let mut params: [*mut c_void; 4] = [
                            (&mut px as *mut HipDevicePtr).cast(),
                            (&mut ps as *mut HipDevicePtr).cast(),
                            (&mut pq as *mut HipDevicePtr).cast(),
                            (&mut pn as *mut c_uint).cast(),
                        ];
                        let rc = (api.hip_module_launch_kernel)(
                            f_q as HipFunction,
                            gx_q,
                            1,
                            1,
                            256,
                            1,
                            1,
                            0,
                            stream,
                            params.as_mut_ptr(),
                            std::ptr::null_mut(),
                        );
                        if rc != HIP_SUCCESS {
                            return Err(hip_err("turbovae_quant_f16_to_i8 failed"));
                        }
                        Ok(())
                    },
                )
            };
            ensure!(ok_q, "turbovae_quant_f16_to_i8 enqueue failed");
            dev.record_launch();

            let (func, bx, gx) = m
                .w8_convs
                .select(rows, self.out_c, self.in_c, upsample2x, has_skip);
            let f_addr = func as usize;
            let ws_handle = self.w_scale.as_ref().unwrap_or(&self.bias).handle.clone();
            let inputs = [
                x_i8.handle.clone(),
                x_scale.handle.clone(),
                self.w_q.handle.clone(),
                ws_handle,
                self.bias.handle.clone(),
                skip_handle,
            ];
            let ok = unsafe {
                launch_hip(
                    dev,
                    &inputs,
                    &out,
                    move |stream, [xp, xsp, wp, wsp, bp, sp], yp| {
                        let mut p_x = xp;
                        let mut p_xs = xsp;
                        let mut p_w = wp;
                        let mut p_ws = wsp;
                        let mut p_b = bp;
                        let mut p_s = sp;
                        let mut p_y = yp;
                        let mut pm = m_i;
                        let mut pn = n_i;
                        let mut pc = c_i;
                        let mut pt = t_i;
                        let mut ph = h_i;
                        let mut pw = w_i;
                        let mut pkt = kt_i;
                        let mut pkh = kh_i;
                        let mut pkw = kw_i;
                        let mut params: [*mut c_void; 16] = [
                            (&mut p_x as *mut HipDevicePtr).cast(),
                            (&mut p_xs as *mut HipDevicePtr).cast(),
                            (&mut p_w as *mut HipDevicePtr).cast(),
                            (&mut p_ws as *mut HipDevicePtr).cast(),
                            (&mut p_b as *mut HipDevicePtr).cast(),
                            (&mut p_s as *mut HipDevicePtr).cast(),
                            (&mut p_y as *mut HipDevicePtr).cast(),
                            (&mut pm as *mut c_int).cast(),
                            (&mut pn as *mut c_int).cast(),
                            (&mut pc as *mut c_int).cast(),
                            (&mut pt as *mut c_int).cast(),
                            (&mut ph as *mut c_int).cast(),
                            (&mut pw as *mut c_int).cast(),
                            (&mut pkt as *mut c_int).cast(),
                            (&mut pkh as *mut c_int).cast(),
                            (&mut pkw as *mut c_int).cast(),
                        ];
                        let rc = (api.hip_module_launch_kernel)(
                            f_addr as HipFunction,
                            gx.max(1),
                            1,
                            1,
                            bx,
                            1,
                            1,
                            0,
                            stream,
                            params.as_mut_ptr(),
                            std::ptr::null_mut(),
                        );
                        if rc != HIP_SUCCESS {
                            return Err(hip_err("turbovae_conv_wmma_w8 launch failed"));
                        }
                        Ok(())
                    },
                )
            };
            ensure!(ok, "turbovae_conv_wmma_w8 enqueue failed");
            dev.record_launch();
            return Ok(out);
        }

        let fn_set = if self.precision == GpuTurboVaedPrecision::Fp8E4M3 {
            &m.fp8_convs
        } else {
            &m.f16_convs
        };
        let (func, bx, gx) = fn_set.select(rows, self.out_c, self.in_c, upsample2x, has_skip);
        let f_addr = func as usize;
        let ws_handle = self.w_scale.as_ref().unwrap_or(&self.bias).handle.clone();
        let inputs = [
            x_f16.handle.clone(),
            self.w_q.handle.clone(),
            ws_handle,
            self.bias.handle.clone(),
            skip_handle,
        ];
        let ok = unsafe {
            launch_hip(
                dev,
                &inputs,
                &out,
                move |stream, [xp, wp, wsp, bp, sp], yp| {
                    let mut p_x = xp;
                    let mut p_w = wp;
                    let mut p_ws = wsp;
                    let mut p_b = bp;
                    let mut p_s = sp;
                    let mut p_y = yp;
                    let mut pm = m_i;
                    let mut pn = n_i;
                    let mut pc = c_i;
                    let mut pt = t_i;
                    let mut ph = h_i;
                    let mut pw = w_i;
                    let mut pkt = kt_i;
                    let mut pkh = kh_i;
                    let mut pkw = kw_i;
                    let mut params: [*mut c_void; 15] = [
                        (&mut p_x as *mut HipDevicePtr).cast(),
                        (&mut p_w as *mut HipDevicePtr).cast(),
                        (&mut p_ws as *mut HipDevicePtr).cast(),
                        (&mut p_b as *mut HipDevicePtr).cast(),
                        (&mut p_s as *mut HipDevicePtr).cast(),
                        (&mut p_y as *mut HipDevicePtr).cast(),
                        (&mut pm as *mut c_int).cast(),
                        (&mut pn as *mut c_int).cast(),
                        (&mut pc as *mut c_int).cast(),
                        (&mut pt as *mut c_int).cast(),
                        (&mut ph as *mut c_int).cast(),
                        (&mut pw as *mut c_int).cast(),
                        (&mut pkt as *mut c_int).cast(),
                        (&mut pkh as *mut c_int).cast(),
                        (&mut pkw as *mut c_int).cast(),
                    ];
                    let rc = (api.hip_module_launch_kernel)(
                        f_addr as HipFunction,
                        gx.max(1),
                        1,
                        1,
                        bx,
                        1,
                        1,
                        0,
                        stream,
                        params.as_mut_ptr(),
                        std::ptr::null_mut(),
                    );
                    if rc != HIP_SUCCESS {
                        return Err(hip_err("turbovae_conv_wmma launch failed"));
                    }
                    Ok(())
                },
            )
        };
        ensure!(ok, "turbovae_conv_wmma enqueue failed");
        dev.record_launch();
        Ok(out)
    }
}

struct HipResNet {
    conv1: HipConv,
    conv2: HipConv,
    shortcut: Option<HipConv>,
    use_relu: bool,
    norm3_eps: f32,
}

impl HipResNet {
    fn from_host(
        dev: &Device,
        r: &ResNet3dWeights,
        precision: GpuTurboVaedPrecision,
    ) -> Option<Self> {
        let shortcut = match r.conv_shortcut.as_ref() {
            Some(c) => Some(HipConv::from_3d(dev, c, precision)?),
            None => None,
        };
        Some(Self {
            conv1: HipConv::from_3d(dev, &r.conv1, precision)?,
            conv2: HipConv::from_3d(dev, &r.conv2, precision)?,
            shortcut,
            use_relu: r.use_relu_before_conv1,
            norm3_eps: r.norm3_eps,
        })
    }

    fn weight_bytes(&self) -> usize {
        self.conv1.weight_bytes()
            + self.conv2.weight_bytes()
            + self.shortcut.as_ref().map_or(0, HipConv::weight_bytes)
    }
}

struct HipUpBlock {
    conv_in: Option<HipResNet>,
    resample: Option<(HipConv, Option<HipConv>)>,
    resnets: Vec<HipResNet>,
}

impl HipUpBlock {
    fn weight_bytes(&self) -> usize {
        self.conv_in.as_ref().map_or(0, HipResNet::weight_bytes)
            + self.resample.as_ref().map_or(0, |(c2, tc)| {
                c2.weight_bytes() + tc.as_ref().map_or(0, HipConv::weight_bytes)
            })
            + self
                .resnets
                .iter()
                .map(HipResNet::weight_bytes)
                .sum::<usize>()
    }
}

pub struct HipTurboVaedWmma {
    dev: Arc<Device>,
    module: &'static TurboVaeHipModule,
    config: Magi2TurboVaedConfig,
    conv_in: HipConv,
    mid_resnets: Vec<HipResNet>,
    up_blocks: Vec<HipUpBlock>,
    conv_out: HipConv,
    mean: Vec<f32>,
    std: Vec<f32>,
}

impl HipTurboVaedWmma {
    pub fn try_new(
        dev: Arc<Device>,
        cpu: &Magi2TurboVaed,
        precision: GpuTurboVaedPrecision,
    ) -> Option<Self> {
        if !is_supported(&dev, cpu, precision) {
            return None;
        }
        let module = get_module()?;
        let conv_in = HipConv::from_3d(&dev, &cpu.weights.conv_in, precision)?;
        let mut mid_resnets = Vec::with_capacity(cpu.weights.mid_resnets.len());
        for r in &cpu.weights.mid_resnets {
            mid_resnets.push(HipResNet::from_host(&dev, r, precision)?);
        }
        let mut up_blocks = Vec::with_capacity(cpu.weights.up_blocks.len());
        for u in &cpu.weights.up_blocks {
            let conv_in_u = match u.conv_in.as_ref() {
                Some(r) => Some(HipResNet::from_host(&dev, r, precision)?),
                None => None,
            };
            let resample = match u.upsampler.as_ref() {
                Some(us) => {
                    let c2 = HipConv::from_2d(&dev, &us.resample_conv, precision)?;
                    let tc = match us.time_conv.as_ref() {
                        Some(c) => Some(HipConv::from_3d(&dev, c, precision)?),
                        None => None,
                    };
                    Some((c2, tc))
                }
                None => None,
            };
            let mut resnets = Vec::with_capacity(u.resnets.len());
            for r in &u.resnets {
                resnets.push(HipResNet::from_host(&dev, r, precision)?);
            }
            up_blocks.push(HipUpBlock {
                conv_in: conv_in_u,
                resample,
                resnets,
            });
        }
        let conv_out = HipConv::from_3d(&dev, &cpu.weights.conv_out, precision)?;
        Some(Self {
            dev,
            module,
            config: cpu.config.clone(),
            conv_in,
            mid_resnets,
            up_blocks,
            conv_out,
            mean: cpu.weights.mean.clone(),
            std: cpu.weights.std.clone(),
        })
    }

    pub fn weight_bytes(&self) -> usize {
        self.conv_in.weight_bytes()
            + self
                .mid_resnets
                .iter()
                .map(HipResNet::weight_bytes)
                .sum::<usize>()
            + self
                .up_blocks
                .iter()
                .map(HipUpBlock::weight_bytes)
                .sum::<usize>()
            + self.conv_out.weight_bytes()
    }

    fn rmsnorm_act_f16(
        &self,
        x_f16: &GpuBuffer,
        rows: usize,
        cols: usize,
        eps: f32,
        act_mode: u32,
    ) -> Result<GpuBuffer> {
        let out = self.dev.empty_u32((rows * cols).div_ceil(2));
        let api = self.module.api;
        let f_addr = self.module.rmsnorm_act_f16 as usize;
        let gx = rows.div_ceil(8).max(1) as c_uint;
        let (rows_u, cols_u, mode_u) = (rows as c_uint, cols as c_uint, act_mode as c_uint);
        let inputs = [x_f16.handle.clone()];
        let ok = unsafe {
            launch_hip(&self.dev, &inputs, &out, move |stream, [xp], yp| {
                let mut p_x = xp;
                let mut p_y = yp;
                let mut pr = rows_u;
                let mut pc = cols_u;
                let mut pe = eps;
                let mut pm = mode_u;
                let mut params: [*mut c_void; 6] = [
                    (&mut p_x as *mut HipDevicePtr).cast(),
                    (&mut p_y as *mut HipDevicePtr).cast(),
                    (&mut pr as *mut c_uint).cast(),
                    (&mut pc as *mut c_uint).cast(),
                    (&mut pe as *mut f32).cast(),
                    (&mut pm as *mut c_uint).cast(),
                ];
                let rc = (api.hip_module_launch_kernel)(
                    f_addr as HipFunction,
                    gx,
                    1,
                    1,
                    256,
                    1,
                    1,
                    0,
                    stream,
                    params.as_mut_ptr(),
                    std::ptr::null_mut(),
                );
                if rc != HIP_SUCCESS {
                    return Err(hip_err("turbovae_rmsnorm_act_cl_f16 launch failed"));
                }
                Ok(())
            })
        };
        ensure!(ok, "turbovae_rmsnorm_act_cl_f16 enqueue failed");
        self.dev.record_launch();
        Ok(out)
    }

    fn resnet(
        &self,
        inputs: &GpuBuffer,
        b: usize,
        c: usize,
        t: usize,
        h: usize,
        w: usize,
        res: &HipResNet,
    ) -> Result<GpuBuffer> {
        let rows = b * t * h * w;
        let act1 = if res.use_relu { 2u32 } else { 1u32 };
        let n1 = self.rmsnorm_act_f16(inputs, rows, c, 1e-8, act1)?;
        let h1 = res
            .conv1
            .forward(&self.dev, self.module, &n1, b, t, h, w, false, None)?;
        let out_c = res.conv1.out_c;
        let n2 = self.rmsnorm_act_f16(&h1, rows, out_c, 1e-8, 1u32)?;
        let skip_buf = if let Some(sc) = &res.shortcut {
            let ns = self.rmsnorm_act_f16(inputs, rows, c, res.norm3_eps, 0u32)?;
            sc.forward(&self.dev, self.module, &ns, b, t, h, w, false, None)?
        } else {
            inputs.clone()
        };
        res.conv2.forward(
            &self.dev,
            self.module,
            &n2,
            b,
            t,
            h,
            w,
            false,
            Some(&skip_buf),
        )
    }

    fn decode_chunk(
        &self,
        z: &[f32],
        b: usize,
        t: usize,
        h: usize,
        w: usize,
        is_first_chunk: bool,
    ) -> Result<(Vec<f32>, usize, usize, usize, usize)> {
        let profile = std::env::var_os("DUBU_MAGI2_PROFILE").is_some();
        let sync_ms = |t0: std::time::Instant, dev: &Device, label: &str| {
            if profile {
                let _ = cubecl::future::block_on(dev.client.sync());
                eprintln!(
                    "  [turbovae-wmma] {label}: {:.2} ms",
                    t0.elapsed().as_secs_f64() * 1e3
                );
            }
        };

        let api = self.module.api;
        let in_c = self.config.latent_channels;
        let z_ncthw = self.dev.create_f32(z);
        let total_in = b * in_c * t * h * w;
        let x_cl = self.dev.empty_u32(total_in.div_ceil(2));
        let f_in = self.module.ncthw_to_cl_f16 as usize;
        let (tot_u, ch_u, sp_u) = (total_in as c_uint, in_c as c_uint, (t * h * w) as c_uint);
        let ok_in = unsafe {
            launch_hip(
                &self.dev,
                &[z_ncthw.handle.clone()],
                &x_cl,
                move |stream, [zp], xp| {
                    let mut p_z = zp;
                    let mut p_x = xp;
                    let mut pt = tot_u;
                    let mut pc = ch_u;
                    let mut ps = sp_u;
                    let mut params: [*mut c_void; 5] = [
                        (&mut p_z as *mut HipDevicePtr).cast(),
                        (&mut p_x as *mut HipDevicePtr).cast(),
                        (&mut pt as *mut c_uint).cast(),
                        (&mut pc as *mut c_uint).cast(),
                        (&mut ps as *mut c_uint).cast(),
                    ];
                    let rc = (api.hip_module_launch_kernel)(
                        f_in as HipFunction,
                        tot_u.div_ceil(256).max(1),
                        1,
                        1,
                        256,
                        1,
                        1,
                        0,
                        stream,
                        params.as_mut_ptr(),
                        std::ptr::null_mut(),
                    );
                    if rc != HIP_SUCCESS {
                        return Err(hip_err("turbovae_ncthw_f32_to_cl_f16 launch failed"));
                    }
                    Ok(())
                },
            )
        };
        ensure!(ok_in, "turbovae_ncthw_f32_to_cl_f16 enqueue failed");
        self.dev.record_launch();

        let t_stage = std::time::Instant::now();
        let mut x = self
            .conv_in
            .forward(&self.dev, self.module, &x_cl, b, t, h, w, false, None)?;
        let (mut cur_c, mut cur_t, mut cur_h, mut cur_w) = (self.conv_in.out_c, t, h, w);
        for res in &self.mid_resnets {
            x = self.resnet(&x, b, cur_c, cur_t, cur_h, cur_w, res)?;
        }
        sync_ms(t_stage, &self.dev, "conv_in+mid");

        for (bi, up) in self.up_blocks.iter().enumerate() {
            let tb = std::time::Instant::now();
            if let Some(res_in) = &up.conv_in {
                x = self.resnet(&x, b, cur_c, cur_t, cur_h, cur_w, res_in)?;
                cur_c = res_in.conv2.out_c;
            }
            if let Some((c2, tc_opt)) = &up.resample {
                if let Some(tc) = tc_opt {
                    let y = tc.forward(
                        &self.dev,
                        self.module,
                        &x,
                        b,
                        cur_t,
                        cur_h,
                        cur_w,
                        false,
                        None,
                    )?;
                    let drop = usize::from(is_first_chunk);
                    let next_t = cur_t * 2 - drop;
                    let total_t = b * cur_c * next_t * cur_h * cur_w;
                    let zt = self.dev.empty_u32(total_t.div_ceil(2));
                    let total_v4 = (total_t / 4) as c_uint;
                    let ch_v4 = (cur_c / 4) as c_uint;
                    let (it_u, ot_u, hw_u, d_u) = (
                        cur_t as c_uint,
                        next_t as c_uint,
                        (cur_h * cur_w) as c_uint,
                        drop as c_uint,
                    );
                    let f_tu = self.module.time_upsample_f16 as usize;
                    let ok_tu = unsafe {
                        launch_hip(
                            &self.dev,
                            &[y.handle.clone()],
                            &zt,
                            move |stream, [yp], op| {
                                let mut p_y = yp;
                                let mut p_o = op;
                                let mut ptv = total_v4;
                                let mut pcv = ch_v4;
                                let mut pit = it_u;
                                let mut pot = ot_u;
                                let mut phw = hw_u;
                                let mut pd = d_u;
                                let mut params: [*mut c_void; 8] = [
                                    (&mut p_y as *mut HipDevicePtr).cast(),
                                    (&mut p_o as *mut HipDevicePtr).cast(),
                                    (&mut ptv as *mut c_uint).cast(),
                                    (&mut pcv as *mut c_uint).cast(),
                                    (&mut pit as *mut c_uint).cast(),
                                    (&mut pot as *mut c_uint).cast(),
                                    (&mut phw as *mut c_uint).cast(),
                                    (&mut pd as *mut c_uint).cast(),
                                ];
                                let rc = (api.hip_module_launch_kernel)(
                                    f_tu as HipFunction,
                                    total_v4.div_ceil(256).max(1),
                                    1,
                                    1,
                                    256,
                                    1,
                                    1,
                                    0,
                                    stream,
                                    params.as_mut_ptr(),
                                    std::ptr::null_mut(),
                                );
                                if rc != HIP_SUCCESS {
                                    return Err(hip_err(
                                        "turbovae_time_upsample_cl_f16 launch failed",
                                    ));
                                }
                                Ok(())
                            },
                        )
                    };
                    ensure!(ok_tu, "turbovae_time_upsample_cl_f16 enqueue failed");
                    self.dev.record_launch();
                    x = zt;
                    cur_t = next_t;
                }
                x = c2.forward(
                    &self.dev,
                    self.module,
                    &x,
                    b,
                    cur_t,
                    cur_h,
                    cur_w,
                    true,
                    None,
                )?;
                cur_c = c2.out_c;
                cur_h *= 2;
                cur_w *= 2;
            }
            for res in &up.resnets {
                x = self.resnet(&x, b, cur_c, cur_t, cur_h, cur_w, res)?;
            }
            sync_ms(
                tb,
                &self.dev,
                &format!("up_block[{bi}] c={cur_c} t={cur_t} {cur_h}x{cur_w}"),
            );
        }

        let t_out = std::time::Instant::now();
        let rows = b * cur_t * cur_h * cur_w;
        x = self.rmsnorm_act_f16(&x, rows, cur_c, 1e-8, 1u32)?;
        x = self.conv_out.forward(
            &self.dev,
            self.module,
            &x,
            b,
            cur_t,
            cur_h,
            cur_w,
            false,
            None,
        )?;

        let p = self.config.patch_size;
        let out_c = self.conv_out.out_c / (p * p);
        let nh = cur_h * p;
        let nw = cur_w * p;
        let total_p = b * out_c * cur_t * nh * nw;
        let out = self.dev.empty_f32(total_p);
        let f_up = self.module.unpatchify_cl_f16 as usize;
        let (tp_u, oc_u, t_u, h_u, w_u, p_u) = (
            total_p as c_uint,
            out_c as c_uint,
            cur_t as c_uint,
            cur_h as c_uint,
            cur_w as c_uint,
            p as c_uint,
        );
        let ok_up = unsafe {
            launch_hip(
                &self.dev,
                &[x.handle.clone()],
                &out,
                move |stream, [xp], op| {
                    let mut p_x = xp;
                    let mut p_o = op;
                    let mut ptp = tp_u;
                    let mut poc = oc_u;
                    let mut pt = t_u;
                    let mut ph = h_u;
                    let mut pw = w_u;
                    let mut pp = p_u;
                    let mut params: [*mut c_void; 8] = [
                        (&mut p_x as *mut HipDevicePtr).cast(),
                        (&mut p_o as *mut HipDevicePtr).cast(),
                        (&mut ptp as *mut c_uint).cast(),
                        (&mut poc as *mut c_uint).cast(),
                        (&mut pt as *mut c_uint).cast(),
                        (&mut ph as *mut c_uint).cast(),
                        (&mut pw as *mut c_uint).cast(),
                        (&mut pp as *mut c_uint).cast(),
                    ];
                    let rc = (api.hip_module_launch_kernel)(
                        f_up as HipFunction,
                        tp_u.div_ceil(256).max(1),
                        1,
                        1,
                        256,
                        1,
                        1,
                        0,
                        stream,
                        params.as_mut_ptr(),
                        std::ptr::null_mut(),
                    );
                    if rc != HIP_SUCCESS {
                        return Err(hip_err(
                            "turbovae_unpatchify_cl_f16_to_ncthw_f32 launch failed",
                        ));
                    }
                    Ok(())
                },
            )
        };
        ensure!(
            ok_up,
            "turbovae_unpatchify_cl_f16_to_ncthw_f32 enqueue failed"
        );
        self.dev.record_launch();
        sync_ms(t_out, &self.dev, "conv_out+unpatchify");

        let host = self
            .dev
            .read_f32(&out)
            .map_err(|e| anyhow::anyhow!("read_f32 turbovae hip_wmma: {e}"))?;
        Ok((host, out_c, cur_t, nh, nw))
    }

    pub fn decode(
        &self,
        latents: &[f32],
        b: usize,
        frames: usize,
        h: usize,
        w: usize,
    ) -> Result<(Vec<f32>, usize, usize, usize, usize)> {
        let c = self.config.latent_channels;
        ensure!(
            latents.len() == b * c * frames * h * w,
            "latent buffer len mismatch"
        );
        let mut z = vec![0.0f32; latents.len()];
        for bi in 0..b {
            for ci in 0..c {
                let m = self.mean[ci];
                let s = self.std[ci];
                let off = (bi * c + ci) * frames * h * w;
                for i in 0..(frames * h * w) {
                    z[off + i] = latents[off + i] * s + m;
                }
            }
        }
        let first = self.config.first_chunk_size;
        let step = self.config.step_size;
        let t_ratio = self.config.temporal_compression_ratio;
        let overlap_px = t_ratio;
        let pad_frames = if frames < first {
            first - frames
        } else if !(frames - first).is_multiple_of(step) {
            step - (frames - first) % step
        } else {
            0
        };
        let total_t = frames + pad_frames;
        let z_pad = pad_last_latent_frame(&z, b, c, frames, h, w, pad_frames);

        if total_t == first {
            let (mut out, oc, ot, oh, ow) = self.decode_chunk(&z_pad, b, total_t, h, w, true)?;
            if pad_frames > 0 {
                let keep_t = ot.saturating_sub(pad_frames * t_ratio);
                out = slice_time(&out, b, oc, ot, oh, ow, 0, keep_t);
                return Ok((out, oc, keep_t, oh, ow));
            }
            return Ok((out, oc, ot, oh, ow));
        }

        let mut chunks: Vec<(Vec<f32>, usize)> = Vec::new();
        let (c0, oc, t0, oh, ow) = {
            let sub = slice_time(&z_pad, b, c, total_t, h, w, 0, first + 1);
            self.decode_chunk(&sub, b, first + 1, h, w, true)?
        };
        let keep0 = t0 - overlap_px;
        chunks.push((slice_time(&c0, b, oc, t0, oh, ow, 0, keep0), keep0));

        let mut i = first;
        while i < total_t {
            let is_last = i + step == total_t;
            let left = i - 1;
            let right = if is_last { i + step } else { i + step + 1 };
            let sub_t = right - left;
            let sub = slice_time(&z_pad, b, c, total_t, h, w, left, right);
            let (ck, _, tk, _, _) = self.decode_chunk(&sub, b, sub_t, h, w, false)?;
            let end_t = if is_last { tk } else { tk - overlap_px };
            let keep = end_t - overlap_px;
            chunks.push((slice_time(&ck, b, oc, tk, oh, ow, overlap_px, end_t), keep));
            i += step;
        }

        let mut out_t: usize = chunks.iter().map(|(_, tk)| *tk).sum();
        let mut out = concat_time(&chunks, b, oc, oh, ow);
        if pad_frames > 0 {
            let trim = pad_frames * t_ratio;
            let keep_t = out_t.saturating_sub(trim);
            out = slice_time(&out, b, oc, out_t, oh, ow, 0, keep_t);
            out_t = keep_t;
        }
        Ok((out, oc, out_t, oh, ow))
    }

    pub fn decode_chunked_with_callback<F>(
        &self,
        latents: &[f32],
        b: usize,
        frames: usize,
        h: usize,
        w: usize,
        mut on_chunk: F,
    ) -> Result<(usize, usize, usize, usize)>
    where
        F: FnMut(usize, Vec<f32>, usize, usize, usize, usize) -> Result<()>,
    {
        super::decode_sliding_chunks(
            &self.config,
            &self.mean,
            &self.std,
            latents,
            b,
            frames,
            h,
            w,
            |sub, b, sub_t, h, w, is_first| self.decode_chunk(sub, b, sub_t, h, w, is_first),
            &mut on_chunk,
        )
    }
}
