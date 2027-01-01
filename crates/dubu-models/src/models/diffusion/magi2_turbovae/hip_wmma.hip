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
