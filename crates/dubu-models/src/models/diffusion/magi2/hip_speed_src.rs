/// HIPRTC kernel source for MAGI-2 FP8 E4M3FN and W8A8 INT8 speed-quant GEMM/MoE.
pub(super) const KERNEL_BODY: &str = r#"
// MAGI-2 RDNA HIPRTC speed-quant GEMMs & MoE kernels:
// 1. FP8 E4M3FN -> 2^-8 * FP16 bit-exact 2-op decode (sc * 256.0f epilogue), 128x128x64 WMMA.
// 2. Pure-i32 W8A8 INT8 128x128x64 WMMA (LDK=80, 20 KiB LDS -> 3 WGs/CU on gfx1151).
// 3. Wave32-cooperative Multi-Head MoE FP8 E4M3 (sc*256) and W8A8 INT8 (i32 acc).

static __device__ __forceinline__ float decode_fp8_byte_x256_f32(uint8_t b) {
    const uint16_t raw = static_cast<uint16_t>(b);
    const uint16_t bits = ((raw & 0x80u) << 8) | ((raw & 0x7Fu) << 7);
    return f16_bits_to_f32(((raw & 0x7Fu) == 0x7Fu) ? 0u : bits);
}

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

extern "C" __global__ void __launch_bounds__(256)
magi2_cvt_f32_to_f16_vec4(const float4* __restrict__ src, uint2* __restrict__ dst, uint32_t n_vec4) {
    const uint32_t idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= n_vec4) return;
    const float4 v = src[idx];
    _Float16 h[4] = {
        static_cast<_Float16>(v.x), static_cast<_Float16>(v.y),
        static_cast<_Float16>(v.z), static_cast<_Float16>(v.w),
    };
    dst[idx] = *reinterpret_cast<const uint2*>(h);
}

extern "C" __global__ void __launch_bounds__(256)
magi2_fp8_gemm_128x128_bk64(
    const _Float16* __restrict__ X,
    const uint8_t* __restrict__ W_fp8,
    const float* __restrict__ w_scale,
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

    const int sr = tid >> 3;
    const int sq = tid & 7;

    auto ldA = [&](int k0, int r) -> uint4 {
        const int row = m0 + r;
        if (row < M) return *reinterpret_cast<const uint4*>(X + static_cast<int64_t>(row) * K + k0 + 8 * sq);
        return make_uint4(0, 0, 0, 0);
    };
    auto ldB = [&](int k0, int r) -> uint2 {
        const int row = n0 + r;
        if (row < N) return *reinterpret_cast<const uint2*>(W_fp8 + static_cast<int64_t>(row) * K + k0 + 8 * sq);
        return make_uint2(0, 0);
    };

    uint4 ra0, ra1, ra2, ra3;
    uint2 rb0, rb1, rb2, rb3;
    auto load_tile = [&](int k0) {
        ra0 = ldA(k0, sr); ra1 = ldA(k0, sr + 32); ra2 = ldA(k0, sr + 64); ra3 = ldA(k0, sr + 96);
        rb0 = ldB(k0, sr); rb1 = ldB(k0, sr + 32); rb2 = ldB(k0, sr + 64); rb3 = ldB(k0, sr + 96);
    };
    auto store_tile = [&]() {
        *reinterpret_cast<uint4*>(&sA[sr][8 * sq]) = ra0;
        *reinterpret_cast<uint4*>(&sA[sr + 32][8 * sq]) = ra1;
        *reinterpret_cast<uint4*>(&sA[sr + 64][8 * sq]) = ra2;
        *reinterpret_cast<uint4*>(&sA[sr + 96][8 * sq]) = ra3;
        *reinterpret_cast<uint4*>(&sB[sr][8 * sq]) = decode_fp8_u2_to_f16_u4(rb0);
        *reinterpret_cast<uint4*>(&sB[sr + 32][8 * sq]) = decode_fp8_u2_to_f16_u4(rb1);
        *reinterpret_cast<uint4*>(&sB[sr + 64][8 * sq]) = decode_fp8_u2_to_f16_u4(rb2);
        *reinterpret_cast<uint4*>(&sB[sr + 96][8 * sq]) = decode_fp8_u2_to_f16_u4(rb3);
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
            const float sc256 = w_scale[n] * 256.0f;
#pragma unroll
            for (int e = 0; e < 8; ++e) {
                const int m = m0 + 64 * wm + 16 * i + wmma_d_row(e, hi);
                if (m < M) {
                    Y[static_cast<int64_t>(m) * N + n] = acc[i][j][e] * sc256;
                }
            }
        }
    }
#endif
}

extern "C" __global__ void __launch_bounds__(256)
magi2_quant_x_i8_row(
    const float* __restrict__ X,
    int8_t* __restrict__ Q,
    float* __restrict__ x_scale,
    int rows,
    int cols)
{
    const int tid = threadIdx.x;
    const int lane = tid & 31;
    const int wave = tid >> 5;
    const int row = blockIdx.x * 8 + wave;
    if (row >= rows) return;

    const int cols4 = cols >> 2;
    const float4* xv = reinterpret_cast<const float4*>(X + static_cast<int64_t>(row) * cols);
    uint32_t* qv = reinterpret_cast<uint32_t*>(Q + static_cast<int64_t>(row) * cols);

    float max_a = 0.0f;
    for (int c = lane; c < cols4; c += 32) {
        const float4 v = xv[c];
        max_a = fmaxf(max_a, fmaxf(fmaxf(fabsf(v.x), fabsf(v.y)), fmaxf(fabsf(v.z), fabsf(v.w))));
    }
#pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        max_a = fmaxf(max_a, __shfl_xor(max_a, off, 32));
    }
    const float scale = (max_a > 0.0f) ? (max_a / 127.0f) : 1.0f;
    const float inv = 1.0f / scale;
    if (lane == 0) x_scale[row] = scale;

    for (int c = lane; c < cols4; c += 32) {
        const float4 v = xv[c];
        int8_t q[4] = {
            static_cast<int8_t>(fmaxf(-127.0f, fminf(127.0f, rintf(v.x * inv)))),
            static_cast<int8_t>(fmaxf(-127.0f, fminf(127.0f, rintf(v.y * inv)))),
            static_cast<int8_t>(fmaxf(-127.0f, fminf(127.0f, rintf(v.z * inv)))),
            static_cast<int8_t>(fmaxf(-127.0f, fminf(127.0f, rintf(v.w * inv)))),
        };
        uint32_t w;
        __builtin_memcpy(&w, q, 4);
        qv[c] = w;
    }
}

extern "C" __global__ void __launch_bounds__(256)
magi2_w8_gemm_128x128_bk64(
    const int8_t* __restrict__ X_i8,
    const float* __restrict__ x_scale,
    const int8_t* __restrict__ W_i8,
    const float* __restrict__ w_scale,
    float* __restrict__ Y,
    int M, int N, int K)
{
#if DUBU_HAS_WMMA
    using frag_t = typename WmmaI8Ops::frag_t;

    constexpr int BM = 128, BN = 128, BK = 64, LDK = 80, GM = 8;
    __shared__ int8_t sA[BM][LDK] __attribute__((aligned(16)));
    __shared__ int8_t sB[BN][LDK] __attribute__((aligned(16)));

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

    const int sr = tid >> 2;  // 0..63
    const int sq = tid & 3;   // 0..3 (16 i8 = 16 B uint4)

    auto ldA = [&](int k0, int r) -> uint4 {
        const int row = m0 + r;
        if (row < M) return *reinterpret_cast<const uint4*>(X_i8 + static_cast<int64_t>(row) * K + k0 + 16 * sq);
        return make_uint4(0, 0, 0, 0);
    };
    auto ldB = [&](int k0, int r) -> uint4 {
        const int row = n0 + r;
        if (row < N) return *reinterpret_cast<const uint4*>(W_i8 + static_cast<int64_t>(row) * K + k0 + 16 * sq);
        return make_uint4(0, 0, 0, 0);
    };

    uint4 ra0, ra1, rb0, rb1;
    auto load_tile = [&](int k0) {
        ra0 = ldA(k0, sr); ra1 = ldA(k0, sr + 64);
        rb0 = ldB(k0, sr); rb1 = ldB(k0, sr + 64);
    };
    auto store_tile = [&]() {
        *reinterpret_cast<uint4*>(&sA[sr][16 * sq]) = ra0;
        *reinterpret_cast<uint4*>(&sA[sr + 64][16 * sq]) = ra1;
        *reinterpret_cast<uint4*>(&sB[sr][16 * sq]) = rb0;
        *reinterpret_cast<uint4*>(&sB[sr + 64][16 * sq]) = rb1;
    };

    i32x8_t acc[4][2];
#pragma unroll
    for (int i = 0; i < 4; ++i)
#pragma unroll
        for (int j = 0; j < 2; ++j)
            acc[i][j] = i32x8_t{0, 0, 0, 0, 0, 0, 0, 0};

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
            const frag_t a0 = WmmaI8Ops::load_frag(&sA[ar + 0][ks + k_sub]);
            const frag_t a1 = WmmaI8Ops::load_frag(&sA[ar + 16][ks + k_sub]);
            const frag_t a2 = WmmaI8Ops::load_frag(&sA[ar + 32][ks + k_sub]);
            const frag_t a3 = WmmaI8Ops::load_frag(&sA[ar + 48][ks + k_sub]);
            const frag_t b0 = WmmaI8Ops::load_frag(&sB[br + 0][ks + k_sub]);
            const frag_t b1 = WmmaI8Ops::load_frag(&sB[br + 16][ks + k_sub]);
            acc[0][0] = WmmaI8Ops::mma(a0, b0, acc[0][0]);
            acc[1][0] = WmmaI8Ops::mma(a1, b0, acc[1][0]);
            acc[2][0] = WmmaI8Ops::mma(a2, b0, acc[2][0]);
            acc[3][0] = WmmaI8Ops::mma(a3, b0, acc[3][0]);
            acc[0][1] = WmmaI8Ops::mma(a0, b1, acc[0][1]);
            acc[1][1] = WmmaI8Ops::mma(a1, b1, acc[1][1]);
            acc[2][1] = WmmaI8Ops::mma(a2, b1, acc[2][1]);
            acc[3][1] = WmmaI8Ops::mma(a3, b1, acc[3][1]);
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
            const float ws = w_scale[n];
#pragma unroll
            for (int e = 0; e < 8; ++e) {
                const int m = m0 + 64 * wm + 16 * i + wmma_d_row(e, hi);
                if (m < M) {
                    Y[static_cast<int64_t>(m) * N + n] = static_cast<float>(acc[i][j][e]) * x_scale[m] * ws;
                }
            }
        }
    }
#endif
}

// Wave32-cooperative Multi-Head MoE forward with FP8 E4M3FN weights (sc * 256 bit-exact).
// One Wave32 (32 threads) handles one (row, head) slice; grid = (rows, num_heads, 1).
extern "C" __global__ void __launch_bounds__(32)
magi2_moe_forward_fp8(
    const float* __restrict__ X,
    const float* __restrict__ router_w,
    const float* __restrict__ expert_bias,
    const uint8_t* __restrict__ w_gate_up_fp8,
    const float* __restrict__ s_gate_up,
    const uint8_t* __restrict__ w_down_fp8,
    const float* __restrict__ s_down,
    float* __restrict__ out,
    int rows,
    int num_heads,
    int num_experts,
    int top_k,
    int d_head,
    int d_exp,
    float route_scale)
{
    const int r = static_cast<int>(blockIdx.x);
    const int h = static_cast<int>(blockIdx.y);
    if (r >= rows || h >= num_heads) return;

    const int lane = threadIdx.x;
    const int mid = num_heads * d_head;
    const int64_t x_base = static_cast<int64_t>(r) * mid + h * d_head;

    __shared__ float s_x[256];
    __shared__ float s_hid[256];
    __shared__ int top_ids[16];
    __shared__ float top_scores[16];
    __shared__ float top_biased[16];
    __shared__ float norm_val;

    for (int j = lane; j < d_head; j += 32) {
        s_x[j] = X[x_base + j];
        out[x_base + j] = 0.0f;
    }
    if (lane == 0) {
        for (int k = 0; k < top_k; ++k) {
            top_ids[k] = 0;
            top_scores[k] = 0.0f;
            top_biased[k] = -1.0e30f;
        }
    }
    __syncwarp();

    for (int e = 0; e < num_experts; ++e) {
        const int64_t r_off = static_cast<int64_t>(h * num_experts + e) * d_head;
        float partial = 0.0f;
        for (int j = lane; j < d_head; j += 32) {
            partial += s_x[j] * router_w[r_off + j];
        }
#pragma unroll
        for (int off = 16; off > 0; off >>= 1) {
            partial += __shfl_xor(partial, off, 32);
        }
        if (lane == 0) {
            const float s = 1.0f / (1.0f + __expf(-partial));
            const float b = s + expert_bias[h * num_experts + e];
            int pos = top_k;
            for (int k = 0; k < top_k; ++k) {
                if (b > top_biased[k]) {
                    pos = k;
                    break;
                }
            }
            if (pos < top_k) {
                for (int m = top_k - 1; m > pos; --m) {
                    top_ids[m] = top_ids[m - 1];
                    top_scores[m] = top_scores[m - 1];
                    top_biased[m] = top_biased[m - 1];
                }
                top_ids[pos] = e;
                top_scores[pos] = s;
                top_biased[pos] = b;
            }
        }
    }
    __syncwarp();
    if (lane == 0) {
        float sum_s = 0.0f;
        for (int k = 0; k < top_k; ++k) sum_s += top_scores[k];
        norm_val = fmaxf(sum_s, 1.0e-12f);
    }
    __syncwarp();
    const float norm = norm_val;

    for (int k_sel = 0; k_sel < top_k; ++k_sel) {
        const int e = top_ids[k_sel];
        const float wt = (top_scores[k_sel] / norm) * route_scale;
        const int64_t he = static_cast<int64_t>(h * num_experts + e);
        const int64_t gu_row0 = he * (2 * d_exp);
        const int64_t dn_row0 = he * d_head;

        for (int k = lane; k < d_exp; k += 32) {
            const int64_t g_row = gu_row0 + k;
            const int64_t u_row = gu_row0 + d_exp + k;
            const uint8_t* wg = w_gate_up_fp8 + g_row * d_head;
            const uint8_t* wu = w_gate_up_fp8 + u_row * d_head;
            float dg = 0.0f;
            float du = 0.0f;
            for (int j = 0; j < d_head; ++j) {
                const float xv = s_x[j];
                dg += xv * decode_fp8_byte_x256_f32(wg[j]);
                du += xv * decode_fp8_byte_x256_f32(wu[j]);
            }
            dg *= s_gate_up[g_row] * 256.0f;
            du *= s_gate_up[u_row] * 256.0f;
            const float gc = fminf(dg, 7.0f);
            const float uc = fminf(fmaxf(du, -7.0f), 7.0f);
            s_hid[k] = gc * (1.0f / (1.0f + __expf(-1.702f * gc))) * (uc + 1.0f);
        }
        __syncwarp();

        for (int j = lane; j < d_head; j += 32) {
            const int64_t d_row = dn_row0 + j;
            const uint8_t* wd = w_down_fp8 + d_row * d_exp;
            float acc = 0.0f;
            for (int kk = 0; kk < d_exp; ++kk) {
                acc += s_hid[kk] * decode_fp8_byte_x256_f32(wd[kk]);
            }
            out[x_base + j] += wt * acc * (s_down[d_row] * 256.0f);
        }
        __syncwarp();
    }
}

// Wave32-cooperative Multi-Head MoE forward with W8A8 INT8 (int32 accumulation).
// Quantizes both per-(row,head) input x and per-expert hidden activation in LDS.
extern "C" __global__ void __launch_bounds__(32)
magi2_moe_forward_w8(
    const float* __restrict__ X,
    const float* __restrict__ router_w,
    const float* __restrict__ expert_bias,
    const int8_t* __restrict__ w_gate_up_i8,
    const float* __restrict__ s_gate_up,
    const int8_t* __restrict__ w_down_i8,
    const float* __restrict__ s_down,
    float* __restrict__ out,
    int rows,
    int num_heads,
    int num_experts,
    int top_k,
    int d_head,
    int d_exp,
    float route_scale)
{
    const int r = static_cast<int>(blockIdx.x);
    const int h = static_cast<int>(blockIdx.y);
    if (r >= rows || h >= num_heads) return;

    const int lane = threadIdx.x;
    const int mid = num_heads * d_head;
    const int64_t x_base = static_cast<int64_t>(r) * mid + h * d_head;

    __shared__ float s_x[256];
    __shared__ int8_t s_x_q[256];
    __shared__ float s_hid[256];
    __shared__ int8_t s_hid_q[256];
    __shared__ float s_x_scale;
    __shared__ float s_hid_scale;
    __shared__ int top_ids[16];
    __shared__ float top_scores[16];
    __shared__ float top_biased[16];
    __shared__ float norm_val;

    float xmax = 0.0f;
    for (int j = lane; j < d_head; j += 32) {
        const float xv = X[x_base + j];
        s_x[j] = xv;
        out[x_base + j] = 0.0f;
        xmax = fmaxf(xmax, fabsf(xv));
    }
#pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        xmax = fmaxf(xmax, __shfl_xor(xmax, off, 32));
    }
    const float xs = (xmax > 0.0f) ? (xmax / 127.0f) : 1.0f;
    const float xinv = 1.0f / xs;
    if (lane == 0) {
        s_x_scale = xs;
        for (int k = 0; k < top_k; ++k) {
            top_ids[k] = 0;
            top_scores[k] = 0.0f;
            top_biased[k] = -1.0e30f;
        }
    }
    for (int j = lane; j < d_head; j += 32) {
        s_x_q[j] = static_cast<int8_t>(fmaxf(-127.0f, fminf(127.0f, rintf(s_x[j] * xinv))));
    }
    __syncwarp();

    for (int e = 0; e < num_experts; ++e) {
        const int64_t r_off = static_cast<int64_t>(h * num_experts + e) * d_head;
        float partial = 0.0f;
        for (int j = lane; j < d_head; j += 32) {
            partial += s_x[j] * router_w[r_off + j];
        }
#pragma unroll
        for (int off = 16; off > 0; off >>= 1) {
            partial += __shfl_xor(partial, off, 32);
        }
        if (lane == 0) {
            const float s = 1.0f / (1.0f + __expf(-partial));
            const float b = s + expert_bias[h * num_experts + e];
            int pos = top_k;
            for (int k = 0; k < top_k; ++k) {
                if (b > top_biased[k]) {
                    pos = k;
                    break;
                }
            }
            if (pos < top_k) {
                for (int m = top_k - 1; m > pos; --m) {
                    top_ids[m] = top_ids[m - 1];
                    top_scores[m] = top_scores[m - 1];
                    top_biased[m] = top_biased[m - 1];
                }
                top_ids[pos] = e;
                top_scores[pos] = s;
                top_biased[pos] = b;
            }
        }
    }
    __syncwarp();
    if (lane == 0) {
        float sum_s = 0.0f;
        for (int k = 0; k < top_k; ++k) sum_s += top_scores[k];
        norm_val = fmaxf(sum_s, 1.0e-12f);
    }
    __syncwarp();
    const float norm = norm_val;
    const float xsc = s_x_scale;

    for (int k_sel = 0; k_sel < top_k; ++k_sel) {
        const int e = top_ids[k_sel];
        const float wt = (top_scores[k_sel] / norm) * route_scale;
        const int64_t he = static_cast<int64_t>(h * num_experts + e);
        const int64_t gu_row0 = he * (2 * d_exp);
        const int64_t dn_row0 = he * d_head;

        float hmax = 0.0f;
        for (int k = lane; k < d_exp; k += 32) {
            const int64_t g_row = gu_row0 + k;
            const int64_t u_row = gu_row0 + d_exp + k;
            const int8_t* wg = w_gate_up_i8 + g_row * d_head;
            const int8_t* wu = w_gate_up_i8 + u_row * d_head;
            int32_t ig = 0;
            int32_t iu = 0;
            for (int j = 0; j < d_head; ++j) {
                const int32_t xq = static_cast<int32_t>(s_x_q[j]);
                ig += xq * static_cast<int32_t>(wg[j]);
                iu += xq * static_cast<int32_t>(wu[j]);
            }
            const float dg = static_cast<float>(ig) * xsc * s_gate_up[g_row];
            const float du = static_cast<float>(iu) * xsc * s_gate_up[u_row];
            const float gc = fminf(dg, 7.0f);
            const float uc = fminf(fmaxf(du, -7.0f), 7.0f);
            const float hv = gc * (1.0f / (1.0f + __expf(-1.702f * gc))) * (uc + 1.0f);
            s_hid[k] = hv;
            hmax = fmaxf(hmax, fabsf(hv));
        }
#pragma unroll
        for (int off = 16; off > 0; off >>= 1) {
            hmax = fmaxf(hmax, __shfl_xor(hmax, off, 32));
        }
        const float hs = (hmax > 0.0f) ? (hmax / 127.0f) : 1.0f;
        const float hinv = 1.0f / hs;
        if (lane == 0) s_hid_scale = hs;
        for (int k = lane; k < d_exp; k += 32) {
            s_hid_q[k] = static_cast<int8_t>(fmaxf(-127.0f, fminf(127.0f, rintf(s_hid[k] * hinv))));
        }
        __syncwarp();
        const float hsc = s_hid_scale;

        for (int j = lane; j < d_head; j += 32) {
            const int64_t d_row = dn_row0 + j;
            const int8_t* wd = w_down_i8 + d_row * d_exp;
            int32_t acc = 0;
            for (int kk = 0; kk < d_exp; ++kk) {
                acc += static_cast<int32_t>(s_hid_q[kk]) * static_cast<int32_t>(wd[kk]);
            }
            out[x_base + j] += wt * static_cast<float>(acc) * hsc * s_down[d_row];
        }
        __syncwarp();
    }
}
"#;
