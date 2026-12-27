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

static __device__ __forceinline__ uint32_t swar_uprog24_4(uint32_t ph_b, uint32_t pl_b) {
    const uint32_t mh = (ph_b & 0x03u) | ((ph_b & 0x0Cu) << 6)
                      | ((ph_b & 0x30u) << 12) | ((ph_b & 0xC0u) << 18);
    const uint32_t ml = (pl_b & 0x03u) | ((pl_b & 0x0Cu) << 6)
                      | ((pl_b & 0x30u) << 12) | ((pl_b & 0xC0u) << 18);
    const uint32_t t = (mh << 3) | (ml << 1) | 0x01010101u;
    return (t & 0x0F0F0F0Fu) | (((~t) & 0x10101010u) * 0x0Fu);
}

static __device__ __forceinline__ uint4 unpack_uprog24_half_i8(uint32_t ph, uint32_t pl) {
    return make_uint4(
        swar_uprog24_4(ph, pl),
        swar_uprog24_4(ph >> 8, pl >> 8),
        swar_uprog24_4(ph >> 16, pl >> 16),
        swar_uprog24_4(ph >> 24, pl >> 24));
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

