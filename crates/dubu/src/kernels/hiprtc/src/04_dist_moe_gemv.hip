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
    uint32_t t = __umul24(w & 0xFFu, 0x1001u) & 0x000F000Fu;
    return __umul24(t, 0x41u) & 0x03030303u;
}

__device__ __forceinline__ uint32_t spread2_x4_shl1(uint32_t w) {
    uint32_t t = __umul24(w & 0xFFu, 0x1001u) & 0x000F000Fu;
    return __umul24(t, 0x82u) & 0x06060606u;
}

__device__ __forceinline__ uint32_t spread2_x4_shl2(uint32_t w) {
    uint32_t t = __umul24(w & 0xFFu, 0x1001u) & 0x000F000Fu;
    return __umul24(t, 0x104u) & 0x0C0C0C0Cu;
}

__device__ __forceinline__ uint32_t spread1_x4(uint32_t w) {
    return __umul24(w & 0x0Fu, 0x00204081u) & 0x01010101u;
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
    } else if (act_type == 5) {
        float sg = g / (1.0f + expf(-g));
        float gc = (p1 > 0.0f) ? fminf(sg, p1) : sg;
        float uc = (p1 > 0.0f) ? fmaxf(fminf(u, p1), -p1) : u;
        return gc * uc;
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
        acc = sdot4_i8(spread2_x4_shl1(w0)       | spread1_x4(m),       xv0.x, acc);
        acc = sdot4_i8(spread2_x4_shl1(w0 >> 8)  | spread1_x4(m >> 4),  xv0.y, acc);
        acc = sdot4_i8(spread2_x4_shl1(w0 >> 16) | spread1_x4(m >> 8),  xv0.z, acc);
        acc = sdot4_i8(spread2_x4_shl1(w0 >> 24) | spread1_x4(m >> 12), xv0.w, acc);
        acc = sdot4_i8(spread2_x4_shl1(w1)       | spread1_x4(m >> 16), xv1.x, acc);
        acc = sdot4_i8(spread2_x4_shl1(w1 >> 8)  | spread1_x4(m >> 20), xv1.y, acc);
        acc = sdot4_i8(spread2_x4_shl1(w1 >> 16) | spread1_x4(m >> 24), xv1.z, acc);
        acc = sdot4_i8(spread2_x4_shl1(w1 >> 24) | spread1_x4(m >> 28), xv1.w, acc);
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
    acc = sdot4_i8(spread2_x4_shl2(h.x)       | spread2_x4(l.x),       xv0.x, acc);
    acc = sdot4_i8(spread2_x4_shl2(h.x >> 8)  | spread2_x4(l.x >> 8),  xv0.y, acc);
    acc = sdot4_i8(spread2_x4_shl2(h.x >> 16) | spread2_x4(l.x >> 16), xv0.z, acc);
    acc = sdot4_i8(spread2_x4_shl2(h.x >> 24) | spread2_x4(l.x >> 24), xv0.w, acc);
    acc = sdot4_i8(spread2_x4_shl2(h.y)       | spread2_x4(l.y),       xv1.x, acc);
    acc = sdot4_i8(spread2_x4_shl2(h.y >> 8)  | spread2_x4(l.y >> 8),  xv1.y, acc);
    acc = sdot4_i8(spread2_x4_shl2(h.y >> 16) | spread2_x4(l.y >> 16), xv1.z, acc);
    acc = sdot4_i8(spread2_x4_shl2(h.y >> 24) | spread2_x4(l.y >> 24), xv1.w, acc);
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
        const bool two_per_wave = (bpr <= 32);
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
template <bool HAS_GATE>
__device__ __forceinline__ void moe_stage1_uprog24_sdot4_w32_impl(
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

    const int r0_base = row0;
    const size_t gbp_off = exp * static_cast<size_t>(gu_bp_v2_stride);
    const size_t gsc_off = exp * static_cast<size_t>(gu_sc_stride);
    const size_t x_qs_off = static_cast<size_t>(t * bpr) * 2u;
    const size_t x_sc_off = static_cast<size_t>(t * bpr);

    // Split into 2 sequential row-pairs to stay <= 96 VGPR (16 waves/SIMD on gfx1151),
    // while issuing all gate+up weight loads upfront inside each loop iteration for MLP.
#pragma unroll 1
    for (int pair = 0; pair < 2; ++pair) {
        float g0 = 0.0f, g1 = 0.0f, u0 = 0.0f, u1 = 0.0f;
        const int pr0 = r0_base + pair * 2;
        if (pr0 < d_ff) {
            const int pr1 = (pr0 + 1 < d_ff) ? (pr0 + 1) : pr0;
            const uint32_t s_sh = static_cast<uint32_t>(pair * 16);
            const size_t p0_base = gbp_off + static_cast<size_t>(pr0 * bpr);
            const size_t p1_base = gbp_off + static_cast<size_t>(pr1 * bpr);
            const size_t sc_base = gsc_off + static_cast<size_t>(rq * bpr);
            for (int b_idx = lane; b_idx < bpr; b_idx += 32) {
                const size_t o0 = p0_base + static_cast<size_t>(b_idx);
                const size_t o1 = p1_base + static_cast<size_t>(b_idx);
                const size_t sco = sc_base + static_cast<size_t>(b_idx);
                const uint4 xv0 = x_q8_qs[x_qs_off + static_cast<size_t>(b_idx) * 2u];
                const uint4 xv1 = x_q8_qs[x_qs_off + static_cast<size_t>(b_idx) * 2u + 1u];
                const float xd = x_q8_scales[x_sc_off + static_cast<size_t>(b_idx)];
                const float x_bias = 7.5f * static_cast<float>(x_q8_sums[x_sc_off + static_cast<size_t>(b_idx)]);
                const uint2 uh0 = up_hi[o0], ul0 = up_lo[o0];
                const uint2 uh1 = up_hi[o1], ul1 = up_lo[o1];
                const uint32_t usp = up_sc[sco];
                if constexpr (HAS_GATE) {
                    const uint2 gh0 = gate_hi[o0], gl0 = gate_lo[o0];
                    const uint2 gh1 = gate_hi[o1], gl1 = gate_lo[o1];
                    const uint32_t gsp = gate_sc[sco];
                    g0 = fmaf(unpack_ue5m3_f32(gsp >> s_sh)       * xd, static_cast<float>(uprog24_dot_blk32(gh0, gl0, xv0, xv1)) - x_bias, g0);
                    g1 = fmaf(unpack_ue5m3_f32(gsp >> (s_sh + 8)) * xd, static_cast<float>(uprog24_dot_blk32(gh1, gl1, xv0, xv1)) - x_bias, g1);
                }
                u0 = fmaf(unpack_ue5m3_f32(usp >> s_sh)       * xd, static_cast<float>(uprog24_dot_blk32(uh0, ul0, xv0, xv1)) - x_bias, u0);
                u1 = fmaf(unpack_ue5m3_f32(usp >> (s_sh + 8)) * xd, static_cast<float>(uprog24_dot_blk32(uh1, ul1, xv0, xv1)) - x_bias, u1);
            }
        }
        const float sg0 = HAS_GATE ? wave32_sum(g0) : 0.0f;
        const float sg1 = HAS_GATE ? wave32_sum(g1) : 0.0f;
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

extern "C" __global__ void __launch_bounds__(256)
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
    if (act_type != 4) {
        moe_stage1_uprog24_sdot4_w32_impl<true>(
            gate_hi, gate_lo, gate_sc, up_hi, up_lo, up_sc,
            x_q8_qs, x_q8_scales, x_q8_sums, top_idx,
            act_q8_qs, act_q8_scales, act_q8_sums,
            d_ff, h, k_used, gu_bp_v2_stride, gu_sc_stride,
            alpha, limit, act_type);
    } else {
        moe_stage1_uprog24_sdot4_w32_impl<false>(
            gate_hi, gate_lo, gate_sc, up_hi, up_lo, up_sc,
            x_q8_qs, x_q8_scales, x_q8_sums, top_idx,
            act_q8_qs, act_q8_scales, act_q8_sums,
            d_ff, h, k_used, gu_bp_v2_stride, gu_sc_stride,
            alpha, limit, act_type);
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
        const bool two_per_wave = (bpr <= 32);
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

__device__ __forceinline__ int32_t u3_dot_blk32_scalar(
    uint32_t w0, uint32_t w1, uint32_t m, uint4 xv0, uint4 xv1)
{
    int32_t acc = 0;
    acc = sdot4_i8(spread2_x4_shl1(w0)       | spread1_x4(m),       xv0.x, acc);
    acc = sdot4_i8(spread2_x4_shl1(w0 >> 8)  | spread1_x4(m >> 4),  xv0.y, acc);
    acc = sdot4_i8(spread2_x4_shl1(w0 >> 16) | spread1_x4(m >> 8),  xv0.z, acc);
    acc = sdot4_i8(spread2_x4_shl1(w0 >> 24) | spread1_x4(m >> 12), xv0.w, acc);
    acc = sdot4_i8(spread2_x4_shl1(w1)       | spread1_x4(m >> 16), xv1.x, acc);
    acc = sdot4_i8(spread2_x4_shl1(w1 >> 8)  | spread1_x4(m >> 20), xv1.y, acc);
    acc = sdot4_i8(spread2_x4_shl1(w1 >> 16) | spread1_x4(m >> 24), xv1.z, acc);
    acc = sdot4_i8(spread2_x4_shl1(w1 >> 24) | spread1_x4(m >> 28), xv1.w, acc);
    return acc;
}

// 5a. Dense B=1 Row-Pair uint2 U_SPQ3_LDLQ (DQ3X) fused sdot4 + 16-entry BF16 outlier rescue
extern "C" __global__ void __launch_bounds__(128)
gemv_uspq3_sdot4_w32(
    const uint2* __restrict__ plane_b2,
    const uint2* __restrict__ plane_b1,
    const uint32_t* __restrict__ scales,
    const uint32_t* __restrict__ outliers,
    const uint4* __restrict__ x_qs,
    const float* __restrict__ x_scales,
    const int32_t* __restrict__ x_sums,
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

    float a0 = 0.0f, a1 = 0.0f;
    if (row0 < rows) {
        const size_t sc_row = static_cast<size_t>(rq) * static_cast<size_t>(bpr);
        for (int b_idx = lane; b_idx < bpr; b_idx += 32) {
            const size_t blk_off = sc_row + static_cast<size_t>(b_idx);
            const uint4 xv0 = x_qs[static_cast<size_t>(b_idx) * 2u];
            const uint4 xv1 = x_qs[static_cast<size_t>(b_idx) * 2u + 1u];
            const uint2 v2_0 = plane_b2[(blk_off * 2u) * 2u + static_cast<size_t>(sub)];
            const uint2 v2_1 = plane_b2[(blk_off * 2u + 1u) * 2u + static_cast<size_t>(sub)];
            const uint2 v1 = plane_b1[blk_off * 2u + static_cast<size_t>(sub)];
            const uint32_t sp = scales[blk_off];
            const float xd = x_scales[b_idx];
            const float x_bias = 3.5f * static_cast<float>(x_sums[b_idx]);
            a0 = fmaf(unpack_ue5m3_f32(sp >> s_sh)       * xd, static_cast<float>(u3_dot_blk32_scalar(v2_0.x, v2_1.x, v1.x, xv0, xv1)) - x_bias, a0);
            a1 = fmaf(unpack_ue5m3_f32(sp >> (s_sh + 8)) * xd, static_cast<float>(u3_dot_blk32_scalar(v2_0.y, v2_1.y, v1.y, xv0, xv1)) - x_bias, a1);
        }
    }

    const float r0 = wave32_sum(a0);
    const float r1 = wave32_sum(a1);
    const int8_t* x_q8 = reinterpret_cast<const int8_t*>(x_qs);
    float ov0 = 0.0f, ov1 = 0.0f;
    if (row0 < rows && lane < 16) {
        const uint32_t e0 = outliers[static_cast<size_t>(row0) * 16u + static_cast<size_t>(lane)];
        const int c0 = static_cast<int>(e0 & 0xFFFFu);
        const float d0 = __uint_as_float(e0 & 0xFFFF0000u);
        if (c0 < cols && d0 != 0.0f) {
            ov0 = d0 * (static_cast<float>(static_cast<int32_t>(x_q8[c0])) * x_scales[c0 >> 5]);
        }
        if (row0 + 1 < rows) {
            const uint32_t e1 = outliers[static_cast<size_t>(row0 + 1) * 16u + static_cast<size_t>(lane)];
            const int c1 = static_cast<int>(e1 & 0xFFFFu);
            const float d1 = __uint_as_float(e1 & 0xFFFF0000u);
            if (c1 < cols && d1 != 0.0f) {
                ov1 = d1 * (static_cast<float>(static_cast<int32_t>(x_q8[c1])) * x_scales[c1 >> 5]);
            }
        }
    }
    const float corr0 = wave32_sum(ov0);
    const float corr1 = wave32_sum(ov1);
    if (lane == 0 && row0 < rows) {
        out[row0] = r0 + corr0;
        if (row0 + 1 < rows) out[row0 + 1] = r1 + corr1;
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

// Phase 4: Wave32 sudot4 B=1 Decode GEMVs for Q4_K Direct, Q6_K SoA, and Q8_0 SoA (graph-capture safe)

__device__ __forceinline__ uint4 decode_q4k_direct_scales_w32(
    uint32_t sw0, uint32_t sw1, uint32_t sw2, int chunk)
{
    const bool is_hi = (chunk >= 2);
    const uint32_t sh = static_cast<uint32_t>((chunk & 1) * 16);
    const uint32_t s0_lo = (sw0 >> sh) & 63u;
    const uint32_t m0_lo = (sw1 >> sh) & 63u;
    const uint32_t s1_lo = (sw0 >> (sh + 8u)) & 63u;
    const uint32_t m1_lo = (sw1 >> (sh + 8u)) & 63u;
    const uint32_t sw2_h = sw2 >> sh;
    const uint32_t s0_hi = (sw2_h & 0x0Fu) | (((sw0 >> (sh + 6u)) & 3u) << 4u);
    const uint32_t m0_hi = ((sw2_h >> 4u) & 0x0Fu) | (((sw1 >> (sh + 6u)) & 3u) << 4u);
    const uint32_t s1_hi = ((sw2_h >> 8u) & 0x0Fu) | (((sw0 >> (sh + 14u)) & 3u) << 4u);
    const uint32_t m1_hi = ((sw2_h >> 12u) & 0x0Fu) | (((sw1 >> (sh + 14u)) & 3u) << 4u);
    return make_uint4(
        is_hi ? s0_hi : s0_lo,
        is_hi ? m0_hi : m0_lo,
        is_hi ? s1_hi : s1_lo,
        is_hi ? m1_hi : m1_lo);
}

__device__ __forceinline__ float q4k_direct_chunk_dot_f32(
    uint4 hdr, uint4 qv0, uint4 qv1, int chunk,
    uint4 xq_lo0, uint4 xq_lo1, uint4 xq_hi0, uint4 xq_hi1,
    float x_s_lo, float x_s_hi, float sum_lo, float sum_hi)
{
    const float d = f16_bits_to_f32(static_cast<uint16_t>(hdr.x & 0xFFFFu));
    const float dmin = f16_bits_to_f32(static_cast<uint16_t>(hdr.x >> 16));
    const uint4 sc = decode_q4k_direct_scales_w32(hdr.y, hdr.z, hdr.w, chunk);
    int32_t dot_lo = 0;
    int32_t dot_hi = 0;
    dot_lo = sdot4_i8(qv0.x & 0x0F0F0F0Fu, xq_lo0.x, dot_lo);
    dot_hi = sdot4_i8((qv0.x >> 4) & 0x0F0F0F0Fu, xq_hi0.x, dot_hi);
    dot_lo = sdot4_i8(qv0.y & 0x0F0F0F0Fu, xq_lo0.y, dot_lo);
    dot_hi = sdot4_i8((qv0.y >> 4) & 0x0F0F0F0Fu, xq_hi0.y, dot_hi);
    dot_lo = sdot4_i8(qv0.z & 0x0F0F0F0Fu, xq_lo0.z, dot_lo);
    dot_hi = sdot4_i8((qv0.z >> 4) & 0x0F0F0F0Fu, xq_hi0.z, dot_hi);
    dot_lo = sdot4_i8(qv0.w & 0x0F0F0F0Fu, xq_lo0.w, dot_lo);
    dot_hi = sdot4_i8((qv0.w >> 4) & 0x0F0F0F0Fu, xq_hi0.w, dot_hi);
    dot_lo = sdot4_i8(qv1.x & 0x0F0F0F0Fu, xq_lo1.x, dot_lo);
    dot_hi = sdot4_i8((qv1.x >> 4) & 0x0F0F0F0Fu, xq_hi1.x, dot_hi);
    dot_lo = sdot4_i8(qv1.y & 0x0F0F0F0Fu, xq_lo1.y, dot_lo);
    dot_hi = sdot4_i8((qv1.y >> 4) & 0x0F0F0F0Fu, xq_hi1.y, dot_hi);
    dot_lo = sdot4_i8(qv1.z & 0x0F0F0F0Fu, xq_lo1.z, dot_lo);
    dot_hi = sdot4_i8((qv1.z >> 4) & 0x0F0F0F0Fu, xq_hi1.z, dot_hi);
    dot_lo = sdot4_i8(qv1.w & 0x0F0F0F0Fu, xq_lo1.w, dot_lo);
    dot_hi = sdot4_i8((qv1.w >> 4) & 0x0F0F0F0Fu, xq_hi1.w, dot_hi);
    const float lo_val = fmaf(d * static_cast<float>(sc.x), static_cast<float>(dot_lo),
                              -(dmin * static_cast<float>(sc.y)) * sum_lo);
    const float hi_val = fmaf(d * static_cast<float>(sc.z), static_cast<float>(dot_hi),
                              -(dmin * static_cast<float>(sc.w)) * sum_hi);
    return fmaf(x_s_lo, lo_val, x_s_hi * hi_val);
}

// Broadcast 16 B Q4_K super-block header from lane (lane & ~3) to all 4 chunk lanes (75% fewer header loads).
__device__ __forceinline__ uint4 load_q4k_hdr_shfl(
    const uint4* __restrict__ raw_v4, size_t off, int lane)
{
    uint4 h = ((lane & 3) == 0) ? raw_v4[off] : make_uint4(0u, 0u, 0u, 0u);
    const int src = lane & ~3;
    h.x = __shfl(h.x, src, 32);
    h.y = __shfl(h.y, src, 32);
    h.z = __shfl(h.z, src, 32);
    h.w = __shfl(h.w, src, 32);
    return h;
}

// 10. Dense B=1 Row-Pair raw GGML Q4_K x Q8_1 (pre-summed) sudot4 GEMV (4 waves/WG = 8 rows)
// Sequential row0 then row1 inside the K loop keeps VGPRs <= 64 (16 waves/CU) while sharing x_qs.
extern "C" __global__ void __launch_bounds__(128)
gemv_q4k_direct_q8_1_sums_b1_sdot4_w32(
    const uint4* __restrict__ raw_v4,
    const uint4* __restrict__ x_qs,
    const float* __restrict__ x_scales,
    const int32_t* __restrict__ x_sums,
    float* __restrict__ out,
    int rows, int cols)
{
    const int wave = static_cast<int>(threadIdx.x) >> 5;
    const int lane = static_cast<int>(threadIdx.x) & 31;
    const int row0 = (static_cast<int>(blockIdx.x) * 4 + wave) * 2;
    const int bpr = cols >> 8;
    const int c_end = bpr * 4;
    const size_t row_v4 = static_cast<size_t>(bpr * 9);

    float acc0 = 0.0f, acc1 = 0.0f;
    if (row0 < rows) {
        const bool has_r1 = (row0 + 1 < rows);
        const size_t r0_base = static_cast<size_t>(row0) * row_v4;
        const size_t r1_base = has_r1 ? (r0_base + row_v4) : r0_base;
        for (int c_idx = lane; c_idx < c_end; c_idx += 32) {
            const int b_idx = c_idx >> 2;
            const int chunk = c_idx & 3;
            const size_t sb_off = static_cast<size_t>(b_idx * 9);
            const size_t q_off = sb_off + static_cast<size_t>(1 + chunk * 2);
            const int q8_lo = b_idx * 8 + chunk * 2;
            const int q8_hi = q8_lo + 1;
            const uint4 xq_lo0 = x_qs[static_cast<size_t>(q8_lo) * 2u];
            const uint4 xq_lo1 = x_qs[static_cast<size_t>(q8_lo) * 2u + 1u];
            const uint4 xq_hi0 = x_qs[static_cast<size_t>(q8_hi) * 2u];
            const uint4 xq_hi1 = x_qs[static_cast<size_t>(q8_hi) * 2u + 1u];
            const float x_s_lo = x_scales[q8_lo];
            const float x_s_hi = x_scales[q8_hi];
            const float sum_lo = static_cast<float>(x_sums[q8_lo]);
            const float sum_hi = static_cast<float>(x_sums[q8_hi]);

            const uint4 h0 = load_q4k_hdr_shfl(raw_v4, r0_base + sb_off, lane);
            const uint4 a0 = raw_v4[r0_base + q_off];
            const uint4 a1 = raw_v4[r0_base + q_off + 1u];
            acc0 += q4k_direct_chunk_dot_f32(h0, a0, a1, chunk, xq_lo0, xq_lo1, xq_hi0, xq_hi1, x_s_lo, x_s_hi, sum_lo, sum_hi);

            const uint4 h1 = load_q4k_hdr_shfl(raw_v4, r1_base + sb_off, lane);
            const uint4 b0 = raw_v4[r1_base + q_off];
            const uint4 b1 = raw_v4[r1_base + q_off + 1u];
            acc1 += q4k_direct_chunk_dot_f32(h1, b0, b1, chunk, xq_lo0, xq_lo1, xq_hi0, xq_hi1, x_s_lo, x_s_hi, sum_lo, sum_hi);
        }
    }

    const float s0 = wave32_sum(acc0);
    const float s1 = wave32_sum(acc1);
    if (lane == 0 && row0 < rows) {
        out[row0] = s0;
        if (row0 + 1 < rows) out[row0 + 1] = s1;
    }
}

__device__ __forceinline__ float gelu_tanh_f32(float g) {
    const float k = 0.7978846f;
    const float inner = k * (g + 0.044715f * g * g * g);
    return 0.5f * g * (1.0f + tanh_safe_f32(inner));
}

// Two-pass contiguous Row-Pair (2 rows/wave, 8 rows/WG) with __shfl Q4_K header broadcast:
// streams 2 contiguous gate rows then 2 contiguous up rows (zero 4-way DRAM thrashing, x_qs L1-hot).
template <int USE_SWIGLU>
__device__ __forceinline__ void gemv_q4k_direct_q8_1_gate_up_act_impl(
    const uint4* __restrict__ g_raw_v4,
    const uint4* __restrict__ u_raw_v4,
    const uint4* __restrict__ x_qs,
    const float* __restrict__ x_scales,
    const int32_t* __restrict__ x_sums,
    float* __restrict__ out,
    int rows, int cols)
{
    const int wave = static_cast<int>(threadIdx.x) >> 5;
    const int lane = static_cast<int>(threadIdx.x) & 31;
    const int row0 = (static_cast<int>(blockIdx.x) * 4 + wave) * 2;
    const int bpr = cols >> 8;
    const int c_end = bpr * 4;
    const size_t row_v4 = static_cast<size_t>(bpr * 9);
    const bool has_r0 = (row0 < rows);
    const bool has_r1 = (row0 + 1 < rows);
    const size_t r0_base = static_cast<size_t>(row0) * row_v4;
    const size_t r1_base = has_r1 ? (r0_base + row_v4) : r0_base;

    float ga0 = 0.0f, ga1 = 0.0f;
    if (has_r0) {
        for (int c_idx = lane; c_idx < c_end; c_idx += 32) {
            const int b_idx = c_idx >> 2;
            const int chunk = c_idx & 3;
            const size_t sb_off = static_cast<size_t>(b_idx * 9);
            const size_t q_off = sb_off + static_cast<size_t>(1 + chunk * 2);
            const int q8_lo = b_idx * 8 + chunk * 2;
            const int q8_hi = q8_lo + 1;
            const uint4 xq_lo0 = x_qs[static_cast<size_t>(q8_lo) * 2u];
            const uint4 xq_lo1 = x_qs[static_cast<size_t>(q8_lo) * 2u + 1u];
            const uint4 xq_hi0 = x_qs[static_cast<size_t>(q8_hi) * 2u];
            const uint4 xq_hi1 = x_qs[static_cast<size_t>(q8_hi) * 2u + 1u];
            const float x_s_lo = x_scales[q8_lo];
            const float x_s_hi = x_scales[q8_hi];
            const float sum_lo = static_cast<float>(x_sums[q8_lo]);
            const float sum_hi = static_cast<float>(x_sums[q8_hi]);

            const uint4 gh0 = load_q4k_hdr_shfl(g_raw_v4, r0_base + sb_off, lane);
            ga0 += q4k_direct_chunk_dot_f32(
                gh0, g_raw_v4[r0_base + q_off], g_raw_v4[r0_base + q_off + 1u],
                chunk, xq_lo0, xq_lo1, xq_hi0, xq_hi1, x_s_lo, x_s_hi, sum_lo, sum_hi);
            const uint4 gh1 = load_q4k_hdr_shfl(g_raw_v4, r1_base + sb_off, lane);
            ga1 += q4k_direct_chunk_dot_f32(
                gh1, g_raw_v4[r1_base + q_off], g_raw_v4[r1_base + q_off + 1u],
                chunk, xq_lo0, xq_lo1, xq_hi0, xq_hi1, x_s_lo, x_s_hi, sum_lo, sum_hi);
        }
    }
    const float g0 = wave32_sum(ga0);
    const float g1 = wave32_sum(ga1);

    float ua0 = 0.0f, ua1 = 0.0f;
    if (has_r0) {
        for (int c_idx = lane; c_idx < c_end; c_idx += 32) {
            const int b_idx = c_idx >> 2;
            const int chunk = c_idx & 3;
            const size_t sb_off = static_cast<size_t>(b_idx * 9);
            const size_t q_off = sb_off + static_cast<size_t>(1 + chunk * 2);
            const int q8_lo = b_idx * 8 + chunk * 2;
            const int q8_hi = q8_lo + 1;
            const uint4 xq_lo0 = x_qs[static_cast<size_t>(q8_lo) * 2u];
            const uint4 xq_lo1 = x_qs[static_cast<size_t>(q8_lo) * 2u + 1u];
            const uint4 xq_hi0 = x_qs[static_cast<size_t>(q8_hi) * 2u];
            const uint4 xq_hi1 = x_qs[static_cast<size_t>(q8_hi) * 2u + 1u];
            const float x_s_lo = x_scales[q8_lo];
            const float x_s_hi = x_scales[q8_hi];
            const float sum_lo = static_cast<float>(x_sums[q8_lo]);
            const float sum_hi = static_cast<float>(x_sums[q8_hi]);

            const uint4 uh0 = load_q4k_hdr_shfl(u_raw_v4, r0_base + sb_off, lane);
            ua0 += q4k_direct_chunk_dot_f32(
                uh0, u_raw_v4[r0_base + q_off], u_raw_v4[r0_base + q_off + 1u],
                chunk, xq_lo0, xq_lo1, xq_hi0, xq_hi1, x_s_lo, x_s_hi, sum_lo, sum_hi);
            const uint4 uh1 = load_q4k_hdr_shfl(u_raw_v4, r1_base + sb_off, lane);
            ua1 += q4k_direct_chunk_dot_f32(
                uh1, u_raw_v4[r1_base + q_off], u_raw_v4[r1_base + q_off + 1u],
                chunk, xq_lo0, xq_lo1, xq_hi0, xq_hi1, x_s_lo, x_s_hi, sum_lo, sum_hi);
        }
    }
    const float u0 = wave32_sum(ua0);
    const float u1 = wave32_sum(ua1);

    if (lane == 0 && has_r0) {
        out[row0] = (USE_SWIGLU ? silu_f32(g0) : gelu_tanh_f32(g0)) * u0;
        if (has_r1) {
            out[row0 + 1] = (USE_SWIGLU ? silu_f32(g1) : gelu_tanh_f32(g1)) * u1;
        }
    }
}

// 11. Fused B=1 raw GGML Q4_K x Q8_1 (pre-summed) Gate + Up + SwiGLU/GeGLU sudot4 GEMV (2 rows/wave, 8 rows/WG)
extern "C" __global__ void __launch_bounds__(128)
gemv_q4k_direct_q8_1_gate_up_swiglu_sums_b1_sdot4_w32(
    const uint4* __restrict__ g_raw_v4,
    const uint4* __restrict__ u_raw_v4,
    const uint4* __restrict__ x_qs,
    const float* __restrict__ x_scales,
    const int32_t* __restrict__ x_sums,
    float* __restrict__ out,
    int rows, int cols)
{
    gemv_q4k_direct_q8_1_gate_up_act_impl<1>(g_raw_v4, u_raw_v4, x_qs, x_scales, x_sums, out, rows, cols);
}

extern "C" __global__ void __launch_bounds__(128)
gemv_q4k_direct_q8_1_gate_up_geglu_sums_b1_sdot4_w32(
    const uint4* __restrict__ g_raw_v4,
    const uint4* __restrict__ u_raw_v4,
    const uint4* __restrict__ x_qs,
    const float* __restrict__ x_scales,
    const int32_t* __restrict__ x_sums,
    float* __restrict__ out,
    int rows, int cols)
{
    gemv_q4k_direct_q8_1_gate_up_act_impl<0>(g_raw_v4, u_raw_v4, x_qs, x_scales, x_sums, out, rows, cols);
}

// 11b. Coalesced thread-per-row DQ3X (U_SPQ3_LDLQ) rotated BF16 outlier rescue adder (B >= 2)
// 256 rows/WG x 32 tokens/tile: cooperative uint4 load into conflict-free padded LDS [256][17],
// 16 VGPRs/thread, L1-broadcast x_rot[tok], coalesced out[tok * rows + row] += sum.
extern "C" __global__ void __launch_bounds__(256)
uspq3_outlier_add_f32_w32(
    const uint32_t* __restrict__ outliers,
    const float* __restrict__ x_rot,
    float* __restrict__ out,
    int rows, int cols, int batch)
{
    __shared__ uint32_t s_ol[256][17];
    const int tid = static_cast<int>(threadIdx.x);
    const int r0 = static_cast<int>(blockIdx.x) * 256;
    const int row = r0 + tid;
    const int tok_start = static_cast<int>(blockIdx.y) * 32;
    const int tok_end = (tok_start + 32 < batch) ? (tok_start + 32) : batch;

    const bool ol_aligned = (reinterpret_cast<uint64_t>(outliers) & 15u) == 0u;
#pragma unroll
    for (int c = 0; c < 4; ++c) {
        const int idx4 = c * 256 + tid;
        const int r_loc = idx4 >> 2;
        const int q_loc = idx4 & 3;
        const int g_row = r0 + r_loc;
        if (g_row < rows) {
            const uint32_t* src = outliers + static_cast<size_t>(g_row) * 16u + static_cast<size_t>(q_loc * 4);
            if (ol_aligned) {
                const uint4 v = *reinterpret_cast<const uint4*>(src);
                s_ol[r_loc][q_loc * 4 + 0] = v.x;
                s_ol[r_loc][q_loc * 4 + 1] = v.y;
                s_ol[r_loc][q_loc * 4 + 2] = v.z;
                s_ol[r_loc][q_loc * 4 + 3] = v.w;
            } else {
                s_ol[r_loc][q_loc * 4 + 0] = src[0];
                s_ol[r_loc][q_loc * 4 + 1] = src[1];
                s_ol[r_loc][q_loc * 4 + 2] = src[2];
                s_ol[r_loc][q_loc * 4 + 3] = src[3];
            }
        }
    }
    __syncthreads();

    if (row >= rows) return;

    uint32_t raw[16];
#pragma unroll
    for (int k = 0; k < 16; ++k) {
        raw[k] = s_ol[tid][k];
    }

    for (int tok = tok_start; tok < tok_end; ++tok) {
        const float* xr = x_rot + static_cast<size_t>(tok) * static_cast<size_t>(cols);
        float sum = 0.0f;
#pragma unroll
        for (int k = 0; k < 16; ++k) {
            const uint32_t entry = raw[k];
            const int col = static_cast<int>(entry & 0xFFFFu);
            const float delta = __uint_as_float(entry & 0xFFFF0000u);
            if (col < cols && delta != 0.0f) {
                sum = fmaf(delta, xr[col], sum);
            }
        }
        out[static_cast<size_t>(tok) * static_cast<size_t>(rows) + static_cast<size_t>(row)] += sum;
    }
}

// 11c. Fused B=1 Row-Pair UProg24 (DQ4) Gate + Up + GeGLU sdot4 GEMV (4 waves/WG = 8 rows)
extern "C" __global__ void __launch_bounds__(128)
gemv_uprog24_gate_up_geglu_sdot4_w32(
    const uint2* __restrict__ g_hi,
    const uint2* __restrict__ g_lo,
    const uint32_t* __restrict__ g_sc,
    const uint2* __restrict__ u_hi,
    const uint2* __restrict__ u_lo,
    const uint32_t* __restrict__ u_sc,
    const uint4* __restrict__ x_qs,
    const float* __restrict__ x_scales,
    const int32_t* __restrict__ x_sums,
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

    float ga0 = 0.0f, ga1 = 0.0f, ua0 = 0.0f, ua1 = 0.0f;
    if (row0 < rows) {
        const int r1 = (row0 + 1 < rows) ? (row0 + 1) : row0;
        const size_t o0 = static_cast<size_t>(row0) * static_cast<size_t>(bpr);
        const size_t o1 = static_cast<size_t>(r1) * static_cast<size_t>(bpr);
        const size_t sc_row = static_cast<size_t>(rq) * static_cast<size_t>(bpr);
        for (int b_idx = lane; b_idx < bpr; b_idx += 32) {
            const uint4 xv0 = x_qs[static_cast<size_t>(b_idx) * 2u];
            const uint4 xv1 = x_qs[static_cast<size_t>(b_idx) * 2u + 1u];
            const float xd = x_scales[b_idx];
            const float x_bias = 7.5f * static_cast<float>(x_sums[b_idx]);
            const size_t idx0 = o0 + static_cast<size_t>(b_idx);
            const size_t idx1 = o1 + static_cast<size_t>(b_idx);
            const size_t sidx = sc_row + static_cast<size_t>(b_idx);

            const int32_t gd0 = uprog24_dot_blk32(g_hi[idx0], g_lo[idx0], xv0, xv1);
            const int32_t gd1 = uprog24_dot_blk32(g_hi[idx1], g_lo[idx1], xv0, xv1);
            const uint32_t gsp = g_sc[sidx];
            ga0 = fmaf(unpack_ue5m3_f32(gsp >> s_sh)       * xd, static_cast<float>(gd0) - x_bias, ga0);
            ga1 = fmaf(unpack_ue5m3_f32(gsp >> (s_sh + 8)) * xd, static_cast<float>(gd1) - x_bias, ga1);

            const int32_t ud0 = uprog24_dot_blk32(u_hi[idx0], u_lo[idx0], xv0, xv1);
            const int32_t ud1 = uprog24_dot_blk32(u_hi[idx1], u_lo[idx1], xv0, xv1);
            const uint32_t usp = u_sc[sidx];
            ua0 = fmaf(unpack_ue5m3_f32(usp >> s_sh)       * xd, static_cast<float>(ud0) - x_bias, ua0);
            ua1 = fmaf(unpack_ue5m3_f32(usp >> (s_sh + 8)) * xd, static_cast<float>(ud1) - x_bias, ua1);
        }
    }

    const float g0 = wave32_sum(ga0);
    const float g1 = wave32_sum(ga1);
    const float u0 = wave32_sum(ua0);
    const float u1 = wave32_sum(ua1);
    if (lane == 0 && row0 < rows) {
        out[row0] = gelu_tanh_f32(g0) * u0;
        if (row0 + 1 < rows) out[row0 + 1] = gelu_tanh_f32(g1) * u1;
    }
}

// 11d. Fused B=1 Two-Pass Row-Pair uint2 DQ3X (U_SPQ3_LDLQ) Gate + Up + GeGLU sdot4 + outlier rescue
// Two sequential passes (gate then up) halve VGPR pressure (~46 VGPRs vs 109) while keeping x_qs (5.25 KiB) L1-hot.
extern "C" __global__ void __launch_bounds__(128)
gemv_uspq3_gate_up_geglu_sdot4_w32(
    const uint2* __restrict__ g_b2,
    const uint2* __restrict__ g_b1,
    const uint32_t* __restrict__ g_sc,
    const uint32_t* __restrict__ g_outliers,
    const uint2* __restrict__ u_b2,
    const uint2* __restrict__ u_b1,
    const uint32_t* __restrict__ u_sc,
    const uint32_t* __restrict__ u_outliers,
    const uint4* __restrict__ x_qs,
    const float* __restrict__ x_scales,
    const int32_t* __restrict__ x_sums,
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
    const size_t sc_row = static_cast<size_t>(rq) * static_cast<size_t>(bpr);
    const int8_t* x_q8 = reinterpret_cast<const int8_t*>(x_qs);

    float ga0 = 0.0f, ga1 = 0.0f;
    if (row0 < rows) {
        for (int b_idx = lane; b_idx < bpr; b_idx += 32) {
            const size_t blk_off = sc_row + static_cast<size_t>(b_idx);
            const uint4 xv0 = x_qs[static_cast<size_t>(b_idx) * 2u];
            const uint4 xv1 = x_qs[static_cast<size_t>(b_idx) * 2u + 1u];
            const uint2 v2_0 = g_b2[(blk_off * 2u) * 2u + static_cast<size_t>(sub)];
            const uint2 v2_1 = g_b2[(blk_off * 2u + 1u) * 2u + static_cast<size_t>(sub)];
            const uint2 v1 = g_b1[blk_off * 2u + static_cast<size_t>(sub)];
            const uint32_t sp = g_sc[blk_off];
            const float xd = x_scales[b_idx];
            const float x_bias = 3.5f * static_cast<float>(x_sums[b_idx]);
            ga0 = fmaf(unpack_ue5m3_f32(sp >> s_sh)       * xd, static_cast<float>(u3_dot_blk32_scalar(v2_0.x, v2_1.x, v1.x, xv0, xv1)) - x_bias, ga0);
            ga1 = fmaf(unpack_ue5m3_f32(sp >> (s_sh + 8)) * xd, static_cast<float>(u3_dot_blk32_scalar(v2_0.y, v2_1.y, v1.y, xv0, xv1)) - x_bias, ga1);
        }
    }
    float g0 = wave32_sum(ga0);
    float g1 = wave32_sum(ga1);

    float ua0 = 0.0f, ua1 = 0.0f;
    if (row0 < rows) {
        for (int b_idx = lane; b_idx < bpr; b_idx += 32) {
            const size_t blk_off = sc_row + static_cast<size_t>(b_idx);
            const uint4 xv0 = x_qs[static_cast<size_t>(b_idx) * 2u];
            const uint4 xv1 = x_qs[static_cast<size_t>(b_idx) * 2u + 1u];
            const uint2 v2_0 = u_b2[(blk_off * 2u) * 2u + static_cast<size_t>(sub)];
            const uint2 v2_1 = u_b2[(blk_off * 2u + 1u) * 2u + static_cast<size_t>(sub)];
            const uint2 v1 = u_b1[blk_off * 2u + static_cast<size_t>(sub)];
            const uint32_t sp = u_sc[blk_off];
            const float xd = x_scales[b_idx];
            const float x_bias = 3.5f * static_cast<float>(x_sums[b_idx]);
            ua0 = fmaf(unpack_ue5m3_f32(sp >> s_sh)       * xd, static_cast<float>(u3_dot_blk32_scalar(v2_0.x, v2_1.x, v1.x, xv0, xv1)) - x_bias, ua0);
            ua1 = fmaf(unpack_ue5m3_f32(sp >> (s_sh + 8)) * xd, static_cast<float>(u3_dot_blk32_scalar(v2_0.y, v2_1.y, v1.y, xv0, xv1)) - x_bias, ua1);
        }
    }
    float u0 = wave32_sum(ua0);
    float u1 = wave32_sum(ua1);

    float gov0 = 0.0f, uov0 = 0.0f, gov1 = 0.0f, uov1 = 0.0f;
    if (row0 < rows && lane < 16) {
        const size_t o0 = static_cast<size_t>(row0) * 16u + static_cast<size_t>(lane);
        const uint32_t ge0 = g_outliers[o0];
        const int gc0 = static_cast<int>(ge0 & 0xFFFFu);
        const float gd0 = __uint_as_float(ge0 & 0xFFFF0000u);
        if (gc0 < cols && gd0 != 0.0f) {
            gov0 = gd0 * (static_cast<float>(static_cast<int32_t>(x_q8[gc0])) * x_scales[gc0 >> 5]);
        }
        const uint32_t ue0 = u_outliers[o0];
        const int uc0 = static_cast<int>(ue0 & 0xFFFFu);
        const float ud0 = __uint_as_float(ue0 & 0xFFFF0000u);
        if (uc0 < cols && ud0 != 0.0f) {
            uov0 = ud0 * (static_cast<float>(static_cast<int32_t>(x_q8[uc0])) * x_scales[uc0 >> 5]);
        }
        if (row0 + 1 < rows) {
            const size_t o1 = static_cast<size_t>(row0 + 1) * 16u + static_cast<size_t>(lane);
            const uint32_t ge1 = g_outliers[o1];
            const int gc1 = static_cast<int>(ge1 & 0xFFFFu);
            const float gd1 = __uint_as_float(ge1 & 0xFFFF0000u);
            if (gc1 < cols && gd1 != 0.0f) {
                gov1 = gd1 * (static_cast<float>(static_cast<int32_t>(x_q8[gc1])) * x_scales[gc1 >> 5]);
            }
            const uint32_t ue1 = u_outliers[o1];
            const int uc1 = static_cast<int>(ue1 & 0xFFFFu);
            const float ud1 = __uint_as_float(ue1 & 0xFFFF0000u);
            if (uc1 < cols && ud1 != 0.0f) {
                uov1 = ud1 * (static_cast<float>(static_cast<int32_t>(x_q8[uc1])) * x_scales[uc1 >> 5]);
            }
        }
    }
    g0 += wave32_sum(gov0);
    u0 += wave32_sum(uov0);
    g1 += wave32_sum(gov1);
    u1 += wave32_sum(uov1);
    if (lane == 0 && row0 < rows) {
        out[row0] = gelu_tanh_f32(g0) * u0;
        if (row0 + 1 < rows) out[row0 + 1] = gelu_tanh_f32(g1) * u1;
    }
}

// 11e. Fused Wave32 GeGLU + Block-32 FWHT + Q8_1 Quantize (8 waves/WG = 8 blocks of 32)
// Eliminates intermediate gate write + fwht read/write + quantize read during Gemma 4 FFN prefill.
// When write_rot != 0, writes rotated f32 back into `gate` in-place (lockstep per-wave, race-free).
extern "C" __global__ void __launch_bounds__(256)
geglu_fwht32_q8_1_w32(
    float* gate,
    const float* __restrict__ up,
    uint32_t* __restrict__ q8_qs,
    float* __restrict__ q8_scales,
    int total_blocks,
    int write_rot)
{
    const int tid = static_cast<int>(threadIdx.x);
    const int lane = tid & 31;
    const int wave = tid >> 5;
    const int b = static_cast<int>(blockIdx.x) * 8 + wave;
    if (b >= total_blocks) return;
    const size_t idx = static_cast<size_t>(b) * 32u + static_cast<size_t>(lane);
    float v = gelu_tanh_f32(gate[idx]) * up[idx];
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
    if (write_rot) {
        gate[idx] = v;
    }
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

// 11f. Fused Wave32 Sigmoid-Mul + Block-32 FWHT + Q8_1 + Block Sums (graph-safe, 8 waves/WG)
extern "C" __global__ void __launch_bounds__(256)
sigmoid_mul_fwht32_q8_1_blocksum_w32(
    const float* __restrict__ x,
    const float* __restrict__ gate,
    uint32_t* __restrict__ q8_qs,
    float* __restrict__ q8_scales,
    int32_t* __restrict__ q8_sums,
    int total_blocks)
{
    const int tid = static_cast<int>(threadIdx.x);
    const int lane = tid & 31;
    const int wave = tid >> 5;
    const int b = static_cast<int>(blockIdx.x) * 8 + wave;
    if (b >= total_blocks) return;
    const size_t idx = static_cast<size_t>(b) * 32u + static_cast<size_t>(lane);
    const float g = gate[idx];
    float v = x[idx] / (1.0f + expf(-g));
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
    int32_t bsum = q;
    bsum += __shfl_xor(bsum, 16, 32);
    bsum += __shfl_xor(bsum, 8, 32);
    bsum += __shfl_xor(bsum, 4, 32);
    bsum += __shfl_xor(bsum, 2, 32);
    bsum += __shfl_xor(bsum, 1, 32);
    uint32_t packed = static_cast<uint32_t>(static_cast<uint8_t>(q)) << ((lane & 3) * 8);
    packed |= __shfl_xor(packed, 1, 32);
    packed |= __shfl_xor(packed, 2, 32);
    if ((lane & 3) == 0) {
        q8_qs[static_cast<size_t>(b) * 8u + static_cast<size_t>(lane >> 2)] = packed;
    }
    if (lane == 0) {
        q8_scales[b] = d_q;
        q8_sums[b] = bsum;
    }
}

// 11g. Fused Wave32 SwiGLU + Block-32 FWHT + Q8_1 + Block Sums (graph-safe, 8 waves/WG)
extern "C" __global__ void __launch_bounds__(256)
swiglu_fwht32_q8_1_blocksum_w32(
    const float* __restrict__ gate,
    const float* __restrict__ up,
    uint32_t* __restrict__ q8_qs,
    float* __restrict__ q8_scales,
    int32_t* __restrict__ q8_sums,
    int total_blocks)
{
    const int tid = static_cast<int>(threadIdx.x);
    const int lane = tid & 31;
    const int wave = tid >> 5;
    const int b = static_cast<int>(blockIdx.x) * 8 + wave;
    if (b >= total_blocks) return;
    const size_t idx = static_cast<size_t>(b) * 32u + static_cast<size_t>(lane);
    float v = silu_f32(gate[idx]) * up[idx];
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
    int32_t bsum = q;
    bsum += __shfl_xor(bsum, 16, 32);
    bsum += __shfl_xor(bsum, 8, 32);
    bsum += __shfl_xor(bsum, 4, 32);
    bsum += __shfl_xor(bsum, 2, 32);
    bsum += __shfl_xor(bsum, 1, 32);
    uint32_t packed = static_cast<uint32_t>(static_cast<uint8_t>(q)) << ((lane & 3) * 8);
    packed |= __shfl_xor(packed, 1, 32);
    packed |= __shfl_xor(packed, 2, 32);
    if ((lane & 3) == 0) {
        q8_qs[static_cast<size_t>(b) * 8u + static_cast<size_t>(lane >> 2)] = packed;
    }
    if (lane == 0) {
        q8_scales[b] = d_q;
        q8_sums[b] = bsum;
    }
}

// 11h. Fused B=1 Two-Pass Contiguous Row-Pair UProg24 (DQ4) Gate + Up + SwiGLU sdot4 GEMV
extern "C" __global__ void __launch_bounds__(128)
gemv_uprog24_gate_up_swiglu_sdot4_w32(
    const uint2* __restrict__ g_hi,
    const uint2* __restrict__ g_lo,
    const uint32_t* __restrict__ g_sc,
    const uint2* __restrict__ u_hi,
    const uint2* __restrict__ u_lo,
    const uint32_t* __restrict__ u_sc,
    const uint4* __restrict__ x_qs,
    const float* __restrict__ x_scales,
    const int32_t* __restrict__ x_sums,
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

    float ga0 = 0.0f, ga1 = 0.0f, ua0 = 0.0f, ua1 = 0.0f;
    if (row0 < rows) {
        const int r1 = (row0 + 1 < rows) ? (row0 + 1) : row0;
        const size_t o0 = static_cast<size_t>(row0) * static_cast<size_t>(bpr);
        const size_t o1 = static_cast<size_t>(r1) * static_cast<size_t>(bpr);
        const size_t sc_row = static_cast<size_t>(rq) * static_cast<size_t>(bpr);
        for (int b_idx = lane; b_idx < bpr; b_idx += 32) {
            const uint4 xv0 = x_qs[static_cast<size_t>(b_idx) * 2u];
            const uint4 xv1 = x_qs[static_cast<size_t>(b_idx) * 2u + 1u];
            const float xd = x_scales[b_idx];
            const float x_bias = 7.5f * static_cast<float>(x_sums[b_idx]);
            const size_t idx0 = o0 + static_cast<size_t>(b_idx);
            const size_t idx1 = o1 + static_cast<size_t>(b_idx);
            const uint32_t gsp = g_sc[sc_row + static_cast<size_t>(b_idx)];
            const int32_t gd0 = uprog24_dot_blk32(g_hi[idx0], g_lo[idx0], xv0, xv1);
            const int32_t gd1 = uprog24_dot_blk32(g_hi[idx1], g_lo[idx1], xv0, xv1);
            ga0 = fmaf(unpack_ue5m3_f32(gsp >> s_sh)       * xd, static_cast<float>(gd0) - x_bias, ga0);
            ga1 = fmaf(unpack_ue5m3_f32(gsp >> (s_sh + 8)) * xd, static_cast<float>(gd1) - x_bias, ga1);
        }
        for (int b_idx = lane; b_idx < bpr; b_idx += 32) {
            const uint4 xv0 = x_qs[static_cast<size_t>(b_idx) * 2u];
            const uint4 xv1 = x_qs[static_cast<size_t>(b_idx) * 2u + 1u];
            const float xd = x_scales[b_idx];
            const float x_bias = 7.5f * static_cast<float>(x_sums[b_idx]);
            const size_t idx0 = o0 + static_cast<size_t>(b_idx);
            const size_t idx1 = o1 + static_cast<size_t>(b_idx);
            const uint32_t usp = u_sc[sc_row + static_cast<size_t>(b_idx)];
            const int32_t ud0 = uprog24_dot_blk32(u_hi[idx0], u_lo[idx0], xv0, xv1);
            const int32_t ud1 = uprog24_dot_blk32(u_hi[idx1], u_lo[idx1], xv0, xv1);
            ua0 = fmaf(unpack_ue5m3_f32(usp >> s_sh)       * xd, static_cast<float>(ud0) - x_bias, ua0);
            ua1 = fmaf(unpack_ue5m3_f32(usp >> (s_sh + 8)) * xd, static_cast<float>(ud1) - x_bias, ua1);
        }
    }
    const float g0 = wave32_sum(ga0);
    const float g1 = wave32_sum(ga1);
    const float u0 = wave32_sum(ua0);
    const float u1 = wave32_sum(ua1);
    if (lane == 0 && row0 < rows) {
        out[row0] = silu_f32(g0) * u0;
        if (row0 + 1 < rows) out[row0 + 1] = silu_f32(g1) * u1;
    }
}

// 11i. Fused B=1 Two-Pass Contiguous Row-Pair UProg45 (DQ5) Gate + Up + SwiGLU sdot4 GEMV
extern "C" __global__ void __launch_bounds__(128)
gemv_uprog45_gate_up_swiglu_sdot4_w32(
    const uint2* __restrict__ g_b4,
    const uint2* __restrict__ g_b1,
    const uint32_t* __restrict__ g_sc,
    const uint2* __restrict__ u_b4,
    const uint2* __restrict__ u_b1,
    const uint32_t* __restrict__ u_sc,
    const uint4* __restrict__ x_qs,
    const float* __restrict__ x_scales,
    const int32_t* __restrict__ x_sums,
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

    float ga0 = 0.0f, ga1 = 0.0f, ua0 = 0.0f, ua1 = 0.0f;
    if (row0 < rows) {
        for (int pass = 0; pass < 2; ++pass) {
            const uint2* pb4 = (pass == 0) ? g_b4 : u_b4;
            const uint2* pb1 = (pass == 0) ? g_b1 : u_b1;
            const uint32_t* psc = (pass == 0) ? g_sc : u_sc;
            float a0 = 0.0f, a1 = 0.0f;
            for (int b_idx = lane; b_idx < bpr; b_idx += 32) {
                const size_t base = static_cast<size_t>(rq * bpr + b_idx);
                const uint2 v1 = pb1[base * 2u + static_cast<size_t>(sub)];
                int32_t d0 = 0, d1 = 0;
#pragma unroll
                for (int half = 0; half < 2; ++half) {
                    const uint4 xv = x_qs[static_cast<size_t>(b_idx) * 2u + static_cast<size_t>(half)];
                    const uint32_t xarr[4] = {xv.x, xv.y, xv.z, xv.w};
                    const uint32_t hb = static_cast<uint32_t>(half * 16);
#pragma unroll
                    for (int c_sub = 0; c_sub < 2; ++c_sub) {
                        const int chunk = half * 2 + c_sub;
                        const uint2 v4 = pb4[(base * 4u + static_cast<size_t>(chunk)) * 2u + static_cast<size_t>(sub)];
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
                const uint32_t sp = psc[base];
                const float xd = x_scales[b_idx];
                const float x_bias = 15.5f * static_cast<float>(x_sums[b_idx]);
                a0 = fmaf(unpack_ue5m3_f32(sp >> s_sh)       * xd, static_cast<float>(d0) - x_bias, a0);
                a1 = fmaf(unpack_ue5m3_f32(sp >> (s_sh + 8)) * xd, static_cast<float>(d1) - x_bias, a1);
            }
            if (pass == 0) { ga0 = a0; ga1 = a1; } else { ua0 = a0; ua1 = a1; }
        }
    }
    const float g0 = wave32_sum(ga0);
    const float g1 = wave32_sum(ga1);
    const float u0 = wave32_sum(ua0);
    const float u1 = wave32_sum(ua1);
    if (lane == 0 && row0 < rows) {
        out[row0] = silu_f32(g0) * u0;
        if (row0 + 1 < rows) out[row0 + 1] = silu_f32(g1) * u1;
    }
}

// 11j. Fused B=1 Two-Pass Contiguous Row-Pair UProg46 (DQ6) Gate + Up + SwiGLU sdot4 GEMV
extern "C" __global__ void __launch_bounds__(128)
gemv_uprog46_gate_up_swiglu_sdot4_w32(
    const uint2* __restrict__ g_b4,
    const uint2* __restrict__ g_b2,
    const uint32_t* __restrict__ g_sc,
    const uint2* __restrict__ u_b4,
    const uint2* __restrict__ u_b2,
    const uint32_t* __restrict__ u_sc,
    const uint4* __restrict__ x_qs,
    const float* __restrict__ x_scales,
    const int32_t* __restrict__ x_sums,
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

    float ga0 = 0.0f, ga1 = 0.0f, ua0 = 0.0f, ua1 = 0.0f;
    if (row0 < rows) {
        for (int pass = 0; pass < 2; ++pass) {
            const uint2* pb4 = (pass == 0) ? g_b4 : u_b4;
            const uint2* pb2 = (pass == 0) ? g_b2 : u_b2;
            const uint32_t* psc = (pass == 0) ? g_sc : u_sc;
            float a0 = 0.0f, a1 = 0.0f;
            for (int b_idx = lane; b_idx < bpr; b_idx += 32) {
                const size_t base = static_cast<size_t>(rq * bpr + b_idx);
                int32_t d0 = 0, d1 = 0;
#pragma unroll
                for (int half = 0; half < 2; ++half) {
                    const uint4 xv = x_qs[static_cast<size_t>(b_idx) * 2u + static_cast<size_t>(half)];
                    const uint32_t xarr[4] = {xv.x, xv.y, xv.z, xv.w};
                    const uint2 v2 = pb2[(base * 2u + static_cast<size_t>(half)) * 2u + static_cast<size_t>(sub)];
#pragma unroll
                    for (int c_sub = 0; c_sub < 2; ++c_sub) {
                        const int chunk = half * 2 + c_sub;
                        const uint2 v4 = pb4[(base * 4u + static_cast<size_t>(chunk)) * 2u + static_cast<size_t>(sub)];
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
                const uint32_t sp = psc[base];
                const float xd = x_scales[b_idx];
                const float x_bias = 31.5f * static_cast<float>(x_sums[b_idx]);
                a0 = fmaf(unpack_ue5m3_f32(sp >> s_sh)       * xd, static_cast<float>(d0) - x_bias, a0);
                a1 = fmaf(unpack_ue5m3_f32(sp >> (s_sh + 8)) * xd, static_cast<float>(d1) - x_bias, a1);
            }
            if (pass == 0) { ga0 = a0; ga1 = a1; } else { ua0 = a0; ua1 = a1; }
        }
    }
    const float g0 = wave32_sum(ga0);
    const float g1 = wave32_sum(ga1);
    const float u0 = wave32_sum(ua0);
    const float u1 = wave32_sum(ua1);
    if (lane == 0 && row0 < rows) {
        out[row0] = silu_f32(g0) * u0;
        if (row0 + 1 < rows) out[row0 + 1] = silu_f32(g1) * u1;
    }
}

// 11a. HIPRTC FP16-WMMA Chunked WY DeltaNet prefill Stage 1 (C=32, dk=128, 21.8 KiB LDS -> 3 WGs/CU).
extern "C" __global__ void __launch_bounds__(128, 3)
deltanet_wy_prep_c32_w32(
    const float* __restrict__ q,
    const float* __restrict__ k,
    const float* __restrict__ v,
    const float* __restrict__ ba,
    const float* __restrict__ dt_bias,
    const float* __restrict__ ssm_a,
    float* __restrict__ wy_w,
    float* __restrict__ wy_u,
    float* __restrict__ wy_gcum,
    float* __restrict__ wy_m,
    int batch, int nkh, int nvh, int dv,
    float q_scale, int ba_offset, int ba_stride)
{
#if DUBU_HAS_WMMA
    using Ops = WmmaOps<_Float16>;
    using frag_t = typename Ops::frag_t;

    __shared__ _Float16 sK[32][136] __attribute__((aligned(16)));
    __shared__ union {
        _Float16 sQ[32][136];
        float sTmp[1024];
    } uq __attribute__((aligned(16)));
    __shared__ float sA[32][32] __attribute__((aligned(16)));
    __shared__ float sBeta[32];
    __shared__ float sGcum[32];

    const int c = static_cast<int>(blockIdx.x);
    const int vh = static_cast<int>(blockIdx.y);
    const int kh = vh % nkh;
    const int t_base = c * 32;
    const int len = (t_base + 32 <= batch) ? 32 : (batch - t_base);

    const int tid = static_cast<int>(threadIdx.x);
    const int wave = tid >> 5;
    const int lane = tid & 31;
    const int qm = wave >> 1;
    const int qn = wave & 1;
    const int l16 = lane & 15;
    const int hi = lane >> 4;
    const int k_sub = wmma_k_offset(hi);

    // 1. Fused beta/alpha gates + warp inclusive prefix sum for g_cum.
    if (wave == 0) {
        float bv = 0.0f;
        float gv = 0.0f;
        if (lane < len) {
            const size_t row = static_cast<size_t>(t_base + lane) * static_cast<size_t>(ba_stride)
                + static_cast<size_t>(ba_offset);
            const float b_raw = ba[row + static_cast<size_t>(vh)];
            const float a_raw = ba[row + static_cast<size_t>(nvh + vh)];
            bv = 1.0f / (1.0f + expf(-b_raw));
            const float ain = a_raw + dt_bias[vh];
            const float sp = fmaxf(ain, 0.0f) + log1pf(expf(-fabsf(ain)));
            gv = sp * ssm_a[vh];
        }
        float gc = gv;
        float t;
        t = __shfl_up(gc, 1, 32);  if (lane >= 1)  gc += t;
        t = __shfl_up(gc, 2, 32);  if (lane >= 2)  gc += t;
        t = __shfl_up(gc, 4, 32);  if (lane >= 4)  gc += t;
        t = __shfl_up(gc, 8, 32);  if (lane >= 8)  gc += t;
        t = __shfl_up(gc, 16, 32); if (lane >= 16) gc += t;
        sBeta[lane] = bv;
        sGcum[lane] = (lane < len) ? gc : 0.0f;
        if (lane < len) {
            wy_gcum[static_cast<size_t>(t_base + lane) * static_cast<size_t>(nvh) + static_cast<size_t>(vh)] = gc;
        }
    }

    // 2. Coalesced float4 load of Q and K [32, 128] -> FP16 LDS.
    const int r_grp = wave;
    const int col4 = lane * 4;
#pragma unroll
    for (int pass = 0; pass < 8; ++pass) {
        const int r = pass * 4 + r_grp;
        if (r < len) {
            const size_t base = (static_cast<size_t>(t_base + r) * static_cast<size_t>(nkh) + static_cast<size_t>(kh)) * 128u + static_cast<size_t>(col4);
            const float4 kv = *reinterpret_cast<const float4*>(k + base);
            const float4 qv = *reinterpret_cast<const float4*>(q + base);
            sK[r][col4 + 0] = static_cast<_Float16>(kv.x);
            sK[r][col4 + 1] = static_cast<_Float16>(kv.y);
            sK[r][col4 + 2] = static_cast<_Float16>(kv.z);
            sK[r][col4 + 3] = static_cast<_Float16>(kv.w);
            uq.sQ[r][col4 + 0] = static_cast<_Float16>(qv.x);
            uq.sQ[r][col4 + 1] = static_cast<_Float16>(qv.y);
            uq.sQ[r][col4 + 2] = static_cast<_Float16>(qv.z);
            uq.sQ[r][col4 + 3] = static_cast<_Float16>(qv.w);
        } else {
            *reinterpret_cast<uint2*>(&sK[r][col4]) = make_uint2(0u, 0u);
            *reinterpret_cast<uint2*>(&uq.sQ[r][col4]) = make_uint2(0u, 0u);
        }
    }
    lds_barrier();

    // 3. KK = K @ K^T [32, 32] and QK = Q @ K^T [32, 32] via FP16 WMMA.
    f32x8_t c_kk = f32x8_t{0, 0, 0, 0, 0, 0, 0, 0};
    f32x8_t c_qk = f32x8_t{0, 0, 0, 0, 0, 0, 0, 0};
    const int ar = qm * 16 + l16;
    const int br = qn * 16 + l16;
#pragma unroll
    for (int ks = 0; ks < 128; ks += 16) {
        const frag_t kb = Ops::load_frag(&sK[br][ks + k_sub]);
        const frag_t ka = Ops::load_frag(&sK[ar][ks + k_sub]);
        const frag_t qa = Ops::load_frag(&uq.sQ[ar][ks + k_sub]);
        c_kk = Ops::mma(ka, kb, c_kk);
        c_qk = Ops::mma(qa, kb, c_qk);
    }

    const size_t m_base = (static_cast<size_t>(c) * static_cast<size_t>(nvh) + static_cast<size_t>(vh)) * 1024u;
    const int col = qn * 16 + l16;
    const float gc_col = sGcum[col];
#pragma unroll
    for (int e = 0; e < 8; ++e) {
        const int row = qm * 16 + wmma_d_row(e, hi);
        const float gc_diff = sGcum[row] - gc_col;
        const float decay = (col <= row && row < len && col < len) ? expf(gc_diff) : 0.0f;
        sA[row][col] = (col < row && row < len)
            ? (sBeta[row] * decay * c_kk[e])
            : ((row == col) ? 1.0f : 0.0f);
        wy_m[m_base + static_cast<size_t>(row * 32 + col)] = (col <= row && row < len && col < len)
            ? (c_qk[e] * q_scale * decay)
            : 0.0f;
    }
    lds_barrier();

    // 4. Exact 3-step block-triangular inversion of (I + A) in sA[32][32].
    const int b0 = wave * 8;
    for (int rr = 1; rr < 8; ++rr) {
        const int r = b0 + rr;
        float sum = 0.0f;
        if (lane < rr) {
            const int cc = b0 + lane;
            sum = -sA[r][cc];
            for (int m = lane + 1; m < rr; ++m) {
                sum -= sA[r][b0 + m] * sA[b0 + m][cc];
            }
        }
        warp_lds_sync();
        if (lane < rr) {
            sA[r][b0 + lane] = sum;
        }
        warp_lds_sync();
    }
    lds_barrier();

    const int blk16 = wave >> 1;
    const int half8 = wave & 1;
    const int base16 = blk16 * 16;
    const int row_sub = half8 * 4 + (lane >> 3);
    const int col_sub = lane & 7;
    float z8 = 0.0f;
    for (int m = col_sub; m < 8; ++m) {
        z8 += sA[base16 + 8 + row_sub][base16 + m] * sA[base16 + m][base16 + col_sub];
    }
    uq.sTmp[blk16 * 64 + row_sub * 8 + col_sub] = z8;
    lds_barrier();

    float x8 = 0.0f;
    for (int m = 0; m <= row_sub; ++m) {
        x8 -= sA[base16 + 8 + row_sub][base16 + 8 + m] * uq.sTmp[blk16 * 64 + m * 8 + col_sub];
    }
    sA[base16 + 8 + row_sub][base16 + col_sub] = x8;
    lds_barrier();

    const int r16_a = wave * 2 + (lane >> 4);
    const int c16 = lane & 15;
    const int r16_b = r16_a + 8;
    float z16_a = 0.0f, z16_b = 0.0f;
    for (int m = c16; m < 16; ++m) {
        const float t0 = sA[m][c16];
        z16_a += sA[16 + r16_a][m] * t0;
        z16_b += sA[16 + r16_b][m] * t0;
    }
    uq.sTmp[r16_a * 16 + c16] = z16_a;
    uq.sTmp[r16_b * 16 + c16] = z16_b;
    lds_barrier();

    float y16_a = 0.0f, y16_b = 0.0f;
    for (int m = 0; m <= r16_a; ++m) y16_a -= sA[16 + r16_a][16 + m] * uq.sTmp[m * 16 + c16];
    for (int m = 0; m <= r16_b; ++m) y16_b -= sA[16 + r16_b][16 + m] * uq.sTmp[m * 16 + c16];
    sA[16 + r16_a][c16] = y16_a;
    sA[16 + r16_b][c16] = y16_b;
    lds_barrier();

    // 5. Compute W = T @ (beta * exp(g_cum) * K) and U = T @ (beta * V).
    const int t_col = lane;
    for (int k_tile = 0; k_tile < 4; ++k_tile) {
        const int kc = k_tile * 32 + t_col;
        for (int r = wave; r < len; r += 4) {
            uq.sTmp[r * 32 + t_col] =
                k[(static_cast<size_t>(t_base + r) * static_cast<size_t>(nkh) + static_cast<size_t>(kh)) * 128u + static_cast<size_t>(kc)]
                * sBeta[r] * expf(sGcum[r]);
        }
        lds_barrier();
        for (int rw = wave; rw < len; rw += 4) {
            float acc = uq.sTmp[rw * 32 + t_col];
            for (int m = 0; m < rw; ++m) {
                acc = fmaf(sA[rw][m], uq.sTmp[m * 32 + t_col], acc);
            }
            wy_w[(static_cast<size_t>(t_base + rw) * static_cast<size_t>(nvh) + static_cast<size_t>(vh)) * 128u + static_cast<size_t>(kc)] = acc;
        }
        lds_barrier();
    }
    for (int v_base = 0; v_base < dv; v_base += 32) {
        const int vc = v_base + t_col;
        if (vc < dv) {
            for (int r = wave; r < len; r += 4) {
                uq.sTmp[r * 32 + t_col] =
                    sBeta[r] * v[(static_cast<size_t>(t_base + r) * static_cast<size_t>(nvh) + static_cast<size_t>(vh)) * static_cast<size_t>(dv) + static_cast<size_t>(vc)];
            }
        }
        lds_barrier();
        if (vc < dv) {
            for (int rw = wave; rw < len; rw += 4) {
                float acc = uq.sTmp[rw * 32 + t_col];
                for (int m = 0; m < rw; ++m) {
                    acc = fmaf(sA[rw][m], uq.sTmp[m * 32 + t_col], acc);
                }
                wy_u[(static_cast<size_t>(t_base + rw) * static_cast<size_t>(nvh) + static_cast<size_t>(vh)) * static_cast<size_t>(dv) + static_cast<size_t>(vc)] = acc;
            }
        }
        lds_barrier();
    }
#else
    (void)q; (void)k; (void)v; (void)ba; (void)dt_bias; (void)ssm_a;
    (void)wy_w; (void)wy_u; (void)wy_gcum; (void)wy_m;
    (void)batch; (void)nkh; (void)nvh; (void)dv; (void)q_scale; (void)ba_offset; (void)ba_stride;
#endif
}

// 11b. HIPRTC FP16-WMMA Chunked WY DeltaNet prefill Stage 2 (C=32, dk=128, 30.6 KiB LDS -> 2 WGs/CU).
// Grid: (nvh, dv / 32, 1), Block: (128, 1, 1). Zero sh_tmp round-trips on WMMA accumulators.
extern "C" __global__ void __launch_bounds__(128, 2)
deltanet_wy_recur_c32_w32(
    const float* __restrict__ q,
    const float* __restrict__ k,
    const float* __restrict__ wy_w,
    const float* __restrict__ wy_u,
    const float* __restrict__ wy_gcum,
    const float* __restrict__ wy_m,
    float* __restrict__ ssm_state,
    float* __restrict__ out,
    int batch, int nkh, int nvh, int dv, float q_scale)
{
#if DUBU_HAS_WMMA
    using Ops = WmmaOps<_Float16>;
    using frag_t = typename Ops::frag_t;

    __shared__ float sS[128][32] __attribute__((aligned(16)));
    __shared__ float sU[32][32] __attribute__((aligned(16)));
    __shared__ union {
        _Float16 a32[32][72];
        _Float16 a64[64][40];
    } uA __attribute__((aligned(16)));
    __shared__ _Float16 sB[32][72] __attribute__((aligned(16)));
    __shared__ float sGcum[32];
    __shared__ float sDecay[32];
    __shared__ float sQScale[32];

    const int vh = static_cast<int>(blockIdx.x);
    const int v_tile_base = static_cast<int>(blockIdx.y) * 32;
    const int kh = vh % nkh;
    const int n_chunks = (batch + 31) >> 5;

    const int tid = static_cast<int>(threadIdx.x);
    const int wave = tid >> 5;
    const int lane = tid & 31;
    const int qm = wave >> 1;
    const int qn = wave & 1;
    const int l16 = lane & 15;
    const int hi = lane >> 4;
    const int k_sub = wmma_k_offset(hi);

    // Load initial ssm_state [nvh, dv, 128] -> sS[128][32] via coalesced float4.
    const int s_k4 = lane * 4;
#pragma unroll
    for (int lc_off = 0; lc_off < 8; ++lc_off) {
        const int lc = wave * 8 + lc_off;
        const size_t sb = (static_cast<size_t>(vh * dv + v_tile_base + lc)) * 128u + static_cast<size_t>(s_k4);
        const float4 sv = *reinterpret_cast<const float4*>(ssm_state + sb);
        sS[s_k4 + 0][lc] = sv.x;
        sS[s_k4 + 1][lc] = sv.y;
        sS[s_k4 + 2][lc] = sv.z;
        sS[s_k4 + 3][lc] = sv.w;
    }
    lds_barrier();

    const int ar = qm * 16 + l16;
    const int br = qn * 16 + l16;

    for (int c = 0; c < n_chunks; ++c) {
        const int t_base = c * 32;
        const int len = (t_base + 32 <= batch) ? 32 : (batch - t_base);

        if (wave == 0) {
            const float gc = (lane < len)
                ? wy_gcum[static_cast<size_t>(t_base + lane) * static_cast<size_t>(nvh) + static_cast<size_t>(vh)]
                : 0.0f;
            sGcum[lane] = gc;
            sQScale[lane] = (lane < len) ? (expf(gc) * q_scale) : 0.0f;
        }
#pragma unroll
        for (int pass = 0; pass < 8; ++pass) {
            const int r = pass * 4 + wave;
            sU[r][lane] = (r < len)
                ? wy_u[(static_cast<size_t>(t_base + r) * static_cast<size_t>(nvh) + static_cast<size_t>(vh)) * static_cast<size_t>(dv) + static_cast<size_t>(v_tile_base + lane)]
                : 0.0f;
        }
        lds_barrier();

        // 1 & 2 fused K-slices (2 x BK=64): compute BOTH c_ws = W @ S AND c_qs = Q @ S sharing sB = S^T!
        f32x8_t c_ws = f32x8_t{0, 0, 0, 0, 0, 0, 0, 0};
        f32x8_t c_qs = f32x8_t{0, 0, 0, 0, 0, 0, 0, 0};
#pragma unroll
        for (int khalf = 0; khalf < 2; ++khalf) {
            const int k0 = khalf * 64;
#pragma unroll
            for (int kp = 0; kp < 16; ++kp) {
                const int k_loc = kp * 4 + wave;
                sB[lane][k_loc] = static_cast<_Float16>(sS[k0 + k_loc][lane]);
            }
            const int wr0 = tid >> 4;
            const int wc4 = (tid & 15) * 4;
#pragma unroll
            for (int rp = 0; rp < 4; ++rp) {
                const int r = rp * 8 + wr0;
                if (r < len) {
                    const float4 wv = *reinterpret_cast<const float4*>(
                        wy_w + (static_cast<size_t>(t_base + r) * static_cast<size_t>(nvh) + static_cast<size_t>(vh)) * 128u + static_cast<size_t>(k0 + wc4));
                    uA.a32[r][wc4 + 0] = static_cast<_Float16>(wv.x);
                    uA.a32[r][wc4 + 1] = static_cast<_Float16>(wv.y);
                    uA.a32[r][wc4 + 2] = static_cast<_Float16>(wv.z);
                    uA.a32[r][wc4 + 3] = static_cast<_Float16>(wv.w);
                } else {
                    *reinterpret_cast<uint2*>(&uA.a32[r][wc4]) = make_uint2(0u, 0u);
                }
            }
            lds_barrier();
#pragma unroll
            for (int ks = 0; ks < 64; ks += 16) {
                const frag_t a = Ops::load_frag(&uA.a32[ar][ks + k_sub]);
                const frag_t b = Ops::load_frag(&sB[br][ks + k_sub]);
                c_ws = Ops::mma(a, b, c_ws);
            }
            lds_barrier();
#pragma unroll
            for (int rp = 0; rp < 4; ++rp) {
                const int r = rp * 8 + wr0;
                if (r < len) {
                    const float4 qv = *reinterpret_cast<const float4*>(
                        q + (static_cast<size_t>(t_base + r) * static_cast<size_t>(nkh) + static_cast<size_t>(kh)) * 128u + static_cast<size_t>(k0 + wc4));
                    uA.a32[r][wc4 + 0] = static_cast<_Float16>(qv.x);
                    uA.a32[r][wc4 + 1] = static_cast<_Float16>(qv.y);
                    uA.a32[r][wc4 + 2] = static_cast<_Float16>(qv.z);
                    uA.a32[r][wc4 + 3] = static_cast<_Float16>(qv.w);
                } else {
                    *reinterpret_cast<uint2*>(&uA.a32[r][wc4]) = make_uint2(0u, 0u);
                }
            }
            lds_barrier();
#pragma unroll
            for (int ks = 0; ks < 64; ks += 16) {
                const frag_t a = Ops::load_frag(&uA.a32[ar][ks + k_sub]);
                const frag_t b = Ops::load_frag(&sB[br][ks + k_sub]);
                c_qs = Ops::mma(a, b, c_qs);
            }
            lds_barrier();
        }

        const int col = qn * 16 + l16;
        float qs_reg[8];
#pragma unroll
        for (int e = 0; e < 8; ++e) {
            const int row = qm * 16 + wmma_d_row(e, hi);
            sU[row][col] -= c_ws[e];
            qs_reg[e] = c_qs[e] * sQScale[row];
        }
        lds_barrier();

        // 3. Intra-chunk O_c = qs_reg + wy_m @ U_new (leaves U_new^T in sB[32][32] for step 4!).
        const size_t m_base = (static_cast<size_t>(c) * static_cast<size_t>(nvh) + static_cast<size_t>(vh)) * 1024u;
        const float g_end = sGcum[len - 1];
        if (wave == 0) {
            sDecay[lane] = (lane < len) ? expf(g_end - sGcum[lane]) : 0.0f;
        }
#pragma unroll
        for (int pass = 0; pass < 8; ++pass) {
            const int r = pass * 4 + wave;
            uA.a32[r][lane] = static_cast<_Float16>(wy_m[m_base + static_cast<size_t>(r * 32 + lane)]);
            sB[lane][r] = (r < len) ? static_cast<_Float16>(sU[r][lane]) : static_cast<_Float16>(0.0f);
        }
        lds_barrier();

        f32x8_t c_o = f32x8_t{0, 0, 0, 0, 0, 0, 0, 0};
#pragma unroll
        for (int ks = 0; ks < 32; ks += 16) {
            const frag_t a = Ops::load_frag(&uA.a32[ar][ks + k_sub]);
            const frag_t b = Ops::load_frag(&sB[br][ks + k_sub]);
            c_o = Ops::mma(a, b, c_o);
        }
#pragma unroll
        for (int e = 0; e < 8; ++e) {
            const int row = qm * 16 + wmma_d_row(e, hi);
            if (row < len) {
                out[(static_cast<size_t>(t_base + row) * static_cast<size_t>(nvh) + static_cast<size_t>(vh)) * static_cast<size_t>(dv) + static_cast<size_t>(v_tile_base + col)] =
                    qs_reg[e] + c_o[e];
            }
        }
        lds_barrier();

        // 4. State update: S = S * exp(g_end) + K_decayed^T @ U_new (2 passes of 64 K-rows).
        const float ge = expf(g_end);
        for (int idx = tid; idx < 4096; idx += 128) {
            sS[idx >> 5][idx & 31] *= ge;
        }
        lds_barrier();

#pragma unroll
        for (int khalf = 0; khalf < 2; ++khalf) {
            const int k0 = khalf * 64;
            const float dec_t = sDecay[lane];
            const bool t_ok = (lane < len);
            const float* k_row = t_ok
                ? (k + (static_cast<size_t>(t_base + lane) * static_cast<size_t>(nkh) + static_cast<size_t>(kh)) * 128u + static_cast<size_t>(k0))
                : nullptr;
#pragma unroll
            for (int kp = 0; kp < 16; ++kp) {
                const int kl = kp * 4 + wave;
                uA.a64[kl][lane] = t_ok ? static_cast<_Float16>(k_row[kl] * dec_t) : static_cast<_Float16>(0.0f);
            }
            lds_barrier();

            f32x8_t c_u0 = f32x8_t{0, 0, 0, 0, 0, 0, 0, 0};
            f32x8_t c_u1 = f32x8_t{0, 0, 0, 0, 0, 0, 0, 0};
            const int kr0 = qm * 32 + l16;
            const int kr1 = qm * 32 + 16 + l16;
#pragma unroll
            for (int ks = 0; ks < 32; ks += 16) {
                const frag_t b = Ops::load_frag(&sB[br][ks + k_sub]);
                const frag_t a0 = Ops::load_frag(&uA.a64[kr0][ks + k_sub]);
                const frag_t a1 = Ops::load_frag(&uA.a64[kr1][ks + k_sub]);
                c_u0 = Ops::mma(a0, b, c_u0);
                c_u1 = Ops::mma(a1, b, c_u1);
            }
#pragma unroll
            for (int e = 0; e < 8; ++e) {
                const int r_off = wmma_d_row(e, hi);
                sS[k0 + qm * 32 + r_off][col] += c_u0[e];
                sS[k0 + qm * 32 + 16 + r_off][col] += c_u1[e];
            }
            lds_barrier();
        }
    }

    // Store final sS[128][32] -> ssm_state [nvh, dv, 128] via coalesced float4.
#pragma unroll
    for (int lc_off = 0; lc_off < 8; ++lc_off) {
        const int lc = wave * 8 + lc_off;
        const size_t sb = (static_cast<size_t>(vh * dv + v_tile_base + lc)) * 128u + static_cast<size_t>(s_k4);
        *reinterpret_cast<float4*>(ssm_state + sb) = make_float4(
            sS[s_k4 + 0][lc], sS[s_k4 + 1][lc], sS[s_k4 + 2][lc], sS[s_k4 + 3][lc]);
    }
#else
    (void)q; (void)k; (void)wy_w; (void)wy_u; (void)wy_gcum; (void)wy_m;
    (void)ssm_state; (void)out; (void)batch; (void)nkh; (void)nvh; (void)dv; (void)q_scale;
#endif
}

// 11c. Graph-safe Wave32 single-pass combined-sudot4 Qwen4 HC up-collapse B=1 kernel.
// Grid: (h / 32, 1, 1), Block: (256, 1, 1). Replaces slow 2-pass CubeCL HC up-collapse (80 calls/tok).
extern "C" __global__ void __launch_bounds__(256)
gemv_uprog24_hc_up_collapse_b1_w32(
    const uint2* __restrict__ plane_hi,
    const uint2* __restrict__ plane_lo,
    const uint32_t* __restrict__ scales,
    const uint4* __restrict__ x_qs,
    const float* __restrict__ x_scales,
    const int32_t* __restrict__ x_sums,
    const float* __restrict__ xn,
    float* __restrict__ out_f32,
    uint32_t* __restrict__ out_q8_qs,
    float* __restrict__ out_q8_scales,
    uint32_t* __restrict__ out_fwht_qs,
    float* __restrict__ out_fwht_scales,
    int32_t* __restrict__ out_fwht_sums,
    int hc, int h, int hc_lr, int flags)
{
    __shared__ float sh_cur[32];
    const int blk32 = static_cast<int>(blockIdx.x);
    const int tid = static_cast<int>(threadIdx.x);
    const int lane = tid & 31;
    const int bpr = hc_lr >> 5;
    const float inv_hc = 1.0f / static_cast<float>(hc);

    const int d_sub = tid >> 3;
    const int b_idx = tid & 7;
    const int d = blk32 * 32 + d_sub;

    if (d < h) {
        float cur_acc = 0.0f;
        if (bpr == 8) {
            const uint4 xv0 = x_qs[b_idx * 2];
            const uint4 xv1 = x_qs[b_idx * 2 + 1];
            const float xd = x_scales[b_idx];
            const float x_bias = 7.5f * static_cast<float>(x_sums[b_idx]);
            for (int s = 0; s < hc; ++s) {
                const int row = s * h + d;
                const int rq = row >> 2;
                const uint32_t s_sh = static_cast<uint32_t>((row & 3) * 8);
                const size_t woff = static_cast<size_t>(row) * 8u + static_cast<size_t>(b_idx);
                const uint2 hv = plane_hi[woff];
                const uint2 lv = plane_lo[woff];
                int32_t dot = 0;
                const uint32_t h0 = hv.x, l0 = lv.x;
                dot = sdot4_i8((spread2_x4(h0) << 2) | spread2_x4(l0), xv0.x, dot);
                dot = sdot4_i8((spread2_x4(h0 >> 8) << 2) | spread2_x4(l0 >> 8), xv0.y, dot);
                dot = sdot4_i8((spread2_x4(h0 >> 16) << 2) | spread2_x4(l0 >> 16), xv0.z, dot);
                dot = sdot4_i8((spread2_x4(h0 >> 24) << 2) | spread2_x4(l0 >> 24), xv0.w, dot);
                const uint32_t h1 = hv.y, l1 = lv.y;
                dot = sdot4_i8((spread2_x4(h1) << 2) | spread2_x4(l1), xv1.x, dot);
                dot = sdot4_i8((spread2_x4(h1 >> 8) << 2) | spread2_x4(l1 >> 8), xv1.y, dot);
                dot = sdot4_i8((spread2_x4(h1 >> 16) << 2) | spread2_x4(l1 >> 16), xv1.z, dot);
                dot = sdot4_i8((spread2_x4(h1 >> 24) << 2) | spread2_x4(l1 >> 24), xv1.w, dot);
                const float ws = unpack_ue5m3_f32(scales[static_cast<size_t>(rq) * 8u + static_cast<size_t>(b_idx)] >> s_sh);
                float gate_s = ws * xd * (static_cast<float>(dot) - x_bias);
                gate_s += __shfl_xor(gate_s, 4, 32);
                gate_s += __shfl_xor(gate_s, 2, 32);
                gate_s += __shfl_xor(gate_s, 1, 32);
                if (b_idx == 0) {
                    const float sig = 1.0f / (1.0f + expf(-gate_s));
                    cur_acc = fmaf(xn[row], sig, cur_acc);
                }
            }
        } else {
            for (int s = 0; s < hc; ++s) {
                const int row = s * h + d;
                const int rq = row >> 2;
                const uint32_t s_sh = static_cast<uint32_t>((row & 3) * 8);
                float gate_s = 0.0f;
                for (int kb = b_idx; kb < bpr; kb += 8) {
                    const size_t woff = static_cast<size_t>(row) * static_cast<size_t>(bpr) + static_cast<size_t>(kb);
                    const uint2 hv = plane_hi[woff];
                    const uint2 lv = plane_lo[woff];
                    const uint4 xv0 = x_qs[kb * 2];
                    const uint4 xv1 = x_qs[kb * 2 + 1];
                    int32_t dot = 0;
                    const uint32_t h0 = hv.x, l0 = lv.x;
                    dot = sdot4_i8((spread2_x4(h0) << 2) | spread2_x4(l0), xv0.x, dot);
                    dot = sdot4_i8((spread2_x4(h0 >> 8) << 2) | spread2_x4(l0 >> 8), xv0.y, dot);
                    dot = sdot4_i8((spread2_x4(h0 >> 16) << 2) | spread2_x4(l0 >> 16), xv0.z, dot);
                    dot = sdot4_i8((spread2_x4(h0 >> 24) << 2) | spread2_x4(l0 >> 24), xv0.w, dot);
                    const uint32_t h1 = hv.y, l1 = lv.y;
                    dot = sdot4_i8((spread2_x4(h1) << 2) | spread2_x4(l1), xv1.x, dot);
                    dot = sdot4_i8((spread2_x4(h1 >> 8) << 2) | spread2_x4(l1 >> 8), xv1.y, dot);
                    dot = sdot4_i8((spread2_x4(h1 >> 16) << 2) | spread2_x4(l1 >> 16), xv1.z, dot);
                    dot = sdot4_i8((spread2_x4(h1 >> 24) << 2) | spread2_x4(l1 >> 24), xv1.w, dot);
                    const float ws = unpack_ue5m3_f32(scales[static_cast<size_t>(rq) * static_cast<size_t>(bpr) + static_cast<size_t>(kb)] >> s_sh);
                    const float xd = x_scales[kb];
                    const float x_bias = 7.5f * static_cast<float>(x_sums[kb]);
                    gate_s = fmaf(ws * xd, static_cast<float>(dot) - x_bias, gate_s);
                }
                gate_s += __shfl_xor(gate_s, 4, 32);
                gate_s += __shfl_xor(gate_s, 2, 32);
                gate_s += __shfl_xor(gate_s, 1, 32);
                if (b_idx == 0) {
                    const float sig = 1.0f / (1.0f + expf(-gate_s));
                    cur_acc = fmaf(xn[row], sig, cur_acc);
                }
            }
        }
        if (b_idx == 0) {
            sh_cur[d_sub] = cur_acc * inv_hc;
        }
    }
    lds_barrier();

    if (tid < 32) {
        const int d_out = blk32 * 32 + lane;
        const bool ok = d_out < h;
        const float val = ok ? sh_cur[lane] : 0.0f;
        if ((flags & 1) && ok) {
            out_f32[d_out] = val;
        }
        if (flags & 2) {
            float amax = fabsf(val);
            amax = fmaxf(amax, __shfl_xor(amax, 1, 32));
            amax = fmaxf(amax, __shfl_xor(amax, 2, 32));
            amax = fmaxf(amax, __shfl_xor(amax, 4, 32));
            amax = fmaxf(amax, __shfl_xor(amax, 8, 32));
            amax = fmaxf(amax, __shfl_xor(amax, 16, 32));
            const float sc = amax * (1.0f / 127.0f);
            const float inv = (amax > 0.0f) ? (127.0f / amax) : 0.0f;
            int32_t q = __float2int_rn(val * inv);
            if (q > 127) q = 127;
            if (q < -127) q = -127;
            uint32_t pk = static_cast<uint32_t>(static_cast<uint8_t>(q)) << ((lane & 3) * 8);
            pk |= __shfl_xor(pk, 1, 32);
            pk |= __shfl_xor(pk, 2, 32);
            if ((lane & 3) == 0) out_q8_qs[static_cast<size_t>(blk32) * 8u + static_cast<size_t>(lane >> 2)] = pk;
            if (lane == 0) out_q8_scales[blk32] = sc;
        }
        if (flags & 4) {
            float v = val;
            float p1 = __shfl_xor(v, 1, 32);  v = (lane & 1)  ? (p1 - v) : (v + p1);
            float p2 = __shfl_xor(v, 2, 32);  v = (lane & 2)  ? (p2 - v) : (v + p2);
            float p4 = __shfl_xor(v, 4, 32);  v = (lane & 4)  ? (p4 - v) : (v + p4);
            float p8 = __shfl_xor(v, 8, 32);  v = (lane & 8)  ? (p8 - v) : (v + p8);
            float p16 = __shfl_xor(v, 16, 32); v = (lane & 16) ? (p16 - v) : (v + p16);
            v *= 0.1767766952966369f;
            float amax = fabsf(v);
            amax = fmaxf(amax, __shfl_xor(amax, 1, 32));
            amax = fmaxf(amax, __shfl_xor(amax, 2, 32));
            amax = fmaxf(amax, __shfl_xor(amax, 4, 32));
            amax = fmaxf(amax, __shfl_xor(amax, 8, 32));
            amax = fmaxf(amax, __shfl_xor(amax, 16, 32));
            const float sc = amax * (1.0f / 127.0f);
            const float inv = (amax > 0.0f) ? (127.0f / amax) : 0.0f;
            int32_t q = __float2int_rn(v * inv);
            if (q > 127) q = 127;
            if (q < -127) q = -127;
            uint32_t pk = static_cast<uint32_t>(static_cast<uint8_t>(q)) << ((lane & 3) * 8);
            pk |= __shfl_xor(pk, 1, 32);
            pk |= __shfl_xor(pk, 2, 32);
            if ((lane & 3) == 0) out_fwht_qs[static_cast<size_t>(blk32) * 8u + static_cast<size_t>(lane >> 2)] = pk;
            if (lane == 0) out_fwht_scales[blk32] = sc;
            if (flags & 8) {
                int32_t qs = q;
                qs += __shfl_xor(qs, 1, 32);
                qs += __shfl_xor(qs, 2, 32);
                qs += __shfl_xor(qs, 4, 32);
                qs += __shfl_xor(qs, 8, 32);
                qs += __shfl_xor(qs, 16, 32);
                if (lane == 0) out_fwht_sums[blk32] = qs;
            }
        }
    }
}

// 12. Fused B=1 3-way Q+K+V raw GGML Q4_K x Q8_1 (pre-summed) sudot4 GEMV (2 rows/wave, 8 rows/WG)
extern "C" __global__ void __launch_bounds__(128)
gemv_q4k_direct_q8_1_qkv_sums_b1_sdot4_w32(
    const uint4* __restrict__ q_raw_v4,
    const uint4* __restrict__ k_raw_v4,
    const uint4* __restrict__ v_raw_v4,
    const uint4* __restrict__ x_qs,
    const float* __restrict__ x_scales,
    const int32_t* __restrict__ x_sums,
    float* __restrict__ q_out,
    float* __restrict__ k_out,
    float* __restrict__ v_out,
    int q_rows, int k_rows, int v_rows, int cols)
{
    const int wave = static_cast<int>(threadIdx.x) >> 5;
    const int lane = static_cast<int>(threadIdx.x) & 31;
    const int q_pairs = (q_rows + 1) >> 1;
    const int k_pairs = (k_rows + 1) >> 1;
    const int pair_id = static_cast<int>(blockIdx.x) * 4 + wave;

    const uint4* raw_v4 = nullptr;
    float* out = nullptr;
    int local_row0 = 0;
    int rows = 0;
    if (pair_id < q_pairs) {
        raw_v4 = q_raw_v4;
        out = q_out;
        local_row0 = pair_id * 2;
        rows = q_rows;
    } else if (pair_id < q_pairs + k_pairs) {
        raw_v4 = k_raw_v4;
        out = k_out;
        local_row0 = (pair_id - q_pairs) * 2;
        rows = k_rows;
    } else {
        raw_v4 = v_raw_v4;
        out = v_out;
        local_row0 = (pair_id - q_pairs - k_pairs) * 2;
        rows = v_rows;
    }

    const int bpr = cols >> 8;
    const int c_end = bpr * 4;
    const size_t row_v4 = static_cast<size_t>(bpr * 9);
    float acc0 = 0.0f, acc1 = 0.0f;
    if (local_row0 < rows) {
        const bool has_r1 = (local_row0 + 1 < rows);
        const size_t r0_base = static_cast<size_t>(local_row0) * row_v4;
        const size_t r1_base = has_r1 ? (r0_base + row_v4) : r0_base;
        for (int c_idx = lane; c_idx < c_end; c_idx += 32) {
            const int b_idx = c_idx >> 2;
            const int chunk = c_idx & 3;
            const size_t sb_off = static_cast<size_t>(b_idx * 9);
            const size_t q_off = sb_off + static_cast<size_t>(1 + chunk * 2);
            const int q8_lo = b_idx * 8 + chunk * 2;
            const int q8_hi = q8_lo + 1;
            const uint4 xq_lo0 = x_qs[static_cast<size_t>(q8_lo) * 2u];
            const uint4 xq_lo1 = x_qs[static_cast<size_t>(q8_lo) * 2u + 1u];
            const uint4 xq_hi0 = x_qs[static_cast<size_t>(q8_hi) * 2u];
            const uint4 xq_hi1 = x_qs[static_cast<size_t>(q8_hi) * 2u + 1u];
            const float x_s_lo = x_scales[q8_lo];
            const float x_s_hi = x_scales[q8_hi];
            const float sum_lo = static_cast<float>(x_sums[q8_lo]);
            const float sum_hi = static_cast<float>(x_sums[q8_hi]);

            const uint4 h0 = load_q4k_hdr_shfl(raw_v4, r0_base + sb_off, lane);
            const uint4 a0 = raw_v4[r0_base + q_off];
            const uint4 a1 = raw_v4[r0_base + q_off + 1u];
            acc0 += q4k_direct_chunk_dot_f32(h0, a0, a1, chunk, xq_lo0, xq_lo1, xq_hi0, xq_hi1, x_s_lo, x_s_hi, sum_lo, sum_hi);

            const uint4 h1 = load_q4k_hdr_shfl(raw_v4, r1_base + sb_off, lane);
            const uint4 b0 = raw_v4[r1_base + q_off];
            const uint4 b1 = raw_v4[r1_base + q_off + 1u];
            acc1 += q4k_direct_chunk_dot_f32(h1, b0, b1, chunk, xq_lo0, xq_lo1, xq_hi0, xq_hi1, x_s_lo, x_s_hi, sum_lo, sum_hi);
        }
    }

    const float s0 = wave32_sum(acc0);
    const float s1 = wave32_sum(acc1);
    if (lane == 0 && local_row0 < rows) {
        out[local_row0] = s0;
        if (local_row0 + 1 < rows) out[local_row0 + 1] = s1;
    }
}

__device__ __forceinline__ uint32_t q6k_pack4_i8(uint32_t qw16, uint32_t hb8) {
    const uint32_t t = (qw16 & 0x00FFu) | ((qw16 & 0xFF00u) << 8);
    const uint32_t lo = (t & 0x000F000Fu) | ((t & 0x00F000F0u) << 4);
    const uint32_t h = (hb8 & 0x0Fu) | ((hb8 & 0xF0u) << 12);
    const uint32_t hi = ((h & 0x00030003u) << 4) | ((h & 0x000C000Cu) << 10);
    return lo | hi;
}

__device__ __forceinline__ int32_t q6k_soa_sub16_dot(uint2 ql2, uint32_t qh_w, uint4 xq) {
    int32_t isum = 0;
    isum = sdot4_i8(q6k_pack4_i8(ql2.x, qh_w), xq.x, isum);
    isum = sdot4_i8(q6k_pack4_i8(ql2.x >> 16, qh_w >> 8), xq.y, isum);
    isum = sdot4_i8(q6k_pack4_i8(ql2.y, qh_w >> 16), xq.z, isum);
    isum = sdot4_i8(q6k_pack4_i8(ql2.y >> 16, qh_w >> 24), xq.w, isum);
    return isum;
}

// 13. Dense B=1 Row-Pair UMA-SoA Q6_K x Q8_1 sudot4 GEMV (4 waves/WG = 8 rows)
extern "C" __global__ void __launch_bounds__(128)
gemv_q6k_soa_q8_1_b1_sdot4_w32(
    const uint2* __restrict__ ql,
    const uint32_t* __restrict__ qh,
    const uint32_t* __restrict__ scales,
    const uint4* __restrict__ x_qs,
    const float* __restrict__ x_scales,
    float* __restrict__ out,
    int rows, int cols)
{
    const int wave = static_cast<int>(threadIdx.x) >> 5;
    const int lane = static_cast<int>(threadIdx.x) & 31;
    const int row0 = (static_cast<int>(blockIdx.x) * 4 + wave) * 2;
    const int n_blk32 = cols >> 5;
    const int n_sub = n_blk32 * 2;

    float acc0 = 0.0f, acc1 = 0.0f;
    if (row0 < rows) {
        const bool has_r1 = (row0 + 1 < rows);
        const size_t r0_sc = static_cast<size_t>(row0) * static_cast<size_t>(n_blk32);
        const size_t r1_sc = has_r1 ? (r0_sc + static_cast<size_t>(n_blk32)) : r0_sc;
        const size_t r0_sub = static_cast<size_t>(row0) * static_cast<size_t>(n_sub);
        const size_t r1_sub = has_r1 ? (r0_sub + static_cast<size_t>(n_sub)) : r0_sub;
        const uint32_t ones = 0x01010101u;

        for (int b = lane; b < n_blk32; b += 32) {
            const uint4 xq0 = x_qs[static_cast<size_t>(b) * 2u];
            const uint4 xq1 = x_qs[static_cast<size_t>(b) * 2u + 1u];
            const float xd = x_scales[b];
            int32_t xsum0 = sdot4_i8(ones, xq0.x, 0);
            xsum0 = sdot4_i8(ones, xq0.y, xsum0);
            xsum0 = sdot4_i8(ones, xq0.z, xsum0);
            xsum0 = sdot4_i8(ones, xq0.w, xsum0);
            int32_t xsum1 = sdot4_i8(ones, xq1.x, 0);
            xsum1 = sdot4_i8(ones, xq1.y, xsum1);
            xsum1 = sdot4_i8(ones, xq1.z, xsum1);
            xsum1 = sdot4_i8(ones, xq1.w, xsum1);
            const int32_t xs0_32 = 32 * xsum0;
            const int32_t xs1_32 = 32 * xsum1;

            const size_t s0 = static_cast<size_t>(b * 2);
            const uint32_t sc0 = scales[r0_sc + static_cast<size_t>(b)];
            const uint32_t sc1 = scales[r1_sc + static_cast<size_t>(b)];
            const float d0_a = f16_bits_to_f32(static_cast<uint16_t>(sc0 & 0xFFFFu));
            const float d0_b = f16_bits_to_f32(static_cast<uint16_t>(sc0 >> 16));
            const float d1_a = f16_bits_to_f32(static_cast<uint16_t>(sc1 & 0xFFFFu));
            const float d1_b = f16_bits_to_f32(static_cast<uint16_t>(sc1 >> 16));

            const int32_t i0a = q6k_soa_sub16_dot(ql[r0_sub + s0], qh[r0_sub + s0], xq0);
            const int32_t i0b = q6k_soa_sub16_dot(ql[r0_sub + s0 + 1u], qh[r0_sub + s0 + 1u], xq1);
            const int32_t i1a = q6k_soa_sub16_dot(ql[r1_sub + s0], qh[r1_sub + s0], xq0);
            const int32_t i1b = q6k_soa_sub16_dot(ql[r1_sub + s0 + 1u], qh[r1_sub + s0 + 1u], xq1);

            acc0 = fmaf(xd, fmaf(d0_a, static_cast<float>(i0a - xs0_32), d0_b * static_cast<float>(i0b - xs1_32)), acc0);
            acc1 = fmaf(xd, fmaf(d1_a, static_cast<float>(i1a - xs0_32), d1_b * static_cast<float>(i1b - xs1_32)), acc1);
        }
    }

    const float r0 = wave32_sum(acc0);
    const float r1 = wave32_sum(acc1);
    if (lane == 0 && row0 < rows) {
        out[row0] = r0;
        if (row0 + 1 < rows) out[row0 + 1] = r1;
    }
}

// 14. Dense B=1 Row-Quad UMA-SoA Q8_0 x Q8_1 sudot4 GEMV (4 waves/WG = 16 rows)
extern "C" __global__ void __launch_bounds__(128)
gemv_q8_0_q8_1_b1_sdot4_w32(
    const uint4* __restrict__ qs,
    const uint16_t* __restrict__ scales,
    const uint4* __restrict__ x_qs,
    const float* __restrict__ x_scales,
    float* __restrict__ out,
    int rows, int cols, int qs_vec4_stride, int spr_f16)
{
    const int wave = static_cast<int>(threadIdx.x) >> 5;
    const int lane = static_cast<int>(threadIdx.x) & 31;
    const int row0 = (static_cast<int>(blockIdx.x) * 4 + wave) * 4;
    const int bpr = cols >> 5;

    float a0 = 0.0f, a1 = 0.0f, a2 = 0.0f, a3 = 0.0f;
    if (row0 < rows) {
        const size_t vs = static_cast<size_t>(qs_vec4_stride);
        const size_t ss = static_cast<size_t>(spr_f16);
        const size_t r0 = static_cast<size_t>(row0);
        const size_t r1 = (row0 + 1 < rows) ? (r0 + 1u) : r0;
        const size_t r2 = (row0 + 2 < rows) ? (r0 + 2u) : r0;
        const size_t r3 = (row0 + 3 < rows) ? (r0 + 3u) : r0;

        for (int b = lane; b < bpr; b += 32) {
            const size_t qb = static_cast<size_t>(b) * 2u;
            const uint4 xlo = x_qs[qb];
            const uint4 xhi = x_qs[qb + 1u];
            const float xd = x_scales[b];

            const uint4 q0l = qs[r0 * vs + qb], q0h = qs[r0 * vs + qb + 1u];
            const uint4 q1l = qs[r1 * vs + qb], q1h = qs[r1 * vs + qb + 1u];
            const uint4 q2l = qs[r2 * vs + qb], q2h = qs[r2 * vs + qb + 1u];
            const uint4 q3l = qs[r3 * vs + qb], q3h = qs[r3 * vs + qb + 1u];

            int32_t d0 = sdot4_i8(q0l.x, xlo.x, 0);
            d0 = sdot4_i8(q0l.y, xlo.y, d0); d0 = sdot4_i8(q0l.z, xlo.z, d0); d0 = sdot4_i8(q0l.w, xlo.w, d0);
            d0 = sdot4_i8(q0h.x, xhi.x, d0); d0 = sdot4_i8(q0h.y, xhi.y, d0); d0 = sdot4_i8(q0h.z, xhi.z, d0); d0 = sdot4_i8(q0h.w, xhi.w, d0);

            int32_t d1 = sdot4_i8(q1l.x, xlo.x, 0);
            d1 = sdot4_i8(q1l.y, xlo.y, d1); d1 = sdot4_i8(q1l.z, xlo.z, d1); d1 = sdot4_i8(q1l.w, xlo.w, d1);
            d1 = sdot4_i8(q1h.x, xhi.x, d1); d1 = sdot4_i8(q1h.y, xhi.y, d1); d1 = sdot4_i8(q1h.z, xhi.z, d1); d1 = sdot4_i8(q1h.w, xhi.w, d1);

            int32_t d2 = sdot4_i8(q2l.x, xlo.x, 0);
            d2 = sdot4_i8(q2l.y, xlo.y, d2); d2 = sdot4_i8(q2l.z, xlo.z, d2); d2 = sdot4_i8(q2l.w, xlo.w, d2);
            d2 = sdot4_i8(q2h.x, xhi.x, d2); d2 = sdot4_i8(q2h.y, xhi.y, d2); d2 = sdot4_i8(q2h.z, xhi.z, d2); d2 = sdot4_i8(q2h.w, xhi.w, d2);

            int32_t d3 = sdot4_i8(q3l.x, xlo.x, 0);
            d3 = sdot4_i8(q3l.y, xlo.y, d3); d3 = sdot4_i8(q3l.z, xlo.z, d3); d3 = sdot4_i8(q3l.w, xlo.w, d3);
            d3 = sdot4_i8(q3h.x, xhi.x, d3); d3 = sdot4_i8(q3h.y, xhi.y, d3); d3 = sdot4_i8(q3h.z, xhi.z, d3); d3 = sdot4_i8(q3h.w, xhi.w, d3);

            a0 = fmaf(f16_bits_to_f32(scales[r0 * ss + static_cast<size_t>(b)]) * xd, static_cast<float>(d0), a0);
            a1 = fmaf(f16_bits_to_f32(scales[r1 * ss + static_cast<size_t>(b)]) * xd, static_cast<float>(d1), a1);
            a2 = fmaf(f16_bits_to_f32(scales[r2 * ss + static_cast<size_t>(b)]) * xd, static_cast<float>(d2), a2);
            a3 = fmaf(f16_bits_to_f32(scales[r3 * ss + static_cast<size_t>(b)]) * xd, static_cast<float>(d3), a3);
        }
    }

    const float o0 = wave32_sum(a0);
    const float o1 = wave32_sum(a1);
    const float o2 = wave32_sum(a2);
    const float o3 = wave32_sum(a3);
    if (lane == 0 && row0 < rows) {
        out[row0] = o0;
        if (row0 + 1 < rows) out[row0 + 1] = o1;
        if (row0 + 2 < rows) out[row0 + 2] = o2;
        if (row0 + 3 < rows) out[row0 + 3] = o3;
    }
}

// 14b. Wave32 F32 -> Q8_1 (with block i32 sums) quantizer (1 wave per 32 elements, 8 blocks/WG)
extern "C" __global__ void __launch_bounds__(256)
quantize_f32_to_q8_1_sums_w32(
    const float* __restrict__ x,
    uint32_t* __restrict__ q8_qs,
    float* __restrict__ q8_scales,
    int32_t* __restrict__ q8_sums,
    int total_blocks)
{
    const int lane = static_cast<int>(threadIdx.x) & 31;
    const int b = static_cast<int>(blockIdx.x) * 8 + (static_cast<int>(threadIdx.x) >> 5);
    if (b >= total_blocks) return;
    const float v = x[static_cast<size_t>(b) * 32u + static_cast<size_t>(lane)];
    float amax = fabsf(v);
    amax = fmaxf(amax, __shfl_xor(amax, 16, 32));
    amax = fmaxf(amax, __shfl_xor(amax, 8, 32));
    amax = fmaxf(amax, __shfl_xor(amax, 4, 32));
    amax = fmaxf(amax, __shfl_xor(amax, 2, 32));
    amax = fmaxf(amax, __shfl_xor(amax, 1, 32));
    const float d = amax * (1.0f / 127.0f);
    const float inv = (amax > 0.0f) ? (127.0f / amax) : 0.0f;
    int32_t q = __float2int_rn(v * inv);
    if (q < -127) q = -127;
    if (q > 127) q = 127;
    const int32_t qsum = wave32_sum_i32(q);
    uint32_t pk = static_cast<uint32_t>(static_cast<uint8_t>(q)) << ((lane & 3) * 8);
    pk |= __shfl_xor(pk, 1, 32);
    pk |= __shfl_xor(pk, 2, 32);
    if ((lane & 3) == 0) {
        q8_qs[static_cast<size_t>(b) * 8u + static_cast<size_t>(lane >> 2)] = pk;
    }
    if (lane == 0) {
        q8_scales[b] = d;
        q8_sums[b] = qsum;
    }
}

// 15. Batched (B=2..8) raw GGML Q4_K x pre-quantized Q8_1 sudot4 GEMV (row-pair, 8 rows/WG)
// Reads each Q4_K block ONCE per 4-token tile (~205 GB/s at B=4 on gfx1151).
extern "C" __global__ void __launch_bounds__(128)
gemv_q4k_direct_q8_1_batch_sdot4_w32(
    const uint4* __restrict__ raw_v4,
    const uint4* __restrict__ x_qs,
    const float* __restrict__ x_scales,
    const int32_t* __restrict__ x_sums,
    float* __restrict__ out,
    int rows, int cols, int batch)
{
    const int wave = static_cast<int>(threadIdx.x) >> 5;
    const int lane = static_cast<int>(threadIdx.x) & 31;
    const int row0 = (static_cast<int>(blockIdx.x) * 4 + wave) * 2;
    if (row0 >= rows) return;

    const bool has_r1 = (row0 + 1 < rows);
    const int bpr = cols >> 8;
    const int q8_bpr = cols >> 5;
    const int c_end = bpr * 4;
    const size_t row_v4 = static_cast<size_t>(bpr * 9);
    const size_t r0_base = static_cast<size_t>(row0) * row_v4;
    const size_t r1_base = has_r1 ? (r0_base + row_v4) : r0_base;

    for (int b0 = 0; b0 < batch; b0 += 4) {
        const int nb = (batch - b0 < 4) ? (batch - b0) : 4;
        float a0[4] = {0.0f, 0.0f, 0.0f, 0.0f};
        float a1[4] = {0.0f, 0.0f, 0.0f, 0.0f};

        for (int c_idx = lane; c_idx < c_end; c_idx += 32) {
            const int b_idx = c_idx >> 2;
            const int chunk = c_idx & 3;
            const size_t sb_off = static_cast<size_t>(b_idx * 9);
            const size_t q_off = sb_off + static_cast<size_t>(1 + chunk * 2);
            const uint4 h0 = load_q4k_hdr_shfl(raw_v4, r0_base + sb_off, lane);
            const uint4 q0a = raw_v4[r0_base + q_off];
            const uint4 q0b = raw_v4[r0_base + q_off + 1u];
            const uint4 h1 = load_q4k_hdr_shfl(raw_v4, r1_base + sb_off, lane);
            const uint4 q1a = raw_v4[r1_base + q_off];
            const uint4 q1b = raw_v4[r1_base + q_off + 1u];
            const int col_q8_lo = b_idx * 8 + chunk * 2;
            for (int bi = 0; bi < nb; ++bi) {
                const size_t qlo = static_cast<size_t>(b0 + bi) * static_cast<size_t>(q8_bpr) + static_cast<size_t>(col_q8_lo);
                const size_t qhi = qlo + 1u;
                const uint4 xlo0 = x_qs[qlo * 2u];
                const uint4 xlo1 = x_qs[qlo * 2u + 1u];
                const uint4 xhi0 = x_qs[qhi * 2u];
                const uint4 xhi1 = x_qs[qhi * 2u + 1u];
                const float xsl = x_scales[qlo];
                const float xsh = x_scales[qhi];
                const float sml = static_cast<float>(x_sums[qlo]);
                const float smh = static_cast<float>(x_sums[qhi]);
                a0[bi] += q4k_direct_chunk_dot_f32(h0, q0a, q0b, chunk, xlo0, xlo1, xhi0, xhi1, xsl, xsh, sml, smh);
                a1[bi] += q4k_direct_chunk_dot_f32(h1, q1a, q1b, chunk, xlo0, xlo1, xhi0, xhi1, xsl, xsh, sml, smh);
            }
        }

        for (int bi = 0; bi < nb; ++bi) {
            const float s0 = wave32_sum(a0[bi]);
            const float s1 = wave32_sum(a1[bi]);
            if (lane == 0) {
                out[static_cast<size_t>(b0 + bi) * static_cast<size_t>(rows) + static_cast<size_t>(row0)] = s0;
                if (has_r1) out[static_cast<size_t>(b0 + bi) * static_cast<size_t>(rows) + static_cast<size_t>(row0 + 1)] = s1;
            }
        }
    }
}

// 16. Batched (B=2..8) UProg24 x pre-quantized Q8_1 sudot4 GEMV (row-pair, 8 rows/WG)
// Reads each UProg24 block ONCE per 4-token tile (~163 GB/s at B=4 on gfx1151).
extern "C" __global__ void __launch_bounds__(128)
gemv_uprog24_q8_1_batch_sdot4_w32(
    const uint2* __restrict__ plane_hi,
    const uint2* __restrict__ plane_lo,
    const uint32_t* __restrict__ scales,
    const uint4* __restrict__ x_qs,
    const float* __restrict__ x_scales,
    const int32_t* __restrict__ x_sums,
    float* __restrict__ out,
    int rows, int cols, int batch)
{
    const int wave = static_cast<int>(threadIdx.x) >> 5;
    const int lane = static_cast<int>(threadIdx.x) & 31;
    const int rp = static_cast<int>(blockIdx.x) * 4 + wave;
    const int rq = rp >> 1;
    const int sub = rp & 1;
    const int row0 = rp * 2;
    if (row0 >= rows) return;

    const int r1 = (row0 + 1 < rows) ? (row0 + 1) : row0;
    const int bpr = cols >> 5;
    const uint32_t s_sh = static_cast<uint32_t>(sub * 16);
    const size_t o0 = static_cast<size_t>(row0) * static_cast<size_t>(bpr);
    const size_t o1 = static_cast<size_t>(r1) * static_cast<size_t>(bpr);
    const size_t sc_row = static_cast<size_t>(rq) * static_cast<size_t>(bpr);

    for (int b0 = 0; b0 < batch; b0 += 4) {
        const int nb = (batch - b0 < 4) ? (batch - b0) : 4;
        float a0[4] = {0.0f, 0.0f, 0.0f, 0.0f};
        float a1[4] = {0.0f, 0.0f, 0.0f, 0.0f};

        for (int b_idx = lane; b_idx < bpr; b_idx += 32) {
            const uint2 h0 = plane_hi[o0 + static_cast<size_t>(b_idx)];
            const uint2 l0 = plane_lo[o0 + static_cast<size_t>(b_idx)];
            const uint2 h1 = plane_hi[o1 + static_cast<size_t>(b_idx)];
            const uint2 l1 = plane_lo[o1 + static_cast<size_t>(b_idx)];
            const uint32_t sp = scales[sc_row + static_cast<size_t>(b_idx)];
            const float ws0 = unpack_ue5m3_f32(sp >> s_sh);
            const float ws1 = unpack_ue5m3_f32(sp >> (s_sh + 8));
            for (int bi = 0; bi < nb; ++bi) {
                const size_t xb = static_cast<size_t>(b0 + bi) * static_cast<size_t>(bpr) + static_cast<size_t>(b_idx);
                const uint4 xv0 = x_qs[xb * 2u];
                const uint4 xv1 = x_qs[xb * 2u + 1u];
                const float xd = x_scales[xb];
                const float x_bias = 7.5f * static_cast<float>(x_sums[xb]);
                const int32_t d0 = uprog24_dot_blk32(h0, l0, xv0, xv1);
                const int32_t d1 = uprog24_dot_blk32(h1, l1, xv0, xv1);
                a0[bi] = fmaf(ws0 * xd, static_cast<float>(d0) - x_bias, a0[bi]);
                a1[bi] = fmaf(ws1 * xd, static_cast<float>(d1) - x_bias, a1[bi]);
            }
        }

        for (int bi = 0; bi < nb; ++bi) {
            const float s0 = wave32_sum(a0[bi]);
            const float s1 = wave32_sum(a1[bi]);
            if (lane == 0) {
                out[static_cast<size_t>(b0 + bi) * static_cast<size_t>(rows) + static_cast<size_t>(row0)] = s0;
                if (row0 + 1 < rows) out[static_cast<size_t>(b0 + bi) * static_cast<size_t>(rows) + static_cast<size_t>(row0 + 1)] = s1;
            }
        }
    }
}

// 17. Batched (B=2..8) UProg45 (FMT=3), UProg46 (FMT=4), U8H (FMT=5) x pre-quantized Q8_1 sudot4 GEMV.
// Unpacks each 32-weight block ONCE into 8 packed i8/u8 words per row, then runs pure sdot4 across nb<=4 tokens.
template <int FMT>
__device__ __forceinline__ void gemv_rq_q8_1_batch_sdot4_w32_impl(
    const uint2* __restrict__ plane_a,
    const uint2* __restrict__ plane_b,
    const uint32_t* __restrict__ scales_a,
    const uint4* __restrict__ x_qs,
    const float* __restrict__ x_scales,
    const int32_t* __restrict__ x_sums,
    float* __restrict__ out,
    int rows, int cols, int batch)
{
    const int wave = static_cast<int>(threadIdx.x) >> 5;
    const int lane = static_cast<int>(threadIdx.x) & 31;
    const int rp = static_cast<int>(blockIdx.x) * 4 + wave;
    const int rq = rp >> 1;
    const int sub = rp & 1;
    const int row0 = rp * 2;
    if (row0 >= rows) return;

    const bool has_r1 = (row0 + 1 < rows);
    const int bpr = cols >> 5;
    const uint32_t s_sh = static_cast<uint32_t>(sub * 16);
    const size_t sc_row = static_cast<size_t>(rq) * static_cast<size_t>(bpr);
    const float bias_mul = (FMT == 3) ? 15.5f : ((FMT == 4) ? 31.5f : 0.0f);

    for (int b0 = 0; b0 < batch; b0 += 4) {
        const int nb = (batch - b0 < 4) ? (batch - b0) : 4;
        float a0[4] = {0.0f, 0.0f, 0.0f, 0.0f};
        float a1[4] = {0.0f, 0.0f, 0.0f, 0.0f};

        for (int b_idx = lane; b_idx < bpr; b_idx += 32) {
            const size_t base = sc_row + static_cast<size_t>(b_idx);
            const uint32_t sp = scales_a[base];
            const float ws0 = unpack_ue5m3_f32(sp >> s_sh);
            const float ws1 = unpack_ue5m3_f32(sp >> (s_sh + 8));

            uint32_t p0[8], p1[8];
            if constexpr (FMT == 3) {
                const uint2 v1 = plane_b[base * 2u + static_cast<size_t>(sub)];
#pragma unroll
                for (int half = 0; half < 2; ++half) {
                    const uint32_t hb = static_cast<uint32_t>(half * 16);
#pragma unroll
                    for (int c_sub = 0; c_sub < 2; ++c_sub) {
                        const int chunk = half * 2 + c_sub;
                        const uint2 v4 = plane_a[(base * 4u + static_cast<size_t>(chunk)) * 2u + static_cast<size_t>(sub)];
#pragma unroll
                        for (int hc = 0; hc < 2; ++hc) {
                            const int k4 = c_sub * 2 + hc;
                            const uint32_t sh4 = static_cast<uint32_t>(hc * 16);
                            const uint32_t sh1 = hb + static_cast<uint32_t>(k4 * 4);
                            p0[half * 4 + k4] = (spread4_x4(v4.x >> sh4) << 1) | spread1_x4(v1.x >> sh1);
                            p1[half * 4 + k4] = (spread4_x4(v4.y >> sh4) << 1) | spread1_x4(v1.y >> sh1);
                        }
                    }
                }
            } else if constexpr (FMT == 4) {
#pragma unroll
                for (int half = 0; half < 2; ++half) {
                    const uint2 v2 = plane_b[(base * 2u + static_cast<size_t>(half)) * 2u + static_cast<size_t>(sub)];
#pragma unroll
                    for (int c_sub = 0; c_sub < 2; ++c_sub) {
                        const int chunk = half * 2 + c_sub;
                        const uint2 v4 = plane_a[(base * 4u + static_cast<size_t>(chunk)) * 2u + static_cast<size_t>(sub)];
#pragma unroll
                        for (int hc = 0; hc < 2; ++hc) {
                            const int k4 = c_sub * 2 + hc;
                            const uint32_t sh4 = static_cast<uint32_t>(hc * 16);
                            const uint32_t sh2 = static_cast<uint32_t>(k4 * 8);
                            p0[half * 4 + k4] = (spread4_x4(v4.x >> sh4) << 2) | spread2_x4(v2.x >> sh2);
                            p1[half * 4 + k4] = (spread4_x4(v4.y >> sh4) << 2) | spread2_x4(v2.y >> sh2);
                        }
                    }
                }
            } else {
                const size_t qbase = base * 8u;
#pragma unroll
                for (int c = 0; c < 8; ++c) {
                    const uint2 vq = plane_a[(qbase + static_cast<size_t>(c)) * 2u + static_cast<size_t>(sub)];
                    p0[c] = vq.x;
                    p1[c] = vq.y;
                }
            }

            for (int bi = 0; bi < nb; ++bi) {
                const size_t xb = static_cast<size_t>(b0 + bi) * static_cast<size_t>(bpr) + static_cast<size_t>(b_idx);
                const uint4 xv0 = x_qs[xb * 2u];
                const uint4 xv1 = x_qs[xb * 2u + 1u];
                const float xd = x_scales[xb];
                const float x_bias = (FMT == 5) ? 0.0f : (bias_mul * static_cast<float>(x_sums[xb]));
                int32_t d0 = sdot4_i8(p0[0], xv0.x, 0);
                d0 = sdot4_i8(p0[1], xv0.y, d0); d0 = sdot4_i8(p0[2], xv0.z, d0); d0 = sdot4_i8(p0[3], xv0.w, d0);
                d0 = sdot4_i8(p0[4], xv1.x, d0); d0 = sdot4_i8(p0[5], xv1.y, d0); d0 = sdot4_i8(p0[6], xv1.z, d0); d0 = sdot4_i8(p0[7], xv1.w, d0);
                int32_t d1 = sdot4_i8(p1[0], xv0.x, 0);
                d1 = sdot4_i8(p1[1], xv0.y, d1); d1 = sdot4_i8(p1[2], xv0.z, d1); d1 = sdot4_i8(p1[3], xv0.w, d1);
                d1 = sdot4_i8(p1[4], xv1.x, d1); d1 = sdot4_i8(p1[5], xv1.y, d1); d1 = sdot4_i8(p1[6], xv1.z, d1); d1 = sdot4_i8(p1[7], xv1.w, d1);
                a0[bi] = fmaf(ws0 * xd, static_cast<float>(d0) - x_bias, a0[bi]);
                a1[bi] = fmaf(ws1 * xd, static_cast<float>(d1) - x_bias, a1[bi]);
            }
        }

        for (int bi = 0; bi < nb; ++bi) {
            const float s0 = wave32_sum(a0[bi]);
            const float s1 = wave32_sum(a1[bi]);
            if (lane == 0) {
                out[static_cast<size_t>(b0 + bi) * static_cast<size_t>(rows) + static_cast<size_t>(row0)] = s0;
                if (has_r1) out[static_cast<size_t>(b0 + bi) * static_cast<size_t>(rows) + static_cast<size_t>(row0 + 1)] = s1;
            }
        }
    }
}

#define DEFINE_RQ_Q8_1_BATCH_SDOT4(FMT_ID) \
extern "C" __global__ void __launch_bounds__(128) \
gemv_rq_fmt##FMT_ID##_q8_1_batch_sdot4_w32( \
    const uint2* __restrict__ plane_a, \
    const uint2* __restrict__ plane_b, \
    const uint32_t* __restrict__ scales_a, \
    const uint4* __restrict__ x_qs, \
    const float* __restrict__ x_scales, \
    const int32_t* __restrict__ x_sums, \
    float* __restrict__ out, \
    int rows, int cols, int batch) { \
    gemv_rq_q8_1_batch_sdot4_w32_impl<FMT_ID>(plane_a, plane_b, scales_a, x_qs, x_scales, x_sums, out, rows, cols, batch); \
}

DEFINE_RQ_Q8_1_BATCH_SDOT4(3)
DEFINE_RQ_Q8_1_BATCH_SDOT4(4)
DEFINE_RQ_Q8_1_BATCH_SDOT4(5)

// Phase 3 Track 3C: High-Occupancy 64x128x64 (27,648 B LDS -> 2 WGs/CU) & Fused Gate+Up+Act 64x64x64 WMMA GEMMs

// Helper: load 8 consecutive f32 as packed uint4 of 8 _Float16
static __device__ __forceinline__ uint4 ld_f32_8_to_f16_u4(const float* p) {
