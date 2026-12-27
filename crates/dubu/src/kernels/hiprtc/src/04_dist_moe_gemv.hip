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
