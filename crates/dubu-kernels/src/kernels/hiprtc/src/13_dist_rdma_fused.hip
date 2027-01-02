// =========================================================================
// Zero-Copy USB4-RDMA Doorbell Tuning, PP2 Unpack & Fused Epilogue Kernels
// =========================================================================

// Single-workgroup BF16 pack + release UMA doorbell (no atomicAdd_system contention).
// Used when n_pairs <= 8192 (<= 32 KiB wire payload, covering decode ARs for 4K-8K hidden).
extern "C" __global__ void __launch_bounds__(256)
pack_f32_to_bf16_u32_fast_doorbell_1wg(
    const float* __restrict__ src,
    unsigned int* __restrict__ dst,
    int n_pairs,
    unsigned long long* doorbell,
    unsigned long long seq)
{
    const int tid = static_cast<int>(threadIdx.x);
    if ((n_pairs & 3) == 0 && ((reinterpret_cast<uint64_t>(src) & 15u) == 0)
        && ((reinterpret_cast<uint64_t>(dst) & 15u) == 0)) {
        const int n_vec4 = n_pairs >> 2;
        const float4* src4 = reinterpret_cast<const float4*>(src);
        uint4* dst4 = reinterpret_cast<uint4*>(dst);
        for (int idx = tid; idx < n_vec4; idx += 256) {
            float4 v0 = src4[idx * 2];
            float4 v1 = src4[idx * 2 + 1];
            uint4 o;
            o.x = pack_bf16_pair_rne(v0.x, v0.y);
            o.y = pack_bf16_pair_rne(v0.z, v0.w);
            o.z = pack_bf16_pair_rne(v1.x, v1.y);
            o.w = pack_bf16_pair_rne(v1.z, v1.w);
            dst4[idx] = o;
        }
    } else {
        for (int idx = tid; idx < n_pairs; idx += 256) {
            dst[idx] = pack_bf16_pair_rne(src[idx * 2], src[idx * 2 + 1]);
        }
    }
    __syncthreads();
    if (tid == 0) {
        __threadfence_system();
        __atomic_store_n(doorbell, seq, __ATOMIC_RELEASE);
    }
}

// Persistent grid-stride BF16 pack + UMA doorbell capped at <= 64 WGs to avoid
// massive atomicAdd_system contention on large-batch prefill payloads (e.g. pp512).
extern "C" __global__ void __launch_bounds__(256)
pack_f32_to_bf16_u32_fast_doorbell_gs(
    const float* __restrict__ src,
    unsigned int* __restrict__ dst,
    int n_pairs,
    unsigned int* done_counter,
    unsigned long long* doorbell,
    unsigned long long seq,
    unsigned int target_done)
{
    const int tid = static_cast<int>(threadIdx.x);
    const int start = static_cast<int>(blockIdx.x) * 256 + tid;
    const int stride = static_cast<int>(gridDim.x) * 256;
    if ((n_pairs & 3) == 0 && ((reinterpret_cast<uint64_t>(src) & 15u) == 0)
        && ((reinterpret_cast<uint64_t>(dst) & 15u) == 0)) {
        const int n_vec4 = n_pairs >> 2;
        const float4* src4 = reinterpret_cast<const float4*>(src);
        uint4* dst4 = reinterpret_cast<uint4*>(dst);
        for (int idx = start; idx < n_vec4; idx += stride) {
            float4 v0 = src4[idx * 2];
            float4 v1 = src4[idx * 2 + 1];
            uint4 o;
            o.x = pack_bf16_pair_rne(v0.x, v0.y);
            o.y = pack_bf16_pair_rne(v0.z, v0.w);
            o.z = pack_bf16_pair_rne(v1.x, v1.y);
            o.w = pack_bf16_pair_rne(v1.z, v1.w);
            dst4[idx] = o;
        }
    } else {
        for (int idx = start; idx < n_pairs; idx += stride) {
            dst[idx] = pack_bf16_pair_rne(src[idx * 2], src[idx * 2 + 1]);
        }
    }
    __syncthreads();
    if (tid == 0) {
        __threadfence_system();
        if (atomicAdd_system(done_counter, 1u) + 1u == target_done) {
            __threadfence_system();
            __atomic_store_n(doorbell, seq, __ATOMIC_RELEASE);
        }
    }
}

// Vec4-accelerated zero-copy BF16 -> F32 unpack for PP2 recv directly from UMA recv_mr.
extern "C" __global__ void __launch_bounds__(256)
unpack_bf16_u32_to_f32_fast(
    const unsigned int* __restrict__ src_bf16,
    float* __restrict__ dst,
    int n_pairs)
{
    const int idx = static_cast<int>(blockIdx.x) * 256 + static_cast<int>(threadIdx.x);
    if ((n_pairs & 3) == 0 && ((reinterpret_cast<uint64_t>(src_bf16) & 15u) == 0)
        && ((reinterpret_cast<uint64_t>(dst) & 15u) == 0)) {
        const int n_vec4 = n_pairs >> 2;
        if (idx < n_vec4) {
            const uint4 p = reinterpret_cast<const uint4*>(src_bf16)[idx];
            float4 o0, o1;
            o0.x = __uint_as_float((p.x & 0xFFFFu) << 16);
            o0.y = __uint_as_float(p.x & 0xFFFF0000u);
            o0.z = __uint_as_float((p.y & 0xFFFFu) << 16);
            o0.w = __uint_as_float(p.y & 0xFFFF0000u);
            o1.x = __uint_as_float((p.z & 0xFFFFu) << 16);
            o1.y = __uint_as_float(p.z & 0xFFFF0000u);
            o1.z = __uint_as_float((p.w & 0xFFFFu) << 16);
            o1.w = __uint_as_float(p.w & 0xFFFF0000u);
            float4* dst4 = reinterpret_cast<float4*>(dst);
            dst4[idx * 2] = o0;
            dst4[idx * 2 + 1] = o1;
        }
        return;
    }
    if (idx < n_pairs) {
        const unsigned int p = src_bf16[idx];
        dst[idx * 2] = __uint_as_float((p & 0xFFFFu) << 16);
        dst[idx * 2 + 1] = __uint_as_float(p & 0xFFFF0000u);
    }
}

__device__ __forceinline__ float read_peer_bf16_elem(
    const unsigned int* __restrict__ peer_bf16,
    size_t elem_idx)
{
    const unsigned int pw = peer_bf16[elem_idx >> 1];
    const unsigned int bits = (elem_idx & 1u) ? (pw & 0xFFFF0000u) : (pw << 16);
    return __uint_as_float(bits);
}

// Warp-paired BF16 load from coherent `hipHostRegister` `recv_mr`: even lane reads the
// packed 32-bit pair once and shares it with the odd lane via `__shfl_xor`, halving
// coherent host-memory read transactions when `elem_idx` increases by 1 per lane.
__device__ __forceinline__ float read_peer_bf16_w32(
    const unsigned int* __restrict__ peer_bf16,
    size_t elem_idx,
    int lane)
{
    unsigned int pw = 0u;
    if ((lane & 1) == 0) {
        pw = peer_bf16[elem_idx >> 1];
    }
    const unsigned int pair = ((lane & 1) == 0) ? pw : __shfl_xor(pw, 1, 32);
    const unsigned int bits = (lane & 1) ? (pair & 0xFFFF0000u) : (pair << 16);
    return __uint_as_float(bits);
}

__device__ __forceinline__ void wave32_quant_q8_1_reg(
    float v,
    int lane,
    size_t out_blk,
    uint32_t* __restrict__ q8_qs,
    float* __restrict__ q8_scales,
    int32_t* __restrict__ q8_sums,
    int write_sums)
{
    float amax = fabsf(v);
    amax = fmaxf(amax, __shfl_xor(amax, 1, 32));
    amax = fmaxf(amax, __shfl_xor(amax, 2, 32));
    amax = fmaxf(amax, __shfl_xor(amax, 4, 32));
    amax = fmaxf(amax, __shfl_xor(amax, 8, 32));
    amax = fmaxf(amax, __shfl_xor(amax, 16, 32));

    const float d = amax / 127.0f;
    const float inv_d = (amax > 0.0f) ? (127.0f / amax) : 0.0f;
    float r = rintf(v * inv_d);
    if (r > 127.0f) r = 127.0f;
    if (r < -127.0f) r = -127.0f;
    const int32_t q = static_cast<int32_t>(r);

    const uint32_t b0 = static_cast<uint32_t>(q) & 0xFFu;
    const uint32_t b1 = __shfl_xor(b0, 1, 32);
    const uint32_t pair = b0 | (b1 << 8);
    const uint32_t pair_hi = __shfl_xor(pair, 2, 32);
    if ((lane & 3) == 0) {
        q8_qs[out_blk * 8u + static_cast<size_t>(lane >> 2)] = pair | (pair_hi << 16);
    }
    if (write_sums != 0) {
        const int32_t qsum = wave32_sum_i32(q);
        if (lane == 0) {
            q8_scales[out_blk] = d;
            q8_sums[out_blk] = qsum;
        }
    } else if (lane == 0) {
        q8_scales[out_blk] = d;
    }
}

__device__ __forceinline__ float wave32_fwht32_reg(float v, int lane) {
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
    return v * 0.1767766952966369f;
}

// Fused zero-copy BF16 RDMA peer add + RMSNorm epilogue (grid=(rows,1,1), block=(256,1,1)).
// mode 0: v = delta + peer; delta = rms_norm(v, weight, eps)                  [HY4Flash]
// mode 1: r = res + delta + peer; res = r; normed = rms_norm(r, weight, eps)   [Standard / Ling3]
// mode 2: v = delta + peer; delta = v; res += rms_norm(v, weight, eps)         [MuseGlimmer]
extern "C" __global__ void __launch_bounds__(256)
fused_add_comm_bf16_rms_norm_w32(
    float* __restrict__ residual,
    float* __restrict__ delta,
    const unsigned int* __restrict__ peer_bf16,
    const float* __restrict__ weight,
    float* __restrict__ normed,
    int cols,
    float eps,
    int mode)
{
    const int row = static_cast<int>(blockIdx.x);
    const int tid = static_cast<int>(threadIdx.x);
    const int lane = tid & 31;
    const int wave = tid >> 5;
    const size_t row_off = static_cast<size_t>(row) * static_cast<size_t>(cols);
    __shared__ float sh_w[8];

    // Fast path: 64-bit float2 + 32-bit coalesced BF16 coherent recv_mr loads
    // (halves memory transactions and coherent host-RAM reads with 0 extra LDS and <= 22 VGPRs).
    const bool aligned_vec2 = ((cols & 1) == 0)
        && ((reinterpret_cast<uint64_t>(delta) & 7u) == 0)
        && ((reinterpret_cast<uint64_t>(weight) & 7u) == 0)
        && ((mode == 0) || ((reinterpret_cast<uint64_t>(residual) & 7u) == 0))
        && ((mode != 1) || ((reinterpret_cast<uint64_t>(normed) & 7u) == 0));

    float local_ss = 0.0f;
    if (aligned_vec2) {
        const int n_vec2 = cols >> 1;
        const size_t row_v2 = row_off >> 1;
        float2* delta2 = reinterpret_cast<float2*>(delta) + row_v2;
        float2* res2 = reinterpret_cast<float2*>(residual) + row_v2;
        const unsigned int* peer_u32 =
            (peer_bf16 != nullptr) ? (peer_bf16 + row_v2) : nullptr;
        for (int idx = tid; idx < n_vec2; idx += 256) {
            float2 v = delta2[idx];
            if (peer_u32 != nullptr) {
                const unsigned int pw = peer_u32[idx];
                v.x += __uint_as_float((pw & 0xFFFFu) << 16);
                v.y += __uint_as_float(pw & 0xFFFF0000u);
            }
            if (mode == 1) {
                float2 r = res2[idx];
                r.x += v.x;
                r.y += v.y;
                res2[idx] = r;
                local_ss = fmaf(r.x, r.x, local_ss);
                local_ss = fmaf(r.y, r.y, local_ss);
            } else {
                delta2[idx] = v;
                local_ss = fmaf(v.x, v.x, local_ss);
                local_ss = fmaf(v.y, v.y, local_ss);
            }
        }
    } else {
        for (int c = tid; c < cols; c += 256) {
            const size_t idx = row_off + static_cast<size_t>(c);
            const float v = (peer_bf16 != nullptr)
                ? (delta[idx] + read_peer_bf16_elem(peer_bf16, idx))
                : delta[idx];
            if (mode == 1) {
                const float r = residual[idx] + v;
                residual[idx] = r;
                local_ss = fmaf(r, r, local_ss);
            } else {
                delta[idx] = v;
                local_ss = fmaf(v, v, local_ss);
            }
        }
    }

    local_ss = wave32_sum(local_ss);
    if (lane == 0) sh_w[wave] = local_ss;
    lds_barrier();

    const float tot_ss = sh_w[0] + sh_w[1] + sh_w[2] + sh_w[3]
                       + sh_w[4] + sh_w[5] + sh_w[6] + sh_w[7];
    const float inv_rms = 1.0f / sqrtf(tot_ss / static_cast<float>(cols) + eps);

    if (aligned_vec2) {
        const int n_vec2 = cols >> 1;
        const size_t row_v2 = row_off >> 1;
        float2* delta2 = reinterpret_cast<float2*>(delta) + row_v2;
        float2* res2 = reinterpret_cast<float2*>(residual) + row_v2;
        float2* normed2 = reinterpret_cast<float2*>(normed) + row_v2;
        const float2* w2 = reinterpret_cast<const float2*>(weight);
        for (int idx = tid; idx < n_vec2; idx += 256) {
            const float2 w = w2[idx];
            if (mode == 0) {
                const float2 c = delta2[idx];
                delta2[idx] = make_float2(c.x * inv_rms * w.x, c.y * inv_rms * w.y);
            } else if (mode == 1) {
                const float2 c = res2[idx];
                normed2[idx] = make_float2(c.x * inv_rms * w.x, c.y * inv_rms * w.y);
            } else {
                const float2 c = delta2[idx];
                float2 r = res2[idx];
                r.x = fmaf(c.x * inv_rms, w.x, r.x);
                r.y = fmaf(c.y * inv_rms, w.y, r.y);
                res2[idx] = r;
            }
        }
    } else {
        for (int c = tid; c < cols; c += 256) {
            const size_t idx = row_off + static_cast<size_t>(c);
            if (mode == 0) {
                delta[idx] = delta[idx] * inv_rms * weight[c];
            } else if (mode == 1) {
                normed[idx] = residual[idx] * inv_rms * weight[c];
            } else {
                residual[idx] = fmaf(delta[idx] * inv_rms, weight[c], residual[idx]);
            }
        }
    }
}

// Fused zero-copy BF16 RDMA peer add + Post-RMSNorm + Residual Add + Scale + Pre-RMSNorm
// + optional FWHT-32 + Q8_1 (with or without block sums).
// Requires cols % 32 == 0. Grid=(rows,1,1), Block=(256,1,1).
// q8_mode:
//   0: write `normed` only
//   1: write `q8_qs` + `q8_scales` only (Gemma4)
//   2: write `q8_qs` + `q8_scales` + `q8_sums` only (MuseGlimmer / Standard)
//   3: write `normed` + `q8_qs` + `q8_scales` + `q8_sums`
extern "C" __global__ void __launch_bounds__(256)
fused_post_add_comm_bf16_scale_pre_rms_norm_w32(
    float* __restrict__ delta,
    const unsigned int* __restrict__ peer_bf16,
    const float* __restrict__ post_w,
    float* __restrict__ residual,
    const float* __restrict__ pre_w,
    float* __restrict__ normed,
    uint32_t* __restrict__ q8_qs,
    float* __restrict__ q8_scales,
    int32_t* __restrict__ q8_sums,
    int cols,
    float post_eps,
    float pre_eps,
    float out_scale,
    int do_fwht,
    int q8_mode)
{
    const int row = static_cast<int>(blockIdx.x);
    const int tid = static_cast<int>(threadIdx.x);
    const int lane = tid & 31;
    const int wave = tid >> 5;
    const int n_blk = cols >> 5;
    const size_t row_off = static_cast<size_t>(row) * static_cast<size_t>(cols);
    const size_t row_blk_off = static_cast<size_t>(row) * static_cast<size_t>(n_blk);

    __shared__ float sh_w[8];

    // Cache per-thread values in registers for cols <= 6144 (<= 24 Q8_1 blocks per wave)
    // to eliminate global re-reads of `delta` in pass 2 and `residual` in pass 3.
    if (n_blk <= 192) {
        float cache[24];
        float ss_d = 0.0f;
        int n_it = 0;
        for (int b = wave; b < n_blk; b += 8) {
            const int c = b * 32 + lane;
            const size_t idx = row_off + static_cast<size_t>(c);
            const float v = (peer_bf16 != nullptr)
                ? (delta[idx] + read_peer_bf16_w32(peer_bf16, idx, lane))
                : delta[idx];
            delta[idx] = v;
            cache[n_it++] = v;
            ss_d = fmaf(v, v, ss_d);
        }
        ss_d = wave32_sum(ss_d);
        if (lane == 0) sh_w[wave] = ss_d;
        lds_barrier();
        const float tot_d = sh_w[0] + sh_w[1] + sh_w[2] + sh_w[3]
                          + sh_w[4] + sh_w[5] + sh_w[6] + sh_w[7];
        const float inv_rms_d = 1.0f / sqrtf(tot_d / static_cast<float>(cols) + post_eps);

        float ss_r = 0.0f;
        int k = 0;
        for (int b = wave; b < n_blk; b += 8) {
            const int c = b * 32 + lane;
            const size_t idx = row_off + static_cast<size_t>(c);
            const float r = fmaf(cache[k] * inv_rms_d, post_w[c], residual[idx]) * out_scale;
            residual[idx] = r;
            cache[k++] = r;
            ss_r = fmaf(r, r, ss_r);
        }
        ss_r = wave32_sum(ss_r);
        lds_barrier();
        if (lane == 0) sh_w[wave] = ss_r;
        lds_barrier();
        const float tot_r = sh_w[0] + sh_w[1] + sh_w[2] + sh_w[3]
                          + sh_w[4] + sh_w[5] + sh_w[6] + sh_w[7];
        const float inv_rms_r = 1.0f / sqrtf(tot_r / static_cast<float>(cols) + pre_eps);

        k = 0;
        if (q8_mode == 0) {
            for (int b = wave; b < n_blk; b += 8) {
                const int c = b * 32 + lane;
                normed[row_off + static_cast<size_t>(c)] = cache[k++] * inv_rms_r * pre_w[c];
            }
            return;
        }
        const int write_normed = (q8_mode == 3);
        const int write_sums = (q8_mode >= 2);
        for (int b = wave; b < n_blk; b += 8) {
            const int c = b * 32 + lane;
            float nv = cache[k++] * inv_rms_r * pre_w[c];
            if (write_normed) {
                normed[row_off + static_cast<size_t>(c)] = nv;
            }
            if (do_fwht != 0) {
                nv = wave32_fwht32_reg(nv, lane);
            }
            wave32_quant_q8_1_reg(
                nv,
                lane,
                row_blk_off + static_cast<size_t>(b),
                q8_qs,
                q8_scales,
                q8_sums,
                write_sums);
        }
        return;
    }

    float ss_d = 0.0f;
    for (int c = tid; c < cols; c += 256) {
        const size_t idx = row_off + static_cast<size_t>(c);
        const float v = (peer_bf16 != nullptr)
            ? (delta[idx] + read_peer_bf16_elem(peer_bf16, idx))
            : delta[idx];
        delta[idx] = v;
        ss_d = fmaf(v, v, ss_d);
    }
    ss_d = wave32_sum(ss_d);
    if (lane == 0) sh_w[wave] = ss_d;
    lds_barrier();
    const float tot_d = sh_w[0] + sh_w[1] + sh_w[2] + sh_w[3]
                      + sh_w[4] + sh_w[5] + sh_w[6] + sh_w[7];
    const float inv_rms_d = 1.0f / sqrtf(tot_d / static_cast<float>(cols) + post_eps);

    float ss_r = 0.0f;
    for (int c = tid; c < cols; c += 256) {
        const size_t idx = row_off + static_cast<size_t>(c);
        const float r = fmaf(delta[idx] * inv_rms_d, post_w[c], residual[idx]) * out_scale;
        residual[idx] = r;
        ss_r = fmaf(r, r, ss_r);
    }
    ss_r = wave32_sum(ss_r);
    lds_barrier();
    if (lane == 0) sh_w[wave] = ss_r;
    lds_barrier();
    const float tot_r = sh_w[0] + sh_w[1] + sh_w[2] + sh_w[3]
                      + sh_w[4] + sh_w[5] + sh_w[6] + sh_w[7];
    const float inv_rms_r = 1.0f / sqrtf(tot_r / static_cast<float>(cols) + pre_eps);

    if (q8_mode == 0) {
        for (int c = tid; c < cols; c += 256) {
            const size_t idx = row_off + static_cast<size_t>(c);
            normed[idx] = residual[idx] * inv_rms_r * pre_w[c];
        }
        return;
    }

    const int write_normed = (q8_mode == 3);
    const int write_sums = (q8_mode >= 2);
    for (int b = wave; b < n_blk; b += 8) {
        const int c = b * 32 + lane;
        const size_t idx = row_off + static_cast<size_t>(c);
        float nv = residual[idx] * inv_rms_r * pre_w[c];
        if (write_normed) {
            normed[idx] = nv;
        }
        if (do_fwht != 0) {
            nv = wave32_fwht32_reg(nv, lane);
        }
        wave32_quant_q8_1_reg(
            nv,
            lane,
            row_blk_off + static_cast<size_t>(b),
            q8_qs,
            q8_scales,
            q8_sums,
            write_sums);
    }
}

// =========================================================================
// T2-05: Prefill-Only (B >= 64) FWHT-32 INT8/INT4 Quantized AllReduce
//        with Self-Describing 16B Header & Exact <= 2% Residual Norm Fallback
// =========================================================================
//
// Wire header layout at byte offset 0 of send_mr / peer recv_mr slot (16 B):
//   [0] magic      = 0x44515731u ("DQW1")
//   [1] fmt        = 0 (BF16 fallback), 1 (FWHT-32 INT8), 2 (FWHT-32 INT4)
//   [2] n_elems    = total f32 elements (must be a multiple of 32)
//   [3] wire_bytes = total bytes sent including this 16 B header
//
// DoorbellHost layout (4 KiB page, HIP_HOST_REGISTER_MAPPED):
//   offset   0: done_counter (u32)
//   offset   4: _pad         (u32)
//   offset   8: seq          (u64, release/acquire)
//   offset  16: out_fmt      (u32; 0xFFFFFFFFu signals CPU to run BF16 fallback)
//   offset  20: out_bytes    (u32; wire bytes to send over RDMA)
//   offset  24: _pad2        (u64)
//   offset  32: wg_err[64]   (f32 per-WG sum((w - deq)^2))
//   offset 288: wg_x[64]     (f32 per-WG sum(w^2))
//
// By Parseval's theorem, the orthonormal 32-point Walsh-Hadamard transform
// (H_32 / sqrt(32)) preserves L2 norms exactly, so ||x - fwht32(deq)||_2 ==
// ||w - deq||_2 without running an inverse transform during packing.

static constexpr uint32_t DIST_QUANT_MAGIC = 0x44515731u;
static constexpr uint32_t DIST_QUANT_FMT_BF16 = 0u;
static constexpr uint32_t DIST_QUANT_FMT_FWHT_I8 = 1u;
static constexpr uint32_t DIST_QUANT_FMT_FWHT_I4 = 2u;
static constexpr uint32_t DIST_QUANT_NEED_BF16 = 0xFFFFFFFFu;

__device__ __forceinline__ uint16_t dist_f32_to_f16_bits(float v) {
    _Float16 h = static_cast<_Float16>(v);
    return __builtin_bit_cast(uint16_t, h);
}

__device__ __forceinline__ float dist_f16_bits_to_f32(uint16_t bits) {
    _Float16 h = __builtin_bit_cast(_Float16, bits);
    return static_cast<float>(h);
}

// Persistent grid-stride (<= 64 WGs, 256 threads = 8 waves) FWHT-32 INT8/INT4 pack
// + exact per-WG residual L2 norm check + self-describing 16 B header + UMA doorbell.
extern "C" __global__ void __launch_bounds__(256)
pack_fwht32_quant_prefill_doorbell_gs(
    const float* __restrict__ src,
    unsigned char* __restrict__ dst_wire,
    int n_elems,
    int req_fmt,
    float max_rel_err_sq,
    unsigned int* done_counter,
    unsigned long long* doorbell,
    unsigned long long seq,
    unsigned int target_done,
    unsigned int* out_fmt,
    unsigned int* out_bytes,
    float* wg_err,
    float* wg_x)
{
    const int tid = static_cast<int>(threadIdx.x);
    const int lane = tid & 31;
    const int wave = tid >> 5;
    const int n_blk = n_elems >> 5;
    const int grid_waves = static_cast<int>(gridDim.x) * 8;
    const int start_wave = static_cast<int>(blockIdx.x) * 8 + wave;

    const size_t qs_bytes = (req_fmt == static_cast<int>(DIST_QUANT_FMT_FWHT_I4))
        ? static_cast<size_t>(n_blk) * 16u
        : static_cast<size_t>(n_blk) * 32u;
    const size_t sc_bytes_padded = (static_cast<size_t>(n_blk) * 2u + 3u) & ~static_cast<size_t>(3u);
    const size_t total_wire = 16u + qs_bytes + sc_bytes_padded;
    unsigned char* qs_base = dst_wire + 16u;
    uint16_t* sc_base = reinterpret_cast<uint16_t*>(qs_base + qs_bytes);

    float local_err = 0.0f;
    float local_x = 0.0f;

    for (int b = start_wave; b < n_blk; b += grid_waves) {
        const size_t elem_idx = static_cast<size_t>(b) * 32u + static_cast<size_t>(lane);
        const float w = wave32_fwht32_reg(src[elem_idx], lane);
        local_x = fmaf(w, w, local_x);

        float amax = fabsf(w);
        amax = fmaxf(amax, __shfl_xor(amax, 1, 32));
        amax = fmaxf(amax, __shfl_xor(amax, 2, 32));
        amax = fmaxf(amax, __shfl_xor(amax, 4, 32));
        amax = fmaxf(amax, __shfl_xor(amax, 8, 32));
        amax = fmaxf(amax, __shfl_xor(amax, 16, 32));

        const float qmax = (req_fmt == static_cast<int>(DIST_QUANT_FMT_FWHT_I4)) ? 7.0f : 127.0f;
        const float scale_f = amax / qmax;
        const uint16_t scale_h = dist_f32_to_f16_bits(scale_f);
        const float scale_eff = dist_f16_bits_to_f32(scale_h);
        const float inv_s = (scale_eff > 0.0f) ? (1.0f / scale_eff) : 0.0f;

        float r = rintf(w * inv_s);
        if (r > qmax) r = qmax;
        if (r < -qmax) r = -qmax;
        const int32_t q = static_cast<int32_t>(r);
        const float diff = w - r * scale_eff;
        local_err = fmaf(diff, diff, local_err);

        if (req_fmt == static_cast<int>(DIST_QUANT_FMT_FWHT_I4)) {
            const uint32_t lo = static_cast<uint32_t>(q + 8) & 0xFu;
            const uint32_t hi = __shfl_xor(lo, 1, 32);
            const uint32_t b0 = lo | (hi << 4);
            const uint32_t b1 = __shfl_xor(b0, 2, 32);
            const uint32_t p16 = b0 | (b1 << 8);
            const uint32_t p16_hi = __shfl_xor(p16, 4, 32);
            if ((lane & 7) == 0) {
                reinterpret_cast<uint32_t*>(qs_base)[static_cast<size_t>(b) * 4u + static_cast<size_t>(lane >> 3)] =
                    p16 | (p16_hi << 16);
            }
        } else {
            const uint32_t b0 = static_cast<uint32_t>(q) & 0xFFu;
            const uint32_t b1 = __shfl_xor(b0, 1, 32);
            const uint32_t pair = b0 | (b1 << 8);
            const uint32_t pair_hi = __shfl_xor(pair, 2, 32);
            if ((lane & 3) == 0) {
                reinterpret_cast<uint32_t*>(qs_base)[static_cast<size_t>(b) * 8u + static_cast<size_t>(lane >> 2)] =
                    pair | (pair_hi << 16);
            }
        }
        if (lane == 0) {
            sc_base[b] = scale_h;
        }
    }

    local_err = wave32_sum(local_err);
    local_x = wave32_sum(local_x);
    __shared__ float sh_err[8];
    __shared__ float sh_x[8];
    if (lane == 0) {
        sh_err[wave] = local_err;
        sh_x[wave] = local_x;
    }
    lds_barrier();
    if (tid == 0) {
        const float tot_err = sh_err[0] + sh_err[1] + sh_err[2] + sh_err[3]
                            + sh_err[4] + sh_err[5] + sh_err[6] + sh_err[7];
        const float tot_x = sh_x[0] + sh_x[1] + sh_x[2] + sh_x[3]
                          + sh_x[4] + sh_x[5] + sh_x[6] + sh_x[7];
        __atomic_store_n(
            reinterpret_cast<uint32_t*>(&wg_err[blockIdx.x]),
            __float_as_uint(tot_err),
            __ATOMIC_RELEASE);
        __atomic_store_n(
            reinterpret_cast<uint32_t*>(&wg_x[blockIdx.x]),
            __float_as_uint(tot_x),
            __ATOMIC_RELEASE);
        __threadfence_system();
        if (atomicAdd_system(done_counter, 1u) + 1u == target_done) {
            __threadfence_system();
            float sum_err = 0.0f;
            float sum_x = 0.0f;
            const int g = static_cast<int>(gridDim.x);
            for (int i = 0; i < g; ++i) {
                sum_err += __uint_as_float(
                    __atomic_load_n(reinterpret_cast<const uint32_t*>(&wg_err[i]), __ATOMIC_ACQUIRE));
                sum_x += __uint_as_float(
                    __atomic_load_n(reinterpret_cast<const uint32_t*>(&wg_x[i]), __ATOMIC_ACQUIRE));
            }
            const bool ok = (sum_x == 0.0f) || (sum_err <= max_rel_err_sq * sum_x);
            if (ok) {
                uint32_t* hdr = reinterpret_cast<uint32_t*>(dst_wire);
                hdr[0] = DIST_QUANT_MAGIC;
                hdr[1] = static_cast<uint32_t>(req_fmt);
                hdr[2] = static_cast<uint32_t>(n_elems);
                hdr[3] = static_cast<uint32_t>(total_wire);
                *out_fmt = static_cast<uint32_t>(req_fmt);
                *out_bytes = static_cast<uint32_t>(total_wire);
            } else {
                *out_fmt = DIST_QUANT_NEED_BF16;
                *out_bytes = 0u;
            }
            __threadfence_system();
            __atomic_store_n(doorbell, seq, __ATOMIC_RELEASE);
        }
    }
}

// Persistent grid-stride BF16 pack with 16 B DQW1 header (used on <= 2% residual fallback
// so mixed-rank BF16/INT8/INT4 exchanges decode transparently without an extra RTT).
extern "C" __global__ void __launch_bounds__(256)
pack_bf16_hdr_doorbell_gs(
    const float* __restrict__ src,
    unsigned char* __restrict__ dst_wire,
    int n_pairs,
    unsigned int* done_counter,
    unsigned long long* doorbell,
    unsigned long long seq,
    unsigned int target_done)
{
    const int tid = static_cast<int>(threadIdx.x);
    const int start = static_cast<int>(blockIdx.x) * 256 + tid;
    const int stride = static_cast<int>(gridDim.x) * 256;
    unsigned int* dst = reinterpret_cast<unsigned int*>(dst_wire + 16u);
    if ((n_pairs & 3) == 0 && ((reinterpret_cast<uint64_t>(src) & 15u) == 0)
        && ((reinterpret_cast<uint64_t>(dst) & 15u) == 0)) {
        const int n_vec4 = n_pairs >> 2;
        const float4* src4 = reinterpret_cast<const float4*>(src);
        uint4* dst4 = reinterpret_cast<uint4*>(dst);
        for (int idx = start; idx < n_vec4; idx += stride) {
            float4 v0 = src4[idx * 2];
            float4 v1 = src4[idx * 2 + 1];
            uint4 o;
            o.x = pack_bf16_pair_rne(v0.x, v0.y);
            o.y = pack_bf16_pair_rne(v0.z, v0.w);
            o.z = pack_bf16_pair_rne(v1.x, v1.y);
            o.w = pack_bf16_pair_rne(v1.z, v1.w);
            dst4[idx] = o;
        }
    } else {
        for (int idx = start; idx < n_pairs; idx += stride) {
            dst[idx] = pack_bf16_pair_rne(src[idx * 2], src[idx * 2 + 1]);
        }
    }
    if (blockIdx.x == 0 && tid == 0) {
        uint32_t* hdr = reinterpret_cast<uint32_t*>(dst_wire);
        hdr[0] = DIST_QUANT_MAGIC;
        hdr[1] = DIST_QUANT_FMT_BF16;
        hdr[2] = static_cast<uint32_t>(n_pairs * 2);
        hdr[3] = static_cast<uint32_t>(16u + static_cast<size_t>(n_pairs) * 4u);
    }
    __syncthreads();
    if (tid == 0) {
        __threadfence_system();
        if (atomicAdd_system(done_counter, 1u) + 1u == target_done) {
            __threadfence_system();
            __atomic_store_n(doorbell, seq, __ATOMIC_RELEASE);
        }
    }
}

// Add self-describing DQW1 peer payload (BF16 / FWHT-32 INT8 / FWHT-32 INT4) into `dst`.
// Grid=(n_blk_blocks, 1, 1), Block=(256, 1, 1) where each wave32 handles one 32-elem block.
extern "C" __global__ void __launch_bounds__(256)
add_f32_with_peer_quant_hdr_w32(
    float* __restrict__ dst,
    const unsigned char* __restrict__ peer_wire,
    int n_elems)
{
    const uint32_t* hdr = reinterpret_cast<const uint32_t*>(peer_wire);
    const uint32_t fmt = hdr[1];
    const int n_blk = n_elems >> 5;
    const int tid = static_cast<int>(threadIdx.x);
    const int lane = tid & 31;
    const int wave = tid >> 5;
    const int b = static_cast<int>(blockIdx.x) * 8 + wave;
    if (b >= n_blk) {
        return;
    }
    const size_t elem_idx = static_cast<size_t>(b) * 32u + static_cast<size_t>(lane);
    const unsigned char* payload = peer_wire + 16u;
    if (fmt == DIST_QUANT_FMT_BF16) {
        const unsigned int* bf16_p = reinterpret_cast<const unsigned int*>(payload);
        dst[elem_idx] += read_peer_bf16_w32(bf16_p, elem_idx, lane);
        return;
    }
    if (fmt == DIST_QUANT_FMT_FWHT_I4) {
        const uint32_t* qs32 = reinterpret_cast<const uint32_t*>(payload);
        const uint16_t* sc = reinterpret_cast<const uint16_t*>(payload + static_cast<size_t>(n_blk) * 16u);
        uint32_t word = 0u;
        if ((lane & 7) == 0) {
            word = qs32[static_cast<size_t>(b) * 4u + static_cast<size_t>(lane >> 3)];
        }
        const uint32_t packed = __shfl(word, lane & ~7, 32);
        const int32_t q = static_cast<int32_t>((packed >> ((lane & 7) * 4)) & 0xFu) - 8;
        const float s = dist_f16_bits_to_f32(sc[b]);
        const float peer_x = wave32_fwht32_reg(static_cast<float>(q) * s, lane);
        dst[elem_idx] += peer_x;
        return;
    }
    // Default / DIST_QUANT_FMT_FWHT_I8
    const uint32_t* qs32 = reinterpret_cast<const uint32_t*>(payload);
    const uint16_t* sc = reinterpret_cast<const uint16_t*>(payload + static_cast<size_t>(n_blk) * 32u);
    uint32_t word = 0u;
    if ((lane & 3) == 0) {
        word = qs32[static_cast<size_t>(b) * 8u + static_cast<size_t>(lane >> 2)];
    }
    const uint32_t packed = __shfl(word, lane & ~3, 32);
    const int32_t q = static_cast<int32_t>(static_cast<int8_t>((packed >> ((lane & 3) * 8)) & 0xFFu));
    const float s = dist_f16_bits_to_f32(sc[b]);
    const float peer_x = wave32_fwht32_reg(static_cast<float>(q) * s, lane);
    dst[elem_idx] += peer_x;
}

// =========================================================================
// U2: Coherent AR Staging Ring Timeout Sentinel (GPU-polled ~50 ms guard)
// =========================================================================
//
// HostTimeoutMailbox ABI (64-byte aligned, 64 bytes total; coherent host memory):
//   offset  0: status              (u32)  release-stored terminal state
//   offset  4: error_code          (u32)
//   offset  8: timeout_count       (u32)  monotonic across launches
//   offset 12: _pad                (u32)
//   offset 16: last_seq            (u64)  sequence/epoch being waited on
//   offset 24: last_elapsed_cycles (u64)  wall-clock cycles at timeout
//   offset 32: reserved[4]         (u64 x 4)
//
// wall_clock64() increments at the constant gfx1151 wall-clock rate (nominal 100 MHz,
// queryable via hipDeviceAttributeWallClockRate). 50 ms at 100 MHz = 5,000,000 cycles.
// Host callers pass an explicit max_cycles (see rdma::cycles_for_50ms); max_cycles == 0
// selects this default.
static constexpr unsigned long long DIST_WAIT_TIMEOUT_CYCLES_DEFAULT = 5000000ULL;
static constexpr unsigned int DIST_MAILBOX_STATUS_IDLE = 0u;
static constexpr unsigned int DIST_MAILBOX_STATUS_WAITING = 1u;
static constexpr unsigned int DIST_MAILBOX_STATUS_TIMEOUT = 2u;
static constexpr unsigned int DIST_MAILBOX_STATUS_ERROR = 3u;
static constexpr unsigned int DIST_MAILBOX_ERR_NONE = 0u;
static constexpr unsigned int DIST_MAILBOX_ERR_WAIT_TIMEOUT = 1u;
static constexpr unsigned int DIST_MAILBOX_ERR_INVALID_ARG = 2u;

// Publish a terminal timeout/error record to the coherent host-visible mailbox.
// Scalar-only (no local arrays) to keep fused callers at 0 VGPR spills.
__device__ __forceinline__ void publish_mailbox_error(
    unsigned char* mailbox,
    unsigned int status,
    unsigned int error_code,
    unsigned long long last_seq,
    unsigned long long elapsed_cycles)
{
    if (mailbox == nullptr) {
        return;
    }
    unsigned int* mb_status = reinterpret_cast<unsigned int*>(mailbox + 0);
    unsigned int* mb_error = reinterpret_cast<unsigned int*>(mailbox + 4);
    unsigned int* mb_timeout_count = reinterpret_cast<unsigned int*>(mailbox + 8);
    unsigned long long* mb_last_seq =
        reinterpret_cast<unsigned long long*>(mailbox + 16);
    unsigned long long* mb_last_elapsed =
        reinterpret_cast<unsigned long long*>(mailbox + 24);
    __atomic_store_n(mb_error, error_code, __ATOMIC_RELEASE);
    __atomic_store_n(mb_last_seq, last_seq, __ATOMIC_RELEASE);
    __atomic_store_n(mb_last_elapsed, elapsed_cycles, __ATOMIC_RELEASE);
    if (status == DIST_MAILBOX_STATUS_TIMEOUT) {
        atomicAdd_system(mb_timeout_count, 1u);
    }
    __threadfence_system();
    __atomic_store_n(mb_status, status, __ATOMIC_RELEASE);
}

// Bounded GPU wait for `*seq_ptr >= expected_seq` with a hardware wall-clock timeout
// sentinel. Returns 0 on success, 1 on timeout, 2 on invalid sequence pointer. Never
// waits without a deadline; on timeout the terminal record is release-published to the
// coherent mailbox before returning so the kernel exits ahead of the OS TDR watchdog.
__device__ __forceinline__ int wait_seq_with_timeout_sentinel(
    const unsigned long long* seq_ptr,
    unsigned long long expected_seq,
    unsigned char* mailbox,
    unsigned long long max_cycles,
    unsigned long long* out_elapsed)
{
    if (seq_ptr == nullptr) {
        if (out_elapsed != nullptr) {
            *out_elapsed = 0ULL;
        }
        publish_mailbox_error(
            mailbox,
            DIST_MAILBOX_STATUS_ERROR,
            DIST_MAILBOX_ERR_INVALID_ARG,
            expected_seq,
            0ULL);
        return 2;
    }
    const unsigned long long limit =
        (max_cycles == 0ULL) ? DIST_WAIT_TIMEOUT_CYCLES_DEFAULT : max_cycles;
    const unsigned long long start =
        static_cast<unsigned long long>(wall_clock64());
    unsigned long long elapsed = 0ULL;
    bool done = false;
    while (!done) {
        const unsigned long long seen =
            __atomic_load_n(seq_ptr, __ATOMIC_ACQUIRE);
        if (seen >= expected_seq) {
            elapsed = static_cast<unsigned long long>(wall_clock64()) - start;
            done = true;
            if (out_elapsed != nullptr) {
                *out_elapsed = elapsed;
            }
            return 0;
        }
        elapsed = static_cast<unsigned long long>(wall_clock64()) - start;
        if (elapsed >= limit) {
            done = true;
        }
    }
    if (out_elapsed != nullptr) {
        *out_elapsed = elapsed;
    }
    publish_mailbox_error(
        mailbox,
        DIST_MAILBOX_STATUS_TIMEOUT,
        DIST_MAILBOX_ERR_WAIT_TIMEOUT,
        expected_seq,
        elapsed);
    return 1;
}

// Exported kernel entry point for GPU-side AllReduce slot/epoch waits with the ~50 ms
// timeout sentinel. grid=(1,1,1), block=(256,1,1); only thread 0 polls and publishes.
extern "C" __global__ void __launch_bounds__(256)
wait_ar_slot_epoch_with_timeout(
    const unsigned long long* __restrict__ slot_epoch,
    unsigned long long expected_epoch,
    unsigned char* __restrict__ mailbox,
    unsigned long long max_cycles,
    unsigned long long* __restrict__ elapsed_out)
{
    if (threadIdx.x != 0) {
        return;
    }
    unsigned long long elapsed = 0ULL;
    const int rc = wait_seq_with_timeout_sentinel(
        slot_epoch, expected_epoch, mailbox, max_cycles, &elapsed);
    if (elapsed_out != nullptr) {
        __threadfence_system();
        __atomic_store_n(elapsed_out, elapsed, __ATOMIC_RELEASE);
    }
    (void)rc;
}
