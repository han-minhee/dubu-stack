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
// mode 1: r = res + delta + peer; res = r; normed = rms_norm(r, weight, eps)   [Standard]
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

    float local_ss = 0.0f;
    for (int c = tid; c < cols; c += 256) {
        const size_t idx = row_off + static_cast<size_t>(c);
        const float v = delta[idx] + read_peer_bf16_elem(peer_bf16, idx);
        if (mode == 1) {
            const float r = residual[idx] + v;
            residual[idx] = r;
            local_ss = fmaf(r, r, local_ss);
        } else {
            delta[idx] = v;
            local_ss = fmaf(v, v, local_ss);
        }
    }

    local_ss = wave32_sum(local_ss);
    __shared__ float sh_w[8];
    if (lane == 0) sh_w[wave] = local_ss;
    lds_barrier();

    float tot_ss = sh_w[0] + sh_w[1] + sh_w[2] + sh_w[3]
                 + sh_w[4] + sh_w[5] + sh_w[6] + sh_w[7];
    const float inv_rms = 1.0f / sqrtf(tot_ss / static_cast<float>(cols) + eps);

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
            const float v = delta[idx] + read_peer_bf16_elem(peer_bf16, idx);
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
        const float v = delta[idx] + read_peer_bf16_elem(peer_bf16, idx);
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
