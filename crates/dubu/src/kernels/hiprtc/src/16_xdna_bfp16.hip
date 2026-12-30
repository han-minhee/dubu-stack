// ---------------------------------------------------------------------------
// 16_xdna_bfp16.hip — GPU-side bfp16ebs8 packing / unpacking for AMD XDNA 2
// zero-copy handoff (eliminates CPU packing & host readback round-trips).
// Matches `encode_bfp16_block` and `pack_x_bfp16_from_f32` bit-for-bit.
// ---------------------------------------------------------------------------

__device__ __forceinline__ unsigned short dubu_xdna_f32_to_bf16_rne(float v) {
    unsigned int bits = __float_as_uint(v);
    if ((bits & 0x7f800000u) == 0x7f800000u) {
        return (unsigned short)(bits >> 16);
    }
    unsigned int lsb = (bits >> 16) & 1u;
    bits += 0x7fffu + lsb;
    return (unsigned short)(bits >> 16);
}

__device__ __forceinline__ float dubu_xdna_bf16_to_f32(unsigned short b) {
    return __uint_as_float(((unsigned int)b) << 16);
}

// Each thread encodes one 8-element K-group of one row into a 9-byte `bfp16ebs8` block.
// Optional `outlier_stats[0]` = clipped lane count, `outlier_stats[1]` = nonzero lane count,
// `outlier_stats[2]` = non-finite count. Pass nullptr to skip outlier accounting.
extern "C" __global__ void dubu_xdna_pack_x_f32_to_bfp16ebs8(
    const float* __restrict__ x,
    unsigned char* __restrict__ dst,
    int m,
    int k,
    int m_pad,
    int k_pad,
    unsigned int* __restrict__ outlier_stats,
    unsigned int row_offset
) {
    __shared__ unsigned int s_stats[3];
    if (outlier_stats != nullptr && threadIdx.x < 3u) {
        s_stats[threadIdx.x] = 0u;
    }
    if (outlier_stats != nullptr) {
        __syncthreads();
    }

    int k8_pad = k_pad >> 3;
    int total = m_pad * k8_pad;
    int tid = (int)(blockIdx.x * blockDim.x + threadIdx.x);
    unsigned int local_nonzero = 0u;
    unsigned int local_clipped = 0u;
    unsigned int local_nonfinite = 0u;

    if (tid < total) {
        int r = tid / k8_pad;
        int k8 = tid - r * k8_pad;
        int r_blk = r >> 4;
        int r_local = r & 15;
        int r_half = r_local >> 3;
        int r_sub = r_local & 7;
        int kc = k_pad >> 7;
        int kc_i = k8 >> 4;
        int kt = k8 & 15;
        size_t x_blk_bytes = 576u * 4u;
        size_t row_blk_stride = (size_t)kc * x_blk_bytes;
        size_t off = (size_t)r_blk * row_blk_stride + (size_t)kc_i * x_blk_bytes
            + (size_t)kt * 144u + (size_t)r_half * 72u + (size_t)r_sub * 9u;
        unsigned char* out = dst + off;

        int k_base = k8 << 3;
        if (r >= m || k_base >= k) {
            #pragma unroll
            for (int i = 0; i < 9; ++i) {
                out[i] = 0u;
            }
        } else {
            unsigned short vals[8];
            int ex[8];
            int mx = 0;
            float blk_max = 0.0f;
            float abs_v[8];
            #pragma unroll
            for (int i = 0; i < 8; ++i) {
                size_t x_idx = ((size_t)row_offset + (size_t)r) * (size_t)k + (size_t)(k_base + i);
                float fv = (k_base + i < k) ? x[x_idx] : 0.0f;
                if (!isfinite(fv)) {
                    local_nonfinite = 1u;
                    fv = 0.0f;
                }
                float af = fabsf(fv);
                abs_v[i] = af;
                if (af > blk_max) {
                    blk_max = af;
                }
                unsigned short bv = dubu_xdna_f32_to_bf16_rne(fv);
                vals[i] = bv;
                int e = (int)((bv >> 7) & 0xffu);
                ex[i] = e;
                if (e > mx) {
                    mx = e;
                }
            }
            if (outlier_stats != nullptr && (blk_max > 0.0f || local_nonfinite != 0u)) {
                float thr = blk_max * (1.0f / 128.0f);
                #pragma unroll
                for (int i = 0; i < 8; ++i) {
                    if (abs_v[i] > 0.0f) {
                        local_nonzero += 1u;
                        if (abs_v[i] < thr) {
                            local_clipped += 1u;
                        }
                    }
                }
            }

            out[0] = (unsigned char)mx;
            #pragma unroll
            for (int i = 0; i < 8; ++i) {
                int mag = ((int)(vals[i] & 0x7fu)) << 16;
                if (ex[i] != 0) {
                    mag |= 0x00800000;
                }
                int s = ((vals[i] & 0x8000u) != 0u) ? -mag : mag;
                int sh = 17 + mx - ex[i];
                if (sh > 31) sh = 31;
                unsigned int ush = (unsigned int)sh;
                int q = s >> ush;
                int rem = s - (int)(((unsigned int)q) << ush);
                int half_sh = (sh > 0) ? (1 << (sh - 1)) : 1;
                if (rem > half_sh || (rem == half_sh && (q & 1) != 0)) {
                    q += 1;
                }
                if (q > 127) q = 127;
                out[1 + i] = (unsigned char)((signed char)q);
            }
        }
    }

    if (outlier_stats != nullptr) {
        if (local_clipped != 0u) atomicAdd(&s_stats[0], local_clipped);
        if (local_nonzero != 0u) atomicAdd(&s_stats[1], local_nonzero);
        if (local_nonfinite != 0u) atomicAdd(&s_stats[2], local_nonfinite);
        __syncthreads();
        if (threadIdx.x < 3u && s_stats[threadIdx.x] != 0u) {
            atomicAdd(&outlier_stats[threadIdx.x], s_stats[threadIdx.x]);
        }
    }
}

extern "C" __global__ void dubu_xdna_unpack_y_bf16_to_f32(
    const unsigned short* __restrict__ y_bf16,
    float* __restrict__ out,
    int m,
    int n,
    int n_pad,
    unsigned int row_offset
) {
    int total = m * n;
    int tid = (int)(blockIdx.x * blockDim.x + threadIdx.x);
    if (tid >= total) {
        return;
    }
    int r = tid / n;
    int c = tid - r * n;
    size_t out_idx = ((size_t)row_offset + (size_t)r) * (size_t)n + (size_t)c;
    out[out_idx] = dubu_xdna_bf16_to_f32(y_bf16[(size_t)r * (size_t)n_pad + (size_t)c]);
}
