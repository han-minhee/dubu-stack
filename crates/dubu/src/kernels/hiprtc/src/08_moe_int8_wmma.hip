// =========================================================================
// Wave 2C: Grouped Tile-16 Double-Buffered INT8 WMMA MoE (gfx11*, 0 Split-K2)
// =========================================================================

__device__ __forceinline__ void wave32_fwht32_q8_1_nosum(
    const float* sh_fwht,
    int lane,
    size_t out_blk,
    uint32_t* act_q8_qs,
    float* act_q8_scales)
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
    if ((lane & 3) == 0) {
        act_q8_qs[out_blk * 8u + static_cast<size_t>(lane >> 2)] = pair | (pair_hi << 16);
    }
    if (lane == 0) {
        act_q8_scales[out_blk] = d;
    }
}

__device__ __forceinline__ void wave32_fwht32_f32_store(
    const float* sh_fwht,
    int lane,
    float* dst)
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
    dst[lane] = v * 0.1767766952966369f;
}

// 2C-1: MoE Stage-1 UProg24 M16xN64xK64 INT8 WMMA (4 Wave32s, 20.25 KiB LDS -> 3 WGs/CU)
// out_mode: 0 = f32 (with optional FWHT_32), 1 = fused FWHT_32 + Q8_1 (act_out=qs, act_sc=scales)
extern "C" __global__ void __launch_bounds__(128, 3)
moe_stage1_uprog24_wmma_tile16_k64_i8(
    const uint32_t* __restrict__ gate_hi,
    const uint32_t* __restrict__ gate_lo,
    const uint32_t* __restrict__ gate_sc,
    const uint32_t* __restrict__ up_hi,
    const uint32_t* __restrict__ up_lo,
    const uint32_t* __restrict__ up_sc,
    const uint32_t* __restrict__ x_q8_qs,
    const float* __restrict__ x_q8_scales,
    const uint32_t* __restrict__ tile_meta,
    const uint32_t* __restrict__ tile_count,
    float* __restrict__ act_out_f32,
    uint32_t* __restrict__ act_q8_qs,
    float* __restrict__ act_q8_scales,
    int d_ff, int h, int k_used,
    uint32_t gu_bp_stride, uint32_t gu_sc_stride,
    float alpha, float limit,
    int act_type, int fuse_fwht, int out_mode)
{
#if DUBU_WMMA_GFX11
    const int tile = static_cast<int>(blockIdx.y);
    if (tile >= static_cast<int>(tile_count[0])) return;

    constexpr int BM = 16, BN = 64, BK = 64;
    __shared__ int8_t sX[2][BM][BK] __attribute__((aligned(16)));
    __shared__ int8_t sG[2][BN][BK] __attribute__((aligned(16)));
    __shared__ int8_t sU[2][BN][BK] __attribute__((aligned(16)));
    __shared__ float sX_sc[2][BM][2];
    __shared__ float sG_sc[2][BN][2];
    __shared__ float sU_sc[2][BN][2];

    const int tid = static_cast<int>(threadIdx.x);
    const int lane = tid & 31;
    const int wave = tid >> 5;   // 0..3 (each owns 16 N-cols)
    const int l16 = lane & 15;
    const int hi = lane >> 4;
    const int n0 = static_cast<int>(blockIdx.x) * BN;

    const int tm = tile * 34;
    const size_t exp_id = static_cast<size_t>(tile_meta[tm]);
    const int cnt = static_cast<int>(tile_meta[tm + 1]);
    const size_t bp_exp = exp_id * static_cast<size_t>(gu_bp_stride);
    const size_t sc_exp = exp_id * static_cast<size_t>(gu_sc_stride);

    const int bpr = h >> 5;
    const int x_qs_stride = h >> 2;
    const int sr = tid >> 2;     // 0..31 (first 16 load X)
    const int sq4 = tid & 3;
    const int bh_x = sq4 >> 1;
    const int half_x = sq4 & 1;
    const int sw_x = (sq4 ^ (sr & 3)) << 4;
    const bool x_valid = (sr < 16) && (sr < cnt);
    const int tok_id = x_valid ? static_cast<int>(tile_meta[tm + 2 + sr * 2]) : 0;

    const int wr = tid >> 1;     // 0..63
    const int bh_w = tid & 1;    // 0..1
    const int grow = n0 + wr;
    const bool r_valid = (grow < d_ff);
    const int rq = grow >> 2;
    const uint32_t s_sh = static_cast<uint32_t>((grow & 3) * 8);
    const int sw_w0 = ((bh_w * 2 + 0) ^ (wr & 3)) << 4;
    const int sw_w1 = ((bh_w * 2 + 1) ^ (wr & 3)) << 4;
    const bool gated = (act_type != 4);

    uint4 qx;
    float dx = 0.0f;
    uint32_t gph0 = 0, gph1 = 0, gpl0 = 0, gpl1 = 0, gsc_raw = 0;
    uint32_t uph0 = 0, uph1 = 0, upl0 = 0, upl1 = 0, usc_raw = 0;

    auto load_tile = [&](int k0) {
        if (x_valid) {
            qx = *reinterpret_cast<const uint4*>(
                x_q8_qs + static_cast<int64_t>(tok_id) * x_qs_stride + (k0 >> 2) + sq4 * 4);
            if (half_x == 0) dx = x_q8_scales[static_cast<int64_t>(tok_id) * bpr + (k0 >> 5) + bh_x];
        }
        if (r_valid) {
            const int blk = (k0 >> 5) + bh_w;
            const size_t sc_off = sc_exp + static_cast<size_t>(rq * bpr + blk);
            const size_t bp_off = bp_exp + static_cast<size_t>(grow * bpr + blk) * 2u;
            if (gated) {
                gsc_raw = gate_sc[sc_off];
                gph0 = gate_hi[bp_off]; gph1 = gate_hi[bp_off + 1u];
                gpl0 = gate_lo[bp_off]; gpl1 = gate_lo[bp_off + 1u];
            }
            usc_raw = up_sc[sc_off];
            uph0 = up_hi[bp_off]; uph1 = up_hi[bp_off + 1u];
            upl0 = up_lo[bp_off]; upl1 = up_lo[bp_off + 1u];
        }
    };

    auto store_tile = [&](int buf) {
        const uint4 z4 = make_uint4(0u, 0u, 0u, 0u);
        if (sr < 16) {
            if (x_valid) { *reinterpret_cast<uint4*>(&sX[buf][sr][sw_x]) = qx; }
            else { *reinterpret_cast<uint4*>(&sX[buf][sr][sw_x]) = z4; }
            if (half_x == 0) sX_sc[buf][sr][bh_x] = x_valid ? dx : 0.0f;
        }
        if (r_valid) {
            if (gated) {
                *reinterpret_cast<uint4*>(&sG[buf][wr][sw_w0]) = unpack_uprog24_half_i8(gph0, gpl0);
                *reinterpret_cast<uint4*>(&sG[buf][wr][sw_w1]) = unpack_uprog24_half_i8(gph1, gpl1);
                sG_sc[buf][wr][bh_w] = 0.5f * unpack_ue5m3_f32(gsc_raw >> s_sh);
            }
            *reinterpret_cast<uint4*>(&sU[buf][wr][sw_w0]) = unpack_uprog24_half_i8(uph0, upl0);
            *reinterpret_cast<uint4*>(&sU[buf][wr][sw_w1]) = unpack_uprog24_half_i8(uph1, upl1);
            sU_sc[buf][wr][bh_w] = 0.5f * unpack_ue5m3_f32(usc_raw >> s_sh);
        } else {
            if (gated) {
                *reinterpret_cast<uint4*>(&sG[buf][wr][sw_w0]) = z4;
                *reinterpret_cast<uint4*>(&sG[buf][wr][sw_w1]) = z4;
                sG_sc[buf][wr][bh_w] = 0.0f;
            }
            *reinterpret_cast<uint4*>(&sU[buf][wr][sw_w0]) = z4;
            *reinterpret_cast<uint4*>(&sU[buf][wr][sw_w1]) = z4;
            sU_sc[buf][wr][bh_w] = 0.0f;
        }
    };

    f32x8_t acc_g = f32x8_t{0, 0, 0, 0, 0, 0, 0, 0};
    f32x8_t acc_u = f32x8_t{0, 0, 0, 0, 0, 0, 0, 0};

    load_tile(0);
    store_tile(0);
    lds_barrier();

    const int br = wave * 16 + l16;
    const int r_mask = l16 & 3;
    int buf = 0;

    for (int k0 = 0; k0 < h; k0 += BK) {
        const bool more = (k0 + BK) < h;
        const int nbuf = buf ^ 1;
        if (more) load_tile(k0 + BK);

#pragma clang loop unroll(disable)
        for (int b_sub = 0; b_sub < 2; ++b_sub) {
            i32x8_t ig = {0,0,0,0,0,0,0,0};
            i32x8_t iu = {0,0,0,0,0,0,0,0};
#pragma unroll
            for (int sub = 0; sub < 2; ++sub) {
                const int c = (b_sub << 1) | sub;
                const int sw_k = (c ^ r_mask) << 4;
                const i8x16_t xv = load_i8_16_u4(&sX[buf][l16][sw_k]);
                if (gated) {
                    const i8x16_t gv = load_i8_16_u4(&sG[buf][br][sw_k]);
                    ig = __builtin_amdgcn_wmma_i32_16x16x16_iu8_w32(true, xv, true, gv, ig, false);
                }
                const i8x16_t uv = load_i8_16_u4(&sU[buf][br][sw_k]);
                iu = __builtin_amdgcn_wmma_i32_16x16x16_iu8_w32(true, xv, true, uv, iu, false);
            }
            const float sg = gated ? sG_sc[buf][br][b_sub] : 0.0f;
            const float su = sU_sc[buf][br][b_sub];
#pragma unroll
            for (int e = 0; e < 8; ++e) {
                const float sx = sX_sc[buf][wmma_d_row(e, hi)][b_sub];
                if (gated) acc_g[e] = fmaf(static_cast<float>(ig[e]), sx * sg, acc_g[e]);
                acc_u[e] = fmaf(static_cast<float>(iu[e]), sx * su, acc_u[e]);
            }
        }

        if (more) {
            store_tile(nbuf);
            lds_barrier();
        }
        buf = nbuf;
    }

    const int col_local = wave * 16 + l16;
    const int col_global = n0 + col_local;
    if (fuse_fwht || out_mode == 1) {
        // Reuse sG (8 KiB = 2048 f32 >= 16*64 = 1024 f32) for in-LDS FWHT_32.
        lds_barrier();
        float* sh_act = reinterpret_cast<float*>(&sG[0][0][0]);
#pragma unroll
        for (int e = 0; e < 8; ++e) {
            const int lm = wmma_d_row(e, hi);
            sh_act[lm * 64 + col_local] = (lm < cnt && col_global < d_ff)
                ? moe_act_val_f32(acc_g[e], acc_u[e], alpha, limit, act_type)
                : 0.0f;
        }
        lds_barrier();
        const int n_blks_dff = d_ff >> 5;
        const int blk_x0 = n0 >> 5;
        for (int lm = wave; lm < cnt; lm += 4) {
            const size_t sl = static_cast<size_t>(tile_meta[tm + 2 + lm * 2]) * static_cast<size_t>(k_used)
                + static_cast<size_t>(tile_meta[tm + 3 + lm * 2]);
            if (out_mode == 1) {
                wave32_fwht32_q8_1_nosum(sh_act + lm * 64, lane, sl * n_blks_dff + blk_x0, act_q8_qs, act_q8_scales);
                if (blk_x0 + 1 < n_blks_dff) {
                    wave32_fwht32_q8_1_nosum(sh_act + lm * 64 + 32, lane, sl * n_blks_dff + blk_x0 + 1, act_q8_qs, act_q8_scales);
                }
            } else {
                wave32_fwht32_f32_store(sh_act + lm * 64, lane, act_out_f32 + sl * d_ff + n0);
                if (n0 + 32 < d_ff) {
                    wave32_fwht32_f32_store(sh_act + lm * 64 + 32, lane, act_out_f32 + sl * d_ff + n0 + 32);
                }
            }
        }
    } else if (col_global < d_ff) {
#pragma unroll
        for (int e = 0; e < 8; ++e) {
            const int lm = wmma_d_row(e, hi);
            if (lm < cnt) {
                const size_t sl = static_cast<size_t>(tile_meta[tm + 2 + lm * 2]) * static_cast<size_t>(k_used)
                    + static_cast<size_t>(tile_meta[tm + 3 + lm * 2]);
                act_out_f32[sl * d_ff + col_global] = moe_act_val_f32(acc_g[e], acc_u[e], alpha, limit, act_type);
            }
        }
    }
#endif
}

// 2C-2: MoE Stage-2 UProg24 M16xN64xK64 INT8 WMMA (4 Wave32s, 11.25 KiB LDS -> 4+ WGs/CU)
extern "C" __global__ void __launch_bounds__(128, 4)
moe_stage2_uprog24_wmma_tile16_k64_i8(
    const uint32_t* __restrict__ down_hi,
    const uint32_t* __restrict__ down_lo,
    const uint32_t* __restrict__ down_sc,
    const uint32_t* __restrict__ act_q8_qs,
    const float* __restrict__ act_q8_scales,
    const uint32_t* __restrict__ tile_meta,
    const uint32_t* __restrict__ tile_count,
    float* __restrict__ slot_out,
    int h, int d_ff, int k_used,
    uint32_t dn_bp_stride, uint32_t dn_sc_stride)
{
#if DUBU_WMMA_GFX11
    const int tile = static_cast<int>(blockIdx.y);
    if (tile >= static_cast<int>(tile_count[0])) return;

    constexpr int BM = 16, BN = 64, BK = 64;
    __shared__ int8_t sX[2][BM][BK] __attribute__((aligned(16)));
    __shared__ int8_t sW[2][BN][BK] __attribute__((aligned(16)));
    __shared__ float sX_sc[2][BM][2];
    __shared__ float sW_sc[2][BN][2];

    const int tid = static_cast<int>(threadIdx.x);
    const int lane = tid & 31;
    const int wave = tid >> 5;
    const int l16 = lane & 15;
    const int hi = lane >> 4;
    const int n0 = static_cast<int>(blockIdx.x) * BN;

    const int tm = tile * 34;
    const size_t exp_id = static_cast<size_t>(tile_meta[tm]);
    const int cnt = static_cast<int>(tile_meta[tm + 1]);
    const size_t bp_exp = exp_id * static_cast<size_t>(dn_bp_stride);
    const size_t sc_exp = exp_id * static_cast<size_t>(dn_sc_stride);

    const int bpr = d_ff >> 5;
    const int x_qs_stride = d_ff >> 2;
    const int sr = tid >> 2;
    const int sq4 = tid & 3;
    const int bh_x = sq4 >> 1;
    const int half_x = sq4 & 1;
    const int sw_x = (sq4 ^ (sr & 3)) << 4;
    const bool x_valid = (sr < 16) && (sr < cnt);
    const size_t slot_id = x_valid
        ? (static_cast<size_t>(tile_meta[tm + 2 + sr * 2]) * static_cast<size_t>(k_used)
            + static_cast<size_t>(tile_meta[tm + 3 + sr * 2]))
        : 0u;

    const int wr = tid >> 1;
    const int bh_w = tid & 1;
    const int grow = n0 + wr;
    const bool r_valid = (grow < h);
    const int rq = grow >> 2;
    const uint32_t s_sh = static_cast<uint32_t>((grow & 3) * 8);
    const int sw_w0 = ((bh_w * 2 + 0) ^ (wr & 3)) << 4;
    const int sw_w1 = ((bh_w * 2 + 1) ^ (wr & 3)) << 4;

    uint4 qx;
    float dx = 0.0f;
    uint32_t ph0 = 0, ph1 = 0, pl0 = 0, pl1 = 0, sc_raw = 0;

    auto load_tile = [&](int k0) {
        if (x_valid) {
            qx = *reinterpret_cast<const uint4*>(
                act_q8_qs + slot_id * x_qs_stride + (k0 >> 2) + sq4 * 4);
            if (half_x == 0) dx = act_q8_scales[slot_id * bpr + (k0 >> 5) + bh_x];
        }
        if (r_valid) {
            const int blk = (k0 >> 5) + bh_w;
            sc_raw = down_sc[sc_exp + static_cast<size_t>(rq * bpr + blk)];
            const size_t bp_off = bp_exp + static_cast<size_t>(grow * bpr + blk) * 2u;
            ph0 = down_hi[bp_off]; ph1 = down_hi[bp_off + 1u];
            pl0 = down_lo[bp_off]; pl1 = down_lo[bp_off + 1u];
        }
    };

    auto store_tile = [&](int buf) {
        const uint4 z4 = make_uint4(0u, 0u, 0u, 0u);
        if (sr < 16) {
            if (x_valid) { *reinterpret_cast<uint4*>(&sX[buf][sr][sw_x]) = qx; }
            else { *reinterpret_cast<uint4*>(&sX[buf][sr][sw_x]) = z4; }
            if (half_x == 0) sX_sc[buf][sr][bh_x] = x_valid ? dx : 0.0f;
        }
        if (r_valid) {
            *reinterpret_cast<uint4*>(&sW[buf][wr][sw_w0]) = unpack_uprog24_half_i8(ph0, pl0);
            *reinterpret_cast<uint4*>(&sW[buf][wr][sw_w1]) = unpack_uprog24_half_i8(ph1, pl1);
            sW_sc[buf][wr][bh_w] = 0.5f * unpack_ue5m3_f32(sc_raw >> s_sh);
        } else {
            *reinterpret_cast<uint4*>(&sW[buf][wr][sw_w0]) = z4;
            *reinterpret_cast<uint4*>(&sW[buf][wr][sw_w1]) = z4;
            sW_sc[buf][wr][bh_w] = 0.0f;
        }
    };

    f32x8_t acc = f32x8_t{0, 0, 0, 0, 0, 0, 0, 0};

    load_tile(0);
    store_tile(0);
    lds_barrier();

    const int br = wave * 16 + l16;
    const int r_mask = l16 & 3;
    int buf = 0;

    for (int k0 = 0; k0 < d_ff; k0 += BK) {
        const bool more = (k0 + BK) < d_ff;
        const int nbuf = buf ^ 1;
        if (more) load_tile(k0 + BK);

#pragma clang loop unroll(disable)
        for (int b_sub = 0; b_sub < 2; ++b_sub) {
            i32x8_t iw = {0,0,0,0,0,0,0,0};
#pragma unroll
            for (int sub = 0; sub < 2; ++sub) {
                const int c = (b_sub << 1) | sub;
                const int sw_k = (c ^ r_mask) << 4;
                const i8x16_t xv = load_i8_16_u4(&sX[buf][l16][sw_k]);
                const i8x16_t wv = load_i8_16_u4(&sW[buf][br][sw_k]);
                iw = __builtin_amdgcn_wmma_i32_16x16x16_iu8_w32(true, xv, true, wv, iw, false);
            }
            const float sw = sW_sc[buf][br][b_sub];
#pragma unroll
            for (int e = 0; e < 8; ++e) {
                const float sx = sX_sc[buf][wmma_d_row(e, hi)][b_sub];
                acc[e] = fmaf(static_cast<float>(iw[e]), sx * sw, acc[e]);
            }
        }

        if (more) {
            store_tile(nbuf);
            lds_barrier();
        }
        buf = nbuf;
    }

    const int col_global = n0 + wave * 16 + l16;
    if (col_global < h) {
#pragma unroll
        for (int e = 0; e < 8; ++e) {
            const int lm = wmma_d_row(e, hi);
            if (lm < cnt) {
                const size_t sl = static_cast<size_t>(tile_meta[tm + 2 + lm * 2]) * static_cast<size_t>(k_used)
                    + static_cast<size_t>(tile_meta[tm + 3 + lm * 2]);
                slot_out[sl * h + col_global] = acc[e];
            }
        }
    }
#endif
}

// 2C-3: MoE Stage-1 Row-Quad U3_SLICED (FMT=1) / U2_I8 (FMT=0) M16xN64xK64 INT8 WMMA
template <int FMT>
static __device__ __forceinline__ void moe_stage1_rq_wmma_tile16_k64_i8_impl(
    const uint4* __restrict__ gate_b2,
    const uint4* __restrict__ gate_b1,
    const uint32_t* __restrict__ gate_sc,
    const uint4* __restrict__ up_b2,
    const uint4* __restrict__ up_b1,
    const uint32_t* __restrict__ up_sc,
    const uint32_t* __restrict__ x_q8_qs,
    const float* __restrict__ x_q8_scales,
    const uint32_t* __restrict__ tile_meta,
    const uint32_t* __restrict__ tile_count,
    float* __restrict__ act_out_f32,
    uint32_t* __restrict__ act_q8_qs,
    float* __restrict__ act_q8_scales,
    int d_ff, int h, int k_used,
    uint32_t gu_b2_v4_stride, uint32_t gu_b1_v4_stride, uint32_t gu_sc_stride,
    float alpha, float limit,
    int act_type, int fuse_fwht, int out_mode)
{
#if DUBU_WMMA_GFX11
    const int tile = static_cast<int>(blockIdx.y);
    if (tile >= static_cast<int>(tile_count[0])) return;

    constexpr int BM = 16, BN = 64, BK = 64;
    __shared__ int8_t sX[2][BM][BK] __attribute__((aligned(16)));
    __shared__ int8_t sG[2][BN][BK] __attribute__((aligned(16)));
    __shared__ int8_t sU[2][BN][BK] __attribute__((aligned(16)));
    __shared__ float sX_sc[2][BM][2];
    __shared__ float sG_sc[2][BN][2];
    __shared__ float sU_sc[2][BN][2];

    const int tid = static_cast<int>(threadIdx.x);
    const int lane = tid & 31;
    const int wave = tid >> 5;
    const int l16 = lane & 15;
    const int hi = lane >> 4;
    const int n0 = static_cast<int>(blockIdx.x) * BN;

    const int tm = tile * 34;
    const size_t exp_id = static_cast<size_t>(tile_meta[tm]);
    const int cnt = static_cast<int>(tile_meta[tm + 1]);
    const uint4* gb2_e = gate_b2 + exp_id * static_cast<size_t>(gu_b2_v4_stride);
    const uint4* gb1_e = gate_b1 + exp_id * static_cast<size_t>(gu_b1_v4_stride);
    const uint32_t* gsc_e = gate_sc + exp_id * static_cast<size_t>(gu_sc_stride);
    const uint4* ub2_e = up_b2 + exp_id * static_cast<size_t>(gu_b2_v4_stride);
    const uint4* ub1_e = up_b1 + exp_id * static_cast<size_t>(gu_b1_v4_stride);
    const uint32_t* usc_e = up_sc + exp_id * static_cast<size_t>(gu_sc_stride);

    const int bpr = h >> 5;
    const int x_qs_stride = h >> 2;
    const int sr = tid >> 2;
    const int sq4 = tid & 3;
    const int bh_x = sq4 >> 1;
    const int half_x = sq4 & 1;
    const int sw_x = (sq4 ^ (sr & 3)) << 4;
    const bool x_valid = (sr < 16) && (sr < cnt);
    const int tok_id = x_valid ? static_cast<int>(tile_meta[tm + 2 + sr * 2]) : 0;

    const int r_in_q = tid & 3;
    const int bh_w = (tid >> 2) & 1;
    const int rq_loc = tid >> 3;   // 0..15 (16 quads = 64 rows)
    const int wr = rq_loc * 4 + r_in_q;
    const int grow = n0 + wr;
    const bool r_valid = (grow < d_ff);
    const int rq = (n0 >> 2) + rq_loc;
    const int sw_w0 = ((bh_w * 2 + 0) ^ (wr & 3)) << 4;
    const int sw_w1 = ((bh_w * 2 + 1) ^ (wr & 3)) << 4;
    const bool gated = (act_type != 4);

    uint4 qx;
    float dx = 0.0f;
    RqTileRegs<FMT> rg, ru;

    auto load_tile = [&](int k0) {
        if (x_valid) {
            qx = *reinterpret_cast<const uint4*>(
                x_q8_qs + static_cast<int64_t>(tok_id) * x_qs_stride + (k0 >> 2) + sq4 * 4);
            if (half_x == 0) dx = x_q8_scales[static_cast<int64_t>(tok_id) * bpr + (k0 >> 5) + bh_x];
        }
        if (r_valid) {
            const int blk = (k0 >> 5) + bh_w;
            if (gated) load_rq_blk32_coalesced<FMT>(gb2_e, gb1_e, gsc_e, gsc_e, rq, r_in_q, bpr, blk, rg);
            load_rq_blk32_coalesced<FMT>(ub2_e, ub1_e, usc_e, usc_e, rq, r_in_q, bpr, blk, ru);
        }
    };

    auto store_tile = [&](int buf) {
        const uint4 z4 = make_uint4(0u, 0u, 0u, 0u);
        if (sr < 16) {
            if (x_valid) { *reinterpret_cast<uint4*>(&sX[buf][sr][sw_x]) = qx; }
            else { *reinterpret_cast<uint4*>(&sX[buf][sr][sw_x]) = z4; }
            if (half_x == 0) sX_sc[buf][sr][bh_x] = x_valid ? dx : 0.0f;
        }
        if (r_valid) {
            uint4 q0, q1;
            float sc;
            if (gated) {
                dequant_rq_regs_to_i8_pair<FMT>(rg, static_cast<uint32_t>(r_in_q * 8), q0, q1, sc);
                *reinterpret_cast<uint4*>(&sG[buf][wr][sw_w0]) = q0;
                *reinterpret_cast<uint4*>(&sG[buf][wr][sw_w1]) = q1;
                sG_sc[buf][wr][bh_w] = sc;
            }
            dequant_rq_regs_to_i8_pair<FMT>(ru, static_cast<uint32_t>(r_in_q * 8), q0, q1, sc);
            *reinterpret_cast<uint4*>(&sU[buf][wr][sw_w0]) = q0;
            *reinterpret_cast<uint4*>(&sU[buf][wr][sw_w1]) = q1;
            sU_sc[buf][wr][bh_w] = sc;
        } else {
            if (gated) {
                *reinterpret_cast<uint4*>(&sG[buf][wr][sw_w0]) = z4;
                *reinterpret_cast<uint4*>(&sG[buf][wr][sw_w1]) = z4;
                sG_sc[buf][wr][bh_w] = 0.0f;
            }
            *reinterpret_cast<uint4*>(&sU[buf][wr][sw_w0]) = z4;
            *reinterpret_cast<uint4*>(&sU[buf][wr][sw_w1]) = z4;
            sU_sc[buf][wr][bh_w] = 0.0f;
        }
    };

    f32x8_t acc_g = f32x8_t{0, 0, 0, 0, 0, 0, 0, 0};
    f32x8_t acc_u = f32x8_t{0, 0, 0, 0, 0, 0, 0, 0};

    load_tile(0);
    store_tile(0);
    lds_barrier();

    const int br = wave * 16 + l16;
    const int r_mask = l16 & 3;
    int buf = 0;

    for (int k0 = 0; k0 < h; k0 += BK) {
        const bool more = (k0 + BK) < h;
        const int nbuf = buf ^ 1;
        if (more) load_tile(k0 + BK);

#pragma clang loop unroll(disable)
        for (int b_sub = 0; b_sub < 2; ++b_sub) {
            i32x8_t ig = {0,0,0,0,0,0,0,0};
            i32x8_t iu = {0,0,0,0,0,0,0,0};
#pragma unroll
            for (int sub = 0; sub < 2; ++sub) {
                const int c = (b_sub << 1) | sub;
                const int sw_k = (c ^ r_mask) << 4;
                const i8x16_t xv = load_i8_16_u4(&sX[buf][l16][sw_k]);
                if (gated) {
                    const i8x16_t gv = load_i8_16_u4(&sG[buf][br][sw_k]);
                    ig = __builtin_amdgcn_wmma_i32_16x16x16_iu8_w32(true, xv, true, gv, ig, false);
                }
                const i8x16_t uv = load_i8_16_u4(&sU[buf][br][sw_k]);
                iu = __builtin_amdgcn_wmma_i32_16x16x16_iu8_w32(true, xv, true, uv, iu, false);
            }
            const float sg = gated ? sG_sc[buf][br][b_sub] : 0.0f;
            const float su = sU_sc[buf][br][b_sub];
#pragma unroll
            for (int e = 0; e < 8; ++e) {
                const float sx = sX_sc[buf][wmma_d_row(e, hi)][b_sub];
                if (gated) acc_g[e] = fmaf(static_cast<float>(ig[e]), sx * sg, acc_g[e]);
                acc_u[e] = fmaf(static_cast<float>(iu[e]), sx * su, acc_u[e]);
            }
        }

        if (more) {
            store_tile(nbuf);
            lds_barrier();
        }
        buf = nbuf;
    }

    const int col_local = wave * 16 + l16;
    const int col_global = n0 + col_local;
    if (fuse_fwht || out_mode == 1) {
        lds_barrier();
        float* sh_act = reinterpret_cast<float*>(&sG[0][0][0]);
#pragma unroll
        for (int e = 0; e < 8; ++e) {
            const int lm = wmma_d_row(e, hi);
            sh_act[lm * 64 + col_local] = (lm < cnt && col_global < d_ff)
                ? moe_act_val_f32(acc_g[e], acc_u[e], alpha, limit, act_type)
                : 0.0f;
        }
        lds_barrier();
        const int n_blks_dff = d_ff >> 5;
        const int blk_x0 = n0 >> 5;
        for (int lm = wave; lm < cnt; lm += 4) {
            const size_t sl = static_cast<size_t>(tile_meta[tm + 2 + lm * 2]) * static_cast<size_t>(k_used)
                + static_cast<size_t>(tile_meta[tm + 3 + lm * 2]);
            if (out_mode == 1) {
                wave32_fwht32_q8_1_nosum(sh_act + lm * 64, lane, sl * n_blks_dff + blk_x0, act_q8_qs, act_q8_scales);
                if (blk_x0 + 1 < n_blks_dff) {
                    wave32_fwht32_q8_1_nosum(sh_act + lm * 64 + 32, lane, sl * n_blks_dff + blk_x0 + 1, act_q8_qs, act_q8_scales);
                }
            } else {
                wave32_fwht32_f32_store(sh_act + lm * 64, lane, act_out_f32 + sl * d_ff + n0);
                if (n0 + 32 < d_ff) {
                    wave32_fwht32_f32_store(sh_act + lm * 64 + 32, lane, act_out_f32 + sl * d_ff + n0 + 32);
                }
            }
        }
    } else if (col_global < d_ff) {
#pragma unroll
        for (int e = 0; e < 8; ++e) {
            const int lm = wmma_d_row(e, hi);
            if (lm < cnt) {
                const size_t sl = static_cast<size_t>(tile_meta[tm + 2 + lm * 2]) * static_cast<size_t>(k_used)
                    + static_cast<size_t>(tile_meta[tm + 3 + lm * 2]);
                act_out_f32[sl * d_ff + col_global] = moe_act_val_f32(acc_g[e], acc_u[e], alpha, limit, act_type);
            }
        }
    }
#endif
}

template <int FMT>
static __device__ __forceinline__ void moe_stage2_rq_wmma_tile16_k64_i8_impl(
    const uint4* __restrict__ down_b2,
    const uint4* __restrict__ down_b1,
    const uint32_t* __restrict__ down_sc,
    const uint32_t* __restrict__ act_q8_qs,
    const float* __restrict__ act_q8_scales,
    const uint32_t* __restrict__ tile_meta,
    const uint32_t* __restrict__ tile_count,
    float* __restrict__ slot_out,
    int h, int d_ff, int k_used,
    uint32_t dn_b2_v4_stride, uint32_t dn_b1_v4_stride, uint32_t dn_sc_stride)
{
#if DUBU_WMMA_GFX11
    const int tile = static_cast<int>(blockIdx.y);
    if (tile >= static_cast<int>(tile_count[0])) return;

    constexpr int BM = 16, BN = 64, BK = 64;
    __shared__ int8_t sX[2][BM][BK] __attribute__((aligned(16)));
    __shared__ int8_t sW[2][BN][BK] __attribute__((aligned(16)));
    __shared__ float sX_sc[2][BM][2];
    __shared__ float sW_sc[2][BN][2];

    const int tid = static_cast<int>(threadIdx.x);
    const int lane = tid & 31;
    const int wave = tid >> 5;
    const int l16 = lane & 15;
    const int hi = lane >> 4;
    const int n0 = static_cast<int>(blockIdx.x) * BN;

    const int tm = tile * 34;
    const size_t exp_id = static_cast<size_t>(tile_meta[tm]);
    const int cnt = static_cast<int>(tile_meta[tm + 1]);
    const uint4* db2_e = down_b2 + exp_id * static_cast<size_t>(dn_b2_v4_stride);
    const uint4* db1_e = down_b1 + exp_id * static_cast<size_t>(dn_b1_v4_stride);
    const uint32_t* dsc_e = down_sc + exp_id * static_cast<size_t>(dn_sc_stride);

    const int bpr = d_ff >> 5;
    const int x_qs_stride = d_ff >> 2;
    const int sr = tid >> 2;
    const int sq4 = tid & 3;
    const int bh_x = sq4 >> 1;
    const int half_x = sq4 & 1;
    const int sw_x = (sq4 ^ (sr & 3)) << 4;
    const bool x_valid = (sr < 16) && (sr < cnt);
    const size_t slot_id = x_valid
        ? (static_cast<size_t>(tile_meta[tm + 2 + sr * 2]) * static_cast<size_t>(k_used)
            + static_cast<size_t>(tile_meta[tm + 3 + sr * 2]))
        : 0u;

    const int r_in_q = tid & 3;
    const int bh_w = (tid >> 2) & 1;
    const int rq_loc = tid >> 3;
    const int wr = rq_loc * 4 + r_in_q;
    const int grow = n0 + wr;
    const bool r_valid = (grow < h);
    const int rq = (n0 >> 2) + rq_loc;
    const int sw_w0 = ((bh_w * 2 + 0) ^ (wr & 3)) << 4;
    const int sw_w1 = ((bh_w * 2 + 1) ^ (wr & 3)) << 4;

    uint4 qx;
    float dx = 0.0f;
    RqTileRegs<FMT> rw;

    auto load_tile = [&](int k0) {
        if (x_valid) {
            qx = *reinterpret_cast<const uint4*>(
                act_q8_qs + slot_id * x_qs_stride + (k0 >> 2) + sq4 * 4);
            if (half_x == 0) dx = act_q8_scales[slot_id * bpr + (k0 >> 5) + bh_x];
        }
        if (r_valid) {
            const int blk = (k0 >> 5) + bh_w;
            load_rq_blk32_coalesced<FMT>(db2_e, db1_e, dsc_e, dsc_e, rq, r_in_q, bpr, blk, rw);
        }
    };

    auto store_tile = [&](int buf) {
        const uint4 z4 = make_uint4(0u, 0u, 0u, 0u);
        if (sr < 16) {
            if (x_valid) { *reinterpret_cast<uint4*>(&sX[buf][sr][sw_x]) = qx; }
            else { *reinterpret_cast<uint4*>(&sX[buf][sr][sw_x]) = z4; }
            if (half_x == 0) sX_sc[buf][sr][bh_x] = x_valid ? dx : 0.0f;
        }
        if (r_valid) {
            uint4 q0, q1;
            float sc;
            dequant_rq_regs_to_i8_pair<FMT>(rw, static_cast<uint32_t>(r_in_q * 8), q0, q1, sc);
            *reinterpret_cast<uint4*>(&sW[buf][wr][sw_w0]) = q0;
            *reinterpret_cast<uint4*>(&sW[buf][wr][sw_w1]) = q1;
            sW_sc[buf][wr][bh_w] = sc;
        } else {
            *reinterpret_cast<uint4*>(&sW[buf][wr][sw_w0]) = z4;
            *reinterpret_cast<uint4*>(&sW[buf][wr][sw_w1]) = z4;
            sW_sc[buf][wr][bh_w] = 0.0f;
        }
    };

    f32x8_t acc = f32x8_t{0, 0, 0, 0, 0, 0, 0, 0};

    load_tile(0);
    store_tile(0);
    lds_barrier();

    const int br = wave * 16 + l16;
    const int r_mask = l16 & 3;
    int buf = 0;

    for (int k0 = 0; k0 < d_ff; k0 += BK) {
        const bool more = (k0 + BK) < d_ff;
        const int nbuf = buf ^ 1;
        if (more) load_tile(k0 + BK);

#pragma clang loop unroll(disable)
        for (int b_sub = 0; b_sub < 2; ++b_sub) {
            i32x8_t iw = {0,0,0,0,0,0,0,0};
#pragma unroll
            for (int sub = 0; sub < 2; ++sub) {
                const int c = (b_sub << 1) | sub;
                const int sw_k = (c ^ r_mask) << 4;
                const i8x16_t xv = load_i8_16_u4(&sX[buf][l16][sw_k]);
                const i8x16_t wv = load_i8_16_u4(&sW[buf][br][sw_k]);
                iw = __builtin_amdgcn_wmma_i32_16x16x16_iu8_w32(true, xv, true, wv, iw, false);
            }
            const float sw = sW_sc[buf][br][b_sub];
#pragma unroll
            for (int e = 0; e < 8; ++e) {
                const float sx = sX_sc[buf][wmma_d_row(e, hi)][b_sub];
                acc[e] = fmaf(static_cast<float>(iw[e]), sx * sw, acc[e]);
            }
        }

        if (more) {
            store_tile(nbuf);
            lds_barrier();
        }
        buf = nbuf;
    }

    const int col_global = n0 + wave * 16 + l16;
    if (col_global < h) {
#pragma unroll
        for (int e = 0; e < 8; ++e) {
            const int lm = wmma_d_row(e, hi);
            if (lm < cnt) {
                const size_t sl = static_cast<size_t>(tile_meta[tm + 2 + lm * 2]) * static_cast<size_t>(k_used)
                    + static_cast<size_t>(tile_meta[tm + 3 + lm * 2]);
                slot_out[sl * h + col_global] = acc[e];
            }
        }
    }
#endif
}

extern "C" __global__ void __launch_bounds__(128, 3)
moe_stage1_rq_fmt0_wmma_tile16_k64_i8(
    const uint4* __restrict__ gate_b2, const uint4* __restrict__ gate_b1, const uint32_t* __restrict__ gate_sc,
    const uint4* __restrict__ up_b2, const uint4* __restrict__ up_b1, const uint32_t* __restrict__ up_sc,
    const uint32_t* __restrict__ x_q8_qs, const float* __restrict__ x_q8_scales,
    const uint32_t* __restrict__ tile_meta, const uint32_t* __restrict__ tile_count,
    float* __restrict__ act_out_f32, uint32_t* __restrict__ act_q8_qs, float* __restrict__ act_q8_scales,
    int d_ff, int h, int k_used, uint32_t gu_b2_v4_stride, uint32_t gu_b1_v4_stride, uint32_t gu_sc_stride,
    float alpha, float limit, int act_type, int fuse_fwht, int out_mode) {
    moe_stage1_rq_wmma_tile16_k64_i8_impl<0>(gate_b2, gate_b1, gate_sc, up_b2, up_b1, up_sc, x_q8_qs, x_q8_scales, tile_meta, tile_count, act_out_f32, act_q8_qs, act_q8_scales, d_ff, h, k_used, gu_b2_v4_stride, gu_b1_v4_stride, gu_sc_stride, alpha, limit, act_type, fuse_fwht, out_mode);
}

extern "C" __global__ void __launch_bounds__(128, 3)
moe_stage1_rq_fmt1_wmma_tile16_k64_i8(
    const uint4* __restrict__ gate_b2, const uint4* __restrict__ gate_b1, const uint32_t* __restrict__ gate_sc,
    const uint4* __restrict__ up_b2, const uint4* __restrict__ up_b1, const uint32_t* __restrict__ up_sc,
    const uint32_t* __restrict__ x_q8_qs, const float* __restrict__ x_q8_scales,
    const uint32_t* __restrict__ tile_meta, const uint32_t* __restrict__ tile_count,
    float* __restrict__ act_out_f32, uint32_t* __restrict__ act_q8_qs, float* __restrict__ act_q8_scales,
    int d_ff, int h, int k_used, uint32_t gu_b2_v4_stride, uint32_t gu_b1_v4_stride, uint32_t gu_sc_stride,
    float alpha, float limit, int act_type, int fuse_fwht, int out_mode) {
    moe_stage1_rq_wmma_tile16_k64_i8_impl<1>(gate_b2, gate_b1, gate_sc, up_b2, up_b1, up_sc, x_q8_qs, x_q8_scales, tile_meta, tile_count, act_out_f32, act_q8_qs, act_q8_scales, d_ff, h, k_used, gu_b2_v4_stride, gu_b1_v4_stride, gu_sc_stride, alpha, limit, act_type, fuse_fwht, out_mode);
}

extern "C" __global__ void __launch_bounds__(128, 4)
moe_stage2_rq_fmt0_wmma_tile16_k64_i8(
    const uint4* __restrict__ down_b2, const uint4* __restrict__ down_b1, const uint32_t* __restrict__ down_sc,
    const uint32_t* __restrict__ act_q8_qs, const float* __restrict__ act_q8_scales,
    const uint32_t* __restrict__ tile_meta, const uint32_t* __restrict__ tile_count,
    float* __restrict__ slot_out, int h, int d_ff, int k_used,
    uint32_t dn_b2_v4_stride, uint32_t dn_b1_v4_stride, uint32_t dn_sc_stride) {
    moe_stage2_rq_wmma_tile16_k64_i8_impl<0>(down_b2, down_b1, down_sc, act_q8_qs, act_q8_scales, tile_meta, tile_count, slot_out, h, d_ff, k_used, dn_b2_v4_stride, dn_b1_v4_stride, dn_sc_stride);
}

extern "C" __global__ void __launch_bounds__(128, 4)
moe_stage2_rq_fmt1_wmma_tile16_k64_i8(
    const uint4* __restrict__ down_b2, const uint4* __restrict__ down_b1, const uint32_t* __restrict__ down_sc,
    const uint32_t* __restrict__ act_q8_qs, const float* __restrict__ act_q8_scales,
    const uint32_t* __restrict__ tile_meta, const uint32_t* __restrict__ tile_count,
    float* __restrict__ slot_out, int h, int d_ff, int k_used,
    uint32_t dn_b2_v4_stride, uint32_t dn_b1_v4_stride, uint32_t dn_sc_stride) {
    moe_stage2_rq_wmma_tile16_k64_i8_impl<1>(down_b2, down_b1, down_sc, act_q8_qs, act_q8_scales, tile_meta, tile_count, slot_out, h, d_ff, k_used, dn_b2_v4_stride, dn_b1_v4_stride, dn_sc_stride);
}

