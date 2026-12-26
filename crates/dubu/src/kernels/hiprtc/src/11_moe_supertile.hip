// ---------------------------------------------------------------------------
// Qwen4 MoE prefill "expert super-tile" kernels (exp-2).
// Metadata: super-tile records are 68 u32 = [expert, cnt, (tok, slot)*32, 0, 0];
// legacy tile16 records are 34 u32 = [expert, cnt, (tok, slot)*16].
// Stage 1/2 use N=128 per CTA (8 warps x 1 N16 block), BK=64, LDK=72 f16:
//   sA[32][72] (4,608 B) + sB[128][72] (18,432 B) = 23,040 B -> 2 WGs/CU.
// Grid is flattened 1D: bid = blockIdx.x; nb = bid % nb_blocks; tile = bid / nb_blocks.
// ---------------------------------------------------------------------------
static __device__ __forceinline__ float st_swiglu_val(float g, float u) {
    return (g / (1.0f + exp(-g))) * u;
}

static __device__ __forceinline__ float st_fwht32_lane(float v, uint32_t lane) {
    float p1 = __shfl_xor(v, 1, 32);
    v = (lane & 1u) ? (p1 - v) : (v + p1);
    float p2 = __shfl_xor(v, 2, 32);
    v = (lane & 2u) ? (p2 - v) : (v + p2);
    float p4 = __shfl_xor(v, 4, 32);
    v = (lane & 4u) ? (p4 - v) : (v + p4);
    float p8 = __shfl_xor(v, 8, 32);
    v = (lane & 8u) ? (p8 - v) : (v + p8);
    float p16 = __shfl_xor(v, 16, 32);
    v = (lane & 16u) ? (p16 - v) : (v + p16);
    return v * 0.1767767f;
}

static __device__ __forceinline__ void st_dequant_uprog24_blk32_regs(
    uint32_t ph0, uint32_t ph1, uint32_t pl0, uint32_t pl1, float s, uint4 out[4])
{
    const uint32_t ph_a[2] = {ph0, ph1};
    const uint32_t pl_a[2] = {pl0, pl1};
#pragma unroll
    for (int hf = 0; hf < 2; ++hf) {
        uint32_t ph = ph_a[hf];
        uint32_t pl = pl_a[hf];
        _Float16 h0[8], h1[8];
#pragma unroll
        for (int i = 0; i < 8; ++i) {
            const uint32_t q = ((ph & 3u) << 2) | (pl & 3u);
            h0[i] = static_cast<_Float16>(s * (static_cast<float>(q) - 7.5f));
            ph >>= 2;
            pl >>= 2;
        }
#pragma unroll
        for (int i = 0; i < 8; ++i) {
            const uint32_t q = ((ph & 3u) << 2) | (pl & 3u);
            h1[i] = static_cast<_Float16>(s * (static_cast<float>(q) - 7.5f));
            ph >>= 2;
            pl >>= 2;
        }
        out[hf * 2 + 0] = *reinterpret_cast<const uint4*>(h0);
        out[hf * 2 + 1] = *reinterpret_cast<const uint4*>(h1);
    }
}

// Single-CTA O(n_slots + n_experts) builder: histogram -> scan -> shared-atomic scatter.
// Writes both super-tile (68-stride) and legacy tile16 (34-stride) metadata + counts.
extern "C" __global__ void __launch_bounds__(256)
moe_supertile_build_kernel(
    const uint32_t* __restrict__ top_idx,
    uint32_t* __restrict__ super_meta,
    uint32_t* __restrict__ super_count,
    uint32_t* __restrict__ legacy_meta,
    uint32_t* __restrict__ legacy_count,
    int n_slots, int k_used, int n_experts)
{
    __shared__ uint32_t sh_cnt[512];
    __shared__ uint32_t sh_off_s[512];
    __shared__ uint32_t sh_cur_s[512];
    __shared__ uint32_t sh_off16[512];
    __shared__ uint32_t sh_cur16[512];
    const int tid = static_cast<int>(threadIdx.x);
    sh_cnt[tid] = 0u;
    sh_cnt[tid + 256] = 0u;
    __syncthreads();
    for (int g = tid; g < n_slots; g += 256) {
        const uint32_t e = top_idx[g];
        if (e < 512u) atomicAdd(&sh_cnt[e], 1u);
    }
    __syncthreads();
    if (tid == 0) {
        uint32_t acc_s = 0u;
        uint32_t acc16 = 0u;
        for (int e = 0; e < n_experts; ++e) {
            const uint32_t c = sh_cnt[e];
            sh_off_s[e] = acc_s;
            sh_off16[e] = acc16;
            sh_cur_s[e] = 0u;
            sh_cur16[e] = 0u;
            const uint32_t ns = (c + 31u) >> 5;
            for (uint32_t j = 0; j < ns; ++j) {
                uint32_t cnt = c - j * 32u;
                if (cnt > 32u) cnt = 32u;
                const uint32_t tm = (acc_s + j) * 68u;
                super_meta[tm] = static_cast<uint32_t>(e);
                super_meta[tm + 1u] = cnt;
            }
            acc_s += ns;
            const uint32_t nt = (c + 15u) >> 4;
            for (uint32_t j = 0; j < nt; ++j) {
                uint32_t cnt = c - j * 16u;
                if (cnt > 16u) cnt = 16u;
                const uint32_t tm = (acc16 + j) * 34u;
                legacy_meta[tm] = static_cast<uint32_t>(e);
                legacy_meta[tm + 1u] = cnt;
            }
            acc16 += nt;
        }
        super_count[0] = acc_s;
        legacy_count[0] = acc16;
    }
    __syncthreads();
    for (int g = tid; g < n_slots; g += 256) {
        const uint32_t e = top_idx[g];
        if (e < static_cast<uint32_t>(n_experts)) {
            const uint32_t tok = static_cast<uint32_t>(g / k_used);
            const uint32_t slot = static_cast<uint32_t>(g % k_used);
            const uint32_t ps = atomicAdd(&sh_cur_s[e], 1u);
            const uint32_t ts = sh_off_s[e] + (ps >> 5);
            const uint32_t ws = ts * 68u + 2u + (ps & 31u) * 2u;
            super_meta[ws] = tok;
            super_meta[ws + 1u] = slot;
            const uint32_t p16 = atomicAdd(&sh_cur16[e], 1u);
            const uint32_t t16 = sh_off16[e] + (p16 >> 4);
            const uint32_t w16 = t16 * 34u + 2u + (p16 & 15u) * 2u;
            legacy_meta[w16] = tok;
            legacy_meta[w16 + 1u] = slot;
        }
    }
}

// Stage 1: gate + up + SwiGLU + fused FWHT-32, DQ4 (UProg24), qwen4 geometry.
// N=64 per CTA (grid.x = d_ff/64 = 8), fused single-phase sB[128][72] (gate rows 0..63,
// up rows 64..127) + sA[32][72] = 23,040 B, 2 barriers per K64 chunk, flattened 1D grid.
// Two partial accumulators per output reproduce the legacy tile16 split-K2 summation
// order exactly: even K64 chunks -> partial 0, odd chunks -> partial 1, summed once in
// the epilogue (`acc[0] + acc[1]`).
extern "C" __global__ void __launch_bounds__(256, 2)
moe_supertile_stage1_uprog24_wmma(
    const uint32_t* __restrict__ gate_hi,
    const uint32_t* __restrict__ gate_lo,
    const uint32_t* __restrict__ gate_sc,
    const uint32_t* __restrict__ up_hi,
    const uint32_t* __restrict__ up_lo,
    const uint32_t* __restrict__ up_sc,
    const float* __restrict__ x_rot,
    const uint32_t* __restrict__ super_meta,
    const uint32_t* __restrict__ tile_count,
    float* __restrict__ act_out,
    int d_ff, int h, int k_used, int nb_blocks,
    uint32_t gu_bp_stride_u32, uint32_t gu_sc_stride_u32)
{
    using Ops = WmmaOps<_Float16>;
    using frag_t = typename Ops::frag_t;
    constexpr int BK = 64, LDK = BK + 8, BN = 64;
    __shared__ _Float16 sA[32][LDK] __attribute__((aligned(16)));
    __shared__ _Float16 sB[2 * BN][LDK] __attribute__((aligned(16)));

    const int bid = static_cast<int>(blockIdx.x);
    const int nb = bid % nb_blocks;
    const int tile = bid / nb_blocks;
    if (tile >= static_cast<int>(tile_count[0])) return;
    const int r_base = nb * BN;

    const int tid = static_cast<int>(threadIdx.x);
    const int lane = tid & 31;
    const int wave = tid >> 5;
    const int l16 = lane & 15;
    const int hi = lane >> 4;
    const int k_sub = wmma_k_offset(hi);
    const int wn = wave & 3;
    const int sub = wave >> 2;   // warps 0..3 -> subtile 0, 4..7 -> subtile 1

    const int tm = tile * 68;
    const int exp_id = static_cast<int>(super_meta[tm]);
    const int cnt = static_cast<int>(super_meta[tm + 1]);
    const int n_sub = (cnt > 16) ? 2 : 1;
    const bool sub_active = sub < n_sub;

    const int h_u = h;
    const int bpr = h_u >> 5;
    const uint32_t bp_base = static_cast<uint32_t>(exp_id) * gu_bp_stride_u32;
    const uint32_t sc_base = static_cast<uint32_t>(exp_id) * gu_sc_stride_u32;

    const int xr = tid >> 3;
    const int xq = tid & 7;
    const bool x_valid = xr < cnt;
    // x_rot has `batch` rows (one per token): index by token only, matching legacy stage 1.
    const int x_sl = x_valid
        ? static_cast<int>(super_meta[tm + 2 + xr * 2])
        : 0;

    // Weight loader: tid 0..127 -> gate rows, tid 128..255 -> up rows (1 block32/thread).
    const bool is_up = tid >= 128;
    const int t2 = tid & 127;
    const int wr = t2 >> 1;      // 0..63
    const int bh = t2 & 1;       // block within BK
    const int g_row = r_base + wr;
    const bool r_valid = g_row < d_ff;
    const int rq = g_row >> 2;
    const uint32_t s_sh = static_cast<uint32_t>((g_row & 3) * 8);
    const uint32_t row_bp_base = bp_base + static_cast<uint32_t>(g_row * bpr * 2);
    const uint32_t row_sc_base = sc_base + static_cast<uint32_t>(rq * bpr);
    const uint32_t* my_hi = is_up ? up_hi : gate_hi;
    const uint32_t* my_lo = is_up ? up_lo : gate_lo;
    const uint32_t* my_sc = is_up ? up_sc : gate_sc;

    f32x8_t acc_g[2] = {f32x8_t{0, 0, 0, 0, 0, 0, 0, 0}, f32x8_t{0, 0, 0, 0, 0, 0, 0, 0}};
    f32x8_t acc_u[2] = {f32x8_t{0, 0, 0, 0, 0, 0, 0, 0}, f32x8_t{0, 0, 0, 0, 0, 0, 0, 0}};
    uint4 x_reg;
    uint4 w_reg[4];

    auto load_x = [&](int k0) {
        if (x_valid) {
            x_reg = ld_f32_8_to_f16_u4(x_rot + static_cast<size_t>(x_sl) * h_u + k0 + 8 * xq);
        } else {
            x_reg = make_uint4(0, 0, 0, 0);
        }
    };
    auto store_x = [&]() {
        *reinterpret_cast<uint4*>(&sA[xr][8 * xq]) = x_reg;
    };
    auto load_w = [&](int k0) {
        if (r_valid) {
            const int blk = (k0 >> 5) + bh;
            const uint32_t off = row_bp_base + static_cast<uint32_t>(blk * 2);
            const uint2 ph = *reinterpret_cast<const uint2*>(my_hi + off);
            const uint2 pl = *reinterpret_cast<const uint2*>(my_lo + off);
            const float s = unpack_ue5m3_f32(my_sc[row_sc_base + blk] >> s_sh);
            st_dequant_uprog24_blk32_regs(ph.x, ph.y, pl.x, pl.y, s, w_reg);
        } else {
            w_reg[0] = w_reg[1] = w_reg[2] = w_reg[3] = make_uint4(0, 0, 0, 0);
        }
    };
    auto store_w = [&]() {
        const int w_off = bh * 32;
        const int dst_row = (is_up ? BN : 0) + wr;
        *reinterpret_cast<uint4*>(&sB[dst_row][w_off + 0]) = w_reg[0];
        *reinterpret_cast<uint4*>(&sB[dst_row][w_off + 8]) = w_reg[1];
        *reinterpret_cast<uint4*>(&sB[dst_row][w_off + 16]) = w_reg[2];
        *reinterpret_cast<uint4*>(&sB[dst_row][w_off + 24]) = w_reg[3];
    };

    load_x(0);
    load_w(0);
    store_x();
    store_w();
    lds_barrier();

    const int a_row = sub * 16 + l16;
    const int b_row = 16 * wn + l16;

    for (int k0 = 0; k0 < h_u; k0 += BK) {
        const bool more = (k0 + BK) < h_u;
        if (more) {
            load_x(k0 + BK);
            load_w(k0 + BK);
        }
        if (sub_active) {
            const int par = (k0 >> 6) & 1;
            if (par == 0) {
#pragma unroll 1
                for (int ks = 0; ks < BK; ks += 16) {
                    const frag_t a = Ops::load_frag(&sA[a_row][ks + k_sub]);
                    const frag_t bg = Ops::load_frag(&sB[b_row][ks + k_sub]);
                    const frag_t bu = Ops::load_frag(&sB[BN + b_row][ks + k_sub]);
                    acc_g[0] = Ops::mma(a, bg, acc_g[0]);
                    acc_u[0] = Ops::mma(a, bu, acc_u[0]);
                }
            } else {
#pragma unroll 1
                for (int ks = 0; ks < BK; ks += 16) {
                    const frag_t a = Ops::load_frag(&sA[a_row][ks + k_sub]);
                    const frag_t bg = Ops::load_frag(&sB[b_row][ks + k_sub]);
                    const frag_t bu = Ops::load_frag(&sB[BN + b_row][ks + k_sub]);
                    acc_g[1] = Ops::mma(a, bg, acc_g[1]);
                    acc_u[1] = Ops::mma(a, bu, acc_u[1]);
                }
            }
        }
        if (more) {
            lds_barrier();
            store_x();
            store_w();
            lds_barrier();
        }
    }
    lds_barrier();

    // Epilogue: sB (18,432 B) reused as 32x80 f32 scratch (10,240 B).
    float* sh_epi = reinterpret_cast<float*>(&sB[0][0]);
    const int col_l = 16 * wn + l16;
    if (sub_active) {
#pragma unroll
        for (int e = 0; e < 8; ++e) {
            const int row = 16 * sub + 2 * e + hi;
            if (row < cnt) {
                sh_epi[row * 80 + col_l] =
                    st_swiglu_val(acc_g[0][e] + acc_g[1][e], acc_u[0][e] + acc_u[1][e]);
            }
        }
    }
    lds_barrier();
    // FWHT: 8 warps = 2 col blocks x 4 row groups of 8 rows.
    const int blk32 = wave & 1;
    const int row_grp = wave >> 1;   // 0..3 -> rows row_grp*8 .. +7
    const int out_col = r_base + blk32 * 32 + lane;
    const bool col_ok = out_col < d_ff;
#pragma unroll
    for (int pass = 0; pass < 8; ++pass) {
        const int row = row_grp * 8 + pass;
        if (row < cnt && col_ok) {
            const float v = sh_epi[row * 80 + blk32 * 32 + lane];
            const float rv = st_fwht32_lane(v, static_cast<uint32_t>(lane));
            const int col_sl = static_cast<int>(super_meta[tm + 2 + row * 2]) * k_used
                + static_cast<int>(super_meta[tm + 3 + row * 2]);
            act_out[static_cast<size_t>(col_sl) * d_ff + out_col] = rv;
        }
    }
}


// Stage 2: down_proj DQ4 (UProg24), qwen4 geometry, direct slot_out write.
extern "C" __global__ void __launch_bounds__(256, 2)
moe_supertile_stage2_uprog24_wmma(
    const uint32_t* __restrict__ down_hi,
    const uint32_t* __restrict__ down_lo,
    const uint32_t* __restrict__ down_sc,
    const float* __restrict__ act_rot,
    const uint32_t* __restrict__ super_meta,
    const uint32_t* __restrict__ tile_count,
    float* __restrict__ slot_out,
    int h, int d_ff, int k_used, int nb_blocks,
    uint32_t dn_bp_stride_u32, uint32_t dn_sc_stride_u32)
{
#if DUBU_HAS_WMMA
    using Ops = WmmaOps<_Float16>;
    using frag_t = typename Ops::frag_t;

    constexpr int BK = 64, LDK = BK + 8, BM = 32, BN = 128;
    __shared__ _Float16 sA[BM][LDK] __attribute__((aligned(16)));
    __shared__ _Float16 sB[BN][LDK] __attribute__((aligned(16)));

    const int bid = static_cast<int>(blockIdx.x);
    const int nb = bid % nb_blocks;
    const int tile = bid / nb_blocks;
    if (tile >= static_cast<int>(tile_count[0])) return;
    const int r_base = nb * BN;

    const int tid = static_cast<int>(threadIdx.x);
    const int lane = tid & 31;
    const int wave = tid >> 5;
    const int l16 = lane & 15;
    const int hi = lane >> 4;
    const int k_sub = wmma_k_offset(hi);

    const int tm = tile * 68;
    const int exp_id = static_cast<int>(super_meta[tm]);
    const int cnt = static_cast<int>(super_meta[tm + 1]);
    const int n_sub = (cnt > 16) ? 2 : 1;

    const int bpr = d_ff >> 5;
    const uint32_t bp_base = static_cast<uint32_t>(exp_id) * dn_bp_stride_u32;
    const uint32_t sc_base = static_cast<uint32_t>(exp_id) * dn_sc_stride_u32;

    const int xr = tid >> 3;
    const int xq = tid & 7;
    const bool x_valid = xr < cnt;
    const int x_sl = x_valid
        ? (static_cast<int>(super_meta[tm + 2 + xr * 2]) * k_used
           + static_cast<int>(super_meta[tm + 3 + xr * 2]))
        : 0;

    const int wr = tid >> 1;
    const int bh = tid & 1;
    const int g_row = r_base + wr;
    const bool r_valid = g_row < h;
    const int rq = g_row >> 2;
    const uint32_t s_sh = static_cast<uint32_t>((g_row & 3) * 8);
    const uint32_t row_bp_base = bp_base + static_cast<uint32_t>(g_row * bpr * 2);
    const uint32_t row_sc_base = sc_base + static_cast<uint32_t>(rq * bpr);

    f32x8_t acc[2][2];
#pragma unroll
    for (int s = 0; s < 2; ++s)
#pragma unroll
        for (int p = 0; p < 2; ++p) acc[s][p] = f32x8_t{0, 0, 0, 0, 0, 0, 0, 0};

    uint4 x_reg;
    uint4 w_reg[4];

    auto load_x = [&](int k0) {
        if (x_valid) {
            x_reg = ld_f32_8_to_f16_u4(act_rot + static_cast<size_t>(x_sl) * d_ff + k0 + 8 * xq);
        } else {
            x_reg = make_uint4(0, 0, 0, 0);
        }
    };
    auto store_x = [&]() {
        *reinterpret_cast<uint4*>(&sA[xr][8 * xq]) = x_reg;
    };
    auto load_w = [&](int k0) {
        if (r_valid) {
            const int blk = (k0 >> 5) + bh;
            const uint32_t off = row_bp_base + static_cast<uint32_t>(blk * 2);
            const uint2 ph = *reinterpret_cast<const uint2*>(down_hi + off);
            const uint2 pl = *reinterpret_cast<const uint2*>(down_lo + off);
            const float s = unpack_ue5m3_f32(down_sc[row_sc_base + blk] >> s_sh);
            st_dequant_uprog24_blk32_regs(ph.x, ph.y, pl.x, pl.y, s, w_reg);
        } else {
            w_reg[0] = w_reg[1] = w_reg[2] = w_reg[3] = make_uint4(0, 0, 0, 0);
        }
    };
    auto store_w = [&]() {
        const int w_off = bh * 32;
        *reinterpret_cast<uint4*>(&sB[wr][w_off + 0]) = w_reg[0];
        *reinterpret_cast<uint4*>(&sB[wr][w_off + 8]) = w_reg[1];
        *reinterpret_cast<uint4*>(&sB[wr][w_off + 16]) = w_reg[2];
        *reinterpret_cast<uint4*>(&sB[wr][w_off + 24]) = w_reg[3];
    };

    load_x(0);
    load_w(0);
    store_x();
    store_w();
    lds_barrier();

    const int a_row0 = l16;
    const int a_row1 = 16 + l16;
    const int b_row = 16 * wave + l16;

    for (int k0 = 0; k0 < d_ff; k0 += BK) {
        const bool more = (k0 + BK) < d_ff;
        if (more) {
            load_x(k0 + BK);
            load_w(k0 + BK);
        }
        const int par = (k0 >> 6) & 1;
        if (par == 0) {
#pragma unroll 1
            for (int ks = 0; ks < BK; ks += 16) {
                const frag_t b = Ops::load_frag(&sB[b_row][ks + k_sub]);
                const frag_t a0 = Ops::load_frag(&sA[a_row0][ks + k_sub]);
                acc[0][0] = Ops::mma(a0, b, acc[0][0]);
                if (n_sub > 1) {
                    const frag_t a1 = Ops::load_frag(&sA[a_row1][ks + k_sub]);
                    acc[1][0] = Ops::mma(a1, b, acc[1][0]);
                }
            }
        } else {
#pragma unroll 1
            for (int ks = 0; ks < BK; ks += 16) {
                const frag_t b = Ops::load_frag(&sB[b_row][ks + k_sub]);
                const frag_t a0 = Ops::load_frag(&sA[a_row0][ks + k_sub]);
                acc[0][1] = Ops::mma(a0, b, acc[0][1]);
                if (n_sub > 1) {
                    const frag_t a1 = Ops::load_frag(&sA[a_row1][ks + k_sub]);
                    acc[1][1] = Ops::mma(a1, b, acc[1][1]);
                }
            }
        }
        if (more) {
            lds_barrier();
            store_x();
            store_w();
            lds_barrier();
        }
    }

    const int out_row = r_base + 16 * wave + l16;
    const bool row_ok = out_row < h;
#pragma unroll
    for (int s = 0; s < 2; ++s) {
        if (s < n_sub) {
#pragma unroll
            for (int e = 0; e < 8; ++e) {
                const int tokrow = 16 * s + 2 * e + hi;
                if (tokrow < cnt && row_ok) {
                    const int sl = static_cast<int>(super_meta[tm + 2 + tokrow * 2]) * k_used
                        + static_cast<int>(super_meta[tm + 3 + tokrow * 2]);
                    slot_out[static_cast<size_t>(sl) * h + out_row] =
                        acc[s][0][e] + acc[s][1][e];
                }
            }
        }
    }
#endif
}

// Stage 2: down_proj DQ3 (U3Sliced), row-quad b2/b1 layout, qwen4 geometry.
extern "C" __global__ void __launch_bounds__(256, 2)
moe_supertile_stage2_u3_wmma(
    const uint32_t* __restrict__ down_b2,
    const uint32_t* __restrict__ down_b1,
    const uint32_t* __restrict__ down_sc,
    const float* __restrict__ act_rot,
    const uint32_t* __restrict__ super_meta,
    const uint32_t* __restrict__ tile_count,
    float* __restrict__ slot_out,
    int h, int d_ff, int k_used, int nb_blocks,
    uint32_t dn_b2_u32_stride, uint32_t dn_b1_u32_stride, uint32_t dn_sc_stride_u32)
{
#if DUBU_HAS_WMMA
    using Ops = WmmaOps<_Float16>;
    using frag_t = typename Ops::frag_t;

    constexpr int BK = 64, LDK = BK + 8, BM = 32, BN = 128;
    __shared__ _Float16 sA[BM][LDK] __attribute__((aligned(16)));
    __shared__ _Float16 sB[BN][LDK] __attribute__((aligned(16)));

    const int bid = static_cast<int>(blockIdx.x);
    const int nb = bid % nb_blocks;
    const int tile = bid / nb_blocks;
    if (tile >= static_cast<int>(tile_count[0])) return;
    const int r_base = nb * BN;

    const int tid = static_cast<int>(threadIdx.x);
    const int lane = tid & 31;
    const int wave = tid >> 5;
    const int l16 = lane & 15;
    const int hi = lane >> 4;
    const int k_sub = wmma_k_offset(hi);

    const int tm = tile * 68;
    const int exp_id = static_cast<int>(super_meta[tm]);
    const int cnt = static_cast<int>(super_meta[tm + 1]);
    const int n_sub = (cnt > 16) ? 2 : 1;

    const int bpr = d_ff >> 5;
    const uint32_t b2_base = static_cast<uint32_t>(exp_id) * dn_b2_u32_stride;
    const uint32_t b1_base = static_cast<uint32_t>(exp_id) * dn_b1_u32_stride;
    const uint32_t sc_base = static_cast<uint32_t>(exp_id) * dn_sc_stride_u32;

    const int xr = tid >> 3;
    const int xq = tid & 7;
    const bool x_valid = xr < cnt;
    const int x_sl = x_valid
        ? (static_cast<int>(super_meta[tm + 2 + xr * 2]) * k_used
           + static_cast<int>(super_meta[tm + 3 + xr * 2]))
        : 0;

    const int wr = tid >> 1;
    const int bh = tid & 1;
    const int g_row = r_base + wr;
    const bool r_valid = g_row < h;
    const int rq = g_row >> 2;
    const int r_in_q = g_row & 3;
    const uint32_t s_sh = static_cast<uint32_t>(r_in_q * 8);
    const uint32_t sc_row_base = sc_base + static_cast<uint32_t>(rq * bpr);

    f32x8_t acc[2][2];
#pragma unroll
    for (int s = 0; s < 2; ++s)
#pragma unroll
        for (int p = 0; p < 2; ++p) acc[s][p] = f32x8_t{0, 0, 0, 0, 0, 0, 0, 0};

    uint4 x_reg;
    uint4 w_reg[4];

    auto load_x = [&](int k0) {
        if (x_valid) {
            x_reg = ld_f32_8_to_f16_u4(act_rot + static_cast<size_t>(x_sl) * d_ff + k0 + 8 * xq);
        } else {
            x_reg = make_uint4(0, 0, 0, 0);
        }
    };
    auto store_x = [&]() {
        *reinterpret_cast<uint4*>(&sA[xr][8 * xq]) = x_reg;
    };
    auto load_w = [&](int k0) {
        if (r_valid) {
            const int blk = (k0 >> 5) + bh;
            const int q_blk = rq * bpr + blk;
            const float s = unpack_ue5m3_f32(down_sc[sc_row_base + blk] >> s_sh);
            const float bias = -3.5f * s;
            const uint4 b2v0 = *reinterpret_cast<const uint4*>(
                down_b2 + b2_base + static_cast<uint32_t>(q_blk * 8));
            const uint4 b2v1 = *reinterpret_cast<const uint4*>(
                down_b2 + b2_base + static_cast<uint32_t>(q_blk * 8 + 4));
            const uint4 b1v = *reinterpret_cast<const uint4*>(
                down_b1 + b1_base + static_cast<uint32_t>(q_blk * 4));
            const uint32_t w2_0 = (r_in_q == 0) ? b2v0.x : (r_in_q == 1) ? b2v0.y
                : (r_in_q == 2) ? b2v0.z : b2v0.w;
            const uint32_t w2_1 = (r_in_q == 0) ? b2v1.x : (r_in_q == 1) ? b2v1.y
                : (r_in_q == 2) ? b2v1.z : b2v1.w;
            const uint32_t w1 = (r_in_q == 0) ? b1v.x : (r_in_q == 1) ? b1v.y
                : (r_in_q == 2) ? b1v.z : b1v.w;
            _Float16 hres[32];
            const uint32_t w2a[2] = {w2_0, w2_1};
#pragma unroll
            for (int hf = 0; hf < 2; ++hf) {
                uint32_t w2 = w2a[hf];
                uint32_t w1h = w1 >> (hf * 16);
#pragma unroll
                for (int i = 0; i < 16; ++i) {
                    const uint32_t u = ((w2 & 3u) << 1) | (w1h & 1u);
                    hres[hf * 16 + i] = static_cast<_Float16>(fmaf(static_cast<float>(u), s, bias));
                    w2 >>= 2;
                    w1h >>= 1;
                }
            }
            w_reg[0] = *reinterpret_cast<const uint4*>(&hres[0]);
            w_reg[1] = *reinterpret_cast<const uint4*>(&hres[8]);
            w_reg[2] = *reinterpret_cast<const uint4*>(&hres[16]);
            w_reg[3] = *reinterpret_cast<const uint4*>(&hres[24]);
        } else {
            w_reg[0] = w_reg[1] = w_reg[2] = w_reg[3] = make_uint4(0, 0, 0, 0);
        }
    };
    auto store_w = [&]() {
        const int w_off = bh * 32;
        *reinterpret_cast<uint4*>(&sB[wr][w_off + 0]) = w_reg[0];
        *reinterpret_cast<uint4*>(&sB[wr][w_off + 8]) = w_reg[1];
        *reinterpret_cast<uint4*>(&sB[wr][w_off + 16]) = w_reg[2];
        *reinterpret_cast<uint4*>(&sB[wr][w_off + 24]) = w_reg[3];
    };

    load_x(0);
    load_w(0);
    store_x();
    store_w();
    lds_barrier();

    const int a_row0 = l16;
    const int a_row1 = 16 + l16;
    const int b_row = 16 * wave + l16;

    for (int k0 = 0; k0 < d_ff; k0 += BK) {
        const bool more = (k0 + BK) < d_ff;
        if (more) {
            load_x(k0 + BK);
            load_w(k0 + BK);
        }
        const int par = (k0 >> 6) & 1;
        if (par == 0) {
#pragma unroll 1
            for (int ks = 0; ks < BK; ks += 16) {
                const frag_t b = Ops::load_frag(&sB[b_row][ks + k_sub]);
                const frag_t a0 = Ops::load_frag(&sA[a_row0][ks + k_sub]);
                acc[0][0] = Ops::mma(a0, b, acc[0][0]);
                if (n_sub > 1) {
                    const frag_t a1 = Ops::load_frag(&sA[a_row1][ks + k_sub]);
                    acc[1][0] = Ops::mma(a1, b, acc[1][0]);
                }
            }
        } else {
#pragma unroll 1
            for (int ks = 0; ks < BK; ks += 16) {
                const frag_t b = Ops::load_frag(&sB[b_row][ks + k_sub]);
                const frag_t a0 = Ops::load_frag(&sA[a_row0][ks + k_sub]);
                acc[0][1] = Ops::mma(a0, b, acc[0][1]);
                if (n_sub > 1) {
                    const frag_t a1 = Ops::load_frag(&sA[a_row1][ks + k_sub]);
                    acc[1][1] = Ops::mma(a1, b, acc[1][1]);
                }
            }
        }
        if (more) {
            lds_barrier();
            store_x();
            store_w();
            lds_barrier();
        }
    }

    const int out_row = r_base + 16 * wave + l16;
    const bool row_ok = out_row < h;
#pragma unroll
    for (int s = 0; s < 2; ++s) {
        if (s < n_sub) {
#pragma unroll
            for (int e = 0; e < 8; ++e) {
                const int tokrow = 16 * s + 2 * e + hi;
                if (tokrow < cnt && row_ok) {
                    const int sl = static_cast<int>(super_meta[tm + 2 + tokrow * 2]) * k_used
                        + static_cast<int>(super_meta[tm + 3 + tokrow * 2]);
                    slot_out[static_cast<size_t>(sl) * h + out_row] =
                        acc[s][0][e] + acc[s][1][e];
                }
            }
        }
    }
#endif
}



// exp-1 W7: T1 loop-diet and Variant C fused gate/up helpers. Shared prelude
// types/functions (f32x8_t, f16x2_t, f16x16_t, lds_barrier, wmma_d_row, WmmaOps,
// ld_f32_8_to_f16_u4_scaled, tanh_safe_f32, DUBU_T1_SETPRIO_*, T1PrefetchTag)
// are defined earlier in this source.
template <int OFF>
static __device__ __forceinline__ int t1_bfe_i8(uint32_t w) {
    int r;
    asm("v_bfe_i32 %0, %1, %2, 8" : "=v"(r) : "v"(w), "n"(OFF));
    return r;
}

// gfx1151 HIPRTC rejects the packed `v_cvt_pk_f16_f32` mnemonic (not supported
// on this GPU); scalar RNE converts write the `.l`/`.h` halves of one register
// and are bit-identical to `static_cast<_Float16>(x * 1.0f)`.
static __device__ __forceinline__ uint4 ld_f32_8_to_f16_u4_unit(const float* p) {
    const float4 v0 = *reinterpret_cast<const float4*>(p);
    const float4 v1 = *reinterpret_cast<const float4*>(p + 4);
    _Float16 h[8] = {
        static_cast<_Float16>(v0.x), static_cast<_Float16>(v0.y),
        static_cast<_Float16>(v0.z), static_cast<_Float16>(v0.w),
        static_cast<_Float16>(v1.x), static_cast<_Float16>(v1.y),
        static_cast<_Float16>(v1.z), static_cast<_Float16>(v1.w),
    };
    return *reinterpret_cast<const uint4*>(h);
}

// 8 signed int8 (two u32 words) * f16 scale -> 8 f16 (4 packed half2 pairs).
// Same value as dequant_q8_8_to_u4: f16(f32(q) * f32(d_h)) == f16_mul(f16(q), d_h)
// because q is f16-exact and the exact product rounds once to f16 either way.
static __device__ __forceinline__ uint4 dequant_q8_8_to_u4_vec(uint2 q2, _Float16 d_h) {
    const int b0 = t1_bfe_i8<0>(q2.x), b1 = t1_bfe_i8<8>(q2.x);
    const int b2 = t1_bfe_i8<16>(q2.x), b3 = t1_bfe_i8<24>(q2.x);
    const int b4 = t1_bfe_i8<0>(q2.y), b5 = t1_bfe_i8<8>(q2.y);
    const int b6 = t1_bfe_i8<16>(q2.y), b7 = t1_bfe_i8<24>(q2.y);
    const f16x2_t d2 = {d_h, d_h};
    const f16x2_t p0 =
        f16x2_t{static_cast<_Float16>(static_cast<short>(b0)),
                static_cast<_Float16>(static_cast<short>(b1))} *
        d2;
    const f16x2_t p1 =
        f16x2_t{static_cast<_Float16>(static_cast<short>(b2)),
                static_cast<_Float16>(static_cast<short>(b3))} *
        d2;
    const f16x2_t p2 =
        f16x2_t{static_cast<_Float16>(static_cast<short>(b4)),
                static_cast<_Float16>(static_cast<short>(b5))} *
        d2;
    const f16x2_t p3 =
        f16x2_t{static_cast<_Float16>(static_cast<short>(b6)),
                static_cast<_Float16>(static_cast<short>(b7))} *
        d2;
    uint4 o;
    o.x = __builtin_bit_cast(uint32_t, p0);
    o.y = __builtin_bit_cast(uint32_t, p1);
    o.z = __builtin_bit_cast(uint32_t, p2);
    o.w = __builtin_bit_cast(uint32_t, p3);
    return o;
}

// Strict-math activation expressions mirroring kernels::activation:
// gelu_tanh(g): 0.5*g*(1 + tanh_safe(0.7978846*(g + 0.044715*g^3))).
// silu(g): g/(1 + exp(-g)). All f32, multiply by up last.
static __device__ __forceinline__ float t1_glu_strict(float g, float u, int act_type) {
    if (act_type == 1) {
        const float inner = 0.7978846f * (g + 0.044715f * g * g * g);
        return 0.5f * g * (1.0f + tanh_safe_f32(inner)) * u;
    }
    return (g / (1.0f + expf(-g))) * u;
}

