// =========================================================================
// Wave 2D-1: Clean-Room Wave32 Chunked WY Gated DeltaNet (C=32, dk=128, dv%32==0)
// =========================================================================

#if DUBU_HAS_WMMA
static __device__ __forceinline__ WmmaOps<_Float16>::frag_t load_frag_sw32(
    const _Float16* row_ptr, int t, int row, int hi)
{
#if DUBU_WMMA_GFX12
    const int chunk8 = (2 * t + hi) ^ (row & 3);
    const uint4 v = *reinterpret_cast<const uint4*>(row_ptr + chunk8 * 8);
    const uint32_t w[4] = {v.x, v.y, v.z, v.w};
    return __builtin_bit_cast(f16x8_t, w);
#else
    (void)hi;
    const int c0 = (2 * t) ^ (row & 3);
    const int c1 = (2 * t + 1) ^ (row & 3);
    const uint4 a = *reinterpret_cast<const uint4*>(row_ptr + c0 * 8);
    const uint4 b = *reinterpret_cast<const uint4*>(row_ptr + c1 * 8);
    const uint32_t w[8] = {a.x, a.y, a.z, a.w, b.x, b.y, b.z, b.w};
    return __builtin_bit_cast(f16x16_t, w);
#endif
}
#endif

// Stage 1: Native FP16 WMMA K@K^T & Q@K^T, 0-barrier Wave-0 __shfl triangular solve,
// and exact FP32 W = T@(beta*exp(g_cum)*K) -> f16, U = T@(beta*V) -> f32.
// Total workgroup barriers: 3 (vs 67 in CubeCL). LDS: 21,760 B.
extern "C" __global__ void __launch_bounds__(128, 2)
deltanet_wy_prep_w32(
    const float* __restrict__ q,
    const float* __restrict__ k,
    const float* __restrict__ v,
    const float* __restrict__ beta_in,
    const float* __restrict__ g_or_dt,
    const float* __restrict__ ssm_a,
    _Float16* __restrict__ wy_w_f16,
    float* __restrict__ wy_u,
    float* __restrict__ wy_gcum,
    _Float16* __restrict__ wy_m_f16,
    int batch, int n_k_heads, int n_v_heads, int d_v,
    float q_scale, int ba_off, int ba_str, int fused_gates)
{
#if DUBU_HAS_WMMA
    using Ops = WmmaOps<_Float16>;
    using frag_t = typename Ops::frag_t;

    __shared__ union {
        struct {
            _Float16 sh_k[32][136];
            _Float16 sh_q[32][136];
        } f16_stage;
        float sh_f32[32][128];
    } sh_buf __attribute__((aligned(16)));
    __shared__ float sh_t[32][32];
    __shared__ float sh_beta[32];
    __shared__ float sh_gcum[32];

    const int c = static_cast<int>(blockIdx.x);
    const int vh = static_cast<int>(blockIdx.y);
    const int kh = vh % n_k_heads;
    const int tid = static_cast<int>(threadIdx.x);
    const int wave = tid >> 5;
    const int lane = tid & 31;
    const int t_base = c * 32;
    const int len = min(32, batch - t_base);

    // Phase 1: Load K, Q into FP16 LDS + Wave-0 Hillis-Steele inclusive prefix sum of g_step.
    for (int r = 0; r < len; ++r) {
        const size_t qk_idx = (static_cast<size_t>(t_base + r) * n_k_heads + kh) * 128u + tid;
        sh_buf.f16_stage.sh_k[r][tid] = static_cast<_Float16>(k[qk_idx]);
        sh_buf.f16_stage.sh_q[r][tid] = static_cast<_Float16>(q[qk_idx]);
    }
    for (int r = len; r < 32; ++r) {
        sh_buf.f16_stage.sh_k[r][tid] = static_cast<_Float16>(0.0f);
        sh_buf.f16_stage.sh_q[r][tid] = static_cast<_Float16>(0.0f);
    }

    if (tid < 32) {
        float beta = 0.0f;
        float g_step = 0.0f;
        if (tid < len) {
            const int t = t_base + tid;
            if (fused_gates) {
                const size_t row = static_cast<size_t>(t) * static_cast<size_t>(ba_str) + static_cast<size_t>(ba_off);
                const float b_raw = beta_in[row + vh];
                beta = 1.0f / (1.0f + expf(-b_raw));
                const float a_in = beta_in[row + n_v_heads + vh] + g_or_dt[vh];
                const float sp = fmaxf(a_in, 0.0f) + logf(1.0f + expf(-fabsf(a_in)));
                g_step = sp * ssm_a[vh];
            } else {
                const size_t gi = static_cast<size_t>(t) * static_cast<size_t>(n_v_heads) + vh;
                beta = beta_in[gi];
                g_step = g_or_dt[gi];
            }
        }
        float g_cum = g_step;
        #pragma unroll
        for (int off = 1; off < 32; off <<= 1) {
            const float prev = __shfl_up(g_cum, off, 32);
            if (lane >= off) g_cum += prev;
        }
        sh_beta[tid] = beta;
        sh_gcum[tid] = g_cum;
        if (tid < len) {
            wy_gcum[static_cast<size_t>(t_base + tid) * n_v_heads + vh] = g_cum;
        }
    }
    lds_barrier();

    // Phase 2: Native FP16 WMMA K@K^T and Q@K^T directly from registers (no sh_tmp).
    const int qm = wave >> 1;
    const int qn = wave & 1;
    const int l16 = lane & 15;
    const int hi = lane >> 4;
    const int k_sub = wmma_k_offset(hi);

    f32x8_t c_kk = f32x8_t{0, 0, 0, 0, 0, 0, 0, 0};
    f32x8_t c_qk = f32x8_t{0, 0, 0, 0, 0, 0, 0, 0};
    #pragma unroll
    for (int k_off = 0; k_off < 128; k_off += 16) {
        const frag_t a_k = Ops::load_frag(&sh_buf.f16_stage.sh_k[qm * 16 + l16][k_off + k_sub]);
        const frag_t b_k = Ops::load_frag(&sh_buf.f16_stage.sh_k[qn * 16 + l16][k_off + k_sub]);
        c_kk = Ops::mma(a_k, b_k, c_kk);
        const frag_t a_q = Ops::load_frag(&sh_buf.f16_stage.sh_q[qm * 16 + l16][k_off + k_sub]);
        c_qk = Ops::mma(a_q, b_k, c_qk);
    }

    const int j = qn * 16 + l16;
    const float g_j = sh_gcum[j];
    const size_t m_base = (static_cast<size_t>(c) * n_v_heads + vh) * 1024u;
    #pragma unroll
    for (int i = 0; i < 8; ++i) {
        const int r = qm * 16 + wmma_d_row(i, hi);
        float a_val = (r == j && r < len) ? 1.0f : 0.0f;
        float m_val = 0.0f;
        if (r < len && j <= r) {
            const float decay = expf(sh_gcum[r] - g_j);
            if (j < r) {
                a_val = sh_beta[r] * decay * c_kk[i];
            }
            m_val = c_qk[i] * q_scale * decay;
        }
        sh_t[r][j] = a_val;
        wy_m_f16[m_base + static_cast<size_t>(r) * 32u + j] = static_cast<_Float16>(m_val);
    }
    lds_barrier();

    // Phase 3: 0-barrier Wave-0 __shfl lower-triangular solve T = (I + A)^-1.
    if (tid < 32) {
        for (int r = 1; r < len; ++r) {
            const float a_rj = sh_t[r][lane];
            float sum = -a_rj;
            for (int m = 0; m < r; ++m) {
                const float a_rm = __shfl(a_rj, m, 32);
                if (lane < m) {
                    sum = fmaf(-a_rm, sh_t[m][lane], sum);
                }
            }
            if (lane < r) {
                sh_t[r][lane] = sum;
            }
        }
    }
    lds_barrier();

    // Phase 4: Exact FP32 W = T @ (beta * exp(g_cum) * K) -> f16, U = T @ (beta * V) -> f32.
    // Each thread owns column `tid` exclusively (0 barriers needed).
    for (int r = 0; r < len; ++r) {
        const size_t k_idx = (static_cast<size_t>(t_base + r) * n_k_heads + kh) * 128u + tid;
        sh_buf.sh_f32[r][tid] = k[k_idx] * sh_beta[r] * expf(sh_gcum[r]);
    }
    for (int r = 0; r < len; ++r) {
        float acc = sh_buf.sh_f32[r][tid];
        for (int m = 0; m < r; ++m) {
            acc = fmaf(sh_t[r][m], sh_buf.sh_f32[m][tid], acc);
        }
        wy_w_f16[(static_cast<size_t>(t_base + r) * n_v_heads + vh) * 128u + tid] = static_cast<_Float16>(acc);
    }

    for (int col_base = 0; col_base < d_v; col_base += 128) {
        const int vc = col_base + tid;
        if (vc < d_v) {
            for (int r = 0; r < len; ++r) {
                const size_t v_idx = (static_cast<size_t>(t_base + r) * n_v_heads + vh) * d_v + vc;
                sh_buf.sh_f32[r][tid] = sh_beta[r] * v[v_idx];
            }
            for (int r = 0; r < len; ++r) {
                float acc = sh_buf.sh_f32[r][tid];
                for (int m = 0; m < r; ++m) {
                    acc = fmaf(sh_t[r][m], sh_buf.sh_f32[m][tid], acc);
                }
                wy_u[(static_cast<size_t>(t_base + r) * n_v_heads + vh) * d_v + vc] = acc;
            }
        }
    }
#endif
}

// Stage 2: Native FP16 WMMA chunk recurrence with register-cached g_cum and XOR-swizzled LDS.
// Exact LDS: 32,768 B (2 WGs/CU on gfx1151). 6 barriers/chunk, 0 sh_tmp round-trips.
extern "C" __global__ void __launch_bounds__(128, 2)
deltanet_wy_recurrence_w32(
    const float* __restrict__ q,
    const float* __restrict__ k,
    const _Float16* __restrict__ wy_w_f16,
    const float* __restrict__ wy_u,
    const float* __restrict__ wy_gcum,
    const _Float16* __restrict__ wy_m_f16,
    float* __restrict__ ssm_state,
    float* __restrict__ out,
    int batch, int n_k_heads, int n_v_heads, int d_v, float q_scale)
{
#if DUBU_HAS_WMMA
    using Ops = WmmaOps<_Float16>;
    using frag_t = typename Ops::frag_t;

    __shared__ float sh_s[128][32];
    __shared__ float sh_u[32][32];
    __shared__ union {
        _Float16 b64[32][64];
        struct {
            _Float16 m[32][32];
            _Float16 ut[32][32];
        } step2;
    } sh_b __attribute__((aligned(16)));
    __shared__ union {
        struct {
            _Float16 w[32][64];
            _Float16 q[32][64];
        } step1;
        _Float16 kt[128][32];
    } sh_wq __attribute__((aligned(16)));

    const int vh = static_cast<int>(blockIdx.x);
    const int tv = static_cast<int>(blockIdx.y);
    const int kh = vh % n_k_heads;
    const int tid = static_cast<int>(threadIdx.x);
    const int wave = tid >> 5;
    const int lane = tid & 31;
    const int qm = wave >> 1;
    const int qn = wave & 1;
    const int l16 = lane & 15;
    const int hi = lane >> 4;
    const int k_sub = wmma_k_offset(hi);
    const int v_tile_base = tv * 32;
    const int n_chunks = (batch + 31) >> 5;

    // Coalesced float4 load of initial ssm_state [nvh, dv, 128] -> sh_s [128, 32].
    const int s_k = lane << 2;
    #pragma unroll
    for (int lc_off = 0; lc_off < 8; ++lc_off) {
        const int lc = wave * 8 + lc_off;
        const float4 sv = *reinterpret_cast<const float4*>(
            ssm_state + (static_cast<size_t>(vh) * d_v + v_tile_base + lc) * 128u + s_k);
        sh_s[s_k][lc] = sv.x;
        sh_s[s_k + 1][lc] = sv.y;
        sh_s[s_k + 2][lc] = sv.z;
        sh_s[s_k + 3][lc] = sv.w;
    }
    lds_barrier();

    const int r_ld = tid >> 2;
    const int dt_ld = tid & 3;
    const int rg_u = tid >> 5;

    auto load_stage_ab = [&](int t_base, int len, int k0, float g_lane) {
        // S^T[:, k0..k0+64] -> sh_b.b64[c][dt_sw*16 + 0..15], bank-free read across c=lane.
        const int sw_c = rg_u ^ (lane & 3);
        _Float16 hs[16];
        #pragma unroll
        for (int i = 0; i < 16; ++i) {
            hs[i] = static_cast<_Float16>(sh_s[k0 + rg_u * 16 + i][lane]);
        }
        *reinterpret_cast<uint4*>(&sh_b.b64[lane][sw_c * 16]) = *reinterpret_cast<const uint4*>(&hs[0]);
        *reinterpret_cast<uint4*>(&sh_b.b64[lane][sw_c * 16 + 8]) = *reinterpret_cast<const uint4*>(&hs[8]);

        // W_c[:, k0..k0+64] -> sh_wq.step1.w[r_ld][sw_r*16 + 0..15].
        const int sw_r = dt_ld ^ (r_ld & 3);
        const uint4 z4 = make_uint4(0, 0, 0, 0);
        uint4 w0 = z4, w1 = z4;
        if (r_ld < len) {
            const _Float16* wp = wy_w_f16
                + (static_cast<size_t>(t_base + r_ld) * n_v_heads + vh) * 128u + k0 + dt_ld * 16;
            w0 = *reinterpret_cast<const uint4*>(wp);
            w1 = *reinterpret_cast<const uint4*>(wp + 8);
        }
        *reinterpret_cast<uint4*>(&sh_wq.step1.w[r_ld][sw_r * 16]) = w0;
        *reinterpret_cast<uint4*>(&sh_wq.step1.w[r_ld][sw_r * 16 + 8]) = w1;

        // Q_scaled[:, k0..k0+64] -> sh_wq.step1.q[r_ld][sw_r*16 + 0..15].
        // Note: `__shfl` is kept outside the divergent `if (r_ld < len)` guard.
        const float gr = __shfl(g_lane, r_ld, 32);
        uint4 q0 = z4, q1 = z4;
        if (r_ld < len) {
            const float sq = expf(gr) * q_scale;
            const float* qp = q
                + (static_cast<size_t>(t_base + r_ld) * n_k_heads + kh) * 128u + k0 + dt_ld * 16;
            _Float16 hq[16];
            #pragma unroll
            for (int p4 = 0; p4 < 4; ++p4) {
                const float4 fv = *reinterpret_cast<const float4*>(qp + p4 * 4);
                hq[p4 * 4]     = static_cast<_Float16>(fv.x * sq);
                hq[p4 * 4 + 1] = static_cast<_Float16>(fv.y * sq);
                hq[p4 * 4 + 2] = static_cast<_Float16>(fv.z * sq);
                hq[p4 * 4 + 3] = static_cast<_Float16>(fv.w * sq);
            }
            q0 = *reinterpret_cast<const uint4*>(&hq[0]);
            q1 = *reinterpret_cast<const uint4*>(&hq[8]);
        }
        *reinterpret_cast<uint4*>(&sh_wq.step1.q[r_ld][sw_r * 16]) = q0;
        *reinterpret_cast<uint4*>(&sh_wq.step1.q[r_ld][sw_r * 16 + 8]) = q1;
    };

    for (int c = 0; c < n_chunks; ++c) {
        const int t_base = c * 32;
        const int len = min(32, batch - t_base);
        const float g_lane = (lane < len)
            ? wy_gcum[static_cast<size_t>(t_base + lane) * n_v_heads + vh]
            : 0.0f;
        const float g_end = __shfl(g_lane, len - 1, 32);
        const float ge = expf(g_end);

        // Stage A (k0 = 0): Load U_c + S[0..64] + W[0..64] + Q_scaled[0..64].
        #pragma unroll
        for (int pass = 0; pass < 8; ++pass) {
            const int r = pass * 4 + rg_u;
            sh_u[r][lane] = (r < len)
                ? wy_u[(static_cast<size_t>(t_base + r) * n_v_heads + vh) * d_v + v_tile_base + lane]
                : 0.0f;
        }
        load_stage_ab(t_base, len, 0, g_lane);
        lds_barrier();

        f32x8_t c_ws = f32x8_t{0, 0, 0, 0, 0, 0, 0, 0};
        f32x8_t c_o  = f32x8_t{0, 0, 0, 0, 0, 0, 0, 0};
        const int row_a = qm * 16 + l16;
        const int row_b = qn * 16 + l16;
        #pragma unroll
        for (int dt = 0; dt < 4; ++dt) {
            const frag_t bf = Ops::load_frag(&sh_b.b64[row_b][((dt ^ (row_b & 3)) << 4) + k_sub]);
            const frag_t wf = Ops::load_frag(&sh_wq.step1.w[row_a][((dt ^ (row_a & 3)) << 4) + k_sub]);
            c_ws = Ops::mma(wf, bf, c_ws);
            const frag_t qf = Ops::load_frag(&sh_wq.step1.q[row_a][((dt ^ (row_a & 3)) << 4) + k_sub]);
            c_o = Ops::mma(qf, bf, c_o);
        }
        lds_barrier();

        // Stage B (k0 = 64): Load S[64..128] + W[64..128] + Q_scaled[64..128].
        load_stage_ab(t_base, len, 64, g_lane);
        lds_barrier();

        #pragma unroll
        for (int dt = 0; dt < 4; ++dt) {
            const frag_t bf = Ops::load_frag(&sh_b.b64[row_b][((dt ^ (row_b & 3)) << 4) + k_sub]);
            const frag_t wf = Ops::load_frag(&sh_wq.step1.w[row_a][((dt ^ (row_a & 3)) << 4) + k_sub]);
            c_ws = Ops::mma(wf, bf, c_ws);
            const frag_t qf = Ops::load_frag(&sh_wq.step1.q[row_a][((dt ^ (row_a & 3)) << 4) + k_sub]);
            c_o = Ops::mma(qf, bf, c_o);
        }

        // Update U_new = U_c - W_c @ S directly into sh_u (no sh_tmp!).
        const int u_col = qn * 16 + l16;
        #pragma unroll
        for (int i = 0; i < 8; ++i) {
            const int u_row = qm * 16 + wmma_d_row(i, hi);
            sh_u[u_row][u_col] -= c_ws[i];
        }
        lds_barrier();

        // Stage C: Load M_c -> sh_b.step2.m, U_new^T -> sh_b.step2.ut, K_scaled^T -> sh_wq.kt.
        const size_t m_base = (static_cast<size_t>(c) * n_v_heads + vh) * 1024u;
        const int sw_m = dt_ld ^ (r_ld & 3);
        *reinterpret_cast<uint4*>(&sh_b.step2.m[r_ld][sw_m * 8]) =
            *reinterpret_cast<const uint4*>(wy_m_f16 + m_base + static_cast<size_t>(r_ld) * 32u + dt_ld * 8);

        _Float16 hu[8];
        #pragma unroll
        for (int i = 0; i < 8; ++i) {
            const int ur = rg_u * 8 + i;
            hu[i] = (ur < len) ? static_cast<_Float16>(sh_u[ur][lane]) : static_cast<_Float16>(0.0f);
        }
        *reinterpret_cast<uint4*>(&sh_b.step2.ut[lane][(rg_u ^ (lane & 3)) * 8]) =
            *reinterpret_cast<const uint4*>(hu);

        float dk_arr[8];
        #pragma unroll
        for (int i = 0; i < 8; ++i) {
            const int jr = rg_u * 8 + i;
            const float gj = __shfl(g_lane, jr, 32);
            dk_arr[i] = (jr < len) ? expf(g_end - gj) : 0.0f;
        }
        #pragma unroll
        for (int kp = 0; kp < 4; ++kp) {
            const int kk = kp * 32 + lane;
            _Float16 hk[8];
            #pragma unroll
            for (int i = 0; i < 8; ++i) {
                const int jr = rg_u * 8 + i;
                float kv = 0.0f;
                if (jr < len) {
                    kv = k[(static_cast<size_t>(t_base + jr) * n_k_heads + kh) * 128u + kk] * dk_arr[i];
                }
                hk[i] = static_cast<_Float16>(kv);
            }
            *reinterpret_cast<uint4*>(&sh_wq.kt[kk][(rg_u ^ (kk & 3)) * 8]) =
                *reinterpret_cast<const uint4*>(hk);
        }
        lds_barrier();

        // O_c += M_c @ U_new and write directly from registers.
        #pragma unroll
        for (int jt = 0; jt < 2; ++jt) {
            const frag_t mf = load_frag_sw32(&sh_b.step2.m[row_a][0], jt, row_a, hi);
            const frag_t uf = load_frag_sw32(&sh_b.step2.ut[row_b][0], jt, row_b, hi);
            c_o = Ops::mma(mf, uf, c_o);
        }
        #pragma unroll
        for (int i = 0; i < 8; ++i) {
            const int orow = qm * 16 + wmma_d_row(i, hi);
            if (orow < len) {
                out[(static_cast<size_t>(t_base + orow) * n_v_heads + vh) * d_v + v_tile_base + u_col] = c_o[i];
            }
        }

        // S = ge * S + K_scaled^T @ U_new directly into sh_s (no sh_tmp!).
        #pragma unroll
        for (int k0 = 0; k0 < 128; k0 += 32) {
            f32x8_t c_upd = f32x8_t{0, 0, 0, 0, 0, 0, 0, 0};
            const int krow = k0 + row_a;
            #pragma unroll
            for (int jt = 0; jt < 2; ++jt) {
                const frag_t kf = load_frag_sw32(&sh_wq.kt[krow][0], jt, krow, hi);
                const frag_t uf = load_frag_sw32(&sh_b.step2.ut[row_b][0], jt, row_b, hi);
                c_upd = Ops::mma(kf, uf, c_upd);
            }
            #pragma unroll
            for (int i = 0; i < 8; ++i) {
                const int sk = k0 + qm * 16 + wmma_d_row(i, hi);
                sh_s[sk][u_col] = fmaf(sh_s[sk][u_col], ge, c_upd[i]);
            }
        }
        lds_barrier();
    }

    // Coalesced float4 store of final sh_s [128, 32] -> ssm_state [nvh, dv, 128].
    #pragma unroll
    for (int lc_off = 0; lc_off < 8; ++lc_off) {
        const int lc = wave * 8 + lc_off;
        float4 sv;
        sv.x = sh_s[s_k][lc];
        sv.y = sh_s[s_k + 1][lc];
        sv.z = sh_s[s_k + 2][lc];
        sv.w = sh_s[s_k + 3][lc];
        *reinterpret_cast<float4*>(
            ssm_state + (static_cast<size_t>(vh) * d_v + v_tile_base + lc) * 128u + s_k) = sv;
    }
#endif
}

