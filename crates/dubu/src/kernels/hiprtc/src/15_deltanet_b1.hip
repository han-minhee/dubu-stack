// =========================================================================
// Qwen4 DeltaNet B=1 Decode, HyperConnections & PLE Fused Wave32 Kernels
// =========================================================================

// Zero-LDS B=1 DeltaNet causal depthwise Conv1D + SiLU + Q/K/V split + head L2-norm.
// Grid: (2 * nkh + nvh, 1, 1), Block: (32, 1, 1). Requires dk <= 128, dv <= 128.
extern "C" __global__ void __launch_bounds__(32)
deltanet_conv1d_split_l2norm_b1_w32(
    const float* __restrict__ x,
    float* __restrict__ conv_state,
    const float* __restrict__ conv_weight,
    float* __restrict__ q_out,
    float* __restrict__ k_out,
    float* __restrict__ v_out,
    int conv_ch,
    int nkh,
    int nvh,
    int dk,
    int dv,
    int ksize,
    float eps)
{
    const int h_idx = static_cast<int>(blockIdx.x);
    const int lane = static_cast<int>(threadIdx.x);

    const bool is_q = h_idx < nkh;
    const bool is_k = !is_q && (h_idx < 2 * nkh);
    const int head_dim = (is_q || is_k) ? dk : dv;
    const int head_local = is_q ? h_idx : (is_k ? (h_idx - nkh) : (h_idx - 2 * nkh));
    const int ch_base = is_q
        ? (head_local * dk)
        : (is_k ? (nkh * dk + head_local * dk) : (2 * nkh * dk + head_local * dv));

    const int c0_l = lane;
    const int c1_l = lane + 32;
    const int c2_l = lane + 64;
    const int c3_l = lane + 96;
    const bool act0 = c0_l < head_dim;
    const bool act1 = c1_l < head_dim;
    const bool act2 = c2_l < head_dim;
    const bool act3 = c3_l < head_dim;

    auto conv_step = [&](int c_global) -> float {
        const size_t ch_u = static_cast<size_t>(conv_ch);
        const size_t cg = static_cast<size_t>(c_global);
        const float xn = x[cg];
        float acc = 0.0f;
        if (ksize == 4) {
            const float h0 = conv_state[cg];
            const float h1 = conv_state[ch_u + cg];
            const float h2 = conv_state[2u * ch_u + cg];
            const float* w = conv_weight + cg * 4u;
            acc = fmaf(h0, w[0], fmaf(h1, w[1], fmaf(h2, w[2], xn * w[3])));
            conv_state[cg] = h1;
            conv_state[ch_u + cg] = h2;
            conv_state[2u * ch_u + cg] = xn;
        } else {
            const int hist = ksize - 1;
            const float* w = conv_weight + cg * static_cast<size_t>(ksize);
            for (int k = 0; k < hist; ++k) {
                const float hk = conv_state[static_cast<size_t>(k) * ch_u + cg];
                acc = fmaf(hk, w[k], acc);
                if (k > 0) {
                    conv_state[static_cast<size_t>(k - 1) * ch_u + cg] = hk;
                }
            }
            acc = fmaf(xn, w[hist], acc);
            if (hist > 0) {
                conv_state[static_cast<size_t>(hist - 1) * ch_u + cg] = xn;
            }
        }
        return acc / (1.0f + expf(-acc));
    };

    const float acc0 = act0 ? conv_step(ch_base + c0_l) : 0.0f;
    const float acc1 = act1 ? conv_step(ch_base + c1_l) : 0.0f;
    const float acc2 = act2 ? conv_step(ch_base + c2_l) : 0.0f;
    const float acc3 = act3 ? conv_step(ch_base + c3_l) : 0.0f;

    if (is_q || is_k) {
        const float ss = wave32_sum(
            fmaf(acc0, acc0, fmaf(acc1, acc1, fmaf(acc2, acc2, acc3 * acc3))));
        const float inv = 1.0f / sqrtf(ss + eps);
        float* dst = (is_q ? q_out : k_out) + static_cast<size_t>(head_local * dk);
        if (act0) dst[c0_l] = acc0 * inv;
        if (act1) dst[c1_l] = acc1 * inv;
        if (act2) dst[c2_l] = acc2 * inv;
        if (act3) dst[c3_l] = acc3 * inv;
    } else {
        float* dst = v_out + static_cast<size_t>(head_local * dv);
        if (act0) dst[c0_l] = acc0;
        if (act1) dst[c1_l] = acc1;
        if (act2) dst[c2_l] = acc2;
        if (act3) dst[c3_l] = acc3;
    }
}

// Software-pipelined Wave32 float4 B=1 Gated DeltaNet recurrent step (d_k == 128, d_v % 32 == 0, d_v <= 256)
// + fused beta/g gates + per-head RMSNorm * sigmoid(z) + optional FWHT-32 + Q8_1 (with optional block sums).
// Grid: (nvh, 1, 1), Block: (512, 1, 1) for dv >= 128 (16 waves/CU) or (256, 1, 1) for dv < 128.
// flags: bit0=apply_fwht, bit1=write_sums, bit2=write_f32, bit3=write_q8_1.
extern "C" __global__ void __launch_bounds__(512)
deltanet_step_128_norm_q8_1_b1_w32(
    const float4* __restrict__ q4,
    const float4* __restrict__ k4,
    const float* __restrict__ v,
    const float* __restrict__ beta_in,
    const float* __restrict__ dt_bias,
    const float* __restrict__ ssm_a,
    float4* __restrict__ ssm_state4,
    const float* __restrict__ norm_w,
    const float* __restrict__ z,
    float* __restrict__ dn_out,
    uint32_t* __restrict__ x_q8_qs,
    float* __restrict__ x_q8_scales,
    int32_t* __restrict__ x_q8_sums,
    int nkh,
    int nvh,
    int dv,
    float q_scale,
    int ba_off,
    int z_off,
    float eps,
    int flags)
{
    const int vh = static_cast<int>(blockIdx.x);
    const int tid = static_cast<int>(threadIdx.x);
    const int lane = tid & 31;
    const int wave = tid >> 5;
    const int n_waves = static_cast<int>(blockDim.x) >> 5;
    const int kh = vh % nkh;

    const float b_raw = beta_in[ba_off + vh];
    const float b_val = 1.0f / (1.0f + expf(-b_raw));
    const float a_in = beta_in[ba_off + nvh + vh] + dt_bias[vh];
    const float sp = fmaxf(a_in, 0.0f) + logf(1.0f + expf(-fabsf(a_in)));
    const float g_val = expf(sp * ssm_a[vh]);

    const size_t qk_idx = static_cast<size_t>(kh) * 32u + static_cast<size_t>(lane);
    const float4 k0 = k4[qk_idx];
    const float4 q0 = q4[qk_idx];
    const size_t v_row = static_cast<size_t>(vh) * static_cast<size_t>(dv);
    const size_t state_head = v_row * 32u;

    __shared__ float sh_o[256];
    __shared__ float sh_red[16];

    const int cols_per_wave = dv / n_waves;
    const int n_passes = cols_per_wave >> 1;
    const int w_base = wave * cols_per_wave;
    const bool write_f32 = (flags & 4) != 0;

    if (n_passes > 0) {
        size_t p0 = state_head + static_cast<size_t>(w_base) * 32u + static_cast<size_t>(lane);
        size_t p1 = p0 + 32u;
        float4 s_a = ssm_state4[p0];
        float4 s_b = ssm_state4[p1];

        for (int pass = 0; pass < n_passes; ++pass) {
            const int j0 = w_base + (pass << 1);
            const int j1 = j0 + 1;
            const size_t next_p0 = p0 + 64u;
            const size_t next_p1 = p1 + 64u;
            float4 ns_a = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
            float4 ns_b = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
            if (pass + 1 < n_passes) {
                ns_a = ssm_state4[next_p0];
                ns_b = ssm_state4[next_p1];
            }

            s_a.x *= g_val; s_a.y *= g_val; s_a.z *= g_val; s_a.w *= g_val;
            s_b.x *= g_val; s_b.y *= g_val; s_b.z *= g_val; s_b.w *= g_val;

            const float pred_a = wave32_sum(
                fmaf(s_a.x, k0.x, fmaf(s_a.y, k0.y, fmaf(s_a.z, k0.z, s_a.w * k0.w))));
            const float pred_b = wave32_sum(
                fmaf(s_b.x, k0.x, fmaf(s_b.y, k0.y, fmaf(s_b.z, k0.z, s_b.w * k0.w))));

            const float da = b_val * (v[v_row + static_cast<size_t>(j0)] - pred_a);
            const float db = b_val * (v[v_row + static_cast<size_t>(j1)] - pred_b);

            s_a.x = fmaf(k0.x, da, s_a.x);
            s_a.y = fmaf(k0.y, da, s_a.y);
            s_a.z = fmaf(k0.z, da, s_a.z);
            s_a.w = fmaf(k0.w, da, s_a.w);
            s_b.x = fmaf(k0.x, db, s_b.x);
            s_b.y = fmaf(k0.y, db, s_b.y);
            s_b.z = fmaf(k0.z, db, s_b.z);
            s_b.w = fmaf(k0.w, db, s_b.w);

            ssm_state4[p0] = s_a;
            ssm_state4[p1] = s_b;

            const float y_a = wave32_sum(
                fmaf(s_a.x, q0.x, fmaf(s_a.y, q0.y, fmaf(s_a.z, q0.z, s_a.w * q0.w)))) * q_scale;
            const float y_b = wave32_sum(
                fmaf(s_b.x, q0.x, fmaf(s_b.y, q0.y, fmaf(s_b.z, q0.z, s_b.w * q0.w)))) * q_scale;

            if (lane == 0) {
                sh_o[j0] = y_a;
                sh_o[j1] = y_b;
                if (write_f32) {
                    dn_out[v_row + static_cast<size_t>(j0)] = y_a;
                    dn_out[v_row + static_cast<size_t>(j1)] = y_b;
                }
            }

            p0 = next_p0;
            p1 = next_p1;
            s_a = ns_a;
            s_b = ns_b;
        }
    }

    if ((flags & 8) == 0) {
        return;
    }
    lds_barrier();

    const float v_elem = (tid < dv) ? sh_o[tid] : 0.0f;
    const float p_ss = wave32_sum(v_elem * v_elem);
    if (lane == 0) {
        sh_red[wave] = p_ss;
    }
    lds_barrier();

    float total_ss = sh_red[0] + sh_red[1] + sh_red[2] + sh_red[3]
                   + sh_red[4] + sh_red[5] + sh_red[6] + sh_red[7];
    if (n_waves > 8) {
        total_ss += sh_red[8] + sh_red[9] + sh_red[10] + sh_red[11]
                  + sh_red[12] + sh_red[13] + sh_red[14] + sh_red[15];
    }
    const float inv_rms = 1.0f / sqrtf(total_ss / static_cast<float>(dv) + eps);

    const int blocks_per_head = dv >> 5;
    if (wave < blocks_per_head) {
        const int c_off = (wave << 5) + lane;
        const float zv = z[static_cast<size_t>(z_off) + v_row + static_cast<size_t>(c_off)];
        const float sig_z = 1.0f / (1.0f + expf(-zv));
        float val = sh_o[c_off] * inv_rms * norm_w[c_off] * sig_z;
        if ((flags & 1) != 0) {
            val = wave32_fwht32_reg(val, lane);
        }
        wave32_quant_q8_1_reg(
            val,
            lane,
            static_cast<size_t>(vh * blocks_per_head + wave),
            x_q8_qs,
            x_q8_scales,
            x_q8_sums,
            (flags >> 1) & 1);
    }
}

// Fused B=1 Qwen4 HC inject (optional) + per-stream grouped RMSNorm + optional FWHT-32 + Q8_1.
// Grid: (hc, 1, 1), Block: (512, 1, 1) float4 register-FWHT fast path for h<=2048 & h%32==0, else (256, 1, 1).
// flags: bit0=do_inject, bit1=write_f32, bit2=write_q8_1, bit3=apply_fwht, bit4=write_sums.
extern "C" __global__ void __launch_bounds__(512)
qwen4_hc_inject_grouped_rms_norm_b1_w32(
    float* __restrict__ streams,
    const float* __restrict__ block_out,
    const float* __restrict__ inject_logits,
    const float* __restrict__ weight,
    float* __restrict__ xn_out,
    uint32_t* __restrict__ x_q8_qs,
    float* __restrict__ x_q8_scales,
    int32_t* __restrict__ x_q8_sums,
    int h,
    float eps,
    int flags)
{
    const int s = static_cast<int>(blockIdx.x);
    const int tid = static_cast<int>(threadIdx.x);
    const int lane = tid & 31;
    const int wave = tid >> 5;
    const size_t row_off = static_cast<size_t>(s) * static_cast<size_t>(h);
    const bool do_inject = (flags & 1) != 0;
    const bool write_f32 = (flags & 2) != 0;
    const bool write_q8 = (flags & 4) != 0;
    const bool apply_fwht = (flags & 8) != 0;
    const int write_sums = (flags >> 4) & 1;

    const float inj_w = do_inject ? (2.0f / (1.0f + expf(-inject_logits[s]))) : 0.0f;
    __shared__ float sh_w[16];

    if (static_cast<int>(blockDim.x) == 512) {
        const int h4 = h >> 2;
        const size_t row_off4 = row_off >> 2;
        float4* streams4 = reinterpret_cast<float4*>(streams);
        const float4* bo4 = reinterpret_cast<const float4*>(block_out);
        const float4* w4 = reinterpret_cast<const float4*>(weight);
        float4* xn4 = reinterpret_cast<float4*>(xn_out);

        float4 sv = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
        if (tid < h4) {
            sv = streams4[row_off4 + static_cast<size_t>(tid)];
            if (do_inject) {
                const float4 bv = bo4[tid];
                sv.x = fmaf(bv.x, inj_w, sv.x);
                sv.y = fmaf(bv.y, inj_w, sv.y);
                sv.z = fmaf(bv.z, inj_w, sv.z);
                sv.w = fmaf(bv.w, inj_w, sv.w);
                streams4[row_off4 + static_cast<size_t>(tid)] = sv;
            }
        }
        const float lss = wave32_sum(fmaf(sv.x, sv.x, fmaf(sv.y, sv.y, fmaf(sv.z, sv.z, sv.w * sv.w))));
        if (lane == 0) sh_w[wave] = lss;
        lds_barrier();
        const float tot_ss =
            ((sh_w[0] + sh_w[1]) + (sh_w[2] + sh_w[3]))
            + ((sh_w[4] + sh_w[5]) + (sh_w[6] + sh_w[7]))
            + ((sh_w[8] + sh_w[9]) + (sh_w[10] + sh_w[11]))
            + ((sh_w[12] + sh_w[13]) + (sh_w[14] + sh_w[15]));
        const float inv_rms = 1.0f / sqrtf(tot_ss / static_cast<float>(h) + eps);

        float b0 = 0.0f, b1 = 0.0f, b2 = 0.0f, b3 = 0.0f;
        if (tid < h4) {
            const float4 wv = w4[row_off4 + static_cast<size_t>(tid)];
            b0 = sv.x * inv_rms * wv.x;
            b1 = sv.y * inv_rms * wv.y;
            b2 = sv.z * inv_rms * wv.z;
            b3 = sv.w * inv_rms * wv.w;
            if (write_f32) {
                xn4[row_off4 + static_cast<size_t>(tid)] = make_float4(b0, b1, b2, b3);
            }
        }
        if (write_q8) {
            if (apply_fwht) {
                const float a0 = b0 + b1;
                const float a1 = b0 - b1;
                const float a2 = b2 + b3;
                const float a3 = b2 - b3;
                b0 = a0 + a2;
                b1 = a1 + a3;
                b2 = a0 - a2;
                b3 = a1 - a3;
                float p;
                p = __shfl_xor(b0, 1, 32); b0 = (lane & 1) ? (p - b0) : (b0 + p);
                p = __shfl_xor(b1, 1, 32); b1 = (lane & 1) ? (p - b1) : (b1 + p);
                p = __shfl_xor(b2, 1, 32); b2 = (lane & 1) ? (p - b2) : (b2 + p);
                p = __shfl_xor(b3, 1, 32); b3 = (lane & 1) ? (p - b3) : (b3 + p);
                p = __shfl_xor(b0, 2, 32); b0 = (lane & 2) ? (p - b0) : (b0 + p);
                p = __shfl_xor(b1, 2, 32); b1 = (lane & 2) ? (p - b1) : (b1 + p);
                p = __shfl_xor(b2, 2, 32); b2 = (lane & 2) ? (p - b2) : (b2 + p);
                p = __shfl_xor(b3, 2, 32); b3 = (lane & 2) ? (p - b3) : (b3 + p);
                p = __shfl_xor(b0, 4, 32); b0 = (lane & 4) ? (p - b0) : (b0 + p);
                p = __shfl_xor(b1, 4, 32); b1 = (lane & 4) ? (p - b1) : (b1 + p);
                p = __shfl_xor(b2, 4, 32); b2 = (lane & 4) ? (p - b2) : (b2 + p);
                p = __shfl_xor(b3, 4, 32); b3 = (lane & 4) ? (p - b3) : (b3 + p);
                const float inv_sq32 = 0.1767766952966369f;
                b0 *= inv_sq32; b1 *= inv_sq32; b2 *= inv_sq32; b3 *= inv_sq32;
            }
            float amax = fmaxf(fmaxf(fabsf(b0), fabsf(b1)), fmaxf(fabsf(b2), fabsf(b3)));
            amax = fmaxf(amax, __shfl_xor(amax, 4, 32));
            amax = fmaxf(amax, __shfl_xor(amax, 2, 32));
            amax = fmaxf(amax, __shfl_xor(amax, 1, 32));
            const float d_q = amax * (1.0f / 127.0f);
            const float inv_d = (amax > 0.0f) ? (127.0f / amax) : 0.0f;
            int32_t q0 = __float2int_rn(b0 * inv_d); q0 = (q0 < -127) ? -127 : ((q0 > 127) ? 127 : q0);
            int32_t q1 = __float2int_rn(b1 * inv_d); q1 = (q1 < -127) ? -127 : ((q1 > 127) ? 127 : q1);
            int32_t q2 = __float2int_rn(b2 * inv_d); q2 = (q2 < -127) ? -127 : ((q2 > 127) ? 127 : q2);
            int32_t q3 = __float2int_rn(b3 * inv_d); q3 = (q3 < -127) ? -127 : ((q3 > 127) ? 127 : q3);
            int32_t bsum = q0 + q1 + q2 + q3;
            if (write_sums) {
                bsum += __shfl_xor(bsum, 4, 32);
                bsum += __shfl_xor(bsum, 2, 32);
                bsum += __shfl_xor(bsum, 1, 32);
            }
            if (tid < h4) {
                const uint32_t packed =
                    static_cast<uint32_t>(static_cast<uint8_t>(q0))
                    | (static_cast<uint32_t>(static_cast<uint8_t>(q1)) << 8)
                    | (static_cast<uint32_t>(static_cast<uint8_t>(q2)) << 16)
                    | (static_cast<uint32_t>(static_cast<uint8_t>(q3)) << 24);
                const size_t blk = static_cast<size_t>(s) * static_cast<size_t>(h >> 5) + static_cast<size_t>(tid >> 3);
                const int sub8 = lane & 7;
                x_q8_qs[blk * 8u + static_cast<size_t>(sub8)] = packed;
                if (sub8 == 0) {
                    x_q8_scales[blk] = d_q;
                    if (write_sums) {
                        x_q8_sums[blk] = bsum;
                    }
                }
            }
        }
        return;
    }

    float local_ss = 0.0f;
    if (h <= 2048) {
        float c0 = 0.0f, c1 = 0.0f, c2 = 0.0f, c3 = 0.0f;
        float c4 = 0.0f, c5 = 0.0f, c6 = 0.0f, c7 = 0.0f;
        auto load_inj = [&](int c) -> float {
            if (c >= h) return 0.0f;
            float u = streams[row_off + static_cast<size_t>(c)];
            if (do_inject) {
                u = fmaf(block_out[c], inj_w, u);
                streams[row_off + static_cast<size_t>(c)] = u;
            }
            local_ss = fmaf(u, u, local_ss);
            return u;
        };
        c0 = load_inj(tid);
        c1 = load_inj(tid + 256);
        c2 = load_inj(tid + 512);
        c3 = load_inj(tid + 768);
        c4 = load_inj(tid + 1024);
        c5 = load_inj(tid + 1280);
        c6 = load_inj(tid + 1536);
        c7 = load_inj(tid + 1792);

        local_ss = wave32_sum(local_ss);
        if (lane == 0) sh_w[wave] = local_ss;
        lds_barrier();
        const float tot_ss = sh_w[0] + sh_w[1] + sh_w[2] + sh_w[3]
                           + sh_w[4] + sh_w[5] + sh_w[6] + sh_w[7];
        const float inv_rms = 1.0f / sqrtf(tot_ss / static_cast<float>(h) + eps);

        const int blocks_per_row = h >> 5;
        auto emit_elem = [&](int it, float cv) {
            const int c = it * 256 + tid;
            if (c >= h) return;
            float v = cv * inv_rms * weight[row_off + static_cast<size_t>(c)];
            if (write_f32) {
                xn_out[row_off + static_cast<size_t>(c)] = v;
            }
            if (write_q8) {
                if (apply_fwht) {
                    v = wave32_fwht32_reg(v, lane);
                }
                const int b = it * 8 + wave;
                wave32_quant_q8_1_reg(
                    v,
                    lane,
                    static_cast<size_t>(s * blocks_per_row + b),
                    x_q8_qs,
                    x_q8_scales,
                    x_q8_sums,
                    write_sums);
            }
        };
        emit_elem(0, c0);
        emit_elem(1, c1);
        emit_elem(2, c2);
        emit_elem(3, c3);
        emit_elem(4, c4);
        emit_elem(5, c5);
        emit_elem(6, c6);
        emit_elem(7, c7);
        return;
    }

    for (int c = tid; c < h; c += 256) {
        float u = streams[row_off + static_cast<size_t>(c)];
        if (do_inject) {
            u = fmaf(block_out[c], inj_w, u);
            streams[row_off + static_cast<size_t>(c)] = u;
        }
        local_ss = fmaf(u, u, local_ss);
    }
    local_ss = wave32_sum(local_ss);
    if (lane == 0) sh_w[wave] = local_ss;
    lds_barrier();
    const float tot_ss = sh_w[0] + sh_w[1] + sh_w[2] + sh_w[3]
                       + sh_w[4] + sh_w[5] + sh_w[6] + sh_w[7];
    const float inv_rms = 1.0f / sqrtf(tot_ss / static_cast<float>(h) + eps);

    const int blocks_per_row = h >> 5;
    for (int it = 0; it * 256 < h; ++it) {
        const int c = it * 256 + tid;
        if (c < h) {
            float v = streams[row_off + static_cast<size_t>(c)]
                    * inv_rms * weight[row_off + static_cast<size_t>(c)];
            if (write_f32) {
                xn_out[row_off + static_cast<size_t>(c)] = v;
            }
            if (write_q8) {
                if (apply_fwht) {
                    v = wave32_fwht32_reg(v, lane);
                }
                const int b = it * 8 + wave;
                wave32_quant_q8_1_reg(
                    v,
                    lane,
                    static_cast<size_t>(s * blocks_per_row + b),
                    x_q8_qs,
                    x_q8_scales,
                    x_q8_sums,
                    write_sums);
            }
        }
    }
}

// Fused B=1 Qwen4 PLE two-buffer residual accumulate + grouped RMSNorm + optional FWHT-32 + Q8_1.
// Grid: (hc, 1, 1), Block: (256, 1, 1).
// flags: bit1=write_f32, bit2=write_q8_1, bit3=apply_fwht, bit4=write_sums.
extern "C" __global__ void __launch_bounds__(256)
qwen4_hc_add2_grouped_rms_norm_b1_w32(
    float* __restrict__ streams,
    const float* __restrict__ add_a,
    const float* __restrict__ add_b,
    const float* __restrict__ weight,
    float* __restrict__ xn_out,
    uint32_t* __restrict__ x_q8_qs,
    float* __restrict__ x_q8_scales,
    int32_t* __restrict__ x_q8_sums,
    int h,
    float eps,
    int flags)
{
    const int s = static_cast<int>(blockIdx.x);
    const int tid = static_cast<int>(threadIdx.x);
    const int lane = tid & 31;
    const int wave = tid >> 5;
    const size_t row_off = static_cast<size_t>(s) * static_cast<size_t>(h);
    const bool write_f32 = (flags & 2) != 0;
    const bool write_q8 = (flags & 4) != 0;
    const bool apply_fwht = (flags & 8) != 0;
    const int write_sums = (flags >> 4) & 1;
    __shared__ float sh_w[8];

    float local_ss = 0.0f;
    if (h <= 2048) {
        float c0 = 0.0f, c1 = 0.0f, c2 = 0.0f, c3 = 0.0f;
        float c4 = 0.0f, c5 = 0.0f, c6 = 0.0f, c7 = 0.0f;
        auto load_add = [&](int c) -> float {
            if (c >= h) return 0.0f;
            const size_t idx = row_off + static_cast<size_t>(c);
            const float u = streams[idx] + add_a[idx] + add_b[idx];
            streams[idx] = u;
            local_ss = fmaf(u, u, local_ss);
            return u;
        };
        c0 = load_add(tid);
        c1 = load_add(tid + 256);
        c2 = load_add(tid + 512);
        c3 = load_add(tid + 768);
        c4 = load_add(tid + 1024);
        c5 = load_add(tid + 1280);
        c6 = load_add(tid + 1536);
        c7 = load_add(tid + 1792);

        local_ss = wave32_sum(local_ss);
        if (lane == 0) sh_w[wave] = local_ss;
        lds_barrier();
        const float tot_ss = sh_w[0] + sh_w[1] + sh_w[2] + sh_w[3]
                           + sh_w[4] + sh_w[5] + sh_w[6] + sh_w[7];
        const float inv_rms = 1.0f / sqrtf(tot_ss / static_cast<float>(h) + eps);

        const int blocks_per_row = h >> 5;
        auto emit_elem = [&](int it, float cv) {
            const int c = it * 256 + tid;
            if (c >= h) return;
            float v = cv * inv_rms * weight[row_off + static_cast<size_t>(c)];
            if (write_f32) {
                xn_out[row_off + static_cast<size_t>(c)] = v;
            }
            if (write_q8) {
                if (apply_fwht) {
                    v = wave32_fwht32_reg(v, lane);
                }
                const int b = it * 8 + wave;
                wave32_quant_q8_1_reg(
                    v,
                    lane,
                    static_cast<size_t>(s * blocks_per_row + b),
                    x_q8_qs,
                    x_q8_scales,
                    x_q8_sums,
                    write_sums);
            }
        };
        emit_elem(0, c0);
        emit_elem(1, c1);
        emit_elem(2, c2);
        emit_elem(3, c3);
        emit_elem(4, c4);
        emit_elem(5, c5);
        emit_elem(6, c6);
        emit_elem(7, c7);
        return;
    }

    for (int c = tid; c < h; c += 256) {
        const size_t idx = row_off + static_cast<size_t>(c);
        const float u = streams[idx] + add_a[idx] + add_b[idx];
        streams[idx] = u;
        local_ss = fmaf(u, u, local_ss);
    }
    local_ss = wave32_sum(local_ss);
    if (lane == 0) sh_w[wave] = local_ss;
    lds_barrier();
    const float tot_ss = sh_w[0] + sh_w[1] + sh_w[2] + sh_w[3]
                       + sh_w[4] + sh_w[5] + sh_w[6] + sh_w[7];
    const float inv_rms = 1.0f / sqrtf(tot_ss / static_cast<float>(h) + eps);

    const int blocks_per_row = h >> 5;
    for (int it = 0; it * 256 < h; ++it) {
        const int c = it * 256 + tid;
        if (c < h) {
            float v = streams[row_off + static_cast<size_t>(c)]
                    * inv_rms * weight[row_off + static_cast<size_t>(c)];
            if (write_f32) {
                xn_out[row_off + static_cast<size_t>(c)] = v;
            }
            if (write_q8) {
                if (apply_fwht) {
                    v = wave32_fwht32_reg(v, lane);
                }
                const int b = it * 8 + wave;
                wave32_quant_q8_1_reg(
                    v,
                    lane,
                    static_cast<size_t>(s * blocks_per_row + b),
                    x_q8_qs,
                    x_q8_scales,
                    x_q8_sums,
                    write_sums);
            }
        }
    }
}

// Zero-LDS, zero-barrier B=1 HC scale (1/hc) + split + SiLU + optional FWHT-32 + Q8_1.
// Grid: (1, 1, 1), Block: (256, 1, 1).
// flags: bit0=write_f32, bit1=write_q8_1, bit2=apply_fwht, bit3=write_sums.
extern "C" __global__ void __launch_bounds__(256)
qwen4_hc_silu_scale_q8_1_b1_w32(
    const float* __restrict__ lo_inject,
    float* __restrict__ lo_out,
    float* __restrict__ inj_out,
    uint32_t* __restrict__ lo_q8_qs,
    float* __restrict__ lo_q8_scales,
    int32_t* __restrict__ lo_q8_sums,
    int hc_lr,
    int inj_dim,
    float inv_hc,
    int flags)
{
    const int tid = static_cast<int>(threadIdx.x);
    const int lane = tid & 31;
    const int wave = tid >> 5;
    const bool write_f32 = (flags & 1) != 0;
    const bool write_q8 = (flags & 2) != 0;
    const bool apply_fwht = (flags & 4) != 0;
    const int write_sums = (flags >> 3) & 1;

    if (tid < inj_dim) {
        inj_out[tid] = lo_inject[hc_lr + tid] * inv_hc;
    }

    for (int it = 0; it * 256 < hc_lr; ++it) {
        const int c = it * 256 + tid;
        if (c < hc_lr) {
            const float raw = lo_inject[c] * inv_hc;
            float s = raw / (1.0f + expf(-raw));
            if (write_f32) {
                lo_out[c] = s;
            }
            if (write_q8) {
                if (apply_fwht) {
                    s = wave32_fwht32_reg(s, lane);
                }
                const int b = it * 8 + wave;
                wave32_quant_q8_1_reg(
                    s,
                    lane,
                    static_cast<size_t>(b),
                    lo_q8_qs,
                    lo_q8_scales,
                    lo_q8_sums,
                    write_sums);
            }
        }
    }
}

// Fused B=1 Qwen4 PLE key/query RMSNorm + signed-sqrt dot gate * value + conv RMSNorm.
// Grid: (hc, 1, 1), Block: (256, 1, 1).
extern "C" __global__ void __launch_bounds__(256)
qwen4_ple_gated_norm_conv_in_b1_w32(
    const float* __restrict__ ple_k,
    const float* __restrict__ streams,
    const float* __restrict__ ple_v,
    const float* __restrict__ norm_key,
    const float* __restrict__ norm_query,
    const float* __restrict__ norm_conv,
    float* __restrict__ hc_gate_out,
    float* __restrict__ ple_conv_out,
    int h,
    float eps)
{
    const int s = static_cast<int>(blockIdx.x);
    const int tid = static_cast<int>(threadIdx.x);
    const int lane = tid & 31;
    const int wave = tid >> 5;
    const size_t row_off = static_cast<size_t>(s) * static_cast<size_t>(h);
    __shared__ float sh_k[8];
    __shared__ float sh_q[8];
    __shared__ float sh_d[8];

    float lk = 0.0f, lq = 0.0f, ld = 0.0f;
    if (h <= 2048) {
        float v0 = 0.0f, v1 = 0.0f, v2 = 0.0f, v3 = 0.0f;
        float v4 = 0.0f, v5 = 0.0f, v6 = 0.0f, v7 = 0.0f;
        auto acc_kq = [&](int c) -> float {
            if (c >= h) return 0.0f;
            const size_t idx = row_off + static_cast<size_t>(c);
            const float kv = ple_k[idx];
            const float qv = streams[idx];
            lk = fmaf(kv, kv, lk);
            lq = fmaf(qv, qv, lq);
            ld = fmaf(kv * norm_key[idx], qv * norm_query[idx], ld);
            return ple_v[c];
        };
        v0 = acc_kq(tid);
        v1 = acc_kq(tid + 256);
        v2 = acc_kq(tid + 512);
        v3 = acc_kq(tid + 768);
        v4 = acc_kq(tid + 1024);
        v5 = acc_kq(tid + 1280);
        v6 = acc_kq(tid + 1536);
        v7 = acc_kq(tid + 1792);

        lk = wave32_sum(lk);
        lq = wave32_sum(lq);
        ld = wave32_sum(ld);
        if (lane == 0) {
            sh_k[wave] = lk;
            sh_q[wave] = lq;
            sh_d[wave] = ld;
        }
        lds_barrier();

        const float tot_k = sh_k[0] + sh_k[1] + sh_k[2] + sh_k[3] + sh_k[4] + sh_k[5] + sh_k[6] + sh_k[7];
        const float tot_q = sh_q[0] + sh_q[1] + sh_q[2] + sh_q[3] + sh_q[4] + sh_q[5] + sh_q[6] + sh_q[7];
        const float tot_d = sh_d[0] + sh_d[1] + sh_d[2] + sh_d[3] + sh_d[4] + sh_d[5] + sh_d[6] + sh_d[7];
        const float inv_k = 1.0f / sqrtf(tot_k / static_cast<float>(h) + eps);
        const float inv_q = 1.0f / sqrtf(tot_q / static_cast<float>(h) + eps);
        const float dot = (tot_d * inv_k * inv_q) / sqrtf(static_cast<float>(h));
        const float mag = sqrtf(fmaxf(fabsf(dot), 1.0e-6f));
        const float signed_mag = (dot < 0.0f) ? -mag : mag;
        const float gate = 1.0f / (1.0f + expf(-signed_mag));

        float lconv = 0.0f;
        auto gate_v = [&](int c, float vv) -> float {
            if (c >= h) return 0.0f;
            const float gv = vv * gate;
            hc_gate_out[row_off + static_cast<size_t>(c)] = gv;
            lconv = fmaf(gv, gv, lconv);
            return gv;
        };
        v0 = gate_v(tid, v0);
        v1 = gate_v(tid + 256, v1);
        v2 = gate_v(tid + 512, v2);
        v3 = gate_v(tid + 768, v3);
        v4 = gate_v(tid + 1024, v4);
        v5 = gate_v(tid + 1280, v5);
        v6 = gate_v(tid + 1536, v6);
        v7 = gate_v(tid + 1792, v7);

        lconv = wave32_sum(lconv);
        if (lane == 0) sh_k[wave] = lconv;
        lds_barrier();
        const float tot_c = sh_k[0] + sh_k[1] + sh_k[2] + sh_k[3] + sh_k[4] + sh_k[5] + sh_k[6] + sh_k[7];
        const float inv_c = 1.0f / sqrtf(tot_c / static_cast<float>(h) + eps);

        auto write_conv = [&](int c, float gv) {
            if (c >= h) return;
            const size_t idx = row_off + static_cast<size_t>(c);
            ple_conv_out[idx] = gv * inv_c * norm_conv[idx];
        };
        write_conv(tid, v0);
        write_conv(tid + 256, v1);
        write_conv(tid + 512, v2);
        write_conv(tid + 768, v3);
        write_conv(tid + 1024, v4);
        write_conv(tid + 1280, v5);
        write_conv(tid + 1536, v6);
        write_conv(tid + 1792, v7);
        return;
    }

    for (int c = tid; c < h; c += 256) {
        const size_t idx = row_off + static_cast<size_t>(c);
        const float kv = ple_k[idx];
        const float qv = streams[idx];
        lk = fmaf(kv, kv, lk);
        lq = fmaf(qv, qv, lq);
        ld = fmaf(kv * norm_key[idx], qv * norm_query[idx], ld);
    }
    lk = wave32_sum(lk);
    lq = wave32_sum(lq);
    ld = wave32_sum(ld);
    if (lane == 0) {
        sh_k[wave] = lk;
        sh_q[wave] = lq;
        sh_d[wave] = ld;
    }
    lds_barrier();
    const float tot_k = sh_k[0] + sh_k[1] + sh_k[2] + sh_k[3] + sh_k[4] + sh_k[5] + sh_k[6] + sh_k[7];
    const float tot_q = sh_q[0] + sh_q[1] + sh_q[2] + sh_q[3] + sh_q[4] + sh_q[5] + sh_q[6] + sh_q[7];
    const float tot_d = sh_d[0] + sh_d[1] + sh_d[2] + sh_d[3] + sh_d[4] + sh_d[5] + sh_d[6] + sh_d[7];
    const float inv_k = 1.0f / sqrtf(tot_k / static_cast<float>(h) + eps);
    const float inv_q = 1.0f / sqrtf(tot_q / static_cast<float>(h) + eps);
    const float dot = (tot_d * inv_k * inv_q) / sqrtf(static_cast<float>(h));
    const float mag = sqrtf(fmaxf(fabsf(dot), 1.0e-6f));
    const float signed_mag = (dot < 0.0f) ? -mag : mag;
    const float gate = 1.0f / (1.0f + expf(-signed_mag));

    float lconv = 0.0f;
    for (int c = tid; c < h; c += 256) {
        const float gv = ple_v[c] * gate;
        hc_gate_out[row_off + static_cast<size_t>(c)] = gv;
        lconv = fmaf(gv, gv, lconv);
    }
    lconv = wave32_sum(lconv);
    if (lane == 0) sh_k[wave] = lconv;
    lds_barrier();
    const float tot_c = sh_k[0] + sh_k[1] + sh_k[2] + sh_k[3] + sh_k[4] + sh_k[5] + sh_k[6] + sh_k[7];
    const float inv_c = 1.0f / sqrtf(tot_c / static_cast<float>(h) + eps);
    for (int c = tid; c < h; c += 256) {
        const size_t idx = row_off + static_cast<size_t>(c);
        ple_conv_out[idx] = hc_gate_out[idx] * inv_c * norm_conv[idx];
    }
}

// Zero-LDS B=1 causal dilated depthwise Conv1D + optional SiLU (PLE conv1d & generic SSM conv1d).
// Grid: (ceil(channels / 256), 1, 1), Block: (256, 1, 1).
extern "C" __global__ void __launch_bounds__(256)
ssm_conv1d_b1_w32(
    const float* __restrict__ x,
    float* __restrict__ conv_state,
    const float* __restrict__ conv_weight,
    float* __restrict__ out,
    int channels,
    int ksize,
    int dilation,
    int apply_silu)
{
    const int c = static_cast<int>(blockIdx.x) * 256 + static_cast<int>(threadIdx.x);
    if (c >= channels) return;

    const size_t ch_u = static_cast<size_t>(channels);
    const size_t cu = static_cast<size_t>(c);
    const int hist = (ksize - 1) * dilation;
    const float xn = x[cu];
    const float* w = conv_weight + cu * static_cast<size_t>(ksize);

    float acc = 0.0f;
    for (int k = 0; k < ksize - 1; ++k) {
        const int src_pos = hist - (ksize - 1 - k) * dilation;
        acc = fmaf(conv_state[static_cast<size_t>(src_pos) * ch_u + cu], w[k], acc);
    }
    acc = fmaf(xn, w[ksize - 1], acc);
    if (apply_silu != 0) {
        acc = acc / (1.0f + expf(-acc));
    }
    out[cu] = acc;

    for (int s = 0; s + 1 < hist; ++s) {
        conv_state[static_cast<size_t>(s) * ch_u + cu] =
            conv_state[static_cast<size_t>(s + 1) * ch_u + cu];
    }
    if (hist > 0) {
        conv_state[static_cast<size_t>(hist - 1) * ch_u + cu] = xn;
    }
}

// Zero-LDS, zero-barrier B=1 Qwen4 HC collapse + optional Q8_1 quantization (output HC head).
// Grid: (1, 1, 1), Block: (256, 1, 1).
// flags: bit0=full_channel_gate, bit1=write_f32, bit2=write_q8_1.
extern "C" __global__ void __launch_bounds__(256)
qwen4_hc_collapse_gated_q8_1_b1_w32(
    const float* __restrict__ xn,
    const float* __restrict__ gate,
    float* __restrict__ out,
    uint32_t* __restrict__ out_q8_qs,
    float* __restrict__ out_q8_scales,
    int hc,
    int hidden,
    int flags)
{
    const int tid = static_cast<int>(threadIdx.x);
    const int lane = tid & 31;
    const int wave = tid >> 5;
    const bool full_gate = (flags & 1) != 0;
    const bool write_f32 = (flags & 2) != 0;
    const bool write_q8 = (flags & 4) != 0;
    const float inv_hc = 1.0f / static_cast<float>(hc);

    for (int it = 0; it * 256 < hidden; ++it) {
        const int d = it * 256 + tid;
        if (d < hidden) {
            float acc = 0.0f;
            for (int s = 0; s < hc; ++s) {
                const float gl = full_gate
                    ? gate[static_cast<size_t>(s) * static_cast<size_t>(hidden) + static_cast<size_t>(d)]
                    : gate[s];
                const float sig = 1.0f / (1.0f + expf(-gl));
                acc = fmaf(
                    xn[static_cast<size_t>(s) * static_cast<size_t>(hidden) + static_cast<size_t>(d)],
                    sig,
                    acc);
            }
            const float v = acc * inv_hc;
            if (write_f32) {
                out[d] = v;
            }
            if (write_q8) {
                const int b = it * 8 + wave;
                wave32_quant_q8_1_reg(
                    v,
                    lane,
                    static_cast<size_t>(b),
                    out_q8_qs,
                    out_q8_scales,
                    nullptr,
                    0);
            }
        }
    }
}

// Vectorized float4 Wave32 B=1 F32 GEMV with optional fused 1-row extra dot product
// (e.g., MoE router [n_exp, h] + shared-expert scalar gate [1, h], or DeltaNet ssm_beta_alpha).
// Grid: (div_ceil(rows, 4) + has_extra, 1, 1), Block: (128, 1, 1). Requires cols % 4 == 0.
extern "C" __global__ void __launch_bounds__(128)
gemv_f32_b1_w32(
    const float4* __restrict__ w4,
    const float4* __restrict__ x4,
    float* __restrict__ out,
    const float4* __restrict__ extra_w4,
    float* __restrict__ extra_out,
    int rows,
    int cols4,
    int row_blocks,
    int has_extra)
{
    const int bx = static_cast<int>(blockIdx.x);
    const int tid = static_cast<int>(threadIdx.x);
    const int lane = tid & 31;
    const int wave = tid >> 5;

    if (bx < row_blocks) {
        const int row = bx * 4 + wave;
        if (row < rows) {
            const float4* wr = w4 + static_cast<size_t>(row) * static_cast<size_t>(cols4);
            float acc0 = 0.0f, acc1 = 0.0f, acc2 = 0.0f, acc3 = 0.0f;
            int c = lane;
            for (; c + 96 < cols4; c += 128) {
                const float4 w0 = wr[c];
                const float4 x0 = x4[c];
                const float4 w1 = wr[c + 32];
                const float4 x1 = x4[c + 32];
                const float4 w2 = wr[c + 64];
                const float4 x2 = x4[c + 64];
                const float4 w3 = wr[c + 96];
                const float4 x3 = x4[c + 96];
                acc0 = fmaf(w0.x, x0.x, fmaf(w0.y, x0.y, fmaf(w0.z, x0.z, fmaf(w0.w, x0.w, acc0))));
                acc1 = fmaf(w1.x, x1.x, fmaf(w1.y, x1.y, fmaf(w1.z, x1.z, fmaf(w1.w, x1.w, acc1))));
                acc2 = fmaf(w2.x, x2.x, fmaf(w2.y, x2.y, fmaf(w2.z, x2.z, fmaf(w2.w, x2.w, acc2))));
                acc3 = fmaf(w3.x, x3.x, fmaf(w3.y, x3.y, fmaf(w3.z, x3.z, fmaf(w3.w, x3.w, acc3))));
            }
            float acc = (acc0 + acc1) + (acc2 + acc3);
            for (; c < cols4; c += 32) {
                const float4 wv = wr[c];
                const float4 xv = x4[c];
                acc = fmaf(wv.x, xv.x, fmaf(wv.y, xv.y, fmaf(wv.z, xv.z, fmaf(wv.w, xv.w, acc))));
            }
            const float sum = wave32_sum(acc);
            if (lane == 0) {
                out[row] = sum;
            }
        }
        return;
    }

    if (has_extra != 0 && bx == row_blocks) {
        __shared__ float sh_w[4];
        float acc = 0.0f;
        for (int c = tid; c < cols4; c += 128) {
            const float4 wv = extra_w4[c];
            const float4 xv = x4[c];
            acc = fmaf(wv.x, xv.x, fmaf(wv.y, xv.y, fmaf(wv.z, xv.z, fmaf(wv.w, xv.w, acc))));
        }
        const float wsum = wave32_sum(acc);
        if (lane == 0) {
            sh_w[wave] = wsum;
        }
        lds_barrier();
        if (tid == 0) {
            extra_out[0] = sh_w[0] + sh_w[1] + sh_w[2] + sh_w[3];
        }
    }
}

// Single-WG Wave32 B=1 MoE softmax + top-k + optional tail skip + optional renorm + scale + shared_gate copy.
// Grid: (1, 1, 1), Block: (256, 1, 1). Requires 1 <= n_exp <= 512, 1 <= k_used <= 32.
// flags: bit0=renorm, bit1=write_shared_gate.
extern "C" __global__ void __launch_bounds__(256)
moe_topk_softmax_b1_w32(
    const float* __restrict__ logits,
    uint32_t* __restrict__ top_idx,
    float* __restrict__ top_w,
    float* __restrict__ shared_gate_out,
    int n_exp,
    int k_used,
    float weight_scale,
    float tail_skip_ratio,
    int flags)
{
    const int tid = static_cast<int>(threadIdx.x);
    const int lane = tid & 31;
    const int wave = tid >> 5;
    const bool renorm = (flags & 1) != 0;
    const bool write_sh = (flags & 2) != 0;

    if (static_cast<int>(blockDim.x) == 32) {
        // Zero-barrier single-wave fast path for n_exp <= 256 && k_used <= 16 (saves 16 lds_barrier()s/call!).
        float p[8];
        float mx = -1.0e30f;
#pragma unroll
        for (int j = 0; j < 8; ++j) {
            const int idx = lane + j * 32;
            const float v = (idx < n_exp) ? logits[idx] : -1.0e30f;
            p[j] = v;
            mx = fmaxf(mx, v);
        }
        mx = fmaxf(mx, __shfl_xor(mx, 16, 32));
        mx = fmaxf(mx, __shfl_xor(mx, 8, 32));
        mx = fmaxf(mx, __shfl_xor(mx, 4, 32));
        mx = fmaxf(mx, __shfl_xor(mx, 2, 32));
        mx = fmaxf(mx, __shfl_xor(mx, 1, 32));

        float lsum = 0.0f;
#pragma unroll
        for (int j = 0; j < 8; ++j) {
            const int idx = lane + j * 32;
            const float ev = (idx < n_exp) ? expf(p[j] - mx) : 0.0f;
            p[j] = ev;
            lsum += ev;
        }
        const float gsum = wave32_sum(lsum);
        const float inv_sum = 1.0f / fmaxf(gsum, 1.0e-20f);
#pragma unroll
        for (int j = 0; j < 8; ++j) {
            const int idx = lane + j * 32;
            p[j] = (idx < n_exp) ? (p[j] * inv_sum) : -2.0f;
        }

        uint32_t sel_i[16];
        float sel_w[16];
        for (int slot = 0; slot < k_used; ++slot) {
            float bv = p[0];
            uint32_t bi = static_cast<uint32_t>(lane);
#pragma unroll
            for (int j = 1; j < 8; ++j) {
                const uint32_t ci = static_cast<uint32_t>(lane + j * 32);
                const float cv = p[j];
                if (cv > bv || (cv == bv && ci < bi)) {
                    bv = cv;
                    bi = ci;
                }
            }
#pragma unroll
            for (int off = 16; off >= 1; off >>= 1) {
                const float rv = __shfl_xor(bv, off, 32);
                const uint32_t ri = __shfl_xor(bi, off, 32);
                if (rv > bv || (rv == bv && ri < bi)) {
                    bv = rv;
                    bi = ri;
                }
            }
            if (lane == 0) {
                sel_i[slot] = bi;
                sel_w[slot] = bv;
            }
#pragma unroll
            for (int j = 0; j < 8; ++j) {
                if (static_cast<uint32_t>(lane + j * 32) == bi) {
                    p[j] = -2.0f;
                }
            }
        }

        if (lane == 0) {
            if (tail_skip_ratio > 0.0f && k_used > 1) {
                const float thresh = sel_w[0] * tail_skip_ratio;
                for (int slot = 1; slot < k_used; ++slot) {
                    if (sel_w[slot] < thresh) {
                        sel_w[slot] = 0.0f;
                    }
                }
            }
            float sel_sum = 0.0f;
            for (int slot = 0; slot < k_used; ++slot) {
                sel_sum += sel_w[slot];
            }
            const float sc = (renorm && k_used > 1)
                ? (weight_scale / fmaxf(sel_sum, 1.0e-9f))
                : weight_scale;
            for (int slot = 0; slot < k_used; ++slot) {
                top_idx[slot] = sel_i[slot];
                top_w[slot] = sel_w[slot] * sc;
            }
            if (write_sh) {
                shared_gate_out[0] = logits[n_exp];
            }
        }
        return;
    }

    __shared__ float sh_val[8];
    __shared__ uint32_t sh_idx[8];
    __shared__ uint32_t sh_pi[32];
    __shared__ float sh_pw[32];

    const int i0 = tid;
    const int i1 = tid + 256;
    const float l0 = (i0 < n_exp) ? logits[i0] : -1.0e30f;
    const float l1 = (i1 < n_exp) ? logits[i1] : -1.0e30f;

    float mx = fmaxf(l0, l1);
    mx = fmaxf(mx, __shfl_xor(mx, 16, 32));
    mx = fmaxf(mx, __shfl_xor(mx, 8, 32));
    mx = fmaxf(mx, __shfl_xor(mx, 4, 32));
    mx = fmaxf(mx, __shfl_xor(mx, 2, 32));
    mx = fmaxf(mx, __shfl_xor(mx, 1, 32));
    if (lane == 0) {
        sh_val[wave] = mx;
    }
    lds_barrier();

    float gmax = sh_val[0];
#pragma unroll
    for (int w = 1; w < 8; ++w) {
        gmax = fmaxf(gmax, sh_val[w]);
    }

    float p0 = (i0 < n_exp) ? expf(l0 - gmax) : 0.0f;
    float p1 = (i1 < n_exp) ? expf(l1 - gmax) : 0.0f;
    const float wsum = wave32_sum(p0 + p1);
    lds_barrier();
    if (lane == 0) {
        sh_val[wave] = wsum;
    }
    lds_barrier();

    const float gsum = sh_val[0] + sh_val[1] + sh_val[2] + sh_val[3]
                     + sh_val[4] + sh_val[5] + sh_val[6] + sh_val[7];
    const float inv_sum = 1.0f / fmaxf(gsum, 1.0e-20f);
    p0 = (i0 < n_exp) ? (p0 * inv_sum) : -2.0f;
    p1 = (i1 < n_exp) ? (p1 * inv_sum) : -2.0f;

    for (int slot = 0; slot < k_used; ++slot) {
        float bv = p0;
        uint32_t bi = static_cast<uint32_t>(i0);
        if (p1 > bv || (p1 == bv && static_cast<uint32_t>(i1) < bi)) {
            bv = p1;
            bi = static_cast<uint32_t>(i1);
        }
#pragma unroll
        for (int off = 16; off >= 1; off >>= 1) {
            const float rv = __shfl_xor(bv, off, 32);
            const uint32_t ri = __shfl_xor(bi, off, 32);
            if (rv > bv || (rv == bv && ri < bi)) {
                bv = rv;
                bi = ri;
            }
        }
        lds_barrier();
        if (lane == 0) {
            sh_val[wave] = bv;
            sh_idx[wave] = bi;
        }
        lds_barrier();

        float gv = sh_val[0];
        uint32_t gi = sh_idx[0];
#pragma unroll
        for (int w = 1; w < 8; ++w) {
            const float rv = sh_val[w];
            const uint32_t ri = sh_idx[w];
            if (rv > gv || (rv == gv && ri < gi)) {
                gv = rv;
                gi = ri;
            }
        }
        if (tid == 0) {
            sh_pi[slot] = gi;
            sh_pw[slot] = gv;
        }
        if (static_cast<uint32_t>(i0) == gi) {
            p0 = -2.0f;
        }
        if (static_cast<uint32_t>(i1) == gi) {
            p1 = -2.0f;
        }
    }

    if (tid == 0) {
        if (tail_skip_ratio > 0.0f && k_used > 1) {
            const float thresh = sh_pw[0] * tail_skip_ratio;
            for (int slot = 1; slot < k_used; ++slot) {
                if (sh_pw[slot] < thresh) {
                    sh_pw[slot] = 0.0f;
                }
            }
        }
        float sel_sum = 0.0f;
        for (int slot = 0; slot < k_used; ++slot) {
            sel_sum += sh_pw[slot];
        }
        const float sc = (renorm && k_used > 1)
            ? (weight_scale / fmaxf(sel_sum, 1.0e-9f))
            : weight_scale;
        for (int slot = 0; slot < k_used; ++slot) {
            top_idx[slot] = sh_pi[slot];
            top_w[slot] = sh_pw[slot] * sc;
        }
        if (write_sh) {
            shared_gate_out[0] = logits[n_exp];
        }
    }
}

// Fused Wave32 B=1 UProg24 (DQ4) Gate + Up + SwiGLU + FWHT-32 + Q8_1_BlockSum.
// Grid: (rows / 32, 1, 1), Block: (512, 1, 1) (16 waves/WG = 32 rows/WG, 128 B LDS).
extern "C" __global__ void __launch_bounds__(512)
gemv_uprog24_gate_up_swiglu_fwht_q8_1_b1_w32(
    const uint2* __restrict__ g_hi,
    const uint2* __restrict__ g_lo,
    const uint32_t* __restrict__ g_sc,
    const uint2* __restrict__ u_hi,
    const uint2* __restrict__ u_lo,
    const uint32_t* __restrict__ u_sc,
    const uint4* __restrict__ x_qs,
    const float* __restrict__ x_scales,
    const int32_t* __restrict__ x_sums,
    uint32_t* __restrict__ out_q8_qs,
    float* __restrict__ out_q8_scales,
    int32_t* __restrict__ out_q8_sums,
    int rows,
    int cols)
{
    __shared__ float sh_act[32];
    const int blk32 = static_cast<int>(blockIdx.x);
    const int tid = static_cast<int>(threadIdx.x);
    const int wave = tid >> 5;
    const int lane = tid & 31;
    const int rp = blk32 * 16 + wave;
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
            ga0 = fmaf(unpack_ue5m3_f32(gsp >> s_sh) * xd, static_cast<float>(gd0) - x_bias, ga0);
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
            ua0 = fmaf(unpack_ue5m3_f32(usp >> s_sh) * xd, static_cast<float>(ud0) - x_bias, ua0);
            ua1 = fmaf(unpack_ue5m3_f32(usp >> (s_sh + 8)) * xd, static_cast<float>(ud1) - x_bias, ua1);
        }
    }
    const float g0 = wave32_sum(ga0);
    const float g1 = wave32_sum(ga1);
    const float u0 = wave32_sum(ua0);
    const float u1 = wave32_sum(ua1);
    if (lane == 0) {
        sh_act[wave * 2] = silu_f32(g0) * u0;
        sh_act[wave * 2 + 1] = silu_f32(g1) * u1;
    }
    lds_barrier();

    if (wave == 0) {
        const float rot = wave32_fwht32_reg(sh_act[lane], lane);
        wave32_quant_q8_1_reg(
            rot,
            lane,
            static_cast<size_t>(blk32),
            out_q8_qs,
            out_q8_scales,
            out_q8_sums,
            1);
    }
}

// Fused Wave32 B=1 UProg45 (DQ5) Gate + Up + SwiGLU + FWHT-32 + Q8_1_BlockSum.
// Grid: (rows / 32, 1, 1), Block: (512, 1, 1) (16 waves/WG = 32 rows/WG, 128 B LDS).
extern "C" __global__ void __launch_bounds__(512)
gemv_uprog45_gate_up_swiglu_fwht_q8_1_b1_w32(
    const uint2* __restrict__ g_b4,
    const uint2* __restrict__ g_b1,
    const uint32_t* __restrict__ g_sc,
    const uint2* __restrict__ u_b4,
    const uint2* __restrict__ u_b1,
    const uint32_t* __restrict__ u_sc,
    const uint4* __restrict__ x_qs,
    const float* __restrict__ x_scales,
    const int32_t* __restrict__ x_sums,
    uint32_t* __restrict__ out_q8_qs,
    float* __restrict__ out_q8_scales,
    int32_t* __restrict__ out_q8_sums,
    int rows,
    int cols)
{
    __shared__ float sh_act[32];
    const int blk32 = static_cast<int>(blockIdx.x);
    const int tid = static_cast<int>(threadIdx.x);
    const int wave = tid >> 5;
    const int lane = tid & 31;
    const int rp = blk32 * 16 + wave;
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
                a0 = fmaf(unpack_ue5m3_f32(sp >> s_sh) * xd, static_cast<float>(d0) - x_bias, a0);
                a1 = fmaf(unpack_ue5m3_f32(sp >> (s_sh + 8)) * xd, static_cast<float>(d1) - x_bias, a1);
            }
            if (pass == 0) {
                ga0 = a0;
                ga1 = a1;
            } else {
                ua0 = a0;
                ua1 = a1;
            }
        }
    }
    const float g0 = wave32_sum(ga0);
    const float g1 = wave32_sum(ga1);
    const float u0 = wave32_sum(ua0);
    const float u1 = wave32_sum(ua1);
    if (lane == 0) {
        sh_act[wave * 2] = silu_f32(g0) * u0;
        sh_act[wave * 2 + 1] = silu_f32(g1) * u1;
    }
    lds_barrier();

    if (wave == 0) {
        const float rot = wave32_fwht32_reg(sh_act[lane], lane);
        wave32_quant_q8_1_reg(
            rot,
            lane,
            static_cast<size_t>(blk32),
            out_q8_qs,
            out_q8_scales,
            out_q8_sums,
            1);
    }
}

// Fused Wave32 B=1 UProg46 (DQ6) Gate + Up + SwiGLU + FWHT-32 + Q8_1_BlockSum.
// Grid: (rows / 32, 1, 1), Block: (512, 1, 1) (16 waves/WG = 32 rows/WG, 128 B LDS).
extern "C" __global__ void __launch_bounds__(512)
gemv_uprog46_gate_up_swiglu_fwht_q8_1_b1_w32(
    const uint2* __restrict__ g_b4,
    const uint2* __restrict__ g_b2,
    const uint32_t* __restrict__ g_sc,
    const uint2* __restrict__ u_b4,
    const uint2* __restrict__ u_b2,
    const uint32_t* __restrict__ u_sc,
    const uint4* __restrict__ x_qs,
    const float* __restrict__ x_scales,
    const int32_t* __restrict__ x_sums,
    uint32_t* __restrict__ out_q8_qs,
    float* __restrict__ out_q8_scales,
    int32_t* __restrict__ out_q8_sums,
    int rows,
    int cols)
{
    __shared__ float sh_act[32];
    const int blk32 = static_cast<int>(blockIdx.x);
    const int tid = static_cast<int>(threadIdx.x);
    const int wave = tid >> 5;
    const int lane = tid & 31;
    const int rp = blk32 * 16 + wave;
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
                a0 = fmaf(unpack_ue5m3_f32(sp >> s_sh) * xd, static_cast<float>(d0) - x_bias, a0);
                a1 = fmaf(unpack_ue5m3_f32(sp >> (s_sh + 8)) * xd, static_cast<float>(d1) - x_bias, a1);
            }
            if (pass == 0) {
                ga0 = a0;
                ga1 = a1;
            } else {
                ua0 = a0;
                ua1 = a1;
            }
        }
    }
    const float g0 = wave32_sum(ga0);
    const float g1 = wave32_sum(ga1);
    const float u0 = wave32_sum(ua0);
    const float u1 = wave32_sum(ua1);
    if (lane == 0) {
        sh_act[wave * 2] = silu_f32(g0) * u0;
        sh_act[wave * 2 + 1] = silu_f32(g1) * u1;
    }
    lds_barrier();

    if (wave == 0) {
        const float rot = wave32_fwht32_reg(sh_act[lane], lane);
        wave32_quant_q8_1_reg(
            rot,
            lane,
            static_cast<size_t>(blk32),
            out_q8_qs,
            out_q8_scales,
            out_q8_sums,
            1);
    }
}

// Fused Wave32 B=1 UProg45 (DQ5) Qwen4 HC down_inject + (1/hc) scale + SiLU + FWHT-32 + Q8_1_BlockSum + inj copy.
// Grid: (hc_lr / 32 + 1, 1, 1), Block: (512, 1, 1) (16 waves/WG = 32 rows/WG, 128 B LDS).
// Eliminates 80 standalone qwen4_hc_silu_scale_q8_1 launches + GPU pipeline drains per decode token.
extern "C" __global__ void __launch_bounds__(512)
gemv_uprog45_hc_down_inject_silu_fwht_q8_1_b1_w32(
    const uint2* __restrict__ plane_b4,
    const uint2* __restrict__ plane_b1,
    const uint32_t* __restrict__ scales,
    const uint4* __restrict__ x_qs,
    const float* __restrict__ x_scales,
    const int32_t* __restrict__ x_sums,
    float* __restrict__ inj_out,
    uint32_t* __restrict__ lo_q8_qs,
    float* __restrict__ lo_q8_scales,
    int32_t* __restrict__ lo_q8_sums,
    int hc_lr,
    int hc,
    int cols)
{
    __shared__ float sh_val[32];
    const int blk = static_cast<int>(blockIdx.x);
    const int tid = static_cast<int>(threadIdx.x);
    const int wave = tid >> 5;
    const int lane = tid & 31;
    const int lr_blocks = hc_lr >> 5;
    const int total_rows = hc_lr + hc;
    const int rp = blk * 16 + wave;
    const int rq = rp >> 1;
    const int sub = rp & 1;
    const int row0 = rp * 2;
    const int bpr = cols >> 5;
    const uint32_t s_sh = static_cast<uint32_t>(sub * 16);
    const float inv_hc = 1.0f / static_cast<float>(hc);

    float acc0 = 0.0f, acc1 = 0.0f;
    if (row0 < total_rows) {
        for (int b_idx = lane; b_idx < bpr; b_idx += 32) {
            const size_t base = static_cast<size_t>(rq * bpr + b_idx);
            const uint2 v1 = plane_b1[base * 2u + static_cast<size_t>(sub)];
            int32_t d0 = 0, d1 = 0;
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
                    for (int hc_i = 0; hc_i < 2; ++hc_i) {
                        const int k4 = c_sub * 2 + hc_i;
                        const uint32_t sh4 = static_cast<uint32_t>(hc_i * 16);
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
            acc0 = fmaf(unpack_ue5m3_f32(sp >> s_sh) * xd, static_cast<float>(d0) - x_bias, acc0);
            acc1 = fmaf(unpack_ue5m3_f32(sp >> (s_sh + 8)) * xd, static_cast<float>(d1) - x_bias, acc1);
        }
    }

    const float r0 = wave32_sum(acc0) * inv_hc;
    const float r1 = wave32_sum(acc1) * inv_hc;

    if (blk < lr_blocks) {
        if (lane == 0) {
            sh_val[wave * 2] = silu_f32(r0);
            sh_val[wave * 2 + 1] = silu_f32(r1);
        }
        lds_barrier();
        if (wave == 0) {
            const float rot = wave32_fwht32_reg(sh_val[lane], lane);
            wave32_quant_q8_1_reg(
                rot,
                lane,
                static_cast<size_t>(blk),
                lo_q8_qs,
                lo_q8_scales,
                lo_q8_sums,
                1);
        }
    } else if (lane == 0 && row0 < total_rows) {
        const int j0 = row0 - hc_lr;
        inj_out[j0] = r0;
        if (j0 + 1 < hc) {
            inj_out[j0 + 1] = r1;
        }
    }
}

// Fused Wave32 B=1 UProg24 (DQ4) Qwen4 HC down_inject + (1/hc) scale + SiLU + FWHT-32 + Q8_1_BlockSum + inj copy.
// Grid: (hc_lr / 32 + 1, 1, 1), Block: (512, 1, 1) (16 waves/WG = 32 rows/WG, 128 B LDS).
// Completes 80/80 HC down_inject fusion alongside the UProg45 (DQ5) variant.
extern "C" __global__ void __launch_bounds__(512)
gemv_uprog24_hc_down_inject_silu_fwht_q8_1_b1_w32(
    const uint2* __restrict__ plane_hi,
    const uint2* __restrict__ plane_lo,
    const uint32_t* __restrict__ scales,
    const uint4* __restrict__ x_qs,
    const float* __restrict__ x_scales,
    const int32_t* __restrict__ x_sums,
    float* __restrict__ inj_out,
    uint32_t* __restrict__ lo_q8_qs,
    float* __restrict__ lo_q8_scales,
    int32_t* __restrict__ lo_q8_sums,
    int hc_lr,
    int hc,
    int cols)
{
    __shared__ float sh_val[32];
    const int blk = static_cast<int>(blockIdx.x);
    const int tid = static_cast<int>(threadIdx.x);
    const int wave = tid >> 5;
    const int lane = tid & 31;
    const int lr_blocks = hc_lr >> 5;
    const int total_rows = hc_lr + hc;
    const int rp = blk * 16 + wave;
    const int rq = rp >> 1;
    const int sub = rp & 1;
    const int row0 = rp * 2;
    const int bpr = cols >> 5;
    const uint32_t s_sh = static_cast<uint32_t>(sub * 16);
    const float inv_hc = 1.0f / static_cast<float>(hc);

    float acc0 = 0.0f, acc1 = 0.0f;
    if (row0 < total_rows) {
        const int r1 = (row0 + 1 < total_rows) ? (row0 + 1) : row0;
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
            const uint32_t sp = scales[sc_row + static_cast<size_t>(b_idx)];
            const int32_t d0 = uprog24_dot_blk32(plane_hi[idx0], plane_lo[idx0], xv0, xv1);
            const int32_t d1 = uprog24_dot_blk32(plane_hi[idx1], plane_lo[idx1], xv0, xv1);
            acc0 = fmaf(unpack_ue5m3_f32(sp >> s_sh) * xd, static_cast<float>(d0) - x_bias, acc0);
            acc1 = fmaf(unpack_ue5m3_f32(sp >> (s_sh + 8)) * xd, static_cast<float>(d1) - x_bias, acc1);
        }
    }

    const float r0 = wave32_sum(acc0) * inv_hc;
    const float r1 = wave32_sum(acc1) * inv_hc;

    if (blk < lr_blocks) {
        if (lane == 0) {
            sh_val[wave * 2] = silu_f32(r0);
            sh_val[wave * 2 + 1] = silu_f32(r1);
        }
        lds_barrier();
        if (wave == 0) {
            const float rot = wave32_fwht32_reg(sh_val[lane], lane);
            wave32_quant_q8_1_reg(
                rot,
                lane,
                static_cast<size_t>(blk),
                lo_q8_qs,
                lo_q8_scales,
                lo_q8_sums,
                1);
        }
    } else if (lane == 0 && row0 < total_rows) {
        const int j0 = row0 - hc_lr;
        inj_out[j0] = r0;
        if (j0 + 1 < hc) {
            inj_out[j0 + 1] = r1;
        }
    }
}

// =========================================================================
// Multi-Slot Batched Decode (B <= 64 per chunk) DeltaNet & PLE Conv1D Kernels
// =========================================================================

// Fixed 64-slot device pointer table passed by value in AMDGPU kernargs (512 B):
// eliminates per-layer GPU malloc, H2D memcpy, and host sync while collapsing
// up to 64 per-slot launches into 1 launch per layer.
struct DubuPtrTable64 {
    uint64_t ptrs[64];
};

// Batched multi-slot causal dilated depthwise Conv1D + optional SiLU (PLE & generic SSM).
// Grid: ((channels + 255) / 256, chunk_batch, 1), Block: (256, 1, 1). Zero LDS, zero spills.
extern "C" __global__ void __launch_bounds__(256)
ssm_conv1d_batched_w32(
    const float* __restrict__ x,
    DubuPtrTable64 conv_state_ptrs,
    const float* __restrict__ conv_weight,
    float* __restrict__ out,
    int row_offset,
    int x_stride,
    int channels,
    int kernel_size,
    int dilation,
    int apply_silu)
{
    const int b = static_cast<int>(blockIdx.y);
    const int c = static_cast<int>(blockIdx.x) * 256 + static_cast<int>(threadIdx.x);
    if (c >= channels) {
        return;
    }
    const int r = row_offset + b;
    const size_t ch_u = static_cast<size_t>(channels);
    const size_t c_u = static_cast<size_t>(c);
    float* conv_state = reinterpret_cast<float*>(conv_state_ptrs.ptrs[b]);
    const float* w = conv_weight + c_u * static_cast<size_t>(kernel_size);
    const float xn = x[static_cast<size_t>(r) * static_cast<size_t>(x_stride) + c_u];
    const int hist = (kernel_size - 1) * dilation;

    float acc = xn * w[kernel_size - 1];
    for (int k = 0; k < kernel_size - 1; ++k) {
        const size_t src_pos = static_cast<size_t>(k * dilation);
        const float hk = conv_state[src_pos * ch_u + c_u];
        acc = fmaf(hk, w[k], acc);
    }

    for (int s = 0; s + 1 < hist; ++s) {
        conv_state[static_cast<size_t>(s) * ch_u + c_u] =
            conv_state[static_cast<size_t>(s + 1) * ch_u + c_u];
    }
    if (hist > 0) {
        conv_state[static_cast<size_t>(hist - 1) * ch_u + c_u] = xn;
    }

    if (apply_silu != 0) {
        acc = acc / (1.0f + expf(-acc));
    }
    out[static_cast<size_t>(r) * ch_u + c_u] = acc;
}

// Zero-LDS multi-slot batched Wave32 DeltaNet Conv1D + SiLU + Q/K/V split + head L2-norm.
// Grid: (2 * nkh + nvh, chunk_batch, 1), Block: (32, 1, 1). Requires dk <= 128, dv <= 128.
extern "C" __global__ void __launch_bounds__(32)
deltanet_conv1d_split_l2norm_batched_w32(
    const float* __restrict__ x,
    DubuPtrTable64 conv_state_ptrs,
    const float* __restrict__ conv_weight,
    float* __restrict__ q_out,
    float* __restrict__ k_out,
    float* __restrict__ v_out,
    int row_offset,
    int x_stride,
    int conv_ch,
    int nkh,
    int nvh,
    int dk,
    int dv,
    int ksize,
    float eps)
{
    const int h_idx = static_cast<int>(blockIdx.x);
    const int b = static_cast<int>(blockIdx.y);
    const int r = row_offset + b;
    const int lane = static_cast<int>(threadIdx.x);

    const bool is_q = h_idx < nkh;
    const bool is_k = !is_q && (h_idx < 2 * nkh);
    const int head_dim = (is_q || is_k) ? dk : dv;
    const int head_local = is_q ? h_idx : (is_k ? (h_idx - nkh) : (h_idx - 2 * nkh));
    const int ch_base = is_q
        ? (head_local * dk)
        : (is_k ? (nkh * dk + head_local * dk) : (2 * nkh * dk + head_local * dv));

    const float* xb = x + static_cast<size_t>(r) * static_cast<size_t>(x_stride);
    float* conv_state = reinterpret_cast<float*>(conv_state_ptrs.ptrs[b]);

    const int c0_l = lane;
    const int c1_l = lane + 32;
    const int c2_l = lane + 64;
    const int c3_l = lane + 96;
    const bool act0 = c0_l < head_dim;
    const bool act1 = c1_l < head_dim;
    const bool act2 = c2_l < head_dim;
    const bool act3 = c3_l < head_dim;

    auto conv_step = [&](int c_global) -> float {
        const size_t ch_u = static_cast<size_t>(conv_ch);
        const size_t cg = static_cast<size_t>(c_global);
        const float xn = xb[cg];
        float acc = 0.0f;
        if (ksize == 4) {
            const float h0 = conv_state[cg];
            const float h1 = conv_state[ch_u + cg];
            const float h2 = conv_state[2u * ch_u + cg];
            const float* w = conv_weight + cg * 4u;
            acc = fmaf(h0, w[0], fmaf(h1, w[1], fmaf(h2, w[2], xn * w[3])));
            conv_state[cg] = h1;
            conv_state[ch_u + cg] = h2;
            conv_state[2u * ch_u + cg] = xn;
        } else {
            const int hist = ksize - 1;
            const float* w = conv_weight + cg * static_cast<size_t>(ksize);
            for (int k = 0; k < hist; ++k) {
                const float hk = conv_state[static_cast<size_t>(k) * ch_u + cg];
                acc = fmaf(hk, w[k], acc);
                if (k > 0) {
                    conv_state[static_cast<size_t>(k - 1) * ch_u + cg] = hk;
                }
            }
            acc = fmaf(xn, w[hist], acc);
            if (hist > 0) {
                conv_state[static_cast<size_t>(hist - 1) * ch_u + cg] = xn;
            }
        }
        return acc / (1.0f + expf(-acc));
    };

    const float acc0 = act0 ? conv_step(ch_base + c0_l) : 0.0f;
    const float acc1 = act1 ? conv_step(ch_base + c1_l) : 0.0f;
    const float acc2 = act2 ? conv_step(ch_base + c2_l) : 0.0f;
    const float acc3 = act3 ? conv_step(ch_base + c3_l) : 0.0f;

    if (is_q || is_k) {
        const float ss = wave32_sum(
            fmaf(acc0, acc0, fmaf(acc1, acc1, fmaf(acc2, acc2, acc3 * acc3))));
        const float inv = 1.0f / sqrtf(ss + eps);
        float* dst = (is_q ? q_out : k_out)
            + static_cast<size_t>(r * nkh + head_local) * static_cast<size_t>(dk);
        if (act0) dst[c0_l] = acc0 * inv;
        if (act1) dst[c1_l] = acc1 * inv;
        if (act2) dst[c2_l] = acc2 * inv;
        if (act3) dst[c3_l] = acc3 * inv;
    } else {
        float* dst = v_out
            + static_cast<size_t>(r * nvh + head_local) * static_cast<size_t>(dv);
        if (act0) dst[c0_l] = acc0;
        if (act1) dst[c1_l] = acc1;
        if (act2) dst[c2_l] = acc2;
        if (act3) dst[c3_l] = acc3;
    }
}

// Zero-LDS software-pipelined Wave32 float4 multi-slot batched Gated DeltaNet recurrent step
// (d_k == 128, d_v % 8 == 0) with fused beta/g gates.
// Grid: (nvh, chunk_batch, 1), Block: (256, 1, 1) (8 waves/WG, 0 LDS, 0 barriers, 0 spills).
extern "C" __global__ void __launch_bounds__(256)
deltanet_step_128_fused_gates_batched_w32(
    const float4* __restrict__ q4,
    const float4* __restrict__ k4,
    const float* __restrict__ v,
    const float* __restrict__ beta_in,
    const float* __restrict__ dt_bias,
    const float* __restrict__ ssm_a,
    DubuPtrTable64 ssm_state_ptrs,
    float* __restrict__ dn_out,
    int row_offset,
    int nkh,
    int nvh,
    int dv,
    float q_scale,
    int ba_off,
    int ba_str)
{
    const int vh = static_cast<int>(blockIdx.x);
    const int b = static_cast<int>(blockIdx.y);
    const int r = row_offset + b;
    const int tid = static_cast<int>(threadIdx.x);
    const int lane = tid & 31;
    const int wave = tid >> 5;
    const int kh = vh % nkh;

    const size_t ba_base =
        static_cast<size_t>(r) * static_cast<size_t>(ba_str) + static_cast<size_t>(ba_off);
    const float b_raw = beta_in[ba_base + static_cast<size_t>(vh)];
    const float b_val = 1.0f / (1.0f + expf(-b_raw));
    const float a_in = beta_in[ba_base + static_cast<size_t>(nvh + vh)] + dt_bias[vh];
    const float sp = fmaxf(a_in, 0.0f) + logf(1.0f + expf(-fabsf(a_in)));
    const float g_val = expf(sp * ssm_a[vh]);

    const size_t qk_idx = static_cast<size_t>(r * nkh + kh) * 32u + static_cast<size_t>(lane);
    const float4 k0 = k4[qk_idx];
    const float4 q0 = q4[qk_idx];
    const size_t v_row = static_cast<size_t>(r * nvh + vh) * static_cast<size_t>(dv);
    float4* ssm_state4 = reinterpret_cast<float4*>(ssm_state_ptrs.ptrs[b]);
    const size_t state_head = static_cast<size_t>(vh) * static_cast<size_t>(dv) * 32u;

    const int cols_per_wave = dv >> 3;
    const int n_passes = cols_per_wave >> 1;
    const int w_base = wave * cols_per_wave;

    size_t p0 = state_head + static_cast<size_t>(w_base) * 32u + static_cast<size_t>(lane);
    if (n_passes > 0) {
        size_t p1 = p0 + 32u;
        float4 s_a = ssm_state4[p0];
        float4 s_b = ssm_state4[p1];

        for (int pass = 0; pass < n_passes; ++pass) {
            const int j0 = w_base + (pass << 1);
            const int j1 = j0 + 1;
            const size_t next_p0 = p0 + 64u;
            const size_t next_p1 = p1 + 64u;
            float4 ns_a = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
            float4 ns_b = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
            if (pass + 1 < n_passes) {
                ns_a = ssm_state4[next_p0];
                ns_b = ssm_state4[next_p1];
            }

            s_a.x *= g_val; s_a.y *= g_val; s_a.z *= g_val; s_a.w *= g_val;
            s_b.x *= g_val; s_b.y *= g_val; s_b.z *= g_val; s_b.w *= g_val;

            const float pred_a = wave32_sum(
                fmaf(s_a.x, k0.x, fmaf(s_a.y, k0.y, fmaf(s_a.z, k0.z, s_a.w * k0.w))));
            const float pred_b = wave32_sum(
                fmaf(s_b.x, k0.x, fmaf(s_b.y, k0.y, fmaf(s_b.z, k0.z, s_b.w * k0.w))));

            const float da = b_val * (v[v_row + static_cast<size_t>(j0)] - pred_a);
            const float db = b_val * (v[v_row + static_cast<size_t>(j1)] - pred_b);

            s_a.x = fmaf(k0.x, da, s_a.x);
            s_a.y = fmaf(k0.y, da, s_a.y);
            s_a.z = fmaf(k0.z, da, s_a.z);
            s_a.w = fmaf(k0.w, da, s_a.w);
            s_b.x = fmaf(k0.x, db, s_b.x);
            s_b.y = fmaf(k0.y, db, s_b.y);
            s_b.z = fmaf(k0.z, db, s_b.z);
            s_b.w = fmaf(k0.w, db, s_b.w);

            ssm_state4[p0] = s_a;
            ssm_state4[p1] = s_b;

            const float y_a = wave32_sum(
                fmaf(s_a.x, q0.x, fmaf(s_a.y, q0.y, fmaf(s_a.z, q0.z, s_a.w * q0.w)))) * q_scale;
            const float y_b = wave32_sum(
                fmaf(s_b.x, q0.x, fmaf(s_b.y, q0.y, fmaf(s_b.z, q0.z, s_b.w * q0.w)))) * q_scale;

            if (lane == 0) {
                dn_out[v_row + static_cast<size_t>(j0)] = y_a;
                dn_out[v_row + static_cast<size_t>(j1)] = y_b;
            }

            p0 = next_p0;
            p1 = next_p1;
            s_a = ns_a;
            s_b = ns_b;
        }
    }

    if ((cols_per_wave & 1) != 0) {
        const int j_tail = w_base + (n_passes << 1);
        float4 s_t = ssm_state4[p0];
        s_t.x *= g_val; s_t.y *= g_val; s_t.z *= g_val; s_t.w *= g_val;
        const float pred_t = wave32_sum(
            fmaf(s_t.x, k0.x, fmaf(s_t.y, k0.y, fmaf(s_t.z, k0.z, s_t.w * k0.w))));
        const float dt = b_val * (v[v_row + static_cast<size_t>(j_tail)] - pred_t);
        s_t.x = fmaf(k0.x, dt, s_t.x);
        s_t.y = fmaf(k0.y, dt, s_t.y);
        s_t.z = fmaf(k0.z, dt, s_t.z);
        s_t.w = fmaf(k0.w, dt, s_t.w);
        ssm_state4[p0] = s_t;
        const float y_t = wave32_sum(
            fmaf(s_t.x, q0.x, fmaf(s_t.y, q0.y, fmaf(s_t.z, q0.z, s_t.w * q0.w)))) * q_scale;
        if (lane == 0) {
            dn_out[v_row + static_cast<size_t>(j_tail)] = y_t;
        }
    }
}
