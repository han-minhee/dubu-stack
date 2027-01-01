use super::super::common::*;
use crate::kernels::*;
use dubu_core::core::quantize_q8_0_row;

#[test]
fn gpu_qwen4_fused_kernels_parity() {
    let dev = test_device();

    // 1. Fused QSA indexer pool + optional RMSNorm + RoPE vs reference sequence
    {
        let start_block = 2usize;
        let n_new = 8usize;
        let ratio = 4usize;
        let idx_dim = 128usize;
        let rot_dim = 64usize;
        let total_tok = (start_block + n_new) * ratio;
        let raw: Vec<f32> = (0..total_tok * idx_dim)
            .map(|i| ((i as f32) * 0.031).sin() * 0.6)
            .collect();
        let norm_w: Vec<f32> = (0..idx_dim)
            .map(|i| 0.7 + 0.3 * ((i as f32) * 0.07).cos())
            .collect();
        let g_raw = dev.create_f32(&raw);
        let g_nw = dev.create_f32(&norm_w);

        for has_norm in [true, false] {
            let g_ref = dev.zeros_f32((start_block + n_new) * idx_dim);
            indexer::qsa_pool_keys(&dev, &g_raw, &g_ref, start_block, n_new, ratio, idx_dim);
            let ref_tmp = dev.empty_f32(n_new * idx_dim);
            let mut ref_host = dev.read_f32(&g_ref).unwrap();
            let mut slice_host =
                ref_host[start_block * idx_dim..(start_block + n_new) * idx_dim].to_vec();
            if has_norm {
                let g_sl = dev.create_f32(&slice_host);
                norm::rms_norm(&dev, &g_sl, &g_nw, &ref_tmp, n_new, idx_dim, 1e-6);
                slice_host = dev.read_f32(&ref_tmp).unwrap();
            }
            for blk_off in 0..n_new {
                let g_one = dev.create_f32(&slice_host[blk_off * idx_dim..(blk_off + 1) * idx_dim]);
                rope::rope_apply_inplace(
                    &dev,
                    &g_one,
                    (start_block + blk_off) * ratio,
                    1,
                    1,
                    idx_dim,
                    rope::RopeConfig::standard(rot_dim, 10000.0, true),
                );
                let rot = dev.read_f32(&g_one).unwrap();
                ref_host[(start_block + blk_off) * idx_dim..(start_block + blk_off + 1) * idx_dim]
                    .copy_from_slice(&rot);
            }

            let g_fused = dev.zeros_f32((start_block + n_new) * idx_dim);
            indexer::qsa_pool_norm_rope_keys(
                &dev,
                &g_raw,
                if has_norm { Some(&g_nw) } else { None },
                &g_fused,
                start_block,
                n_new,
                ratio,
                idx_dim,
                rot_dim,
                10000.0,
                1e-6,
                true,
            );
            let fused_host = dev.read_f32(&g_fused).unwrap();
            let diff = max_abs_diff(&fused_host, &ref_host);
            assert!(
                diff < 1e-5,
                "qsa_pool_norm_rope_keys has_norm={has_norm} diff={diff}"
            );
        }
    }

    // 2. Single-pass MoE grouped fast paths (h=2048, d_ff=512) vs direct reference
    if dev.supports_f16 && dev.profile.plane_dim == 64 {
        let h = 2048usize;
        let d_ff = 512usize;
        let n_exp = 8usize;
        let k_used = 2usize;
        let batch = 20usize;

        let pack_exp = |rows_exp: usize, cols: usize, seed: f32| {
            let mut raw = Vec::new();
            for er in 0..n_exp * rows_exp {
                let vals: Vec<f32> = (0..cols)
                    .map(|c| (((er * 17 + c * 5) as f32) * seed).sin() * 0.2)
                    .collect();
                let qr = quantize_q8_0_row(&vals).unwrap();
                raw.extend_from_slice(&qr);
            }
            let rep = dubu_core::core::repack::repack_q8_0_multi_into(
                &[(raw.as_slice(), n_exp * rows_exp)],
                cols,
                false,
                Vec::new(),
                Vec::new(),
            )
            .unwrap();
            (
                dev.create_u32_from_vec_u8(rep.qs),
                dev.create_u32_from_vec_u8(rep.scales),
                rep.qs_row_stride_u32,
                rep.scales_per_row_u32,
            )
        };

        let (g_qs, g_sc, gu_qstride, gu_sstride) = pack_exp(d_ff, h, 0.013);
        let (u_qs, u_sc, _, _) = pack_exp(d_ff, h, 0.019);
        let (d_qs, d_sc, dn_qstride, dn_sstride) = pack_exp(h, d_ff, 0.023);

        let x: Vec<f32> = (0..batch * h)
            .map(|i| ((i as f32) * 0.017).cos() * 0.5)
            .collect();
        let logits: Vec<f32> = (0..batch * n_exp)
            .map(|i| ((i as f32) * 0.29).sin() * 1.5)
            .collect();
        let g_x = dev.create_f32(&x);
        let g_xq = dev.empty_u32((batch * h / 4).next_multiple_of(4));
        let g_xs = dev.empty_f32(batch * (h / 32));
        gemv::quantize_f32_to_q8_1(&dev, &g_x, &g_xq, &g_xs, batch, h);

        let g_rl = dev.create_f32(&logits);
        let g_ti = dev.empty_u32(batch * k_used);
        let g_tw = dev.empty_f32(batch * k_used);
        moe::moe_topk_softmax(&dev, &g_rl, &g_ti, &g_tw, batch, n_exp, k_used, true, 1.0);

        let g_act_qs = dev.empty_u32((batch * k_used * (d_ff / 4)).next_multiple_of(4));
        let g_act_sc = dev.empty_f32(batch * k_used * (d_ff / 32));
        let g_out_ref = dev.empty_f32(batch * h);
        moe::moe_forward_q8_0_direct(
            &dev, &g_qs, &g_sc, &u_qs, &u_sc, &d_qs, &d_sc, &g_xq, &g_xs, &g_ti, &g_tw, &g_act_qs,
            &g_act_sc, None, &g_out_ref, batch, h, d_ff, k_used, gu_qstride, gu_sstride,
            dn_qstride, dn_sstride,
        );

        let g_off = dev.empty_u32(n_exp + 1);
        let g_st = dev.empty_u32(batch * k_used);
        let g_sw = dev.empty_f32(batch * k_used);
        let g_sts = dev.empty_u32(batch * k_used);
        let g_gxq = dev.empty_u32((batch * k_used * (h / 4)).next_multiple_of(4));
        let g_gxs = dev.empty_f32(batch * k_used * (h / 32));
        let g_go = dev.empty_f32(batch * k_used * h);
        let g_out_grp = dev.empty_f32(batch * h);
        moe::moe_forward_q8_0_grouped(
            &dev, &g_qs, &g_sc, &u_qs, &u_sc, &d_qs, &d_sc, &g_xq, &g_xs, &g_ti, &g_tw, &g_off,
            &g_st, &g_sw, &g_sts, &g_gxq, &g_gxs, &g_act_qs, &g_act_sc, &g_go, None, &g_out_grp,
            batch, n_exp, h, d_ff, k_used, gu_qstride, gu_sstride, dn_qstride, dn_sstride,
        );

        let ref_out = dev.read_f32(&g_out_ref).unwrap();
        let grp_out = dev.read_f32(&g_out_grp).unwrap();
        let diff = max_abs_diff(&grp_out, &ref_out);
        assert!(
            diff < 2e-3,
            "moe_forward_q8_0_grouped h=2048 d_ff=512 vs direct diff={diff}"
        );
    }

    // 3. Parallel Conv1D split + L2Norm (t_chunk=32, ksize=4) vs CPU reference
    {
        let batch = 40usize;
        let nkh = 2usize;
        let nvh = 4usize;
        let dk = 128usize;
        let dv = 128usize;
        let ksize = 4usize;
        let hist = ksize - 1usize;
        let conv_ch = 2 * nkh * dk + nvh * dv;
        let x_stride = conv_ch + 64;
        let eps = 1e-6f32;

        let x: Vec<f32> = (0..batch * x_stride)
            .map(|i| ((i as f32) * 0.013).sin() * 0.4)
            .collect();
        let init_state: Vec<f32> = (0..hist * conv_ch)
            .map(|i| ((i as f32) * 0.029).cos() * 0.25)
            .collect();
        let conv_w: Vec<f32> = (0..conv_ch * ksize)
            .map(|i| ((i as f32) * 0.041).sin() * 0.3)
            .collect();

        let g_x = dev.create_f32(&x);
        let g_st = dev.create_f32(&init_state);
        let g_cw = dev.create_f32(&conv_w);
        let g_q = dev.empty_f32(batch * nkh * dk);
        let g_k = dev.empty_f32(batch * nkh * dk);
        let g_v = dev.empty_f32(batch * nvh * dv);

        deltanet::deltanet_conv1d_split_l2norm(
            &dev, &g_x, &g_st, &g_cw, &g_q, &g_k, &g_v, batch, x_stride, nkh, nvh, dk, dv, ksize,
            eps,
        );

        let gpu_q = dev.read_f32(&g_q).unwrap();
        let gpu_k = dev.read_f32(&g_k).unwrap();
        let gpu_v = dev.read_f32(&g_v).unwrap();
        let gpu_st = dev.read_f32(&g_st).unwrap();

        let mut cpu_q = vec![0.0f32; batch * nkh * dk];
        let mut cpu_k = vec![0.0f32; batch * nkh * dk];
        let mut cpu_v = vec![0.0f32; batch * nvh * dv];
        let mut cpu_st = vec![0.0f32; hist * conv_ch];
        for t in 0..batch {
            let mut conv_row = vec![0.0f32; conv_ch];
            for c in 0..conv_ch {
                let mut acc = 0.0f32;
                for k in 0..ksize {
                    let sp = t + k;
                    let xv = if sp < hist {
                        init_state[sp * conv_ch + c]
                    } else {
                        x[(sp - hist) * x_stride + c]
                    };
                    acc += xv * conv_w[c * ksize + k];
                }
                conv_row[c] = acc / (1.0 + (-acc).exp());
            }
            for kh in 0..nkh {
                let qh = &conv_row[kh * dk..(kh + 1) * dk];
                let invq = 1.0 / (qh.iter().map(|v| v * v).sum::<f32>() + eps).sqrt();
                for i in 0..dk {
                    cpu_q[(t * nkh + kh) * dk + i] = qh[i] * invq;
                }
                let ksl = &conv_row[nkh * dk + kh * dk..nkh * dk + (kh + 1) * dk];
                let invk = 1.0 / (ksl.iter().map(|v| v * v).sum::<f32>() + eps).sqrt();
                for i in 0..dk {
                    cpu_k[(t * nkh + kh) * dk + i] = ksl[i] * invk;
                }
            }
            for c in 0..nvh * dv {
                cpu_v[t * nvh * dv + c] = conv_row[2 * nkh * dk + c];
            }
        }
        for s in 0..hist {
            for c in 0..conv_ch {
                cpu_st[s * conv_ch + c] = x[(s + batch - hist) * x_stride + c];
            }
        }
        assert!(max_abs_diff(&gpu_q, &cpu_q) < 1e-4);
        assert!(max_abs_diff(&gpu_k, &cpu_k) < 1e-4);
        assert!(max_abs_diff(&gpu_v, &cpu_v) < 1e-4);
        assert!(max_abs_diff(&gpu_st, &cpu_st) < 1e-5);
    }

    // 4. HC register-cached inject+norm (h=2048) & fused hc_up_collapse_q8_1
    {
        let batch = 2usize;
        let hc = 4usize;
        let h = 2048usize;
        let eps = 1e-6f32;
        let streams: Vec<f32> = (0..batch * hc * h)
            .map(|i| ((i as f32) * 0.017).sin() * 0.7)
            .collect();
        let bout: Vec<f32> = (0..batch * h)
            .map(|i| ((i as f32) * 0.023).cos() * 0.3)
            .collect();
        let inj: Vec<f32> = (0..batch * hc)
            .map(|i| ((i as f32) * 0.19).sin() * 0.4)
            .collect();
        let norm_w: Vec<f32> = (0..hc * h)
            .map(|i| 0.8 + 0.25 * ((i as f32) * 0.011).cos())
            .collect();

        let g_st = dev.create_f32(&streams);
        let g_bo = dev.create_f32(&bout);
        let g_in = dev.create_f32(&inj);
        let g_nw = dev.create_f32(&norm_w);
        let g_xn = dev.empty_f32(batch * hc * h);
        let g_qs = dev.empty_u32(batch * hc * (h / 4));
        let g_sc = dev.empty_f32(batch * hc * (h / 32));
        hyperconn::qwen4_hc_inject_and_grouped_rms_norm_q8_1(
            &dev,
            &g_st,
            &g_bo,
            &g_in,
            &g_nw,
            Some(&g_xn),
            Some(&g_qs),
            Some(&g_sc),
            batch,
            hc,
            h,
            eps,
        );
        let gpu_xn = dev.read_f32(&g_xn).unwrap();
        let qs_h = dev.read_u32(&g_qs).unwrap();
        let sc_h = dev.read_f32(&g_sc).unwrap();

        let mut cpu_st = streams.clone();
        let mut cpu_xn = vec![0.0f32; batch * hc * h];
        for r in 0..batch * hc {
            let t = r / hc;
            let s = r % hc;
            let iw = 2.0 / (1.0 + (-inj[r]).exp());
            for c in 0..h {
                cpu_st[r * h + c] += bout[t * h + c] * iw;
            }
            let row = &cpu_st[r * h..(r + 1) * h];
            let inv = 1.0 / (row.iter().map(|v| v * v).sum::<f32>() / (h as f32) + eps).sqrt();
            for c in 0..h {
                cpu_xn[r * h + c] = row[c] * inv * norm_w[s * h + c];
            }
        }
        assert!(
            max_abs_diff(&gpu_xn, &cpu_xn) < 1e-5,
            "hc h=2048 reg-cached norm diff={}",
            max_abs_diff(&gpu_xn, &cpu_xn)
        );
        let mut deq_xn = vec![0.0f32; batch * hc * h];
        for blk in 0..(batch * hc * (h / 32)) {
            let d = sc_h[blk];
            for w in 0..8 {
                let p = qs_h[blk * 8 + w];
                for bi in 0..4 {
                    deq_xn[blk * 32 + w * 4 + bi] =
                        (((p >> (bi * 8)) & 0xFF) as u8 as i8 as f32) * d;
                }
            }
        }
        assert!(
            max_abs_diff(&deq_xn, &cpu_xn) < 2.5e-2,
            "hc h=2048 q8_1 diff={}",
            max_abs_diff(&deq_xn, &cpu_xn)
        );
    }

    if dev.supports_cmma_i8_i32
        && dev.profile.plane_dim == 64
        && dev.profile.family == dubu_core::core::TargetFamily::AmdRdnaUma
    {
        let batch = 68usize;
        let hc = 4usize;
        let h = 256usize;
        let hc_lr = 128usize;
        let rows = hc * h;

        let mut raw = Vec::new();
        for r in 0..rows {
            let vals: Vec<f32> = (0..hc_lr)
                .map(|c| (((r * 13 + c * 7) as f32) * 0.031).sin() * 0.25)
                .collect();
            raw.extend_from_slice(&quantize_q8_0_row(&vals).unwrap());
        }
        let rep = dubu_core::core::repack_q8_0_bytes(&raw, rows, hc_lr, true).unwrap();
        let g_uqs = dev.create_u32_from_vec_u8(rep.qs);
        let g_usc = dev.create_u32_from_vec_u8(rep.scales);

        let lo: Vec<f32> = (0..batch * hc_lr)
            .map(|i| ((i as f32) * 0.019).cos() * 0.5)
            .collect();
        let xn: Vec<f32> = (0..batch * hc * h)
            .map(|i| ((i as f32) * 0.011).sin() * 0.6)
            .collect();
        let g_lo = dev.create_f32(&lo);
        let g_lqs = dev.empty_u32((batch * hc_lr / 4).next_multiple_of(4));
        let g_lsc = dev.empty_f32(batch * (hc_lr / 32));
        gemv::quantize_f32_to_q8_1(&dev, &g_lo, &g_lqs, &g_lsc, batch, hc_lr);
        let g_xn = dev.create_f32(&xn);

        // Reference unfused
        let g_gate_ref = dev.empty_f32(batch * rows);
        gemm::gemm_q8_0_soa_with_prequantized_scratch(
            &dev,
            &g_uqs,
            &g_usc,
            &g_lo,
            &g_gate_ref,
            None,
            Some(&g_lqs),
            Some(&g_lsc),
            batch,
            rows,
            hc_lr,
            rep.qs_row_stride_u32,
            rep.scales_per_row_u32,
        );
        let g_cur_ref = dev.empty_f32(batch * h);
        let g_oqs_ref = dev.empty_u32(batch * (h / 4));
        let g_osc_ref = dev.empty_f32(batch * (h / 32));
        hyperconn::qwen4_hc_collapse_gated_q8_1(
            &dev,
            &g_xn,
            &g_gate_ref,
            Some(&g_cur_ref),
            Some(&g_oqs_ref),
            Some(&g_osc_ref),
            batch,
            hc,
            h,
            true,
        );

        // Fused CMMA HC up + collapse
        let g_cur_fus = dev.empty_f32(batch * h);
        let g_oqs_fus = dev.empty_u32(batch * (h / 4));
        let g_osc_fus = dev.empty_f32(batch * (h / 32));
        gemm::gemm_q8_0_q8_1_hc_up_collapse_q8_1(
            &dev,
            &g_uqs,
            &g_usc,
            &g_lqs,
            &g_lsc,
            &g_xn,
            Some(&g_cur_fus),
            Some(&g_oqs_fus),
            Some(&g_osc_fus),
            batch,
            hc,
            h,
            hc_lr,
            rep.qs_row_stride_u32,
            rep.scales_per_row_u32,
        );

        let ref_cur = dev.read_f32(&g_cur_ref).unwrap();
        let fus_cur = dev.read_f32(&g_cur_fus).unwrap();
        let f32_diff = max_abs_diff(&fus_cur, &ref_cur);
        assert!(f32_diff < 2e-3, "hc_up_collapse f32 diff={f32_diff}");

        let r_qs = dev.read_u32(&g_oqs_ref).unwrap();
        let r_sc = dev.read_f32(&g_osc_ref).unwrap();
        let f_qs = dev.read_u32(&g_oqs_fus).unwrap();
        let f_sc = dev.read_f32(&g_osc_fus).unwrap();
        let deq_vec = |qs: &[u32], sc: &[f32]| -> Vec<f32> {
            let mut out = vec![0.0f32; batch * h];
            for blk in 0..(batch * (h / 32)) {
                let d = sc[blk];
                for w in 0..8 {
                    let p = qs[blk * 8 + w];
                    for bi in 0..4 {
                        out[blk * 32 + w * 4 + bi] =
                            (((p >> (bi * 8)) & 0xFF) as u8 as i8 as f32) * d;
                    }
                }
            }
            out
        };
        let q8_diff = max_abs_diff(&deq_vec(&f_qs, &f_sc), &deq_vec(&r_qs, &r_sc));
        assert!(q8_diff < 2e-2, "hc_up_collapse q8_1 diff={q8_diff}");
    }
}
