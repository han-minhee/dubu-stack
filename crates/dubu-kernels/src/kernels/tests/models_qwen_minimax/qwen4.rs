use super::super::common::*;
use crate::kernels::*;
use dubu_core::core::{DType, dequantize_row, quantize_q8_0_row, repack_q8_0};

#[test]
fn gpu_qwen4_kernels_parity() {
    let dev = test_device();

    // 1. Short-K Q8_0 x Q8_1 GEMV (cols = 256 and 512)
    if dev.supports_f16 {
        for &(rows, cols) in &[(128usize, 256usize), (96usize, 512usize)] {
            let w: Vec<f32> = (0..rows * cols)
                .map(|i| (((i * 17) % 97) as f32 - 48.0) * 0.02)
                .collect();
            let x: Vec<f32> = (0..cols)
                .map(|i| (((i * 13) % 53) as f32 - 26.0) * 0.03)
                .collect();
            let mut raw = Vec::with_capacity(rows * (cols / 32) * 34);
            let mut w_deq = vec![0.0f32; rows * cols];
            for r in 0..rows {
                let qrow = quantize_q8_0_row(&w[r * cols..(r + 1) * cols]).unwrap();
                dequantize_row(DType::Q8_0, &qrow, &mut w_deq[r * cols..(r + 1) * cols]).unwrap();
                raw.extend_from_slice(&qrow);
            }
            let rep = repack_q8_0(&raw, rows, cols).unwrap();
            let g_qs = dev.create_u32(&rep.qs);
            let g_sc = dev.create_u32(&rep.scales);
            let g_x = dev.create_f32(&x);
            let g_xq = dev.empty_u32(cols / 4);
            let g_xs = dev.empty_f32(cols / 32);
            let g_out = dev.empty_f32(rows);
            gemv::quantize_f32_to_q8_1(&dev, &g_x, &g_xq, &g_xs, 1, cols);
            gemv::gemv_q8_0_q8_1_b1(
                &dev,
                &g_qs,
                &g_sc,
                &g_xq,
                &g_xs,
                &g_out,
                rows,
                cols,
                cols / 4,
                rep.scales_per_row_u32,
            );
            let gpu_out = dev.read_f32(&g_out).unwrap();
            let mut cpu_out = vec![0.0f32; rows];
            for r in 0..rows {
                let mut acc = 0.0f32;
                for c in 0..cols {
                    acc += w_deq[r * cols + c] * x[c];
                }
                cpu_out[r] = acc;
            }
            assert!(
                max_abs_diff(&gpu_out, &cpu_out) < 5e-2,
                "shortk gemv cols={cols} diff={}",
                max_abs_diff(&gpu_out, &cpu_out)
            );
        }
    }

    // 2. Register-resident DeltaNet dk=128 (kh = vh % nkh) + conv1d_split_l2norm
    {
        let batch = 3usize;
        let nkh = 4usize;
        let nvh = 8usize;
        let dk = 128usize;
        let dv = 128usize;
        let conv_ch = 2 * nkh * dk + nvh * dv;
        let x_stride = conv_ch + nvh * dv;
        let d_conv = 4usize;
        let eps = 1e-6f32;

        let qkv_gate: Vec<f32> = (0..batch * x_stride)
            .map(|i| ((i as f32) * 0.07).sin() * 0.4)
            .collect();
        let conv_w: Vec<f32> = (0..conv_ch * d_conv)
            .map(|i| ((i as f32) * 0.13).cos() * 0.25)
            .collect();
        let ba: Vec<f32> = (0..batch * 2 * nvh)
            .map(|i| ((i as f32) * 0.19).sin() * 0.3)
            .collect();
        let dt: Vec<f32> = (0..nvh).map(|i| 0.1 * ((i % 3) as f32)).collect();
        let sa: Vec<f32> = (0..nvh).map(|i| -0.05 * ((i % 4 + 1) as f32)).collect();
        let ssm_nw: Vec<f32> = (0..dv).map(|i| 0.9 + 0.01 * (i as f32)).collect();

        let g_qkvg = dev.create_f32(&qkv_gate);
        let g_cs = dev.zeros_f32((d_conv - 1) * conv_ch);
        let g_cw = dev.create_f32(&conv_w);
        let g_q = dev.empty_f32(batch * nkh * dk);
        let g_k = dev.empty_f32(batch * nkh * dk);
        let g_v = dev.empty_f32(batch * nvh * dv);
        let g_ba = dev.create_f32(&ba);
        let g_dt = dev.create_f32(&dt);
        let g_sa = dev.create_f32(&sa);
        let g_ss = dev.zeros_f32(nvh * dk * dv);
        let g_dno = dev.empty_f32(batch * nvh * dv);
        let g_snw = dev.create_f32(&ssm_nw);
        let g_gn_out = dev.empty_f32(batch * nvh * dv);
        let g_gn_qs = dev.empty_u32(batch * (nvh * dv / 4).next_multiple_of(4));
        let g_gn_sc = dev.empty_f32(batch * nvh * (dv / 32));

        deltanet::deltanet_conv1d_split_l2norm(
            &dev, &g_qkvg, &g_cs, &g_cw, &g_q, &g_k, &g_v, batch, x_stride, nkh, nvh, dk, dv,
            d_conv, eps,
        );
        let q_scale = 1.0f32 / (dk as f32).sqrt();
        if dev.profile.plane_dim == 64 {
            deltanet::gated_delta_rule_step_fused_gates(
                &dev, &g_q, &g_k, &g_v, &g_ba, &g_dt, &g_sa, &g_ss, &g_dno, batch, nkh, nvh, dk,
                dv, q_scale,
            );
        } else {
            let beta: Vec<f32> = (0..batch * nvh)
                .map(|idx| {
                    let t = idx / nvh;
                    let vh = idx % nvh;
                    1.0 / (1.0 + (-ba[t * 2 * nvh + vh]).exp())
                })
                .collect();
            let g: Vec<f32> = (0..batch * nvh)
                .map(|idx| {
                    let t = idx / nvh;
                    let vh = idx % nvh;
                    let x = ba[t * 2 * nvh + nvh + vh] + dt[vh];
                    let sp = x.max(0.0) + (1.0 + (-x.abs()).exp()).ln();
                    sp * sa[vh]
                })
                .collect();
            let gb = dev.create_f32(&beta);
            let gg = dev.create_f32(&g);
            deltanet::gated_delta_rule_step(
                &dev, &g_q, &g_k, &g_v, &gb, &gg, &g_ss, &g_dno, batch, nkh, nvh, dk, dv, q_scale,
            );
        }
        norm::gated_rms_norm_sigmoid_q8_1(
            &dev,
            &g_dno,
            &g_snw,
            &g_qkvg,
            &g_gn_qs,
            &g_gn_sc,
            Some(&g_gn_out),
            batch,
            nvh,
            dv,
            conv_ch,
            x_stride,
            eps,
        );
        let gpu_gn = dev.read_f32(&g_gn_out).unwrap();

        // CPU reference (vh % nkh, sigmoid gate)
        let mut conv_out = vec![0.0f32; batch * conv_ch];
        for t in 0..batch {
            for c in 0..conv_ch {
                let mut acc = 0.0f32;
                for k in 0..d_conv {
                    let lag = d_conv - 1 - k;
                    let xv = if t >= lag {
                        qkv_gate[(t - lag) * x_stride + c]
                    } else {
                        0.0
                    };
                    acc += xv * conv_w[c * d_conv + k];
                }
                conv_out[t * conv_ch + c] = acc / (1.0 + (-acc).exp());
            }
        }
        let mut state = vec![0.0f32; nvh * dk * dv];
        let mut cpu_gn = vec![0.0f32; batch * nvh * dv];
        for t in 0..batch {
            let row = &conv_out[t * conv_ch..(t + 1) * conv_ch];
            let mut qt = vec![0.0f32; nkh * dk];
            let mut kt = vec![0.0f32; nkh * dk];
            for kh in 0..nkh {
                let qh = &row[kh * dk..(kh + 1) * dk];
                let invq = 1.0 / (qh.iter().map(|v| v * v).sum::<f32>() + eps).sqrt();
                for i in 0..dk {
                    qt[kh * dk + i] = qh[i] * invq;
                }
                let ksl = &row[nkh * dk + kh * dk..nkh * dk + (kh + 1) * dk];
                let invk = 1.0 / (ksl.iter().map(|v| v * v).sum::<f32>() + eps).sqrt();
                for i in 0..dk {
                    kt[kh * dk + i] = ksl[i] * invk;
                }
            }
            let vt = &row[2 * nkh * dk..];
            for vh in 0..nvh {
                let kh = vh % nkh;
                let b_v = 1.0 / (1.0 + (-ba[t * 2 * nvh + vh]).exp());
                let a_in = ba[t * 2 * nvh + nvh + vh] + dt[vh];
                let sp = a_in.max(0.0) + (1.0 + (-a_in.abs()).exp()).ln();
                let decay = (sp * sa[vh]).exp();
                let mut dno = vec![0.0f32; dv];
                for j in 0..dv {
                    let sb = (vh * dv + j) * dk;
                    let mut pred = 0.0f32;
                    for i in 0..dk {
                        state[sb + i] *= decay;
                        pred += state[sb + i] * kt[kh * dk + i];
                    }
                    let delta = b_v * (vt[vh * dv + j] - pred);
                    let mut y = 0.0f32;
                    for i in 0..dk {
                        state[sb + i] += kt[kh * dk + i] * delta;
                        y += state[sb + i] * (qt[kh * dk + i] * q_scale);
                    }
                    dno[j] = y;
                }
                let inv_r =
                    1.0 / (dno.iter().map(|v| v * v).sum::<f32>() / (dv as f32) + eps).sqrt();
                for j in 0..dv {
                    let zv = qkv_gate[t * x_stride + conv_ch + vh * dv + j];
                    let sig_z = 1.0 / (1.0 + (-zv).exp());
                    cpu_gn[(t * nvh + vh) * dv + j] = dno[j] * inv_r * ssm_nw[j] * sig_z;
                }
            }
        }
        assert!(
            max_abs_diff(&gpu_gn, &cpu_gn) < 2e-4,
            "qwen4 deltanet+gated_norm diff={}",
            max_abs_diff(&gpu_gn, &cpu_gn)
        );
    }

    // 3. GPU MoE Q8_0 direct (batch=1) and bucket-sorted grouped (batch=20)
    if dev.supports_f16 {
        for &(h, d_ff) in &[(128usize, 64usize), (256usize, 512usize)] {
            let n_exp = 8usize;
            let k_used = 3usize;

            let pack_exp = |rows_exp: usize, cols: usize, seed: f32| {
                let mut raw = Vec::new();
                let mut deq = vec![0.0f32; n_exp * rows_exp * cols];
                for er in 0..n_exp * rows_exp {
                    let vals: Vec<f32> = (0..cols)
                        .map(|c| (((er * 31 + c * 7) as f32) * seed).sin() * 0.25)
                        .collect();
                    let qr = quantize_q8_0_row(&vals).unwrap();
                    dequantize_row(DType::Q8_0, &qr, &mut deq[er * cols..(er + 1) * cols]).unwrap();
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
                let g_qs = dev.create_u32_from_vec_u8(rep.qs);
                let g_sc = dev.create_u32_from_vec_u8(rep.scales);
                (
                    g_qs,
                    g_sc,
                    rep.qs_row_stride_u32,
                    rep.scales_per_row_u32,
                    deq,
                )
            };

            let (g_qs, g_sc, gu_qstride, gu_sstride, gate_deq) = pack_exp(d_ff, h, 0.11);
            let (u_qs, u_sc, _, _, up_deq) = pack_exp(d_ff, h, 0.17);
            let (d_qs, d_sc, dn_qstride, dn_sstride, down_deq) = pack_exp(h, d_ff, 0.23);

            for &batch in &[1usize, 20usize, 48usize] {
                let x: Vec<f32> = (0..batch * h)
                    .map(|i| ((i as f32) * 0.09).cos() * 0.6)
                    .collect();
                let logits: Vec<f32> = (0..batch * n_exp)
                    .map(|i| ((i as f32) * 0.37).sin() * 2.0)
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
                let g_out = dev.empty_f32(batch * h);

                if batch <= 16 {
                    moe::moe_forward_q8_0_direct(
                        &dev, &g_qs, &g_sc, &u_qs, &u_sc, &d_qs, &d_sc, &g_xq, &g_xs, &g_ti, &g_tw,
                        &g_act_qs, &g_act_sc, None, &g_out, batch, h, d_ff, k_used, gu_qstride,
                        gu_sstride, dn_qstride, dn_sstride,
                    );
                } else {
                    let g_off = dev.empty_u32(n_exp + 1);
                    let g_st = dev.empty_u32(batch * k_used);
                    let g_sw = dev.empty_f32(batch * k_used);
                    let g_sts = dev.empty_u32(batch * k_used);
                    let g_gxq = dev.empty_u32((batch * k_used * (h / 4)).next_multiple_of(4));
                    let g_gxs = dev.empty_f32(batch * k_used * (h / 32));
                    let g_go = dev.empty_f32(batch * k_used * h);
                    moe::moe_forward_q8_0_grouped(
                        &dev, &g_qs, &g_sc, &u_qs, &u_sc, &d_qs, &d_sc, &g_xq, &g_xs, &g_ti, &g_tw,
                        &g_off, &g_st, &g_sw, &g_sts, &g_gxq, &g_gxs, &g_act_qs, &g_act_sc, &g_go,
                        None, &g_out, batch, n_exp, h, d_ff, k_used, gu_qstride, gu_sstride,
                        dn_qstride, dn_sstride,
                    );
                }
                let gpu_out = dev.read_f32(&g_out).unwrap();

                let mut cpu_out = vec![0.0f32; batch * h];
                for t in 0..batch {
                    let row_l = &logits[t * n_exp..(t + 1) * n_exp];
                    let mx = row_l.iter().copied().fold(f32::NEG_INFINITY, f32::max);
                    let exps: Vec<f32> = row_l.iter().map(|&v| (v - mx).exp()).collect();
                    let sm: f32 = exps.iter().sum();
                    let probs: Vec<f32> = exps.iter().map(|&e| e / sm).collect();
                    let mut scored: Vec<(usize, f32)> = probs.iter().copied().enumerate().collect();
                    scored.sort_by(|a, b| b.1.total_cmp(&a.1).then_with(|| a.0.cmp(&b.0)));
                    let wsum: f32 = scored[..k_used].iter().map(|&(_, w)| w).sum();
                    for &(ex, w) in &scored[..k_used] {
                        let ew = w / wsum;
                        let mut act = vec![0.0f32; d_ff];
                        for r in 0..d_ff {
                            let mut sg = 0.0f32;
                            let mut su = 0.0f32;
                            for c in 0..h {
                                let xv = x[t * h + c];
                                sg += gate_deq[(ex * d_ff + r) * h + c] * xv;
                                su += up_deq[(ex * d_ff + r) * h + c] * xv;
                            }
                            act[r] = (sg / (1.0 + (-sg).exp())) * su;
                        }
                        for r in 0..h {
                            let mut acc = 0.0f32;
                            for c in 0..d_ff {
                                acc += down_deq[(ex * h + r) * d_ff + c] * act[c];
                            }
                            cpu_out[t * h + r] += ew * acc;
                        }
                    }
                }
                assert!(
                    max_abs_diff(&gpu_out, &cpu_out) < 5e-2,
                    "gpu moe batch={batch} diff={}",
                    max_abs_diff(&gpu_out, &cpu_out)
                );
            }

            // SiTU (`act_kind=2`) Q8_0 SoA MoE parity for direct (`batch=2`) and grouped (`batch=20`) paths.
            let situ_beta = 1.5f32;
            let situ_linear_beta = 0.25f32;
            for &batch in &[2usize, 20usize] {
                let x: Vec<f32> = (0..batch * h)
                    .map(|i| ((i as f32) * 0.09).cos() * 0.6)
                    .collect();
                let logits: Vec<f32> = (0..batch * n_exp)
                    .map(|i| ((i as f32) * 0.37).sin() * 2.0)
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
                let g_out = dev.empty_f32(batch * h);

                if batch <= 16 {
                    moe::moe_forward_q8_0_direct_act(
                        &dev,
                        &g_qs,
                        &g_sc,
                        &u_qs,
                        &u_sc,
                        &d_qs,
                        &d_sc,
                        &g_xq,
                        &g_xs,
                        &g_ti,
                        &g_tw,
                        &g_act_qs,
                        &g_act_sc,
                        None,
                        &g_out,
                        batch,
                        h,
                        d_ff,
                        k_used,
                        gu_qstride,
                        gu_sstride,
                        dn_qstride,
                        dn_sstride,
                        2,
                        situ_beta,
                        situ_linear_beta,
                    );
                } else {
                    let g_off = dev.empty_u32(n_exp + 1);
                    let g_st = dev.empty_u32(batch * k_used);
                    let g_sw = dev.empty_f32(batch * k_used);
                    let g_sts = dev.empty_u32(batch * k_used);
                    let g_gxq = dev.empty_u32((batch * k_used * (h / 4)).next_multiple_of(4));
                    let g_gxs = dev.empty_f32(batch * k_used * (h / 32));
                    let g_go = dev.empty_f32(batch * k_used * h);
                    moe::moe_forward_q8_0_grouped_act(
                        &dev,
                        &g_qs,
                        &g_sc,
                        &u_qs,
                        &u_sc,
                        &d_qs,
                        &d_sc,
                        &g_xq,
                        &g_xs,
                        &g_ti,
                        &g_tw,
                        &g_off,
                        &g_st,
                        &g_sw,
                        &g_sts,
                        &g_gxq,
                        &g_gxs,
                        &g_act_qs,
                        &g_act_sc,
                        &g_go,
                        None,
                        &g_out,
                        batch,
                        n_exp,
                        h,
                        d_ff,
                        k_used,
                        gu_qstride,
                        gu_sstride,
                        dn_qstride,
                        dn_sstride,
                        2,
                        situ_beta,
                        situ_linear_beta,
                    );
                }
                let gpu_out = dev.read_f32(&g_out).unwrap();

                let mut cpu_out = vec![0.0f32; batch * h];
                for t in 0..batch {
                    let row_l = &logits[t * n_exp..(t + 1) * n_exp];
                    let mx = row_l.iter().copied().fold(f32::NEG_INFINITY, f32::max);
                    let exps: Vec<f32> = row_l.iter().map(|&v| (v - mx).exp()).collect();
                    let sm: f32 = exps.iter().sum();
                    let probs: Vec<f32> = exps.iter().map(|&e| e / sm).collect();
                    let mut scored: Vec<(usize, f32)> = probs.iter().copied().enumerate().collect();
                    scored.sort_by(|a, b| b.1.total_cmp(&a.1).then_with(|| a.0.cmp(&b.0)));
                    let wsum: f32 = scored[..k_used].iter().map(|&(_, w)| w).sum();
                    for &(ex, w) in &scored[..k_used] {
                        let ew = w / wsum;
                        let mut act = vec![0.0f32; d_ff];
                        for r in 0..d_ff {
                            let mut sg = 0.0f32;
                            let mut su = 0.0f32;
                            for c in 0..h {
                                let xv = x[t * h + c];
                                sg += gate_deq[(ex * d_ff + r) * h + c] * xv;
                                su += up_deq[(ex * d_ff + r) * h + c] * xv;
                            }
                            let sig = 1.0f32 / (1.0f32 + (-sg).exp());
                            let gated = (situ_beta * (sg / situ_beta).tanh()) * sig;
                            let lin = situ_linear_beta * (su / situ_linear_beta).tanh();
                            act[r] = gated * lin;
                        }
                        for r in 0..h {
                            let mut acc = 0.0f32;
                            for c in 0..d_ff {
                                acc += down_deq[(ex * h + r) * d_ff + c] * act[c];
                            }
                            cpu_out[t * h + r] += ew * acc;
                        }
                    }
                }
                assert!(
                    max_abs_diff(&gpu_out, &cpu_out) < 5e-2,
                    "gpu moe situ batch={batch} diff={}",
                    max_abs_diff(&gpu_out, &cpu_out)
                );
            }
        }
    }

    // 4. Qwen4 HC kernels + GPU MoE F32 + QSA rope split
    {
        let batch = 2usize;
        let hc = 4usize;
        let h = 64usize;
        let eps = 1e-6f32;
        let streams: Vec<f32> = (0..batch * hc * h)
            .map(|i| ((i as f32) * 0.13).sin())
            .collect();
        let norm_w: Vec<f32> = (0..hc * h)
            .map(|i| 0.8 + 0.3 * ((i as f32) * 0.05).cos())
            .collect();
        let gate: Vec<f32> = (0..batch * hc * h)
            .map(|i| ((i as f32) * 0.19).cos() * 0.5)
            .collect();
        let inj: Vec<f32> = (0..batch * hc)
            .map(|i| ((i as f32) * 0.27).sin() * 0.4)
            .collect();
        let bout: Vec<f32> = (0..batch * h)
            .map(|i| ((i as f32) * 0.11).sin() * 0.3)
            .collect();

        let g_st = dev.create_f32(&streams);
        let g_nw = dev.create_f32(&norm_w);
        let g_xn = dev.empty_f32(batch * hc * h);
        let g_gate = dev.create_f32(&gate);
        let g_cur = dev.empty_f32(batch * h);
        let g_inj = dev.create_f32(&inj);
        let g_bout = dev.create_f32(&bout);
        let g_xn2 = dev.empty_f32(batch * hc * h);

        hyperconn::grouped_rms_norm_q8_1(
            &dev,
            &g_st,
            &g_nw,
            Some(&g_xn),
            None,
            None,
            batch,
            hc,
            h,
            eps,
        );
        hyperconn::qwen4_hc_collapse_gated_q8_1(
            &dev,
            &g_xn,
            &g_gate,
            Some(&g_cur),
            None,
            None,
            batch,
            hc,
            h,
            true,
        );
        hyperconn::qwen4_hc_inject_and_grouped_rms_norm_q8_1(
            &dev,
            &g_st,
            &g_bout,
            &g_inj,
            &g_nw,
            Some(&g_xn2),
            None,
            None,
            batch,
            hc,
            h,
            eps,
        );
        let gpu_cur = dev.read_f32(&g_cur).unwrap();
        let gpu_xn2 = dev.read_f32(&g_xn2).unwrap();

        let mut cpu_xn = vec![0.0f32; batch * hc * h];
        for r in 0..batch * hc {
            let s = r % hc;
            let row = &streams[r * h..(r + 1) * h];
            let inv = 1.0 / (row.iter().map(|v| v * v).sum::<f32>() / (h as f32) + eps).sqrt();
            for c in 0..h {
                cpu_xn[r * h + c] = row[c] * inv * norm_w[s * h + c];
            }
        }
        let mut cpu_cur = vec![0.0f32; batch * h];
        for t in 0..batch {
            for c in 0..h {
                let mut acc = 0.0f32;
                for s in 0..hc {
                    let g = gate[(t * hc + s) * h + c];
                    let sig = 1.0 / (1.0 + (-g).exp());
                    acc += cpu_xn[(t * hc + s) * h + c] * sig;
                }
                cpu_cur[t * h + c] = acc / (hc as f32);
            }
        }
        assert!(
            max_abs_diff(&gpu_cur, &cpu_cur) < 1e-5,
            "hc collapse diff={}",
            max_abs_diff(&gpu_cur, &cpu_cur)
        );

        let mut cpu_st = streams.clone();
        let mut cpu_xn2 = vec![0.0f32; batch * hc * h];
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
                cpu_xn2[r * h + c] = row[c] * inv * norm_w[s * h + c];
            }
        }
        assert!(
            max_abs_diff(&gpu_xn2, &cpu_xn2) < 1e-5,
            "hc inject+norm diff={}",
            max_abs_diff(&gpu_xn2, &cpu_xn2)
        );
    }
}
