#[allow(unused_imports)]
use super::common::*;
use crate::*;
use dubu_core::{DType, dequantize_row, quantize_q8_0_row, repack_q8_0};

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
                let rep = dubu_core::repack::repack_q8_0_multi_into(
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

#[test]
fn gpu_step4_minimax_kernels_parity() {
    let dev = test_device();

    // 1. Batched BF16 and U_PROG24 prefill GEMMs (batch=6 > 4)
    let batch = 6usize;
    let rows = 68usize; // tests Row-Quad partial last quad (68 = 17*4; also try non-mult-of-4 via 66)
    let rows_odd = 66usize;
    let cols = 128usize;

    let mk_w = |r: usize, c: usize, seed: usize| -> Vec<f32> {
        (0..r * c)
            .map(|i| (((i * seed + 7) % 101) as f32 - 50.0) * 0.015)
            .collect()
    };
    let x: Vec<f32> = (0..batch * cols)
        .map(|i| (((i * 19 + 3) % 73) as f32 - 36.0) * 0.02)
        .collect();
    let g_x = dev.create_f32(&x);
    let g_x_rot = dev.empty_f32(batch * cols);
    uma_quant_kernels::fwht_rows_block32(&dev, &g_x, &g_x_rot, batch * cols);

    // Compare FWHT rows parity against CPU
    let gpu_x_rot = dev.read_f32(&g_x_rot).unwrap();
    let mut cpu_x_rot = x.clone();
    dubu_core::fwht_blocks32(&mut cpu_x_rot).unwrap();
    assert!(max_abs_diff(&gpu_x_rot, &cpu_x_rot) < 1e-4);

    // 1a. BF16 packed GEMM (non-multiple-of-4 rows=66)
    let w_bf = mk_w(rows_odd, cols, 13);
    let mut bf_words = Vec::with_capacity(rows_odd * cols / 2);
    let mut w_bf_rec = Vec::with_capacity(rows_odd * cols);
    for pair in w_bf.as_chunks::<2>().0 {
        let b0 = half::bf16::from_f32(pair[0]);
        let b1 = half::bf16::from_f32(pair[1]);
        bf_words.push((b0.to_bits() as u32) | ((b1.to_bits() as u32) << 16));
        w_bf_rec.push(b0.to_f32());
        w_bf_rec.push(b1.to_f32());
    }
    let g_wbf = dev.create_u32(&bf_words);
    let g_obf = dev.empty_f32(batch * rows_odd);
    uma_quant_kernels::gemm_bf16(&dev, &g_wbf, &g_x, &g_obf, batch, rows_odd, cols);
    let gpu_obf = dev.read_f32(&g_obf).unwrap();
    let cpu_obf = dubu_core::cpu_matvec_f32(&w_bf_rec, &x, rows_odd, cols, batch);
    assert!(
        max_abs_diff(&gpu_obf, &cpu_obf) < 5e-4,
        "gemm_bf16 mismatch"
    );

    // 1b. embedding_bf16_sharded
    let g_toks = dev.create_u32(&[1u32, 33u32, 66u32]); // rank 1 owns [33..66) -> only 33 nonzero!
    let g_emb_out = dev.empty_f32(3 * cols);
    embedding::embedding_bf16_sharded(&dev, &g_wbf, &g_toks, &g_emb_out, 3, cols, 33, 33);
    let emb_out = dev.read_f32(&g_emb_out).unwrap();
    assert!(emb_out[..cols].iter().all(|&v| v == 0.0));
    assert!(max_abs_diff(&emb_out[cols..2 * cols], &w_bf_rec[0..cols]) < 1e-5);
    assert!(emb_out[2 * cols..3 * cols].iter().all(|&v| v == 0.0));

    // 1c. U_PROG24_full GEMM (batch=6 > MAX_VERIFY_BATCH)
    let w_up = mk_w(rows, cols, 23);
    let rep_up = dubu_core::quantize_uprog24(&w_up, rows, cols).unwrap();
    let mut deq_up = vec![0.0f32; rows * cols];
    for r in 0..rows {
        dubu_core::dequantize_uprog24_row(&rep_up, r, &mut deq_up[r * cols..(r + 1) * cols], false)
            .unwrap();
    }
    let g_up_hi = dev.create_u32(&rep_up.plane_hi);
    let g_up_lo = dev.create_u32(&rep_up.plane_lo);
    let g_up_sc = dev.create_u32(&rep_up.scales);
    let g_oup = dev.empty_f32(batch * rows);
    uma_quant_kernels::gemm_uprog24_full(
        &dev, &g_up_hi, &g_up_lo, &g_up_sc, &g_x_rot, &g_oup, batch, rows, cols,
    );
    let gpu_oup = dev.read_f32(&g_oup).unwrap();
    let cpu_oup = dubu_core::cpu_matvec_f32(&deq_up, &x, rows, cols, batch);
    assert!(
        max_abs_diff(&gpu_oup, &cpu_oup) < 5e-4,
        "gemm_uprog24_full mismatch"
    );

    // 2. fused_add_rms_norm_fwht parity
    let res_in: Vec<f32> = (0..batch * cols).map(|i| (i as f32 * 0.03).sin()).collect();
    let delta: Vec<f32> = (0..batch * cols).map(|i| (i as f32 * 0.05).cos()).collect();
    let norm_w: Vec<f32> = (0..cols).map(|i| 0.8 + (i as f32) * 0.002).collect();
    let g_res = dev.create_f32(&res_in);
    let g_del = dev.create_f32(&delta);
    let g_nw = dev.create_f32(&norm_w);
    let g_nrm = dev.empty_f32(batch * cols);
    let g_nrm_fwht = dev.empty_f32(batch * cols);
    norm::fused_add_rms_norm_fwht(
        &dev,
        &g_res,
        &g_del,
        &g_nw,
        &g_nrm,
        &g_nrm_fwht,
        batch,
        cols,
        1e-6,
    );
    let cpu_res: Vec<f32> = res_in.iter().zip(&delta).map(|(a, b)| a + b).collect();
    let mut cpu_nrm = vec![0.0f32; batch * cols];
    for t in 0..batch {
        let s = &cpu_res[t * cols..(t + 1) * cols];
        let ss: f32 = s.iter().map(|v| v * v).sum::<f32>() / cols as f32;
        let inv = 1.0 / (ss + 1e-6).sqrt();
        for c in 0..cols {
            cpu_nrm[t * cols + c] = s[c] * inv * norm_w[c];
        }
    }
    let mut cpu_nrm_fwht = cpu_nrm.clone();
    dubu_core::fwht_blocks32(&mut cpu_nrm_fwht).unwrap();
    assert!(max_abs_diff(&dev.read_f32(&g_nrm).unwrap(), &cpu_nrm) < 1e-4);
    assert!(max_abs_diff(&dev.read_f32(&g_nrm_fwht).unwrap(), &cpu_nrm_fwht) < 1e-4);

    // 3. End-to-end MiniMax Attention + MSA Q4H Parity:
    // fused_rope_fwht_kv_q4h_write + fused_msa_ik_norm_rope_q4h_write +
    // msa_score_blocks_q4h + msa_topk_blocks_gpu + sparse_flash_attention_kv_q4h_split
    let nh = 4usize;
    let nkv = 2usize;
    let hd = 64usize;
    let rot_dim = 32usize;
    let seq_len = 8usize;
    let msa_bs = 4usize;
    let n_msa_blk = seq_len / msa_bs; // 2 blocks
    let k_sel = 2usize;
    let kv_bs = 4usize;
    let row_stride_u32 = 9usize; // 64/32=2 subblocks -> 1 scale word + 8 q words = 9 u32
    let ik_dim = 64usize;
    let ik_heads = 2usize;

    let q_in: Vec<f32> = (0..seq_len * nh * hd)
        .map(|i| ((i as f32) * 0.07).sin() * 0.6)
        .collect();
    let k_in: Vec<f32> = (0..seq_len * nkv * hd)
        .map(|i| ((i as f32) * 0.11).cos() * 0.6)
        .collect();
    let v_in: Vec<f32> = (0..seq_len * nkv * hd)
        .map(|i| ((i as f32) * 0.13).sin() * 0.5)
        .collect();
    let qn_w = vec![1.1f32; hd];
    let kn_w = vec![0.9f32; hd];
    let bt: Vec<u32> = vec![0, 1];

    let g_qi = dev.create_f32(&q_in);
    let g_ki = dev.create_f32(&k_in);
    let g_vi = dev.create_f32(&v_in);
    let g_qnw = dev.create_f32(&qn_w);
    let g_knw = dev.create_f32(&kn_w);
    let g_qo_rot = dev.empty_f32(seq_len * nh * hd);
    let g_bt = dev.create_u32(&bt);
    let g_kc = dev.empty_u32(bt.len() * kv_bs * nkv * row_stride_u32);
    let g_vc = dev.empty_u32(bt.len() * kv_bs * nkv * row_stride_u32);

    rope::fused_rope_fwht_kv_q4h_write(
        &dev,
        &g_qi,
        &g_ki,
        &g_vi,
        Some(&g_qnw),
        Some(&g_knw),
        &g_qo_rot,
        &g_bt,
        &g_kc,
        &g_vc,
        0,
        seq_len,
        nh,
        nkv,
        hd,
        rot_dim,
        kv_bs,
        row_stride_u32,
        10_000.0,
        1e-6,
        true,
    );

    let iq_in: Vec<f32> = (0..seq_len * ik_heads * ik_dim)
        .map(|i| ((i as f32) * 0.09).sin())
        .collect();
    let ik_in: Vec<f32> = (0..seq_len * ik_dim)
        .map(|i| ((i as f32) * 0.17).cos())
        .collect();
    let g_iqi = dev.create_f32(&iq_in);
    let g_iki = dev.create_f32(&ik_in);
    let g_iqo_rot = dev.empty_f32(seq_len * ik_heads * ik_dim);
    let g_ikc = dev.empty_u32(bt.len() * kv_bs * row_stride_u32);
    rope::fused_msa_ik_norm_rope_q4h_write(
        &dev,
        &g_iqi,
        &g_iki,
        &g_qnw,
        &g_knw,
        &g_iqo_rot,
        &g_bt,
        &g_ikc,
        0,
        seq_len,
        ik_heads,
        ik_dim,
        rot_dim,
        kv_bs,
        row_stride_u32,
        10_000.0,
        1e-6,
        true,
    );

    let g_scores = dev.empty_f32(seq_len * nkv * n_msa_blk);
    indexer::msa_score_blocks_q4h(
        &dev,
        &g_iqo_rot,
        &g_bt,
        &g_ikc,
        &g_scores,
        seq_len,
        0,
        ik_heads,
        0,
        nkv,
        ik_dim,
        kv_bs,
        row_stride_u32,
        msa_bs,
        n_msa_blk,
        1,
    );
    let g_sel = dev.empty_u32(seq_len * nkv * k_sel);
    indexer::msa_topk_blocks_gpu(&dev, &g_scores, &g_sel, seq_len, nkv, n_msa_blk, k_sel);

    let scale = 1.0f32 / (hd as f32).sqrt();
    let g_pout = dev.empty_f32(seq_len * nh * 2 * hd);
    let g_pml = dev.empty_f32(seq_len * nh * 4);
    let g_aout_rot = dev.empty_f32(seq_len * nh * hd);
    uma_quant_kernels::sparse_flash_attention_kv_q4h_split(
        &dev,
        &g_qo_rot,
        &g_sel,
        &g_bt,
        &g_kc,
        &g_vc,
        &g_pout,
        &g_pml,
        &g_aout_rot,
        seq_len,
        0,
        nh,
        nkv,
        hd,
        kv_bs,
        msa_bs,
        k_sel,
        row_stride_u32,
        scale,
        2,
    );
    // Compare against dense flash_attention_kv_q4h_split on full seq (since k_sel covers all 2 blocks!)
    let g_aout_dense = dev.empty_f32(seq_len * nh * hd);
    uma_quant_kernels::flash_attention_kv_q4h_split(
        &dev,
        &g_qo_rot,
        &g_bt,
        &g_kc,
        &g_vc,
        &g_pout,
        &g_pml,
        &g_aout_dense,
        seq_len,
        0,
        nh,
        nkv,
        hd,
        kv_bs,
        row_stride_u32,
        scale,
        2,
    );
    let sparse_v = dev.read_f32(&g_aout_rot).unwrap();
    let dense_v = dev.read_f32(&g_aout_dense).unwrap();
    assert!(
        max_abs_diff(&sparse_v, &dense_v) < 1e-4,
        "sparse_flash_attention_kv_q4h_split vs dense mismatch"
    );

    // 4. moe_topk_sigmoid_bias + moe_forward_u3_tmac_64 + moe_forward_u2_tmac parity
    let m_batch = 2usize;
    let m_exp = 8usize;
    let m_k = 3usize;
    let m_h = 64usize;
    let m_dff = 64usize;
    let logits: Vec<f32> = (0..m_batch * m_exp)
        .map(|i| (i as f32 * 0.4).sin())
        .collect();
    let bias: Vec<f32> = (0..m_exp).map(|i| (i as f32 - 3.5) * 0.05).collect();
    let g_log = dev.create_f32(&logits);
    let g_bias = dev.create_f32(&bias);
    let g_tidx = dev.empty_u32(m_batch * m_k);
    let g_tw = dev.empty_f32(m_batch * m_k);
    moe::moe_topk_sigmoid_bias(
        &dev,
        &g_log,
        Some(&g_bias),
        &g_tidx,
        &g_tw,
        m_batch,
        m_exp,
        m_k,
        true,
        2.0,
    );
    let gpu_tidx = dev.read_u32(&g_tidx).unwrap();
    let gpu_tw = dev.read_f32(&g_tw).unwrap();

    // CPU reference sigmoid + bias gating
    let mut cpu_idx = vec![0u32; m_batch * m_k];
    let mut cpu_w = vec![0.0f32; m_batch * m_k];
    for t in 0..m_batch {
        let probs: Vec<f32> = (0..m_exp)
            .map(|e| 1.0 / (1.0 + (-logits[t * m_exp + e]).exp()))
            .collect();
        let mut scored: Vec<(usize, f32)> = (0..m_exp).map(|e| (e, probs[e] + bias[e])).collect();
        scored.sort_by(|a, b| b.1.total_cmp(&a.1).then_with(|| a.0.cmp(&b.0)));
        scored.truncate(m_k);
        let sum_p: f32 = scored.iter().map(|&(e, _)| probs[e]).sum();
        for s in 0..m_k {
            let e = scored[s].0;
            cpu_idx[t * m_k + s] = e as u32;
            cpu_w[t * m_k + s] = probs[e] * (2.0 / sum_p);
        }
    }
    assert_eq!(gpu_tidx, cpu_idx);
    assert!(max_abs_diff(&gpu_tw, &cpu_w) < 1e-5);

    // Verify gemm_uprog24_full parity at batch = 1 (vec4 GEMV), batch = 70 (WMMA tile32_k64),
    // and batch = 512, 512x128 (WMMA tile64_k64, wgs_64 = 64).
    let up_rows = 128usize;
    let up_cols = 256usize;
    let w_up = mk_w(up_rows, up_cols, 77);
    let rep_up = dubu_core::quantize_uprog24(&w_up, up_rows, up_cols).unwrap();
    let mut deq_up = vec![0.0f32; up_rows * up_cols];
    for r in 0..up_rows {
        dubu_core::dequantize_uprog24_row(
            &rep_up,
            r,
            &mut deq_up[r * up_cols..(r + 1) * up_cols],
            false,
        )
        .unwrap();
    }
    let g_hi = dev.create_u32(&rep_up.plane_hi);
    let g_lo = dev.create_u32(&rep_up.plane_lo);
    let g_sc = dev.create_u32(&rep_up.scales);
    for &ubatch in &[1usize, 70usize] {
        let ux: Vec<f32> = (0..ubatch * up_cols)
            .map(|i| (i as f32 * 0.041).sin())
            .collect();
        let g_ux = dev.create_f32(&ux);
        let g_ux_rot = dev.empty_f32(ubatch * up_cols);
        uma_quant_kernels::fwht_rows_block32(&dev, &g_ux, &g_ux_rot, ubatch * up_cols);
        let g_uout = dev.empty_f32(ubatch * up_rows);
        uma_quant_kernels::gemm_uprog24_full(
            &dev, &g_hi, &g_lo, &g_sc, &g_ux_rot, &g_uout, ubatch, up_rows, up_cols,
        );
        let got = dev.read_f32(&g_uout).unwrap();
        let cpu = dubu_core::cpu_matvec_f32(&deq_up, &ux, up_rows, up_cols, ubatch);
        let mad = max_abs_diff(&got, &cpu);
        let mut dot = 0.0f64;
        let mut na = 0.0f64;
        let mut nb = 0.0f64;
        for (&g, &a) in got.iter().zip(cpu.iter()) {
            dot += (g as f64) * (a as f64);
            na += (g as f64) * (g as f64);
            nb += (a as f64) * (a as f64);
        }
        let cos = if na > 0.0 && nb > 0.0 {
            dot / (na.sqrt() * nb.sqrt())
        } else {
            1.0
        };
        assert!(
            mad < 2e-2 && cos > 0.999,
            "gemm_uprog24_full batch={ubatch} mismatch: mad={mad}, cos={cos}"
        );
    }
    {
        let t64_rows = 512usize;
        let t64_cols = 128usize;
        let t64_batch = 512usize;
        let w_t64 = mk_w(t64_rows, t64_cols, 83);
        let rep_t64 = dubu_core::quantize_uprog24(&w_t64, t64_rows, t64_cols).unwrap();
        let mut deq_t64 = vec![0.0f32; t64_rows * t64_cols];
        for r in 0..t64_rows {
            dubu_core::dequantize_uprog24_row(
                &rep_t64,
                r,
                &mut deq_t64[r * t64_cols..(r + 1) * t64_cols],
                false,
            )
            .unwrap();
        }
        let ux64: Vec<f32> = (0..t64_batch * t64_cols)
            .map(|i| (i as f32 * 0.029).cos() * 0.5)
            .collect();
        let g_t64_hi = dev.create_u32(&rep_t64.plane_hi);
        let g_t64_lo = dev.create_u32(&rep_t64.plane_lo);
        let g_t64_sc = dev.create_u32(&rep_t64.scales);
        let g_ux64 = dev.create_f32(&ux64);
        let g_ux64_rot = dev.empty_f32(t64_batch * t64_cols);
        uma_quant_kernels::fwht_rows_block32(&dev, &g_ux64, &g_ux64_rot, t64_batch * t64_cols);
        let g_out64 = dev.empty_f32(t64_batch * t64_rows);
        uma_quant_kernels::gemm_uprog24_full(
            &dev,
            &g_t64_hi,
            &g_t64_lo,
            &g_t64_sc,
            &g_ux64_rot,
            &g_out64,
            t64_batch,
            t64_rows,
            t64_cols,
        );
        let got64 = dev.read_f32(&g_out64).unwrap();
        let cpu64 = dubu_core::cpu_matvec_f32(&deq_t64, &ux64, t64_rows, t64_cols, t64_batch);
        let mad64 = max_abs_diff(&got64, &cpu64);
        let mut dot64 = 0.0f64;
        let mut na64 = 0.0f64;
        let mut nb64 = 0.0f64;
        for (&g, &a) in got64.iter().zip(cpu64.iter()) {
            dot64 += (g as f64) * (a as f64);
            na64 += (g as f64) * (g as f64);
            nb64 += (a as f64) * (a as f64);
        }
        let cos64 = dot64 / (na64.sqrt() * nb64.sqrt());
        assert!(
            mad64 < 5e-2 && cos64 > 0.9999,
            "gemm_uprog24_full tile64_k64 mismatch: mad={mad64}, cos={cos64}"
        );
    }

    // Verify moe_forward_uprog24 (both SwiGLU-OAI and standard SwiGLU) + add_sigmoid_gated_inplace
    {
        let mx: Vec<f32> = (0..m_batch * m_h)
            .map(|i| (i as f32 * 0.05).sin())
            .collect();
        let g_mx = dev.create_f32(&mx);
        let g_mx_rot = dev.empty_f32(m_batch * m_h);
        uma_quant_kernels::fwht_rows_block32(&dev, &g_mx, &g_mx_rot, m_batch * m_h);
        let g_act = dev.empty_f32(m_batch * m_k * m_dff);
        let g_act_rot = dev.empty_f32(m_batch * m_k * m_dff);
        let g_sh = dev.create_f32(&vec![0.1f32; m_batch * m_h]);
        let mut gp_hi = Vec::new();
        let mut gp_lo = Vec::new();
        let mut gp_sc = Vec::new();
        let mut up_hi_v = Vec::new();
        let mut up_lo_v = Vec::new();
        let mut up_sc_v = Vec::new();
        let mut dp_hi = Vec::new();
        let mut dp_lo = Vec::new();
        let mut dp_sc = Vec::new();
        let mut gp_deq = Vec::new();
        let mut up_deq = Vec::new();
        let mut dp_deq = Vec::new();
        for e in 0..m_exp {
            let wg = mk_w(m_dff, m_h, 131 + e);
            let wu = mk_w(m_dff, m_h, 141 + e);
            let wd = mk_w(m_h, m_dff, 151 + e);
            let rg = dubu_core::quantize_uprog24(&wg, m_dff, m_h).unwrap();
            let ru = dubu_core::quantize_uprog24(&wu, m_dff, m_h).unwrap();
            let rd = dubu_core::quantize_uprog24(&wd, m_h, m_dff).unwrap();
            gp_hi.extend_from_slice(&rg.plane_hi);
            gp_lo.extend_from_slice(&rg.plane_lo);
            gp_sc.extend_from_slice(&rg.scales);
            up_hi_v.extend_from_slice(&ru.plane_hi);
            up_lo_v.extend_from_slice(&ru.plane_lo);
            up_sc_v.extend_from_slice(&ru.scales);
            dp_hi.extend_from_slice(&rd.plane_hi);
            dp_lo.extend_from_slice(&rd.plane_lo);
            dp_sc.extend_from_slice(&rd.scales);
            let mut dg = vec![0.0f32; m_dff * m_h];
            let mut du = vec![0.0f32; m_dff * m_h];
            let mut dd = vec![0.0f32; m_h * m_dff];
            for r in 0..m_dff {
                dubu_core::dequantize_uprog24_row(&rg, r, &mut dg[r * m_h..(r + 1) * m_h], false)
                    .unwrap();
                dubu_core::dequantize_uprog24_row(&ru, r, &mut du[r * m_h..(r + 1) * m_h], false)
                    .unwrap();
            }
            for r in 0..m_h {
                dubu_core::dequantize_uprog24_row(
                    &rd,
                    r,
                    &mut dd[r * m_dff..(r + 1) * m_dff],
                    false,
                )
                .unwrap();
            }
            gp_deq.push(dg);
            up_deq.push(du);
            dp_deq.push(dd);
        }
        let gg_hi = dev.create_u32(&gp_hi);
        let gg_lo = dev.create_u32(&gp_lo);
        let gg_sc = dev.create_u32(&gp_sc);
        let gu_hi = dev.create_u32(&up_hi_v);
        let gu_lo = dev.create_u32(&up_lo_v);
        let gu_sc = dev.create_u32(&up_sc_v);
        let gd_hi = dev.create_u32(&dp_hi);
        let gd_lo = dev.create_u32(&dp_lo);
        let gd_sc = dev.create_u32(&dp_sc);

        for &use_oai in &[true, false] {
            let g_uout = dev.empty_f32(m_batch * m_h);
            moe::moe_forward_uprog24(
                &dev,
                &gg_hi,
                &gg_lo,
                &gg_sc,
                &gu_hi,
                &gu_lo,
                &gu_sc,
                &gd_hi,
                &gd_lo,
                &gd_sc,
                &g_mx_rot,
                &g_tidx,
                &g_tw,
                &g_act,
                &g_act_rot,
                if use_oai { Some(&g_sh) } else { None },
                &g_uout,
                m_batch,
                m_h,
                m_dff,
                m_k,
                use_oai,
                1.702,
                7.0,
            );
            if !use_oai {
                let sh_logits = vec![0.4f32, -0.7f32];
                let g_sh_log = dev.create_f32(&sh_logits);
                moe::add_sigmoid_gated_inplace(&dev, &g_uout, &g_sh, &g_sh_log, m_batch, m_h);
            }
            let got = dev.read_f32(&g_uout).unwrap();
            for t in 0..m_batch {
                let xr = &mx[t * m_h..(t + 1) * m_h];
                let sh_mul = if use_oai {
                    1.0
                } else {
                    let l = if t == 0 { 0.4f32 } else { -0.7f32 };
                    1.0 / (1.0 + (-l).exp())
                };
                let mut acc = vec![0.1f32 * sh_mul; m_h];
                for s in 0..m_k {
                    let e = cpu_idx[t * m_k + s] as usize;
                    let w = cpu_w[t * m_k + s];
                    let gv = dubu_core::cpu_matvec_f32(&gp_deq[e], xr, m_dff, m_h, 1);
                    let uv = dubu_core::cpu_matvec_f32(&up_deq[e], xr, m_dff, m_h, 1);
                    let mut act = vec![0.0f32; m_dff];
                    for i in 0..m_dff {
                        act[i] = if use_oai {
                            let gc = gv[i].min(7.0);
                            let uc = uv[i].clamp(-7.0, 7.0);
                            (uc + 1.0) * (gc / (1.0 + (-gc * 1.702).exp()))
                        } else {
                            uv[i] * (gv[i] / (1.0 + (-gv[i]).exp()))
                        };
                    }
                    let dv = dubu_core::cpu_matvec_f32(&dp_deq[e], &act, m_h, m_dff, 1);
                    for r in 0..m_h {
                        acc[r] += w * dv[r];
                    }
                }
                assert!(
                    max_abs_diff(&got[t * m_h..(t + 1) * m_h], &acc) < 2e-2,
                    "moe_forward_uprog24 use_oai={use_oai} mismatch at t={t}"
                );
            }
        }
    }

    // Verify BF16 vec4 GEMV (batch=1) + WMMA 64x64 (batch=50), F32 vec4 GEMV (batch=1), and GPU BF16 pack/add
    let bf_rows = 128usize;
    let bf_cols = 128usize;
    let w_f32 = mk_w(bf_rows, bf_cols, 91);
    let w_bf16_u32: Vec<u32> = w_f32
        .as_chunks::<2>()
        .0
        .iter()
        .map(|c| {
            let lo = half::bf16::from_f32(c[0]).to_bits() as u32;
            let hi = half::bf16::from_f32(c[1]).to_bits() as u32;
            lo | (hi << 16)
        })
        .collect();
    let w_bf16_deq: Vec<f32> = w_f32
        .iter()
        .map(|&v| half::bf16::from_f32(v).to_f32())
        .collect();
    let g_wbf = dev.create_u32(&w_bf16_u32);
    let g_wf32 = dev.create_f32(&w_f32);
    for &bbatch in &[1usize, 50usize] {
        let bx: Vec<f32> = (0..bbatch * bf_cols)
            .map(|i| (i as f32 * 0.037).cos())
            .collect();
        let g_bx = dev.create_f32(&bx);
        let g_bout = dev.empty_f32(bbatch * bf_rows);
        uma_quant_kernels::gemm_bf16(&dev, &g_wbf, &g_bx, &g_bout, bbatch, bf_rows, bf_cols);
        let got = dev.read_f32(&g_bout).unwrap();
        let cpu = dubu_core::cpu_matvec_f32(&w_bf16_deq, &bx, bf_rows, bf_cols, bbatch);
        let mad = max_abs_diff(&got, &cpu);
        assert!(mad < 2e-2, "gemm_bf16 batch={bbatch} mismatch: mad={mad}");
        if bbatch == 1 {
            let g_fout = dev.empty_f32(bf_rows);
            gemm::gemm_f32(&dev, &g_wf32, &g_bx, &g_fout, 1, bf_rows, bf_cols);
            let fgot = dev.read_f32(&g_fout).unwrap();
            let fcpu = dubu_core::cpu_matvec_f32(&w_f32, &bx, bf_rows, bf_cols, 1);
            assert!(
                max_abs_diff(&fgot, &fcpu) < 1e-4,
                "gemm_f32 batch=1 vec4 mismatch"
            );
        }
    }

    // Verify Step 5F-2/5F-4 kernels: gemm_f32 tile16_k128 at (64, 128, 4096),
    // gemm_bf16 tile16_k128 at (64, 128, 1024),
    // and hybrid MoE tiles_32 + tiles_16 with skewed routing (hot expert >= 20 tokens + cold <= 16).
    {
        let kbatch = 64usize;
        let krows = 128usize;
        let kcols_f32 = 4096usize;
        let kw_f32 = mk_w(krows, kcols_f32, 107);
        let kx_f32: Vec<f32> = (0..kbatch * kcols_f32)
            .map(|i| (i as f32 * 0.021).sin() * 0.25)
            .collect();
        let g_kw_f32 = dev.create_f32(&kw_f32);
        let g_kx_f32 = dev.create_f32(&kx_f32);
        let g_kf_out = dev.empty_f32(kbatch * krows);
        gemm::gemm_f32(
            &dev, &g_kw_f32, &g_kx_f32, &g_kf_out, kbatch, krows, kcols_f32,
        );
        let kf_got = dev.read_f32(&g_kf_out).unwrap();
        let kf_cpu = dubu_core::cpu_matvec_f32(&kw_f32, &kx_f32, krows, kcols_f32, kbatch);
        let kf_mad = max_abs_diff(&kf_got, &kf_cpu);
        assert!(kf_mad < 5e-2, "gemm_f32 tile16_k128 mismatch: mad={kf_mad}");

        let kcols = 1024usize;
        let kw_bf_f32 = mk_w(krows, kcols, 113);
        let kw_bf_u32: Vec<u32> = kw_bf_f32
            .as_chunks::<2>()
            .0
            .iter()
            .map(|c| {
                let lo = half::bf16::from_f32(c[0]).to_bits() as u32;
                let hi = half::bf16::from_f32(c[1]).to_bits() as u32;
                lo | (hi << 16)
            })
            .collect();
        let kw_bf_deq: Vec<f32> = kw_bf_f32
            .iter()
            .map(|&v| half::bf16::from_f32(v).to_f32())
            .collect();
        let kx: Vec<f32> = (0..kbatch * kcols)
            .map(|i| (i as f32 * 0.021).sin() * 0.4)
            .collect();
        let g_kw_bf = dev.create_u32(&kw_bf_u32);
        let g_kx = dev.create_f32(&kx);

        let g_kb_out = dev.empty_f32(kbatch * krows);
        uma_quant_kernels::gemm_bf16(&dev, &g_kw_bf, &g_kx, &g_kb_out, kbatch, krows, kcols);
        let kb_got = dev.read_f32(&g_kb_out).unwrap();
        let kb_cpu = dubu_core::cpu_matvec_f32(&kw_bf_deq, &kx, krows, kcols, kbatch);
        let kb_mad = max_abs_diff(&kb_got, &kb_cpu);
        assert!(
            kb_mad < 2e-2,
            "gemm_bf16 tile16_k128 mismatch: mad={kb_mad}"
        );
    }
    let loc: Vec<f32> = (0..128).map(|i| (i as f32 - 40.0) * 0.13).collect();
    let peer: Vec<f32> = (0..128).map(|i| (i as f32 - 20.0) * -0.09).collect();
    let g_loc = dev.create_f32(&loc);
    let g_peer = dev.create_f32(&peer);
    let g_pack = dev.empty_u32(64);
    let g_sum = dev.empty_f32(128);
    uma_quant_kernels::pack_f32_to_bf16_u32(&dev, &g_peer, &g_pack, 128);
    uma_quant_kernels::add_f32_with_bf16_u32(&dev, &g_loc, &g_pack, &g_sum, 128);
    let got_sum = dev.read_f32(&g_sum).unwrap();
    let cpu_sum: Vec<f32> = loc
        .iter()
        .zip(peer.iter())
        .map(|(&l, &p)| l + half::bf16::from_f32(p).to_f32())
        .collect();
    assert!(
        max_abs_diff(&got_sum, &cpu_sum) < 1e-5,
        "pack_f32_to_bf16_u32 + add_f32_with_bf16_u32 mismatch"
    );

    // Verify Step 5I-1 fused add_residual_comm_bf16_u32 and fused_add_comm_bf16_rms_norm_fwht
    {
        let f_res: Vec<f32> = (0..128).map(|i| (i as f32 * 0.07).sin() * 0.8).collect();
        let f_wt: Vec<f32> = (0..64).map(|i| 0.8 + 0.005 * (i as f32)).collect();
        let g_fres = dev.create_f32(&f_res);
        let g_fwt = dev.create_f32(&f_wt);
        let g_fnorm = dev.empty_f32(128);
        let g_ffwht = dev.empty_f32(128);
        norm::fused_add_comm_bf16_rms_norm_fwht(
            &dev, &g_fres, &g_loc, &g_pack, &g_fwt, &g_fnorm, &g_ffwht, 2, 64, 1e-5,
        );
        let got_fres = dev.read_f32(&g_fres).unwrap();
        let got_fnorm = dev.read_f32(&g_fnorm).unwrap();
        let got_ffwht = dev.read_f32(&g_ffwht).unwrap();
        let mut cpu_fres: Vec<f32> = f_res
            .iter()
            .zip(cpu_sum.iter())
            .map(|(&r, &s)| r + s)
            .collect();
        assert!(
            max_abs_diff(&got_fres, &cpu_fres) < 1e-5,
            "fused_add_comm_bf16 residual mismatch"
        );
        let mut cpu_fnorm = vec![0.0f32; 128];
        for r in 0..2usize {
            let row = &cpu_fres[r * 64..(r + 1) * 64];
            let ss: f32 = row.iter().map(|&v| v * v).sum();
            let inv = 1.0 / (ss / 64.0 + 1e-5).sqrt();
            for c in 0..64usize {
                cpu_fnorm[r * 64 + c] = row[c] * inv * f_wt[c];
            }
        }
        assert!(
            max_abs_diff(&got_fnorm, &cpu_fnorm) < 1e-4,
            "fused_add_comm_bf16_rms_norm mismatch"
        );
        let mut cpu_ffwht = cpu_fnorm.clone();
        dubu_core::fwht_blocks32(&mut cpu_ffwht).unwrap();
        assert!(
            max_abs_diff(&got_ffwht, &cpu_ffwht) < 1e-4,
            "fused_add_comm_bf16_rms_norm_fwht mismatch"
        );

        uma_quant_kernels::add_residual_comm_bf16_u32(&dev, &g_fres, &g_loc, &g_pack, 128);
        let got_fres2 = dev.read_f32(&g_fres).unwrap();
        for (r, &s) in cpu_fres.iter_mut().zip(cpu_sum.iter()) {
            *r += s;
        }
        assert!(
            max_abs_diff(&got_fres2, &cpu_fres) < 1e-5,
            "add_residual_comm_bf16_u32 mismatch"
        );
    }

    // Verify Step 5D.1 FlashAttention-2 WMMA prefill (batch=70, start_pos=17, hd=128)
    {
        let fa_batch = 70usize;
        let fa_start = 17usize;
        let fa_nh = 4usize;
        let fa_nkv = 2usize;
        let fa_hd = 128usize;
        let fa_bs = 16usize;
        let fa_kv_len = fa_start + fa_batch;
        let fa_nblocks = fa_kv_len.div_ceil(fa_bs);
        let fa_stride = 17usize;

        let q_plain: Vec<f32> = (0..fa_batch * fa_nh * fa_hd)
            .map(|i| ((i as f32) * 0.051).sin() * 0.4)
            .collect();
        let mut q_rot = q_plain.clone();
        dubu_core::fwht_blocks32(&mut q_rot).unwrap();

        let mut k_raw = Vec::with_capacity(fa_nblocks * fa_bs * fa_nkv * fa_stride);
        let mut v_raw = Vec::with_capacity(fa_nblocks * fa_bs * fa_nkv * fa_stride);
        let mut k_rec = vec![0.0f32; fa_kv_len * fa_nkv * fa_hd];
        let mut v_rec = vec![0.0f32; fa_kv_len * fa_nkv * fa_hd];
        for pos in 0..(fa_nblocks * fa_bs) {
            for kh in 0..fa_nkv {
                let kf: Vec<f32> = (0..fa_hd)
                    .map(|d| (((pos * 11 + kh * 7 + d) as f32) * 0.043).sin() * 0.6)
                    .collect();
                let vf: Vec<f32> = (0..fa_hd)
                    .map(|d| (((pos * 19 + kh * 5 + d) as f32) * 0.037).cos() * 0.5)
                    .collect();
                let kq = dubu_core::quantize_kv_q4_h_row(&kf).unwrap();
                let vq = dubu_core::quantize_kv_q4_h_row(&vf).unwrap();
                k_raw.extend_from_slice(&kq);
                v_raw.extend_from_slice(&vq);
                if pos < fa_kv_len {
                    let base = (pos * fa_nkv + kh) * fa_hd;
                    dubu_core::dequantize_kv_q4_h_row(&kq, &mut k_rec[base..base + fa_hd]).unwrap();
                    dubu_core::dequantize_kv_q4_h_row(&vq, &mut v_rec[base..base + fa_hd]).unwrap();
                }
            }
        }
        let bt: Vec<u32> = (0..fa_nblocks as u32).collect();
        let g_qr = dev.create_f32(&q_rot);
        let g_bt = dev.create_u32(&bt);
        let g_kc = dev.create_u32(&k_raw);
        let g_vc = dev.create_u32(&v_raw);
        let g_or = dev.empty_f32(fa_batch * fa_nh * fa_hd);
        let g_o = dev.empty_f32(fa_batch * fa_nh * fa_hd);
        let fa_scale = 1.0f32 / (fa_hd as f32).sqrt();
        uma_quant_kernels::flash_attention_kv_q4h(
            &dev, &g_qr, &g_bt, &g_kc, &g_vc, &g_or, fa_batch, fa_start, fa_nh, fa_nkv, fa_hd,
            fa_bs, fa_stride, fa_scale,
        );
        uma_quant_kernels::fwht_rows_block32(&dev, &g_or, &g_o, fa_batch * fa_nh * fa_hd);
        let got_fa = dev.read_f32(&g_o).unwrap();

        let mut cpu_fa = vec![0.0f32; fa_batch * fa_nh * fa_hd];
        for b in 0..fa_batch {
            let q_pos = fa_start + b;
            let klen = q_pos + 1;
            for h in 0..fa_nh {
                let kh = h / (fa_nh / fa_nkv);
                let qb = (b * fa_nh + h) * fa_hd;
                let mut scores = vec![0.0f32; klen];
                let mut mx = f32::NEG_INFINITY;
                for (t, slot) in scores.iter_mut().enumerate().take(klen) {
                    let kb = (t * fa_nkv + kh) * fa_hd;
                    let mut dot = 0.0f32;
                    for d in 0..fa_hd {
                        dot += q_plain[qb + d] * k_rec[kb + d];
                    }
                    let sc = dot * fa_scale;
                    *slot = sc;
                    mx = mx.max(sc);
                }
                let mut sum_e = 0.0f32;
                for slot in scores.iter_mut().take(klen) {
                    let e = (*slot - mx).exp();
                    *slot = e;
                    sum_e += e;
                }
                for (t, &score) in scores.iter().enumerate().take(klen) {
                    let p = score / sum_e;
                    let vb = (t * fa_nkv + kh) * fa_hd;
                    for d in 0..fa_hd {
                        cpu_fa[qb + d] += p * v_rec[vb + d];
                    }
                }
            }
        }
        let fa_mad = max_abs_diff(&got_fa, &cpu_fa);
        assert!(
            fa_mad < 5e-2,
            "flash_attention_kv_q4h prefill WMMA mismatch: max_abs_diff={fa_mad}"
        );
    }

    // Strata MoE route tail skipping parity: ratio=0.0 matches base, ratio=0.5 zeroes low tail & renormalizes
    let ts_logits = vec![3.0f32, 2.5, 0.1, -1.0, -2.0, -3.0];
    let g_ts_logits = dev.create_f32(&ts_logits);
    let g_ts_idx0 = dev.empty_u32(4);
    let g_ts_w0 = dev.empty_f32(4);
    moe::moe_topk_softmax(&dev, &g_ts_logits, &g_ts_idx0, &g_ts_w0, 1, 6, 4, true, 1.0);
    let g_ts_idx_s0 = dev.empty_u32(4);
    let g_ts_w_s0 = dev.empty_f32(4);
    moe::moe_topk_softmax_with_skip(
        &dev,
        &g_ts_logits,
        &g_ts_idx_s0,
        &g_ts_w_s0,
        1,
        6,
        4,
        true,
        1.0,
        0.0,
    );
    assert_eq!(
        dev.read_u32(&g_ts_idx0).unwrap(),
        dev.read_u32(&g_ts_idx_s0).unwrap()
    );
    assert_eq!(
        dev.read_f32(&g_ts_w0).unwrap(),
        dev.read_f32(&g_ts_w_s0).unwrap()
    );

    let g_ts_idx_s5 = dev.empty_u32(4);
    let g_ts_w_s5 = dev.empty_f32(4);
    moe::moe_topk_softmax_with_skip(
        &dev,
        &g_ts_logits,
        &g_ts_idx_s5,
        &g_ts_w_s5,
        1,
        6,
        4,
        true,
        1.0,
        0.5,
    );
    let skipped_w = dev.read_f32(&g_ts_w_s5).unwrap();
    assert!(skipped_w[0] > 0.0 && skipped_w[1] > 0.0);
    assert_eq!(skipped_w[2], 0.0);
    assert_eq!(skipped_w[3], 0.0);
    let sum_w: f32 = skipped_w.iter().sum();
    assert!(
        (sum_w - 1.0).abs() < 1e-4,
        "renormalized weights sum={sum_w}"
    );

    // Portable Q8_0SoA f32 MoE Stage1+Stage2 parity + tail-skip zero check
    let q8_h = 256usize;
    let q8_dff = 256usize;
    let q8_exp = 3usize;
    let q8_k = 2usize;
    let q8_b = 2usize;
    let make_q8_proj = |rows_per_exp: usize, cols: usize, seed: usize| {
        let mut raw = Vec::with_capacity(q8_exp * rows_per_exp * (cols / 32) * 34);
        let mut f32_all = vec![0.0f32; q8_exp * rows_per_exp * cols];
        for e in 0..q8_exp {
            for r in 0..rows_per_exp {
                let row_vals: Vec<f32> = (0..cols)
                    .map(|c| (((e * 17 + r * 5 + c + seed) % 19) as f32 - 9.0) * 0.04)
                    .collect();
                let qb = dubu_core::quantize_q8_0_row(&row_vals).unwrap();
                let base = (e * rows_per_exp + r) * cols;
                dubu_core::dequantize_row(
                    dubu_core::DType::Q8_0,
                    &qb,
                    &mut f32_all[base..base + cols],
                )
                .unwrap();
                raw.extend_from_slice(&qb);
            }
        }
        let rep = dubu_core::repack_q8_0_multi_into(
            &[(&raw, q8_exp * rows_per_exp)],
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
            f32_all,
        )
    };
    let (gq, gs, gqs, gss, gf) = make_q8_proj(q8_dff, q8_h, 1);
    let (uq, us, _, _, uf) = make_q8_proj(q8_dff, q8_h, 2);
    let (dq, ds, dqs, dss, df) = make_q8_proj(q8_h, q8_dff, 3);
    let m_x: Vec<f32> = (0..q8_b * q8_h)
        .map(|i| ((i % 13) as f32 - 6.0) * 0.1)
        .collect();
    let m_idx = vec![0u32, 2u32, 1u32, 0u32];
    let m_w = vec![0.75f32, 0.25, 1.0, 0.0];
    let g_mx = dev.create_f32(&m_x);
    let g_midx = dev.create_u32(&m_idx);
    let g_mw = dev.create_f32(&m_w);
    let g_mact = dev.empty_f32(q8_b * q8_k * q8_dff);
    let g_mout = dev.empty_f32(q8_b * q8_h);
    moe::moe_stage1_q8_0_soa_f32(
        &dev, &gq, &gs, &uq, &us, &g_mx, &g_midx, &g_mact, q8_b, q8_h, q8_dff, q8_k, gqs, gss,
    );
    moe::moe_stage2_q8_0_soa_f32(
        &dev, &dq, &ds, &g_mact, &g_midx, &g_mw, &g_mout, q8_b, q8_h, q8_dff, q8_k, dqs, dss,
    );
    let got_q8 = dev.read_f32(&g_mout).unwrap();
    for t in 0..q8_b {
        let xr = &m_x[t * q8_h..(t + 1) * q8_h];
        let mut ref_out = vec![0.0f32; q8_h];
        for s in 0..q8_k {
            let w = m_w[t * q8_k + s];
            if w == 0.0 {
                continue;
            }
            let e = m_idx[t * q8_k + s] as usize;
            let gv = dubu_core::cpu_matvec_f32(
                &gf[e * q8_dff * q8_h..(e + 1) * q8_dff * q8_h],
                xr,
                q8_dff,
                q8_h,
                1,
            );
            let uv = dubu_core::cpu_matvec_f32(
                &uf[e * q8_dff * q8_h..(e + 1) * q8_dff * q8_h],
                xr,
                q8_dff,
                q8_h,
                1,
            );
            let act: Vec<f32> = gv
                .iter()
                .zip(uv.iter())
                .map(|(&g, &u)| (g / (1.0 + (-g).exp())) * u)
                .collect();
            let dv = dubu_core::cpu_matvec_f32(
                &df[e * q8_h * q8_dff..(e + 1) * q8_h * q8_dff],
                &act,
                q8_h,
                q8_dff,
                1,
            );
            for r in 0..q8_h {
                ref_out[r] += w * dv[r];
            }
        }
        let mad = max_abs_diff(&got_q8[t * q8_h..(t + 1) * q8_h], &ref_out);
        assert!(mad < 1e-2, "moe_q8_0_soa_f32 mismatch at t={t}: mad={mad}");
    }

    // Direct GGML Q4_K / Q5_K / Q6_K / Q5_0 MoE Stage1+Stage2 parity
    for (gate_dt, up_dt, down_dt) in [
        (
            dubu_core::DType::Q4_K,
            dubu_core::DType::Q4_K,
            dubu_core::DType::Q4_K,
        ),
        (
            dubu_core::DType::Q5_K,
            dubu_core::DType::Q5_K,
            dubu_core::DType::Q5_0,
        ),
        (
            dubu_core::DType::Q4_K,
            dubu_core::DType::Q4_K,
            dubu_core::DType::Q6_K,
        ),
    ] {
        let make_raw_proj = |dt: dubu_core::DType, rows_per_exp: usize, cols: usize, seed: u8| {
            let row_b = dt.row_bytes(cols).unwrap();
            let total_rows = q8_exp * rows_per_exp;
            let mut raw = vec![0u8; total_rows * row_b];
            let mut f32_all = vec![0.0f32; total_rows * cols];
            let bs = dt.block_bytes();
            let nb = cols / dt.block_size();
            for r in 0..total_rows {
                for b in 0..nb {
                    let off = r * row_b + b * bs;
                    for k in 0..bs {
                        raw[off + k] = ((r as u8).wrapping_mul(13)
                            ^ (b as u8).wrapping_mul(7)
                            ^ (k as u8).wrapping_mul(3)
                            ^ seed)
                            | 0x01;
                    }
                    let s_bits =
                        half::f16::from_f32(0.002 + (((r + b) % 5) as f32) * 0.0005).to_le_bytes();
                    match dt {
                        dubu_core::DType::Q6_K => {
                            raw[off + 208] = s_bits[0];
                            raw[off + 209] = s_bits[1];
                        }
                        dubu_core::DType::Q4_K | dubu_core::DType::Q5_K => {
                            raw[off] = s_bits[0];
                            raw[off + 1] = s_bits[1];
                            raw[off + 2] = s_bits[0];
                            raw[off + 3] = s_bits[1];
                        }
                        dubu_core::DType::Q5_0 => {
                            raw[off] = s_bits[0];
                            raw[off + 1] = s_bits[1];
                        }
                        _ => {}
                    }
                }
                dubu_core::dequantize_row(
                    dt,
                    &raw[r * row_b..(r + 1) * row_b],
                    &mut f32_all[r * cols..(r + 1) * cols],
                )
                .unwrap();
            }
            (dev.create_u32_from_bytes(&raw), f32_all)
        };
        let (gg, gf2) = make_raw_proj(gate_dt, q8_dff, q8_h, 11);
        let (ug, uf2) = make_raw_proj(up_dt, q8_dff, q8_h, 23);
        let (dg, df2) = make_raw_proj(down_dt, q8_h, q8_dff, 37);
        moe::moe_stage1_ggml_raw(
            &dev, &gg, gate_dt, &ug, up_dt, &g_mx, &g_midx, &g_mact, q8_b, q8_h, q8_dff, q8_k,
        );
        let got_act = dev.read_f32(&g_mact).unwrap();
        for t in 0..q8_b {
            let xr = &m_x[t * q8_h..(t + 1) * q8_h];
            for s in 0..q8_k {
                let e = m_idx[t * q8_k + s] as usize;
                let gv = dubu_core::cpu_matvec_f32(
                    &gf2[e * q8_dff * q8_h..(e + 1) * q8_dff * q8_h],
                    xr,
                    q8_dff,
                    q8_h,
                    1,
                );
                let uv = dubu_core::cpu_matvec_f32(
                    &uf2[e * q8_dff * q8_h..(e + 1) * q8_dff * q8_h],
                    xr,
                    q8_dff,
                    q8_h,
                    1,
                );
                let ref_act: Vec<f32> = gv
                    .iter()
                    .zip(uv.iter())
                    .map(|(&g, &u)| (g / (1.0 + (-g).exp())) * u)
                    .collect();
                let off = (t * q8_k + s) * q8_dff;
                let mad = max_abs_diff(&got_act[off..off + q8_dff], &ref_act);
                assert!(
                    mad < 5e-2,
                    "stage1 ({gate_dt:?}/{up_dt:?}) mismatch at t={t} s={s}: mad={mad} got0={} ref0={}",
                    got_act[off],
                    ref_act[0]
                );
            }
        }
        moe::moe_stage2_ggml_raw(
            &dev, &dg, down_dt, &g_mact, &g_midx, &g_mw, &g_mout, q8_b, q8_h, q8_dff, q8_k,
        );
        let got_raw = dev.read_f32(&g_mout).unwrap();
        for t in 0..q8_b {
            let xr = &m_x[t * q8_h..(t + 1) * q8_h];
            let mut ref_out = vec![0.0f32; q8_h];
            for s in 0..q8_k {
                let w = m_w[t * q8_k + s];
                if w == 0.0 {
                    continue;
                }
                let e = m_idx[t * q8_k + s] as usize;
                let gv = dubu_core::cpu_matvec_f32(
                    &gf2[e * q8_dff * q8_h..(e + 1) * q8_dff * q8_h],
                    xr,
                    q8_dff,
                    q8_h,
                    1,
                );
                let uv = dubu_core::cpu_matvec_f32(
                    &uf2[e * q8_dff * q8_h..(e + 1) * q8_dff * q8_h],
                    xr,
                    q8_dff,
                    q8_h,
                    1,
                );
                let act: Vec<f32> = gv
                    .iter()
                    .zip(uv.iter())
                    .map(|(&g, &u)| (g / (1.0 + (-g).exp())) * u)
                    .collect();
                let dv = dubu_core::cpu_matvec_f32(
                    &df2[e * q8_h * q8_dff..(e + 1) * q8_h * q8_dff],
                    &act,
                    q8_h,
                    q8_dff,
                    1,
                );
                for r in 0..q8_h {
                    ref_out[r] += w * dv[r];
                }
            }
            let mad = max_abs_diff(&got_raw[t * q8_h..(t + 1) * q8_h], &ref_out);
            let (worst_r, _) = got_raw[t * q8_h..(t + 1) * q8_h]
                .iter()
                .zip(ref_out.iter())
                .enumerate()
                .max_by(|(_, (a, b)), (_, (c, d))| (*a - *b).abs().total_cmp(&(*c - *d).abs()))
                .unwrap();
            assert!(
                mad < 5e-2,
                "moe_ggml_raw ({gate_dt:?}/{up_dt:?}/{down_dt:?}) mismatch at t={t}: mad={mad} worst_r={worst_r} got={} ref={} | r0=({},{}) r1=({},{}) r2=({},{})",
                got_raw[t * q8_h + worst_r],
                ref_out[worst_r],
                got_raw[t * q8_h],
                ref_out[0],
                got_raw[t * q8_h + 1],
                ref_out[1],
                got_raw[t * q8_h + 2],
                ref_out[2],
            );
        }
    }
}

#[test]
fn gpu_qwen4_trial_a2_kernels_parity() {
    let dev = test_device();

    // 1. gemv_bf16_packed parity vs CPU F32
    {
        let rows = 64usize;
        let cols = 256usize;
        let w_f32: Vec<f32> = (0..rows * cols)
            .map(|i| (((i * 19 + 5) % 97) as f32 - 48.0) * 0.02)
            .collect();
        let mut packed = Vec::with_capacity(rows * cols / 2);
        let mut w_round = vec![0.0f32; rows * cols];
        for r in 0..rows {
            for p in 0..(cols / 2) {
                let b0 = half::bf16::from_f32(w_f32[r * cols + 2 * p]);
                let b1 = half::bf16::from_f32(w_f32[r * cols + 2 * p + 1]);
                w_round[r * cols + 2 * p] = b0.to_f32();
                w_round[r * cols + 2 * p + 1] = b1.to_f32();
                let lo = b0.to_bits() as u32;
                let hi = b1.to_bits() as u32;
                packed.push(lo | (hi << 16));
            }
        }
        let gw = dev.create_u32(&packed);
        for &batch in &[1usize, 4usize] {
            let x: Vec<f32> = (0..batch * cols)
                .map(|i| ((i as f32) * 0.031).sin() * 0.4)
                .collect();
            let gx = dev.create_f32(&x);
            let gout = dev.empty_f32(batch * rows);
            gemv::gemv_bf16_packed(&dev, &gw, &gx, &gout, rows, cols, batch);
            let got = dev.read_f32(&gout).unwrap();
            let cpu = dubu_core::cpu_matvec_f32(&w_round, &x, rows, cols, batch);
            let err = max_abs_diff(&got, &cpu);
            assert!(err < 1e-2, "gemv_bf16_packed batch={batch} err={err}");
        }
    }

    // 2. hc_up_collapse_q8_1_b1 cols=256 specialized Wave32 path parity
    if dev.supports_f16 && dev.profile.plane_dim >= 32 {
        let hc = 4usize;
        let h = 128usize;
        let cols = 256usize;
        let up_rows = hc * h;
        let x: Vec<f32> = (0..cols)
            .map(|i| (((i * 17 + 3) % 71) as f32 - 35.0) * 0.04)
            .collect();
        let gx = dev.create_f32(&x);
        let g_x_qs = dev.empty_u32((cols / 4).max(4));
        let g_x_sc = dev.empty_f32((cols / 32).max(1));
        gemv::quantize_f32_to_q8_1(&dev, &gx, &g_x_qs, &g_x_sc, 1, cols);

        let wu: Vec<f32> = (0..up_rows * cols)
            .map(|i| (((i * 23 + 3) % 79) as f32 - 39.0) * 0.015)
            .collect();
        let xn: Vec<f32> = (0..hc * h)
            .map(|i| (((i * 31 + 1) % 67) as f32 - 33.0) * 0.03)
            .collect();
        let mut u_q8 = Vec::new();
        let mut u_deq = vec![0.0f32; up_rows * cols];
        for r in 0..up_rows {
            let rb = quantize_q8_0_row(&wu[r * cols..(r + 1) * cols]).unwrap();
            dequantize_row(DType::Q8_0, &rb, &mut u_deq[r * cols..(r + 1) * cols]).unwrap();
            u_q8.extend_from_slice(&rb);
        }
        let u_rep = dubu_core::repack_q8_0_bytes(&u_q8, up_rows, cols, true).unwrap();
        let gu_qs = dev.create_u32_from_vec_u8(u_rep.qs);
        let gu_sc = dev.create_u32_from_vec_u8(u_rep.scales);
        let g_xn = dev.create_f32(&xn);
        let g_cur = dev.empty_f32(h);
        let g_oqs = dev.empty_u32(h / 4);
        let g_osc = dev.empty_f32(h / 32);
        gemv::gemv_q8_0_q8_1_hc_up_collapse_q8_1_b1(
            &dev,
            &gu_qs,
            &gu_sc,
            &g_x_qs,
            &g_x_sc,
            &g_xn,
            Some(&g_cur),
            Some(&g_oqs),
            Some(&g_osc),
            hc,
            h,
            cols,
            u_rep.qs_row_stride_u32,
            u_rep.scales_per_row_u32,
        );
        let got_cur = dev.read_f32(&g_cur).unwrap();
        let gate_cpu = dubu_core::cpu_matvec_f32(&u_deq, &x, up_rows, cols, 1);
        let mut cur_cpu = vec![0.0f32; h];
        for d in 0..h {
            let mut acc = 0.0f32;
            for s in 0..hc {
                let gl = gate_cpu[s * h + d];
                let sig = 1.0 / (1.0 + (-gl).exp());
                acc += xn[s * h + d] * sig;
            }
            cur_cpu[d] = acc / (hc as f32);
        }
        let err_cur = max_abs_diff(&got_cur, &cur_cpu);
        assert!(err_cur < 8e-2, "hc_up_collapse cols=256 err={err_cur}");
        if dev.plane_size_min >= 16 {
            let g_fw_qs = dev.empty_u32(h / 4);
            let g_fw_sc = dev.empty_f32(h / 32);
            gemv::gemv_q8_0_q8_1_hc_up_collapse_q8_1_fwht_b1(
                &dev,
                &gu_qs,
                &gu_sc,
                &g_x_qs,
                &g_x_sc,
                &g_xn,
                None,
                Some(&g_oqs),
                Some(&g_osc),
                Some((&g_fw_qs, &g_fw_sc)),
                hc,
                h,
                cols,
                u_rep.qs_row_stride_u32,
                u_rep.scales_per_row_u32,
            );
            let mut ref_fw = got_cur.clone();
            dubu_core::fwht_blocks32(&mut ref_fw).unwrap();
            let fw_qs_h = dev.read_u32(&g_fw_qs).unwrap();
            let fw_sc_h = dev.read_f32(&g_fw_sc).unwrap();
            let mut dec_fw = vec![0.0f32; h];
            for b in 0..(h / 32) {
                let d = fw_sc_h[b];
                for i in 0..32 {
                    let w = fw_qs_h[b * 8 + i / 4];
                    let byte = ((w >> ((i % 4) * 8)) & 0xFF) as u8 as i8;
                    dec_fw[b * 32 + i] = d * (byte as f32);
                }
            }
            let err_fw = max_abs_diff(&dec_fw, &ref_fw);
            assert!(
                err_fw < 5e-2,
                "hc_up_collapse cols=256 fwht_q8_1 err={err_fw}"
            );
        }
    }

    // 3. Strided DeltaNet fused gates (decode step + 4col prefill) parity
    if dev.profile.plane_dim == 32 || dev.profile.plane_dim == 64 {
        let nkh = 2usize;
        let nvh = 4usize;
        let dk = 128usize;
        let dv = 32usize;
        let q_scale = 1.0f32 / (dk as f32).sqrt();
        let ba_offset = 20usize;
        let ba_stride = 48usize;
        for &batch in &[1usize, 4usize] {
            let q: Vec<f32> = (0..batch * nkh * dk)
                .map(|i| ((i as f32) * 0.017).sin() * 0.2)
                .collect();
            let k: Vec<f32> = (0..batch * nkh * dk)
                .map(|i| ((i as f32) * 0.021).cos() * 0.2)
                .collect();
            let v: Vec<f32> = (0..batch * nvh * dv)
                .map(|i| ((i as f32) * 0.029).sin() * 0.4)
                .collect();
            let ba: Vec<f32> = (0..batch * 2 * nvh)
                .map(|i| ((i as f32) * 0.09).cos() * 0.5)
                .collect();
            let mut ba_packed = vec![123.0f32; batch * ba_stride];
            for t in 0..batch {
                for j in 0..(2 * nvh) {
                    ba_packed[t * ba_stride + ba_offset + j] = ba[t * 2 * nvh + j];
                }
            }
            let dt: Vec<f32> = (0..nvh).map(|i| (i as f32) * 0.1 - 0.15).collect();
            let ssm_a: Vec<f32> = (0..nvh).map(|i| -0.05 - (i as f32) * 0.02).collect();
            let g_q = dev.create_f32(&q);
            let g_k = dev.create_f32(&k);
            let g_v = dev.create_f32(&v);
            let g_ba = dev.create_f32(&ba);
            let g_ba_str = dev.create_f32(&ba_packed);
            let g_dt = dev.create_f32(&dt);
            let g_sa = dev.create_f32(&ssm_a);
            let s_ref = dev.zeros_f32(nvh * dk * dv);
            let s_str = dev.zeros_f32(nvh * dk * dv);
            let o_ref = dev.empty_f32(batch * nvh * dv);
            let o_str = dev.empty_f32(batch * nvh * dv);
            if batch == 1 {
                deltanet::gated_delta_rule_step_fused_gates(
                    &dev, &g_q, &g_k, &g_v, &g_ba, &g_dt, &g_sa, &s_ref, &o_ref, batch, nkh, nvh,
                    dk, dv, q_scale,
                );
                deltanet::gated_delta_rule_step_fused_gates_strided(
                    &dev, &g_q, &g_k, &g_v, &g_ba_str, &g_dt, &g_sa, &s_str, &o_str, batch, nkh,
                    nvh, dk, dv, q_scale, ba_offset, ba_stride,
                );
            } else {
                let b_tmp = dev.empty_f32(batch * nvh);
                let g_tmp = dev.empty_f32(batch * nvh);
                deltanet::gated_delta_rule_prefill_4col(
                    &dev, &g_q, &g_k, &g_v, &g_ba, &g_dt, &g_sa, &b_tmp, &g_tmp, &s_ref, &o_ref,
                    batch, nkh, nvh, dk, dv, q_scale,
                );
                deltanet::gated_delta_rule_prefill_4col_strided(
                    &dev, &g_q, &g_k, &g_v, &g_ba_str, &g_dt, &g_sa, &b_tmp, &g_tmp, &s_str,
                    &o_str, batch, nkh, nvh, dk, dv, q_scale, ba_offset, ba_stride,
                );
            }
            assert!(
                max_abs_diff(
                    &dev.read_f32(&o_ref).unwrap(),
                    &dev.read_f32(&o_str).unwrap()
                ) < 1e-5,
                "strided deltanet out batch={batch}"
            );
            assert!(
                max_abs_diff(
                    &dev.read_f32(&s_ref).unwrap(),
                    &dev.read_f32(&s_str).unwrap()
                ) < 1e-5,
                "strided deltanet state batch={batch}"
            );
            if batch == 1 && dev.plane_size_min >= 16 {
                let nw: Vec<f32> = (0..dv)
                    .map(|i| 0.8 + ((i as f32) * 0.05).sin() * 0.3)
                    .collect();
                let zv: Vec<f32> = (0..ba_stride)
                    .map(|i| ((i as f32) * 0.13).cos() * 0.7)
                    .collect();
                let g_nw = dev.create_f32(&nw);
                let g_zv = dev.create_f32(&zv);
                let g_qs = dev.empty_u32(((nvh * dv) / 4).next_multiple_of(4));
                let g_sc = dev.empty_f32((nvh * dv) / 32);
                let s_fw = dev.zeros_f32(nvh * dk * dv);
                deltanet::gated_delta_rule_step_fused_gates_gated_rms_fwht_q8_1_strided_b1(
                    &dev, &g_q, &g_k, &g_v, &g_ba_str, &g_dt, &g_sa, &s_fw, &g_nw, &g_zv, &g_qs,
                    &g_sc, nkh, nvh, dk, dv, q_scale, ba_offset, ba_offset, 1e-6,
                );
                let g_norm = dev.empty_f32(nvh * dv);
                norm::gated_rms_norm_sigmoid(
                    &dev, &o_ref, &g_nw, &g_zv, &g_norm, 1, nvh, dv, ba_offset, ba_stride, 1e-6,
                );
                let mut ref_fw = dev.read_f32(&g_norm).unwrap();
                dubu_core::fwht_blocks32(&mut ref_fw).unwrap();
                let qs_h = dev.read_u32(&g_qs).unwrap();
                let sc_h = dev.read_f32(&g_sc).unwrap();
                let mut dec = vec![0.0f32; nvh * dv];
                for b in 0..(nvh * dv / 32) {
                    let d = sc_h[b];
                    for i in 0..32 {
                        let w = qs_h[b * 8 + i / 4];
                        let byte = ((w >> ((i % 4) * 8)) & 0xFF) as u8 as i8;
                        dec[b * 32 + i] = d * (byte as f32);
                    }
                }
                let diff = max_abs_diff(&dec, &ref_fw);
                assert!(diff < 0.05, "deltanet fused norm+fwht+q8_1 diff={diff}");
                assert!(
                    max_abs_diff(
                        &dev.read_f32(&s_ref).unwrap(),
                        &dev.read_f32(&s_fw).unwrap()
                    ) < 1e-5,
                    "deltanet fused norm+fwht state parity"
                );
                let g_sm = dev.empty_u32((nvh * dv) / 32);
                let s_bs = dev.zeros_f32(nvh * dk * dv);
                deltanet::gated_delta_rule_step_fused_gates_gated_rms_fwht_q8_1_blocksum_strided_b1(
                    &dev, &g_q, &g_k, &g_v, &g_ba_str, &g_dt, &g_sa, &s_bs, &g_nw, &g_zv, &g_qs,
                    &g_sc, &g_sm, nkh, nvh, dk, dv, q_scale, ba_offset, ba_offset, 1e-6,
                );
                let qs_b = dev.read_u32(&g_qs).unwrap();
                let sm_b = dev.read_u32(&g_sm).unwrap();
                for b in 0..(nvh * dv / 32) {
                    let mut s = 0i32;
                    for w_idx in 0..8 {
                        let w = qs_b[b * 8 + w_idx];
                        for k in 0..4 {
                            s += ((w >> (k * 8)) & 0xFF) as u8 as i8 as i32;
                        }
                    }
                    assert_eq!(sm_b[b] as i32, s, "deltanet blocksum blk={b}");
                }
            }
        }
    }

    // 4. moe_topk_softmax_with_skip_and_shared_gate parity
    {
        let batch = 3usize;
        let n_exp = 8usize;
        let k_used = 2usize;
        let mut logits_base = Vec::with_capacity(batch * n_exp);
        let mut logits_fused = Vec::with_capacity(batch * (n_exp + 1));
        let mut sh_expected = Vec::with_capacity(batch);
        for t in 0..batch {
            for e in 0..n_exp {
                let v = ((t * 13 + e * 7) as f32 * 0.37).sin() * 3.0;
                logits_base.push(v);
                logits_fused.push(v);
            }
            let sg = -0.45 + (t as f32) * 0.85;
            logits_fused.push(sg);
            sh_expected.push(sg);
        }
        let g_base = dev.create_f32(&logits_base);
        let g_fused = dev.create_f32(&logits_fused);
        let i_ref = dev.empty_u32(batch * k_used);
        let w_ref = dev.empty_f32(batch * k_used);
        let i_str = dev.empty_u32(batch * k_used);
        let w_str = dev.empty_f32(batch * k_used);
        let sh_out = dev.empty_f32(batch);
        moe::moe_topk_softmax_with_skip(
            &dev, &g_base, &i_ref, &w_ref, batch, n_exp, k_used, true, 1.0, 0.0,
        );
        moe::moe_topk_softmax_with_skip_and_shared_gate(
            &dev, &g_fused, &i_str, &w_str, &sh_out, batch, n_exp, k_used, true, 1.0, 0.0,
        );
        assert_eq!(dev.read_u32(&i_ref).unwrap(), dev.read_u32(&i_str).unwrap());
        assert_eq!(dev.read_f32(&w_ref).unwrap(), dev.read_f32(&w_str).unwrap());
        assert_eq!(dev.read_f32(&sh_out).unwrap(), sh_expected);
    }
}

#[test]
fn gpu_qwen4_trial_a3_wmma_parity() {
    let dev = test_device();
    if dev.profile.plane_dim != 32 || !dev.supports_cmma_f16_f32 {
        return;
    }

    // 1. Wave32 FP16 WMMA HC Up-Collapse (f32 + q8_1 out)
    {
        let batch = 20usize;
        let hc = 4usize;
        let h = 256usize;
        let hc_lr = 64usize;
        let x_f32: Vec<f32> = (0..batch * hc_lr)
            .map(|i| (((i * 19 + 3) % 83) as f32 - 41.0) * 0.03)
            .collect();
        let gx = dev.create_f32(&x_f32);
        let gx_qs = dev.empty_u32((batch * hc_lr / 4).max(4));
        let gx_sc = dev.empty_f32((batch * hc_lr / 32).max(1));
        gemv::quantize_f32_to_q8_1(&dev, &gx, &gx_qs, &gx_sc, batch, hc_lr);

        let up_rows = hc * h;
        let w_f32: Vec<f32> = (0..up_rows * hc_lr)
            .map(|i| (((i * 29 + 7) % 89) as f32 - 44.0) * 0.02)
            .collect();
        let mut u_q8 = Vec::new();
        let mut u_deq = vec![0.0f32; up_rows * hc_lr];
        for r in 0..up_rows {
            let rb = quantize_q8_0_row(&w_f32[r * hc_lr..(r + 1) * hc_lr]).unwrap();
            dequantize_row(DType::Q8_0, &rb, &mut u_deq[r * hc_lr..(r + 1) * hc_lr]).unwrap();
            u_q8.extend_from_slice(&rb);
        }
        let rep = dubu_core::repack_q8_0_bytes(&u_q8, up_rows, hc_lr, true).unwrap();
        let g_u_qs = dev.create_u32_from_vec_u8(rep.qs);
        let g_u_sc = dev.create_u32_from_vec_u8(rep.scales);

        let xn: Vec<f32> = (0..batch * hc * h)
            .map(|i| (((i * 31 + 11) % 73) as f32 - 36.0) * 0.035)
            .collect();
        let g_xn = dev.create_f32(&xn);
        let g_cur = dev.empty_f32(batch * h);
        let g_o_qs = dev.empty_u32((batch * h / 4).max(4));
        let g_o_sc = dev.empty_f32((batch * h / 32).max(1));

        gemm::gemm_q8_0_q8_1_hc_up_collapse_q8_1(
            &dev,
            &g_u_qs,
            &g_u_sc,
            &gx_qs,
            &gx_sc,
            &g_xn,
            Some(&g_cur),
            Some(&g_o_qs),
            Some(&g_o_sc),
            batch,
            hc,
            h,
            hc_lr,
            rep.qs_row_stride_u32,
            rep.scales_per_row_u32,
        );
        let got_cur = dev.read_f32(&g_cur).unwrap();
        let gates_cpu = dubu_core::cpu_matvec_f32(&u_deq, &x_f32, up_rows, hc_lr, batch);
        let mut ref_cur = vec![0.0f32; batch * h];
        for t in 0..batch {
            for d in 0..h {
                let mut acc = 0.0f32;
                for s in 0..hc {
                    let g = gates_cpu[t * up_rows + s * h + d];
                    let sig = 1.0f32 / (1.0f32 + (-g).exp());
                    acc += xn[(t * hc + s) * h + d] * sig;
                }
                ref_cur[t * h + d] = acc / (hc as f32);
            }
        }
        let diff = max_abs_diff(&got_cur, &ref_cur);
        assert!(diff < 2e-2, "wmma w32 hc_up_collapse f32 diff={diff}");
    }

    // 2. Wave32 FP16 WMMA Grouped MoE GateUp+SwiGLU + Down
    {
        let batch = 20usize;
        let n_exp = 4usize;
        let h = 128usize;
        let d_ff = 64usize;
        let k_used = 2usize;

        let x: Vec<f32> = (0..batch * h)
            .map(|i| (((i * 17 + 5) % 67) as f32 - 33.0) * 0.03)
            .collect();
        let gx = dev.create_f32(&x);
        let gx_qs = dev.empty_u32((batch * h / 4).max(4));
        let gx_sc = dev.empty_f32((batch * h / 32).max(1));
        gemv::quantize_f32_to_q8_1(&dev, &gx, &gx_qs, &gx_sc, batch, h);

        let make_proj = |rows_per_exp: usize, cols: usize, seed: usize| {
            let total_rows = n_exp * rows_per_exp;
            let wf: Vec<f32> = (0..total_rows * cols)
                .map(|i| (((i * (13 + seed) + seed * 7) % 83) as f32 - 41.0) * 0.005)
                .collect();
            let mut raw = Vec::new();
            let mut deq = vec![0.0f32; total_rows * cols];
            for r in 0..total_rows {
                let rb = quantize_q8_0_row(&wf[r * cols..(r + 1) * cols]).unwrap();
                dequantize_row(DType::Q8_0, &rb, &mut deq[r * cols..(r + 1) * cols]).unwrap();
                raw.extend_from_slice(&rb);
            }
            let rep = dubu_core::repack_q8_0_bytes(&raw, total_rows, cols, true).unwrap();
            let qs = dev.create_u32_from_vec_u8(rep.qs);
            let sc = dev.create_u32_from_vec_u8(rep.scales);
            (qs, sc, rep.qs_row_stride_u32, rep.scales_per_row_u32, deq)
        };
        let (g_qs, g_sc, gu_qstr, gu_sstr, g_deq) = make_proj(d_ff, h, 1);
        let (u_qs, u_sc, _, _, u_deq) = make_proj(d_ff, h, 3);
        let (d_qs, d_sc, dn_qstr, dn_sstr, d_deq) = make_proj(h, d_ff, 5);

        let mut top_idx_h = vec![0u32; batch * k_used];
        let mut top_w_h = vec![0.0f32; batch * k_used];
        for t in 0..batch {
            top_idx_h[t * k_used] = (t % n_exp) as u32;
            top_idx_h[t * k_used + 1] = ((t + 1) % n_exp) as u32;
            top_w_h[t * k_used] = 0.65;
            top_w_h[t * k_used + 1] = 0.35;
        }
        let g_idx = dev.create_u32(&top_idx_h);
        let g_w = dev.create_f32(&top_w_h);
        let total_slots = batch * k_used;
        let expert_offsets = dev.empty_u32(n_exp + 1);
        let sorted_tok = dev.empty_u32(total_slots);
        let sorted_w = dev.empty_f32(total_slots);
        let slot_to_sorted = dev.empty_u32(total_slots);
        let grouped_x_qs = dev.empty_u32((total_slots * h / 4).max(4));
        let grouped_x_sc = dev.empty_f32((total_slots * h / 32).max(1));
        let grouped_act_qs = dev.empty_u32((total_slots * d_ff / 4).max(4));
        let grouped_act_sc = dev.empty_f32((total_slots * d_ff / 32).max(1));
        let grouped_out = dev.empty_f32(total_slots * h);
        let out = dev.empty_f32(batch * h);

        moe::moe_forward_q8_0_grouped_force_wmma(
            &dev,
            &g_qs,
            &g_sc,
            &u_qs,
            &u_sc,
            &d_qs,
            &d_sc,
            &gx_qs,
            &gx_sc,
            &g_idx,
            &g_w,
            &expert_offsets,
            &sorted_tok,
            &sorted_w,
            &slot_to_sorted,
            &grouped_x_qs,
            &grouped_x_sc,
            &grouped_act_qs,
            &grouped_act_sc,
            &grouped_out,
            None,
            &out,
            batch,
            n_exp,
            h,
            d_ff,
            k_used,
            gu_qstr as usize,
            gu_sstr as usize,
            dn_qstr as usize,
            dn_sstr as usize,
        );
        let got = dev.read_f32(&out).unwrap();
        let mut ref_out = vec![0.0f32; batch * h];
        for t in 0..batch {
            let xr = &x[t * h..(t + 1) * h];
            for s in 0..k_used {
                let e = top_idx_h[t * k_used + s] as usize;
                let w = top_w_h[t * k_used + s];
                let gv = dubu_core::cpu_matvec_f32(
                    &g_deq[e * d_ff * h..(e + 1) * d_ff * h],
                    xr,
                    d_ff,
                    h,
                    1,
                );
                let uv = dubu_core::cpu_matvec_f32(
                    &u_deq[e * d_ff * h..(e + 1) * d_ff * h],
                    xr,
                    d_ff,
                    h,
                    1,
                );
                let act: Vec<f32> = gv
                    .iter()
                    .zip(uv.iter())
                    .map(|(&g, &u)| (g / (1.0 + (-g).exp())) * u)
                    .collect();
                let dv = dubu_core::cpu_matvec_f32(
                    &d_deq[e * h * d_ff..(e + 1) * h * d_ff],
                    &act,
                    h,
                    d_ff,
                    1,
                );
                for c in 0..h {
                    ref_out[t * h + c] += w * dv[c];
                }
            }
        }
        let diff = max_abs_diff(&got, &ref_out);
        let ref_max = ref_out.iter().copied().map(f32::abs).fold(0.0f32, f32::max);
        let rel_diff = diff / ref_max.max(1e-6);
        assert!(
            diff < 5e-2 && rel_diff < 2e-2,
            "wmma w32 grouped moe diff={diff} rel={rel_diff} ref_max={ref_max}"
        );
    }
}

#[test]
fn gpu_minimax_m31_decode_opt_kernels_parity() {
    let dev = test_device();

    // 1. gemv_uprog24_full (rowquad vec4 path: rows % 4 == 0, cols % 32 == 0)
    {
        let rows = 68usize;
        let cols = 128usize;
        let w: Vec<f32> = (0..rows * cols)
            .map(|i| (((i * 13 + 5) % 97) as f32 - 48.0) * 0.015)
            .collect();
        let x_orig: Vec<f32> = (0..cols)
            .map(|i| (((i * 19 + 3) % 73) as f32 - 36.0) * 0.02)
            .collect();
        let rep = dubu_core::quantize_uprog24(&w, rows, cols).unwrap();
        let mut deq = vec![0.0f32; rows * cols];
        for r in 0..rows {
            dubu_core::dequantize_uprog24_row(&rep, r, &mut deq[r * cols..(r + 1) * cols], false)
                .unwrap();
        }
        let gx = dev.create_f32(&x_orig);
        let gx_rot = dev.empty_f32(cols);
        uma_quant_kernels::fwht_rows_block32(&dev, &gx, &gx_rot, cols);
        let gout = dev.empty_f32(rows);
        uma_quant_kernels::gemv_uprog24_full(
            &dev,
            &dev.create_u32(&rep.plane_hi),
            &dev.create_u32(&rep.plane_lo),
            &dev.create_u32(&rep.scales),
            &gx_rot,
            &gout,
            rows,
            cols,
        );
        let got = dev.read_f32(&gout).unwrap();
        let cpu = dubu_core::cpu_matvec_f32(&deq, &x_orig, rows, cols, 1);
        let diff = max_abs_diff(&got, &cpu);
        assert!(diff < 5e-4, "gemv_uprog24_full vec4 diff={diff}");
    }

    // 2. gemv_f32 (vec4 batch=1 path)
    {
        let rows = 256usize;
        let cols = 256usize;
        let w: Vec<f32> = (0..rows * cols)
            .map(|i| (((i * 7 + 1) % 61) as f32 - 30.0) * 0.01)
            .collect();
        let x: Vec<f32> = (0..cols)
            .map(|i| (((i * 11 + 2) % 43) as f32 - 21.0) * 0.02)
            .collect();
        let gout = dev.empty_f32(rows);
        gemv::gemv_f32(
            &dev,
            &dev.create_f32(&w),
            &dev.create_f32(&x),
            &gout,
            rows,
            cols,
            1,
        );
        let got = dev.read_f32(&gout).unwrap();
        let cpu = dubu_core::cpu_matvec_f32(&w, &x, rows, cols, 1);
        let diff = max_abs_diff(&got, &cpu);
        assert!(diff < 1e-4, "gemv_f32 vec4 diff={diff}");
    }

    // 3. moe_topk_sigmoid_bias (Wave32 n_experts=256 with exact tie breaking)
    {
        let batch = 2usize;
        let n_exp = 256usize;
        let k_used = 8usize;
        let mut logits: Vec<f32> = (0..batch * n_exp)
            .map(|i| ((i as f32) * 0.17).sin() * 2.0)
            .collect();
        let mut bias: Vec<f32> = (0..n_exp)
            .map(|i| ((i as f32) * 0.11).cos() * 0.3)
            .collect();
        // Force identical score ties on row 0 at experts 5, 37, 69, 197
        for &idx in &[5usize, 37, 69, 197] {
            logits[idx] = 4.25;
            bias[idx] = 0.5;
        }
        let g_idx = dev.empty_u32(batch * k_used);
        let g_w = dev.empty_f32(batch * k_used);
        moe::moe_topk_sigmoid_bias(
            &dev,
            &dev.create_f32(&logits),
            Some(&dev.create_f32(&bias)),
            &g_idx,
            &g_w,
            batch,
            n_exp,
            k_used,
            true,
            2.5,
        );
        let gpu_idx = dev.read_u32(&g_idx).unwrap();
        let gpu_w = dev.read_f32(&g_w).unwrap();
        for t in 0..batch {
            let mut pairs: Vec<(usize, f32, f32)> = (0..n_exp)
                .map(|e| {
                    let p = 1.0 / (1.0 + (-logits[t * n_exp + e]).exp());
                    (e, p + bias[e], p)
                })
                .collect();
            pairs.sort_by(|a, b| b.1.total_cmp(&a.1).then_with(|| a.0.cmp(&b.0)));
            let w_sum: f32 = pairs[..k_used].iter().map(|p| p.2).sum();
            let scale = 2.5 / w_sum.max(1e-9);
            for s in 0..k_used {
                assert_eq!(
                    gpu_idx[t * k_used + s],
                    pairs[s].0 as u32,
                    "row={t} slot={s} idx mismatch"
                );
                assert!(
                    (gpu_w[t * k_used + s] - pairs[s].2 * scale).abs() < 1e-5,
                    "row={t} slot={s} weight mismatch"
                );
            }
        }
    }

    // 4. gemv_q8_0_soa_gate_up_swiglu_oai_b1 parity vs unfused Q8_0 gate/up + SwiGLU-OAI
    if dev.supports_f16 {
        let rows = 64usize;
        let cols = 128usize;
        let alpha = 1.702f32;
        let limit = 7.0f32;
        let mk_q8 = |seed: usize| -> (GpuBuffer, GpuBuffer, usize, usize, Vec<f32>) {
            let wf: Vec<f32> = (0..rows * cols)
                .map(|i| (((i * seed + 3) % 89) as f32 - 44.0) * 0.025)
                .collect();
            let mut raw = Vec::with_capacity(rows * (cols / 32) * 34);
            let mut deq = vec![0.0f32; rows * cols];
            let rb = DType::Q8_0.row_bytes(cols).unwrap();
            for r in 0..rows {
                let row_b = quantize_q8_0_row(&wf[r * cols..(r + 1) * cols]).unwrap();
                dequantize_row(DType::Q8_0, &row_b, &mut deq[r * cols..(r + 1) * cols]).unwrap();
                raw.extend_from_slice(&row_b);
                let _ = rb;
            }
            let rep = repack_q8_0(&raw, rows, cols).unwrap();
            (
                dev.create_u32(&rep.qs),
                dev.create_u32(&rep.scales),
                cols / 4,
                rep.scales_per_row_u32,
                deq,
            )
        };
        let (g_qs, g_sc, qs_str, sc_str, g_deq) = mk_q8(17);
        let (u_qs, u_sc, _, _, u_deq) = mk_q8(29);
        let x: Vec<f32> = (0..cols)
            .map(|i| (((i * 23 + 5) % 67) as f32 - 33.0) * 0.03)
            .collect();
        let gx = dev.create_f32(&x);
        let gout = dev.empty_f32(rows);
        gemv::gemv_q8_0_soa_gate_up_swiglu_oai_b1(
            &dev, &g_qs, &g_sc, &u_qs, &u_sc, &gx, &gout, rows, cols, qs_str, sc_str, alpha, limit,
        );
        let got = dev.read_f32(&gout).unwrap();
        let g_cpu = dubu_core::cpu_matvec_f32(&g_deq, &x, rows, cols, 1);
        let u_cpu = dubu_core::cpu_matvec_f32(&u_deq, &x, rows, cols, 1);
        let exp: Vec<f32> = g_cpu
            .iter()
            .zip(u_cpu.iter())
            .map(|(&gv, &uv)| {
                let g = gv.min(limit);
                let u = uv.clamp(-limit, limit);
                let sig = 1.0 / (1.0 + (-alpha * g).exp());
                g * sig * (u + 1.0)
            })
            .collect();
        let diff = max_abs_diff(&got, &exp);
        assert!(diff < 1e-4, "fused q8_0 gate+up+swiglu_oai diff={diff}");
    }
}
