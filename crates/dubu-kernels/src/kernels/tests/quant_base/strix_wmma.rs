use super::super::common::*;
use crate::kernels::*;
use dubu_core::core::{DType, dequantize_row, quantize_q8_0_row};

#[test]
fn gpu_strix_uma_wmma_kernels_parity() {
    let dev = test_device();

    // 1. Gated DeltaNet step + fused_gates parity (Wave32 vec4 / Wave64 / fallback)
    {
        let nkh = 2usize;
        let nvh = 4usize;
        let dk = 128usize;
        let dv = 64usize;
        for &batch in &[1usize, 3usize] {
            let q: Vec<f32> = (0..batch * nkh * dk)
                .map(|i| (((i * 17 + 3) % 41) as f32 - 20.0) * 0.03)
                .collect();
            let k: Vec<f32> = (0..batch * nkh * dk)
                .map(|i| (((i * 23 + 5) % 43) as f32 - 21.0) * 0.03)
                .collect();
            let v: Vec<f32> = (0..batch * nvh * dv)
                .map(|i| (((i * 13 + 7) % 37) as f32 - 18.0) * 0.04)
                .collect();
            let ba: Vec<f32> = (0..batch * 2 * nvh)
                .map(|i| (((i * 11 + 1) % 29) as f32 - 14.0) * 0.08)
                .collect();
            let dt_bias: Vec<f32> = (0..nvh).map(|i| -0.2 + 0.1 * i as f32).collect();
            let ssm_a: Vec<f32> = (0..nvh).map(|i| -0.05 * (1.0 + i as f32)).collect();
            let init_s: Vec<f32> = (0..nvh * dv * dk)
                .map(|i| (((i * 7 + 9) % 31) as f32 - 15.0) * 0.01)
                .collect();
            let q_scale = 1.0f32 / (dk as f32).sqrt();

            let mut cpu_s = init_s.clone();
            let mut cpu_out = vec![0.0f32; batch * nvh * dv];
            for t in 0..batch {
                for vh in 0..nvh {
                    let kh = vh % nkh;
                    let b_raw = ba[t * 2 * nvh + vh];
                    let b_val = 1.0f32 / (1.0f32 + (-b_raw).exp());
                    let a_in = ba[t * 2 * nvh + nvh + vh] + dt_bias[vh];
                    let sp = a_in.max(0.0) + (1.0 + (-a_in.abs()).exp()).ln();
                    let g_val = (sp * ssm_a[vh]).exp();

                    let q_off = (t * nkh + kh) * dk;
                    let k_off = (t * nkh + kh) * dk;
                    let v_off = (t * nvh + vh) * dv;
                    for j in 0..dv {
                        let st_off = (vh * dv + j) * dk;
                        let mut pred = 0.0f32;
                        for i in 0..dk {
                            cpu_s[st_off + i] *= g_val;
                            pred += cpu_s[st_off + i] * k[k_off + i];
                        }
                        let delta = b_val * (v[v_off + j] - pred);
                        let mut y = 0.0f32;
                        for i in 0..dk {
                            cpu_s[st_off + i] += k[k_off + i] * delta;
                            y += cpu_s[st_off + i] * q[q_off + i];
                        }
                        cpu_out[v_off + j] = y * q_scale;
                    }
                }
            }

            if dev.profile.plane_dim == 64 || dev.profile.plane_dim == 32 {
                let gq = dev.create_f32(&q);
                let gk = dev.create_f32(&k);
                let gv = dev.create_f32(&v);
                let gba = dev.create_f32(&ba);
                let gdt = dev.create_f32(&dt_bias);
                let gsa = dev.create_f32(&ssm_a);
                let gs = dev.create_f32(&init_s);
                let gout = dev.empty_f32(batch * nvh * dv);
                deltanet::gated_delta_rule_step_fused_gates(
                    &dev, &gq, &gk, &gv, &gba, &gdt, &gsa, &gs, &gout, batch, nkh, nvh, dk, dv,
                    q_scale,
                );
                let got = dev.read_f32(&gout).unwrap();
                let got_s = dev.read_f32(&gs).unwrap();
                let err_o = max_abs_diff(&got, &cpu_out);
                let err_s = max_abs_diff(&got_s, &cpu_s);
                assert!(
                    err_o < 5e-4 && err_s < 5e-4,
                    "deltanet fused_gates batch={batch} err_o={err_o} err_s={err_s}"
                );
            }
        }
    }

    // 2. MoE topk_softmax (256 experts, top-8)
    {
        let batch = 3usize;
        let n_exp = 256usize;
        let k_used = 8usize;
        let logits: Vec<f32> = (0..batch * n_exp)
            .map(|i| (((i * 29 + 11) % 257) as f32 - 128.0) * 0.05)
            .collect();
        let g_logits = dev.create_f32(&logits);
        let g_idx = dev.empty_u32(batch * k_used);
        let g_w = dev.empty_f32(batch * k_used);
        moe::moe_topk_softmax(
            &dev, &g_logits, &g_idx, &g_w, batch, n_exp, k_used, true, 1.5,
        );
        let got_idx = dev.read_u32(&g_idx).unwrap();
        let got_w = dev.read_f32(&g_w).unwrap();
        for t in 0..batch {
            let row = &logits[t * n_exp..(t + 1) * n_exp];
            let rmax = row.iter().copied().fold(f32::NEG_INFINITY, f32::max);
            let exps: Vec<f32> = row.iter().map(|v| (v - rmax).exp()).collect();
            let sum: f32 = exps.iter().sum();
            let mut pairs: Vec<(usize, f32)> = exps
                .iter()
                .enumerate()
                .map(|(i, p)| (i, *p / sum))
                .collect();
            pairs.sort_by(|a, b| b.1.total_cmp(&a.1).then_with(|| a.0.cmp(&b.0)));
            pairs.truncate(k_used);
            let wsum: f32 = pairs.iter().map(|(_, p)| *p).sum();
            for (s, (ei, ew)) in pairs.iter().enumerate() {
                assert_eq!(got_idx[t * k_used + s], *ei as u32);
                assert!((got_w[t * k_used + s] - (*ew / wsum * 1.5)).abs() < 1e-4);
            }
        }
    }

    // 3. Wave32/64 Short-K GEMV (cols=256 and cols=512) & grouped MoE h=2048, d_ff=512
    if dev.supports_f16 {
        let cols = 512usize;
        let rows = 96usize;
        let w: Vec<f32> = (0..rows * cols)
            .map(|i| (((i * 19 + 5) % 89) as f32 - 44.0) * 0.02)
            .collect();
        let x: Vec<f32> = (0..cols)
            .map(|i| (((i * 13 + 7) % 53) as f32 - 26.0) * 0.03)
            .collect();
        let mut q8_rows = Vec::new();
        let mut deq_w = vec![0.0f32; rows * cols];
        for r in 0..rows {
            let row_b = quantize_q8_0_row(&w[r * cols..(r + 1) * cols]).unwrap();
            dequantize_row(DType::Q8_0, &row_b, &mut deq_w[r * cols..(r + 1) * cols]).unwrap();
            q8_rows.extend_from_slice(&row_b);
        }
        let rep = dubu_core::core::repack_q8_0_bytes(&q8_rows, rows, cols, true).unwrap();
        let g_qs = dev.create_u32_from_vec_u8(rep.qs);
        let g_sc = dev.create_u32_from_vec_u8(rep.scales);
        let g_x = dev.create_f32(&x);
        let g_x_qs = dev.empty_u32(cols / 4);
        let g_x_sc = dev.empty_f32(cols / 32);
        let g_out = dev.empty_f32(rows);
        gemv::quantize_f32_to_q8_1(&dev, &g_x, &g_x_qs, &g_x_sc, 1, cols);
        gemv::gemv_q8_0_q8_1_b1(
            &dev,
            &g_qs,
            &g_sc,
            &g_x_qs,
            &g_x_sc,
            &g_out,
            rows,
            cols,
            rep.qs_row_stride_u32,
            rep.scales_per_row_u32,
        );
        let got = dev.read_f32(&g_out).unwrap();
        let cpu_ref = dubu_core::core::cpu_matvec_f32(&deq_w, &x, rows, cols, 1);
        let err = max_abs_diff(&got, &cpu_ref);
        assert!(err < 1e-1, "shortk gemv cols=512 err={err}");

        // 3b. Fused hc_up_collapse_q8_1_b1
        let hc = 4usize;
        let h = 128usize;
        let up_rows = hc * h;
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
        let u_rep = dubu_core::core::repack_q8_0_bytes(&u_q8, up_rows, cols, true).unwrap();
        let gu_qs = dev.create_u32_from_vec_u8(u_rep.qs);
        let gu_sc = dev.create_u32_from_vec_u8(u_rep.scales);
        let g_xn = dev.create_f32(&xn);
        let g_cur = dev.empty_f32(h);
        let g_oqs = dev.empty_u32(h / 4);
        let g_osc = dev.empty_f32(h / 32);
        if dev.profile.plane_dim >= 32 {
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
            let gate_cpu = dubu_core::core::cpu_matvec_f32(&u_deq, &x, up_rows, cols, 1);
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
            assert!(err_cur < 8e-2, "hc_up_collapse err={err_cur}");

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
                dubu_core::core::fwht_blocks32(&mut ref_fw).unwrap();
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
                assert!(err_fw < 5e-2, "hc_up_collapse fwht_q8_1 err={err_fw}");
                if dev.profile.plane_dim >= 32 {
                    let g_fw_sm = dev.empty_u32(h / 32);
                    gemv::gemv_q8_0_q8_1_hc_up_collapse_q8_1_fwht_blocksum_b1(
                        &dev,
                        &gu_qs,
                        &gu_sc,
                        &g_x_qs,
                        &g_x_sc,
                        &g_xn,
                        None,
                        None,
                        None,
                        Some((&g_fw_qs, &g_fw_sc, Some(&g_fw_sm))),
                        hc,
                        h,
                        cols,
                        u_rep.qs_row_stride_u32,
                        u_rep.scales_per_row_u32,
                    );
                    let qs_b = dev.read_u32(&g_fw_qs).unwrap();
                    let sm_b = dev.read_u32(&g_fw_sm).unwrap();
                    for b in 0..(h / 32) {
                        let mut s = 0i32;
                        for w_idx in 0..8 {
                            let w = qs_b[b * 8 + w_idx];
                            for k in 0..4 {
                                s += ((w >> (k * 8)) & 0xFF) as u8 as i8 as i32;
                            }
                        }
                        assert_eq!(sm_b[b] as i32, s, "hc_up_collapse blocksum blk={b}");
                    }
                }
            }
        }
    }

    // 4. QSA GPU block selector vs CPU reference
    {
        let batch = 2usize;
        let ratio = 4usize;
        let pos_start = 17usize;
        let total_len = pos_start + batch;
        let n_pools = total_len / ratio;
        let n_top_pools = 2usize;
        let max_sel = (n_top_pools * ratio + ratio).min(total_len);
        let mut scores = vec![0.0f32; batch * n_pools];
        for t in 0..batch {
            let pos_q = pos_start + t;
            for p in 0..n_pools {
                let blk_end = (p + 1) * ratio - 1;
                scores[t * n_pools + p] = if blk_end <= pos_q {
                    ((p * 7 + t * 3) % 13) as f32
                } else {
                    -1.0e30_f32
                };
            }
        }
        let gs = dev.create_f32(&scores);
        let g_pos = dev.empty_u32(batch * max_sel);
        let g_cnt = dev.empty_u32(batch);
        indexer::qsa_select_topk_blocks(
            &dev,
            &gs,
            &g_pos,
            &g_cnt,
            batch,
            pos_start,
            n_pools,
            n_top_pools,
            ratio,
            max_sel,
        );
        let got_pos = dev.read_u32(&g_pos).unwrap();
        let got_cnt = dev.read_u32(&g_cnt).unwrap();
        let tail_start = n_pools * ratio;
        for t in 0..batch {
            let pos_q = pos_start + t;
            let mut expected = Vec::new();
            for p in
                indexer::select_top_k_indices(&scores[t * n_pools..(t + 1) * n_pools], n_top_pools)
            {
                for r in 0..ratio {
                    let idx = p * ratio + r;
                    if idx <= pos_q {
                        expected.push(idx as u32);
                    }
                }
            }
            for idx in tail_start..=pos_q {
                expected.push(idx as u32);
            }
            expected.sort_unstable();
            expected.dedup();
            assert_eq!(got_cnt[t] as usize, expected.len());
            let mut got_row = got_pos[t * max_sel..t * max_sel + expected.len()].to_vec();
            got_row.sort_unstable();
            assert_eq!(got_row, expected);
        }
    }

    // 5. 2-stage batched argmax & single-token embedding parity
    {
        let batch = 3usize;
        let vocab = 12345usize;
        let mut logits = vec![-5.0f32; batch * vocab];
        logits[9876] = 12.5;
        logits[vocab + 123] = 7.0;
        logits[vocab + 9999] = 7.0; // tie: 123 must win
        logits[2 * vocab + 12344] = 9.25;
        let gl = dev.create_f32(&logits);
        let go = dev.empty_u32(batch * 2);
        let pv = dev.empty_f32(batch * 256);
        let pi = dev.empty_u32(batch * 256);
        sampling::argmax_f32_batch_with_scratch(&dev, &gl, &pv, &pi, &go, batch, vocab);
        let got = dev.read_u32(&go).unwrap();
        assert_eq!(&got[..3], &[9876u32, 123u32, 12344u32]);

        let h = 128usize;
        let table: Vec<f32> = (0..4 * h).map(|i| i as f32 * 0.25).collect();
        let gt = dev.create_f32(&table);
        let gemb = dev.empty_f32(h);
        embedding::embedding_f32_single(&dev, &gt, 2, &gemb, h);
        let got_emb = dev.read_f32(&gemb).unwrap();
        assert!(max_abs_diff(&got_emb, &table[2 * h..3 * h]) < 1e-6);
    }
}
