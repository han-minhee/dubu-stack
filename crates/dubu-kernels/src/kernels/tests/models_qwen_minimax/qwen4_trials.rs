use super::super::common::*;
use crate::kernels::*;
use dubu_core::core::{DType, dequantize_row, quantize_q8_0_row};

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
            let cpu = dubu_core::core::cpu_matvec_f32(&w_round, &x, rows, cols, batch);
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
        let u_rep = dubu_core::core::repack_q8_0_bytes(&u_q8, up_rows, cols, true).unwrap();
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
                dubu_core::core::fwht_blocks32(&mut ref_fw).unwrap();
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
        let rep = dubu_core::core::repack_q8_0_bytes(&u_q8, up_rows, hc_lr, true).unwrap();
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
        let gates_cpu = dubu_core::core::cpu_matvec_f32(&u_deq, &x_f32, up_rows, hc_lr, batch);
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
            let rep = dubu_core::core::repack_q8_0_bytes(&raw, total_rows, cols, true).unwrap();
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
                let gv = dubu_core::core::cpu_matvec_f32(
                    &g_deq[e * d_ff * h..(e + 1) * d_ff * h],
                    xr,
                    d_ff,
                    h,
                    1,
                );
                let uv = dubu_core::core::cpu_matvec_f32(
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
                let dv = dubu_core::core::cpu_matvec_f32(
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
