use super::super::common::*;
use crate::kernels::*;
use dubu_core::core::{quantize_q8_0_row, repack_q8_0};

#[test]
fn gpu_inkling2_fused_kernels_parity() {
    let dev = test_device();
    let eps = 1e-6f32;

    // 1) fused_dual_rms_norm_interleave_offset & _q8_1_offset
    {
        let batch = 2usize;
        let h = 128usize;
        let cur_off = h;
        let msg_off = 2 * h;
        let cur_pad: Vec<f32> = (0..(cur_off + batch * h))
            .map(|i| ((i as f32) * 0.11).sin() * 1.3)
            .collect();
        let msg_pad: Vec<f32> = (0..(msg_off + batch * h))
            .map(|i| ((i as f32) * 0.17).cos() * 0.9)
            .collect();
        let g_cur = dev.create_f32(&cur_pad);
        let g_msg = dev.create_f32(&msg_pad);
        let g_gcat = dev.empty_f32(batch * 2 * h);
        hyperconn::fused_dual_rms_norm_interleave_offset(
            &dev, &g_cur, cur_off, &g_msg, msg_off, &g_gcat, batch, h, eps,
        );
        let got_gcat = dev.read_f32(&g_gcat).unwrap();
        let mut cpu_gcat = vec![0.0f32; batch * 2 * h];
        for t in 0..batch {
            let c_sl = &cur_pad[cur_off + t * h..cur_off + (t + 1) * h];
            let m_sl = &msg_pad[msg_off + t * h..msg_off + (t + 1) * h];
            let inv_c = 1.0 / (c_sl.iter().map(|v| v * v).sum::<f32>() / (h as f32) + eps).sqrt();
            let inv_m = 1.0 / (m_sl.iter().map(|v| v * v).sum::<f32>() / (h as f32) + eps).sqrt();
            for j in 0..h {
                cpu_gcat[t * 2 * h + j] = c_sl[j] * inv_c;
                cpu_gcat[t * 2 * h + h + j] = m_sl[j] * inv_m;
            }
        }
        assert!(
            max_abs_diff(&got_gcat, &cpu_gcat) < 1e-5,
            "fused_dual_rms_norm_interleave_offset diff={}",
            max_abs_diff(&got_gcat, &cpu_gcat)
        );

        let ref_qs = dev.empty_u32((batch * 2 * h / 4).next_multiple_of(4));
        let ref_sc = dev.empty_f32(batch * 2 * h / 32);
        gemv::quantize_f32_to_q8_1(&dev, &g_gcat, &ref_qs, &ref_sc, batch, 2 * h);

        let got_qs = dev.empty_u32((batch * 2 * h / 4).next_multiple_of(4));
        let got_sc = dev.empty_f32(batch * 2 * h / 32);
        hyperconn::fused_dual_rms_norm_interleave_q8_1_offset(
            &dev, &g_cur, cur_off, &g_msg, msg_off, &got_qs, &got_sc, batch, h, eps,
        );
        assert_eq!(
            dev.read_u32(&got_qs).unwrap(),
            dev.read_u32(&ref_qs).unwrap(),
            "fused_dual_rms_norm_interleave_q8_1_offset qs mismatch"
        );
        assert!(
            max_abs_diff(
                &dev.read_f32(&got_sc).unwrap(),
                &dev.read_f32(&ref_sc).unwrap()
            ) < 1e-6
        );
    }

    // 2) rms_norm_to_q8_1_offset
    {
        let rows = 2usize;
        let cols = 128usize;
        let x_off = cols;
        let x_pad: Vec<f32> = (0..(x_off + rows * cols))
            .map(|i| ((i as f32) * 0.19).sin() * 1.5)
            .collect();
        let w: Vec<f32> = (0..cols)
            .map(|i| 0.7 + 0.25 * ((i as f32) * 0.09).cos())
            .collect();
        let g_x_pad = dev.create_f32(&x_pad);
        let g_x = dev.create_f32(&x_pad[x_off..]);
        let g_w = dev.create_f32(&w);
        let ref_f32 = dev.empty_f32(rows * cols);
        norm::rms_norm(&dev, &g_x, &g_w, &ref_f32, rows, cols, eps);
        let ref_qs = dev.empty_u32((rows * cols / 4).next_multiple_of(4));
        let ref_sc = dev.empty_f32(rows * cols / 32);
        gemv::quantize_f32_to_q8_1(&dev, &ref_f32, &ref_qs, &ref_sc, rows, cols);

        let got_f32 = dev.empty_f32(rows * cols);
        let got_qs = dev.empty_u32((rows * cols / 4).next_multiple_of(4));
        let got_sc = dev.empty_f32(rows * cols / 32);
        norm::rms_norm_to_q8_1_offset(
            &dev,
            &g_x_pad,
            x_off,
            &g_w,
            Some(&got_f32),
            &got_qs,
            &got_sc,
            rows,
            cols,
            eps,
        );
        assert!(
            max_abs_diff(
                &dev.read_f32(&got_f32).unwrap(),
                &dev.read_f32(&ref_f32).unwrap()
            ) < 1e-5
        );
        assert_eq!(
            dev.read_u32(&got_qs).unwrap(),
            dev.read_u32(&ref_qs).unwrap()
        );
        assert!(
            max_abs_diff(
                &dev.read_f32(&got_sc).unwrap(),
                &dev.read_f32(&ref_sc).unwrap()
            ) < 1e-6
        );
    }

    // 3) l2_clip_rows_tau
    {
        let batch = 3usize;
        let heads = 4usize;
        let cols = 64usize;
        let thresh = 0.85f32;
        let x: Vec<f32> = (0..batch * heads * cols)
            .map(|i| ((i as f32) * 0.23).sin() * 0.4)
            .collect();
        let scale: Vec<f32> = (0..cols)
            .map(|i| 0.8 + 0.3 * ((i as f32) * 0.1).cos())
            .collect();
        let tau: Vec<f32> = vec![1.0, 1.35, 0.72];
        let g_x = dev.create_f32(&x);
        let g_sc = dev.create_f32(&scale);
        let g_tau = dev.create_f32(&tau);
        let g_out = dev.empty_f32(batch * heads * cols);
        norm::l2_clip_rows_tau(
            &dev,
            &g_x,
            Some(&g_sc),
            Some(&g_tau),
            &g_out,
            batch * heads,
            cols,
            heads,
            thresh,
            eps,
        );
        let got = dev.read_f32(&g_out).unwrap();
        let mut cpu = vec![0.0f32; batch * heads * cols];
        for (b, &tau_b) in tau.iter().enumerate().take(batch) {
            for h in 0..heads {
                let row = b * heads + h;
                let sl = &x[row * cols..(row + 1) * cols];
                let norm_v = (sl.iter().map(|v| v * v).sum::<f32>() + eps).sqrt();
                let fac = (thresh / norm_v).min(1.0) * tau_b;
                for c in 0..cols {
                    cpu[row * cols + c] = sl[c] * scale[c] * fac;
                }
            }
        }
        assert!(max_abs_diff(&got, &cpu) < 1e-5);
    }

    // 4) gemv_q8_0_loop_blend_b1 + loop_gate_blend_offset
    if dev.supports_native_dp4a && dev.supports_f16 && dev.profile.plane_dim == 32 {
        let rows = 128usize;
        let cols = 128usize;
        let cur_off = rows;
        let msg_off = rows * 2;
        let out_off = rows;
        let cur_pad: Vec<f32> = (0..(cur_off + rows))
            .map(|i| ((i as f32) * 0.09).sin())
            .collect();
        let msg_pad: Vec<f32> = (0..(msg_off + rows))
            .map(|i| ((i as f32) * 0.13).cos())
            .collect();
        let gate: Vec<f32> = (0..cols).map(|i| ((i as f32) * 0.21).sin() * 1.1).collect();
        let pack_q8 = |seed: f32| {
            let mut raw = Vec::new();
            for r in 0..rows {
                let vals: Vec<f32> = (0..cols)
                    .map(|c| (((r * 17 + c * 5) as f32) * seed).sin() * 0.35)
                    .collect();
                raw.extend_from_slice(&quantize_q8_0_row(&vals).unwrap());
            }
            let rep = repack_q8_0(&raw, rows, cols).unwrap();
            (
                dev.create_u32(&rep.qs),
                dev.create_u32(&rep.scales),
                cols / 4,
                rep.scales_per_row_u32,
            )
        };
        let (g_qs, g_sc, qrs, spr) = pack_q8(0.11);
        let (f_qs, f_sc, _, _) = pack_q8(0.19);
        let g_cur = dev.create_f32(&cur_pad);
        let g_msg = dev.create_f32(&msg_pad);
        let g_gate = dev.create_f32(&gate);

        let ref_xq = dev.empty_u32((cols / 4).next_multiple_of(4));
        let ref_xs = dev.empty_f32(cols / 32);
        gemv::quantize_f32_to_q8_1(&dev, &g_gate, &ref_xq, &ref_xs, 1, cols);
        let ref_gain = dev.empty_f32(rows);
        let ref_forget = dev.empty_f32(rows);
        gemv::gemv_q8_0_q8_1_b1(
            &dev, &g_qs, &g_sc, &ref_xq, &ref_xs, &ref_gain, rows, cols, qrs, spr,
        );
        gemv::gemv_q8_0_q8_1_b1(
            &dev,
            &f_qs,
            &f_sc,
            &ref_xq,
            &ref_xs,
            &ref_forget,
            rows,
            cols,
            qrs,
            spr,
        );
        let ref_out = dev.empty_f32(out_off + rows);
        hyperconn::loop_gate_blend_offset(
            &dev,
            &g_cur,
            cur_off,
            &g_msg,
            msg_off,
            &ref_forget,
            &ref_gain,
            &ref_out,
            out_off,
            rows,
        );

        let got_out = dev.empty_f32(out_off + rows);
        gemv::gemv_q8_0_loop_blend_b1(
            &dev, &g_qs, &g_sc, &f_qs, &f_sc, &g_gate, &g_cur, cur_off, &g_msg, msg_off, &got_out,
            out_off, rows, cols, qrs, spr,
        );
        let ref_v = dev.read_f32(&ref_out).unwrap();
        let got_v = dev.read_f32(&got_out).unwrap();
        assert!(
            max_abs_diff(&got_v[out_off..], &ref_v[out_off..]) < 1e-4,
            "gemv_q8_0_loop_blend_b1 diff={}",
            max_abs_diff(&got_v[out_off..], &ref_v[out_off..])
        );
    }
}

#[test]
fn gpu_fwht_block32_parity() {
    let dev = test_device();
    let n = 512usize;
    let x: Vec<f32> = (0..n)
        .map(|i| ((i as f32) * 0.037).sin() * 2.1 + ((i as f32) * 0.11).cos() * 0.4)
        .collect();
    let mut cpu_ref = x.clone();
    dubu_core::core::fwht_blocks32(&mut cpu_ref).unwrap();

    let gx = dev.create_f32(&x);
    let go_shared = dev.empty_f32(n);
    quant::fwht_block32_shared(&dev, &gx, &go_shared, n);
    let gpu_shared = dev.read_f32(&go_shared).unwrap();
    assert!(
        max_abs_diff(&gpu_shared, &cpu_ref) < 1e-4,
        "fwht shared diff={}",
        max_abs_diff(&gpu_shared, &cpu_ref)
    );

    let go_shuf = dev.empty_f32(n);
    quant::fwht_block32_shuffle(&dev, &gx, &go_shuf, n);
    let gpu_shuf = dev.read_f32(&go_shuf).unwrap();
    assert!(
        max_abs_diff(&gpu_shuf, &cpu_ref) < 1e-4,
        "fwht shuffle diff={}",
        max_abs_diff(&gpu_shuf, &cpu_ref)
    );
}

#[test]
fn gpu_uma_quant_all_formats_parity() {
    let dev = test_device();
    let rows = 13usize; // non-multiple of 4 to test Row-Quad tail bounds
    let cols = 256usize;
    let w: Vec<f32> = (0..rows * cols)
        .map(|i| {
            let base = ((i as f32) * 0.0173).sin() * 0.25 + ((i as f32) * 0.043).cos() * 0.15;
            if i % 89 == 5 { base * 8.0 } else { base }
        })
        .collect();
    let x: Vec<f32> = (0..cols)
        .map(|c| ((c as f32) * 0.029).cos() * 0.9 + ((c as f32) * 0.07).sin() * 0.2)
        .collect();
    let mut x_rot = x.clone();
    dubu_core::core::fwht_blocks32(&mut x_rot).unwrap();

    let gx = dev.create_f32(&x);
    let gx_rot = dev.create_f32(&x_rot);
    let gout = dev.empty_f32(rows);

    // 5. U_PROG24 (Draft B=1 & Verify B=4)
    {
        let q = dubu_core::core::quantize_uprog24(&w, rows, cols).unwrap();
        let mut rec_d = vec![0.0f32; rows * cols];
        let mut rec_f = vec![0.0f32; rows * cols];
        for r in 0..rows {
            dubu_core::core::dequantize_uprog24_row(
                &q,
                r,
                &mut rec_d[r * cols..(r + 1) * cols],
                true,
            )
            .unwrap();
            dubu_core::core::dequantize_uprog24_row(
                &q,
                r,
                &mut rec_f[r * cols..(r + 1) * cols],
                false,
            )
            .unwrap();
        }
        let cpu_d = dubu_core::core::cpu_matvec_f32(&rec_d, &x, rows, cols, 1);
        let g_hi = dev.create_u32(&q.plane_hi);
        let g_lo = dev.create_u32(&q.plane_lo);
        let g_sc = dev.create_u32(&q.scales);

        quant::gemv_uprog24_draft(&dev, &g_hi, &g_sc, &gx_rot, &gout, rows, cols);
        let gpu_d = dev.read_f32(&gout).unwrap();
        assert!(
            max_abs_diff(&gpu_d, &cpu_d) < 1e-3,
            "uprog24 draft diff={}",
            max_abs_diff(&gpu_d, &cpu_d)
        );

        let batch = 4usize;
        let xb: Vec<f32> = (0..batch * cols)
            .map(|i| ((i as f32) * 0.031).sin())
            .collect();
        let mut xb_rot = xb.clone();
        dubu_core::core::fwht_blocks32(&mut xb_rot).unwrap();
        let cpu_f = dubu_core::core::cpu_matvec_f32(&rec_f, &xb, rows, cols, batch);
        let g_xb = dev.create_f32(&xb_rot);
        let g_outb = dev.empty_f32(batch * rows);
        quant::gemv_uprog24_verify(&dev, &g_hi, &g_lo, &g_sc, &g_xb, &g_outb, rows, cols, batch);
        let gpu_f = dev.read_f32(&g_outb).unwrap();
        assert!(
            max_abs_diff(&gpu_f, &cpu_f) < 1e-3,
            "uprog24 verify b4 diff={}",
            max_abs_diff(&gpu_f, &cpu_f)
        );

        if dev.supports_native_dp4a && dev.supports_f16 && dev.plane_size_min >= 16 {
            let cpu_f_1 = dubu_core::core::cpu_matvec_f32(&rec_f, &x, rows, cols, 1);
            let g_xq8_qs = dev.empty_u32((cols / 4).next_multiple_of(4));
            let g_xq8_sc = dev.empty_f32(cols / 32);
            quant::fwht_rows_block32_q8_1(&dev, &gx, &g_xq8_qs, &g_xq8_sc, cols);
            quant::gemv_uprog24_full_q8_1_dp4a(
                &dev, &g_hi, &g_lo, &g_sc, &g_xq8_qs, &g_xq8_sc, &gout, rows, cols,
            );
            let gpu_dp4a = dev.read_f32(&gout).unwrap();
            let diff = max_abs_diff(&gpu_dp4a, &cpu_f_1);
            assert!(diff < 0.05, "uprog24 dp4a diff={diff}");
        }
    }

    // 8. KV_Q4_H Barrier-Free FlashAttention parity vs CPU online softmax over quantized KV
    {
        let n_heads = 4usize;
        let n_kv_heads = 2usize;
        let hd = 128usize;
        let block_size = 16usize;
        let kv_len = 40usize;
        let row_stride_u32 = 17usize;
        let n_blocks = kv_len.div_ceil(block_size);

        let q_vec: Vec<f32> = (0..n_heads * hd)
            .map(|i| ((i as f32) * 0.09).sin() * 0.5)
            .collect();
        let mut q_rot = q_vec.clone();
        dubu_core::core::fwht_blocks32(&mut q_rot).unwrap();

        let mut k_raw = Vec::with_capacity(n_blocks * block_size * n_kv_heads * row_stride_u32);
        let mut v_raw = Vec::with_capacity(n_blocks * block_size * n_kv_heads * row_stride_u32);
        let mut k_rec = vec![0.0f32; kv_len * n_kv_heads * hd];
        let mut v_rec = vec![0.0f32; kv_len * n_kv_heads * hd];

        for pos in 0..(n_blocks * block_size) {
            for kh in 0..n_kv_heads {
                let kf: Vec<f32> = (0..hd)
                    .map(|d| (((pos * 13 + kh * 7 + d) as f32) * 0.05).sin() * 0.7)
                    .collect();
                let vf: Vec<f32> = (0..hd)
                    .map(|d| (((pos * 17 + kh * 11 + d) as f32) * 0.04).cos() * 0.6)
                    .collect();
                let kq = dubu_core::core::quantize_kv_q4_h_row(&kf).unwrap();
                let vq = dubu_core::core::quantize_kv_q4_h_row(&vf).unwrap();
                k_raw.extend_from_slice(&kq);
                v_raw.extend_from_slice(&vq);
                if pos < kv_len {
                    let base = (pos * n_kv_heads + kh) * hd;
                    dubu_core::core::dequantize_kv_q4_h_row(&kq, &mut k_rec[base..base + hd])
                        .unwrap();
                    dubu_core::core::dequantize_kv_q4_h_row(&vq, &mut v_rec[base..base + hd])
                        .unwrap();
                }
            }
        }

        let bt: Vec<u32> = (0..n_blocks as u32).collect();
        let g_qr = dev.create_f32(&q_rot);
        let g_bt = dev.create_u32(&bt);
        let g_kc = dev.create_u32(&k_raw);
        let g_vc = dev.create_u32(&v_raw);
        let g_or = dev.empty_f32(n_heads * hd);
        let g_o = dev.empty_f32(n_heads * hd);
        let scale = 1.0f32 / (hd as f32).sqrt();

        quant::flash_attention_kv_q4h(
            &dev,
            &g_qr,
            &g_bt,
            &g_kc,
            &g_vc,
            &g_or,
            1,
            kv_len - 1,
            n_heads,
            n_kv_heads,
            hd,
            block_size,
            row_stride_u32,
            scale,
        );
        quant::fwht_block32_shared(&dev, &g_or, &g_o, n_heads * hd);
        let gpu_fa = dev.read_f32(&g_o).unwrap();

        let mut cpu_fa = vec![0.0f32; n_heads * hd];
        for h in 0..n_heads {
            let kh = h / (n_heads / n_kv_heads);
            let mut scores = vec![0.0f32; kv_len];
            let mut mx = f32::NEG_INFINITY;
            for (pos, sc_slot) in scores.iter_mut().enumerate().take(kv_len) {
                let kb = (pos * n_kv_heads + kh) * hd;
                let mut dot = 0.0f32;
                for d in 0..hd {
                    dot += q_vec[h * hd + d] * k_rec[kb + d];
                }
                *sc_slot = dot * scale;
                mx = mx.max(*sc_slot);
            }
            let exps: Vec<f32> = scores.iter().map(|s| (s - mx).exp()).collect();
            let sum: f32 = exps.iter().sum();
            for (pos, &ev) in exps.iter().enumerate().take(kv_len) {
                let p = ev / sum;
                let vb = (pos * n_kv_heads + kh) * hd;
                for d in 0..hd {
                    cpu_fa[h * hd + d] += p * v_rec[vb + d];
                }
            }
        }
        assert!(
            max_abs_diff(&gpu_fa, &cpu_fa) < 1e-3,
            "kv_q4h fa diff={}",
            max_abs_diff(&gpu_fa, &cpu_fa)
        );

        // Split-K Flash-Decoding parity (n_splits = 4)
        let n_splits = 4usize;
        let g_pout = dev.empty_f32(n_heads * n_splits * hd);
        let g_pml = dev.empty_f32(n_heads * n_splits * 2);
        let g_or_sp = dev.empty_f32(n_heads * hd);
        let g_o_sp = dev.empty_f32(n_heads * hd);
        quant::flash_attention_kv_q4h_split(
            &dev,
            &g_qr,
            &g_bt,
            &g_kc,
            &g_vc,
            &g_pout,
            &g_pml,
            &g_or_sp,
            1,
            kv_len - 1,
            n_heads,
            n_kv_heads,
            hd,
            block_size,
            row_stride_u32,
            scale,
            n_splits,
        );
        quant::fwht_block32_shared(&dev, &g_or_sp, &g_o_sp, n_heads * hd);
        let gpu_fa_sp = dev.read_f32(&g_o_sp).unwrap();
        assert!(
            max_abs_diff(&gpu_fa_sp, &cpu_fa) < 1e-3,
            "kv_q4h split fa diff={}",
            max_abs_diff(&gpu_fa_sp, &cpu_fa)
        );
    }
}
