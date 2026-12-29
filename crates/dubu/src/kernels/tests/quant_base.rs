use super::common::*;
use crate::core::{
    DType, dequantize_q5_k_row, dequantize_repacked_q5_k_row, dequantize_repacked_q6_k_row,
    dequantize_row, f32_to_f16_bits, quantize_q4_0_row, quantize_q4_k_row, quantize_q8_0_row,
    repack_q4_0, repack_q4_k, repack_q5_k, repack_q6_k, repack_q8_0,
};
use crate::kernels::*;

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
    crate::core::fwht_blocks32(&mut cpu_ref).unwrap();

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
    crate::core::fwht_blocks32(&mut x_rot).unwrap();

    let gx = dev.create_f32(&x);
    let gx_rot = dev.create_f32(&x_rot);
    let gout = dev.empty_f32(rows);

    // 5. U_PROG24 (Draft B=1 & Verify B=4)
    {
        let q = crate::core::quantize_uprog24(&w, rows, cols).unwrap();
        let mut rec_d = vec![0.0f32; rows * cols];
        let mut rec_f = vec![0.0f32; rows * cols];
        for r in 0..rows {
            crate::core::dequantize_uprog24_row(&q, r, &mut rec_d[r * cols..(r + 1) * cols], true)
                .unwrap();
            crate::core::dequantize_uprog24_row(&q, r, &mut rec_f[r * cols..(r + 1) * cols], false)
                .unwrap();
        }
        let cpu_d = crate::core::cpu_matvec_f32(&rec_d, &x, rows, cols, 1);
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
        crate::core::fwht_blocks32(&mut xb_rot).unwrap();
        let cpu_f = crate::core::cpu_matvec_f32(&rec_f, &xb, rows, cols, batch);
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
            let cpu_f_1 = crate::core::cpu_matvec_f32(&rec_f, &x, rows, cols, 1);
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
        crate::core::fwht_blocks32(&mut q_rot).unwrap();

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
                let kq = crate::core::quantize_kv_q4_h_row(&kf).unwrap();
                let vq = crate::core::quantize_kv_q4_h_row(&vf).unwrap();
                k_raw.extend_from_slice(&kq);
                v_raw.extend_from_slice(&vq);
                if pos < kv_len {
                    let base = (pos * n_kv_heads + kh) * hd;
                    crate::core::dequantize_kv_q4_h_row(&kq, &mut k_rec[base..base + hd]).unwrap();
                    crate::core::dequantize_kv_q4_h_row(&vq, &mut v_rec[base..base + hd]).unwrap();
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
            let rep = crate::core::repack::repack_q8_0_multi_into(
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
        && dev.profile.family == crate::core::TargetFamily::AmdRdnaUma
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
        let rep = crate::core::repack_q8_0_bytes(&raw, rows, hc_lr, true).unwrap();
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
        let rep = crate::core::repack_q8_0_bytes(&q8_rows, rows, cols, true).unwrap();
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
        let cpu_ref = crate::core::cpu_matvec_f32(&deq_w, &x, rows, cols, 1);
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
        let u_rep = crate::core::repack_q8_0_bytes(&u_q8, up_rows, cols, true).unwrap();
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
            let gate_cpu = crate::core::cpu_matvec_f32(&u_deq, &x, up_rows, cols, 1);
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
                crate::core::fwht_blocks32(&mut ref_fw).unwrap();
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

#[test]
fn gpu_strix_uma_fused_kernels_parity() {
    let dev = test_device();

    // 1. FlashAttention WMMA prefill (F16/Q8_0, hd=128/256/512, SWA window, sinks) & Split-K GQA4/hd=512
    {
        for &hd in &[128usize, 256, 512] {
            let batch = 35usize;
            let n_heads = 8usize;
            let n_kv_heads = 2usize;
            let block_size = 16usize;
            let n_blocks = batch.div_ceil(block_size);
            let kv_q8 = hd == 256;
            let window_size = if hd == 256 { 17usize } else { 0usize };
            let use_sinks = hd == 128;

            let q_all: Vec<f32> = (0..batch * n_heads * hd)
                .map(|i| ((i as f32) * 0.031).sin() * 0.4)
                .collect();
            let k_all: Vec<f32> = (0..batch * n_kv_heads * hd)
                .map(|i| ((i as f32) * 0.023).cos() * 0.4)
                .collect();
            let v_all: Vec<f32> = (0..batch * n_kv_heads * hd)
                .map(|i| ((i as f32) * 0.019).sin() * 0.4)
                .collect();
            let sinks: Vec<f32> = (0..n_heads).map(|h| -0.5 + (h as f32) * 0.25).collect();

            let row_stride_u32 = if kv_q8 { (hd / 32) * 9 } else { hd / 2 };
            let row_words = row_stride_u32;
            let total_words = n_blocks * block_size * n_kv_heads * row_words;
            let gq = dev.create_f32(&q_all);
            let gk = dev.create_f32(&k_all);
            let gv = dev.create_f32(&v_all);
            let gbt = dev.create_u32(&(0..n_blocks as u32).collect::<Vec<_>>());
            let kc = dev.empty_u32(total_words);
            let vc = dev.empty_u32(total_words);
            let qs_dummy = dev.create_f32(&vec![1.0f32; hd]);
            rope::fused_rope_kv_write_ex(
                &dev,
                &gq,
                &gk,
                &gv,
                None,
                None,
                &gbt,
                &kc,
                &vc,
                0,
                batch,
                n_heads,
                n_kv_heads,
                hd,
                block_size,
                row_stride_u32,
                1e-5,
                kv_q8,
                rope::RopeConfig {
                    rot_dim: 0,
                    rope_offset: 0,
                    theta: 10000.0,
                    neox: true,
                    inverse: false,
                    custom_freqs: None,
                    v_rms_norm: false,
                    tie_k_v: false,
                    write_kv: true,
                },
            );
            let _ = &qs_dummy;
            let gsinks = dev.create_f32(&sinks);
            let gout = dev.empty_f32(batch * n_heads * hd);
            let split_buf = dev.empty_f32(8 * n_heads * (hd + 2));
            let scale = 1.0f32 / (hd as f32).sqrt();
            attention::flash_attention_ex_with_split(
                &dev,
                &gq,
                &gbt,
                &kc,
                &vc,
                &gout,
                Some(&split_buf),
                0,
                batch,
                n_heads,
                n_kv_heads,
                hd,
                block_size,
                row_stride_u32,
                kv_q8,
                attention::AttnConfig {
                    scale,
                    window_size,
                    sinks: if use_sinks { Some(&gsinks) } else { None },
                },
            );
            let gpu_out = dev.read_f32(&gout).unwrap();

            let gqa = n_heads / n_kv_heads;
            let mut cpu_out = vec![0.0f32; batch * n_heads * hd];
            for t in 0..batch {
                let lo = if window_size > 0 && t + 1 > window_size {
                    t + 1 - window_size
                } else {
                    0
                };
                for h in 0..n_heads {
                    let kvh = h / gqa;
                    let q_t = &q_all[(t * n_heads + h) * hd..(t * n_heads + h + 1) * hd];
                    let mut scores = Vec::with_capacity(t + 1 - lo);
                    let mut mx = if use_sinks {
                        sinks[h]
                    } else {
                        f32::NEG_INFINITY
                    };
                    for tk in lo..=t {
                        let kt =
                            &k_all[(tk * n_kv_heads + kvh) * hd..(tk * n_kv_heads + kvh + 1) * hd];
                        let sc = q_t.iter().zip(kt.iter()).map(|(a, b)| a * b).sum::<f32>() * scale;
                        mx = mx.max(sc);
                        scores.push(sc);
                    }
                    let mut denom = if use_sinks {
                        (sinks[h] - mx).exp()
                    } else {
                        0.0f32
                    };
                    let exps: Vec<f32> = scores
                        .iter()
                        .map(|s| {
                            let e = (s - mx).exp();
                            denom += e;
                            e
                        })
                        .collect();
                    for d in 0..hd {
                        let mut acc = 0.0f32;
                        for (i, &e) in exps.iter().enumerate() {
                            let tk = lo + i;
                            acc += (e / denom) * v_all[(tk * n_kv_heads + kvh) * hd + d];
                        }
                        cpu_out[(t * n_heads + h) * hd + d] = acc;
                    }
                }
            }
            let diff = max_abs_diff(&gpu_out, &cpu_out);
            let tol = if kv_q8 { 2.5e-2 } else { 1e-2 };
            assert!(diff < tol, "flash_attn prefill wmma hd={hd} diff={diff}");
        }

        // Decode Split-K GQA4 (hd=128) & Pair (hd=512)
        for &(n_heads, n_kv_heads, hd) in &[(16usize, 4usize, 128usize), (4usize, 2usize, 512usize)]
        {
            let kv_len = 280usize;
            let block_size = 16usize;
            let n_blocks = kv_len.div_ceil(block_size);
            let row_stride_u32 = hd / 2;
            let k_all: Vec<f32> = (0..kv_len * n_kv_heads * hd)
                .map(|i| ((i as f32) * 0.013).sin() * 0.45)
                .collect();
            let v_all: Vec<f32> = (0..kv_len * n_kv_heads * hd)
                .map(|i| ((i as f32) * 0.017).cos() * 0.45)
                .collect();
            let q_last: Vec<f32> = (0..n_heads * hd)
                .map(|i| ((i as f32) * 0.029).sin() * 0.5)
                .collect();
            let gk = dev.create_f32(&k_all);
            let gv = dev.create_f32(&v_all);
            let gq_all = dev.create_f32(&vec![0.0f32; kv_len * n_heads * hd]);
            let gbt = dev.create_u32(&(0..n_blocks as u32).collect::<Vec<_>>());
            let kc = dev.empty_u32(n_blocks * block_size * n_kv_heads * row_stride_u32);
            let vc = dev.empty_u32(n_blocks * block_size * n_kv_heads * row_stride_u32);
            rope::fused_rope_kv_write_ex(
                &dev,
                &gq_all,
                &gk,
                &gv,
                None,
                None,
                &gbt,
                &kc,
                &vc,
                0,
                kv_len,
                n_heads,
                n_kv_heads,
                hd,
                block_size,
                row_stride_u32,
                1e-5,
                false,
                rope::RopeConfig::standard(0, 10000.0, true),
            );
            let gq = dev.create_f32(&q_last);
            let gout = dev.empty_f32(n_heads * hd);
            let split_buf = dev.empty_f32(16 * n_heads * (hd + 2));
            let scale = 1.0f32 / (hd as f32).sqrt();
            attention::flash_attention_ex_with_split(
                &dev,
                &gq,
                &gbt,
                &kc,
                &vc,
                &gout,
                Some(&split_buf),
                kv_len - 1,
                1,
                n_heads,
                n_kv_heads,
                hd,
                block_size,
                row_stride_u32,
                false,
                attention::AttnConfig {
                    scale,
                    window_size: 0,
                    sinks: None,
                },
            );
            let gpu_out = dev.read_f32(&gout).unwrap();
            let gqa = n_heads / n_kv_heads;
            let mut cpu_out = vec![0.0f32; n_heads * hd];
            for h in 0..n_heads {
                let kvh = h / gqa;
                let qh = &q_last[h * hd..(h + 1) * hd];
                let mut scores = Vec::with_capacity(kv_len);
                let mut mx = f32::NEG_INFINITY;
                for tk in 0..kv_len {
                    let kt = &k_all[(tk * n_kv_heads + kvh) * hd..(tk * n_kv_heads + kvh + 1) * hd];
                    let sc = qh.iter().zip(kt.iter()).map(|(a, b)| a * b).sum::<f32>() * scale;
                    mx = mx.max(sc);
                    scores.push(sc);
                }
                let exps: Vec<f32> = scores.iter().map(|s| (s - mx).exp()).collect();
                let sum: f32 = exps.iter().sum();
                for d in 0..hd {
                    let mut acc = 0.0f32;
                    for (tk, &e) in exps.iter().enumerate() {
                        acc += (e / sum) * v_all[(tk * n_kv_heads + kvh) * hd + d];
                    }
                    cpu_out[h * hd + d] = acc;
                }
            }
            let diff = max_abs_diff(&gpu_out, &cpu_out);
            assert!(diff < 5e-3, "split-K decode hd={hd} diff={diff}");
        }
    }

    // 2. General KV_Q4_H (hd=256/512, window_size, sinks, split-K) + fused_rope_fwht_kv_q4h_write_ex
    {
        for &hd in &[128usize, 256, 512] {
            let n_heads = 4usize;
            let n_kv_heads = 2usize;
            let block_size = 16usize;
            let kv_len = 160usize;
            let window_size = if hd == 256 { 48usize } else { 0usize };
            let use_sinks = hd == 512;
            let n_blocks = kv_len.div_ceil(block_size);
            let n_sub = hd / 32;
            let row_stride_u32 = n_sub.div_ceil(4) + n_sub * 4;

            let q_vec: Vec<f32> = (0..n_heads * hd)
                .map(|i| ((i as f32) * 0.05).sin() * 0.5)
                .collect();
            let mut q_rot = q_vec.clone();
            crate::core::fwht_blocks32(&mut q_rot).unwrap();
            let sinks: Vec<f32> = (0..n_heads).map(|h| -0.4 + 0.2 * (h as f32)).collect();

            let mut k_raw = Vec::with_capacity(n_blocks * block_size * n_kv_heads * row_stride_u32);
            let mut v_raw = Vec::with_capacity(n_blocks * block_size * n_kv_heads * row_stride_u32);
            let mut k_rec = vec![0.0f32; kv_len * n_kv_heads * hd];
            let mut v_rec = vec![0.0f32; kv_len * n_kv_heads * hd];
            for pos in 0..(n_blocks * block_size) {
                for kh in 0..n_kv_heads {
                    let kf: Vec<f32> = (0..hd)
                        .map(|d| (((pos * 13 + kh * 7 + d) as f32) * 0.04).sin() * 0.6)
                        .collect();
                    let vf: Vec<f32> = (0..hd)
                        .map(|d| (((pos * 17 + kh * 11 + d) as f32) * 0.03).cos() * 0.6)
                        .collect();
                    let kq = crate::core::quantize_kv_q4_h_row(&kf).unwrap();
                    let vq = crate::core::quantize_kv_q4_h_row(&vf).unwrap();
                    k_raw.extend_from_slice(&kq);
                    v_raw.extend_from_slice(&vq);
                    if pos < kv_len {
                        let base = (pos * n_kv_heads + kh) * hd;
                        crate::core::dequantize_kv_q4_h_row(&kq, &mut k_rec[base..base + hd])
                            .unwrap();
                        crate::core::dequantize_kv_q4_h_row(&vq, &mut v_rec[base..base + hd])
                            .unwrap();
                    }
                }
            }

            let bt: Vec<u32> = (0..n_blocks as u32).collect();
            let g_qr = dev.create_f32(&q_rot);
            let g_bt = dev.create_u32(&bt);
            let g_kc = dev.create_u32(&k_raw);
            let g_vc = dev.create_u32(&v_raw);
            let g_sinks = dev.create_f32(&sinks);
            let g_or = dev.empty_f32(n_heads * hd);
            let g_pout = dev.empty_f32(16 * n_heads * hd);
            let g_pml = dev.empty_f32(16 * n_heads * 2);
            let g_o = dev.empty_f32(n_heads * hd);
            let scale = 1.0f32 / (hd as f32).sqrt();
            quant::flash_attention_kv_q4h_ex(
                &dev,
                &g_qr,
                &g_bt,
                &g_kc,
                &g_vc,
                &g_or,
                Some(&g_pout),
                Some(&g_pml),
                1,
                kv_len - 1,
                n_heads,
                n_kv_heads,
                hd,
                block_size,
                row_stride_u32,
                scale,
                window_size,
                if use_sinks { Some(&g_sinks) } else { None },
            );
            quant::fwht_rows_block32(&dev, &g_or, &g_o, n_heads * hd);
            let gpu_out = dev.read_f32(&g_o).unwrap();

            let mut cpu_out = vec![0.0f32; n_heads * hd];
            let lo = if window_size > 0 && kv_len > window_size {
                kv_len - window_size
            } else {
                0
            };
            for h in 0..n_heads {
                let kh = h / (n_heads / n_kv_heads);
                let mut scores = Vec::new();
                let mut mx = if use_sinks {
                    sinks[h]
                } else {
                    f32::NEG_INFINITY
                };
                for pos in lo..kv_len {
                    let kb = (pos * n_kv_heads + kh) * hd;
                    let dot: f32 = (0..hd).map(|d| q_vec[h * hd + d] * k_rec[kb + d]).sum();
                    let sc = dot * scale;
                    mx = mx.max(sc);
                    scores.push(sc);
                }
                let mut sum_e = if use_sinks {
                    (sinks[h] - mx).exp()
                } else {
                    0.0f32
                };
                let exps: Vec<f32> = scores
                    .iter()
                    .map(|s| {
                        let e = (s - mx).exp();
                        sum_e += e;
                        e
                    })
                    .collect();
                for d in 0..hd {
                    let mut acc = 0.0f32;
                    for (i, &e) in exps.iter().enumerate() {
                        let vb = ((lo + i) * n_kv_heads + kh) * hd;
                        acc += (e / sum_e) * v_rec[vb + d];
                    }
                    cpu_out[h * hd + d] = acc;
                }
            }
            let diff = max_abs_diff(&gpu_out, &cpu_out);
            assert!(diff < 2e-3, "KV_Q4_H ex hd={hd} diff={diff}");
        }

        // fused_rope_fwht_kv_q4h_write_ex parity vs F16 + FWHT (tie_k_v + v_rms_norm, hd=512)
        let batch = 2usize;
        let n_heads = 4usize;
        let n_kv_heads = 2usize;
        let hd = 512usize;
        let bs = 16usize;
        let stride_q4h = KvDType_Q4H_words(hd);
        let q: Vec<f32> = (0..batch * n_heads * hd)
            .map(|i| ((i as f32) * 0.03).sin())
            .collect();
        let k: Vec<f32> = (0..batch * n_kv_heads * hd)
            .map(|i| ((i as f32) * 0.02).cos())
            .collect();
        let qnw = vec![1.1f32; hd];
        let knw = vec![0.9f32; hd];
        let bt = dev.create_u32(&[0u32]);
        let kc_f16 = dev.empty_u32(bs * n_kv_heads * (hd / 2));
        let vc_f16 = dev.empty_u32(bs * n_kv_heads * (hd / 2));
        let kc_q4h = dev.empty_u32(bs * n_kv_heads * stride_q4h);
        let vc_q4h = dev.empty_u32(bs * n_kv_heads * stride_q4h);
        let gq1 = dev.create_f32(&q);
        let gq2 = dev.create_f32(&q);
        let gk1 = dev.create_f32(&k);
        let gk2 = dev.create_f32(&k);
        let gqn = dev.create_f32(&qnw);
        let gkn = dev.create_f32(&knw);
        let rcfg = rope::RopeConfig {
            rot_dim: hd,
            rope_offset: 0,
            theta: 1_000_000.0,
            neox: true,
            inverse: false,
            custom_freqs: None,
            v_rms_norm: true,
            tie_k_v: true,
            write_kv: true,
        };
        rope::fused_rope_kv_write_ex(
            &dev,
            &gq1,
            &gk1,
            &gk1,
            Some(&gqn),
            Some(&gkn),
            &bt,
            &kc_f16,
            &vc_f16,
            1,
            batch,
            n_heads,
            n_kv_heads,
            hd,
            bs,
            hd / 2,
            1e-6,
            false,
            rcfg,
        );
        rope::fused_rope_fwht_kv_q4h_write_ex(
            &dev,
            &gq2,
            &gk2,
            &gk2,
            Some(&gqn),
            Some(&gkn),
            &bt,
            &kc_q4h,
            &vc_q4h,
            1,
            batch,
            n_heads,
            n_kv_heads,
            hd,
            bs,
            stride_q4h,
            1e-6,
            rcfg,
        );
        let mut q1_rot = dev.read_f32(&gq1).unwrap();
        crate::core::fwht_blocks32(&mut q1_rot).unwrap();
        let q2_rot = dev.read_f32(&gq2).unwrap();
        assert!(max_abs_diff(&q1_rot, &q2_rot) < 1e-4);
    }

    // 3. WMMA prefill GEMMs: Q4_0 SoA, Q4_K SoA (batch=35)
    {
        let batch = 35usize;
        let rows = 133usize;
        let cols = 256usize;
        let w: Vec<f32> = (0..rows * cols)
            .map(|i| ((i as f32) * 0.017).sin() * 0.5)
            .collect();
        let x: Vec<f32> = (0..batch * cols)
            .map(|i| ((i as f32) * 0.023).cos() * 0.6)
            .collect();
        let gx = dev.create_f32(&x);
        let gout = dev.empty_f32(batch * rows);

        // Q4_K
        let mut raw_q4k = Vec::new();
        for r in 0..rows {
            raw_q4k.extend_from_slice(&quantize_q4_k_row(&w[r * cols..(r + 1) * cols]).unwrap());
        }
        let mut deq_q4k = vec![0.0f32; rows * cols];
        let rb_k = DType::Q4_K.row_bytes(cols).unwrap();
        for r in 0..rows {
            dequantize_row(
                DType::Q4_K,
                &raw_q4k[r * rb_k..(r + 1) * rb_k],
                &mut deq_q4k[r * cols..(r + 1) * cols],
            )
            .unwrap();
        }
        let cpu_q4k = crate::core::cpu_matvec_f32(&deq_q4k, &x, rows, cols, batch);
        let rep_k = repack_q4_k(&raw_q4k, rows, cols).unwrap();
        let gqk = dev.create_u32(&rep_k.qs);
        let gsmk = dev.create_u32(&rep_k.scales_mins);
        gemm::gemm_q4k_soa(&dev, &gqk, &gsmk, &gx, &gout, batch, rows, cols);
        let gpu_q4k = dev.read_f32(&gout).unwrap();
        assert!(
            max_abs_diff(&gpu_q4k, &cpu_q4k) < 5e-2,
            "gemm_q4k_wmma diff={}",
            max_abs_diff(&gpu_q4k, &cpu_q4k)
        );

        // Q4_0
        let mut raw_q4 = Vec::new();
        for r in 0..rows {
            raw_q4.extend_from_slice(&quantize_q4_0_row(&w[r * cols..(r + 1) * cols]).unwrap());
        }
        let mut deq_q4 = vec![0.0f32; rows * cols];
        let rb4 = DType::Q4_0.row_bytes(cols).unwrap();
        for r in 0..rows {
            dequantize_row(
                DType::Q4_0,
                &raw_q4[r * rb4..(r + 1) * rb4],
                &mut deq_q4[r * cols..(r + 1) * cols],
            )
            .unwrap();
        }
        let cpu_q4 = crate::core::cpu_matvec_f32(&deq_q4, &x, rows, cols, batch);
        let rep4 = repack_q4_0(&raw_q4, rows, cols).unwrap();
        let gq4 = dev.create_u32(&rep4.qs);
        let gsc4 = dev.create_u32(&rep4.scales);
        gemm::gemm_q4_0_soa(
            &dev,
            &gq4,
            &gsc4,
            &gx,
            &gout,
            batch,
            rows,
            cols,
            rep4.scales_per_row_u32,
        );
        let gpu_q4 = dev.read_f32(&gout).unwrap();
        assert!(
            max_abs_diff(&gpu_q4, &cpu_q4) < 5e-2,
            "gemm_q4_0_wmma diff={}",
            max_abs_diff(&gpu_q4, &cpu_q4)
        );
    }

    // 4. Register-only U_PROG24 verify batch = 2, 3, 4 parity
    {
        let rows = 64usize;
        let cols = 256usize;
        let w: Vec<f32> = (0..rows * cols)
            .map(|i| ((i as f32) * 0.021).sin() * 0.4)
            .collect();
        let up = crate::core::quantize_uprog24(&w, rows, cols).unwrap();
        let mut rec = vec![0.0f32; rows * cols];
        for r in 0..rows {
            crate::core::dequantize_uprog24_row(&up, r, &mut rec[r * cols..(r + 1) * cols], false)
                .unwrap();
        }
        let g_hi = dev.create_u32(&up.plane_hi);
        let g_lo = dev.create_u32(&up.plane_lo);
        let g_sc = dev.create_u32(&up.scales);
        for &b in &[2usize, 3, 4] {
            let xb: Vec<f32> = (0..b * cols).map(|i| ((i as f32) * 0.037).cos()).collect();
            let mut xb_rot = xb.clone();
            crate::core::fwht_blocks32(&mut xb_rot).unwrap();
            let cpu_out = crate::core::cpu_matvec_f32(&rec, &xb, rows, cols, b);
            let g_xb = dev.create_f32(&xb_rot);
            let g_out = dev.empty_f32(b * rows);
            quant::gemv_uprog24_verify(&dev, &g_hi, &g_lo, &g_sc, &g_xb, &g_out, rows, cols, b);
            let gpu_out = dev.read_f32(&g_out).unwrap();
            assert!(max_abs_diff(&gpu_out, &cpu_out) < 1e-3);
        }
    }

    // 5. Chunked WY-Transform GDN prefill parity (batch = 67, non-multiple of 32, d_k = 128)
    if dev.profile.plane_dim == 32 && dev.profile.max_shared_mem_bytes >= 48 * 1024 {
        for &dv in &[16usize, 32usize] {
            let batch = 67usize;
            let nkh = 2usize;
            let nvh = 4usize;
            let dk = 128usize;
            let q_scale = 1.0f32 / (dk as f32).sqrt();
            let q: Vec<f32> = (0..batch * nkh * dk)
                .map(|i| ((i as f32) * 0.017).sin() * 0.25)
                .collect();
            let k: Vec<f32> = (0..batch * nkh * dk)
                .map(|i| ((i as f32) * 0.023).cos() * 0.12)
                .collect();
            let v: Vec<f32> = (0..batch * nvh * dv)
                .map(|i| ((i as f32) * 0.019).sin() * 0.5)
                .collect();
            let ba: Vec<f32> = (0..batch * 2 * nvh)
                .map(|i| ((i as f32) * 0.11).cos() * 0.6)
                .collect();
            let dt_bias: Vec<f32> = (0..nvh).map(|i| -0.5 + (i as f32) * 0.2).collect();
            let ssm_a: Vec<f32> = (0..nvh).map(|i| -0.15 - (i as f32) * 0.05).collect();
            let state_init: Vec<f32> = (0..nvh * dv * dk)
                .map(|i| ((i as f32) * 0.007).sin() * 0.05)
                .collect();

            let gq = dev.create_f32(&q);
            let gk = dev.create_f32(&k);
            let gv = dev.create_f32(&v);
            let gba = dev.create_f32(&ba);
            let gdt = dev.create_f32(&dt_bias);
            let ga = dev.create_f32(&ssm_a);

            let gs_ref = dev.create_f32(&state_init);
            let go_ref = dev.empty_f32(batch * nvh * dv);
            deltanet::gated_delta_rule_step_fused_gates(
                &dev, &gq, &gk, &gv, &gba, &gdt, &ga, &gs_ref, &go_ref, batch, nkh, nvh, dk, dv,
                q_scale,
            );
            let ref_out = dev.read_f32(&go_ref).unwrap();
            let ref_state = dev.read_f32(&gs_ref).unwrap();

            let gwy_w = dev.empty_f32((batch * nvh * dk).next_multiple_of(4));
            let gwy_u = dev.empty_f32(batch * nvh * dv);
            let gwy_g = dev.empty_f32(batch * nvh);
            let gwy_m = dev.empty_f32(batch.div_ceil(32) * nvh * 1024);
            let gs_wy = dev.create_f32(&state_init);
            let go_wy = dev.empty_f32(batch * nvh * dv);
            deltanet::gated_delta_rule_prefill_chunked_wy_fused_gates(
                &dev, &gq, &gk, &gv, &gba, &gdt, &ga, &gwy_w, &gwy_u, &gwy_g, &gwy_m, &gs_wy,
                &go_wy, batch, nkh, nvh, dk, dv, q_scale,
            );
            let wy_out = dev.read_f32(&go_wy).unwrap();
            let wy_state = dev.read_f32(&gs_wy).unwrap();
            let out_diff = max_abs_diff(&wy_out, &ref_out);
            let st_diff = max_abs_diff(&wy_state, &ref_state);
            let tol = if dv % 32 == 0 && dev.supports_cmma_f16_f32 {
                5e-3
            } else {
                1e-3
            };
            assert!(out_diff < tol, "chunked_wy dv={dv} out_diff={out_diff}");
            assert!(st_diff < tol, "chunked_wy dv={dv} state_diff={st_diff}");

            // Strided `beta_alpha` (`ba_offset > 0`, `ba_stride > 2 * nvh`) parity check.
            let ba_off = 5usize;
            let ba_str = ba_off + 2 * nvh + 7usize;
            let mut ba_strided = vec![0.0f32; batch * ba_str];
            for t in 0..batch {
                for i in 0..2 * nvh {
                    ba_strided[t * ba_str + ba_off + i] = ba[t * 2 * nvh + i];
                }
            }
            let gba_str = dev.create_f32(&ba_strided);
            let gs_str = dev.create_f32(&state_init);
            let go_str = dev.empty_f32(batch * nvh * dv);
            deltanet::gated_delta_rule_prefill_chunked_wy_fused_gates_strided(
                &dev, &gq, &gk, &gv, &gba_str, &gdt, &ga, &gwy_w, &gwy_u, &gwy_g, &gwy_m, &gs_str,
                &go_str, batch, nkh, nvh, dk, dv, q_scale, ba_off, ba_str,
            );
            let str_out = dev.read_f32(&go_str).unwrap();
            let str_state = dev.read_f32(&gs_str).unwrap();
            let str_out_diff = max_abs_diff(&str_out, &wy_out);
            let str_st_diff = max_abs_diff(&str_state, &wy_state);
            assert!(
                str_out_diff < 1e-6,
                "chunked_wy strided dv={dv} out_diff={str_out_diff}"
            );
            assert!(
                str_st_diff < 1e-6,
                "chunked_wy strided dv={dv} state_diff={str_st_diff}"
            );
        }
    }
}

#[test]
fn gpu_q5k_q6k_soa_parity() {
    let dev = test_device();
    let rows = 64usize;
    let cols = 512usize;
    let sb_count = rows * (cols / 256);

    let mut raw_q5k = Vec::with_capacity(sb_count * 176);
    for sb in 0..sb_count {
        raw_q5k.extend_from_slice(&f32_to_f16_bits(0.008 + (sb % 7) as f32 * 0.001).to_le_bytes());
        raw_q5k.extend_from_slice(&f32_to_f16_bits(0.005 + (sb % 5) as f32 * 0.001).to_le_bytes());
        for i in 0..12 {
            raw_q5k.push(((sb * 7 + i * 13) % 251) as u8);
        }
        for i in 0..32 {
            raw_q5k.push(((sb * 17 + i * 29) & 0xFF) as u8);
        }
        for i in 0..128 {
            raw_q5k.push(((sb * 31 + i * 11) & 0xFF) as u8);
        }
    }
    let rep5 = repack_q5_k(&raw_q5k, rows, cols).unwrap();
    let mut deq5 = vec![0.0f32; rows * cols];
    let mut dir5 = vec![0.0f32; rows * cols];
    let rb5 = DType::Q5_K.row_bytes(cols).unwrap();
    for r in 0..rows {
        dequantize_repacked_q5_k_row(&rep5, r, &mut deq5[r * cols..(r + 1) * cols]).unwrap();
        dequantize_q5_k_row(
            &raw_q5k[r * rb5..(r + 1) * rb5],
            &mut dir5[r * cols..(r + 1) * cols],
        )
        .unwrap();
    }
    for (&a, &b) in deq5.iter().zip(dir5.iter()) {
        assert!((a - b).abs() <= 2e-3 * b.abs() + 2e-3);
    }

    let g_q5_qs = dev.create_u32(&rep5.qs);
    let g_q5_qh = dev.create_u32(&rep5.qh);
    let g_q5_sm = dev.create_u32(&rep5.scales_mins);
    for &batch in &[1usize, 4usize, 8usize] {
        let x: Vec<f32> = (0..batch * cols)
            .map(|i| ((i as f32) * 0.023).sin() * 0.6)
            .collect();
        let cpu = crate::core::cpu_matvec_f32(&deq5, &x, rows, cols, batch);
        let gx = dev.create_f32(&x);
        let gout = dev.empty_f32(batch * rows);
        if batch <= 4 {
            gemv::gemv_q5k_soa(
                &dev, &g_q5_qs, &g_q5_qh, &g_q5_sm, &gx, &gout, rows, cols, batch,
            );
        } else {
            gemm::gemm_q5k_soa(
                &dev, &g_q5_qs, &g_q5_qh, &g_q5_sm, &gx, &gout, batch, rows, cols,
            );
        }
        let gpu = dev.read_f32(&gout).unwrap();
        assert!(
            max_abs_diff(&gpu, &cpu) < 5e-3,
            "q5k batch={batch} diff={}",
            max_abs_diff(&gpu, &cpu)
        );
    }
    let emb5_out = dev.empty_f32(cols);
    embedding::embedding_q5k_soa_single(&dev, &g_q5_qs, &g_q5_qh, &g_q5_sm, 7, &emb5_out, cols);
    let emb5 = dev.read_f32(&emb5_out).unwrap();
    assert!(max_abs_diff(&emb5, &deq5[7 * cols..8 * cols]) < 1e-4);

    let mut raw_q6k = Vec::with_capacity(sb_count * 210);
    for sb in 0..sb_count {
        for i in 0..128 {
            raw_q6k.push(((sb * 19 + i * 37) & 0xFF) as u8);
        }
        for i in 0..64 {
            raw_q6k.push(((sb * 23 + i * 41) & 0xFF) as u8);
        }
        for i in 0..16 {
            raw_q6k.push(((((sb * 5 + i * 3) % 63) as i8) - 31) as u8);
        }
        raw_q6k.extend_from_slice(&f32_to_f16_bits(0.012 + (sb % 5) as f32 * 0.002).to_le_bytes());
    }
    let rep6 = repack_q6_k(&raw_q6k, rows, cols).unwrap();
    let mut deq6 = vec![0.0f32; rows * cols];
    for r in 0..rows {
        dequantize_repacked_q6_k_row(&rep6, r, &mut deq6[r * cols..(r + 1) * cols]).unwrap();
    }
    let g_q6_ql = dev.create_u32(&rep6.ql);
    let g_q6_qh = dev.create_u32(&rep6.qh);
    let g_q6_sc = dev.create_u32(&rep6.scales);
    for &batch in &[1usize, 4usize, 8usize] {
        let x: Vec<f32> = (0..batch * cols)
            .map(|i| ((i as f32) * 0.019).cos() * 0.5)
            .collect();
        let cpu = crate::core::cpu_matvec_f32(&deq6, &x, rows, cols, batch);
        let gx = dev.create_f32(&x);
        let gout = dev.empty_f32(batch * rows);
        if batch <= 4 {
            gemv::gemv_q6k_soa(
                &dev, &g_q6_ql, &g_q6_qh, &g_q6_sc, &gx, &gout, rows, cols, batch,
            );
        } else {
            gemm::gemm_q6k_soa(
                &dev, &g_q6_ql, &g_q6_qh, &g_q6_sc, &gx, &gout, batch, rows, cols,
            );
        }
        let gpu = dev.read_f32(&gout).unwrap();
        assert!(
            max_abs_diff(&gpu, &cpu) < 5e-3,
            "q6k batch={batch} diff={}",
            max_abs_diff(&gpu, &cpu)
        );
    }
    let emb6_out = dev.empty_f32(cols);
    embedding::embedding_q6k_soa_single(&dev, &g_q6_ql, &g_q6_qh, &g_q6_sc, 5, &emb6_out, cols);
    let emb6 = dev.read_f32(&emb6_out).unwrap();
    assert!(max_abs_diff(&emb6, &deq6[5 * cols..6 * cols]) < 1e-4);
}

#[test]
fn q8_0_with_scratch_t1_to_prequantized_small_rows_and_q6k_q5k_large_batch_parity() {
    let dev = test_device();
    let is_cpu = dev.profile.backend_name == "cpu";
    // Exercise the exact Muse-Glimmer-1.5-30B-UD-Q6_K_XL.gguf prefill geometry on GPU
    // (`batch=280, cols=6656, wq_rows=4096, wk/wv_rows=256`): `wq` takes FP16 T1 without writing
    // `x_q8_{qs,scales}`, while small-row `wk`/`wv` miss split-K T1 and fall through to INT8 WMMA.
    let (batch, cols, wq_rows, kv_rows) = if is_cpu {
        (32usize, 256usize, 128usize, 64usize)
    } else {
        (280usize, 6656usize, 4096usize, 256usize)
    };
    eprintln!(
        "[q8-t1-preq-parity] device={} backend={} batch={batch} cols={cols} wq_rows={wq_rows} kv_rows={kv_rows}",
        dev.profile.name, dev.profile.backend_name
    );

    let x: Vec<f32> = (0..batch * cols)
        .map(|i| (((i * 17 + 3) % 997) as f32 / 997.0 - 0.5) * 0.8)
        .collect();
    let gx = dev.create_f32(&x);

    let make_q8 = |rows: usize, seed: usize| {
        let mut raw = Vec::with_capacity(rows * (cols / 32) * 34);
        let mut deq = vec![0.0f32; rows * cols];
        let mut row_f32 = vec![0.0f32; cols];
        for r in 0..rows {
            for (c, value) in row_f32.iter_mut().enumerate() {
                *value = ((((r + seed) * 31 + c * 13) % 509) as f32 / 509.0 - 0.5) * 0.2;
            }
            let qrow = quantize_q8_0_row(&row_f32).unwrap();
            dequantize_row(DType::Q8_0, &qrow, &mut deq[r * cols..(r + 1) * cols]).unwrap();
            raw.extend_from_slice(&qrow);
        }
        let rep = crate::core::repack_q8_0_bytes(&raw, rows, cols, true).unwrap();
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

    let sample_batches: Vec<usize> = [0usize, 1, 63, 64, 127, 128, 191, 192, 255, batch - 1]
        .into_iter()
        .filter(|&b| b < batch)
        .collect();
    let sample_max_diff = |gpu: &[f32], deq: &[f32], rows: usize| -> f32 {
        assert!(
            gpu.iter().all(|v| v.is_finite()),
            "non-finite output detected"
        );
        let mut worst = 0.0f32;
        for &b in &sample_batches {
            let xb = &x[b * cols..(b + 1) * cols];
            for r in 0..rows {
                let wr = &deq[r * cols..(r + 1) * cols];
                let mut acc = 0.0f64;
                for c in 0..cols {
                    acc += (wr[c] as f64) * (xb[c] as f64);
                }
                let diff = (gpu[b * rows + r] - acc as f32).abs();
                if diff > worst {
                    worst = diff;
                }
            }
        }
        worst
    };

    let (wq_qs, wq_sc, wq_qst, wq_sst, _wq_deq) = make_q8(wq_rows, 1);
    let (wk_qs, wk_sc, wk_qst, wk_sst, wk_deq) = make_q8(kv_rows, 7);
    let (wv_qs, wv_sc, wv_qst, wv_sst, wv_deq) = make_q8(kv_rows, 19);

    let g_partial = dev.empty_f32(batch * wq_rows * 4);
    let g_q_out = dev.empty_f32(batch * wq_rows);
    let g_k_out = dev.empty_f32(batch * kv_rows);
    let g_v_out = dev.empty_f32(batch * kv_rows);

    // Poison `(x_q8_qs, x_q8_scales)` with garbage/NaN so any stale reuse fails immediately.
    let q8_qs_len = (batch * (cols / 4)).next_multiple_of(4);
    let q8_sc_len = batch * (cols / 32);
    let g_x_q8_qs = dev.create_u32(&vec![0x7F7F_7F7Fu32; q8_qs_len]);
    let g_x_q8_sc = dev.create_f32(&vec![f32::NAN; q8_sc_len]);

    // 1. Wide `wq` (`with_scratch`): may take T1 FP16 without writing `x_q8_{qs,scales}`.
    gemm::gemm_q8_0_soa_with_scratch(
        &dev,
        &wq_qs,
        &wq_sc,
        &gx,
        &g_q_out,
        Some(&g_partial),
        Some(&g_x_q8_qs),
        Some(&g_x_q8_sc),
        batch,
        wq_rows,
        cols,
        wq_qst,
        wq_sst,
    );
    // 2. Small-row `wk` (`with_prequantized_scratch`): must detect stale scratch, quantize `x`,
    //    and populate `(x_q8_qs, x_q8_scales)` cleanly.
    gemm::gemm_q8_0_soa_with_prequantized_scratch(
        &dev,
        &wk_qs,
        &wk_sc,
        &gx,
        &g_k_out,
        Some(&g_partial),
        Some(&g_x_q8_qs),
        Some(&g_x_q8_sc),
        batch,
        kv_rows,
        cols,
        wk_qst,
        wk_sst,
    );
    // 3. Small-row `wv` (`with_prequantized_scratch`): reuses `wk`'s fresh `(x_q8_qs, x_q8_scales)`.
    let launches_before_wv = dev.launch_count();
    gemm::gemm_q8_0_soa_with_prequantized_scratch(
        &dev,
        &wv_qs,
        &wv_sc,
        &gx,
        &g_v_out,
        Some(&g_partial),
        Some(&g_x_q8_qs),
        Some(&g_x_q8_sc),
        batch,
        kv_rows,
        cols,
        wv_qst,
        wv_sst,
    );
    let wv_launches = dev.launch_count().saturating_sub(launches_before_wv);

    let k_gpu = dev.read_f32(&g_k_out).unwrap();
    let v_gpu = dev.read_f32(&g_v_out).unwrap();
    let k_diff = sample_max_diff(&k_gpu, &wk_deq, kv_rows);
    let v_diff = sample_max_diff(&v_gpu, &wv_deq, kv_rows);

    // Also verify Q6_K and Q5_K large-batch GEMM parity at the same `(batch, kv_rows, cols)`.
    let sb_count = kv_rows * (cols / 256);
    let mut raw_q6k = Vec::with_capacity(sb_count * 210);
    for sb in 0..sb_count {
        for i in 0..128 {
            raw_q6k.push(((sb * 19 + i * 37) & 0xFF) as u8);
        }
        for i in 0..64 {
            raw_q6k.push(((sb * 23 + i * 41) & 0xFF) as u8);
        }
        for i in 0..16 {
            raw_q6k.push(((((sb * 5 + i * 3) % 63) as i8) - 31) as u8);
        }
        raw_q6k.extend_from_slice(&f32_to_f16_bits(0.008 + (sb % 5) as f32 * 0.001).to_le_bytes());
    }
    let rep6 = repack_q6_k(&raw_q6k, kv_rows, cols).unwrap();
    let mut deq6 = vec![0.0f32; kv_rows * cols];
    for r in 0..kv_rows {
        dequantize_repacked_q6_k_row(&rep6, r, &mut deq6[r * cols..(r + 1) * cols]).unwrap();
    }
    let g_q6_ql = dev.create_u32(&rep6.ql);
    let g_q6_qh = dev.create_u32(&rep6.qh);
    let g_q6_sc = dev.create_u32(&rep6.scales);
    let g_q6_out = dev.empty_f32(batch * kv_rows);
    gemm::gemm_q6k_soa(
        &dev, &g_q6_ql, &g_q6_qh, &g_q6_sc, &gx, &g_q6_out, batch, kv_rows, cols,
    );
    let q6_gpu = dev.read_f32(&g_q6_out).unwrap();
    let q6_diff = sample_max_diff(&q6_gpu, &deq6, kv_rows);

    let mut raw_q5k = Vec::with_capacity(sb_count * 176);
    for sb in 0..sb_count {
        raw_q5k.extend_from_slice(&f32_to_f16_bits(0.006 + (sb % 3) as f32 * 0.001).to_le_bytes());
        raw_q5k.extend_from_slice(&f32_to_f16_bits(0.004 + (sb % 2) as f32 * 0.001).to_le_bytes());
        for i in 0..12 {
            raw_q5k.push(((sb * 7 + i * 11) & 0x3F) as u8);
        }
        for i in 0..32 {
            raw_q5k.push(((sb * 13 + i * 29) & 0xFF) as u8);
        }
        for i in 0..128 {
            raw_q5k.push(((sb * 17 + i * 31) & 0xFF) as u8);
        }
    }
    let rep5 = repack_q5_k(&raw_q5k, kv_rows, cols).unwrap();
    let mut deq5 = vec![0.0f32; kv_rows * cols];
    for r in 0..kv_rows {
        dequantize_repacked_q5_k_row(&rep5, r, &mut deq5[r * cols..(r + 1) * cols]).unwrap();
    }
    let g_q5_qs = dev.create_u32(&rep5.qs);
    let g_q5_qh = dev.create_u32(&rep5.qh);
    let g_q5_sm = dev.create_u32(&rep5.scales_mins);
    let g_q5_out = dev.empty_f32(batch * kv_rows);
    gemm::gemm_q5k_soa(
        &dev, &g_q5_qs, &g_q5_qh, &g_q5_sm, &gx, &g_q5_out, batch, kv_rows, cols,
    );
    let q5_gpu = dev.read_f32(&g_q5_out).unwrap();
    let q5_diff = sample_max_diff(&q5_gpu, &deq5, kv_rows);

    eprintln!(
        "[q8-t1-preq-parity] wk_diff={k_diff:.5} wv_diff={v_diff:.5} (wv_launches={wv_launches}) q6k_diff={q6_diff:.5} q5k_diff={q5_diff:.5}"
    );
    let q8_tol = if is_cpu { 1e-3 } else { 0.12 };
    let kq_tol = if is_cpu { 1e-3 } else { 0.08 };
    assert!(
        k_diff < q8_tol,
        "wk stale-Q8_1 regression: max_abs_diff={k_diff} >= {q8_tol}"
    );
    assert!(
        v_diff < q8_tol,
        "wv reused-Q8_1 parity failed: max_abs_diff={v_diff} >= {q8_tol}"
    );
    assert!(
        q6_diff < kq_tol,
        "q6k large-batch parity failed: max_abs_diff={q6_diff} >= {kq_tol}"
    );
    assert!(
        q5_diff < kq_tol,
        "q5k large-batch parity failed: max_abs_diff={q5_diff} >= {kq_tol}"
    );
}
