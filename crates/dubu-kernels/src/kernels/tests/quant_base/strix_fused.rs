use super::super::common::*;
use crate::kernels::*;
use dubu_core::core::{
    DType, dequantize_q5_k_row, dequantize_repacked_q5_k_row, dequantize_repacked_q6_k_row,
    dequantize_row, f32_to_f16_bits, quantize_q4_0_row, quantize_q4_k_row, quantize_q8_0_row,
    repack_q4_0, repack_q4_k, repack_q5_k, repack_q6_k,
};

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
            dubu_core::core::fwht_blocks32(&mut q_rot).unwrap();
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
        dubu_core::core::fwht_blocks32(&mut q1_rot).unwrap();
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
        let cpu_q4k = dubu_core::core::cpu_matvec_f32(&deq_q4k, &x, rows, cols, batch);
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
        let cpu_q4 = dubu_core::core::cpu_matvec_f32(&deq_q4, &x, rows, cols, batch);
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
        let up = dubu_core::core::quantize_uprog24(&w, rows, cols).unwrap();
        let mut rec = vec![0.0f32; rows * cols];
        for r in 0..rows {
            dubu_core::core::dequantize_uprog24_row(
                &up,
                r,
                &mut rec[r * cols..(r + 1) * cols],
                false,
            )
            .unwrap();
        }
        let g_hi = dev.create_u32(&up.plane_hi);
        let g_lo = dev.create_u32(&up.plane_lo);
        let g_sc = dev.create_u32(&up.scales);
        for &b in &[2usize, 3, 4] {
            let xb: Vec<f32> = (0..b * cols).map(|i| ((i as f32) * 0.037).cos()).collect();
            let mut xb_rot = xb.clone();
            dubu_core::core::fwht_blocks32(&mut xb_rot).unwrap();
            let cpu_out = dubu_core::core::cpu_matvec_f32(&rec, &xb, rows, cols, b);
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
        let cpu = dubu_core::core::cpu_matvec_f32(&deq5, &x, rows, cols, batch);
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
        let cpu = dubu_core::core::cpu_matvec_f32(&deq6, &x, rows, cols, batch);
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
        let rep = dubu_core::core::repack_q8_0_bytes(&raw, rows, cols, true).unwrap();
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
