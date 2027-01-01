use super::super::common::*;
use crate::kernels::*;
use dubu_core::core::{
    DType, dequantize_row, f32_to_f16_bits, quantize_q4_0_row, quantize_q8_0_row, repack_q4_0,
    repack_q8_0,
};

#[test]
fn gpu_rms_norm_residual_ple_rope_and_row_quad_gemv() {
    let dev = test_device();

    // 1) rms_norm_add_residual & rms_norm_scaled_add_residual
    let rows = 3usize;
    let cols = 64usize;
    let x: Vec<f32> = (0..rows * cols)
        .map(|i| ((i as f32) * 0.13).sin())
        .collect();
    let w: Vec<f32> = (0..cols)
        .map(|i| 0.5 + 0.1 * ((i as f32) * 0.21).cos())
        .collect();
    let res_init: Vec<f32> = (0..rows * cols)
        .map(|i| ((i as f32) * 0.07).cos())
        .collect();
    let eps = 1e-6f32;
    let scale = 0.70710677f32;

    let gx = dev.create_f32(&x);
    let gw = dev.create_f32(&w);
    let gres1 = dev.create_f32(&res_init);
    let gres2 = dev.create_f32(&res_init);
    norm::rms_norm_add_residual(&dev, &gx, &gw, &gres1, rows, cols, eps);
    norm::rms_norm_scaled_add_residual(&dev, &gx, &gw, &gres2, rows, cols, eps, scale);
    let out1 = dev.read_f32(&gres1).unwrap();
    let out2 = dev.read_f32(&gres2).unwrap();

    let mut ref1 = res_init.clone();
    let mut ref2 = res_init.clone();
    for r in 0..rows {
        let ss: f32 = x[r * cols..(r + 1) * cols].iter().map(|v| v * v).sum();
        let inv = 1.0f32 / (ss / cols as f32 + eps).sqrt();
        for c in 0..cols {
            let n = x[r * cols + c] * inv * w[c];
            ref1[r * cols + c] += n;
            ref2[r * cols + c] += n * scale;
        }
    }
    assert!(max_abs_diff(&out1, &ref1) < 1e-4);
    assert!(max_abs_diff(&out2, &ref2) < 1e-4);

    // 2) ple_gate_mul
    let tot_p = 3usize * 16usize;
    let pdim = 16usize;
    let ple_all: Vec<f32> = (0..4 * tot_p).map(|i| ((i as f32) * 0.09).sin()).collect();
    let gate: Vec<f32> = (0..2 * pdim).map(|i| ((i as f32) * 0.17).cos()).collect();
    let gple = dev.create_f32(&ple_all);
    let ggate = dev.create_f32(&gate);
    let gout = dev.empty_f32(2 * pdim);
    activation::ple_gate_mul(&dev, &gple, &ggate, &gout, 2, tot_p, 1, pdim, pdim);
    let got_ple = dev.read_f32(&gout).unwrap();
    let c_gelu = (2.0f32 / std::f32::consts::PI).sqrt();
    for row in 0..2usize {
        for col in 0..pdim {
            let g = gate[row * pdim + col];
            let gelu = 0.5 * g * (1.0 + (c_gelu * (g + 0.044715 * g * g * g)).tanh());
            let expected = gelu * ple_all[(1 + row) * tot_p + pdim + col];
            assert!((got_ple[row * pdim + col] - expected).abs() < 1e-4);
        }
    }

    // 3) rms_norm_rope_inplace parity vs separate rms_norm + rope_apply_inplace
    let batch = 2usize;
    let nh = 4usize;
    let hd = 64usize;
    let q: Vec<f32> = (0..batch * nh * hd)
        .map(|i| ((i as f32) * 0.15).sin())
        .collect();
    let qnw: Vec<f32> = (0..hd)
        .map(|i| 0.8 + 0.2 * ((i as f32) * 0.1).sin())
        .collect();
    let gq_fused = dev.create_f32(&q);
    let gq_ref_in = dev.create_f32(&q);
    let gq_ref_out = dev.empty_f32(batch * nh * hd);
    let gqnw = dev.create_f32(&qnw);
    let rcfg = rope::RopeConfig::standard(hd, 10000.0, true);
    norm::rms_norm(&dev, &gq_ref_in, &gqnw, &gq_ref_out, batch * nh, hd, eps);
    rope::rope_apply_inplace(&dev, &gq_ref_out, 5, batch, nh, hd, rcfg);
    rope::rms_norm_rope_inplace(&dev, &gq_fused, &gqnw, 5, batch, nh, hd, eps, rcfg);
    let fused_res = dev.read_f32(&gq_fused).unwrap();
    let ref_res = dev.read_f32(&gq_ref_out).unwrap();
    assert!(max_abs_diff(&fused_res, &ref_res) < 1e-4);

    // 4) Row-Quad Q4_0 and Q8_0 SoA GEMV parity on non-multiple-of-4 rows (65) and 256 rows
    for &m_rows in &[65usize, 256usize] {
        let k_cols = 256usize;
        let weights: Vec<f32> = (0..m_rows * k_cols)
            .map(|i| ((i as f32) * 0.037).sin() * 0.8)
            .collect();
        let mut raw_q4 = Vec::with_capacity(m_rows * (k_cols / 32) * 18);
        let mut raw_q8 = Vec::with_capacity(m_rows * (k_cols / 32) * 34);
        for r in 0..m_rows {
            let row = &weights[r * k_cols..(r + 1) * k_cols];
            raw_q4.extend_from_slice(&quantize_q4_0_row(row).unwrap());
            raw_q8.extend_from_slice(&quantize_q8_0_row(row).unwrap());
        }
        let x_in: Vec<f32> = (0..k_cols).map(|i| ((i as f32) * 0.05).sin()).collect();
        let gx_in = dev.create_f32(&x_in);

        let rep4 = repack_q4_0(&raw_q4, m_rows, k_cols).unwrap();
        let gqs4 = dev.create_u32(&rep4.qs);
        let gsc4 = dev.create_u32(&rep4.scales);
        let go4 = dev.empty_f32(m_rows);
        gemv::gemv_q4_0_soa(
            &dev,
            &gqs4,
            &gsc4,
            &gx_in,
            &go4,
            m_rows,
            k_cols,
            rep4.scales_per_row_u32,
            1,
        );
        let gpu4 = dev.read_f32(&go4).unwrap();
        let bpr4 = (k_cols / 32) * 18;
        let mut deq4 = vec![0.0f32; k_cols];
        for r in 0..m_rows {
            dequantize_row(DType::Q4_0, &raw_q4[r * bpr4..(r + 1) * bpr4], &mut deq4).unwrap();
            let cpu_dot: f32 = (0..k_cols).map(|c| deq4[c] * x_in[c]).sum();
            assert!(
                (gpu4[r] - cpu_dot).abs() < 2e-3,
                "q4 row {r}: {} vs {cpu_dot}",
                gpu4[r]
            );
        }

        let rep8 = repack_q8_0(&raw_q8, m_rows, k_cols).unwrap();
        let gqs8 = dev.create_u32(&rep8.qs);
        let gsc8 = dev.create_u32(&rep8.scales);
        let go8 = dev.empty_f32(m_rows);
        gemv::gemv_q8_0_soa(
            &dev,
            &gqs8,
            &gsc8,
            &gx_in,
            &go8,
            m_rows,
            k_cols,
            rep8.scales_per_row_u32,
            1,
        );
        let gpu8 = dev.read_f32(&go8).unwrap();
        let bpr8 = (k_cols / 32) * 34;
        let mut deq8 = vec![0.0f32; k_cols];
        for r in 0..m_rows {
            dequantize_row(DType::Q8_0, &raw_q8[r * bpr8..(r + 1) * bpr8], &mut deq8).unwrap();
            let cpu_dot: f32 = (0..k_cols).map(|c| deq8[c] * x_in[c]).sum();
            assert!(
                (gpu8[r] - cpu_dot).abs() < 2e-2,
                "q8 row {r}: {} vs {cpu_dot}",
                gpu8[r]
            );
        }
    }

    // 5) rms_norm_add_residual_and_scale & fused_post_add_pre_rms_norm
    let pre_w: Vec<f32> = (0..cols)
        .map(|i| 0.7 + 0.15 * ((i as f32) * 0.19).sin())
        .collect();
    let gpre_w = dev.create_f32(&pre_w);
    let gres3 = dev.create_f32(&res_init);
    let gres4 = dev.create_f32(&res_init);
    let gnorm4 = dev.empty_f32(rows * cols);
    let out_sc = 0.25f32;
    let gres5 = dev.create_f32(&res_init);
    let gnorm5 = dev.empty_f32(rows * cols);
    let scale5 = 0.73f32;
    norm::rms_norm_add_residual_and_scale(&dev, &gx, &gw, &gres3, rows, cols, eps, out_sc);
    norm::fused_post_add_pre_rms_norm(&dev, &gx, &gw, &gres4, &gpre_w, &gnorm4, rows, cols, eps);
    norm::fused_post_add_scale_pre_rms_norm(
        &dev, &gx, &gw, &gres5, &gpre_w, &gnorm5, rows, cols, eps, scale5,
    );
    let got3 = dev.read_f32(&gres3).unwrap();
    let got4_res = dev.read_f32(&gres4).unwrap();
    let got4_norm = dev.read_f32(&gnorm4).unwrap();
    let got5_res = dev.read_f32(&gres5).unwrap();
    let got5_norm = dev.read_f32(&gnorm5).unwrap();
    for r in 0..rows {
        let ss_x: f32 = x[r * cols..(r + 1) * cols].iter().map(|v| v * v).sum();
        let inv_x = 1.0f32 / (ss_x / cols as f32 + eps).sqrt();
        let mut updated = vec![0.0f32; cols];
        let mut scaled = vec![0.0f32; cols];
        for c in 0..cols {
            let n = res_init[r * cols + c] + x[r * cols + c] * inv_x * w[c];
            updated[c] = n;
            scaled[c] = n * scale5;
            assert!((got3[r * cols + c] - n * out_sc).abs() < 1e-4);
            assert!((got4_res[r * cols + c] - n).abs() < 1e-4);
            assert!((got5_res[r * cols + c] - scaled[c]).abs() < 1e-4);
        }
        let ss_r: f32 = updated.iter().map(|v| v * v).sum();
        let inv_r = 1.0f32 / (ss_r / cols as f32 + eps).sqrt();
        let ss_s: f32 = scaled.iter().map(|v| v * v).sum();
        let inv_s = 1.0f32 / (ss_s / cols as f32 + eps).sqrt();
        for c in 0..cols {
            assert!((got4_norm[r * cols + c] - updated[c] * inv_r * pre_w[c]).abs() < 1e-4);
            assert!((got5_norm[r * cols + c] - scaled[c] * inv_s * pre_w[c]).abs() < 1e-4);
        }
    }

    // 5b) fused_post_add_scale_pre_rms_norm_q8_1 vs fused_post_add_scale_pre_rms_norm + quantize_f32_to_q8_1
    {
        let blocks_per_row = cols / 32;
        let gres6 = dev.create_f32(&res_init);
        let gx_q8_qs = dev.empty_u32(rows * blocks_per_row * 8);
        let gx_q8_sc = dev.empty_f32(rows * blocks_per_row);
        let gq5_ref_qs = dev.empty_u32(rows * blocks_per_row * 8);
        let gq5_ref_sc = dev.empty_f32(rows * blocks_per_row);

        norm::fused_post_add_scale_pre_rms_norm_q8_1(
            &dev, &gx, &gw, &gres6, &gpre_w, &gx_q8_qs, &gx_q8_sc, rows, cols, eps, scale5,
        );
        gemv::quantize_f32_to_q8_1(&dev, &gnorm5, &gq5_ref_qs, &gq5_ref_sc, rows, cols);

        let got6_res = dev.read_f32(&gres6).unwrap();
        let got6_qs = dev.read_u32(&gx_q8_qs).unwrap();
        let got6_sc = dev.read_f32(&gx_q8_sc).unwrap();
        let ref_qs = dev.read_u32(&gq5_ref_qs).unwrap();
        let ref_sc = dev.read_f32(&gq5_ref_sc).unwrap();

        for i in 0..(rows * cols) {
            assert!(
                (got6_res[i] - got5_res[i]).abs() < 1e-4,
                "q8_1 norm residual mismatch at {i}: {} vs {}",
                got6_res[i],
                got5_res[i]
            );
        }
        for b in 0..(rows * blocks_per_row) {
            let d = got6_sc[b];
            assert!(
                (d - ref_sc[b]).abs() < 1e-4,
                "q8_1 scale mismatch at blk {b}: {d} vs {}",
                ref_sc[b]
            );
            for w_i in 0..8usize {
                let word = got6_qs[b * 8 + w_i];
                let ref_word = ref_qs[b * 8 + w_i];
                for lane in 0..4usize {
                    let q = ((word >> (lane * 8)) & 0xFF) as i8;
                    let rq = ((ref_word >> (lane * 8)) & 0xFF) as i8;
                    assert!(
                        (q as i32 - rq as i32).abs() <= 1,
                        "q8_1 quant step mismatch blk={b} word={w_i} lane={lane}: {q} vs {rq}"
                    );
                    let col = (b % blocks_per_row) * 32 + w_i * 4 + lane;
                    let r = b / blocks_per_row;
                    let deq = (q as f32) * d;
                    let expected = got5_norm[r * cols + col];
                    assert!(
                        (deq - expected).abs() < 0.03f32,
                        "q8_1 dequant mismatch at r={r} c={col}: {deq} vs {expected}"
                    );
                }
            }
        }
    }

    // 6) Fused Q4_0 Gate+Up+GeGLU (rows=65) and PLE Gate+GeLU-Mul (rows=256)
    {
        let k_cols = 256usize;
        let m_inter = 65usize;
        let wg: Vec<f32> = (0..m_inter * k_cols)
            .map(|i| ((i as f32) * 0.031).sin() * 0.6)
            .collect();
        let wu: Vec<f32> = (0..m_inter * k_cols)
            .map(|i| ((i as f32) * 0.043).cos() * 0.6)
            .collect();
        let mut raw_g = Vec::new();
        let mut raw_u = Vec::new();
        for r in 0..m_inter {
            raw_g.extend_from_slice(&quantize_q4_0_row(&wg[r * k_cols..(r + 1) * k_cols]).unwrap());
            raw_u.extend_from_slice(&quantize_q4_0_row(&wu[r * k_cols..(r + 1) * k_cols]).unwrap());
        }
        let x_in: Vec<f32> = (0..k_cols).map(|i| ((i as f32) * 0.07).sin()).collect();
        let gx_in = dev.create_f32(&x_in);
        let rep_g = repack_q4_0(&raw_g, m_inter, k_cols).unwrap();
        let rep_u = repack_q4_0(&raw_u, m_inter, k_cols).unwrap();
        let go_geglu = dev.empty_f32(m_inter);
        gemv::gemv_q4_0_soa_gate_up_geglu_b1(
            &dev,
            &dev.create_u32(&rep_g.qs),
            &dev.create_u32(&rep_g.scales),
            &dev.create_u32(&rep_u.qs),
            &dev.create_u32(&rep_u.scales),
            &gx_in,
            &go_geglu,
            m_inter,
            k_cols,
            rep_g.scales_per_row_u32,
        );
        let got_geglu = dev.read_f32(&go_geglu).unwrap();
        let bpr4 = (k_cols / 32) * 18;
        let mut dg = vec![0.0f32; k_cols];
        let mut du = vec![0.0f32; k_cols];
        for r in 0..m_inter {
            dequantize_row(DType::Q4_0, &raw_g[r * bpr4..(r + 1) * bpr4], &mut dg).unwrap();
            dequantize_row(DType::Q4_0, &raw_u[r * bpr4..(r + 1) * bpr4], &mut du).unwrap();
            let sg: f32 = dg.iter().zip(x_in.iter()).map(|(a, b)| a * b).sum();
            let su: f32 = du.iter().zip(x_in.iter()).map(|(a, b)| a * b).sum();
            let gelu = 0.5 * sg * (1.0 + (c_gelu * (sg + 0.044715 * sg * sg * sg)).tanh());
            assert!((got_geglu[r] - gelu * su).abs() < 2e-3);
        }

        let m_ple = 256usize;
        let wp: Vec<f32> = (0..m_ple * k_cols)
            .map(|i| ((i as f32) * 0.027).sin() * 0.5)
            .collect();
        let mut raw_p = Vec::new();
        for r in 0..m_ple {
            raw_p.extend_from_slice(&quantize_q4_0_row(&wp[r * k_cols..(r + 1) * k_cols]).unwrap());
        }
        let rep_p = repack_q4_0(&raw_p, m_ple, k_cols).unwrap();
        let ple_off = 17usize;
        let ple_vec: Vec<f32> = (0..ple_off + m_ple + 8)
            .map(|i| ((i as f32) * 0.11).cos())
            .collect();
        let go_ple = dev.empty_f32(m_ple);
        gemv::gemv_q4_0_soa_ple_gate_mul_b1(
            &dev,
            &dev.create_u32(&rep_p.qs),
            &dev.create_u32(&rep_p.scales),
            &gx_in,
            &dev.create_f32(&ple_vec),
            &go_ple,
            m_ple,
            k_cols,
            rep_p.scales_per_row_u32,
            ple_off,
        );
        let got_ple2 = dev.read_f32(&go_ple).unwrap();
        let mut dp = vec![0.0f32; k_cols];
        for r in 0..m_ple {
            dequantize_row(DType::Q4_0, &raw_p[r * bpr4..(r + 1) * bpr4], &mut dp).unwrap();
            let sp: f32 = dp.iter().zip(x_in.iter()).map(|(a, b)| a * b).sum();
            let gelu = 0.5 * sp * (1.0 + (c_gelu * (sp + 0.044715 * sp * sp * sp)).tanh());
            assert!((got_ple2[r] - gelu * ple_vec[ple_off + r]).abs() < 2e-3);
        }
    }

    // 7) Decode plane-only FlashAttention (hd=256 and hd=512, F16 and Q8_0 KV cache)
    let kv_len = 9usize;
    let blk_size = 16usize;
    let bt = dev.create_u32(&[0u32]);
    for &d_head in &[256usize, 512usize] {
        for &kv_q8 in &[false, true] {
            let attn_nh = 4usize;
            let attn_nkv = 2usize;
            let row_stride_u32 = if kv_q8 { (d_head / 32) * 9 } else { d_head / 2 };
            let q_vec: Vec<f32> = (0..attn_nh * d_head)
                .map(|i| ((i as f32) * 0.05).sin())
                .collect();
            let mut k_cache = vec![0u32; blk_size * attn_nkv * row_stride_u32];
            let mut v_cache = vec![0u32; blk_size * attn_nkv * row_stride_u32];
            let mut k_ref = vec![0.0f32; kv_len * attn_nkv * d_head];
            let mut v_ref = vec![0.0f32; kv_len * attn_nkv * d_head];
            for t in 0..kv_len {
                for kh in 0..attn_nkv {
                    let base = (t * attn_nkv + kh) * row_stride_u32;
                    let kv_row_k: Vec<f32> = (0..d_head)
                        .map(|d| ((t * 17 + kh * 7 + d) as f32 * 0.03).sin() * 0.7)
                        .collect();
                    let kv_row_v: Vec<f32> = (0..d_head)
                        .map(|d| ((t * 13 + kh * 11 + d) as f32 * 0.04).cos() * 0.7)
                        .collect();
                    if !kv_q8 {
                        for p in 0..(d_head / 2) {
                            let k0 = f32_to_f16_bits(kv_row_k[p * 2]);
                            let k1 = f32_to_f16_bits(kv_row_k[p * 2 + 1]);
                            let v0 = f32_to_f16_bits(kv_row_v[p * 2]);
                            let v1 = f32_to_f16_bits(kv_row_v[p * 2 + 1]);
                            k_cache[base + p] = (k0 as u32) | ((k1 as u32) << 16);
                            v_cache[base + p] = (v0 as u32) | ((v1 as u32) << 16);
                            k_ref[(t * attn_nkv + kh) * d_head + p * 2] =
                                half::f16::from_bits(k0).to_f32();
                            k_ref[(t * attn_nkv + kh) * d_head + p * 2 + 1] =
                                half::f16::from_bits(k1).to_f32();
                            v_ref[(t * attn_nkv + kh) * d_head + p * 2] =
                                half::f16::from_bits(v0).to_f32();
                            v_ref[(t * attn_nkv + kh) * d_head + p * 2 + 1] =
                                half::f16::from_bits(v1).to_f32();
                        }
                    } else {
                        for sub in 0..(d_head / 32) {
                            let ks = 0.05f32;
                            let vs = 0.04f32;
                            let ks_b = f32_to_f16_bits(ks);
                            let vs_b = f32_to_f16_bits(vs);
                            k_cache[base + sub * 9] = ks_b as u32;
                            v_cache[base + sub * 9] = vs_b as u32;
                            let ks_f = half::f16::from_bits(ks_b).to_f32();
                            let vs_f = half::f16::from_bits(vs_b).to_f32();
                            for w in 0..8 {
                                let mut kw = 0u32;
                                let mut vw = 0u32;
                                for b_i in 0..4 {
                                    let d = sub * 32 + w * 4 + b_i;
                                    let ki =
                                        (kv_row_k[d] / ks_f).round().clamp(-127.0, 127.0) as i8;
                                    let vi =
                                        (kv_row_v[d] / vs_f).round().clamp(-127.0, 127.0) as i8;
                                    kw |= ((ki as u8) as u32) << (b_i * 8);
                                    vw |= ((vi as u8) as u32) << (b_i * 8);
                                    k_ref[(t * attn_nkv + kh) * d_head + d] = (ki as f32) * ks_f;
                                    v_ref[(t * attn_nkv + kh) * d_head + d] = (vi as f32) * vs_f;
                                }
                                k_cache[base + sub * 9 + 1 + w] = kw;
                                v_cache[base + sub * 9 + 1 + w] = vw;
                            }
                        }
                    }
                }
            }
            let gq = dev.create_f32(&q_vec);
            let gk = dev.create_u32(&k_cache);
            let gv = dev.create_u32(&v_cache);
            let go = dev.empty_f32(attn_nh * d_head);
            let sc = 1.0f32 / (d_head as f32).sqrt();
            attention::flash_attention_ex(
                &dev,
                &gq,
                &bt,
                &gk,
                &gv,
                &go,
                kv_len - 1,
                1,
                attn_nh,
                attn_nkv,
                d_head,
                blk_size,
                row_stride_u32,
                kv_q8,
                attention::AttnConfig {
                    scale: sc,
                    window_size: 4,
                    sinks: None,
                },
            );
            let gpu_attn = dev.read_f32(&go).unwrap();
            for h_i in 0..attn_nh {
                let kh = h_i / (attn_nh / attn_nkv);
                let qh = &q_vec[h_i * d_head..(h_i + 1) * d_head];
                let t_min = kv_len - 4;
                let mut scores = Vec::new();
                let mut mx = f32::NEG_INFINITY;
                for t in t_min..kv_len {
                    let kr = &k_ref[(t * attn_nkv + kh) * d_head..(t * attn_nkv + kh + 1) * d_head];
                    let s: f32 = qh.iter().zip(kr.iter()).map(|(a, b)| a * b).sum::<f32>() * sc;
                    mx = mx.max(s);
                    scores.push(s);
                }
                let exps: Vec<f32> = scores.iter().map(|s| (s - mx).exp()).collect();
                let sum_e: f32 = exps.iter().sum();
                for d in 0..d_head {
                    let mut ref_v = 0.0f32;
                    for (idx, t) in (t_min..kv_len).enumerate() {
                        ref_v += (exps[idx] / sum_e) * v_ref[(t * attn_nkv + kh) * d_head + d];
                    }
                    assert!(
                        (gpu_attn[h_i * d_head + d] - ref_v).abs() < 5e-3,
                        "decode attn hd={d_head} q8={kv_q8} h={h_i} d={d}: {} vs {ref_v}",
                        gpu_attn[h_i * d_head + d]
                    );
                }
            }
        }
    }

    // 8) Half-plane Q4_0 (cols=256), Vec4 Q4_0 (cols=2048), and Vec4 Q8_0 (cols=1024) GEMV parity
    for &(m_rows, k_cols, is_q8) in &[
        (65usize, 256usize, false),
        (65usize, 2048usize, false),
        (65usize, 1024usize, true),
    ] {
        let weights: Vec<f32> = (0..m_rows * k_cols)
            .map(|i| ((i as f32) * 0.021).sin() * 0.6)
            .collect();
        let x_in: Vec<f32> = (0..k_cols).map(|i| ((i as f32) * 0.033).cos()).collect();
        let gx_in = dev.create_f32(&x_in);
        let gout = dev.empty_f32(m_rows);
        if !is_q8 {
            let mut raw = Vec::with_capacity(m_rows * (k_cols / 32) * 18);
            for r in 0..m_rows {
                raw.extend_from_slice(
                    &quantize_q4_0_row(&weights[r * k_cols..(r + 1) * k_cols]).unwrap(),
                );
            }
            let rep = repack_q4_0(&raw, m_rows, k_cols).unwrap();
            gemv::gemv_q4_0_soa(
                &dev,
                &dev.create_u32(&rep.qs),
                &dev.create_u32(&rep.scales),
                &gx_in,
                &gout,
                m_rows,
                k_cols,
                rep.scales_per_row_u32,
                1,
            );
            let gpu = dev.read_f32(&gout).unwrap();
            let bpr = (k_cols / 32) * 18;
            let mut deq = vec![0.0f32; k_cols];
            for r in 0..m_rows {
                dequantize_row(DType::Q4_0, &raw[r * bpr..(r + 1) * bpr], &mut deq).unwrap();
                let cpu_dot: f32 = deq.iter().zip(x_in.iter()).map(|(a, b)| a * b).sum();
                assert!(
                    (gpu[r] - cpu_dot).abs() < 5e-3,
                    "q4 vec4/hp r={r} k={k_cols}"
                );
            }
        } else {
            let mut raw = Vec::with_capacity(m_rows * (k_cols / 32) * 34);
            for r in 0..m_rows {
                raw.extend_from_slice(
                    &quantize_q8_0_row(&weights[r * k_cols..(r + 1) * k_cols]).unwrap(),
                );
            }
            let rep = repack_q8_0(&raw, m_rows, k_cols).unwrap();
            gemv::gemv_q8_0_soa(
                &dev,
                &dev.create_u32(&rep.qs),
                &dev.create_u32(&rep.scales),
                &gx_in,
                &gout,
                m_rows,
                k_cols,
                rep.scales_per_row_u32,
                1,
            );
            let gpu = dev.read_f32(&gout).unwrap();
            let bpr = (k_cols / 32) * 34;
            let mut deq = vec![0.0f32; k_cols];
            for r in 0..m_rows {
                dequantize_row(DType::Q8_0, &raw[r * bpr..(r + 1) * bpr], &mut deq).unwrap();
                let cpu_dot: f32 = deq.iter().zip(x_in.iter()).map(|(a, b)| a * b).sum();
                assert!((gpu[r] - cpu_dot).abs() < 3e-2, "q8 vec4 r={r} k={k_cols}");
            }
        }
    }

    // 9) packed QKV fused RoPE + KV write parity vs separate Q/K/V path
    for &kv_q8 in &[false, true] {
        let p_batch = 2usize;
        let p_nh = 4usize;
        let p_nkv = 2usize;
        let p_hd = 64usize;
        let p_bs = 16usize;
        let rs_u32 = if kv_q8 { (p_hd / 32) * 9 } else { p_hd / 2 };
        let qv: Vec<f32> = (0..p_batch * p_nh * p_hd)
            .map(|i| ((i as f32) * 0.05).sin())
            .collect();
        let kv: Vec<f32> = (0..p_batch * p_nkv * p_hd)
            .map(|i| ((i as f32) * 0.07).cos())
            .collect();
        let vv: Vec<f32> = (0..p_batch * p_nkv * p_hd)
            .map(|i| ((i as f32) * 0.09).sin())
            .collect();
        let qnw2: Vec<f32> = (0..p_hd)
            .map(|i| 0.9 + 0.1 * (i as f32 * 0.1).sin())
            .collect();
        let knw2: Vec<f32> = (0..p_hd)
            .map(|i| 1.1 - 0.1 * (i as f32 * 0.1).cos())
            .collect();
        let mut packed = Vec::with_capacity(p_batch * (p_nh + 2 * p_nkv) * p_hd);
        for b in 0..p_batch {
            packed.extend_from_slice(&qv[b * p_nh * p_hd..(b + 1) * p_nh * p_hd]);
            packed.extend_from_slice(&kv[b * p_nkv * p_hd..(b + 1) * p_nkv * p_hd]);
            packed.extend_from_slice(&vv[b * p_nkv * p_hd..(b + 1) * p_nkv * p_hd]);
        }
        let gq_sep = dev.create_f32(&qv);
        let gk_sep = dev.create_f32(&kv);
        let gv_sep = dev.create_f32(&vv);
        let gq_pk = dev.empty_f32(p_batch * p_nh * p_hd);
        let g_qkv = dev.create_f32(&packed);
        let gqn = dev.create_f32(&qnw2);
        let gkn = dev.create_f32(&knw2);
        let zeros_kv = vec![0u32; p_bs * p_nkv * rs_u32];
        let kc_sep = dev.create_u32(&zeros_kv);
        let vc_sep = dev.create_u32(&zeros_kv);
        let kc_pk = dev.create_u32(&zeros_kv);
        let vc_pk = dev.create_u32(&zeros_kv);
        let mut rcfg_kv = rope::RopeConfig::standard(p_hd, 10000.0, true);
        rcfg_kv.v_rms_norm = true;
        rope::fused_rope_kv_write_ex(
            &dev,
            &gq_sep,
            &gk_sep,
            &gv_sep,
            Some(&gqn),
            Some(&gkn),
            &bt,
            &kc_sep,
            &vc_sep,
            2,
            p_batch,
            p_nh,
            p_nkv,
            p_hd,
            p_bs,
            rs_u32,
            eps,
            kv_q8,
            rcfg_kv,
        );
        rope::fused_rope_kv_write_packed_qkv(
            &dev,
            &g_qkv,
            &gq_pk,
            Some(&gqn),
            Some(&gkn),
            &bt,
            &kc_pk,
            &vc_pk,
            2,
            p_batch,
            p_nh,
            p_nkv,
            p_hd,
            p_bs,
            rs_u32,
            eps,
            kv_q8,
            rcfg_kv,
        );
        assert!(
            max_abs_diff(
                &dev.read_f32(&gq_pk).unwrap(),
                &dev.read_f32(&gq_sep).unwrap()
            ) < 1e-5
        );
        assert_eq!(
            dev.read_u32(&kc_pk).unwrap(),
            dev.read_u32(&kc_sep).unwrap()
        );
        assert_eq!(
            dev.read_u32(&vc_pk).unwrap(),
            dev.read_u32(&vc_sep).unwrap()
        );
    }

    // 10) Multi-batch plane FlashAttention & Split-KV FlashDecoding parity (kv_len=80, Q8_0)
    {
        let sp_kv_len = 80usize;
        let sp_bs = 16usize;
        let n_blk = sp_kv_len.div_ceil(sp_bs);
        let sp_bt = dev.create_u32(&(0..n_blk as u32).collect::<Vec<u32>>());
        for &d_head in &[64usize, 128usize, 256usize, 512usize] {
            let nh_s = 4usize;
            let nkv_s = 2usize;
            let rs_u32 = (d_head / 32) * 9;
            let mut kc = vec![0u32; n_blk * sp_bs * nkv_s * rs_u32];
            let mut vc = vec![0u32; n_blk * sp_bs * nkv_s * rs_u32];
            let mut k_ref = vec![0.0f32; sp_kv_len * nkv_s * d_head];
            let mut v_ref = vec![0.0f32; sp_kv_len * nkv_s * d_head];
            for t in 0..sp_kv_len {
                for kh in 0..nkv_s {
                    let base = (t * nkv_s + kh) * rs_u32;
                    for sub in 0..(d_head / 32) {
                        let sb = f32_to_f16_bits(0.05);
                        let sf = half::f16::from_bits(sb).to_f32();
                        kc[base + sub * 9] = sb as u32;
                        vc[base + sub * 9] = sb as u32;
                        for w in 0..8 {
                            let mut kw = 0u32;
                            let mut vw = 0u32;
                            for bi in 0..4 {
                                let d = sub * 32 + w * 4 + bi;
                                let ki = (((t * 13 + kh * 5 + d) % 31) as i32 - 15) as i8;
                                let vi = (((t * 17 + kh * 7 + d) % 31) as i32 - 15) as i8;
                                kw |= ((ki as u8) as u32) << (bi * 8);
                                vw |= ((vi as u8) as u32) << (bi * 8);
                                k_ref[(t * nkv_s + kh) * d_head + d] = (ki as f32) * sf;
                                v_ref[(t * nkv_s + kh) * d_head + d] = (vi as f32) * sf;
                            }
                            kc[base + sub * 9 + 1 + w] = kw;
                            vc[base + sub * 9 + 1 + w] = vw;
                        }
                    }
                }
            }
            let q_sp: Vec<f32> = (0..nh_s * d_head)
                .map(|i| ((i as f32) * 0.03).sin())
                .collect();
            let split_scratch = dev.empty_f32(8 * nh_s * (d_head + 2));
            let go_sp = dev.empty_f32(nh_s * d_head);
            let sc = 1.0f32 / (d_head as f32).sqrt();
            attention::flash_attention_ex_with_split(
                &dev,
                &dev.create_f32(&q_sp),
                &sp_bt,
                &dev.create_u32(&kc),
                &dev.create_u32(&vc),
                &go_sp,
                Some(&split_scratch),
                sp_kv_len - 1,
                1,
                nh_s,
                nkv_s,
                d_head,
                sp_bs,
                rs_u32,
                true,
                attention::AttnConfig {
                    scale: sc,
                    window_size: 0,
                    sinks: None,
                },
            );
            let got_sp = dev.read_f32(&go_sp).unwrap();
            for h_i in 0..nh_s {
                let kh = h_i / (nh_s / nkv_s);
                let qh = &q_sp[h_i * d_head..(h_i + 1) * d_head];
                let mut scores = Vec::with_capacity(sp_kv_len);
                let mut mx = f32::NEG_INFINITY;
                for t in 0..sp_kv_len {
                    let kr = &k_ref[(t * nkv_s + kh) * d_head..(t * nkv_s + kh + 1) * d_head];
                    let s = qh.iter().zip(kr.iter()).map(|(a, b)| a * b).sum::<f32>() * sc;
                    mx = mx.max(s);
                    scores.push(s);
                }
                let exps: Vec<f32> = scores.iter().map(|s| (s - mx).exp()).collect();
                let se: f32 = exps.iter().sum();
                for d in 0..d_head {
                    let rv: f32 = (0..sp_kv_len)
                        .map(|t| (exps[t] / se) * v_ref[(t * nkv_s + kh) * d_head + d])
                        .sum();
                    assert!((got_sp[h_i * d_head + d] - rv).abs() < 5e-3);
                }
            }
            // Also verify tiled prefill (`batch = 18`) for `d_head`
            let p_batch = 18usize;
            let p_start = sp_kv_len - p_batch;
            let q_prefill: Vec<f32> = (0..p_batch * nh_s * d_head)
                .map(|i| ((i as f32) * 0.021).cos())
                .collect();
            let go_pf = dev.empty_f32(p_batch * nh_s * d_head);
            attention::flash_attention_ex_with_split(
                &dev,
                &dev.create_f32(&q_prefill),
                &sp_bt,
                &dev.create_u32(&kc),
                &dev.create_u32(&vc),
                &go_pf,
                None,
                p_start,
                p_batch,
                nh_s,
                nkv_s,
                d_head,
                sp_bs,
                rs_u32,
                true,
                attention::AttnConfig {
                    scale: sc,
                    window_size: 0,
                    sinks: None,
                },
            );
            let got_pf = dev.read_f32(&go_pf).unwrap();
            for b_i in 0..p_batch {
                let kv_len_b = p_start + b_i + 1;
                for h_i in 0..nh_s {
                    let kh = h_i / (nh_s / nkv_s);
                    let qh =
                        &q_prefill[(b_i * nh_s + h_i) * d_head..(b_i * nh_s + h_i + 1) * d_head];
                    let mut scores = Vec::with_capacity(kv_len_b);
                    let mut mx = f32::NEG_INFINITY;
                    for t in 0..kv_len_b {
                        let kr = &k_ref[(t * nkv_s + kh) * d_head..(t * nkv_s + kh + 1) * d_head];
                        let s = qh.iter().zip(kr.iter()).map(|(a, b)| a * b).sum::<f32>() * sc;
                        mx = mx.max(s);
                        scores.push(s);
                    }
                    let exps: Vec<f32> = scores.iter().map(|s| (s - mx).exp()).collect();
                    let se: f32 = exps.iter().sum();
                    for d in 0..d_head {
                        let rv: f32 = (0..kv_len_b)
                            .map(|t| (exps[t] / se) * v_ref[(t * nkv_s + kh) * d_head + d])
                            .sum();
                        assert!(
                            (got_pf[(b_i * nh_s + h_i) * d_head + d] - rv).abs() < 5e-3,
                            "prefill d_head={d_head} b={b_i} h={h_i} d={d}"
                        );
                    }
                }
            }
        }
    }

    // 11) Fused Q8_0 Gate+Up+GeGLU GEMV parity (batch=1)
    {
        let m_rows = 65usize;
        let k_cols = 1024usize;
        let x_in: Vec<f32> = (0..k_cols)
            .map(|i| ((i as f32) * 0.029).cos() * 0.7)
            .collect();
        let w_gate: Vec<f32> = (0..m_rows * k_cols)
            .map(|i| ((i as f32) * 0.017).sin() * 0.45)
            .collect();
        let w_up: Vec<f32> = (0..m_rows * k_cols)
            .map(|i| ((i as f32) * 0.023).cos() * 0.45)
            .collect();

        let quant_mat = |w: &[f32]| -> (dubu_core::core::RepackedQ8_0, Vec<u8>) {
            let mut raw = Vec::with_capacity(m_rows * (k_cols / 32) * 34);
            for r in 0..m_rows {
                raw.extend_from_slice(
                    &quantize_q8_0_row(&w[r * k_cols..(r + 1) * k_cols]).unwrap(),
                );
            }
            let rep = repack_q8_0(&raw, m_rows, k_cols).unwrap();
            (rep, raw)
        };
        let (rep_g, raw_g) = quant_mat(&w_gate);
        let (rep_u, raw_u) = quant_mat(&w_up);

        let gx_in = dev.create_f32(&x_in);
        let gout = dev.empty_f32(m_rows);
        gemv::gemv_q8_0_soa_gate_up_geglu_b1(
            &dev,
            &dev.create_u32(&rep_g.qs),
            &dev.create_u32(&rep_g.scales),
            &dev.create_u32(&rep_u.qs),
            &dev.create_u32(&rep_u.scales),
            &gx_in,
            &gout,
            m_rows,
            k_cols,
            rep_g.scales_per_row_u32,
        );
        let gpu = dev.read_f32(&gout).unwrap();
        let bpr = (k_cols / 32) * 34;
        let mut deq_g = vec![0.0f32; k_cols];
        let mut deq_u = vec![0.0f32; k_cols];
        for r in 0..m_rows {
            dequantize_row(DType::Q8_0, &raw_g[r * bpr..(r + 1) * bpr], &mut deq_g).unwrap();
            dequantize_row(DType::Q8_0, &raw_u[r * bpr..(r + 1) * bpr], &mut deq_u).unwrap();
            let dot_g: f32 = deq_g.iter().zip(x_in.iter()).map(|(a, b)| a * b).sum();
            let dot_u: f32 = deq_u.iter().zip(x_in.iter()).map(|(a, b)| a * b).sum();
            let s = 0.797_884_6_f32 * dot_g * (1.0 + 0.044_715_f32 * dot_g * dot_g);
            let gelu = 0.5 * dot_g * (1.0 + s.tanh());
            let cpu_val = gelu * dot_u;
            assert!(
                (gpu[r] - cpu_val).abs() < 6e-2,
                "q8_0 gate_up_geglu r={r} gpu={} cpu={cpu_val}",
                gpu[r]
            );
        }
    }

    // 12) Q8_0 SoA GEMM & K-staggered GEMV parity (non-multiples of 64/128 + WMMA bf16/f16)
    for &k_cols in &[256usize, 1024usize] {
        let m_batch = 70usize;
        let n_rows = 130usize;
        let w: Vec<f32> = (0..n_rows * k_cols)
            .map(|i| ((i as f32) * 0.019).sin() * 0.4)
            .collect();
        let x_in: Vec<f32> = (0..m_batch * k_cols)
            .map(|i| ((i as f32) * 0.031).cos() * 0.6)
            .collect();
        let mut raw = Vec::with_capacity(n_rows * (k_cols / 32) * 34);
        for r in 0..n_rows {
            raw.extend_from_slice(&quantize_q8_0_row(&w[r * k_cols..(r + 1) * k_cols]).unwrap());
        }
        let rep = repack_q8_0(&raw, n_rows, k_cols).unwrap();
        let gout = dev.empty_f32(m_batch * n_rows);
        gemm::gemm_q8_0_soa(
            &dev,
            &dev.create_u32(&rep.qs),
            &dev.create_u32(&rep.scales),
            &dev.create_f32(&x_in),
            &gout,
            m_batch,
            n_rows,
            k_cols,
            rep.scales_per_row_u32,
        );
        let gpu = dev.read_f32(&gout).unwrap();
        let bpr = (k_cols / 32) * 34;
        let mut deq_w = vec![0.0f32; n_rows * k_cols];
        for r in 0..n_rows {
            dequantize_row(
                DType::Q8_0,
                &raw[r * bpr..(r + 1) * bpr],
                &mut deq_w[r * k_cols..(r + 1) * k_cols],
            )
            .unwrap();
        }
        let mut max_err = 0.0f32;
        for b in 0..m_batch {
            for r in 0..n_rows {
                let xr = &x_in[b * k_cols..(b + 1) * k_cols];
                let wr = &deq_w[r * k_cols..(r + 1) * k_cols];
                let cpu_val: f32 = xr.iter().zip(wr.iter()).map(|(a, b)| a * b).sum();
                max_err = max_err.max((gpu[b * n_rows + r] - cpu_val).abs());
            }
        }
        assert!(
            max_err < 3e-1,
            "gemm_q8_0_soa max_err={max_err} (k={k_cols}, f16={}, bf16={})",
            dev.supports_cmma_f16_f32,
            dev.supports_cmma_bf16_f32
        );
    }
    {
        let m_rows = 65usize;
        let k_cols = 8192usize;
        let w: Vec<f32> = (0..m_rows * k_cols)
            .map(|i| ((i as f32) * 0.017).sin() * 0.35)
            .collect();
        let x_in: Vec<f32> = (0..k_cols)
            .map(|i| ((i as f32) * 0.023).cos() * 0.5)
            .collect();
        let mut raw = Vec::with_capacity(m_rows * (k_cols / 32) * 34);
        for r in 0..m_rows {
            raw.extend_from_slice(&quantize_q8_0_row(&w[r * k_cols..(r + 1) * k_cols]).unwrap());
        }
        let rep = repack_q8_0(&raw, m_rows, k_cols).unwrap();
        let gout = dev.empty_f32(m_rows);
        gemv::gemv_q8_0_soa(
            &dev,
            &dev.create_u32(&rep.qs),
            &dev.create_u32(&rep.scales),
            &dev.create_f32(&x_in),
            &gout,
            m_rows,
            k_cols,
            rep.scales_per_row_u32,
            1,
        );
        let gpu = dev.read_f32(&gout).unwrap();
        let bpr = (k_cols / 32) * 34;
        let mut deq = vec![0.0f32; k_cols];
        for r in 0..m_rows {
            dequantize_row(DType::Q8_0, &raw[r * bpr..(r + 1) * bpr], &mut deq).unwrap();
            let cpu_dot: f32 = deq.iter().zip(x_in.iter()).map(|(a, b)| a * b).sum();
            assert!(
                (gpu[r] - cpu_dot).abs() < 1e-1,
                "q8 coalesced_pair r={r} gpu={} cpu={cpu_dot}",
                gpu[r]
            );
        }
    }

    // 13) Q8_1 quant + dp4a GEMV (quad + K-staggered pair + GateUpGeGLU) & Split-K GEMM parity
    if dev.supports_f16 {
        for &k_cols in &[1024usize, 8192usize] {
            let m_rows = 65usize;
            let w: Vec<f32> = (0..m_rows * k_cols)
                .map(|i| ((i as f32) * 0.017).sin() * 0.35)
                .collect();
            let x_in: Vec<f32> = (0..k_cols)
                .map(|i| ((i as f32) * 0.029).cos() * 0.65)
                .collect();
            let mut raw = Vec::with_capacity(m_rows * (k_cols / 32) * 34);
            for r in 0..m_rows {
                raw.extend_from_slice(
                    &quantize_q8_0_row(&w[r * k_cols..(r + 1) * k_cols]).unwrap(),
                );
            }
            let rep = repack_q8_0(&raw, m_rows, k_cols).unwrap();
            let x_qs = dev.empty_u32((k_cols / 4).next_multiple_of(4));
            let x_scales = dev.empty_f32(k_cols / 32);
            let g_qs = dev.create_u32(&rep.qs);
            let g_sc = dev.create_u32(&rep.scales);
            let gx_f32 = dev.create_f32(&x_in);
            gemv::quantize_f32_to_q8_1(&dev, &gx_f32, &x_qs, &x_scales, 1, k_cols);
            let bpr = (k_cols / 32) * 34;
            let mut deq = vec![0.0f32; k_cols];
            let mut cpu_dots = vec![0.0f32; m_rows];
            for (r, slot) in cpu_dots.iter_mut().enumerate().take(m_rows) {
                dequantize_row(DType::Q8_0, &raw[r * bpr..(r + 1) * bpr], &mut deq).unwrap();
                *slot = deq.iter().zip(x_in.iter()).map(|(a, b)| a * b).sum();
            }

            for rpp in [1u32, 2, 4] {
                let gout = dev.empty_f32(m_rows);
                let cdim = (dev.profile.plane_dim * if rpp == 2 { 1 } else { 4 })
                    .max(dev.profile.plane_dim);
                gemv::gemv_q8_0_q8_1_b1_with_rpp(
                    &dev,
                    &g_qs,
                    &g_sc,
                    &x_qs,
                    &x_scales,
                    &gout,
                    m_rows,
                    k_cols,
                    k_cols / 4,
                    rep.scales_per_row_u32,
                    rpp,
                    cdim,
                );
                let gpu = dev.read_f32(&gout).unwrap();
                let max_err = gpu
                    .iter()
                    .zip(cpu_dots.iter())
                    .map(|(a, b)| (a - b).abs())
                    .fold(0.0f32, f32::max);
                assert!(
                    max_err < 3e-1,
                    "gemv_q8_0_q8_1_b1 rpp={rpp} k={k_cols} max_err={max_err}"
                );

                let gout_f16s = dev.empty_f32(m_rows);
                gemv::gemv_q8_0_soa_f16s_b1_with_rpp(
                    &dev,
                    &g_qs,
                    &g_sc,
                    &gx_f32,
                    &gout_f16s,
                    m_rows,
                    k_cols,
                    k_cols / 4,
                    rep.scales_per_row_u32,
                    rpp,
                    cdim,
                );
                let gpu_f16s = dev.read_f32(&gout_f16s).unwrap();
                let max_err_f16s = gpu_f16s
                    .iter()
                    .zip(cpu_dots.iter())
                    .map(|(a, b)| (a - b).abs())
                    .fold(0.0f32, f32::max);
                assert!(
                    max_err_f16s < 1e-1,
                    "gemv_q8_0_soa_f16s_b1 rpp={rpp} k={k_cols} max_err={max_err_f16s}"
                );
            }
        }

        {
            let m_rows = 65usize;
            let k_cols = 1024usize;
            let x_in: Vec<f32> = (0..k_cols)
                .map(|i| ((i as f32) * 0.031).cos() * 0.65)
                .collect();
            let wg: Vec<f32> = (0..m_rows * k_cols)
                .map(|i| ((i as f32) * 0.013).sin() * 0.4)
                .collect();
            let wu: Vec<f32> = (0..m_rows * k_cols)
                .map(|i| ((i as f32) * 0.021).cos() * 0.4)
                .collect();
            let quant_m = |w: &[f32]| -> (dubu_core::core::RepackedQ8_0, Vec<u8>) {
                let mut raw = Vec::with_capacity(m_rows * (k_cols / 32) * 34);
                for r in 0..m_rows {
                    raw.extend_from_slice(
                        &quantize_q8_0_row(&w[r * k_cols..(r + 1) * k_cols]).unwrap(),
                    );
                }
                (repack_q8_0(&raw, m_rows, k_cols).unwrap(), raw)
            };
            let (rep_g, raw_g) = quant_m(&wg);
            let (rep_u, raw_u) = quant_m(&wu);
            let x_qs = dev.empty_u32((k_cols / 4).next_multiple_of(4));
            let x_scales = dev.empty_f32(k_cols / 32);
            gemv::quantize_f32_to_q8_1(&dev, &dev.create_f32(&x_in), &x_qs, &x_scales, 1, k_cols);
            let gout = dev.empty_f32(m_rows);
            gemv::gemv_q8_0_q8_1_gate_up_geglu_b1(
                &dev,
                &dev.create_u32(&rep_g.qs),
                &dev.create_u32(&rep_g.scales),
                &dev.create_u32(&rep_u.qs),
                &dev.create_u32(&rep_u.scales),
                &x_qs,
                &x_scales,
                &gout,
                m_rows,
                k_cols,
                k_cols / 4,
                rep_g.scales_per_row_u32,
            );
            let gpu = dev.read_f32(&gout).unwrap();
            let bpr = (k_cols / 32) * 34;
            let mut deq_g = vec![0.0f32; k_cols];
            let mut deq_u = vec![0.0f32; k_cols];
            let mut max_err = 0.0f32;
            for r in 0..m_rows {
                dequantize_row(DType::Q8_0, &raw_g[r * bpr..(r + 1) * bpr], &mut deq_g).unwrap();
                dequantize_row(DType::Q8_0, &raw_u[r * bpr..(r + 1) * bpr], &mut deq_u).unwrap();
                let dg: f32 = deq_g.iter().zip(x_in.iter()).map(|(a, b)| a * b).sum();
                let du: f32 = deq_u.iter().zip(x_in.iter()).map(|(a, b)| a * b).sum();
                let s = 0.797_884_6_f32 * dg * (1.0 + 0.044_715_f32 * dg * dg);
                let cpu_val = 0.5 * dg * (1.0 + s.tanh()) * du;
                max_err = max_err.max((gpu[r] - cpu_val).abs());
            }
            assert!(
                max_err < 2e-1,
                "gemv_q8_0_q8_1_gate_up_geglu_b1 max_err={max_err}"
            );
        }

        {
            let m_batch = 70usize;
            let n_rows = 130usize;
            let k_cols = 4096usize;
            let w: Vec<f32> = (0..n_rows * k_cols)
                .map(|i| ((i as f32) * 0.015).sin() * 0.25)
                .collect();
            let x_in: Vec<f32> = (0..m_batch * k_cols)
                .map(|i| ((i as f32) * 0.027).cos() * 0.45)
                .collect();
            let mut raw = Vec::with_capacity(n_rows * (k_cols / 32) * 34);
            for r in 0..n_rows {
                raw.extend_from_slice(
                    &quantize_q8_0_row(&w[r * k_cols..(r + 1) * k_cols]).unwrap(),
                );
            }
            let rep = repack_q8_0(&raw, n_rows, k_cols).unwrap();
            let gout = dev.empty_f32(m_batch * n_rows);
            let scratch = dev.empty_f32(m_batch * n_rows * 4);
            let x_qs = dev.empty_u32((m_batch * k_cols / 4).next_multiple_of(4));
            let x_scales = dev.empty_f32(m_batch * (k_cols / 32));
            gemm::gemm_q8_0_soa_with_scratch(
                &dev,
                &dev.create_u32(&rep.qs),
                &dev.create_u32(&rep.scales),
                &dev.create_f32(&x_in),
                &gout,
                Some(&scratch),
                Some(&x_qs),
                Some(&x_scales),
                m_batch,
                n_rows,
                k_cols,
                k_cols / 4,
                rep.scales_per_row_u32,
            );
            let gpu = dev.read_f32(&gout).unwrap();
            let bpr = (k_cols / 32) * 34;
            let mut deq_w = vec![0.0f32; n_rows * k_cols];
            for r in 0..n_rows {
                dequantize_row(
                    DType::Q8_0,
                    &raw[r * bpr..(r + 1) * bpr],
                    &mut deq_w[r * k_cols..(r + 1) * k_cols],
                )
                .unwrap();
            }
            let mut max_err = 0.0f32;
            for b in 0..m_batch {
                for r in 0..n_rows {
                    let xr = &x_in[b * k_cols..(b + 1) * k_cols];
                    let wr = &deq_w[r * k_cols..(r + 1) * k_cols];
                    let cpu_val: f32 = xr.iter().zip(wr.iter()).map(|(a, b)| a * b).sum();
                    max_err = max_err.max((gpu[b * n_rows + r] - cpu_val).abs());
                }
            }
            assert!(
                max_err < 5e-1,
                "gemm_q8_0_soa_with_scratch split-k max_err={max_err}"
            );
        }
    }

    // Power-of-two padded repack_q8_0_bytes + large-K WMMA scale overflow guard
    {
        let k_cols = 4096usize;
        let n_rows = 66usize;
        let w: Vec<f32> = (0..n_rows * k_cols)
            .map(|i| ((i as f32) * 0.017).sin() * 0.3)
            .collect();
        let mut raw = Vec::with_capacity(n_rows * (k_cols / 32) * 34);
        for r in 0..n_rows {
            raw.extend_from_slice(&quantize_q8_0_row(&w[r * k_cols..(r + 1) * k_cols]).unwrap());
        }
        let rep = dubu_core::core::repack_q8_0_bytes(&raw, n_rows, k_cols, true).unwrap();
        assert_eq!(rep.qs_row_stride_u32, 1088);
        let qs_buf = dev.create_u32_from_vec_u8(rep.qs);
        let sc_buf = dev.create_u32_from_vec_u8(rep.scales);

        let bpr = (k_cols / 32) * 34;
        let mut deq_w = vec![0.0f32; n_rows * k_cols];
        for r in 0..n_rows {
            dequantize_row(
                DType::Q8_0,
                &raw[r * bpr..(r + 1) * bpr],
                &mut deq_w[r * k_cols..(r + 1) * k_cols],
            )
            .unwrap();
        }

        let x1: Vec<f32> = (0..k_cols)
            .map(|i| ((i as f32) * 0.031).cos() * 0.5)
            .collect();
        let gx1 = dev.create_f32(&x1);
        let gout1 = dev.empty_f32(n_rows);
        gemv::gemv_q8_0_soa_strided(
            &dev,
            &qs_buf,
            &sc_buf,
            &gx1,
            &gout1,
            n_rows,
            k_cols,
            rep.qs_row_stride_u32,
            rep.scales_per_row_u32,
            1,
        );
        let gpu1 = dev.read_f32(&gout1).unwrap();
        for r in 0..n_rows {
            let wr = &deq_w[r * k_cols..(r + 1) * k_cols];
            let cpu_val: f32 = x1.iter().zip(wr.iter()).map(|(a, b)| a * b).sum();
            assert!(
                (gpu1[r] - cpu_val).abs() < 2e-1,
                "padded gemv r={r} gpu={} cpu={cpu_val}",
                gpu1[r]
            );
        }

        for &m_batch in &[9usize, 64usize, 130usize] {
            let x_in: Vec<f32> = (0..m_batch * k_cols)
                .map(|i| ((i as f32) * 0.023).cos() * 0.4)
                .collect();
            let gout = dev.empty_f32(m_batch * n_rows);
            let scratch = dev.empty_f32(m_batch * n_rows * 4);
            let x_qs = dev.empty_u32((m_batch * k_cols / 4).next_multiple_of(4));
            let x_scales = dev.empty_f32(m_batch * (k_cols / 32));
            gemm::gemm_q8_0_soa_with_scratch(
                &dev,
                &qs_buf,
                &sc_buf,
                &dev.create_f32(&x_in),
                &gout,
                Some(&scratch),
                Some(&x_qs),
                Some(&x_scales),
                m_batch,
                n_rows,
                k_cols,
                rep.qs_row_stride_u32,
                rep.scales_per_row_u32,
            );
            let gpu = dev.read_f32(&gout).unwrap();
            let mut max_err = 0.0f32;
            for b in 0..m_batch {
                for r in 0..n_rows {
                    let xr = &x_in[b * k_cols..(b + 1) * k_cols];
                    let wr = &deq_w[r * k_cols..(r + 1) * k_cols];
                    let cpu_val: f32 = xr.iter().zip(wr.iter()).map(|(a, b)| a * b).sum();
                    max_err = max_err.max((gpu[b * n_rows + r] - cpu_val).abs());
                }
            }
            assert!(max_err < 5e-1, "padded gemm m={m_batch} max_err={max_err}");
        }
    }
    // Batch=130, rows=140, cols=256 exercising 128x128 tile boundary + tails
    {
        let m_batch = 130usize;
        let n_rows = 140usize;
        let k_cols = 256usize;
        let w: Vec<f32> = (0..n_rows * k_cols)
            .map(|i| ((i as f32) * 0.029).sin() * 0.35)
            .collect();
        let x_in: Vec<f32> = (0..m_batch * k_cols)
            .map(|i| ((i as f32) * 0.031).cos() * 0.45)
            .collect();
        let mut raw = Vec::with_capacity(n_rows * (k_cols / 32) * 34);
        for r in 0..n_rows {
            raw.extend_from_slice(&quantize_q8_0_row(&w[r * k_cols..(r + 1) * k_cols]).unwrap());
        }
        let rep = dubu_core::core::repack_q8_0_bytes(&raw, n_rows, k_cols, true).unwrap();
        let qs_buf = dev.create_u32_from_vec_u8(rep.qs);
        let sc_buf = dev.create_u32_from_vec_u8(rep.scales);
        let gout = dev.empty_f32(m_batch * n_rows);
        let scratch = dev.empty_f32(m_batch * n_rows * 4);
        let x_qs = dev.empty_u32((m_batch * k_cols / 4).next_multiple_of(4));
        let x_scales = dev.empty_f32(m_batch * (k_cols / 32));
        gemm::gemm_q8_0_soa_with_scratch(
            &dev,
            &qs_buf,
            &sc_buf,
            &dev.create_f32(&x_in),
            &gout,
            Some(&scratch),
            Some(&x_qs),
            Some(&x_scales),
            m_batch,
            n_rows,
            k_cols,
            rep.qs_row_stride_u32,
            rep.scales_per_row_u32,
        );
        let gpu = dev.read_f32(&gout).unwrap();
        let bpr = (k_cols / 32) * 34;
        let mut deq_w = vec![0.0f32; n_rows * k_cols];
        for r in 0..n_rows {
            dequantize_row(
                DType::Q8_0,
                &raw[r * bpr..(r + 1) * bpr],
                &mut deq_w[r * k_cols..(r + 1) * k_cols],
            )
            .unwrap();
        }
        let mut max_err = 0.0f32;
        for b in 0..m_batch {
            for r in 0..n_rows {
                let xr = &x_in[b * k_cols..(b + 1) * k_cols];
                let wr = &deq_w[r * k_cols..(r + 1) * k_cols];
                let cpu_val: f32 = xr.iter().zip(wr.iter()).map(|(a, b)| a * b).sum();
                max_err = max_err.max((gpu[b * n_rows + r] - cpu_val).abs());
            }
        }
        assert!(max_err < 2e-1, "batch=130 cols=256 gemm max_err={max_err}");
    }
    {
        let m_batch = 9usize;
        let n_rows = 32usize;
        let k_cols = 21504usize;
        let w: Vec<f32> = (0..n_rows * k_cols)
            .map(|i| (((i as f32) * 0.013).sin() + 0.5) * 0.02)
            .collect();
        let x_in: Vec<f32> = (0..m_batch * k_cols)
            .map(|i| {
                if i % 97 == 0 {
                    40000.0
                } else {
                    (((i as f32) * 0.019).cos() + 1.5) * 1000.0
                }
            })
            .collect();
        let mut raw = Vec::with_capacity(n_rows * (k_cols / 32) * 34);
        for r in 0..n_rows {
            raw.extend_from_slice(&quantize_q8_0_row(&w[r * k_cols..(r + 1) * k_cols]).unwrap());
        }
        let rep = dubu_core::core::repack_q8_0_bytes(&raw, n_rows, k_cols, true).unwrap();
        let qs_buf = dev.create_u32_from_vec_u8(rep.qs);
        let sc_buf = dev.create_u32_from_vec_u8(rep.scales);
        let gout = dev.empty_f32(m_batch * n_rows);
        let scratch = dev.empty_f32(m_batch * n_rows * 4);
        let x_qs = dev.empty_u32((m_batch * k_cols / 4).next_multiple_of(4));
        let x_scales = dev.empty_f32(m_batch * (k_cols / 32));
        gemm::gemm_q8_0_soa_with_scratch(
            &dev,
            &qs_buf,
            &sc_buf,
            &dev.create_f32(&x_in),
            &gout,
            Some(&scratch),
            Some(&x_qs),
            Some(&x_scales),
            m_batch,
            n_rows,
            k_cols,
            rep.qs_row_stride_u32,
            rep.scales_per_row_u32,
        );
        let gpu = dev.read_f32(&gout).unwrap();
        let bpr = (k_cols / 32) * 34;
        let mut deq_w = vec![0.0f32; n_rows * k_cols];
        for r in 0..n_rows {
            dequantize_row(
                DType::Q8_0,
                &raw[r * bpr..(r + 1) * bpr],
                &mut deq_w[r * k_cols..(r + 1) * k_cols],
            )
            .unwrap();
        }
        let mut max_rel = 0.0f32;
        for b in 0..m_batch {
            for r in 0..n_rows {
                let xr = &x_in[b * k_cols..(b + 1) * k_cols];
                let wr = &deq_w[r * k_cols..(r + 1) * k_cols];
                let cpu_val: f32 = xr.iter().zip(wr.iter()).map(|(a, b)| a * b).sum();
                assert!(
                    gpu[b * n_rows + r].is_finite(),
                    "non-finite output at ({b},{r})"
                );
                let rel = (gpu[b * n_rows + r] - cpu_val).abs() / cpu_val.abs().max(1.0);
                max_rel = max_rel.max(rel);
            }
        }
        assert!(max_rel < 2e-2, "large-K gemm max_rel={max_rel}");
    }
}
