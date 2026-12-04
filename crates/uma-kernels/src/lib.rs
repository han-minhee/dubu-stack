#![allow(
    clippy::manual_is_multiple_of,
    clippy::assign_op_pattern,
    clippy::manual_clamp,
    clippy::unnecessary_cast
)]

pub mod activation;
pub mod attention;
pub mod backend;
pub mod deltanet;
pub mod embedding;
pub mod fp16_util;
pub mod gemm;
pub mod gemv;
pub mod hyperconn;
pub mod indexer;
pub mod norm;
pub mod rope;
pub mod sampling;
pub mod shortconv;
pub mod uma_quant_kernels;

pub use backend::{BackendPreference, GpuBuffer, KernelError, Result, UmaDevice};

#[cfg(test)]
mod tests {
    use super::*;
    use uma_core::{
        DType, dequantize_row, f32_to_f16_bits, quantize_q4_0_row, quantize_q4_k_row,
        quantize_q8_0_row, repack_q4_0, repack_q4_k, repack_q8_0,
    };

    fn test_device() -> UmaDevice {
        UmaDevice::init(BackendPreference::Auto)
            .expect("GPU/Compute device required for uma-kernels tests")
    }

    fn max_abs_diff(a: &[f32], b: &[f32]) -> f32 {
        assert_eq!(a.len(), b.len());
        a.iter()
            .zip(b.iter())
            .map(|(x, y)| (x - y).abs())
            .fold(0.0f32, f32::max)
    }

    #[test]
    fn gpu_rms_norm_and_fused_add() {
        let dev = test_device();
        let rows = 3;
        let cols = 512;
        let eps = 1e-5f32;
        let x: Vec<f32> = (0..rows * cols)
            .map(|i| ((i as f32) * 0.017).sin())
            .collect();
        let delta: Vec<f32> = (0..rows * cols)
            .map(|i| ((i as f32) * 0.023).cos() * 0.5)
            .collect();
        let w: Vec<f32> = (0..cols)
            .map(|i| 0.8 + 0.4 * ((i as f32) * 0.01).sin())
            .collect();

        let gx = dev.create_f32(&x);
        let gw = dev.create_f32(&w);
        let gout = dev.empty_f32(rows * cols);
        norm::rms_norm(&dev, &gx, &gw, &gout, rows, cols, eps);
        let gpu_out = dev.read_f32(&gout).unwrap();

        for r in 0..rows {
            let slice = &x[r * cols..(r + 1) * cols];
            let ss: f32 = slice.iter().map(|v| v * v).sum::<f32>() / cols as f32;
            let inv = 1.0 / (ss + eps).sqrt();
            let expected: Vec<f32> = slice
                .iter()
                .zip(w.iter())
                .map(|(v, wt)| v * inv * wt)
                .collect();
            let err = max_abs_diff(&gpu_out[r * cols..(r + 1) * cols], &expected);
            assert!(err < 1e-4, "rms_norm err={err}");
        }

        let gres = dev.create_f32(&x);
        let gdelta = dev.create_f32(&delta);
        let gnormed = dev.empty_f32(rows * cols);
        norm::fused_add_rms_norm(&dev, &gres, &gdelta, &gw, &gnormed, rows, cols, eps);
        let gpu_res = dev.read_f32(&gres).unwrap();
        let gpu_normed = dev.read_f32(&gnormed).unwrap();
        for r in 0..rows {
            let sum_row: Vec<f32> = x[r * cols..(r + 1) * cols]
                .iter()
                .zip(delta[r * cols..(r + 1) * cols].iter())
                .map(|(a, b)| a + b)
                .collect();
            let ss: f32 = sum_row.iter().map(|v| v * v).sum::<f32>() / cols as f32;
            let inv = 1.0 / (ss + eps).sqrt();
            let expected: Vec<f32> = sum_row
                .iter()
                .zip(w.iter())
                .map(|(v, wt)| v * inv * wt)
                .collect();
            assert!(max_abs_diff(&gpu_res[r * cols..(r + 1) * cols], &sum_row) < 1e-5);
            assert!(max_abs_diff(&gpu_normed[r * cols..(r + 1) * cols], &expected) < 1e-4);
        }
    }

    #[test]
    fn gpu_fused_swiglu_and_softmax() {
        let dev = test_device();
        let n = 512;
        let gate: Vec<f32> = (0..n).map(|i| ((i as f32) - 256.0) * 0.02).collect();
        let up: Vec<f32> = (0..n).map(|i| ((i as f32) * 0.05).cos()).collect();
        let g_gate = dev.create_f32(&gate);
        let g_up = dev.create_f32(&up);
        let g_out = dev.empty_f32(n);
        activation::fused_swiglu(&dev, &g_gate, &g_up, &g_out, n);
        let gpu_out = dev.read_f32(&g_out).unwrap();
        let cpu_out: Vec<f32> = gate
            .iter()
            .zip(up.iter())
            .map(|(g, u)| (g / (1.0 + (-g).exp())) * u)
            .collect();
        assert!(max_abs_diff(&gpu_out, &cpu_out) < 1e-4);

        let g_sm = dev.empty_f32(n);
        activation::softmax_rows(&dev, &g_gate, &g_sm, 2, 256);
        let gpu_sm = dev.read_f32(&g_sm).unwrap();
        for r in 0..2 {
            let row = &gate[r * 256..(r + 1) * 256];
            let mx = row.iter().copied().fold(f32::NEG_INFINITY, f32::max);
            let exps: Vec<f32> = row.iter().map(|v| (v - mx).exp()).collect();
            let sum: f32 = exps.iter().sum();
            let expected: Vec<f32> = exps.iter().map(|e| e / sum).collect();
            assert!(max_abs_diff(&gpu_sm[r * 256..(r + 1) * 256], &expected) < 1e-5);
        }
    }

    #[test]
    fn gpu_gemv_all_dtypes_and_ksplit() {
        let dev = test_device();
        let rows = 32;
        let cols = 512;
        let batch = 3;
        let w_f32: Vec<f32> = (0..rows * cols)
            .map(|i| ((i as f32) * 0.011).sin() * 0.7)
            .collect();
        let x: Vec<f32> = (0..batch * cols)
            .map(|i| ((i as f32) * 0.031).cos() * 0.5)
            .collect();

        let gx = dev.create_f32(&x);
        let gout = dev.empty_f32(batch * rows);

        // 1. F32 GEMV
        let gw_f32 = dev.create_f32(&w_f32);
        gemv::gemv_f32(&dev, &gw_f32, &gx, &gout, rows, cols, batch);
        let gpu_f32 = dev.read_f32(&gout).unwrap();
        let mut cpu_f32 = vec![0.0f32; batch * rows];
        for b in 0..batch {
            for r in 0..rows {
                cpu_f32[b * rows + r] = w_f32[r * cols..(r + 1) * cols]
                    .iter()
                    .zip(x[b * cols..(b + 1) * cols].iter())
                    .map(|(a, c)| a * c)
                    .sum();
            }
        }
        assert!(max_abs_diff(&gpu_f32, &cpu_f32) < 1e-3, "f32 gemv mismatch");

        // 2. F16 packed GEMV
        let w_f16_u32: Vec<u32> = w_f32
            .as_chunks::<2>()
            .0
            .iter()
            .map(|c| (f32_to_f16_bits(c[0]) as u32) | ((f32_to_f16_bits(c[1]) as u32) << 16))
            .collect();
        let gw_f16 = dev.create_u32(&w_f16_u32);
        gemv::gemv_f16_packed(&dev, &gw_f16, &gx, &gout, rows, cols, batch);
        let gpu_f16 = dev.read_f32(&gout).unwrap();
        assert!(max_abs_diff(&gpu_f16, &cpu_f32) < 5e-2, "f16 gemv mismatch");

        // 3. Q4_K Direct vs Q4_K SoA (ksplit=1 and ksplit=2)
        let mut raw_q4k = Vec::new();
        for r in 0..rows {
            raw_q4k
                .extend_from_slice(&quantize_q4_k_row(&w_f32[r * cols..(r + 1) * cols]).unwrap());
        }
        let mut deq_q4k = vec![0.0f32; rows * cols];
        let rb = DType::Q4_K.row_bytes(cols).unwrap();
        for r in 0..rows {
            dequantize_row(
                DType::Q4_K,
                &raw_q4k[r * rb..(r + 1) * rb],
                &mut deq_q4k[r * cols..(r + 1) * cols],
            )
            .unwrap();
        }
        let mut cpu_q4k = vec![0.0f32; batch * rows];
        for b in 0..batch {
            for r in 0..rows {
                cpu_q4k[b * rows + r] = deq_q4k[r * cols..(r + 1) * cols]
                    .iter()
                    .zip(x[b * cols..(b + 1) * cols].iter())
                    .map(|(a, c)| a * c)
                    .sum();
            }
        }

        let g_raw_q4k = dev.create_u32_from_bytes(&raw_q4k);
        gemv::gemv_q4k_direct(&dev, &g_raw_q4k, &gx, &gout, rows, cols, batch);
        let gpu_direct = dev.read_f32(&gout).unwrap();
        assert!(
            max_abs_diff(&gpu_direct, &cpu_q4k) < 5e-2,
            "q4k direct mismatch: {}",
            max_abs_diff(&gpu_direct, &cpu_q4k)
        );

        let rep_q4k = repack_q4_k(&raw_q4k, rows, cols).unwrap();
        let g_qs = dev.create_u32(&rep_q4k.qs);
        let g_sm = dev.create_u32(&rep_q4k.scales_mins);
        gemv::gemv_q4k_soa(&dev, &g_qs, &g_sm, &gx, &gout, None, rows, cols, batch, 1);
        let gpu_soa1 = dev.read_f32(&gout).unwrap();
        assert!(
            max_abs_diff(&gpu_soa1, &cpu_q4k) < 5e-2,
            "q4k soa ksplit=1 mismatch"
        );
        gemv::gemv_q4k_soa_row_pair(&dev, &g_qs, &g_sm, &gx, &gout, rows, cols, batch);
        let gpu_rp = dev.read_f32(&gout).unwrap();
        assert!(
            max_abs_diff(&gpu_rp, &cpu_q4k) < 5e-2,
            "q4k soa row-pair mismatch: {}",
            max_abs_diff(&gpu_rp, &cpu_q4k)
        );

        let partial = dev.empty_f32(batch * rows * 2);
        gemv::gemv_q4k_soa(
            &dev,
            &g_qs,
            &g_sm,
            &gx,
            &gout,
            Some(&partial),
            rows,
            cols,
            batch,
            2,
        );
        let gpu_soa2 = dev.read_f32(&gout).unwrap();
        assert!(
            max_abs_diff(&gpu_soa2, &cpu_q4k) < 5e-2,
            "q4k soa ksplit=2 mismatch"
        );

        // 4. Q8_0 SoA and Q4_0 SoA GEMV
        let mut raw_q8 = Vec::new();
        let mut raw_q4_0 = Vec::new();
        for r in 0..rows {
            raw_q8.extend_from_slice(&quantize_q8_0_row(&w_f32[r * cols..(r + 1) * cols]).unwrap());
            raw_q4_0
                .extend_from_slice(&quantize_q4_0_row(&w_f32[r * cols..(r + 1) * cols]).unwrap());
        }
        let rep8 = repack_q8_0(&raw_q8, rows, cols).unwrap();
        let g8_q = dev.create_u32(&rep8.qs);
        let g8_s = dev.create_u32(&rep8.scales);
        gemv::gemv_q8_0_soa(
            &dev,
            &g8_q,
            &g8_s,
            &gx,
            &gout,
            rows,
            cols,
            rep8.scales_per_row_u32,
            batch,
        );
        let gpu_q8 = dev.read_f32(&gout).unwrap();
        assert!(
            max_abs_diff(&gpu_q8, &cpu_f32) < 0.25,
            "q8_0 soa gemv mismatch"
        );

        let rep4 = repack_q4_0(&raw_q4_0, rows, cols).unwrap();
        let g4_q = dev.create_u32(&rep4.qs);
        let g4_s = dev.create_u32(&rep4.scales);
        gemv::gemv_q4_0_soa(
            &dev,
            &g4_q,
            &g4_s,
            &gx,
            &gout,
            rows,
            cols,
            rep4.scales_per_row_u32,
            batch,
        );
        let gpu_q4_0 = dev.read_f32(&gout).unwrap();
        assert!(
            max_abs_diff(&gpu_q4_0, &cpu_f32) < 1.0,
            "q4_0 soa gemv mismatch"
        );
    }

    #[test]
    fn gpu_gemm_prefill_matches_cpu() {
        let dev = test_device();
        let batch = 20;
        let rows = 36;
        let cols = 256;
        let w_f32: Vec<f32> = (0..rows * cols)
            .map(|i| ((i as f32) * 0.013).sin() * 0.4)
            .collect();
        let x: Vec<f32> = (0..batch * cols)
            .map(|i| ((i as f32) * 0.019).cos() * 0.6)
            .collect();
        let mut raw_q4k = Vec::new();
        for r in 0..rows {
            raw_q4k
                .extend_from_slice(&quantize_q4_k_row(&w_f32[r * cols..(r + 1) * cols]).unwrap());
        }
        let mut deq = vec![0.0f32; rows * cols];
        let rb = DType::Q4_K.row_bytes(cols).unwrap();
        for r in 0..rows {
            dequantize_row(
                DType::Q4_K,
                &raw_q4k[r * rb..(r + 1) * rb],
                &mut deq[r * cols..(r + 1) * cols],
            )
            .unwrap();
        }
        let mut cpu_out = vec![0.0f32; batch * rows];
        for b in 0..batch {
            for r in 0..rows {
                cpu_out[b * rows + r] = deq[r * cols..(r + 1) * cols]
                    .iter()
                    .zip(x[b * cols..(b + 1) * cols].iter())
                    .map(|(a, c)| a * c)
                    .sum();
            }
        }

        let rep = repack_q4_k(&raw_q4k, rows, cols).unwrap();
        let g_qs = dev.create_u32(&rep.qs);
        let g_sm = dev.create_u32(&rep.scales_mins);
        let gx = dev.create_f32(&x);
        let gout = dev.empty_f32(batch * rows);
        gemm::gemm_q4k_soa(&dev, &g_qs, &g_sm, &gx, &gout, batch, rows, cols);
        let gpu_out = dev.read_f32(&gout).unwrap();
        assert!(max_abs_diff(&gpu_out, &cpu_out) < 5e-2);

        // Non-multiple-of-32 Q4_0 and Q8_0 SoA 32x32x32 prefill GEMM parity check
        let b2 = 35usize;
        let r2 = 67usize;
        let c2 = 128usize;
        let w2: Vec<f32> = (0..r2 * c2)
            .map(|i| ((i as f32) * 0.017).sin() * 0.5)
            .collect();
        let x2: Vec<f32> = (0..b2 * c2)
            .map(|i| ((i as f32) * 0.023).cos() * 0.7)
            .collect();
        let gx2 = dev.create_f32(&x2);

        let mut raw_q4 = Vec::new();
        let mut raw_q8 = Vec::new();
        for r in 0..r2 {
            let row = &w2[r * c2..(r + 1) * c2];
            raw_q4.extend_from_slice(&quantize_q4_0_row(row).unwrap());
            raw_q8.extend_from_slice(&quantize_q8_0_row(row).unwrap());
        }

        let mut deq4 = vec![0.0f32; r2 * c2];
        let rb4 = DType::Q4_0.row_bytes(c2).unwrap();
        for r in 0..r2 {
            dequantize_row(
                DType::Q4_0,
                &raw_q4[r * rb4..(r + 1) * rb4],
                &mut deq4[r * c2..(r + 1) * c2],
            )
            .unwrap();
        }
        let mut cpu4 = vec![0.0f32; b2 * r2];
        for b in 0..b2 {
            for r in 0..r2 {
                cpu4[b * r2 + r] = deq4[r * c2..(r + 1) * c2]
                    .iter()
                    .zip(x2[b * c2..(b + 1) * c2].iter())
                    .map(|(a, c)| a * c)
                    .sum();
            }
        }
        let rep4 = repack_q4_0(&raw_q4, r2, c2).unwrap();
        let gqs4 = dev.create_u32(&rep4.qs);
        let gsc4 = dev.create_u32(&rep4.scales);
        let go4 = dev.empty_f32(b2 * r2);
        gemm::gemm_q4_0_soa(
            &dev,
            &gqs4,
            &gsc4,
            &gx2,
            &go4,
            b2,
            r2,
            c2,
            rep4.scales_per_row_u32,
        );
        let go4_diff = max_abs_diff(&dev.read_f32(&go4).unwrap(), &cpu4);
        assert!(go4_diff < 1e-1, "gemm_q4_0_soa max_abs_diff={go4_diff}");

        let mut deq8 = vec![0.0f32; r2 * c2];
        let rb8 = DType::Q8_0.row_bytes(c2).unwrap();
        for r in 0..r2 {
            dequantize_row(
                DType::Q8_0,
                &raw_q8[r * rb8..(r + 1) * rb8],
                &mut deq8[r * c2..(r + 1) * c2],
            )
            .unwrap();
        }
        let mut cpu8 = vec![0.0f32; b2 * r2];
        for b in 0..b2 {
            for r in 0..r2 {
                cpu8[b * r2 + r] = deq8[r * c2..(r + 1) * c2]
                    .iter()
                    .zip(x2[b * c2..(b + 1) * c2].iter())
                    .map(|(a, c)| a * c)
                    .sum();
            }
        }
        let rep8 = repack_q8_0(&raw_q8, r2, c2).unwrap();
        let gqs8 = dev.create_u32(&rep8.qs);
        let gsc8 = dev.create_u32(&rep8.scales);
        let go8 = dev.empty_f32(b2 * r2);
        gemm::gemm_q8_0_soa(
            &dev,
            &gqs8,
            &gsc8,
            &gx2,
            &go8,
            b2,
            r2,
            c2,
            rep8.scales_per_row_u32,
        );
        assert!(max_abs_diff(&dev.read_f32(&go8).unwrap(), &cpu8) < 5e-2);

        // Odd >64 boundary test for 64x64x32 F16Packed, Q4_0, and Q8_0 prefill GEMM
        let b3 = 67usize;
        let r3 = 131usize;
        let c3 = 128usize;
        let w3: Vec<f32> = (0..r3 * c3)
            .map(|i| ((i as f32) * 0.011).cos() * 0.4)
            .collect();
        let x3: Vec<f32> = (0..b3 * c3)
            .map(|i| ((i as f32) * 0.019).sin() * 0.6)
            .collect();
        let gx3 = dev.create_f32(&x3);
        let mut packed_f16 = Vec::with_capacity(r3 * (c3 / 2));
        let mut w3_f16 = vec![0.0f32; r3 * c3];
        for i in 0..(r3 * c3 / 2) {
            let b0 = f32_to_f16_bits(w3[i * 2]);
            let b1 = f32_to_f16_bits(w3[i * 2 + 1]);
            packed_f16.push((b0 as u32) | ((b1 as u32) << 16));
            w3_f16[i * 2] = half::f16::from_bits(b0).to_f32();
            w3_f16[i * 2 + 1] = half::f16::from_bits(b1).to_f32();
        }
        let mut cpu_f16 = vec![0.0f32; b3 * r3];
        for b in 0..b3 {
            for r in 0..r3 {
                cpu_f16[b * r3 + r] = w3_f16[r * c3..(r + 1) * c3]
                    .iter()
                    .zip(x3[b * c3..(b + 1) * c3].iter())
                    .map(|(a, c)| a * c)
                    .sum();
            }
        }
        let gf16 = dev.create_u32(&packed_f16);
        let go_f16 = dev.empty_f32(b3 * r3);
        gemm::gemm_f16_packed(&dev, &gf16, &gx3, &go_f16, b3, r3, c3);
        let f16_diff = max_abs_diff(&dev.read_f32(&go_f16).unwrap(), &cpu_f16);
        assert!(f16_diff < 1e-1, "gemm_f16_packed max_abs_diff={f16_diff}");
    }

    #[test]
    fn gpu_rope_kv_and_flash_attention_f16_and_q8() {
        let dev = test_device();
        let n_heads = 4usize;
        let n_kv_heads = 2usize;
        let head_dim = 64usize;
        let block_size = 16usize;
        let batch = 3usize;

        for kv_q8 in [false, true] {
            let row_stride_u32 = if kv_q8 {
                (head_dim / 32) * 9
            } else {
                head_dim / 2
            };
            let cache_words = 2 * block_size * n_kv_heads * row_stride_u32;
            let k_cache = dev.empty_u32(cache_words);
            let v_cache = dev.empty_u32(cache_words);
            let block_table = dev.create_u32(&[0, 1]);

            let q_data: Vec<f32> = (0..batch * n_heads * head_dim)
                .map(|i| ((i as f32) * 0.03).sin() * 0.5)
                .collect();
            let k_data: Vec<f32> = (0..batch * n_kv_heads * head_dim)
                .map(|i| ((i as f32) * 0.05).cos() * 0.5)
                .collect();
            let v_data: Vec<f32> = (0..batch * n_kv_heads * head_dim)
                .map(|i| ((i as f32) * 0.07).sin() * 0.4)
                .collect();

            let gq = dev.create_f32(&q_data);
            let gk = dev.create_f32(&k_data);
            let gv = dev.create_f32(&v_data);
            let gout = dev.empty_f32(batch * n_heads * head_dim);

            rope::fused_rope_kv_write(
                &dev,
                &gq,
                &gk,
                &gv,
                None,
                None,
                &block_table,
                &k_cache,
                &v_cache,
                0,
                batch,
                n_heads,
                n_kv_heads,
                head_dim,
                block_size,
                row_stride_u32,
                10000.0,
                1e-6,
                true,
                kv_q8,
            );

            attention::flash_attention(
                &dev,
                &gq,
                &block_table,
                &k_cache,
                &v_cache,
                &gout,
                0,
                batch,
                n_heads,
                n_kv_heads,
                head_dim,
                block_size,
                row_stride_u32,
                kv_q8,
            );

            let gpu_attn = dev.read_f32(&gout).unwrap();
            let q_rot = dev.read_f32(&gq).unwrap();
            let k_rot = dev.read_f32(&gk).unwrap();

            // CPU causal GQA attention over exact rotated Q/K and V
            let scale = 1.0 / (head_dim as f32).sqrt();
            let gqa = n_heads / n_kv_heads;
            let mut cpu_attn = vec![0.0f32; batch * n_heads * head_dim];
            for b in 0..batch {
                for h in 0..n_heads {
                    let kv_h = h / gqa;
                    let qh = &q_rot[(b * n_heads + h) * head_dim..(b * n_heads + h + 1) * head_dim];
                    let mut scores = Vec::with_capacity(b + 1);
                    for t in 0..=b {
                        let kh = &k_rot[(t * n_kv_heads + kv_h) * head_dim
                            ..(t * n_kv_heads + kv_h + 1) * head_dim];
                        let s: f32 =
                            qh.iter().zip(kh.iter()).map(|(a, c)| a * c).sum::<f32>() * scale;
                        scores.push(s);
                    }
                    let mx = scores.iter().copied().fold(f32::NEG_INFINITY, f32::max);
                    let exps: Vec<f32> = scores.iter().map(|s| (s - mx).exp()).collect();
                    let sum: f32 = exps.iter().sum();
                    for d in 0..head_dim {
                        let mut acc = 0.0f32;
                        for (t, &e) in exps.iter().enumerate() {
                            acc += (e / sum) * v_data[(t * n_kv_heads + kv_h) * head_dim + d];
                        }
                        cpu_attn[(b * n_heads + h) * head_dim + d] = acc;
                    }
                }
            }
            let tol = if kv_q8 { 2e-2 } else { 2e-3 };
            let err = max_abs_diff(&gpu_attn, &cpu_attn);
            assert!(err < tol, "flash_attention kv_q8={kv_q8} err={err}");
        }
    }

    #[test]
    fn gpu_embedding_and_argmax() {
        let dev = test_device();
        let vocab = 128usize;
        let hidden = 256usize;
        let mut table = Vec::with_capacity(vocab * hidden);
        for i in 0..vocab * hidden {
            table.push(((i as f32) * 0.021).sin());
        }
        let g_table = dev.create_f32(&table);
        let g_toks = dev.create_u32(&[5, 42]);
        let g_out = dev.empty_f32(2 * hidden);
        embedding::embedding_f32(&dev, &g_table, &g_toks, &g_out, 2, hidden);
        let gpu_emb = dev.read_f32(&g_out).unwrap();
        assert!(max_abs_diff(&gpu_emb[..hidden], &table[5 * hidden..6 * hidden]) < 1e-6);
        assert!(max_abs_diff(&gpu_emb[hidden..], &table[42 * hidden..43 * hidden]) < 1e-6);

        let mut logits = vec![-1.0f32; 1024];
        logits[777] = 9.5;
        let g_logits = dev.create_f32(&logits);
        let g_idx = dev.empty_u32(1);
        sampling::argmax_f32(&dev, &g_logits, &g_idx, logits.len());
        let idx = dev.read_u32(&g_idx).unwrap();
        assert_eq!(idx[0], 777);
    }

    #[test]
    fn gpu_frontier_activations_and_norms() {
        let dev = test_device();
        let n = 128usize;
        let gate: Vec<f32> = (0..n).map(|i| ((i as f32) - 64.0) * 0.08).collect();
        let up: Vec<f32> = (0..n).map(|i| ((i as f32) * 0.11).cos() * 2.5).collect();
        let gg = dev.create_f32(&gate);
        let gu = dev.create_f32(&up);
        let gout = dev.empty_f32(n);

        // GeGLU
        activation::fused_geglu(&dev, &gg, &gu, &gout, n);
        let gpu_geglu = dev.read_f32(&gout).unwrap();
        let cpu_geglu: Vec<f32> = gate
            .iter()
            .zip(up.iter())
            .map(|(&g, &u)| {
                let t = (0.797_884_6_f32 * (g + 0.044715 * g * g * g)).tanh();
                0.5 * g * (1.0 + t) * u
            })
            .collect();
        assert!(max_abs_diff(&gpu_geglu, &cpu_geglu) < 1e-4);

        // SwiGLU-OAI
        activation::fused_swiglu_oai(&dev, &gg, &gu, &gout, n, 1.702, 7.0);
        let gpu_oai = dev.read_f32(&gout).unwrap();
        let cpu_oai: Vec<f32> = gate
            .iter()
            .zip(up.iter())
            .map(|(&g, &u)| {
                let gc = g.min(7.0);
                let uc = u.clamp(-7.0, 7.0);
                gc * (1.0 / (1.0 + (-1.702 * gc).exp())) * (uc + 1.0)
            })
            .collect();
        assert!(max_abs_diff(&gpu_oai, &cpu_oai) < 1e-4);

        // SiTU
        activation::fused_situ(&dev, &gg, &gu, &gout, n, 2.0, 3.0);
        let gpu_situ = dev.read_f32(&gout).unwrap();
        let cpu_situ: Vec<f32> = gate
            .iter()
            .zip(up.iter())
            .map(|(&g, &u)| {
                let sig = 1.0 / (1.0 + (-g).exp());
                let act = 2.0 * (g / 2.0).tanh() * sig;
                let uu = 3.0 * (u / 3.0).tanh();
                act * uu
            })
            .collect();
        assert!(max_abs_diff(&gpu_situ, &cpu_situ) < 1e-4);

        // Softcap
        let gsc = dev.create_f32(&gate);
        activation::softcap_tanh(&dev, &gsc, n, 30.0);
        let gpu_sc = dev.read_f32(&gsc).unwrap();
        let cpu_sc: Vec<f32> = gate.iter().map(|&v| 30.0 * (v / 30.0).tanh()).collect();
        assert!(max_abs_diff(&gpu_sc, &cpu_sc) < 1e-4);

        // Weightless RMSNorm, L2 norm, L2 clip, Gated RMSNorm (rows=4, cols=32)
        let rows = 4;
        let cols = 32;
        let eps = 1e-6f32;
        let scale: Vec<f32> = (0..cols).map(|i| 0.5 + (i as f32) * 0.03).collect();
        let gscale = dev.create_f32(&scale);

        norm::rms_norm_no_weight(&dev, &gg, &gout, rows, cols, eps);
        let gpu_rmsnw = dev.read_f32(&gout).unwrap();
        for r in 0..rows {
            let row = &gate[r * cols..(r + 1) * cols];
            let inv = 1.0 / (row.iter().map(|x| x * x).sum::<f32>() / cols as f32 + eps).sqrt();
            let cpu: Vec<f32> = row.iter().map(|&x| x * inv).collect();
            assert!(max_abs_diff(&gpu_rmsnw[r * cols..(r + 1) * cols], &cpu) < 1e-4);
        }

        norm::l2_norm_rows(&dev, &gg, &gout, rows, cols, eps);
        let gpu_l2 = dev.read_f32(&gout).unwrap();
        for r in 0..rows {
            let row = &gate[r * cols..(r + 1) * cols];
            let inv = 1.0 / (row.iter().map(|x| x * x).sum::<f32>() + eps).sqrt();
            let cpu: Vec<f32> = row.iter().map(|&x| x * inv).collect();
            assert!(max_abs_diff(&gpu_l2[r * cols..(r + 1) * cols], &cpu) < 1e-4);
        }

        norm::l2_clip_rows(&dev, &gg, Some(&gscale), &gout, rows, cols, 5.0, eps);
        let gpu_clip = dev.read_f32(&gout).unwrap();
        for r in 0..rows {
            let row = &gate[r * cols..(r + 1) * cols];
            let nrm = (row.iter().map(|x| x * x).sum::<f32>() + eps).sqrt();
            let cf = (5.0 / nrm).min(1.0);
            let cpu: Vec<f32> = row
                .iter()
                .zip(scale.iter())
                .map(|(&x, &s)| x * s * cf)
                .collect();
            assert!(max_abs_diff(&gpu_clip[r * cols..(r + 1) * cols], &cpu) < 1e-4);
        }

        norm::gated_rms_norm(&dev, &gg, &gscale, &gu, &gout, rows, cols, eps);
        let gpu_grm = dev.read_f32(&gout).unwrap();
        for r in 0..rows {
            let row = &gate[r * cols..(r + 1) * cols];
            let urow = &up[r * cols..(r + 1) * cols];
            let inv = 1.0 / (row.iter().map(|x| x * x).sum::<f32>() / cols as f32 + eps).sqrt();
            let cpu: Vec<f32> = (0..cols)
                .map(|c| {
                    let z = urow[c];
                    row[c] * inv * scale[c] * (z / (1.0 + (-z).exp()))
                })
                .collect();
            assert!(max_abs_diff(&gpu_grm[r * cols..(r + 1) * cols], &cpu) < 1e-4);
        }
    }

    #[test]
    fn gpu_frontier_rope_variants() {
        let dev = test_device();
        let batch = 2;
        let n_heads = 2;
        let head_dim = 16;
        let rot_dim = 8;
        let rope_offset = 4;
        let pos_start = 3;
        let x: Vec<f32> = (0..batch * n_heads * head_dim)
            .map(|i| ((i as f32) * 0.13).sin())
            .collect();
        let freqs = vec![1.0f32, 3.0, 9.0, 27.0];
        let gfreqs = dev.create_f32(&freqs);

        // Apply forward offset + custom frequency NeoX RoPE, then apply inverse (`derope`) -> must recover original!
        let gbuf = dev.create_f32(&x);
        let mut cfg = rope::RopeConfig::standard(head_dim, 10000.0, true);
        cfg.rot_dim = rot_dim;
        cfg.rope_offset = rope_offset;
        cfg.custom_freqs = Some(&gfreqs);
        rope::rope_apply_inplace(&dev, &gbuf, pos_start, batch, n_heads, head_dim, cfg);
        let after_fwd = dev.read_f32(&gbuf).unwrap();
        // Verify unrotated dims [0..4] and [12..16] are completely unchanged and rotated dims match base_freq / ff
        for b in 0..batch {
            let pos = (pos_start + b) as f32;
            for h in 0..n_heads {
                let off = (b * n_heads + h) * head_dim;
                assert!(max_abs_diff(&after_fwd[off..off + 4], &x[off..off + 4]) < 1e-6);
                assert!(
                    max_abs_diff(&after_fwd[off + 12..off + 16], &x[off + 12..off + 16]) < 1e-6
                );
                let half_r = rot_dim / 2;
                for p in 0..half_r {
                    let freq = 10000.0f32.powf(-2.0 * (p as f32) / (rot_dim as f32)) / freqs[p];
                    let ang = pos * freq;
                    let x0 = x[off + rope_offset + p];
                    let x1 = x[off + rope_offset + p + half_r];
                    assert!(
                        (after_fwd[off + rope_offset + p] - (x0 * ang.cos() - x1 * ang.sin()))
                            .abs()
                            < 1e-5
                    );
                    assert!(
                        (after_fwd[off + rope_offset + p + half_r]
                            - (x0 * ang.sin() + x1 * ang.cos()))
                        .abs()
                            < 1e-5
                    );
                }
            }
        }
        cfg.inverse = true;
        rope::rope_apply_inplace(&dev, &gbuf, pos_start, batch, n_heads, head_dim, cfg);
        let roundtrip = dev.read_f32(&gbuf).unwrap();
        assert!(max_abs_diff(&roundtrip, &x) < 1e-5);
    }

    #[test]
    fn gpu_frontier_attention_variants() {
        let dev = test_device();
        let seq_len = 6usize;
        let n_heads = 4usize;
        let n_kv_heads = 2usize;
        let head_dim = 32usize;
        let block_size = 4usize;
        let row_stride_u32 = head_dim / 2;

        let k_data: Vec<f32> = (0..seq_len * n_kv_heads * head_dim)
            .map(|i| ((i as f32) * 0.09).cos() * 0.5)
            .collect();
        let v_data: Vec<f32> = (0..seq_len * n_kv_heads * head_dim)
            .map(|i| ((i as f32) * 0.14).sin() * 0.6)
            .collect();
        let q_data: Vec<f32> = (0..seq_len * n_heads * head_dim)
            .map(|i| ((i as f32) * 0.17).sin() * 0.5)
            .collect();

        let n_blocks = seq_len.div_ceil(block_size);
        let gk = dev.create_f32(&k_data);
        let gv = dev.create_f32(&v_data);
        let gq = dev.create_f32(&q_data);
        let gbt = dev.create_u32(&(0..n_blocks as u32).collect::<Vec<_>>());
        let gkc = dev.empty_u32(n_blocks * block_size * n_kv_heads * row_stride_u32);
        let gvc = dev.empty_u32(n_blocks * block_size * n_kv_heads * row_stride_u32);
        let gout = dev.empty_f32(seq_len * n_heads * head_dim);

        rope::kv_write_only(
            &dev,
            &gk,
            &gv,
            &gbt,
            &gkc,
            &gvc,
            0,
            seq_len,
            n_kv_heads,
            head_dim,
            block_size,
            row_stride_u32,
            false,
        );

        // 1. SWA (window=3) + attention sinks + scale=1.0
        let sinks = vec![0.1f32, -0.3, 0.5, 0.0];
        let gsinks = dev.create_f32(&sinks);
        attention::flash_attention_ex(
            &dev,
            &gq,
            &gbt,
            &gkc,
            &gvc,
            &gout,
            0,
            seq_len,
            n_heads,
            n_kv_heads,
            head_dim,
            block_size,
            row_stride_u32,
            false,
            attention::AttnConfig {
                scale: 1.0,
                window_size: 3,
                sinks: Some(&gsinks),
            },
        );
        let gpu_swa = dev.read_f32(&gout).unwrap();
        let gqa = n_heads / n_kv_heads;
        for b in 0..seq_len {
            let t0 = (b + 1).saturating_sub(3);
            for h in 0..n_heads {
                let kvh = h / gqa;
                let qh = &q_data[(b * n_heads + h) * head_dim..(b * n_heads + h + 1) * head_dim];
                let mut sc = Vec::new();
                for t in t0..=b {
                    let kh = &k_data
                        [(t * n_kv_heads + kvh) * head_dim..(t * n_kv_heads + kvh + 1) * head_dim];
                    sc.push(qh.iter().zip(kh.iter()).map(|(a, c)| a * c).sum::<f32>());
                }
                let mx = sc.iter().copied().fold(sinks[h], f32::max);
                let exps: Vec<f32> = sc.iter().map(|s| (s - mx).exp()).collect();
                let denom = (sinks[h] - mx).exp() + exps.iter().sum::<f32>();
                for d in 0..head_dim {
                    let mut acc = 0.0;
                    for (idx_t, t) in (t0..=b).enumerate() {
                        acc +=
                            (exps[idx_t] / denom) * v_data[(t * n_kv_heads + kvh) * head_dim + d];
                    }
                    let got = gpu_swa[(b * n_heads + h) * head_dim + d];
                    assert!(
                        (got - acc).abs() < 2e-3,
                        "swa+sink err={}",
                        (got - acc).abs()
                    );
                }
            }
        }

        // 2. Sparse FlashAttention (selecting tokens [0, 2, 4] for last token)
        let last_q = dev.create_f32(&q_data[(seq_len - 1) * n_heads * head_dim..]);
        let gsel = dev.create_u32(&[0, 2, 4, 5]);
        let gcnt = dev.create_u32(&[4]);
        let gsout = dev.empty_f32(n_heads * head_dim);
        attention::sparse_flash_attention(
            &dev,
            &last_q,
            &gbt,
            &gkc,
            &gvc,
            &gsel,
            &gcnt,
            &gsout,
            1,
            n_heads,
            n_kv_heads,
            1,
            head_dim,
            block_size,
            row_stride_u32,
            4,
            false,
            attention::AttnConfig::standard(head_dim),
        );
        let gpu_sp = dev.read_f32(&gsout).unwrap();
        let scale = 1.0 / (head_dim as f32).sqrt();
        for h in 0..n_heads {
            let kvh = h / gqa;
            let qh = &q_data[((seq_len - 1) * n_heads + h) * head_dim..];
            let sel = [0usize, 2, 4, 5];
            let sc: Vec<f32> = sel
                .iter()
                .map(|&t| {
                    let kh = &k_data[(t * n_kv_heads + kvh) * head_dim..];
                    qh.iter()
                        .zip(kh.iter())
                        .take(head_dim)
                        .map(|(a, c)| a * c)
                        .sum::<f32>()
                        * scale
                })
                .collect();
            let mx = sc.iter().copied().fold(f32::NEG_INFINITY, f32::max);
            let exps: Vec<f32> = sc.iter().map(|s| (s - mx).exp()).collect();
            let sum: f32 = exps.iter().sum();
            for d in 0..head_dim {
                let expected: f32 = sel
                    .iter()
                    .enumerate()
                    .map(|(i, &t)| (exps[i] / sum) * v_data[(t * n_kv_heads + kvh) * head_dim + d])
                    .sum();
                assert!((gpu_sp[h * head_dim + d] - expected).abs() < 2e-3);
            }
        }

        // 3. RelPos FlashAttention (NoPE + relative-position bias + zero sink)
        let n_rel = 4usize;
        let rel_extent = 5usize; // rel_bias rows = 4 (distances 0..4)
        let rel_q: Vec<f32> = (0..seq_len * n_heads * n_rel)
            .map(|i| ((i as f32) * 0.2).cos() * 0.3)
            .collect();
        let rel_bias: Vec<f32> = (0..(rel_extent - 1) * n_rel)
            .map(|i| ((i as f32) * 0.15).sin() * 0.4)
            .collect();
        let q_sinks: Vec<f32> = (0..seq_len * n_heads).map(|i| (i as f32) * 0.05).collect();
        let grel = dev.create_f32(&rel_q);
        let grel_b = dev.create_f32(&rel_bias);
        let gqsinks = dev.create_f32(&q_sinks);
        attention::relpos_flash_attention(
            &dev,
            &gq,
            &grel,
            &grel_b,
            &gqsinks,
            &gbt,
            &gkc,
            &gvc,
            &gout,
            0,
            seq_len,
            n_heads,
            n_kv_heads,
            head_dim,
            n_rel,
            rel_extent,
            block_size,
            row_stride_u32,
            0,
            scale,
            false,
        );
        let gpu_rel = dev.read_f32(&gout).unwrap();
        for b in 0..seq_len {
            for h in 0..n_heads {
                let kvh = h / gqa;
                let qh = &q_data[(b * n_heads + h) * head_dim..];
                let rh = &rel_q[(b * n_heads + h) * n_rel..];
                let sb = q_sinks[b * n_heads + h];
                let sc: Vec<f32> = (0..=b)
                    .map(|t| {
                        let kh = &k_data[(t * n_kv_heads + kvh) * head_dim..];
                        let qk = qh
                            .iter()
                            .zip(kh.iter())
                            .take(head_dim)
                            .map(|(a, c)| a * c)
                            .sum::<f32>()
                            * scale;
                        let dist = b - t;
                        let rb = if dist < rel_extent - 1 {
                            (0..n_rel).map(|r| rh[r] * rel_bias[dist * n_rel + r]).sum()
                        } else {
                            0.0
                        };
                        qk + rb - sb
                    })
                    .collect();
                let mx = sc.iter().copied().fold(0.0f32, f32::max);
                let exps: Vec<f32> = sc.iter().map(|s| (s - mx).exp()).collect();
                let denom = (0.0 - mx).exp() + exps.iter().sum::<f32>();
                for d in 0..head_dim {
                    let expected: f32 = (0..=b)
                        .map(|t| (exps[t] / denom) * v_data[(t * n_kv_heads + kvh) * head_dim + d])
                        .sum();
                    assert!((gpu_rel[(b * n_heads + h) * head_dim + d] - expected).abs() < 2e-3);
                }
            }
        }
    }

    #[test]
    fn gpu_frontier_deltanet_and_shortconv() {
        let dev = test_device();
        let batch = 4usize;
        let n_k_heads = 2usize;
        let n_v_heads = 4usize;
        let dk = 8usize;
        let dv = 8usize;
        let d_conv = 4usize;
        let ch = dk * n_k_heads * 2 + dv * n_v_heads;

        let x: Vec<f32> = (0..batch * ch)
            .map(|i| ((i as f32) * 0.07).sin() * 0.4)
            .collect();
        let cw: Vec<f32> = (0..ch * d_conv)
            .map(|i| ((i as f32) * 0.13).cos() * 0.3)
            .collect();

        // Full 4-token prefill conv vs step-by-step single-token decode equivalence
        let g_state_prefill = dev.zeros_f32((d_conv - 1) * ch);
        let g_out_prefill = dev.empty_f32(batch * ch);
        let gcw = dev.create_f32(&cw);
        let gx_full = dev.create_f32(&x);
        deltanet::ssm_conv1d(
            &dev,
            &gx_full,
            &g_state_prefill,
            &gcw,
            &g_out_prefill,
            batch,
            ch,
            d_conv,
            1,
            true,
        );
        let out_prefill = dev.read_f32(&g_out_prefill).unwrap();

        let g_state_step = dev.zeros_f32((d_conv - 1) * ch);
        let g_out_step = dev.empty_f32(ch);
        let mut out_step_all = Vec::new();
        for t in 0..batch {
            let gx_t = dev.create_f32(&x[t * ch..(t + 1) * ch]);
            deltanet::ssm_conv1d(
                &dev,
                &gx_t,
                &g_state_step,
                &gcw,
                &g_out_step,
                1,
                ch,
                d_conv,
                1,
                true,
            );
            out_step_all.extend(dev.read_f32(&g_out_step).unwrap());
        }
        assert!(max_abs_diff(&out_prefill, &out_step_all) < 1e-5);

        // DeltaNet recurrence prefill vs decode equivalence + CPU check
        let q: Vec<f32> = (0..batch * n_k_heads * dk)
            .map(|i| ((i as f32) * 0.19).sin() * 0.3)
            .collect();
        let k: Vec<f32> = (0..batch * n_k_heads * dk)
            .map(|i| ((i as f32) * 0.23).cos() * 0.3)
            .collect();
        let v: Vec<f32> = (0..batch * n_v_heads * dv)
            .map(|i| ((i as f32) * 0.11).sin() * 0.5)
            .collect();
        let beta: Vec<f32> = (0..batch * n_v_heads)
            .map(|i| 0.2 + 0.1 * ((i % 4) as f32))
            .collect();
        let g: Vec<f32> = (0..batch * n_v_heads)
            .map(|i| -0.05 * ((i % 4 + 1) as f32))
            .collect();

        let gs_full = dev.zeros_f32(n_v_heads * dk * dv);
        let go_full = dev.empty_f32(batch * n_v_heads * dv);
        let gq = dev.create_f32(&q);
        let gk = dev.create_f32(&k);
        let gv = dev.create_f32(&v);
        let gbeta = dev.create_f32(&beta);
        let gg = dev.create_f32(&g);
        let q_scale = 1.0 / (dk as f32).sqrt();
        deltanet::gated_delta_rule_step(
            &dev, &gq, &gk, &gv, &gbeta, &gg, &gs_full, &go_full, batch, n_k_heads, n_v_heads, dk,
            dv, q_scale,
        );
        let gpu_dn_full = dev.read_f32(&go_full).unwrap();

        let gs_step = dev.zeros_f32(n_v_heads * dk * dv);
        let go_step = dev.empty_f32(n_v_heads * dv);
        let mut gpu_dn_step = Vec::new();
        for t in 0..batch {
            let gqt = dev.create_f32(&q[t * n_k_heads * dk..(t + 1) * n_k_heads * dk]);
            let gkt = dev.create_f32(&k[t * n_k_heads * dk..(t + 1) * n_k_heads * dk]);
            let gvt = dev.create_f32(&v[t * n_v_heads * dv..(t + 1) * n_v_heads * dv]);
            let gbt = dev.create_f32(&beta[t * n_v_heads..(t + 1) * n_v_heads]);
            let ggt = dev.create_f32(&g[t * n_v_heads..(t + 1) * n_v_heads]);
            deltanet::gated_delta_rule_step(
                &dev, &gqt, &gkt, &gvt, &gbt, &ggt, &gs_step, &go_step, 1, n_k_heads, n_v_heads,
                dk, dv, q_scale,
            );
            gpu_dn_step.extend(dev.read_f32(&go_step).unwrap());
        }
        assert!(max_abs_diff(&gpu_dn_full, &gpu_dn_step) < 1e-5);

        // ShortConv with dynamic taps: prefill vs step-by-step decode
        let sc_heads = 2usize;
        let sc_hd = 8usize;
        let sc_ch = sc_heads * sc_hd;
        let sc_k = 3usize;
        let sc_x: Vec<f32> = (0..batch * sc_ch)
            .map(|i| ((i as f32) * 0.1).cos())
            .collect();
        let sc_w: Vec<f32> = (0..sc_ch * sc_k)
            .map(|i| ((i as f32) * 0.21).sin() * 0.3)
            .collect();
        let sc_dyn: Vec<f32> = (0..batch * sc_heads * sc_k)
            .map(|i| ((i as f32) * 0.17).sin() * 0.2)
            .collect();
        let g_sc_x = dev.create_f32(&sc_x);
        let g_sc_w = dev.create_f32(&sc_w);
        let g_sc_d = dev.create_f32(&sc_dyn);
        let g_sc_st1 = dev.zeros_f32((sc_k - 1) * sc_ch);
        let g_sc_o1 = dev.empty_f32(batch * sc_ch);
        let scale = 1.0 / ((2 * sc_k + 1) as f32).sqrt();
        shortconv::causal_shortconv(
            &dev,
            &g_sc_x,
            &g_sc_st1,
            &g_sc_w,
            Some(&g_sc_d),
            &g_sc_o1,
            batch,
            sc_heads,
            sc_hd,
            sc_k,
            true,
            scale,
        );
        let sc_prefill = dev.read_f32(&g_sc_o1).unwrap();

        let g_sc_st2 = dev.zeros_f32((sc_k - 1) * sc_ch);
        let g_sc_o2 = dev.empty_f32(sc_ch);
        let mut sc_step_all = Vec::new();
        for t in 0..batch {
            let gxt = dev.create_f32(&sc_x[t * sc_ch..(t + 1) * sc_ch]);
            let gdt = dev.create_f32(&sc_dyn[t * sc_heads * sc_k..(t + 1) * sc_heads * sc_k]);
            shortconv::causal_shortconv(
                &dev,
                &gxt,
                &g_sc_st2,
                &g_sc_w,
                Some(&gdt),
                &g_sc_o2,
                1,
                sc_heads,
                sc_hd,
                sc_k,
                true,
                scale,
            );
            sc_step_all.extend(dev.read_f32(&g_sc_o2).unwrap());
        }
        assert!(max_abs_diff(&sc_prefill, &sc_step_all) < 1e-5);
    }

    #[test]
    fn gpu_frontier_hyperconn_and_indexers() {
        let dev = test_device();
        let batch = 2usize;
        let hc = 4usize;
        let hidden = 32usize;

        // mHC Sinkhorn: check doubly stochastic property (row & col sums ~= 1.0)
        let mix_dim = (2 + hc) * hc;
        let raw_mixes: Vec<f32> = (0..batch * mix_dim)
            .map(|i| ((i as f32) * 0.27).sin() * 0.5)
            .collect();
        let hc_scale = vec![0.1f32, 0.2, 0.3];
        let hc_base = vec![0.0f32; mix_dim];
        let graw = dev.create_f32(&raw_mixes);
        let gscale = dev.create_f32(&hc_scale);
        let gbase = dev.create_f32(&hc_base);
        let gpre = dev.empty_f32(batch * hc);
        let gpost = dev.empty_f32(batch * hc);
        let gcomb = dev.empty_f32(batch * hc * hc);
        hyperconn::dsv41_mhc_split_sinkhorn(
            &dev, &graw, &gscale, &gbase, &gpre, &gpost, &gcomb, batch, hc, 1e-6, 10,
        );
        let comb = dev.read_f32(&gcomb).unwrap();
        for t in 0..batch {
            let mat = &comb[t * hc * hc..(t + 1) * hc * hc];
            for r in 0..hc {
                let rsum: f32 = (0..hc).map(|c| mat[r * hc + c]).sum();
                assert!((rsum - 1.0).abs() < 1e-2, "row sum={rsum}");
            }
            for c in 0..hc {
                let csum: f32 = (0..hc).map(|r| mat[r * hc + c]).sum();
                assert!((csum - 1.0).abs() < 1e-2, "col sum={csum}");
            }
        }

        // Inkling 2 depth_mix vs CPU reference
        let n_states = 3usize;
        let n_queries = 2usize;
        let states: Vec<f32> = (0..n_states * batch * hidden)
            .map(|i| ((i as f32) * 0.05).sin())
            .collect();
        let queries: Vec<f32> = (0..n_queries * hidden)
            .map(|i| ((i as f32) * 0.09).cos())
            .collect();
        let gstates = dev.create_f32(&states);
        let gqueries = dev.create_f32(&queries);
        let gmix_out = dev.empty_f32(n_queries * batch * hidden);
        hyperconn::depth_mix(
            &dev, &gstates, &gqueries, &gmix_out, n_states, n_queries, batch, hidden, 1e-6,
        );
        let gpu_mix = dev.read_f32(&gmix_out).unwrap();
        let scale = 1.0 / (hidden as f32).sqrt();
        for q_i in 0..n_queries {
            for t in 0..batch {
                let mut norm_s = Vec::new();
                let mut logits = Vec::new();
                for s in 0..n_states {
                    let row = &states[(s * batch + t) * hidden..(s * batch + t + 1) * hidden];
                    let inv = 1.0
                        / (row.iter().map(|v| v * v).sum::<f32>() / hidden as f32 + 1e-6).sqrt();
                    let nv: Vec<f32> = row.iter().map(|v| v * inv).collect();
                    let dot: f32 = nv
                        .iter()
                        .zip(&queries[q_i * hidden..(q_i + 1) * hidden])
                        .map(|(a, b)| a * b)
                        .sum();
                    logits.push(dot * scale);
                    norm_s.push(nv);
                }
                let mx = logits.iter().copied().fold(f32::NEG_INFINITY, f32::max);
                let exps: Vec<f32> = logits.iter().map(|v| (v - mx).exp()).collect();
                let sum: f32 = exps.iter().sum();
                for d in 0..hidden {
                    let expected: f32 = (0..n_states).map(|s| (exps[s] / sum) * norm_s[s][d]).sum();
                    assert!((gpu_mix[(q_i * batch + t) * hidden + d] - expected).abs() < 1e-4);
                }
            }
        }

        // QSA Pool & Score Indexer
        let idx_dim = 16usize;
        let ratio = 2usize;
        let seq_len = 6usize;
        let ik_raw: Vec<f32> = (0..seq_len * idx_dim)
            .map(|i| ((i as f32) * 0.11).sin())
            .collect();
        let iq: Vec<f32> = (0..seq_len * 2 * idx_dim)
            .map(|i| ((i as f32) * 0.07).cos())
            .collect();
        let n_pools = seq_len / ratio;
        let gik_raw = dev.create_f32(&ik_raw);
        let gik_pool = dev.empty_f32(n_pools * idx_dim);
        indexer::qsa_pool_keys(&dev, &gik_raw, &gik_pool, 0, n_pools, ratio, idx_dim);
        let gscores = dev.empty_f32(seq_len * n_pools);
        let giq = dev.create_f32(&iq);
        indexer::qsa_score_blocks(
            &dev, &giq, &gik_pool, &gscores, seq_len, 0, 2, idx_dim, n_pools, ratio,
        );
        let scores = dev.read_f32(&gscores).unwrap();
        // Token 0 cannot attend to pooled block 0 (ends at pos 1 > pos 0)
        assert!(scores[0] < -1e20);
        // Token 5 can attend to all 3 pooled blocks
        for p in 0..n_pools {
            assert!(scores[5 * n_pools + p] >= 0.0);
        }
    }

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
        norm::fused_post_add_pre_rms_norm(
            &dev, &gx, &gw, &gres4, &gpre_w, &gnorm4, rows, cols, eps,
        );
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
                raw_g.extend_from_slice(
                    &quantize_q4_0_row(&wg[r * k_cols..(r + 1) * k_cols]).unwrap(),
                );
                raw_u.extend_from_slice(
                    &quantize_q4_0_row(&wu[r * k_cols..(r + 1) * k_cols]).unwrap(),
                );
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
                raw_p.extend_from_slice(
                    &quantize_q4_0_row(&wp[r * k_cols..(r + 1) * k_cols]).unwrap(),
                );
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
                                        k_ref[(t * attn_nkv + kh) * d_head + d] =
                                            (ki as f32) * ks_f;
                                        v_ref[(t * attn_nkv + kh) * d_head + d] =
                                            (vi as f32) * vs_f;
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
                        let kr =
                            &k_ref[(t * attn_nkv + kh) * d_head..(t * attn_nkv + kh + 1) * d_head];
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
            for &d_head in &[256usize, 512usize] {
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

            let quant_mat = |w: &[f32]| -> (uma_core::RepackedQ8_0, Vec<u8>) {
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
                raw.extend_from_slice(
                    &quantize_q8_0_row(&w[r * k_cols..(r + 1) * k_cols]).unwrap(),
                );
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
                raw.extend_from_slice(
                    &quantize_q8_0_row(&w[r * k_cols..(r + 1) * k_cols]).unwrap(),
                );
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
                gemv::quantize_f32_to_q8_1(
                    &dev,
                    &dev.create_f32(&x_in),
                    &x_qs,
                    &x_scales,
                    1,
                    k_cols,
                );
                let gout = dev.empty_f32(m_rows);
                gemv::gemv_q8_0_q8_1_b1(
                    &dev,
                    &dev.create_u32(&rep.qs),
                    &dev.create_u32(&rep.scales),
                    &x_qs,
                    &x_scales,
                    &gout,
                    m_rows,
                    k_cols,
                    k_cols / 4,
                    rep.scales_per_row_u32,
                );
                let gpu = dev.read_f32(&gout).unwrap();
                let bpr = (k_cols / 32) * 34;
                let mut deq = vec![0.0f32; k_cols];
                let mut max_err = 0.0f32;
                for r in 0..m_rows {
                    dequantize_row(DType::Q8_0, &raw[r * bpr..(r + 1) * bpr], &mut deq).unwrap();
                    let cpu_dot: f32 = deq.iter().zip(x_in.iter()).map(|(a, b)| a * b).sum();
                    max_err = max_err.max((gpu[r] - cpu_dot).abs());
                }
                assert!(
                    max_err < 3e-1,
                    "gemv_q8_0_q8_1_b1 k={k_cols} max_err={max_err}"
                );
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
                let quant_m = |w: &[f32]| -> (uma_core::RepackedQ8_0, Vec<u8>) {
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
                gemv::quantize_f32_to_q8_1(
                    &dev,
                    &dev.create_f32(&x_in),
                    &x_qs,
                    &x_scales,
                    1,
                    k_cols,
                );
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
                    dequantize_row(DType::Q8_0, &raw_g[r * bpr..(r + 1) * bpr], &mut deq_g)
                        .unwrap();
                    dequantize_row(DType::Q8_0, &raw_u[r * bpr..(r + 1) * bpr], &mut deq_u)
                        .unwrap();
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
                raw.extend_from_slice(
                    &quantize_q8_0_row(&w[r * k_cols..(r + 1) * k_cols]).unwrap(),
                );
            }
            let rep = uma_core::repack_q8_0_bytes(&raw, n_rows, k_cols, true).unwrap();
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
                raw.extend_from_slice(
                    &quantize_q8_0_row(&w[r * k_cols..(r + 1) * k_cols]).unwrap(),
                );
            }
            let rep = uma_core::repack_q8_0_bytes(&raw, n_rows, k_cols, true).unwrap();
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
                raw.extend_from_slice(
                    &quantize_q8_0_row(&w[r * k_cols..(r + 1) * k_cols]).unwrap(),
                );
            }
            let rep = uma_core::repack_q8_0_bytes(&raw, n_rows, k_cols, true).unwrap();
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

    #[test]
    fn gpu_fwht_block32_parity() {
        let dev = test_device();
        let n = 512usize;
        let x: Vec<f32> = (0..n)
            .map(|i| ((i as f32) * 0.037).sin() * 2.1 + ((i as f32) * 0.11).cos() * 0.4)
            .collect();
        let mut cpu_ref = x.clone();
        uma_core::fwht_blocks32(&mut cpu_ref).unwrap();

        let gx = dev.create_f32(&x);
        let go_shared = dev.empty_f32(n);
        uma_quant_kernels::fwht_block32_shared(&dev, &gx, &go_shared, n);
        let gpu_shared = dev.read_f32(&go_shared).unwrap();
        assert!(
            max_abs_diff(&gpu_shared, &cpu_ref) < 1e-4,
            "fwht shared diff={}",
            max_abs_diff(&gpu_shared, &cpu_ref)
        );

        let go_shuf = dev.empty_f32(n);
        uma_quant_kernels::fwht_block32_shuffle(&dev, &gx, &go_shuf, n);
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
        uma_core::fwht_blocks32(&mut x_rot).unwrap();

        let gx = dev.create_f32(&x);
        let gx_rot = dev.create_f32(&x_rot);
        let gout = dev.empty_f32(rows);

        // 1. UQ4_BF (both scalar & vec4 128-bit load variants)
        {
            let q = uma_core::quantize_uq4_bf(&w, rows, cols).unwrap();
            let mut rec = vec![0.0f32; rows * cols];
            for r in 0..rows {
                uma_core::dequantize_uq4_bf_row(&q, r, &mut rec[r * cols..(r + 1) * cols]).unwrap();
            }
            let cpu = uma_core::cpu_matvec_f32(&rec, &x, rows, cols, 1);
            let g_qs = dev.create_u32(&q.qs);
            let g_sm = dev.create_u32(&q.scales_mins);

            uma_quant_kernels::gemv_uq4_bf_rowquad(&dev, &g_qs, &g_sm, &gx, &gout, rows, cols);
            let gpu_s = dev.read_f32(&gout).unwrap();
            assert!(
                max_abs_diff(&gpu_s, &cpu) < 1e-3,
                "uq4_bf scalar diff={}",
                max_abs_diff(&gpu_s, &cpu)
            );

            uma_quant_kernels::gemv_uq4_bf_vec4(&dev, &g_qs, &g_sm, &gx, &gout, rows, cols);
            let gpu_v = dev.read_f32(&gout).unwrap();
            assert!(
                max_abs_diff(&gpu_v, &cpu) < 1e-3,
                "uq4_bf vec4 diff={}",
                max_abs_diff(&gpu_v, &cpu)
            );
        }

        // 2. UMx4H (both SMEM LUT & Register-file plane_shuffle LUT)
        {
            let q = uma_core::quantize_umx4_h(&w, rows, cols).unwrap();
            let mut rec = vec![0.0f32; rows * cols];
            for r in 0..rows {
                uma_core::dequantize_umx4_h_row(&q, r, &mut rec[r * cols..(r + 1) * cols]).unwrap();
            }
            let cpu = uma_core::cpu_matvec_f32(&rec, &x, rows, cols, 1);
            let g_qs = dev.create_u32(&q.qs);
            let g_sc = dev.create_u32(&q.scales);

            uma_quant_kernels::gemv_umx4_h_rowquad(
                &dev, &g_qs, &g_sc, &gx_rot, &gout, rows, cols, false,
            );
            let gpu_sm = dev.read_f32(&gout).unwrap();
            assert!(
                max_abs_diff(&gpu_sm, &cpu) < 1e-3,
                "umx4_h smem diff={}",
                max_abs_diff(&gpu_sm, &cpu)
            );

            uma_quant_kernels::gemv_umx4_h_rowquad(
                &dev, &g_qs, &g_sc, &gx_rot, &gout, rows, cols, true,
            );
            let gpu_rg = dev.read_f32(&gout).unwrap();
            assert!(
                max_abs_diff(&gpu_rg, &cpu) < 1e-3,
                "umx4_h arith diff={}",
                max_abs_diff(&gpu_rg, &cpu)
            );
        }

        // 3A. U3_BP
        {
            let q = uma_core::quantize_u3_bp(&w, rows, cols).unwrap();
            let mut rec = vec![0.0f32; rows * cols];
            for r in 0..rows {
                uma_core::dequantize_u3_bp_row(&q, r, &mut rec[r * cols..(r + 1) * cols]).unwrap();
            }
            let cpu = uma_core::cpu_matvec_f32(&rec, &x, rows, cols, 1);
            let g_bp = dev.create_u32(&q.bitplanes);
            let g_sc = dev.create_u32(&q.scales);
            uma_quant_kernels::gemv_u3_bp_rowquad(&dev, &g_bp, &g_sc, &gx_rot, &gout, rows, cols);
            let gpu = dev.read_f32(&gout).unwrap();
            assert!(
                max_abs_diff(&gpu, &cpu) < 1e-3,
                "u3_bp diff={}",
                max_abs_diff(&gpu, &cpu)
            );
        }

        // 3B. U3_TMAC
        {
            let q = uma_core::quantize_u3_tmac(&w, rows, cols).unwrap();
            let mut rec = vec![0.0f32; rows * cols];
            for r in 0..rows {
                uma_core::dequantize_u3_tmac_row(&q, r, &mut rec[r * cols..(r + 1) * cols])
                    .unwrap();
            }
            let cpu = uma_core::cpu_matvec_f32(&rec, &x, rows, cols, 1);
            let g_bp = dev.create_u32(&q.bitplanes);
            let g_sc = dev.create_u32(&q.scales);
            uma_quant_kernels::gemv_u3_tmac_rowquad(&dev, &g_bp, &g_sc, &gx_rot, &gout, rows, cols);
            let gpu = dev.read_f32(&gout).unwrap();
            assert!(
                max_abs_diff(&gpu, &cpu) < 1e-3,
                "u3_tmac diff={}",
                max_abs_diff(&gpu, &cpu)
            );
        }

        // 4. U4D_LAT
        {
            let q = uma_core::quantize_u4d_lat(&w, rows, cols).unwrap();
            let mut rec = vec![0.0f32; rows * cols];
            for r in 0..rows {
                uma_core::dequantize_u4d_lat_row(&q, r, &mut rec[r * cols..(r + 1) * cols])
                    .unwrap();
            }
            let cpu = uma_core::cpu_matvec_f32(&rec, &x, rows, cols, 1);
            let g_c = dev.create_u32(&q.codes);
            let g_s = dev.create_u32(&q.scales);
            let g_cb = dev.create_f32(&uma_core::codebook_4d_flat());
            uma_quant_kernels::gemv_u4d_lat_rowquad(
                &dev, &g_c, &g_s, &g_cb, &gx_rot, &gout, rows, cols,
            );
            let gpu = dev.read_f32(&gout).unwrap();
            assert!(
                max_abs_diff(&gpu, &cpu) < 1e-3,
                "u4d_lat diff={}",
                max_abs_diff(&gpu, &cpu)
            );
        }

        // 5. U_PROG24 (Draft B=1 & Verify B=4)
        {
            let q = uma_core::quantize_uprog24(&w, rows, cols).unwrap();
            let mut rec_d = vec![0.0f32; rows * cols];
            let mut rec_f = vec![0.0f32; rows * cols];
            for r in 0..rows {
                uma_core::dequantize_uprog24_row(&q, r, &mut rec_d[r * cols..(r + 1) * cols], true)
                    .unwrap();
                uma_core::dequantize_uprog24_row(
                    &q,
                    r,
                    &mut rec_f[r * cols..(r + 1) * cols],
                    false,
                )
                .unwrap();
            }
            let cpu_d = uma_core::cpu_matvec_f32(&rec_d, &x, rows, cols, 1);
            let g_hi = dev.create_u32(&q.plane_hi);
            let g_lo = dev.create_u32(&q.plane_lo);
            let g_sc = dev.create_u32(&q.scales);

            uma_quant_kernels::gemv_uprog24_draft(&dev, &g_hi, &g_sc, &gx_rot, &gout, rows, cols);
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
            uma_core::fwht_blocks32(&mut xb_rot).unwrap();
            let cpu_f = uma_core::cpu_matvec_f32(&rec_f, &xb, rows, cols, batch);
            let g_xb = dev.create_f32(&xb_rot);
            let g_outb = dev.empty_f32(batch * rows);
            uma_quant_kernels::gemv_uprog24_verify(
                &dev, &g_hi, &g_lo, &g_sc, &g_xb, &g_outb, rows, cols, batch,
            );
            let gpu_f = dev.read_f32(&g_outb).unwrap();
            assert!(
                max_abs_diff(&gpu_f, &cpu_f) < 1e-3,
                "uprog24 verify b4 diff={}",
                max_abs_diff(&gpu_f, &cpu_f)
            );
        }

        // 6. U_TQ16 (LUT & mulshift) & U_DTQ34
        {
            let lut = uma_core::ternary_lut_256();
            let g_lut = dev.create_u32(&lut);

            let q1 = uma_core::quantize_utq16(&w, rows, cols).unwrap();
            let mut rec1 = vec![0.0f32; rows * cols];
            for r in 0..rows {
                uma_core::dequantize_utq16_row(&q1, r, &mut rec1[r * cols..(r + 1) * cols])
                    .unwrap();
            }
            let cpu1 = uma_core::cpu_matvec_f32(&rec1, &x, rows, cols, 1);
            let g_t = dev.create_u32(&q1.trits);
            let g_s = dev.create_u32(&q1.scales);

            uma_quant_kernels::gemv_utq16_rowquad(
                &dev,
                &g_t,
                &g_s,
                &g_lut,
                &gx,
                &gout,
                rows,
                cols,
                q1.blocks_per_row,
                false,
            );
            let gpu1_lut = dev.read_f32(&gout).unwrap();
            assert!(
                max_abs_diff(&gpu1_lut, &cpu1) < 1e-3,
                "utq16 lut diff={}",
                max_abs_diff(&gpu1_lut, &cpu1)
            );

            uma_quant_kernels::gemv_utq16_rowquad(
                &dev,
                &g_t,
                &g_s,
                &g_lut,
                &gx,
                &gout,
                rows,
                cols,
                q1.blocks_per_row,
                true,
            );
            let gpu1_ms = dev.read_f32(&gout).unwrap();
            assert!(
                max_abs_diff(&gpu1_ms, &cpu1) < 1e-3,
                "utq16 mulshift diff={}",
                max_abs_diff(&gpu1_ms, &cpu1)
            );

            let q2 = uma_core::quantize_udtq34(&w, rows, cols).unwrap();
            let mut rec2 = vec![0.0f32; rows * cols];
            for r in 0..rows {
                uma_core::dequantize_udtq34_row(&q2, r, &mut rec2[r * cols..(r + 1) * cols])
                    .unwrap();
            }
            let cpu2 = uma_core::cpu_matvec_f32(&rec2, &x, rows, cols, 1);
            let g_t1 = dev.create_u32(&q2.trits1);
            let g_t2 = dev.create_u32(&q2.trits2);
            let g_s1 = dev.create_u32(&q2.scales1);
            let g_s2 = dev.create_u32(&q2.scales2);
            uma_quant_kernels::gemv_udtq34_rowquad(
                &dev,
                &g_t1,
                &g_t2,
                &g_s1,
                &g_s2,
                &g_lut,
                &gx,
                &gout,
                rows,
                cols,
                q2.blocks_per_row,
            );
            let gpu2 = dev.read_f32(&gout).unwrap();
            assert!(
                max_abs_diff(&gpu2, &cpu2) < 1e-3,
                "udtq34 diff={}",
                max_abs_diff(&gpu2, &cpu2)
            );
        }

        // 7. U_SPQ3
        {
            let q = uma_core::quantize_uspq3(&w, rows, cols).unwrap();
            let mut rec = vec![0.0f32; rows * cols];
            for r in 0..rows {
                uma_core::dequantize_uspq3_row(&q, r, &mut rec[r * cols..(r + 1) * cols]).unwrap();
            }
            let cpu = uma_core::cpu_matvec_f32(&rec, &x, rows, cols, 1);
            let g_bp = dev.create_u32(&q.dense.bitplanes);
            let g_sc = dev.create_u32(&q.dense.scales);
            let g_outl = dev.create_u32(&q.outliers);
            uma_quant_kernels::gemv_uspq3_rowquad(
                &dev, &g_bp, &g_sc, &g_outl, &gx, &gout, rows, cols,
            );
            let gpu = dev.read_f32(&gout).unwrap();
            assert!(
                max_abs_diff(&gpu, &cpu) < 1e-3,
                "uspq3 diff={}",
                max_abs_diff(&gpu, &cpu)
            );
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
            uma_core::fwht_blocks32(&mut q_rot).unwrap();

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
                    let kq = uma_core::quantize_kv_q4_h_row(&kf).unwrap();
                    let vq = uma_core::quantize_kv_q4_h_row(&vf).unwrap();
                    k_raw.extend_from_slice(&kq);
                    v_raw.extend_from_slice(&vq);
                    if pos < kv_len {
                        let base = (pos * n_kv_heads + kh) * hd;
                        uma_core::dequantize_kv_q4_h_row(&kq, &mut k_rec[base..base + hd]).unwrap();
                        uma_core::dequantize_kv_q4_h_row(&vq, &mut v_rec[base..base + hd]).unwrap();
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

            uma_quant_kernels::flash_attention_kv_q4h(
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
            uma_quant_kernels::fwht_block32_shared(&dev, &g_or, &g_o, n_heads * hd);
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
            uma_quant_kernels::flash_attention_kv_q4h_split(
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
            uma_quant_kernels::fwht_block32_shared(&dev, &g_or_sp, &g_o_sp, n_heads * hd);
            let gpu_fa_sp = dev.read_f32(&g_o_sp).unwrap();
            assert!(
                max_abs_diff(&gpu_fa_sp, &cpu_fa) < 1e-3,
                "kv_q4h split fa diff={}",
                max_abs_diff(&gpu_fa_sp, &cpu_fa)
            );
        }
    }
}
