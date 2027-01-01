use super::super::common::*;
use crate::kernels::*;
use dubu_core::core::{
    DType, dequantize_row, f32_to_f16_bits, quantize_q4_k_row, repack_q4_k, repack_q6_k,
};

#[test]
fn uprog24_dp4a_prefill_verify_draft_parity() {
    for hh in 0u32..256 {
        for ll in 0u32..256 {
            let ref_lp = (((ll & 0x33) * 0x0000_1001) & 0x0003_0003)
                | (((ll & 0xCC) * 0x0004_0040) & 0x0300_0300);
            let ref_hp = (((hh & 0x33) * 0x0000_4004) & 0x000C_000C)
                | (((hh & 0xCC) * 0x0010_0100) & 0x0C00_0C00);
            let tl = (ll & 0x0F) | ((ll & 0xF0) << 12);
            let new_lp = (tl & 0x0003_0003) | ((tl & 0x000C_000C) << 6);
            let th = (hh & 0x0F) | ((hh & 0xF0) << 12);
            let new_hp = ((th & 0x0003_0003) << 2) | ((th & 0x000C_000C) << 8);
            assert_eq!(new_lp | new_hp, ref_hp | ref_lp, "hh={hh} ll={ll}");
            assert_eq!(new_hp, ref_hp, "draft hh={hh}");
        }
    }
    let dev = test_device();
    if !dev.supports_native_dp4a || dev.plane_size_min < 16 {
        return;
    }
    let rows = 132usize;
    let cols = 128usize;
    let w: Vec<f32> = (0..rows * cols)
        .map(|i| (((i * 29 + 17) % 103) as f32 - 51.0) * 0.015)
        .collect();
    let q = dubu_core::core::quantize_uprog24(&w, rows, cols).unwrap();
    let g_hi = dev.create_u32(&q.plane_hi);
    let g_lo = dev.create_u32(&q.plane_lo);
    let g_sc = dev.create_u32(&q.scales);

    // 1. Draft B=1 DP4A parity vs gemv_uprog24_draft
    {
        let x: Vec<f32> = (0..cols)
            .map(|i| (((i * 13 + 5) % 97) as f32 - 48.0) * 0.02)
            .collect();
        let gx = dev.create_f32(&x);
        let gx_rot = dev.empty_f32(cols);
        let gx_q8_qs = dev.empty_u32((cols / 4).next_multiple_of(4));
        let gx_q8_sc = dev.empty_f32(cols / 32);
        let g_ref = dev.empty_f32(rows);
        let g_dp4a = dev.empty_f32(rows);
        quant::fwht_rows_block32(&dev, &gx, &gx_rot, cols);
        quant::gemv_uprog24_draft(&dev, &g_hi, &g_sc, &gx_rot, &g_ref, rows, cols);
        quant::fwht_rows_block32_q8_1(&dev, &gx, &gx_q8_qs, &gx_q8_sc, cols);
        quant::gemv_uprog24_draft_q8_1_dp4a(
            &dev, &g_hi, &g_sc, &gx_q8_qs, &gx_q8_sc, &g_dp4a, rows, cols,
        );
        let ref_v = dev.read_f32(&g_ref).unwrap();
        let got_v = dev.read_f32(&g_dp4a).unwrap();
        let diff = max_abs_diff(&got_v, &ref_v);
        let rmse = (got_v
            .iter()
            .zip(ref_v.iter())
            .map(|(a, b)| (a - b) * (a - b))
            .sum::<f32>()
            / (ref_v.len() as f32))
            .sqrt();
        assert!(
            diff < 0.08 && rmse < 0.03,
            "uprog24 draft dp4a diff={diff} rmse={rmse}"
        );
    }

    // 2. Verify B=4 DP4A parity vs gemm_uprog24_full
    {
        let batch = 4usize;
        let x: Vec<f32> = (0..batch * cols)
            .map(|i| (((i * 17 + 9) % 89) as f32 - 44.0) * 0.02)
            .collect();
        let gx = dev.create_f32(&x);
        let gx_rot = dev.empty_f32(batch * cols);
        let gx_q8_qs = dev.empty_u32((batch * cols / 4).next_multiple_of(4));
        let gx_q8_sc = dev.empty_f32(batch * cols / 32);
        let g_ref = dev.empty_f32(batch * rows);
        let g_dp4a = dev.empty_f32(batch * rows);
        quant::fwht_rows_block32(&dev, &gx, &gx_rot, batch * cols);
        quant::gemm_uprog24_full(
            &dev, &g_hi, &g_lo, &g_sc, &gx_rot, &g_ref, batch, rows, cols,
        );
        quant::fwht_rows_block32_q8_1(&dev, &gx, &gx_q8_qs, &gx_q8_sc, batch * cols);
        quant::gemv_uprog24_verify_q8_1_dp4a(
            &dev, &g_hi, &g_lo, &g_sc, &gx_q8_qs, &gx_q8_sc, &g_dp4a, rows, cols, batch,
        );
        let ref_v = dev.read_f32(&g_ref).unwrap();
        let got_v = dev.read_f32(&g_dp4a).unwrap();
        let diff = max_abs_diff(&got_v, &ref_v);
        let rmse = (got_v
            .iter()
            .zip(ref_v.iter())
            .map(|(a, b)| (a - b) * (a - b))
            .sum::<f32>()
            / (ref_v.len() as f32))
            .sqrt();
        assert!(
            diff < 0.08 && rmse < 0.03,
            "uprog24 verify B=4 dp4a diff={diff} rmse={rmse}"
        );
    }

    // 3. Prefill B=64 DP4A GEMM parity vs gemm_uprog24_full
    {
        let batch = 64usize;
        let x: Vec<f32> = (0..batch * cols)
            .map(|i| (((i * 23 + 3) % 91) as f32 - 45.0) * 0.02)
            .collect();
        let gx = dev.create_f32(&x);
        let gx_rot = dev.empty_f32(batch * cols);
        let gx_q8_qs = dev.empty_u32((batch * cols / 4).next_multiple_of(4));
        let gx_q8_sc = dev.empty_f32(batch * cols / 32);
        let g_ref = dev.empty_f32(batch * rows);
        let g_dp4a = dev.empty_f32(batch * rows);
        quant::fwht_rows_block32(&dev, &gx, &gx_rot, batch * cols);
        quant::gemm_uprog24_full(
            &dev, &g_hi, &g_lo, &g_sc, &gx_rot, &g_ref, batch, rows, cols,
        );
        quant::fwht_rows_block32_q8_1(&dev, &gx, &gx_q8_qs, &gx_q8_sc, batch * cols);
        quant::gemm_uprog24_full_q8_1_dp4a(
            &dev, &g_hi, &g_lo, &g_sc, &gx_q8_qs, &gx_q8_sc, &g_dp4a, batch, rows, cols,
        );
        let ref_v = dev.read_f32(&g_ref).unwrap();
        let got_v = dev.read_f32(&g_dp4a).unwrap();
        let diff = max_abs_diff(&got_v, &ref_v);
        let rmse = (got_v
            .iter()
            .zip(ref_v.iter())
            .map(|(a, b)| (a - b) * (a - b))
            .sum::<f32>()
            / (ref_v.len() as f32))
            .sqrt();
        assert!(
            diff < 0.08 && rmse < 0.03,
            "uprog24 prefill B=64 dp4a diff={diff} rmse={rmse}"
        );
    }
}

#[test]
fn compute_opt_q4k_q6k_and_batched_attn_parity() {
    let dev = test_device();

    // 1. Q4_K multi-batch GEMV (1, 2, 3, 4, 5, 8), fused Gate+Up+Act (1, 2, 4), dual Q+K (1, 4), GEMM B=64
    {
        let rows = 128usize;
        let b_rows = 64usize;
        let cols = 256usize;
        let mk_q4k = |r_cnt: usize, seed: usize| -> (GpuBuffer, GpuBuffer, Vec<f32>) {
            let mut raw = Vec::new();
            let mut deq = vec![0.0f32; r_cnt * cols];
            for r in 0..r_cnt {
                let row_f: Vec<f32> = (0..cols)
                    .map(|c| ((((r * (13 + seed) + c * (7 + seed)) % 97) as f32) - 48.0) * 0.012)
                    .collect();
                let qr = quantize_q4_k_row(&row_f).unwrap();
                dequantize_row(DType::Q4_K, &qr, &mut deq[r * cols..(r + 1) * cols]).unwrap();
                raw.extend_from_slice(&qr);
            }
            let rep = repack_q4_k(&raw, r_cnt, cols).unwrap();
            (
                dev.create_u32(&rep.qs),
                dev.create_u32(&rep.scales_mins),
                deq,
            )
        };

        let (g_qs, g_sm, g_deq) = mk_q4k(rows, 0);
        let (u_qs, u_sm, u_deq) = mk_q4k(rows, 3);
        let (k_qs, k_sm, k_deq) = mk_q4k(b_rows, 5);

        for batch in [1usize, 2, 3, 4, 5, 8] {
            let x: Vec<f32> = (0..batch * cols)
                .map(|i| ((i as f32) * 0.029).sin() * 0.45)
                .collect();
            let gx = dev.create_f32(&x);
            let gout = dev.empty_f32(batch * rows);
            gemv::gemv_q4k_soa(&dev, &g_qs, &g_sm, &gx, &gout, None, rows, cols, batch, 1);
            let got = dev.read_f32(&gout).unwrap();
            let exp = dubu_core::core::cpu_matvec_f32(&g_deq, &x, rows, cols, batch);
            let diff = max_abs_diff(&got, &exp);
            assert!(diff < 1e-2, "q4k gemv batch={batch} diff={diff}");
        }

        let c_gelu = 0.797_884_6_f32;
        for batch in [1usize, 2, 4] {
            let x: Vec<f32> = (0..batch * cols)
                .map(|i| ((i as f32) * 0.023).cos() * 0.4)
                .collect();
            let gx = dev.create_f32(&x);
            let exp_g = dubu_core::core::cpu_matvec_f32(&g_deq, &x, rows, cols, batch);
            let exp_u = dubu_core::core::cpu_matvec_f32(&u_deq, &x, rows, cols, batch);

            let exp_swi: Vec<f32> = exp_g
                .iter()
                .zip(exp_u.iter())
                .map(|(&g, &u)| (g / (1.0 + (-g).exp())) * u)
                .collect();
            let gout_swi = dev.empty_f32(batch * rows);
            gemv::gemv_q4k_soa_gate_up_swiglu(
                &dev, &g_qs, &g_sm, &u_qs, &u_sm, &gx, &gout_swi, rows, cols, batch,
            );
            let got_swi = dev.read_f32(&gout_swi).unwrap();
            let diff_swi = max_abs_diff(&got_swi, &exp_swi);
            assert!(diff_swi < 1e-2, "q4k swiglu batch={batch} diff={diff_swi}");

            let exp_ge: Vec<f32> = exp_g
                .iter()
                .zip(exp_u.iter())
                .map(|(&g, &u)| {
                    (0.5 * g * (1.0 + (c_gelu * (g + 0.044715 * g * g * g)).tanh())) * u
                })
                .collect();
            let gout_ge = dev.empty_f32(batch * rows);
            gemv::gemv_q4k_soa_gate_up_geglu(
                &dev, &g_qs, &g_sm, &u_qs, &u_sm, &gx, &gout_ge, rows, cols, batch,
            );
            let got_ge = dev.read_f32(&gout_ge).unwrap();
            let diff_ge = max_abs_diff(&got_ge, &exp_ge);
            assert!(diff_ge < 1e-2, "q4k geglu batch={batch} diff={diff_ge}");
        }

        for batch in [1usize, 4] {
            let x: Vec<f32> = (0..batch * cols)
                .map(|i| ((i as f32) * 0.037).sin() * 0.5)
                .collect();
            let gx = dev.create_f32(&x);
            let qa_out = dev.empty_f32(batch * rows);
            let kb_out = dev.empty_f32(batch * b_rows);
            gemv::gemv_q4k_soa_dual(
                &dev, &g_qs, &g_sm, rows, &k_qs, &k_sm, b_rows, &gx, &qa_out, &kb_out, cols, batch,
            );
            let got_a = dev.read_f32(&qa_out).unwrap();
            let got_b = dev.read_f32(&kb_out).unwrap();
            let exp_a = dubu_core::core::cpu_matvec_f32(&g_deq, &x, rows, cols, batch);
            let exp_b = dubu_core::core::cpu_matvec_f32(&k_deq, &x, b_rows, cols, batch);
            let da = max_abs_diff(&got_a, &exp_a);
            let db = max_abs_diff(&got_b, &exp_b);
            assert!(da < 1e-2, "q4k dual a batch={batch} diff={da}");
            assert!(db < 1e-2, "q4k dual b batch={batch} diff={db}");
        }

        let gemm_b = 64usize;
        let xgb: Vec<f32> = (0..gemm_b * cols)
            .map(|i| ((i as f32) * 0.019).cos() * 0.45)
            .collect();
        let gxgb = dev.create_f32(&xgb);
        let gout_gemm = dev.empty_f32(gemm_b * rows);
        gemm::gemm_q4k_soa(&dev, &g_qs, &g_sm, &gxgb, &gout_gemm, gemm_b, rows, cols);
        let got_gemm = dev.read_f32(&gout_gemm).unwrap();
        let exp_gemm = dubu_core::core::cpu_matvec_f32(&g_deq, &xgb, rows, cols, gemm_b);
        let d_gemm = max_abs_diff(&got_gemm, &exp_gemm);
        assert!(d_gemm < 5e-2, "q4k gemm b64 diff={d_gemm}");
    }

    // 2. Q6_K GEMV (1, 2, 4, 8) and GEMM (B=64) parity
    {
        let rows = 128usize;
        let cols = 256usize;
        let raw_blocks = rows * (cols / 256);
        let mut raw = vec![0u8; raw_blocks * 210];
        for b in 0..raw_blocks {
            let base = b * 210;
            for i in 0..128 {
                raw[base + i] = ((b * 13 + i * 7) & 0xFF) as u8;
            }
            for i in 0..64 {
                raw[base + 128 + i] = ((b * 11 + i * 5) & 0xFF) as u8;
            }
            for i in 0..16 {
                raw[base + 192 + i] = (((i as i32 * 5 + b as i32) % 21) - 10) as i8 as u8;
            }
            let d = half::f16::from_f32(0.05 + ((b % 7) as f32) * 0.015).to_le_bytes();
            raw[base + 208] = d[0];
            raw[base + 209] = d[1];
        }
        let soa = repack_q6_k(&raw, rows, cols).unwrap();
        let mut w_deq = vec![0.0f32; rows * cols];
        for r in 0..rows {
            dubu_core::core::dequantize_repacked_q6_k_row(
                &soa,
                r,
                &mut w_deq[r * cols..(r + 1) * cols],
            )
            .unwrap();
        }
        let gql = dev.create_u32(&soa.ql);
        let gqh = dev.create_u32(&soa.qh);
        let gsc = dev.create_u32(&soa.scales);

        for batch in [1usize, 2, 4, 8] {
            let x: Vec<f32> = (0..batch * cols)
                .map(|i| ((i as f32) * 0.021).sin() * 0.4)
                .collect();
            let gx = dev.create_f32(&x);
            let gout = dev.empty_f32(batch * rows);
            gemv::gemv_q6k_soa(&dev, &gql, &gqh, &gsc, &gx, &gout, rows, cols, batch);
            let got = dev.read_f32(&gout).unwrap();
            let exp = dubu_core::core::cpu_matvec_f32(&w_deq, &x, rows, cols, batch);
            let diff = max_abs_diff(&got, &exp);
            assert!(diff < 1e-2, "q6k gemv batch={batch} diff={diff}");
        }

        let gemm_b = 64usize;
        let xgb: Vec<f32> = (0..gemm_b * cols)
            .map(|i| ((i as f32) * 0.017).cos() * 0.4)
            .collect();
        let gxgb = dev.create_f32(&xgb);
        let gout_gemm = dev.empty_f32(gemm_b * rows);
        gemm::gemm_q6k_soa(
            &dev, &gql, &gqh, &gsc, &gxgb, &gout_gemm, gemm_b, rows, cols,
        );
        let got_gemm = dev.read_f32(&gout_gemm).unwrap();
        let exp_gemm = dubu_core::core::cpu_matvec_f32(&w_deq, &xgb, rows, cols, gemm_b);
        let diff = max_abs_diff(&got_gemm, &exp_gemm);
        let tol = if dev.supports_cmma_f16_f32
            || dev.supports_cmma8_f16_f32
            || dev.supports_cmma_xmx_f16_f32
        {
            1.5e-1
        } else {
            5e-2
        };
        assert!(diff < tol, "q6k gemm b64 diff={diff}");
    }

    // 3. flash_attention_decode_batched (batch = 4, n_heads = 8, n_kv_heads = 2, head_dim = 128, F16 & Q8_0)
    {
        let batch = 4usize;
        let n_heads = 8usize;
        let n_kv_heads = 2usize;
        let head_dim = 128usize;
        let block_size = 16usize;
        let seq_lens = [37usize, 64usize, 19usize, 81usize];
        let max_blocks = 6usize;
        let total_blocks = batch * max_blocks;

        let q: Vec<f32> = (0..batch * n_heads * head_dim)
            .map(|i| ((i as f32) * 0.017).sin() * 0.4)
            .collect();
        let k_phys: Vec<f32> = (0..total_blocks * block_size * n_kv_heads * head_dim)
            .map(|i| ((i as f32) * 0.013).cos() * 0.4)
            .collect();
        let v_phys: Vec<f32> = (0..total_blocks * block_size * n_kv_heads * head_dim)
            .map(|i| ((i as f32) * 0.021).sin() * 0.35)
            .collect();
        let mut block_tables = vec![0u32; batch * max_blocks];
        for b in 0..batch {
            for lb in 0..max_blocks {
                // Permuted block indices to verify block-table indirection across block boundaries.
                block_tables[b * max_blocks + lb] =
                    ((lb * batch + (b + 1) % batch) as u32).min((total_blocks - 1) as u32);
            }
        }
        let seq_lens_u32: Vec<u32> = seq_lens.iter().map(|&l| l as u32).collect();

        let gq = dev.create_f32(&q);
        let gbt = dev.create_u32(&block_tables);
        let glens = dev.create_u32(&seq_lens_u32);
        let scale = 1.0f32 / (head_dim as f32).sqrt();

        for kv_q8 in [false, true] {
            let row_stride_u32 = if kv_q8 {
                (head_dim / 32) * 9
            } else {
                head_dim / 2
            };
            let mut kc = vec![0u32; total_blocks * block_size * n_kv_heads * row_stride_u32];
            let mut vc = vec![0u32; total_blocks * block_size * n_kv_heads * row_stride_u32];
            for t_row in 0..(total_blocks * block_size) {
                for kvh in 0..n_kv_heads {
                    let base = (t_row * n_kv_heads + kvh) * row_stride_u32;
                    let ks = &k_phys[(t_row * n_kv_heads + kvh) * head_dim
                        ..(t_row * n_kv_heads + kvh + 1) * head_dim];
                    let vs = &v_phys[(t_row * n_kv_heads + kvh) * head_dim
                        ..(t_row * n_kv_heads + kvh + 1) * head_dim];
                    if !kv_q8 {
                        for p in 0..(head_dim / 2) {
                            let lo = f32_to_f16_bits(ks[p * 2]) as u32;
                            let hi = f32_to_f16_bits(ks[p * 2 + 1]) as u32;
                            kc[base + p] = lo | (hi << 16);
                            let vlo = f32_to_f16_bits(vs[p * 2]) as u32;
                            let vhi = f32_to_f16_bits(vs[p * 2 + 1]) as u32;
                            vc[base + p] = vlo | (vhi << 16);
                        }
                    } else {
                        for (dst, src) in [(&mut kc, ks), (&mut vc, vs)] {
                            for sb in 0..(head_dim / 32) {
                                let sl = &src[sb * 32..(sb + 1) * 32];
                                let amax = sl.iter().fold(0.0f32, |m, v| m.max(v.abs()));
                                let d = if amax > 0.0 { amax / 127.0 } else { 0.0 };
                                let inv = if d > 0.0 { 1.0 / d } else { 0.0 };
                                dst[base + sb * 9] = f32_to_f16_bits(d) as u32;
                                for wi in 0..8 {
                                    let mut w = 0u32;
                                    for bi in 0..4 {
                                        let qv =
                                            (sl[wi * 4 + bi] * inv).round().clamp(-127.0, 127.0)
                                                as i8;
                                        w |= ((qv as u8) as u32) << (bi * 8);
                                    }
                                    dst[base + sb * 9 + 1 + wi] = w;
                                }
                            }
                        }
                    }
                }
            }
            let gkc = dev.create_u32(&kc);
            let gvc = dev.create_u32(&vc);
            let gout = dev.empty_f32(batch * n_heads * head_dim);
            attention::flash_attention_decode_batched(
                &dev,
                &gq,
                &gbt,
                &glens,
                &gkc,
                &gvc,
                &gout,
                batch,
                max_blocks,
                n_heads,
                n_kv_heads,
                head_dim,
                block_size,
                row_stride_u32,
                kv_q8,
                attention::AttnConfig {
                    scale,
                    window_size: 0,
                    sinks: None,
                },
            );
            let got = dev.read_f32(&gout).unwrap();
            let gqa = n_heads / n_kv_heads;
            let mut exp = vec![0.0f32; batch * n_heads * head_dim];
            for b in 0..batch {
                let kv_len = seq_lens[b];
                for h in 0..n_heads {
                    let kvh = h / gqa;
                    let qh = &q[(b * n_heads + h) * head_dim..(b * n_heads + h + 1) * head_dim];
                    let mut scores = Vec::with_capacity(kv_len);
                    let mut mx = f32::NEG_INFINITY;
                    for t in 0..kv_len {
                        let pb = block_tables[b * max_blocks + (t / block_size)] as usize;
                        let slot = t % block_size;
                        let row_off = ((pb * block_size + slot) * n_kv_heads + kvh) * head_dim;
                        let ks = &k_phys[row_off..row_off + head_dim];
                        let sc = qh.iter().zip(ks).map(|(a, b)| a * b).sum::<f32>() * scale;
                        mx = mx.max(sc);
                        scores.push(sc);
                    }
                    let mut denom = 0.0f32;
                    for (t, &sc) in scores.iter().enumerate() {
                        let p = (sc - mx).exp();
                        denom += p;
                        let pb = block_tables[b * max_blocks + (t / block_size)] as usize;
                        let slot = t % block_size;
                        let row_off = ((pb * block_size + slot) * n_kv_heads + kvh) * head_dim;
                        let vs = &v_phys[row_off..row_off + head_dim];
                        for d in 0..head_dim {
                            exp[(b * n_heads + h) * head_dim + d] += p * vs[d];
                        }
                    }
                    for d in 0..head_dim {
                        exp[(b * n_heads + h) * head_dim + d] /= denom;
                    }
                }
            }
            let tol = if kv_q8 { 2e-2 } else { 2e-3 };
            let diff = max_abs_diff(&got, &exp);
            assert!(diff < tol, "batched attn kv_q8={kv_q8} diff={diff}");
        }
    }
}
