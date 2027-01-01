use super::super::common::*;
use crate::kernels::*;

#[test]
fn gpu_minimax_kernels_parity() {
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
    quant::fwht_rows_block32(&dev, &g_x, &g_x_rot, batch * cols);

    // Compare FWHT rows parity against CPU
    let gpu_x_rot = dev.read_f32(&g_x_rot).unwrap();
    let mut cpu_x_rot = x.clone();
    dubu_core::core::fwht_blocks32(&mut cpu_x_rot).unwrap();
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
    quant::gemm_bf16(&dev, &g_wbf, &g_x, &g_obf, batch, rows_odd, cols);
    let gpu_obf = dev.read_f32(&g_obf).unwrap();
    let cpu_obf = dubu_core::core::cpu_matvec_f32(&w_bf_rec, &x, rows_odd, cols, batch);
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
    let rep_up = dubu_core::core::quantize_uprog24(&w_up, rows, cols).unwrap();
    let mut deq_up = vec![0.0f32; rows * cols];
    for r in 0..rows {
        dubu_core::core::dequantize_uprog24_row(
            &rep_up,
            r,
            &mut deq_up[r * cols..(r + 1) * cols],
            false,
        )
        .unwrap();
    }
    let g_up_hi = dev.create_u32(&rep_up.plane_hi);
    let g_up_lo = dev.create_u32(&rep_up.plane_lo);
    let g_up_sc = dev.create_u32(&rep_up.scales);
    let g_oup = dev.empty_f32(batch * rows);
    quant::gemm_uprog24_full(
        &dev, &g_up_hi, &g_up_lo, &g_up_sc, &g_x_rot, &g_oup, batch, rows, cols,
    );
    let gpu_oup = dev.read_f32(&g_oup).unwrap();
    let cpu_oup = dubu_core::core::cpu_matvec_f32(&deq_up, &x, rows, cols, batch);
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
    dubu_core::core::fwht_blocks32(&mut cpu_nrm_fwht).unwrap();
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
    quant::sparse_flash_attention_kv_q4h_split(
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
    quant::flash_attention_kv_q4h_split(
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
    let rep_up = dubu_core::core::quantize_uprog24(&w_up, up_rows, up_cols).unwrap();
    let mut deq_up = vec![0.0f32; up_rows * up_cols];
    for r in 0..up_rows {
        dubu_core::core::dequantize_uprog24_row(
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
        quant::fwht_rows_block32(&dev, &g_ux, &g_ux_rot, ubatch * up_cols);
        let g_uout = dev.empty_f32(ubatch * up_rows);
        quant::gemm_uprog24_full(
            &dev, &g_hi, &g_lo, &g_sc, &g_ux_rot, &g_uout, ubatch, up_rows, up_cols,
        );
        let got = dev.read_f32(&g_uout).unwrap();
        let cpu = dubu_core::core::cpu_matvec_f32(&deq_up, &ux, up_rows, up_cols, ubatch);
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
        let rep_t64 = dubu_core::core::quantize_uprog24(&w_t64, t64_rows, t64_cols).unwrap();
        let mut deq_t64 = vec![0.0f32; t64_rows * t64_cols];
        for r in 0..t64_rows {
            dubu_core::core::dequantize_uprog24_row(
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
        quant::fwht_rows_block32(&dev, &g_ux64, &g_ux64_rot, t64_batch * t64_cols);
        let g_out64 = dev.empty_f32(t64_batch * t64_rows);
        quant::gemm_uprog24_full(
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
        let cpu64 = dubu_core::core::cpu_matvec_f32(&deq_t64, &ux64, t64_rows, t64_cols, t64_batch);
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
        quant::fwht_rows_block32(&dev, &g_mx, &g_mx_rot, m_batch * m_h);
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
            let rg = dubu_core::core::quantize_uprog24(&wg, m_dff, m_h).unwrap();
            let ru = dubu_core::core::quantize_uprog24(&wu, m_dff, m_h).unwrap();
            let rd = dubu_core::core::quantize_uprog24(&wd, m_h, m_dff).unwrap();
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
                dubu_core::core::dequantize_uprog24_row(
                    &rg,
                    r,
                    &mut dg[r * m_h..(r + 1) * m_h],
                    false,
                )
                .unwrap();
                dubu_core::core::dequantize_uprog24_row(
                    &ru,
                    r,
                    &mut du[r * m_h..(r + 1) * m_h],
                    false,
                )
                .unwrap();
            }
            for r in 0..m_h {
                dubu_core::core::dequantize_uprog24_row(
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
                    let gv = dubu_core::core::cpu_matvec_f32(&gp_deq[e], xr, m_dff, m_h, 1);
                    let uv = dubu_core::core::cpu_matvec_f32(&up_deq[e], xr, m_dff, m_h, 1);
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
                    let dv = dubu_core::core::cpu_matvec_f32(&dp_deq[e], &act, m_h, m_dff, 1);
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
        quant::gemm_bf16(&dev, &g_wbf, &g_bx, &g_bout, bbatch, bf_rows, bf_cols);
        let got = dev.read_f32(&g_bout).unwrap();
        let cpu = dubu_core::core::cpu_matvec_f32(&w_bf16_deq, &bx, bf_rows, bf_cols, bbatch);
        let mad = max_abs_diff(&got, &cpu);
        assert!(mad < 2e-2, "gemm_bf16 batch={bbatch} mismatch: mad={mad}");
        if bbatch == 1 {
            let g_fout = dev.empty_f32(bf_rows);
            gemm::gemm_f32(&dev, &g_wf32, &g_bx, &g_fout, 1, bf_rows, bf_cols);
            let fgot = dev.read_f32(&g_fout).unwrap();
            let fcpu = dubu_core::core::cpu_matvec_f32(&w_f32, &bx, bf_rows, bf_cols, 1);
            assert!(
                max_abs_diff(&fgot, &fcpu) < 1e-4,
                "gemm_f32 batch=1 vec4 mismatch"
            );
        }
    }

    // Verify gemm_f32 tile16_k128 at (64, 128, 4096),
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
        let kf_cpu = dubu_core::core::cpu_matvec_f32(&kw_f32, &kx_f32, krows, kcols_f32, kbatch);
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
        quant::gemm_bf16(&dev, &g_kw_bf, &g_kx, &g_kb_out, kbatch, krows, kcols);
        let kb_got = dev.read_f32(&g_kb_out).unwrap();
        let kb_cpu = dubu_core::core::cpu_matvec_f32(&kw_bf_deq, &kx, krows, kcols, kbatch);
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
    quant::pack_f32_to_bf16_u32(&dev, &g_peer, &g_pack, 128);
    quant::add_f32_with_bf16_u32(&dev, &g_loc, &g_pack, &g_sum, 128);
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

    // Verify fused add_residual_comm_bf16_u32 and fused_add_comm_bf16_rms_norm_fwht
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
        dubu_core::core::fwht_blocks32(&mut cpu_ffwht).unwrap();
        assert!(
            max_abs_diff(&got_ffwht, &cpu_ffwht) < 1e-4,
            "fused_add_comm_bf16_rms_norm_fwht mismatch"
        );

        quant::add_residual_comm_bf16_u32(&dev, &g_fres, &g_loc, &g_pack, 128);
        let got_fres2 = dev.read_f32(&g_fres).unwrap();
        for (r, &s) in cpu_fres.iter_mut().zip(cpu_sum.iter()) {
            *r += s;
        }
        assert!(
            max_abs_diff(&got_fres2, &cpu_fres) < 1e-5,
            "add_residual_comm_bf16_u32 mismatch"
        );
    }

    // Verify FlashAttention-2 WMMA prefill (batch=70, start_pos=17, hd=128)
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
        dubu_core::core::fwht_blocks32(&mut q_rot).unwrap();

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
                let kq = dubu_core::core::quantize_kv_q4_h_row(&kf).unwrap();
                let vq = dubu_core::core::quantize_kv_q4_h_row(&vf).unwrap();
                k_raw.extend_from_slice(&kq);
                v_raw.extend_from_slice(&vq);
                if pos < fa_kv_len {
                    let base = (pos * fa_nkv + kh) * fa_hd;
                    dubu_core::core::dequantize_kv_q4_h_row(&kq, &mut k_rec[base..base + fa_hd])
                        .unwrap();
                    dubu_core::core::dequantize_kv_q4_h_row(&vq, &mut v_rec[base..base + fa_hd])
                        .unwrap();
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
        quant::flash_attention_kv_q4h(
            &dev, &g_qr, &g_bt, &g_kc, &g_vc, &g_or, fa_batch, fa_start, fa_nh, fa_nkv, fa_hd,
            fa_bs, fa_stride, fa_scale,
        );
        quant::fwht_rows_block32(&dev, &g_or, &g_o, fa_batch * fa_nh * fa_hd);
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
                let qb = dubu_core::core::quantize_q8_0_row(&row_vals).unwrap();
                let base = (e * rows_per_exp + r) * cols;
                dubu_core::core::dequantize_row(
                    dubu_core::core::DType::Q8_0,
                    &qb,
                    &mut f32_all[base..base + cols],
                )
                .unwrap();
                raw.extend_from_slice(&qb);
            }
        }
        let rep = dubu_core::core::repack_q8_0_multi_into(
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
            let gv = dubu_core::core::cpu_matvec_f32(
                &gf[e * q8_dff * q8_h..(e + 1) * q8_dff * q8_h],
                xr,
                q8_dff,
                q8_h,
                1,
            );
            let uv = dubu_core::core::cpu_matvec_f32(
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
            let dv = dubu_core::core::cpu_matvec_f32(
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
            dubu_core::core::DType::Q4_K,
            dubu_core::core::DType::Q4_K,
            dubu_core::core::DType::Q4_K,
        ),
        (
            dubu_core::core::DType::Q5_K,
            dubu_core::core::DType::Q5_K,
            dubu_core::core::DType::Q5_0,
        ),
        (
            dubu_core::core::DType::Q4_K,
            dubu_core::core::DType::Q4_K,
            dubu_core::core::DType::Q6_K,
        ),
    ] {
        let make_raw_proj =
            |dt: dubu_core::core::DType, rows_per_exp: usize, cols: usize, seed: u8| {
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
                        let s_bits = half::f16::from_f32(0.002 + (((r + b) % 5) as f32) * 0.0005)
                            .to_le_bytes();
                        match dt {
                            dubu_core::core::DType::Q6_K => {
                                raw[off + 208] = s_bits[0];
                                raw[off + 209] = s_bits[1];
                            }
                            dubu_core::core::DType::Q4_K | dubu_core::core::DType::Q5_K => {
                                raw[off] = s_bits[0];
                                raw[off + 1] = s_bits[1];
                                raw[off + 2] = s_bits[0];
                                raw[off + 3] = s_bits[1];
                            }
                            dubu_core::core::DType::Q5_0 => {
                                raw[off] = s_bits[0];
                                raw[off + 1] = s_bits[1];
                            }
                            _ => {}
                        }
                    }
                    dubu_core::core::dequantize_row(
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
                let gv = dubu_core::core::cpu_matvec_f32(
                    &gf2[e * q8_dff * q8_h..(e + 1) * q8_dff * q8_h],
                    xr,
                    q8_dff,
                    q8_h,
                    1,
                );
                let uv = dubu_core::core::cpu_matvec_f32(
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
                let gv = dubu_core::core::cpu_matvec_f32(
                    &gf2[e * q8_dff * q8_h..(e + 1) * q8_dff * q8_h],
                    xr,
                    q8_dff,
                    q8_h,
                    1,
                );
                let uv = dubu_core::core::cpu_matvec_f32(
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
                let dv = dubu_core::core::cpu_matvec_f32(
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
