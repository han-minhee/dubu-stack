use super::common::*;
use crate::kernels::*;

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
        &dev, &gq, &gk, &gv, &gbeta, &gg, &gs_full, &go_full, batch, n_k_heads, n_v_heads, dk, dv,
        q_scale,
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
            &dev, &gqt, &gkt, &gvt, &gbt, &ggt, &gs_step, &go_step, 1, n_k_heads, n_v_heads, dk,
            dv, q_scale,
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
fn deepseek_peer_post_matches_separate_bf16_add() {
    let dev = test_device();
    for batch in [1, 3] {
        let (hc, hidden) = (4, 130);
        let n = batch * hidden;
        let input = |len| {
            dev.create_f32(
                &(0..len)
                    .map(|i| (i as f32 * 0.23).sin())
                    .collect::<Vec<_>>(),
            )
        };
        let local = input(n);
        let peer = dev.create_u32(&vec![0xbf803f00; n / 2]);
        let residual = input(n * hc);
        let post = input(batch * hc);
        let comb = input(batch * hc * hc);
        let summed = dev.empty_f32(n);
        let reference = dev.empty_f32(n * hc);
        let fused = dev.empty_f32(n * hc);
        quant::add_f32_with_bf16_u32(&dev, &local, &peer, &summed, n);
        hyperconn::dsv41_mhc_post(
            &dev, &summed, &residual, &post, &comb, &reference, batch, hc, hidden,
        );
        hyperconn::dsv41_mhc_post_with_peer(
            &dev,
            &local,
            Some(&peer),
            &residual,
            &post,
            &comb,
            &fused,
            batch,
            hc,
            hidden,
        );
        let actual = dev.read_f32(&fused).unwrap();
        let expected = dev.read_f32(&reference).unwrap();
        assert!(
            actual
                .iter()
                .zip(&expected)
                .all(|(a, b)| (a - b).abs() < 1e-5)
        );
    }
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
                let inv =
                    1.0 / (row.iter().map(|v| v * v).sum::<f32>() / hidden as f32 + 1e-6).sqrt();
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

    // Verify 100% GPU qsa_select_topk_blocks matches CPU select_top_k_indices + tail expansion
    let n_top_pools = 2usize;
    let max_sel = (n_top_pools * ratio + ratio).min(seq_len);
    let g_sel_pos = dev.empty_u32(seq_len * max_sel);
    let g_sel_cnt = dev.empty_u32(seq_len);
    indexer::qsa_select_topk_blocks(
        &dev,
        &gscores,
        &g_sel_pos,
        &g_sel_cnt,
        seq_len,
        0,
        n_pools,
        n_top_pools,
        ratio,
        max_sel,
    );
    let got_pos = dev.read_u32(&g_sel_pos).unwrap();
    let got_cnt = dev.read_u32(&g_sel_cnt).unwrap();
    let tail_start = n_pools * ratio;
    for t in 0..seq_len {
        let row_scores = &scores[t * n_pools..(t + 1) * n_pools];
        let mut expected = Vec::new();
        for p in indexer::select_top_k_indices(row_scores, n_top_pools) {
            for r in 0..ratio {
                let p_idx = p * ratio + r;
                if p_idx <= t {
                    expected.push(p_idx as u32);
                }
            }
        }
        for p_idx in tail_start..=t {
            if !expected.contains(&(p_idx as u32)) {
                expected.push(p_idx as u32);
            }
        }
        expected.sort_unstable();
        expected.dedup();
        let c = got_cnt[t] as usize;
        let mut actual = got_pos[t * max_sel..t * max_sel + c].to_vec();
        actual.sort_unstable();
        assert_eq!(
            actual, expected,
            "qsa_select_topk_blocks mismatch at token {t}"
        );
    }
}

#[ignore]
#[test]
fn bench_inkling2_small_stages() {
    let dev = test_device();
    let h = 4608usize;
    let d_ff = 1152usize; // TP=2 per-rank expert_intermediate_size (2304 / 2)
    let k_used = 8usize;
    let n_exp = 16usize; // active pool representing 8..16 unique active experts per step
    let beta = 4.0f32;
    let linear_beta = 25.0f32;
    let v_padded = 201_024usize;
    let v_unpadded = 200_058usize;
    let warmup = 3usize;
    let iters = 15usize;

    println!(
        "device={} plane={} profile_bw={:.1} GB/s",
        dev.fingerprint, dev.profile.plane_dim, dev.profile.estimated_bandwidth_gbs
    );

    let mut g_f32_flat = Vec::with_capacity(n_exp * d_ff * h);
    let mut u_f32_flat = Vec::with_capacity(n_exp * d_ff * h);
    let mut d_f32_flat = Vec::with_capacity(n_exp * h * d_ff);

    let mut g_p24_hi = Vec::new();
    let mut g_p24_lo = Vec::new();
    let mut g_p24_sc = Vec::new();
    let mut u_p24_hi = Vec::new();
    let mut u_p24_lo = Vec::new();
    let mut u_p24_sc = Vec::new();
    let mut d_p24_hi = Vec::new();
    let mut d_p24_lo = Vec::new();
    let mut d_p24_sc = Vec::new();

    let rb_h = dubu_core::core::DType::Q8_0.row_bytes(h).unwrap();
    let rb_d = dubu_core::core::DType::Q8_0.row_bytes(d_ff).unwrap();
    let mut g_q8_raw = Vec::with_capacity(n_exp * d_ff * rb_h);
    let mut u_q8_raw = Vec::with_capacity(n_exp * d_ff * rb_h);
    let mut d_q8_raw = Vec::with_capacity(n_exp * h * rb_d);

    let mut seed = 0x494B_3253_0001u64;
    let next_w = |s: &mut u64| -> f32 {
        *s = s
            .wrapping_mul(6364136223846793005)
            .wrapping_add(1442695040888963407);
        let u = ((*s >> 40) as f32) / ((1u32 << 24) as f32);
        (u * 2.0 - 1.0) * 0.08
    };
    let q_rows_into = |src: &[f32], rows: usize, cols: usize, dst: &mut Vec<u8>| {
        let rb = dubu_core::core::DType::Q8_0.row_bytes(cols).unwrap();
        let base = dst.len();
        dst.resize(base + rows * rb, 0);
        for r in 0..rows {
            let row = &src[r * cols..(r + 1) * cols];
            for (sb, blk) in dst[base + r * rb..base + (r + 1) * rb]
                .as_chunks_mut::<34>()
                .0
                .iter_mut()
                .enumerate()
            {
                let sl = &row[sb * 32..(sb + 1) * 32];
                let amax = sl.iter().fold(0.0f32, |m, &v| m.max(v.abs()));
                let d = if amax > 0.0 { amax / 127.0 } else { 0.0 };
                let inv = if d > 0.0 { 1.0 / d } else { 0.0 };
                blk[..2].copy_from_slice(&half::f16::from_f32(d).to_le_bytes());
                for (j, &v) in sl.iter().enumerate() {
                    blk[2 + j] = (v * inv).round().clamp(-127.0, 127.0) as i8 as u8;
                }
            }
        }
    };

    for _ in 0..n_exp {
        let wg: Vec<f32> = (0..d_ff * h).map(|_| next_w(&mut seed)).collect();
        let wu: Vec<f32> = (0..d_ff * h).map(|_| next_w(&mut seed)).collect();
        let wd: Vec<f32> = (0..h * d_ff).map(|_| next_w(&mut seed)).collect();

        g_f32_flat.extend_from_slice(&wg);
        u_f32_flat.extend_from_slice(&wu);
        d_f32_flat.extend_from_slice(&wd);

        let gp24 = dubu_core::core::quantize_uprog24(&wg, d_ff, h).unwrap();
        let up24 = dubu_core::core::quantize_uprog24(&wu, d_ff, h).unwrap();
        let dp24 = dubu_core::core::quantize_uprog24(&wd, h, d_ff).unwrap();
        g_p24_hi.extend_from_slice(&gp24.plane_hi);
        g_p24_lo.extend_from_slice(&gp24.plane_lo);
        g_p24_sc.extend_from_slice(&gp24.scales);
        u_p24_hi.extend_from_slice(&up24.plane_hi);
        u_p24_lo.extend_from_slice(&up24.plane_lo);
        u_p24_sc.extend_from_slice(&up24.scales);
        d_p24_hi.extend_from_slice(&dp24.plane_hi);
        d_p24_lo.extend_from_slice(&dp24.plane_lo);
        d_p24_sc.extend_from_slice(&dp24.scales);

        q_rows_into(&wg, d_ff, h, &mut g_q8_raw);
        q_rows_into(&wu, d_ff, h, &mut u_q8_raw);
        q_rows_into(&wd, h, d_ff, &mut d_q8_raw);
    }

    // Compute F32 reference outputs before freeing F32 weight buffers.
    let batches = [1usize, 8usize];
    let mut inputs = Vec::new();
    let mut refs = Vec::new();
    {
        let gf32 = dev.create_f32(&g_f32_flat);
        let uf32 = dev.create_f32(&u_f32_flat);
        let df32 = dev.create_f32(&d_f32_flat);
        drop(g_f32_flat);
        drop(u_f32_flat);
        drop(d_f32_flat);

        for &batch in &batches {
            let x: Vec<f32> = (0..batch * h).map(|_| next_w(&mut seed) * 4.0).collect();
            let mut tidx = Vec::with_capacity(batch * k_used);
            let mut tw = Vec::with_capacity(batch * k_used);
            for t in 0..batch {
                for j in 0..k_used {
                    tidx.push(((t + j * 2) % n_exp) as u32);
                    tw.push(0.5 + 0.1 * ((j % 4) as f32));
                }
            }
            let gx = dev.create_f32(&x);
            let gtidx = dev.create_u32(&tidx);
            let gtw = dev.create_f32(&tw);
            let gact = dev.empty_f32(batch * k_used * d_ff);
            let gout = dev.empty_f32(batch * h);
            moe::moe_forward_f32_packed_act(
                &dev,
                &gf32,
                &uf32,
                &df32,
                &gx,
                &gtidx,
                &gtw,
                &gact,
                None,
                &gout,
                batch,
                h,
                d_ff,
                k_used,
                beta,
                linear_beta,
                2,
            );
            dev.sync().unwrap();
            refs.push(dev.read_f32(&gout).unwrap());
            inputs.push((x, tidx, tw));
        }
    }

    let rep_g =
        dubu_core::core::repack_q8_0_multi_bytes(&[(&g_q8_raw, n_exp * d_ff)], h, false).unwrap();
    let rep_u =
        dubu_core::core::repack_q8_0_multi_bytes(&[(&u_q8_raw, n_exp * d_ff)], h, false).unwrap();
    let rep_d =
        dubu_core::core::repack_q8_0_multi_bytes(&[(&d_q8_raw, n_exp * h)], d_ff, false).unwrap();
    drop(g_q8_raw);
    drop(u_q8_raw);
    drop(d_q8_raw);

    let gg_q8_qs = dev.create_u32_from_vec_u8(rep_g.qs);
    let gg_q8_sc = dev.create_u32_from_vec_u8(rep_g.scales);
    let gu_q8_qs = dev.create_u32_from_vec_u8(rep_u.qs);
    let gu_q8_sc = dev.create_u32_from_vec_u8(rep_u.scales);
    let gd_q8_qs = dev.create_u32_from_vec_u8(rep_d.qs);
    let gd_q8_sc = dev.create_u32_from_vec_u8(rep_d.scales);

    let gg_p24_hi = dev.create_u32(&g_p24_hi);
    let gg_p24_lo = dev.create_u32(&g_p24_lo);
    let gg_p24_sc = dev.create_u32(&g_p24_sc);
    let gu_p24_hi = dev.create_u32(&u_p24_hi);
    let gu_p24_lo = dev.create_u32(&u_p24_lo);
    let gu_p24_sc = dev.create_u32(&u_p24_sc);
    let gd_p24_hi = dev.create_u32(&d_p24_hi);
    let gd_p24_lo = dev.create_u32(&d_p24_lo);
    let gd_p24_sc = dev.create_u32(&d_p24_sc);

    let metrics = |got: &[f32], exp: &[f32]| -> (f64, f64) {
        let mut dot = 0.0f64;
        let mut n1 = 0.0f64;
        let mut n2 = 0.0f64;
        let mut se = 0.0f64;
        for (&a, &b) in got.iter().zip(exp.iter()) {
            let (a, b) = (a as f64, b as f64);
            dot += a * b;
            n1 += a * a;
            n2 += b * b;
            let d = a - b;
            se += d * d;
        }
        let cos = dot / (n1.sqrt() * n2.sqrt()).max(1e-12);
        let rel_rmse = (se / n2.max(1e-12)).sqrt();
        (cos, rel_rmse)
    };
    fn bench_ms(dev: &Device, warmup: usize, iters: usize, mut f: impl FnMut()) -> (f64, f64, f64) {
        for _ in 0..warmup {
            f();
        }
        dev.sync().unwrap();
        let mut samples = Vec::with_capacity(iters);
        for _ in 0..iters {
            let t0 = std::time::Instant::now();
            f();
            dev.sync().unwrap();
            samples.push(t0.elapsed().as_secs_f64() * 1000.0);
        }
        samples.sort_by(|a, b| a.total_cmp(b));
        let p10 = samples[(iters - 1) / 10];
        let med = samples[iters / 2];
        let p90 = samples[((iters - 1) * 9) / 10];
        (med, p10, p90)
    }

    for (bi, &batch) in batches.iter().enumerate() {
        let (ref x, ref tidx, ref tw) = inputs[bi];
        let ref_out = &refs[bi];
        let unique_exp = tidx
            .iter()
            .copied()
            .collect::<std::collections::HashSet<_>>()
            .len();

        let gx = dev.create_f32(x);
        let gx_rot = dev.empty_f32(batch * h);
        let gtidx = dev.create_u32(tidx);
        let gtw = dev.create_f32(tw);
        let gact = dev.empty_f32(batch * k_used * d_ff);
        let gact_rot = dev.empty_f32(batch * k_used * d_ff);
        let gout = dev.empty_f32(batch * h);
        let gslot = dev.empty_f32(batch * k_used * h);
        let n_slots = batch * k_used;
        let max_tiles = (n_slots / 16 + 512).min(n_slots).max(1);
        let gtile_meta = dev.empty_u32(max_tiles * 34);
        let gtile_cnt = dev.empty_u32(1);
        let tile_scratch = Some((&gtile_meta, &gtile_cnt));
        let _stage1_built_tiles =
            moe::moe_wmma_tile16_eligible(&dev, batch, h, d_ff, k_used, gx_rot.len);

        let configs = [
            (
                "Q8_0SoA -> Q8_0SoA",
                dubu_core::core::DType::Q8_0,
                dubu_core::core::DType::Q8_0,
            ),
            (
                "DQ4 -> DQ4",
                dubu_core::core::DType::DQ4,
                dubu_core::core::DType::DQ4,
            ),
        ];

        for (label, s1_dt, s2_dt) in configs {
            let run_one = || match (s1_dt, s2_dt) {
                (dubu_core::core::DType::Q8_0, dubu_core::core::DType::Q8_0) => {
                    moe::moe_stage1_q8_0_soa_f32_situ(
                        &dev,
                        &gg_q8_qs,
                        &gg_q8_sc,
                        &gu_q8_qs,
                        &gu_q8_sc,
                        &gx,
                        &gtidx,
                        &gact,
                        batch,
                        h,
                        d_ff,
                        k_used,
                        rep_g.qs_row_stride_u32,
                        rep_g.scales_per_row_u32,
                        beta,
                        linear_beta,
                    );
                    moe::moe_stage2_q8_0_soa_f32(
                        &dev,
                        &gd_q8_qs,
                        &gd_q8_sc,
                        &gact,
                        &gtidx,
                        &gtw,
                        &gout,
                        batch,
                        h,
                        d_ff,
                        k_used,
                        rep_d.qs_row_stride_u32,
                        rep_d.scales_per_row_u32,
                    );
                }
                (dubu_core::core::DType::DQ4, dubu_core::core::DType::DQ4) => {
                    quant::fwht_rows_block32(&dev, &gx, &gx_rot, batch * h);
                    moe::moe_stage1_uprog24_act(
                        &dev,
                        &gg_p24_hi,
                        &gg_p24_lo,
                        &gg_p24_sc,
                        &gu_p24_hi,
                        &gu_p24_lo,
                        &gu_p24_sc,
                        &gx_rot,
                        &gtidx,
                        tile_scratch,
                        &gact,
                        Some(&gact_rot),
                        batch,
                        h,
                        d_ff,
                        k_used,
                        beta,
                        linear_beta,
                        2,
                        false,
                    );
                    moe::moe_stage2_uprog24_ex(
                        &dev,
                        &gd_p24_hi,
                        &gd_p24_lo,
                        &gd_p24_sc,
                        &gact_rot,
                        &gtidx,
                        &gtw,
                        None,
                        Some(&gslot),
                        tile_scratch,
                        &gout,
                        batch,
                        h,
                        d_ff,
                        k_used,
                        false,
                    );
                }
                _ => unreachable!(),
            };

            let (med_ms, p10_ms, p90_ms) = bench_ms(&dev, warmup, iters, run_one);
            let got = dev.read_f32(&gout).unwrap();
            let (cos, rel_rmse) = metrics(&got, ref_out);
            let active_bytes = unique_exp as u64
                * (2 * dubu_core::core::exact_matrix_bytes(d_ff, h, s1_dt)
                    + dubu_core::core::exact_matrix_bytes(h, d_ff, s2_dt));
            let active_mb = (active_bytes as f64) / 1e6;
            let eff_gbs = (active_bytes as f64) / (med_ms / 1000.0) / 1e9;
            println!(
                "situ_moe B={batch} {label:<24} | med={med_ms:6.3} ms (p10={p10_ms:6.3} p90={p90_ms:6.3}) | wt={active_mb:6.2} MB ({unique_exp} exp) | eff={eff_gbs:6.2} GB/s | cos={cos:.5} rel_rmse={rel_rmse:.4}"
            );
            let min_cos = 0.90f64;
            assert!(
                cos > min_cos,
                "inkling2 SiTU stage {label} B={batch} cosine {cos} unexpectedly low (min={min_cos})"
            );
        }

        // Softcap + unpadded vocab masking benchmark
        let logits: Vec<f32> = (0..batch * v_padded)
            .map(|i| (((i * 19 + 3) % 97) as f32 - 48.0) * 0.25)
            .collect();
        let glog = dev.create_f32(&logits);
        let (sc_med, sc_p10, sc_p90) = bench_ms(&dev, warmup, iters, || {
            activation::softcap_masked_batched(&dev, &glog, batch, v_padded, v_unpadded, 30.0);
        });
        println!(
            "softcap_masked_batched B={batch} [{batch}x{v_padded} valid={v_unpadded}] | med={sc_med:6.3} ms (p10={sc_p10:6.3} p90={sc_p90:6.3})"
        );

        // Causal ShortConv benchmark (TP=2 local_nkv=4, hd=128, k_conv=4)
        let local_nkv = 4usize;
        let hd = 128usize;
        let k_conv = 4usize;
        let ch = local_nkv * hd;
        let gx_sc = dev.empty_f32(batch * ch);
        let gst = dev.empty_f32((k_conv - 1) * ch);
        let gsw = dev.empty_f32(ch * k_conv);
        let gdyn = dev.empty_f32(batch * local_nkv * k_conv);
        let go_sc = dev.empty_f32(batch * ch);
        let (cv_med, cv_p10, cv_p90) = bench_ms(&dev, warmup, iters, || {
            shortconv::causal_shortconv(
                &dev,
                &gx_sc,
                &gst,
                &gsw,
                Some(&gdyn),
                &go_sc,
                batch,
                local_nkv,
                hd,
                k_conv,
                true,
                1.0,
            );
        });
        println!(
            "causal_shortconv_dyn B={batch} [nkv={local_nkv} hd={hd} k={k_conv}] | med={cv_med:6.3} ms (p10={cv_p10:6.3} p90={cv_p90:6.3})"
        );
    }
}

#[test]
fn ernie55_kernels_parity() {
    let dev = test_device();

    // 1. rms_norm_no_weight_additive_eps: x / (sqrt(mean(x^2)) + eps)
    let (rows, cols, eps) = (3usize, 128usize, 1e-6f32);
    let x: Vec<f32> = (0..rows * cols)
        .map(|i| (((i * 37 + 11) % 89) as f32 - 44.0) * 0.05)
        .collect();
    let gx = dev.create_f32(&x);
    let gout = dev.empty_f32(rows * cols);
    norm::rms_norm_no_weight_additive_eps(&dev, &gx, &gout, rows, cols, eps);
    let got = dev.read_f32(&gout).unwrap();
    let mut cpu_rms = vec![0.0f32; rows * cols];
    for r in 0..rows {
        let row = &x[r * cols..(r + 1) * cols];
        let ms: f32 = row.iter().map(|v| v * v).sum::<f32>() / (cols as f32);
        let denom = ms.sqrt() + eps;
        for c in 0..cols {
            cpu_rms[r * cols + c] = row[c] / denom;
        }
    }
    assert!(max_abs_diff(&got, &cpu_rms) < 1e-5);

    // 2. layer_norm (with weight + bias)
    let ln_w: Vec<f32> = (0..cols).map(|i| 0.8 + (i % 7) as f32 * 0.1).collect();
    let ln_b: Vec<f32> = (0..cols).map(|i| ((i % 9) as f32 - 4.0) * 0.05).collect();
    let gw = dev.create_f32(&ln_w);
    let gb = dev.create_f32(&ln_b);
    norm::layer_norm(&dev, &gx, &gw, Some(&gb), &gout, rows, cols, eps);
    let got_ln = dev.read_f32(&gout).unwrap();
    let mut cpu_ln = vec![0.0f32; rows * cols];
    for r in 0..rows {
        let row = &x[r * cols..(r + 1) * cols];
        let mean: f32 = row.iter().sum::<f32>() / (cols as f32);
        let var: f32 = row.iter().map(|v| (v - mean) * (v - mean)).sum::<f32>() / (cols as f32);
        let inv_std = 1.0f32 / (var + eps).sqrt();
        for c in 0..cols {
            cpu_ln[r * cols + c] = (row[c] - mean) * inv_std * ln_w[c] + ln_b[c];
        }
    }
    assert!(max_abs_diff(&got_ln, &cpu_ln) < 1e-4);

    // 3. logit_multimax_inplace
    let (mb, mstride, mvalid) = (2usize, 16usize, 13usize);
    let m_in: Vec<f32> = (0..mb * mstride).map(|i| (i as f32 - 14.0) * 1.3).collect();
    let ranges = [-5.0f32, 4.0, -10.0, 8.0];
    let ts = [0.25f32, -0.15, 0.05, -0.02];
    let gm = dev.create_f32(&m_in);
    activation::logit_multimax_inplace(&dev, &gm, mb, mstride, mvalid, ranges, ts);
    let got_mm = dev.read_f32(&gm).unwrap();
    for b in 0..mb {
        for c in 0..mstride {
            let idx = b * mstride + c;
            if c < mvalid {
                let l = m_in[idx];
                let exp = l
                    + ts[0] * (ranges[0] - l).max(0.0)
                    + ts[1] * (l - ranges[1]).max(0.0)
                    + ts[2] * (ranges[2] - l).max(0.0).powi(2)
                    + ts[3] * (l - ranges[3]).max(0.0).powi(2);
                assert!((got_mm[idx] - exp).abs() < 1e-4);
            } else {
                assert!(got_mm[idx] <= -1e29);
            }
        }
    }

    // 4. vha_head_mix
    let (vb, vh_out, vh_in, vhd) = (2usize, 8usize, 8usize, 64usize);
    let vx: Vec<f32> = (0..vb * vh_in * vhd)
        .map(|i| (((i * 23 + 5) % 53) as f32 - 26.0) * 0.04)
        .collect();
    let vm: Vec<f32> = (0..vh_out * vh_in)
        .map(|i| (((i * 17 + 3) % 41) as f32 - 20.0) * 0.03)
        .collect();
    let gvx = dev.create_f32(&vx);
    let gvm = dev.create_f32(&vm);
    let gvo = dev.empty_f32(vb * vh_out * vhd);
    attention::vha_head_mix(&dev, &gvx, &gvm, &gvo, vb, vh_out, vh_in, vhd);
    let got_vha = dev.read_f32(&gvo).unwrap();
    let mut cpu_vha = vec![0.0f32; vb * vh_out * vhd];
    for b in 0..vb {
        for h in 0..vh_out {
            for d in 0..vhd {
                let mut acc = 0.0f32;
                for g in 0..vh_in {
                    acc += vm[h * vh_in + g] * vx[(b * vh_in + g) * vhd + d];
                }
                cpu_vha[(b * vh_out + h) * vhd + d] = acc;
            }
        }
    }
    assert!(max_abs_diff(&got_vha, &cpu_vha) < 1e-5);

    // 5. hca_add_ape_rows + hca_compress_blocks_elemwise
    let (ratio, hd, n_blocks, pos_start) = (4usize, 64usize, 2usize, 2usize);
    let n_tok = n_blocks * ratio;
    let raw_vecs: Vec<f32> = (0..n_tok * hd)
        .map(|i| (((i * 29 + 7) % 67) as f32 - 33.0) * 0.03)
        .collect();
    let gate_base: Vec<f32> = (0..n_tok * hd)
        .map(|i| (((i * 13 + 1) % 31) as f32 - 15.0) * 0.08)
        .collect();
    let ape: Vec<f32> = (0..ratio * hd)
        .map(|i| (((i * 11 + 2) % 19) as f32 - 9.0) * 0.05)
        .collect();
    let g_raw = dev.create_f32(&raw_vecs);
    let g_gate = dev.create_f32(&gate_base);
    let g_ape = dev.create_f32(&ape);
    let g_comp = dev.empty_f32(n_blocks * hd);
    indexer::hca_add_ape_rows(&dev, &g_gate, &g_ape, pos_start, n_tok, ratio, hd);
    indexer::hca_compress_blocks_elemwise(&dev, &g_raw, &g_gate, &g_comp, 0, n_blocks, ratio, hd);
    let got_comp = dev.read_f32(&g_comp).unwrap();
    let mut cpu_gate = gate_base.clone();
    for t in 0..n_tok {
        let r_off = (pos_start + t) % ratio;
        for d in 0..hd {
            cpu_gate[t * hd + d] += ape[r_off * hd + d];
        }
    }
    let mut cpu_comp = vec![0.0f32; n_blocks * hd];
    for blk in 0..n_blocks {
        for d in 0..hd {
            let mut mx = f32::NEG_INFINITY;
            for r in 0..ratio {
                mx = mx.max(cpu_gate[(blk * ratio + r) * hd + d]);
            }
            let mut w_sum = 0.0f32;
            let mut acc = 0.0f32;
            for r in 0..ratio {
                let w = (cpu_gate[(blk * ratio + r) * hd + d] - mx).exp();
                w_sum += w;
                acc += w * raw_vecs[(blk * ratio + r) * hd + d];
            }
            cpu_comp[blk * hd + d] = acc / w_sum;
        }
    }
    assert!(max_abs_diff(&got_comp, &cpu_comp) < 1e-5);

    // 6. ernie_dsa_lightning_score
    let (db, dpos_start, nh_idx, d_idx, n_kv, lw) =
        (3usize, 5usize, 4usize, 32usize, 8usize, 2usize);
    let iq: Vec<f32> = (0..db * nh_idx * d_idx)
        .map(|i| (((i * 19 + 3) % 43) as f32 - 21.0) * 0.04)
        .collect();
    let ik: Vec<f32> = (0..n_kv * d_idx)
        .map(|i| (((i * 31 + 5) % 47) as f32 - 23.0) * 0.04)
        .collect();
    let iw: Vec<f32> = (0..db * nh_idx)
        .map(|i| ((i % 5) as f32 - 1.0) * 0.25)
        .collect();
    let giq = dev.create_f32(&iq);
    let gik = dev.create_f32(&ik);
    let giw = dev.create_f32(&iw);
    let gscores = dev.empty_f32(db * n_kv);
    indexer::ernie_dsa_lightning_score(
        &dev, &giq, &gik, &giw, &gscores, db, dpos_start, nh_idx, d_idx, n_kv, lw,
    );
    let got_scores = dev.read_f32(&gscores).unwrap();
    for t in 0..db {
        let pq = dpos_start + t;
        for k in 0..n_kv {
            let s = got_scores[t * n_kv + k];
            if k > pq {
                assert!(s <= -1e29);
            } else if k + lw > pq {
                assert!(s >= 1e29);
            } else {
                let mut exp = 0.0f32;
                for h in 0..nh_idx {
                    let q_sl = &iq[(t * nh_idx + h) * d_idx..(t * nh_idx + h + 1) * d_idx];
                    let k_sl = &ik[k * d_idx..(k + 1) * d_idx];
                    let dot: f32 = q_sl.iter().zip(k_sl).map(|(a, b)| a * b).sum();
                    exp += iw[t * nh_idx + h] * dot.max(0.0);
                }
                assert!((s - exp).abs() < 1e-4, "t={t} k={k}: got {s} exp {exp}");
            }
        }
    }
}

#[test]
fn nemochonk_kernels_parity() {
    let dev = test_device();

    // 1. relu_sqr_tanh_clamp_inplace
    let limit = 16.0f32;
    let r_in = [-3.5f32, 0.0, 0.5, 4.2, 16.0, 64.0, -0.01, 12.75];
    let g_r = dev.create_f32(&r_in);
    activation::relu_sqr_tanh_clamp_inplace(&dev, &g_r, r_in.len(), limit);
    let got_r = dev.read_f32(&g_r).unwrap();
    let cpu_r: Vec<f32> = r_in
        .iter()
        .map(|&v| {
            if v <= 0.0 {
                0.0
            } else {
                let c = limit * (v / limit).tanh();
                c * c
            }
        })
        .collect();
    assert!(
        max_abs_diff(&got_r, &cpu_r) < 1e-4,
        "relu_sqr_tanh_clamp diff={}",
        max_abs_diff(&got_r, &cpu_r)
    );

    // 2. wide_res_read + wide_res_write_inplace
    let (wb, wh, ws) = (3usize, 64usize, 3usize);
    let streams: Vec<f32> = (0..wb * ws * wh)
        .map(|i| (((i * 19 + 7) % 53) as f32 - 26.0) * 0.05)
        .collect();
    let read_w: Vec<f32> = (0..ws).map(|i| 0.2 + i as f32 * 0.15).collect();
    let write_w: Vec<f32> = (0..ws).map(|i| 0.1 + i as f32 * 0.2).collect();
    let mix_w: Vec<f32> = (0..ws * ws)
        .map(|i| (((i * 23 + 1) % 31) as f32 - 15.0) * 0.03)
        .collect();
    let update: Vec<f32> = (0..wb * wh)
        .map(|i| (((i * 29 + 9) % 43) as f32 - 21.0) * 0.04)
        .collect();

    let g_st = dev.create_f32(&streams);
    let g_rw = dev.create_f32(&read_w);
    let g_out = dev.empty_f32(wb * wh);
    hyperconn::wide_res_read(&dev, &g_st, &g_rw, &g_out, wb, wh, ws);
    let got_wread = dev.read_f32(&g_out).unwrap();
    let mut cpu_wread = vec![0.0f32; wb * wh];
    for t in 0..wb {
        for d in 0..wh {
            let mut acc = 0.0f32;
            for s in 0..ws {
                acc += read_w[s] * streams[(t * ws + s) * wh + d];
            }
            cpu_wread[t * wh + d] = acc;
        }
    }
    assert!(max_abs_diff(&got_wread, &cpu_wread) < 1e-5);

    let g_mw = dev.create_f32(&mix_w);
    let g_ww = dev.create_f32(&write_w);
    let g_up = dev.create_f32(&update);
    hyperconn::wide_res_write_inplace(&dev, &g_st, &g_mw, &g_ww, &g_up, wb, wh, ws);
    let got_wwrite = dev.read_f32(&g_st).unwrap();
    let mut cpu_wwrite = vec![0.0f32; wb * ws * wh];
    for t in 0..wb {
        for d in 0..wh {
            let u = update[t * wh + d];
            for s in 0..ws {
                let mut acc = write_w[s] * u;
                for k in 0..ws {
                    acc += mix_w[s * ws + k] * streams[(t * ws + k) * wh + d];
                }
                cpu_wwrite[(t * ws + s) * wh + d] = acc;
            }
        }
    }
    assert!(max_abs_diff(&got_wwrite, &cpu_wwrite) < 1e-5);

    // 3. GDP split_l2norm_expand + gdp_extract_gate_rmsnorm (dk=128, dv=64, r=2)
    let (gb, nh, dk, dv, r_steps) = (2usize, 2usize, 128usize, 64usize, 2usize);
    let mixed_ch = nh * (dk + r_steps * (dk + dv));
    let mixed: Vec<f32> = (0..gb * mixed_ch)
        .map(|i| (((i * 31 + 7) % 71) as f32 - 35.0) * 0.03)
        .collect();
    let alpha: Vec<f32> = (0..gb * nh)
        .map(|i| (((i * 13 + 5) % 29) as f32 - 14.0) * 0.1)
        .collect();
    let beta_raw: Vec<f32> = (0..gb * r_steps * nh)
        .map(|i| (((i * 19 + 3) % 37) as f32 - 18.0) * 0.08)
        .collect();
    let dt_bias: Vec<f32> = (0..nh).map(|i| 0.25 + i as f32 * 0.15).collect();
    let ssm_a: Vec<f32> = (0..nh).map(|i| -0.6 - i as f32 * 0.2).collect();
    let decay_min = -1.5f32;
    let g_mix = dev.create_f32(&mixed);
    let g_alpha = dev.create_f32(&alpha);
    let g_braw = dev.create_f32(&beta_raw);
    let g_dtb = dev.create_f32(&dt_bias);
    let g_ssma = dev.create_f32(&ssm_a);
    let g_q = dev.empty_f32(gb * r_steps * nh * dk);
    let g_k = dev.empty_f32(gb * r_steps * nh * dk);
    let g_v = dev.empty_f32(gb * r_steps * nh * dv);
    let g_gexp = dev.empty_f32(gb * r_steps * nh);
    let g_bexp = dev.empty_f32(gb * r_steps * nh);
    deltanet::gdp_split_l2norm_expand(
        &dev, &g_mix, &g_alpha, &g_braw, &g_dtb, &g_ssma, &g_q, &g_k, &g_v, &g_gexp, &g_bexp, gb,
        nh, dk, dv, r_steps, 1e-6, decay_min,
    );
    let got_q = dev.read_f32(&g_q).unwrap();
    let got_k = dev.read_f32(&g_k).unwrap();
    let got_v = dev.read_f32(&g_v).unwrap();
    let got_ge = dev.read_f32(&g_gexp).unwrap();
    let got_be = dev.read_f32(&g_bexp).unwrap();

    let mut cpu_q = vec![0.0f32; gb * r_steps * nh * dk];
    let mut cpu_k = vec![0.0f32; gb * r_steps * nh * dk];
    let mut cpu_v = vec![0.0f32; gb * r_steps * nh * dv];
    let mut cpu_ge = vec![0.0f32; gb * r_steps * nh];
    let mut cpu_be = vec![0.0f32; gb * r_steps * nh];
    for t in 0..gb {
        let mb = t * mixed_ch;
        for h_idx in 0..nh {
            let qs = &mixed[mb + h_idx * dk..mb + (h_idx + 1) * dk];
            let qn = (qs.iter().map(|&v| v * v).sum::<f32>() + 1e-6).sqrt();
            let qinv = 1.0 / qn;
            for d in 0..dk {
                cpu_q[((t * r_steps + (r_steps - 1)) * nh + h_idx) * dk + d] = qs[d] * qinv;
            }
            for u in 0..r_steps {
                let k_off = mb + nh * dk + (u * nh + h_idx) * dk;
                let ks = &mixed[k_off..k_off + dk];
                let kn = (ks.iter().map(|&v| v * v).sum::<f32>() + 1e-6).sqrt();
                let kinv = 1.0 / kn;
                for d in 0..dk {
                    cpu_k[((t * r_steps + u) * nh + h_idx) * dk + d] = ks[d] * kinv;
                }
                let v_off = mb + nh * dk * (1 + r_steps) + (u * nh + h_idx) * dv;
                cpu_v[((t * r_steps + u) * nh + h_idx) * dv
                    ..((t * r_steps + u) * nh + h_idx + 1) * dv]
                    .copy_from_slice(&mixed[v_off..v_off + dv]);
                let eidx = (t * r_steps + u) * nh + h_idx;
                cpu_be[eidx] = 1.0 / (1.0 + (-beta_raw[eidx]).exp());
                if u == 0 {
                    let a_in = alpha[t * nh + h_idx] + dt_bias[h_idx];
                    let sp = a_in.max(0.0) + (1.0 + (-a_in.abs()).exp()).ln();
                    cpu_ge[eidx] = (sp * ssm_a[h_idx]).clamp(decay_min, 0.0);
                }
            }
        }
    }
    assert!(max_abs_diff(&got_q, &cpu_q) < 1e-5);
    assert!(max_abs_diff(&got_k, &cpu_k) < 1e-5);
    assert!(max_abs_diff(&got_v, &cpu_v) < 1e-5);
    assert!(max_abs_diff(&got_ge, &cpu_ge) < 1e-5);
    assert!(max_abs_diff(&got_be, &cpu_be) < 1e-5);

    let v_tot = nh * dv;
    let y_in: Vec<f32> = (0..gb * r_steps * v_tot)
        .map(|i| (((i * 17 + 3) % 41) as f32 - 20.0) * 0.05)
        .collect();
    let gate_in: Vec<f32> = (0..gb * v_tot)
        .map(|i| (((i * 23 + 11) % 37) as f32 - 18.0) * 0.07)
        .collect();
    let norm_w: Vec<f32> = (0..v_tot).map(|i| 0.7 + (i % 11) as f32 * 0.06).collect();
    let g_y = dev.create_f32(&y_in);
    let g_gate = dev.create_f32(&gate_in);
    let g_nw = dev.create_f32(&norm_w);
    let g_yout = dev.empty_f32(gb * v_tot);
    deltanet::gdp_extract_gate_rmsnorm(
        &dev, &g_y, &g_gate, &g_nw, &g_yout, gb, nh, dv, r_steps, 1e-5,
    );
    let got_yout = dev.read_f32(&g_yout).unwrap();
    let mut cpu_yout = vec![0.0f32; gb * v_tot];
    for b in 0..gb {
        for h_idx in 0..nh {
            let mut gated = vec![0.0f32; dv];
            let mut ss = 0.0f32;
            let src_base = ((b * r_steps + (r_steps - 1)) * nh + h_idx) * dv;
            for d in 0..dv {
                let gidx = b * v_tot + h_idx * dv + d;
                let gv = gate_in[gidx];
                let silu = gv / (1.0 + (-gv).exp());
                let v = y_in[src_base + d] * silu;
                gated[d] = v;
                ss += v * v;
            }
            let scale = 1.0 / (ss / (dv as f32) + 1e-5).sqrt();
            for (d, &gv) in gated.iter().enumerate() {
                let flat = h_idx * dv + d;
                cpu_yout[b * v_tot + flat] = gv * scale * norm_w[flat];
            }
        }
    }
    assert!(max_abs_diff(&got_yout, &cpu_yout) < 1e-5);

    // 4. moe_topk_sigmoid_bias_space (bias_on_logits = false & true)
    let (mb, me, mk) = (2usize, 32usize, 4usize);
    let logits: Vec<f32> = (0..mb * me)
        .map(|i| (((i * 37 + 5) % 97) as f32 - 48.0) * 0.08)
        .collect();
    let bias: Vec<f32> = (0..me).map(|i| ((i % 9) as f32 - 4.0) * 0.25).collect();
    let g_log = dev.create_f32(&logits);
    let g_bias = dev.create_f32(&bias);
    let g_idx = dev.empty_u32(mb * mk);
    let g_w = dev.empty_f32(mb * mk);
    for bias_on_logits in [false, true] {
        moe::moe_topk_sigmoid_bias_space(
            &dev,
            &g_log,
            Some(&g_bias),
            &g_idx,
            &g_w,
            mb,
            me,
            mk,
            true,
            3.16,
            bias_on_logits,
        );
        let got_idx = dev.read_u32(&g_idx).unwrap();
        let got_w = dev.read_f32(&g_w).unwrap();
        for t in 0..mb {
            let row = &logits[t * me..(t + 1) * me];
            let mut pairs: Vec<(usize, f32, f32)> = (0..me)
                .map(|e| {
                    let sig = 1.0 / (1.0 + (-row[e]).exp());
                    if bias_on_logits {
                        let score = 1.0 / (1.0 + (-(row[e] + bias[e])).exp());
                        (e, score, sig)
                    } else {
                        (e, sig + bias[e], sig)
                    }
                })
                .collect();
            pairs.sort_by(|a, b| b.1.total_cmp(&a.1).then_with(|| a.0.cmp(&b.0)));
            let sel_sum: f32 = pairs.iter().take(mk).map(|x| x.2).sum();
            for s in 0..mk {
                assert_eq!(got_idx[t * mk + s], pairs[s].0 as u32);
                let exp_w = 3.16 * pairs[s].2 / sel_sum;
                assert!((got_w[t * mk + s] - exp_w).abs() < 1e-4);
            }
        }
    }

    // 5. MXFP4 ungated relu_sqr_tanh_clamp MoE Stage 1 + Stage 2 (direct and grouped)
    let (batch, n_exp, h, d_ff, k_used) = (2usize, 4usize, 64usize, 32usize, 2usize);
    let row_bytes_u = dubu_core::core::DType::MXFP4.row_bytes(h).unwrap();
    let row_bytes_d = dubu_core::core::DType::MXFP4.row_bytes(d_ff).unwrap();
    let mut up_bytes = vec![0u8; n_exp * d_ff * row_bytes_u];
    for (i, b) in up_bytes.iter_mut().enumerate() {
        let b_in_row = i % row_bytes_u;
        *b = if b_in_row % 17 == 0 {
            (125 + (i % 6)) as u8 // E8M0 exponents near 1.0
        } else {
            ((i * 73 + 19) % 256) as u8
        };
    }
    let mut down_bytes = vec![0u8; n_exp * h * row_bytes_d];
    for (i, b) in down_bytes.iter_mut().enumerate() {
        let b_in_row = i % row_bytes_d;
        *b = if b_in_row % 17 == 0 {
            (125 + (i % 6)) as u8
        } else {
            ((i * 59 + 41) % 256) as u8
        };
    }
    let mx: Vec<f32> = (0..batch * h)
        .map(|i| (((i * 43 + 13) % 61) as f32 - 30.0) * 0.05)
        .collect();
    let top_idx = [1u32, 3u32, 0u32, 3u32];
    let top_w = [0.65f32, 0.35f32, 0.4f32, 0.6f32];

    let mut cpu_moe = vec![0.0f32; batch * h];
    let mut up_row_f32 = vec![0.0f32; h];
    let mut down_row_f32 = vec![0.0f32; d_ff];
    for t in 0..batch {
        let xv = &mx[t * h..(t + 1) * h];
        for s in 0..k_used {
            let ex = top_idx[t * k_used + s] as usize;
            let ew = top_w[t * k_used + s];
            let mut act = vec![0.0f32; d_ff];
            for (r, slot) in act.iter_mut().enumerate() {
                let off = (ex * d_ff + r) * row_bytes_u;
                dubu_core::core::quant::dequantize_mxfp4_row(
                    &up_bytes[off..off + row_bytes_u],
                    &mut up_row_f32,
                )
                .unwrap();
                let u: f32 = up_row_f32.iter().zip(xv).map(|(a, b)| a * b).sum();
                *slot = if u <= 0.0 {
                    0.0
                } else {
                    let c = limit * (u / limit).tanh();
                    c * c
                };
            }
            for r in 0..h {
                let off = (ex * h + r) * row_bytes_d;
                dubu_core::core::quant::dequantize_mxfp4_row(
                    &down_bytes[off..off + row_bytes_d],
                    &mut down_row_f32,
                )
                .unwrap();
                let d: f32 = down_row_f32.iter().zip(&act).map(|(a, b)| a * b).sum();
                cpu_moe[t * h + r] += ew * d;
            }
        }
    }

    let g_up = dev.create_u32_from_bytes(&up_bytes);
    let g_dn = dev.create_u32_from_bytes(&down_bytes);
    let g_mx = dev.create_f32(&mx);
    let g_ti = dev.create_u32(&top_idx);
    let g_tw = dev.create_f32(&top_w);
    let g_act = dev.empty_f32(batch * k_used * d_ff);
    let g_ss = dev.empty_f32(batch * k_used * h);
    let g_mout = dev.empty_f32(batch * h);

    moe::moe_stage1_ggml_raw_ungated_relu_sqr(
        &dev,
        &g_up,
        dubu_core::core::DType::MXFP4,
        &g_mx,
        &g_ti,
        &g_act,
        batch,
        h,
        d_ff,
        k_used,
        limit,
    );
    moe::moe_stage2_ggml_raw_with_scratch(
        &dev,
        &g_dn,
        dubu_core::core::DType::MXFP4,
        &g_act,
        &g_ti,
        &g_tw,
        &g_mout,
        Some(&g_ss),
        batch,
        h,
        d_ff,
        k_used,
    );
    let got_direct = dev.read_f32(&g_mout).unwrap();
    assert!(
        max_abs_diff(&got_direct, &cpu_moe) < 1e-2,
        "mxfp4 direct moe diff={}",
        max_abs_diff(&got_direct, &cpu_moe)
    );

    let g_offsets = dev.empty_u32(n_exp + 1);
    let g_st = dev.empty_u32(batch * k_used);
    let g_sw = dev.empty_f32(batch * k_used);
    let g_s2s = dev.empty_u32(batch * k_used);
    let g_gact = dev.empty_f32(batch * k_used * d_ff);
    let g_gout = dev.empty_f32(batch * k_used * h);
    let g_gmout = dev.empty_f32(batch * h);
    moe::moe_forward_ggml_raw_ungated_relu_sqr_grouped(
        &dev,
        &g_up,
        dubu_core::core::DType::MXFP4,
        &g_dn,
        dubu_core::core::DType::MXFP4,
        &g_mx,
        &g_ti,
        &g_tw,
        &g_offsets,
        &g_st,
        &g_sw,
        &g_s2s,
        &g_gact,
        &g_gout,
        &g_gmout,
        batch,
        n_exp,
        h,
        d_ff,
        k_used,
        limit,
    );
    let got_grouped = dev.read_f32(&g_gmout).unwrap();
    assert!(
        max_abs_diff(&got_grouped, &cpu_moe) < 1e-2,
        "mxfp4 grouped moe diff={}",
        max_abs_diff(&got_grouped, &cpu_moe)
    );
}
