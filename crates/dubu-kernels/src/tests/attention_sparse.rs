#[allow(unused_imports)]
use super::common::*;
use crate::*;
use dubu_core::{
    DType, dequantize_row, f32_to_f16_bits, quantize_q4_k_row, quantize_q8_0_row, repack_q8_0,
};

#[test]
fn msa_wave32_and_two_stage_topk_match_cpu_ref() {
    let dev = test_device();
    let n_blocks = 1024usize; // exercises n_blocks > 512 2-stage top-K
    let nkv = 2usize;
    let batch = 2usize;
    let k_sel = 16usize;
    let scores: Vec<f32> = (0..batch * nkv * n_blocks)
        .map(|i| ((i as f32) * 0.137).sin() * 4.0 + ((i % 97) as f32) * 0.02)
        .collect();
    let mut cpu_sel = Vec::with_capacity(batch * nkv * k_sel);
    for b in 0..batch {
        for kh in 0..nkv {
            let row = &scores[(b * nkv + kh) * n_blocks..(b * nkv + kh + 1) * n_blocks];
            let top = indexer::select_top_k_indices(row, k_sel);
            cpu_sel.push(top);
        }
    }
    let g_scores = dev.create_f32(&scores);
    let g_sel = dev.empty_u32(batch * nkv * k_sel);
    indexer::msa_topk_blocks_gpu(&dev, &g_scores, &g_sel, batch, nkv, n_blocks, k_sel);
    let gpu_sel = dev.read_u32(&g_sel).unwrap();
    for (i, expected) in cpu_sel.iter().enumerate() {
        let mut got: Vec<usize> = gpu_sel[i * k_sel..(i + 1) * k_sel]
            .iter()
            .map(|&v| v as usize)
            .collect();
        got.sort_unstable();
        assert_eq!(got, *expected, "2-stage MSA top-K mismatch at head {i}");
    }

    // Also test msa_score_blocks + msa_expand_topk_blocks_to_pos vs CPU
    let bs = 8usize;
    let dim = 64usize;
    let pos_start = 96usize;
    let n_blk_s = 16usize;
    let tot_k = pos_start + batch;
    let iq: Vec<f32> = (0..batch * nkv * dim)
        .map(|i| (i as f32 * 0.05).cos())
        .collect();
    let ik: Vec<f32> = (0..tot_k * dim).map(|i| (i as f32 * 0.03).sin()).collect();
    let g_iq = dev.create_f32(&iq);
    let g_ik = dev.create_f32(&ik);
    let g_sc = dev.empty_f32(batch * nkv * n_blk_s);
    indexer::msa_score_blocks(
        &dev, &g_iq, &g_ik, &g_sc, batch, pos_start, nkv, dim, bs, n_blk_s, 1,
    );
    let gpu_sc = dev.read_f32(&g_sc).unwrap();
    for t in 0..batch {
        let pos_q = pos_start + t;
        let q_blk = pos_q / bs;
        for kh in 0..nkv {
            for b in 0..n_blk_s {
                let got = gpu_sc[(t * nkv + kh) * n_blk_s + b];
                if b * bs > pos_q {
                    assert!(got < -1e20);
                } else if q_blk - b < 1 {
                    assert!(got > 1e20);
                } else {
                    let p0 = b * bs;
                    let p1 = (p0 + bs).min(pos_q + 1);
                    let mut mx = f32::NEG_INFINITY;
                    for p in p0..p1 {
                        let dot: f32 = (0..dim)
                            .map(|d| iq[(t * nkv + kh) * dim + d] * ik[p * dim + d])
                            .sum();
                        mx = mx.max(dot);
                    }
                    assert!(
                        (got - mx).abs() < 1e-4,
                        "score diff t={t} kh={kh} b={b}: {got} vs {mx}"
                    );
                }
            }
        }
    }
}

#[test]
fn sparse_flash_attention_kv_q4h_gqa16_matches_dense_ref() {
    let dev = test_device();
    let nh = 32usize;
    let nkv = 2usize; // gqa = 16
    let hd = 128usize;
    let rot_dim = 64usize;
    let seq_len = 8usize;
    let msa_bs = 4usize;
    let n_msa_blk = seq_len / msa_bs;
    let k_sel = 2usize;
    let kv_bs = 4usize;
    let row_stride_u32 = 17usize; // 128/32=4 subblocks -> 1 scale word + 16 q words

    let q_in: Vec<f32> = (0..seq_len * nh * hd)
        .map(|i| ((i as f32) * 0.041).sin() * 0.5)
        .collect();
    let k_in: Vec<f32> = (0..seq_len * nkv * hd)
        .map(|i| ((i as f32) * 0.073).cos() * 0.5)
        .collect();
    let v_in: Vec<f32> = (0..seq_len * nkv * hd)
        .map(|i| ((i as f32) * 0.097).sin() * 0.4)
        .collect();
    let qn_w = vec![1.05f32; hd];
    let kn_w = vec![0.95f32; hd];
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
    // Select all blocks so sparse GQA-16 output equals dense KV_Q4_H attention output
    let mut sel = Vec::with_capacity(seq_len * nkv * k_sel);
    for _t in 0..seq_len * nkv {
        for b in 0..n_msa_blk {
            sel.push(b as u32);
        }
    }
    let g_sel = dev.create_u32(&sel);
    let scale = 1.0f32 / (hd as f32).sqrt();
    let splits = 2usize;
    let g_pout = dev.empty_f32(seq_len * nh * splits * hd);
    let g_pml = dev.empty_f32(seq_len * nh * splits * 2);
    let g_aout_sparse = dev.empty_f32(seq_len * nh * hd);
    uma_quant_kernels::sparse_flash_attention_kv_q4h_split(
        &dev,
        &g_qo_rot,
        &g_sel,
        &g_bt,
        &g_kc,
        &g_vc,
        &g_pout,
        &g_pml,
        &g_aout_sparse,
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
        splits,
    );
    let g_aout_dense = dev.empty_f32(seq_len * nh * hd);
    uma_quant_kernels::flash_attention_kv_q4h_split(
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
        splits,
    );
    let sp = dev.read_f32(&g_aout_sparse).unwrap();
    let dn = dev.read_f32(&g_aout_dense).unwrap();
    assert!(
        max_abs_diff(&sp, &dn) < 1e-4,
        "sparse GQA16 diff={}",
        max_abs_diff(&sp, &dn)
    );
}

#[test]
fn gpu_qsa_radix_topk_and_sparse_attn_split_parity() {
    let dev = test_device();
    let ratio = 4usize;
    let n_top = 512usize;

    for np in [513usize, 1100usize] {
        let batch = 2usize;
        let start_pos = np * ratio;
        let max_sel = n_top * ratio + ratio + 8;
        let mut scores = vec![-1.0e30f32; batch * np];
        for b in 0..batch {
            for p in 0..np {
                if b == 0 && p + 3 >= np {
                    continue;
                }
                let v = match p % 17 {
                    0 => 0.0f32,
                    1 => -0.0f32,
                    2 => -1.5f32,
                    3 => 3.25f32, // force ties
                    _ => (((p * 37 + b * 13) % 251) as f32 - 120.0) * 0.05,
                };
                scores[b * np + p] = v;
            }
        }
        let g_scores = dev.create_f32(&scores);
        let g_pos = dev.empty_u32(batch * max_sel);
        let g_cnt = dev.empty_u32(batch);
        indexer::qsa_select_topk_blocks(
            &dev, &g_scores, &g_pos, &g_cnt, batch, start_pos, np, n_top, ratio, max_sel,
        );
        let got_pos = dev.read_u32(&g_pos).unwrap();
        let got_cnt = dev.read_u32(&g_cnt).unwrap();
        let tail_start = np * ratio;
        for b in 0..batch {
            let pos_q = start_pos + b;
            let row_sc = &scores[b * np..(b + 1) * np];
            let mut exp = Vec::new();
            for p in indexer::select_top_k_indices(row_sc, n_top) {
                for r in 0..ratio {
                    let pi = p * ratio + r;
                    if pi <= pos_q {
                        exp.push(pi as u32);
                    }
                }
            }
            for pi in tail_start..=pos_q {
                if !exp.contains(&(pi as u32)) {
                    exp.push(pi as u32);
                }
            }
            exp.truncate(max_sel);
            exp.sort_unstable();
            let c = got_cnt[b] as usize;
            let mut act = got_pos[b * max_sel..b * max_sel + c].to_vec();
            act.sort_unstable();
            assert_eq!(act, exp, "radix topk mismatch np={np} batch={b}");
        }
    }

    // Wave32 split-K GQA4 sparse_flash_attention_with_split at hd=256, max_sel >= 128
    let nh = 16usize;
    let nkv = 2usize;
    let hd = 256usize;
    let seq_len = 256usize;
    let count = 200usize;
    let rs = (hd / 32) * 9;
    let q: Vec<f32> = (0..nh * hd)
        .map(|i| (((i * 19 + 7) % 41) as f32 - 20.0) * 0.04)
        .collect();
    let k: Vec<f32> = (0..seq_len * nkv * hd)
        .map(|i| (((i * 23 + 3) % 47) as f32 - 23.0) * 0.03)
        .collect();
    let v: Vec<f32> = (0..seq_len * nkv * hd)
        .map(|i| (((i * 29 + 11) % 53) as f32 - 26.0) * 0.03)
        .collect();
    let pack_q8 = |src: &[f32]| -> Vec<u32> {
        let total_rows = src.len() / hd;
        let mut out = vec![0u32; total_rows * rs];
        for r in 0..total_rows {
            let row_in = &src[r * hd..(r + 1) * hd];
            let row_out = &mut out[r * rs..(r + 1) * rs];
            for sub in 0..(hd / 32) {
                let s = &row_in[sub * 32..(sub + 1) * 32];
                let mx = s.iter().copied().fold(0.0f32, |a, b| a.max(b.abs()));
                let d = mx / 127.0;
                let inv = if d > 0.0 { 1.0 / d } else { 0.0 };
                row_out[sub * 9] = half::f16::from_f32(d).to_bits() as u32;
                for w in 0..8 {
                    let b0 = ((s[w * 4] * inv).round().clamp(-127.0, 127.0) as i32 as i8) as u8;
                    let b1 = ((s[w * 4 + 1] * inv).round().clamp(-127.0, 127.0) as i32 as i8) as u8;
                    let b2 = ((s[w * 4 + 2] * inv).round().clamp(-127.0, 127.0) as i32 as i8) as u8;
                    let b3 = ((s[w * 4 + 3] * inv).round().clamp(-127.0, 127.0) as i32 as i8) as u8;
                    row_out[sub * 9 + 1 + w] = u32::from_le_bytes([b0, b1, b2, b3]);
                }
            }
        }
        out
    };
    let bt: Vec<u32> = (0..(seq_len / 16) as u32).collect();
    let sel: Vec<u32> = (0..count).map(|i| ((i * 37) % seq_len) as u32).collect();
    let gq = dev.create_f32(&q);
    let gk = dev.create_u32(&pack_q8(&k));
    let gv = dev.create_u32(&pack_q8(&v));
    let gbt = dev.create_u32(&bt);
    let gsel = dev.create_u32(&sel);
    let gcnt = dev.create_u32(&[count as u32]);
    let gsplit = dev.empty_f32(nh * 16 * (hd + 2));
    let gout = dev.empty_f32(nh * hd);
    attention::sparse_flash_attention_with_split(
        &dev,
        &gq,
        &gbt,
        &gk,
        &gv,
        &gsel,
        &gcnt,
        &gout,
        Some(&gsplit),
        1,
        nh,
        nkv,
        1,
        hd,
        16,
        rs,
        count,
        true,
        attention::AttnConfig::standard(hd),
    );
    let got = dev.read_f32(&gout).unwrap();
    let scale = 1.0 / (hd as f32).sqrt();
    let gqa = nh / nkv;
    for h in 0..nh {
        let kvh = h / gqa;
        let qh = &q[h * hd..(h + 1) * hd];
        let mut sc = Vec::with_capacity(count);
        for &t in &sel {
            let kh = &k[(t as usize * nkv + kvh) * hd..];
            let d: f32 = qh.iter().zip(kh.iter()).take(hd).map(|(a, b)| a * b).sum();
            sc.push(d * scale);
        }
        let mx = sc.iter().copied().fold(f32::NEG_INFINITY, f32::max);
        let ex: Vec<f32> = sc.iter().map(|&s| (s - mx).exp()).collect();
        let sum_e: f32 = ex.iter().sum();
        for d in 0..hd {
            let mut acc = 0.0f32;
            for (i, &t) in sel.iter().enumerate() {
                acc += ex[i] * v[(t as usize * nkv + kvh) * hd + d];
            }
            let ref_v = acc / sum_e;
            let diff = (got[h * hd + d] - ref_v).abs();
            assert!(
                diff < 0.08,
                "split sparse attn mismatch h={h} d={d} diff={diff}"
            );
        }
    }
}

#[test]
fn gpu_gemv_q8_0_q8_1_small_batch_and_sparse_split_parity() {
    let dev = test_device();
    if !dev.supports_f16 {
        return;
    }

    // 1. gemv_q8_0_q8_1_small_batch across B = 2, 3, 4
    let rows = 128usize;
    let cols = 256usize;
    let w_f32: Vec<f32> = (0..rows * cols)
        .map(|i| (((i * 29 + 7) % 83) as f32 - 41.0) * 0.01)
        .collect();
    let mut raw = Vec::new();
    let mut w_deq = vec![0.0f32; rows * cols];
    for r in 0..rows {
        let rb = quantize_q8_0_row(&w_f32[r * cols..(r + 1) * cols]).unwrap();
        dequantize_row(DType::Q8_0, &rb, &mut w_deq[r * cols..(r + 1) * cols]).unwrap();
        raw.extend_from_slice(&rb);
    }
    let rep = dubu_core::repack_q8_0_bytes(&raw, rows, cols, true).unwrap();
    let g_qs = dev.create_u32_from_vec_u8(rep.qs);
    let g_sc = dev.create_u32_from_vec_u8(rep.scales);

    for &batch in &[2usize, 3, 4] {
        let x: Vec<f32> = (0..batch * cols)
            .map(|i| (((i * 19 + 3) % 71) as f32 - 35.0) * 0.025)
            .collect();
        let gx = dev.create_f32(&x);
        let gx_qs = dev.empty_u32((batch * cols / 4).max(4));
        let gx_sc = dev.empty_f32((batch * cols / 32).max(1));
        let gout = dev.empty_f32(batch * rows);
        gemv::quantize_f32_to_q8_1(&dev, &gx, &gx_qs, &gx_sc, batch, cols);
        gemv::gemv_q8_0_q8_1_small_batch(
            &dev,
            &g_qs,
            &g_sc,
            &gx_qs,
            &gx_sc,
            &gout,
            rows,
            cols,
            rep.qs_row_stride_u32 as usize,
            rep.scales_per_row_u32 as usize,
            batch,
        );
        let got = dev.read_f32(&gout).unwrap();
        let ref_y = dubu_core::cpu_matvec_f32(&w_deq, &x, rows, cols, batch);
        let diff = max_abs_diff(&got, &ref_y);
        assert!(diff < 0.06, "small_batch Q8_0xQ8_1 B={batch} diff={diff}");
    }

    // 2. sparse_flash_attention_with_split at B = 3 (both kv_q8 = false and true)
    let batch = 3usize;
    let nh = 8usize;
    let nkv = 2usize;
    let hd = 256usize;
    let seq_len = 256usize;
    let max_sel = 160usize;
    let counts = [140usize, 152, 160];
    let q: Vec<f32> = (0..batch * nh * hd)
        .map(|i| ((i as f32) * 0.031).sin() * 0.45)
        .collect();
    let k: Vec<f32> = (0..seq_len * nkv * hd)
        .map(|i| ((i as f32) * 0.027).cos() * 0.45)
        .collect();
    let v: Vec<f32> = (0..seq_len * nkv * hd)
        .map(|i| ((i as f32) * 0.019).sin() * 0.45)
        .collect();
    let bt: Vec<u32> = (0..(seq_len / 16) as u32).collect();
    let mut sel = vec![0u32; batch * max_sel];
    for (b, &cnt) in counts.iter().enumerate() {
        for i in 0..cnt {
            sel[b * max_sel + i] = ((i * 13 + b * 7) % (seq_len - 16 + b)) as u32;
        }
    }
    let cnt_u32: Vec<u32> = counts.iter().map(|&c| c as u32).collect();
    let gq = dev.create_f32(&q);
    let gbt = dev.create_u32(&bt);
    let gsel = dev.create_u32(&sel);
    let gcnt = dev.create_u32(&cnt_u32);
    let gsplit = dev.empty_f32(batch * nh * 16 * (hd + 2));
    let gout = dev.empty_f32(batch * nh * hd);
    let scale = 1.0 / (hd as f32).sqrt();
    let gqa = nh / nkv;

    let pack_f16 = |src: &[f32]| -> Vec<u32> {
        src.as_chunks::<2>()
            .0
            .iter()
            .map(|c| {
                let lo = half::f16::from_f32(c[0]).to_bits() as u32;
                let hi = half::f16::from_f32(c[1]).to_bits() as u32;
                lo | (hi << 16)
            })
            .collect()
    };
    let rs_f16 = hd / 2;
    let gk_f16 = dev.create_u32(&pack_f16(&k));
    let gv_f16 = dev.create_u32(&pack_f16(&v));
    attention::sparse_flash_attention_with_split(
        &dev,
        &gq,
        &gbt,
        &gk_f16,
        &gv_f16,
        &gsel,
        &gcnt,
        &gout,
        Some(&gsplit),
        batch,
        nh,
        nkv,
        1,
        hd,
        16,
        rs_f16,
        max_sel,
        false,
        attention::AttnConfig::standard(hd),
    );
    let got_f16 = dev.read_f32(&gout).unwrap();
    for (b, &cnt) in counts.iter().enumerate() {
        for h in 0..nh {
            let kvh = h / gqa;
            let qh = &q[(b * nh + h) * hd..(b * nh + h + 1) * hd];
            let sel_b = &sel[b * max_sel..b * max_sel + cnt];
            let mut sc = Vec::with_capacity(cnt);
            for &t in sel_b {
                let kh = &k[(t as usize * nkv + kvh) * hd..];
                let d: f32 = qh.iter().zip(kh.iter()).take(hd).map(|(a, x)| a * x).sum();
                sc.push(d * scale);
            }
            let mx = sc.iter().copied().fold(f32::NEG_INFINITY, f32::max);
            let ex: Vec<f32> = sc.iter().map(|&s| (s - mx).exp()).collect();
            let sum_e: f32 = ex.iter().sum();
            for d in 0..hd {
                let mut acc = 0.0f32;
                for (i, &t) in sel_b.iter().enumerate() {
                    acc += ex[i] * v[(t as usize * nkv + kvh) * hd + d];
                }
                let ref_v = acc / sum_e;
                let diff = (got_f16[(b * nh + h) * hd + d] - ref_v).abs();
                assert!(
                    diff < 2e-3,
                    "split sparse attn B=3 f16 b={b} h={h} d={d} diff={diff}"
                );
            }
        }
    }
}

#[test]
fn gpu_hy4_flash_kernels_parity() {
    let dev = test_device();
    let eps = 1e-6f32;

    // 1. hy4_hc_mix_params + hy4_hc_post_add
    {
        let batch = 3usize;
        let hc = 4usize;
        let h = 64usize;
        let mixes: Vec<f32> = (0..batch * 2 * hc)
            .map(|i| ((i as f32) * 0.37).sin() * 1.2)
            .collect();
        let scale = [0.75f32, 1.15f32];
        let base: Vec<f32> = (0..2 * hc).map(|i| ((i as f32) - 3.5) * 0.1).collect();
        let block_out: Vec<f32> = (0..batch * h).map(|i| ((i as f32) * 0.05).cos()).collect();
        let streams: Vec<f32> = (0..batch * hc * h)
            .map(|i| ((i as f32) * 0.03).sin())
            .collect();

        let g_mix = dev.create_f32(&mixes);
        let g_sc = dev.create_f32(&scale);
        let g_base = dev.create_f32(&base);
        let g_pre = dev.empty_f32(batch * hc);
        let g_post = dev.empty_f32(batch * hc);
        let g_bout = dev.create_f32(&block_out);
        let mut g_str = dev.create_f32(&streams);

        hyperconn::hy4_hc_mix_params(
            &dev,
            &g_mix,
            &g_sc,
            &g_base,
            &g_pre,
            Some(&g_post),
            batch,
            hc,
            eps,
            2.0,
        );
        hyperconn::hy4_hc_post_add(&dev, &g_bout, &g_post, &mut g_str, batch, hc, h);

        let got_pre = dev.read_f32(&g_pre).unwrap();
        let got_post = dev.read_f32(&g_post).unwrap();
        let got_str = dev.read_f32(&g_str).unwrap();
        for t in 0..batch {
            for s in 0..hc {
                let rp = 1.0 / (1.0 + (-(mixes[t * 2 * hc + s] * scale[0] + base[s])).exp()) + eps;
                let rq = 2.0
                    / (1.0 + (-(mixes[t * 2 * hc + hc + s] * scale[1] + base[hc + s])).exp())
                    + eps;
                assert!((got_pre[t * hc + s] - rp).abs() < 1e-5);
                assert!((got_post[t * hc + s] - rq).abs() < 1e-5);
                for d in 0..h {
                    let ref_v = streams[(t * hc + s) * h + d] + block_out[t * h + d] * rq;
                    assert!((got_str[(t * hc + s) * h + d] - ref_v).abs() < 1e-5);
                }
            }
        }
    }

    // 2. hy4_engram_norm_rows + hy4_engram_gate_delta_add
    {
        let eng_eps = 1.1920929e-7f32;
        let batch = 2usize;
        let n_cols = 4usize;
        let head_dim = 16usize;
        let hc = 4usize;
        let h = 64usize;
        let rows: Vec<f32> = (0..batch * n_cols * head_dim)
            .map(|i| ((i as f32) * 0.13).sin())
            .collect();
        let lnorm: Vec<f32> = (0..n_cols * head_dim)
            .map(|i| 0.5 + 0.02 * (i as f32))
            .collect();
        let valid = [1.0f32, 1.0, 1.0, 1.0, 0.0, 0.0, 0.0, 0.0];
        let g_rows = dev.create_f32(&rows);
        let g_lnorm = dev.create_f32(&lnorm);
        let g_valid = dev.create_f32(&valid);
        let g_norm_out = dev.empty_f32(batch * n_cols * head_dim);
        hyperconn::hy4_engram_norm_rows(
            &dev,
            &g_rows,
            &g_lnorm,
            &g_valid,
            &g_norm_out,
            batch,
            n_cols,
            head_dim,
        );
        let got_nr = dev.read_f32(&g_norm_out).unwrap();
        for b in 0..batch {
            for c in 0..n_cols {
                let row = &rows[(b * n_cols + c) * head_dim..(b * n_cols + c + 1) * head_dim];
                let ss: f32 = row.iter().map(|v| v * v).sum();
                let inv = 1.0 / (ss / head_dim as f32 + eng_eps).sqrt();
                for d in 0..head_dim {
                    let ref_v = row[d] * inv * lnorm[c * head_dim + d] * valid[b * n_cols + c];
                    assert!(
                        (got_nr[(b * n_cols + c) * head_dim + d] - ref_v).abs() < 1e-5,
                        "engram_norm_rows"
                    );
                }
            }
        }

        let streams: Vec<f32> = (0..batch * hc * h)
            .map(|i| ((i as f32) * 0.07).cos())
            .collect();
        let kv: Vec<f32> = (0..batch * (hc + 1) * h)
            .map(|i| ((i as f32) * 0.09).sin())
            .collect();
        let kv_bias: Vec<f32> = (0..(hc + 1) * h)
            .map(|i| ((i as f32) * 0.02).sin())
            .collect();
        let egate: Vec<f32> = (0..hc * h).map(|i| ((i as f32) * 0.05).cos()).collect();
        let pre_gamma: Vec<f32> = (0..h).map(|i| 0.8 + (i as f32) * 0.005).collect();
        let hc_scale: Vec<f32> = (0..hc * h).map(|i| ((i as f32) * 0.03).sin()).collect();
        let mut g_str = dev.create_f32(&streams);
        hyperconn::hy4_engram_gate_delta_add(
            &dev,
            &mut g_str,
            &dev.create_f32(&kv),
            &dev.create_f32(&kv_bias),
            &dev.create_f32(&egate),
            &dev.create_f32(&pre_gamma),
            &dev.create_f32(&hc_scale),
            &g_valid,
            batch,
            hc,
            h,
            n_cols,
        );
        let got_str = dev.read_f32(&g_str).unwrap();
        let inv_sh = 1.0 / (h as f32).sqrt();
        for b in 0..batch {
            let any_v: f32 = valid[b * n_cols..(b + 1) * n_cols].iter().sum();
            let vb: Vec<f32> = (0..h)
                .map(|d| kv[b * (hc + 1) * h + hc * h + d] + kv_bias[hc * h + d])
                .collect();
            let vss: f32 = vb.iter().map(|v| v * v).sum();
            let vinv = 1.0 / (vss / h as f32 + eng_eps).sqrt();
            for s in 0..hc {
                let x = &streams[(b * hc + s) * h..(b * hc + s + 1) * h];
                let xss: f32 = x.iter().map(|v| v * v).sum();
                let xinv = 1.0 / (xss / h as f32 + eng_eps).sqrt();
                let k: Vec<f32> = (0..h)
                    .map(|d| kv[b * (hc + 1) * h + s * h + d] + kv_bias[s * h + d])
                    .collect();
                let kss: f32 = k.iter().map(|v| v * v).sum();
                let kinv = 1.0 / (kss / h as f32 + eng_eps).sqrt();
                let dot: f32 = (0..h)
                    .map(|d| (x[d] * xinv) * (k[d] * kinv) * egate[s * h + d])
                    .sum::<f32>()
                    * inv_sh;
                let mag = dot.abs().max(1e-6).sqrt();
                let g = 1.0 / (1.0 + (-(mag * if dot < 0.0 { -1.0 } else { 1.0 })).exp());
                for d in 0..h {
                    let sig = vb[d] * vinv * pre_gamma[d];
                    let delta = if any_v > 0.0 {
                        sig * (g + hc_scale[s * h + d])
                    } else {
                        0.0
                    };
                    assert!(
                        (got_str[(b * hc + s) * h + d] - (x[d] + delta)).abs() < 1e-4,
                        "engram_gate_delta b={b} s={s} d={d}"
                    );
                }
            }
        }
    }

    // 3. hy4_kpool_finalize + hy4_lightning_score_pools + hy4_select_topk_blocks
    {
        let kp = 4usize;
        let idx_dim = 64usize;
        let rot_dim = 32usize;
        let rope_off = 32usize;
        let theta = 10000.0f32;
        let n_pools = 3usize;
        let raw_toks = n_pools * kp + 2usize; // 14 tokens -> tail is [12, 13]
        let ik_raw: Vec<f32> = (0..raw_toks * 2 * idx_dim)
            .map(|i| ((i as f32) * 0.11).sin())
            .collect();
        let ape: Vec<f32> = (0..kp * idx_dim)
            .map(|i| ((i as f32) * 0.07).cos() * 0.5)
            .collect();
        let norm_w: Vec<f32> = (0..idx_dim).map(|i| 0.75 + (i as f32) * 0.01).collect();
        let g_raw = dev.create_f32(&ik_raw);
        let g_ape = dev.create_f32(&ape);
        let g_nw = dev.create_f32(&norm_w);
        let g_pool = dev.empty_f32(n_pools * idx_dim);
        indexer::hy4_kpool_finalize(
            &dev, &g_raw, &g_ape, &g_nw, &g_pool, 0, n_pools, kp, idx_dim, rot_dim, rope_off,
            theta, eps, false,
        );
        let got_pool = dev.read_f32(&g_pool).unwrap();
        let mut ref_pool = vec![0.0f32; n_pools * idx_dim];
        for p in 0..n_pools {
            let mut tmp = vec![0.0f32; idx_dim];
            for d in 0..idx_dim {
                let mut exps = Vec::with_capacity(kp);
                let mut mx = f32::NEG_INFINITY;
                for m in 0..kp {
                    let lg =
                        ik_raw[(p * kp + m) * 2 * idx_dim + idx_dim + d] + ape[m * idx_dim + d];
                    mx = mx.max(lg);
                    exps.push(lg);
                }
                let mut s_ex = 0.0f32;
                let mut w_v = 0.0f32;
                for m in 0..kp {
                    let e = (exps[m] - mx).exp();
                    s_ex += e;
                    w_v += e * ik_raw[(p * kp + m) * 2 * idx_dim + d];
                }
                tmp[d] = w_v / s_ex;
            }
            let ss: f32 = tmp.iter().map(|v| v * v).sum();
            let inv = 1.0 / (ss / idx_dim as f32 + eps).sqrt();
            for d in 0..idx_dim {
                tmp[d] = tmp[d] * inv * norm_w[d];
            }
            let pos = (p * kp) as f32;
            for pair in 0..(rot_dim / 2) {
                let freq = theta.powf(-2.0 * pair as f32 / rot_dim as f32);
                let ang = pos * freq;
                let (sa, ca) = ang.sin_cos();
                let d0 = rope_off + 2 * pair;
                let d1 = d0 + 1;
                let v0 = tmp[d0];
                let v1 = tmp[d1];
                tmp[d0] = v0 * ca - v1 * sa;
                tmp[d1] = v0 * sa + v1 * ca;
            }
            ref_pool[p * idx_dim..(p + 1) * idx_dim].copy_from_slice(&tmp);
        }
        assert!(
            max_abs_diff(&got_pool, &ref_pool) < 1e-4,
            "hy4_kpool_finalize diff"
        );

        // Score + TopK selection with tail_at_my_pool=true for pos_start=12, batch=2 (pos 12 and 13)
        let batch = 2usize;
        let n_ih = 4usize;
        let iq: Vec<f32> = (0..batch * n_ih * idx_dim)
            .map(|i| ((i as f32) * 0.17).sin())
            .collect();
        let iw: Vec<f32> = vec![0.4f32; batch * n_ih];
        let g_sc = dev.empty_f32(batch * n_pools);
        indexer::hy4_lightning_score_pools(
            &dev,
            &dev.create_f32(&iq),
            &g_pool,
            &dev.create_f32(&iw),
            &g_sc,
            batch,
            12,
            n_ih,
            idx_dim,
            n_pools,
            kp,
        );
        let max_sel = 2 * kp + kp;
        let g_spos = dev.empty_u32(batch * max_sel);
        let g_scnt = dev.empty_u32(batch);
        indexer::hy4_select_topk_blocks(
            &dev, &g_sc, &g_spos, &g_scnt, batch, 12, n_pools, 2, kp, max_sel,
        );
        let cnts = dev.read_u32(&g_scnt).unwrap();
        let spos = dev.read_u32(&g_spos).unwrap();
        assert_eq!(cnts[0], 9); // 2*4 + 1 (pos 12 tail)
        assert_eq!(cnts[1], 10); // 2*4 + 2 (pos 12..=13 tail)
        assert_eq!(spos[max_sel + 8..max_sel + 10], [12u32, 13u32]);
    }

    // 4. flash_attention_mla_absorbed + sparse_flash_attention_mla_absorbed (576->512 GQA4 Split-KV & generic)
    {
        let nh = 8usize;
        let kd = 576usize;
        let vd = 512usize;
        let seq_len = 96usize;
        let q: Vec<f32> = (0..nh * kd)
            .map(|i| ((i as f32) * 0.023).sin() * 0.3)
            .collect();
        let k: Vec<f32> = (0..seq_len * kd)
            .map(|i| ((i as f32) * 0.019).cos() * 0.3)
            .collect();
        let sinks: Vec<f32> = (0..nh).map(|i| (i as f32) * 0.05 - 0.1).collect();
        let bt: Vec<u32> = (0..(seq_len / 16) as u32).collect();
        let k_f16: Vec<u32> = k
            .as_chunks::<2>()
            .0
            .iter()
            .map(|c| {
                (half::f16::from_f32(c[0]).to_bits() as u32)
                    | ((half::f16::from_f32(c[1]).to_bits() as u32) << 16)
            })
            .collect();
        let g_q = dev.create_f32(&q);
        let g_bt = dev.create_u32(&bt);
        let g_k = dev.create_u32(&k_f16);
        let g_sinks = dev.create_f32(&sinks);
        let g_split = dev.empty_f32(nh * 16 * (vd + 2));
        let g_out = dev.empty_f32(nh * vd);
        let scale = 1.0 / (256.0f32).sqrt();
        attention::flash_attention_mla_absorbed(
            &dev,
            &g_q,
            &g_bt,
            &g_k,
            &g_out,
            Some(&g_split),
            seq_len - 1,
            1,
            nh,
            kd,
            vd,
            16,
            kd / 2,
            false,
            attention::AttnConfig {
                scale,
                window_size: 0,
                sinks: Some(&g_sinks),
            },
        );
        let got = dev.read_f32(&g_out).unwrap();
        for h in 0..nh {
            let qh = &q[h * kd..(h + 1) * kd];
            let mut mx = sinks[h];
            let mut scores = Vec::with_capacity(seq_len);
            for t in 0..seq_len {
                let s: f32 = qh
                    .iter()
                    .zip(&k[t * kd..(t + 1) * kd])
                    .map(|(a, b)| a * b)
                    .sum::<f32>()
                    * scale;
                mx = mx.max(s);
                scores.push(s);
            }
            let mut l = (sinks[h] - mx).exp();
            let mut acc = vec![0.0f32; vd];
            for t in 0..seq_len {
                let p = (scores[t] - mx).exp();
                l += p;
                for d in 0..vd {
                    acc[d] += p * k[t * kd + d];
                }
            }
            for d in 0..vd {
                let ref_v = acc[d] / l;
                assert!(
                    (got[h * vd + d] - ref_v).abs() < 2e-3,
                    "mla_576 dense h={h} d={d}"
                );
            }
        }

        // 4b. GQA4 direct_out prefill path (batch = 6) dense + sparse
        let batch_pf = 6usize;
        let q_pf: Vec<f32> = (0..batch_pf * nh * kd)
            .map(|i| ((i as f32) * 0.017).sin() * 0.25)
            .collect();
        let g_q_pf = dev.create_f32(&q_pf);
        let g_out_pf = dev.empty_f32(batch_pf * nh * vd);
        attention::flash_attention_mla_absorbed(
            &dev,
            &g_q_pf,
            &g_bt,
            &g_k,
            &g_out_pf,
            None,
            seq_len - batch_pf,
            batch_pf,
            nh,
            kd,
            vd,
            16,
            kd / 2,
            false,
            attention::AttnConfig {
                scale,
                window_size: 0,
                sinks: Some(&g_sinks),
            },
        );
        let got_pf = dev.read_f32(&g_out_pf).unwrap();
        for t in 0..batch_pf {
            let pq = seq_len - batch_pf + t;
            for h in 0..nh {
                let qh = &q_pf[(t * nh + h) * kd..(t * nh + h + 1) * kd];
                let mut mx = sinks[h];
                let mut scores = Vec::with_capacity(pq + 1);
                for kv_t in 0..=pq {
                    let s: f32 = qh
                        .iter()
                        .zip(&k[kv_t * kd..(kv_t + 1) * kd])
                        .map(|(a, b)| a * b)
                        .sum::<f32>()
                        * scale;
                    mx = mx.max(s);
                    scores.push(s);
                }
                let mut l = (sinks[h] - mx).exp();
                let mut acc = vec![0.0f32; vd];
                for kv_t in 0..=pq {
                    let p = (scores[kv_t] - mx).exp();
                    l += p;
                    for d in 0..vd {
                        acc[d] += p * k[kv_t * kd + d];
                    }
                }
                for d in (0..vd).step_by(31) {
                    let ref_v = acc[d] / l;
                    assert!(
                        (got_pf[(t * nh + h) * vd + d] - ref_v).abs() < 2e-3,
                        "mla_576 prefill direct_out t={t} h={h} d={d}"
                    );
                }
            }
        }
    }

    // 5. batched_head_gemv_q8_0 (batch=1 multi-row f32 & batch=10 tile8)
    {
        let nh = 4usize;
        let rph = 19usize;
        let cph = 192usize;
        let total_rows = nh * rph;
        let wf: Vec<f32> = (0..total_rows * cph)
            .map(|i| (((i * 19 + 7) % 73) as f32 - 36.0) * 0.025)
            .collect();
        let mut raw = Vec::new();
        let mut w_deq = vec![0.0f32; total_rows * cph];
        for r in 0..total_rows {
            let rb = quantize_q8_0_row(&wf[r * cph..(r + 1) * cph]).unwrap();
            dequantize_row(DType::Q8_0, &rb, &mut w_deq[r * cph..(r + 1) * cph]).unwrap();
            raw.extend_from_slice(&rb);
        }
        let rep = repack_q8_0(&raw, total_rows, cph).unwrap();
        let g_qs = dev.create_u32(&rep.qs);
        let g_sc = dev.create_u32(&rep.scales);
        for batch in [1usize, 10usize] {
            let x: Vec<f32> = (0..batch * nh * cph)
                .map(|i| (((i * 29 + 3) % 61) as f32 - 30.0) * 0.03)
                .collect();
            let gx = dev.create_f32(&x);
            let g_xq = dev.empty_u32((batch * nh * (cph / 4)).next_multiple_of(4));
            let g_xs = dev.empty_f32(batch * nh * (cph / 32));
            let gout = dev.empty_f32(batch * nh * rph);
            gemv::batched_head_gemv_q8_0(
                &dev,
                &g_qs,
                &g_sc,
                &gx,
                &g_xq,
                &g_xs,
                &gout,
                batch,
                nh,
                rph,
                cph,
                rph,
                cph / 4,
                rep.scales_per_row_u32,
            );
            let got = dev.read_f32(&gout).unwrap();
            for t in 0..batch {
                for h in 0..nh {
                    for r in 0..rph {
                        let wr = &w_deq[(h * rph + r) * cph..(h * rph + r + 1) * cph];
                        let xr = &x[(t * nh + h) * cph..(t * nh + h + 1) * cph];
                        let exp: f32 = wr.iter().zip(xr).map(|(a, b)| a * b).sum();
                        let diff = (got[(t * nh + h) * rph + r] - exp).abs();
                        let tol = if batch == 1 { 1e-3 } else { 5e-2 };
                        assert!(
                            diff < tol,
                            "batched_head_gemv b={batch} t={t} h={h} r={r} diff={diff}"
                        );
                    }
                }
            }
        }
    }

    // 6. GgmlRaw Q4_K / Q6_K vectorized decode + split-slot Stage 2 + 8-token grouped prefill
    {
        let h = 512usize;
        let d_ff = 512usize;
        let n_exp = 32usize;
        let k_used = 16usize;
        let clamp_limit = 10.0f32;
        let bytes_to_u32 = |b: &[u8]| -> Vec<u32> {
            b.chunks(4)
                .map(|c| {
                    let mut a = [0u8; 4];
                    a[..c.len()].copy_from_slice(c);
                    u32::from_le_bytes(a)
                })
                .collect()
        };
        let mut g_bytes = Vec::new();
        let mut u_bytes = Vec::new();
        let mut g_deq = vec![0.0f32; n_exp * d_ff * h];
        let mut u_deq = vec![0.0f32; n_exp * d_ff * h];
        for r in 0..(n_exp * d_ff) {
            let vg: Vec<f32> = (0..h)
                .map(|c| ((((r * 13 + c * 7) % 89) as f32) - 44.0) * 0.015)
                .collect();
            let vu: Vec<f32> = (0..h)
                .map(|c| ((((r * 17 + c * 11) % 79) as f32) - 39.0) * 0.015)
                .collect();
            let rg = quantize_q4_k_row(&vg).unwrap();
            let ru = quantize_q4_k_row(&vu).unwrap();
            dequantize_row(DType::Q4_K, &rg, &mut g_deq[r * h..(r + 1) * h]).unwrap();
            dequantize_row(DType::Q4_K, &ru, &mut u_deq[r * h..(r + 1) * h]).unwrap();
            g_bytes.extend_from_slice(&rg);
            u_bytes.extend_from_slice(&ru);
        }
        // Build deterministic Q6_K down tensor (210B/block -> 420B/row, u32-aligned when blocks=2).
        let blk6 = DType::Q6_K.block_bytes();
        let d_blocks = d_ff / 256;
        let mut d_bytes = vec![0u8; n_exp * h * d_blocks * blk6];
        let d_scale_bits = f32_to_f16_bits(0.02);
        for ex in 0..n_exp {
            for row in 0..h {
                for b in 0..d_blocks {
                    let off = ((ex * h + row) * d_blocks + b) * blk6;
                    for i in 0..192 {
                        d_bytes[off + i] = ((ex * 31 + row * 7 + b * 19 + i * 3) & 0xFF) as u8;
                    }
                    for i in 0..16 {
                        let s = (((ex + row + b + i) % 13) as i8) - 6;
                        d_bytes[off + 192 + i] = s as u8;
                    }
                    d_bytes[off + 208..off + 210].copy_from_slice(&d_scale_bits.to_le_bytes());
                }
            }
        }
        let d_row_bytes = d_blocks * blk6;
        let mut d_deq = vec![0.0f32; n_exp * h * d_ff];
        for r in 0..(n_exp * h) {
            dequantize_row(
                DType::Q6_K,
                &d_bytes[r * d_row_bytes..(r + 1) * d_row_bytes],
                &mut d_deq[r * d_ff..(r + 1) * d_ff],
            )
            .unwrap();
        }

        let gg_raw = dev.create_u32(&bytes_to_u32(&g_bytes));
        let gu_raw = dev.create_u32(&bytes_to_u32(&u_bytes));
        let gd_raw = dev.create_u32(&bytes_to_u32(&d_bytes));

        for batch in [1usize, 12usize] {
            let x: Vec<f32> = (0..batch * h)
                .map(|i| (((i * 23 + 5) % 67) as f32 - 33.0) * 0.04)
                .collect();
            let mut top_idx = Vec::with_capacity(batch * k_used);
            let mut top_w = Vec::with_capacity(batch * k_used);
            for t in 0..batch {
                for s in 0..k_used {
                    top_idx.push(((t * 3 + s * 2) % n_exp) as u32);
                    top_w.push(0.05 + 0.01 * (s as f32));
                }
            }
            let gx = dev.create_f32(&x);
            let gti = dev.create_u32(&top_idx);
            let gtw = dev.create_f32(&top_w);
            let gout = dev.empty_f32(batch * h);

            if batch == 1 {
                let gact = dev.empty_f32(batch * k_used * d_ff);
                let gslot = dev.empty_f32(batch * k_used * h);
                moe::moe_stage1_ggml_raw_clamped(
                    &dev,
                    &gg_raw,
                    DType::Q4_K,
                    &gu_raw,
                    DType::Q4_K,
                    &gx,
                    &gti,
                    &gact,
                    batch,
                    h,
                    d_ff,
                    k_used,
                    clamp_limit,
                );
                moe::moe_stage2_ggml_raw_with_scratch(
                    &dev,
                    &gd_raw,
                    DType::Q6_K,
                    &gact,
                    &gti,
                    &gtw,
                    &gout,
                    Some(&gslot),
                    batch,
                    h,
                    d_ff,
                    k_used,
                );
            } else {
                let g_off = dev.empty_u32(n_exp + 1);
                let g_st = dev.empty_u32(batch * k_used);
                let g_sw = dev.empty_f32(batch * k_used);
                let g_sts = dev.empty_u32(batch * k_used);
                let g_act = dev.empty_f32(batch * k_used * d_ff);
                let g_go = dev.empty_f32(batch * k_used * h);
                moe::moe_forward_ggml_raw_grouped_clamped(
                    &dev,
                    &gg_raw,
                    DType::Q4_K,
                    &gu_raw,
                    DType::Q4_K,
                    &gd_raw,
                    DType::Q6_K,
                    &gx,
                    &gti,
                    &gtw,
                    &g_off,
                    &g_st,
                    &g_sw,
                    &g_sts,
                    &g_act,
                    &g_go,
                    &gout,
                    batch,
                    n_exp,
                    h,
                    d_ff,
                    k_used,
                    clamp_limit,
                );
            }

            let got = dev.read_f32(&gout).unwrap();
            for t in 0..batch {
                let xt = &x[t * h..(t + 1) * h];
                let mut exp = vec![0.0f32; h];
                for s in 0..k_used {
                    let ex = top_idx[t * k_used + s] as usize;
                    let w = top_w[t * k_used + s];
                    let mut act = vec![0.0f32; d_ff];
                    for r in 0..d_ff {
                        let gr: f32 = g_deq[(ex * d_ff + r) * h..(ex * d_ff + r + 1) * h]
                            .iter()
                            .zip(xt)
                            .map(|(a, b)| a * b)
                            .sum();
                        let ur: f32 = u_deq[(ex * d_ff + r) * h..(ex * d_ff + r + 1) * h]
                            .iter()
                            .zip(xt)
                            .map(|(a, b)| a * b)
                            .sum();
                        let gv = gr.min(clamp_limit);
                        let uv = ur.clamp(-clamp_limit, clamp_limit);
                        act[r] = (gv / (1.0 + (-gv).exp())) * uv;
                    }
                    for r in 0..h {
                        let dr: f32 = d_deq[(ex * h + r) * d_ff..(ex * h + r + 1) * d_ff]
                            .iter()
                            .zip(&act)
                            .map(|(a, b)| a * b)
                            .sum();
                        exp[r] += w * dr;
                    }
                }
                let diff = max_abs_diff(&got[t * h..(t + 1) * h], &exp);
                assert!(diff < 2e-3, "ggml_raw moe b={batch} t={t} diff={diff}");
            }
        }
    }

    // 8. Offset RoPE on wide latent head_dim = 576 (> 512) with rope_offset = 512, rot_dim = 64.
    {
        let batch = 2usize;
        let abs_dim = 576usize;
        let kv_lora = 512usize;
        let rot_dim = 64usize;
        let theta = 1_000_000.0f32;
        let pos_start = 7usize;
        let inp: Vec<f32> = (0..batch * abs_dim)
            .map(|i| ((i as f32) * 0.19).sin())
            .collect();
        let buf = dev.create_f32(&inp);
        rope::rope_apply_inplace(
            &dev,
            &buf,
            pos_start,
            batch,
            1,
            abs_dim,
            rope::RopeConfig {
                rope_offset: kv_lora,
                ..rope::RopeConfig::standard(rot_dim, theta, false)
            },
        );
        let got = dev.read_f32(&buf).unwrap();
        for t in 0..batch {
            let row_in = &inp[t * abs_dim..(t + 1) * abs_dim];
            let row_got = &got[t * abs_dim..(t + 1) * abs_dim];
            for d in 0..kv_lora {
                assert!(
                    (row_got[d] - row_in[d]).abs() < 1e-6,
                    "wide rope nope prefix corrupted at t={t} d={d}"
                );
            }
            let pos = (pos_start + t) as f32;
            for p in 0..(rot_dim / 2) {
                let freq = theta.powf(-2.0 * (p as f32) / (rot_dim as f32));
                let angle = pos * freq;
                let (sin_a, cos_a) = angle.sin_cos();
                let d0 = kv_lora + p * 2;
                let d1 = d0 + 1;
                let r0 = row_in[d0] * cos_a - row_in[d1] * sin_a;
                let r1 = row_in[d1] * cos_a + row_in[d0] * sin_a;
                assert!(
                    (row_got[d0] - r0).abs() < 1e-4 && (row_got[d1] - r1).abs() < 1e-4,
                    "wide rope tail mismatch at t={t} p={p}"
                );
            }
        }
    }
}

#[test]
fn gpu_flash_attention_prefill_cmma8_matches_cpu_ref() {
    let dev = test_device();
    if dev.supports_cmma_f16_f32 || !dev.supports_cmma8_f16_f32 || dev.profile.plane_dim != 32 {
        return;
    }
    let batch = 16usize;
    let n_heads = 4usize;
    let n_kv_heads = 2usize;
    let head_dim = 64usize;
    let block_size = 16usize;
    let row_stride_u32 = head_dim / 2;

    let q: Vec<f32> = (0..batch * n_heads * head_dim)
        .map(|i| ((i as f32) * 0.13).sin() * 0.4)
        .collect();
    let k_f16: Vec<half::f16> = (0..batch * n_kv_heads * head_dim)
        .map(|i| half::f16::from_f32(((i as f32) * 0.07).cos() * 0.4))
        .collect();
    let v_f16: Vec<half::f16> = (0..batch * n_kv_heads * head_dim)
        .map(|i| half::f16::from_f32(((i as f32) * 0.11).sin() * 0.4))
        .collect();
    let pack_f16_u32 = |vals: &[half::f16]| -> Vec<u32> {
        vals.as_chunks::<2>()
            .0
            .iter()
            .map(|c| (c[0].to_bits() as u32) | ((c[1].to_bits() as u32) << 16))
            .collect()
    };
    let block_table: Vec<u32> = (0..batch.div_ceil(block_size) as u32).collect();
    let gq = dev.create_f32(&q);
    let gbt = dev.create_u32(&block_table);
    let gk = dev.create_u32(&pack_f16_u32(&k_f16));
    let gv = dev.create_u32(&pack_f16_u32(&v_f16));
    let gout = dev.empty_f32(batch * n_heads * head_dim);

    let scale = 1.0f32 / (head_dim as f32).sqrt();
    attention::flash_attention_ex(
        &dev,
        &gq,
        &gbt,
        &gk,
        &gv,
        &gout,
        0,
        batch,
        n_heads,
        n_kv_heads,
        head_dim,
        block_size,
        row_stride_u32,
        false,
        attention::AttnConfig::standard(head_dim),
    );
    let got = dev.read_f32(&gout).unwrap();

    let mut exp = vec![0.0f32; batch * n_heads * head_dim];
    let gqa = n_heads / n_kv_heads;
    for b in 0..batch {
        for h in 0..n_heads {
            let kvh = h / gqa;
            let q_off = (b * n_heads + h) * head_dim;
            let mut scores = vec![0.0f32; b + 1];
            let mut max_s = f32::NEG_INFINITY;
            for (t, sc_out) in scores.iter_mut().enumerate() {
                let k_off = (t * n_kv_heads + kvh) * head_dim;
                let mut dot = 0.0f32;
                for d in 0..head_dim {
                    dot += q[q_off + d] * k_f16[k_off + d].to_f32();
                }
                let s = dot * scale;
                *sc_out = s;
                max_s = max_s.max(s);
            }
            let mut denom = 0.0f32;
            for s in &mut scores {
                *s = (*s - max_s).exp();
                denom += *s;
            }
            for d in 0..head_dim {
                let mut acc = 0.0f32;
                for (t, &p) in scores.iter().enumerate() {
                    let v_off = (t * n_kv_heads + kvh) * head_dim;
                    acc += p * v_f16[v_off + d].to_f32();
                }
                exp[q_off + d] = acc / denom;
            }
        }
    }
    let diff = max_abs_diff(&got, &exp);
    assert!(diff < 2e-2, "cmma8 flash attention diff={diff}");
}

#[test]
fn asymmetric_k4v3h_and_k4v2h_split_flash_attention_parity() {
    let dev = test_device();
    let (n_heads, n_kv_heads, hd) = (4usize, 2usize, 128usize);
    let block_size = 16usize;
    let kv_len = 40usize;
    let n_blocks = kv_len.div_ceil(block_size);
    let k_stride_u32 = 17usize;
    let scale = 1.0f32 / (hd as f32).sqrt();

    let q_vec: Vec<f32> = (0..n_heads * hd)
        .map(|i| ((i as f32) * 0.09).sin() * 0.5)
        .collect();
    let mut q_rot = q_vec.clone();
    dubu_core::fwht_blocks32(&mut q_rot).unwrap();
    let bt: Vec<u32> = (0..n_blocks as u32).collect();
    let g_qr = dev.create_f32(&q_rot);
    let g_bt = dev.create_u32(&bt);

    for is_v2 in [false, true] {
        let v_stride_u32 = if is_v2 { 9usize } else { 13usize };
        let mut k_raw = Vec::with_capacity(n_blocks * block_size * n_kv_heads * k_stride_u32);
        let mut v_raw = Vec::with_capacity(n_blocks * block_size * n_kv_heads * v_stride_u32);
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
                let kq = dubu_core::quantize_kv_q4_h_row(&kf).unwrap();
                let vq = if is_v2 {
                    dubu_core::quantize_kv_q2_h_row(&vf).unwrap()
                } else {
                    dubu_core::quantize_kv_q3_h_row(&vf).unwrap()
                };
                k_raw.extend_from_slice(&kq);
                v_raw.extend_from_slice(&vq);
                if pos < kv_len {
                    let base = (pos * n_kv_heads + kh) * hd;
                    dubu_core::dequantize_kv_q4_h_row(&kq, &mut k_rec[base..base + hd]).unwrap();
                    if is_v2 {
                        dubu_core::dequantize_kv_q2_h_row(&vq, &mut v_rec[base..base + hd])
                            .unwrap();
                    } else {
                        dubu_core::dequantize_kv_q3_h_row(&vq, &mut v_rec[base..base + hd])
                            .unwrap();
                    }
                }
            }
        }

        let g_kc = dev.create_u32(&k_raw);
        let g_vc = dev.create_u32(&v_raw);
        let n_splits = 4usize;
        let g_pout = dev.empty_f32(n_heads * n_splits * hd);
        let g_pml = dev.empty_f32(n_heads * n_splits * 2);
        let g_or = dev.empty_f32(n_heads * hd);
        let g_o = dev.empty_f32(n_heads * hd);
        if is_v2 {
            uma_quant_kernels::flash_attention_kv_k4v2h_split(
                &dev,
                &g_qr,
                &g_bt,
                &g_kc,
                &g_vc,
                &g_pout,
                &g_pml,
                &g_or,
                1,
                kv_len - 1,
                n_heads,
                n_kv_heads,
                hd,
                block_size,
                k_stride_u32,
                v_stride_u32,
                scale,
                n_splits,
            );
        } else {
            uma_quant_kernels::flash_attention_kv_k4v3h_split(
                &dev,
                &g_qr,
                &g_bt,
                &g_kc,
                &g_vc,
                &g_pout,
                &g_pml,
                &g_or,
                1,
                kv_len - 1,
                n_heads,
                n_kv_heads,
                hd,
                block_size,
                k_stride_u32,
                v_stride_u32,
                scale,
                n_splits,
            );
        }
        uma_quant_kernels::fwht_block32_shared(&dev, &g_or, &g_o, n_heads * hd);
        let gpu_fa = dev.read_f32(&g_o).unwrap();

        let mut cpu_fa = vec![0.0f32; n_heads * hd];
        for h in 0..n_heads {
            let kh = h / (n_heads / n_kv_heads);
            let mut scores = vec![0.0f32; kv_len];
            let mut mx = f32::NEG_INFINITY;
            for (pos, sc_slot) in scores.iter_mut().enumerate().take(kv_len) {
                let kb = (pos * n_kv_heads + kh) * hd;
                let dot: f32 = (0..hd).map(|d| q_vec[h * hd + d] * k_rec[kb + d]).sum();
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
            "k4v{}h split fa diff={}",
            if is_v2 { 2 } else { 3 },
            max_abs_diff(&gpu_fa, &cpu_fa)
        );
    }
}

#[test]
fn test_kv_k4v3h_k4v2h_roundtrip() {
    let dev = test_device();
    let (n_heads, n_kv_heads, hd) = (4usize, 2usize, 128usize);
    let block_size = 16usize;
    let k_stride_u32 = 17usize;
    let scale = 1.0f32 / (hd as f32).sqrt();
    let rcfg = rope::RopeConfig {
        rot_dim: hd,
        rope_offset: 0,
        theta: 10000.0,
        neox: true,
        inverse: false,
        custom_freqs: None,
        v_rms_norm: true,
        tie_k_v: false,
        write_kv: true,
    };

    for (v_bits, min_cos) in [(3u32, 0.975f32), (2u32, 0.90f32)] {
        let v_stride_u32 = if v_bits == 2 { 9usize } else { 13usize };
        let n_blocks = 1usize;
        let total_slots = n_blocks * block_size * n_kv_heads;
        let g_bt = dev.create_u32(&[0u32]);
        let g_kc = dev.empty_u32(total_slots * k_stride_u32);
        let g_vc = dev.empty_u32(total_slots * v_stride_u32);
        let g_po = dev.empty_f32(4 * n_heads * 4 * hd);
        let g_pm = dev.empty_f32(4 * n_heads * 4 * 2);

        let total_t = 5usize; // 4 prefill + 1 decode
        let q_all: Vec<f32> = (0..total_t * n_heads * hd)
            .map(|i| ((i as f32) * 1.37 + ((i * i) % 17) as f32 * 0.29).sin() * 0.8)
            .collect();
        let k_all: Vec<f32> = (0..total_t * n_kv_heads * hd)
            .map(|i| ((i as f32) * 1.53 + ((i * i) % 23) as f32 * 0.31).cos() * 0.7)
            .collect();
        let v_all: Vec<f32> = (0..total_t * n_kv_heads * hd)
            .map(|i| ((i as f32) * 1.73 + ((i * i) % 19) as f32 * 0.37).sin() * 0.6)
            .collect();

        // Write prefill batch=4 at pos=0 and decode batch=1 at pos=4 via fused_rope_fwht_kv_asym_write_ex
        let g_qp = dev.create_f32(&q_all[..4 * n_heads * hd]);
        let g_kp = dev.create_f32(&k_all[..4 * n_kv_heads * hd]);
        let g_vp = dev.create_f32(&v_all[..4 * n_kv_heads * hd]);
        rope::fused_rope_fwht_kv_asym_write_ex(
            &dev,
            &g_qp,
            &g_kp,
            &g_vp,
            None,
            None,
            &g_bt,
            &g_kc,
            &g_vc,
            0,
            4,
            n_heads,
            n_kv_heads,
            hd,
            block_size,
            k_stride_u32,
            v_stride_u32,
            1e-6,
            rcfg,
            v_bits,
        );

        let g_qd = dev.create_f32(&q_all[4 * n_heads * hd..]);
        let g_kd = dev.create_f32(&k_all[4 * n_kv_heads * hd..]);
        let g_vd = dev.create_f32(&v_all[4 * n_kv_heads * hd..]);
        rope::fused_rope_fwht_kv_asym_write_ex(
            &dev,
            &g_qd,
            &g_kd,
            &g_vd,
            None,
            None,
            &g_bt,
            &g_kc,
            &g_vc,
            4,
            1,
            n_heads,
            n_kv_heads,
            hd,
            block_size,
            k_stride_u32,
            v_stride_u32,
            1e-6,
            rcfg,
            v_bits,
        );

        // Compute exact unquantized F32 post-RoPE/post-V-RMSNorm vectors on CPU
        let rms_norm_unit = |src: &[f32]| -> Vec<f32> {
            let ss: f32 = src.iter().map(|x| x * x).sum::<f32>() / (src.len() as f32);
            let inv = 1.0f32 / (ss + 1e-6f32).sqrt();
            src.iter().map(|&x| x * inv).collect()
        };
        let mut q_rot_ref = vec![0.0f32; total_t * n_heads * hd];
        let mut k_ref = vec![0.0f32; total_t * n_kv_heads * hd];
        let mut v_ref = vec![0.0f32; total_t * n_kv_heads * hd];
        let half = hd / 2;
        for t in 0..total_t {
            for h in 0..n_heads {
                let s = &q_all[(t * n_heads + h) * hd..(t * n_heads + h + 1) * hd];
                let d = &mut q_rot_ref[(t * n_heads + h) * hd..(t * n_heads + h + 1) * hd];
                for p in 0..half {
                    let ang = (t as f32) / 10000.0f32.powf((2 * p) as f32 / (hd as f32));
                    let (sa, ca) = ang.sin_cos();
                    d[p] = s[p] * ca - s[p + half] * sa;
                    d[p + half] = s[p + half] * ca + s[p] * sa;
                }
            }
            for kh in 0..n_kv_heads {
                let ks = &k_all[(t * n_kv_heads + kh) * hd..(t * n_kv_heads + kh + 1) * hd];
                let kd = &mut k_ref[(t * n_kv_heads + kh) * hd..(t * n_kv_heads + kh + 1) * hd];
                for p in 0..half {
                    let ang = (t as f32) / 10000.0f32.powf((2 * p) as f32 / (hd as f32));
                    let (sa, ca) = ang.sin_cos();
                    kd[p] = ks[p] * ca - ks[p + half] * sa;
                    kd[p + half] = ks[p + half] * ca + ks[p] * sa;
                }
                let vs = &v_all[(t * n_kv_heads + kh) * hd..(t * n_kv_heads + kh + 1) * hd];
                let vn = rms_norm_unit(vs);
                v_ref[(t * n_kv_heads + kh) * hd..(t * n_kv_heads + kh + 1) * hd]
                    .copy_from_slice(&vn);
            }
        }

        let cos_sim = |a: &[f32], b: &[f32]| -> f32 {
            let mut dot = 0.0f64;
            let mut na = 0.0f64;
            let mut nb = 0.0f64;
            for (&x, &y) in a.iter().zip(b.iter()) {
                dot += (x as f64) * (y as f64);
                na += (x as f64) * (x as f64);
                nb += (y as f64) * (y as f64);
            }
            (dot / (na.sqrt() * nb.sqrt() + 1e-12)) as f32
        };

        // Verify GPU-written KV cache decodes via dubu_core CPU helpers and matches quantized attention
        let kc_host = dev.read_u32(&g_kc).unwrap();
        let vc_host = dev.read_u32(&g_vc).unwrap();
        let mut k_dec_host = vec![0.0f32; total_t * n_kv_heads * hd];
        let mut v_dec_host = vec![0.0f32; total_t * n_kv_heads * hd];
        for pos in 0..total_t {
            for kh in 0..n_kv_heads {
                let slot_head = pos * n_kv_heads + kh;
                let ks = &kc_host[slot_head * k_stride_u32..(slot_head + 1) * k_stride_u32];
                let vs = &vc_host[slot_head * v_stride_u32..(slot_head + 1) * v_stride_u32];
                let base = slot_head * hd;
                dubu_core::dequantize_kv_q4_h_row(ks, &mut k_dec_host[base..base + hd]).unwrap();
                if v_bits == 2 {
                    dubu_core::dequantize_kv_q2_h_row(vs, &mut v_dec_host[base..base + hd])
                        .unwrap();
                } else {
                    dubu_core::dequantize_kv_q3_h_row(vs, &mut v_dec_host[base..base + hd])
                        .unwrap();
                }
            }
        }

        for win_size in [0usize, 4usize] {
            // Verify both decode (batch=1 at pos=4) and prefill (batch=4 at pos=0)
            let g_out_d_rot = dev.empty_f32(n_heads * hd);
            let g_out_d = dev.empty_f32(n_heads * hd);
            if v_bits == 3 {
                uma_quant_kernels::flash_attention_kv_k4v3h_ex(
                    &dev,
                    &g_qd,
                    &g_bt,
                    &g_kc,
                    &g_vc,
                    &g_out_d_rot,
                    Some(&g_po),
                    Some(&g_pm),
                    1,
                    4,
                    n_heads,
                    n_kv_heads,
                    hd,
                    block_size,
                    k_stride_u32,
                    v_stride_u32,
                    scale,
                    win_size,
                );
            } else {
                uma_quant_kernels::flash_attention_kv_k4v2h_ex(
                    &dev,
                    &g_qd,
                    &g_bt,
                    &g_kc,
                    &g_vc,
                    &g_out_d_rot,
                    Some(&g_po),
                    Some(&g_pm),
                    1,
                    4,
                    n_heads,
                    n_kv_heads,
                    hd,
                    block_size,
                    k_stride_u32,
                    v_stride_u32,
                    scale,
                    win_size,
                );
            }
            uma_quant_kernels::fwht_rows_block32(&dev, &g_out_d_rot, &g_out_d, n_heads * hd);
            let gpu_dec = dev.read_f32(&g_out_d).unwrap();

            let mut cpu_dec = vec![0.0f32; n_heads * hd];
            let mut cpu_dec_q = vec![0.0f32; n_heads * hd];
            let min_pos = if win_size > 0 {
                usize::saturating_sub(4usize, win_size - 1)
            } else {
                0
            };
            for h in 0..n_heads {
                let kh = h / (n_heads / n_kv_heads);
                let mut scores = Vec::new();
                let mut scores_q = Vec::new();
                let mut mx = f32::NEG_INFINITY;
                let mut mx_q = f32::NEG_INFINITY;
                for pos in min_pos..=4 {
                    let kb = (pos * n_kv_heads + kh) * hd;
                    let qb = (4 * n_heads + h) * hd;
                    let dot: f32 = (0..hd).map(|d| q_rot_ref[qb + d] * k_ref[kb + d]).sum();
                    let s = dot * scale;
                    scores.push((pos, s));
                    mx = mx.max(s);
                    let dot_q: f32 = (0..hd)
                        .map(|d| q_rot_ref[qb + d] * k_dec_host[kb + d])
                        .sum();
                    let sq = dot_q * scale;
                    scores_q.push((pos, sq));
                    mx_q = mx_q.max(sq);
                }
                let sum: f32 = scores.iter().map(|(_, s)| (s - mx).exp()).sum();
                for (pos, s) in scores {
                    let p = (s - mx).exp() / sum;
                    let vb = (pos * n_kv_heads + kh) * hd;
                    for d in 0..hd {
                        cpu_dec[h * hd + d] += p * v_ref[vb + d];
                    }
                }
                let sum_q: f32 = scores_q.iter().map(|(_, s)| (s - mx_q).exp()).sum();
                for (pos, s) in scores_q {
                    let p = (s - mx_q).exp() / sum_q;
                    let vb = (pos * n_kv_heads + kh) * hd;
                    for d in 0..hd {
                        cpu_dec_q[h * hd + d] += p * v_dec_host[vb + d];
                    }
                }
            }
            let cd = cos_sim(&gpu_dec, &cpu_dec);
            assert!(
                cd >= min_cos,
                "k4v{v_bits}h decode roundtrip win={win_size} cos={cd} < {min_cos}"
            );
            let dec_q_diff = max_abs_diff(&gpu_dec, &cpu_dec_q);
            assert!(
                dec_q_diff < 1e-3,
                "k4v{v_bits}h decode exact parity win={win_size} diff={dec_q_diff}"
            );

            // Prefill batch=4 at pos=0 (fresh causal pass using g_qp from fused_rope)
            let g_out_p_rot = dev.empty_f32(4 * n_heads * hd);
            let g_out_p = dev.empty_f32(4 * n_heads * hd);
            if v_bits == 3 {
                uma_quant_kernels::flash_attention_kv_k4v3h_ex(
                    &dev,
                    &g_qp,
                    &g_bt,
                    &g_kc,
                    &g_vc,
                    &g_out_p_rot,
                    Some(&g_po),
                    Some(&g_pm),
                    4,
                    0,
                    n_heads,
                    n_kv_heads,
                    hd,
                    block_size,
                    k_stride_u32,
                    v_stride_u32,
                    scale,
                    win_size,
                );
            } else {
                uma_quant_kernels::flash_attention_kv_k4v2h_ex(
                    &dev,
                    &g_qp,
                    &g_bt,
                    &g_kc,
                    &g_vc,
                    &g_out_p_rot,
                    Some(&g_po),
                    Some(&g_pm),
                    4,
                    0,
                    n_heads,
                    n_kv_heads,
                    hd,
                    block_size,
                    k_stride_u32,
                    v_stride_u32,
                    scale,
                    win_size,
                );
            }
            uma_quant_kernels::fwht_rows_block32(&dev, &g_out_p_rot, &g_out_p, 4 * n_heads * hd);
            let gpu_pre = dev.read_f32(&g_out_p).unwrap();

            let mut cpu_pre = vec![0.0f32; 4 * n_heads * hd];
            for t in 0..4 {
                let p_min = if win_size > 0 {
                    usize::saturating_sub(t + 1, win_size)
                } else {
                    0
                };
                for h in 0..n_heads {
                    let kh = h / (n_heads / n_kv_heads);
                    let mut scores = Vec::new();
                    let mut mx = f32::NEG_INFINITY;
                    for pos in p_min..=t {
                        let kb = (pos * n_kv_heads + kh) * hd;
                        let qb = (t * n_heads + h) * hd;
                        let dot: f32 = (0..hd).map(|d| q_rot_ref[qb + d] * k_ref[kb + d]).sum();
                        let s = dot * scale;
                        scores.push((pos, s));
                        mx = mx.max(s);
                    }
                    let sum: f32 = scores.iter().map(|(_, s)| (s - mx).exp()).sum();
                    for (pos, s) in scores {
                        let p = (s - mx).exp() / sum;
                        let vb = (pos * n_kv_heads + kh) * hd;
                        for d in 0..hd {
                            cpu_pre[(t * n_heads + h) * hd + d] += p * v_ref[vb + d];
                        }
                    }
                }
            }
            let cp = cos_sim(&gpu_pre, &cpu_pre);
            assert!(
                cp >= min_cos,
                "k4v{v_bits}h prefill roundtrip win={win_size} cos={cp} < {min_cos}"
            );
        }
    }
}

#[test]
fn csa2_and_tied_512_gqa2_match_cpu_ref() {
    let dev = test_device();
    if !dev.has_fixed_plane_dim(32) {
        return;
    }
    let n_heads = 8usize;
    let hd = 512usize;
    let bs = 16usize;
    let scale = (hd as f32).sqrt().recip();

    for &kv_q8 in &[false, true] {
        let row_stride_u32 = if kv_q8 { (hd / 32) * 9 } else { hd / 2 };
        for &(seq_len, n_comp, use_split) in &[(12usize, 4usize, false), (96usize, 8usize, true)] {
            let n_blks = seq_len.div_ceil(bs);
            let bt: Vec<u32> = (0..n_blks as u32).collect();
            let k_all: Vec<f32> = (0..seq_len * hd)
                .map(|i| ((i as f32) * 0.023).sin() * 0.4)
                .collect();
            let q: Vec<f32> = (0..n_heads * hd)
                .map(|i| ((i as f32) * 0.031).cos() * 0.5)
                .collect();
            let comp_kv: Vec<f32> = (0..n_comp * hd)
                .map(|i| ((i as f32) * 0.017).sin() * 0.35)
                .collect();
            let sel_ids: Vec<u32> = (0..n_comp as u32).rev().collect();
            let sel_cnt: Vec<u32> = vec![n_comp as u32];
            let sinks: Vec<f32> = (0..n_heads).map(|h| -1.5 + (h as f32) * 0.25).collect();

            let g_bt = dev.create_u32(&bt);
            let g_k_in = dev.create_f32(&k_all);
            let g_kc = dev.empty_u32(n_blks * bs * row_stride_u32);
            let g_vc = dev.empty_u32(n_blks * bs * row_stride_u32);
            rope::kv_write_only(
                &dev,
                &g_k_in,
                &g_k_in,
                &g_bt,
                &g_kc,
                &g_vc,
                0,
                seq_len,
                1,
                hd,
                bs,
                row_stride_u32,
                kv_q8,
            );
            let g_q = dev.create_f32(&q);
            let g_comp = dev.create_f32(&comp_kv);
            let g_sel_ids = dev.create_u32(&sel_ids);
            let g_sel_cnt = dev.create_u32(&sel_cnt);
            let g_sinks = dev.create_f32(&sinks);
            let g_out = dev.empty_f32(n_heads * hd);
            let g_split = dev.empty_f32(n_heads * 8 * (hd + 2));

            let cfg = attention::AttnConfig {
                scale,
                window_size: 0,
                sinks: Some(&g_sinks),
            };
            attention::csa2_flash_attention_with_split(
                &dev,
                &g_q,
                &g_bt,
                &g_kc,
                &g_comp,
                &g_sel_ids,
                &g_sel_cnt,
                &g_out,
                use_split.then_some(&g_split),
                seq_len - 1,
                1,
                n_heads,
                hd,
                bs,
                row_stride_u32,
                n_comp,
                kv_q8,
                cfg,
            );
            let got_csa2 = dev.read_f32(&g_out).unwrap();

            // Reference for CSA2 (local + compressed) and tied full-window (local only).
            let mut ref_csa2 = vec![0.0f32; n_heads * hd];
            let mut ref_tied = vec![0.0f32; n_heads * hd];
            for h in 0..n_heads {
                let qb = &q[h * hd..(h + 1) * hd];
                let mut scores_loc = Vec::with_capacity(seq_len);
                let mut m_loc = sinks[h];
                for t in 0..seq_len {
                    let kb = &k_all[t * hd..(t + 1) * hd];
                    let s: f32 = qb.iter().zip(kb).map(|(a, b)| a * b).sum::<f32>() * scale;
                    scores_loc.push(s);
                    m_loc = m_loc.max(s);
                }
                let mut l_loc = (sinks[h] - m_loc).exp();
                let mut acc_loc = vec![0.0f32; hd];
                for (t, &s) in scores_loc.iter().enumerate() {
                    let p = (s - m_loc).exp();
                    l_loc += p;
                    let kb = &k_all[t * hd..(t + 1) * hd];
                    for d in 0..hd {
                        acc_loc[d] += p * kb[d];
                    }
                }
                for d in 0..hd {
                    ref_tied[h * hd + d] = acc_loc[d] / l_loc;
                }

                let mut m_all = m_loc;
                let mut scores_c = Vec::with_capacity(n_comp);
                for &cid in &sel_ids {
                    let cb = &comp_kv[(cid as usize) * hd..(cid as usize + 1) * hd];
                    let s: f32 = qb.iter().zip(cb).map(|(a, b)| a * b).sum::<f32>() * scale;
                    scores_c.push(s);
                    m_all = m_all.max(s);
                }
                let mut l_all = (sinks[h] - m_all).exp();
                let mut acc_all = vec![0.0f32; hd];
                for (t, &s) in scores_loc.iter().enumerate() {
                    let p = (s - m_all).exp();
                    l_all += p;
                    let kb = &k_all[t * hd..(t + 1) * hd];
                    for d in 0..hd {
                        acc_all[d] += p * kb[d];
                    }
                }
                for (&cid, &s) in sel_ids.iter().zip(&scores_c) {
                    let p = (s - m_all).exp();
                    l_all += p;
                    let cb = &comp_kv[(cid as usize) * hd..(cid as usize + 1) * hd];
                    for d in 0..hd {
                        acc_all[d] += p * cb[d];
                    }
                }
                for d in 0..hd {
                    ref_csa2[h * hd + d] = acc_all[d] / l_all;
                }
            }

            let tol = if kv_q8 { 2e-2 } else { 2e-3 };
            let diff_csa2 = max_abs_diff(&got_csa2, &ref_csa2);
            assert!(
                diff_csa2 < tol,
                "csa2 gqa4 kv_q8={kv_q8} seq={seq_len} split={use_split} diff={diff_csa2} >= {tol}"
            );

            attention::tied_flash_attention_512_with_split(
                &dev,
                &g_q,
                &g_bt,
                &g_kc,
                &g_out,
                use_split.then_some(&g_split),
                seq_len - 1,
                n_heads,
                bs,
                row_stride_u32,
                kv_q8,
                cfg,
            );
            let got_tied = dev.read_f32(&g_out).unwrap();
            let diff_tied = max_abs_diff(&got_tied, &ref_tied);
            assert!(
                diff_tied < tol,
                "tied512 gqa4 kv_q8={kv_q8} seq={seq_len} split={use_split} diff={diff_tied} >= {tol}"
            );
        }
    }
}
