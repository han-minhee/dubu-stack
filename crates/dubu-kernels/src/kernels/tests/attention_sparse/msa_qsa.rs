use super::super::common::*;
use crate::kernels::*;
use dubu_core::core::{DType, dequantize_row, quantize_q8_0_row};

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
    quant::sparse_flash_attention_kv_q4h_split(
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
    let rep = dubu_core::core::repack_q8_0_bytes(&raw, rows, cols, true).unwrap();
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
        let ref_y = dubu_core::core::cpu_matvec_f32(&w_deq, &x, rows, cols, batch);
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
