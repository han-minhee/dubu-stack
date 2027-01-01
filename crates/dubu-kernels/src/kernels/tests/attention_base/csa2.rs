use super::super::common::*;
use crate::kernels::*;
use dubu_core::core::f32_to_f16_bits;

#[test]
fn gpu_csa2_select_topk_parity() {
    let dev = test_device();
    let cpu_ref = |scores: &[f32],
                   batch: usize,
                   n_comp_avail: usize,
                   k_sel: usize,
                   cand_bs: usize,
                   cand_topk: usize|
     -> (Vec<u32>, Vec<u32>) {
        let mut sel_ids = vec![0u32; batch * k_sel];
        let mut sel_cnts = vec![0u32; batch];
        let use_cand = cand_bs > 0 && cand_topk > 0 && n_comp_avail > cand_bs * cand_topk;
        for t in 0..batch {
            let row = &scores[t * n_comp_avail..(t + 1) * n_comp_avail];
            let picked = if use_cand {
                let n_macro = n_comp_avail.div_ceil(cand_bs);
                let mut macro_scores = Vec::with_capacity(n_macro);
                for b in 0..n_macro {
                    let lo = b * cand_bs;
                    let hi = ((b + 1) * cand_bs).min(n_comp_avail);
                    let mx = row[lo..hi]
                        .iter()
                        .copied()
                        .fold(f32::NEG_INFINITY, f32::max);
                    macro_scores.push(mx);
                }
                let top_macro =
                    indexer::select_top_k_indices(&macro_scores, cand_topk.min(n_macro));
                let mut filtered = vec![f32::NEG_INFINITY; n_comp_avail];
                for b in top_macro {
                    let lo = b * cand_bs;
                    let hi = ((b + 1) * cand_bs).min(n_comp_avail);
                    filtered[lo..hi].copy_from_slice(&row[lo..hi]);
                }
                indexer::select_top_k_indices(&filtered, k_sel)
            } else {
                indexer::select_top_k_indices(row, k_sel)
            };
            sel_cnts[t] = picked.len() as u32;
            for (j, c) in picked.into_iter().enumerate() {
                sel_ids[t * k_sel + j] = c as u32;
            }
        }
        (sel_ids, sel_cnts)
    };

    // 1) Direct mode (`use_cand == false`): includes masked -1e30 entries and tied values
    {
        let batch = 3usize;
        let n_comp_avail = 40usize;
        let k_sel = 7usize;
        let mut scores = vec![-1.0e30_f32; batch * n_comp_avail];
        for (i, slot) in scores.iter_mut().enumerate().take(30usize) {
            *slot = if i % 4 == 0 {
                1.25
            } else {
                (i as f32) * 0.1 - 1.5
            };
        }
        for i in 0..5usize {
            scores[n_comp_avail + i] = (i as f32) * 0.25;
        }
        for i in 0..n_comp_avail {
            scores[2 * n_comp_avail + i] = ((i * 7) as f32).sin();
        }
        let g_scores = dev.create_f32(&scores);
        let g_ids = dev.empty_u32(batch * k_sel);
        let g_cnt = dev.empty_u32(batch);
        indexer::csa2_select_topk(
            &dev,
            &g_scores,
            &g_ids,
            &g_cnt,
            batch,
            n_comp_avail,
            k_sel,
            0,
            0,
        );
        let got_ids = dev.read_u32(&g_ids).unwrap();
        let got_cnt = dev.read_u32(&g_cnt).unwrap();
        let (exp_ids, exp_cnt) = cpu_ref(&scores, batch, n_comp_avail, k_sel, 0, 0);
        assert_eq!(got_cnt, exp_cnt, "csa2_select_topk direct cnt mismatch");
        for t in 0..batch {
            let c = exp_cnt[t] as usize;
            assert_eq!(
                &got_ids[t * k_sel..t * k_sel + c],
                &exp_ids[t * k_sel..t * k_sel + c],
                "csa2_select_topk direct ids mismatch at token {t}"
            );
        }
    }

    // 2) Two-stage candidate block mode (`use_cand == true`)
    {
        let batch = 4usize;
        let n_comp_avail = 100usize;
        let cand_bs = 8usize;
        let cand_topk = 4usize;
        let k_sel = 12usize;
        let mut scores = vec![-1.0e30_f32; batch * n_comp_avail];
        for t in 0..batch {
            let valid = if t == 0 { 70 } else { n_comp_avail };
            for i in 0..valid {
                scores[t * n_comp_avail + i] = (((t * 53 + i * 17) as f32) * 0.21).sin() * 4.0;
            }
        }
        let g_scores = dev.create_f32(&scores);
        let g_ids = dev.empty_u32(batch * k_sel);
        let g_cnt = dev.empty_u32(batch);
        indexer::csa2_select_topk(
            &dev,
            &g_scores,
            &g_ids,
            &g_cnt,
            batch,
            n_comp_avail,
            k_sel,
            cand_bs,
            cand_topk,
        );
        let got_ids = dev.read_u32(&g_ids).unwrap();
        let got_cnt = dev.read_u32(&g_cnt).unwrap();
        let (exp_ids, exp_cnt) = cpu_ref(&scores, batch, n_comp_avail, k_sel, cand_bs, cand_topk);
        assert_eq!(got_cnt, exp_cnt, "csa2_select_topk cand cnt mismatch");
        for t in 0..batch {
            let c = exp_cnt[t] as usize;
            assert_eq!(
                &got_ids[t * k_sel..t * k_sel + c],
                &exp_ids[t * k_sel..t * k_sel + c],
                "csa2_select_topk cand ids mismatch at token {t}"
            );
        }
    }
}

#[test]
fn gpu_csa2_flash_attention_split_and_prefill_parity() {
    let dev = test_device();
    let bsize = 16usize;
    let max_kv_len = 208usize;
    let n_blocks = max_kv_len.div_ceil(bsize);
    let n_comp_pool = 96usize;
    let max_sel_comp = 48usize;
    let n_heads = 4usize;
    let bt_cpu: Vec<u32> = (0..n_blocks as u32).rev().collect();
    let gbt = dev.create_u32(&bt_cpu);

    let pack_k_cache = |k_src: &[f32], hd: usize, kv_q8: bool| -> (GpuBuffer, Vec<f32>, usize) {
        let stride_u32 = if kv_q8 { (hd / 32) * 9 } else { hd / 2 };
        let total_rows = n_blocks * bsize;
        let mut kc_u32 = vec![0u32; total_rows * stride_u32];
        let mut k_deq = vec![0.0f32; max_kv_len * hd];
        for t in 0..max_kv_len {
            let blk_idx = t / bsize;
            let slot = t % bsize;
            let phys_blk = bt_cpu[blk_idx] as usize;
            let rb = (phys_blk * bsize + slot) * stride_u32;
            let sb = t * hd;
            if kv_q8 {
                for sub in 0..(hd / 32) {
                    let dk = &k_src[sb + sub * 32..sb + (sub + 1) * 32];
                    let ak = dk.iter().fold(0.0f32, |a, &b| a.max(b.abs()));
                    let sk = ak / 127.0;
                    let sk_f16 = dubu_core::core::f16_bits_to_f32(f32_to_f16_bits(sk));
                    kc_u32[rb + sub * 9] = f32_to_f16_bits(sk) as u32;
                    let ik = if ak > 0.0 { 127.0 / ak } else { 0.0 };
                    for w in 0..8 {
                        let mut pk = 0u32;
                        for bi in 0..4 {
                            let qk =
                                (dk[w * 4 + bi] * ik).round().clamp(-127.0, 127.0) as i32 as i8;
                            pk |= ((qk as u8) as u32) << (bi * 8);
                            k_deq[sb + sub * 32 + w * 4 + bi] = (qk as f32) * sk_f16;
                        }
                        kc_u32[rb + sub * 9 + 1 + w] = pk;
                    }
                }
            } else {
                for w in 0..(hd / 2) {
                    let b0 = f32_to_f16_bits(k_src[sb + w * 2]);
                    let b1 = f32_to_f16_bits(k_src[sb + w * 2 + 1]);
                    kc_u32[rb + w] = (b0 as u32) | ((b1 as u32) << 16);
                    k_deq[sb + w * 2] = dubu_core::core::f16_bits_to_f32(b0);
                    k_deq[sb + w * 2 + 1] = dubu_core::core::f16_bits_to_f32(b1);
                }
            }
        }
        (dev.create_u32(&kc_u32), k_deq, stride_u32)
    };

    for &hd in &[128usize, 256, 512] {
        let k_src: Vec<f32> = (0..max_kv_len * hd)
            .map(|i| ((i as f32) * 0.017).cos() * 0.4)
            .collect();
        let comp_kv: Vec<f32> = (0..n_comp_pool * hd)
            .map(|i| ((i as f32) * 0.023).sin() * 0.4)
            .collect();
        let g_comp = dev.create_f32(&comp_kv);
        let sinks_vec: Vec<f32> = (0..n_heads).map(|h| -0.4 + (h as f32) * 0.2).collect();
        let g_sinks = dev.create_f32(&sinks_vec);
        let g_split = dev.empty_f32(32 * n_heads * (hd + 2));
        let scale = 1.0f32 / (hd as f32).sqrt();
        let window_size = 144usize;

        for &kv_q8 in &[false, true] {
            let (g_kc, k_deq, stride_u32) = pack_k_cache(&k_src, hd, kv_q8);
            let tol = if kv_q8 { 2e-2 } else { 5e-3 };

            for &(batch, pos_start, with_sinks) in &[
                (1usize, 180usize, false),
                (1usize, 180usize, true),
                (8usize, 160usize, false),
                (8usize, 160usize, true),
            ] {
                let q: Vec<f32> = (0..batch * n_heads * hd)
                    .map(|i| ((i as f32) * 0.031).sin() * 0.6)
                    .collect();
                let mut sel_ids = vec![0u32; batch * max_sel_comp];
                let mut sel_cnts = vec![0u32; batch];
                for b in 0..batch {
                    let cnt = (32 + b * 2).min(max_sel_comp);
                    sel_cnts[b] = cnt as u32;
                    for j in 0..cnt {
                        sel_ids[b * max_sel_comp + j] = ((j * 2 + b) % n_comp_pool) as u32;
                    }
                }
                let g_q = dev.create_f32(&q);
                let g_ids = dev.create_u32(&sel_ids);
                let g_cnts = dev.create_u32(&sel_cnts);
                let g_out = dev.empty_f32(batch * n_heads * hd);
                attention::csa2_flash_attention_with_split(
                    &dev,
                    &g_q,
                    &gbt,
                    &g_kc,
                    &g_comp,
                    &g_ids,
                    &g_cnts,
                    &g_out,
                    if batch == 1 { Some(&g_split) } else { None },
                    pos_start,
                    batch,
                    n_heads,
                    hd,
                    bsize,
                    stride_u32,
                    max_sel_comp,
                    kv_q8,
                    attention::AttnConfig {
                        scale,
                        window_size,
                        sinks: if with_sinks { Some(&g_sinks) } else { None },
                    },
                );
                let gpu_out = dev.read_f32(&g_out).unwrap();

                let mut cpu_out = vec![0.0f32; batch * n_heads * hd];
                for b in 0..batch {
                    let kv_len = pos_start + b + 1;
                    let t_start = kv_len.saturating_sub(window_size);
                    let n_comp = sel_cnts[b] as usize;
                    for h in 0..n_heads {
                        let qb = &q[(b * n_heads + h) * hd..(b * n_heads + h + 1) * hd];
                        let mut scores = Vec::with_capacity((kv_len - t_start) + n_comp);
                        let mut keys = Vec::with_capacity((kv_len - t_start) + n_comp);
                        for t in t_start..kv_len {
                            let kr = &k_deq[t * hd..(t + 1) * hd];
                            let dot: f32 = qb.iter().zip(kr.iter()).map(|(a, b)| a * b).sum();
                            scores.push(dot * scale);
                            keys.push(kr);
                        }
                        for s in 0..n_comp {
                            let ci = sel_ids[b * max_sel_comp + s] as usize;
                            let cr = &comp_kv[ci * hd..(ci + 1) * hd];
                            let dot: f32 = qb.iter().zip(cr.iter()).map(|(a, b)| a * b).sum();
                            scores.push(dot * scale);
                            keys.push(cr);
                        }
                        let mut mx = scores.iter().copied().fold(f32::NEG_INFINITY, f32::max);
                        if with_sinks {
                            mx = mx.max(sinks_vec[h]);
                        }
                        let exps: Vec<f32> = scores.iter().map(|&s| (s - mx).exp()).collect();
                        let denom: f32 = exps.iter().sum::<f32>()
                            + if with_sinks {
                                (sinks_vec[h] - mx).exp()
                            } else {
                                0.0
                            };
                        let ob = &mut cpu_out[(b * n_heads + h) * hd..(b * n_heads + h + 1) * hd];
                        for (p, kr) in exps.into_iter().zip(keys) {
                            let w = p / denom;
                            for d in 0..hd {
                                ob[d] += w * kr[d];
                            }
                        }
                    }
                }
                let diff = max_abs_diff(&gpu_out, &cpu_out);
                assert!(
                    diff < tol,
                    "csa2_flash_attention_with_split hd={hd} kv_q8={kv_q8} b={batch} sinks={with_sinks} diff={diff}"
                );
            }
        }
    }
}
