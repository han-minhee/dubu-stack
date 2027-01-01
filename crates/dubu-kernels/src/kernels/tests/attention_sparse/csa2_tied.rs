use super::super::common::*;
use crate::kernels::*;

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
