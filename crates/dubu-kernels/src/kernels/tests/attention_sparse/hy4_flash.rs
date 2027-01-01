use super::super::common::*;
use crate::kernels::*;
use dubu_core::core::{
    DType, dequantize_row, f32_to_f16_bits, quantize_q4_k_row, quantize_q8_0_row, repack_q8_0,
};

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
