use super::super::common::*;
use crate::kernels::*;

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
    dubu_core::core::fwht_blocks32(&mut q_rot).unwrap();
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
                let kq = dubu_core::core::quantize_kv_q4_h_row(&kf).unwrap();
                let vq = if is_v2 {
                    dubu_core::core::quantize_kv_q2_h_row(&vf).unwrap()
                } else {
                    dubu_core::core::quantize_kv_q3_h_row(&vf).unwrap()
                };
                k_raw.extend_from_slice(&kq);
                v_raw.extend_from_slice(&vq);
                if pos < kv_len {
                    let base = (pos * n_kv_heads + kh) * hd;
                    dubu_core::core::dequantize_kv_q4_h_row(&kq, &mut k_rec[base..base + hd])
                        .unwrap();
                    if is_v2 {
                        dubu_core::core::dequantize_kv_q2_h_row(&vq, &mut v_rec[base..base + hd])
                            .unwrap();
                    } else {
                        dubu_core::core::dequantize_kv_q3_h_row(&vq, &mut v_rec[base..base + hd])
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
            quant::flash_attention_kv_k4v2h_split(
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
            quant::flash_attention_kv_k4v3h_split(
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
        quant::fwht_block32_shared(&dev, &g_or, &g_o, n_heads * hd);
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
                dubu_core::core::dequantize_kv_q4_h_row(ks, &mut k_dec_host[base..base + hd])
                    .unwrap();
                if v_bits == 2 {
                    dubu_core::core::dequantize_kv_q2_h_row(vs, &mut v_dec_host[base..base + hd])
                        .unwrap();
                } else {
                    dubu_core::core::dequantize_kv_q3_h_row(vs, &mut v_dec_host[base..base + hd])
                        .unwrap();
                }
            }
        }

        for win_size in [0usize, 4usize] {
            // Verify both decode (batch=1 at pos=4) and prefill (batch=4 at pos=0)
            let g_out_d_rot = dev.empty_f32(n_heads * hd);
            let g_out_d = dev.empty_f32(n_heads * hd);
            if v_bits == 3 {
                quant::flash_attention_kv_k4v3h_ex(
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
                quant::flash_attention_kv_k4v2h_ex(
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
            quant::fwht_rows_block32(&dev, &g_out_d_rot, &g_out_d, n_heads * hd);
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
                quant::flash_attention_kv_k4v3h_ex(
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
                quant::flash_attention_kv_k4v2h_ex(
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
            quant::fwht_rows_block32(&dev, &g_out_p_rot, &g_out_p, 4 * n_heads * hd);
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
