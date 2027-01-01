use super::super::common::*;
use crate::kernels::*;
use dubu_core::core::f32_to_f16_bits;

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
            assert!(max_abs_diff(&after_fwd[off + 12..off + 16], &x[off + 12..off + 16]) < 1e-6);
            let half_r = rot_dim / 2;
            for p in 0..half_r {
                let freq = 10000.0f32.powf(-2.0 * (p as f32) / (rot_dim as f32)) / freqs[p];
                let ang = pos * freq;
                let x0 = x[off + rope_offset + p];
                let x1 = x[off + rope_offset + p + half_r];
                assert!(
                    (after_fwd[off + rope_offset + p] - (x0 * ang.cos() - x1 * ang.sin())).abs()
                        < 1e-5
                );
                assert!(
                    (after_fwd[off + rope_offset + p + half_r] - (x0 * ang.sin() + x1 * ang.cos()))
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
                    acc += (exps[idx_t] / denom) * v_data[(t * n_kv_heads + kvh) * head_dim + d];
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

    // 2b. Sparse FlashAttention (head_dim=256 plane64 wave path, Q8_0 KV)
    {
        let hd256 = 256usize;
        let n_h2 = 4usize;
        let n_kv2 = 2usize;
        let seq2 = 6usize;
        let q2: Vec<f32> = (0..n_h2 * hd256)
            .map(|i| ((i as f32) * 0.037).sin() * 0.5)
            .collect();
        let k2: Vec<f32> = (0..seq2 * n_kv2 * hd256)
            .map(|i| ((i as f32) * 0.053).cos() * 0.6)
            .collect();
        let v2: Vec<f32> = (0..seq2 * n_kv2 * hd256)
            .map(|i| ((i as f32) * 0.071).sin() * 0.4)
            .collect();
        let pack_q8 = |src: &[f32]| -> Vec<u32> {
            let mut words = Vec::with_capacity((src.len() / 32) * 9);
            for blk in src.as_chunks::<32>().0 {
                let amax = blk.iter().fold(0.0f32, |m, &x| m.max(x.abs()));
                let d = if amax > 0.0 { amax / 127.0 } else { 1.0 };
                let f16d = half::f16::from_f32(d);
                let d_rt = f16d.to_f32();
                words.push(f16d.to_bits() as u32);
                for g in 0..8 {
                    let mut w = 0u32;
                    for b in 0..4 {
                        let qv = (blk[g * 4 + b] / d_rt).round().clamp(-127.0, 127.0) as i8;
                        w |= ((qv as u8) as u32) << (b * 8);
                    }
                    words.push(w);
                }
            }
            words
        };
        let k2_q8 = pack_q8(&k2);
        let v2_q8 = pack_q8(&v2);
        let rs2 = (hd256 / 32) * 9;
        let gq2 = dev.create_f32(&q2);
        let gkc2 = dev.create_u32(&k2_q8);
        let gvc2 = dev.create_u32(&v2_q8);
        let gbt2 = dev.create_u32(&[0u32]);
        let gsel2 = dev.create_u32(&[0, 1, 3, 5]);
        let gcnt2 = dev.create_u32(&[4]);
        let gsout2 = dev.empty_f32(n_h2 * hd256);
        attention::sparse_flash_attention(
            &dev,
            &gq2,
            &gbt2,
            &gkc2,
            &gvc2,
            &gsel2,
            &gcnt2,
            &gsout2,
            1,
            n_h2,
            n_kv2,
            1,
            hd256,
            16,
            rs2,
            4,
            true,
            attention::AttnConfig::standard(hd256),
        );
        let got2 = dev.read_f32(&gsout2).unwrap();
        let s2 = 1.0 / (hd256 as f32).sqrt();
        let gqa2 = n_h2 / n_kv2;
        for h in 0..n_h2 {
            let kvh = h / gqa2;
            let qh = &q2[h * hd256..(h + 1) * hd256];
            let sel = [0usize, 1, 3, 5];
            let sc: Vec<f32> = sel
                .iter()
                .map(|&t| {
                    let kh = &k2[(t * n_kv2 + kvh) * hd256..];
                    qh.iter()
                        .zip(kh.iter())
                        .take(hd256)
                        .map(|(a, c)| a * c)
                        .sum::<f32>()
                        * s2
                })
                .collect();
            let mx = sc.iter().copied().fold(f32::NEG_INFINITY, f32::max);
            let exps: Vec<f32> = sc.iter().map(|v| (v - mx).exp()).collect();
            let sum: f32 = exps.iter().sum();
            for d in 0..hd256 {
                let expected: f32 = sel
                    .iter()
                    .enumerate()
                    .map(|(i, &t)| (exps[i] / sum) * v2[(t * n_kv2 + kvh) * hd256 + d])
                    .sum();
                assert!(
                    (got2[h * hd256 + d] - expected).abs() < 2e-2,
                    "sparse hd256 mismatch at h={h} d={d}: got={} expected={expected}",
                    got2[h * hd256 + d]
                );
            }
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

    // 4. RelPos Split-KV decode parity (`kv_len` in {256, 1024}, full & SWA, F16 & Q8 KV)
    for &hd_split in &[64usize, 128] {
        let nh_s = 4usize;
        let nkv_s = 2usize;
        let n_rel_s = 16usize;
        let ext_s = 300usize;
        let bsize_s = 16usize;
        let kv_len_s = 1024usize;
        let n_blocks_s = kv_len_s.div_ceil(bsize_s);
        let q_s: Vec<f32> = (0..nh_s * hd_split)
            .map(|i| ((i as f32) * 0.11).sin() * 0.4)
            .collect();
        let rel_s: Vec<f32> = (0..nh_s * n_rel_s)
            .map(|i| ((i as f32) * 0.17).cos() * 0.3)
            .collect();
        let rb_s: Vec<f32> = (0..(ext_s - 1) * n_rel_s)
            .map(|i| ((i as f32) * 0.09).sin() * 0.25)
            .collect();
        let sink_s: Vec<f32> = (0..nh_s).map(|i| (i as f32) * 0.07).collect();
        let k_s: Vec<f32> = (0..kv_len_s * nkv_s * hd_split)
            .map(|i| ((i as f32) * 0.037).sin() * 0.5)
            .collect();
        let v_s: Vec<f32> = (0..kv_len_s * nkv_s * hd_split)
            .map(|i| ((i as f32) * 0.053).cos() * 0.5)
            .collect();
        let bt_s: Vec<u32> = (0..n_blocks_s as u32).collect();
        let gq_s = dev.create_f32(&q_s);
        let grel_s = dev.create_f32(&rel_s);
        let grb_s = dev.create_f32(&rb_s);
        let gsink_s = dev.create_f32(&sink_s);
        let gbt_s = dev.create_u32(&bt_s);
        let gsplit = dev.empty_f32(32 * nh_s * (hd_split + 2));
        let gout_ref = dev.empty_f32(nh_s * hd_split);
        let gout_sp = dev.empty_f32(nh_s * hd_split);
        let scale_s = 1.0f32 / (hd_split as f32).sqrt();

        for &kv_q8 in &[false, true] {
            let stride_u32 = if kv_q8 {
                (hd_split / 32) * 9
            } else {
                hd_split / 2
            };
            let total_rows = n_blocks_s * bsize_s * nkv_s;
            let mut kc_u32 = vec![0u32; total_rows * stride_u32];
            let mut vc_u32 = vec![0u32; total_rows * stride_u32];
            for t in 0..kv_len_s {
                for kvh in 0..nkv_s {
                    let rb = (t * nkv_s + kvh) * stride_u32;
                    let sb = (t * nkv_s + kvh) * hd_split;
                    if kv_q8 {
                        for sub in 0..(hd_split / 32) {
                            let dk = &k_s[sb + sub * 32..sb + (sub + 1) * 32];
                            let dv = &v_s[sb + sub * 32..sb + (sub + 1) * 32];
                            let ak = dk.iter().fold(0.0f32, |a, &b| a.max(b.abs()));
                            let av = dv.iter().fold(0.0f32, |a, &b| a.max(b.abs()));
                            let sk = ak / 127.0;
                            let sv = av / 127.0;
                            kc_u32[rb + sub * 9] = f32_to_f16_bits(sk) as u32;
                            vc_u32[rb + sub * 9] = f32_to_f16_bits(sv) as u32;
                            let ik = if ak > 0.0 { 127.0 / ak } else { 0.0 };
                            let iv = if av > 0.0 { 127.0 / av } else { 0.0 };
                            for w in 0..8 {
                                let mut pk = 0u32;
                                let mut pv = 0u32;
                                for bi in 0..4 {
                                    let qk = (dk[w * 4 + bi] * ik).round().clamp(-127.0, 127.0)
                                        as i32 as i8
                                        as u8;
                                    let qv = (dv[w * 4 + bi] * iv).round().clamp(-127.0, 127.0)
                                        as i32 as i8
                                        as u8;
                                    pk |= (qk as u32) << (bi * 8);
                                    pv |= (qv as u32) << (bi * 8);
                                }
                                kc_u32[rb + sub * 9 + 1 + w] = pk;
                                vc_u32[rb + sub * 9 + 1 + w] = pv;
                            }
                        }
                    } else {
                        for w in 0..(hd_split / 2) {
                            kc_u32[rb + w] = (f32_to_f16_bits(k_s[sb + w * 2]) as u32)
                                | ((f32_to_f16_bits(k_s[sb + w * 2 + 1]) as u32) << 16);
                            vc_u32[rb + w] = (f32_to_f16_bits(v_s[sb + w * 2]) as u32)
                                | ((f32_to_f16_bits(v_s[sb + w * 2 + 1]) as u32) << 16);
                        }
                    }
                }
            }
            let gkc_s = dev.create_u32(&kc_u32);
            let gvc_s = dev.create_u32(&vc_u32);

            for &(pos_s, win_s) in &[(255usize, 0usize), (1023, 0), (1023, 256)] {
                attention::relpos_flash_attention(
                    &dev, &gq_s, &grel_s, &grb_s, &gsink_s, &gbt_s, &gkc_s, &gvc_s, &gout_ref,
                    pos_s, 1, nh_s, nkv_s, hd_split, n_rel_s, ext_s, bsize_s, stride_u32, win_s,
                    scale_s, kv_q8,
                );
                attention::relpos_flash_attention_with_split(
                    &dev,
                    &gq_s,
                    &grel_s,
                    &grb_s,
                    &gsink_s,
                    &gbt_s,
                    &gkc_s,
                    &gvc_s,
                    &gout_sp,
                    Some(&gsplit),
                    pos_s,
                    1,
                    nh_s,
                    nkv_s,
                    hd_split,
                    n_rel_s,
                    ext_s,
                    bsize_s,
                    stride_u32,
                    win_s,
                    scale_s,
                    kv_q8,
                );
                let r_ref = dev.read_f32(&gout_ref).unwrap();
                let r_sp = dev.read_f32(&gout_sp).unwrap();
                let diff = max_abs_diff(&r_ref, &r_sp);
                assert!(
                    diff < 2e-3,
                    "relpos split_kv diff={diff} hd={hd_split} kv_q8={kv_q8} pos={pos_s} win={win_s}"
                );
            }
        }

        // 5. RelPos zero-barrier plane prefill parity (`batch = 16`, F16 & Q8 KV)
        let b_pre = 16usize;
        let qp_s: Vec<f32> = (0..b_pre * nh_s * hd_split)
            .map(|i| ((i as f32) * 0.13).sin() * 0.35)
            .collect();
        let rp_s: Vec<f32> = (0..b_pre * nh_s * n_rel_s)
            .map(|i| ((i as f32) * 0.19).cos() * 0.25)
            .collect();
        let sp_s: Vec<f32> = (0..b_pre * nh_s).map(|i| (i as f32) * 0.03).collect();
        let gqp = dev.create_f32(&qp_s);
        let grp = dev.create_f32(&rp_s);
        let gsp = dev.create_f32(&sp_s);
        let gout_pre = dev.empty_f32(b_pre * nh_s * hd_split);
        for &kv_q8_p in &[false, true] {
            let stride_p = if kv_q8_p {
                (hd_split / 32) * 9
            } else {
                hd_split / 2
            };
            let total_rows = n_blocks_s * bsize_s * nkv_s;
            let mut kc_p = vec![0u32; total_rows * stride_p];
            let mut vc_p = vec![0u32; total_rows * stride_p];
            let mut k_deq_p = vec![0.0f32; total_rows * hd_split];
            let mut v_deq_p = vec![0.0f32; total_rows * hd_split];
            for t in 0..(b_pre + 64) {
                for kvh in 0..nkv_s {
                    let rb = (t * nkv_s + kvh) * stride_p;
                    let sb = (t * nkv_s + kvh) * hd_split;
                    if kv_q8_p {
                        for sub in 0..(hd_split / 32) {
                            let dk = &k_s[sb + sub * 32..sb + (sub + 1) * 32];
                            let dv = &v_s[sb + sub * 32..sb + (sub + 1) * 32];
                            let ak = dk.iter().fold(0.0f32, |a, &b| a.max(b.abs()));
                            let av = dv.iter().fold(0.0f32, |a, &b| a.max(b.abs()));
                            let sk = half::f16::from_f32(ak / 127.0).to_f32();
                            let sv = half::f16::from_f32(av / 127.0).to_f32();
                            kc_p[rb + sub * 9] = f32_to_f16_bits(ak / 127.0) as u32;
                            vc_p[rb + sub * 9] = f32_to_f16_bits(av / 127.0) as u32;
                            let ik = if ak > 0.0 { 127.0 / ak } else { 0.0 };
                            let iv = if av > 0.0 { 127.0 / av } else { 0.0 };
                            for w in 0..8 {
                                let mut pk = 0u32;
                                let mut pv = 0u32;
                                for bi in 0..4 {
                                    let qk = (dk[w * 4 + bi] * ik).round().clamp(-127.0, 127.0)
                                        as i32 as i8;
                                    let qv = (dv[w * 4 + bi] * iv).round().clamp(-127.0, 127.0)
                                        as i32 as i8;
                                    k_deq_p[sb + sub * 32 + w * 4 + bi] = (qk as f32) * sk;
                                    v_deq_p[sb + sub * 32 + w * 4 + bi] = (qv as f32) * sv;
                                    pk |= ((qk as u8) as u32) << (bi * 8);
                                    pv |= ((qv as u8) as u32) << (bi * 8);
                                }
                                kc_p[rb + sub * 9 + 1 + w] = pk;
                                vc_p[rb + sub * 9 + 1 + w] = pv;
                            }
                        }
                    } else {
                        for w in 0..(hd_split / 2) {
                            let k0b = f32_to_f16_bits(k_s[sb + w * 2]);
                            let k1b = f32_to_f16_bits(k_s[sb + w * 2 + 1]);
                            let v0b = f32_to_f16_bits(v_s[sb + w * 2]);
                            let v1b = f32_to_f16_bits(v_s[sb + w * 2 + 1]);
                            k_deq_p[sb + w * 2] = half::f16::from_bits(k0b).to_f32();
                            k_deq_p[sb + w * 2 + 1] = half::f16::from_bits(k1b).to_f32();
                            v_deq_p[sb + w * 2] = half::f16::from_bits(v0b).to_f32();
                            v_deq_p[sb + w * 2 + 1] = half::f16::from_bits(v1b).to_f32();
                            kc_p[rb + w] = (k0b as u32) | ((k1b as u32) << 16);
                            vc_p[rb + w] = (v0b as u32) | ((v1b as u32) << 16);
                        }
                    }
                }
            }
            let gkc_p = dev.create_u32(&kc_p);
            let gvc_p = dev.create_u32(&vc_p);
            let pos_start_p = 48usize;
            attention::relpos_flash_attention_with_split(
                &dev,
                &gqp,
                &grp,
                &grb_s,
                &gsp,
                &gbt_s,
                &gkc_p,
                &gvc_p,
                &gout_pre,
                Some(&gsplit),
                pos_start_p,
                b_pre,
                nh_s,
                nkv_s,
                hd_split,
                n_rel_s,
                ext_s,
                bsize_s,
                stride_p,
                0,
                scale_s,
                kv_q8_p,
            );
            let got_p = dev.read_f32(&gout_pre).unwrap();
            let gqa_p = nh_s / nkv_s;
            for b in 0..b_pre {
                let pq = pos_start_p + b;
                for h in 0..nh_s {
                    let kvh = h / gqa_p;
                    let qh = &qp_s[(b * nh_s + h) * hd_split..];
                    let rh = &rp_s[(b * nh_s + h) * n_rel_s..];
                    let sb = sp_s[b * nh_s + h];
                    let sc: Vec<f32> = (0..=pq)
                        .map(|t| {
                            let kh = &k_deq_p[(t * nkv_s + kvh) * hd_split..];
                            let qk: f32 = qh
                                .iter()
                                .zip(kh.iter())
                                .take(hd_split)
                                .map(|(a, c)| a * c)
                                .sum::<f32>()
                                * scale_s;
                            let dist = pq - t;
                            let rb: f32 = if dist < ext_s - 1 {
                                (0..n_rel_s).map(|r| rh[r] * rb_s[dist * n_rel_s + r]).sum()
                            } else {
                                0.0
                            };
                            qk + rb - sb
                        })
                        .collect();
                    let mx = sc.iter().copied().fold(0.0f32, f32::max);
                    let exps: Vec<f32> = sc.iter().map(|s| (s - mx).exp()).collect();
                    let denom = (0.0 - mx).exp() + exps.iter().sum::<f32>();
                    for d in 0..hd_split {
                        let expected: f32 = (0..=pq)
                            .map(|t| (exps[t] / denom) * v_deq_p[(t * nkv_s + kvh) * hd_split + d])
                            .sum();
                        let err = (got_p[(b * nh_s + h) * hd_split + d] - expected).abs();
                        assert!(
                            err < 2e-3,
                            "relpos plane prefill err={err} hd={hd_split} kv_q8={kv_q8_p} b={b} h={h} d={d}"
                        );
                    }
                }
            }
        }
    }
}
