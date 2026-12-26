use super::common::*;
use crate::core::{
    DType, dequantize_row, f32_to_f16_bits, quantize_q4_0_row, quantize_q8_0_row, repack_q4_0,
    repack_q8_0,
};
use crate::kernels::*;

#[cfg(feature = "cpu")]
#[test]
fn cpu_rope_kv_and_flash_attention() {
    let dev = Device::init(BackendPreference::Cpu).unwrap();
    assert_eq!(dev.cube_dim_1d(256), 1);
    check_rope_attention(&dev);
}

fn check_rope_attention(dev: &Device) {
    let n_heads = 4usize;
    let n_kv_heads = 2usize;
    let head_dim = 64usize;
    let block_size = 16usize;
    let batch = 3usize;

    for kv_q8 in [false, true] {
        let row_stride_u32 = if kv_q8 {
            (head_dim / 32) * 9
        } else {
            head_dim / 2
        };
        let cache_words = 2 * block_size * n_kv_heads * row_stride_u32;
        let k_cache = dev.empty_u32(cache_words);
        let v_cache = dev.empty_u32(cache_words);
        let block_table = dev.create_u32(&[0, 1]);

        let q_data: Vec<f32> = (0..batch * n_heads * head_dim)
            .map(|i| ((i as f32) * 0.03).sin() * 0.5)
            .collect();
        let k_data: Vec<f32> = (0..batch * n_kv_heads * head_dim)
            .map(|i| ((i as f32) * 0.05).cos() * 0.5)
            .collect();
        let v_data: Vec<f32> = (0..batch * n_kv_heads * head_dim)
            .map(|i| ((i as f32) * 0.07).sin() * 0.4)
            .collect();

        let gq = dev.create_f32(&q_data);
        let gk = dev.create_f32(&k_data);
        let gv = dev.create_f32(&v_data);
        let gout = dev.empty_f32(batch * n_heads * head_dim);

        rope::fused_rope_kv_write(
            dev,
            &gq,
            &gk,
            &gv,
            None,
            None,
            &block_table,
            &k_cache,
            &v_cache,
            0,
            batch,
            n_heads,
            n_kv_heads,
            head_dim,
            block_size,
            row_stride_u32,
            10000.0,
            1e-6,
            true,
            kv_q8,
        );

        attention::flash_attention(
            dev,
            &gq,
            &block_table,
            &k_cache,
            &v_cache,
            &gout,
            0,
            batch,
            n_heads,
            n_kv_heads,
            head_dim,
            block_size,
            row_stride_u32,
            kv_q8,
        );

        let gpu_attn = dev.read_f32(&gout).unwrap();
        let q_rot = dev.read_f32(&gq).unwrap();
        let k_rot = dev.read_f32(&gk).unwrap();

        // CPU causal GQA attention over exact rotated Q/K and V
        let scale = 1.0 / (head_dim as f32).sqrt();
        let gqa = n_heads / n_kv_heads;
        let mut cpu_attn = vec![0.0f32; batch * n_heads * head_dim];
        for b in 0..batch {
            for h in 0..n_heads {
                let kv_h = h / gqa;
                let qh = &q_rot[(b * n_heads + h) * head_dim..(b * n_heads + h + 1) * head_dim];
                let mut scores = Vec::with_capacity(b + 1);
                for t in 0..=b {
                    let kh = &k_rot[(t * n_kv_heads + kv_h) * head_dim
                        ..(t * n_kv_heads + kv_h + 1) * head_dim];
                    let s: f32 = qh.iter().zip(kh.iter()).map(|(a, c)| a * c).sum::<f32>() * scale;
                    scores.push(s);
                }
                let mx = scores.iter().copied().fold(f32::NEG_INFINITY, f32::max);
                let exps: Vec<f32> = scores.iter().map(|s| (s - mx).exp()).collect();
                let sum: f32 = exps.iter().sum();
                for d in 0..head_dim {
                    let mut acc = 0.0f32;
                    for (t, &e) in exps.iter().enumerate() {
                        acc += (e / sum) * v_data[(t * n_kv_heads + kv_h) * head_dim + d];
                    }
                    cpu_attn[(b * n_heads + h) * head_dim + d] = acc;
                }
            }
        }
        let tol = if kv_q8 { 2e-2 } else { 2e-3 };
        let err = max_abs_diff(&gpu_attn, &cpu_attn);
        assert!(err < tol, "flash_attention kv_q8={kv_q8} err={err}");
    }
}

#[test]
fn gpu_rope_kv_and_flash_attention_f16_and_q8() {
    let dev = test_device();
    check_rope_attention(&dev);

    // Prefill Q-tiled multi-plane FlashAttention parity (`batch=20, head_dim=256`, F16 & Q8_0 + SWA)
    {
        let p_batch = 20usize;
        let p_nh = 4usize;
        let p_nkv = 2usize;
        let p_hd = 256usize;
        let p_bs = 16usize;
        for (kv_q8, window_size) in [(false, 0usize), (true, 8usize)] {
            let row_stride_u32 = if kv_q8 { (p_hd / 32) * 9 } else { p_hd / 2 };
            let cache_words = 2 * p_bs * p_nkv * row_stride_u32;
            let k_cache = dev.empty_u32(cache_words);
            let v_cache = dev.empty_u32(cache_words);
            let block_table = dev.create_u32(&[0, 1]);

            let q_data: Vec<f32> = (0..p_batch * p_nh * p_hd)
                .map(|i| ((i as f32) * 0.023).sin() * 0.35)
                .collect();
            let k_data: Vec<f32> = (0..p_batch * p_nkv * p_hd)
                .map(|i| ((i as f32) * 0.037).cos() * 0.35)
                .collect();
            let v_data: Vec<f32> = (0..p_batch * p_nkv * p_hd)
                .map(|i| ((i as f32) * 0.053).sin() * 0.4)
                .collect();

            let gq = dev.create_f32(&q_data);
            let gk = dev.create_f32(&k_data);
            let gv = dev.create_f32(&v_data);
            let gout = dev.empty_f32(p_batch * p_nh * p_hd);

            rope::fused_rope_kv_write(
                &dev,
                &gq,
                &gk,
                &gv,
                None,
                None,
                &block_table,
                &k_cache,
                &v_cache,
                0,
                p_batch,
                p_nh,
                p_nkv,
                p_hd,
                p_bs,
                row_stride_u32,
                10000.0,
                1e-6,
                true,
                kv_q8,
            );

            let scale = 1.0 / (p_hd as f32).sqrt();
            attention::flash_attention_ex(
                &dev,
                &gq,
                &block_table,
                &k_cache,
                &v_cache,
                &gout,
                0,
                p_batch,
                p_nh,
                p_nkv,
                p_hd,
                p_bs,
                row_stride_u32,
                kv_q8,
                attention::AttnConfig {
                    scale,
                    window_size,
                    sinks: None,
                },
            );

            let gpu_attn = dev.read_f32(&gout).unwrap();
            let q_rot = dev.read_f32(&gq).unwrap();
            let k_rot = dev.read_f32(&gk).unwrap();
            let gqa = p_nh / p_nkv;
            let mut cpu_attn = vec![0.0f32; p_batch * p_nh * p_hd];
            for b in 0..p_batch {
                let t_s = if window_size > 0 && (b + 1) > window_size {
                    b + 1 - window_size
                } else {
                    0
                };
                for h in 0..p_nh {
                    let kv_h = h / gqa;
                    let qh = &q_rot[(b * p_nh + h) * p_hd..(b * p_nh + h + 1) * p_hd];
                    let mut scores = Vec::with_capacity(b + 1 - t_s);
                    for t in t_s..=b {
                        let kh = &k_rot[(t * p_nkv + kv_h) * p_hd..(t * p_nkv + kv_h + 1) * p_hd];
                        let s: f32 =
                            qh.iter().zip(kh.iter()).map(|(a, c)| a * c).sum::<f32>() * scale;
                        scores.push(s);
                    }
                    let mx = scores.iter().copied().fold(f32::NEG_INFINITY, f32::max);
                    let exps: Vec<f32> = scores.iter().map(|s| (s - mx).exp()).collect();
                    let sum: f32 = exps.iter().sum();
                    for d in 0..p_hd {
                        let mut acc = 0.0f32;
                        for (idx_t, t) in (t_s..=b).enumerate() {
                            acc += (exps[idx_t] / sum) * v_data[(t * p_nkv + kv_h) * p_hd + d];
                        }
                        cpu_attn[(b * p_nh + h) * p_hd + d] = acc;
                    }
                }
            }
            let tol = if kv_q8 { 2e-2 } else { 2e-3 };
            let err = max_abs_diff(&gpu_attn, &cpu_attn);
            assert!(
                err < tol,
                "flash_attention_prefill_tiled kv_q8={kv_q8} err={err}"
            );
        }
    }

    // GQA-pair Split-KV FlashDecoding + fused Q8_1 decode output (`hd=256`, `kv_len=24` & `80`)
    if dev.plane_size_min >= 8
        && matches!(256usize / (4 * dev.plane_size_min as usize), 1 | 2 | 4)
        && 256usize.is_multiple_of(4 * dev.plane_size_min as usize)
    {
        let d_nh = 4usize;
        let d_nkv = 2usize;
        let d_hd = 256usize;
        let d_bs = 16usize;
        for kv_len in [24usize, 80usize] {
            for kv_q8 in [false, true] {
                let n_blocks = kv_len.div_ceil(d_bs);
                let row_stride_u32 = if kv_q8 { (d_hd / 32) * 9 } else { d_hd / 2 };
                let cache_words = n_blocks * d_bs * d_nkv * row_stride_u32;
                let k_cache = dev.empty_u32(cache_words);
                let v_cache = dev.empty_u32(cache_words);
                let bt_vec: Vec<u32> = (0..n_blocks as u32).collect();
                let block_table = dev.create_u32(&bt_vec);

                let q_last: Vec<f32> = (0..d_nh * d_hd)
                    .map(|i| ((i as f32) * 0.031).sin() * 0.35)
                    .collect();
                let k_hist: Vec<f32> = (0..kv_len * d_nkv * d_hd)
                    .map(|i| ((i as f32) * 0.041).cos() * 0.35)
                    .collect();
                let v_hist: Vec<f32> = (0..kv_len * d_nkv * d_hd)
                    .map(|i| ((i as f32) * 0.059).sin() * 0.4)
                    .collect();

                let gq = dev.create_f32(&q_last);
                let gk = dev.create_f32(&k_hist);
                let gv = dev.create_f32(&v_hist);
                rope::kv_write_only(
                    &dev,
                    &gk,
                    &gv,
                    &block_table,
                    &k_cache,
                    &v_cache,
                    0,
                    kv_len,
                    d_nkv,
                    d_hd,
                    d_bs,
                    row_stride_u32,
                    kv_q8,
                );

                let scale = 1.0 / (d_hd as f32).sqrt();
                let gqa = d_nh / d_nkv;
                let mut cpu_attn = vec![0.0f32; d_nh * d_hd];
                for h in 0..d_nh {
                    let kv_h = h / gqa;
                    let qh = &q_last[h * d_hd..(h + 1) * d_hd];
                    let mut scores = Vec::with_capacity(kv_len);
                    for t in 0..kv_len {
                        let kh = &k_hist[(t * d_nkv + kv_h) * d_hd..(t * d_nkv + kv_h + 1) * d_hd];
                        scores.push(
                            qh.iter().zip(kh.iter()).map(|(a, c)| a * c).sum::<f32>() * scale,
                        );
                    }
                    let mx = scores.iter().copied().fold(f32::NEG_INFINITY, f32::max);
                    let exps: Vec<f32> = scores.iter().map(|s| (s - mx).exp()).collect();
                    let sum: f32 = exps.iter().sum();
                    for d in 0..d_hd {
                        let mut acc = 0.0f32;
                        for (t, &e) in exps.iter().enumerate() {
                            acc += (e / sum) * v_hist[(t * d_nkv + kv_h) * d_hd + d];
                        }
                        cpu_attn[h * d_hd + d] = acc;
                    }
                }

                let split_buf = dev.empty_f32(8 * d_nh * (d_hd + 2));
                let gout_f32 = dev.empty_f32(d_nh * d_hd);
                attention::flash_attention_ex_with_split(
                    &dev,
                    &gq,
                    &block_table,
                    &k_cache,
                    &v_cache,
                    &gout_f32,
                    Some(&split_buf),
                    kv_len - 1,
                    1,
                    d_nh,
                    d_nkv,
                    d_hd,
                    d_bs,
                    row_stride_u32,
                    kv_q8,
                    attention::AttnConfig {
                        scale,
                        window_size: 0,
                        sinks: None,
                    },
                );
                let gpu_f32 = dev.read_f32(&gout_f32).unwrap();
                let f32_tol = if kv_q8 { 2e-2 } else { 2e-3 };
                let f32_err = max_abs_diff(&gpu_f32, &cpu_attn);
                assert!(
                    f32_err < f32_tol,
                    "decode split_pair kv_len={kv_len} kv_q8={kv_q8} err={f32_err}"
                );

                let out_qs = dev.empty_u32((d_nh * d_hd) / 4);
                let out_scales = dev.empty_f32((d_nh * d_hd) / 32);
                let ok = attention::flash_attention_decode_q8_1(
                    &dev,
                    &gq,
                    &block_table,
                    &k_cache,
                    &v_cache,
                    &out_qs,
                    &out_scales,
                    Some(&split_buf),
                    kv_len - 1,
                    d_nh,
                    d_nkv,
                    d_hd,
                    d_bs,
                    row_stride_u32,
                    kv_q8,
                    attention::AttnConfig {
                        scale,
                        window_size: 0,
                        sinks: None,
                    },
                );
                assert!(
                    ok,
                    "flash_attention_decode_q8_1 unexpectedly returned false"
                );
                let qs_host = dev.read_u32(&out_qs).unwrap();
                let sc_host = dev.read_f32(&out_scales).unwrap();
                let mut deq = vec![0.0f32; d_nh * d_hd];
                for blk in 0..((d_nh * d_hd) / 32) {
                    let d = sc_host[blk];
                    for w in 0..8 {
                        let packed = qs_host[blk * 8 + w];
                        for bi in 0..4 {
                            let v_i8 = ((packed >> (bi * 8)) & 0xFF) as u8 as i8;
                            deq[blk * 32 + w * 4 + bi] = (v_i8 as f32) * d;
                        }
                    }
                }
                let q8_tol = if kv_q8 { 3e-2 } else { 2e-2 };
                let q8_err = max_abs_diff(&deq, &cpu_attn);
                assert!(
                    q8_err < q8_tol,
                    "flash_attention_decode_q8_1 kv_len={kv_len} kv_q8={kv_q8} err={q8_err}"
                );
            }
        }
    }
}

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
                    let sk_f16 = crate::core::f16_bits_to_f32(f32_to_f16_bits(sk));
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
                    k_deq[sb + w * 2] = crate::core::f16_bits_to_f32(b0);
                    k_deq[sb + w * 2 + 1] = crate::core::f16_bits_to_f32(b1);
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

#[test]
fn gpu_rms_norm_residual_ple_rope_and_row_quad_gemv() {
    let dev = test_device();

    // 1) rms_norm_add_residual & rms_norm_scaled_add_residual
    let rows = 3usize;
    let cols = 64usize;
    let x: Vec<f32> = (0..rows * cols)
        .map(|i| ((i as f32) * 0.13).sin())
        .collect();
    let w: Vec<f32> = (0..cols)
        .map(|i| 0.5 + 0.1 * ((i as f32) * 0.21).cos())
        .collect();
    let res_init: Vec<f32> = (0..rows * cols)
        .map(|i| ((i as f32) * 0.07).cos())
        .collect();
    let eps = 1e-6f32;
    let scale = 0.70710677f32;

    let gx = dev.create_f32(&x);
    let gw = dev.create_f32(&w);
    let gres1 = dev.create_f32(&res_init);
    let gres2 = dev.create_f32(&res_init);
    norm::rms_norm_add_residual(&dev, &gx, &gw, &gres1, rows, cols, eps);
    norm::rms_norm_scaled_add_residual(&dev, &gx, &gw, &gres2, rows, cols, eps, scale);
    let out1 = dev.read_f32(&gres1).unwrap();
    let out2 = dev.read_f32(&gres2).unwrap();

    let mut ref1 = res_init.clone();
    let mut ref2 = res_init.clone();
    for r in 0..rows {
        let ss: f32 = x[r * cols..(r + 1) * cols].iter().map(|v| v * v).sum();
        let inv = 1.0f32 / (ss / cols as f32 + eps).sqrt();
        for c in 0..cols {
            let n = x[r * cols + c] * inv * w[c];
            ref1[r * cols + c] += n;
            ref2[r * cols + c] += n * scale;
        }
    }
    assert!(max_abs_diff(&out1, &ref1) < 1e-4);
    assert!(max_abs_diff(&out2, &ref2) < 1e-4);

    // 2) ple_gate_mul
    let tot_p = 3usize * 16usize;
    let pdim = 16usize;
    let ple_all: Vec<f32> = (0..4 * tot_p).map(|i| ((i as f32) * 0.09).sin()).collect();
    let gate: Vec<f32> = (0..2 * pdim).map(|i| ((i as f32) * 0.17).cos()).collect();
    let gple = dev.create_f32(&ple_all);
    let ggate = dev.create_f32(&gate);
    let gout = dev.empty_f32(2 * pdim);
    activation::ple_gate_mul(&dev, &gple, &ggate, &gout, 2, tot_p, 1, pdim, pdim);
    let got_ple = dev.read_f32(&gout).unwrap();
    let c_gelu = (2.0f32 / std::f32::consts::PI).sqrt();
    for row in 0..2usize {
        for col in 0..pdim {
            let g = gate[row * pdim + col];
            let gelu = 0.5 * g * (1.0 + (c_gelu * (g + 0.044715 * g * g * g)).tanh());
            let expected = gelu * ple_all[(1 + row) * tot_p + pdim + col];
            assert!((got_ple[row * pdim + col] - expected).abs() < 1e-4);
        }
    }

    // 3) rms_norm_rope_inplace parity vs separate rms_norm + rope_apply_inplace
    let batch = 2usize;
    let nh = 4usize;
    let hd = 64usize;
    let q: Vec<f32> = (0..batch * nh * hd)
        .map(|i| ((i as f32) * 0.15).sin())
        .collect();
    let qnw: Vec<f32> = (0..hd)
        .map(|i| 0.8 + 0.2 * ((i as f32) * 0.1).sin())
        .collect();
    let gq_fused = dev.create_f32(&q);
    let gq_ref_in = dev.create_f32(&q);
    let gq_ref_out = dev.empty_f32(batch * nh * hd);
    let gqnw = dev.create_f32(&qnw);
    let rcfg = rope::RopeConfig::standard(hd, 10000.0, true);
    norm::rms_norm(&dev, &gq_ref_in, &gqnw, &gq_ref_out, batch * nh, hd, eps);
    rope::rope_apply_inplace(&dev, &gq_ref_out, 5, batch, nh, hd, rcfg);
    rope::rms_norm_rope_inplace(&dev, &gq_fused, &gqnw, 5, batch, nh, hd, eps, rcfg);
    let fused_res = dev.read_f32(&gq_fused).unwrap();
    let ref_res = dev.read_f32(&gq_ref_out).unwrap();
    assert!(max_abs_diff(&fused_res, &ref_res) < 1e-4);

    // 4) Row-Quad Q4_0 and Q8_0 SoA GEMV parity on non-multiple-of-4 rows (65) and 256 rows
    for &m_rows in &[65usize, 256usize] {
        let k_cols = 256usize;
        let weights: Vec<f32> = (0..m_rows * k_cols)
            .map(|i| ((i as f32) * 0.037).sin() * 0.8)
            .collect();
        let mut raw_q4 = Vec::with_capacity(m_rows * (k_cols / 32) * 18);
        let mut raw_q8 = Vec::with_capacity(m_rows * (k_cols / 32) * 34);
        for r in 0..m_rows {
            let row = &weights[r * k_cols..(r + 1) * k_cols];
            raw_q4.extend_from_slice(&quantize_q4_0_row(row).unwrap());
            raw_q8.extend_from_slice(&quantize_q8_0_row(row).unwrap());
        }
        let x_in: Vec<f32> = (0..k_cols).map(|i| ((i as f32) * 0.05).sin()).collect();
        let gx_in = dev.create_f32(&x_in);

        let rep4 = repack_q4_0(&raw_q4, m_rows, k_cols).unwrap();
        let gqs4 = dev.create_u32(&rep4.qs);
        let gsc4 = dev.create_u32(&rep4.scales);
        let go4 = dev.empty_f32(m_rows);
        gemv::gemv_q4_0_soa(
            &dev,
            &gqs4,
            &gsc4,
            &gx_in,
            &go4,
            m_rows,
            k_cols,
            rep4.scales_per_row_u32,
            1,
        );
        let gpu4 = dev.read_f32(&go4).unwrap();
        let bpr4 = (k_cols / 32) * 18;
        let mut deq4 = vec![0.0f32; k_cols];
        for r in 0..m_rows {
            dequantize_row(DType::Q4_0, &raw_q4[r * bpr4..(r + 1) * bpr4], &mut deq4).unwrap();
            let cpu_dot: f32 = (0..k_cols).map(|c| deq4[c] * x_in[c]).sum();
            assert!(
                (gpu4[r] - cpu_dot).abs() < 2e-3,
                "q4 row {r}: {} vs {cpu_dot}",
                gpu4[r]
            );
        }

        let rep8 = repack_q8_0(&raw_q8, m_rows, k_cols).unwrap();
        let gqs8 = dev.create_u32(&rep8.qs);
        let gsc8 = dev.create_u32(&rep8.scales);
        let go8 = dev.empty_f32(m_rows);
        gemv::gemv_q8_0_soa(
            &dev,
            &gqs8,
            &gsc8,
            &gx_in,
            &go8,
            m_rows,
            k_cols,
            rep8.scales_per_row_u32,
            1,
        );
        let gpu8 = dev.read_f32(&go8).unwrap();
        let bpr8 = (k_cols / 32) * 34;
        let mut deq8 = vec![0.0f32; k_cols];
        for r in 0..m_rows {
            dequantize_row(DType::Q8_0, &raw_q8[r * bpr8..(r + 1) * bpr8], &mut deq8).unwrap();
            let cpu_dot: f32 = (0..k_cols).map(|c| deq8[c] * x_in[c]).sum();
            assert!(
                (gpu8[r] - cpu_dot).abs() < 2e-2,
                "q8 row {r}: {} vs {cpu_dot}",
                gpu8[r]
            );
        }
    }

    // 5) rms_norm_add_residual_and_scale & fused_post_add_pre_rms_norm
    let pre_w: Vec<f32> = (0..cols)
        .map(|i| 0.7 + 0.15 * ((i as f32) * 0.19).sin())
        .collect();
    let gpre_w = dev.create_f32(&pre_w);
    let gres3 = dev.create_f32(&res_init);
    let gres4 = dev.create_f32(&res_init);
    let gnorm4 = dev.empty_f32(rows * cols);
    let out_sc = 0.25f32;
    let gres5 = dev.create_f32(&res_init);
    let gnorm5 = dev.empty_f32(rows * cols);
    let scale5 = 0.73f32;
    norm::rms_norm_add_residual_and_scale(&dev, &gx, &gw, &gres3, rows, cols, eps, out_sc);
    norm::fused_post_add_pre_rms_norm(&dev, &gx, &gw, &gres4, &gpre_w, &gnorm4, rows, cols, eps);
    norm::fused_post_add_scale_pre_rms_norm(
        &dev, &gx, &gw, &gres5, &gpre_w, &gnorm5, rows, cols, eps, scale5,
    );
    let got3 = dev.read_f32(&gres3).unwrap();
    let got4_res = dev.read_f32(&gres4).unwrap();
    let got4_norm = dev.read_f32(&gnorm4).unwrap();
    let got5_res = dev.read_f32(&gres5).unwrap();
    let got5_norm = dev.read_f32(&gnorm5).unwrap();
    for r in 0..rows {
        let ss_x: f32 = x[r * cols..(r + 1) * cols].iter().map(|v| v * v).sum();
        let inv_x = 1.0f32 / (ss_x / cols as f32 + eps).sqrt();
        let mut updated = vec![0.0f32; cols];
        let mut scaled = vec![0.0f32; cols];
        for c in 0..cols {
            let n = res_init[r * cols + c] + x[r * cols + c] * inv_x * w[c];
            updated[c] = n;
            scaled[c] = n * scale5;
            assert!((got3[r * cols + c] - n * out_sc).abs() < 1e-4);
            assert!((got4_res[r * cols + c] - n).abs() < 1e-4);
            assert!((got5_res[r * cols + c] - scaled[c]).abs() < 1e-4);
        }
        let ss_r: f32 = updated.iter().map(|v| v * v).sum();
        let inv_r = 1.0f32 / (ss_r / cols as f32 + eps).sqrt();
        let ss_s: f32 = scaled.iter().map(|v| v * v).sum();
        let inv_s = 1.0f32 / (ss_s / cols as f32 + eps).sqrt();
        for c in 0..cols {
            assert!((got4_norm[r * cols + c] - updated[c] * inv_r * pre_w[c]).abs() < 1e-4);
            assert!((got5_norm[r * cols + c] - scaled[c] * inv_s * pre_w[c]).abs() < 1e-4);
        }
    }

    // 5b) fused_post_add_scale_pre_rms_norm_q8_1 vs fused_post_add_scale_pre_rms_norm + quantize_f32_to_q8_1
    {
        let blocks_per_row = cols / 32;
        let gres6 = dev.create_f32(&res_init);
        let gx_q8_qs = dev.empty_u32(rows * blocks_per_row * 8);
        let gx_q8_sc = dev.empty_f32(rows * blocks_per_row);
        let gq5_ref_qs = dev.empty_u32(rows * blocks_per_row * 8);
        let gq5_ref_sc = dev.empty_f32(rows * blocks_per_row);

        norm::fused_post_add_scale_pre_rms_norm_q8_1(
            &dev, &gx, &gw, &gres6, &gpre_w, &gx_q8_qs, &gx_q8_sc, rows, cols, eps, scale5,
        );
        gemv::quantize_f32_to_q8_1(&dev, &gnorm5, &gq5_ref_qs, &gq5_ref_sc, rows, cols);

        let got6_res = dev.read_f32(&gres6).unwrap();
        let got6_qs = dev.read_u32(&gx_q8_qs).unwrap();
        let got6_sc = dev.read_f32(&gx_q8_sc).unwrap();
        let ref_qs = dev.read_u32(&gq5_ref_qs).unwrap();
        let ref_sc = dev.read_f32(&gq5_ref_sc).unwrap();

        for i in 0..(rows * cols) {
            assert!(
                (got6_res[i] - got5_res[i]).abs() < 1e-4,
                "q8_1 norm residual mismatch at {i}: {} vs {}",
                got6_res[i],
                got5_res[i]
            );
        }
        for b in 0..(rows * blocks_per_row) {
            let d = got6_sc[b];
            assert!(
                (d - ref_sc[b]).abs() < 1e-4,
                "q8_1 scale mismatch at blk {b}: {d} vs {}",
                ref_sc[b]
            );
            for w_i in 0..8usize {
                let word = got6_qs[b * 8 + w_i];
                let ref_word = ref_qs[b * 8 + w_i];
                for lane in 0..4usize {
                    let q = ((word >> (lane * 8)) & 0xFF) as i8;
                    let rq = ((ref_word >> (lane * 8)) & 0xFF) as i8;
                    assert!(
                        (q as i32 - rq as i32).abs() <= 1,
                        "q8_1 quant step mismatch blk={b} word={w_i} lane={lane}: {q} vs {rq}"
                    );
                    let col = (b % blocks_per_row) * 32 + w_i * 4 + lane;
                    let r = b / blocks_per_row;
                    let deq = (q as f32) * d;
                    let expected = got5_norm[r * cols + col];
                    assert!(
                        (deq - expected).abs() < 0.03f32,
                        "q8_1 dequant mismatch at r={r} c={col}: {deq} vs {expected}"
                    );
                }
            }
        }
    }

    // 6) Fused Q4_0 Gate+Up+GeGLU (rows=65) and PLE Gate+GeLU-Mul (rows=256)
    {
        let k_cols = 256usize;
        let m_inter = 65usize;
        let wg: Vec<f32> = (0..m_inter * k_cols)
            .map(|i| ((i as f32) * 0.031).sin() * 0.6)
            .collect();
        let wu: Vec<f32> = (0..m_inter * k_cols)
            .map(|i| ((i as f32) * 0.043).cos() * 0.6)
            .collect();
        let mut raw_g = Vec::new();
        let mut raw_u = Vec::new();
        for r in 0..m_inter {
            raw_g.extend_from_slice(&quantize_q4_0_row(&wg[r * k_cols..(r + 1) * k_cols]).unwrap());
            raw_u.extend_from_slice(&quantize_q4_0_row(&wu[r * k_cols..(r + 1) * k_cols]).unwrap());
        }
        let x_in: Vec<f32> = (0..k_cols).map(|i| ((i as f32) * 0.07).sin()).collect();
        let gx_in = dev.create_f32(&x_in);
        let rep_g = repack_q4_0(&raw_g, m_inter, k_cols).unwrap();
        let rep_u = repack_q4_0(&raw_u, m_inter, k_cols).unwrap();
        let go_geglu = dev.empty_f32(m_inter);
        gemv::gemv_q4_0_soa_gate_up_geglu_b1(
            &dev,
            &dev.create_u32(&rep_g.qs),
            &dev.create_u32(&rep_g.scales),
            &dev.create_u32(&rep_u.qs),
            &dev.create_u32(&rep_u.scales),
            &gx_in,
            &go_geglu,
            m_inter,
            k_cols,
            rep_g.scales_per_row_u32,
        );
        let got_geglu = dev.read_f32(&go_geglu).unwrap();
        let bpr4 = (k_cols / 32) * 18;
        let mut dg = vec![0.0f32; k_cols];
        let mut du = vec![0.0f32; k_cols];
        for r in 0..m_inter {
            dequantize_row(DType::Q4_0, &raw_g[r * bpr4..(r + 1) * bpr4], &mut dg).unwrap();
            dequantize_row(DType::Q4_0, &raw_u[r * bpr4..(r + 1) * bpr4], &mut du).unwrap();
            let sg: f32 = dg.iter().zip(x_in.iter()).map(|(a, b)| a * b).sum();
            let su: f32 = du.iter().zip(x_in.iter()).map(|(a, b)| a * b).sum();
            let gelu = 0.5 * sg * (1.0 + (c_gelu * (sg + 0.044715 * sg * sg * sg)).tanh());
            assert!((got_geglu[r] - gelu * su).abs() < 2e-3);
        }

        let m_ple = 256usize;
        let wp: Vec<f32> = (0..m_ple * k_cols)
            .map(|i| ((i as f32) * 0.027).sin() * 0.5)
            .collect();
        let mut raw_p = Vec::new();
        for r in 0..m_ple {
            raw_p.extend_from_slice(&quantize_q4_0_row(&wp[r * k_cols..(r + 1) * k_cols]).unwrap());
        }
        let rep_p = repack_q4_0(&raw_p, m_ple, k_cols).unwrap();
        let ple_off = 17usize;
        let ple_vec: Vec<f32> = (0..ple_off + m_ple + 8)
            .map(|i| ((i as f32) * 0.11).cos())
            .collect();
        let go_ple = dev.empty_f32(m_ple);
        gemv::gemv_q4_0_soa_ple_gate_mul_b1(
            &dev,
            &dev.create_u32(&rep_p.qs),
            &dev.create_u32(&rep_p.scales),
            &gx_in,
            &dev.create_f32(&ple_vec),
            &go_ple,
            m_ple,
            k_cols,
            rep_p.scales_per_row_u32,
            ple_off,
        );
        let got_ple2 = dev.read_f32(&go_ple).unwrap();
        let mut dp = vec![0.0f32; k_cols];
        for r in 0..m_ple {
            dequantize_row(DType::Q4_0, &raw_p[r * bpr4..(r + 1) * bpr4], &mut dp).unwrap();
            let sp: f32 = dp.iter().zip(x_in.iter()).map(|(a, b)| a * b).sum();
            let gelu = 0.5 * sp * (1.0 + (c_gelu * (sp + 0.044715 * sp * sp * sp)).tanh());
            assert!((got_ple2[r] - gelu * ple_vec[ple_off + r]).abs() < 2e-3);
        }
    }

    // 7) Decode plane-only FlashAttention (hd=256 and hd=512, F16 and Q8_0 KV cache)
    let kv_len = 9usize;
    let blk_size = 16usize;
    let bt = dev.create_u32(&[0u32]);
    for &d_head in &[256usize, 512usize] {
        for &kv_q8 in &[false, true] {
            let attn_nh = 4usize;
            let attn_nkv = 2usize;
            let row_stride_u32 = if kv_q8 { (d_head / 32) * 9 } else { d_head / 2 };
            let q_vec: Vec<f32> = (0..attn_nh * d_head)
                .map(|i| ((i as f32) * 0.05).sin())
                .collect();
            let mut k_cache = vec![0u32; blk_size * attn_nkv * row_stride_u32];
            let mut v_cache = vec![0u32; blk_size * attn_nkv * row_stride_u32];
            let mut k_ref = vec![0.0f32; kv_len * attn_nkv * d_head];
            let mut v_ref = vec![0.0f32; kv_len * attn_nkv * d_head];
            for t in 0..kv_len {
                for kh in 0..attn_nkv {
                    let base = (t * attn_nkv + kh) * row_stride_u32;
                    let kv_row_k: Vec<f32> = (0..d_head)
                        .map(|d| ((t * 17 + kh * 7 + d) as f32 * 0.03).sin() * 0.7)
                        .collect();
                    let kv_row_v: Vec<f32> = (0..d_head)
                        .map(|d| ((t * 13 + kh * 11 + d) as f32 * 0.04).cos() * 0.7)
                        .collect();
                    if !kv_q8 {
                        for p in 0..(d_head / 2) {
                            let k0 = f32_to_f16_bits(kv_row_k[p * 2]);
                            let k1 = f32_to_f16_bits(kv_row_k[p * 2 + 1]);
                            let v0 = f32_to_f16_bits(kv_row_v[p * 2]);
                            let v1 = f32_to_f16_bits(kv_row_v[p * 2 + 1]);
                            k_cache[base + p] = (k0 as u32) | ((k1 as u32) << 16);
                            v_cache[base + p] = (v0 as u32) | ((v1 as u32) << 16);
                            k_ref[(t * attn_nkv + kh) * d_head + p * 2] =
                                half::f16::from_bits(k0).to_f32();
                            k_ref[(t * attn_nkv + kh) * d_head + p * 2 + 1] =
                                half::f16::from_bits(k1).to_f32();
                            v_ref[(t * attn_nkv + kh) * d_head + p * 2] =
                                half::f16::from_bits(v0).to_f32();
                            v_ref[(t * attn_nkv + kh) * d_head + p * 2 + 1] =
                                half::f16::from_bits(v1).to_f32();
                        }
                    } else {
                        for sub in 0..(d_head / 32) {
                            let ks = 0.05f32;
                            let vs = 0.04f32;
                            let ks_b = f32_to_f16_bits(ks);
                            let vs_b = f32_to_f16_bits(vs);
                            k_cache[base + sub * 9] = ks_b as u32;
                            v_cache[base + sub * 9] = vs_b as u32;
                            let ks_f = half::f16::from_bits(ks_b).to_f32();
                            let vs_f = half::f16::from_bits(vs_b).to_f32();
                            for w in 0..8 {
                                let mut kw = 0u32;
                                let mut vw = 0u32;
                                for b_i in 0..4 {
                                    let d = sub * 32 + w * 4 + b_i;
                                    let ki =
                                        (kv_row_k[d] / ks_f).round().clamp(-127.0, 127.0) as i8;
                                    let vi =
                                        (kv_row_v[d] / vs_f).round().clamp(-127.0, 127.0) as i8;
                                    kw |= ((ki as u8) as u32) << (b_i * 8);
                                    vw |= ((vi as u8) as u32) << (b_i * 8);
                                    k_ref[(t * attn_nkv + kh) * d_head + d] = (ki as f32) * ks_f;
                                    v_ref[(t * attn_nkv + kh) * d_head + d] = (vi as f32) * vs_f;
                                }
                                k_cache[base + sub * 9 + 1 + w] = kw;
                                v_cache[base + sub * 9 + 1 + w] = vw;
                            }
                        }
                    }
                }
            }
            let gq = dev.create_f32(&q_vec);
            let gk = dev.create_u32(&k_cache);
            let gv = dev.create_u32(&v_cache);
            let go = dev.empty_f32(attn_nh * d_head);
            let sc = 1.0f32 / (d_head as f32).sqrt();
            attention::flash_attention_ex(
                &dev,
                &gq,
                &bt,
                &gk,
                &gv,
                &go,
                kv_len - 1,
                1,
                attn_nh,
                attn_nkv,
                d_head,
                blk_size,
                row_stride_u32,
                kv_q8,
                attention::AttnConfig {
                    scale: sc,
                    window_size: 4,
                    sinks: None,
                },
            );
            let gpu_attn = dev.read_f32(&go).unwrap();
            for h_i in 0..attn_nh {
                let kh = h_i / (attn_nh / attn_nkv);
                let qh = &q_vec[h_i * d_head..(h_i + 1) * d_head];
                let t_min = kv_len - 4;
                let mut scores = Vec::new();
                let mut mx = f32::NEG_INFINITY;
                for t in t_min..kv_len {
                    let kr = &k_ref[(t * attn_nkv + kh) * d_head..(t * attn_nkv + kh + 1) * d_head];
                    let s: f32 = qh.iter().zip(kr.iter()).map(|(a, b)| a * b).sum::<f32>() * sc;
                    mx = mx.max(s);
                    scores.push(s);
                }
                let exps: Vec<f32> = scores.iter().map(|s| (s - mx).exp()).collect();
                let sum_e: f32 = exps.iter().sum();
                for d in 0..d_head {
                    let mut ref_v = 0.0f32;
                    for (idx, t) in (t_min..kv_len).enumerate() {
                        ref_v += (exps[idx] / sum_e) * v_ref[(t * attn_nkv + kh) * d_head + d];
                    }
                    assert!(
                        (gpu_attn[h_i * d_head + d] - ref_v).abs() < 5e-3,
                        "decode attn hd={d_head} q8={kv_q8} h={h_i} d={d}: {} vs {ref_v}",
                        gpu_attn[h_i * d_head + d]
                    );
                }
            }
        }
    }

    // 8) Half-plane Q4_0 (cols=256), Vec4 Q4_0 (cols=2048), and Vec4 Q8_0 (cols=1024) GEMV parity
    for &(m_rows, k_cols, is_q8) in &[
        (65usize, 256usize, false),
        (65usize, 2048usize, false),
        (65usize, 1024usize, true),
    ] {
        let weights: Vec<f32> = (0..m_rows * k_cols)
            .map(|i| ((i as f32) * 0.021).sin() * 0.6)
            .collect();
        let x_in: Vec<f32> = (0..k_cols).map(|i| ((i as f32) * 0.033).cos()).collect();
        let gx_in = dev.create_f32(&x_in);
        let gout = dev.empty_f32(m_rows);
        if !is_q8 {
            let mut raw = Vec::with_capacity(m_rows * (k_cols / 32) * 18);
            for r in 0..m_rows {
                raw.extend_from_slice(
                    &quantize_q4_0_row(&weights[r * k_cols..(r + 1) * k_cols]).unwrap(),
                );
            }
            let rep = repack_q4_0(&raw, m_rows, k_cols).unwrap();
            gemv::gemv_q4_0_soa(
                &dev,
                &dev.create_u32(&rep.qs),
                &dev.create_u32(&rep.scales),
                &gx_in,
                &gout,
                m_rows,
                k_cols,
                rep.scales_per_row_u32,
                1,
            );
            let gpu = dev.read_f32(&gout).unwrap();
            let bpr = (k_cols / 32) * 18;
            let mut deq = vec![0.0f32; k_cols];
            for r in 0..m_rows {
                dequantize_row(DType::Q4_0, &raw[r * bpr..(r + 1) * bpr], &mut deq).unwrap();
                let cpu_dot: f32 = deq.iter().zip(x_in.iter()).map(|(a, b)| a * b).sum();
                assert!(
                    (gpu[r] - cpu_dot).abs() < 5e-3,
                    "q4 vec4/hp r={r} k={k_cols}"
                );
            }
        } else {
            let mut raw = Vec::with_capacity(m_rows * (k_cols / 32) * 34);
            for r in 0..m_rows {
                raw.extend_from_slice(
                    &quantize_q8_0_row(&weights[r * k_cols..(r + 1) * k_cols]).unwrap(),
                );
            }
            let rep = repack_q8_0(&raw, m_rows, k_cols).unwrap();
            gemv::gemv_q8_0_soa(
                &dev,
                &dev.create_u32(&rep.qs),
                &dev.create_u32(&rep.scales),
                &gx_in,
                &gout,
                m_rows,
                k_cols,
                rep.scales_per_row_u32,
                1,
            );
            let gpu = dev.read_f32(&gout).unwrap();
            let bpr = (k_cols / 32) * 34;
            let mut deq = vec![0.0f32; k_cols];
            for r in 0..m_rows {
                dequantize_row(DType::Q8_0, &raw[r * bpr..(r + 1) * bpr], &mut deq).unwrap();
                let cpu_dot: f32 = deq.iter().zip(x_in.iter()).map(|(a, b)| a * b).sum();
                assert!((gpu[r] - cpu_dot).abs() < 3e-2, "q8 vec4 r={r} k={k_cols}");
            }
        }
    }

    // 9) packed QKV fused RoPE + KV write parity vs separate Q/K/V path
    for &kv_q8 in &[false, true] {
        let p_batch = 2usize;
        let p_nh = 4usize;
        let p_nkv = 2usize;
        let p_hd = 64usize;
        let p_bs = 16usize;
        let rs_u32 = if kv_q8 { (p_hd / 32) * 9 } else { p_hd / 2 };
        let qv: Vec<f32> = (0..p_batch * p_nh * p_hd)
            .map(|i| ((i as f32) * 0.05).sin())
            .collect();
        let kv: Vec<f32> = (0..p_batch * p_nkv * p_hd)
            .map(|i| ((i as f32) * 0.07).cos())
            .collect();
        let vv: Vec<f32> = (0..p_batch * p_nkv * p_hd)
            .map(|i| ((i as f32) * 0.09).sin())
            .collect();
        let qnw2: Vec<f32> = (0..p_hd)
            .map(|i| 0.9 + 0.1 * (i as f32 * 0.1).sin())
            .collect();
        let knw2: Vec<f32> = (0..p_hd)
            .map(|i| 1.1 - 0.1 * (i as f32 * 0.1).cos())
            .collect();
        let mut packed = Vec::with_capacity(p_batch * (p_nh + 2 * p_nkv) * p_hd);
        for b in 0..p_batch {
            packed.extend_from_slice(&qv[b * p_nh * p_hd..(b + 1) * p_nh * p_hd]);
            packed.extend_from_slice(&kv[b * p_nkv * p_hd..(b + 1) * p_nkv * p_hd]);
            packed.extend_from_slice(&vv[b * p_nkv * p_hd..(b + 1) * p_nkv * p_hd]);
        }
        let gq_sep = dev.create_f32(&qv);
        let gk_sep = dev.create_f32(&kv);
        let gv_sep = dev.create_f32(&vv);
        let gq_pk = dev.empty_f32(p_batch * p_nh * p_hd);
        let g_qkv = dev.create_f32(&packed);
        let gqn = dev.create_f32(&qnw2);
        let gkn = dev.create_f32(&knw2);
        let zeros_kv = vec![0u32; p_bs * p_nkv * rs_u32];
        let kc_sep = dev.create_u32(&zeros_kv);
        let vc_sep = dev.create_u32(&zeros_kv);
        let kc_pk = dev.create_u32(&zeros_kv);
        let vc_pk = dev.create_u32(&zeros_kv);
        let mut rcfg_kv = rope::RopeConfig::standard(p_hd, 10000.0, true);
        rcfg_kv.v_rms_norm = true;
        rope::fused_rope_kv_write_ex(
            &dev,
            &gq_sep,
            &gk_sep,
            &gv_sep,
            Some(&gqn),
            Some(&gkn),
            &bt,
            &kc_sep,
            &vc_sep,
            2,
            p_batch,
            p_nh,
            p_nkv,
            p_hd,
            p_bs,
            rs_u32,
            eps,
            kv_q8,
            rcfg_kv,
        );
        rope::fused_rope_kv_write_packed_qkv(
            &dev,
            &g_qkv,
            &gq_pk,
            Some(&gqn),
            Some(&gkn),
            &bt,
            &kc_pk,
            &vc_pk,
            2,
            p_batch,
            p_nh,
            p_nkv,
            p_hd,
            p_bs,
            rs_u32,
            eps,
            kv_q8,
            rcfg_kv,
        );
        assert!(
            max_abs_diff(
                &dev.read_f32(&gq_pk).unwrap(),
                &dev.read_f32(&gq_sep).unwrap()
            ) < 1e-5
        );
        assert_eq!(
            dev.read_u32(&kc_pk).unwrap(),
            dev.read_u32(&kc_sep).unwrap()
        );
        assert_eq!(
            dev.read_u32(&vc_pk).unwrap(),
            dev.read_u32(&vc_sep).unwrap()
        );
    }

    // 10) Multi-batch plane FlashAttention & Split-KV FlashDecoding parity (kv_len=80, Q8_0)
    {
        let sp_kv_len = 80usize;
        let sp_bs = 16usize;
        let n_blk = sp_kv_len.div_ceil(sp_bs);
        let sp_bt = dev.create_u32(&(0..n_blk as u32).collect::<Vec<u32>>());
        for &d_head in &[64usize, 128usize, 256usize, 512usize] {
            let nh_s = 4usize;
            let nkv_s = 2usize;
            let rs_u32 = (d_head / 32) * 9;
            let mut kc = vec![0u32; n_blk * sp_bs * nkv_s * rs_u32];
            let mut vc = vec![0u32; n_blk * sp_bs * nkv_s * rs_u32];
            let mut k_ref = vec![0.0f32; sp_kv_len * nkv_s * d_head];
            let mut v_ref = vec![0.0f32; sp_kv_len * nkv_s * d_head];
            for t in 0..sp_kv_len {
                for kh in 0..nkv_s {
                    let base = (t * nkv_s + kh) * rs_u32;
                    for sub in 0..(d_head / 32) {
                        let sb = f32_to_f16_bits(0.05);
                        let sf = half::f16::from_bits(sb).to_f32();
                        kc[base + sub * 9] = sb as u32;
                        vc[base + sub * 9] = sb as u32;
                        for w in 0..8 {
                            let mut kw = 0u32;
                            let mut vw = 0u32;
                            for bi in 0..4 {
                                let d = sub * 32 + w * 4 + bi;
                                let ki = (((t * 13 + kh * 5 + d) % 31) as i32 - 15) as i8;
                                let vi = (((t * 17 + kh * 7 + d) % 31) as i32 - 15) as i8;
                                kw |= ((ki as u8) as u32) << (bi * 8);
                                vw |= ((vi as u8) as u32) << (bi * 8);
                                k_ref[(t * nkv_s + kh) * d_head + d] = (ki as f32) * sf;
                                v_ref[(t * nkv_s + kh) * d_head + d] = (vi as f32) * sf;
                            }
                            kc[base + sub * 9 + 1 + w] = kw;
                            vc[base + sub * 9 + 1 + w] = vw;
                        }
                    }
                }
            }
            let q_sp: Vec<f32> = (0..nh_s * d_head)
                .map(|i| ((i as f32) * 0.03).sin())
                .collect();
            let split_scratch = dev.empty_f32(8 * nh_s * (d_head + 2));
            let go_sp = dev.empty_f32(nh_s * d_head);
            let sc = 1.0f32 / (d_head as f32).sqrt();
            attention::flash_attention_ex_with_split(
                &dev,
                &dev.create_f32(&q_sp),
                &sp_bt,
                &dev.create_u32(&kc),
                &dev.create_u32(&vc),
                &go_sp,
                Some(&split_scratch),
                sp_kv_len - 1,
                1,
                nh_s,
                nkv_s,
                d_head,
                sp_bs,
                rs_u32,
                true,
                attention::AttnConfig {
                    scale: sc,
                    window_size: 0,
                    sinks: None,
                },
            );
            let got_sp = dev.read_f32(&go_sp).unwrap();
            for h_i in 0..nh_s {
                let kh = h_i / (nh_s / nkv_s);
                let qh = &q_sp[h_i * d_head..(h_i + 1) * d_head];
                let mut scores = Vec::with_capacity(sp_kv_len);
                let mut mx = f32::NEG_INFINITY;
                for t in 0..sp_kv_len {
                    let kr = &k_ref[(t * nkv_s + kh) * d_head..(t * nkv_s + kh + 1) * d_head];
                    let s = qh.iter().zip(kr.iter()).map(|(a, b)| a * b).sum::<f32>() * sc;
                    mx = mx.max(s);
                    scores.push(s);
                }
                let exps: Vec<f32> = scores.iter().map(|s| (s - mx).exp()).collect();
                let se: f32 = exps.iter().sum();
                for d in 0..d_head {
                    let rv: f32 = (0..sp_kv_len)
                        .map(|t| (exps[t] / se) * v_ref[(t * nkv_s + kh) * d_head + d])
                        .sum();
                    assert!((got_sp[h_i * d_head + d] - rv).abs() < 5e-3);
                }
            }
            // Also verify tiled prefill (`batch = 18`) for `d_head`
            let p_batch = 18usize;
            let p_start = sp_kv_len - p_batch;
            let q_prefill: Vec<f32> = (0..p_batch * nh_s * d_head)
                .map(|i| ((i as f32) * 0.021).cos())
                .collect();
            let go_pf = dev.empty_f32(p_batch * nh_s * d_head);
            attention::flash_attention_ex_with_split(
                &dev,
                &dev.create_f32(&q_prefill),
                &sp_bt,
                &dev.create_u32(&kc),
                &dev.create_u32(&vc),
                &go_pf,
                None,
                p_start,
                p_batch,
                nh_s,
                nkv_s,
                d_head,
                sp_bs,
                rs_u32,
                true,
                attention::AttnConfig {
                    scale: sc,
                    window_size: 0,
                    sinks: None,
                },
            );
            let got_pf = dev.read_f32(&go_pf).unwrap();
            for b_i in 0..p_batch {
                let kv_len_b = p_start + b_i + 1;
                for h_i in 0..nh_s {
                    let kh = h_i / (nh_s / nkv_s);
                    let qh =
                        &q_prefill[(b_i * nh_s + h_i) * d_head..(b_i * nh_s + h_i + 1) * d_head];
                    let mut scores = Vec::with_capacity(kv_len_b);
                    let mut mx = f32::NEG_INFINITY;
                    for t in 0..kv_len_b {
                        let kr = &k_ref[(t * nkv_s + kh) * d_head..(t * nkv_s + kh + 1) * d_head];
                        let s = qh.iter().zip(kr.iter()).map(|(a, b)| a * b).sum::<f32>() * sc;
                        mx = mx.max(s);
                        scores.push(s);
                    }
                    let exps: Vec<f32> = scores.iter().map(|s| (s - mx).exp()).collect();
                    let se: f32 = exps.iter().sum();
                    for d in 0..d_head {
                        let rv: f32 = (0..kv_len_b)
                            .map(|t| (exps[t] / se) * v_ref[(t * nkv_s + kh) * d_head + d])
                            .sum();
                        assert!(
                            (got_pf[(b_i * nh_s + h_i) * d_head + d] - rv).abs() < 5e-3,
                            "prefill d_head={d_head} b={b_i} h={h_i} d={d}"
                        );
                    }
                }
            }
        }
    }

    // 11) Fused Q8_0 Gate+Up+GeGLU GEMV parity (batch=1)
    {
        let m_rows = 65usize;
        let k_cols = 1024usize;
        let x_in: Vec<f32> = (0..k_cols)
            .map(|i| ((i as f32) * 0.029).cos() * 0.7)
            .collect();
        let w_gate: Vec<f32> = (0..m_rows * k_cols)
            .map(|i| ((i as f32) * 0.017).sin() * 0.45)
            .collect();
        let w_up: Vec<f32> = (0..m_rows * k_cols)
            .map(|i| ((i as f32) * 0.023).cos() * 0.45)
            .collect();

        let quant_mat = |w: &[f32]| -> (crate::core::RepackedQ8_0, Vec<u8>) {
            let mut raw = Vec::with_capacity(m_rows * (k_cols / 32) * 34);
            for r in 0..m_rows {
                raw.extend_from_slice(
                    &quantize_q8_0_row(&w[r * k_cols..(r + 1) * k_cols]).unwrap(),
                );
            }
            let rep = repack_q8_0(&raw, m_rows, k_cols).unwrap();
            (rep, raw)
        };
        let (rep_g, raw_g) = quant_mat(&w_gate);
        let (rep_u, raw_u) = quant_mat(&w_up);

        let gx_in = dev.create_f32(&x_in);
        let gout = dev.empty_f32(m_rows);
        gemv::gemv_q8_0_soa_gate_up_geglu_b1(
            &dev,
            &dev.create_u32(&rep_g.qs),
            &dev.create_u32(&rep_g.scales),
            &dev.create_u32(&rep_u.qs),
            &dev.create_u32(&rep_u.scales),
            &gx_in,
            &gout,
            m_rows,
            k_cols,
            rep_g.scales_per_row_u32,
        );
        let gpu = dev.read_f32(&gout).unwrap();
        let bpr = (k_cols / 32) * 34;
        let mut deq_g = vec![0.0f32; k_cols];
        let mut deq_u = vec![0.0f32; k_cols];
        for r in 0..m_rows {
            dequantize_row(DType::Q8_0, &raw_g[r * bpr..(r + 1) * bpr], &mut deq_g).unwrap();
            dequantize_row(DType::Q8_0, &raw_u[r * bpr..(r + 1) * bpr], &mut deq_u).unwrap();
            let dot_g: f32 = deq_g.iter().zip(x_in.iter()).map(|(a, b)| a * b).sum();
            let dot_u: f32 = deq_u.iter().zip(x_in.iter()).map(|(a, b)| a * b).sum();
            let s = 0.797_884_6_f32 * dot_g * (1.0 + 0.044_715_f32 * dot_g * dot_g);
            let gelu = 0.5 * dot_g * (1.0 + s.tanh());
            let cpu_val = gelu * dot_u;
            assert!(
                (gpu[r] - cpu_val).abs() < 6e-2,
                "q8_0 gate_up_geglu r={r} gpu={} cpu={cpu_val}",
                gpu[r]
            );
        }
    }

    // 12) Q8_0 SoA GEMM & K-staggered GEMV parity (non-multiples of 64/128 + WMMA bf16/f16)
    for &k_cols in &[256usize, 1024usize] {
        let m_batch = 70usize;
        let n_rows = 130usize;
        let w: Vec<f32> = (0..n_rows * k_cols)
            .map(|i| ((i as f32) * 0.019).sin() * 0.4)
            .collect();
        let x_in: Vec<f32> = (0..m_batch * k_cols)
            .map(|i| ((i as f32) * 0.031).cos() * 0.6)
            .collect();
        let mut raw = Vec::with_capacity(n_rows * (k_cols / 32) * 34);
        for r in 0..n_rows {
            raw.extend_from_slice(&quantize_q8_0_row(&w[r * k_cols..(r + 1) * k_cols]).unwrap());
        }
        let rep = repack_q8_0(&raw, n_rows, k_cols).unwrap();
        let gout = dev.empty_f32(m_batch * n_rows);
        gemm::gemm_q8_0_soa(
            &dev,
            &dev.create_u32(&rep.qs),
            &dev.create_u32(&rep.scales),
            &dev.create_f32(&x_in),
            &gout,
            m_batch,
            n_rows,
            k_cols,
            rep.scales_per_row_u32,
        );
        let gpu = dev.read_f32(&gout).unwrap();
        let bpr = (k_cols / 32) * 34;
        let mut deq_w = vec![0.0f32; n_rows * k_cols];
        for r in 0..n_rows {
            dequantize_row(
                DType::Q8_0,
                &raw[r * bpr..(r + 1) * bpr],
                &mut deq_w[r * k_cols..(r + 1) * k_cols],
            )
            .unwrap();
        }
        let mut max_err = 0.0f32;
        for b in 0..m_batch {
            for r in 0..n_rows {
                let xr = &x_in[b * k_cols..(b + 1) * k_cols];
                let wr = &deq_w[r * k_cols..(r + 1) * k_cols];
                let cpu_val: f32 = xr.iter().zip(wr.iter()).map(|(a, b)| a * b).sum();
                max_err = max_err.max((gpu[b * n_rows + r] - cpu_val).abs());
            }
        }
        assert!(
            max_err < 3e-1,
            "gemm_q8_0_soa max_err={max_err} (k={k_cols}, f16={}, bf16={})",
            dev.supports_cmma_f16_f32,
            dev.supports_cmma_bf16_f32
        );
    }
    {
        let m_rows = 65usize;
        let k_cols = 8192usize;
        let w: Vec<f32> = (0..m_rows * k_cols)
            .map(|i| ((i as f32) * 0.017).sin() * 0.35)
            .collect();
        let x_in: Vec<f32> = (0..k_cols)
            .map(|i| ((i as f32) * 0.023).cos() * 0.5)
            .collect();
        let mut raw = Vec::with_capacity(m_rows * (k_cols / 32) * 34);
        for r in 0..m_rows {
            raw.extend_from_slice(&quantize_q8_0_row(&w[r * k_cols..(r + 1) * k_cols]).unwrap());
        }
        let rep = repack_q8_0(&raw, m_rows, k_cols).unwrap();
        let gout = dev.empty_f32(m_rows);
        gemv::gemv_q8_0_soa(
            &dev,
            &dev.create_u32(&rep.qs),
            &dev.create_u32(&rep.scales),
            &dev.create_f32(&x_in),
            &gout,
            m_rows,
            k_cols,
            rep.scales_per_row_u32,
            1,
        );
        let gpu = dev.read_f32(&gout).unwrap();
        let bpr = (k_cols / 32) * 34;
        let mut deq = vec![0.0f32; k_cols];
        for r in 0..m_rows {
            dequantize_row(DType::Q8_0, &raw[r * bpr..(r + 1) * bpr], &mut deq).unwrap();
            let cpu_dot: f32 = deq.iter().zip(x_in.iter()).map(|(a, b)| a * b).sum();
            assert!(
                (gpu[r] - cpu_dot).abs() < 1e-1,
                "q8 coalesced_pair r={r} gpu={} cpu={cpu_dot}",
                gpu[r]
            );
        }
    }

    // 13) Q8_1 quant + dp4a GEMV (quad + K-staggered pair + GateUpGeGLU) & Split-K GEMM parity
    if dev.supports_f16 {
        for &k_cols in &[1024usize, 8192usize] {
            let m_rows = 65usize;
            let w: Vec<f32> = (0..m_rows * k_cols)
                .map(|i| ((i as f32) * 0.017).sin() * 0.35)
                .collect();
            let x_in: Vec<f32> = (0..k_cols)
                .map(|i| ((i as f32) * 0.029).cos() * 0.65)
                .collect();
            let mut raw = Vec::with_capacity(m_rows * (k_cols / 32) * 34);
            for r in 0..m_rows {
                raw.extend_from_slice(
                    &quantize_q8_0_row(&w[r * k_cols..(r + 1) * k_cols]).unwrap(),
                );
            }
            let rep = repack_q8_0(&raw, m_rows, k_cols).unwrap();
            let x_qs = dev.empty_u32((k_cols / 4).next_multiple_of(4));
            let x_scales = dev.empty_f32(k_cols / 32);
            let g_qs = dev.create_u32(&rep.qs);
            let g_sc = dev.create_u32(&rep.scales);
            let gx_f32 = dev.create_f32(&x_in);
            gemv::quantize_f32_to_q8_1(&dev, &gx_f32, &x_qs, &x_scales, 1, k_cols);
            let bpr = (k_cols / 32) * 34;
            let mut deq = vec![0.0f32; k_cols];
            let mut cpu_dots = vec![0.0f32; m_rows];
            for (r, slot) in cpu_dots.iter_mut().enumerate().take(m_rows) {
                dequantize_row(DType::Q8_0, &raw[r * bpr..(r + 1) * bpr], &mut deq).unwrap();
                *slot = deq.iter().zip(x_in.iter()).map(|(a, b)| a * b).sum();
            }

            for rpp in [1u32, 2, 4] {
                let gout = dev.empty_f32(m_rows);
                let cdim = (dev.profile.plane_dim * if rpp == 2 { 1 } else { 4 })
                    .max(dev.profile.plane_dim);
                gemv::gemv_q8_0_q8_1_b1_with_rpp(
                    &dev,
                    &g_qs,
                    &g_sc,
                    &x_qs,
                    &x_scales,
                    &gout,
                    m_rows,
                    k_cols,
                    k_cols / 4,
                    rep.scales_per_row_u32,
                    rpp,
                    cdim,
                );
                let gpu = dev.read_f32(&gout).unwrap();
                let max_err = gpu
                    .iter()
                    .zip(cpu_dots.iter())
                    .map(|(a, b)| (a - b).abs())
                    .fold(0.0f32, f32::max);
                assert!(
                    max_err < 3e-1,
                    "gemv_q8_0_q8_1_b1 rpp={rpp} k={k_cols} max_err={max_err}"
                );

                let gout_f16s = dev.empty_f32(m_rows);
                gemv::gemv_q8_0_soa_f16s_b1_with_rpp(
                    &dev,
                    &g_qs,
                    &g_sc,
                    &gx_f32,
                    &gout_f16s,
                    m_rows,
                    k_cols,
                    k_cols / 4,
                    rep.scales_per_row_u32,
                    rpp,
                    cdim,
                );
                let gpu_f16s = dev.read_f32(&gout_f16s).unwrap();
                let max_err_f16s = gpu_f16s
                    .iter()
                    .zip(cpu_dots.iter())
                    .map(|(a, b)| (a - b).abs())
                    .fold(0.0f32, f32::max);
                assert!(
                    max_err_f16s < 1e-1,
                    "gemv_q8_0_soa_f16s_b1 rpp={rpp} k={k_cols} max_err={max_err_f16s}"
                );
            }
        }

        {
            let m_rows = 65usize;
            let k_cols = 1024usize;
            let x_in: Vec<f32> = (0..k_cols)
                .map(|i| ((i as f32) * 0.031).cos() * 0.65)
                .collect();
            let wg: Vec<f32> = (0..m_rows * k_cols)
                .map(|i| ((i as f32) * 0.013).sin() * 0.4)
                .collect();
            let wu: Vec<f32> = (0..m_rows * k_cols)
                .map(|i| ((i as f32) * 0.021).cos() * 0.4)
                .collect();
            let quant_m = |w: &[f32]| -> (crate::core::RepackedQ8_0, Vec<u8>) {
                let mut raw = Vec::with_capacity(m_rows * (k_cols / 32) * 34);
                for r in 0..m_rows {
                    raw.extend_from_slice(
                        &quantize_q8_0_row(&w[r * k_cols..(r + 1) * k_cols]).unwrap(),
                    );
                }
                (repack_q8_0(&raw, m_rows, k_cols).unwrap(), raw)
            };
            let (rep_g, raw_g) = quant_m(&wg);
            let (rep_u, raw_u) = quant_m(&wu);
            let x_qs = dev.empty_u32((k_cols / 4).next_multiple_of(4));
            let x_scales = dev.empty_f32(k_cols / 32);
            gemv::quantize_f32_to_q8_1(&dev, &dev.create_f32(&x_in), &x_qs, &x_scales, 1, k_cols);
            let gout = dev.empty_f32(m_rows);
            gemv::gemv_q8_0_q8_1_gate_up_geglu_b1(
                &dev,
                &dev.create_u32(&rep_g.qs),
                &dev.create_u32(&rep_g.scales),
                &dev.create_u32(&rep_u.qs),
                &dev.create_u32(&rep_u.scales),
                &x_qs,
                &x_scales,
                &gout,
                m_rows,
                k_cols,
                k_cols / 4,
                rep_g.scales_per_row_u32,
            );
            let gpu = dev.read_f32(&gout).unwrap();
            let bpr = (k_cols / 32) * 34;
            let mut deq_g = vec![0.0f32; k_cols];
            let mut deq_u = vec![0.0f32; k_cols];
            let mut max_err = 0.0f32;
            for r in 0..m_rows {
                dequantize_row(DType::Q8_0, &raw_g[r * bpr..(r + 1) * bpr], &mut deq_g).unwrap();
                dequantize_row(DType::Q8_0, &raw_u[r * bpr..(r + 1) * bpr], &mut deq_u).unwrap();
                let dg: f32 = deq_g.iter().zip(x_in.iter()).map(|(a, b)| a * b).sum();
                let du: f32 = deq_u.iter().zip(x_in.iter()).map(|(a, b)| a * b).sum();
                let s = 0.797_884_6_f32 * dg * (1.0 + 0.044_715_f32 * dg * dg);
                let cpu_val = 0.5 * dg * (1.0 + s.tanh()) * du;
                max_err = max_err.max((gpu[r] - cpu_val).abs());
            }
            assert!(
                max_err < 2e-1,
                "gemv_q8_0_q8_1_gate_up_geglu_b1 max_err={max_err}"
            );
        }

        {
            // Fused Gate + Up + GeGLU emitting Q8_1 directly, chained into `gemv_q8_0_q8_1_b1`
            let m_rows = 64usize;
            let k_cols = 1024usize;
            let d_rows = 64usize;
            let x_in: Vec<f32> = (0..k_cols)
                .map(|i| ((i as f32) * 0.031).cos() * 0.65)
                .collect();
            let wg: Vec<f32> = (0..m_rows * k_cols)
                .map(|i| ((i as f32) * 0.013).sin() * 0.4)
                .collect();
            let wu: Vec<f32> = (0..m_rows * k_cols)
                .map(|i| ((i as f32) * 0.021).cos() * 0.4)
                .collect();
            let wd: Vec<f32> = (0..d_rows * m_rows)
                .map(|i| ((i as f32) * 0.019).sin() * 0.3)
                .collect();
            let quant_m =
                |w: &[f32], r_cnt: usize, c_cnt: usize| -> (crate::core::RepackedQ8_0, Vec<u8>) {
                    let mut raw = Vec::with_capacity(r_cnt * (c_cnt / 32) * 34);
                    for r in 0..r_cnt {
                        raw.extend_from_slice(
                            &quantize_q8_0_row(&w[r * c_cnt..(r + 1) * c_cnt]).unwrap(),
                        );
                    }
                    (repack_q8_0(&raw, r_cnt, c_cnt).unwrap(), raw)
                };
            let (rep_g, raw_g) = quant_m(&wg, m_rows, k_cols);
            let (rep_u, raw_u) = quant_m(&wu, m_rows, k_cols);
            let (rep_d, raw_d) = quant_m(&wd, d_rows, m_rows);
            let x_qs = dev.empty_u32((k_cols / 4).next_multiple_of(4));
            let x_scales = dev.empty_f32(k_cols / 32);
            gemv::quantize_f32_to_q8_1(&dev, &dev.create_f32(&x_in), &x_qs, &x_scales, 1, k_cols);
            let out_qs = dev.empty_u32((m_rows / 4).next_multiple_of(4));
            let out_scales = dev.empty_f32(m_rows / 32);
            let g_gqs = dev.create_u32(&rep_g.qs);
            let g_gsc = dev.create_u32(&rep_g.scales);
            let g_uqs = dev.create_u32(&rep_u.qs);
            let g_usc = dev.create_u32(&rep_u.scales);
            gemv::gemv_q8_0_q8_1_gate_up_geglu_q8_1_b1(
                &dev,
                &g_gqs,
                &g_gsc,
                &g_uqs,
                &g_usc,
                &x_qs,
                &x_scales,
                &out_qs,
                &out_scales,
                m_rows,
                k_cols,
                k_cols / 4,
                rep_g.scales_per_row_u32,
            );

            let qs_host = dev.read_u32(&out_qs).unwrap();
            let sc_host = dev.read_f32(&out_scales).unwrap();
            let mut deq_act = vec![0.0f32; m_rows];
            for blk in 0..(m_rows / 32) {
                let d = sc_host[blk];
                for w in 0..8 {
                    let packed = qs_host[blk * 8 + w];
                    for bi in 0..4 {
                        let v_i8 = ((packed >> (bi * 8)) & 0xFF) as u8 as i8;
                        deq_act[blk * 32 + w * 4 + bi] = (v_i8 as f32) * d;
                    }
                }
            }

            let bpr = (k_cols / 32) * 34;
            let mut deq_g = vec![0.0f32; k_cols];
            let mut deq_u = vec![0.0f32; k_cols];
            let mut cpu_act = vec![0.0f32; m_rows];
            let mut act_err = 0.0f32;
            for r in 0..m_rows {
                dequantize_row(DType::Q8_0, &raw_g[r * bpr..(r + 1) * bpr], &mut deq_g).unwrap();
                dequantize_row(DType::Q8_0, &raw_u[r * bpr..(r + 1) * bpr], &mut deq_u).unwrap();
                let dg: f32 = deq_g.iter().zip(x_in.iter()).map(|(a, b)| a * b).sum();
                let du: f32 = deq_u.iter().zip(x_in.iter()).map(|(a, b)| a * b).sum();
                let s = 0.797_884_6_f32 * dg * (1.0 + 0.044_715_f32 * dg * dg);
                let cpu_val = 0.5 * dg * (1.0 + s.tanh()) * du;
                cpu_act[r] = cpu_val;
                act_err = act_err.max((deq_act[r] - cpu_val).abs());
            }
            assert!(
                act_err < 2.5e-1,
                "gemv_q8_0_q8_1_gate_up_geglu_q8_1_b1 act_err={act_err}"
            );

            // Chain into down projection GEMV
            let gout_down = dev.empty_f32(d_rows);
            gemv::gemv_q8_0_q8_1_b1(
                &dev,
                &dev.create_u32(&rep_d.qs),
                &dev.create_u32(&rep_d.scales),
                &out_qs,
                &out_scales,
                &gout_down,
                d_rows,
                m_rows,
                m_rows / 4,
                rep_d.scales_per_row_u32,
            );
            let gpu_down = dev.read_f32(&gout_down).unwrap();
            let d_bpr = (m_rows / 32) * 34;
            let mut deq_d = vec![0.0f32; m_rows];
            let mut down_err = 0.0f32;
            for r in 0..d_rows {
                dequantize_row(DType::Q8_0, &raw_d[r * d_bpr..(r + 1) * d_bpr], &mut deq_d)
                    .unwrap();
                let cpu_val: f32 = deq_d.iter().zip(cpu_act.iter()).map(|(a, b)| a * b).sum();
                down_err = down_err.max((gpu_down[r] - cpu_val).abs());
            }
            assert!(
                down_err < 5e-1,
                "gemv_q8_0_q8_1_gate_up_geglu_q8_1_b1->down err={down_err}"
            );
        }

        for batch in [2usize, 4, 6, 8] {
            let m_rows = 64usize;
            let k_cols = 512usize;
            let d_rows = 64usize;
            let x_in: Vec<f32> = (0..batch * k_cols)
                .map(|i| ((i as f32) * 0.029).cos() * 0.6)
                .collect();
            let wg: Vec<f32> = (0..m_rows * k_cols)
                .map(|i| ((i as f32) * 0.013).sin() * 0.35)
                .collect();
            let wu: Vec<f32> = (0..m_rows * k_cols)
                .map(|i| ((i as f32) * 0.021).cos() * 0.35)
                .collect();
            let wd: Vec<f32> = (0..d_rows * m_rows)
                .map(|i| ((i as f32) * 0.019).sin() * 0.25)
                .collect();
            let quant_m =
                |w: &[f32], r_cnt: usize, c_cnt: usize| -> (crate::core::RepackedQ8_0, Vec<u8>) {
                    let mut raw = Vec::with_capacity(r_cnt * (c_cnt / 32) * 34);
                    for r in 0..r_cnt {
                        raw.extend_from_slice(
                            &quantize_q8_0_row(&w[r * c_cnt..(r + 1) * c_cnt]).unwrap(),
                        );
                    }
                    (repack_q8_0(&raw, r_cnt, c_cnt).unwrap(), raw)
                };
            let (rep_g, raw_g) = quant_m(&wg, m_rows, k_cols);
            let (rep_u, raw_u) = quant_m(&wu, m_rows, k_cols);
            let (rep_d, raw_d) = quant_m(&wd, d_rows, m_rows);
            let x_qs = dev.empty_u32((batch * k_cols / 4).next_multiple_of(4));
            let x_scales = dev.empty_f32(batch * (k_cols / 32));
            gemv::quantize_f32_to_q8_1(
                &dev,
                &dev.create_f32(&x_in),
                &x_qs,
                &x_scales,
                batch,
                k_cols,
            );
            let out_qs = dev.empty_u32((batch * m_rows / 4).next_multiple_of(4));
            let out_scales = dev.empty_f32(batch * (m_rows / 32));
            gemv::gemv_q8_0_q8_1_gate_up_geglu_q8_1_small_batch(
                &dev,
                &dev.create_u32(&rep_g.qs),
                &dev.create_u32(&rep_g.scales),
                &dev.create_u32(&rep_u.qs),
                &dev.create_u32(&rep_u.scales),
                &x_qs,
                &x_scales,
                &out_qs,
                &out_scales,
                m_rows,
                k_cols,
                k_cols / 4,
                rep_g.scales_per_row_u32,
                batch,
            );

            let qs_host = dev.read_u32(&out_qs).unwrap();
            let sc_host = dev.read_f32(&out_scales).unwrap();
            let mut deq_act = vec![0.0f32; batch * m_rows];
            let blks_per_tok = m_rows / 32;
            for t in 0..batch {
                for blk in 0..blks_per_tok {
                    let gb = t * blks_per_tok + blk;
                    let d = sc_host[gb];
                    for w in 0..8 {
                        let packed = qs_host[gb * 8 + w];
                        for bi in 0..4 {
                            let v_i8 = ((packed >> (bi * 8)) & 0xFF) as u8 as i8;
                            deq_act[t * m_rows + blk * 32 + w * 4 + bi] = (v_i8 as f32) * d;
                        }
                    }
                }
            }

            let bpr = (k_cols / 32) * 34;
            let mut deq_g = vec![0.0f32; k_cols];
            let mut deq_u = vec![0.0f32; k_cols];
            let mut cpu_act = vec![0.0f32; batch * m_rows];
            let mut act_err = 0.0f32;
            let mut rel_q_err = 0.0f32;
            let mut max_q8_step = 0.0f32;
            for t in 0..batch {
                let x_tok = &x_in[t * k_cols..(t + 1) * k_cols];
                for r in 0..m_rows {
                    dequantize_row(DType::Q8_0, &raw_g[r * bpr..(r + 1) * bpr], &mut deq_g)
                        .unwrap();
                    dequantize_row(DType::Q8_0, &raw_u[r * bpr..(r + 1) * bpr], &mut deq_u)
                        .unwrap();
                    let dg: f32 = deq_g.iter().zip(x_tok.iter()).map(|(a, b)| a * b).sum();
                    let du: f32 = deq_u.iter().zip(x_tok.iter()).map(|(a, b)| a * b).sum();
                    let s = 0.797_884_6_f32 * dg * (1.0 + 0.044_715_f32 * dg * dg);
                    let cpu_val = 0.5 * dg * (1.0 + s.tanh()) * du;
                    cpu_act[t * m_rows + r] = cpu_val;
                    act_err = act_err.max((deq_act[t * m_rows + r] - cpu_val).abs());
                }
                for blk in 0..blks_per_tok {
                    let base = t * m_rows + blk * 32;
                    let amax = cpu_act[base..base + 32]
                        .iter()
                        .fold(0.0f32, |m, &v| m.max(v.abs()));
                    let d = amax / 127.0;
                    max_q8_step = max_q8_step.max(d);
                    let inv = if amax > 0.0 { 127.0 / amax } else { 0.0 };
                    for j in 0..32 {
                        let cpu_q = (cpu_act[base + j] * inv).round().clamp(-127.0, 127.0) * d;
                        rel_q_err =
                            rel_q_err.max((deq_act[base + j] - cpu_q).abs() / amax.max(1.0));
                    }
                }
            }
            assert!(
                act_err < max_q8_step * 0.75 + 0.25,
                "gemv_q8_0_q8_1_gate_up_geglu_q8_1_small_batch b={batch} act_err={act_err} max_q8_step={max_q8_step}"
            );
            assert!(
                rel_q_err < 1.5e-2,
                "gemv_q8_0_q8_1_gate_up_geglu_q8_1_small_batch b={batch} rel_q_err={rel_q_err}"
            );

            let gout_down = dev.empty_f32(batch * d_rows);
            gemv::gemv_q8_0_q8_1_small_batch(
                &dev,
                &dev.create_u32(&rep_d.qs),
                &dev.create_u32(&rep_d.scales),
                &out_qs,
                &out_scales,
                &gout_down,
                d_rows,
                m_rows,
                m_rows / 4,
                rep_d.scales_per_row_u32,
                batch,
            );
            let gpu_down = dev.read_f32(&gout_down).unwrap();
            let d_bpr = (m_rows / 32) * 34;
            let mut deq_d = vec![0.0f32; m_rows];
            let mut down_err_vs_deq = 0.0f32;
            let mut down_err_vs_cpu = 0.0f32;
            for t in 0..batch {
                let act_deq = &deq_act[t * m_rows..(t + 1) * m_rows];
                let act_cpu = &cpu_act[t * m_rows..(t + 1) * m_rows];
                for r in 0..d_rows {
                    dequantize_row(DType::Q8_0, &raw_d[r * d_bpr..(r + 1) * d_bpr], &mut deq_d)
                        .unwrap();
                    let deq_val: f32 = deq_d.iter().zip(act_deq.iter()).map(|(a, b)| a * b).sum();
                    let cpu_val: f32 = deq_d.iter().zip(act_cpu.iter()).map(|(a, b)| a * b).sum();
                    down_err_vs_deq =
                        down_err_vs_deq.max((gpu_down[t * d_rows + r] - deq_val).abs());
                    down_err_vs_cpu =
                        down_err_vs_cpu.max((gpu_down[t * d_rows + r] - cpu_val).abs());
                }
            }
            assert!(
                down_err_vs_deq < 1e-2,
                "gemv_q8_0_q8_1_gate_up_geglu_q8_1_small_batch->down b={batch} err_vs_deq={down_err_vs_deq}"
            );
            assert!(
                down_err_vs_cpu < 3.5,
                "gemv_q8_0_q8_1_gate_up_geglu_q8_1_small_batch->down b={batch} err_vs_cpu={down_err_vs_cpu}"
            );
        }

        {
            let m_batch = 70usize;
            let n_rows = 130usize;
            let k_cols = 4096usize;
            let w: Vec<f32> = (0..n_rows * k_cols)
                .map(|i| ((i as f32) * 0.015).sin() * 0.25)
                .collect();
            let x_in: Vec<f32> = (0..m_batch * k_cols)
                .map(|i| ((i as f32) * 0.027).cos() * 0.45)
                .collect();
            let mut raw = Vec::with_capacity(n_rows * (k_cols / 32) * 34);
            for r in 0..n_rows {
                raw.extend_from_slice(
                    &quantize_q8_0_row(&w[r * k_cols..(r + 1) * k_cols]).unwrap(),
                );
            }
            let rep = repack_q8_0(&raw, n_rows, k_cols).unwrap();
            let gout = dev.empty_f32(m_batch * n_rows);
            let scratch = dev.empty_f32(m_batch * n_rows * 4);
            let x_qs = dev.empty_u32((m_batch * k_cols / 4).next_multiple_of(4));
            let x_scales = dev.empty_f32(m_batch * (k_cols / 32));
            gemm::gemm_q8_0_soa_with_scratch(
                &dev,
                &dev.create_u32(&rep.qs),
                &dev.create_u32(&rep.scales),
                &dev.create_f32(&x_in),
                &gout,
                Some(&scratch),
                Some(&x_qs),
                Some(&x_scales),
                m_batch,
                n_rows,
                k_cols,
                k_cols / 4,
                rep.scales_per_row_u32,
            );
            let gpu = dev.read_f32(&gout).unwrap();
            let bpr = (k_cols / 32) * 34;
            let mut deq_w = vec![0.0f32; n_rows * k_cols];
            for r in 0..n_rows {
                dequantize_row(
                    DType::Q8_0,
                    &raw[r * bpr..(r + 1) * bpr],
                    &mut deq_w[r * k_cols..(r + 1) * k_cols],
                )
                .unwrap();
            }
            let mut max_err = 0.0f32;
            for b in 0..m_batch {
                for r in 0..n_rows {
                    let xr = &x_in[b * k_cols..(b + 1) * k_cols];
                    let wr = &deq_w[r * k_cols..(r + 1) * k_cols];
                    let cpu_val: f32 = xr.iter().zip(wr.iter()).map(|(a, b)| a * b).sum();
                    max_err = max_err.max((gpu[b * n_rows + r] - cpu_val).abs());
                }
            }
            assert!(
                max_err < 5e-1,
                "gemm_q8_0_soa_with_scratch split-k max_err={max_err}"
            );
        }
    }

    // Power-of-two padded repack_q8_0_bytes + large-K WMMA scale overflow guard
    {
        let k_cols = 4096usize;
        let n_rows = 66usize;
        let w: Vec<f32> = (0..n_rows * k_cols)
            .map(|i| ((i as f32) * 0.017).sin() * 0.3)
            .collect();
        let mut raw = Vec::with_capacity(n_rows * (k_cols / 32) * 34);
        for r in 0..n_rows {
            raw.extend_from_slice(&quantize_q8_0_row(&w[r * k_cols..(r + 1) * k_cols]).unwrap());
        }
        let rep = crate::core::repack_q8_0_bytes(&raw, n_rows, k_cols, true).unwrap();
        assert_eq!(rep.qs_row_stride_u32, 1088);
        let qs_buf = dev.create_u32_from_vec_u8(rep.qs);
        let sc_buf = dev.create_u32_from_vec_u8(rep.scales);

        let bpr = (k_cols / 32) * 34;
        let mut deq_w = vec![0.0f32; n_rows * k_cols];
        for r in 0..n_rows {
            dequantize_row(
                DType::Q8_0,
                &raw[r * bpr..(r + 1) * bpr],
                &mut deq_w[r * k_cols..(r + 1) * k_cols],
            )
            .unwrap();
        }

        let x1: Vec<f32> = (0..k_cols)
            .map(|i| ((i as f32) * 0.031).cos() * 0.5)
            .collect();
        let gx1 = dev.create_f32(&x1);
        let gout1 = dev.empty_f32(n_rows);
        gemv::gemv_q8_0_soa_strided(
            &dev,
            &qs_buf,
            &sc_buf,
            &gx1,
            &gout1,
            n_rows,
            k_cols,
            rep.qs_row_stride_u32,
            rep.scales_per_row_u32,
            1,
        );
        let gpu1 = dev.read_f32(&gout1).unwrap();
        for r in 0..n_rows {
            let wr = &deq_w[r * k_cols..(r + 1) * k_cols];
            let cpu_val: f32 = x1.iter().zip(wr.iter()).map(|(a, b)| a * b).sum();
            assert!(
                (gpu1[r] - cpu_val).abs() < 2e-1,
                "padded gemv r={r} gpu={} cpu={cpu_val}",
                gpu1[r]
            );
        }

        for &m_batch in &[9usize, 64usize, 130usize] {
            let x_in: Vec<f32> = (0..m_batch * k_cols)
                .map(|i| ((i as f32) * 0.023).cos() * 0.4)
                .collect();
            let gout = dev.empty_f32(m_batch * n_rows);
            let scratch = dev.empty_f32(m_batch * n_rows * 4);
            let x_qs = dev.empty_u32((m_batch * k_cols / 4).next_multiple_of(4));
            let x_scales = dev.empty_f32(m_batch * (k_cols / 32));
            gemm::gemm_q8_0_soa_with_scratch(
                &dev,
                &qs_buf,
                &sc_buf,
                &dev.create_f32(&x_in),
                &gout,
                Some(&scratch),
                Some(&x_qs),
                Some(&x_scales),
                m_batch,
                n_rows,
                k_cols,
                rep.qs_row_stride_u32,
                rep.scales_per_row_u32,
            );
            let gpu = dev.read_f32(&gout).unwrap();
            let mut max_err = 0.0f32;
            for b in 0..m_batch {
                for r in 0..n_rows {
                    let xr = &x_in[b * k_cols..(b + 1) * k_cols];
                    let wr = &deq_w[r * k_cols..(r + 1) * k_cols];
                    let cpu_val: f32 = xr.iter().zip(wr.iter()).map(|(a, b)| a * b).sum();
                    max_err = max_err.max((gpu[b * n_rows + r] - cpu_val).abs());
                }
            }
            assert!(max_err < 5e-1, "padded gemm m={m_batch} max_err={max_err}");
        }
    }
    // Batch=130, rows=140, cols=256 exercising 128x128 tile boundary + tails
    {
        let m_batch = 130usize;
        let n_rows = 140usize;
        let k_cols = 256usize;
        let w: Vec<f32> = (0..n_rows * k_cols)
            .map(|i| ((i as f32) * 0.029).sin() * 0.35)
            .collect();
        let x_in: Vec<f32> = (0..m_batch * k_cols)
            .map(|i| ((i as f32) * 0.031).cos() * 0.45)
            .collect();
        let mut raw = Vec::with_capacity(n_rows * (k_cols / 32) * 34);
        for r in 0..n_rows {
            raw.extend_from_slice(&quantize_q8_0_row(&w[r * k_cols..(r + 1) * k_cols]).unwrap());
        }
        let rep = crate::core::repack_q8_0_bytes(&raw, n_rows, k_cols, true).unwrap();
        let qs_buf = dev.create_u32_from_vec_u8(rep.qs);
        let sc_buf = dev.create_u32_from_vec_u8(rep.scales);
        let gout = dev.empty_f32(m_batch * n_rows);
        let scratch = dev.empty_f32(m_batch * n_rows * 4);
        let x_qs = dev.empty_u32((m_batch * k_cols / 4).next_multiple_of(4));
        let x_scales = dev.empty_f32(m_batch * (k_cols / 32));
        gemm::gemm_q8_0_soa_with_scratch(
            &dev,
            &qs_buf,
            &sc_buf,
            &dev.create_f32(&x_in),
            &gout,
            Some(&scratch),
            Some(&x_qs),
            Some(&x_scales),
            m_batch,
            n_rows,
            k_cols,
            rep.qs_row_stride_u32,
            rep.scales_per_row_u32,
        );
        let gpu = dev.read_f32(&gout).unwrap();
        let bpr = (k_cols / 32) * 34;
        let mut deq_w = vec![0.0f32; n_rows * k_cols];
        for r in 0..n_rows {
            dequantize_row(
                DType::Q8_0,
                &raw[r * bpr..(r + 1) * bpr],
                &mut deq_w[r * k_cols..(r + 1) * k_cols],
            )
            .unwrap();
        }
        let mut max_err = 0.0f32;
        for b in 0..m_batch {
            for r in 0..n_rows {
                let xr = &x_in[b * k_cols..(b + 1) * k_cols];
                let wr = &deq_w[r * k_cols..(r + 1) * k_cols];
                let cpu_val: f32 = xr.iter().zip(wr.iter()).map(|(a, b)| a * b).sum();
                max_err = max_err.max((gpu[b * n_rows + r] - cpu_val).abs());
            }
        }
        assert!(max_err < 2e-1, "batch=130 cols=256 gemm max_err={max_err}");
    }
    {
        let m_batch = 9usize;
        let n_rows = 32usize;
        let k_cols = 21504usize;
        let w: Vec<f32> = (0..n_rows * k_cols)
            .map(|i| (((i as f32) * 0.013).sin() + 0.5) * 0.02)
            .collect();
        let x_in: Vec<f32> = (0..m_batch * k_cols)
            .map(|i| {
                if i % 97 == 0 {
                    40000.0
                } else {
                    (((i as f32) * 0.019).cos() + 1.5) * 1000.0
                }
            })
            .collect();
        let mut raw = Vec::with_capacity(n_rows * (k_cols / 32) * 34);
        for r in 0..n_rows {
            raw.extend_from_slice(&quantize_q8_0_row(&w[r * k_cols..(r + 1) * k_cols]).unwrap());
        }
        let rep = crate::core::repack_q8_0_bytes(&raw, n_rows, k_cols, true).unwrap();
        let qs_buf = dev.create_u32_from_vec_u8(rep.qs);
        let sc_buf = dev.create_u32_from_vec_u8(rep.scales);
        let gout = dev.empty_f32(m_batch * n_rows);
        let scratch = dev.empty_f32(m_batch * n_rows * 4);
        let x_qs = dev.empty_u32((m_batch * k_cols / 4).next_multiple_of(4));
        let x_scales = dev.empty_f32(m_batch * (k_cols / 32));
        gemm::gemm_q8_0_soa_with_scratch(
            &dev,
            &qs_buf,
            &sc_buf,
            &dev.create_f32(&x_in),
            &gout,
            Some(&scratch),
            Some(&x_qs),
            Some(&x_scales),
            m_batch,
            n_rows,
            k_cols,
            rep.qs_row_stride_u32,
            rep.scales_per_row_u32,
        );
        let gpu = dev.read_f32(&gout).unwrap();
        let bpr = (k_cols / 32) * 34;
        let mut deq_w = vec![0.0f32; n_rows * k_cols];
        for r in 0..n_rows {
            dequantize_row(
                DType::Q8_0,
                &raw[r * bpr..(r + 1) * bpr],
                &mut deq_w[r * k_cols..(r + 1) * k_cols],
            )
            .unwrap();
        }
        let mut max_rel = 0.0f32;
        for b in 0..m_batch {
            for r in 0..n_rows {
                let xr = &x_in[b * k_cols..(b + 1) * k_cols];
                let wr = &deq_w[r * k_cols..(r + 1) * k_cols];
                let cpu_val: f32 = xr.iter().zip(wr.iter()).map(|(a, b)| a * b).sum();
                assert!(
                    gpu[b * n_rows + r].is_finite(),
                    "non-finite output at ({b},{r})"
                );
                let rel = (gpu[b * n_rows + r] - cpu_val).abs() / cpu_val.abs().max(1.0);
                max_rel = max_rel.max(rel);
            }
        }
        assert!(max_rel < 2e-2, "large-K gemm max_rel={max_rel}");
    }
}

fn dequantize_q8_1_host(qs: &[u32], scales: &[f32], elems: usize) -> Vec<f32> {
    let mut out = vec![0.0f32; elems];
    for blk in 0..(elems / 32) {
        let d = scales[blk];
        for w in 0..8 {
            let packed = qs[blk * 8 + w];
            for bi in 0..4 {
                let v_i8 = ((packed >> (bi * 8)) & 0xFF) as u8 as i8;
                out[blk * 32 + w * 4 + bi] = (v_i8 as f32) * d;
            }
        }
    }
    out
}

/// Kernel-level diagnostic for the shared long-context verify gate
/// (`SPLIT_KV_MIN_KV_SPAN = 64`): compare batch-1 decode attention (which selects
/// split-KV at `kv_span >= 64`) against the single-pass attention used by batched
/// `forward_verify_last_k`. `kv_len = 63` stays on the same plane kernel for both
/// paths; `64/80/128` exercise split-KV vs plane. Prints max-abs/exactness so a
/// failure to match bit-for-bit documents why the gate cannot be relaxed.
#[test]
fn gpu_split_kv_decode_vs_single_pass_verify_attention_parity() {
    let dev = test_device();
    let d_nh = 4usize;
    let d_nkv = 2usize;
    let d_hd = 256usize;
    let d_bs = 16usize;
    let scale = 1.0 / (d_hd as f32).sqrt();
    let supports_q8_decode = dev.plane_size_min >= 8
        && matches!(d_hd / (4 * dev.plane_size_min as usize), 1 | 2 | 4)
        && d_hd.is_multiple_of(4 * dev.plane_size_min as usize);

    for kv_len in [63usize, 64usize, 80usize, 128usize] {
        for kv_q8 in [false, true] {
            let n_blocks = kv_len.div_ceil(d_bs);
            let row_stride_u32 = if kv_q8 { (d_hd / 32) * 9 } else { d_hd / 2 };
            let cache_words = n_blocks * d_bs * d_nkv * row_stride_u32;
            let k_cache = dev.empty_u32(cache_words);
            let v_cache = dev.empty_u32(cache_words);
            let block_table = dev.create_u32(&(0..n_blocks as u32).collect::<Vec<u32>>());

            let q_last: Vec<f32> = (0..d_nh * d_hd)
                .map(|i| ((i as f32) * 0.031).sin() * 0.35)
                .collect();
            let q_prev: Vec<f32> = (0..d_nh * d_hd)
                .map(|i| ((i as f32) * 0.029 + 0.5).cos() * 0.35)
                .collect();
            let k_hist: Vec<f32> = (0..kv_len * d_nkv * d_hd)
                .map(|i| ((i as f32) * 0.041).cos() * 0.35)
                .collect();
            let v_hist: Vec<f32> = (0..kv_len * d_nkv * d_hd)
                .map(|i| ((i as f32) * 0.059).sin() * 0.4)
                .collect();

            let gk = dev.create_f32(&k_hist);
            let gv = dev.create_f32(&v_hist);
            rope::kv_write_only(
                &dev,
                &gk,
                &gv,
                &block_table,
                &k_cache,
                &v_cache,
                0,
                kv_len,
                d_nkv,
                d_hd,
                d_bs,
                row_stride_u32,
                kv_q8,
            );

            // CPU causal f32 reference for the last-position query row.
            let gqa = d_nh / d_nkv;
            let mut cpu_last = vec![0.0f32; d_nh * d_hd];
            for h in 0..d_nh {
                let kv_h = h / gqa;
                let qh = &q_last[h * d_hd..(h + 1) * d_hd];
                let mut scores = Vec::with_capacity(kv_len);
                for t in 0..kv_len {
                    let kh = &k_hist[(t * d_nkv + kv_h) * d_hd..(t * d_nkv + kv_h + 1) * d_hd];
                    scores.push(qh.iter().zip(kh.iter()).map(|(a, c)| a * c).sum::<f32>() * scale);
                }
                let mx = scores.iter().copied().fold(f32::NEG_INFINITY, f32::max);
                let exps: Vec<f32> = scores.iter().map(|s| (s - mx).exp()).collect();
                let sum: f32 = exps.iter().sum();
                for d in 0..d_hd {
                    let mut acc = 0.0f32;
                    for (t, &e) in exps.iter().enumerate() {
                        acc += (e / sum) * v_hist[(t * d_nkv + kv_h) * d_hd + d];
                    }
                    cpu_last[h * d_hd + d] = acc;
                }
            }

            let split_buf = dev.empty_f32(8 * d_nh * (d_hd + 2));

            // Verify-style batched single-pass attention: batch 2 ending at kv_len-1.
            let mut q_batch = Vec::with_capacity(2 * d_nh * d_hd);
            q_batch.extend_from_slice(&q_prev);
            q_batch.extend_from_slice(&q_last);
            let gq_batch = dev.create_f32(&q_batch);
            let g_verify = dev.empty_f32(2 * d_nh * d_hd);
            attention::flash_attention_ex_with_split(
                &dev,
                &gq_batch,
                &block_table,
                &k_cache,
                &v_cache,
                &g_verify,
                Some(&split_buf),
                kv_len - 2,
                2,
                d_nh,
                d_nkv,
                d_hd,
                d_bs,
                row_stride_u32,
                kv_q8,
                attention::AttnConfig {
                    scale,
                    window_size: 0,
                    sinks: None,
                },
            );
            let verify_f32 = dev.read_f32(&g_verify).unwrap();
            let verify_row = verify_f32[d_nh * d_hd..].to_vec();
            let verify_cpu_err = max_abs_diff(&verify_row, &cpu_last);

            // Batch-1 f32 attention at the same last position (split-KV at kv_span >= 64).
            let gq_last = dev.create_f32(&q_last);
            let g_decode_f32 = dev.empty_f32(d_nh * d_hd);
            attention::flash_attention_ex_with_split(
                &dev,
                &gq_last,
                &block_table,
                &k_cache,
                &v_cache,
                &g_decode_f32,
                Some(&split_buf),
                kv_len - 1,
                1,
                d_nh,
                d_nkv,
                d_hd,
                d_bs,
                row_stride_u32,
                kv_q8,
                attention::AttnConfig {
                    scale,
                    window_size: 0,
                    sinks: None,
                },
            );
            let decode_f32 = dev.read_f32(&g_decode_f32).unwrap();
            let f32_diff = max_abs_diff(&decode_f32, &verify_row);
            let decode_cpu_err = max_abs_diff(&decode_f32, &cpu_last);

            // Gemma4 decode path: batch-1 attention quantized directly to Q8_1.
            let mut q8_exact = None;
            let mut q8_diff = None;
            let mut q8_cpu_err = None;
            if supports_q8_decode {
                let out_qs = dev.empty_u32((d_nh * d_hd) / 4);
                let out_scales = dev.empty_f32((d_nh * d_hd) / 32);
                let ok = attention::flash_attention_decode_q8_1(
                    &dev,
                    &gq_last,
                    &block_table,
                    &k_cache,
                    &v_cache,
                    &out_qs,
                    &out_scales,
                    Some(&split_buf),
                    kv_len - 1,
                    d_nh,
                    d_nkv,
                    d_hd,
                    d_bs,
                    row_stride_u32,
                    kv_q8,
                    attention::AttnConfig {
                        scale,
                        window_size: 0,
                        sinks: None,
                    },
                );
                assert!(
                    ok,
                    "flash_attention_decode_q8_1 unexpectedly returned false"
                );
                let dec_qs = dev.read_u32(&out_qs).unwrap();
                let dec_sc = dev.read_f32(&out_scales).unwrap();
                let dec = dequantize_q8_1_host(&dec_qs, &dec_sc, d_nh * d_hd);

                let g_verify_row = dev.create_f32(&verify_row);
                let v_qs = dev.empty_u32((d_nh * d_hd) / 4);
                let v_sc = dev.empty_f32((d_nh * d_hd) / 32);
                gemv::quantize_f32_to_q8_1(&dev, &g_verify_row, &v_qs, &v_sc, 1, d_nh * d_hd);
                let ver_qs = dev.read_u32(&v_qs).unwrap();
                let ver_sc = dev.read_f32(&v_sc).unwrap();
                let ver = dequantize_q8_1_host(&ver_qs, &ver_sc, d_nh * d_hd);
                let diff = max_abs_diff(&dec, &ver);
                q8_diff = Some(diff);
                q8_exact = Some(dec_qs == ver_qs && dec_sc == ver_sc);
                q8_cpu_err = Some(max_abs_diff(&dec, &cpu_last));
            }

            eprintln!(
                "split_kv_vs_verify kv_len={kv_len} kv_q8={kv_q8} \
                 f32_exact={} f32_max_abs={f32_diff:.6e} decode_cpu_err={decode_cpu_err:.6e} \
                 verify_cpu_err={verify_cpu_err:.6e} q8_supported={supports_q8_decode} \
                 q8_exact={q8_exact:?} q8_deq_max_abs={q8_diff:?} q8_cpu_err={q8_cpu_err:?}",
                f32_diff == 0.0
            );

            let f32_tol = if kv_q8 { 2e-2 } else { 2e-3 };
            assert!(
                verify_cpu_err < f32_tol && decode_cpu_err < f32_tol,
                "attention CPU parity failed kv_len={kv_len} kv_q8={kv_q8} \
                 verify={verify_cpu_err} decode={decode_cpu_err}"
            );
            if let Some(err) = q8_cpu_err {
                let q8_tol = if kv_q8 { 3e-2 } else { 2e-2 };
                assert!(
                    err < q8_tol,
                    "q8 attention CPU parity failed kv_len={kv_len} kv_q8={kv_q8} err={err}"
                );
            }
        }
    }
}
