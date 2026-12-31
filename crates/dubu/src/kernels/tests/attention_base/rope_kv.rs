use super::super::common::*;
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
