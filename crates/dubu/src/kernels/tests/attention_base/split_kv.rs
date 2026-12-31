use super::super::common::*;
use crate::kernels::*;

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
