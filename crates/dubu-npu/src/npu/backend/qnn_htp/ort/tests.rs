use super::*;
use dubu_core::core::{f16_bits_to_f32, f32_to_f16_bits};
use std::collections::HashMap;

#[test]
fn qnn_quant_env_var_gating() {
    assert!(quant_graphs_enabled_from_val(None));
    assert!(quant_graphs_enabled_from_val(Some("")));
    assert!(quant_graphs_enabled_from_val(Some("1")));
    assert!(quant_graphs_enabled_from_val(Some("true")));
    assert!(!quant_graphs_enabled_from_val(Some("0")));
}

#[test]
fn qnn_quantized_session_key_caching_distinguishes_kind_and_block_size() {
    let mut cache = HashMap::new();
    let k_single = QnnSessionKey {
        kind: QnnSessionKind::Single,
        m: 64,
        k: 1024,
        n: 1024,
        perf_profile: 2,
    };
    let k_q4_32 = QnnSessionKey {
        kind: QnnSessionKind::Q4Nbits { block_size: 32 },
        m: 64,
        k: 1024,
        n: 1024,
        perf_profile: 2,
    };
    let k_q4_64 = QnnSessionKey {
        kind: QnnSessionKind::Q4Nbits { block_size: 64 },
        m: 64,
        k: 1024,
        n: 1024,
        perf_profile: 2,
    };
    let k_q8 = QnnSessionKey {
        kind: QnnSessionKind::Q8W8a8,
        m: 64,
        k: 1024,
        n: 1024,
        perf_profile: 2,
    };
    cache.insert(k_single, "single");
    cache.insert(k_q4_32, "q4_32");
    cache.insert(k_q4_64, "q4_64");
    cache.insert(k_q8, "q8");
    assert_eq!(cache.len(), 4);
    assert_eq!(cache.get(&k_q4_32), Some(&"q4_32"));
    assert_eq!(cache.get(&k_q4_64), Some(&"q4_64"));
    assert_eq!(cache.get(&k_q8), Some(&"q8"));

    let k_single_eco = QnnSessionKey {
        perf_profile: 0,
        ..k_single
    };
    let k_single_maxperf = QnnSessionKey {
        perf_profile: 3,
        ..k_single
    };
    assert_ne!(k_single_eco, k_single_maxperf);
    assert_ne!(
        qnn_power_profile_tag(k_single_eco.perf_profile),
        qnn_power_profile_tag(k_single_maxperf.perf_profile)
    );
    assert_eq!(cache.get(&k_single_eco), None);
    assert_eq!(cache.get(&k_single_maxperf), None);
}

#[test]
fn qnn_q4_dequant_fallback_and_zero_points_math_parity() {
    let (m, k, n, bs) = (4usize, 64usize, 8usize, 32usize);
    let n_blocks = k.div_ceil(bs);
    let block_bytes = (bs * 4).div_ceil(8);
    let mut w_q4_packed = vec![0u8; n * n_blocks * block_bytes];
    let mut w_scales_f16 = vec![0u16; n * n_blocks];
    let mut w_ref = vec![0.0f64; k * n];

    for r in 0..n {
        for b in 0..n_blocks {
            let s = 0.02 + ((r * 3 + b) % 7) as f32 * 0.005;
            let s_bits = f32_to_f16_bits(s);
            let s_f32 = f16_bits_to_f32(s_bits);
            w_scales_f16[r * n_blocks + b] = s_bits;
            for i in 0..bs {
                let q_u4 = ((r * 5 + b * 11 + i * 3) % 16) as u8;
                let idx = (r * n_blocks + b) * block_bytes + (i / 2);
                if i % 2 == 0 {
                    w_q4_packed[idx] |= q_u4;
                } else {
                    w_q4_packed[idx] |= q_u4 << 4;
                }
                w_ref[(b * bs + i) * n + r] = (s_f32 * ((q_u4 as i32 - 8) as f32)) as f64;
            }
        }
    }

    let zp = make_q4_zero_points(n, n_blocks);
    assert_eq!(zp.len(), n * n_blocks.div_ceil(2));
    assert!(zp.iter().all(|&b| b == 0x88));

    let w_kn_f16 = dequant_q4_packed_to_f16_kn(&w_q4_packed, &w_scales_f16, k, n, bs).unwrap();
    let x: Vec<f32> = (0..m * k)
        .map(|i| (((i * 13 + 7) % 23) as f32 - 11.0) * 0.05)
        .collect();

    for i in 0..m {
        for j in 0..n {
            let mut acc_ref = 0.0f64;
            let mut acc_f16 = 0.0f64;
            for c in 0..k {
                acc_ref += x[i * k + c] as f64 * w_ref[c * n + j];
                acc_f16 += x[i * k + c] as f64 * f16_bits_to_f32(w_kn_f16[c * n + j]) as f64;
            }
            assert!(
                (acc_ref - acc_f16).abs() < 1e-3,
                "Q4 fallback parity mismatch at ({i},{j}): ref={acc_ref} got={acc_f16}"
            );
        }
    }
}

#[test]
fn qnn_q8_dequant_fallback_and_w8a8_packing_math_parity() {
    let (m, k, n, bs) = (4usize, 64usize, 8usize, 32usize);
    let n_blocks = k.div_ceil(bs);
    let mut w_q8 = vec![0i8; n * k];
    let mut w_scales_f16 = vec![0u16; n * n_blocks];
    let mut w_ref = vec![0.0f64; k * n];

    for r in 0..n {
        for b in 0..n_blocks {
            let s = 0.015 + ((r * 2 + b) % 5) as f32 * 0.004;
            let s_bits = f32_to_f16_bits(s);
            let s_f32 = f16_bits_to_f32(s_bits);
            w_scales_f16[r * n_blocks + b] = s_bits;
            for i in 0..bs {
                let q = (((r * 17 + b * 29 + i * 7) % 127) as i32 - 63) as i8;
                w_q8[r * k + b * bs + i] = q;
                w_ref[(b * bs + i) * n + r] = (s_f32 * q as f32) as f64;
            }
        }
    }

    let w_kn_f16 = dequant_q8_to_f16_kn(&w_q8, &w_scales_f16, k, n, bs).unwrap();
    let x: Vec<f32> = (0..m * k)
        .map(|i| (((i * 19 + 5) % 29) as f32 - 14.0) * 0.04)
        .collect();

    // Exact block-dequant fallback parity.
    for i in 0..m {
        for j in 0..n {
            let mut acc_ref = 0.0f64;
            let mut acc_f16 = 0.0f64;
            for c in 0..k {
                acc_ref += x[i * k + c] as f64 * w_ref[c * n + j];
                acc_f16 += x[i * k + c] as f64 * f16_bits_to_f32(w_kn_f16[c * n + j]) as f64;
            }
            assert!(
                (acc_ref - acc_f16).abs() < 2e-3,
                "Q8 fallback parity mismatch at ({i},{j}): ref={acc_ref} got={acc_f16}"
            );
        }
    }

    // Per-channel W8A8 packing math parity (both block-quantized and exact single-block).
    let (x_q, x_s) = quantize_activations_per_row_i8(&x, m, 32, k);
    assert_eq!(x_q.len(), 32 * k);
    assert_eq!(x_s.len(), 32);
    assert!(x_s[m..].iter().all(|&s| s == 0));

    let (w_q_kn, w_s_n) = pack_w8_weights_per_channel_kn(&w_q8, &w_scales_f16, k, n, bs).unwrap();
    let mut max_err = 0.0f64;
    for i in 0..m {
        let sx = f16_bits_to_f32(x_s[i]) as f64;
        for j in 0..n {
            let sw = f16_bits_to_f32(w_s_n[j]) as f64;
            let mut acc_ref = 0.0f64;
            let mut acc_q8 = 0.0f64;
            for c in 0..k {
                acc_ref += x[i * k + c] as f64 * w_ref[c * n + j];
                acc_q8 += (x_q[i * k + c] as f64 * sx) * (w_q_kn[c * n + j] as f64 * sw);
            }
            max_err = max_err.max((acc_ref - acc_q8).abs());
        }
    }
    assert!(
        max_err < 0.15,
        "W8A8 packing max_err={max_err:.5} exceeded tolerance"
    );

    // Single-block (per-channel) weight scales must pass through untouched.
    let one_block_scales: Vec<u16> = (0..n)
        .map(|r| f32_to_f16_bits(0.02 + r as f32 * 0.003))
        .collect();
    let (wq_pc, ws_pc) = pack_w8_weights_per_channel_kn(&w_q8, &one_block_scales, k, n, k).unwrap();
    assert_eq!(ws_pc, one_block_scales);
    for c in 0..k {
        for r in 0..n {
            assert_eq!(wq_pc[c * n + r], w_q8[r * k + c]);
        }
    }
}
