use std::collections::BTreeSet;

use dubu_core::core::media_quant::{distortion_metrics, f32_to_fp8_e4m3fn};

use super::*;

fn cosine_sim(a: &[f32], b: &[f32]) -> f64 {
    let mut dot = 0.0f64;
    let mut na = 0.0f64;
    let mut nb = 0.0f64;
    for (&x, &y) in a.iter().zip(b.iter()) {
        dot += f64::from(x) * f64::from(y);
        na += f64::from(x) * f64::from(x);
        nb += f64::from(y) * f64::from(y);
    }
    dot / (na.sqrt() * nb.sqrt()).max(1e-12)
}

fn synth_qkv(seq: usize, nh: usize, hd: usize) -> (Vec<f32>, Vec<f32>, Vec<f32>) {
    let n = seq * nh * hd;
    let q: Vec<f32> = (0..n)
        .map(|i| ((i as f32) * 0.031).sin() * 0.7 + ((i as f32) * 0.007).cos() * 0.3)
        .collect();
    let k: Vec<f32> = (0..n)
        .map(|i| ((i as f32) * 0.029).cos() * 0.7 + ((i as f32) * 0.011).sin() * 0.3)
        .collect();
    let v: Vec<f32> = (0..n)
        .map(|i| ((i as f32) * 0.019).sin() * 0.8 + ((i / hd) as f32 * 0.05).cos() * 0.5)
        .collect();
    (q, k, v)
}

#[test]
fn sol_attn2_beats_keep_or_drop_at_matched_sparsity() {
    let seq = 256usize;
    let nh = 2usize;
    let hd = 16usize;
    let scale = 1.0 / (hd as f32).sqrt();
    let (q, k, v) = synth_qkv(seq, nh, hd);

    let dense_cfg = SolAttn2Config {
        min_seq_len: seq + 1,
        ..SolAttn2Config::default()
    };
    let (dense, dense_stats) =
        sol_attn2_attention_cpu(&q, &k, &v, seq, nh, nh, hd, scale, &dense_cfg).unwrap();
    assert!(dense_stats.bypassed_short_seq);

    let sparse_cfg = SolAttn2Config {
        block_q: 16,
        block_k: 16,
        beta: 0.75,
        hadamard_rotate: false,
        quant_mode: SolAttn2QuantMode::Fp16Exact,
        min_seq_len: 1,
    };
    let (sol, stats) =
        sol_attn2_attention_cpu(&q, &k, &v, seq, nh, nh, hd, scale, &sparse_cfg).unwrap();
    let drop =
        block_sparse_keep_or_drop_cpu(&q, &k, &v, seq, nh, nh, hd, scale, &sparse_cfg).unwrap();

    assert!(
        stats.sparsity > 0.65,
        "expected ~70-85% sparsity, got {:.3}",
        stats.sparsity
    );
    let (psnr_sol, _, _) = distortion_metrics(&dense, &sol).unwrap();
    let (psnr_drop, _, _) = distortion_metrics(&dense, &drop).unwrap();
    let cos_sol = cosine_sim(&dense, &sol);
    let cos_drop = cosine_sim(&dense, &drop);
    assert!(
        psnr_sol > psnr_drop,
        "Sol-Attn2 PSNR ({psnr_sol:.2}) must beat keep-or-drop ({psnr_drop:.2})"
    );
    assert!(
        cos_sol > cos_drop,
        "Sol-Attn2 cosine ({cos_sol:.5}) must beat keep-or-drop ({cos_drop:.5})"
    );
}

#[test]
fn sol_exp_e4m3_subnormal_packing_and_ue4m3_scale_range() {
    // Eq. 11: E4M3(clip_[0,7](u_n) / 512) == 0000 || bits_4(c_n) bit-for-bit across 0..=7.
    for c in 0u8..=7u8 {
        let packed = pack_sol_exp_e4m3_subnormal(c as f32);
        let expected_fp8 = f32_to_fp8_e4m3fn((c as f32) / 512.0);
        assert_eq!(packed, c, "subnormal packing must equal index {c}");
        assert_eq!(
            packed, expected_fp8,
            "Eq. 11 byte mismatch for index {c}: {packed:#x} vs {expected_fp8:#x}"
        );
    }
    assert_eq!(pack_sol_exp_e4m3_subnormal(-3.5), 0);
    assert_eq!(pack_sol_exp_e4m3_subnormal(12.0), 7);

    // NVFP4 u32 roundtrip across 8 codes.
    let codes = [0u8, 1, 2, 3, 4, 5, 6, 7];
    assert_eq!(unpack_nvfp4_u32_8(pack_nvfp4_u32_8(codes)), codes);

    // Eq. 9: byte = 56 + 8 * m_bar_g on normal range, and UE4M3 tracks down to 2^-12.
    assert_eq!(ue4m3_encode_normal_scale(0), 56);
    assert_eq!(ue4m3_encode_normal_scale(2), 72);
    assert_eq!(ue4m3_encode_normal_scale(-2), 40);
    for exp in -12..=8 {
        let (byte, q_exp, delta) = ue4m3_encode_group_scale(exp as f32);
        assert_eq!(q_exp, exp);
        assert_eq!(delta, 0.0);
        let decoded = ue4m3_decode_scale(byte);
        let expected = (exp as f32).exp2();
        let rel = ((decoded - expected) / expected).abs();
        assert!(
            rel < 1e-6,
            "UE4M3 decode mismatch at 2^{exp}: byte={byte:#x} got={decoded} exp={expected}"
        );
    }
    // Extended check: Eq. 10 folded intercept consistency.
    let beta = sol_exp_folded_intercept(0.4, 1.2, -2.0);
    let expected_beta = SOL_EXP_C0 + SOL_EXP_ALPHA * (0.4 * SOL_EXP_LOG2_E - 1.2 - (-2.0));
    assert!((beta - expected_beta).abs() < 1e-5);
}

#[test]
fn sol_attn2_smoothing_lowers_residual_quant_mse() {
    let raw_logits: Vec<f32> = (0..64)
        .map(|i| 10.0 + ((i as f32) * 0.17).sin() * 0.25)
        .collect();
    let s_tilde = 10.0f32;

    let q_mse = |vals: &[f32]| -> f64 {
        let max_abs = vals.iter().map(|v| v.abs()).fold(0.0f32, f32::max);
        let scale = max_abs / 127.0;
        let inv = scale.recip();
        vals.iter()
            .map(|&v| {
                let q = (v * inv).round().clamp(-127.0, 127.0) * scale;
                f64::from(q - v).powi(2)
            })
            .sum::<f64>()
            / vals.len() as f64
    };

    let unsmoothed_mse = q_mse(&raw_logits);
    let residuals: Vec<f32> = raw_logits.iter().map(|&x| x - s_tilde).collect();
    let smoothed_mse = q_mse(&residuals);
    assert!(
        smoothed_mse * 100.0 < unsmoothed_mse,
        "approximation-as-smoothing must drastically cut MSE: {smoothed_mse:.3e} vs {unsmoothed_mse:.3e}"
    );
}

#[test]
fn fwht_preserves_qk_dot_products() {
    let d = 64usize;
    let q: Vec<f32> = (0..d).map(|i| ((i as f32) * 0.21).sin() * 1.3).collect();
    let k: Vec<f32> = (0..d).map(|i| ((i as f32) * 0.13).cos() * 1.1).collect();
    let raw_dot: f32 = q.iter().zip(k.iter()).map(|(a, b)| a * b).sum();
    let mut qr = q.clone();
    let mut kr = k.clone();
    fwht_inplace(&mut qr).unwrap();
    fwht_inplace(&mut kr).unwrap();
    let rot_dot: f32 = qr.iter().zip(kr.iter()).map(|(a, b)| a * b).sum();
    assert!(
        (raw_dot - rot_dot).abs() < 1e-5,
        "FWHT dot mismatch: {raw_dot} vs {rot_dot}"
    );
}

#[test]
fn sol_attn2_short_seq_bypasses_to_dense_and_cube_reorder_is_bijection() {
    let seq = 32usize;
    let nh = 2usize;
    let hd = 16usize;
    let scale = 1.0 / (hd as f32).sqrt();
    let (q, k, v) = synth_qkv(seq, nh, hd);
    let cfg = SolAttn2Config::default(); // min_seq_len = 4096
    let (out, stats) = sol_attn2_attention_cpu(&q, &k, &v, seq, nh, nh, hd, scale, &cfg).unwrap();
    assert!(stats.bypassed_short_seq);
    assert_eq!(stats.total_blocks, 0);
    let dense =
        crate::models::diffusion::ops::single_stream_attention(&q, &k, &v, seq, nh, hd).unwrap();
    let max_diff = out
        .iter()
        .zip(dense.iter())
        .map(|(a, b)| (a - b).abs())
        .fold(0.0f32, f32::max);
    assert!(max_diff < 1e-5, "short-seq bypass diff={max_diff}");

    let (t, h, w, dim) = (5usize, 6usize, 5usize, 4usize);
    let feats: Vec<f32> = (0..t * h * w * dim)
        .map(|i| ((i as f32) * 0.07).sin())
        .collect();
    let perm = reorder_spatiotemporal_cubes_4x4x4(t, h, w, &feats, dim).unwrap();
    assert_eq!(perm.len(), t * h * w);
    let unique: BTreeSet<usize> = perm.iter().copied().collect();
    assert_eq!(unique.len(), t * h * w);

    // Exercise Int8Residual and Nvfp4SolExp modes end-to-end against Fp16Exact at identical routing.
    let ref_cfg = SolAttn2Config {
        block_q: 16,
        block_k: 16,
        beta: 0.5,
        hadamard_rotate: true,
        quant_mode: SolAttn2QuantMode::Fp16Exact,
        min_seq_len: 1,
    };
    let (fp16_ref, _) =
        sol_attn2_attention_cpu(&q, &k, &v, seq, nh, nh, hd, scale, &ref_cfg).unwrap();
    for (mode, min_cos) in [
        (SolAttn2QuantMode::Int8Residual, 0.999),
        (SolAttn2QuantMode::Nvfp4SolExp, 0.90),
    ] {
        let mcfg = SolAttn2Config {
            quant_mode: mode,
            ..ref_cfg
        };
        let (mout, mstats) =
            sol_attn2_attention_cpu(&q, &k, &v, seq, nh, nh, hd, scale, &mcfg).unwrap();
        assert!(!mstats.bypassed_short_seq);
        assert!(mout.iter().all(|x| x.is_finite()));
        let cos = cosine_sim(&fp16_ref, &mout);
        assert!(
            cos > min_cos,
            "{mode:?} cosine vs Fp16Exact too low: {cos:.5} (min {min_cos})"
        );
    }

    // Exercise sol_exp_softmax_group16 directly with non-zero coarse logit s_tilde.
    let s_tilde = 10.0f32;
    let logits: [f32; SOL_EXP_GROUP_SIZE] = std::array::from_fn(|i| s_tilde + (i as f32) * 0.05);
    let row_max_b = logits[SOL_EXP_GROUP_SIZE - 1] * SOL_EXP_LOG2_E;
    let ([lo, hi], scale_byte, g_scale) = sol_exp_softmax_group16(&logits, s_tilde, row_max_b);
    assert_eq!(scale_byte, ue4m3_encode_normal_scale(0));
    assert!((g_scale - 1.0).abs() < 1e-6);
    let codes_lo = unpack_nvfp4_u32_8(lo);
    let codes_hi = unpack_nvfp4_u32_8(hi);
    assert_eq!(
        codes_hi[7], 7,
        "group max element must map to top E2M1 code 7"
    );
    assert!(
        codes_lo[0] <= codes_hi[7],
        "Sol-Exp mapping must be monotonic"
    );
    let exact_p: Vec<f32> = logits
        .iter()
        .map(|&s| (s - logits[SOL_EXP_GROUP_SIZE - 1]).exp())
        .collect();
    let sol_p: Vec<f32> = codes_lo
        .iter()
        .chain(codes_hi.iter())
        .map(|&c| sol_exp_decode_prob_e2m1(c) * g_scale)
        .collect();
    let p_cos = cosine_sim(&exact_p, &sol_p);
    assert!(
        p_cos > 0.99,
        "Sol-Exp group-16 probability cosine vs exact exp too low: {p_cos:.5}"
    );

    // Verify env parsing helper without mutating process env.
    assert!(SolAttn2Config::parse_env(None, None).is_none());
    assert!(SolAttn2Config::parse_env(Some("0"), Some("0.9")).is_none());
    let parsed = SolAttn2Config::parse_env(Some("true"), Some("0.75")).unwrap();
    assert_eq!(parsed.beta, 0.75);
    assert_eq!(parsed.min_seq_len, 4096);
    let parsed_bad_beta = SolAttn2Config::parse_env(Some("1"), Some("nan")).unwrap();
    assert_eq!(parsed_bad_beta.beta, SolAttn2Config::default().beta);
}
