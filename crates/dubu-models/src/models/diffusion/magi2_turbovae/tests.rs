use super::cpu::*;
use super::gpu::*;
use super::*;
use crate::models::diffusion::gpu_ops::try_test_device;

const UPSTREAM_TURBOVAE_CONFIG: &str = r#"{
  "decoder_block_out_channels": [64, 128, 256, 512],
  "decoder_causal": false,
  "latent_channels": 48,
  "decoder_layers_per_block": [2, 2, 2, 3, 3],
  "out_channels": 3,
  "patch_size": 2,
  "patch_size_t": 1,
  "resnet_norm_eps": 1e-06,
  "decoder_spatio_temporal_scaling": [false, true, true, true],
  "decoder_spatio_only": [false, true, false, false],
  "decoder_is_dw_conv": [false, false, false, false, false],
  "decoder_dw_kernel_size": 5,
  "spatial_compression_ratio": 16,
  "temporal_compression_ratio": 4,
  "first_chunk_size": 7,
  "step_size": 7,
  "use_unpatchify": true
}"#;

#[test]
fn parses_exact_upstream_turbovae_config_json() {
    let cfg = Magi2TurboVaedConfig::from_json_str(UPSTREAM_TURBOVAE_CONFIG).unwrap();
    assert_eq!(cfg, Magi2TurboVaedConfig::magi2_turbovae());
    assert_eq!(cfg.first_chunk_size, 7);
    assert_eq!(cfg.step_size, 7);
    assert_eq!(cfg.output_frames(1), 1);
    assert_eq!(cfg.output_frames(63), 249);
}

#[test]
fn unpatchify_matches_wan22_pw_ph_order() {
    let y = unpatchify_cpu(&[0.0, 1.0, 2.0, 3.0], 1, 1, 1, 1, 1, 2);
    assert_eq!(y, vec![0.0, 2.0, 1.0, 3.0]);
}

#[test]
fn turbovae_synthetic_cpu_vs_gpu_parity_and_chunking() {
    let cfg = Magi2TurboVaedConfig::tiny_for_test();
    let cpu = Magi2TurboVaed::synthetic_for_test(cfg.clone(), 0xABCD_1234).unwrap();
    let (b, t, h, w) = (1, 5, 2, 2);
    let latents: Vec<f32> = (0..b * cfg.latent_channels * t * h * w)
        .map(|i| ((i as f32) * 0.17).sin() * 0.5)
        .collect();

    let (c_out, oc, ot, oh, ow) = cpu.decode_cpu(&latents, b, t, h, w).unwrap();
    assert_eq!(oc, 3);
    assert_eq!(ot, cfg.output_frames(t));
    assert_eq!(oh, h * 8);
    assert_eq!(ow, w * 8);
    assert!(c_out.iter().all(|v| v.is_finite()));

    let Some(dev) = try_test_device() else {
        return;
    };
    let gpu = GpuMagi2TurboVaed::from_host(dev, &cpu);
    let (g_out, goc, got, goh, gow) = gpu.decode_gpu(&latents, b, t, h, w).unwrap();
    assert_eq!((goc, got, goh, gow), (oc, ot, oh, ow));
    let mut max_diff = 0.0f32;
    for (i, (&cv, &gv)) in c_out.iter().zip(g_out.iter()).enumerate() {
        let d = (cv - gv).abs();
        max_diff = max_diff.max(d);
        assert!(
            d < 1e-4,
            "TurboVAED CPU-vs-GPU mismatch at {i}: cpu={cv} gpu={gv} diff={d}"
        );
    }
    eprintln!("TurboVAED synthetic CPU-vs-GPU max_diff={max_diff:.3e}");
}

#[test]
fn turbovae_live_checkpoint_gpu_decode_when_staged() {
    let Ok(model_dir) = std::env::var("DUBU_MAGI2_TURBOVAE_DIR") else {
        return;
    };
    let Some(dev) = try_test_device() else {
        return;
    };
    let dir = Path::new(&model_dir);
    let cfg_str = std::fs::read_to_string(dir.join("config.json")).unwrap();
    let cfg = Magi2TurboVaedConfig::from_json_str(&cfg_str).unwrap();
    let weights_path = dir.join("model.safetensors");
    let rep = Magi2TurboVaed::inspect_safetensors_header(&weights_path).unwrap();
    assert_eq!(rep.total_tensors, 80);
    assert!(rep.has_conv_in && rep.has_conv_out);
    assert_eq!(rep.mid_resnets, 3);
    assert_eq!(rep.up_blocks, 4);

    let t_load = std::time::Instant::now();
    let cpu = Magi2TurboVaed::load_safetensors(&weights_path, cfg.clone()).unwrap();
    let gpu_f32 =
        GpuMagi2TurboVaed::from_host_with_precision(dev.clone(), &cpu, GpuTurboVaedPrecision::F32);
    let load_ms = t_load.elapsed().as_secs_f64() * 1e3;

    // 1. Small latent [1, 48, 2, 4, 4] -> [1, 3, 5, 64, 64]: cold + 3 warmed runs
    let (b, t, h, w) = (1, 2, 4, 4);
    let latents: Vec<f32> = (0..b * 48 * t * h * w)
        .map(|i| ((i as f32) * 0.037).sin() * 0.6)
        .collect();
    let t_cold = std::time::Instant::now();
    let (out_f32, oc, ot, oh, ow) = gpu_f32.decode_gpu(&latents, b, t, h, w).unwrap();
    let cold_ms = t_cold.elapsed().as_secs_f64() * 1e3;
    let mut warm_ms = Vec::new();
    for _ in 0..3 {
        let t0 = std::time::Instant::now();
        let _ = gpu_f32.decode_gpu(&latents, b, t, h, w).unwrap();
        warm_ms.push(t0.elapsed().as_secs_f64() * 1e3);
    }
    warm_ms.sort_by(f64::total_cmp);
    assert_eq!((oc, ot, oh, ow), (3, 5, 64, 64));
    assert!(out_f32.iter().all(|v| v.is_finite()));
    let min_v = out_f32.iter().copied().fold(f32::INFINITY, f32::min);
    let max_v = out_f32.iter().copied().fold(f32::NEG_INFINITY, f32::max);
    let mean_v = out_f32.iter().sum::<f32>() / out_f32.len() as f32;
    assert!(max_v > min_v, "decoded video is degenerate constant");
    eprintln!(
        "MAGI-2-TurboVAED F32 [1,3,5,64,64]: load={load_ms:.1}ms cold={cold_ms:.1}ms warm_med={:.1}ms min={min_v:.4} max={max_v:.4} mean={mean_v:.4}",
        warm_ms[1]
    );

    // 2. Compare F16Packed / Fp8E4M3 / W8A8Int8 vs F32 on [1, 48, 2, 4, 4] and [1, 48, 2, 16, 16]
    let f32_mb = gpu_f32.weight_bytes() as f64 / (1024.0 * 1024.0);
    eprintln!("MAGI-2-TurboVAED F32 weights={f32_mb:.2} MB");

    let (h2, w2) = (16usize, 16usize);
    let lat2: Vec<f32> = (0..b * 48 * t * h2 * w2)
        .map(|i| ((i as f32) * 0.019).sin() * 0.5)
        .collect();
    let t_f32_lg = std::time::Instant::now();
    let (o2, oc2, ot2, oh2, ow2) = gpu_f32.decode_gpu(&lat2, b, t, h2, w2).unwrap();
    let f32_lg_ms = t_f32_lg.elapsed().as_secs_f64() * 1e3;
    assert_eq!((oc2, ot2, oh2, ow2), (3, 5, 256, 256));
    assert!(o2.iter().all(|v| v.is_finite()));
    eprintln!("MAGI-2-TurboVAED F32 [1,3,5,256,256]: {f32_lg_ms:.1}ms");

    for (label, prec, err_lim_64, err_lim_256) in [
        (
            "F16Packed",
            GpuTurboVaedPrecision::F16Packed,
            5e-2f32,
            5e-2f32,
        ),
        ("Fp8E4M3", GpuTurboVaedPrecision::Fp8E4M3, 0.25f32, 0.35f32),
        (
            "W8A8Int8",
            GpuTurboVaedPrecision::W8A8Int8,
            0.50f32,
            0.60f32,
        ),
    ] {
        let gpu_q = GpuMagi2TurboVaed::from_host_with_precision(dev.clone(), &cpu, prec);
        let q_mb = gpu_q.weight_bytes() as f64 / (1024.0 * 1024.0);
        let saved_pct = (1.0 - q_mb / f32_mb) * 100.0;
        let wmma = gpu_q.uses_implicit_wmma();

        let (out_q, _, _, _, _) = gpu_q.decode_gpu(&latents, b, t, h, w).unwrap();
        let mut warm_s = Vec::new();
        for _ in 0..3 {
            let t0 = std::time::Instant::now();
            let _ = gpu_q.decode_gpu(&latents, b, t, h, w).unwrap();
            warm_s.push(t0.elapsed().as_secs_f64() * 1e3);
        }
        warm_s.sort_by(f64::total_cmp);
        let n_nan = out_q.iter().filter(|v| !v.is_finite()).count();
        assert_eq!(
            n_nan, 0,
            "{label} [64,64] produced {n_nan} non-finite values"
        );
        let min_q = out_q.iter().copied().fold(f32::INFINITY, f32::min);
        let max_q = out_q.iter().copied().fold(f32::NEG_INFINITY, f32::max);
        assert!(max_q > min_q, "{label} [64,64] degenerate");
        let max_err = out_f32
            .iter()
            .zip(&out_q)
            .map(|(a, b)| (a - b).abs())
            .fold(0.0f32, f32::max);
        let ref_norm = out_f32
            .iter()
            .map(|v| (*v as f64).powi(2))
            .sum::<f64>()
            .sqrt()
            .max(1e-12);
        let rel_l2 = out_f32
            .iter()
            .zip(&out_q)
            .map(|(a, b)| ((*a - *b) as f64).powi(2))
            .sum::<f64>()
            .sqrt()
            / ref_norm;
        eprintln!(
            "MAGI-2-TurboVAED {label} (wmma={wmma}, {q_mb:.2} MB, -{saved_pct:.1}% vs F32) [1,3,5,64,64]: warm_med={:.1}ms max_abs_err_vs_f32={max_err:.6} rel_l2={rel_l2:.4} min={min_q:.4} max={max_q:.4}",
            warm_s[1]
        );
        assert!(
            max_err < err_lim_64,
            "{label} [64,64] err={max_err} >= {err_lim_64}"
        );

        let t_lg = std::time::Instant::now();
        let (o2_q, _, _, _, _) = gpu_q.decode_gpu(&lat2, b, t, h2, w2).unwrap();
        let lg_cold_ms = t_lg.elapsed().as_secs_f64() * 1e3;
        let mut warm_lg = Vec::new();
        for _ in 0..3 {
            let t0 = std::time::Instant::now();
            let _ = gpu_q.decode_gpu(&lat2, b, t, h2, w2).unwrap();
            warm_lg.push(t0.elapsed().as_secs_f64() * 1e3);
        }
        warm_lg.sort_by(f64::total_cmp);
        assert!(
            o2_q.iter().all(|v| v.is_finite()),
            "{label} [256,256] produced non-finite values"
        );
        let min2 = o2_q.iter().copied().fold(f32::INFINITY, f32::min);
        let max2 = o2_q.iter().copied().fold(f32::NEG_INFINITY, f32::max);
        assert!(max2 > min2, "{label} [256,256] degenerate");
        let max_lg_err = o2
            .iter()
            .zip(&o2_q)
            .map(|(a, b)| (a - b).abs())
            .fold(0.0f32, f32::max);
        let ref2_norm = o2
            .iter()
            .map(|v| (*v as f64).powi(2))
            .sum::<f64>()
            .sqrt()
            .max(1e-12);
        let rel2_l2 = o2
            .iter()
            .zip(&o2_q)
            .map(|(a, b)| ((*a - *b) as f64).powi(2))
            .sum::<f64>()
            .sqrt()
            / ref2_norm;
        eprintln!(
            "MAGI-2-TurboVAED {label} [1,3,5,256,256]: cold={lg_cold_ms:.1}ms warm_med={:.1}ms speedup_vs_f32={:.2}x max_abs_err_vs_f32={max_lg_err:.6} rel_l2={rel2_l2:.4} min={min2:.4} max={max2:.4}",
            warm_lg[1],
            f32_lg_ms / warm_lg[1].max(1e-6)
        );
        assert!(
            max_lg_err < err_lim_256,
            "{label} [256,256] err={max_lg_err} >= {err_lim_256}"
        );
    }
}
