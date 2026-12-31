use super::cpu::*;
use super::*;
use crate::models::diffusion::gpu_ops::try_test_device;

const UPSTREAM_MODEL_CONFIG: &str = r#"{
  "transformer": {
    "depth": 2,
    "config": { "rotary_pos_emb": true, "dim_heads": 32 }
  },
  "encoder": {
    "config": {
      "in_channels": 2, "channels": 128, "c_mults": [1, 2, 4, 8, 16],
      "strides": [2, 4, 4, 4, 8], "latent_dim": 128, "use_snake": true
    }
  },
  "decoder": {
    "config": {
      "out_channels": 2, "channels": 128, "c_mults": [1, 2, 4, 8, 16],
      "strides": [2, 4, 4, 4, 8], "latent_dim": 64,
      "use_nearest_upsample": false, "use_snake": true, "final_tanh": false
    }
  },
  "latent_dim": 64,
  "downsampling_ratio": 1024,
  "io_channels": 2
}"#;

#[test]
fn parses_exact_upstream_ear_vae_config() {
    let cfg = EarVaeConfig::from_model_config_json(UPSTREAM_MODEL_CONFIG).unwrap();
    assert_eq!(cfg, EarVaeConfig::ear_vae_44k());
    assert_eq!(cfg.hop_size(), 1024);
    assert_eq!(cfg.rot_dim(), 32);
    assert_eq!(cfg.widths(), vec![128, 128, 256, 512, 1024, 2048]);
}

#[test]
fn weight_norm_and_snake_beta_match_pytorch() {
    let w = weight_norm_combine(&[5.0], &[3.0, 4.0], 1, 2).unwrap();
    assert!((w[0] - 3.0).abs() < 1e-6);
    assert!((w[1] - 4.0).abs() < 1e-6);

    let y = snake_beta_scalar(0.5, 0.2, -0.3);
    let expected =
        0.5 + (1.0 / ((-0.3f32).exp() + SNAKE_EPS)) * ((0.5 * 0.2f32.exp()).sin().powi(2));
    assert!((y - expected).abs() < 1e-6);
}

#[test]
fn loads_audio_latent_stats_safetensors() {
    let tmp = tempfile::tempdir().unwrap();
    let path = tmp.path().join("audio_latent_stats.safetensors");
    let mut payload = Vec::with_capacity(512);
    for &v in &MAGI2_AUDIO_LATENT_MEAN {
        payload.extend_from_slice(&v.to_le_bytes());
    }
    for &v in &MAGI2_AUDIO_LATENT_STD {
        payload.extend_from_slice(&v.to_le_bytes());
    }
    let hdr = serde_json::to_vec(&serde_json::json!({
        "mean": { "dtype": "F32", "shape": [64], "data_offsets": [0, 256] },
        "std": { "dtype": "F32", "shape": [64], "data_offsets": [256, 512] }
    }))
    .unwrap();
    let mut raw = Vec::new();
    raw.extend_from_slice(&(hdr.len() as u64).to_le_bytes());
    raw.extend_from_slice(&hdr);
    raw.extend_from_slice(&payload);
    std::fs::write(&path, &raw).unwrap();
    let (m, s) = load_audio_latent_stats_safetensors(&path).unwrap();
    assert_eq!(m.len(), 64);
    assert_eq!(s.len(), 64);
    assert!((m[0] - MAGI2_AUDIO_LATENT_MEAN[0]).abs() < 1e-7);
    assert!((s[63] - MAGI2_AUDIO_LATENT_STD[63]).abs() < 1e-7);
}

#[test]
fn ear_vae_synthetic_cpu_vs_gpu_parity() {
    let cfg = EarVaeConfig::tiny_for_test();
    let cpu = EarVaeDecoder::synthetic_for_test(cfg.clone(), 0x2026_1229).unwrap();
    let (batch, frames) = (1, 5);
    let latents: Vec<f32> = (0..batch * frames * cfg.latent_dim)
        .map(|i| ((i as f32) * 0.13).sin() * 0.5)
        .collect();
    let cpu_wav = cpu.decode_cpu(&latents, batch, frames).unwrap();
    assert_eq!(
        cpu_wav.len(),
        batch * cfg.io_channels * frames * cfg.hop_size()
    );
    assert!(cpu_wav.iter().all(|v| v.is_finite()));
    assert!(cpu_wav.iter().any(|&v| v.abs() > 1e-4));

    let Some(dev) = try_test_device() else {
        return;
    };
    let gpu = GpuEarVaeDecoder::from_host(dev, &cpu);
    let gpu_wav = gpu.decode_gpu(&latents, batch, frames).unwrap();
    assert_eq!(gpu_wav.len(), cpu_wav.len());
    let mut max_diff = 0.0f32;
    for (i, (&cv, &gv)) in cpu_wav.iter().zip(gpu_wav.iter()).enumerate() {
        let d = (cv - gv).abs();
        max_diff = max_diff.max(d);
        assert!(
            d < 1e-4,
            "EAR_VAE CPU-vs-GPU mismatch at {i}: cpu={cv} gpu={gv} diff={d}"
        );
    }
    eprintln!("EAR_VAE synthetic CPU-vs-GPU max_diff={max_diff:.3e}");
}

#[test]
fn ear_vae_live_checkpoint_gpu_decode_when_staged() {
    let Ok(model_dir) = std::env::var("DUBU_MAGI2_EARVAE_DIR") else {
        return;
    };
    let Some(dev) = try_test_device() else {
        return;
    };
    let dir = Path::new(&model_dir);
    let cfg_str = std::fs::read_to_string(dir.join("model_config.json")).unwrap();
    let cfg = EarVaeConfig::from_model_config_json(&cfg_str).unwrap();
    let stats_path = dir.join("audio_latent_stats.safetensors");
    let stats_opt = stats_path.exists().then_some(stats_path.as_path());
    let pyt_path = dir.join("ear_vae_44k.pyt");

    let t_load = std::time::Instant::now();
    let cpu = EarVaeDecoder::load_pyt(&pyt_path, stats_opt, cfg.clone()).unwrap();
    let gpu = GpuEarVaeDecoder::from_host(dev, &cpu);
    let load_ms = t_load.elapsed().as_secs_f64() * 1e3;

    // Decode 1 latent frame (1024 stereo samples) on CPU vs GPU for exact real-weight parity.
    let lat1: Vec<f32> = (0..64).map(|i| ((i as f32) * 0.17).sin() * 0.5).collect();
    let cpu_wav1 = cpu.decode_cpu(&lat1, 1, 1).unwrap();
    let t_g1 = std::time::Instant::now();
    let gpu_wav1 = gpu.decode_gpu(&lat1, 1, 1).unwrap();
    let g1_ms = t_g1.elapsed().as_secs_f64() * 1e3;
    assert_eq!(gpu_wav1.len(), 2 * 1024);
    assert!(gpu_wav1.iter().all(|v| v.is_finite()));
    let max_diff = cpu_wav1
        .iter()
        .zip(&gpu_wav1)
        .map(|(a, b)| (a - b).abs())
        .fold(0.0f32, f32::max);
    let min_v = gpu_wav1.iter().copied().fold(f32::INFINITY, f32::min);
    let max_v = gpu_wav1.iter().copied().fold(f32::NEG_INFINITY, f32::max);
    let rms = (gpu_wav1.iter().map(|v| v * v).sum::<f32>() / gpu_wav1.len() as f32).sqrt();
    assert!(max_v > min_v, "decoded audio is degenerate constant");
    assert!(
        max_diff < 1e-3,
        "EAR_VAE real-weight CPU-vs-GPU diff={max_diff}"
    );
    eprintln!(
        "EAR_VAE-44k real [1,2,1024]: load={load_ms:.1}ms decode={g1_ms:.1}ms cpu_vs_gpu_diff={max_diff:.3e} min={min_v:.4} max={max_v:.4} rms={rms:.4}"
    );

    // Benchmark 8 latent frames (~0.186s stereo 44.1 kHz = 8192 samples/ch).
    let lat8: Vec<f32> = (0..8 * 64)
        .map(|i| ((i as f32) * 0.09).sin() * 0.4)
        .collect();
    let t_cold = std::time::Instant::now();
    let wav8 = gpu.decode_gpu(&lat8, 1, 8).unwrap();
    let cold8_ms = t_cold.elapsed().as_secs_f64() * 1e3;
    assert_eq!(wav8.len(), 2 * 8 * 1024);
    assert!(wav8.iter().all(|v| v.is_finite()));
    let min8 = wav8.iter().copied().fold(f32::INFINITY, f32::min);
    let max8 = wav8.iter().copied().fold(f32::NEG_INFINITY, f32::max);
    assert!(max8 > min8, "decoded 8-frame audio is degenerate");
    eprintln!("EAR_VAE-44k real [1,2,8192]: cold={cold8_ms:.1}ms min={min8:.4} max={max8:.4}");
}
