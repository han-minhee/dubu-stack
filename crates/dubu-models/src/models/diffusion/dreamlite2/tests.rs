use super::*;
use crate::models::diffusion::gpu_ops::{GpuWeightFormat, try_test_device};
use crate::models::diffusion::teacache::{TeaCacheConfig, TeaCacheHostState};

#[test]
fn dreamlite2_config_and_schedule_match_upstream() {
    let base = DreamLite2Config::dreamlite2_base();
    base.validate().unwrap();
    assert_eq!(base.hidden_size(), 1152);
    assert_eq!(base.cross_attention_dim(), 1152);
    assert_eq!(base.mlp_hidden_size(), 2880);
    assert_eq!(base.default_steps, 20);
    assert!(base.uses_cfg);

    let mobile = DreamLite2Config::dreamlite2_mobile();
    mobile.validate().unwrap();
    assert_eq!(mobile.default_steps, 4);
    assert!(!mobile.uses_cfg);

    let sched = DreamLite2Schedule::for_variant(DreamLite2Variant::Mobile, None).unwrap();
    let sigmas = sched.sigmas(1024);
    assert_eq!(sigmas.len(), 5);
    assert_eq!(sigmas[4], 0.0);
    assert!(sigmas.windows(2).all(|w| w[0] > w[1]));

    let mut sample = vec![1.0f32, 2.0];
    DreamLite2Schedule::euler_step(&mut sample, &[-0.5, 1.0], 0.25).unwrap();
    assert!((sample[0] - 0.875).abs() < 1e-6);
    assert!((sample[1] - 2.25).abs() < 1e-6);
}

#[test]
fn dreamlite2_cfg_and_multiref_mrope_behavior() {
    let c2 = apply_cfg_2branch(&[1.0, 2.0], &[3.0, 6.0], 2.5).unwrap();
    assert!((c2[0] - 6.0).abs() < 1e-6);
    assert!((c2[1] - 12.0).abs() < 1e-6);

    let c3 = apply_cfg_3branch(&[0.0], &[2.0], &[5.0], 1.5, 2.0).unwrap();
    assert!((c3[0] - 9.0).abs() < 1e-6);

    let (cos0, sin0) = build_dreamlite2_3d_mrope_tables(4, 4, 0, 16, [2, 3, 3], 10_000.0);
    let (cos1, sin1) = build_dreamlite2_3d_mrope_tables(4, 4, 10, 16, [2, 3, 3], 10_000.0);
    assert_eq!(cos0.len(), 16 * 16);
    assert!((cos0[0] - cos1[0]).abs() > 0.01);
    assert!((sin0[0] - sin1[0]).abs() > 0.01);
}

#[test]
fn dreamlite2_cpu_vs_gpu_and_teacache_parity() {
    let cfg = DreamLite2Config::tiny_for_test();
    let host = DreamLite2HostModel::new_synthetic(cfg.clone(), 42);
    let h = 4usize;
    let w = 4usize;
    let latent: Vec<f32> = (0..cfg.in_channels * h * w)
        .map(|i| (i as f32 * 0.13).sin() * 0.4)
        .collect();
    let caption: Vec<f32> = (0..3 * cfg.caption_channels)
        .map(|i| (i as f32 * 0.19).cos() * 0.3)
        .collect();

    let cpu_out = host.forward(&latent, h, w, 0.5, &caption, 0).unwrap();
    assert_eq!(cpu_out.len(), cfg.out_channels * h * w);
    assert!(cpu_out.iter().all(|v| v.is_finite()));

    let mut tc = TeaCacheHostState::new(TeaCacheConfig::balanced());
    let _s0 = host
        .forward_with_teacache(&latent, h, w, 0.9, &caption, 0, 0, 4, Some(&mut tc))
        .unwrap();
    let _s1 = host
        .forward_with_teacache(&latent, h, w, 0.89, &caption, 0, 1, 4, Some(&mut tc))
        .unwrap();
    assert_eq!(tc.stats().total_steps, 2);

    if let Some(dev) = try_test_device() {
        let gpu = DreamLite2GpuModel::from_host(dev, &host, GpuWeightFormat::F32).unwrap();
        let gpu_out = gpu.forward_host(&latent, h, w, 0.5, &caption, 0).unwrap();
        let max_err = cpu_out
            .iter()
            .zip(gpu_out.iter())
            .map(|(a, b)| (a - b).abs())
            .fold(0.0f32, f32::max);
        assert!(max_err < 1e-3, "DreamLite2 CPU vs GPU max_err={max_err}");
    }
}

#[test]
fn dreamlite2_taef2_roundtrip_and_safetensors_headers() {
    let cfg = Taef2Config::tiny_for_test();
    let vae = Taef2HostModel::new_synthetic(cfg, 7);
    let img: Vec<f32> = (0..3 * 4 * 4)
        .map(|i| ((i as f32 * 0.2).sin()).clamp(-1.0, 1.0))
        .collect();
    let lat = vae.encode(&img, 4, 4).unwrap();
    assert_eq!(lat.len(), 4 * 2 * 2);
    let rec = vae.decode(&lat, 2, 2).unwrap();
    assert_eq!(rec.len(), 3 * 4 * 4);
    assert!(rec.iter().all(|&v| (-1.0..=1.0).contains(&v)));

    // Minimal safetensors header test for DreamLite2 transformer inspector.
    let dir = tempfile::tempdir().unwrap();
    let st_path = dir.path().join("dreamlite2.safetensors");
    let hdr = serde_json::json!({
        "caption_projection.linear_1.weight": {"dtype":"F32","shape":[1,1],"data_offsets":[0,4]},
        "caption_projection.linear_2.weight": {"dtype":"F32","shape":[1,1],"data_offsets":[4,8]},
        "time_embed.linear.weight": {"dtype":"F32","shape":[1,1],"data_offsets":[8,12]},
        "dl2_time_mlp.1.weight": {"dtype":"F32","shape":[1,1],"data_offsets":[12,16]},
        "dl2_down_blocks_L0.0.dwconv.weight": {"dtype":"F32","shape":[1,1],"data_offsets":[16,20]},
        "full_attention_blocks_before.0.attn1.to_q.weight": {"dtype":"F32","shape":[1,1],"data_offsets":[20,24]},
        "transformer_blocks.2.attn1.to_q.weight": {"dtype":"F32","shape":[1,1],"data_offsets":[24,28]},
        "full_attention_blocks_after.0.attn1.to_q.weight": {"dtype":"F32","shape":[1,1],"data_offsets":[28,32]}
    })
    .to_string();
    let mut bytes = Vec::new();
    bytes.extend_from_slice(&(hdr.len() as u64).to_le_bytes());
    bytes.extend_from_slice(hdr.as_bytes());
    bytes.resize(bytes.len() + 32, 0);
    std::fs::write(&st_path, &bytes).unwrap();
    let rep = inspect_dreamlite2_safetensors(&st_path).unwrap();
    assert_eq!(rep.total_tensors, 8);
    assert_eq!(rep.down_blocks_l0, 1);
    assert_eq!(rep.full_attn_before, 1);
    assert_eq!(rep.linear_attn_blocks, 1);
    assert_eq!(rep.full_attn_after, 1);
    assert!(rep.has_caption_projection && rep.has_time_embed);
}
