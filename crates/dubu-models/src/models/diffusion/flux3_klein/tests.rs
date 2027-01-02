use super::*;
use crate::models::diffusion::gpu_ops::try_test_device;
use dubu_core::gguf::{GgufValue, GgufWriter};
use std::io::Write;

fn det_vec(len: usize, seed: f32, scale: f32) -> Vec<f32> {
    (0..len)
        .map(|i| (((i as f32) * seed + 0.17).sin()) * scale)
        .collect()
}

fn det_linear(out_dim: usize, in_dim: usize, seed: f32, scale: f32) -> LinearLayer {
    LinearLayer::new(
        out_dim,
        in_dim,
        det_vec(out_dim * in_dim, seed, scale),
        None,
    )
    .unwrap()
}

fn build_weights(cfg: &Flux3KleinConfig) -> Flux3KleinWeights {
    let d = cfg.hidden_size;
    let mlp = cfg.mlp_hidden;
    let make_blk = |s: f32| Flux3StreamBlockWeights {
        q_proj: det_linear(d, d, s + 0.1, 0.04),
        k_proj: det_linear(d, d, s + 0.2, 0.04),
        v_proj: det_linear(d, d, s + 0.3, 0.04),
        attn_out: det_linear(d, d, s + 0.4, 0.04),
        mlp_in: det_linear(2 * mlp, d, s + 0.5, 0.04),
        mlp_out: det_linear(d, mlp, s + 0.6, 0.04),
        query_norm: vec![1.0; cfg.head_dim],
        key_norm: vec![1.0; cfg.head_dim],
    };
    Flux3KleinWeights {
        time_in_1: det_linear(d, cfg.time_embed_dim, 0.11, 0.06),
        time_in_2: det_linear(d, d, 0.19, 0.06),
        ref_time_in_1: if cfg.flow_map {
            Some(det_linear(d, cfg.time_embed_dim, 0.23, 0.06))
        } else {
            None
        },
        ref_time_in_2: if cfg.flow_map {
            Some(det_linear(d, d, 0.29, 0.06))
        } else {
            None
        },
        emb_in_image: det_linear(d, cfg.in_channels, 0.31, 0.06),
        txt_in: det_linear(d, cfg.context_dim, 0.37, 0.05),
        early_mod_image: det_linear(3 * d, d, 0.41, 0.05),
        early_mod_txt: det_linear(3 * d, d, 0.43, 0.05),
        single_mod_image: det_linear(3 * d, d, 0.47, 0.05),
        single_mod_txt: det_linear(3 * d, d, 0.53, 0.05),
        dual_image_blocks: (0..cfg.dual_depth)
            .map(|i| make_blk(1.0 + i as f32))
            .collect(),
        dual_txt_blocks: (0..cfg.dual_depth)
            .map(|i| make_blk(5.0 + i as f32))
            .collect(),
        single_blocks: (0..cfg.single_depth)
            .map(|i| make_blk(10.0 + i as f32))
            .collect(),
        final_mod: det_linear(2 * d, d, 20.1, 0.05),
        final_linear: det_linear(cfg.in_channels, d, 20.7, 0.05),
    }
}

fn max_abs_diff(a: &[f32], b: &[f32]) -> f32 {
    assert_eq!(a.len(), b.len());
    a.iter()
        .zip(b.iter())
        .map(|(x, y)| (x - y).abs())
        .fold(0.0f32, f32::max)
}

#[test]
fn flux3_klein_cpu_vs_gpu_strict_parity_and_quantized() {
    let Some(dev) = try_test_device() else {
        return;
    };

    // 1. Tiny config (`head_dim = 8`).
    let cfg = Flux3KleinConfig::tiny_for_test();
    let weights = build_weights(&cfg);
    let cpu = Flux3KleinDitModel::new(cfg.clone(), weights.clone());
    let gpu = GpuFlux3KleinDitModel::from_host_weights(
        dev.clone(),
        cfg.clone(),
        &weights,
        GpuWeightFormat::F32,
    )
    .unwrap();

    let img = det_vec(4 * 4 * cfg.in_channels, 0.61, 0.3);
    let txt = det_vec(5 * cfg.context_dim, 0.73, 0.25);
    let cpu_out = cpu
        .forward_step(&img, 4, 4, &txt, 5, 0.75, Some(0.25))
        .unwrap();
    let gpu_out = gpu
        .forward_step_gpu(&img, 4, 4, &txt, 5, 0.75, Some(0.25))
        .unwrap();
    let diff = max_abs_diff(&cpu_out, &gpu_out);
    assert!(diff < 1e-4, "Flux-3 Klein tiny F32 max_abs={diff}");

    // 2. FlashAttention config (`head_dim = 64`, `hidden = 128`) + Q8_0 / BF16 / W8A8 parity!
    let fcfg = Flux3KleinConfig::tiny_flash_for_test();
    let fw = build_weights(&fcfg);
    let cpu_f = Flux3KleinDitModel::new(fcfg.clone(), fw.clone());
    let img_f = det_vec(4 * 4 * fcfg.in_channels, 0.51, 0.25);
    let txt_f = det_vec(4 * fcfg.context_dim, 0.67, 0.2);
    let ref_out = cpu_f
        .forward_step(&img_f, 4, 4, &txt_f, 4, 0.8, Some(0.0))
        .unwrap();

    let gpu_f32 = GpuFlux3KleinDitModel::from_host_weights(
        dev.clone(),
        fcfg.clone(),
        &fw,
        GpuWeightFormat::F32,
    )
    .unwrap();
    let out_f32 = gpu_f32
        .forward_step_gpu(&img_f, 4, 4, &txt_f, 4, 0.8, Some(0.0))
        .unwrap();
    let diff_f = max_abs_diff(&ref_out, &out_f32);
    assert!(
        diff_f < 2e-3,
        "Flux-3 Klein FlashAttention (head_dim=64) F32 max_abs={diff_f}"
    );

    for (fmt, tol) in [
        (GpuWeightFormat::Q8_0SoA, 5e-2),
        (GpuWeightFormat::Bf16Packed, 5e-2),
        (GpuWeightFormat::W8A8Int8, 5e-2),
        (GpuWeightFormat::W8A8Int8ConvRot { group_size: 64 }, 5e-2),
        (GpuWeightFormat::Fp8E4M3Scaled, 8e-2),
    ] {
        let gpu_q =
            GpuFlux3KleinDitModel::from_host_weights(dev.clone(), fcfg.clone(), &fw, fmt).unwrap();
        let out_q = gpu_q
            .forward_step_gpu(&img_f, 4, 4, &txt_f, 4, 0.8, Some(0.0))
            .unwrap();
        assert!(out_q.iter().all(|v| v.is_finite()));
        let d_q = max_abs_diff(&ref_out, &out_q);
        assert!(
            d_q < tol,
            "Flux-3 Klein {fmt:?} quantized parity max_abs={d_q} (tol={tol})"
        );
    }

    // Verify CPU-vs-GPU TeaCache parity (exact same hit/miss schedule & residual reuse).
    let sched = RectifiedFlowSchedule::new(6, 1.0).unwrap();
    let sigmas = sched.sigmas();
    let tc_cfg = TeaCacheConfig {
        enabled: true,
        rel_l1_thresh: 0.45,
        poly_coeffs: [0.0, 0.0, 0.0, 1.0, 0.0],
        first_step_unconditional: true,
        last_step_unconditional: true,
        max_consecutive_skips: 2,
        forecast_order: Default::default(),
    };
    let mut host_tc = TeaCacheHostState::new(tc_cfg);
    let mut cpu_sample = img_f.clone();
    for (i, pair) in sigmas.windows(2).enumerate() {
        let v = cpu_f
            .forward_step_cached(
                &cpu_sample,
                4,
                4,
                &txt_f,
                4,
                pair[0],
                Some(pair[1]),
                i,
                6,
                Some(&mut host_tc),
            )
            .unwrap();
        RectifiedFlowSchedule::euler_step(&mut cpu_sample, &v, pair[1] - pair[0]).unwrap();
    }
    let (gpu_sample, gpu_stats) = gpu_f32
        .denoise_gpu_with_teacache(&img_f, 4, 4, &txt_f, 4, sched, tc_cfg)
        .unwrap();
    assert_eq!(host_tc.stats().cache_hits, gpu_stats.cache_hits);
    assert!(gpu_stats.cache_hits >= 1);
    let tc_parity = max_abs_diff(&cpu_sample, &gpu_sample);
    assert!(
        tc_parity < 5e-3,
        "Flux-3 Klein TeaCache CPU-vs-GPU parity max_abs={tc_parity}"
    );
}

#[test]
fn flux3_klein_synthetic_gguf_and_safetensors_roundtrip() {
    let cfg = Flux3KleinConfig::tiny_for_test();
    let w = build_weights(&cfg);
    let dir = std::env::temp_dir().join(format!("dubu_flux3_klein_test_{}", std::process::id()));
    std::fs::create_dir_all(&dir).unwrap();
    let gguf_path = dir.join("flux3_tiny.gguf");

    let mut writer = GgufWriter::new();
    writer.add_kv(
        "general.architecture",
        GgufValue::String("flux".to_string()),
    );
    writer.add_kv("model", GgufValue::String("f3-image-small".to_string()));
    fn add_lin<'a>(writer: &mut GgufWriter<'a>, name: &str, l: &'a LinearLayer) {
        writer.add_tensor(
            name,
            vec![l.in_dim, l.out_dim],
            GgmlType::F32,
            bytemuck::cast_slice(&l.weight),
        );
    }
    fn add_vec<'a>(writer: &mut GgufWriter<'a>, name: &str, v: &'a [f32]) {
        writer.add_tensor(name, vec![v.len()], GgmlType::F32, bytemuck::cast_slice(v));
    }
    add_lin(&mut writer, "time_in.in_layer.weight", &w.time_in_1);
    add_lin(&mut writer, "time_in.out_layer.weight", &w.time_in_2);
    add_lin(
        &mut writer,
        "ref_time_in.in_layer.weight",
        w.ref_time_in_1.as_ref().unwrap(),
    );
    add_lin(
        &mut writer,
        "ref_time_in.out_layer.weight",
        w.ref_time_in_2.as_ref().unwrap(),
    );
    add_lin(&mut writer, "emb_in.image.weight", &w.emb_in_image);
    add_lin(&mut writer, "txt_in.weight", &w.txt_in);
    add_lin(
        &mut writer,
        "early_stream_modulations.image.lin.weight",
        &w.early_mod_image,
    );
    add_lin(
        &mut writer,
        "early_stream_modulations.txt.lin.weight",
        &w.early_mod_txt,
    );
    add_lin(
        &mut writer,
        "single_stream_modulations.image.lin.weight",
        &w.single_mod_image,
    );
    add_lin(
        &mut writer,
        "single_stream_modulations.txt.lin.weight",
        &w.single_mod_txt,
    );
    add_lin(
        &mut writer,
        "final_layer.image.adaLN_modulation.1.weight",
        &w.final_mod,
    );
    add_lin(
        &mut writer,
        "final_layer.image.linear.weight",
        &w.final_linear,
    );
    for (i, b) in w.dual_image_blocks.iter().enumerate() {
        let p = format!("content_mode_blocks.image.{i}");
        add_lin(&mut writer, &format!("{p}.q_proj.weight"), &b.q_proj);
        add_lin(&mut writer, &format!("{p}.k_proj.weight"), &b.k_proj);
        add_lin(&mut writer, &format!("{p}.v_proj.weight"), &b.v_proj);
        add_lin(&mut writer, &format!("{p}.attn_out.weight"), &b.attn_out);
        add_lin(&mut writer, &format!("{p}.mlp_in.weight"), &b.mlp_in);
        add_lin(&mut writer, &format!("{p}.mlp_out.weight"), &b.mlp_out);
        add_vec(
            &mut writer,
            &format!("{p}.norm.query_norm.scale"),
            &b.query_norm,
        );
        add_vec(
            &mut writer,
            &format!("{p}.norm.key_norm.scale"),
            &b.key_norm,
        );
    }
    for (i, b) in w.dual_txt_blocks.iter().enumerate() {
        let p = format!("txt_mode_blocks.{i}");
        add_lin(&mut writer, &format!("{p}.q_proj.weight"), &b.q_proj);
        add_lin(&mut writer, &format!("{p}.k_proj.weight"), &b.k_proj);
        add_lin(&mut writer, &format!("{p}.v_proj.weight"), &b.v_proj);
        add_lin(&mut writer, &format!("{p}.attn_out.weight"), &b.attn_out);
        add_lin(&mut writer, &format!("{p}.mlp_in.weight"), &b.mlp_in);
        add_lin(&mut writer, &format!("{p}.mlp_out.weight"), &b.mlp_out);
        add_vec(
            &mut writer,
            &format!("{p}.norm.query_norm.scale"),
            &b.query_norm,
        );
        add_vec(
            &mut writer,
            &format!("{p}.norm.key_norm.scale"),
            &b.key_norm,
        );
    }
    for (i, b) in w.single_blocks.iter().enumerate() {
        let p = format!("single_blocks.{i}");
        add_lin(&mut writer, &format!("{p}.q_proj.weight"), &b.q_proj);
        add_lin(&mut writer, &format!("{p}.k_proj.weight"), &b.k_proj);
        add_lin(&mut writer, &format!("{p}.v_proj.weight"), &b.v_proj);
        add_lin(&mut writer, &format!("{p}.attn_out.weight"), &b.attn_out);
        add_lin(&mut writer, &format!("{p}.mlp_in.weight"), &b.mlp_in);
        add_lin(&mut writer, &format!("{p}.mlp_out.weight"), &b.mlp_out);
        add_vec(
            &mut writer,
            &format!("{p}.norm.query_norm.scale"),
            &b.query_norm,
        );
        add_vec(
            &mut writer,
            &format!("{p}.norm.key_norm.scale"),
            &b.key_norm,
        );
    }
    writer.write_to(&gguf_path).unwrap();

    let report = inspect_flux3_klein_gguf(&gguf_path).unwrap();
    assert_eq!(report.dual_image_blocks, cfg.dual_depth);
    assert_eq!(report.dual_txt_blocks, cfg.dual_depth);
    assert_eq!(report.single_blocks, cfg.single_depth);
    assert!(report.has_flow_map_ref_time);
    assert!(report.has_txt_in);
    assert!(report.has_final_layer);

    let loaded_cpu = Flux3KleinDitModel::new(
        cfg.clone(),
        load_flux3_klein_gguf_host(&gguf_path, &cfg).unwrap(),
    );
    let img = det_vec(2 * 2 * cfg.in_channels, 0.33, 0.3);
    let txt = det_vec(3 * cfg.context_dim, 0.47, 0.25);
    let c_out = loaded_cpu
        .forward_step(&img, 2, 2, &txt, 3, 0.5, Some(0.1))
        .unwrap();
    assert_eq!(c_out.len(), 2 * 2 * cfg.in_channels);
    assert!(c_out.iter().all(|v| v.is_finite()));
    if let Some(dev) = try_test_device() {
        let loaded_gpu =
            GpuFlux3KleinDitModel::from_gguf(dev, &gguf_path, cfg.clone(), None).unwrap();
        let g_out = loaded_gpu
            .forward_step_gpu(&img, 2, 2, &txt, 3, 0.5, Some(0.1))
            .unwrap();
        assert!(max_abs_diff(&c_out, &g_out) < 1e-4);
    }

    // Also validate safetensors header inspector with a tiny synthetic file.
    let st_path = dir.join("flux3_hdr.safetensors");
    let hdr = serde_json::json!({
        "content_mode_blocks.image.0.q_proj.weight": {"dtype": "BF16", "shape": [16, 16], "data_offsets": [0, 512]},
        "txt_mode_blocks.0.q_proj.weight": {"dtype": "BF16", "shape": [16, 16], "data_offsets": [512, 1024]},
        "single_blocks.0.q_proj.weight": {"dtype": "BF16", "shape": [16, 16], "data_offsets": [1024, 1536]},
        "ref_time_in.in_layer.weight": {"dtype": "BF16", "shape": [16, 16], "data_offsets": [1536, 2048]},
        "txt_in.weight": {"dtype": "BF16", "shape": [16, 24], "data_offsets": [2048, 2816]},
        "final_layer.image.linear.weight": {"dtype": "BF16", "shape": [8, 16], "data_offsets": [2816, 3072]}
    });
    let hdr_bytes = serde_json::to_vec(&hdr).unwrap();
    let mut f = File::create(&st_path).unwrap();
    f.write_all(&(hdr_bytes.len() as u64).to_le_bytes())
        .unwrap();
    f.write_all(&hdr_bytes).unwrap();
    f.write_all(&vec![0u8; 3072]).unwrap();
    let st_rep = inspect_flux3_klein_safetensors(&st_path).unwrap();
    assert_eq!(st_rep.dual_image_blocks, 1);
    assert_eq!(st_rep.dual_txt_blocks, 1);
    assert_eq!(st_rep.single_blocks, 1);
    assert!(st_rep.has_flow_map_ref_time);

    let _ = std::fs::remove_dir_all(&dir);
}

#[test]
fn flux3_klein_inspects_real_staged_gguf() {
    let Ok(root) = std::env::var("DUBU_REAL_MEDIA_ROOT") else {
        return;
    };
    let path = Path::new(&root).join("diffusion_models/flux-3-image-klein-Q8_0.gguf");
    let rep = inspect_flux3_klein_gguf(&path).unwrap();
    assert_eq!(rep.total_tensors, 359);
    assert_eq!(rep.dual_image_blocks, 5);
    assert_eq!(rep.dual_txt_blocks, 5);
    assert_eq!(rep.single_blocks, 28);
    assert!(rep.has_flow_map_ref_time);
    assert!(rep.has_image_cond_stream);
    assert!(rep.has_txt_in);
    assert!(rep.has_final_layer);
    assert_eq!(rep.model_name.as_deref(), Some("f3-image-small"));
}
