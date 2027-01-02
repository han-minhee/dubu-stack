use super::*;
use crate::models::diffusion::gpu_ops::try_test_device;
use std::io::Write;

fn det_vec(len: usize, seed: f32, scale: f32) -> Vec<f32> {
    (0..len)
        .map(|i| (((i as f32) * seed + 0.19).cos()) * scale)
        .collect()
}

fn det_linear(
    out_dim: usize,
    in_dim: usize,
    seed: f32,
    scale: f32,
    with_bias: bool,
) -> LinearLayer {
    LinearLayer::new(
        out_dim,
        in_dim,
        det_vec(out_dim * in_dim, seed, scale),
        if with_bias {
            Some(det_vec(out_dim, seed + 0.31, scale * 0.2))
        } else {
            None
        },
    )
    .unwrap()
}

fn build_weights(cfg: &Krea2TurboConfig) -> Krea2TurboWeights {
    let d = cfg.hidden_size;
    let kv_d = cfg.kv_dim();
    let mlp = cfg.mlp_hidden;
    let td = cfg.txt_dim;
    let t_mlp = cfg.txt_mlp_hidden;

    let txt_refiner_blocks = (0..cfg.txt_refiner_blocks)
        .map(|i| {
            let s = 1.0 + i as f32;
            Krea2TextRefinerBlockWeights {
                prenorm: vec![1.0; td],
                postnorm: vec![1.0; td],
                qnorm: vec![1.0; cfg.head_dim],
                knorm: vec![1.0; cfg.head_dim],
                wq: det_linear(td, td, s + 0.1, 0.04, false),
                wk: det_linear(td, td, s + 0.2, 0.04, false),
                wv: det_linear(td, td, s + 0.3, 0.04, false),
                wo: det_linear(td, td, s + 0.4, 0.04, false),
                attn_gate: det_linear(td, td, s + 0.5, 0.04, false),
                mlp_gate: det_linear(t_mlp, td, s + 0.6, 0.04, false),
                mlp_up: det_linear(t_mlp, td, s + 0.7, 0.04, false),
                mlp_down: det_linear(td, t_mlp, s + 0.8, 0.04, false),
            }
        })
        .collect();

    let blocks = (0..cfg.num_blocks)
        .map(|i| {
            let s = 5.0 + i as f32;
            Krea2DitBlockWeights {
                prenorm: vec![1.0; d],
                postnorm: vec![1.0; d],
                mod_lin: det_vec(6 * d, s + 0.05, 0.08),
                qnorm: vec![1.0; cfg.head_dim],
                knorm: vec![1.0; cfg.head_dim],
                wq: det_linear(d, d, s + 0.1, 0.04, false),
                wk: det_linear(kv_d, d, s + 0.2, 0.04, false),
                wv: det_linear(kv_d, d, s + 0.3, 0.04, false),
                wo: det_linear(d, d, s + 0.4, 0.04, false),
                attn_gate: det_linear(d, d, s + 0.5, 0.04, false),
                mlp_gate: det_linear(mlp, d, s + 0.6, 0.04, false),
                mlp_up: det_linear(mlp, d, s + 0.7, 0.04, false),
                mlp_down: det_linear(d, mlp, s + 0.8, 0.04, false),
            }
        })
        .collect();

    Krea2TurboWeights {
        first: det_linear(d, cfg.patch_channels, 0.11, 0.06, true),
        tmlp_0: det_linear(d, cfg.time_embed_dim, 0.17, 0.05, true),
        tmlp_2: det_linear(d, d, 0.23, 0.05, true),
        tproj_1: det_linear(6 * d, d, 0.29, 0.04, true),
        txt_refiner_blocks,
        txtmlp_norm: vec![1.0; td],
        txtmlp_1: det_linear(d, td, 0.37, 0.05, true),
        txtmlp_3: det_linear(d, d, 0.41, 0.05, true),
        blocks,
        last_norm: vec![1.0; d],
        last_modulation: det_vec(2 * d, 0.53, 0.1),
        last_linear: det_linear(cfg.patch_channels, d, 0.59, 0.05, true),
    }
}

fn max_abs_diff(a: &[f32], b: &[f32]) -> f32 {
    assert_eq!(a.len(), b.len());
    a.iter()
        .zip(b.iter())
        .map(|(x, y)| (x - y).abs())
        .fold(0.0f32, f32::max)
}

fn write_test_safetensors(path: &Path, items: &[(&str, Vec<usize>, Vec<f32>)]) {
    let mut header = serde_json::Map::new();
    let mut payload = Vec::new();
    for (name, shape, data) in items {
        let start = payload.len();
        for &v in data {
            payload.extend_from_slice(&v.to_le_bytes());
        }
        let end = payload.len();
        header.insert(
            (*name).to_string(),
            serde_json::json!({
                "dtype": "F32",
                "shape": shape,
                "data_offsets": [start, end],
            }),
        );
    }
    let header_bytes = serde_json::to_vec(&header).unwrap();
    let mut f = File::create(path).unwrap();
    f.write_all(&(header_bytes.len() as u64).to_le_bytes())
        .unwrap();
    f.write_all(&header_bytes).unwrap();
    f.write_all(&payload).unwrap();
}

#[test]
fn krea2_turbo_taylorseer_forecasts_nonuniform_and_auto_disables_4step() {
    let cfg = Krea2TurboConfig::tiny_for_test();
    let weights = build_weights(&cfg);
    let model = Krea2TurboDitModel::new(cfg.clone(), weights);
    let img = det_vec(4 * 4 * cfg.patch_channels, 0.61, 0.3);
    let txt = det_vec(5 * cfg.txt_dim, 0.73, 0.25);

    // 8-step shifted schedule produces non-uniform timesteps; TaylorSeer stays enabled.
    let sched = RectifiedFlowSchedule::new(8, 3.0).unwrap();
    let taylor_cfg = TaylorSeerConfig {
        order: 2,
        warmup_steps: 0,
        forecast_interval: 2,
        total_steps: 8,
        min_steps_to_enable: 5,
    };
    let (out, _tc_stats, ts_stats) = model
        .denoise_with_taylorseer(&img, 4, 4, &txt, 5, sched, taylor_cfg)
        .unwrap();
    assert!(out.iter().all(|v| v.is_finite()));
    assert!(ts_stats.enabled);
    assert!(!ts_stats.auto_disabled);
    assert_eq!(ts_stats.total_steps, 8);

    // 4-step distilled trajectory auto-disables TaylorSeer (zero skips, exact uncached).
    let sched4 = RectifiedFlowSchedule::new(4, 1.0).unwrap();
    let (out4, tc4, ts4) = model
        .denoise_with_taylorseer(&img, 4, 4, &txt, 5, sched4, TaylorSeerConfig::new(2, 15))
        .unwrap();
    assert!(!ts4.enabled);
    assert!(ts4.auto_disabled);
    assert_eq!(ts4.total_steps, 4);
    assert_eq!(ts4.full_evaluations, 4);
    assert_eq!(ts4.forecast_checks, 0);
    assert_eq!(ts4.forecast_guided_skips, 0);
    assert_eq!(tc4.cache_hits, 0);
    let mut ref_sample = img.clone();
    for pair in sched4.sigmas().windows(2) {
        let vel = model
            .forward_step_cached(&ref_sample, 4, 4, &txt, 5, pair[0], 0, 1, None)
            .unwrap();
        RectifiedFlowSchedule::euler_step(&mut ref_sample, &vel, pair[1] - pair[0]).unwrap();
    }
    let max_diff = max_abs_diff(&out4, &ref_sample);
    assert!(max_diff < 1e-5, "4-step auto-disable drift={max_diff}");
}

#[test]
fn krea2_turbo_cpu_vs_gpu_strict_gqa_parity_and_quantized() {
    let Some(dev) = try_test_device() else {
        return;
    };

    // 1. Tiny GQA config (`4` Q / `2` KV heads, `head_dim = 8`).
    let cfg = Krea2TurboConfig::tiny_for_test();
    let weights = build_weights(&cfg);
    let cpu = Krea2TurboDitModel::new(cfg.clone(), weights.clone());
    let gpu = GpuKrea2TurboDitModel::from_host_weights(
        dev.clone(),
        cfg.clone(),
        &weights,
        GpuWeightFormat::F32,
    )
    .unwrap();

    let img = det_vec(4 * 4 * cfg.patch_channels, 0.61, 0.3);
    let txt = det_vec(5 * cfg.txt_dim, 0.73, 0.25);
    let cpu_out = cpu.forward_step(&img, 4, 4, &txt, 5, 0.6).unwrap();
    let gpu_out = gpu.forward_step_gpu(&img, 4, 4, &txt, 5, 0.6).unwrap();
    let diff = max_abs_diff(&cpu_out, &gpu_out);
    assert!(diff < 1e-4, "Krea-2 Turbo tiny GQA F32 max_abs={diff}");

    // 2. FlashAttention GQA config (`4` Q / `2` KV heads, `head_dim = 64`) + BF16/Q8_0/W8A8!
    let fcfg = Krea2TurboConfig::tiny_flash_for_test();
    let fw = build_weights(&fcfg);
    let cpu_f = Krea2TurboDitModel::new(fcfg.clone(), fw.clone());
    let img_f = det_vec(4 * 4 * fcfg.patch_channels, 0.51, 0.25);
    let txt_f = det_vec(4 * fcfg.txt_dim, 0.67, 0.2);
    let ref_out = cpu_f.forward_step(&img_f, 4, 4, &txt_f, 4, 0.4).unwrap();

    let gpu_f32 = GpuKrea2TurboDitModel::from_host_weights(
        dev.clone(),
        fcfg.clone(),
        &fw,
        GpuWeightFormat::F32,
    )
    .unwrap();
    let out_f32 = gpu_f32
        .forward_step_gpu(&img_f, 4, 4, &txt_f, 4, 0.4)
        .unwrap();
    let diff_f = max_abs_diff(&ref_out, &out_f32);
    assert!(
        diff_f < 2e-3,
        "Krea-2 Turbo GQA FlashAttention (head_dim=64) F32 max_abs={diff_f}"
    );

    for (fmt, tol) in [
        (GpuWeightFormat::Bf16Packed, 5e-2),
        (GpuWeightFormat::Q8_0SoA, 5e-2),
        (GpuWeightFormat::W8A8Int8, 5e-2),
        (GpuWeightFormat::W8A8Int8ConvRot { group_size: 256 }, 5e-2),
        (GpuWeightFormat::Fp8E4M3Scaled, 8e-2),
    ] {
        let gpu_q =
            GpuKrea2TurboDitModel::from_host_weights(dev.clone(), fcfg.clone(), &fw, fmt).unwrap();
        let out_q = gpu_q
            .forward_step_gpu(&img_f, 4, 4, &txt_f, 4, 0.4)
            .unwrap();
        assert!(out_q.iter().all(|v| v.is_finite()));
        let d_q = max_abs_diff(&ref_out, &out_q);
        assert!(
            d_q < tol,
            "Krea-2 Turbo {fmt:?} quantized parity max_abs={d_q} (tol={tol})"
        );
    }

    // Verify CPU-vs-GPU TeaCache parity + cache-hit speedup on multi-step trajectory.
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
        "Krea-2 Turbo TeaCache CPU-vs-GPU parity max_abs={tc_parity}"
    );
}

#[test]
fn krea2_turbo_safetensors_roundtrip() {
    let cfg = Krea2TurboConfig::tiny_for_test();
    let w = build_weights(&cfg);
    let dir = std::env::temp_dir().join(format!("dubu_krea2_turbo_test_{}", std::process::id()));
    std::fs::create_dir_all(&dir).unwrap();
    let path = dir.join("krea2_tiny.safetensors");

    let mut owned: Vec<(String, Vec<usize>, Vec<f32>)> = Vec::new();
    fn push_lin(owned: &mut Vec<(String, Vec<usize>, Vec<f32>)>, prefix: &str, l: &LinearLayer) {
        owned.push((
            format!("{prefix}.weight"),
            vec![l.out_dim, l.in_dim],
            l.weight.clone(),
        ));
        if let Some(b) = &l.bias {
            owned.push((format!("{prefix}.bias"), vec![l.out_dim], b.clone()));
        }
    }
    push_lin(&mut owned, "first", &w.first);
    push_lin(&mut owned, "tmlp.0", &w.tmlp_0);
    push_lin(&mut owned, "tmlp.2", &w.tmlp_2);
    push_lin(&mut owned, "tproj.1", &w.tproj_1);
    owned.push((
        "txtmlp.0.scale".to_string(),
        vec![cfg.txt_dim],
        w.txtmlp_norm.clone(),
    ));
    push_lin(&mut owned, "txtmlp.1", &w.txtmlp_1);
    push_lin(&mut owned, "txtmlp.3", &w.txtmlp_3);
    owned.push((
        "last.norm.scale".to_string(),
        vec![cfg.hidden_size],
        w.last_norm.clone(),
    ));
    owned.push((
        "last.modulation.lin".to_string(),
        vec![2, cfg.hidden_size],
        w.last_modulation.clone(),
    ));
    push_lin(&mut owned, "last.linear", &w.last_linear);

    for (i, b) in w.txt_refiner_blocks.iter().enumerate() {
        let p = format!("txtfusion.refiner_blocks.{i}");
        owned.push((
            format!("{p}.prenorm.scale"),
            vec![cfg.txt_dim],
            b.prenorm.clone(),
        ));
        owned.push((
            format!("{p}.postnorm.scale"),
            vec![cfg.txt_dim],
            b.postnorm.clone(),
        ));
        owned.push((
            format!("{p}.attn.qknorm.qnorm.scale"),
            vec![cfg.head_dim],
            b.qnorm.clone(),
        ));
        owned.push((
            format!("{p}.attn.qknorm.knorm.scale"),
            vec![cfg.head_dim],
            b.knorm.clone(),
        ));
        push_lin(&mut owned, &format!("{p}.attn.wq"), &b.wq);
        push_lin(&mut owned, &format!("{p}.attn.wk"), &b.wk);
        push_lin(&mut owned, &format!("{p}.attn.wv"), &b.wv);
        push_lin(&mut owned, &format!("{p}.attn.wo"), &b.wo);
        push_lin(&mut owned, &format!("{p}.attn.gate"), &b.attn_gate);
        push_lin(&mut owned, &format!("{p}.mlp.gate"), &b.mlp_gate);
        push_lin(&mut owned, &format!("{p}.mlp.up"), &b.mlp_up);
        push_lin(&mut owned, &format!("{p}.mlp.down"), &b.mlp_down);
    }
    for (i, b) in w.blocks.iter().enumerate() {
        let p = format!("blocks.{i}");
        owned.push((
            format!("{p}.prenorm.scale"),
            vec![cfg.hidden_size],
            b.prenorm.clone(),
        ));
        owned.push((
            format!("{p}.postnorm.scale"),
            vec![cfg.hidden_size],
            b.postnorm.clone(),
        ));
        owned.push((
            format!("{p}.mod.lin"),
            vec![6 * cfg.hidden_size],
            b.mod_lin.clone(),
        ));
        owned.push((
            format!("{p}.attn.qknorm.qnorm.scale"),
            vec![cfg.head_dim],
            b.qnorm.clone(),
        ));
        owned.push((
            format!("{p}.attn.qknorm.knorm.scale"),
            vec![cfg.head_dim],
            b.knorm.clone(),
        ));
        push_lin(&mut owned, &format!("{p}.attn.wq"), &b.wq);
        push_lin(&mut owned, &format!("{p}.attn.wk"), &b.wk);
        push_lin(&mut owned, &format!("{p}.attn.wv"), &b.wv);
        push_lin(&mut owned, &format!("{p}.attn.wo"), &b.wo);
        push_lin(&mut owned, &format!("{p}.attn.gate"), &b.attn_gate);
        push_lin(&mut owned, &format!("{p}.mlp.gate"), &b.mlp_gate);
        push_lin(&mut owned, &format!("{p}.mlp.up"), &b.mlp_up);
        push_lin(&mut owned, &format!("{p}.mlp.down"), &b.mlp_down);
    }

    let refs: Vec<(&str, Vec<usize>, Vec<f32>)> = owned
        .iter()
        .map(|(n, s, d)| (n.as_str(), s.clone(), d.clone()))
        .collect();
    write_test_safetensors(&path, &refs);

    let rep = inspect_krea2_turbo_safetensors(&path).unwrap();
    assert_eq!(rep.dit_blocks, cfg.num_blocks);
    assert_eq!(rep.txt_refiner_blocks, cfg.txt_refiner_blocks);
    assert!(rep.has_first_and_last);
    assert!(rep.has_gated_attention);
    assert!(rep.has_gqa_kv);

    let cpu = Krea2TurboDitModel::new(cfg.clone(), w);
    let img = det_vec(2 * 2 * cfg.patch_channels, 0.37, 0.3);
    let txt = det_vec(3 * cfg.txt_dim, 0.43, 0.25);
    let c_out = cpu.forward_step(&img, 2, 2, &txt, 3, 0.5).unwrap();
    assert_eq!(c_out.len(), 2 * 2 * cfg.patch_channels);
    assert!(c_out.iter().all(|v| v.is_finite()));
    if let Some(dev) = try_test_device() {
        let gpu = GpuKrea2TurboDitModel::from_safetensors(dev, &path, cfg.clone(), None).unwrap();
        let g_out = gpu.forward_step_gpu(&img, 2, 2, &txt, 3, 0.5).unwrap();
        assert!(max_abs_diff(&c_out, &g_out) < 1e-4);
    }

    let _ = std::fs::remove_dir_all(&dir);
}

#[test]
fn krea2_turbo_media_speed_convrot_and_fp8_safetensors_end_to_end() {
    use dubu_core::core::media_quant::{
        MediaQuantConfig, MediaQuantFormat, quantize_media_safetensors,
    };

    let cfg = Krea2TurboConfig::tiny_flash_for_test();
    let w = build_weights(&cfg);
    let dir = std::env::temp_dir().join(format!(
        "dubu_krea2_media_speed_test_{}",
        std::process::id()
    ));
    std::fs::create_dir_all(&dir).unwrap();
    let src_path = dir.join("krea2_flash_f32.safetensors");

    let mut owned: Vec<(String, Vec<usize>, Vec<f32>)> = Vec::new();
    fn push_lin(owned: &mut Vec<(String, Vec<usize>, Vec<f32>)>, prefix: &str, l: &LinearLayer) {
        owned.push((
            format!("{prefix}.weight"),
            vec![l.out_dim, l.in_dim],
            l.weight.clone(),
        ));
        if let Some(b) = &l.bias {
            owned.push((format!("{prefix}.bias"), vec![l.out_dim], b.clone()));
        }
    }
    push_lin(&mut owned, "first", &w.first);
    push_lin(&mut owned, "tmlp.0", &w.tmlp_0);
    push_lin(&mut owned, "tmlp.2", &w.tmlp_2);
    push_lin(&mut owned, "tproj.1", &w.tproj_1);
    owned.push((
        "txtmlp.0.scale".to_string(),
        vec![cfg.txt_dim],
        w.txtmlp_norm.clone(),
    ));
    push_lin(&mut owned, "txtmlp.1", &w.txtmlp_1);
    push_lin(&mut owned, "txtmlp.3", &w.txtmlp_3);
    owned.push((
        "last.norm.scale".to_string(),
        vec![cfg.hidden_size],
        w.last_norm.clone(),
    ));
    owned.push((
        "last.modulation.lin".to_string(),
        vec![2, cfg.hidden_size],
        w.last_modulation.clone(),
    ));
    push_lin(&mut owned, "last.linear", &w.last_linear);
    for (i, b) in w.txt_refiner_blocks.iter().enumerate() {
        let p = format!("txtfusion.refiner_blocks.{i}");
        owned.push((
            format!("{p}.prenorm.scale"),
            vec![cfg.txt_dim],
            b.prenorm.clone(),
        ));
        owned.push((
            format!("{p}.postnorm.scale"),
            vec![cfg.txt_dim],
            b.postnorm.clone(),
        ));
        owned.push((
            format!("{p}.attn.qknorm.qnorm.scale"),
            vec![cfg.head_dim],
            b.qnorm.clone(),
        ));
        owned.push((
            format!("{p}.attn.qknorm.knorm.scale"),
            vec![cfg.head_dim],
            b.knorm.clone(),
        ));
        push_lin(&mut owned, &format!("{p}.attn.wq"), &b.wq);
        push_lin(&mut owned, &format!("{p}.attn.wk"), &b.wk);
        push_lin(&mut owned, &format!("{p}.attn.wv"), &b.wv);
        push_lin(&mut owned, &format!("{p}.attn.wo"), &b.wo);
        push_lin(&mut owned, &format!("{p}.attn.gate"), &b.attn_gate);
        push_lin(&mut owned, &format!("{p}.mlp.gate"), &b.mlp_gate);
        push_lin(&mut owned, &format!("{p}.mlp.up"), &b.mlp_up);
        push_lin(&mut owned, &format!("{p}.mlp.down"), &b.mlp_down);
    }
    for (i, b) in w.blocks.iter().enumerate() {
        let p = format!("blocks.{i}");
        owned.push((
            format!("{p}.prenorm.scale"),
            vec![cfg.hidden_size],
            b.prenorm.clone(),
        ));
        owned.push((
            format!("{p}.postnorm.scale"),
            vec![cfg.hidden_size],
            b.postnorm.clone(),
        ));
        owned.push((
            format!("{p}.mod.lin"),
            vec![6 * cfg.hidden_size],
            b.mod_lin.clone(),
        ));
        owned.push((
            format!("{p}.attn.qknorm.qnorm.scale"),
            vec![cfg.head_dim],
            b.qnorm.clone(),
        ));
        owned.push((
            format!("{p}.attn.qknorm.knorm.scale"),
            vec![cfg.head_dim],
            b.knorm.clone(),
        ));
        push_lin(&mut owned, &format!("{p}.attn.wq"), &b.wq);
        push_lin(&mut owned, &format!("{p}.attn.wk"), &b.wk);
        push_lin(&mut owned, &format!("{p}.attn.wv"), &b.wv);
        push_lin(&mut owned, &format!("{p}.attn.wo"), &b.wo);
        push_lin(&mut owned, &format!("{p}.attn.gate"), &b.attn_gate);
        push_lin(&mut owned, &format!("{p}.mlp.gate"), &b.mlp_gate);
        push_lin(&mut owned, &format!("{p}.mlp.up"), &b.mlp_up);
        push_lin(&mut owned, &format!("{p}.mlp.down"), &b.mlp_down);
    }
    let refs: Vec<(&str, Vec<usize>, Vec<f32>)> = owned
        .iter()
        .map(|(n, s, d)| (n.as_str(), s.clone(), d.clone()))
        .collect();
    write_test_safetensors(&src_path, &refs);

    let convrot_path = dir.join("krea2_int8_convrot.safetensors");
    let fp8_path = dir.join("krea2_fp8_e4m3.safetensors");
    let cr_rep = quantize_media_safetensors(
        &src_path,
        &convrot_path,
        &MediaQuantConfig {
            format: MediaQuantFormat::W8A8Int8ConvRot { group_size: 256 },
            min_elements: 16_384,
            min_dim: 128,
            write_receipt: false,
        },
    )
    .unwrap();
    assert!(cr_rep.quantized_tensors >= 10);

    let fp8_rep = quantize_media_safetensors(
        &src_path,
        &fp8_path,
        &MediaQuantConfig {
            format: MediaQuantFormat::Fp8E4M3Scaled,
            min_elements: 16_384,
            min_dim: 128,
            write_receipt: false,
        },
    )
    .unwrap();
    assert!(fp8_rep.quantized_tensors >= 10);

    if let Some(dev) = try_test_device() {
        let cpu = Krea2TurboDitModel::new(cfg.clone(), w);
        let img = det_vec(4 * 4 * cfg.patch_channels, 0.51, 0.25);
        let txt = det_vec(4 * cfg.txt_dim, 0.67, 0.2);
        let ref_out = cpu.forward_step(&img, 4, 4, &txt, 4, 0.4).unwrap();

        let gpu_bf16 = GpuKrea2TurboDitModel::from_safetensors(
            dev.clone(),
            &src_path,
            cfg.clone(),
            Some(GpuWeightFormat::Bf16Packed),
        )
        .unwrap();
        let gpu_cr =
            GpuKrea2TurboDitModel::from_safetensors(dev.clone(), &convrot_path, cfg.clone(), None)
                .unwrap();
        let gpu_fp8 =
            GpuKrea2TurboDitModel::from_safetensors(dev, &fp8_path, cfg.clone(), None).unwrap();

        assert_eq!(gpu_cr.blocks[0].wq.convrot_group_size, Some(256));
        assert_eq!(gpu_fp8.blocks[0].wq.format, GpuWeightFormat::Fp8E4M3Scaled);
        assert!(gpu_cr.weight_vram_bytes() < gpu_bf16.weight_vram_bytes());
        assert!(gpu_fp8.weight_vram_bytes() < gpu_bf16.weight_vram_bytes());

        let out_cr = gpu_cr.forward_step_gpu(&img, 4, 4, &txt, 4, 0.4).unwrap();
        let out_fp8 = gpu_fp8.forward_step_gpu(&img, 4, 4, &txt, 4, 0.4).unwrap();
        assert!(max_abs_diff(&ref_out, &out_cr) < 5e-2);
        assert!(max_abs_diff(&ref_out, &out_fp8) < 8e-2);
    }

    let _ = std::fs::remove_dir_all(&dir);
}

#[test]
fn krea2_turbo_inspects_real_staged_safetensors() {
    let Ok(root) = std::env::var("DUBU_REAL_MEDIA_ROOT") else {
        return;
    };
    let path = Path::new(&root).join("diffusion_models/krea2_turbo_bf16.safetensors");
    let rep = inspect_krea2_turbo_safetensors(&path).unwrap();
    assert_eq!(rep.total_tensors, 430);
    assert_eq!(rep.dit_blocks, 28);
    assert_eq!(rep.txt_refiner_blocks, 2);
    assert_eq!(rep.txt_layerwise_blocks, 2);
    assert!(rep.has_first_and_last);
    assert!(rep.has_gated_attention);
    assert!(rep.has_gqa_kv);
}
