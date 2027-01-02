mod roofline;
mod w25_bench;

use super::*;
use crate::models::diffusion::gpu_ops::try_test_device;
use crate::models::diffusion::minimax_h3::MiniMaxH3Variant;
use crate::models::diffusion::minimax_h3_ops::{LinearLayer, MiniMaxH3DitModel};
use crate::models::diffusion::minimax_h3_vae::MiniMaxH3ImageVae;

fn det_vec(len: usize, seed: f32, scale: f32) -> Vec<f32> {
    (0..len)
        .map(|i| (((i as f32) * seed + 0.13).sin()) * scale)
        .collect()
}

fn det_linear(out_dim: usize, in_dim: usize, seed: f32, scale: f32) -> LinearLayer {
    LinearLayer::new(
        out_dim,
        in_dim,
        det_vec(out_dim * in_dim, seed, scale),
        Some(det_vec(out_dim, seed + 0.37, scale * 0.25)),
    )
    .unwrap()
}

fn build_dit_weights(cfg: &MiniMaxH3DitConfig) -> MiniMaxH3DitWeights {
    let d = cfg.hidden_size;
    let attn = cfg.num_heads * cfg.head_dim;
    let mlp = cfg.mlp_hidden;
    let make_block = |s: f32, with_adaln: bool| MiniMaxH3BlockWeights {
        norm1: vec![1.0; d],
        norm2: vec![1.0; d],
        q_norm: vec![1.0; cfg.head_dim],
        k_norm: vec![1.0; cfg.head_dim],
        qkv_proj: det_linear(3 * attn, d, s + 0.1, 0.04),
        out_proj: det_linear(d, attn, s + 0.2, 0.04),
        mlp_fc1: det_linear(2 * mlp, d, s + 0.3, 0.04),
        mlp_fc2: det_linear(d, mlp, s + 0.4, 0.04),
        adaln_proj: if with_adaln {
            Some(det_linear(6 * d, cfg.adaln_embed_dim, s + 0.5, 0.05))
        } else {
            None
        },
    };
    MiniMaxH3DitWeights {
        adaln_t_table: det_vec(cfg.adaln_table_size * cfg.adaln_embed_dim, 0.17, 0.2),
        condition_proj: det_linear(d, cfg.condition_dim, 0.23, 0.05),
        video_patch_proj: det_linear(d, cfg.patch_in_dim, 0.29, 0.05),
        rope_inv_freq: (0..16)
            .map(|i| 1.0 / (10000.0f32.powf((i as f32) / 16.0)))
            .collect(),
        token_refiner_blocks: (0..cfg.token_refiner_layers)
            .map(|i| make_block(1.0 + i as f32, false))
            .collect(),
        token_refiner_final_norm: vec![1.0; d],
        blocks: (0..cfg.num_layers)
            .map(|i| make_block(3.0 + i as f32, true))
            .collect(),
        final_norm: vec![1.0; d],
        final_adaln_proj: det_linear(2 * d, cfg.adaln_embed_dim, 9.1, 0.05),
        final_video_out: det_linear(cfg.video_out_dim, d, 9.7, 0.05),
    }
}

fn build_vae_weights(cfg: &MiniMaxH3VaeConfig) -> MiniMaxH3ImageVaeWeights {
    let lc = cfg.latent_channels;
    let d = cfg.hidden_size;
    let m = cfg.mlp_hidden;
    let out_dim = 3 * cfg.spatial_downsample * cfg.spatial_downsample;
    let blocks = (0..cfg.num_layers)
        .map(|i| {
            let s = 1.0 + i as f32;
            MiniMaxH3VaeBlockWeights {
                norm1: vec![1.0; d],
                to_qkv: det_linear(3 * d, d, s + 0.1, 0.04),
                to_out: det_linear(d, d, s + 0.2, 0.04),
                scale1: vec![0.25; d],
                norm2: vec![1.0; d],
                ff_w1: det_linear(2 * m, d, s + 0.3, 0.04),
                ff_w2: det_linear(d, m, s + 0.4, 0.04),
                scale2: vec![0.25; d],
            }
        })
        .collect();
    MiniMaxH3ImageVaeWeights {
        post_quant_conv: det_linear(lc, lc, 0.11, 0.08),
        x_embedder: det_linear(d, lc, 0.19, 0.06),
        register_tokens: det_vec(cfg.num_register_tokens * d, 0.27, 0.1),
        blocks,
        norm_out: vec![1.0; d],
        proj_out: det_linear(out_dim, d, 0.31, 0.05),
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
fn minimax_h3_dit_cpu_vs_gpu_strict_parity_tiny_and_flash() {
    let Some(dev) = try_test_device() else {
        return;
    };

    // 1. Tiny config (`head_dim = 8`, exercises general GPU SDPA + 3D RoPE + AdaLN).
    let cfg = MiniMaxH3DitConfig::tiny_for_test();
    let weights = build_dit_weights(&cfg);
    let cpu = MiniMaxH3DitModel::new(cfg.clone(), weights.clone());
    let gpu = GpuMiniMaxH3DitModel::from_host_weights(
        dev.clone(),
        cfg.clone(),
        &weights,
        GpuWeightFormat::F32,
    )
    .unwrap();

    let shape = LatentShape {
        batch: 1,
        channels: cfg.latent_channels,
        frames: 1,
        height: 4,
        width: 4,
    };
    let plan = MiniMaxH3ConditioningPlan::build(&cfg, 3, &[], 16, 16, 1).unwrap();
    let latent = det_vec(shape.element_count().unwrap(), 0.71, 0.35);
    let text_cond = det_vec(plan.text_token_count * cfg.condition_dim, 0.43, 0.25);

    let cpu_vel = cpu
        .forward_step(&latent, shape, 0.65, &text_cond, &plan)
        .unwrap();
    let gpu_vel = gpu
        .forward_step_gpu(&latent, shape, 0.65, &text_cond, &plan)
        .unwrap();
    let diff = max_abs_diff(&cpu_vel, &gpu_vel);
    assert!(
        diff < 1e-4,
        "MiniMax H3 DiT tiny F32 CPU-vs-GPU max_abs={diff}"
    );

    // Full multi-step PDD Euler denoise parity.
    let cpu_den = cpu.denoise(&latent, shape, &text_cond, &plan).unwrap();
    let gpu_den = gpu.denoise_gpu(&latent, shape, &text_cond, &plan).unwrap();
    let den_diff = max_abs_diff(&cpu_den, &gpu_den);
    assert!(
        den_diff < 1e-4,
        "MiniMax H3 DiT denoise F32 CPU-vs-GPU max_abs={den_diff}"
    );

    // 2. FlashAttention config (`head_dim = 64`, `hidden = 128`, `mlp = 256`) + W8A8/Q8_0/BF16!
    let mut flash_cfg = MiniMaxH3DitConfig::tiny_for_test();
    flash_cfg.variant = MiniMaxH3Variant::Image33B;
    flash_cfg.hidden_size = 128;
    flash_cfg.num_heads = 2;
    flash_cfg.head_dim = 64;
    flash_cfg.mlp_hidden = 256;
    flash_cfg.condition_dim = 64;
    flash_cfg.num_layers = 2;
    flash_cfg.token_refiner_layers = 1;
    let flash_w = build_dit_weights(&flash_cfg);
    let cpu_f = MiniMaxH3DitModel::new(flash_cfg.clone(), flash_w.clone());
    let shape_f = LatentShape {
        batch: 1,
        channels: flash_cfg.latent_channels,
        frames: 1,
        height: 8,
        width: 8,
    };
    let plan_f = MiniMaxH3ConditioningPlan::build(&flash_cfg, 4, &[], 32, 32, 1).unwrap();
    let latent_f = det_vec(shape_f.element_count().unwrap(), 0.59, 0.3);
    let text_f = det_vec(plan_f.text_token_count * flash_cfg.condition_dim, 0.41, 0.2);

    let cpu_out = cpu_f
        .forward_step(&latent_f, shape_f, 0.5, &text_f, &plan_f)
        .unwrap();

    let gpu_f32 = GpuMiniMaxH3DitModel::from_host_weights(
        dev.clone(),
        flash_cfg.clone(),
        &flash_w,
        GpuWeightFormat::F32,
    )
    .unwrap();
    let out_f32 = gpu_f32
        .forward_step_gpu(&latent_f, shape_f, 0.5, &text_f, &plan_f)
        .unwrap();
    let diff_f32 = max_abs_diff(&cpu_out, &out_f32);
    assert!(
        diff_f32 < 2e-3,
        "MiniMax H3 DiT FlashAttention (head_dim=64) F32 max_abs={diff_f32}"
    );

    for (fmt, tol) in [
        (GpuWeightFormat::Bf16Packed, 5e-2),
        (GpuWeightFormat::Q8_0SoA, 5e-2),
        (GpuWeightFormat::W8A8Int8, 5e-2),
        (GpuWeightFormat::W8A8Int8ConvRot { group_size: 64 }, 5e-2),
        (GpuWeightFormat::Fp8E4M3Scaled, 8e-2),
    ] {
        let gpu_q =
            GpuMiniMaxH3DitModel::from_host_weights(dev.clone(), flash_cfg.clone(), &flash_w, fmt)
                .unwrap();
        let out_q = gpu_q
            .forward_step_gpu(&latent_f, shape_f, 0.5, &text_f, &plan_f)
            .unwrap();
        assert!(out_q.iter().all(|v| v.is_finite()));
        let d_q = max_abs_diff(&cpu_out, &out_q);
        assert!(
            d_q < tol,
            "MiniMax H3 DiT {fmt:?} quantized parity max_abs={d_q} (tol={tol})"
        );
    }

    // Verify TeaCache disabled is bit-exact and enabled skips intermediate steps cleanly.
    let mut tc_cfg = flash_cfg.clone();
    tc_cfg.default_steps = 6;
    tc_cfg.pdd_sigmas = Some(vec![1.0, 0.85, 0.70, 0.55, 0.35, 0.15, 0.0]);
    let gpu_tc = GpuMiniMaxH3DitModel::from_host_weights(
        dev.clone(),
        tc_cfg,
        &flash_w,
        GpuWeightFormat::F32,
    )
    .unwrap();
    let (uncached, _) = gpu_tc
        .denoise_gpu_with_teacache(
            &latent_f,
            shape_f,
            &text_f,
            &plan_f,
            TeaCacheConfig::disabled(),
        )
        .unwrap();
    let (cached, stats) = gpu_tc
        .denoise_gpu_with_teacache(
            &latent_f,
            shape_f,
            &text_f,
            &plan_f,
            TeaCacheConfig::aggressive(),
        )
        .unwrap();
    assert_eq!(stats.total_steps, 6);
    assert!(
        stats.cache_hits >= 1,
        "expected MiniMax H3 TeaCache hits >= 1, got {stats:?}"
    );
    assert!(cached.iter().all(|v| v.is_finite()));
    let tc_diff = max_abs_diff(&uncached, &cached);
    assert!(
        tc_diff < 0.25,
        "MiniMax H3 TeaCache drift too large: {tc_diff}"
    );

    // TaylorSeer over the same non-uniform PDD sigma schedule stays finite and engaged.
    let (taylor_out, _, taylor_stats) = gpu_tc
        .denoise_gpu_with_taylorseer(
            &latent_f,
            shape_f,
            &text_f,
            &plan_f,
            crate::models::diffusion::teacache::TaylorSeerConfig {
                order: 2,
                warmup_steps: 0,
                forecast_interval: 1,
                total_steps: 6,
                min_steps_to_enable: 5,
            },
        )
        .unwrap();
    assert!(taylor_out.iter().all(|v| v.is_finite()));
    assert!(taylor_stats.enabled);
    assert!(!taylor_stats.auto_disabled);
    assert_eq!(taylor_stats.total_steps, 6);
    assert!(taylor_stats.forecast_checks >= 1);
    let taylor_diff = max_abs_diff(&uncached, &taylor_out);
    assert!(
        taylor_diff < 0.5,
        "MiniMax H3 TaylorSeer drift too large: {taylor_diff}"
    );

    // 4-step distilled schedule auto-disables TaylorSeer cleanly.
    let mut distilled = flash_cfg.clone();
    distilled.default_steps = 4;
    distilled.pdd_sigmas = Some(vec![1.0, 0.75, 0.4, 0.15, 0.0]);
    let gpu_distilled = GpuMiniMaxH3DitModel::from_host_weights(
        dev.clone(),
        distilled,
        &flash_w,
        GpuWeightFormat::F32,
    )
    .unwrap();
    let (_, _, distilled_stats) = gpu_distilled
        .denoise_gpu_with_taylorseer(
            &latent_f,
            shape_f,
            &text_f,
            &plan_f,
            crate::models::diffusion::teacache::TaylorSeerConfig::new(2, 15),
        )
        .unwrap();
    assert!(!distilled_stats.enabled);
    assert!(distilled_stats.auto_disabled);
    assert_eq!(distilled_stats.total_steps, 4);
    assert_eq!(distilled_stats.forecast_checks, 0);
}

#[test]
fn minimax_h3_vae_cpu_vs_gpu_strict_parity() {
    let Some(dev) = try_test_device() else {
        return;
    };

    // Tiny config (`head_dim = 4`)
    let cfg = MiniMaxH3VaeConfig::tiny_for_test();
    let weights = build_vae_weights(&cfg);
    let cpu = MiniMaxH3ImageVae::new(cfg.clone(), weights.clone());
    let gpu = GpuMiniMaxH3ImageVae::from_host_weights(
        dev.clone(),
        cfg.clone(),
        &weights,
        GpuWeightFormat::F32,
    )
    .unwrap();
    let latent = det_vec(cfg.latent_channels * 2 * 2, 0.37, 0.5);
    let cpu_rgb = cpu.decode(&latent, 2, 2).unwrap();
    let gpu_rgb = gpu.decode_gpu(&latent, 2, 2).unwrap();
    let diff = max_abs_diff(&cpu_rgb, &gpu_rgb);
    assert!(diff < 1e-4, "MiniMax H3 VAE tiny F32 max_abs={diff}");

    // Production FlashAttention head_dim=64 config (`hidden=128, heads=2, head_dim=64`)
    let flash_cfg = MiniMaxH3VaeConfig {
        latent_channels: 8,
        hidden_size: 128,
        num_layers: 2,
        num_heads: 2,
        head_dim: 64,
        mlp_hidden: 256,
        num_register_tokens: 4,
        spatial_downsample: 4,
    };
    let flash_w = build_vae_weights(&flash_cfg);
    let cpu_f = MiniMaxH3ImageVae::new(flash_cfg.clone(), flash_w.clone());
    let gpu_f = GpuMiniMaxH3ImageVae::from_host_weights(
        dev,
        flash_cfg.clone(),
        &flash_w,
        GpuWeightFormat::F32,
    )
    .unwrap();
    let lat_f = det_vec(flash_cfg.latent_channels * 4 * 4, 0.49, 0.4);
    let cpu_rgb_f = cpu_f.decode(&lat_f, 4, 4).unwrap();
    let gpu_rgb_f = gpu_f.decode_gpu(&lat_f, 4, 4).unwrap();
    let diff_f = max_abs_diff(&cpu_rgb_f, &gpu_rgb_f);
    assert!(
        diff_f < 2e-3,
        "MiniMax H3 VAE FlashAttention (head_dim=64) F32 max_abs={diff_f}"
    );
}
