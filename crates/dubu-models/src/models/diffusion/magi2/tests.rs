use super::cpu::sinkhorn_knopp_into;
use super::gpu_kernels::{
    grid_2d, magi2_attention_with_sinks_kernel, magi2_gate_and_permute_kernel,
    magi2_moe_forward_kernel, magi2_rope_kernel,
};
#[cfg(all(feature = "hip", target_os = "linux"))]
use super::hip_speed::magi2_speed_hip;
use super::*;
use crate::models::diffusion::gpu_ops::try_test_device;

const UPSTREAM_CONFIG_JSON: &str = r#"{
  "num_layers": 40,
  "hidden_size": 6144,
  "head_dim": 128,
  "num_heads_q": 64,
  "num_heads_kv": 8,
  "video_in_channels": 48,
  "audio_in_channels": 64,
  "text_in_channels": 5120,
  "intermediate_size": 16384,
  "mm_layers": [0, 1, 38, 39],
  "use_multimodal_rope": true,
  "mhc_config": { "num_stream": 4 },
  "moe_config": {
    "num_experts": 256,
    "top_k": 8,
    "route_scale": 5.16,
    "num_heads": 16,
    "moe_layers": [2,3,4,5,6,7,8,9,10,11,12,13,14,15,16,17,18,19,20,21,22,23,24,25,26,27,28,29,30,31,32,33,34,35,36,37],
    "expert_intermediate_size": 2048,
    "shared_expert_intermediate_size": 2048,
    "modality_specific_expert_intermediate_size": 2048,
    "split_merge_intermediate_size": 8192
  }
}"#;

#[test]
fn parses_exact_upstream_magi2_config_json() {
    let (cfg, eval) = Magi2Config::from_json_str(UPSTREAM_CONFIG_JSON).unwrap();
    assert_eq!(cfg, Magi2Config::magi2_482b());
    assert_eq!(cfg.num_layers, 40);
    assert_eq!(cfg.hidden_size, 6144);
    assert_eq!(cfg.wide_dim(), 24576);
    assert_eq!(cfg.rope_dim(), 128);
    assert_eq!(cfg.mm_layers, vec![0, 1, 38, 39]);
    assert_eq!(cfg.moe_config.moe_layers.len(), 36);
    assert_eq!(cfg.moe_mid_dim(), 8192);
    assert_eq!(eval.num_inference_steps, 16);
    assert_eq!(eval.shift, 7.0);
    assert_eq!(eval.audio_shift, 3.0);
    assert_eq!(eval.vae_stride, [4, 16, 16]);
}

#[test]
fn dual_shift_schedule_and_latent_lengths_match_upstream() {
    let sched = Magi2Schedule::default();
    let vt = sched.video_sigmas();
    let at = sched.audio_sigmas();
    assert_eq!(vt.len(), 17);
    assert_eq!(at.len(), 17);
    assert!((vt[0] - 1.0).abs() < 1e-6 && vt[16] == 0.0);
    assert!((at[0] - 1.0).abs() < 1e-6 && at[16] == 0.0);
    // Higher shift keeps video closer to noise at mid-schedule than audio.
    assert!(vt[8] > at[8]);
    assert!((vt[8] - (7.0 * 0.5 / (1.0 + 6.0 * 0.5))).abs() < 1e-6);
    assert!((at[8] - (3.0 * 0.5 / (1.0 + 2.0 * 0.5))).abs() < 1e-6);

    let (v25, a25) = Magi2Schedule::latent_lengths(10.0, 25.0, 4).unwrap();
    assert_eq!(v25, 63);
    assert_eq!(a25, 431);
    let (v12, _) = Magi2Schedule::latent_lengths(10.0, 12.5, 4).unwrap();
    assert_eq!(v12, 32);

    let mut x = vec![1.0f32, -2.0f32];
    Magi2Schedule::euler_step(&mut x, &[0.5, -1.0], 0.8, 0.6).unwrap();
    assert!((x[0] - 0.9).abs() < 1e-6);
    assert!((x[1] - (-1.8)).abs() < 1e-6);
}

#[test]
fn radial_video_schedule_matches_magi2_video_token_math() {
    let cfg = Magi2Config::magi2_482b();
    let eval = Magi2EvalConfig::default();
    let mut densities = Vec::new();
    for frames in [4usize, 16, 64] {
        let schedule = cfg
            .plan_radial_block_schedule_for_latent_video(frames, 16, 16, 64)
            .unwrap();
        assert_eq!(schedule.num_frames, frames);
        assert_eq!(schedule.frame_tokens, 16 * 16);
        assert_eq!(schedule.total_tokens, frames * 16 * 16);
        assert_eq!(schedule.num_blocks, schedule.total_tokens.div_ceil(64));
        assert_eq!(schedule.total_blocks, schedule.num_blocks.pow(2));
        let summed: usize = schedule
            .query_active_ranges
            .iter()
            .map(|spans| spans.iter().map(|s| s.end - s.start).sum::<usize>())
            .sum();
        assert_eq!(summed, schedule.active_blocks);
        assert!((schedule.theoretical_speedup - 1.0 / schedule.density).abs() < 1e-9);
        densities.push(schedule.density);

        let pixel_config = eval
            .radial_attn_config_for_video(frames, 16 * 16, 16 * 16, 64)
            .unwrap();
        assert_eq!(pixel_config.frame_tokens, 16 * 16);
        assert_eq!(pixel_config.num_frames, (frames - 1) / 4 + 1);
        let pixel_schedule = eval
            .plan_radial_block_schedule_for_video(frames, 16 * 16, 16 * 16, 64)
            .unwrap();
        assert_eq!(pixel_schedule.num_frames, pixel_config.num_frames);
        assert_eq!(pixel_schedule.frame_tokens, pixel_config.frame_tokens);
    }
    assert!(
        densities[2] < densities[0],
        "density must drop from 4 to 64 frames: {densities:?}"
    );
}

#[test]
fn sinkhorn_knopp_is_doubly_stochastic() {
    let m = sinkhorn_knopp_cpu(
        &[
            1.2, -0.3, 0.5, 0.1, -0.4, 2.0, 0.2, -0.8, 0.3, 0.1, -0.9, 1.4, -0.5, 0.6, 0.7, 0.2,
        ],
        4,
        SINKHORN_ITERS,
    );
    for i in 0..4 {
        let rs: f32 = (0..4).map(|j| m[i * 4 + j]).sum();
        let cs: f32 = (0..4).map(|j| m[j * 4 + i]).sum();
        assert!((rs - 1.0).abs() < 1e-4, "row {i} sum={rs}");
        assert!((cs - 1.0).abs() < 1e-4, "col {i} sum={cs}");
    }
}

#[test]
fn swiglu7_clamps_correctly() {
    let y = swiglu7_pair(100.0, 100.0);
    let expected = 7.0 * sigmoid(1.702 * 7.0) * 8.0;
    assert!((y - expected).abs() < 1e-4);
    let y_neg = swiglu7_pair(2.0, -50.0);
    let exp_neg = 2.0 * sigmoid(1.702 * 2.0) * (-6.0);
    assert!((y_neg - exp_neg).abs() < 1e-4);
}

#[test]
fn wave1c_validation_guards_reject_bad_shapes() {
    let mut cfg = Magi2Config::tiny_for_test();
    cfg.head_dim = 136;
    assert!(cfg.validate().is_err());

    assert!(Magi2Schedule::latent_lengths(f32::MAX, f32::MAX, 4).is_err());
    assert_eq!(
        Magi2Schedule {
            steps: 0,
            video_shift: 7.0,
            audio_shift: 3.0,
        }
        .video_sigmas(),
        vec![0.0]
    );

    assert!(compute_fourier_rope(&[], usize::MAX, 16, false).is_err());

    let mut out = vec![0.0f32; 4];
    assert!(sinkhorn_knopp_into(&[1.0, 2.0], &mut out, 2, 1).is_err());

    let gl = GroupedLinear {
        in_features: 2,
        out_features: 2,
        num_modality: NUM_MODALITIES,
        weight: vec![0.0f32; NUM_MODALITIES * 4],
    };
    assert!(gl.forward(&[0.0f32; 4], 2, &[2, 1, 0]).is_err());

    assert!(attention_with_sinks_cpu(&[], &[], &[], &[], 2, 3, 2, 1, 8).is_err());
}

#[test]
fn magi2_weight_store_tier_planning_and_schema_detection() {
    let tmp = tempfile::tempdir().unwrap();
    let idx = serde_json::json!({
        "weight_map": {
            "block.layers.0.attention.linear_qkv.weight": "model-00001.safetensors",
            "block.layers.2.mlp.moe_mlp.W_gate_up": "model-00002.safetensors",
            "block.layers.3.mlp.moe_mlp.W_gate_up": "model-00003.safetensors",
            "block.layers.4.mlp.moe_mlp.W_gate_up": "model-00004.safetensors"
        }
    });
    std::fs::write(
        tmp.path().join("model.safetensors.index.json"),
        serde_json::to_vec(&idx).unwrap(),
    )
    .unwrap();
    let store = Magi2WeightStore::open_dir(tmp.path()).unwrap();
    assert_eq!(store.schema, Magi2CheckpointSchema::Release);
    assert_eq!(store.moe_layers, vec![2, 3, 4]);
    let plans = store.plan_expert_tiers(100, 100, 100);
    assert_eq!(plans[0].tier, Magi2ExpertTier::UmaResident);
    assert_eq!(plans[1].tier, Magi2ExpertTier::HostPaged);
    assert_eq!(plans[2].tier, Magi2ExpertTier::SsdStreamed);
}

#[test]
fn magi2_synthetic_cpu_vs_gpu_parity() {
    let cfg = Magi2Config::tiny_for_test();
    let model = Magi2Model::synthetic_for_test(cfg.clone(), 0x1234_5678).unwrap();

    let modality = vec![
        MODALITY_TEXT,
        MODALITY_VIDEO,
        MODALITY_VIDEO,
        MODALITY_AUDIO,
        MODALITY_VIDEO,
    ];
    let valid = 4usize; // last row is padding
    let seq_len = modality.len();
    let out_c = cfg.out_channels();
    let latents: Vec<f32> = (0..seq_len * out_c)
        .map(|i| ((i as f32) * 0.13).sin() * 0.5)
        .collect();
    let text_rows = modality.iter().filter(|&&m| m == MODALITY_TEXT).count();
    let text: Vec<f32> = (0..text_rows * cfg.text_in_channels)
        .map(|i| ((i as f32) * 0.27).cos() * 0.4)
        .collect();
    let coords: Vec<f32> = vec![
        0.0, 0.0, 0.0, 0.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, // text
        0.0, 0.0, 0.0, 0.0, 1.0, 2.0, 2.0, 1.0, 2.0, 2.0, // video 0
        0.0, 0.0, 0.0, 1.0, 1.0, 2.0, 2.0, 1.0, 2.0, 2.0, // video 1
        0.0, 0.0, 0.0, 0.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, // audio 0
        0.0, 0.0, 1.0, 0.0, 1.0, 2.0, 2.0, 1.0, 2.0, 2.0, // padding
    ];
    let t_dim = 8usize;
    let t_feats: Vec<f32> = (0..seq_len * t_dim)
        .map(|i| ((i as f32) * 0.19).sin() * 0.2)
        .collect();

    let cpu_out = model
        .forward(&latents, &text, &coords, &modality, &t_feats, t_dim, valid)
        .unwrap();
    assert_eq!(cpu_out.len(), seq_len * out_c);
    assert!(cpu_out.iter().all(|v| v.is_finite()));
    // Text row outputs must be exactly zero
    assert!(cpu_out[0..out_c].iter().all(|&v| v == 0.0));
    // Non-zero outputs on active video and audio rows
    assert!(cpu_out[out_c..2 * out_c].iter().any(|&v| v.abs() > 1e-4));
    assert!(
        cpu_out[3 * out_c..4 * out_c]
            .iter()
            .any(|&v| v.abs() > 1e-4)
    );

    let Some(dev) = try_test_device() else {
        return;
    };
    let gpu_model = GpuMagi2Model::from_host(dev.clone(), &model, GpuWeightFormat::F32).unwrap();

    // Kernel-level parity probes to isolate any divergence precisely.
    let ctx = ForwardContext::new(&modality, valid).unwrap();
    let w = cfg.wide_dim();
    let c = cfg.hidden_size;
    let n = cfg.mhc_config.num_stream;
    let h_dim = 2 * n + n * n;
    let test_streams: Vec<f32> = (0..seq_len * w)
        .map(|i| ((i as f32) * 0.11).sin() * 0.3)
        .collect();
    let row_mod_host: Vec<u32> = ctx.perm.iter().map(|&op| modality[op]).collect();
    let row_mod_buf = dev.create_u32(&row_mod_host);
    let streams_buf = dev.create_f32(&test_streams);
    let h_norm = dev.empty_f32(seq_len * w);
    let h_raw = dev.empty_f32(seq_len * h_dim);
    let h_post = dev.empty_f32(seq_len * n);
    let h_res = dev.empty_f32(seq_len * n * n);
    let mixed = dev.empty_f32(seq_len * c);
    let scratch = GpuGemmScratch::new(&dev, seq_len, w.max(64), w.max(128));
    let cpu_norm =
        magi2_rms_norm_cpu(&test_streams, seq_len, w, None, &ctx.sizes, MAGI2_NORM_EPS).unwrap();
    gpu_model.launch_rms_norm(&streams_buf, None, &row_mod_buf, &h_norm, seq_len, w, false);
    let gpu_norm = dev.read_f32(&h_norm).unwrap();
    let norm_d = cpu_norm
        .iter()
        .zip(&gpu_norm)
        .map(|(a, b)| (a - b).abs())
        .fold(0.0f32, f32::max);
    assert!(norm_d < 1e-4, "rms_norm max_diff={norm_d}");

    let (cpu_hp, cpu_hr, cpu_mix) = model.weights.layers[0]
        .mhc_attn
        .pre(&test_streams, seq_len, c, &ctx.sizes)
        .unwrap();
    gpu_model.launch_mhc_pre(
        &gpu_model.layers[0].mhc_attn,
        &streams_buf,
        &row_mod_buf,
        &h_norm,
        &h_raw,
        &h_post,
        &h_res,
        &mixed,
        &scratch,
        seq_len,
        &ctx.sizes,
    );
    let gpu_hp = dev.read_f32(&h_post).unwrap();
    let gpu_hr = dev.read_f32(&h_res).unwrap();
    let gpu_mix = dev.read_f32(&mixed).unwrap();
    let hp_d = cpu_hp
        .iter()
        .zip(&gpu_hp)
        .map(|(a, b)| (a - b).abs())
        .fold(0.0f32, f32::max);
    let hr_d = cpu_hr
        .iter()
        .zip(&gpu_hr)
        .map(|(a, b)| (a - b).abs())
        .fold(0.0f32, f32::max);
    let mx_d = cpu_mix
        .iter()
        .zip(&gpu_mix)
        .map(|(a, b)| (a - b).abs())
        .fold(0.0f32, f32::max);
    assert!(
        hp_d < 1e-4 && hr_d < 1e-4 && mx_d < 1e-4,
        "mhc_pre diffs: h_post={hp_d} h_res={hr_d} mixed={mx_d}"
    );

    let moe_cpu = match &model.weights.layers[1].mlp {
        Magi2MlpWeights::Moe(m) => m,
        _ => unreachable!(),
    };
    let moe_gpu = match &gpu_model.layers[1].mlp {
        GpuMagi2Mlp::Moe(m) => m,
        _ => unreachable!(),
    };
    let mid = cfg.moe_mid_dim();
    let moe_in: Vec<f32> = (0..seq_len * mid)
        .map(|i| ((i as f32) * 0.23).cos() * 0.4)
        .collect();
    let cpu_moe_out = magi2_moe_cpu(&moe_in, seq_len, &cfg, moe_cpu).unwrap();
    let moe_in_buf = dev.create_f32(&moe_in);
    let moe_out_buf = dev.empty_f32(seq_len * mid);
    let mc = &cfg.moe_config;
    let moe_dim = dev
        .profile
        .plane_dim
        .min(32)
        .min(dev.max_units_per_cube)
        .max(1);
    unsafe {
        magi2_moe_forward_kernel::launch_unchecked(
            &dev.client,
            CubeCount::Static(seq_len as u32, mc.num_heads as u32, 1),
            CubeDim::new_1d(moe_dim),
            moe_in_buf.as_arg(),
            moe_gpu.router_weight.as_arg(),
            moe_gpu.expert_bias.as_arg(),
            moe_gpu.w_gate_up.as_arg(),
            moe_gpu.w_down.as_arg(),
            moe_out_buf.as_arg(),
            seq_len as u32,
            mc.num_heads as u32,
            mc.num_experts as u32,
            mc.top_k as u32,
            (mid / mc.num_heads) as u32,
            mc.expert_intermediate_size as u32,
            mc.route_scale,
        );
    }
    dev.record_launch();
    let gpu_moe_out = dev.read_f32(&moe_out_buf).unwrap();
    let moe_d = cpu_moe_out
        .iter()
        .zip(&gpu_moe_out)
        .map(|(a, b)| (a - b).abs())
        .fold(0.0f32, f32::max);
    assert!(moe_d < 1e-3, "moe max_diff={moe_d}");

    // Trace remaining kernels individually: rope, attention_with_sinks, gate_and_permute,
    // mhc_post, swiglu7, linear_g (batch=3/1).
    let rope_host =
        compute_fourier_rope(&coords, seq_len, cfg.head_dim, cfg.use_multimodal_rope).unwrap();
    let rope_dim = cfg.rope_dim();
    let nh_q = cfg.num_heads_q;
    let nh_kv = cfg.num_heads_kv;
    let hd = cfg.head_dim;
    let mut cpu_q: Vec<f32> = (0..seq_len * nh_q * hd)
        .map(|i| ((i as f32) * 0.07).sin())
        .collect();
    let mut cpu_k: Vec<f32> = (0..seq_len * nh_kv * hd)
        .map(|i| ((i as f32) * 0.09).cos())
        .collect();
    let cpu_v: Vec<f32> = (0..seq_len * nh_kv * hd)
        .map(|i| ((i as f32) * 0.05).sin())
        .collect();
    let q_buf = dev.create_f32(&cpu_q);
    let k_buf = dev.create_f32(&cpu_k);
    let v_buf = dev.create_f32(&cpu_v);
    let rope_buf = dev.create_f32(&rope_host);
    apply_magi2_rope_cpu(&mut cpu_q, &rope_host, seq_len, nh_q, hd, rope_dim).unwrap();
    apply_magi2_rope_cpu(&mut cpu_k, &rope_host, seq_len, nh_kv, hd, rope_dim).unwrap();
    let wg = dev.cube_dim_1d(256);
    let half_rope = rope_dim / 2;
    let (rqx, rqy) = grid_2d(seq_len * half_rope, wg);
    unsafe {
        magi2_rope_kernel::launch_unchecked(
            &dev.client,
            CubeCount::Static(rqx, rqy, 1),
            CubeDim::new_1d(wg),
            q_buf.as_arg(),
            rope_buf.as_arg(),
            (seq_len * half_rope) as u32,
            nh_q as u32,
            hd as u32,
            rope_dim as u32,
        );
    }
    let (rkx, rky) = grid_2d(seq_len * half_rope, wg);
    unsafe {
        magi2_rope_kernel::launch_unchecked(
            &dev.client,
            CubeCount::Static(rkx, rky, 1),
            CubeDim::new_1d(wg),
            k_buf.as_arg(),
            rope_buf.as_arg(),
            (seq_len * half_rope) as u32,
            nh_kv as u32,
            hd as u32,
            rope_dim as u32,
        );
    }
    dev.record_launch();
    let gpu_q = dev.read_f32(&q_buf).unwrap();
    let gpu_k = dev.read_f32(&k_buf).unwrap();
    let rope_qd = cpu_q
        .iter()
        .zip(&gpu_q)
        .map(|(a, b)| (a - b).abs())
        .fold(0.0f32, f32::max);
    let rope_kd = cpu_k
        .iter()
        .zip(&gpu_k)
        .map(|(a, b)| (a - b).abs())
        .fold(0.0f32, f32::max);
    assert!(
        rope_qd < 1e-5 && rope_kd < 1e-5,
        "rope q={rope_qd} k={rope_kd}"
    );

    let sinks_cpu = &model.weights.layers[0].attention.sinks;
    let cpu_attn = attention_with_sinks_cpu(
        &cpu_q, &cpu_k, &cpu_v, sinks_cpu, seq_len, valid, nh_q, nh_kv, hd,
    )
    .unwrap();
    let attn_buf = dev.empty_f32(seq_len * nh_q * hd);
    let adim = (hd as u32)
        .max(dev.profile.plane_dim.min(32))
        .min(dev.max_units_per_cube);
    unsafe {
        magi2_attention_with_sinks_kernel::launch_unchecked(
            &dev.client,
            CubeCount::Static(seq_len as u32, nh_q as u32, 1),
            CubeDim::new_1d(adim),
            q_buf.as_arg(),
            k_buf.as_arg(),
            v_buf.as_arg(),
            gpu_model.layers[0].attention.sinks.as_arg(),
            attn_buf.as_arg(),
            seq_len as u32,
            valid as u32,
            nh_q as u32,
            nh_kv as u32,
            hd as u32,
            1.0 / (hd as f32).sqrt(),
        );
    }
    dev.record_launch();
    let gpu_attn = dev.read_f32(&attn_buf).unwrap();
    let (attn_idx, attn_d) = cpu_attn
        .iter()
        .zip(&gpu_attn)
        .enumerate()
        .map(|(i, (a, b))| (i, (a - b).abs()))
        .fold((0usize, 0.0f32), |acc, x| if x.1 > acc.1 { x } else { acc });
    assert!(
        attn_d < 1e-4,
        "attention_with_sinks max_diff={attn_d} at {attn_idx}: cpu={} gpu={} (cpu0..4={:?} gpu0..4={:?})",
        cpu_attn[attn_idx],
        gpu_attn[attn_idx],
        &cpu_attn[..4],
        &gpu_attn[..4]
    );

    let gpu_out_post =
        Magi2MhcWeights::post(&test_streams, &cpu_mix, &cpu_hp, &cpu_hr, seq_len, n, c);
    let next_s_buf = dev.empty_f32(seq_len * w);
    let bo_buf = dev.create_f32(&cpu_mix);
    gpu_model.launch_mhc_post(
        &streams_buf,
        &bo_buf,
        &h_post,
        &h_res,
        &next_s_buf,
        seq_len,
        n,
        c,
    );
    let g_post_v = dev.read_f32(&next_s_buf).unwrap();
    let mp_d = gpu_out_post
        .iter()
        .zip(&g_post_v)
        .map(|(a, b)| (a - b).abs())
        .fold(0.0f32, f32::max);
    assert!(mp_d < 1e-4, "mhc_post max_diff={mp_d}");

    let cpu_gu: Vec<f32> = (0..seq_len * 2 * 16)
        .map(|i| ((i as f32) * 0.31).sin() * 9.0)
        .collect();
    let cpu_sw = swiglu7_cpu(&cpu_gu, seq_len, 16).unwrap();
    let gu_buf = dev.create_f32(&cpu_gu);
    let sw_buf = dev.empty_f32(seq_len * 16);
    magi2_swiglu7_gpu(&dev, &gu_buf, &sw_buf, seq_len, 16);
    let g_sw = dev.read_f32(&sw_buf).unwrap();
    let sw_d = cpu_sw
        .iter()
        .zip(&g_sw)
        .map(|(a, b)| (a - b).abs())
        .fold(0.0f32, f32::max);
    assert!(sw_d < 1e-4, "swiglu7 max_diff={sw_d}");

    // Compare linear_g, linear_qkv, split_qkv, q_norm, permute, gate_and_permute, linear_proj
    let l0_cpu = &model.weights.layers[0];
    let l0_gpu = &gpu_model.layers[0];
    let cpu_xn0 = magi2_rms_norm_cpu(
        &cpu_mix,
        seq_len,
        c,
        Some(&l0_cpu.attention.pre_norm),
        &ctx.sizes,
        MAGI2_NORM_EPS,
    )
    .unwrap();
    let xn0_buf = dev.empty_f32(seq_len * c);
    gpu_model.launch_rms_norm(
        &mixed,
        Some(&l0_gpu.attention.pre_norm),
        &row_mod_buf,
        &xn0_buf,
        seq_len,
        c,
        true,
    );
    let g_xn0 = dev.read_f32(&xn0_buf).unwrap();
    let xn0_d = cpu_xn0
        .iter()
        .zip(&g_xn0)
        .map(|(a, b)| (a - b).abs())
        .fold(0.0f32, f32::max);
    assert!(xn0_d < 1e-4, "l0 pre_norm max_diff={xn0_d}");

    let cpu_g0 = l0_cpu
        .attention
        .linear_g
        .forward(&cpu_xn0, seq_len, &ctx.sizes)
        .unwrap();
    let g0_buf = dev.empty_f32(seq_len * nh_q);
    l0_gpu
        .attention
        .linear_g
        .forward(&dev, &xn0_buf, &g0_buf, &scratch, seq_len, &ctx.sizes);
    let g_g0 = dev.read_f32(&g0_buf).unwrap();
    let g0_d = cpu_g0
        .iter()
        .zip(&g_g0)
        .map(|(a, b)| (a - b).abs())
        .fold(0.0f32, f32::max);
    assert!(g0_d < 1e-4, "l0 linear_g max_diff={g0_d}");

    let q_sz = nh_q * hd;
    let kv_sz = nh_kv * hd;
    let cpu_qkv0 = l0_cpu
        .attention
        .linear_qkv
        .forward(&cpu_xn0, seq_len, &ctx.sizes)
        .unwrap();
    let qkv0_buf = dev.empty_f32(seq_len * (q_sz + 2 * kv_sz));
    l0_gpu
        .attention
        .linear_qkv
        .forward(&dev, &xn0_buf, &qkv0_buf, &scratch, seq_len, &ctx.sizes);
    let g_qkv0 = dev.read_f32(&qkv0_buf).unwrap();
    let qkv0_d = cpu_qkv0
        .iter()
        .zip(&g_qkv0)
        .map(|(a, b)| (a - b).abs())
        .fold(0.0f32, f32::max);
    assert!(qkv0_d < 1e-4, "l0 linear_qkv max_diff={qkv0_d}");

    let perm_buf = dev.create_u32(&ctx.perm.iter().map(|&i| i as u32).collect::<Vec<_>>());
    let inv_perm_buf = dev.create_u32(&ctx.inv_perm.iter().map(|&i| i as u32).collect::<Vec<_>>());
    let mut cpu_gated = vec![0.0f32; seq_len * q_sz];
    for (sorted, &orig) in ctx.perm.iter().enumerate() {
        for h in 0..nh_q {
            let gate = sigmoid(cpu_g0[sorted * nh_q + h]);
            for d in 0..hd {
                cpu_gated[(sorted * nh_q + h) * hd + d] =
                    cpu_attn[(orig * nh_q + h) * hd + d] * gate;
            }
        }
    }
    let gated_buf = dev.empty_f32(seq_len * q_sz);
    let (gx, gy) = grid_2d(seq_len * q_sz, wg);
    unsafe {
        magi2_gate_and_permute_kernel::launch_unchecked(
            &dev.client,
            CubeCount::Static(gx, gy, 1),
            CubeDim::new_1d(wg),
            attn_buf.as_arg(),
            g0_buf.as_arg(),
            perm_buf.as_arg(),
            gated_buf.as_arg(),
            (seq_len * q_sz) as u32,
            nh_q as u32,
            hd as u32,
        );
    }
    dev.record_launch();
    let g_gated = dev.read_f32(&gated_buf).unwrap();
    let gated_d = cpu_gated
        .iter()
        .zip(&g_gated)
        .map(|(a, b)| (a - b).abs())
        .fold(0.0f32, f32::max);
    assert!(gated_d < 1e-4, "gate_and_permute max_diff={gated_d}");

    let mut cpu_unp = vec![0.0f32; seq_len * q_sz];
    for (orig, &sorted) in ctx.inv_perm.iter().enumerate() {
        cpu_unp[orig * q_sz..(orig + 1) * q_sz]
            .copy_from_slice(&cpu_gated[sorted * q_sz..(sorted + 1) * q_sz]);
    }
    let unp_buf = dev.empty_f32(seq_len * q_sz);
    gpu_model.launch_permute_rows(&gated_buf, &inv_perm_buf, &unp_buf, seq_len, q_sz);
    let g_unp = dev.read_f32(&unp_buf).unwrap();
    let unp_d = cpu_unp
        .iter()
        .zip(&g_unp)
        .map(|(a, b)| (a - b).abs())
        .fold(0.0f32, f32::max);
    assert!(unp_d < 1e-5, "permute_rows max_diff={unp_d}");

    // Compare full forward outputs
    let gpu_out = gpu_model
        .forward(&latents, &text, &coords, &modality, &t_feats, t_dim, valid)
        .unwrap();
    assert_eq!(gpu_out.len(), cpu_out.len());
    let mut max_diff = 0.0f32;
    for (i, (&c_v, &g_v)) in cpu_out.iter().zip(gpu_out.iter()).enumerate() {
        let d = (c_v - g_v).abs();
        max_diff = max_diff.max(d);
        assert!(
            d < 2e-3,
            "MAGI-2 CPU-vs-GPU mismatch at {i}: cpu={c_v} gpu={g_v} diff={d}"
        );
    }
    eprintln!("MAGI-2 synthetic CPU-vs-GPU max_diff={max_diff:.3e}");
}

#[test]
fn magi2_dit_synthetic_profile_when_enabled() {
    if std::env::var_os("DUBU_MAGI2_PROFILE").is_none() {
        return;
    }
    let Some(dev) = try_test_device() else {
        return;
    };
    let cfg = Magi2Config::tiny_for_test();
    let model = Magi2Model::synthetic_for_test(cfg.clone(), 0xFEED_1234).unwrap();
    let gpu_model = GpuMagi2Model::from_host(dev.clone(), &model, GpuWeightFormat::F32).unwrap();
    let (rows, nh, ne, tk, dh, de) = (256usize, 16usize, 64usize, 8usize, 64usize, 32usize);
    let x_moe = dev.create_f32(
        &(0..rows * nh * dh)
            .map(|i| ((i as f32) * 0.013).sin() * 0.2)
            .collect::<Vec<_>>(),
    );
    let r_w = dev.create_f32(
        &(0..nh * ne * dh)
            .map(|i| ((i as f32) * 0.017).cos() * 0.1)
            .collect::<Vec<_>>(),
    );
    let e_b = dev.create_f32(&vec![0.0f32; nh * ne]);
    let w_gu = dev.create_f32(
        &(0..nh * ne * 2 * de * dh)
            .map(|i| ((i as f32) * 0.007).sin() * 0.05)
            .collect::<Vec<_>>(),
    );
    let w_dn = dev.create_f32(
        &(0..nh * ne * dh * de)
            .map(|i| ((i as f32) * 0.011).cos() * 0.05)
            .collect::<Vec<_>>(),
    );
    let out_moe = dev.empty_f32(rows * nh * dh);
    let moe_dim = dev
        .profile
        .plane_dim
        .min(32)
        .min(dev.max_units_per_cube)
        .max(1);
    let run_moe = |dim: u32| {
        unsafe {
            magi2_moe_forward_kernel::launch_unchecked(
                &dev.client,
                CubeCount::Static(rows as u32, nh as u32, 1),
                CubeDim::new_1d(dim),
                x_moe.as_arg(),
                r_w.as_arg(),
                e_b.as_arg(),
                w_gu.as_arg(),
                w_dn.as_arg(),
                out_moe.as_arg(),
                rows as u32,
                nh as u32,
                ne as u32,
                tk as u32,
                dh as u32,
                de as u32,
                5.16f32,
            );
        }
        dev.record_launch();
        let _ = cubecl::future::block_on(dev.client.sync());
    };
    // Warmup + measure Wave32 vs serial 1-thread baseline
    run_moe(moe_dim);
    let mut t_w32 = Vec::new();
    for _ in 0..3 {
        let t0 = std::time::Instant::now();
        run_moe(moe_dim);
        t_w32.push(t0.elapsed().as_secs_f64() * 1e3);
    }
    t_w32.sort_by(f64::total_cmp);
    let t_s0 = std::time::Instant::now();
    run_moe(1);
    let s1_ms = t_s0.elapsed().as_secs_f64() * 1e3;
    eprintln!(
        "MAGI-2 MoE [rows={rows}, h={nh}, E={ne}, topk={tk}, dh={dh}, de={de}]: serial_1t={s1_ms:.2}ms wave{moe_dim}_med={:.2}ms speedup={:.2}x",
        t_w32[1],
        s1_ms / t_w32[1].max(1e-6)
    );

    // Compare F32 vs FP8 E4M3 (sc*256 bit-exact) vs W8A8 INT8 MoE experts
    #[cfg(all(feature = "hip", target_os = "linux"))]
    {
        run_moe(moe_dim);
        let moe_ref = dev.read_f32(&out_moe).unwrap();
        let moe_ref_norm = moe_ref
            .iter()
            .map(|v| (*v as f64) * (*v as f64))
            .sum::<f64>()
            .sqrt()
            .max(1e-12);
        let w_gu_h: Vec<f32> = (0..nh * ne * 2 * de * dh)
            .map(|i| ((i as f32) * 0.007).sin() * 0.05)
            .collect();
        let w_dn_h: Vec<f32> = (0..nh * ne * dh * de)
            .map(|i| ((i as f32) * 0.011).cos() * 0.05)
            .collect();
        let f32_mb = (w_gu_h.len() + w_dn_h.len()) as f64 * 4.0 / (1024.0 * 1024.0);

        let (gu_fp8, sgu_fp8) = encode_fp8_e4m3_rows(&w_gu_h, nh * ne * 2 * de, dh).unwrap();
        let (dn_fp8, sdn_fp8) = encode_fp8_e4m3_rows(&w_dn_h, nh * ne * dh, de).unwrap();
        let gu_fp8_d = dev.create_u32(&gu_fp8);
        let sgu_fp8_d = dev.create_f32(&sgu_fp8);
        let dn_fp8_d = dev.create_u32(&dn_fp8);
        let sdn_fp8_d = dev.create_f32(&sdn_fp8);
        let out_fp8_d = dev.empty_f32(rows * nh * dh);
        let ran_fp8 = magi2_speed_hip::try_moe_fp8(
            &dev, &x_moe, &r_w, &e_b, &gu_fp8_d, &sgu_fp8_d, &dn_fp8_d, &sdn_fp8_d, &out_fp8_d,
            rows, nh, ne, tk, dh, de, 5.16,
        )
        .unwrap();
        let _ = cubecl::future::block_on(dev.client.sync());
        if ran_fp8 {
            let mut t8 = Vec::new();
            for _ in 0..3 {
                let t0 = std::time::Instant::now();
                let _ = magi2_speed_hip::try_moe_fp8(
                    &dev, &x_moe, &r_w, &e_b, &gu_fp8_d, &sgu_fp8_d, &dn_fp8_d, &sdn_fp8_d,
                    &out_fp8_d, rows, nh, ne, tk, dh, de, 5.16,
                )
                .unwrap();
                let _ = cubecl::future::block_on(dev.client.sync());
                t8.push(t0.elapsed().as_secs_f64() * 1e3);
            }
            t8.sort_by(f64::total_cmp);
            let out8 = dev.read_f32(&out_fp8_d).unwrap();
            let rel8 = moe_ref
                .iter()
                .zip(&out8)
                .map(|(a, b)| ((*a - *b) as f64).powi(2))
                .sum::<f64>()
                .sqrt()
                / moe_ref_norm;
            let fp8_mb = (gu_fp8.len() + dn_fp8.len() + sgu_fp8.len() + sdn_fp8.len()) as f64 * 4.0
                / (1024.0 * 1024.0);
            assert!(
                out8.iter().all(|v| v.is_finite()) && rel8 < 0.08,
                "MoE FP8 rel_l2={rel8}"
            );
            eprintln!(
                "MAGI-2 MoE FP8 E4M3 (sc*256): {:.2}ms ({fp8_mb:.2} MB vs F32 {f32_mb:.2} MB, {:.1}% smaller, {:.2}x vs F32-wave{moe_dim}, rel_l2={rel8:.4})",
                t8[1],
                (1.0 - fp8_mb / f32_mb) * 100.0,
                t_w32[1] / t8[1].max(1e-6)
            );
        }

        let (gu_i8, sgu_i8) = encode_w8_int8_rows(&w_gu_h, nh * ne * 2 * de, dh).unwrap();
        let (dn_i8, sdn_i8) = encode_w8_int8_rows(&w_dn_h, nh * ne * dh, de).unwrap();
        let gu_i8_d = dev.create_u32(&gu_i8);
        let sgu_i8_d = dev.create_f32(&sgu_i8);
        let dn_i8_d = dev.create_u32(&dn_i8);
        let sdn_i8_d = dev.create_f32(&sdn_i8);
        let out_i8_d = dev.empty_f32(rows * nh * dh);
        let ran_i8 = magi2_speed_hip::try_moe_w8(
            &dev, &x_moe, &r_w, &e_b, &gu_i8_d, &sgu_i8_d, &dn_i8_d, &sdn_i8_d, &out_i8_d, rows,
            nh, ne, tk, dh, de, 5.16,
        )
        .unwrap();
        let _ = cubecl::future::block_on(dev.client.sync());
        if ran_i8 {
            let mut ti = Vec::new();
            for _ in 0..3 {
                let t0 = std::time::Instant::now();
                let _ = magi2_speed_hip::try_moe_w8(
                    &dev, &x_moe, &r_w, &e_b, &gu_i8_d, &sgu_i8_d, &dn_i8_d, &sdn_i8_d, &out_i8_d,
                    rows, nh, ne, tk, dh, de, 5.16,
                )
                .unwrap();
                let _ = cubecl::future::block_on(dev.client.sync());
                ti.push(t0.elapsed().as_secs_f64() * 1e3);
            }
            ti.sort_by(f64::total_cmp);
            let outi = dev.read_f32(&out_i8_d).unwrap();
            let reli = moe_ref
                .iter()
                .zip(&outi)
                .map(|(a, b)| ((*a - *b) as f64).powi(2))
                .sum::<f64>()
                .sqrt()
                / moe_ref_norm;
            let i8_mb = (gu_i8.len() + dn_i8.len() + sgu_i8.len() + sdn_i8.len()) as f64 * 4.0
                / (1024.0 * 1024.0);
            assert!(
                outi.iter().all(|v| v.is_finite()) && reli < 0.08,
                "MoE W8A8 rel_l2={reli}"
            );
            eprintln!(
                "MAGI-2 MoE W8A8 INT8 (i32 acc): {:.2}ms ({i8_mb:.2} MB vs F32 {f32_mb:.2} MB, {:.1}% smaller, {:.2}x vs F32-wave{moe_dim}, rel_l2={reli:.4})",
                ti[1],
                (1.0 - i8_mb / f32_mb) * 100.0,
                t_w32[1] / ti[1].max(1e-6)
            );
        }
    }

    // Profile mhc_pre (4-stream Sinkhorn-Knopp) on synthetic model shape
    let seq = 256usize;
    let n_st = cfg.mhc_config.num_stream;
    let c = cfg.hidden_size;
    let w = cfg.wide_dim();
    let streams = dev.create_f32(&vec![0.1f32; seq * w]);
    let row_mod = dev.create_u32(&vec![0u32; seq]);
    let h_norm = dev.empty_f32(seq * w);
    let h_raw = dev.empty_f32(seq * (n_st * n_st + 2 * n_st));
    let h_post = dev.empty_f32(seq * n_st);
    let h_res = dev.empty_f32(seq * n_st * n_st);
    let mixed = dev.empty_f32(seq * c);
    let scratch = GpuGemmScratch::new(&dev, seq, w.max(64), w.max(128));
    let sizes = [seq, 0, 0];
    let run_mhc = || {
        gpu_model.launch_mhc_pre(
            &gpu_model.layers[0].mhc_attn,
            &streams,
            &row_mod,
            &h_norm,
            &h_raw,
            &h_post,
            &h_res,
            &mixed,
            &scratch,
            seq,
            &sizes,
        );
        let _ = cubecl::future::block_on(dev.client.sync());
    };
    run_mhc();
    let mut t_mhc = Vec::new();
    for _ in 0..3 {
        let t0 = std::time::Instant::now();
        run_mhc();
        t_mhc.push(t0.elapsed().as_secs_f64() * 1e3);
    }
    t_mhc.sort_by(f64::total_cmp);
    eprintln!(
        "MAGI-2 mHC_pre [seq={seq}, n={n_st}, C={c}]: warm_med={:.2}ms",
        t_mhc[1]
    );

    // Attention with sinks [seq=256, q=64, kv=8, hd=128]
    let (a_seq, nh_q, nh_kv, hd) = (256usize, 64usize, 8usize, 128usize);
    let qa = dev.create_f32(&vec![0.05f32; a_seq * nh_q * hd]);
    let ka = dev.create_f32(&vec![0.05f32; a_seq * nh_kv * hd]);
    let va = dev.create_f32(&vec![0.05f32; a_seq * nh_kv * hd]);
    let sinks = dev.create_f32(&vec![0.0f32; nh_q]);
    let oa = dev.empty_f32(a_seq * nh_q * hd);
    let adim = (hd as u32)
        .max(dev.profile.plane_dim.min(32))
        .min(dev.max_units_per_cube);
    let run_attn = || {
        unsafe {
            magi2_attention_with_sinks_kernel::launch_unchecked(
                &dev.client,
                CubeCount::Static(a_seq as u32, nh_q as u32, 1),
                CubeDim::new_1d(adim),
                qa.as_arg(),
                ka.as_arg(),
                va.as_arg(),
                sinks.as_arg(),
                oa.as_arg(),
                a_seq as u32,
                a_seq as u32,
                nh_q as u32,
                nh_kv as u32,
                hd as u32,
                1.0f32 / (hd as f32).sqrt(),
            );
        }
        dev.record_launch();
        let _ = cubecl::future::block_on(dev.client.sync());
    };
    run_attn();
    let mut t_at = Vec::new();
    for _ in 0..3 {
        let t0 = std::time::Instant::now();
        run_attn();
        t_at.push(t0.elapsed().as_secs_f64() * 1e3);
    }
    t_at.sort_by(f64::total_cmp);
    eprintln!(
        "MAGI-2 Attn+Sinks [seq={a_seq}, Q={nh_q}, KV={nh_kv}, hd={hd}]: warm_med={:.2}ms",
        t_at[1]
    );

    // Hoisted RoPE & SwiGLU7 micro-benchmarks
    let rope_dim = 96usize;
    let rope_tab = dev.create_f32(&vec![0.5f32; a_seq * rope_dim]);
    let half_r = rope_dim / 2;
    let wg = dev.cube_dim_1d(256);
    let (rx, ry) = grid_2d(a_seq * half_r, wg);
    let run_rope = || {
        unsafe {
            magi2_rope_kernel::launch_unchecked(
                &dev.client,
                CubeCount::Static(rx, ry, 1),
                CubeDim::new_1d(wg),
                qa.as_arg(),
                rope_tab.as_arg(),
                (a_seq * half_r) as u32,
                nh_q as u32,
                hd as u32,
                rope_dim as u32,
            );
        }
        dev.record_launch();
        let _ = cubecl::future::block_on(dev.client.sync());
    };
    run_rope();
    let t_r0 = std::time::Instant::now();
    for _ in 0..5 {
        run_rope();
    }
    eprintln!(
        "MAGI-2 RoPE hoisted [seq={a_seq}, Q={nh_q}, hd={hd}]: avg={:.3}ms",
        t_r0.elapsed().as_secs_f64() * 1e3 / 5.0
    );

    let (sw_rows, sw_d) = (256usize, 16384usize);
    let sw_in = dev.create_f32(&vec![0.3f32; sw_rows * 2 * sw_d]);
    let sw_out = dev.empty_f32(sw_rows * sw_d);
    magi2_swiglu7_gpu(&dev, &sw_in, &sw_out, sw_rows, sw_d);
    let _ = cubecl::future::block_on(dev.client.sync());
    let t_sw = std::time::Instant::now();
    for _ in 0..5 {
        magi2_swiglu7_gpu(&dev, &sw_in, &sw_out, sw_rows, sw_d);
        let _ = cubecl::future::block_on(dev.client.sync());
    }
    eprintln!(
        "MAGI-2 SwiGLU7 [rows={sw_rows}, d={sw_d}]: avg={:.3}ms",
        t_sw.elapsed().as_secs_f64() * 1e3 / 5.0
    );

    // Production-scale F32 vs FP8 E4M3FN (sc*256 bit-exact) vs W8A8 INT8 linear benchmark
    #[cfg(all(feature = "hip", target_os = "linux"))]
    for (m, n, k) in [(512usize, 6144usize, 6144usize), (512, 16384, 6144)] {
        let x_h: Vec<f32> = (0..m * k)
            .map(|i| ((i as f32) * 0.0017).sin() * 0.25)
            .collect();
        let w_h: Vec<f32> = (0..n * k)
            .map(|i| ((i as f32) * 0.0013).cos() * 0.08)
            .collect();
        let x_d = dev.create_f32(&x_h);
        let w_f32_d = dev.create_f32(&w_h);
        let y_f32_d = dev.empty_f32(m * n);
        let gflops = 2.0 * (m as f64) * (n as f64) * (k as f64) / 1e9;

        // F32 reference
        dubu_kernels::kernels::gemm::gemm_f32(&dev, &w_f32_d, &x_d, &y_f32_d, m, n, k);
        let _ = cubecl::future::block_on(dev.client.sync());
        let mut tf = Vec::new();
        for _ in 0..3 {
            let t0 = std::time::Instant::now();
            dubu_kernels::kernels::gemm::gemm_f32(&dev, &w_f32_d, &x_d, &y_f32_d, m, n, k);
            let _ = cubecl::future::block_on(dev.client.sync());
            tf.push(t0.elapsed().as_secs_f64() * 1e3);
        }
        tf.sort_by(f64::total_cmp);
        let y_ref = dev.read_f32(&y_f32_d).unwrap();
        let ref_norm = y_ref
            .iter()
            .map(|v| (*v as f64) * (*v as f64))
            .sum::<f64>()
            .sqrt();

        // FP8 E4M3FN (sc*256 bit-exact)
        let (fp8_p, fp8_s) = encode_fp8_e4m3_rows(&w_h, n, k).unwrap();
        let w_fp8_d = dev.create_u32(&fp8_p);
        let s_fp8_d = dev.create_f32(&fp8_s);
        let y_fp8_d = dev.empty_f32(m * n);
        let ran_fp8 =
            magi2_speed_hip::try_fp8_gemm(&dev, &x_d, &w_fp8_d, &s_fp8_d, &y_fp8_d, m, n, k)
                .unwrap();
        let _ = cubecl::future::block_on(dev.client.sync());
        if ran_fp8 {
            let mut t8 = Vec::new();
            for _ in 0..3 {
                let t0 = std::time::Instant::now();
                let _ = magi2_speed_hip::try_fp8_gemm(
                    &dev, &x_d, &w_fp8_d, &s_fp8_d, &y_fp8_d, m, n, k,
                )
                .unwrap();
                let _ = cubecl::future::block_on(dev.client.sync());
                t8.push(t0.elapsed().as_secs_f64() * 1e3);
            }
            t8.sort_by(f64::total_cmp);
            let y8 = dev.read_f32(&y_fp8_d).unwrap();
            let rel8 = y_ref
                .iter()
                .zip(&y8)
                .map(|(a, b)| ((*a - *b) as f64).powi(2))
                .sum::<f64>()
                .sqrt()
                / ref_norm.max(1e-12);
            assert!(
                y8.iter().all(|v| v.is_finite()) && rel8 < 0.08,
                "FP8 rel_l2={rel8}"
            );
            eprintln!(
                "MAGI-2 Linear [{m}x{n}x{k}] FP8 E4M3 (sc*256): {:.2}ms ({:.2} TFLOPS, {:.1} MB, rel_l2={rel8:.4}) vs F32 {:.2}ms ({:.2} TFLOPS, {:.1} MB, {:.2}x speedup)",
                t8[1],
                gflops / t8[1],
                (fp8_p.len() * 4 + fp8_s.len() * 4) as f64 / (1024.0 * 1024.0),
                tf[1],
                gflops / tf[1],
                (w_h.len() * 4) as f64 / (1024.0 * 1024.0),
                tf[1] / t8[1]
            );
        }

        // W8A8 INT8
        let (i8_p, i8_s) = encode_w8_int8_rows(&w_h, n, k).unwrap();
        let w_i8_d = dev.create_u32(&i8_p);
        let s_i8_d = dev.create_f32(&i8_s);
        let y_i8_d = dev.empty_f32(m * n);
        let ran_i8 =
            magi2_speed_hip::try_w8a8_gemm(&dev, &x_d, &w_i8_d, &s_i8_d, &y_i8_d, m, n, k).unwrap();
        let _ = cubecl::future::block_on(dev.client.sync());
        if ran_i8 {
            let mut ti = Vec::new();
            for _ in 0..3 {
                let t0 = std::time::Instant::now();
                let _ =
                    magi2_speed_hip::try_w8a8_gemm(&dev, &x_d, &w_i8_d, &s_i8_d, &y_i8_d, m, n, k)
                        .unwrap();
                let _ = cubecl::future::block_on(dev.client.sync());
                ti.push(t0.elapsed().as_secs_f64() * 1e3);
            }
            ti.sort_by(f64::total_cmp);
            let yi = dev.read_f32(&y_i8_d).unwrap();
            let reli = y_ref
                .iter()
                .zip(&yi)
                .map(|(a, b)| ((*a - *b) as f64).powi(2))
                .sum::<f64>()
                .sqrt()
                / ref_norm.max(1e-12);
            assert!(
                yi.iter().all(|v| v.is_finite()) && reli < 0.05,
                "W8A8 rel_l2={reli}"
            );
            eprintln!(
                "MAGI-2 Linear [{m}x{n}x{k}] W8A8 INT8: {:.2}ms ({:.2} TFLOPS, {:.1} MB, rel_l2={reli:.4}) vs F32 {:.2}ms ({:.2}x speedup)",
                ti[1],
                gflops / ti[1],
                (i8_p.len() * 4 + i8_s.len() * 4) as f64 / (1024.0 * 1024.0),
                tf[1],
                tf[1] / ti[1]
            );
        }
    }
}

#[test]
fn fp8_e4m3_x256_decode_is_bit_exact_across_all_254_finite_bytes() {
    for b in 0u8..=255u8 {
        if (b & 0x7F) == 0x7F {
            assert_eq!(decode_fp8_e4m3_byte(b), 0.0);
            assert_eq!(fp8_e4m3_to_f16_x256_bits(b), 0);
            continue;
        }
        let ref_v = decode_fp8_e4m3_byte(b);
        let h_bits = fp8_e4m3_to_f16_x256_bits(b);
        let f16_v = half::f16::from_bits(h_bits).to_f32();
        assert_eq!(
            f16_v * 256.0,
            ref_v,
            "E4M3FN byte 0x{b:02x} mismatch: got {} vs {ref_v}",
            f16_v * 256.0
        );
    }
}

#[test]
fn teacache_step_reuse_respects_threshold_and_max_skips() {
    use crate::models::diffusion::teacache::{TeaCacheConfig, TeaCacheHostState};
    let cfg = Magi2Config::tiny_for_test();
    let model = Magi2Model::synthetic_for_test(cfg.clone(), 0xCA0E).unwrap();
    let Some(dev) = try_test_device() else {
        return;
    };
    let gpu = GpuMagi2Model::from_host(dev, &model, GpuWeightFormat::F32).unwrap();
    let modality = vec![MODALITY_VIDEO, MODALITY_AUDIO, MODALITY_TEXT];
    let valid = 3usize;
    let out_c = cfg.out_channels();
    let lat: Vec<f32> = (0..3 * out_c).map(|i| (i as f32) * 0.05).collect();
    let text: Vec<f32> = (0..cfg.text_in_channels)
        .map(|i| (i as f32) * 0.02)
        .collect();
    let coords = vec![0.0f32; 3 * 10];
    let t_dim = cfg.head_dim;
    let tf0 = vec![1.0f32; 3 * t_dim];
    let tf1: Vec<f32> = tf0.iter().map(|v| v + 0.01).collect(); // small rel L1 -> hit
    let tf2: Vec<f32> = tf0.iter().map(|v| v + 0.02).collect(); // hits max_consecutive_skips=1 -> miss
    let tf3 = vec![1.0f32; 3 * t_dim]; // last step unconditional -> miss

    let mut cache = TeaCacheHostState::new(TeaCacheConfig::balanced());
    let (o0, r0) = gpu
        .forward_with_teacache(
            &lat, &text, &coords, &modality, &tf0, t_dim, valid, 0, 4, &mut cache,
        )
        .unwrap();
    let (o1, r1) = gpu
        .forward_with_teacache(
            &lat, &text, &coords, &modality, &tf1, t_dim, valid, 1, 4, &mut cache,
        )
        .unwrap();
    let (_o2, r2) = gpu
        .forward_with_teacache(
            &lat, &text, &coords, &modality, &tf2, t_dim, valid, 2, 4, &mut cache,
        )
        .unwrap();
    let (_o3, r3) = gpu
        .forward_with_teacache(
            &lat, &text, &coords, &modality, &tf3, t_dim, valid, 3, 4, &mut cache,
        )
        .unwrap();

    assert!(!r0, "step 0 must compute");
    assert!(r1, "step 1 small delta must hit TeaCache");
    let tc_diff = o0
        .iter()
        .zip(&o1)
        .map(|(a, b)| (a - b).abs())
        .fold(0.0f32, f32::max);
    assert!(
        tc_diff < 1e-6,
        "reused step with identical latents must match step 0 (diff={tc_diff})"
    );
    assert!(!r2, "step 2 exceeds max_consecutive_skips=1");
    assert!(!r3, "final step must compute unconditionally");
    assert_eq!(cache.stats().cache_hits, 1);
    assert_eq!(cache.stats().cache_misses, 3);
}
