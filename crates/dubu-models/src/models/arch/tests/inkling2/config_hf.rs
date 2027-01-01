use super::*;

#[test]
pub(in super::super) fn inkling_packed_router_and_experts_match_cpu() {
    use dubu_core::core::DType;
    let (h, width, experts) = (256, 96, 4);
    let mut rng = Rng::new(1212);
    let mut w = GgufBuilder::new();
    w.add_str("general.architecture", "inkling2_loop");
    w.add_u32("inkling2_loop.block_count", 2);
    w.add_u32("inkling2_loop.embedding_length", h as u32);
    w.add_u32("inkling2_loop.attention.head_count", 4);
    w.add_u32("inkling2_loop.expert_feed_forward_length", width as u32);
    w.add_u32("inkling2_loop.expert_count", experts as u32);
    w.add_u32("inkling2_loop.expert_used_count", 2);
    w.add_f32("inkling2_loop.expert_weights_scale", 8.);
    w.add_mat("token_embd.weight", h, 32, &mut rng, 0.1);
    for (l, dt) in [DType::Q5_1, DType::Q8_0].into_iter().enumerate() {
        w.add_mat(
            &format!("blk.{l}.ffn_gate_inp.weight"),
            h,
            experts,
            &mut rng,
            0.25,
        );
        w.add_vec(
            &format!("blk.{l}.exp_probs_b.bias"),
            &[0.2, -0.1, 0.1, 0.05],
        );
        make_raw_3d(
            DType::Q5_K,
            experts,
            &format!("blk.{l}.ffn_gate_up_exps.weight"),
            2 * width,
            h,
            11,
            &mut w,
        );
        make_raw_3d(
            dt,
            experts,
            &format!("blk.{l}.ffn_down_exps.weight"),
            h,
            width,
            37,
            &mut w,
        );
    }
    let (_guard, gguf) = w.open("inkling_packed");
    let cfg = ModelConfig::from_gguf(&gguf).unwrap();
    let dev = gpu_device();
    let mut scratch = ExecutionScratch::new(&dev, &cfg, 3);
    for l in 0..2 {
        let gpu = crate::models::arch::load_frontier_ffn_weights(
            &dev,
            &gguf,
            l,
            &cfg,
            &LoadOptions::default(),
            &mut 0,
        )
        .unwrap();
        assert!(matches!(
            gpu,
            crate::models::arch::FrontierFfnWeights::InklingPacked { .. }
        ));
        let cpu = crate::models::arch::cpu_load_frontier_ffn(&gguf, l, &cfg).unwrap();
        for batch in [1, 3] {
            let input = rng.vec(batch * h, 0.125);
            let expected = crate::models::arch::cpu_forward_ffn(&cfg, &cpu, &input, None, batch);
            let x = dev.create_f32(&input);
            let out = dev.empty_f32(batch * h);
            crate::models::arch::gpu_forward_ffn(
                &dev,
                &cfg,
                &gpu,
                &x,
                None,
                &out,
                batch,
                &mut scratch,
            )
            .unwrap();
            let got = dev.read_f32(&out).unwrap();
            for (a, b) in got.iter().zip(&expected) {
                assert!(
                    (a - b).abs() < 0.002 + 0.001 * b.abs(),
                    "layer {l} batch {batch} got {a} expected {b}"
                );
            }
        }
    }
}

#[test]
pub(in super::super) fn inkling2_flat_config_gguf_and_hf_and_q4h_reject() {
    let mut rng = Rng::new(4101);
    let h = 32usize;
    let emb_rows = 32usize;
    let vocab_unpadded = 22usize;
    let n_layers = 2usize;
    let nh = 4usize;
    let nkv = 2usize;
    let hd = 32usize;
    let n_rel = 4usize;
    let rel_extent = 5usize;
    let k_conv = 4usize;
    let n_experts = 4usize;
    let e_inter = 16usize;

    let mut w = GgufBuilder::new();
    w.add_str("general.architecture", "inkling2");
    w.add_u32("inkling2.block_count", n_layers as u32);
    w.add_u32("inkling2.embedding_length", h as u32);
    w.add_u32("inkling2.feed_forward_length", e_inter as u32);
    w.add_u32("inkling2.expert_feed_forward_length", e_inter as u32);
    w.add_u32("inkling2.expert_count", n_experts as u32);
    w.add_u32("inkling2.expert_used_count", 2);
    w.add_u32("inkling2.attention.head_count", nh as u32);
    w.add_u32("inkling2.attention.head_count_kv", nkv as u32);
    w.add_u32("inkling2.attention.key_length", hd as u32);
    w.add_f32("inkling2.attention.layer_norm_rms_epsilon", 1e-6);
    w.add_bool_array("inkling2.sliding_window_pattern", &[true, false]);
    w.add_u32("inkling2.attention.sliding_window", 4);
    w.add_u32("inkling2.attention.relative_length", n_rel as u32);
    w.add_u32("inkling2.attention.relative_extent", rel_extent as u32);
    w.add_u32("inkling2.attn_res.block_size", 2);
    w.add_u32("inkling2.shortconv.l_cache", k_conv as u32);
    w.add_f32("inkling2.activation.situ_beta", 4.0);
    w.add_f32("inkling2.activation.situ_linear_beta", 25.0);
    w.add_f32("inkling2.expert_gating_scale", 8.0);
    w.add_u32("inkling2.vocab_size", emb_rows as u32);
    w.add_u32("inkling2.vocab_size_unpadded", vocab_unpadded as u32);
    w.add_f32("inkling2.final_logit_softcapping", 30.0);

    w.add_mat("token_embd.weight", h, emb_rows, &mut rng, 0.2);
    w.add_mat("output.weight", h, emb_rows, &mut rng, 0.2);
    w.add_vec("token_embd_norm.weight", &rng.norm_vec(h));
    w.add_vec("output_norm.weight", &rng.norm_vec(h));
    w.add_vec("output_res_query.weight", &rng.vec(h, 0.2));

    for l in 0..n_layers {
        let is_swa = l == 0;
        w.add_mat(
            &format!("blk.{l}.attn_q.weight"),
            h,
            nh * hd,
            &mut rng,
            0.15,
        );
        w.add_mat(
            &format!("blk.{l}.attn_k.weight"),
            h,
            nkv * hd,
            &mut rng,
            0.15,
        );
        w.add_mat(
            &format!("blk.{l}.attn_v.weight"),
            h,
            nkv * hd,
            &mut rng,
            0.15,
        );
        w.add_mat(
            &format!("blk.{l}.attn_output.weight"),
            nh * hd,
            h,
            &mut rng,
            0.15,
        );
        w.add_mat(
            &format!("blk.{l}.attn_gate.weight"),
            h,
            nh * hd,
            &mut rng,
            0.15,
        );
        w.add_mat(
            &format!("blk.{l}.attn_sink_proj.weight"),
            h,
            nh,
            &mut rng,
            0.15,
        );
        w.add_mat(
            &format!("blk.{l}.attn_rel.weight"),
            h,
            nh * n_rel,
            &mut rng,
            0.15,
        );
        w.add_vec(
            &format!("blk.{l}.attn_rel_bias.weight"),
            &rng.vec(n_rel * (rel_extent - 1), 0.15),
        );
        w.add_vec(
            &format!("blk.{l}.attn_k_conv.weight"),
            &rng.vec(k_conv * nkv * hd, 0.15),
        );
        w.add_vec(
            &format!("blk.{l}.attn_v_conv.weight"),
            &rng.vec(k_conv * nkv * hd, 0.15),
        );
        w.add_vec(
            &format!("blk.{l}.attn_post_conv.weight"),
            &rng.vec(k_conv * h, 0.15),
        );
        w.add_vec(
            &format!("blk.{l}.ffn_post_conv.weight"),
            &rng.vec(k_conv * h, 0.15),
        );
        if is_swa {
            w.add_vec(&format!("blk.{l}.attn_norm.weight"), &rng.norm_vec(h));
        } else {
            w.add_vec(&format!("blk.{l}.attn_q_inp_norm.weight"), &rng.norm_vec(h));
            w.add_vec(&format!("blk.{l}.attn_k_inp_norm.weight"), &rng.norm_vec(h));
            w.add_vec(&format!("blk.{l}.attn_v_inp_norm.weight"), &rng.norm_vec(h));
            w.add_mat(
                &format!("blk.{l}.attn_k_conv_proj.weight"),
                h,
                nkv * k_conv,
                &mut rng,
                0.15,
            );
            w.add_mat(
                &format!("blk.{l}.attn_v_conv_proj.weight"),
                h,
                nkv * k_conv,
                &mut rng,
                0.15,
            );
            w.add_vec(
                &format!("blk.{l}.attn_res_query.weight"),
                &rng.vec(3 * h, 0.15),
            );
        }
        w.add_vec(&format!("blk.{l}.ffn_res_query.weight"), &rng.vec(h, 0.15));
        w.add_vec(&format!("blk.{l}.ffn_norm.weight"), &rng.norm_vec(h));
        w.add_mat(
            &format!("blk.{l}.ffn_gate_inp.weight"),
            h,
            n_experts,
            &mut rng,
            0.15,
        );
        w.add_3d(
            &format!("blk.{l}.ffn_gate_up_exps.weight"),
            h,
            2 * e_inter,
            n_experts,
            &mut rng,
            0.15,
        );
        w.add_3d(
            &format!("blk.{l}.ffn_down_exps.weight"),
            e_inter,
            h,
            n_experts,
            &mut rng,
            0.15,
        );
    }

    let (_guard, mut gguf) = w.open("inkling2_flat_cfg");
    let cfg = ModelConfig::from_gguf(&gguf).unwrap();
    assert_eq!(cfg.arch, ModelArch::Inkling2);
    assert_eq!(cfg.frontier.inkling2.n_passes, 1);
    assert_eq!(cfg.frontier.inkling2.core_start, 0);
    assert_eq!(cfg.frontier.inkling2.core_end, 0);
    assert_eq!(cfg.frontier.inkling2.attn_res_block_size, 2);
    assert_eq!(cfg.frontier.inkling2.shortconv_kernel, 4);
    assert!((cfg.frontier.inkling2.situ_beta - 4.0).abs() < 1e-6);
    assert!((cfg.frontier.inkling2.situ_linear_beta - 25.0).abs() < 1e-6);
    assert!((cfg.frontier.expert_weights_scale - 8.0).abs() < 1e-6);
    assert_eq!(cfg.frontier.inkling2.vocab_unpadded, vocab_unpadded);
    assert!((cfg.frontier.final_logit_softcap - 30.0).abs() < 1e-6);

    // Check Unsloth / alternate alias keys too.
    let kv = &mut gguf.metadata.kv;
    kv.remove("inkling2.attn_res.block_size");
    kv.remove("inkling2.attention.relative_length");
    kv.remove("inkling2.shortconv.l_cache");
    kv.remove("inkling2.activation.situ_beta");
    kv.remove("inkling2.activation.situ_linear_beta");
    kv.insert(
        "inkling2.attention_residual.block_size".into(),
        dubu_core::gguf::GgufValue::U32(6),
    );
    kv.insert("inkling2.d_rel".into(), dubu_core::gguf::GgufValue::U32(16));
    kv.insert(
        "inkling2.shortconv_kernel".into(),
        dubu_core::gguf::GgufValue::U32(4),
    );
    kv.insert(
        "inkling2.mlp_gate_softcap".into(),
        dubu_core::gguf::GgufValue::F32(4.0),
    );
    kv.insert(
        "inkling2.mlp_up_softcap".into(),
        dubu_core::gguf::GgufValue::F32(25.0),
    );
    let cfg_alias = ModelConfig::from_gguf(&gguf).unwrap();
    assert_eq!(cfg_alias.arch, ModelArch::Inkling2);
    assert_eq!(cfg_alias.frontier.inkling2.attn_res_block_size, 6);
    assert_eq!(cfg_alias.frontier.inkling2.n_rel, 16);
    assert_eq!(cfg_alias.frontier.inkling2.shortconv_kernel, 4);
    assert!((cfg_alias.frontier.inkling2.situ_beta - 4.0).abs() < 1e-6);
    assert!((cfg_alias.frontier.inkling2.situ_linear_beta - 25.0).abs() < 1e-6);

    // Check HF config.json parsing for Inkling 2 Small.
    let hf_dir = std::env::temp_dir().join(format!("inkling2_hf_cfg_{}", std::process::id()));
    std::fs::create_dir_all(&hf_dir).unwrap();
    let local_ids: Vec<usize> = (0..48).filter(|l| l % 6 != 5).collect();
    let hf_json = serde_json::json!({
        "architectures": ["Inkling2ForConditionalGeneration"],
        "text_config": {
            "model_type": "inkling2",
            "num_hidden_layers": 48,
            "hidden_size": 4608,
            "intermediate_size": 2304,
            "n_routed_experts": 384,
            "num_experts_per_tok": 8,
            "num_attention_heads": 48,
            "num_key_value_heads": 8,
            "head_dim": 128,
            "sliding_window_size": 1024,
            "local_layer_ids": local_ids,
            "n_layers_per_attn_res_block": 6,
            "d_rel": 16,
            "rel_extent": 1024,
            "sconv_kernel_size": 4,
            "mlp_gate_softcap": 4.0,
            "mlp_up_softcap": 25.0,
            "route_scale": 8.0,
            "final_logit_softcapping": 30.0,
            "vocab_size": 201024,
            "unpadded_vocab_size": 200058
        }
    });
    std::fs::write(hf_dir.join("config.json"), hf_json.to_string()).unwrap();
    let hf_cfg = ModelConfig::from_hf_dir(&hf_dir).unwrap();
    let _ = std::fs::remove_dir_all(&hf_dir);
    assert_eq!(hf_cfg.arch, ModelArch::Inkling2);
    assert_eq!(hf_cfg.n_layers, 48);
    assert_eq!(hf_cfg.hidden_size, 4608);
    assert_eq!(hf_cfg.expert_intermediate_size, 2304);
    assert_eq!(hf_cfg.n_experts, 384);
    assert_eq!(hf_cfg.n_experts_used, 8);
    assert_eq!(hf_cfg.n_heads, 48);
    assert_eq!(hf_cfg.n_kv_heads, 8);
    assert_eq!(hf_cfg.head_dim, 128);
    assert_eq!(
        hf_cfg
            .frontier
            .sliding_window_pattern
            .iter()
            .filter(|&&b| b)
            .count(),
        40
    );
    assert_eq!(hf_cfg.frontier.inkling2.attn_res_block_size, 6);
    assert_eq!(hf_cfg.frontier.inkling2.n_rel, 16);
    assert_eq!(hf_cfg.frontier.inkling2.rel_extent, 1024);
    assert_eq!(hf_cfg.frontier.inkling2.shortconv_kernel, 4);
    assert_eq!(hf_cfg.frontier.inkling2.vocab_unpadded, 200058);

    // Check Q4H KV cache rejection on Inkling2 runtime.
    let kv_cfg_q4h = cfg
        .kv_cache_config(&gpu_device().profile, 32, KvDType::Q4)
        .unwrap();
    let dev = gpu_device();
    let gpu = TransformerModel::from_gguf(dev.clone(), &gguf, &LoadOptions::default()).unwrap();
    let mut kv_q4h = PagedKvCache::new(&dev, kv_cfg_q4h).unwrap();
    let mut seq = kv_q4h.new_sequence(&dev);
    let mut scratch = ExecutionScratch::new(&dev, &cfg, 4);
    let err = gpu
        .forward_logits_gpu(&[1u32, 2], &mut kv_q4h, &mut seq, 0, &mut scratch)
        .unwrap_err();
    let msg = format!("{err}");
    assert!(
        msg.contains("Q4") && msg.contains("Q8"),
        "expected Q4 rejection mentioning Q8, got: {msg}"
    );
}
