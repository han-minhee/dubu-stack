use super::*;

#[test]
fn estimate_memory_for_pp_uses_expert_intermediate_for_moe() {
    let mut cfg = ModelConfig {
        arch: ModelArch::Qwen4,
        n_layers: 40,
        hidden_size: 2048,
        intermediate_size: 6144,
        expert_intermediate_size: 512,
        n_heads: 16,
        n_kv_heads: 2,
        head_dim: 256,
        vocab_size: 248_320,
        max_context_len: 16384,
        rms_norm_eps: 1e-6,
        rope_theta: 1_000_000.0,
        rope_neox: true,
        n_experts: 256,
        n_experts_used: 8,
        tie_word_embeddings: false,
        has_qkv_bias: false,
        has_qk_norm: false,
        frontier: FrontierConfig::default(),
    };
    cfg.frontier.shared_intermediate_size = 512;
    let est = cfg.estimate_memory_for_pp(16384);
    let total_gib = (est.embed_bytes as f64
        + est.lm_head_bytes as f64
        + (est.n_layers as f64) * ((est.per_layer_weight_bytes + est.kv_bytes_per_layer) as f64))
        / (1024.0 * 1024.0 * 1024.0);
    assert!(
        total_gib < 60.0,
        "Qwen4-35B PP estimate should be <60 GiB, got {total_gib:.2} GiB"
    );
}

#[test]
fn estimate_memory_for_pp_handles_nemochonk_latent_moe_and_zero_expert_inter() {
    let mut cfg = ModelConfig {
        arch: ModelArch::NemoChonk,
        n_layers: 40,
        hidden_size: 3072,
        intermediate_size: 12288,
        expert_intermediate_size: 0,
        n_heads: 16,
        n_kv_heads: 1,
        head_dim: 256,
        vocab_size: 131_072,
        max_context_len: 16384,
        rms_norm_eps: 1e-6,
        rope_theta: 1_000_000.0,
        rope_neox: true,
        n_experts: 512,
        n_experts_used: 16,
        tie_word_embeddings: false,
        has_qkv_bias: false,
        has_qk_norm: false,
        frontier: FrontierConfig::default(),
    };
    cfg.frontier.nemochonk.moe_latent_size = 768;
    cfg.frontier.nemochonk.layer_ffn_len = (0..40).map(|l| if l < 4 { 12288 } else { 0 }).collect();
    cfg.frontier.nemochonk.layer_expert_ffn_len =
        (0..40).map(|l| if l < 4 { 0 } else { 1536 }).collect();
    let est = cfg.estimate_memory_for_pp(4096);
    let total_gib = (est.embed_bytes as f64
        + est.lm_head_bytes as f64
        + (est.n_layers as f64) * ((est.per_layer_weight_bytes + est.kv_bytes_per_layer) as f64))
        / (1024.0 * 1024.0 * 1024.0);
    // Previously ~541.91 GiB because expert_intermediate_size == 0 fell back to 12288 * 512 * 3 * h.
    assert!(
        total_gib > 20.0 && total_gib < 100.0,
        "NemoChonk-95B PP estimate should be in 20..100 GiB, got {total_gib:.2} GiB"
    );

    // Non-NemoChonk hybrid/MoE config with expert_intermediate_size == 0 must also not multiply
    // dense intermediate_size by n_experts.
    let mut hybrid = cfg;
    hybrid.arch = ModelArch::Qwen4;
    hybrid.expert_intermediate_size = 0;
    let est_h = hybrid.estimate_memory_for_pp(4096);
    let total_h_gib = (est_h.embed_bytes as f64
        + est_h.lm_head_bytes as f64
        + (est_h.n_layers as f64)
            * ((est_h.per_layer_weight_bytes + est_h.kv_bytes_per_layer) as f64))
        / (1024.0 * 1024.0 * 1024.0);
    assert!(
        total_h_gib < 20.0,
        "MoE config with zero expert_intermediate_size must not explode, got {total_h_gib:.2} GiB"
    );
}

#[test]
fn nemochonk_i32_per_layer_metadata_arrays_parse_cleanly() {
    use dubu_core::gguf::{GgmlType, GgufFile, GgufWriter};

    let mut gw = GgufWriter::new();
    gw.add_str("general.architecture", "nemochonk");
    gw.add_u32("nemochonk.block_count", 4);
    gw.add_u32("nemochonk.embedding_length", 3072);
    gw.add_i32_array("nemochonk.feed_forward_length", &[12288, 12288, 0, 0]);
    gw.add_i32_array("nemochonk.expert_feed_forward_length", &[0, 0, 0, 4096]);
    gw.add_i32_array("nemochonk.attention.head_count", &[16, 16, 16, 16]);
    gw.add_i32_array("nemochonk.attention.head_count_kv", &[0, 0, 0, 1]);
    gw.add_u32("nemochonk.attention.key_length", 256);
    gw.add_u32("nemochonk.expert_count", 512);
    gw.add_u32("nemochonk.expert_used_count", 16);
    gw.add_u32("nemochonk.moe_latent_size", 768);

    let emb_bytes = vec![0u8; 32 * 4 * 4];
    gw.add_tensor("token_embd.weight", vec![4, 32], GgmlType::F32, &emb_bytes);
    let path = std::env::temp_dir().join(format!("nemochonk_i32_meta_{}.gguf", std::process::id()));
    gw.write_to(&path).unwrap();
    let gguf = GgufFile::open(&path).unwrap();
    let cfg = ModelConfig::from_gguf(&gguf).unwrap();
    let _ = std::fs::remove_file(&path);
    assert_eq!(cfg.intermediate_size, 12288);
    assert_eq!(cfg.expert_intermediate_size, 4096);
    assert_eq!(cfg.n_heads, 16);
    assert_eq!(cfg.n_kv_heads, 1);
}

#[test]
fn hy4_1_flash_engram_multipliers_match_golden() {
    let expected: &[(usize, [u64; 3])] = &[
        (2, [81853575799317, 39690085502883, 24229915018165]),
        (12, [19457948045719, 44729556510419, 84779352922315]),
        (22, [72974230057307, 21530602121221, 55998057243097]),
        (32, [29128509562787, 16745155128523, 22474588302733]),
    ];
    for &(lid, gold) in expected {
        let got = super::parse::hf::numpy_pcg64_engram_multipliers(0, lid, 92_620, 3);
        assert_eq!(got, gold.to_vec(), "layer_id={lid}");
    }
}

#[test]
fn hy4_1_flash_from_hf_dir_parses_config_and_engram() {
    use std::io::Write;

    let dir = std::env::temp_dir().join(format!(
        "dubu_hy4_cfg_{}_{}",
        std::process::id(),
        std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .unwrap()
            .as_nanos()
    ));
    std::fs::create_dir_all(&dir).unwrap();

    let n_layers = 42usize;
    let swa_pattern: Vec<u64> = (0..n_layers)
        .map(|l| u64::from(!(l < 2 || (l - 1).is_multiple_of(4))))
        .collect();
    let mlp_layer_types: Vec<&str> = (0..n_layers)
        .map(|l| if l == 0 { "dense" } else { "moe" })
        .collect();
    let mut head_vocab = serde_json::Map::new();
    for lid in [2u64, 12, 22, 32] {
        head_vocab.insert(
            lid.to_string(),
            serde_json::json!([
                [1000, 1001, 1002, 1003, 1004, 1005, 1006, 1007],
                [2000, 2001, 2002, 2003, 2004, 2005, 2006, 2007]
            ]),
        );
    }

    let cfg_json = serde_json::json!({
        "architectures": ["HYV4FlashForConditionalGeneration"],
        "model_type": "hy_v4_flash",
        "text_config": {
            "num_hidden_layers": n_layers,
            "hidden_size": 3072,
            "intermediate_size": 13824,
            "moe_intermediate_size": 1536,
            "routed_expert_hidden_size": 1536,
            "num_attention_heads": 32,
            "swa_num_attention_heads": 64,
            "q_lora_rank": 1024,
            "kv_lora_rank": 512,
            "qk_nope_head_dim": 192,
            "qk_rope_head_dim": 64,
            "v_head_dim": 256,
            "vocab_size": 120832,
            "rms_norm_eps": 1e-5,
            "swa_pattern": swa_pattern,
            "mlp_layer_types": mlp_layer_types,
            "n_routed_experts": 512,
            "num_experts_per_tok": 16,
            "n_shared_experts": 1,
            "sliding_window": 512,
            "rope_parameters": {
                "deepseek_sparse_attention": { "rope_theta": 10000000.0 },
                "sliding_attention": { "rope_theta": 10000.0 }
            },
            "engram_layer_ids": [2, 12, 22, 32],
            "engram_max_ngram_size": 3,
            "engram_n_head_per_ngram": 8,
            "engram_n_embed_per_ngram": 768,
            "engram_pad_id": 120002,
            "engram_seed": 0,
            "engram_layer_head_vocab_sizes": head_vocab
        }
    });
    std::fs::write(
        dir.join("config.json"),
        serde_json::to_vec_pretty(&cfg_json).unwrap(),
    )
    .unwrap();

    // Provide a lookup_table whose max compressed id is 92619 (compressed_vocab_size = 92620).
    let lt_vals: Vec<i32> = (0..120_818i32).map(|i| i.min(92_619)).collect();
    let lt_bytes: Vec<u8> = lt_vals.iter().flat_map(|v| v.to_le_bytes()).collect();
    let hdr = serde_json::to_vec(&serde_json::json!({
        "model.layers.1.engram_layer.lookup_table": {
            "dtype": "I32",
            "shape": [lt_vals.len()],
            "data_offsets": [0, lt_bytes.len()]
        }
    }))
    .unwrap();
    let mut sf = std::fs::File::create(dir.join("model-00001-of-00001.safetensors")).unwrap();
    sf.write_all(&(hdr.len() as u64).to_le_bytes()).unwrap();
    sf.write_all(&hdr).unwrap();
    sf.write_all(&lt_bytes).unwrap();
    std::fs::write(
        dir.join("model.safetensors.index.json"),
        serde_json::to_vec(&serde_json::json!({
            "weight_map": {
                "model.layers.1.engram_layer.lookup_table": "model-00001-of-00001.safetensors"
            }
        }))
        .unwrap(),
    )
    .unwrap();

    let cfg = ModelConfig::from_hf_dir(&dir).unwrap();
    let _ = std::fs::remove_dir_all(&dir);

    assert_eq!(cfg.arch, ModelArch::Hy4Flash);
    assert_eq!(cfg.n_layers, 42);
    assert_eq!(cfg.n_heads, 64);
    assert_eq!(cfg.n_kv_heads, 1);
    assert_eq!(cfg.head_dim, 576);
    assert_eq!(cfg.rms_norm_eps, 1e-5);
    assert_eq!(cfg.rope_theta, 10_000_000.0);
    assert_eq!(cfg.frontier.hy4.rope_freq_base_swa, 10_000.0);
    assert_eq!(cfg.frontier.n_layer_dense_lead, 1);
    assert_eq!(cfg.n_experts, 512);
    assert_eq!(cfg.n_experts_used, 16);
    assert_eq!(cfg.frontier.hy4.head_counts.len(), 42);
    assert_eq!(cfg.frontier.hy4.head_counts[0], 32);
    assert_eq!(cfg.frontier.hy4.head_counts[2], 64);
    assert!(cfg.frontier.hy4.indexer_types[0]);
    assert!(!cfg.frontier.hy4.indexer_types[2]);
    assert!(!cfg.frontier.hy4.has_mtp);
    assert_eq!(cfg.frontier.hy4.engram_layers, vec![1, 11, 21, 31]);
    assert_eq!(cfg.frontier.hy4.engram_vocab_sizes.len(), 64);
    assert_eq!(cfg.frontier.hy4.engram_offsets.len(), 64);
    assert_eq!(cfg.frontier.hy4.engram_offsets[0], 0);
    assert_eq!(cfg.frontier.hy4.engram_offsets[1], 1000);
    assert_eq!(
        cfg.frontier.hy4.engram_multipliers,
        vec![
            81853575799317,
            39690085502883,
            24229915018165,
            19457948045719,
            44729556510419,
            84779352922315,
            72974230057307,
            21530602121221,
            55998057243097,
            29128509562787,
            16745155128523,
            22474588302733,
        ]
    );
}

#[test]
fn ling3_from_hf_dir_and_gguf_kv_cache_config_dist() {
    use dubu_core::gguf::{GgmlType, GgufFile, GgufWriter};
    use dubu_kv::kv::KvDType;

    let dir = std::env::temp_dir().join(format!(
        "dubu_ling3_cfg_{}_{}",
        std::process::id(),
        std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .unwrap()
            .as_nanos()
    ));
    std::fs::create_dir_all(&dir).unwrap();

    let n_layers = 72usize;
    let layer_group_size: Vec<u64> = (0..n_layers)
        .map(|l| if (l + 1).is_multiple_of(8) { 0 } else { 1 })
        .collect();
    let limits: Vec<f64> = (0..n_layers)
        .map(|l| if l >= 64 { 10.0 } else { 0.0 })
        .collect();

    let mut text_cfg = serde_json::Map::new();
    let entries: &[(&str, serde_json::Value)] = &[
        ("num_hidden_layers", serde_json::json!(n_layers)),
        ("hidden_size", serde_json::json!(4096)),
        ("intermediate_size", serde_json::json!(10240)),
        ("first_k_dense_replace", serde_json::json!(4)),
        ("max_position_embeddings", serde_json::json!(1048576)),
        ("moe_intermediate_size", serde_json::json!(1280)),
        (
            "moe_shared_expert_intermediate_size",
            serde_json::json!(1280),
        ),
        ("num_shared_experts", serde_json::json!(1)),
        ("num_experts", serde_json::json!(512)),
        ("num_experts_per_tok", serde_json::json!(8)),
        ("num_attention_heads", serde_json::json!(64)),
        ("num_key_value_heads", serde_json::json!(64)),
        ("q_lora_rank", serde_json::json!(1536)),
        ("kv_lora_rank", serde_json::json!(512)),
        ("qk_nope_head_dim", serde_json::json!(128)),
        ("qk_rope_head_dim", serde_json::json!(64)),
        ("v_head_dim", serde_json::json!(128)),
        ("head_dim", serde_json::json!(128)),
        ("vocab_size", serde_json::json!(157184)),
        ("rms_norm_eps", serde_json::json!(1e-6)),
        ("rope_theta", serde_json::json!(20000000.0)),
        ("layer_group_size", serde_json::json!(layer_group_size)),
        ("short_conv_kernel_size", serde_json::json!(4)),
        ("kda_safe_gate", serde_json::json!(true)),
        ("kda_lower_bound", serde_json::json!(-5.0)),
        ("no_kda_lora", serde_json::json!(true)),
        ("routed_scaling_factor", serde_json::json!(2.5)),
        ("norm_topk_prob", serde_json::json!(true)),
        ("n_group", serde_json::json!(8)),
        ("topk_group", serde_json::json!(4)),
        ("expert_swiglu_limit_list", serde_json::json!(limits)),
        ("share_expert_swiglu_limit_list", serde_json::json!(limits)),
        ("index_n_heads", serde_json::json!(32)),
        ("index_head_dim", serde_json::json!(128)),
        ("index_topk", serde_json::json!(2048)),
        ("index_compress_ratio", serde_json::json!(4)),
        ("index_weighted_pooling", serde_json::json!(true)),
        ("index_k_norm_eps", serde_json::json!(1e-6)),
        ("indexer_rope_interleave", serde_json::json!(true)),
    ];
    for (k, v) in entries {
        text_cfg.insert((*k).to_owned(), v.clone());
    }
    let cfg_json = serde_json::json!({
        "model_type": "bailing_moe_v3_vl",
        "architectures": ["BailingMoeV3VLForConditionalGeneration"],
        "tie_word_embeddings": false,
        "text_config": serde_json::Value::Object(text_cfg),
    });
    std::fs::write(
        dir.join("config.json"),
        serde_json::to_vec_pretty(&cfg_json).unwrap(),
    )
    .unwrap();
    let cfg = ModelConfig::from_hf_dir(&dir).unwrap();
    let _ = std::fs::remove_dir_all(&dir);

    assert_eq!(cfg.arch, ModelArch::Ling3);
    assert_eq!(cfg.n_layers, 72);
    assert_eq!(cfg.hidden_size, 4096);
    assert_eq!(cfg.n_heads, 64);
    assert_eq!(cfg.n_experts, 512);
    assert_eq!(cfg.n_experts_used, 8);
    assert_eq!(cfg.frontier.n_layer_dense_lead, 4);
    assert_eq!(cfg.rope_theta, 20_000_000.0);
    assert!(!cfg.rope_neox);
    for l in 0..72 {
        let expect_csa = [7, 15, 23, 31, 39, 47, 55, 63, 71].contains(&l);
        assert_eq!(cfg.frontier.ling3.is_csa_layer(l), expect_csa, "layer={l}");
    }
    assert_eq!(cfg.frontier.ling3.expert_swiglu_limit(63), 0.0);
    assert_eq!(cfg.frontier.ling3.expert_swiglu_limit(64), 10.0);
    assert_eq!(cfg.frontier.ling3.shared_swiglu_limit(64), 10.0);

    // GGUF round-trip and KV cache specs (TP=1 & TP=2)
    let mut gw = GgufWriter::new();
    gw.add_str("general.architecture", "ling3");
    gw.add_u32("ling3.block_count", 8);
    gw.add_u32("ling3.embedding_length", 4096);
    gw.add_u32("ling3.feed_forward_length", 10240);
    gw.add_u32("ling3.expert_feed_forward_length", 1280);
    gw.add_u32("ling3.attention.head_count", 64);
    gw.add_u32("ling3.attention.head_count_kv", 64);
    gw.add_u32("ling3.attention.key_length", 128);
    gw.add_u32("ling3.expert_count", 512);
    gw.add_u32("ling3.expert_used_count", 8);
    gw.add_u32("ling3.leading_dense_block_count", 4);
    gw.add_bool_array(
        "ling3.attention.is_csa",
        &[false, false, false, false, false, false, false, true],
    );
    gw.add_f32_array(
        "ling3.expert_swiglu_limits",
        &[0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 10.0],
    );
    gw.add_f32_array(
        "ling3.shared_swiglu_limits",
        &[0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 10.0],
    );
    gw.add_u32("ling3.attention.kv_lora_rank", 512);
    gw.add_u32("ling3.attention.qk_rope_head_dim", 64);
    gw.add_u32("ling3.attention.indexer.key_length", 128);
    let emb_bytes = vec![0u8; 4 * 8 * 4];
    gw.add_tensor("token_embd.weight", vec![4, 8], GgmlType::F32, &emb_bytes);
    let path = std::env::temp_dir().join(format!("ling3_cfg_rt_{}.gguf", std::process::id()));
    gw.write_to(&path).unwrap();
    let gguf = GgufFile::open(&path).unwrap();
    let gcfg = ModelConfig::from_gguf(&gguf).unwrap();
    let _ = std::fs::remove_file(&path);
    assert_eq!(gcfg.arch, ModelArch::Ling3);
    assert!(gcfg.frontier.ling3.is_csa_layer(7));
    assert!(!gcfg.frontier.ling3.is_csa_layer(6));
    assert_eq!(gcfg.frontier.ling3.expert_swiglu_limit(7), 10.0);

    let prof = dubu_core::core::DeviceProfile::for_strix_halo("gfx1151", "hip", 32, 65536, true);
    let kv_tp1 = gcfg
        .kv_cache_config_dist(&prof, 64, KvDType::Q8, None)
        .unwrap();
    assert_eq!(kv_tp1.n_layers, 8);
    assert_eq!(kv_tp1.layer_specs.len(), 8);
    assert!(kv_tp1.layer_specs[0].is_recurrent); // KDA recurrent
    assert_eq!(kv_tp1.layer_specs[0].head_dim, 1);
    assert!(kv_tp1.layer_specs[7].kv_tied_k_v);
    assert_eq!(kv_tp1.layer_specs[7].n_kv_heads, 1);
    assert_eq!(kv_tp1.layer_specs[7].head_dim, 576);
    assert_eq!(kv_tp1.layer_specs[7].indexer_k_dim, 128);

    let comms = dubu_dist::dist::inproc::create_inproc_world(2, dubu_dist::dist::WireDType::F32);
    let dist = crate::models::dist::DistContext::new(
        comms[0].clone(),
        dubu_dist::dist::ParallelMode::TensorParallel,
        &gcfg,
        None,
    )
    .unwrap();
    let kv_tp2 = gcfg
        .kv_cache_config_dist(&prof, 64, KvDType::Q8, Some(&dist))
        .unwrap();
    assert!(kv_tp2.layer_specs[7].kv_tied_k_v);
    assert_eq!(kv_tp2.layer_specs[7].n_kv_heads, 1);
    assert_eq!(kv_tp2.layer_specs[7].head_dim, 576);
}
