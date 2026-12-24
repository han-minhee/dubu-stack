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
fn nemochonk_i32_per_layer_metadata_arrays_parse_cleanly() {
    use crate::gguf::{GgmlType, GgufFile, GgufWriter};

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
