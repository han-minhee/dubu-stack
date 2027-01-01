use super::*;
use crate::models::config::{ModelArch, ModelConfig};

#[test]
fn drama3_prompt_formatting_validation_and_chunking() {
    let req = Drama3SpeechRequest {
        text: "<|speaker:0|> [sighs] Fine. <|speaker:15|> [laughs] Deal!".to_owned(),
        references: vec![Drama3ReferenceClip {
            speaker_id: 0,
            transcript: "Reference line.".to_owned(),
            audio_path: None,
        }],
        previous_takes: vec!["Previous draft.".to_owned()],
    };
    let formatted = format_reference_bracket_v1(&req).unwrap();
    assert!(formatted.contains("[references]<|speaker:0|>Reference line.[/references]"));
    assert!(formatted.contains("[take:0]Previous draft."));
    assert!(formatted.contains("<|speaker:15|>"));

    assert!(validate_speaker_tags("<|speaker:16|> hi").is_err());
    assert!(validate_speaker_tags("<|speaker:0 hi").is_err());

    let long =
        "First sentence here. Second sentence follows quickly! Third sentence ends the scene.";
    let chunks = chunk_long_text(long, 32);
    assert!(chunks.len() >= 2);
}

#[test]
fn drama3_backbone_fp8_moe_audio_decoder_and_codec_smoke() {
    let prod = Drama3Config::drama3_35b_a3b();
    assert_eq!(prod.num_layers, 40);
    assert_eq!(prod.num_experts, 256);
    assert_eq!(prod.num_codebooks, 10);
    assert_eq!(prod.fp8_block_size, [128, 128]);

    let cfg = Drama3Config::tiny_for_test();
    let backbone = Drama3TextBackbone::new_synthetic(cfg.clone(), 55);
    let mut dn_st = backbone.new_states();
    let mut kv = vec![(Vec::new(), Vec::new()); cfg.num_layers];
    let (hidden, logits) = backbone.forward_step(7, &mut dn_st, &mut kv);
    assert_eq!(hidden.len(), cfg.hidden_size);
    assert_eq!(logits.len(), cfg.vocab_size);
    assert!(hidden.iter().all(|v| v.is_finite()));
    assert!(logits.iter().all(|v| v.is_finite()));

    let adec = Drama3AudioDecoderMtp::new_synthetic(cfg.clone(), 66);
    let frame0 = adec.decode_frame_codebooks(&hidden, 3);
    let frame1 = adec.decode_frame_codebooks(&hidden, 5);
    assert_eq!(frame0.len(), cfg.num_codebooks);
    assert_eq!(frame0[0], 3);

    let ccfg = Drama3CodecConfig::tiny_for_test();
    let codec = Drama3CodecDecoder::new_synthetic(ccfg.clone(), 77);
    let wav = codec.decode(&[frame0, frame1]);
    assert_eq!(wav.len(), 2 * ccfg.hop_size());
    assert!(wav.iter().all(|v| v.is_finite()));
}

#[test]
fn drama3_model_config_from_hf_dir_and_index_inspector() {
    let dir = tempfile::tempdir().unwrap();
    std::fs::write(
        dir.path().join("config.json"),
        serde_json::json!({
            "model_type": "fish_omni",
            "semantic_start_token_id": 248099,
            "semantic_end_token_id": 252194,
            "audio_pad_token_id": 248076,
            "text_config": {
                "model_type": "fish_omni_text",
                "num_hidden_layers": 40,
                "hidden_size": 2048,
                "num_experts": 256,
                "num_experts_per_tok": 8,
                "head_dim": 256,
                "rope_parameters": { "partial_rotary_factor": 0.25, "rope_theta": 10000000.0 }
            },
            "audio_decoder_config": {
                "num_codebooks": 10,
                "shared_enrichment_layers": 4,
                "vocab_size": 4096
            },
            "quantization_config": { "weight_block_size": [128, 128] }
        })
        .to_string(),
    )
    .unwrap();
    let cfg = ModelConfig::from_hf_dir(dir.path()).unwrap();
    assert_eq!(cfg.arch, ModelArch::FishOmni);
    assert_eq!(cfg.n_layers, 40);
    assert_eq!(cfg.n_experts, 256);
    assert_eq!(cfg.frontier.fish_omni.num_codebooks, 10);

    let idx_path = dir.path().join("model.safetensors.index.json");
    std::fs::write(
        &idx_path,
        serde_json::json!({
            "metadata": { "total_size": 39594895616u64 },
            "weight_map": {
                "model.language_model.norm.weight": "model-00014-of-00015.safetensors",
                "model.language_model.layers.0.mlp.experts.0.gate_proj.weight_scale_inv": "model-00001-of-00015.safetensors",
                "audio_decoder_mtp_shared.layers.0.eh_proj.weight": "model-00014-of-00015.safetensors",
                "audio_decoder_mtp.heads.0.weight": "model-00015-of-00015.safetensors"
            }
        })
        .to_string(),
    )
    .unwrap();
    let rep = inspect_drama3_index(&idx_path).unwrap();
    assert_eq!(rep.shard_count, 3);
    assert_eq!(rep.fp8_scale_tensors, 1);
    assert!(rep.has_language_model && rep.has_audio_decoder_mtp && rep.has_audio_decoder_shared);
}
