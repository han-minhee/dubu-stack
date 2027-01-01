use super::*;
use crate::models::audio::WhisperMelExtractor;
use crate::models::config::{ModelArch, ModelConfig};

#[test]
fn llada3_duplex_protocol_and_delegation_privacy() {
    let ids = DuplexIds::default();
    let mut ds = DelegationStream::new(ids);
    assert_eq!(DUPLEX_ATTRIBUTES.len(), 25);

    // Response with an open delegation spanning two 400 ms ticks keeps goal tokens private.
    let c1 = ds.parse_tick(&[ids.response, 10, ids.delegation_open, 42, 43, ids.im_end]);
    assert_eq!(c1.state, DuplexState::Response);
    assert_eq!(c1.speech_tokens, vec![10]);
    assert!(c1.delegations.is_empty());
    assert!(ds.in_delegation());
    assert!(c1.errors.is_empty());

    let c2 = ds.parse_tick(&[
        ids.response,
        44,
        ids.delegation_close,
        11,
        ids.turn_eos,
        ids.im_end,
    ]);
    assert_eq!(c2.speech_tokens, vec![11]);
    assert_eq!(c2.delegations.len(), 1);
    assert_eq!(c2.delegations[0].goal_tokens, vec![42, 43, 44]);
    assert!(c2.turn_ended);
    assert!(!ds.in_delegation());
    assert!(c2.errors.is_empty());

    // Barge-in (listen) resets active state cleanly.
    let c3 = ds.parse_tick(&[ids.listen, ids.im_end]);
    assert_eq!(c3.state, DuplexState::Listen);
    assert!(!ds.active);
}

#[test]
fn llada3_thinker_self_spec_rollback_talker_reindex_and_code2wav() {
    let full = Llada3LiveFullConfig::production();
    assert_eq!(full.code2wav.samples_per_frame(), 1920);
    assert_eq!(full.thinker.num_layers, 24);
    assert_eq!(full.thinker.num_experts, 128);

    let cfg = Llada3LiveFullConfig::tiny_for_test();
    let thinker = Llada3ThinkerEngine::new_synthetic(cfg.thinker.clone(), 101);
    let mut st = thinker.new_states();
    let mut kv = vec![(Vec::new(), Vec::new()); cfg.thinker.num_layers];
    let mut st_ref = st.clone();
    let mut kv_ref = kv.clone();

    let draft = vec![1u32, 2, 3, 4];
    let vr = thinker.verify_draft_tokens(&draft, &mut st, &mut kv);
    assert!(vr.num_accepted <= draft.len());
    assert!(!vr.accepted_tokens.is_empty());

    // Audio projector smoke
    let ap = thinker.project_audio_embed(&vec![0.1f32; cfg.thinker.audio_d_model]);
    assert_eq!(ap.len(), cfg.thinker.audio_output_dim);

    // Confirm pure AR step produces finite logits
    let logits = thinker.forward_token_step(1, &mut st_ref, &mut kv_ref);
    assert_eq!(logits.len(), cfg.thinker.vocab_size);
    assert!(logits.iter().all(|v| v.is_finite()));

    // Talker KV-reindex exactness (round-trip +delta then -delta is identity)
    let mut k_test = vec![0.3f32, -0.4, 0.7, 0.2, -0.1, 0.5, -0.8, 0.6];
    let orig = k_test.clone();
    rotate_keys_half_delta_fp32(&mut k_test, 8, 5, 10_000.0);
    rotate_keys_half_delta_fp32(&mut k_test, 8, -5, 10_000.0);
    let err = k_test
        .iter()
        .zip(orig.iter())
        .map(|(a, b)| (a - b).abs())
        .fold(0.0f32, f32::max);
    assert!(err < 1e-5, "half RoPE delta roundtrip err={err}");

    let mut k_int = orig.clone();
    rotate_keys_interleaved_delta_fp32(&mut k_int, 8, 3, 10_000.0);
    rotate_keys_interleaved_delta_fp32(&mut k_int, 8, -3, 10_000.0);
    let err_i = k_int
        .iter()
        .zip(orig.iter())
        .map(|(a, b)| (a - b).abs())
        .fold(0.0f32, f32::max);
    assert!(err_i < 1e-5, "interleaved RoPE delta roundtrip err={err_i}");

    let mut tkv = TalkerKvCache::new(&cfg.talker);
    for _ in 0..10 {
        tkv.keys.push(orig.clone());
        tkv.values.push(orig.clone());
    }
    let dropped = tkv.compact_and_reindex();
    assert_eq!(dropped, 4);
    assert_eq!(tkv.keys.len(), 6);

    // Code2Wav + Talker frame generation
    let talker = Llada3TalkerEngine::new_synthetic(cfg.talker.clone(), 202);
    let codes0 = talker.sample_frame_codes(&vec![0.2f32; cfg.talker.hidden_size]);
    let codes1 = talker.sample_frame_codes(&vec![-0.1f32; cfg.talker.hidden_size]);
    let c2w = Code2WavDecoder::new_synthetic(cfg.code2wav.clone(), 303);
    let wav = c2w.decode_codes(&[codes0, codes1]);
    assert_eq!(wav.len(), 2 * cfg.code2wav.samples_per_frame());
    assert!(wav.iter().all(|v| v.is_finite()));

    // Whisper 128-bin mel extractor smoke
    let mel = WhisperMelExtractor::default();
    let pcm: Vec<f32> = (0..1600).map(|i| (i as f32 * 0.07).sin() * 0.2).collect();
    let spec = mel.extract(&pcm);
    assert!(!spec.is_empty() && spec.len() % 128 == 0);
}

#[test]
fn llada3_model_config_from_hf_dir() {
    let dir = tempfile::tempdir().unwrap();
    std::fs::write(
        dir.path().join("config.json"),
        serde_json::json!({
            "model_type": "llada3_live",
            "architectures": ["LLaDA3LiveForConditionalGeneration"],
            "thinker_config": {
                "text_config": {
                    "model_type": "llada3_live_text",
                    "num_hidden_layers": 24,
                    "hidden_size": 1536,
                    "num_experts": 128,
                    "num_experts_per_tok": 8,
                    "self_spec_config": { "block_size": 8, "bidirectional_preview": true }
                }
            }
        })
        .to_string(),
    )
    .unwrap();
    let cfg = ModelConfig::from_hf_dir(dir.path()).unwrap();
    assert_eq!(cfg.arch, ModelArch::Llada3Live);
    assert_eq!(cfg.n_layers, 24);
    assert_eq!(cfg.n_experts, 128);
    assert_eq!(cfg.frontier.llada3_live.self_spec_block_size, 8);
}
