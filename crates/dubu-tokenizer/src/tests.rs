use super::*;
use dubu_gguf::GgufValue;

#[test]
fn bpe_encode_decode_roundtrip() {
    let mut kv = BTreeMap::new();
    kv.insert(
        "tokenizer.ggml.model".into(),
        GgufValue::String("gpt2".into()),
    );
    kv.insert(
        "tokenizer.ggml.tokens".into(),
        GgufValue::Array(vec![
            GgufValue::String("<|im_start|>".into()),
            GgufValue::String("<|im_end|>".into()),
            GgufValue::String("h".into()),
            GgufValue::String("e".into()),
            GgufValue::String("l".into()),
            GgufValue::String("o".into()),
            GgufValue::String("he".into()),
            GgufValue::String("ll".into()),
            GgufValue::String("hello".into()),
            GgufValue::String("\u{0120}w".into()),
            GgufValue::String("r".into()),
            GgufValue::String("d".into()),
            GgufValue::String("\u{0120}world".into()),
        ]),
    );
    kv.insert(
        "tokenizer.ggml.merges".into(),
        GgufValue::Array(vec![
            GgufValue::String("h e".into()),
            GgufValue::String("l l".into()),
            GgufValue::String("he ll".into()),
            GgufValue::String("hell o".into()),
        ]),
    );
    kv.insert("tokenizer.ggml.eos_token_id".into(), GgufValue::U32(1));

    let meta = GgufMetadata {
        version: 3,
        alignment: 32,
        kv,
    };
    let tok = Tokenizer::from_gguf(&meta).unwrap();
    let ids = tok.encode("<|im_start|>helo", false);
    assert_eq!(ids[0], 0);
    let decoded = tok.decode(&ids, true);
    assert_eq!(decoded, "helo");
}

#[test]
fn gemma4_spm_bpe_merges_and_decode() {
    let mut kv = BTreeMap::new();
    kv.insert(
        "tokenizer.ggml.model".into(),
        GgufValue::String("gemma4".into()),
    );
    kv.insert(
        "tokenizer.ggml.tokens".into(),
        GgufValue::Array(vec![
            GgufValue::String("<bos>".into()),
            GgufValue::String("<eos>".into()),
            GgufValue::String("The".into()),
            GgufValue::String("\u{2581}Memory".into()),
            GgufValue::String("T".into()),
            GgufValue::String("h".into()),
            GgufValue::String("e".into()),
            GgufValue::String("Th".into()),
            GgufValue::String("\u{2581}".into()),
            GgufValue::String("M".into()),
            GgufValue::String("em".into()),
            GgufValue::String("ory".into()),
            GgufValue::String("\u{2581}M".into()),
            GgufValue::String("\u{2581}Mem".into()),
        ]),
    );
    kv.insert(
        "tokenizer.ggml.merges".into(),
        GgufValue::Array(vec![
            GgufValue::String("T h".into()),
            GgufValue::String("Th e".into()),
            GgufValue::String("\u{2581} M".into()),
            GgufValue::String("e m".into()),
            GgufValue::String("\u{2581}M em".into()),
            GgufValue::String("o r".into()),
            GgufValue::String("or y".into()),
            GgufValue::String("\u{2581}Mem ory".into()),
        ]),
    );
    kv.insert("tokenizer.ggml.bos_token_id".into(), GgufValue::U32(0));
    kv.insert("tokenizer.ggml.eos_token_id".into(), GgufValue::U32(1));
    kv.insert("tokenizer.ggml.add_bos_token".into(), GgufValue::Bool(true));

    let meta = GgufMetadata {
        version: 3,
        alignment: 32,
        kv,
    };
    let tok = Tokenizer::from_gguf(&meta).unwrap();
    assert_eq!(tok.kind, TokenizerKind::SentencePiece);
    let ids = tok.encode("The Memory", true);
    assert_eq!(ids, vec![0, 2, 3]);
    assert_eq!(tok.decode(&ids, false), "<bos>The Memory");
}

#[test]
fn minimax_m3_chat_template_formats_turns() {
    let mut kv = BTreeMap::new();
    kv.insert(
        "tokenizer.ggml.model".into(),
        GgufValue::String("gpt2".into()),
    );
    kv.insert(
        "tokenizer.ggml.tokens".into(),
        GgufValue::Array(vec![
            GgufValue::String("]~!b[".into()),
            GgufValue::String("]~b]".into()),
            GgufValue::String("[e~[".into()),
            GgufValue::String("</mm:think>".into()),
            GgufValue::String("hello".into()),
        ]),
    );
    let meta = GgufMetadata {
        version: 3,
        alignment: 32,
        kv,
    };
    let tok = Tokenizer::from_gguf(&meta).unwrap();
    let prompt = tok.apply_chat_template(
        &[
            ChatMessage {
                role: "system".into(),
                content: "Be concise.".into(),
            },
            ChatMessage {
                role: "user".into(),
                content: "Hi".into(),
            },
        ],
        true,
    );
    assert_eq!(
        prompt,
        "]~!b[]~b]system\nBe concise.[e~[\n]~b]user\nHi[e~[\n]~b]ai\n</mm:think>"
    );
}

#[test]
fn gemma4_chat_template_formats_turns() {
    let mut kv = BTreeMap::new();
    kv.insert(
        "tokenizer.ggml.model".into(),
        GgufValue::String("gemma4".into()),
    );
    kv.insert(
        "tokenizer.ggml.tokens".into(),
        GgufValue::Array(vec![
            GgufValue::String("<bos>".into()),
            GgufValue::String("<eos>".into()),
            GgufValue::String("<|turn>".into()),
            GgufValue::String("<turn|>".into()),
            GgufValue::String("<|channel>".into()),
            GgufValue::String("<channel|>".into()),
        ]),
    );
    kv.insert("tokenizer.ggml.eos_token_id".into(), GgufValue::U32(1));
    let meta = GgufMetadata {
        version: 3,
        alignment: 32,
        kv,
    };
    let tok = Tokenizer::from_gguf(&meta).unwrap();
    assert_eq!(tok.eot_token_id, Some(3));
    let prompt = tok.apply_chat_template(
        &[
            ChatMessage {
                role: "system".into(),
                content: "Be concise.".into(),
            },
            ChatMessage {
                role: "user".into(),
                content: "Hi".into(),
            },
            ChatMessage {
                role: "assistant".into(),
                content: "Hello!".into(),
            },
            ChatMessage {
                role: "user".into(),
                content: "Bye".into(),
            },
        ],
        true,
    );
    assert_eq!(
        prompt,
        "<|turn>system\nBe concise.<turn|>\n<|turn>user\nHi<turn|>\n<|turn>model\nHello!<turn|>\n<|turn>user\nBye<turn|>\n<|turn>model\n<|channel>thought\n<channel|>"
    );
}

#[test]
fn inkling2_chat_template_formats_turns_and_sets_eot() {
    let mut kv = BTreeMap::new();
    kv.insert(
        "tokenizer.ggml.model".into(),
        GgufValue::String("gpt2".into()),
    );
    kv.insert(
        "tokenizer.ggml.tokens".into(),
        GgufValue::Array(vec![
            GgufValue::String("<|message_user|>".into()),
            GgufValue::String("<|message_model|>".into()),
            GgufValue::String("<|message_system|>".into()),
            GgufValue::String("<|content_text|>".into()),
            GgufValue::String("<|end_message|>".into()),
            GgufValue::String("<|content_model_end_sampling|>".into()),
        ]),
    );
    let meta = GgufMetadata {
        version: 3,
        alignment: 32,
        kv,
    };
    let tok = Tokenizer::from_gguf(&meta).unwrap();
    assert_eq!(tok.eos_token_id, 5);
    assert_eq!(tok.eot_token_id, Some(5));
    assert!(tok.is_stop_token(5));
    let prompt = tok.apply_chat_template(
        &[
            ChatMessage {
                role: "system".into(),
                content: "Be brief.".into(),
            },
            ChatMessage {
                role: "user".into(),
                content: "Hi".into(),
            },
            ChatMessage {
                role: "assistant".into(),
                content: "Hello!".into(),
            },
            ChatMessage {
                role: "user".into(),
                content: "Bye".into(),
            },
        ],
        true,
    );
    assert_eq!(
        prompt,
        "<|message_system|><|content_text|>Be brief.<|end_message|><|message_system|><|content_text|>Thinking effort level: 0<|end_message|><|message_user|><|content_text|>Hi<|end_message|><|message_model|><|content_text|>Hello!<|end_message|><|content_model_end_sampling|><|message_user|><|content_text|>Bye<|end_message|><|message_model|><|content_text|>"
    );
}

#[test]
fn ernie55_chat_template_formats_turns_and_sets_eot() {
    let mut kv = BTreeMap::new();
    kv.insert(
        "tokenizer.ggml.model".into(),
        GgufValue::String("gpt2".into()),
    );
    kv.insert(
        "tokenizer.ggml.tokens".into(),
        GgufValue::Array(vec![
            GgufValue::String("<|ERNIE_MASK|>".into()),
            GgufValue::String("<|ernie:im_start|>".into()),
            GgufValue::String("<|ernie:im_end|>".into()),
            GgufValue::String("hello".into()),
        ]),
    );
    let meta = GgufMetadata {
        version: 3,
        alignment: 32,
        kv,
    };
    let tok = Tokenizer::from_gguf(&meta).unwrap();
    assert_eq!(tok.eos_token_id, 2);
    assert_eq!(tok.eot_token_id, Some(2));
    assert!(tok.is_stop_token(2));
    let prompt = tok.apply_chat_template(
        &[
            ChatMessage {
                role: "system".into(),
                content: "Be brief.".into(),
            },
            ChatMessage {
                role: "user".into(),
                content: "Hi".into(),
            },
            ChatMessage {
                role: "assistant".into(),
                content: "Hello!".into(),
            },
            ChatMessage {
                role: "user".into(),
                content: "Bye".into(),
            },
        ],
        true,
    );
    assert_eq!(
        prompt,
        "<|ernie:im_start|>system\n<ernie:system_setting>\nBe brief.\n</ernie:system_setting>\n<ernie:global_setting>\n</ernie:global_setting><|ernie:im_end|>\n<|ernie:im_start|>user\nHi<|ernie:im_end|>\n<|ernie:im_start|>assistant\n<ernie:think></ernie:think>Hello!<|ernie:im_end|>\n<|ernie:im_start|>user\nBye<|ernie:im_end|>\n<|ernie:im_start|>assistant\n<ernie:think></ernie:think>"
    );
}

#[test]
fn nemochonk_chat_template_formats_turns_and_sets_eot() {
    let mut kv = BTreeMap::new();
    kv.insert(
        "tokenizer.ggml.model".into(),
        GgufValue::String("gpt2".into()),
    );
    kv.insert(
        "tokenizer.ggml.tokens".into(),
        GgufValue::Array(vec![
            GgufValue::String("<unk>".into()),
            GgufValue::String("<s>".into()),
            GgufValue::String("</s>".into()),
            GgufValue::String("[INST]".into()),
            GgufValue::String("[/INST]".into()),
            GgufValue::String("[SYSTEM_PROMPT]".into()),
            GgufValue::String("[/SYSTEM_PROMPT]".into()),
            GgufValue::String("[MODEL_SETTINGS]".into()),
            GgufValue::String("[/MODEL_SETTINGS]".into()),
            GgufValue::String("H".into()),
            GgufValue::String("i".into()),
            GgufValue::String("Hi".into()),
        ]),
    );
    kv.insert(
        "tokenizer.ggml.merges".into(),
        GgufValue::Array(vec![GgufValue::String("H i".into())]),
    );
    kv.insert("tokenizer.ggml.bos_token_id".into(), GgufValue::U32(1));
    kv.insert("tokenizer.ggml.add_bos_token".into(), GgufValue::Bool(true));
    let meta = GgufMetadata {
        version: 3,
        alignment: 32,
        kv,
    };
    let tok = Tokenizer::from_gguf(&meta).unwrap();
    assert_eq!(tok.eos_token_id, 2);
    assert_eq!(tok.eot_token_id, Some(2));
    assert!(tok.is_stop_token(2));
    let prompt = tok.apply_chat_template(
        &[
            ChatMessage {
                role: "system".into(),
                content: "Be brief.".into(),
            },
            ChatMessage {
                role: "user".into(),
                content: "Hi".into(),
            },
            ChatMessage {
                role: "assistant".into(),
                content: "Hello!".into(),
            },
            ChatMessage {
                role: "user".into(),
                content: "Bye".into(),
            },
        ],
        true,
    );
    assert_eq!(
        prompt,
        "<s>[SYSTEM_PROMPT]Be brief.[/SYSTEM_PROMPT][MODEL_SETTINGS]{\"reasoning_effort\": \"low\"}[/MODEL_SETTINGS][INST]Hi[/INST]Hello!</s>[INST]Bye[/INST]"
    );
    let ids = tok.encode("<s>[INST]Hi[/INST]", tok.add_bos_token);
    assert_eq!(ids, vec![1, 3, 11, 4]);
}

#[test]
fn nemochonk_i32_token_types_and_think_tags_apply_cleanly() {
    let mut kv = BTreeMap::new();
    kv.insert(
        "tokenizer.ggml.model".into(),
        GgufValue::String("gpt2".into()),
    );
    kv.insert(
        "tokenizer.ggml.tokens".into(),
        GgufValue::Array(vec![
            GgufValue::String("<unk>".into()),
            GgufValue::String("<s>".into()),
            GgufValue::String("</s>".into()),
            GgufValue::String("[INST]".into()),
            GgufValue::String("[/INST]".into()),
            GgufValue::String("[THINK]".into()),
            GgufValue::String("[/THINK]".into()),
            GgufValue::String("[MODEL_SETTINGS]".into()),
            GgufValue::String("[/MODEL_SETTINGS]".into()),
            GgufValue::String("H".into()),
            GgufValue::String("i".into()),
            GgufValue::String("Hi".into()),
        ]),
    );
    kv.insert(
        "tokenizer.ggml.token_type".into(),
        GgufValue::Array(
            (0..12)
                .map(|i| GgufValue::I32(if (1..=8).contains(&i) { 3 } else { 1 }))
                .collect(),
        ),
    );
    kv.insert(
        "tokenizer.ggml.merges".into(),
        GgufValue::Array(vec![GgufValue::String("H i".into())]),
    );
    kv.insert("tokenizer.ggml.bos_token_id".into(), GgufValue::U32(1));
    let meta = GgufMetadata {
        version: 3,
        alignment: 32,
        kv,
    };
    let tok = Tokenizer::from_gguf(&meta).unwrap();
    let prompt = tok.apply_chat_template(
        &[
            ChatMessage {
                role: "user".into(),
                content: "Hi".into(),
            },
            ChatMessage {
                role: "assistant".into(),
                content: "Hello!".into(),
            },
            ChatMessage {
                role: "user".into(),
                content: "Bye".into(),
            },
        ],
        true,
    );
    assert_eq!(
        prompt,
        "<s>[MODEL_SETTINGS]{\"reasoning_effort\": \"low\"}[/MODEL_SETTINGS][INST]Hi[/INST][THINK][/THINK]Hello!</s>[INST]Bye[/INST][THINK][/THINK]"
    );
    assert_eq!(tok.encode("[THINK][/THINK]", false), vec![5, 6]);
}

#[test]
fn deepseek_v41_chat_template_formats_turns_and_sets_eot() {
    let dir = std::env::temp_dir().join(format!(
        "dubu-tok-dsv41-{}-{}",
        std::process::id(),
        std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .unwrap()
            .as_nanos()
    ));
    std::fs::create_dir_all(&dir).unwrap();
    let tok_json = serde_json::json!({
        "model": {
            "type": "BPE",
            "vocab": {
                "<｜begin▁of▁sentence｜>": 0,
                "<｜end▁of▁sentence｜>": 1,
                "H": 2,
                "i": 3,
                "Hi": 4
            },
            "merges": ["H i"]
        },
        "added_tokens": [
            {"id": 0, "content": "<｜begin▁of▁sentence｜>", "special": true},
            {"id": 1, "content": "<｜end▁of▁sentence｜>", "special": true},
            {"id": 5, "content": "<｜System｜>", "special": false},
            {"id": 6, "content": "<｜User｜>", "special": false},
            {"id": 7, "content": "<｜Assistant｜>", "special": false},
            {"id": 8, "content": "<think>", "special": false},
            {"id": 9, "content": "</think>", "special": false}
        ]
    });
    let tok_cfg = serde_json::json!({
        "add_bos_token": false,
        "bos_token": {"content": "<｜begin▁of▁sentence｜>"},
        "eos_token": {"content": "<｜end▁of▁sentence｜>"}
    });
    std::fs::write(
        dir.join("tokenizer.json"),
        serde_json::to_vec(&tok_json).unwrap(),
    )
    .unwrap();
    std::fs::write(
        dir.join("tokenizer_config.json"),
        serde_json::to_vec(&tok_cfg).unwrap(),
    )
    .unwrap();

    let tok = Tokenizer::from_hf_dir(&dir).unwrap();
    let _ = std::fs::remove_dir_all(&dir);
    assert_eq!(tok.bos_token_id, Some(0));
    assert_eq!(tok.eos_token_id, 1);
    assert_eq!(tok.eot_token_id, Some(1));
    assert!(tok.is_stop_token(1));

    let prompt = tok.apply_chat_template(
        &[
            ChatMessage {
                role: "system".into(),
                content: "Be brief.".into(),
            },
            ChatMessage {
                role: "user".into(),
                content: "Hi".into(),
            },
            ChatMessage {
                role: "assistant".into(),
                content: "Hello!".into(),
            },
            ChatMessage {
                role: "user".into(),
                content: "Bye".into(),
            },
        ],
        true,
    );
    assert_eq!(
        prompt,
        "<｜begin▁of▁sentence｜><｜System｜>Be brief.<｜User｜>Hi<｜Assistant｜></think>Hello!<｜end▁of▁sentence｜><｜User｜>Bye<｜Assistant｜></think>"
    );
    assert_eq!(
        tok.encode(
            "<｜begin▁of▁sentence｜><｜User｜>Hi<｜Assistant｜></think>",
            false
        ),
        vec![0, 6, 4, 7, 9]
    );
}

#[test]
fn qwen4_chat_template_disables_default_thinking() {
    let mut kv_with_think = BTreeMap::new();
    kv_with_think.insert(
        "tokenizer.ggml.model".into(),
        GgufValue::String("gpt2".into()),
    );
    kv_with_think.insert(
        "tokenizer.ggml.tokens".into(),
        GgufValue::Array(vec![
            GgufValue::String("<|im_start|>".into()),
            GgufValue::String("<|im_end|>".into()),
            GgufValue::String("<think>".into()),
            GgufValue::String("</think>".into()),
        ]),
    );
    let tok_think = Tokenizer::from_gguf(&GgufMetadata {
        version: 3,
        alignment: 32,
        kv: kv_with_think,
    })
    .unwrap();

    let msgs = vec![
        ChatMessage {
            role: "user".into(),
            content: "Hi".into(),
        },
        ChatMessage {
            role: "assistant".into(),
            content: "Hello!".into(),
        },
        ChatMessage {
            role: "user".into(),
            content: "JSON?".into(),
        },
    ];
    assert_eq!(
        tok_think.apply_chat_template(&msgs, true),
        "<|im_start|>user\nHi<|im_end|>\n<|im_start|>assistant\n<think></think>Hello!<|im_end|>\n<|im_start|>user\nJSON?<|im_end|>\n<|im_start|>assistant\n<think></think>"
    );

    let mut kv_plain = BTreeMap::new();
    kv_plain.insert(
        "tokenizer.ggml.model".into(),
        GgufValue::String("gpt2".into()),
    );
    kv_plain.insert(
        "tokenizer.ggml.tokens".into(),
        GgufValue::Array(vec![
            GgufValue::String("<|im_start|>".into()),
            GgufValue::String("<|im_end|>".into()),
        ]),
    );
    let tok_plain = Tokenizer::from_gguf(&GgufMetadata {
        version: 3,
        alignment: 32,
        kv: kv_plain,
    })
    .unwrap();
    assert_eq!(
        tok_plain.apply_chat_template(&msgs, true),
        "<|im_start|>user\nHi<|im_end|>\n<|im_start|>assistant\nHello!<|im_end|>\n<|im_start|>user\nJSON?<|im_end|>\n<|im_start|>assistant\n"
    );
}

#[test]
fn muse_glimmer_chat_template_formats_turns() {
    let mut kv = BTreeMap::new();
    kv.insert(
        "tokenizer.ggml.model".into(),
        GgufValue::String("gpt2".into()),
    );
    kv.insert(
        "tokenizer.ggml.tokens".into(),
        GgufValue::Array(vec![
            GgufValue::String("<|begin_of_text|>".into()),
            GgufValue::String("<|end_of_text|>".into()),
            GgufValue::String("<|start|>".into()),
            GgufValue::String("<|message|>".into()),
            GgufValue::String("<|eot|>".into()),
            GgufValue::String("<|eom|>".into()),
        ]),
    );
    let tok = Tokenizer::from_gguf(&GgufMetadata {
        version: 3,
        alignment: 32,
        kv,
    })
    .unwrap();
    let msgs = vec![
        ChatMessage {
            role: "system".into(),
            content: "Be concise.".into(),
        },
        ChatMessage {
            role: "user".into(),
            content: "Hi".into(),
        },
        ChatMessage {
            role: "assistant".into(),
            content: "Hello!".into(),
        },
        ChatMessage {
            role: "user".into(),
            content: "Next?".into(),
        },
    ];
    assert_eq!(
        tok.apply_chat_template(&msgs, true),
        "<|start|>system<|message|>You are an open source large language model trained by Meta Superintelligence Labs\n\nKnowledge cutoff: 2026-02-28.\n\nBe concise.\n\nReasoning strength: 8.\n\nValid recipients: self, user<|eot|><|start|>user<|message|>Hi<|eot|><|start|>assistant to=user<|message|>Hello!<|eot|><|start|>user<|message|>Next?<|eot|><|start|>assistant to=user<|message|>"
    );
}

#[test]
fn split_pre_tokens_matches_tiktoken_cl100k_rules() {
    assert_eq!(
        split_pre_tokens("    for i in x:\n        return i\n"),
        vec![
            "   ", " for", " i", " in", " x", ":\n", "       ", " return", " i", "\n"
        ]
    );
    assert_eq!(
        split_pre_tokens("{\"model\":\"gemma4\",\"bpw\":4.25}"),
        vec![
            "{\"", "model", "\":\"", "gemma", "4", "\",\"", "bpw", "\":", "4", ".", "25", "}"
        ]
    );
    assert_eq!(
        split_pre_tokens("Don't stop! 2026-12-19"),
        vec![
            "Don", "'t", " stop", "!", " ", "202", "6", "-", "12", "-", "19"
        ]
    );
}

#[test]
fn split_pre_tokens_handles_consecutive_newlines_before_multibyte_utf8() {
    for sample in [
        ".\n\nしかしこれはテストです",
        "?\r\n\r\n서울",
        "!\n\n\n日本語",
    ] {
        let chunks = split_pre_tokens(sample);
        assert_eq!(chunks.concat(), sample);
    }
}

#[test]
fn deepseek_v41_pre_tokenizer_isolates_digits_cjk_and_punct_words() {
    let sample = "Django 5.1.5 chamfer() .bevelEdges 日本語テスト 123456\n    return x";
    let chunks = split_deepseek_v41_pre_tokens(sample);
    assert_eq!(chunks.concat(), sample);
    assert!(chunks.contains(&"123"));
    assert!(chunks.contains(&"456"));
    assert!(chunks.contains(&"日本語テスト"));
    assert!(chunks.contains(&"bevelEdges"));
    let sample2 = "foo.bar";
    let chunks2 = split_deepseek_v41_pre_tokens(sample2);
    assert_eq!(chunks2, vec!["foo", ".bar"]);
}

#[test]
fn deepseek_v41_tokenizer_matches_hf_when_fixture_present() {
    let tok_path =
        Path::new(r"C:\Users\han-m\data\dubu\models\muse-engram-l1-graft-v3\donor_tokenizer.json");
    if !tok_path.is_file() {
        return;
    }
    let tok = Tokenizer::from_hf_tokenizer_file(tok_path).expect("load donor tokenizer");
    assert_eq!(tok.tokens.len(), 129_280);
    let b2i = tok.byte_level_id_to_bytes();
    assert_eq!(b2i.len(), tok.tokens.len());
    assert!(b2i[0].is_none());
    let fixtures_path = Path::new(
        r"C:\Users\han-m\data\dubu\models\muse-engram-l1-graft-v3\tok_parity_fixtures.json",
    );
    if fixtures_path.is_file() {
        let raw = std::fs::read_to_string(fixtures_path).unwrap();
        let items: Vec<serde_json::Value> = serde_json::from_str(&raw).unwrap();
        for (idx, item) in items.iter().enumerate() {
            let text = item["text"].as_str().unwrap();
            let expected: Vec<u32> = item["ids"]
                .as_array()
                .unwrap()
                .iter()
                .map(|v| v.as_u64().unwrap() as u32)
                .collect();
            let actual = tok.encode_deepseek_v41_plain(text);
            assert_eq!(
                actual, expected,
                "fixture {idx} token mismatch for {text:?}"
            );
        }
    }
}
