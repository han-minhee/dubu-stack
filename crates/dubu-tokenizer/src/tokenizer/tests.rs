use super::*;
use dubu_core::gguf::GgufValue;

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
fn qwen4_chat_template_emits_reasoning_off_system_turn() {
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
            GgufValue::String("<think>".into()),
            GgufValue::String("</think>".into()),
            GgufValue::String("hi".into()),
        ]),
    );
    kv.insert(
        "tokenizer.chat_template".into(),
        GgufValue::String(
            "{#- Qwen4 Jinja chat template -#}<|im_start|>system\\nReasoning effort is set to {{ effort }}.<|im_end|>\\n"
                .into(),
        ),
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
                role: "developer".into(),
                content: "Be brief.".into(),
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
        "<|im_start|>system\nReasoning effort is set to off.<|im_end|>\n<|im_start|>system\nBe brief.<|im_end|>\n<|im_start|>user\nHi<|im_end|>\n<|im_start|>assistant\n<think></think>"
    );

    let mut plain_kv = BTreeMap::new();
    plain_kv.insert(
        "tokenizer.ggml.model".into(),
        GgufValue::String("gpt2".into()),
    );
    plain_kv.insert(
        "tokenizer.ggml.tokens".into(),
        GgufValue::Array(vec![
            GgufValue::String("<|im_start|>".into()),
            GgufValue::String("<|im_end|>".into()),
            GgufValue::String("<think>".into()),
            GgufValue::String("</think>".into()),
            GgufValue::String("hi".into()),
        ]),
    );
    let plain_tok = Tokenizer::from_gguf(&GgufMetadata {
        version: 3,
        alignment: 32,
        kv: plain_kv,
    })
    .unwrap();
    let plain_prompt = plain_tok.apply_chat_template(
        &[ChatMessage {
            role: "user".into(),
            content: "Hi".into(),
        }],
        true,
    );
    assert_eq!(
        plain_prompt,
        "<|im_start|>user\nHi<|im_end|>\n<|im_start|>assistant\n<think></think>"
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
fn reasoning_on_templates_match_all_five_model_families() {
    let msgs = vec![ChatMessage {
        role: "user".into(),
        content: "2+2?".into(),
    }];

    // Gemma 4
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
            GgufValue::String("<|think|>".into()),
        ]),
    );
    let gemma = Tokenizer::from_gguf(&GgufMetadata {
        version: 3,
        alignment: 32,
        kv,
    })
    .unwrap();
    assert_eq!(gemma.reasoning_open_tag(), None);
    assert_eq!(
        gemma.apply_chat_template_with_reasoning(&msgs, true, true),
        "<|turn>system\n<|think|>\n<turn|>\n<|turn>user\n2+2?<turn|>\n<|turn>model\n"
    );

    // Muse-Glimmer
    let mut kv = BTreeMap::new();
    kv.insert(
        "tokenizer.ggml.model".into(),
        GgufValue::String("gpt2".into()),
    );
    kv.insert(
        "tokenizer.ggml.tokens".into(),
        GgufValue::Array(vec![
            GgufValue::String("<|start|>".into()),
            GgufValue::String("<|message|>".into()),
            GgufValue::String("<|eot|>".into()),
            GgufValue::String("<|eom|>".into()),
        ]),
    );
    let muse = Tokenizer::from_gguf(&GgufMetadata {
        version: 3,
        alignment: 32,
        kv,
    })
    .unwrap();
    assert_eq!(muse.reasoning_open_tag(), None);
    assert_eq!(
        muse.apply_chat_template_with_reasoning(&msgs, true, true),
        "<|start|>system<|message|>You are an open source large language model trained by Meta Superintelligence Labs\n\nKnowledge cutoff: 2026-02-28.\n\nReasoning strength: 512.\n\nValid recipients: self, user<|eot|><|start|>user<|message|>2+2?<|eot|><|start|>assistant"
    );

    // Qwen4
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
            GgufValue::String("<think>".into()),
            GgufValue::String("</think>".into()),
        ]),
    );
    kv.insert(
        "tokenizer.chat_template".into(),
        GgufValue::String("{#- Qwen4 -#}Reasoning effort is set to {{ effort }}.".into()),
    );
    let qwen4 = Tokenizer::from_gguf(&GgufMetadata {
        version: 3,
        alignment: 32,
        kv,
    })
    .unwrap();
    assert_eq!(qwen4.reasoning_open_tag(), Some("<think>"));
    assert_eq!(
        qwen4.apply_chat_template_with_reasoning(&msgs, true, true),
        "<|im_start|>system\nReasoning effort is set to high.<|im_end|>\n<|im_start|>user\n2+2?<|im_end|>\n<|im_start|>assistant\n<think>"
    );

    // NemoChonk
    let mut kv = BTreeMap::new();
    kv.insert(
        "tokenizer.ggml.model".into(),
        GgufValue::String("gpt2".into()),
    );
    kv.insert(
        "tokenizer.ggml.tokens".into(),
        GgufValue::Array(vec![
            GgufValue::String("<s>".into()),
            GgufValue::String("</s>".into()),
            GgufValue::String("[MODEL_SETTINGS]".into()),
            GgufValue::String("[/MODEL_SETTINGS]".into()),
            GgufValue::String("[THINK]".into()),
            GgufValue::String("[/THINK]".into()),
        ]),
    );
    let nemo = Tokenizer::from_gguf(&GgufMetadata {
        version: 3,
        alignment: 32,
        kv,
    })
    .unwrap();
    assert_eq!(nemo.reasoning_open_tag(), None);
    assert_eq!(
        nemo.apply_chat_template_with_reasoning(&msgs, true, true),
        "<s>[MODEL_SETTINGS]{\"reasoning_effort\": \"high\"}[/MODEL_SETTINGS][INST]2+2?[/INST]"
    );

    // DeepSeek V4.1
    let mut kv = BTreeMap::new();
    kv.insert(
        "tokenizer.ggml.model".into(),
        GgufValue::String("gpt2".into()),
    );
    kv.insert(
        "tokenizer.ggml.tokens".into(),
        GgufValue::Array(vec![
            GgufValue::String("<｜begin▁of▁sentence｜>".into()),
            GgufValue::String("<｜end▁of▁sentence｜>".into()),
            GgufValue::String("<｜System｜>".into()),
            GgufValue::String("<｜User｜>".into()),
            GgufValue::String("<｜Assistant｜>".into()),
            GgufValue::String("<think>".into()),
            GgufValue::String("</think>".into()),
        ]),
    );
    let dsv = Tokenizer::from_gguf(&GgufMetadata {
        version: 3,
        alignment: 32,
        kv,
    })
    .unwrap();
    assert_eq!(dsv.reasoning_open_tag(), Some("<think>"));
    assert_eq!(
        dsv.apply_chat_template_with_reasoning(&msgs, true, true),
        "<｜begin▁of▁sentence｜><｜System｜>Reasoning Effort: 75 (range 1-100, the higher the value, the more thorough the reasoning)\n\n<｜User｜>2+2?<｜Assistant｜><think>"
    );
}

#[test]
fn hy4_1_flash_tokenizer_and_chat_template() {
    let dir = std::env::temp_dir().join(format!(
        "dubu-tok-hy4-{}-{}",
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
                "<｜hy_start:opensource｜>": 0,
                "<｜hy_middle:opensource｜>": 1,
                "<｜hy_end:opensource｜>": 2,
                "<｜hy_EOT｜>": 3,
                "<｜reasoning_mode:opensource｜>": 4,
                "H": 5,
                "i": 6,
                "Hi": 7
            },
            "merges": ["H i"]
        },
        "added_tokens": [
            {"id": 0, "content": "<｜hy_start:opensource｜>", "special": true},
            {"id": 1, "content": "<｜hy_middle:opensource｜>", "special": true},
            {"id": 2, "content": "<｜hy_end:opensource｜>", "special": true},
            {"id": 3, "content": "<｜hy_EOT｜>", "special": true},
            {"id": 4, "content": "<｜reasoning_mode:opensource｜>", "special": true},
            {"id": 8, "content": "<think:opensource>", "special": false},
            {"id": 9, "content": "</think:opensource>", "special": false},
            {"id": 10, "content": "<tool_call:opensource>", "special": false},
            {"id": 11, "content": "</tool_call:opensource>", "special": false},
            {"id": 12, "content": "<tool_calls:opensource>", "special": false},
            {"id": 13, "content": "</tool_calls:opensource>", "special": false},
            {"id": 14, "content": "<tool_response:opensource>", "special": false},
            {"id": 15, "content": "</tool_response:opensource>", "special": false}
        ]
    });
    let tok_cfg = serde_json::json!({
        "add_bos_token": false,
        "eos_token": {"content": "<｜hy_end:opensource｜>"}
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

    assert_eq!(tok.eos_token_id, 2);
    assert_eq!(tok.eot_token_id, Some(2));
    assert!(tok.is_stop_token(2));
    assert_eq!(tok.reasoning_open_tag(), Some("<think:opensource>"));
    assert_eq!(
        tok.encode(
            "<｜hy_start:opensource｜><think:opensource></think:opensource><tool_call:opensource>Hi",
            false
        ),
        vec![0, 8, 9, 10, 7]
    );

    let no_think = tok.apply_chat_template_with_reasoning(
        &[ChatMessage {
            role: "user".into(),
            content: "Hi".into(),
        }],
        true,
        false,
    );
    assert_eq!(
        no_think,
        "<｜hy_start:opensource｜>system<｜hy_middle:opensource｜><｜reasoning_mode:opensource｜>reasoning_effort:no_think<｜hy_end:opensource｜><｜hy_start:opensource｜>user<｜hy_middle:opensource｜>Hi<｜hy_end:opensource｜><｜hy_start:opensource｜>assistant<｜hy_middle:opensource｜><think:opensource></think:opensource>"
    );

    let with_sys_and_tools = tok.apply_chat_template_with_reasoning(
        &[
            ChatMessage {
                role: "system".into(),
                content: "Be brief.".into(),
            },
            ChatMessage {
                role: "user".into(),
                content: "Check".into(),
            },
            ChatMessage {
                role: "tool".into(),
                content: "r1".into(),
            },
            ChatMessage {
                role: "tool".into(),
                content: "r2".into(),
            },
        ],
        true,
        true,
    );
    assert_eq!(
        with_sys_and_tools,
        "<｜hy_start:opensource｜>system<｜hy_middle:opensource｜>Be brief.<｜reasoning_mode:opensource｜>reasoning_effort:high<｜hy_end:opensource｜><｜hy_start:opensource｜>user<｜hy_middle:opensource｜>Check<｜hy_end:opensource｜><｜hy_start:opensource｜>tool<｜hy_middle:opensource｜><tool_response:opensource>r1</tool_response:opensource><tool_response:opensource>r2</tool_response:opensource><｜hy_end:opensource｜><｜hy_start:opensource｜>assistant<｜hy_middle:opensource｜><think:opensource>"
    );
}

#[test]
fn streaming_decoder_handles_split_utf8_hangul_cjk_emoji_and_flush() {
    let (byte_enc, _) = build_gpt2_byte_maps();
    let byte_tok = |b: u8| byte_enc[b as usize].to_string();

    // Korean "한글" = [ED 95 9C] [EA B8 80]
    // CJK "中" = [E4 B8 AD]
    // Emoji "😀" = [F0 9F 98 80]
    let mut seq_bytes = Vec::new();
    seq_bytes.extend_from_slice("한글".as_bytes());
    seq_bytes.extend_from_slice("中".as_bytes());
    seq_bytes.extend_from_slice("😀".as_bytes());
    seq_bytes.extend_from_slice(b"!");

    let mut tokens: Vec<String> = vec!["<|im_end|>".into()];
    tokens.extend(seq_bytes.iter().map(|&b| byte_tok(b)));
    // Extra lone leading byte for flush test
    tokens.push(byte_tok(0xE4));

    let mut kv = BTreeMap::new();
    kv.insert(
        "tokenizer.ggml.model".into(),
        GgufValue::String("gpt2".into()),
    );
    kv.insert(
        "tokenizer.ggml.tokens".into(),
        GgufValue::Array(tokens.into_iter().map(GgufValue::String).collect()),
    );
    kv.insert("tokenizer.ggml.eos_token_id".into(), GgufValue::U32(0));
    let tok = Tokenizer::from_gguf(&GgufMetadata {
        version: 3,
        alignment: 32,
        kv,
    })
    .unwrap();

    let mut dec = StreamingDecoder::new(&tok, true);
    let mut combined = String::new();
    // Tokens 1..=14 correspond to seq_bytes (6 + 3 + 4 + 1 = 14 bytes).
    for id in 1u32..=14 {
        let piece = dec.push(id);
        assert!(
            !piece.contains('\u{FFFD}'),
            "token {id} emitted replacement char: {piece:?}"
        );
        combined.push_str(&piece);
    }
    assert_eq!(combined, "한글中😀!");
    assert_eq!(dec.pending_len(), 0);
    assert_eq!(dec.flush(), "");

    // Skipped special token leaves stream clean.
    assert_eq!(dec.push(0), "");

    // Incomplete trailing UTF-8 byte buffers until flush.
    assert_eq!(dec.push(15), "");
    assert_eq!(dec.pending_len(), 1);
    assert_eq!(dec.flush(), "\u{FFFD}");
    assert_eq!(dec.pending_len(), 0);
}

#[test]
fn streaming_decoder_handles_spm_byte_fallback_split_utf8() {
    let mut tokens = vec!["</s>".into(), "A".into()];
    for &b in "한".as_bytes() {
        tokens.push(format!("<0x{b:02X}>"));
    }
    let mut kv = BTreeMap::new();
    kv.insert(
        "tokenizer.ggml.model".into(),
        GgufValue::String("llama".into()),
    );
    kv.insert(
        "tokenizer.ggml.tokens".into(),
        GgufValue::Array(tokens.into_iter().map(GgufValue::String).collect()),
    );
    kv.insert("tokenizer.ggml.eos_token_id".into(), GgufValue::U32(0));
    let tok = Tokenizer::from_gguf(&GgufMetadata {
        version: 3,
        alignment: 32,
        kv,
    })
    .unwrap();

    let mut dec = StreamingDecoder::new(&tok, true);
    assert_eq!(dec.push(1), "A");
    assert_eq!(dec.push(2), "");
    assert_eq!(dec.push(3), "");
    assert_eq!(dec.push(4), "한");
    assert_eq!(dec.flush(), "");
}

#[test]
fn special_token_trie_matches_naive_longest_match_scan() {
    let specials = vec![
        ("<|im_start|>".into(), 10),
        ("<|im".into(), 11),
        ("<｜hy_start:opensource｜>".into(), 12),
        ("<|e|>".into(), 13),
        (String::new(), 99),
    ];
    let mut sorted = specials.clone();
    sorted.sort_by_key(|a| std::cmp::Reverse(a.0.len()));
    let trie = codec::SpecialTokenTrie::from_special_tokens(&sorted);

    let naive = |text: &str| -> Vec<(usize, usize, u32)> {
        let mut out = Vec::new();
        let mut cursor = 0;
        while cursor < text.len() {
            let rest = &text[cursor..];
            if let Some((sym, id)) = sorted
                .iter()
                .find(|(s, _)| !s.is_empty() && rest.starts_with(s.as_str()))
            {
                out.push((cursor, sym.len(), *id));
                cursor += sym.len();
                continue;
            }
            let mut next = text.len();
            for (sym, _) in &sorted {
                if !sym.is_empty()
                    && let Some(pos) = rest.find(sym.as_str())
                {
                    next = next.min(cursor + pos);
                }
            }
            cursor = next;
        }
        out
    };

    let sample = "abc<|im_start|>서울<|im<|im_start|><｜hy_start:opensource｜>x<|e|>";
    let mut trie_hits = Vec::new();
    let mut cursor = 0;
    while let Some((pos, len, id)) = trie.find_next(sample.as_bytes(), cursor) {
        trie_hits.push((pos, len, id));
        cursor = pos + len;
    }
    assert_eq!(trie_hits, naive(sample));
}

#[test]
fn chat_message_deserializes_string_null_and_openai_part_arrays() {
    let s: ChatMessage = serde_json::from_str(r#"{"role":"user","content":"hello"}"#).unwrap();
    assert_eq!(s.content, "hello");

    let n: ChatMessage = serde_json::from_str(r#"{"role":"assistant","content":null}"#).unwrap();
    assert_eq!(n.content, "");

    let arr: ChatMessage = serde_json::from_str(
        r#"{"role":"user","content":[{"type":"text","text":"Hello "},{"type":"image_url","image_url":{"url":"data:image/png;base64,AA=="}},{"type":"input_text","text":"world"}]}"#,
    )
    .unwrap();
    assert_eq!(arr.content, "Hello world");

    let bad = serde_json::from_str::<ChatMessage>(r#"{"role":"user","content":123}"#);
    assert!(bad.is_err());
}

#[test]
fn format_rich_chat_injects_tools_and_granularity_and_format_infill_selects_fim() {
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
            GgufValue::String("<think>".into()),
            GgufValue::String("</think>".into()),
            GgufValue::String("<|fim_prefix|>".into()),
            GgufValue::String("<|fim_suffix|>".into()),
            GgufValue::String("<|fim_middle|>".into()),
        ]),
    );
    kv.insert(
        "tokenizer.chat_template".into(),
        GgufValue::String("{#- Qwen4 -#}Reasoning effort is set to {{ effort }}.".into()),
    );
    let tok = Tokenizer::from_gguf(&GgufMetadata {
        version: 3,
        alignment: 32,
        kv,
    })
    .unwrap();

    let tools = [ToolDefinition {
        name: "fs_read".into(),
        description: "Read a file".into(),
        parameters: serde_json::json!({"type": "object", "properties": {"path": {"type": "string"}}}),
    }];
    let msgs = [
        RichChatMessage::text("user", "Inspect main.rs"),
        RichChatMessage {
            role: "assistant".into(),
            tool_calls: vec![ToolCallMessage {
                id: Some("call_1".into()),
                kind: "function".into(),
                function: ToolCallFunction {
                    name: "fs_read".into(),
                    arguments: r#"{"path":"main.rs"}"#.into(),
                },
            }],
            ..RichChatMessage::default()
        },
        RichChatMessage {
            role: "tool".into(),
            name: Some("fs_read".into()),
            content: vec![ContentPart::Text {
                text: "fn main() {}".into(),
            }],
            ..RichChatMessage::default()
        },
    ];
    let rendered = tok.format_rich_chat(
        &msgs,
        &ChatFormatOptions {
            add_generation_prompt: true,
            reasoning_effort: ReasoningEffort::Medium,
            tools: &tools,
            tool_choice: Some("required"),
            parallel_tool_calls: Some(false),
        },
    );
    assert!(rendered.contains("Reasoning effort is set to medium."));
    assert!(rendered.contains("<tools>"));
    assert!(rendered.contains("fs_read"));
    assert!(rendered.contains("You must call at least one tool"));
    assert!(rendered.contains("Call at most one tool per turn."));
    assert!(rendered.contains("<tool_call>"));
    assert!(rendered.contains("<tool_response>"));

    assert_eq!(
        tok.format_infill("fn add(a: i32, ", ") -> i32 { a + b }"),
        "<|fim_prefix|>fn add(a: i32, <|fim_suffix|>) -> i32 { a + b }<|fim_middle|>"
    );

    // DeepSeek FIM token selection
    let mut ds_kv = BTreeMap::new();
    ds_kv.insert(
        "tokenizer.ggml.model".into(),
        GgufValue::String("gpt2".into()),
    );
    ds_kv.insert(
        "tokenizer.ggml.tokens".into(),
        GgufValue::Array(vec![
            GgufValue::String("<｜fim▁begin｜>".into()),
            GgufValue::String("<｜fim▁hole｜>".into()),
            GgufValue::String("<｜fim▁end｜>".into()),
        ]),
    );
    let ds_tok = Tokenizer::from_gguf(&GgufMetadata {
        version: 3,
        alignment: 32,
        kv: ds_kv,
    })
    .unwrap();
    assert_eq!(
        ds_tok.format_infill("let x = ", ";"),
        "<｜fim▁begin｜>let x = <｜fim▁hole｜>;<｜fim▁end｜>"
    );
}

#[test]
fn ling3_chat_template_reasoning_tools_and_eos() {
    let mut kv = BTreeMap::new();
    kv.insert(
        "tokenizer.ggml.model".into(),
        GgufValue::String("gpt2".into()),
    );
    kv.insert(
        "tokenizer.ggml.tokens".into(),
        GgufValue::Array(vec![
            GgufValue::String("<|startoftext|>".into()),
            GgufValue::String("<|endoftext|>".into()),
            GgufValue::String("<|role_end|>".into()),
            GgufValue::String("<role>SYSTEM</role>".into()),
            GgufValue::String("<role>HUMAN</role>".into()),
            GgufValue::String("<role>ASSISTANT</role>".into()),
            GgufValue::String("<role>OBSERVATION</role>".into()),
            GgufValue::String("<think>".into()),
            GgufValue::String("</think>".into()),
        ]),
    );
    let tok = Tokenizer::from_gguf(&GgufMetadata {
        version: 3,
        alignment: 32,
        kv,
    })
    .unwrap();
    assert_eq!(tok.reasoning_open_tag(), Some("<think>"));
    assert_eq!(tok.eos_token_id, 2);

    let tools = [ToolDefinition {
        name: "get_weather".into(),
        description: "Get city weather".into(),
        parameters: serde_json::json!({"type": "object", "properties": {"city": {"type": "string"}}}),
    }];
    let msgs = [
        RichChatMessage::text("user", "Weather in Seoul?"),
        RichChatMessage {
            role: "assistant".into(),
            tool_calls: vec![ToolCallMessage {
                id: Some("call_1".into()),
                kind: "function".into(),
                function: ToolCallFunction {
                    name: "get_weather".into(),
                    arguments: r#"{"city":"Seoul"}"#.into(),
                },
            }],
            ..RichChatMessage::default()
        },
        RichChatMessage {
            role: "tool".into(),
            name: Some("get_weather".into()),
            content: vec![ContentPart::Text {
                text: "Sunny 22C".into(),
            }],
            ..RichChatMessage::default()
        },
    ];

    let on = tok.format_rich_chat(
        &msgs,
        &ChatFormatOptions {
            add_generation_prompt: true,
            reasoning_effort: ReasoningEffort::High,
            tools: &tools,
            tool_choice: None,
            parallel_tool_calls: None,
        },
    );
    assert!(on.starts_with("<role>SYSTEM</role>"));
    assert!(on.contains("detailed thinking on<|role_end|>"));
    assert!(on.contains("<role>HUMAN</role>Weather in Seoul?<|role_end|>"));
    assert!(on.contains("<tool_call>get_weather\n<arg_key>city</arg_key>\n<arg_value>Seoul</arg_value>\n</tool_call>"));
    assert!(on.contains(
        "<role>OBSERVATION</role>\n<tool_response>\nSunny 22C\n</tool_response><|role_end|>"
    ));
    assert!(on.ends_with("<role>ASSISTANT</role>\n<think>"));

    let off = tok.format_rich_chat(
        &[RichChatMessage::text("user", "hi")],
        &ChatFormatOptions {
            add_generation_prompt: true,
            reasoning_effort: ReasoningEffort::Off,
            tools: &[],
            tool_choice: None,
            parallel_tool_calls: None,
        },
    );
    assert!(off.contains("detailed thinking off<|role_end|>"));
    assert!(off.ends_with("<role>ASSISTANT</role>\n<think></think>"));
}

#[test]
fn ling3_control_tokens_registered_from_hf_and_serializable() {
    let tokens = vec![
        "a".to_owned(),
        "<".to_owned(),
        "think".to_owned(),
        ">".to_owned(),
        "<think>".to_owned(),
        "</think>".to_owned(),
        "<tool_call>".to_owned(),
        "</tool_call>".to_owned(),
        "<arg_key>".to_owned(),
        "</arg_key>".to_owned(),
        "<arg_value>".to_owned(),
        "</arg_value>".to_owned(),
        "<tool_response>".to_owned(),
        "</tool_response>".to_owned(),
    ];
    let snap = SerializableTokenizer {
        kind: TokenizerKind::ByteLevelBpe,
        tokens,
        merges: Vec::new(),
        scores: Vec::new(),
        special_tokens: Vec::new(),
        bos_token_id: None,
        eos_token_id: 0,
        eot_token_id: None,
        add_bos_token: false,
        chat_template: None,
    };
    let tok = Tokenizer::from_serializable(snap);
    assert_eq!(tok.encode("<think>", false), vec![4]);
    assert_eq!(tok.encode("</think>", false), vec![5]);
    assert_eq!(tok.encode("<tool_call>", false), vec![6]);
    assert_eq!(tok.encode("</tool_call>", false), vec![7]);
    assert_eq!(
        tok.encode("<think></think><tool_call></tool_call>", false),
        vec![4, 5, 6, 7]
    );

    let tmp_dir = std::env::temp_dir().join(format!(
        "dubu-ling3-tok-test-{}-{}",
        std::process::id(),
        std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .unwrap()
            .as_nanos()
    ));
    std::fs::create_dir_all(&tmp_dir).unwrap();
    let tok_json = serde_json::json!({
        "model": {
            "type": "BPE",
            "vocab": { "a": 0, "<": 1, "think": 2, ">": 3 },
            "merges": []
        },
        "added_tokens": [
            { "id": 4, "content": "<think>", "special": false },
            { "id": 5, "content": "</think>", "special": false },
            { "id": 6, "content": "<tool_call>", "special": false },
            { "id": 7, "content": "</tool_call>", "special": false }
        ]
    });
    std::fs::write(
        tmp_dir.join("tokenizer.json"),
        serde_json::to_vec(&tok_json).unwrap(),
    )
    .unwrap();
    let hf_tok = Tokenizer::from_hf_dir(&tmp_dir).unwrap();
    let _ = std::fs::remove_dir_all(&tmp_dir);
    assert_eq!(hf_tok.encode("<think>", false), vec![4]);
    assert_eq!(hf_tok.encode("</think>", false), vec![5]);
    assert_eq!(hf_tok.encode("<tool_call>", false), vec![6]);
    assert_eq!(hf_tok.encode("</tool_call>", false), vec![7]);
    assert_eq!(
        hf_tok.encode("<think></think><tool_call></tool_call>", false),
        vec![4, 5, 6, 7]
    );
}

#[test]
fn control_families_keep_qwen3_reasoning_and_tool_tokens_out_of_special() {
    let qwen_tokens = vec![
        "<|im_start|>".to_owned(),
        "<|im_end|>".to_owned(),
        "<think>".to_owned(),
        "</think>".to_owned(),
        "<tool_call>".to_owned(),
        "</tool_call>".to_owned(),
        "hi".to_owned(),
    ];
    let qwen_template = "{#- Qwen3 chat template with enable_thinking toggle -#}{% if enable_thinking %}...{% endif %}";

    let mut kv = BTreeMap::new();
    kv.insert(
        "tokenizer.ggml.model".into(),
        GgufValue::String("gpt2".into()),
    );
    kv.insert(
        "tokenizer.ggml.tokens".into(),
        GgufValue::Array(qwen_tokens.iter().cloned().map(GgufValue::String).collect()),
    );
    kv.insert(
        "tokenizer.chat_template".into(),
        GgufValue::String(qwen_template.into()),
    );
    let gguf_tok = Tokenizer::from_gguf(&GgufMetadata {
        version: 3,
        alignment: 32,
        kv,
    })
    .unwrap();
    let is_qwen_control = |tok: &Tokenizer| {
        tok.special_tokens.iter().any(|(t, _)| {
            matches!(
                t.as_str(),
                "<think>" | "</think>" | "<tool_call>" | "</tool_call>"
            )
        })
    };
    assert!(!is_qwen_control(&gguf_tok));
    assert!(
        gguf_tok
            .special_tokens
            .iter()
            .any(|(t, _)| t == "<|im_start|>")
    );

    let snap = SerializableTokenizer {
        kind: TokenizerKind::ByteLevelBpe,
        tokens: qwen_tokens.clone(),
        merges: Vec::new(),
        scores: Vec::new(),
        special_tokens: vec![("<|im_start|>".to_owned(), 0)],
        bos_token_id: None,
        eos_token_id: 1,
        eot_token_id: None,
        add_bos_token: false,
        chat_template: Some(qwen_template.to_owned()),
    };
    let snap_tok = Tokenizer::from_serializable(snap);
    assert!(!is_qwen_control(&snap_tok));

    let dir = std::env::temp_dir().join(format!(
        "dubu-tok-qwen3-{}-{}",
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
            "vocab": { "<|im_start|>": 0, "<|im_end|>": 1, "hi": 2 },
            "merges": []
        },
        "added_tokens": [
            { "id": 0, "content": "<|im_start|>", "special": true },
            { "id": 1, "content": "<|im_end|>", "special": true },
            { "id": 3, "content": "<think>", "special": false },
            { "id": 4, "content": "</think>", "special": false },
            { "id": 5, "content": "<tool_call>", "special": false },
            { "id": 6, "content": "</tool_call>", "special": false }
        ]
    });
    let tok_cfg = serde_json::json!({
        "chat_template": qwen_template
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
    let hf_tok = Tokenizer::from_hf_dir(&dir).unwrap();
    let _ = std::fs::remove_dir_all(&dir);
    assert!(!is_qwen_control(&hf_tok));
    assert!(
        hf_tok
            .special_tokens
            .iter()
            .any(|(t, _)| t == "<|im_start|>")
    );
}

#[test]
fn qwen3_chat_template_reasoning_tag_and_prefill() {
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
            GgufValue::String("<think>".into()),
            GgufValue::String("</think>".into()),
        ]),
    );
    kv.insert(
        "tokenizer.chat_template".into(),
        GgufValue::String("{#- Qwen3 enable_thinking -#}".into()),
    );
    let tok = Tokenizer::from_gguf(&GgufMetadata {
        version: 3,
        alignment: 32,
        kv,
    })
    .unwrap();
    assert_eq!(tok.reasoning_open_tag(), Some("<think>"));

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
            content: "Bye".into(),
        },
    ];
    assert_eq!(
        tok.apply_chat_template(&msgs, true),
        "<|im_start|>user\nHi<|im_end|>\n<|im_start|>assistant\nHello!<|im_end|>\n<|im_start|>user\nBye<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\n"
    );
    assert_eq!(
        tok.apply_chat_template_with_reasoning(&msgs, true, true),
        "<|im_start|>user\nHi<|im_end|>\n<|im_start|>assistant\nHello!<|im_end|>\n<|im_start|>user\nBye<|im_end|>\n<|im_start|>assistant\n<think>"
    );
    // Ensure <think> and </think> remain atomically encoded as single token IDs
    // even when excluded from special_tokens for Qwen3.
    let think_id = tok.token_to_id["<think>"];
    let end_think_id = tok.token_to_id["</think>"];
    let no_think_ids = tok.encode(&tok.apply_chat_template(&msgs, true), false);
    assert!(
        no_think_ids.contains(&think_id),
        "encoded Qwen3 prompt must emit atomic <think> id {think_id}: {no_think_ids:?}"
    );
    assert!(
        no_think_ids.contains(&end_think_id),
        "encoded Qwen3 prompt must emit atomic </think> id {end_think_id}: {no_think_ids:?}"
    );
    let think_ids = tok.encode(
        &tok.apply_chat_template_with_reasoning(&msgs, true, true),
        false,
    );
    assert_eq!(
        think_ids.last().copied(),
        Some(think_id),
        "reasoning-on Qwen3 prompt must end with atomic <think> id {think_id}: {think_ids:?}"
    );
}

#[test]
fn decode_preserving_reasoning_matches_streaming_decoder() {
    let mut kv = BTreeMap::new();
    kv.insert(
        "tokenizer.ggml.model".into(),
        GgufValue::String("gpt2".into()),
    );
    kv.insert(
        "tokenizer.ggml.tokens".into(),
        GgufValue::Array(vec![
            GgufValue::String("<｜begin▁of▁sentence｜>".into()),
            GgufValue::String("<｜end▁of▁sentence｜>".into()),
            GgufValue::String("<think>".into()),
            GgufValue::String("</think>".into()),
            GgufValue::String("H".into()),
            GgufValue::String("i".into()),
            GgufValue::String("Hi".into()),
        ]),
    );
    kv.insert(
        "tokenizer.ggml.merges".into(),
        GgufValue::Array(vec![GgufValue::String("H i".into())]),
    );
    kv.insert("tokenizer.ggml.eos_token_id".into(), GgufValue::U32(0));
    let tok = Tokenizer::from_gguf(&GgufMetadata {
        version: 3,
        alignment: 32,
        kv,
    })
    .unwrap();

    let ids = [0u32, 2, 4, 3, 0, 1];
    assert_eq!(tok.decode(&ids, true), "H");
    assert_eq!(
        tok.decode(&ids, false),
        "<｜begin▁of▁sentence｜><think>H</think><｜begin▁of▁sentence｜><｜end▁of▁sentence｜>"
    );
    let preserved = tok.decode_preserving_reasoning(&ids);
    assert_eq!(preserved, "<think>H</think>");

    let mut stream = StreamingDecoder::new(&tok, true);
    let streamed = stream.push_batch(&ids);
    assert_eq!(streamed, preserved);
    assert_eq!(stream.flush(), "");
}
