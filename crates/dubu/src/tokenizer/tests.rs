use super::*;
use crate::gguf::GgufValue;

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
