use super::*;
use std::sync::Arc;

fn byte_vocab() -> Arc<VocabMaskIndex> {
    // Tokens 0..=127 map to single ASCII bytes, 128 = EOS, 129 = `{"name":"`, 130 = `</tool_call>`.
    let mut tok_bytes: Vec<Vec<u8>> = (0u8..128).map(|b| vec![b]).collect();
    tok_bytes.push(Vec::new()); // 128: EOS
    tok_bytes.push(b"{\"name\":\"".to_vec()); // 129
    tok_bytes.push(b"</tool_call>".to_vec()); // 130
    tok_bytes.push(b"<tool_call>".to_vec()); // 131
    Arc::new(VocabMaskIndex::from_token_bytes(tok_bytes, &[128]))
}

#[test]
fn json_schema_strict_enforces_required_and_jump_forward() {
    let vocab = byte_vocab();
    let schema = serde_json::json!({
        "type": "object",
        "properties": {
            "name": { "type": "string" },
            "count": { "type": "integer" }
        },
        "required": ["name", "count"],
        "additionalProperties": false
    });
    let mut session = GrammarSession::new(
        &GrammarSpec::JsonSchema {
            schema,
            strict: true,
        },
        Arc::clone(&vocab),
        vec![128],
    )
    .unwrap();

    // Jump-forward immediately proposes token 129 (`{"name":"`) in one shot!
    let ff = session.fast_forward_tokens();
    assert_eq!(ff, vec![129]);
    for tok in ff {
        session.accept_token(tok).unwrap();
    }

    // Disallows EOS while inside string.
    let mut logits = vec![0.0f32; 132];
    session.apply_mask(&mut logits).unwrap();
    assert!(logits[128].is_infinite() && logits[128].is_sign_negative());
    assert!(logits[b'a' as usize].is_finite());

    for &b in b"ok\"" {
        session.accept_token(b as u32).unwrap();
    }
    let ff2 = session.fast_forward_tokens();
    let ff2_str: String = ff2
        .iter()
        .flat_map(|&id| vocab.token_bytes[id as usize].iter().copied())
        .map(|b| b as char)
        .collect();
    assert_eq!(ff2_str, ",\"count\":");
    for tok in ff2 {
        session.accept_token(tok).unwrap();
    }

    // Rejects decimal point on integer field.
    let mut logits_num = vec![0.0f32; 132];
    session.apply_mask(&mut logits_num).unwrap();
    assert!(logits_num[b'.' as usize].is_infinite());
    assert!(logits_num[b'4' as usize].is_finite());

    session.accept_token(b'4' as u32).unwrap();
    session.accept_token(b'2' as u32).unwrap();
    session.accept_token(b'}' as u32).unwrap();
    assert!(session.is_accepting());

    let mut logits_end = vec![0.0f32; 132];
    session.apply_mask(&mut logits_end).unwrap();
    assert!(logits_end[128].is_finite());
}

#[test]
fn regex_grammar_validates_prefix_and_jump_forward() {
    let vocab = byte_vocab();
    let mut session = GrammarSession::new(
        &GrammarSpec::Regex("id-[0-9]{2,3}".into()),
        vocab,
        vec![128],
    )
    .unwrap();

    let ff = session.fast_forward_tokens();
    assert_eq!(ff, vec![b'i' as u32, b'd' as u32, b'-' as u32]);
    for tok in ff {
        session.accept_token(tok).unwrap();
    }
    assert!(!session.is_accepting());

    let mut logits = vec![0.0f32; 132];
    session.apply_mask(&mut logits).unwrap();
    assert!(logits[b'7' as usize].is_finite());
    assert!(logits[b'x' as usize].is_infinite());

    session.accept_token(b'7' as u32).unwrap();
    session.accept_token(b'8' as u32).unwrap();
    assert!(session.is_accepting());
    assert!(session.accept_token(b'a' as u32).is_err());
}

#[test]
fn structural_tag_ignores_think_and_constrains_tool_call() {
    let vocab = byte_vocab();
    let spec = GrammarSpec::StructuralTag {
        structures: vec![StructuralTagRule {
            begin: "<tool_call>".into(),
            schema: serde_json::json!({
                "type": "object",
                "properties": { "name": { "type": "string" } },
                "required": ["name"],
                "additionalProperties": false
            }),
            end: "</tool_call>".into(),
            strict: true,
        }],
        triggers: vec!["<tool_call>".into()],
    };
    let mut session = GrammarSession::new(&spec, Arc::clone(&vocab), vec![128]).unwrap();

    // Unconstrained prose and <think>...</think> leave triggers inert inside reasoning.
    assert!(session.is_unconstrained());
    for &b in b"<think><tool_call>not json</think>hello " {
        session.accept_token(b as u32).unwrap();
        assert!(session.is_unconstrained());
    }

    // Real tool call trigger activates JSON Schema constraint + jump-forward.
    session.accept_token(131).unwrap(); // `<tool_call>`
    assert!(!session.is_unconstrained());
    let ff = session.fast_forward_tokens();
    assert_eq!(ff, vec![129]); // `{"name":"`
    for tok in ff {
        session.accept_token(tok).unwrap();
    }
    for &b in b"fn\"}" {
        session.accept_token(b as u32).unwrap();
    }
    // End tag jump-forwards cleanly in one token (130) and returns to unconstrained prose.
    let end_ff = session.fast_forward_tokens();
    assert_eq!(end_ff, vec![130]);
    session.accept_token(130).unwrap();
    assert!(session.is_unconstrained());
    assert!(session.is_accepting());
}

#[test]
fn json_schema_supports_refs_enums_unions_and_escapes() {
    let vocab = byte_vocab();
    let schema = serde_json::json!({
        "$defs": {
            "mode": { "enum": ["fast", "safe"] }
        },
        "type": "object",
        "properties": {
            "mode": { "$ref": "#/$defs/mode" },
            "note": { "type": ["string", "null"] }
        },
        "required": ["mode"]
    });
    let mut session = GrammarSession::new(
        &GrammarSpec::JsonSchema {
            schema,
            strict: false,
        },
        vocab,
        vec![128],
    )
    .unwrap();
    for &b in br#"{"mode":"fast","note":"hi\n\"world\""}"# {
        session.accept_token(b as u32).unwrap();
    }
    assert!(session.is_accepting());
}
