use std::collections::BTreeMap;
use std::fs;
use std::path::PathBuf;
use std::sync::atomic::{AtomicU64, Ordering};
use std::time::{Duration, Instant};

use dubu::tooling::gguf::{GgufMetadata, GgufValue};
use dubu::tooling::tokenizer::Tokenizer;

static SEQ: AtomicU64 = AtomicU64::new(0);

struct TempDir(PathBuf);

impl TempDir {
    fn new(tag: &str) -> Self {
        let id = SEQ.fetch_add(1, Ordering::Relaxed);
        let dir = std::env::temp_dir().join(format!(
            "dubu_tok_chaos_{tag}_{}_{}",
            std::process::id(),
            id
        ));
        fs::create_dir_all(&dir).unwrap();
        Self(dir)
    }
}

impl Drop for TempDir {
    fn drop(&mut self) {
        let _ = fs::remove_dir_all(&self.0);
    }
}

#[test]
fn hf_tokenizer_rejects_huge_vocab_id_without_oom() {
    let dir = TempDir::new("huge_id");
    let tok_json = serde_json::json!({
        "model": {
            "type": "BPE",
            "vocab": {
                "a": 10_000_000_000u64
            },
            "merges": []
        }
    });
    fs::write(dir.0.join("tokenizer.json"), tok_json.to_string()).unwrap();
    assert!(Tokenizer::from_hf_dir(&dir.0).is_err());
}

#[test]
fn long_repeated_run_encodes_quickly_without_quadratic_stall() {
    let mut kv = BTreeMap::new();
    kv.insert(
        "tokenizer.ggml.model".into(),
        GgufValue::String("gpt2".into()),
    );
    kv.insert(
        "tokenizer.ggml.tokens".into(),
        GgufValue::Array(vec![
            GgufValue::String("<bos>".into()),
            GgufValue::String("<eos>".into()),
            GgufValue::String("a".into()),
            GgufValue::String("aa".into()),
            GgufValue::String("aaaa".into()),
            GgufValue::String("aaaaaaaa".into()),
        ]),
    );
    kv.insert(
        "tokenizer.ggml.merges".into(),
        GgufValue::Array(vec![
            GgufValue::String("a a".into()),
            GgufValue::String("aa aa".into()),
            GgufValue::String("aaaa aaaa".into()),
        ]),
    );
    let meta = GgufMetadata {
        version: 3,
        alignment: 32,
        kv,
    };
    let tok = Tokenizer::from_gguf(&meta).unwrap();

    let payload = "a".repeat(32_768);
    let t0 = Instant::now();
    let ids = tok.encode(&payload, false);
    assert!(
        t0.elapsed() < Duration::from_secs(2),
        "BPE took {:?}",
        t0.elapsed()
    );
    assert_eq!(ids.len(), 32_768 / 8);
    assert!(ids.iter().all(|&id| id == 5));

    // Also test SentencePiece path (merges and score-based).
    let mut kv_spm = BTreeMap::new();
    kv_spm.insert(
        "tokenizer.ggml.model".into(),
        GgufValue::String("gemma4".into()),
    );
    kv_spm.insert(
        "tokenizer.ggml.tokens".into(),
        GgufValue::Array(vec![
            GgufValue::String("<bos>".into()),
            GgufValue::String("<eos>".into()),
            GgufValue::String("a".into()),
            GgufValue::String("aa".into()),
            GgufValue::String("aaaa".into()),
        ]),
    );
    kv_spm.insert(
        "tokenizer.ggml.scores".into(),
        GgufValue::Array(vec![
            GgufValue::F32(0.0),
            GgufValue::F32(0.0),
            GgufValue::F32(1.0),
            GgufValue::F32(2.0),
            GgufValue::F32(3.0),
        ]),
    );
    let tok_spm = Tokenizer::from_gguf(&GgufMetadata {
        version: 3,
        alignment: 32,
        kv: kv_spm,
    })
    .unwrap();
    let t1 = Instant::now();
    let spm_ids = tok_spm.encode(&payload, false);
    assert!(
        t1.elapsed() < Duration::from_secs(2),
        "SPM took {:?}",
        t1.elapsed()
    );
    assert_eq!(spm_ids.len(), 32_768 / 4);
}

#[test]
fn byte_bpe_fallback_does_not_double_encode_space() {
    let mut kv = BTreeMap::new();
    kv.insert(
        "tokenizer.ggml.model".into(),
        GgufValue::String("gpt2".into()),
    );
    kv.insert(
        "tokenizer.ggml.tokens".into(),
        GgufValue::Array(vec![
            GgufValue::String("<eos>".into()),
            GgufValue::String("\u{0120}".into()), // byte 0x20 -> Ġ
            GgufValue::String("x".into()),
        ]),
    );
    let tok = Tokenizer::from_gguf(&GgufMetadata {
        version: 3,
        alignment: 32,
        kv,
    })
    .unwrap();
    let ids = tok.encode(" x", false);
    assert_eq!(ids, vec![1, 2]);
}
