use std::collections::BTreeMap;
use std::fs::{self, OpenOptions};
use std::io::{Seek, SeekFrom, Write};

use dubu::tooling::core::WorkloadClass;
use dubu::tooling::gguf::{GgmlType, GgufFile, GgufMetadata, GgufValue, GgufWriter};
use dubu::tooling::kernels::{BackendPreference, Device};
use dubu::tooling::kv::{
    KV_MANIFEST_FILENAME, KV_STORE_FILENAME, KvCacheConfig, KvDType, KvManifest, KvPersistOptions,
    KvSsdSpillOptions, PagedKvCache,
};
use dubu::tooling::models::arch::gemma4::load_gemma4_weights;
use dubu::tooling::models::{FrontierConfig, LoadOptions, ModelArch, ModelConfig};
use dubu::tooling::quant::build_model_budget_plan;
use dubu::tooling::tokenizer::{ChatMessage, StreamingDecoder, Tokenizer, TokenizerError};

const HY_START: &str = "<\u{FF5C}hy_start:opensource\u{FF5C}>";
const HY_MID: &str = "<\u{FF5C}hy_middle:opensource\u{FF5C}>";
const HY_END: &str = "<\u{FF5C}hy_end:opensource\u{FF5C}>";
const HY_EOT: &str = "<\u{FF5C}hy_EOT\u{FF5C}>";
const HY_RMODE: &str = "<\u{FF5C}reasoning_mode:opensource\u{FF5C}>";

fn tokenizer_from_tokens_typed(
    model: &str,
    tokens: &[&str],
    eos: Option<u32>,
    eot: Option<u32>,
    token_types: Option<&[u32]>,
    chat_template: Option<&str>,
) -> Tokenizer {
    let mut kv = BTreeMap::new();
    kv.insert(
        "tokenizer.ggml.model".into(),
        GgufValue::String(model.to_owned()),
    );
    kv.insert(
        "tokenizer.ggml.tokens".into(),
        GgufValue::Array(
            tokens
                .iter()
                .map(|s| GgufValue::String((*s).to_owned()))
                .collect(),
        ),
    );
    if let Some(id) = eos {
        kv.insert("tokenizer.ggml.eos_token_id".into(), GgufValue::U32(id));
    }
    if let Some(id) = eot {
        kv.insert("tokenizer.ggml.eot_token_id".into(), GgufValue::U32(id));
    }
    if let Some(types) = token_types {
        kv.insert(
            "tokenizer.ggml.token_type".into(),
            GgufValue::Array(types.iter().map(|&t| GgufValue::U32(t)).collect()),
        );
    }
    if let Some(template) = chat_template {
        kv.insert(
            "tokenizer.chat_template".into(),
            GgufValue::String(template.to_owned()),
        );
    }
    Tokenizer::from_gguf(&GgufMetadata {
        version: 3,
        alignment: 32,
        kv,
    })
    .unwrap()
}

fn has_special(tok: &Tokenizer, marker: &str) -> bool {
    tok.special_tokens.iter().any(|(s, _)| s == marker)
}

fn chat(role: &str, content: &str) -> ChatMessage {
    ChatMessage {
        role: role.to_owned(),
        content: content.to_owned(),
    }
}

fn f32_bytes(values: &[f32]) -> Vec<u8> {
    values.iter().flat_map(|v| v.to_le_bytes()).collect()
}

#[test]
fn tokenizer_hf_vocab_id_cap_rejects_oversized_ids() {
    let dir = tempfile::tempdir().unwrap();

    let vocab_json = serde_json::json!({
        "model": {
            "type": "BPE",
            "vocab": { "a": 16_000_001 },
            "merges": []
        }
    });
    fs::write(
        dir.path().join("tokenizer.json"),
        serde_json::to_vec(&vocab_json).unwrap(),
    )
    .unwrap();
    let err = Tokenizer::from_hf_dir(dir.path()).unwrap_err();
    assert!(
        matches!(err, TokenizerError::Invalid(ref msg) if msg.contains("vocab id 16000001")),
        "expected oversized vocab id rejection, got {err:?}"
    );

    let added_json = serde_json::json!({
        "model": {
            "type": "BPE",
            "vocab": { "a": 0 },
            "merges": []
        },
        "added_tokens": [
            { "id": 16_000_001, "content": "<bad>", "special": true }
        ]
    });
    fs::write(
        dir.path().join("tokenizer.json"),
        serde_json::to_vec(&added_json).unwrap(),
    )
    .unwrap();
    let err = Tokenizer::from_hf_dir(dir.path()).unwrap_err();
    assert!(
        matches!(err, TokenizerError::Invalid(ref msg) if msg.contains("added token id 16000001")),
        "expected oversized added token id rejection, got {err:?}"
    );
}

#[test]
fn tokenizer_snapshot_roundtrip_family_controls() {
    let hy_tokens = [
        HY_START,
        HY_MID,
        HY_END,
        "<\u{FF5C}hy_pad:opensource\u{FF5C}>",
        HY_EOT,
        HY_RMODE,
        "<think:opensource>",
        "</think:opensource>",
        "<tool_call:opensource>",
        "</tool_call:opensource>",
        "<tool_calls:opensource>",
        "</tool_calls:opensource>",
        "<tool_response:opensource>",
        "</tool_response:opensource>",
        "<arg_key:opensource>",
        "</arg_key:opensource>",
        "<arg_value:opensource>",
        "</arg_value:opensource>",
        "H",
        "i",
        "Hi",
    ];
    let hy = tokenizer_from_tokens_typed(
        "gpt2",
        &hy_tokens,
        Some(2),
        Some(4),
        None,
        Some("{# hy4 #}<｜hy_start:opensource｜>"),
    );

    let ling_tokens = [
        "<|startoftext|>",
        "<|endoftext|>",
        "<|role_end|>",
        "<role>",
        "</role>",
        "<tool_call>",
        "</tool_call>",
        "<tool_response>",
        "</tool_response>",
        "<arg_key>",
        "</arg_key>",
        "<arg_value>",
        "</arg_value>",
        "<think>",
        "</think>",
        "H",
        "i",
        "Hi",
    ];
    let ling = tokenizer_from_tokens_typed(
        "gpt2",
        &ling_tokens,
        Some(2),
        Some(1),
        None,
        Some("Bailing V3 {# ling3 #}<|role_end|>"),
    );

    let cases: [(&Tokenizer, &[&str]); 2] = [
        (
            &hy,
            &[
                "<think:opensource>",
                "</think:opensource>",
                "<arg_key:opensource>",
                "<｜hy_start:opensource｜><arg_key:opensource>",
            ],
        ),
        (
            &ling,
            &["<think>", "</think>", "<arg_key>", "<|role_end|><arg_key>"],
        ),
    ];

    for (orig, probes) in cases {
        let snapshot = orig.to_serializable();
        let round = Tokenizer::from_serializable(snapshot);
        assert_eq!(round.kind, orig.kind);
        assert_eq!(round.tokens, orig.tokens);
        assert_eq!(round.merges, orig.merges);
        assert_eq!(round.scores, orig.scores);
        assert_eq!(round.special_tokens, orig.special_tokens);
        assert_eq!(round.bos_token_id, orig.bos_token_id);
        assert_eq!(round.eos_token_id, orig.eos_token_id);
        assert_eq!(round.eot_token_id, orig.eot_token_id);
        assert_eq!(round.add_bos_token, orig.add_bos_token);
        assert_eq!(round.chat_template, orig.chat_template);

        for probe in probes {
            assert_eq!(orig.encode(probe, false), round.encode(probe, false));
            let ids = orig.encode(probe, false);
            assert_eq!(orig.decode(&ids, false), *probe);
            assert_eq!(round.decode(&ids, false), *probe);
        }

        let msgs = [chat("user", "Hi")];
        assert_eq!(
            orig.apply_chat_template(&msgs, true),
            round.apply_chat_template(&msgs, true)
        );
        assert_eq!(
            orig.apply_chat_template_with_reasoning(&msgs, true, true),
            round.apply_chat_template_with_reasoning(&msgs, true, true)
        );
    }
}

#[test]
fn tokenizer_family_precedence_ambiguous_markers() {
    // MiniMax M3 wins over Gemma4 when both markers are present.
    let minimax_gemma = tokenizer_from_tokens_typed(
        "gpt2",
        &[
            "]~!b[",
            "]~b]",
            "[e~[",
            "<|turn>",
            "<turn|>",
            "<|channel>",
            "<channel|>",
        ],
        None,
        None,
        None,
        None,
    );
    assert_eq!(minimax_gemma.reasoning_open_tag(), None);
    assert_eq!(
        minimax_gemma.apply_chat_template(&[chat("user", "Hi")], true),
        "]~!b[]~b]user\nHi[e~[\n]~b]ai\n</mm:think>"
    );

    // Hy4 wins over Ling3 and DeepSeek V4.1 markers in template detection and control-family
    // token classification.
    let ambiguous_hy = tokenizer_from_tokens_typed(
        "gpt2",
        &[
            HY_START,
            HY_END,
            HY_EOT,
            "<think:opensource>",
            "<arg_key:opensource>",
            "<role>",
            "</role>",
            "<arg_key>",
            "<think>",
            "<|role_end|>",
            "<｜begin▁of▁sentence｜>",
            "<｜end▁of▁sentence｜>",
            "<｜User｜>",
            "<｜Assistant｜>",
        ],
        None,
        None,
        None,
        None,
    );
    assert_eq!(
        ambiguous_hy.reasoning_open_tag(),
        Some("<think:opensource>")
    );
    assert!(
        ambiguous_hy
            .apply_chat_template(&[chat("user", "Hi")], true)
            .starts_with(HY_START)
    );
    for marker in [
        HY_START,
        HY_END,
        "<think:opensource>",
        "<arg_key:opensource>",
    ] {
        assert!(has_special(&ambiguous_hy, marker), "missing {marker:?}");
    }
    for marker in [
        "<role>",
        "</role>",
        "<arg_key>",
        "<think>",
        "<｜begin▁of▁sentence｜>",
        "<｜end▁of▁sentence｜>",
        "<｜User｜>",
        "<｜Assistant｜>",
    ] {
        assert!(!has_special(&ambiguous_hy, marker), "unexpected {marker:?}");
    }

    // Ling3 wins over DeepSeek V4.1 when both marker sets are present without Hy4.
    let ambiguous_ling = tokenizer_from_tokens_typed(
        "gpt2",
        &[
            "<role>",
            "</role>",
            "<arg_key>",
            "<think>",
            "<|role_end|>",
            "<｜begin▁of▁sentence｜>",
            "<｜end▁of▁sentence｜>",
            "<｜User｜>",
            "<｜Assistant｜>",
        ],
        None,
        None,
        None,
        None,
    );
    assert_eq!(ambiguous_ling.reasoning_open_tag(), Some("<think>"));
    let rendered = ambiguous_ling.apply_chat_template(&[chat("user", "Hi")], true);
    assert!(
        rendered.starts_with("<role>SYSTEM</role>"),
        "expected Ling3 template, got {rendered}"
    );
    assert!(has_special(&ambiguous_ling, "<arg_key>"));
    for marker in [
        "<｜begin▁of▁sentence｜>",
        "<｜end▁of▁sentence｜>",
        "<｜User｜>",
        "<｜Assistant｜>",
    ] {
        assert!(
            !has_special(&ambiguous_ling, marker),
            "unexpected {marker:?}"
        );
    }
}

#[test]
fn tokenizer_reasoning_delimiter_decode_streaming_parity() {
    // Gemma4: reasoning delimiter tokens are <|channel> / <channel|>.
    let gemma = tokenizer_from_tokens_typed(
        "gemma4",
        &[
            "<bos>",
            "<eos>",
            "<|turn>",
            "<turn|>",
            "<|channel>",
            "<channel|>",
            "Hi",
        ],
        Some(1),
        None,
        Some(&[3, 3, 3, 3, 3, 3, 1]),
        None,
    );
    let gemma_ids = [0u32, 1, 2, 4, 6, 5, 3];
    assert_eq!(gemma.decode(&gemma_ids, true), "Hi");
    let gemma_preserved = gemma.decode_preserving_reasoning(&gemma_ids);
    assert_eq!(gemma_preserved, "<|channel>Hi<channel|>");
    assert_eq!(immutable_stream_decode(&gemma, &gemma_ids), gemma_preserved);

    // Qwen3: reasoning delimiter tokens are <think> / </think>, other specials dropped.
    let qwen3 = tokenizer_from_tokens_typed(
        "gpt2",
        &[
            "<|endoftext|>",
            "<|im_start|>",
            "<|im_end|>",
            "<think>",
            "</think>",
            "Hi",
        ],
        Some(0),
        None,
        Some(&[3, 3, 3, 3, 3, 1]),
        Some("{#- Qwen3 enable_thinking -#}"),
    );
    let qwen3_ids = [0u32, 1, 3, 5, 4, 2];
    assert_eq!(qwen3.decode(&qwen3_ids, true), "Hi");
    let qwen3_preserved = qwen3.decode_preserving_reasoning(&qwen3_ids);
    assert_eq!(qwen3_preserved, "<think>Hi</think>");
    assert_eq!(immutable_stream_decode(&qwen3, &qwen3_ids), qwen3_preserved);

    // Hy4: reasoning delimiter tokens are <think:opensource> / </think:opensource>;
    // other control tokens such as <arg_key:opensource> are dropped.
    let hy4 = tokenizer_from_tokens_typed(
        "gpt2",
        &[
            HY_START,
            HY_END,
            HY_EOT,
            "<think:opensource>",
            "</think:opensource>",
            "<arg_key:opensource>",
            "Hi",
        ],
        Some(1),
        Some(2),
        None,
        None,
    );
    let hy4_ids = [0u32, 2, 3, 6, 4, 5, 1];
    assert_eq!(hy4.decode(&hy4_ids, true), "Hi");
    let hy4_preserved = hy4.decode_preserving_reasoning(&hy4_ids);
    assert_eq!(hy4_preserved, "<think:opensource>Hi</think:opensource>");
    assert_eq!(immutable_stream_decode(&hy4, &hy4_ids), hy4_preserved);
}

fn immutable_stream_decode(tok: &Tokenizer, ids: &[u32]) -> String {
    let mut decoder = StreamingDecoder::new(tok, true);
    let mut out = decoder.push_batch(ids);
    out.push_str(&decoder.flush());
    out
}

#[test]
fn quant_budget_degenerate_inputs_clamped() {
    let cfg = ModelConfig {
        arch: ModelArch::Llama,
        n_layers: 2,
        hidden_size: 64,
        intermediate_size: 128,
        expert_intermediate_size: 0,
        n_heads: 2,
        n_kv_heads: 2,
        head_dim: 32,
        vocab_size: 128,
        max_context_len: 1024,
        rms_norm_eps: 1e-5,
        rope_theta: 10_000.0,
        rope_neox: false,
        tie_word_embeddings: true,
        has_qkv_bias: false,
        has_qk_norm: false,
        n_experts: 0,
        n_experts_used: 0,
        frontier: FrontierConfig::default(),
    };

    for (tp, budget_gb, ctx, batch) in [
        (0usize, 0.0f64, 0usize, 0usize),
        (0, -1.0, 0, 0),
        (0, f64::NAN, 0, 0),
        (0, 1e-9, 0, 0),
        (1, 0.0, 16, 1),
        (1, -1.0, 16, 1),
        (1, f64::NAN, 16, 1),
        (1, 1e-9, 16, 1),
        (1, 0.5, 16, 1),
    ] {
        let plan = build_model_budget_plan(
            &cfg,
            tp,
            budget_gb,
            WorkloadClass::General,
            ctx,
            batch,
            None,
            None,
        )
        .unwrap();
        assert!(plan.effective_bpw.is_finite() && plan.effective_bpw >= 0.0);
        assert!(plan.kv.bytes_per_node > 0);
        assert_eq!(plan.workload, WorkloadClass::General);
    }

    let baseline =
        build_model_budget_plan(&cfg, 1, 0.5, WorkloadClass::General, 16, 1, None, None).unwrap();
    for budget_gb in [0.0f64, -1.0, f64::NAN, 1e-9] {
        let plan =
            build_model_budget_plan(&cfg, 0, budget_gb, WorkloadClass::General, 0, 0, None, None)
                .unwrap();
        assert_eq!(plan.budget_bytes, baseline.budget_bytes);
        assert_eq!(plan.weights_bytes, baseline.weights_bytes);
        assert_eq!(plan.total_bytes, baseline.total_bytes);
        assert_eq!(plan.effective_bpw, baseline.effective_bpw);
        assert_eq!(plan.kv.dtype_name, baseline.kv.dtype_name);
        assert_eq!(plan.kv.bytes_per_node, baseline.kv.bytes_per_node);
        assert_eq!(plan.kv.eviction_preferred, baseline.kv.eviction_preferred);
        assert_eq!(plan.kv.rationale, baseline.kv.rationale);
        assert_eq!(plan.tensor_dtypes, baseline.tensor_dtypes);
        assert_eq!(plan.dtype_param_counts, baseline.dtype_param_counts);
    }
}

#[test]
#[ignore = "requires dubu `cpu` feature runtime"]
fn kv_spill_persist_corrupt_entry_dropped() {
    let dev = Device::init(BackendPreference::Cpu).expect("Cpu backend init failed");
    let cfg = KvCacheConfig::for_model(&dev.profile, 1, 1, 32, 64, KvDType::Q8).unwrap();
    let dir = tempfile::tempdir().unwrap();
    let persist = KvPersistOptions {
        dir: dir.path().to_path_buf(),
        model_fingerprint: "wave3-corrupt-entry-test".to_owned(),
        min_hits_to_persist: 1,
    };
    let mut opts = KvSsdSpillOptions {
        max_bytes: 16 * 1024 * 1024,
        io_threads: 1,
        use_direct_io: false,
        max_inflight_writes: 2,
        ..Default::default()
    };
    opts.persist = Some(persist.clone());

    let tokens: Vec<u32> = (100..132).collect();
    let first_manifest: KvManifest;
    {
        let mut cache =
            PagedKvCache::with_ssd_spill_options(&dev, cfg.clone(), dir.path(), opts.clone())
                .unwrap();
        let mut seq = cache.new_sequence(&dev);
        assert_eq!(
            cache.prepare_for_tokens(&dev, &mut seq, &tokens).unwrap(),
            0
        );
        seq.seq_len = tokens.len();
        cache.commit_prefix_blocks(&mut seq, &tokens);
        cache.free_sequence(&mut seq);

        assert_eq!(cache.flush_kv_cache(&dev).unwrap(), 2);
        let stats = cache.persist_stats();
        assert!(stats.enabled);
        assert_eq!(stats.persisted_blocks, 2);
        assert_eq!(stats.rejected_corrupt, 0);
        first_manifest = serde_json::from_str(
            &fs::read_to_string(dir.path().join(KV_MANIFEST_FILENAME)).unwrap(),
        )
        .unwrap();
    }
    assert_eq!(first_manifest.entries.len(), 2);
    let corrupt_entry = first_manifest
        .entries
        .iter()
        .find(|e| e.parent_hash.is_some())
        .expect("second prefix block must carry a parent hash")
        .clone();
    let intact_entry = first_manifest
        .entries
        .iter()
        .find(|e| e.parent_hash.is_none())
        .unwrap()
        .clone();

    // Corrupt one byte of the child block body so the CRC check rejects it on reopen.
    let mut store = OpenOptions::new()
        .read(true)
        .write(true)
        .open(dir.path().join(KV_STORE_FILENAME))
        .unwrap();
    store.seek(SeekFrom::Start(corrupt_entry.offset)).unwrap();
    store.write_all(&[0xA5]).unwrap();
    store.sync_all().unwrap();

    // Reopen with capacity for exactly the two persisted slots; the freed corrupt slot must be
    // reusable without exceeding the capacity.
    let mut reopen_opts = opts;
    reopen_opts.max_bytes = 2 * first_manifest.slot_bytes as u64;
    let mut cache =
        PagedKvCache::with_ssd_spill_options(&dev, cfg, dir.path(), reopen_opts).unwrap();
    let initial_stats = cache.persist_stats();
    assert_eq!(initial_stats.loaded_blocks, 2);
    assert_eq!(initial_stats.rejected_corrupt, 0);

    let mut prompt = tokens.clone();
    prompt.push(999);
    let mut seq = cache.new_sequence(&dev);
    let reused = cache.prepare_for_tokens(&dev, &mut seq, &prompt).unwrap();
    assert_eq!(reused, 16, "only the intact first block may be reused");
    let stats = cache.persist_stats();
    assert!(stats.rejected_corrupt >= 1);
    assert_eq!(stats.persisted_blocks, 1);
    assert_eq!(cache.offload_stats().ssd_cached_blocks, 1);

    cache.flush_ssd_spills().unwrap();
    let manifest_after: KvManifest =
        serde_json::from_str(&fs::read_to_string(dir.path().join(KV_MANIFEST_FILENAME)).unwrap())
            .unwrap();
    assert_eq!(manifest_after.entries.len(), 1);
    assert_eq!(
        manifest_after.entries[0].block_hash,
        intact_entry.block_hash
    );
    assert!(
        manifest_after
            .entries
            .iter()
            .all(|e| e.block_hash != corrupt_entry.block_hash)
    );

    // Persisting one new block must reuse the freed corrupt slot offset rather than leak it.
    let new_tokens: Vec<u32> = (500..516).collect();
    let mut seq_new = cache.new_sequence(&dev);
    assert_eq!(
        cache
            .prepare_for_tokens(&dev, &mut seq_new, &new_tokens)
            .unwrap(),
        0
    );
    seq_new.seq_len = new_tokens.len();
    cache.commit_prefix_blocks(&mut seq_new, &new_tokens);
    cache.free_sequence(&mut seq_new);
    assert_eq!(cache.flush_kv_cache(&dev).unwrap(), 1);

    let manifest_final: KvManifest =
        serde_json::from_str(&fs::read_to_string(dir.path().join(KV_MANIFEST_FILENAME)).unwrap())
            .unwrap();
    assert_eq!(manifest_final.entries.len(), 2);
    assert!(
        manifest_final.entries.iter().any(|e| {
            e.block_hash == intact_entry.block_hash && e.offset == intact_entry.offset
        })
    );
    let new_entry = manifest_final
        .entries
        .iter()
        .find(|e| {
            e.block_hash != intact_entry.block_hash && e.block_hash != corrupt_entry.block_hash
        })
        .expect("new prefix block must be persisted");
    assert_eq!(new_entry.offset, corrupt_entry.offset);
}

#[test]
fn gemma4_shared_kv_gguf_metadata_invariants() {
    let dir = tempfile::tempdir().unwrap();
    let path = dir.path().join("gemma4_shared_meta.gguf");
    write_gemma4_shared_kv_gguf(&path);
    let gguf = GgufFile::open(&path).unwrap();
    let cfg = ModelConfig::from_gguf(&gguf).unwrap();
    assert_eq!(cfg.arch, ModelArch::Gemma4);
    assert_eq!(cfg.n_layers, 2);
    assert_eq!(cfg.frontier.gemma4.n_kv_shared_layers, 1);
    assert!(cfg.frontier.gemma4.has_alternative_attn);
    assert!(!gguf.tensors.contains_key("blk.0.attn_v.weight"));
    assert!(!gguf.tensors.contains_key("blk.1.attn_k.weight"));
    assert!(!gguf.tensors.contains_key("blk.1.attn_v.weight"));
    assert!(!gguf.tensors.contains_key("blk.1.attn_k_norm.weight"));
}

#[test]
#[ignore = "requires dubu `cpu` feature runtime"]
fn gemma4_loader_shared_kv_layers_skip_kv_weights_and_k_norm() {
    let dir = tempfile::tempdir().unwrap();
    let path = dir.path().join("gemma4_shared.gguf");
    write_gemma4_shared_kv_gguf(&path);
    let gguf = GgufFile::open(&path).unwrap();
    let cfg = ModelConfig::from_gguf(&gguf).unwrap();
    let dev = Device::init(BackendPreference::Cpu).expect("Cpu backend init failed");
    let mut bytes = 0u64;
    let weights = load_gemma4_weights(&dev, &gguf, &cfg, &LoadOptions::default(), &mut bytes)
        .expect("shared-KV Gemma4 layers must load without k/v/k_norm on the consumer");
    assert!(bytes > 0);
    assert_eq!(weights.layer_offset, 0);
    assert_eq!(weights.layers.len(), 2);

    let producer = &weights.layers[0];
    assert!(producer.has_kv_write);
    assert!(producer.wk.is_some());
    assert!(producer.wv.is_none());
    assert!(producer.tie_k_v);
    assert!(producer.attn_k_norm.is_some());

    let consumer = &weights.layers[1];
    assert!(!consumer.has_kv_write);
    assert!(consumer.wk.is_none());
    assert!(consumer.wv.is_none());
    assert!(!consumer.tie_k_v);
    assert!(consumer.attn_k_norm.is_none());
}

fn write_gemma4_shared_kv_gguf(path: &std::path::Path) {
    let ones16 = f32_bytes(&[1.0f32; 16]);
    let ones8 = f32_bytes(&[1.0f32; 8]);
    let mat_q = f32_bytes(&[1.0f32; 16 * 16]);
    let mat_k = f32_bytes(&[1.0f32; 8 * 16]);
    let emb = vec![0u8; 4 * 16 * 4];

    let mut gw = GgufWriter::new();
    gw.add_str("general.architecture", "gemma4");
    gw.add_u32("gemma4.block_count", 2);
    gw.add_u32("gemma4.embedding_length", 16);
    gw.add_u32("gemma4.feed_forward_length", 32);
    gw.add_u32("gemma4.attention.head_count", 2);
    gw.add_u32("gemma4.attention.head_count_kv", 1);
    gw.add_u32("gemma4.attention.key_length", 8);
    gw.add_u32("gemma4.attention.shared_kv_layers", 1);
    gw.add_tensor("token_embd.weight", vec![4, 16], GgmlType::F32, &emb);

    // Layer 0 is the KV producer: it has q/k/output and K norm, but omits attn_v so K==V.
    gw.add_tensor("blk.0.attn_norm.weight", vec![16], GgmlType::F32, &ones16);
    gw.add_tensor("blk.0.attn_q.weight", vec![16, 16], GgmlType::F32, &mat_q);
    gw.add_tensor("blk.0.attn_k.weight", vec![8, 16], GgmlType::F32, &mat_k);
    gw.add_tensor(
        "blk.0.attn_output.weight",
        vec![16, 16],
        GgmlType::F32,
        &mat_q,
    );
    gw.add_tensor("blk.0.attn_q_norm.weight", vec![16], GgmlType::F32, &ones16);
    gw.add_tensor("blk.0.attn_k_norm.weight", vec![8], GgmlType::F32, &ones8);
    gw.add_tensor(
        "blk.0.post_attention_norm.weight",
        vec![16],
        GgmlType::F32,
        &ones16,
    );
    gw.add_tensor("blk.0.ffn_norm.weight", vec![16], GgmlType::F32, &ones16);
    gw.add_tensor(
        "blk.0.post_ffw_norm.weight",
        vec![16],
        GgmlType::F32,
        &ones16,
    );

    // Layer 1 shares layer 0's KV and omits k/v plus k_norm.
    gw.add_tensor("blk.1.attn_norm.weight", vec![16], GgmlType::F32, &ones16);
    gw.add_tensor("blk.1.attn_q.weight", vec![16, 16], GgmlType::F32, &mat_q);
    gw.add_tensor(
        "blk.1.attn_output.weight",
        vec![16, 16],
        GgmlType::F32,
        &mat_q,
    );
    gw.add_tensor("blk.1.attn_q_norm.weight", vec![16], GgmlType::F32, &ones16);
    gw.add_tensor(
        "blk.1.post_attention_norm.weight",
        vec![16],
        GgmlType::F32,
        &ones16,
    );
    gw.add_tensor("blk.1.ffn_norm.weight", vec![16], GgmlType::F32, &ones16);
    gw.add_tensor(
        "blk.1.post_ffw_norm.weight",
        vec![16],
        GgmlType::F32,
        &ones16,
    );
    gw.write_to(path).unwrap();
}
