use std::collections::BTreeMap;
use std::sync::Arc;

use dubu::tooling::bench::corpora::{
    builtin_corpora, calibration_corpora, corpus_hash_map, default_greedy_prompts,
    prepare_corpus_text, resolve_calibration_corpora, resolve_corpora,
};
use dubu::tooling::bench::gate::{GatePolicy, GatePreset, ProvenanceCheckOptions, compare_runs};
use dubu::tooling::bench::layer_bench::EvalScope;
use dubu::tooling::bench::schema::{
    BenchmarkRun, EvalScopeMeta, RunProvenance, SCHEMA_VERSION, SloConfig, finite_or_zero,
    format_utc_now,
};
use dubu::tooling::bench::stats::sha256_bytes;
use dubu::tooling::core::DeviceProfile;
use dubu::tooling::gguf::{GgmlType, GgufFile, GgufMetadata, GgufValue, GgufWriter};
use dubu::tooling::hal::{HalError, HalProgress, Queue, QueueKind};
use dubu::tooling::kv::{
    KvCacheConfig, KvDType, KvError, KvManifest, LayerKvSpec, compute_layer_specs_hash, crc32,
};
use dubu::tooling::ledger::{
    AllocationKind, BudgetLedger, BudgetRejectReason, PhysicalAllocId, ReservationOp,
    ReservationTxn,
};
use dubu::tooling::models::{FfnActivation, ModelArch, ModelConfig};
use dubu::tooling::objects::{
    AccessMode, FenceToken, InstanceRef, KvState, LayoutEncoding, ObjectCatalog, ObjectId,
    ObjectKey, ObjectMutability, PlacementUnit, QueueId, RecurrentCheckpointMeta,
    RefinesDependency, Representation,
};
use dubu::tooling::plan::{
    DecodePolicy, MoeMissPolicy, ObjectiveWeights, PlacementPlanner, PrefillPolicy,
    compile_execution_template,
};
use dubu::tooling::residency::{AllocError, PoolAllocator, ResidencyEngine, ResidencyError};
use dubu::tooling::sched::{
    DecodeStepInput, ExecutionScheduler, SchedError, group_prefill_tokens_by_expert,
};
use dubu::tooling::tokenizer::{ChatMessage, StreamingDecoder, Tokenizer};
use dubu::tooling::topo::{AllocDomainId, BackingGroupId, ProvenanceTag, strix_halo_128gb};

const GIB: u64 = 1024 * 1024 * 1024;

// DeepSeek V4.1 uses fullwidth vertical bars and lower-one-eighth-block separators.
const DS_BOS: &str = "<\u{FF5C}begin\u{2581}of\u{2581}sentence\u{FF5C}>";
const DS_EOS: &str = "<\u{FF5C}end\u{2581}of\u{2581}sentence\u{FF5C}>";
const DS_SYS: &str = "<\u{FF5C}System\u{FF5C}>";
const DS_USER: &str = "<\u{FF5C}User\u{FF5C}>";
const DS_ASST: &str = "<\u{FF5C}Assistant\u{FF5C}>";
const DS_REMIND: &str = "<\u{FF5C}latest_reminder\u{FF5C}>";
const DS_DSML: &str = "\u{FF5C}DSML\u{FF5C}";

// Hy4.1 control tokens.
const HY_START: &str = "<\u{FF5C}hy_start:opensource\u{FF5C}>";
const HY_MID: &str = "<\u{FF5C}hy_middle:opensource\u{FF5C}>";
const HY_END: &str = "<\u{FF5C}hy_end:opensource\u{FF5C}>";
const HY_PAD: &str = "<\u{FF5C}hy_pad:opensource\u{FF5C}>";
const HY_EOT: &str = "<\u{FF5C}hy_EOT\u{FF5C}>";
const HY_RMODE: &str = "<\u{FF5C}reasoning_mode:opensource\u{FF5C}>";

fn repr(bytes: u64) -> Representation {
    Representation {
        format_code: 1,
        layout: LayoutEncoding::RowQuadSoA,
        byte_len: bytes,
        alignment_bytes: 4096,
        compressed: false,
    }
}

fn parse_gguf_config(dir: &tempfile::TempDir, name: &str, gw: &GgufWriter<'_>) -> ModelConfig {
    let path = dir.path().join(name);
    gw.write_to(&path).unwrap();
    let gguf = GgufFile::open(&path).unwrap();
    ModelConfig::from_gguf(&gguf).unwrap()
}

fn assert_cfg_json_roundtrip(cfg: &ModelConfig) {
    let before = serde_json::to_value(cfg).unwrap();
    let decoded: ModelConfig = serde_json::from_value(before.clone()).unwrap();
    assert_eq!(serde_json::to_value(&decoded).unwrap(), before);
}

fn chat(role: &str, content: &str) -> ChatMessage {
    ChatMessage {
        role: role.to_owned(),
        content: content.to_owned(),
    }
}

fn tokenizer_from_tokens_typed(
    model: &str,
    tokens: &[&str],
    eos: Option<u32>,
    token_types: Option<&[u32]>,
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
    if let Some(types) = token_types {
        kv.insert(
            "tokenizer.ggml.token_type".into(),
            GgufValue::Array(types.iter().map(|&t| GgufValue::U32(t)).collect()),
        );
    }
    Tokenizer::from_gguf(&GgufMetadata {
        version: 3,
        alignment: 32,
        kv,
    })
    .unwrap()
}

fn tokenizer_from_tokens(model: &str, tokens: &[&str], eos: Option<u32>) -> Tokenizer {
    tokenizer_from_tokens_typed(model, tokens, eos, None)
}

fn has_special(tok: &Tokenizer, marker: &str) -> bool {
    tok.special_tokens.iter().any(|(s, _)| s == marker)
}

struct TestQueue {
    qid: QueueId,
    val: u64,
}

impl HalProgress for TestQueue {
    fn completed_fence(&self, _queue_id: QueueId) -> u64 {
        self.val
    }

    fn submitted_fence(&self, _queue_id: QueueId) -> u64 {
        self.val
    }
}

impl Queue for TestQueue {
    fn queue_id(&self) -> QueueId {
        self.qid
    }

    fn kind(&self) -> QueueKind {
        QueueKind::Compute
    }

    fn next_fence(&mut self) -> FenceToken {
        self.val += 1;
        FenceToken {
            queue_id: self.qid,
            value: self.val,
        }
    }

    fn record_host_barrier(&mut self) -> Result<FenceToken, HalError> {
        Ok(self.next_fence())
    }
}

fn build_scheduler(
    graph: &dubu::tooling::topo::ResourceGraph,
    max_seqs: usize,
    max_routed: usize,
) -> ExecutionScheduler {
    let mut ledger = BudgetLedger::new(graph, false).unwrap();
    let mut catalog = ObjectCatalog::new();
    catalog
        .register(PlacementUnit::new(
            ObjectId(1),
            ObjectKey::MoeExpertPack {
                layer: 0,
                expert_id: 0,
            },
            repr(1 << 20),
        ))
        .unwrap();
    let planner = PlacementPlanner::new(false);
    let init = planner
        .plan_initial_placement(graph, &mut ledger, &catalog, ObjectiveWeights::default())
        .unwrap();
    let tmpl = Arc::new(compile_execution_template(
        1,
        graph,
        &init,
        &[ObjectId(1)],
        MoeMissPolicy {
            run_on_cpu_max_batch: 8,
            max_async_stage_inflight: 4,
            row_group_prefill: true,
        },
        PrefillPolicy::default(),
        DecodePolicy::default(),
        None,
        18.3,
    ));
    let residency = ResidencyEngine::new(graph);
    ExecutionScheduler::new(tmpl, residency, ledger, max_seqs, max_routed)
}

fn base_provenance() -> RunProvenance {
    let mut corpus_sha256 = BTreeMap::new();
    corpus_sha256.insert("prose".to_owned(), "0123abcd".to_owned());
    RunProvenance {
        engine_kind: "native".to_owned(),
        engine_version: "0.1.0".to_owned(),
        model_id: "test-model".to_owned(),
        model_path: None,
        model_sha256: None,
        model_file_bytes: Some(1024),
        arch: Some("qwen4exp".to_owned()),
        quant_recipe: Some("budget".to_owned()),
        effective_bpw: Some(4.25),
        kv_dtype: Some("q8".to_owned()),
        max_context_len: Some(8192),
        repack_soa: Some(true),
        tokenizer_sha256: Some("tok-sha".to_owned()),
        vocab_size: Some(1024),
        chat_template_sha256: Some("tpl-sha".to_owned()),
        backend: "hip".to_owned(),
        device_name: "gfx1151".to_owned(),
        device_fingerprint: None,
        peak_bandwidth_gbs: Some(256.0),
        dist_mode: "single".to_owned(),
        world_size: 1,
        transport: None,
        corpus_sha256,
    }
}

#[test]
fn gemma4_shared_kv_and_optional_k_norm_parse_invariants() {
    let dir = tempfile::tempdir().unwrap();
    let emb_bytes = vec![0u8; 4 * 8 * 4];
    let f32_one = [1.0f32].map(f32::to_bits);
    let f32_one_bytes = f32_one.map(u32::to_le_bytes).concat();

    let mut gw = GgufWriter::new();
    gw.add_str("general.architecture", "gemma4");
    gw.add_u32("gemma4.block_count", 6);
    gw.add_u32("gemma4.embedding_length", 64);
    gw.add_u32("gemma4.feed_forward_length", 128);
    gw.add_u32("gemma4.attention.head_count", 8);
    gw.add_u32_array("gemma4.attention.head_count_kv", &[2, 1, 2, 1, 2, 1]);
    gw.add_bool_array(
        "gemma4.attention.sliding_window_pattern",
        &[true, false, true, false, true, false],
    );
    gw.add_u32("gemma4.attention.head_count_kv_global", 1);
    gw.add_u32("gemma4.attention.key_length", 128);
    gw.add_u32("gemma4.attention.key_length_swa", 64);
    gw.add_u32("gemma4.rope.dimension_count", 128);
    gw.add_u32("gemma4.rope.dimension_count_swa", 32);
    gw.add_f32("gemma4.rope.freq_base", 1_000_000.0);
    gw.add_f32("gemma4.rope.freq_base_swa", 10_000.0);
    gw.add_f32("gemma4.attention.scale", 0.125);
    gw.add_u32("gemma4.attention.sliding_window", 128);
    gw.add_u32("gemma4.attention.shared_kv_layers", 2);
    gw.add_u32("gemma4.embedding_length_per_layer_input", 16);
    gw.add_tensor("token_embd.weight", vec![4, 8], GgmlType::F32, &emb_bytes);
    gw.add_tensor(
        "blk.1.attn_q_norm.weight",
        vec![1],
        GgmlType::F32,
        &f32_one_bytes,
    );
    gw.add_tensor("rope_freqs.weight", vec![1], GgmlType::F32, &f32_one_bytes);

    let cfg = parse_gguf_config(&dir, "gemma4.gguf", &gw);
    assert_eq!(cfg.arch, ModelArch::Gemma4);
    assert_eq!(cfg.n_layers, 6);
    assert_eq!(cfg.hidden_size, 64);
    assert_eq!(cfg.n_heads, 8);
    assert_eq!(cfg.n_kv_heads, 2);
    assert_eq!(cfg.head_dim, 128);
    assert!(cfg.rope_neox);
    assert!(cfg.has_qk_norm);
    assert_eq!(cfg.frontier.ffn_activation, FfnActivation::GeGlu);
    assert_eq!(cfg.frontier.sliding_window, 128);
    assert_eq!(cfg.frontier.attn_scale, Some(0.125));

    let g4 = &cfg.frontier.gemma4;
    assert_eq!(g4.head_dim_swa, 64);
    assert_eq!(g4.head_dim_global, 128);
    assert_eq!(g4.n_kv_heads_swa, 2);
    assert_eq!(g4.n_kv_heads_global, 1);
    assert_eq!(g4.rope_dim_swa, 32);
    assert_eq!(g4.rope_dim_global, 128);
    assert_eq!(g4.n_kv_shared_layers, 2);
    assert_eq!(g4.ple_dim, 16);
    assert!(g4.has_alternative_attn);
    assert!(g4.has_proportional_rope);
    assert!((g4.embed_scale - 8.0).abs() < 1e-6);

    let profile = DeviceProfile::for_strix_halo("gfx1151", "hip", 32, 65536, true);
    let kvc = cfg.kv_cache_config(&profile, 64, KvDType::Q8).unwrap();
    assert_eq!(kvc.layer_specs.len(), 6);
    assert!(kvc.layer_specs.iter().all(|s| !s.kv_tied_k_v));
    assert_eq!(kvc.layer_specs[0].n_kv_heads, 2);
    assert_eq!(kvc.layer_specs[0].head_dim, 64);
    assert_eq!(kvc.layer_specs[0].window_size, 128);
    assert_eq!(kvc.layer_specs[0].shared_source, None);
    assert_eq!(kvc.layer_specs[1].n_kv_heads, 1);
    assert_eq!(kvc.layer_specs[1].head_dim, 128);
    assert_eq!(kvc.layer_specs[1].window_size, 0);
    assert_eq!(kvc.layer_specs[4].shared_source, Some(2));
    assert_eq!(kvc.layer_specs[5].shared_source, Some(3));

    // Minimal Gemma4 without q_norm/rope_freqs or attn_v: optional metadata defaults to false.
    let mut gw2 = GgufWriter::new();
    gw2.add_str("general.architecture", "gemma4");
    gw2.add_u32("gemma4.block_count", 1);
    gw2.add_u32("gemma4.embedding_length", 64);
    gw2.add_u32("gemma4.feed_forward_length", 128);
    gw2.add_u32("gemma4.attention.head_count", 4);
    gw2.add_u32("gemma4.attention.head_count_kv", 2);
    gw2.add_u32("gemma4.attention.key_length", 128);
    gw2.add_tensor("token_embd.weight", vec![4, 8], GgmlType::F32, &emb_bytes);
    gw2.add_tensor(
        "blk.0.attn_v.weight",
        vec![1],
        GgmlType::F32,
        &f32_one_bytes,
    );
    let cfg2 = parse_gguf_config(&dir, "gemma4_min.gguf", &gw2);
    assert!(!cfg2.has_qk_norm);
    assert!(!cfg2.frontier.gemma4.has_alternative_attn);
    assert!(!cfg2.frontier.gemma4.has_proportional_rope);
}

#[test]
fn qwen4_config_parse_hc_mult_dense_lead_experts_and_mtp_invariants() {
    let dir = tempfile::tempdir().unwrap();
    let emb_bytes = vec![0u8; 4 * 8 * 4];
    let f32_one = [1.0f32].map(f32::to_bits);
    let f32_one_bytes = f32_one.map(u32::to_le_bytes).concat();

    let mut gw = GgufWriter::new();
    gw.add_str("general.architecture", "qwen4exp");
    gw.add_u32("qwen4exp.block_count", 5);
    gw.add_u32("qwen4exp.nextn_predict_layers", 1);
    gw.add_u32("qwen4exp.embedding_length", 64);
    gw.add_u32("qwen4exp.feed_forward_length", 128);
    gw.add_u32("qwen4exp.expert_feed_forward_length", 64);
    gw.add_u32("qwen4exp.expert_shared_feed_forward_length", 96);
    gw.add_u32("qwen4exp.attention.head_count", 2);
    gw.add_u32("qwen4exp.attention.head_count_kv", 1);
    gw.add_u32("qwen4exp.attention.key_length", 64);
    gw.add_u32("qwen4exp.rope.dimension_count", 16);
    gw.add_f32("qwen4exp.rope.freq_base", 1_000_000.0);
    gw.add_u32("qwen4exp.context_length", 4096);
    gw.add_u32("qwen4exp.expert_count", 32);
    gw.add_u32("qwen4exp.expert_used_count", 4);
    gw.add_u32("qwen4exp.leading_dense_block_count", 2);
    gw.add_u32("qwen4exp.hyper_connection.count", 6);
    gw.add_u32("qwen4exp.hyper_connection.low_rank", 128);
    gw.add_u32("qwen4exp.full_attention_interval", 4);
    gw.add_bool_array(
        "qwen4exp.attention.recurrent_layers",
        &[false, true, false, true],
    );
    gw.add_u32_array("qwen4exp.attention.compress_ratios", &[0, 2, 0, 4]);
    gw.add_u32("qwen4exp.ssm.conv_kernel", 8);
    gw.add_u32("qwen4exp.ssm.group_count", 3);
    gw.add_u32("qwen4exp.ssm.time_step_rank", 5);
    gw.add_u32("qwen4exp.ssm.state_size", 64);
    gw.add_u32("qwen4exp.attention.indexer.head_count", 4);
    gw.add_u32("qwen4exp.attention.indexer.key_length", 32);
    gw.add_u32("qwen4exp.attention.indexer.top_k", 12);
    gw.add_u32_array("qwen4exp.ple.layers", &[1, 3]);
    gw.add_u32("qwen4exp.ple.ngram_size", 3);
    gw.add_u32("qwen4exp.ple.heads_per_ngram", 2);
    gw.add_u32("qwen4exp.ple.n_heads", 4);
    gw.add_u64_array("qwen4exp.ple.layer_multipliers", &[13, 97, 193]);
    gw.add_u64_array("qwen4exp.ple.head_vocab_sizes", &[10, 20]);
    gw.add_u64_array("qwen4exp.ple.head_offsets", &[0, 10]);
    gw.add_u32("qwen4exp.ple.eos_token_id", 151_645);
    gw.add_u32("qwen4exp.ple.image_token_id", 151_655);
    gw.add_u32("qwen4exp.ple.conv_kernel", 2);
    gw.add_tensor("token_embd.weight", vec![4, 8], GgmlType::F32, &emb_bytes);
    gw.add_tensor(
        "blk.4.nextn.eh_proj.weight",
        vec![1],
        GgmlType::F32,
        &f32_one_bytes,
    );

    let cfg = parse_gguf_config(&dir, "qwen4.gguf", &gw);
    assert_eq!(cfg.arch, ModelArch::Qwen4);
    assert_eq!(cfg.n_layers, 4);
    assert_eq!(cfg.hidden_size, 64);
    assert_eq!(cfg.intermediate_size, 128);
    assert_eq!(cfg.expert_intermediate_size, 64);
    assert_eq!(cfg.frontier.shared_intermediate_size, 96);
    assert_eq!(cfg.n_experts, 32);
    assert_eq!(cfg.n_experts_used, 4);
    assert_eq!(cfg.frontier.n_layer_dense_lead, 2);
    assert!(cfg.rope_neox);
    assert_eq!(cfg.frontier.rope_dim, 16);

    let q4 = &cfg.frontier.qwen4;
    assert_eq!(q4.hc_mult, 6);
    assert_eq!(q4.hc_low_rank, 128);
    assert_eq!(q4.full_attention_interval, 4);
    assert_eq!(q4.recurrent_layers, vec![false, true, false, true]);
    assert_eq!(q4.compress_ratios, vec![0, 2, 0, 4]);
    assert_eq!(q4.ssm_d_conv, 8);
    assert_eq!(q4.ssm_k_heads, 3);
    assert_eq!(q4.ssm_v_heads, 5);
    assert_eq!(q4.ssm_d_k, 64);
    assert_eq!(q4.ssm_d_v, 64);
    assert_eq!(q4.qsa_indexer_heads, 4);
    assert_eq!(q4.qsa_indexer_dim, 32);
    assert_eq!(q4.qsa_compress_ratio, 2);
    assert_eq!(q4.qsa_top_k, 12);
    assert_eq!(q4.ple_layers, vec![1, 3]);
    assert_eq!(q4.ple_ngram_size, 3);
    assert_eq!(q4.ple_n_heads, 4);
    assert_eq!(q4.ple_heads_per_ngram, 2);
    assert_eq!(q4.ple_multipliers, vec![13, 97, 193]);
    assert_eq!(q4.ple_vocab_sizes, vec![10, 20]);
    assert_eq!(q4.ple_offsets, vec![0, 10]);
    assert_eq!(q4.ple_eos_token, 151_645);
    assert_eq!(q4.ple_image_token, 151_655);
    assert_eq!(q4.ple_conv_kernel, 2);
    assert!(q4.has_mtp);

    assert!(!q4.is_recurrent_layer(0));
    assert!(q4.is_recurrent_layer(1));
    assert!(!q4.is_recurrent_layer(2));
    assert!(q4.is_recurrent_layer(3));
    assert!(q4.is_recurrent_layer(4));
    assert_eq!(q4.compress_ratio_for_layer(0), 2);
    assert_eq!(q4.compress_ratio_for_layer(3), 4);
    assert_eq!(q4.compress_ratio_for_layer(9), 2);
    assert_eq!(q4.ple_pad_token(), 151_645);

    let profile = DeviceProfile::for_strix_halo("gfx1151", "hip", 32, 65536, true);
    let kvc = cfg.kv_cache_config(&profile, 64, KvDType::Q8).unwrap();
    assert_eq!(kvc.layer_specs.len(), 5);
    assert!(!kvc.layer_specs[0].is_recurrent);
    assert!(kvc.layer_specs[1].is_recurrent);
    assert!(!kvc.layer_specs[4].is_recurrent);
    assert_cfg_json_roundtrip(&cfg);
}

#[test]
fn deepseek_ling3_and_hy4_config_roundtrip_and_kv_invariants() {
    let dir = tempfile::tempdir().unwrap();
    let emb_bytes = vec![0u8; 4 * 8 * 4];
    let profile = DeviceProfile::for_strix_halo("gfx1151", "hip", 32, 65536, true);

    // DeepSeek V4.1 GGUF config.
    let mut ds = GgufWriter::new();
    ds.add_str("general.architecture", "deepseek41");
    ds.add_u32("deepseek41.block_count", 3);
    ds.add_u32("deepseek41.embedding_length", 64);
    ds.add_u32("deepseek41.feed_forward_length", 128);
    ds.add_u32("deepseek41.expert_feed_forward_length", 64);
    ds.add_u32("deepseek41.expert_shared_feed_forward_length", 64);
    ds.add_u32("deepseek41.attention.head_count", 8);
    ds.add_u32("deepseek41.attention.head_count_kv", 1);
    ds.add_u32("deepseek41.attention.key_length", 512);
    ds.add_u32("deepseek41.rope.dimension_count", 64);
    ds.add_f32("deepseek41.rope.freq_base", 10_000.0);
    ds.add_u32("deepseek41.expert_count", 384);
    ds.add_u32("deepseek41.expert_used_count", 6);
    ds.add_u32("deepseek41.attention.kv_lora_rank", 128);
    ds.add_u32("deepseek41.attention.q_lora_rank", 256);
    ds.add_u32("deepseek41.attention.o_groups", 4);
    ds.add_u32("deepseek41.attention.o_group_rank", 32);
    ds.add_u32("deepseek41.dsv4.hc_mult", 8);
    ds.add_f32("deepseek41.dsv4.hc_eps", 1e-5);
    ds.add_u32("deepseek41.dsv4.hc_sinkhorn_iters", 6);
    ds.add_i32_array("deepseek41.attention.kv_source_layers", &[-1, 0, -1]);
    ds.add_i32_array("deepseek41.attention.indexer.source_layers", &[-1, 0, 1]);
    ds.add_i32_array(
        "deepseek41.attention.indexer.candidate_source_layer",
        &[0, 2, -1],
    );
    ds.add_u32_array("deepseek41.attention.indexer.kpool", &[2, 3, 4]);
    ds.add_u32("deepseek41.attention.indexer.head_count", 4);
    ds.add_u32("deepseek41.attention.indexer.key_length", 128);
    ds.add_u32("deepseek41.attention.indexer.top_k", 32);
    ds.add_u32("deepseek41.attention.indexer.candidate_block_size", 8);
    ds.add_u32("deepseek41.attention.indexer.candidate_top_k_blocks", 256);
    ds.add_u32("deepseek41.attention.sliding_window", 128);
    ds.add_bool_array(
        "deepseek41.attention.sliding_window_pattern",
        &[true, true, false],
    );
    ds.add_u32_array("deepseek41.ple.layers", &[1]);
    ds.add_u32("deepseek41.ple.ngram_size", 4);
    ds.add_u32("deepseek41.ple.n_heads", 8);
    ds.add_u32("deepseek41.ple.heads_per_ngram", 2);
    ds.add_u64_array("deepseek41.ple.layer_multipliers", &[11, 13, 17, 19]);
    ds.add_u64_array("deepseek41.ple.head_vocab_sizes", &[10, 20]);
    ds.add_u64_array("deepseek41.ple.head_offsets", &[0, 10]);
    ds.add_u32("deepseek41.ple.eos_token_id", 2);
    ds.add_u32("deepseek41.ple.conv_kernel", 2);
    ds.add_i32_array("deepseek41.engram.token_map", &[0, 1, 2]);
    ds.add_tensor("token_embd.weight", vec![4, 8], GgmlType::F32, &emb_bytes);

    let cfgs: [(&str, ModelConfig); 1] = [("deepseek41", parse_gguf_config(&dir, "ds.gguf", &ds))];
    let ds_cfg = &cfgs[0].1;
    assert_eq!(ds_cfg.arch, ModelArch::DeepSeekV41);
    assert_eq!(ds_cfg.n_layers, 3);
    assert_eq!(ds_cfg.head_dim, 512);
    assert_eq!(ds_cfg.n_experts, 384);
    assert_eq!(ds_cfg.n_experts_used, 6);
    assert!(!ds_cfg.rope_neox);
    assert_eq!(ds_cfg.frontier.rope_dim, 64);
    assert_eq!(ds_cfg.frontier.rope_offset, 448);
    assert!(ds_cfg.frontier.expert_gating_sigmoid);
    let dsv = &ds_cfg.frontier.deepseek41;
    assert_eq!(dsv.hc_mult, 8);
    assert!((dsv.hc_eps - 1e-5).abs() < 1e-9);
    assert_eq!(dsv.hc_sinkhorn_iters, 6);
    assert_eq!(dsv.q_lora_rank, 256);
    assert_eq!(dsv.kv_lora_rank, 128);
    assert_eq!(dsv.o_groups, 4);
    assert_eq!(dsv.o_group_rank, 32);
    assert_eq!(dsv.n_nope, 448);
    assert_eq!(dsv.csa2_compress_ratios, vec![2, 3, 4]);
    assert_eq!(dsv.csa2_indexer_heads, 4);
    assert_eq!(dsv.csa2_indexer_dim, 128);
    assert_eq!(dsv.csa2_top_k, 32);
    assert_eq!(dsv.csa2_cand_block_size, 8);
    assert_eq!(dsv.csa2_cand_topk_blocks, 256);
    assert_eq!(dsv.csa2_kv_src, vec![-1, 0, -1]);
    assert_eq!(dsv.csa2_topk_src, vec![-1, 0, 1]);
    assert_eq!(dsv.csa2_cand_src, vec![0, 2, -1]);
    assert_eq!(dsv.engram_layers, vec![1]);
    assert_eq!(dsv.engram_ngram_size, 4);
    assert_eq!(dsv.engram_n_heads, 8);
    assert_eq!(dsv.engram_heads_per_ngram, 2);
    assert_eq!(dsv.engram_multipliers, vec![11, 13, 17, 19]);
    assert_eq!(dsv.engram_vocab_sizes, vec![10, 20]);
    assert_eq!(dsv.engram_offsets, vec![0, 10]);
    assert_eq!(dsv.engram_eos_token, 2);
    assert_eq!(dsv.engram_conv_kernel, 2);
    assert_eq!(dsv.engram_token_map, vec![0, 1, 2]);
    assert_eq!(dsv.scoring_func, "sigmoid");
    assert_cfg_json_roundtrip(ds_cfg);

    let ds_kv = ds_cfg.kv_cache_config(&profile, 64, KvDType::Q8).unwrap();
    assert_eq!(ds_kv.layer_specs.len(), 3);
    assert_eq!(ds_kv.layer_specs[0].shared_source, None);
    assert_eq!(ds_kv.layer_specs[1].shared_source, Some(0));
    assert_eq!(ds_kv.layer_specs[2].shared_source, None);
    assert_eq!(ds_kv.layer_specs[0].window_size, 128);
    assert_eq!(ds_kv.layer_specs[1].window_size, 128);
    assert_eq!(ds_kv.layer_specs[2].window_size, 0);
    assert!(ds_kv.layer_specs.iter().all(|s| s.kv_tied_k_v));
    let per_layer_k_bytes = ds_kv.max_blocks as u64
        * ds_kv.block_size as u64
        * ds_kv.n_kv_heads as u64
        * ds_kv.layer_row_stride_u32(0) as u64
        * 4;
    assert_eq!(ds_kv.total_bytes(), 2 * per_layer_k_bytes);

    // Ling3 GGUF config.
    let mut l3 = GgufWriter::new();
    l3.add_str("general.architecture", "ling3");
    l3.add_u32("ling3.block_count", 8);
    l3.add_u32("ling3.embedding_length", 64);
    l3.add_u32("ling3.feed_forward_length", 128);
    l3.add_u32("ling3.expert_feed_forward_length", 64);
    l3.add_u32("ling3.expert_shared_feed_forward_length", 64);
    l3.add_u32("ling3.attention.head_count", 4);
    l3.add_u32("ling3.attention.head_count_kv", 4);
    l3.add_u32("ling3.attention.key_length", 128);
    l3.add_u32("ling3.rope.dimension_count", 32);
    l3.add_f32("ling3.rope.freq_base", 20_000_000.0);
    l3.add_u32("ling3.expert_count", 512);
    l3.add_u32("ling3.expert_used_count", 8);
    l3.add_u32("ling3.leading_dense_block_count", 4);
    l3.add_bool_array(
        "ling3.attention.is_csa",
        &[false, false, false, false, false, false, false, true],
    );
    l3.add_f32_array(
        "ling3.expert_swiglu_limits",
        &[0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 10.0],
    );
    l3.add_f32_array(
        "ling3.shared_swiglu_limits",
        &[0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 10.0],
    );
    l3.add_u32("ling3.attention.kv_lora_rank", 96);
    l3.add_u32("ling3.attention.qk_rope_head_dim", 32);
    l3.add_u32("ling3.attention.qk_nope_head_dim", 64);
    l3.add_u32("ling3.attention.v_head_dim", 64);
    l3.add_u32("ling3.attention.indexer.head_count", 4);
    l3.add_u32("ling3.attention.indexer.key_length", 128);
    l3.add_u32("ling3.attention.indexer.top_k", 16);
    l3.add_u32("ling3.attention.indexer.kpool", 4);
    l3.add_bool_array("ling3.attention.indexer.weighted_pooling", &[true; 8]);
    l3.add_f32("ling3.attention.indexer.k_norm_eps", 2e-6);
    l3.add_bool("ling3.attention.indexer.rope_interleave", true);
    l3.add_u32("ling3.kda.conv_kernel", 4);
    l3.add_u32("ling3.kda.head_dim", 128);
    l3.add_u32("ling3.kda.num_heads", 4);
    l3.add_bool("ling3.kda.safe_gate", true);
    l3.add_f32("ling3.kda.lower_bound", -5.0);
    l3.add_bool("ling3.kda.no_lora", true);
    l3.add_u32("ling3.moe.n_group", 8);
    l3.add_u32("ling3.moe.topk_group", 4);
    l3.add_f32("ling3.expert_weights_scale", 2.5);
    l3.add_bool("ling3.expert_weights_norm", true);
    l3.add_u32("ling3.expert_gating_func", 2);
    l3.add_tensor("token_embd.weight", vec![4, 8], GgmlType::F32, &emb_bytes);

    let l3_cfg = parse_gguf_config(&dir, "ling3.gguf", &l3);
    assert_eq!(l3_cfg.arch, ModelArch::Ling3);
    assert_eq!(l3_cfg.n_layers, 8);
    assert_eq!(l3_cfg.n_experts, 512);
    assert_eq!(l3_cfg.n_experts_used, 8);
    assert_eq!(l3_cfg.frontier.n_layer_dense_lead, 4);
    assert_eq!(l3_cfg.frontier.rope_dim, 32);
    assert!(!l3_cfg.rope_neox);
    assert!(l3_cfg.frontier.expert_gating_sigmoid);
    assert!((l3_cfg.frontier.expert_weights_scale - 2.5).abs() < 1e-6);
    assert!(l3_cfg.frontier.expert_weights_norm);
    assert!(l3_cfg.frontier.ling3.is_csa_layer(7));
    assert!(!l3_cfg.frontier.ling3.is_csa_layer(6));
    assert_eq!(l3_cfg.frontier.ling3.expert_swiglu_limit(7), 10.0);
    assert_eq!(l3_cfg.frontier.ling3.expert_swiglu_limit(3), 0.0);
    assert_eq!(l3_cfg.frontier.ling3.shared_swiglu_limit(7), 10.0);
    assert_cfg_json_roundtrip(&l3_cfg);

    let l3_kv = l3_cfg.kv_cache_config(&profile, 64, KvDType::Q8).unwrap();
    assert_eq!(l3_kv.layer_specs.len(), 8);
    assert!(l3_kv.layer_specs[0].is_recurrent);
    assert_eq!(l3_kv.layer_specs[0].head_dim, 1);
    assert!(!l3_kv.layer_specs[7].is_recurrent);
    assert!(l3_kv.layer_specs[7].kv_tied_k_v);
    assert_eq!(l3_kv.layer_specs[7].head_dim, 128);
    assert_eq!(l3_kv.layer_specs[7].indexer_k_dim, 128);
    assert_eq!(l3_kv.effective_layer_kv_dtype(7), KvDType::Q8);

    // Hy4.1 Flash GGUF config with MTP layer trimming.
    let mut hy = GgufWriter::new();
    hy.add_str("general.architecture", "hy_v4_flash");
    hy.add_u32("hy_v4_flash.block_count", 5);
    hy.add_u32("hy_v4_flash.embedding_length", 64);
    hy.add_u32("hy_v4_flash.feed_forward_length", 128);
    hy.add_u32("hy_v4_flash.expert_feed_forward_length", 64);
    hy.add_u32("hy_v4_flash.expert_shared_feed_forward_length", 64);
    hy.add_u32_array("hy_v4_flash.attention.head_count", &[2, 4, 2, 4, 8]);
    hy.add_u32("hy_v4_flash.attention.head_count_kv", 1);
    hy.add_u32("hy_v4_flash.attention.key_length", 320);
    hy.add_u32("hy_v4_flash.rope.dimension_count", 64);
    hy.add_f32("hy_v4_flash.rope.freq_base", 10_000_000.0);
    hy.add_f32("hy_v4_flash.rope.freq_base_swa", 10_000.0);
    hy.add_bool_array(
        "hy_v4_flash.attention.sliding_window_pattern",
        &[false, false, true, false, true],
    );
    hy.add_u32("hy_v4_flash.attention.sliding_window", 512);
    hy.add_bool_array(
        "hy_v4_flash.attention.indexer.types",
        &[false, false, true, false],
    );
    hy.add_u32("hy_v4_flash.expert_count", 64);
    hy.add_u32("hy_v4_flash.expert_used_count", 4);
    hy.add_u32("hy_v4_flash.leading_dense_block_count", 1);
    hy.add_u32("hy_v4_flash.hyper_connection.count", 6);
    hy.add_f32("hy_v4_flash.hyper_connection.epsilon", 1e-5);
    hy.add_f32("hy_v4_flash.hyper_connection.magnitude", 3.0);
    hy.add_u32("hy_v4_flash.attention.q_lora_rank", 256);
    hy.add_u32("hy_v4_flash.attention.kv_lora_rank", 128);
    hy.add_u32("hy_v4_flash.attention.key_length_mla", 256);
    hy.add_u32("hy_v4_flash.attention.value_length_mla", 512);
    hy.add_u32("hy_v4_flash.attention.indexer.head_count", 8);
    hy.add_u32("hy_v4_flash.attention.indexer.key_length", 64);
    hy.add_u32("hy_v4_flash.attention.indexer.top_k", 64);
    hy.add_u32("hy_v4_flash.attention.indexer.kpool", 4);
    hy.add_bool("hy_v4_flash.attention.indexer.kpool_select_tail", false);
    hy.add_u32("hy_v4_flash.expert_latent_length", 96);
    hy.add_f32_array("hy_v4_flash.swiglu_clamp_exp", &[8.0; 5]);
    hy.add_u32_array("hy_v4_flash.ple.layers", &[1, 2]);
    hy.add_u32("hy_v4_flash.ple.ngram_size", 3);
    hy.add_u32("hy_v4_flash.ple.heads_per_ngram", 8);
    hy.add_u32("hy_v4_flash.embedding_length_per_layer_input", 24);
    hy.add_u32("hy_v4_flash.engram.pad_token_id", 120_002);
    hy.add_u64_array(
        "hy_v4_flash.ple.layer_multipliers",
        &[11, 13, 17, 19, 23, 29],
    );
    hy.add_u64_array("hy_v4_flash.ple.head_offsets", &[0, 10]);
    hy.add_u64_array("hy_v4_flash.ple.head_vocab_sizes", &[10, 20]);
    hy.add_i32_array("hy_v4_flash.engram.token_map", &[0, 1, 2]);
    hy.add_tensor("token_embd.weight", vec![4, 8], GgmlType::F32, &emb_bytes);

    let hy_cfg = parse_gguf_config(&dir, "hy4.gguf", &hy);
    assert_eq!(hy_cfg.arch, ModelArch::Hy4Flash);
    assert_eq!(hy_cfg.n_layers, 4);
    assert_eq!(hy_cfg.n_heads, 8);
    assert_eq!(hy_cfg.n_kv_heads, 1);
    assert_eq!(hy_cfg.head_dim, 320);
    assert_eq!(hy_cfg.n_experts, 64);
    assert_eq!(hy_cfg.n_experts_used, 4);
    assert_eq!(hy_cfg.frontier.n_layer_dense_lead, 1);
    assert_eq!(hy_cfg.frontier.rope_dim, 64);
    assert_eq!(hy_cfg.frontier.rope_offset, 128);
    let hy4 = &hy_cfg.frontier.hy4;
    assert_eq!(hy4.hc_mult, 6);
    assert!((hy4.hc_eps - 1e-5).abs() < 1e-9);
    assert!((hy4.hc_magnitude - 3.0).abs() < 1e-6);
    assert_eq!(hy4.q_lora_rank, 256);
    assert_eq!(hy4.kv_lora_rank, 128);
    assert_eq!(hy4.key_length_mla, 256);
    assert_eq!(hy4.value_length_mla, 512);
    assert!((hy4.rope_freq_base_swa - 10_000.0).abs() < 1e-3);
    assert_eq!(hy4.head_counts, vec![2, 4, 2, 4]);
    assert_eq!(hy4.nextn_head_count, 8);
    assert!(hy4.nextn_is_swa);
    assert!(hy4.has_mtp);
    assert_eq!(hy4.indexer_heads, 8);
    assert_eq!(hy4.indexer_dim, 64);
    assert_eq!(hy4.indexer_top_k, 64);
    assert_eq!(hy4.indexer_kpool, 4);
    assert!(!hy4.indexer_kpool_select_tail);
    assert_eq!(hy4.indexer_types, vec![false, false, true, false]);
    assert_eq!(hy4.expert_latent_length, 96);
    assert!(hy4.swiglu_clamp_exp.iter().all(|&v| (v - 8.0).abs() < 1e-6));
    assert_eq!(hy4.engram_layers, vec![1, 2]);
    assert_eq!(hy4.engram_ngram_size, 3);
    assert_eq!(hy4.engram_heads_per_ngram, 8);
    assert_eq!(hy4.engram_ple_dim, 24);
    assert_eq!(hy4.engram_pad_token, 120_002);
    assert_eq!(hy4.engram_multipliers, vec![11, 13, 17, 19, 23, 29]);
    assert_eq!(hy4.engram_offsets, vec![0, 10]);
    assert_eq!(hy4.engram_vocab_sizes, vec![10, 20]);
    assert_eq!(hy4.engram_token_map, vec![0, 1, 2]);
    assert_cfg_json_roundtrip(&hy_cfg);

    let hy_kv = hy_cfg.kv_cache_config(&profile, 64, KvDType::Q8).unwrap();
    assert_eq!(hy_kv.layer_specs.len(), 5);
    assert!(hy_kv.layer_specs.iter().all(|s| s.kv_tied_k_v));
    assert_eq!(hy_kv.layer_specs[0].window_size, 0);
    assert_eq!(hy_kv.layer_specs[2].window_size, 512);
    assert_eq!(hy_kv.layer_specs[4].window_size, 512);
}

#[test]
fn deepseek_v41_tokenizer_control_family_template_and_eos_markers() {
    let tokens = [
        DS_BOS, DS_EOS, DS_SYS, DS_USER, DS_ASST, DS_REMIND, DS_DSML, "<think>", "</think>", "H",
        "i", "Hi",
    ];
    let tok = tokenizer_from_tokens("gpt2", &tokens, None);
    assert_eq!(tok.eos_token_id, 1);
    assert_eq!(tok.eot_token_id, Some(1));
    assert!(tok.is_stop_token(1));
    assert!(!tok.is_stop_token(0));
    assert_eq!(tok.reasoning_open_tag(), Some("<think>"));
    for marker in [
        DS_BOS, DS_EOS, DS_SYS, DS_USER, DS_ASST, DS_REMIND, DS_DSML, "<think>", "</think>",
    ] {
        assert!(
            has_special(&tok, marker),
            "missing special control {marker:?}"
        );
    }

    let prompt = tok.apply_chat_template(
        &[
            chat("system", "Be brief."),
            chat("user", "Hi"),
            chat("assistant", "Hello!"),
            chat("user", "Bye"),
        ],
        true,
    );
    let expected = format!(
        "{DS_BOS}{DS_SYS}Be brief.{DS_USER}Hi{DS_ASST}</think>Hello!{DS_EOS}{DS_USER}Bye{DS_ASST}</think>"
    );
    assert_eq!(prompt, expected);
}

#[test]
fn gemma4_mistral_ling3_and_hy4_tokenizer_markers_and_templates() {
    // Gemma 4.
    let gemma_tokens = [
        "<bos>",
        "<eos>",
        "<|turn>",
        "<turn|>",
        "<|channel>",
        "<channel|>",
    ];
    let gemma =
        tokenizer_from_tokens_typed("gemma4", &gemma_tokens, Some(1), Some(&[3, 3, 3, 3, 3, 3]));
    assert_eq!(gemma.eos_token_id, 1);
    assert_eq!(gemma.eot_token_id, Some(3));
    assert!(gemma.is_stop_token(1));
    assert!(gemma.is_stop_token(3));
    assert_eq!(gemma.reasoning_open_tag(), None);
    for marker in ["<|turn>", "<turn|>", "<|channel>", "<channel|>"] {
        assert!(has_special(&gemma, marker));
    }
    assert_eq!(
        gemma.apply_chat_template(
            &[
                chat("system", "Be concise."),
                chat("user", "Hi"),
                chat("assistant", "Hello!"),
                chat("user", "Bye"),
            ],
            true,
        ),
        "<|turn>system\nBe concise.<turn|>\n<|turn>user\nHi<turn|>\n<|turn>model\nHello!<turn|>\n<|turn>user\nBye<turn|>\n<|turn>model\n<|channel>thought\n<channel|>"
    );

    // Mistral / NemoChonk.
    let mistral_tokens = [
        "<unk>",
        "<s>",
        "</s>",
        "[INST]",
        "[/INST]",
        "[SYSTEM_PROMPT]",
        "[/SYSTEM_PROMPT]",
        "[MODEL_SETTINGS]",
        "[/MODEL_SETTINGS]",
        "[THINK]",
        "[/THINK]",
        "[TOOL_CALLS]",
        "[ARGS]",
        "[TOOL_RESULTS]",
        "[/TOOL_RESULTS]",
        "H",
        "i",
        "Hi",
    ];
    let mistral = tokenizer_from_tokens("gpt2", &mistral_tokens, None);
    assert_eq!(mistral.eos_token_id, 2);
    assert_eq!(mistral.eot_token_id, Some(2));
    assert!(mistral.is_stop_token(2));
    for marker in [
        "<s>",
        "</s>",
        "[INST]",
        "[/INST]",
        "[SYSTEM_PROMPT]",
        "[/SYSTEM_PROMPT]",
        "[MODEL_SETTINGS]",
        "[/MODEL_SETTINGS]",
        "[THINK]",
        "[/THINK]",
        "[TOOL_CALLS]",
        "[ARGS]",
        "[TOOL_RESULTS]",
        "[/TOOL_RESULTS]",
    ] {
        assert!(
            has_special(&mistral, marker),
            "missing Mistral control {marker}"
        );
    }
    assert_eq!(
        mistral.apply_chat_template(
            &[
                chat("system", "Be brief."),
                chat("user", "Hi"),
                chat("assistant", "Hello!"),
                chat("user", "Bye"),
            ],
            true,
        ),
        "<s>[SYSTEM_PROMPT]Be brief.[/SYSTEM_PROMPT][MODEL_SETTINGS]{\"reasoning_effort\": \"low\"}[/MODEL_SETTINGS][INST]Hi[/INST][THINK][/THINK]Hello!</s>[INST]Bye[/INST][THINK][/THINK]"
    );

    // Ling 3.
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
    ];
    let ling = tokenizer_from_tokens("gpt2", &ling_tokens, None);
    assert_eq!(ling.eos_token_id, 2);
    assert!(ling.is_stop_token(2));
    assert_eq!(ling.reasoning_open_tag(), Some("<think>"));
    for marker in [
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
    ] {
        assert!(has_special(&ling, marker), "missing Ling3 control {marker}");
    }
    assert_eq!(
        ling.apply_chat_template(
            &[
                chat("system", "Be brief."),
                chat("user", "Hi"),
                chat("assistant", "Hello!"),
                chat("user", "Bye"),
            ],
            true,
        ),
        "<role>SYSTEM</role>Be brief.\ndetailed thinking off<|role_end|><role>HUMAN</role>Hi<|role_end|><role>ASSISTANT</role>\n<think></think>Hello!<|role_end|><role>HUMAN</role>Bye<|role_end|><role>ASSISTANT</role>\n<think></think>"
    );

    // Hy 4.1 Flash.
    let hy_tokens = [
        HY_START,
        HY_MID,
        HY_END,
        HY_PAD,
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
        "<\u{FF5C}hy_image\u{2581}start:opensource\u{FF5C}>",
        "<\u{FF5C}hy_image\u{2581}end:opensource\u{FF5C}>",
    ];
    let hy = tokenizer_from_tokens("gpt2", &hy_tokens, None);
    assert_eq!(hy.eos_token_id, 2);
    assert_eq!(hy.eot_token_id, Some(2));
    assert!(hy.is_stop_token(2));
    assert_eq!(hy.reasoning_open_tag(), Some("<think:opensource>"));
    for marker in &hy_tokens {
        assert!(has_special(&hy, marker), "missing Hy4 control {marker}");
    }
    assert_eq!(
        hy.apply_chat_template(&[chat("user", "Hi")], true),
        format!(
            "{HY_START}system{HY_MID}{HY_RMODE}reasoning_effort:no_think{HY_END}{HY_START}user{HY_MID}Hi{HY_END}{HY_START}assistant{HY_MID}<think:opensource></think:opensource>"
        )
    );
    assert_eq!(
        hy.apply_chat_template_with_reasoning(&[chat("user", "Hi")], true, true),
        format!(
            "{HY_START}system{HY_MID}{HY_RMODE}reasoning_effort:high{HY_END}{HY_START}user{HY_MID}Hi{HY_END}{HY_START}assistant{HY_MID}<think:opensource>"
        )
    );
}

#[test]
fn streaming_decoder_preserves_split_utf8_across_skipped_specials_and_flush() {
    let tokens = ["</s>", "A", "<0xED>", "<0x95>", "<0x9C>", "<0xE4>"];
    let tok = tokenizer_from_tokens_typed("llama", &tokens, Some(0), Some(&[3, 1, 1, 1, 1, 1]));
    assert!(has_special(&tok, "</s>"));

    let mut dec = StreamingDecoder::new(&tok, true);
    assert_eq!(dec.push(0), "");
    assert_eq!(dec.push(1), "A");
    assert_eq!(dec.push(2), "");
    assert_eq!(dec.pending_len(), 1);
    // A skipped special token must not flush a partial multi-byte UTF-8 sequence.
    assert_eq!(dec.push(0), "");
    assert_eq!(dec.pending_len(), 1);
    assert_eq!(dec.push(3), "");
    assert_eq!(dec.push(4), "한");
    assert_eq!(dec.pending_len(), 0);
    assert_eq!(dec.flush(), "");

    // Incomplete trailing byte buffers until flush, which emits U+FFFD.
    assert_eq!(dec.push(5), "");
    assert_eq!(dec.pending_len(), 1);
    assert_eq!(dec.flush(), "\u{FFFD}");
    assert_eq!(dec.pending_len(), 0);

    // reset() clears any incomplete pending bytes without emitting them.
    assert_eq!(dec.push(5), "");
    dec.reset();
    assert_eq!(dec.pending_len(), 0);
    assert_eq!(dec.flush(), "");

    let mut non_skip = StreamingDecoder::new(&tok, false);
    assert_eq!(non_skip.push_batch(&[1, 2, 3, 4]), "A한");
    assert_eq!(non_skip.flush(), "");
}

#[test]
fn budget_ledger_zero_boundary_alias_and_overflow_invariants() {
    let graph = strix_halo_128gb(ProvenanceTag::VendorSpec);
    let mut ledger = BudgetLedger::new(&graph, false).unwrap();
    let host = AllocDomainId(0);
    let gtt = AllocDomainId(1);
    let nvme = AllocDomainId(3);
    let uma = BackingGroupId(0);
    let nvme_bg = BackingGroupId(1);

    ledger.verify_invariants().unwrap();

    assert!(matches!(
        ledger.try_reserve(
            &ReservationTxn::new().push(ReservationOp::AllocatePhysical {
                phys_id: PhysicalAllocId(1),
                domain: AllocDomainId(99),
                bytes: 1,
                kind: AllocationKind::Weight,
            })
        ),
        Err(BudgetRejectReason::InvalidDomain(AllocDomainId(99)))
    ));
    assert!(matches!(
        ledger.try_reserve(&ReservationTxn::new().push(ReservationOp::AttachAlias {
            phys_id: PhysicalAllocId(99),
            domain: host,
        })),
        Err(BudgetRejectReason::UnknownPhysicalAlloc(PhysicalAllocId(
            99
        )))
    ));

    // Zero-byte reservation is accepted and leaves accounting at zero.
    let zero_receipt = ledger
        .try_reserve(
            &ReservationTxn::new().push(ReservationOp::AllocatePhysical {
                phys_id: PhysicalAllocId(2),
                domain: host,
                bytes: 0,
                kind: AllocationKind::Scratch,
            }),
        )
        .unwrap();
    assert_eq!(ledger.backing_snapshot(uma).unwrap().total_used_bytes, 0);
    ledger.release(zero_receipt);
    ledger.verify_invariants().unwrap();

    // Exact dynamic domain-cap boundary: 512 + 512 succeeds, +1 fails, release reopens.
    ledger.apply_dynamic_domain_cap(gtt, 1024);
    let r1 = ledger
        .try_reserve(
            &ReservationTxn::new().push(ReservationOp::AllocatePhysical {
                phys_id: PhysicalAllocId(10),
                domain: gtt,
                bytes: 512,
                kind: AllocationKind::Weight,
            }),
        )
        .unwrap();
    let r2 = ledger
        .try_reserve(
            &ReservationTxn::new().push(ReservationOp::AllocatePhysical {
                phys_id: PhysicalAllocId(11),
                domain: gtt,
                bytes: 512,
                kind: AllocationKind::Weight,
            }),
        )
        .unwrap();
    assert!(matches!(
        ledger.try_reserve(&ReservationTxn::new().push(
            ReservationOp::AllocatePhysical {
                phys_id: PhysicalAllocId(12),
                domain: gtt,
                bytes: 1,
                kind: AllocationKind::Weight,
            }
        )),
        Err(BudgetRejectReason::DomainCapExhausted { domain, .. }) if domain == gtt
    ));
    ledger.release(r1);
    let r3 = ledger
        .try_reserve(
            &ReservationTxn::new().push(ReservationOp::AllocatePhysical {
                phys_id: PhysicalAllocId(13),
                domain: gtt,
                bytes: 512,
                kind: AllocationKind::Weight,
            }),
        )
        .unwrap();
    ledger.release(r2);
    ledger.release(r3);
    ledger.verify_invariants().unwrap();

    // Alias attach must reject cross-backing aliases.
    let r_phys = ledger
        .try_reserve(
            &ReservationTxn::new().push(ReservationOp::AllocatePhysical {
                phys_id: PhysicalAllocId(20),
                domain: host,
                bytes: 4096,
                kind: AllocationKind::Weight,
            }),
        )
        .unwrap();
    assert!(matches!(
        ledger.try_reserve(&ReservationTxn::new().push(ReservationOp::AttachAlias {
            phys_id: PhysicalAllocId(20),
            domain: nvme,
        })),
        Err(BudgetRejectReason::MismatchedAliasBacking { .. })
    ));
    ledger.release(r_phys);

    // Exact backing-cap boundary and scratch/staging release restoration.
    let small_bg = BackingGroupId(3);
    let scratch_domain = AllocDomainId(4);
    let mut small_graph = graph.clone();
    small_graph
        .backing_groups
        .push(dubu::tooling::topo::BackingGroup {
            id: small_bg,
            name: "small".to_owned(),
            kind: dubu::tooling::topo::BackingKind::CustomStorage,
            physical_bytes: 8192,
            os_reserved_bytes: 0,
            endurance_budget_bytes_per_day: None,
            allocatable_subregions: false,
            fast_interleaved_bytes: None,
            slow_tail_bytes: 0,
            provenance: ProvenanceTag::VendorSpec,
        });
    small_graph
        .alloc_domains
        .push(dubu::tooling::topo::AllocDomain {
            id: scratch_domain,
            name: "small_domain".to_owned(),
            backing: small_bg,
            alignment_bytes: 4096,
            domain_cap_bytes: None,
            pinned_dma_capable: false,
            direct_io_capable: false,
            supports_inline_bypass: false,
            virtual_addr_space: 9,
        });
    let mut small = BudgetLedger::new(&small_graph, false).unwrap();
    assert!(matches!(
        small.try_reserve(&ReservationTxn::new().push(ReservationOp::ReserveScratch {
            domain: scratch_domain,
            bytes: 8193,
        })),
        Err(BudgetRejectReason::BackingExhausted { .. })
    ));
    let sr = small
        .try_reserve(
            &ReservationTxn::new()
                .push(ReservationOp::AllocatePhysical {
                    phys_id: PhysicalAllocId(30),
                    domain: scratch_domain,
                    bytes: 4096,
                    kind: AllocationKind::Weight,
                })
                .push(ReservationOp::ReserveStaging {
                    domain: scratch_domain,
                    bytes: 4096,
                }),
        )
        .unwrap();
    assert_eq!(
        small.backing_snapshot(small_bg).unwrap().total_used_bytes,
        8192
    );
    small.release(sr);
    assert_eq!(
        small.backing_snapshot(small_bg).unwrap().total_used_bytes,
        0
    );
    small.verify_invariants().unwrap();

    // Overflow inside one transaction is rejected atomically.
    let mut ov = BudgetLedger::new(&graph, false).unwrap();
    ov.apply_dynamic_backing_cap(uma, u64::MAX);
    let ov_txn = ReservationTxn::new()
        .push(ReservationOp::AllocatePhysical {
            phys_id: PhysicalAllocId(40),
            domain: host,
            bytes: u64::MAX,
            kind: AllocationKind::Weight,
        })
        .push(ReservationOp::AllocatePhysical {
            phys_id: PhysicalAllocId(41),
            domain: host,
            bytes: u64::MAX,
            kind: AllocationKind::Weight,
        });
    assert!(matches!(
        ov.try_reserve(&ov_txn),
        Err(BudgetRejectReason::ArithmeticOverflow)
    ));
    assert_eq!(ov.backing_snapshot(uma).unwrap().total_used_bytes, 0);
    ov.verify_invariants().unwrap();
    let _ = (nvme_bg, GIB);
}

#[test]
fn object_catalog_prefix_refcounts_branch_invalidation_and_key_defaults() {
    let mut cat = ObjectCatalog::new();
    let base_key = ObjectKey::DenseProjection {
        layer: 0,
        proj_hash: 0xA5,
        tp_rank: 0,
    };
    cat.register(PlacementUnit::new(
        ObjectId(1),
        base_key.clone(),
        repr(1024),
    ))
    .unwrap();
    assert_eq!(cat.id_for_key(&base_key), Some(ObjectId(1)));
    assert_eq!(cat.units().count(), 1);
    assert!(matches!(
        cat.register(PlacementUnit::new(ObjectId(1), base_key, repr(1024))),
        Err(dubu::tooling::objects::ObjectError::DuplicateObject(
            ObjectId(1)
        ))
    ));
    assert!(matches!(
        cat.set_kv_state(ObjectId(99), KvState::Committed { epoch: 0 }),
        Err(dubu::tooling::objects::ObjectError::UnknownObject(
            ObjectId(99)
        ))
    ));

    let mut child = PlacementUnit::new(
        ObjectId(2),
        ObjectKey::QuantPlane {
            base_obj: ObjectId(1),
            plane_idx: 1,
            bit_range: (0, 2),
        },
        repr(1024),
    );
    child.refines = Some(RefinesDependency {
        base_obj: ObjectId(1),
        bit_range: (0, 2),
    });
    cat.register(child).unwrap();
    assert_eq!(
        cat.dependents_of(ObjectId(1)).collect::<Vec<_>>(),
        vec![ObjectId(2)]
    );

    let mut self_ref = PlacementUnit::new(
        ObjectId(3),
        ObjectKey::QuantPlane {
            base_obj: ObjectId(3),
            plane_idx: 0,
            bit_range: (0, 1),
        },
        repr(1024),
    );
    self_ref.refines = Some(RefinesDependency {
        base_obj: ObjectId(3),
        bit_range: (0, 1),
    });
    assert!(matches!(
        cat.register(self_ref),
        Err(dubu::tooling::objects::ObjectError::RefinementCycle(
            ObjectId(3)
        ))
    ));

    let mut orphan = PlacementUnit::new(
        ObjectId(4),
        ObjectKey::QuantPlane {
            base_obj: ObjectId(404),
            plane_idx: 0,
            bit_range: (0, 1),
        },
        repr(1024),
    );
    orphan.refines = Some(RefinesDependency {
        base_obj: ObjectId(404),
        bit_range: (0, 1),
    });
    assert!(matches!(
        cat.register(orphan),
        Err(dubu::tooling::objects::ObjectError::MissingBaseObject {
            obj: ObjectId(4),
            base: ObjectId(404),
        })
    ));

    let mut tail = PlacementUnit::new(
        ObjectId(5),
        ObjectKey::KvActiveTail {
            seq_id: 7,
            block_idx: 0,
        },
        repr(4096),
    );
    assert!(!tail.allow_storage_spill);
    tail.allow_storage_spill = true;
    assert!(matches!(
        cat.register(tail),
        Err(dubu::tooling::objects::ObjectError::SpillForbidden(
            ObjectId(5)
        ))
    ));

    // Prefix refcounts increment on registration and saturate at zero on release.
    for id in [10u64, 11] {
        cat.register(PlacementUnit::new(
            ObjectId(id),
            ObjectKey::KvPrefixBlock {
                prefix_hash: 0xDEAD,
                layer_group: 0,
            },
            repr(1024),
        ))
        .unwrap();
    }
    assert_eq!(cat.prefix_refcount(0xDEAD), 2);
    cat.retain_prefix(0xDEAD);
    assert_eq!(cat.prefix_refcount(0xDEAD), 3);
    assert_eq!(cat.release_prefix(0xDEAD), 2);
    assert_eq!(cat.release_prefix(0xDEAD), 1);
    assert_eq!(cat.release_prefix(0xDEAD), 0);
    assert_eq!(cat.prefix_refcount(0xDEAD), 0);
    assert_eq!(cat.release_prefix(0x9999), 0);

    // Speculative branch membership is cleaned up when states change or are invalidated.
    let tail_id = ObjectId(20);
    cat.register(PlacementUnit::new(
        tail_id,
        ObjectKey::KvActiveTail {
            seq_id: 7,
            block_idx: 1,
        },
        repr(1024),
    ))
    .unwrap();
    assert_eq!(cat.kv_state(tail_id), Some(KvState::Draft));
    cat.set_kv_state(
        tail_id,
        KvState::Speculative {
            parent_epoch: 1,
            branch_id: 9,
        },
    )
    .unwrap();
    cat.set_kv_state(
        tail_id,
        KvState::Speculative {
            parent_epoch: 1,
            branch_id: 10,
        },
    )
    .unwrap();
    assert!(cat.invalidate_branch(9).is_empty());
    assert_eq!(cat.invalidate_branch(10), vec![tail_id]);
    assert!(cat.invalidate_branch(10).is_empty());
    assert_eq!(cat.kv_state(tail_id), Some(KvState::Invalidated));

    let ckpt = RecurrentCheckpointMeta {
        seq_id: 7,
        epoch: 1,
        branch_id: 0,
        byte_len: 512,
    };
    cat.register_checkpoint(ckpt);
    assert_eq!(cat.checkpoint(7, 1, 0), Some(ckpt));
    cat.register_checkpoint(RecurrentCheckpointMeta {
        byte_len: 1024,
        ..ckpt
    });
    assert_eq!(cat.checkpoint(7, 1, 0).map(|m| m.byte_len), Some(1024));
    assert_eq!(cat.checkpoint(7, 2, 0), None);

    for (key, mutable, spill) in [
        (
            ObjectKey::DenseProjection {
                layer: 1,
                proj_hash: 1,
                tp_rank: 0,
            },
            ObjectMutability::Immutable,
            true,
        ),
        (
            ObjectKey::MoeExpertPack {
                layer: 1,
                expert_id: 2,
            },
            ObjectMutability::Immutable,
            true,
        ),
        (
            ObjectKey::KvPrefixBlock {
                prefix_hash: 1,
                layer_group: 1,
            },
            ObjectMutability::Immutable,
            true,
        ),
        (
            ObjectKey::KvActiveTail {
                seq_id: 1,
                block_idx: 0,
            },
            ObjectMutability::MutableSingleWriter,
            false,
        ),
        (
            ObjectKey::RecurrentCheckpoint {
                seq_id: 1,
                epoch: 0,
                branch_id: 0,
            },
            ObjectMutability::Immutable,
            true,
        ),
        (
            ObjectKey::EphemeralScratch {
                arena_id: 1,
                slot: 2,
            },
            ObjectMutability::Ephemeral,
            false,
        ),
        (
            ObjectKey::LookupTableChunk {
                table_id: 1,
                chunk_idx: 0,
            },
            ObjectMutability::Immutable,
            true,
        ),
    ] {
        assert_eq!(key.default_mutability(), mutable);
        assert_eq!(key.default_allow_storage_spill(), spill);
    }
}

#[test]
fn kv_config_validation_persistence_hashes_and_pool_allocator_boundaries() {
    let profile = DeviceProfile::for_strix_halo("gfx1151", "hip", 32, 65536, true);

    assert!(matches!(
        KvCacheConfig::heterogeneous(&profile, Vec::new(), 64, KvDType::Q8),
        Err(KvError::InvalidConfig(_))
    ));
    assert!(matches!(
        KvCacheConfig::heterogeneous(
            &profile,
            vec![LayerKvSpec::standard(1, 16)],
            64,
            KvDType::Q8
        ),
        Err(KvError::InvalidConfig(_))
    ));
    assert!(matches!(
        KvCacheConfig::heterogeneous(
            &profile,
            vec![LayerKvSpec::standard(1, 7)],
            64,
            KvDType::F16
        ),
        Err(KvError::InvalidConfig(_))
    ));
    assert!(matches!(
        KvCacheConfig::heterogeneous(
            &profile,
            vec![LayerKvSpec::standard(0, 32)],
            64,
            KvDType::Q8
        ),
        Err(KvError::InvalidConfig(_))
    ));
    assert!(matches!(
        KvCacheConfig::heterogeneous(
            &profile,
            vec![
                LayerKvSpec::recurrent(),
                LayerKvSpec {
                    shared_source: Some(0),
                    ..LayerKvSpec::standard(1, 32)
                }
            ],
            64,
            KvDType::Q8
        ),
        Err(KvError::InvalidConfig(_))
    ));
    assert!(matches!(
        KvCacheConfig::heterogeneous(
            &profile,
            vec![LayerKvSpec::mla_latent(128)],
            64,
            KvDType::K4V3
        ),
        Err(KvError::InvalidConfig(_))
    ));

    let min_cfg =
        KvCacheConfig::heterogeneous(&profile, vec![LayerKvSpec::standard(1, 8)], 0, KvDType::F16)
            .unwrap();
    assert_eq!(min_cfg.max_blocks, 4);
    assert_eq!(min_cfg.block_size, 16);
    let sixty_four = KvCacheConfig::heterogeneous(
        &profile,
        vec![LayerKvSpec::standard(1, 32)],
        64,
        KvDType::Q8,
    )
    .unwrap();
    assert_eq!(sixty_four.max_blocks, 4);
    let sixty_five = KvCacheConfig::heterogeneous(
        &profile,
        vec![LayerKvSpec::standard(1, 32)],
        65,
        KvDType::Q8,
    )
    .unwrap();
    assert_eq!(sixty_five.max_blocks, 5);

    assert_eq!(KvDType::parse(" F16 ").unwrap().name(), "f16");
    assert_eq!(KvDType::parse("K4V3").unwrap().name(), "k4v3");
    assert!(matches!(
        KvDType::parse("q2"),
        Err(KvError::InvalidConfig(_))
    ));
    assert!(KvDType::Q4.uses_fwht());
    assert!(KvDType::K4V3.is_asymmetric_v3());
    assert_eq!(KvDType::K4V3.v_q_bits(), 3);
    assert_eq!(KvDType::K4V2.v_q_bits(), 2);
    assert_eq!(KvDType::F16.min_words_per_head(128), 64);
    assert_eq!(KvDType::Q8.min_words_per_head(128), 36);
    assert_eq!(KvDType::Q4.min_words_per_head(128), 17);
    assert_eq!(KvDType::K4V3.v_min_words_per_head(128), 13);
    assert_eq!(KvDType::K4V2.v_min_words_per_head(128), 9);

    let hash_a = compute_layer_specs_hash(&sixty_four);
    assert_eq!(hash_a, compute_layer_specs_hash(&sixty_four));
    // Capacity is excluded from the layer-spec hash; geometry and dtype changes are not.
    assert_eq!(hash_a, compute_layer_specs_hash(&sixty_five));
    let f16 = KvCacheConfig::heterogeneous(
        &profile,
        vec![LayerKvSpec::standard(1, 32)],
        64,
        KvDType::F16,
    )
    .unwrap();
    assert_ne!(hash_a, compute_layer_specs_hash(&f16));
    let manifest = KvManifest::empty("fp".to_owned(), &sixty_four, 64, 64);
    assert_eq!(manifest.schema_version, 1);
    assert_eq!(manifest.kv_dtype, "q8");
    assert_eq!(manifest.layer_specs_hash, hash_a);
    assert_eq!(manifest.block_size, 16);
    assert_eq!(manifest.next_offset, 0);
    assert_eq!(crc32(b"123456789"), 0xCBF4_3926);
    assert_eq!(crc32(b""), 0);

    let mut alloc = PoolAllocator::new();
    assert!(alloc.verify_conservation().is_ok());
    assert!(matches!(
        alloc.allocate(AllocDomainId(0), 1, 1),
        Err(AllocError::UnknownDomain(AllocDomainId(0)))
    ));
    alloc.register_domain(AllocDomainId(0), 0);
    let zero = alloc.stats(AllocDomainId(0)).unwrap();
    assert_eq!(
        (zero.capacity_bytes, zero.allocated_bytes, zero.free_bytes),
        (0, 0, 0)
    );
    assert_eq!(zero.free_segments, 0);
    assert!(matches!(
        alloc.allocate(AllocDomainId(0), 1, 1),
        Err(AllocError::OutOfSpace { .. })
    ));

    let dom = AllocDomainId(1);
    alloc.register_domain(dom, 64);
    let a = alloc.allocate(dom, 16, 32).unwrap();
    let b = alloc.allocate(dom, 16, 32).unwrap();
    assert_eq!((a, b), (0, 32));
    assert!(alloc.verify_conservation().is_ok());
    assert!(alloc.free_slot(dom, a, 16).is_ok());
    assert!(alloc.free_slot(dom, b, 16).is_ok());
    let st = alloc.stats(dom).unwrap();
    assert_eq!(
        (st.allocated_bytes, st.free_bytes, st.free_segments),
        (0, 64, 1)
    );
    assert!(matches!(
        alloc.free_slot(dom, 0, 16),
        Err(AllocError::InvalidFree { .. })
    ));
    assert!(matches!(
        alloc.free_slot(dom, 64, 1),
        Err(AllocError::InvalidFree { .. })
    ));
    assert!(alloc.verify_conservation().is_ok());
}

#[test]
fn residency_deterministic_eviction_and_missing_object_boundaries() {
    fn run_scenario() -> (u64, usize, u64, Vec<u64>) {
        let graph = strix_halo_128gb(ProvenanceTag::VendorSpec);
        let mut ledger = BudgetLedger::new(&graph, false).unwrap();
        let mut catalog = ObjectCatalog::new();
        for id in 1..=4u64 {
            catalog
                .register(PlacementUnit::new(
                    ObjectId(id),
                    ObjectKey::DenseProjection {
                        layer: 0,
                        proj_hash: id,
                        tp_rank: 0,
                    },
                    repr(4096),
                ))
                .unwrap();
        }
        let mut eng = ResidencyEngine::new(&graph);
        for id in 1..=4u64 {
            let inst = eng
                .allocate_resident(
                    ObjectId(id),
                    AllocDomainId(0),
                    4096,
                    4096,
                    AllocationKind::Weight,
                    false,
                    &catalog,
                    &mut ledger,
                )
                .unwrap();
            eng.stamp_use(
                inst,
                FenceToken {
                    queue_id: QueueId(0),
                    value: 1,
                },
            );
        }
        let mut hal = TestQueue {
            qid: QueueId(0),
            val: 0,
        };
        assert_eq!(
            eng.evict_for_bytes(AllocDomainId(0), 0, &hal, &mut ledger)
                .unwrap(),
            0
        );
        let evicted = eng
            .evict_for_bytes(AllocDomainId(0), 8192, &hal, &mut ledger)
            .unwrap();
        let pending = eng.poll_reclaim(&hal, &mut ledger);
        assert_eq!(pending.reclaimed_slots, 0);
        assert_eq!(pending.still_pending, 2);
        hal.val = 1;
        let reclaimed = eng.poll_reclaim(&hal, &mut ledger);
        assert_eq!(reclaimed.reclaimed_slots, 2);
        assert_eq!(reclaimed.reclaimed_bytes, 8192);
        assert_eq!(reclaimed.still_pending, 0);
        let remaining: Vec<u64> = (1..=4u64)
            .filter(|&id| {
                eng.is_resident_in_accessible_domain(ObjectId(id), AllocDomainId(0), &graph)
            })
            .collect();
        (
            evicted,
            reclaimed.reclaimed_slots,
            reclaimed.reclaimed_bytes,
            remaining,
        )
    }

    let first = run_scenario();
    let second = run_scenario();
    assert_eq!(first, second);
    assert_eq!(first.0, 8192);
    assert_eq!(first.3, vec![3, 4]);

    let graph = strix_halo_128gb(ProvenanceTag::VendorSpec);
    let ledger = BudgetLedger::new(&graph, false).unwrap();
    let mut eng = ResidencyEngine::new(&graph);
    assert!(matches!(
        eng.acquire_lease(
            ObjectId(999),
            AllocDomainId(0),
            AccessMode::ReadShared,
            &ObjectCatalog::new(),
            &graph
        ),
        Err(ResidencyError::NotResident(ObjectId(999)))
    ));
    let stale = InstanceRef {
        id: 999,
        generation: 1,
    };
    assert!(!eng.retire_instance(stale));
    assert!(!eng.cancel_generation(stale));
    eng.stamp_use(
        stale,
        FenceToken {
            queue_id: QueueId(0),
            value: 1,
        },
    );
    assert_eq!(eng.retire_queue_len(), 0);
    assert_eq!(eng.stats().live_instances, 0);
    ledger.verify_invariants().unwrap();
}

#[test]
fn scheduler_bounds_prefill_grouping_epoch_and_rollback_invariants() {
    assert!(group_prefill_tokens_by_expert(&[]).is_empty());
    let grouped = group_prefill_tokens_by_expert(&[&[0, 1], &[1, 2], &[0]]);
    assert_eq!(grouped.len(), 3);
    assert_eq!(grouped[0].expert_id, 0);
    assert_eq!(grouped[0].token_indices, vec![0, 2]);
    assert_eq!(grouped[1].expert_id, 1);
    assert_eq!(grouped[1].token_indices, vec![0, 1]);
    assert_eq!(grouped[2].expert_id, 2);
    assert_eq!(grouped[2].token_indices, vec![1]);

    let graph = strix_halo_128gb(ProvenanceTag::VendorSpec);
    let mut sched = build_scheduler(&graph, 2, 2);
    let mut q = TestQueue {
        qid: QueueId(0),
        val: 0,
    };
    let hal = TestQueue {
        qid: QueueId(0),
        val: 0,
    };

    assert!(matches!(
        sched.step_decode(
            &DecodeStepInput {
                seq_slot: 2,
                kv_tail_offset: 0,
                routed_experts: &[0],
            },
            &mut q,
            &hal,
        ),
        Err(SchedError::SlotOutOfRange { slot: 2, cap: 2 })
    ));
    assert!(matches!(
        sched.step_decode(
            &DecodeStepInput {
                seq_slot: 0,
                kv_tail_offset: 0,
                routed_experts: &[0, 1, 2],
            },
            &mut q,
            &hal,
        ),
        Err(SchedError::RouteOutOfRange { len: 3, cap: 2 })
    ));
    let outcome = sched
        .step_decode(
            &DecodeStepInput {
                seq_slot: 1,
                kv_tail_offset: 32,
                routed_experts: &[0, 9],
            },
            &mut q,
            &hal,
        )
        .unwrap();
    assert_eq!(outcome.epoch_id, 1);
    assert_eq!(outcome.dispatched_slots, 2);
    assert_eq!(outcome.last_fence.value, 1);
    assert_eq!(outcome.cpu_fallback_experts, 1);
    assert_eq!(sched.decode_meta.kv_tail_offsets[1], 32);

    let mut next_tmpl = (*sched.template).clone();
    next_tmpl.epoch_id = 5;
    sched.recompile_epoch(Arc::new(next_tmpl));
    assert_eq!(sched.active_epoch(), 5);

    // Rollback invalidates branch KV objects, cancels tracked instances, and sees checkpoints.
    let mut catalog = ObjectCatalog::new();
    for block in [1u32, 2] {
        let id = ObjectId(100 + block as u64);
        catalog
            .register(PlacementUnit::new(
                id,
                ObjectKey::KvActiveTail {
                    seq_id: 77,
                    block_idx: block,
                },
                repr(4096),
            ))
            .unwrap();
        catalog
            .set_kv_state(
                id,
                KvState::Speculative {
                    parent_epoch: 4,
                    branch_id: 3,
                },
            )
            .unwrap();
    }
    catalog.register_checkpoint(RecurrentCheckpointMeta {
        seq_id: 77,
        epoch: 4,
        branch_id: 0,
        byte_len: 8192,
    });
    let inst_a = sched
        .residency
        .allocate_resident(
            ObjectId(101),
            AllocDomainId(0),
            4096,
            4096,
            AllocationKind::KvPrefix,
            false,
            &catalog,
            &mut sched.ledger,
        )
        .unwrap();
    let inst_b = sched
        .residency
        .allocate_resident(
            ObjectId(102),
            AllocDomainId(0),
            4096,
            4096,
            AllocationKind::KvPrefix,
            false,
            &catalog,
            &mut sched.ledger,
        )
        .unwrap();
    sched.track_speculative_instance(77, 3, inst_a);
    sched.track_speculative_instance(77, 3, inst_b);

    let report = sched.rollback_speculative_branch(&mut catalog, 77, 3, 4);
    assert_eq!(report.seq_id, 77);
    assert_eq!(report.branch_id, 3);
    assert_eq!(
        report.invalidated_kv_objects,
        vec![ObjectId(101), ObjectId(102)]
    );
    assert_eq!(report.cancelled_instances, 2);
    assert!(report.restored_checkpoint);
    assert_eq!(catalog.kv_state(ObjectId(101)), Some(KvState::Invalidated));
    assert_eq!(catalog.kv_state(ObjectId(102)), Some(KvState::Invalidated));

    let repeat = sched.rollback_speculative_branch(&mut catalog, 77, 3, 4);
    assert!(repeat.invalidated_kv_objects.is_empty());
    assert_eq!(repeat.cancelled_instances, 0);
    assert!(repeat.restored_checkpoint);
}

#[test]
fn bench_schema_and_gate_preset_provenance_invariants() {
    assert_eq!(SCHEMA_VERSION, 1);
    let slo = SloConfig::default();
    assert!(slo.ttft_ms > 0.0 && slo.itl_p95_ms > 0.0 && slo.tpot_ms > 0.0);
    assert_eq!(finite_or_zero(f64::NAN), 0.0);
    assert_eq!(finite_or_zero(f64::INFINITY), 0.0);
    assert_eq!(finite_or_zero(f64::NEG_INFINITY), 0.0);
    assert_eq!(finite_or_zero(1.25), 1.25);
    let (utc, nanos) = format_utc_now();
    assert_eq!(utc.len(), 20);
    assert!(utc.ends_with('Z'));
    assert!(nanos < 1_000_000_000);

    let run = BenchmarkRun::new("baseline", base_provenance());
    assert_eq!(run.schema_version, SCHEMA_VERSION);
    assert_eq!(run.label, "baseline");
    assert!(run.memory.is_none());
    assert!(run.perf.is_none());
    assert!(run.quant.is_none());
    assert!(run.behavioral.is_none());
    assert!(run.external.is_empty());
    let run_prefix = run.created_utc.replace(':', "");
    assert!(run.run_id.starts_with(&run_prefix));
    let suffix = run.run_id.rsplit('-').next().unwrap();
    assert_eq!(suffix.len(), 8);
    assert!(suffix.chars().all(|c| c.is_ascii_hexdigit()));
    let roundtrip: BenchmarkRun =
        serde_json::from_value(serde_json::to_value(&run).unwrap()).unwrap();
    assert_eq!(
        serde_json::to_value(&roundtrip).unwrap(),
        serde_json::to_value(&run).unwrap()
    );

    let aliases = [
        ("strict", GatePreset::StrictQuant),
        ("strict-quant", GatePreset::StrictQuant),
        ("prod-4bit", GatePreset::Production4Bit),
        ("production-4bit", GatePreset::Production4Bit),
        ("anti-collapse", GatePreset::Production4Bit),
        ("sub4", GatePreset::Sub4BitQuant),
        ("sub4bit", GatePreset::Sub4BitQuant),
        ("sub4bit-quant", GatePreset::Sub4BitQuant),
        ("kv", GatePreset::KvQuant),
        ("kv-quant", GatePreset::KvQuant),
        ("parity", GatePreset::EngineParity),
        ("ENGINE-PARITY", GatePreset::EngineParity),
    ];
    for (alias, expected) in aliases {
        assert_eq!(GatePreset::parse(alias).unwrap(), expected);
    }
    assert!(GatePreset::parse("unknown").is_err());

    let strict = GatePolicy::from_preset(GatePreset::StrictQuant);
    let prod = GatePolicy::from_preset(GatePreset::Production4Bit);
    let sub4 = GatePolicy::from_preset(GatePreset::Sub4BitQuant);
    let kv = GatePolicy::from_preset(GatePreset::KvQuant);
    let parity = GatePolicy::from_preset(GatePreset::EngineParity);
    assert_eq!(strict.name, "strict-quant");
    assert_eq!(prod.name, "prod-4bit");
    assert_eq!(sub4.name, "sub4bit-quant");
    assert_eq!(kv.name, "kv-quant");
    assert_eq!(parity.name, "engine-parity");
    assert!(strict.max_ppl_rel_increase.unwrap() < prod.max_ppl_rel_increase.unwrap());
    assert!(prod.max_ppl_rel_increase.unwrap() < sub4.max_ppl_rel_increase.unwrap());
    assert!(kv.max_kld_mean.unwrap() < strict.max_kld_mean.unwrap());
    assert!(parity.max_kld_mean.unwrap() < kv.max_kld_mean.unwrap());
    assert!(kv.allow_kv_change);
    assert!(!strict.allow_kv_change);
    assert!(parity.allow_engine_change && parity.allow_backend_change);
    assert!(!strict.allow_engine_change && !strict.allow_backend_change);

    let base = run;
    let cand_prov = base_provenance();
    let cand = BenchmarkRun::new("candidate", cand_prov);
    let report = compare_runs(&base, &cand, &strict, &ProvenanceCheckOptions::default());
    assert!(report.provenance_ok);
    assert!(report.passed);
    assert_eq!(report.gate_checks.len(), 1);
    assert_eq!(report.gate_checks[0].name, "provenance_match");

    let mut kv_changed = base_provenance();
    kv_changed.kv_dtype = Some("q4".to_owned());
    let kv_run = BenchmarkRun::new("kv-q4", kv_changed);
    let strict_kv = compare_runs(&base, &kv_run, &strict, &ProvenanceCheckOptions::default());
    assert!(!strict_kv.provenance_ok);
    assert!(!strict_kv.passed);
    assert!(
        strict_kv
            .provenance_issues
            .iter()
            .any(|s| s.contains("kv_dtype differs"))
    );
    let kv_ok = compare_runs(&base, &kv_run, &kv, &ProvenanceCheckOptions::default());
    assert!(kv_ok.provenance_ok);
    assert!(kv_ok.passed);
    let override_kv = compare_runs(
        &base,
        &kv_run,
        &strict,
        &ProvenanceCheckOptions {
            allow_kv_change: true,
            ..Default::default()
        },
    );
    assert!(override_kv.provenance_ok);

    let mut engine_changed = base_provenance();
    engine_changed.engine_kind = "native-v2".to_owned();
    engine_changed.backend = "cpu".to_owned();
    let engine_run = BenchmarkRun::new("engine-v2", engine_changed);
    let strict_engine = compare_runs(
        &base,
        &engine_run,
        &strict,
        &ProvenanceCheckOptions::default(),
    );
    assert!(!strict_engine.provenance_ok);
    assert!(
        strict_engine
            .provenance_issues
            .iter()
            .any(|s| s.contains("engine_kind differs"))
    );
    assert!(
        strict_engine
            .provenance_issues
            .iter()
            .any(|s| s.contains("backend differs"))
    );
    let parity_engine = compare_runs(
        &base,
        &engine_run,
        &parity,
        &ProvenanceCheckOptions::default(),
    );
    assert!(parity_engine.provenance_ok);
    assert!(parity_engine.passed);

    let mut metadata_changed = base_provenance();
    metadata_changed.tokenizer_sha256 = Some("tok-sha-2".to_owned());
    metadata_changed.chat_template_sha256 = Some("tpl-sha-2".to_owned());
    metadata_changed.max_context_len = Some(16_384);
    metadata_changed
        .corpus_sha256
        .insert("prose".to_owned(), "ffff0000".to_owned());
    let mut scope_run = BenchmarkRun::new("metadata", metadata_changed);
    scope_run.scope = Some(EvalScopeMeta {
        scope: EvalScope::Partial,
        original_n_layers: 4,
        loaded_n_layers: 2,
        selected_layers: vec![0, 1],
    });
    let mut base_scoped = base.clone();
    base_scoped.scope = Some(EvalScopeMeta {
        scope: EvalScope::Full,
        original_n_layers: 4,
        loaded_n_layers: 4,
        selected_layers: vec![0, 1, 2, 3],
    });
    let metadata_report = compare_runs(
        &base_scoped,
        &scope_run,
        &strict,
        &ProvenanceCheckOptions::default(),
    );
    assert!(!metadata_report.provenance_ok);
    let issues = &metadata_report.provenance_issues;
    assert!(
        issues
            .iter()
            .any(|s| s.contains("corpus SHA-256 maps differ"))
    );
    assert!(
        issues
            .iter()
            .any(|s| s.contains("tokenizer SHA-256 differs"))
    );
    assert!(
        issues
            .iter()
            .any(|s| s.contains("chat_template SHA-256 differs"))
    );
    assert!(issues.iter().any(|s| s.contains("max_context_len differs")));
    assert!(issues.iter().any(|s| s.contains("loaded_n_layers differs")));
}

#[test]
fn bench_corpora_hashing_preparation_and_resolution_invariants() {
    let builtin = builtin_corpora();
    assert_eq!(builtin.len(), 5);
    let domains: Vec<&str> = builtin.iter().map(|c| c.domain.as_str()).collect();
    assert_eq!(
        domains,
        vec!["prose", "code", "reasoning", "chat", "multilingual"]
    );
    for corpus in &builtin {
        assert!(!corpus.text.is_empty());
        assert_eq!(corpus.sha256, sha256_bytes(corpus.text.as_bytes()));
    }
    assert_eq!(builtin.iter().filter(|c| c.chat_templated).count(), 1);
    let map = corpus_hash_map(&builtin);
    assert_eq!(map.len(), 5);
    for corpus in &builtin {
        assert_eq!(map.get(&corpus.domain), Some(&corpus.sha256));
    }

    assert_eq!(
        prepare_corpus_text(&builtin[0], |_| panic!("raw corpus must not format")),
        builtin[0].text
    );
    let chat_corpus = builtin.iter().find(|c| c.chat_templated).unwrap();
    let formatted = prepare_corpus_text(chat_corpus, |msgs| format!("{}:", msgs.len()));
    assert_eq!(formatted.matches("2:").count(), 3);
    assert_eq!(formatted.lines().count(), 3);

    let resolved_builtin = resolve_corpora(&[]).unwrap();
    assert_eq!(corpus_hash_map(&resolved_builtin), map);

    let calibration = calibration_corpora();
    assert_eq!(calibration.len(), 6);
    assert_eq!(
        calibration
            .iter()
            .map(|c| c.domain.as_str())
            .collect::<Vec<_>>(),
        vec![
            "agentic_code",
            "reasoning_think",
            "json_tool_schema",
            "long_context_synthesis",
            "prose_encyclopedic",
            "multilingual_10plus",
        ]
    );
    for corpus in &calibration {
        assert_eq!(corpus.sha256, sha256_bytes(corpus.text.as_bytes()));
        assert!(!map.values().any(|h| h == &corpus.sha256));
    }
    let resolved_cal = resolve_calibration_corpora(&[]).unwrap();
    assert_eq!(
        corpus_hash_map(&resolved_cal),
        corpus_hash_map(&calibration)
    );

    let prompts = default_greedy_prompts();
    assert_eq!(prompts.len(), 10);
    let ids: std::collections::BTreeSet<&str> = prompts.iter().map(|p| p.id.as_str()).collect();
    assert_eq!(ids.len(), prompts.len());
    assert!(
        prompts
            .iter()
            .all(|p| !p.prompt.is_empty() && p.messages.len() == 1)
    );

    let dir = tempfile::tempdir().unwrap();
    let path = dir.path().join("chat.txt");
    let text = "USER: hi\nASSISTANT: hello\n";
    std::fs::write(&path, text).unwrap();
    let resolved = resolve_corpora(&[("chat".to_owned(), path.clone())]).unwrap();
    assert_eq!(resolved.len(), 1);
    assert_eq!(resolved[0].domain, "chat");
    assert!(resolved[0].chat_templated);
    assert_eq!(resolved[0].sha256, sha256_bytes(text.as_bytes()));
    assert_eq!(resolved[0].source, path.display().to_string());
    assert!(resolve_corpora(&[("missing".to_owned(), dir.path().join("nope.txt"))]).is_err());
}
