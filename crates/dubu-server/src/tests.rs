use super::*;
use crate::state::is_fatal_device_error;
use dubu::tooling::core::quantize_q4_k_row;
use dubu::tooling::engine::LoraDtype;
use dubu::tooling::gguf::{GgmlType, GgufValue, GgufWriter};
use dubu::tooling::kernels::{BackendPreference, Device};
use dubu::tooling::kv::KvDType;
use serde_json::{Value, json};
use std::sync::Arc;
use std::sync::atomic::Ordering;
use tokio::io::{AsyncReadExt, AsyncWriteExt};
use tokio::net::TcpStream;

fn write_tiny_qwen3_gguf(path: &std::path::Path) {
    let hidden = 256usize;
    let inter = 512usize;
    let n_heads = 4usize;
    let n_kv_heads = 2usize;
    let head_dim = 64usize;
    let vocab = 32usize;

    let mk = |seed: f32, r: usize, c: usize| -> Vec<u8> {
        let mut out = Vec::new();
        for row in 0..r {
            let vals: Vec<f32> = (0..c)
                .map(|col| ((row * c + col) as f32 * seed).sin() * 0.1)
                .collect();
            out.extend_from_slice(&quantize_q4_k_row(&vals).unwrap());
        }
        out
    };
    let mv = |len: usize| -> Vec<u8> { bytemuck::cast_slice(&vec![1.0f32; len]).to_vec() };

    let emb = mk(0.02, vocab, hidden);
    let out_w = mk(0.03, vocab, hidden);
    let out_n = mv(hidden);
    let an = mv(hidden);
    let q = mk(0.011, n_heads * head_dim, hidden);
    let k = mk(0.012, n_kv_heads * head_dim, hidden);
    let v = mk(0.013, n_kv_heads * head_dim, hidden);
    let qn = mv(head_dim);
    let kn = mv(head_dim);
    let o = mk(0.014, hidden, n_heads * head_dim);
    let fnm = mv(hidden);
    let fg = mk(0.015, inter, hidden);
    let fu = mk(0.016, inter, hidden);
    let fd = mk(0.017, hidden, inter);

    let tokens: Vec<GgufValue> = (0..vocab)
        .map(|i| {
            if i == 0 {
                GgufValue::String("<|im_start|>".into())
            } else if i == 1 {
                GgufValue::String("<|im_end|>".into())
            } else {
                GgufValue::String(format!("t{i}"))
            }
        })
        .collect();

    let mut w = GgufWriter::new();
    w.add_kv("general.architecture", GgufValue::String("qwen3".into()));
    w.add_kv("qwen3.block_count", GgufValue::U32(1));
    w.add_kv("qwen3.embedding_length", GgufValue::U32(hidden as u32));
    w.add_kv("qwen3.feed_forward_length", GgufValue::U32(inter as u32));
    w.add_kv("qwen3.attention.head_count", GgufValue::U32(n_heads as u32));
    w.add_kv(
        "qwen3.attention.head_count_kv",
        GgufValue::U32(n_kv_heads as u32),
    );
    w.add_kv(
        "qwen3.attention.key_length",
        GgufValue::U32(head_dim as u32),
    );
    w.add_kv("tokenizer.ggml.model", GgufValue::String("gpt2".into()));
    w.add_kv("tokenizer.ggml.tokens", GgufValue::Array(tokens));
    w.add_kv("tokenizer.ggml.eos_token_id", GgufValue::U32(1));

    w.add_tensor(
        "token_embd.weight",
        vec![hidden, vocab],
        GgmlType::Q4_K,
        &emb,
    );
    w.add_tensor("output.weight", vec![hidden, vocab], GgmlType::Q4_K, &out_w);
    w.add_tensor("output_norm.weight", vec![hidden], GgmlType::F32, &out_n);
    w.add_tensor("blk.0.attn_norm.weight", vec![hidden], GgmlType::F32, &an);
    w.add_tensor(
        "blk.0.attn_q.weight",
        vec![hidden, n_heads * head_dim],
        GgmlType::Q4_K,
        &q,
    );
    w.add_tensor(
        "blk.0.attn_k.weight",
        vec![hidden, n_kv_heads * head_dim],
        GgmlType::Q4_K,
        &k,
    );
    w.add_tensor(
        "blk.0.attn_v.weight",
        vec![hidden, n_kv_heads * head_dim],
        GgmlType::Q4_K,
        &v,
    );
    w.add_tensor(
        "blk.0.attn_q_norm.weight",
        vec![head_dim],
        GgmlType::F32,
        &qn,
    );
    w.add_tensor(
        "blk.0.attn_k_norm.weight",
        vec![head_dim],
        GgmlType::F32,
        &kn,
    );
    w.add_tensor(
        "blk.0.attn_output.weight",
        vec![n_heads * head_dim, hidden],
        GgmlType::Q4_K,
        &o,
    );
    w.add_tensor("blk.0.ffn_norm.weight", vec![hidden], GgmlType::F32, &fnm);
    w.add_tensor(
        "blk.0.ffn_gate.weight",
        vec![hidden, inter],
        GgmlType::Q4_K,
        &fg,
    );
    w.add_tensor(
        "blk.0.ffn_up.weight",
        vec![hidden, inter],
        GgmlType::Q4_K,
        &fu,
    );
    w.add_tensor(
        "blk.0.ffn_down.weight",
        vec![inter, hidden],
        GgmlType::Q4_K,
        &fd,
    );
    w.write_to(path).unwrap();
}

async fn http_req(
    addr: std::net::SocketAddr,
    method: &str,
    path: &str,
    body: Option<&str>,
) -> String {
    let mut stream = TcpStream::connect(addr).await.unwrap();
    let payload = body.unwrap_or("");
    let req = format!(
        "{method} {path} HTTP/1.1\r\nHost: {addr}\r\nContent-Type: application/json\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{payload}",
        payload.len()
    );
    stream.write_all(req.as_bytes()).await.unwrap();
    let mut resp = String::new();
    stream.read_to_string(&mut resp).await.unwrap();
    resp
}

#[tokio::test]
async fn server_appliance_and_openai_endpoints_work() {
    let gguf_path = std::env::temp_dir().join("dubu_server_test_model.gguf");
    write_tiny_qwen3_gguf(&gguf_path);

    let dev = Device::init(BackendPreference::Auto).unwrap();
    let state = Arc::new(ServerState::new(
        dev,
        vec![CatalogModel {
            id: "test-qwen3".into(),
            path: gguf_path.clone(),
            max_context_len: 256,
            kv_dtype: KvDType::Q8,
            repack_soa: true,
            max_batch: None,
            ssd_offload: SsdOffloadConfig::default(),
            role: ModelRole::default(),
            npu_offload: NpuOffloadConfig::default(),
        }],
    ));

    let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
    let addr = listener.local_addr().unwrap();
    let router = build_router(state.clone());
    let srv = tokio::spawn(async move {
        axum::serve(
            listener,
            router.into_make_service_with_connect_info::<std::net::SocketAddr>(),
        )
        .await
        .unwrap();
    });

    let health_resp = http_req(addr, "GET", "/healthz", None).await;
    assert!(
        health_resp.contains("200 OK") && health_resp.contains("\"ok\""),
        "health_resp={health_resp}"
    );
    let ready_resp = http_req(addr, "GET", "/readyz", None).await;
    assert!(
        ready_resp.contains("200 OK") && ready_resp.contains("\"ready\""),
        "ready_resp={ready_resp}"
    );
    let status_resp = http_req(addr, "GET", "/admin/v1/status", None).await;
    assert!(
        status_resp.contains("200 OK")
            && status_resp.contains("\"stack\"")
            && status_resp.contains("\"gemm_ops_offloaded\"")
            && status_resp.contains("\"concurrent_branch_ops\"")
            && status_resp.contains("\"measured_gflops\"")
            && status_resp.contains("\"fallback_count\""),
        "status_resp={status_resp}"
    );

    let models_before = http_req(addr, "GET", "/v1/models", None).await;
    assert!(models_before.contains("unloaded"));

    let load_resp = http_req(
        addr,
        "POST",
        "/admin/v1/models/test-qwen3/load",
        Some(r#"{}"#),
    )
    .await;
    assert!(
        load_resp.contains("\"success\":true"),
        "load_resp={load_resp}"
    );

    let models_after = http_req(addr, "GET", "/v1/models", None).await;
    assert!(
        models_after.contains("loaded")
            && models_after.contains("\"max_model_len\":256")
            && models_after.contains("\"context_length\":256"),
        "models_after={models_after}"
    );

    for stream in [false, true] {
        let oversized = json!({"model":"test-qwen3", "messages":[{"role":"user","content":"t2"}],
            "max_tokens":256, "stream":stream});
        let response = http_req(
            addr,
            "POST",
            "/v1/chat/completions",
            Some(&oversized.to_string()),
        )
        .await;
        assert!(
            response.contains("400 Bad Request") && response.contains("context_length_exceeded"),
            "{response}"
        );
    }

    let chat_resp = http_req(
        addr,
        "POST",
        "/v1/chat/completions",
        Some(r#"{"model":"test-qwen3","messages":[{"role":"user","content":"t2"}],"max_tokens":4,"temperature":0.0}"#),
    )
    .await;
    assert!(
        chat_resp.contains("chat.completion") && chat_resp.contains("\"cached_tokens\":"),
        "chat_resp={chat_resp}"
    );

    let sse_resp = http_req(
        addr,
        "POST",
        "/v1/chat/completions",
        Some(r#"{"model":"test-qwen3","messages":[{"role":"user","content":"t2"}],"max_tokens":3,"stream":true}"#),
    )
    .await;
    assert!(
        sse_resp.contains("data: [DONE]") && sse_resp.contains("\"cached_tokens\":"),
        "sse_resp={sse_resp}"
    );

    let emb_resp = http_req(
        addr,
        "POST",
        "/v1/embeddings",
        Some(r#"{"model":"test-qwen3","input":"t2"}"#),
    )
    .await;
    assert!(emb_resp.contains("\"embedding\":"), "emb_resp={emb_resp}");

    let lora_path = std::env::temp_dir().join("dubu_server_test_lora.gguf");
    dubu::tooling::models::generate_synthetic_lora_gguf(
        Some(&gguf_path),
        None,
        &lora_path,
        4,
        8.0,
        LoraDtype::F16,
        dubu::tooling::models::LoraTargetPreset::Attn,
        0.05,
        7,
        None,
    )
    .unwrap();

    let load_lora_body = json!({
        "path": lora_path.display().to_string(),
        "name": "syn",
        "scale": 1.0,
        "mode": "fused",
    })
    .to_string();
    let lora_load_resp = http_req(
        addr,
        "POST",
        "/admin/v1/models/test-qwen3/loras",
        Some(&load_lora_body),
    )
    .await;
    assert!(
        lora_load_resp.contains("\"success\":true") && lora_load_resp.contains("\"name\":\"syn\""),
        "lora_load_resp={lora_load_resp}"
    );
    let lora_list_resp = http_req(addr, "GET", "/admin/v1/models/test-qwen3/loras", None).await;
    assert!(
        lora_list_resp.contains("\"name\":\"syn\""),
        "lora_list_resp={lora_list_resp}"
    );
    let lora_chat_resp = http_req(
        addr,
        "POST",
        "/v1/chat/completions",
        Some(r#"{"model":"test-qwen3:syn","messages":[{"role":"user","content":"t2"}],"max_tokens":4,"temperature":0.0}"#),
    )
    .await;
    assert!(
        lora_chat_resp.contains("chat.completion"),
        "lora_chat_resp={lora_chat_resp}"
    );
    let lora_unload_resp = http_req(
        addr,
        "DELETE",
        "/admin/v1/models/test-qwen3/loras/syn",
        None,
    )
    .await;
    assert!(
        lora_unload_resp.contains("\"success\":true")
            && lora_unload_resp.contains("\"removed\":true"),
        "lora_unload_resp={lora_unload_resp}"
    );
    let _ = std::fs::remove_file(&lora_path);

    let sleep_resp = http_req(addr, "POST", "/admin/v1/models/test-qwen3/sleep", None).await;
    assert!(
        sleep_resp.contains("\"status\":\"sleeping\""),
        "sleep_resp={sleep_resp}"
    );
    let models_sleeping = http_req(addr, "GET", "/v1/models", None).await;
    assert!(
        models_sleeping.contains("\"sleeping\""),
        "models_sleeping={models_sleeping}"
    );
    let wake_resp = http_req(addr, "POST", "/admin/v1/models/test-qwen3/wake", None).await;
    assert!(
        wake_resp.contains("\"status\":\"loaded\""),
        "wake_resp={wake_resp}"
    );

    let unload_resp = http_req(addr, "POST", "/admin/v1/models/test-qwen3/unload", None).await;
    assert!(unload_resp.contains("\"success\":true"));

    srv.abort();
    let _ = std::fs::remove_file(&gguf_path);
}

#[tokio::test]
async fn server_compact_endpoints_and_request_kv_compaction_work() {
    let gguf_path = std::env::temp_dir().join("dubu_server_compact_test_model.gguf");
    write_tiny_qwen3_gguf(&gguf_path);

    let dev = Device::init(BackendPreference::Auto).unwrap();
    let state = Arc::new(ServerState::new(
        dev,
        vec![CatalogModel {
            id: "test-qwen3".into(),
            path: gguf_path.clone(),
            max_context_len: 64,
            kv_dtype: KvDType::F16,
            repack_soa: true,
            max_batch: None,
            ssd_offload: SsdOffloadConfig::default(),
            role: ModelRole::default(),
            npu_offload: NpuOffloadConfig::default(),
        }],
    ));

    let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
    let addr = listener.local_addr().unwrap();
    let router = build_router(state.clone());
    let srv = tokio::spawn(async move {
        axum::serve(
            listener,
            router.into_make_service_with_connect_info::<std::net::SocketAddr>(),
        )
        .await
        .unwrap();
    });

    let load_resp = http_req(
        addr,
        "POST",
        "/admin/v1/models/test-qwen3/load",
        Some(r#"{}"#),
    )
    .await;
    assert!(
        load_resp.contains("\"success\":true"),
        "load_resp={load_resp}"
    );

    let models_resp = http_req(addr, "GET", "/v1/models", None).await;
    assert!(
        models_resp.contains("\"supports_compaction\":true"),
        "models_resp={models_resp}"
    );

    let long_obs = "<|im_start|>".repeat(180);
    let compact_body = json!({
        "model": "test-qwen3",
        "strategy": "summarize",
        "preserve_recent": 1,
        "max_summary_tokens": 8,
        "messages": [
            {"role": "system", "content": "FROZEN_SYSTEM_PROMPT"},
            {"role": "user", "content": "Inspect codebase"},
            {"role": "assistant", "content": "<think>long reasoning</think>Calling tool"},
            {"role": "tool", "name": "fs_read", "tool_call_id": "call_1", "content": long_obs},
            {"role": "assistant", "content": null, "tool_calls": [{"id": "call_2", "type": "function", "function": {"name": "fs_read", "arguments": "{}"}}]},
            {"role": "tool", "name": "fs_read", "tool_call_id": "call_2", "content": "t3"}
        ]
    })
    .to_string();

    for path in ["/admin/v1/kv/compact"] {
        let resp = http_req(addr, "POST", path, Some(&compact_body)).await;
        assert!(resp.contains("200 OK"), "{path} resp={resp}");
        let body_json = resp.split("\r\n\r\n").nth(1).unwrap();
        let v: Value = serde_json::from_str(body_json).unwrap();
        assert_eq!(v["object"], "context.compaction");
        assert_eq!(v["messages"][0]["content"], "FROZEN_SYSTEM_PROMPT");
        assert_eq!(v["preserved_recent_messages"], 2);
        assert!(v["tokens_after"].as_u64().unwrap() < v["tokens_before"].as_u64().unwrap());
        assert!(v["checkpoint_summary"].as_str().is_some());
    }

    // Oversized prompt (> 64 tokens) succeeds on /v1/chat/completions with kv_compaction enabled.
    let oversized_content = "<|im_start|>".repeat(90);
    let chat_body = json!({
        "model": "test-qwen3",
        "messages": [{"role": "user", "content": oversized_content}],
        "max_tokens": 4,
        "temperature": 0.0,
        "kv_compaction": {
            "mode": "attention_matching",
            "sink_tokens": 8,
            "recent_tokens": 16,
            "target_tokens": 40,
            "trigger_tokens": 56
        }
    })
    .to_string();
    let chat_resp = http_req(addr, "POST", "/v1/chat/completions", Some(&chat_body)).await;
    assert!(chat_resp.contains("200 OK"), "chat_resp={chat_resp}");
    let chat_json = chat_resp.split("\r\n\r\n").nth(1).unwrap();
    let cv: Value = serde_json::from_str(chat_json).unwrap();
    assert!(
        cv["dubu_stats"]["kv_compactions"].as_u64().unwrap() >= 1,
        "expected kv_compactions >= 1: {cv}"
    );

    srv.abort();
    let _ = std::fs::remove_file(&gguf_path);
}

#[tokio::test]
async fn server_enforces_backpressure_and_lru_model_eviction() {
    let gguf_path = std::env::temp_dir().join("dubu_server_lru_test_model.gguf");
    write_tiny_qwen3_gguf(&gguf_path);

    let dev = Device::init(BackendPreference::Auto).unwrap();
    let mut stack = DubuConfig::default();
    stack.server.max_concurrent_requests = 1;
    stack.server.max_loaded_models = 1;
    let state = Arc::new(ServerState::with_config(
        dev,
        vec![
            CatalogModel {
                id: "m1".into(),
                path: gguf_path.clone(),
                max_context_len: 128,
                kv_dtype: KvDType::Q8,
                repack_soa: true,
                max_batch: Some(16),
                ssd_offload: SsdOffloadConfig::default(),
                role: ModelRole::default(),
                npu_offload: NpuOffloadConfig::default(),
            },
            CatalogModel {
                id: "m2".into(),
                path: gguf_path.clone(),
                max_context_len: 128,
                kv_dtype: KvDType::Q8,
                repack_soa: true,
                max_batch: Some(16),
                ssd_offload: SsdOffloadConfig::default(),
                role: ModelRole::default(),
                npu_offload: NpuOffloadConfig::default(),
            },
        ],
        stack,
    ));

    state.load_model("m1").await.unwrap();
    state.load_model("m2").await.unwrap();

    let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
    let addr = listener.local_addr().unwrap();
    let router = build_router(state.clone());
    let srv = tokio::spawn(async move {
        axum::serve(
            listener,
            router.into_make_service_with_connect_info::<std::net::SocketAddr>(),
        )
        .await
        .unwrap();
    });

    let models_json = http_req(addr, "GET", "/v1/models", None).await;
    assert!(
        models_json.contains(r#""id":"m1""#) && models_json.contains(r#""value":"unloaded""#),
        "m1 should have been LRU-evicted when m2 loaded: {models_json}"
    );

    // Hold the sole concurrency permit to verify HTTP 503 backpressure.
    let held = state.acquire_request_slot().unwrap();
    let busy_resp = http_req(
        addr,
        "POST",
        "/v1/completions",
        Some(r#"{"prompt":"t2","max_tokens":2}"#),
    )
    .await;
    assert!(
        busy_resp.contains("503 Service Unavailable") && busy_resp.contains("server_busy"),
        "expected 503 backpressure when saturated, got: {busy_resp}"
    );
    drop(held);

    srv.abort();
    let _ = std::fs::remove_file(&gguf_path);
}

#[test]
fn parse_minimax_think_tool_calls_and_sse_streaming() {
    let raw = "<mm:think>Step 1: check config</mm:think>\n\nHello!\n<minimax:tool_call>\n<invoke name=\"get_weather\">\n<parameter name=\"city\">Seoul</parameter>\n<parameter name=\"days\">2</parameter>\n</invoke>\n</minimax:tool_call>DONE_STOP trailing";
    let (trimmed, hit) = apply_stop_strings(raw, &["DONE_STOP".into()]);
    assert!(hit);
    assert!(!trimmed.contains("trailing"));
    let parsed = parse_minimax_output(&trimmed);
    assert_eq!(
        parsed.reasoning_content.as_deref(),
        Some("Step 1: check config")
    );
    assert_eq!(parsed.content, "Hello!");
    assert_eq!(parsed.tool_calls.len(), 1);
    assert_eq!(parsed.tool_calls[0]["function"]["name"], "get_weather");
    let args: Value = serde_json::from_str(
        parsed.tool_calls[0]["function"]["arguments"]
            .as_str()
            .unwrap(),
    )
    .unwrap();
    assert_eq!(args["city"], "Seoul");
    assert_eq!(args["days"], 2);

    let mut sse = SseStreamParser::new(vec!["STOP".into()]);
    let mut r_all = String::new();
    let mut c_all = String::new();
    let mut stopped = false;
    for chunk in [
        "<mm:th",
        "ink>re",
        "ason</mm:t",
        "hink>ans",
        "wer ST",
        "OPxx",
    ] {
        let (r, c, hit_s) = sse.push(chunk, false);
        r_all.push_str(&r);
        c_all.push_str(&c);
        if hit_s {
            stopped = true;
            break;
        }
    }
    assert!(stopped);
    assert_eq!(r_all, "reason");
    assert_eq!(c_all, "answer ");
}

#[test]
fn parse_minimax_output_extracts_ernie_think() {
    let raw = "<ernie:think>Let's compute 180 / 2.5 = 72.</ernie:think>The speed is 72 km/h.";
    let parsed = parse_minimax_output(raw);
    assert_eq!(
        parsed.reasoning_content.as_deref(),
        Some("Let's compute 180 / 2.5 = 72.")
    );
    assert_eq!(parsed.content, "The speed is 72 km/h.");
    assert!(parsed.tool_calls.is_empty());
}

#[test]
fn batcher_suffix_route_gating_and_server_state_flag() {
    use crate::state::{batcher_eligible_for_params, suffix_batcher_for_stack};
    use dubu::serving::{
        DraftStrategyKind, GenerateParams, KvCompactionMode, KvCompactionParams, SpeculativeConfig,
    };

    let spec_params = |strategy: DraftStrategyKind| GenerateParams {
        speculative: SpeculativeConfig {
            strategy,
            ..SpeculativeConfig::default()
        },
        ..GenerateParams::default()
    };
    let suffix_params = spec_params(DraftStrategyKind::Suffix);

    // Default-off: plain requests stay on the batcher, suffix requests keep the engine path.
    assert!(batcher_eligible_for_params(
        &GenerateParams::default(),
        false
    ));
    assert!(!batcher_eligible_for_params(&suffix_params, false));
    // Enabled: only suffix-only spec is routed to the batcher.
    assert!(batcher_eligible_for_params(&suffix_params, true));
    for strategy in [
        DraftStrategyKind::Ngram,
        DraftStrategyKind::Mtp,
        DraftStrategyKind::SelfDraft,
        DraftStrategyKind::Npu,
    ] {
        assert!(
            !batcher_eligible_for_params(&spec_params(strategy), true),
            "{strategy:?} must keep the direct engine path"
        );
    }
    // KV compaction still bypasses the batcher.
    let compacting = GenerateParams {
        kv_compaction: KvCompactionParams {
            mode: KvCompactionMode::SinkSliding,
            ..KvCompactionParams::default()
        },
        ..GenerateParams::default()
    };
    assert!(!batcher_eligible_for_params(&compacting, true));

    let expected_default = dubu::serving::suffix_batcher_requested(false);
    assert_eq!(
        suffix_batcher_for_stack(&DubuConfig::default()),
        expected_default
    );

    let mut stack = DubuConfig::default();
    stack.engine.speculative.suffix_batcher = true;
    assert!(suffix_batcher_for_stack(&stack));
}

#[test]
fn fatal_error_classification_and_sampling_validation() {
    assert!(is_fatal_device_error(
        "distributed error: distributed protocol error: usb4 send failed with status ConnectionClosed"
    ));
    assert!(is_fatal_device_error(
        "distributed timeout: usb4 recv timed out"
    ));
    assert!(is_fatal_device_error(
        "HSA_STATUS_ERROR_MEMORY_FAULT on device 0"
    ));
    assert!(is_fatal_device_error(
        "model error: unsupported or invalid model: distributed protocol error: rdma_write_imm send failed with status TransportErr"
    ));
    assert!(is_fatal_device_error(
        "distributed error: distributed protocol error: usb4-rdma error: peer or link failed"
    ));
    assert!(!is_fatal_device_error("KV error: out of blocks"));

    assert!(validate_sampling_params(0.0, 0.95).is_ok());
    assert!(validate_sampling_params(-0.1, 0.95).is_err());
    assert!(validate_sampling_params(f32::NAN, 0.95).is_err());
    assert!(validate_sampling_params(0.7, 1.5).is_err());
}

#[tokio::test]
async fn device_lost_state_rejects_inference_and_reports_unhealthy() {
    let dev = Device::init(BackendPreference::Auto).unwrap();
    let state = Arc::new(ServerState::new(dev, Vec::new()));
    state.device_lost.store(true, Ordering::SeqCst);

    let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
    let addr = listener.local_addr().unwrap();
    let srv = tokio::spawn(async move {
        axum::serve(
            listener,
            build_router(state).into_make_service_with_connect_info::<std::net::SocketAddr>(),
        )
        .await
        .unwrap();
    });

    let health_resp = http_req(addr, "GET", "/healthz", None).await;
    assert!(
        health_resp.contains("503") && health_resp.contains("gpu_device_lost"),
        "health_resp={health_resp}"
    );

    let chat_resp = http_req(
        addr,
        "POST",
        "/v1/chat/completions",
        Some(r#"{"messages":[{"role":"user","content":"hi"}]}"#),
    )
    .await;
    assert!(
        chat_resp.contains("503") && chat_resp.contains("unhealthy"),
        "chat_resp={chat_resp}"
    );
    srv.abort();
}

#[test]
fn sse_parser_handles_mixed_think_tag_ordering_and_partial_flush() {
    for input in [
        "<think>first</think> mid <mm:think>second</mm:think> answer",
        "<mm:think>first</mm:think> mid <think>second</think> answer",
    ] {
        let mut sse = SseStreamParser::new(vec![]);
        let mut reasoning = String::new();
        let mut content = String::new();
        for chunk in input.as_bytes().chunks(3) {
            let s = std::str::from_utf8(chunk).unwrap();
            let (r, c, hit) = sse.push(s, false);
            assert!(!hit);
            reasoning.push_str(&r);
            content.push_str(&c);
        }
        let (r, c, hit) = sse.push("", true);
        assert!(!hit);
        reasoning.push_str(&r);
        content.push_str(&c);
        assert_eq!(reasoning, "firstsecond", "input={input}");
        assert_eq!(content, " mid  answer", "input={input}");
    }

    let mut sse = SseStreamParser::new(vec![]);
    let (r1, c1, _) = sse.push("hello world, partial <", false);
    assert!(r1.is_empty());
    let (r2, c2, _) = sse.push("", true);
    assert!(r2.is_empty());
    assert_eq!(format!("{c1}{c2}"), "hello world, partial <");
}

#[test]
fn fatal_error_classification_excludes_benign_strings() {
    assert!(!is_fatal_device_error(
        "client closed connection: broken pipe"
    ));
    assert!(!is_fatal_device_error("worker channel poisoned"));
    assert!(is_fatal_device_error(
        "VK_ERROR_DEVICE_LOST on queue submit"
    ));
    assert!(is_fatal_device_error("device_poison detected on queue"));
}

#[tokio::test]
async fn responses_and_realtime_websocket_work_end_to_end() {
    use axum::routing::post as axum_post;
    use base64::Engine as _;
    use futures_util::{SinkExt, StreamExt};
    use tokio_tungstenite::connect_async;
    use tokio_tungstenite::tungstenite::Message as WsMsg;

    // Mock audio HTTP upstream for /v1/realtime STT + TTS bridge tests
    let audio_app = axum::Router::new()
        .route(
            "/v1/audio/speech",
            axum_post(|| async {
                let mut wav = vec![0u8; 48];
                wav[0..4].copy_from_slice(b"RIFF");
                wav[8..12].copy_from_slice(b"WAVE");
                (axum::http::StatusCode::OK, wav)
            }),
        )
        .route(
            "/v1/audio/transcriptions",
            axum_post(|| async { axum::Json(serde_json::json!({ "text": "hello live model" })) }),
        );
    let audio_listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
    let audio_addr = audio_listener.local_addr().unwrap();
    let audio_srv = tokio::spawn(async move {
        axum::serve(audio_listener, audio_app).await.unwrap();
    });

    let gguf_path = std::env::temp_dir().join("dubu_server_live_test_model.gguf");
    write_tiny_qwen3_gguf(&gguf_path);

    let dev = Device::init(BackendPreference::Auto).unwrap();
    let state = Arc::new(
        ServerState::new(
            dev,
            vec![CatalogModel {
                id: "live-qwen4".into(),
                path: gguf_path,
                max_context_len: 256,
                kv_dtype: KvDType::Q8,
                repack_soa: true,
                max_batch: None,
                ssd_offload: SsdOffloadConfig::default(),
                role: ModelRole::Live,
                npu_offload: NpuOffloadConfig::default(),
            }],
        )
        .with_defaults(ServerDefaults {
            live_model: Some("live-qwen4".into()),
            tts_url: Some(format!("http://{audio_addr}")),
            stt_url: Some(format!("http://{audio_addr}")),
            ..ServerDefaults::default()
        }),
    );

    let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
    let addr = listener.local_addr().unwrap();
    let router = build_router(state.clone());
    let srv = tokio::spawn(async move {
        axum::serve(
            listener,
            router.into_make_service_with_connect_info::<std::net::SocketAddr>(),
        )
        .await
        .unwrap();
    });

    let load_resp = http_req(
        addr,
        "POST",
        "/admin/v1/models/live-qwen4/load",
        Some(r#"{}"#),
    )
    .await;
    assert!(
        load_resp.contains("\"success\":true"),
        "load_resp={load_resp}"
    );

    // 1) POST /v1/responses sync + previous_response_id
    let resp_raw = http_req(
        addr,
        "POST",
        "/v1/responses",
        Some(r#"{"input":"t2","max_output_tokens":4,"temperature":0.0}"#),
    )
    .await;
    assert!(resp_raw.contains("200 OK"), "resp_raw={resp_raw}");
    let resp_body = resp_raw.split("\r\n\r\n").nth(1).unwrap();
    let resp_json: serde_json::Value = serde_json::from_str(resp_body).unwrap();
    assert_eq!(resp_json["object"], "response");
    assert!(
        matches!(
            resp_json["status"].as_str(),
            Some("completed" | "incomplete")
        ),
        "resp_json={resp_json}"
    );
    let resp_id = resp_json["id"].as_str().unwrap().to_owned();

    let followup_raw = http_req(
        addr,
        "POST",
        "/v1/responses",
        Some(&format!(
            r#"{{"previous_response_id":"{resp_id}","input":"follow up","max_output_tokens":3,"stream":true}}"#
        )),
    )
    .await;
    assert!(
        followup_raw.contains("response.created")
            && followup_raw.contains("response.output_text.delta")
            && followup_raw.contains("response.completed"),
        "followup_raw={followup_raw}"
    );

    // 2) GET /v1/realtime WebSocket bidirectional session + audio bridge + barge-in
    let (mut ws, _) = connect_async(format!("ws://{addr}/v1/realtime"))
        .await
        .expect("realtime ws connect");

    let first_msg = ws.next().await.unwrap().unwrap();
    let created: serde_json::Value = serde_json::from_str(first_msg.to_text().unwrap()).unwrap();
    assert_eq!(created["type"], "session.created");

    ws.send(WsMsg::Text(
        serde_json::json!({
            "type": "session.update",
            "session": {
                "modalities": ["text", "audio"],
                "instructions": "Be concise."
            }
        })
        .to_string()
        .into(),
    ))
    .await
    .unwrap();
    let upd_msg = ws.next().await.unwrap().unwrap();
    assert_eq!(
        serde_json::from_str::<serde_json::Value>(upd_msg.to_text().unwrap()).unwrap()["type"],
        "session.updated"
    );

    // Append audio + commit -> transcribed item
    let pcm_b64 = base64::engine::general_purpose::STANDARD.encode([0u8; 32]);
    ws.send(WsMsg::Text(
        serde_json::json!({
            "type": "input_audio_buffer.append",
            "audio": pcm_b64,
        })
        .to_string()
        .into(),
    ))
    .await
    .unwrap();
    ws.send(WsMsg::Text(
        serde_json::json!({ "type": "input_audio_buffer.commit" })
            .to_string()
            .into(),
    ))
    .await
    .unwrap();

    let mut saw_item_created = false;
    for _ in 0..5 {
        let msg = ws.next().await.unwrap().unwrap();
        let ev: serde_json::Value = serde_json::from_str(msg.to_text().unwrap()).unwrap();
        if ev["type"] == "conversation.item.created" {
            saw_item_created = true;
            break;
        }
    }
    assert!(
        saw_item_created,
        "expected conversation.item.created after audio commit"
    );

    ws.send(WsMsg::Text(
        serde_json::json!({
            "type": "response.create",
            "response": { "max_output_tokens": 4, "temperature": 0.0 }
        })
        .to_string()
        .into(),
    ))
    .await
    .unwrap();

    let mut saw_done = false;
    for _ in 0..32 {
        let msg = tokio::time::timeout(std::time::Duration::from_secs(30), ws.next())
            .await
            .unwrap()
            .unwrap()
            .unwrap();
        if let Ok(txt) = msg.to_text()
            && let Ok(ev) = serde_json::from_str::<serde_json::Value>(txt)
            && ev["type"] == "response.done"
        {
            saw_done = true;
            break;
        }
    }
    assert!(saw_done, "expected response.done on realtime websocket");

    // Trigger another response and immediately barge-in cancel it
    ws.send(WsMsg::Text(
        serde_json::json!({
            "type": "response.create",
            "response": { "modalities": ["text"], "max_output_tokens": 32 }
        })
        .to_string()
        .into(),
    ))
    .await
    .unwrap();
    ws.send(WsMsg::Text(
        serde_json::json!({ "type": "response.cancel" })
            .to_string()
            .into(),
    ))
    .await
    .unwrap();
    let _ = ws.close(None).await;

    srv.abort();
    audio_srv.abort();
}

#[test]
fn parse_assistant_output_handles_all_five_reasoning_formats() {
    use crate::parsing::{SseStreamParser, parse_assistant_output};

    // Qwen4 / DeepSeek V4.1 (starts inside <think>)
    let q = parse_assistant_output("2+2=4</think>4", true);
    assert_eq!(q.reasoning_content.as_deref(), Some("2+2=4"));
    assert_eq!(q.content, "4");

    // Truncated inside think block
    let t = parse_assistant_output("still thinking...", true);
    assert_eq!(t.reasoning_content.as_deref(), Some("still thinking..."));
    assert_eq!(t.content, "");

    // NemoChonk [THINK]...[/THINK]
    let n = parse_assistant_output("[THINK]step 1[/THINK]Paris", false);
    assert_eq!(n.reasoning_content.as_deref(), Some("step 1"));
    assert_eq!(n.content, "Paris");

    // Gemma 4 <|channel>thought\n...<channel|>
    let g = parse_assistant_output("<|channel>thought\ncheck math<channel|>18", false);
    assert_eq!(g.reasoning_content.as_deref(), Some("check math"));
    assert_eq!(g.content, "18");

    // Muse-Glimmer to=self + to=user
    let m = parse_assistant_output(
        " to=self<|message|>16-3-4=9, 9*2=18<|eom|><|start|>assistant to=user<|message|>18<|eot|>",
        false,
    );
    assert_eq!(m.reasoning_content.as_deref(), Some("16-3-4=9, 9*2=18"));
    assert_eq!(m.content, "18");

    // Muse-Glimmer direct to=user (complete and streaming)
    let m2 = parse_assistant_output(" to=user<|message|>Paris<|eot|>", false);
    assert_eq!(m2.reasoning_content, None);
    assert_eq!(m2.content, "Paris");
    let mut sp_muse = SseStreamParser::new_with_think(vec!["<|eot|>".to_owned()], false);
    let (mr1, mc1, _) = sp_muse.push(" to=user<|message|>", false);
    let (mr2, mc2, _) = sp_muse.push("4<|eot|>", true);
    assert_eq!(format!("{mr1}{mr2}"), "");
    assert_eq!(format!("{mc1}{mc2}"), "4");

    // Streaming parser starts_in_think and [THINK]
    let mut sp = SseStreamParser::new_with_think(vec![], true);
    let (r1, c1, _) = sp.push("abc", false);
    let (r2, c2, _) = sp.push("</think>done", true);
    assert_eq!(format!("{r1}{r2}"), "abc");
    assert_eq!(format!("{c1}{c2}"), "done");

    let mut sp2 = SseStreamParser::new_with_think(vec![], false);
    let (r1, c1, _) = sp2.push("<|channel>thought\nhmm<channel|>ok", true);
    assert_eq!(r1, "hmm");
    assert_eq!(c1, "ok");

    // Trailing special stop tokens stripped when decoded with skip_special=false
    let q_stop = parse_assistant_output("2+2=4</think>4<|im_end|>", true);
    assert_eq!(q_stop.reasoning_content.as_deref(), Some("2+2=4"));
    assert_eq!(q_stop.content, "4");

    let g_stop = parse_assistant_output("<|channel>thought\nplan<channel|>Paris<turn|>", false);
    assert_eq!(g_stop.reasoning_content.as_deref(), Some("plan"));
    assert_eq!(g_stop.content, "Paris");

    let n_stop = parse_assistant_output("[THINK]plan[/THINK]Paris</s>", false);
    assert_eq!(n_stop.reasoning_content.as_deref(), Some("plan"));
    assert_eq!(n_stop.content, "Paris");

    let d_stop = parse_assistant_output("plan</think>Paris<｜end▁of▁sentence｜>", true);
    assert_eq!(d_stop.reasoning_content.as_deref(), Some("plan"));
    assert_eq!(d_stop.content, "Paris");

    let m_stop = parse_assistant_output(
        " to=self<|message|>plan<|eom|><|start|>assistant to=user<|message|>Paris<|eot|><|end_of_text|>",
        false,
    );
    assert_eq!(m_stop.reasoning_content.as_deref(), Some("plan"));
    assert_eq!(m_stop.content, "Paris");
}

#[test]
fn streaming_reasoning_handles_split_channels() {
    use super::parsing::SseStreamParser;
    for input in [
        " to=self<|message|>plan<|eom|><|start|>assistant to=user<|message|>answer",
        "<think>plan</think>answer",
        "[THINK]plan[/THINK]answer",
    ] {
        let mut parser = SseStreamParser::new(vec![]);
        let mut thought = String::new();
        let mut answer = String::new();
        for piece in input.chars().map(|c| c.to_string()).chain([String::new()]) {
            let (r, c, _) = parser.push(&piece, piece.is_empty());
            thought.push_str(&r);
            answer.push_str(&c);
        }
        assert_eq!(thought, "plan");
        assert_eq!(answer, "answer");
    }
}

#[test]
fn hy4_1_flash_parsing_streaming_and_reasoning_effort() {
    use crate::handlers::resolve_request_reasoning;
    use crate::parsing::{SseStreamParser, parse_assistant_output};

    // starts_in_think=true with Hy4.1 closing tag, tool call block, and EOS token
    let raw = "check weather</think:opensource>Calling tool.\n<tool_calls:opensource><tool_call:opensource>get_weather<arg_key:opensource>city</arg_key:opensource><arg_value:opensource>Seoul</arg_value:opensource><arg_key:opensource>days</arg_key:opensource><arg_value:opensource>2</arg_value:opensource></tool_call:opensource></tool_calls:opensource><｜hy_end:opensource｜>";
    let parsed = parse_assistant_output(raw, true);
    assert_eq!(parsed.reasoning_content.as_deref(), Some("check weather"));
    assert_eq!(parsed.content, "Calling tool.");
    assert_eq!(parsed.tool_calls.len(), 1);
    assert_eq!(parsed.tool_calls[0]["id"], "call_hy4_0");
    assert_eq!(parsed.tool_calls[0]["function"]["name"], "get_weather");
    let args: Value = serde_json::from_str(
        parsed.tool_calls[0]["function"]["arguments"]
            .as_str()
            .unwrap(),
    )
    .unwrap();
    assert_eq!(args["city"], "Seoul");
    assert_eq!(args["days"], 2);

    // Explicit <think:opensource>...</think:opensource> with starts_in_think=false
    let p2 = parse_assistant_output(
        "<think:opensource>step</think:opensource>done<｜hy_EOT｜>",
        false,
    );
    assert_eq!(p2.reasoning_content.as_deref(), Some("step"));
    assert_eq!(p2.content, "done");
    assert!(p2.tool_calls.is_empty());

    // Streaming split across </think:opensource>
    let mut sp = SseStreamParser::new_with_think(vec![], true);
    let mut thought = String::new();
    let mut answer = String::new();
    for piece in ["plan", "</think:", "opensource>", "answer", ""] {
        let (r, c, _) = sp.push(piece, piece.is_empty());
        thought.push_str(&r);
        answer.push_str(&c);
    }
    assert_eq!(thought, "plan");
    assert_eq!(answer, "answer");

    // reasoning_effort resolution via chat_template_kwargs and top-level field
    assert!(!resolve_request_reasoning(
        true,
        None,
        Some(&json!({"reasoning_effort": "no_think"}))
    ));
    assert!(resolve_request_reasoning(
        false,
        None,
        Some(&json!({"reasoning_effort": "high"}))
    ));
    assert!(!resolve_request_reasoning(true, Some("no_think"), None));
    assert!(!resolve_request_reasoning(true, Some("off"), None));
    assert!(resolve_request_reasoning(false, Some("high"), None));
}

#[test]
fn all_seven_tool_call_families_parse_and_stream() {
    use crate::parsing::{SseStreamParser, parse_assistant_output};

    let cases: &[(&str, &str, &str, &str)] = &[
        (
            "minimax",
            "<minimax:tool_call><invoke name=\"get_weather\"><parameter name=\"city\">Seoul</parameter></invoke></minimax:tool_call>",
            "get_weather",
            "Seoul",
        ),
        (
            "hy4",
            "<tool_calls:opensource><tool_call:opensource>get_weather<arg_key:opensource>city</arg_key:opensource><arg_value:opensource>Seoul</arg_value:opensource></tool_call:opensource></tool_calls:opensource>",
            "get_weather",
            "Seoul",
        ),
        (
            "qwen",
            "Sure.<tool_call>{\"name\":\"get_weather\",\"arguments\":{\"city\":\"Seoul\"}}</tool_call>",
            "get_weather",
            "Seoul",
        ),
        (
            "llama3",
            "<|python_tag|>{\"name\":\"get_weather\",\"parameters\":{\"city\":\"Seoul\"}}<|eom_id|>",
            "get_weather",
            "Seoul",
        ),
        (
            "mistral",
            "[TOOL_CALLS][{\"id\":\"c1\",\"name\":\"get_weather\",\"arguments\":{\"city\":\"Seoul\"}}]</s>",
            "get_weather",
            "Seoul",
        ),
        (
            "deepseek",
            "<｜tool▁calls▁begin｜><｜tool▁call▁begin｜>function<｜tool▁sep｜>get_weather\n```json\n{\"city\":\"Seoul\"}\n```<｜tool▁call▁end｜><｜tool▁calls▁end｜>",
            "get_weather",
            "Seoul",
        ),
        (
            "gemma4",
            "<|tool_call>call:get_weather{city:<|\"|>Seoul<|\"|>,days:2}<tool_call|>",
            "get_weather",
            "Seoul",
        ),
    ];

    for &(family, raw, expected_name, expected_city) in cases {
        let parsed = parse_assistant_output(raw, false);
        assert_eq!(parsed.tool_calls.len(), 1, "family={family} raw={raw}");
        assert_eq!(
            parsed.tool_calls[0]["function"]["name"], expected_name,
            "family={family}"
        );
        let args: Value = serde_json::from_str(
            parsed.tool_calls[0]["function"]["arguments"]
                .as_str()
                .unwrap(),
        )
        .unwrap();
        assert_eq!(args["city"], expected_city, "family={family}");

        // Stream character-by-character and ensure zero raw tag leakage + tool delta emission.
        let mut sp = SseStreamParser::new(vec![]);
        let mut visible = String::new();
        let mut deltas = Vec::new();
        let chars: Vec<String> = raw.chars().map(|c| c.to_string()).collect();
        for ch in chars {
            let step = sp.push_step(&ch, false);
            visible.push_str(&step.content);
            deltas.extend(step.tool_deltas);
        }
        let tail = sp.push_step("", true);
        visible.push_str(&tail.content);
        deltas.extend(tail.tool_deltas);
        assert_eq!(deltas.len(), 1, "stream family={family} visible={visible}");
        assert_eq!(deltas[0].name, expected_name, "stream family={family}");
        assert!(
            !visible.contains('<') && !visible.contains("[TOOL_CALLS]"),
            "leaked tag for {family}: {visible}"
        );
    }
}

#[test]
fn utf8_stream_guard_handles_split_multibyte_sequences() {
    use crate::tool_parsers::Utf8StreamGuard;

    let sample = "안녕世界🦀!";
    let bytes = sample.as_bytes();
    let mut guard = Utf8StreamGuard::default();
    let mut out = String::new();
    for b in bytes {
        out.push_str(&guard.push_bytes(std::slice::from_ref(b), false));
    }
    out.push_str(&guard.push_bytes(&[], true));
    assert_eq!(out, sample);
    assert!(!out.contains('\u{FFFD}'));
}

#[test]
fn response_format_validation_and_tool_prompt_injection() {
    use crate::tool_parsers::{
        build_tool_prompt_instruction, normalize_tools, validate_response_format,
    };

    assert!(validate_response_format(None).unwrap().is_none());
    assert!(
        validate_response_format(Some(&json!({"type": "text"})))
            .unwrap()
            .is_none()
    );
    assert!(
        validate_response_format(Some(&json!({"type": "json_object"})))
            .unwrap()
            .is_some()
    );
    assert!(
        validate_response_format(Some(&json!({
            "type": "json_schema",
            "json_schema": {"name": "user", "schema": {"type": "object"}}
        })))
        .unwrap()
        .is_some()
    );
    assert!(validate_response_format(Some(&json!({"type": "json_schema"}))).is_err());
    assert!(validate_response_format(Some(&json!({"type": "bogus"}))).is_err());

    let tools = normalize_tools(Some(&[json!({
        "type": "function",
        "function": {"name": "ping", "description": "pong", "parameters": {"type": "object"}}
    })]));
    let instr = build_tool_prompt_instruction(
        &tools,
        Some(&json!({"type": "function", "function": {"name": "ping"}})),
        Some(false),
    )
    .unwrap();
    assert!(instr.contains("ping"));
    assert!(instr.contains("at most one tool call"));
    assert!(build_tool_prompt_instruction(&tools, Some(&json!("none")), None).is_none());
}

#[test]
fn idle_reaper_policy_respects_exempt_paths_and_in_flight() {
    use crate::idle::{IdleTracker, is_exempt_path, select_idle_models_to_sleep};
    use std::time::Duration;

    assert!(is_exempt_path("/healthz"));
    assert!(is_exempt_path("/readyz"));
    assert!(is_exempt_path("/metrics"));
    assert!(is_exempt_path("/props"));
    assert!(is_exempt_path("/"));
    assert!(!is_exempt_path("/v1/chat/completions"));

    let tracker = IdleTracker::new(1000);
    assert!(!tracker.is_idle_at(1500, Duration::from_secs(1)));
    assert!(tracker.is_idle_at(2000, Duration::from_secs(1)));

    let loaded = vec!["m1".to_owned()];
    assert!(select_idle_models_to_sleep(true, 0, true, &loaded).is_empty());
    assert!(select_idle_models_to_sleep(false, 1, true, &loaded).is_empty());
    assert!(select_idle_models_to_sleep(false, 0, false, &loaded).is_empty());
    assert_eq!(select_idle_models_to_sleep(false, 0, true, &loaded), loaded);
}

#[tokio::test]
async fn server_protocol_fixes_utility_prometheus_and_webui() {
    use base64::Engine as _;
    use base64::engine::general_purpose::STANDARD as BASE64;

    let gguf_path = std::env::temp_dir().join("dubu_server_phase2a_test_model.gguf");
    write_tiny_qwen3_gguf(&gguf_path);

    let dev = Device::init(BackendPreference::Auto).unwrap();
    let state = Arc::new(
        ServerState::new(
            dev,
            vec![CatalogModel {
                id: "test-qwen3".into(),
                path: gguf_path.clone(),
                max_context_len: 128,
                kv_dtype: KvDType::Q8,
                repack_soa: true,
                max_batch: Some(8),
                ssd_offload: SsdOffloadConfig::default(),
                role: ModelRole::default(),
                npu_offload: NpuOffloadConfig::default(),
            }],
        )
        .with_auth_keys(Some("secret-api".into()), Some("secret-admin".into())),
    );
    state.load_model("test-qwen3").await.unwrap();

    let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
    let addr = listener.local_addr().unwrap();
    let router = build_router(state.clone());
    let srv = tokio::spawn(async move {
        axum::serve(
            listener,
            router.into_make_service_with_connect_info::<std::net::SocketAddr>(),
        )
        .await
        .unwrap();
    });

    let client = reqwest::Client::builder().no_proxy().build().unwrap();
    let base = format!("http://{addr}");

    // 1) Web UI at GET / with strict CSP + x-request-id + Server-Timing
    let web = client.get(&base).send().await.unwrap();
    assert_eq!(web.status(), 200);
    assert!(web.headers().contains_key("content-security-policy"));
    assert!(web.headers().contains_key("x-request-id"));
    assert!(web.headers().contains_key("server-timing"));
    let html = web.text().await.unwrap();
    assert!(html.contains("DUBU Local Console"));

    // 2) /v1/models includes created, owned_by, and capability flags
    let models: Value = client
        .get(format!("{base}/v1/models"))
        .bearer_auth("secret-api")
        .send()
        .await
        .unwrap()
        .json()
        .await
        .unwrap();
    assert_eq!(models["data"][0]["owned_by"], "dubu");
    assert!(models["data"][0]["created"].as_u64().is_some());
    assert_eq!(models["data"][0]["supports_tools"], true);
    assert_eq!(models["data"][0]["supports_prefix_cache"], true);
    assert_eq!(models["data"][0]["supports_reasoning_effort"], true);

    // 3) Chat array content parts (B2) + unique UUID IDs (B5) + invalid response_format (400) + timings
    let c1: Value = client
        .post(format!("{base}/v1/chat/completions"))
        .bearer_auth("secret-api")
        .header("x-request-id", "custom-req-42")
        .json(&json!({
            "model": "test-qwen3",
            "messages": [{"role": "user", "content": [{"type": "text", "text": "t2"}]}],
            "max_tokens": 3,
            "response_format": {"type": "json_object"},
            "reasoning_effort": "low"
        }))
        .send()
        .await
        .unwrap()
        .json()
        .await
        .unwrap();
    let c2: Value = client
        .post(format!("{base}/v1/chat/completions"))
        .bearer_auth("secret-api")
        .json(&json!({
            "model": "test-qwen3",
            "messages": [{"role": "user", "content": "t2"}],
            "max_tokens": 3,
            "stream": false
        }))
        .send()
        .await
        .unwrap()
        .json()
        .await
        .unwrap();
    assert_ne!(c1["id"], c2["id"], "concurrent IDs must not collide");
    assert!(c1.get("timings").is_some());

    let bad_fmt = client
        .post(format!("{base}/v1/chat/completions"))
        .bearer_auth("secret-api")
        .json(&json!({
            "model": "test-qwen3",
            "messages": [{"role": "user", "content": "t2"}],
            "response_format": {"type": "invalid"}
        }))
        .send()
        .await
        .unwrap();
    assert_eq!(bad_fmt.status(), 400);

    // 4) OpenAI SSE stream includes initial assistant role delta + trailing choices:[] usage chunk
    let sse = client
        .post(format!("{base}/v1/chat/completions"))
        .bearer_auth("secret-api")
        .json(&json!({
            "model": "test-qwen3",
            "messages": [{"role": "user", "content": "t2"}],
            "max_tokens": 2,
            "stream": true,
            "stream_options": {"include_usage": true}
        }))
        .send()
        .await
        .unwrap()
        .text()
        .await
        .unwrap();
    assert!(sse.contains("\"role\":\"assistant\""));
    assert!(sse.contains("\"choices\":[]"));
    assert!(sse.contains("\"usage\":"));
    assert!(sse.contains("data: [DONE]"));

    let sse_no_usage = client
        .post(format!("{base}/v1/chat/completions"))
        .bearer_auth("secret-api")
        .json(&json!({
            "model": "test-qwen3",
            "messages": [{"role": "user", "content": "t2"}],
            "max_tokens": 2,
            "stream": true,
            "stream_options": {"include_usage": false}
        }))
        .send()
        .await
        .unwrap()
        .text()
        .await
        .unwrap();
    assert!(!sse_no_usage.contains("\"usage\":"));

    // 5) Completions reports finish_reason: "length" (B6) and supports stream: true
    let cmpl: Value = client
        .post(format!("{base}/v1/completions"))
        .bearer_auth("secret-api")
        .json(&json!({"model": "test-qwen3", "prompt": "t2", "max_tokens": 2}))
        .send()
        .await
        .unwrap()
        .json()
        .await
        .unwrap();
    assert_eq!(cmpl["choices"][0]["finish_reason"], "length");

    let cmpl_sse = client
        .post(format!("{base}/v1/completions"))
        .bearer_auth("secret-api")
        .json(&json!({"model": "test-qwen3", "prompt": "t2", "max_tokens": 2, "stream": true}))
        .send()
        .await
        .unwrap()
        .text()
        .await
        .unwrap();
    assert!(cmpl_sse.contains("text_completion") && cmpl_sse.contains("[DONE]"));

    // 6) Embeddings real prompt_tokens, dimensions truncation + L2 norm, base64, token-ID input (B7)
    let emb: Value = client
        .post(format!("{base}/v1/embeddings"))
        .bearer_auth("secret-api")
        .json(&json!({
            "model": "test-qwen3",
            "input": [2, 3],
            "dimensions": 16,
            "encoding_format": "base64"
        }))
        .send()
        .await
        .unwrap()
        .json()
        .await
        .unwrap();
    assert_eq!(emb["usage"]["prompt_tokens"], 2);
    let raw_bytes = BASE64
        .decode(emb["data"][0]["embedding"].as_str().unwrap())
        .unwrap();
    assert_eq!(raw_bytes.len(), 16 * 4);

    // 7) Responses SSE sequence_number + GET / DELETE / cancel + compact alias
    let r_resp: Value = client
        .post(format!("{base}/v1/responses"))
        .bearer_auth("secret-api")
        .json(&json!({"model": "test-qwen3", "input": "t2", "max_output_tokens": 2}))
        .send()
        .await
        .unwrap()
        .json()
        .await
        .unwrap();
    let rid = r_resp["id"].as_str().unwrap();
    let r_get = client
        .get(format!("{base}/v1/responses/{rid}"))
        .bearer_auth("secret-api")
        .send()
        .await
        .unwrap();
    assert_eq!(r_get.status(), 200);
    let r_del = client
        .delete(format!("{base}/v1/responses/{rid}"))
        .bearer_auth("secret-api")
        .send()
        .await
        .unwrap();
    assert_eq!(r_del.status(), 200);
    let r_sse = client
        .post(format!("{base}/v1/responses"))
        .bearer_auth("secret-api")
        .json(
            &json!({"model": "test-qwen3", "input": "t2", "max_output_tokens": 2, "stream": true}),
        )
        .send()
        .await
        .unwrap()
        .text()
        .await
        .unwrap();
    assert!(r_sse.contains("response.in_progress"));
    assert!(r_sse.contains("\"sequence_number\":0"));
    assert!(r_sse.contains("\"sequence_number\":1"));
    assert!(r_sse.contains("\"prompt_tokens_details\":{\"cached_tokens\":"));

    let compact_alias = client
        .post(format!("{base}/v1/responses/compact"))
        .bearer_auth("secret-api")
        .json(&json!({
            "model": "test-qwen3",
            "messages": [{"role": "user", "content": "t2"}]
        }))
        .send()
        .await
        .unwrap();
    assert_eq!(compact_alias.status(), 200);

    // 9) Utility endpoints: tokenize, detokenize, apply-template, infill, props, slots
    let tok_res: Value = client
        .post(format!("{base}/tokenize"))
        .bearer_auth("secret-api")
        .json(&json!({"model": "test-qwen3", "content": "<|im_start|>"}))
        .send()
        .await
        .unwrap()
        .json()
        .await
        .unwrap();
    let tokens = tok_res["tokens"].as_array().unwrap().clone();
    assert!(!tokens.is_empty());

    let detok_res: Value = client
        .post(format!("{base}/v1/detokenize"))
        .bearer_auth("secret-api")
        .json(&json!({"model": "test-qwen3", "tokens": tokens}))
        .send()
        .await
        .unwrap()
        .json()
        .await
        .unwrap();
    assert!(detok_res["content"].as_str().is_some());

    let tpl_res: Value = client
        .post(format!("{base}/apply-template"))
        .bearer_auth("secret-api")
        .json(&json!({"model": "test-qwen3", "messages": [{"role": "user", "content": "t2"}]}))
        .send()
        .await
        .unwrap()
        .json()
        .await
        .unwrap();
    assert!(tpl_res["prompt"].as_str().unwrap().contains("t2"));

    let infill_res = client
        .post(format!("{base}/infill"))
        .bearer_auth("secret-api")
        .json(&json!({"model": "test-qwen3", "input_prefix": "t2", "input_suffix": "t3", "max_tokens": 2}))
        .send()
        .await
        .unwrap();
    assert_eq!(infill_res.status(), 200);

    let props: Value = client
        .get(format!("{base}/props"))
        .send()
        .await
        .unwrap()
        .json()
        .await
        .unwrap();
    assert_eq!(props["chat_template_caps"]["supports_tools"], true);
    let slots: Value = client
        .get(format!("{base}/slots"))
        .send()
        .await
        .unwrap()
        .json()
        .await
        .unwrap();
    assert!(slots["models"].as_array().unwrap().len() == 1);

    // 10) Prometheus /metrics default + ?format=json fallback
    let prom_resp = client.get(format!("{base}/metrics")).send().await.unwrap();
    assert!(
        prom_resp.headers()["content-type"]
            .to_str()
            .unwrap()
            .contains("text/plain")
    );
    let prom = prom_resp.text().await.unwrap();
    assert!(prom.contains("dubu:requests_total"));
    assert!(prom.contains("dubu:time_to_first_token_seconds_bucket"));
    assert!(prom.contains("dubu:e2e_request_latency_seconds_bucket"));
    assert!(prom.contains("dubu:request_queue_time_seconds_bucket"));
    assert!(prom.contains("dubu:request_prefill_time_seconds_bucket"));
    assert!(prom.contains("dubu:request_decode_time_seconds_bucket"));
    assert!(prom.contains("dubu:model_requests_total"));
    assert!(prom.contains("dubu:kv_cache_usage_ratio"));
    assert!(prom.contains("dubu:prefix_cache_hit_ratio"));
    assert!(prom.contains("dubu:num_requests_running"));
    assert!(prom.contains("dubu:num_requests_waiting"));
    assert!(prom.contains("dubu:admission_queue_waiting"));
    assert!(prom.contains("dubu:requests_queued_total"));
    assert!(prom.contains("dubu:npu_gemm_ops_offloaded_total"));
    assert!(prom.contains("dubu:npu_concurrent_branch_ops_total"));
    assert!(prom.contains("dubu:npu_measured_gflops"));
    assert!(prom.contains("dubu:npu_fallback_total"));
    assert!(prom.contains("dubu:server_draining 0"));

    let json_m: Value = client
        .get(format!("{base}/metrics?format=json"))
        .send()
        .await
        .unwrap()
        .json()
        .await
        .unwrap();
    assert!(json_m.get("models").is_some());
    assert!(json_m["models"][0].get("kv_usage_ratio").is_some());
    assert!(json_m["models"][0].get("prefix_cache_hit_ratio").is_some());

    // 11) Verify stream_options.include_usage=false suppresses usage chunk while true includes cached_tokens,
    //     and prompt_cache_key is accepted on /v1/chat/completions & /v1/responses.
    let sse_no_usage = client
        .post(format!("{base}/v1/chat/completions"))
        .bearer_auth("secret-api")
        .json(&json!({
            "model": "test-qwen3",
            "prompt_cache_key": "cache-key-1",
            "messages": [{"role": "user", "content": "hi"}],
            "max_tokens": 2,
            "temperature": 0.0,
            "stream": true,
            "stream_options": {"include_usage": false}
        }))
        .send()
        .await
        .unwrap()
        .text()
        .await
        .unwrap();
    assert!(sse_no_usage.contains("data: [DONE]"));
    assert!(
        !sse_no_usage.contains("\"usage\":"),
        "include_usage=false must omit trailing usage chunk: {sse_no_usage}"
    );

    let sse_with_usage = client
        .post(format!("{base}/v1/chat/completions"))
        .bearer_auth("secret-api")
        .json(&json!({
            "model": "test-qwen3",
            "prompt_cache_key": "cache-key-1",
            "messages": [{"role": "user", "content": "hi"}],
            "max_tokens": 2,
            "temperature": 0.0,
            "stream": true,
            "stream_options": {"include_usage": true}
        }))
        .send()
        .await
        .unwrap()
        .text()
        .await
        .unwrap();
    assert!(sse_with_usage.contains("\"prompt_tokens_details\":{\"cached_tokens\":"));

    // 12) Verify /v1/responses exposes prompt_tokens_details.cached_tokens alongside input_tokens_details
    let resp_usage: Value = client
        .post(format!("{base}/v1/responses"))
        .bearer_auth("secret-api")
        .json(&json!({
            "model": "test-qwen3",
            "prompt_cache_key": "cache-key-1",
            "input": "hello cached tokens",
            "max_output_tokens": 4,
            "temperature": 0.0
        }))
        .send()
        .await
        .unwrap()
        .json()
        .await
        .unwrap();
    assert!(
        resp_usage
            .pointer("/usage/input_tokens_details/cached_tokens")
            .and_then(Value::as_u64)
            .is_some(),
        "expected /v1/responses usage.input_tokens_details.cached_tokens: {resp_usage}"
    );
    assert!(
        resp_usage
            .pointer("/usage/prompt_tokens_details/cached_tokens")
            .and_then(Value::as_u64)
            .is_some(),
        "expected /v1/responses usage.prompt_tokens_details.cached_tokens: {resp_usage}"
    );

    // 13) Verify graceful drain: /healthz stays 200, /readyz -> 503, new chat -> 503 Retry-After: 5
    state.begin_drain();
    assert_eq!(
        client
            .get(format!("{base}/healthz"))
            .send()
            .await
            .unwrap()
            .status(),
        200
    );
    assert_eq!(
        client
            .get(format!("{base}/readyz"))
            .send()
            .await
            .unwrap()
            .status(),
        503
    );
    let drained_chat = client
        .post(format!("{base}/v1/chat/completions"))
        .bearer_auth("secret-api")
        .json(&json!({
            "model": "test-qwen3",
            "messages": [{"role": "user", "content": "after drain"}],
            "max_tokens": 2
        }))
        .send()
        .await
        .unwrap();
    assert_eq!(drained_chat.status(), 503);
    assert_eq!(drained_chat.headers()["retry-after"], "5");
    let prom_drain = client
        .get(format!("{base}/metrics"))
        .send()
        .await
        .unwrap()
        .text()
        .await
        .unwrap();
    assert!(prom_drain.contains("dubu:server_draining 1"));

    srv.abort();
    let _ = std::fs::remove_file(&gguf_path);
}

#[test]
fn ling3_parsing_streaming_and_xml_tool_calls() {
    use crate::parsing::{SseStreamParser, parse_assistant_output};

    let raw = "checking weather</think>Calling now.\n<tool_call>get_weather\n<arg_key>city</arg_key>\n<arg_value>Seoul</arg_value>\n<arg_key>days</arg_key>\n<arg_value>2</arg_value>\n</tool_call><|role_end|>";
    let parsed = parse_assistant_output(raw, true);
    assert_eq!(
        parsed.reasoning_content.as_deref(),
        Some("checking weather")
    );
    assert_eq!(parsed.content, "Calling now.");
    assert_eq!(parsed.tool_calls.len(), 1);
    assert_eq!(parsed.tool_calls[0]["function"]["name"], "get_weather");
    let args: Value = serde_json::from_str(
        parsed.tool_calls[0]["function"]["arguments"]
            .as_str()
            .unwrap(),
    )
    .unwrap();
    assert_eq!(args["city"], "Seoul");
    assert_eq!(args["days"], 2);

    // Explicit <think>...</think> with starts_in_think=false and <|role_end|> suffix
    let p2 = parse_assistant_output("<think>2+2</think>4<|role_end|>", false);
    assert_eq!(p2.reasoning_content.as_deref(), Some("2+2"));
    assert_eq!(p2.content, "4");
    assert!(p2.tool_calls.is_empty());

    // Streaming split across </think> and <|role_end|> stop string
    let mut sp = SseStreamParser::new_with_think(vec!["<|role_end|>".into()], true);
    let mut thought = String::new();
    let mut answer = String::new();
    for piece in [
        "step ", "one", "</th", "ink>", "done", "<|role_", "end|>", "",
    ] {
        let (r, c, _) = sp.push(piece, piece.is_empty());
        thought.push_str(&r);
        answer.push_str(&c);
    }
    assert_eq!(thought, "step one");
    assert_eq!(answer, "done");

    for marker in [
        "<tool_call>",
        "</tool_call>",
        "<arg_key>",
        "</arg_key>",
        "<arg_value>",
        "</arg_value>",
        "</think>",
    ] {
        assert!(
            sp.is_channel_marker(marker),
            "expected is_channel_marker({marker:?}) to be true"
        );
    }
}

#[tokio::test]
async fn admission_queue_wait_absorbs_bursts_and_enforces_cap_and_drain() {
    use axum::http::StatusCode;
    use std::time::Duration;

    let dev = Device::init(BackendPreference::Auto).unwrap();
    let mut stack = DubuConfig::default();
    stack.server.max_concurrent_requests = 2;
    let state = Arc::new(ServerState::with_config(dev, vec![], stack));
    state.set_queue_wait_timeout(Some(Duration::from_millis(500)));
    state.set_max_admission_waiters(Some(2));

    // 1. Transient burst absorption: hold both slots, spawn 2 burst waiters, release after 25ms.
    let p1 = state.acquire_request_slot().unwrap();
    let p2 = state.acquire_request_slot().unwrap();
    let s_a = Arc::clone(&state);
    let s_b = Arc::clone(&state);
    let t_a = tokio::spawn(async move { s_a.acquire_request_slot_async().await });
    let t_b = tokio::spawn(async move { s_b.acquire_request_slot_async().await });

    // Wait until both burst callers are queued, then verify a 3rd caller trips the bounded cap.
    for _ in 0..50 {
        if state.metrics_snapshot().requests_waiting_admission == 2 {
            break;
        }
        tokio::time::sleep(Duration::from_millis(5)).await;
    }
    assert_eq!(
        state.metrics_snapshot().requests_waiting_admission,
        2,
        "expected both burst callers waiting in admission queue"
    );
    let overflow = state.acquire_request_slot_async().await;
    let overflow_resp = overflow.expect_err("3rd waiter should hit bounded admission queue cap");
    assert_eq!(overflow_resp.status(), StatusCode::SERVICE_UNAVAILABLE);
    assert_eq!(
        overflow_resp
            .headers()
            .get(axum::http::header::RETRY_AFTER)
            .and_then(|v| v.to_str().ok()),
        Some("1")
    );

    // Release the held slots: both queued burst callers must acquire cleanly with 0 errors.
    drop(p1);
    drop(p2);
    let qa = t_a.await.unwrap().expect("waiter A should acquire slot");
    let qb = t_b.await.unwrap().expect("waiter B should acquire slot");
    drop(qa);
    drop(qb);

    let snap = state.metrics_snapshot();
    assert_eq!(snap.requests_waiting_admission, 0);
    assert_eq!(snap.requests_queued_total, 2);
    assert_eq!(snap.requests_rejected_busy, 1);

    let prom = crate::metrics::render_prometheus_text(&state);
    assert!(
        prom.contains("dubu:admission_queue_waiting 0")
            && prom.contains("dubu:requests_queued_total 2"),
        "missing admission queue metrics in Prometheus output: {prom}"
    );

    // 2. Queue wait timeout: hold both slots with short 40ms timeout and expect fast 503.
    state.set_queue_wait_timeout(Some(Duration::from_millis(40)));
    let h1 = state.acquire_request_slot().unwrap();
    let h2 = state.acquire_request_slot().unwrap();
    let started = std::time::Instant::now();
    let timed_out = state
        .acquire_request_slot_async()
        .await
        .expect_err("expected 503 after queue wait timeout");
    assert_eq!(timed_out.status(), StatusCode::SERVICE_UNAVAILABLE);
    assert!(
        started.elapsed() >= Duration::from_millis(30)
            && started.elapsed() < Duration::from_millis(400),
        "unexpected timeout wait duration: {:?}",
        started.elapsed()
    );

    // 3. Instant graceful drain wakeup: waiter with 10s budget must abort immediately on begin_drain().
    state.set_queue_wait_timeout(Some(Duration::from_secs(10)));
    let s_drain = Arc::clone(&state);
    let drain_started = std::time::Instant::now();
    let t_drain = tokio::spawn(async move { s_drain.acquire_request_slot_async().await });
    tokio::time::sleep(Duration::from_millis(15)).await;
    state.begin_drain();
    let drain_resp = t_drain
        .await
        .unwrap()
        .expect_err("waiter must fail fast on begin_drain()");
    assert_eq!(drain_resp.status(), StatusCode::SERVICE_UNAVAILABLE);
    assert_eq!(
        drain_resp
            .headers()
            .get(axum::http::header::RETRY_AFTER)
            .and_then(|v| v.to_str().ok()),
        Some("5")
    );
    assert!(
        drain_started.elapsed() < Duration::from_millis(400),
        "drain wakeup should not wait for full queue_wait_timeout: {:?}",
        drain_started.elapsed()
    );
    drop(h1);
    drop(h2);
}

#[test]
fn batcher_config_decouples_prefill_chunk_from_http_concurrency() {
    assert_eq!(
        dubu::serving::DubuConfig::default()
            .server
            .max_concurrent_requests,
        16
    );

    // 128 GiB Strix Halo default: engine.max_batch=512 (prefill scratch) + server concurrency=64.
    let (cfg, opts) = crate::state::batcher_config_for_server(512, 64, false, 0);
    assert_eq!(cfg.max_batch, 512);
    assert_eq!(cfg.prefill_chunk_size, 512);
    assert_eq!(opts.max_prefill_tokens_per_step, 512);
    assert!(cfg.max_queue_depth >= 512);

    // Lowering HTTP concurrency never shrinks prefill chunking.
    let (low_c_cfg, low_c_opts) = crate::state::batcher_config_for_server(512, 8, false, 0);
    assert_eq!(low_c_cfg.prefill_chunk_size, 512);
    assert_eq!(low_c_opts.max_prefill_tokens_per_step, 512);

    // High HTTP concurrency expands batcher queue depth while preserving 512-tok prefill chunks.
    let (high_c_cfg, high_c_opts) = crate::state::batcher_config_for_server(512, 256, true, 7);
    assert_eq!(high_c_cfg.prefill_chunk_size, 512);
    assert_eq!(high_c_opts.max_prefill_tokens_per_step, 512);
    assert_eq!(high_c_cfg.max_queue_depth, 1024);
    assert!(high_c_opts.enable_suffix_spec);
    assert_eq!(high_c_opts.suffix_max_draft, 7);

    // Compact devices align prefill chunking with their smaller engine scratch budget.
    let (compact_cfg, compact_opts) = crate::state::batcher_config_for_server(128, 8, false, 0);
    assert_eq!(compact_cfg.prefill_chunk_size, 128);
    assert_eq!(compact_opts.max_prefill_tokens_per_step, 128);
}
