use std::net::SocketAddr;
use std::path::PathBuf;
use std::sync::Arc;
use std::time::Duration;

use dubu_core::{StackConfig, quantize_q4_k_row};
use dubu_gguf::{GgmlType, GgufValue, GgufWriter};
use dubu_kernels::{BackendPreference, UmaDevice};
use dubu_kv::KvDType;
use dubu_server::{CatalogModel, ModelRole, ServerState, SsdOffloadConfig, build_router};
use futures_util::{SinkExt, StreamExt};
use serde_json::{Value, json};
use tokio::io::{AsyncReadExt, AsyncWriteExt};
use tokio::net::{TcpListener, TcpStream};
use tokio_tungstenite::connect_async;
use tokio_tungstenite::tungstenite::Message as WsMsg;

struct TempModelGuard(PathBuf);

impl Drop for TempModelGuard {
    fn drop(&mut self) {
        let _ = std::fs::remove_file(&self.0);
        let cache = self.0.with_file_name(format!(
            "{}.dubu-cache",
            self.0.file_name().unwrap_or_default().to_string_lossy()
        ));
        let _ = std::fs::remove_file(cache);
    }
}

fn write_synthetic_qwen3_gguf(tag: &str, n_layers: usize, vocab: usize) -> TempModelGuard {
    let hidden = 256usize;
    let inter = 512usize;
    let n_heads = 4usize;
    let n_kv_heads = 2usize;
    let head_dim = 64usize;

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

    let eos_id = (vocab - 1) as u32;
    let tokens: Vec<GgufValue> = (0..vocab)
        .map(|i| {
            if i == 0 {
                GgufValue::String("<|im_start|>".into())
            } else if i as u32 == eos_id {
                GgufValue::String("<|im_end|>".into())
            } else {
                GgufValue::String(format!("t{i}"))
            }
        })
        .collect();

    let mut w = GgufWriter::new();
    w.add_kv("general.architecture", GgufValue::String("qwen3".into()));
    w.add_kv("qwen3.block_count", GgufValue::U32(n_layers as u32));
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
    w.add_kv("tokenizer.ggml.eos_token_id", GgufValue::U32(eos_id));

    w.add_tensor(
        "token_embd.weight",
        vec![hidden, vocab],
        GgmlType::Q4_K,
        &emb,
    );
    w.add_tensor("output.weight", vec![hidden, vocab], GgmlType::Q4_K, &out_w);
    w.add_tensor("output_norm.weight", vec![hidden], GgmlType::F32, &out_n);

    let mut layer_tensors: Vec<(String, Vec<usize>, GgmlType, Vec<u8>)> = Vec::new();
    for l in 0..n_layers {
        let s = 1.0 + l as f32 * 0.13;
        layer_tensors.push((
            format!("blk.{l}.attn_norm.weight"),
            vec![hidden],
            GgmlType::F32,
            mv(hidden),
        ));
        layer_tensors.push((
            format!("blk.{l}.attn_q.weight"),
            vec![hidden, n_heads * head_dim],
            GgmlType::Q4_K,
            mk(0.011 * s, n_heads * head_dim, hidden),
        ));
        layer_tensors.push((
            format!("blk.{l}.attn_k.weight"),
            vec![hidden, n_kv_heads * head_dim],
            GgmlType::Q4_K,
            mk(0.012 * s, n_kv_heads * head_dim, hidden),
        ));
        layer_tensors.push((
            format!("blk.{l}.attn_v.weight"),
            vec![hidden, n_kv_heads * head_dim],
            GgmlType::Q4_K,
            mk(0.013 * s, n_kv_heads * head_dim, hidden),
        ));
        layer_tensors.push((
            format!("blk.{l}.attn_q_norm.weight"),
            vec![head_dim],
            GgmlType::F32,
            mv(head_dim),
        ));
        layer_tensors.push((
            format!("blk.{l}.attn_k_norm.weight"),
            vec![head_dim],
            GgmlType::F32,
            mv(head_dim),
        ));
        layer_tensors.push((
            format!("blk.{l}.attn_output.weight"),
            vec![n_heads * head_dim, hidden],
            GgmlType::Q4_K,
            mk(0.014 * s, hidden, n_heads * head_dim),
        ));
        layer_tensors.push((
            format!("blk.{l}.ffn_norm.weight"),
            vec![hidden],
            GgmlType::F32,
            mv(hidden),
        ));
        layer_tensors.push((
            format!("blk.{l}.ffn_gate.weight"),
            vec![hidden, inter],
            GgmlType::Q4_K,
            mk(0.015 * s, inter, hidden),
        ));
        layer_tensors.push((
            format!("blk.{l}.ffn_up.weight"),
            vec![hidden, inter],
            GgmlType::Q4_K,
            mk(0.016 * s, inter, hidden),
        ));
        layer_tensors.push((
            format!("blk.{l}.ffn_down.weight"),
            vec![inter, hidden],
            GgmlType::Q4_K,
            mk(0.017 * s, hidden, inter),
        ));
    }
    for (name, dims, dtype, bytes) in &layer_tensors {
        w.add_tensor(name, dims.clone(), *dtype, bytes);
    }

    let path = std::env::temp_dir().join(format!(
        "dubu_server_chaos_{tag}_{}.gguf",
        std::process::id()
    ));
    w.write_to(&path).unwrap();
    TempModelGuard(path)
}

async fn http_req(addr: SocketAddr, method: &str, path: &str, body: Option<&str>) -> (u16, String) {
    let mut stream = TcpStream::connect(addr).await.unwrap();
    let req = if let Some(b) = body {
        format!(
            "{method} {path} HTTP/1.1\r\nHost: localhost\r\nContent-Type: application/json\r\nConnection: close\r\nContent-Length: {}\r\n\r\n{b}",
            b.len()
        )
    } else {
        format!("{method} {path} HTTP/1.1\r\nHost: localhost\r\nConnection: close\r\n\r\n")
    };
    stream.write_all(req.as_bytes()).await.unwrap();
    let mut out = Vec::new();
    stream.read_to_end(&mut out).await.unwrap();
    let raw = String::from_utf8_lossy(&out).into_owned();
    let (head, resp_body) = raw.split_once("\r\n\r\n").unwrap_or((raw.as_str(), ""));
    let status = head
        .lines()
        .next()
        .and_then(|l| l.split_whitespace().nth(1))
        .and_then(|c| c.parse::<u16>().ok())
        .unwrap_or(0);
    (status, resp_body.to_owned())
}

async fn spawn_server(catalog: Vec<CatalogModel>) -> (SocketAddr, tokio::task::JoinHandle<()>) {
    let dev = UmaDevice::init(BackendPreference::Auto).unwrap();
    let state = Arc::new(ServerState::new(dev, catalog));
    let listener = TcpListener::bind("127.0.0.1:0").await.unwrap();
    let addr = listener.local_addr().unwrap();
    let handle = tokio::spawn(async move {
        axum::serve(listener, build_router(state)).await.unwrap();
    });
    (addr, handle)
}

async fn spawn_server_with_stack(
    catalog: Vec<CatalogModel>,
    stack: StackConfig,
) -> (Arc<ServerState>, SocketAddr, tokio::task::JoinHandle<()>) {
    let dev = UmaDevice::init(BackendPreference::Auto).unwrap();
    let state = Arc::new(ServerState::with_config(dev, catalog, stack));
    let listener = TcpListener::bind("127.0.0.1:0").await.unwrap();
    let addr = listener.local_addr().unwrap();
    let router = build_router(Arc::clone(&state));
    let handle = tokio::spawn(async move {
        axum::serve(listener, router).await.unwrap();
    });
    (state, addr, handle)
}

async fn send_sse_and_drop_early(addr: SocketAddr, path: &str, body: &str) {
    let mut stream = TcpStream::connect(addr).await.unwrap();
    let req = format!(
        "POST {path} HTTP/1.1\r\nHost: localhost\r\nContent-Type: application/json\r\nConnection: close\r\nContent-Length: {}\r\n\r\n{body}",
        body.len()
    );
    stream.write_all(req.as_bytes()).await.unwrap();
    let mut buf = [0u8; 256];
    let _ = stream.read(&mut buf).await;
    drop(stream);
}

#[tokio::test]
async fn async_load_failure_and_concurrent_unload_never_wedge_slot() {
    let catalog = vec![CatalogModel {
        id: "broken-model".to_owned(),
        path: PathBuf::from("definitely-nonexistent-stress-model.gguf"),
        max_context_len: 512,
        kv_dtype: KvDType::F16,
        repack_soa: false,
        ssd_offload: SsdOffloadConfig::default(),
        role: ModelRole::default(),
        max_batch: None,
        npu_offload: dubu_server::NpuOffloadConfig::default(),
    }];
    let (addr, srv) = spawn_server(catalog).await;

    let (status, body) = http_req(
        addr,
        "POST",
        "/models/load",
        Some(r#"{"model":"broken-model","async":true}"#),
    )
    .await;
    assert_eq!(status, 200, "body={body}");
    let v: Value = serde_json::from_str(&body).unwrap();
    assert_eq!(v["status"], "loading");

    // Wait for background load task to finish failing and reset state via LoadGuard / error path.
    let mut settled = false;
    for _ in 0..40 {
        let (st, mbody) = http_req(addr, "GET", "/models", None).await;
        assert_eq!(st, 200);
        let mv: Value = serde_json::from_str(&mbody).unwrap();
        let entry = mv["data"]
            .as_array()
            .unwrap()
            .iter()
            .find(|m| m["id"] == "broken-model")
            .unwrap();
        if entry["status"]["value"] == "unloaded" {
            settled = true;
            break;
        }
        tokio::time::sleep(Duration::from_millis(25)).await;
    }
    assert!(settled, "slot stayed stuck in loading state");

    // Blast concurrent load/unload requests to ensure no deadlock or wedged Loading state.
    let mut handles = Vec::new();
    for i in 0..16 {
        handles.push(tokio::spawn(async move {
            if i % 2 == 0 {
                http_req(
                    addr,
                    "POST",
                    "/models/load",
                    Some(r#"{"model":"broken-model","async":true}"#),
                )
                .await
            } else {
                http_req(
                    addr,
                    "POST",
                    "/models/unload",
                    Some(r#"{"model":"broken-model"}"#),
                )
                .await
            }
        }));
    }
    for h in handles {
        let (st, _) = h.await.unwrap();
        assert!(
            st == 200 || st == 400 || st == 500,
            "unexpected status={st}"
        );
    }

    tokio::time::sleep(Duration::from_millis(150)).await;
    let (st, mbody) = http_req(addr, "GET", "/models", None).await;
    assert_eq!(st, 200);
    let mv: Value = serde_json::from_str(&mbody).unwrap();
    assert_eq!(mv["data"][0]["status"]["value"], "unloaded");

    srv.abort();
}

#[tokio::test]
async fn strict_model_resolution_rejects_unknown_and_unloaded_explicit_models() {
    let catalog = vec![CatalogModel {
        id: "cold-model".to_owned(),
        path: PathBuf::from("cold-model.gguf"),
        max_context_len: 512,
        kv_dtype: KvDType::F16,
        repack_soa: false,
        ssd_offload: SsdOffloadConfig::default(),
        role: ModelRole::default(),
        max_batch: None,
        npu_offload: dubu_server::NpuOffloadConfig::default(),
    }];
    let (addr, srv) = spawn_server(catalog).await;

    for (path, payload) in [
        (
            "/v1/chat/completions",
            json!({"model": "unknown-model", "messages": [{"role": "user", "content": "hi"}]}),
        ),
        (
            "/v1/completions",
            json!({"model": "unknown-model", "prompt": "hi"}),
        ),
        (
            "/completion",
            json!({"model": "unknown-model", "prompt": "hi"}),
        ),
        (
            "/v1/embeddings",
            json!({"model": "unknown-model", "input": "hi"}),
        ),
        (
            "/v1/lora/load",
            json!({"model": "unknown-model", "path": "test.gguf"}),
        ),
    ] {
        let (st, body) = http_req(addr, "POST", path, Some(&payload.to_string())).await;
        assert_eq!(st, 404, "unknown model on {path}: body={body}");
    }

    for (path, payload) in [
        (
            "/v1/chat/completions",
            json!({"model": "cold-model", "messages": [{"role": "user", "content": "hi"}]}),
        ),
        (
            "/v1/completions",
            json!({"model": "cold-model", "prompt": "hi"}),
        ),
        (
            "/completion",
            json!({"model": "cold-model", "prompt": "hi"}),
        ),
        (
            "/v1/embeddings",
            json!({"model": "cold-model", "input": "hi"}),
        ),
        (
            "/v1/lora/load",
            json!({"model": "cold-model", "path": "test.gguf"}),
        ),
    ] {
        let (st, body) = http_req(addr, "POST", path, Some(&payload.to_string())).await;
        assert_eq!(st, 503, "unloaded model on {path}: body={body}");
    }

    srv.abort();
}

#[tokio::test]
async fn validation_guards_reject_bad_sampling_and_oversized_stop_lists() {
    let (addr, srv) = spawn_server(Vec::new()).await;

    let too_many_stops: Vec<String> = (0..17).map(|i| format!("STOP_{i}")).collect();
    let long_stop = "x".repeat(300);

    for (path, body) in [
        (
            "/v1/chat/completions",
            json!({
                "messages": [{"role": "user", "content": "hi"}],
                "temperature": -0.5
            }),
        ),
        (
            "/v1/chat/completions",
            json!({
                "messages": [{"role": "user", "content": "hi"}],
                "top_p": 1.5
            }),
        ),
        (
            "/v1/chat/completions",
            json!({
                "messages": [{"role": "user", "content": "hi"}],
                "stop": too_many_stops
            }),
        ),
        (
            "/v1/chat/completions",
            json!({
                "messages": [{"role": "user", "content": "hi"}],
                "stop": [long_stop]
            }),
        ),
        (
            "/v1/completions",
            json!({"prompt": "hi", "temperature": -1.0}),
        ),
        (
            "/v1/completions",
            json!({"prompt": "hi", "stop": too_many_stops}),
        ),
        ("/completion", json!({"prompt": "hi", "temperature": -0.2})),
    ] {
        let (st, resp) = http_req(addr, "POST", path, Some(&body.to_string())).await;
        assert_eq!(
            st, 400,
            "expected 400 for {path} payload={body}, got {resp}"
        );
    }

    srv.abort();
}

#[tokio::test]
async fn http_concurrent_mixed_workload_chat_completions_responses_embeddings_zero_errors() {
    let model = write_synthetic_qwen3_gguf("mixed_http", 1, 64);
    let mut stack = StackConfig::default();
    stack.server.max_concurrent_requests = 32;
    stack.server.max_loaded_models = 1;
    let (state, addr, srv) = spawn_server_with_stack(
        vec![CatalogModel {
            id: "stress-qwen3".into(),
            path: model.0.clone(),
            max_context_len: 2048,
            kv_dtype: KvDType::F16,
            repack_soa: true,
            max_batch: Some(8),
            ssd_offload: SsdOffloadConfig::default(),
            role: ModelRole::default(),
            npu_offload: dubu_server::NpuOffloadConfig::default(),
        }],
        stack,
    )
    .await;
    state.load_model("stress-qwen3").await.unwrap();

    // Seed prefix cache with a long shared system message (>= 32 tokens).
    let shared_sys = "<|im_start|>".repeat(40);
    let seed_body = json!({
        "model": "stress-qwen3",
        "messages": [
            {"role": "system", "content": shared_sys},
            {"role": "user", "content": "t2 t3"}
        ],
        "max_tokens": 4,
        "temperature": 0.0
    })
    .to_string();
    let (st, b) = http_req(addr, "POST", "/v1/chat/completions", Some(&seed_body)).await;
    assert_eq!(st, 200, "seed failed: {b}");

    let mut handles = Vec::new();
    for idx in 0..32usize {
        let sys_copy = shared_sys.clone();
        handles.push(tokio::spawn(async move {
            match idx % 6 {
                0 => {
                    let body = json!({
                        "model": "stress-qwen3",
                        "messages": [
                            {"role": "system", "content": sys_copy},
                            {"role": "user", "content": format!("t{}", 10 + (idx % 20))}
                        ],
                        "max_tokens": 4,
                        "temperature": 0.0
                    })
                    .to_string();
                    let (st, resp) =
                        http_req(addr, "POST", "/v1/chat/completions", Some(&body)).await;
                    assert_eq!(st, 200, "chat failed: {resp}");
                    let v: Value = serde_json::from_str(&resp).unwrap();
                    assert!(
                        v["usage"]["prompt_tokens_details"]["cached_tokens"]
                            .as_u64()
                            .unwrap()
                            >= 16,
                        "expected prefix cache hit: {v}"
                    );
                }
                1 => {
                    let body = json!({
                        "model": "stress-qwen3",
                        "messages": [{"role": "user", "content": "t2 t3"}],
                        "max_tokens": 3,
                        "stream": true
                    })
                    .to_string();
                    let (st, resp) =
                        http_req(addr, "POST", "/v1/chat/completions", Some(&body)).await;
                    assert_eq!(st, 200, "chat stream failed: {resp}");
                    assert!(resp.contains("data: [DONE]"), "missing DONE: {resp}");
                }
                2 => {
                    let body = json!({
                        "model": "stress-qwen3",
                        "prompt": "t2 t3",
                        "max_tokens": 4
                    })
                    .to_string();
                    let (st, resp) = http_req(addr, "POST", "/v1/completions", Some(&body)).await;
                    assert_eq!(st, 200, "completions failed: {resp}");
                }
                3 => {
                    let body = json!({
                        "model": "stress-qwen3",
                        "prompt": "t2 t3",
                        "n_predict": 4,
                        "return_tokens": true
                    })
                    .to_string();
                    let (st, resp) = http_req(addr, "POST", "/completion", Some(&body)).await;
                    assert_eq!(st, 200, "llama completion failed: {resp}");
                }
                4 => {
                    let body = json!({
                        "model": "stress-qwen3",
                        "input": format!("t2 t{}", 4 + (idx % 20)),
                        "max_output_tokens": 4,
                        "stream": idx % 2 == 0
                    })
                    .to_string();
                    let (st, resp) = http_req(addr, "POST", "/v1/responses", Some(&body)).await;
                    assert_eq!(st, 200, "responses failed: {resp}");
                }
                _ => {
                    if idx % 12 == 5 {
                        let body = json!({
                            "model": "stress-qwen3",
                            "input": "t2 t3"
                        })
                        .to_string();
                        let (st, resp) =
                            http_req(addr, "POST", "/v1/embeddings", Some(&body)).await;
                        assert_eq!(st, 200, "embeddings failed: {resp}");
                    } else {
                        let body = json!({
                            "model": "stress-qwen3",
                            "strategy": "deterministic_fold",
                            "preserve_recent": 1,
                            "messages": [
                                {"role": "system", "content": "sys"},
                                {"role": "user", "content": "u1"},
                                {"role": "assistant", "content": "a1"},
                                {"role": "user", "content": "u2"}
                            ]
                        })
                        .to_string();
                        let (st, resp) = http_req(addr, "POST", "/v1/compact", Some(&body)).await;
                        assert_eq!(st, 200, "compact failed: {resp}");
                    }
                }
            }
        }));
    }
    for h in handles {
        h.await.unwrap();
    }

    let (hst, hbody) = http_req(addr, "GET", "/health", None).await;
    assert_eq!(hst, 200);
    let hv: Value = serde_json::from_str(&hbody).unwrap();
    assert_eq!(hv["stack"]["available_request_slots"], 32);
    assert_eq!(hv["metrics"]["requests_failed"], 0);
    assert_eq!(hv["metrics"]["requests_in_flight"], 0);

    srv.abort();
}

#[tokio::test]
async fn backpressure_enforced_uniformly_across_all_endpoints() {
    let model = write_synthetic_qwen3_gguf("backpressure", 1, 64);
    let mut stack = StackConfig::default();
    stack.server.max_concurrent_requests = 1;
    let (state, addr, srv) = spawn_server_with_stack(
        vec![CatalogModel {
            id: "bp-model".into(),
            path: model.0.clone(),
            max_context_len: 128,
            kv_dtype: KvDType::F16,
            repack_soa: true,
            max_batch: Some(4),
            ssd_offload: SsdOffloadConfig::default(),
            role: ModelRole::Live,
            npu_offload: dubu_server::NpuOffloadConfig::default(),
        }],
        stack,
    )
    .await;
    state.load_model("bp-model").await.unwrap();

    let held = state.acquire_request_slot().unwrap();
    for (path, payload) in [
        (
            "/v1/chat/completions",
            json!({"model": "bp-model", "messages": [{"role": "user", "content": "t2"}]}),
        ),
        (
            "/v1/completions",
            json!({"model": "bp-model", "prompt": "t2"}),
        ),
        ("/completion", json!({"model": "bp-model", "prompt": "t2"})),
        (
            "/v1/embeddings",
            json!({"model": "bp-model", "input": "t2"}),
        ),
        (
            "/v1/responses",
            json!({"model": "bp-model", "input": "t2", "stream": false}),
        ),
        (
            "/v1/responses",
            json!({"model": "bp-model", "input": "t2", "stream": true}),
        ),
        (
            "/v1/compact",
            json!({"model": "bp-model", "messages": [{"role": "user", "content": "t2"}]}),
        ),
    ] {
        let (st, resp) = http_req(addr, "POST", path, Some(&payload.to_string())).await;
        assert_eq!(st, 503, "expected 503 on {path}, got {st}: {resp}");
        assert!(resp.contains("server_busy"), "{path}: {resp}");
    }

    let (mut ws, _) = connect_async(format!("ws://{addr}/v1/realtime"))
        .await
        .unwrap();
    let _created = ws.next().await.unwrap().unwrap();
    ws.send(WsMsg::Text(
        json!({"type": "response.create", "response": {"max_output_tokens": 2}})
            .to_string()
            .into(),
    ))
    .await
    .unwrap();
    let err_msg = tokio::time::timeout(Duration::from_secs(3), ws.next())
        .await
        .unwrap()
        .unwrap()
        .unwrap();
    let err_ev: Value = serde_json::from_str(err_msg.to_text().unwrap()).unwrap();
    assert_eq!(err_ev["type"], "error");
    assert_eq!(err_ev["error"]["code"], "server_busy");

    drop(held);
    let (st, resp) = http_req(
        addr,
        "POST",
        "/v1/responses",
        Some(r#"{"model":"bp-model","input":"t2","max_output_tokens":2}"#),
    )
    .await;
    assert_eq!(st, 200, "expected recovery after permit release: {resp}");
    srv.abort();
}

#[tokio::test]
async fn sse_client_abrupt_disconnect_storm_cancels_work_and_recovers_permits() {
    let model = write_synthetic_qwen3_gguf("sse_drop", 1, 64);
    let mut stack = StackConfig::default();
    stack.server.max_concurrent_requests = 4;
    let (state, addr, srv) = spawn_server_with_stack(
        vec![CatalogModel {
            id: "sse-model".into(),
            path: model.0.clone(),
            max_context_len: 128,
            kv_dtype: KvDType::F16,
            repack_soa: true,
            max_batch: Some(4),
            ssd_offload: SsdOffloadConfig::default(),
            role: ModelRole::default(),
            npu_offload: dubu_server::NpuOffloadConfig::default(),
        }],
        stack,
    )
    .await;
    state.load_model("sse-model").await.unwrap();

    let mut handles = Vec::new();
    for i in 0..24usize {
        handles.push(tokio::spawn(async move {
            if i % 2 == 0 {
                let body = json!({
                    "model": "sse-model",
                    "messages": [{"role": "user", "content": "t2 t3 t4"}],
                    "max_tokens": 64,
                    "stream": true
                })
                .to_string();
                send_sse_and_drop_early(addr, "/v1/chat/completions", &body).await;
            } else {
                let body = json!({
                    "model": "sse-model",
                    "input": "t2 t3 t4",
                    "max_output_tokens": 64,
                    "stream": true
                })
                .to_string();
                send_sse_and_drop_early(addr, "/v1/responses", &body).await;
            }
        }));
    }
    for h in handles {
        h.await.unwrap();
    }

    let mut recovered = false;
    for _ in 0..40 {
        let (st, hbody) = http_req(addr, "GET", "/health", None).await;
        assert_eq!(st, 200);
        let hv: Value = serde_json::from_str(&hbody).unwrap();
        if hv["stack"]["available_request_slots"] == 4 && hv["metrics"]["requests_in_flight"] == 0 {
            recovered = true;
            break;
        }
        tokio::time::sleep(Duration::from_millis(25)).await;
    }
    assert!(
        recovered,
        "permits did not recover after SSE disconnect storm"
    );

    let (st, resp) = http_req(
        addr,
        "POST",
        "/v1/chat/completions",
        Some(r#"{"model":"sse-model","messages":[{"role":"user","content":"t2"}],"max_tokens":3}"#),
    )
    .await;
    assert_eq!(st, 200, "follow-up failed: {resp}");
    srv.abort();
}

#[tokio::test]
async fn request_timeout_returns_504_and_recovers_permits() {
    let model = write_synthetic_qwen3_gguf("timeout_504", 2, 64);
    let mut stack = StackConfig::default();
    stack.server.max_concurrent_requests = 2;
    stack.server.request_timeout_secs = 1;
    let (state, addr, srv) = spawn_server_with_stack(
        vec![CatalogModel {
            id: "to-model".into(),
            path: model.0.clone(),
            max_context_len: 4096,
            kv_dtype: KvDType::F16,
            repack_soa: true,
            max_batch: Some(4),
            ssd_offload: SsdOffloadConfig::default(),
            role: ModelRole::default(),
            npu_offload: dubu_server::NpuOffloadConfig::default(),
        }],
        stack,
    )
    .await;
    state.load_model("to-model").await.unwrap();
    state.set_request_timeout(Some(Duration::from_millis(1)));

    let long_prompt = "<|im_start|>".repeat(64);
    let body = json!({
        "model": "to-model",
        "messages": [{"role": "user", "content": long_prompt}],
        "max_tokens": 32,
        "temperature": 0.0
    })
    .to_string();
    let (st, resp) = http_req(addr, "POST", "/v1/chat/completions", Some(&body)).await;
    assert_eq!(st, 504, "expected 504 timeout, got {st}: {resp}");
    assert!(resp.contains("timeout_error"), "resp={resp}");

    let mut settled = false;
    for _ in 0..40 {
        let (hst, hbody) = http_req(addr, "GET", "/health", None).await;
        assert_eq!(hst, 200);
        let hv: Value = serde_json::from_str(&hbody).unwrap();
        if hv["stack"]["available_request_slots"] == 2
            && hv["metrics"]["requests_timed_out"].as_u64().unwrap_or(0) >= 1
        {
            settled = true;
            break;
        }
        tokio::time::sleep(Duration::from_millis(25)).await;
    }
    assert!(settled, "permits or timeout metric failed to settle");

    state.set_request_timeout(None);
    let (ok_st, ok_resp) = http_req(
        addr,
        "POST",
        "/v1/chat/completions",
        Some(r#"{"model":"to-model","messages":[{"role":"user","content":"t2"}],"max_tokens":2}"#),
    )
    .await;
    assert_eq!(ok_st, 200, "healthy follow-up failed: {ok_resp}");
    srv.abort();
}

#[tokio::test]
async fn load_unload_race_never_resurrects_unloaded_model_under_traffic() {
    let model = write_synthetic_qwen3_gguf("load_unload_race", 1, 64);
    let mut stack = StackConfig::default();
    stack.server.max_concurrent_requests = 8;
    let (_state, addr, srv) = spawn_server_with_stack(
        vec![CatalogModel {
            id: "race-model".into(),
            path: model.0.clone(),
            max_context_len: 128,
            kv_dtype: KvDType::F16,
            repack_soa: true,
            max_batch: Some(4),
            ssd_offload: SsdOffloadConfig::default(),
            role: ModelRole::default(),
            npu_offload: dubu_server::NpuOffloadConfig::default(),
        }],
        stack,
    )
    .await;

    let mut traffic = Vec::new();
    for _ in 0..8 {
        traffic.push(tokio::spawn(async move {
            for _ in 0..10 {
                let (st, resp) = http_req(
                    addr,
                    "POST",
                    "/v1/chat/completions",
                    Some(r#"{"model":"race-model","messages":[{"role":"user","content":"t2"}],"max_tokens":2}"#),
                )
                .await;
                assert!(st == 200 || st == 503, "unexpected st={st}: {resp}");
                tokio::time::sleep(Duration::from_millis(10)).await;
            }
        }));
    }

    for _ in 0..8 {
        let (lst, lbody) = http_req(
            addr,
            "POST",
            "/models/load",
            Some(r#"{"model":"race-model","async":true}"#),
        )
        .await;
        assert_eq!(lst, 200, "load failed: {lbody}");
        let (ust, ubody) = http_req(
            addr,
            "POST",
            "/models/unload",
            Some(r#"{"model":"race-model"}"#),
        )
        .await;
        assert_eq!(ust, 200, "unload failed: {ubody}");
    }

    for h in traffic {
        h.await.unwrap();
    }

    // Final unload must settle permanently as unloaded (no resurrection from queued load tasks).
    let (ust, _) = http_req(
        addr,
        "POST",
        "/models/unload",
        Some(r#"{"model":"race-model"}"#),
    )
    .await;
    assert_eq!(ust, 200);
    tokio::time::sleep(Duration::from_millis(250)).await;

    let (mst, mbody) = http_req(addr, "GET", "/models", None).await;
    assert_eq!(mst, 200);
    let mv: Value = serde_json::from_str(&mbody).unwrap();
    assert_eq!(
        mv["data"][0]["status"]["value"], "unloaded",
        "unloaded model was resurrected: {mv}"
    );
    srv.abort();
}

#[tokio::test]
async fn realtime_websocket_stress_concurrent_sessions_barge_in_and_invalid_payloads() {
    let model = write_synthetic_qwen3_gguf("realtime_stress", 1, 64);
    let mut stack = StackConfig::default();
    stack.server.max_concurrent_requests = 8;
    let (state, addr, srv) = spawn_server_with_stack(
        vec![CatalogModel {
            id: "rt-model".into(),
            path: model.0.clone(),
            max_context_len: 128,
            kv_dtype: KvDType::F16,
            repack_soa: true,
            max_batch: Some(4),
            ssd_offload: SsdOffloadConfig::default(),
            role: ModelRole::Live,
            npu_offload: dubu_server::NpuOffloadConfig::default(),
        }],
        stack,
    )
    .await;
    state.load_model("rt-model").await.unwrap();

    let mut handles = Vec::new();
    for s_idx in 0..6usize {
        handles.push(tokio::spawn(async move {
            let (mut ws, _) = connect_async(format!("ws://{addr}/v1/realtime"))
                .await
                .unwrap();
            let created = ws.next().await.unwrap().unwrap();
            let cv: Value = serde_json::from_str(created.to_text().unwrap()).unwrap();
            assert_eq!(cv["type"], "session.created");

            // Invalid JSON & invalid base64 must return structured errors without dropping socket.
            ws.send(WsMsg::Text("{not-json".into())).await.unwrap();
            let ej: Value =
                serde_json::from_str(ws.next().await.unwrap().unwrap().to_text().unwrap()).unwrap();
            assert_eq!(ej["type"], "error");
            assert_eq!(ej["error"]["code"], "invalid_json");

            ws.send(WsMsg::Text(
                json!({"type": "input_audio_buffer.append", "audio": "!!!not-base64!!!"})
                    .to_string()
                    .into(),
            ))
            .await
            .unwrap();
            let eb: Value =
                serde_json::from_str(ws.next().await.unwrap().unwrap().to_text().unwrap()).unwrap();
            assert_eq!(eb["type"], "error");
            assert_eq!(eb["error"]["code"], "invalid_audio_base64");

            // Create item, barge-in with rapid response.create + response.cancel, then finish one clean response.
            ws.send(WsMsg::Text(
                json!({
                    "type": "conversation.item.create",
                    "item": {"role": "user", "content": format!("t2 t{}", 3 + s_idx)}
                })
                .to_string()
                .into(),
            ))
            .await
            .unwrap();
            let _ = ws.next().await.unwrap().unwrap();

            ws.send(WsMsg::Text(
                json!({"type": "response.create", "response": {"max_output_tokens": 16}})
                    .to_string()
                    .into(),
            ))
            .await
            .unwrap();
            ws.send(WsMsg::Text(
                json!({"type": "response.cancel"}).to_string().into(),
            ))
            .await
            .unwrap();

            ws.send(WsMsg::Text(
                json!({"type": "response.create", "response": {"max_output_tokens": 3}})
                    .to_string()
                    .into(),
            ))
            .await
            .unwrap();

            let mut done_count = 0usize;
            for _ in 0..64 {
                let msg = tokio::time::timeout(Duration::from_secs(5), ws.next())
                    .await
                    .unwrap()
                    .unwrap()
                    .unwrap();
                if let Ok(txt) = msg.to_text()
                    && let Ok(v) = serde_json::from_str::<Value>(txt)
                    && v["type"] == "response.done"
                {
                    done_count += 1;
                    if v["response"]["status"] == "completed"
                        || v["response"]["status"] == "incomplete"
                    {
                        break;
                    }
                }
            }
            assert!(done_count >= 1, "session {s_idx} never saw response.done");
            let _ = ws.close(None).await;
        }));
    }
    for h in handles {
        h.await.unwrap();
    }

    let mut settled = false;
    for _ in 0..40 {
        let (st, hbody) = http_req(addr, "GET", "/health", None).await;
        assert_eq!(st, 200);
        let hv: Value = serde_json::from_str(&hbody).unwrap();
        if hv["stack"]["available_request_slots"] == 8 && hv["metrics"]["requests_in_flight"] == 0 {
            settled = true;
            break;
        }
        tokio::time::sleep(Duration::from_millis(25)).await;
    }
    assert!(settled, "realtime permits leaked");
    srv.abort();
}

#[tokio::test]
async fn responses_validation_and_history_cap_stress() {
    let model = write_synthetic_qwen3_gguf("resp_val", 1, 64);
    let mut stack = StackConfig::default();
    stack.server.max_concurrent_requests = 4;
    let (state, addr, srv) = spawn_server_with_stack(
        vec![CatalogModel {
            id: "rv-model".into(),
            path: model.0.clone(),
            max_context_len: 128,
            kv_dtype: KvDType::F16,
            repack_soa: true,
            max_batch: Some(4),
            ssd_offload: SsdOffloadConfig::default(),
            role: ModelRole::default(),
            npu_offload: dubu_server::NpuOffloadConfig::default(),
        }],
        stack,
    )
    .await;
    state.load_model("rv-model").await.unwrap();

    let too_many_stops: Vec<String> = (0..17).map(|i| format!("S{i}")).collect();
    let long_stop = "z".repeat(300);
    for payload in [
        json!({"input": "hi", "temperature": -0.1}),
        json!({"input": "hi", "top_p": 1.2}),
        json!({"input": "hi", "stop": too_many_stops}),
        json!({"input": "hi", "stop": [long_stop]}),
    ] {
        let (st, resp) = http_req(addr, "POST", "/v1/responses", Some(&payload.to_string())).await;
        assert_eq!(st, 400, "expected 400 for {payload}, got {resp}");
    }

    // Overflow MAX_RESPONSE_HISTORY (256) and confirm oldest ID is evicted cleanly.
    let mut ids = Vec::with_capacity(260);
    for _ in 0..260 {
        let (st, resp) = http_req(
            addr,
            "POST",
            "/v1/responses",
            Some(r#"{"model":"rv-model","input":"t2","max_output_tokens":1}"#),
        )
        .await;
        assert_eq!(st, 200, "{resp}");
        let v: Value = serde_json::from_str(&resp).unwrap();
        ids.push(v["id"].as_str().unwrap().to_owned());
    }

    let (old_st, _) = http_req(
        addr,
        "POST",
        "/v1/responses",
        Some(&json!({"previous_response_id": ids[0], "input": "t3"}).to_string()),
    )
    .await;
    assert_eq!(old_st, 400, "oldest response_id should be evicted past 256");

    let (new_st, new_resp) = http_req(
        addr,
        "POST",
        "/v1/responses",
        Some(
            &json!({"previous_response_id": ids.last().unwrap(), "input": "t3", "max_output_tokens": 1})
                .to_string(),
        ),
    )
    .await;
    assert_eq!(
        new_st, 200,
        "newest response_id should be retained: {new_resp}"
    );
    srv.abort();
}

#[tokio::test]
async fn health_and_metrics_observability_under_load() {
    let model = write_synthetic_qwen3_gguf("metrics_obs", 1, 64);
    let mut stack = StackConfig::default();
    stack.server.max_concurrent_requests = 4;
    let (state, addr, srv) = spawn_server_with_stack(
        vec![CatalogModel {
            id: "obs-model".into(),
            path: model.0.clone(),
            max_context_len: 128,
            kv_dtype: KvDType::F16,
            repack_soa: true,
            max_batch: Some(4),
            ssd_offload: SsdOffloadConfig::default(),
            role: ModelRole::default(),
            npu_offload: dubu_server::NpuOffloadConfig::default(),
        }],
        stack,
    )
    .await;
    state.load_model("obs-model").await.unwrap();

    for _ in 0..4 {
        let (st, resp) = http_req(
            addr,
            "POST",
            "/v1/chat/completions",
            Some(r#"{"model":"obs-model","messages":[{"role":"user","content":"t2 t3"}],"max_tokens":4}"#),
        )
        .await;
        assert_eq!(st, 200, "{resp}");
    }

    let (mst, mbody) = http_req(addr, "GET", "/metrics", None).await;
    assert_eq!(mst, 200, "{mbody}");
    let mv: Value = serde_json::from_str(&mbody).unwrap();
    assert_eq!(mv["device_lost"], false);
    assert!(mv["metrics"]["requests_total"].as_u64().unwrap() >= 4);
    assert_eq!(mv["metrics"]["requests_in_flight"], 0);
    assert_eq!(mv["concurrency"]["available_request_slots"], 4);
    assert_eq!(mv["models"][0]["id"], "obs-model");
    assert_eq!(
        mv["models"][0]["kv_available_blocks"],
        mv["models"][0]["kv_max_blocks"]
    );
    assert!(
        mv["models"][0]["batcher"]["total_completed"]
            .as_u64()
            .unwrap()
            >= 4,
        "expected batcher stats in /metrics: {mv}"
    );
    srv.abort();
}
