use std::net::SocketAddr;
use std::path::PathBuf;
use std::sync::Arc;

use dubu_kernels::{BackendPreference, UmaDevice};
use dubu_kv::KvDType;
use dubu_server::{CatalogModel, ModelRole, ServerState, SsdOffloadConfig, build_router};
use serde_json::{Value, json};
use tokio::io::{AsyncReadExt, AsyncWriteExt};
use tokio::net::{TcpListener, TcpStream};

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
        tokio::time::sleep(std::time::Duration::from_millis(25)).await;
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

    tokio::time::sleep(std::time::Duration::from_millis(150)).await;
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
