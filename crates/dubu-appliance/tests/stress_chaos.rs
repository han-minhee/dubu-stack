use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};
use std::sync::{Arc, Mutex};
use std::time::Duration;

use axum::body::{Body, Bytes};
use axum::extract::State;
use axum::http::{Request, StatusCode};
use axum::response::{IntoResponse, Response};
use axum::{Json, Router};
use dubu_appliance::admission::{CoordinationState, MemorySnapshot, write_coordination_state};
use dubu_appliance::backend::Backend;
use dubu_appliance::catalog::{GIB, Kind};
use dubu_appliance::gateway::{GatewayOptions, router_with_options};
use reqwest::Client;
use serde_json::{Value, json};
use tempfile::TempDir;
use tokio::net::TcpListener;

const KEY: &str = "A0123456789_ABCDEF0123456789_bearer";
const M1: &str = "model-alpha";
const M2: &str = "model-beta";

#[test]
fn coordination_state_concurrent_storm_never_fails_or_leaves_tmp() {
    let dir = TempDir::new().unwrap();
    let path = Arc::new(dir.path().join("coord.json"));

    let mut handles = Vec::new();
    for worker in 0..32usize {
        let path = Arc::clone(&path);
        handles.push(std::thread::spawn(move || {
            for iter in 0..4usize {
                let state = CoordinationState {
                    schema: 1,
                    service: "inference".to_owned(),
                    active_generation_requests: worker + iter,
                    active_model: Some(format!("m-{worker}")),
                    updated_at_ms: (worker * 10 + iter) as u64,
                    mem_available_bytes: Some(32 * GIB),
                    gtt_used_bytes: Some(8 * GIB),
                    gtt_total_bytes: Some(64 * GIB),
                    junction_temp_c: Some(55.0),
                };
                write_coordination_state(&path, &state).unwrap();
            }
        }));
    }
    for h in handles {
        h.join().unwrap();
    }

    let raw = std::fs::read_to_string(&*path).unwrap();
    let parsed: CoordinationState = serde_json::from_str(&raw).unwrap();
    assert_eq!(parsed.schema, 1);

    let leftovers: Vec<_> = std::fs::read_dir(dir.path())
        .unwrap()
        .filter_map(|e| e.ok())
        .filter(|e| e.file_name().to_string_lossy().contains(".tmp"))
        .collect();
    assert!(leftovers.is_empty(), "leftover tmp files: {leftovers:?}");
}

struct MockUpstreamState {
    loaded: Mutex<Option<String>>,
    inventory_503_left: AtomicUsize,
    saw_async_load: AtomicBool,
    slow_stream: AtomicBool,
}

async fn mock_upstream(State(st): State<Arc<MockUpstreamState>>, req: Request<Body>) -> Response {
    let method = req.method().clone();
    let path = req.uri().path().to_owned();
    let body = axum::body::to_bytes(req.into_body(), 1024 * 1024)
        .await
        .unwrap_or_default();
    let json_body: Value = serde_json::from_slice(&body).unwrap_or_else(|_| json!({}));

    match (method.as_str(), path.as_str()) {
        ("GET", "/v1/models") => {
            let rem = st.inventory_503_left.load(Ordering::SeqCst);
            if rem > 0 {
                st.inventory_503_left.fetch_sub(1, Ordering::SeqCst);
                return (StatusCode::SERVICE_UNAVAILABLE, "transient 503").into_response();
            }
            let loaded = st.loaded.lock().unwrap().clone();
            let data: Vec<Value> = [M1, M2]
                .into_iter()
                .map(|id| {
                    json!({
                        "id": id,
                        "status": {
                            "value": if loaded.as_deref() == Some(id) { "loaded" } else { "unloaded" },
                            "failed": false
                        }
                    })
                })
                .collect();
            Json(json!({ "data": data })).into_response()
        }
        ("POST", "/v1/models/load") => {
            if json_body.get("async").and_then(Value::as_bool) == Some(true) {
                st.saw_async_load.store(true, Ordering::SeqCst);
            }
            if let Some(model) = json_body.get("model").and_then(Value::as_str) {
                *st.loaded.lock().unwrap() = Some(model.to_owned());
                return Json(json!({ "success": true, "status": "loading" })).into_response();
            }
            (StatusCode::BAD_REQUEST, "missing model").into_response()
        }
        ("POST", "/v1/models/unload") => {
            *st.loaded.lock().unwrap() = None;
            Json(json!({ "success": true })).into_response()
        }
        ("POST", "/v1/chat/completions") => {
            if json_body.get("stream").and_then(Value::as_bool) == Some(true)
                && st.slow_stream.load(Ordering::SeqCst)
            {
                let stream = futures_util::stream::unfold(0u8, |step| async move {
                    if step >= 2 {
                        return None;
                    }
                    tokio::time::sleep(Duration::from_millis(20)).await;
                    let chunk =
                        Bytes::from("data: {\"choices\":[{\"delta\":{\"content\":\"x\"}}]}\n\n");
                    Some((Ok::<_, std::convert::Infallible>(chunk), step + 1))
                });
                return (
                    [(axum::http::header::CONTENT_TYPE, "text/event-stream")],
                    Body::from_stream(stream),
                )
                    .into_response();
            }
            Json(json!({
                "id": "chatcmpl-test",
                "model": st.loaded.lock().unwrap().clone().unwrap_or_default(),
                "choices": [{"index": 0, "message": {"role": "assistant", "content": "ok"}}]
            }))
            .into_response()
        }
        _ => (StatusCode::NOT_FOUND, "not found").into_response(),
    }
}

#[tokio::test]
async fn backend_load_tolerates_transient_503_and_sends_async_true() {
    let st = Arc::new(MockUpstreamState {
        loaded: Mutex::new(None),
        inventory_503_left: AtomicUsize::new(3),
        saw_async_load: AtomicBool::new(false),
        slow_stream: AtomicBool::new(false),
    });
    let app = Router::new()
        .fallback(mock_upstream)
        .with_state(Arc::clone(&st));
    let listener = TcpListener::bind("127.0.0.1:0").await.unwrap();
    let addr = listener.local_addr().unwrap();
    let task = tokio::spawn(async move {
        axum::serve(listener, app).await.unwrap();
    });

    let backend = Backend::new(format!("http://{addr}")).unwrap();
    let models = [
        (M1.to_owned(), Kind::Generation),
        (M2.to_owned(), Kind::Generation),
    ]
    .into_iter()
    .collect();
    backend.load(&models, M1).await.unwrap();
    assert!(st.saw_async_load.load(Ordering::SeqCst));
    assert_eq!(st.loaded.lock().unwrap().as_deref(), Some(M1));

    task.abort();
}

#[tokio::test]
async fn panicking_telemetry_hook_and_aborted_streams_do_not_wedge_gateway() {
    let st = Arc::new(MockUpstreamState {
        loaded: Mutex::new(Some(M1.to_owned())),
        inventory_503_left: AtomicUsize::new(0),
        saw_async_load: AtomicBool::new(false),
        slow_stream: AtomicBool::new(true),
    });
    let app = Router::new()
        .fallback(mock_upstream)
        .with_state(Arc::clone(&st));
    let up_listener = TcpListener::bind("127.0.0.1:0").await.unwrap();
    let up_addr = up_listener.local_addr().unwrap();
    let up_task = tokio::spawn(async move {
        axum::serve(up_listener, app).await.unwrap();
    });

    let dir = TempDir::new().unwrap();
    let panic_next = Arc::new(AtomicBool::new(true));
    let panic_flag = Arc::clone(&panic_next);
    let models = [
        (M1.to_owned(), Kind::Generation),
        (M2.to_owned(), Kind::Generation),
    ]
    .into_iter()
    .collect();
    let backend = Backend::new(format!("http://{up_addr}")).unwrap();
    let options = GatewayOptions {
        coordination_file: Some(dir.path().join("gw_coord.json")),
        telemetry: Some(Arc::new(move || {
            if panic_flag.swap(false, Ordering::SeqCst) {
                panic!("simulated telemetry sensor failure");
            }
            Some(MemorySnapshot {
                total_bytes: 128 * GIB,
                available_bytes: 64 * GIB,
                gtt_total_bytes: 64 * GIB,
                gtt_used_bytes: 8 * GIB,
                junction_temp_c: Some(50.0),
            })
        })),
        ..GatewayOptions::default()
    };
    let gw_router = router_with_options(models, M1.to_owned(), KEY, backend, options).unwrap();
    let gw_listener = TcpListener::bind("127.0.0.1:0").await.unwrap();
    let gw_addr = gw_listener.local_addr().unwrap();
    let gw_task = tokio::spawn(async move {
        axum::serve(gw_listener, gw_router).await.unwrap();
    });

    let client = Client::new();
    let auth = format!("Bearer {KEY}");

    // First request initiates asynchronous model switch (starting with active = None),
    // returning 503 Retry-After while telemetry panics on its first invocation.
    let resp1 = client
        .post(format!("http://{gw_addr}/v1/chat/completions"))
        .header("authorization", &auth)
        .json(&json!({"model": M2, "messages": [{"role": "user", "content": "hi"}]}))
        .send()
        .await
        .unwrap();
    assert_eq!(resp1.status(), StatusCode::SERVICE_UNAVAILABLE);

    // Next attempts must complete the switch and succeed (never wedged by panic).
    let mut switched = false;
    for _ in 0..40 {
        let resp2 = client
            .post(format!("http://{gw_addr}/v1/chat/completions"))
            .header("authorization", &auth)
            .json(&json!({"model": M2, "messages": [{"role": "user", "content": "hi"}]}))
            .send()
            .await
            .unwrap();
        if resp2.status() == StatusCode::OK {
            switched = true;
            break;
        }
        assert_eq!(resp2.status(), StatusCode::SERVICE_UNAVAILABLE);
        tokio::time::sleep(Duration::from_millis(25)).await;
    }
    assert!(switched, "gateway wedged after telemetry panic");

    // Concurrent streaming storm with early client aborts should release permits cleanly.
    let mut storm = Vec::new();
    for i in 0..24 {
        let client = client.clone();
        let auth = auth.clone();
        storm.push(tokio::spawn(async move {
            let req = client
                .post(format!("http://{gw_addr}/v1/chat/completions"))
                .header("authorization", auth)
                .json(&json!({
                    "model": M2,
                    "stream": i % 2 == 0,
                    "messages": [{"role": "user", "content": "hi"}]
                }));
            if i % 3 == 0 {
                let _ = tokio::time::timeout(Duration::from_millis(5), req.send()).await;
                true
            } else {
                let r = req.send().await.unwrap();
                let st = r.status();
                let _ = r.bytes().await;
                st == StatusCode::OK
            }
        }));
    }
    for h in storm {
        assert!(h.await.unwrap());
    }

    let final_resp = client
        .post(format!("http://{gw_addr}/v1/chat/completions"))
        .header("authorization", &auth)
        .json(&json!({"model": M2, "messages": [{"role": "user", "content": "final"}]}))
        .send()
        .await
        .unwrap();
    assert_eq!(final_resp.status(), StatusCode::OK);

    gw_task.abort();
    up_task.abort();
}
