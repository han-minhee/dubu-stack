use std::sync::{Arc, Mutex};
use std::time::Duration;

use anyhow::{Context, Result, ensure};
use axum::body::{Body, Bytes};
use axum::extract::State;
use axum::http::{Request, StatusCode};
use axum::response::{IntoResponse, Response};
use axum::{Json, Router};
use dubu_appliance::admission::{
    AdmissionLimits, CoordinationState, MemorySnapshot, evaluate_admission,
};
use dubu_appliance::backend::Backend;
use dubu_appliance::catalog::{GIB, Kind};
use dubu_appliance::gateway::{
    GatewayOptions, MediaUpstream, pingap_config_with_timeout, router_with_options,
};
use reqwest::Client;
use serde_json::{Value, json};
use tokio::net::TcpListener;
use tokio::sync::Semaphore;

const KEY: &str = "A0123456789_ABCDEF0123456789_bearer";
const NATIVE: &str = "gemma-4-31b";
const ALTERNATE: &str = "alternate";
const BROKEN: &str = "broken";
const EMBEDDING: &str = "qwen3-embedding-0.6b";
const ROUTES: [&str; 4] = [
    "/v1/chat/completions",
    "/v1/responses",
    "/v1/completions",
    "/v1/messages",
];

struct FakeBackend {
    loaded: Mutex<Option<String>>,
    embeddings: bool,
    release: Arc<Semaphore>,
}

struct Servers {
    router: std::net::SocketAddr,
    upstream: Arc<FakeBackend>,
    tasks: Vec<tokio::task::JoinHandle<()>>,
}

impl Drop for Servers {
    fn drop(&mut self) {
        for task in &self.tasks {
            task.abort();
        }
    }
}

async fn upstream(State(state): State<Arc<FakeBackend>>, request: Request<Body>) -> Response {
    assert!(
        !request.headers().contains_key("authorization")
            && !request.headers().contains_key("x-api-key")
    );
    let (parts, body) = request.into_parts();
    match parts.uri.path() {
        "/v1/models" => {
            let loaded = state.loaded.lock().expect("fixture lock");
            let inventory = [NATIVE, ALTERNATE, BROKEN]
                .into_iter()
                .chain(state.embeddings.then_some(EMBEDDING))
                .map(|name| {
                    let value = if loaded.as_deref() == Some(name) || name == EMBEDDING {
                        "loaded"
                    } else {
                        "unloaded"
                    };
                    json!({"id":name, "status":{"value":value}})
                })
                .collect::<Vec<_>>();
            return Json(json!({"data":inventory})).into_response();
        }
        "/v1/embeddings" => return Json(json!({"data":[{"embedding":[0.6,0.8]}]})).into_response(),
        _ => {}
    }
    let body = axum::body::to_bytes(body, 4096)
        .await
        .expect("fixture body");
    let body = serde_json::from_slice::<Value>(&body).expect("fixture JSON");
    let name = body["model"].as_str().unwrap_or_default();
    match parts.uri.path() {
        "/v1/models/load" if name == BROKEN => {
            return (StatusCode::BAD_GATEWAY, Json(json!({}))).into_response();
        }
        "/v1/models/load" => *state.loaded.lock().expect("fixture lock") = Some(name.to_owned()),
        "/v1/models/unload" => *state.loaded.lock().expect("fixture lock") = None,
        _ => {
            let model = body["model"].as_str().expect("forwarded model");
            assert_eq!(
                state.loaded.lock().expect("fixture lock").as_deref(),
                Some(model)
            );
            let release = state.release.clone();
            let first = futures_util::stream::iter([Ok::<_, std::io::Error>(Bytes::from(
                format!("data: {model}\n\n"),
            ))]);
            let second = futures_util::stream::once(async move {
                if body["break_stream"] == true {
                    // Yield once so the first frame is sent before the deliberate failure.
                    tokio::time::sleep(Duration::from_millis(50)).await;
                    return Err(std::io::Error::other("fixture interrupted"));
                }
                release
                    .acquire()
                    .await
                    .expect("open fixture semaphore")
                    .forget();
                Ok(Bytes::from_static(b"data: done\n\n"))
            });
            use futures_util::StreamExt;
            return (
                [
                    ("content-type", "text/event-stream"),
                    ("server", "private-upstream"),
                ],
                Body::from_stream(first.chain(second)),
            )
                .into_response();
        }
    }
    Json(json!({"success":true})).into_response()
}

async fn start(embeddings: bool) -> Result<Servers> {
    start_with_profile_timeout(embeddings, None).await
}

async fn start_with_profile_timeout(
    embeddings: bool,
    timeout: Option<Duration>,
) -> Result<Servers> {
    let fake = Arc::new(FakeBackend {
        loaded: Mutex::new(Some(NATIVE.to_owned())),
        embeddings,
        release: Arc::new(Semaphore::new(0)),
    });
    let upstream_listener = TcpListener::bind("127.0.0.1:0").await?;
    let backend = Backend::new(format!("http://{}", upstream_listener.local_addr()?))?;
    let mut models = [NATIVE, ALTERNATE, BROKEN]
        .into_iter()
        .map(|id| (id.to_owned(), Kind::Generation))
        .collect::<std::collections::BTreeMap<_, _>>();
    if embeddings {
        models.insert(EMBEDDING.to_owned(), Kind::Embedding);
    }
    let timeouts = timeout
        .into_iter()
        .map(|timeout| (NATIVE.to_owned(), timeout))
        .collect();
    let app = router_with_options(
        models,
        NATIVE.to_owned(),
        KEY,
        backend,
        GatewayOptions {
            generation_timeouts: timeouts,
            ..GatewayOptions::default()
        },
    )?;
    let listener = TcpListener::bind("127.0.0.1:0").await?;
    let router = listener.local_addr()?;
    let upstream = Router::new().fallback(upstream).with_state(fake.clone());
    Ok(Servers {
        router,
        upstream: fake,
        tasks: vec![
            tokio::spawn(async move {
                axum::serve(upstream_listener, upstream)
                    .await
                    .expect("serve mock");
            }),
            tokio::spawn(async move {
                axum::serve(listener, app).await.expect("serve router");
            }),
        ],
    })
}

#[tokio::test]
async fn profile_timeout_bounds_a_stalled_stream() -> Result<()> {
    let configured = pingap_config_with_timeout(
        "127.0.0.1:8000",
        "127.0.0.1:8001",
        None,
        Duration::from_secs(300),
    )?;
    assert!(configured.contains("\nread_timeout = \"305s\""));
    assert!(configured.contains("\ndownstream_read_timeout = \"15s\""));

    let servers = start_with_profile_timeout(false, Some(Duration::from_millis(100))).await?;
    let origin = format!("http://{}", servers.router);
    let mut response = post(
        &client().build()?,
        &origin,
        ROUTES[0],
        json!({"model": NATIVE}),
    )
    .await?;
    first_frame(&mut response, NATIVE).await?;
    let result = tokio::time::timeout(Duration::from_secs(2), response.chunk()).await?;
    assert!(result.is_err());
    Ok(())
}

fn client() -> reqwest::ClientBuilder {
    Client::builder()
        .no_proxy()
        .http1_only()
        .timeout(Duration::from_secs(4))
        .pool_max_idle_per_host(0)
}

async fn post(
    client: &Client,
    origin: &str,
    route: &str,
    data: Value,
) -> Result<reqwest::Response> {
    Ok(client
        .post(format!("{origin}{route}"))
        .bearer_auth(KEY)
        .header("x-api-key", "must-not-forward")
        .json(&data)
        .send()
        .await?)
}

async fn retry(client: &Client, origin: &str, request: Value) -> Result<reqwest::Response> {
    for _ in 0..100 {
        let response = post(client, origin, ROUTES[0], request.clone()).await?;
        if response.status() != StatusCode::SERVICE_UNAVAILABLE {
            return Ok(response);
        }
        tokio::time::sleep(Duration::from_millis(10)).await;
    }
    anyhow::bail!("model did not activate")
}

async fn first_frame(response: &mut reqwest::Response, expected: &str) -> Result<()> {
    ensure!(
        response.status() == StatusCode::OK,
        "expected SSE, got {}",
        response.status()
    );
    let expected = format!("data: {expected}\n\n");
    let mut body = Vec::new();
    while body.len() < expected.len() {
        let chunk = response.chunk().await?.context("missing first SSE event")?;
        body.extend_from_slice(&chunk);
    }
    assert_eq!(body, expected.as_bytes());
    Ok(())
}

async fn exercise(
    client: &Client,
    origin: &str,
    servers: &Servers,
    embeddings: bool,
) -> Result<()> {
    for path in [
        "/v1/pull",
        "/v1/models/extra",
        "/v1/%6dodels",
        "/v1/health",
        "/metrics",
    ] {
        assert_eq!(
            client
                .get(format!("{origin}{path}"))
                .bearer_auth(KEY)
                .send()
                .await?
                .status(),
            404
        );
    }
    let list = format!("{origin}/v1/models");
    assert_eq!(
        client
            .get(&list)
            .bearer_auth(KEY.to_lowercase())
            .send()
            .await?
            .status(),
        401
    );
    let models = client
        .get(&list)
        .bearer_auth(KEY)
        .send()
        .await?
        .json::<Value>()
        .await?;
    assert_eq!(
        models["data"].as_array().context("model list")?.len(),
        if embeddings { 4 } else { 3 }
    );
    let messages = client
        .post(format!("{origin}/v1/messages"))
        .json(&json!({}))
        .send()
        .await?;
    assert_eq!(messages.status(), 401);
    assert_eq!(
        messages.json::<Value>().await?["error"]["type"],
        "authentication_error"
    );
    assert_eq!(
        post(
            client,
            origin,
            "/v1/embeddings?hint=1",
            json!({"model":EMBEDDING})
        )
        .await?
        .status(),
        if embeddings {
            StatusCode::OK
        } else {
            StatusCode::NOT_FOUND
        }
    );
    let duplicate = client
        .post(format!("{origin}{}", ROUTES[0]))
        .bearer_auth(KEY)
        .body(r#"{"options":[{"same":1,"same":2}]}"#)
        .send()
        .await?;
    assert_eq!(duplicate.status(), 400);
    let large = client
        .post(format!("{origin}{}", ROUTES[0]))
        .bearer_auth(KEY)
        .header("content-length", 8 * 1024 * 1024 + 1)
        .body(reqwest::Body::wrap_stream(futures_util::stream::pending::<
            std::io::Result<Bytes>,
        >()))
        .send()
        .await?;
    assert_eq!(
        large.status(),
        413,
        "large body should be rejected from its headers"
    );

    for path in ROUTES {
        let mut response = post(client, origin, path, json!({"stream":true})).await?;
        assert!(!response.headers().contains_key("server"));
        first_frame(&mut response, NATIVE).await?;
        servers.upstream.release.add_permits(1);
        assert_eq!(response.bytes().await?, "data: done\n\n");
    }

    let mut interruption = post(client, origin, ROUTES[0], json!({"break_stream":true})).await?;
    first_frame(&mut interruption, NATIVE).await?;
    assert!(interruption.chunk().await.is_err());
    let mut active = post(client, origin, ROUTES[0], json!({})).await?;
    first_frame(&mut active, NATIVE).await?;
    let switch = post(client, origin, ROUTES[1], json!({"model":ALTERNATE})).await?;
    assert_eq!(switch.status(), 503);
    assert!(switch.headers().contains_key("retry-after"));
    assert_eq!(
        servers
            .upstream
            .loaded
            .lock()
            .expect("fixture lock")
            .as_deref(),
        Some(NATIVE)
    );
    drop(active);

    let mut response = retry(client, origin, json!({"model":ALTERNATE})).await?;
    first_frame(&mut response, ALTERNATE).await?;
    servers.upstream.release.add_permits(1);
    assert_eq!(response.bytes().await?, "data: done\n\n");
    assert_eq!(
        post(client, origin, ROUTES[0], json!({"model":BROKEN}))
            .await?
            .status(),
        503
    );
    let mut restored = retry(client, origin, json!({"model":ALTERNATE})).await?;
    first_frame(&mut restored, ALTERNATE).await?;
    servers.upstream.release.add_permits(1);
    assert_eq!(restored.bytes().await?, "data: done\n\n");

    Ok(())
}

async fn start_with_options(embeddings: bool, options: GatewayOptions) -> Result<Servers> {
    let fake = Arc::new(FakeBackend {
        loaded: Mutex::new(Some(NATIVE.to_owned())),
        embeddings,
        release: Arc::new(Semaphore::new(0)),
    });
    let upstream_listener = TcpListener::bind("127.0.0.1:0").await?;
    let backend = Backend::new(format!("http://{}", upstream_listener.local_addr()?))?;
    let mut models = [NATIVE, ALTERNATE, BROKEN]
        .into_iter()
        .map(|id| (id.to_owned(), Kind::Generation))
        .collect::<std::collections::BTreeMap<_, _>>();
    if embeddings {
        models.insert(EMBEDDING.to_owned(), Kind::Embedding);
    }
    let app = router_with_options(models, NATIVE.to_owned(), KEY, backend, options)?;
    let listener = TcpListener::bind("127.0.0.1:0").await?;
    let router = listener.local_addr()?;
    let upstream = Router::new().fallback(upstream).with_state(fake.clone());
    Ok(Servers {
        router,
        upstream: fake,
        tasks: vec![
            tokio::spawn(async move {
                axum::serve(upstream_listener, upstream)
                    .await
                    .expect("serve mock");
            }),
            tokio::spawn(async move {
                axum::serve(listener, app).await.expect("serve router");
            }),
        ],
    })
}

#[tokio::test]
async fn admission_denial_returns_503_with_retry_after() -> Result<()> {
    let temp = Arc::new(Mutex::new(72.0_f32));
    let avail_gib = Arc::new(Mutex::new(60_u64));
    let temp_probe = temp.clone();
    let avail_probe = avail_gib.clone();
    let options = GatewayOptions {
        admission: Some(Arc::new(move || {
            let snapshot = MemorySnapshot {
                total_bytes: 128 * GIB,
                available_bytes: *avail_probe.lock().expect("avail lock") * GIB,
                gtt_total_bytes: 112 * GIB,
                gtt_used_bytes: 40 * GIB,
                junction_temp_c: Some(*temp_probe.lock().expect("temp lock")),
            };
            evaluate_admission(&snapshot, &AdmissionLimits::default(), 0)
        })),
        ..GatewayOptions::default()
    };
    let servers = start_with_options(false, options).await?;
    let origin = format!("http://{}", servers.router);
    let http = client().build()?;

    *avail_gib.lock().expect("avail lock") = 12;
    let denied_mem = post(&http, &origin, ROUTES[0], json!({"model": NATIVE})).await?;
    assert_eq!(denied_mem.status(), StatusCode::SERVICE_UNAVAILABLE);
    assert!(denied_mem.headers().contains_key("retry-after"));
    assert_eq!(
        denied_mem.json::<Value>().await?["error"]["code"],
        "insufficient_headroom"
    );

    *avail_gib.lock().expect("avail lock") = 60;
    *temp.lock().expect("temp lock") = 96.0;
    let denied_temp = post(&http, &origin, ROUTES[0], json!({"model": NATIVE})).await?;
    assert_eq!(denied_temp.status(), StatusCode::SERVICE_UNAVAILABLE);
    assert!(denied_temp.headers().contains_key("retry-after"));
    assert_eq!(
        denied_temp.json::<Value>().await?["error"]["code"],
        "thermal_throttled"
    );
    Ok(())
}

#[tokio::test]
async fn coordination_file_tracks_active_generation_requests() -> Result<()> {
    let scratch = tempfile::tempdir()?;
    let coord_path = scratch.path().join("llm-coord.json");
    let options = GatewayOptions {
        coordination_file: Some(coord_path.clone()),
        ..GatewayOptions::default()
    };
    let servers = start_with_options(false, options).await?;
    let origin = format!("http://{}", servers.router);
    let http = client().build()?;

    let initial: CoordinationState = serde_json::from_slice(&std::fs::read(&coord_path)?)?;
    assert_eq!(initial.active_generation_requests, 0);
    assert_eq!(initial.active_model.as_deref(), Some(NATIVE));

    let mut active = post(&http, &origin, ROUTES[0], json!({"stream": true})).await?;
    first_frame(&mut active, NATIVE).await?;
    let during: CoordinationState = serde_json::from_slice(&std::fs::read(&coord_path)?)?;
    assert_eq!(during.active_generation_requests, 1);

    servers.upstream.release.add_permits(1);
    assert_eq!(active.bytes().await?, "data: done\n\n");
    tokio::time::sleep(Duration::from_millis(25)).await;
    let after: CoordinationState = serde_json::from_slice(&std::fs::read(&coord_path)?)?;
    assert_eq!(after.active_generation_requests, 0);
    Ok(())
}

#[tokio::test]
async fn media_proxy_disabled_by_default_and_forwards_when_enabled() -> Result<()> {
    let disabled_servers = start(false).await?;
    let http = client().build()?;
    let disabled_origin = format!("http://{}", disabled_servers.router);
    for (method, path) in [
        (reqwest::Method::GET, "/v1/loras"),
        (reqwest::Method::GET, "/v1/media/jobs"),
        (reqwest::Method::GET, "/v1/audio/voices"),
        (reqwest::Method::POST, "/v1/images/generations"),
        (reqwest::Method::POST, "/v1/images/edits"),
        (reqwest::Method::POST, "/v1/videos/generations"),
        (reqwest::Method::POST, "/v1/audio/speech"),
        (reqwest::Method::POST, "/v1/audio/transcriptions"),
        (reqwest::Method::POST, "/v1/media/jobs"),
    ] {
        let mut req = http
            .request(method.clone(), format!("{disabled_origin}{path}"))
            .bearer_auth(KEY);
        if method == reqwest::Method::POST {
            req = req.json(&json!({"prompt": "test"}));
        }
        assert_eq!(req.send().await?.status(), 404);
    }

    async fn mock_media(request: Request<Body>) -> Response {
        assert_eq!(
            request
                .headers()
                .get("authorization")
                .and_then(|v| v.to_str().ok()),
            Some("Bearer media-secret")
        );
        let path = request.uri().path().to_owned();
        match (request.method().clone(), path.as_str()) {
            (axum::http::Method::GET, "/v1/loras") => {
                Json(json!({"retro-anime": {"status": "verified"}})).into_response()
            }
            (axum::http::Method::POST, "/v1/media/jobs") => (
                StatusCode::ACCEPTED,
                Json(json!({"job_id": "mj_1", "status": "QUEUED"})),
            )
                .into_response(),
            (axum::http::Method::GET, "/v1/media/jobs/mj_1/artifact") => (
                [("content-type", "video/mp4"), ("etag", "\"abc123\"")],
                Bytes::from_static(b"mp4bytes"),
            )
                .into_response(),
            (axum::http::Method::DELETE, "/v1/media/jobs/mj_1") => {
                Json(json!({"job_id": "mj_1", "status": "CANCELLED"})).into_response()
            }
            (axum::http::Method::GET, "/v1/audio/voices") => {
                Json(json!({"voices": [{"id": "alloy"}]})).into_response()
            }
            (axum::http::Method::POST, "/v1/audio/speech") => {
                (StatusCode::OK, Bytes::from_static(b"RIFFWAVE")).into_response()
            }
            (axum::http::Method::POST, "/v1/videos/generations") => (
                StatusCode::ACCEPTED,
                Json(json!({"job_id": "mv_1", "status": "QUEUED"})),
            )
                .into_response(),
            _ => StatusCode::NOT_FOUND.into_response(),
        }
    }

    let media_listener = TcpListener::bind("127.0.0.1:0").await?;
    let media_addr = media_listener.local_addr()?;
    let media_task = tokio::spawn(async move {
        let app = Router::new().fallback(mock_media);
        axum::serve(media_listener, app)
            .await
            .expect("serve mock media");
    });

    let servers = start_with_options(
        false,
        GatewayOptions {
            media_upstream: Some(MediaUpstream {
                origin: format!("http://{media_addr}"),
                bearer: Some("media-secret".to_owned()),
            }),
            ..GatewayOptions::default()
        },
    )
    .await?;
    let origin = format!("http://{}", servers.router);

    assert_eq!(
        http.get(format!("{origin}/v1/loras"))
            .send()
            .await?
            .status(),
        401
    );
    let loras = http
        .get(format!("{origin}/v1/loras"))
        .bearer_auth(KEY)
        .send()
        .await?;
    assert_eq!(loras.status(), 200);
    assert_eq!(
        loras.json::<Value>().await?["retro-anime"]["status"],
        "verified"
    );

    let created = http
        .post(format!("{origin}/v1/media/jobs"))
        .bearer_auth(KEY)
        .json(&json!({"model": "wan2.2-ti2v-5b", "prompt": "waves"}))
        .send()
        .await?;
    assert_eq!(created.status(), 202);
    assert_eq!(created.json::<Value>().await?["job_id"], "mj_1");

    let artifact = http
        .get(format!("{origin}/v1/media/jobs/mj_1/artifact"))
        .bearer_auth(KEY)
        .send()
        .await?;
    assert_eq!(artifact.status(), 200);
    assert_eq!(
        artifact
            .headers()
            .get("content-type")
            .and_then(|v| v.to_str().ok()),
        Some("video/mp4")
    );
    assert_eq!(
        artifact.headers().get("etag").and_then(|v| v.to_str().ok()),
        Some("\"abc123\"")
    );
    assert_eq!(artifact.bytes().await?, "mp4bytes");

    let cancelled = http
        .delete(format!("{origin}/v1/media/jobs/mj_1"))
        .bearer_auth(KEY)
        .send()
        .await?;
    assert_eq!(cancelled.status(), 200);
    assert_eq!(cancelled.json::<Value>().await?["status"], "CANCELLED");

    let voices = http
        .get(format!("{origin}/v1/audio/voices"))
        .bearer_auth(KEY)
        .send()
        .await?;
    assert_eq!(voices.status(), 200);
    assert_eq!(voices.json::<Value>().await?["voices"][0]["id"], "alloy");

    let speech = http
        .post(format!("{origin}/v1/audio/speech"))
        .bearer_auth(KEY)
        .json(&json!({"model": "zonos3-mini", "input": "hello"}))
        .send()
        .await?;
    assert_eq!(speech.status(), 200);
    assert_eq!(speech.bytes().await?, "RIFFWAVE");

    let vid = http
        .post(format!("{origin}/v1/videos/generations"))
        .bearer_auth(KEY)
        .json(&json!({"model": "ltx-2.5-distilled", "prompt": "waves"}))
        .send()
        .await?;
    assert_eq!(vid.status(), 202);
    assert_eq!(vid.json::<Value>().await?["job_id"], "mv_1");

    media_task.abort();
    Ok(())
}

#[tokio::test]
async fn gateway_proxies_realtime_websocket_with_auth_and_subprotocol() -> Result<()> {
    use axum::extract::ws::{Message, WebSocketUpgrade};
    use axum::routing::get;
    use futures_util::{SinkExt, StreamExt};
    use tokio_tungstenite::connect_async;
    use tokio_tungstenite::tungstenite::Message as WsMsg;
    use tokio_tungstenite::tungstenite::client::IntoClientRequest;

    // Upstream fake native WS server on /v1/realtime
    let ws_backend_state = Arc::new(FakeBackend {
        loaded: Mutex::new(Some(NATIVE.to_owned())),
        embeddings: false,
        release: Arc::new(Semaphore::new(0)),
    });
    let ws_backend = Router::new()
        .fallback(upstream)
        .route(
            "/v1/realtime",
            get(|ws: WebSocketUpgrade| async move {
                ws.protocols(["realtime"])
                    .on_upgrade(|mut sock| async move {
                        let _ = sock
                            .send(Message::Text(
                                json!({"type": "session.created"}).to_string().into(),
                            ))
                            .await;
                        while let Some(Ok(Message::Text(txt))) = sock.next().await {
                            let _ = sock.send(Message::Text(format!("echo:{txt}").into())).await;
                        }
                    })
            }),
        )
        .with_state(ws_backend_state);

    let ws_listener = TcpListener::bind("127.0.0.1:0").await?;
    let ws_addr = ws_listener.local_addr()?;
    let ws_task = tokio::spawn(async move {
        axum::serve(ws_listener, ws_backend)
            .await
            .expect("serve ws backend");
    });

    let mut models = dubu_appliance::gateway::Models::new();
    models.insert(NATIVE.to_owned(), Kind::Generation);
    let app = router_with_options(
        models,
        NATIVE.to_owned(),
        KEY,
        Backend::new(format!("http://{ws_addr}"))?,
        GatewayOptions {
            live_model: Some(NATIVE.to_owned()),
            ..GatewayOptions::default()
        },
    )?;
    let gw_listener = TcpListener::bind("127.0.0.1:0").await?;
    let gw_addr = gw_listener.local_addr()?;
    let gw_task = tokio::spawn(async move {
        axum::serve(gw_listener, app).await.expect("serve gw");
    });

    // Unauthenticated WS upgrade rejected with 401
    let err = connect_async(format!("ws://{gw_addr}/v1/realtime"))
        .await
        .expect_err("unauth ws must fail");
    assert!(err.to_string().contains("401"), "err={err}");

    // Authenticated via OpenAI WebSocket subprotocol (`openai-insecure-api-key.<KEY>`)
    let mut req = format!("ws://{gw_addr}/v1/realtime").into_client_request()?;
    req.headers_mut().insert(
        "sec-websocket-protocol",
        format!("realtime, openai-insecure-api-key.{KEY}").parse()?,
    );
    let (mut client_ws, _) = connect_async(req).await?;
    let first = client_ws.next().await.expect("first msg")?;
    assert!(first.to_text()?.contains("session.created"));

    client_ws.send(WsMsg::Text("ping-rt".into())).await?;
    let echoed = client_ws.next().await.expect("echo msg")?;
    assert_eq!(echoed.to_text()?, "echo:ping-rt");
    let _ = client_ws.close(None).await;

    gw_task.abort();
    ws_task.abort();
    Ok(())
}

#[tokio::test]
async fn router_http_contract() -> Result<()> {
    let servers = start(true).await?;
    exercise(
        &client().build()?,
        &format!("http://{}", servers.router),
        &servers,
        true,
    )
    .await
}

#[cfg(target_os = "linux")]
#[tokio::test]
#[ignore = "run with the packaged Pingap binary and TLS fixture"]
async fn packaged_pingap_contract() -> Result<()> {
    use std::path::Path;

    use dubu_appliance::gateway::pingap_config;

    let bin = std::env::var("DUBU_SMOKE_PINGAP").context("set DUBU_SMOKE_PINGAP")?;
    let cert = Path::new("/fixture/tls/tls.crt");
    let key = Path::new("/fixture/tls/tls.key");
    for tls in [false, true] {
        for embeddings in [false, true] {
            let servers = start(embeddings).await?;
            let allocation = std::net::TcpListener::bind("127.0.0.1:0")?;
            let public = allocation.local_addr()?;
            drop(allocation);
            let scratch = tempfile::tempdir_in("/run/dubu")?;
            let config = scratch.path().join("pingap.toml");
            std::fs::write(
                &config,
                pingap_config_with_timeout(
                    &public.to_string(),
                    &servers.router.to_string(),
                    tls.then_some((cert, key)),
                    Duration::from_secs(115),
                )?,
            )?;
            let mut process = tokio::process::Command::new(&bin)
                .env("PINGAP_DISABLE_ACME", "1")
                .arg("-c")
                .arg(config)
                .kill_on_drop(true)
                .spawn()?;
            let client = if tls {
                client()
                    .add_root_certificate(reqwest::Certificate::from_pem(&std::fs::read(cert)?)?)
                    .build()?
            } else {
                client().build()?
            };
            let origin = format!("{}://{public}", if tls { "https" } else { "http" });
            let mut ready = false;
            for _ in 0..75 {
                if client
                    .get(format!("{origin}/v1/models"))
                    .send()
                    .await
                    .is_ok_and(|response| response.status() == 401)
                {
                    ready = true;
                    break;
                }
                ensure!(process.try_wait()?.is_none(), "packaged Pingap stopped");
                tokio::time::sleep(Duration::from_millis(40)).await;
            }
            ensure!(ready, "packaged Pingap never listened");
            exercise(&client, &origin, &servers, embeddings).await?;
            process.kill().await?;
        }
    }
    Ok(())
}
