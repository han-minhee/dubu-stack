use std::net::SocketAddr;
use std::path::PathBuf;
use std::sync::{Arc, Mutex};

use anyhow::Result;
use axum::Json;
use axum::Router;
use axum::body::Bytes;
use axum::extract::ConnectInfo;
use axum::http::{Request, StatusCode};
use axum::response::{IntoResponse, Response};
use dubu_core::core::{AdmissionDecision, DubuConfig};
use dubu_core::gguf::test_support::write_synthetic_qwen3_gguf;
use dubu_kernels::kernels::{BackendPreference, Device};
use dubu_kv::kv::KvDType;
use dubu_server::{
    CatalogModel, MediaUpstream, ModelRole, ServerState, SsdOffloadConfig, build_router,
};
use futures_util::StreamExt;
use serde_json::{Value, json};
use tokio::net::TcpListener;
use tokio_tungstenite::connect_async;
use tokio_tungstenite::tungstenite::client::IntoClientRequest;

const API_KEY: &str = "A0123456789_api_secret_key";
const ADMIN_KEY: &str = "B0123456789_admin_secret_key";

#[tokio::test]
async fn auth_and_admin_loopback_enforced() -> Result<()> {
    let dev = Device::init(BackendPreference::Auto)?;
    let mut cfg = DubuConfig::default();
    cfg.server.api_key_file = Some(PathBuf::from("/run/secrets/api_key"));
    cfg.server.admin_key_file = Some(PathBuf::from("/run/secrets/admin_key"));
    cfg.server.tls_key = Some(PathBuf::from("/run/secrets/tls.key"));
    cfg.server.tls_cert = Some(PathBuf::from("/run/secrets/tls.crt"));
    cfg.media.upstream_key_file = Some(PathBuf::from("/run/secrets/media_key"));
    let state = Arc::new(
        ServerState::with_config(dev, Vec::new(), cfg)
            .with_auth_keys(Some(API_KEY.to_owned()), Some(ADMIN_KEY.to_owned())),
    );
    let listener = TcpListener::bind("127.0.0.1:0").await?;
    let addr = listener.local_addr()?;
    let srv = tokio::spawn(async move {
        axum::serve(
            listener,
            build_router(state).into_make_service_with_connect_info::<SocketAddr>(),
        )
        .await
        .unwrap();
    });

    let client = reqwest::Client::builder().no_proxy().build()?;
    let base = format!("http://{addr}");

    // Health probes remain unauthenticated.
    assert_eq!(
        client.get(format!("{base}/healthz")).send().await?.status(),
        200
    );
    assert_eq!(
        client.get(format!("{base}/readyz")).send().await?.status(),
        200
    );

    // /v1/* rejects missing/wrong API keys with OpenAI error envelopes.
    let unauth_models = client.get(format!("{base}/v1/models")).send().await?;
    assert_eq!(unauth_models.status(), 401);
    assert_eq!(
        unauth_models.json::<Value>().await?["error"]["code"],
        "unauthorized"
    );
    let x_api_key_models = client
        .get(format!("{base}/v1/models"))
        .header("x-api-key", API_KEY)
        .send()
        .await?;
    assert_eq!(x_api_key_models.status(), 401);

    // Bearer token works on /v1/models; /v1/messages accepts x-api-key and returns Anthropic envelope.
    let ok_models = client
        .get(format!("{base}/v1/models"))
        .bearer_auth(API_KEY)
        .send()
        .await?;
    assert_eq!(ok_models.status(), 200);
    let unauth_msg = client
        .post(format!("{base}/v1/messages"))
        .json(&json!({"max_tokens": 4, "messages": [{"role": "user", "content": "hi"}]}))
        .send()
        .await?;
    assert_eq!(unauth_msg.status(), 401);
    let unauth_msg_body: Value = unauth_msg.json().await?;
    assert_eq!(unauth_msg_body["type"], "error");
    assert_eq!(unauth_msg_body["error"]["type"], "authentication_error");
    let x_api_key_msg = client
        .post(format!("{base}/v1/messages"))
        .header("x-api-key", API_KEY)
        .json(&json!({"max_tokens": 4, "messages": [{"role": "user", "content": "hi"}]}))
        .send()
        .await?;
    assert_eq!(x_api_key_msg.status(), 503);
    assert_eq!(x_api_key_msg.json::<Value>().await?["type"], "error");

    // /admin/v1/* enforces admin_key and redacts secret file paths.
    assert_eq!(
        client
            .get(format!("{base}/admin/v1/config"))
            .bearer_auth(API_KEY)
            .send()
            .await?
            .status(),
        401
    );
    let cfg_json: Value = client
        .get(format!("{base}/admin/v1/config"))
        .bearer_auth(ADMIN_KEY)
        .send()
        .await?
        .error_for_status()?
        .json()
        .await?;
    assert_eq!(cfg_json["server"]["api_key_file"], "[configured]");
    assert_eq!(cfg_json["server"]["admin_key_file"], "[configured]");
    assert_eq!(cfg_json["server"]["tls_key"], "[configured]");
    assert_eq!(cfg_json["media"]["upstream_key_file"], "[configured]");

    // Realtime WebSocket subprotocol auth (`openai-insecure-api-key.<KEY>`).
    let ws_err = connect_async(format!("ws://{addr}/v1/realtime"))
        .await
        .expect_err("unauth ws must fail");
    assert!(ws_err.to_string().contains("401"), "ws_err={ws_err}");
    let mut ws_req = format!("ws://{addr}/v1/realtime").into_client_request()?;
    ws_req.headers_mut().insert(
        "sec-websocket-protocol",
        format!("realtime, openai-insecure-api-key.{API_KEY}").parse()?,
    );
    let (mut ws, _) = connect_async(ws_req).await?;
    let first = ws.next().await.expect("first ws msg")?;
    assert!(first.to_text()?.contains("session.created"));
    let _ = ws.close(None).await;

    srv.abort();

    // Without admin_key_file, non-loopback ConnectInfo is rejected with 403.
    let dev2 = Device::init(BackendPreference::Auto)?;
    let state2 = Arc::new(ServerState::new(dev2, Vec::new()));
    let app = build_router(state2);
    let mut req = Request::builder()
        .uri("/admin/v1/status")
        .body(axum::body::Body::empty())?;
    req.extensions_mut()
        .insert(ConnectInfo("203.0.113.10:44444".parse::<SocketAddr>()?));
    let mut svc = app;
    let resp = tower_oneshot(&mut svc, req).await;
    assert_eq!(resp.status(), StatusCode::FORBIDDEN);
    let bytes = axum::body::to_bytes(resp.into_body(), 4096).await?;
    let v: Value = serde_json::from_slice(&bytes)?;
    assert_eq!(v["error"]["code"], "admin_loopback_only");
    Ok(())
}

async fn tower_oneshot(router: &mut Router, req: Request<axum::body::Body>) -> Response {
    let listener = TcpListener::bind("127.0.0.1:0").await.unwrap();
    let addr = listener.local_addr().unwrap();
    let ext = req.extensions().get::<ConnectInfo<SocketAddr>>().copied();
    let injected = router.clone().layer(axum::middleware::from_fn(
        move |mut r: axum::extract::Request, next: axum::middleware::Next| async move {
            if let Some(ci) = ext {
                r.extensions_mut().insert(ci);
            }
            next.run(r).await
        },
    ));
    let task = tokio::spawn(async move {
        axum::serve(listener, injected).await.unwrap();
    });
    let uri = req.uri().to_string();
    let resp = reqwest::Client::builder()
        .no_proxy()
        .build()
        .unwrap()
        .get(format!("http://{addr}{uri}"))
        .send()
        .await
        .unwrap();
    let status = resp.status();
    let bytes = resp.bytes().await.unwrap();
    task.abort();
    (status, bytes).into_response()
}

#[tokio::test]
async fn admission_denial_and_router_mode_autoload_work() -> Result<()> {
    let model = write_synthetic_qwen3_gguf("dubu_server_contract", "autoload", 1, 64);
    let mode = Arc::new(Mutex::new("mem"));
    let mode_probe = Arc::clone(&mode);

    let dev = Device::init(BackendPreference::Auto)?;
    let state = Arc::new(
        ServerState::new(
            dev,
            vec![CatalogModel {
                id: "lazy-qwen3".into(),
                path: model.0.clone(),
                max_context_len: 128,
                kv_dtype: KvDType::F16,
                repack_soa: true,
                max_batch: Some(4),
                ssd_offload: SsdOffloadConfig::default(),
                role: ModelRole::default(),
                npu_offload: dubu_server::NpuOffloadConfig::default(),
            }],
        )
        .with_admission(
            Arc::new(move || match *mode_probe.lock().unwrap() {
                "mem" => AdmissionDecision::Denied {
                    code: "insufficient_backing_headroom",
                    reason: "free memory below OS reserve".to_owned(),
                    retry_after_s: 5,
                },
                "thermal" => AdmissionDecision::Denied {
                    code: "thermal_throttled",
                    reason: "GPU junction temp exceeded limit".to_owned(),
                    retry_after_s: 10,
                },
                _ => AdmissionDecision::Admitted {
                    usable_bytes: 64 * 1024 * 1024 * 1024,
                    headroom_bytes: 48 * 1024 * 1024 * 1024,
                },
            }),
            None,
        ),
    );
    let listener = TcpListener::bind("127.0.0.1:0").await?;
    let addr = listener.local_addr()?;
    let srv = tokio::spawn(async move {
        axum::serve(listener, build_router(state)).await.unwrap();
    });
    let client = reqwest::Client::builder().no_proxy().build()?;
    let base = format!("http://{addr}");

    let mem_resp = client
        .post(format!("{base}/v1/chat/completions"))
        .json(&json!({"model": "lazy-qwen3", "messages": [{"role": "user", "content": "t2"}], "max_tokens": 2}))
        .send()
        .await?;
    assert_eq!(mem_resp.status(), 503);
    assert_eq!(
        mem_resp.json::<Value>().await?["error"]["code"],
        "insufficient_backing_headroom"
    );

    *mode.lock().unwrap() = "thermal";
    let therm_resp = client
        .post(format!("{base}/v1/chat/completions"))
        .json(&json!({"model": "lazy-qwen3", "messages": [{"role": "user", "content": "t2"}], "max_tokens": 2}))
        .send()
        .await?;
    assert_eq!(therm_resp.status(), 503);
    assert_eq!(
        therm_resp.json::<Value>().await?["error"]["code"],
        "thermal_throttled"
    );

    // Once admitted, Router Mode auto-loads the cold slot on demand.
    *mode.lock().unwrap() = "ok";
    let ok_resp = client
        .post(format!("{base}/v1/chat/completions"))
        .json(&json!({"model": "lazy-qwen3", "messages": [{"role": "user", "content": "t2"}], "max_tokens": 2, "temperature": 0.0}))
        .send()
        .await?;
    assert_eq!(ok_resp.status(), 200);
    let v: Value = ok_resp.json().await?;
    assert_eq!(v["model"], "lazy-qwen3");

    srv.abort();
    Ok(())
}

#[tokio::test]
async fn media_upstream_forwarding_and_disabled_behavior() -> Result<()> {
    let dev = Device::init(BackendPreference::Auto)?;
    let disabled = Arc::new(ServerState::new(dev, Vec::new()));
    let d_listener = TcpListener::bind("127.0.0.1:0").await?;
    let d_addr = d_listener.local_addr()?;
    let d_srv = tokio::spawn(async move {
        axum::serve(d_listener, build_router(disabled))
            .await
            .unwrap();
    });
    let client = reqwest::Client::builder().no_proxy().build()?;
    let resp = client
        .get(format!("http://{d_addr}/v1/media/loras"))
        .send()
        .await?;
    assert_eq!(resp.status(), 503);
    assert_eq!(
        resp.json::<Value>().await?["error"]["code"],
        "media_disabled"
    );
    d_srv.abort();

    async fn mock_media(req: axum::extract::Request) -> Response {
        assert_eq!(
            req.headers()
                .get("authorization")
                .and_then(|v| v.to_str().ok()),
            Some("Bearer media-secret")
        );
        match (req.method().as_str(), req.uri().path()) {
            ("GET", "/v1/media/loras") => {
                Json(json!({"style-a": {"status": "ready"}})).into_response()
            }
            ("GET", "/v1/media/jobs/mj_1/artifact") => (
                [("content-type", "video/mp4")],
                Bytes::from_static(b"mp4data"),
            )
                .into_response(),
            _ => StatusCode::NOT_FOUND.into_response(),
        }
    }
    let m_listener = TcpListener::bind("127.0.0.1:0").await?;
    let m_addr = m_listener.local_addr()?;
    let m_srv = tokio::spawn(async move {
        axum::serve(m_listener, Router::new().fallback(mock_media))
            .await
            .unwrap();
    });

    let dev2 = Device::init(BackendPreference::Auto)?;
    let enabled = Arc::new(
        ServerState::new(dev2, Vec::new()).with_media_upstream(MediaUpstream {
            origin: format!("http://{m_addr}"),
            bearer: Some("media-secret".to_owned()),
        }),
    );
    let e_listener = TcpListener::bind("127.0.0.1:0").await?;
    let e_addr = e_listener.local_addr()?;
    let e_srv = tokio::spawn(async move {
        axum::serve(e_listener, build_router(enabled))
            .await
            .unwrap();
    });
    let loras: Value = client
        .get(format!("http://{e_addr}/v1/media/loras"))
        .send()
        .await?
        .error_for_status()?
        .json()
        .await?;
    assert_eq!(loras["style-a"]["status"], "ready");
    let content = client
        .get(format!("http://{e_addr}/v1/media/jobs/mj_1/artifact"))
        .send()
        .await?
        .error_for_status()?;
    assert_eq!(content.bytes().await?, "mp4data");

    e_srv.abort();
    m_srv.abort();
    Ok(())
}

#[test]
fn deploy_example_tomls_parse_and_validate() -> Result<()> {
    let base = std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("../../deploy/examples");
    for file in ["local.toml", "appliance.toml", "cluster-2node.toml"] {
        let path = base.join(file);
        let patch = DubuConfig::load_toml_patch(&path)?;
        let mut cfg = DubuConfig::default();
        let mut prov = dubu_core::core::ConfigProvenance::default();
        cfg.merge_partial(patch, Some(&mut prov));
        cfg.validate()?;
    }
    Ok(())
}
