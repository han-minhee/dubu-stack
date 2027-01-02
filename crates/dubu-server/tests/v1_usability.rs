//! Integration tests for v1 API usability: OpenAPI 3.1, CORS, x-request-id,
//! Anthropic Messages API, Ollama/OpenWebUI discovery, ComfyUI media routes,
//! and OpenAI `stream_options.include_usage` / `cached_tokens`.

use std::path::PathBuf;
use std::sync::Arc;

use anyhow::Result;
use dubu_core::core::DubuConfig;
use dubu_core::gguf::test_support::write_synthetic_qwen3_gguf;
use dubu_kernels::kernels::{BackendPreference, Device};
use dubu_kv::kv::KvDType;
use dubu_server::media::{MediaConfig, MediaService};
use dubu_server::{
    CatalogModel, ModelRole, NpuOffloadConfig, ServerState, SsdOffloadConfig, build_router,
};
use serde_json::{Value, json};
use tokio::net::TcpListener;

async fn spawn_server(state: Arc<ServerState>) -> Result<(String, tokio::task::JoinHandle<()>)> {
    let listener = TcpListener::bind("127.0.0.1:0").await?;
    let addr = listener.local_addr()?;
    let handle = tokio::spawn(async move {
        let _ = axum::serve(listener, build_router(state)).await;
    });
    Ok((format!("http://{addr}"), handle))
}

fn catalog_entry(id: &str, path: PathBuf) -> CatalogModel {
    CatalogModel {
        id: id.to_owned(),
        path,
        max_context_len: 128,
        kv_dtype: KvDType::F16,
        repack_soa: true,
        max_batch: Some(4),
        ssd_offload: SsdOffloadConfig::default(),
        role: ModelRole::Generation,
        npu_offload: NpuOffloadConfig::default(),
    }
}

#[tokio::test]
async fn openapi_spec_cors_and_request_id() -> Result<()> {
    let dev = Device::init(BackendPreference::Auto)?;
    let mut cfg = DubuConfig::default();
    cfg.server.cors_origins = vec!["https://studio.example.com".to_owned()];
    let state = Arc::new(
        ServerState::with_config(dev, Vec::new(), cfg)
            .with_auth_keys(Some("secret-test-key".to_owned()), None),
    );
    let (base, srv) = spawn_server(state).await?;
    let client = reqwest::Client::builder().no_proxy().build()?;

    // OpenAPI 3.1 spec is self-describing and covers all live routes.
    let spec_resp = client
        .get(format!("{base}/v1/openapi.json"))
        .header("x-request-id", "trace-abc-123")
        .send()
        .await?
        .error_for_status()?;
    assert_eq!(
        spec_resp
            .headers()
            .get("x-request-id")
            .and_then(|v| v.to_str().ok()),
        Some("trace-abc-123")
    );
    let spec: Value = spec_resp.json().await?;
    assert_eq!(spec["openapi"], "3.1.0");
    for path in [
        "/v1/models",
        "/v1/chat/completions",
        "/v1/completions",
        "/v1/embeddings",
        "/v1/responses",
        "/v1/messages",
        "/v1/messages/count_tokens",
        "/api/version",
        "/api/tags",
        "/api/show",
        "/v1/media/models",
        "/v1/media/workflows",
        "/v1/openapi.json",
    ] {
        assert!(
            spec["paths"].get(path).is_some(),
            "missing OpenAPI path {path}"
        );
    }
    assert_eq!(
        spec["components"]["schemas"]["ComfyQuantMeta"]["properties"]["schema_version"]["const"],
        1
    );

    // Generated x-request-id when omitted.
    let health = client.get(format!("{base}/healthz")).send().await?;
    assert!(
        health
            .headers()
            .get("x-request-id")
            .and_then(|v| v.to_str().ok())
            .is_some_and(|s| s.starts_with("req_"))
    );

    // CORS preflight allows configured origin and blocks disallowed origins.
    let preflight_ok = client
        .request(reqwest::Method::OPTIONS, format!("{base}/v1/messages"))
        .header("origin", "https://studio.example.com")
        .header("access-control-request-method", "POST")
        .send()
        .await?;
    assert_eq!(preflight_ok.status(), 204);
    assert_eq!(
        preflight_ok
            .headers()
            .get("access-control-allow-origin")
            .and_then(|v| v.to_str().ok()),
        Some("https://studio.example.com")
    );
    let preflight_deny = client
        .request(reqwest::Method::OPTIONS, format!("{base}/v1/messages"))
        .header("origin", "https://untrusted.example.com")
        .send()
        .await?;
    assert_eq!(preflight_deny.status(), 204);
    assert!(
        preflight_deny
            .headers()
            .get("access-control-allow-origin")
            .is_none()
    );

    // Auth is NOT weakened when a valid CORS origin is sent.
    let unauth = client
        .get(format!("{base}/v1/models"))
        .header("origin", "https://studio.example.com")
        .send()
        .await?;
    assert_eq!(unauth.status(), 401);
    assert_eq!(
        unauth
            .headers()
            .get("access-control-allow-origin")
            .and_then(|v| v.to_str().ok()),
        Some("https://studio.example.com")
    );

    srv.abort();
    Ok(())
}

#[tokio::test]
async fn anthropic_messages_ollama_discovery_and_stream_usage() -> Result<()> {
    let model = write_synthetic_qwen3_gguf("dubu_v1_usability", "tiny", 1, 64);
    let dev = Device::init(BackendPreference::Auto)?;
    let state = Arc::new(ServerState::new(
        dev,
        vec![catalog_entry("qwen3-tiny", model.0.clone())],
    ));
    let (base, srv) = spawn_server(state).await?;
    let client = reqwest::Client::builder().no_proxy().build()?;

    // Ollama / OpenWebUI read-only discovery endpoints.
    let version: Value = client
        .get(format!("{base}/api/version"))
        .send()
        .await?
        .error_for_status()?
        .json()
        .await?;
    assert_eq!(version["version"], env!("CARGO_PKG_VERSION"));

    let tags: Value = client
        .get(format!("{base}/api/tags"))
        .send()
        .await?
        .error_for_status()?
        .json()
        .await?;
    assert_eq!(tags["models"][0]["name"], "qwen3-tiny");
    assert_eq!(tags["models"][0]["details"]["format"], "dubu");

    let show: Value = client
        .post(format!("{base}/api/show"))
        .json(&json!({ "name": "qwen3-tiny" }))
        .send()
        .await?
        .error_for_status()?
        .json()
        .await?;
    assert_eq!(show["model_info"]["dubu.context_length"], 128);
    assert!(show["capabilities"].is_array());

    let show_404 = client
        .post(format!("{base}/api/show"))
        .json(&json!({ "name": "does-not-exist" }))
        .send()
        .await?;
    assert_eq!(show_404.status(), 404);

    // Anthropic count_tokens triggers autoload and returns input_tokens.
    let count: Value = client
        .post(format!("{base}/v1/messages/count_tokens"))
        .json(&json!({
            "model": "qwen3-tiny",
            "system": "Be concise.",
            "messages": [{"role": "user", "content": "t2"}],
        }))
        .send()
        .await?
        .error_for_status()?
        .json()
        .await?;
    assert!(count["input_tokens"].as_u64().unwrap_or(0) > 0);

    // Loaded /v1/models exposes rich arch, quant, kv_dtype, context_length, and capabilities.
    let models: Value = client
        .get(format!("{base}/v1/models"))
        .send()
        .await?
        .error_for_status()?
        .json()
        .await?;
    let m0 = &models["data"][0];
    assert_eq!(m0["id"], "qwen3-tiny");
    assert_eq!(m0["arch"], "qwen3");
    assert!(m0["quant"].is_string());
    assert!(m0["kv_dtype"].is_string());
    assert_eq!(m0["context_length"], 128);
    assert!(
        m0["capabilities"]
            .as_array()
            .is_some_and(|a| a.iter().any(|v| v == "anthropic_messages"))
    );

    // Anthropic non-streaming POST /v1/messages with system + thinking + tool_use/tool_result history.
    let msg: Value = client
        .post(format!("{base}/v1/messages"))
        .json(&json!({
            "model": "qwen3-tiny",
            "max_tokens": 3,
            "system": [{"type": "text", "text": "You are helpful."}],
            "thinking": {"type": "disabled"},
            "messages": [
                {"role": "user", "content": "t2"},
                {"role": "assistant", "content": [{"type": "tool_use", "id": "tu_1", "name": "ping", "input": {"k": 1}}]},
                {"role": "user", "content": [{"type": "tool_result", "tool_use_id": "tu_1", "content": "pong"}]},
            ],
            "tools": [{
                "name": "ping",
                "description": "Ping a target",
                "input_schema": {"type": "object", "properties": {"k": {"type": "integer"}}}
            }]
        }))
        .send()
        .await?
        .error_for_status()?
        .json()
        .await?;
    assert_eq!(msg["type"], "message");
    assert_eq!(msg["role"], "assistant");
    assert_eq!(msg["model"], "qwen3-tiny");
    assert!(msg["content"].is_array());
    assert!(msg["usage"]["input_tokens"].as_u64().unwrap_or(0) > 0);
    assert!(msg["usage"].get("cache_read_input_tokens").is_some());

    // Anthropic streaming POST /v1/messages emits named SSE lifecycle events.
    let sse_text = client
        .post(format!("{base}/v1/messages"))
        .json(&json!({
            "model": "qwen3-tiny",
            "max_tokens": 2,
            "stream": true,
            "messages": [{"role": "user", "content": "t2"}],
        }))
        .send()
        .await?
        .error_for_status()?
        .text()
        .await?;
    for ev in [
        "event: message_start",
        "event: message_delta",
        "event: message_stop",
    ] {
        assert!(
            sse_text.contains(ev),
            "missing '{ev}' in SSE stream:\n{sse_text}"
        );
    }

    // OpenAI streaming with stream_options.include_usage=true includes usage + cached_tokens.
    let oai_with_usage = client
        .post(format!("{base}/v1/chat/completions"))
        .json(&json!({
            "model": "qwen3-tiny",
            "messages": [{"role": "user", "content": "t2"}],
            "max_tokens": 2,
            "stream": true,
            "stream_options": { "include_usage": true },
        }))
        .send()
        .await?
        .error_for_status()?
        .text()
        .await?;
    assert!(
        oai_with_usage.contains("\"cached_tokens\""),
        "expected cached_tokens in stream usage:\n{oai_with_usage}"
    );
    assert!(oai_with_usage.contains("[DONE]"));

    // OpenAI streaming with stream_options.include_usage=false omits the usage chunk.
    let oai_no_usage = client
        .post(format!("{base}/v1/chat/completions"))
        .json(&json!({
            "model": "qwen3-tiny",
            "messages": [{"role": "user", "content": "t2"}],
            "max_tokens": 2,
            "stream": true,
            "stream_options": { "include_usage": false },
        }))
        .send()
        .await?
        .error_for_status()?
        .text()
        .await?;
    assert!(
        !oai_no_usage.contains("\"usage\""),
        "did not expect usage chunk when include_usage=false:\n{oai_no_usage}"
    );
    assert!(oai_no_usage.contains("[DONE]"));

    srv.abort();
    Ok(())
}

#[tokio::test]
async fn media_models_and_workflows_expose_comfy_quant_v1() -> Result<()> {
    let tmp = tempfile::tempdir()?;
    let manifest_dir = PathBuf::from(env!("CARGO_MANIFEST_DIR"));
    let lock_path = manifest_dir.join("../../catalog/media/models.json");
    let wf_dir = manifest_dir.join("../../catalog/media/workflows");
    let mut mcfg = MediaConfig::native_only(tmp.path(), lock_path, wf_dir);
    mcfg.start_job_worker = false;
    let svc = MediaService::new(mcfg, None, None)?;

    let dev = Device::init(BackendPreference::Auto)?;
    let state = Arc::new(ServerState::new(dev, Vec::new()).with_media_service(svc));
    let (base, srv) = spawn_server(state).await?;
    let client = reqwest::Client::builder().no_proxy().build()?;

    let models: Value = client
        .get(format!("{base}/v1/media/models"))
        .send()
        .await?
        .error_for_status()?
        .json()
        .await?;
    assert_eq!(models["comfy_quant_schema_version"], 1);
    let fmts = models["supported_comfy_quant_formats"]
        .as_array()
        .expect("supported formats");
    assert!(fmts.iter().any(|v| v == "int8_tensorwise"));
    assert!(fmts.iter().any(|v| v == "float8_e4m3fn"));
    assert!(fmts.iter().any(|v| v == "svdquant_w4a4"));
    assert!(!models["data"].as_array().expect("models data").is_empty());

    let wfs: Value = client
        .get(format!("{base}/v1/media/workflows"))
        .send()
        .await?
        .error_for_status()?
        .json()
        .await?;
    assert_eq!(wfs["comfy_quant_schema_version"], 1);
    let wf_list = wfs["data"].as_array().expect("workflows list");
    assert!(!wf_list.is_empty());
    assert!(wf_list.iter().any(|w| w["id"] == "krea2"));
    assert!(wf_list[0]["sha256"].as_str().is_some_and(|s| s.len() == 64));

    srv.abort();
    Ok(())
}
