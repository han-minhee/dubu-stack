use super::*;

#[tokio::test]
async fn root_info_ollama_ps_and_openapi_routes() {
    let dev = Device::init(BackendPreference::Auto).unwrap();
    let state = Arc::new(ServerState::new(dev, Vec::new()));
    let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
    let addr = listener.local_addr().unwrap();
    let router = build_router(state);
    let srv = tokio::spawn(async move {
        axum::serve(
            listener,
            router.into_make_service_with_connect_info::<std::net::SocketAddr>(),
        )
        .await
        .unwrap();
    });

    let root_raw = http_req(addr, "GET", "/", None).await;
    assert!(root_raw.starts_with("HTTP/1.1 200 OK"), "{root_raw}");
    let root_body: Value =
        serde_json::from_str(root_raw.split("\r\n\r\n").nth(1).unwrap()).unwrap();
    let endpoints = root_body["endpoints"].as_array().unwrap();
    assert!(endpoints.iter().any(|v| v == "/api/ps"));
    assert!(endpoints.iter().any(|v| v == "/v1/media/comfyui/prompt"));
    let codecs = root_body["quant_codecs"].as_array().unwrap();
    assert!(!codecs.is_empty());
    assert!(codecs.iter().any(|c| c["name"] == "dq4"));
    assert!(codecs.iter().any(|c| c["name"] == "mxfp4"));
    assert!(codecs.iter().any(|c| c["name"] == "nvfp4"));

    let ps_raw = http_req(addr, "GET", "/api/ps", None).await;
    assert!(ps_raw.starts_with("HTTP/1.1 200 OK"), "{ps_raw}");
    let ps_body: Value = serde_json::from_str(ps_raw.split("\r\n\r\n").nth(1).unwrap()).unwrap();
    assert_eq!(ps_body["models"], json!([]));

    let spec_raw = http_req(addr, "GET", "/v1/openapi.json", None).await;
    assert!(spec_raw.starts_with("HTTP/1.1 200 OK"), "{spec_raw}");
    let spec: Value = serde_json::from_str(spec_raw.split("\r\n\r\n").nth(1).unwrap()).unwrap();
    for path in [
        "/api/ps",
        "/v1/media/comfyui/prompt",
        "/v1/messages",
        "/api/tags",
    ] {
        assert!(spec["paths"].get(path).is_some(), "missing {path}");
    }

    srv.abort();
}

#[cfg(feature = "media")]
#[tokio::test]
async fn comfyui_prompt_validation_and_unavailable_state() {
    let tmp = tempfile::tempdir().unwrap();
    let manifest_dir = std::path::PathBuf::from(env!("CARGO_MANIFEST_DIR"));
    let lock_path = manifest_dir.join("../../catalog/media/models.json");
    let wf_dir = manifest_dir.join("../../catalog/media/workflows");
    let mut mcfg = crate::media::MediaConfig::native_only(tmp.path(), lock_path, wf_dir);
    mcfg.start_job_worker = false;
    let svc = crate::media::MediaService::new(mcfg, None, None).unwrap();

    let dev = Device::init(BackendPreference::Auto).unwrap();
    let state = Arc::new(ServerState::new(dev, Vec::new()).with_media_service(svc));
    let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
    let addr = listener.local_addr().unwrap();
    let router = build_router(state);
    let srv = tokio::spawn(async move {
        axum::serve(
            listener,
            router.into_make_service_with_connect_info::<std::net::SocketAddr>(),
        )
        .await
        .unwrap();
    });

    // Empty prompt object returns 400 invalid_comfyui_prompt.
    let empty_raw = http_req(
        addr,
        "POST",
        "/v1/media/comfyui/prompt",
        Some(r#"{"prompt":{}}"#),
    )
    .await;
    assert!(empty_raw.starts_with("HTTP/1.1 400"), "{empty_raw}");
    let empty_body: Value =
        serde_json::from_str(empty_raw.split("\r\n\r\n").nth(1).unwrap()).unwrap();
    assert_eq!(empty_body["error"]["code"], "invalid_comfyui_prompt");

    // Node missing class_type returns 400 invalid_comfyui_prompt.
    let bad_node_raw = http_req(
        addr,
        "POST",
        "/v1/media/comfyui/prompt",
        Some(r#"{"prompt":{"1":{"inputs":{}}}}"#),
    )
    .await;
    assert!(bad_node_raw.starts_with("HTTP/1.1 400"), "{bad_node_raw}");
    let bad_node_body: Value =
        serde_json::from_str(bad_node_raw.split("\r\n\r\n").nth(1).unwrap()).unwrap();
    assert_eq!(bad_node_body["error"]["code"], "invalid_comfyui_prompt");

    // Valid prompt with no ComfyUI upstream returns 503 comfy_not_configured.
    let unavail_raw = http_req(
        addr,
        "POST",
        "/v1/media/comfyui/prompt",
        Some(r#"{"prompt":{"1":{"class_type":"EmptyLatentImage","inputs":{}}}}"#),
    )
    .await;
    assert!(unavail_raw.starts_with("HTTP/1.1 503"), "{unavail_raw}");
    let unavail_body: Value =
        serde_json::from_str(unavail_raw.split("\r\n\r\n").nth(1).unwrap()).unwrap();
    assert_eq!(unavail_body["error"]["code"], "comfy_not_configured");

    srv.abort();
}
