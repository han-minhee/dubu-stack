use super::*;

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
