use super::*;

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

    // 1) Headless service descriptor at GET / with security headers + x-request-id + Server-Timing
    let root = client.get(&base).send().await.unwrap();
    assert_eq!(root.status(), 200);
    assert!(root.headers().contains_key("x-content-type-options"));
    assert!(root.headers().contains_key("x-request-id"));
    assert!(root.headers().contains_key("server-timing"));
    let info: Value = root.json().await.unwrap();
    assert_eq!(info["service"], "dubu-server");
    assert_eq!(info["mode"], "headless");
    assert!(info["webui"].as_str().unwrap_or("").contains("dubu-kimchi"));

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
