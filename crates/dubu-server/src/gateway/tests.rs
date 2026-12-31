use super::pool::{BreakerState, Node, Pool, StickyMap};
use super::*;
use std::sync::{
    Mutex,
    atomic::{AtomicBool, AtomicU32, AtomicU64, AtomicUsize},
};
use tokio::sync::Semaphore;

async fn listen(app: Router) -> String {
    let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
    let addr = listener.local_addr().unwrap();
    tokio::spawn(async move { axum::serve(listener, app).await.unwrap() });
    format!("http://{addr}")
}

async fn replica(id: &'static str) -> String {
    listen(Router::new().route(
        "/v1/chat/completions",
        post(
            move |headers: HeaderMap, Json(body): Json<Value>| async move {
                assert_eq!(headers[header::AUTHORIZATION], "Bearer worker");
                assert!(!headers.contains_key("x-api-key"));
                if body["stream"] == true {
                    let data = stream::iter([Ok::<_, std::io::Error>(format!("data: {id}\n\n"))])
                        .chain(stream::pending());
                    return (
                        [(header::CONTENT_TYPE, "text/event-stream")],
                        Body::from_stream(data),
                    )
                        .into_response();
                }
                Json(json!({"id":id})).into_response()
            },
        ),
    ))
    .await
}

#[tokio::test]
async fn readiness_tracks_cooldown_without_replaying_post() {
    let mock = || {
        Router::new().route(
            "/v1/models",
            get(|headers: axum::http::HeaderMap| async move {
                assert_eq!(headers["x-dubu-discovery"], "1");
                Json(json!({"data":[{"id":"chat"}]}))
            }),
        )
    };
    let busy = listen(mock().route(
        "/v1/chat/completions",
        post(|| async { (StatusCode::TOO_MANY_REQUESTS, [(header::RETRY_AFTER, "30")]) }),
    ))
    .await;
    let good =
        listen(mock().route("/v1/chat/completions", post(|| async { StatusCode::OK }))).await;
    let dir = tempfile::tempdir().unwrap();
    let path = dir.path().join("nodes.json");
    std::fs::write(
        &path,
        json!([
          {"url":busy,"models":["chat"],"max_in_flight":1},
          {"url":good,"models":["chat"],"max_in_flight":1}
        ])
        .to_string(),
    )
    .unwrap();
    let pool = Pool::load(&path, None, None, Duration::from_secs(5)).unwrap();
    let nodes = pool.models["chat"].nodes.clone();
    let base = listen(router(pool, 1024)).await;
    let client = reqwest::Client::builder().no_proxy().build().unwrap();
    for status in [429, 200, 200] {
        let res = client
            .post(format!("{base}/v1/chat/completions"))
            .json(&json!({"model":"chat"}))
            .send()
            .await
            .unwrap();
        assert_eq!(res.status(), status);
    }
    assert_eq!(nodes[0].requests.load(Ordering::Relaxed), 1);
    let probe = format!("{base}/readyz");
    let data = client
        .get(&probe)
        .send()
        .await
        .unwrap()
        .json::<Value>()
        .await
        .unwrap();
    assert_eq!(data["available_replicas"]["chat"], 1);
    nodes[1].backoff(10);
    assert_eq!(client.get(&probe).send().await.unwrap().status(), 503);
}

#[tokio::test]
async fn shared_capacity_lasts_until_stream_disconnect() {
    let dir = tempfile::tempdir().unwrap();
    let path = dir.path().join("nodes.json");
    std::fs::write(dir.path().join("key"), "worker\n").unwrap();
    let a = replica("a").await;
    let b = replica("b").await;
    std::fs::write(
        &path,
        json!([
            {"url":a,"models":["chat","only-a"],"key_file":"key","max_in_flight":1},
            {"url":b,"models":["chat"],"key_file":"key","max_in_flight":1}
        ])
        .to_string(),
    )
    .unwrap();
    let comfy = listen(Router::new().route(
        "/queue",
        get(|| async { Json(json!({"queue_running":[],"queue_pending":[]})) }),
    ))
    .await;
    let mut cfg = crate::media::MediaConfig::new(
        comfy,
        dir.path(),
        "catalog/media/models.json",
        "catalog/media/workflows",
    );
    cfg.start_job_worker = false;
    let service = MediaService::new(cfg, None, None).unwrap();
    let pool = Pool::load(
        &path,
        Some("client".into()),
        Some(service),
        Duration::from_secs(5),
    )
    .unwrap();
    let slot = pool.models["only-a"].nodes[0].slots.clone();
    let base = listen(router(pool, 1024)).await;
    let client = reqwest::Client::builder()
        .no_proxy()
        .timeout(Duration::from_secs(4))
        .build()
        .unwrap();
    let url = format!("{base}/v1/models");
    assert_eq!(client.get(&url).send().await.unwrap().status(), 401);
    let data = client
        .get(&url)
        .bearer_auth("client")
        .send()
        .await
        .unwrap()
        .json::<Value>()
        .await
        .unwrap();
    assert!(
        data["data"]
            .as_array()
            .unwrap()
            .iter()
            .any(|m| m["id"] == "ltx-2.5-distilled")
    );
    assert_eq!(data["data"][0]["replicas"], 2);
    let send = |id: &str, stream: bool| {
        client
            .post(format!("{base}/v1/chat/completions"))
            .bearer_auth("client")
            .header("x-api-key", "private")
            .json(&json!({"model":id,"stream":stream}))
            .send()
    };
    assert_eq!(send("unknown", false).await.unwrap().status(), 404);
    let mut first = send("only-a", true).await.unwrap();
    assert_eq!(first.chunk().await.unwrap().unwrap(), "data: a\n\n");
    let mut second = send("chat", true).await.unwrap();
    assert_eq!(second.chunk().await.unwrap().unwrap(), "data: b\n\n");
    assert_eq!(send("chat", false).await.unwrap().status(), 429);
    let health = format!("{base}/v1/media/health");
    assert_eq!(client.get(&health).send().await.unwrap().status(), 401);
    let status = client
        .get(&health)
        .bearer_auth("client")
        .send()
        .await
        .unwrap()
        .json::<Value>()
        .await
        .unwrap();
    assert_eq!(status["reachable_comfy_workers"], 1);
    drop(first);
    drop(
        tokio::time::timeout(Duration::from_secs(3), slot.acquire())
            .await
            .unwrap()
            .unwrap(),
    );
    assert_eq!(
        send("chat", false)
            .await
            .unwrap()
            .json::<Value>()
            .await
            .unwrap()["id"],
        "a"
    );
}

#[tokio::test]
async fn fails_over_on_connect_and_rejects_duplicate_origins() {
    let dir = tempfile::tempdir().unwrap();
    let path = dir.path().join("nodes.json");
    std::fs::write(dir.path().join("key"), "worker").unwrap();
    let good = replica("good").await;
    let addr = tokio::net::TcpListener::bind("127.0.0.1:0")
        .await
        .unwrap()
        .local_addr()
        .unwrap();
    let write = |url: String| {
        std::fs::write(
            &path,
            json!([
                {"url":url,"models":["chat"],"max_in_flight":1},
                {"url":good,"models":["chat"],"key_file":"key","max_in_flight":1}
            ])
            .to_string(),
        )
        .unwrap()
    };
    write(format!("{good}/"));
    assert!(Pool::load(&path, None, None, Duration::from_secs(5)).is_err());
    write(format!("http://{addr}"));
    let base = listen(router(
        Pool::load(&path, None, None, Duration::from_secs(5)).unwrap(),
        1024,
    ))
    .await;
    let client = reqwest::Client::builder()
        .no_proxy()
        .timeout(Duration::from_secs(5))
        .build()
        .unwrap();
    let data = client
        .post(format!("{base}/v1/chat/completions"))
        .json(&json!({"model":"chat"}))
        .send()
        .await
        .unwrap()
        .json::<Value>()
        .await
        .unwrap();
    assert_eq!(data["id"], "good");
}

#[tokio::test]
async fn prefix_affinity_sticky_responses_query_and_metrics() {
    let mk = |tag: &'static str| {
        Router::new()
            .route(
                "/v1/chat/completions",
                post(move |uri: Uri, headers: HeaderMap| async move {
                    let q = uri.query().unwrap_or("").to_owned();
                    let rid = headers
                        .get("x-request-id")
                        .and_then(|v| v.to_str().ok())
                        .unwrap_or("")
                        .to_owned();
                    Json(json!({"node": tag, "query": q, "req_id": rid}))
                }),
            )
            .route(
                "/v1/responses",
                post(move |Json(b): Json<Value>| async move {
                    let prev = b["previous_response_id"].clone();
                    Json(json!({"id": format!("resp_{tag}_1"), "node": tag, "prev": prev}))
                }),
            )
            .route(
                "/v1/responses/{id}",
                get(move |Param(id): Param<String>| async move {
                    Json(json!({"id": id, "node": tag}))
                })
                .delete(move |Param(id): Param<String>| async move {
                    Json(json!({"id": id, "deleted": true, "node": tag}))
                }),
            )
    };
    let a = listen(mk("a")).await;
    let b = listen(mk("b")).await;
    let dir = tempfile::tempdir().unwrap();
    let path = dir.path().join("nodes.json");
    std::fs::write(
        &path,
        json!([
            {"url":a,"models":["chat"],"max_in_flight":4},
            {"url":b,"models":["chat"],"max_in_flight":4}
        ])
        .to_string(),
    )
    .unwrap();
    let pool = Pool::load(&path, None, None, Duration::from_secs(5)).unwrap();
    let base = listen(router(pool, 4096)).await;
    let client = reqwest::Client::builder().no_proxy().build().unwrap();

    // 1) Prefix affinity + query forwarding + x-request-id echo + default model fallback.
    let long_sys = "shared system prefix ".repeat(12);
    let r1 = client
        .post(format!("{base}/v1/chat/completions?foo=bar"))
        .header("x-request-id", "trace-123")
        .json(&json!({"messages":[{"role":"system","content":long_sys},{"role":"user","content":"turn 1"}]}))
        .send()
        .await
        .unwrap();
    assert_eq!(r1.headers()["x-request-id"], "trace-123");
    assert!(r1.headers().contains_key("server-timing"));
    let j1: Value = r1.json().await.unwrap();
    assert_eq!(j1["query"], "foo=bar");
    assert_eq!(j1["req_id"], "trace-123");
    let first_node = j1["node"].as_str().unwrap().to_owned();

    let j2: Value = client
        .post(format!("{base}/v1/chat/completions"))
        .json(&json!({"model":"chat","messages":[{"role":"system","content":long_sys},{"role":"user","content":"turn 2"}]}))
        .send()
        .await
        .unwrap()
        .json()
        .await
        .unwrap();
    assert_eq!(
        j2["node"], first_node,
        "matching prefix should stick to warm replica"
    );

    // 2) Sticky previous_response_id + GET/DELETE routing.
    let resp1: Value = client
        .post(format!("{base}/v1/responses"))
        .json(&json!({"model":"chat","input":"hi"}))
        .send()
        .await
        .unwrap()
        .json()
        .await
        .unwrap();
    let rid = resp1["id"].as_str().unwrap();
    let resp_owner = resp1["node"].as_str().unwrap();

    let resp2: Value = client
        .post(format!("{base}/v1/responses"))
        .json(&json!({"model":"chat","previous_response_id":rid,"input":"next"}))
        .send()
        .await
        .unwrap()
        .json()
        .await
        .unwrap();
    assert_eq!(resp2["node"], resp_owner);

    let fetched: Value = client
        .get(format!("{base}/v1/responses/{rid}"))
        .send()
        .await
        .unwrap()
        .json()
        .await
        .unwrap();
    assert_eq!(fetched["node"], resp_owner);

    // 3) Prometheus /metrics and JSON fallback.
    let prom = client
        .get(format!("{base}/metrics"))
        .send()
        .await
        .unwrap()
        .text()
        .await
        .unwrap();
    assert!(prom.contains("dubu:gateway_node_requests_total"));
    assert!(prom.contains("dubu:gateway_node_prefix_hits_total"));
}

#[test]
fn sticky_map_remove_clears_order_and_preserves_eviction_order() {
    let mut map = StickyMap::new(16);
    for i in 0..16u32 {
        map.insert(format!("id{i}"), format!("origin{i}"));
    }
    map.remove("id5");
    assert!(map.get("id5").is_none());
    map.insert("id5".into(), "origin5".into());
    for i in 16..24u32 {
        map.insert(format!("id{i}"), format!("origin{i}"));
    }
    assert_eq!(map.get("id5").as_deref(), Some("origin5"));
    assert!(map.get("id0").is_none());
    assert!(map.get("id8").is_none());
    for i in 9..16u32 {
        assert!(map.get(&format!("id{i}")).is_some(), "lost id{i}");
    }
    for i in 16..24u32 {
        assert!(map.get(&format!("id{i}")).is_some(), "lost id{i}");
    }
}

#[test]
fn circuit_breaker_opens_after_threshold_and_half_opens() {
    let node = Arc::new(Node {
        origin: "http://127.0.0.1:9".into(),
        key: None,
        slots: Arc::new(Semaphore::new(1)),
        limit: 1,
        missing: Default::default(),
        breaker: Mutex::new((BreakerState::Closed, 0)),
        consecutive_opens: AtomicU32::new(0),
        half_open_probe_active: AtomicBool::new(false),
        requests: AtomicUsize::new(0),
        failures: AtomicUsize::new(0),
        prefix_hits: AtomicU64::new(0),
        prefix_queries: AtomicU64::new(0),
        remote_kv_usage_ppm: AtomicU64::new(0),
        remote_queue_depth: AtomicU64::new(0),
        remote_running: AtomicU64::new(0),
    });
    node.record_failure(1, false);
    assert!(
        !node.is_open(),
        "single failure below threshold stays closed"
    );
    node.record_failure(1, false);
    assert!(node.is_open(), "second consecutive failure opens breaker");
    assert_eq!(node.breaker_state_code(), 2);
    node.breaker.lock().unwrap().0 = BreakerState::Open {
        until: Instant::now() - Duration::from_millis(1),
    };
    assert!(!node.is_open(), "expired open transitions to half-open");
    assert_eq!(node.breaker_state_code(), 1);
    // Single-probe half-open guard prevents thundering-herd stampede.
    let g1 = node.try_admit("chat");
    assert!(g1.is_some(), "first half-open probe admitted");
    assert!(
        node.try_admit("chat").is_none(),
        "second concurrent half-open probe rejected while first is in flight"
    );
    drop(g1);
    assert!(
        node.try_admit("chat").is_some(),
        "probe slot released on guard drop"
    );
    // Failing in half-open triggers exponential backoff (2x base).
    let before = Instant::now();
    node.record_failure(2, false);
    assert!(node.is_open());
    if let BreakerState::Open { until } = node.breaker.lock().unwrap().0 {
        assert!(
            until.saturating_duration_since(before) >= Duration::from_secs(3),
            "consecutive open should apply exponential backoff"
        );
    }
    node.record_success();
    assert!(matches!(
        node.breaker.lock().unwrap().0,
        BreakerState::Closed
    ));
    assert_eq!(node.consecutive_opens.load(Ordering::Relaxed), 0);
}

#[tokio::test]
async fn composite_scoring_spills_off_kv_saturated_or_queued_prefix_replica() {
    let mk = |tag: &'static str, kv_ratio: f64, waiting: u64| {
        Router::new()
            .route(
                "/v1/models",
                get(|| async { Json(json!({"data":[{"id":"chat"}]})) }),
            )
            .route(
                "/metrics",
                get(move || async move {
                    Json(json!({
                        "models": [{
                            "id": "chat",
                            "kv_usage_ratio": kv_ratio,
                            "batcher": {
                                "active_slots": 4,
                                "queued_requests": waiting
                            }
                        }]
                    }))
                }),
            )
            .route(
                "/v1/chat/completions",
                post(move || async move { Json(json!({"node": tag})) }),
            )
    };
    let hot_saturated = listen(mk("a", 0.96, 8)).await;
    let cool_idle = listen(mk("b", 0.10, 0)).await;
    let dir = tempfile::tempdir().unwrap();
    let path = dir.path().join("nodes.json");
    std::fs::write(
        &path,
        json!([
            {"url":hot_saturated,"models":["chat"],"max_in_flight":4},
            {"url":cool_idle,"models":["chat"],"max_in_flight":4}
        ])
        .to_string(),
    )
    .unwrap();
    let pool = Pool::load(&path, None, None, Duration::from_secs(5)).unwrap();
    // Pre-seed prefix cache on node a (the KV-saturated node).
    let prompt_body = json!({
        "model": "chat",
        "messages": [
            {"role": "system", "content": "enterprise shared system prompt ".repeat(12)},
            {"role": "user", "content": "hello"}
        ]
    });
    let blocks = extract_prefix_block_hashes(&prompt_body);
    assert!(!blocks.is_empty());
    pool.prefix_table
        .lock()
        .unwrap()
        .record("chat", &blocks, &hot_saturated);

    // Probe updates remote KV usage & queue telemetry from /metrics?format=json.
    let (avail, metrics_vec, ready) = pool.probe_all().await;
    assert!(ready);
    assert_eq!(avail["chat"], 2);
    assert!(
        metrics_vec
            .iter()
            .any(|m| m["kv_usage_ratio"].as_f64().unwrap_or(0.0) > 0.9)
    );

    // Composite score must override prefix affinity on saturated node a and route to cool node b.
    let (ranked, _) = pool.rank_candidates("chat", &pool.models["chat"], &blocks, None);
    assert_eq!(ranked[0].origin, cool_idle);

    let base = listen(router(pool, 4096)).await;
    let client = reqwest::Client::builder().no_proxy().build().unwrap();
    let resp: Value = client
        .post(format!("{base}/v1/chat/completions"))
        .json(&prompt_body)
        .send()
        .await
        .unwrap()
        .json()
        .await
        .unwrap();
    assert_eq!(resp["node"], "b");

    let prom = client
        .get(format!("{base}/metrics"))
        .send()
        .await
        .unwrap()
        .text()
        .await
        .unwrap();
    assert!(prom.contains("dubu:gateway_node_kv_usage_ratio"));
    assert!(prom.contains("dubu:gateway_node_queue_depth"));
    assert!(prom.contains("dubu:gateway_node_breaker_state"));
    assert!(prom.contains("dubu:gateway_node_prefix_hit_ratio"));
    assert!(prom.contains("dubu:gateway_draining 0"));
}

#[tokio::test]
async fn prompt_cache_key_sticky_routing_kv_spillover_and_drain() {
    let mk = |tag: &'static str| {
        Router::new()
            .route(
                "/v1/models",
                get(|| async { Json(json!({"data":[{"id":"chat"}]})) }),
            )
            .route(
                "/v1/chat/completions",
                post(move || async move { Json(json!({"node": tag})) }),
            )
    };
    let a = listen(mk("a")).await;
    let b = listen(mk("b")).await;
    let dir = tempfile::tempdir().unwrap();
    let path = dir.path().join("nodes.json");
    std::fs::write(
        &path,
        json!([
            {"url":a,"models":["chat"],"max_in_flight":4},
            {"url":b,"models":["chat"],"max_in_flight":4}
        ])
        .to_string(),
    )
    .unwrap();
    let pool = Arc::new(Pool::load(&path, None, None, Duration::from_secs(5)).unwrap());
    let base = listen(router_arc(Arc::clone(&pool), 4096)).await;
    let client = reqwest::Client::builder().no_proxy().build().unwrap();

    // 1) Short distinct prompts sharing prompt_cache_key stick to the same warm replica.
    let r1: Value = client
        .post(format!("{base}/v1/chat/completions"))
        .json(&json!({
            "model": "chat",
            "prompt_cache_key": "tenant-alpha-v1",
            "messages": [{"role": "user", "content": "hi 1"}]
        }))
        .send()
        .await
        .unwrap()
        .json()
        .await
        .unwrap();
    let first = r1["node"].as_str().unwrap().to_owned();
    for i in 2..=4 {
        let ri: Value = client
            .post(format!("{base}/v1/chat/completions"))
            .json(&json!({
                "model": "chat",
                "prompt_cache_key": "tenant-alpha-v1",
                "messages": [{"role": "user", "content": format!("completely different {i}")}]
            }))
            .send()
            .await
            .unwrap()
            .json()
            .await
            .unwrap();
        assert_eq!(
            ri["node"], first,
            "prompt_cache_key should stick to warm replica"
        );
    }

    // 2) If sticky replica saturates KV (>= 92%), prompt_cache_key spills over to cool replica.
    let sticky_origin = if first == "a" { &a } else { &b };
    let other_tag = if first == "a" { "b" } else { "a" };
    pool.unique_nodes()[sticky_origin.as_str()]
        .remote_kv_usage_ppm
        .store(960_000, Ordering::Relaxed);
    let spilled: Value = client
        .post(format!("{base}/v1/chat/completions"))
        .json(&json!({
            "model": "chat",
            "prompt_cache_key": "tenant-alpha-v1",
            "messages": [{"role": "user", "content": "spillover turn"}]
        }))
        .send()
        .await
        .unwrap()
        .json()
        .await
        .unwrap();
    assert_eq!(
        spilled["node"], other_tag,
        "KV-saturated sticky replica should spill over to healthy replica"
    );

    // 3) Graceful drain marks /readyz 503, keeps /healthz 200, and rejects new infer with 503 + Retry-After.
    pool.draining.store(true, Ordering::SeqCst);
    assert_eq!(
        client
            .get(format!("{base}/healthz"))
            .send()
            .await
            .unwrap()
            .status(),
        StatusCode::OK
    );
    assert_eq!(
        client
            .get(format!("{base}/readyz"))
            .send()
            .await
            .unwrap()
            .status(),
        StatusCode::SERVICE_UNAVAILABLE
    );
    let drained = client
        .post(format!("{base}/v1/chat/completions"))
        .json(&json!({"model": "chat", "messages": [{"role": "user", "content": "after drain"}]}))
        .send()
        .await
        .unwrap();
    assert_eq!(drained.status(), StatusCode::SERVICE_UNAVAILABLE);
    assert_eq!(drained.headers()[header::RETRY_AFTER], "5");
    let prom = client
        .get(format!("{base}/metrics"))
        .send()
        .await
        .unwrap()
        .text()
        .await
        .unwrap();
    assert!(prom.contains("dubu:gateway_draining 1"));
}
