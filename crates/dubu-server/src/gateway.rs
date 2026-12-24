//! Standalone coordinator for independent inference replicas and ComfyUI workers.
use crate::{auth, error::openai_error, media::MediaService};
use anyhow::{Result, ensure};
use axum::{
    Json, Router,
    body::Body,
    extract::{DefaultBodyLimit, Path as Param, Request, State},
    http::{HeaderMap, StatusCode, Uri, header},
    middleware::{self, Next},
    response::{IntoResponse, Response},
    routing::{get, post},
};
use futures_util::{StreamExt, stream};
use serde::Deserialize;
use serde_json::{Value, json};
use std::{
    collections::{BTreeMap, BTreeSet},
    path::{Path, PathBuf},
    sync::{
        Arc,
        atomic::{AtomicUsize, Ordering},
    },
    time::Duration,
};
use tokio::sync::Semaphore;

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct Spec {
    url: String,
    models: Vec<String>,
    max_in_flight: usize,
    key_file: Option<PathBuf>,
}
struct Node {
    origin: String,
    key: Option<String>,
    slots: Arc<Semaphore>,
    limit: usize,
    missing: std::sync::Mutex<BTreeMap<String, std::time::Instant>>,
    retry_at: std::sync::Mutex<Option<std::time::Instant>>,
    requests: AtomicUsize,
    failures: AtomicUsize,
}
impl Node {
    fn eligible(&self, id: &str) -> bool {
        !self.cooling()
            && self
                .missing
                .lock()
                .unwrap_or_else(|e| e.into_inner())
                .get(id)
                .is_none_or(|until| *until <= std::time::Instant::now())
    }
    fn cooling(&self) -> bool {
        self.retry_at
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .is_some_and(|at| at > std::time::Instant::now())
    }
    fn backoff(&self, seconds: u64) {
        self.failures.fetch_add(1, Ordering::Relaxed);
        let until = std::time::Instant::now() + Duration::from_secs(seconds.clamp(1, 3600));
        let mut t = self.retry_at.lock().unwrap_or_else(|e| e.into_inner());
        *t = Some(t.map_or(until, |prev| prev.max(until)));
    }
    async fn probe(&self, client: &reqwest::Client) -> Option<BTreeSet<String>> {
        let mut req = client
            .get(format!("{}/v1/models", self.origin))
            .header("x-dubu-discovery", "1")
            .timeout(Duration::from_secs(3));
        if let Some(key) = &self.key {
            req = req.bearer_auth(key);
        }
        if let Ok(response) = req.send().await {
            // An inference-only endpoint can omit discovery. Report unknown
            // readiness without disabling an otherwise usable POST route.
            if matches!(
                response.status(),
                StatusCode::NOT_FOUND
                    | StatusCode::METHOD_NOT_ALLOWED
                    | StatusCode::NOT_IMPLEMENTED
            ) {
                return None;
            }
            if response.status().is_success()
                && let Ok(v) = response.json::<Value>().await
                && let Some(data) = v["data"].as_array()
            {
                return Some(
                    data.iter()
                        .filter(|m| {
                            m.pointer("/status/failed").and_then(Value::as_bool) != Some(true)
                        })
                        .filter_map(|m| m["id"].as_str().map(str::to_owned))
                        .collect(),
                );
            }
        }
        self.backoff(3);
        None
    }
}
#[derive(Default)]
struct Replicas {
    nodes: Vec<Arc<Node>>,
    cursor: AtomicUsize,
}
struct Pool {
    models: BTreeMap<String, Replicas>,
    client: reqwest::Client,
    key: Option<String>,
    media: Option<Arc<MediaService>>,
}

impl Pool {
    fn load(
        path: &Path,
        key: Option<String>,
        media: Option<Arc<MediaService>>,
        timeout: Duration,
    ) -> Result<Self> {
        let specs: Vec<Spec> = serde_json::from_slice(&std::fs::read(path)?)?;
        ensure!(!specs.is_empty(), "empty node inventory");
        let mut models = BTreeMap::<String, Replicas>::new();
        let mut seen = BTreeSet::new();
        for spec in specs {
            let url = reqwest::Url::parse(&spec.url)?;
            ensure!(
                matches!(url.scheme(), "http" | "https")
                    && url.username().is_empty()
                    && url.password().is_none()
                    && url.path() == "/"
                    && url.query().is_none()
                    && url.fragment().is_none(),
                "expected an HTTP(S) node origin"
            );
            let origin = url.origin().ascii_serialization();
            ensure!(seen.insert(origin.clone()), "duplicate node origin");
            ensure!(
                !spec.models.is_empty()
                    && (1..=Semaphore::MAX_PERMITS).contains(&spec.max_in_flight),
                "node needs models and positive capacity"
            );
            let node = Arc::new(Node {
                origin,
                key: spec
                    .key_file
                    .map(|p| {
                        auth::read_secret_file(&path.parent().unwrap_or(Path::new(".")).join(p))
                    })
                    .transpose()?,
                slots: Arc::new(Semaphore::new(spec.max_in_flight)),
                limit: spec.max_in_flight,
                missing: Default::default(),
                retry_at: Default::default(),
                requests: AtomicUsize::new(0),
                failures: AtomicUsize::new(0),
            });
            let mut ids = BTreeSet::new();
            for id in spec.models {
                ensure!(
                    !id.trim().is_empty() && id == id.trim() && ids.insert(id.clone()),
                    "invalid or duplicate model ID"
                );
                models.entry(id).or_default().nodes.push(node.clone());
            }
        }
        let client = reqwest::Client::builder()
            .no_proxy()
            .redirect(reqwest::redirect::Policy::none())
            .connect_timeout(Duration::from_secs(5))
            .read_timeout(timeout)
            .build()?;
        Ok(Self {
            models,
            client,
            key,
            media,
        })
    }

    fn catalog(&self) -> Vec<Value> {
        let mut entries: Vec<_> = self
            .models
            .iter()
            .map(|(id, replicas)| {
                json!({
                    "id": id,
                    "object": "model",
                    "owned_by": "dubu",
                    "replicas": replicas.nodes.len()
                })
            })
            .collect();
        if let Some(media) = &self.media {
            entries.extend(media.models_status());
        }
        entries
    }
}

async fn authorize(State(pool): State<Arc<Pool>>, req: Request, next: Next) -> Response {
    if let Some(key) = &pool.key {
        let bearer = format!("Bearer {key}");
        if !(auth::bearer_matches(req.headers(), bearer.as_bytes())
            || (req.uri().path() == "/v1/messages"
                && auth::anthropic_key_matches(req.headers(), key.as_bytes())))
        {
            return openai_error(
                StatusCode::UNAUTHORIZED,
                "authentication_error",
                "unauthorized",
                "invalid or missing API key",
            );
        }
    }
    next.run(req).await
}
fn missing() -> Response {
    openai_error(
        StatusCode::NOT_FOUND,
        "invalid_request_error",
        "model_not_found",
        "unknown model",
    )
}
async fn model(State(pool): State<Arc<Pool>>, Param(id): Param<String>) -> Response {
    pool.catalog()
        .into_iter()
        .find(|v| v["id"] == id)
        .map_or_else(missing, |entry| Json(entry).into_response())
}

async fn infer(
    State(pool): State<Arc<Pool>>,
    uri: Uri,
    headers: HeaderMap,
    Json(body): Json<Value>,
) -> Response {
    let Some(id) = body["model"].as_str() else {
        return openai_error(
            StatusCode::BAD_REQUEST,
            "invalid_request_error",
            "missing_model",
            "model is required",
        );
    };
    let Some(replicas) = pool.models.get(id) else {
        return missing();
    };
    let mut candidates: Vec<_> = replicas.nodes.iter().collect();
    candidates.rotate_left(replicas.cursor.fetch_add(1, Ordering::Relaxed) % replicas.nodes.len());
    // Snapshot load before sorting. Other requests can release slots at any point.
    candidates.sort_by_cached_key(|n| n.limit - n.slots.available_permits());
    let mut unreachable = false;
    for node in candidates {
        if !node.eligible(id) {
            continue;
        }
        let Ok(permit) = node.slots.clone().try_acquire_owned() else {
            continue;
        };
        let mut request = pool
            .client
            .post(format!("{}{}", node.origin, uri.path()))
            .json(&body);
        if let Some(key) = &node.key {
            request = request.bearer_auth(key);
        }
        for name in ["accept", "anthropic-version", "anthropic-beta"] {
            if let Some(value) = headers.get(name) {
                request = request.header(name, value);
            }
        }
        node.requests.fetch_add(1, Ordering::Relaxed);
        let upstream = match request.send().await {
            Ok(r) if !r.status().is_redirection() => r,
            // Only connection failures are safe to retry. Never replay accepted inference.
            Err(err) if err.is_connect() => {
                node.backoff(3);
                unreachable = true;
                continue;
            }
            _ => {
                node.backoff(3);
                unreachable = true;
                break;
            }
        };
        if upstream.status() == StatusCode::TOO_MANY_REQUESTS || upstream.status().is_server_error()
        {
            let delay = upstream
                .headers()
                .get(header::RETRY_AFTER)
                .and_then(|v| v.to_str().ok())
                .and_then(|v| v.parse().ok())
                .unwrap_or(3);
            node.backoff(delay);
        }
        let mut response = Response::builder().status(upstream.status());
        for name in [
            header::CONTENT_TYPE,
            header::CACHE_CONTROL,
            header::RETRY_AFTER,
        ] {
            if let Some(value) = upstream.headers().get(&name) {
                response = response.header(name, value);
            }
        }
        let chunks = stream::unfold(
            (upstream.bytes_stream(), permit),
            |(mut body, slot)| async move { body.next().await.map(|data| (data, (body, slot))) },
        );
        return response
            .body(Body::from_stream(chunks))
            .expect("validated headers");
    }
    if unreachable {
        openai_error(
            StatusCode::BAD_GATEWAY,
            "server_error",
            "node_unavailable",
            "inference node unavailable",
        )
    } else {
        openai_error(
            StatusCode::TOO_MANY_REQUESTS,
            "rate_limit_error",
            "nodes_busy",
            "all replicas busy",
        )
    }
}

// Probe each origin once, even when it serves several models. Never expose origins or keys.
async fn readiness(State(pool): State<Arc<Pool>>) -> Response {
    let nodes: BTreeMap<_, _> = pool
        .models
        .values()
        .flat_map(|r| r.nodes.iter().map(|node| (&node.origin, node)))
        .collect();
    let probes =
        futures_util::future::join_all(nodes.values().map(|node| node.probe(&pool.client))).await;
    let inventory: BTreeMap<_, _> = nodes.keys().copied().zip(probes).collect();
    let available: BTreeMap<_, _> = pool
        .models
        .iter()
        .map(|(id, group)| {
            let count = group
                .nodes
                .iter()
                .filter(|node| {
                    let Some(ids) = &inventory[&node.origin] else {
                        return false;
                    };
                    let present = ids.contains(id);
                    let mut missing = node.missing.lock().unwrap_or_else(|e| e.into_inner());
                    if present {
                        missing.remove(id);
                    } else {
                        missing.insert(
                            id.clone(),
                            std::time::Instant::now() + Duration::from_secs(3),
                        );
                    }
                    present && !node.cooling()
                })
                .count();
            (id, count)
        })
        .collect();
    let metrics: Vec<_> = nodes
        .values()
        .enumerate()
        .map(|(i, node)| {
            json!({
                "node":i,
                "cooling":node.cooling(),
                "in_flight":node.limit-node.slots.available_permits(),
                "capacity":node.limit,
                "requests":node.requests.load(Ordering::Relaxed),
                "failures":node.failures.load(Ordering::Relaxed)
            })
        })
        .collect();
    let ready = available.values().all(|&n| n > 0);
    (
        if ready {
            StatusCode::OK
        } else {
            StatusCode::SERVICE_UNAVAILABLE
        },
        Json(json!({
            "ready":ready,"available_replicas":available,"nodes":metrics
        })),
    )
        .into_response()
}

async fn media(State(pool): State<Arc<Pool>>, req: Request) -> Response {
    match &pool.media {
        Some(service) => crate::media::handle_with_state(service, None, req).await,
        None => StatusCode::NOT_FOUND.into_response(),
    }
}

/// Serve one model inventory with bounded concurrency shared across each node's models.
pub async fn serve(
    host: &str,
    port: u16,
    inventory: &Path,
    key_file: Option<&Path>,
    max_body: usize,
    timeout: Duration,
    service: Option<Arc<MediaService>>,
) -> Result<()> {
    ensure!(
        auth::is_loopback_host(host) || key_file.is_some(),
        "non-loopback gateway requires server.api_key_file"
    );
    let pool = Pool::load(
        inventory,
        key_file.map(auth::read_secret_file).transpose()?,
        service,
        timeout,
    )?;
    let listener = tokio::net::TcpListener::bind((host, port)).await?;
    axum::serve(listener, router(pool, max_body))
        .with_graceful_shutdown(crate::control::shutdown_signal())
        .await?;
    Ok(())
}

fn router(pool: Pool, max_body: usize) -> Router {
    let state = Arc::new(pool);
    let mut router = Router::new()
        .route(
            "/v1/models",
            get(|State(p): State<Arc<Pool>>| async move {
                Json(json!({"object":"list","data":p.catalog()}))
            }),
        )
        .route("/v1/models/{id}", get(model));
    for path in [
        "/v1/chat/completions",
        "/v1/completions",
        "/v1/embeddings",
        "/v1/responses",
        "/v1/messages",
    ] {
        router = router.route(path, post(infer));
    }
    router
        .route("/readyz", get(readiness))
        .fallback(media)
        .layer(DefaultBodyLimit::max(max_body))
        .layer(middleware::from_fn_with_state(state.clone(), authorize))
        .route("/healthz", get(|| async { Json(json!({"status":"ok"})) }))
        .with_state(state)
}

#[cfg(test)]
mod tests {
    use super::*;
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
                        let data =
                            stream::iter([Ok::<_, std::io::Error>(format!("data: {id}\n\n"))])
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
}
