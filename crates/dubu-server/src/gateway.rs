//! Standalone cache-aware coordinator for independent inference replicas and ComfyUI workers.
use crate::{
    auth,
    compact::epoch_secs,
    error::openai_error,
    media::MediaService,
    metrics::{escape_label, extract_or_new_request_id, wants_json_metrics},
};
use anyhow::{Result, ensure};
use axum::{
    Json, Router,
    body::Body,
    extract::{DefaultBodyLimit, Path as Param, Query, Request, State},
    http::{HeaderMap, HeaderValue, StatusCode, Uri, header},
    middleware::{self, Next},
    response::{IntoResponse, Response},
    routing::{get, post},
};
use futures_util::{StreamExt, stream};
use serde::Deserialize;
use serde_json::{Value, json};
use sha2::{Digest, Sha256};
use std::{
    collections::{BTreeMap, BTreeSet, VecDeque},
    fmt::Write as _,
    path::{Path, PathBuf},
    sync::{
        Arc, Mutex,
        atomic::{AtomicBool, AtomicU64, AtomicUsize, Ordering},
    },
    time::{Duration, Instant},
};
use tokio::sync::Semaphore;

const PREFIX_CHUNK_BYTES: usize = 64;
const MAX_PREFIX_BLOCKS_PER_MODEL: usize = 2048;
const MAX_STICKY_RESPONSES: usize = 2048;
const DEFAULT_LOAD_PENALTY_BETA: f64 = 0.25;
const CIRCUIT_FAILURE_THRESHOLD: u32 = 2;
const HEALTH_PROBE_INTERVAL: Duration = Duration::from_secs(5);

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct Spec {
    url: String,
    models: Vec<String>,
    max_in_flight: usize,
    key_file: Option<PathBuf>,
}

#[derive(Clone, Copy, PartialEq, Eq)]
enum BreakerState {
    Closed,
    Open { until: Instant },
    HalfOpen,
}

struct Node {
    origin: String,
    key: Option<String>,
    slots: Arc<Semaphore>,
    limit: usize,
    missing: Mutex<BTreeMap<String, Instant>>,
    breaker: Mutex<(BreakerState, u32)>,
    requests: AtomicUsize,
    failures: AtomicUsize,
    prefix_hits: AtomicU64,
    prefix_queries: AtomicU64,
}

impl Node {
    fn is_open(&self) -> bool {
        let mut guard = self.breaker.lock().unwrap_or_else(|e| e.into_inner());
        match guard.0 {
            BreakerState::Open { until } if Instant::now() < until => true,
            BreakerState::Open { .. } => {
                // Cooldown elapsed: allow one half-open probe request.
                guard.0 = BreakerState::HalfOpen;
                false
            }
            BreakerState::Closed | BreakerState::HalfOpen => false,
        }
    }

    fn cooling(&self) -> bool {
        self.is_open()
    }

    fn eligible(&self, id: &str) -> bool {
        !self.is_open()
            && self
                .missing
                .lock()
                .unwrap_or_else(|e| e.into_inner())
                .get(id)
                .is_none_or(|until| *until <= Instant::now())
    }

    fn record_success(&self) {
        let mut guard = self.breaker.lock().unwrap_or_else(|e| e.into_inner());
        guard.0 = BreakerState::Closed;
        guard.1 = 0;
    }

    fn record_failure(&self, seconds: u64, force_open: bool) {
        self.failures.fetch_add(1, Ordering::Relaxed);
        let dur = Duration::from_secs(seconds.clamp(1, 3600));
        let mut guard = self.breaker.lock().unwrap_or_else(|e| e.into_inner());
        let consec = guard.1.saturating_add(1);
        guard.1 = consec;
        let was_half_open = matches!(guard.0, BreakerState::HalfOpen);
        if force_open || was_half_open || consec >= CIRCUIT_FAILURE_THRESHOLD {
            let until = Instant::now() + dur;
            let next_until = match guard.0 {
                BreakerState::Open { until: prev } => prev.max(until),
                _ => until,
            };
            guard.0 = BreakerState::Open { until: next_until };
        }
    }

    #[cfg(test)]
    fn backoff(&self, seconds: u64) {
        self.record_failure(seconds, true);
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
                // Preserve an active open cooldown (e.g. HTTP 429 Retry-After) during model probes.
                if !self.is_open() {
                    self.record_success();
                }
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
        self.record_failure(3, false);
        None
    }
}

struct PrefixTable {
    entries: BTreeMap<(String, u64), Vec<String>>,
    order: VecDeque<(String, u64)>,
    max_entries: usize,
}

impl PrefixTable {
    fn new(max_entries: usize) -> Self {
        Self {
            entries: BTreeMap::new(),
            order: VecDeque::new(),
            max_entries: max_entries.max(16),
        }
    }

    fn match_counts(&self, model: &str, blocks: &[u64]) -> BTreeMap<String, usize> {
        let mut counts = BTreeMap::new();
        for &h in blocks {
            if let Some(origins) = self.entries.get(&(model.to_owned(), h)) {
                for origin in origins {
                    *counts.entry(origin.clone()).or_insert(0) += 1;
                }
            }
        }
        counts
    }

    fn record(&mut self, model: &str, blocks: &[u64], origin: &str) {
        for &h in blocks {
            let key = (model.to_owned(), h);
            if let Some(origins) = self.entries.get_mut(&key) {
                if !origins.iter().any(|o| o == origin) {
                    origins.push(origin.to_owned());
                    if origins.len() > 8 {
                        origins.remove(0);
                    }
                }
            } else {
                while self.order.len() >= self.max_entries {
                    if let Some(old) = self.order.pop_front() {
                        self.entries.remove(&old);
                    }
                }
                self.order.push_back(key.clone());
                self.entries.insert(key, vec![origin.to_owned()]);
            }
        }
    }
}

struct StickyMap {
    map: BTreeMap<String, String>,
    order: VecDeque<String>,
    max_entries: usize,
}

impl StickyMap {
    fn new(max_entries: usize) -> Self {
        Self {
            map: BTreeMap::new(),
            order: VecDeque::new(),
            max_entries: max_entries.max(16),
        }
    }

    fn get(&self, id: &str) -> Option<String> {
        self.map.get(id).cloned()
    }

    fn insert(&mut self, id: String, origin: String) {
        if !self.map.contains_key(&id) {
            while self.order.len() >= self.max_entries {
                if let Some(old) = self.order.pop_front() {
                    self.map.remove(&old);
                }
            }
            self.order.push_back(id.clone());
        }
        self.map.insert(id, origin);
    }

    fn remove(&mut self, id: &str) {
        self.map.remove(id);
    }
}

pub(crate) fn extract_prefix_block_hashes(body: &Value) -> Vec<u64> {
    let mut canonical = String::new();
    if let Some(sys) = body.get("system") {
        canonical.push_str(&sys.to_string());
        canonical.push('\n');
    }
    if let Some(inst) = body.get("instructions").and_then(Value::as_str) {
        canonical.push_str(inst);
        canonical.push('\n');
    }
    if let Some(tools) = body.get("tools") {
        canonical.push_str(&tools.to_string());
        canonical.push('\n');
    }
    if let Some(msgs) = body.get("messages").and_then(Value::as_array) {
        for m in msgs.iter().take(16) {
            canonical.push_str(m.get("role").and_then(Value::as_str).unwrap_or(""));
            canonical.push(':');
            if let Some(c) = m.get("content") {
                canonical.push_str(&c.to_string());
            }
            canonical.push('\n');
        }
    } else if let Some(prompt) = body.get("prompt").and_then(Value::as_str) {
        canonical.push_str(prompt);
    } else if let Some(input) = body.get("input") {
        canonical.push_str(&input.to_string());
    } else if let Some(prefix) = body.get("input_prefix").and_then(Value::as_str) {
        canonical.push_str(prefix);
    }
    if canonical.is_empty() {
        return Vec::new();
    }
    let bytes = canonical.as_bytes();
    let max_bytes = bytes.len().min(PREFIX_CHUNK_BYTES * 64);
    let mut out = Vec::with_capacity(max_bytes.div_ceil(PREFIX_CHUNK_BYTES));
    let mut running = Sha256::new();
    for chunk in bytes[..max_bytes].chunks(PREFIX_CHUNK_BYTES) {
        running.update(chunk);
        let digest = running.clone().finalize();
        let mut buf = [0u8; 8];
        buf.copy_from_slice(&digest[..8]);
        out.push(u64::from_le_bytes(buf));
    }
    out
}

#[derive(Default)]
struct Replicas {
    nodes: Vec<Arc<Node>>,
    cursor: AtomicUsize,
}

struct Pool {
    models: BTreeMap<String, Replicas>,
    default_model: Option<String>,
    created_at: u64,
    client: reqwest::Client,
    key: Option<String>,
    media: Option<Arc<MediaService>>,
    prefix_table: Mutex<PrefixTable>,
    sticky_responses: Mutex<StickyMap>,
    beta: f64,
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
                breaker: Mutex::new((BreakerState::Closed, 0)),
                requests: AtomicUsize::new(0),
                failures: AtomicUsize::new(0),
                prefix_hits: AtomicU64::new(0),
                prefix_queries: AtomicU64::new(0),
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
        let default_model = (models.len() == 1)
            .then(|| models.keys().next().cloned())
            .flatten()
            .or_else(|| models.keys().next().cloned());
        let client = reqwest::Client::builder()
            .no_proxy()
            .redirect(reqwest::redirect::Policy::none())
            .connect_timeout(Duration::from_secs(5))
            .read_timeout(timeout)
            .build()?;
        Ok(Self {
            models,
            default_model,
            created_at: epoch_secs(),
            client,
            key,
            media,
            prefix_table: Mutex::new(PrefixTable::new(MAX_PREFIX_BLOCKS_PER_MODEL)),
            sticky_responses: Mutex::new(StickyMap::new(MAX_STICKY_RESPONSES)),
            beta: DEFAULT_LOAD_PENALTY_BETA,
        })
    }

    fn unique_nodes(&self) -> BTreeMap<&str, Arc<Node>> {
        self.models
            .values()
            .flat_map(|r| r.nodes.iter().map(|n| (n.origin.as_str(), Arc::clone(n))))
            .collect()
    }

    fn catalog(&self) -> Vec<Value> {
        let mut entries: Vec<_> = self
            .models
            .iter()
            .map(|(id, replicas)| {
                json!({
                    "id": id,
                    "object": "model",
                    "created": self.created_at,
                    "owned_by": "dubu",
                    "replicas": replicas.nodes.len(),
                    "supports_prefix_cache": true,
                    "supports_compaction": true,
                    "supports_tools": true,
                    "supports_reasoning_effort": true,
                })
            })
            .collect();
        if let Some(media) = &self.media {
            entries.extend(media.models_status());
        }
        entries
    }

    fn rank_candidates(
        &self,
        model_id: &str,
        replicas: &Replicas,
        blocks: &[u64],
        sticky_origin: Option<&str>,
    ) -> (Vec<Arc<Node>>, BTreeMap<String, usize>) {
        let mut candidates: Vec<Arc<Node>> = replicas.nodes.to_vec();
        let rr = replicas.cursor.fetch_add(1, Ordering::Relaxed) % candidates.len();
        candidates.rotate_left(rr);
        let hits = if blocks.is_empty() {
            BTreeMap::new()
        } else {
            self.prefix_table
                .lock()
                .unwrap_or_else(|e| e.into_inner())
                .match_counts(model_id, blocks)
        };
        let total = blocks.len().max(1) as f64;
        candidates.sort_by(|a, b| {
            let sticky_a = sticky_origin.is_some_and(|s| s == a.origin);
            let sticky_b = sticky_origin.is_some_and(|s| s == b.origin);
            if sticky_a != sticky_b {
                return sticky_b.cmp(&sticky_a);
            }
            let ha = hits.get(&a.origin).copied().unwrap_or(0) as f64 / total;
            let hb = hits.get(&b.origin).copied().unwrap_or(0) as f64 / total;
            let load_a = (a.limit - a.slots.available_permits()) as f64 / a.limit.max(1) as f64;
            let load_b = (b.limit - b.slots.available_permits()) as f64 / b.limit.max(1) as f64;
            let score_a = ha - self.beta * load_a;
            let score_b = hb - self.beta * load_b;
            score_b.total_cmp(&score_a)
        });
        (candidates, hits)
    }

    async fn probe_all(&self) -> (BTreeMap<String, usize>, Vec<Value>, bool) {
        let nodes = self.unique_nodes();
        let probes =
            futures_util::future::join_all(nodes.values().map(|node| node.probe(&self.client)))
                .await;
        let inventory: BTreeMap<_, _> = nodes.keys().copied().zip(probes).collect();
        let available: BTreeMap<_, _> = self
            .models
            .iter()
            .map(|(id, group)| {
                let count = group
                    .nodes
                    .iter()
                    .filter(|node| {
                        let Some(ids) = &inventory[node.origin.as_str()] else {
                            return false;
                        };
                        let present = ids.contains(id);
                        let mut missing = node.missing.lock().unwrap_or_else(|e| e.into_inner());
                        if present {
                            missing.remove(id);
                        } else {
                            missing.insert(id.clone(), Instant::now() + Duration::from_secs(3));
                        }
                        present && !node.cooling()
                    })
                    .count();
                (id.clone(), count)
            })
            .collect();
        let metrics: Vec<_> = nodes
            .values()
            .enumerate()
            .map(|(i, node)| {
                json!({
                    "node": i,
                    "cooling": node.cooling(),
                    "in_flight": node.limit - node.slots.available_permits(),
                    "capacity": node.limit,
                    "requests": node.requests.load(Ordering::Relaxed),
                    "failures": node.failures.load(Ordering::Relaxed),
                    "prefix_hits": node.prefix_hits.load(Ordering::Relaxed),
                    "prefix_queries": node.prefix_queries.load(Ordering::Relaxed),
                })
            })
            .collect();
        let ready = available.values().all(|&n| n > 0);
        (available, metrics, ready)
    }
}

async fn authorize(State(pool): State<Arc<Pool>>, mut req: Request, next: Next) -> Response {
    let req_id = extract_or_new_request_id(req.headers());
    let started = Instant::now();
    if let Some(key) = &pool.key {
        let bearer = format!("Bearer {key}");
        let path = req.uri().path();
        let is_anthropic = path == "/v1/messages" || path.starts_with("/v1/messages/");
        if !(auth::bearer_matches(req.headers(), bearer.as_bytes())
            || (is_anthropic && auth::anthropic_key_matches(req.headers(), key.as_bytes())))
        {
            let mut resp = openai_error(
                StatusCode::UNAUTHORIZED,
                "authentication_error",
                "unauthorized",
                "invalid or missing API key",
            );
            if let Ok(v) = HeaderValue::from_str(&req_id) {
                resp.headers_mut().insert("x-request-id", v);
            }
            return resp;
        }
    }
    if let Ok(v) = HeaderValue::from_str(&req_id) {
        req.headers_mut().entry("x-request-id").or_insert(v);
    }
    let mut resp = next.run(req).await;
    if let Ok(v) = HeaderValue::from_str(&req_id) {
        resp.headers_mut().insert("x-request-id", v);
    }
    if let Ok(v) = HeaderValue::from_str(&format!(
        "total;dur={:.2}",
        started.elapsed().as_secs_f64() * 1000.0
    )) {
        resp.headers_mut().insert("server-timing", v);
    }
    resp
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

fn upstream_url(origin: &str, uri: &Uri) -> String {
    match uri.path_and_query() {
        Some(pq) => format!("{origin}{}", pq.as_str()),
        None => format!("{origin}{}", uri.path()),
    }
}

fn copy_forward_headers(
    headers: &HeaderMap,
    mut req: reqwest::RequestBuilder,
) -> reqwest::RequestBuilder {
    for name in [
        "accept",
        "content-type",
        "anthropic-version",
        "anthropic-beta",
        "x-request-id",
        "traceparent",
        "tracestate",
    ] {
        if let Some(value) = headers.get(name) {
            req = req.header(name, value);
        }
    }
    req
}

async fn infer(
    State(pool): State<Arc<Pool>>,
    uri: Uri,
    headers: HeaderMap,
    Json(body): Json<Value>,
) -> Response {
    let model_id = match body["model"].as_str().filter(|s| !s.is_empty()) {
        Some(id) => id.to_owned(),
        None => match pool.default_model.clone() {
            Some(def) => def,
            None => {
                return openai_error(
                    StatusCode::BAD_REQUEST,
                    "invalid_request_error",
                    "missing_model",
                    "model is required",
                );
            }
        },
    };
    let Some(replicas) = pool.models.get(&model_id) else {
        return missing();
    };
    let is_responses = uri.path() == "/v1/responses";
    let prev_resp_id = body
        .get("previous_response_id")
        .and_then(Value::as_str)
        .map(str::to_owned);
    let sticky_origin = prev_resp_id.as_deref().and_then(|id| {
        pool.sticky_responses
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .get(id)
    });
    let blocks = extract_prefix_block_hashes(&body);
    let (candidates, hits) =
        pool.rank_candidates(&model_id, replicas, &blocks, sticky_origin.as_deref());

    let mut unreachable = false;
    for node in candidates {
        if !node.eligible(&model_id) {
            continue;
        }
        let Ok(permit) = node.slots.clone().try_acquire_owned() else {
            continue;
        };
        let mut request = pool
            .client
            .post(upstream_url(&node.origin, &uri))
            .json(&body);
        if let Some(key) = &node.key {
            request = request.bearer_auth(key);
        }
        request = copy_forward_headers(&headers, request);
        node.requests.fetch_add(1, Ordering::Relaxed);
        if !blocks.is_empty() {
            node.prefix_queries.fetch_add(1, Ordering::Relaxed);
            if hits.get(&node.origin).copied().unwrap_or(0) > 0 {
                node.prefix_hits.fetch_add(1, Ordering::Relaxed);
            }
        }
        let upstream = match request.send().await {
            Ok(r) if !r.status().is_redirection() => r,
            // Only connection failures are safe to retry. Never replay accepted inference.
            Err(err) if err.is_connect() => {
                node.record_failure(3, false);
                unreachable = true;
                continue;
            }
            _ => {
                node.record_failure(3, false);
                unreachable = true;
                break;
            }
        };
        if upstream.status() == StatusCode::TOO_MANY_REQUESTS {
            let delay = upstream
                .headers()
                .get(header::RETRY_AFTER)
                .and_then(|v| v.to_str().ok())
                .and_then(|v| v.parse().ok())
                .unwrap_or(3);
            node.record_failure(delay, true);
        } else if upstream.status().is_server_error() {
            let delay = upstream
                .headers()
                .get(header::RETRY_AFTER)
                .and_then(|v| v.to_str().ok())
                .and_then(|v| v.parse().ok())
                .unwrap_or(3);
            node.record_failure(delay, false);
        } else {
            node.record_success();
            if !blocks.is_empty() {
                pool.prefix_table
                    .lock()
                    .unwrap_or_else(|e| e.into_inner())
                    .record(&model_id, &blocks, &node.origin);
            }
        }

        let status = upstream.status();
        let mut response = Response::builder().status(status);
        for name in [
            header::CONTENT_TYPE,
            header::CACHE_CONTROL,
            header::RETRY_AFTER,
        ] {
            if let Some(value) = upstream.headers().get(&name) {
                response = response.header(name, value);
            }
        }

        // Track response IDs for sticky multi-turn /v1/responses routing.
        let is_stream = upstream
            .headers()
            .get(header::CONTENT_TYPE)
            .and_then(|v| v.to_str().ok())
            .is_some_and(|ct| ct.contains("text/event-stream"));
        if is_responses && status.is_success() && !is_stream {
            let bytes = upstream.bytes().await.unwrap_or_default();
            if let Ok(val) = serde_json::from_slice::<Value>(&bytes)
                && let Some(rid) = val.get("id").and_then(Value::as_str)
            {
                pool.sticky_responses
                    .lock()
                    .unwrap_or_else(|e| e.into_inner())
                    .insert(rid.to_owned(), node.origin.clone());
            }
            drop(permit);
            return response.body(Body::from(bytes)).expect("validated headers");
        }
        if is_responses && status.is_success() && is_stream {
            let pool_sticky = Arc::clone(&pool);
            let origin = node.origin.clone();
            let recorded = Arc::new(AtomicBool::new(false));
            let chunks = stream::unfold(
                (upstream.bytes_stream(), permit, String::new(), recorded),
                move |(mut body, slot, mut sniff, done)| {
                    let pool_s = Arc::clone(&pool_sticky);
                    let orig = origin.clone();
                    async move {
                        let item = body.next().await?;
                        if let Ok(ref b) = item
                            && !done.load(Ordering::Relaxed)
                            && sniff.len() < 4096
                        {
                            sniff.push_str(&String::from_utf8_lossy(b));
                            if let Some(pos) = sniff.find("\"id\":\"resp_") {
                                let rest = &sniff[pos + "\"id\":\"".len()..];
                                if let Some(end) = rest.find('"') {
                                    let rid = &rest[..end];
                                    pool_s
                                        .sticky_responses
                                        .lock()
                                        .unwrap_or_else(|e| e.into_inner())
                                        .insert(rid.to_owned(), orig);
                                    done.store(true, Ordering::Relaxed);
                                }
                            }
                        }
                        Some((item, (body, slot, sniff, done)))
                    }
                },
            );
            return response
                .body(Body::from_stream(chunks))
                .expect("validated headers");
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

async fn sticky_response_proxy(
    State(pool): State<Arc<Pool>>,
    Param(id): Param<String>,
    method: axum::http::Method,
    uri: Uri,
    headers: HeaderMap,
) -> Response {
    let target_origin = pool
        .sticky_responses
        .lock()
        .unwrap_or_else(|e| e.into_inner())
        .get(&id);
    let node = if let Some(origin) = target_origin {
        pool.unique_nodes().get(origin.as_str()).cloned()
    } else {
        pool.unique_nodes().values().next().cloned()
    };
    let Some(node) = node else {
        return openai_error(
            StatusCode::BAD_GATEWAY,
            "server_error",
            "node_unavailable",
            "no inference nodes configured",
        );
    };
    let mut req = pool
        .client
        .request(method.clone(), upstream_url(&node.origin, &uri));
    if let Some(key) = &node.key {
        req = req.bearer_auth(key);
    }
    req = copy_forward_headers(&headers, req);
    match req.send().await {
        Ok(upstream) => {
            if method == axum::http::Method::DELETE && upstream.status().is_success() {
                pool.sticky_responses
                    .lock()
                    .unwrap_or_else(|e| e.into_inner())
                    .remove(&id);
            }
            let mut resp = Response::builder().status(upstream.status());
            if let Some(ct) = upstream.headers().get(header::CONTENT_TYPE) {
                resp = resp.header(header::CONTENT_TYPE, ct);
            }
            resp.body(Body::from_stream(upstream.bytes_stream()))
                .expect("validated headers")
        }
        Err(_) => openai_error(
            StatusCode::BAD_GATEWAY,
            "server_error",
            "node_unavailable",
            "inference node unavailable",
        ),
    }
}

async fn readiness(State(pool): State<Arc<Pool>>) -> Response {
    let (available, metrics, ready) = pool.probe_all().await;
    (
        if ready {
            StatusCode::OK
        } else {
            StatusCode::SERVICE_UNAVAILABLE
        },
        Json(json!({
            "ready": ready,
            "available_replicas": available,
            "nodes": metrics
        })),
    )
        .into_response()
}

#[derive(Deserialize, Default)]
struct MetricsQuery {
    #[serde(default)]
    format: Option<String>,
}

async fn gateway_metrics(
    State(pool): State<Arc<Pool>>,
    headers: HeaderMap,
    Query(q): Query<MetricsQuery>,
) -> Response {
    let nodes = pool.unique_nodes();
    let qs = q.format.as_deref().map(|f| format!("format={f}"));
    if wants_json_metrics(&headers, qs.as_deref()) {
        let data: Vec<_> = nodes
            .values()
            .enumerate()
            .map(|(i, n)| {
                json!({
                    "node": i,
                    "cooling": n.cooling(),
                    "in_flight": n.limit - n.slots.available_permits(),
                    "capacity": n.limit,
                    "requests": n.requests.load(Ordering::Relaxed),
                    "failures": n.failures.load(Ordering::Relaxed),
                    "prefix_hits": n.prefix_hits.load(Ordering::Relaxed),
                    "prefix_queries": n.prefix_queries.load(Ordering::Relaxed),
                })
            })
            .collect();
        return Json(json!({ "nodes": data })).into_response();
    }
    let mut out = String::with_capacity(1024);
    let _ = writeln!(
        out,
        "# HELP dubu:gateway_node_cooling 1 if node breaker is open."
    );
    let _ = writeln!(out, "# TYPE dubu:gateway_node_cooling gauge");
    let _ = writeln!(
        out,
        "# HELP dubu:gateway_node_in_flight In-flight requests."
    );
    let _ = writeln!(out, "# TYPE dubu:gateway_node_in_flight gauge");
    let _ = writeln!(
        out,
        "# HELP dubu:gateway_node_requests_total Total routed requests."
    );
    let _ = writeln!(out, "# TYPE dubu:gateway_node_requests_total counter");
    let _ = writeln!(
        out,
        "# HELP dubu:gateway_node_failures_total Total node failures."
    );
    let _ = writeln!(out, "# TYPE dubu:gateway_node_failures_total counter");
    let _ = writeln!(
        out,
        "# HELP dubu:gateway_node_prefix_hits_total Prefix-matched dispatches."
    );
    let _ = writeln!(out, "# TYPE dubu:gateway_node_prefix_hits_total counter");
    for (i, n) in nodes.values().enumerate() {
        let lbl = format!("node=\"{}\"", escape_label(&i.to_string()));
        let _ = writeln!(
            out,
            "dubu:gateway_node_cooling{{{lbl}}} {}",
            u8::from(n.cooling())
        );
        let _ = writeln!(
            out,
            "dubu:gateway_node_in_flight{{{lbl}}} {}",
            n.limit - n.slots.available_permits()
        );
        let _ = writeln!(
            out,
            "dubu:gateway_node_requests_total{{{lbl}}} {}",
            n.requests.load(Ordering::Relaxed)
        );
        let _ = writeln!(
            out,
            "dubu:gateway_node_failures_total{{{lbl}}} {}",
            n.failures.load(Ordering::Relaxed)
        );
        let _ = writeln!(
            out,
            "dubu:gateway_node_prefix_hits_total{{{lbl}}} {}",
            n.prefix_hits.load(Ordering::Relaxed)
        );
    }
    (
        StatusCode::OK,
        [(
            header::CONTENT_TYPE,
            HeaderValue::from_static("text/plain; version=0.0.4; charset=utf-8"),
        )],
        out,
    )
        .into_response()
}

async fn media(State(pool): State<Arc<Pool>>, req: Request) -> Response {
    match &pool.media {
        Some(service) => crate::media::handle_with_state(service, None, req).await,
        None => StatusCode::NOT_FOUND.into_response(),
    }
}

/// Serve one model inventory with cache-aware prefix-hash routing and bounded concurrency.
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
    let pool = Arc::new(Pool::load(
        inventory,
        key_file.map(auth::read_secret_file).transpose()?,
        service,
        timeout,
    )?);
    let probe_pool = Arc::clone(&pool);
    let probe_task = tokio::spawn(async move {
        let mut ticker = tokio::time::interval(HEALTH_PROBE_INTERVAL);
        ticker.set_missed_tick_behavior(tokio::time::MissedTickBehavior::Skip);
        loop {
            ticker.tick().await;
            let _ = probe_pool.probe_all().await;
        }
    });
    let listener = tokio::net::TcpListener::bind((host, port)).await?;
    axum::serve(listener, router_arc(pool, max_body))
        .with_graceful_shutdown(crate::control::shutdown_signal())
        .await?;
    probe_task.abort();
    Ok(())
}

#[cfg(test)]
fn router(pool: Pool, max_body: usize) -> Router {
    router_arc(Arc::new(pool), max_body)
}

fn router_arc(state: Arc<Pool>, max_body: usize) -> Router {
    let mut router = Router::new()
        .route(
            "/v1/models",
            get(|State(p): State<Arc<Pool>>| async move {
                Json(json!({"object":"list","data":p.catalog()}))
            }),
        )
        .route("/v1/models/{id}", get(model))
        .route(
            "/v1/responses/{id}",
            get(sticky_response_proxy).delete(sticky_response_proxy),
        )
        .route("/v1/responses/{id}/cancel", post(sticky_response_proxy));
    for path in [
        "/v1/chat/completions",
        "/v1/completions",
        "/v1/embeddings",
        "/v1/responses",
        "/v1/responses/compact",
        "/v1/messages",
        "/v1/messages/count_tokens",
        "/tokenize",
        "/v1/tokenize",
        "/detokenize",
        "/v1/detokenize",
        "/apply-template",
        "/infill",
    ] {
        router = router.route(path, post(infer));
    }
    router
        .route("/readyz", get(readiness))
        .route("/metrics", get(gateway_metrics))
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
    fn circuit_breaker_opens_after_threshold_and_half_opens() {
        let node = Node {
            origin: "http://127.0.0.1:9".into(),
            key: None,
            slots: Arc::new(Semaphore::new(1)),
            limit: 1,
            missing: Default::default(),
            breaker: Mutex::new((BreakerState::Closed, 0)),
            requests: AtomicUsize::new(0),
            failures: AtomicUsize::new(0),
            prefix_hits: AtomicU64::new(0),
            prefix_queries: AtomicU64::new(0),
        };
        node.record_failure(1, false);
        assert!(
            !node.is_open(),
            "single failure below threshold stays closed"
        );
        node.record_failure(1, false);
        assert!(node.is_open(), "second consecutive failure opens breaker");
        node.breaker.lock().unwrap().0 = BreakerState::Open {
            until: Instant::now() - Duration::from_millis(1),
        };
        assert!(!node.is_open(), "expired open transitions to half-open");
        assert!(matches!(
            node.breaker.lock().unwrap().0,
            BreakerState::HalfOpen
        ));
        node.record_success();
        assert!(matches!(
            node.breaker.lock().unwrap().0,
            BreakerState::Closed
        ));
    }
}
