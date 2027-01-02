//! Standalone cache-aware coordinator for independent inference replicas and ComfyUI workers.

mod pool;
#[cfg(test)]
mod tests;

pub(crate) use self::pool::extract_prefix_block_hashes;
use self::pool::{Node, Pool, node_metrics_json};

/// Disaggregated replica role. Mirrors `dubu::dist::pd_disagg::PdRole`, which is
/// private in `dubu` builds without `_tooling`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum PdRole {
    Prefill,
    Decode,
    Hybrid,
}

impl PdRole {
    fn parse(raw: &str) -> Option<Self> {
        match raw.trim().to_ascii_lowercase().as_str() {
            "prefill" | "p" => Some(Self::Prefill),
            "decode" | "d" => Some(Self::Decode),
            "hybrid" | "h" | "both" => Some(Self::Hybrid),
            _ => None,
        }
    }

    fn can_prefill(self) -> bool {
        matches!(self, Self::Prefill | Self::Hybrid)
    }

    fn can_decode(self) -> bool {
        matches!(self, Self::Decode | Self::Hybrid)
    }
}

use crate::{
    auth,
    error::openai_error,
    media::MediaService,
    metrics::{escape_label, extract_or_new_request_id, wants_json_metrics},
};
use anyhow::{Result, ensure};
use axum::{
    Json, Router,
    body::Body,
    extract::{DefaultBodyLimit, Extension, Path as Param, Query, Request, State},
    http::{HeaderMap, HeaderValue, StatusCode, Uri, header},
    middleware::{self, Next},
    response::{IntoResponse, Response},
    routing::{get, post},
};
use futures_util::{StreamExt, stream};
use serde::Deserialize;
use serde_json::{Value, json};
use std::{
    collections::BTreeMap,
    fmt::Write as _,
    path::Path,
    sync::{
        Arc, Mutex,
        atomic::{AtomicBool, Ordering},
    },
    time::{Duration, Instant},
};

const HEALTH_PROBE_INTERVAL: Duration = Duration::from_secs(5);
const PD_STAGE_HEADER: &str = "x-dubu-pd-stage";
const PD_ROLES_ENV: &str = "DUBU_GATEWAY_PD_ROLES";

/// Optional gateway-side stage hint for opt-in 1P:1D disaggregated routing.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum PdStage {
    Prefill,
    Decode,
}

impl PdStage {
    fn parse(raw: &str) -> Option<Self> {
        match raw.trim().to_ascii_lowercase().as_str() {
            "prefill" | "p" => Some(Self::Prefill),
            "decode" | "d" => Some(Self::Decode),
            _ => None,
        }
    }

    const fn as_str(self) -> &'static str {
        match self {
            Self::Prefill => "prefill",
            Self::Decode => "decode",
        }
    }
}

/// Opt-in 1P:1D role-routing hook. Disabled unless configured by an explicit
/// router hook or `DUBU_GATEWAY_PD_ROLES` (`origin=prefill,origin=decode`).
struct PdDisaggHook {
    roles: Mutex<BTreeMap<String, PdRole>>,
}

impl PdDisaggHook {
    fn new(roles: BTreeMap<String, PdRole>) -> Self {
        Self {
            roles: Mutex::new(roles),
        }
    }

    fn from_env() -> Option<Arc<Self>> {
        let raw = std::env::var(PD_ROLES_ENV).ok()?;
        let mut roles = BTreeMap::new();
        for entry in raw.split(',') {
            let entry = entry.trim();
            if entry.is_empty() {
                continue;
            }
            let Some((origin_raw, role_raw)) = entry.split_once('=') else {
                tracing::warn!(
                    "ignoring malformed {PD_ROLES_ENV} entry {entry:?}; expected origin=prefill|decode|hybrid"
                );
                continue;
            };
            let Ok(url) = reqwest::Url::parse(origin_raw.trim()) else {
                tracing::warn!("ignoring invalid {PD_ROLES_ENV} origin {origin_raw:?}");
                continue;
            };
            let Some(role) = PdRole::parse(role_raw) else {
                tracing::warn!("ignoring invalid {PD_ROLES_ENV} role {role_raw:?}");
                continue;
            };
            roles.insert(url.origin().ascii_serialization(), role);
        }
        if roles.is_empty() {
            return None;
        }
        tracing::info!(
            "gateway 1P:1D pd routing enabled for {} replica role(s) from {PD_ROLES_ENV}",
            roles.len()
        );
        Some(Arc::new(Self::new(roles)))
    }

    #[cfg(test)]
    fn set_role(&self, origin: &str, role: PdRole) {
        self.roles
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .insert(origin.to_owned(), role);
    }

    /// Elastic role-flip test helper: swap two replicas' assigned roles.
    #[cfg(test)]
    fn swap_roles(&self, origin_a: &str, origin_b: &str) -> bool {
        let mut roles = self.roles.lock().unwrap_or_else(|e| e.into_inner());
        let (Some(role_a), Some(role_b)) =
            (roles.get(origin_a).copied(), roles.get(origin_b).copied())
        else {
            return false;
        };
        roles.insert(origin_a.to_owned(), role_b);
        roles.insert(origin_b.to_owned(), role_a);
        true
    }

    fn filter_candidates(&self, stage: PdStage, candidates: Vec<Arc<Node>>) -> Vec<Arc<Node>> {
        let roles = self.roles.lock().unwrap_or_else(|e| e.into_inner());
        candidates
            .into_iter()
            .filter(|node| {
                roles.get(&node.origin).is_some_and(|role| match stage {
                    PdStage::Prefill => role.can_prefill(),
                    PdStage::Decode => role.can_decode(),
                })
            })
            .collect()
    }
}

fn pd_stage_from_headers(headers: &HeaderMap) -> Option<PdStage> {
    headers
        .get(PD_STAGE_HEADER)
        .and_then(|value| value.to_str().ok())
        .and_then(PdStage::parse)
}

async fn authorize(State(pool): State<Arc<Pool>>, mut req: Request, next: Next) -> Response {
    let req_id = extract_or_new_request_id(req.headers());
    let req_id_header = HeaderValue::from_str(&req_id).ok();
    let started = Instant::now();
    if let Some(key) = &pool.key {
        let bearer = format!("Bearer {key}");
        if !auth::bearer_matches(req.headers(), bearer.as_bytes()) {
            let mut resp = openai_error(
                StatusCode::UNAUTHORIZED,
                "authentication_error",
                "unauthorized",
                "invalid or missing API key",
            );
            if let Some(v) = req_id_header {
                resp.headers_mut().insert("x-request-id", v);
            }
            return resp;
        }
    }
    if let Some(v) = req_id_header.clone() {
        req.headers_mut().entry("x-request-id").or_insert(v);
    }
    let mut resp = next.run(req).await;
    if let Some(v) = req_id_header {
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
    Extension(pd_hook): Extension<Option<Arc<PdDisaggHook>>>,
    Json(body): Json<Value>,
) -> Response {
    if pool.draining.load(Ordering::Acquire) {
        return (
            StatusCode::SERVICE_UNAVAILABLE,
            [(header::RETRY_AFTER, HeaderValue::from_static("5"))],
            Json(json!({
                "error": {
                    "type": "server_busy",
                    "code": "server_draining",
                    "message": "gateway is draining for shutdown",
                }
            })),
        )
            .into_response();
    }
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
    let prompt_cache_key = body
        .get("prompt_cache_key")
        .and_then(Value::as_str)
        .map(str::trim)
        .filter(|s| !s.is_empty())
        .map(|k| format!("{model_id}\0{k}"));
    let sticky_origin = prev_resp_id
        .as_deref()
        .and_then(|id| {
            pool.sticky_responses
                .lock()
                .unwrap_or_else(|e| e.into_inner())
                .get(id)
        })
        .or_else(|| {
            prompt_cache_key.as_deref().and_then(|k| {
                pool.sticky_cache_keys
                    .lock()
                    .unwrap_or_else(|e| e.into_inner())
                    .get(k)
            })
        });
    let blocks = extract_prefix_block_hashes(&body);
    let (mut candidates, hits) =
        pool.rank_candidates(&model_id, replicas, &blocks, sticky_origin.as_deref());

    if let (Some(hook), Some(stage)) = (pd_hook.as_deref(), pd_stage_from_headers(&headers)) {
        candidates = hook.filter_candidates(stage, candidates);
        if candidates.is_empty() {
            return openai_error(
                StatusCode::TOO_MANY_REQUESTS,
                "rate_limit_error",
                "pd_stage_unavailable",
                format!(
                    "no {} replica available for disaggregated routing",
                    stage.as_str()
                ),
            );
        }
    }

    let mut unreachable = false;
    for node in candidates {
        let Some(_probe_guard) = node.try_admit(&model_id) else {
            continue;
        };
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
        let retry_after = upstream
            .headers()
            .get(header::RETRY_AFTER)
            .and_then(|v| v.to_str().ok())
            .and_then(|v| v.parse::<u64>().ok());
        if upstream.status() == StatusCode::TOO_MANY_REQUESTS {
            node.record_failure_with_hint(retry_after.unwrap_or(3), true, retry_after.is_some());
        } else if upstream.status().is_server_error() {
            node.record_failure_with_hint(retry_after.unwrap_or(3), false, retry_after.is_some());
        } else {
            node.record_success();
            if !blocks.is_empty() {
                pool.prefix_table
                    .lock()
                    .unwrap_or_else(|e| e.into_inner())
                    .record(&model_id, &blocks, &node.origin);
            }
            if let Some(ref pck) = prompt_cache_key {
                pool.sticky_cache_keys
                    .lock()
                    .unwrap_or_else(|e| e.into_inner())
                    .insert(pck.clone(), node.origin.clone());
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
            return response.body(Body::from(bytes)).unwrap_or_else(|_| {
                openai_error(
                    StatusCode::INTERNAL_SERVER_ERROR,
                    "server_error",
                    "response_build_failed",
                    "failed to build upstream response",
                )
            });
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
                .unwrap_or_else(|_| {
                    openai_error(
                        StatusCode::INTERNAL_SERVER_ERROR,
                        "server_error",
                        "response_build_failed",
                        "failed to build upstream stream response",
                    )
                });
        }

        let chunks = stream::unfold(
            (upstream.bytes_stream(), permit),
            |(mut body, slot)| async move { body.next().await.map(|data| (data, (body, slot))) },
        );
        return response
            .body(Body::from_stream(chunks))
            .unwrap_or_else(|_| {
                openai_error(
                    StatusCode::INTERNAL_SERVER_ERROR,
                    "server_error",
                    "response_build_failed",
                    "failed to build upstream stream response",
                )
            });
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
                .unwrap_or_else(|_| {
                    openai_error(
                        StatusCode::INTERNAL_SERVER_ERROR,
                        "server_error",
                        "response_build_failed",
                        "failed to build sticky upstream response",
                    )
                })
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
    if pool.draining.load(Ordering::Acquire) {
        return (
            StatusCode::SERVICE_UNAVAILABLE,
            Json(json!({
                "ready": false,
                "draining": true,
            })),
        )
            .into_response();
    }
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
            .map(|(i, n)| node_metrics_json(i, n))
            .collect();
        return Json(json!({ "nodes": data })).into_response();
    }
    let mut out = String::with_capacity(1024);
    let _ = writeln!(
        out,
        "# HELP dubu:gateway_draining 1 if gateway is draining for graceful shutdown."
    );
    let _ = writeln!(out, "# TYPE dubu:gateway_draining gauge");
    let _ = writeln!(
        out,
        "dubu:gateway_draining {}",
        u8::from(pool.draining.load(Ordering::Acquire))
    );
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
    let _ = writeln!(
        out,
        "# HELP dubu:gateway_node_prefix_hit_ratio Ratio of prefix-matched dispatches."
    );
    let _ = writeln!(out, "# TYPE dubu:gateway_node_prefix_hit_ratio gauge");
    let _ = writeln!(
        out,
        "# HELP dubu:gateway_node_kv_usage_ratio Worker-reported KV cache usage ratio."
    );
    let _ = writeln!(out, "# TYPE dubu:gateway_node_kv_usage_ratio gauge");
    let _ = writeln!(
        out,
        "# HELP dubu:gateway_node_queue_depth Worker-reported waiting queue depth."
    );
    let _ = writeln!(out, "# TYPE dubu:gateway_node_queue_depth gauge");
    let _ = writeln!(
        out,
        "# HELP dubu:gateway_node_breaker_state Circuit breaker state (0=closed,1=half_open,2=open)."
    );
    let _ = writeln!(out, "# TYPE dubu:gateway_node_breaker_state gauge");
    for (i, n) in nodes.values().enumerate() {
        let lbl = format!("node=\"{}\"", escape_label(&i.to_string()));
        let queries = n.prefix_queries.load(Ordering::Relaxed);
        let hits = n.prefix_hits.load(Ordering::Relaxed);
        let ratio = if queries > 0 {
            hits as f64 / queries as f64
        } else {
            0.0
        };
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
        let _ = writeln!(out, "dubu:gateway_node_prefix_hits_total{{{lbl}}} {hits}");
        let _ = writeln!(
            out,
            "dubu:gateway_node_prefix_hit_ratio{{{lbl}}} {ratio:.6}"
        );
        let _ = writeln!(
            out,
            "dubu:gateway_node_kv_usage_ratio{{{lbl}}} {:.6}",
            n.kv_usage_ratio()
        );
        let _ = writeln!(
            out,
            "dubu:gateway_node_queue_depth{{{lbl}}} {}",
            n.remote_queue_depth.load(Ordering::Relaxed)
        );
        let _ = writeln!(
            out,
            "dubu:gateway_node_breaker_state{{{lbl}}} {}",
            n.breaker_state_code()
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
    let drain_pool = Arc::clone(&pool);
    let pd_hook = PdDisaggHook::from_env();
    let listener = tokio::net::TcpListener::bind((host, port)).await?;
    axum::serve(listener, router_arc_with_pd(pool, max_body, pd_hook))
        .with_graceful_shutdown(async move {
            crate::control::shutdown_signal().await;
            drain_pool.draining.store(true, Ordering::SeqCst);
        })
        .await?;
    probe_task.abort();
    Ok(())
}

#[cfg(test)]
fn router(pool: Pool, max_body: usize) -> Router {
    router_arc(Arc::new(pool), max_body)
}

#[cfg(test)]
fn router_arc(state: Arc<Pool>, max_body: usize) -> Router {
    router_arc_with_pd(state, max_body, None)
}

fn router_arc_with_pd(
    state: Arc<Pool>,
    max_body: usize,
    pd_hook: Option<Arc<PdDisaggHook>>,
) -> Router {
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
        .layer(Extension(pd_hook))
        .route("/healthz", get(|| async { Json(json!({"status":"ok"})) }))
        .with_state(state)
}

#[cfg(test)]
mod pd_hook_tests {
    use super::*;
    use serde_json::json;

    async fn listen(app: Router) -> String {
        let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
        let addr = listener.local_addr().unwrap();
        tokio::spawn(async move { axum::serve(listener, app).await.unwrap() });
        format!("http://{addr}")
    }

    async fn role_replica(id: &'static str) -> String {
        listen(Router::new().route(
            "/v1/chat/completions",
            post(move || async move { Json(json!({"node": id})) }),
        ))
        .await
    }

    #[tokio::test]
    async fn optional_1p1d_hook_routes_stages_and_swaps_roles() {
        let prefill = role_replica("prefill-worker").await;
        let decode = role_replica("decode-worker").await;
        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join("nodes.json");
        std::fs::write(
            &path,
            json!([
                {"url":prefill,"models":["chat"],"max_in_flight":4},
                {"url":decode,"models":["chat"],"max_in_flight":4}
            ])
            .to_string(),
        )
        .unwrap();
        let pool = Arc::new(Pool::load(&path, None, None, Duration::from_secs(5)).unwrap());
        let mut roles = BTreeMap::new();
        roles.insert(prefill.clone(), PdRole::Prefill);
        roles.insert(decode.clone(), PdRole::Decode);
        let hook = Arc::new(PdDisaggHook::new(roles));
        let base = listen(router_arc_with_pd(
            Arc::clone(&pool),
            4096,
            Some(Arc::clone(&hook)),
        ))
        .await;
        let client = reqwest::Client::builder().no_proxy().build().unwrap();
        let send = |stage: Option<&str>| {
            let mut req = client
                .post(format!("{base}/v1/chat/completions"))
                .json(&json!({
                    "model": "chat",
                    "messages": [{"role": "user", "content": "hello"}]
                }));
            if let Some(stage) = stage {
                req = req.header(PD_STAGE_HEADER, stage);
            }
            req.send()
        };

        let pre: Value = send(Some("prefill")).await.unwrap().json().await.unwrap();
        assert_eq!(pre["node"], "prefill-worker");
        let dec: Value = send(Some("decode")).await.unwrap().json().await.unwrap();
        assert_eq!(dec["node"], "decode-worker");

        // Without a stage hint the hook leaves normal gateway routing untouched.
        let plain: Value = send(None).await.unwrap().json().await.unwrap();
        assert!(
            plain["node"] == "prefill-worker" || plain["node"] == "decode-worker",
            "unexpected plain routing result: {plain}"
        );

        // Elastic role flip: swap prefill/decode roles between the two mock workers.
        assert!(hook.swap_roles(&prefill, &decode));
        let flipped_pre: Value = send(Some("prefill")).await.unwrap().json().await.unwrap();
        assert_eq!(flipped_pre["node"], "decode-worker");
        let flipped_dec: Value = send(Some("decode")).await.unwrap().json().await.unwrap();
        assert_eq!(flipped_dec["node"], "prefill-worker");

        // Hybrid role serves either stage; set_role is retained for gateway control hooks.
        hook.set_role(&prefill, PdRole::Hybrid);
        hook.set_role(&decode, PdRole::Decode);
        let hybrid_pre: Value = send(Some("prefill")).await.unwrap().json().await.unwrap();
        assert_eq!(hybrid_pre["node"], "prefill-worker");
    }
}
