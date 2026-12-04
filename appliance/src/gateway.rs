use std::collections::BTreeMap;
use std::fmt;
use std::path::{Path, PathBuf};
use std::sync::{Arc, Mutex};
use std::time::{Duration, Instant};

use anyhow::{Context, Result, ensure};
use axum::body::{Body, to_bytes};
use axum::extract::State;
use axum::http::{HeaderMap, HeaderValue, Method, Request, StatusCode, header};
use axum::response::{IntoResponse, Response};
use axum::{Json, Router};
use serde::de::{self, Deserialize, Deserializer, MapAccess, SeqAccess, Visitor};
use serde_json::{Map, Number, Value, json};
use subtle::ConstantTimeEq;
use tokio::sync::{Notify, Semaphore};

use crate::admission::{
    AdmissionDecision, CoordinationState, MemorySnapshot, now_epoch_ms, write_coordination_state,
};
use crate::backend::Backend;
use crate::catalog::Kind;

const MAX_BODY: usize = 8 * 1024 * 1024;
const MAX_MEDIA_BODY: usize = 32 * 1024 * 1024;
const SWITCH_TIMEOUT: Duration = Duration::from_secs(120);
const RETRY: u64 = 3;
const DEFAULT_REQUEST_TIMEOUT: Duration = Duration::from_secs(115);

pub type Models = BTreeMap<String, Kind>;
pub type AdmissionHook = Arc<dyn Fn() -> AdmissionDecision + Send + Sync>;
pub type TelemetryHook = Arc<dyn Fn() -> Option<MemorySnapshot> + Send + Sync>;

#[derive(Clone, Debug)]
pub struct MediaUpstream {
    pub origin: String,
    pub bearer: Option<String>,
}

#[derive(Clone, Default)]
pub struct GatewayOptions {
    pub generation_timeouts: BTreeMap<String, Duration>,
    pub admission: Option<AdmissionHook>,
    pub coordination_file: Option<PathBuf>,
    pub telemetry: Option<TelemetryHook>,
    pub media_upstream: Option<MediaUpstream>,
    pub active_model_watch: Option<Arc<Mutex<Option<String>>>>,
}

struct Resident {
    active: Option<String>,
    pending: bool,
    readers: usize,
    failures: BTreeMap<String, Instant>,
}

struct Generation {
    state: Mutex<Resident>,
    drained: Notify,
    coordination_file: Option<PathBuf>,
    telemetry: Option<TelemetryHook>,
    active_model_watch: Option<Arc<Mutex<Option<String>>>>,
}

impl Generation {
    fn publish_coordination(&self, readers: usize, active: Option<String>) {
        if let Some(watch) = &self.active_model_watch {
            *watch
                .lock()
                .unwrap_or_else(std::sync::PoisonError::into_inner) = active.clone();
        }
        let Some(path) = &self.coordination_file else {
            return;
        };
        let snapshot = self.telemetry.as_ref().and_then(|probe| probe());
        let state = CoordinationState {
            schema: 1,
            service: "unsown-llm".to_owned(),
            active_generation_requests: readers,
            active_model: active,
            updated_at_ms: now_epoch_ms(),
            mem_available_bytes: snapshot.as_ref().map(|s| s.available_bytes),
            gtt_used_bytes: snapshot.as_ref().map(|s| s.gtt_used_bytes),
            gtt_total_bytes: snapshot.as_ref().map(|s| s.gtt_total_bytes),
            junction_temp_c: snapshot.and_then(|s| s.junction_temp_c),
        };
        if let Err(error) = write_coordination_state(path, &state) {
            eprintln!("Unsown coordination state write: {error:#}");
        }
    }
}

struct Lease(Arc<Generation>);

impl Drop for Lease {
    fn drop(&mut self) {
        let (readers, active) = {
            let mut slot = self
                .0
                .state
                .lock()
                .unwrap_or_else(std::sync::PoisonError::into_inner);
            slot.readers -= 1;
            if slot.readers == 0 {
                self.0.drained.notify_one();
            }
            (slot.readers, slot.active.clone())
        };
        self.0.publish_coordination(readers, active);
    }
}

struct Gateway {
    models: Models,
    default: String,
    bearer: Vec<u8>,
    upstream: Backend,
    media_upstream: Option<MediaUpstream>,
    generation_timeouts: BTreeMap<String, Duration>,
    admission: Option<AdmissionHook>,
    active: Arc<Semaphore>,
    generation: Arc<Generation>,
}

impl Gateway {
    fn acquire(self: &Arc<Self>, model: &str) -> std::result::Result<Lease, u64> {
        let granted = {
            let mut slot = self
                .generation
                .state
                .lock()
                .unwrap_or_else(std::sync::PoisonError::into_inner);
            if slot.pending {
                return Err(RETRY);
            }
            if slot.active.as_deref() == Some(model) {
                slot.readers += 1;
                Some((slot.readers, slot.active.clone()))
            } else if let Some(wait) = slot
                .failures
                .get(model)
                .and_then(|end| end.checked_duration_since(Instant::now()))
            {
                return Err(wait.as_secs() + 1);
            } else {
                slot.pending = true;
                let previous = slot.active.clone();
                let target = model.to_owned();
                let gateway = self.clone();
                tokio::spawn(async move {
                    let drained = tokio::time::timeout(SWITCH_TIMEOUT, async {
                        loop {
                            if gateway
                                .generation
                                .state
                                .lock()
                                .unwrap_or_else(std::sync::PoisonError::into_inner)
                                .readers
                                == 0
                            {
                                return;
                            }
                            gateway.generation.drained.notified().await;
                        }
                    })
                    .await;
                    let active = if drained.is_ok() {
                        match gateway
                            .upstream
                            .switch(&gateway.models, previous, &target)
                            .await
                        {
                            Ok(model) => model,
                            Err(error) => {
                                eprintln!("Unsown model switch: {error:#}");
                                None
                            }
                        }
                    } else {
                        previous
                    };
                    let (readers, published_active) = {
                        let mut slot = gateway
                            .generation
                            .state
                            .lock()
                            .unwrap_or_else(std::sync::PoisonError::into_inner);
                        if active.as_deref() != Some(&target) {
                            eprintln!("Unsown model activation for {target} did not complete");
                            slot.failures
                                .insert(target, Instant::now() + Duration::from_secs(30));
                        } else {
                            slot.failures.remove(&target);
                        }
                        slot.active = active;
                        slot.pending = false;
                        (slot.readers, slot.active.clone())
                    };
                    gateway
                        .generation
                        .publish_coordination(readers, published_active);
                });
                None
            }
        };
        if let Some((readers, active)) = granted {
            self.generation.publish_coordination(readers, active);
            return Ok(Lease(self.generation.clone()));
        }
        Err(RETRY)
    }
}

pub fn router(models: Models, default: String, key: &str, upstream: Backend) -> Result<Router> {
    router_with_options(models, default, key, upstream, GatewayOptions::default())
}

pub fn router_with_profile_timeouts(
    models: Models,
    default: String,
    key: &str,
    upstream: Backend,
    generation_timeouts: BTreeMap<String, Duration>,
) -> Result<Router> {
    router_with_options(
        models,
        default,
        key,
        upstream,
        GatewayOptions {
            generation_timeouts,
            ..GatewayOptions::default()
        },
    )
}

pub fn router_with_options(
    models: Models,
    default: String,
    key: &str,
    upstream: Backend,
    options: GatewayOptions,
) -> Result<Router> {
    ensure!(
        (32..=256).contains(&key.len())
            && key
                .bytes()
                .all(|b| b.is_ascii_alphanumeric() || matches!(b, b'-' | b'_')),
        "API key file must contain 32–256 URL-safe characters"
    );
    ensure!(
        models.get(&default) == Some(&Kind::Generation),
        "invalid default model"
    );
    let generation = Arc::new(Generation {
        state: Mutex::new(Resident {
            active: Some(default.clone()),
            pending: false,
            readers: 0,
            failures: BTreeMap::new(),
        }),
        drained: Notify::new(),
        coordination_file: options.coordination_file,
        telemetry: options.telemetry,
        active_model_watch: options.active_model_watch,
    });
    generation.publish_coordination(0, Some(default.clone()));
    let state = Arc::new(Gateway {
        models,
        default,
        bearer: format!("Bearer {key}").into_bytes(),
        upstream,
        media_upstream: options.media_upstream,
        generation_timeouts: options.generation_timeouts,
        admission: options.admission,
        active: Arc::new(Semaphore::new(128)),
        generation,
    });
    Ok(Router::new().fallback(handle).with_state(state))
}

pub fn pingap_config(listen: &str, upstream: &str, tls: Option<(&Path, &Path)>) -> Result<String> {
    pingap_config_with_timeout(listen, upstream, tls, DEFAULT_REQUEST_TIMEOUT)
}

pub fn pingap_config_with_timeout(
    listen: &str,
    upstream: &str,
    tls: Option<(&Path, &Path)>,
    request_timeout: Duration,
) -> Result<String> {
    // JSON-quoted strings are also valid TOML basic strings for these paths and addresses.
    let quote = |value: &str| serde_json::to_string(value);
    let mut config = format!(
        r#"[servers.api]
addr = {}
locations = ["unsown"]
threads = 1
downstream_read_timeout = "15s"
downstream_write_timeout = "120s"

[locations.unsown]
path = "/"
upstream = "unsown"
max_retries = 0

[upstreams.unsown]
addrs = [{}]
connection_timeout = "5s"
read_timeout = "{}s"
write_timeout = "120s"
"#,
        quote(listen)?,
        quote(upstream)?,
        request_timeout.max(DEFAULT_REQUEST_TIMEOUT).as_secs() + 5
    );
    if let Some((cert, key)) = tls {
        config.push_str(&format!(
            r#"
[certificates.unsown]
is_default = true
tls_cert = {}
tls_key = {}
"#,
            quote(cert.to_str().context("invalid TLS certificate path")?)?,
            quote(key.to_str().context("invalid TLS key path")?)?
        ));
        config = config.replace("threads = 1\n", "threads = 1\nglobal_certificates = true\n");
    }
    Ok(config)
}

#[derive(Clone, Copy, PartialEq, Eq)]
enum Route {
    Models,
    Generation,
    Messages,
    Embedding,
    Media,
}

impl Route {
    fn is_media_path(method: &Method, path: &str) -> bool {
        match (method, path) {
            (&Method::POST, "/v1/images/generations" | "/v1/media/jobs") => true,
            (&Method::GET, "/v1/loras" | "/v1/media/jobs") => true,
            (&Method::GET | &Method::DELETE, path) if path.starts_with("/v1/media/jobs/") => {
                let rest = &path["/v1/media/jobs/".len()..];
                if rest.is_empty() {
                    return false;
                }
                if *method == Method::GET
                    && let Some(job_id) = rest.strip_suffix("/artifact")
                {
                    return !job_id.is_empty() && !job_id.contains('/');
                }
                !rest.contains('/')
            }
            _ => false,
        }
    }

    fn pick(request: &Request<Body>, embeddings: bool, media_enabled: bool) -> Option<Self> {
        match (request.method(), request.uri().path()) {
            (&Method::GET, "/v1/models") => Some(Self::Models),
            (&Method::POST, "/v1/chat/completions" | "/v1/responses" | "/v1/completions") => {
                Some(Self::Generation)
            }
            (&Method::POST, "/v1/messages") => Some(Self::Messages),
            (&Method::POST, "/v1/embeddings") if embeddings => Some(Self::Embedding),
            (method, path) if media_enabled && Self::is_media_path(method, path) => {
                Some(Self::Media)
            }
            _ => None,
        }
    }

    fn error(self, status: StatusCode, code: &str, message: &str, retry: Option<u64>) -> Response {
        let kind = if self == Self::Messages {
            match status {
                StatusCode::UNAUTHORIZED => "authentication_error",
                StatusCode::NOT_FOUND => "not_found_error",
                StatusCode::TOO_MANY_REQUESTS => "rate_limit_error",
                StatusCode::SERVICE_UNAVAILABLE => "overloaded_error",
                _ if status.is_server_error() => "api_error",
                _ => "invalid_request_error",
            }
        } else if status == StatusCode::UNAUTHORIZED {
            "authentication_error"
        } else if status.is_server_error() {
            "api_error"
        } else {
            "invalid_request_error"
        };
        let body = if self == Self::Messages {
            json!({"type":"error","error":{"type":kind,"message":message}})
        } else {
            json!({"error":{"message":message,"type":kind,"code":code}})
        };
        let mut response = (status, Json(body)).into_response();
        if let Some(retry) = retry {
            response
                .headers_mut()
                .insert(header::RETRY_AFTER, HeaderValue::from(retry));
        }
        response
    }
}

async fn forward_media(
    state: &Arc<Gateway>,
    media: &MediaUpstream,
    request: Request<Body>,
) -> Response {
    let Ok(active) = state.active.clone().try_acquire_owned() else {
        return Route::Media.error(
            StatusCode::TOO_MANY_REQUESTS,
            "rate_limit_exceeded",
            "Too many requests in progress",
            None,
        );
    };
    let (parts, body) = request.into_parts();
    let method = match parts.method {
        Method::GET => reqwest::Method::GET,
        Method::POST => reqwest::Method::POST,
        Method::DELETE => reqwest::Method::DELETE,
        _ => {
            return Route::Media.error(
                StatusCode::METHOD_NOT_ALLOWED,
                "method_not_allowed",
                "Unsupported media HTTP method",
                None,
            );
        }
    };
    let target = format!(
        "{}{}",
        media.origin.trim_end_matches('/'),
        parts
            .uri
            .path_and_query()
            .map_or(parts.uri.path(), |p| p.as_str())
    );
    let mut upstream = state
        .upstream
        .client
        .request(method, target)
        .header(header::ACCEPT_ENCODING, "identity");
    if let Some(token) = &media.bearer {
        upstream = upstream.bearer_auth(token);
    }
    if parts.method == Method::POST {
        let Some(length) = body_length(&parts.headers) else {
            return Route::Media.error(
                StatusCode::BAD_REQUEST,
                "invalid_request",
                "A valid Content-Length is required",
                None,
            );
        };
        if length > MAX_MEDIA_BODY {
            return Route::Media.error(
                StatusCode::PAYLOAD_TOO_LARGE,
                "request_too_large",
                "Request body exceeds 32 MiB",
                None,
            );
        }
        let read = tokio::time::timeout(Duration::from_secs(15), to_bytes(body, length)).await;
        let Ok(Ok(raw_body)) = read else {
            return Route::Media.error(
                StatusCode::BAD_REQUEST,
                "invalid_request",
                "Failed to read media request body",
                None,
            );
        };
        if raw_body.len() != length {
            return Route::Media.error(
                StatusCode::BAD_REQUEST,
                "invalid_request",
                "Request body length mismatch",
                None,
            );
        }
        let content_type = parts
            .headers
            .get(header::CONTENT_TYPE)
            .and_then(|v| v.to_str().ok())
            .unwrap_or("application/json");
        upstream = upstream
            .header(header::CONTENT_TYPE, content_type)
            .body(raw_body);
    }

    let timeout = Duration::from_secs(900);
    let Ok(Ok(proxy)) = tokio::time::timeout(timeout, upstream.send()).await else {
        return Route::Media.error(
            StatusCode::BAD_GATEWAY,
            "media_upstream_unavailable",
            "Media backend is unavailable",
            None,
        );
    };
    let mut headers = HeaderMap::new();
    for name in [
        "content-type",
        "content-encoding",
        "etag",
        "retry-after",
        "cache-control",
        "content-length",
    ] {
        if let Some(value) = proxy.headers().get(name) {
            headers.insert(name, value.clone());
        }
    }
    let status = proxy.status();
    let result =
        futures_util::stream::unfold((proxy, active), move |(mut proxy, active)| async move {
            let value = match tokio::time::timeout(timeout, proxy.chunk()).await {
                Ok(Ok(Some(chunk))) => Ok(chunk),
                Ok(Ok(None)) => return None,
                Ok(Err(error)) => Err(std::io::Error::other(error)),
                Err(error) => Err(std::io::Error::new(std::io::ErrorKind::TimedOut, error)),
            };
            Some((value, (proxy, active)))
        });
    (status, headers, Body::from_stream(result)).into_response()
}

async fn handle(State(state): State<Arc<Gateway>>, request: Request<Body>) -> Response {
    let Some(route) = Route::pick(
        &request,
        state.models.values().any(|&model| model == Kind::Embedding),
        state.media_upstream.is_some(),
    ) else {
        return Route::Models.error(StatusCode::NOT_FOUND, "not_found", "Not found", None);
    };
    let mut authorization = request.headers().get_all(header::AUTHORIZATION).iter();
    if !authorization
        .next()
        .is_some_and(|value| bool::from(state.bearer.ct_eq(value.as_bytes())))
        || authorization.next().is_some()
    {
        return route.error(
            StatusCode::UNAUTHORIZED,
            "invalid_api_key",
            "Invalid API key",
            None,
        );
    }
    if route == Route::Models {
        return Json(json!({"object":"list","data":state.models.keys().map(|model|
            json!({"id":model,"object":"model","created":0,"owned_by":"unsown"})).collect::<Vec<_>>() })).into_response();
    }
    if route == Route::Media
        && let Some(media) = &state.media_upstream
    {
        return forward_media(&state, media, request).await;
    }

    let Some(length) = body_length(request.headers()) else {
        return route.error(
            StatusCode::BAD_REQUEST,
            "invalid_request",
            "A valid Content-Length is required",
            None,
        );
    };
    if length > MAX_BODY {
        return route.error(
            StatusCode::PAYLOAD_TOO_LARGE,
            "request_too_large",
            "Request body exceeds 8 MiB",
            None,
        );
    }
    let Ok(active) = state.active.clone().try_acquire_owned() else {
        return route.error(
            StatusCode::TOO_MANY_REQUESTS,
            "rate_limit_exceeded",
            "Too many requests in progress",
            None,
        );
    };
    let (parts, body) = request.into_parts();
    let read = tokio::time::timeout(Duration::from_secs(15), to_bytes(body, length)).await;
    let Ok(Ok(body)) = read else {
        return route.error(
            StatusCode::BAD_REQUEST,
            "invalid_request",
            "Expected a valid JSON object",
            None,
        );
    };
    let document = serde_json::from_slice::<UniqueJson>(&body);
    let Ok(UniqueJson(Value::Object(mut document))) = document else {
        return route.error(
            StatusCode::BAD_REQUEST,
            "invalid_request",
            "Expected a valid JSON object",
            None,
        );
    };
    if body.len() != length {
        return route.error(
            StatusCode::BAD_REQUEST,
            "invalid_request",
            "Expected a valid JSON object",
            None,
        );
    }
    let kind = if route == Route::Embedding {
        Kind::Embedding
    } else {
        Kind::Generation
    };
    let model = match document.get("model") {
        Some(value) => value.as_str().filter(|name| !name.is_empty()),
        None if kind == Kind::Generation => Some(state.default.as_str()),
        None => None,
    };
    let Some(model) = model else {
        return route.error(
            StatusCode::BAD_REQUEST,
            "invalid_request",
            "A model ID is required",
            None,
        );
    };
    if state.models.get(model) != Some(&kind) {
        return route.error(
            StatusCode::NOT_FOUND,
            "model_not_found",
            "Model is unavailable on this route",
            None,
        );
    }
    let request_timeout = state
        .generation_timeouts
        .get(model)
        .copied()
        .unwrap_or(DEFAULT_REQUEST_TIMEOUT);

    let lease = if kind == Kind::Generation {
        if let Some(admission) = &state.admission
            && let AdmissionDecision::Denied {
                code,
                reason,
                retry_after_s,
            } = admission()
        {
            return route.error(
                StatusCode::SERVICE_UNAVAILABLE,
                code,
                &reason,
                Some(retry_after_s),
            );
        }
        match state.acquire(model) {
            Ok(lease) => Some(lease),
            Err(retry) => {
                return route.error(
                    StatusCode::SERVICE_UNAVAILABLE,
                    "model_activating",
                    "Generation model is temporarily unavailable",
                    Some(retry),
                );
            }
        }
    } else {
        None
    };
    let incoming = if document.contains_key("model") {
        body
    } else {
        document.insert("model".to_owned(), json!(state.default));
        match serde_json::to_vec(&document) {
            Ok(data) => data.into(),
            Err(_) => {
                return route.error(
                    StatusCode::BAD_REQUEST,
                    "invalid_request",
                    "Expected a valid JSON object",
                    None,
                );
            }
        }
    };

    let target = format!(
        "{}{}",
        state.upstream.origin,
        parts
            .uri
            .path_and_query()
            .map_or(parts.uri.path(), |p| p.as_str())
    );
    let mut upstream = state
        .upstream
        .client
        .post(target)
        .header(header::CONTENT_TYPE, "application/json")
        .header(header::ACCEPT_ENCODING, "identity");
    for name in [
        "accept",
        "anthropic-version",
        "anthropic-beta",
        "openai-beta",
    ] {
        if let Some(value) = parts.headers.get(name) {
            upstream = upstream.header(name, value);
        }
    }
    let Ok(Ok(proxy)) = tokio::time::timeout(request_timeout, upstream.body(incoming).send()).await
    else {
        return route.error(
            StatusCode::BAD_GATEWAY,
            "upstream_unavailable",
            "Model backend is unavailable",
            None,
        );
    };
    let mut headers = HeaderMap::new();
    for name in [
        "content-type",
        "content-encoding",
        "retry-after",
        "x-request-id",
        "request-id",
        "content-length",
    ] {
        if let Some(value) = proxy.headers().get(name) {
            headers.insert(name, value.clone());
        }
    }
    let status = proxy.status();
    let result = futures_util::stream::unfold(
        (proxy, lease, active),
        move |(mut proxy, lease, active)| async move {
            let value = match tokio::time::timeout(request_timeout, proxy.chunk()).await {
                Ok(Ok(Some(chunk))) => Ok(chunk),
                Ok(Ok(None)) => return None,
                Ok(Err(error)) => Err(std::io::Error::other(error)),
                Err(error) => Err(std::io::Error::new(std::io::ErrorKind::TimedOut, error)),
            };
            Some((value, (proxy, lease, active)))
        },
    );
    (status, headers, Body::from_stream(result)).into_response()
}

fn body_length(headers: &HeaderMap) -> Option<usize> {
    if headers.contains_key(header::TRANSFER_ENCODING) {
        return None;
    }
    let mut values = headers.get_all(header::CONTENT_LENGTH).iter();
    let value = values.next()?.to_str().ok()?;
    if values.next().is_some()
        || value.is_empty()
        || value.len() > 10
        || !value.bytes().all(|b| b.is_ascii_digit())
    {
        return None;
    }
    value.parse().ok()
}

struct UniqueJson(Value);

impl<'de> Deserialize<'de> for UniqueJson {
    fn deserialize<D: Deserializer<'de>>(input: D) -> std::result::Result<Self, D::Error> {
        struct JsonVisitor;
        impl<'de> Visitor<'de> for JsonVisitor {
            type Value = Value;
            fn expecting(&self, out: &mut fmt::Formatter<'_>) -> fmt::Result {
                out.write_str("JSON with unique object keys")
            }
            fn visit_bool<E: de::Error>(self, value: bool) -> std::result::Result<Value, E> {
                Ok(value.into())
            }
            fn visit_str<E: de::Error>(self, value: &str) -> std::result::Result<Value, E> {
                Ok(value.into())
            }
            fn visit_i64<E: de::Error>(self, value: i64) -> std::result::Result<Value, E> {
                Ok(value.into())
            }
            fn visit_u64<E: de::Error>(self, value: u64) -> std::result::Result<Value, E> {
                Ok(value.into())
            }
            fn visit_f64<E: de::Error>(self, value: f64) -> std::result::Result<Value, E> {
                Number::from_f64(value)
                    .map(Value::Number)
                    .ok_or_else(|| E::custom("non-finite JSON value"))
            }
            fn visit_unit<E: de::Error>(self) -> std::result::Result<Value, E> {
                Ok(Value::Null)
            }
            fn visit_seq<A: SeqAccess<'de>>(
                self,
                mut items: A,
            ) -> std::result::Result<Value, A::Error> {
                let mut result = Vec::new();
                while let Some(UniqueJson(value)) = items.next_element()? {
                    result.push(value);
                }
                Ok(result.into())
            }
            fn visit_map<A: MapAccess<'de>>(
                self,
                mut items: A,
            ) -> std::result::Result<Value, A::Error> {
                let mut result = Map::new();
                while let Some((key, UniqueJson(value))) =
                    items.next_entry::<String, UniqueJson>()?
                {
                    if result.insert(key, value).is_some() {
                        return Err(de::Error::custom("duplicate JSON key"));
                    }
                }
                Ok(result.into())
            }
        }
        input.deserialize_any(JsonVisitor).map(Self)
    }
}
