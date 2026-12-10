use std::fmt;
use std::sync::Arc;
use std::time::{Duration, Instant};

use axum::Json;
use axum::body::{Body, to_bytes};
use axum::extract::ws::{Message as AxumWsMsg, WebSocket, WebSocketUpgrade};
use axum::extract::{FromRequestParts, State};
use axum::http::{HeaderMap, HeaderValue, Method, Request, StatusCode, header};
use axum::response::{IntoResponse, Response};
use futures_util::{SinkExt, StreamExt};
use serde::de::{self, Deserialize, Deserializer, MapAccess, SeqAccess, Visitor};
use serde_json::{Map, Number, Value, json};
use subtle::ConstantTimeEq;
use tokio_tungstenite::tungstenite::Message as TungWsMsg;

use super::{DEFAULT_REQUEST_TIMEOUT, Gateway, media::forward_media};
use crate::admission::AdmissionDecision;
use crate::catalog::Kind;

const MAX_BODY: usize = 8 * 1024 * 1024;

#[derive(Clone, Copy, PartialEq, Eq)]
pub(super) enum Route {
    Models,
    Generation,
    Messages,
    Embedding,
    Media,
    Realtime,
}

impl Route {
    fn is_media_path(method: &Method, path: &str) -> bool {
        match (method, path) {
            (
                &Method::POST,
                "/v1/images/generations"
                | "/v1/images/edits"
                | "/v1/videos/generations"
                | "/v1/media/jobs"
                | "/v1/audio/speech"
                | "/v1/audio/transcriptions"
                | "/v1/audio/translations",
            ) => true,
            (&Method::GET, "/v1/loras" | "/v1/media/jobs" | "/v1/audio/voices") => true,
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
            (&Method::GET, "/v1/realtime") => Some(Self::Realtime),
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

    pub(super) fn error(
        self,
        status: StatusCode,
        code: &str,
        message: &str,
        retry: Option<u64>,
    ) -> Response {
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

fn authorized_request(route: Route, headers: &HeaderMap, bearer: &[u8]) -> bool {
    let mut authorization = headers.get_all(header::AUTHORIZATION).iter();
    if authorization
        .next()
        .is_some_and(|value| bool::from(bearer.ct_eq(value.as_bytes())))
        && authorization.next().is_none()
    {
        return true;
    }
    if route == Route::Realtime
        && let Some(raw_key) = bearer.strip_prefix(b"Bearer ")
    {
        for proto_hdr in headers.get_all("sec-websocket-protocol") {
            if let Ok(s) = proto_hdr.to_str() {
                for item in s.split(',').map(str::trim) {
                    if let Some(tok) = item.strip_prefix("openai-insecure-api-key.")
                        && bool::from(raw_key.ct_eq(tok.as_bytes()))
                    {
                        return true;
                    }
                }
            }
        }
    }
    false
}

fn query_param<'a>(query: &'a str, key: &str) -> Option<&'a str> {
    query.split('&').find_map(|pair| {
        let (k, v) = pair.split_once('=')?;
        (k == key && !v.is_empty()).then_some(v)
    })
}

fn ws_upstream_url(origin: &str, path_and_query: &str) -> String {
    let base = if let Some(rest) = origin.strip_prefix("https://") {
        format!("wss://{rest}")
    } else if let Some(rest) = origin.strip_prefix("http://") {
        format!("ws://{rest}")
    } else {
        origin.to_owned()
    };
    format!("{}{path_and_query}", base.trim_end_matches('/'))
}

async fn handle_realtime_proxy(state: Arc<Gateway>, request: Request<Body>) -> Response {
    let (mut parts, _body) = request.into_parts();
    let Ok(active) = state.active.clone().try_acquire_owned() else {
        return Route::Realtime.error(
            StatusCode::TOO_MANY_REQUESTS,
            "rate_limit_exceeded",
            "Too many requests in progress",
            None,
        );
    };
    if let Some(admission) = &state.admission
        && let AdmissionDecision::Denied {
            code,
            reason,
            retry_after_s,
        } = admission()
    {
        return Route::Realtime.error(
            StatusCode::SERVICE_UNAVAILABLE,
            code,
            &reason,
            Some(retry_after_s),
        );
    }
    let query = parts.uri.query().unwrap_or_default();
    let model = query_param(query, "model")
        .or(state.live_model.as_deref())
        .unwrap_or(state.default.as_str())
        .to_owned();
    if state.models.get(&model) != Some(&Kind::Generation) {
        return Route::Realtime.error(
            StatusCode::NOT_FOUND,
            "model_not_found",
            "Model is unavailable on this route",
            None,
        );
    }
    let lease = match state.acquire(&model) {
        Ok(lease) => lease,
        Err(retry) => {
            return Route::Realtime.error(
                StatusCode::SERVICE_UNAVAILABLE,
                "model_activating",
                "Live model is temporarily unavailable",
                Some(retry),
            );
        }
    };
    let Ok(ws) = WebSocketUpgrade::from_request_parts(&mut parts, &()).await else {
        return Route::Realtime.error(
            StatusCode::BAD_REQUEST,
            "invalid_websocket",
            "Expected WebSocket upgrade request",
            None,
        );
    };
    let path_and_query = parts
        .uri
        .path_and_query()
        .map_or(parts.uri.path(), |p| p.as_str())
        .to_owned();
    let upstream_ws_url = ws_upstream_url(&state.upstream.origin, &path_and_query);
    ws.protocols(["realtime"])
        .on_upgrade(move |client_ws| async move {
            let _lease = lease;
            let _active = active;
            proxy_realtime_ws(client_ws, &upstream_ws_url).await;
        })
}

async fn proxy_realtime_ws(client_ws: WebSocket, upstream_ws_url: &str) {
    let Ok((upstream_ws, _)) = tokio_tungstenite::connect_async(upstream_ws_url).await else {
        return;
    };
    let (mut c_tx, mut c_rx) = client_ws.split();
    let (mut u_tx, mut u_rx) = upstream_ws.split();

    let client_to_upstream = async {
        while let Some(Ok(msg)) = c_rx.next().await {
            let mapped = match msg {
                AxumWsMsg::Text(t) => TungWsMsg::Text(t.to_string().into()),
                AxumWsMsg::Binary(b) => TungWsMsg::Binary(b),
                AxumWsMsg::Ping(p) => TungWsMsg::Ping(p),
                AxumWsMsg::Pong(p) => TungWsMsg::Pong(p),
                AxumWsMsg::Close(_) => {
                    let _ = u_tx.send(TungWsMsg::Close(None)).await;
                    break;
                }
            };
            if u_tx.send(mapped).await.is_err() {
                break;
            }
        }
    };

    let upstream_to_client = async {
        while let Some(Ok(msg)) = u_rx.next().await {
            let mapped = match msg {
                TungWsMsg::Text(t) => AxumWsMsg::Text(t.to_string().into()),
                TungWsMsg::Binary(b) => AxumWsMsg::Binary(b),
                TungWsMsg::Ping(p) => AxumWsMsg::Ping(p),
                TungWsMsg::Pong(p) => AxumWsMsg::Pong(p),
                TungWsMsg::Close(_) => {
                    let _ = c_tx.send(AxumWsMsg::Close(None)).await;
                    break;
                }
                TungWsMsg::Frame(_) => continue,
            };
            if c_tx.send(mapped).await.is_err() {
                break;
            }
        }
    };

    tokio::select! {
        _ = client_to_upstream => {}
        _ = upstream_to_client => {}
    }
}

pub(super) async fn handle(State(state): State<Arc<Gateway>>, request: Request<Body>) -> Response {
    let media_enabled = state.media_service.is_some() || state.media_upstream.is_some();
    let Some(route) = Route::pick(
        &request,
        state.models.values().any(|&model| model == Kind::Embedding),
        media_enabled,
    ) else {
        return Route::Models.error(StatusCode::NOT_FOUND, "not_found", "Not found", None);
    };
    if !authorized_request(route, request.headers(), &state.bearer) {
        return route.error(
            StatusCode::UNAUTHORIZED,
            "invalid_api_key",
            "Invalid API key",
            None,
        );
    }
    if route == Route::Realtime {
        return handle_realtime_proxy(state, request).await;
    }
    if route == Route::Models {
        return Json(json!({"object":"list","data":state.models.keys().map(|model|
            json!({"id":model,"object":"model","created":0,"owned_by":"dubu"})).collect::<Vec<_>>() })).into_response();
    }
    if route == Route::Media {
        let Ok(_active) = state.active.clone().try_acquire_owned() else {
            return route.error(
                StatusCode::TOO_MANY_REQUESTS,
                "rate_limit_exceeded",
                "Too many requests in progress",
                None,
            );
        };
        if let Some(media_svc) = &state.media_service {
            return dubu_media::handle_with_state(media_svc, None, request).await;
        }
        if let Some(media) = &state.media_upstream {
            return forward_media(&state, media, request).await;
        }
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
    let max_stream_deadline = Instant::now()
        + request_timeout
            .saturating_mul(20)
            .max(Duration::from_secs(300));
    let result = futures_util::stream::unfold(
        (proxy, lease, active),
        move |(mut proxy, lease, active)| async move {
            let remaining = max_stream_deadline.saturating_duration_since(Instant::now());
            if remaining.is_zero() {
                return Some((
                    Err(std::io::Error::new(
                        std::io::ErrorKind::TimedOut,
                        "upstream stream lifetime exceeded",
                    )),
                    (proxy, lease, active),
                ));
            }
            let chunk_timeout = request_timeout.min(remaining);
            let value = match tokio::time::timeout(chunk_timeout, proxy.chunk()).await {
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

pub(super) fn body_length(headers: &HeaderMap) -> Option<usize> {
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
