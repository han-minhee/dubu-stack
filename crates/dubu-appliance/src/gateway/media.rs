use std::sync::Arc;
use std::time::Duration;

use axum::body::{Body, to_bytes};
use axum::http::{HeaderMap, Method, Request, StatusCode, header};
use axum::response::{IntoResponse, Response};

use super::{
    Gateway, MediaUpstream,
    routes::{Route, body_length},
};

const MAX_MEDIA_BODY: usize = 32 * 1024 * 1024;

pub(super) async fn forward_media(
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
        "x-dubu-model",
        "x-dubu-sample-rate",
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
