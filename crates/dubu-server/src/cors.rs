//! Configurable CORS middleware with loopback development defaults.

use std::sync::Arc;

use axum::extract::{Request, State};
use axum::http::{HeaderValue, Method, StatusCode, header};
use axum::middleware::Next;
use axum::response::{IntoResponse, Response};

use crate::auth::is_loopback_host;
use crate::state::ServerState;

const ALLOW_METHODS: &str = "GET, POST, PUT, DELETE, OPTIONS, HEAD";
const ALLOW_HEADERS: &str = "authorization, content-type, x-api-key, anthropic-version, anthropic-beta, x-request-id, x-dubu-discovery, openai-beta";
const EXPOSE_HEADERS: &str = "x-request-id, server-timing, retry-after, etag, x-dubu-model";
const MAX_AGE: &str = "86400";

/// Extract the host portion of an HTTP/HTTPS `Origin` URL.
fn origin_host(origin: &str) -> Option<&str> {
    let rest = origin
        .strip_prefix("http://")
        .or_else(|| origin.strip_prefix("https://"))?;
    if rest.contains('/') || rest.contains('?') || rest.contains('#') || rest.contains('@') {
        return None;
    }
    if let Some(after_bracket) = rest.strip_prefix('[') {
        let end = after_bracket.find(']')?;
        let trailing = &after_bracket[end + 1..];
        if !trailing.is_empty()
            && !trailing
                .strip_prefix(':')
                .is_some_and(|p| !p.is_empty() && p.bytes().all(|b| b.is_ascii_digit()))
        {
            return None;
        }
        return Some(&rest[..end + 2]);
    }
    let (host, port) = match rest.rsplit_once(':') {
        Some((h, p)) => (h, Some(p)),
        None => (rest, None),
    };
    if host.is_empty() {
        return None;
    }
    if let Some(p) = port
        && (p.is_empty() || !p.bytes().all(|b| b.is_ascii_digit()))
    {
        return None;
    }
    Some(host)
}

/// Resolve the `Access-Control-Allow-Origin` header value for `origin`.
///
/// - When `configured` is empty, allows loopback dev origins (`localhost`, `127.0.0.1`, `[::1]`).
/// - When `configured` contains `"*"`, returns `"*"` (wildcard without credentials).
/// - Otherwise returns the echoed `origin` on case-insensitive match.
pub(crate) fn resolve_allow_origin(origin: &str, configured: &[String]) -> Option<HeaderValue> {
    let trimmed = origin.trim();
    if trimmed.is_empty() {
        return None;
    }
    if configured.is_empty() {
        let host = origin_host(trimmed)?;
        if is_loopback_host(host) {
            return HeaderValue::from_str(trimmed).ok();
        }
        return None;
    }
    if configured.iter().any(|o| o.trim() == "*") {
        return Some(HeaderValue::from_static("*"));
    }
    let req_norm = trimmed.trim_end_matches('/');
    if configured.iter().any(|o| {
        o.trim()
            .trim_end_matches('/')
            .eq_ignore_ascii_case(req_norm)
    }) {
        return HeaderValue::from_str(trimmed).ok();
    }
    None
}

fn append_cors_headers(headers: &mut axum::http::HeaderMap, allow_origin: HeaderValue) {
    headers.insert(header::ACCESS_CONTROL_ALLOW_ORIGIN, allow_origin);
    headers.insert(
        header::ACCESS_CONTROL_ALLOW_METHODS,
        HeaderValue::from_static(ALLOW_METHODS),
    );
    headers.insert(
        header::ACCESS_CONTROL_ALLOW_HEADERS,
        HeaderValue::from_static(ALLOW_HEADERS),
    );
    headers.insert(
        header::ACCESS_CONTROL_EXPOSE_HEADERS,
        HeaderValue::from_static(EXPOSE_HEADERS),
    );
    headers.insert(
        header::ACCESS_CONTROL_MAX_AGE,
        HeaderValue::from_static(MAX_AGE),
    );
    headers.append(header::VARY, HeaderValue::from_static("origin"));
}

/// Apply CORS headers and answer preflight `OPTIONS` requests without bypassing auth on API routes.
pub(crate) async fn cors_middleware(
    State(state): State<Arc<ServerState>>,
    req: Request,
    next: Next,
) -> Response {
    let allow_origin = req
        .headers()
        .get(header::ORIGIN)
        .and_then(|v| v.to_str().ok())
        .and_then(|origin| resolve_allow_origin(origin, &state.server_cfg.cors_origins));

    if req.method() == Method::OPTIONS {
        let mut resp = StatusCode::NO_CONTENT.into_response();
        if let Some(val) = allow_origin {
            append_cors_headers(resp.headers_mut(), val);
        } else {
            resp.headers_mut()
                .append(header::VARY, HeaderValue::from_static("origin"));
        }
        return resp;
    }

    let mut resp = next.run(req).await;
    if let Some(val) = allow_origin {
        append_cors_headers(resp.headers_mut(), val);
    }
    resp
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn loopback_defaults_and_explicit_allowlist() {
        assert_eq!(
            resolve_allow_origin("http://localhost:3000", &[])
                .and_then(|v| v.to_str().ok().map(str::to_owned)),
            Some("http://localhost:3000".to_owned())
        );
        assert_eq!(
            resolve_allow_origin("http://127.0.0.1:8080", &[])
                .and_then(|v| v.to_str().ok().map(str::to_owned)),
            Some("http://127.0.0.1:8080".to_owned())
        );
        assert_eq!(
            resolve_allow_origin("http://[::1]:5173", &[])
                .and_then(|v| v.to_str().ok().map(str::to_owned)),
            Some("http://[::1]:5173".to_owned())
        );
        assert!(resolve_allow_origin("https://evil.example", &[]).is_none());
        assert!(resolve_allow_origin("http://localhost.evil.example", &[]).is_none());

        let wild = vec!["*".to_owned()];
        assert_eq!(
            resolve_allow_origin("https://app.example", &wild)
                .and_then(|v| v.to_str().ok().map(str::to_owned)),
            Some("*".to_owned())
        );

        let explicit = vec!["https://studio.example.com".to_owned()];
        assert_eq!(
            resolve_allow_origin("https://STUDIO.example.com/", &explicit)
                .and_then(|v| v.to_str().ok().map(str::to_owned)),
            Some("https://STUDIO.example.com/".to_owned())
        );
        assert!(resolve_allow_origin("http://localhost:3000", &explicit).is_none());
    }
}
