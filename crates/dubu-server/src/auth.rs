use std::net::{IpAddr, SocketAddr};
use std::path::Path;
use std::sync::Arc;

use anyhow::{Context, Result, ensure};
use axum::extract::{ConnectInfo, Request, State};
use axum::http::{HeaderMap, StatusCode, header};
use axum::middleware::Next;
use axum::response::{IntoResponse, Response};
use subtle::ConstantTimeEq;

use crate::error::{anthropic_error, openai_error};
use crate::state::ServerState;

pub fn read_secret_file(path: &Path) -> Result<String> {
    let raw = std::fs::read_to_string(path)
        .with_context(|| format!("read key file {}", path.display()))?;
    let trimmed = raw.trim().to_owned();
    ensure!(!trimmed.is_empty(), "key file {} is empty", path.display());
    Ok(trimmed)
}

pub fn is_loopback_host(host: &str) -> bool {
    let trimmed = host.trim();
    if trimmed.eq_ignore_ascii_case("localhost") {
        return true;
    }
    trimmed
        .trim_start_matches('[')
        .trim_end_matches(']')
        .parse::<IpAddr>()
        .is_ok_and(|ip| ip.is_loopback())
}

pub(crate) fn bearer_matches(headers: &HeaderMap, expected_bearer: &[u8]) -> bool {
    let mut values = headers.get_all(header::AUTHORIZATION).iter();
    let Some(first) = values.next() else {
        return false;
    };
    values.next().is_none() && bool::from(expected_bearer.ct_eq(first.as_bytes()))
}

pub(crate) fn anthropic_key_matches(headers: &HeaderMap, expected_raw_key: &[u8]) -> bool {
    let mut values = headers.get_all("x-api-key").iter();
    let Some(first) = values.next() else {
        return false;
    };
    values.next().is_none() && bool::from(expected_raw_key.ct_eq(first.as_bytes()))
}

fn realtime_subprotocol_matches(headers: &HeaderMap, expected_raw_key: &[u8]) -> bool {
    for value in headers.get_all("sec-websocket-protocol") {
        let Ok(text) = value.to_str() else {
            continue;
        };
        for item in text.split(',').map(str::trim) {
            if let Some(candidate) = item.strip_prefix("openai-insecure-api-key.")
                && bool::from(expected_raw_key.ct_eq(candidate.as_bytes()))
            {
                return true;
            }
        }
    }
    false
}

pub(crate) async fn api_auth_middleware(
    State(state): State<Arc<ServerState>>,
    req: Request,
    next: Next,
) -> Response {
    let Some(expected) = state.api_key.as_deref() else {
        if state.server_cfg.api_key_file.is_some() {
            return StatusCode::SERVICE_UNAVAILABLE.into_response();
        }
        return next.run(req).await;
    };
    let expected_bearer = format!("Bearer {expected}");
    let headers = req.headers();
    let path = req.uri().path();
    let is_anthropic = path == "/v1/messages" || path.starts_with("/v1/messages/");
    let ok = bearer_matches(headers, expected_bearer.as_bytes())
        || (is_anthropic && anthropic_key_matches(headers, expected.as_bytes()))
        || (path == "/v1/realtime" && realtime_subprotocol_matches(headers, expected.as_bytes()));
    if ok {
        return next.run(req).await;
    }
    if is_anthropic {
        anthropic_error(
            StatusCode::UNAUTHORIZED,
            "authentication_error",
            "invalid or missing API key",
        )
    } else {
        openai_error(
            StatusCode::UNAUTHORIZED,
            "authentication_error",
            "unauthorized",
            "invalid or missing API key",
        )
    }
}

pub(crate) async fn admin_auth_middleware(
    State(state): State<Arc<ServerState>>,
    req: Request,
    next: Next,
) -> Response {
    if let Some(expected) = state.admin_key.as_deref() {
        let expected_bearer = format!("Bearer {expected}");
        if !bearer_matches(req.headers(), expected_bearer.as_bytes()) {
            return openai_error(
                StatusCode::UNAUTHORIZED,
                "authentication_error",
                "unauthorized",
                "invalid or missing admin key",
            );
        }
        return next.run(req).await;
    }
    if state.server_cfg.admin_key_file.is_some() {
        return StatusCode::SERVICE_UNAVAILABLE.into_response();
    }
    // Without an explicit admin key, only loopback peers may access /admin/v1/*.
    // Missing peer information cannot establish local access.
    let is_loopback = req
        .extensions()
        .get::<ConnectInfo<SocketAddr>>()
        .is_some_and(|info| info.0.ip().is_loopback());
    if !is_loopback {
        return openai_error(
            StatusCode::FORBIDDEN,
            "permission_error",
            "admin_loopback_only",
            "admin endpoints are restricted to loopback unless server.admin_key_file is configured",
        );
    }
    next.run(req).await
}
