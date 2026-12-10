use std::sync::Arc;
use std::time::Duration;

use axum::Json;
use axum::Router;
use axum::body::{Body, to_bytes};
use axum::extract::State;
use axum::http::{HeaderMap, HeaderValue, Method, Request, StatusCode, header};
use axum::response::{IntoResponse, Response};
use serde_json::{Value, json};
use subtle::ConstantTimeEq;

use crate::jobs::validate_job_id;
use crate::service::MediaService;

const MAX_BODY_BYTES: usize = 32 * 1024 * 1024;
const BODY_READ_TIMEOUT: Duration = Duration::from_secs(15);

#[derive(Clone)]
pub struct MediaRouterState {
    pub service: Arc<MediaService>,
    pub expected_bearer: Option<Vec<u8>>,
}

pub fn build_router(
    service: Arc<MediaService>,
    bearer_token: Option<&str>,
    allow_unauthenticated_loopback: bool,
    host: &str,
) -> anyhow::Result<Router> {
    let expected_bearer = match bearer_token {
        Some(tok) if !tok.is_empty() => Some(format!("Bearer {tok}").into_bytes()),
        _ => {
            anyhow::ensure!(
                allow_unauthenticated_loopback && matches!(host, "127.0.0.1" | "localhost" | "::1"),
                "Media gateway requires a bearer token unless allow_unauthenticated_loopback=true on loopback"
            );
            None
        }
    };
    let state = Arc::new(MediaRouterState {
        service,
        expected_bearer,
    });
    Ok(Router::new().fallback(handle).with_state(state))
}

fn authorized(headers: &HeaderMap, expected_bearer: Option<&[u8]>) -> bool {
    let Some(expected) = expected_bearer else {
        return true;
    };
    let mut auth = headers.get_all(header::AUTHORIZATION).iter();
    auth.next()
        .is_some_and(|v| bool::from(expected.ct_eq(v.as_bytes())))
        && auth.next().is_none()
}

fn norm_path(path: &str) -> &str {
    path.strip_prefix("/v1").unwrap_or(path)
}

async fn handle(State(state): State<Arc<MediaRouterState>>, request: Request<Body>) -> Response {
    handle_with_state(&state.service, state.expected_bearer.as_deref(), request).await
}

/// Handle a media HTTP request (usable standalone or mounted directly inside `dubu-appliance`).
pub async fn handle_with_state(
    service: &Arc<MediaService>,
    expected_bearer: Option<&[u8]>,
    request: Request<Body>,
) -> Response {
    let (parts, body) = request.into_parts();
    let path = norm_path(parts.uri.path());

    if parts.method == Method::GET && path == "/health" {
        let health = service.health().await;
        let ok = health
            .get("comfy_reachable")
            .and_then(Value::as_bool)
            .unwrap_or(false);
        let status = if ok {
            StatusCode::OK
        } else {
            StatusCode::SERVICE_UNAVAILABLE
        };
        return (status, Json(health)).into_response();
    }

    if !authorized(&parts.headers, expected_bearer) {
        return (
            StatusCode::UNAUTHORIZED,
            Json(json!({ "error": "unauthorized" })),
        )
            .into_response();
    }

    match (parts.method.clone(), path) {
        (Method::GET, "/models") => (
            StatusCode::OK,
            Json(json!({ "object": "list", "data": service.models_status() })),
        )
            .into_response(),
        (Method::GET, "/loras") => (StatusCode::OK, Json(service.loras_status())).into_response(),
        (Method::GET, "/media/jobs") => match service.list_media_jobs() {
            Ok(jobs) => (
                StatusCode::OK,
                Json(json!({ "object": "list", "data": jobs })),
            )
                .into_response(),
            Err(err) => err.into_response(),
        },
        (Method::GET, p) if p.starts_with("/media/jobs/") => {
            let rest = &p["/media/jobs/".len()..];
            if let Some(job_id) = rest.strip_suffix("/artifact") {
                if job_id.is_empty() || job_id.contains('/') {
                    return (StatusCode::NOT_FOUND, Json(json!({ "error": "not_found" })))
                        .into_response();
                }
                if validate_job_id(job_id).is_err() {
                    return (
                        StatusCode::BAD_REQUEST,
                        Json(json!({ "error": "invalid_job_id" })),
                    )
                        .into_response();
                }
                return match service.get_media_artifact(job_id) {
                    Ok((raw, mime, sha)) => {
                        let mut headers = HeaderMap::new();
                        if let Ok(val) = HeaderValue::from_str(&mime) {
                            headers.insert(header::CONTENT_TYPE, val);
                        }
                        if !sha.is_empty()
                            && let Ok(val) = HeaderValue::from_str(&format!("\"{sha}\""))
                        {
                            headers.insert(header::ETAG, val);
                        }
                        headers.insert(header::CACHE_CONTROL, HeaderValue::from_static("no-store"));
                        (StatusCode::OK, headers, raw).into_response()
                    }
                    Err(err) => err.into_response(),
                };
            }
            if rest.is_empty() || rest.contains('/') {
                return (StatusCode::NOT_FOUND, Json(json!({ "error": "not_found" })))
                    .into_response();
            }
            if validate_job_id(rest).is_err() {
                return (
                    StatusCode::BAD_REQUEST,
                    Json(json!({ "error": "invalid_job_id" })),
                )
                    .into_response();
            }
            match service.get_media_job(rest) {
                Ok(job) => (StatusCode::OK, Json(job)).into_response(),
                Err(err) => err.into_response(),
            }
        }
        (Method::DELETE, p) if p.starts_with("/media/jobs/") => {
            let job_id = &p["/media/jobs/".len()..];
            if job_id.is_empty() || job_id.contains('/') {
                return (StatusCode::NOT_FOUND, Json(json!({ "error": "not_found" })))
                    .into_response();
            }
            if validate_job_id(job_id).is_err() {
                return (
                    StatusCode::BAD_REQUEST,
                    Json(json!({ "error": "invalid_job_id" })),
                )
                    .into_response();
            }
            match service.cancel_media_job(job_id) {
                Ok(job) => (StatusCode::OK, Json(job)).into_response(),
                Err(err) => err.into_response(),
            }
        }
        (Method::POST, "/images/generations" | "/media/jobs") => {
            let bytes =
                match tokio::time::timeout(BODY_READ_TIMEOUT, to_bytes(body, MAX_BODY_BYTES)).await
                {
                    Ok(Ok(bytes)) => bytes,
                    Ok(Err(_)) => {
                        return (
                            StatusCode::BAD_REQUEST,
                            Json(json!({ "error": "invalid_body_size" })),
                        )
                            .into_response();
                    }
                    Err(_) => {
                        return (
                            StatusCode::REQUEST_TIMEOUT,
                            Json(json!({ "error": "request_body_timeout" })),
                        )
                            .into_response();
                    }
                };
            if bytes.is_empty() {
                return (
                    StatusCode::BAD_REQUEST,
                    Json(json!({ "error": "invalid_body_size" })),
                )
                    .into_response();
            }
            let Ok(payload) = serde_json::from_slice::<Value>(&bytes) else {
                return (
                    StatusCode::BAD_REQUEST,
                    Json(json!({ "error": "invalid_json" })),
                )
                    .into_response();
            };
            if !payload.is_object() {
                return (
                    StatusCode::BAD_REQUEST,
                    Json(json!({ "error": "invalid_json" })),
                )
                    .into_response();
            }
            if path == "/images/generations" {
                match service.generate(payload).await {
                    Ok(resp) => (StatusCode::OK, Json(resp)).into_response(),
                    Err(err) => err.into_response(),
                }
            } else {
                match service.submit_media_job(payload) {
                    Ok((job, created)) => {
                        let status = if created {
                            StatusCode::ACCEPTED
                        } else {
                            StatusCode::OK
                        };
                        (status, Json(job)).into_response()
                    }
                    Err(err) => err.into_response(),
                }
            }
        }
        _ => (StatusCode::NOT_FOUND, Json(json!({ "error": "not_found" }))).into_response(),
    }
}
