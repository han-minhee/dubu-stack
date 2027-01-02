use std::sync::Arc;
use std::time::Duration;

use axum::Json;
use axum::Router;
use axum::body::{Body, to_bytes};
use axum::extract::{FromRequest, Multipart, State};
use axum::http::{HeaderMap, HeaderValue, Method, Request, StatusCode, header};
use axum::response::{IntoResponse, Response};
use base64::Engine as _;
use base64::engine::general_purpose::STANDARD as BASE64;
use serde_json::{Value, json};
use subtle::ConstantTimeEq;

use crate::media::audio::{DEFAULT_STT_MODEL, SttRequest, SttResponseFormat};
use crate::media::errors::MediaError;
use crate::media::jobs::validate_job_id;
use crate::media::service::MediaService;

const MAX_BODY_BYTES: usize = 32 * 1024 * 1024;
const BODY_READ_TIMEOUT: Duration = Duration::from_secs(15);

#[derive(Clone)]
pub struct RouterState {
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
    let state = Arc::new(RouterState {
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

async fn handle(State(state): State<Arc<RouterState>>, request: Request<Body>) -> Response {
    handle_with_state(&state.service, state.expected_bearer.as_deref(), request).await
}

fn media_error_response(status: StatusCode, err_type: &str, code: &str, message: &str) -> Response {
    (
        status,
        Json(json!({
            "error": {
                "message": message,
                "type": err_type,
                "code": code,
            }
        })),
    )
        .into_response()
}

async fn read_json_payload(body: Body) -> Result<Value, Response> {
    let bytes = match tokio::time::timeout(BODY_READ_TIMEOUT, to_bytes(body, MAX_BODY_BYTES)).await
    {
        Ok(Ok(bytes)) => bytes,
        Ok(Err(_)) => {
            return Err(media_error_response(
                StatusCode::BAD_REQUEST,
                "invalid_request_error",
                "invalid_body_size",
                "request body exceeds maximum allowed size",
            ));
        }
        Err(_) => {
            return Err(media_error_response(
                StatusCode::REQUEST_TIMEOUT,
                "timeout_error",
                "request_body_timeout",
                "request body read timed out",
            ));
        }
    };
    if bytes.is_empty() {
        return Err(media_error_response(
            StatusCode::BAD_REQUEST,
            "invalid_request_error",
            "invalid_body_size",
            "request body must not be empty",
        ));
    }
    let Ok(payload) = serde_json::from_slice::<Value>(&bytes) else {
        return Err(media_error_response(
            StatusCode::BAD_REQUEST,
            "invalid_request_error",
            "invalid_json",
            "invalid JSON payload",
        ));
    };
    if !payload.is_object() {
        return Err(media_error_response(
            StatusCode::BAD_REQUEST,
            "invalid_request_error",
            "invalid_json",
            "JSON payload must be an object",
        ));
    }
    Ok(payload)
}

fn is_multipart(headers: &HeaderMap) -> bool {
    headers
        .get(header::CONTENT_TYPE)
        .and_then(|v| v.to_str().ok())
        .is_some_and(|ct| ct.to_ascii_lowercase().starts_with("multipart/form-data"))
}

async fn parse_image_edit_payload(
    parts: axum::http::request::Parts,
    body: Body,
) -> Result<Value, Response> {
    if !is_multipart(&parts.headers) {
        return read_json_payload(body).await;
    }
    let mut mp = Multipart::from_request(Request::from_parts(parts, body), &())
        .await
        .map_err(|e| MediaError::bad_request("invalid_multipart", e.to_string()).into_response())?;
    let mut obj = serde_json::Map::new();
    while let Some(field) = mp
        .next_field()
        .await
        .map_err(|e| MediaError::bad_request("invalid_multipart", e.to_string()).into_response())?
    {
        let name = field.name().unwrap_or_default().to_owned();
        if matches!(name.as_str(), "image" | "reference") {
            let fname = field.file_name().unwrap_or("reference.png").to_owned();
            let bytes = field.bytes().await.map_err(|e| {
                MediaError::bad_request("invalid_multipart", e.to_string()).into_response()
            })?;
            obj.insert("reference_b64".into(), json!(BASE64.encode(&bytes)));
            obj.insert("reference_filename".into(), json!(fname));
        } else {
            let txt = field.text().await.map_err(|e| {
                MediaError::bad_request("invalid_multipart", e.to_string()).into_response()
            })?;
            match name.as_str() {
                "seed" | "steps" | "n" => {
                    if let Ok(v) = txt.trim().parse::<u64>() {
                        obj.insert(name, json!(v));
                    }
                }
                "cfg" | "denoise" => {
                    if let Ok(v) = txt.trim().parse::<f64>() {
                        obj.insert(name, json!(v));
                    }
                }
                _ => {
                    obj.insert(name, json!(txt));
                }
            }
        }
    }
    Ok(Value::Object(obj))
}

async fn parse_stt_request(
    parts: axum::http::request::Parts,
    body: Body,
    default_task: &str,
) -> Result<SttRequest, Response> {
    if !is_multipart(&parts.headers) {
        let payload = read_json_payload(body).await?;
        return SttRequest::from_json(&payload, default_task).map_err(IntoResponse::into_response);
    }
    let mut mp = Multipart::from_request(Request::from_parts(parts, body), &())
        .await
        .map_err(|e| MediaError::bad_request("invalid_multipart", e.to_string()).into_response())?;

    let mut audio_bytes: Option<Vec<u8>> = None;
    let mut filename = "audio.wav".to_owned();
    let mut model = DEFAULT_STT_MODEL.to_owned();
    let mut language = "auto".to_owned();
    let mut prompt = String::new();
    let mut response_format = SttResponseFormat::Json;
    let mut temperature = 0.0f64;
    let mut word_timestamps = false;
    let mut transcript_mode = "clean".to_owned();
    let mut task = default_task.to_owned();

    while let Some(field) = mp
        .next_field()
        .await
        .map_err(|e| MediaError::bad_request("invalid_multipart", e.to_string()).into_response())?
    {
        let name = field.name().unwrap_or_default().to_owned();
        if name == "file" {
            if let Some(fname) = field.file_name().filter(|s| !s.is_empty()) {
                filename = fname.to_owned();
            }
            let bytes = field.bytes().await.map_err(|e| {
                MediaError::bad_request("invalid_multipart", e.to_string()).into_response()
            })?;
            audio_bytes = Some(bytes.to_vec());
        } else {
            let txt = field.text().await.map_err(|e| {
                MediaError::bad_request("invalid_multipart", e.to_string()).into_response()
            })?;
            match name.as_str() {
                "model" if !txt.trim().is_empty() => model = txt.trim().to_owned(),
                "language" if !txt.trim().is_empty() => language = txt.trim().to_owned(),
                "prompt" => prompt = txt,
                "response_format" if !txt.trim().is_empty() => {
                    response_format =
                        SttResponseFormat::parse(&txt).map_err(IntoResponse::into_response)?;
                }
                "temperature" => {
                    temperature = txt.trim().parse::<f64>().map_err(|_| {
                        MediaError::bad_request("invalid_temperature", "invalid_temperature")
                            .into_response()
                    })?;
                }
                "timestamp_granularities[]" | "timestamp_granularities" => {
                    if txt.trim() == "word" {
                        word_timestamps = true;
                    }
                }
                "word_timestamps" => {
                    word_timestamps = matches!(txt.trim(), "true" | "1");
                }
                "transcript_mode" if !txt.trim().is_empty() => {
                    transcript_mode = txt.trim().to_owned();
                }
                "task" if !txt.trim().is_empty() => {
                    task = txt.trim().to_owned();
                }
                _ => {}
            }
        }
    }

    let audio_bytes = audio_bytes.ok_or_else(|| {
        MediaError::bad_request("missing_audio", "Multipart 'file' field is required")
            .into_response()
    })?;
    let req = SttRequest {
        model,
        audio_bytes,
        filename,
        language,
        prompt,
        response_format,
        temperature,
        word_timestamps,
        transcript_mode,
        task,
    };
    req.validate().map_err(IntoResponse::into_response)?;
    Ok(req)
}

async fn ledger<T: Send + 'static>(
    service: &Arc<MediaService>,
    op: impl FnOnce(&MediaService) -> Result<T, crate::media::MediaError> + Send + 'static,
) -> Result<T, crate::media::MediaError> {
    let service = service.clone();
    tokio::task::spawn_blocking(move || op(&service))
        .await
        .map_err(|_| {
            crate::media::MediaError::unavailable("ledger_unavailable", "job ledger unavailable")
        })?
}

/// Handle a media HTTP request (usable standalone or mounted directly inside `dubu serve`).
pub async fn handle_with_state(
    service: &Arc<MediaService>,
    expected_bearer: Option<&[u8]>,
    request: Request<Body>,
) -> Response {
    let (parts, body) = request.into_parts();
    let path = parts.uri.path();

    if parts.method == Method::GET && path == "/healthz" {
        let health = service.health().await;
        let ok = health.get("status").and_then(Value::as_str) == Some("ok");
        let status = if ok {
            StatusCode::OK
        } else {
            StatusCode::SERVICE_UNAVAILABLE
        };
        return (status, Json(health)).into_response();
    }

    if !authorized(&parts.headers, expected_bearer) {
        return media_error_response(
            StatusCode::UNAUTHORIZED,
            "authentication_error",
            "unauthorized",
            "invalid or missing API key",
        );
    }

    match (parts.method.clone(), path) {
        (Method::GET, "/v1/models") => (
            StatusCode::OK,
            Json(json!({ "object": "list", "data": service.models_status() })),
        )
            .into_response(),
        (Method::GET, "/v1/media/health") => Json(service.health().await).into_response(),
        (Method::GET, "/v1/media/models") => (
            StatusCode::OK,
            Json(json!({
                "object": "list",
                "comfy_quant_schema_version": 1,
                "supported_comfy_quant_formats": [
                    "int8_tensorwise",
                    "float8_e4m3fn",
                    "svdquant_w4a4"
                ],
                "data": service.models_status(),
            })),
        )
            .into_response(),
        (Method::GET, "/v1/media/workflows") => {
            (StatusCode::OK, Json(service.workflows_status())).into_response()
        }
        (Method::POST, "/v1/media/comfyui/prompt") => {
            let payload = match read_json_payload(body).await {
                Ok(v) => v,
                Err(resp) => return resp,
            };
            match service.submit_comfyui_prompt(payload).await {
                Ok(resp) => (StatusCode::ACCEPTED, Json(resp)).into_response(),
                Err(err) => err.into_response(),
            }
        }
        (Method::GET, "/v1/media/loras") => {
            (StatusCode::OK, Json(service.loras_status())).into_response()
        }
        (Method::GET, "/v1/audio/voices") => {
            (StatusCode::OK, Json(service.voices_status())).into_response()
        }
        (Method::GET, "/v1/media/jobs") => {
            match ledger(service, MediaService::list_media_jobs).await {
                Ok(jobs) => (
                    StatusCode::OK,
                    Json(json!({ "object": "list", "data": jobs })),
                )
                    .into_response(),
                Err(err) => err.into_response(),
            }
        }
        (Method::GET, p) if p.starts_with("/v1/media/jobs/") => {
            let rest = &p["/v1/media/jobs/".len()..];
            if let Some(job_id) = rest.strip_suffix("/artifact") {
                if job_id.is_empty() || job_id.contains('/') {
                    return media_error_response(
                        StatusCode::NOT_FOUND,
                        "invalid_request_error",
                        "not_found",
                        "media job not found",
                    );
                }
                if validate_job_id(job_id).is_err() {
                    return media_error_response(
                        StatusCode::BAD_REQUEST,
                        "invalid_request_error",
                        "invalid_job_id",
                        "invalid media job id",
                    );
                }
                return match ledger(service, {
                    let id = job_id.to_owned();
                    move |svc| svc.get_media_artifact_meta(&id)
                })
                .await
                {
                    Ok((path, len, mime, sha)) => {
                        let file = match tokio::fs::File::open(&path).await {
                            Ok(f) => f,
                            Err(err) => {
                                return MediaError::bad_gateway(
                                    "artifact_read_error",
                                    err.to_string(),
                                )
                                .into_response();
                            }
                        };
                        let stream = futures_util::stream::try_unfold(file, |mut f| async move {
                            use tokio::io::AsyncReadExt;
                            let mut buf = vec![0u8; 64 * 1024];
                            let n = f.read(&mut buf).await?;
                            if n == 0 {
                                Ok::<_, std::io::Error>(None)
                            } else {
                                buf.truncate(n);
                                Ok(Some((axum::body::Bytes::from(buf), f)))
                            }
                        });
                        let mut headers = HeaderMap::new();
                        if let Ok(val) = HeaderValue::from_str(&mime) {
                            headers.insert(header::CONTENT_TYPE, val);
                        }
                        if let Ok(val) = HeaderValue::from_str(&len.to_string()) {
                            headers.insert(header::CONTENT_LENGTH, val);
                        }
                        if !sha.is_empty()
                            && let Ok(val) = HeaderValue::from_str(&format!("\"{sha}\""))
                        {
                            headers.insert(header::ETAG, val);
                        }
                        headers.insert(header::CACHE_CONTROL, HeaderValue::from_static("no-store"));
                        (StatusCode::OK, headers, Body::from_stream(stream)).into_response()
                    }
                    Err(err) => err.into_response(),
                };
            }
            if rest.is_empty() || rest.contains('/') {
                return media_error_response(
                    StatusCode::NOT_FOUND,
                    "invalid_request_error",
                    "not_found",
                    "media job not found",
                );
            }
            if validate_job_id(rest).is_err() {
                return media_error_response(
                    StatusCode::BAD_REQUEST,
                    "invalid_request_error",
                    "invalid_job_id",
                    "invalid media job id",
                );
            }
            match ledger(service, {
                let id = rest.to_owned();
                move |svc| svc.get_media_job(&id)
            })
            .await
            {
                Ok(job) => (StatusCode::OK, Json(job)).into_response(),
                Err(err) => err.into_response(),
            }
        }
        (Method::DELETE, p) if p.starts_with("/v1/media/jobs/") => {
            let job_id = &p["/v1/media/jobs/".len()..];
            if job_id.is_empty() || job_id.contains('/') {
                return media_error_response(
                    StatusCode::NOT_FOUND,
                    "invalid_request_error",
                    "not_found",
                    "media job not found",
                );
            }
            if validate_job_id(job_id).is_err() {
                return media_error_response(
                    StatusCode::BAD_REQUEST,
                    "invalid_request_error",
                    "invalid_job_id",
                    "invalid media job id",
                );
            }
            match ledger(service, {
                let id = job_id.to_owned();
                move |svc| svc.cancel_media_job(&id)
            })
            .await
            {
                Ok(job) => (StatusCode::OK, Json(job)).into_response(),
                Err(err) => err.into_response(),
            }
        }
        (Method::POST, "/v1/images/generations") => {
            let payload = match read_json_payload(body).await {
                Ok(v) => v,
                Err(resp) => return resp,
            };
            match service.generate(payload).await {
                Ok(resp) => (StatusCode::OK, Json(resp)).into_response(),
                Err(err) => err.into_response(),
            }
        }
        (Method::POST, "/v1/images/edits") => {
            let payload = match parse_image_edit_payload(parts, body).await {
                Ok(v) => v,
                Err(resp) => return resp,
            };
            match service.edit_image(payload).await {
                Ok(resp) => (StatusCode::OK, Json(resp)).into_response(),
                Err(err) => err.into_response(),
            }
        }
        (Method::POST, "/v1/3d/generations") => {
            let payload = match read_json_payload(body).await {
                Ok(v) => v,
                Err(resp) => return resp,
            };
            match service.generate_3d(payload).await {
                Ok(resp) => (StatusCode::OK, Json(resp)).into_response(),
                Err(err) => err.into_response(),
            }
        }
        (Method::POST, "/v1/videos/generations") => {
            let mut payload = match read_json_payload(body).await {
                Ok(v) => v,
                Err(resp) => return resp,
            };
            if let Some(obj) = payload.as_object_mut()
                && obj
                    .get("model")
                    .and_then(Value::as_str)
                    .is_none_or(str::is_empty)
            {
                obj.insert("model".into(), json!("ltx-2.5-distilled"));
            }
            match ledger(service, move |svc| svc.submit_media_job(payload)).await {
                Ok((job, created)) => {
                    let status = if created {
                        StatusCode::ACCEPTED
                    } else {
                        StatusCode::OK
                    };
                    let mut val = serde_json::to_value(&job).unwrap_or_else(|_| json!({}));
                    if let Some(obj) = val.as_object_mut() {
                        obj.insert(
                            "poll_url".into(),
                            json!(format!("/v1/media/jobs/{}", job.job_id)),
                        );
                        obj.insert(
                            "artifact_url".into(),
                            json!(format!("/v1/media/jobs/{}/artifact", job.job_id)),
                        );
                    }
                    (status, Json(val)).into_response()
                }
                Err(err) => err.into_response(),
            }
        }
        (Method::POST, "/v1/media/jobs") => {
            let payload = match read_json_payload(body).await {
                Ok(v) => v,
                Err(resp) => return resp,
            };
            match ledger(service, move |svc| svc.submit_media_job(payload)).await {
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
        (Method::POST, "/v1/audio/speech") => {
            let payload = match read_json_payload(body).await {
                Ok(v) => v,
                Err(resp) => return resp,
            };
            match service.synthesize_speech(payload).await {
                Ok((raw, mime, sha, model)) => {
                    let mut headers = HeaderMap::new();
                    if let Ok(val) = HeaderValue::from_str(&mime) {
                        headers.insert(header::CONTENT_TYPE, val);
                    }
                    if let Ok(val) = HeaderValue::from_str(&format!("\"{sha}\"")) {
                        headers.insert(header::ETAG, val);
                    }
                    if let Ok(val) = HeaderValue::from_str(&model) {
                        headers.insert("x-dubu-model", val);
                    }
                    headers.insert(header::CACHE_CONTROL, HeaderValue::from_static("no-store"));
                    (StatusCode::OK, headers, raw).into_response()
                }
                Err(err) => err.into_response(),
            }
        }
        (Method::POST, "/v1/audio/music") => {
            let payload = match read_json_payload(body).await {
                Ok(v) => v,
                Err(resp) => return resp,
            };
            match service.synthesize_music(payload).await {
                Ok((raw, mime, sha, model)) => {
                    let mut headers = HeaderMap::new();
                    if let Ok(val) = HeaderValue::from_str(&mime) {
                        headers.insert(header::CONTENT_TYPE, val);
                    }
                    if let Ok(val) = HeaderValue::from_str(&format!("\"{sha}\"")) {
                        headers.insert(header::ETAG, val);
                    }
                    if let Ok(val) = HeaderValue::from_str(&model) {
                        headers.insert("x-dubu-model", val);
                    }
                    headers.insert(header::CACHE_CONTROL, HeaderValue::from_static("no-store"));
                    (StatusCode::OK, headers, raw).into_response()
                }
                Err(err) => err.into_response(),
            }
        }
        (Method::POST, "/v1/audio/transcriptions") => {
            let req = match parse_stt_request(parts, body, "transcribe").await {
                Ok(r) => r,
                Err(resp) => return resp,
            };
            match service.transcribe_audio(req).await {
                Ok((raw, content_type)) => {
                    let mut headers = HeaderMap::new();
                    headers.insert(header::CONTENT_TYPE, HeaderValue::from_static(content_type));
                    headers.insert(header::CACHE_CONTROL, HeaderValue::from_static("no-store"));
                    (StatusCode::OK, headers, raw).into_response()
                }
                Err(err) => err.into_response(),
            }
        }
        (Method::POST, "/v1/audio/translations") => {
            let req = match parse_stt_request(parts, body, "translate").await {
                Ok(r) => r,
                Err(resp) => return resp,
            };
            match service.transcribe_audio(req).await {
                Ok((raw, content_type)) => {
                    let mut headers = HeaderMap::new();
                    headers.insert(header::CONTENT_TYPE, HeaderValue::from_static(content_type));
                    headers.insert(header::CACHE_CONTROL, HeaderValue::from_static("no-store"));
                    (StatusCode::OK, headers, raw).into_response()
                }
                Err(err) => err.into_response(),
            }
        }
        _ => media_error_response(
            StatusCode::NOT_FOUND,
            "invalid_request_error",
            "not_found",
            "media route not found",
        ),
    }
}
