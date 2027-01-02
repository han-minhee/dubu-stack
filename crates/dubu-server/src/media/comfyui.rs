use std::path::Path;
use std::time::{Duration, Instant};

use axum::http::StatusCode;
use reqwest::Client;
use reqwest::multipart::{Form, Part};
use serde_json::{Value, json};
use uuid::Uuid;

use crate::media::errors::MediaError;

#[derive(Debug, Clone)]
pub struct RenderedMedia {
    pub bytes: Vec<u8>,
    pub filename: String,
    pub mime: String,
    pub text_output: Option<Value>,
}

const MAX_JSON_BYTES: usize = 16 * 1024 * 1024;
const MAX_MEDIA_BYTES: usize = 256 * 1024 * 1024;

async fn read_bounded_bytes(
    mut resp: reqwest::Response,
    max_bytes: usize,
    code: &'static str,
) -> Result<Vec<u8>, MediaError> {
    if let Some(len) = resp.content_length()
        && len > max_bytes as u64
    {
        return Err(MediaError::bad_gateway(
            code,
            format!("ComfyUI response {len} bytes exceeds limit {max_bytes}"),
        ));
    }
    let mut buf = Vec::new();
    while let Some(chunk) = resp
        .chunk()
        .await
        .map_err(|err| MediaError::bad_gateway(code, err.to_string()))?
    {
        if buf.len().saturating_add(chunk.len()) > max_bytes {
            return Err(MediaError::bad_gateway(
                code,
                format!("ComfyUI response exceeded limit {max_bytes}"),
            ));
        }
        buf.extend_from_slice(&chunk);
    }
    Ok(buf)
}

/// Async HTTP client for a local ComfyUI server.
#[derive(Debug, Clone)]
pub struct ComfyClient {
    base_url: String,
    client: Client,
    poll_interval: Duration,
    timeout: Duration,
}

impl ComfyClient {
    pub fn new(
        base_url: impl Into<String>,
        poll_interval: Duration,
        timeout: Duration,
    ) -> Result<Self, MediaError> {
        let client = Client::builder()
            .no_proxy()
            .redirect(reqwest::redirect::Policy::none())
            .connect_timeout(Duration::from_secs(5))
            .build()
            .map_err(|err| MediaError::bad_gateway("comfy_client_init_failed", err.to_string()))?;
        Ok(Self {
            base_url: base_url.into().trim_end_matches('/').to_owned(),
            client,
            poll_interval,
            timeout,
        })
    }

    pub fn mime_for_filename(filename: &str) -> &'static str {
        let ext = Path::new(filename)
            .extension()
            .and_then(|s| s.to_str())
            .map(|s| s.to_ascii_lowercase());
        match ext.as_deref() {
            Some("png") => "image/png",
            Some("webp") => "image/webp",
            Some("mp4") => "video/mp4",
            Some("webm") => "video/webm",
            Some("gif") => "image/gif",
            Some("jpg" | "jpeg") => "image/jpeg",
            Some("wav") => "audio/wav",
            Some("mp3") => "audio/mpeg",
            Some("flac") => "audio/flac",
            Some("opus" | "ogg") => "audio/ogg",
            Some("aac") => "audio/aac",
            Some("pcm") => "audio/pcm",
            _ => "application/octet-stream",
        }
    }

    async fn json_get(&self, path: &str, timeout: Duration) -> Result<Value, MediaError> {
        let resp = self
            .client
            .get(format!("{}{path}", self.base_url))
            .timeout(timeout)
            .send()
            .await
            .map_err(|err| MediaError::bad_gateway("comfy_unreachable", err.to_string()))?;
        if !resp.status().is_success() {
            return Err(MediaError::bad_gateway(
                "comfy_http_error",
                format!("ComfyUI GET {path} returned {}", resp.status()),
            ));
        }
        let raw = read_bounded_bytes(resp, MAX_JSON_BYTES, "comfy_invalid_json").await?;
        serde_json::from_slice(&raw)
            .map_err(|err| MediaError::bad_gateway("comfy_invalid_json", err.to_string()))
    }

    async fn json_post(
        &self,
        path: &str,
        payload: &Value,
        timeout: Duration,
    ) -> Result<Value, MediaError> {
        let resp = self
            .client
            .post(format!("{}{path}", self.base_url))
            .timeout(timeout)
            .json(payload)
            .send()
            .await
            .map_err(|err| MediaError::bad_gateway("comfy_unreachable", err.to_string()))?;
        if !resp.status().is_success() {
            return Err(MediaError::bad_gateway(
                "comfy_http_error",
                format!("ComfyUI POST {path} returned {}", resp.status()),
            ));
        }
        let raw = read_bounded_bytes(resp, MAX_JSON_BYTES, "comfy_invalid_json").await?;
        serde_json::from_slice(&raw)
            .map_err(|err| MediaError::bad_gateway("comfy_invalid_json", err.to_string()))
    }

    pub async fn queue_idle(&self) -> Result<bool, MediaError> {
        let queue = self.json_get("/queue", Duration::from_secs(15)).await?;
        let running = queue
            .get("queue_running")
            .and_then(Value::as_array)
            .is_some_and(|a| !a.is_empty());
        let pending = queue
            .get("queue_pending")
            .and_then(Value::as_array)
            .is_some_and(|a| !a.is_empty());
        Ok(!running && !pending)
    }

    pub async fn upload_image(
        &self,
        filename: &str,
        raw_bytes: Vec<u8>,
    ) -> Result<String, MediaError> {
        let ext = Path::new(filename)
            .extension()
            .and_then(|s| s.to_str())
            .map(|s| s.to_ascii_lowercase());
        let suffix = match ext.as_deref() {
            Some("png") => "png",
            Some("jpg") => "jpg",
            Some("jpeg") => "jpeg",
            Some("webp") => "webp",
            _ => "png",
        };
        let safe_name = format!("{}.{suffix}", Uuid::new_v4().simple());
        let part = Part::bytes(raw_bytes)
            .file_name(safe_name)
            .mime_str("application/octet-stream")
            .map_err(|err| MediaError::bad_gateway("comfy_upload_failed", err.to_string()))?;
        let form = Form::new().part("image", part);
        let resp = self
            .client
            .post(format!("{}/upload/image", self.base_url))
            .timeout(Duration::from_secs(60))
            .multipart(form)
            .send()
            .await
            .map_err(|err| MediaError::bad_gateway("comfy_upload_failed", err.to_string()))?;
        if !resp.status().is_success() {
            return Err(MediaError::bad_gateway(
                "comfy_upload_failed",
                format!("ComfyUI upload returned {}", resp.status()),
            ));
        }
        let raw = read_bounded_bytes(resp, MAX_JSON_BYTES, "comfy_upload_failed").await?;
        let body: Value = serde_json::from_slice(&raw)
            .map_err(|err| MediaError::bad_gateway("comfy_upload_failed", err.to_string()))?;
        let returned = body.get("name").and_then(Value::as_str).unwrap_or_default();
        let subfolder = body
            .get("subfolder")
            .and_then(Value::as_str)
            .unwrap_or_default();
        if returned.is_empty() || !subfolder.is_empty() {
            return Err(MediaError::bad_gateway(
                "comfy_upload_failed",
                "Unexpected ComfyUI upload response",
            ));
        }
        Ok(returned.to_owned())
    }

    pub async fn upload_audio(
        &self,
        filename: &str,
        raw_bytes: Vec<u8>,
    ) -> Result<String, MediaError> {
        let ext = Path::new(filename)
            .extension()
            .and_then(|s| s.to_str())
            .map(|s| s.to_ascii_lowercase());
        let suffix = match ext.as_deref() {
            Some("wav") => "wav",
            Some("mp3") => "mp3",
            Some("flac") => "flac",
            Some("ogg") => "ogg",
            Some("opus") => "opus",
            Some("m4a") => "m4a",
            Some("webm") => "webm",
            _ => "wav",
        };
        let safe_name = format!("{}.{suffix}", Uuid::new_v4().simple());
        for (endpoint, field_name) in [("/upload/audio", "audio"), ("/upload/image", "image")] {
            let part = Part::bytes(raw_bytes.clone())
                .file_name(safe_name.clone())
                .mime_str("application/octet-stream")
                .map_err(|err| MediaError::bad_gateway("comfy_upload_failed", err.to_string()))?;
            let form = Form::new().part(field_name, part);
            let resp = self
                .client
                .post(format!("{}{endpoint}", self.base_url))
                .timeout(Duration::from_secs(60))
                .multipart(form)
                .send()
                .await
                .map_err(|err| MediaError::bad_gateway("comfy_upload_failed", err.to_string()))?;
            if resp.status() == StatusCode::NOT_FOUND
                || resp.status() == StatusCode::METHOD_NOT_ALLOWED
            {
                continue;
            }
            if !resp.status().is_success() {
                return Err(MediaError::bad_gateway(
                    "comfy_upload_failed",
                    format!("ComfyUI upload returned {}", resp.status()),
                ));
            }
            let body: Value = resp
                .json()
                .await
                .map_err(|err| MediaError::bad_gateway("comfy_upload_failed", err.to_string()))?;
            let returned = body.get("name").and_then(Value::as_str).unwrap_or_default();
            let subfolder = body
                .get("subfolder")
                .and_then(Value::as_str)
                .unwrap_or_default();
            if returned.is_empty() || !subfolder.is_empty() {
                return Err(MediaError::bad_gateway(
                    "comfy_upload_failed",
                    "Unexpected ComfyUI upload response",
                ));
            }
            return Ok(returned.to_owned());
        }
        Err(MediaError::bad_gateway(
            "comfy_upload_failed",
            "ComfyUI audio upload endpoint unavailable",
        ))
    }

    pub async fn interrupt(&self, prompt_id: &str) {
        if prompt_id.trim().is_empty() {
            return;
        }
        let _ = self
            .json_post(
                "/interrupt",
                &json!({"prompt_id":prompt_id}),
                Duration::from_secs(5),
            )
            .await;
    }

    pub async fn cancel_queued(&self, prompt_id: &str) {
        let _ = self
            .json_post(
                "/queue",
                &json!({ "delete": [prompt_id] }),
                Duration::from_secs(5),
            )
            .await;
    }

    /// Submit a raw ComfyUI workflow graph to `POST /prompt` without blocking for render completion.
    pub async fn submit_prompt(
        &self,
        prompt_id: &str,
        graph: &Value,
        client_id: Option<&str>,
    ) -> Result<Value, MediaError> {
        let mut body = json!({
            "prompt_id": prompt_id,
            "prompt": graph,
        });
        if let Some(cid) = client_id
            && let Some(obj) = body.as_object_mut()
        {
            obj.insert("client_id".to_owned(), json!(cid));
        }
        self.json_post("/prompt", &body, Duration::from_secs(30))
            .await
    }

    pub async fn render_media<F>(
        &self,
        prompt_id: &str,
        graph: &Value,
        mut cancel_check: F,
    ) -> Result<RenderedMedia, MediaError>
    where
        F: FnMut() -> bool,
    {
        let reply = self
            .json_post(
                "/prompt",
                &json!({ "prompt_id": prompt_id, "prompt": graph }),
                Duration::from_secs(30),
            )
            .await?;
        if let Some(returned) = reply.get("prompt_id").and_then(Value::as_str)
            && returned != prompt_id
        {
            return Err(MediaError::conflict(
                "prompt_id_mismatch",
                format!("ComfyUI returned prompt_id {returned} != {prompt_id}"),
            ));
        }

        let started = Instant::now();
        let deadline = started + self.timeout;
        let mut consecutive_poll_errors = 0u32;
        while Instant::now() < deadline {
            let elapsed = started.elapsed();
            let sleep_dur = if elapsed < Duration::from_secs(5) {
                self.poll_interval.min(Duration::from_millis(100))
            } else if elapsed < Duration::from_secs(30) {
                self.poll_interval.min(Duration::from_millis(250))
            } else {
                self.poll_interval
            };
            if cancel_check() {
                self.cancel_queued(prompt_id).await;
                self.interrupt(prompt_id).await;
                return Err(MediaError::new(
                    StatusCode::from_u16(499).unwrap_or(StatusCode::CONFLICT),
                    "job_cancelled",
                    format!("Cancelled {prompt_id}"),
                ));
            }

            let history = match self
                .json_get(&format!("/history/{prompt_id}"), Duration::from_secs(30))
                .await
            {
                Ok(h) => {
                    consecutive_poll_errors = 0;
                    h
                }
                Err(err) => {
                    consecutive_poll_errors = consecutive_poll_errors.saturating_add(1);
                    if consecutive_poll_errors >= 5 {
                        self.cancel_queued(prompt_id).await;
                        self.interrupt(prompt_id).await;
                        return Err(err);
                    }
                    tokio::time::sleep(sleep_dur).await;
                    continue;
                }
            };
            if let Some(entry) = history.get(prompt_id).filter(|v| v.is_object()) {
                let status_str = entry
                    .get("status")
                    .and_then(|s| s.get("status_str"))
                    .and_then(Value::as_str)
                    .unwrap_or("unknown");
                if status_str != "success" {
                    return Err(MediaError::bad_gateway(
                        "comfy_render_failed",
                        format!("ComfyUI status={status_str}"),
                    ));
                }
                let outputs = entry
                    .get("outputs")
                    .and_then(Value::as_object)
                    .ok_or_else(|| {
                        MediaError::bad_gateway(
                            "comfy_missing_output",
                            "No output media in history",
                        )
                    })?;

                let mut media_info: Option<&Value> = None;
                'outer: for node_out in outputs.values() {
                    for key in ["images", "videos", "gifs", "audio"] {
                        if let Some(arr) = node_out.get(key).and_then(Value::as_array)
                            && let Some(first) = arr.first()
                        {
                            media_info = Some(first);
                            break 'outer;
                        }
                    }
                }
                if let Some(info) = media_info {
                    let filename = info
                        .get("filename")
                        .and_then(Value::as_str)
                        .ok_or_else(|| {
                            MediaError::bad_gateway(
                                "comfy_missing_output",
                                "Missing output filename",
                            )
                        })?
                        .to_owned();
                    let subfolder = info
                        .get("subfolder")
                        .and_then(Value::as_str)
                        .unwrap_or_default();
                    let kind = info.get("type").and_then(Value::as_str).unwrap_or("output");

                    let resp = self
                        .client
                        .get(format!("{}/view", self.base_url))
                        .query(&[
                            ("filename", filename.as_str()),
                            ("subfolder", subfolder),
                            ("type", kind),
                        ])
                        .timeout(Duration::from_secs(60))
                        .send()
                        .await
                        .map_err(|err| {
                            MediaError::bad_gateway("comfy_view_failed", err.to_string())
                        })?;
                    if !resp.status().is_success() {
                        return Err(MediaError::bad_gateway(
                            "comfy_view_failed",
                            format!("ComfyUI /view returned {}", resp.status()),
                        ));
                    }
                    let bytes =
                        read_bounded_bytes(resp, MAX_MEDIA_BYTES, "comfy_view_failed").await?;
                    let mime = Self::mime_for_filename(&filename).to_owned();
                    return Ok(RenderedMedia {
                        bytes,
                        filename,
                        mime,
                        text_output: None,
                    });
                }

                for node_out in outputs.values() {
                    for key in ["transcriptions", "text", "result"] {
                        if let Some(val) = node_out.get(key)
                            && !val.is_null()
                        {
                            let bytes = serde_json::to_vec(val).map_err(|err| {
                                MediaError::bad_gateway("comfy_invalid_json", err.to_string())
                            })?;
                            return Ok(RenderedMedia {
                                bytes,
                                filename: "transcript.json".to_owned(),
                                mime: "application/json".to_owned(),
                                text_output: Some(val.clone()),
                            });
                        }
                    }
                }

                return Err(MediaError::bad_gateway(
                    "comfy_missing_output",
                    "No output media in history",
                ));
            }
            tokio::time::sleep(sleep_dur).await;
        }

        self.cancel_queued(prompt_id).await;
        self.interrupt(prompt_id).await;
        Err(MediaError::new(
            StatusCode::GATEWAY_TIMEOUT,
            "comfy_render_timeout",
            format!("Timed out waiting for {prompt_id}"),
        ))
    }
}
