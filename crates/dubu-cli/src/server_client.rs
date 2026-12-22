use std::sync::Arc;
use std::sync::atomic::{AtomicBool, Ordering};
use std::time::{Duration, Instant};

use anyhow::{Context, Result, bail};
use dubu_catalog::{DEFAULT_SERVER_PORT, Paths};
use futures_util::StreamExt;
use reqwest::Client;
use serde::{Deserialize, Serialize};
use serde_json::{Value, json};

pub(crate) fn resolve_server_url(explicit: Option<&str>) -> String {
    if let Some(url) = explicit.map(str::trim).filter(|s| !s.is_empty()) {
        return url.trim_end_matches('/').to_owned();
    }
    if let Ok(env_url) = std::env::var("DUBU_URL") {
        let trimmed = env_url.trim();
        if !trimmed.is_empty() {
            return trimmed.trim_end_matches('/').to_owned();
        }
    }
    let paths = Paths::resolve();
    if let Ok(patch) = dubu_core::DubuConfig::load_toml_patch(&paths.config_path) {
        let host = patch
            .server
            .as_ref()
            .and_then(|s| s.host.as_deref())
            .unwrap_or("127.0.0.1");
        let host = if host == "0.0.0.0" || host == "::" {
            "127.0.0.1"
        } else {
            host
        };
        let port = patch
            .server
            .as_ref()
            .and_then(|s| s.port)
            .unwrap_or(DEFAULT_SERVER_PORT);
        return format!("http://{host}:{port}");
    }
    format!("http://127.0.0.1:{DEFAULT_SERVER_PORT}")
}

#[derive(Debug, Clone, Serialize, Deserialize, Default)]
pub(crate) struct LiveModelInfo {
    pub id: String,
    pub state: String,
    pub context_length: usize,
    pub kv_used_blocks: Option<u64>,
    pub kv_max_blocks: Option<u64>,
    pub failed: bool,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub(crate) struct LiveServerStatus {
    pub url: String,
    pub reachable: bool,
    pub healthy: bool,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub error: Option<String>,
    pub models: Vec<LiveModelInfo>,
    pub max_concurrent_requests: usize,
    pub available_request_slots: usize,
    pub requests_total: u64,
    pub requests_in_flight: u64,
    pub tokens_generated: u64,
    pub npu_available: bool,
    pub npu_device: String,
}

impl LiveServerStatus {
    pub(crate) fn offline(url: impl Into<String>, error: Option<String>) -> Self {
        Self {
            url: url.into(),
            reachable: false,
            healthy: false,
            error,
            models: Vec::new(),
            max_concurrent_requests: 0,
            available_request_slots: 0,
            requests_total: 0,
            requests_in_flight: 0,
            tokens_generated: 0,
            npu_available: false,
            npu_device: String::new(),
        }
    }
}

#[derive(Debug, Clone, Serialize, Deserialize, Eq, PartialEq)]
pub(crate) struct ChatTurn {
    pub role: String,
    pub content: String,
}

#[derive(Debug, Clone)]
pub(crate) enum ChatStreamEvent {
    Reasoning(String),
    Content(String),
    Done { tokens: usize, elapsed_ms: u64 },
    Error(String),
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub(crate) struct SseParsed {
    pub reasoning: Option<String>,
    pub content: Option<String>,
    pub done: bool,
}

pub(crate) fn parse_sse_data_line(line: &str) -> SseParsed {
    let trimmed = line.trim();
    let Some(payload) = trimmed.strip_prefix("data:") else {
        return SseParsed {
            reasoning: None,
            content: None,
            done: false,
        };
    };
    let data = payload.trim();
    if data == "[DONE]" {
        return SseParsed {
            reasoning: None,
            content: None,
            done: true,
        };
    }
    let Ok(json) = serde_json::from_str::<Value>(data) else {
        return SseParsed {
            reasoning: None,
            content: None,
            done: false,
        };
    };
    let Some(delta) = json
        .get("choices")
        .and_then(Value::as_array)
        .and_then(|arr| arr.first())
        .and_then(|c| c.get("delta"))
    else {
        return SseParsed {
            reasoning: None,
            content: None,
            done: false,
        };
    };
    let reasoning = delta
        .get("reasoning_content")
        .and_then(Value::as_str)
        .filter(|s| !s.is_empty())
        .map(str::to_owned);
    let content = delta
        .get("content")
        .and_then(Value::as_str)
        .filter(|s| !s.is_empty())
        .map(str::to_owned);
    SseParsed {
        reasoning,
        content,
        done: false,
    }
}

#[derive(Clone)]
pub(crate) struct ServerClient {
    base_url: String,
    probe_client: Client,
    chat_client: Client,
}

impl ServerClient {
    pub(crate) fn new(base_url: String) -> Self {
        let probe_client = Client::builder()
            .timeout(Duration::from_millis(800))
            .build()
            .unwrap_or_else(|_| Client::new());
        let chat_client = Client::builder()
            .connect_timeout(Duration::from_secs(5))
            .build()
            .unwrap_or_else(|_| Client::new());
        Self {
            base_url: base_url.trim_end_matches('/').to_owned(),
            probe_client,
            chat_client,
        }
    }

    pub(crate) async fn fetch_status(&self) -> LiveServerStatus {
        let health_url = format!("{}/health", self.base_url);
        let resp = match self.probe_client.get(&health_url).send().await {
            Ok(r) => r,
            Err(err) => {
                return LiveServerStatus::offline(self.base_url.clone(), Some(err.to_string()));
            }
        };
        let healthy = resp.status().is_success();
        let health_json: Value = resp.json().await.unwrap_or(Value::Null);

        let mut status = LiveServerStatus {
            url: self.base_url.clone(),
            reachable: true,
            healthy,
            error: if healthy {
                None
            } else {
                health_json
                    .get("reason")
                    .and_then(Value::as_str)
                    .map(str::to_owned)
            },
            models: Vec::new(),
            max_concurrent_requests: health_json
                .pointer("/stack/max_concurrent_requests")
                .and_then(Value::as_u64)
                .unwrap_or(0) as usize,
            available_request_slots: health_json
                .pointer("/stack/available_request_slots")
                .and_then(Value::as_u64)
                .unwrap_or(0) as usize,
            requests_total: health_json
                .pointer("/metrics/requests_total")
                .and_then(Value::as_u64)
                .unwrap_or(0),
            requests_in_flight: health_json
                .pointer("/metrics/requests_in_flight")
                .and_then(Value::as_u64)
                .unwrap_or(0),
            tokens_generated: health_json
                .pointer("/metrics/tokens_generated")
                .and_then(Value::as_u64)
                .unwrap_or(0),
            npu_available: health_json
                .pointer("/npu/available")
                .and_then(Value::as_bool)
                .unwrap_or(false),
            npu_device: health_json
                .pointer("/npu/device")
                .and_then(Value::as_str)
                .unwrap_or_default()
                .to_owned(),
        };

        let models_url = format!("{}/v1/models", self.base_url);
        if let Ok(r) = self.probe_client.get(&models_url).send().await
            && r.status().is_success()
            && let Ok(val) = r.json::<Value>().await
            && let Some(arr) = val.get("data").and_then(Value::as_array)
        {
            for item in arr {
                let id = item
                    .get("id")
                    .and_then(Value::as_str)
                    .unwrap_or_default()
                    .to_owned();
                if id.is_empty() {
                    continue;
                }
                let state = item
                    .pointer("/status/value")
                    .and_then(Value::as_str)
                    .unwrap_or("unknown")
                    .to_owned();
                let failed = item
                    .pointer("/status/failed")
                    .and_then(Value::as_bool)
                    .unwrap_or(false);
                let context_length = item
                    .get("context_length")
                    .or_else(|| item.get("max_model_len"))
                    .and_then(Value::as_u64)
                    .unwrap_or(0) as usize;
                status.models.push(LiveModelInfo {
                    id,
                    state,
                    context_length,
                    kv_used_blocks: None,
                    kv_max_blocks: None,
                    failed,
                });
            }
        }

        let metrics_url = format!("{}/metrics", self.base_url);
        if let Ok(r) = self.probe_client.get(&metrics_url).send().await
            && r.status().is_success()
            && let Ok(val) = r.json::<Value>().await
            && let Some(arr) = val.get("models").and_then(Value::as_array)
        {
            for item in arr {
                let Some(id) = item.get("id").and_then(Value::as_str) else {
                    continue;
                };
                if let Some(m) = status.models.iter_mut().find(|m| m.id == id) {
                    m.kv_used_blocks = item.get("kv_used_blocks").and_then(Value::as_u64);
                    m.kv_max_blocks = item.get("kv_max_blocks").and_then(Value::as_u64);
                }
            }
        }

        status
    }

    pub(crate) async fn load_model(&self, model_id: &str) -> Result<()> {
        let url = format!("{}/v1/models/load", self.base_url);
        let resp = self
            .chat_client
            .post(&url)
            .json(&json!({ "model": model_id }))
            .send()
            .await
            .with_context(|| format!("POST {url}"))?;
        let status = resp.status();
        let body: Value = resp.json().await.unwrap_or(Value::Null);
        if !status.is_success() || body.get("success").and_then(Value::as_bool) == Some(false) {
            let msg = body
                .get("error")
                .and_then(Value::as_str)
                .unwrap_or("load failed");
            bail!("failed to load '{model_id}': {msg}");
        }
        Ok(())
    }

    pub(crate) async fn unload_model(&self, model_id: &str) -> Result<()> {
        let url = format!("{}/v1/models/unload", self.base_url);
        let resp = self
            .chat_client
            .post(&url)
            .json(&json!({ "model": model_id }))
            .send()
            .await
            .with_context(|| format!("POST {url}"))?;
        let status = resp.status();
        let body: Value = resp.json().await.unwrap_or(Value::Null);
        if !status.is_success() || body.get("success").and_then(Value::as_bool) == Some(false) {
            let msg = body
                .get("error")
                .and_then(Value::as_str)
                .unwrap_or("unload failed");
            bail!("failed to unload '{model_id}': {msg}");
        }
        Ok(())
    }

    pub(crate) async fn stream_chat<F>(
        &self,
        model: &str,
        messages: &[ChatTurn],
        temperature: f32,
        max_tokens: Option<usize>,
        cancel: Arc<AtomicBool>,
        mut on_event: F,
    ) where
        F: FnMut(ChatStreamEvent),
    {
        let url = format!("{}/v1/chat/completions", self.base_url);
        let mut payload = json!({
            "model": model,
            "messages": messages,
            "temperature": temperature,
            "stream": true,
        });
        if let Some(max) = max_tokens {
            payload["max_tokens"] = json!(max);
        }

        let started = Instant::now();
        let resp = match self.chat_client.post(&url).json(&payload).send().await {
            Ok(r) => r,
            Err(err) => {
                on_event(ChatStreamEvent::Error(format!(
                    "could not reach {url}: {err}"
                )));
                return;
            }
        };
        if !resp.status().is_success() {
            let code = resp.status();
            let text = resp.text().await.unwrap_or_default();
            on_event(ChatStreamEvent::Error(format!("HTTP {code}: {text}")));
            return;
        }

        let mut stream = resp.bytes_stream();
        let mut buf = String::new();
        let mut emitted_chunks = 0usize;

        while let Some(item) = stream.next().await {
            if cancel.load(Ordering::Relaxed) {
                break;
            }
            let bytes = match item {
                Ok(b) => b,
                Err(err) => {
                    on_event(ChatStreamEvent::Error(err.to_string()));
                    return;
                }
            };
            buf.push_str(&String::from_utf8_lossy(&bytes));
            while let Some(nl) = buf.find('\n') {
                let line = buf[..nl].to_owned();
                buf.drain(..=nl);
                let parsed = parse_sse_data_line(&line);
                if let Some(text) = parsed.reasoning {
                    emitted_chunks += 1;
                    on_event(ChatStreamEvent::Reasoning(text));
                }
                if let Some(text) = parsed.content {
                    emitted_chunks += 1;
                    on_event(ChatStreamEvent::Content(text));
                }
                if parsed.done {
                    on_event(ChatStreamEvent::Done {
                        tokens: emitted_chunks,
                        elapsed_ms: started.elapsed().as_millis() as u64,
                    });
                    return;
                }
            }
        }

        on_event(ChatStreamEvent::Done {
            tokens: emitted_chunks,
            elapsed_ms: started.elapsed().as_millis() as u64,
        });
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn resolves_explicit_server_url_without_trailing_slash() {
        assert_eq!(
            resolve_server_url(Some("http://127.0.0.1:13828/")),
            "http://127.0.0.1:13828"
        );
    }

    #[test]
    fn parses_openai_sse_lines() {
        let keepalive = parse_sse_data_line(": keepalive");
        assert!(!keepalive.done && keepalive.reasoning.is_none() && keepalive.content.is_none());
        assert!(parse_sse_data_line("data: [DONE]").done);
        let r =
            parse_sse_data_line(r#"data: {"choices":[{"delta":{"reasoning_content":"think"}}]}"#);
        assert_eq!(r.reasoning.as_deref(), Some("think"));
        assert_eq!(r.content, None);
        let c = parse_sse_data_line(r#"data: {"choices":[{"delta":{"content":"hello"}}]}"#);
        assert_eq!(c.content.as_deref(), Some("hello"));
        let empty = parse_sse_data_line(r#"data: {"choices":[{"delta":{}}]}"#);
        assert!(!empty.done && empty.reasoning.is_none() && empty.content.is_none());
    }
}
