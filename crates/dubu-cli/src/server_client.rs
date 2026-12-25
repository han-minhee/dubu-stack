use std::sync::Arc;
use std::sync::atomic::{AtomicBool, Ordering};
use std::time::{Duration, Instant};

use anyhow::{Context, Result, bail};
use futures_util::StreamExt;
use reqwest::Client;
use serde::{Deserialize, Serialize};
use serde_json::Value;
use serde_json::json;

fn resolve_server_url(explicit: Option<&str>, default: &str) -> String {
    explicit
        .map(str::trim)
        .filter(|s| !s.is_empty())
        .map(String::from)
        .or_else(|| env_key("DUBU_URL"))
        .unwrap_or_else(|| default.to_owned())
        .trim_end_matches('/')
        .to_owned()
}

pub(crate) fn configured_client(
    explicit: Option<&str>,
    config: Option<&std::path::Path>,
    sets: &[String],
) -> Result<(String, ServerClient)> {
    let cfg = crate::info_cmd::profile_config(config, sets)?;
    let host = match cfg.server.host.as_str() {
        "0.0.0.0" => "127.0.0.1".to_owned(),
        "::" => "[::1]".to_owned(),
        h if h.contains(':') && !h.starts_with('[') => format!("[{h}]"),
        h => h.to_owned(),
    };
    let scheme = if cfg.server.tls_cert.is_some() {
        "https"
    } else {
        "http"
    };
    let configured = format!("{scheme}://{host}:{}", cfg.server.port);
    let url = resolve_server_url(explicit, &configured);
    let mut client = ServerClient::new(url.clone());
    if url == configured {
        if client.api_key.is_none() {
            client.api_key = cfg
                .server
                .api_key_file
                .as_deref()
                .map(dubu_server::auth::read_secret_file)
                .transpose()?;
        }
        if client.admin_key.is_none() {
            client.admin_key = cfg
                .server
                .admin_key_file
                .as_deref()
                .map(dubu_server::auth::read_secret_file)
                .transpose()?;
        }
    }
    Ok((url, client))
}

fn env_key(name: &str) -> Option<String> {
    std::env::var(name)
        .ok()
        .map(|s| s.trim().to_owned())
        .filter(|s| !s.is_empty())
}

fn extract_error_message(body: &Value, fallback: &str) -> String {
    body.pointer("/error/message")
        .or_else(|| body.get("error"))
        .and_then(Value::as_str)
        .unwrap_or(fallback)
        .to_owned()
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
    api_key: Option<String>,
    admin_key: Option<String>,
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
            api_key: env_key("DUBU_API_KEY"),
            admin_key: env_key("DUBU_ADMIN_KEY"),
        }
    }

    fn with_api_auth(&self, req: reqwest::RequestBuilder) -> reqwest::RequestBuilder {
        match self.api_key.as_deref() {
            Some(key) => req.bearer_auth(key),
            None => req,
        }
    }

    fn with_admin_auth(&self, req: reqwest::RequestBuilder) -> reqwest::RequestBuilder {
        match self.admin_key.as_deref().or(self.api_key.as_deref()) {
            Some(key) => req.bearer_auth(key),
            None => req,
        }
    }

    pub(crate) async fn fetch_status(&self) -> LiveServerStatus {
        let health_url = format!("{}/healthz", self.base_url);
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
                Some(extract_error_message(&health_json, "unhealthy"))
            },
            models: Vec::new(),
            max_concurrent_requests: 0,
            available_request_slots: 0,
            requests_total: 0,
            requests_in_flight: 0,
            tokens_generated: 0,
            npu_available: false,
            npu_device: String::new(),
        };

        let admin_url = format!("{}/admin/v1/status", self.base_url);
        if let Ok(r) = self
            .with_admin_auth(self.probe_client.get(&admin_url))
            .send()
            .await
            && r.status().is_success()
            && let Ok(admin_json) = r.json::<Value>().await
        {
            status.max_concurrent_requests = admin_json
                .pointer("/stack/max_concurrent_requests")
                .and_then(Value::as_u64)
                .unwrap_or(0) as usize;
            status.available_request_slots = admin_json
                .pointer("/stack/available_request_slots")
                .and_then(Value::as_u64)
                .unwrap_or(0) as usize;
            status.requests_total = admin_json
                .pointer("/metrics/requests_total")
                .and_then(Value::as_u64)
                .unwrap_or(0);
            status.requests_in_flight = admin_json
                .pointer("/metrics/requests_in_flight")
                .and_then(Value::as_u64)
                .unwrap_or(0);
            status.tokens_generated = admin_json
                .pointer("/metrics/tokens_generated")
                .and_then(Value::as_u64)
                .unwrap_or(0);
            status.npu_available = admin_json
                .pointer("/npu/available")
                .and_then(Value::as_bool)
                .unwrap_or(false);
            status.npu_device = admin_json
                .pointer("/npu/device")
                .and_then(Value::as_str)
                .unwrap_or_default()
                .to_owned();
        }

        let models_url = format!("{}/v1/models", self.base_url);
        if let Ok(r) = self
            .with_api_auth(self.probe_client.get(&models_url))
            .send()
            .await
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
        {
            if status.max_concurrent_requests == 0 {
                status.max_concurrent_requests = val
                    .pointer("/concurrency/max_concurrent_requests")
                    .and_then(Value::as_u64)
                    .unwrap_or(0) as usize;
                status.available_request_slots = val
                    .pointer("/concurrency/available_request_slots")
                    .and_then(Value::as_u64)
                    .unwrap_or(0) as usize;
            }
            if status.requests_total == 0 {
                status.requests_total = val
                    .pointer("/metrics/requests_total")
                    .and_then(Value::as_u64)
                    .unwrap_or(0);
                status.requests_in_flight = val
                    .pointer("/metrics/requests_in_flight")
                    .and_then(Value::as_u64)
                    .unwrap_or(0);
            }
            if let Some(arr) = val.get("models").and_then(Value::as_array) {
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
        }

        status
    }

    pub(crate) async fn load_model(&self, model_id: &str) -> Result<()> {
        let url = format!("{}/admin/v1/models/{model_id}/load", self.base_url);
        let resp = self
            .with_admin_auth(self.chat_client.post(&url).json(&json!({})))
            .send()
            .await
            .with_context(|| format!("POST {url}"))?;
        let status = resp.status();
        let body: Value = resp.json().await.unwrap_or(Value::Null);
        if !status.is_success() || body.get("success").and_then(Value::as_bool) == Some(false) {
            bail!(
                "failed to load '{model_id}': {}",
                extract_error_message(&body, "load failed")
            );
        }
        Ok(())
    }

    pub(crate) async fn unload_model(&self, model_id: &str) -> Result<()> {
        let url = format!("{}/admin/v1/models/{model_id}/unload", self.base_url);
        let resp = self
            .with_admin_auth(self.chat_client.post(&url))
            .send()
            .await
            .with_context(|| format!("POST {url}"))?;
        let status = resp.status();
        let body: Value = resp.json().await.unwrap_or(Value::Null);
        if !status.is_success() || body.get("success").and_then(Value::as_bool) == Some(false) {
            bail!(
                "failed to unload '{model_id}': {}",
                extract_error_message(&body, "unload failed")
            );
        }
        Ok(())
    }

    pub async fn stream_chat<F>(
        &self,
        model: &str,
        messages: &[ChatTurn],
        temperature: f32,
        max_tokens: Option<usize>,
        enable_thinking: Option<bool>,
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
        if let Some(think) = enable_thinking {
            payload["chat_template_kwargs"] = json!({ "enable_thinking": think });
        }

        let started = Instant::now();
        let resp = match self
            .with_api_auth(self.chat_client.post(&url).json(&payload))
            .send()
            .await
        {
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
            resolve_server_url(Some("http://127.0.0.1:13828/"), "http://elsewhere"),
            "http://127.0.0.1:13828"
        );
    }

    #[test]
    fn profile_credentials_stay_at_the_configured_origin() -> Result<()> {
        let dir = tempfile::tempdir()?;
        let key = dir.path().join("test.key");
        std::fs::write(&key, "test-only")?;
        let file = dir.path().join("custom.toml");
        std::fs::write(
            &file,
            "setup_version=1\n[server]\nhost='127.0.0.1'\nport=23456\n",
        )?;
        let sets = vec![
            format!("server.api_key_file={}", key.display()),
            "server.port=23457".into(),
        ];
        let (_, local) = configured_client(Some("http://127.0.0.1:23457"), Some(&file), &sets)?;
        let (_, other) = configured_client(Some("http://127.0.0.1:23458"), Some(&file), &sets)?;
        if env_key("DUBU_API_KEY").is_none() {
            assert!(local.api_key.as_deref() == Some("test-only"));
            assert!(other.api_key.is_none());
        }
        Ok(())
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
