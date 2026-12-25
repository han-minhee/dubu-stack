use std::sync::Arc;
use std::sync::atomic::{AtomicBool, Ordering};
use std::time::{Duration, Instant};

use anyhow::{Context, Result, bail};
use futures_util::StreamExt;
use reqwest::{Client, StatusCode};
use serde::{Deserialize, Serialize};
use serde_json::{Value, json};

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

/// Parse a keep-alive / idle-TTL duration string (e.g. `300`, `5m`, `1h`, `30s`, `0`, `-1`).
pub(crate) fn parse_keep_alive_secs(raw: &str) -> Result<i64> {
    let s = raw.trim().to_ascii_lowercase();
    if s.is_empty() {
        bail!("keep-alive duration must not be empty");
    }
    if s == "-1" || s == "never" || s == "inf" {
        return Ok(-1);
    }
    if let Some(secs) = s.strip_suffix('s') {
        let v: i64 = secs
            .trim()
            .parse()
            .context("invalid seconds in keep-alive")?;
        anyhow::ensure!(v >= -1, "keep-alive seconds must be >= -1");
        return Ok(v);
    }
    if let Some(mins) = s.strip_suffix('m') {
        let v: i64 = mins
            .trim()
            .parse()
            .context("invalid minutes in keep-alive")?;
        anyhow::ensure!(v >= 0, "keep-alive minutes must be >= 0");
        return v.checked_mul(60).context("keep-alive duration overflow");
    }
    if let Some(hrs) = s.strip_suffix('h') {
        let v: i64 = hrs.trim().parse().context("invalid hours in keep-alive")?;
        anyhow::ensure!(v >= 0, "keep-alive hours must be >= 0");
        return v.checked_mul(3600).context("keep-alive duration overflow");
    }
    let v: i64 = s.parse().with_context(|| {
        format!("invalid keep-alive duration '{raw}' (use e.g. 30s, 5m, 1h, 0, -1)")
    })?;
    anyhow::ensure!(v >= -1, "keep-alive duration must be >= -1");
    Ok(v)
}

/// Load a JSON Schema (from inline JSON or a file path) into an OpenAI `response_format` payload.
pub(crate) fn load_response_format(raw: &str) -> Result<Value> {
    let trimmed = raw.trim();
    let content = if !trimmed.starts_with('{') && std::path::Path::new(trimmed).is_file() {
        std::fs::read_to_string(trimmed)
            .with_context(|| format!("failed to read JSON schema file '{trimmed}'"))?
    } else {
        trimmed.to_owned()
    };
    let parsed: Value =
        serde_json::from_str(&content).context("schema must be valid JSON or a JSON file path")?;
    anyhow::ensure!(parsed.is_object(), "schema JSON must be an object");
    if matches!(
        parsed.get("type").and_then(Value::as_str),
        Some("json_schema" | "json_object")
    ) {
        Ok(parsed)
    } else {
        Ok(json!({
            "type": "json_schema",
            "json_schema": {
                "name": "schema",
                "schema": parsed,
                "strict": true,
            }
        }))
    }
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

#[derive(Debug, Clone, Default, PartialEq)]
pub(crate) struct StreamUsage {
    pub prompt_tokens: usize,
    pub completion_tokens: usize,
    pub cached_tokens: usize,
    pub ttft_ms: Option<f64>,
    pub decode_tok_s: Option<f64>,
    pub prefill_tok_s: Option<f64>,
}

pub(crate) fn format_turn_stats(
    tokens: usize,
    elapsed_ms: u64,
    usage: Option<&StreamUsage>,
) -> String {
    if let Some(u) = usage
        && (u.completion_tokens > 0 || u.decode_tok_s.is_some())
    {
        let out_toks = if u.completion_tokens > 0 {
            u.completion_tokens
        } else {
            tokens
        };
        let tps = u.decode_tok_s.unwrap_or_else(|| {
            if elapsed_ms > 0 {
                out_toks as f64 / (elapsed_ms as f64 / 1000.0)
            } else {
                0.0
            }
        });
        let mut parts = vec![
            format!("{out_toks} tok"),
            format!("{elapsed_ms} ms"),
            format!("{tps:.1} tok/s"),
        ];
        if let Some(ttft) = u.ttft_ms
            && ttft.is_finite()
            && ttft > 0.0
        {
            parts.push(format!("TTFT {ttft:.0} ms"));
        }
        if u.cached_tokens > 0 {
            parts.push(format!("cached {}", u.cached_tokens));
        }
        return parts.join(" · ");
    }
    let tps = if elapsed_ms > 0 {
        tokens as f64 / (elapsed_ms as f64 / 1000.0)
    } else {
        0.0
    };
    format!("{tokens} chunks · {elapsed_ms} ms · {tps:.1} tok/s")
}

#[derive(Debug, Clone, Default)]
pub(crate) struct ChatRequestOptions {
    pub temperature: f32,
    pub max_tokens: Option<usize>,
    pub top_k: Option<usize>,
    pub top_p: Option<f32>,
    pub enable_thinking: Option<bool>,
    pub reasoning_effort: Option<String>,
    pub min_p: Option<f32>,
    pub typical_p: Option<f32>,
    pub top_n_sigma: Option<f32>,
    pub dry_multiplier: Option<f32>,
    pub rep_penalty: Option<f32>,
    pub freq_penalty: Option<f32>,
    pub pres_penalty: Option<f32>,
    pub mirostat: Option<u8>,
    pub response_format: Option<Value>,
    pub grammar: Option<String>,
    pub keep_alive: Option<String>,
}

#[derive(Debug, Clone)]
pub(crate) enum ChatStreamEvent {
    Reasoning(String),
    Content(String),
    Done {
        tokens: usize,
        elapsed_ms: u64,
        usage: Option<StreamUsage>,
    },
    Error(String),
}

#[derive(Debug, Clone, PartialEq)]
pub(crate) struct SseParsed {
    pub reasoning: Option<String>,
    pub content: Option<String>,
    pub usage: Option<StreamUsage>,
    pub done: bool,
}

fn parse_stream_usage(json: &Value) -> Option<StreamUsage> {
    let usage_obj = json.get("usage");
    let stats_obj = json.get("dubu_stats");
    let timings_obj = json.get("timings");
    if usage_obj.is_none() && stats_obj.is_none() && timings_obj.is_none() {
        return None;
    }
    let prompt_tokens = usage_obj
        .and_then(|u| u.get("prompt_tokens"))
        .or_else(|| stats_obj.and_then(|s| s.get("prompt_tokens")))
        .and_then(Value::as_u64)
        .unwrap_or(0) as usize;
    let completion_tokens = usage_obj
        .and_then(|u| u.get("completion_tokens"))
        .or_else(|| stats_obj.and_then(|s| s.get("generated_tokens")))
        .and_then(Value::as_u64)
        .unwrap_or(0) as usize;
    let cached_tokens = usage_obj
        .and_then(|u| u.pointer("/prompt_tokens_details/cached_tokens"))
        .or_else(|| stats_obj.and_then(|s| s.get("prefix_reused_tokens")))
        .or_else(|| timings_obj.and_then(|t| t.get("cache_n")))
        .and_then(Value::as_u64)
        .unwrap_or(0) as usize;
    let ttft_ms = stats_obj
        .and_then(|s| s.get("ttft_ms"))
        .or_else(|| timings_obj.and_then(|t| t.get("ttft_ms")))
        .or_else(|| timings_obj.and_then(|t| t.get("prompt_ms")))
        .and_then(Value::as_f64);
    let decode_tok_s = stats_obj
        .and_then(|s| s.get("decode_tok_s"))
        .or_else(|| timings_obj.and_then(|t| t.get("predicted_per_second")))
        .or_else(|| timings_obj.and_then(|t| t.get("decode_tok_s")))
        .and_then(Value::as_f64);
    let prefill_tok_s = stats_obj
        .and_then(|s| s.get("prefill_tok_s"))
        .or_else(|| timings_obj.and_then(|t| t.get("prompt_per_second")))
        .or_else(|| timings_obj.and_then(|t| t.get("prefill_tok_s")))
        .and_then(Value::as_f64);
    Some(StreamUsage {
        prompt_tokens,
        completion_tokens,
        cached_tokens,
        ttft_ms,
        decode_tok_s,
        prefill_tok_s,
    })
}

pub(crate) fn parse_sse_data_line(line: &str) -> SseParsed {
    let trimmed = line.trim();
    let Some(payload) = trimmed.strip_prefix("data:") else {
        return SseParsed {
            reasoning: None,
            content: None,
            usage: None,
            done: false,
        };
    };
    let data = payload.trim();
    if data == "[DONE]" {
        return SseParsed {
            reasoning: None,
            content: None,
            usage: None,
            done: true,
        };
    }
    let Ok(json) = serde_json::from_str::<Value>(data) else {
        return SseParsed {
            reasoning: None,
            content: None,
            usage: None,
            done: false,
        };
    };
    let usage = parse_stream_usage(&json);
    let delta = json
        .get("choices")
        .and_then(Value::as_array)
        .and_then(|arr| arr.first())
        .and_then(|c| c.get("delta"));
    let reasoning = delta
        .and_then(|d| d.get("reasoning_content"))
        .and_then(Value::as_str)
        .filter(|s| !s.is_empty())
        .map(str::to_owned);
    let content = delta
        .and_then(|d| d.get("content"))
        .and_then(Value::as_str)
        .filter(|s| !s.is_empty())
        .map(str::to_owned);
    SseParsed {
        reasoning,
        content,
        usage,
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

    pub(crate) fn with_admin_key(mut self, key: Option<String>) -> Self {
        if let Some(k) = key.map(|s| s.trim().to_owned()).filter(|s| !s.is_empty()) {
            self.admin_key = Some(k);
        }
        self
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

    pub(crate) async fn admin_get_json(&self, path: &str) -> Result<(StatusCode, Value)> {
        let url = format!("{}{path}", self.base_url);
        let resp = self
            .with_admin_auth(self.chat_client.get(&url))
            .send()
            .await
            .with_context(|| format!("GET {url}"))?;
        let status = resp.status();
        let body: Value = resp.json().await.unwrap_or(Value::Null);
        Ok((status, body))
    }

    pub(crate) async fn admin_post_json(
        &self,
        path: &str,
        payload: &Value,
    ) -> Result<(StatusCode, Value)> {
        let url = format!("{}{path}", self.base_url);
        let resp = self
            .with_admin_auth(self.chat_client.post(&url).json(payload))
            .send()
            .await
            .with_context(|| format!("POST {url}"))?;
        let status = resp.status();
        let body: Value = resp.json().await.unwrap_or(Value::Null);
        Ok((status, body))
    }

    pub(crate) async fn admin_delete_json(&self, path: &str) -> Result<(StatusCode, Value)> {
        let url = format!("{}{path}", self.base_url);
        let resp = self
            .with_admin_auth(self.chat_client.delete(&url))
            .send()
            .await
            .with_context(|| format!("DELETE {url}"))?;
        let status = resp.status();
        let body: Value = resp.json().await.unwrap_or(Value::Null);
        Ok((status, body))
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

        let metrics_url = format!("{}/metrics?format=json", self.base_url);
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

    pub(crate) fn build_chat_payload(
        model: &str,
        messages: &[ChatTurn],
        opts: &ChatRequestOptions,
    ) -> Value {
        let mut payload = json!({
            "model": model,
            "messages": messages,
            "temperature": opts.temperature,
            "stream": true,
            "stream_options": { "include_usage": true },
        });
        if let Some(max) = opts.max_tokens {
            payload["max_tokens"] = json!(max);
        }
        if let Some(v) = opts.top_k {
            payload["top_k"] = json!(v);
        }
        if let Some(v) = opts.top_p {
            payload["top_p"] = json!(v);
        }
        if let Some(v) = opts.min_p {
            payload["min_p"] = json!(v);
        }
        if let Some(v) = opts.typical_p {
            payload["typical_p"] = json!(v);
        }
        if let Some(v) = opts.top_n_sigma {
            payload["top_n_sigma"] = json!(v);
        }
        if let Some(v) = opts.dry_multiplier {
            payload["dry_multiplier"] = json!(v);
        }
        if let Some(v) = opts.rep_penalty {
            payload["repetition_penalty"] = json!(v);
        }
        if let Some(v) = opts.freq_penalty {
            payload["frequency_penalty"] = json!(v);
        }
        if let Some(v) = opts.pres_penalty {
            payload["presence_penalty"] = json!(v);
        }
        if let Some(v) = opts.mirostat {
            payload["mirostat"] = json!(v);
        }
        if let Some(ref effort) = opts.reasoning_effort {
            let enabled = !matches!(
                effort.trim().to_ascii_lowercase().as_str(),
                "off" | "none" | "no_think" | "false" | "0"
            );
            payload["reasoning_effort"] = json!(effort);
            payload["chat_template_kwargs"] = json!({
                "enable_thinking": enabled,
                "reasoning_effort": effort,
            });
        } else if let Some(think) = opts.enable_thinking {
            payload["chat_template_kwargs"] = json!({ "enable_thinking": think });
        }
        if let Some(ref rf) = opts.response_format {
            payload["response_format"] = rf.clone();
        }
        if let Some(ref grammar) = opts.grammar {
            payload["grammar"] = json!(grammar);
        }
        if let Some(ref ka) = opts.keep_alive {
            payload["keep_alive"] = json!(ka);
        }
        payload
    }

    pub async fn stream_chat<F>(
        &self,
        model: &str,
        messages: &[ChatTurn],
        temperature: f32,
        max_tokens: Option<usize>,
        enable_thinking: Option<bool>,
        cancel: Arc<AtomicBool>,
        on_event: F,
    ) where
        F: FnMut(ChatStreamEvent),
    {
        let opts = ChatRequestOptions {
            temperature,
            max_tokens,
            enable_thinking,
            ..ChatRequestOptions::default()
        };
        self.stream_chat_with_options(model, messages, &opts, cancel, on_event)
            .await;
    }

    pub async fn stream_chat_with_options<F>(
        &self,
        model: &str,
        messages: &[ChatTurn],
        opts: &ChatRequestOptions,
        cancel: Arc<AtomicBool>,
        mut on_event: F,
    ) where
        F: FnMut(ChatStreamEvent),
    {
        let url = format!("{}/v1/chat/completions", self.base_url);
        let payload = Self::build_chat_payload(model, messages, opts);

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
        let mut buf: Vec<u8> = Vec::new();
        let mut emitted_chunks = 0usize;
        let mut last_usage: Option<StreamUsage> = None;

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
            buf.extend_from_slice(&bytes);
            while let Some(nl) = buf.iter().position(|&b| b == b'\n') {
                let raw_line: Vec<u8> = buf.drain(..=nl).collect();
                let line = String::from_utf8_lossy(&raw_line);
                let parsed = parse_sse_data_line(&line);
                if let Some(usage) = parsed.usage {
                    last_usage = Some(usage);
                }
                if let Some(text) = parsed.reasoning {
                    emitted_chunks += 1;
                    on_event(ChatStreamEvent::Reasoning(text));
                }
                if let Some(text) = parsed.content {
                    emitted_chunks += 1;
                    on_event(ChatStreamEvent::Content(text));
                }
                if parsed.done {
                    let tokens = last_usage
                        .as_ref()
                        .filter(|u| u.completion_tokens > 0)
                        .map_or(emitted_chunks, |u| u.completion_tokens);
                    on_event(ChatStreamEvent::Done {
                        tokens,
                        elapsed_ms: started.elapsed().as_millis() as u64,
                        usage: last_usage,
                    });
                    return;
                }
            }
        }

        let tokens = last_usage
            .as_ref()
            .filter(|u| u.completion_tokens > 0)
            .map_or(emitted_chunks, |u| u.completion_tokens);
        on_event(ChatStreamEvent::Done {
            tokens,
            elapsed_ms: started.elapsed().as_millis() as u64,
            usage: last_usage,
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
    fn parses_openai_sse_lines_and_usage_timings() {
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

        let usage_line = parse_sse_data_line(
            r#"data: {"choices":[],"usage":{"prompt_tokens":120,"completion_tokens":40,"prompt_tokens_details":{"cached_tokens":96}},"dubu_stats":{"ttft_ms":85.4,"decode_tok_s":62.5,"prefill_tok_s":410.0}}"#,
        );
        let u = usage_line.usage.expect("expected usage");
        assert_eq!(u.prompt_tokens, 120);
        assert_eq!(u.completion_tokens, 40);
        assert_eq!(u.cached_tokens, 96);
        assert_eq!(u.ttft_ms, Some(85.4));
        assert_eq!(u.decode_tok_s, Some(62.5));
        assert_eq!(u.prefill_tok_s, Some(410.0));

        let formatted = format_turn_stats(40, 640, Some(&u));
        assert_eq!(
            formatted,
            "40 tok · 640 ms · 62.5 tok/s · TTFT 85 ms · cached 96"
        );
        assert_eq!(
            format_turn_stats(5, 500, None),
            "5 chunks · 500 ms · 10.0 tok/s"
        );
    }

    #[test]
    fn parses_keep_alive_and_builds_power_user_payload() -> Result<()> {
        assert_eq!(parse_keep_alive_secs("300")?, 300);
        assert_eq!(parse_keep_alive_secs("5m")?, 300);
        assert_eq!(parse_keep_alive_secs("2h")?, 7200);
        assert_eq!(parse_keep_alive_secs("45s")?, 45);
        assert_eq!(parse_keep_alive_secs("0")?, 0);
        assert_eq!(parse_keep_alive_secs("-1")?, -1);
        assert!(parse_keep_alive_secs("-5").is_err());
        assert!(parse_keep_alive_secs("bogus").is_err());

        let rf =
            load_response_format(r#"{"type":"object","properties":{"ok":{"type":"boolean"}}}"#)?;
        assert_eq!(rf["type"], "json_schema");
        let opts = ChatRequestOptions {
            temperature: 0.4,
            min_p: Some(0.05),
            dry_multiplier: Some(0.8),
            rep_penalty: Some(1.1),
            reasoning_effort: Some("medium".into()),
            response_format: Some(rf),
            grammar: Some("root ::= \"ok\"".into()),
            keep_alive: Some("5m".into()),
            ..ChatRequestOptions::default()
        };
        let payload = ServerClient::build_chat_payload(
            "m1",
            &[ChatTurn {
                role: "user".into(),
                content: "hi".into(),
            }],
            &opts,
        );
        assert_eq!(payload["stream_options"]["include_usage"], true);
        assert_eq!(payload["reasoning_effort"], "medium");
        assert_eq!(payload["chat_template_kwargs"]["enable_thinking"], true);
        assert_eq!(payload["dry_multiplier"], json!(0.8f32));
        assert_eq!(payload["repetition_penalty"], json!(1.1f32));
        assert_eq!(payload["keep_alive"], "5m");
        Ok(())
    }
}
