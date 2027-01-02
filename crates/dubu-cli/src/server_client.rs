mod sse;
#[cfg(test)]
mod tests;

use self::sse::SseParsed;
#[cfg(any(feature = "tui", test))]
pub(crate) use self::sse::format_turn_stats;
pub(crate) use self::sse::{
    ChatStreamEvent, ChatTurn, StreamUsage, parse_sse_buffer_lines, parse_sse_buffer_tail,
};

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
    let cfg = crate::cmd::info::profile_config(config, sets)?;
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
                .map(read_secret_file)
                .transpose()?;
        }
        if client.admin_key.is_none() {
            client.admin_key = cfg
                .server
                .admin_key_file
                .as_deref()
                .map(read_secret_file)
                .transpose()?;
        }
    }
    Ok((url, client))
}

fn read_secret_file(path: &std::path::Path) -> Result<String> {
    let raw = std::fs::read_to_string(path)
        .with_context(|| format!("read secret file {}", path.display()))?;
    let trimmed = raw.trim().to_owned();
    if trimmed.is_empty() {
        bail!("secret file {} is empty", path.display());
    }
    Ok(trimmed)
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
    #[serde(default)]
    pub npu_gemm_ops: u64,
    #[serde(default)]
    pub npu_concurrent_ops: u64,
    #[serde(default)]
    pub npu_measured_gflops: f64,
    #[serde(default)]
    pub npu_fallbacks: u64,
    #[serde(default)]
    pub npu_zero_copy_ops: u64,
    #[serde(default)]
    pub npu_quant_ops: u64,
    #[serde(default)]
    pub npu_fused_ffn_ops: u64,
    #[serde(default)]
    pub npu_cpu_moe_ops: u64,
    #[serde(default)]
    pub npu_pack_us: u64,
    #[serde(default)]
    pub npu_handoff_us: u64,
    #[serde(default)]
    pub npu_exec_us: u64,
    #[serde(default)]
    pub npu_unpack_us: u64,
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
            npu_gemm_ops: 0,
            npu_concurrent_ops: 0,
            npu_measured_gflops: 0.0,
            npu_fallbacks: 0,
            npu_zero_copy_ops: 0,
            npu_quant_ops: 0,
            npu_fused_ffn_ops: 0,
            npu_cpu_moe_ops: 0,
            npu_pack_us: 0,
            npu_handoff_us: 0,
            npu_exec_us: 0,
            npu_unpack_us: 0,
        }
    }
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
            npu_gemm_ops: 0,
            npu_concurrent_ops: 0,
            npu_measured_gflops: 0.0,
            npu_fallbacks: 0,
            npu_zero_copy_ops: 0,
            npu_quant_ops: 0,
            npu_fused_ffn_ops: 0,
            npu_cpu_moe_ops: 0,
            npu_pack_us: 0,
            npu_handoff_us: 0,
            npu_exec_us: 0,
            npu_unpack_us: 0,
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
            status.npu_gemm_ops = admin_json
                .pointer("/npu/gemm_ops_offloaded")
                .and_then(Value::as_u64)
                .unwrap_or(0);
            status.npu_concurrent_ops = admin_json
                .pointer("/npu/concurrent_branch_ops")
                .and_then(Value::as_u64)
                .unwrap_or(0);
            status.npu_measured_gflops = admin_json
                .pointer("/npu/measured_gflops")
                .and_then(Value::as_f64)
                .unwrap_or(0.0);
            status.npu_fallbacks = admin_json
                .pointer("/npu/fallback_count")
                .and_then(Value::as_u64)
                .unwrap_or(0);
            status.npu_zero_copy_ops = admin_json
                .pointer("/npu/zero_copy_ops")
                .and_then(Value::as_u64)
                .unwrap_or(0);
            status.npu_quant_ops = admin_json
                .pointer("/npu/quant_ops")
                .and_then(Value::as_u64)
                .unwrap_or(0);
            status.npu_fused_ffn_ops = admin_json
                .pointer("/npu/fused_ffn_ops")
                .and_then(Value::as_u64)
                .unwrap_or(0);
            status.npu_cpu_moe_ops = admin_json
                .pointer("/npu/cpu_moe_ops")
                .and_then(Value::as_u64)
                .unwrap_or(0);
            status.npu_pack_us = admin_json
                .pointer("/npu/pack_us")
                .and_then(Value::as_u64)
                .unwrap_or(0);
            status.npu_handoff_us = admin_json
                .pointer("/npu/handoff_us")
                .and_then(Value::as_u64)
                .unwrap_or(0);
            status.npu_exec_us = admin_json
                .pointer("/npu/exec_us")
                .and_then(Value::as_u64)
                .unwrap_or(0);
            status.npu_unpack_us = admin_json
                .pointer("/npu/unpack_us")
                .and_then(Value::as_u64)
                .unwrap_or(0);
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

    #[cfg(feature = "tui")]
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

    #[cfg(feature = "tui")]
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

    #[cfg(feature = "tui")]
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
        let mut handle_parsed = |parsed: SseParsed,
                                 last_usage: &mut Option<StreamUsage>,
                                 emitted_chunks: &mut usize|
         -> bool {
            if let Some(usage) = parsed.usage {
                *last_usage = Some(usage);
            }
            if let Some(text) = parsed.reasoning {
                *emitted_chunks += 1;
                on_event(ChatStreamEvent::Reasoning(text));
            }
            if let Some(text) = parsed.content {
                *emitted_chunks += 1;
                on_event(ChatStreamEvent::Content(text));
            }
            if parsed.done {
                let usage = last_usage.take();
                let tokens = usage
                    .as_ref()
                    .filter(|u| u.completion_tokens > 0)
                    .map_or(*emitted_chunks, |u| u.completion_tokens);
                on_event(ChatStreamEvent::Done {
                    tokens,
                    elapsed_ms: u64::try_from(started.elapsed().as_millis()).unwrap_or(u64::MAX),
                    usage,
                });
                return true;
            }
            false
        };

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
            let mut done = false;
            parse_sse_buffer_lines(&mut buf, |parsed| {
                if !done {
                    done = handle_parsed(parsed, &mut last_usage, &mut emitted_chunks);
                }
            });
            if done {
                return;
            }
        }

        let mut done = false;
        parse_sse_buffer_tail(&mut buf, |parsed| {
            if !done {
                done = handle_parsed(parsed, &mut last_usage, &mut emitted_chunks);
            }
        });
        if done {
            return;
        }

        let tokens = last_usage
            .as_ref()
            .filter(|u| u.completion_tokens > 0)
            .map_or(emitted_chunks, |u| u.completion_tokens);
        on_event(ChatStreamEvent::Done {
            tokens,
            elapsed_ms: u64::try_from(started.elapsed().as_millis()).unwrap_or(u64::MAX),
            usage: last_usage,
        });
    }
}
