mod chat;
mod completions;
mod embeddings;

pub(super) use self::chat::chat_completions;
pub(super) use self::completions::openai_completions;
pub(super) use self::embeddings::embeddings;

use std::convert::Infallible;
use std::sync::Arc;
use std::sync::atomic::Ordering;

use crate::serving::{
    ChatMessage, ContinuousBatcher, Engine, GenerateParams, GenerationStats, KvCompactionMode,
    TokenEvent,
};
use axum::Json;
use axum::http::StatusCode;
use axum::http::header::RETRY_AFTER;
use axum::response::sse::Event;
use axum::response::{IntoResponse, Response};
use serde::Deserialize;
use serde_json::{Value, json};
use tokio::sync::{OwnedSemaphorePermit, mpsc, oneshot};

use super::error::openai_error;
use super::state::{ServerState, batcher_eligible_for_params};

#[derive(Debug, Clone, Deserialize)]
pub(crate) struct ApiChatMessage {
    pub(crate) role: String,
    #[serde(default)]
    pub(crate) content: Value,
    #[serde(default)]
    pub(crate) name: Option<String>,
    #[serde(default)]
    pub(crate) tool_call_id: Option<String>,
    #[serde(default)]
    pub(crate) tool_calls: Option<Value>,
}

impl ApiChatMessage {
    pub(crate) fn extract_content_text(value: &Value) -> String {
        match value {
            Value::String(s) => s.clone(),
            Value::Array(items) => items
                .iter()
                .filter_map(|item| {
                    if let Some(s) = item.as_str() {
                        Some(s)
                    } else if item.get("type").and_then(Value::as_str) == Some("text") {
                        item.get("text").and_then(Value::as_str)
                    } else {
                        None
                    }
                })
                .collect::<Vec<_>>()
                .join(""),
            Value::Null => String::new(),
            other => other.to_string(),
        }
    }

    pub(crate) fn into_chat_message(self) -> ChatMessage {
        let mut content = Self::extract_content_text(&self.content);
        if let Some(tc) = self.tool_calls {
            if !content.is_empty() {
                content.push('\n');
            }
            content.push_str(&tc.to_string());
        }
        if self.role == "tool"
            && (self.name.is_some() || self.tool_call_id.is_some())
            && !content.starts_with('[')
        {
            let tag = self
                .name
                .as_deref()
                .or(self.tool_call_id.as_deref())
                .unwrap_or("tool");
            content = format!("[tool:{tag}] {content}");
        }
        ChatMessage {
            role: self.role,
            content,
        }
    }
}

#[derive(Debug, Clone, Deserialize, Default)]
pub(crate) struct StreamOptions {
    #[serde(default)]
    pub(super) include_usage: bool,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum ReasoningEffortLevel {
    Off,
    Low,
    Medium,
    High,
    XHigh,
}

impl ReasoningEffortLevel {
    pub(crate) fn parse(raw: &str) -> Option<Self> {
        match raw.trim().to_ascii_lowercase().as_str() {
            "off" | "none" | "no_think" | "disabled" => Some(Self::Off),
            "low" | "minimal" => Some(Self::Low),
            "medium" => Some(Self::Medium),
            "high" => Some(Self::High),
            "xhigh" | "max" => Some(Self::XHigh),
            _ => None,
        }
    }

    pub(crate) fn is_enabled(self) -> bool {
        !matches!(self, Self::Off)
    }
}

pub(crate) fn resolve_request_reasoning_level(
    default_reasoning: bool,
    reasoning_effort: Option<&str>,
    chat_template_kwargs: Option<&Value>,
) -> ReasoningEffortLevel {
    if let Some(kwargs) = chat_template_kwargs {
        if let Some(b) = kwargs.get("enable_thinking").and_then(Value::as_bool) {
            return if b {
                ReasoningEffortLevel::Medium
            } else {
                ReasoningEffortLevel::Off
            };
        }
        if let Some(b) = kwargs.get("thinking").and_then(Value::as_bool) {
            return if b {
                ReasoningEffortLevel::Medium
            } else {
                ReasoningEffortLevel::Off
            };
        }
        if let Some(effort) = kwargs.get("reasoning_effort").and_then(Value::as_str)
            && let Some(lvl) = ReasoningEffortLevel::parse(effort)
        {
            return lvl;
        }
    }
    if let Some(effort) = reasoning_effort
        && let Some(lvl) = ReasoningEffortLevel::parse(effort)
    {
        return lvl;
    }
    if default_reasoning {
        ReasoningEffortLevel::Medium
    } else {
        ReasoningEffortLevel::Off
    }
}

pub(crate) fn resolve_request_reasoning(
    default_reasoning: bool,
    reasoning_effort: Option<&str>,
    chat_template_kwargs: Option<&Value>,
) -> bool {
    resolve_request_reasoning_level(default_reasoning, reasoning_effort, chat_template_kwargs)
        .is_enabled()
}

pub(super) fn inject_system_instruction(messages: &mut Vec<ChatMessage>, instruction: &str) {
    if instruction.trim().is_empty() {
        return;
    }
    if let Some(first) = messages.first_mut().filter(|m| m.role == "system") {
        first.content.push_str("\n\n");
        first.content.push_str(instruction);
    } else {
        messages.insert(
            0,
            ChatMessage {
                role: "system".to_owned(),
                content: instruction.to_owned(),
            },
        );
    }
}

pub(crate) async fn reserve_kv_pages_async(
    state: &ServerState,
    engine: &Engine,
    ids_len: usize,
    params: &GenerateParams,
) -> Result<Option<OwnedSemaphorePermit>, Response> {
    if params.kv_compaction.mode != KvCompactionMode::Off {
        return Ok(None);
    }
    let required = ids_len.max(1).saturating_add(params.max_tokens);
    if required > engine.max_context_len() {
        return Err(openai_error(
            StatusCode::BAD_REQUEST,
            "invalid_request_error",
            "context_length_exceeded",
            format!(
                "Prompt and requested output require {required} tokens, limit {}",
                engine.max_context_len()
            ),
        ));
    }
    if let Some(pages) = engine.try_reserve_chat(required) {
        return Ok(Some(pages));
    }
    let wait_budget = state.queue_wait_timeout();
    if !wait_budget.is_zero()
        && let Some(_wait_guard) = state.try_enter_admission_wait()
    {
        let deadline = tokio::time::Instant::now() + wait_budget;
        let mut backoff_ms = 5u64;
        loop {
            if state.is_draining() {
                return Err(ServerState::draining_response());
            }
            if let Some(pages) = engine.try_reserve_chat(required) {
                state
                    .metrics
                    .requests_queued_total
                    .fetch_add(1, Ordering::Relaxed);
                return Ok(Some(pages));
            }
            let now = tokio::time::Instant::now();
            if now >= deadline {
                break;
            }
            let sleep_dur = std::time::Duration::from_millis(backoff_ms)
                .min(deadline.saturating_duration_since(now));
            let drain_notified = state.drain_notify.notified();
            tokio::select! {
                biased;
                _ = drain_notified => return Err(ServerState::draining_response()),
                _ = tokio::time::sleep(sleep_dur) => {}
            }
            backoff_ms = (backoff_ms * 2).min(25);
        }
    }
    state
        .metrics
        .requests_rejected_busy
        .fetch_add(1, Ordering::Relaxed);
    Err((
        StatusCode::SERVICE_UNAVAILABLE,
        [(RETRY_AFTER, "1")],
        Json(json!({
            "error": {
                "type": "server_busy",
                "code": "server_busy",
                "message": "Insufficient available KV pages"
            }
        })),
    )
        .into_response())
}

#[allow(clippy::too_many_arguments)]
pub(super) fn spawn_generation_stream(
    state: Arc<ServerState>,
    engine: Arc<Engine>,
    batcher: Option<Arc<ContinuousBatcher>>,
    model_id: String,
    route_label: &'static str,
    ids: Vec<u32>,
    params: GenerateParams,
    tx: mpsc::UnboundedSender<TokenEvent>,
    cancel_worker: Arc<std::sync::atomic::AtomicBool>,
    failure_recorded: Arc<std::sync::atomic::AtomicBool>,
    permit: (OwnedSemaphorePermit, Option<OwnedSemaphorePermit>),
) -> oneshot::Receiver<Result<GenerationStats, String>> {
    let (stats_tx, stats_rx) = oneshot::channel::<Result<GenerationStats, String>>();
    let in_flight = state.enter_request();
    if let Some(batcher) = batcher
        && batcher_eligible_for_params(&params, state.suffix_batcher_enabled())
    {
        let reply_rx = batcher.submit_tokens(ids, params, Some(tx), Some(cancel_worker));
        tokio::spawn(async move {
            let res = match reply_rx.await {
                Ok(Ok((_, stats))) => Ok(stats),
                Ok(Err(e)) => Err(e.to_string()),
                Err(e) => Err(e.to_string()),
            };
            if let Err(ref msg) = res {
                state.record_worker_error_once(&model_id, route_label, msg, &failure_recorded);
            }
            // Release concurrency + KV permits before waking the SSE task so clients
            // reusing connections immediately on [DONE] never race stale permit drops.
            drop(permit);
            drop(in_flight);
            let _ = stats_tx.send(res);
        });
    } else {
        tokio::task::spawn_blocking(move || {
            let res = engine
                .generate_tokens_cancellable(&ids, &params, Some(tx), Some(cancel_worker))
                .map(|(_, s)| s)
                .map_err(|e| e.to_string());
            if let Err(ref msg) = res {
                state.record_worker_error_once(&model_id, route_label, msg, &failure_recorded);
            }
            drop(permit);
            drop(in_flight);
            let _ = stats_tx.send(res);
        });
    }
    stats_rx
}

pub(super) async fn send_sse_error_and_done(
    ev_tx: &mpsc::Sender<Result<Event, Infallible>>,
    message: &str,
    err_type: &str,
) {
    let chunk = json!({
        "error": {
            "message": message,
            "type": err_type,
        }
    });
    if ev_tx
        .send(Ok(Event::default().data(chunk.to_string())))
        .await
        .is_ok()
    {
        let _ = ev_tx.send(Ok(Event::default().data("[DONE]"))).await;
    }
}
