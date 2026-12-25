use std::convert::Infallible;
use std::sync::Arc;
use std::sync::atomic::Ordering;

use axum::Json;
use axum::extract::State;
use axum::http::StatusCode;
use axum::http::header::RETRY_AFTER;
use axum::response::sse::{Event, KeepAlive, Sse};
use axum::response::{IntoResponse, Response};
use base64::Engine as _;
use base64::engine::general_purpose::STANDARD as BASE64;
use dubu::serving::{
    ChatMessage, ContinuousBatcher, Engine, GenerateParams, GenerationStats, KvCompactionMode,
    KvCompactionParams, TokenEvent,
};
use serde::Deserialize;
use serde_json::{Value, json};
use tokio::sync::{OwnedSemaphorePermit, mpsc};
use uuid::Uuid;

use super::compact::*;
use super::error::openai_error;
use super::metrics::build_timings_json;
use super::parsing::*;
use super::state::*;
use super::tool_parsers::{
    Utf8StreamGuard, build_tool_prompt_instruction, normalize_tools, validate_response_format,
};
use super::utility::format_fim_prompt_from_engine;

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
pub(super) struct StreamOptions {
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

    #[allow(dead_code)]
    pub(crate) fn as_str(self) -> &'static str {
        match self {
            Self::Off => "off",
            Self::Low => "low",
            Self::Medium => "medium",
            Self::High => "high",
            Self::XHigh => "xhigh",
        }
    }
}

#[derive(Deserialize)]
pub(super) struct ChatCompletionReq {
    pub(super) model: Option<String>,
    pub(super) messages: Vec<ApiChatMessage>,
    #[serde(default)]
    pub(super) max_tokens: Option<usize>,
    #[serde(default)]
    pub(super) temperature: Option<f32>,
    #[serde(default)]
    pub(super) top_k: Option<usize>,
    #[serde(default)]
    pub(super) top_p: Option<f32>,
    #[serde(default)]
    pub(super) seed: Option<u64>,
    #[serde(default)]
    pub(super) stream: bool,
    #[serde(default)]
    pub(super) stream_options: Option<StreamOptions>,
    #[serde(default)]
    pub(super) stop: Option<StopParam>,
    #[serde(default)]
    pub(super) lora_adapter: Option<String>,
    #[serde(default)]
    pub(super) kv_compaction: Option<KvCompactionParams>,
    #[serde(default)]
    pub(super) reasoning_effort: Option<String>,
    #[serde(default)]
    pub(super) reasoning_format: Option<String>,
    #[serde(default)]
    pub(super) chat_template_kwargs: Option<Value>,
    #[serde(default)]
    pub(super) tools: Option<Vec<Value>>,
    #[serde(default)]
    pub(super) tool_choice: Option<Value>,
    #[serde(default)]
    pub(super) parallel_tool_calls: Option<bool>,
    #[serde(default)]
    pub(super) response_format: Option<Value>,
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

pub(super) fn reserve_kv_pages(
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
    let Some(pages) = engine.try_reserve_chat(required) else {
        return Err((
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
            .into_response());
    };
    Ok(Some(pages))
}

pub(super) async fn chat_completions(
    State(state): State<Arc<ServerState>>,
    Json(req): Json<ChatCompletionReq>,
) -> Response {
    let permit = match state.acquire_request_slot() {
        Ok(p) => p,
        Err(resp) => return resp,
    };
    if req.messages.is_empty() {
        return openai_error(
            StatusCode::BAD_REQUEST,
            "invalid_request_error",
            "empty_messages",
            "messages must not be empty",
        );
    }
    let temperature = req.temperature.unwrap_or(0.0);
    let top_p = req.top_p.unwrap_or(0.95);
    if let Err(err_resp) = validate_sampling_params(temperature, top_p) {
        return err_resp.into_response();
    }
    let stops = req.stop.map(StopParam::into_vec).unwrap_or_default();
    if let Err(err_resp) = validate_stops(&stops) {
        return err_resp.into_response();
    }
    let format_instr = match validate_response_format(req.response_format.as_ref()) {
        Ok(instr) => instr,
        Err((st, msg)) => {
            return openai_error(st, "invalid_request_error", "invalid_response_format", msg);
        }
    };
    if let Some(ref effort) = req.reasoning_effort
        && ReasoningEffortLevel::parse(effort).is_none()
    {
        return openai_error(
            StatusCode::BAD_REQUEST,
            "invalid_request_error",
            "invalid_reasoning_effort",
            format!("unsupported reasoning_effort '{effort}'"),
        );
    }
    let hide_reasoning = req
        .reasoning_format
        .as_deref()
        .is_some_and(|f| f.eq_ignore_ascii_case("none"));

    let (model_id, engine, batcher, lora_adapter) = match state
        .resolve_or_load_engine_and_lora(req.model.as_deref(), req.lora_adapter.as_deref())
        .await
    {
        Ok(v) => v,
        Err(e) => return e.into_response(),
    };
    let effort_level = resolve_request_reasoning_level(
        state.defaults.reasoning,
        req.reasoning_effort.as_deref(),
        req.chat_template_kwargs.as_ref(),
    );
    let use_reasoning = effort_level.is_enabled();
    let starts_in_think = use_reasoning && engine.tokenizer.reasoning_open_tag().is_some();

    let mut chat_messages: Vec<ChatMessage> = req
        .messages
        .into_iter()
        .map(ApiChatMessage::into_chat_message)
        .collect();
    let tools = normalize_tools(req.tools.as_deref());
    if let Some(instr) =
        build_tool_prompt_instruction(&tools, req.tool_choice.as_ref(), req.parallel_tool_calls)
    {
        inject_system_instruction(&mut chat_messages, &instr);
    }
    if let Some(instr) = format_instr.as_deref() {
        inject_system_instruction(&mut chat_messages, instr);
    }

    let prompt = engine.format_chat_with_reasoning(&chat_messages, use_reasoning);
    let params = GenerateParams {
        max_tokens: req
            .max_tokens
            .unwrap_or(state.server_cfg.default_max_tokens),
        temperature,
        top_k: req.top_k.unwrap_or(40),
        top_p,
        seed: req.seed.unwrap_or(42),
        speculative: state.defaults.speculative.clone(),
        lora_adapter,
        kv_compaction: req
            .kv_compaction
            .unwrap_or_else(|| state.defaults.kv_compaction.clone()),
        ..GenerateParams::default()
    };

    let ids = engine
        .tokenizer
        .encode(&prompt, engine.tokenizer.add_bos_token);
    let reservation = match reserve_kv_pages(&engine, ids.len(), &params) {
        Ok(r) => r,
        Err(resp) => return resp,
    };

    // Preserve backward compat when stream_options is omitted; honor explicit false.
    let emit_usage_chunk = req.stream_options.as_ref().is_none_or(|o| o.include_usage);

    if req.stream {
        return stream_chat_sse(
            state,
            engine,
            batcher,
            model_id,
            ids,
            params,
            stops,
            use_reasoning,
            starts_in_think,
            hide_reasoning,
            emit_usage_chunk,
            (permit, reservation),
        )
        .into_response();
    }

    let max_tokens = params.max_tokens;
    let _permits = (permit, reservation);
    let _in_flight = state.enter_request();
    let engine_for_decode = Arc::clone(&engine);
    let res = run_token_generation_with_timeout(&state, engine, batcher, ids, params).await;
    match res {
        Ok((raw_text, out_ids, stats)) => {
            state.metrics_registry.record_generation(&model_id, &stats);
            tracing::info!(
                route = "/v1/chat/completions",
                model = %model_id,
                prompt_tokens = stats.prompt_tokens,
                cached_tokens = stats.prefix_reused_tokens,
                generated_tokens = stats.generated_tokens,
                ttft_ms = stats.ttft_ms,
                prefill_tok_s = stats.prefill_tok_s,
                decode_tok_s = stats.decode_tok_s,
                "chat completion finished"
            );
            let now = epoch_secs();
            let req_id = format!("chatcmpl-dubu-{}", Uuid::new_v4().simple());
            let decode_text = if use_reasoning {
                engine_for_decode.tokenizer.decode(&out_ids, false)
            } else {
                raw_text
            };
            let (trimmed, hit_stop) = apply_stop_strings(&decode_text, &stops);
            let parsed = parse_assistant_output(&trimmed, starts_in_think);
            let finish_reason = if !parsed.tool_calls.is_empty() {
                "tool_calls"
            } else if !hit_stop && stats.generated_tokens >= max_tokens {
                "length"
            } else {
                "stop"
            };
            let mut msg = json!({
                "role": "assistant",
                "content": if parsed.content.is_empty() && !parsed.tool_calls.is_empty() {
                    Value::Null
                } else {
                    json!(parsed.content)
                },
            });
            if !hide_reasoning && let Some(reasoning) = parsed.reasoning_content {
                msg["reasoning_content"] = json!(reasoning);
            }
            if !parsed.tool_calls.is_empty() {
                msg["tool_calls"] = json!(parsed.tool_calls);
            }
            let timings = build_timings_json(&stats);
            Json(json!({
                "id": req_id,
                "object": "chat.completion",
                "created": now,
                "model": model_id,
                "choices": [{
                    "index": 0,
                    "message": msg,
                    "finish_reason": finish_reason,
                }],
                "usage": {
                    "prompt_tokens": stats.prompt_tokens,
                    "completion_tokens": stats.generated_tokens,
                    "total_tokens": stats.prompt_tokens + stats.generated_tokens,
                    "prompt_tokens_details": {
                        "cached_tokens": stats.prefix_reused_tokens,
                    },
                },
                "timings": timings,
                "dubu_stats": stats,
            }))
            .into_response()
        }
        Err(GenerationCallError::Timeout) => timeout_error_response(),
        Err(GenerationCallError::Other(e)) => {
            state.metrics_registry.record_model_failure(&model_id);
            let msg = e.to_string();
            let status = state.note_error("POST /v1/chat/completions", &msg);
            (
                status,
                Json(json!({"error": {"message": msg, "type": "server_error"}})),
            )
                .into_response()
        }
    }
}

#[allow(clippy::too_many_arguments)]
pub(super) fn stream_chat_sse(
    state: Arc<ServerState>,
    engine: Arc<Engine>,
    batcher: Option<Arc<ContinuousBatcher>>,
    model_id: String,
    ids: Vec<u32>,
    params: GenerateParams,
    stops: Vec<String>,
    use_reasoning: bool,
    starts_in_think: bool,
    hide_reasoning: bool,
    emit_usage_chunk: bool,
    permit: (OwnedSemaphorePermit, Option<OwnedSemaphorePermit>),
) -> impl IntoResponse {
    let (tx, mut rx) = mpsc::unbounded_channel::<TokenEvent>();
    let (stats_tx, stats_rx) =
        tokio::sync::oneshot::channel::<std::result::Result<GenerationStats, String>>();
    let (ev_tx, ev_rx) = mpsc::channel::<std::result::Result<Event, Infallible>>(64);
    let cancel = Arc::new(std::sync::atomic::AtomicBool::new(false));
    let cancel_worker = Arc::clone(&cancel);
    let now = epoch_secs();
    let req_id = format!("chatcmpl-dubu-{}", Uuid::new_v4().simple());
    let max_tokens = params.max_tokens;
    let state_err = Arc::clone(&state);
    let model_err = model_id.clone();
    let decoder = use_reasoning.then(|| Arc::clone(&engine));
    let in_flight = state.enter_request();
    let deadline = tokio::time::Instant::now() + state.request_timeout();

    if let Some(batcher) = batcher
        && !params.speculative.is_active()
        && params.kv_compaction.mode == KvCompactionMode::Off
    {
        let reply_rx = batcher.submit_tokens(ids, params, Some(tx), Some(cancel_worker));
        tokio::spawn(async move {
            let _permit = permit;
            let _in_flight = in_flight;
            match reply_rx.await {
                Ok(Ok((_, stats))) => {
                    let _ = stats_tx.send(Ok(stats));
                }
                Ok(Err(e)) => {
                    let msg = e.to_string();
                    state_err.metrics_registry.record_model_failure(&model_err);
                    state_err.note_error("POST /v1/chat/completions (stream)", &msg);
                    let _ = stats_tx.send(Err(msg));
                }
                Err(e) => {
                    let msg = e.to_string();
                    state_err.metrics_registry.record_model_failure(&model_err);
                    state_err.note_error("POST /v1/chat/completions (stream)", &msg);
                    let _ = stats_tx.send(Err(msg));
                }
            }
        });
    } else {
        tokio::task::spawn_blocking(move || {
            let _permit = permit;
            let _in_flight = in_flight;
            match engine.generate_tokens_cancellable(&ids, &params, Some(tx), Some(cancel_worker)) {
                Ok((_, stats)) => {
                    let _ = stats_tx.send(Ok(stats));
                }
                Err(e) => {
                    let msg = e.to_string();
                    state_err.metrics_registry.record_model_failure(&model_err);
                    state_err.note_error("POST /v1/chat/completions (stream)", &msg);
                    let _ = stats_tx.send(Err(msg));
                }
            }
        });
    }

    tokio::spawn(async move {
        let mut parser = SseStreamParser::new_with_think(stops, starts_in_think);
        let mut utf8 = Utf8StreamGuard::default();
        let mut stopped_by_seq = false;

        // OpenAI SSE spec: initial chunk carries assistant role.
        let init_chunk = json!({
            "id": req_id,
            "object": "chat.completion.chunk",
            "created": now,
            "model": model_id,
            "choices": [{
                "index": 0,
                "delta": { "role": "assistant", "content": "" },
                "finish_reason": Value::Null,
            }]
        });
        if ev_tx
            .send(Ok(Event::default().data(init_chunk.to_string())))
            .await
            .is_err()
        {
            cancel.store(true, Ordering::Relaxed);
            state
                .metrics
                .requests_cancelled
                .fetch_add(1, Ordering::Relaxed);
            return;
        }

        let send_step = |step: StreamStep| {
            let req_id = &req_id;
            let model_id = &model_id;
            let ev_tx = &ev_tx;
            async move {
                if (!hide_reasoning && !step.reasoning.is_empty()) || !step.content.is_empty() {
                    let mut delta = serde_json::Map::new();
                    if !hide_reasoning && !step.reasoning.is_empty() {
                        delta.insert("reasoning_content".into(), json!(step.reasoning));
                    }
                    if !step.content.is_empty() {
                        delta.insert("content".into(), json!(step.content));
                    }
                    let chunk = json!({
                        "id": req_id,
                        "object": "chat.completion.chunk",
                        "created": now,
                        "model": model_id,
                        "choices": [{
                            "index": 0,
                            "delta": Value::Object(delta),
                            "finish_reason": Value::Null,
                        }]
                    });
                    if ev_tx
                        .send(Ok(Event::default().data(chunk.to_string())))
                        .await
                        .is_err()
                    {
                        return false;
                    }
                }
                for tc in step.tool_deltas {
                    let start_chunk = json!({
                        "id": req_id,
                        "object": "chat.completion.chunk",
                        "created": now,
                        "model": model_id,
                        "choices": [{
                            "index": 0,
                            "delta": {
                                "tool_calls": [{
                                    "index": tc.index,
                                    "id": tc.id,
                                    "type": "function",
                                    "function": {
                                        "name": tc.name,
                                        "arguments": "",
                                    }
                                }]
                            },
                            "finish_reason": Value::Null,
                        }]
                    });
                    if ev_tx
                        .send(Ok(Event::default().data(start_chunk.to_string())))
                        .await
                        .is_err()
                    {
                        return false;
                    }
                    let arg_chunk = json!({
                        "id": req_id,
                        "object": "chat.completion.chunk",
                        "created": now,
                        "model": model_id,
                        "choices": [{
                            "index": 0,
                            "delta": {
                                "tool_calls": [{
                                    "index": tc.index,
                                    "function": {
                                        "arguments": tc.arguments,
                                    }
                                }]
                            },
                            "finish_reason": Value::Null,
                        }]
                    });
                    if ev_tx
                        .send(Ok(Event::default().data(arg_chunk.to_string())))
                        .await
                        .is_err()
                    {
                        return false;
                    }
                }
                true
            }
        };

        loop {
            tokio::select! {
                _ = ev_tx.closed() => {
                    cancel.store(true, Ordering::Relaxed);
                    state.metrics.requests_cancelled.fetch_add(1, Ordering::Relaxed);
                    return;
                }
                _ = tokio::time::sleep_until(deadline) => {
                    cancel.store(true, Ordering::Relaxed);
                    state.metrics.requests_timed_out.fetch_add(1, Ordering::Relaxed);
                    let timeout_chunk = json!({
                        "error": {
                            "message": "request timed out",
                            "type": "timeout_error",
                        }
                    });
                    if ev_tx.send(Ok(Event::default().data(timeout_chunk.to_string()))).await.is_ok() {
                        let _ = ev_tx.send(Ok(Event::default().data("[DONE]"))).await;
                    }
                    return;
                }
                maybe = rx.recv() => {
                    let Some(ev) = maybe else {
                        let tail = utf8.push_str("", true);
                        let step = parser.push_step(&tail, true);
                        let _ = send_step(step).await;
                        break;
                    };
                    let raw_piece = match &decoder {
                        Some(engine) if ev.text.is_empty() => {
                            let raw = engine.tokenizer.decode(&[ev.token_id], false);
                            if parser.is_channel_marker(&raw) { raw } else { ev.text }
                        }
                        _ => ev.text,
                    };
                    let safe_piece = utf8.push_str(&raw_piece, ev.finished);
                    let step = parser.push_step(&safe_piece, ev.finished);
                    let hit_stop = step.hit_stop;
                    if !send_step(step).await {
                        cancel.store(true, Ordering::Relaxed);
                        state.metrics.requests_cancelled.fetch_add(1, Ordering::Relaxed);
                        return;
                    }
                    if hit_stop {
                        stopped_by_seq = true;
                        cancel.store(true, Ordering::Relaxed);
                        break;
                    }
                    if ev.finished {
                        break;
                    }
                }
            }
        }
        let final_stats = tokio::select! {
            _ = ev_tx.closed() => {
                cancel.store(true, Ordering::Relaxed);
                state.metrics.requests_cancelled.fetch_add(1, Ordering::Relaxed);
                return;
            }
            _ = tokio::time::sleep_until(deadline) => {
                cancel.store(true, Ordering::Relaxed);
                state.metrics.requests_timed_out.fetch_add(1, Ordering::Relaxed);
                let timeout_chunk = json!({
                    "error": {
                        "message": "request timed out",
                        "type": "timeout_error",
                    }
                });
                if ev_tx.send(Ok(Event::default().data(timeout_chunk.to_string()))).await.is_ok() {
                    let _ = ev_tx.send(Ok(Event::default().data("[DONE]"))).await;
                }
                return;
            }
            res = stats_rx => res,
        };
        match final_stats {
            Ok(Ok(stats)) => {
                state.metrics_registry.record_generation(&model_id, &stats);
                tracing::info!(
                    route = "/v1/chat/completions",
                    stream = true,
                    model = %model_id,
                    prompt_tokens = stats.prompt_tokens,
                    cached_tokens = stats.prefix_reused_tokens,
                    generated_tokens = stats.generated_tokens,
                    ttft_ms = stats.ttft_ms,
                    prefill_tok_s = stats.prefill_tok_s,
                    decode_tok_s = stats.decode_tok_s,
                    "chat completion stream finished"
                );
                let finish_reason = if parser.saw_tool_calls {
                    "tool_calls"
                } else if !stopped_by_seq && stats.generated_tokens >= max_tokens {
                    "length"
                } else {
                    "stop"
                };
                let finish_chunk = json!({
                    "id": req_id,
                    "object": "chat.completion.chunk",
                    "created": now,
                    "model": model_id,
                    "choices": [{
                        "index": 0,
                        "delta": {},
                        "finish_reason": finish_reason,
                    }],
                });
                if ev_tx
                    .send(Ok(Event::default().data(finish_chunk.to_string())))
                    .await
                    .is_err()
                {
                    return;
                }
                if emit_usage_chunk {
                    let usage_chunk = json!({
                        "id": req_id,
                        "object": "chat.completion.chunk",
                        "created": now,
                        "model": model_id,
                        "choices": [],
                        "usage": {
                            "prompt_tokens": stats.prompt_tokens,
                            "completion_tokens": stats.generated_tokens,
                            "total_tokens": stats.prompt_tokens + stats.generated_tokens,
                            "prompt_tokens_details": {
                                "cached_tokens": stats.prefix_reused_tokens,
                            },
                        },
                        "timings": build_timings_json(&stats),
                    });
                    if ev_tx
                        .send(Ok(Event::default().data(usage_chunk.to_string())))
                        .await
                        .is_err()
                    {
                        return;
                    }
                }
                let _ = ev_tx.send(Ok(Event::default().data("[DONE]"))).await;
            }
            Ok(Err(err)) => {
                let err_chunk = json!({
                    "error": {
                        "message": err,
                        "type": "server_error",
                    }
                });
                if ev_tx
                    .send(Ok(Event::default().data(err_chunk.to_string())))
                    .await
                    .is_ok()
                {
                    let _ = ev_tx.send(Ok(Event::default().data("[DONE]"))).await;
                }
            }
            Err(_) => {
                let err_chunk = json!({
                    "error": {
                        "message": "generation stream terminated unexpectedly",
                        "type": "server_error",
                    }
                });
                if ev_tx
                    .send(Ok(Event::default().data(err_chunk.to_string())))
                    .await
                    .is_ok()
                {
                    let _ = ev_tx.send(Ok(Event::default().data("[DONE]"))).await;
                }
            }
        }
    });

    Sse::new(ReceiverStream(ev_rx)).keep_alive(KeepAlive::default())
}

#[derive(Deserialize)]
pub(super) struct CompletionReq {
    pub(super) model: Option<String>,
    pub(super) prompt: String,
    #[serde(default)]
    pub(super) suffix: Option<String>,
    #[serde(default)]
    pub(super) max_tokens: Option<usize>,
    #[serde(default)]
    pub(super) temperature: Option<f32>,
    #[serde(default)]
    pub(super) top_p: Option<f32>,
    #[serde(default)]
    pub(super) top_k: Option<usize>,
    #[serde(default)]
    pub(super) seed: Option<u64>,
    #[serde(default)]
    pub(super) stream: bool,
    #[serde(default)]
    pub(super) stream_options: Option<StreamOptions>,
    #[serde(default)]
    pub(super) stop: Option<StopParam>,
    #[serde(default)]
    pub(super) lora_adapter: Option<String>,
    #[serde(default)]
    pub(super) kv_compaction: Option<KvCompactionParams>,
}

pub(super) async fn openai_completions(
    State(state): State<Arc<ServerState>>,
    Json(req): Json<CompletionReq>,
) -> Response {
    let permit = match state.acquire_request_slot() {
        Ok(p) => p,
        Err(resp) => return resp,
    };
    let temperature = req.temperature.unwrap_or(0.0);
    let top_p = req.top_p.unwrap_or(1.0);
    if let Err(err_resp) = validate_sampling_params(temperature, top_p) {
        return err_resp.into_response();
    }
    let stops = req.stop.map(StopParam::into_vec).unwrap_or_default();
    if let Err(err_resp) = validate_stops(&stops) {
        return err_resp.into_response();
    }
    let (model_id, engine, batcher, lora_adapter) = match state
        .resolve_or_load_engine_and_lora(req.model.as_deref(), req.lora_adapter.as_deref())
        .await
    {
        Ok(v) => v,
        Err(e) => return e.into_response(),
    };
    let prompt_text = match req.suffix.as_deref() {
        Some(suf) if !suf.is_empty() => format_fim_prompt_from_engine(&engine, &req.prompt, suf),
        _ => req.prompt,
    };
    let max_tokens = req
        .max_tokens
        .unwrap_or(state.server_cfg.default_max_tokens);
    let params = GenerateParams {
        max_tokens,
        temperature,
        top_k: req.top_k.unwrap_or(40),
        top_p,
        seed: req.seed.unwrap_or(42),
        speculative: state.defaults.speculative.clone(),
        lora_adapter,
        kv_compaction: req
            .kv_compaction
            .unwrap_or_else(|| state.defaults.kv_compaction.clone()),
        ..GenerateParams::default()
    };
    let ids = engine
        .tokenizer
        .encode(&prompt_text, engine.tokenizer.add_bos_token);
    let reservation = match reserve_kv_pages(&engine, ids.len(), &params) {
        Ok(r) => r,
        Err(resp) => return resp,
    };

    if req.stream {
        let emit_usage_chunk = req.stream_options.as_ref().is_none_or(|o| o.include_usage);
        return stream_completion_sse(
            state,
            engine,
            batcher,
            model_id,
            ids,
            params,
            stops,
            emit_usage_chunk,
            (permit, reservation),
        )
        .into_response();
    }

    let _permits = (permit, reservation);
    let _in_flight = state.enter_request();
    let res = run_token_generation_with_timeout(&state, engine, batcher, ids, params).await;
    match res {
        Ok((raw_text, _ids, stats)) => {
            state.metrics_registry.record_generation(&model_id, &stats);
            tracing::info!(
                route = "/v1/completions",
                model = %model_id,
                prompt_tokens = stats.prompt_tokens,
                generated_tokens = stats.generated_tokens,
                ttft_ms = stats.ttft_ms,
                prefill_tok_s = stats.prefill_tok_s,
                decode_tok_s = stats.decode_tok_s,
                "completion finished"
            );
            let now = epoch_secs();
            let req_id = format!("cmpl-dubu-{}", Uuid::new_v4().simple());
            let (text, hit_stop) = apply_stop_strings(&raw_text, &stops);
            let finish_reason = if !hit_stop && stats.generated_tokens >= max_tokens {
                "length"
            } else {
                "stop"
            };
            Json(json!({
                "id": req_id,
                "object": "text_completion",
                "created": now,
                "model": model_id,
                "choices": [{
                    "index": 0,
                    "text": text,
                    "finish_reason": finish_reason,
                }],
                "usage": {
                    "prompt_tokens": stats.prompt_tokens,
                    "completion_tokens": stats.generated_tokens,
                    "total_tokens": stats.prompt_tokens + stats.generated_tokens,
                    "prompt_tokens_details": {
                        "cached_tokens": stats.prefix_reused_tokens,
                    },
                },
                "timings": build_timings_json(&stats),
                "dubu_stats": stats,
            }))
            .into_response()
        }
        Err(GenerationCallError::Timeout) => timeout_error_response(),
        Err(GenerationCallError::Other(e)) => {
            state.metrics_registry.record_model_failure(&model_id);
            let msg = e.to_string();
            let status = state.note_error("POST /v1/completions", &msg);
            (
                status,
                Json(json!({"error": {"message": msg, "type": "server_error"}})),
            )
                .into_response()
        }
    }
}

#[allow(clippy::too_many_arguments)]
fn stream_completion_sse(
    state: Arc<ServerState>,
    engine: Arc<Engine>,
    batcher: Option<Arc<ContinuousBatcher>>,
    model_id: String,
    ids: Vec<u32>,
    params: GenerateParams,
    stops: Vec<String>,
    emit_usage_chunk: bool,
    permit: (OwnedSemaphorePermit, Option<OwnedSemaphorePermit>),
) -> impl IntoResponse {
    let (tx, mut rx) = mpsc::unbounded_channel::<TokenEvent>();
    let (stats_tx, stats_rx) =
        tokio::sync::oneshot::channel::<std::result::Result<GenerationStats, String>>();
    let (ev_tx, ev_rx) = mpsc::channel::<std::result::Result<Event, Infallible>>(64);
    let cancel = Arc::new(std::sync::atomic::AtomicBool::new(false));
    let cancel_worker = Arc::clone(&cancel);
    let now = epoch_secs();
    let req_id = format!("cmpl-dubu-{}", Uuid::new_v4().simple());
    let max_tokens = params.max_tokens;
    let in_flight = state.enter_request();
    let deadline = tokio::time::Instant::now() + state.request_timeout();
    let state_err = Arc::clone(&state);
    let model_err = model_id.clone();

    if let Some(batcher) = batcher
        && !params.speculative.is_active()
        && params.kv_compaction.mode == KvCompactionMode::Off
    {
        let reply_rx = batcher.submit_tokens(ids, params, Some(tx), Some(cancel_worker));
        tokio::spawn(async move {
            let _permit = permit;
            let _in_flight = in_flight;
            let res = match reply_rx.await {
                Ok(Ok((_, stats))) => Ok(stats),
                Ok(Err(e)) => Err(e.to_string()),
                Err(e) => Err(e.to_string()),
            };
            if let Err(ref msg) = res {
                state_err.metrics_registry.record_model_failure(&model_err);
                state_err.note_error("POST /v1/completions (stream)", msg);
            }
            let _ = stats_tx.send(res);
        });
    } else {
        tokio::task::spawn_blocking(move || {
            let _permit = permit;
            let _in_flight = in_flight;
            let res = engine
                .generate_tokens_cancellable(&ids, &params, Some(tx), Some(cancel_worker))
                .map(|(_, s)| s)
                .map_err(|e| e.to_string());
            if let Err(ref msg) = res {
                state_err.metrics_registry.record_model_failure(&model_err);
                state_err.note_error("POST /v1/completions (stream)", msg);
            }
            let _ = stats_tx.send(res);
        });
    }

    tokio::spawn(async move {
        let mut utf8 = Utf8StreamGuard::default();
        let mut emitted = String::new();
        let mut hit_stop = false;
        loop {
            tokio::select! {
                _ = ev_tx.closed() => {
                    cancel.store(true, Ordering::Relaxed);
                    state.metrics.requests_cancelled.fetch_add(1, Ordering::Relaxed);
                    return;
                }
                _ = tokio::time::sleep_until(deadline) => {
                    cancel.store(true, Ordering::Relaxed);
                    state.metrics.requests_timed_out.fetch_add(1, Ordering::Relaxed);
                    let chunk = json!({"error": {"message": "request timed out", "type": "timeout_error"}});
                    if ev_tx.send(Ok(Event::default().data(chunk.to_string()))).await.is_ok() {
                        let _ = ev_tx.send(Ok(Event::default().data("[DONE]"))).await;
                    }
                    return;
                }
                maybe = rx.recv() => {
                    let Some(ev) = maybe else { break; };
                    let safe = utf8.push_str(&ev.text, ev.finished);
                    if !safe.is_empty() {
                        emitted.push_str(&safe);
                        let (clipped, stopped) = apply_stop_strings(&emitted, &stops);
                        if stopped {
                            let prev_len = emitted.len() - safe.len();
                            if clipped.len() > prev_len {
                                let chunk = json!({
                                    "id": req_id,
                                    "object": "text_completion",
                                    "created": now,
                                    "model": model_id,
                                    "choices": [{"index": 0, "text": &clipped[prev_len..], "finish_reason": Value::Null}],
                                });
                                let _ = ev_tx.send(Ok(Event::default().data(chunk.to_string()))).await;
                            }
                            hit_stop = true;
                            cancel.store(true, Ordering::Relaxed);
                            break;
                        }
                        let chunk = json!({
                            "id": req_id,
                            "object": "text_completion",
                            "created": now,
                            "model": model_id,
                            "choices": [{"index": 0, "text": safe, "finish_reason": Value::Null}],
                        });
                        if ev_tx.send(Ok(Event::default().data(chunk.to_string()))).await.is_err() {
                            cancel.store(true, Ordering::Relaxed);
                            state.metrics.requests_cancelled.fetch_add(1, Ordering::Relaxed);
                            return;
                        }
                    }
                    if ev.finished {
                        break;
                    }
                }
            }
        }
        if let Ok(Ok(Ok(stats))) = tokio::time::timeout_at(deadline, stats_rx).await {
            state.metrics_registry.record_generation(&model_id, &stats);
            let finish_reason = if !hit_stop && stats.generated_tokens >= max_tokens {
                "length"
            } else {
                "stop"
            };
            let finish_chunk = json!({
                "id": req_id,
                "object": "text_completion",
                "created": now,
                "model": model_id,
                "choices": [{"index": 0, "text": "", "finish_reason": finish_reason}],
            });
            if ev_tx
                .send(Ok(Event::default().data(finish_chunk.to_string())))
                .await
                .is_err()
            {
                return;
            }
            if emit_usage_chunk {
                let usage_chunk = json!({
                    "id": req_id,
                    "object": "text_completion",
                    "created": now,
                    "model": model_id,
                    "choices": [],
                    "usage": {
                        "prompt_tokens": stats.prompt_tokens,
                        "completion_tokens": stats.generated_tokens,
                        "total_tokens": stats.prompt_tokens + stats.generated_tokens,
                        "prompt_tokens_details": {
                            "cached_tokens": stats.prefix_reused_tokens,
                        },
                    },
                    "timings": build_timings_json(&stats),
                });
                let _ = ev_tx
                    .send(Ok(Event::default().data(usage_chunk.to_string())))
                    .await;
            }
        }
        let _ = ev_tx.send(Ok(Event::default().data("[DONE]"))).await;
    });

    Sse::new(ReceiverStream(ev_rx)).keep_alive(KeepAlive::default())
}

#[derive(Deserialize)]
pub(super) struct EmbeddingReq {
    pub(super) model: Option<String>,
    pub(super) input: Value,
    #[serde(default)]
    pub(super) dimensions: Option<usize>,
    #[serde(default)]
    pub(super) encoding_format: Option<String>,
}

fn truncate_and_normalize(
    mut vec: Vec<f32>,
    dimensions: Option<usize>,
) -> Result<Vec<f32>, String> {
    if let Some(d) = dimensions {
        if d == 0 || d > vec.len() {
            return Err(format!(
                "dimensions ({d}) must be between 1 and {}",
                vec.len()
            ));
        }
        vec.truncate(d);
        let norm: f32 = vec.iter().map(|x| x * x).sum::<f32>().sqrt();
        if norm > 0.0 && norm.is_finite() {
            for x in &mut vec {
                *x /= norm;
            }
        }
    }
    Ok(vec)
}

fn encode_embedding_f32_base64(vec: &[f32]) -> String {
    let mut bytes = Vec::with_capacity(vec.len() * 4);
    for &x in vec {
        bytes.extend_from_slice(&x.to_le_bytes());
    }
    BASE64.encode(bytes)
}

pub(super) async fn embeddings(
    State(state): State<Arc<ServerState>>,
    Json(req): Json<EmbeddingReq>,
) -> Response {
    let permit = match state.acquire_request_slot() {
        Ok(p) => p,
        Err(resp) => return resp,
    };
    let as_base64 = match req.encoding_format.as_deref() {
        None | Some("float") => false,
        Some("base64") => true,
        Some(other) => {
            return openai_error(
                StatusCode::BAD_REQUEST,
                "invalid_request_error",
                "invalid_encoding_format",
                format!("unsupported encoding_format '{other}' (expected 'float' or 'base64')"),
            );
        }
    };
    if req.dimensions == Some(0) {
        return openai_error(
            StatusCode::BAD_REQUEST,
            "invalid_request_error",
            "invalid_dimensions",
            "dimensions must be >= 1",
        );
    }
    let (model_id, engine) = match state.resolve_or_load_slot(req.model.as_deref()).await {
        Ok((id, eng, _)) => (id, eng),
        Err(e) => return e.into_response(),
    };

    enum EmbInput {
        Text(String),
        Tokens(Vec<u32>),
    }
    let items: Vec<EmbInput> = match req.input {
        Value::String(s) => vec![EmbInput::Text(s)],
        Value::Array(arr) if arr.iter().all(|v| v.as_u64().is_some()) && !arr.is_empty() => {
            let ids: Vec<u32> = arr
                .into_iter()
                .filter_map(|v| v.as_u64().and_then(|n| u32::try_from(n).ok()))
                .collect();
            vec![EmbInput::Tokens(ids)]
        }
        Value::Array(arr) => arr
            .into_iter()
            .filter_map(|v| match v {
                Value::String(s) => Some(EmbInput::Text(s)),
                Value::Array(sub) if sub.iter().all(|x| x.as_u64().is_some()) => {
                    Some(EmbInput::Tokens(
                        sub.into_iter()
                            .filter_map(|x| x.as_u64().and_then(|n| u32::try_from(n).ok()))
                            .collect(),
                    ))
                }
                _ => None,
            })
            .collect(),
        _ => Vec::new(),
    };
    if items.is_empty() {
        return openai_error(
            StatusCode::BAD_REQUEST,
            "invalid_request_error",
            "empty_embedding_input",
            "empty embedding input",
        );
    }

    let mut prompt_tokens = 0usize;
    let mut texts = Vec::with_capacity(items.len());
    for item in items {
        match item {
            EmbInput::Text(t) => {
                prompt_tokens += engine
                    .tokenizer
                    .encode(&t, engine.tokenizer.add_bos_token)
                    .len();
                texts.push(t);
            }
            EmbInput::Tokens(ids) => {
                prompt_tokens += ids.len();
                texts.push(engine.tokenizer.decode(&ids, false));
            }
        }
    }

    let dims = req.dimensions;
    let in_flight = state.enter_request();
    let timeout = state.request_timeout();
    let fut = tokio::task::spawn_blocking(move || -> anyhow::Result<Vec<Vec<f32>>> {
        let _permit = permit;
        let _in_flight = in_flight;
        let mut out = Vec::with_capacity(texts.len());
        for t in &texts {
            let v = engine.embed(t)?;
            let adj = truncate_and_normalize(v, dims).map_err(anyhow::Error::msg)?;
            out.push(adj);
        }
        Ok(out)
    });

    match tokio::time::timeout(timeout, fut).await {
        Ok(Ok(Ok(vecs))) => {
            let data: Vec<Value> = vecs
                .into_iter()
                .enumerate()
                .map(|(idx, emb)| {
                    let payload = if as_base64 {
                        Value::String(encode_embedding_f32_base64(&emb))
                    } else {
                        json!(emb)
                    };
                    json!({
                        "object": "embedding",
                        "index": idx,
                        "embedding": payload,
                    })
                })
                .collect();
            Json(json!({
                "object": "list",
                "data": data,
                "model": model_id,
                "usage": {
                    "prompt_tokens": prompt_tokens,
                    "total_tokens": prompt_tokens,
                }
            }))
            .into_response()
        }
        Ok(Ok(Err(e))) => {
            let msg = e.to_string();
            if msg.starts_with("dimensions (") {
                return openai_error(
                    StatusCode::BAD_REQUEST,
                    "invalid_request_error",
                    "invalid_dimensions",
                    msg,
                );
            }
            let status = state.note_error("POST /v1/embeddings", &msg);
            (
                status,
                Json(json!({"error": {"message": msg, "type": "server_error"}})),
            )
                .into_response()
        }
        Ok(Err(e)) => {
            state
                .metrics
                .requests_failed
                .fetch_add(1, Ordering::Relaxed);
            openai_error(
                StatusCode::INTERNAL_SERVER_ERROR,
                "server_error",
                "embedding_task_failed",
                e.to_string(),
            )
        }
        Err(_) => {
            state
                .metrics
                .requests_timed_out
                .fetch_add(1, Ordering::Relaxed);
            timeout_error_response()
        }
    }
}
