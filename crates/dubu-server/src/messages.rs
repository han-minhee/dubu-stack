use std::sync::Arc;
use std::sync::atomic::{AtomicBool, Ordering};

use axum::Json;
use axum::extract::State;
use axum::http::StatusCode;
use axum::response::sse::{Event, KeepAlive, Sse};
use axum::response::{IntoResponse, Response};
use dubu::serving::{ChatMessage, GenerateParams, GenerationStats, KvCompactionMode, TokenEvent};
use serde::Deserialize;
use serde_json::{Value, json};
use tokio::sync::mpsc;
use uuid::Uuid;

use crate::compact::ReceiverStream;
use crate::error::anthropic_error;
use crate::handlers::{inject_system_instruction, reserve_kv_pages};
use crate::parsing::{
    SseStreamParser, apply_stop_strings_with_match, parse_assistant_output, validate_stops,
};
use crate::state::{GenerationCallError, ServerState, run_token_generation_with_timeout};
use crate::tool_parsers::{Utf8StreamGuard, build_tool_prompt_instruction, normalize_tools};

#[derive(Debug, Deserialize)]
pub(crate) struct MessagesReq {
    #[serde(default)]
    pub model: Option<String>,
    pub max_tokens: usize,
    #[serde(default)]
    pub system: Option<Value>,
    pub messages: Vec<AnthropicMessage>,
    #[serde(default)]
    pub temperature: Option<f32>,
    #[serde(default)]
    pub top_p: Option<f32>,
    #[serde(default)]
    pub top_k: Option<usize>,
    #[serde(default)]
    pub stop_sequences: Vec<String>,
    #[serde(default)]
    pub stream: bool,
    #[serde(default)]
    pub metadata: Option<Value>,
    #[serde(default)]
    pub thinking: Option<Value>,
    #[serde(default)]
    pub tools: Option<Vec<Value>>,
    #[serde(default)]
    pub tool_choice: Option<Value>,
    #[serde(default)]
    pub lora_adapter: Option<String>,
}

#[derive(Debug, Deserialize)]
pub(crate) struct CountTokensReq {
    #[serde(default)]
    pub model: Option<String>,
    #[serde(default)]
    pub system: Option<Value>,
    pub messages: Vec<AnthropicMessage>,
    #[serde(default)]
    pub tools: Option<Vec<Value>>,
    #[serde(default)]
    pub tool_choice: Option<Value>,
    #[serde(default)]
    pub thinking: Option<Value>,
}

#[derive(Debug, Deserialize)]
pub(crate) struct AnthropicMessage {
    pub role: String,
    pub content: Value,
}

fn extract_system_text(value: &Value) -> String {
    match value {
        Value::String(s) => s.clone(),
        Value::Array(items) => items
            .iter()
            .filter_map(|item| {
                if item.get("type").and_then(Value::as_str) == Some("text") {
                    item.get("text").and_then(Value::as_str)
                } else {
                    item.as_str()
                }
            })
            .collect::<Vec<_>>()
            .join("\n"),
        Value::Null => String::new(),
        other => other.to_string(),
    }
}

fn expand_anthropic_message(msg: &AnthropicMessage, out: &mut Vec<ChatMessage>) {
    match &msg.content {
        Value::String(s) => {
            out.push(ChatMessage {
                role: msg.role.clone(),
                content: s.clone(),
            });
        }
        Value::Array(items) => {
            let mut text_parts = Vec::new();
            let mut tool_results = Vec::new();
            for item in items {
                let kind = item.get("type").and_then(Value::as_str).unwrap_or("");
                match kind {
                    "text" => {
                        if let Some(t) = item.get("text").and_then(Value::as_str) {
                            text_parts.push(t.to_owned());
                        }
                    }
                    "thinking" => {
                        if let Some(t) = item.get("thinking").and_then(Value::as_str) {
                            text_parts.push(format!("<think>{t}</think>"));
                        }
                    }
                    "redacted_thinking" => {
                        // Preserve turn integrity without leaking opaque blob.
                    }
                    "tool_use" => {
                        let name = item.get("name").and_then(Value::as_str).unwrap_or("tool");
                        let input = item.get("input").cloned().unwrap_or_else(|| json!({}));
                        text_parts.push(format!(
                            "<tool_call>{}</tool_call>",
                            json!({"name": name, "arguments": input})
                        ));
                    }
                    "tool_result" => {
                        let id = item
                            .get("tool_use_id")
                            .and_then(Value::as_str)
                            .unwrap_or("tool");
                        let body = item
                            .get("content")
                            .map_or_else(String::new, extract_system_text);
                        tool_results.push(ChatMessage {
                            role: "tool".to_owned(),
                            content: format!("[tool:{id}] {body}"),
                        });
                    }
                    _ => {
                        if let Some(s) = item.as_str() {
                            text_parts.push(s.to_owned());
                        }
                    }
                }
            }
            if !text_parts.is_empty() {
                out.push(ChatMessage {
                    role: msg.role.clone(),
                    content: text_parts.join("\n"),
                });
            }
            out.extend(tool_results);
        }
        Value::Null => {}
        other => {
            out.push(ChatMessage {
                role: msg.role.clone(),
                content: other.to_string(),
            });
        }
    }
}

fn resolve_thinking_enabled(thinking: Option<&Value>, default_reasoning: bool) -> bool {
    let Some(obj) = thinking.and_then(Value::as_object) else {
        return default_reasoning;
    };
    match obj.get("type").and_then(Value::as_str) {
        Some("enabled" | "adaptive") => true,
        Some("disabled") => false,
        _ => default_reasoning,
    }
}

fn build_anthropic_chat(
    system: Option<&Value>,
    messages: &[AnthropicMessage],
    tools: Option<&[Value]>,
    tool_choice: Option<&Value>,
) -> Vec<ChatMessage> {
    let mut chat_msgs = Vec::with_capacity(messages.len() + 1);
    if let Some(sys) = system {
        let sys_text = extract_system_text(sys);
        if !sys_text.is_empty() {
            chat_msgs.push(ChatMessage {
                role: "system".to_owned(),
                content: sys_text,
            });
        }
    }
    let normalized = normalize_tools(tools);
    if let Some(instr) = build_tool_prompt_instruction(&normalized, tool_choice, None) {
        inject_system_instruction(&mut chat_msgs, &instr);
    }
    for msg in messages {
        expand_anthropic_message(msg, &mut chat_msgs);
    }
    chat_msgs
}

pub(crate) async fn count_tokens_handler(
    State(state): State<Arc<ServerState>>,
    Json(req): Json<CountTokensReq>,
) -> Response {
    if req.messages.is_empty() {
        return anthropic_error(
            StatusCode::BAD_REQUEST,
            "invalid_request_error",
            "messages must not be empty",
        );
    }
    let (_, engine, _) = match state.resolve_or_load_slot(req.model.as_deref()).await {
        Ok(v) => v,
        Err((st, Json(v))) => {
            let msg = v["error"]["message"].as_str().unwrap_or("model error");
            let kind = if st == StatusCode::NOT_FOUND {
                "not_found_error"
            } else {
                "api_error"
            };
            return anthropic_error(st, kind, msg);
        }
    };
    let use_reasoning = resolve_thinking_enabled(req.thinking.as_ref(), state.defaults.reasoning);
    let chat_msgs = build_anthropic_chat(
        req.system.as_ref(),
        &req.messages,
        req.tools.as_deref(),
        req.tool_choice.as_ref(),
    );
    let prompt = engine.format_chat_with_reasoning(&chat_msgs, use_reasoning);
    let input_tokens = engine
        .tokenizer
        .encode(&prompt, engine.tokenizer.add_bos_token)
        .len();
    (
        StatusCode::OK,
        Json(json!({ "input_tokens": input_tokens })),
    )
        .into_response()
}

pub(crate) async fn messages_handler(
    State(state): State<Arc<ServerState>>,
    Json(req): Json<MessagesReq>,
) -> Response {
    if req.max_tokens == 0 {
        return anthropic_error(
            StatusCode::BAD_REQUEST,
            "invalid_request_error",
            "max_tokens must be >= 1",
        );
    }
    if req.messages.is_empty() {
        return anthropic_error(
            StatusCode::BAD_REQUEST,
            "invalid_request_error",
            "messages must not be empty",
        );
    }
    let temperature = req.temperature.unwrap_or(0.0);
    let top_p = req.top_p.unwrap_or(0.95);
    if crate::state::validate_sampling_params(temperature, top_p).is_err() {
        return anthropic_error(
            StatusCode::BAD_REQUEST,
            "invalid_request_error",
            "invalid temperature or top_p",
        );
    }
    let stops = req.stop_sequences;
    if let Err((st, Json(v))) = validate_stops(&stops) {
        let msg = v["error"]["message"]
            .as_str()
            .unwrap_or("invalid stop_sequences");
        return anthropic_error(st, "invalid_request_error", msg);
    }
    let _ = req.metadata;

    let permit = match state.acquire_request_slot() {
        Ok(p) => p,
        Err(_) => {
            return anthropic_error(
                StatusCode::TOO_MANY_REQUESTS,
                "overloaded_error",
                "server busy: max_concurrent_requests reached",
            );
        }
    };
    let (model_id, engine, batcher, lora_adapter) = match state
        .resolve_or_load_engine_and_lora(req.model.as_deref(), req.lora_adapter.as_deref())
        .await
    {
        Ok(v) => v,
        Err((st, Json(v))) => {
            let msg = v["error"]["message"].as_str().unwrap_or("model error");
            let kind = if st == StatusCode::NOT_FOUND {
                "not_found_error"
            } else {
                "api_error"
            };
            return anthropic_error(st, kind, msg);
        }
    };

    let use_reasoning = resolve_thinking_enabled(req.thinking.as_ref(), state.defaults.reasoning);
    let starts_in_think = use_reasoning && engine.tokenizer.reasoning_open_tag().is_some();
    let chat_msgs = build_anthropic_chat(
        req.system.as_ref(),
        &req.messages,
        req.tools.as_deref(),
        req.tool_choice.as_ref(),
    );
    let prompt = engine.format_chat_with_reasoning(&chat_msgs, use_reasoning);
    let params = GenerateParams {
        max_tokens: req.max_tokens,
        temperature,
        top_k: req.top_k.unwrap_or(40),
        top_p,
        seed: 42,
        speculative: state.defaults.speculative.clone(),
        lora_adapter,
        kv_compaction: state.defaults.kv_compaction.clone(),
        ..GenerateParams::default()
    };

    let prompt_ids = engine
        .tokenizer
        .encode(&prompt, engine.tokenizer.add_bos_token);
    let reservation = match reserve_kv_pages(&engine, prompt_ids.len(), &params) {
        Ok(r) => r,
        Err(resp) => {
            let st = resp.status();
            let err_type = if st == StatusCode::SERVICE_UNAVAILABLE {
                "overloaded_error"
            } else {
                "invalid_request_error"
            };
            return anthropic_error(
                st,
                err_type,
                "context length exceeded or KV pages unavailable",
            );
        }
    };

    let msg_id = format!("msg_{}", Uuid::new_v4().simple());
    if !req.stream {
        let _permits = (permit, reservation);
        let _in_flight = state.enter_request();
        let engine_for_decode = Arc::clone(&engine);
        return match run_token_generation_with_timeout(&state, engine, batcher, prompt_ids, params)
            .await
        {
            Ok((raw_text, out_ids, stats)) => {
                state.metrics_registry.record_generation(&model_id, &stats);
                tracing::info!(
                    route = "/v1/messages",
                    model = %model_id,
                    input_tokens = stats.prompt_tokens,
                    cache_read_input_tokens = stats.prefix_reused_tokens,
                    output_tokens = stats.generated_tokens,
                    ttft_ms = stats.ttft_ms,
                    "anthropic message finished"
                );
                let decode_text = if use_reasoning {
                    engine_for_decode.tokenizer.decode(&out_ids, false)
                } else {
                    raw_text
                };
                let (text, matched_stop) = apply_stop_strings_with_match(&decode_text, &stops);
                let parsed = parse_assistant_output(&text, starts_in_think);
                let mut content_blocks = Vec::new();
                if let Some(reasoning) = parsed.reasoning_content {
                    content_blocks.push(json!({
                        "type": "thinking",
                        "thinking": reasoning,
                        "signature": "",
                    }));
                }
                if !parsed.content.is_empty()
                    || (content_blocks.is_empty() && parsed.tool_calls.is_empty())
                {
                    content_blocks.push(json!({
                        "type": "text",
                        "text": parsed.content,
                    }));
                }
                for tc in &parsed.tool_calls {
                    let args_str = tc["function"]["arguments"].as_str().unwrap_or("{}");
                    let input_obj =
                        serde_json::from_str::<Value>(args_str).unwrap_or_else(|_| json!({}));
                    content_blocks.push(json!({
                        "type": "tool_use",
                        "id": tc["id"],
                        "name": tc["function"]["name"],
                        "input": input_obj,
                    }));
                }
                let stop_reason = if !parsed.tool_calls.is_empty() {
                    "tool_use"
                } else if matched_stop.is_some() {
                    "stop_sequence"
                } else if stats.generated_tokens >= req.max_tokens {
                    "max_tokens"
                } else {
                    "end_turn"
                };
                (
                    StatusCode::OK,
                    Json(json!({
                        "id": msg_id,
                        "type": "message",
                        "role": "assistant",
                        "content": content_blocks,
                        "model": model_id,
                        "stop_reason": stop_reason,
                        "stop_sequence": matched_stop.map(Value::String).unwrap_or(Value::Null),
                        "usage": {
                            "input_tokens": stats.prompt_tokens,
                            "output_tokens": stats.generated_tokens,
                            "cache_creation_input_tokens": 0,
                            "cache_read_input_tokens": stats.prefix_reused_tokens,
                        }
                    })),
                )
                    .into_response()
            }
            Err(GenerationCallError::Timeout) => anthropic_error(
                StatusCode::GATEWAY_TIMEOUT,
                "api_error",
                "request timed out",
            ),
            Err(GenerationCallError::Other(err)) => {
                state.metrics_registry.record_model_failure(&model_id);
                anthropic_error(
                    StatusCode::INTERNAL_SERVER_ERROR,
                    "api_error",
                    err.to_string(),
                )
            }
        };
    }

    let prompt_tokens = prompt_ids.len();
    let (tok_tx, mut tok_rx) = mpsc::unbounded_channel::<TokenEvent>();
    let (stats_tx, stats_rx) =
        tokio::sync::oneshot::channel::<std::result::Result<GenerationStats, String>>();
    let cancel = Arc::new(AtomicBool::new(false));
    let cancel_worker = Arc::clone(&cancel);
    let in_flight = state.enter_request();
    let state_err = Arc::clone(&state);
    let model_err = model_id.clone();
    let decoder = use_reasoning.then(|| Arc::clone(&engine));
    let deadline = tokio::time::Instant::now() + state.request_timeout();
    let max_tokens = params.max_tokens;

    if let Some(batcher) = batcher
        && !params.speculative.is_active()
        && params.kv_compaction.mode == KvCompactionMode::Off
    {
        let reply_rx = batcher.submit_tokens(prompt_ids, params, Some(tok_tx), Some(cancel_worker));
        tokio::spawn(async move {
            let _permits = (permit, reservation);
            let _in_flight = in_flight;
            match reply_rx.await {
                Ok(Ok((_, stats))) => {
                    let _ = stats_tx.send(Ok(stats));
                }
                Ok(Err(e)) => {
                    let msg = e.to_string();
                    state_err.metrics_registry.record_model_failure(&model_err);
                    state_err.note_error("POST /v1/messages (stream)", &msg);
                    let _ = stats_tx.send(Err(msg));
                }
                Err(_) => {
                    state_err.metrics_registry.record_model_failure(&model_err);
                    let _ = stats_tx.send(Err("generation worker dropped".to_owned()));
                }
            }
        });
    } else {
        tokio::task::spawn_blocking(move || {
            let _permits = (permit, reservation);
            let _in_flight = in_flight;
            let res = engine
                .generate_tokens_cancellable(
                    &prompt_ids,
                    &params,
                    Some(tok_tx),
                    Some(cancel_worker),
                )
                .map(|(_, stats)| stats)
                .map_err(|e| {
                    let msg = e.to_string();
                    state_err.metrics_registry.record_model_failure(&model_err);
                    state_err.note_error("POST /v1/messages (stream)", &msg);
                    msg
                });
            let _ = stats_tx.send(res);
        });
    }

    let (sse_tx, sse_rx) =
        mpsc::channel::<std::result::Result<Event, std::convert::Infallible>>(64);
    tokio::spawn(async move {
        let cancel_on_drop = CancelGuard(Arc::clone(&cancel));
        let send = |event: &str, data: Value| {
            let tx = sse_tx.clone();
            let ev = event.to_owned();
            async move {
                tx.send(Ok(Event::default().event(ev).data(data.to_string())))
                    .await
                    .is_ok()
            }
        };

        if !send(
            "message_start",
            json!({
                "type": "message_start",
                "message": {
                    "id": msg_id,
                    "type": "message",
                    "role": "assistant",
                    "content": [],
                    "model": model_id,
                    "stop_reason": Value::Null,
                    "stop_sequence": Value::Null,
                    "usage": {
                        "input_tokens": prompt_tokens,
                        "output_tokens": 0,
                        "cache_creation_input_tokens": 0,
                        "cache_read_input_tokens": 0
                    }
                }
            }),
        )
        .await
        {
            cancel.store(true, Ordering::Relaxed);
            state
                .metrics
                .requests_cancelled
                .fetch_add(1, Ordering::Relaxed);
            return;
        }

        let mut parser = SseStreamParser::new_with_think(stops, starts_in_think);
        let mut utf8 = Utf8StreamGuard::default();
        let mut next_block_idx = 0usize;
        let mut open_block: Option<(usize, &'static str)> = None;
        let mut matched_stop: Option<String> = None;
        let mut saw_any_block = false;

        loop {
            tokio::select! {
                _ = sse_tx.closed() => {
                    cancel.store(true, Ordering::Relaxed);
                    state.metrics.requests_cancelled.fetch_add(1, Ordering::Relaxed);
                    return;
                }
                _ = tokio::time::sleep_until(deadline) => {
                    cancel.store(true, Ordering::Relaxed);
                    state.metrics.requests_timed_out.fetch_add(1, Ordering::Relaxed);
                    let _ = send_anthropic_event(&sse_tx, "error", json!({
                        "type": "error",
                        "error": { "type": "api_error", "message": "request timed out" }
                    })).await;
                    return;
                }
                maybe = tok_rx.recv() => {
                    let Some(ev) = maybe else {
                        let tail = utf8.push_str("", true);
                        let step = parser.push_step(&tail, true);
                        if !emit_anthropic_step(&sse_tx, step, &mut open_block, &mut next_block_idx, &mut saw_any_block).await {
                            cancel.store(true, Ordering::Relaxed);
                            state.metrics.requests_cancelled.fetch_add(1, Ordering::Relaxed);
                            return;
                        }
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
                    let hit = step.hit_stop;
                    if let Some(ref s) = step.stop_sequence {
                        matched_stop = Some(s.clone());
                    }
                    if !emit_anthropic_step(&sse_tx, step, &mut open_block, &mut next_block_idx, &mut saw_any_block).await {
                        cancel.store(true, Ordering::Relaxed);
                        state.metrics.requests_cancelled.fetch_add(1, Ordering::Relaxed);
                        return;
                    }
                    if hit {
                        cancel.store(true, Ordering::Relaxed);
                        break;
                    }
                    if ev.finished {
                        break;
                    }
                }
            }
        }

        if !saw_any_block {
            let idx = next_block_idx;
            if !send_anthropic_event(
                &sse_tx,
                "content_block_start",
                json!({
                    "type": "content_block_start",
                    "index": idx,
                    "content_block": { "type": "text", "text": "" }
                }),
            )
            .await
            {
                return;
            }
            open_block = Some((idx, "text"));
        }
        if !close_anthropic_block(&sse_tx, &mut open_block).await {
            return;
        }

        let stats_res = tokio::select! {
            _ = sse_tx.closed() => {
                cancel.store(true, Ordering::Relaxed);
                state.metrics.requests_cancelled.fetch_add(1, Ordering::Relaxed);
                return;
            }
            _ = tokio::time::sleep_until(deadline) => {
                cancel.store(true, Ordering::Relaxed);
                state.metrics.requests_timed_out.fetch_add(1, Ordering::Relaxed);
                let _ = send_anthropic_event(&sse_tx, "error", json!({
                    "type": "error",
                    "error": { "type": "api_error", "message": "request timed out" }
                })).await;
                return;
            }
            res = stats_rx => res,
        };

        let (output_tokens, cached_tokens) = match stats_res {
            Ok(Ok(stats)) => {
                state.metrics_registry.record_generation(&model_id, &stats);
                (stats.generated_tokens, stats.prefix_reused_tokens)
            }
            Ok(Err(err)) => {
                let _ = send(
                    "error",
                    json!({
                        "type": "error",
                        "error": { "type": "api_error", "message": err }
                    }),
                )
                .await;
                return;
            }
            Err(_) => {
                let _ = send(
                    "error",
                    json!({
                        "type": "error",
                        "error": { "type": "api_error", "message": "generation stream terminated unexpectedly" }
                    }),
                )
                .await;
                return;
            }
        };

        let stop_reason = if parser.saw_tool_calls {
            "tool_use"
        } else if matched_stop.is_some() {
            "stop_sequence"
        } else if output_tokens >= max_tokens {
            "max_tokens"
        } else {
            "end_turn"
        };
        let _ = send(
            "message_delta",
            json!({
                "type": "message_delta",
                "delta": {
                    "stop_reason": stop_reason,
                    "stop_sequence": matched_stop.map(Value::String).unwrap_or(Value::Null),
                },
                "usage": {
                    "output_tokens": output_tokens,
                    "cache_creation_input_tokens": 0,
                    "cache_read_input_tokens": cached_tokens,
                }
            }),
        )
        .await;
        let _ = send("message_stop", json!({ "type": "message_stop" })).await;
        drop(cancel_on_drop);
    });

    Sse::new(ReceiverStream(sse_rx))
        .keep_alive(KeepAlive::default())
        .into_response()
}

struct CancelGuard(Arc<AtomicBool>);

impl Drop for CancelGuard {
    fn drop(&mut self) {
        self.0.store(true, Ordering::Relaxed);
    }
}

async fn send_anthropic_event(
    tx: &mpsc::Sender<std::result::Result<Event, std::convert::Infallible>>,
    event: &str,
    data: Value,
) -> bool {
    tx.send(Ok(Event::default().event(event).data(data.to_string())))
        .await
        .is_ok()
}

async fn close_anthropic_block(
    tx: &mpsc::Sender<std::result::Result<Event, std::convert::Infallible>>,
    open: &mut Option<(usize, &'static str)>,
) -> bool {
    let Some((idx, kind)) = open.take() else {
        return true;
    };
    if kind == "thinking"
        && !send_anthropic_event(
            tx,
            "content_block_delta",
            json!({
                "type": "content_block_delta",
                "index": idx,
                "delta": { "type": "signature_delta", "signature": "" }
            }),
        )
        .await
    {
        return false;
    }
    send_anthropic_event(
        tx,
        "content_block_stop",
        json!({ "type": "content_block_stop", "index": idx }),
    )
    .await
}

async fn emit_anthropic_step(
    tx: &mpsc::Sender<std::result::Result<Event, std::convert::Infallible>>,
    step: crate::parsing::StreamStep,
    open: &mut Option<(usize, &'static str)>,
    next_idx: &mut usize,
    saw_any: &mut bool,
) -> bool {
    if !step.reasoning.is_empty() {
        if !matches!(*open, Some((_, "thinking"))) {
            if !close_anthropic_block(tx, open).await {
                return false;
            }
            let idx = *next_idx;
            *next_idx += 1;
            *saw_any = true;
            if !send_anthropic_event(
                tx,
                "content_block_start",
                json!({
                    "type": "content_block_start",
                    "index": idx,
                    "content_block": { "type": "thinking", "thinking": "" }
                }),
            )
            .await
            {
                return false;
            }
            *open = Some((idx, "thinking"));
        }
        if let Some((idx, _)) = *open
            && !send_anthropic_event(
                tx,
                "content_block_delta",
                json!({
                    "type": "content_block_delta",
                    "index": idx,
                    "delta": { "type": "thinking_delta", "thinking": step.reasoning }
                }),
            )
            .await
        {
            return false;
        }
    }
    if !step.content.is_empty() {
        if !matches!(*open, Some((_, "text"))) {
            if !close_anthropic_block(tx, open).await {
                return false;
            }
            let idx = *next_idx;
            *next_idx += 1;
            *saw_any = true;
            if !send_anthropic_event(
                tx,
                "content_block_start",
                json!({
                    "type": "content_block_start",
                    "index": idx,
                    "content_block": { "type": "text", "text": "" }
                }),
            )
            .await
            {
                return false;
            }
            *open = Some((idx, "text"));
        }
        if let Some((idx, _)) = *open
            && !send_anthropic_event(
                tx,
                "content_block_delta",
                json!({
                    "type": "content_block_delta",
                    "index": idx,
                    "delta": { "type": "text_delta", "text": step.content }
                }),
            )
            .await
        {
            return false;
        }
    }
    for tc in step.tool_deltas {
        if !close_anthropic_block(tx, open).await {
            return false;
        }
        let idx = *next_idx;
        *next_idx += 1;
        *saw_any = true;
        if !send_anthropic_event(
            tx,
            "content_block_start",
            json!({
                "type": "content_block_start",
                "index": idx,
                "content_block": {
                    "type": "tool_use",
                    "id": tc.id,
                    "name": tc.name,
                    "input": {}
                }
            }),
        )
        .await
        {
            return false;
        }
        if !send_anthropic_event(
            tx,
            "content_block_delta",
            json!({
                "type": "content_block_delta",
                "index": idx,
                "delta": {
                    "type": "input_json_delta",
                    "partial_json": tc.arguments
                }
            }),
        )
        .await
        {
            return false;
        }
        if !send_anthropic_event(
            tx,
            "content_block_stop",
            json!({ "type": "content_block_stop", "index": idx }),
        )
        .await
        {
            return false;
        }
    }
    true
}
