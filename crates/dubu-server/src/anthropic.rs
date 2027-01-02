//! Native Anthropic Messages API (`POST /v1/messages` and `POST /v1/messages/count_tokens`).

use std::convert::Infallible;
use std::sync::Arc;
use std::sync::atomic::Ordering;
use std::time::{Duration, Instant};

use axum::Json;
use axum::extract::State;
use axum::http::StatusCode;
use axum::response::sse::{Event, KeepAlive, Sse};
use axum::response::{IntoResponse, Response};
use serde::Deserialize;
use serde_json::{Value, json};
use tokio::sync::{OwnedSemaphorePermit, mpsc};
use uuid::Uuid;

use crate::compact::ReceiverStream;
use crate::error::anthropic_error;
use crate::handlers::{inject_system_instruction, reserve_kv_pages_async, spawn_generation_stream};
use crate::parsing::{
    SseStreamParser, apply_stop_strings_with_match, parse_assistant_output, validate_stops,
};
use crate::serving::{ChatMessage, ContinuousBatcher, Engine, GenerateParams, TokenEvent};
use crate::state::{
    GenerationCallError, ServerState, run_token_generation_with_timeout, validate_sampling_params,
};
use crate::tool_parsers::{Utf8StreamGuard, build_tool_prompt_instruction, normalize_tools};

#[derive(Debug, Clone, Deserialize)]
pub(crate) struct AnthropicThinkingConfig {
    #[serde(rename = "type")]
    kind: String,
    #[serde(default)]
    #[allow(dead_code)]
    budget_tokens: Option<usize>,
}

#[derive(Debug, Clone, Deserialize)]
pub(crate) struct AnthropicMessage {
    role: String,
    #[serde(default)]
    content: Value,
}

#[derive(Debug, Deserialize)]
pub(crate) struct AnthropicMessageReq {
    #[serde(default)]
    model: Option<String>,
    #[serde(default)]
    max_tokens: Option<usize>,
    #[serde(default)]
    system: Option<Value>,
    messages: Vec<AnthropicMessage>,
    #[serde(default)]
    temperature: Option<f32>,
    #[serde(default)]
    top_p: Option<f32>,
    #[serde(default)]
    top_k: Option<usize>,
    #[serde(default)]
    stop_sequences: Option<Vec<String>>,
    #[serde(default)]
    stream: bool,
    #[serde(default)]
    tools: Option<Vec<Value>>,
    #[serde(default)]
    tool_choice: Option<Value>,
    #[serde(default)]
    thinking: Option<AnthropicThinkingConfig>,
    #[serde(default)]
    #[allow(dead_code)]
    metadata: Option<Value>,
}

fn extract_system_text(system: Option<&Value>) -> Option<String> {
    let val = system?;
    let text = match val {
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
            .join("\n\n"),
        _ => return None,
    };
    (!text.trim().is_empty()).then_some(text)
}

fn convert_anthropic_message(msg: AnthropicMessage) -> ChatMessage {
    let content = match msg.content {
        Value::String(s) => s,
        Value::Array(blocks) => {
            let mut parts = Vec::new();
            for block in blocks {
                let kind = block.get("type").and_then(Value::as_str).unwrap_or("");
                match kind {
                    "text" => {
                        if let Some(t) = block.get("text").and_then(Value::as_str) {
                            parts.push(t.to_owned());
                        }
                    }
                    "thinking" => {
                        if let Some(t) = block.get("thinking").and_then(Value::as_str) {
                            parts.push(format!("<think>{t}</think>"));
                        }
                    }
                    "tool_use" => {
                        let name = block
                            .get("name")
                            .and_then(Value::as_str)
                            .unwrap_or("unknown");
                        let input = block.get("input").cloned().unwrap_or_else(|| json!({}));
                        parts.push(format!(
                            "<tool_call>{{\"name\":{},\"arguments\":{}}}</tool_call>",
                            serde_json::to_string(name)
                                .unwrap_or_else(|_| "\"unknown\"".to_owned()),
                            input
                        ));
                    }
                    "tool_result" => {
                        let id = block
                            .get("tool_use_id")
                            .and_then(Value::as_str)
                            .unwrap_or("tool");
                        let body = match block.get("content") {
                            Some(Value::String(s)) => s.clone(),
                            Some(Value::Array(arr)) => arr
                                .iter()
                                .filter_map(|i| i.get("text").and_then(Value::as_str))
                                .collect::<Vec<_>>()
                                .join("\n"),
                            Some(other) => other.to_string(),
                            None => String::new(),
                        };
                        let err_flag = block
                            .get("is_error")
                            .and_then(Value::as_bool)
                            .unwrap_or(false);
                        if err_flag {
                            parts.push(format!("[tool_result:{id} error] {body}"));
                        } else {
                            parts.push(format!("[tool_result:{id}] {body}"));
                        }
                    }
                    _ => {}
                }
            }
            parts.join("\n")
        }
        Value::Null => String::new(),
        other => other.to_string(),
    };
    ChatMessage {
        role: msg.role,
        content,
    }
}

fn build_chat_messages(req: &AnthropicMessageReq) -> Vec<ChatMessage> {
    let mut out = Vec::new();
    if let Some(sys) = extract_system_text(req.system.as_ref()) {
        out.push(ChatMessage {
            role: "system".to_owned(),
            content: sys,
        });
    }
    for msg in &req.messages {
        out.push(convert_anthropic_message(msg.clone()));
    }
    let tools = normalize_tools(req.tools.as_deref());
    let parallel = req
        .tool_choice
        .as_ref()
        .and_then(|tc| tc.get("disable_parallel_tool_use"))
        .and_then(Value::as_bool)
        .map(|disabled| !disabled);
    if let Some(instr) = build_tool_prompt_instruction(&tools, req.tool_choice.as_ref(), parallel) {
        inject_system_instruction(&mut out, &instr);
    }
    out
}

fn resolve_thinking_enabled(
    default_reasoning: bool,
    cfg: Option<&AnthropicThinkingConfig>,
) -> bool {
    match cfg {
        Some(c) => c.kind.eq_ignore_ascii_case("enabled"),
        None => default_reasoning,
    }
}

fn openai_tool_call_to_anthropic(tc: &Value, idx: usize) -> Value {
    let id = tc
        .get("id")
        .and_then(Value::as_str)
        .map(str::to_owned)
        .unwrap_or_else(|| format!("toolu_dubu_{idx}"));
    let name = tc
        .pointer("/function/name")
        .and_then(Value::as_str)
        .unwrap_or("unknown");
    let raw_args = tc
        .pointer("/function/arguments")
        .and_then(Value::as_str)
        .unwrap_or("{}");
    let input = serde_json::from_str::<Value>(raw_args).unwrap_or_else(|_| json!({}));
    json!({
        "type": "tool_use",
        "id": id,
        "name": name,
        "input": input,
    })
}

fn named_sse(event: &str, payload: &Value) -> Event {
    Event::default().event(event).data(payload.to_string())
}

fn anthropic_status_type(status: StatusCode) -> &'static str {
    match status.as_u16() {
        400 | 422 => "invalid_request_error",
        401 => "authentication_error",
        403 => "permission_error",
        404 => "not_found_error",
        429 => "rate_limit_error",
        503 | 529 => "overloaded_error",
        _ => "api_error",
    }
}

fn remap_http_err_to_anthropic(status: StatusCode, body: Value) -> Response {
    let msg = body
        .pointer("/error/message")
        .and_then(Value::as_str)
        .unwrap_or("request failed");
    anthropic_error(status, anthropic_status_type(status), msg)
}

/// `POST /v1/messages/count_tokens` — token count matching the Anthropic Messages format.
pub(super) async fn count_tokens(
    State(state): State<Arc<ServerState>>,
    Json(req): Json<AnthropicMessageReq>,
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
        Err((st, Json(body))) => return remap_http_err_to_anthropic(st, body),
    };
    let use_reasoning = resolve_thinking_enabled(state.defaults.reasoning, req.thinking.as_ref());
    let chat_messages = build_chat_messages(&req);
    let prompt = engine.format_chat_with_reasoning(&chat_messages, use_reasoning);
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

/// `POST /v1/messages` — Native Anthropic Messages API (JSON + named SSE events).
pub(super) async fn messages(
    State(state): State<Arc<ServerState>>,
    Json(req): Json<AnthropicMessageReq>,
) -> Response {
    let req_started = Instant::now();
    let permit = match state.acquire_request_slot_async().await {
        Ok(p) => p,
        Err(resp) => {
            return anthropic_error(
                resp.status(),
                anthropic_status_type(resp.status()),
                "server busy or draining",
            );
        }
    };
    if req.messages.is_empty() {
        return anthropic_error(
            StatusCode::BAD_REQUEST,
            "invalid_request_error",
            "messages must not be empty",
        );
    }
    let temperature = req.temperature.unwrap_or(0.0);
    let top_p = req.top_p.unwrap_or(0.95);
    if let Err((st, Json(body))) = validate_sampling_params(temperature, top_p) {
        return remap_http_err_to_anthropic(st, body);
    }
    let stops: Vec<String> = req
        .stop_sequences
        .clone()
        .unwrap_or_default()
        .into_iter()
        .filter(|s| !s.is_empty())
        .collect();
    if let Err((st, Json(body))) = validate_stops(&stops) {
        return remap_http_err_to_anthropic(st, body);
    }

    let (model_id, engine, batcher, lora_adapter) = match state
        .resolve_or_load_engine_and_lora(req.model.as_deref(), None)
        .await
    {
        Ok(v) => v,
        Err((st, Json(body))) => return remap_http_err_to_anthropic(st, body),
    };

    let use_reasoning = resolve_thinking_enabled(state.defaults.reasoning, req.thinking.as_ref());
    let starts_in_think = use_reasoning && engine.tokenizer.reasoning_open_tag().is_some();
    let chat_messages = build_chat_messages(&req);
    let has_tools = req.tools.as_ref().is_some_and(|t| !t.is_empty());
    let decode_special = use_reasoning || has_tools || engine.tokenizer.has_channel_headers();
    let prompt = engine.format_chat_with_reasoning(&chat_messages, use_reasoning);
    let max_tokens = req
        .max_tokens
        .unwrap_or(state.server_cfg.default_max_tokens);
    let params = GenerateParams {
        max_tokens,
        temperature,
        top_k: req.top_k.unwrap_or(40),
        top_p,
        seed: 42,
        speculative: state.defaults.speculative.clone(),
        lora_adapter,
        kv_compaction: state.defaults.kv_compaction.clone(),
        ..GenerateParams::default()
    };

    let ids = engine
        .tokenizer
        .encode(&prompt, engine.tokenizer.add_bos_token);
    let prefix_eligible = engine.prefix_cache_eligible(ids.len(), params.lora_adapter.as_deref());
    let reservation = match reserve_kv_pages_async(&state, &engine, ids.len(), &params).await {
        Ok(r) => r,
        Err(resp) => {
            let st = resp.status();
            let msg = if st == StatusCode::BAD_REQUEST {
                "prompt and max_tokens exceed model context length"
            } else {
                "insufficient available KV pages"
            };
            return anthropic_error(st, anthropic_status_type(st), msg);
        }
    };

    if req.stream {
        return stream_anthropic_sse(
            state,
            engine,
            batcher,
            model_id,
            ids,
            params,
            stops,
            decode_special,
            starts_in_think,
            prefix_eligible,
            req_started,
            (permit, reservation),
        )
        .into_response();
    }

    let _permits = (permit, reservation);
    let _in_flight = state.enter_request();
    let engine_for_decode = Arc::clone(&engine);
    match run_token_generation_with_timeout(&state, engine, batcher, &model_id, ids, params).await {
        Ok((raw_text, out_ids, stats)) => {
            state.metrics_registry.record_generation_with_elapsed(
                &model_id,
                &stats,
                Some(req_started.elapsed().as_secs_f64()),
                if prefix_eligible {
                    stats.prompt_tokens
                } else {
                    0
                },
            );
            let decode_text = if decode_special {
                engine_for_decode.tokenizer.decode(&out_ids, false)
            } else {
                raw_text
            };
            let (trimmed, matched_stop) = apply_stop_strings_with_match(&decode_text, &stops);
            let parsed = parse_assistant_output(&trimmed, starts_in_think);
            let mut content = Vec::new();
            if let Some(thinking) = parsed.reasoning_content {
                content.push(json!({
                    "type": "thinking",
                    "thinking": thinking,
                }));
            }
            if !parsed.content.is_empty() || (content.is_empty() && parsed.tool_calls.is_empty()) {
                content.push(json!({
                    "type": "text",
                    "text": parsed.content,
                }));
            }
            for (idx, tc) in parsed.tool_calls.iter().enumerate() {
                content.push(openai_tool_call_to_anthropic(tc, idx));
            }
            let stop_reason = if !parsed.tool_calls.is_empty() {
                "tool_use"
            } else if matched_stop.is_some() {
                "stop_sequence"
            } else if stats.generated_tokens >= max_tokens {
                "max_tokens"
            } else {
                "end_turn"
            };
            let msg_id = format!("msg_dubu_{}", Uuid::new_v4().simple());
            (
                StatusCode::OK,
                Json(json!({
                    "id": msg_id,
                    "type": "message",
                    "role": "assistant",
                    "model": model_id,
                    "content": content,
                    "stop_reason": stop_reason,
                    "stop_sequence": matched_stop,
                    "usage": {
                        "input_tokens": stats.prompt_tokens,
                        "output_tokens": stats.generated_tokens,
                        "cache_read_input_tokens": stats.prefix_reused_tokens,
                        "cache_creation_input_tokens": 0,
                    },
                })),
            )
                .into_response()
        }
        Err(GenerationCallError::Timeout) => anthropic_error(
            StatusCode::GATEWAY_TIMEOUT,
            "timeout_error",
            "request timed out",
        ),
        Err(GenerationCallError::Other(e)) => {
            state.metrics_registry.record_model_failure(&model_id);
            let msg = e.to_string();
            let status = state.note_error("POST /v1/messages", &msg);
            anthropic_error(status, anthropic_status_type(status), msg)
        }
    }
}

async fn send_sse_anthropic_error(
    ev_tx: &mpsc::Sender<Result<Event, Infallible>>,
    err_type: &str,
    message: &str,
) {
    let _ = ev_tx
        .send(Ok(named_sse(
            "error",
            &json!({
                "type": "error",
                "error": {
                    "type": err_type,
                    "message": message,
                }
            }),
        )))
        .await;
}

#[allow(clippy::too_many_arguments)]
fn stream_anthropic_sse(
    state: Arc<ServerState>,
    engine: Arc<Engine>,
    batcher: Option<Arc<ContinuousBatcher>>,
    model_id: String,
    ids: Vec<u32>,
    params: GenerateParams,
    stops: Vec<String>,
    decode_special: bool,
    starts_in_think: bool,
    prefix_eligible: bool,
    req_started: Instant,
    permit: (OwnedSemaphorePermit, Option<OwnedSemaphorePermit>),
) -> impl IntoResponse {
    let (tx, mut rx) = mpsc::unbounded_channel::<TokenEvent>();
    let (ev_tx, ev_rx) = mpsc::channel::<Result<Event, Infallible>>(64);
    let cancel = Arc::new(std::sync::atomic::AtomicBool::new(false));
    let failure_recorded = Arc::new(std::sync::atomic::AtomicBool::new(false));
    let msg_id = format!("msg_dubu_{}", Uuid::new_v4().simple());
    let prompt_tokens = ids.len();
    let max_tokens = params.max_tokens;
    let decoder = decode_special.then(|| Arc::clone(&engine));
    let deadline = tokio::time::Instant::now() + state.request_timeout();
    let stats_rx = spawn_generation_stream(
        Arc::clone(&state),
        engine,
        batcher,
        model_id.clone(),
        "POST /v1/messages (stream)",
        ids,
        params,
        tx,
        Arc::clone(&cancel),
        Arc::clone(&failure_recorded),
        permit,
    );

    tokio::spawn(async move {
        let mut parser = SseStreamParser::new_with_think(stops, starts_in_think);
        let mut utf8 = Utf8StreamGuard::default();
        let mut stopped_by_seq = false;
        let mut block_index: usize = 0;
        let mut open_block: Option<&'static str> = None;

        let msg_start = json!({
            "type": "message_start",
            "message": {
                "id": msg_id,
                "type": "message",
                "role": "assistant",
                "model": model_id,
                "content": [],
                "stop_reason": Value::Null,
                "stop_sequence": Value::Null,
                "usage": {
                    "input_tokens": prompt_tokens,
                    "output_tokens": 0,
                    "cache_read_input_tokens": 0,
                    "cache_creation_input_tokens": 0,
                }
            }
        });
        if ev_tx
            .send(Ok(named_sse("message_start", &msg_start)))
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

        async fn close_block(
            ev_tx: &mpsc::Sender<Result<Event, Infallible>>,
            open_block: &mut Option<&'static str>,
            block_index: &mut usize,
        ) -> bool {
            if open_block.take().is_some() {
                let stop_ev = json!({
                    "type": "content_block_stop",
                    "index": *block_index,
                });
                *block_index += 1;
                return ev_tx
                    .send(Ok(named_sse("content_block_stop", &stop_ev)))
                    .await
                    .is_ok();
            }
            true
        }

        loop {
            tokio::select! {
                _ = ev_tx.closed() => {
                    cancel.store(true, Ordering::Relaxed);
                    state.metrics.requests_cancelled.fetch_add(1, Ordering::Relaxed);
                    return;
                }
                _ = tokio::time::sleep_until(deadline) => {
                    cancel.store(true, Ordering::Relaxed);
                    state.record_timeout_once(&model_id, &failure_recorded);
                    send_sse_anthropic_error(&ev_tx, "timeout_error", "request timed out").await;
                    return;
                }
                maybe = rx.recv() => {
                    let (step, finished) = match maybe {
                        Some(ev) => {
                            let raw_piece = match &decoder {
                                Some(eng) if ev.text.is_empty() => {
                                    let raw = eng.tokenizer.decode(&[ev.token_id], false);
                                    if parser.is_channel_marker(&raw) { raw } else { ev.text }
                                }
                                _ => ev.text,
                            };
                            let safe = utf8.push_str(&raw_piece, ev.finished);
                            (parser.push_step(&safe, ev.finished), ev.finished)
                        }
                        None => {
                            let tail = utf8.push_str("", true);
                            (parser.push_step(&tail, true), true)
                        }
                    };

                    if !step.reasoning.is_empty() {
                        if open_block != Some("thinking") {
                            if !close_block(&ev_tx, &mut open_block, &mut block_index).await {
                                cancel.store(true, Ordering::Relaxed);
                                return;
                            }
                            let start_ev = json!({
                                "type": "content_block_start",
                                "index": block_index,
                                "content_block": { "type": "thinking", "thinking": "" }
                            });
                            if ev_tx.send(Ok(named_sse("content_block_start", &start_ev))).await.is_err() {
                                cancel.store(true, Ordering::Relaxed);
                                return;
                            }
                            open_block = Some("thinking");
                        }
                        let delta_ev = json!({
                            "type": "content_block_delta",
                            "index": block_index,
                            "delta": { "type": "thinking_delta", "thinking": step.reasoning }
                        });
                        if ev_tx.send(Ok(named_sse("content_block_delta", &delta_ev))).await.is_err() {
                            cancel.store(true, Ordering::Relaxed);
                            return;
                        }
                    }

                    if !step.content.is_empty() {
                        if open_block != Some("text") {
                            if !close_block(&ev_tx, &mut open_block, &mut block_index).await {
                                cancel.store(true, Ordering::Relaxed);
                                return;
                            }
                            let start_ev = json!({
                                "type": "content_block_start",
                                "index": block_index,
                                "content_block": { "type": "text", "text": "" }
                            });
                            if ev_tx.send(Ok(named_sse("content_block_start", &start_ev))).await.is_err() {
                                cancel.store(true, Ordering::Relaxed);
                                return;
                            }
                            open_block = Some("text");
                        }
                        let delta_ev = json!({
                            "type": "content_block_delta",
                            "index": block_index,
                            "delta": { "type": "text_delta", "text": step.content }
                        });
                        if ev_tx.send(Ok(named_sse("content_block_delta", &delta_ev))).await.is_err() {
                            cancel.store(true, Ordering::Relaxed);
                            return;
                        }
                    }

                    for tc in step.tool_deltas {
                        if !close_block(&ev_tx, &mut open_block, &mut block_index).await {
                            cancel.store(true, Ordering::Relaxed);
                            return;
                        }
                        let start_ev = json!({
                            "type": "content_block_start",
                            "index": block_index,
                            "content_block": {
                                "type": "tool_use",
                                "id": tc.id,
                                "name": tc.name,
                                "input": {},
                            }
                        });
                        if ev_tx.send(Ok(named_sse("content_block_start", &start_ev))).await.is_err() {
                            cancel.store(true, Ordering::Relaxed);
                            return;
                        }
                        open_block = Some("tool_use");
                        let delta_ev = json!({
                            "type": "content_block_delta",
                            "index": block_index,
                            "delta": {
                                "type": "input_json_delta",
                                "partial_json": tc.arguments,
                            }
                        });
                        if ev_tx.send(Ok(named_sse("content_block_delta", &delta_ev))).await.is_err() {
                            cancel.store(true, Ordering::Relaxed);
                            return;
                        }
                        if !close_block(&ev_tx, &mut open_block, &mut block_index).await {
                            cancel.store(true, Ordering::Relaxed);
                            return;
                        }
                    }

                    if step.hit_stop {
                        stopped_by_seq = true;
                        cancel.store(true, Ordering::Relaxed);
                        break;
                    }
                    if finished {
                        break;
                    }
                }
            }
        }

        if !close_block(&ev_tx, &mut open_block, &mut block_index).await {
            cancel.store(true, Ordering::Relaxed);
            return;
        }

        let final_stats = tokio::select! {
            _ = ev_tx.closed() => {
                cancel.store(true, Ordering::Relaxed);
                state.metrics.requests_cancelled.fetch_add(1, Ordering::Relaxed);
                return;
            }
            _ = tokio::time::sleep_until(deadline) => {
                cancel.store(true, Ordering::Relaxed);
                state.record_timeout_once(&model_id, &failure_recorded);
                send_sse_anthropic_error(&ev_tx, "timeout_error", "request timed out").await;
                return;
            }
            res = stats_rx => res,
        };
        match final_stats {
            Ok(Ok(stats)) => {
                state.metrics_registry.record_generation_with_elapsed(
                    &model_id,
                    &stats,
                    Some(req_started.elapsed().as_secs_f64()),
                    if prefix_eligible {
                        stats.prompt_tokens
                    } else {
                        0
                    },
                );
                let stop_reason = if parser.saw_tool_calls {
                    "tool_use"
                } else if stopped_by_seq {
                    "stop_sequence"
                } else if stats.generated_tokens >= max_tokens {
                    "max_tokens"
                } else {
                    "end_turn"
                };
                let msg_delta = json!({
                    "type": "message_delta",
                    "delta": {
                        "stop_reason": stop_reason,
                        "stop_sequence": Value::Null,
                    },
                    "usage": {
                        "output_tokens": stats.generated_tokens,
                    }
                });
                if ev_tx
                    .send(Ok(named_sse("message_delta", &msg_delta)))
                    .await
                    .is_err()
                {
                    return;
                }
                let _ = ev_tx
                    .send(Ok(named_sse(
                        "message_stop",
                        &json!({ "type": "message_stop" }),
                    )))
                    .await;
            }
            Ok(Err(err)) => send_sse_anthropic_error(&ev_tx, "api_error", &err).await,
            Err(_) => {
                send_sse_anthropic_error(
                    &ev_tx,
                    "api_error",
                    "generation stream terminated unexpectedly",
                )
                .await;
            }
        }
    });

    Sse::new(ReceiverStream(ev_rx)).keep_alive(
        KeepAlive::new()
            .interval(Duration::from_secs(15))
            .text("ping"),
    )
}
