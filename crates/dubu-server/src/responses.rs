use std::convert::Infallible;
use std::sync::Arc;
use std::sync::atomic::{AtomicBool, Ordering};

use axum::Json;
use axum::extract::State;
use axum::http::StatusCode;
use axum::response::sse::{Event, KeepAlive, Sse};
use axum::response::{IntoResponse, Response};
use dubu_engine::{
    ContinuousBatcher, Engine, GenerateParams, GenerationStats, KvCompactionMode,
    KvCompactionParams, TokenEvent,
};
use dubu_tokenizer::ChatMessage;
use serde::Deserialize;
use serde_json::{Value, json};
use tokio::sync::{OwnedSemaphorePermit, mpsc};
use uuid::Uuid;

use crate::{
    GenerationCallError, ReceiverStream, ServerState, SseStreamParser, StopParam,
    apply_stop_strings, epoch_secs, parse_minimax_output, run_text_generation_with_timeout,
    timeout_error_response, validate_sampling_params, validate_stops,
};

#[derive(Deserialize)]
pub(crate) struct ResponsesReq {
    model: Option<String>,
    input: Value,
    #[serde(default)]
    instructions: Option<String>,
    #[serde(default)]
    previous_response_id: Option<String>,
    #[serde(default)]
    max_output_tokens: Option<usize>,
    #[serde(default)]
    temperature: Option<f32>,
    #[serde(default)]
    top_k: Option<usize>,
    #[serde(default)]
    top_p: Option<f32>,
    #[serde(default)]
    seed: Option<u64>,
    #[serde(default)]
    stream: bool,
    #[serde(default)]
    stop: Option<StopParam>,
    #[serde(default)]
    lora_adapter: Option<String>,
    #[serde(default)]
    kv_compaction: Option<KvCompactionParams>,
}

fn extract_item_text(content: &Value) -> String {
    if let Some(s) = content.as_str() {
        return s.to_owned();
    }
    if let Some(arr) = content.as_array() {
        let mut parts = Vec::new();
        for part in arr {
            if let Some(s) = part.as_str() {
                parts.push(s.to_owned());
            } else if let Some(t) = part.get("text").and_then(Value::as_str) {
                parts.push(t.to_owned());
            }
        }
        return parts.join("\n");
    }
    String::new()
}

fn build_messages(
    state: &ServerState,
    req: &ResponsesReq,
) -> Result<Vec<ChatMessage>, (StatusCode, Json<Value>)> {
    let mut messages = match req.previous_response_id.as_deref() {
        Some(prev_id) if !prev_id.trim().is_empty() => {
            state.get_response_history(prev_id).ok_or_else(|| {
                (
                    StatusCode::BAD_REQUEST,
                    Json(json!({
                        "error": {
                            "message": format!("unknown previous_response_id: {prev_id}"),
                            "type": "invalid_request_error",
                        }
                    })),
                )
            })?
        }
        _ => Vec::new(),
    };

    if let Some(inst) = req.instructions.as_deref().map(str::trim)
        && !inst.is_empty()
        && !messages.iter().any(|m| m.role == "system")
    {
        messages.insert(
            0,
            ChatMessage {
                role: "system".to_owned(),
                content: inst.to_owned(),
            },
        );
    }

    match &req.input {
        Value::String(s) if !s.trim().is_empty() => {
            messages.push(ChatMessage {
                role: "user".to_owned(),
                content: s.clone(),
            });
        }
        Value::Array(items) => {
            for item in items {
                if let Some(s) = item.as_str() {
                    if !s.trim().is_empty() {
                        messages.push(ChatMessage {
                            role: "user".to_owned(),
                            content: s.to_owned(),
                        });
                    }
                    continue;
                }
                let role = item
                    .get("role")
                    .and_then(Value::as_str)
                    .unwrap_or("user")
                    .to_owned();
                let text = item
                    .get("content")
                    .map(extract_item_text)
                    .filter(|s| !s.is_empty())
                    .or_else(|| item.get("text").and_then(Value::as_str).map(str::to_owned))
                    .unwrap_or_default();
                if !text.trim().is_empty() {
                    messages.push(ChatMessage {
                        role,
                        content: text,
                    });
                }
            }
        }
        _ => {}
    }

    if messages.iter().all(|m| m.role == "system") {
        return Err((
            StatusCode::BAD_REQUEST,
            Json(json!({
                "error": {
                    "message": "input must contain at least one non-empty message",
                    "type": "invalid_request_error",
                }
            })),
        ));
    }

    Ok(messages)
}

pub(crate) async fn responses_handler(
    State(state): State<Arc<ServerState>>,
    Json(req): Json<ResponsesReq>,
) -> Response {
    let permit = match state.acquire_request_slot() {
        Ok(p) => p,
        Err(resp) => return resp,
    };
    let temperature = req.temperature.unwrap_or(0.0);
    let top_p = req.top_p.unwrap_or(0.95);
    if let Err(err_resp) = validate_sampling_params(temperature, top_p) {
        return err_resp.into_response();
    }
    let messages = match build_messages(&state, &req) {
        Ok(m) => m,
        Err(err_resp) => return err_resp.into_response(),
    };
    let stops = req.stop.map(StopParam::into_vec).unwrap_or_default();
    if let Err(err_resp) = validate_stops(&stops) {
        return err_resp.into_response();
    }
    let (model_id, engine, batcher, lora_adapter) =
        match state.resolve_engine_and_lora(req.model.as_deref(), req.lora_adapter.as_deref()) {
            Ok(v) => v,
            Err(e) => return e.into_response(),
        };
    let prompt = engine.format_chat(&messages);
    let params = GenerateParams {
        max_tokens: req
            .max_output_tokens
            .unwrap_or(state.server_cfg.default_max_tokens),
        temperature,
        top_k: req.top_k.unwrap_or(40),
        top_p,
        seed: req.seed.unwrap_or(42),
        speculative_ngram: state.defaults.speculative_ngram,
        speculative_mtp: state.defaults.speculative_mtp,
        speculative_self_draft: state.defaults.speculative_self_draft,
        speculative_draft_k: state.defaults.speculative_draft_k,
        lora_adapter,
        kv_compaction: req
            .kv_compaction
            .unwrap_or_else(|| state.defaults.kv_compaction.clone()),
        ..GenerateParams::default()
    };

    if req.stream {
        return stream_responses_sse(
            state,
            engine,
            batcher,
            model_id,
            messages,
            prompt,
            params,
            stops,
            req.previous_response_id,
            permit,
        )
        .into_response();
    }

    let max_tokens = params.max_tokens;
    let _permit = permit;
    let _in_flight = state.enter_request();
    match run_text_generation_with_timeout(&state, engine, batcher, prompt, params).await {
        Ok((raw_text, _ids, stats)) => {
            let now = epoch_secs();
            let resp_id = format!("resp_dubu_{}", Uuid::new_v4().simple());
            let item_id = format!("msg_dubu_{}", Uuid::new_v4().simple());
            let (trimmed, hit_stop) = apply_stop_strings(&raw_text, &stops);
            let parsed = parse_minimax_output(&trimmed);
            let status = if !hit_stop && stats.generated_tokens >= max_tokens {
                "incomplete"
            } else {
                "completed"
            };
            let mut full_history = messages;
            full_history.push(ChatMessage {
                role: "assistant".to_owned(),
                content: parsed.content.clone(),
            });
            state.record_response_history(resp_id.clone(), full_history);

            let mut body = json!({
                "id": resp_id,
                "object": "response",
                "created_at": now,
                "status": status,
                "model": model_id,
                "previous_response_id": req.previous_response_id,
                "output": [{
                    "id": item_id,
                    "type": "message",
                    "status": status,
                    "role": "assistant",
                    "content": [{
                        "type": "output_text",
                        "text": parsed.content,
                        "annotations": [],
                    }],
                }],
                "output_text": parsed.content,
                "usage": {
                    "input_tokens": stats.prompt_tokens,
                    "output_tokens": stats.generated_tokens,
                    "total_tokens": stats.prompt_tokens + stats.generated_tokens,
                    "input_tokens_details": {
                        "cached_tokens": stats.prefix_reused_tokens,
                    },
                },
                "dubu_stats": stats,
            });
            if let Some(reasoning) = parsed.reasoning_content {
                body["reasoning"] = json!({ "content": reasoning });
            }
            Json(body).into_response()
        }
        Err(GenerationCallError::Timeout) => timeout_error_response(),
        Err(GenerationCallError::Other(e)) => {
            let msg = e.to_string();
            let status = state.note_error("POST /v1/responses", &msg);
            (status, Json(json!({"error": msg}))).into_response()
        }
    }
}

fn sse_event(name: &str, data: Value) -> Event {
    Event::default().event(name).data(data.to_string())
}

#[allow(clippy::too_many_arguments)]
fn stream_responses_sse(
    state: Arc<ServerState>,
    engine: Arc<Engine>,
    batcher: Option<Arc<ContinuousBatcher>>,
    model_id: String,
    messages: Vec<ChatMessage>,
    prompt: String,
    params: GenerateParams,
    stops: Vec<String>,
    previous_response_id: Option<String>,
    permit: OwnedSemaphorePermit,
) -> impl IntoResponse {
    let (tx, mut rx) = mpsc::unbounded_channel::<TokenEvent>();
    let (stats_tx, stats_rx) =
        tokio::sync::oneshot::channel::<std::result::Result<GenerationStats, String>>();
    let (ev_tx, ev_rx) = mpsc::channel::<std::result::Result<Event, Infallible>>(64);
    let cancel = Arc::new(AtomicBool::new(false));
    let cancel_worker = Arc::clone(&cancel);
    let now = epoch_secs();
    let resp_id = format!("resp_dubu_{}", Uuid::new_v4().simple());
    let item_id = format!("msg_dubu_{}", Uuid::new_v4().simple());
    let max_tokens = params.max_tokens;
    let state_err = Arc::clone(&state);
    let in_flight = state.enter_request();
    let deadline = tokio::time::Instant::now() + state.request_timeout();

    if let Some(batcher) = batcher
        && !params.speculative_ngram
        && !params.speculative_mtp
        && !params.speculative_self_draft
        && params.kv_compaction.mode == KvCompactionMode::Off
    {
        let ids = engine
            .tokenizer
            .encode(&prompt, engine.tokenizer.add_bos_token);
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
                    state_err.note_error("POST /v1/responses (stream)", &msg);
                    let _ = stats_tx.send(Err(msg));
                }
                Err(e) => {
                    let msg = e.to_string();
                    state_err.note_error("POST /v1/responses (stream)", &msg);
                    let _ = stats_tx.send(Err(msg));
                }
            }
        });
    } else {
        tokio::task::spawn_blocking(move || {
            let _permit = permit;
            let _in_flight = in_flight;
            let ids = engine
                .tokenizer
                .encode(&prompt, engine.tokenizer.add_bos_token);
            match engine.generate_tokens_cancellable(&ids, &params, Some(tx), Some(cancel_worker)) {
                Ok((_, stats)) => {
                    let _ = stats_tx.send(Ok(stats));
                }
                Err(e) => {
                    let msg = e.to_string();
                    state_err.note_error("POST /v1/responses (stream)", &msg);
                    let _ = stats_tx.send(Err(msg));
                }
            }
        });
    }

    tokio::spawn(async move {
        let initial_resp = json!({
            "id": resp_id,
            "object": "response",
            "created_at": now,
            "status": "in_progress",
            "model": model_id,
            "previous_response_id": previous_response_id,
            "output": [],
        });
        for (name, payload) in [
            (
                "response.created",
                json!({ "type": "response.created", "response": initial_resp }),
            ),
            (
                "response.output_item.added",
                json!({
                    "type": "response.output_item.added",
                    "output_index": 0,
                    "item": {
                        "id": item_id,
                        "type": "message",
                        "status": "in_progress",
                        "role": "assistant",
                        "content": [],
                    }
                }),
            ),
            (
                "response.content_part.added",
                json!({
                    "type": "response.content_part.added",
                    "item_id": item_id,
                    "output_index": 0,
                    "content_index": 0,
                    "part": { "type": "output_text", "text": "", "annotations": [] }
                }),
            ),
        ] {
            if ev_tx.send(Ok(sse_event(name, payload))).await.is_err() {
                cancel.store(true, Ordering::Relaxed);
                state
                    .metrics
                    .requests_cancelled
                    .fetch_add(1, Ordering::Relaxed);
                return;
            }
        }

        let mut parser = SseStreamParser::new(stops);
        let mut stopped_by_seq = false;
        let mut full_text = String::new();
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
                    let _ = ev_tx.send(Ok(sse_event(
                        "error",
                        json!({
                            "type": "error",
                            "error": { "message": "request timed out", "type": "timeout_error" },
                        }),
                    ))).await;
                    return;
                }
                maybe = rx.recv() => {
                    let Some(ev) = maybe else {
                        let (r_tail, c_tail, _) = parser.push("", true);
                        if !r_tail.is_empty() {
                            let _ = ev_tx.send(Ok(sse_event(
                                "response.reasoning_summary_text.delta",
                                json!({
                                    "type": "response.reasoning_summary_text.delta",
                                    "item_id": item_id,
                                    "output_index": 0,
                                    "delta": r_tail,
                                }),
                            ))).await;
                        }
                        if !c_tail.is_empty() {
                            full_text.push_str(&c_tail);
                            let _ = ev_tx.send(Ok(sse_event(
                                "response.output_text.delta",
                                json!({
                                    "type": "response.output_text.delta",
                                    "item_id": item_id,
                                    "output_index": 0,
                                    "content_index": 0,
                                    "delta": c_tail,
                                }),
                            ))).await;
                        }
                        break;
                    };
                    let (r_delta, c_delta, hit_stop) = parser.push(&ev.text, ev.finished);
                    if !r_delta.is_empty()
                        && ev_tx.send(Ok(sse_event(
                            "response.reasoning_summary_text.delta",
                            json!({
                                "type": "response.reasoning_summary_text.delta",
                                "item_id": item_id,
                                "output_index": 0,
                                "delta": r_delta,
                            }),
                        ))).await.is_err()
                    {
                        cancel.store(true, Ordering::Relaxed);
                        state.metrics.requests_cancelled.fetch_add(1, Ordering::Relaxed);
                        return;
                    }
                    if !c_delta.is_empty() {
                        full_text.push_str(&c_delta);
                        if ev_tx.send(Ok(sse_event(
                            "response.output_text.delta",
                            json!({
                                "type": "response.output_text.delta",
                                "item_id": item_id,
                                "output_index": 0,
                                "content_index": 0,
                                "delta": c_delta,
                            }),
                        ))).await.is_err() {
                            cancel.store(true, Ordering::Relaxed);
                            state.metrics.requests_cancelled.fetch_add(1, Ordering::Relaxed);
                            return;
                        }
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

        let mut full_history = messages;
        full_history.push(ChatMessage {
            role: "assistant".to_owned(),
            content: full_text.clone(),
        });
        state.record_response_history(resp_id.clone(), full_history);

        let stats_res = tokio::select! {
            _ = ev_tx.closed() => {
                cancel.store(true, Ordering::Relaxed);
                state.metrics.requests_cancelled.fetch_add(1, Ordering::Relaxed);
                return;
            }
            _ = tokio::time::sleep_until(deadline) => {
                cancel.store(true, Ordering::Relaxed);
                state.metrics.requests_timed_out.fetch_add(1, Ordering::Relaxed);
                let _ = ev_tx.send(Ok(sse_event(
                    "error",
                    json!({
                        "type": "error",
                        "error": { "message": "request timed out", "type": "timeout_error" },
                    }),
                ))).await;
                return;
            }
            res = stats_rx => res,
        };

        let (status, usage) = match stats_res {
            Ok(Ok(stats)) => {
                let st = if !stopped_by_seq && stats.generated_tokens >= max_tokens {
                    "incomplete"
                } else {
                    "completed"
                };
                (
                    st,
                    json!({
                        "input_tokens": stats.prompt_tokens,
                        "output_tokens": stats.generated_tokens,
                        "total_tokens": stats.prompt_tokens + stats.generated_tokens,
                        "input_tokens_details": {
                            "cached_tokens": stats.prefix_reused_tokens,
                        },
                    }),
                )
            }
            _ => ("failed", json!({})),
        };

        let part = json!({
            "type": "output_text",
            "text": full_text,
            "annotations": [],
        });
        let item = json!({
            "id": item_id,
            "type": "message",
            "status": status,
            "role": "assistant",
            "content": [part.clone()],
        });
        for (name, payload) in [
            (
                "response.output_text.done",
                json!({
                    "type": "response.output_text.done",
                    "item_id": item_id,
                    "output_index": 0,
                    "content_index": 0,
                    "text": full_text,
                }),
            ),
            (
                "response.content_part.done",
                json!({
                    "type": "response.content_part.done",
                    "item_id": item_id,
                    "output_index": 0,
                    "content_index": 0,
                    "part": part,
                }),
            ),
            (
                "response.output_item.done",
                json!({
                    "type": "response.output_item.done",
                    "output_index": 0,
                    "item": item.clone(),
                }),
            ),
            (
                "response.completed",
                json!({
                    "type": "response.completed",
                    "response": {
                        "id": resp_id,
                        "object": "response",
                        "created_at": now,
                        "status": status,
                        "model": model_id,
                        "previous_response_id": previous_response_id,
                        "output": [item],
                        "output_text": full_text,
                        "usage": usage,
                    }
                }),
            ),
        ] {
            if ev_tx.send(Ok(sse_event(name, payload))).await.is_err() {
                return;
            }
        }
    });

    Sse::new(ReceiverStream(ev_rx)).keep_alive(KeepAlive::default())
}
