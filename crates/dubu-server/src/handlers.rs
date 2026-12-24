use axum::Json;
use axum::extract::State;
use axum::http::StatusCode;
use axum::http::header::RETRY_AFTER;
use axum::response::sse::{Event, KeepAlive, Sse};
use axum::response::{IntoResponse, Response};
use dubu::serving::ChatMessage;
use dubu::serving::{
    ContinuousBatcher, Engine, GenerateParams, GenerationStats, KvCompactionMode,
    KvCompactionParams, TokenEvent,
};
use serde::Deserialize;
use serde_json::{Value, json};
use std::convert::Infallible;
use std::sync::Arc;
use std::sync::atomic::Ordering;
use tokio::sync::{OwnedSemaphorePermit, mpsc};

use super::compact::*;
use super::parsing::*;
use super::state::*;

#[derive(Deserialize)]
pub(super) struct ChatCompletionReq {
    pub(super) model: Option<String>,
    pub(super) messages: Vec<ChatMessage>,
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
    pub(super) stop: Option<StopParam>,
    #[serde(default)]
    pub(super) lora_adapter: Option<String>,
    #[serde(default)]
    pub(super) kv_compaction: Option<KvCompactionParams>,
    #[serde(default)]
    pub(super) reasoning_effort: Option<String>,
    #[serde(default)]
    pub(super) chat_template_kwargs: Option<Value>,
}

pub(super) fn resolve_request_reasoning(
    default_reasoning: bool,
    reasoning_effort: Option<&str>,
    chat_template_kwargs: Option<&Value>,
) -> bool {
    if let Some(kwargs) = chat_template_kwargs {
        if let Some(b) = kwargs.get("enable_thinking").and_then(Value::as_bool) {
            return b;
        }
        if let Some(b) = kwargs.get("thinking").and_then(Value::as_bool) {
            return b;
        }
        if let Some(effort) = kwargs.get("reasoning_effort").and_then(Value::as_str) {
            return !matches!(effort, "no_think" | "off" | "none");
        }
    }
    if let Some(effort) = reasoning_effort {
        return !matches!(effort, "no_think" | "off" | "none");
    }
    default_reasoning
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
        return (
            StatusCode::BAD_REQUEST,
            Json(json!({"error": {"message": "messages must not be empty", "type": "invalid_request_error"}})),
        )
            .into_response();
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
    let (model_id, engine, batcher, lora_adapter) = match state
        .resolve_or_load_engine_and_lora(req.model.as_deref(), req.lora_adapter.as_deref())
        .await
    {
        Ok(v) => v,
        Err(e) => return e.into_response(),
    };
    let use_reasoning = resolve_request_reasoning(
        state.defaults.reasoning,
        req.reasoning_effort.as_deref(),
        req.chat_template_kwargs.as_ref(),
    );
    let starts_in_think = use_reasoning && engine.tokenizer.reasoning_open_tag().is_some();
    let prompt = engine.format_chat_with_reasoning(&req.messages, use_reasoning);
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
    let reservation = if params.kv_compaction.mode == KvCompactionMode::Off {
        let required = ids.len().max(1).saturating_add(params.max_tokens);
        if required > engine.max_context_len() {
            return (StatusCode::BAD_REQUEST, Json(json!({"error": {
                "type": "context_length_exceeded",
                "message": format!("Prompt and requested output require {required} tokens, limit {}", engine.max_context_len())
            }}))).into_response();
        }
        let Some(pages) = engine.try_reserve_chat(required) else {
            return (StatusCode::SERVICE_UNAVAILABLE, [(RETRY_AFTER, "1")],
                Json(json!({"error": {"type": "server_busy", "message": "Insufficient available KV pages"}}))).into_response();
        };
        Some(pages)
    } else {
        None
    };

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
            eprintln!(
                "[dubu-server] POST /v1/chat/completions 200 model={model_id} prompt={} cached={} gen={} ttft={:.0}ms prefill={:.2}tok/s decode={:.2}tok/s",
                stats.prompt_tokens,
                stats.prefix_reused_tokens,
                stats.generated_tokens,
                stats.ttft_ms,
                stats.prefill_tok_s,
                stats.decode_tok_s,
            );
            let now = epoch_secs();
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
                "content": parsed.content,
            });
            if let Some(reasoning) = parsed.reasoning_content {
                msg["reasoning_content"] = json!(reasoning);
            }
            if !parsed.tool_calls.is_empty() {
                msg["tool_calls"] = json!(parsed.tool_calls);
            }
            Json(json!({
                "id": format!("chatcmpl-dubu-{now}"),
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
                "dubu_stats": stats,
            }))
            .into_response()
        }
        Err(GenerationCallError::Timeout) => timeout_error_response(),
        Err(GenerationCallError::Other(e)) => {
            let msg = e.to_string();
            let status = state.note_error("POST /v1/chat/completions", &msg);
            (status, Json(json!({"error": msg}))).into_response()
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
    permit: (OwnedSemaphorePermit, Option<OwnedSemaphorePermit>),
) -> impl IntoResponse {
    let (tx, mut rx) = mpsc::unbounded_channel::<TokenEvent>();
    let (stats_tx, stats_rx) =
        tokio::sync::oneshot::channel::<std::result::Result<GenerationStats, String>>();
    let (ev_tx, ev_rx) = mpsc::channel::<std::result::Result<Event, Infallible>>(64);
    let cancel = Arc::new(std::sync::atomic::AtomicBool::new(false));
    let cancel_worker = Arc::clone(&cancel);
    let now = epoch_secs();
    let req_id = format!("chatcmpl-dubu-{now}");
    let max_tokens = params.max_tokens;
    let state_err = Arc::clone(&state);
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
                    state_err.note_error("POST /v1/chat/completions (stream)", &msg);
                    let _ = stats_tx.send(Err(msg));
                }
                Err(e) => {
                    let msg = e.to_string();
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
                    state_err.note_error("POST /v1/chat/completions (stream)", &msg);
                    let _ = stats_tx.send(Err(msg));
                }
            }
        });
    }

    tokio::spawn(async move {
        let mut parser = SseStreamParser::new_with_think(stops, starts_in_think);
        let mut stopped_by_seq = false;
        loop {
            tokio::select! {
                _ = ev_tx.closed() => {
                    cancel.store(true, std::sync::atomic::Ordering::Relaxed);
                    state.metrics.requests_cancelled.fetch_add(1, Ordering::Relaxed);
                    return;
                }
                _ = tokio::time::sleep_until(deadline) => {
                    cancel.store(true, std::sync::atomic::Ordering::Relaxed);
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
                        let (r_tail, c_tail, _) = parser.push("", true);
                        if !r_tail.is_empty() || !c_tail.is_empty() {
                            let mut delta = serde_json::Map::new();
                            if !r_tail.is_empty() {
                                delta.insert("reasoning_content".into(), json!(r_tail));
                            }
                            if !c_tail.is_empty() {
                                delta.insert("content".into(), json!(c_tail));
                            }
                            let tail_chunk = json!({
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
                            let _ = ev_tx.send(Ok(Event::default().data(tail_chunk.to_string()))).await;
                        }
                        break;
                    };
                    // Both generation paths omit special tokens from TokenEvent.text.
                    let piece = match &decoder {
                        Some(engine) if ev.text.is_empty() => {
                            let raw = engine.tokenizer.decode(&[ev.token_id], false);
                            if parser.is_channel_marker(&raw) { raw } else { ev.text }
                        }
                        _ => ev.text,
                    };
                    let (r_delta, c_delta, hit_stop) = parser.push(&piece, ev.finished);
                    if !r_delta.is_empty() || !c_delta.is_empty() {
                        let mut delta = serde_json::Map::new();
                        if !r_delta.is_empty() {
                            delta.insert("reasoning_content".into(), json!(r_delta));
                        }
                        if !c_delta.is_empty() {
                            delta.insert("content".into(), json!(c_delta));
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
                        let send_res = tokio::select! {
                            _ = ev_tx.closed() => {
                                cancel.store(true, std::sync::atomic::Ordering::Relaxed);
                                state.metrics.requests_cancelled.fetch_add(1, Ordering::Relaxed);
                                return;
                            }
                            res = ev_tx.send(Ok(Event::default().data(chunk.to_string()))) => res,
                        };
                        if send_res.is_err() {
                            cancel.store(true, std::sync::atomic::Ordering::Relaxed);
                            state.metrics.requests_cancelled.fetch_add(1, Ordering::Relaxed);
                            return;
                        }
                    }
                    if hit_stop {
                        stopped_by_seq = true;
                        cancel.store(true, std::sync::atomic::Ordering::Relaxed);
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
                cancel.store(true, std::sync::atomic::Ordering::Relaxed);
                state.metrics.requests_cancelled.fetch_add(1, Ordering::Relaxed);
                return;
            }
            _ = tokio::time::sleep_until(deadline) => {
                cancel.store(true, std::sync::atomic::Ordering::Relaxed);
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
        let final_chunk = match final_stats {
            Ok(Ok(stats)) => {
                eprintln!(
                    "[dubu-server] POST /v1/chat/completions (stream) 200 model={model_id} prompt={} cached={} gen={} ttft={:.0}ms prefill={:.2}tok/s decode={:.2}tok/s",
                    stats.prompt_tokens,
                    stats.prefix_reused_tokens,
                    stats.generated_tokens,
                    stats.ttft_ms,
                    stats.prefill_tok_s,
                    stats.decode_tok_s,
                );
                let finish_reason = if !stopped_by_seq && stats.generated_tokens >= max_tokens {
                    "length"
                } else {
                    "stop"
                };
                json!({
                    "id": req_id,
                    "object": "chat.completion.chunk",
                    "created": now,
                    "model": model_id,
                    "choices": [{
                        "index": 0,
                        "delta": {},
                        "finish_reason": finish_reason,
                    }],
                    "usage": {
                        "prompt_tokens": stats.prompt_tokens,
                        "completion_tokens": stats.generated_tokens,
                        "total_tokens": stats.prompt_tokens + stats.generated_tokens,
                        "prompt_tokens_details": {
                            "cached_tokens": stats.prefix_reused_tokens,
                        },
                    }
                })
            }
            Ok(Err(err)) => json!({
                "error": {
                    "message": err,
                    "type": "server_error",
                }
            }),
            Err(_) => json!({
                "error": {
                    "message": "generation stream terminated unexpectedly",
                    "type": "server_error",
                }
            }),
        };
        if ev_tx
            .send(Ok(Event::default().data(final_chunk.to_string())))
            .await
            .is_ok()
        {
            let _ = ev_tx.send(Ok(Event::default().data("[DONE]"))).await;
        }
    });

    Sse::new(ReceiverStream(ev_rx)).keep_alive(KeepAlive::default())
}

#[derive(Deserialize)]
pub(super) struct CompletionReq {
    pub(super) model: Option<String>,
    pub(super) prompt: String,
    #[serde(default)]
    pub(super) max_tokens: Option<usize>,
    #[serde(default)]
    pub(super) temperature: Option<f32>,
    #[serde(default)]
    pub(super) seed: Option<u64>,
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
    if let Err(err_resp) = validate_sampling_params(temperature, 1.0) {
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
    let params = GenerateParams {
        max_tokens: req
            .max_tokens
            .unwrap_or(state.server_cfg.default_max_tokens),
        temperature,
        seed: req.seed.unwrap_or(42),
        speculative: state.defaults.speculative.clone(),
        lora_adapter,
        kv_compaction: req
            .kv_compaction
            .unwrap_or_else(|| state.defaults.kv_compaction.clone()),
        ..GenerateParams::default()
    };
    let _permit = permit;
    let _in_flight = state.enter_request();
    let res = run_text_generation_with_timeout(&state, engine, batcher, req.prompt, params).await;
    match res {
        Ok((raw_text, _ids, stats)) => {
            eprintln!(
                "[dubu-server] POST /v1/completions 200 model={model_id} prompt={} gen={} ttft={:.0}ms prefill={:.2}tok/s decode={:.2}tok/s",
                stats.prompt_tokens,
                stats.generated_tokens,
                stats.ttft_ms,
                stats.prefill_tok_s,
                stats.decode_tok_s,
            );
            let now = epoch_secs();
            let (text, _hit_stop) = apply_stop_strings(&raw_text, &stops);
            Json(json!({
                "id": format!("cmpl-dubu-{now}"),
                "object": "text_completion",
                "created": now,
                "model": model_id,
                "choices": [{
                    "index": 0,
                    "text": text,
                    "finish_reason": "stop",
                }],
                "usage": {
                    "prompt_tokens": stats.prompt_tokens,
                    "completion_tokens": stats.generated_tokens,
                    "total_tokens": stats.prompt_tokens + stats.generated_tokens,
                    "prompt_tokens_details": {
                        "cached_tokens": stats.prefix_reused_tokens,
                    },
                },
            }))
            .into_response()
        }
        Err(GenerationCallError::Timeout) => timeout_error_response(),
        Err(GenerationCallError::Other(e)) => {
            let msg = e.to_string();
            let status = state.note_error("POST /v1/completions", &msg);
            (status, Json(json!({"error": msg}))).into_response()
        }
    }
}

#[derive(Deserialize)]
pub(super) struct EmbeddingReq {
    pub(super) model: Option<String>,
    pub(super) input: Value,
}

pub(super) async fn embeddings(
    State(state): State<Arc<ServerState>>,
    Json(req): Json<EmbeddingReq>,
) -> Response {
    let permit = match state.acquire_request_slot() {
        Ok(p) => p,
        Err(resp) => return resp,
    };
    let (model_id, engine) = match state.resolve_or_load_slot(req.model.as_deref()).await {
        Ok((id, eng, _)) => (id, eng),
        Err(e) => return e.into_response(),
    };
    let texts: Vec<String> = match req.input {
        Value::String(s) => vec![s],
        Value::Array(arr) => arr
            .into_iter()
            .filter_map(|v| v.as_str().map(ToOwned::to_owned))
            .collect(),
        _ => Vec::new(),
    };
    if texts.is_empty() {
        return (
            StatusCode::BAD_REQUEST,
            Json(json!({"error": "empty embedding input"})),
        )
            .into_response();
    }

    let in_flight = state.enter_request();
    let timeout = state.request_timeout();
    let fut = tokio::task::spawn_blocking(move || -> anyhow::Result<Vec<Vec<f32>>> {
        let _permit = permit;
        let _in_flight = in_flight;
        let mut out = Vec::with_capacity(texts.len());
        for t in &texts {
            out.push(engine.embed(t)?);
        }
        Ok(out)
    });

    match tokio::time::timeout(timeout, fut).await {
        Ok(Ok(Ok(vecs))) => {
            let data: Vec<Value> = vecs
                .into_iter()
                .enumerate()
                .map(|(idx, emb)| {
                    json!({
                        "object": "embedding",
                        "index": idx,
                        "embedding": emb,
                    })
                })
                .collect();
            Json(json!({
                "object": "list",
                "data": data,
                "model": model_id,
                "usage": {
                    "prompt_tokens": 0,
                    "total_tokens": 0,
                }
            }))
            .into_response()
        }
        Ok(Ok(Err(e))) => {
            let msg = e.to_string();
            let status = state.note_error("POST /v1/embeddings", &msg);
            (status, Json(json!({"error": msg}))).into_response()
        }
        Ok(Err(e)) => {
            state
                .metrics
                .requests_failed
                .fetch_add(1, Ordering::Relaxed);
            (
                StatusCode::INTERNAL_SERVER_ERROR,
                Json(json!({"error": e.to_string()})),
            )
                .into_response()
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
