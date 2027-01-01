use std::convert::Infallible;
use std::sync::Arc;
use std::sync::atomic::Ordering;
use std::time::{Duration, Instant};

use crate::serving::{ChatMessage, ContinuousBatcher, Engine, GenerateParams, TokenEvent};
use axum::Json;
use axum::extract::State;
use axum::http::StatusCode;
use axum::response::sse::{Event, KeepAlive, Sse};
use axum::response::{IntoResponse, Response};
use serde::Deserialize;
use serde_json::{Value, json};
use tokio::sync::{OwnedSemaphorePermit, mpsc};
use uuid::Uuid;

use super::{
    ApiChatMessage, ReasoningEffortLevel, StreamOptions, inject_system_instruction,
    reserve_kv_pages_async, resolve_request_reasoning_level, send_sse_error_and_done,
    spawn_generation_stream,
};
use crate::compact::{ReceiverStream, epoch_secs};
use crate::error::openai_error;
use crate::metrics::{build_timings_json, push_json_str};
use crate::parsing::{
    SseStreamParser, StopParam, StreamStep, apply_stop_strings, parse_assistant_output,
    validate_stops,
};
use crate::state::{
    GenerationCallError, ServerState, run_token_generation_with_timeout, timeout_error_response,
    validate_sampling_params,
};
use crate::tool_parsers::{
    Utf8StreamGuard, build_tool_prompt_instruction, normalize_tools, validate_response_format,
};

#[derive(Deserialize)]
pub(crate) struct ChatCompletionReq {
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
    pub(super) kv_compaction: Option<crate::serving::KvCompactionParams>,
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
    #[serde(default)]
    #[allow(dead_code)]
    pub(super) prompt_cache_key: Option<String>,
}

pub(crate) async fn chat_completions(
    State(state): State<Arc<ServerState>>,
    Json(req): Json<ChatCompletionReq>,
) -> Response {
    let req_started = Instant::now();
    let permit = match state.acquire_request_slot_async().await {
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
    let decode_special =
        use_reasoning || !tools.is_empty() || engine.tokenizer.has_channel_headers();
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
    let prefix_eligible = engine.prefix_cache_eligible(ids.len(), params.lora_adapter.as_deref());
    let reservation = match reserve_kv_pages_async(&state, &engine, ids.len(), &params).await {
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
            decode_special,
            starts_in_think,
            hide_reasoning,
            emit_usage_chunk,
            req_started,
            (permit, reservation),
        )
        .into_response();
    }

    let max_tokens = params.max_tokens;
    let _permits = (permit, reservation);
    let _in_flight = state.enter_request();
    let engine_for_decode = Arc::clone(&engine);
    let res =
        run_token_generation_with_timeout(&state, engine, batcher, &model_id, ids, params).await;
    match res {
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
            let decode_text = if decode_special {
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
                    "total_tokens": stats.prompt_tokens.saturating_add(stats.generated_tokens),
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
    req_started: Instant,
    permit: (OwnedSemaphorePermit, Option<OwnedSemaphorePermit>),
) -> impl IntoResponse {
    let (tx, mut rx) = mpsc::unbounded_channel::<TokenEvent>();
    let (ev_tx, ev_rx) = mpsc::channel::<Result<Event, Infallible>>(64);
    let cancel = Arc::new(std::sync::atomic::AtomicBool::new(false));
    let failure_recorded = Arc::new(std::sync::atomic::AtomicBool::new(false));
    let now = epoch_secs();
    let req_id = format!("chatcmpl-dubu-{}", Uuid::new_v4().simple());
    let max_tokens = params.max_tokens;
    let decoder = use_reasoning.then(|| Arc::clone(&engine));
    let prefix_eligible = engine.prefix_cache_eligible(ids.len(), params.lora_adapter.as_deref());
    let deadline = tokio::time::Instant::now() + state.request_timeout();
    let stats_rx = spawn_generation_stream(
        Arc::clone(&state),
        engine,
        batcher,
        model_id.clone(),
        "POST /v1/chat/completions (stream)",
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

        // Pre-format static JSON chunk prefix once per stream to avoid per-token Value trees.
        let mut chunk_prefix = String::with_capacity(128 + req_id.len() + model_id.len());
        chunk_prefix.push_str(r#"{"id":"#);
        push_json_str(&mut chunk_prefix, &req_id);
        chunk_prefix.push_str(r#","object":"chat.completion.chunk","created":"#);
        chunk_prefix.push_str(&now.to_string());
        chunk_prefix.push_str(r#","model":"#);
        push_json_str(&mut chunk_prefix, &model_id);
        chunk_prefix.push_str(r#","choices":[{"index":0,"delta":{"#);
        let chunk_suffix = r#"},"finish_reason":null}]}"#;
        // OpenAI SSE spec: initial chunk carries assistant role.
        let mut init_buf = String::with_capacity(chunk_prefix.len() + chunk_suffix.len() + 36);
        init_buf.push_str(&chunk_prefix);
        init_buf.push_str(r#""role":"assistant","content":""#);
        init_buf.push_str(chunk_suffix);
        if ev_tx
            .send(Ok(Event::default().data(init_buf)))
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
            let chunk_prefix = &chunk_prefix;
            let ev_tx = &ev_tx;
            async move {
                let emit_reasoning = !hide_reasoning && !step.reasoning.is_empty();
                let emit_content = !step.content.is_empty();
                if emit_reasoning || emit_content {
                    let mut buf = String::with_capacity(
                        chunk_prefix.len()
                            + chunk_suffix.len()
                            + step.reasoning.len()
                            + step.content.len()
                            + 40,
                    );
                    buf.push_str(chunk_prefix);
                    if emit_reasoning {
                        buf.push_str(r#""reasoning_content":"#);
                        push_json_str(&mut buf, &step.reasoning);
                        if emit_content {
                            buf.push(',');
                        }
                    }
                    if emit_content {
                        buf.push_str(r#""content":"#);
                        push_json_str(&mut buf, &step.content);
                    }
                    buf.push_str(chunk_suffix);
                    if ev_tx.send(Ok(Event::default().data(buf))).await.is_err() {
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
                    state.record_timeout_once(&model_id, &failure_recorded);
                    send_sse_error_and_done(&ev_tx, "request timed out", "timeout_error").await;
                    return;
                }
                maybe = rx.recv() => {
                    let Some(ev) = maybe else {
                        let tail = utf8.push_str("", true);
                        let step = parser.push_step(&tail, true);
                        let _ = send_step(step).await;
                        break;
                    };
                    let mut raw_piece = match &decoder {
                        Some(engine) if ev.text.is_empty() => {
                            let raw = engine.tokenizer.decode(&[ev.token_id], false);
                            if parser.is_channel_marker(&raw) { raw } else { ev.text }
                        }
                        _ => ev.text,
                    };
                    let mut finished = ev.finished;
                    // Coalesce immediately buffered token bursts (0 ms added latency when idle).
                    let mut coalesced = 0usize;
                    while !finished && coalesced < 15 {
                        match rx.try_recv() {
                            Ok(next_ev) => {
                                coalesced += 1;
                                let next_piece = match &decoder {
                                    Some(engine) if next_ev.text.is_empty() => {
                                        let raw = engine.tokenizer.decode(&[next_ev.token_id], false);
                                        if parser.is_channel_marker(&raw) { raw } else { next_ev.text }
                                    }
                                    _ => next_ev.text,
                                };
                                raw_piece.push_str(&next_piece);
                                finished = next_ev.finished;
                            }
                            Err(_) => break,
                        }
                    }
                    let safe_piece = utf8.push_str(&raw_piece, finished);
                    let step = parser.push_step(&safe_piece, finished);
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
                    if finished {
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
                state.record_timeout_once(&model_id, &failure_recorded);
                send_sse_error_and_done(&ev_tx, "request timed out", "timeout_error").await;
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
                            "total_tokens": stats.prompt_tokens.saturating_add(stats.generated_tokens),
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
            Ok(Err(err)) => send_sse_error_and_done(&ev_tx, &err, "server_error").await,
            Err(_) => {
                send_sse_error_and_done(
                    &ev_tx,
                    "generation stream terminated unexpectedly",
                    "server_error",
                )
                .await;
            }
        }
    });

    Sse::new(ReceiverStream(ev_rx)).keep_alive(
        KeepAlive::new()
            .interval(Duration::from_secs(15))
            .text("keepalive"),
    )
}
