use std::convert::Infallible;
use std::fmt::Write as _;
use std::sync::Arc;
use std::sync::atomic::{AtomicBool, Ordering};
use std::time::{Duration, Instant};

use crate::serving::{
    ChatMessage, ContinuousBatcher, Engine, GenerateParams, GenerationStats, KvCompactionParams,
    TokenEvent,
};
use axum::Json;
use axum::extract::{Path, State};
use axum::http::StatusCode;
use axum::response::sse::{Event, KeepAlive, Sse};
use axum::response::{IntoResponse, Response};
use serde::Deserialize;
use serde_json::{Value, json};
use tokio::sync::{OwnedSemaphorePermit, mpsc};
use uuid::Uuid;

use crate::error::openai_error;
use crate::handlers::{
    inject_system_instruction, reserve_kv_pages_async, resolve_request_reasoning_level,
};
use crate::metrics::push_json_str;
use crate::parsing::{
    SseStreamParser, StopParam, apply_stop_strings, parse_assistant_output, validate_stops,
};
use crate::state::{
    GenerationCallError, ServerState, StoredResponse, batcher_eligible_for_params,
    run_token_generation_with_timeout, timeout_error_response, validate_sampling_params,
};
use crate::tool_parsers::{Utf8StreamGuard, build_tool_prompt_instruction, normalize_tools};
use crate::{ReceiverStream, epoch_secs};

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
    #[serde(default = "default_store")]
    store: bool,
    #[serde(default)]
    stop: Option<StopParam>,
    #[serde(default)]
    lora_adapter: Option<String>,
    #[serde(default)]
    kv_compaction: Option<KvCompactionParams>,
    #[serde(default)]
    tools: Option<Vec<Value>>,
    #[serde(default)]
    tool_choice: Option<Value>,
    #[serde(default)]
    parallel_tool_calls: Option<bool>,
    #[serde(default)]
    reasoning: Option<Value>,
    #[serde(default)]
    #[allow(dead_code)]
    prompt_cache_key: Option<String>,
}

fn default_store() -> bool {
    true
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
                match item.get("type").and_then(Value::as_str) {
                    Some("function_call") => {
                        let name = item.get("name").and_then(Value::as_str).unwrap_or("tool");
                        let args = item
                            .get("arguments")
                            .and_then(Value::as_str)
                            .unwrap_or("{}");
                        messages.push(ChatMessage {
                            role: "assistant".to_owned(),
                            content: format!(
                                "<tool_call>{}</tool_call>",
                                json!({"name": name, "arguments": args})
                            ),
                        });
                    }
                    Some("function_call_output") => {
                        let call_id = item
                            .get("call_id")
                            .and_then(Value::as_str)
                            .unwrap_or("tool");
                        let out = item
                            .get("output")
                            .map(extract_item_text)
                            .unwrap_or_default();
                        messages.push(ChatMessage {
                            role: "tool".to_owned(),
                            content: format!("[tool:{call_id}] {out}"),
                        });
                    }
                    _ => {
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

pub(crate) async fn get_response_handler(
    State(state): State<Arc<ServerState>>,
    Path(id): Path<String>,
) -> Response {
    match state.get_stored_response(&id) {
        Some(body) => (StatusCode::OK, Json(body)).into_response(),
        None => openai_error(
            StatusCode::NOT_FOUND,
            "invalid_request_error",
            "response_not_found",
            format!("unknown response '{id}'"),
        ),
    }
}

pub(crate) async fn delete_response_handler(
    State(state): State<Arc<ServerState>>,
    Path(id): Path<String>,
) -> Response {
    if state.delete_stored_response(&id) {
        (
            StatusCode::OK,
            Json(json!({ "id": id, "object": "response.deleted", "deleted": true })),
        )
            .into_response()
    } else {
        openai_error(
            StatusCode::NOT_FOUND,
            "invalid_request_error",
            "response_not_found",
            format!("unknown response '{id}'"),
        )
    }
}

pub(crate) async fn cancel_response_handler(
    State(state): State<Arc<ServerState>>,
    Path(id): Path<String>,
) -> Response {
    match state.cancel_stored_response(&id) {
        Some(body) => (StatusCode::OK, Json(body)).into_response(),
        None => openai_error(
            StatusCode::NOT_FOUND,
            "invalid_request_error",
            "response_not_found",
            format!("unknown response '{id}'"),
        ),
    }
}

pub(crate) async fn responses_handler(
    State(state): State<Arc<ServerState>>,
    Json(req): Json<ResponsesReq>,
) -> Response {
    let req_started = Instant::now();
    let permit = match state.acquire_request_slot_async().await {
        Ok(p) => p,
        Err(resp) => return resp,
    };
    let temperature = req.temperature.unwrap_or(0.0);
    let top_p = req.top_p.unwrap_or(0.95);
    if let Err(err_resp) = validate_sampling_params(temperature, top_p) {
        return err_resp.into_response();
    }
    let mut messages = match build_messages(&state, &req) {
        Ok(m) => m,
        Err(err_resp) => return err_resp.into_response(),
    };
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
    let tools = normalize_tools(req.tools.as_deref());
    if let Some(instr) =
        build_tool_prompt_instruction(&tools, req.tool_choice.as_ref(), req.parallel_tool_calls)
    {
        inject_system_instruction(&mut messages, &instr);
    }
    let effort_str = req
        .reasoning
        .as_ref()
        .and_then(|r| r.get("effort"))
        .and_then(Value::as_str);
    let use_reasoning =
        resolve_request_reasoning_level(state.defaults.reasoning, effort_str, None).is_enabled();
    let decode_special =
        use_reasoning || !tools.is_empty() || engine.tokenizer.has_channel_headers();
    let starts_in_think = use_reasoning && engine.tokenizer.reasoning_open_tag().is_some();

    let prompt = engine.format_chat_with_reasoning(&messages, use_reasoning);
    let params = GenerateParams {
        max_tokens: req
            .max_output_tokens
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

    let prompt_ids = engine
        .tokenizer
        .encode(&prompt, engine.tokenizer.add_bos_token);
    let prefix_eligible =
        engine.prefix_cache_eligible(prompt_ids.len(), params.lora_adapter.as_deref());
    let reservation = match reserve_kv_pages_async(&state, &engine, prompt_ids.len(), &params).await
    {
        Ok(r) => r,
        Err(resp) => return resp,
    };

    if req.stream {
        return stream_responses_sse(
            state,
            engine,
            batcher,
            model_id,
            messages,
            prompt_ids,
            params,
            stops,
            req.previous_response_id,
            decode_special,
            starts_in_think,
            req.store,
            req_started,
            (permit, reservation),
        )
        .into_response();
    }

    let max_tokens = params.max_tokens;
    let _permits = (permit, reservation);
    let _in_flight = state.enter_request();
    let engine_for_decode = Arc::clone(&engine);
    match run_token_generation_with_timeout(&state, engine, batcher, &model_id, prompt_ids, params)
        .await
    {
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
            let now = epoch_secs();
            let resp_id = format!("resp_dubu_{}", Uuid::new_v4().simple());
            let item_id = format!("msg_dubu_{}", Uuid::new_v4().simple());
            let decode_text = if decode_special {
                engine_for_decode.tokenizer.decode(&out_ids, false)
            } else {
                raw_text
            };
            let (trimmed, hit_stop) = apply_stop_strings(&decode_text, &stops);
            let parsed = parse_assistant_output(&trimmed, starts_in_think);
            let status = if !hit_stop && stats.generated_tokens >= max_tokens {
                "incomplete"
            } else {
                "completed"
            };
            let mut output = Vec::new();
            if let Some(ref reasoning) = parsed.reasoning_content {
                output.push(json!({
                    "id": format!("rs_dubu_{}", Uuid::new_v4().simple()),
                    "type": "reasoning",
                    "summary": [{
                        "type": "summary_text",
                        "text": reasoning,
                    }],
                }));
            }
            output.push(json!({
                "id": item_id,
                "type": "message",
                "status": status,
                "role": "assistant",
                "content": [{
                    "type": "output_text",
                    "text": parsed.content,
                    "annotations": [],
                }],
            }));
            for tc in &parsed.tool_calls {
                output.push(json!({
                    "id": format!("fc_dubu_{}", Uuid::new_v4().simple()),
                    "type": "function_call",
                    "call_id": tc["id"],
                    "name": tc["function"]["name"],
                    "arguments": tc["function"]["arguments"],
                    "status": "completed",
                }));
            }
            let body = json!({
                "id": resp_id,
                "object": "response",
                "created_at": now,
                "status": status,
                "model": model_id,
                "previous_response_id": req.previous_response_id,
                "output": output,
                "output_text": parsed.content,
                "usage": {
                    "input_tokens": stats.prompt_tokens,
                    "output_tokens": stats.generated_tokens,
                    "total_tokens": stats.prompt_tokens.saturating_add(stats.generated_tokens),
                    "input_tokens_details": {
                        "cached_tokens": stats.prefix_reused_tokens,
                    },
                    "prompt_tokens_details": {
                        "cached_tokens": stats.prefix_reused_tokens,
                    },
                },
                "dubu_stats": stats,
            });
            if req.store {
                let mut full_history = messages;
                full_history.push(ChatMessage {
                    role: "assistant".to_owned(),
                    content: parsed.content.clone(),
                });
                state.store_response(StoredResponse {
                    id: resp_id,
                    body: body.clone(),
                    messages: full_history,
                    cancel: None,
                });
            }
            Json(body).into_response()
        }
        Err(GenerationCallError::Timeout) => timeout_error_response(),
        Err(GenerationCallError::Other(e)) => {
            state.metrics_registry.record_model_failure(&model_id);
            let msg = e.to_string();
            let status = state.note_error("POST /v1/responses", &msg);
            (
                status,
                Json(json!({"error": {"message": msg, "type": "server_error"}})),
            )
                .into_response()
        }
    }
}

fn timeout_failed_response_body(resp_id: &str, created_at: u64, model: &str) -> Value {
    json!({
        "id": resp_id,
        "object": "response",
        "created_at": created_at,
        "status": "failed",
        "model": model,
        "error": { "message": "request timed out", "type": "timeout_error" },
    })
}

fn sse_event(name: &str, mut data: Value, seq: &mut u64) -> Event {
    if let Some(obj) = data.as_object_mut() {
        obj.insert("sequence_number".to_owned(), json!(*seq));
    }
    *seq += 1;
    Event::default().event(name).data(data.to_string())
}

fn sse_text_delta_event(
    buf: &mut String,
    event_name: &str,
    item_id: &str,
    output_index: usize,
    index_field: &str,
    delta: &str,
    seq: &mut u64,
) -> Event {
    buf.clear();
    buf.push_str(r#"{"type":"#);
    push_json_str(buf, event_name);
    buf.push_str(r#","item_id":"#);
    push_json_str(buf, item_id);
    let _ = write!(
        buf,
        r#","output_index":{output_index},"{index_field}":0,"delta":"#
    );
    push_json_str(buf, delta);
    let _ = write!(buf, r#","sequence_number":{}}}"#, *seq);
    *seq += 1;
    Event::default().event(event_name).data(buf.as_str())
}

#[allow(clippy::too_many_arguments)]
fn stream_responses_sse(
    state: Arc<ServerState>,
    engine: Arc<Engine>,
    batcher: Option<Arc<ContinuousBatcher>>,
    model_id: String,
    messages: Vec<ChatMessage>,
    prompt_ids: Vec<u32>,
    params: GenerateParams,
    stops: Vec<String>,
    previous_response_id: Option<String>,
    use_reasoning: bool,
    starts_in_think: bool,
    store: bool,
    req_started: Instant,
    permit: (OwnedSemaphorePermit, Option<OwnedSemaphorePermit>),
) -> impl IntoResponse {
    let (tx, mut rx) = mpsc::unbounded_channel::<TokenEvent>();
    let (stats_tx, stats_rx) =
        tokio::sync::oneshot::channel::<std::result::Result<GenerationStats, String>>();
    let (ev_tx, ev_rx) = mpsc::channel::<std::result::Result<Event, Infallible>>(64);
    let cancel = Arc::new(AtomicBool::new(false));
    let cancel_worker = Arc::clone(&cancel);
    let failure_recorded = Arc::new(AtomicBool::new(false));
    let failure_worker = Arc::clone(&failure_recorded);
    let now = epoch_secs();
    let resp_id = format!("resp_dubu_{}", Uuid::new_v4().simple());
    let msg_item_id = format!("msg_dubu_{}", Uuid::new_v4().simple());
    let rs_item_id = format!("rs_dubu_{}", Uuid::new_v4().simple());
    let max_tokens = params.max_tokens;
    let state_err = Arc::clone(&state);
    let model_err = model_id.clone();
    let decoder = use_reasoning.then(|| Arc::clone(&engine));
    let prefix_eligible =
        engine.prefix_cache_eligible(prompt_ids.len(), params.lora_adapter.as_deref());
    let in_flight = state.enter_request();
    let deadline = tokio::time::Instant::now() + state.request_timeout();

    let initial_resp = json!({
        "id": resp_id,
        "object": "response",
        "created_at": now,
        "status": "in_progress",
        "model": model_id,
        "previous_response_id": previous_response_id,
        "output": [],
    });
    if store {
        state.store_response(StoredResponse {
            id: resp_id.clone(),
            body: initial_resp.clone(),
            messages: messages.clone(),
            cancel: Some(Arc::clone(&cancel)),
        });
    }

    if let Some(batcher) = batcher
        && batcher_eligible_for_params(&params, state.suffix_batcher_enabled())
    {
        let reply_rx = batcher.submit_tokens(prompt_ids, params, Some(tx), Some(cancel_worker));
        tokio::spawn(async move {
            let _permits = permit;
            let _in_flight = in_flight;
            match reply_rx.await {
                Ok(Ok((_, stats))) => {
                    let _ = stats_tx.send(Ok(stats));
                }
                Ok(Err(e)) => {
                    let msg = e.to_string();
                    state_err.record_worker_error_once(
                        &model_err,
                        "POST /v1/responses (stream)",
                        &msg,
                        &failure_worker,
                    );
                    let _ = stats_tx.send(Err(msg));
                }
                Err(e) => {
                    let msg = e.to_string();
                    state_err.record_worker_error_once(
                        &model_err,
                        "POST /v1/responses (stream)",
                        &msg,
                        &failure_worker,
                    );
                    let _ = stats_tx.send(Err(msg));
                }
            }
        });
    } else {
        tokio::task::spawn_blocking(move || {
            let _permits = permit;
            let _in_flight = in_flight;
            match engine.generate_tokens_cancellable(
                &prompt_ids,
                &params,
                Some(tx),
                Some(cancel_worker),
            ) {
                Ok((_, stats)) => {
                    let _ = stats_tx.send(Ok(stats));
                }
                Err(e) => {
                    let msg = e.to_string();
                    state_err.record_worker_error_once(
                        &model_err,
                        "POST /v1/responses (stream)",
                        &msg,
                        &failure_worker,
                    );
                    let _ = stats_tx.send(Err(msg));
                }
            }
        });
    }

    tokio::spawn(async move {
        let mut seq = 0u64;
        for (name, payload) in [
            (
                "response.created",
                json!({ "type": "response.created", "response": initial_resp }),
            ),
            (
                "response.in_progress",
                json!({ "type": "response.in_progress", "response": initial_resp }),
            ),
        ] {
            if ev_tx
                .send(Ok(sse_event(name, payload, &mut seq)))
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
        }

        let mut parser = SseStreamParser::new_with_think(stops, starts_in_think);
        let mut utf8 = Utf8StreamGuard::default();
        let mut stopped_by_seq = false;
        let mut full_text = String::new();
        let mut full_reasoning = String::new();
        let mut next_output_idx = 0usize;
        let mut rs_idx: Option<usize> = None;
        let mut msg_idx: Option<usize> = None;
        let mut emitted_outputs: Vec<Value> = Vec::new();

        macro_rules! emit {
            ($name:expr, $payload:expr) => {{
                if ev_tx
                    .send(Ok(sse_event($name, $payload, &mut seq)))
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
            }};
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
                    let failed = timeout_failed_response_body(&resp_id, now, &model_id);
                    if store {
                        state.update_stored_response(&resp_id, failed.clone(), messages.clone());
                    }
                    let _ = ev_tx.send(Ok(sse_event("response.failed", json!({"type": "response.failed", "response": failed}), &mut seq))).await;
                    return;
                }
                maybe = rx.recv() => {
                    let Some(ev) = maybe else {
                        let tail = utf8.push_str("", true);
                        let step = parser.push_step(&tail, true);
                        if !step.reasoning.is_empty() {
                            let idx = match rs_idx {
                                Some(i) => i,
                                None => {
                                    let i = next_output_idx;
                                    next_output_idx += 1;
                                    rs_idx = Some(i);
                                    emit!("response.output_item.added", json!({
                                        "type": "response.output_item.added",
                                        "output_index": i,
                                        "item": { "id": rs_item_id, "type": "reasoning", "summary": [] }
                                    }));
                                    emit!("response.reasoning_summary_part.added", json!({
                                        "type": "response.reasoning_summary_part.added",
                                        "item_id": rs_item_id,
                                        "output_index": i,
                                        "summary_index": 0,
                                        "part": { "type": "summary_text", "text": "" }
                                    }));
                                    i
                                }
                            };
                            full_reasoning.push_str(&step.reasoning);
                            emit!("response.reasoning_summary_text.delta", json!({
                                "type": "response.reasoning_summary_text.delta",
                                "item_id": rs_item_id,
                                "output_index": idx,
                                "summary_index": 0,
                                "delta": step.reasoning,
                            }));
                        }
                        if !step.content.is_empty() {
                            let idx = match msg_idx {
                                Some(i) => i,
                                None => {
                                    let i = next_output_idx;
                                    next_output_idx += 1;
                                    msg_idx = Some(i);
                                    emit!("response.output_item.added", json!({
                                        "type": "response.output_item.added",
                                        "output_index": i,
                                        "item": {
                                            "id": msg_item_id,
                                            "type": "message",
                                            "status": "in_progress",
                                            "role": "assistant",
                                            "content": [],
                                        }
                                    }));
                                    emit!("response.content_part.added", json!({
                                        "type": "response.content_part.added",
                                        "item_id": msg_item_id,
                                        "output_index": i,
                                        "content_index": 0,
                                        "part": { "type": "output_text", "text": "", "annotations": [] }
                                    }));
                                    i
                                }
                            };
                            full_text.push_str(&step.content);
                            emit!("response.output_text.delta", json!({
                                "type": "response.output_text.delta",
                                "item_id": msg_item_id,
                                "output_index": idx,
                                "content_index": 0,
                                "delta": step.content,
                            }));
                        }
                        for tc in step.tool_deltas {
                            let fc_id = format!("fc_dubu_{}", Uuid::new_v4().simple());
                            let idx = next_output_idx;
                            next_output_idx += 1;
                            emit!("response.output_item.added", json!({
                                "type": "response.output_item.added",
                                "output_index": idx,
                                "item": {
                                    "id": fc_id,
                                    "type": "function_call",
                                    "call_id": tc.id,
                                    "name": tc.name,
                                    "arguments": "",
                                    "status": "in_progress",
                                }
                            }));
                            emit!("response.function_call_arguments.delta", json!({
                                "type": "response.function_call_arguments.delta",
                                "item_id": fc_id,
                                "output_index": idx,
                                "delta": tc.arguments,
                            }));
                            let done_item = json!({
                                "id": fc_id,
                                "type": "function_call",
                                "call_id": tc.id,
                                "name": tc.name,
                                "arguments": tc.arguments,
                                "status": "completed",
                            });
                            emit!("response.function_call_arguments.done", json!({
                                "type": "response.function_call_arguments.done",
                                "item_id": fc_id,
                                "output_index": idx,
                                "arguments": tc.arguments,
                            }));
                            emit!("response.output_item.done", json!({
                                "type": "response.output_item.done",
                                "output_index": idx,
                                "item": done_item.clone(),
                            }));
                            emitted_outputs.push(done_item);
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
                    if !step.reasoning.is_empty() {
                        let idx = match rs_idx {
                            Some(i) => i,
                            None => {
                                let i = next_output_idx;
                                next_output_idx += 1;
                                rs_idx = Some(i);
                                emit!("response.output_item.added", json!({
                                    "type": "response.output_item.added",
                                    "output_index": i,
                                    "item": { "id": rs_item_id, "type": "reasoning", "summary": [] }
                                }));
                                emit!("response.reasoning_summary_part.added", json!({
                                    "type": "response.reasoning_summary_part.added",
                                    "item_id": rs_item_id,
                                    "output_index": i,
                                    "summary_index": 0,
                                    "part": { "type": "summary_text", "text": "" }
                                }));
                                i
                            }
                        };
                        full_reasoning.push_str(&step.reasoning);
                        let mut delta_buf = String::with_capacity(128 + step.reasoning.len());
                        if ev_tx
                            .send(Ok(sse_text_delta_event(
                                &mut delta_buf,
                                "response.reasoning_summary_text.delta",
                                &rs_item_id,
                                idx,
                                "summary_index",
                                &step.reasoning,
                                &mut seq,
                            )))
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
                    }
                    if !step.content.is_empty() {
                        let idx = match msg_idx {
                            Some(i) => i,
                            None => {
                                let i = next_output_idx;
                                next_output_idx += 1;
                                msg_idx = Some(i);
                                emit!("response.output_item.added", json!({
                                    "type": "response.output_item.added",
                                    "output_index": i,
                                    "item": {
                                        "id": msg_item_id,
                                        "type": "message",
                                        "status": "in_progress",
                                        "role": "assistant",
                                        "content": [],
                                    }
                                }));
                                emit!("response.content_part.added", json!({
                                    "type": "response.content_part.added",
                                    "item_id": msg_item_id,
                                    "output_index": i,
                                    "content_index": 0,
                                    "part": { "type": "output_text", "text": "", "annotations": [] }
                                }));
                                i
                            }
                        };
                        full_text.push_str(&step.content);
                        let mut delta_buf = String::with_capacity(128 + step.content.len());
                        if ev_tx
                            .send(Ok(sse_text_delta_event(
                                &mut delta_buf,
                                "response.output_text.delta",
                                &msg_item_id,
                                idx,
                                "content_index",
                                &step.content,
                                &mut seq,
                            )))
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
                    }
                    for tc in step.tool_deltas {
                        let fc_id = format!("fc_dubu_{}", Uuid::new_v4().simple());
                        let idx = next_output_idx;
                        next_output_idx += 1;
                        emit!("response.output_item.added", json!({
                            "type": "response.output_item.added",
                            "output_index": idx,
                            "item": {
                                "id": fc_id,
                                "type": "function_call",
                                "call_id": tc.id,
                                "name": tc.name,
                                "arguments": "",
                                "status": "in_progress",
                            }
                        }));
                        emit!("response.function_call_arguments.delta", json!({
                            "type": "response.function_call_arguments.delta",
                            "item_id": fc_id,
                            "output_index": idx,
                            "delta": tc.arguments,
                        }));
                        let done_item = json!({
                            "id": fc_id,
                            "type": "function_call",
                            "call_id": tc.id,
                            "name": tc.name,
                            "arguments": tc.arguments,
                            "status": "completed",
                        });
                        emit!("response.function_call_arguments.done", json!({
                            "type": "response.function_call_arguments.done",
                            "item_id": fc_id,
                            "output_index": idx,
                            "arguments": tc.arguments,
                        }));
                        emit!("response.output_item.done", json!({
                            "type": "response.output_item.done",
                            "output_index": idx,
                            "item": done_item.clone(),
                        }));
                        emitted_outputs.push(done_item);
                    }
                    if step.hit_stop {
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

        let stats_res = tokio::select! {
            _ = ev_tx.closed() => {
                cancel.store(true, Ordering::Relaxed);
                state.metrics.requests_cancelled.fetch_add(1, Ordering::Relaxed);
                return;
            }
            _ = tokio::time::sleep_until(deadline) => {
                cancel.store(true, Ordering::Relaxed);
                state.record_timeout_once(&model_id, &failure_recorded);
                let failed = timeout_failed_response_body(&resp_id, now, &model_id);
                if store {
                    state.update_stored_response(&resp_id, failed.clone(), messages.clone());
                }
                let _ = ev_tx.send(Ok(sse_event("response.failed", json!({"type": "response.failed", "response": failed}), &mut seq))).await;
                return;
            }
            res = stats_rx => res,
        };

        let (status, usage, err_msg) = match stats_res {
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
                        "total_tokens": stats.prompt_tokens.saturating_add(stats.generated_tokens),
                        "input_tokens_details": {
                            "cached_tokens": stats.prefix_reused_tokens,
                        },
                        "prompt_tokens_details": {
                            "cached_tokens": stats.prefix_reused_tokens,
                        },
                    }),
                    None,
                )
            }
            Ok(Err(e)) => ("failed", json!({}), Some(e)),
            Err(_) => (
                "failed",
                json!({}),
                Some("generation worker dropped".to_owned()),
            ),
        };

        if status == "failed" {
            let failed_body = json!({
                "id": resp_id,
                "object": "response",
                "created_at": now,
                "status": "failed",
                "model": model_id,
                "previous_response_id": previous_response_id,
                "output": emitted_outputs,
                "error": { "message": err_msg.unwrap_or_default(), "type": "server_error" },
            });
            if store {
                state.update_stored_response(&resp_id, failed_body.clone(), messages);
            }
            let _ = ev_tx
                .send(Ok(sse_event(
                    "response.failed",
                    json!({ "type": "response.failed", "response": failed_body }),
                    &mut seq,
                )))
                .await;
            return;
        }

        if let Some(idx) = rs_idx {
            let part = json!({ "type": "summary_text", "text": full_reasoning });
            let item = json!({ "id": rs_item_id, "type": "reasoning", "summary": [part.clone()] });
            emit!(
                "response.reasoning_summary_text.done",
                json!({
                    "type": "response.reasoning_summary_text.done",
                    "item_id": rs_item_id,
                    "output_index": idx,
                    "summary_index": 0,
                    "text": full_reasoning,
                })
            );
            emit!(
                "response.reasoning_summary_part.done",
                json!({
                    "type": "response.reasoning_summary_part.done",
                    "item_id": rs_item_id,
                    "output_index": idx,
                    "summary_index": 0,
                    "part": part,
                })
            );
            emit!(
                "response.output_item.done",
                json!({
                    "type": "response.output_item.done",
                    "output_index": idx,
                    "item": item.clone(),
                })
            );
            emitted_outputs.push(item);
        }

        let m_idx = match msg_idx {
            Some(i) => i,
            None => {
                let i = next_output_idx;
                emit!(
                    "response.output_item.added",
                    json!({
                        "type": "response.output_item.added",
                        "output_index": i,
                        "item": {
                            "id": msg_item_id,
                            "type": "message",
                            "status": "in_progress",
                            "role": "assistant",
                            "content": [],
                        }
                    })
                );
                emit!(
                    "response.content_part.added",
                    json!({
                        "type": "response.content_part.added",
                        "item_id": msg_item_id,
                        "output_index": i,
                        "content_index": 0,
                        "part": { "type": "output_text", "text": "", "annotations": [] }
                    })
                );
                i
            }
        };
        let part = json!({
            "type": "output_text",
            "text": full_text,
            "annotations": [],
        });
        let msg_item = json!({
            "id": msg_item_id,
            "type": "message",
            "status": status,
            "role": "assistant",
            "content": [part.clone()],
        });
        emit!(
            "response.output_text.done",
            json!({
                "type": "response.output_text.done",
                "item_id": msg_item_id,
                "output_index": m_idx,
                "content_index": 0,
                "text": full_text,
            })
        );
        emit!(
            "response.content_part.done",
            json!({
                "type": "response.content_part.done",
                "item_id": msg_item_id,
                "output_index": m_idx,
                "content_index": 0,
                "part": part,
            })
        );
        emit!(
            "response.output_item.done",
            json!({
                "type": "response.output_item.done",
                "output_index": m_idx,
                "item": msg_item.clone(),
            })
        );
        emitted_outputs.push(msg_item);

        let completed_body = json!({
            "id": resp_id,
            "object": "response",
            "created_at": now,
            "status": status,
            "model": model_id,
            "previous_response_id": previous_response_id,
            "output": emitted_outputs,
            "output_text": full_text,
            "usage": usage,
        });
        if store {
            let mut full_history = messages;
            full_history.push(ChatMessage {
                role: "assistant".to_owned(),
                content: full_text.clone(),
            });
            state.update_stored_response(&resp_id, completed_body.clone(), full_history);
        }
        let _ = ev_tx
            .send(Ok(sse_event(
                "response.completed",
                json!({
                    "type": "response.completed",
                    "response": completed_body,
                }),
                &mut seq,
            )))
            .await;
    });

    Sse::new(ReceiverStream(ev_rx)).keep_alive(
        KeepAlive::new()
            .interval(Duration::from_secs(15))
            .text("keepalive"),
    )
}
