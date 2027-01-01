use std::convert::Infallible;
use std::sync::Arc;
use std::sync::atomic::{AtomicBool, Ordering};
use std::time::Instant;

use axum::Json;
use axum::extract::State;
use axum::http::StatusCode;
use axum::response::sse::{Event, KeepAlive, Sse};
use axum::response::{IntoResponse, Response};
use dubu::serving::{ChatMessage, GenerateParams, KvCompactionMode, TokenEvent};
use serde::Deserialize;
use serde_json::{Value, json};
use tokio::sync::mpsc;

use crate::compact::ReceiverStream;
use crate::error::openai_error;
use crate::handlers::{ApiChatMessage, resolve_request_reasoning};
use crate::metrics::build_timings_json;
use crate::parsing::{StopParam, apply_stop_strings, validate_stops};
use crate::state::{
    GenerationCallError, ServerState, batcher_eligible_for_params,
    run_token_generation_with_timeout, timeout_error_response, validate_sampling_params,
};
use crate::tool_parsers::{Utf8StreamGuard, build_tool_prompt_instruction, normalize_tools};

#[derive(Deserialize)]
pub(crate) struct TokenizeReq {
    #[serde(default)]
    model: Option<String>,
    #[serde(default)]
    content: Option<String>,
    #[serde(default)]
    prompt: Option<String>,
    #[serde(default = "default_true")]
    add_special: bool,
}

fn default_true() -> bool {
    true
}

pub(crate) async fn tokenize_handler(
    State(state): State<Arc<ServerState>>,
    Json(req): Json<TokenizeReq>,
) -> Response {
    let text = req.content.or(req.prompt).unwrap_or_default();
    let (model_id, engine) = match state.resolve_or_load_slot(req.model.as_deref()).await {
        Ok((id, eng, _)) => (id, eng),
        Err(e) => return e.into_response(),
    };
    let add_bos = req.add_special && engine.tokenizer.add_bos_token;
    let tokens = engine.tokenizer.encode(&text, add_bos);
    let count = tokens.len();
    Json(json!({
        "model": model_id,
        "tokens": tokens,
        "count": count,
    }))
    .into_response()
}

#[derive(Deserialize)]
pub(crate) struct DetokenizeReq {
    #[serde(default)]
    model: Option<String>,
    tokens: Vec<u32>,
    #[serde(default)]
    skip_special_tokens: bool,
}

pub(crate) async fn detokenize_handler(
    State(state): State<Arc<ServerState>>,
    Json(req): Json<DetokenizeReq>,
) -> Response {
    let (model_id, engine) = match state.resolve_or_load_slot(req.model.as_deref()).await {
        Ok((id, eng, _)) => (id, eng),
        Err(e) => return e.into_response(),
    };
    let content = engine
        .tokenizer
        .decode(&req.tokens, req.skip_special_tokens);
    Json(json!({
        "model": model_id,
        "content": content,
    }))
    .into_response()
}

#[derive(Deserialize)]
pub(crate) struct ApplyTemplateReq {
    #[serde(default)]
    model: Option<String>,
    messages: Vec<ApiChatMessage>,
    #[serde(default)]
    reasoning: Option<bool>,
    #[serde(default)]
    reasoning_effort: Option<String>,
    #[serde(default)]
    chat_template_kwargs: Option<Value>,
    #[serde(default)]
    tools: Option<Vec<Value>>,
    #[serde(default)]
    tool_choice: Option<Value>,
    #[serde(default)]
    parallel_tool_calls: Option<bool>,
}

pub(crate) async fn apply_template_handler(
    State(state): State<Arc<ServerState>>,
    Json(req): Json<ApplyTemplateReq>,
) -> Response {
    let (model_id, engine) = match state.resolve_or_load_slot(req.model.as_deref()).await {
        Ok((id, eng, _)) => (id, eng),
        Err(e) => return e.into_response(),
    };
    let mut chat_msgs: Vec<ChatMessage> = req
        .messages
        .into_iter()
        .map(ApiChatMessage::into_chat_message)
        .collect();
    let tools = normalize_tools(req.tools.as_deref());
    if let Some(instr) =
        build_tool_prompt_instruction(&tools, req.tool_choice.as_ref(), req.parallel_tool_calls)
    {
        if let Some(first) = chat_msgs.first_mut().filter(|m| m.role == "system") {
            first.content.push_str("\n\n");
            first.content.push_str(&instr);
        } else {
            chat_msgs.insert(
                0,
                ChatMessage {
                    role: "system".to_owned(),
                    content: instr,
                },
            );
        }
    }
    let use_reasoning = resolve_request_reasoning(
        req.reasoning.unwrap_or(state.defaults.reasoning),
        req.reasoning_effort.as_deref(),
        req.chat_template_kwargs.as_ref(),
    );
    let prompt = engine.format_chat_with_reasoning(&chat_msgs, use_reasoning);
    let token_count = engine
        .tokenizer
        .encode(&prompt, engine.tokenizer.add_bos_token)
        .len();
    Json(json!({
        "model": model_id,
        "prompt": prompt,
        "token_count": token_count,
    }))
    .into_response()
}

pub(crate) fn format_fim_prompt_from_engine(
    engine: &dubu::serving::Engine,
    prefix: &str,
    suffix: &str,
) -> String {
    let tok = &engine.tokenizer;
    if tok.token_to_id.contains_key("<|fim_prefix|>")
        && tok.token_to_id.contains_key("<|fim_suffix|>")
        && tok.token_to_id.contains_key("<|fim_middle|>")
    {
        format!("<|fim_prefix|>{prefix}<|fim_suffix|>{suffix}<|fim_middle|>")
    } else if tok.token_to_id.contains_key("<｜fim▁begin｜>") {
        format!("<｜fim▁begin｜>{prefix}<｜fim▁hole｜>{suffix}<｜fim▁end｜>")
    } else if tok.token_to_id.contains_key("<fim_prefix>") {
        format!("<fim_prefix>{prefix}<fim_suffix>{suffix}<fim_middle>")
    } else {
        format!("{prefix}{suffix}")
    }
}

#[derive(Deserialize)]
pub(crate) struct InfillReq {
    #[serde(default)]
    model: Option<String>,
    #[serde(default)]
    input_prefix: String,
    #[serde(default)]
    input_suffix: String,
    #[serde(default)]
    prompt: Option<String>,
    #[serde(default)]
    max_tokens: Option<usize>,
    #[serde(default)]
    n_predict: Option<usize>,
    #[serde(default)]
    temperature: Option<f32>,
    #[serde(default)]
    top_k: Option<usize>,
    #[serde(default)]
    top_p: Option<f32>,
    #[serde(default)]
    seed: Option<u64>,
    #[serde(default)]
    stop: Option<StopParam>,
    #[serde(default)]
    stream: bool,
}

pub(crate) async fn infill_handler(
    State(state): State<Arc<ServerState>>,
    Json(req): Json<InfillReq>,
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
    let stops = req.stop.map(StopParam::into_vec).unwrap_or_default();
    if let Err(err_resp) = validate_stops(&stops) {
        return err_resp.into_response();
    }
    let (model_id, engine, batcher, lora_adapter) = match state
        .resolve_or_load_engine_and_lora(req.model.as_deref(), None)
        .await
    {
        Ok(v) => v,
        Err(e) => return e.into_response(),
    };
    let combined = if !req.input_prefix.is_empty() || !req.input_suffix.is_empty() {
        let mut p = format_fim_prompt_from_engine(&engine, &req.input_prefix, &req.input_suffix);
        if let Some(extra) = req.prompt.as_deref() {
            p.push_str(extra);
        }
        p
    } else {
        req.prompt.unwrap_or_default()
    };
    let max_tokens = req
        .max_tokens
        .or(req.n_predict)
        .unwrap_or(state.server_cfg.default_max_tokens);
    let params = GenerateParams {
        max_tokens,
        temperature,
        top_k: req.top_k.unwrap_or(40),
        top_p,
        seed: req.seed.unwrap_or(42),
        speculative: state.defaults.speculative.clone(),
        lora_adapter,
        kv_compaction: state.defaults.kv_compaction.clone(),
        ..GenerateParams::default()
    };
    let ids = engine
        .tokenizer
        .encode(&combined, engine.tokenizer.add_bos_token);
    let prefix_eligible = engine.prefix_cache_eligible(ids.len(), params.lora_adapter.as_deref());
    let reservation = if params.kv_compaction.mode == KvCompactionMode::Off {
        let required = ids.len().max(1).saturating_add(params.max_tokens);
        if required > engine.max_context_len() {
            return openai_error(
                StatusCode::BAD_REQUEST,
                "invalid_request_error",
                "context_length_exceeded",
                format!(
                    "Prompt and requested output require {required} tokens, limit {}",
                    engine.max_context_len()
                ),
            );
        }
        let Some(pages) = engine.try_reserve_chat(required) else {
            return (
                StatusCode::SERVICE_UNAVAILABLE,
                [(axum::http::header::RETRY_AFTER, "1")],
                Json(json!({"error": {"type": "server_busy", "message": "Insufficient available KV pages"}})),
            )
                .into_response();
        };
        Some(pages)
    } else {
        None
    };

    if req.stream {
        let (tx, mut rx) = mpsc::unbounded_channel::<TokenEvent>();
        let (stats_tx, stats_rx) = tokio::sync::oneshot::channel::<
            std::result::Result<dubu::serving::GenerationStats, String>,
        >();
        let (ev_tx, ev_rx) = mpsc::channel::<std::result::Result<Event, Infallible>>(64);
        let cancel = Arc::new(AtomicBool::new(false));
        let cancel_worker = Arc::clone(&cancel);
        let failure_recorded = Arc::new(AtomicBool::new(false));
        let failure_worker = Arc::clone(&failure_recorded);
        let in_flight = state.enter_request();
        let deadline = tokio::time::Instant::now() + state.request_timeout();
        let state_err = Arc::clone(&state);
        let model_err = model_id.clone();

        if let Some(batcher) = batcher
            && batcher_eligible_for_params(&params, state.suffix_batcher_enabled())
        {
            let reply_rx = batcher.submit_tokens(ids, params, Some(tx), Some(cancel_worker));
            tokio::spawn(async move {
                let _permits = (permit, reservation);
                let _in_flight = in_flight;
                let res = match reply_rx.await {
                    Ok(Ok((_, stats))) => Ok(stats),
                    Ok(Err(e)) => Err(e.to_string()),
                    Err(e) => Err(e.to_string()),
                };
                if let Err(ref msg) = res {
                    state_err.record_worker_error_once(
                        &model_err,
                        "POST /infill (stream)",
                        msg,
                        &failure_worker,
                    );
                }
                let _ = stats_tx.send(res);
            });
        } else {
            tokio::task::spawn_blocking(move || {
                let _permits = (permit, reservation);
                let _in_flight = in_flight;
                let res = engine
                    .generate_tokens_cancellable(&ids, &params, Some(tx), Some(cancel_worker))
                    .map(|(_, s)| s)
                    .map_err(|e| e.to_string());
                if let Err(ref msg) = res {
                    state_err.record_worker_error_once(
                        &model_err,
                        "POST /infill (stream)",
                        msg,
                        &failure_worker,
                    );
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
                        state.record_timeout_once(&model_id, &failure_recorded);
                        let _ = ev_tx.send(Ok(Event::default().data(json!({
                            "content": "", "stop": true, "error": "request timed out"
                        }).to_string()))).await;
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
                                    let _ = ev_tx.send(Ok(Event::default().data(json!({
                                        "content": &clipped[prev_len..],
                                        "stop": false
                                    }).to_string()))).await;
                                }
                                hit_stop = true;
                                cancel.store(true, Ordering::Relaxed);
                                break;
                            }
                            if ev_tx.send(Ok(Event::default().data(json!({
                                "content": safe,
                                "stop": false
                            }).to_string()))).await.is_err() {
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
            match tokio::time::timeout_at(deadline, stats_rx).await {
                Ok(Ok(Ok(stats))) => {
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
                    let _ = ev_tx
                        .send(Ok(Event::default().data(
                            json!({
                                "content": "",
                                "stop": true,
                                "stopped_limit": !hit_stop && stats.generated_tokens >= max_tokens,
                                "timings": build_timings_json(&stats),
                            })
                            .to_string(),
                        )))
                        .await;
                }
                Ok(Ok(Err(err))) => {
                    let _ = ev_tx
                        .send(Ok(Event::default().data(
                            json!({
                                "content": "",
                                "stop": true,
                                "error": err,
                            })
                            .to_string(),
                        )))
                        .await;
                }
                Ok(Err(_)) => {
                    let _ = ev_tx
                        .send(Ok(Event::default().data(
                            json!({
                                "content": "",
                                "stop": true,
                                "error": "generation stats channel closed",
                            })
                            .to_string(),
                        )))
                        .await;
                }
                Err(_) => {
                    cancel.store(true, Ordering::Relaxed);
                    state.record_timeout_once(&model_id, &failure_recorded);
                    let _ = ev_tx
                        .send(Ok(Event::default().data(
                            json!({
                                "content": "",
                                "stop": true,
                                "error": "request timed out",
                            })
                            .to_string(),
                        )))
                        .await;
                }
            }
        });
        return Sse::new(ReceiverStream(ev_rx))
            .keep_alive(KeepAlive::default())
            .into_response();
    }

    let _permits = (permit, reservation);
    let _in_flight = state.enter_request();
    match run_token_generation_with_timeout(&state, engine, batcher, &model_id, ids, params).await {
        Ok((raw_text, _out_ids, stats)) => {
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
            let (text, hit_stop) = apply_stop_strings(&raw_text, &stops);
            Json(json!({
                "model": model_id,
                "content": text,
                "stop": true,
                "stopped_word": hit_stop,
                "stopped_limit": !hit_stop && stats.generated_tokens >= max_tokens,
                "timings": build_timings_json(&stats),
                "dubu_stats": stats,
            }))
            .into_response()
        }
        Err(GenerationCallError::Timeout) => timeout_error_response(),
        Err(GenerationCallError::Other(e)) => {
            state.metrics_registry.record_model_failure(&model_id);
            let msg = e.to_string();
            let status = state.note_error("POST /infill", &msg);
            (status, Json(json!({"error": msg}))).into_response()
        }
    }
}

pub(crate) async fn props_handler(State(state): State<Arc<ServerState>>) -> Json<Value> {
    let models = state.slot_status_json();
    let loaded = models
        .iter()
        .find(|m| m.pointer("/status/value").and_then(Value::as_str) == Some("loaded"));
    let total_slots = state.server_cfg.max_concurrent_requests;
    let n_ctx = loaded
        .and_then(|m| m.get("max_model_len").and_then(Value::as_u64))
        .unwrap_or(0);
    Json(json!({
        "default_generation_settings": {
            "n_ctx": n_ctx,
            "max_tokens": state.server_cfg.default_max_tokens,
            "temperature": 0.0,
            "top_k": 40,
            "top_p": 0.95,
        },
        "total_slots": total_slots,
        "model_alias": loaded.and_then(|m| m.get("id").and_then(Value::as_str)),
        "chat_template_caps": {
            "supports_tools": true,
            "supports_reasoning_effort": true,
            "supports_prefix_cache": true,
            "supports_compaction": true,
        },
        "webui_enabled": crate::webui::webui_enabled(),
        "sleep_idle_seconds": crate::idle::sleep_idle_ttl_from_env().map(|d| d.as_secs()),
        "models": models,
    }))
}

pub(crate) async fn slots_handler(State(state): State<Arc<ServerState>>) -> Json<Value> {
    let models: Vec<Value> = {
        let guard = state
            .slots
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        guard
            .values()
            .map(|s| {
                let batcher = s.batcher.as_ref().map(|b| b.stats());
                json!({
                    "id": s.spec.id,
                    "state": s.state,
                    "n_ctx": s.engine.as_ref().map_or(s.spec.max_context_len, |e| e.max_context_len()),
                    "is_processing": batcher.as_ref().is_some_and(|b| b.active_slots > 0 || b.prefilling_slots > 0),
                    "active_slots": batcher.as_ref().map_or(0, |b| b.active_slots),
                    "prefilling_slots": batcher.as_ref().map_or(0, |b| b.prefilling_slots),
                    "queued_requests": batcher.as_ref().map_or(0, |b| b.queued_requests),
                    "max_batch": batcher.as_ref().map_or(s.spec.max_batch.unwrap_or(1), |b| b.max_batch),
                    "kv_used_blocks": s.engine.as_ref().map(|e| e.kv_used_blocks()),
                    "kv_max_blocks": s.engine.as_ref().map(|e| e.kv_max_blocks()),
                })
            })
            .collect()
    };
    Json(json!({
        "total_request_slots": state.server_cfg.max_concurrent_requests,
        "available_request_slots": state.concurrency.available_permits(),
        "models": models,
    }))
}
