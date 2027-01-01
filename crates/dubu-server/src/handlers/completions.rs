use std::convert::Infallible;
use std::sync::Arc;
use std::sync::atomic::Ordering;
use std::time::{Duration, Instant};

use crate::serving::{ContinuousBatcher, Engine, GenerateParams, KvCompactionParams, TokenEvent};
use axum::Json;
use axum::extract::State;
use axum::response::sse::{Event, KeepAlive, Sse};
use axum::response::{IntoResponse, Response};
use serde::Deserialize;
use serde_json::json;
use tokio::sync::{OwnedSemaphorePermit, mpsc};
use uuid::Uuid;

use super::{
    StreamOptions, reserve_kv_pages_async, send_sse_error_and_done, spawn_generation_stream,
};
use crate::compact::{ReceiverStream, epoch_secs};
use crate::metrics::{build_timings_json, push_json_str};
use crate::parsing::{
    StopParam, apply_stop_strings, find_stop_match, safe_char_split, validate_stops,
};
use crate::state::{
    GenerationCallError, ServerState, run_token_generation_with_timeout, timeout_error_response,
    validate_sampling_params,
};
use crate::tool_parsers::Utf8StreamGuard;
use crate::utility::format_fim_prompt_from_engine;

fn stream_flush_plan(
    emitted: &str,
    stops: &[String],
    holdback_bytes: usize,
    finished: bool,
) -> (usize, bool) {
    let stop_at = find_stop_match(emitted, stops).map(|(pos, _)| pos);
    let flush_len = if finished || stop_at.is_some() {
        stop_at.unwrap_or(emitted.len())
    } else {
        safe_char_split(emitted, emitted.len().saturating_sub(holdback_bytes))
    };
    (flush_len, stop_at.is_some())
}

#[derive(Deserialize)]
pub(crate) struct CompletionReq {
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
    #[serde(default)]
    #[allow(dead_code)]
    pub(super) prompt_cache_key: Option<String>,
}

pub(crate) async fn openai_completions(
    State(state): State<Arc<ServerState>>,
    Json(req): Json<CompletionReq>,
) -> Response {
    let req_started = Instant::now();
    let permit = match state.acquire_request_slot_async().await {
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
    let prefix_eligible = engine.prefix_cache_eligible(ids.len(), params.lora_adapter.as_deref());
    let reservation = match reserve_kv_pages_async(&state, &engine, ids.len(), &params).await {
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
            prefix_eligible,
            req_started,
            (permit, reservation),
        )
        .into_response();
    }

    let _permits = (permit, reservation);
    let _in_flight = state.enter_request();
    let res =
        run_token_generation_with_timeout(&state, engine, batcher, &model_id, ids, params).await;
    match res {
        Ok((raw_text, _ids, stats)) => {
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
                    "total_tokens": stats.prompt_tokens.saturating_add(stats.generated_tokens),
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
    prefix_eligible: bool,
    req_started: Instant,
    permit: (OwnedSemaphorePermit, Option<OwnedSemaphorePermit>),
) -> impl IntoResponse {
    let (tx, mut rx) = mpsc::unbounded_channel::<TokenEvent>();
    let (ev_tx, ev_rx) = mpsc::channel::<Result<Event, Infallible>>(64);
    let cancel = Arc::new(std::sync::atomic::AtomicBool::new(false));
    let failure_recorded = Arc::new(std::sync::atomic::AtomicBool::new(false));
    let now = epoch_secs();
    let req_id = format!("cmpl-dubu-{}", Uuid::new_v4().simple());
    let max_tokens = params.max_tokens;
    let deadline = tokio::time::Instant::now() + state.request_timeout();
    let stats_rx = spawn_generation_stream(
        Arc::clone(&state),
        engine,
        batcher,
        model_id.clone(),
        "POST /v1/completions (stream)",
        ids,
        params,
        tx,
        Arc::clone(&cancel),
        Arc::clone(&failure_recorded),
        permit,
    );

    tokio::spawn(async move {
        let mut utf8 = Utf8StreamGuard::default();
        let mut emitted = String::new();
        let mut sent_len = 0usize;
        let mut hit_stop = false;
        let holdback_bytes = stops
            .iter()
            .map(String::len)
            .max()
            .unwrap_or(0)
            .saturating_sub(1);
        let mut chunk_prefix = String::with_capacity(112 + req_id.len() + model_id.len());
        chunk_prefix.push_str(r#"{"id":"#);
        push_json_str(&mut chunk_prefix, &req_id);
        chunk_prefix.push_str(r#","object":"text_completion","created":"#);
        chunk_prefix.push_str(&now.to_string());
        chunk_prefix.push_str(r#","model":"#);
        push_json_str(&mut chunk_prefix, &model_id);
        chunk_prefix.push_str(r#","choices":[{"index":0,"text":"#);
        let chunk_suffix = r#","finish_reason":null}]}"#;
        let mut sse_buf = String::with_capacity(chunk_prefix.len() + chunk_suffix.len() + 64);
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
                        // Flush any UTF-8/stop-holdback tail buffered before the channel closed.
                        let safe = utf8.push_str("", true);
                        if !safe.is_empty() {
                            emitted.push_str(&safe);
                        }
                        if !hit_stop && sent_len < emitted.len() {
                            let (flush_len, stopped) =
                                stream_flush_plan(&emitted, &stops, holdback_bytes, true);
                            if flush_len > sent_len {
                                sse_buf.clear();
                                sse_buf.push_str(&chunk_prefix);
                                push_json_str(&mut sse_buf, &emitted[sent_len..flush_len]);
                                sse_buf.push_str(chunk_suffix);
                                if ev_tx
                                    .send(Ok(Event::default().data(sse_buf.as_str())))
                                    .await
                                    .is_err()
                                {
                                    cancel.store(true, Ordering::Relaxed);
                                    state.metrics.requests_cancelled.fetch_add(1, Ordering::Relaxed);
                                    return;
                                }
                            }
                            if stopped {
                                hit_stop = true;
                            }
                        }
                        break;
                    };
                    let mut raw_text = ev.text;
                    let mut finished = ev.finished;
                    let mut coalesced = 0usize;
                    while !finished && coalesced < 15 {
                        match rx.try_recv() {
                            Ok(next_ev) => {
                                coalesced += 1;
                                raw_text.push_str(&next_ev.text);
                                finished = next_ev.finished;
                            }
                            Err(_) => break,
                        }
                    }
                    let safe = utf8.push_str(&raw_text, finished);
                    if !safe.is_empty() {
                        emitted.push_str(&safe);
                    }
                    if !safe.is_empty() || finished {
                        let (flush_len, stopped) =
                            stream_flush_plan(&emitted, &stops, holdback_bytes, finished);
                        if flush_len > sent_len {
                            sse_buf.clear();
                            sse_buf.push_str(&chunk_prefix);
                            push_json_str(&mut sse_buf, &emitted[sent_len..flush_len]);
                            sse_buf.push_str(chunk_suffix);
                            if ev_tx
                                .send(Ok(Event::default().data(sse_buf.as_str())))
                                .await
                                .is_err()
                            {
                                cancel.store(true, Ordering::Relaxed);
                                state.metrics.requests_cancelled.fetch_add(1, Ordering::Relaxed);
                                return;
                            }
                            sent_len = flush_len;
                        }
                        if stopped {
                            hit_stop = true;
                            cancel.store(true, Ordering::Relaxed);
                            break;
                        }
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

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn completion_stream_holds_back_partial_stop_and_flushes_clean_prefix() {
        let stops = vec!["STOP".to_string()];
        let holdback = stops.iter().map(String::len).max().unwrap_or(0) - 1;
        let (flush_len, stopped) = stream_flush_plan("answer ST", &stops, holdback, false);
        assert_eq!(flush_len, 6);
        assert!(!stopped);
        let (flush_len, stopped) = stream_flush_plan("answer STOP tail", &stops, holdback, false);
        assert_eq!(flush_len, 7);
        assert!(stopped);
        let (flush_len, stopped) = stream_flush_plan("answer ST", &stops, holdback, true);
        assert_eq!(flush_len, 9);
        assert!(!stopped);
    }
}
