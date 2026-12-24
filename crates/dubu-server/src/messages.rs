use std::sync::Arc;
use std::sync::atomic::AtomicBool;

use axum::Json;
use axum::extract::State;
use axum::http::StatusCode;
use axum::response::sse::{Event, KeepAlive, Sse};
use axum::response::{IntoResponse, Response};
use dubu::serving::ChatMessage;
use dubu::serving::{GenerateParams, GenerationStats, KvCompactionMode, TokenEvent};
use serde::Deserialize;
use serde_json::{Value, json};
use tokio::sync::mpsc;
use uuid::Uuid;

use crate::compact::ReceiverStream;
use crate::error::anthropic_error;
use crate::parsing::{apply_stop_strings, parse_minimax_output, validate_stops};
use crate::state::{
    GenerationCallError, ServerState, run_text_generation_with_timeout, validate_sampling_params,
};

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
}

#[derive(Debug, Deserialize)]
pub(crate) struct AnthropicMessage {
    pub role: String,
    pub content: Value,
}

fn extract_text(value: &Value) -> String {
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
            .join(""),
        Value::Null => String::new(),
        other => other.to_string(),
    }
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
    if validate_sampling_params(temperature, top_p).is_err() {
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
        .resolve_or_load_engine_and_lora(req.model.as_deref(), None)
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

    let mut chat_msgs = Vec::with_capacity(req.messages.len() + 1);
    if let Some(sys) = req.system.as_ref() {
        let sys_text = extract_text(sys);
        if !sys_text.is_empty() {
            chat_msgs.push(ChatMessage {
                role: "system".to_owned(),
                content: sys_text,
            });
        }
    }
    for msg in &req.messages {
        chat_msgs.push(ChatMessage {
            role: msg.role.clone(),
            content: extract_text(&msg.content),
        });
    }
    let prompt = engine.format_chat(&chat_msgs);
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

    let msg_id = format!("msg_{}", Uuid::new_v4().simple());
    if !req.stream {
        let _permit = permit;
        let _in_flight = state.enter_request();
        return match run_text_generation_with_timeout(&state, engine, batcher, prompt, params).await
        {
            Ok((raw_text, _, stats)) => {
                let (text, hit_stop) = apply_stop_strings(&raw_text, &stops);
                let parsed = parse_minimax_output(&text);
                let stop_reason = if hit_stop {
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
                        "content": [{ "type": "text", "text": parsed.content }],
                        "model": model_id,
                        "stop_reason": stop_reason,
                        "stop_sequence": Value::Null,
                        "usage": {
                            "input_tokens": stats.prompt_tokens,
                            "output_tokens": stats.generated_tokens,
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
            Err(GenerationCallError::Other(err)) => anthropic_error(
                StatusCode::INTERNAL_SERVER_ERROR,
                "api_error",
                err.to_string(),
            ),
        };
    }

    let prompt_ids = engine
        .tokenizer
        .encode(&prompt, engine.tokenizer.add_bos_token);
    let prompt_tokens = prompt_ids.len();
    let (tok_tx, mut tok_rx) = mpsc::unbounded_channel::<TokenEvent>();
    let (stats_tx, stats_rx) =
        tokio::sync::oneshot::channel::<std::result::Result<GenerationStats, String>>();
    let cancel = Arc::new(AtomicBool::new(false));
    let cancel_worker = Arc::clone(&cancel);
    let in_flight = state.enter_request();
    let state_err = Arc::clone(&state);
    let deadline = tokio::time::Instant::now() + state.request_timeout();
    let max_tokens = params.max_tokens;

    if let Some(batcher) = batcher
        && !params.speculative.is_active()
        && params.kv_compaction.mode == KvCompactionMode::Off
    {
        let reply_rx = batcher.submit_tokens(prompt_ids, params, Some(tok_tx), Some(cancel_worker));
        tokio::spawn(async move {
            let _permit = permit;
            let _in_flight = in_flight;
            match reply_rx.await {
                Ok(Ok((_, stats))) => {
                    let _ = stats_tx.send(Ok(stats));
                }
                Ok(Err(e)) => {
                    let msg = e.to_string();
                    state_err.note_error("POST /v1/messages (stream)", &msg);
                    let _ = stats_tx.send(Err(msg));
                }
                Err(_) => {
                    let _ = stats_tx.send(Err("generation worker dropped".to_owned()));
                }
            }
        });
    } else {
        tokio::task::spawn_blocking(move || {
            let _permit = permit;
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
                    state_err.note_error("POST /v1/messages (stream)", &msg);
                    msg
                });
            let _ = stats_tx.send(res);
        });
    }

    let (sse_tx, sse_rx) =
        mpsc::channel::<std::result::Result<Event, std::convert::Infallible>>(64);
    tokio::spawn(async move {
        let send = |event: &str, data: Value| {
            let tx = sse_tx.clone();
            let ev = event.to_owned();
            async move {
                let _ = tx
                    .send(Ok(Event::default().event(ev).data(data.to_string())))
                    .await;
            }
        };
        send(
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
                    "usage": { "input_tokens": prompt_tokens, "output_tokens": 0 }
                }
            }),
        )
        .await;
        send(
            "content_block_start",
            json!({
                "type": "content_block_start",
                "index": 0,
                "content_block": { "type": "text", "text": "" }
            }),
        )
        .await;

        let mut emitted = String::new();
        let mut hit_stop = false;
        let mut output_tokens = 0usize;
        while let Ok(Some(ev)) = tokio::time::timeout_at(deadline, tok_rx.recv()).await {
            if ev.text.is_empty() {
                continue;
            }
            emitted.push_str(&ev.text);
            let (clipped, stopped) = apply_stop_strings(&emitted, &stops);
            if stopped {
                let prev_len = emitted.len() - ev.text.len();
                if clipped.len() > prev_len {
                    let tail = &clipped[prev_len..];
                    send(
                        "content_block_delta",
                        json!({
                            "type": "content_block_delta",
                            "index": 0,
                            "delta": { "type": "text_delta", "text": tail }
                        }),
                    )
                    .await;
                }
                hit_stop = true;
                cancel.store(true, std::sync::atomic::Ordering::Relaxed);
                break;
            }
            output_tokens += 1;
            send(
                "content_block_delta",
                json!({
                    "type": "content_block_delta",
                    "index": 0,
                    "delta": { "type": "text_delta", "text": ev.text }
                }),
            )
            .await;
        }
        if let Ok(Ok(Ok(stats))) = tokio::time::timeout_at(deadline, stats_rx).await {
            output_tokens = stats.generated_tokens;
        }
        send(
            "content_block_stop",
            json!({ "type": "content_block_stop", "index": 0 }),
        )
        .await;
        let stop_reason = if hit_stop {
            "stop_sequence"
        } else if output_tokens >= max_tokens {
            "max_tokens"
        } else {
            "end_turn"
        };
        send(
            "message_delta",
            json!({
                "type": "message_delta",
                "delta": { "stop_reason": stop_reason, "stop_sequence": Value::Null },
                "usage": { "output_tokens": output_tokens }
            }),
        )
        .await;
        send("message_stop", json!({ "type": "message_stop" })).await;
    });

    Sse::new(ReceiverStream(sse_rx))
        .keep_alive(KeepAlive::default())
        .into_response()
}
