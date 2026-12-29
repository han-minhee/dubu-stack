use std::sync::Arc;
use std::sync::atomic::Ordering;

use axum::Json;
use axum::extract::State;
use axum::http::StatusCode;
use axum::response::{IntoResponse, Response};
use base64::Engine as _;
use base64::engine::general_purpose::STANDARD as BASE64;
use serde::Deserialize;
use serde_json::{Value, json};

use crate::error::openai_error;
use crate::state::{ServerState, timeout_error_response};

#[derive(Deserialize)]
pub(crate) struct EmbeddingReq {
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

pub(crate) async fn embeddings(
    State(state): State<Arc<ServerState>>,
    Json(req): Json<EmbeddingReq>,
) -> Response {
    let permit = match state.acquire_request_slot_async().await {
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
