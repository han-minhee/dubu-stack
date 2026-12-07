use std::collections::BTreeMap;
use std::convert::Infallible;
use std::path::PathBuf;
use std::sync::{Arc, Mutex};
use std::time::{SystemTime, UNIX_EPOCH};

use anyhow::{Context, Result};
use axum::extract::State;
use axum::http::StatusCode;
use axum::response::sse::{Event, KeepAlive, Sse};
use axum::response::{IntoResponse, Response};
use axum::routing::{get, post};
use axum::{Json, Router};
pub use dubu_core::{SsdOffloadConfig, SsdOffloadMode};
use dubu_engine::{Engine, EngineConfig, GenerateParams, TokenEvent};
use dubu_kernels::UmaDevice;
use dubu_kv::KvDType;
use dubu_models::LoadOptions;
use dubu_tokenizer::ChatMessage;
use serde::{Deserialize, Serialize};
use serde_json::{Value, json};
use tokio::sync::{Mutex as AsyncMutex, mpsc};

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct CatalogModel {
    pub id: String,
    pub path: PathBuf,
    pub max_context_len: usize,
    pub kv_dtype: KvDType,
    pub repack_soa: bool,
    #[serde(default)]
    pub ssd_offload: SsdOffloadConfig,
}

#[derive(Debug, Clone, Copy, Serialize, Deserialize, PartialEq, Eq)]
#[serde(rename_all = "lowercase")]
pub enum ModelLoadState {
    Unloaded,
    Loading,
    Loaded,
    Sleeping,
}

struct ModelSlot {
    spec: CatalogModel,
    state: ModelLoadState,
    failed: bool,
    engine: Option<Arc<Engine>>,
}

pub struct ServerState {
    pub dev: UmaDevice,
    slots: Mutex<BTreeMap<String, ModelSlot>>,
    load_lock: AsyncMutex<()>,
    fixed_model: bool,
}

impl ServerState {
    pub fn new(dev: UmaDevice, catalog: Vec<CatalogModel>) -> Self {
        let mut slots = BTreeMap::new();
        for spec in catalog {
            slots.insert(
                spec.id.clone(),
                ModelSlot {
                    spec,
                    state: ModelLoadState::Unloaded,
                    failed: false,
                    engine: None,
                },
            );
        }
        Self {
            dev,
            slots: Mutex::new(slots),
            load_lock: AsyncMutex::new(()),
            fixed_model: false,
        }
    }

    pub fn with_loaded_engine(
        dev: UmaDevice,
        id: impl Into<String>,
        path: PathBuf,
        engine: Arc<Engine>,
    ) -> Self {
        let id = id.into();
        let mut slots = BTreeMap::new();
        slots.insert(
            id.clone(),
            ModelSlot {
                spec: CatalogModel {
                    id,
                    path,
                    max_context_len: engine.max_context_len(),
                    kv_dtype: KvDType::Q8_0,
                    repack_soa: true,
                    ssd_offload: SsdOffloadConfig::default(),
                },
                state: ModelLoadState::Loaded,
                failed: false,
                engine: Some(engine),
            },
        );
        Self {
            dev,
            slots: Mutex::new(slots),
            load_lock: AsyncMutex::new(()),
            fixed_model: false,
        }
    }

    /// Keep the distributed engine resident for the lifetime of its workers.
    pub fn with_fixed_engine(dev: UmaDevice, spec: CatalogModel, engine: Arc<Engine>) -> Self {
        Self {
            dev,
            slots: Mutex::new(BTreeMap::from([(
                spec.id.clone(),
                ModelSlot {
                    spec,
                    state: ModelLoadState::Loaded,
                    failed: false,
                    engine: Some(engine),
                },
            )])),
            load_lock: AsyncMutex::new(()),
            fixed_model: true,
        }
    }

    pub async fn load_model(&self, id: &str) -> Result<()> {
        let _guard = self.load_lock.lock().await;
        let spec = {
            let mut slots = self
                .slots
                .lock()
                .unwrap_or_else(std::sync::PoisonError::into_inner);
            let slot = slots.get_mut(id).context("unknown model")?;
            if slot.state == ModelLoadState::Loaded && slot.engine.is_some() {
                return Ok(());
            }
            slot.state = ModelLoadState::Loading;
            slot.failed = false;
            slot.spec.clone()
        };

        let dev = self.dev.clone();
        let res = tokio::task::spawn_blocking(move || {
            Engine::load(
                dev,
                &spec.path,
                EngineConfig {
                    load_options: LoadOptions {
                        repack_soa: spec.repack_soa,
                        use_cache: true,
                        ssd_offload: spec.ssd_offload,
                    },
                    max_context_len: spec.max_context_len,
                    kv_dtype: spec.kv_dtype,
                    max_batch: 64,
                },
            )
        })
        .await?;

        let mut slots = self
            .slots
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        let slot = slots.get_mut(id).context("unknown model")?;
        match res {
            Ok(engine) => {
                slot.engine = Some(Arc::new(engine));
                slot.state = ModelLoadState::Loaded;
                slot.failed = false;
                Ok(())
            }
            Err(err) => {
                slot.engine = None;
                slot.state = ModelLoadState::Unloaded;
                slot.failed = true;
                Err(err.into())
            }
        }
    }

    pub fn unload_model(&self, id: &str) -> Result<()> {
        anyhow::ensure!(
            !self.fixed_model,
            "restart all ranks to unload the distributed model"
        );
        let mut slots = self
            .slots
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        let slot = slots.get_mut(id).context("unknown model")?;
        slot.engine = None;
        slot.state = ModelLoadState::Unloaded;
        slot.failed = false;
        Ok(())
    }

    fn resolve_engine(
        &self,
        model: Option<&str>,
    ) -> std::result::Result<(String, Arc<Engine>), (StatusCode, Json<Value>)> {
        let slots = self
            .slots
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        if let Some(id) = model
            && let Some(slot) = slots.get(id)
            && let Some(ref eng) = slot.engine
        {
            return Ok((id.to_owned(), eng.clone()));
        }
        // Fallback to first loaded model if caller omitted or sent alias.
        for (id, slot) in slots.iter() {
            if let Some(ref eng) = slot.engine {
                return Ok((id.clone(), eng.clone()));
            }
        }
        Err((
            StatusCode::SERVICE_UNAVAILABLE,
            Json(
                json!({"error": {"message": "no model is currently loaded", "type": "server_error"}}),
            ),
        ))
    }
}

pub fn build_router(state: Arc<ServerState>) -> Router {
    Router::new()
        .route("/health", get(health))
        .route("/models", get(list_models))
        .route("/v1/models", get(list_models))
        .route("/models/load", post(load_model_handler))
        .route("/models/unload", post(unload_model_handler))
        .route("/v1/chat/completions", post(chat_completions))
        .route("/v1/completions", post(openai_completions))
        .route("/v1/embeddings", post(embeddings))
        .route("/completion", post(llama_completion))
        .with_state(state)
}

pub async fn serve(state: Arc<ServerState>, bind_addr: &str) -> Result<()> {
    let listener = tokio::net::TcpListener::bind(bind_addr).await?;
    tracing::info!("dubu-server listening on http://{bind_addr}");
    axum::serve(listener, build_router(state)).await?;
    Ok(())
}

async fn health() -> Json<Value> {
    Json(json!({"status": "ok"}))
}

async fn list_models(State(state): State<Arc<ServerState>>) -> Json<Value> {
    let slots = state
        .slots
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner);
    let data: Vec<Value> = slots
        .values()
        .map(|s| {
            json!({
                "id": s.spec.id,
                "object": "model",
                "max_model_len": s.spec.max_context_len,
                "context_length": s.spec.max_context_len,
                "status": {
                    "value": s.state,
                    "failed": s.failed,
                }
            })
        })
        .collect();
    Json(json!({
        "object": "list",
        "data": data,
    }))
}

#[derive(Deserialize)]
struct ModelControlReq {
    model: String,
}

async fn load_model_handler(
    State(state): State<Arc<ServerState>>,
    Json(req): Json<ModelControlReq>,
) -> Response {
    match state.load_model(&req.model).await {
        Ok(()) => (StatusCode::OK, Json(json!({"success": true}))).into_response(),
        Err(err) => (
            StatusCode::BAD_REQUEST,
            Json(json!({"success": false, "error": err.to_string()})),
        )
            .into_response(),
    }
}

async fn unload_model_handler(
    State(state): State<Arc<ServerState>>,
    Json(req): Json<ModelControlReq>,
) -> Response {
    match state.unload_model(&req.model) {
        Ok(()) => (StatusCode::OK, Json(json!({"success": true}))).into_response(),
        Err(err) => (
            StatusCode::BAD_REQUEST,
            Json(json!({"success": false, "error": err.to_string()})),
        )
            .into_response(),
    }
}

#[derive(Deserialize)]
struct ChatCompletionReq {
    model: Option<String>,
    messages: Vec<ChatMessage>,
    #[serde(default)]
    max_tokens: Option<usize>,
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
}

async fn chat_completions(
    State(state): State<Arc<ServerState>>,
    Json(req): Json<ChatCompletionReq>,
) -> Response {
    let (model_id, engine) = match state.resolve_engine(req.model.as_deref()) {
        Ok(v) => v,
        Err(e) => return e.into_response(),
    };
    let prompt = engine.format_chat(&req.messages);
    let params = GenerateParams {
        max_tokens: req.max_tokens.unwrap_or(256),
        temperature: req.temperature.unwrap_or(0.0),
        top_k: req.top_k.unwrap_or(40),
        top_p: req.top_p.unwrap_or(0.95),
        seed: req.seed.unwrap_or(42),
        ..GenerateParams::default()
    };

    if req.stream {
        return stream_chat_sse(engine, model_id, prompt, params).into_response();
    }

    let max_tokens = params.max_tokens;
    let res = tokio::task::spawn_blocking(move || engine.generate_text(&prompt, &params)).await;
    match res {
        Ok(Ok((text, _ids, stats))) => {
            let now = epoch_secs();
            let finish_reason = if stats.generated_tokens >= max_tokens {
                "length"
            } else {
                "stop"
            };
            Json(json!({
                "id": format!("chatcmpl-dubu-{now}"),
                "object": "chat.completion",
                "created": now,
                "model": model_id,
                "choices": [{
                    "index": 0,
                    "message": {
                        "role": "assistant",
                        "content": text,
                    },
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
        Ok(Err(e)) => (
            StatusCode::INTERNAL_SERVER_ERROR,
            Json(json!({"error": e.to_string()})),
        )
            .into_response(),
        Err(e) => (
            StatusCode::INTERNAL_SERVER_ERROR,
            Json(json!({"error": e.to_string()})),
        )
            .into_response(),
    }
}

fn stream_chat_sse(
    engine: Arc<Engine>,
    model_id: String,
    prompt: String,
    params: GenerateParams,
) -> impl IntoResponse {
    let (tx, mut rx) = mpsc::unbounded_channel::<TokenEvent>();
    let (stats_tx, stats_rx) = tokio::sync::oneshot::channel();
    let (ev_tx, ev_rx) = mpsc::channel::<std::result::Result<Event, Infallible>>(64);
    let cancel = Arc::new(std::sync::atomic::AtomicBool::new(false));
    let cancel_worker = Arc::clone(&cancel);
    let now = epoch_secs();
    let req_id = format!("chatcmpl-dubu-{now}");
    let max_tokens = params.max_tokens;

    tokio::task::spawn_blocking(move || {
        let ids = engine
            .tokenizer
            .encode(&prompt, engine.tokenizer.add_bos_token);
        if let Ok((_, stats)) =
            engine.generate_tokens_cancellable(&ids, &params, Some(tx), Some(cancel_worker))
        {
            let _ = stats_tx.send(stats);
        }
    });

    tokio::spawn(async move {
        loop {
            tokio::select! {
                _ = ev_tx.closed() => {
                    cancel.store(true, std::sync::atomic::Ordering::Relaxed);
                    return;
                }
                maybe = rx.recv() => {
                    let Some(ev) = maybe else {
                        break;
                    };
                    let chunk = json!({
                        "id": req_id,
                        "object": "chat.completion.chunk",
                        "created": now,
                        "model": model_id,
                        "choices": [{
                            "index": 0,
                            "delta": {"content": ev.text},
                            "finish_reason": Value::Null,
                        }]
                    });
                    if ev_tx
                        .send(Ok(Event::default().data(chunk.to_string())))
                        .await
                        .is_err()
                    {
                        cancel.store(true, std::sync::atomic::Ordering::Relaxed);
                        return;
                    }
                    if ev.finished {
                        break;
                    }
                }
            }
        }
        let final_chunk = match stats_rx.await {
            Ok(stats) => {
                let finish_reason = if stats.generated_tokens >= max_tokens {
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
            Err(_) => json!({
                "id": req_id,
                "object": "chat.completion.chunk",
                "created": now,
                "model": model_id,
                "choices": [{
                    "index": 0,
                    "delta": {},
                    "finish_reason": "stop",
                }]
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
struct CompletionReq {
    model: Option<String>,
    prompt: String,
    #[serde(default)]
    max_tokens: Option<usize>,
    #[serde(default)]
    temperature: Option<f32>,
    #[serde(default)]
    seed: Option<u64>,
}

async fn openai_completions(
    State(state): State<Arc<ServerState>>,
    Json(req): Json<CompletionReq>,
) -> Response {
    let (model_id, engine) = match state.resolve_engine(req.model.as_deref()) {
        Ok(v) => v,
        Err(e) => return e.into_response(),
    };
    let params = GenerateParams {
        max_tokens: req.max_tokens.unwrap_or(128),
        temperature: req.temperature.unwrap_or(0.0),
        seed: req.seed.unwrap_or(42),
        ..GenerateParams::default()
    };
    let res = tokio::task::spawn_blocking(move || engine.generate_text(&req.prompt, &params)).await;
    match res {
        Ok(Ok((text, _ids, stats))) => {
            let now = epoch_secs();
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
                },
            }))
            .into_response()
        }
        Ok(Err(e)) => (
            StatusCode::INTERNAL_SERVER_ERROR,
            Json(json!({"error": e.to_string()})),
        )
            .into_response(),
        Err(e) => (
            StatusCode::INTERNAL_SERVER_ERROR,
            Json(json!({"error": e.to_string()})),
        )
            .into_response(),
    }
}

#[derive(Deserialize)]
struct LlamaCompletionReq {
    model: Option<String>,
    prompt: String,
    #[serde(default)]
    n_predict: Option<usize>,
    #[serde(default)]
    temperature: Option<f32>,
    #[serde(default)]
    seed: Option<u64>,
    #[serde(default)]
    return_tokens: bool,
}

/// llama.cpp `/completion` parity endpoint (supports `return_tokens: true` for greedy parity checks).
async fn llama_completion(
    State(state): State<Arc<ServerState>>,
    Json(req): Json<LlamaCompletionReq>,
) -> Response {
    let (_model_id, engine) = match state.resolve_engine(req.model.as_deref()) {
        Ok(v) => v,
        Err(e) => return e.into_response(),
    };
    let params = GenerateParams {
        max_tokens: req.n_predict.unwrap_or(128),
        temperature: req.temperature.unwrap_or(0.0),
        seed: req.seed.unwrap_or(42),
        ..GenerateParams::default()
    };
    let res = tokio::task::spawn_blocking(move || engine.generate_text(&req.prompt, &params)).await;
    match res {
        Ok(Ok((text, ids, stats))) => {
            let mut body = json!({
                "content": text,
                "stop": true,
                "tokens_predicted": stats.generated_tokens,
                "tokens_evaluated": stats.prompt_tokens,
                "timings": {
                    "predicted_per_second": stats.decode_tok_s,
                    "prompt_per_second": stats.prefill_tok_s,
                }
            });
            if req.return_tokens {
                body["tokens"] = json!(ids);
            }
            Json(body).into_response()
        }
        Ok(Err(e)) => (
            StatusCode::INTERNAL_SERVER_ERROR,
            Json(json!({"error": e.to_string()})),
        )
            .into_response(),
        Err(e) => (
            StatusCode::INTERNAL_SERVER_ERROR,
            Json(json!({"error": e.to_string()})),
        )
            .into_response(),
    }
}

#[derive(Deserialize)]
struct EmbeddingReq {
    model: Option<String>,
    input: Value,
}

async fn embeddings(
    State(state): State<Arc<ServerState>>,
    Json(req): Json<EmbeddingReq>,
) -> Response {
    let (model_id, engine) = match state.resolve_engine(req.model.as_deref()) {
        Ok(v) => v,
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

    let res = tokio::task::spawn_blocking(move || -> anyhow::Result<Vec<Vec<f32>>> {
        let mut out = Vec::with_capacity(texts.len());
        for t in &texts {
            out.push(engine.embed(t)?);
        }
        Ok(out)
    })
    .await;

    match res {
        Ok(Ok(vecs)) => {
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
        Ok(Err(e)) => (
            StatusCode::INTERNAL_SERVER_ERROR,
            Json(json!({"error": e.to_string()})),
        )
            .into_response(),
        Err(e) => (
            StatusCode::INTERNAL_SERVER_ERROR,
            Json(json!({"error": e.to_string()})),
        )
            .into_response(),
    }
}

fn epoch_secs() -> u64 {
    SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map(|d| d.as_secs())
        .unwrap_or(0)
}

struct ReceiverStream<T>(mpsc::Receiver<T>);

impl<T> futures_core::Stream for ReceiverStream<T> {
    type Item = T;

    fn poll_next(
        mut self: std::pin::Pin<&mut Self>,
        cx: &mut std::task::Context<'_>,
    ) -> std::task::Poll<Option<Self::Item>> {
        self.0.poll_recv(cx)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use dubu_core::quantize_q4_k_row;
    use dubu_gguf::{GgmlType, GgufValue, GgufWriter};
    use dubu_kernels::BackendPreference;
    use tokio::io::{AsyncReadExt, AsyncWriteExt};
    use tokio::net::TcpStream;

    fn write_tiny_qwen3_gguf(path: &std::path::Path) {
        let hidden = 256usize;
        let inter = 512usize;
        let n_heads = 4usize;
        let n_kv_heads = 2usize;
        let head_dim = 64usize;
        let vocab = 32usize;

        let mk = |seed: f32, r: usize, c: usize| -> Vec<u8> {
            let mut out = Vec::new();
            for row in 0..r {
                let vals: Vec<f32> = (0..c)
                    .map(|col| ((row * c + col) as f32 * seed).sin() * 0.1)
                    .collect();
                out.extend_from_slice(&quantize_q4_k_row(&vals).unwrap());
            }
            out
        };
        let mv = |len: usize| -> Vec<u8> { bytemuck::cast_slice(&vec![1.0f32; len]).to_vec() };

        let emb = mk(0.02, vocab, hidden);
        let out_w = mk(0.03, vocab, hidden);
        let out_n = mv(hidden);
        let an = mv(hidden);
        let q = mk(0.011, n_heads * head_dim, hidden);
        let k = mk(0.012, n_kv_heads * head_dim, hidden);
        let v = mk(0.013, n_kv_heads * head_dim, hidden);
        let qn = mv(head_dim);
        let kn = mv(head_dim);
        let o = mk(0.014, hidden, n_heads * head_dim);
        let fnm = mv(hidden);
        let fg = mk(0.015, inter, hidden);
        let fu = mk(0.016, inter, hidden);
        let fd = mk(0.017, hidden, inter);

        let tokens: Vec<GgufValue> = (0..vocab)
            .map(|i| {
                if i == 0 {
                    GgufValue::String("<|im_start|>".into())
                } else if i == 1 {
                    GgufValue::String("<|im_end|>".into())
                } else {
                    GgufValue::String(format!("t{i}"))
                }
            })
            .collect();

        let mut w = GgufWriter::new();
        w.add_kv("general.architecture", GgufValue::String("qwen3".into()));
        w.add_kv("qwen3.block_count", GgufValue::U32(1));
        w.add_kv("qwen3.embedding_length", GgufValue::U32(hidden as u32));
        w.add_kv("qwen3.feed_forward_length", GgufValue::U32(inter as u32));
        w.add_kv("qwen3.attention.head_count", GgufValue::U32(n_heads as u32));
        w.add_kv(
            "qwen3.attention.head_count_kv",
            GgufValue::U32(n_kv_heads as u32),
        );
        w.add_kv(
            "qwen3.attention.key_length",
            GgufValue::U32(head_dim as u32),
        );
        w.add_kv("tokenizer.ggml.model", GgufValue::String("gpt2".into()));
        w.add_kv("tokenizer.ggml.tokens", GgufValue::Array(tokens));
        w.add_kv("tokenizer.ggml.eos_token_id", GgufValue::U32(1));

        w.add_tensor(
            "token_embd.weight",
            vec![hidden, vocab],
            GgmlType::Q4_K,
            &emb,
        );
        w.add_tensor("output.weight", vec![hidden, vocab], GgmlType::Q4_K, &out_w);
        w.add_tensor("output_norm.weight", vec![hidden], GgmlType::F32, &out_n);
        w.add_tensor("blk.0.attn_norm.weight", vec![hidden], GgmlType::F32, &an);
        w.add_tensor(
            "blk.0.attn_q.weight",
            vec![hidden, n_heads * head_dim],
            GgmlType::Q4_K,
            &q,
        );
        w.add_tensor(
            "blk.0.attn_k.weight",
            vec![hidden, n_kv_heads * head_dim],
            GgmlType::Q4_K,
            &k,
        );
        w.add_tensor(
            "blk.0.attn_v.weight",
            vec![hidden, n_kv_heads * head_dim],
            GgmlType::Q4_K,
            &v,
        );
        w.add_tensor(
            "blk.0.attn_q_norm.weight",
            vec![head_dim],
            GgmlType::F32,
            &qn,
        );
        w.add_tensor(
            "blk.0.attn_k_norm.weight",
            vec![head_dim],
            GgmlType::F32,
            &kn,
        );
        w.add_tensor(
            "blk.0.attn_output.weight",
            vec![n_heads * head_dim, hidden],
            GgmlType::Q4_K,
            &o,
        );
        w.add_tensor("blk.0.ffn_norm.weight", vec![hidden], GgmlType::F32, &fnm);
        w.add_tensor(
            "blk.0.ffn_gate.weight",
            vec![hidden, inter],
            GgmlType::Q4_K,
            &fg,
        );
        w.add_tensor(
            "blk.0.ffn_up.weight",
            vec![hidden, inter],
            GgmlType::Q4_K,
            &fu,
        );
        w.add_tensor(
            "blk.0.ffn_down.weight",
            vec![inter, hidden],
            GgmlType::Q4_K,
            &fd,
        );
        w.write_to(path).unwrap();
    }

    async fn http_req(
        addr: std::net::SocketAddr,
        method: &str,
        path: &str,
        body: Option<&str>,
    ) -> String {
        let mut stream = TcpStream::connect(addr).await.unwrap();
        let payload = body.unwrap_or("");
        let req = format!(
            "{method} {path} HTTP/1.1\r\nHost: {addr}\r\nContent-Type: application/json\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{payload}",
            payload.len()
        );
        stream.write_all(req.as_bytes()).await.unwrap();
        let mut resp = String::new();
        stream.read_to_string(&mut resp).await.unwrap();
        resp
    }

    #[tokio::test]
    async fn server_appliance_and_openai_endpoints_work() {
        let gguf_path = std::env::temp_dir().join("dubu_server_test_model.gguf");
        write_tiny_qwen3_gguf(&gguf_path);

        let dev = UmaDevice::init(BackendPreference::Auto).unwrap();
        let state = Arc::new(ServerState::new(
            dev,
            vec![CatalogModel {
                id: "test-qwen3".into(),
                path: gguf_path.clone(),
                max_context_len: 256,
                kv_dtype: KvDType::Q8_0,
                repack_soa: true,
                ssd_offload: SsdOffloadConfig::default(),
            }],
        ));

        let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
        let addr = listener.local_addr().unwrap();
        let router = build_router(state.clone());
        let srv = tokio::spawn(async move {
            axum::serve(listener, router).await.unwrap();
        });

        let health_resp = http_req(addr, "GET", "/health", None).await;
        assert!(health_resp.contains("200 OK") && health_resp.contains("\"ok\""));

        let models_before = http_req(addr, "GET", "/models", None).await;
        assert!(models_before.contains("unloaded"));

        let load_resp = http_req(
            addr,
            "POST",
            "/models/load",
            Some(r#"{"model":"test-qwen3"}"#),
        )
        .await;
        assert!(load_resp.contains("\"success\":true"));

        let models_after = http_req(addr, "GET", "/models", None).await;
        assert!(
            models_after.contains("loaded")
                && models_after.contains("\"max_model_len\":256")
                && models_after.contains("\"context_length\":256"),
            "models_after={models_after}"
        );

        let chat_resp = http_req(
            addr,
            "POST",
            "/v1/chat/completions",
            Some(r#"{"model":"test-qwen3","messages":[{"role":"user","content":"t2"}],"max_tokens":4,"temperature":0.0}"#),
        )
        .await;
        assert!(
            chat_resp.contains("chat.completion") && chat_resp.contains("\"cached_tokens\":"),
            "chat_resp={chat_resp}"
        );

        let sse_resp = http_req(
            addr,
            "POST",
            "/v1/chat/completions",
            Some(r#"{"model":"test-qwen3","messages":[{"role":"user","content":"t2"}],"max_tokens":3,"stream":true}"#),
        )
        .await;
        assert!(
            sse_resp.contains("data: [DONE]") && sse_resp.contains("\"cached_tokens\":"),
            "sse_resp={sse_resp}"
        );

        let comp_resp = http_req(
            addr,
            "POST",
            "/completion",
            Some(r#"{"prompt":"t2","n_predict":3,"temperature":0.0,"return_tokens":true}"#),
        )
        .await;
        assert!(comp_resp.contains("\"tokens\":"), "comp_resp={comp_resp}");

        let emb_resp = http_req(
            addr,
            "POST",
            "/v1/embeddings",
            Some(r#"{"model":"test-qwen3","input":"t2"}"#),
        )
        .await;
        assert!(emb_resp.contains("\"embedding\":"), "emb_resp={emb_resp}");

        let unload_resp = http_req(
            addr,
            "POST",
            "/models/unload",
            Some(r#"{"model":"test-qwen3"}"#),
        )
        .await;
        assert!(unload_resp.contains("\"success\":true"));

        srv.abort();
        let _ = std::fs::remove_file(&gguf_path);
        let _ = std::fs::remove_file(
            gguf_path.with_file_name("dubu_server_test_model.gguf.dubu-cache"),
        );
    }
}
