use anyhow::{Context, Result};
use axum::extract::{DefaultBodyLimit, Query, State};
use axum::http::StatusCode;
use axum::http::header::RETRY_AFTER;
use axum::response::sse::{Event, KeepAlive, Sse};
use axum::response::{IntoResponse, Response};
use axum::routing::{get, post};
use axum::{Json, Router};
pub use dubu_core::{
    NpuCapability, NpuMode, NpuOffloadConfig, ServerStackConfig, SsdOffloadConfig, SsdOffloadMode,
    StackConfig, UmaMemoryBudget,
};
use dubu_engine::{
    ContinuousBatcher, Engine, EngineConfig, GenerateParams, GenerationStats, KvCompactionMode,
    KvCompactionParams, LoraDtype, LoraExecMode, TokenEvent,
};
use dubu_kernels::UmaDevice;
use dubu_kv::KvDType;
use dubu_models::LoadOptions;
use dubu_tokenizer::ChatMessage;
use serde::{Deserialize, Serialize};
use serde_json::{Value, json};
use std::collections::{BTreeMap, VecDeque};
use std::convert::Infallible;
use std::path::PathBuf;
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
use std::sync::{Arc, Mutex};
use std::time::{Duration, SystemTime, UNIX_EPOCH};
use tokio::sync::{Mutex as AsyncMutex, OwnedSemaphorePermit, Semaphore, mpsc};

#[allow(unused_imports)]
use super::compact::*;
#[allow(unused_imports)]
use super::handlers::*;
#[allow(unused_imports)]
use super::parsing::*;
#[allow(unused_imports)]
use super::state::*;
#[allow(unused_imports)]
use crate::*;

pub fn build_router(state: Arc<ServerState>) -> Router {
    let max_body = state.server_cfg.max_body_bytes.max(1024);
    Router::new()
        .route("/health", get(health))
        .route("/metrics", get(metrics_handler))
        .route("/v1/models", get(list_models))
        .route("/v1/models/load", post(load_model_handler))
        .route("/v1/models/unload", post(unload_model_handler))
        .route("/v1/loras", get(list_loras_handler))
        .route("/v1/loras/load", post(load_lora_handler))
        .route("/v1/loras/unload", post(unload_lora_handler))
        .route("/v1/chat/completions", post(chat_completions))
        .route("/v1/responses", post(responses::responses_handler))
        .route("/v1/responses/compact", post(compact_context_handler))
        .route("/v1/realtime", get(realtime::realtime_ws_handler))
        .route("/v1/completions", post(openai_completions))
        .route("/v1/embeddings", post(embeddings))
        .layer(DefaultBodyLimit::max(max_body))
        .with_state(state)
}

pub(super) async fn shutdown_signal() {
    let ctrl_c = async {
        let _ = tokio::signal::ctrl_c().await;
    };
    #[cfg(unix)]
    let terminate = async {
        if let Ok(mut sig) =
            tokio::signal::unix::signal(tokio::signal::unix::SignalKind::terminate())
        {
            sig.recv().await;
        } else {
            std::future::pending::<()>().await;
        }
    };
    #[cfg(not(unix))]
    let terminate = std::future::pending::<()>();
    tokio::select! {
        _ = ctrl_c => {}
        _ = terminate => {}
    }
}

pub async fn serve(state: Arc<ServerState>, bind_addr: &str) -> Result<()> {
    let listener = tokio::net::TcpListener::bind(bind_addr).await?;
    eprintln!("[dubu-server] listening on http://{bind_addr}");
    tracing::info!("dubu-server listening on http://{bind_addr}");
    let shutdown_state = Arc::clone(&state);
    axum::serve(listener, build_router(state))
        .with_graceful_shutdown(shutdown_signal())
        .await?;
    shutdown_state.shutdown_workers();
    Ok(())
}

pub(super) async fn health(State(state): State<Arc<ServerState>>) -> Response {
    if state.device_lost.load(Ordering::Relaxed) {
        return (
            StatusCode::SERVICE_UNAVAILABLE,
            Json(json!({"status": "error", "reason": "gpu_device_lost"})),
        )
            .into_response();
    }
    let npu = &state.cached_npu;
    (
        StatusCode::OK,
        Json(json!({
            "status": "ok",
            "npu": {
                "available": npu.available,
                "vendor": npu.vendor,
                "backend": npu.backend,
                "device": npu.device_name,
                "arch": npu.arch_id,
                "estimated_tops": npu.estimated_tops,
            },
            "stack": {
                "max_concurrent_requests": state.server_cfg.max_concurrent_requests,
                "available_request_slots": state.concurrency.available_permits(),
                "max_loaded_models": state.server_cfg.max_loaded_models,
                "default_max_batch": state.default_max_batch,
                "request_timeout_secs": state.server_cfg.request_timeout_secs,
            },
            "metrics": state.metrics_snapshot(),
        })),
    )
        .into_response()
}

pub(super) async fn metrics_handler(State(state): State<Arc<ServerState>>) -> Json<Value> {
    let models: Vec<Value> = {
        let slots = state
            .slots
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        slots
            .values()
            .map(|s| {
                json!({
                    "id": s.spec.id,
                    "state": s.state,
                    "kv_used_blocks": s.engine.as_ref().map(|e| e.kv_used_blocks()),
                    "kv_available_blocks": s.engine.as_ref().map(|e| e.kv_available_blocks()),
                    "kv_max_blocks": s.engine.as_ref().map(|e| e.kv_max_blocks()),
                    "kv_compaction_stats": s.engine.as_ref().map(|e| e.kv_compaction_stats()),
                    "batcher": s.batcher.as_ref().map(|b| b.stats()),
                })
            })
            .collect()
    };
    Json(json!({
        "device_lost": state.device_lost.load(Ordering::Relaxed),
        "metrics": state.metrics_snapshot(),
        "concurrency": {
            "max_concurrent_requests": state.server_cfg.max_concurrent_requests,
            "available_request_slots": state.concurrency.available_permits(),
        },
        "models": models,
    }))
}

pub(super) async fn list_models(State(state): State<Arc<ServerState>>) -> Json<Value> {
    let unhealthy = state.device_lost.load(Ordering::Relaxed);
    let slots = state
        .slots
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner);
    let data: Vec<Value> = slots
        .values()
        .map(|s| {
            let context = s
                .engine
                .as_ref()
                .map_or(s.spec.max_context_len, |engine| engine.max_context_len());
            json!({
                "id": s.spec.id,
                "object": "model",
                "role": s.spec.role,
                "max_model_len": context,
                "context_length": context,
                "supports_compaction": true,
                "kv_compaction_stats": s.engine.as_ref().and_then(|e| e.try_kv_compaction_stats()),
                "batcher": s.batcher.as_ref().map(|b| b.stats()),
                "status": {
                    "value": s.state,
                    "failed": s.failed || unhealthy,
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
pub(super) struct ModelControlReq {
    pub(super) model: String,
    #[serde(default, rename = "async")]
    pub(super) async_load: bool,
}

pub(super) async fn load_model_handler(
    State(state): State<Arc<ServerState>>,
    Json(req): Json<ModelControlReq>,
) -> Response {
    match state.load_model_with_mode(&req.model, req.async_load).await {
        Ok(ModelLoadState::Loading) => (
            StatusCode::OK,
            Json(json!({"success": true, "status": "loading"})),
        )
            .into_response(),
        Ok(_) => (StatusCode::OK, Json(json!({"success": true}))).into_response(),
        Err(err) => (
            StatusCode::BAD_REQUEST,
            Json(json!({"success": false, "error": err.to_string()})),
        )
            .into_response(),
    }
}

pub(super) async fn unload_model_handler(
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

#[derive(Deserialize, Default)]
pub(super) struct LoraListQuery {
    pub(super) model: Option<String>,
}

pub(super) async fn list_loras_handler(
    State(state): State<Arc<ServerState>>,
    Query(q): Query<LoraListQuery>,
) -> Response {
    let (model_id, engine) = match state.resolve_engine(q.model.as_deref()) {
        Ok(v) => v,
        Err(e) => return e.into_response(),
    };
    let data = engine.list_loras();
    Json(json!({
        "object": "list",
        "model": model_id,
        "data": data,
    }))
    .into_response()
}

#[derive(Deserialize)]
pub(super) struct LoadLoraReq {
    pub(super) model: Option<String>,
    pub(super) path: String,
    #[serde(default)]
    pub(super) name: Option<String>,
    #[serde(default = "default_lora_scale")]
    pub(super) scale: f32,
    #[serde(default)]
    pub(super) mode: Option<String>,
    #[serde(default)]
    pub(super) dtype: Option<String>,
}

pub(super) fn default_lora_scale() -> f32 {
    1.0
}

pub(super) async fn load_lora_handler(
    State(state): State<Arc<ServerState>>,
    Json(req): Json<LoadLoraReq>,
) -> Response {
    let (model_id, engine) = match state.resolve_engine(req.model.as_deref()) {
        Ok(v) => v,
        Err(e) => return e.into_response(),
    };
    let mode: LoraExecMode = match req.mode.as_deref() {
        Some(s) => match s.parse() {
            Ok(m) => m,
            Err(e) => {
                return (
                    StatusCode::BAD_REQUEST,
                    Json(json!({"success": false, "error": e.to_string()})),
                )
                    .into_response();
            }
        },
        None => LoraExecMode::Auto,
    };
    let dtype: Option<LoraDtype> = match req.dtype.as_deref() {
        Some(s) => match s.parse() {
            Ok(d) => Some(d),
            Err(e) => {
                return (
                    StatusCode::BAD_REQUEST,
                    Json(json!({"success": false, "error": e.to_string()})),
                )
                    .into_response();
            }
        },
        None => None,
    };
    let path = PathBuf::from(&req.path);
    let name = req.name;
    let scale = req.scale;
    if !scale.is_finite() {
        return (
            StatusCode::BAD_REQUEST,
            Json(json!({"success": false, "error": "lora scale must be finite"})),
        )
            .into_response();
    }
    let res = tokio::task::spawn_blocking(move || {
        engine.load_lora_runtime(&path, name, scale, mode, dtype)
    })
    .await;
    match res {
        Ok(Ok(adapter_name)) => (
            StatusCode::OK,
            Json(json!({
                "success": true,
                "model": model_id,
                "name": adapter_name,
            })),
        )
            .into_response(),
        Ok(Err(e)) => (
            StatusCode::BAD_REQUEST,
            Json(json!({"success": false, "error": e.to_string()})),
        )
            .into_response(),
        Err(e) => (
            StatusCode::INTERNAL_SERVER_ERROR,
            Json(json!({"success": false, "error": e.to_string()})),
        )
            .into_response(),
    }
}

#[derive(Deserialize)]
pub(super) struct UnloadLoraReq {
    pub(super) model: Option<String>,
    pub(super) name: String,
}

pub(super) async fn unload_lora_handler(
    State(state): State<Arc<ServerState>>,
    Json(req): Json<UnloadLoraReq>,
) -> Response {
    let (_model_id, engine) = match state.resolve_engine(req.model.as_deref()) {
        Ok(v) => v,
        Err(e) => return e.into_response(),
    };
    match engine.unload_lora_runtime(&req.name) {
        Ok(removed) => (
            StatusCode::OK,
            Json(json!({"success": true, "removed": removed})),
        )
            .into_response(),
        Err(e) => (
            StatusCode::BAD_REQUEST,
            Json(json!({"success": false, "error": e.to_string()})),
        )
            .into_response(),
    }
}
