use std::net::SocketAddr;
use std::path::PathBuf;
use std::sync::Arc;
use std::sync::atomic::Ordering;

use crate::serving::{LoraDtype, LoraExecMode};
use anyhow::{Result, ensure};
#[cfg(feature = "media")]
use axum::body::Body;
#[cfg(feature = "media")]
use axum::extract::Request;
use axum::extract::{DefaultBodyLimit, Path, Query, State};
use axum::http::{HeaderMap, HeaderValue, StatusCode, header};
use axum::middleware;
use axum::response::{IntoResponse, Response};
use axum::routing::{delete, get, post};
use axum::{Json, Router};
use serde::Deserialize;
use serde_json::{Value, json};

use super::auth::{admin_auth_middleware, api_auth_middleware, is_loopback_host};
use super::compact::*;
use super::error::openai_error;
use super::handlers::*;
use super::metrics::{
    render_prometheus_text, request_observability_middleware, wants_json_metrics,
};
use super::state::*;
use super::supervisor::redacted_config_json;
use super::utility::{
    apply_template_handler, detokenize_handler, infill_handler, props_handler, slots_handler,
    tokenize_handler,
};

async fn root_info_handler() -> impl IntoResponse {
    let quant_codecs: Vec<Value> = dubu_core::core::builtin_quant_codecs()
        .all()
        .iter()
        .map(|c| {
            json!({
                "name": c.name,
                "bits_per_weight": c.bits_per_weight,
                "block_size": c.block_size,
                "tier": c.tier,
                "format_version": c.format_version,
                "media_compatible": c.media_compatible,
            })
        })
        .collect();
    (
        StatusCode::OK,
        [
            (
                header::X_CONTENT_TYPE_OPTIONS,
                HeaderValue::from_static("nosniff"),
            ),
            (
                header::REFERRER_POLICY,
                HeaderValue::from_static("no-referrer"),
            ),
            (header::X_FRAME_OPTIONS, HeaderValue::from_static("DENY")),
        ],
        Json(json!({
            "service": "dubu-server",
            "version": env!("CARGO_PKG_VERSION"),
            "status": "ok",
            "mode": "headless",
            "endpoints": [
                "/v1/openapi.json",
                "/v1/models",
                "/v1/chat/completions",
                "/v1/responses",
                "/v1/completions",
                "/v1/embeddings",
                "/v1/messages",
                "/v1/messages/count_tokens",
                "/v1/realtime",
                "/api/version",
                "/api/tags",
                "/api/ps",
                "/api/show",
                "/v1/media/models",
                "/v1/media/workflows",
                "/v1/media/comfyui/prompt",
                "/v1/media/jobs",
                "/healthz",
                "/readyz",
                "/metrics"
            ],
            "quant_codecs": quant_codecs,
            "webui": "Use `dubu-kimchi serve` for the unified WebUI (Agent, Media, Voice, 3D, Stack)."
        })),
    )
}

pub fn build_router(state: Arc<ServerState>) -> Router {
    routes(state, true)
}

pub(crate) fn routes(state: Arc<ServerState>, admin: bool) -> Router {
    let max_body = state.server_cfg.max_body_bytes.max(1024);

    let v1_routes = Router::new()
        .route("/v1/models", get(list_models))
        .route("/v1/models/{id}", get(get_model_handler))
        .route("/v1/chat/completions", post(chat_completions))
        .route("/v1/responses", post(crate::responses::responses_handler))
        .route("/v1/responses/compact", post(compact_context_handler))
        .route(
            "/v1/responses/{id}",
            get(crate::responses::get_response_handler)
                .delete(crate::responses::delete_response_handler),
        )
        .route(
            "/v1/responses/{id}/cancel",
            post(crate::responses::cancel_response_handler),
        )
        .route("/v1/completions", post(openai_completions))
        .route("/v1/embeddings", post(embeddings))
        .route("/v1/messages", post(crate::anthropic::messages))
        .route(
            "/v1/messages/count_tokens",
            post(crate::anthropic::count_tokens),
        )
        .route("/api/version", get(crate::ollama::ollama_version))
        .route("/api/tags", get(crate::ollama::ollama_tags))
        .route("/api/ps", get(crate::ollama::ollama_ps))
        .route("/api/show", post(crate::ollama::ollama_show))
        .route("/tokenize", post(tokenize_handler))
        .route("/v1/tokenize", post(tokenize_handler))
        .route("/detokenize", post(detokenize_handler))
        .route("/v1/detokenize", post(detokenize_handler))
        .route("/apply-template", post(apply_template_handler))
        .route("/infill", post(infill_handler));
    #[cfg(feature = "realtime")]
    let v1_routes = v1_routes.route("/v1/realtime", get(crate::realtime::realtime_ws_handler));
    #[cfg(feature = "media")]
    let v1_routes = v1_routes
        .route("/v1/images/generations", post(media_proxy_handler))
        .route("/v1/images/edits", post(media_proxy_handler))
        .route("/v1/3d/generations", post(media_proxy_handler))
        .route("/v1/videos/generations", post(media_proxy_handler))
        .route("/v1/audio/speech", post(media_proxy_handler))
        .route("/v1/audio/music", post(media_proxy_handler))
        .route("/v1/audio/transcriptions", post(media_proxy_handler))
        .route("/v1/audio/translations", post(media_proxy_handler))
        .route("/v1/audio/voices", get(media_proxy_handler))
        .route("/v1/media/models", get(media_proxy_handler))
        .route("/v1/media/workflows", get(media_proxy_handler))
        .route("/v1/media/comfyui/prompt", post(media_proxy_handler))
        .route(
            "/v1/media/jobs",
            get(media_proxy_handler).post(media_proxy_handler),
        )
        .route(
            "/v1/media/jobs/{id}",
            get(media_proxy_handler).delete(media_proxy_handler),
        )
        .route("/v1/media/jobs/{id}/artifact", get(media_proxy_handler))
        .route("/v1/media/health", get(media_proxy_handler))
        .route("/v1/media/loras", get(media_proxy_handler));
    let v1_routes = v1_routes.route_layer(middleware::from_fn_with_state(
        Arc::clone(&state),
        api_auth_middleware,
    ));

    let admin_routes = Router::new()
        .route("/admin/v1/status", get(admin_status_handler))
        .route("/admin/v1/config", get(admin_config_handler))
        .route("/admin/v1/models/{id}/load", post(admin_load_model_handler))
        .route(
            "/admin/v1/models/{id}/unload",
            post(admin_unload_model_handler),
        )
        .route(
            "/admin/v1/models/{id}/sleep",
            post(admin_sleep_model_handler),
        )
        .route("/admin/v1/models/{id}/wake", post(admin_wake_model_handler))
        .route(
            "/admin/v1/models/{id}/loras",
            get(admin_list_loras_handler).post(admin_load_lora_handler),
        )
        .route(
            "/admin/v1/models/{id}/loras/{name}",
            delete(admin_unload_lora_handler),
        )
        .route("/admin/v1/kv/compact", post(compact_context_handler))
        .route_layer(middleware::from_fn_with_state(
            Arc::clone(&state),
            admin_auth_middleware,
        ));

    let app = Router::new()
        .route("/", get(root_info_handler))
        .route("/healthz", get(healthz))
        .route("/readyz", get(readyz))
        .route("/metrics", get(metrics_handler))
        .route("/props", get(props_handler))
        .route("/slots", get(slots_handler))
        .route("/v1/openapi.json", get(crate::openapi::openapi_spec))
        .merge(v1_routes)
        .merge(if admin { admin_routes } else { Router::new() });
    app.layer(DefaultBodyLimit::max(max_body))
        .layer(middleware::from_fn_with_state(
            Arc::clone(&state),
            crate::cors::cors_middleware,
        ))
        .layer(middleware::from_fn_with_state(
            Arc::clone(&state),
            request_observability_middleware,
        ))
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
    ensure!(
        state.server_cfg.tls_cert.is_none() && state.server_cfg.tls_key.is_none(),
        "direct serving requires external TLS termination"
    );
    let host = bind_addr
        .parse::<SocketAddr>()
        .map(|sa| sa.ip().to_string())
        .unwrap_or_else(|_| bind_addr.split(':').next().unwrap_or("").to_owned());
    ensure!(
        is_loopback_host(&host) || state.api_key.is_some(),
        "refusing to bind non-loopback address '{bind_addr}' without server.api_key_file configured"
    );
    let listener = tokio::net::TcpListener::bind(bind_addr).await?;
    eprintln!("[dubu-server] listening on http://{bind_addr}");
    tracing::info!("dubu-server listening on http://{bind_addr}");
    let shutdown_state = Arc::clone(&state);
    let drain_state = Arc::clone(&state);
    let _idle_guard = crate::idle::sleep_idle_ttl_from_env()
        .map(|ttl| crate::idle::spawn_idle_reaper(Arc::clone(&state), ttl));
    axum::serve(
        listener,
        build_router(state).into_make_service_with_connect_info::<SocketAddr>(),
    )
    .with_graceful_shutdown(async move {
        shutdown_signal().await;
        tracing::info!("shutdown signal received; draining in-flight requests");
        drain_state.begin_drain();
    })
    .await?;
    shutdown_state
        .wait_for_drain(std::time::Duration::from_secs(30))
        .await;
    shutdown_state.shutdown_workers();
    Ok(())
}

pub(super) async fn healthz(State(state): State<Arc<ServerState>>) -> Response {
    if state.device_lost.load(Ordering::Relaxed) {
        return openai_error(
            StatusCode::SERVICE_UNAVAILABLE,
            "server_error",
            "gpu_device_lost",
            "GPU or transport device lost",
        );
    }
    (StatusCode::OK, Json(json!({ "status": "ok" }))).into_response()
}

pub(super) async fn readyz(State(state): State<Arc<ServerState>>) -> Response {
    if state.device_lost.load(Ordering::Relaxed) {
        return openai_error(
            StatusCode::SERVICE_UNAVAILABLE,
            "server_error",
            "gpu_device_lost",
            "GPU or transport device lost",
        );
    }
    if state.is_draining() {
        return openai_error(
            StatusCode::SERVICE_UNAVAILABLE,
            "server_busy",
            "server_draining",
            "server is draining for shutdown",
        );
    }
    if state.fixed_model && !state.has_any_ready_model() {
        return openai_error(
            StatusCode::SERVICE_UNAVAILABLE,
            "server_error",
            "model_not_ready",
            "no fixed model is currently loaded",
        );
    }
    if let Some(ref hook) = state.admission_hook
        && let crate::serving::AdmissionDecision::Denied { code, reason, .. } = hook()
    {
        return openai_error(StatusCode::SERVICE_UNAVAILABLE, "server_busy", code, reason);
    }
    (
        StatusCode::OK,
        Json(json!({
            "status": "ready",
            "router_mode": !state.fixed_model,
            "has_loaded_model": state.has_any_ready_model(),
        })),
    )
        .into_response()
}

#[derive(Deserialize, Default)]
pub(super) struct MetricsQuery {
    #[serde(default)]
    format: Option<String>,
}

pub(super) async fn metrics_handler(
    State(state): State<Arc<ServerState>>,
    headers: HeaderMap,
    Query(q): Query<MetricsQuery>,
) -> Response {
    let query_str = q.format.as_deref().map(|f| format!("format={f}"));
    if wants_json_metrics(&headers, query_str.as_deref()) {
        let models: Vec<Value> = {
            let slots = state
                .slots
                .lock()
                .unwrap_or_else(std::sync::PoisonError::into_inner);
            slots
                .values()
                .map(|s| {
                    let kv_used = s.engine.as_ref().map(|e| e.kv_used_blocks());
                    let kv_max = s.engine.as_ref().map(|e| e.kv_max_blocks());
                    let kv_usage_ratio = match (kv_used, kv_max) {
                        (Some(u), Some(m)) if m > 0 => Some(u as f64 / m as f64),
                        _ => None,
                    };
                    let mm = state.metrics_registry.model_entry(&s.spec.id);
                    let p_q = mm.prefix_queried_tokens.load(Ordering::Relaxed);
                    let p_h = mm.prefix_hit_tokens.load(Ordering::Relaxed);
                    let prefix_cache_hit_ratio = if p_q > 0 {
                        p_h as f64 / p_q as f64
                    } else {
                        0.0
                    };
                    json!({
                        "id": s.spec.id,
                        "state": s.state,
                        "kv_used_blocks": kv_used,
                        "kv_available_blocks": s.engine.as_ref().map(|e| e.kv_available_blocks()),
                        "kv_max_blocks": kv_max,
                        "kv_usage_ratio": kv_usage_ratio,
                        "prefix_cache_hit_ratio": prefix_cache_hit_ratio,
                        "kv_compaction_stats": s.engine.as_ref().map(|e| e.kv_compaction_stats()),
                        "kv_offload_stats": s.engine.as_ref().map(|e| e.kv_offload_stats()),
                        "topology": s.engine.as_ref().map(|e| e.topology_summary()),
                        "batcher": s.batcher.as_ref().map(|b| b.stats()),
                    })
                })
                .collect()
        };
        return Json(json!({
            "device_lost": state.device_lost.load(Ordering::Relaxed),
            "metrics": state.metrics_snapshot(),
            "concurrency": {
                "max_concurrent_requests": state.server_cfg.max_concurrent_requests,
                "available_request_slots": state.concurrency.available_permits(),
            },
            "models": models,
        }))
        .into_response();
    }
    let body = render_prometheus_text(&state);
    (
        StatusCode::OK,
        [(
            header::CONTENT_TYPE,
            HeaderValue::from_static("text/plain; version=0.0.4; charset=utf-8"),
        )],
        body,
    )
        .into_response()
}

pub(super) async fn list_models(
    State(state): State<Arc<ServerState>>,
    headers: axum::http::HeaderMap,
) -> Json<Value> {
    // Discovery must not wait for KV statistics while a worker is generating.
    if headers.get("x-dubu-discovery").is_some_and(|v| v == "1") {
        let unhealthy = state.device_lost.load(Ordering::Relaxed);
        let slots = state
            .slots
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        let data: Vec<_> = slots
            .values()
            .map(|s| {
                json!({
                    "id": s.spec.id, "object": "model",
                    "status": {"value": s.state, "failed": s.failed || unhealthy}
                })
            })
            .collect();
        return Json(json!({"object": "list", "data": data}));
    }
    Json(json!({
        "object": "list",
        "data": state.slot_status_json(),
    }))
}

pub(super) async fn get_model_handler(
    State(state): State<Arc<ServerState>>,
    Path(id): Path<String>,
) -> Response {
    match state
        .slot_status_json()
        .into_iter()
        .find(|v| v.get("id").and_then(Value::as_str) == Some(id.as_str()))
    {
        Some(model) => (StatusCode::OK, Json(model)).into_response(),
        None => openai_error(
            StatusCode::NOT_FOUND,
            "invalid_request_error",
            "model_not_found",
            format!("unknown model '{id}'"),
        ),
    }
}

pub(super) async fn admin_status_handler(State(state): State<Arc<ServerState>>) -> Json<Value> {
    let npu = &state.cached_npu;
    let admission = state.admission_hook.as_ref().map(|hook| match hook() {
        crate::serving::AdmissionDecision::Admitted {
            usable_bytes,
            headroom_bytes,
        } => json!({
            "allowed": true,
            "usable_bytes": usable_bytes,
            "headroom_bytes": headroom_bytes,
        }),
        crate::serving::AdmissionDecision::Denied {
            code,
            reason,
            retry_after_s,
        } => json!({
            "allowed": false,
            "code": code,
            "reason": reason,
            "retry_after_s": retry_after_s,
        }),
    });
    let g = state.dev.resource_graph();
    let topology = json!({
        "is_single_backing_uma": g.is_single_backing_uma(),
        "deduplicated_usable_volatile_bytes": g.deduplicated_usable_volatile_bytes(),
        "backing_groups": g.backing_groups.iter().map(|b| json!({
            "id": b.id.0,
            "name": b.name,
            "kind": b.kind,
            "physical_bytes": b.physical_bytes,
            "usable_bytes": b.usable_bytes(),
        })).collect::<Vec<_>>(),
        "alloc_domains": g.alloc_domains.iter().map(|d| json!({
            "id": d.id.0,
            "name": d.name,
            "backing": d.backing.0,
            "domain_cap_bytes": d.domain_cap_bytes,
        })).collect::<Vec<_>>(),
        "contention_groups": g.contention_groups.iter().map(|cg| json!({
            "id": cg.id.0,
            "name": cg.name,
            "kind": cg.kind,
            "agg_bw_bytes_per_sec": cg.agg_bw_bytes_per_sec,
        })).collect::<Vec<_>>(),
    });
    let (
        npu_gemm_ops,
        npu_concurrent_ops,
        npu_measured_gflops,
        npu_fallbacks,
        npu_shared_expert_ops,
        npu_overflow_ops,
        npu_weight_cache_bytes,
        npu_zero_copy_ops,
        npu_quant_ops,
        npu_fused_ffn_ops,
        npu_cpu_moe_ops,
        npu_pack_us,
        npu_handoff_us,
        npu_exec_us,
        npu_unpack_us,
    ) = {
        let slots = state
            .slots
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        let mut gemm_ops = 0u64;
        let mut conc_ops = 0u64;
        let mut max_gflops = 0.0f64;
        let mut fallbacks = 0u64;
        let mut shared_ops = 0u64;
        let mut overflow_ops = 0u64;
        let mut cache_bytes = 0u64;
        let mut zero_copy_ops = 0u64;
        let mut quant_ops = 0u64;
        let mut fused_ffn_ops = 0u64;
        let mut cpu_moe_ops = 0u64;
        let mut pack_us = 0u64;
        let mut handoff_us = 0u64;
        let mut exec_us = 0u64;
        let mut unpack_us = 0u64;
        for s in slots.values() {
            if let Some(ref eng) = s.engine {
                let st = eng.npu.stats();
                gemm_ops = gemm_ops.saturating_add(st.gemm_ops_offloaded);
                conc_ops = conc_ops.saturating_add(st.concurrent_branch_ops);
                if st.npu_measured_gflops > max_gflops {
                    max_gflops = st.npu_measured_gflops;
                }
                fallbacks = fallbacks.saturating_add(st.fallback_count);
                shared_ops = shared_ops.saturating_add(st.shared_expert_ops);
                overflow_ops = overflow_ops.saturating_add(st.overflow_layer_ops);
                cache_bytes = cache_bytes.saturating_add(eng.npu.weight_cache_used_bytes());
                zero_copy_ops = zero_copy_ops.saturating_add(st.zero_copy_ops);
                quant_ops = quant_ops.saturating_add(st.quant_ops);
                fused_ffn_ops = fused_ffn_ops.saturating_add(st.fused_ffn_ops);
                cpu_moe_ops = cpu_moe_ops.saturating_add(st.cpu_moe_ops);
                pack_us = pack_us.saturating_add(st.pack_us);
                handoff_us = handoff_us.saturating_add(st.handoff_us);
                exec_us = exec_us.saturating_add(st.exec_us);
                unpack_us = unpack_us.saturating_add(st.unpack_us);
            }
        }
        (
            gemm_ops,
            conc_ops,
            max_gflops,
            fallbacks,
            shared_ops,
            overflow_ops,
            cache_bytes,
            zero_copy_ops,
            quant_ops,
            fused_ffn_ops,
            cpu_moe_ops,
            pack_us,
            handoff_us,
            exec_us,
            unpack_us,
        )
    };
    #[cfg(feature = "media")]
    let media_enabled = state.media_service.is_some() || state.media_upstream.is_some();
    #[cfg(not(feature = "media"))]
    let media_enabled = false;
    Json(json!({
        "status": if state.device_lost.load(Ordering::Relaxed) { "error" } else { "ok" },
        "router_mode": !state.fixed_model,
        "topology": topology,
        "npu": {
            "available": npu.available,
            "vendor": npu.vendor,
            "backend": npu.backend,
            "device": npu.device_name,
            "arch": npu.arch_id,
            "estimated_tops": npu.estimated_tops,
            "gemm_ops_offloaded": npu_gemm_ops,
            "concurrent_branch_ops": npu_concurrent_ops,
            "measured_gflops": npu_measured_gflops,
            "fallback_count": npu_fallbacks,
            "shared_expert_ops": npu_shared_expert_ops,
            "overflow_layer_ops": npu_overflow_ops,
            "weight_cache_used_bytes": npu_weight_cache_bytes,
            "zero_copy_ops": npu_zero_copy_ops,
            "quant_ops": npu_quant_ops,
            "fused_ffn_ops": npu_fused_ffn_ops,
            "cpu_moe_ops": npu_cpu_moe_ops,
            "pack_us": npu_pack_us,
            "handoff_us": npu_handoff_us,
            "exec_us": npu_exec_us,
            "unpack_us": npu_unpack_us,
        },
        "stack": {
            "max_concurrent_requests": state.server_cfg.max_concurrent_requests,
            "available_request_slots": state.concurrency.available_permits(),
            "max_loaded_models": state.server_cfg.max_loaded_models,
            "default_max_batch": state.default_max_batch,
            "request_timeout_secs": state.server_cfg.request_timeout_secs,
        },
        "admission": admission,
        "coordination_file": state.coordination_file,
        "media_enabled": media_enabled,
        "metrics": state.metrics_snapshot(),
        "models": state.slot_status_json(),
    }))
}

pub(super) async fn admin_config_handler(State(state): State<Arc<ServerState>>) -> Json<Value> {
    Json(redacted_config_json(&state.dubu_cfg))
}

#[derive(Deserialize, Default)]
pub(super) struct AdminLoadReq {
    #[serde(default, rename = "async")]
    pub(super) async_load: bool,
}

pub(super) async fn admin_load_model_handler(
    State(state): State<Arc<ServerState>>,
    Path(id): Path<String>,
    body: Option<Json<AdminLoadReq>>,
) -> Response {
    let async_load = body.is_some_and(|b| b.async_load);
    match state.load_model_with_mode(&id, async_load).await {
        Ok(ModelLoadState::Loading) => (
            StatusCode::ACCEPTED,
            Json(json!({"success": true, "model": id, "status": "loading"})),
        )
            .into_response(),
        Ok(st) => (
            StatusCode::OK,
            Json(json!({"success": true, "model": id, "status": st})),
        )
            .into_response(),
        Err(err) => openai_error(
            StatusCode::BAD_REQUEST,
            "invalid_request_error",
            "model_load_failed",
            err.to_string(),
        ),
    }
}

pub(super) async fn admin_unload_model_handler(
    State(state): State<Arc<ServerState>>,
    Path(id): Path<String>,
) -> Response {
    match state.unload_model(&id) {
        Ok(()) => (
            StatusCode::OK,
            Json(json!({"success": true, "model": id, "status": "unloaded"})),
        )
            .into_response(),
        Err(err) => openai_error(
            StatusCode::BAD_REQUEST,
            "invalid_request_error",
            "model_unload_failed",
            err.to_string(),
        ),
    }
}

pub(super) async fn admin_sleep_model_handler(
    State(state): State<Arc<ServerState>>,
    Path(id): Path<String>,
) -> Response {
    match state.sleep_model(&id) {
        Ok(()) => (
            StatusCode::OK,
            Json(json!({"success": true, "model": id, "status": "sleeping"})),
        )
            .into_response(),
        Err(err) => openai_error(
            StatusCode::BAD_REQUEST,
            "invalid_request_error",
            "model_sleep_failed",
            err.to_string(),
        ),
    }
}

pub(super) async fn admin_wake_model_handler(
    State(state): State<Arc<ServerState>>,
    Path(id): Path<String>,
) -> Response {
    match state.wake_model(&id).await {
        Ok(st) => (
            StatusCode::OK,
            Json(json!({"success": true, "model": id, "status": st})),
        )
            .into_response(),
        Err(err) => openai_error(
            StatusCode::BAD_REQUEST,
            "invalid_request_error",
            "model_wake_failed",
            err.to_string(),
        ),
    }
}

pub(super) async fn admin_list_loras_handler(
    State(state): State<Arc<ServerState>>,
    Path(id): Path<String>,
) -> Response {
    let (model_id, engine) = match state.resolve_engine(Some(&id)) {
        Ok(v) => v,
        Err(e) => return e.into_response(),
    };
    Json(json!({
        "object": "list",
        "model": model_id,
        "data": engine.list_loras(),
    }))
    .into_response()
}

#[derive(Deserialize)]
pub(super) struct AdminLoadLoraReq {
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

pub(super) async fn admin_load_lora_handler(
    State(state): State<Arc<ServerState>>,
    Path(id): Path<String>,
    Json(req): Json<AdminLoadLoraReq>,
) -> Response {
    let (model_id, engine) = match state.resolve_engine(Some(&id)) {
        Ok(v) => v,
        Err(e) => return e.into_response(),
    };
    let mode: LoraExecMode = match req.mode.as_deref() {
        Some(s) => match s.parse() {
            Ok(m) => m,
            Err(e) => {
                return openai_error(
                    StatusCode::BAD_REQUEST,
                    "invalid_request_error",
                    "invalid_lora_mode",
                    e.to_string(),
                );
            }
        },
        None => LoraExecMode::Auto,
    };
    let dtype: Option<LoraDtype> = match req.dtype.as_deref() {
        Some(s) => match s.parse() {
            Ok(d) => Some(d),
            Err(e) => {
                return openai_error(
                    StatusCode::BAD_REQUEST,
                    "invalid_request_error",
                    "invalid_lora_dtype",
                    e.to_string(),
                );
            }
        },
        None => None,
    };
    if !req.scale.is_finite() {
        return openai_error(
            StatusCode::BAD_REQUEST,
            "invalid_request_error",
            "invalid_lora_scale",
            "lora scale must be finite",
        );
    }
    let path = PathBuf::from(&req.path);
    let name = req.name;
    let scale = req.scale;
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
        Ok(Err(e)) => openai_error(
            StatusCode::BAD_REQUEST,
            "invalid_request_error",
            "lora_load_failed",
            e.to_string(),
        ),
        Err(e) => openai_error(
            StatusCode::INTERNAL_SERVER_ERROR,
            "server_error",
            "lora_load_panic",
            e.to_string(),
        ),
    }
}

pub(super) async fn admin_unload_lora_handler(
    State(state): State<Arc<ServerState>>,
    Path((id, name)): Path<(String, String)>,
) -> Response {
    let (_model_id, engine) = match state.resolve_engine(Some(&id)) {
        Ok(v) => v,
        Err(e) => return e.into_response(),
    };
    match engine.unload_lora_runtime(&name) {
        Ok(removed) => (
            StatusCode::OK,
            Json(json!({"success": true, "model": id, "name": name, "removed": removed})),
        )
            .into_response(),
        Err(e) => openai_error(
            StatusCode::BAD_REQUEST,
            "invalid_request_error",
            "lora_unload_failed",
            e.to_string(),
        ),
    }
}

#[cfg(feature = "media")]
pub(super) async fn media_proxy_handler(
    State(state): State<Arc<ServerState>>,
    mut req: Request<Body>,
) -> Response {
    if let Some(ref service) = state.media_service {
        if let Some(stripped) = req.uri().path().strip_suffix("/content") {
            let rewritten = format!("{stripped}/artifact");
            if let Ok(uri) = rewritten.parse() {
                *req.uri_mut() = uri;
            }
        }
        return crate::media::router::handle_with_state(service, None, req).await;
    }
    if let Some(ref upstream) = state.media_upstream {
        let path_q = req
            .uri()
            .path_and_query()
            .map(|pq| pq.as_str())
            .unwrap_or("/");
        let url = format!("{}{}", upstream.origin.trim_end_matches('/'), path_q);
        let method = req.method().clone();
        let mut outgoing = state.http_client.request(method, url);
        if let Some(ct) = req.headers().get(axum::http::header::CONTENT_TYPE) {
            outgoing = outgoing.header(reqwest::header::CONTENT_TYPE, ct.clone());
        }
        if let Some(ref bearer) = upstream.bearer {
            outgoing = outgoing.bearer_auth(bearer);
        }
        let body_bytes =
            match axum::body::to_bytes(req.into_body(), state.server_cfg.max_body_bytes).await {
                Ok(b) => b,
                Err(_) => {
                    return openai_error(
                        StatusCode::BAD_REQUEST,
                        "invalid_request_error",
                        "invalid_body_size",
                        "request body exceeds limit",
                    );
                }
            };
        if !body_bytes.is_empty() {
            outgoing = outgoing.body(body_bytes);
        }
        return match outgoing.send().await {
            Ok(resp) => {
                let status =
                    StatusCode::from_u16(resp.status().as_u16()).unwrap_or(StatusCode::BAD_GATEWAY);
                let ct = resp.headers().get(reqwest::header::CONTENT_TYPE).cloned();
                let mut builder = Response::builder().status(status);
                if let Some(ct_val) = ct {
                    builder = builder.header(axum::http::header::CONTENT_TYPE, ct_val);
                }
                builder
                    .body(Body::from_stream(resp.bytes_stream()))
                    .unwrap_or_else(|_| StatusCode::INTERNAL_SERVER_ERROR.into_response())
            }
            Err(err) => openai_error(
                StatusCode::BAD_GATEWAY,
                "server_error",
                "media_upstream_error",
                err.to_string(),
            ),
        };
    }
    openai_error(
        StatusCode::SERVICE_UNAVAILABLE,
        "server_error",
        "media_disabled",
        "media gateway is not enabled on this server",
    )
}
