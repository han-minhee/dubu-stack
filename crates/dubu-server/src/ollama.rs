//! Lightweight read-only Ollama / OpenWebUI discovery endpoints.

use std::sync::Arc;

use axum::Json;
use axum::extract::State;
use axum::http::StatusCode;
use axum::response::{IntoResponse, Response};
use serde::Deserialize;
use serde_json::{Value, json};

use crate::error::ApiError;
use crate::state::ServerState;

/// `GET /api/version` — Ollama-compatible version discovery.
pub(super) async fn ollama_version() -> Json<Value> {
    Json(json!({
        "version": env!("CARGO_PKG_VERSION"),
    }))
}

fn rfc3339_from_unix(secs: u64) -> String {
    // Simple deterministic UTC timestamp without pulling in chrono/time.
    let days = secs / 86_400;
    let tod = secs % 86_400;
    let h = tod / 3_600;
    let m = (tod % 3_600) / 60;
    let s = tod % 60;
    let (y, mo, d) = civil_from_days(days as i64);
    format!("{y:04}-{mo:02}-{d:02}T{h:02}:{m:02}:{s:02}Z")
}

/// Howard Hinnant's civil-from-days algorithm (UTC, proleptic Gregorian).
fn civil_from_days(z: i64) -> (i64, u32, u32) {
    let z = z + 719_468;
    let era = z.div_euclid(146_097);
    let doe = z.rem_euclid(146_097) as u64;
    let yoe = (doe - doe / 1_460 + doe / 36_524 - doe / 146_096) / 365;
    let y = yoe as i64 + era * 400;
    let doy = doe - (365 * yoe + yoe / 4 - yoe / 100);
    let mp = (5 * doy + 2) / 153;
    let d = doy - (153 * mp + 2) / 5 + 1;
    let m = if mp < 10 { mp + 3 } else { mp - 9 };
    let y = if m <= 2 { y + 1 } else { y };
    (y, m as u32, d as u32)
}

/// `GET /api/tags` — Ollama / OpenWebUI read-only model catalog listing.
pub(super) async fn ollama_tags(State(state): State<Arc<ServerState>>) -> Json<Value> {
    let models: Vec<Value> = state
        .slot_status_json()
        .into_iter()
        .map(|entry| {
            let id = entry["id"].as_str().unwrap_or_default().to_owned();
            let created = entry["created"].as_u64().unwrap_or(0);
            let arch = entry["arch"].as_str().unwrap_or("dubu").to_owned();
            let quant = entry["quant"].as_str().unwrap_or("auto").to_owned();
            let kv_dtype = entry["kv_dtype"].as_str().unwrap_or("q8").to_owned();
            let ctx = entry["context_length"].as_u64().unwrap_or(0);
            json!({
                "name": id,
                "model": id,
                "modified_at": rfc3339_from_unix(created),
                "size": 0,
                "digest": "",
                "details": {
                    "parent_model": "",
                    "format": "dubu",
                    "family": arch,
                    "families": [arch],
                    "parameter_size": "",
                    "quantization_level": quant,
                    "kv_dtype": kv_dtype,
                    "context_length": ctx,
                }
            })
        })
        .collect();
    Json(json!({ "models": models }))
}

/// `GET /api/ps` — Ollama / OpenWebUI read-only listing of currently loaded models.
pub(super) async fn ollama_ps(State(state): State<Arc<ServerState>>) -> Json<Value> {
    let models: Vec<Value> = state
        .slot_status_json()
        .into_iter()
        .filter(|entry| entry["status"]["value"].as_str() == Some("loaded"))
        .map(|entry| {
            let id = entry["id"].as_str().unwrap_or_default().to_owned();
            let created = entry["created"].as_u64().unwrap_or(0);
            let arch = entry["arch"].as_str().unwrap_or("dubu").to_owned();
            let quant = entry["quant"].as_str().unwrap_or("auto").to_owned();
            let kv_dtype = entry["kv_dtype"].as_str().unwrap_or("q8").to_owned();
            let ctx = entry["context_length"].as_u64().unwrap_or(0);
            json!({
                "name": id,
                "model": id,
                "size": 0,
                "digest": "",
                "details": {
                    "parent_model": "",
                    "format": "dubu",
                    "family": arch,
                    "families": [arch],
                    "parameter_size": "",
                    "quantization_level": quant,
                    "kv_dtype": kv_dtype,
                    "context_length": ctx,
                },
                "expires_at": rfc3339_from_unix(created.saturating_add(86_400)),
                "size_vram": 0,
            })
        })
        .collect();
    Json(json!({ "models": models }))
}

#[derive(Debug, Deserialize)]
pub(super) struct OllamaShowReq {
    #[serde(default)]
    name: Option<String>,
    #[serde(default)]
    model: Option<String>,
}

/// `POST /api/show` — Ollama / OpenWebUI read-only model metadata inspection.
pub(super) async fn ollama_show(
    State(state): State<Arc<ServerState>>,
    Json(req): Json<OllamaShowReq>,
) -> Response {
    let target = req.model.or(req.name).unwrap_or_default();
    if target.trim().is_empty() {
        return ApiError::invalid_request("missing_model", "model or name is required")
            .into_response();
    }
    let Some(entry) = state
        .slot_status_json()
        .into_iter()
        .find(|v| v.get("id").and_then(Value::as_str) == Some(target.trim()))
    else {
        return ApiError::not_found("model_not_found", format!("unknown model '{target}'"))
            .into_response();
    };
    let arch = entry["arch"].as_str().unwrap_or("dubu");
    let quant = entry["quant"].as_str().unwrap_or("auto");
    let ctx = entry["context_length"].as_u64().unwrap_or(0);
    let caps = entry["capabilities"]
        .as_array()
        .cloned()
        .unwrap_or_default();
    (
        StatusCode::OK,
        Json(json!({
            "modelfile": format!("FROM {target}"),
            "parameters": format!("num_ctx {ctx}"),
            "template": "",
            "details": {
                "parent_model": "",
                "format": "dubu",
                "family": arch,
                "families": [arch],
                "parameter_size": "",
                "quantization_level": quant,
            },
            "model_info": {
                "general.architecture": arch,
                "dubu.context_length": ctx,
                "dubu.kv_dtype": entry["kv_dtype"],
                "dubu.role": entry["role"],
                "dubu.status": entry["status"],
            },
            "capabilities": caps,
        })),
    )
        .into_response()
}
