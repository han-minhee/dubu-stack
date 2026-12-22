use axum::Json;
use axum::http::StatusCode;
use axum::response::{IntoResponse, Response};
use serde_json::json;

/// Standard OpenAI-compatible JSON error envelope:
/// `{"error": {"message": ..., "type": ..., "code": ...}}`.
pub fn openai_error(
    status: StatusCode,
    err_type: &str,
    code: &str,
    message: impl Into<String>,
) -> Response {
    (
        status,
        Json(json!({
            "error": {
                "message": message.into(),
                "type": err_type,
                "code": code,
            }
        })),
    )
        .into_response()
}

/// Anthropic-compatible JSON error envelope for `/v1/messages`:
/// `{"type": "error", "error": {"type": ..., "message": ...}}`.
pub fn anthropic_error(status: StatusCode, err_type: &str, message: impl Into<String>) -> Response {
    (
        status,
        Json(json!({
            "type": "error",
            "error": {
                "type": err_type,
                "message": message.into(),
            }
        })),
    )
        .into_response()
}
