use axum::Json;
use axum::http::StatusCode;
use axum::response::{IntoResponse, Response};
use serde_json::json;

/// Structured HTTP error returned by the ComfyUI media gateway and job service.
#[derive(Debug, Clone, thiserror::Error)]
#[error("{code}: {message}")]
pub struct MediaError {
    pub status: StatusCode,
    pub code: &'static str,
    pub message: String,
}

impl MediaError {
    pub fn new(status: StatusCode, code: &'static str, message: impl Into<String>) -> Self {
        let msg = message.into();
        let message = if msg.is_empty() { code.to_owned() } else { msg };
        Self {
            status,
            code,
            message,
        }
    }

    pub fn bad_request(code: &'static str, message: impl Into<String>) -> Self {
        Self::new(StatusCode::BAD_REQUEST, code, message)
    }

    pub fn not_found(code: &'static str, message: impl Into<String>) -> Self {
        Self::new(StatusCode::NOT_FOUND, code, message)
    }

    pub fn conflict(code: &'static str, message: impl Into<String>) -> Self {
        Self::new(StatusCode::CONFLICT, code, message)
    }

    pub fn forbidden(code: &'static str, message: impl Into<String>) -> Self {
        Self::new(StatusCode::FORBIDDEN, code, message)
    }

    pub fn unavailable(code: &'static str, message: impl Into<String>) -> Self {
        Self::new(StatusCode::SERVICE_UNAVAILABLE, code, message)
    }

    pub fn bad_gateway(code: &'static str, message: impl Into<String>) -> Self {
        Self::new(StatusCode::BAD_GATEWAY, code, message)
    }
}

impl IntoResponse for MediaError {
    fn into_response(self) -> Response {
        let err_type = match self.status.as_u16() {
            400 | 404 | 409 | 422 => "invalid_request_error",
            401 => "authentication_error",
            403 => "permission_error",
            _ => "server_error",
        };
        (
            self.status,
            Json(json!({
                "error": {
                    "message": self.message,
                    "type": err_type,
                    "code": self.code,
                }
            })),
        )
            .into_response()
    }
}
