//! Self-describing OpenAPI 3.1 specification served at `GET /v1/openapi.json`.

use std::sync::OnceLock;

use axum::Json;
use serde_json::{Map, Value, json};

/// Return the live OpenAPI 3.1 specification covering all `dubu-server` routes.
pub(super) async fn openapi_spec() -> Json<Value> {
    static SPEC: OnceLock<Value> = OnceLock::new();
    Json(SPEC.get_or_init(build_openapi_spec).clone())
}

fn components() -> Value {
    json!({
        "securitySchemes": {
            "bearerAuth": {
                "type": "http",
                "scheme": "bearer",
                "description": "API key from server.api_key_file (or admin key for /admin/v1/*)."
            },
            "anthropicApiKey": {
                "type": "apiKey",
                "in": "header",
                "name": "x-api-key",
                "description": "Alternative API key header accepted on Anthropic Messages endpoints (/v1/messages*)."
            }
        },
        "schemas": {
            "OpenAIError": {
                "type": "object",
                "required": ["error"],
                "properties": {
                    "error": {
                        "type": "object",
                        "required": ["message", "type", "code"],
                        "properties": {
                            "message": { "type": "string" },
                            "type": { "type": "string" },
                            "code": { "type": "string" }
                        }
                    }
                }
            },
            "AnthropicError": {
                "type": "object",
                "required": ["type", "error"],
                "properties": {
                    "type": { "const": "error" },
                    "error": {
                        "type": "object",
                        "required": ["type", "message"],
                        "properties": {
                            "type": { "type": "string" },
                            "message": { "type": "string" }
                        }
                    }
                }
            },
            "ComfyQuantMeta": {
                "type": "object",
                "required": ["format"],
                "properties": {
                    "format": {
                        "type": "string",
                        "enum": ["int8_tensorwise", "float8_e4m3fn", "svdquant_w4a4"]
                    },
                    "convrot": { "type": "boolean" },
                    "convrot_groupsize": { "type": "integer", "enum": [16, 64, 256] },
                    "schema_version": { "type": "integer", "const": 1 },
                    "rank": { "type": "integer", "enum": [16, 32, 64] }
                }
            },
            "ModelCard": {
                "type": "object",
                "required": ["id", "object", "created", "owned_by", "role", "context_length", "capabilities", "status"],
                "properties": {
                    "id": { "type": "string" },
                    "object": { "const": "model" },
                    "created": { "type": "integer" },
                    "owned_by": { "type": "string" },
                    "role": { "type": "string", "enum": ["generation", "embedding", "live"] },
                    "arch": { "type": ["string", "null"] },
                    "quant": { "type": ["string", "null"] },
                    "kv_dtype": { "type": "string" },
                    "max_model_len": { "type": "integer" },
                    "context_length": { "type": "integer" },
                    "capabilities": { "type": "array", "items": { "type": "string" } },
                    "status": {
                        "type": "object",
                        "properties": {
                            "value": { "type": "string", "enum": ["unloaded", "loading", "loaded", "sleeping"] },
                            "failed": { "type": "boolean" }
                        }
                    }
                }
            },
            "ChatCompletionRequest": {
                "type": "object",
                "required": ["messages"],
                "properties": {
                    "model": { "type": "string" },
                    "messages": { "type": "array", "items": { "type": "object" } },
                    "max_tokens": { "type": "integer" },
                    "temperature": { "type": "number" },
                    "top_p": { "type": "number" },
                    "top_k": { "type": "integer" },
                    "seed": { "type": "integer" },
                    "stream": { "type": "boolean" },
                    "stream_options": {
                        "type": "object",
                        "properties": { "include_usage": { "type": "boolean" } }
                    },
                    "stop": { "oneOf": [{ "type": "string" }, { "type": "array", "items": { "type": "string" } }] },
                    "tools": { "type": "array", "items": { "type": "object" } },
                    "tool_choice": { "type": ["string", "object"] },
                    "parallel_tool_calls": { "type": "boolean" },
                    "response_format": { "type": "object" },
                    "reasoning_effort": { "type": "string", "enum": ["off", "none", "low", "medium", "high", "xhigh"] },
                    "reasoning_format": { "type": "string" },
                    "lora_adapter": { "type": "string" }
                }
            },
            "AnthropicMessageRequest": {
                "type": "object",
                "required": ["messages"],
                "properties": {
                    "model": { "type": "string" },
                    "max_tokens": { "type": "integer" },
                    "system": { "oneOf": [{ "type": "string" }, { "type": "array", "items": { "type": "object" } }] },
                    "messages": { "type": "array", "items": { "type": "object" } },
                    "temperature": { "type": "number" },
                    "top_p": { "type": "number" },
                    "top_k": { "type": "integer" },
                    "stop_sequences": { "type": "array", "items": { "type": "string" } },
                    "stream": { "type": "boolean" },
                    "tools": { "type": "array", "items": { "type": "object" } },
                    "tool_choice": { "type": "object" },
                    "thinking": {
                        "type": "object",
                        "properties": {
                            "type": { "type": "string", "enum": ["enabled", "disabled"] },
                            "budget_tokens": { "type": "integer" }
                        }
                    }
                }
            }
        }
    })
}

fn insert_route(paths: &mut Map<String, Value>, path: &str, item: Value) {
    paths.insert(path.to_owned(), item);
}

fn op(tag: &str, summary: &str, secured: bool, ok_code: &str, ok_desc: &str) -> Value {
    let mut v = json!({
        "tags": [tag],
        "summary": summary,
        "responses": {
            ok_code: { "description": ok_desc }
        }
    });
    if secured {
        v["security"] = json!([{ "bearerAuth": [] }]);
    }
    v
}

pub(crate) fn build_openapi_spec() -> Value {
    let mut paths = Map::new();

    // Ops & utility
    insert_route(
        &mut paths,
        "/",
        json!({ "get": op("ops", "Headless service info and endpoint index", false, "200", "Service info") }),
    );
    insert_route(
        &mut paths,
        "/healthz",
        json!({ "get": op("ops", "Liveness probe", false, "200", "Healthy") }),
    );
    insert_route(
        &mut paths,
        "/readyz",
        json!({ "get": op("ops", "Readiness probe", false, "200", "Ready") }),
    );
    insert_route(
        &mut paths,
        "/metrics",
        json!({ "get": op("ops", "Prometheus or JSON metrics", false, "200", "Metrics snapshot") }),
    );
    insert_route(
        &mut paths,
        "/v1/openapi.json",
        json!({ "get": op("ops", "OpenAPI 3.1 specification for all live routes", false, "200", "OpenAPI 3.1 JSON document") }),
    );
    insert_route(
        &mut paths,
        "/props",
        json!({ "get": op("utility", "Server capabilities and default generation settings", false, "200", "Server properties") }),
    );
    insert_route(
        &mut paths,
        "/slots",
        json!({ "get": op("utility", "Live batcher and concurrency slot status", false, "200", "Slot snapshot") }),
    );

    // OpenAI v1
    insert_route(
        &mut paths,
        "/v1/models",
        json!({ "get": op("openai", "List registered models with arch, quant, context_length, and capabilities", true, "200", "Model list") }),
    );
    insert_route(
        &mut paths,
        "/v1/models/{id}",
        json!({ "get": op("openai", "Get model metadata by id", true, "200", "Model card") }),
    );
    insert_route(
        &mut paths,
        "/v1/chat/completions",
        json!({
            "post": {
                "tags": ["openai"],
                "summary": "OpenAI Chat Completions (JSON or SSE, tools, json_schema, reasoning_content, cached_tokens, stream_options.include_usage)",
                "security": [{ "bearerAuth": [] }],
                "requestBody": { "required": true, "content": { "application/json": { "schema": { "$ref": "#/components/schemas/ChatCompletionRequest" } } } },
                "responses": { "200": { "description": "Completion or SSE stream" }, "400": { "description": "Invalid request" } }
            }
        }),
    );
    insert_route(
        &mut paths,
        "/v1/completions",
        json!({ "post": op("openai", "OpenAI Text Completions (with FIM suffix support)", true, "200", "Completion or SSE stream") }),
    );
    insert_route(
        &mut paths,
        "/v1/embeddings",
        json!({ "post": op("openai", "OpenAI Embeddings", true, "200", "Embeddings") }),
    );
    insert_route(
        &mut paths,
        "/v1/responses",
        json!({ "post": op("openai", "OpenAI Responses API", true, "200", "Response object or SSE stream") }),
    );
    insert_route(
        &mut paths,
        "/v1/responses/compact",
        json!({ "post": op("openai", "Compact cached KV context", true, "200", "Compaction report") }),
    );
    insert_route(
        &mut paths,
        "/v1/responses/{id}",
        json!({
            "get": op("openai", "Retrieve stored response", true, "200", "Stored response"),
            "delete": op("openai", "Delete stored response", true, "200", "Deleted")
        }),
    );
    insert_route(
        &mut paths,
        "/v1/responses/{id}/cancel",
        json!({ "post": op("openai", "Cancel in-flight response", true, "200", "Cancelled") }),
    );
    insert_route(
        &mut paths,
        "/v1/realtime",
        json!({ "get": op("openai", "OpenAI Realtime WebSocket", true, "101", "WebSocket upgrade") }),
    );

    // Anthropic Messages API
    insert_route(
        &mut paths,
        "/v1/messages",
        json!({
            "post": {
                "tags": ["anthropic"],
                "summary": "Anthropic Messages API (JSON or named SSE events, system, thinking, tool_use/tool_result)",
                "security": [{ "bearerAuth": [] }, { "anthropicApiKey": [] }],
                "requestBody": { "required": true, "content": { "application/json": { "schema": { "$ref": "#/components/schemas/AnthropicMessageRequest" } } } },
                "responses": { "200": { "description": "Anthropic message or SSE event stream" }, "400": { "description": "Invalid request" } }
            }
        }),
    );
    insert_route(
        &mut paths,
        "/v1/messages/count_tokens",
        json!({
            "post": {
                "tags": ["anthropic"],
                "summary": "Count prompt tokens for an Anthropic Messages request",
                "security": [{ "bearerAuth": [] }, { "anthropicApiKey": [] }],
                "responses": { "200": { "description": "Token count" } }
            }
        }),
    );

    // Ollama / OpenWebUI read-only discovery
    insert_route(
        &mut paths,
        "/api/version",
        json!({ "get": op("ollama", "Ollama-compatible version endpoint", true, "200", "Version object") }),
    );
    insert_route(
        &mut paths,
        "/api/tags",
        json!({ "get": op("ollama", "Ollama/OpenWebUI-compatible read-only model list", true, "200", "Model tags") }),
    );
    insert_route(
        &mut paths,
        "/api/ps",
        json!({ "get": op("ollama", "Ollama/OpenWebUI-compatible read-only loaded models list", true, "200", "Loaded models") }),
    );
    insert_route(
        &mut paths,
        "/api/show",
        json!({ "post": op("ollama", "Ollama/OpenWebUI-compatible read-only model details", true, "200", "Model details") }),
    );

    // Token / template utility
    insert_route(
        &mut paths,
        "/tokenize",
        json!({ "post": op("utility", "Tokenize text", true, "200", "Token IDs") }),
    );
    insert_route(
        &mut paths,
        "/v1/tokenize",
        json!({ "post": op("utility", "Tokenize text (v1 alias)", true, "200", "Token IDs") }),
    );
    insert_route(
        &mut paths,
        "/detokenize",
        json!({ "post": op("utility", "Detokenize token IDs", true, "200", "Decoded text") }),
    );
    insert_route(
        &mut paths,
        "/v1/detokenize",
        json!({ "post": op("utility", "Detokenize token IDs (v1 alias)", true, "200", "Decoded text") }),
    );
    insert_route(
        &mut paths,
        "/apply-template",
        json!({ "post": op("utility", "Render chat template for a model", true, "200", "Formatted prompt") }),
    );
    insert_route(
        &mut paths,
        "/infill",
        json!({ "post": op("utility", "Fill-in-the-middle code completion", true, "200", "Infill completion or SSE stream") }),
    );

    // ComfyUI / Media routes
    insert_route(
        &mut paths,
        "/v1/images/generations",
        json!({ "post": op("media", "Generate images", true, "200", "Generated images") }),
    );
    insert_route(
        &mut paths,
        "/v1/images/edits",
        json!({ "post": op("media", "Edit or reference-condition images", true, "200", "Edited images") }),
    );
    insert_route(
        &mut paths,
        "/v1/videos/generations",
        json!({ "post": op("media", "Submit async video generation job", true, "202", "Job accepted") }),
    );
    insert_route(
        &mut paths,
        "/v1/3d/generations",
        json!({ "post": op("media", "Generate 3D asset", true, "200", "3D generation result") }),
    );
    insert_route(
        &mut paths,
        "/v1/audio/speech",
        json!({ "post": op("media", "Text-to-speech synthesis", true, "200", "Audio stream") }),
    );
    insert_route(
        &mut paths,
        "/v1/audio/music",
        json!({ "post": op("media", "Music generation", true, "200", "Audio stream") }),
    );
    insert_route(
        &mut paths,
        "/v1/audio/transcriptions",
        json!({ "post": op("media", "Speech-to-text transcription", true, "200", "Transcript") }),
    );
    insert_route(
        &mut paths,
        "/v1/audio/translations",
        json!({ "post": op("media", "Speech-to-text translation", true, "200", "Translated transcript") }),
    );
    insert_route(
        &mut paths,
        "/v1/audio/voices",
        json!({ "get": op("media", "List available TTS voices", true, "200", "Voice catalog") }),
    );
    insert_route(
        &mut paths,
        "/v1/media/models",
        json!({ "get": op("media", "List media models with comfy_quant schema v1 metadata", true, "200", "Media models") }),
    );
    insert_route(
        &mut paths,
        "/v1/media/workflows",
        json!({ "get": op("media", "List ComfyUI workflow templates and comfy_quant schema v1 support", true, "200", "Media workflows") }),
    );
    insert_route(
        &mut paths,
        "/v1/media/comfyui/prompt",
        json!({ "post": op("media", "Submit raw ComfyUI workflow prompt through admission gate", true, "202", "Prompt queued") }),
    );
    insert_route(
        &mut paths,
        "/v1/media/loras",
        json!({ "get": op("media", "List staged media LoRAs", true, "200", "Media LoRAs") }),
    );
    insert_route(
        &mut paths,
        "/v1/media/health",
        json!({ "get": op("media", "Media backend health", true, "200", "Media health") }),
    );
    insert_route(
        &mut paths,
        "/v1/media/jobs",
        json!({
            "get": op("media", "List media jobs", true, "200", "Job list"),
            "post": op("media", "Submit media job", true, "202", "Job accepted")
        }),
    );
    insert_route(
        &mut paths,
        "/v1/media/jobs/{id}",
        json!({
            "get": op("media", "Get media job status", true, "200", "Job status"),
            "delete": op("media", "Cancel media job", true, "200", "Job cancelled")
        }),
    );
    insert_route(
        &mut paths,
        "/v1/media/jobs/{id}/artifact",
        json!({ "get": op("media", "Download media job artifact", true, "200", "Artifact bytes") }),
    );

    // Admin routes
    insert_route(
        &mut paths,
        "/admin/v1/status",
        json!({ "get": op("admin", "Admin status, topology, NPU, and model slots", true, "200", "Status") }),
    );
    insert_route(
        &mut paths,
        "/admin/v1/config",
        json!({ "get": op("admin", "Redacted effective server configuration", true, "200", "Redacted config") }),
    );
    insert_route(
        &mut paths,
        "/admin/v1/models/{id}/load",
        json!({ "post": op("admin", "Load model slot", true, "200", "Loaded") }),
    );
    insert_route(
        &mut paths,
        "/admin/v1/models/{id}/unload",
        json!({ "post": op("admin", "Unload model slot", true, "200", "Unloaded") }),
    );
    insert_route(
        &mut paths,
        "/admin/v1/models/{id}/sleep",
        json!({ "post": op("admin", "Sleep model slot", true, "200", "Sleeping") }),
    );
    insert_route(
        &mut paths,
        "/admin/v1/models/{id}/wake",
        json!({ "post": op("admin", "Wake sleeping model slot", true, "200", "Loaded") }),
    );
    insert_route(
        &mut paths,
        "/admin/v1/models/{id}/loras",
        json!({
            "get": op("admin", "List loaded LoRAs for a model", true, "200", "LoRA list"),
            "post": op("admin", "Load runtime LoRA adapter", true, "200", "LoRA loaded")
        }),
    );
    insert_route(
        &mut paths,
        "/admin/v1/models/{id}/loras/{name}",
        json!({ "delete": op("admin", "Unload runtime LoRA adapter", true, "200", "LoRA unloaded") }),
    );
    insert_route(
        &mut paths,
        "/admin/v1/kv/compact",
        json!({ "post": op("admin", "Run KV cache compaction", true, "200", "Compaction report") }),
    );

    json!({
        "openapi": "3.1.0",
        "info": {
            "title": "DUBU Headless Inference Server API",
            "version": env!("CARGO_PKG_VERSION"),
            "description": "Headless OpenAI-compatible, Anthropic Messages-compatible, Ollama discovery-compatible, and ComfyUI/media inference API.",
            "license": { "name": "MIT OR Apache-2.0" }
        },
        "servers": [{ "url": "/", "description": "Current server instance" }],
        "components": components(),
        "paths": Value::Object(paths)
    })
}
