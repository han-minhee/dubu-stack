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
use super::control::*;
#[allow(unused_imports)]
use super::handlers::*;
#[allow(unused_imports)]
use super::parsing::*;
#[allow(unused_imports)]
use super::state::*;
#[allow(unused_imports)]
use crate::*;

#[derive(Debug, Clone, Serialize, Deserialize)]
pub(super) struct CompactChatMessage {
    pub(super) role: String,
    #[serde(default)]
    pub(super) content: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub(super) name: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub(super) tool_call_id: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub(super) tool_arguments: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub(super) tool_calls: Option<Value>,
}

#[derive(Deserialize)]
pub(super) struct CompactContextReq {
    #[serde(default)]
    pub(super) model: Option<String>,
    pub(super) messages: Vec<CompactChatMessage>,
    #[serde(default)]
    pub(super) target_tokens: Option<usize>,
    #[serde(default)]
    pub(super) preserve_recent: Option<usize>,
    #[serde(default)]
    pub(super) strategy: Option<String>,
    #[serde(default)]
    pub(super) instructions: Option<String>,
    #[serde(default)]
    pub(super) max_summary_tokens: Option<usize>,
}

pub(super) fn to_tokenizer_messages(msgs: &[CompactChatMessage]) -> Vec<ChatMessage> {
    msgs.iter()
        .map(|m| {
            let mut content = m.content.clone().unwrap_or_default();
            if let Some(ref tc) = m.tool_calls {
                if !content.is_empty() {
                    content.push('\n');
                }
                content.push_str(&tc.to_string());
            }
            ChatMessage {
                role: m.role.clone(),
                content,
            }
        })
        .collect()
}

pub(super) fn safe_compact_split(
    messages: &[CompactChatMessage],
    leading_system: usize,
    preserve_recent: usize,
) -> usize {
    let mut split = messages
        .len()
        .saturating_sub(preserve_recent)
        .max(leading_system);
    while split > leading_system && messages[split].role == "tool" {
        split -= 1;
    }
    if split > leading_system
        && messages[split - 1].role == "assistant"
        && messages.get(split).is_some_and(|m| m.role == "tool")
    {
        split -= 1;
    }
    split
}

pub(super) fn strip_compact_thinking(text: &str) -> String {
    let mut dummy = Vec::new();
    let no_mm = strip_tag_blocks(text, "<mm:think>", "</mm:think>", &mut dummy);
    let no_std = strip_tag_blocks(&no_mm, "<think>", "</think>", &mut dummy);
    let trimmed = no_std.trim();
    if trimmed.is_empty() && !text.trim().is_empty() {
        "[reasoning omitted]".to_owned()
    } else {
        trimmed.to_owned()
    }
}

pub(super) fn deterministic_digest(middle: &[CompactChatMessage]) -> String {
    let mut out = String::from("Compacted conversation history:");
    for (idx, m) in middle.iter().enumerate().take(16) {
        let preview: String = m
            .content
            .as_deref()
            .unwrap_or_default()
            .split_whitespace()
            .collect::<Vec<_>>()
            .join(" ")
            .chars()
            .take(120)
            .collect();
        if !preview.is_empty() {
            out.push_str(&format!("\n- [{} {}] {}", idx, m.role, preview));
        }
    }
    if middle.len() > 16 {
        out.push_str(&format!(
            "\n- ... ({} additional messages)",
            middle.len() - 16
        ));
    }
    out
}

pub(super) async fn compact_context_handler(
    State(state): State<Arc<ServerState>>,
    Json(req): Json<CompactContextReq>,
) -> Response {
    let _permit = match state.acquire_request_slot() {
        Ok(p) => p,
        Err(resp) => return resp,
    };
    let _in_flight = state.enter_request();
    if req.messages.is_empty() {
        return (
            StatusCode::BAD_REQUEST,
            Json(json!({"error": {"message": "messages must not be empty", "type": "invalid_request_error"}})),
        )
            .into_response();
    }

    let (model_id, engine, batcher, _) =
        match state.resolve_engine_and_lora(req.model.as_deref(), None) {
            Ok(v) => v,
            Err(e) => return e.into_response(),
        };

    let tokens_before = engine.count_chat_tokens(&to_tokenizer_messages(&req.messages));
    let leading_system = req
        .messages
        .iter()
        .take_while(|m| m.role == "system")
        .count();
    let preserve_recent = req.preserve_recent.unwrap_or(6);
    let tail_start = safe_compact_split(&req.messages, leading_system, preserve_recent);

    let system_msgs = &req.messages[..leading_system];
    let middle_msgs = &req.messages[leading_system..tail_start];
    let tail_msgs = &req.messages[tail_start..];

    // Stage 1: Deterministic cleanup over middle messages.
    let mut stage1_middle = Vec::with_capacity(middle_msgs.len());
    for m in middle_msgs {
        let raw_content = m.content.as_deref().unwrap_or_default();
        if raw_content.starts_with("<runtime_state>") {
            continue;
        }
        let mut updated = m.clone();
        if m.role == "assistant" {
            let cleaned = strip_compact_thinking(raw_content);
            updated.content = Some(cleaned);
        } else if m.role == "tool" && raw_content.len() > 400 {
            let preview: String = raw_content.chars().take(320).collect();
            updated.content = Some(format!(
                "[compacted tool output chars={}]\n{preview}...",
                raw_content.len()
            ));
        }
        stage1_middle.push(updated);
    }

    let mut stage1_full =
        Vec::with_capacity(system_msgs.len() + stage1_middle.len() + tail_msgs.len());
    stage1_full.extend_from_slice(system_msgs);
    stage1_full.extend_from_slice(&stage1_middle);
    stage1_full.extend_from_slice(tail_msgs);
    let tokens_after_stage1 = engine.count_chat_tokens(&to_tokenizer_messages(&stage1_full));

    let max_ctx = engine.max_context_len();
    let target_tokens = req
        .target_tokens
        .unwrap_or_else(|| (max_ctx * 3) / 4)
        .max(1);
    let strategy = req.strategy.as_deref().unwrap_or("auto");
    let wants_summary = !middle_msgs.is_empty()
        && (strategy == "summarize" || (strategy == "auto" && tokens_after_stage1 > target_tokens));

    let mut method = "deterministic";
    let mut checkpoint_summary: Option<String> = None;
    let final_messages = if wants_summary {
        let mut transcript = String::new();
        for m in &stage1_middle {
            let role = m.role.as_str();
            let text = m.content.as_deref().unwrap_or_default();
            let clipped: String = text.chars().take(600).collect();
            transcript.push_str(&format!("[{role}] {clipped}\n"));
        }
        let extra_inst = req
            .instructions
            .as_deref()
            .filter(|s| !s.trim().is_empty())
            .map(|s| format!("\nFocus instructions: {s}\n"))
            .unwrap_or_default();
        let sum_prompt = engine.format_chat(&[
            ChatMessage {
                role: "system".to_owned(),
                content: "Summarize the conversation history into a concise factual checkpoint preserving goals, edited files, decisions, and open errors.".to_owned(),
            },
            ChatMessage {
                role: "user".to_owned(),
                content: format!("{extra_inst}\nConversation:\n{transcript}"),
            },
        ]);
        let max_sum = req
            .max_summary_tokens
            .unwrap_or(1024)
            .min((max_ctx / 2).max(16));
        let sum_params = GenerateParams {
            max_tokens: max_sum,
            temperature: 0.0,
            kv_compaction: KvCompactionParams {
                mode: KvCompactionMode::AttentionMatching,
                sink_tokens: 16.min(max_ctx / 4).max(1),
                recent_tokens: 32.min(max_ctx / 2).max(1),
                target_tokens: ((max_ctx * 3) / 4).max(4),
                trigger_tokens: max_ctx.saturating_sub(1).max(4),
            },
            ..GenerateParams::default()
        };
        let summary_text = match run_text_generation_with_timeout(
            &state,
            engine.clone(),
            batcher,
            sum_prompt,
            sum_params,
        )
        .await
        {
            Ok((raw, _, _)) => {
                let parsed = parse_minimax_output(&raw);
                let cleaned = parsed.content.trim();
                if cleaned.is_empty() {
                    method = "deterministic_fallback";
                    deterministic_digest(&stage1_middle)
                } else {
                    method = "llm_checkpoint";
                    cleaned.to_owned()
                }
            }
            Err(GenerationCallError::Timeout) => return timeout_error_response(),
            Err(GenerationCallError::Other(_)) => {
                method = "deterministic_fallback";
                deterministic_digest(&stage1_middle)
            }
        };
        checkpoint_summary = Some(summary_text.clone());
        let mut out = Vec::with_capacity(system_msgs.len() + 1 + tail_msgs.len());
        out.extend_from_slice(system_msgs);
        out.push(CompactChatMessage {
            role: "user".to_owned(),
            content: Some(format!(
                "<compaction_checkpoint source=\"dubu-server\">\n{summary_text}\n</compaction_checkpoint>"
            )),
            name: None,
            tool_call_id: None,
            tool_arguments: None,
            tool_calls: None,
        });
        out.extend_from_slice(tail_msgs);
        out
    } else if strategy == "deterministic_fold" && !middle_msgs.is_empty() {
        method = "deterministic_fold";
        let digest = deterministic_digest(&stage1_middle);
        checkpoint_summary = Some(digest.clone());
        let mut out = Vec::with_capacity(system_msgs.len() + 1 + tail_msgs.len());
        out.extend_from_slice(system_msgs);
        out.push(CompactChatMessage {
            role: "user".to_owned(),
            content: Some(format!(
                "<compaction_checkpoint source=\"dubu-server\">\n{digest}\n</compaction_checkpoint>"
            )),
            name: None,
            tool_call_id: None,
            tool_arguments: None,
            tool_calls: None,
        });
        out.extend_from_slice(tail_msgs);
        out
    } else {
        stage1_full
    };

    let tokens_after = engine.count_chat_tokens(&to_tokenizer_messages(&final_messages));
    let dropped_messages = req.messages.len().saturating_sub(final_messages.len());
    Json(json!({
        "object": "context.compaction",
        "model": model_id,
        "method": method,
        "messages": final_messages,
        "checkpoint_summary": checkpoint_summary,
        "dropped_messages": dropped_messages,
        "preserved_recent_messages": tail_msgs.len(),
        "tokens_before": tokens_before,
        "tokens_after": tokens_after,
        "max_context_len": max_ctx,
    }))
    .into_response()
}

pub(crate) fn epoch_secs() -> u64 {
    SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map(|d| d.as_secs())
        .unwrap_or(0)
}

pub(crate) struct ReceiverStream<T>(pub(crate) mpsc::Receiver<T>);

impl<T> futures_core::Stream for ReceiverStream<T> {
    type Item = T;

    fn poll_next(
        mut self: std::pin::Pin<&mut Self>,
        cx: &mut std::task::Context<'_>,
    ) -> std::task::Poll<Option<Self::Item>> {
        self.0.poll_recv(cx)
    }
}
