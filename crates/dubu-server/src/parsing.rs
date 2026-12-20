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
use super::control::*;
#[allow(unused_imports)]
use super::handlers::*;
#[allow(unused_imports)]
use super::state::*;
#[allow(unused_imports)]
use crate::*;

#[derive(Deserialize)]
#[serde(untagged)]
pub(crate) enum StopParam {
    Single(String),
    Multi(Vec<String>),
}

impl StopParam {
    pub(crate) fn into_vec(self) -> Vec<String> {
        let raw = match self {
            Self::Single(s) => vec![s],
            Self::Multi(v) => v,
        };
        raw.into_iter().filter(|s| !s.is_empty()).collect()
    }
}

#[derive(Debug, Default, PartialEq)]
pub(crate) struct ParsedMinimaxOutput {
    pub(crate) reasoning_content: Option<String>,
    pub(crate) content: String,
    pub(crate) tool_calls: Vec<Value>,
}

pub(crate) fn apply_stop_strings(text: &str, stops: &[String]) -> (String, bool) {
    let mut earliest: Option<usize> = None;
    for s in stops {
        if !s.is_empty()
            && let Some(pos) = text.find(s.as_str())
        {
            earliest = Some(earliest.map_or(pos, |e| e.min(pos)));
        }
    }
    match earliest {
        Some(pos) => (text[..pos].to_owned(), true),
        None => (text.to_owned(), false),
    }
}

pub(super) fn extract_tag_attr<'a>(attrs: &'a str, name: &str) -> Option<&'a str> {
    for quote in ['"', '\''] {
        let pat = format!("{name}={quote}");
        if let Some(start) = attrs.find(&pat) {
            let val_start = start + pat.len();
            if let Some(end) = attrs[val_start..].find(quote) {
                return Some(&attrs[val_start..val_start + end]);
            }
        }
    }
    None
}

pub(super) fn parse_minimax_tool_block(block: &str, idx_offset: usize) -> Vec<Value> {
    let mut calls = Vec::new();
    let mut rest = block.trim();
    while let Some(inv_start) = rest.find("<invoke") {
        let after_tag = &rest[inv_start + "<invoke".len()..];
        let Some(tag_close) = after_tag.find('>') else {
            break;
        };
        let attrs = &after_tag[..tag_close];
        let body_start = inv_start + "<invoke".len() + tag_close + 1;
        let inv_end = rest[body_start..]
            .find("</invoke>")
            .map_or(rest.len(), |p| body_start + p);
        let body = &rest[body_start..inv_end];
        let name = extract_tag_attr(attrs, "name").unwrap_or("unknown");

        let mut args = serde_json::Map::new();
        let mut p_rest = body;
        while let Some(ps) = p_rest.find("<parameter") {
            let pa = &p_rest[ps + "<parameter".len()..];
            let Some(p_close) = pa.find('>') else {
                break;
            };
            let pattrs = &pa[..p_close];
            let pbody_start = ps + "<parameter".len() + p_close + 1;
            let pend = p_rest[pbody_start..]
                .find("</parameter>")
                .map_or(p_rest.len(), |p| pbody_start + p);
            if let Some(pname) = extract_tag_attr(pattrs, "name") {
                let raw_val = p_rest[pbody_start..pend].trim();
                let val = serde_json::from_str::<Value>(raw_val)
                    .unwrap_or_else(|_| Value::String(raw_val.to_owned()));
                args.insert(pname.to_owned(), val);
            }
            p_rest = &p_rest[(pend + "</parameter>".len()).min(p_rest.len())..];
        }
        let call_idx = idx_offset + calls.len();
        calls.push(json!({
            "id": format!("call_minimax_{call_idx}"),
            "type": "function",
            "function": {
                "name": name,
                "arguments": Value::Object(args).to_string(),
            }
        }));
        rest = &rest[(inv_end + "</invoke>".len()).min(rest.len())..];
    }
    if calls.is_empty()
        && let Ok(val) = serde_json::from_str::<Value>(block.trim())
        && let Some(name) = val.get("name").and_then(Value::as_str)
    {
        let args = val.get("arguments").cloned().unwrap_or_else(|| json!({}));
        let args_str = match args {
            Value::String(s) => s,
            other => other.to_string(),
        };
        calls.push(json!({
            "id": format!("call_minimax_{idx_offset}"),
            "type": "function",
            "function": {
                "name": name,
                "arguments": args_str,
            }
        }));
    }
    calls
}

pub(super) fn strip_tag_blocks(
    input: &str,
    open: &str,
    close: &str,
    captured: &mut Vec<String>,
) -> String {
    let mut out = String::with_capacity(input.len());
    let mut rest = input;
    while let Some(s) = rest.find(open) {
        out.push_str(&rest[..s]);
        let after = &rest[s + open.len()..];
        if let Some(e) = after.find(close) {
            let inner = after[..e].trim();
            if !inner.is_empty() {
                captured.push(inner.to_owned());
            }
            rest = &after[e + close.len()..];
        } else {
            let inner = after.trim();
            if !inner.is_empty() {
                captured.push(inner.to_owned());
            }
            rest = "";
            break;
        }
    }
    out.push_str(rest);
    out
}

pub(crate) fn parse_minimax_output(text: &str) -> ParsedMinimaxOutput {
    let mut think_parts = Vec::new();
    let after_mm = strip_tag_blocks(text, "<mm:think>", "</mm:think>", &mut think_parts);
    let after_think = strip_tag_blocks(&after_mm, "<think>", "</think>", &mut think_parts);
    let after_ernie_think = strip_tag_blocks(
        &after_think,
        "<ernie:think>",
        "</ernie:think>",
        &mut think_parts,
    );
    let mut tool_blocks = Vec::new();
    let visible = strip_tag_blocks(
        &after_ernie_think,
        "<minimax:tool_call>",
        "</minimax:tool_call>",
        &mut tool_blocks,
    );
    let mut tool_calls = Vec::new();
    for blk in tool_blocks {
        let mut parsed = parse_minimax_tool_block(&blk, tool_calls.len());
        tool_calls.append(&mut parsed);
    }
    let reasoning_content = if think_parts.is_empty() {
        None
    } else {
        Some(think_parts.join("\n"))
    };
    ParsedMinimaxOutput {
        reasoning_content,
        content: visible.trim().to_owned(),
        tool_calls,
    }
}

pub(crate) fn validate_stops(stops: &[String]) -> std::result::Result<(), HttpError> {
    const MAX_STOP_STRINGS: usize = 16;
    const MAX_STOP_LEN: usize = 256;
    if stops.len() > MAX_STOP_STRINGS {
        return Err((
            StatusCode::BAD_REQUEST,
            Json(
                json!({"error": {"message": format!("too many stop sequences (max {MAX_STOP_STRINGS})"), "type": "invalid_request_error"}}),
            ),
        ));
    }
    if stops.iter().any(|s| s.len() > MAX_STOP_LEN) {
        return Err((
            StatusCode::BAD_REQUEST,
            Json(
                json!({"error": {"message": format!("stop sequence exceeds max length {MAX_STOP_LEN} bytes"), "type": "invalid_request_error"}}),
            ),
        ));
    }
    Ok(())
}

pub(super) fn find_earliest_tag(s: &str, tags: &[&str]) -> Option<(usize, usize)> {
    tags.iter()
        .filter_map(|tag| s.find(tag).map(|pos| (pos, tag.len())))
        .min_by_key(|&(pos, len)| (pos, std::cmp::Reverse(len)))
}

pub(crate) struct SseStreamParser {
    pub(super) in_think: bool,
    pub(super) pending: String,
    pub(super) stops: Vec<String>,
    pub(super) holdback_bytes: usize,
}

impl SseStreamParser {
    pub(crate) fn new(stops: Vec<String>) -> Self {
        let max_stop = stops.iter().map(String::len).max().unwrap_or(0);
        let max_tag = "<mm:think>".len().max("</mm:think>".len());
        Self {
            in_think: false,
            pending: String::new(),
            stops,
            holdback_bytes: max_stop.max(max_tag).saturating_sub(1),
        }
    }

    fn safe_char_split(s: &str, max_prefix_bytes: usize) -> usize {
        let mut idx = max_prefix_bytes.min(s.len());
        while idx > 0 && !s.is_char_boundary(idx) {
            idx -= 1;
        }
        idx
    }

    /// Push newly decoded text, returning `(reasoning_delta, content_delta, hit_stop)`.
    pub(crate) fn push(&mut self, piece: &str, finished: bool) -> (String, String, bool) {
        self.pending.push_str(piece);
        let (trimmed, hit_stop) = apply_stop_strings(&self.pending, &self.stops);
        if hit_stop {
            self.pending = trimmed;
        }
        let flush_all = finished || hit_stop;
        let mut reasoning = String::new();
        let mut content = String::new();

        loop {
            if self.in_think {
                if let Some((idx, tag_len)) =
                    find_earliest_tag(&self.pending, &["</mm:think>", "</think>"])
                {
                    reasoning.push_str(&self.pending[..idx]);
                    self.pending.drain(..idx + tag_len);
                    self.in_think = false;
                    continue;
                }
            } else if let Some((idx, tag_len)) =
                find_earliest_tag(&self.pending, &["<mm:think>", "<think>"])
            {
                content.push_str(&self.pending[..idx]);
                self.pending.drain(..idx + tag_len);
                self.in_think = true;
                continue;
            }
            break;
        }

        let drain_len = if flush_all {
            self.pending.len()
        } else if self.pending.len() > self.holdback_bytes {
            Self::safe_char_split(&self.pending, self.pending.len() - self.holdback_bytes)
        } else {
            0
        };
        if drain_len > 0 {
            let chunk = &self.pending[..drain_len];
            if self.in_think {
                reasoning.push_str(chunk);
            } else {
                content.push_str(chunk);
            }
            self.pending.drain(..drain_len);
        }
        (reasoning, content, hit_stop)
    }
}
