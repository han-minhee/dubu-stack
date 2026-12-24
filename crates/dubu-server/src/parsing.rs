use axum::Json;
use axum::http::StatusCode;
use serde::Deserialize;
use serde_json::{Value, json};

use super::state::*;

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

pub(super) fn parse_hy4_tool_block(block: &str, idx_offset: usize) -> Vec<Value> {
    const CALL_OPEN: &str = "<tool_call:opensource>";
    const CALL_CLOSE: &str = "</tool_call:opensource>";
    const KEY_OPEN: &str = "<arg_key:opensource>";
    const KEY_CLOSE: &str = "</arg_key:opensource>";
    const VAL_OPEN: &str = "<arg_value:opensource>";
    const VAL_CLOSE: &str = "</arg_value:opensource>";

    let mut calls = Vec::new();
    let mut rest = block.trim();
    while let Some(cs) = rest.find(CALL_OPEN) {
        let after_open = &rest[cs + CALL_OPEN.len()..];
        let call_end = after_open.find(CALL_CLOSE).unwrap_or(after_open.len());
        let body = &after_open[..call_end];
        let name_end = body.find(KEY_OPEN).unwrap_or(body.len());
        let name = body[..name_end].trim();

        let mut args = serde_json::Map::new();
        let mut p_rest = &body[name_end..];
        while let Some(ks) = p_rest.find(KEY_OPEN) {
            let after_k = &p_rest[ks + KEY_OPEN.len()..];
            let Some(ke) = after_k.find(KEY_CLOSE) else {
                break;
            };
            let key = after_k[..ke].trim();
            let after_kc = &after_k[ke + KEY_CLOSE.len()..];
            let Some(vs) = after_kc.find(VAL_OPEN) else {
                break;
            };
            let after_v = &after_kc[vs + VAL_OPEN.len()..];
            let ve = after_v.find(VAL_CLOSE).unwrap_or(after_v.len());
            let raw_val = after_v[..ve].trim();
            let val = serde_json::from_str::<Value>(raw_val)
                .unwrap_or_else(|_| Value::String(raw_val.to_owned()));
            args.insert(key.to_owned(), val);
            let next_off = (ve + VAL_CLOSE.len()).min(after_v.len());
            p_rest = &after_v[next_off..];
        }
        if !name.is_empty() {
            let call_idx = idx_offset + calls.len();
            calls.push(json!({
                "id": format!("call_hy4_{call_idx}"),
                "type": "function",
                "function": {
                    "name": name,
                    "arguments": Value::Object(args).to_string(),
                }
            }));
        }
        let next_off = (call_end + CALL_CLOSE.len()).min(after_open.len());
        rest = &after_open[next_off..];
    }
    calls
}

const SPECIAL_STOP_SUFFIXES: &[&str] = &[
    "<｜hy_end:opensource｜>",
    "<｜hy_EOT｜>",
    "<|eot|>",
    "<|eom|>",
    "<turn|>",
    "<|im_end|>",
    "</s>",
    "<｜end▁of▁sentence｜>",
    "<|end_of_text|>",
    "<|endoftext|>",
    "<eos>",
];

fn strip_trailing_special_stops(s: &str) -> String {
    let mut cur = s.trim();
    loop {
        let mut stripped = false;
        for tok in SPECIAL_STOP_SUFFIXES {
            if let Some(prefix) = cur.strip_suffix(tok) {
                cur = prefix.trim();
                stripped = true;
                break;
            }
        }
        if !stripped {
            return cur.to_owned();
        }
    }
}

fn parse_muse_glimmer_channels(input: &str, think_parts: &mut Vec<String>) -> String {
    let mut out = String::new();
    let mut rest = input;
    // Handle generation prompt `<|start|>assistant` followed by ` to=self<|message|>...`
    if let Some(stripped) = rest.strip_prefix("<|start|>assistant") {
        rest = stripped;
    }
    let trimmed = rest.trim_start();
    if !(trimmed.starts_with("to=self<|message|>")
        || trimmed.starts_with("to=user<|message|>")
        || trimmed.starts_with("to=commentary<|message|>"))
    {
        return input.to_owned();
    }
    rest = trimmed;
    loop {
        if let Some(stripped) = rest.strip_prefix("<|start|>assistant") {
            rest = stripped.trim_start();
        }
        if let Some(after) = rest
            .strip_prefix("to=self<|message|>")
            .or_else(|| rest.strip_prefix("to=commentary<|message|>"))
        {
            if let Some(eom) = after.find("<|eom|>") {
                let inner = after[..eom].trim();
                if !inner.is_empty() {
                    think_parts.push(inner.to_owned());
                }
                rest = after[eom + "<|eom|>".len()..].trim_start();
                continue;
            } else if let Some(eot) = after.find("<|eot|>") {
                let inner = after[..eot].trim();
                if !inner.is_empty() {
                    think_parts.push(inner.to_owned());
                }
                rest = after[eot + "<|eot|>".len()..].trim_start();
                continue;
            } else {
                let inner = after.trim();
                if !inner.is_empty() {
                    think_parts.push(inner.to_owned());
                }
                break;
            }
        } else if let Some(after) = rest.strip_prefix("to=user<|message|>") {
            let end = after
                .find("<|eot|>")
                .into_iter()
                .chain(after.find("<|end_of_text|>"))
                .min()
                .unwrap_or(after.len());
            let body = strip_trailing_special_stops(&after[..end]);
            out.push_str(&body);
            break;
        } else {
            out.push_str(rest);
            break;
        }
    }
    out
}

pub(crate) fn parse_minimax_output(text: &str) -> ParsedMinimaxOutput {
    parse_assistant_output(text, false)
}

pub(crate) fn parse_assistant_output(text: &str, starts_in_think: bool) -> ParsedMinimaxOutput {
    let mut think_parts = Vec::new();
    let seeded = if starts_in_think
        && !text.trim_start().starts_with("<think>")
        && !text.trim_start().starts_with("<think:opensource>")
        && !text.trim_start().starts_with("[THINK]")
        && !text.trim_start().starts_with("<mm:think>")
        && !text.trim_start().starts_with("<ernie:think>")
        && !text.trim_start().starts_with("<|channel>thought")
    {
        if text.contains("</think:opensource>") {
            format!("<think:opensource>{text}")
        } else {
            format!("<think>{text}")
        }
    } else {
        text.to_owned()
    };
    let after_mm = strip_tag_blocks(&seeded, "<mm:think>", "</mm:think>", &mut think_parts);
    let after_think = strip_tag_blocks(&after_mm, "<think>", "</think>", &mut think_parts);
    let after_hy4_think = strip_tag_blocks(
        &after_think,
        "<think:opensource>",
        "</think:opensource>",
        &mut think_parts,
    );
    let after_ernie_think = strip_tag_blocks(
        &after_hy4_think,
        "<ernie:think>",
        "</ernie:think>",
        &mut think_parts,
    );
    let after_mistral_think =
        strip_tag_blocks(&after_ernie_think, "[THINK]", "[/THINK]", &mut think_parts);
    let after_gemma_thought = strip_tag_blocks(
        &after_mistral_think,
        "<|channel>thought\n",
        "<channel|>",
        &mut think_parts,
    );
    let after_gemma_thought2 = strip_tag_blocks(
        &after_gemma_thought,
        "<|channel>thought",
        "<channel|>",
        &mut think_parts,
    );
    let after_muse = parse_muse_glimmer_channels(&after_gemma_thought2, &mut think_parts);
    let mut tool_blocks = Vec::new();
    let after_mm_tools = strip_tag_blocks(
        &after_muse,
        "<minimax:tool_call>",
        "</minimax:tool_call>",
        &mut tool_blocks,
    );
    let mut hy4_tool_blocks = Vec::new();
    let visible = strip_tag_blocks(
        &after_mm_tools,
        "<tool_calls:opensource>",
        "</tool_calls:opensource>",
        &mut hy4_tool_blocks,
    );
    let mut tool_calls = Vec::new();
    for blk in tool_blocks {
        let mut parsed = parse_minimax_tool_block(&blk, tool_calls.len());
        tool_calls.append(&mut parsed);
    }
    for blk in hy4_tool_blocks {
        let mut parsed = parse_hy4_tool_block(&blk, tool_calls.len());
        tool_calls.append(&mut parsed);
    }
    let reasoning_content = if think_parts.is_empty() {
        None
    } else {
        let cleaned = strip_trailing_special_stops(&think_parts.join("\n"));
        (!cleaned.is_empty()).then_some(cleaned)
    };
    ParsedMinimaxOutput {
        reasoning_content,
        content: strip_trailing_special_stops(&visible),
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

const STREAM_THINK_OPEN_TAGS: &[&str] = &[
    "<mm:think>",
    "<think:opensource>",
    "<think>",
    "<ernie:think>",
    "[THINK]",
    "<|channel>thought\n",
    "<|channel>thought",
    " to=self<|message|>",
    " to=commentary<|message|>",
    "to=self<|message|>",
    "to=commentary<|message|>",
];

const STREAM_THINK_CLOSE_TAGS: &[&str] = &[
    "</mm:think>",
    "</think:opensource>",
    "</think>",
    "</ernie:think>",
    "[/THINK]",
    "<channel|>",
    "<|eom|>",
    "<|eot|>",
];

const STREAM_HEADERS: &[&str] = &[
    "<|start|>assistant",
    " to=user<|message|>",
    "to=user<|message|>",
];

pub(crate) struct SseStreamParser {
    pub(super) in_think: bool,
    pub(super) pending: String,
    pub(super) stops: Vec<String>,
    pub(super) holdback_bytes: usize,
}

impl SseStreamParser {
    pub(crate) fn new(stops: Vec<String>) -> Self {
        Self::new_with_think(stops, false)
    }

    pub(crate) fn new_with_think(stops: Vec<String>, starts_in_think: bool) -> Self {
        let max_stop = stops.iter().map(String::len).max().unwrap_or(0);
        let max_tag = STREAM_THINK_OPEN_TAGS
            .iter()
            .chain(STREAM_THINK_CLOSE_TAGS.iter())
            .chain(STREAM_HEADERS.iter())
            .map(|t| t.len())
            .max()
            .unwrap_or(0);
        Self {
            in_think: starts_in_think,
            pending: String::new(),
            stops,
            holdback_bytes: max_stop.max(max_tag).saturating_sub(1),
        }
    }

    pub(crate) fn is_channel_marker(&self, text: &str) -> bool {
        !text.is_empty()
            && STREAM_THINK_OPEN_TAGS
                .iter()
                .chain(STREAM_THINK_CLOSE_TAGS)
                .chain(STREAM_HEADERS)
                .any(|marker| marker.contains(text))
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
                    find_earliest_tag(&self.pending, STREAM_THINK_CLOSE_TAGS)
                {
                    reasoning.push_str(&self.pending[..idx]);
                    self.pending.drain(..idx + tag_len);
                    self.in_think = false;
                    continue;
                }
            } else {
                let open = find_earliest_tag(&self.pending, STREAM_THINK_OPEN_TAGS);
                let header = find_earliest_tag(&self.pending, STREAM_HEADERS);
                if let Some((idx, tag_len)) = open.into_iter().chain(header).min_by_key(|x| x.0) {
                    content.push_str(&self.pending[..idx]);
                    self.pending.drain(..idx + tag_len);
                    self.in_think = open == Some((idx, tag_len));
                    continue;
                }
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
