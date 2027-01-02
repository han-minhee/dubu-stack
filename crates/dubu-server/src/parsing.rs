use axum::Json;
use axum::http::StatusCode;
use serde::Deserialize;
use serde_json::{Value, json};

use crate::state::HttpError;
pub(crate) use crate::tool_parsers::ToolCallDelta;
use crate::tool_parsers::parse_tool_block_for_tag;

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
    let (clipped, matched) = apply_stop_strings_with_match(text, stops);
    (clipped, matched.is_some())
}

/// Earliest stop-string occurrence in `text`, preserving the first configured match on ties.
pub(crate) fn find_stop_match<'a>(text: &str, stops: &'a [String]) -> Option<(usize, &'a str)> {
    let mut earliest: Option<(usize, &str)> = None;
    for s in stops {
        if !s.is_empty()
            && let Some(pos) = text.find(s.as_str())
        {
            earliest = Some(match earliest {
                Some((e_pos, e_str)) if e_pos <= pos => (e_pos, e_str),
                _ => (pos, s.as_str()),
            });
        }
    }
    earliest
}

pub(crate) fn apply_stop_strings_with_match(
    text: &str,
    stops: &[String],
) -> (String, Option<String>) {
    match find_stop_match(text, stops) {
        Some((pos, seq)) => (text[..pos].to_owned(), Some(seq.to_owned())),
        None => (text.to_owned(), None),
    }
}

/// Largest UTF-8 char boundary at or below `max_prefix_bytes`.
pub(crate) fn safe_char_split(s: &str, max_prefix_bytes: usize) -> usize {
    let mut idx = max_prefix_bytes.min(s.len());
    while idx > 0 && !s.is_char_boundary(idx) {
        idx -= 1;
    }
    idx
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

const TOOL_BLOCK_SPECS: &[(&str, &[&str])] = &[
    ("<minimax:tool_call>", &["</minimax:tool_call>"]),
    ("<tool_calls:opensource>", &["</tool_calls:opensource>"]),
    ("<tool_call>", &["</tool_call>"]),
    (
        "<｜tool▁calls▁begin｜>",
        &["<｜tool▁calls▁end｜>", "<|tool_calls_end|>"],
    ),
    (
        "<|tool_calls_begin|>",
        &["<|tool_calls_end|>", "<｜tool▁calls▁end｜>"],
    ),
    ("<|tool_call>", &["<tool_call|>"]),
    (
        "<|python_tag|>",
        &["<|eom_id|>", "<|eot_id|>", "<|eom|>", "<|eot|>"],
    ),
    (
        "[TOOL_CALLS]",
        &["</s>", "<|im_end|>", "<|eot_id|>", "\n\n"],
    ),
];

fn find_earliest_tool_open(s: &str) -> Option<(usize, &'static str, &'static [&'static str])> {
    TOOL_BLOCK_SPECS
        .iter()
        .filter_map(|&(open, closes)| s.find(open).map(|pos| (pos, open, closes)))
        .min_by_key(|&(pos, open, _)| (pos, std::cmp::Reverse(open.len())))
}

fn find_earliest_close(s: &str, closes: &[&str]) -> Option<(usize, usize)> {
    closes
        .iter()
        .filter_map(|c| s.find(c).map(|pos| (pos, c.len())))
        .min_by_key(|&(pos, len)| (pos, std::cmp::Reverse(len)))
}

const SPECIAL_STOP_SUFFIXES: &[&str] = &[
    "<｜hy_end:opensource｜>",
    "<｜hy_EOT｜>",
    "<|role_end|>",
    "<|eot|>",
    "<|eom|>",
    "<|eot_id|>",
    "<|eom_id|>",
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

#[cfg(test)]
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

    // Extract tool call blocks across all 7 supported model families in document order.
    let mut visible = String::with_capacity(after_muse.len());
    let mut tool_calls = Vec::new();
    let mut rest = after_muse.as_str();
    while let Some((pos, open_tag, closes)) = find_earliest_tool_open(rest) {
        visible.push_str(&rest[..pos]);
        let after_open = &rest[pos + open_tag.len()..];
        let (block, next_rest) = match find_earliest_close(after_open, closes) {
            Some((end, close_len)) => (&after_open[..end], &after_open[end + close_len..]),
            None => (after_open, ""),
        };
        let mut parsed = parse_tool_block_for_tag(open_tag, block, tool_calls.len());
        if parsed.is_empty() && matches!(open_tag, "[TOOL_CALLS]" | "<|python_tag|>") {
            // Retain unparseable marker payloads as raw text only when nothing parsed?
            // No: avoid leaking special tool tags if truncated; emit nothing on empty parse.
        }
        tool_calls.append(&mut parsed);
        rest = next_rest;
    }
    visible.push_str(rest);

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
                json!({"error": {"message": format!("too many stop sequences (max {MAX_STOP_STRINGS})"), "type": "invalid_request_error", "code": "invalid_stop"}}),
            ),
        ));
    }
    if stops.iter().any(|s| s.len() > MAX_STOP_LEN) {
        return Err((
            StatusCode::BAD_REQUEST,
            Json(
                json!({"error": {"message": format!("stop sequence exceeds max length {MAX_STOP_LEN} bytes"), "type": "invalid_request_error", "code": "invalid_stop"}}),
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

#[derive(Debug, Default)]
pub(crate) struct StreamStep {
    pub(crate) reasoning: String,
    pub(crate) content: String,
    pub(crate) tool_deltas: Vec<ToolCallDelta>,
    pub(crate) hit_stop: bool,
}

#[derive(Debug, Clone)]
enum StreamState {
    Normal,
    Thinking,
    ToolCall {
        open_tag: &'static str,
        closes: &'static [&'static str],
        buf: String,
    },
}

pub(crate) struct SseStreamParser {
    state: StreamState,
    pub(super) pending: String,
    pub(super) stops: Vec<String>,
    pub(super) holdback_bytes: usize,
    next_tool_idx: usize,
    pub(crate) saw_tool_calls: bool,
}

impl SseStreamParser {
    #[cfg(test)]
    pub(crate) fn new(stops: Vec<String>) -> Self {
        Self::new_with_think(stops, false)
    }

    pub(crate) fn new_with_think(stops: Vec<String>, starts_in_think: bool) -> Self {
        let max_stop = stops.iter().map(String::len).max().unwrap_or(0);
        let max_tag = STREAM_THINK_OPEN_TAGS
            .iter()
            .chain(STREAM_THINK_CLOSE_TAGS.iter())
            .chain(STREAM_HEADERS.iter())
            .copied()
            .chain(TOOL_BLOCK_SPECS.iter().map(|&(o, _)| o))
            .chain(
                TOOL_BLOCK_SPECS
                    .iter()
                    .flat_map(|&(_, cs)| cs.iter().copied()),
            )
            .map(str::len)
            .max()
            .unwrap_or(0);
        Self {
            state: if starts_in_think {
                StreamState::Thinking
            } else {
                StreamState::Normal
            },
            pending: String::new(),
            stops,
            holdback_bytes: max_stop.max(max_tag).saturating_sub(1),
            next_tool_idx: 0,
            saw_tool_calls: false,
        }
    }

    pub(crate) fn is_channel_marker(&self, text: &str) -> bool {
        !text.is_empty()
            && STREAM_THINK_OPEN_TAGS
                .iter()
                .chain(STREAM_THINK_CLOSE_TAGS.iter())
                .chain(STREAM_HEADERS.iter())
                .copied()
                .chain(TOOL_BLOCK_SPECS.iter().map(|&(o, _)| o))
                .chain(
                    TOOL_BLOCK_SPECS
                        .iter()
                        .flat_map(|&(_, cs)| cs.iter().copied()),
                )
                .chain(["<arg_key>", "</arg_key>", "<arg_value>", "</arg_value>"])
                .any(|marker| marker.contains(text))
    }

    fn emit_parsed_tool_block(
        &mut self,
        open_tag: &str,
        block: &str,
        out: &mut Vec<ToolCallDelta>,
    ) {
        let parsed = parse_tool_block_for_tag(open_tag, block, self.next_tool_idx);
        for val in parsed {
            let index = self.next_tool_idx;
            self.next_tool_idx += 1;
            self.saw_tool_calls = true;
            let id = val["id"].as_str().unwrap_or("call_0").to_owned();
            let name = val["function"]["name"]
                .as_str()
                .unwrap_or("unknown")
                .to_owned();
            let args = val["function"]["arguments"]
                .as_str()
                .unwrap_or("{}")
                .to_owned();
            out.push(ToolCallDelta {
                index,
                id,
                name,
                arguments: args,
                is_start: true,
                is_end: true,
            });
        }
    }

    /// Push newly decoded text, returning `(reasoning_delta, content_delta, hit_stop)`.
    #[cfg(any(test, feature = "realtime"))]
    pub(crate) fn push(&mut self, piece: &str, finished: bool) -> (String, String, bool) {
        let step = self.push_step(piece, finished);
        (step.reasoning, step.content, step.hit_stop)
    }

    /// Push newly decoded text with incremental thinking, content, and tool-call deltas.
    pub(crate) fn push_step(&mut self, piece: &str, finished: bool) -> StreamStep {
        self.pending.push_str(piece);
        let hit_stop = if let Some((pos, _)) = find_stop_match(&self.pending, &self.stops) {
            self.pending.truncate(pos);
            true
        } else {
            false
        };
        let flush_all = finished || hit_stop;
        let mut step = StreamStep {
            hit_stop,
            ..StreamStep::default()
        };

        loop {
            let state = std::mem::replace(&mut self.state, StreamState::Normal);
            match state {
                StreamState::Thinking => {
                    if let Some((idx, tag_len)) =
                        find_earliest_tag(&self.pending, STREAM_THINK_CLOSE_TAGS)
                    {
                        step.reasoning.push_str(&self.pending[..idx]);
                        self.pending.drain(..idx + tag_len);
                        continue;
                    }
                    self.state = StreamState::Thinking;
                    break;
                }
                StreamState::ToolCall {
                    open_tag,
                    closes,
                    mut buf,
                } => {
                    if let Some((idx, close_len)) = find_earliest_close(&self.pending, closes) {
                        buf.push_str(&self.pending[..idx]);
                        self.pending.drain(..idx + close_len);
                        self.emit_parsed_tool_block(open_tag, &buf, &mut step.tool_deltas);
                        continue;
                    }
                    if flush_all {
                        buf.push_str(&self.pending);
                        self.pending.clear();
                        self.emit_parsed_tool_block(open_tag, &buf, &mut step.tool_deltas);
                    } else {
                        if self.pending.len() > self.holdback_bytes {
                            let take = safe_char_split(
                                &self.pending,
                                self.pending.len() - self.holdback_bytes,
                            );
                            if take > 0 {
                                buf.push_str(&self.pending[..take]);
                                self.pending.drain(..take);
                            }
                        }
                        self.state = StreamState::ToolCall {
                            open_tag,
                            closes,
                            buf,
                        };
                    }
                    break;
                }
                StreamState::Normal => {
                    let think_open = find_earliest_tag(&self.pending, STREAM_THINK_OPEN_TAGS)
                        .map(|(p, l)| (p, l, 0u8, "", &[][..]));
                    let header = find_earliest_tag(&self.pending, STREAM_HEADERS)
                        .map(|(p, l)| (p, l, 1u8, "", &[][..]));
                    let tool_open = find_earliest_tool_open(&self.pending)
                        .map(|(p, o, cs)| (p, o.len(), 2u8, o, cs));
                    let next = think_open
                        .into_iter()
                        .chain(header)
                        .chain(tool_open)
                        .min_by_key(|x| (x.0, std::cmp::Reverse(x.1)));
                    if let Some((idx, tag_len, kind, open_tag, closes)) = next {
                        step.content.push_str(&self.pending[..idx]);
                        self.pending.drain(..idx + tag_len);
                        self.state = match kind {
                            0 => StreamState::Thinking,
                            2 => StreamState::ToolCall {
                                open_tag,
                                closes,
                                buf: String::new(),
                            },
                            _ => StreamState::Normal,
                        };
                        continue;
                    }
                    break;
                }
            }
        }

        if !matches!(self.state, StreamState::ToolCall { .. }) {
            let drain_len = if flush_all {
                self.pending.len()
            } else if self.pending.len() > self.holdback_bytes {
                safe_char_split(&self.pending, self.pending.len() - self.holdback_bytes)
            } else {
                0
            };
            if drain_len > 0 {
                let chunk = &self.pending[..drain_len];
                if matches!(self.state, StreamState::Thinking) {
                    step.reasoning.push_str(chunk);
                } else {
                    step.content.push_str(chunk);
                }
                self.pending.drain(..drain_len);
            }
        }

        step
    }
}
