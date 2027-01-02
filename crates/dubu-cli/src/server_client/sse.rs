use serde::{Deserialize, Serialize};
use serde_json::Value;

#[derive(Debug, Clone, Serialize, Deserialize, Eq, PartialEq)]
pub(crate) struct ChatTurn {
    pub role: String,
    pub content: String,
}

#[derive(Debug, Clone, Default, PartialEq)]
pub(crate) struct StreamUsage {
    pub prompt_tokens: usize,
    pub completion_tokens: usize,
    pub cached_tokens: usize,
    pub ttft_ms: Option<f64>,
    pub decode_tok_s: Option<f64>,
    pub prefill_tok_s: Option<f64>,
}

#[cfg(any(feature = "tui", test))]
pub(crate) fn format_turn_stats(
    tokens: usize,
    elapsed_ms: u64,
    usage: Option<&StreamUsage>,
) -> String {
    if let Some(u) = usage
        && (u.completion_tokens > 0 || u.decode_tok_s.is_some())
    {
        let out_toks = if u.completion_tokens > 0 {
            u.completion_tokens
        } else {
            tokens
        };
        let tps = u.decode_tok_s.unwrap_or_else(|| {
            if elapsed_ms > 0 {
                out_toks as f64 / (elapsed_ms as f64 / 1000.0)
            } else {
                0.0
            }
        });
        let mut parts = vec![
            format!("{out_toks} tok"),
            format!("{elapsed_ms} ms"),
            format!("{tps:.1} tok/s"),
        ];
        if let Some(ttft) = u.ttft_ms
            && ttft.is_finite()
            && ttft > 0.0
        {
            parts.push(format!("TTFT {ttft:.0} ms"));
        }
        if u.cached_tokens > 0 {
            parts.push(format!("cached {}", u.cached_tokens));
        }
        return parts.join(" · ");
    }
    let tps = if elapsed_ms > 0 {
        tokens as f64 / (elapsed_ms as f64 / 1000.0)
    } else {
        0.0
    };
    format!("{tokens} chunks · {elapsed_ms} ms · {tps:.1} tok/s")
}

#[derive(Debug, Clone)]
pub(crate) enum ChatStreamEvent {
    Reasoning(String),
    Content(String),
    Done {
        #[cfg_attr(not(feature = "tui"), allow(dead_code))]
        tokens: usize,
        #[cfg_attr(not(feature = "tui"), allow(dead_code))]
        elapsed_ms: u64,
        #[cfg_attr(not(feature = "tui"), allow(dead_code))]
        usage: Option<StreamUsage>,
    },
    Error(String),
}

#[derive(Debug, Clone, PartialEq)]
pub(crate) struct SseParsed {
    pub reasoning: Option<String>,
    pub content: Option<String>,
    pub usage: Option<StreamUsage>,
    pub done: bool,
}

fn parse_stream_usage(json: &Value) -> Option<StreamUsage> {
    let usage_obj = json.get("usage");
    let stats_obj = json.get("dubu_stats");
    let timings_obj = json.get("timings");
    if usage_obj.is_none() && stats_obj.is_none() && timings_obj.is_none() {
        return None;
    }
    let prompt_tokens = usage_obj
        .and_then(|u| u.get("prompt_tokens"))
        .or_else(|| stats_obj.and_then(|s| s.get("prompt_tokens")))
        .and_then(Value::as_u64)
        .unwrap_or(0) as usize;
    let completion_tokens = usage_obj
        .and_then(|u| u.get("completion_tokens"))
        .or_else(|| stats_obj.and_then(|s| s.get("generated_tokens")))
        .and_then(Value::as_u64)
        .unwrap_or(0) as usize;
    let cached_tokens = usage_obj
        .and_then(|u| u.pointer("/prompt_tokens_details/cached_tokens"))
        .or_else(|| stats_obj.and_then(|s| s.get("prefix_reused_tokens")))
        .or_else(|| timings_obj.and_then(|t| t.get("cache_n")))
        .and_then(Value::as_u64)
        .unwrap_or(0) as usize;
    let ttft_ms = stats_obj
        .and_then(|s| s.get("ttft_ms"))
        .or_else(|| timings_obj.and_then(|t| t.get("ttft_ms")))
        .or_else(|| timings_obj.and_then(|t| t.get("prompt_ms")))
        .and_then(Value::as_f64);
    let decode_tok_s = stats_obj
        .and_then(|s| s.get("decode_tok_s"))
        .or_else(|| timings_obj.and_then(|t| t.get("predicted_per_second")))
        .or_else(|| timings_obj.and_then(|t| t.get("decode_tok_s")))
        .and_then(Value::as_f64);
    let prefill_tok_s = stats_obj
        .and_then(|s| s.get("prefill_tok_s"))
        .or_else(|| timings_obj.and_then(|t| t.get("prompt_per_second")))
        .or_else(|| timings_obj.and_then(|t| t.get("prefill_tok_s")))
        .and_then(Value::as_f64);
    Some(StreamUsage {
        prompt_tokens,
        completion_tokens,
        cached_tokens,
        ttft_ms,
        decode_tok_s,
        prefill_tok_s,
    })
}

/// Parse and drain all complete newline-terminated SSE lines from `buf` without
/// allocating a temporary `Vec<u8>` per line.
pub(crate) fn parse_sse_buffer_lines<F>(buf: &mut Vec<u8>, mut on_parsed: F)
where
    F: FnMut(SseParsed),
{
    while let Some(nl) = buf.iter().position(|&b| b == b'\n') {
        let parsed = {
            let line = String::from_utf8_lossy(&buf[..=nl]);
            parse_sse_data_line(&line)
        };
        buf.drain(..=nl);
        on_parsed(parsed);
    }
}

/// Parse and clear a final SSE line that arrived without a trailing newline.
pub(crate) fn parse_sse_buffer_tail<F>(buf: &mut Vec<u8>, mut on_parsed: F)
where
    F: FnMut(SseParsed),
{
    if buf.is_empty() {
        return;
    }
    let parsed = parse_sse_data_line(&String::from_utf8_lossy(buf));
    buf.clear();
    on_parsed(parsed);
}

pub(crate) fn parse_sse_data_line(line: &str) -> SseParsed {
    let trimmed = line.trim();
    let Some(payload) = trimmed.strip_prefix("data:") else {
        return SseParsed {
            reasoning: None,
            content: None,
            usage: None,
            done: false,
        };
    };
    let data = payload.trim();
    if data == "[DONE]" {
        return SseParsed {
            reasoning: None,
            content: None,
            usage: None,
            done: true,
        };
    }
    let Ok(json) = serde_json::from_str::<Value>(data) else {
        return SseParsed {
            reasoning: None,
            content: None,
            usage: None,
            done: false,
        };
    };
    let usage = parse_stream_usage(&json);
    let delta = json
        .get("choices")
        .and_then(Value::as_array)
        .and_then(|arr| arr.first())
        .and_then(|c| c.get("delta"));
    let reasoning = delta
        .and_then(|d| d.get("reasoning_content"))
        .and_then(Value::as_str)
        .filter(|s| !s.is_empty())
        .map(str::to_owned);
    let content = delta
        .and_then(|d| d.get("content"))
        .and_then(Value::as_str)
        .filter(|s| !s.is_empty())
        .map(str::to_owned);
    SseParsed {
        reasoning,
        content,
        usage,
        done: false,
    }
}
