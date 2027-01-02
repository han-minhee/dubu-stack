use axum::http::StatusCode;
use serde_json::{Value, json};

#[derive(Debug, Clone, PartialEq)]
pub(crate) struct ToolCallDelta {
    pub(crate) index: usize,
    pub(crate) id: String,
    pub(crate) name: String,
    pub(crate) arguments: String,
    pub(crate) is_start: bool,
    pub(crate) is_end: bool,
}

#[derive(Debug, Clone)]
pub(crate) struct NormalizedToolDef {
    pub(crate) name: String,
    pub(crate) description: String,
    pub(crate) parameters: Value,
}

pub(crate) fn extract_tag_attr<'a>(attrs: &'a str, name: &str) -> Option<&'a str> {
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

fn value_to_args_string(v: Option<&Value>) -> String {
    match v {
        Some(Value::String(s)) => {
            if serde_json::from_str::<Value>(s).is_ok() {
                s.clone()
            } else {
                json!({ "raw": s }).to_string()
            }
        }
        Some(other) => other.to_string(),
        None => "{}".to_owned(),
    }
}

fn make_tool_call(id: String, name: &str, arguments: String) -> Value {
    json!({
        "id": id,
        "type": "function",
        "function": {
            "name": name,
            "arguments": arguments,
        }
    })
}

pub(crate) fn parse_minimax_tool_block(block: &str, idx_offset: usize) -> Vec<Value> {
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
        calls.push(make_tool_call(
            format!("call_minimax_{call_idx}"),
            name,
            Value::Object(args).to_string(),
        ));
        rest = &rest[(inv_end + "</invoke>".len()).min(rest.len())..];
    }
    if calls.is_empty()
        && let Ok(val) = serde_json::from_str::<Value>(block.trim())
        && let Some(name) = val.get("name").and_then(Value::as_str)
    {
        let args_str = value_to_args_string(val.get("arguments"));
        calls.push(make_tool_call(
            format!("call_minimax_{idx_offset}"),
            name,
            args_str,
        ));
    }
    calls
}

pub(crate) fn parse_hy4_tool_block(block: &str, idx_offset: usize) -> Vec<Value> {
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
            calls.push(make_tool_call(
                format!("call_hy4_{call_idx}"),
                name,
                Value::Object(args).to_string(),
            ));
        }
        let next_off = (call_end + CALL_CLOSE.len()).min(after_open.len());
        rest = &after_open[next_off..];
    }
    calls
}

/// Parse Qwen/Hermes `<tool_call>{"name":...,"arguments":{...}}</tool_call>` payloads,
/// falling back to Bailing/Ling-3 XML `<tool_call>NAME\n<arg_key>K</arg_key>\n<arg_value>V</arg_value>\n</tool_call>`.
pub(crate) fn parse_qwen_tool_block(block: &str, idx_offset: usize) -> Vec<Value> {
    let trimmed = block.trim();
    if trimmed.is_empty() {
        return Vec::new();
    }
    if let Ok(parsed) = serde_json::from_str::<Value>(trimmed) {
        let mut out = Vec::new();
        let items = match parsed {
            Value::Array(arr) => arr,
            other => vec![other],
        };
        for item in items {
            if let Some(name) = item.get("name").and_then(Value::as_str) {
                let id = item
                    .get("id")
                    .and_then(Value::as_str)
                    .filter(|s| !s.is_empty())
                    .map(str::to_owned)
                    .unwrap_or_else(|| format!("call_qwen_{}", idx_offset + out.len()));
                let args =
                    value_to_args_string(item.get("arguments").or_else(|| item.get("parameters")));
                out.push(make_tool_call(id, name, args));
            }
        }
        return out;
    }
    // Bailing / Ling-3 XML tool-call format inside `<tool_call>...</tool_call>`.
    if trimmed.contains("<arg_key>") {
        let name_end = trimmed.find("<arg_key>").unwrap_or(trimmed.len());
        let name = trimmed[..name_end].trim();
        let mut args = serde_json::Map::new();
        let mut p_rest = &trimmed[name_end..];
        while let Some(ks) = p_rest.find("<arg_key>") {
            let after_k = &p_rest[ks + "<arg_key>".len()..];
            let Some(ke) = after_k.find("</arg_key>") else {
                break;
            };
            let key = after_k[..ke].trim();
            let after_kc = &after_k[ke + "</arg_key>".len()..];
            let Some(vs) = after_kc.find("<arg_value>") else {
                break;
            };
            let after_v = &after_kc[vs + "<arg_value>".len()..];
            let ve = after_v.find("</arg_value>").unwrap_or(after_v.len());
            let raw_val = after_v[..ve].trim();
            let val = serde_json::from_str::<Value>(raw_val)
                .unwrap_or_else(|_| Value::String(raw_val.to_owned()));
            args.insert(key.to_owned(), val);
            let next_off = (ve + "</arg_value>".len()).min(after_v.len());
            p_rest = &after_v[next_off..];
        }
        if !name.is_empty() {
            return vec![make_tool_call(
                format!("call_ling3_{idx_offset}"),
                name,
                Value::Object(args).to_string(),
            )];
        }
    }
    Vec::new()
}

/// Parse Llama-3 `<|python_tag|>{"name":...,"parameters":{...}}` payloads.
pub(crate) fn parse_llama3_tool_block(block: &str, idx_offset: usize) -> Vec<Value> {
    let trimmed = block
        .trim()
        .trim_end_matches("<|eom_id|>")
        .trim_end_matches("<|eot_id|>")
        .trim();
    let Ok(val) = serde_json::from_str::<Value>(trimmed) else {
        return Vec::new();
    };
    let items = match val {
        Value::Array(arr) => arr,
        other => vec![other],
    };
    let mut out = Vec::new();
    for item in items {
        if let Some(name) = item.get("name").and_then(Value::as_str) {
            let args =
                value_to_args_string(item.get("parameters").or_else(|| item.get("arguments")));
            out.push(make_tool_call(
                format!("call_llama3_{}", idx_offset + out.len()),
                name,
                args,
            ));
        }
    }
    out
}

/// Parse Mistral `[TOOL_CALLS][{"name":...,"arguments":{...},"id":...}]` payloads.
pub(crate) fn parse_mistral_tool_block(block: &str, idx_offset: usize) -> Vec<Value> {
    let trimmed = block.trim();
    let json_slice = if let Some(start) = trimmed.find('[') {
        &trimmed[start..]
    } else if let Some(start) = trimmed.find('{') {
        &trimmed[start..]
    } else {
        return Vec::new();
    };
    let Ok(val) = serde_json::from_str::<Value>(json_slice) else {
        return Vec::new();
    };
    let items = match val {
        Value::Array(arr) => arr,
        other => vec![other],
    };
    let mut out = Vec::new();
    for item in items {
        if let Some(name) = item.get("name").and_then(Value::as_str) {
            let id = item
                .get("id")
                .and_then(Value::as_str)
                .filter(|s| !s.is_empty())
                .map(str::to_owned)
                .unwrap_or_else(|| format!("call_mistral_{}", idx_offset + out.len()));
            let args = value_to_args_string(item.get("arguments"));
            out.push(make_tool_call(id, name, args));
        }
    }
    out
}

fn extract_json_fence(s: &str) -> &str {
    let trimmed = s.trim();
    if let Some(after) = trimmed.strip_prefix("```json") {
        if let Some(end) = after.find("```") {
            return after[..end].trim();
        }
        return after.trim();
    }
    if let Some(after) = trimmed.strip_prefix("```") {
        if let Some(end) = after.find("```") {
            return after[..end].trim();
        }
        return after.trim();
    }
    trimmed
}

/// Parse DeepSeek `<｜tool▁calls▁begin｜>...<｜tool▁calls▁end｜>` (and ASCII variant).
pub(crate) fn parse_deepseek_tool_block(block: &str, idx_offset: usize) -> Vec<Value> {
    let mut out = Vec::new();
    let call_opens = ["<｜tool▁call▁begin｜>", "<|tool_call_begin|>"];
    let call_closes = ["<｜tool▁call▁end｜>", "<|tool_call_end|>"];
    let seps = ["<｜tool▁sep｜>", "<|tool_sep|>"];

    let mut rest = block.trim();
    while let Some((pos, open_len)) = call_opens
        .iter()
        .filter_map(|t| rest.find(t).map(|p| (p, t.len())))
        .min_by_key(|x| x.0)
    {
        let after_open = &rest[pos + open_len..];
        let end = call_closes
            .iter()
            .filter_map(|t| after_open.find(t))
            .min()
            .unwrap_or(after_open.len());
        let body = &after_open[..end];
        let close_len = call_closes
            .iter()
            .find(|t| after_open[end..].starts_with(**t))
            .map_or(0, |t| t.len());

        let (name_raw, args_raw) = if let Some((sp, sl)) = seps
            .iter()
            .filter_map(|t| body.find(t).map(|p| (p, t.len())))
            .min_by_key(|x| x.0)
        {
            let tail = &body[sp + sl..];
            if let Some(nl) = tail.find('\n') {
                (tail[..nl].trim(), tail[nl + 1..].trim())
            } else {
                (tail.trim(), "{}")
            }
        } else {
            ("", body)
        };
        let name = name_raw.trim_start_matches("function:").trim();
        let json_str = extract_json_fence(args_raw);
        if !name.is_empty() {
            let args_norm = serde_json::from_str::<Value>(json_str)
                .map(|v| v.to_string())
                .unwrap_or_else(|_| "{}".to_owned());
            out.push(make_tool_call(
                format!("call_deepseek_{}", idx_offset + out.len()),
                name,
                args_norm,
            ));
        }
        rest = &after_open[(end + close_len).min(after_open.len())..];
    }
    out
}

/// Parse Gemma 4 `<|tool_call>call:name{city:<|"|>Seoul<|"|>,days:2}<tool_call|>`.
pub(crate) fn parse_gemma4_tool_block(block: &str, idx_offset: usize) -> Vec<Value> {
    let trimmed = block.trim();
    let Some(after_call) = trimmed.strip_prefix("call:") else {
        return Vec::new();
    };
    let Some(brace_open) = after_call.find('{') else {
        return Vec::new();
    };
    let name = after_call[..brace_open].trim();
    if name.is_empty() {
        return Vec::new();
    }
    let inner = after_call[brace_open + 1..]
        .trim()
        .strip_suffix('}')
        .unwrap_or(after_call[brace_open + 1..].trim());
    let mut args = serde_json::Map::new();
    if !inner.trim().is_empty() {
        let mut s = inner;
        while !s.trim().is_empty() {
            s = s.trim_start().trim_start_matches(',').trim_start();
            let Some(colon) = s.find(':') else {
                break;
            };
            let key = s[..colon].trim().trim_matches('"').trim_matches('\'');
            let val_part = s[colon + 1..].trim_start();
            let (val, rest) = if let Some(after_q) = val_part.strip_prefix("<|\"|>") {
                if let Some(end_q) = after_q.find("<|\"|>") {
                    (
                        Value::String(after_q[..end_q].to_owned()),
                        &after_q[end_q + "<|\"|>".len()..],
                    )
                } else {
                    (Value::String(after_q.to_owned()), "")
                }
            } else if let Some(after_q) = val_part.strip_prefix('"') {
                if let Some(end_q) = after_q.find('"') {
                    (
                        Value::String(after_q[..end_q].to_owned()),
                        &after_q[end_q + 1..],
                    )
                } else {
                    (Value::String(after_q.to_owned()), "")
                }
            } else {
                let end = val_part.find(',').unwrap_or(val_part.len());
                let raw = val_part[..end].trim();
                let v = serde_json::from_str::<Value>(raw)
                    .unwrap_or_else(|_| Value::String(raw.to_owned()));
                (v, &val_part[end..])
            };
            if !key.is_empty() {
                args.insert(key.to_owned(), val);
            }
            s = rest;
        }
    }
    vec![make_tool_call(
        format!("call_gemma4_{idx_offset}"),
        name,
        Value::Object(args).to_string(),
    )]
}

pub(crate) fn parse_tool_block_for_tag(
    open_tag: &str,
    block: &str,
    idx_offset: usize,
) -> Vec<Value> {
    match open_tag {
        "<minimax:tool_call>" => parse_minimax_tool_block(block, idx_offset),
        "<tool_calls:opensource>" => parse_hy4_tool_block(block, idx_offset),
        "<tool_call>" => parse_qwen_tool_block(block, idx_offset),
        "<|python_tag|>" => parse_llama3_tool_block(block, idx_offset),
        "[TOOL_CALLS]" => parse_mistral_tool_block(block, idx_offset),
        "<｜tool▁calls▁begin｜>" | "<|tool_calls_begin|>" => {
            parse_deepseek_tool_block(block, idx_offset)
        }
        "<|tool_call>" => parse_gemma4_tool_block(block, idx_offset),
        _ => Vec::new(),
    }
}

pub(crate) fn normalize_tools(tools: Option<&[Value]>) -> Vec<NormalizedToolDef> {
    let Some(list) = tools else {
        return Vec::new();
    };
    let mut out = Vec::new();
    for item in list {
        if let Some(func) = item.get("function").and_then(Value::as_object) {
            if let Some(name) = func.get("name").and_then(Value::as_str) {
                out.push(NormalizedToolDef {
                    name: name.to_owned(),
                    description: func
                        .get("description")
                        .and_then(Value::as_str)
                        .unwrap_or("")
                        .to_owned(),
                    parameters: func
                        .get("parameters")
                        .cloned()
                        .unwrap_or_else(|| json!({"type": "object", "properties": {}})),
                });
            }
        } else if let Some(name) = item.get("name").and_then(Value::as_str) {
            let params = item
                .get("input_schema")
                .or_else(|| item.get("parameters"))
                .cloned()
                .unwrap_or_else(|| json!({"type": "object", "properties": {}}));
            out.push(NormalizedToolDef {
                name: name.to_owned(),
                description: item
                    .get("description")
                    .and_then(Value::as_str)
                    .unwrap_or("")
                    .to_owned(),
                parameters: params,
            });
        }
    }
    out
}

pub(crate) fn tool_choice_mode(choice: Option<&Value>) -> (&'static str, Option<String>) {
    match choice {
        None => ("auto", None),
        Some(Value::String(s)) => match s.as_str() {
            "none" => ("none", None),
            "required" | "any" => ("required", None),
            _ => ("auto", None),
        },
        Some(Value::Object(obj)) => {
            if let Some(t) = obj.get("type").and_then(Value::as_str) {
                match t {
                    "none" => ("none", None),
                    "any" | "required" => ("required", None),
                    "tool" => (
                        "named",
                        obj.get("name").and_then(Value::as_str).map(str::to_owned),
                    ),
                    "function" => {
                        let name = obj
                            .get("name")
                            .and_then(Value::as_str)
                            .or_else(|| {
                                obj.get("function")
                                    .and_then(|f| f.get("name"))
                                    .and_then(Value::as_str)
                            })
                            .map(str::to_owned);
                        ("named", name)
                    }
                    _ => ("auto", None),
                }
            } else {
                ("auto", None)
            }
        }
        _ => ("auto", None),
    }
}

pub(crate) fn build_tool_prompt_instruction(
    tools: &[NormalizedToolDef],
    tool_choice: Option<&Value>,
    parallel_tool_calls: Option<bool>,
) -> Option<String> {
    if tools.is_empty() {
        return None;
    }
    let (mode, forced_name) = tool_choice_mode(tool_choice);
    if mode == "none" {
        return None;
    }
    let defs: Vec<Value> = tools
        .iter()
        .map(|t| {
            json!({
                "name": t.name,
                "description": t.description,
                "parameters": t.parameters,
            })
        })
        .collect();
    let mut s = format!(
        "You have access to the following tools:\n{}\nTo call a tool, respond with <tool_call>{{\"name\": \"<tool_name>\", \"arguments\": {{...}}}}</tool_call>.",
        serde_json::to_string(&defs).unwrap_or_default()
    );
    match (mode, forced_name) {
        ("required", _) => s.push_str("\nYou must call at least one tool in this response."),
        ("named", Some(name)) => s.push_str(&format!(
            "\nYou must call the tool named \"{name}\" in this response."
        )),
        _ => {}
    }
    if parallel_tool_calls == Some(false) {
        s.push_str("\nEmit at most one tool call per turn.");
    }
    Some(s)
}

pub(crate) fn validate_response_format(
    fmt: Option<&Value>,
) -> Result<Option<String>, (StatusCode, String)> {
    let Some(val) = fmt else {
        return Ok(None);
    };
    let Some(obj) = val.as_object() else {
        return Err((
            StatusCode::BAD_REQUEST,
            "response_format must be a JSON object".to_owned(),
        ));
    };
    let Some(kind) = obj.get("type").and_then(Value::as_str) else {
        return Err((
            StatusCode::BAD_REQUEST,
            "response_format.type is required".to_owned(),
        ));
    };
    match kind {
        "text" => Ok(None),
        "json_object" => Ok(Some(
            "Respond with a single valid JSON object only, with no markdown fences or extra prose."
                .to_owned(),
        )),
        "json_schema" => {
            let Some(js) = obj.get("json_schema").and_then(Value::as_object) else {
                return Err((
                    StatusCode::BAD_REQUEST,
                    "response_format.json_schema must be an object".to_owned(),
                ));
            };
            let Some(schema) = js.get("schema").filter(|s| s.is_object()) else {
                return Err((
                    StatusCode::BAD_REQUEST,
                    "response_format.json_schema.schema must be a JSON object".to_owned(),
                ));
            };
            let name = js.get("name").and_then(Value::as_str).unwrap_or("response");
            let strict = js.get("strict").and_then(Value::as_bool).unwrap_or(false);
            let strict_note = if strict {
                " Include all required fields and omit any properties not declared in the schema."
            } else {
                ""
            };
            Ok(Some(format!(
                "Respond ONLY with valid JSON conforming strictly to schema \"{name}\": {schema}.{strict_note}"
            )))
        }
        other => Err((
            StatusCode::BAD_REQUEST,
            format!("unsupported response_format.type '{other}'"),
        )),
    }
}

/// Buffers incomplete trailing UTF-8 byte sequences across streaming chunks.
#[derive(Default)]
pub(crate) struct Utf8StreamGuard {
    pending: Vec<u8>,
}

impl Utf8StreamGuard {
    pub(crate) fn push_bytes(&mut self, bytes: &[u8], flush: bool) -> String {
        self.pending.extend_from_slice(bytes);
        let mut out = String::new();
        loop {
            match std::str::from_utf8(&self.pending) {
                Ok(valid) => {
                    out.push_str(valid);
                    self.pending.clear();
                    break;
                }
                Err(err) => {
                    let valid_up_to = err.valid_up_to();
                    if valid_up_to > 0 {
                        if let Ok(prefix) = std::str::from_utf8(&self.pending[..valid_up_to]) {
                            out.push_str(prefix);
                        }
                        self.pending.drain(..valid_up_to);
                    }
                    if let Some(err_len) = err.error_len() {
                        out.push('\u{FFFD}');
                        self.pending.drain(..err_len.min(self.pending.len()));
                    } else {
                        if flush && !self.pending.is_empty() {
                            out.push('\u{FFFD}');
                            self.pending.clear();
                        }
                        break;
                    }
                }
            }
        }
        out
    }

    pub(crate) fn push_str(&mut self, s: &str, flush: bool) -> String {
        if self.pending.is_empty() && !s.contains('\u{FFFD}') {
            return s.to_owned();
        }
        self.push_bytes(s.as_bytes(), flush)
    }
}
