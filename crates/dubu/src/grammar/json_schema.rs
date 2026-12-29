//! Pure-Rust incremental JSON and JSON Schema pushdown automaton with jump-forward support.

use crate::grammar::{GrammarError, Result};
use serde_json::Value;
use std::collections::BTreeSet;
use std::sync::Arc;

const MAX_ACTIVE_BRANCHES: usize = 64;
const MAX_SCHEMA_DEPTH: usize = 32;

#[derive(Debug, Clone)]
enum SchemaNode {
    AnyJson,
    Null,
    Bool,
    Integer,
    Number,
    String,
    Literal(Vec<u8>),
    Array {
        item: Option<usize>,
    },
    Object {
        properties: Vec<(String, usize)>,
        required: Vec<usize>,
        additional: AdditionalProps,
        ordered_strict: bool,
    },
    Union(Vec<usize>),
}

#[derive(Debug, Clone)]
enum AdditionalProps {
    AllowAny,
    Forbid,
    Schema(usize),
}

#[derive(Debug, Clone)]
struct SchemaIr {
    nodes: Vec<SchemaNode>,
    root: usize,
}

#[derive(Debug, Clone, PartialEq, Eq, PartialOrd, Ord, Hash)]
enum Frame {
    Value(usize),
    AfterWsValue(usize),
    Literal {
        target: Vec<u8>,
        pos: usize,
    },
    StringBody {
        escaped: bool,
        hex_rem: u8,
    },
    Number(NumPhase),
    ArrayStart {
        item: Option<usize>,
    },
    ArrayAfterItem {
        item: Option<usize>,
    },
    ArrayNeedItem {
        item: Option<usize>,
    },
    ObjectStart {
        node: usize,
        seen_mask: u64,
        req_cursor: usize,
    },
    ObjectNeedKey {
        node: usize,
        seen_mask: u64,
        req_cursor: usize,
        allow_close: bool,
    },
    ObjectKeyMatch {
        node: usize,
        seen_mask: u64,
        req_cursor: usize,
        typed: Vec<u8>,
        escaped: bool,
        hex_rem: u8,
        exact_prop: Option<usize>,
    },
    ObjectNeedColon {
        node: usize,
        seen_mask: u64,
        req_cursor: usize,
        val_node: Option<usize>,
    },
    ObjectNeedValue {
        node: usize,
        seen_mask: u64,
        req_cursor: usize,
        val_node: Option<usize>,
    },
    ObjectAfterValue {
        node: usize,
        seen_mask: u64,
        req_cursor: usize,
    },
    ExactBytes {
        bytes: Vec<u8>,
        pos: usize,
    },
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash)]
enum NumPhase {
    Start { integer_only: bool },
    AfterSign { integer_only: bool },
    Zero { integer_only: bool },
    IntDigits { integer_only: bool },
    FracStart,
    FracDigits,
    ExpStart,
    ExpSign,
    ExpDigits,
}

#[derive(Debug, Clone, PartialEq, Eq, PartialOrd, Ord, Hash)]
struct BranchState {
    /// Stack of frames; top of stack is `last()`.
    stack: Vec<Frame>,
}

/// Compiled incremental JSON / JSON Schema constraint automaton.
#[derive(Debug, Clone)]
pub struct JsonSchemaState {
    ir: Arc<SchemaIr>,
    branches: Vec<BranchState>,
    accepted_complete: bool,
}

impl JsonSchemaState {
    pub fn compile(schema: &Value, strict: bool) -> Result<Self> {
        let mut nodes = Vec::new();
        let root = compile_node(schema, schema, strict, 0, &mut nodes)?;
        let ir = Arc::new(SchemaIr { nodes, root });
        let init_frame = if strict {
            Frame::Value(root)
        } else {
            Frame::AfterWsValue(root)
        };
        let init = BranchState {
            stack: vec![init_frame],
        };
        let mut st = Self {
            ir,
            branches: vec![init],
            accepted_complete: false,
        };
        st.normalize();
        Ok(st)
    }

    pub fn is_accepting(&self) -> bool {
        self.accepted_complete || self.branches.iter().any(branch_is_accepting)
    }

    pub fn allowed_first_bytes(&self) -> [bool; 256] {
        let mut out = [false; 256];
        if self.accepted_complete {
            for &ws in b" \t\r\n" {
                out[ws as usize] = true;
            }
        }
        for b in &self.branches {
            collect_branch_first_bytes(&self.ir, b, &mut out);
        }
        out
    }

    pub fn feed_bytes(&mut self, bytes: &[u8]) -> Result<()> {
        for &byte in bytes {
            let mut next = Vec::new();
            let mut next_accept_ws = false;
            if self.accepted_complete && is_json_ws(byte) {
                next_accept_ws = true;
            }
            for br in &self.branches {
                step_branch(&self.ir, br, byte, &mut next, &mut next_accept_ws);
            }
            if next.is_empty() && !next_accept_ws {
                return Err(GrammarError::InvalidSchema(format!(
                    "byte 0x{byte:02x} rejected by JSON schema"
                )));
            }
            self.branches = next;
            self.accepted_complete = next_accept_ws;
            self.normalize();
        }
        Ok(())
    }

    /// Return the longest deterministic literal suffix forced from the current state.
    pub fn deterministic_suffix(&self, max_len: usize) -> Option<String> {
        let mut cur = self.clone();
        let mut out = Vec::new();
        while out.len() < max_len {
            if cur.is_accepting() {
                break;
            }
            let allowed = cur.allowed_first_bytes();
            let mut single: Option<u8> = None;
            let mut count = 0usize;
            for (b, &ok) in allowed.iter().enumerate() {
                if ok {
                    single = Some(b as u8);
                    count += 1;
                    if count > 1 {
                        break;
                    }
                }
            }
            if count != 1 {
                break;
            }
            let b = single?;
            if cur.feed_bytes(&[b]).is_err() {
                break;
            }
            out.push(b);
        }
        if out.is_empty() {
            None
        } else {
            String::from_utf8(out).ok()
        }
    }

    fn normalize(&mut self) {
        let mut expanded = Vec::new();
        let mut stack = std::mem::take(&mut self.branches);
        let mut seen = BTreeSet::new();
        while let Some(mut br) = stack.pop() {
            if br.stack.is_empty() {
                self.accepted_complete = true;
                continue;
            }
            let top = br.stack.last().cloned().unwrap();
            match top {
                Frame::Value(node_id) => {
                    br.stack.pop();
                    match &self.ir.nodes[node_id] {
                        SchemaNode::Union(children) => {
                            for &child in children {
                                let mut sub = br.clone();
                                sub.stack.push(Frame::Value(child));
                                stack.push(sub);
                            }
                        }
                        SchemaNode::AnyJson => {
                            for lit in [b"null".as_slice(), b"true".as_slice(), b"false".as_slice()]
                            {
                                let mut sub = br.clone();
                                sub.stack.push(Frame::Literal {
                                    target: lit.to_vec(),
                                    pos: 0,
                                });
                                stack.push(sub);
                            }
                            let mut s = br.clone();
                            s.stack.push(Frame::ExactBytes {
                                bytes: vec![b'"'],
                                pos: 0,
                            });
                            let mut s_full = s.clone();
                            s_full.stack.pop();
                            s_full.stack.push(Frame::StringBody {
                                escaped: false,
                                hex_rem: 0,
                            });
                            s_full.stack.push(Frame::ExactBytes {
                                bytes: vec![b'"'],
                                pos: 0,
                            });
                            stack.push(s_full);

                            let mut n = br.clone();
                            n.stack.push(Frame::Number(NumPhase::Start {
                                integer_only: false,
                            }));
                            stack.push(n);

                            let mut a = br.clone();
                            a.stack.push(Frame::ArrayStart { item: None });
                            stack.push(a);

                            let mut o = br;
                            o.stack.push(Frame::ObjectStart {
                                node: node_id,
                                seen_mask: 0,
                                req_cursor: 0,
                            });
                            stack.push(o);
                        }
                        SchemaNode::Null => {
                            br.stack.push(Frame::Literal {
                                target: b"null".to_vec(),
                                pos: 0,
                            });
                            if seen.insert(br.clone()) && expanded.len() < MAX_ACTIVE_BRANCHES {
                                expanded.push(br);
                            }
                        }
                        SchemaNode::Bool => {
                            for lit in [b"true".as_slice(), b"false".as_slice()] {
                                let mut sub = br.clone();
                                sub.stack.push(Frame::Literal {
                                    target: lit.to_vec(),
                                    pos: 0,
                                });
                                if seen.insert(sub.clone()) && expanded.len() < MAX_ACTIVE_BRANCHES
                                {
                                    expanded.push(sub);
                                }
                            }
                        }
                        SchemaNode::Integer => {
                            br.stack
                                .push(Frame::Number(NumPhase::Start { integer_only: true }));
                            if seen.insert(br.clone()) && expanded.len() < MAX_ACTIVE_BRANCHES {
                                expanded.push(br);
                            }
                        }
                        SchemaNode::Number => {
                            br.stack.push(Frame::Number(NumPhase::Start {
                                integer_only: false,
                            }));
                            if seen.insert(br.clone()) && expanded.len() < MAX_ACTIVE_BRANCHES {
                                expanded.push(br);
                            }
                        }
                        SchemaNode::String => {
                            br.stack.push(Frame::StringBody {
                                escaped: false,
                                hex_rem: 0,
                            });
                            br.stack.push(Frame::ExactBytes {
                                bytes: vec![b'"'],
                                pos: 0,
                            });
                            if seen.insert(br.clone()) && expanded.len() < MAX_ACTIVE_BRANCHES {
                                expanded.push(br);
                            }
                        }
                        SchemaNode::Literal(target) => {
                            br.stack.push(Frame::Literal {
                                target: target.clone(),
                                pos: 0,
                            });
                            if seen.insert(br.clone()) && expanded.len() < MAX_ACTIVE_BRANCHES {
                                expanded.push(br);
                            }
                        }
                        SchemaNode::Array { item } => {
                            br.stack.push(Frame::ArrayStart { item: *item });
                            if seen.insert(br.clone()) && expanded.len() < MAX_ACTIVE_BRANCHES {
                                expanded.push(br);
                            }
                        }
                        SchemaNode::Object { .. } => {
                            br.stack.push(Frame::ObjectStart {
                                node: node_id,
                                seen_mask: 0,
                                req_cursor: 0,
                            });
                            if seen.insert(br.clone()) && expanded.len() < MAX_ACTIVE_BRANCHES {
                                expanded.push(br);
                            }
                        }
                    }
                }
                _ => {
                    if seen.insert(br.clone()) && expanded.len() < MAX_ACTIVE_BRANCHES {
                        expanded.push(br);
                    }
                }
            }
        }
        self.branches = expanded;
    }
}

fn compile_node(
    root_schema: &Value,
    schema: &Value,
    strict: bool,
    depth: usize,
    nodes: &mut Vec<SchemaNode>,
) -> Result<usize> {
    if depth > MAX_SCHEMA_DEPTH {
        return Err(GrammarError::InvalidSchema(
            "schema nesting depth exceeded limit".into(),
        ));
    }
    let Some(obj) = schema.as_object() else {
        if let Some(b) = schema.as_bool() {
            return if b {
                Ok(push_node(nodes, SchemaNode::AnyJson))
            } else {
                Err(GrammarError::InvalidSchema(
                    "boolean false schema is unsatisfiable".into(),
                ))
            };
        }
        return Err(GrammarError::InvalidSchema(
            "schema must be an object or boolean".into(),
        ));
    };

    // Resolve local JSON pointer `#/$defs/...` or `#/definitions/...`.
    if let Some(Value::String(ref_ptr)) = obj.get("$ref") {
        let target = resolve_json_pointer(root_schema, ref_ptr).ok_or_else(|| {
            GrammarError::InvalidSchema(format!("unresolved local $ref '{ref_ptr}'"))
        })?;
        return compile_node(root_schema, target, strict, depth + 1, nodes);
    }

    if let Some(const_val) = obj.get("const") {
        let lit = serde_json::to_vec(const_val)
            .map_err(|e| GrammarError::InvalidSchema(e.to_string()))?;
        return Ok(push_node(nodes, SchemaNode::Literal(lit)));
    }

    if let Some(Value::Array(enum_vals)) = obj.get("enum") {
        if enum_vals.is_empty() {
            return Err(GrammarError::InvalidSchema("enum must not be empty".into()));
        }
        let mut children = Vec::with_capacity(enum_vals.len());
        for v in enum_vals {
            let lit =
                serde_json::to_vec(v).map_err(|e| GrammarError::InvalidSchema(e.to_string()))?;
            children.push(push_node(nodes, SchemaNode::Literal(lit)));
        }
        return Ok(if children.len() == 1 {
            children[0]
        } else {
            push_node(nodes, SchemaNode::Union(children))
        });
    }

    for union_key in ["anyOf", "oneOf"] {
        if let Some(Value::Array(variants)) = obj.get(union_key) {
            if variants.is_empty() {
                return Err(GrammarError::InvalidSchema(format!(
                    "{union_key} must not be empty"
                )));
            }
            let mut children = Vec::with_capacity(variants.len());
            for v in variants {
                children.push(compile_node(root_schema, v, strict, depth + 1, nodes)?);
            }
            return Ok(if children.len() == 1 {
                children[0]
            } else {
                push_node(nodes, SchemaNode::Union(children))
            });
        }
    }

    if let Some(type_val) = obj.get("type") {
        match type_val {
            Value::String(t) => {
                return compile_typed_node(root_schema, obj, t, strict, depth, nodes);
            }
            Value::Array(types) => {
                if types.is_empty() {
                    return Err(GrammarError::InvalidSchema(
                        "type array must not be empty".into(),
                    ));
                }
                let mut children = Vec::with_capacity(types.len());
                for tv in types {
                    let Some(t) = tv.as_str() else {
                        return Err(GrammarError::InvalidSchema(
                            "type array elements must be strings".into(),
                        ));
                    };
                    children.push(compile_typed_node(
                        root_schema,
                        obj,
                        t,
                        strict,
                        depth,
                        nodes,
                    )?);
                }
                return Ok(if children.len() == 1 {
                    children[0]
                } else {
                    push_node(nodes, SchemaNode::Union(children))
                });
            }
            _ => {
                return Err(GrammarError::InvalidSchema(
                    "type must be a string or array of strings".into(),
                ));
            }
        }
    }

    if obj.contains_key("properties") || obj.contains_key("required") {
        return compile_typed_node(root_schema, obj, "object", strict, depth, nodes);
    }
    if obj.contains_key("items") {
        return compile_typed_node(root_schema, obj, "array", strict, depth, nodes);
    }

    Ok(push_node(nodes, SchemaNode::AnyJson))
}

fn compile_typed_node(
    root_schema: &Value,
    obj: &serde_json::Map<String, Value>,
    type_name: &str,
    strict: bool,
    depth: usize,
    nodes: &mut Vec<SchemaNode>,
) -> Result<usize> {
    match type_name {
        "null" => Ok(push_node(nodes, SchemaNode::Null)),
        "boolean" => Ok(push_node(nodes, SchemaNode::Bool)),
        "integer" => Ok(push_node(nodes, SchemaNode::Integer)),
        "number" => Ok(push_node(nodes, SchemaNode::Number)),
        "string" => Ok(push_node(nodes, SchemaNode::String)),
        "array" => {
            let item = match obj.get("items") {
                Some(it) => Some(compile_node(root_schema, it, strict, depth + 1, nodes)?),
                None => None,
            };
            Ok(push_node(nodes, SchemaNode::Array { item }))
        }
        "object" => {
            let mut properties = Vec::new();
            if let Some(Value::Object(props_map)) = obj.get("properties") {
                for (name, prop_schema) in props_map {
                    let pid = compile_node(root_schema, prop_schema, strict, depth + 1, nodes)?;
                    properties.push((name.clone(), pid));
                }
            }
            if properties.len() > 64 {
                return Err(GrammarError::InvalidSchema(
                    "objects with >64 properties are not yet supported".into(),
                ));
            }
            let mut required = Vec::new();
            if let Some(Value::Array(req_arr)) = obj.get("required") {
                for rv in req_arr {
                    let Some(rname) = rv.as_str() else {
                        return Err(GrammarError::InvalidSchema(
                            "required entries must be strings".into(),
                        ));
                    };
                    if let Some(idx) = properties.iter().position(|(k, _)| k == rname) {
                        if !required.contains(&idx) {
                            required.push(idx);
                        }
                    } else if strict {
                        return Err(GrammarError::InvalidSchema(format!(
                            "required property '{rname}' missing from properties"
                        )));
                    }
                }
            }
            let additional = match obj.get("additionalProperties") {
                Some(Value::Bool(false)) => AdditionalProps::Forbid,
                Some(Value::Bool(true)) => AdditionalProps::AllowAny,
                Some(sub) => AdditionalProps::Schema(compile_node(
                    root_schema,
                    sub,
                    strict,
                    depth + 1,
                    nodes,
                )?),
                None => {
                    if strict && !properties.is_empty() {
                        AdditionalProps::Forbid
                    } else {
                        AdditionalProps::AllowAny
                    }
                }
            };
            let ordered_strict = strict
                && !required.is_empty()
                && required.len() == properties.len()
                && matches!(additional, AdditionalProps::Forbid);
            Ok(push_node(
                nodes,
                SchemaNode::Object {
                    properties,
                    required,
                    additional,
                    ordered_strict,
                },
            ))
        }
        other => Err(GrammarError::InvalidSchema(format!(
            "unsupported JSON schema type '{other}'"
        ))),
    }
}

fn resolve_json_pointer<'a>(root: &'a Value, ptr: &str) -> Option<&'a Value> {
    let path = ptr.strip_prefix("#/")?;
    let mut cur = root;
    for raw_seg in path.split('/') {
        let seg = raw_seg.replace("~1", "/").replace("~0", "~");
        cur = cur.get(&seg)?;
    }
    Some(cur)
}

fn push_node(nodes: &mut Vec<SchemaNode>, node: SchemaNode) -> usize {
    let id = nodes.len();
    nodes.push(node);
    id
}

fn is_json_ws(b: u8) -> bool {
    matches!(b, b' ' | b'\t' | b'\r' | b'\n')
}

fn branch_is_accepting(br: &BranchState) -> bool {
    match br.stack.as_slice() {
        [] => true,
        [Frame::Number(p)] => num_is_accepting(*p),
        _ => false,
    }
}

fn num_is_accepting(phase: NumPhase) -> bool {
    matches!(
        phase,
        NumPhase::Zero { .. }
            | NumPhase::IntDigits { .. }
            | NumPhase::FracDigits
            | NumPhase::ExpDigits
    )
}

fn collect_branch_first_bytes(ir: &Arc<SchemaIr>, br: &BranchState, out: &mut [bool; 256]) {
    let Some(top) = br.stack.last() else {
        return;
    };
    match top {
        Frame::AfterWsValue(node) => {
            for &ws in b" \t\r\n" {
                out[ws as usize] = true;
            }
            let mut probe = br.clone();
            probe.stack.pop();
            probe.stack.push(Frame::Value(*node));
            let mut tmp = JsonSchemaState {
                ir: Arc::clone(ir),
                branches: vec![probe],
                accepted_complete: false,
            };
            tmp.normalize();
            for sub in &tmp.branches {
                collect_branch_first_bytes(ir, sub, out);
            }
        }
        Frame::Value(_) => {}
        Frame::Literal { target, pos } => {
            if let Some(&b) = target.get(*pos) {
                out[b as usize] = true;
            }
        }
        Frame::ExactBytes { bytes, pos } => {
            if let Some(&b) = bytes.get(*pos) {
                out[b as usize] = true;
            }
        }
        Frame::StringBody { escaped, hex_rem } => {
            if *hex_rem > 0 {
                for b in b'0'..=b'9' {
                    out[b as usize] = true;
                }
                for b in b'a'..=b'f' {
                    out[b as usize] = true;
                }
                for b in b'A'..=b'F' {
                    out[b as usize] = true;
                }
            } else if *escaped {
                for &b in b"\"\\/bfnrtu" {
                    out[b as usize] = true;
                }
            } else {
                for (b, slot) in out.iter_mut().enumerate() {
                    if b >= 0x20 {
                        *slot = true;
                    }
                }
            }
        }
        Frame::Number(phase) => {
            collect_num_first_bytes(*phase, out);
            if num_is_accepting(*phase) {
                let mut rest = br.clone();
                rest.stack.pop();
                collect_branch_first_bytes(ir, &rest, out);
            }
        }
        Frame::ArrayStart { item } => {
            out[b'[' as usize] = true;
            let _ = item;
        }
        Frame::ArrayNeedItem { item } => {
            for &ws in b" \t\r\n" {
                out[ws as usize] = true;
            }
            let node = item.unwrap_or_else(|| any_node_fallback(ir));
            let mut probe = br.clone();
            probe.stack.pop();
            probe.stack.push(Frame::Value(node));
            let mut tmp = JsonSchemaState {
                ir: Arc::clone(ir),
                branches: vec![probe],
                accepted_complete: false,
            };
            tmp.normalize();
            for sub in &tmp.branches {
                collect_branch_first_bytes(ir, sub, out);
            }
            // Empty array check only right after '[' is handled via Object/Array transitions.
        }
        Frame::ArrayAfterItem { .. } => {
            for &ws in b" \t\r\n," {
                out[ws as usize] = true;
            }
            out[b']' as usize] = true;
        }
        Frame::ObjectStart { .. } => {
            out[b'{' as usize] = true;
        }
        Frame::ObjectNeedKey {
            node,
            seen_mask,
            req_cursor,
            allow_close,
        } => {
            if let Some(SchemaNode::Object {
                properties,
                required,
                additional,
                ordered_strict,
            }) = ir.nodes.get(*node)
            {
                if *ordered_strict {
                    if let Some(&prop_idx) = required.get(*req_cursor) {
                        if let Some((k, _)) = properties.get(prop_idx) {
                            let expected = format!("\"{}\":", escape_json_key(k));
                            if let Some(&b) = expected.as_bytes().first() {
                                out[b as usize] = true;
                            }
                        }
                    } else if *allow_close {
                        out[b'}' as usize] = true;
                    }
                } else {
                    let all_req_done = required.iter().all(|&idx| (seen_mask >> idx) & 1 == 1);
                    if all_req_done && *allow_close {
                        out[b'}' as usize] = true;
                    }
                    let has_more_named = (0..properties.len()).any(|i| (seen_mask >> i) & 1 == 0);
                    if has_more_named || !matches!(additional, AdditionalProps::Forbid) {
                        out[b'"' as usize] = true;
                    }
                }
            }
        }
        Frame::ObjectKeyMatch {
            node,
            seen_mask,
            typed,
            escaped,
            hex_rem,
            ..
        } => {
            if *hex_rem > 0 {
                for b in b'0'..=b'9' {
                    out[b as usize] = true;
                }
                for b in b'a'..=b'f' {
                    out[b as usize] = true;
                }
                for b in b'A'..=b'F' {
                    out[b as usize] = true;
                }
                return;
            }
            if *escaped {
                for &b in b"\"\\/bfnrtu" {
                    out[b as usize] = true;
                }
                return;
            }
            if let Some(SchemaNode::Object {
                properties,
                additional,
                ..
            }) = ir.nodes.get(*node)
            {
                if matches!(additional, AdditionalProps::Forbid) {
                    for (idx, (name, _)) in properties.iter().enumerate() {
                        if (seen_mask >> idx) & 1 == 1 {
                            continue;
                        }
                        if name.as_bytes().starts_with(typed) {
                            if let Some(&next_b) = name.as_bytes().get(typed.len()) {
                                out[next_b as usize] = true;
                            } else {
                                out[b'"' as usize] = true;
                            }
                        }
                    }
                } else {
                    for (b, slot) in out.iter_mut().enumerate() {
                        if b >= 0x20 {
                            *slot = true;
                        }
                    }
                }
            }
        }
        Frame::ObjectNeedColon { .. } => {
            out[b':' as usize] = true;
        }
        Frame::ObjectNeedValue { val_node, .. } => {
            let node = val_node.unwrap_or_else(|| any_node_fallback(ir));
            let mut probe = br.clone();
            probe.stack.pop();
            probe.stack.push(Frame::AfterWsValue(node));
            let mut tmp = JsonSchemaState {
                ir: Arc::clone(ir),
                branches: vec![probe],
                accepted_complete: false,
            };
            tmp.normalize();
            for sub in &tmp.branches {
                collect_branch_first_bytes(ir, sub, out);
            }
        }
        Frame::ObjectAfterValue {
            node,
            seen_mask,
            req_cursor,
        } => {
            if let Some(SchemaNode::Object {
                properties,
                required,
                additional,
                ordered_strict,
            }) = ir.nodes.get(*node)
            {
                if *ordered_strict {
                    if *req_cursor < required.len() {
                        out[b',' as usize] = true;
                    } else {
                        out[b'}' as usize] = true;
                    }
                } else {
                    let all_req_done = required.iter().all(|&idx| (seen_mask >> idx) & 1 == 1);
                    if all_req_done {
                        out[b'}' as usize] = true;
                    }
                    let has_more_named = (0..properties.len()).any(|i| (seen_mask >> i) & 1 == 0);
                    if has_more_named || !matches!(additional, AdditionalProps::Forbid) {
                        out[b',' as usize] = true;
                    }
                }
            }
        }
    }
}

fn any_node_fallback(ir: &SchemaIr) -> usize {
    ir.nodes
        .iter()
        .position(|n| matches!(n, SchemaNode::AnyJson))
        .unwrap_or(ir.root)
}

fn collect_num_first_bytes(phase: NumPhase, out: &mut [bool; 256]) {
    match phase {
        NumPhase::Start { .. } => {
            out[b'-' as usize] = true;
            for b in b'0'..=b'9' {
                out[b as usize] = true;
            }
        }
        NumPhase::AfterSign { .. } | NumPhase::FracStart | NumPhase::ExpDigits => {
            for b in b'0'..=b'9' {
                out[b as usize] = true;
            }
        }
        NumPhase::Zero { integer_only } => {
            if !integer_only {
                out[b'.' as usize] = true;
                out[b'e' as usize] = true;
                out[b'E' as usize] = true;
            }
        }
        NumPhase::IntDigits { integer_only } => {
            for b in b'0'..=b'9' {
                out[b as usize] = true;
            }
            if !integer_only {
                out[b'.' as usize] = true;
                out[b'e' as usize] = true;
                out[b'E' as usize] = true;
            }
        }
        NumPhase::FracDigits => {
            for b in b'0'..=b'9' {
                out[b as usize] = true;
            }
            out[b'e' as usize] = true;
            out[b'E' as usize] = true;
        }
        NumPhase::ExpStart => {
            out[b'+' as usize] = true;
            out[b'-' as usize] = true;
            for b in b'0'..=b'9' {
                out[b as usize] = true;
            }
        }
        NumPhase::ExpSign => {
            for b in b'0'..=b'9' {
                out[b as usize] = true;
            }
        }
    }
}

fn step_branch(
    ir: &Arc<SchemaIr>,
    br: &BranchState,
    byte: u8,
    out: &mut Vec<BranchState>,
    accept_ws: &mut bool,
) {
    let Some(top) = br.stack.last().cloned() else {
        if is_json_ws(byte) {
            *accept_ws = true;
        }
        return;
    };
    let mut base = br.clone();
    base.stack.pop();

    match top {
        Frame::AfterWsValue(node) => {
            if is_json_ws(byte) {
                out.push(br.clone());
                return;
            }
            let mut probe = base;
            probe.stack.push(Frame::Value(node));
            let mut tmp = JsonSchemaState {
                ir: Arc::clone(ir),
                branches: vec![probe],
                accepted_complete: false,
            };
            tmp.normalize();
            for sub in &tmp.branches {
                step_branch(ir, sub, byte, out, accept_ws);
            }
        }
        Frame::Value(_) => {}
        Frame::Literal { target, pos } => {
            if target.get(pos) == Some(&byte) {
                if pos + 1 == target.len() {
                    if base.stack.is_empty() {
                        *accept_ws = true;
                    } else {
                        out.push(base);
                    }
                } else {
                    base.stack.push(Frame::Literal {
                        target,
                        pos: pos + 1,
                    });
                    out.push(base);
                }
            }
        }
        Frame::ExactBytes { bytes, pos } => {
            if bytes.get(pos) == Some(&byte) {
                if pos + 1 == bytes.len() {
                    if base.stack.is_empty() {
                        *accept_ws = true;
                    } else {
                        out.push(base);
                    }
                } else {
                    base.stack.push(Frame::ExactBytes {
                        bytes,
                        pos: pos + 1,
                    });
                    out.push(base);
                }
            }
        }
        Frame::StringBody { escaped, hex_rem } => {
            if hex_rem > 0 {
                if byte.is_ascii_hexdigit() {
                    base.stack.push(Frame::StringBody {
                        escaped: false,
                        hex_rem: hex_rem - 1,
                    });
                    out.push(base);
                }
            } else if escaped {
                match byte {
                    b'"' | b'\\' | b'/' | b'b' | b'f' | b'n' | b'r' | b't' => {
                        base.stack.push(Frame::StringBody {
                            escaped: false,
                            hex_rem: 0,
                        });
                        out.push(base);
                    }
                    b'u' => {
                        base.stack.push(Frame::StringBody {
                            escaped: false,
                            hex_rem: 4,
                        });
                        out.push(base);
                    }
                    _ => {}
                }
            } else if byte == b'"' {
                if base.stack.is_empty() {
                    *accept_ws = true;
                } else {
                    out.push(base);
                }
            } else if byte == b'\\' {
                base.stack.push(Frame::StringBody {
                    escaped: true,
                    hex_rem: 0,
                });
                out.push(base);
            } else if byte >= 0x20 {
                base.stack.push(Frame::StringBody {
                    escaped: false,
                    hex_rem: 0,
                });
                out.push(base);
            }
        }
        Frame::Number(phase) => {
            if let Some(next_phase) = step_num(phase, byte) {
                base.stack.push(Frame::Number(next_phase));
                out.push(base);
            } else if num_is_accepting(phase) {
                // Number terminated before `byte`; re-dispatch `byte` to parent frame.
                step_branch(ir, &base, byte, out, accept_ws);
            }
        }
        Frame::ArrayStart { item } => {
            if byte == b'[' {
                // Allow either immediate `]` or first element.
                let mut empty_br = base.clone();
                empty_br.stack.push(Frame::ExactBytes {
                    bytes: vec![b']'],
                    pos: 0,
                });
                out.push(empty_br);

                base.stack.push(Frame::ArrayAfterItem { item });
                base.stack.push(Frame::AfterWsValue(
                    item.unwrap_or_else(|| any_node_fallback(ir)),
                ));
                out.push(base);
            }
        }
        Frame::ArrayNeedItem { item } => {
            if is_json_ws(byte) {
                out.push(br.clone());
                return;
            }
            let node = item.unwrap_or_else(|| any_node_fallback(ir));
            let mut probe = base;
            probe.stack.push(Frame::ArrayAfterItem { item });
            probe.stack.push(Frame::Value(node));
            let mut tmp = JsonSchemaState {
                ir: Arc::clone(ir),
                branches: vec![probe],
                accepted_complete: false,
            };
            tmp.normalize();
            for sub in &tmp.branches {
                step_branch(ir, sub, byte, out, accept_ws);
            }
        }
        Frame::ArrayAfterItem { item } => {
            if is_json_ws(byte) {
                out.push(br.clone());
            } else if byte == b',' {
                base.stack.push(Frame::ArrayNeedItem { item });
                out.push(base);
            } else if byte == b']' {
                if base.stack.is_empty() {
                    *accept_ws = true;
                } else {
                    out.push(base);
                }
            }
        }
        Frame::ObjectStart {
            node,
            seen_mask,
            req_cursor,
        } => {
            if byte == b'{' {
                base.stack.push(Frame::ObjectNeedKey {
                    node,
                    seen_mask,
                    req_cursor,
                    allow_close: true,
                });
                out.push(base);
            }
        }
        Frame::ObjectNeedKey {
            node,
            seen_mask,
            req_cursor,
            allow_close,
        } => {
            let Some(SchemaNode::Object {
                properties,
                required,
                additional,
                ordered_strict,
            }) = ir.nodes.get(node)
            else {
                return;
            };
            if *ordered_strict {
                if let Some(&prop_idx) = required.get(req_cursor) {
                    let (key, val_node) = &properties[prop_idx];
                    let expected = format!("\"{}\":", escape_json_key(key)).into_bytes();
                    if expected.first() == Some(&byte) {
                        let new_mask = seen_mask | (1u64 << prop_idx);
                        base.stack.push(Frame::ObjectAfterValue {
                            node,
                            seen_mask: new_mask,
                            req_cursor: req_cursor + 1,
                        });
                        base.stack.push(Frame::Value(*val_node));
                        if expected.len() > 1 {
                            base.stack.push(Frame::ExactBytes {
                                bytes: expected,
                                pos: 1,
                            });
                        }
                        out.push(base);
                    }
                } else if byte == b'}' && allow_close {
                    if base.stack.is_empty() {
                        *accept_ws = true;
                    } else {
                        out.push(base);
                    }
                }
            } else {
                let all_req_done = required.iter().all(|&idx| (seen_mask >> idx) & 1 == 1);
                if byte == b'}' && all_req_done && allow_close {
                    if base.stack.is_empty() {
                        *accept_ws = true;
                    } else {
                        out.push(base);
                    }
                } else if byte == b'"' {
                    let has_more_named = (0..properties.len()).any(|i| (seen_mask >> i) & 1 == 0);
                    if has_more_named || !matches!(additional, AdditionalProps::Forbid) {
                        base.stack.push(Frame::ObjectKeyMatch {
                            node,
                            seen_mask,
                            req_cursor,
                            typed: Vec::new(),
                            escaped: false,
                            hex_rem: 0,
                            exact_prop: None,
                        });
                        out.push(base);
                    }
                }
            }
        }
        Frame::ObjectKeyMatch {
            node,
            seen_mask,
            req_cursor,
            mut typed,
            escaped,
            hex_rem,
            exact_prop: _,
        } => {
            let Some(SchemaNode::Object {
                properties,
                additional,
                ..
            }) = ir.nodes.get(node)
            else {
                return;
            };
            if hex_rem > 0 {
                if byte.is_ascii_hexdigit() {
                    typed.push(byte);
                    base.stack.push(Frame::ObjectKeyMatch {
                        node,
                        seen_mask,
                        req_cursor,
                        typed,
                        escaped: false,
                        hex_rem: hex_rem - 1,
                        exact_prop: None,
                    });
                    out.push(base);
                }
            } else if escaped {
                match byte {
                    b'"' | b'\\' | b'/' | b'b' | b'f' | b'n' | b'r' | b't' => {
                        typed.push(byte);
                        base.stack.push(Frame::ObjectKeyMatch {
                            node,
                            seen_mask,
                            req_cursor,
                            typed,
                            escaped: false,
                            hex_rem: 0,
                            exact_prop: None,
                        });
                        out.push(base);
                    }
                    b'u' => {
                        typed.push(byte);
                        base.stack.push(Frame::ObjectKeyMatch {
                            node,
                            seen_mask,
                            req_cursor,
                            typed,
                            escaped: false,
                            hex_rem: 4,
                            exact_prop: None,
                        });
                        out.push(base);
                    }
                    _ => {}
                }
            } else if byte == b'"' {
                let key_str = String::from_utf8_lossy(&typed);
                if let Some((idx, (_, val_node))) = properties
                    .iter()
                    .enumerate()
                    .find(|(i, (k, _))| (seen_mask >> i) & 1 == 0 && k == key_str.as_ref())
                {
                    base.stack.push(Frame::ObjectNeedColon {
                        node,
                        seen_mask: seen_mask | (1u64 << idx),
                        req_cursor,
                        val_node: Some(*val_node),
                    });
                    out.push(base);
                } else {
                    match additional {
                        AdditionalProps::Forbid => {}
                        AdditionalProps::AllowAny => {
                            if properties.iter().all(|(k, _)| k != key_str.as_ref()) {
                                base.stack.push(Frame::ObjectNeedColon {
                                    node,
                                    seen_mask,
                                    req_cursor,
                                    val_node: None,
                                });
                                out.push(base);
                            }
                        }
                        AdditionalProps::Schema(sub_node) => {
                            if properties.iter().all(|(k, _)| k != key_str.as_ref()) {
                                base.stack.push(Frame::ObjectNeedColon {
                                    node,
                                    seen_mask,
                                    req_cursor,
                                    val_node: Some(*sub_node),
                                });
                                out.push(base);
                            }
                        }
                    }
                }
            } else if byte == b'\\' {
                typed.push(byte);
                base.stack.push(Frame::ObjectKeyMatch {
                    node,
                    seen_mask,
                    req_cursor,
                    typed,
                    escaped: true,
                    hex_rem: 0,
                    exact_prop: None,
                });
                out.push(base);
            } else if byte >= 0x20 {
                typed.push(byte);
                let still_valid = if matches!(additional, AdditionalProps::Forbid) {
                    properties.iter().enumerate().any(|(i, (k, _))| {
                        (seen_mask >> i) & 1 == 0 && k.as_bytes().starts_with(&typed)
                    })
                } else {
                    true
                };
                if still_valid {
                    base.stack.push(Frame::ObjectKeyMatch {
                        node,
                        seen_mask,
                        req_cursor,
                        typed,
                        escaped: false,
                        hex_rem: 0,
                        exact_prop: None,
                    });
                    out.push(base);
                }
            }
        }
        Frame::ObjectNeedColon {
            node,
            seen_mask,
            req_cursor,
            val_node,
        } => {
            if byte == b':' {
                base.stack.push(Frame::ObjectNeedValue {
                    node,
                    seen_mask,
                    req_cursor,
                    val_node,
                });
                out.push(base);
            }
        }
        Frame::ObjectNeedValue {
            node,
            seen_mask,
            req_cursor,
            val_node,
        } => {
            let vnode = val_node.unwrap_or_else(|| any_node_fallback(ir));
            let mut probe = base;
            probe.stack.push(Frame::ObjectAfterValue {
                node,
                seen_mask,
                req_cursor,
            });
            probe.stack.push(Frame::AfterWsValue(vnode));
            step_branch(ir, &probe, byte, out, accept_ws);
        }
        Frame::ObjectAfterValue {
            node,
            seen_mask,
            req_cursor,
        } => {
            let Some(SchemaNode::Object {
                properties,
                required,
                additional,
                ordered_strict,
            }) = ir.nodes.get(node)
            else {
                return;
            };
            if *ordered_strict {
                if req_cursor < required.len() {
                    if byte == b',' {
                        base.stack.push(Frame::ObjectNeedKey {
                            node,
                            seen_mask,
                            req_cursor,
                            allow_close: false,
                        });
                        out.push(base);
                    }
                } else if byte == b'}' {
                    if base.stack.is_empty() {
                        *accept_ws = true;
                    } else {
                        out.push(base);
                    }
                }
            } else {
                let all_req_done = required.iter().all(|&idx| (seen_mask >> idx) & 1 == 1);
                if byte == b'}' && all_req_done {
                    if base.stack.is_empty() {
                        *accept_ws = true;
                    } else {
                        out.push(base);
                    }
                } else if byte == b',' {
                    let has_more_named = (0..properties.len()).any(|i| (seen_mask >> i) & 1 == 0);
                    if has_more_named || !matches!(additional, AdditionalProps::Forbid) {
                        base.stack.push(Frame::ObjectNeedKey {
                            node,
                            seen_mask,
                            req_cursor,
                            allow_close: false,
                        });
                        out.push(base);
                    }
                }
            }
        }
    }
}

fn step_num(phase: NumPhase, byte: u8) -> Option<NumPhase> {
    match phase {
        NumPhase::Start { integer_only } => match byte {
            b'-' => Some(NumPhase::AfterSign { integer_only }),
            b'0' => Some(NumPhase::Zero { integer_only }),
            b'1'..=b'9' => Some(NumPhase::IntDigits { integer_only }),
            _ => None,
        },
        NumPhase::AfterSign { integer_only } => match byte {
            b'0' => Some(NumPhase::Zero { integer_only }),
            b'1'..=b'9' => Some(NumPhase::IntDigits { integer_only }),
            _ => None,
        },
        NumPhase::Zero { integer_only } => {
            if !integer_only && byte == b'.' {
                Some(NumPhase::FracStart)
            } else if !integer_only && matches!(byte, b'e' | b'E') {
                Some(NumPhase::ExpStart)
            } else {
                None
            }
        }
        NumPhase::IntDigits { integer_only } => {
            if byte.is_ascii_digit() {
                Some(phase)
            } else if !integer_only && byte == b'.' {
                Some(NumPhase::FracStart)
            } else if !integer_only && matches!(byte, b'e' | b'E') {
                Some(NumPhase::ExpStart)
            } else {
                None
            }
        }
        NumPhase::FracStart => byte.is_ascii_digit().then_some(NumPhase::FracDigits),
        NumPhase::FracDigits => {
            if byte.is_ascii_digit() {
                Some(NumPhase::FracDigits)
            } else if matches!(byte, b'e' | b'E') {
                Some(NumPhase::ExpStart)
            } else {
                None
            }
        }
        NumPhase::ExpStart => match byte {
            b'+' | b'-' => Some(NumPhase::ExpSign),
            b'0'..=b'9' => Some(NumPhase::ExpDigits),
            _ => None,
        },
        NumPhase::ExpSign | NumPhase::ExpDigits => {
            byte.is_ascii_digit().then_some(NumPhase::ExpDigits)
        }
    }
}

fn escape_json_key(s: &str) -> String {
    let mut out = String::with_capacity(s.len());
    for ch in s.chars() {
        match ch {
            '"' => out.push_str("\\\""),
            '\\' => out.push_str("\\\\"),
            '\n' => out.push_str("\\n"),
            '\r' => out.push_str("\\r"),
            '\t' => out.push_str("\\t"),
            c => out.push(c),
        }
    }
    out
}
