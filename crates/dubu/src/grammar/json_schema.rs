//! Pure-Rust incremental JSON and JSON Schema pushdown automaton with jump-forward support.

use crate::grammar::{GrammarError, Result};
use serde_json::Value;
use std::collections::BTreeSet;
use std::sync::Arc;

mod first_bytes;
mod step;
use first_bytes::any_node_fallback;
use first_bytes::collect_branch_first_bytes;
use step::escape_json_key;
use step::step_branch;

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
