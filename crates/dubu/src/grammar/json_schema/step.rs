use super::*;

pub(super) fn step_branch(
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

pub(super) fn escape_json_key(s: &str) -> String {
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
