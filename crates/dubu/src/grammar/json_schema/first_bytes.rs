use super::*;

pub(super) fn collect_branch_first_bytes(
    ir: &Arc<SchemaIr>,
    br: &BranchState,
    out: &mut [bool; 256],
) {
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

pub(super) fn any_node_fallback(ir: &SchemaIr) -> usize {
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
