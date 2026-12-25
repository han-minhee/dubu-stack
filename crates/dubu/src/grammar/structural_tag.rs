//! Tag-delimited constrained decoding (`structural_tag`), staying unconstrained during prose
//! and `<think>...</think>` blocks and activating JSON Schema enforcement on matching begin tags.

use crate::grammar::{GrammarError, JsonSchemaState, Result, StructuralTagRule};

const THINK_OPEN: &[u8] = b"<think>";
const THINK_CLOSE: &[u8] = b"</think>";

#[derive(Debug, Clone)]
enum TagMode {
    Prose {
        buf: Vec<u8>,
    },
    InThink {
        buf: Vec<u8>,
    },
    InSchema {
        rule_idx: usize,
        state: JsonSchemaState,
    },
    InEndTag {
        rule_idx: usize,
        pos: usize,
    },
}

#[derive(Debug, Clone)]
struct CompiledRule {
    begin: Vec<u8>,
    end: Vec<u8>,
    init_state: JsonSchemaState,
}

/// Incremental `structural_tag` decoder matching SGLang / vLLM lazy tag-triggered grammar decoding.
#[derive(Debug, Clone)]
pub struct StructuralTagState {
    rules: Vec<CompiledRule>,
    max_tag_len: usize,
    mode: TagMode,
}

impl StructuralTagState {
    pub fn compile(structures: &[StructuralTagRule], triggers: &[String]) -> Result<Self> {
        if structures.is_empty() {
            return Err(GrammarError::InvalidStructuralTag(
                "structural_tag requires at least one rule".into(),
            ));
        }
        let mut rules = Vec::with_capacity(structures.len());
        let mut max_tag_len = THINK_CLOSE.len();
        for rule in structures {
            if rule.begin.is_empty() {
                return Err(GrammarError::InvalidStructuralTag(
                    "rule begin tag must not be empty".into(),
                ));
            }
            if rule.end.is_empty() {
                return Err(GrammarError::InvalidStructuralTag(
                    "rule end tag must not be empty".into(),
                ));
            }
            let init_state = JsonSchemaState::compile(&rule.schema, rule.strict)?;
            max_tag_len = max_tag_len.max(rule.begin.len()).max(rule.end.len());
            rules.push(CompiledRule {
                begin: rule.begin.as_bytes().to_vec(),
                end: rule.end.as_bytes().to_vec(),
                init_state,
            });
        }
        for trig in triggers {
            max_tag_len = max_tag_len.max(trig.len());
        }
        Ok(Self {
            rules,
            max_tag_len,
            mode: TagMode::Prose { buf: Vec::new() },
        })
    }

    pub fn is_unconstrained(&self) -> bool {
        matches!(self.mode, TagMode::Prose { .. } | TagMode::InThink { .. })
    }

    pub fn is_accepting(&self) -> bool {
        matches!(self.mode, TagMode::Prose { .. })
    }

    pub fn allowed_first_bytes(&self) -> Option<[bool; 256]> {
        match &self.mode {
            TagMode::Prose { .. } | TagMode::InThink { .. } => None,
            TagMode::InSchema { rule_idx, state } => {
                let mut out = state.allowed_first_bytes();
                if state.is_accepting()
                    && let Some(&end0) = self.rules[*rule_idx].end.first()
                {
                    out[end0 as usize] = true;
                }
                Some(out)
            }
            TagMode::InEndTag { rule_idx, pos } => {
                let mut out = [false; 256];
                if let Some(&b) = self.rules[*rule_idx].end.get(*pos) {
                    out[b as usize] = true;
                }
                Some(out)
            }
        }
    }

    pub fn feed_bytes(&mut self, bytes: &[u8]) -> Result<()> {
        for &b in bytes {
            self.step_byte(b)?;
        }
        Ok(())
    }

    fn step_byte(&mut self, b: u8) -> Result<()> {
        let cur = std::mem::replace(&mut self.mode, TagMode::Prose { buf: Vec::new() });
        match cur {
            TagMode::Prose { mut buf } => {
                buf.push(b);
                if buf.len() > self.max_tag_len {
                    let drop_n = buf.len() - self.max_tag_len;
                    buf.drain(0..drop_n);
                }
                if buf.ends_with(THINK_OPEN) {
                    self.mode = TagMode::InThink { buf: Vec::new() };
                    return Ok(());
                }
                if let Some((idx, _)) = self
                    .rules
                    .iter()
                    .enumerate()
                    .find(|(_, r)| buf.ends_with(&r.begin))
                {
                    self.mode = TagMode::InSchema {
                        rule_idx: idx,
                        state: self.rules[idx].init_state.clone(),
                    };
                    return Ok(());
                }
                self.mode = TagMode::Prose { buf };
                Ok(())
            }
            TagMode::InThink { mut buf } => {
                buf.push(b);
                if buf.len() > THINK_CLOSE.len() {
                    let drop_n = buf.len() - THINK_CLOSE.len();
                    buf.drain(0..drop_n);
                }
                if buf.ends_with(THINK_CLOSE) {
                    self.mode = TagMode::Prose { buf: Vec::new() };
                } else {
                    self.mode = TagMode::InThink { buf };
                }
                Ok(())
            }
            TagMode::InSchema {
                rule_idx,
                mut state,
            } => {
                let end_tag = &self.rules[rule_idx].end;
                if state.is_accepting() && end_tag.first() == Some(&b) {
                    let mut schema_probe = state.clone();
                    if schema_probe.feed_bytes(&[b]).is_err() {
                        if end_tag.len() == 1 {
                            self.mode = TagMode::Prose { buf: Vec::new() };
                        } else {
                            self.mode = TagMode::InEndTag { rule_idx, pos: 1 };
                        }
                        return Ok(());
                    }
                    state = schema_probe;
                    self.mode = TagMode::InSchema { rule_idx, state };
                    return Ok(());
                }
                state.feed_bytes(&[b])?;
                self.mode = TagMode::InSchema { rule_idx, state };
                Ok(())
            }
            TagMode::InEndTag { rule_idx, pos } => {
                let end_tag = &self.rules[rule_idx].end;
                if end_tag.get(pos) != Some(&b) {
                    return Err(GrammarError::InvalidStructuralTag(format!(
                        "expected end tag byte {:?}, got 0x{b:02x}",
                        end_tag.get(pos)
                    )));
                }
                if pos + 1 == end_tag.len() {
                    self.mode = TagMode::Prose { buf: Vec::new() };
                } else {
                    self.mode = TagMode::InEndTag {
                        rule_idx,
                        pos: pos + 1,
                    };
                }
                Ok(())
            }
        }
    }

    pub fn deterministic_suffix(&self, max_len: usize) -> Option<String> {
        match &self.mode {
            TagMode::Prose { .. } | TagMode::InThink { .. } => None,
            TagMode::InSchema { rule_idx, state } => {
                if let Some(s) = state.deterministic_suffix(max_len) {
                    return Some(s);
                }
                if state.is_accepting() {
                    // Only jump-forward end tag if schema itself cannot accept the first end byte.
                    let end = &self.rules[*rule_idx].end;
                    let first = end.first()?;
                    let mut probe = state.clone();
                    if probe.feed_bytes(&[*first]).is_err() {
                        let take = end.len().min(max_len);
                        return String::from_utf8(end[..take].to_vec()).ok();
                    }
                }
                None
            }
            TagMode::InEndTag { rule_idx, pos } => {
                let rem = &self.rules[*rule_idx].end[*pos..];
                let take = rem.len().min(max_len);
                if take == 0 {
                    None
                } else {
                    String::from_utf8(rem[..take].to_vec()).ok()
                }
            }
        }
    }
}
