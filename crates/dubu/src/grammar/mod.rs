//! Pure-Rust constrained decoding (`JsonObject`, `JsonSchema`, `Regex`, `StructuralTag`)
//! and deterministic jump-forward token acceleration.

use serde::{Deserialize, Serialize};
use std::sync::Arc;
use thiserror::Error;

mod json_schema;
mod mask;
mod structural_tag;
#[cfg(test)]
mod tests;

pub use json_schema::JsonSchemaState;
pub use mask::{RegexNfa, VocabMaskIndex};
pub use structural_tag::StructuralTagState;

#[derive(Debug, Error, Clone, PartialEq, Eq)]
pub enum GrammarError {
    #[error("invalid JSON schema: {0}")]
    InvalidSchema(String),
    #[error("invalid regex grammar: {0}")]
    InvalidRegex(String),
    #[error("invalid structural_tag rule: {0}")]
    InvalidStructuralTag(String),
    #[error("token {0} rejected by active grammar constraint")]
    RejectedToken(u32),
    #[error("grammar state mismatch: {0}")]
    Internal(String),
}

pub type Result<T> = std::result::Result<T, GrammarError>;

fn default_true() -> bool {
    true
}

/// Tag-delimited JSON Schema constraint rule for [`GrammarSpec::StructuralTag`].
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct StructuralTagRule {
    pub begin: String,
    pub schema: serde_json::Value,
    pub end: String,
    #[serde(default)]
    pub strict: bool,
}

/// Declarative constrained-decoding specification accepted by [`crate::engine::GenerateParams`].
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(tag = "type", rename_all = "snake_case")]
pub enum GrammarSpec {
    JsonObject,
    JsonSchema {
        schema: serde_json::Value,
        #[serde(default = "default_true")]
        strict: bool,
    },
    Regex(String),
    StructuralTag {
        structures: Vec<StructuralTagRule>,
        #[serde(default)]
        triggers: Vec<String>,
    },
}

impl GrammarSpec {
    /// Validate syntax without requiring a tokenizer vocabulary.
    pub fn validate(&self) -> Result<()> {
        let _ = CompiledConstraint::compile(self)?;
        Ok(())
    }
}

/// Internal incremental constraint automaton backing [`GrammarSession`].
#[derive(Debug, Clone)]
pub enum CompiledConstraint {
    JsonSchema(JsonSchemaState),
    Regex(RegexNfa),
    StructuralTag(StructuralTagState),
}

impl CompiledConstraint {
    pub fn compile(spec: &GrammarSpec) -> Result<Self> {
        match spec {
            GrammarSpec::JsonObject => Ok(Self::JsonSchema(JsonSchemaState::compile(
                &serde_json::json!({ "type": "object" }),
                false,
            )?)),
            GrammarSpec::JsonSchema { schema, strict } => {
                Ok(Self::JsonSchema(JsonSchemaState::compile(schema, *strict)?))
            }
            GrammarSpec::Regex(pattern) => Ok(Self::Regex(RegexNfa::compile(pattern)?)),
            GrammarSpec::StructuralTag {
                structures,
                triggers,
            } => Ok(Self::StructuralTag(StructuralTagState::compile(
                structures, triggers,
            )?)),
        }
    }

    pub fn is_unconstrained(&self) -> bool {
        match self {
            Self::JsonSchema(_) | Self::Regex(_) => false,
            Self::StructuralTag(st) => st.is_unconstrained(),
        }
    }

    pub fn is_accepting(&self) -> bool {
        match self {
            Self::JsonSchema(s) => s.is_accepting(),
            Self::Regex(r) => r.is_accepting(),
            Self::StructuralTag(st) => st.is_accepting(),
        }
    }

    pub fn allowed_first_bytes(&self) -> Option<[bool; 256]> {
        match self {
            Self::JsonSchema(s) => Some(s.allowed_first_bytes()),
            Self::Regex(r) => Some(r.allowed_first_bytes()),
            Self::StructuralTag(st) => st.allowed_first_bytes(),
        }
    }

    pub fn can_advance_bytes(&self, bytes: &[u8]) -> bool {
        if bytes.is_empty() {
            return true;
        }
        let mut clone = self.clone();
        clone.feed_bytes(bytes).is_ok()
    }

    pub fn feed_bytes(&mut self, bytes: &[u8]) -> Result<()> {
        match self {
            Self::JsonSchema(s) => s.feed_bytes(bytes),
            Self::Regex(r) => r.feed_bytes(bytes),
            Self::StructuralTag(st) => st.feed_bytes(bytes),
        }
    }

    /// Return the longest deterministic literal suffix forced from the current state.
    pub fn deterministic_suffix(&self) -> Option<String> {
        match self {
            Self::JsonSchema(s) => s.deterministic_suffix(64),
            Self::Regex(r) => r.deterministic_suffix(64),
            Self::StructuralTag(st) => st.deterministic_suffix(64),
        }
    }
}

/// Active per-request grammar decoder holding constraint state and shared vocab mask index.
#[derive(Debug, Clone)]
pub struct GrammarSession {
    constraint: CompiledConstraint,
    vocab: Arc<VocabMaskIndex>,
    eos_ids: Vec<u32>,
    max_fast_forward: usize,
}

impl GrammarSession {
    pub fn new(
        spec: &GrammarSpec,
        vocab: Arc<VocabMaskIndex>,
        mut eos_ids: Vec<u32>,
    ) -> Result<Self> {
        let constraint = CompiledConstraint::compile(spec)?;
        eos_ids.sort_unstable();
        eos_ids.dedup();
        Ok(Self {
            constraint,
            vocab,
            eos_ids,
            max_fast_forward: 32,
        })
    }

    pub fn is_accepting(&self) -> bool {
        self.constraint.is_accepting()
    }

    pub fn is_unconstrained(&self) -> bool {
        self.constraint.is_unconstrained()
    }

    /// Mask disallowed tokens in `logits` to `f32::NEG_INFINITY`. Returns count of allowed tokens.
    pub fn apply_mask(&self, logits: &mut [f32]) -> Result<usize> {
        let Some(first_ok) = self.constraint.allowed_first_bytes() else {
            return Ok(logits.len());
        };
        let accept_eos = self.constraint.is_accepting();
        let mut allowed = vec![false; logits.len()];
        let mut allowed_count = 0usize;

        if accept_eos {
            for &eos in &self.eos_ids {
                if let Some(slot) = allowed.get_mut(eos as usize)
                    && !*slot
                {
                    *slot = true;
                    allowed_count += 1;
                }
            }
        }

        for (byte_val, &is_ok) in first_ok.iter().enumerate() {
            if !is_ok {
                continue;
            }
            for &tok_id in &self.vocab.first_byte_buckets[byte_val] {
                let idx = tok_id as usize;
                if idx >= allowed.len() || allowed[idx] {
                    continue;
                }
                let bytes = &self.vocab.token_bytes[idx];
                if self.constraint.can_advance_bytes(bytes) {
                    allowed[idx] = true;
                    allowed_count += 1;
                }
            }
        }

        for (idx, val) in logits.iter_mut().enumerate() {
            if !allowed[idx] {
                *val = f32::NEG_INFINITY;
            }
        }
        Ok(allowed_count)
    }

    /// Advance the grammar state machine by one accepted token.
    pub fn accept_token(&mut self, token_id: u32) -> Result<()> {
        if self.eos_ids.contains(&token_id) && self.constraint.is_accepting() {
            return Ok(());
        }
        let Some(bytes) = self.vocab.token_bytes.get(token_id as usize) else {
            return Err(GrammarError::RejectedToken(token_id));
        };
        if bytes.is_empty() {
            return if self.constraint.is_unconstrained() {
                Ok(())
            } else {
                Err(GrammarError::RejectedToken(token_id))
            };
        }
        self.constraint
            .feed_bytes(bytes)
            .map_err(|_| GrammarError::RejectedToken(token_id))
    }

    /// Compute jump-forward tokens covering the deterministic forced span from the current state.
    ///
    /// Returns only whole vocabulary tokens matching an exact prefix of the forced span.
    pub fn fast_forward_tokens(&self) -> Vec<u32> {
        let Some(span) = self.constraint.deterministic_suffix() else {
            return Vec::new();
        };
        if span.is_empty() {
            return Vec::new();
        }
        let target = span.as_bytes();
        let mut cursor = 0usize;
        let mut out = Vec::new();
        let mut probe = self.constraint.clone();

        while cursor < target.len() && out.len() < self.max_fast_forward {
            let max_len = (target.len() - cursor).min(self.vocab.max_token_len);
            let mut matched = None;
            for len in (1..=max_len).rev() {
                let slice = &target[cursor..cursor + len];
                if let Some(&tok_id) = self.vocab.bytes_to_token.get(slice)
                    && !self.eos_ids.contains(&tok_id)
                    && probe.can_advance_bytes(slice)
                {
                    matched = Some((tok_id, slice));
                    break;
                }
            }
            let Some((tok_id, slice)) = matched else {
                break;
            };
            if probe.feed_bytes(slice).is_err() {
                break;
            }
            out.push(tok_id);
            cursor += slice.len();
        }
        out
    }
}
