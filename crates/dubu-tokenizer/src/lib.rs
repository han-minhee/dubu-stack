//! Byte-level BPE and SentencePiece tokenizer with GGUF/HF loading and chat templates.

use dubu_gguf::GgufMetadata;
use serde::{Deserialize, Serialize};
use std::collections::{BTreeMap, HashMap};
use std::path::Path;
use thiserror::Error;

mod bpe;
mod chat;
mod codec;
mod loader;
use bpe::*;
#[cfg(test)]
mod tests;

#[derive(Debug, Error)]
pub enum TokenizerError {
    #[error("missing tokenizer metadata: {0}")]
    MissingMetadata(String),
    #[error("invalid tokenizer state: {0}")]
    Invalid(String),
}

pub type Result<T> = std::result::Result<T, TokenizerError>;

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub enum TokenizerKind {
    ByteLevelBpe,
    SentencePiece,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ChatMessage {
    pub role: String,
    pub content: String,
}

/// JSON-serializable snapshot of [`Tokenizer`] embedded inside `.dubu` headers.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct SerializableTokenizer {
    pub kind: TokenizerKind,
    pub tokens: Vec<String>,
    pub merges: Vec<String>,
    pub scores: Vec<f32>,
    pub special_tokens: Vec<(String, u32)>,
    pub bos_token_id: Option<u32>,
    pub eos_token_id: u32,
    pub eot_token_id: Option<u32>,
    pub add_bos_token: bool,
    pub chat_template: Option<String>,
}

/// Pure-Rust tokenizer initialized directly from GGUF metadata or HF `tokenizer.json`.
#[derive(Debug, Clone)]
pub struct Tokenizer {
    pub kind: TokenizerKind,
    pub tokens: Vec<String>,
    pub token_to_id: HashMap<String, u32>,
    pub merges: HashMap<(String, String), usize>,
    pub scores: Vec<f32>,
    pub special_tokens: Vec<(String, u32)>,
    pub added_tokens: Vec<(String, u32)>,
    pub bos_token_id: Option<u32>,
    pub eos_token_id: u32,
    pub eot_token_id: Option<u32>,
    pub add_bos_token: bool,
    pub chat_template: Option<String>,
    byte_encoder: [char; 256],
    byte_decoder: HashMap<char, u8>,
}

impl Tokenizer {
    pub fn vocab_size(&self) -> usize {
        self.tokens.len()
    }

    pub fn is_stop_token(&self, id: u32) -> bool {
        id == self.eos_token_id || self.eot_token_id == Some(id)
    }
}
