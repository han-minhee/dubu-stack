//! Byte-level BPE and SentencePiece tokenizer with GGUF/HF loading and chat templates.

use dubu_core::gguf::GgufMetadata;
use serde::{Deserialize, Deserializer, Serialize};
use std::collections::{BTreeMap, HashMap};
use std::path::Path;
use thiserror::Error;

mod bpe;
mod chat;
mod codec;
mod loader;
mod streaming;
use bpe::*;
pub use streaming::StreamingDecoder;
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

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct ImageUrlPart {
    pub url: String,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub detail: Option<String>,
}

/// OpenAI-compatible structured content part for chat messages.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(tag = "type", rename_all = "snake_case")]
pub enum ContentPart {
    Text {
        text: String,
    },
    InputText {
        text: String,
    },
    ImageUrl {
        image_url: ImageUrlPart,
    },
    InputAudio {
        #[serde(default)]
        input_audio: serde_json::Value,
    },
    #[serde(other)]
    Unknown,
}

impl ContentPart {
    pub fn as_text(&self) -> Option<&str> {
        match self {
            Self::Text { text } | Self::InputText { text } => Some(text.as_str()),
            _ => None,
        }
    }
}

fn deserialize_message_content<'de, D>(deserializer: D) -> std::result::Result<String, D::Error>
where
    D: Deserializer<'de>,
{
    #[derive(Deserialize)]
    #[serde(untagged)]
    enum RawContent {
        Text(String),
        Parts(Vec<ContentPart>),
        Null,
    }
    match Option::<RawContent>::deserialize(deserializer)? {
        None | Some(RawContent::Null) => Ok(String::new()),
        Some(RawContent::Text(s)) => Ok(s),
        Some(RawContent::Parts(parts)) => {
            let mut out = String::new();
            for part in parts {
                if let Some(t) = part.as_text() {
                    out.push_str(t);
                }
            }
            Ok(out)
        }
    }
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ChatMessage {
    pub role: String,
    #[serde(default, deserialize_with = "deserialize_message_content")]
    pub content: String,
}

fn default_tool_type() -> String {
    "function".to_owned()
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct ToolCallFunction {
    pub name: String,
    #[serde(default)]
    pub arguments: String,
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct ToolCallMessage {
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub id: Option<String>,
    #[serde(rename = "type", default = "default_tool_type")]
    pub kind: String,
    pub function: ToolCallFunction,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct ToolDefinition {
    pub name: String,
    #[serde(default)]
    pub description: String,
    #[serde(default)]
    pub parameters: serde_json::Value,
}

#[derive(Debug, Clone, Default, PartialEq, Serialize, Deserialize)]
pub struct RichChatMessage {
    pub role: String,
    #[serde(default)]
    pub content: Vec<ContentPart>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub name: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub tool_call_id: Option<String>,
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub tool_calls: Vec<ToolCallMessage>,
}

impl RichChatMessage {
    pub fn text(role: impl Into<String>, content: impl Into<String>) -> Self {
        Self {
            role: role.into(),
            content: vec![ContentPart::Text {
                text: content.into(),
            }],
            ..Self::default()
        }
    }

    pub fn plain_text(&self) -> String {
        let mut out = String::new();
        for part in &self.content {
            if let Some(t) = part.as_text() {
                out.push_str(t);
            }
        }
        out
    }
}

#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum ReasoningEffort {
    #[default]
    Off,
    Low,
    Medium,
    High,
    #[serde(rename = "xhigh")]
    XHigh,
}

impl ReasoningEffort {
    pub fn parse(raw: &str) -> Option<Self> {
        match raw.trim().to_ascii_lowercase().as_str() {
            "off" | "none" | "no_think" | "false" | "0" => Some(Self::Off),
            "low" => Some(Self::Low),
            "medium" | "med" => Some(Self::Medium),
            "high" | "true" | "1" => Some(Self::High),
            "xhigh" | "x-high" | "x_high" | "max" => Some(Self::XHigh),
            _ => None,
        }
    }

    pub fn as_str(self) -> &'static str {
        match self {
            Self::Off => "off",
            Self::Low => "low",
            Self::Medium => "medium",
            Self::High => "high",
            Self::XHigh => "xhigh",
        }
    }

    pub fn is_enabled(self) -> bool {
        self != Self::Off
    }

    pub fn reasoning_strength(self) -> u32 {
        match self {
            Self::Off => 8,
            Self::Low => 64,
            Self::Medium => 256,
            Self::High => 512,
            Self::XHigh => 1024,
        }
    }

    pub fn deepseek_effort_score(self) -> u32 {
        match self {
            Self::Off => 0,
            Self::Low => 25,
            Self::Medium => 50,
            Self::High => 75,
            Self::XHigh => 95,
        }
    }

    pub fn thinking_level_num(self) -> u32 {
        match self {
            Self::Off => 0,
            Self::Low => 1,
            Self::Medium => 2,
            Self::High => 3,
            Self::XHigh => 4,
        }
    }
}

#[derive(Debug, Clone)]
pub struct ChatFormatOptions<'a> {
    pub add_generation_prompt: bool,
    pub reasoning_effort: ReasoningEffort,
    pub tools: &'a [ToolDefinition],
    pub tool_choice: Option<&'a str>,
    pub parallel_tool_calls: Option<bool>,
}

impl Default for ChatFormatOptions<'_> {
    fn default() -> Self {
        Self {
            add_generation_prompt: true,
            reasoning_effort: ReasoningEffort::Off,
            tools: &[],
            tool_choice: None,
            parallel_tool_calls: None,
        }
    }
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
    pub bos_token_id: Option<u32>,
    pub eos_token_id: u32,
    pub eot_token_id: Option<u32>,
    pub add_bos_token: bool,
    pub chat_template: Option<String>,
    byte_encoder: [char; 256],
    byte_decoder: HashMap<char, u8>,
    special_trie: codec::SpecialTokenTrie,
}

impl Tokenizer {
    pub fn vocab_size(&self) -> usize {
        self.tokens.len()
    }

    pub fn is_stop_token(&self, id: u32) -> bool {
        id == self.eos_token_id || self.eot_token_id == Some(id)
    }
}
