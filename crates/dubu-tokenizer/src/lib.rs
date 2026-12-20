use dubu_gguf::GgufMetadata;
use serde::{Deserialize, Serialize};
use std::collections::{BTreeMap, HashMap};
use std::path::Path;
use thiserror::Error;

mod bpe;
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
    pub bos_token_id: Option<u32>,
    pub eos_token_id: u32,
    pub eot_token_id: Option<u32>,
    pub add_bos_token: bool,
    pub chat_template: Option<String>,
    byte_encoder: [char; 256],
    byte_decoder: HashMap<char, u8>,
}

impl Tokenizer {
    pub fn from_gguf(meta: &GgufMetadata) -> Result<Self> {
        let tokens = meta
            .get_str_array("tokenizer.ggml.tokens")
            .ok_or_else(|| TokenizerError::MissingMetadata("tokenizer.ggml.tokens".into()))?;
        let model_kind = meta.get_str("tokenizer.ggml.model").unwrap_or("gpt2");
        let kind = match model_kind {
            "llama" | "spm" | "gemma" | "gemma4" => TokenizerKind::SentencePiece,
            _ => TokenizerKind::ByteLevelBpe,
        };

        let token_types = meta
            .get_u32_array("tokenizer.ggml.token_type")
            .or_else(|| {
                meta.get_i32_array("tokenizer.ggml.token_type")
                    .map(|v| v.into_iter().map(|x| x.max(0) as u32).collect())
            })
            .unwrap_or_default();
        let scores = meta
            .get_f32_array("tokenizer.ggml.scores")
            .unwrap_or_else(|| vec![0.0; tokens.len()]);

        let mut token_to_id = HashMap::with_capacity(tokens.len());
        let mut special_tokens = Vec::new();
        for (idx, tok) in tokens.iter().enumerate() {
            let id = idx as u32;
            token_to_id.insert(tok.clone(), id);
            let ttype = token_types.get(idx).copied().unwrap_or(1);
            // GGUF token_type: 3 = CONTROL, 4 = USER_DEFINED
            if ttype == 3
                || ttype == 4
                || (tok.starts_with("<|") && tok.ends_with("|>"))
                || is_mistral_control_token(tok)
                || is_deepseek_v41_control_token(tok)
            {
                special_tokens.push((tok.clone(), id));
            }
        }
        // Longest special tokens first for greedy matching.
        special_tokens.sort_by_key(|a| std::cmp::Reverse(a.0.len()));

        let mut merges = HashMap::new();
        if let Some(raw_merges) = meta.get_str_array("tokenizer.ggml.merges") {
            for (rank, entry) in raw_merges.iter().enumerate() {
                if let Some((a, b)) = entry.split_once(' ') {
                    merges.insert((a.to_owned(), b.to_owned()), rank);
                }
            }
        }

        let bos_token_id = meta.get_u32("tokenizer.ggml.bos_token_id");
        let eos_token_id = meta
            .get_u32("tokenizer.ggml.eos_token_id")
            .or_else(|| token_to_id.get("<|content_model_end_sampling|>").copied())
            .or_else(|| token_to_id.get("<|ernie:im_end|>").copied())
            .or_else(|| token_to_id.get("<|im_end|>").copied())
            .or_else(|| token_to_id.get("<|eot|>").copied())
            .or_else(|| token_to_id.get("<|eot_id|>").copied())
            .or_else(|| token_to_id.get("</s>").copied())
            .or_else(|| token_to_id.get("<｜end▁of▁sentence｜>").copied())
            .unwrap_or(0);
        let eot_token_id = meta
            .get_u32("tokenizer.ggml.eot_token_id")
            .or_else(|| token_to_id.get("<turn|>").copied())
            .or_else(|| token_to_id.get("<end_of_turn>").copied())
            .or_else(|| token_to_id.get("<|content_model_end_sampling|>").copied())
            .or_else(|| token_to_id.get("<|ernie:im_end|>").copied())
            .or_else(|| token_to_id.get("<|im_end|>").copied())
            .or_else(|| token_to_id.get("<|eot|>").copied())
            .or_else(|| token_to_id.get("<|eot_id|>").copied())
            .or_else(|| token_to_id.get("<｜end▁of▁sentence｜>").copied())
            .or_else(|| token_to_id.get("</s>").copied());
        let add_bos_token = meta
            .get_bool("tokenizer.ggml.add_bos_token")
            .unwrap_or(false);
        let chat_template = meta
            .get_str("tokenizer.chat_template")
            .map(ToOwned::to_owned);

        let (byte_encoder, byte_decoder) = build_gpt2_byte_maps();

        Ok(Self {
            kind,
            tokens,
            token_to_id,
            merges,
            scores,
            special_tokens,
            bos_token_id,
            eos_token_id,
            eot_token_id,
            add_bos_token,
            chat_template,
            byte_encoder,
            byte_decoder,
        })
    }

    /// Export this tokenizer into a compact JSON-serializable snapshot.
    pub fn to_serializable(&self) -> SerializableTokenizer {
        let mut merge_entries: Vec<((&str, &str), usize)> = self
            .merges
            .iter()
            .map(|((a, b), &rank)| ((a.as_str(), b.as_str()), rank))
            .collect();
        merge_entries.sort_by_key(|(_, rank)| *rank);
        let merges = merge_entries
            .into_iter()
            .map(|((a, b), _)| format!("{a} {b}"))
            .collect();
        SerializableTokenizer {
            kind: self.kind,
            tokens: self.tokens.clone(),
            merges,
            scores: self.scores.clone(),
            special_tokens: self.special_tokens.clone(),
            bos_token_id: self.bos_token_id,
            eos_token_id: self.eos_token_id,
            eot_token_id: self.eot_token_id,
            add_bos_token: self.add_bos_token,
            chat_template: self.chat_template.clone(),
        }
    }

    /// Reconstruct a `Tokenizer` from a serialized `.dubu` snapshot.
    pub fn from_serializable(snap: SerializableTokenizer) -> Self {
        let mut token_to_id = HashMap::with_capacity(snap.tokens.len());
        for (idx, tok) in snap.tokens.iter().enumerate() {
            if !tok.is_empty() {
                token_to_id.insert(tok.clone(), idx as u32);
            }
        }
        for (tok, id) in &snap.special_tokens {
            token_to_id.insert(tok.clone(), *id);
        }
        let mut merges = HashMap::with_capacity(snap.merges.len());
        for (rank, entry) in snap.merges.iter().enumerate() {
            if let Some((a, b)) = entry.split_once(' ') {
                merges.insert((a.to_owned(), b.to_owned()), rank);
            }
        }
        let mut special_tokens = snap.special_tokens;
        special_tokens.sort_by_key(|a| std::cmp::Reverse(a.0.len()));
        let (byte_encoder, byte_decoder) = build_gpt2_byte_maps();
        Self {
            kind: snap.kind,
            tokens: snap.tokens,
            token_to_id,
            merges,
            scores: snap.scores,
            special_tokens,
            bos_token_id: snap.bos_token_id,
            eos_token_id: snap.eos_token_id,
            eot_token_id: snap.eot_token_id,
            add_bos_token: snap.add_bos_token,
            chat_template: snap.chat_template,
            byte_encoder,
            byte_decoder,
        }
    }

    /// Initialize directly from a HuggingFace model directory containing `tokenizer.json`.
    pub fn from_hf_dir(dir: &Path) -> Result<Self> {
        let tok_path = dir.join("tokenizer.json");
        let raw = std::fs::read(&tok_path).map_err(|e| {
            TokenizerError::Invalid(format!("failed to read {}: {e}", tok_path.display()))
        })?;
        let root: serde_json::Value = serde_json::from_slice(&raw)
            .map_err(|e| TokenizerError::Invalid(format!("invalid tokenizer.json: {e}")))?;
        let model = root.get("model").ok_or_else(|| {
            TokenizerError::MissingMetadata("tokenizer.json missing model".into())
        })?;
        let kind = match model.get("type").and_then(|v| v.as_str()).unwrap_or("BPE") {
            "Unigram" => TokenizerKind::SentencePiece,
            _ => TokenizerKind::ByteLevelBpe,
        };
        let vocab_obj = model
            .get("vocab")
            .and_then(|v| v.as_object())
            .ok_or_else(|| {
                TokenizerError::MissingMetadata("tokenizer.json missing model.vocab".into())
            })?;

        const MAX_HF_VOCAB_ID: u64 = 16_000_000;
        let mut max_id = 0usize;
        for v in vocab_obj.values() {
            if let Some(id) = v.as_u64() {
                if id > MAX_HF_VOCAB_ID {
                    return Err(TokenizerError::Invalid(format!(
                        "tokenizer.json vocab id {id} exceeds max {MAX_HF_VOCAB_ID}"
                    )));
                }
                max_id = max_id.max(id as usize);
            }
        }
        if let Some(added) = root.get("added_tokens").and_then(|v| v.as_array()) {
            for item in added {
                if let Some(id) = item.get("id").and_then(|v| v.as_u64()) {
                    if id > MAX_HF_VOCAB_ID {
                        return Err(TokenizerError::Invalid(format!(
                            "tokenizer.json added token id {id} exceeds max {MAX_HF_VOCAB_ID}"
                        )));
                    }
                    max_id = max_id.max(id as usize);
                }
            }
        }
        let mut tokens = vec![String::new(); max_id + 1];
        for (tok, v) in vocab_obj {
            if let Some(id) = v.as_u64() {
                tokens[id as usize] = tok.clone();
            }
        }
        let mut special_tokens = Vec::new();
        if let Some(added) = root.get("added_tokens").and_then(|v| v.as_array()) {
            for item in added {
                if let (Some(content), Some(id)) = (
                    item.get("content").and_then(|v| v.as_str()),
                    item.get("id").and_then(|v| v.as_u64()),
                ) {
                    tokens[id as usize] = content.to_owned();
                    let is_spec = item
                        .get("special")
                        .and_then(|v| v.as_bool())
                        .unwrap_or(true);
                    if is_spec || is_deepseek_v41_control_token(content) {
                        special_tokens.push((content.to_owned(), id as u32));
                    }
                }
            }
        }
        let mut token_to_id = HashMap::with_capacity(tokens.len());
        for (idx, tok) in tokens.iter().enumerate() {
            if !tok.is_empty() {
                token_to_id.insert(tok.clone(), idx as u32);
            }
        }
        let mut merges = HashMap::new();
        if let Some(raw_merges) = model.get("merges").and_then(|v| v.as_array()) {
            for (rank, entry) in raw_merges.iter().enumerate() {
                if let Some(s) = entry.as_str() {
                    if let Some((a, b)) = s.split_once(' ') {
                        merges.insert((a.to_owned(), b.to_owned()), rank);
                    }
                } else if let Some(pair) = entry.as_array()
                    && pair.len() == 2
                    && let (Some(a), Some(b)) = (pair[0].as_str(), pair[1].as_str())
                {
                    merges.insert((a.to_owned(), b.to_owned()), rank);
                }
            }
        }

        let mut bos_token_id = None;
        let mut eos_token_id = None;
        let mut eot_token_id = None;
        let mut add_bos_token = false;
        let mut chat_template = None;

        let tok_cfg_path = dir.join("tokenizer_config.json");
        if let Ok(cfg_bytes) = std::fs::read(&tok_cfg_path)
            && let Ok(cfg) = serde_json::from_slice::<serde_json::Value>(&cfg_bytes)
        {
            let resolve_tok = |val: Option<&serde_json::Value>| -> Option<u32> {
                let s = val.and_then(|v| {
                    v.as_str()
                        .or_else(|| v.get("content").and_then(|c| c.as_str()))
                })?;
                token_to_id.get(s).copied()
            };
            bos_token_id = resolve_tok(cfg.get("bos_token"));
            eos_token_id = resolve_tok(cfg.get("eos_token"));
            eot_token_id = resolve_tok(cfg.get("eot_token"));
            add_bos_token = cfg
                .get("add_bos_token")
                .and_then(|v| v.as_bool())
                .unwrap_or(false);
            chat_template = cfg
                .get("chat_template")
                .and_then(|v| v.as_str())
                .map(ToOwned::to_owned);
        }
        if chat_template.is_none() {
            let jinja_path = dir.join("chat_template.jinja");
            if let Ok(s) = std::fs::read_to_string(&jinja_path) {
                chat_template = Some(s);
            }
        }

        let eos_token_id = eos_token_id
            .or_else(|| token_to_id.get("<|content_model_end_sampling|>").copied())
            .or_else(|| token_to_id.get("<|ernie:im_end|>").copied())
            .or_else(|| token_to_id.get("<|im_end|>").copied())
            .or_else(|| token_to_id.get("[e~[").copied())
            .or_else(|| token_to_id.get("</s>").copied())
            .or_else(|| token_to_id.get("<｜end▁of▁sentence｜>").copied())
            .unwrap_or(0);
        let eot_token_id = eot_token_id
            .or_else(|| token_to_id.get("<turn|>").copied())
            .or_else(|| token_to_id.get("<end_of_turn>").copied())
            .or_else(|| token_to_id.get("<|content_model_end_sampling|>").copied())
            .or_else(|| token_to_id.get("<|ernie:im_end|>").copied())
            .or_else(|| token_to_id.get("<|im_end|>").copied())
            .or_else(|| token_to_id.get("<|eot|>").copied())
            .or_else(|| token_to_id.get("<|eot_id|>").copied())
            .or_else(|| token_to_id.get("<｜end▁of▁sentence｜>").copied())
            .or_else(|| token_to_id.get("</s>").copied());
        special_tokens.sort_by_key(|a| std::cmp::Reverse(a.0.len()));
        let scores = vec![0.0; tokens.len()];
        let (byte_encoder, byte_decoder) = build_gpt2_byte_maps();

        Ok(Self {
            kind,
            tokens,
            token_to_id,
            merges,
            scores,
            special_tokens,
            bos_token_id,
            eos_token_id,
            eot_token_id,
            add_bos_token,
            chat_template,
            byte_encoder,
            byte_decoder,
        })
    }

    pub fn vocab_size(&self) -> usize {
        self.tokens.len()
    }

    pub fn is_stop_token(&self, id: u32) -> bool {
        id == self.eos_token_id || self.eot_token_id == Some(id)
    }

    /// Encode text into token IDs (handling special tokens and BPE/SentencePiece).
    pub fn encode(&self, text: &str, add_bos: bool) -> Vec<u32> {
        let mut ids = Vec::new();
        if add_bos && let Some(bos) = self.bos_token_id {
            let already_starts_with_bos = self
                .tokens
                .get(bos as usize)
                .is_some_and(|s| !s.is_empty() && text.starts_with(s.as_str()));
            if !already_starts_with_bos {
                ids.push(bos);
            }
        }

        let mut cursor = 0usize;
        while cursor < text.len() {
            let rest = &text[cursor..];
            if let Some((sym, id)) = self
                .special_tokens
                .iter()
                .find(|(s, _)| !s.is_empty() && rest.starts_with(s.as_str()))
            {
                ids.push(*id);
                cursor += sym.len();
                continue;
            }

            // Find next special token occurrence to bound plain text span.
            let mut next_special = text.len();
            for (sym, _) in &self.special_tokens {
                if !sym.is_empty()
                    && let Some(pos) = rest.find(sym.as_str())
                {
                    next_special = next_special.min(cursor + pos);
                }
            }
            let span = &text[cursor..next_special];
            match self.kind {
                TokenizerKind::ByteLevelBpe => self.encode_byte_bpe(span, &mut ids),
                TokenizerKind::SentencePiece => self.encode_spm(span, &mut ids),
            }
            cursor = next_special;
        }
        ids
    }

    fn encode_byte_bpe(&self, text: &str, out: &mut Vec<u32>) {
        // Simple GPT-2/Qwen pre-tokenization: split whitespace boundaries while preserving leading spaces.
        for chunk in split_pre_tokens(text) {
            let mapped: String = chunk
                .as_bytes()
                .iter()
                .map(|&b| self.byte_encoder[b as usize])
                .collect();
            let mut symbols: Vec<String> = mapped.chars().map(|c| c.to_string()).collect();
            if symbols.is_empty() {
                continue;
            }

            if !self.merges.is_empty() {
                symbols = merge_symbols_by_rank(symbols, &self.merges);
            }

            let mut ch_buf = [0u8; 4];
            for sym in symbols {
                if let Some(&id) = self.token_to_id.get(&sym) {
                    out.push(id);
                } else {
                    for ch in sym.chars() {
                        let ch_str = ch.encode_utf8(&mut ch_buf);
                        if let Some(&id) = self.token_to_id.get(ch_str) {
                            out.push(id);
                        }
                    }
                }
            }
        }
    }

    fn encode_spm(&self, text: &str, out: &mut Vec<u32>) {
        if text.is_empty() {
            return;
        }
        let replaced = text.replace(' ', "\u{2581}");
        let mut symbols: Vec<String> = replaced.chars().map(|c| c.to_string()).collect();

        if !self.merges.is_empty() {
            symbols = merge_symbols_by_rank(symbols, &self.merges);
        } else {
            symbols = merge_symbols_by_score(symbols, &self.token_to_id, &self.scores);
        }

        for sym in symbols {
            if let Some(&id) = self.token_to_id.get(&sym) {
                out.push(id);
            } else {
                for b in sym.as_bytes() {
                    let hex = format!("<0x{b:02X}>");
                    if let Some(&id) = self.token_to_id.get(&hex) {
                        out.push(id);
                    } else if let Some(&unk) = self.token_to_id.get("<unk>") {
                        out.push(unk);
                    }
                }
            }
        }
    }

    /// Decode token IDs back into UTF-8 text.
    pub fn decode(&self, ids: &[u32], skip_special: bool) -> String {
        let mut raw_bytes = Vec::new();
        let mut text_out = String::new();
        let special_set: BTreeMap<u32, &str> = self
            .special_tokens
            .iter()
            .map(|(s, id)| (*id, s.as_str()))
            .collect();

        for &id in ids {
            if skip_special && special_set.contains_key(&id) {
                continue;
            }
            let Some(tok) = self.tokens.get(id as usize) else {
                continue;
            };
            if special_set.contains_key(&id) {
                if !raw_bytes.is_empty() {
                    text_out.push_str(&String::from_utf8_lossy(&raw_bytes));
                    raw_bytes.clear();
                }
                text_out.push_str(tok);
                continue;
            }

            match self.kind {
                TokenizerKind::ByteLevelBpe => {
                    for ch in tok.chars() {
                        if let Some(&b) = self.byte_decoder.get(&ch) {
                            raw_bytes.push(b);
                        } else {
                            if !raw_bytes.is_empty() {
                                text_out.push_str(&String::from_utf8_lossy(&raw_bytes));
                                raw_bytes.clear();
                            }
                            text_out.push(ch);
                        }
                    }
                }
                TokenizerKind::SentencePiece => {
                    if tok.starts_with("<0x")
                        && tok.ends_with('>')
                        && tok.len() == 6
                        && let Ok(byte) = u8::from_str_radix(&tok[3..5], 16)
                    {
                        raw_bytes.push(byte);
                        continue;
                    }
                    if !raw_bytes.is_empty() {
                        text_out.push_str(&String::from_utf8_lossy(&raw_bytes));
                        raw_bytes.clear();
                    }
                    text_out.push_str(&tok.replace('\u{2581}', " "));
                }
            }
        }
        if !raw_bytes.is_empty() {
            text_out.push_str(&String::from_utf8_lossy(&raw_bytes));
        }
        text_out
    }

    /// Format OpenAI chat messages using MiniMax M3, Gemma 4, Gemma 2/3, Llama-3, Inkling 2, ERNIE 5.5, Mistral v15 (NemoChonk), or ChatML templates.
    pub fn apply_chat_template(
        &self,
        messages: &[ChatMessage],
        add_generation_prompt: bool,
    ) -> String {
        let is_minimax_m3 = self.token_to_id.contains_key("]~b]")
            || self
                .chat_template
                .as_deref()
                .is_some_and(|t| t.contains("]~b]"));
        let is_gemma4 = !is_minimax_m3
            && (self.token_to_id.contains_key("<|turn>")
                || self
                    .chat_template
                    .as_deref()
                    .is_some_and(|t| t.contains("<|turn>")));
        let is_gemma = !is_minimax_m3
            && !is_gemma4
            && (self.token_to_id.contains_key("<start_of_turn>")
                || self
                    .chat_template
                    .as_deref()
                    .is_some_and(|t| t.contains("<start_of_turn>")));
        let is_llama3 = !is_minimax_m3
            && !is_gemma4
            && !is_gemma
            && (self.token_to_id.contains_key("<|start_header_id|>")
                || self
                    .chat_template
                    .as_deref()
                    .is_some_and(|t| t.contains("start_header_id")));
        let is_inkling2 = !is_minimax_m3
            && !is_gemma4
            && !is_gemma
            && !is_llama3
            && (self.token_to_id.contains_key("<|message_user|>")
                || self
                    .chat_template
                    .as_deref()
                    .is_some_and(|t| t.contains("<|message_user|>")));
        let is_ernie55 = !is_minimax_m3
            && !is_gemma4
            && !is_gemma
            && !is_llama3
            && !is_inkling2
            && (self.token_to_id.contains_key("<|ernie:im_start|>")
                || self
                    .chat_template
                    .as_deref()
                    .is_some_and(|t| t.contains("<|ernie:im_start|>")));
        let is_nemochonk = !is_minimax_m3
            && !is_gemma4
            && !is_gemma
            && !is_llama3
            && !is_inkling2
            && !is_ernie55
            && (self.token_to_id.contains_key("[MODEL_SETTINGS]")
                || self
                    .chat_template
                    .as_deref()
                    .is_some_and(|t| t.contains("[MODEL_SETTINGS]")));
        let is_muse_glimmer = !is_minimax_m3
            && !is_gemma4
            && !is_gemma
            && !is_llama3
            && !is_inkling2
            && !is_ernie55
            && !is_nemochonk
            && ((self.token_to_id.contains_key("<|start|>")
                && self.token_to_id.contains_key("<|message|>")
                && self.token_to_id.contains_key("<|eot|>"))
                || self
                    .chat_template
                    .as_deref()
                    .is_some_and(|t| t.contains("<|start|>system<|message|>")));
        let is_deepseek_v41 = !is_minimax_m3
            && !is_gemma4
            && !is_gemma
            && !is_llama3
            && !is_inkling2
            && !is_ernie55
            && !is_nemochonk
            && !is_muse_glimmer
            && self.token_to_id.contains_key("<｜User｜>")
            && self.token_to_id.contains_key("<｜Assistant｜>");

        let mut out = String::new();
        if is_minimax_m3 {
            out.push_str("]~!b[");
            for msg in messages {
                out.push_str("]~b]");
                match msg.role.as_str() {
                    "assistant" | "ai" => {
                        out.push_str("ai\n</mm:think>");
                        out.push_str(&msg.content);
                        out.push_str("[e~[\n");
                    }
                    role => {
                        out.push_str(role);
                        out.push('\n');
                        out.push_str(&msg.content);
                        out.push_str("[e~[\n");
                    }
                }
            }
            if add_generation_prompt {
                out.push_str("]~b]ai\n</mm:think>");
            }
        } else if is_gemma4 {
            for msg in messages {
                let role = match msg.role.as_str() {
                    "assistant" => "model",
                    other => other,
                };
                out.push_str("<|turn>");
                out.push_str(role);
                out.push('\n');
                out.push_str(&msg.content);
                out.push_str("<turn|>\n");
            }
            if add_generation_prompt {
                out.push_str("<|turn>model\n");
                if self.token_to_id.contains_key("<|channel>")
                    && self.token_to_id.contains_key("<channel|>")
                {
                    out.push_str("<|channel>thought\n<channel|>");
                }
            }
        } else if is_gemma {
            for msg in messages {
                let role = match msg.role.as_str() {
                    "assistant" => "model",
                    other => other,
                };
                out.push_str("<start_of_turn>");
                out.push_str(role);
                out.push('\n');
                out.push_str(&msg.content);
                out.push_str("<end_of_turn>\n");
            }
            if add_generation_prompt {
                out.push_str("<start_of_turn>model\n");
            }
        } else if is_llama3 {
            if self.token_to_id.contains_key("<|begin_of_text|>") {
                out.push_str("<|begin_of_text|>");
            }
            for msg in messages {
                out.push_str("<|start_header_id|>");
                out.push_str(&msg.role);
                out.push_str("<|end_header_id|>\n\n");
                out.push_str(&msg.content);
                out.push_str("<|eot_id|>");
            }
            if add_generation_prompt {
                out.push_str("<|start_header_id|>assistant<|end_header_id|>\n\n");
            }
        } else if is_inkling2 {
            let mut effort_emitted = false;
            for msg in messages {
                if !effort_emitted && msg.role != "system" {
                    out.push_str(
                        "<|message_system|><|content_text|>Thinking effort level: 0<|end_message|>",
                    );
                    effort_emitted = true;
                }
                let rtok = match msg.role.as_str() {
                    "user" => "<|message_user|>",
                    "assistant" | "model" => "<|message_model|>",
                    "system" => "<|message_system|>",
                    "tool" => "<|message_tool|>",
                    _ => "<|message_user|>",
                };
                out.push_str(rtok);
                out.push_str("<|content_text|>");
                out.push_str(&msg.content);
                out.push_str("<|end_message|>");
                if msg.role == "assistant" || msg.role == "model" {
                    out.push_str("<|content_model_end_sampling|>");
                }
            }
            if !effort_emitted {
                out.push_str(
                    "<|message_system|><|content_text|>Thinking effort level: 0<|end_message|>",
                );
            }
            if add_generation_prompt {
                out.push_str("<|message_model|><|content_text|>");
            }
        } else if is_ernie55 {
            out.push_str("<|ernie:im_start|>system\n");
            let skip_first_sys = messages.first().is_some_and(|m| m.role == "system");
            if skip_first_sys {
                out.push_str("<ernie:system_setting>\n");
                out.push_str(&messages[0].content);
                out.push_str("\n</ernie:system_setting>\n");
            }
            out.push_str("<ernie:global_setting>\n</ernie:global_setting><|ernie:im_end|>\n");
            let mut first_turn = true;
            for msg in messages.iter().skip(usize::from(skip_first_sys)) {
                if !first_turn {
                    out.push('\n');
                }
                first_turn = false;
                match msg.role.as_str() {
                    "assistant" => {
                        out.push_str("<|ernie:im_start|>assistant\n<ernie:think></ernie:think>");
                        out.push_str(&msg.content);
                        out.push_str("<|ernie:im_end|>");
                    }
                    "tool" => {
                        out.push_str("<|ernie:im_start|>tool\n<ernie:tool_output>");
                        out.push_str(&msg.content);
                        out.push_str("</ernie:tool_output><|ernie:im_end|>");
                    }
                    role => {
                        out.push_str("<|ernie:im_start|>");
                        out.push_str(role);
                        out.push('\n');
                        out.push_str(&msg.content);
                        out.push_str("<|ernie:im_end|>");
                    }
                }
            }
            if add_generation_prompt {
                out.push_str("\n<|ernie:im_start|>assistant\n<ernie:think></ernie:think>");
            }
        } else if is_nemochonk {
            let has_think = self.token_to_id.contains_key("[THINK]")
                && self.token_to_id.contains_key("[/THINK]");
            if self.token_to_id.contains_key("<s>") {
                out.push_str("<s>");
            }
            let mut first_user = true;
            let mut idx = 0usize;
            while idx < messages.len() {
                let role = messages[idx].role.as_str();
                match role {
                    "system" => {
                        out.push_str("[SYSTEM_PROMPT]");
                        out.push_str(&messages[idx].content);
                        out.push_str("[/SYSTEM_PROMPT]");
                        idx += 1;
                    }
                    "user" => {
                        if first_user {
                            first_user = false;
                            out.push_str(
                                "[MODEL_SETTINGS]{\"reasoning_effort\": \"low\"}[/MODEL_SETTINGS]",
                            );
                        }
                        out.push_str("[INST]");
                        while idx < messages.len() && messages[idx].role == "user" {
                            if idx > 0 && messages[idx - 1].role == "user" {
                                out.push_str("\n\n");
                            }
                            out.push_str(&messages[idx].content);
                            idx += 1;
                        }
                        out.push_str("[/INST]");
                    }
                    "assistant" => {
                        if has_think {
                            out.push_str("[THINK][/THINK]");
                        }
                        while idx < messages.len() && messages[idx].role == "assistant" {
                            if idx > 0 && messages[idx - 1].role == "assistant" {
                                out.push_str("\n\n");
                            }
                            out.push_str(&messages[idx].content);
                            idx += 1;
                        }
                        out.push_str("</s>");
                    }
                    "tool" => {
                        while idx < messages.len() && messages[idx].role == "tool" {
                            out.push_str("[TOOL_RESULTS]");
                            out.push_str(&messages[idx].content);
                            out.push_str("[/TOOL_RESULTS]");
                            idx += 1;
                        }
                    }
                    _ => {
                        out.push_str(&messages[idx].content);
                        idx += 1;
                    }
                }
            }
            if add_generation_prompt && has_think {
                out.push_str("[THINK][/THINK]");
            }
        } else if is_muse_glimmer {
            let first_sys = messages
                .first()
                .filter(|m| m.role == "system")
                .map(|m| m.content.as_str());
            let rest = if first_sys.is_some() {
                &messages[1..]
            } else {
                messages
            };
            out.push_str("<|start|>system<|message|>You are an open source large language model trained by Meta Superintelligence Labs\n\nKnowledge cutoff: 2026-02-28.");
            if let Some(sys) = first_sys {
                out.push_str("\n\n");
                out.push_str(sys);
            }
            out.push_str("\n\nReasoning strength: 8.\n\nValid recipients: self, user<|eot|>");
            for msg in rest {
                match msg.role.as_str() {
                    "assistant" => {
                        out.push_str("<|start|>assistant to=user<|message|>");
                        out.push_str(&msg.content);
                        out.push_str("<|eot|>");
                    }
                    "tool" => {
                        out.push_str("<|start|>tool<|message|><tool_output>\n");
                        out.push_str(&msg.content);
                        out.push_str("\n</tool_output><|eot|>");
                    }
                    role => {
                        out.push_str("<|start|>");
                        out.push_str(role);
                        out.push_str("<|message|>");
                        out.push_str(&msg.content);
                        out.push_str("<|eot|>");
                    }
                }
            }
            if add_generation_prompt {
                out.push_str("<|start|>assistant to=user<|message|>");
            }
        } else if is_deepseek_v41 {
            if self.token_to_id.contains_key("<｜begin▁of▁sentence｜>") {
                out.push_str("<｜begin▁of▁sentence｜>");
            }
            let has_close_think = self.token_to_id.contains_key("</think>");
            let has_system = self.token_to_id.contains_key("<｜System｜>");
            let has_eos = self.token_to_id.contains_key("<｜end▁of▁sentence｜>");
            let mut assistant_open = false;
            for (idx, msg) in messages.iter().enumerate() {
                let next_wants_assistant =
                    messages.get(idx + 1).is_some_and(|m| m.role == "assistant")
                        || (idx + 1 == messages.len() && add_generation_prompt);
                match msg.role.as_str() {
                    "system" => {
                        if has_system {
                            out.push_str("<｜System｜>");
                        }
                        out.push_str(&msg.content);
                        if idx > 0 && next_wants_assistant {
                            out.push_str("<｜Assistant｜>");
                            if has_close_think {
                                out.push_str("</think>");
                            }
                            assistant_open = true;
                        }
                    }
                    "assistant" => {
                        if !assistant_open {
                            out.push_str("<｜Assistant｜>");
                            if has_close_think {
                                out.push_str("</think>");
                            }
                        }
                        out.push_str(&msg.content);
                        if has_eos {
                            out.push_str("<｜end▁of▁sentence｜>");
                        }
                        assistant_open = false;
                    }
                    "tool" => {
                        out.push_str("<｜User｜><tool_result>");
                        out.push_str(&msg.content);
                        out.push_str("</tool_result>");
                        if next_wants_assistant {
                            out.push_str("<｜Assistant｜>");
                            if has_close_think {
                                out.push_str("</think>");
                            }
                            assistant_open = true;
                        }
                    }
                    _ => {
                        out.push_str("<｜User｜>");
                        out.push_str(&msg.content);
                        if next_wants_assistant {
                            out.push_str("<｜Assistant｜>");
                            if has_close_think {
                                out.push_str("</think>");
                            }
                            assistant_open = true;
                        }
                    }
                }
            }
            if add_generation_prompt && !assistant_open {
                out.push_str("<｜Assistant｜>");
                if has_close_think {
                    out.push_str("</think>");
                }
            }
        } else {
            // ChatML (Qwen2 / Qwen2.5 / Qwen3 / Qwen4 / Yi / Hermes)
            let has_think = self.token_to_id.contains_key("<think>")
                && self.token_to_id.contains_key("</think>");
            for msg in messages {
                out.push_str("<|im_start|>");
                out.push_str(&msg.role);
                out.push('\n');
                if has_think && msg.role == "assistant" {
                    out.push_str("<think></think>");
                }
                out.push_str(&msg.content);
                out.push_str("<|im_end|>\n");
            }
            if add_generation_prompt {
                out.push_str("<|im_start|>assistant\n");
                if has_think {
                    out.push_str("<think></think>");
                }
            }
        }
        out
    }
}
