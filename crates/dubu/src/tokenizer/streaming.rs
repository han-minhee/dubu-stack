//! Incremental UTF-8 safe streaming detokenizer for byte-level BPE and SentencePiece.

use super::*;
use std::collections::HashSet;

/// Buffers raw bytes across incremental token emissions so multi-byte UTF-8 sequences
/// (such as Korean Hangul, CJK, or 4-byte emoji) split across BPE tokens never emit `U+FFFD`.
pub struct StreamingDecoder<'a> {
    tok: &'a Tokenizer,
    skip_special: bool,
    special_ids: HashSet<u32>,
    pending_bytes: Vec<u8>,
}

impl<'a> StreamingDecoder<'a> {
    pub fn new(tok: &'a Tokenizer, skip_special: bool) -> Self {
        let special_ids = tok.special_tokens.iter().map(|(_, id)| *id).collect();
        Self {
            tok,
            skip_special,
            special_ids,
            pending_bytes: Vec::new(),
        }
    }

    pub fn pending_len(&self) -> usize {
        self.pending_bytes.len()
    }

    pub fn reset(&mut self) {
        self.pending_bytes.clear();
    }

    /// Feed one token ID and return all newly completed UTF-8 text.
    pub fn push(&mut self, token_id: u32) -> String {
        let mut out = String::new();
        self.push_into(token_id, &mut out);
        out
    }

    /// Feed a slice of token IDs and return all newly completed UTF-8 text.
    pub fn push_batch(&mut self, token_ids: &[u32]) -> String {
        let mut out = String::new();
        for &id in token_ids {
            self.push_into(id, &mut out);
        }
        out
    }

    /// Flush any remaining buffered bytes at end-of-stream (replacing incomplete UTF-8 with `U+FFFD`).
    pub fn flush(&mut self) -> String {
        if self.pending_bytes.is_empty() {
            return String::new();
        }
        let flushed = String::from_utf8_lossy(&self.pending_bytes).into_owned();
        self.pending_bytes.clear();
        flushed
    }

    fn push_into(&mut self, token_id: u32, out: &mut String) {
        let Some(tok_str) = self.tok.tokens.get(token_id as usize) else {
            return;
        };
        let is_special = self.special_ids.contains(&token_id);
        if is_special && self.skip_special && !is_reasoning_delimiter_token(tok_str) {
            return;
        }
        if is_special {
            self.flush_into(out);
            out.push_str(tok_str);
            return;
        }

        match self.tok.kind {
            TokenizerKind::ByteLevelBpe => {
                for ch in tok_str.chars() {
                    if let Some(&b) = self.tok.byte_decoder.get(&ch) {
                        self.pending_bytes.push(b);
                    } else {
                        self.flush_into(out);
                        out.push(ch);
                    }
                }
            }
            TokenizerKind::SentencePiece => {
                if tok_str.starts_with("<0x")
                    && tok_str.ends_with('>')
                    && tok_str.len() == 6
                    && let Ok(byte) = u8::from_str_radix(&tok_str[3..5], 16)
                {
                    self.pending_bytes.push(byte);
                } else {
                    self.flush_into(out);
                    out.push_str(&tok_str.replace('\u{2581}', " "));
                }
            }
        }
        self.drain_valid_utf8(out);
    }

    fn flush_into(&mut self, out: &mut String) {
        if !self.pending_bytes.is_empty() {
            out.push_str(&String::from_utf8_lossy(&self.pending_bytes));
            self.pending_bytes.clear();
        }
    }

    fn drain_valid_utf8(&mut self, out: &mut String) {
        loop {
            match std::str::from_utf8(&self.pending_bytes) {
                Ok(valid) => {
                    out.push_str(valid);
                    self.pending_bytes.clear();
                    break;
                }
                Err(err) => {
                    let valid_up_to = err.valid_up_to();
                    if valid_up_to > 0 {
                        if let Ok(prefix) = std::str::from_utf8(&self.pending_bytes[..valid_up_to])
                        {
                            out.push_str(prefix);
                        }
                        self.pending_bytes.drain(..valid_up_to);
                    }
                    match err.error_len() {
                        Some(bad_len) => {
                            out.push('\u{FFFD}');
                            let drop_len = bad_len.min(self.pending_bytes.len());
                            self.pending_bytes.drain(..drop_len);
                        }
                        None => {
                            // Incomplete trailing UTF-8 sequence; wait for the next token.
                            break;
                        }
                    }
                }
            }
        }
    }
}
