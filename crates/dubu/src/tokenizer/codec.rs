use super::*;

#[derive(Debug, Clone)]
struct TrieNode {
    children: Vec<(u8, u32)>,
    token: Option<u32>,
}

/// Byte-indexed prefix trie for single-pass longest-match special-token scanning.
#[derive(Debug, Clone)]
pub(super) struct SpecialTokenTrie {
    root_next: [u32; 256],
    nodes: Vec<TrieNode>,
}

impl SpecialTokenTrie {
    pub(super) fn from_special_tokens(special_tokens: &[(String, u32)]) -> Self {
        let mut root_next = [u32::MAX; 256];
        let mut nodes = Vec::new();
        for (sym, id) in special_tokens {
            let bytes = sym.as_bytes();
            if bytes.is_empty() {
                continue;
            }
            let first = bytes[0] as usize;
            let mut cur = if root_next[first] == u32::MAX {
                let idx = nodes.len() as u32;
                nodes.push(TrieNode {
                    children: Vec::new(),
                    token: None,
                });
                root_next[first] = idx;
                idx
            } else {
                root_next[first]
            };
            for &b in &bytes[1..] {
                if let Some(&(_, next)) =
                    nodes[cur as usize].children.iter().find(|&&(k, _)| k == b)
                {
                    cur = next;
                } else {
                    let idx = nodes.len() as u32;
                    nodes.push(TrieNode {
                        children: Vec::new(),
                        token: None,
                    });
                    nodes[cur as usize].children.push((b, idx));
                    cur = idx;
                }
            }
            // Keep first entry for duplicate symbols (matching reverse-length-sorted linear scan).
            if nodes[cur as usize].token.is_none() {
                nodes[cur as usize].token = Some(*id);
            }
        }
        Self { root_next, nodes }
    }

    #[inline]
    pub(super) fn match_at(&self, bytes: &[u8]) -> Option<(usize, u32)> {
        let &first = bytes.first()?;
        let mut cur = self.root_next[first as usize];
        if cur == u32::MAX {
            return None;
        }
        let mut best = self.nodes[cur as usize].token.map(|id| (1usize, id));
        for (offset, &b) in bytes[1..].iter().enumerate() {
            let Some(&(_, next)) = self.nodes[cur as usize]
                .children
                .iter()
                .find(|&&(k, _)| k == b)
            else {
                break;
            };
            cur = next;
            if let Some(id) = self.nodes[cur as usize].token {
                best = Some((offset + 2, id));
            }
        }
        best
    }

    #[inline]
    pub(super) fn find_next(&self, bytes: &[u8], start: usize) -> Option<(usize, usize, u32)> {
        let mut i = start;
        while i < bytes.len() {
            if self.root_next[bytes[i] as usize] != u32::MAX
                && let Some((len, id)) = self.match_at(&bytes[i..])
            {
                return Some((i, len, id));
            }
            i += 1;
        }
        None
    }
}

impl Tokenizer {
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

        let bytes = text.as_bytes();
        let mut cursor = 0usize;
        while cursor < text.len() {
            let Some((next_pos, match_len, tok_id)) = self.special_trie.find_next(bytes, cursor)
            else {
                self.encode_plain_span(&text[cursor..], &mut ids);
                break;
            };
            if next_pos > cursor {
                self.encode_plain_span(&text[cursor..next_pos], &mut ids);
            }
            ids.push(tok_id);
            cursor = next_pos + match_len;
        }
        ids
    }

    fn encode_plain_span(&self, span: &str, out: &mut Vec<u32>) {
        match self.kind {
            TokenizerKind::ByteLevelBpe => self.encode_byte_bpe(span, out),
            TokenizerKind::SentencePiece => self.encode_spm(span, out),
        }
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
        self.decode_impl(ids, skip_special, false)
    }

    /// Decode token IDs while keeping reasoning delimiter tokens even when `skip_special` is on.
    pub fn decode_preserving_reasoning(&self, ids: &[u32]) -> String {
        self.decode_impl(ids, true, true)
    }

    fn decode_impl(&self, ids: &[u32], skip_special: bool, preserve_reasoning: bool) -> String {
        let mut raw_bytes = Vec::new();
        let mut text_out = String::new();
        let special_set: BTreeMap<u32, &str> = self
            .special_tokens
            .iter()
            .map(|(s, id)| (*id, s.as_str()))
            .collect();

        for &id in ids {
            let Some(tok) = self.tokens.get(id as usize) else {
                continue;
            };
            if skip_special
                && special_set.contains_key(&id)
                && !(preserve_reasoning && is_reasoning_delimiter_token(tok))
            {
                continue;
            }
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
}
