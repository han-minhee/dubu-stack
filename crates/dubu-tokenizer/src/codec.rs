use super::*;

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

    fn encode_byte_bpe_with_chunks(&self, chunks: Vec<&str>, out: &mut Vec<u32>) {
        for chunk in chunks {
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

    fn encode_byte_bpe(&self, text: &str, out: &mut Vec<u32>) {
        self.encode_byte_bpe_with_chunks(split_pre_tokens(text), out);
    }

    /// Encode plain text using DeepSeek-V4.1-Flash-1214's exact 3-stage `Split(Isolated)`
    /// pre-tokenizer sequence without prepending BOS/EOS tokens.
    pub fn encode_deepseek_v41_plain(&self, text: &str) -> Vec<u32> {
        let mut ids = Vec::new();
        let match_tokens = if self.added_tokens.is_empty() {
            &self.special_tokens
        } else {
            &self.added_tokens
        };
        let mut cursor = 0usize;
        while cursor < text.len() {
            let rest = &text[cursor..];
            if let Some((sym, id)) = match_tokens
                .iter()
                .find(|(s, _)| !s.is_empty() && rest.starts_with(s.as_str()))
            {
                ids.push(*id);
                cursor += sym.len();
                continue;
            }
            let mut next_special = text.len();
            for (sym, _) in match_tokens {
                if !sym.is_empty()
                    && let Some(pos) = rest.find(sym.as_str())
                {
                    next_special = next_special.min(cursor + pos);
                }
            }
            let span = &text[cursor..next_special];
            self.encode_byte_bpe_with_chunks(split_deepseek_v41_pre_tokens(span), &mut ids);
            cursor = next_special;
        }
        ids
    }

    /// Decode each non-special ByteLevel-BPE vocabulary entry back to raw bytes.
    ///
    /// Special tokens and entries containing characters outside the GPT-2 byte alphabet return
    /// `None`, matching `load_recipient_id_to_bytes` in the clean-room Engram graft reference.
    pub fn byte_level_id_to_bytes(&self) -> Vec<Option<Vec<u8>>> {
        let mut is_special = vec![false; self.tokens.len()];
        for &(_, id) in &self.special_tokens {
            if let Some(flag) = is_special.get_mut(id as usize) {
                *flag = true;
            }
        }
        self.tokens
            .iter()
            .enumerate()
            .map(|(id, tok)| {
                if is_special[id] || tok.is_empty() {
                    return None;
                }
                let mut raw = Vec::with_capacity(tok.len());
                for ch in tok.chars() {
                    let &b = self.byte_decoder.get(&ch)?;
                    raw.push(b);
                }
                Some(raw)
            })
            .collect()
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
}
