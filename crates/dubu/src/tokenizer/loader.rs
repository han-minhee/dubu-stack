use super::*;

fn build_encode_trie(
    special_tokens: &[(String, u32)],
    token_to_id: &HashMap<String, u32>,
) -> codec::SpecialTokenTrie {
    let mut entries: Vec<(String, u32)> = special_tokens.to_vec();
    let mut seen: std::collections::HashSet<&str> =
        special_tokens.iter().map(|(s, _)| s.as_str()).collect();
    for (tok, &id) in token_to_id {
        if is_encode_atomic_token(tok) && seen.insert(tok.as_str()) {
            entries.push((tok.clone(), id));
        }
    }
    entries.sort_by_key(|a| std::cmp::Reverse(a.0.len()));
    codec::SpecialTokenTrie::from_special_tokens(&entries)
}

fn parse_hf_chat_template(val: &serde_json::Value) -> Option<String> {
    if let Some(s) = val.as_str() {
        Some(s.to_owned())
    } else if let Some(arr) = val.as_array() {
        let joined: String = arr
            .iter()
            .filter_map(|e| e.get("template").and_then(|t| t.as_str()))
            .collect::<Vec<_>>()
            .join("\n");
        (!joined.is_empty()).then_some(joined)
    } else {
        None
    }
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
        let chat_template = meta
            .get_str("tokenizer.chat_template")
            .map(ToOwned::to_owned);
        let families =
            ControlFamilies::detect(tokens.iter().map(String::as_str), chat_template.as_deref());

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
                || families.is_control(tok)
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
            .or_else(|| token_to_id.get("<｜hy_end:opensource｜>").copied())
            .or_else(|| token_to_id.get("<｜hy_EOT｜>").copied())
            .or_else(|| token_to_id.get("<|role_end|>").copied())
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
            .or_else(|| token_to_id.get("<｜hy_end:opensource｜>").copied())
            .or_else(|| token_to_id.get("<｜hy_EOT｜>").copied())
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

        let (byte_encoder, byte_decoder) = build_gpt2_byte_maps();
        let special_trie = build_encode_trie(&special_tokens, &token_to_id);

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
            special_trie,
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
        let families = ControlFamilies::detect(
            snap.tokens.iter().map(String::as_str),
            snap.chat_template.as_deref(),
        );
        let mut special_tokens = snap.special_tokens;
        for (idx, tok) in snap.tokens.iter().enumerate() {
            if families.is_control(tok)
                && !special_tokens
                    .iter()
                    .any(|(t, id)| *id == idx as u32 || t == tok)
            {
                let id = idx as u32;
                special_tokens.push((tok.clone(), id));
                token_to_id.insert(tok.clone(), id);
            }
        }
        special_tokens.sort_by_key(|a| std::cmp::Reverse(a.0.len()));
        let (byte_encoder, byte_decoder) = build_gpt2_byte_maps();
        let special_trie = build_encode_trie(&special_tokens, &token_to_id);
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
            special_trie,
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
        let template_for_families = std::fs::read(dir.join("tokenizer_config.json"))
            .ok()
            .and_then(|b| serde_json::from_slice::<serde_json::Value>(&b).ok())
            .and_then(|c| c.get("chat_template").and_then(parse_hf_chat_template))
            .or_else(|| std::fs::read_to_string(dir.join("chat_template.jinja")).ok());
        let mut added_entries = Vec::new();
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
                    added_entries.push((content.to_owned(), id as u32, is_spec));
                }
            }
        }
        let families = ControlFamilies::detect(
            tokens.iter().map(String::as_str),
            template_for_families.as_deref(),
        );
        let mut special_tokens = Vec::new();
        for (content, id, is_spec) in added_entries {
            if is_spec || families.is_control(&content) {
                special_tokens.push((content, id));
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
            chat_template = cfg.get("chat_template").and_then(parse_hf_chat_template);
        }
        if chat_template.is_none() {
            let jinja_path = dir.join("chat_template.jinja");
            if let Ok(s) = std::fs::read_to_string(&jinja_path) {
                chat_template = Some(s);
            }
        }

        let eos_token_id = eos_token_id
            .or_else(|| token_to_id.get("<｜hy_end:opensource｜>").copied())
            .or_else(|| token_to_id.get("<｜hy_EOT｜>").copied())
            .or_else(|| token_to_id.get("<|content_model_end_sampling|>").copied())
            .or_else(|| token_to_id.get("<|ernie:im_end|>").copied())
            .or_else(|| token_to_id.get("<|im_end|>").copied())
            .or_else(|| token_to_id.get("[e~[").copied())
            .or_else(|| token_to_id.get("</s>").copied())
            .or_else(|| token_to_id.get("<｜end▁of▁sentence｜>").copied())
            .unwrap_or(0);
        let eot_token_id = eot_token_id
            .or_else(|| token_to_id.get("<｜hy_end:opensource｜>").copied())
            .or_else(|| token_to_id.get("<｜hy_EOT｜>").copied())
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
        let special_trie = build_encode_trie(&special_tokens, &token_to_id);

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
            special_trie,
        })
    }
}
