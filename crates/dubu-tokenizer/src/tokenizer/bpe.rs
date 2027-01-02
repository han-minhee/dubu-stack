use std::cmp::Reverse;
use std::collections::{BinaryHeap, HashMap};

pub(super) fn is_mistral_control_token(tok: &str) -> bool {
    matches!(
        tok,
        "<s>"
            | "</s>"
            | "[INST]"
            | "[/INST]"
            | "[SYSTEM_PROMPT]"
            | "[/SYSTEM_PROMPT]"
            | "[MODEL_SETTINGS]"
            | "[/MODEL_SETTINGS]"
            | "[THINK]"
            | "[/THINK]"
            | "[TOOL_CALLS]"
            | "[ARGS]"
            | "[TOOL_RESULTS]"
            | "[/TOOL_RESULTS]"
    )
}

pub(super) fn is_deepseek_v41_control_token(tok: &str) -> bool {
    matches!(
        tok,
        "<｜begin▁of▁sentence｜>"
            | "<｜end▁of▁sentence｜>"
            | "<｜System｜>"
            | "<｜User｜>"
            | "<｜Assistant｜>"
            | "<｜latest_reminder｜>"
            | "<think>"
            | "</think>"
            | "<|EOT|>"
            | "｜DSML｜"
    )
}

pub(super) fn is_ling3_control_token(tok: &str) -> bool {
    matches!(
        tok,
        "<role>"
            | "</role>"
            | "<|role_end|>"
            | "<tool_call>"
            | "</tool_call>"
            | "<tool_response>"
            | "</tool_response>"
            | "<|startoftext|>"
            | "<|endoftext|>"
            | "<|vision_start|>"
            | "<|vision_end|>"
            | "<|image_pad|>"
            | "<|video_start|>"
            | "<|video_end|>"
            | "<|video_pad|>"
            | "<think>"
            | "</think>"
            | "<arg_key>"
            | "</arg_key>"
            | "<arg_value>"
            | "</arg_value>"
    )
}

pub(super) fn is_hy4_control_token(tok: &str) -> bool {
    matches!(
        tok,
        "<｜hy_start:opensource｜>"
            | "<｜hy_middle:opensource｜>"
            | "<｜hy_end:opensource｜>"
            | "<｜hy_pad:opensource｜>"
            | "<｜hy_EOT｜>"
            | "<｜reasoning_mode:opensource｜>"
            | "<think:opensource>"
            | "</think:opensource>"
            | "<tool_call:opensource>"
            | "</tool_call:opensource>"
            | "<tool_calls:opensource>"
            | "</tool_calls:opensource>"
            | "<tool_response:opensource>"
            | "</tool_response:opensource>"
            | "<arg_key:opensource>"
            | "</arg_key:opensource>"
            | "<arg_value:opensource>"
            | "</arg_value:opensource>"
            | "<｜hy_image▁start:opensource｜>"
            | "<｜hy_image▁end:opensource｜>"
            | "<｜hy_image▁pad:opensource｜>"
            | "<｜hy_image▁newline:opensource｜>"
            | "<｜hy_video▁start:opensource｜>"
            | "<｜hy_video▁end:opensource｜>"
            | "<｜hy_video▁pad:opensource｜>"
    )
}

pub(super) fn is_gemma4_control_token(tok: &str) -> bool {
    matches!(
        tok,
        "<|turn>" | "<turn|>" | "<|channel>" | "<channel|>" | "<|think|>"
    )
}

#[derive(Clone, Copy, Debug, Default)]
pub(super) struct ControlFamilies {
    mistral: bool,
    deepseek_v41: bool,
    ling3: bool,
    hy4: bool,
    gemma4: bool,
}

impl ControlFamilies {
    pub(super) fn detect<'a>(
        tokens: impl IntoIterator<Item = &'a str>,
        chat_template: Option<&str>,
    ) -> Self {
        let set: std::collections::HashSet<&'a str> = tokens.into_iter().collect();
        let has = |needle: &str| set.contains(needle);
        let template = chat_template.unwrap_or("");
        let gemma4 = has("<|turn>") || template.contains("<|turn>");
        let mistral = !gemma4
            && ((has("<s>") && has("[INST]"))
                || has("[MODEL_SETTINGS]")
                || template.contains("[INST]")
                || template.contains("[MODEL_SETTINGS]"));
        let hy4 = !gemma4
            && !mistral
            && (has("<｜hy_start:opensource｜>") || template.contains("<｜hy_start"));
        let ling3 = !gemma4
            && !mistral
            && !hy4
            && (has("<|role_end|>")
                || template.contains("Bailing V3")
                || template.contains("<|role_end|>")
                || (has("<tool_call>") && has("<arg_key>")));
        let deepseek_v41 = !gemma4
            && !mistral
            && !hy4
            && !ling3
            && has("<｜begin▁of▁sentence｜>")
            && has("<｜end▁of▁sentence｜>");
        Self {
            mistral,
            deepseek_v41,
            ling3,
            hy4,
            gemma4,
        }
    }

    pub(super) fn is_control(&self, tok: &str) -> bool {
        (self.mistral && is_mistral_control_token(tok))
            || (self.deepseek_v41 && is_deepseek_v41_control_token(tok))
            || (self.ling3 && is_ling3_control_token(tok))
            || (self.hy4 && is_hy4_control_token(tok))
            || (self.gemma4 && is_gemma4_control_token(tok))
    }
}

pub(super) fn is_encode_atomic_token(tok: &str) -> bool {
    is_reasoning_delimiter_token(tok)
        || matches!(
            tok,
            "<tool_call>" | "</tool_call>" | "<tool_response>" | "</tool_response>"
        )
}

pub(super) fn is_reasoning_delimiter_token(tok: &str) -> bool {
    matches!(
        tok,
        "<think>"
            | "</think>"
            | "<think:opensource>"
            | "</think:opensource>"
            | "[THINK]"
            | "[/THINK]"
            | "<ernie:think>"
            | "</ernie:think>"
            | "<mm:think>"
            | "</mm:think>"
            | "<|think|>"
            | "<|channel>"
            | "<channel|>"
    )
}

pub(super) fn split_pre_tokens(text: &str) -> Vec<&str> {
    let mut chunks = Vec::new();
    let mut i = 0usize;
    let bytes = text.as_bytes();
    let len = bytes.len();

    while i < len {
        let rest = &text[i..];
        // 1. Contractions: (?i:'s|'t|'re|'ve|'m|'ll|'d)
        if bytes[i] == b'\'' {
            let b1 = bytes.get(i + 1).map(|b| b.to_ascii_lowercase());
            let b2 = bytes.get(i + 2).map(|b| b.to_ascii_lowercase());
            let match_len = match (b1, b2) {
                (Some(b'r'), Some(b'e')) | (Some(b'v'), Some(b'e')) | (Some(b'l'), Some(b'l')) => 3,
                (Some(b's'), _) | (Some(b't'), _) | (Some(b'm'), _) | (Some(b'd'), _) => 2,
                _ => 0,
            };
            if match_len > 0 {
                chunks.push(&text[i..i + match_len]);
                i += match_len;
                continue;
            }
        }

        let mut chars = rest.char_indices();
        let Some((_, c0)) = chars.next() else {
            break;
        };
        let c0_len = c0.len_utf8();

        // 2. [^\r\n\p{L}\p{N}]?\p{L}+
        if c0.is_alphabetic() {
            let mut end = c0_len;
            for (off, ch) in chars {
                if ch.is_alphabetic() {
                    end = off + ch.len_utf8();
                } else {
                    break;
                }
            }
            chunks.push(&text[i..i + end]);
            i += end;
            continue;
        }
        if c0 != '\r'
            && c0 != '\n'
            && !c0.is_numeric()
            && let Some((off1, c1)) = chars.next()
            && c1.is_alphabetic()
        {
            let mut end = off1 + c1.len_utf8();
            for (off, ch) in chars {
                if ch.is_alphabetic() {
                    end = off + ch.len_utf8();
                } else {
                    break;
                }
            }
            chunks.push(&text[i..i + end]);
            i += end;
            continue;
        }

        // 3. \p{N}{1,3}
        if c0.is_numeric() {
            let mut end = c0_len;
            let mut count = 1usize;
            for (off, ch) in rest[c0_len..].char_indices() {
                if ch.is_numeric() && count < 3 {
                    end = c0_len + off + ch.len_utf8();
                    count += 1;
                } else {
                    break;
                }
            }
            chunks.push(&text[i..i + end]);
            i += end;
            continue;
        }

        // 4. ' ?[^\s\p{L}\p{N}]+[\r\n]*'
        let punct_start = if c0 == ' ' {
            rest[c0_len..].chars().next().and_then(|next| {
                (!next.is_whitespace() && !next.is_alphabetic() && !next.is_numeric())
                    .then_some(c0_len)
            })
        } else if !c0.is_whitespace() && !c0.is_numeric() {
            Some(0)
        } else {
            None
        };
        if let Some(ps) = punct_start {
            let mut end = ps;
            for (off, ch) in rest[ps..].char_indices() {
                if !ch.is_whitespace() && !ch.is_alphabetic() && !ch.is_numeric() {
                    end = ps + off + ch.len_utf8();
                } else {
                    break;
                }
            }
            let nl_base = end;
            for (off, ch) in rest[nl_base..].char_indices() {
                if ch == '\r' || ch == '\n' {
                    end = nl_base + off + ch.len_utf8();
                } else {
                    break;
                }
            }
            if end > ps {
                chunks.push(&text[i..i + end]);
                i += end;
                continue;
            }
        }

        // 5-7. Whitespace rules: \s*[\r\n]+ | \s+(?!\S) | \s+
        if c0.is_whitespace() {
            let mut ws_end = c0_len;
            let mut last_nl_end = if c0 == '\r' || c0 == '\n' { c0_len } else { 0 };
            for (off, ch) in rest[c0_len..].char_indices() {
                if ch.is_whitespace() {
                    let cur_end = c0_len + off + ch.len_utf8();
                    ws_end = cur_end;
                    if ch == '\r' || ch == '\n' {
                        last_nl_end = cur_end;
                    }
                } else {
                    break;
                }
            }
            if last_nl_end > 0 {
                // Consume through the last newline in this whitespace run.
                chunks.push(&text[i..i + last_nl_end]);
                i += last_nl_end;
                continue;
            }
            let hit_non_ws = ws_end < rest.len();
            if hit_non_ws
                && rest[..ws_end].chars().count() >= 2
                && let Some(last_ch) = rest[..ws_end].chars().next_back()
            {
                // Leave the final single whitespace char to attach to the next word/punct.
                let emit_end = ws_end - last_ch.len_utf8();
                chunks.push(&text[i..i + emit_end]);
                i += emit_end;
                continue;
            }
            chunks.push(&text[i..i + ws_end]);
            i += ws_end;
            continue;
        }

        chunks.push(&text[i..i + c0_len]);
        i += c0_len;
    }

    chunks
}

pub(super) fn build_gpt2_byte_maps() -> ([char; 256], HashMap<char, u8>) {
    let mut bs: Vec<u32> = (b'!' as u32..=b'~' as u32)
        .chain(0xA1u32..=0xACu32)
        .chain(0xAEu32..=0xFFu32)
        .collect();
    let mut cs = bs.clone();
    let mut n = 0u32;
    for b in 0u32..=255 {
        if !bs.contains(&b) {
            bs.push(b);
            cs.push(256 + n);
            n += 1;
        }
    }
    let mut enc = ['\0'; 256];
    let mut dec = HashMap::with_capacity(256);
    for (&b, &c) in bs.iter().zip(cs.iter()) {
        let ch = char::from_u32(c).unwrap_or('?');
        enc[b as usize] = ch;
        dec.insert(ch, b as u8);
    }
    (enc, dec)
}

pub(super) fn merge_symbols_by_rank(
    mut symbols: Vec<String>,
    merges: &HashMap<(String, String), usize>,
) -> Vec<String> {
    let n = symbols.len();
    if n <= 1 || merges.is_empty() {
        return symbols;
    }
    let mut alive = vec![true; n];
    let mut ver = vec![0usize; n];
    let mut prev: Vec<Option<usize>> = (0..n).map(|i| i.checked_sub(1)).collect();
    let mut next: Vec<Option<usize>> = (0..n).map(|i| (i + 1 < n).then_some(i + 1)).collect();
    let mut heap: BinaryHeap<Reverse<(usize, usize, usize, usize)>> = BinaryHeap::new();

    for i in 0..n - 1 {
        if let Some(&rank) = merges.get(&(symbols[i].clone(), symbols[i + 1].clone())) {
            heap.push(Reverse((rank, i, 0, 0)));
        }
    }

    while let Some(Reverse((_rank, l, l_ver, r_ver))) = heap.pop() {
        if !alive[l] || ver[l] != l_ver {
            continue;
        }
        let Some(r) = next[l] else {
            continue;
        };
        if !alive[r] || ver[r] != r_ver {
            continue;
        }
        let r_sym = std::mem::take(&mut symbols[r]);
        symbols[l].push_str(&r_sym);
        alive[r] = false;
        ver[l] += 1;
        next[l] = next[r];
        if let Some(nr) = next[r] {
            prev[nr] = Some(l);
        }

        if let Some(pl) = prev[l]
            && let Some(&rank) = merges.get(&(symbols[pl].clone(), symbols[l].clone()))
        {
            heap.push(Reverse((rank, pl, ver[pl], ver[l])));
        }
        if let Some(nl) = next[l]
            && let Some(&rank) = merges.get(&(symbols[l].clone(), symbols[nl].clone()))
        {
            heap.push(Reverse((rank, l, ver[l], ver[nl])));
        }
    }

    let mut out = Vec::new();
    let mut cur = Some(0usize);
    while let Some(idx) = cur {
        if alive[idx] {
            out.push(std::mem::take(&mut symbols[idx]));
        }
        cur = next[idx];
    }
    out
}

#[derive(Clone, Copy)]
pub(super) struct ScoreCandidate {
    pub(super) score: f32,
    pub(super) left: usize,
    pub(super) l_ver: usize,
    pub(super) r_ver: usize,
}

impl PartialEq for ScoreCandidate {
    fn eq(&self, other: &Self) -> bool {
        self.score.to_bits() == other.score.to_bits()
            && self.left == other.left
            && self.l_ver == other.l_ver
            && self.r_ver == other.r_ver
    }
}

impl Eq for ScoreCandidate {}

impl PartialOrd for ScoreCandidate {
    fn partial_cmp(&self, other: &Self) -> Option<std::cmp::Ordering> {
        Some(self.cmp(other))
    }
}

impl Ord for ScoreCandidate {
    fn cmp(&self, other: &Self) -> std::cmp::Ordering {
        self.score
            .total_cmp(&other.score)
            .then_with(|| other.left.cmp(&self.left))
            .then_with(|| self.l_ver.cmp(&other.l_ver))
            .then_with(|| self.r_ver.cmp(&other.r_ver))
    }
}

pub(super) fn merge_symbols_by_score(
    mut symbols: Vec<String>,
    token_to_id: &HashMap<String, u32>,
    scores: &[f32],
) -> Vec<String> {
    let n = symbols.len();
    if n <= 1 {
        return symbols;
    }
    let mut alive = vec![true; n];
    let mut ver = vec![0usize; n];
    let mut prev: Vec<Option<usize>> = (0..n).map(|i| i.checked_sub(1)).collect();
    let mut next: Vec<Option<usize>> = (0..n).map(|i| (i + 1 < n).then_some(i + 1)).collect();
    let mut heap: BinaryHeap<ScoreCandidate> = BinaryHeap::new();

    let pair_score = |a: &str, b: &str| -> Option<f32> {
        let mut cand = String::with_capacity(a.len() + b.len());
        cand.push_str(a);
        cand.push_str(b);
        let &id = token_to_id.get(&cand)?;
        let s = scores.get(id as usize).copied().unwrap_or(0.0);
        (!s.is_nan()).then_some(s)
    };

    for i in 0..n - 1 {
        if let Some(score) = pair_score(&symbols[i], &symbols[i + 1]) {
            heap.push(ScoreCandidate {
                score,
                left: i,
                l_ver: 0,
                r_ver: 0,
            });
        }
    }

    while let Some(cand) = heap.pop() {
        let l = cand.left;
        if !alive[l] || ver[l] != cand.l_ver {
            continue;
        }
        let Some(r) = next[l] else {
            continue;
        };
        if !alive[r] || ver[r] != cand.r_ver {
            continue;
        }
        let r_sym = std::mem::take(&mut symbols[r]);
        symbols[l].push_str(&r_sym);
        alive[r] = false;
        ver[l] += 1;
        next[l] = next[r];
        if let Some(nr) = next[r] {
            prev[nr] = Some(l);
        }

        if let Some(pl) = prev[l]
            && let Some(score) = pair_score(&symbols[pl], &symbols[l])
        {
            heap.push(ScoreCandidate {
                score,
                left: pl,
                l_ver: ver[pl],
                r_ver: ver[l],
            });
        }
        if let Some(nl) = next[l]
            && let Some(score) = pair_score(&symbols[l], &symbols[nl])
        {
            heap.push(ScoreCandidate {
                score,
                left: l,
                l_ver: ver[l],
                r_ver: ver[nl],
            });
        }
    }

    let mut out = Vec::new();
    let mut cur = Some(0usize);
    while let Some(idx) = cur {
        if alive[idx] {
            out.push(std::mem::take(&mut symbols[idx]));
        }
        cur = next[idx];
    }
    out
}
