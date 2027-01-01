//! Bounded cross-request global suffix index for draft-model-free speculative decoding.

use serde::{Deserialize, Serialize};
use std::collections::{HashMap, VecDeque};

/// Tuning bounds for [`GlobalSuffixTree`].
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(default)]
pub struct SuffixConfig {
    pub min_match_len: usize,
    pub max_match_len: usize,
    pub max_draft: usize,
    pub max_corpus_tokens: usize,
    pub max_entries: usize,
    pub max_postings_per_key: usize,
}

impl Default for SuffixConfig {
    fn default() -> Self {
        Self {
            min_match_len: 2,
            max_match_len: 8,
            max_draft: 6,
            max_corpus_tokens: 65_536,
            max_entries: 4_096,
            max_postings_per_key: 32,
        }
    }
}

/// Telemetry counters for [`GlobalSuffixTree`].
#[derive(Debug, Clone, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct SuffixStats {
    pub corpus_sequences: usize,
    pub corpus_tokens: usize,
    pub lookups: u64,
    pub proposals: u64,
    pub proposed_tokens: u64,
    pub accepted_tokens: u64,
}

struct CorpusEntry {
    id: u64,
    tokens: Vec<u32>,
}

/// Ring-buffered suffix index over prior responses plus current-sequence lookup.
///
/// Zero extra VRAM: matches decreasing suffix lengths (`max_match_len..=min_match_len`)
/// against both the active sequence tail and a bounded LRU ring of historical sequences,
/// ranking candidate continuations by `(match_len, frequency, recency)`.
pub struct GlobalSuffixTree {
    cfg: SuffixConfig,
    next_id: u64,
    corpus: VecDeque<CorpusEntry>,
    corpus_tokens: usize,
    /// Maps `(t0, t1)` bigram key -> recent `(seq_id, start_pos)` postings.
    bigrams: HashMap<u64, VecDeque<(u64, usize)>>,
    stats: SuffixStats,
}

impl Default for GlobalSuffixTree {
    fn default() -> Self {
        Self::new(SuffixConfig::default())
    }
}

impl GlobalSuffixTree {
    pub fn new(cfg: SuffixConfig) -> Self {
        let min_match_len = cfg.min_match_len.max(2);
        let max_match_len = cfg.max_match_len.max(min_match_len);
        let cfg = SuffixConfig {
            min_match_len,
            max_match_len,
            max_draft: cfg.max_draft.clamp(1, 15),
            max_corpus_tokens: cfg.max_corpus_tokens,
            max_entries: cfg.max_entries.max(1),
            max_postings_per_key: cfg.max_postings_per_key.max(4),
        };
        Self {
            cfg,
            next_id: 1,
            corpus: VecDeque::new(),
            corpus_tokens: 0,
            bigrams: HashMap::new(),
            stats: SuffixStats::default(),
        }
    }

    pub fn config(&self) -> &SuffixConfig {
        &self.cfg
    }

    pub fn stats(&self) -> SuffixStats {
        let mut st = self.stats.clone();
        st.corpus_sequences = self.corpus.len();
        st.corpus_tokens = self.corpus_tokens;
        st
    }

    pub fn record_acceptance(&mut self, accepted: usize) {
        self.stats.accepted_tokens += accepted as u64;
    }

    /// Insert a completed token sequence into the bounded global corpus.
    pub fn insert_sequence(&mut self, tokens: &[u32]) {
        if self.cfg.max_corpus_tokens == 0 || tokens.len() < self.cfg.min_match_len + 1 {
            return;
        }
        let stored = if tokens.len() > self.cfg.max_corpus_tokens {
            &tokens[tokens.len() - self.cfg.max_corpus_tokens..]
        } else {
            tokens
        };

        while self.corpus.len() >= self.cfg.max_entries
            || (self.corpus_tokens + stored.len() > self.cfg.max_corpus_tokens
                && !self.corpus.is_empty())
        {
            self.evict_oldest();
        }

        let id = self.next_id;
        self.next_id = self.next_id.wrapping_add(1);
        for pos in 0..(stored.len() - 2) {
            let key = bigram_key(stored[pos], stored[pos + 1]);
            let postings = self.bigrams.entry(key).or_default();
            if postings.len() >= self.cfg.max_postings_per_key {
                postings.pop_front();
            }
            postings.push_back((id, pos));
        }
        self.corpus_tokens += stored.len();
        self.corpus.push_back(CorpusEntry {
            id,
            tokens: stored.to_vec(),
        });
    }

    fn evict_oldest(&mut self) {
        let Some(old) = self.corpus.pop_front() else {
            return;
        };
        self.corpus_tokens = self.corpus_tokens.saturating_sub(old.tokens.len());
        if old.tokens.len() >= 3 {
            for pos in 0..(old.tokens.len() - 2) {
                let key = bigram_key(old.tokens[pos], old.tokens[pos + 1]);
                let empty = if let Some(postings) = self.bigrams.get_mut(&key) {
                    postings.retain(|&(seq_id, _)| seq_id != old.id);
                    postings.is_empty()
                } else {
                    false
                };
                if empty {
                    self.bigrams.remove(&key);
                }
            }
        }
    }

    /// Propose up to `max_draft` continuation tokens matching the tail of `context`.
    ///
    /// Checks both `context` itself (self-history PLD) and the global corpus ring buffer.
    pub fn propose(&mut self, context: &[u32], max_draft: usize) -> Vec<u32> {
        let limit = max_draft.min(self.cfg.max_draft);
        if limit == 0 || context.len() < self.cfg.min_match_len + 1 {
            return Vec::new();
        }
        self.stats.lookups += 1;

        let mut best: Option<Vec<u32>> = None;
        let mut best_score: (usize, usize, u64) = (0, 0, 0);
        let mut freq_map: HashMap<Vec<u32>, usize> = HashMap::new();

        // 1. In-sequence lookup (prefer longer, then more recent matches).
        let self_max = self.cfg.max_match_len.min(context.len() - 1);
        for n in (self.cfg.min_match_len..=self_max).rev() {
            let pat = &context[context.len() - n..];
            let k = adaptive_horizon(n, limit);
            for i in (0..context.len() - n - 1).rev() {
                if &context[i..i + n] == pat {
                    // Stop before the matched suffix start: continuation must not overlap
                    // the tail that is being completed (e.g. repeated n-grams).
                    let end = (i + n + k).min(context.len() - n);
                    if end > i + n {
                        let draft = context[i + n..end].to_vec();
                        let freq = freq_map.entry(draft.clone()).or_insert(0);
                        *freq += 1;
                        let score = (n, *freq, u64::MAX - (context.len() - i) as u64);
                        if score > best_score {
                            best_score = score;
                            best = Some(draft);
                        }
                        break;
                    }
                }
            }
            if best_score.0 >= n {
                break;
            }
        }

        // 2. Global cross-request corpus lookup using bigram posting heads.
        let min_n = self.cfg.min_match_len;
        let oldest_id = self.corpus.front().map_or(u64::MAX, |e| e.id);
        let max_n = self.cfg.max_match_len.min(context.len());
        let search_floor = best_score.0.max(min_n);
        for n in (search_floor..=max_n).rev() {
            let pat = &context[context.len() - n..];
            let key = bigram_key(pat[0], pat[1]);
            let Some(postings) = self.bigrams.get(&key) else {
                continue;
            };
            let k = adaptive_horizon(n, limit);
            for &(seq_id, pos) in postings.iter().rev() {
                if seq_id < oldest_id {
                    continue;
                }
                let entry_idx = (seq_id - oldest_id) as usize;
                let Some(entry) = self.corpus.get(entry_idx) else {
                    continue;
                };
                if entry.id != seq_id || pos + n >= entry.tokens.len() {
                    continue;
                }
                if &entry.tokens[pos..pos + n] != pat {
                    continue;
                }
                let end = (pos + n + k).min(entry.tokens.len());
                if end <= pos + n {
                    continue;
                }
                let draft = entry.tokens[pos + n..end].to_vec();
                let freq = freq_map.entry(draft.clone()).or_insert(0);
                *freq += 1;
                let score = (n, *freq, seq_id);
                if score > best_score {
                    best_score = score;
                    best = Some(draft);
                }
            }
            if best_score.0 == n {
                break;
            }
        }

        if let Some(draft) = best {
            self.stats.proposals += 1;
            self.stats.proposed_tokens += draft.len() as u64;
            draft
        } else {
            Vec::new()
        }
    }
}

fn bigram_key(a: u32, b: u32) -> u64 {
    ((a as u64) << 32) | (b as u64)
}

fn adaptive_horizon(match_len: usize, max_draft: usize) -> usize {
    match match_len {
        0..=2 => max_draft.min(3),
        3 => max_draft.min(4),
        4..=5 => max_draft.min(5),
        _ => max_draft,
    }
}
