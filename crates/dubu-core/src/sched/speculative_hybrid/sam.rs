use super::*;

// ---------------------------------------------------------------------------
// 4. Persistent incremental suffix-automaton drafter
// ---------------------------------------------------------------------------

/// Configuration for [`IncrementalSuffixAutomaton`].
#[derive(Debug, Clone, PartialEq)]
pub struct SuffixAutomatonConfig {
    pub max_states: usize,
    pub max_history_tokens: usize,
    pub max_draft: usize,
    pub min_match_len: usize,
    pub activation_threshold: f64,
    pub window_size: usize,
}

impl Default for SuffixAutomatonConfig {
    fn default() -> Self {
        Self {
            max_states: 131_072,
            max_history_tokens: 32_768,
            max_draft: 8,
            min_match_len: 2,
            activation_threshold: 15.0 / 100.0,
            window_size: 16,
        }
    }
}

/// Gated proposal emitted by [`IncrementalSuffixAutomaton::propose`].
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct SuffixDraftProposal {
    /// Tokens actually emitted to the speculative verifier (empty if gate suppressed).
    pub emitted: Vec<u32>,
    /// Length of the longest suffix of `context` matched in the automaton.
    pub match_len: usize,
    /// Whether the rolling hit-rate gate is active for this step.
    pub gate_active: bool,
    /// True when the rolling gate suppressed a speculative draft.
    pub gate_suppressed: bool,
    /// History index of the occurrence end position used as the draft source.
    pub source_end_pos: Option<usize>,
}

#[derive(Clone, Debug)]
enum SamTransitions {
    Small(Vec<(u32, u32)>),
    Large(HashMap<u32, u32>),
}

const SMALL_DEGREE_LIMIT: usize = 16;

impl SamTransitions {
    fn new() -> Self {
        SamTransitions::Small(Vec::new())
    }

    #[inline]
    fn get(&self, token: u32) -> Option<u32> {
        match self {
            SamTransitions::Small(entries) => {
                for &(tok, state) in entries {
                    if tok == token {
                        return Some(state);
                    }
                }
                None
            }
            SamTransitions::Large(map) => map.get(&token).copied(),
        }
    }

    #[inline]
    fn set(&mut self, token: u32, state: u32) {
        match self {
            SamTransitions::Small(entries) => {
                for (tok, st) in entries.iter_mut() {
                    if *tok == token {
                        *st = state;
                        return;
                    }
                }
                entries.push((token, state));
                if entries.len() > SMALL_DEGREE_LIMIT {
                    let mut map = HashMap::with_capacity(entries.len() * 2);
                    for &(tok, st) in entries.iter() {
                        map.insert(tok, st);
                    }
                    *self = SamTransitions::Large(map);
                }
            }
            SamTransitions::Large(map) => {
                map.insert(token, state);
            }
        }
    }
}

#[derive(Clone, Debug)]
struct SamState {
    len: u32,
    link: Option<u32>,
    end_pos: u32,
    next: SamTransitions,
}

#[derive(Clone, Debug)]
struct SamIndex {
    states: Vec<SamState>,
    last: u32,
}

impl SamIndex {
    fn new() -> Self {
        Self {
            states: vec![SamState {
                len: 0,
                link: None,
                end_pos: 0,
                next: SamTransitions::new(),
            }],
            last: 0,
        }
    }

    /// Blumer et al. amortized O(1) suffix-automaton extension.
    fn extend(&mut self, token: u32, end_pos: u32) {
        let cur = self.states.len() as u32;
        let last_len = self.states[self.last as usize].len;
        self.states.push(SamState {
            len: last_len.saturating_add(1),
            link: None,
            end_pos,
            next: SamTransitions::new(),
        });

        let mut p = Some(self.last);
        while let Some(pi) = p {
            let idx = pi as usize;
            if self.states[idx].next.get(token).is_some() {
                break;
            }
            self.states[idx].next.set(token, cur);
            p = self.states[idx].link;
        }

        let Some(pi) = p else {
            self.states[cur as usize].link = Some(0);
            self.last = cur;
            return;
        };

        let q = self.states[pi as usize]
            .next
            .get(token)
            .expect("transition present after loop");
        if self.states[pi as usize].len + 1 == self.states[q as usize].len {
            self.states[cur as usize].link = Some(q);
        } else {
            let clone = self.states.len() as u32;
            let q_state = self.states[q as usize].clone();
            let clone_len = self.states[pi as usize].len + 1;
            self.states.push(SamState {
                len: clone_len,
                link: q_state.link,
                end_pos: q_state.end_pos,
                next: q_state.next,
            });
            let mut pp = Some(pi);
            while let Some(pidx) = pp {
                let idx = pidx as usize;
                if self.states[idx].next.get(token) != Some(q) {
                    break;
                }
                self.states[idx].next.set(token, clone);
                pp = self.states[idx].link;
            }
            self.states[q as usize].link = Some(clone);
            self.states[cur as usize].link = Some(clone);
        }
        self.last = cur;
    }

    /// Longest suffix of `context` present in the automaton: `(state, matched_len)`.
    fn longest_suffix(&self, context: &[u32]) -> (u32, usize) {
        let mut v = 0u32;
        let mut len = 0usize;
        for &token in context {
            loop {
                if self.states[v as usize].next.get(token).is_some() {
                    break;
                }
                if v == 0 {
                    break;
                }
                v = self.states[v as usize].link.unwrap_or(0);
                len = self.states[v as usize].len as usize;
            }
            if let Some(next_state) = self.states[v as usize].next.get(token) {
                v = next_state;
                len += 1;
            } else {
                v = 0;
                len = 0;
            }
        }
        (v, len)
    }
}

#[derive(Clone, Copy, Debug)]
struct GateEntry {
    proposed: u64,
    accepted: u64,
}

/// Persistent incremental suffix-automaton drafter with a rolling 16-step >15% hit gate.
#[derive(Debug, Clone)]
pub struct IncrementalSuffixAutomaton {
    config: SuffixAutomatonConfig,
    history: Vec<u32>,
    index: SamIndex,
    gate_entries: Vec<GateEntry>,
    gate_pos: usize,
    /// Number of recorded recent step outcomes in the rolling window.
    pub rolling_window_len: usize,
    /// `sum(accepted) / sum(proposed)` over the recent rolling window.
    pub rolling_hit_rate: f64,
    /// True when the drafter may emit speculative tokens.
    pub gate_active: bool,
    /// When true, bypasses the gate for explicit probing.
    pub force_probe: bool,
    compactions: u64,
    lookups: u64,
    proposals: u64,
}

impl IncrementalSuffixAutomaton {
    pub fn new(config: SuffixAutomatonConfig) -> Self {
        let window_size = config.window_size.max(1);
        let min_match_len = config.min_match_len.max(1);
        let max_history_tokens = config
            .max_history_tokens
            .max(min_match_len.saturating_add(1));
        let max_states = config
            .max_states
            .max(min_match_len.saturating_mul(2).max(8));
        let max_draft = config.max_draft.max(1);
        let activation_threshold = if config.activation_threshold.is_finite() {
            config.activation_threshold.clamp(0.0, 1.0)
        } else {
            0.0
        };
        let config = SuffixAutomatonConfig {
            max_states,
            max_history_tokens,
            max_draft,
            min_match_len,
            activation_threshold,
            window_size,
        };
        Self {
            config,
            history: Vec::new(),
            index: SamIndex::new(),
            gate_entries: Vec::with_capacity(window_size),
            gate_pos: 0,
            rolling_window_len: 0,
            rolling_hit_rate: 0.0,
            gate_active: true,
            force_probe: false,
            compactions: 0,
            lookups: 0,
            proposals: 0,
        }
    }

    pub fn config(&self) -> &SuffixAutomatonConfig {
        &self.config
    }

    pub fn history_len(&self) -> usize {
        self.history.len()
    }

    pub fn state_count(&self) -> usize {
        self.index.states.len()
    }

    pub fn compactions(&self) -> u64 {
        self.compactions
    }

    pub fn lookups(&self) -> u64 {
        self.lookups
    }

    pub fn proposals(&self) -> u64 {
        self.proposals
    }

    /// Reset the rolling gate window and re-enable the drafter.
    pub fn reset_gate(&mut self) {
        self.gate_entries.clear();
        self.gate_pos = 0;
        self.force_probe = false;
        self.recompute_gate();
    }

    /// Explicitly force probing (bypassing the gate) or restore gated behavior.
    pub fn set_force_probe(&mut self, force: bool) {
        self.force_probe = force;
        self.recompute_gate();
    }

    fn recompute_gate(&mut self) {
        let mut sum_p = 0u64;
        let mut sum_a = 0u64;
        for entry in &self.gate_entries {
            sum_p = sum_p.saturating_add(entry.proposed);
            sum_a = sum_a.saturating_add(entry.accepted);
        }
        self.rolling_window_len = self.gate_entries.len();
        self.rolling_hit_rate = if sum_p == 0 {
            0.0
        } else {
            sum_a as f64 / sum_p as f64
        };
        self.gate_active = if self.force_probe || self.gate_entries.len() < self.config.window_size
        {
            true
        } else {
            self.rolling_hit_rate > self.config.activation_threshold
        };
    }

    /// Record a verification step's proposed/accepted draft token counts in the rolling ring.
    pub fn record_step(&mut self, proposed: usize, accepted: usize) {
        let p = proposed as u64;
        let a = (accepted as u64).min(p);
        let entry = GateEntry {
            proposed: p,
            accepted: a,
        };
        if self.gate_entries.len() < self.config.window_size {
            self.gate_entries.push(entry);
        } else {
            self.gate_entries[self.gate_pos] = entry;
            self.gate_pos = (self.gate_pos + 1) % self.config.window_size;
        }
        self.recompute_gate();
    }

    /// Record a shadow-probe outcome without emitting speculative drafts.
    pub fn shadow_record_step(&mut self, proposed: usize, accepted: usize) {
        self.record_step(proposed, accepted);
    }

    fn maybe_compact_before_extend(&mut self) {
        let state_limit_reached = self.index.states.len() + 2 > self.config.max_states;
        let history_limit_reached = self.history.len() + 1 > self.config.max_history_tokens;
        if !state_limit_reached && !history_limit_reached {
            return;
        }
        let history_target = if history_limit_reached {
            (self.config.max_history_tokens * 3 / 4).max(1)
        } else {
            self.config.max_history_tokens
        };
        let state_based = (self.config.max_states / 4).max(1);
        let keep = self
            .history
            .len()
            .min(history_target)
            .min(state_based)
            .max(1);
        self.rebuild_from_recent(keep);
    }

    fn rebuild_from_recent(&mut self, keep: usize) {
        let keep = keep.min(self.history.len());
        let start = self.history.len().saturating_sub(keep);
        let window: Vec<u32> = self.history[start..].to_vec();
        self.history = window;
        let mut index = SamIndex::new();
        for (pos, &token) in self.history.iter().enumerate() {
            index.extend(token, pos as u32);
        }
        self.index = index;
        self.compactions = self.compactions.saturating_add(1);
    }

    /// Incrementally extend the SAM with one token in amortized O(1).
    pub fn extend(&mut self, token: u32) {
        self.maybe_compact_before_extend();
        let pos = self.history.len() as u32;
        self.history.push(token);
        self.index.extend(token, pos);
    }

    /// Ingest a batch of tokens incrementally.
    pub fn ingest_tokens(&mut self, tokens: &[u32]) {
        for &token in tokens {
            self.extend(token);
        }
    }

    fn raw_proposal(&self, context: &[u32], max_draft: usize) -> (Vec<u32>, usize, Option<usize>) {
        let limit = max_draft.min(self.config.max_draft);
        if limit == 0 || context.is_empty() || self.history.is_empty() {
            return (Vec::new(), 0, None);
        }
        let (state, matched_len) = self.index.longest_suffix(context);
        if matched_len < self.config.min_match_len {
            return (Vec::new(), matched_len, None);
        }

        let mut candidate = state;
        let mut candidate_len = matched_len;
        loop {
            // Recompute overlap guard per fallback candidate length so shorter suffix-link
            // matches on full indexed history are not blocked by the longer match's guard.
            let tail_matches_suffix = self.history.len() >= candidate_len
                && context.len() >= candidate_len
                && self.history[self.history.len() - candidate_len..]
                    == context[context.len() - candidate_len..];
            let guard = if tail_matches_suffix {
                self.history.len().saturating_sub(candidate_len)
            } else {
                self.history.len()
            };
            let st = &self.index.states[candidate as usize];
            let end = st.end_pos as usize;
            let start = end.saturating_add(1);
            if start < guard {
                let avail = guard - start;
                let take = limit.min(avail);
                if take > 0 {
                    let tokens = self.history[start..start + take].to_vec();
                    return (tokens, matched_len, Some(end));
                }
            }
            let Some(link) = st.link else {
                break;
            };
            if link == 0 || link == candidate {
                break;
            }
            let link_len = self.index.states[link as usize].len as usize;
            if link_len < self.config.min_match_len || link_len >= candidate_len {
                break;
            }
            candidate = link;
            candidate_len = link_len;
        }

        (Vec::new(), matched_len, None)
    }

    /// Produce an ungated raw proposal (used for shadow probes).
    pub fn propose_raw(&self, context: &[u32], max_draft: usize) -> Vec<u32> {
        self.raw_proposal(context, max_draft).0
    }

    /// Propose up to `max_draft` continuation tokens, respecting the rolling activation gate.
    pub fn propose(&mut self, context: &[u32], max_draft: usize) -> SuffixDraftProposal {
        self.lookups = self.lookups.saturating_add(1);
        let gate_active = self.gate_active;
        let (raw, matched_len, source_end_pos) = self.raw_proposal(context, max_draft);
        if !gate_active {
            return SuffixDraftProposal {
                emitted: Vec::new(),
                match_len: matched_len,
                gate_active: false,
                gate_suppressed: true,
                source_end_pos,
            };
        }
        if !raw.is_empty() {
            self.proposals = self.proposals.saturating_add(1);
        }
        SuffixDraftProposal {
            emitted: raw,
            match_len: matched_len,
            gate_active: true,
            gate_suppressed: false,
            source_end_pos,
        }
    }

    /// Lightweight shadow probe: compute a raw draft and record its prefix hit against
    /// `actual_continuation`, allowing the rolling gate to re-activate when repetitive spans
    /// reappear. Returns `(proposed, accepted)`.
    pub fn check_shadow_hit(
        &mut self,
        context: &[u32],
        max_draft: usize,
        actual_continuation: &[u32],
    ) -> (usize, usize) {
        let raw = self.propose_raw(context, max_draft);
        // Score only over tokens actually observed so unobserved tail positions do not
        // depress shadow hit rate and block re-activation.
        let observed = raw.len().min(actual_continuation.len());
        let accepted = raw[..observed]
            .iter()
            .zip(actual_continuation[..observed].iter())
            .take_while(|(a, b)| a == b)
            .count();
        self.shadow_record_step(observed, accepted);
        (observed, accepted)
    }
}
