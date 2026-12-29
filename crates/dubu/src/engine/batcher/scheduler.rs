//! Priority + Longest Prefix Match (LPM) + Aging scheduler helpers and bounded prefix hint index.

use crate::engine::RequestPriority;
use crate::engine::batcher::{BatcherScheduleOptions, PendingRequest, PrefillingSlot};
use std::collections::{HashSet, VecDeque};
use std::time::Instant;

const FNV_OFFSET: u64 = 0xcbf2_9ce4_8422_2325;
const FNV_PRIME: u64 = 0x0100_0000_01b3;

/// Bounded adapter-scoped block-hash hint set for read-only LPM scheduling queries.
///
/// Mirrors `PagedKvCache`'s FNV-1a block hash chain without mutating cache LRU state.
pub(super) struct PrefixHintIndex {
    max_entries: usize,
    set: HashSet<(u64, u64)>,
    order: VecDeque<(u64, u64)>,
}

impl PrefixHintIndex {
    pub(super) fn new(max_entries: usize) -> Self {
        Self {
            max_entries: max_entries.max(64),
            set: HashSet::new(),
            order: VecDeque::new(),
        }
    }

    pub(super) fn record_prefix(&mut self, adapter_scope: u64, tokens: &[u32], block_size: usize) {
        let bs = block_size.max(1);
        let full_blocks = tokens.len() / bs;
        let mut h = FNV_OFFSET;
        for b in 0..full_blocks {
            h = hash_block(h, &tokens[b * bs..(b + 1) * bs]);
            let key = (adapter_scope, h);
            if self.set.insert(key) {
                self.order.push_back(key);
                while self.order.len() > self.max_entries {
                    if let Some(old) = self.order.pop_front() {
                        self.set.remove(&old);
                    }
                }
            }
        }
    }

    pub(super) fn match_prefix_tokens(
        &self,
        adapter_scope: u64,
        tokens: &[u32],
        block_size: usize,
    ) -> usize {
        let bs = block_size.max(1);
        if tokens.len() <= bs {
            return 0;
        }
        let full_blocks = (tokens.len() - 1) / bs;
        let mut h = FNV_OFFSET;
        let mut matched = 0usize;
        for b in 0..full_blocks {
            h = hash_block(h, &tokens[b * bs..(b + 1) * bs]);
            if self.set.contains(&(adapter_scope, h)) {
                matched += bs;
            } else {
                break;
            }
        }
        matched
    }
}

pub(super) fn hash_adapter_scope(name: Option<&str>) -> u64 {
    let Some(s) = name.filter(|s| !s.is_empty() && !s.eq_ignore_ascii_case("base")) else {
        return 0;
    };
    let mut h = FNV_OFFSET;
    for b in s.as_bytes() {
        h ^= *b as u64;
        h = h.wrapping_mul(FNV_PRIME);
    }
    if h == 0 { 1 } else { h }
}

fn hash_block(seed: u64, tokens: &[u32]) -> u64 {
    let mut h = seed;
    for &t in tokens {
        for b in t.to_le_bytes() {
            h ^= b as u64;
            h = h.wrapping_mul(FNV_PRIME);
        }
    }
    h
}

/// Compute aging-boosted effective priority so low-priority background work never starves.
pub(super) fn effective_priority(
    base: RequestPriority,
    enqueued_at: Instant,
    now: Instant,
    aging_boost_ms: u64,
) -> u64 {
    let base_val = base as u64;
    if aging_boost_ms == 0 {
        return base_val;
    }
    let waited_ms = now.saturating_duration_since(enqueued_at).as_millis() as u64;
    base_val.saturating_add(waited_ms / aging_boost_ms)
}

/// Choose the next waiting request index using `Priority + Aging + LPM` (with FCFS fallback
/// when queue depth exceeds `opts.lpm_queue_threshold`).
///
/// Resumed preempted requests always receive an immediate priority boost to avoid thrashing.
pub(super) fn select_next_pending_index(
    pending: &[PendingRequest],
    prefix_hints: &PrefixHintIndex,
    block_size: usize,
    opts: &BatcherScheduleOptions,
    available_slots: usize,
    max_batch: usize,
    now: Instant,
) -> Option<usize> {
    if pending.is_empty() || available_slots == 0 {
        return None;
    }
    let use_lpm = pending.len() <= opts.lpm_queue_threshold;
    let mut best_idx: Option<usize> = None;
    let mut best_key: (
        bool,
        u64,
        usize,
        std::cmp::Reverse<usize>,
        std::cmp::Reverse<u128>,
    ) = (
        false,
        0,
        0,
        std::cmp::Reverse(usize::MAX),
        std::cmp::Reverse(u128::MAX),
    );

    for (idx, req) in pending.iter().enumerate() {
        let need_slots = req.params.n.max(1);
        // Never leave an impossible `n > max_batch` request stuck forever in `pending`:
        // let `start_prefill` reject it immediately with `InvalidArg`.
        if need_slots > available_slots && need_slots <= max_batch {
            continue;
        }
        let eff_prio = effective_priority(
            req.params.priority,
            req.enqueued_at,
            now,
            opts.aging_boost_ms,
        );
        let lpm_toks = if use_lpm && req.params.lora_adapter.is_none() {
            prefix_hints.match_prefix_tokens(0, &req.prompt_ids, block_size)
        } else {
            0
        };
        let wait_ns = now.saturating_duration_since(req.enqueued_at).as_nanos();
        // Higher is better: resumed first, higher effective priority, longer prefix hit (if LPM),
        // shorter remaining prompt, longer wait time (FCFS tie-break).
        let rem = req.prompt_ids.len().saturating_sub(lpm_toks);
        let key = (
            req.is_resume,
            eff_prio,
            lpm_toks,
            std::cmp::Reverse(rem),
            std::cmp::Reverse(u128::MAX - wait_ns),
        );
        if best_idx.is_none() || key > best_key {
            best_idx = Some(idx);
            best_key = key;
        }
    }
    best_idx
}

/// Select the next prefill slot index by `(effective_priority desc, remaining_tokens asc, wait desc)`.
pub(super) fn select_next_prefill_index(
    prefilling: &[PrefillingSlot],
    opts: &BatcherScheduleOptions,
    now: Instant,
) -> Option<usize> {
    if prefilling.is_empty() {
        return None;
    }
    let mut best_idx = 0usize;
    let mut best_key: Option<(bool, u64, std::cmp::Reverse<usize>, u128)> = None;
    for (idx, pf) in prefilling.iter().enumerate() {
        let eff_prio =
            effective_priority(pf.params.priority, pf.enqueued_at, now, opts.aging_boost_ms);
        let rem = pf.prompt.len().saturating_sub(pf.pos);
        let wait_ns = now.saturating_duration_since(pf.enqueued_at).as_nanos();
        let key = (pf.is_resume, eff_prio, std::cmp::Reverse(rem), wait_ns);
        if best_key.is_none_or(|b| key > b) {
            best_key = Some(key);
            best_idx = idx;
        }
    }
    Some(best_idx)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::engine::GenerateParams;
    use tokio::sync::oneshot;

    fn make_req(prompt: Vec<u32>, prio: RequestPriority, is_resume: bool) -> PendingRequest {
        let (tx, _rx) = oneshot::channel();
        PendingRequest {
            prompt_ids: prompt,
            already_generated: Vec::new(),
            already_logprobs: Vec::new(),
            prompt_logprobs: Vec::new(),
            params: GenerateParams {
                priority: prio,
                ..GenerateParams::default()
            },
            stream_tx: None,
            cancel: None,
            reply: crate::engine::batcher::BatcherReply::Basic(tx),
            enqueued_at: Instant::now(),
            is_resume,
        }
    }

    #[test]
    fn priority_lpm_and_aging_pick_expected_request() {
        let mut hints = PrefixHintIndex::new(64);
        let shared: Vec<u32> = (1..=32).collect();
        hints.record_prefix(0, &shared, 16);

        let now = Instant::now();
        let opts = BatcherScheduleOptions {
            lpm_queue_threshold: 8,
            aging_boost_ms: 1000,
            ..BatcherScheduleOptions::default()
        };

        // Same priority: LPM picks req 1 sharing 32 prefix tokens over req 0 sharing 0.
        let mut p1 = shared.clone();
        p1.push(99);
        let pending = vec![
            make_req(vec![50; 33], RequestPriority::Normal, false),
            make_req(p1, RequestPriority::Normal, false),
        ];
        assert_eq!(
            select_next_pending_index(&pending, &hints, 16, &opts, 4, 4, now),
            Some(1)
        );

        // Higher priority beats LPM.
        let mut pending2 = pending;
        pending2.push(make_req(vec![70; 4], RequestPriority::Interactive, false));
        assert_eq!(
            select_next_pending_index(&pending2, &hints, 16, &opts, 4, 4, now),
            Some(2)
        );

        // Aging boosts an old Background request past a fresh Normal request.
        let old = now - std::time::Duration::from_millis(2500);
        let mut bg = make_req(vec![1; 4], RequestPriority::Background, false);
        bg.enqueued_at = old;
        let fresh = make_req(vec![2; 4], RequestPriority::Normal, false);
        assert_eq!(
            select_next_pending_index(&[fresh, bg], &hints, 16, &opts, 4, 4, now),
            Some(1)
        );

        // Above lpm_queue_threshold, falls back to FCFS within same priority.
        let mut p_hit = shared;
        p_hit.push(7);
        let low_thresh = BatcherScheduleOptions {
            lpm_queue_threshold: 1,
            ..opts
        };
        let req_a = make_req(vec![80; 20], RequestPriority::Normal, false);
        let req_b = make_req(p_hit, RequestPriority::Normal, false);
        assert_eq!(
            select_next_pending_index(&[req_a, req_b], &hints, 16, &low_thresh, 4, 4, now),
            Some(0)
        );
    }
}
