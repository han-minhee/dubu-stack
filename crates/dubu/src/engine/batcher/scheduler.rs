//! Priority + Longest Prefix Match (LPM) + Aging scheduler helpers and bounded prefix hint index.

use crate::engine::RequestPriority;
use crate::engine::batcher::{BatcherScheduleOptions, PendingRequest, PrefillingSlot};
use std::collections::{HashSet, VecDeque};
use std::time::Instant;

const FNV_OFFSET: u64 = 0xcbf2_9ce4_8422_2325;
const FNV_PRIME: u64 = 0x0100_0000_01b3;
/// Bounded additive boost for resumed preempted requests so priority/aging can overtake it.
const RESUME_PRIORITY_BOOST: u64 = 1;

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
            max_entries: max_entries.max(1),
            set: HashSet::new(),
            order: VecDeque::new(),
        }
    }

    fn touch(&mut self, key: (u64, u64)) -> bool {
        if !self.set.contains(&key) {
            return false;
        }
        if let Some(pos) = self.order.iter().position(|&k| k == key) {
            self.order.remove(pos);
        }
        self.order.push_back(key);
        true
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
            } else {
                self.touch(key);
            }
        }
    }

    pub(super) fn match_prefix_tokens(
        &mut self,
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
            let key = (adapter_scope, h);
            if self.touch(key) {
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
    let aging_boost_ms = if aging_boost_ms == 0 {
        BatcherScheduleOptions::default().aging_boost_ms
    } else {
        aging_boost_ms
    };
    let waited_ms = now.saturating_duration_since(enqueued_at).as_millis() as u64;
    base_val.saturating_add(waited_ms / aging_boost_ms)
}

/// Choose the next waiting request index using `Priority + Aging + LPM` (with FCFS fallback
/// when queue depth exceeds `opts.lpm_queue_threshold`).
///
/// Resumed preempted requests always receive an immediate priority boost to avoid thrashing.
pub(super) fn select_next_pending_index(
    pending: &[PendingRequest],
    prefix_hints: &mut PrefixHintIndex,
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
        u64,
        usize,
        std::cmp::Reverse<usize>,
        std::cmp::Reverse<u128>,
    ) = (
        0,
        0,
        std::cmp::Reverse(usize::MAX),
        std::cmp::Reverse(u128::MAX),
    );

    for (idx, req) in pending.iter().enumerate() {
        let eff_prio = effective_priority(
            req.params.priority,
            req.enqueued_at,
            now,
            opts.aging_boost_ms,
        )
        .saturating_add(u64::from(req.is_resume) * RESUME_PRIORITY_BOOST);
        let lpm_toks = if use_lpm && req.params.lora_adapter.is_none() {
            prefix_hints.match_prefix_tokens(0, &req.prompt_ids, block_size)
        } else {
            0
        };
        let wait_ns = now.saturating_duration_since(req.enqueued_at).as_nanos();
        // Higher is better: higher effective priority, longer prefix hit (if LPM),
        // shorter remaining prompt, longer wait time (FCFS tie-break).
        let rem = req.prompt_ids.len().saturating_sub(lpm_toks);
        let key = (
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
    let idx = best_idx?;
    let need_slots = pending[idx].params.n.max(1);
    // Hold available slots for a higher-ranked multi-slot request instead of admitting a
    // lower-ranked smaller request. Requests above `max_batch` remain selectable so
    // `start_prefill` can reject them with `InvalidArg` instead of starving forever.
    if need_slots <= max_batch && need_slots > available_slots {
        return None;
    }
    Some(idx)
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
    let mut best_key: Option<(u64, std::cmp::Reverse<usize>, u128)> = None;
    for (idx, pf) in prefilling.iter().enumerate() {
        let eff_prio =
            effective_priority(pf.params.priority, pf.enqueued_at, now, opts.aging_boost_ms)
                .saturating_add(u64::from(pf.is_resume) * RESUME_PRIORITY_BOOST);
        let rem = pf.prompt.len().saturating_sub(pf.pos);
        let wait_ns = now.saturating_duration_since(pf.enqueued_at).as_nanos();
        let key = (eff_prio, std::cmp::Reverse(rem), wait_ns);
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
            select_next_pending_index(&pending, &mut hints, 16, &opts, 4, 4, now),
            Some(1)
        );

        // Higher priority beats LPM.
        let mut pending2 = pending;
        pending2.push(make_req(vec![70; 4], RequestPriority::Interactive, false));
        assert_eq!(
            select_next_pending_index(&pending2, &mut hints, 16, &opts, 4, 4, now),
            Some(2)
        );

        // Aging boosts an old Background request past a fresh Normal request.
        let old = now - std::time::Duration::from_millis(2500);
        let mut bg = make_req(vec![1; 4], RequestPriority::Background, false);
        bg.enqueued_at = old;
        let fresh = make_req(vec![2; 4], RequestPriority::Normal, false);
        assert_eq!(
            select_next_pending_index(&[fresh, bg], &mut hints, 16, &opts, 4, 4, now),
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
            select_next_pending_index(&[req_a, req_b], &mut hints, 16, &low_thresh, 4, 4, now),
            Some(0)
        );
    }

    fn make_req_n(
        prompt: Vec<u32>,
        prio: RequestPriority,
        n: usize,
        is_resume: bool,
    ) -> PendingRequest {
        let mut req = make_req(prompt, prio, is_resume);
        req.params.n = n;
        req
    }

    #[test]
    fn scheduler_reserves_slots_for_waiting_multi_slot_request() {
        let mut hints = PrefixHintIndex::new(64);
        let now = Instant::now();
        let opts = BatcherScheduleOptions {
            aging_boost_ms: 1000,
            ..BatcherScheduleOptions::default()
        };
        let pending = vec![
            make_req_n(vec![1; 4], RequestPriority::Interactive, 2, false),
            make_req_n(vec![2; 4], RequestPriority::Normal, 1, false),
        ];
        assert_eq!(
            select_next_pending_index(&pending, &mut hints, 16, &opts, 1, 2, now),
            None,
            "available slots must be held for the higher-ranked n=2 request"
        );
        assert_eq!(
            select_next_pending_index(&pending, &mut hints, 16, &opts, 2, 2, now),
            Some(0)
        );
    }

    #[test]
    fn resume_boost_bounded_by_priority_and_aging() {
        let mut hints = PrefixHintIndex::new(64);
        let now = Instant::now();
        let opts = BatcherScheduleOptions {
            aging_boost_ms: 100,
            ..BatcherScheduleOptions::default()
        };
        // Resumed Background (0 + 1) loses to fresh Interactive (2).
        let resumed_bg = make_req(vec![1; 4], RequestPriority::Background, true);
        let fresh_interactive = make_req(vec![2; 4], RequestPriority::Interactive, false);
        assert_eq!(
            select_next_pending_index(
                &[resumed_bg, fresh_interactive],
                &mut hints,
                16,
                &opts,
                4,
                4,
                now
            ),
            Some(1)
        );
        // Resumed Normal (1 + 1) beats equally ranked fresh Normal.
        let resumed_normal = make_req(vec![3; 4], RequestPriority::Normal, true);
        let fresh_normal = make_req(vec![4; 4], RequestPriority::Normal, false);
        assert_eq!(
            select_next_pending_index(
                &[fresh_normal, resumed_normal],
                &mut hints,
                16,
                &opts,
                4,
                4,
                now
            ),
            Some(1)
        );
        // Fresh Normal aged past the bounded boost (1 + 3 > 0 + 1) beats resumed Background.
        let aged_normal = make_req(vec![5; 4], RequestPriority::Normal, false);
        let mut aged_normal = aged_normal;
        aged_normal.enqueued_at = now - std::time::Duration::from_millis(350);
        let resumed_bg_2 = make_req(vec![6; 4], RequestPriority::Background, true);
        assert_eq!(
            select_next_pending_index(
                &[resumed_bg_2, aged_normal],
                &mut hints,
                16,
                &opts,
                4,
                4,
                now
            ),
            Some(1)
        );
    }

    #[test]
    fn aging_zero_uses_default_non_starvation() {
        let now = Instant::now();
        let old = now - std::time::Duration::from_millis(2500);
        let default_boost = effective_priority(
            RequestPriority::Background,
            old,
            now,
            BatcherScheduleOptions::default().aging_boost_ms,
        );
        let zero_boost = effective_priority(RequestPriority::Background, old, now, 0);
        assert_eq!(zero_boost, default_boost);
        assert_eq!(zero_boost, 1);
        let mut hints = PrefixHintIndex::new(64);
        let opts = BatcherScheduleOptions {
            aging_boost_ms: 0,
            ..BatcherScheduleOptions::default()
        };
        let mut old_bg = make_req(vec![1; 4], RequestPriority::Background, false);
        old_bg.enqueued_at = old;
        let fresh = make_req(vec![2; 4], RequestPriority::Normal, false);
        assert_eq!(
            select_next_pending_index(&[fresh, old_bg], &mut hints, 16, &opts, 4, 4, now),
            Some(1)
        );
    }

    #[test]
    fn prefix_hint_index_refreshes_lru_on_hit() {
        let block = |seed: u32| -> Vec<u32> { (0..16).map(|i| seed + i).collect() };
        let a = block(100);
        let b = block(200);
        let c = block(300);
        let mut hints = PrefixHintIndex::new(2);
        hints.record_prefix(0, &a, 16);
        hints.record_prefix(0, &b, 16);
        let mut probe_a = a.clone();
        probe_a.push(999);
        assert_eq!(hints.match_prefix_tokens(0, &probe_a, 16), 16);
        hints.record_prefix(0, &c, 16);
        assert_eq!(hints.match_prefix_tokens(0, &probe_a, 16), 16);
        let mut probe_b = b.clone();
        probe_b.push(999);
        assert_eq!(hints.match_prefix_tokens(0, &probe_b, 16), 0);

        let mut small = PrefixHintIndex::new(1);
        small.record_prefix(0, &a, 16);
        small.record_prefix(0, &b, 16);
        let mut probe = a.clone();
        probe.push(999);
        assert_eq!(small.match_prefix_tokens(0, &probe, 16), 0);
        let mut probe_b = b;
        probe_b.push(999);
        assert_eq!(small.match_prefix_tokens(0, &probe_b, 16), 16);
    }
}
