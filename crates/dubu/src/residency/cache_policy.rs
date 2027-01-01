use std::collections::{HashMap, HashSet, VecDeque};

use crate::objects::InstanceRef;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct CacheEntryMeta {
    pub inst: InstanceRef,
    pub freq_score: u8,
    pub last_access_tick: u64,
    pub pinned: bool,
    pub active_refinement_dependents: u32,
}

/// Unified Clock-LFU (2-bit frequency) + recency victim selector respecting pinning
/// and progressive-plane base dependencies.
#[derive(Debug, Default)]
pub struct FreqRecencyPolicy {
    tick: u64,
}

impl FreqRecencyPolicy {
    pub fn new() -> Self {
        Self { tick: 1 }
    }

    pub fn record_hit(&mut self, meta: &mut CacheEntryMeta) {
        self.tick = self.tick.wrapping_add(1);
        meta.freq_score = meta.freq_score.saturating_add(1).min(3);
        meta.last_access_tick = self.tick;
    }

    pub fn next_tick(&mut self) -> u64 {
        self.tick = self.tick.wrapping_add(1);
        self.tick
    }

    /// Select the lowest-value evictable candidate (freq score first, then oldest tick).
    ///
    /// Pinned instances and base planes with active resident refinement dependents are skipped.
    pub fn select_victim(&self, candidates: &[CacheEntryMeta]) -> Option<InstanceRef> {
        candidates
            .iter()
            .filter(|c| !c.pinned && c.active_refinement_dependents == 0)
            .min_by_key(|c| (c.freq_score, c.last_access_tick, c.inst.id))
            .map(|c| c.inst)
    }
}

/// Entry flags supplied to [`S3FifoPolicy::access`] when a key is first admitted.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct S3FifoMetaFlags {
    pub pinned: bool,
    pub active_refinement_dependents: u32,
}

impl S3FifoMetaFlags {
    pub const NONE: Self = Self {
        pinned: false,
        active_refinement_dependents: 0,
    };

    pub const fn pinned() -> Self {
        Self {
            pinned: true,
            active_refinement_dependents: 0,
        }
    }

    pub const fn with_refinement_dependents(active_refinement_dependents: u32) -> Self {
        Self {
            pinned: false,
            active_refinement_dependents,
        }
    }
}

impl From<CacheEntryMeta> for S3FifoMetaFlags {
    fn from(meta: CacheEntryMeta) -> Self {
        Self {
            pinned: meta.pinned,
            active_refinement_dependents: meta.active_refinement_dependents,
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum S3FifoAccessOutcome {
    /// Key was resident in Small or Main; its 2-bit frequency counter was incremented.
    Hit,
    /// Key was absent from the resident cache but present in the metadata-only Ghost ring,
    /// so it was admitted straight into Main.
    GhostHitToMain,
    /// Key was admitted into the Small probation FIFO.
    InsertedSmall,
    /// Every candidate in the target queues is pinned or has active refinement dependents,
    /// so no victim could be evicted without violating protection invariants.
    RejectedAllProtected,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct S3FifoEviction {
    pub key: u64,
    pub from_main: bool,
    pub promoted_to_main: bool,
    pub inserted_into_ghost: bool,
}

#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct S3FifoStats {
    pub accesses: u64,
    pub hits: u64,
    pub misses: u64,
    pub ghost_hits: u64,
    pub small_inserts: u64,
    pub main_inserts: u64,
    pub small_evictions: u64,
    pub small_promotions: u64,
    pub main_evictions: u64,
    pub ghost_pushes: u64,
    pub protected_skips: u64,
    pub rejected_inserts: u64,
}

#[derive(Debug, Clone, Copy)]
struct S3Entry {
    /// 2-bit saturating frequency counter (`0..=3`).
    freq: u8,
    pinned: bool,
    active_refinement_dependents: u32,
    last_access_tick: u64,
}

impl S3Entry {
    fn is_protected(&self) -> bool {
        self.pinned || self.active_refinement_dependents > 0
    }
}

/// S3-FIFO cache policy with a Small probation FIFO, a Main protected FIFO, and an optional
/// metadata-only Ghost FIFO ring.
///
/// - Small holds ~10% of slots by default (`small_cap = max(1, round(capacity * ratio))`);
///   Main holds the remaining ~90%.
/// - Each resident key has a 2-bit saturating frequency counter initialized to `0`, incremented
///   on every resident hit up to `3`.
/// - **Promotion threshold (standard S3-FIFO):** when Small is full and its head is evicted, a
///   key with `freq >= 1` is promoted to the tail of Main with `freq` reset to `0`. A key with
///   `freq == 0` is evicted permanently and (when Ghost is enabled) its key is pushed into the
///   metadata-only Ghost ring.
/// - **Ghost hit:** a miss whose key is in Ghost is admitted directly to Main (skipping Small)
///   and removed from Ghost.
/// - **Main eviction:** head keys with `freq > 0` are decremented (`freq -= 1`) and rotated to
///   the tail; `freq == 0` keys are evicted permanently and never pushed into Ghost.
/// - Pinned entries and entries with `active_refinement_dependents > 0` are skipped/rotated
///   during eviction; if every entry is protected the policy returns `None` without spinning.
pub struct S3FifoPolicy {
    capacity_slots: usize,
    small_cap: usize,
    main_cap: usize,
    small_ratio: f64,
    use_ghost: bool,
    ghost_cap: usize,
    tick: u64,
    small: VecDeque<u64>,
    main: VecDeque<u64>,
    ghost: VecDeque<u64>,
    entries: HashMap<u64, S3Entry>,
    ghost_set: HashSet<u64>,
    stats: S3FifoStats,
}

impl S3FifoPolicy {
    /// Standard S3-FIFO with 10%/90% split and Ghost enabled (default Ghost capacity = slots).
    pub fn new(capacity_slots: usize) -> Self {
        let capacity = capacity_slots.max(1);
        Self::with_config(capacity, 0.10, true, capacity)
    }

    /// S3-FIFO without the Ghost ring (10%/90% split).
    pub fn new_without_ghost(capacity_slots: usize) -> Self {
        let capacity = capacity_slots.max(1);
        Self::with_config(capacity, 0.10, false, 0)
    }

    /// S3-FIFO with explicit graph toggle and Ghost capacity.
    pub fn with_config(
        capacity_slots: usize,
        small_ratio: f64,
        use_ghost: bool,
        ghost_capacity: usize,
    ) -> Self {
        let capacity_slots = capacity_slots.max(1);
        let ratio = if small_ratio.is_finite() {
            small_ratio.clamp(0.0, 1.0)
        } else {
            0.10
        };
        let small_cap = (((capacity_slots as f64) * ratio).round() as usize)
            .max(1)
            .min(capacity_slots);
        let main_cap = capacity_slots.saturating_sub(small_cap);
        Self {
            capacity_slots,
            small_cap,
            main_cap,
            small_ratio: ratio,
            use_ghost,
            ghost_cap: ghost_capacity,
            tick: 0,
            small: VecDeque::with_capacity(small_cap),
            main: VecDeque::with_capacity(main_cap),
            ghost: VecDeque::with_capacity(ghost_capacity.min(capacity_slots)),
            entries: HashMap::with_capacity(capacity_slots),
            ghost_set: HashSet::new(),
            stats: S3FifoStats::default(),
        }
    }

    pub fn capacity_slots(&self) -> usize {
        self.capacity_slots
    }

    pub fn small_cap(&self) -> usize {
        self.small_cap
    }

    pub fn main_cap(&self) -> usize {
        self.main_cap
    }

    pub fn small_ratio(&self) -> f64 {
        self.small_ratio
    }

    pub fn use_ghost(&self) -> bool {
        self.use_ghost
    }

    pub fn ghost_capacity(&self) -> usize {
        self.ghost_cap
    }

    /// Access `key`, returning whether it hit, was promoted from Ghost, or was inserted.
    pub fn access(&mut self, key: u64, meta_flags: S3FifoMetaFlags) -> S3FifoAccessOutcome {
        self.tick = self.tick.wrapping_add(1);
        let tick = self.tick;
        self.stats.accesses += 1;

        if let Some(entry) = self.entries.get_mut(&key) {
            entry.freq = entry.freq.saturating_add(1).min(3);
            entry.last_access_tick = tick;
            self.stats.hits += 1;
            return S3FifoAccessOutcome::Hit;
        }

        self.stats.misses += 1;
        if self.use_ghost && self.ghost_set.contains(&key) {
            self.stats.ghost_hits += 1;
            self.remove_ghost(key);
            if self.main_cap > 0 {
                if self.main.len() >= self.main_cap && self.evict_from_main().is_none() {
                    // All Main entries are protected: keep Ghost metadata and reject cleanly.
                    self.push_ghost(key);
                    self.stats.rejected_inserts += 1;
                    return S3FifoAccessOutcome::RejectedAllProtected;
                }
                self.insert_main(key, meta_flags, tick);
                return S3FifoAccessOutcome::GhostHitToMain;
            }
            // Degenerate capacity=1 where Main has zero slots: fall through to Small admission.
        }

        if self.small.len() >= self.small_cap {
            let _ = self.evict_from_small();
        }
        if self.small.len() >= self.small_cap {
            self.stats.rejected_inserts += 1;
            return S3FifoAccessOutcome::RejectedAllProtected;
        }
        self.insert_small(key, meta_flags, tick);
        S3FifoAccessOutcome::InsertedSmall
    }

    fn insert_small(&mut self, key: u64, flags: S3FifoMetaFlags, tick: u64) {
        self.entries.insert(
            key,
            S3Entry {
                freq: 0,
                pinned: flags.pinned,
                active_refinement_dependents: flags.active_refinement_dependents,
                last_access_tick: tick,
            },
        );
        self.small.push_back(key);
        self.stats.small_inserts += 1;
    }

    fn insert_main(&mut self, key: u64, flags: S3FifoMetaFlags, tick: u64) {
        self.entries.insert(
            key,
            S3Entry {
                freq: 0,
                pinned: flags.pinned,
                active_refinement_dependents: flags.active_refinement_dependents,
                last_access_tick: tick,
            },
        );
        self.main.push_back(key);
        self.stats.main_inserts += 1;
    }

    pub fn set_pinned(&mut self, key: u64, pinned: bool) {
        if let Some(entry) = self.entries.get_mut(&key) {
            entry.pinned = pinned;
        }
    }

    pub fn set_refinement_dependents(&mut self, key: u64, dependents: u32) {
        if let Some(entry) = self.entries.get_mut(&key) {
            entry.active_refinement_dependents = dependents;
        }
    }

    pub fn contains(&self, key: u64) -> bool {
        self.entries.contains_key(&key)
    }

    pub fn contains_ghost(&self, key: u64) -> bool {
        self.use_ghost && self.ghost_set.contains(&key)
    }

    pub fn len(&self) -> usize {
        self.entries.len()
    }

    pub fn is_empty(&self) -> bool {
        self.entries.is_empty()
    }

    pub fn small_len(&self) -> usize {
        self.small.len()
    }

    pub fn main_len(&self) -> usize {
        self.main.len()
    }

    pub fn ghost_len(&self) -> usize {
        self.ghost.len()
    }

    pub fn stats(&self) -> S3FifoStats {
        self.stats
    }

    /// Compatibility victim selector over caller-supplied metadata, mirroring
    /// [`FreqRecencyPolicy::select_victim`] (frequency then recency, skipping protected entries).
    pub fn select_victim(&self, candidates: &[CacheEntryMeta]) -> Option<InstanceRef> {
        FreqRecencyPolicy::new().select_victim(candidates)
    }

    /// Evict one entry from the cache, preferring Small when it is at capacity (or Main is empty).
    /// Returns `None` if every entry is pinned or has active refinement dependents.
    pub fn evict_one(&mut self) -> Option<S3FifoEviction> {
        let prefer_small = self.small.len() >= self.small_cap || self.main.is_empty();
        if prefer_small {
            if let Some(ev) = self.evict_from_small() {
                return Some(ev);
            }
            if !self.main.is_empty() {
                return self.evict_from_main();
            }
            None
        } else {
            if let Some(ev) = self.evict_from_main() {
                return Some(ev);
            }
            if !self.small.is_empty() {
                return self.evict_from_small();
            }
            None
        }
    }

    fn evict_from_small(&mut self) -> Option<S3FifoEviction> {
        if self.small.is_empty() {
            return None;
        }
        // Fast-path guard against infinite rotation when every Small entry is protected.
        let has_evictable = self
            .small
            .iter()
            .any(|k| self.entries.get(k).is_some_and(|e| !e.is_protected()));
        if !has_evictable {
            self.stats.protected_skips += 1;
            return None;
        }
        let mut attempts = self.small.len();
        while attempts > 0 {
            attempts -= 1;
            let key = self.small.pop_front()?;
            let Some(entry) = self.entries.get(&key).copied() else {
                continue;
            };
            if entry.is_protected() {
                self.stats.protected_skips += 1;
                self.small.push_back(key);
                continue;
            }
            // Standard S3-FIFO promotion threshold: freq >= 1 promotes Small -> Main.
            if entry.freq >= 1 && self.main_cap > 0 {
                self.entries.remove(&key);
                let mut promoted = entry;
                promoted.freq = 0;
                let main_victim = if self.main.len() >= self.main_cap {
                    self.evict_from_main()
                } else {
                    None
                };
                if self.main.len() < self.main_cap {
                    self.entries.insert(key, promoted);
                    self.main.push_back(key);
                    self.stats.small_promotions += 1;
                    // Never report a promoted (still-resident) key as evicted.
                    // If Main evicted a victim to make room, return that actual victim;
                    // otherwise Main had free capacity, so continue until a slot is freed.
                    if let Some(ev) = main_victim {
                        return Some(ev);
                    }
                    continue;
                }
                // Main could not free a slot (all protected): evict permanently below.
            } else {
                self.entries.remove(&key);
            }
            let to_ghost = self.push_ghost_if_enabled(key);
            self.stats.small_evictions += 1;
            return Some(S3FifoEviction {
                key,
                from_main: false,
                promoted_to_main: false,
                inserted_into_ghost: to_ghost,
            });
        }
        None
    }

    fn evict_from_main(&mut self) -> Option<S3FifoEviction> {
        if self.main.is_empty() {
            return None;
        }
        let has_evictable = self
            .main
            .iter()
            .any(|k| self.entries.get(k).is_some_and(|e| !e.is_protected()));
        if !has_evictable {
            self.stats.protected_skips += 1;
            return None;
        }
        // Each entry needs at most 3 decrement rotations + 1 eviction pop; bound prevents
        // spinning on protected entries.
        let mut attempts = self.main.len().saturating_mul(5).max(1);
        while attempts > 0 {
            attempts -= 1;
            let key = self.main.pop_front()?;
            let Some(entry) = self.entries.get(&key).copied() else {
                continue;
            };
            if entry.is_protected() {
                self.stats.protected_skips += 1;
                self.main.push_back(key);
                continue;
            }
            if entry.freq > 0 {
                if let Some(e) = self.entries.get_mut(&key) {
                    e.freq -= 1;
                }
                self.main.push_back(key);
                continue;
            }
            self.entries.remove(&key);
            self.stats.main_evictions += 1;
            return Some(S3FifoEviction {
                key,
                from_main: true,
                promoted_to_main: false,
                inserted_into_ghost: false,
            });
        }
        None
    }

    fn push_ghost_if_enabled(&mut self, key: u64) -> bool {
        if !self.use_ghost || self.ghost_cap == 0 {
            return false;
        }
        self.push_ghost(key);
        true
    }

    fn push_ghost(&mut self, key: u64) {
        if !self.use_ghost || self.ghost_cap == 0 {
            return;
        }
        if self.ghost_set.contains(&key) {
            return;
        }
        while self.ghost.len() >= self.ghost_cap {
            if let Some(old) = self.ghost.pop_front() {
                self.ghost_set.remove(&old);
            } else {
                break;
            }
        }
        self.ghost.push_back(key);
        self.ghost_set.insert(key);
        self.stats.ghost_pushes += 1;
    }

    fn remove_ghost(&mut self, key: u64) {
        if self.ghost_set.remove(&key)
            && let Some(pos) = self.ghost.iter().position(|&k| k == key)
        {
            self.ghost.remove(pos);
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn s3fifo_10_90_split_and_ghost_hit_promotes_straight_to_main() {
        let mut policy = S3FifoPolicy::with_config(100, 0.10, true, 100);
        assert_eq!(policy.capacity_slots(), 100);
        assert_eq!(policy.small_cap(), 10);
        assert_eq!(policy.main_cap(), 90);

        // Fill Small with 10 unique keys (freq == 0).
        for key in 1..=10u64 {
            assert_eq!(
                policy.access(key, S3FifoMetaFlags::NONE),
                S3FifoAccessOutcome::InsertedSmall
            );
        }
        assert_eq!(policy.small_len(), 10);
        assert_eq!(policy.main_len(), 0);

        // Key 11 evicts Small head key 1 (freq 0) into the Ghost ring.
        assert_eq!(
            policy.access(11, S3FifoMetaFlags::NONE),
            S3FifoAccessOutcome::InsertedSmall
        );
        assert!(!policy.contains(1));
        assert!(policy.contains_ghost(1));
        assert_eq!(policy.ghost_len(), 1);

        // Re-accessing a Ghost key promotes directly to Main, bypassing Small.
        assert_eq!(
            policy.access(1, S3FifoMetaFlags::NONE),
            S3FifoAccessOutcome::GhostHitToMain
        );
        assert!(policy.contains(1));
        assert!(!policy.contains_ghost(1));
        assert_eq!(policy.ghost_len(), 0);
        assert_eq!(policy.main_len(), 1);
        assert!(policy.main.contains(&1));
        let st = policy.stats();
        assert_eq!(st.ghost_hits, 1);
        assert_eq!(st.ghost_pushes, 1);
        assert_eq!(st.main_inserts, 1);
    }

    #[test]
    fn s3fifo_without_ghost_never_populates_ghost_ring() {
        let mut policy = S3FifoPolicy::new_without_ghost(20);
        assert_eq!(policy.small_cap(), 2);
        assert_eq!(policy.main_cap(), 18);
        for key in 1..=3u64 {
            policy.access(key, S3FifoMetaFlags::NONE);
        }
        assert!(!policy.contains(1));
        assert_eq!(policy.ghost_len(), 0);
        assert_eq!(policy.stats().ghost_pushes, 0);
    }

    #[test]
    fn s3fifo_scan_resistance_protects_hot_main_entries_from_one_hit_wonders() {
        let mut policy = S3FifoPolicy::new(100); // small=10, main=90, ghost enabled
        // Touch 20 hot keys twice: second access bumps freq to 1 so Small eviction promotes them.
        for key in 1..=20u64 {
            policy.access(key, S3FifoMetaFlags::NONE);
            assert_eq!(
                policy.access(key, S3FifoMetaFlags::NONE),
                S3FifoAccessOutcome::Hit
            );
        }
        assert!(policy.main_len() >= 10, "hot keys should promote into Main");

        // Stream 1500 one-hit-wonder scan keys; they must churn Small/Ghost without polluting Main.
        for key in 10_000..11_500u64 {
            assert_eq!(
                policy.access(key, S3FifoMetaFlags::NONE),
                S3FifoAccessOutcome::InsertedSmall
            );
        }
        for key in 1..=20u64 {
            assert!(
                policy.contains(key),
                "hot key {key} should survive the scan"
            );
        }
        assert_eq!(
            policy.stats().main_evictions,
            0,
            "one-hit scan keys must not force Main evictions"
        );
        assert!(!policy.contains(10_000));
        assert!(policy.main_len() <= 30);
    }

    #[test]
    fn s3fifo_pinning_and_refinement_dependents_block_eviction() {
        let mut policy = S3FifoPolicy::new_without_ghost(100); // small=10, main=90
        for key in 1..=10u64 {
            policy.access(key, S3FifoMetaFlags::NONE);
        }
        // Protect head key 1 via pinning: next insert rotates past it and evicts key 2.
        policy.set_pinned(1, true);
        policy.access(11, S3FifoMetaFlags::NONE);
        assert!(policy.contains(1));
        assert!(!policy.contains(2));

        // Protect head key 3 via progressive-plane refinement dependents.
        policy.set_refinement_dependents(3, 1);
        policy.access(12, S3FifoMetaFlags::NONE);
        assert!(policy.contains(3));
        assert!(!policy.contains(4));

        // Once dependents drop to zero, key 3 becomes evictable again.
        policy.set_refinement_dependents(3, 0);
        policy.set_pinned(1, false);
        // Drain all remaining unpinned entries until key 3 is gone.
        for key in 100..200u64 {
            policy.access(key, S3FifoMetaFlags::NONE);
        }
        assert!(!policy.contains(3));
    }

    #[test]
    fn s3fifo_all_protected_returns_none_without_hanging() {
        // Configured 50%/50% split: Small holds 2, Main holds 2.
        let mut policy = S3FifoPolicy::with_config(4, 0.5, false, 0);
        assert_eq!(policy.small_cap(), 2);
        assert_eq!(policy.main_cap(), 2);
        for key in 1..=2u64 {
            policy.access(key, S3FifoMetaFlags::NONE);
        }
        // Bump freq on both Small entries, then insert 3 and 4 to promote them into Main.
        policy.access(1, S3FifoMetaFlags::NONE);
        policy.access(1, S3FifoMetaFlags::NONE); // freq saturates at 3
        policy.access(2, S3FifoMetaFlags::NONE);
        policy.access(3, S3FifoMetaFlags::NONE); // evicts key 1 -> promotes to Main
        policy.access(4, S3FifoMetaFlags::NONE); // evicts key 2 -> promotes to Main
        assert_eq!(policy.len(), 4);
        assert_eq!(policy.main_len(), 2);
        assert_eq!(policy.small_len(), 2);

        // Pin all resident entries: evict_one must return None instead of spinning.
        for key in 1..=4u64 {
            policy.set_pinned(key, true);
        }
        assert_eq!(policy.evict_one(), None);

        // Insertion while all entries are protected is rejected instead of looping or evicting.
        assert_eq!(
            policy.access(5, S3FifoMetaFlags::NONE),
            S3FifoAccessOutcome::RejectedAllProtected
        );
        assert!(!policy.contains(5));
        assert_eq!(policy.stats().rejected_inserts, 1);
        assert_eq!(policy.len(), 4);
    }

    #[test]
    fn s3fifo_evict_one_never_reports_promoted_key_as_evicted() {
        // Free Main capacity: Small entry 1 (freq=1) promotes to Main, Small entry 2 is evicted.
        let mut policy = S3FifoPolicy::with_config(4, 0.5, false, 0);
        policy.access(1, S3FifoMetaFlags::NONE);
        policy.access(1, S3FifoMetaFlags::NONE); // freq=1 -> promotes
        policy.access(2, S3FifoMetaFlags::NONE); // freq=0 -> actual victim
        let ev = policy
            .evict_one()
            .expect("should evict a real victim after promoting key 1");
        assert!(!policy.contains(ev.key), "evicted key must not be resident");
        assert!(policy.contains(1), "promoted key 1 must remain resident");
        assert_eq!(ev.key, 2);
        assert!(!ev.promoted_to_main);

        // Full Main capacity: promoting key 3 into full Main returns the actual Main victim.
        let mut full = S3FifoPolicy::with_config(4, 0.5, false, 0);
        full.access(10, S3FifoMetaFlags::NONE);
        full.access(10, S3FifoMetaFlags::NONE);
        full.access(11, S3FifoMetaFlags::NONE);
        full.access(11, S3FifoMetaFlags::NONE);
        full.access(12, S3FifoMetaFlags::NONE); // triggers promote 10 -> Main
        full.access(13, S3FifoMetaFlags::NONE); // triggers promote 11 -> Main
        full.access(12, S3FifoMetaFlags::NONE); // freq=1 -> promotes on next evict
        let ev_full = full
            .evict_one()
            .expect("should return actual Main victim when promoting into full Main");
        assert!(!full.contains(ev_full.key), "returned victim must be gone");
        assert!(full.contains(12), "promoted key 12 must remain resident");
        assert!(ev_full.from_main);
    }
}
