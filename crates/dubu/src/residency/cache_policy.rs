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
