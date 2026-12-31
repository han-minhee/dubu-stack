use std::cmp::{Ordering, Reverse};
use std::collections::BinaryHeap;

use crate::hal::HalProgress;
use crate::ledger::{BudgetLedger, PhysicalAllocId};
use crate::objects::{FenceToken, InstanceRef};
use crate::topo::AllocDomainId;

use crate::residency::allocator::PoolAllocator;

#[derive(Debug, Clone)]
pub struct RetiredSlot {
    pub inst: InstanceRef,
    pub phys_alloc_id: PhysicalAllocId,
    pub domain: AllocDomainId,
    pub byte_offset: u64,
    pub len: u64,
    /// If `true`, slot owns physical pool bytes and must call `PoolAllocator::free_slot` on reclaim.
    pub owns_pool_slot: bool,
    pub last_use_fences: Vec<FenceToken>,
    pub inflight_io_refs: u32,
    pub max_fence_epoch: u64,
}

impl RetiredSlot {
    pub fn recompute_epoch(&mut self) {
        self.max_fence_epoch = self
            .last_use_fences
            .iter()
            .map(|f| f.value)
            .max()
            .unwrap_or(0);
    }

    fn is_reclaimable(&self, hal: &dyn HalProgress) -> bool {
        self.inflight_io_refs == 0
            && self
                .last_use_fences
                .iter()
                .all(|ft| hal.completed_fence(ft.queue_id) >= ft.value)
    }
}

impl PartialEq for RetiredSlot {
    fn eq(&self, other: &Self) -> bool {
        self.max_fence_epoch == other.max_fence_epoch
            && self.inflight_io_refs == other.inflight_io_refs
            && self.inst == other.inst
    }
}

impl Eq for RetiredSlot {}

impl Ord for RetiredSlot {
    fn cmp(&self, other: &Self) -> Ordering {
        self.max_fence_epoch
            .cmp(&other.max_fence_epoch)
            .then_with(|| self.inflight_io_refs.cmp(&other.inflight_io_refs))
            .then_with(|| self.inst.id.cmp(&other.inst.id))
            .then_with(|| self.inst.generation.cmp(&other.inst.generation))
    }
}

impl PartialOrd for RetiredSlot {
    fn partial_cmp(&self, other: &Self) -> Option<Ordering> {
        Some(self.cmp(other))
    }
}

#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct ReclaimStats {
    pub reclaimed_slots: usize,
    pub reclaimed_bytes: u64,
    pub still_pending: usize,
}

/// Two-phase, fence-safe reclamation queue ordered by `max_fence_epoch`.
///
/// Sweeps past still-blocked entries (e.g., waiting on a slow I/O queue) so one slow completion
/// never head-of-line blocks reclamation of ready slots on faster queues.
#[derive(Default)]
pub struct RetireQueue {
    heap: BinaryHeap<Reverse<RetiredSlot>>,
    deferred_scratch: Vec<Reverse<RetiredSlot>>,
}

impl RetireQueue {
    pub fn new() -> Self {
        Self::default()
    }

    pub fn len(&self) -> usize {
        self.heap.len()
    }

    pub fn is_empty(&self) -> bool {
        self.heap.is_empty()
    }

    pub fn push(&mut self, mut slot: RetiredSlot) {
        slot.recompute_epoch();
        self.heap.push(Reverse(slot));
    }

    /// Decrement `inflight_io_refs` for a retired slot when a cancelled/delayed CQE arrives.
    pub fn release_inflight_io(&mut self, inst: InstanceRef) -> bool {
        let mut found = false;
        self.deferred_scratch.clear();
        while let Some(mut item) = self.heap.pop() {
            if item.0.inst == inst && item.0.inflight_io_refs > 0 {
                item.0.inflight_io_refs -= 1;
                found = true;
            }
            self.deferred_scratch.push(item);
        }
        for item in self.deferred_scratch.drain(..) {
            self.heap.push(item);
        }
        found
    }

    pub fn poll_reclaim(
        &mut self,
        hal: &dyn HalProgress,
        alloc: &mut PoolAllocator,
        ledger: &mut BudgetLedger,
    ) -> ReclaimStats {
        let mut stats = ReclaimStats::default();
        self.deferred_scratch.clear();
        while let Some(Reverse(slot)) = self.heap.pop() {
            if !slot.is_reclaimable(hal) {
                self.deferred_scratch.push(Reverse(slot));
                continue;
            }
            if slot.owns_pool_slot {
                // Keep the physical pool slot until every live alias reservation has retired.
                if ledger.physical_alias_refcount(slot.phys_alloc_id) > 1 {
                    self.deferred_scratch.push(Reverse(slot));
                    continue;
                }
                if alloc
                    .free_slot(slot.domain, slot.byte_offset, slot.len)
                    .is_err()
                {
                    self.deferred_scratch.push(Reverse(slot));
                    continue;
                }
            }
            ledger.release_physical_alias(slot.phys_alloc_id, slot.domain);
            stats.reclaimed_slots += 1;
            if slot.owns_pool_slot {
                stats.reclaimed_bytes = stats.reclaimed_bytes.saturating_add(slot.len);
            }
        }
        for item in self.deferred_scratch.drain(..) {
            self.heap.push(item);
        }
        stats.still_pending = self.heap.len();
        stats
    }
}
