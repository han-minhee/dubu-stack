use std::collections::{BTreeMap, HashMap};

use crate::hal::{HalProgress, StorageIoCompletion};
use crate::ledger::{
    AllocationKind, BudgetLedger, BudgetRejectReason, PhysicalAllocId, ReservationOp,
    ReservationTxn,
};
use crate::objects::{
    AccessMode, FenceToken, InstanceRef, Lease, ObjectCatalog, ObjectId, Representation,
};
use crate::topo::{AllocDomainId, CoherenceMode, ResourceGraph};
use serde::{Deserialize, Serialize};
use thiserror::Error;

use crate::residency::allocator::{AllocError, PoolAllocator};
use crate::residency::cache_policy::{CacheEntryMeta, FreqRecencyPolicy};
use crate::residency::retire::{ReclaimStats, RetireQueue, RetiredSlot};

#[derive(Debug, Error, Clone, PartialEq, Eq)]
pub enum ResidencyError {
    #[error("object {0:?} is not resident in any accessible domain")]
    NotResident(ObjectId),
    #[error("object {0:?} is still restoring and unreadable")]
    StillRestoring(ObjectId),
    #[error("refinement plane {obj:?} requires resident base object {base_obj:?}")]
    MissingBasePlane { obj: ObjectId, base_obj: ObjectId },
    #[error("instance {0:?} not found or stale generation")]
    StaleInstance(InstanceRef),
    #[error("budget reservation failed: {0}")]
    Budget(#[from] BudgetRejectReason),
    #[error("pool allocator error: {0}")]
    Alloc(#[from] AllocError),
    #[error("format conversion failed: {0}")]
    ConversionFailed(String),
    #[error("physical alloc {phys_id:?} already has a live alias in domain {domain:?}")]
    DuplicateAlias {
        phys_id: PhysicalAllocId,
        domain: AllocDomainId,
    },
}

/// Optional lossless decompression or layout conversion hook (e.g., GPU rANS decode).
pub trait FormatConverter: Send + Sync {
    fn convert(
        &self,
        src_repr: &Representation,
        dst_repr: &Representation,
        src_bytes: &[u8],
    ) -> Result<Vec<u8>, ResidencyError>;
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum CompletionOutcome {
    BecameResident(InstanceRef),
    FailedAndRetired(InstanceRef),
    StaleDropped(InstanceRef),
}

#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct ResidencyStats {
    pub live_instances: usize,
    pub retired_pending: usize,
    pub zero_copy_alias_hits: u64,
    pub spurious_copy_bytes: u64,
    pub stale_cqes_dropped: u64,
    pub evictions: u64,
    pub reclaimed_slots: u64,
    pub reclaimed_bytes: u64,
}

#[derive(Clone, Copy, PartialEq, Eq)]
enum InstanceState {
    Resident,
    Restoring,
}

struct LiveInstance {
    inst: InstanceRef,
    obj: ObjectId,
    phys_alloc_id: PhysicalAllocId,
    domain: AllocDomainId,
    byte_offset: u64,
    len: u64,
    owns_pool_slot: bool,
    state: InstanceState,
    last_use_fences: Vec<FenceToken>,
    inflight_io_refs: u32,
    pinned: bool,
    freq_score: u8,
    last_access_tick: u64,
    refines_base: Option<ObjectId>,
}

/// Single ownership boundary unifying physical instance registry, zero-copy alias leasing,
/// in-flight I/O generations, eviction, and two-phase fence-safe reclamation.
pub struct ResidencyEngine {
    instances: BTreeMap<u64, LiveInstance>,
    by_object: HashMap<ObjectId, Vec<u64>>,
    active_generations: HashMap<u64, u32>,
    next_instance_id: u64,
    next_phys_alloc_id: u64,
    allocator: PoolAllocator,
    retire_q: RetireQueue,
    policy: FreqRecencyPolicy,
    stats: ResidencyStats,
}

impl ResidencyEngine {
    pub fn new(graph: &ResourceGraph) -> Self {
        let mut allocator = PoolAllocator::new();
        for dom in &graph.alloc_domains {
            let bg_usable = graph
                .backing_group(dom.backing)
                .map_or(0, |b| b.usable_bytes());
            let cap = dom.domain_cap_bytes.map_or(bg_usable, |c| c.min(bg_usable));
            allocator.register_domain(dom.id, cap);
        }
        Self {
            instances: BTreeMap::new(),
            by_object: HashMap::new(),
            active_generations: HashMap::new(),
            next_instance_id: 1,
            next_phys_alloc_id: 1,
            allocator,
            retire_q: RetireQueue::new(),
            policy: FreqRecencyPolicy::new(),
            stats: ResidencyStats::default(),
        }
    }

    pub fn allocator(&self) -> &PoolAllocator {
        &self.allocator
    }

    pub fn retire_queue_len(&self) -> usize {
        self.retire_q.len()
    }

    pub fn stats(&self) -> ResidencyStats {
        let mut st = self.stats;
        st.live_instances = self.instances.len();
        st.retired_pending = self.retire_q.len();
        st
    }

    pub fn is_resident_in_accessible_domain(
        &self,
        obj: ObjectId,
        target_domain: AllocDomainId,
        graph: &ResourceGraph,
    ) -> bool {
        self.find_accessible_instance_id(obj, target_domain, graph)
            .is_some()
    }

    fn find_accessible_instance_id(
        &self,
        obj: ObjectId,
        target_domain: AllocDomainId,
        graph: &ResourceGraph,
    ) -> Option<(u64, bool)> {
        let ids = self.by_object.get(&obj)?;
        // Prefer exact domain match first.
        for &id in ids {
            if let Some(inst) = self.instances.get(&id)
                && inst.state == InstanceState::Resident
                && inst.domain == target_domain
            {
                return Some((id, false));
            }
        }
        // Then accept any zero-copy coherent alias on the same BackingGroup.
        for &id in ids {
            if let Some(inst) = self.instances.get(&id)
                && inst.state == InstanceState::Resident
                && graph
                    .alias_coherence(inst.domain, target_domain)
                    .is_some_and(CoherenceMode::allows_zero_copy_alias)
            {
                return Some((id, true));
            }
        }
        None
    }

    /// Allocate and register a resident physical instance in `domain`.
    pub fn allocate_resident(
        &mut self,
        obj: ObjectId,
        domain: AllocDomainId,
        len: u64,
        alignment: u64,
        kind: AllocationKind,
        pinned: bool,
        catalog: &ObjectCatalog,
        ledger: &mut BudgetLedger,
    ) -> Result<InstanceRef, ResidencyError> {
        let refines_base = catalog.get(obj).and_then(|u| u.refines.map(|r| r.base_obj));
        let phys_id = PhysicalAllocId(self.next_phys_alloc_id);
        self.next_phys_alloc_id += 1;

        let receipt = ledger.try_reserve(&ReservationTxn::new().push(
            ReservationOp::AllocatePhysical {
                phys_id,
                domain,
                bytes: len,
                kind,
            },
        ))?;
        ledger.forget_receipt(&receipt);

        let offset = match self.allocator.allocate(domain, len, alignment) {
            Ok(off) => off,
            Err(err) => {
                ledger.release_physical_alias(phys_id, domain);
                return Err(err.into());
            }
        };

        let id = self.next_instance_id;
        self.next_instance_id += 1;
        let generation = 1u32;
        let inst = InstanceRef { id, generation };
        let tick = self.policy.next_tick();
        self.active_generations.insert(id, generation);
        self.instances.insert(
            id,
            LiveInstance {
                inst,
                obj,
                phys_alloc_id: phys_id,
                domain,
                byte_offset: offset,
                len,
                owns_pool_slot: true,
                state: InstanceState::Resident,
                last_use_fences: Vec::new(),
                inflight_io_refs: 0,
                pinned,
                freq_score: 1,
                last_access_tick: tick,
                refines_base,
            },
        );
        self.by_object.entry(obj).or_default().push(id);
        Ok(inst)
    }

    /// Register a zero-copy alias view of an already-resident instance onto another `AllocDomain`
    /// sharing the same `BackingGroup` (0 bytes copied, 0 extra backing bytes charged).
    pub fn register_resident_uma_alias(
        &mut self,
        src_inst: InstanceRef,
        alias_domain: AllocDomainId,
        graph: &ResourceGraph,
        ledger: &mut BudgetLedger,
    ) -> Result<InstanceRef, ResidencyError> {
        let Some(src) = self.instances.get(&src_inst.id) else {
            return Err(ResidencyError::StaleInstance(src_inst));
        };
        if src.inst.generation != src_inst.generation {
            return Err(ResidencyError::StaleInstance(src_inst));
        }
        if !graph.shares_backing(src.domain, alias_domain) {
            return Err(ResidencyError::Budget(
                BudgetRejectReason::MismatchedAliasBacking {
                    phys_id: src.phys_alloc_id,
                    domain: alias_domain,
                },
            ));
        }
        let phys_id = src.phys_alloc_id;
        if self
            .instances
            .values()
            .any(|s| s.phys_alloc_id == phys_id && s.domain == alias_domain)
        {
            return Err(ResidencyError::DuplicateAlias {
                phys_id,
                domain: alias_domain,
            });
        }
        let obj = src.obj;
        let byte_offset = src.byte_offset;
        let len = src.len;
        let pinned = src.pinned;
        let refines_base = src.refines_base;

        let receipt =
            ledger.try_reserve(&ReservationTxn::new().push(ReservationOp::AttachAlias {
                phys_id,
                domain: alias_domain,
            }))?;
        ledger.forget_receipt(&receipt);

        let id = self.next_instance_id;
        self.next_instance_id += 1;
        let generation = 1u32;
        let inst = InstanceRef { id, generation };
        let tick = self.policy.next_tick();
        self.active_generations.insert(id, generation);
        self.instances.insert(
            id,
            LiveInstance {
                inst,
                obj,
                phys_alloc_id: phys_id,
                domain: alias_domain,
                byte_offset,
                len,
                owns_pool_slot: false,
                state: InstanceState::Resident,
                last_use_fences: Vec::new(),
                inflight_io_refs: 0,
                pinned,
                freq_score: 1,
                last_access_tick: tick,
                refines_base,
            },
        );
        self.by_object.entry(obj).or_default().push(id);
        Ok(inst)
    }

    /// Begin an asynchronous restore into a freshly reserved `Restoring` slot.
    pub fn begin_async_restore(
        &mut self,
        obj: ObjectId,
        domain: AllocDomainId,
        len: u64,
        alignment: u64,
        kind: AllocationKind,
        catalog: &ObjectCatalog,
        ledger: &mut BudgetLedger,
    ) -> Result<InstanceRef, ResidencyError> {
        let inst =
            self.allocate_resident(obj, domain, len, alignment, kind, false, catalog, ledger)?;
        if let Some(slot) = self.instances.get_mut(&inst.id) {
            slot.state = InstanceState::Restoring;
            slot.inflight_io_refs = 1;
        }
        Ok(inst)
    }

    /// Acquire a lease for `obj` accessible from `preferred_domain`.
    ///
    /// Enforces progressive-plane base residency and reuses zero-copy UMA aliases without copying.
    pub fn acquire_lease(
        &mut self,
        obj: ObjectId,
        preferred_domain: AllocDomainId,
        access: AccessMode,
        catalog: &ObjectCatalog,
        graph: &ResourceGraph,
    ) -> Result<Lease, ResidencyError> {
        if let Some(unit) = catalog.get(obj)
            && let Some(ref_dep) = unit.refines
            && !self.is_resident_in_accessible_domain(ref_dep.base_obj, preferred_domain, graph)
        {
            return Err(ResidencyError::MissingBasePlane {
                obj,
                base_obj: ref_dep.base_obj,
            });
        }

        let Some((id, via_alias)) = self.find_accessible_instance_id(obj, preferred_domain, graph)
        else {
            if self.by_object.get(&obj).is_some_and(|ids| {
                ids.iter().any(|i| {
                    self.instances
                        .get(i)
                        .is_some_and(|s| s.state == InstanceState::Restoring)
                })
            }) {
                return Err(ResidencyError::StillRestoring(obj));
            }
            return Err(ResidencyError::NotResident(obj));
        };

        let slot = self.instances.get_mut(&id).expect("checked");
        let mut meta = CacheEntryMeta {
            inst: slot.inst,
            freq_score: slot.freq_score,
            last_access_tick: slot.last_access_tick,
            pinned: slot.pinned,
            active_refinement_dependents: 0,
        };
        self.policy.record_hit(&mut meta);
        slot.freq_score = meta.freq_score;
        slot.last_access_tick = meta.last_access_tick;

        if via_alias {
            self.stats.zero_copy_alias_hits += 1;
        }

        Ok(Lease {
            inst: slot.inst,
            domain: slot.domain,
            byte_offset: slot.byte_offset,
            len: slot.len,
            access,
        })
    }

    /// Record queue fence usage so reclamation waits until every consuming queue finishes.
    pub fn stamp_use(&mut self, inst: InstanceRef, fence: FenceToken) {
        let Some(slot) = self.instances.get_mut(&inst.id) else {
            return;
        };
        if slot.inst.generation != inst.generation {
            return;
        }
        if let Some(existing) = slot
            .last_use_fences
            .iter_mut()
            .find(|f| f.queue_id == fence.queue_id)
        {
            existing.value = existing.value.max(fence.value);
        } else {
            slot.last_use_fences.push(fence);
        }
    }

    /// Handle an async storage completion, safely dropping delayed CQEs with stale generations.
    pub fn on_io_completion(&mut self, cqe: StorageIoCompletion) -> CompletionOutcome {
        let active_gen = self.active_generations.get(&cqe.inst.id).copied();
        if active_gen != Some(cqe.inst.generation) {
            self.stats.stale_cqes_dropped += 1;
            self.retire_q.release_inflight_io(cqe.inst);
            return CompletionOutcome::StaleDropped(cqe.inst);
        }
        let Some(slot) = self.instances.get_mut(&cqe.inst.id) else {
            self.stats.stale_cqes_dropped += 1;
            self.retire_q.release_inflight_io(cqe.inst);
            return CompletionOutcome::StaleDropped(cqe.inst);
        };
        slot.inflight_io_refs = slot.inflight_io_refs.saturating_sub(1);
        if cqe.result.is_ok() {
            slot.state = InstanceState::Resident;
            CompletionOutcome::BecameResident(cqe.inst)
        } else {
            let inst = slot.inst;
            self.retire_instance(inst);
            CompletionOutcome::FailedAndRetired(inst)
        }
    }

    /// Bump generation immediately and enqueue `inst` onto the two-phase [`RetireQueue`].
    /// Memory is never freed until all queue fences pass and `inflight_io_refs == 0`.
    pub fn retire_instance(&mut self, inst: InstanceRef) -> bool {
        let Some(active) = self.active_generations.get(&inst.id) else {
            return false;
        };
        if *active != inst.generation {
            return false;
        }
        // Instance ids are monotonic and never reused, so dropping the generation entry before
        // removing the slot both rejects late CQEs (even if `instances` was already missing) and
        // keeps registry memory bounded.
        self.active_generations.remove(&inst.id);
        let Some(slot) = self.instances.remove(&inst.id) else {
            return false;
        };
        if let Some(list) = self.by_object.get_mut(&slot.obj) {
            list.retain(|&id| id != slot.inst.id);
            if list.is_empty() {
                self.by_object.remove(&slot.obj);
            }
        }
        self.retire_q.push(RetiredSlot {
            inst: slot.inst,
            phys_alloc_id: slot.phys_alloc_id,
            domain: slot.domain,
            byte_offset: slot.byte_offset,
            len: slot.len,
            owns_pool_slot: slot.owns_pool_slot,
            last_use_fences: slot.last_use_fences,
            inflight_io_refs: slot.inflight_io_refs,
            max_fence_epoch: 0,
        });
        true
    }

    pub fn cancel_generation(&mut self, inst: InstanceRef) -> bool {
        self.retire_instance(inst)
    }

    /// Evict unpinned victims from `domain`, protecting base planes while any refinement depends on them.
    pub fn evict_for_bytes(
        &mut self,
        domain: AllocDomainId,
        needed_bytes: u64,
        hal: &dyn HalProgress,
        ledger: &mut BudgetLedger,
    ) -> Result<u64, ResidencyError> {
        let mut evicted_bytes = 0u64;
        while evicted_bytes < needed_bytes {
            let mut active_ref_counts: HashMap<ObjectId, u32> = HashMap::new();
            for s in self.instances.values() {
                if let Some(base) = s.refines_base {
                    *active_ref_counts.entry(base).or_insert(0) += 1;
                }
            }
            let candidates: Vec<CacheEntryMeta> = self
                .instances
                .values()
                .filter(|s| {
                    s.domain == domain && s.state == InstanceState::Resident && s.owns_pool_slot
                })
                .map(|s| CacheEntryMeta {
                    inst: s.inst,
                    freq_score: s.freq_score,
                    last_access_tick: s.last_access_tick,
                    pinned: s.pinned,
                    active_refinement_dependents: active_ref_counts
                        .get(&s.obj)
                        .copied()
                        .unwrap_or(0),
                })
                .collect();
            let Some(victim) = self.policy.select_victim(&candidates) else {
                break;
            };
            let before = self
                .allocator
                .stats(domain)
                .map_or(0, |s| s.allocated_bytes);
            if self.retire_instance(victim) {
                self.stats.evictions += 1;
                let _ = self.poll_reclaim(hal, ledger);
                let after = self
                    .allocator
                    .stats(domain)
                    .map_or(0, |s| s.allocated_bytes);
                let reclaimed = before.saturating_sub(after);
                evicted_bytes = evicted_bytes.saturating_add(reclaimed);
            } else {
                break;
            }
        }
        let before = self
            .allocator
            .stats(domain)
            .map_or(0, |s| s.allocated_bytes);
        let _ = self.poll_reclaim(hal, ledger);
        let after = self
            .allocator
            .stats(domain)
            .map_or(0, |s| s.allocated_bytes);
        evicted_bytes = evicted_bytes.saturating_add(before.saturating_sub(after));
        Ok(evicted_bytes)
    }

    pub fn poll_reclaim(
        &mut self,
        hal: &dyn HalProgress,
        ledger: &mut BudgetLedger,
    ) -> ReclaimStats {
        let r = self.retire_q.poll_reclaim(hal, &mut self.allocator, ledger);
        self.stats.reclaimed_slots += r.reclaimed_slots as u64;
        self.stats.reclaimed_bytes += r.reclaimed_bytes;
        r
    }
}
