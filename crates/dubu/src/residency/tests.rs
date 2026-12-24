use std::collections::BTreeMap;
use std::sync::Mutex;

use crate::hal::{HalProgress, StorageIoCompletion, StoragePathKind};
use crate::ledger::{AllocationKind, BudgetLedger};
use crate::objects::{
    AccessMode, FenceToken, LayoutEncoding, ObjectCatalog, ObjectId, ObjectKey, PlacementUnit,
    QueueId, RefinesDependency, Representation,
};
use crate::topo::{AllocDomainId, ProvenanceTag, strix_halo_128gb};

use crate::residency::engine::{CompletionOutcome, ResidencyEngine, ResidencyError};

struct FakeProgress {
    completed: Mutex<BTreeMap<QueueId, u64>>,
}

impl FakeProgress {
    fn new() -> Self {
        Self {
            completed: Mutex::new(BTreeMap::new()),
        }
    }

    fn advance(&self, q: QueueId, val: u64) {
        self.completed.lock().unwrap().insert(q, val);
    }
}

impl HalProgress for FakeProgress {
    fn completed_fence(&self, queue_id: QueueId) -> u64 {
        self.completed
            .lock()
            .unwrap()
            .get(&queue_id)
            .copied()
            .unwrap_or(0)
    }

    fn submitted_fence(&self, queue_id: QueueId) -> u64 {
        self.completed_fence(queue_id)
    }
}

fn unit(id: u64, key: ObjectKey, bytes: u64) -> PlacementUnit {
    PlacementUnit::new(
        ObjectId(id),
        key,
        Representation {
            format_code: 1,
            layout: LayoutEncoding::RowQuadSoA,
            byte_len: bytes,
            alignment_bytes: 4096,
            compressed: false,
        },
    )
}

#[test]
fn uma_alias_lease_is_zero_copy_and_double_counts_nothing() {
    let graph = strix_halo_128gb(ProvenanceTag::VendorSpec);
    let mut ledger = BudgetLedger::new(&graph, false).unwrap();
    let mut catalog = ObjectCatalog::new();
    let obj = ObjectId(1);
    catalog
        .register(unit(
            1,
            ObjectKey::DenseProjection {
                layer: 0,
                proj_hash: 1,
                tp_rank: 0,
            },
            1 << 20,
        ))
        .unwrap();

    let mut eng = ResidencyEngine::new(&graph);
    let host_inst = eng
        .allocate_resident(
            obj,
            AllocDomainId(0),
            1 << 20,
            4096,
            AllocationKind::Weight,
            true,
            &catalog,
            &mut ledger,
        )
        .unwrap();

    // Lease from igpu_gtt (domain 1) sharing uma_lpddr5x backing -> zero-copy alias hit.
    let lease = eng
        .acquire_lease(
            obj,
            AllocDomainId(1),
            AccessMode::ReadShared,
            &catalog,
            &graph,
        )
        .unwrap();
    assert_eq!(lease.inst, host_inst);
    assert_eq!(eng.stats().zero_copy_alias_hits, 1);
    assert_eq!(eng.stats().spurious_copy_bytes, 0);

    // Explicitly registering a second domain alias charges 0 extra BackingGroup bytes.
    let _alias = eng
        .register_resident_uma_alias(host_inst, AllocDomainId(1), &graph, &mut ledger)
        .unwrap();
    assert_eq!(
        ledger
            .backing_snapshot(crate::topo::BackingGroupId(0))
            .unwrap()
            .total_used_bytes,
        1 << 20
    );
    ledger.verify_invariants().unwrap();
}

#[test]
fn two_phase_retire_queue_avoids_uaf_and_hol_blocking() {
    let graph = strix_halo_128gb(ProvenanceTag::VendorSpec);
    let mut ledger = BudgetLedger::new(&graph, false).unwrap();
    let mut catalog = ObjectCatalog::new();
    for id in [1u64, 2u64] {
        catalog
            .register(unit(
                id,
                ObjectKey::MoeExpertPack {
                    layer: 0,
                    expert_id: id as u32,
                },
                4096,
            ))
            .unwrap();
    }

    let mut eng = ResidencyEngine::new(&graph);
    let i_slow = eng
        .allocate_resident(
            ObjectId(1),
            AllocDomainId(0),
            4096,
            4096,
            AllocationKind::Weight,
            false,
            &catalog,
            &mut ledger,
        )
        .unwrap();
    let i_fast = eng
        .allocate_resident(
            ObjectId(2),
            AllocDomainId(0),
            4096,
            4096,
            AllocationKind::Weight,
            false,
            &catalog,
            &mut ledger,
        )
        .unwrap();

    let q_slow = QueueId(0);
    let q_fast = QueueId(1);
    // i_slow has lower max_fence_epoch (5) on slow queue; i_fast has higher epoch (10) on fast queue.
    eng.stamp_use(
        i_slow,
        FenceToken {
            queue_id: q_slow,
            value: 5,
        },
    );
    eng.stamp_use(
        i_fast,
        FenceToken {
            queue_id: q_fast,
            value: 10,
        },
    );

    assert!(eng.retire_instance(i_slow));
    assert!(eng.retire_instance(i_fast));

    let hal = FakeProgress::new();
    // Neither queue finished: zero slots reclaimed.
    assert_eq!(eng.poll_reclaim(&hal, &mut ledger).reclaimed_slots, 0);
    // Fast queue reaches 10 while slow queue is still 0: i_fast MUST reclaim without HOL blocking.
    hal.advance(q_fast, 10);
    let r1 = eng.poll_reclaim(&hal, &mut ledger);
    assert_eq!(r1.reclaimed_slots, 1);
    assert_eq!(r1.still_pending, 1);
    // Slow queue reaches 5: i_slow now reclaims.
    hal.advance(q_slow, 5);
    let r2 = eng.poll_reclaim(&hal, &mut ledger);
    assert_eq!(r2.reclaimed_slots, 1);
    assert_eq!(r2.still_pending, 0);
    eng.allocator().verify_conservation().unwrap();
    ledger.verify_invariants().unwrap();
}

#[test]
fn stale_cqe_dropped_and_refinement_evicts_before_base() {
    let graph = strix_halo_128gb(ProvenanceTag::VendorSpec);
    let mut ledger = BudgetLedger::new(&graph, false).unwrap();
    let mut catalog = ObjectCatalog::new();
    let base_id = ObjectId(10);
    let ref_id = ObjectId(11);
    catalog
        .register(unit(
            10,
            ObjectKey::DenseProjection {
                layer: 0,
                proj_hash: 10,
                tp_rank: 0,
            },
            4096,
        ))
        .unwrap();
    let mut ref_unit = unit(
        11,
        ObjectKey::QuantPlane {
            base_obj: base_id,
            plane_idx: 1,
            bit_range: (0, 2),
        },
        4096,
    );
    ref_unit.refines = Some(RefinesDependency {
        base_obj: base_id,
        bit_range: (0, 2),
    });
    catalog.register(ref_unit).unwrap();

    let mut eng = ResidencyEngine::new(&graph);
    // Refinement cannot be leased without base resident.
    let _ref_only = eng
        .allocate_resident(
            ref_id,
            AllocDomainId(0),
            4096,
            4096,
            AllocationKind::Weight,
            false,
            &catalog,
            &mut ledger,
        )
        .unwrap();
    assert!(matches!(
        eng.acquire_lease(
            ref_id,
            AllocDomainId(0),
            AccessMode::ReadShared,
            &catalog,
            &graph
        ),
        Err(ResidencyError::MissingBasePlane { .. })
    ));

    // Allocate base, make it older/hotter than refinement, verify eviction chooses refinement FIRST.
    let _base_inst = eng
        .allocate_resident(
            base_id,
            AllocDomainId(0),
            4096,
            4096,
            AllocationKind::Weight,
            false,
            &catalog,
            &mut ledger,
        )
        .unwrap();
    let hal = FakeProgress::new();
    let freed = eng
        .evict_for_bytes(AllocDomainId(0), 4096, &hal, &mut ledger)
        .unwrap();
    assert_eq!(freed, 4096);
    assert!(eng.is_resident_in_accessible_domain(base_id, AllocDomainId(0), &graph));
    assert!(!eng.is_resident_in_accessible_domain(ref_id, AllocDomainId(0), &graph));

    // Async restore cancelled before CQE arrives -> stale CQE safely dropped and slot reclaimed.
    let restore_inst = eng
        .begin_async_restore(
            ref_id,
            AllocDomainId(0),
            4096,
            4096,
            AllocationKind::KvPrefix,
            &catalog,
            &mut ledger,
        )
        .unwrap();
    assert!(matches!(
        eng.acquire_lease(
            ref_id,
            AllocDomainId(0),
            AccessMode::ReadShared,
            &catalog,
            &graph
        ),
        Err(ResidencyError::StillRestoring(_))
    ));
    assert!(eng.cancel_generation(restore_inst));
    // Before CQE arrives, inflight_io_refs == 1 blocks reclamation.
    assert_eq!(eng.poll_reclaim(&hal, &mut ledger).reclaimed_slots, 0);
    let outcome = eng.on_io_completion(StorageIoCompletion {
        req_id: 7,
        inst: restore_inst,
        bytes: 4096,
        path_used: StoragePathKind::DirectIo,
        result: Ok(()),
    });
    assert_eq!(outcome, CompletionOutcome::StaleDropped(restore_inst));
    assert_eq!(eng.stats().stale_cqes_dropped, 1);
    assert_eq!(eng.poll_reclaim(&hal, &mut ledger).reclaimed_slots, 1);
}
