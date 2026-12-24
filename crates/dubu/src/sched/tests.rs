use std::collections::BTreeMap;
use std::sync::{Arc, Mutex};

use crate::hal::{HalError, HalProgress, Queue, QueueKind, StorageIoCompletion, StoragePathKind};
use crate::ledger::{AllocationKind, BudgetLedger};
use crate::objects::{
    FenceToken, KvState, LayoutEncoding, ObjectCatalog, ObjectId, ObjectKey, PlacementUnit,
    QueueId, RecurrentCheckpointMeta, Representation,
};
use crate::plan::{
    DecodePolicy, MoeMissPolicy, ObjectiveWeights, PlacementPlanner, PrefillPolicy,
    compile_execution_template,
};
use crate::residency::{CompletionOutcome, ResidencyEngine};
use crate::topo::{AllocDomainId, ProvenanceTag, strix_halo_128gb};

use crate::sched::scheduler::{
    DecodeStepInput, ExecutionScheduler, group_prefill_tokens_by_expert,
};

struct MockHal {
    completed: Mutex<BTreeMap<QueueId, u64>>,
    submitted: u64,
    qid: QueueId,
}

impl MockHal {
    fn new(qid: QueueId) -> Self {
        Self {
            completed: Mutex::new(BTreeMap::new()),
            submitted: 0,
            qid,
        }
    }

    fn advance(&self, val: u64) {
        self.completed.lock().unwrap().insert(self.qid, val);
    }
}

impl HalProgress for MockHal {
    fn completed_fence(&self, queue_id: QueueId) -> u64 {
        self.completed
            .lock()
            .unwrap()
            .get(&queue_id)
            .copied()
            .unwrap_or(0)
    }

    fn submitted_fence(&self, _queue_id: QueueId) -> u64 {
        self.submitted
    }
}

impl Queue for MockHal {
    fn queue_id(&self) -> QueueId {
        self.qid
    }

    fn kind(&self) -> QueueKind {
        QueueKind::Compute
    }

    fn next_fence(&mut self) -> FenceToken {
        self.submitted += 1;
        FenceToken {
            queue_id: self.qid,
            value: self.submitted,
        }
    }

    fn record_host_barrier(&mut self) -> Result<FenceToken, HalError> {
        Ok(self.next_fence())
    }
}

#[test]
fn row_grouping_batches_prompt_tokens_by_expert() {
    let r0: &[u32] = &[1, 5];
    let r1: &[u32] = &[5, 2];
    let r2: &[u32] = &[1, 2];
    let groups = group_prefill_tokens_by_expert(&[r0, r1, r2]);
    assert_eq!(groups.len(), 3);
    assert_eq!(groups[0].expert_id, 1);
    assert_eq!(groups[0].token_indices, vec![0, 2]);
    assert_eq!(groups[1].expert_id, 2);
    assert_eq!(groups[1].token_indices, vec![1, 2]);
    assert_eq!(groups[2].expert_id, 5);
    assert_eq!(groups[2].token_indices, vec![0, 1]);
}

#[test]
fn fuzz_10k_speculative_rollbacks_and_stale_cqes_leave_zero_leaks() {
    let graph = strix_halo_128gb(ProvenanceTag::VendorSpec);
    let ledger = BudgetLedger::new(&graph, false).unwrap();
    let mut catalog = ObjectCatalog::new();
    catalog.register_checkpoint(RecurrentCheckpointMeta {
        seq_id: 1,
        epoch: 0,
        branch_id: 0,
        byte_len: 4096,
    });

    let planner = PlacementPlanner::new(false);
    let mut plan_ledger = BudgetLedger::new(&graph, false).unwrap();
    let init = planner
        .plan_initial_placement(
            &graph,
            &mut plan_ledger,
            &catalog,
            ObjectiveWeights::default(),
        )
        .unwrap();
    let tmpl = Arc::new(compile_execution_template(
        1,
        &graph,
        &init,
        &[],
        MoeMissPolicy {
            run_on_cpu_max_batch: 8,
            max_async_stage_inflight: 4,
            row_group_prefill: true,
        },
        PrefillPolicy::default(),
        DecodePolicy::default(),
        None,
        18.0,
    ));

    let residency = ResidencyEngine::new(&graph);
    let mut sched = ExecutionScheduler::new(tmpl, residency, ledger, 8, 16);
    let mut hal = MockHal::new(QueueId(0));

    let mut rng = 0xDEAD_BEEF_CAFE_BABEu64;
    let mut next_u64 = || {
        rng ^= rng << 13;
        rng ^= rng >> 7;
        rng ^= rng << 17;
        rng
    };

    let mut pending_stale = Vec::new();
    for step in 0..10_000u64 {
        let obj_id = ObjectId(100 + step);
        let branch_id = (step as u32 % 4) + 1;
        catalog
            .register(PlacementUnit::new(
                obj_id,
                ObjectKey::KvActiveTail {
                    seq_id: 1,
                    block_idx: step as u32,
                },
                Representation {
                    format_code: 1,
                    layout: LayoutEncoding::PagedKvRow,
                    byte_len: 4096,
                    alignment_bytes: 4096,
                    compressed: false,
                },
            ))
            .unwrap();
        catalog
            .set_kv_state(
                obj_id,
                KvState::Speculative {
                    parent_epoch: 0,
                    branch_id,
                },
            )
            .unwrap();
        assert!(!catalog.kv_state(obj_id).unwrap().can_spill_to_storage());

        let inst = sched
            .residency
            .begin_async_restore(
                obj_id,
                AllocDomainId(0),
                4096,
                4096,
                AllocationKind::KvActive,
                &catalog,
                &mut sched.ledger,
            )
            .unwrap();
        sched.track_speculative_instance(1, branch_id, inst);

        if next_u64() % 2 == 0 {
            let report = sched.rollback_speculative_branch(&mut catalog, 1, branch_id, 0);
            assert!(report.restored_checkpoint);
            assert_eq!(catalog.kv_state(obj_id), Some(KvState::Invalidated));
            pending_stale.push(inst);
        } else {
            let outcome = sched.residency.on_io_completion(StorageIoCompletion {
                req_id: step,
                inst,
                bytes: 4096,
                path_used: StoragePathKind::DirectIo,
                result: Ok(()),
            });
            assert_eq!(outcome, CompletionOutcome::BecameResident(inst));
            assert!(sched.residency.retire_instance(inst));
        }

        // Randomly deliver delayed stale CQEs out of order.
        if !pending_stale.is_empty() && next_u64() % 3 == 0 {
            let idx = (next_u64() as usize) % pending_stale.len();
            let stale = pending_stale.swap_remove(idx);
            let out = sched.residency.on_io_completion(StorageIoCompletion {
                req_id: 900_000 + step,
                inst: stale,
                bytes: 4096,
                path_used: StoragePathKind::DirectIo,
                result: Ok(()),
            });
            assert_eq!(out, CompletionOutcome::StaleDropped(stale));
        }

        let _ = sched
            .step_decode(
                &DecodeStepInput {
                    seq_slot: 0,
                    kv_tail_offset: step * 128,
                    routed_experts: &[0, 1],
                },
                &mut hal,
                &MockHal::new(QueueId(0)),
            )
            .unwrap();
    }

    for stale in pending_stale {
        let out = sched.residency.on_io_completion(StorageIoCompletion {
            req_id: 1_000_000,
            inst: stale,
            bytes: 4096,
            path_used: StoragePathKind::DirectIo,
            result: Ok(()),
        });
        assert_eq!(out, CompletionOutcome::StaleDropped(stale));
    }

    hal.advance(u64::MAX / 2);
    let _ = sched.residency.poll_reclaim(&hal, &mut sched.ledger);
    assert_eq!(sched.residency.retire_queue_len(), 0);
    assert_eq!(sched.residency.stats().live_instances, 0);
    sched.residency.allocator().verify_conservation().unwrap();
    sched.ledger.verify_invariants().unwrap();
}
