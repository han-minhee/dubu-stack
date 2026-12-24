use std::alloc::{GlobalAlloc, Layout, System};
use std::sync::Arc;
use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};

use dubu::tooling::hal::{HalError, HalProgress, Queue, QueueKind};
use dubu::tooling::ledger::BudgetLedger;
use dubu::tooling::objects::{
    FenceToken, LayoutEncoding, ObjectCatalog, ObjectId, ObjectKey, PlacementUnit, QueueId,
    Representation,
};
use dubu::tooling::plan::{
    DecodePolicy, MoeMissPolicy, ObjectiveWeights, PlacementPlanner, PrefillPolicy,
    compile_execution_template,
};
use dubu::tooling::residency::ResidencyEngine;
use dubu::tooling::sched::{DecodeStepInput, ExecutionScheduler};
use dubu::tooling::topo::{ProvenanceTag, rtx5090_ddr5, strix_halo_128gb};

struct CountingAlloc;

static TRACKING: AtomicBool = AtomicBool::new(false);
static ALLOC_COUNT: AtomicUsize = AtomicUsize::new(0);

// SAFETY: Delegates directly to `std::alloc::System` while incrementing atomic counter when enabled.
unsafe impl GlobalAlloc for CountingAlloc {
    unsafe fn alloc(&self, layout: Layout) -> *mut u8 {
        if TRACKING.load(Ordering::Relaxed) {
            ALLOC_COUNT.fetch_add(1, Ordering::Relaxed);
        }
        unsafe { System.alloc(layout) }
    }

    unsafe fn dealloc(&self, ptr: *mut u8, layout: Layout) {
        unsafe { System.dealloc(ptr, layout) }
    }
}

#[global_allocator]
static GLOBAL: CountingAlloc = CountingAlloc;

struct TestQueue {
    qid: QueueId,
    val: u64,
}

impl HalProgress for TestQueue {
    fn completed_fence(&self, _queue_id: QueueId) -> u64 {
        self.val
    }

    fn submitted_fence(&self, _queue_id: QueueId) -> u64 {
        self.val
    }
}

impl Queue for TestQueue {
    fn queue_id(&self) -> QueueId {
        self.qid
    }

    fn kind(&self) -> QueueKind {
        QueueKind::Compute
    }

    fn next_fence(&mut self) -> FenceToken {
        self.val += 1;
        FenceToken {
            queue_id: self.qid,
            value: self.val,
        }
    }

    fn record_host_barrier(&mut self) -> Result<FenceToken, HalError> {
        Ok(self.next_fence())
    }
}

fn build_scheduler(graph: &dubu::tooling::topo::ResourceGraph) -> ExecutionScheduler {
    let mut ledger = BudgetLedger::new(graph, false).unwrap();
    let mut catalog = ObjectCatalog::new();
    for i in 0..8u64 {
        catalog
            .register(PlacementUnit::new(
                ObjectId(i + 1),
                ObjectKey::MoeExpertPack {
                    layer: 0,
                    expert_id: i as u32,
                },
                Representation {
                    format_code: 1,
                    layout: LayoutEncoding::ExpertPackAligned,
                    byte_len: 1 << 20,
                    alignment_bytes: 4096,
                    compressed: false,
                },
            ))
            .unwrap();
    }
    let planner = PlacementPlanner::new(false);
    let init = planner
        .plan_initial_placement(graph, &mut ledger, &catalog, ObjectiveWeights::default())
        .unwrap();
    let hot: Vec<ObjectId> = (1..=4).map(ObjectId).collect();
    let tmpl = Arc::new(compile_execution_template(
        1,
        graph,
        &init,
        &hot,
        MoeMissPolicy {
            run_on_cpu_max_batch: 8,
            max_async_stage_inflight: 4,
            row_group_prefill: true,
        },
        PrefillPolicy::default(),
        DecodePolicy::default(),
        None,
        18.3,
    ));
    let residency = ResidencyEngine::new(graph);
    ExecutionScheduler::new(tmpl, residency, ledger, 8, 16)
}

#[test]
fn steady_state_decode_performs_zero_heap_allocations() {
    let uma_graph = strix_halo_128gb(ProvenanceTag::VendorSpec);
    let staged_graph = rtx5090_ddr5(false, ProvenanceTag::VendorSpec);

    for (label, graph) in [("uma_direct", &uma_graph), ("staged_hetero", &staged_graph)] {
        let mut sched = build_scheduler(graph);
        let mut q = TestQueue {
            qid: QueueId(0),
            val: 0,
        };
        let progress = TestQueue {
            qid: QueueId(0),
            val: 0,
        };
        let routed = [0u32, 1, 5, 6];

        // Warm 1 step.
        let _ = sched
            .step_decode(
                &DecodeStepInput {
                    seq_slot: 0,
                    kv_tail_offset: 64,
                    routed_experts: &routed,
                },
                &mut q,
                &progress,
            )
            .unwrap();

        ALLOC_COUNT.store(0, Ordering::SeqCst);
        TRACKING.store(true, Ordering::SeqCst);
        for step in 0..1000u64 {
            let _ = sched
                .step_decode(
                    &DecodeStepInput {
                        seq_slot: 0,
                        kv_tail_offset: step * 128,
                        routed_experts: &routed,
                    },
                    &mut q,
                    &progress,
                )
                .unwrap();
        }
        TRACKING.store(false, Ordering::SeqCst);
        let allocs = ALLOC_COUNT.load(Ordering::SeqCst);
        assert_eq!(
            allocs, 0,
            "{label}: expected 0 heap allocs during 1000 decode steps, got {allocs}"
        );
    }
}
