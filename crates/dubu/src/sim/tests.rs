use std::collections::HashMap;
use std::sync::Arc;

use crate::hal::{
    HalError, QueueKind, StorageIoBackend, StorageIoOp, SubgraphContract, TransportBackend,
};
use crate::ledger::BudgetLedger;
use crate::objects::{
    AccessMode, InstanceRef, LayoutEncoding, Lease, ObjectCatalog, ObjectId, QueueId,
};
use crate::plan::{
    DecodePolicy, MoeMissPolicy, ObjectiveWeights, PlacementPlanner, PrefillPolicy,
    compile_execution_template,
};
use crate::residency::ResidencyEngine;
use crate::sched::ExecutionScheduler;
use crate::topo::{AllocDomainId, ProvenanceTag, strix_halo_128gb};

use crate::sim::ablations::run_all_six_ablations;
use crate::sim::backend::{FaultInjectionConfig, SimNpuSlice, VirtualTopologyBackend};
use crate::sim::oracle::belady_min_oracle;

#[test]
fn deterministic_replay_matches_across_identical_seeds() {
    let r1 = run_all_six_ablations(20261223);
    let r2 = run_all_six_ablations(20261223);
    assert_eq!(r1, r2);
    assert_eq!(r1.results.len(), 6);
    assert!(r1.provenance.is_simulated());
    for res in &r1.results {
        assert!(res.passed, "ablation {} failed: {:?}", res.name, res);
        assert!(res.provenance.is_simulated());
    }
}

#[test]
fn dual_slice_npu_submit_preserves_start_start_wait_wait_order() {
    let prov = ProvenanceTag::Simulated {
        seed: 9,
        model_ver: 1,
    };
    let graph = strix_halo_128gb(prov.clone());
    let backend =
        VirtualTopologyBackend::new(graph.clone(), 9, FaultInjectionConfig::default()).unwrap();

    let key = SubgraphContract::compute_cache_key("torq_slice", (256, 4096, 4096), "r1");
    let contract = SubgraphContract {
        shape_buckets: vec![(256, 4096, 4096)],
        input_layout: LayoutEncoding::BlockedInt8Tile16x16,
        weight_layout: LayoutEncoding::NpuPackedTile,
        lram_scratch_bytes: 1 << 20,
        dma_staging_bytes: 1 << 20,
        compile_cache_key: key,
        expected_compile_ms: 100,
        parallel_slices: 2,
    };
    let s0 = SimNpuSlice {
        slice_idx: 0,
        contract: contract.clone(),
        backend: &backend,
    };
    let s1 = SimNpuSlice {
        slice_idx: 1,
        contract,
        backend: &backend,
    };

    let ledger = BudgetLedger::new(&graph, true).unwrap();
    let catalog = ObjectCatalog::new();
    let planner = PlacementPlanner::new(true);
    let mut plan_ledger = BudgetLedger::new(&graph, true).unwrap();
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
        18.3,
    ));
    let sched = ExecutionScheduler::new(tmpl, ResidencyEngine::new(&graph), ledger, 4, 8);
    let dummy_lease = Lease {
        inst: InstanceRef {
            id: 1,
            generation: 1,
        },
        domain: AllocDomainId(2),
        byte_offset: 0,
        len: 4096,
        access: AccessMode::ReadShared,
    };
    let mut q = backend.make_queue(QueueId(2), QueueKind::Npu);
    let tokens = sched
        .submit_parallel_npu_slices(
            &[&s0, &s1],
            &[dummy_lease],
            &[dummy_lease],
            &dummy_lease,
            &mut q,
        )
        .unwrap();
    assert_eq!(tokens.len(), 2);
    backend.record_slice_event(0, true, 5_000);
    backend.record_slice_event(1, true, 5_000);

    let trace = backend.slice_trace();
    assert_eq!(trace.len(), 4);
    assert!(!trace[0].is_wait && trace[0].slice_idx == 0);
    assert!(!trace[1].is_wait && trace[1].slice_idx == 1);
    assert!(trace[2].is_wait && trace[2].slice_idx == 0);
    assert!(trace[3].is_wait && trace[3].slice_idx == 1);
    assert!(trace[0].timestamp_ns < trace[1].timestamp_ns);
    assert!(trace[1].timestamp_ns < trace[2].timestamp_ns);
}

#[test]
fn fault_injection_handles_nic_drop_and_delayed_cqes() {
    let prov = ProvenanceTag::Simulated {
        seed: 77,
        model_ver: 1,
    };
    let graph = strix_halo_128gb(prov);
    let faults = FaultInjectionConfig {
        out_of_order_cqe_prob: 1.0,
        max_cqe_delay_us: 500,
        transient_io_error_prob: 0.0,
        cgroup_shrink_events: vec![(1000, AllocDomainId(0), 64 << 30)],
        nic_drop_events: vec![(0, 50_000)],
    };
    let backend = VirtualTopologyBackend::new(graph, 77, faults).unwrap();
    let _ = backend
        .submit(
            StorageIoOp::Read {
                offset: 0,
                len: 4096,
                dst_inst: InstanceRef {
                    id: 1,
                    generation: 1,
                },
            },
            true,
        )
        .unwrap();
    backend.advance_time_ns(600_000);
    let mut cqes = Vec::new();
    StorageIoBackend::poll_completions(&backend, &mut cqes);
    assert_eq!(cqes.len(), 1);
    assert!(cqes[0].result.is_ok());

    let lease = Lease {
        inst: InstanceRef {
            id: 2,
            generation: 1,
        },
        domain: AllocDomainId(0),
        byte_offset: 0,
        len: 4096,
        access: AccessMode::ReadShared,
    };
    backend.inject_nic_drop(10_000);
    assert!(matches!(
        backend.submit_send(&lease, &[0u8; 64]),
        Err(HalError::TransportDisconnected(_))
    ));
    backend.advance_time_ns(20_000);
    assert!(backend.submit_send(&lease, &[0u8; 64]).is_ok());

    // Quick oracle check on repeated working set.
    let sizes: HashMap<u64, u64> = [(1, 10), (2, 10), (3, 10)].into_iter().collect();
    let res = belady_min_oracle(&[1, 2, 1, 3, 1, 2], &sizes, 20);
    assert_eq!(res.compulsory_bytes, 30);
    assert_eq!(res.capacity_miss_bytes, 10);
    assert_eq!(res.hits, 2);
    let _ = ObjectId(0);
}
