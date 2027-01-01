use crate::topo::{AllocDomainId, BackingGroupId, ProvenanceTag, strix_halo_128gb};

use crate::ledger::admission::{HostMemorySnapshot, ThermalLimits, evaluate_host_admission};
use crate::ledger::budget::{
    AllocationKind, BudgetLedger, BudgetRejectReason, PhysicalAllocId, ReservationOp,
    ReservationTxn,
};
use crate::ledger::cgroup::{CgroupMemorySample, MemoryPressureLevel, PageCacheBudgetController};

const GIB: u64 = 1024 * 1024 * 1024;

#[test]
fn alias_dedup_charges_domain_cap_without_double_counting_backing() {
    let graph = strix_halo_128gb(ProvenanceTag::VendorSpec);
    let mut ledger = BudgetLedger::new(&graph, false).expect("physical ledger");
    let host_ram = AllocDomainId(0);
    let igpu_gtt = AllocDomainId(1);
    let uma_bg = BackingGroupId(0);

    let p1 = PhysicalAllocId(1);
    let receipt = ledger
        .try_reserve(
            &ReservationTxn::new()
                .push(ReservationOp::AllocatePhysical {
                    phys_id: p1,
                    domain: host_ram,
                    bytes: 60 * GIB,
                    kind: AllocationKind::Weight,
                })
                .push(ReservationOp::AttachAlias {
                    phys_id: p1,
                    domain: igpu_gtt,
                }),
        )
        .expect("60 GiB aliased across host_ram and igpu_gtt must fit 116 GiB UMA");

    assert_eq!(
        ledger.backing_snapshot(uma_bg).unwrap().total_used_bytes,
        60 * GIB
    );
    assert_eq!(
        ledger.domain_snapshot(igpu_gtt).unwrap().total_used_bytes,
        60 * GIB
    );
    ledger.verify_invariants().expect("invariants hold");

    // 40 GiB more in igpu_gtt would exceed 96 GiB VGM cap even though backing has 56 GiB free.
    let err = ledger
        .try_reserve(
            &ReservationTxn::new().push(ReservationOp::AllocatePhysical {
                phys_id: PhysicalAllocId(2),
                domain: igpu_gtt,
                bytes: 40 * GIB,
                kind: AllocationKind::Weight,
            }),
        )
        .expect_err("must enforce 96 GiB domain cap");
    assert!(matches!(err, BudgetRejectReason::DomainCapExhausted { .. }));

    ledger.release(receipt);
    assert_eq!(ledger.backing_snapshot(uma_bg).unwrap().total_used_bytes, 0);
    ledger.verify_invariants().expect("clean after release");
}

#[test]
fn atomic_txn_rolls_back_on_partial_failure() {
    let graph = strix_halo_128gb(ProvenanceTag::VendorSpec);
    let mut ledger = BudgetLedger::new(&graph, false).unwrap();
    let host_ram = AllocDomainId(0);
    let uma_bg = BackingGroupId(0);

    let err = ledger
        .try_reserve(
            &ReservationTxn::new()
                .push(ReservationOp::AllocatePhysical {
                    phys_id: PhysicalAllocId(10),
                    domain: host_ram,
                    bytes: 80 * GIB,
                    kind: AllocationKind::Weight,
                })
                .push(ReservationOp::ReserveScratch {
                    domain: host_ram,
                    bytes: 50 * GIB,
                }),
        )
        .expect_err("130 GiB exceeds 116 GiB usable backing");
    assert!(matches!(err, BudgetRejectReason::BackingExhausted { .. }));
    assert_eq!(ledger.backing_snapshot(uma_bg).unwrap().total_used_bytes, 0);
    ledger.verify_invariants().unwrap();
}

#[test]
fn simulated_graph_rejected_in_physical_ledger() {
    let sim_graph = strix_halo_128gb(ProvenanceTag::Simulated {
        seed: 7,
        model_ver: 1,
    });
    assert!(matches!(
        BudgetLedger::new(&sim_graph, false),
        Err(BudgetRejectReason::SimulatedGraphForbidden)
    ));
    BudgetLedger::new(&sim_graph, true).expect("allowed in simulation mode");
}

#[test]
fn endurance_budget_suppresses_opportunistic_kv_writes() {
    let graph = strix_halo_128gb(ProvenanceTag::VendorSpec);
    let mut ledger = BudgetLedger::new(&graph, false).unwrap();
    let nvme_bg = BackingGroupId(1);
    assert!(ledger.allows_opportunistic_kv_write(nvme_bg, 250_000_000_000));
    ledger.record_storage_write(nvme_bg, 250_000_000_000);
    assert!(!ledger.allows_opportunistic_kv_write(nvme_bg, 60_000_000_000));
    ledger.reset_daily_endurance();
    assert!(ledger.allows_opportunistic_kv_write(nvme_bg, 60_000_000_000));
}

#[test]
fn cgroup_page_cache_controller_applies_1s_sampling_and_hysteresis() {
    let mut ctrl = PageCacheBudgetController::new(1000, 0.85, 0.70);
    let s1 = CgroupMemorySample {
        current_bytes: 90 * GIB,
        high_bytes: Some(100 * GIB),
        max_bytes: Some(100 * GIB),
        file_bytes: 20 * GIB,
        active_file_bytes: 10 * GIB,
        inactive_file_bytes: 10 * GIB,
        sampled_at_ms: 1000,
    };
    let a1 = ctrl.ingest_sample(s1);
    assert_eq!(a1.pressure_level, MemoryPressureLevel::High);
    assert!(a1.direct_bypass_fraction > 0.8);

    // Sample within 1 s window must hold prior advice.
    let s_early = CgroupMemorySample {
        current_bytes: 40 * GIB,
        sampled_at_ms: 1500,
        ..s1
    };
    assert_eq!(
        ctrl.ingest_sample(s_early).pressure_level,
        MemoryPressureLevel::High
    );

    // At 75% (> low_watermark 70%), hysteresis keeps High instead of oscillating.
    let s_hyst = CgroupMemorySample {
        current_bytes: 75 * GIB,
        sampled_at_ms: 2100,
        ..s1
    };
    assert_eq!(
        ctrl.ingest_sample(s_hyst).pressure_level,
        MemoryPressureLevel::High
    );

    // Dropping below 70% clears High pressure.
    let s_low = CgroupMemorySample {
        current_bytes: 60 * GIB,
        sampled_at_ms: 3200,
        ..s1
    };
    assert_eq!(
        ctrl.ingest_sample(s_low).pressure_level,
        MemoryPressureLevel::Low
    );
}

#[test]
fn duplicate_physical_alloc_preserves_canonical_bytes_and_rejects_cross_backing() {
    let graph = strix_halo_128gb(ProvenanceTag::VendorSpec);
    let mut ledger = BudgetLedger::new(&graph, false).unwrap();
    let host_ram = AllocDomainId(0);
    let igpu_gtt = AllocDomainId(1);
    let nvme_kv = AllocDomainId(3);
    let uma_bg = BackingGroupId(0);
    let phys = PhysicalAllocId(99);

    let receipt = ledger
        .try_reserve(
            &ReservationTxn::new().push(ReservationOp::AllocatePhysical {
                phys_id: phys,
                domain: host_ram,
                bytes: 4096,
                kind: AllocationKind::Weight,
            }),
        )
        .unwrap();
    let alias_receipt = ledger
        .try_reserve(
            &ReservationTxn::new().push(ReservationOp::AllocatePhysical {
                phys_id: phys,
                domain: igpu_gtt,
                bytes: 8192,
                kind: AllocationKind::Weight,
            }),
        )
        .unwrap();
    assert_eq!(
        ledger.backing_snapshot(uma_bg).unwrap().total_used_bytes,
        4096
    );
    assert_eq!(
        ledger.domain_snapshot(igpu_gtt).unwrap().total_used_bytes,
        4096
    );
    ledger.verify_invariants().unwrap();

    let err = ledger
        .try_reserve(
            &ReservationTxn::new().push(ReservationOp::AllocatePhysical {
                phys_id: phys,
                domain: nvme_kv,
                bytes: 4096,
                kind: AllocationKind::Weight,
            }),
        )
        .unwrap_err();
    assert!(matches!(
        err,
        BudgetRejectReason::MismatchedAliasBacking { .. }
    ));

    ledger.release(alias_receipt);
    assert_eq!(
        ledger.backing_snapshot(uma_bg).unwrap().total_used_bytes,
        4096
    );
    ledger.release(receipt);
    assert_eq!(ledger.backing_snapshot(uma_bg).unwrap().total_used_bytes, 0);
    ledger.verify_invariants().unwrap();
}

#[test]
fn zero_byte_same_txn_cross_backing_alias_is_rejected() {
    let graph = strix_halo_128gb(ProvenanceTag::VendorSpec);
    let mut ledger = BudgetLedger::new(&graph, false).unwrap();
    let host_ram = AllocDomainId(0);
    let nvme_kv = AllocDomainId(3);
    let phys = PhysicalAllocId(99);
    let err = ledger
        .try_reserve(
            &ReservationTxn::new()
                .push(ReservationOp::AllocatePhysical {
                    phys_id: phys,
                    domain: host_ram,
                    bytes: 0,
                    kind: AllocationKind::Weight,
                })
                .push(ReservationOp::AllocatePhysical {
                    phys_id: phys,
                    domain: nvme_kv,
                    bytes: 0,
                    kind: AllocationKind::Weight,
                }),
        )
        .unwrap_err();
    assert!(matches!(
        err,
        BudgetRejectReason::MismatchedAliasBacking { .. }
    ));
}

#[test]
fn scratch_projection_overflow_is_reported_as_arithmetic_overflow() {
    let graph = strix_halo_128gb(ProvenanceTag::VendorSpec);
    let mut ledger = BudgetLedger::new(&graph, false).unwrap();
    let host_ram = AllocDomainId(0);
    ledger
        .try_reserve(&ReservationTxn::new().push(ReservationOp::ReserveScratch {
            domain: host_ram,
            bytes: 1,
        }))
        .unwrap();
    let err = ledger
        .try_reserve(&ReservationTxn::new().push(ReservationOp::ReserveScratch {
            domain: host_ram,
            bytes: u64::MAX,
        }))
        .unwrap_err();
    assert!(matches!(err, BudgetRejectReason::ArithmeticOverflow));
}

#[test]
fn host_admission_checks_thermal_and_domain_cap() {
    let snap = HostMemorySnapshot {
        backing_usable_bytes: 116 * GIB,
        backing_available_bytes: 40 * GIB,
        domain_cap_bytes: Some(96 * GIB),
        domain_used_bytes: 90 * GIB,
        junction_temp_c: Some(80.0),
    };
    let limits = ThermalLimits {
        reserve_bytes: 12 * GIB,
        max_junction_c: 95.0,
    };
    assert!(matches!(
        evaluate_host_admission(&snap, &limits, 8 * GIB),
        crate::ledger::admission::AdmissionDecision::Denied {
            code: "domain_cap_exceeded",
            ..
        }
    ));
    let hot = HostMemorySnapshot {
        junction_temp_c: Some(96.0),
        ..snap
    };
    assert!(matches!(
        evaluate_host_admission(&hot, &limits, GIB),
        crate::ledger::admission::AdmissionDecision::Denied {
            code: "thermal_throttled",
            ..
        }
    ));
}

#[test]
fn duplicate_attach_alias_same_domain_tracks_each_release() {
    let graph = strix_halo_128gb(ProvenanceTag::VendorSpec);
    let mut ledger = BudgetLedger::new(&graph, false).unwrap();
    let host_ram = AllocDomainId(0);
    let igpu_gtt = AllocDomainId(1);
    let uma_bg = BackingGroupId(0);
    let phys = PhysicalAllocId(77);
    let alloc = ledger
        .try_reserve(
            &ReservationTxn::new().push(ReservationOp::AllocatePhysical {
                phys_id: phys,
                domain: host_ram,
                bytes: 4096,
                kind: AllocationKind::Weight,
            }),
        )
        .unwrap();
    let a1 = ledger
        .try_reserve(&ReservationTxn::new().push(ReservationOp::AttachAlias {
            phys_id: phys,
            domain: igpu_gtt,
        }))
        .unwrap();
    let a2 = ledger
        .try_reserve(&ReservationTxn::new().push(ReservationOp::AttachAlias {
            phys_id: phys,
            domain: igpu_gtt,
        }))
        .unwrap();
    assert_eq!(
        ledger.backing_snapshot(uma_bg).unwrap().total_used_bytes,
        4096
    );
    assert_eq!(
        ledger.domain_snapshot(igpu_gtt).unwrap().total_used_bytes,
        4096
    );
    ledger.verify_invariants().unwrap();

    ledger.release(a1.clone());
    assert_eq!(
        ledger.backing_snapshot(uma_bg).unwrap().total_used_bytes,
        4096
    );
    assert_eq!(
        ledger.domain_snapshot(igpu_gtt).unwrap().total_used_bytes,
        4096
    );
    ledger.release(a1.clone());
    ledger.verify_invariants().unwrap();

    ledger.release(a2);
    assert_eq!(
        ledger.backing_snapshot(uma_bg).unwrap().total_used_bytes,
        4096
    );
    assert_eq!(
        ledger.domain_snapshot(igpu_gtt).unwrap().total_used_bytes,
        0
    );
    ledger.verify_invariants().unwrap();

    ledger.release(alloc);
    assert_eq!(ledger.backing_snapshot(uma_bg).unwrap().total_used_bytes, 0);
    assert_eq!(
        ledger.domain_snapshot(host_ram).unwrap().total_used_bytes,
        0
    );
    ledger.verify_invariants().unwrap();
}

#[test]
fn reservation_receipt_replay_is_idempotent_and_preserves_other_charges() {
    let graph = strix_halo_128gb(ProvenanceTag::VendorSpec);
    let mut ledger = BudgetLedger::new(&graph, false).unwrap();
    let host_ram = AllocDomainId(0);
    let uma_bg = BackingGroupId(0);
    let a = ledger
        .try_reserve(&ReservationTxn::new().push(ReservationOp::ReserveScratch {
            domain: host_ram,
            bytes: 4 * GIB,
        }))
        .unwrap();
    let b = ledger
        .try_reserve(
            &ReservationTxn::new()
                .push(ReservationOp::ReserveScratch {
                    domain: host_ram,
                    bytes: 6 * GIB,
                })
                .push(ReservationOp::ReserveStaging {
                    domain: host_ram,
                    bytes: 2 * GIB,
                }),
        )
        .unwrap();
    assert_eq!(
        ledger.domain_snapshot(host_ram).unwrap().scratch_bytes,
        10 * GIB
    );
    assert_eq!(
        ledger.domain_snapshot(host_ram).unwrap().staging_bytes,
        2 * GIB
    );
    assert_eq!(
        ledger.backing_snapshot(uma_bg).unwrap().scratch_bytes,
        10 * GIB
    );
    ledger.verify_invariants().unwrap();

    ledger.release(a.clone());
    assert_eq!(
        ledger.domain_snapshot(host_ram).unwrap().scratch_bytes,
        6 * GIB
    );
    ledger.verify_invariants().unwrap();

    ledger.release(a.clone());
    ledger.release(a);
    assert_eq!(
        ledger.domain_snapshot(host_ram).unwrap().scratch_bytes,
        6 * GIB
    );
    assert_eq!(
        ledger.domain_snapshot(host_ram).unwrap().staging_bytes,
        2 * GIB
    );
    ledger.verify_invariants().unwrap();

    ledger.release(b);
    assert_eq!(ledger.domain_snapshot(host_ram).unwrap().scratch_bytes, 0);
    assert_eq!(ledger.domain_snapshot(host_ram).unwrap().staging_bytes, 0);
    ledger.verify_invariants().unwrap();
}

#[test]
fn host_admission_rejects_non_finite_junction_temperature() {
    let base = HostMemorySnapshot {
        backing_usable_bytes: 116 * GIB,
        backing_available_bytes: 40 * GIB,
        domain_cap_bytes: None,
        domain_used_bytes: 0,
        junction_temp_c: Some(80.0),
    };
    let limits = ThermalLimits {
        reserve_bytes: 12 * GIB,
        max_junction_c: 95.0,
    };
    let nan_temp = HostMemorySnapshot {
        junction_temp_c: Some(f32::NAN),
        ..base.clone()
    };
    assert!(matches!(
        evaluate_host_admission(&nan_temp, &limits, GIB),
        crate::ledger::admission::AdmissionDecision::Denied {
            code: "thermal_throttled",
            ..
        }
    ));
    let inf_temp = HostMemorySnapshot {
        junction_temp_c: Some(f32::INFINITY),
        ..base.clone()
    };
    assert!(matches!(
        evaluate_host_admission(&inf_temp, &limits, GIB),
        crate::ledger::admission::AdmissionDecision::Denied {
            code: "thermal_throttled",
            ..
        }
    ));
    let nan_limit = ThermalLimits {
        max_junction_c: f32::NAN,
        ..limits
    };
    assert!(matches!(
        evaluate_host_admission(&base, &nan_limit, GIB),
        crate::ledger::admission::AdmissionDecision::Denied {
            code: "thermal_throttled",
            ..
        }
    ));
    assert!(matches!(
        evaluate_host_admission(&base, &limits, GIB),
        crate::ledger::admission::AdmissionDecision::Admitted { .. }
    ));
}

#[test]
fn cgroup_controller_sanitizes_non_finite_watermarks() {
    let mut ctrl = PageCacheBudgetController::new(1000, f64::NAN, f64::NAN);
    let sample = CgroupMemorySample {
        current_bytes: 90 * GIB,
        high_bytes: Some(100 * GIB),
        max_bytes: Some(100 * GIB),
        file_bytes: 20 * GIB,
        active_file_bytes: 10 * GIB,
        inactive_file_bytes: 10 * GIB,
        sampled_at_ms: 1000,
    };
    assert_eq!(
        ctrl.ingest_sample(sample).pressure_level,
        MemoryPressureLevel::High
    );

    let mut ctrl = PageCacheBudgetController::new(1000, 0.85, f64::NAN);
    let sample = CgroupMemorySample {
        current_bytes: 80 * GIB,
        sampled_at_ms: 1000,
        ..sample
    };
    let advice = ctrl.ingest_sample(sample);
    assert_eq!(advice.pressure_level, MemoryPressureLevel::Moderate);
    assert!((advice.direct_bypass_fraction - 0.40).abs() < 1e-6);
}
