use std::collections::{BTreeMap, BTreeSet};

use crate::ledger::{
    AllocationKind, BudgetLedger, BudgetRejectReason, PhysicalAllocId, ReservationOp,
    ReservationTxn,
};
use crate::objects::{ObjectCatalog, ObjectId, ObjectKey};
use crate::topo::{AllocDomainId, ComputeNodeId, ResourceGraph, TopoError};
use serde::{Deserialize, Serialize};
use thiserror::Error;

use crate::plan::cost::{
    ObjectiveWeights, RankedTierCandidate, TIER_REMOTE, TIER_STORAGE, TIER_VOLATILE,
    rank_domain_candidates,
};

#[derive(Debug, Error)]
pub enum PlanError {
    #[error("topology validation failed: {0}")]
    Topology(#[from] TopoError),
    #[error("budget admission failed: {0}")]
    Budget(#[from] BudgetRejectReason),
    #[error("no eligible compute node or allocation domain found for planning")]
    NoEligibleDomain,
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct ObjectPlacementDecision {
    pub obj_id: ObjectId,
    pub domain: AllocDomainId,
    pub compute: ComputeNodeId,
    pub byte_len: u64,
    pub requires_copy: bool,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct InitialPlacementPlan {
    pub decisions: Vec<ObjectPlacementDecision>,
    pub dropped_refinements: Vec<ObjectId>,
    pub unplaced_objects: Vec<ObjectId>,
    pub total_placed_bytes: u64,
}

#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct NpuThrottleDecision {
    pub allowed_npu_bw_bytes_per_sec: f64,
    pub predicted_decode_itl_ms: f64,
    pub throttled: bool,
}

/// Cold-path placement planner. NEVER invoked inside steady-state per-token decode.
pub struct PlacementPlanner {
    pub allow_simulated: bool,
}

impl Default for PlacementPlanner {
    fn default() -> Self {
        Self::new(false)
    }
}

impl PlacementPlanner {
    pub const fn new(allow_simulated: bool) -> Self {
        Self { allow_simulated }
    }

    /// Compute an initial epoch placement respecting deduplicated `BackingGroup` capacity,
    /// `AllocDomain` caps, asymmetrical fast-zone priority, and `Refines` base-first invariants.
    pub fn plan_initial_placement(
        &self,
        graph: &ResourceGraph,
        ledger: &mut BudgetLedger,
        catalog: &ObjectCatalog,
        weights: ObjectiveWeights,
    ) -> Result<InitialPlacementPlan, PlanError> {
        graph.validate(self.allow_simulated)?;
        if graph.alloc_domains.is_empty() || graph.compute_nodes.is_empty() {
            return Err(PlanError::NoEligibleDomain);
        }

        let ranked = rank_domain_candidates(graph, weights);
        let is_uma = graph.is_single_backing_uma();
        let volatile_tiers: Vec<&RankedTierCandidate> = ranked
            .iter()
            .filter(|c| c.tier_class == TIER_VOLATILE)
            .collect();
        let remote_tiers: Vec<&RankedTierCandidate> = ranked
            .iter()
            .filter(|c| c.tier_class == TIER_REMOTE)
            .collect();
        let storage_tiers: Vec<&RankedTierCandidate> = ranked
            .iter()
            .filter(|c| c.tier_class == TIER_STORAGE)
            .collect();

        // Place base/pinned/hot objects before dependent refinement planes.
        let mut units: Vec<_> = catalog.units().collect();
        units.sort_by(|a, b| {
            let a_ref = a.refines.is_some();
            let b_ref = b.refines.is_some();
            a_ref
                .cmp(&b_ref)
                .then_with(|| b.pinned.cmp(&a.pinned))
                .then_with(|| {
                    b.hotness
                        .partial_cmp(&a.hotness)
                        .unwrap_or(std::cmp::Ordering::Equal)
                })
                .then_with(|| a.id.cmp(&b.id))
        });

        let mut placed_bases: BTreeSet<ObjectId> = BTreeSet::new();
        let mut decisions = Vec::new();
        let mut dropped_refinements = Vec::new();
        let mut unplaced_objects = Vec::new();
        let mut total_placed_bytes = 0u64;
        let mut phys_seq = 1u64;
        let mut placed_domain: BTreeMap<ObjectId, AllocDomainId> = BTreeMap::new();

        for unit in units {
            if let Some(ref_dep) = unit.refines
                && !placed_bases.contains(&ref_dep.base_obj)
            {
                dropped_refinements.push(unit.id);
                continue;
            }
            let bytes = unit.primary_byte_len();
            let kind = match unit.key {
                ObjectKey::KvActiveTail { .. } => AllocationKind::KvActive,
                ObjectKey::KvPrefixBlock { .. } => AllocationKind::KvPrefix,
                ObjectKey::RecurrentCheckpoint { .. } => AllocationKind::RecurrentState,
                ObjectKey::EphemeralScratch { .. } => AllocationKind::Scratch,
                _ => AllocationKind::Weight,
            };

            let mut placed = false;
            for cand in &volatile_tiers {
                let phys_id = PhysicalAllocId(phys_seq);
                if ledger
                    .try_reserve(
                        &ReservationTxn::new().push(ReservationOp::AllocatePhysical {
                            phys_id,
                            domain: cand.domain,
                            bytes,
                            kind,
                        }),
                    )
                    .is_ok()
                {
                    phys_seq += 1;
                    placed_bases.insert(unit.id);
                    placed_domain.insert(unit.id, cand.domain);
                    total_placed_bytes = total_placed_bytes.saturating_add(bytes);
                    let requires_copy = if is_uma {
                        false
                    } else {
                        !cand.is_aliased
                    };
                    decisions.push(ObjectPlacementDecision {
                        obj_id: unit.id,
                        domain: cand.domain,
                        compute: cand.compute,
                        byte_len: bytes,
                        requires_copy,
                    });
                    placed = true;
                    break;
                }
            }

            if !placed && unit.allow_storage_spill {
                let spill_order: [&[&RankedTierCandidate]; 2] =
                    if matches!(unit.key, ObjectKey::KvPrefixBlock { .. }) {
                        // Local persistent storage holds prefix KV ahead of remote memory.
                        [&storage_tiers, &remote_tiers]
                    } else {
                        [&remote_tiers, &storage_tiers]
                    };

                'spill: for tier_slice in spill_order {
                    for cand in tier_slice {
                        let phys_id = PhysicalAllocId(phys_seq);
                        if ledger
                            .try_reserve(
                                &ReservationTxn::new().push(ReservationOp::AllocatePhysical {
                                    phys_id,
                                    domain: cand.domain,
                                    bytes,
                                    kind,
                                }),
                            )
                            .is_ok()
                        {
                            phys_seq += 1;
                            placed_bases.insert(unit.id);
                            placed_domain.insert(unit.id, cand.domain);
                            total_placed_bytes = total_placed_bytes.saturating_add(bytes);
                            decisions.push(ObjectPlacementDecision {
                                obj_id: unit.id,
                                domain: cand.domain,
                                compute: cand.compute,
                                byte_len: bytes,
                                requires_copy: !cand.is_aliased,
                            });
                            placed = true;
                            break 'spill;
                        }
                    }
                }
            }

            if !placed {
                if unit.refines.is_some() {
                    dropped_refinements.push(unit.id);
                } else {
                    unplaced_objects.push(unit.id);
                }
            }
        }

        let _ = placed_domain;
        Ok(InitialPlacementPlan {
            decisions,
            dropped_refinements,
            unplaced_objects,
            total_placed_bytes,
        })
    }

    /// Throttle concurrent NPU prefill memory-controller bandwidth so decode ITL stays within
    /// `decode_itl_p99_target_ms` on shared-controller UMA systems (e.g., Strix Halo 215 GB/s).
    pub fn plan_npu_prefill_throttle(
        &self,
        shared_controller_bw_bytes_per_sec: f64,
        decode_itl_base_ms: f64,
        decode_itl_p99_target_ms: f64,
        requested_npu_bw_bytes_per_sec: f64,
    ) -> NpuThrottleDecision {
        let total_bw = shared_controller_bw_bytes_per_sec.max(1.0);
        let base_ms = decode_itl_base_ms.max(0.001);
        let target_ms = decode_itl_p99_target_ms.max(base_ms);
        // ITL_stressed = ITL_base * total_bw / (total_bw - npu_bw) <= target_ms
        // => max_npu_bw = total_bw * (1 - base_ms / target_ms).
        let max_npu_bw = (total_bw * (1.0 - (base_ms / target_ms))).max(0.0);
        let req = requested_npu_bw_bytes_per_sec.max(0.0);
        let allowed = req.min(max_npu_bw);
        let rem_bw = (total_bw - allowed).max(1.0);
        let predicted_itl_ms = base_ms * (total_bw / rem_bw);
        NpuThrottleDecision {
            allowed_npu_bw_bytes_per_sec: allowed,
            predicted_decode_itl_ms: predicted_itl_ms,
            throttled: allowed + 1.0 < req,
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::objects::{LayoutEncoding, PlacementUnit, Representation};
    use crate::topo::{
        AllocDomain, BackingGroup, BackingGroupId, BackingKind, CoherenceMode, ComputeKind,
        ComputeNode, InlineContentionGroups, LinkEdge, LinkId, MappingAlias, ProvenanceTag,
        TransferMechanism,
    };

    const GIB: u64 = 1024 * 1024 * 1024;
    const GB_DEC: f64 = 1.0e9;

    fn unit_with_meta(
        id: u64,
        key: ObjectKey,
        byte_len: u64,
        pinned: bool,
        hotness: f64,
    ) -> PlacementUnit {
        let mut u = PlacementUnit::new(
            ObjectId(id),
            key,
            Representation {
                format_code: 1,
                layout: LayoutEncoding::RowMajor,
                byte_len,
                alignment_bytes: 4096,
                compressed: false,
            },
        );
        u.pinned = pinned;
        u.hotness = hotness;
        u
    }

    #[test]
    fn five_tier_future_host_ranks_and_places_across_all_tiers() {
        let hbm_bg = BackingGroupId(0);
        let cxl_bg = BackingGroupId(1);
        let custom_vol_bg = BackingGroupId(2);
        let nvme_bg = BackingGroupId(3);
        let remote_bg = BackingGroupId(4);

        let hbm_dom = AllocDomainId(0);
        let cxl_dom = AllocDomainId(1);
        let custom_vol_dom = AllocDomainId(2);
        let nvme_dom = AllocDomainId(3);
        let remote_dom = AllocDomainId(4);

        let accel = ComputeNodeId(0);
        let cpu = ComputeNodeId(1);
        let remote_worker = ComputeNodeId(2);

        let prov = ProvenanceTag::VendorSpec;
        let graph = ResourceGraph {
            backing_groups: vec![
                BackingGroup {
                    id: hbm_bg,
                    name: "hbm4_stack".to_owned(),
                    kind: BackingKind::Hbm,
                    physical_bytes: 20 * GIB,
                    os_reserved_bytes: 0,
                    endurance_budget_bytes_per_day: None,
                    allocatable_subregions: true,
                    fast_interleaved_bytes: None,
                    slow_tail_bytes: 0,
                    provenance: prov.clone(),
                },
                BackingGroup {
                    id: cxl_bg,
                    name: "cxl3_pool".to_owned(),
                    kind: BackingKind::CxlType3,
                    physical_bytes: 16 * GIB,
                    os_reserved_bytes: 0,
                    endurance_budget_bytes_per_day: None,
                    allocatable_subregions: true,
                    fast_interleaved_bytes: None,
                    slow_tail_bytes: 0,
                    provenance: prov.clone(),
                },
                BackingGroup {
                    id: custom_vol_bg,
                    name: "future_mram_pool".to_owned(),
                    kind: BackingKind::CustomVolatile,
                    physical_bytes: 16 * GIB,
                    os_reserved_bytes: 0,
                    endurance_budget_bytes_per_day: None,
                    allocatable_subregions: true,
                    fast_interleaved_bytes: None,
                    slow_tail_bytes: 0,
                    provenance: prov.clone(),
                },
                BackingGroup {
                    id: nvme_bg,
                    name: "nvme_gen6".to_owned(),
                    kind: BackingKind::Nvme,
                    physical_bytes: 200 * GIB,
                    os_reserved_bytes: 0,
                    endurance_budget_bytes_per_day: Some(1_000_000_000_000),
                    allocatable_subregions: true,
                    fast_interleaved_bytes: None,
                    slow_tail_bytes: 0,
                    provenance: prov.clone(),
                },
                BackingGroup {
                    id: remote_bg,
                    name: "remote_rdma_pool".to_owned(),
                    kind: BackingKind::Remote,
                    physical_bytes: 200 * GIB,
                    os_reserved_bytes: 0,
                    endurance_budget_bytes_per_day: None,
                    allocatable_subregions: true,
                    fast_interleaved_bytes: None,
                    slow_tail_bytes: 0,
                    provenance: prov.clone(),
                },
            ],
            alloc_domains: vec![
                AllocDomain {
                    id: hbm_dom,
                    name: "hbm4_vram".to_owned(),
                    backing: hbm_bg,
                    alignment_bytes: 256,
                    domain_cap_bytes: None,
                    pinned_dma_capable: true,
                    direct_io_capable: false,
                    supports_inline_bypass: false,
                    virtual_addr_space: 1,
                },
                AllocDomain {
                    id: cxl_dom,
                    name: "cxl3_dax".to_owned(),
                    backing: cxl_bg,
                    alignment_bytes: 4096,
                    domain_cap_bytes: None,
                    pinned_dma_capable: true,
                    direct_io_capable: false,
                    supports_inline_bypass: false,
                    virtual_addr_space: 2,
                },
                AllocDomain {
                    id: custom_vol_dom,
                    name: "mram_volatile".to_owned(),
                    backing: custom_vol_bg,
                    alignment_bytes: 4096,
                    domain_cap_bytes: None,
                    pinned_dma_capable: true,
                    direct_io_capable: false,
                    supports_inline_bypass: false,
                    virtual_addr_space: 3,
                },
                AllocDomain {
                    id: nvme_dom,
                    name: "nvme_direct".to_owned(),
                    backing: nvme_bg,
                    alignment_bytes: 4096,
                    domain_cap_bytes: None,
                    pinned_dma_capable: false,
                    direct_io_capable: true,
                    supports_inline_bypass: true,
                    virtual_addr_space: 4,
                },
                AllocDomain {
                    id: remote_dom,
                    name: "remote_peer".to_owned(),
                    backing: remote_bg,
                    alignment_bytes: 4096,
                    domain_cap_bytes: None,
                    pinned_dma_capable: false,
                    direct_io_capable: false,
                    supports_inline_bypass: false,
                    virtual_addr_space: 5,
                },
            ],
            compute_nodes: vec![
                ComputeNode {
                    id: accel,
                    name: "custom_xpu".to_owned(),
                    kind: ComputeKind::CustomAccelerator,
                    effective_tflops_fp16: 1500.0,
                    effective_tops_int8: 3000.0,
                    dispatch_overhead_us: 8.0,
                    max_power_watts: Some(600.0),
                    contention_groups: InlineContentionGroups::new(),
                    provenance: prov.clone(),
                },
                ComputeNode {
                    id: cpu,
                    name: "host_cpu".to_owned(),
                    kind: ComputeKind::Cpu,
                    effective_tflops_fp16: 20.0,
                    effective_tops_int8: 80.0,
                    dispatch_overhead_us: 4.0,
                    max_power_watts: Some(180.0),
                    contention_groups: InlineContentionGroups::new(),
                    provenance: prov.clone(),
                },
                ComputeNode {
                    id: remote_worker,
                    name: "remote_node".to_owned(),
                    kind: ComputeKind::RemoteWorker,
                    effective_tflops_fp16: 200.0,
                    effective_tops_int8: 400.0,
                    dispatch_overhead_us: 50.0,
                    max_power_watts: Some(300.0),
                    contention_groups: InlineContentionGroups::new(),
                    provenance: prov.clone(),
                },
            ],
            mapping_aliases: vec![MappingAlias {
                compute: accel,
                domain: hbm_dom,
                coherence: CoherenceMode::HardwareCoherent,
                effective_bw_bytes_per_sec: 8_000.0 * GB_DEC,
                fixed_latency_us: 0.3,
            }],
            links: vec![
                LinkEdge {
                    id: LinkId(0),
                    name: "cxl3_to_hbm".to_owned(),
                    src: cxl_dom,
                    dst: hbm_dom,
                    mechanism: TransferMechanism::Dma,
                    coherence: CoherenceMode::NoneExplicitCopyOnly,
                    eff_bw_bytes_per_sec: 128.0 * GB_DEC,
                    fixed_latency_us: 1.0,
                    min_efficient_bytes: 4096,
                    max_queue_depth: 64,
                    contention_groups: InlineContentionGroups::new(),
                    supports_multi_hop: true,
                    verified: true,
                    provenance: prov.clone(),
                },
                LinkEdge {
                    id: LinkId(1),
                    name: "mram_to_hbm".to_owned(),
                    src: custom_vol_dom,
                    dst: hbm_dom,
                    mechanism: TransferMechanism::Dma,
                    coherence: CoherenceMode::NoneExplicitCopyOnly,
                    eff_bw_bytes_per_sec: 64.0 * GB_DEC,
                    fixed_latency_us: 2.0,
                    min_efficient_bytes: 4096,
                    max_queue_depth: 64,
                    contention_groups: InlineContentionGroups::new(),
                    supports_multi_hop: true,
                    verified: true,
                    provenance: prov.clone(),
                },
                LinkEdge {
                    id: LinkId(2),
                    name: "nvme_to_hbm".to_owned(),
                    src: nvme_dom,
                    dst: hbm_dom,
                    mechanism: TransferMechanism::IoUringFixed,
                    coherence: CoherenceMode::NoneExplicitCopyOnly,
                    eff_bw_bytes_per_sec: 28.0 * GB_DEC,
                    fixed_latency_us: 15.0,
                    min_efficient_bytes: 4096,
                    max_queue_depth: 128,
                    contention_groups: InlineContentionGroups::new(),
                    supports_multi_hop: true,
                    verified: true,
                    provenance: prov.clone(),
                },
                LinkEdge {
                    id: LinkId(3),
                    name: "remote_to_hbm".to_owned(),
                    src: remote_dom,
                    dst: hbm_dom,
                    mechanism: TransferMechanism::Roce,
                    coherence: CoherenceMode::NoneExplicitCopyOnly,
                    eff_bw_bytes_per_sec: 50.0 * GB_DEC,
                    fixed_latency_us: 10.0,
                    min_efficient_bytes: 4096,
                    max_queue_depth: 64,
                    contention_groups: InlineContentionGroups::new(),
                    supports_multi_hop: true,
                    verified: true,
                    provenance: prov,
                },
            ],
            contention_groups: Vec::new(),
        };

        let mut ledger = BudgetLedger::new(&graph, false).unwrap();
        let mut catalog = ObjectCatalog::new();
        // Pinned base weight (10 GiB) -> HBM4 tier 0, zero copy.
        catalog
            .register(unit_with_meta(
                1,
                ObjectKey::DenseProjection {
                    layer: 0,
                    proj_hash: 1,
                    tp_rank: 0,
                },
                10 * GIB,
                true,
                10.0,
            ))
            .unwrap();
        // Hot expert (10 GiB) -> fills remaining HBM4 tier 0, zero copy.
        catalog
            .register(unit_with_meta(
                2,
                ObjectKey::MoeExpertPack {
                    layer: 0,
                    expert_id: 1,
                },
                10 * GIB,
                false,
                8.0,
            ))
            .unwrap();
        // Warm expert (16 GiB) -> spills to CXL3 volatile tier 1.
        catalog
            .register(unit_with_meta(
                3,
                ObjectKey::MoeExpertPack {
                    layer: 0,
                    expert_id: 2,
                },
                16 * GIB,
                false,
                5.0,
            ))
            .unwrap();
        // Cooler expert (16 GiB) -> spills to CustomVolatile tier 2.
        catalog
            .register(unit_with_meta(
                4,
                ObjectKey::MoeExpertPack {
                    layer: 0,
                    expert_id: 3,
                },
                16 * GIB,
                false,
                3.0,
            ))
            .unwrap();
        // Cold expert (16 GiB) -> spills to Remote tier (ahead of storage).
        catalog
            .register(unit_with_meta(
                5,
                ObjectKey::MoeExpertPack {
                    layer: 0,
                    expert_id: 4,
                },
                16 * GIB,
                false,
                1.0,
            ))
            .unwrap();
        // Prefix KV (8 GiB) -> spills to local NVMe storage (ahead of remote).
        catalog
            .register(unit_with_meta(
                6,
                ObjectKey::KvPrefixBlock {
                    prefix_hash: 42,
                    layer_group: 0,
                },
                8 * GIB,
                false,
                0.5,
            ))
            .unwrap();

        let planner = PlacementPlanner::new(false);
        let plan = planner
            .plan_initial_placement(&graph, &mut ledger, &catalog, ObjectiveWeights::default())
            .unwrap();
        assert!(plan.unplaced_objects.is_empty());
        assert!(plan.dropped_refinements.is_empty());

        let by_id: BTreeMap<ObjectId, &ObjectPlacementDecision> =
            plan.decisions.iter().map(|d| (d.obj_id, d)).collect();

        assert_eq!(by_id[&ObjectId(1)].domain, hbm_dom);
        assert_eq!(by_id[&ObjectId(1)].compute, accel);
        assert!(!by_id[&ObjectId(1)].requires_copy);
        assert_eq!(by_id[&ObjectId(2)].domain, hbm_dom);
        assert!(!by_id[&ObjectId(2)].requires_copy);
        assert_eq!(by_id[&ObjectId(3)].domain, cxl_dom);
        assert_eq!(by_id[&ObjectId(4)].domain, custom_vol_dom);
        assert_eq!(by_id[&ObjectId(5)].domain, remote_dom);
        assert_eq!(by_id[&ObjectId(5)].compute, remote_worker);
        assert_eq!(by_id[&ObjectId(6)].domain, nvme_dom);
        assert_eq!(by_id[&ObjectId(6)].compute, cpu);
    }

    #[test]
    fn storage_wear_weight_prefers_higher_endurance_and_skips_exhausted() {
        let fast_worn_bg = BackingGroupId(0);
        let durable_bg = BackingGroupId(1);
        let fast_worn_dom = AllocDomainId(0);
        let durable_dom = AllocDomainId(1);
        let cpu = ComputeNodeId(0);
        let prov = ProvenanceTag::VendorSpec;

        let graph = ResourceGraph {
            backing_groups: vec![
                BackingGroup {
                    id: fast_worn_bg,
                    name: "worn_nvme".to_owned(),
                    kind: BackingKind::Nvme,
                    physical_bytes: 100 * GIB,
                    os_reserved_bytes: 0,
                    endurance_budget_bytes_per_day: Some(0),
                    allocatable_subregions: true,
                    fast_interleaved_bytes: None,
                    slow_tail_bytes: 0,
                    provenance: prov.clone(),
                },
                BackingGroup {
                    id: durable_bg,
                    name: "durable_custom_storage".to_owned(),
                    kind: BackingKind::CustomStorage,
                    physical_bytes: 100 * GIB,
                    os_reserved_bytes: 0,
                    endurance_budget_bytes_per_day: Some(5_000_000_000_000),
                    allocatable_subregions: true,
                    fast_interleaved_bytes: None,
                    slow_tail_bytes: 0,
                    provenance: prov.clone(),
                },
            ],
            alloc_domains: vec![
                AllocDomain {
                    id: fast_worn_dom,
                    name: "worn_dom".to_owned(),
                    backing: fast_worn_bg,
                    alignment_bytes: 4096,
                    domain_cap_bytes: None,
                    pinned_dma_capable: false,
                    direct_io_capable: true,
                    supports_inline_bypass: false,
                    virtual_addr_space: 0,
                },
                AllocDomain {
                    id: durable_dom,
                    name: "durable_dom".to_owned(),
                    backing: durable_bg,
                    alignment_bytes: 4096,
                    domain_cap_bytes: None,
                    pinned_dma_capable: false,
                    direct_io_capable: true,
                    supports_inline_bypass: false,
                    virtual_addr_space: 1,
                },
            ],
            compute_nodes: vec![ComputeNode {
                id: cpu,
                name: "cpu".to_owned(),
                kind: ComputeKind::Cpu,
                effective_tflops_fp16: 2.0,
                effective_tops_int8: 8.0,
                dispatch_overhead_us: 5.0,
                max_power_watts: Some(120.0),
                contention_groups: InlineContentionGroups::new(),
                provenance: prov,
            }],
            mapping_aliases: Vec::new(),
            links: Vec::new(),
            contention_groups: Vec::new(),
        };

        let weights = ObjectiveWeights {
            alpha_time: 1.0,
            alpha_energy: 0.0,
            alpha_wear: 1.0,
            alpha_quality: 0.0,
        };
        let ranked = rank_domain_candidates(&graph, weights);
        assert_eq!(ranked.len(), 1);
        assert_eq!(ranked[0].domain, durable_dom);
    }
}
