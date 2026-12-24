use std::collections::{BTreeMap, BTreeSet};

use crate::ledger::{
    AllocationKind, BudgetLedger, BudgetRejectReason, PhysicalAllocId, ReservationOp,
    ReservationTxn,
};
use crate::objects::{ObjectCatalog, ObjectId, ObjectKey};
use crate::topo::{AllocDomainId, ComputeKind, ComputeNodeId, ResourceGraph, TopoError};
use serde::{Deserialize, Serialize};
use thiserror::Error;

use crate::plan::cost::ObjectiveWeights;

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
        _weights: ObjectiveWeights,
    ) -> Result<InitialPlacementPlan, PlanError> {
        graph.validate(self.allow_simulated)?;
        if graph.alloc_domains.is_empty() || graph.compute_nodes.is_empty() {
            return Err(PlanError::NoEligibleDomain);
        }

        // Rank domains by volatile fastest accessible memory first, then storage fallbacks.
        let mut volatile_domains: Vec<(AllocDomainId, ComputeNodeId, f64)> = graph
            .mapping_aliases
            .iter()
            .filter_map(|alias| {
                let dom = graph.alloc_domain(alias.domain)?;
                let bg = graph.backing_group(dom.backing)?;
                if bg.kind.is_volatile() {
                    Some((
                        alias.domain,
                        alias.compute,
                        alias.effective_bw_bytes_per_sec,
                    ))
                } else {
                    None
                }
            })
            .collect();
        volatile_domains.sort_by(|a, b| {
            let a_gpu = matches!(
                graph.compute_node(a.1).map(|n| n.kind),
                Some(ComputeKind::DiscreteGpu | ComputeKind::IntegratedGpu)
            );
            let b_gpu = matches!(
                graph.compute_node(b.1).map(|n| n.kind),
                Some(ComputeKind::DiscreteGpu | ComputeKind::IntegratedGpu)
            );
            b_gpu
                .cmp(&a_gpu)
                .then_with(|| b.2.partial_cmp(&a.2).unwrap_or(std::cmp::Ordering::Equal))
        });

        let storage_domains: Vec<AllocDomainId> = graph
            .alloc_domains
            .iter()
            .filter(|d| {
                graph
                    .backing_group(d.backing)
                    .is_some_and(|b| b.kind.is_storage())
            })
            .map(|d| d.id)
            .collect();
        let default_cpu = graph
            .compute_nodes
            .iter()
            .find(|c| c.kind == ComputeKind::Cpu)
            .unwrap_or(&graph.compute_nodes[0])
            .id;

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
            for &(dom_id, compute_id, _) in &volatile_domains {
                let phys_id = PhysicalAllocId(phys_seq);
                if ledger
                    .try_reserve(
                        &ReservationTxn::new().push(ReservationOp::AllocatePhysical {
                            phys_id,
                            domain: dom_id,
                            bytes,
                            kind,
                        }),
                    )
                    .is_ok()
                {
                    phys_seq += 1;
                    placed_bases.insert(unit.id);
                    placed_domain.insert(unit.id, dom_id);
                    total_placed_bytes = total_placed_bytes.saturating_add(bytes);
                    decisions.push(ObjectPlacementDecision {
                        obj_id: unit.id,
                        domain: dom_id,
                        compute: compute_id,
                        byte_len: bytes,
                        requires_copy: false,
                    });
                    placed = true;
                    break;
                }
            }

            if !placed && unit.allow_storage_spill {
                for &s_dom in &storage_domains {
                    let phys_id = PhysicalAllocId(phys_seq);
                    if ledger
                        .try_reserve(
                            &ReservationTxn::new().push(ReservationOp::AllocatePhysical {
                                phys_id,
                                domain: s_dom,
                                bytes,
                                kind,
                            }),
                        )
                        .is_ok()
                    {
                        phys_seq += 1;
                        placed_bases.insert(unit.id);
                        placed_domain.insert(unit.id, s_dom);
                        total_placed_bytes = total_placed_bytes.saturating_add(bytes);
                        decisions.push(ObjectPlacementDecision {
                            obj_id: unit.id,
                            domain: s_dom,
                            compute: default_cpu,
                            byte_len: bytes,
                            requires_copy: !graph.is_single_backing_uma(),
                        });
                        placed = true;
                        break;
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
