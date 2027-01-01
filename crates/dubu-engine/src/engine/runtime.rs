//! Topology-aware runtime state integrating `ResourceGraph`, `BudgetLedger`,
//! `ObjectCatalog`, `ResidencyEngine`, and epoch-compiled `ExecutionTemplate`.

use std::sync::{Arc, Mutex};

use dubu_core::ledger::{BackingUsageSnapshot, BudgetLedger, DomainUsageSnapshot};
use dubu_core::objects::{
    LayoutEncoding, ObjectCatalog, ObjectId, ObjectKey, PlacementUnit, Representation,
};
use dubu_core::plan::{
    DecodePolicy, InitialPlacementPlan, MoeMissPolicy, NpuThrottleDecision, ObjectiveWeights,
    PlacementPlanner, PlanKind, PrefillPolicy, compile_execution_template,
};
use dubu_core::residency::{ResidencyEngine, ResidencyStats};
use dubu_core::sched::ExecutionScheduler;
use dubu_core::topo::{AllocDomainId, ComputeKind, ContentionKind, ResourceGraph};
use dubu_kernels::kernels::Device;
use dubu_models::models::TransformerModel;
use dubu_npu::npu::NpuSession;
use serde::{Deserialize, Serialize};

use crate::engine::{EngineError, Result};

/// Serializable observability snapshot of the engine's topology-aware runtime state.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct TopologyRuntimeSummary {
    pub is_single_backing_uma: bool,
    pub plan_kind: String,
    pub epoch_id: u64,
    pub spurious_uma_copy_bytes: u64,
    pub deduplicated_usable_volatile_bytes: u64,
    pub backing_groups: usize,
    pub alloc_domains: usize,
    pub contention_groups: usize,
    pub verified_links: usize,
    pub catalog_objects: usize,
    pub decode_kv_prefetch_enabled: bool,
    pub ledger_backings: Vec<BackingUsageSnapshot>,
    pub ledger_domains: Vec<DomainUsageSnapshot>,
    pub residency: ResidencyStats,
}

/// Live validated topology graph, dual-quota ledger, logical object catalog, and compiled
/// execution scheduler owned by an [`Engine`](crate::engine::Engine).
pub struct RuntimeTopologyState {
    pub graph: ResourceGraph,
    pub ledger: Arc<Mutex<BudgetLedger>>,
    pub gpu_domain: AllocDomainId,
    pub catalog: ObjectCatalog,
    pub scheduler: Mutex<ExecutionScheduler>,
}

impl RuntimeTopologyState {
    pub fn build(
        dev: &Device,
        model: &TransformerModel,
        kv_bytes: u64,
        scratch_bytes: u64,
        max_seqs: usize,
        effective_gpu_cap: Option<u64>,
        memory_tiers: &dubu_core::core::MemoryTiersConfig,
        ssd_offload: &dubu_core::core::SsdOffloadConfig,
    ) -> Result<Self> {
        let mut graph = dev.resource_graph();
        dubu_core::core::apply_memory_config_to_graph(&mut graph, memory_tiers, ssd_offload)
            .map_err(|e| {
                EngineError::Model(dubu_models::models::ModelError::Unsupported(format!(
                    "invalid [memory] topology config: {e}"
                )))
            })?;
        let gpu_domain = graph
            .mapping_aliases
            .iter()
            .find(|a| {
                graph.compute_node(a.compute).is_some_and(|n| {
                    matches!(
                        n.kind,
                        ComputeKind::DiscreteGpu | ComputeKind::IntegratedGpu
                    )
                })
            })
            .map(|a| a.domain)
            .or_else(|| graph.alloc_domains.first().map(|d| d.id))
            .unwrap_or(AllocDomainId(0));

        if let Some(d) = &model.dist {
            let _ = dubu_dist::dist::attach_cluster_peers_to_graph(
                &mut graph,
                d.rank(),
                d.comm.peer_capabilities(),
                d.comm.peer_links(),
                d.comm.transport_name(),
            );
        }

        graph.validate(false).map_err(|e| {
            EngineError::Model(dubu_models::models::ModelError::Unsupported(format!(
                "invalid runtime ResourceGraph: {e}"
            )))
        })?;

        let mut ledger = BudgetLedger::new(&graph, false).map_err(|e| {
            EngineError::Model(dubu_models::models::ModelError::Unsupported(format!(
                "failed to initialize BudgetLedger: {e}"
            )))
        })?;
        if let Some(cap) = effective_gpu_cap
            && let Some(dom) = graph.alloc_domain(gpu_domain)
            && let Some(bg) = graph.backing_group(dom.backing)
        {
            let bounded = cap.min(bg.usable_bytes());
            if dom.domain_cap_bytes.is_none_or(|cur| bounded < cur) {
                ledger.apply_dynamic_domain_cap(gpu_domain, bounded);
            }
        }

        let catalog = if let Some(manifest) = &model.weights.topology_manifest {
            if manifest.catalog.units().next().is_some() {
                manifest.catalog.clone()
            } else {
                build_summary_catalog(model.weights.total_gpu_bytes, kv_bytes, scratch_bytes)
            }
        } else {
            build_summary_catalog(model.weights.total_gpu_bytes, kv_bytes, scratch_bytes)
        };

        let placement = PlacementPlanner::new(false)
            .plan_initial_placement(&graph, &mut ledger, &catalog, ObjectiveWeights::default())
            .unwrap_or(InitialPlacementPlan {
                decisions: Vec::new(),
                dropped_refinements: Vec::new(),
                unplaced_objects: Vec::new(),
                total_placed_bytes: 0,
            });

        let template = compile_execution_template(
            1,
            &graph,
            &placement,
            &[],
            MoeMissPolicy {
                run_on_cpu_max_batch: 1,
                max_async_stage_inflight: 2,
                row_group_prefill: true,
            },
            PrefillPolicy::default(),
            DecodePolicy::default(),
            None,
            0.0,
        );
        debug_assert_eq!(template.spurious_uma_copy_bytes, 0);

        let residency = ResidencyEngine::new(&graph);
        let sched_ledger = BudgetLedger::new(&graph, false).map_err(|e| {
            EngineError::Model(dubu_models::models::ModelError::Unsupported(format!(
                "failed to initialize scheduler BudgetLedger: {e}"
            )))
        })?;
        let scheduler = ExecutionScheduler::new(
            Arc::new(template),
            residency,
            sched_ledger,
            max_seqs.max(1),
            model.config.n_experts.clamp(1, 32),
        );

        Ok(Self {
            graph,
            ledger: Arc::new(Mutex::new(ledger)),
            gpu_domain,
            catalog,
            scheduler: Mutex::new(scheduler),
        })
    }

    pub fn summary(&self) -> TopologyRuntimeSummary {
        let (plan_kind, epoch_id, spurious_uma_copy_bytes, decode_kv_prefetch_enabled, residency) = {
            let sched = self
                .scheduler
                .lock()
                .unwrap_or_else(std::sync::PoisonError::into_inner);
            let kind = match sched.template.plan_kind {
                PlanKind::UmaDirect(_) => "uma_direct",
                PlanKind::StagedHetero(_) => "staged_hetero",
            }
            .to_owned();
            (
                kind,
                sched.active_epoch(),
                sched.template.spurious_uma_copy_bytes,
                sched.template.decode_policy.kv_prefetch_enabled,
                sched.residency.stats(),
            )
        };

        let (ledger_backings, ledger_domains) = {
            let guard = self
                .ledger
                .lock()
                .unwrap_or_else(std::sync::PoisonError::into_inner);
            let backings = self
                .graph
                .backing_groups
                .iter()
                .filter_map(|bg| guard.backing_snapshot(bg.id))
                .collect();
            let domains = self
                .graph
                .alloc_domains
                .iter()
                .filter_map(|d| guard.domain_snapshot(d.id))
                .collect();
            (backings, domains)
        };

        TopologyRuntimeSummary {
            is_single_backing_uma: self.graph.is_single_backing_uma(),
            plan_kind,
            epoch_id,
            spurious_uma_copy_bytes,
            deduplicated_usable_volatile_bytes: self.graph.deduplicated_usable_volatile_bytes(),
            backing_groups: self.graph.backing_groups.len(),
            alloc_domains: self.graph.alloc_domains.len(),
            contention_groups: self.graph.contention_groups.len(),
            verified_links: self.graph.links.iter().filter(|l| l.verified).count(),
            catalog_objects: self.catalog.units().count(),
            decode_kv_prefetch_enabled,
            ledger_backings,
            ledger_domains,
            residency,
        }
    }

    /// Re-evaluate NPU prefill throttling against the host memory controller `ContentionGroup`.
    pub fn refresh_npu_contention_throttle(
        &self,
        npu: &NpuSession,
        decode_itl_base_ms: f64,
        decode_itl_p99_target_ms: f64,
        requested_npu_bw_bytes_per_sec: f64,
    ) -> NpuThrottleDecision {
        let ctrl_bw = self
            .graph
            .contention_groups
            .iter()
            .find(|cg| cg.kind == ContentionKind::MemController)
            .map_or(100.0e9, |cg| cg.agg_bw_bytes_per_sec);
        npu.update_contention_throttle(
            ctrl_bw,
            decode_itl_base_ms,
            decode_itl_p99_target_ms,
            requested_npu_bw_bytes_per_sec,
        )
    }

    pub fn verify_ledger_invariants(&self) -> std::result::Result<(), String> {
        let guard = self
            .ledger
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        guard.verify_invariants()
    }
}

fn build_summary_catalog(
    gpu_weights_bytes: u64,
    kv_bytes: u64,
    scratch_bytes: u64,
) -> ObjectCatalog {
    let mut catalog = ObjectCatalog::new();
    let mut weights_unit = PlacementUnit::new(
        ObjectId(1),
        ObjectKey::DenseProjection {
            layer: 0,
            proj_hash: 0,
            tp_rank: 0,
        },
        Representation {
            format_code: 0,
            layout: LayoutEncoding::RowQuadSoA,
            byte_len: gpu_weights_bytes,
            alignment_bytes: 4096,
            compressed: false,
        },
    );
    weights_unit.pinned = true;
    weights_unit.allow_storage_spill = false;
    let _ = catalog.register(weights_unit);

    let kv_unit = PlacementUnit::new(
        ObjectId(2),
        ObjectKey::KvActiveTail {
            seq_id: 0,
            block_idx: 0,
        },
        Representation {
            format_code: 0,
            layout: LayoutEncoding::PagedKvRow,
            byte_len: kv_bytes,
            alignment_bytes: 4096,
            compressed: false,
        },
    );
    let _ = catalog.register(kv_unit);

    let scratch_unit = PlacementUnit::new(
        ObjectId(3),
        ObjectKey::EphemeralScratch {
            arena_id: 0,
            slot: 0,
        },
        Representation {
            format_code: 0,
            layout: LayoutEncoding::OpaqueBlob,
            byte_len: scratch_bytes,
            alignment_bytes: 4096,
            compressed: false,
        },
    );
    let _ = catalog.register(scratch_unit);
    catalog
}
