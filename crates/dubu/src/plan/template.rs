use crate::objects::ObjectId;
use crate::topo::{AllocDomainId, ComputeNodeId, ResourceGraph};
use serde::{Deserialize, Serialize};

use crate::plan::solver::InitialPlacementPlan;

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub struct SlotBinding {
    pub slot_id: u32,
    pub obj_id: ObjectId,
    pub domain: AllocDomainId,
    pub byte_offset: u64,
    pub len: u64,
    pub compute: ComputeNodeId,
    pub requires_copy: bool,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub struct MoeMissPolicy {
    pub run_on_cpu_max_batch: u32,
    pub max_async_stage_inflight: u16,
    pub row_group_prefill: bool,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub struct PrefillPolicy {
    pub npu_prefill_min_tokens: u32,
    pub row_group_experts: bool,
    pub prefer_direct_kv_write: bool,
}

impl Default for PrefillPolicy {
    fn default() -> Self {
        Self {
            npu_prefill_min_tokens: 256,
            row_group_experts: true,
            prefer_direct_kv_write: true,
        }
    }
}

#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct DecodePolicy {
    /// Conservative off by default (aligned with Tumkur et al., 2026).
    pub kv_prefetch_enabled: bool,
    pub npu_decode_enabled: bool,
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct UmaDirectPlan {
    pub shared_backing_domains: Vec<AllocDomainId>,
    pub elided_copy_edges: u32,
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct StagedHeteroPlan {
    pub requires_explicit_staging: bool,
    pub staging_slot_count: u16,
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(tag = "kind", rename_all = "snake_case")]
pub enum PlanKind {
    UmaDirect(UmaDirectPlan),
    StagedHetero(StagedHeteroPlan),
}

/// Immutable epoch-compiled execution template consumed with O(1) slice lookups and zero
/// heap allocations inside steady-state decode.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct ExecutionTemplate {
    pub epoch_id: u64,
    pub plan_kind: PlanKind,
    pub dense_slots: Box<[SlotBinding]>,
    pub hot_expert_slots: Box<[SlotBinding]>,
    pub moe_miss_policy: MoeMissPolicy,
    pub prefill_policy: PrefillPolicy,
    pub decode_policy: DecodePolicy,
    pub npu_bw_cap_bytes_per_sec: Option<f64>,
    pub estimated_decode_itl_ms: f64,
    pub spurious_uma_copy_bytes: u64,
}

impl ExecutionTemplate {
    pub fn is_uma_direct(&self) -> bool {
        matches!(self.plan_kind, PlanKind::UmaDirect(_))
    }
}

/// Compile an immutable [`ExecutionTemplate`] from an initial placement plan and `ResourceGraph`.
///
/// Single-backing UMA configurations specialize directly down to `PlanKind::UmaDirect` with
/// zero-copy pointer views and `spurious_uma_copy_bytes == 0`.
pub fn compile_execution_template(
    epoch_id: u64,
    graph: &ResourceGraph,
    placement: &InitialPlacementPlan,
    hot_expert_objs: &[ObjectId],
    moe_miss_policy: MoeMissPolicy,
    prefill_policy: PrefillPolicy,
    decode_policy: DecodePolicy,
    npu_bw_cap_bytes_per_sec: Option<f64>,
    estimated_decode_itl_ms: f64,
) -> ExecutionTemplate {
    let is_uma = graph.is_single_backing_uma();
    let mut dense_slots = Vec::new();
    let mut hot_expert_slots = Vec::new();
    let mut offset_cursor = 0u64;

    for (idx, dec) in placement.decisions.iter().enumerate() {
        let binding = SlotBinding {
            slot_id: idx as u32,
            obj_id: dec.obj_id,
            domain: dec.domain,
            byte_offset: offset_cursor,
            len: dec.byte_len,
            compute: dec.compute,
            requires_copy: if is_uma
                && graph
                    .alloc_domain(dec.domain)
                    .and_then(|d| graph.backing_group(d.backing))
                    .is_some_and(|b| b.kind.is_volatile())
            {
                false
            } else {
                dec.requires_copy
            },
        };
        offset_cursor = offset_cursor.saturating_add(dec.byte_len);
        if hot_expert_objs.contains(&dec.obj_id) {
            hot_expert_slots.push(binding);
        } else {
            dense_slots.push(binding);
        }
    }

    let plan_kind = if is_uma {
        let shared_backing_domains: Vec<AllocDomainId> = graph
            .alloc_domains
            .iter()
            .filter(|d| {
                graph
                    .backing_group(d.backing)
                    .is_some_and(|b| b.kind.is_volatile())
            })
            .map(|d| d.id)
            .collect();
        let elided = graph
            .links
            .iter()
            .filter(|l| l.mechanism.is_zero_copy())
            .count() as u32;
        PlanKind::UmaDirect(UmaDirectPlan {
            shared_backing_domains,
            elided_copy_edges: elided,
        })
    } else {
        PlanKind::StagedHetero(StagedHeteroPlan {
            requires_explicit_staging: true,
            staging_slot_count: moe_miss_policy.max_async_stage_inflight.max(2),
        })
    };

    ExecutionTemplate {
        epoch_id,
        plan_kind,
        dense_slots: dense_slots.into_boxed_slice(),
        hot_expert_slots: hot_expert_slots.into_boxed_slice(),
        moe_miss_policy,
        prefill_policy,
        decode_policy,
        npu_bw_cap_bytes_per_sec,
        estimated_decode_itl_ms,
        spurious_uma_copy_bytes: 0,
    }
}
