use std::collections::BTreeMap;
use std::sync::Arc;

use crate::hal::{CompiledSubgraph, HalError, HalProgress, Queue};
use crate::ledger::{BudgetLedger, PageCacheBudgetController};
use crate::objects::{FenceToken, InstanceRef, ObjectCatalog, ObjectId, QueueId};
use crate::plan::ExecutionTemplate;
use crate::residency::ResidencyEngine;
use crate::sched::hybrid_spec::HybridSpecTelemetry;
use serde::{Deserialize, Serialize};
use thiserror::Error;

#[derive(Debug, Error)]
pub enum SchedError {
    #[error("HAL submission error: {0}")]
    Hal(#[from] HalError),
    #[error("sequence slot {slot} exceeds metadata capacity {cap}")]
    SlotOutOfRange { slot: u32, cap: usize },
    #[error("expert route length {len} exceeds scratch capacity {cap}")]
    RouteOutOfRange { len: usize, cap: usize },
}

/// Fixed-capacity uniform metadata buffer patched in place during steady-state decode (0 allocs).
pub struct DecodeMetadataBuffer {
    pub kv_tail_offsets: Box<[u64]>,
    pub routed_expert_slots: Box<[u32]>,
    pub fence_scratch: Box<[FenceToken]>,
}

impl DecodeMetadataBuffer {
    pub fn new(max_seqs: usize, max_routed_experts: usize, max_fences: usize) -> Self {
        let zero_fence = FenceToken {
            queue_id: QueueId(0),
            value: 0,
        };
        Self {
            kv_tail_offsets: vec![0u64; max_seqs.max(1)].into_boxed_slice(),
            routed_expert_slots: vec![0u32; max_routed_experts.max(1)].into_boxed_slice(),
            fence_scratch: vec![zero_fence; max_fences.max(1)].into_boxed_slice(),
        }
    }
}

#[derive(Debug, Clone, Copy)]
pub struct DecodeStepInput<'a> {
    pub seq_slot: u32,
    pub kv_tail_offset: u64,
    pub routed_experts: &'a [u32],
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub struct DecodeStepOutcome {
    pub epoch_id: u64,
    pub dispatched_slots: u32,
    pub uma_direct_fast_path: bool,
    pub cpu_fallback_experts: u32,
    pub staged_experts: u32,
    pub last_fence: FenceToken,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct PrefillExpertGroup {
    pub expert_id: u32,
    pub token_indices: Vec<u32>,
}

/// SSD-LLaMA row-grouping: batch prompt tokens by routed expert so each loaded expert serves all rows.
pub fn group_prefill_tokens_by_expert(token_routes: &[&[u32]]) -> Vec<PrefillExpertGroup> {
    let mut groups: BTreeMap<u32, Vec<u32>> = BTreeMap::new();
    for (tok_idx, experts) in token_routes.iter().enumerate() {
        for &exp_id in *experts {
            groups.entry(exp_id).or_default().push(tok_idx as u32);
        }
    }
    groups
        .into_iter()
        .map(|(expert_id, token_indices)| PrefillExpertGroup {
            expert_id,
            token_indices,
        })
        .collect()
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct RollbackReport {
    pub seq_id: u64,
    pub branch_id: u32,
    pub parent_epoch: u64,
    pub invalidated_kv_objects: Vec<ObjectId>,
    pub cancelled_instances: usize,
    pub restored_checkpoint: bool,
}

/// Cold/hot execution scheduler isolating steady-state decode behind immutable [`ExecutionTemplate`]s.
pub struct ExecutionScheduler {
    pub template: Arc<ExecutionTemplate>,
    pub residency: ResidencyEngine,
    pub ledger: BudgetLedger,
    pub cgroup_ctrl: PageCacheBudgetController,
    pub decode_meta: DecodeMetadataBuffer,
    pub hybrid_telemetry: HybridSpecTelemetry,
    active_epoch: u64,
    branch_inflight_instances: BTreeMap<(u64, u32), Vec<InstanceRef>>,
}

impl ExecutionScheduler {
    pub fn new(
        template: Arc<ExecutionTemplate>,
        residency: ResidencyEngine,
        ledger: BudgetLedger,
        max_seqs: usize,
        max_routed_experts: usize,
    ) -> Self {
        let active_epoch = template.epoch_id;
        Self {
            template,
            residency,
            ledger,
            cgroup_ctrl: PageCacheBudgetController::default(),
            decode_meta: DecodeMetadataBuffer::new(max_seqs, max_routed_experts, 16),
            hybrid_telemetry: HybridSpecTelemetry::default(),
            active_epoch,
            branch_inflight_instances: BTreeMap::new(),
        }
    }

    pub fn active_epoch(&self) -> u64 {
        self.active_epoch
    }

    /// Cold-path atomic template swap at an epoch boundary.
    pub fn recompile_epoch(&mut self, next: Arc<ExecutionTemplate>) {
        self.active_epoch = next.epoch_id;
        self.template = next;
    }

    pub fn track_speculative_instance(&mut self, seq_id: u64, branch_id: u32, inst: InstanceRef) {
        self.branch_inflight_instances
            .entry((seq_id, branch_id))
            .or_default()
            .push(inst);
    }

    /// Steady-state decode hot path.
    ///
    /// Zero planner calls, zero mutexes, zero HashMap lookups, and ZERO Rust heap allocations.
    #[inline]
    pub fn step_decode(
        &mut self,
        input: &DecodeStepInput<'_>,
        queue: &mut dyn Queue,
        hal: &dyn HalProgress,
    ) -> Result<DecodeStepOutcome, SchedError> {
        let seq_idx = input.seq_slot as usize;
        if seq_idx >= self.decode_meta.kv_tail_offsets.len() {
            return Err(SchedError::SlotOutOfRange {
                slot: input.seq_slot,
                cap: self.decode_meta.kv_tail_offsets.len(),
            });
        }
        if input.routed_experts.len() > self.decode_meta.routed_expert_slots.len() {
            return Err(SchedError::RouteOutOfRange {
                len: input.routed_experts.len(),
                cap: self.decode_meta.routed_expert_slots.len(),
            });
        }

        self.decode_meta.kv_tail_offsets[seq_idx] = input.kv_tail_offset;

        let hot_len = self.template.hot_expert_slots.len();
        let mut cpu_fallback_experts = 0u32;
        let mut staged_experts = 0u32;
        let uma_direct = self.template.is_uma_direct();

        for (i, &expert_idx) in input.routed_experts.iter().enumerate() {
            self.decode_meta.routed_expert_slots[i] = expert_idx;
            if (expert_idx as usize) >= hot_len {
                if self.template.moe_miss_policy.run_on_cpu_max_batch >= 1 {
                    cpu_fallback_experts = cpu_fallback_experts.saturating_add(1);
                } else if !uma_direct {
                    staged_experts = staged_experts.saturating_add(1);
                }
            }
        }

        self.hybrid_telemetry.decode_steps = self.hybrid_telemetry.decode_steps.saturating_add(1);
        self.hybrid_telemetry.routed_expert_dispatches = self
            .hybrid_telemetry
            .routed_expert_dispatches
            .saturating_add(input.routed_experts.len() as u64);
        self.hybrid_telemetry.cpu_fallback_experts = self
            .hybrid_telemetry
            .cpu_fallback_experts
            .saturating_add(cpu_fallback_experts as u64);
        self.hybrid_telemetry.staged_experts = self
            .hybrid_telemetry
            .staged_experts
            .saturating_add(staged_experts as u64);

        let dispatched_slots =
            (self.template.dense_slots.len() + input.routed_experts.len()) as u32;
        let last_fence = queue.next_fence();
        self.decode_meta.fence_scratch[0] = last_fence;

        // Non-blocking reclamation sweep using RetireQueue's pre-allocated scratch buffer.
        let _ = self.residency.poll_reclaim(hal, &mut self.ledger);

        Ok(DecodeStepOutcome {
            epoch_id: self.active_epoch,
            dispatched_slots,
            uma_direct_fast_path: uma_direct,
            cpu_fallback_experts,
            staged_experts,
            last_fence,
        })
    }

    /// Submit parallel NPU prefill slices using split `start -> start -> wait -> wait` ordering
    /// so slices overlap instead of serializing (Enerzai Torq NPU finding).
    pub fn submit_parallel_npu_slices(
        &self,
        slices: &[&dyn CompiledSubgraph],
        inputs: &[crate::objects::Lease],
        outputs: &[crate::objects::Lease],
        scratch: &crate::objects::Lease,
        queue: &mut dyn Queue,
    ) -> Result<Vec<FenceToken>, SchedError> {
        let mut tokens = Vec::with_capacity(slices.len());
        // Issue ALL slice starts before waiting on any fence.
        for sg in slices {
            tokens.push(sg.submit(inputs, outputs, scratch, queue)?);
        }
        Ok(tokens)
    }

    /// Roll back a speculative branch: invalidate branch KV objects, bump generations on all
    /// in-flight speculative instances (causing late CQEs to drop silently), and locate checkpoint.
    pub fn rollback_speculative_branch(
        &mut self,
        catalog: &mut ObjectCatalog,
        seq_id: u64,
        branch_id: u32,
        parent_epoch: u64,
    ) -> RollbackReport {
        let invalidated_kv_objects = catalog.invalidate_branch(branch_id);
        let mut cancelled_instances = 0usize;
        if let Some(insts) = self.branch_inflight_instances.remove(&(seq_id, branch_id)) {
            for inst in insts {
                if self.residency.cancel_generation(inst) {
                    cancelled_instances += 1;
                }
            }
        }
        let restored_checkpoint = catalog.checkpoint(seq_id, parent_epoch, 0).is_some();
        RollbackReport {
            seq_id,
            branch_id,
            parent_epoch,
            invalidated_kv_objects,
            cancelled_instances,
            restored_checkpoint,
        }
    }
}
