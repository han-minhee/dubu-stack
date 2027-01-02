//! Persistent decode task graph types and CU-split planner.

use super::acyclic::{MagosCycleError, TopologicalSchedule, check_magos_acyclic};
use super::config::*;

/// Persistent MoE task node kinds.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, PartialOrd, Ord)]
pub enum TaskNodeKind {
    Router,
    GateUpExpert,
    DownExpert,
    SharedExpert,
    Reduce,
    Barrier,
    QueueDispatch,
    HostSignal,
}

impl TaskNodeKind {
    /// Stable ABI tag written into [`IndirectTaskHeader::node_kind`].
    pub const fn tag(self) -> u32 {
        match self {
            Self::Router => 0,
            Self::GateUpExpert => 1,
            Self::DownExpert => 2,
            Self::SharedExpert => 3,
            Self::Reduce => 4,
            Self::Barrier => 5,
            Self::QueueDispatch => 6,
            Self::HostSignal => 7,
        }
    }

    /// Decode a stable ABI tag.
    pub const fn from_tag(tag: u32) -> Option<Self> {
        match tag {
            0 => Some(Self::Router),
            1 => Some(Self::GateUpExpert),
            2 => Some(Self::DownExpert),
            3 => Some(Self::SharedExpert),
            4 => Some(Self::Reduce),
            5 => Some(Self::Barrier),
            6 => Some(Self::QueueDispatch),
            7 => Some(Self::HostSignal),
            _ => None,
        }
    }

    /// CU partition that owns this task kind.
    pub const fn required_partition(self) -> QueuePartition {
        match self {
            Self::Router
            | Self::GateUpExpert
            | Self::DownExpert
            | Self::SharedExpert
            | Self::Reduce => QueuePartition::Worker,
            Self::Barrier | Self::QueueDispatch | Self::HostSignal => QueuePartition::Scheduler,
        }
    }

    /// Default descriptor flags for a node kind.
    pub const fn default_flags(self) -> u32 {
        let base = FLAG_DECODE_ONLY | FLAG_PERSISTENT_GRAPH;
        match self {
            Self::Barrier => base | FLAG_SCHEDULER_CONTROL | FLAG_BARRIER,
            Self::QueueDispatch | Self::HostSignal => base | FLAG_SCHEDULER_CONTROL,
            Self::SharedExpert => base | FLAG_SHARED_EXPERT,
            Self::Router | Self::GateUpExpert | Self::DownExpert | Self::Reduce => base,
        }
    }
}

/// One node in the persistent decode task graph.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct PersistentTaskNode {
    pub id: TaskId,
    pub kind: TaskNodeKind,
    pub queue: QueueId,
    /// Explicit data/control dependencies (must all complete before this node).
    pub deps: Vec<TaskId>,
    pub expert_id: u32,
    /// Indirect dispatch workgroup counts `(x, y, z)`.
    pub groups: [u32; 3],
    pub cu_slot: u32,
    pub flags: u32,
    pub byte_offset: u64,
    pub byte_len: u64,
}

/// Checked decode-only plan specification for one MoE layer.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct DecodePlanSpec {
    pub hidden_size: u32,
    pub intermediate_size: u32,
    pub n_experts: u32,
    pub top_k: u32,
    /// Unique experts selected by routing; order is normalized ascending.
    pub active_experts: Vec<u32>,
    pub include_shared_expert: bool,
}

/// Complete persistent decode task graph.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct PersistentTaskGraph {
    pub batch: u32,
    pub allocation: CuSplitAllocation,
    pub max_grid_dim: u32,
    pub nodes: Vec<PersistentTaskNode>,
    /// Extra wait/signal edges `(waiter, producer)` checked by MAGOS in addition to
    /// cross-queue task dependencies.
    pub explicit_queue_waits: Vec<(QueueId, QueueId)>,
    /// Set only after a successful [`check_magos_acyclic`] verification.
    pub checked: bool,
}

impl PersistentTaskGraph {
    /// Create an unchecked graph bound to `allocation`'s queue lanes.
    pub fn new(
        batch: u32,
        allocation: CuSplitAllocation,
        max_grid_dim: u32,
        nodes: Vec<PersistentTaskNode>,
    ) -> Self {
        Self {
            batch,
            allocation,
            max_grid_dim,
            nodes,
            explicit_queue_waits: Vec::new(),
            checked: false,
        }
    }

    /// Add an explicit wait/signal edge from `waiter` queue to `producer` queue.
    pub fn with_explicit_queue_wait(mut self, waiter: QueueId, producer: QueueId) -> Self {
        self.explicit_queue_waits.push((waiter, producer));
        self
    }

    /// Verify the graph and mark it checked on success.
    pub fn verify(&mut self) -> Result<TopologicalSchedule, MagosCycleError> {
        let schedule = check_magos_acyclic(self)?;
        self.checked = true;
        Ok(schedule)
    }
}

/// Planner errors. Prefill batches and infeasible CU reservations fail closed.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum PersistentDecodeError {
    PrefillRejected {
        batch: usize,
        max_decode_batch: usize,
    },
    EmptyBatch,
    InsufficientCus {
        total_cus: u32,
        scheduler_cus: u32,
        min_worker_cus: u32,
        reserved_media_audio_cus: u32,
        required_cus: u32,
    },
    CuBudgetOverflow {
        total_cus: u32,
        scheduler_cus: u32,
        min_worker_cus: u32,
        reserved_media_audio_cus: u32,
    },
    InvalidCusConfig {
        reason: &'static str,
    },
    InvalidPlanSpec {
        reason: &'static str,
    },
    GridDimensionOutOfRange {
        task_id: TaskId,
        axis: u8,
        value: u32,
        max_grid_dim: u32,
    },
    BufferOverflow {
        task_id: TaskId,
    },
    GraphInvalid(MagosCycleError),
}

struct DecodeGraphBuilder {
    nodes: Vec<PersistentTaskNode>,
    next_offset: u64,
    scheduler_cus: u32,
    worker_cus: u32,
    max_grid_dim: u32,
}

impl DecodeGraphBuilder {
    fn new(scheduler_cus: u32, worker_cus: u32, max_grid_dim: u32) -> Self {
        Self {
            nodes: Vec::new(),
            next_offset: 0,
            scheduler_cus,
            worker_cus,
            max_grid_dim,
        }
    }

    fn next_task_id(&self) -> TaskId {
        TaskId(self.nodes.len() as u32)
    }

    fn push_node(
        &mut self,
        kind: TaskNodeKind,
        deps: Vec<TaskId>,
        expert_id: u32,
        groups_x_work: u64,
    ) -> Result<TaskId, PersistentDecodeError> {
        let id = self.next_task_id();
        let partition = kind.required_partition();
        let (queue, cu_budget) = match partition {
            QueuePartition::Scheduler => (SCHEDULER_QUEUE, self.scheduler_cus),
            QueuePartition::Worker => (WORKER_QUEUE, self.worker_cus),
            QueuePartition::MediaAudio => {
                return Err(PersistentDecodeError::InvalidPlanSpec {
                    reason: "decode plan cannot target the protected media/audio queue",
                });
            }
        };
        let groups_x_u64 = groups_x_work.max(1).div_ceil(64);
        let groups_x = u32::try_from(groups_x_u64).map_err(|_| {
            PersistentDecodeError::GridDimensionOutOfRange {
                task_id: id,
                axis: 0,
                value: u32::MAX,
                max_grid_dim: self.max_grid_dim,
            }
        })?;
        if groups_x == 0 || groups_x > self.max_grid_dim {
            return Err(PersistentDecodeError::GridDimensionOutOfRange {
                task_id: id,
                axis: 0,
                value: groups_x,
                max_grid_dim: self.max_grid_dim,
            });
        }
        let byte_len = groups_x_u64
            .checked_mul(64)
            .and_then(|v| v.checked_mul(4))
            .ok_or(PersistentDecodeError::BufferOverflow { task_id: id })?;
        let aligned_offset = self
            .next_offset
            .checked_add(255)
            .map(|v| v & !255)
            .ok_or(PersistentDecodeError::BufferOverflow { task_id: id })?;
        let end = aligned_offset
            .checked_add(byte_len)
            .ok_or(PersistentDecodeError::BufferOverflow { task_id: id })?;
        if end > u64::from(u32::MAX) {
            return Err(PersistentDecodeError::BufferOverflow { task_id: id });
        }
        self.next_offset = end;
        let cu_slot = id.0 % cu_budget;
        self.nodes.push(PersistentTaskNode {
            id,
            kind,
            queue,
            deps,
            expert_id,
            groups: [groups_x, 1, 1],
            cu_slot,
            flags: kind.default_flags(),
            byte_offset: aligned_offset,
            byte_len,
        });
        Ok(id)
    }
}

/// Decode-only CU-split persistent graph planner.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct PersistentDecodePlanner {
    config: CuSplitConfig,
}

impl PersistentDecodePlanner {
    pub const fn new(config: CuSplitConfig) -> Self {
        Self { config }
    }

    pub const fn gfx1151() -> Self {
        Self::new(CuSplitConfig::gfx1151_default())
    }

    pub const fn config(&self) -> &CuSplitConfig {
        &self.config
    }

    /// Compute the current CU split allocation.
    pub fn allocate(&self) -> Result<CuSplitAllocation, PersistentDecodeError> {
        CuSplitAllocation::compute(&self.config)
    }

    /// Build and verify a selective decode-only persistent task graph.
    ///
    /// Contract: callers must invoke this only for decode steps (not prefill chunks whose
    /// length happens to be `<= max_decode_batch`). `batch` is additionally capped by
    /// `config.max_decode_batch` as a fail-closed guard.
    pub fn plan(
        &self,
        batch: usize,
        spec: &DecodePlanSpec,
    ) -> Result<PersistentTaskGraph, PersistentDecodeError> {
        if batch == 0 {
            return Err(PersistentDecodeError::EmptyBatch);
        }
        let max_decode_batch = self.config.max_decode_batch as usize;
        if batch > max_decode_batch {
            return Err(PersistentDecodeError::PrefillRejected {
                batch,
                max_decode_batch,
            });
        }
        if spec.hidden_size == 0 || spec.intermediate_size == 0 || spec.n_experts == 0 {
            return Err(PersistentDecodeError::InvalidPlanSpec {
                reason: "hidden_size, intermediate_size and n_experts must be > 0",
            });
        }
        if spec.top_k == 0 || spec.top_k > spec.n_experts {
            return Err(PersistentDecodeError::InvalidPlanSpec {
                reason: "top_k must be in 1..=n_experts",
            });
        }
        if spec.active_experts.is_empty() {
            return Err(PersistentDecodeError::InvalidPlanSpec {
                reason: "active_experts must not be empty",
            });
        }
        let mut active = spec.active_experts.clone();
        active.sort_unstable();
        active.dedup();
        if active.len() < spec.top_k as usize {
            return Err(PersistentDecodeError::InvalidPlanSpec {
                reason: "active_experts must cover at least top_k unique experts",
            });
        }
        if active.iter().any(|&e| e >= spec.n_experts) {
            return Err(PersistentDecodeError::InvalidPlanSpec {
                reason: "active_experts contains an expert id >= n_experts",
            });
        }

        let allocation = self.allocate()?;
        let scheduler_cus = allocation.scheduler_cus;
        let worker_cus = allocation.worker_cus;
        let max_grid_dim = self.config.max_grid_dim;

        let batch_u64 = batch as u64;
        let hidden = spec.hidden_size as u64;
        let inter = spec.intermediate_size as u64;
        let mut builder = DecodeGraphBuilder::new(scheduler_cus, worker_cus, max_grid_dim);

        let dispatch_id =
            builder.push_node(TaskNodeKind::QueueDispatch, Vec::new(), NO_EXPERT, 1)?;
        let router_work = batch_u64
            .checked_mul(u64::from(spec.n_experts))
            .ok_or_else(|| PersistentDecodeError::BufferOverflow {
                task_id: builder.next_task_id(),
            })?;
        let router_id =
            builder.push_node(TaskNodeKind::Router, Vec::new(), NO_EXPERT, router_work)?;
        let barrier_id = builder.push_node(
            TaskNodeKind::Barrier,
            vec![dispatch_id, router_id],
            NO_EXPERT,
            1,
        )?;

        let mut down_ids =
            Vec::with_capacity(active.len() + usize::from(spec.include_shared_expert));
        for &expert in &active {
            let gate_up_work = batch_u64
                .checked_mul(inter)
                .and_then(|v| v.checked_mul(2))
                .ok_or_else(|| PersistentDecodeError::BufferOverflow {
                    task_id: builder.next_task_id(),
                })?;
            let gate_up_id = builder.push_node(
                TaskNodeKind::GateUpExpert,
                vec![router_id],
                expert,
                gate_up_work,
            )?;
            let down_work = batch_u64.checked_mul(hidden).ok_or_else(|| {
                PersistentDecodeError::BufferOverflow {
                    task_id: builder.next_task_id(),
                }
            })?;
            let down_id = builder.push_node(
                TaskNodeKind::DownExpert,
                vec![gate_up_id],
                expert,
                down_work,
            )?;
            down_ids.push(down_id);
        }
        if spec.include_shared_expert {
            let shared_work = batch_u64
                .checked_mul(inter)
                .and_then(|v| v.checked_add(batch_u64.checked_mul(hidden)?))
                .ok_or_else(|| PersistentDecodeError::BufferOverflow {
                    task_id: builder.next_task_id(),
                })?;
            let shared_id = builder.push_node(
                TaskNodeKind::SharedExpert,
                vec![router_id],
                NO_EXPERT,
                shared_work,
            )?;
            down_ids.push(shared_id);
        }
        let reduce_work =
            batch_u64
                .checked_mul(hidden)
                .ok_or_else(|| PersistentDecodeError::BufferOverflow {
                    task_id: builder.next_task_id(),
                })?;
        let reduce_id =
            builder.push_node(TaskNodeKind::Reduce, down_ids, NO_EXPERT, reduce_work)?;
        let _host_signal_id = builder.push_node(
            TaskNodeKind::HostSignal,
            vec![barrier_id, reduce_id],
            NO_EXPERT,
            1,
        )?;
        let nodes = builder.nodes;

        let mut graph = PersistentTaskGraph::new(batch as u32, allocation, max_grid_dim, nodes);
        graph
            .verify()
            .map_err(PersistentDecodeError::GraphInvalid)?;
        Ok(graph)
    }
}

/// Plan a decode-only persistent graph with the given CU-split configuration.
pub fn plan_decode_cu_split(
    config: &CuSplitConfig,
    batch: usize,
    spec: &DecodePlanSpec,
) -> Result<PersistentTaskGraph, PersistentDecodeError> {
    PersistentDecodePlanner::new(*config).plan(batch, spec)
}
