//! Selective decode-only persistent megakernel planning, static MAGOS queue-cycle
//! verification, GPU indirect dispatch descriptor encoding, and deterministic CPU
//! parity simulation.
//!
//! This module is pure host logic: no CUDA/HIP/WGPU calls and no `unsafe`. It plans
//! decode-only MoE task graphs split across a scheduler queue, worker queue, and a
//! protected media/audio CU reservation, verifies both data-dependency and
//! cross-queue wait/signal acyclicity before launch, and serializes ABI-safe
//! indirect dispatch commands and task headers.

#![forbid(unsafe_code)]

use std::cmp::Reverse;
use std::collections::{BTreeMap, BTreeSet, BinaryHeap};
use std::sync::atomic::{AtomicU64, Ordering};

use serde::{Deserialize, Serialize};

/// Default Strix Halo (`gfx1151`) CU budget.
pub const GFX1151_TOTAL_CUS: u32 = 40;
/// CUs assigned to the persistent scheduler queue.
pub const GFX1151_SCHEDULER_CUS: u32 = 2;
/// Minimum worker CUs protected by [`CuSplitAllocation::compute`].
pub const GFX1151_MIN_WORKER_CUS: u32 = 2;
/// Default maximum decode batch accepted by the planner (prefill is rejected).
pub const DEFAULT_MAX_DECODE_BATCH: u32 = 8;
/// Default per-queue task capacity before descriptor construction fails closed.
pub const DEFAULT_QUEUE_CAPACITY: u32 = 256;
/// Default maximum indirect dispatch workgroup count per axis.
pub const DEFAULT_MAX_GRID_DIM: u32 = 65_535;

/// Scheduler queue lane.
pub const SCHEDULER_QUEUE: QueueId = QueueId(0);
/// Primary worker queue lane.
pub const WORKER_QUEUE: QueueId = QueueId(1);
/// Protected media/audio queue lane (reserved for colocated workloads).
pub const MEDIA_AUDIO_QUEUE: QueueId = QueueId(2);

/// Sentinel `expert_id` used by non-expert task nodes and headers.
pub const NO_EXPERT: u32 = u32::MAX;

/// Descriptor flag bit: decode-only graph (prefill rejected).
pub const FLAG_DECODE_ONLY: u32 = 1 << 0;
/// Descriptor flag bit: persistent megakernel schedule.
pub const FLAG_PERSISTENT_GRAPH: u32 = 1 << 1;
/// Descriptor flag bit: scheduler control node.
pub const FLAG_SCHEDULER_CONTROL: u32 = 1 << 2;
/// Descriptor flag bit: shared expert node.
pub const FLAG_SHARED_EXPERT: u32 = 1 << 3;
/// Descriptor flag bit: barrier node.
pub const FLAG_BARRIER: u32 = 1 << 4;

/// Queue lane identifier.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, PartialOrd, Ord)]
pub struct QueueId(pub u16);

/// CU partition backing a queue lane.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, PartialOrd, Ord)]
pub enum QueuePartition {
    Scheduler,
    Worker,
    MediaAudio,
}

/// Task node identifier, unique within a [`PersistentTaskGraph`].
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, PartialOrd, Ord)]
pub struct TaskId(pub u32);

/// Queue lane configuration and its CU/capacity budget.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct QueueLane {
    pub id: QueueId,
    pub partition: QueuePartition,
    pub cu_budget: u32,
    pub capacity: u32,
}

/// Dynamic CU budget split protecting colocated audio/media work.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct CuSplitConfig {
    pub total_cus: u32,
    pub scheduler_cus: u32,
    pub min_worker_cus: u32,
    pub reserved_media_audio_cus: u32,
    pub max_decode_batch: u32,
    pub queue_capacity: u32,
    pub max_grid_dim: u32,
}

impl CuSplitConfig {
    /// Default GGX1151 decode profile: 40 CUs -> 2 scheduler CUs, 38 worker CUs.
    pub const fn gfx1151_default() -> Self {
        Self {
            total_cus: GFX1151_TOTAL_CUS,
            scheduler_cus: GFX1151_SCHEDULER_CUS,
            min_worker_cus: GFX1151_MIN_WORKER_CUS,
            reserved_media_audio_cus: 0,
            max_decode_batch: DEFAULT_MAX_DECODE_BATCH,
            queue_capacity: DEFAULT_QUEUE_CAPACITY,
            max_grid_dim: DEFAULT_MAX_GRID_DIM,
        }
    }

    /// Request colocated media/audio CU reservation deducted from the worker budget.
    pub const fn with_reserved_media_audio(mut self, cus: u32) -> Self {
        self.reserved_media_audio_cus = cus;
        self
    }
}

impl Default for CuSplitConfig {
    fn default() -> Self {
        Self::gfx1151_default()
    }
}

/// Resulting CU budget split and queue lanes.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct CuSplitAllocation {
    pub total_cus: u32,
    pub scheduler_cus: u32,
    pub worker_cus: u32,
    pub reserved_media_audio_cus: u32,
    pub lanes: Vec<QueueLane>,
}

impl CuSplitAllocation {
    /// Compute a checked CU split. Workers are reduced first while preserving at
    /// least `min_worker_cus`, the scheduler lane, and the media/audio reservation.
    pub fn compute(config: &CuSplitConfig) -> Result<Self, PersistentDecodeError> {
        if config.scheduler_cus == 0 || config.min_worker_cus == 0 || config.queue_capacity == 0 {
            return Err(PersistentDecodeError::InvalidCusConfig {
                reason: "scheduler_cus, min_worker_cus and queue_capacity must be > 0",
            });
        }
        if config.max_decode_batch == 0 || config.max_grid_dim == 0 {
            return Err(PersistentDecodeError::InvalidCusConfig {
                reason: "max_decode_batch and max_grid_dim must be > 0",
            });
        }
        let required_cus = config
            .scheduler_cus
            .checked_add(config.min_worker_cus)
            .and_then(|v| v.checked_add(config.reserved_media_audio_cus))
            .ok_or(PersistentDecodeError::CuBudgetOverflow {
                total_cus: config.total_cus,
                scheduler_cus: config.scheduler_cus,
                min_worker_cus: config.min_worker_cus,
                reserved_media_audio_cus: config.reserved_media_audio_cus,
            })?;
        if config.total_cus < required_cus {
            return Err(PersistentDecodeError::InsufficientCus {
                total_cus: config.total_cus,
                scheduler_cus: config.scheduler_cus,
                min_worker_cus: config.min_worker_cus,
                reserved_media_audio_cus: config.reserved_media_audio_cus,
                required_cus,
            });
        }
        let worker_cus = config
            .total_cus
            .checked_sub(config.scheduler_cus)
            .and_then(|v| v.checked_sub(config.reserved_media_audio_cus))
            .ok_or(PersistentDecodeError::CuBudgetOverflow {
                total_cus: config.total_cus,
                scheduler_cus: config.scheduler_cus,
                min_worker_cus: config.min_worker_cus,
                reserved_media_audio_cus: config.reserved_media_audio_cus,
            })?;
        let lanes = vec![
            QueueLane {
                id: SCHEDULER_QUEUE,
                partition: QueuePartition::Scheduler,
                cu_budget: config.scheduler_cus,
                capacity: config.queue_capacity,
            },
            QueueLane {
                id: WORKER_QUEUE,
                partition: QueuePartition::Worker,
                cu_budget: worker_cus,
                capacity: config.queue_capacity,
            },
            QueueLane {
                id: MEDIA_AUDIO_QUEUE,
                partition: QueuePartition::MediaAudio,
                cu_budget: config.reserved_media_audio_cus,
                capacity: config.queue_capacity,
            },
        ];
        Ok(Self {
            total_cus: config.total_cus,
            scheduler_cus: config.scheduler_cus,
            worker_cus,
            reserved_media_audio_cus: config.reserved_media_audio_cus,
            lanes,
        })
    }
}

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

/// Static MAGOS verification failures.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum MagosCycleError {
    DataCycle {
        /// Closed cycle path, e.g. `[A, B, A]`.
        path: Vec<TaskId>,
    },
    QueueWaitCycle {
        /// Closed queue wait/signal cycle, e.g. `[Q0, Q1, Q0]`.
        path: Vec<QueueId>,
    },
    DuplicateTaskId {
        task_id: TaskId,
    },
    DuplicateDependency {
        task_id: TaskId,
        dep: TaskId,
    },
    UnknownDependency {
        task_id: TaskId,
        missing_dep: TaskId,
    },
    UnknownQueue {
        task_id: TaskId,
        queue: QueueId,
    },
    DuplicateQueueId {
        queue: QueueId,
    },
    QueuePartitionMismatch {
        task_id: TaskId,
        kind: TaskNodeKind,
        queue: QueueId,
        expected_partition: QueuePartition,
        actual_partition: QueuePartition,
    },
    QueueCapacityOverflow {
        queue: QueueId,
        tasks: u32,
        capacity: u32,
    },
    UnknownExplicitQueueWait {
        waiter: QueueId,
        producer: QueueId,
    },
}

/// Verified topological schedule and deterministic wave depths.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct TopologicalSchedule {
    /// Deterministic Kahn topological order (ascending `TaskId` tie-break).
    pub order: Vec<TaskId>,
    /// Global dependency wave index for each task, sorted by `TaskId`.
    pub node_waves: Vec<(TaskId, u32)>,
    /// Number of waves observed per queue, sorted by `QueueId`.
    pub queue_wave_depths: Vec<(QueueId, u32)>,
}

fn find_cycle<T: Copy + Ord>(nodes: &[T], adjacency: &BTreeMap<T, BTreeSet<T>>) -> Option<Vec<T>> {
    // Iterative 3-color DFS prevents stack overflow on deep task graphs.
    let mut color: BTreeMap<T, u8> = BTreeMap::new();
    let mut path_stack: Vec<T> = Vec::new();
    let mut frame_stack: Vec<(T, Vec<T>, usize)> = Vec::new();

    for &start in nodes {
        if color.get(&start).copied().unwrap_or(0) != 0 {
            continue;
        }
        let neighbors = adjacency
            .get(&start)
            .map(|set| set.iter().copied().collect())
            .unwrap_or_default();
        color.insert(start, 1);
        path_stack.push(start);
        frame_stack.push((start, neighbors, 0));

        while let Some((u, neighbors, next_idx)) = frame_stack.last_mut() {
            if *next_idx >= neighbors.len() {
                color.insert(*u, 2);
                path_stack.pop();
                frame_stack.pop();
                continue;
            }
            let v = neighbors[*next_idx];
            *next_idx += 1;
            match color.get(&v).copied().unwrap_or(0) {
                0 => {
                    let v_neighbors = adjacency
                        .get(&v)
                        .map(|set| set.iter().copied().collect())
                        .unwrap_or_default();
                    color.insert(v, 1);
                    path_stack.push(v);
                    frame_stack.push((v, v_neighbors, 0));
                }
                1 => {
                    if let Some(pos) = path_stack.iter().position(|&x| x == v) {
                        let mut cycle = path_stack[pos..].to_vec();
                        cycle.push(v);
                        return Some(cycle);
                    }
                }
                _ => {}
            }
        }
    }
    None
}

/// Verify a persistent graph is structurally valid, the data-dependency DAG is
/// acyclic, and the MAGOS cross-queue wait/signal graph is acyclic.
pub fn check_magos_acyclic(
    graph: &PersistentTaskGraph,
) -> Result<TopologicalSchedule, MagosCycleError> {
    let mut lanes: BTreeMap<QueueId, &QueueLane> = BTreeMap::new();
    for lane in &graph.allocation.lanes {
        if lanes.insert(lane.id, lane).is_some() {
            return Err(MagosCycleError::DuplicateQueueId { queue: lane.id });
        }
    }

    let mut node_map: BTreeMap<TaskId, &PersistentTaskNode> = BTreeMap::new();
    for node in &graph.nodes {
        if node_map.insert(node.id, node).is_some() {
            return Err(MagosCycleError::DuplicateTaskId { task_id: node.id });
        }
    }

    let mut sorted_ids: Vec<TaskId> = node_map.keys().copied().collect();
    sorted_ids.sort_unstable();

    for &id in &sorted_ids {
        let node = node_map[&id];
        let Some(lane) = lanes.get(&node.queue) else {
            return Err(MagosCycleError::UnknownQueue {
                task_id: node.id,
                queue: node.queue,
            });
        };
        let expected_partition = node.kind.required_partition();
        if lane.partition != expected_partition {
            return Err(MagosCycleError::QueuePartitionMismatch {
                task_id: node.id,
                kind: node.kind,
                queue: node.queue,
                expected_partition,
                actual_partition: lane.partition,
            });
        }
        let mut seen_deps: BTreeSet<TaskId> = BTreeSet::new();
        for &dep in &node.deps {
            if !node_map.contains_key(&dep) {
                return Err(MagosCycleError::UnknownDependency {
                    task_id: node.id,
                    missing_dep: dep,
                });
            }
            if !seen_deps.insert(dep) {
                return Err(MagosCycleError::DuplicateDependency {
                    task_id: node.id,
                    dep,
                });
            }
        }
    }

    let mut counts: BTreeMap<QueueId, u32> = BTreeMap::new();
    for node in &graph.nodes {
        let count = counts.entry(node.queue).or_insert(0);
        *count = count.saturating_add(1);
    }
    for (&queue, &tasks) in &counts {
        let capacity = lanes[&queue].capacity;
        if tasks > capacity {
            return Err(MagosCycleError::QueueCapacityOverflow {
                queue,
                tasks,
                capacity,
            });
        }
    }

    for &(waiter, producer) in &graph.explicit_queue_waits {
        if !lanes.contains_key(&waiter) || !lanes.contains_key(&producer) {
            return Err(MagosCycleError::UnknownExplicitQueueWait { waiter, producer });
        }
    }

    let mut indegree: BTreeMap<TaskId, usize> = BTreeMap::new();
    let mut adjacency: BTreeMap<TaskId, BTreeSet<TaskId>> = BTreeMap::new();
    for &id in &sorted_ids {
        indegree.insert(id, node_map[&id].deps.len());
        adjacency.entry(id).or_default();
    }
    for &id in &sorted_ids {
        for &dep in &node_map[&id].deps {
            adjacency.entry(dep).or_default().insert(id);
        }
    }

    let mut ready: BinaryHeap<Reverse<TaskId>> = BinaryHeap::new();
    for &id in &sorted_ids {
        if indegree[&id] == 0 {
            ready.push(Reverse(id));
        }
    }
    let mut order: Vec<TaskId> = Vec::with_capacity(sorted_ids.len());
    while let Some(Reverse(id)) = ready.pop() {
        order.push(id);
        if let Some(consumers) = adjacency.get(&id) {
            for &consumer in consumers {
                if let Some(indeg) = indegree.get_mut(&consumer) {
                    *indeg -= 1;
                    if *indeg == 0 {
                        ready.push(Reverse(consumer));
                    }
                }
            }
        }
    }
    if order.len() != sorted_ids.len() {
        let cycle = find_cycle(&sorted_ids, &adjacency)
            .unwrap_or_else(|| vec![sorted_ids[0], sorted_ids[0]]);
        return Err(MagosCycleError::DataCycle { path: cycle });
    }

    // Conservative queue-level projection: reject any bidirectional cross-queue dependency
    // (including `Q1:A -> Q0:B -> Q1:C`) so queues form a strict DAG without ping-pong waits.
    let mut wait_adjacency: BTreeMap<QueueId, BTreeSet<QueueId>> = BTreeMap::new();
    let mut queue_ids: BTreeSet<QueueId> = lanes.keys().copied().collect();
    for &id in &sorted_ids {
        let node = node_map[&id];
        wait_adjacency.entry(node.queue).or_default();
        for &dep in &node.deps {
            let producer_queue = node_map[&dep].queue;
            if producer_queue != node.queue {
                wait_adjacency
                    .entry(node.queue)
                    .or_default()
                    .insert(producer_queue);
                queue_ids.insert(producer_queue);
            }
        }
    }
    for &(waiter, producer) in &graph.explicit_queue_waits {
        wait_adjacency.entry(waiter).or_default().insert(producer);
        queue_ids.insert(waiter);
        queue_ids.insert(producer);
    }
    let sorted_queues: Vec<QueueId> = queue_ids.into_iter().collect();
    if let Some(cycle) = find_cycle(&sorted_queues, &wait_adjacency) {
        return Err(MagosCycleError::QueueWaitCycle { path: cycle });
    }

    // Recompute effective scheduling order including explicit queue waits as edges from
    // every task on `producer` queue to every task on `waiter` queue.
    if !graph.explicit_queue_waits.is_empty() {
        let mut queue_tasks: BTreeMap<QueueId, Vec<TaskId>> = BTreeMap::new();
        for &id in &sorted_ids {
            queue_tasks.entry(node_map[&id].queue).or_default().push(id);
        }
        let mut eff_adj: BTreeMap<TaskId, BTreeSet<TaskId>> = adjacency.clone();
        let mut eff_indeg: BTreeMap<TaskId, usize> =
            sorted_ids.iter().map(|&id| (id, 0usize)).collect();
        for &(waiter, producer) in &graph.explicit_queue_waits {
            if let (Some(prods), Some(waits)) =
                (queue_tasks.get(&producer), queue_tasks.get(&waiter))
            {
                for &p in prods {
                    for &w in waits {
                        if p != w {
                            eff_adj.entry(p).or_default().insert(w);
                        }
                    }
                }
            }
        }
        for consumers in eff_adj.values() {
            for &c in consumers {
                *eff_indeg.entry(c).or_insert(0) += 1;
            }
        }
        let mut eff_ready: BinaryHeap<Reverse<TaskId>> = eff_indeg
            .iter()
            .filter_map(|(&id, &deg)| (deg == 0).then_some(Reverse(id)))
            .collect();
        let mut eff_order = Vec::with_capacity(sorted_ids.len());
        while let Some(Reverse(id)) = eff_ready.pop() {
            eff_order.push(id);
            if let Some(consumers) = eff_adj.get(&id) {
                for &consumer in consumers {
                    if let Some(indeg) = eff_indeg.get_mut(&consumer) {
                        *indeg -= 1;
                        if *indeg == 0 {
                            eff_ready.push(Reverse(consumer));
                        }
                    }
                }
            }
        }
        if eff_order.len() != sorted_ids.len() {
            let cycle = find_cycle(&sorted_ids, &eff_adj)
                .unwrap_or_else(|| vec![sorted_ids[0], sorted_ids[0]]);
            return Err(MagosCycleError::DataCycle { path: cycle });
        }
        order = eff_order;
    }

    let mut levels: BTreeMap<TaskId, u32> = BTreeMap::new();
    for &id in &order {
        let level = node_map[&id]
            .deps
            .iter()
            .filter_map(|dep| levels.get(dep).copied())
            .max()
            .map_or(0, |max_dep| max_dep.saturating_add(1));
        levels.insert(id, level);
    }
    let node_waves: Vec<(TaskId, u32)> = sorted_ids
        .iter()
        .map(|&id| (id, levels.get(&id).copied().unwrap_or(0)))
        .collect();
    let mut queue_depth: BTreeMap<QueueId, u32> = BTreeMap::new();
    for &id in &sorted_ids {
        let queue = node_map[&id].queue;
        let depth = levels.get(&id).copied().unwrap_or(0).saturating_add(1);
        queue_depth
            .entry(queue)
            .and_modify(|current| *current = (*current).max(depth))
            .or_insert(depth);
    }
    let queue_wave_depths: Vec<(QueueId, u32)> = queue_depth.into_iter().collect();

    Ok(TopologicalSchedule {
        order,
        node_waves,
        queue_wave_depths,
    })
}

/// ABI-safe GPU indirect dispatch command (12 bytes, `#[repr(C)]`).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
#[repr(C)]
pub struct IndirectDispatchCmd {
    pub group_count_x: u32,
    pub group_count_y: u32,
    pub group_count_z: u32,
}

pub const INDIRECT_CMD_SIZE: usize = 12;
pub const INDIRECT_CMD_OFFSET_X: usize = 0;
pub const INDIRECT_CMD_OFFSET_Y: usize = 4;
pub const INDIRECT_CMD_OFFSET_Z: usize = 8;

impl IndirectDispatchCmd {
    pub const fn new(group_count_x: u32, group_count_y: u32, group_count_z: u32) -> Self {
        Self {
            group_count_x,
            group_count_y,
            group_count_z,
        }
    }

    /// Serialize in fixed little-endian ABI order.
    pub fn to_le_bytes(self) -> [u8; INDIRECT_CMD_SIZE] {
        let mut out = [0u8; INDIRECT_CMD_SIZE];
        out[INDIRECT_CMD_OFFSET_X..INDIRECT_CMD_OFFSET_X + 4]
            .copy_from_slice(&self.group_count_x.to_le_bytes());
        out[INDIRECT_CMD_OFFSET_Y..INDIRECT_CMD_OFFSET_Y + 4]
            .copy_from_slice(&self.group_count_y.to_le_bytes());
        out[INDIRECT_CMD_OFFSET_Z..INDIRECT_CMD_OFFSET_Z + 4]
            .copy_from_slice(&self.group_count_z.to_le_bytes());
        out
    }

    /// Decode a little-endian ABI command, rejecting wrong lengths and zero dimensions.
    pub fn decode_le_bytes(bytes: &[u8]) -> Result<Self, DispatchBuildError> {
        if bytes.len() != INDIRECT_CMD_SIZE {
            return Err(DispatchBuildError::InvalidEncodedLength {
                expected: INDIRECT_CMD_SIZE,
                actual: bytes.len(),
            });
        }
        let group_count_x = read_u32(bytes, INDIRECT_CMD_OFFSET_X);
        let group_count_y = read_u32(bytes, INDIRECT_CMD_OFFSET_Y);
        let group_count_z = read_u32(bytes, INDIRECT_CMD_OFFSET_Z);
        for (axis, value) in [group_count_x, group_count_y, group_count_z]
            .into_iter()
            .enumerate()
        {
            if value == 0 {
                return Err(DispatchBuildError::ZeroGridDimension {
                    task_id: TaskId(0),
                    axis: axis as u8,
                });
            }
        }
        Ok(Self {
            group_count_x,
            group_count_y,
            group_count_z,
        })
    }
}

/// ABI-safe persistent task header stored alongside each indirect dispatch command.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
#[repr(C)]
pub struct IndirectTaskHeader {
    pub task_id: u32,
    pub queue_id: u32,
    pub node_kind: u32,
    pub expert_id: u32,
    pub dep_count: u32,
    pub dep_offset: u32,
    pub cu_slot: u32,
    pub flags: u32,
    pub byte_offset: u64,
    pub byte_len: u64,
}

pub const INDIRECT_TASK_HEADER_SIZE: usize = 48;
pub const INDIRECT_HEADER_OFFSET_TASK_ID: usize = 0;
pub const INDIRECT_HEADER_OFFSET_QUEUE_ID: usize = 4;
pub const INDIRECT_HEADER_OFFSET_NODE_KIND: usize = 8;
pub const INDIRECT_HEADER_OFFSET_EXPERT_ID: usize = 12;
pub const INDIRECT_HEADER_OFFSET_DEP_COUNT: usize = 16;
pub const INDIRECT_HEADER_OFFSET_DEP_OFFSET: usize = 20;
pub const INDIRECT_HEADER_OFFSET_CU_SLOT: usize = 24;
pub const INDIRECT_HEADER_OFFSET_FLAGS: usize = 28;
pub const INDIRECT_HEADER_OFFSET_BYTE_OFFSET: usize = 32;
pub const INDIRECT_HEADER_OFFSET_BYTE_LEN: usize = 40;

impl IndirectTaskHeader {
    /// Serialize in fixed little-endian ABI order (48 bytes).
    pub fn to_le_bytes(self) -> [u8; INDIRECT_TASK_HEADER_SIZE] {
        let mut out = [0u8; INDIRECT_TASK_HEADER_SIZE];
        out[INDIRECT_HEADER_OFFSET_TASK_ID..INDIRECT_HEADER_OFFSET_TASK_ID + 4]
            .copy_from_slice(&self.task_id.to_le_bytes());
        out[INDIRECT_HEADER_OFFSET_QUEUE_ID..INDIRECT_HEADER_OFFSET_QUEUE_ID + 4]
            .copy_from_slice(&self.queue_id.to_le_bytes());
        out[INDIRECT_HEADER_OFFSET_NODE_KIND..INDIRECT_HEADER_OFFSET_NODE_KIND + 4]
            .copy_from_slice(&self.node_kind.to_le_bytes());
        out[INDIRECT_HEADER_OFFSET_EXPERT_ID..INDIRECT_HEADER_OFFSET_EXPERT_ID + 4]
            .copy_from_slice(&self.expert_id.to_le_bytes());
        out[INDIRECT_HEADER_OFFSET_DEP_COUNT..INDIRECT_HEADER_OFFSET_DEP_COUNT + 4]
            .copy_from_slice(&self.dep_count.to_le_bytes());
        out[INDIRECT_HEADER_OFFSET_DEP_OFFSET..INDIRECT_HEADER_OFFSET_DEP_OFFSET + 4]
            .copy_from_slice(&self.dep_offset.to_le_bytes());
        out[INDIRECT_HEADER_OFFSET_CU_SLOT..INDIRECT_HEADER_OFFSET_CU_SLOT + 4]
            .copy_from_slice(&self.cu_slot.to_le_bytes());
        out[INDIRECT_HEADER_OFFSET_FLAGS..INDIRECT_HEADER_OFFSET_FLAGS + 4]
            .copy_from_slice(&self.flags.to_le_bytes());
        out[INDIRECT_HEADER_OFFSET_BYTE_OFFSET..INDIRECT_HEADER_OFFSET_BYTE_OFFSET + 8]
            .copy_from_slice(&self.byte_offset.to_le_bytes());
        out[INDIRECT_HEADER_OFFSET_BYTE_LEN..INDIRECT_HEADER_OFFSET_BYTE_LEN + 8]
            .copy_from_slice(&self.byte_len.to_le_bytes());
        out
    }

    /// Decode a little-endian ABI task header with length, tag, and overflow validation.
    pub fn decode_le_bytes(bytes: &[u8]) -> Result<Self, DispatchBuildError> {
        if bytes.len() != INDIRECT_TASK_HEADER_SIZE {
            return Err(DispatchBuildError::InvalidEncodedLength {
                expected: INDIRECT_TASK_HEADER_SIZE,
                actual: bytes.len(),
            });
        }
        let task_id = read_u32(bytes, INDIRECT_HEADER_OFFSET_TASK_ID);
        let node_kind = read_u32(bytes, INDIRECT_HEADER_OFFSET_NODE_KIND);
        if TaskNodeKind::from_tag(node_kind).is_none() {
            return Err(DispatchBuildError::InvalidNodeKindTag { tag: node_kind });
        }
        let dep_count = read_u32(bytes, INDIRECT_HEADER_OFFSET_DEP_COUNT);
        let dep_offset = read_u32(bytes, INDIRECT_HEADER_OFFSET_DEP_OFFSET);
        if dep_offset.checked_add(dep_count).is_none() {
            return Err(DispatchBuildError::DependencyTableOverflow {
                task_id: TaskId(task_id),
            });
        }
        let byte_offset = read_u64(bytes, INDIRECT_HEADER_OFFSET_BYTE_OFFSET);
        let byte_len = read_u64(bytes, INDIRECT_HEADER_OFFSET_BYTE_LEN);
        if byte_offset.checked_add(byte_len).is_none() {
            return Err(DispatchBuildError::OffsetOverflow {
                task_id: TaskId(task_id),
                byte_offset,
                byte_len,
            });
        }
        Ok(Self {
            task_id,
            queue_id: read_u32(bytes, INDIRECT_HEADER_OFFSET_QUEUE_ID),
            node_kind,
            expert_id: read_u32(bytes, INDIRECT_HEADER_OFFSET_EXPERT_ID),
            dep_count,
            dep_offset,
            cu_slot: read_u32(bytes, INDIRECT_HEADER_OFFSET_CU_SLOT),
            flags: read_u32(bytes, INDIRECT_HEADER_OFFSET_FLAGS),
            byte_offset,
            byte_len,
        })
    }
}

fn read_u32(bytes: &[u8], offset: usize) -> u32 {
    let mut raw = [0u8; 4];
    raw.copy_from_slice(&bytes[offset..offset + 4]);
    u32::from_le_bytes(raw)
}

fn read_u64(bytes: &[u8], offset: usize) -> u64 {
    let mut raw = [0u8; 8];
    raw.copy_from_slice(&bytes[offset..offset + 8]);
    u64::from_le_bytes(raw)
}

/// Descriptor table construction and decoding errors.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum DispatchBuildError {
    UncheckedGraph,
    GraphInvalid(MagosCycleError),
    ZeroGridDimension {
        task_id: TaskId,
        axis: u8,
    },
    GridDimensionTooLarge {
        task_id: TaskId,
        axis: u8,
        value: u32,
        max_grid_dim: u32,
    },
    OffsetOverflow {
        task_id: TaskId,
        byte_offset: u64,
        byte_len: u64,
    },
    CuSlotOutOfRange {
        task_id: TaskId,
        cu_slot: u32,
        cu_budget: u32,
    },
    DependencyTableOverflow {
        task_id: TaskId,
    },
    InvalidEncodedLength {
        expected: usize,
        actual: usize,
    },
    InvalidNodeKindTag {
        tag: u32,
    },
}

/// Encoded persistent decode indirect dispatch table.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct PersistentDecodeDescriptorTable {
    pub commands: Vec<IndirectDispatchCmd>,
    pub headers: Vec<IndirectTaskHeader>,
    pub dependency_ids: Vec<u32>,
    /// Packed little-endian buffer: commands, then headers, then dependency ids.
    pub buffer: Vec<u8>,
}

impl PersistentDecodeDescriptorTable {
    /// Packed little-endian descriptor bytes.
    pub fn as_bytes(&self) -> &[u8] {
        &self.buffer
    }
}

/// Build checked GPU indirect dispatch commands and task headers. Fails closed on
/// cyclic/invalid graphs, unchecked graphs, bad workgroup dimensions, offset
/// overflow, or out-of-range CU slots.
pub fn build_indirect_dispatch_table(
    graph: &PersistentTaskGraph,
) -> Result<PersistentDecodeDescriptorTable, DispatchBuildError> {
    let schedule = check_magos_acyclic(graph).map_err(DispatchBuildError::GraphInvalid)?;
    if !graph.checked {
        return Err(DispatchBuildError::UncheckedGraph);
    }

    let node_map: BTreeMap<TaskId, &PersistentTaskNode> =
        graph.nodes.iter().map(|node| (node.id, node)).collect();
    let lane_map: BTreeMap<QueueId, &QueueLane> = graph
        .allocation
        .lanes
        .iter()
        .map(|lane| (lane.id, lane))
        .collect();

    let mut commands = Vec::with_capacity(schedule.order.len());
    let mut headers = Vec::with_capacity(schedule.order.len());
    let mut dependency_ids = Vec::new();

    for &task_id in &schedule.order {
        let node = node_map[&task_id];
        for (axis, &value) in node.groups.iter().enumerate() {
            if value == 0 {
                return Err(DispatchBuildError::ZeroGridDimension {
                    task_id,
                    axis: axis as u8,
                });
            }
            if value > graph.max_grid_dim {
                return Err(DispatchBuildError::GridDimensionTooLarge {
                    task_id,
                    axis: axis as u8,
                    value,
                    max_grid_dim: graph.max_grid_dim,
                });
            }
        }
        let end_offset = node.byte_offset.checked_add(node.byte_len).ok_or(
            DispatchBuildError::OffsetOverflow {
                task_id,
                byte_offset: node.byte_offset,
                byte_len: node.byte_len,
            },
        )?;
        if end_offset < node.byte_offset {
            return Err(DispatchBuildError::OffsetOverflow {
                task_id,
                byte_offset: node.byte_offset,
                byte_len: node.byte_len,
            });
        }
        let lane = lane_map[&node.queue];
        if node.cu_slot >= lane.cu_budget {
            return Err(DispatchBuildError::CuSlotOutOfRange {
                task_id,
                cu_slot: node.cu_slot,
                cu_budget: lane.cu_budget,
            });
        }
        let mut effective_deps: BTreeSet<TaskId> = node.deps.iter().copied().collect();
        for &(waiter, producer) in &graph.explicit_queue_waits {
            if waiter == node.queue {
                for other in &graph.nodes {
                    if other.queue == producer && other.id != node.id {
                        effective_deps.insert(other.id);
                    }
                }
            }
        }
        let dep_offset_u32 = u32::try_from(dependency_ids.len())
            .map_err(|_| DispatchBuildError::DependencyTableOverflow { task_id })?;
        let dep_count_u32 = u32::try_from(effective_deps.len())
            .map_err(|_| DispatchBuildError::DependencyTableOverflow { task_id })?;
        dep_offset_u32
            .checked_add(dep_count_u32)
            .ok_or(DispatchBuildError::DependencyTableOverflow { task_id })?;
        dependency_ids.extend(effective_deps.into_iter().map(|dep| dep.0));

        commands.push(IndirectDispatchCmd::new(
            node.groups[0],
            node.groups[1],
            node.groups[2],
        ));
        headers.push(IndirectTaskHeader {
            task_id: node.id.0,
            queue_id: u32::from(node.queue.0),
            node_kind: node.kind.tag(),
            expert_id: node.expert_id,
            dep_count: dep_count_u32,
            dep_offset: dep_offset_u32,
            cu_slot: node.cu_slot,
            flags: node.flags,
            byte_offset: node.byte_offset,
            byte_len: node.byte_len,
        });
    }

    let mut buffer = Vec::with_capacity(
        commands.len() * INDIRECT_CMD_SIZE
            + headers.len() * INDIRECT_TASK_HEADER_SIZE
            + dependency_ids.len() * 4,
    );
    for cmd in &commands {
        buffer.extend_from_slice(&cmd.to_le_bytes());
    }
    for header in &headers {
        buffer.extend_from_slice(&header.to_le_bytes());
    }
    for dep in &dependency_ids {
        buffer.extend_from_slice(&dep.to_le_bytes());
    }

    Ok(PersistentDecodeDescriptorTable {
        commands,
        headers,
        dependency_ids,
        buffer,
    })
}

/// Deterministic reference MoE model used by the CPU parity simulator.
#[derive(Debug, Clone, PartialEq)]
pub struct ReferenceMoe {
    pub hidden_size: usize,
    pub intermediate_size: usize,
    pub n_experts: usize,
    pub top_k: usize,
    pub include_shared_expert: bool,
    router_w: Vec<f32>,
    gate_w: Vec<f32>,
    up_w: Vec<f32>,
    down_w: Vec<f32>,
    shared_gate_w: Vec<f32>,
    shared_up_w: Vec<f32>,
    shared_down_w: Vec<f32>,
}

fn pseudo_weight(state: &mut u64) -> f32 {
    *state = state
        .wrapping_mul(6_364_136_223_846_793_005)
        .wrapping_add(1_442_695_040_888_963_407);
    let bits = ((*state >> 32) as u32) & 0x00ff_ffff;
    (bits as f32 / 16_777_216.0) - 0.5
}

impl ReferenceMoe {
    /// Construct deterministic small f32 weights for parity testing.
    pub fn deterministic(
        hidden_size: usize,
        intermediate_size: usize,
        n_experts: usize,
        top_k: usize,
        include_shared_expert: bool,
        seed: u64,
    ) -> Self {
        assert!(hidden_size > 0 && intermediate_size > 0 && n_experts > 0);
        assert!(top_k > 0 && top_k <= n_experts);
        let mut state = seed;
        let mut fill = |len: usize| -> Vec<f32> {
            let mut values = Vec::with_capacity(len);
            for _ in 0..len {
                values.push(pseudo_weight(&mut state));
            }
            values
        };
        let router_w = fill(n_experts * hidden_size);
        let gate_w = fill(n_experts * intermediate_size * hidden_size);
        let up_w = fill(n_experts * intermediate_size * hidden_size);
        let down_w = fill(n_experts * hidden_size * intermediate_size);
        let shared_gate_w = fill(intermediate_size * hidden_size);
        let shared_up_w = fill(intermediate_size * hidden_size);
        let shared_down_w = fill(hidden_size * intermediate_size);
        Self {
            hidden_size,
            intermediate_size,
            n_experts,
            top_k,
            include_shared_expert,
            router_w,
            gate_w,
            up_w,
            down_w,
            shared_gate_w,
            shared_up_w,
            shared_down_w,
        }
    }

    fn router_logits(&self, token: &[f32]) -> Vec<f32> {
        let mut logits = Vec::with_capacity(self.n_experts);
        for e in 0..self.n_experts {
            let base = e * self.hidden_size;
            let mut sum = 0.0f32;
            for (c, &x) in token.iter().enumerate() {
                sum += self.router_w[base + c] * x;
            }
            logits.push(sum);
        }
        logits
    }

    /// Deterministic top-k indices and softmax weights for every token.
    /// Returns flat `(batch * top_k)` index and weight vectors.
    pub fn top_k_routes(&self, input: &[f32], batch: usize) -> (Vec<u32>, Vec<f32>) {
        let h = self.hidden_size;
        let k = self.top_k;
        let mut indices = Vec::with_capacity(batch * k);
        let mut weights = Vec::with_capacity(batch * k);
        for t in 0..batch {
            let token = &input[t * h..(t + 1) * h];
            let logits = self.router_logits(token);
            let mut ranked: Vec<usize> = (0..self.n_experts).collect();
            ranked.sort_by(|&a, &b| logits[b].total_cmp(&logits[a]).then(a.cmp(&b)));
            let selected = &ranked[..k];
            let max_logit = logits[selected[0]];
            let mut exps = Vec::with_capacity(k);
            let mut sum = 0.0f32;
            for &e in selected {
                let value = (logits[e] - max_logit).exp();
                exps.push(value);
                sum += value;
            }
            for (slot, &e) in selected.iter().enumerate() {
                indices.push(e as u32);
                weights.push(exps[slot] / sum);
            }
        }
        (indices, weights)
    }

    /// Sorted unique expert ids selected by routing for this input batch.
    pub fn required_experts(&self, input: &[f32], batch: usize) -> Vec<u32> {
        let (indices, _) = self.top_k_routes(input, batch);
        let unique: BTreeSet<u32> = indices.into_iter().collect();
        unique.into_iter().collect()
    }

    fn dot_row(row: &[f32], x: &[f32]) -> f32 {
        let mut sum = 0.0f32;
        for (&w, &v) in row.iter().zip(x.iter()) {
            sum += w * v;
        }
        sum
    }

    /// Gate/up projection plus SiLU-gated activation for one expert.
    pub fn expert_gate_up(&self, expert: usize, token: &[f32]) -> Vec<f32> {
        let h = self.hidden_size;
        let inter = self.intermediate_size;
        let e_base = expert * inter * h;
        let mut hidden = Vec::with_capacity(inter);
        for j in 0..inter {
            let off = e_base + j * h;
            let g = Self::dot_row(&self.gate_w[off..off + h], token);
            let u = Self::dot_row(&self.up_w[off..off + h], token);
            let silu = g / (1.0 + (-g).exp());
            hidden.push(silu * u);
        }
        hidden
    }

    /// Down projection from inter-sized activated hidden state.
    pub fn expert_down(&self, expert: usize, hidden: &[f32]) -> Vec<f32> {
        let h = self.hidden_size;
        let inter = self.intermediate_size;
        let e_base = expert * h * inter;
        let mut out = Vec::with_capacity(h);
        for c in 0..h {
            let off = e_base + c * inter;
            out.push(Self::dot_row(&self.down_w[off..off + inter], hidden));
        }
        out
    }

    fn shared_gate_up(&self, token: &[f32]) -> Vec<f32> {
        let h = self.hidden_size;
        let inter = self.intermediate_size;
        let mut hidden = Vec::with_capacity(inter);
        for j in 0..inter {
            let off = j * h;
            let g = Self::dot_row(&self.shared_gate_w[off..off + h], token);
            let u = Self::dot_row(&self.shared_up_w[off..off + h], token);
            let silu = g / (1.0 + (-g).exp());
            hidden.push(silu * u);
        }
        hidden
    }

    fn shared_down(&self, hidden: &[f32]) -> Vec<f32> {
        let h = self.hidden_size;
        let inter = self.intermediate_size;
        let mut out = Vec::with_capacity(h);
        for c in 0..h {
            let off = c * inter;
            out.push(Self::dot_row(&self.shared_down_w[off..off + inter], hidden));
        }
        out
    }

    /// Direct sequential MoE decode reference evaluation.
    pub fn eval_sequential(&self, input: &[f32], batch: usize) -> Vec<f32> {
        let h = self.hidden_size;
        let k = self.top_k;
        let (indices, weights) = self.top_k_routes(input, batch);
        let mut out = vec![0.0f32; batch * h];
        for t in 0..batch {
            let token = &input[t * h..(t + 1) * h];
            let mut acc = vec![0.0f32; h];
            for slot in 0..k {
                let expert = indices[t * k + slot] as usize;
                let gate_up = self.expert_gate_up(expert, token);
                let down = self.expert_down(expert, &gate_up);
                let weight = weights[t * k + slot];
                for c in 0..h {
                    acc[c] += weight * down[c];
                }
            }
            if self.include_shared_expert {
                let shared_up = self.shared_gate_up(token);
                let shared = self.shared_down(&shared_up);
                for c in 0..h {
                    acc[c] += shared[c];
                }
            }
            out[t * h..(t + 1) * h].copy_from_slice(&acc);
        }
        out
    }
}

/// Simulation errors.
#[derive(Debug, Clone, PartialEq)]
pub enum SimulationError {
    GraphInvalid(MagosCycleError),
    InvalidInput { reason: &'static str },
    MissingRouter,
    MissingGateUp { expert_id: u32 },
    MissingRoutedExpert { token: usize, expert_id: u32 },
    MissingReduceOutput,
    NonFiniteOutput,
    ParityMismatch { max_abs_err: f32 },
}

/// Successful simulation report comparing scheduled and direct outputs.
#[derive(Debug, Clone, PartialEq)]
pub struct SimulationReport {
    pub output: Vec<f32>,
    pub reference_output: Vec<f32>,
    pub max_abs_err: f32,
}

/// Maximum accepted absolute error for CPU simulation parity.
pub const SIM_PARITY_TOLERANCE: f32 = 1.0e-6;

struct SimContext {
    routes_idx: Option<Vec<u32>>,
    routes_w: Option<Vec<f32>>,
    gate_up: BTreeMap<u32, Vec<f32>>,
    expert_out: BTreeMap<u32, Vec<f32>>,
    shared_out: Option<Vec<f32>>,
    output: Option<Vec<f32>>,
}

/// Execute a verified persistent graph in deterministic topological order and
/// compare the result with direct sequential MoE decode evaluation.
pub fn simulate_persistent_decode_graph(
    graph: &PersistentTaskGraph,
    model: &ReferenceMoe,
    input: &[f32],
) -> Result<SimulationReport, SimulationError> {
    let schedule = check_magos_acyclic(graph).map_err(SimulationError::GraphInvalid)?;
    let batch = graph.batch as usize;
    if batch == 0 {
        return Err(SimulationError::InvalidInput {
            reason: "batch must be > 0",
        });
    }
    let h = model.hidden_size;
    if input.len() != batch * h {
        return Err(SimulationError::InvalidInput {
            reason: "input length must equal batch * hidden_size",
        });
    }
    let inter = model.intermediate_size;
    let k = model.top_k;
    let node_map: BTreeMap<TaskId, &PersistentTaskNode> =
        graph.nodes.iter().map(|node| (node.id, node)).collect();
    let mut ctx = SimContext {
        routes_idx: None,
        routes_w: None,
        gate_up: BTreeMap::new(),
        expert_out: BTreeMap::new(),
        shared_out: None,
        output: None,
    };

    let mut executed: BTreeSet<TaskId> = BTreeSet::new();
    for &task_id in &schedule.order {
        let node = node_map[&task_id];
        for &dep in &node.deps {
            assert!(
                executed.contains(&dep),
                "scheduler invariant violated: task {:?} executed before dep {:?}",
                task_id,
                dep
            );
        }
        match node.kind {
            TaskNodeKind::Router => {
                let (indices, weights) = model.top_k_routes(input, batch);
                ctx.routes_idx = Some(indices);
                ctx.routes_w = Some(weights);
            }
            TaskNodeKind::GateUpExpert => {
                let expert = node.expert_id;
                if expert as usize >= model.n_experts {
                    return Err(SimulationError::InvalidInput {
                        reason: "expert_id exceeds model expert count",
                    });
                }
                let mut flat = vec![0.0f32; batch * inter];
                for t in 0..batch {
                    let token = &input[t * h..(t + 1) * h];
                    let hidden = model.expert_gate_up(expert as usize, token);
                    flat[t * inter..(t + 1) * inter].copy_from_slice(&hidden);
                }
                ctx.gate_up.insert(expert, flat);
            }
            TaskNodeKind::DownExpert => {
                let expert = node.expert_id;
                let Some(gate_up) = ctx.gate_up.get(&expert) else {
                    return Err(SimulationError::MissingGateUp { expert_id: expert });
                };
                let mut flat = vec![0.0f32; batch * h];
                for t in 0..batch {
                    let hidden = &gate_up[t * inter..(t + 1) * inter];
                    let down = model.expert_down(expert as usize, hidden);
                    flat[t * h..(t + 1) * h].copy_from_slice(&down);
                }
                ctx.expert_out.insert(expert, flat);
            }
            TaskNodeKind::SharedExpert => {
                let mut flat = vec![0.0f32; batch * h];
                for t in 0..batch {
                    let token = &input[t * h..(t + 1) * h];
                    let hidden = model.shared_gate_up(token);
                    let down = model.shared_down(&hidden);
                    flat[t * h..(t + 1) * h].copy_from_slice(&down);
                }
                ctx.shared_out = Some(flat);
            }
            TaskNodeKind::Reduce => {
                let Some(routes_idx) = ctx.routes_idx.as_ref() else {
                    return Err(SimulationError::MissingRouter);
                };
                let Some(routes_w) = ctx.routes_w.as_ref() else {
                    return Err(SimulationError::MissingRouter);
                };
                let mut out = vec![0.0f32; batch * h];
                for t in 0..batch {
                    let mut acc = vec![0.0f32; h];
                    for slot in 0..k {
                        let expert = routes_idx[t * k + slot];
                        let Some(expert_out) = ctx.expert_out.get(&expert) else {
                            return Err(SimulationError::MissingRoutedExpert {
                                token: t,
                                expert_id: expert,
                            });
                        };
                        let weight = routes_w[t * k + slot];
                        for c in 0..h {
                            acc[c] += weight * expert_out[t * h + c];
                        }
                    }
                    if let Some(shared) = ctx.shared_out.as_ref() {
                        for c in 0..h {
                            acc[c] += shared[t * h + c];
                        }
                    }
                    out[t * h..(t + 1) * h].copy_from_slice(&acc);
                }
                ctx.output = Some(out);
            }
            TaskNodeKind::QueueDispatch | TaskNodeKind::Barrier | TaskNodeKind::HostSignal => {}
        }
        executed.insert(task_id);
    }

    let Some(output) = ctx.output else {
        return Err(SimulationError::MissingReduceOutput);
    };
    if output.iter().any(|value| !value.is_finite()) {
        return Err(SimulationError::NonFiniteOutput);
    }
    let reference_output = model.eval_sequential(input, batch);
    if reference_output.iter().any(|value| !value.is_finite()) {
        return Err(SimulationError::NonFiniteOutput);
    }
    let mut max_abs_err = 0.0f32;
    for (&a, &b) in output.iter().zip(reference_output.iter()) {
        let err = (a - b).abs();
        if err > max_abs_err {
            max_abs_err = err;
        }
    }
    if !max_abs_err.is_finite() || max_abs_err > SIM_PARITY_TOLERANCE {
        return Err(SimulationError::ParityMismatch { max_abs_err });
    }
    Ok(SimulationReport {
        output,
        reference_output,
        max_abs_err,
    })
}

/// Snapshot of persistent decode selector counters and last-selection gauges.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default, Serialize, Deserialize)]
pub struct PersistentDecodeProfileSnapshot {
    pub selected_persistent: u64,
    pub selected_fallback: u64,
    pub rejected_prefill: u64,
    pub rejected_cycle: u64,
    pub rejected_cus: u64,
    pub worker_cus: u64,
    pub scheduler_cus: u64,
    pub reserved_media_cus: u64,
    pub total_tasks: u64,
    pub max_wave_depth: u64,
}

/// Atomic profiling telemetry for [`PersistentDecodeSelector`].
#[derive(Debug, Default)]
pub struct PersistentDecodeProfileTelemetry {
    selected_persistent: AtomicU64,
    selected_fallback: AtomicU64,
    rejected_prefill: AtomicU64,
    rejected_cycle: AtomicU64,
    rejected_cus: AtomicU64,
    worker_cus: AtomicU64,
    scheduler_cus: AtomicU64,
    reserved_media_cus: AtomicU64,
    total_tasks: AtomicU64,
    max_wave_depth: AtomicU64,
}

/// True when `DUBU_PERSISTENT_DECODE_PROFILE` requests telemetry output.
pub fn persistent_decode_profile_enabled_from_lookup<F>(lookup: F) -> bool
where
    F: Fn(&str) -> Option<String>,
{
    lookup("DUBU_PERSISTENT_DECODE_PROFILE")
        .is_some_and(|raw| raw.trim() == "1" || raw.trim().eq_ignore_ascii_case("true"))
}

fn persistent_decode_profile_enabled() -> bool {
    persistent_decode_profile_enabled_from_lookup(|name| std::env::var(name).ok())
}

impl PersistentDecodeProfileTelemetry {
    pub fn new() -> Self {
        Self::default()
    }

    fn inc(counter: &AtomicU64) {
        counter.fetch_add(1, Ordering::Relaxed);
    }

    fn record_rejected_prefill(&self) {
        Self::inc(&self.rejected_prefill);
    }

    fn record_rejected_cycle(&self) {
        Self::inc(&self.rejected_cycle);
    }

    fn record_rejected_cus(&self) {
        Self::inc(&self.rejected_cus);
    }

    fn record_selected_fallback(&self) {
        Self::inc(&self.selected_fallback);
    }

    fn record_allocation(&self, allocation: &CuSplitAllocation) {
        self.worker_cus
            .store(u64::from(allocation.worker_cus), Ordering::Relaxed);
        self.scheduler_cus
            .store(u64::from(allocation.scheduler_cus), Ordering::Relaxed);
        self.reserved_media_cus.store(
            u64::from(allocation.reserved_media_audio_cus),
            Ordering::Relaxed,
        );
    }

    fn record_selected_persistent(&self, total_tasks: u64, max_wave_depth: u64) {
        Self::inc(&self.selected_persistent);
        self.total_tasks.store(total_tasks, Ordering::Relaxed);
        self.max_wave_depth.store(max_wave_depth, Ordering::Relaxed);
    }

    /// Reset all counters and gauges for a new profiling window.
    pub fn reset(&self) {
        self.selected_persistent.store(0, Ordering::Relaxed);
        self.selected_fallback.store(0, Ordering::Relaxed);
        self.rejected_prefill.store(0, Ordering::Relaxed);
        self.rejected_cycle.store(0, Ordering::Relaxed);
        self.rejected_cus.store(0, Ordering::Relaxed);
        self.worker_cus.store(0, Ordering::Relaxed);
        self.scheduler_cus.store(0, Ordering::Relaxed);
        self.reserved_media_cus.store(0, Ordering::Relaxed);
        self.total_tasks.store(0, Ordering::Relaxed);
        self.max_wave_depth.store(0, Ordering::Relaxed);
    }

    pub fn snapshot(&self) -> PersistentDecodeProfileSnapshot {
        PersistentDecodeProfileSnapshot {
            selected_persistent: self.selected_persistent.load(Ordering::Relaxed),
            selected_fallback: self.selected_fallback.load(Ordering::Relaxed),
            rejected_prefill: self.rejected_prefill.load(Ordering::Relaxed),
            rejected_cycle: self.rejected_cycle.load(Ordering::Relaxed),
            rejected_cus: self.rejected_cus.load(Ordering::Relaxed),
            worker_cus: self.worker_cus.load(Ordering::Relaxed),
            scheduler_cus: self.scheduler_cus.load(Ordering::Relaxed),
            reserved_media_cus: self.reserved_media_cus.load(Ordering::Relaxed),
            total_tasks: self.total_tasks.load(Ordering::Relaxed),
            max_wave_depth: self.max_wave_depth.load(Ordering::Relaxed),
        }
    }

    /// Format the `[dubu-persistent-decode]` telemetry line.
    pub fn telemetry_line(&self) -> String {
        let s = self.snapshot();
        format!(
            "[dubu-persistent-decode] selected_persistent={} selected_fallback={} rejected_prefill={} rejected_cycle={} rejected_cus={} worker_cus={} scheduler_cus={} reserved_media_cus={} total_tasks={} max_wave_depth={}",
            s.selected_persistent,
            s.selected_fallback,
            s.rejected_prefill,
            s.rejected_cycle,
            s.rejected_cus,
            s.worker_cus,
            s.scheduler_cus,
            s.reserved_media_cus,
            s.total_tasks,
            s.max_wave_depth
        )
    }

    /// Emit the telemetry line when `DUBU_PERSISTENT_DECODE_PROFILE=1`.
    pub fn emit_profile_if_enabled(&self) {
        if persistent_decode_profile_enabled() {
            eprintln!("{}", self.telemetry_line());
        }
    }
}

/// Chosen decode execution path returned by [`PersistentDecodeSelector`].
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum PersistentDecodeExecutionPath {
    /// Decode-only persistent megakernel with a verified descriptor table.
    PersistentMegakernel,
    /// Standard decode fallback with an explicit reason string.
    StandardDecodeFallback { reason: String },
}

impl PersistentDecodeExecutionPath {
    #[inline]
    pub fn is_persistent(&self) -> bool {
        matches!(self, Self::PersistentMegakernel)
    }

    #[inline]
    pub fn as_str(&self) -> &'static str {
        match self {
            Self::PersistentMegakernel => "PersistentMegakernel",
            Self::StandardDecodeFallback { .. } => "StandardDecodeFallback",
        }
    }

    #[inline]
    pub fn fallback_reason(&self) -> Option<&str> {
        match self {
            Self::PersistentMegakernel => None,
            Self::StandardDecodeFallback { reason } => Some(reason.as_str()),
        }
    }
}

/// Selects between the persistent decode megakernel and the standard fallback with telemetry.
#[derive(Debug, Default)]
pub struct PersistentDecodeSelector {
    telemetry: PersistentDecodeProfileTelemetry,
}

impl PersistentDecodeSelector {
    pub fn new() -> Self {
        Self::default()
    }

    #[inline]
    pub fn telemetry(&self) -> &PersistentDecodeProfileTelemetry {
        &self.telemetry
    }

    #[inline]
    pub fn snapshot(&self) -> PersistentDecodeProfileSnapshot {
        self.telemetry.snapshot()
    }

    #[inline]
    pub fn telemetry_line(&self) -> String {
        self.telemetry.telemetry_line()
    }

    pub fn emit_profile_if_enabled(&self) {
        self.telemetry.emit_profile_if_enabled();
    }

    /// Decide whether `batch` should use the persistent decode megakernel.
    pub fn select(
        &self,
        cfg: &CuSplitConfig,
        batch: usize,
        is_decode: bool,
        spec: &DecodePlanSpec,
    ) -> PersistentDecodeExecutionPath {
        let path = Self::evaluate(&self.telemetry, cfg, batch, is_decode, spec);
        self.emit_profile_if_enabled();
        path
    }

    fn evaluate(
        telemetry: &PersistentDecodeProfileTelemetry,
        cfg: &CuSplitConfig,
        batch: usize,
        is_decode: bool,
        spec: &DecodePlanSpec,
    ) -> PersistentDecodeExecutionPath {
        let fallback = |reason: String| {
            telemetry.record_selected_fallback();
            PersistentDecodeExecutionPath::StandardDecodeFallback { reason }
        };
        if !is_decode {
            telemetry.record_rejected_prefill();
            return fallback("prefill_step_rejected: selector is decode-only".to_owned());
        }
        if batch == 0 {
            return fallback("empty_batch".to_owned());
        }
        if batch > cfg.max_decode_batch as usize {
            telemetry.record_rejected_prefill();
            return fallback(format!(
                "prefill_batch_rejected: batch={batch} exceeds max_decode_batch={}",
                cfg.max_decode_batch
            ));
        }
        let allocation = match CuSplitAllocation::compute(cfg) {
            Ok(allocation) => allocation,
            Err(err) => {
                telemetry.record_rejected_cus();
                return fallback(format!("cu_split_rejected: {err:?}"));
            }
        };
        telemetry.record_allocation(&allocation);
        let graph = match plan_decode_cu_split(cfg, batch, spec) {
            Ok(graph) => graph,
            Err(PersistentDecodeError::PrefillRejected {
                batch,
                max_decode_batch,
            }) => {
                telemetry.record_rejected_prefill();
                return fallback(format!(
                    "prefill_batch_rejected: batch={batch} exceeds max_decode_batch={max_decode_batch}"
                ));
            }
            Err(
                PersistentDecodeError::InsufficientCus { .. }
                | PersistentDecodeError::CuBudgetOverflow { .. }
                | PersistentDecodeError::InvalidCusConfig { .. },
            ) => {
                telemetry.record_rejected_cus();
                return fallback("cu_split_rejected".to_owned());
            }
            Err(PersistentDecodeError::GraphInvalid(err)) => {
                telemetry.record_rejected_cycle();
                return fallback(format!("magos_acyclic_rejected: {err:?}"));
            }
            Err(err) => {
                return fallback(format!("plan_rejected: {err:?}"));
            }
        };
        let schedule = match check_magos_acyclic(&graph) {
            Ok(schedule) => schedule,
            Err(err) => {
                telemetry.record_rejected_cycle();
                return fallback(format!("magos_acyclic_rejected: {err:?}"));
            }
        };
        if let Err(err) = build_indirect_dispatch_table(&graph) {
            if matches!(err, DispatchBuildError::GraphInvalid(_)) {
                telemetry.record_rejected_cycle();
            }
            return fallback(format!("descriptor_table_rejected: {err:?}"));
        }
        let total_tasks = graph.nodes.len() as u64;
        let max_wave_depth = schedule
            .node_waves
            .iter()
            .map(|(_, wave)| wave.saturating_add(1))
            .max()
            .unwrap_or(0) as u64;
        telemetry.record_selected_persistent(total_tasks, max_wave_depth);
        PersistentDecodeExecutionPath::PersistentMegakernel
    }
}

/// Decide decode execution path with a fresh one-shot selector.
pub fn select_decode_execution_path(
    cfg: &CuSplitConfig,
    batch: usize,
    is_decode: bool,
    spec: &DecodePlanSpec,
) -> PersistentDecodeExecutionPath {
    PersistentDecodeSelector::new().select(cfg, batch, is_decode, spec)
}

/// Deterministic hidden size used by the persistent decode profile probe.
pub const PERSISTENT_DECODE_PROBE_HIDDEN_SIZE: u32 = 2048;
/// Deterministic intermediate size used by the persistent decode profile probe.
pub const PERSISTENT_DECODE_PROBE_INTERMEDIATE_SIZE: u32 = 4096;

/// Structured JSON-friendly metrics for live persistent decode selector validation.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct PersistentDecodeProfileProbe {
    pub batch: usize,
    pub n_experts: u32,
    pub top_k: u32,
    pub media_reserved_cus: u32,
    pub hidden_size: u32,
    pub intermediate_size: u32,
    pub selected_path: String,
    pub fallback_reason: Option<String>,
    pub selected_persistent: u64,
    pub selected_fallback: u64,
    pub rejected_prefill: u64,
    pub rejected_cycle: u64,
    pub rejected_cus: u64,
    pub worker_cus: u64,
    pub scheduler_cus: u64,
    pub reserved_media_cus: u64,
    pub total_tasks: u64,
    pub max_wave_depth: u64,
}

/// Run one deterministic persistent decode selector probe for CLI/bench validation.
pub fn run_persistent_decode_profile_probe(
    batch: usize,
    n_experts: u32,
    top_k: u32,
    media_reserved_cus: u32,
) -> PersistentDecodeProfileProbe {
    const MAX_PROBE_ACTIVE_EXPERTS: u32 = 1024;
    let cfg = CuSplitConfig::gfx1151_default().with_reserved_media_audio(media_reserved_cus);
    let batch_u32 = u32::try_from(batch.max(1)).unwrap_or(u32::MAX);
    let active_count = if batch == 0 || n_experts == 0 || top_k == 0 || top_k > n_experts {
        0
    } else {
        n_experts
            .min(top_k.saturating_mul(batch_u32).max(1))
            .min(MAX_PROBE_ACTIVE_EXPERTS)
    };
    let spec = DecodePlanSpec {
        hidden_size: PERSISTENT_DECODE_PROBE_HIDDEN_SIZE,
        intermediate_size: PERSISTENT_DECODE_PROBE_INTERMEDIATE_SIZE,
        n_experts,
        top_k,
        active_experts: (0..active_count).collect(),
        include_shared_expert: true,
    };
    let selector = PersistentDecodeSelector::new();
    let path = selector.select(&cfg, batch, true, &spec);
    let snapshot = selector.snapshot();
    PersistentDecodeProfileProbe {
        batch,
        n_experts,
        top_k,
        media_reserved_cus,
        hidden_size: PERSISTENT_DECODE_PROBE_HIDDEN_SIZE,
        intermediate_size: PERSISTENT_DECODE_PROBE_INTERMEDIATE_SIZE,
        selected_path: path.as_str().to_owned(),
        fallback_reason: path.fallback_reason().map(str::to_owned),
        selected_persistent: snapshot.selected_persistent,
        selected_fallback: snapshot.selected_fallback,
        rejected_prefill: snapshot.rejected_prefill,
        rejected_cycle: snapshot.rejected_cycle,
        rejected_cus: snapshot.rejected_cus,
        worker_cus: snapshot.worker_cus,
        scheduler_cus: snapshot.scheduler_cus,
        reserved_media_cus: snapshot.reserved_media_cus,
        total_tasks: snapshot.total_tasks,
        max_wave_depth: snapshot.max_wave_depth,
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn worker_lanes(queues: &[u16]) -> CuSplitAllocation {
        let lanes = queues
            .iter()
            .map(|&q| QueueLane {
                id: QueueId(q),
                partition: QueuePartition::Worker,
                cu_budget: 8,
                capacity: 16,
            })
            .collect();
        CuSplitAllocation {
            total_cus: 24,
            scheduler_cus: 0,
            worker_cus: 24,
            reserved_media_audio_cus: 0,
            lanes,
        }
    }

    fn worker_node(id: u32, queue: u16, deps: Vec<u32>) -> PersistentTaskNode {
        PersistentTaskNode {
            id: TaskId(id),
            kind: TaskNodeKind::GateUpExpert,
            queue: QueueId(queue),
            deps: deps.into_iter().map(TaskId).collect(),
            expert_id: id,
            groups: [1, 1, 1],
            cu_slot: id % 8,
            flags: TaskNodeKind::GateUpExpert.default_flags(),
            byte_offset: u64::from(id) * 256,
            byte_len: 256,
        }
    }

    fn spec_for(active_experts: Vec<u32>, include_shared: bool) -> DecodePlanSpec {
        DecodePlanSpec {
            hidden_size: 4,
            intermediate_size: 3,
            n_experts: 8,
            top_k: 2,
            active_experts,
            include_shared_expert: include_shared,
        }
    }

    fn deterministic_input(batch: usize, hidden: usize, seed: u64) -> Vec<f32> {
        let mut state = seed;
        let mut out = Vec::with_capacity(batch * hidden);
        for _ in 0..batch * hidden {
            out.push(pseudo_weight(&mut state));
        }
        out
    }

    #[test]
    fn gfx1151_default_split_is_two_scheduler_thirty_eight_worker() {
        let config = CuSplitConfig::gfx1151_default();
        let allocation = CuSplitAllocation::compute(&config).unwrap();
        assert_eq!(allocation.total_cus, 40);
        assert_eq!(allocation.scheduler_cus, 2);
        assert_eq!(allocation.worker_cus, 38);
        assert_eq!(allocation.reserved_media_audio_cus, 0);
        assert_eq!(allocation.lanes.len(), 3);
        assert_eq!(allocation.lanes[0].id, SCHEDULER_QUEUE);
        assert_eq!(allocation.lanes[0].partition, QueuePartition::Scheduler);
        assert_eq!(allocation.lanes[0].cu_budget, 2);
        assert_eq!(allocation.lanes[1].id, WORKER_QUEUE);
        assert_eq!(allocation.lanes[1].partition, QueuePartition::Worker);
        assert_eq!(allocation.lanes[1].cu_budget, 38);
        assert_eq!(allocation.lanes[2].id, MEDIA_AUDIO_QUEUE);
        assert_eq!(allocation.lanes[2].partition, QueuePartition::MediaAudio);
        assert_eq!(allocation.lanes[2].cu_budget, 0);

        let graph = plan_decode_cu_split(&config, 4, &spec_for(vec![0, 1, 3], true)).unwrap();
        assert!(graph.checked);
        assert_eq!(graph.allocation, allocation);
        check_magos_acyclic(&graph).unwrap();
    }

    #[test]
    fn colocated_audio_reserves_worker_cus_first() {
        let config = CuSplitConfig::gfx1151_default().with_reserved_media_audio(8);
        let allocation = CuSplitAllocation::compute(&config).unwrap();
        assert_eq!(allocation.total_cus, 40);
        assert_eq!(allocation.scheduler_cus, 2);
        assert_eq!(allocation.worker_cus, 30);
        assert_eq!(allocation.reserved_media_audio_cus, 8);
        assert_eq!(allocation.lanes[2].cu_budget, 8);
        assert_eq!(
            allocation.scheduler_cus + allocation.worker_cus + allocation.reserved_media_audio_cus,
            allocation.total_cus
        );
    }

    #[test]
    fn infeasible_audio_reservation_is_rejected() {
        let config = CuSplitConfig::gfx1151_default().with_reserved_media_audio(37);
        let err = CuSplitAllocation::compute(&config).unwrap_err();
        assert_eq!(
            err,
            PersistentDecodeError::InsufficientCus {
                total_cus: 40,
                scheduler_cus: 2,
                min_worker_cus: 2,
                reserved_media_audio_cus: 37,
                required_cus: 41,
            }
        );

        let overflow = CuSplitConfig::gfx1151_default().with_reserved_media_audio(u32::MAX);
        assert!(matches!(
            CuSplitAllocation::compute(&overflow).unwrap_err(),
            PersistentDecodeError::CuBudgetOverflow { .. }
        ));
    }

    #[test]
    fn prefill_batches_are_rejected_and_decode_batches_accepted() {
        let config = CuSplitConfig::gfx1151_default();
        let spec = spec_for(vec![0, 1], true);
        let err = plan_decode_cu_split(&config, 16, &spec).unwrap_err();
        assert_eq!(
            err,
            PersistentDecodeError::PrefillRejected {
                batch: 16,
                max_decode_batch: 8,
            }
        );
        for batch in [1usize, 4, 8] {
            let graph = plan_decode_cu_split(&config, batch, &spec).unwrap();
            assert_eq!(graph.batch, batch as u32);
            assert!(graph.checked);
            check_magos_acyclic(&graph).unwrap();
        }
        assert_eq!(
            plan_decode_cu_split(&config, 0, &spec).unwrap_err(),
            PersistentDecodeError::EmptyBatch
        );
    }

    fn single_lane_allocation(
        queue: u16,
        partition: QueuePartition,
        capacity: u32,
    ) -> CuSplitAllocation {
        CuSplitAllocation {
            total_cus: 8,
            scheduler_cus: 0,
            worker_cus: 8,
            reserved_media_audio_cus: 0,
            lanes: vec![QueueLane {
                id: QueueId(queue),
                partition,
                cu_budget: 8,
                capacity,
            }],
        }
    }

    #[test]
    fn magos_rejects_two_node_data_cycle_with_exact_path() {
        let nodes = vec![worker_node(0, 1, vec![1]), worker_node(1, 1, vec![0])];
        let allocation = single_lane_allocation(1, QueuePartition::Worker, 16);
        let mut graph = PersistentTaskGraph::new(1, allocation, DEFAULT_MAX_GRID_DIM, nodes);
        let err = check_magos_acyclic(&graph).unwrap_err();
        assert_eq!(
            err,
            MagosCycleError::DataCycle {
                path: vec![TaskId(0), TaskId(1), TaskId(0)],
            }
        );
        assert!(graph.verify().is_err());
        assert!(!graph.checked);
    }

    #[test]
    fn magos_rejects_three_hop_and_self_loop_data_cycles() {
        let allocation = single_lane_allocation(1, QueuePartition::Worker, 16);
        let nodes = vec![
            worker_node(0, 1, vec![2]),
            worker_node(1, 1, vec![0]),
            worker_node(2, 1, vec![1]),
        ];
        let graph = PersistentTaskGraph::new(1, allocation.clone(), DEFAULT_MAX_GRID_DIM, nodes);
        assert_eq!(
            check_magos_acyclic(&graph).unwrap_err(),
            MagosCycleError::DataCycle {
                path: vec![TaskId(0), TaskId(1), TaskId(2), TaskId(0)],
            }
        );

        let self_loop = vec![worker_node(5, 1, vec![5])];
        let graph = PersistentTaskGraph::new(1, allocation, DEFAULT_MAX_GRID_DIM, self_loop);
        assert_eq!(
            check_magos_acyclic(&graph).unwrap_err(),
            MagosCycleError::DataCycle {
                path: vec![TaskId(5), TaskId(5)],
            }
        );
    }

    #[test]
    fn magos_rejects_cross_queue_wait_signal_cycles() {
        let allocation = worker_lanes(&[0, 1, 2]);
        let two_queue_nodes = vec![
            worker_node(0, 1, vec![]),
            worker_node(1, 0, vec![0]),
            worker_node(2, 1, vec![1]),
        ];
        let graph =
            PersistentTaskGraph::new(1, allocation.clone(), DEFAULT_MAX_GRID_DIM, two_queue_nodes);
        assert_eq!(
            check_magos_acyclic(&graph).unwrap_err(),
            MagosCycleError::QueueWaitCycle {
                path: vec![QueueId(0), QueueId(1), QueueId(0)],
            }
        );

        let three_queue_nodes = vec![
            worker_node(0, 1, vec![]),
            worker_node(1, 0, vec![0]),
            worker_node(2, 2, vec![1]),
            worker_node(3, 1, vec![2]),
        ];
        let graph = PersistentTaskGraph::new(
            1,
            allocation.clone(),
            DEFAULT_MAX_GRID_DIM,
            three_queue_nodes,
        );
        assert_eq!(
            check_magos_acyclic(&graph).unwrap_err(),
            MagosCycleError::QueueWaitCycle {
                path: vec![QueueId(0), QueueId(1), QueueId(2), QueueId(0)],
            }
        );

        let self_wait_nodes = vec![worker_node(0, 0, vec![])];
        let graph = PersistentTaskGraph::new(1, allocation, DEFAULT_MAX_GRID_DIM, self_wait_nodes)
            .with_explicit_queue_wait(QueueId(0), QueueId(0));
        assert_eq!(
            check_magos_acyclic(&graph).unwrap_err(),
            MagosCycleError::QueueWaitCycle {
                path: vec![QueueId(0), QueueId(0)],
            }
        );
    }

    #[test]
    fn magos_rejects_duplicate_ids_dangling_deps_and_queue_overflow() {
        let allocation = single_lane_allocation(0, QueuePartition::Worker, 1);
        let duplicate = vec![worker_node(0, 0, vec![]), worker_node(0, 0, vec![])];
        let graph =
            PersistentTaskGraph::new(1, allocation.clone(), DEFAULT_MAX_GRID_DIM, duplicate);
        assert_eq!(
            check_magos_acyclic(&graph).unwrap_err(),
            MagosCycleError::DuplicateTaskId { task_id: TaskId(0) }
        );

        let dangling = vec![worker_node(0, 0, vec![9])];
        let graph = PersistentTaskGraph::new(1, allocation.clone(), DEFAULT_MAX_GRID_DIM, dangling);
        assert_eq!(
            check_magos_acyclic(&graph).unwrap_err(),
            MagosCycleError::UnknownDependency {
                task_id: TaskId(0),
                missing_dep: TaskId(9),
            }
        );

        let overflow = vec![worker_node(0, 0, vec![]), worker_node(1, 0, vec![0])];
        let graph = PersistentTaskGraph::new(1, allocation, DEFAULT_MAX_GRID_DIM, overflow);
        assert_eq!(
            check_magos_acyclic(&graph).unwrap_err(),
            MagosCycleError::QueueCapacityOverflow {
                queue: QueueId(0),
                tasks: 2,
                capacity: 1,
            }
        );

        let media_allocation = CuSplitAllocation::compute(
            &CuSplitConfig::gfx1151_default().with_reserved_media_audio(4),
        )
        .unwrap();
        let media_misuse = vec![PersistentTaskNode {
            id: TaskId(0),
            kind: TaskNodeKind::GateUpExpert,
            queue: MEDIA_AUDIO_QUEUE,
            deps: vec![],
            expert_id: 0,
            groups: [1, 1, 1],
            cu_slot: 0,
            flags: 0,
            byte_offset: 0,
            byte_len: 64,
        }];
        let graph =
            PersistentTaskGraph::new(1, media_allocation, DEFAULT_MAX_GRID_DIM, media_misuse);
        assert!(matches!(
            check_magos_acyclic(&graph).unwrap_err(),
            MagosCycleError::QueuePartitionMismatch { .. }
        ));
    }

    #[test]
    fn magos_accepts_diamond_dag_and_multi_queue_producer_consumer() {
        let allocation = single_lane_allocation(0, QueuePartition::Worker, 16);
        let diamond = vec![
            worker_node(0, 0, vec![]),
            worker_node(1, 0, vec![0]),
            worker_node(2, 0, vec![0]),
            worker_node(3, 0, vec![1, 2]),
        ];
        let mut graph = PersistentTaskGraph::new(1, allocation, DEFAULT_MAX_GRID_DIM, diamond);
        let schedule = graph.verify().unwrap();
        assert_eq!(
            schedule.order,
            vec![TaskId(0), TaskId(1), TaskId(2), TaskId(3)]
        );
        assert_eq!(
            schedule.node_waves,
            vec![
                (TaskId(0), 0),
                (TaskId(1), 1),
                (TaskId(2), 1),
                (TaskId(3), 2),
            ]
        );
        assert_eq!(schedule.queue_wave_depths, vec![(QueueId(0), 3)]);

        let allocation = CuSplitAllocation::compute(&CuSplitConfig::gfx1151_default()).unwrap();
        let nodes = vec![
            PersistentTaskNode {
                id: TaskId(0),
                kind: TaskNodeKind::QueueDispatch,
                queue: SCHEDULER_QUEUE,
                deps: vec![],
                expert_id: NO_EXPERT,
                groups: [1, 1, 1],
                cu_slot: 0,
                flags: TaskNodeKind::QueueDispatch.default_flags(),
                byte_offset: 0,
                byte_len: 64,
            },
            PersistentTaskNode {
                id: TaskId(1),
                kind: TaskNodeKind::Router,
                queue: WORKER_QUEUE,
                deps: vec![TaskId(0)],
                expert_id: NO_EXPERT,
                groups: [1, 1, 1],
                cu_slot: 0,
                flags: TaskNodeKind::Router.default_flags(),
                byte_offset: 256,
                byte_len: 64,
            },
        ];
        let mut graph = PersistentTaskGraph::new(1, allocation, DEFAULT_MAX_GRID_DIM, nodes);
        let schedule = graph.verify().unwrap();
        assert_eq!(schedule.order, vec![TaskId(0), TaskId(1)]);
        assert_eq!(
            schedule.queue_wave_depths,
            vec![(QueueId(0), 1), (QueueId(1), 2)]
        );
    }

    #[test]
    fn indirect_abi_layout_and_le_round_trip() {
        assert_eq!(
            std::mem::size_of::<IndirectDispatchCmd>(),
            INDIRECT_CMD_SIZE
        );
        assert_eq!(
            std::mem::size_of::<IndirectTaskHeader>(),
            INDIRECT_TASK_HEADER_SIZE
        );
        assert_eq!(
            std::mem::offset_of!(IndirectDispatchCmd, group_count_x),
            INDIRECT_CMD_OFFSET_X
        );
        assert_eq!(
            std::mem::offset_of!(IndirectDispatchCmd, group_count_y),
            INDIRECT_CMD_OFFSET_Y
        );
        assert_eq!(
            std::mem::offset_of!(IndirectDispatchCmd, group_count_z),
            INDIRECT_CMD_OFFSET_Z
        );
        assert_eq!(
            std::mem::offset_of!(IndirectTaskHeader, task_id),
            INDIRECT_HEADER_OFFSET_TASK_ID
        );
        assert_eq!(
            std::mem::offset_of!(IndirectTaskHeader, queue_id),
            INDIRECT_HEADER_OFFSET_QUEUE_ID
        );
        assert_eq!(
            std::mem::offset_of!(IndirectTaskHeader, node_kind),
            INDIRECT_HEADER_OFFSET_NODE_KIND
        );
        assert_eq!(
            std::mem::offset_of!(IndirectTaskHeader, expert_id),
            INDIRECT_HEADER_OFFSET_EXPERT_ID
        );
        assert_eq!(
            std::mem::offset_of!(IndirectTaskHeader, dep_count),
            INDIRECT_HEADER_OFFSET_DEP_COUNT
        );
        assert_eq!(
            std::mem::offset_of!(IndirectTaskHeader, dep_offset),
            INDIRECT_HEADER_OFFSET_DEP_OFFSET
        );
        assert_eq!(
            std::mem::offset_of!(IndirectTaskHeader, cu_slot),
            INDIRECT_HEADER_OFFSET_CU_SLOT
        );
        assert_eq!(
            std::mem::offset_of!(IndirectTaskHeader, flags),
            INDIRECT_HEADER_OFFSET_FLAGS
        );
        assert_eq!(
            std::mem::offset_of!(IndirectTaskHeader, byte_offset),
            INDIRECT_HEADER_OFFSET_BYTE_OFFSET
        );
        assert_eq!(
            std::mem::offset_of!(IndirectTaskHeader, byte_len),
            INDIRECT_HEADER_OFFSET_BYTE_LEN
        );
        let cmd = IndirectDispatchCmd::new(0x1122_3344, 0x5566_7788, 0x99aa_bbcc);
        let bytes = cmd.to_le_bytes();
        assert_eq!(&bytes[0..4], &0x1122_3344u32.to_le_bytes());
        assert_eq!(&bytes[4..8], &0x5566_7788u32.to_le_bytes());
        assert_eq!(&bytes[8..12], &0x99aa_bbccu32.to_le_bytes());
        assert_eq!(IndirectDispatchCmd::decode_le_bytes(&bytes).unwrap(), cmd);
        assert_eq!(
            IndirectDispatchCmd::decode_le_bytes(&bytes[..11]).unwrap_err(),
            DispatchBuildError::InvalidEncodedLength {
                expected: INDIRECT_CMD_SIZE,
                actual: 11,
            }
        );

        let header = IndirectTaskHeader {
            task_id: 7,
            queue_id: 1,
            node_kind: TaskNodeKind::DownExpert.tag(),
            expert_id: 3,
            dep_count: 2,
            dep_offset: 9,
            cu_slot: 5,
            flags: FLAG_DECODE_ONLY | FLAG_PERSISTENT_GRAPH,
            byte_offset: 0x0102_0304_0506_0708,
            byte_len: 0x1112_1314_1516_1718,
        };
        let bytes = header.to_le_bytes();
        assert_eq!(&bytes[32..40], &header.byte_offset.to_le_bytes());
        assert_eq!(&bytes[40..48], &header.byte_len.to_le_bytes());
        assert_eq!(IndirectTaskHeader::decode_le_bytes(&bytes).unwrap(), header);
        let mut bad_tag = bytes;
        bad_tag[8..12].copy_from_slice(&99u32.to_le_bytes());
        assert_eq!(
            IndirectTaskHeader::decode_le_bytes(&bad_tag).unwrap_err(),
            DispatchBuildError::InvalidNodeKindTag { tag: 99 }
        );
    }

    fn valid_checked_graph() -> PersistentTaskGraph {
        let config = CuSplitConfig::gfx1151_default();
        plan_decode_cu_split(&config, 4, &spec_for(vec![0, 1, 2], true)).unwrap()
    }

    #[test]
    fn indirect_builder_validates_dims_offsets_unchecked_and_cycles() {
        let graph = valid_checked_graph();
        let table = build_indirect_dispatch_table(&graph).unwrap();
        assert_eq!(table.commands.len(), graph.nodes.len());
        assert_eq!(table.headers.len(), graph.nodes.len());
        assert_eq!(
            table.buffer.len(),
            table.commands.len() * INDIRECT_CMD_SIZE
                + table.headers.len() * INDIRECT_TASK_HEADER_SIZE
                + table.dependency_ids.len() * 4
        );
        for (i, header) in table.headers.iter().enumerate() {
            assert!(table.commands[i].group_count_x >= 1);
            assert!(table.commands[i].group_count_y >= 1);
            assert!(table.commands[i].group_count_z >= 1);
            assert!(
                header.dep_offset as usize + header.dep_count as usize
                    <= table.dependency_ids.len()
            );
        }

        let mut unchecked = graph.clone();
        unchecked.checked = false;
        assert_eq!(
            build_indirect_dispatch_table(&unchecked).unwrap_err(),
            DispatchBuildError::UncheckedGraph
        );

        let mut zero_dim = graph.clone();
        zero_dim.nodes[1].groups = [0, 1, 1];
        let err = build_indirect_dispatch_table(&zero_dim).unwrap_err();
        assert!(matches!(
            err,
            DispatchBuildError::ZeroGridDimension {
                task_id: TaskId(1),
                axis: 0
            }
        ));

        let mut too_large = graph.clone();
        too_large.max_grid_dim = 1;
        too_large.nodes[1].groups = [2, 1, 1];
        let err = build_indirect_dispatch_table(&too_large).unwrap_err();
        assert!(matches!(
            err,
            DispatchBuildError::GridDimensionTooLarge {
                task_id: TaskId(1),
                axis: 0,
                value: 2,
                max_grid_dim: 1
            }
        ));

        let mut overflow = graph.clone();
        overflow.nodes[0].byte_offset = u64::MAX;
        overflow.nodes[0].byte_len = 1;
        assert_eq!(
            build_indirect_dispatch_table(&overflow).unwrap_err(),
            DispatchBuildError::OffsetOverflow {
                task_id: TaskId(0),
                byte_offset: u64::MAX,
                byte_len: 1,
            }
        );

        let allocation = single_lane_allocation(0, QueuePartition::Worker, 16);
        let nodes = vec![worker_node(0, 0, vec![1]), worker_node(1, 0, vec![0])];
        let mut cyclic = PersistentTaskGraph::new(1, allocation, DEFAULT_MAX_GRID_DIM, nodes);
        assert!(cyclic.verify().is_err());
        cyclic.checked = true;
        let err = build_indirect_dispatch_table(&cyclic).unwrap_err();
        assert!(matches!(
            err,
            DispatchBuildError::GraphInvalid(MagosCycleError::DataCycle { .. })
        ));
    }

    #[test]
    fn simulation_parity_matches_direct_reference_for_multi_expert_batches() {
        let config = CuSplitConfig::gfx1151_default();
        for batch in [1usize, 4, 8] {
            let model = ReferenceMoe::deterministic(4, 3, 8, 2, true, 0x1234_5678 + batch as u64);
            let input = deterministic_input(batch, model.hidden_size, 0xdead_beef + batch as u64);
            let active_experts = model.required_experts(&input, batch);
            assert!(!active_experts.is_empty());
            let spec = DecodePlanSpec {
                hidden_size: model.hidden_size as u32,
                intermediate_size: model.intermediate_size as u32,
                n_experts: model.n_experts as u32,
                top_k: model.top_k as u32,
                active_experts,
                include_shared_expert: model.include_shared_expert,
            };
            let graph = plan_decode_cu_split(&config, batch, &spec).unwrap();
            let schedule = check_magos_acyclic(&graph).unwrap();
            assert_eq!(schedule.order.len(), graph.nodes.len());
            let report = simulate_persistent_decode_graph(&graph, &model, &input).unwrap();
            assert_eq!(report.output.len(), batch * model.hidden_size);
            assert!(
                report.max_abs_err <= 1e-6,
                "batch={batch} err={}",
                report.max_abs_err
            );
            assert_eq!(report.max_abs_err, 0.0);
            assert_eq!(report.output, report.reference_output);
        }
    }

    #[test]
    fn descriptor_buffers_are_byte_deterministic() {
        let graph_a = valid_checked_graph();
        let graph_b = valid_checked_graph();
        assert_eq!(graph_a, graph_b);
        let table_a = build_indirect_dispatch_table(&graph_a).unwrap();
        let table_b = build_indirect_dispatch_table(&graph_b).unwrap();
        assert_eq!(table_a, table_b);
        assert_eq!(table_a.as_bytes(), table_b.as_bytes());

        let config = CuSplitConfig::gfx1151_default();
        let spec = spec_for(vec![0, 1, 2], true);
        let planned_a = plan_decode_cu_split(&config, 4, &spec).unwrap();
        let planned_b = plan_decode_cu_split(&config, 4, &spec).unwrap();
        let table_c = build_indirect_dispatch_table(&planned_a).unwrap();
        let table_d = build_indirect_dispatch_table(&planned_b).unwrap();
        assert_eq!(table_c.as_bytes(), table_d.as_bytes());
        assert_eq!(table_c, table_a);
    }

    #[test]
    fn selector_chooses_persistent_only_for_valid_decode_graph() {
        let cfg = CuSplitConfig::gfx1151_default();
        let spec = spec_for(vec![0, 1, 2], true);
        let path = select_decode_execution_path(&cfg, 4, true, &spec);
        assert_eq!(path, PersistentDecodeExecutionPath::PersistentMegakernel);
        assert!(path.is_persistent());
        assert_eq!(path.as_str(), "PersistentMegakernel");
        assert!(path.fallback_reason().is_none());

        let prefill = select_decode_execution_path(&cfg, 4, false, &spec);
        assert!(!prefill.is_persistent());
        assert!(matches!(
            prefill,
            PersistentDecodeExecutionPath::StandardDecodeFallback { .. }
        ));
        assert!(prefill.fallback_reason().unwrap().contains("decode-only"));

        let oversize = select_decode_execution_path(&cfg, 9, true, &spec);
        assert!(
            oversize
                .fallback_reason()
                .unwrap()
                .contains("prefill_batch_rejected")
        );

        let bad_cu_cfg = CuSplitConfig::gfx1151_default().with_reserved_media_audio(37);
        let no_cus = select_decode_execution_path(&bad_cu_cfg, 4, true, &spec);
        assert!(
            no_cus
                .fallback_reason()
                .unwrap()
                .contains("cu_split_rejected")
        );
    }

    #[test]
    fn selector_telemetry_tracks_counters_and_line() {
        let selector = PersistentDecodeSelector::new();
        let cfg = CuSplitConfig::gfx1151_default().with_reserved_media_audio(4);
        let spec = spec_for(vec![0, 1, 2], true);
        assert!(selector.select(&cfg, 4, true, &spec).is_persistent());
        let snap = selector.snapshot();
        assert_eq!(snap.selected_persistent, 1);
        assert_eq!(snap.selected_fallback, 0);
        assert_eq!(snap.worker_cus, 34);
        assert_eq!(snap.scheduler_cus, 2);
        assert_eq!(snap.reserved_media_cus, 4);
        assert!(snap.total_tasks > 0);
        assert!(snap.max_wave_depth > 0);

        let _ = selector.select(&cfg, 4, false, &spec);
        let _ = selector.select(&cfg, 9, true, &spec);
        let bad_cu_cfg = CuSplitConfig::gfx1151_default().with_reserved_media_audio(37);
        let _ = selector.select(&bad_cu_cfg, 4, true, &spec);
        selector.telemetry().record_rejected_cycle();
        let snap = selector.snapshot();
        assert_eq!(snap.selected_persistent, 1);
        assert_eq!(snap.selected_fallback, 3);
        assert_eq!(snap.rejected_prefill, 2);
        assert_eq!(snap.rejected_cus, 1);
        assert_eq!(snap.rejected_cycle, 1);

        let line = selector.telemetry_line();
        assert!(line.starts_with("[dubu-persistent-decode] "));
        for field in [
            "selected_persistent=1",
            "selected_fallback=3",
            "rejected_prefill=2",
            "rejected_cycle=1",
            "rejected_cus=1",
            "worker_cus=34",
            "scheduler_cus=2",
            "reserved_media_cus=4",
            "total_tasks=",
            "max_wave_depth=",
        ] {
            assert!(line.contains(field), "missing {field} in {line}");
        }
        assert!(persistent_decode_profile_enabled_from_lookup(|key| {
            (key == "DUBU_PERSISTENT_DECODE_PROFILE").then(|| "1".to_owned())
        }));
        assert!(!persistent_decode_profile_enabled_from_lookup(|_| None));
        selector.telemetry().reset();
        assert_eq!(
            selector.snapshot(),
            PersistentDecodeProfileSnapshot::default()
        );
    }

    #[test]
    fn profile_probe_is_deterministic_and_json_friendly() {
        let first = run_persistent_decode_profile_probe(4, 8, 2, 4);
        let second = run_persistent_decode_profile_probe(4, 8, 2, 4);
        assert_eq!(first, second);
        assert_eq!(first.selected_path, "PersistentMegakernel");
        assert_eq!(first.selected_persistent, 1);
        assert_eq!(first.selected_fallback, 0);
        assert_eq!(first.worker_cus, 34);
        assert_eq!(first.scheduler_cus, 2);
        assert_eq!(first.reserved_media_cus, 4);
        assert!(first.total_tasks > 0);
        assert!(first.max_wave_depth > 0);
        assert_eq!(first.hidden_size, PERSISTENT_DECODE_PROBE_HIDDEN_SIZE);
        assert_eq!(
            first.intermediate_size,
            PERSISTENT_DECODE_PROBE_INTERMEDIATE_SIZE
        );
        let json = serde_json::to_string(&first).unwrap();
        assert!(json.contains("\"selected_path\":\"PersistentMegakernel\""));

        let prefill = run_persistent_decode_profile_probe(16, 8, 2, 4);
        assert_eq!(prefill.selected_path, "StandardDecodeFallback");
        assert_eq!(prefill.rejected_prefill, 1);
        assert!(prefill.fallback_reason.is_some());
    }
}
