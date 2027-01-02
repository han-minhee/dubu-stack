//! CU budget split configuration and queue lane identifiers.

use super::graph::PersistentDecodeError;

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
