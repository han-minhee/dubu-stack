//! HAL progress, queue, compute device, and two-phase retired staging handle queue for CubeCL.

use std::collections::VecDeque;
use std::sync::Arc;
use std::sync::atomic::{AtomicU64, Ordering};

use dubu_core::hal::{ComputeDevice, HalError, HalProgress, Queue, QueueKind};
use dubu_core::objects::{FenceToken, QueueId};
use dubu_core::topo::ComputeNodeId;

use crate::kernels::Device;

pub const COMPUTE_QUEUE: QueueId = QueueId(0);
pub const TRANSFER_H2D_QUEUE: QueueId = QueueId(1);
pub const TRANSFER_D2H_QUEUE: QueueId = QueueId(2);
const NUM_QUEUES: usize = 3;

/// Monotonic per-queue timeline tracker bridging CubeCL synchronous readbacks and `dubu-hal`.
#[derive(Debug)]
pub struct CubeclHalProgress {
    submitted: [AtomicU64; NUM_QUEUES],
    completed: [AtomicU64; NUM_QUEUES],
}

impl Default for CubeclHalProgress {
    fn default() -> Self {
        Self::new()
    }
}

impl CubeclHalProgress {
    pub const fn new() -> Self {
        Self {
            submitted: [AtomicU64::new(0), AtomicU64::new(0), AtomicU64::new(0)],
            completed: [AtomicU64::new(0), AtomicU64::new(0), AtomicU64::new(0)],
        }
    }

    pub fn advance_submitted(&self, queue_id: QueueId) -> FenceToken {
        let idx = queue_id.0 as usize;
        if idx >= NUM_QUEUES {
            return FenceToken { queue_id, value: 0 };
        }
        let value = self.submitted[idx].fetch_add(1, Ordering::AcqRel) + 1;
        FenceToken { queue_id, value }
    }

    pub fn mark_completed(&self, token: FenceToken) {
        let idx = token.queue_id.0 as usize;
        if idx < NUM_QUEUES {
            self.completed[idx].fetch_max(token.value, Ordering::AcqRel);
        }
    }

    /// Advance completed timelines on all queues up to each queue's last submitted fence.
    ///
    /// Safe after a host-visible CubeCL synchronization point (`Device::sync` or `read_one`).
    pub fn mark_all_completed_up_to_submitted(&self) {
        for i in 0..NUM_QUEUES {
            let s = self.submitted[i].load(Ordering::Acquire);
            self.completed[i].fetch_max(s, Ordering::AcqRel);
        }
    }
}

impl HalProgress for CubeclHalProgress {
    fn completed_fence(&self, queue_id: QueueId) -> u64 {
        let idx = queue_id.0 as usize;
        if idx < NUM_QUEUES {
            self.completed[idx].load(Ordering::Acquire)
        } else {
            0
        }
    }

    fn submitted_fence(&self, queue_id: QueueId) -> u64 {
        let idx = queue_id.0 as usize;
        if idx < NUM_QUEUES {
            self.submitted[idx].load(Ordering::Acquire)
        } else {
            0
        }
    }
}

/// Queue facade over a CubeCL [`Device`] emitting monotonic [`FenceToken`] values.
pub struct CubeclQueue {
    queue_id: QueueId,
    kind: QueueKind,
    dev: Device,
    progress: Arc<CubeclHalProgress>,
}

impl CubeclQueue {
    pub fn new(dev: Device, kind: QueueKind, progress: Arc<CubeclHalProgress>) -> Self {
        let queue_id = match kind {
            QueueKind::TransferH2D => TRANSFER_H2D_QUEUE,
            QueueKind::TransferD2H => TRANSFER_D2H_QUEUE,
            _ => COMPUTE_QUEUE,
        };
        Self {
            queue_id,
            kind,
            dev,
            progress,
        }
    }
}

impl Queue for CubeclQueue {
    fn queue_id(&self) -> QueueId {
        self.queue_id
    }

    fn kind(&self) -> QueueKind {
        self.kind
    }

    fn next_fence(&mut self) -> FenceToken {
        self.progress.advance_submitted(self.queue_id)
    }

    fn record_host_barrier(&mut self) -> std::result::Result<FenceToken, HalError> {
        self.dev
            .sync()
            .map_err(|e| HalError::DeviceFault(e.to_string()))?;
        let token = self.progress.advance_submitted(self.queue_id);
        self.progress.mark_all_completed_up_to_submitted();
        Ok(token)
    }
}

/// [`ComputeDevice`] handle pairing a `ResourceGraph` [`ComputeNodeId`] with [`CubeclHalProgress`].
#[derive(Clone)]
pub struct CubeclHalDevice {
    node_id: ComputeNodeId,
    progress: Arc<CubeclHalProgress>,
}

impl CubeclHalDevice {
    pub fn new(node_id: ComputeNodeId, progress: Arc<CubeclHalProgress>) -> Self {
        Self { node_id, progress }
    }
}

impl ComputeDevice for CubeclHalDevice {
    fn compute_node_id(&self) -> ComputeNodeId {
        self.node_id
    }

    fn progress(&self) -> &dyn HalProgress {
        self.progress.as_ref()
    }
}

/// Two-phase retired handle queue holding replaced staging handles alive until their last-use fence completes.
pub struct RetiredHandleQueue<H> {
    items: VecDeque<(H, FenceToken)>,
}

impl<H> Default for RetiredHandleQueue<H> {
    fn default() -> Self {
        Self {
            items: VecDeque::new(),
        }
    }
}

impl<H> RetiredHandleQueue<H> {
    pub fn push_retired(&mut self, handle: H, last_use_fence: FenceToken) {
        self.items.push_back((handle, last_use_fence));
    }

    pub fn len(&self) -> usize {
        self.items.len()
    }

    pub fn is_empty(&self) -> bool {
        self.items.is_empty()
    }

    /// Reclaim all entries whose `last_use_fence` has completed without head-of-line blocking.
    pub fn reclaim(&mut self, progress: &dyn HalProgress) -> usize {
        let before = self.items.len();
        self.items
            .retain(|(_, fence)| progress.completed_fence(fence.queue_id) < fence.value);
        before - self.items.len()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn cubecl_hal_progress_tracks_monotonic_fences_and_barriers() {
        let prog = CubeclHalProgress::new();
        assert_eq!(prog.submitted_fence(COMPUTE_QUEUE), 0);
        assert_eq!(prog.completed_fence(COMPUTE_QUEUE), 0);

        let f1 = prog.advance_submitted(COMPUTE_QUEUE);
        let f2 = prog.advance_submitted(COMPUTE_QUEUE);
        let h1 = prog.advance_submitted(TRANSFER_H2D_QUEUE);
        assert_eq!(f1.value, 1);
        assert_eq!(f2.value, 2);
        assert_eq!(h1.value, 1);
        assert_eq!(prog.submitted_fence(COMPUTE_QUEUE), 2);
        assert_eq!(prog.submitted_fence(TRANSFER_H2D_QUEUE), 1);

        // Completion never moves backwards even if signaled out of order.
        prog.mark_completed(f2);
        prog.mark_completed(f1);
        assert_eq!(prog.completed_fence(COMPUTE_QUEUE), 2);
        assert_eq!(prog.completed_fence(TRANSFER_H2D_QUEUE), 0);

        prog.mark_all_completed_up_to_submitted();
        assert_eq!(prog.completed_fence(TRANSFER_H2D_QUEUE), 1);
        assert_eq!(prog.completed_fence(TRANSFER_D2H_QUEUE), 0);
    }

    #[test]
    fn retired_staging_handles_wait_until_last_use_fence_completes() {
        let prog = CubeclHalProgress::new();
        let mut rq: RetiredHandleQueue<&'static str> = RetiredHandleQueue::default();

        let h1 = prog.advance_submitted(TRANSFER_H2D_QUEUE);
        let c1 = prog.advance_submitted(COMPUTE_QUEUE);
        rq.push_retired("slot-a", h1);
        rq.push_retired("slot-b", c1);
        assert_eq!(rq.len(), 2);

        // Nothing completed yet -> both handles stay alive.
        assert_eq!(rq.reclaim(&prog), 0);
        assert_eq!(rq.len(), 2);

        // Only H2D completed -> slot-a reclaims, slot-b remains pinned.
        prog.mark_completed(h1);
        assert_eq!(rq.reclaim(&prog), 1);
        assert_eq!(rq.len(), 1);

        // Compute completed -> slot-b reclaims cleanly.
        prog.mark_completed(c1);
        assert_eq!(rq.reclaim(&prog), 1);
        assert_eq!(rq.len(), 0);
    }
}
