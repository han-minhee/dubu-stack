use crate::objects::{FenceToken, QueueId};
use crate::topo::ComputeNodeId;
use serde::{Deserialize, Serialize};
use thiserror::Error;

#[derive(Debug, Error, Clone, PartialEq, Eq)]
pub enum HalError {
    #[error("unsupported HAL operation: {0}")]
    Unsupported(String),
    #[error("unaligned direct I/O request: offset={offset}, len={len}, required_align={align}")]
    UnalignedIo { offset: u64, len: usize, align: u64 },
    #[error(
        "inline file or sub-block extent cannot use direct/GDS bypass: file_len={file_len}, align={align}"
    )]
    InlineFileBypassRejected { file_len: u64, align: u64 },
    #[error("compiled subgraph shape bucket miss for ({m}, {n}, {k})")]
    SubgraphBucketMiss { m: u32, n: u32, k: u32 },
    #[error("compiled subgraph cache miss (sync compile forbidden on hot path)")]
    CompileCacheMiss,
    #[error("device execution fault: {0}")]
    DeviceFault(String),
    #[error("storage or device I/O error: {0}")]
    Io(String),
    #[error("remote transport disconnected: {0}")]
    TransportDisconnected(String),
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum QueueKind {
    Compute,
    TransferH2D,
    TransferD2H,
    StorageIo,
    Npu,
    RemoteTransport,
}

/// Non-blocking view of monotonic hardware timeline progress per queue.
pub trait HalProgress: Send + Sync {
    fn completed_fence(&self, queue_id: QueueId) -> u64;
    fn submitted_fence(&self, queue_id: QueueId) -> u64;
}

/// Command submission queue emitting strictly monotonic [`FenceToken`] values.
pub trait Queue: Send {
    fn queue_id(&self) -> QueueId;
    fn kind(&self) -> QueueKind;
    fn next_fence(&mut self) -> FenceToken;
    fn record_host_barrier(&mut self) -> Result<FenceToken, HalError>;
}

/// Compute device bound to a [`ComputeNodeId`] in the `ResourceGraph`.
pub trait ComputeDevice: Send + Sync {
    fn compute_node_id(&self) -> ComputeNodeId;
    fn progress(&self) -> &dyn HalProgress;
}
