//! Hardware, queue, timeline fence, NPU `CompiledSubgraph`, dual-path storage I/O,
//! transport, and read-only `.dubu` `ShardBacking` abstractions.
//!
//! No hardcoded tier rankings (`GPU > CPU > SSD`) belong in this crate.

#![forbid(unsafe_code)]

pub mod progress;
pub mod shard_backing;
pub mod storage;
pub mod subgraph;
pub mod transport;

pub use progress::{ComputeDevice, HalError, HalProgress, Queue, QueueKind};
pub use shard_backing::{ShardBacking, ShardObjectDescriptor, catalog_shard_entries};
pub use storage::{
    DualPathStorageBackend, SequentialLbaAllocator, StorageCapabilities, StorageIoBackend,
    StorageIoCompletion, StorageIoOp, StoragePathKind,
};
pub use subgraph::{CompiledSubgraph, OpCost, SubgraphContract, SubgraphRegistry};
pub use transport::{TransportBackend, TransportCapabilities, TransportCompletion};

#[cfg(test)]
mod tests;
