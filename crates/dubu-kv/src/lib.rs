//! Paged KV cache (`f16`, `q8`, `q4`, `k4v3`, `k4v2`) and sequence compaction.

mod compact;
mod paged;
pub mod sparse_ssd;
mod spill;
#[cfg(test)]
mod tests;
mod types;
mod write_tracker;

pub use compact::{KvCompactionPolicy, KvCompactionReport, KvCompactionStats, KvRopeShiftSpec};
pub use paged::PagedKvCache;
pub use sparse_ssd::{
    SparseKvSsdConfig, SparseKvSsdStats, SparseKvSsdStore, SparseLayerReadReq, SparseReadBatch,
    SparseReadSummary,
};
pub use types::{
    KvCacheConfig, KvDType, KvError, KvOffloadStats, KvSsdSpillOptions, LayerKvSpec,
    RecurrentStateSnapshot, Result, SequenceKv,
};

pub(crate) use spill::{LruIndex, SpillFileGuard};
pub(crate) use types::SPILL_FILE_SEQ;
