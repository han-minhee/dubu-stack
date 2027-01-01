//! Paged KV cache (`f16`, `q8`, `q4`, `k4v3`, `k4v2`), radix prefix index, persistence, and compaction.

mod compact;
pub mod gdn_checkpoint;
mod paged;
pub mod persist;
pub mod radix;
pub mod shadow_delta;
pub mod sparse_ssd;
mod spill;
#[cfg(test)]
mod tests;
mod types;
mod write_tracker;

pub use compact::{KvCompactionPolicy, KvCompactionReport, KvCompactionStats, KvRopeShiftSpec};
pub use gdn_checkpoint::{
    GdnCheckpointEntry, GdnCheckpointError, GdnCheckpointRing, GdnStateFormat, GdnStateStats,
    QuantizedGdnState,
};
pub use paged::PagedKvCache;
pub use persist::{
    KV_MANIFEST_FILENAME, KV_MANIFEST_SCHEMA_VERSION, KV_RECURRENT_FILENAME, KV_STORE_FILENAME,
    KvManifest, KvManifestEntry, RecurrentCkptRef, compute_layer_specs_hash,
    compute_model_fingerprint, crc32,
};
pub use radix::RadixPrefixIndex;
pub use shadow_delta::{
    ChunkLandmark, DeltaKvBlock, DeltaKvCache, DeltaKvConfig, DeltaKvError, DeltaKvStats,
    OutlierEntry, OutlierRetention, ReferencePrecision, ReferenceVector, ShadowKvBasis,
    ShadowKvCache, ShadowKvConfig, ShadowKvError, ShadowKvStats,
};
pub use sparse_ssd::{
    SparseKvSsdConfig, SparseKvSsdStats, SparseKvSsdStore, SparseLayerReadReq, SparseReadBatch,
    SparseReadSummary,
};
pub use types::{
    EvictionClass, KvCacheConfig, KvDType, KvError, KvOffloadStats, KvPersistOptions,
    KvPersistStats, KvSsdSpillOptions, LayerKvSpec, PrefixCostModel, PrefixKey, PrefixMatchInfo,
    RecurrentStateSnapshot, Result, SequenceKv, SleepLevel, SleepReport, SleepState,
};

pub(crate) use spill::{LruIndex, SpillFileGuard};
pub(crate) use types::SPILL_FILE_SEQ;
