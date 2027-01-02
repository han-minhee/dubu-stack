use crate::core::dtype::{CoreError, DType};
use serde::{Deserialize, Serialize};

pub const DUBU_MAGIC: &[u8; 4] = b"DUBU";
pub const DUBU_FORMAT_VERSION: u32 = 1;
pub const SHARD_ALIGN: usize = 64;
pub const SHARD_SSD_ALIGN: usize = 4096;
pub const SHARD_SSD_EXTENT_ALIGN: usize = 16384;
pub(super) const PREAMBLE_BYTES: usize = 64;
pub(super) const PREAMBLE_VERSION_OFFSET: usize = 4;
pub(super) const PREAMBLE_HEADER_OFF: usize = 8;
pub(super) const PREAMBLE_HEADER_LEN: usize = 16;
pub(super) const PREAMBLE_HEADER_SHA256_START: usize = 24;
pub(super) const PREAMBLE_HEADER_SHA256_END: usize = 56;
/// Storage tier assignment for `.dubu` tensors and progressive planes.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum StorageTier {
    /// Pinned permanently in GPU-accessible UMA memory (64-byte alignment).
    #[default]
    UmaPinned,
    /// Dynamic Clock-LFU UMA cache pool.
    UmaCache,
    /// Cold tail MoE expert cluster on NVMe SSD (4 KiB-aligned coalesced blocks).
    SsdColdTail,
    /// Progressive refinement plane streamed from NVMe SSD when `B >= B*`.
    SsdRefinement,
}
pub(super) fn default_plane_align() -> usize {
    SHARD_ALIGN
}
/// A named sub-buffer (plane) within a quantized or dense tensor stored in a `.dubu` file.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ShardPlane {
    pub plane_name: String,
    pub offset: u64,
    pub byte_len: u64,
    #[serde(default = "default_plane_align")]
    pub align_bytes: usize,
}
/// Metadata descriptor for one tensor inside a `.dubu` file.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ShardTensorEntry {
    pub name: String,
    pub dtype: DType,
    pub shape: Vec<usize>,
    pub padded_rows: usize,
    /// `None` = replicated on all ranks, `Some(0)` = sharded on rows/dim 0, `Some(1)` = sharded on cols/dim 1.
    pub shard_axis: Option<u8>,
    #[serde(default)]
    pub storage_tier: StorageTier,
    #[serde(default)]
    pub ssd_tierable: bool,
    #[serde(default)]
    pub expert_cluster_bytes: u64,
    pub planes: Vec<ShardPlane>,
}
impl ShardTensorEntry {
    pub fn total_bytes(&self) -> u64 {
        self.planes
            .iter()
            .fold(0u64, |acc, p| acc.saturating_add(p.byte_len))
    }
}
/// Self-contained JSON header embedded at `header_offset` in `.dubu` files.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ShardHeader {
    #[serde(default)]
    pub format_version: u32,
    #[serde(default)]
    pub min_reader_version: u32,
    pub arch: String,
    pub rank: usize,
    pub world_size: usize,
    pub parallel_mode: String,
    pub recipe: String,
    pub metadata_json: serde_json::Value,
    pub tensors: Vec<ShardTensorEntry>,
}
pub(super) fn cache_err(e: impl std::fmt::Display) -> CoreError {
    CoreError::CacheError(e.to_string())
}

mod paths;
mod reader;
#[cfg(test)]
mod tests;
mod writer;

pub use paths::FileRole;
pub use paths::classify_shard_filename;
pub use paths::engram_filename;
pub use paths::find_engram_path;
pub use paths::is_shard_extension;
pub use paths::resolve_shard_path;
pub use paths::weight_filename;
pub use reader::ShardFile;
pub use reader::ShardPlaneRegion;
pub use reader::ShardPlaneView;
pub use writer::ShardStreamingPlane;
pub use writer::ShardWriter;
