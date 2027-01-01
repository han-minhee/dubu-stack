use serde::{Deserialize, Serialize};

use crate::objects::key::{ObjectId, ObjectKey, ObjectMutability};

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum LayoutEncoding {
    RowMajor,
    RowQuadSoA,
    GgmlRaw,
    ExpertPackAligned,
    BlockedInt8Tile16x16,
    NpuPackedTile,
    RansCompressed,
    PagedKvRow,
    OpaqueBlob,
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct Representation {
    pub format_code: u16,
    pub layout: LayoutEncoding,
    pub byte_len: u64,
    pub alignment_bytes: u64,
    pub compressed: bool,
}

/// Declares that a progressive refinement plane requires `base_obj` to remain resident.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub struct RefinesDependency {
    pub base_obj: ObjectId,
    pub bit_range: (u8, u8),
}

/// Logical placement unit tracked by `ObjectCatalog`, `PlacementPlanner`, and `ResidencyEngine`.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct PlacementUnit {
    pub id: ObjectId,
    pub key: ObjectKey,
    pub mutability: ObjectMutability,
    pub refines: Option<RefinesDependency>,
    pub representations: Vec<Representation>,
    pub pinned: bool,
    pub hotness: f64,
    pub allow_storage_spill: bool,
}

impl PlacementUnit {
    pub fn new(id: ObjectId, key: ObjectKey, repr: Representation) -> Self {
        let mutability = key.default_mutability();
        let allow_storage_spill = key.default_allow_storage_spill();
        Self {
            id,
            key,
            mutability,
            refines: None,
            representations: vec![repr],
            pinned: false,
            hotness: 1.0,
            allow_storage_spill,
        }
    }

    pub fn primary_byte_len(&self) -> u64 {
        self.representations.first().map_or(0, |r| r.byte_len)
    }
}
