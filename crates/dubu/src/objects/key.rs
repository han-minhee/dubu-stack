use serde::{Deserialize, Serialize};

#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize)]
#[serde(transparent)]
pub struct ObjectId(pub u64);

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum ObjectMutability {
    Immutable,
    MutableSingleWriter,
    Ephemeral,
}

/// Logical identity key decoupled from physical domain replicas (Table 7 artifact classes).
#[derive(Debug, Clone, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize)]
#[serde(tag = "kind", rename_all = "snake_case")]
pub enum ObjectKey {
    DenseProjection {
        layer: u16,
        proj_hash: u64,
        tp_rank: u16,
    },
    MoeExpertPack {
        layer: u16,
        expert_id: u32,
    },
    QuantPlane {
        base_obj: ObjectId,
        plane_idx: u8,
        bit_range: (u8, u8),
    },
    KvPrefixBlock {
        prefix_hash: u64,
        layer_group: u16,
    },
    KvActiveTail {
        seq_id: u64,
        block_idx: u32,
    },
    RecurrentCheckpoint {
        seq_id: u64,
        epoch: u64,
        branch_id: u32,
    },
    EphemeralScratch {
        arena_id: u32,
        slot: u32,
    },
    LookupTableChunk {
        table_id: u32,
        chunk_idx: u32,
    },
}

impl ObjectKey {
    pub const fn default_mutability(&self) -> ObjectMutability {
        match self {
            Self::KvActiveTail { .. } => ObjectMutability::MutableSingleWriter,
            Self::EphemeralScratch { .. } => ObjectMutability::Ephemeral,
            Self::DenseProjection { .. }
            | Self::MoeExpertPack { .. }
            | Self::QuantPlane { .. }
            | Self::KvPrefixBlock { .. }
            | Self::RecurrentCheckpoint { .. }
            | Self::LookupTableChunk { .. } => ObjectMutability::Immutable,
        }
    }

    pub const fn default_allow_storage_spill(&self) -> bool {
        !matches!(
            self,
            Self::EphemeralScratch { .. } | Self::KvActiveTail { .. }
        )
    }
}
