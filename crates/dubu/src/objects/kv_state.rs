use crate::topo::AllocDomainId;
use serde::{Deserialize, Serialize};
use thiserror::Error;

#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize)]
#[serde(transparent)]
pub struct QueueId(pub u16);

#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize)]
pub struct FenceToken {
    pub queue_id: QueueId,
    pub value: u64,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub struct InstanceRef {
    pub id: u64,
    pub generation: u32,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum AccessMode {
    ReadShared,
    WriteExclusive,
}

/// Generation-checked lease granting scoped access to a physical instance inside an [`AllocDomainId`].
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub struct Lease {
    pub inst: InstanceRef,
    pub domain: AllocDomainId,
    pub byte_offset: u64,
    pub len: u64,
    pub access: AccessMode,
}

#[derive(Debug, Error, Clone, PartialEq, Eq)]
pub enum KvTransitionError {
    #[error("illegal KV state transition from {from:?} via {action}")]
    IllegalTransition { from: KvState, action: &'static str },
}

/// Strict Copy-on-Write / speculative lifecycle state for KV blocks (RFC TQ6).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub enum KvState {
    Draft,
    Speculative { parent_epoch: u64, branch_id: u32 },
    Committed { epoch: u64 },
    Restoring { target_gen: u32, src: InstanceRef },
    Invalidated,
}

impl KvState {
    /// Only sealed, immutable `Committed` prefix blocks may ever flush to storage.
    pub const fn can_spill_to_storage(&self) -> bool {
        matches!(self, Self::Committed { .. })
    }

    /// Blocks currently `Restoring` or `Invalidated` are never readable.
    pub const fn is_readable(&self, active_gen: u32) -> bool {
        match self {
            Self::Draft | Self::Speculative { .. } | Self::Committed { .. } => true,
            Self::Restoring { target_gen, .. } => {
                let _ = active_gen;
                let _ = target_gen;
                false
            }
            Self::Invalidated => false,
        }
    }

    pub fn branch_speculative(
        &self,
        parent_epoch: u64,
        branch_id: u32,
    ) -> Result<Self, KvTransitionError> {
        match self {
            Self::Draft | Self::Committed { .. } => Ok(Self::Speculative {
                parent_epoch,
                branch_id,
            }),
            other => Err(KvTransitionError::IllegalTransition {
                from: *other,
                action: "branch_speculative",
            }),
        }
    }

    pub fn commit(&self, epoch: u64) -> Result<Self, KvTransitionError> {
        match self {
            Self::Draft | Self::Speculative { .. } => Ok(Self::Committed { epoch }),
            other => Err(KvTransitionError::IllegalTransition {
                from: *other,
                action: "commit",
            }),
        }
    }

    pub fn invalidate(&self) -> Self {
        Self::Invalidated
    }

    pub fn begin_restore(
        &self,
        target_gen: u32,
        src: InstanceRef,
    ) -> Result<Self, KvTransitionError> {
        match self {
            Self::Invalidated | Self::Committed { .. } => Ok(Self::Restoring { target_gen, src }),
            other => Err(KvTransitionError::IllegalTransition {
                from: *other,
                action: "begin_restore",
            }),
        }
    }

    /// Complete an async restore iff `cqe_gen` matches `target_gen`.
    /// Returns `Ok(false)` when a stale CQE arrives after cancellation/rollback.
    pub fn complete_restore(
        &self,
        cqe_gen: u32,
        epoch: u64,
    ) -> Result<(Self, bool), KvTransitionError> {
        match *self {
            Self::Restoring { target_gen, .. } => {
                if cqe_gen == target_gen {
                    Ok((Self::Committed { epoch }, true))
                } else {
                    Ok((*self, false))
                }
            }
            Self::Invalidated => Ok((Self::Invalidated, false)),
            other => Err(KvTransitionError::IllegalTransition {
                from: other,
                action: "complete_restore",
            }),
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub struct RecurrentCheckpointMeta {
    pub seq_id: u64,
    pub epoch: u64,
    pub branch_id: u32,
    pub byte_len: u64,
}
