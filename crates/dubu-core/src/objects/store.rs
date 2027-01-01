use std::collections::{BTreeMap, BTreeSet};

use thiserror::Error;

use crate::objects::key::{ObjectId, ObjectKey};
use crate::objects::kv_state::{KvState, KvTransitionError, RecurrentCheckpointMeta};
use crate::objects::representation::PlacementUnit;

#[derive(Debug, Error, Clone, PartialEq, Eq)]
pub enum ObjectError {
    #[error("duplicate object id {0:?}")]
    DuplicateObject(ObjectId),
    #[error("duplicate object key {0:?}")]
    DuplicateKey(ObjectKey),
    #[error("unknown object id {0:?}")]
    UnknownObject(ObjectId),
    #[error("refinement {obj:?} references missing base object {base:?}")]
    MissingBaseObject { obj: ObjectId, base: ObjectId },
    #[error("refinement dependency cycle involving {0:?}")]
    RefinementCycle(ObjectId),
    #[error("active tail or ephemeral object {0:?} cannot spill to storage")]
    SpillForbidden(ObjectId),
    #[error("KV state transition error: {0}")]
    KvTransition(#[from] KvTransitionError),
}

/// Logical metadata catalog separating identity/dependencies from physical placement.
#[derive(Debug, Default, Clone)]
pub struct ObjectCatalog {
    units: BTreeMap<ObjectId, PlacementUnit>,
    by_key: BTreeMap<ObjectKey, ObjectId>,
    kv_states: BTreeMap<ObjectId, KvState>,
    prefix_refcounts: BTreeMap<u64, u32>,
    speculative_branches: BTreeMap<u32, BTreeSet<ObjectId>>,
    dependents: BTreeMap<ObjectId, BTreeSet<ObjectId>>,
    checkpoints: BTreeMap<(u64, u64, u32), RecurrentCheckpointMeta>,
}

impl ObjectCatalog {
    pub fn new() -> Self {
        Self::default()
    }

    pub fn register(&mut self, unit: PlacementUnit) -> Result<(), ObjectError> {
        if self.units.contains_key(&unit.id) {
            return Err(ObjectError::DuplicateObject(unit.id));
        }
        if self.by_key.contains_key(&unit.key) {
            return Err(ObjectError::DuplicateKey(unit.key));
        }
        if unit.allow_storage_spill && !unit.key.default_allow_storage_spill() {
            return Err(ObjectError::SpillForbidden(unit.id));
        }
        if let Some(ref_dep) = unit.refines {
            if ref_dep.base_obj == unit.id {
                return Err(ObjectError::RefinementCycle(unit.id));
            }
            if !self.units.contains_key(&ref_dep.base_obj) {
                return Err(ObjectError::MissingBaseObject {
                    obj: unit.id,
                    base: ref_dep.base_obj,
                });
            }
            // Guard against indirect cycles (already enforced by insertion order, verified explicitly).
            let mut cursor = Some(ref_dep.base_obj);
            let mut steps = 0usize;
            while let Some(id) = cursor {
                if id == unit.id || steps > self.units.len() {
                    return Err(ObjectError::RefinementCycle(unit.id));
                }
                cursor = self
                    .units
                    .get(&id)
                    .and_then(|u| u.refines.map(|r| r.base_obj));
                steps += 1;
            }
            self.dependents
                .entry(ref_dep.base_obj)
                .or_default()
                .insert(unit.id);
        }

        if let ObjectKey::KvPrefixBlock { prefix_hash, .. } = unit.key {
            *self.prefix_refcounts.entry(prefix_hash).or_insert(0) += 1;
            self.kv_states
                .insert(unit.id, KvState::Committed { epoch: 0 });
        } else if matches!(unit.key, ObjectKey::KvActiveTail { .. }) {
            self.kv_states.insert(unit.id, KvState::Draft);
        }

        self.by_key.insert(unit.key.clone(), unit.id);
        self.units.insert(unit.id, unit);
        Ok(())
    }

    pub fn get(&self, id: ObjectId) -> Option<&PlacementUnit> {
        self.units.get(&id)
    }

    pub fn id_for_key(&self, key: &ObjectKey) -> Option<ObjectId> {
        self.by_key.get(key).copied()
    }

    pub fn units(&self) -> impl Iterator<Item = &PlacementUnit> {
        self.units.values()
    }

    pub fn dependents_of(&self, base: ObjectId) -> impl Iterator<Item = ObjectId> + '_ {
        self.dependents
            .get(&base)
            .into_iter()
            .flat_map(|s| s.iter().copied())
    }

    pub fn kv_state(&self, id: ObjectId) -> Option<KvState> {
        self.kv_states.get(&id).copied()
    }

    pub fn set_kv_state(&mut self, id: ObjectId, next: KvState) -> Result<(), ObjectError> {
        if !self.units.contains_key(&id) {
            return Err(ObjectError::UnknownObject(id));
        }
        if let Some(KvState::Speculative { branch_id, .. }) = self.kv_states.get(&id) {
            let b = *branch_id;
            let mut remove_branch = false;
            if let Some(set) = self.speculative_branches.get_mut(&b) {
                set.remove(&id);
                remove_branch = set.is_empty();
            }
            if remove_branch {
                self.speculative_branches.remove(&b);
            }
        }
        if let KvState::Speculative { branch_id, .. } = next {
            self.speculative_branches
                .entry(branch_id)
                .or_default()
                .insert(id);
        }
        self.kv_states.insert(id, next);
        Ok(())
    }

    /// Atomically invalidate every speculative KV object tagged with `branch_id`.
    pub fn invalidate_branch(&mut self, branch_id: u32) -> Vec<ObjectId> {
        let Some(ids) = self.speculative_branches.remove(&branch_id) else {
            return Vec::new();
        };
        let mut invalidated = Vec::with_capacity(ids.len());
        for id in ids {
            self.kv_states.insert(id, KvState::Invalidated);
            invalidated.push(id);
        }
        invalidated
    }

    pub fn prefix_refcount(&self, prefix_hash: u64) -> u32 {
        self.prefix_refcounts
            .get(&prefix_hash)
            .copied()
            .unwrap_or(0)
    }

    pub fn retain_prefix(&mut self, prefix_hash: u64) {
        *self.prefix_refcounts.entry(prefix_hash).or_insert(0) += 1;
    }

    pub fn release_prefix(&mut self, prefix_hash: u64) -> u32 {
        if let Some(cnt) = self.prefix_refcounts.get_mut(&prefix_hash) {
            *cnt = cnt.saturating_sub(1);
            let out = *cnt;
            if out == 0 {
                self.prefix_refcounts.remove(&prefix_hash);
            }
            out
        } else {
            0
        }
    }

    pub fn register_checkpoint(&mut self, meta: RecurrentCheckpointMeta) {
        self.checkpoints
            .insert((meta.seq_id, meta.epoch, meta.branch_id), meta);
    }

    pub fn checkpoint(
        &self,
        seq_id: u64,
        epoch: u64,
        branch_id: u32,
    ) -> Option<RecurrentCheckpointMeta> {
        self.checkpoints.get(&(seq_id, epoch, branch_id)).copied()
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::objects::representation::{LayoutEncoding, Representation};

    #[test]
    fn speculative_branch_entry_is_pruned_when_last_member_leaves() {
        let mut catalog = ObjectCatalog::new();
        let id = ObjectId(1);
        catalog
            .register(PlacementUnit::new(
                id,
                ObjectKey::KvActiveTail {
                    seq_id: 1,
                    block_idx: 0,
                },
                Representation {
                    format_code: 1,
                    layout: LayoutEncoding::PagedKvRow,
                    byte_len: 4096,
                    alignment_bytes: 4096,
                    compressed: false,
                },
            ))
            .unwrap();
        catalog
            .set_kv_state(
                id,
                KvState::Speculative {
                    parent_epoch: 1,
                    branch_id: 7,
                },
            )
            .unwrap();
        catalog
            .set_kv_state(id, KvState::Committed { epoch: 2 })
            .unwrap();
        assert!(!catalog.speculative_branches.contains_key(&7));
    }
}
