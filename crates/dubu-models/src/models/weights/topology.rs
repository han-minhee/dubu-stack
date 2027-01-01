//! Topology manifest and ledger-backed GPU weight budget bindings for `dubu-models`.

use std::sync::{Arc, Mutex};

use dubu_core::core::{ShardFile, StorageTier};
use dubu_core::hal::{ShardObjectDescriptor, catalog_shard_entries};
use dubu_core::ledger::BudgetLedger;
use dubu_core::objects::ObjectCatalog;
use dubu_core::topo::AllocDomainId;

use crate::models::config::{ModelError, Result};

/// Shared handle attaching a [`BudgetLedger`] domain to model weight loading.
#[derive(Clone)]
pub struct LedgerBudgetBinding {
    pub ledger: Arc<Mutex<BudgetLedger>>,
    pub domain: AllocDomainId,
}

impl std::fmt::Debug for LedgerBudgetBinding {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("LedgerBudgetBinding")
            .field("domain", &self.domain)
            .finish_non_exhaustive()
    }
}

/// Logical object catalog and progressive/cold-tier byte breakdown derived from a `.dubu` shard.
#[derive(Debug, Clone)]
pub struct ModelTopologyManifest {
    pub catalog: ObjectCatalog,
    pub descriptors: Vec<ShardObjectDescriptor>,
    pub base_plane_bytes: u64,
    pub refinement_plane_bytes: u64,
    pub cold_expert_bytes: u64,
}

impl ModelTopologyManifest {
    pub fn from_shard(shard: &ShardFile) -> Result<Self> {
        let descriptors = catalog_shard_entries(shard)
            .map_err(|e| ModelError::Unsupported(format!("shard catalog error: {e}")))?;
        let mut catalog = ObjectCatalog::new();
        let mut base_plane_bytes = 0u64;
        let mut refinement_plane_bytes = 0u64;
        let mut cold_expert_bytes = 0u64;

        // Register base objects before dependent refinement planes to satisfy catalog invariants.
        for desc in &descriptors {
            if desc.unit.refines.is_none() {
                let bytes = desc.unit.primary_byte_len();
                base_plane_bytes = base_plane_bytes.saturating_add(bytes);
                if matches!(
                    desc.storage_tier,
                    StorageTier::SsdColdTail | StorageTier::SsdRefinement
                ) {
                    cold_expert_bytes = cold_expert_bytes.saturating_add(bytes);
                }
                catalog
                    .register(desc.unit.clone())
                    .map_err(|e| ModelError::Unsupported(format!("catalog register base: {e}")))?;
            }
        }
        for desc in &descriptors {
            if desc.unit.refines.is_some() {
                let bytes = desc.unit.primary_byte_len();
                refinement_plane_bytes = refinement_plane_bytes.saturating_add(bytes);
                if matches!(
                    desc.storage_tier,
                    StorageTier::SsdColdTail | StorageTier::SsdRefinement
                ) {
                    cold_expert_bytes = cold_expert_bytes.saturating_add(bytes);
                }
                catalog.register(desc.unit.clone()).map_err(|e| {
                    ModelError::Unsupported(format!("catalog register refinement: {e}"))
                })?;
            }
        }

        Ok(Self {
            catalog,
            descriptors,
            base_plane_bytes,
            refinement_plane_bytes,
            cold_expert_bytes,
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use dubu_core::core::{DType, ShardWriter, StorageTier};

    #[test]
    fn manifest_from_dq4_shard_registers_base_and_refinement_plane() {
        let dir = std::env::temp_dir().join(format!(
            "dubu-models-topo-manifest-{}-{}",
            std::process::id(),
            std::time::SystemTime::now()
                .duration_since(std::time::UNIX_EPOCH)
                .unwrap()
                .as_nanos()
        ));
        std::fs::create_dir_all(&dir).unwrap();
        let path = dir.join("model.dubu");

        let mut writer =
            ShardWriter::create(&path, "qwen3", 0, 1, "none", "dq4", serde_json::json!({}))
                .unwrap();
        let plane_hi = vec![0x11u8; 64];
        let plane_lo = vec![0x22u8; 32];
        let scales = vec![0x33u8; 16];
        writer
            .add_tensor_aligned(
                "blk.0.attn_q.weight",
                DType::DQ4,
                vec![8, 8],
                8,
                None,
                4096,
                StorageTier::UmaPinned,
                &[
                    ("plane_hi", &plane_hi),
                    ("plane_lo", &plane_lo),
                    ("scales", &scales),
                ],
            )
            .unwrap();
        writer.finish().unwrap();

        let shard = ShardFile::open(&path).unwrap();
        let manifest = ModelTopologyManifest::from_shard(&shard).unwrap();
        assert_eq!(manifest.descriptors.len(), 2);
        assert!(manifest.base_plane_bytes > 0);
        assert!(manifest.refinement_plane_bytes > 0);
        assert_eq!(manifest.base_plane_bytes, (64 + 16) as u64);
        assert_eq!(manifest.refinement_plane_bytes, 32);
        let units: Vec<_> = manifest.catalog.units().collect();
        assert_eq!(units.len(), 2);
        assert!(units.iter().any(|u| u.refines.is_some()));

        drop(shard);
        let _ = std::fs::remove_dir_all(&dir);
    }
}
