use std::path::Path;
use std::sync::Arc;

use crate::core::{DType, ShardFile, ShardPlaneRegion, ShardTensorEntry, StorageTier};
use crate::objects::{
    LayoutEncoding, ObjectId, ObjectKey, PlacementUnit, RefinesDependency, Representation,
};

use crate::hal::progress::HalError;

/// Descriptor linking a logical [`PlacementUnit`] back to its read-only `.dubu` file planes.
#[derive(Debug, Clone)]
pub struct ShardObjectDescriptor {
    pub unit: PlacementUnit,
    pub tensor_name: String,
    pub plane_names: Vec<String>,
    pub regions: Vec<ShardPlaneRegion>,
    pub storage_tier: StorageTier,
}

/// Thin read-only adapter exposing `.dubu` shards as logical [`PlacementUnit`]s with zero-copy
/// mmap views for UMA fast paths and aligned file regions for direct storage streaming (RFC TQ11).
pub struct ShardBacking {
    shard: Arc<ShardFile>,
}

fn fnv1a_64(s: &str) -> u64 {
    let mut h = 0xcbf2_9ce4_8422_2325u64;
    for b in s.as_bytes() {
        h ^= *b as u64;
        h = h.wrapping_mul(0x0100_0000_01b3);
    }
    h
}

fn parse_layer_and_expert(name: &str) -> (u16, Option<u32>) {
    let mut layer = 0u16;
    let mut expert = None;
    let mut previous = None;
    for part in name.split(['.', '_']) {
        match previous {
            Some("blk" | "layers" | "layer") => {
                if let Ok(l) = part.parse::<u16>() {
                    layer = l;
                }
            }
            Some("expert" | "exp") => {
                if let Ok(e) = part.parse::<u32>() {
                    expert = Some(e);
                }
            }
            _ => {}
        }
        previous = Some(part);
    }
    (layer, expert)
}

fn split_progressive_planes(entry: &ShardTensorEntry) -> Option<(&[&str], &[&str], (u8, u8))> {
    let has = |n: &str| entry.planes.iter().any(|p| p.plane_name == n);
    match entry.dtype {
        DType::DQ4 if has("plane_hi") && has("plane_lo") && has("scales") => {
            Some((&["plane_hi", "scales"], &["plane_lo"], (0, 2)))
        }
        DType::DQ4R if has("plane_base") && has("scales_base") && has("plane_res") => {
            if has("scales_res") {
                Some((
                    &["plane_base", "scales_base"],
                    &["plane_res", "scales_res"],
                    (0, 2),
                ))
            } else {
                Some((&["plane_base", "scales_base"], &["plane_res"], (0, 2)))
            }
        }
        DType::DQ5 if has("plane_b4") && has("plane_b1") && has("scales") => {
            Some((&["plane_b4", "scales"], &["plane_b1"], (0, 1)))
        }
        DType::DQ6 if has("plane_b4") && has("plane_b2") && has("scales") => {
            Some((&["plane_b4", "scales"], &["plane_b2"], (0, 2)))
        }
        DType::DQ3 | DType::DQ3X if has("plane_b2") && has("plane_b1") && has("scales") => {
            Some((&["plane_b2", "scales"], &["plane_b1"], (0, 1)))
        }
        _ => None,
    }
}

impl ShardBacking {
    pub fn open(path: impl AsRef<Path>) -> Result<Self, HalError> {
        let shard = ShardFile::open(path).map_err(|e| HalError::Io(e.to_string()))?;
        Ok(Self {
            shard: Arc::new(shard),
        })
    }

    pub fn from_shard(shard: Arc<ShardFile>) -> Self {
        Self { shard }
    }

    pub fn shard(&self) -> &ShardFile {
        &self.shard
    }

    pub fn plane_bytes(&self, tensor_name: &str, plane_name: &str) -> Result<&[u8], HalError> {
        let entry = self
            .shard
            .tensor(tensor_name)
            .map_err(|e| HalError::Io(e.to_string()))?;
        self.shard
            .plane_bytes(entry, plane_name)
            .map_err(|e| HalError::Io(e.to_string()))
    }

    /// Map every `.dubu` tensor entry into logical [`PlacementUnit`] descriptors, preserving
    /// base+refinement progressive-plane dependencies and `SsdColdTail` expert packs.
    pub fn catalog_entries(&self) -> Result<Vec<ShardObjectDescriptor>, HalError> {
        catalog_shard_entries(&self.shard)
    }
}

/// Map every `.dubu` tensor entry of a borrowed [`ShardFile`] into logical [`PlacementUnit`]
/// descriptors, preserving base+refinement progressive-plane dependencies and `SsdColdTail` packs.
pub fn catalog_shard_entries(shard: &ShardFile) -> Result<Vec<ShardObjectDescriptor>, HalError> {
    let mut out = Vec::new();
    let mut next_id = 1u64;
    for entry in &shard.header.tensors {
        let (layer, expert_opt) = parse_layer_and_expert(&entry.name);
        let proj_hash = fnv1a_64(&entry.name);
        let rank = shard.header.rank as u16;
        let base_id = ObjectId(next_id);

        if let Some((base_planes, ref_planes, bit_range)) = split_progressive_planes(entry) {
            next_id += 1;
            let (base_bytes, base_align, base_regions) = collect_planes(shard, entry, base_planes)?;
            let base_key = if let Some(exp) = expert_opt {
                ObjectKey::MoeExpertPack {
                    layer,
                    expert_id: exp,
                }
            } else {
                ObjectKey::DenseProjection {
                    layer,
                    proj_hash,
                    tp_rank: rank,
                }
            };
            let mut base_unit = PlacementUnit::new(
                base_id,
                base_key,
                Representation {
                    format_code: entry.dtype as u16,
                    layout: LayoutEncoding::RowQuadSoA,
                    byte_len: base_bytes,
                    alignment_bytes: base_align,
                    compressed: false,
                },
            );
            base_unit.pinned = entry.storage_tier == StorageTier::UmaPinned;
            base_unit.allow_storage_spill = entry.storage_tier != StorageTier::UmaPinned;
            out.push(ShardObjectDescriptor {
                unit: base_unit,
                tensor_name: entry.name.clone(),
                plane_names: base_planes.iter().map(|s| (*s).to_owned()).collect(),
                regions: base_regions,
                storage_tier: entry.storage_tier,
            });

            let ref_id = ObjectId(next_id);
            next_id += 1;
            let (ref_bytes, ref_align, ref_regions) = collect_planes(shard, entry, ref_planes)?;
            let mut ref_unit = PlacementUnit::new(
                ref_id,
                ObjectKey::QuantPlane {
                    base_obj: base_id,
                    plane_idx: 1,
                    bit_range,
                },
                Representation {
                    format_code: entry.dtype as u16,
                    layout: LayoutEncoding::RowQuadSoA,
                    byte_len: ref_bytes,
                    alignment_bytes: ref_align,
                    compressed: false,
                },
            );
            ref_unit.refines = Some(RefinesDependency {
                base_obj: base_id,
                bit_range,
            });
            ref_unit.pinned = false;
            ref_unit.allow_storage_spill = true;
            out.push(ShardObjectDescriptor {
                unit: ref_unit,
                tensor_name: entry.name.clone(),
                plane_names: ref_planes.iter().map(|s| (*s).to_owned()).collect(),
                regions: ref_regions,
                storage_tier: if entry.storage_tier == StorageTier::UmaPinned {
                    StorageTier::UmaCache
                } else {
                    entry.storage_tier
                },
            });
            continue;
        }

        next_id += 1;
        let names: Vec<String> = entry.planes.iter().map(|p| p.plane_name.clone()).collect();
        let refs: Vec<&str> = names.iter().map(String::as_str).collect();
        let (total_bytes, align, regions) = collect_planes(shard, entry, &refs)?;
        let is_cold_moe = entry.storage_tier == StorageTier::SsdColdTail
            || (expert_opt.is_some() && entry.expert_cluster_bytes > 0);
        let key = if let Some(exp) = expert_opt {
            ObjectKey::MoeExpertPack {
                layer,
                expert_id: exp,
            }
        } else if is_cold_moe {
            ObjectKey::MoeExpertPack {
                layer,
                expert_id: (proj_hash & 0xFFFF_FFFF) as u32,
            }
        } else {
            ObjectKey::DenseProjection {
                layer,
                proj_hash,
                tp_rank: rank,
            }
        };
        let layout = if is_cold_moe {
            LayoutEncoding::ExpertPackAligned
        } else {
            LayoutEncoding::RowQuadSoA
        };
        let mut unit = PlacementUnit::new(
            base_id,
            key,
            Representation {
                format_code: entry.dtype as u16,
                layout,
                byte_len: total_bytes,
                alignment_bytes: align,
                compressed: false,
            },
        );
        unit.pinned = entry.storage_tier == StorageTier::UmaPinned;
        unit.allow_storage_spill = entry.storage_tier != StorageTier::UmaPinned;
        out.push(ShardObjectDescriptor {
            unit,
            tensor_name: entry.name.clone(),
            plane_names: names,
            regions,
            storage_tier: entry.storage_tier,
        });
    }
    Ok(out)
}

fn collect_planes(
    shard: &ShardFile,
    entry: &ShardTensorEntry,
    plane_names: &[&str],
) -> Result<(u64, u64, Vec<ShardPlaneRegion>), HalError> {
    let mut total = 0u64;
    let mut align = 64u64;
    let mut regions = Vec::with_capacity(plane_names.len());
    for &pname in plane_names {
        let p = entry
            .planes
            .iter()
            .find(|pl| pl.plane_name == pname)
            .ok_or_else(|| {
                HalError::Io(format!("tensor '{}' missing plane '{pname}'", entry.name))
            })?;
        let reg = shard
            .plane_region(entry, pname)
            .map_err(|e| HalError::Io(e.to_string()))?;
        total = total.saturating_add(p.byte_len);
        align = align.max(p.align_bytes as u64);
        regions.push(reg);
    }
    Ok((total, align, regions))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn parse_layer_and_expert_handles_dot_and_underscore_names() {
        assert_eq!(
            parse_layer_and_expert("blk.12.ffn_gate.7.weight"),
            (12, None)
        );
        assert_eq!(parse_layer_and_expert("blk.1.expert.7"), (1, Some(7)));
        assert_eq!(
            parse_layer_and_expert("layers_3_exp_42_weight"),
            (3, Some(42))
        );
        assert_eq!(parse_layer_and_expert("token_embd.weight"), (0, None));
    }
}
