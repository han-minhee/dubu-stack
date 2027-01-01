use crate::core::{DType, ShardWriter, StorageTier};
use crate::objects::{LayoutEncoding, ObjectKey};
use tempfile::tempdir;

use crate::hal::progress::HalError;
use crate::hal::shard_backing::ShardBacking;
use crate::hal::storage::{
    DualPathStorageBackend, SequentialLbaAllocator, StorageIoBackend, StorageIoOp,
};
use crate::hal::subgraph::{CompiledSubgraph, OpCost, SubgraphContract, SubgraphRegistry};

#[test]
fn shard_backing_maps_progressive_dq4_and_cold_moe_clusters() {
    let dir = tempdir().unwrap();
    let path = dir.path().join("model.dubu");
    let mut writer =
        ShardWriter::create(&path, "qwen4", 0, 1, "none", "dq4", serde_json::json!({})).unwrap();
    writer
        .add_tensor(
            "blk.0.attn_q.weight",
            DType::DQ4,
            vec![16, 32],
            16,
            None,
            &[
                ("plane_hi", &[1u8; 64]),
                ("plane_lo", &[2u8; 64]),
                ("scales", &[3u8; 64]),
            ],
        )
        .unwrap();
    writer
        .add_coalesced_expert_cluster(
            "blk.1.expert.7",
            DType::DQ4,
            vec![16, 32],
            16,
            None,
            StorageTier::SsdColdTail,
            &vec![4u8; 4096],
        )
        .unwrap();
    writer.finish().unwrap();

    let backing = ShardBacking::open(&path).unwrap();
    let entries = backing.catalog_entries().unwrap();
    // DQ4 splits into base (plane_hi+scales) + refinement (plane_lo); cold MoE stays 1 aligned pack.
    assert_eq!(entries.len(), 3);
    let base = &entries[0];
    let refine = &entries[1];
    let expert = &entries[2];

    assert_eq!(base.plane_names, vec!["plane_hi", "scales"]);
    assert_eq!(refine.unit.refines.unwrap().base_obj, base.unit.id);
    assert!(matches!(
        refine.unit.key,
        ObjectKey::QuantPlane {
            bit_range: (0, 2),
            ..
        }
    ));
    assert_eq!(
        backing
            .plane_bytes("blk.0.attn_q.weight", "plane_lo")
            .unwrap()[0],
        2
    );
    assert_eq!(
        expert.unit.representations[0].layout,
        LayoutEncoding::ExpertPackAligned
    );
    assert!(expert.unit.representations[0].alignment_bytes >= 4096);
    assert_eq!(expert.storage_tier, StorageTier::SsdColdTail);
}

#[test]
fn dual_path_storage_rejects_unaligned_and_inline_bypass() {
    let dir = tempdir().unwrap();
    let small_path = dir.path().join("inline.bin");
    let small = DualPathStorageBackend::open_or_create(&small_path, 512).unwrap();
    assert!(!small.capabilities().gds_verified);
    assert!(!small.capabilities().io_uring_cmd_verified);
    assert!(matches!(
        small.submit(
            StorageIoOp::Write {
                offset: 0,
                data: vec![0u8; 4096],
                src_inst: crate::objects::InstanceRef {
                    id: 1,
                    generation: 1
                },
            },
            true
        ),
        Err(HalError::InlineFileBypassRejected { .. })
    ));

    let big_path = dir.path().join("kv.bin");
    let big = DualPathStorageBackend::open_or_create(&big_path, 65536).unwrap();
    assert!(matches!(
        big.submit(
            StorageIoOp::Read {
                offset: 512,
                len: 4096,
                dst_inst: crate::objects::InstanceRef {
                    id: 2,
                    generation: 1
                },
            },
            true
        ),
        Err(HalError::UnalignedIo { .. })
    ));

    let mut lba = SequentialLbaAllocator::new(65536, 4096);
    assert_eq!(lba.alloc_extent(1000), Some(0));
    assert_eq!(lba.alloc_extent(5000), Some(4096));
    assert_eq!(lba.allocated_bytes(), 12288);

    let mut overflow = SequentialLbaAllocator::new(u64::MAX, 4096);
    assert_eq!(overflow.alloc_extent(u64::MAX), None);
    assert_eq!(overflow.allocated_bytes(), 0);
}

struct DummySubgraph {
    contract: SubgraphContract,
}

impl CompiledSubgraph for DummySubgraph {
    fn contract(&self) -> &SubgraphContract {
        &self.contract
    }

    fn submit(
        &self,
        _inputs: &[crate::objects::Lease],
        _outputs: &[crate::objects::Lease],
        _scratch: &crate::objects::Lease,
        q: &mut dyn crate::hal::progress::Queue,
    ) -> Result<crate::objects::FenceToken, HalError> {
        Ok(q.next_fence())
    }

    fn estimated_cost(&self, _batch: u32, _seq_len: u32, _contention_factor: f64) -> OpCost {
        OpCost {
            exec_us: 100.0,
            dma_us: 20.0,
            energy_mj: 1.5,
            mem_bw_bytes_per_sec: 100e9,
        }
    }
}

#[test]
fn subgraph_registry_rejects_cache_and_bucket_misses() {
    let key = SubgraphContract::compute_cache_key("gemm_int8", (256, 4096, 4096), "xdna2-r1");
    let mut reg = SubgraphRegistry::new();
    assert!(matches!(
        reg.lookup_hot(&key, 256, 4096, 4096),
        Err(HalError::CompileCacheMiss)
    ));
    reg.insert(std::sync::Arc::new(DummySubgraph {
        contract: SubgraphContract {
            shape_buckets: vec![(256, 4096, 4096)],
            input_layout: LayoutEncoding::BlockedInt8Tile16x16,
            weight_layout: LayoutEncoding::NpuPackedTile,
            lram_scratch_bytes: 1 << 20,
            dma_staging_bytes: 2 << 20,
            compile_cache_key: key,
            expected_compile_ms: 500,
            parallel_slices: 2,
        },
    }));
    assert!(reg.lookup_hot(&key, 256, 4096, 4096).is_ok());
    assert!(matches!(
        reg.lookup_hot(&key, 1, 4096, 4096),
        Err(HalError::SubgraphBucketMiss { m: 1, .. })
    ));
}
