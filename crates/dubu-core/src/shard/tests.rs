use super::*;

#[test]
fn add_tensor_streaming_matches_in_memory_writer() {
    let dir = std::env::temp_dir().join(format!(
        "dubu_shard_stream_test_{}_{:?}",
        std::process::id(),
        std::thread::current().id()
    ));
    std::fs::create_dir_all(&dir).unwrap();
    let src_path = dir.join("src.bin");
    let w_bytes: Vec<u8> = (0u8..=255).cycle().take(19 * 1024 + 17).collect();
    let s_bytes: Vec<u8> = (37u8..=211).cycle().take(4099).collect();
    let mut blob = vec![0xAAu8; 123];
    let w_off = blob.len() as u64;
    blob.extend_from_slice(&w_bytes);
    blob.extend_from_slice(&[0x55u8; 7]);
    let s_off = blob.len() as u64;
    blob.extend_from_slice(&s_bytes);
    std::fs::write(&src_path, &blob).unwrap();

    let stream_path = dir.join("stream.dubu");
    let mut sw = ShardWriter::create(
        &stream_path,
        "deepseek41",
        0,
        1,
        "tp",
        "deepseek41-2node-hq",
        serde_json::json!({}),
    )
    .unwrap();
    sw.add_tensor_streaming(
        "blk.1.engram_embd.weight",
        DType::F8_E4M3,
        vec![16, 128],
        16,
        None,
        &[
            ShardStreamingPlane {
                plane_name: "weight",
                path: &src_path,
                offset: w_off,
                byte_len: w_bytes.len() as u64,
            },
            ShardStreamingPlane {
                plane_name: "scales",
                path: &src_path,
                offset: s_off,
                byte_len: s_bytes.len() as u64,
            },
        ],
    )
    .unwrap();
    sw.finish().unwrap();

    let sf = ShardFile::open(&stream_path).unwrap();
    let entry = sf.tensor("blk.1.engram_embd.weight").unwrap();
    assert_eq!(entry.dtype, DType::F8_E4M3);
    assert_eq!(sf.plane_bytes(entry, "weight").unwrap(), w_bytes.as_slice());
    assert_eq!(sf.plane_bytes(entry, "scales").unwrap(), s_bytes.as_slice());

    let _ = std::fs::remove_dir_all(&dir);
}

#[test]
fn ssd_4kib_alignment_roundtrip() {
    let dir = std::env::temp_dir().join(format!(
        "dubu_shard_ssd_test_{}_{:?}",
        std::process::id(),
        std::thread::current().id()
    ));
    std::fs::create_dir_all(&dir).unwrap();

    let shard_path = dir.join("model.dubu");
    let uma_data = vec![0x11u8; 128];
    let cold_cluster = vec![0x22u8; 5120];
    let mut sw = ShardWriter::create(
        &shard_path,
        "qwen4",
        0,
        1,
        "tp",
        "budget",
        serde_json::json!({}),
    )
    .unwrap();
    sw.add_tensor(
        "blk.0.attn_q.weight",
        DType::DQ4,
        vec![32, 32],
        32,
        None,
        &[("plane_hi", &uma_data)],
    )
    .unwrap();
    sw.add_coalesced_expert_cluster(
        "blk.5.ffn_exps.42",
        DType::DQ2,
        vec![32, 32],
        32,
        None,
        StorageTier::SsdColdTail,
        &cold_cluster,
    )
    .unwrap();
    sw.finish().unwrap();

    let sf = ShardFile::open(&shard_path).unwrap();
    let t_uma = sf.tensor("blk.0.attn_q.weight").unwrap();
    assert_eq!(t_uma.storage_tier, StorageTier::UmaPinned);
    assert!(!t_uma.ssd_tierable);
    assert_eq!(t_uma.planes[0].offset % 64, 0);

    let t_cold = sf.tensor("blk.5.ffn_exps.42").unwrap();
    assert_eq!(t_cold.storage_tier, StorageTier::SsdColdTail);
    assert!(t_cold.ssd_tierable);
    assert_eq!(t_cold.planes[0].offset % 4096, 0);
    assert_eq!(
        sf.plane_bytes(t_cold, "expert_cluster").unwrap(),
        cold_cluster.as_slice()
    );

    let _ = std::fs::remove_dir_all(&dir);
}

#[test]
fn role_classification_path_resolution_and_legacy_dbus_magic() {
    assert_eq!(classify_shard_filename("model.dubu"), Some(FileRole::Model));
    assert_eq!(
        classify_shard_filename("gemma-4-31b-28gb.dubu"),
        Some(FileRole::Model)
    );
    assert_eq!(
        classify_shard_filename("rank0-of-2.dubu"),
        Some(FileRole::RankShard {
            rank: 0,
            world_size: Some(2)
        })
    );
    assert_eq!(
        classify_shard_filename("minimax-m3-1-flash-200gb-2node.rank1-of-2.dubu"),
        Some(FileRole::RankShard {
            rank: 1,
            world_size: Some(2)
        })
    );
    assert_eq!(classify_shard_filename("rank0.dubu-shard"), None);
    assert_eq!(
        classify_shard_filename("engram.dubu"),
        Some(FileRole::Engram)
    );
    assert_eq!(
        classify_shard_filename("deepseek-4-1-flash-200gb-2node.engram.dubu"),
        Some(FileRole::Engram)
    );
    assert_eq!(classify_shard_filename("engram.dubu-shard"), None);
    assert_eq!(classify_shard_filename("weights.gguf"), None);
    assert_eq!(
        classify_shard_filename("rank0-of-0.dubu"),
        Some(FileRole::Model)
    );
    assert_eq!(
        classify_shard_filename("rank2-of-2.dubu"),
        Some(FileRole::Model)
    );
    assert_eq!(weight_filename(0, 1), "model.dubu");
    assert_eq!(weight_filename(1, 2), "rank1-of-2.dubu");
    assert_eq!(engram_filename(), "engram.dubu");

    let dir = std::env::temp_dir().join(format!(
        "dubu_role_resolve_test_{}_{:?}",
        std::process::id(),
        std::thread::current().id()
    ));
    let _ = std::fs::remove_dir_all(&dir);
    std::fs::create_dir_all(&dir).unwrap();

    // Directory with model.dubu + engram.dubu
    let model_path = dir.join("model.dubu");
    let engram_path = dir.join("engram.dubu");
    std::fs::write(&model_path, b"").unwrap();
    std::fs::write(&engram_path, b"").unwrap();
    assert_eq!(resolve_shard_path(&dir, 0, 1), model_path);
    assert_eq!(find_engram_path(&model_path), Some(engram_path.clone()));
    assert_eq!(find_engram_path(&dir), Some(engram_path.clone()));

    // Distributed rank shards (directory and sibling file resolution) + flat named Engram
    let flat_dir = dir.join("flat");
    std::fs::create_dir_all(&flat_dir).unwrap();
    let flat_r0 = flat_dir.join("ds41-200gb-2node.rank0-of-2.dubu");
    let flat_r1 = flat_dir.join("ds41-200gb-2node.rank1-of-2.dubu");
    let flat_eg = flat_dir.join("ds41-200gb-2node.engram.dubu");
    std::fs::write(&flat_r0, b"").unwrap();
    std::fs::write(&flat_r1, b"").unwrap();
    std::fs::write(&flat_eg, b"").unwrap();
    assert_eq!(resolve_shard_path(&flat_dir, 1, 2), flat_r1);
    assert_eq!(resolve_shard_path(&flat_r0, 1, 2), flat_r1);
    assert_eq!(find_engram_path(&flat_r0), Some(flat_eg.clone()));
    assert_eq!(find_engram_path(&flat_dir), Some(flat_eg));

    // Flat legacy `<stem>.rank<r>.dubu` directory resolution
    let legacy_flat_dir = dir.join("legacy_flat");
    std::fs::create_dir_all(&legacy_flat_dir).unwrap();
    let legacy_flat_r0 = legacy_flat_dir.join("ds41.rank0.dubu");
    let legacy_flat_r1 = legacy_flat_dir.join("ds41.rank1.dubu");
    std::fs::write(&legacy_flat_r0, b"").unwrap();
    std::fs::write(&legacy_flat_r1, b"").unwrap();
    assert_eq!(resolve_shard_path(&legacy_flat_dir, 1, 2), legacy_flat_r1);
    assert_eq!(resolve_shard_path(&legacy_flat_dir, 0, 1), legacy_flat_r0);

    // Reject legacy DBUS magic while accepting canonical DUBU magic
    let shard_path = dir.join("model_check.dubu");
    let mut sw = ShardWriter::create(
        &shard_path,
        "qwen4",
        0,
        1,
        "tp",
        "budget",
        serde_json::json!({}),
    )
    .unwrap();
    sw.add_tensor(
        "blk.0.attn_q.weight",
        DType::DQ4,
        vec![4, 32],
        4,
        None,
        &[("plane_hi", &[1u8; 64])],
    )
    .unwrap();
    sw.finish().unwrap();
    assert_eq!(&std::fs::read(&shard_path).unwrap()[0..4], DUBU_MAGIC);
    assert!(ShardFile::is_shard_file(&shard_path));
    let opened = ShardFile::open(&shard_path).unwrap();
    assert_eq!(
        opened.tensor("blk.0.attn_q.weight").unwrap().dtype,
        DType::DQ4
    );
    drop(opened);
    let mut legacy_bytes = std::fs::read(&shard_path).unwrap();
    legacy_bytes[0..4].copy_from_slice(b"DBUS");
    std::fs::write(&shard_path, &legacy_bytes).unwrap();
    assert!(!ShardFile::is_shard_file(&shard_path));
    assert!(ShardFile::open(&shard_path).is_err());

    let _ = std::fs::remove_dir_all(&dir);
}
