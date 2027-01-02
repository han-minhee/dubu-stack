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

    // Legacy `<stem>.rank<r>.dubu` (without `-of-<w>`) is no longer treated as a RankShard.
    assert_eq!(
        classify_shard_filename("ds41.rank0.dubu"),
        Some(FileRole::Model)
    );
    assert_eq!(classify_shard_filename("rank1.dubu"), Some(FileRole::Model));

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

#[test]
fn v1_roundtrip_writes_version_and_header_sha256() {
    use sha2::{Digest, Sha256};

    let dir = std::env::temp_dir().join(format!(
        "dubu_shard_v1_test_{}_{:?}",
        std::process::id(),
        std::thread::current().id()
    ));
    let _ = std::fs::remove_dir_all(&dir);
    std::fs::create_dir_all(&dir).unwrap();
    let shard_path = dir.join("v1.dubu");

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
        &[("plane_hi", &[7u8; 64])],
    )
    .unwrap();
    let written_header = sw.finish().unwrap();
    assert_eq!(written_header.format_version, DUBU_FORMAT_VERSION);
    assert_eq!(written_header.min_reader_version, 1);

    let raw = std::fs::read(&shard_path).unwrap();
    let version = u32::from_le_bytes(raw[4..8].try_into().unwrap());
    assert_eq!(version, 1);
    let header_off = u64::from_le_bytes(raw[8..16].try_into().unwrap()) as usize;
    let header_len = u64::from_le_bytes(raw[16..24].try_into().unwrap()) as usize;
    let stored_sha = &raw[24..56];
    assert!(stored_sha.iter().any(|&b| b != 0));
    let expected_sha = Sha256::digest(&raw[header_off..header_off + header_len]);
    assert_eq!(stored_sha, expected_sha.as_slice());

    let sf = ShardFile::open(&shard_path).unwrap();
    assert_eq!(sf.header.format_version, 1);
    assert_eq!(sf.header.min_reader_version, 1);

    let _ = std::fs::remove_dir_all(&dir);
}

#[test]
fn corrupted_header_byte_fails_sha256_check() {
    let dir = std::env::temp_dir().join(format!(
        "dubu_shard_corrupt_test_{}_{:?}",
        std::process::id(),
        std::thread::current().id()
    ));
    let _ = std::fs::remove_dir_all(&dir);
    std::fs::create_dir_all(&dir).unwrap();
    let shard_path = dir.join("corrupt.dubu");

    let sw = ShardWriter::create(
        &shard_path,
        "qwen4",
        0,
        1,
        "tp",
        "budget",
        serde_json::json!({}),
    )
    .unwrap();
    sw.finish().unwrap();

    let mut raw = std::fs::read(&shard_path).unwrap();
    let header_off = u64::from_le_bytes(raw[8..16].try_into().unwrap()) as usize;
    let header_len = u64::from_le_bytes(raw[16..24].try_into().unwrap()) as usize;
    let needle = b"budget";
    let pos = raw[header_off..header_off + header_len]
        .windows(needle.len())
        .position(|w| w == needle)
        .expect("recipe string present in JSON header");
    // Flip a valid ASCII character inside the JSON string so SHA-256 (not JSON parse) rejects it.
    raw[header_off + pos] = b'B';
    std::fs::write(&shard_path, &raw).unwrap();

    let err = match ShardFile::open(&shard_path) {
        Ok(_) => panic!("corrupted header must fail SHA-256 verification"),
        Err(e) => e.to_string(),
    };
    assert!(
        err.contains("checksum"),
        "expected checksum mismatch error, got: {err}"
    );

    let _ = std::fs::remove_dir_all(&dir);
}

#[test]
fn legacy_v0_file_without_version_fields_opens_cleanly() {
    let dir = std::env::temp_dir().join(format!(
        "dubu_shard_v0_test_{}_{:?}",
        std::process::id(),
        std::thread::current().id()
    ));
    let _ = std::fs::remove_dir_all(&dir);
    std::fs::create_dir_all(&dir).unwrap();
    let shard_path = dir.join("legacy_v0.dubu");

    let header_json = serde_json::json!({
        "arch": "qwen4",
        "rank": 0,
        "world_size": 1,
        "parallel_mode": "tp",
        "recipe": "budget",
        "metadata_json": {},
        "tensors": []
    });
    let json_bytes = serde_json::to_vec(&header_json).unwrap();
    let mut raw = vec![0u8; PREAMBLE_BYTES];
    raw[0..4].copy_from_slice(DUBU_MAGIC);
    // bytes 4..8 stay 0 (legacy v0), bytes 24..56 stay 0 (no SHA-256).
    raw[8..16].copy_from_slice(&(PREAMBLE_BYTES as u64).to_le_bytes());
    raw[16..24].copy_from_slice(&(json_bytes.len() as u64).to_le_bytes());
    raw.extend_from_slice(&json_bytes);
    std::fs::write(&shard_path, &raw).unwrap();

    let sf = ShardFile::open(&shard_path).unwrap();
    assert_eq!(sf.header.format_version, 0);
    assert_eq!(sf.header.min_reader_version, 0);
    assert_eq!(sf.header.arch, "qwen4");

    let _ = std::fs::remove_dir_all(&dir);
}

#[test]
fn future_min_reader_version_fails_cleanly() {
    use sha2::{Digest, Sha256};

    let dir = std::env::temp_dir().join(format!(
        "dubu_shard_future_ver_test_{}_{:?}",
        std::process::id(),
        std::thread::current().id()
    ));
    let _ = std::fs::remove_dir_all(&dir);
    std::fs::create_dir_all(&dir).unwrap();
    let shard_path = dir.join("future.dubu");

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
    sw.header_mut().min_reader_version = 99;
    sw.finish().unwrap();

    // Also double-check preamble hash matches what reader expects.
    let raw = std::fs::read(&shard_path).unwrap();
    let header_off = u64::from_le_bytes(raw[8..16].try_into().unwrap()) as usize;
    let header_len = u64::from_le_bytes(raw[16..24].try_into().unwrap()) as usize;
    assert_eq!(
        &raw[24..56],
        Sha256::digest(&raw[header_off..header_off + header_len]).as_slice()
    );

    let err = match ShardFile::open(&shard_path) {
        Ok(_) => panic!("future min_reader_version must be rejected"),
        Err(e) => e.to_string(),
    };
    assert!(
        err.contains("99") && err.contains("upgrade"),
        "expected reader upgrade error mentioning version 99, got: {err}"
    );

    let _ = std::fs::remove_dir_all(&dir);
}

#[test]
fn shard_open_rejects_truncated_preamble_and_header() {
    let dir = std::env::temp_dir().join(format!("dubu_shard_trunc_test_{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&dir);
    std::fs::create_dir_all(&dir).unwrap();

    // Truncated before PREAMBLE_BYTES.
    let short_path = dir.join("short.dubu");
    std::fs::write(&short_path, b"DUBU\x01\x00\x00\x00").unwrap();
    assert!(matches!(
        ShardFile::open(&short_path),
        Err(CoreError::CacheError(_))
    ));

    // Full preamble claiming a header that extends past EOF.
    let trunc_hdr_path = dir.join("trunc_hdr.dubu");
    let mut bytes = vec![0u8; PREAMBLE_BYTES];
    bytes[0..4].copy_from_slice(DUBU_MAGIC);
    bytes[PREAMBLE_VERSION_OFFSET..PREAMBLE_VERSION_OFFSET + 4]
        .copy_from_slice(&DUBU_FORMAT_VERSION.to_le_bytes());
    bytes[PREAMBLE_HEADER_OFF..PREAMBLE_HEADER_OFF + 8]
        .copy_from_slice(&(PREAMBLE_BYTES as u64).to_le_bytes());
    bytes[PREAMBLE_HEADER_LEN..PREAMBLE_HEADER_LEN + 8].copy_from_slice(&128u64.to_le_bytes());
    std::fs::write(&trunc_hdr_path, &bytes).unwrap();
    assert!(matches!(
        ShardFile::open(&trunc_hdr_path),
        Err(CoreError::CacheError(_))
    ));

    // Full preamble with unsupported version.
    let bad_ver_path = dir.join("bad_ver.dubu");
    let mut bad_ver = vec![0u8; PREAMBLE_BYTES];
    bad_ver[0..4].copy_from_slice(DUBU_MAGIC);
    bad_ver[PREAMBLE_VERSION_OFFSET..PREAMBLE_VERSION_OFFSET + 4]
        .copy_from_slice(&77u32.to_le_bytes());
    std::fs::write(&bad_ver_path, &bad_ver).unwrap();
    assert!(matches!(
        ShardFile::open(&bad_ver_path),
        Err(CoreError::CacheError(_))
    ));

    let _ = std::fs::remove_dir_all(&dir);
}
