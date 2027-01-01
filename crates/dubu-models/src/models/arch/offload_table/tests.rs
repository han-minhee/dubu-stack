use super::*;
use dubu_core::core::{ShardWriter, SsdOffloadMode, quantize_q8_0_row, repack_q8_0_multi_bytes};
use dubu_core::gguf::{GgmlType, GgufValue, GgufWriter};

#[test]
fn scaled_rows_reuse_ordered_storage_and_expand_repeats() {
    let rows = vec![1.0, -2.0, 3.0, 4.0];
    let ptr = rows.as_ptr();
    let scaled = scatter_scaled_rows(rows, &[0, 1], 2, 0.5);
    assert_eq!(scaled.as_ptr(), ptr);
    assert_eq!(scaled, [0.5, -1.0, 1.5, 2.0]);
    assert_eq!(
        scatter_scaled_rows(scaled, &[0, 1, 0], 2, 2.0),
        [1.0, -2.0, 3.0, 4.0, 1.0, -2.0]
    );
}

#[test]
fn ssd_offload_gguf_q8_0_matches_mmap_with_cache_eviction_and_prefetch() {
    let rows = 64usize;
    let cols = 64usize;
    let mut raw = Vec::new();
    for r in 0..rows {
        let row: Vec<f32> = (0..cols)
            .map(|c| ((r * cols + c) as f32 * 0.037).sin() * 1.25)
            .collect();
        raw.extend_from_slice(&quantize_q8_0_row(&row).unwrap());
    }

    let path = std::env::temp_dir().join(format!(
        "dubu_models_offload_gguf_test_{}.gguf",
        std::process::id()
    ));
    let mut writer = GgufWriter::new();
    writer.add_kv("general.architecture", GgufValue::String("llama".into()));
    writer.add_tensor(
        "per_layer_token_embd.weight",
        vec![cols, rows],
        GgmlType::Q8_0,
        &raw,
    );
    writer.write_to(&path).unwrap();

    let gguf = GgufFile::open(&path).unwrap();
    let mmap_tbl = HostEmbeddingTable::load_opt_any_with_opts(
        &gguf,
        &["per_layer_token_embd.weight"],
        &SsdOffloadConfig {
            mode: SsdOffloadMode::Off,
            ..SsdOffloadConfig::default()
        },
    )
    .unwrap()
    .unwrap();
    assert!(!mmap_tbl.is_ssd_offloaded());

    // Tiny DRAM cache (8 rows) forces frequent misses & Clock-LFU evictions across 64 rows.
    let row_bytes = DType::Q8_0.row_bytes(cols).unwrap();
    let ssd_cfg = SsdOffloadConfig {
        mode: SsdOffloadMode::Always,
        dram_cache_bytes: (8 * row_bytes) as u64,
        io_threads: 2,
        ..SsdOffloadConfig::default()
    };
    let ssd_tbl = HostEmbeddingTable::load_opt_any_with_opts(
        &gguf,
        &["per_layer_token_embd.weight"],
        &ssd_cfg,
    )
    .unwrap()
    .unwrap();
    assert!(ssd_tbl.is_ssd_offloaded());
    assert_eq!(ssd_tbl.ssd_offload_bytes(), ssd_tbl.byte_len());
    assert!(ssd_tbl.resident_ram_bytes() < ssd_tbl.byte_len());

    // Include duplicate tokens + out-of-range clamp test + scale.
    let batch = vec![0u32, 3, 17, 3, 63, 999, 12, 0, 41, 29, 55, 17];
    let expected = mmap_tbl.lookup_rows_scaled(&batch, 0.75).unwrap();
    let got_sync = ssd_tbl.lookup_rows_scaled(&batch, 0.75).unwrap();
    assert_eq!(got_sync, expected);

    let got_pf = ssd_tbl
        .prefetch_rows_async(batch.clone(), 0.75)
        .wait()
        .unwrap();
    assert_eq!(got_pf, expected);

    let st = ssd_tbl.stats().unwrap();
    assert!(st.ssd_reads > 0);
    assert!(st.batch_dedup_hits >= 4);
    assert!(st.cache_hits > 0);
    assert!(st.prefetch_calls == 1);

    drop(mmap_tbl);
    drop(ssd_tbl);
    drop(gguf);
    let _ = std::fs::remove_file(&path);
}

#[test]
fn ssd_offload_dubu_shard_q8_soa_matches_mmap() {
    let rows = 32usize;
    let cols = 64usize;
    let mut raw = Vec::new();
    for r in 0..rows {
        let row: Vec<f32> = (0..cols)
            .map(|c| ((r * cols + c) as f32 * 0.029).cos() * 0.9)
            .collect();
        raw.extend_from_slice(&quantize_q8_0_row(&row).unwrap());
    }
    let rep = repack_q8_0_multi_bytes(&[(&raw, rows)], cols, false).unwrap();

    let path = std::env::temp_dir().join(format!(
        "dubu_models_offload_shard_test_{}.dubu",
        std::process::id()
    ));
    let mut w = ShardWriter::create(
        &path,
        "qwen4exp",
        0,
        1,
        "none",
        "qwen4-q8",
        serde_json::json!({}),
    )
    .unwrap();
    w.add_tensor(
        "per_layer_token_embd.weight",
        DType::Q8_0,
        vec![rows, cols],
        rows,
        None,
        &[
            ("qs", bytemuck::cast_slice(&rep.qs)),
            ("scales", bytemuck::cast_slice(&rep.scales)),
        ],
    )
    .unwrap();
    w.finish().unwrap();

    let shard = ShardFile::open(&path).unwrap();
    let mmap_tbl = HostEmbeddingTable::load_shard_opt_any_with_opts(
        &shard,
        &["per_layer_token_embd.weight"],
        &SsdOffloadConfig {
            mode: SsdOffloadMode::Off,
            ..SsdOffloadConfig::default()
        },
    )
    .unwrap()
    .unwrap();
    let ssd_tbl = HostEmbeddingTable::load_shard_opt_any_with_opts(
        &shard,
        &["per_layer_token_embd.weight"],
        &SsdOffloadConfig {
            mode: SsdOffloadMode::Always,
            dram_cache_bytes: 2048,
            io_threads: 2,
            ..SsdOffloadConfig::default()
        },
    )
    .unwrap()
    .unwrap();

    let tokens = vec![1u32, 15, 31, 1, 8, 24];
    assert_eq!(
        ssd_tbl.lookup_rows_scaled(&tokens, 1.25).unwrap(),
        mmap_tbl.lookup_rows_scaled(&tokens, 1.25).unwrap()
    );
    let st = ssd_tbl.stats().unwrap();
    assert!(st.ssd_reads > 0);

    drop(mmap_tbl);
    drop(ssd_tbl);
    drop(shard);
    let _ = std::fs::remove_file(&path);
}

#[test]
fn ssd_offload_shard_f8_e8m0_matches_mmap_and_prefetch() {
    let rows = 32usize;
    let cols = 64usize;
    let mut weights = Vec::with_capacity(rows * cols);
    let mut scales = Vec::with_capacity(rows * (cols / 32));
    for r in 0..rows {
        for c in 0..cols {
            // Valid E4M3FN byte excluding NaN (0x7f, 0xff)
            let b = (((r * 13 + c * 7) % 120) + 1) as u8;
            weights.push(b);
        }
        scales.push((125 + (r % 5)) as u8);
        scales.push((126 + (r % 4)) as u8);
    }
    let path = std::env::temp_dir().join(format!(
        "dubu_engram_f8_e8m0_{}_{:?}.dubu",
        std::process::id(),
        std::thread::current().id()
    ));
    let mut w = ShardWriter::create(
        &path,
        "deepseek41",
        0,
        1,
        "tp",
        "deepseek41-2node-hq",
        serde_json::json!({}),
    )
    .unwrap();
    w.add_tensor(
        "blk.1.engram_embd.weight",
        DType::F8_E4M3,
        vec![rows, cols],
        rows,
        None,
        &[("weight", &weights), ("scales", &scales)],
    )
    .unwrap();
    w.finish().unwrap();

    let shard = ShardFile::open(&path).unwrap();
    let mmap_tbl = HostEmbeddingTable::load_shard_opt_any_with_opts(
        &shard,
        &["blk.1.engram_embd.weight"],
        &SsdOffloadConfig {
            mode: SsdOffloadMode::Off,
            ..SsdOffloadConfig::default()
        },
    )
    .unwrap()
    .unwrap();
    let ssd_tbl = HostEmbeddingTable::load_shard_opt_any_with_opts(
        &shard,
        &["blk.1.engram_embd.weight"],
        &SsdOffloadConfig {
            mode: SsdOffloadMode::Always,
            dram_cache_bytes: 512,
            io_threads: 2,
            ..SsdOffloadConfig::default()
        },
    )
    .unwrap()
    .unwrap();

    let tokens = vec![0u32, 7, 15, 7, 31];
    let expected = mmap_tbl.lookup_rows_scaled(&tokens, 1.5).unwrap();
    assert_eq!(ssd_tbl.lookup_rows_scaled(&tokens, 1.5).unwrap(), expected);
    let prefetched = ssd_tbl.prefetch_rows_async(tokens, 1.5).wait().unwrap();
    assert_eq!(prefetched, expected);
    assert!(ssd_tbl.stats().unwrap().ssd_reads > 0);

    drop(mmap_tbl);
    drop(ssd_tbl);
    drop(shard);
    let _ = std::fs::remove_file(&path);
}

#[test]
fn ssd_offload_sub4k_q8_0_engram_sidecar_64_random_rows_and_eof_tail() {
    // Mirror hy4.1-flash `engram.dubu`: 96-column Q8_0 rows => 102 bytes/row (three 34 B blocks),
    // strictly sub-4 KiB. Direct I/O must use 4 KiB-aligned fixed-buffer slabs without corrupting
    // rows, and the final row whose aligned page crosses EOF must fall back to buffered pread.
    let rows = 1024usize;
    let cols = 96usize;
    let row_bytes = DType::Q8_0.row_bytes(cols).unwrap();
    assert_eq!(row_bytes, 102);

    let mut raw = Vec::with_capacity(rows * row_bytes);
    let mut expected_rows = Vec::with_capacity(rows);
    for r in 0..rows {
        let row: Vec<f32> = (0..cols)
            .map(|c| {
                let phase = (r * 37 + c * 11) as f32 * 0.017;
                (phase.sin() * 1.5) + (phase.cos() * 0.35)
            })
            .collect();
        let q = quantize_q8_0_row(&row).unwrap();
        expected_rows.push(cpu_dequant_slice(DType::Q8_0, &q, 1, cols).unwrap());
        raw.extend_from_slice(&q);
    }

    let path = std::env::temp_dir().join(format!(
        "dubu_engram_sub4k_q8_0_{}_{:?}.dubu",
        std::process::id(),
        std::thread::current().id()
    ));
    let mut w = ShardWriter::create(
        &path,
        "hy_v4_flash",
        0,
        1,
        "replicated",
        "budget",
        serde_json::json!({"kind": "engram"}),
    )
    .unwrap();
    w.add_tensor(
        "per_layer_token_embd.weight",
        DType::Q8_0,
        vec![rows, cols],
        rows,
        None,
        &[("data", &raw)],
    )
    .unwrap();
    w.finish().unwrap();

    let shard = ShardFile::open(&path).unwrap();
    let mmap_tbl = HostEmbeddingTable::load_shard_opt_any_with_opts(
        &shard,
        &["per_layer_token_embd.weight"],
        &SsdOffloadConfig {
            mode: SsdOffloadMode::Off,
            ..SsdOffloadConfig::default()
        },
    )
    .unwrap()
    .unwrap();
    let ssd_tbl = HostEmbeddingTable::load_shard_opt_any_with_opts(
        &shard,
        &["per_layer_token_embd.weight"],
        &SsdOffloadConfig {
            mode: SsdOffloadMode::Always,
            dram_cache_bytes: (4 * row_bytes) as u64,
            io_threads: 2,
            coalesce_gap_bytes: 0,
            max_coalesced_read_bytes: row_bytes,
            ..SsdOffloadConfig::default()
        },
    )
    .unwrap()
    .unwrap();
    assert!(ssd_tbl.is_ssd_offloaded());

    let mut tokens: Vec<u32> = (0..80u32).map(|i| (i * 37 + 5) % 1023).collect();
    tokens.push(0);
    tokens.push(17);
    tokens.push(17);
    tokens.push((rows - 1) as u32);
    tokens.push((rows - 2) as u32);
    assert!(tokens.len() >= 64);

    let expected = mmap_tbl.lookup_rows_scaled(&tokens, 1.0).unwrap();
    let got = ssd_tbl.lookup_rows_scaled(&tokens, 1.0).unwrap();
    assert_eq!(got, expected);

    for row_idx in [0usize, rows - 1, rows - 2] {
        let direct = cpu_dequant_slice(
            DType::Q8_0,
            &raw[row_idx * row_bytes..(row_idx + 1) * row_bytes],
            1,
            cols,
        )
        .unwrap();
        assert_eq!(direct, expected_rows[row_idx]);
        let hit_pos = tokens.iter().position(|&t| t as usize == row_idx).unwrap();
        assert_eq!(
            &got[hit_pos * cols..(hit_pos + 1) * cols],
            expected_rows[row_idx].as_slice()
        );
    }

    let st = ssd_tbl.stats().unwrap();
    assert!(
        st.ssd_reads >= 32,
        "expected many random SSD reads, got {st:?}"
    );
    assert!(st.batch_dedup_hits >= 1);
    let backend = st.ssd_backend.expect("runtime SSD backend");
    #[cfg(target_os = "linux")]
    {
        assert!(
            st.direct_io_active,
            "expected O_DIRECT active for sub-4K rows on Linux, stats={st:?}"
        );
        if backend.is_io_uring() {
            assert!(matches!(
                backend,
                dubu_core::core::AsyncBlockStoreBackend::LinuxIoUringSqpollIopoll
                    | dubu_core::core::AsyncBlockStoreBackend::LinuxIoUringSqpoll
                    | dubu_core::core::AsyncBlockStoreBackend::LinuxIoUring
            ));
        } else {
            // Restricted CI sandboxes can deny io_uring syscalls; the reader must still report
            // the genuine fallback backend rather than claiming io_uring.
            assert_eq!(
                backend,
                dubu_core::core::AsyncBlockStoreBackend::DirectBlockPool
            );
        }
    }
    assert_ne!(backend, dubu_core::core::AsyncBlockStoreBackend::MacOsMtlIo);
    eprintln!(
        "sub4k engram sidecar: backend={:?} direct_io={} reads={} bytes={}",
        st.ssd_backend, st.direct_io_active, st.ssd_reads, st.ssd_bytes_read
    );

    drop(mmap_tbl);
    drop(ssd_tbl);
    drop(shard);
    let _ = std::fs::remove_file(&path);
}
