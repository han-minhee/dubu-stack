use std::fs::File;
use std::sync::Arc;

use super::*;
use std::io::Write;

#[test]
fn direct_reader_exact_unaligned_and_eof_bounds() {
    let path = std::env::temp_dir().join(format!("dubu_core_ssd_test_{}.bin", std::process::id()));
    let payload: Vec<u8> = (0..(32 * 1024 + 37)).map(|i| (i % 251) as u8).collect();
    {
        let mut f = File::create(&path).unwrap();
        f.write_all(&payload).unwrap();
        f.flush().unwrap();
    }

    let reader = DirectFileReader::open(&path, true).unwrap();
    assert_eq!(reader.file_len(), payload.len() as u64);

    for &(off, len) in &[
        (0usize, 13usize),
        (4095, 17),
        (4096, 4096),
        (8193, 9001),
        (payload.len() - 37, 37),
    ] {
        let mut got = vec![0u8; len];
        reader.read_exact_at(off as u64, &mut got).unwrap();
        assert_eq!(&got[..], &payload[off..off + len]);
    }

    let mut oob = [0u8; 8];
    assert!(
        reader
            .read_exact_at(payload.len() as u64 - 4, &mut oob)
            .is_err()
    );
    drop(reader);
    let _ = std::fs::remove_file(&path);
}

#[test]
fn coalesced_reads_merge_gaps_and_respect_max_span() {
    let reqs = vec![
        (0, 10_000u64, 512usize),
        (1, 1024, 512),
        (2, 2000, 512),
        (3, 12_000, 1024),
        (4, 100_000, 4096),
    ];
    let groups = plan_coalesced_reads(&reqs, 4096, 8192);
    assert_eq!(groups.len(), 3);
    assert_eq!(groups[0].file_offset, 1024);
    assert_eq!(groups[0].span_len, 2512 - 1024);
    assert_eq!(groups[0].slices.len(), 2);
    assert_eq!(groups[1].file_offset, 10_000);
    assert_eq!(groups[1].span_len, 13_024 - 10_000);
    assert_eq!(groups[2].file_offset, 100_000);
}

#[test]
fn row_hot_cache_is_scan_resistant_and_bounded() {
    let row_bytes = 64;
    // Budget for 32 slots (8 sets x 4 ways across 1 shard or fewer sets across shards).
    let cache = RowHotCache::new(32 * row_bytes as u64, row_bytes, 10_000);
    assert!(cache.is_enabled());
    assert!(cache.allocated_bytes() <= (32 * (row_bytes + 16)) as u64);

    let hot_row = vec![0xAAu8; row_bytes];
    cache.insert(7, &hot_row);
    let mut probe = vec![0u8; row_bytes];
    // Pump score of row 7 up to 3.
    assert!(cache.get_into(7, &mut probe));
    assert!(cache.get_into(7, &mut probe));
    assert!(cache.get_into(7, &mut probe));
    assert_eq!(probe, hot_row);

    // Stream unique cold rows through the cache; hot row 7 must survive initial scan pressure
    // when at least one way has lower score.
    let mut cold_row = vec![0u8; row_bytes];
    for r in 100u32..112 {
        cold_row.fill((r & 0xFF) as u8);
        cache.insert(r, &cold_row);
    }
    assert!(cache.get_into(7, &mut probe));
    assert_eq!(probe, hot_row);
}

#[test]
fn ssd_io_pool_runs_parallel_jobs_and_prefetch_handles() {
    let pool = SsdIoPool::new(2);
    let pf = pool.spawn_job(|| 21usize * 2);
    assert_eq!(pf.wait(), 42);

    let jobs: Vec<Box<dyn FnOnce() -> usize + Send>> =
        (0..8usize).map(|i| Box::new(move || i * i) as _).collect();
    let res = pool.execute_parallel(jobs);
    assert_eq!(res, vec![0, 1, 4, 9, 16, 25, 36, 49]);
}

#[test]
fn direct_block_file_and_two_phase_batch_io_roundtrip() {
    let path = std::env::temp_dir().join(format!(
        "dubu_core_direct_block_test_{}.bin",
        std::process::id()
    ));
    let file = Arc::new(DirectBlockFile::create_new(&path, true).unwrap());
    let engine = BlockIoEngine::new(2, 1);

    // Include non-4KiB-multiple payload sizes to exercise 4 KiB-aligned padding/tail handling.
    let rec_bytes = 5000usize;
    let slot_bytes = crate::core::dtype::align_up(rec_bytes, KV_BLOCK_ALIGN_BYTES);
    assert_eq!(slot_bytes, 8192);

    let payloads: Vec<Vec<u8>> = (0..4usize)
        .map(|b| {
            (0..rec_bytes)
                .map(|i| ((b * 37 + i * 13) & 0xFF) as u8)
                .collect()
        })
        .collect();

    let mut write_handles = Vec::new();
    for (b, data) in payloads.iter().enumerate() {
        let off = (b * slot_bytes) as u64;
        write_handles.push(engine.submit_write(&file, off, Arc::new(data.clone())));
    }
    for h in write_handles {
        h.wait().unwrap();
    }

    let ops: Vec<BlockReadOp> = (0..4usize)
        .rev()
        .map(|b| BlockReadOp {
            offset: (b * slot_bytes) as u64,
            byte_len: rec_bytes,
        })
        .collect();
    let batch = engine.submit_reads(&file, &ops);
    assert_eq!(batch.len(), 4);
    let results = batch.finish();
    for (idx, res) in results.into_iter().enumerate() {
        let b = 3 - idx;
        assert_eq!(res.unwrap(), payloads[b]);
    }

    drop(engine);
    drop(file);
    let _ = std::fs::remove_file(&path);
}

#[test]
fn ssd_refinement_crossover_matches_analytical_bounds() {
    // Strix Halo (~35 TF eff): Gen4 7 GB/s -> B*(+2b)=625, Gen5 14 GB/s -> 312.5, RAID0 26 GB/s -> ~168.3
    let b_gen5_2 = compute_ssd_refinement_crossover_batch(2.0, 35.0, 14.0);
    assert!((b_gen5_2 - 312.5).abs() < 1e-6);
    assert!(!should_stream_ssd_refinement(1, 2.0, 35.0, 14.0));
    assert!(!should_stream_ssd_refinement(8, 2.0, 35.0, 14.0));
    assert!(should_stream_ssd_refinement(320, 2.0, 35.0, 14.0));

    // Apple M4 (~3.6 TF FP16) on Gen5 NVMe (14 GB/s): B*(+1b) = 16.07
    let b_m4_1 = compute_ssd_refinement_crossover_batch(1.0, 3.6, 14.0);
    assert!((b_m4_1 - (3.6 * 1000.0 / (16.0 * 14.0))).abs() < 1e-6);
    assert!(should_stream_ssd_refinement(32, 1.0, 3.6, 14.0));
    assert!(!should_stream_ssd_refinement(0, 1.0, 3.6, 14.0));
}

#[test]
fn fixed_buffer_pool_enforces_4k_alignment_and_leak_safety() {
    let pool = FixedBufferPool::new(2, 5000);
    assert_eq!(pool.capacity(), 2);
    assert_eq!(pool.slot_alignment(), KV_BLOCK_ALIGN_BYTES);
    assert_eq!(pool.slot_bytes(), 8192);
    assert!(pool.slot_ptr_is_4k_aligned(0));
    assert!(pool.slot_ptr_is_4k_aligned(1));

    let lease0 = pool.acquire(4096).unwrap();
    let leaked_copy = BufferLease {
        slot: lease0.slot,
        generation: lease0.generation,
        len: lease0.len,
    };
    let payload = vec![0x5Au8; 4096];
    pool.write_lease(&lease0, &payload).unwrap();
    let mut back = vec![0u8; 4096];
    pool.read_lease(&lease0, &mut back).unwrap();
    assert_eq!(back, payload);
    pool.release(lease0).unwrap();

    // Forgotten/stale lease generation is rejected cleanly without UB.
    assert!(pool.read_lease(&leaked_copy, &mut back).is_err());

    // Simulate async cancellation / std::mem::forget of lease1, then explicit reclaim.
    let lease1 = pool.acquire(4096).unwrap();
    let forgotten_slot = lease1.slot;
    let stale_handle = BufferLease {
        slot: lease1.slot,
        generation: lease1.generation,
        len: lease1.len,
    };
    let _ = lease1;
    assert_eq!(pool.active_leases(), 1);
    pool.force_reclaim_slot(forgotten_slot).unwrap();
    assert_eq!(pool.active_leases(), 0);
    assert!(pool.read_lease(&stale_handle, &mut back).is_err());
}

#[test]
fn async_block_store_predictor_and_cold_expert_ssd_tier_roundtrip() {
    let path = std::env::temp_dir().join(format!(
        "dubu_core_cold_tier_test_{}.bin",
        std::process::id()
    ));
    let file = Arc::new(DirectBlockFile::create_new(&path, true).unwrap());
    let store = Arc::new(AsyncBlockStore::new(file.clone(), 8, 8192, 2));

    let exp0_bytes = vec![0x11u8; 4096];
    let exp2_bytes = vec![0x22u8; 4096];
    let exp3_bytes = vec![0x33u8; 4096];
    store.write_aligned(0, &exp0_bytes).unwrap();
    store.write_aligned(4096, &exp2_bytes).unwrap();
    store.write_aligned(8192, &exp3_bytes).unwrap();

    // Linear router predictor (d_model=4, n_experts=4): picks experts [2, 3, 0] for hidden=[0, 0, 1, 0.5].
    let weights = vec![
        0.2, 0.1, 0.3, 0.1, // exp 0
        -1.0, 0.0, -0.5, 0.0, // exp 1
        0.0, 0.0, 2.0, 1.0, // exp 2
        0.0, 0.0, 1.0, 0.8, // exp 3
    ];
    let pred = CrossLayerRouterPredictor::new(4, 4, weights).unwrap();
    let top = pred.predict_top_k(&[0.0, 0.0, 1.0, 0.5], 3);
    assert_eq!(top, vec![2, 3, 0]);

    let mut tier = ColdExpertSsdTier::new(store.clone(), 2);
    tier.seed_tier0_expert(0, exp0_bytes.clone());
    tier.register_cold_expert(2, 4096, 4096);
    tier.register_cold_expert(3, 8192, 4096);

    let got0 = tier.fetch_expert(0).unwrap();
    assert_eq!(&*got0, &exp0_bytes);
    let pref = tier.prefetch_experts(&top[..2]);
    assert!(pref >= 1);
    let got2 = tier.fetch_expert(2).unwrap();
    assert_eq!(&*got2, &exp2_bytes);
    let got2_again = tier.fetch_expert(2).unwrap();
    assert_eq!(&*got2_again, &exp2_bytes);
    let st = tier.stats();
    assert_eq!(st.tier0_hits, 1);
    assert!(st.tier1_hits >= 1);
    assert!(st.hit_rate() > 0.5);
    assert!(st.ssd_reads >= 1);
    assert!(st.ssd_bytes_read >= 4096);
    assert!(store.reads_completed() >= 1);
    assert!(store.bytes_read() >= 4096);
    #[cfg(target_os = "linux")]
    {
        eprintln!(
            "linux ssd roundtrip backend={:?} io_uring={} fixed_buffers_registered={} reads={}",
            store.backend(),
            store.backend().is_io_uring(),
            store.fixed_buffers_registered(),
            store.reads_completed()
        );
        if store.backend().is_io_uring() {
            assert!(store.fixed_buffers_registered());
        }
    }

    drop(tier);
    drop(store);
    drop(file);
    let _ = std::fs::remove_file(&path);
}

#[test]
fn ssd_open_read_only_and_fixed_buffer_batch_roundtrip() {
    let path =
        std::env::temp_dir().join(format!("dubu_core_ro_ssd_test_{}.bin", std::process::id()));
    let seed_file = DirectBlockFile::create_new(&path, false).unwrap();
    let blk0 = vec![0xA5u8; 4096];
    let blk1 = vec![0x5Cu8; 4096];
    seed_file.write_block_at(0, &blk0).unwrap();
    seed_file.write_block_at(4096, &blk1).unwrap();
    drop(seed_file);

    let ro = Arc::new(DirectBlockFile::open_read_only(&path, true).unwrap());
    let store = AsyncBlockStore::new(ro.clone(), 4, 4096, 2);
    #[cfg(target_os = "linux")]
    eprintln!(
        "linux ssd read_only backend={:?} io_uring={} fixed_buffers_registered={}",
        store.backend(),
        store.backend().is_io_uring(),
        store.fixed_buffers_registered()
    );
    let leases = store
        .submit_reads_into_leases(&[
            BlockReadOp {
                offset: 0,
                byte_len: 4096,
            },
            BlockReadOp {
                offset: 4096,
                byte_len: 4096,
            },
        ])
        .wait();
    let mut out0 = vec![0u8; 4096];
    let mut out1 = vec![0u8; 4096];
    let l0 = leases[0].as_ref().unwrap().clone();
    let l1 = leases[1].as_ref().unwrap().clone();
    store.pool().read_lease(&l0, &mut out0).unwrap();
    store.pool().read_lease(&l1, &mut out1).unwrap();
    store.pool().release(l0).unwrap();
    store.pool().release(l1).unwrap();
    assert_eq!(out0, blk0);
    assert_eq!(out1, blk1);
    assert_eq!(store.reads_completed(), 2);
    assert_eq!(store.bytes_read(), 8192);
    #[cfg(target_os = "linux")]
    eprintln!(
        "linux ssd read_only_post backend={:?} io_uring={} fixed_buffers_registered={}",
        store.backend(),
        store.backend().is_io_uring(),
        store.fixed_buffers_registered()
    );

    drop(store);
    drop(ro);
    let _ = std::fs::remove_file(&path);
}

#[test]
fn direct_file_reader_read_batch_at_roundtrip() {
    let path = std::env::temp_dir().join(format!(
        "dubu_core_batch_read_test_{}.bin",
        std::process::id()
    ));
    let total_len = 131_333usize;
    let payload: Vec<u8> = (0..total_len)
        .map(|i| ((i * 37 + 13) & 0xFF) as u8)
        .collect();
    std::fs::write(&path, &payload).unwrap();

    let reader = DirectFileReader::open(&path, true).unwrap();
    let mut spans: Vec<(u64, usize)> = Vec::new();
    for i in 0..300usize {
        let off = ((i * 419 + 17) % (total_len - 6000)) as u64;
        let len = match i % 5 {
            0 => 0,
            1 => 257,
            2 => 4096,
            3 => 5133,
            _ => 96,
        };
        spans.push((off, len));
    }
    // Include an unaligned EOF tail span.
    spans.push(((total_len - 77) as u64, 77));

    let batched = reader.read_batch_at(&spans).unwrap();
    assert_eq!(batched.len(), spans.len());
    for (idx, &(off, len)) in spans.iter().enumerate() {
        let mut expected = vec![0u8; len];
        reader.read_exact_at(off, &mut expected).unwrap();
        assert_eq!(
            batched[idx], expected,
            "mismatch at span {idx} ({off}, {len})"
        );
        assert_eq!(batched[idx], &payload[off as usize..off as usize + len]);
    }

    drop(reader);
    let _ = std::fs::remove_file(&path);
}

#[test]
fn direct_file_reader_pipelined_and_multiring_wraparound() {
    let path = std::env::temp_dir().join(format!(
        "dubu_core_pipelined_ring_test_{}.bin",
        std::process::id()
    ));
    let total_len = 512_777usize;
    let payload: Vec<u8> = (0..total_len)
        .map(|i| ((i * 53 + 29) & 0xFF) as u8)
        .collect();
    std::fs::write(&path, &payload).unwrap();

    let reader = DirectFileReader::open(&path, true).unwrap();
    let mut spans: Vec<(u64, usize)> = Vec::new();
    for i in 0..700usize {
        let off = ((i * 733 + 11) % (total_len - 25_000)) as u64;
        let len = match i % 6 {
            0 => 0,
            1 => 128,
            2 => 4096,
            3 => 5133,
            4 => 19_001, // exceeds 16 KiB slot_cap -> skipped fallback
            _ => 8,
        };
        spans.push((off, len));
    }
    spans.push(((total_len - 131) as u64, 131));

    let batched = reader.read_batch_at(&spans).unwrap();
    assert_eq!(batched.len(), spans.len());
    for (idx, &(off, len)) in spans.iter().enumerate() {
        assert_eq!(
            batched[idx],
            &payload[off as usize..off as usize + len],
            "pipelined mismatch at span {idx} ({off}, {len})"
        );
    }

    let n_rings = reader.parallel_uring_count().max(1);
    let chunk_size = spans.len().div_ceil(n_rings);
    let mut multi_out: Vec<Vec<u8>> = (0..spans.len()).map(|_| Vec::new()).collect();
    for (w, chunk) in spans.chunks(chunk_size).enumerate() {
        let base = w * chunk_size;
        reader
            .read_batch_into_ring(w, chunk, |li, bytes| {
                multi_out[base + li] = bytes.to_vec();
            })
            .unwrap();
    }
    for (idx, &(off, len)) in spans.iter().enumerate() {
        assert_eq!(
            multi_out[idx],
            &payload[off as usize..off as usize + len],
            "multiring mismatch at span {idx} ({off}, {len})"
        );
    }
    eprintln!(
        "ssd pipelined test ok: parallel_urings={}",
        reader.parallel_uring_count()
    );

    drop(reader);
    let _ = std::fs::remove_file(&path);
}
