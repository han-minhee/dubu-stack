use super::*;
use dubu_kernels::kernels::{BackendPreference, Device, sampling};

#[test]
fn paged_kv_prefix_reuse_and_rollback() {
    let dev = Device::init(BackendPreference::Auto).unwrap();
    let cfg = KvCacheConfig::for_model(&dev.profile, 2, 2, 64, 128, KvDType::Q8).unwrap();
    let total_blocks = cfg.max_blocks;
    let mut cache = PagedKvCache::new(&dev, cfg).unwrap();

    let mut seq1 = cache.new_sequence(&dev);
    let prompt: Vec<u32> = (0..36).collect();
    let reused1 = cache.prepare_for_tokens(&dev, &mut seq1, &prompt).unwrap();
    assert_eq!(reused1, 0);
    assert_eq!(seq1.block_table.len(), 3);
    seq1.seq_len = prompt.len();
    cache.commit_prefix_blocks(&mut seq1, &prompt);
    cache.free_sequence(&mut seq1);

    let mut seq2 = cache.new_sequence(&dev);
    let mut prompt2: Vec<u32> = (0..32).collect();
    prompt2.extend_from_slice(&[99, 100, 101]);
    let reused2 = cache.prepare_for_tokens(&dev, &mut seq2, &prompt2).unwrap();
    assert_eq!(reused2, 32);
    assert_eq!(seq2.block_table.len(), 3);

    seq2.seq_len = 35;
    cache.rollback(&mut seq2, 32);
    assert_eq!(seq2.block_table.len(), 2);
    cache.free_sequence(&mut seq2);
    assert!(cache.free_block_count() <= total_blocks);
}

#[test]
fn heterogeneous_shared_tied_and_recurrent_kv_savings() {
    let dev = Device::init(BackendPreference::Auto).unwrap();
    let specs = vec![
        LayerKvSpec {
            n_kv_heads: 2,
            head_dim: 64,
            shared_source: None,
            kv_tied_k_v: false,
            is_recurrent: true, // DeltaNet layer: zero KV allocation
            window_size: 0,
            indexer_k_dim: 0,
        },
        LayerKvSpec {
            n_kv_heads: 2,
            head_dim: 128,
            shared_source: None,
            kv_tied_k_v: true, // MLA / K==V tied: 1 buffer instead of 2
            is_recurrent: false,
            window_size: 64,
            indexer_k_dim: 0,
        },
        LayerKvSpec {
            n_kv_heads: 2,
            head_dim: 128,
            shared_source: Some(1), // Shared KV trailing layer: 0 extra bytes
            kv_tied_k_v: true,
            is_recurrent: false,
            window_size: 64,
            indexer_k_dim: 0,
        },
    ];
    let cfg = KvCacheConfig::heterogeneous(&dev.profile, specs, 64, KvDType::F16).unwrap();
    let single_layer_k_bytes = (cfg.max_blocks * cfg.layer_block_words(1) * 4) as u64;
    assert_eq!(cfg.total_bytes(), single_layer_k_bytes);

    let cache = PagedKvCache::new(&dev, cfg).unwrap();
    assert_eq!(cache.k_layers[2].len, cache.k_layers[1].len);
    assert_eq!(cache.k_layers[1].len, cache.v_layers[1].len);
    assert_eq!(cache.k_layers[0].len, 1);
}

#[test]
fn kv_q4h_and_ik_q4h_1m_ctx_footprint_is_exact() {
    let dev = Device::init(BackendPreference::Auto).unwrap();
    let specs = vec![LayerKvSpec::standard(2, 128).with_indexer_k(128); 60];
    let cfg = KvCacheConfig::heterogeneous(&dev.profile, specs, 1_048_576, KvDType::Q4).unwrap();
    assert_eq!(cfg.row_stride_u32(), 17);
    assert_eq!(cfg.indexer_row_stride_u32(0), 17);
    let expected = 60u64 * 1_048_576 * (2 * 2 * 68 + 68);
    assert_eq!(cfg.total_bytes(), expected);
}

#[test]
fn asymmetric_k4v3h_and_k4v2h_savings_and_mla_protection() {
    let dev = Device::init(BackendPreference::Auto).unwrap();
    let specs = vec![LayerKvSpec::standard(4, 128); 4];
    let q4h = KvCacheConfig::heterogeneous(&dev.profile, specs.clone(), 128, KvDType::Q4).unwrap();
    let k4v3h =
        KvCacheConfig::heterogeneous(&dev.profile, specs.clone(), 128, KvDType::K4V3).unwrap();
    let k4v2h = KvCacheConfig::heterogeneous(&dev.profile, specs, 128, KvDType::K4V2).unwrap();
    assert_eq!(q4h.row_stride_u32(), 17);
    assert_eq!(k4v3h.layer_v_row_stride_u32(0), 13);
    assert_eq!(k4v2h.layer_v_row_stride_u32(0), 9);
    assert!(k4v3h.total_bytes() < q4h.total_bytes());
    assert!(k4v2h.total_bytes() < k4v3h.total_bytes());
    let frac_v3 = k4v3h.total_bytes() as f64 / q4h.total_bytes() as f64;
    let frac_v2 = k4v2h.total_bytes() as f64 / q4h.total_bytes() as f64;
    assert!((frac_v3 - (30.0 / 34.0)).abs() < 1e-6);
    assert!((frac_v2 - (26.0 / 34.0)).abs() < 1e-6);

    let mla_specs = vec![LayerKvSpec::mla_latent(576)];
    assert!(
        KvCacheConfig::heterogeneous(&dev.profile, mla_specs.clone(), 64, KvDType::K4V2).is_err()
    );
    let q8 = KvCacheConfig::heterogeneous(&dev.profile, mla_specs, 64, KvDType::Q8).unwrap();
    assert_eq!(q8.effective_layer_kv_dtype(0), KvDType::Q8);
}

#[test]
fn paged_kv_prefix_lru_eviction_prevents_oom() {
    let dev = Device::init(BackendPreference::Auto).unwrap();
    let cfg = KvCacheConfig::for_model(&dev.profile, 1, 1, 32, 64, KvDType::Q8).unwrap();
    assert_eq!(cfg.max_blocks, 4);
    let mut cache = PagedKvCache::new(&dev, cfg).unwrap();

    // Sequence 1 pins 3 blocks in the prefix cache (out of 4 total blocks).
    let p1: Vec<u32> = (0..48).collect();
    let mut s1 = cache.new_sequence(&dev);
    assert_eq!(cache.prepare_for_tokens(&dev, &mut s1, &p1).unwrap(), 0);
    s1.seq_len = p1.len();
    cache.commit_prefix_blocks(&mut s1, &p1);
    cache.free_sequence(&mut s1);

    // Sequence 2 requests 4 brand-new blocks; LRU prefix eviction must reclaim s1's blocks without OutOfBlocks.
    let p2: Vec<u32> = (1000..1060).collect();
    let mut s2 = cache.new_sequence(&dev);
    assert_eq!(cache.prepare_for_tokens(&dev, &mut s2, &p2).unwrap(), 0);
    s2.seq_len = p2.len();
    cache.commit_prefix_blocks(&mut s2, &p2);
    cache.free_sequence(&mut s2);

    let st = cache.offload_stats();
    assert!(st.prefix_evictions >= 3);
    assert_eq!(st.ssd_spills, 0);
}

#[test]
fn paged_kv_ssd_spill_and_bit_exact_restore() {
    let dev = Device::init(BackendPreference::Auto).unwrap();
    let specs = vec![LayerKvSpec::standard(1, 32).with_indexer_k(32)];
    let cfg = KvCacheConfig::heterogeneous(&dev.profile, specs, 64, KvDType::Q8).unwrap();
    assert_eq!(cfg.max_blocks, 4);

    let spill_dir =
        std::env::temp_dir().join(format!("dubu_kv_spill_test_dir_{}", std::process::id()));
    let mut cache = PagedKvCache::with_ssd_spill(&dev, cfg, &spill_dir, 64 * 1024 * 1024).unwrap();

    let k_words = cache.config.layer_block_words(0);
    let ik_words = cache.config.block_size * cache.indexer_row_strides[0];

    // Sequence 1 commits 2 prefix blocks with deterministic GPU data patterns.
    let p1: Vec<u32> = (10..42).collect();
    let mut s1 = cache.new_sequence(&dev);
    assert_eq!(cache.prepare_for_tokens(&dev, &mut s1, &p1).unwrap(), 0);
    assert_eq!(s1.block_table.len(), 2);

    let mut expected_k = Vec::new();
    let mut expected_v = Vec::new();
    let mut expected_ik = Vec::new();
    for (bi, &phys) in s1.block_table.iter().enumerate() {
        let k_pat: Vec<u32> = (0..k_words)
            .map(|i| 0xA000_0000 + (bi as u32) * 10_000 + i as u32)
            .collect();
        let v_pat: Vec<u32> = (0..k_words)
            .map(|i| 0xB000_0000 + (bi as u32) * 10_000 + i as u32)
            .collect();
        let ik_pat: Vec<u32> = (0..ik_words)
            .map(|i| 0xC000_0000 + (bi as u32) * 10_000 + i as u32)
            .collect();
        let gk = dev.create_u32(&k_pat);
        let gv = dev.create_u32(&v_pat);
        let gik = dev.create_u32(&ik_pat);
        sampling::copy_u32_range(
            &dev,
            &gk,
            &cache.k_layers[0],
            0,
            (phys as usize) * k_words,
            k_words,
        );
        sampling::copy_u32_range(
            &dev,
            &gv,
            &cache.v_layers[0],
            0,
            (phys as usize) * k_words,
            k_words,
        );
        sampling::copy_u32_range(
            &dev,
            &gik,
            &cache.indexer_k_layers[0],
            0,
            (phys as usize) * ik_words,
            ik_words,
        );
        expected_k.push(k_pat);
        expected_v.push(v_pat);
        expected_ik.push(ik_pat);
    }
    dev.sync().unwrap();

    s1.seq_len = p1.len();
    cache.commit_prefix_blocks(&mut s1, &p1);
    cache.free_sequence(&mut s1);

    // Sequence 2 allocates all 4 blocks, forcing s1's 2 prefix blocks to spill to SSD.
    let p2: Vec<u32> = (500..560).collect();
    let mut s2 = cache.new_sequence(&dev);
    assert_eq!(cache.prepare_for_tokens(&dev, &mut s2, &p2).unwrap(), 0);
    // Overwrite GPU buffers for s2 so RAM/GPU definitely no longer holds s1's data.
    let zeros_k = dev.zeros_u32(4 * k_words);
    let zeros_ik = dev.zeros_u32(4 * ik_words);
    sampling::copy_u32_range(&dev, &zeros_k, &cache.k_layers[0], 0, 0, 4 * k_words);
    sampling::copy_u32_range(&dev, &zeros_k, &cache.v_layers[0], 0, 0, 4 * k_words);
    sampling::copy_u32_range(
        &dev,
        &zeros_ik,
        &cache.indexer_k_layers[0],
        0,
        0,
        4 * ik_words,
    );
    dev.sync().unwrap();
    s2.seq_len = p2.len();
    cache.commit_prefix_blocks(&mut s2, &p2);
    cache.free_sequence(&mut s2);

    let st_mid = cache.offload_stats();
    assert!(st_mid.ssd_spills >= 2);
    assert!(st_mid.ssd_bytes_written > 0);

    // Sequence 3 arrives with s1's prefix + 1 new token -> must restore both blocks bit-for-bit from SSD!
    let mut p3 = p1.clone();
    p3.push(999);
    let mut s3 = cache.new_sequence(&dev);
    let reused = cache.prepare_for_tokens(&dev, &mut s3, &p3).unwrap();
    assert_eq!(reused, 32);
    dev.sync().unwrap();

    let all_k = dev.read_u32(&cache.k_layers[0]).unwrap();
    let all_v = dev.read_u32(&cache.v_layers[0]).unwrap();
    let all_ik = dev.read_u32(&cache.indexer_k_layers[0]).unwrap();
    for bi in 0..2 {
        let phys = s3.block_table[bi] as usize;
        assert_eq!(
            &all_k[phys * k_words..(phys + 1) * k_words],
            &expected_k[bi][..]
        );
        assert_eq!(
            &all_v[phys * k_words..(phys + 1) * k_words],
            &expected_v[bi][..]
        );
        assert_eq!(
            &all_ik[phys * ik_words..(phys + 1) * ik_words],
            &expected_ik[bi][..]
        );
    }

    let st_end = cache.offload_stats();
    assert!(st_end.ssd_restores >= 2);
    assert!(st_end.ssd_bytes_read > 0);

    cache.free_sequence(&mut s3);
    drop(cache);
    let _ = std::fs::remove_dir_all(&spill_dir);
}

#[test]
fn rollback_and_error_cleanup_do_not_leak_blocks_when_seq_len_zero() {
    let dev = Device::init(BackendPreference::Auto).unwrap();
    let cfg = KvCacheConfig::for_model(&dev.profile, 1, 1, 32, 64, KvDType::Q8).unwrap();
    assert_eq!(cfg.max_blocks, 4);
    let mut cache = PagedKvCache::new(&dev, cfg).unwrap();

    // Sequence commits 2 prefix blocks (`ref_counts == 1` in `prefix_map`).
    let p1: Vec<u32> = (0..32).collect();
    let mut s1 = cache.new_sequence(&dev);
    assert_eq!(cache.prepare_for_tokens(&dev, &mut s1, &p1).unwrap(), 0);
    s1.seq_len = p1.len();
    cache.commit_prefix_blocks(&mut s1, &p1);
    cache.free_sequence(&mut s1);
    assert_eq!(cache.free_block_count(), 2);

    // Request 5 blocks (> 4 max_blocks) reusing p1: `ensure_capacity` must roll back `s2` so
    // the reused prefix blocks do not stay pinned at `ref_counts == 2`.
    let p_too_long: Vec<u32> = (0..80).collect();
    let mut s2 = cache.new_sequence(&dev);
    assert!(
        cache
            .prepare_for_tokens(&dev, &mut s2, &p_too_long)
            .is_err()
    );
    assert_eq!(cache.free_block_count(), 2);

    // Allocate 3 blocks for `s3` (`seq.seq_len == 0`), then `free_sequence` without ever advancing `seq_len`.
    let mut s3 = cache.new_sequence(&dev);
    cache.ensure_capacity(&dev, &mut s3, 48).unwrap();
    assert_eq!(s3.seq_len, 0);
    cache.free_sequence(&mut s3);

    // All 4 blocks must still be evictable/allocatable for a subsequent 4-block sequence.
    let p_full: Vec<u32> = (1000..1064).collect();
    let mut s4 = cache.new_sequence(&dev);
    assert_eq!(cache.prepare_for_tokens(&dev, &mut s4, &p_full).unwrap(), 0);
    cache.free_sequence(&mut s4);
}

#[test]
fn paged_kv_hybrid_recurrent_checkpoint_and_o1_lru() {
    let dev = Device::init(BackendPreference::Auto).unwrap();
    let specs = vec![LayerKvSpec::recurrent(), LayerKvSpec::standard(1, 32)];
    let cfg = KvCacheConfig::heterogeneous(&dev.profile, specs, 64, KvDType::Q8).unwrap();
    let mut cache = PagedKvCache::new(&dev, cfg).unwrap();

    let p1: Vec<u32> = (1..=20).collect();
    let mut s1 = cache.new_sequence(&dev);
    assert_eq!(cache.prepare_for_tokens(&dev, &mut s1, &p1).unwrap(), 0);
    let c_pat: Vec<f32> = (0..64).map(|i| i as f32 * 0.25 + 1.0).collect();
    let s_pat: Vec<f32> = (0..128).map(|i| (i as f32) * 0.5 - 3.0).collect();
    s1.conv_states.insert(0, dev.create_f32(&c_pat));
    s1.ssm_states.insert(0, dev.create_f32(&s_pat));
    s1.seq_len = 16;
    cache.save_recurrent_checkpoint(&dev, &mut s1, &p1[..16]);
    dev.sync().unwrap();
    cache.free_sequence(&mut s1);

    // Turn 2 shares the first 16 tokens plus new tokens -> must restore block + GPU recurrent buffers bit-for-bit.
    let mut p2 = p1[..16].to_vec();
    p2.extend_from_slice(&[99, 100, 101, 102]);
    let mut s2 = cache.new_sequence(&dev);
    let reused = cache.prepare_for_tokens(&dev, &mut s2, &p2).unwrap();
    assert_eq!(reused, 16);
    assert_eq!(s2.seq_len, 16);
    assert_eq!(dev.read_f32(&s2.conv_states[&0]).unwrap(), c_pat);
    assert_eq!(dev.read_f32(&s2.ssm_states[&0]).unwrap(), s_pat);
    cache.free_sequence(&mut s2);

    // O(1) LruIndex touch updates recency cleanly
    let mut lru = LruIndex::default();
    lru.touch(10);
    lru.touch(20);
    lru.touch(10); // moves 10 after 20
    assert_eq!(lru.pop_oldest_matching(|_| true), Some(20));
    assert_eq!(lru.pop_oldest_matching(|_| true), Some(10));
    assert_eq!(lru.pop_oldest_matching(|_| true), None);
}

#[test]
fn prefix_reuse_and_prefix_hashes_sync_gpu_table() {
    let dev = Device::init(BackendPreference::Auto).unwrap();
    let mut cfg = KvCacheConfig::for_model(&dev.profile, 1, 2, 128, 64, KvDType::Q4).unwrap();
    cfg.block_size = 16;
    let mut cache = PagedKvCache::new(&dev, cfg).unwrap();

    let p1: Vec<u32> = (10..30).collect();
    let mut s1 = cache.new_sequence(&dev);
    assert_eq!(cache.prepare_for_tokens(&dev, &mut s1, &p1).unwrap(), 0);
    cache.commit_prefix_blocks(&mut s1, &p1);

    let mut p2 = p1[..16].to_vec();
    p2.extend_from_slice(&[101, 102, 103, 104]);
    let mut s2 = cache.new_sequence(&dev);
    assert_eq!(cache.prepare_for_tokens(&dev, &mut s2, &p2).unwrap(), 16);
    let gpu_bt2 = dev.read_u32(&s2.gpu_table).unwrap();
    assert_eq!(gpu_bt2[..s2.block_table.len()], s2.block_table[..]);

    // Simulate TP worker receiving hashes first, then ensure_capacity during Forward.
    let hashes = s2.prefix_hashes.clone();
    let mut s_worker = cache.new_sequence(&dev);
    assert_eq!(
        cache
            .prepare_for_prefix_hashes(&dev, &mut s_worker, &hashes)
            .unwrap(),
        16
    );
    let gpu_w_pre = dev.read_u32(&s_worker.gpu_table).unwrap();
    assert_eq!(
        gpu_w_pre[..s_worker.block_table.len()],
        s_worker.block_table[..]
    );

    cache
        .ensure_capacity(&dev, &mut s_worker, p2.len())
        .unwrap();
    let gpu_w_post = dev.read_u32(&s_worker.gpu_table).unwrap();
    assert_eq!(
        gpu_w_post[..s_worker.block_table.len()],
        s_worker.block_table[..]
    );

    cache.free_sequence(&mut s_worker);
    cache.free_sequence(&mut s2);
    cache.free_sequence(&mut s1);
}

#[test]
fn kv_compaction_sink_sliding_zero_copy_preserves_sinks_and_frees_blocks() {
    let dev = Device::init(BackendPreference::Auto).unwrap();
    let cfg = KvCacheConfig::for_model(&dev.profile, 1, 1, 32, 128, KvDType::F16).unwrap();
    let block_words = cfg.layer_block_words(0);
    let tok_words = cfg.layer_row_stride_u32(0);
    let mut cache = PagedKvCache::new(&dev, cfg).unwrap();

    let prompt: Vec<u32> = (0..96).collect(); // 6 blocks * 16
    let mut seq = cache.new_sequence(&dev);
    assert_eq!(
        cache.prepare_for_tokens(&dev, &mut seq, &prompt).unwrap(),
        0
    );
    assert_eq!(seq.block_table.len(), 6);
    let free_before = cache.free_block_count();

    // Write distinct token markers into K and V caches so we verify sink + recent preservation.
    for pos in 0..96usize {
        let blk = seq.block_table[pos / 16] as usize;
        let slot = pos % 16;
        let word_off = (blk * 16 + slot) * tok_words;
        let k_val = half::f16::from_f32((pos as f32) + 1.0).to_bits() as u32;
        let v_val = half::f16::from_f32((pos as f32) + 1001.0).to_bits() as u32;
        let gk = dev.create_u32(&vec![k_val; tok_words]);
        let gv = dev.create_u32(&vec![v_val; tok_words]);
        sampling::copy_u32_range(&dev, &gk, &cache.k_layers[0], 0, word_off, tok_words);
        sampling::copy_u32_range(&dev, &gv, &cache.v_layers[0], 0, word_off, tok_words);
    }
    dev.sync().unwrap();
    seq.seq_len = 96;
    seq.token_history = prompt.clone();

    let report = cache
        .compact_sequence(
            &dev,
            &mut seq,
            KvCompactionPolicy::SinkSliding {
                sink_tokens: 16,
                recent_tokens: 32,
            },
            None,
            None,
        )
        .unwrap();
    assert!(report.zero_copy_block_shift);
    assert_eq!(report.tokens_before, 96);
    assert_eq!(report.tokens_after, 48);
    assert_eq!(report.tokens_evicted, 48);
    assert_eq!(report.blocks_freed, 3);
    assert_eq!(seq.seq_len, 48);
    assert_eq!(seq.block_table.len(), 3);
    assert_eq!(cache.free_block_count(), free_before + 3);
    assert_eq!(seq.token_history.len(), 48);
    assert_eq!(&seq.token_history[..16], &prompt[..16]);
    assert_eq!(&seq.token_history[16..], &prompt[64..96]);

    let gpu_bt = dev.read_u32(&seq.gpu_table).unwrap();
    assert_eq!(&gpu_bt[..3], &seq.block_table[..]);

    let all_k = dev.read_u32(&cache.k_layers[0]).unwrap();
    let check_pos = |new_pos: usize, orig_pos: usize| {
        let blk = seq.block_table[new_pos / 16] as usize;
        let slot = new_pos % 16;
        let w = all_k[(blk * 16 + slot) * tok_words];
        let decoded = half::f16::from_bits((w & 0xFFFF) as u16).to_f32();
        assert!((decoded - ((orig_pos as f32) + 1.0)).abs() < 1e-2);
    };
    check_pos(0, 0);
    check_pos(15, 15);
    check_pos(16, 64);
    check_pos(47, 95);
    assert_eq!(cache.compaction_stats().compactions, 1);
    let _ = block_words;

    cache.free_sequence(&mut seq);
}

#[test]
fn kv_compaction_attention_matching_merges_values_and_shifts_rope_f16_and_q8() {
    let dev = Device::init(BackendPreference::Auto).unwrap();
    for dtype in [KvDType::F16, KvDType::Q8] {
        let cfg = KvCacheConfig::for_model(&dev.profile, 1, 1, 32, 64, dtype).unwrap();
        let stride = cfg.layer_row_stride_u32(0);
        let mut cache = PagedKvCache::new(&dev, cfg).unwrap();

        let seq_len = 48usize;
        let prompt: Vec<u32> = (0..seq_len as u32).collect();
        let mut seq = cache.new_sequence(&dev);
        cache.prepare_for_tokens(&dev, &mut seq, &prompt).unwrap();
        seq.seq_len = seq_len;
        seq.token_history = prompt.clone();

        // Craft deterministic K and V vectors across 48 tokens:
        // Middle tokens 10..32 have matching keys on pairs (10..20) & (20..30) so merging triggers.
        for pos in 0..seq_len {
            let blk = seq.block_table[pos / 16] as usize;
            let slot = pos % 16;
            let row_base = (blk * 16 + slot) * stride;
            let mut k_f32 = vec![0.0f32; 32];
            let mut v_f32 = vec![0.0f32; 32];
            for d in 0..32 {
                k_f32[d] = if (8..32).contains(&pos) {
                    ((pos % 4) as f32 + 1.0) * ((d as f32 + 1.0) * 0.1)
                } else {
                    ((pos as f32) + 1.0) * 0.05
                };
                v_f32[d] = (pos as f32) + 1.0;
            }
            let (k_words, v_words) = match dtype {
                KvDType::F16 => {
                    let enc = |xs: &[f32]| -> Vec<u32> {
                        (0..16)
                            .map(|i| {
                                let lo = half::f16::from_f32(xs[i * 2]).to_bits() as u32;
                                let hi = half::f16::from_f32(xs[i * 2 + 1]).to_bits() as u32;
                                lo | (hi << 16)
                            })
                            .collect()
                    };
                    (enc(&k_f32), enc(&v_f32))
                }
                KvDType::Q8 => {
                    let enc = |xs: &[f32]| -> Vec<u32> {
                        let max_abs = xs.iter().fold(0.0f32, |m, &x| m.max(x.abs()));
                        let d = if max_abs > 0.0 { max_abs / 127.0 } else { 0.0 };
                        let inv_d = if d > 0.0 { 1.0 / d } else { 0.0 };
                        let mut out = vec![0u32; 9];
                        out[0] = half::f16::from_f32(d).to_bits() as u32;
                        for w in 0..8 {
                            let mut p = 0u32;
                            for bi in 0..4 {
                                let q = (xs[w * 4 + bi] * inv_d).round().clamp(-127.0, 127.0) as i8;
                                p |= ((q as u8) as u32) << (bi * 8);
                            }
                            out[1 + w] = p;
                        }
                        out
                    };
                    (enc(&k_f32), enc(&v_f32))
                }
                KvDType::Q4 | KvDType::K4V3 | KvDType::K4V2 => unreachable!(),
            };
            let gk = dev.create_u32(&k_words);
            let gv = dev.create_u32(&v_words);
            sampling::copy_u32_range(&dev, &gk, &cache.k_layers[0], 0, row_base, k_words.len());
            sampling::copy_u32_range(&dev, &gv, &cache.v_layers[0], 0, row_base, v_words.len());
        }
        dev.sync().unwrap();

        let report = cache
            .compact_sequence(
                &dev,
                &mut seq,
                KvCompactionPolicy::AttentionMatching {
                    sink_tokens: 8,
                    recent_tokens: 16,
                    budget_tokens: 32,
                },
                Some(KvRopeShiftSpec {
                    rot_dim: 32,
                    rope_offset: 0,
                    theta: 10_000.0,
                    neox: true,
                }),
                None,
            )
            .unwrap();
        assert!(!report.zero_copy_block_shift);
        assert_eq!(report.tokens_before, 48);
        assert_eq!(report.tokens_after, 32);
        assert_eq!(report.tokens_evicted, 16);
        assert!(
            report.tokens_merged > 0,
            "expected value merges for {dtype:?}"
        );
        assert_eq!(seq.seq_len, 32);
        assert_eq!(seq.block_table.len(), 2);
        assert_eq!(seq.token_history.len(), 32);
        assert_eq!(&seq.token_history[..8], &prompt[..8]);
        assert_eq!(&seq.token_history[8 + 8..], &prompt[32..48]);

        cache.free_sequence(&mut seq);
    }
}

#[test]
fn kv_compaction_succeeds_under_zero_free_blocks_and_preserves_shared_prefix() {
    let dev = Device::init(BackendPreference::Auto).unwrap();
    let cfg = KvCacheConfig::for_model(&dev.profile, 1, 1, 32, 64, KvDType::F16).unwrap();
    assert_eq!(cfg.max_blocks, 4);
    let tok_words = cfg.layer_row_stride_u32(0);
    let mut cache = PagedKvCache::new(&dev, cfg).unwrap();

    // Sequence 1 commits a shared 1-block (16-token) prefix.
    let prefix_toks: Vec<u32> = (100..116).collect();
    let mut s1 = cache.new_sequence(&dev);
    cache
        .prepare_for_tokens(&dev, &mut s1, &prefix_toks)
        .unwrap();
    let p0_blk = s1.block_table[0];
    let sentinel = half::f16::from_f32(77.5).to_bits() as u32;
    let gs = dev.create_u32(&vec![sentinel; tok_words]);
    sampling::copy_u32_range(
        &dev,
        &gs,
        &cache.k_layers[0],
        0,
        (p0_blk as usize) * 16 * tok_words,
        tok_words,
    );
    dev.sync().unwrap();
    s1.seq_len = 16;
    cache.commit_prefix_blocks(&mut s1, &prefix_toks);

    // Sequence 2 reuses the shared prefix block and fills all remaining 3 blocks (0 free blocks!).
    let mut full_toks = prefix_toks.clone();
    full_toks.extend(200..248);
    let mut s2 = cache.new_sequence(&dev);
    assert_eq!(
        cache.prepare_for_tokens(&dev, &mut s2, &full_toks).unwrap(),
        16
    );
    s2.seq_len = 64;
    s2.token_history = full_toks;
    assert_eq!(cache.free_block_count(), 0);

    // Compact s2 with non-block-aligned sink (sink=4 < 16) while free_block_count() == 0.
    // Copy-on-write MUST NOT overwrite shared block `p0_blk` in place and must NOT deadlock on OutOfBlocks.
    let report = cache
        .compact_sequence(
            &dev,
            &mut s2,
            KvCompactionPolicy::AttentionMatching {
                sink_tokens: 4,
                recent_tokens: 16,
                budget_tokens: 32,
            },
            None,
            None,
        )
        .unwrap();
    assert_eq!(report.tokens_after, 32);
    assert_eq!(s2.block_table.len(), 2);
    assert!(!s2.block_table.contains(&p0_blk));

    let k_all = dev.read_u32(&cache.k_layers[0]).unwrap();
    assert_eq!(k_all[(p0_blk as usize) * 16 * tok_words], sentinel);

    cache.free_sequence(&mut s2);
    cache.free_sequence(&mut s1);
}

#[test]
fn paged_kv_ssd_batched_parallel_restore_and_async_writeback() {
    let dev = Device::init(BackendPreference::Auto).unwrap();
    let specs = vec![LayerKvSpec::standard(1, 32).with_indexer_k(32)];
    let cfg = KvCacheConfig::heterogeneous(&dev.profile, specs, 64, KvDType::Q8).unwrap();
    assert_eq!(cfg.max_blocks, 4);

    let spill_dir = std::env::temp_dir().join(format!(
        "dubu_kv_batch_spill_test_dir_{}",
        std::process::id()
    ));
    let mut cache = PagedKvCache::with_ssd_spill_options(
        &dev,
        cfg,
        &spill_dir,
        KvSsdSpillOptions {
            max_bytes: 64 * 1024 * 1024,
            io_threads: 2,
            use_direct_io: true,
            max_inflight_writes: 8,
            ..Default::default()
        },
    )
    .unwrap();

    let k_words = cache.config.layer_block_words(0);
    let ik_words = cache.config.block_size * cache.indexer_row_strides[0];

    let fill_seq = |cache: &mut PagedKvCache, tokens: &[u32], seed: u32| {
        let mut s = cache.new_sequence(&dev);
        assert_eq!(cache.prepare_for_tokens(&dev, &mut s, tokens).unwrap(), 0);
        let mut exp = Vec::new();
        for (bi, &phys) in s.block_table.iter().enumerate() {
            let k_pat: Vec<u32> = (0..k_words)
                .map(|i| seed + 0x1000_0000 + (bi as u32) * 1000 + i as u32)
                .collect();
            let v_pat: Vec<u32> = (0..k_words)
                .map(|i| seed + 0x2000_0000 + (bi as u32) * 1000 + i as u32)
                .collect();
            let ik_pat: Vec<u32> = (0..ik_words)
                .map(|i| seed + 0x3000_0000 + (bi as u32) * 1000 + i as u32)
                .collect();
            sampling::copy_u32_range(
                &dev,
                &dev.create_u32(&k_pat),
                &cache.k_layers[0],
                0,
                (phys as usize) * k_words,
                k_words,
            );
            sampling::copy_u32_range(
                &dev,
                &dev.create_u32(&v_pat),
                &cache.v_layers[0],
                0,
                (phys as usize) * k_words,
                k_words,
            );
            sampling::copy_u32_range(
                &dev,
                &dev.create_u32(&ik_pat),
                &cache.indexer_k_layers[0],
                0,
                (phys as usize) * ik_words,
                ik_words,
            );
            exp.push((k_pat, v_pat, ik_pat));
        }
        dev.sync().unwrap();
        s.seq_len = tokens.len();
        cache.commit_prefix_blocks(&mut s, tokens);
        cache.free_sequence(&mut s);
        exp
    };

    // Seq A commits 3 prefix blocks, then Seq B allocates 4 blocks -> spills A's 3 blocks asynchronously.
    let p_a: Vec<u32> = (100..150).collect();
    let exp_a = fill_seq(&mut cache, &p_a, 0x0100_0000);
    let p_b: Vec<u32> = (1000..1060).collect();
    let _exp_b = fill_seq(&mut cache, &p_b, 0x0200_0000);

    // Immediate restore without explicit flush exercises both in-flight coherency and batched restore.
    let mut p_a_next = p_a[..48].to_vec();
    p_a_next.push(777);
    let mut s_a2 = cache.new_sequence(&dev);
    assert_eq!(
        cache
            .prepare_for_tokens(&dev, &mut s_a2, &p_a_next)
            .unwrap(),
        48
    );
    dev.sync().unwrap();
    let all_k = dev.read_u32(&cache.k_layers[0]).unwrap();
    let all_v = dev.read_u32(&cache.v_layers[0]).unwrap();
    let all_ik = dev.read_u32(&cache.indexer_k_layers[0]).unwrap();
    for bi in 0..3 {
        let phys = s_a2.block_table[bi] as usize;
        assert_eq!(
            &all_k[phys * k_words..(phys + 1) * k_words],
            &exp_a[bi].0[..]
        );
        assert_eq!(
            &all_v[phys * k_words..(phys + 1) * k_words],
            &exp_a[bi].1[..]
        );
        assert_eq!(
            &all_ik[phys * ik_words..(phys + 1) * ik_words],
            &exp_a[bi].2[..]
        );
    }
    cache.free_sequence(&mut s_a2);

    // Now force Seq B's 3 prefix blocks to spill, flush async writes to disk, and verify batched parallel restore.
    let p_c: Vec<u32> = (2000..2060).collect();
    let _ = fill_seq(&mut cache, &p_c, 0x0300_0000);
    cache.flush_ssd_spills().unwrap();
    assert_eq!(cache.offload_stats().ssd_async_writes_inflight, 0);

    let mut p_b_next = p_b[..48].to_vec();
    p_b_next.push(888);
    let mut s_b2 = cache.new_sequence(&dev);
    assert_eq!(
        cache
            .prepare_for_tokens(&dev, &mut s_b2, &p_b_next)
            .unwrap(),
        48
    );
    cache.free_sequence(&mut s_b2);
    cache.flush_ssd_spills().unwrap();

    let st = cache.offload_stats();
    assert!(st.ssd_spills >= 6);
    assert!(st.ssd_restores >= 6);
    assert!(st.ssd_batch_restores >= 2);
    assert_eq!(st.ssd_async_writes_inflight, 0);

    drop(cache);
    let _ = std::fs::remove_dir_all(&spill_dir);
}

#[test]
fn kv_dtype_parse_and_names() {
    assert_eq!(KvDType::F16.name(), "f16");
    assert_eq!(KvDType::Q8.name(), "q8");
    assert_eq!(KvDType::Q4.name(), "q4");
    assert_eq!(KvDType::K4V3.name(), "k4v3");
    assert_eq!(KvDType::K4V2.name(), "k4v2");

    for (raw, expected) in [
        ("f16", KvDType::F16),
        ("q8", KvDType::Q8),
        ("q4", KvDType::Q4),
        ("k4v3", KvDType::K4V3),
        ("k4v2", KvDType::K4V2),
    ] {
        assert_eq!(KvDType::parse(raw).unwrap(), expected, "raw={raw}");
    }
    for legacy in [
        "fp16", "q8_0", "q4h", "q4_h", "k4v3h", "k4_v3_h", "k4v2h", "k4_v2_h",
    ] {
        assert!(
            KvDType::parse(legacy).is_err(),
            "legacy alias {legacy} must be rejected"
        );
    }
    assert!(KvDType::parse("unknown_kv").is_err());
}

#[test]
fn speculative_cow_state_blocks_ssd_flush_and_rollback_bumps_generation() {
    use dubu_core::objects::{InstanceRef, KvState};

    let dev = Device::init(BackendPreference::Auto).unwrap();
    let cfg = KvCacheConfig::for_model(&dev.profile, 2, 2, 64, 64, KvDType::F16).unwrap();
    let spill_dir = std::env::temp_dir().join(format!(
        "dubu-kv-spec-test-{}-{}",
        std::process::id(),
        std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .unwrap()
            .as_nanos()
    ));
    let mut cache = PagedKvCache::with_ssd_spill_options(
        &dev,
        cfg,
        &spill_dir,
        KvSsdSpillOptions {
            max_bytes: 16 * 1024 * 1024,
            io_threads: 1,
            use_direct_io: false,
            max_inflight_writes: 4,
            daily_tbw_budget_bytes: None,
            decode_kv_prefetch_enabled: false,
            persist: None,
        },
    )
    .unwrap();

    let mut seq1 = cache.new_sequence(&dev);
    let tokens1: Vec<u32> = (0..64).collect();
    cache.prepare_for_tokens(&dev, &mut seq1, &tokens1).unwrap();
    seq1.seq_len = tokens1.len();
    cache.commit_prefix_blocks(&mut seq1, &tokens1);

    // Mark blocks speculative after commit -> eviction must NOT flush them to SSD.
    cache.mark_speculative_blocks(&seq1, 0, 7);
    let blk0 = seq1.block_table[0];
    let gen_before = cache.block_generation(blk0).unwrap();
    assert!(matches!(
        cache.block_state(blk0),
        Some(KvState::Speculative { branch_id: 7, .. })
    ));
    cache.free_sequence(&mut seq1);

    let mut seq2 = cache.new_sequence(&dev);
    let tokens2: Vec<u32> = (1000..1064).collect();
    cache.prepare_for_tokens(&dev, &mut seq2, &tokens2).unwrap();
    assert_eq!(cache.offload_stats().ssd_spills, 0);
    assert!(cache.offload_stats().prefix_evictions >= 1);

    // Rollback invalidates released blocks and bumps generation.
    let blk_tail = *seq2.block_table.last().unwrap();
    let tail_gen_before = cache.block_generation(blk_tail).unwrap();
    cache.rollback(&mut seq2, 16);
    assert!(cache.block_generation(blk_tail).unwrap() > tail_gen_before);
    assert_eq!(cache.block_state(blk_tail), Some(KvState::Invalidated));
    assert!(cache.block_generation(blk0).unwrap() > gen_before);

    // Stale async restore completion drops cleanly and increments stale_cqe_drops.
    let target_gen = cache
        .begin_block_restore(
            blk_tail,
            InstanceRef {
                id: 1,
                generation: 1,
            },
        )
        .unwrap();
    assert!(!cache.handle_async_restore_completion(blk_tail, target_gen.wrapping_sub(1)));
    assert_eq!(cache.offload_stats().stale_cqe_drops, 1);
    assert!(cache.handle_async_restore_completion(blk_tail, target_gen));
    assert!(matches!(
        cache.block_state(blk_tail),
        Some(KvState::Committed { .. })
    ));

    cache.free_sequence(&mut seq2);
    drop(cache);
    let _ = std::fs::remove_dir_all(&spill_dir);
}

#[test]
fn fenced_block_retirement_waits_for_hal_progress() {
    use dubu_core::hal::Queue;
    use dubu_core::hal::QueueKind;

    let dev = Device::init(BackendPreference::Auto).unwrap();
    let cfg = KvCacheConfig::for_model(&dev.profile, 1, 2, 64, 64, KvDType::F16).unwrap();
    let mut cache = PagedKvCache::new(&dev, cfg).unwrap();

    let mut seq = cache.new_sequence(&dev);
    let tokens: Vec<u32> = (0..16).collect();
    cache.prepare_for_tokens(&dev, &mut seq, &tokens).unwrap();
    let phys = seq.block_table.pop().unwrap();
    let free_before = cache.free_block_count();

    let mut q = dev.queue(QueueKind::Compute);
    let fence = q.next_fence();
    cache.retire_block_fenced(phys, fence);
    assert_eq!(cache.free_block_count(), free_before);
    assert_eq!(cache.offload_stats().retired_pending_blocks, 1);
    assert_eq!(cache.reclaim_retired_blocks(dev.hal_progress().as_ref()), 0);

    dev.hal_progress().mark_completed(fence);
    assert_eq!(cache.reclaim_retired_blocks(dev.hal_progress().as_ref()), 1);
    assert_eq!(cache.free_block_count(), free_before + 1);
    assert_eq!(cache.offload_stats().retired_pending_blocks, 0);
}

#[test]
fn nvme_tbw_guard_suppresses_spills_past_daily_budget() {
    let dev = Device::init(BackendPreference::Auto).unwrap();
    let cfg = KvCacheConfig::for_model(&dev.profile, 2, 2, 64, 64, KvDType::F16).unwrap();
    let one_record_bytes = {
        let mut b = 0u64;
        for l in 0..cfg.n_layers {
            b += (cfg.layer_block_words(l) + cfg.layer_v_block_words(l)) as u64 * 4;
        }
        b
    };
    let spill_dir = std::env::temp_dir().join(format!(
        "dubu-kv-tbw-test-{}-{}",
        std::process::id(),
        std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .unwrap()
            .as_nanos()
    ));
    let mut cache = PagedKvCache::with_ssd_spill_options(
        &dev,
        cfg,
        &spill_dir,
        KvSsdSpillOptions {
            max_bytes: 16 * 1024 * 1024,
            io_threads: 1,
            use_direct_io: false,
            max_inflight_writes: 4,
            // Allow exactly one block spill before suppressing opportunistic KV writes.
            daily_tbw_budget_bytes: Some(one_record_bytes),
            decode_kv_prefetch_enabled: false,
            persist: None,
        },
    )
    .unwrap();

    let mut seq1 = cache.new_sequence(&dev);
    let tokens1: Vec<u32> = (0..64).collect();
    cache.prepare_for_tokens(&dev, &mut seq1, &tokens1).unwrap();
    seq1.seq_len = tokens1.len();
    cache.commit_prefix_blocks(&mut seq1, &tokens1);
    cache.free_sequence(&mut seq1);

    let mut seq2 = cache.new_sequence(&dev);
    let tokens2: Vec<u32> = (2000..2064).collect();
    cache.prepare_for_tokens(&dev, &mut seq2, &tokens2).unwrap();
    cache.flush_ssd_spills().unwrap();

    let st = cache.offload_stats();
    assert_eq!(st.ssd_spills, 1);
    assert!(st.tbw_suppressed_spills >= 1);

    cache.free_sequence(&mut seq2);
    drop(cache);
    let _ = std::fs::remove_dir_all(&spill_dir);
}

#[test]
fn prefix_kv_load_vs_recompute_switches_at_crossover() {
    let dev = Device::init(BackendPreference::Auto).unwrap();
    let cfg = KvCacheConfig::for_model(&dev.profile, 1, 2, 64, 64, KvDType::F16).unwrap();
    let mut cache = PagedKvCache::new(&dev, cfg).unwrap();

    // H100 + Llama-3-70B parameters (RFC Table 10): crossover is ~1.404 GB/s.
    assert!(cache.should_load_prefix_from_ssd(327_680.0, 70.0e9, 600.0e12, 12.0e9));
    assert!(!cache.should_load_prefix_from_ssd(327_680.0, 70.0e9, 600.0e12, 0.5e9));
    assert_eq!(cache.offload_stats().recompute_skips, 1);
}

#[test]
fn paged_kv_tiered_spill_cascade_and_speculative_guard() {
    use dubu_core::core::{SpillAccessPath, SpillTierConfig, SpillTierKind};

    let dev = Device::init(BackendPreference::Auto).unwrap();
    let cfg = KvCacheConfig::for_model(&dev.profile, 1, 2, 64, 64, KvDType::F16).unwrap();
    assert_eq!(cfg.max_blocks, 4);
    let rec_bytes = (cfg.layer_block_words(0) + cfg.layer_v_block_words(0)) * 4;

    let spill_dir = std::env::temp_dir().join(format!(
        "dubu_kv_tiered_spill_{}_{}",
        std::process::id(),
        std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .unwrap()
            .as_nanos()
    ));
    let tiers = vec![
        SpillTierConfig {
            id: "ram-tier".to_owned(),
            kind: SpillTierKind::SlowRam,
            access: Some(SpillAccessPath::HostStaged),
            capacity_gib: Some((rec_bytes as f64) / (1024.0 * 1024.0 * 1024.0)),
            bandwidth_gbs: None,
            latency_us: None,
            path: None,
            cache_mb: None,
            io_threads: None,
            direct_io: None,
            daily_tbw_budget_gb: None,
            enabled: Some(true),
        },
        SpillTierConfig {
            id: "ssd-tier".to_owned(),
            kind: SpillTierKind::NvmeSsd,
            access: Some(SpillAccessPath::BufferedFileIo),
            capacity_gib: Some(4.0 / 1024.0), // 4 MiB
            bandwidth_gbs: None,
            latency_us: None,
            path: Some(spill_dir.clone()),
            cache_mb: None,
            io_threads: Some(2),
            direct_io: Some(false),
            daily_tbw_budget_gb: None,
            enabled: Some(true),
        },
    ];
    let mut cache = PagedKvCache::with_spill_tiers(&dev, cfg, &tiers, None).unwrap();

    let mut seq1 = cache.new_sequence(&dev);
    let tokens1: Vec<u32> = (0..64).collect();
    cache.prepare_for_tokens(&dev, &mut seq1, &tokens1).unwrap();
    seq1.seq_len = tokens1.len();
    cache.commit_prefix_blocks(&mut seq1, &tokens1);
    // Mark the 4th block speculative: speculative blocks must NEVER spill to storage.
    cache.mark_speculative_blocks(&seq1, 3, 7);
    cache.free_sequence(&mut seq1);

    // Evict committed blocks into RAM -> SSD cascade.
    let mut seq2 = cache.new_sequence(&dev);
    let tokens2: Vec<u32> = (4000..4064).collect();
    cache.prepare_for_tokens(&dev, &mut seq2, &tokens2).unwrap();

    let st = cache.offload_stats();
    assert_eq!(st.spill_tier_stats.len(), 2);
    assert_eq!(st.spill_tier_stats[0].tier_id, "ram-tier");
    assert_eq!(st.spill_tier_stats[1].tier_id, "ssd-tier");
    assert!(st.ssd_spills >= 1);
    assert!(st.ssd_spills <= 3); // 4th block was speculative and skipped

    cache.free_sequence(&mut seq2);
    drop(cache);
    let _ = std::fs::remove_dir_all(&spill_dir);
}
