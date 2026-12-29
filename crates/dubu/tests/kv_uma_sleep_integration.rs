use std::fs::{self, OpenOptions};
use std::io::{Read, Seek, SeekFrom, Write};
use std::path::PathBuf;
use std::sync::Arc;
use std::sync::atomic::{AtomicU64, Ordering};
use std::time::Duration;

use dubu::tooling::engine::{Engine, EngineConfig, GenerateParams};
use dubu::tooling::gguf::test_support::write_synthetic_qwen3_gguf;
use dubu::tooling::kernels::{BackendPreference, Device};
use dubu::tooling::kv::{
    EvictionClass, KV_MANIFEST_FILENAME, KV_RECURRENT_FILENAME, KV_STORE_FILENAME, KvCacheConfig,
    KvDType, KvPersistOptions, KvSsdSpillOptions, LayerKvSpec, PagedKvCache, RadixPrefixIndex,
    SleepLevel, SleepState, crc32,
};

static SEQ: AtomicU64 = AtomicU64::new(1);

struct TempDir(PathBuf);

impl TempDir {
    fn new(tag: &str) -> Self {
        let id = SEQ.fetch_add(1, Ordering::Relaxed);
        let dir = std::env::temp_dir().join(format!(
            "dubu_kv_uma_sleep_{tag}_{}_{}",
            std::process::id(),
            id
        ));
        fs::create_dir_all(&dir).unwrap();
        Self(dir)
    }
}

impl Drop for TempDir {
    fn drop(&mut self) {
        let _ = fs::remove_dir_all(&self.0);
    }
}

fn persist_opts(
    dir: &TempDir,
    fingerprint: &str,
    min_hits: u32,
    tbw: Option<u64>,
) -> KvSsdSpillOptions {
    KvSsdSpillOptions {
        max_bytes: 32 * 1024 * 1024,
        io_threads: 1,
        use_direct_io: false,
        max_inflight_writes: 4,
        daily_tbw_budget_bytes: tbw,
        decode_kv_prefetch_enabled: false,
        persist: Some(KvPersistOptions {
            dir: dir.0.clone(),
            model_fingerprint: fingerprint.to_owned(),
            min_hits_to_persist: min_hits,
        }),
    }
}

#[test]
fn radix_prefix_index_compresses_paths_and_isolates_lora_scopes() {
    let mut radix = RadixPrefixIndex::new(16);
    let base_chain = [1u64, 2, 3, 4, 5];
    let branch_chain = [1u64, 2, 99, 100];
    let lora_chain = [1u64, 2, 3];

    radix.insert_chain(
        0,
        &base_chain,
        true,
        false,
        EvictionClass::Interactive,
        true,
    );
    // Single linear chain compresses to root + 1 leaf node (2 nodes total).
    assert_eq!(radix.node_count(), 2);

    radix.insert_chain(0, &branch_chain, false, true, EvictionClass::Normal, false);
    radix.insert_chain(7, &lora_chain, true, false, EvictionClass::Normal, true);

    let m_base = radix.match_hashes(0, &[1, 2, 3, 4, 5, 6]);
    assert_eq!(m_base.ram_tokens, 5 * 16);
    assert_eq!(m_base.ssd_tokens, 0);
    assert_eq!(m_base.total_tokens, 5 * 16);

    let m_branch = radix.match_hashes(0, &[1, 2, 99, 100]);
    assert_eq!(m_branch.ram_tokens, 2 * 16);
    assert_eq!(m_branch.ssd_tokens, 2 * 16);
    assert_eq!(m_branch.total_tokens, 4 * 16);

    // LoRA scope 7 is isolated from base scope 0 and unknown scope 42.
    assert_eq!(radix.match_hashes(7, &[1, 2, 3, 4]).total_tokens, 3 * 16);
    assert_eq!(radix.match_hashes(42, &[1, 2, 3]).total_tokens, 0);
}

#[test]
fn lora_scoped_prefix_cache_and_hit_rate_tracking() {
    let dev = Device::init(BackendPreference::Auto).unwrap();
    let cfg = KvCacheConfig::for_model(&dev.profile, 1, 2, 64, 128, KvDType::F16).unwrap();
    let mut cache = PagedKvCache::new(&dev, cfg).unwrap();

    let prompt: Vec<u32> = (0..36).collect();
    let mut s1 = cache.new_sequence(&dev);
    assert_eq!(
        cache
            .prepare_for_tokens_scoped(&dev, &mut s1, &prompt, 1, EvictionClass::Normal, false)
            .unwrap(),
        0
    );
    s1.seq_len = prompt.len();
    cache.commit_prefix_blocks_scoped(&mut s1, &prompt, 1, EvictionClass::Normal);
    cache.free_sequence(&mut s1);

    // Read-only match_prefix_len finds scope 1, not base scope 0 or scope 2.
    assert_eq!(cache.match_prefix_len(&prompt, 1).ram_tokens, 32);
    assert_eq!(cache.match_prefix_len(&prompt, 0).total_tokens, 0);
    assert_eq!(cache.match_prefix_len(&prompt, 2).total_tokens, 0);

    // Same prompt under scope 2 misses cleanly.
    let mut s2 = cache.new_sequence(&dev);
    assert_eq!(
        cache
            .prepare_for_tokens_scoped(&dev, &mut s2, &prompt, 2, EvictionClass::Normal, false)
            .unwrap(),
        0
    );
    cache.free_sequence(&mut s2);

    // Same prompt under scope 1 hits 32 tokens.
    let mut s3 = cache.new_sequence(&dev);
    assert_eq!(
        cache
            .prepare_for_tokens_scoped(&dev, &mut s3, &prompt, 1, EvictionClass::Normal, false)
            .unwrap(),
        32
    );
    cache.free_sequence(&mut s3);

    let st = cache.offload_stats();
    assert_eq!(st.prefix_lookup_tokens, (prompt.len() * 3) as u64);
    assert_eq!(st.prefix_reused_tokens, 32);
    assert!((st.prefix_hit_rate() - (32.0 / (prompt.len() * 3) as f64)).abs() < 1e-9);
}

#[test]
fn eviction_class_protects_interactive_over_background_and_normal() {
    let dev = Device::init(BackendPreference::Auto).unwrap();
    // 64 tokens / 16 = 4 physical blocks total.
    let cfg = KvCacheConfig::for_model(&dev.profile, 1, 2, 64, 64, KvDType::F16).unwrap();
    assert_eq!(cfg.max_blocks, 4);
    let mut cache = PagedKvCache::new(&dev, cfg).unwrap();

    // Commit 1 Interactive block, 1 Normal block, and 2 Background blocks.
    let p_inter: Vec<u32> = (100..116).collect();
    let p_norm: Vec<u32> = (200..216).collect();
    let p_bg1: Vec<u32> = (300..316).collect();
    let p_bg2: Vec<u32> = (400..416).collect();

    for (p, cls) in [
        (&p_inter, EvictionClass::Interactive),
        (&p_norm, EvictionClass::Normal),
        (&p_bg1, EvictionClass::Background),
        (&p_bg2, EvictionClass::Background),
    ] {
        let mut s = cache.new_sequence(&dev);
        cache
            .prepare_for_tokens_scoped(&dev, &mut s, p, 0, cls, false)
            .unwrap();
        s.seq_len = p.len();
        cache.commit_prefix_blocks_scoped(&mut s, p, 0, cls);
        cache.free_sequence(&mut s);
    }

    // Allocate 2 new blocks: MUST evict the 2 Background blocks first, leaving Interactive & Normal intact.
    let p_new: Vec<u32> = (900..932).collect();
    let mut s_new = cache.new_sequence(&dev);
    cache.prepare_for_tokens(&dev, &mut s_new, &p_new).unwrap();
    assert_eq!(cache.match_prefix_len(&p_inter, 0).ram_tokens, 16);
    assert_eq!(cache.match_prefix_len(&p_norm, 0).ram_tokens, 16);
    assert_eq!(cache.match_prefix_len(&p_bg1, 0).total_tokens, 0);
    assert_eq!(cache.match_prefix_len(&p_bg2, 0).total_tokens, 0);

    // Allocate 1 more block: MUST evict Normal next, keeping Interactive protected.
    let p_new2: Vec<u32> = (950..966).collect();
    let mut s_new2 = cache.new_sequence(&dev);
    cache
        .prepare_for_tokens(&dev, &mut s_new2, &p_new2)
        .unwrap();
    assert_eq!(cache.match_prefix_len(&p_inter, 0).ram_tokens, 16);
    assert_eq!(cache.match_prefix_len(&p_norm, 0).total_tokens, 0);

    let st = cache.offload_stats();
    assert_eq!(st.priority_evictions_background, 2);
    assert_eq!(st.priority_evictions_normal, 1);
    assert_eq!(st.priority_evictions_interactive, 0);

    cache.free_sequence(&mut s_new);
    cache.free_sequence(&mut s_new2);
}

#[test]
fn persistent_kv_roundtrip_selective_write_crc_and_fingerprint_checks() {
    let dev = Device::init(BackendPreference::Auto).unwrap();
    let cfg = KvCacheConfig::for_model(&dev.profile, 1, 2, 64, 64, KvDType::F16).unwrap();
    let dir = TempDir::new("persist");
    let prompt: Vec<u32> = (10..46).collect(); // 2 full blocks (32 tok) + 4 tail

    // 1. Save with min_hits = 2: first commit (hits=1) is skipped on eviction, flush forces persist.
    {
        let mut cache = PagedKvCache::with_ssd_spill_options(
            &dev,
            cfg.clone(),
            &dir.0,
            persist_opts(&dir, "fp-model-a", 2, None),
        )
        .unwrap();

        let cold_prompt: Vec<u32> = (500..516).collect();
        let mut s_cold = cache.new_sequence(&dev);
        cache
            .prepare_for_tokens(&dev, &mut s_cold, &cold_prompt)
            .unwrap();
        s_cold.seq_len = cold_prompt.len();
        cache.commit_prefix_blocks_scoped(&mut s_cold, &cold_prompt, 0, EvictionClass::Background);
        cache.free_sequence(&mut s_cold);

        // Fill the remaining block so cold_prompt (hits=1) is evicted & skipped by min_hits=2.
        let mut s1 = cache.new_sequence(&dev);
        cache.prepare_for_tokens(&dev, &mut s1, &prompt).unwrap();
        s1.seq_len = prompt.len();
        cache.commit_prefix_blocks_scoped(&mut s1, &prompt, 3, EvictionClass::Interactive);
        let fill: Vec<u32> = (700..716).collect();
        let mut s_fill = cache.new_sequence(&dev);
        cache.prepare_for_tokens(&dev, &mut s_fill, &fill).unwrap();
        assert!(cache.persist_stats().skipped_low_hits >= 1);
        cache.free_sequence(&mut s_fill);

        // Write sentinel values into block 0 of s1's K buffer for byte-exact reload verification.
        let blk0 = s1.block_table[0] as usize;
        let blk_words = cfg.layer_block_words(0);
        let sentinel: Vec<u32> = (0..blk_words)
            .map(|i| 0xA500_0000u32 ^ (i as u32))
            .collect();
        let src_gpu = dev.create_u32(&sentinel);
        dubu::tooling::kernels::sampling::copy_u32_range(
            &dev,
            &src_gpu,
            &cache.k_layers[0],
            0,
            blk0 * blk_words,
            blk_words,
        );
        let written = cache.flush_kv_cache(&dev).unwrap();
        assert!(written >= 2);
        cache.save_kv_manifest().unwrap();
        cache.free_sequence(&mut s1);
    }

    assert!(dir.0.join(KV_MANIFEST_FILENAME).is_file());
    assert!(dir.0.join(KV_STORE_FILENAME).is_file());

    // 2. Reopen with matching fingerprint -> radix sees SSD tokens and restores exact sentinel bytes.
    {
        let mut cache = PagedKvCache::with_ssd_spill_options(
            &dev,
            cfg.clone(),
            &dir.0,
            persist_opts(&dir, "fp-model-a", 2, None),
        )
        .unwrap();
        assert!(!cache.persist_stats().fingerprint_mismatch);
        assert!(cache.persist_stats().loaded_blocks >= 2);
        let m = cache.match_prefix_len(&prompt, 3);
        assert_eq!(m.ram_tokens, 0);
        assert_eq!(m.ssd_tokens, 32);

        // Crossover guard: slow link BW MUST skip SSD load and increment recompute_skips.
        cache.set_prefix_cost_model(70.0e9, 600.0e12, 1.0e6);
        let mut s_skip = cache.new_sequence(&dev);
        assert_eq!(
            cache
                .prepare_for_tokens_scoped(
                    &dev,
                    &mut s_skip,
                    &prompt,
                    3,
                    EvictionClass::Normal,
                    false
                )
                .unwrap(),
            0
        );
        assert_eq!(cache.offload_stats().recompute_skips, 1);
        cache.free_sequence(&mut s_skip);

        // Fast link BW restores exact persisted K bytes.
        cache.set_prefix_cost_model(70.0e9, 600.0e12, 12.0e9);
        let mut s_hit = cache.new_sequence(&dev);
        assert_eq!(
            cache
                .prepare_for_tokens_scoped(
                    &dev,
                    &mut s_hit,
                    &prompt,
                    3,
                    EvictionClass::Normal,
                    false
                )
                .unwrap(),
            32
        );
        let got_k = dev.read_u32(&cache.k_layers[0]).unwrap();
        let blk0 = s_hit.block_table[0] as usize;
        let blk_words = cfg.layer_block_words(0);
        assert_eq!(got_k[blk0 * blk_words], 0xA500_0000u32);
        assert_eq!(got_k[blk0 * blk_words + 7], 0xA500_0007u32);
        cache.free_sequence(&mut s_hit);
    }

    // 3. Corrupt 1 byte inside dubu-kv-store.bin -> reopen rejects corrupt entry gracefully.
    {
        let store_path = dir.0.join(KV_STORE_FILENAME);
        let mut f = OpenOptions::new()
            .read(true)
            .write(true)
            .open(&store_path)
            .unwrap();
        let mut b = [0u8; 1];
        f.seek(SeekFrom::Start(0)).unwrap();
        f.read_exact(&mut b).unwrap();
        b[0] ^= 0xFF;
        f.seek(SeekFrom::Start(0)).unwrap();
        f.write_all(&b).unwrap();
        f.sync_all().unwrap();
    }
    {
        let mut cache = PagedKvCache::with_ssd_spill_options(
            &dev,
            cfg.clone(),
            &dir.0,
            persist_opts(&dir, "fp-model-a", 2, None),
        )
        .unwrap();
        let mut s_corrupt = cache.new_sequence(&dev);
        let reused = cache
            .prepare_for_tokens_scoped(
                &dev,
                &mut s_corrupt,
                &prompt,
                3,
                EvictionClass::Normal,
                false,
            )
            .unwrap();
        assert!(
            reused < 32,
            "expected corrupt block to be rejected, reused={reused}"
        );
        assert!(cache.persist_stats().rejected_corrupt >= 1);
        cache.free_sequence(&mut s_corrupt);
    }

    // 4. Mismatched fingerprint discards stale entries cleanly without crashing.
    {
        let cache = PagedKvCache::with_ssd_spill_options(
            &dev,
            cfg,
            &dir.0,
            persist_opts(&dir, "fp-model-DIFFERENT", 2, None),
        )
        .unwrap();
        assert!(cache.persist_stats().fingerprint_mismatch);
        assert_eq!(cache.persist_stats().loaded_blocks, 0);
        assert_eq!(cache.match_prefix_len(&prompt, 3).total_tokens, 0);
    }
}

#[test]
fn persistent_kv_preserves_tbw_budget_and_recurrent_checkpoint() {
    let dev = Device::init(BackendPreference::Auto).unwrap();
    let specs = vec![LayerKvSpec::recurrent(), LayerKvSpec::standard(2, 64)];
    let cfg = KvCacheConfig::heterogeneous(&dev.profile, specs, 64, KvDType::F16).unwrap();
    let one_record = (cfg.layer_block_words(1) + cfg.layer_v_block_words(1)) as u64 * 4;
    let dir = TempDir::new("recurrent");
    let tokens: Vec<u32> = (0..16).collect();
    let full_query: Vec<u32> = (0..20).collect();

    // Persist 1 attention block + 1 recurrent snapshot under TBW budget allowing only 1 block + small blob.
    {
        let mut cache = PagedKvCache::with_ssd_spill_options(
            &dev,
            cfg.clone(),
            &dir.0,
            persist_opts(&dir, "fp-hybrid", 1, Some(one_record + 1024)),
        )
        .unwrap();
        let mut s = cache.new_sequence(&dev);
        cache.prepare_for_tokens(&dev, &mut s, &full_query).unwrap();
        s.seq_len = tokens.len();
        s.ssm_states
            .insert(0, dev.create_u32(&[0x1122_3344, 0x5566_7788]));
        cache.save_recurrent_checkpoint(&dev, &mut s, &tokens);
        let flushed = cache.flush_kv_cache(&dev).unwrap();
        assert_eq!(flushed, 1);
        assert_eq!(cache.persist_stats().recurrent_ckpts_persisted, 1);
        cache.free_sequence(&mut s);
    }
    assert!(dir.0.join(KV_RECURRENT_FILENAME).is_file());

    // Reopen: restores block + recurrent snapshot AND still enforces remaining TBW cap.
    {
        let mut cache = PagedKvCache::with_ssd_spill_options(
            &dev,
            cfg,
            &dir.0,
            persist_opts(&dir, "fp-hybrid", 1, Some(one_record + 1024)),
        )
        .unwrap();
        let mut s2 = cache.new_sequence(&dev);
        assert_eq!(
            cache
                .prepare_for_tokens(&dev, &mut s2, &full_query)
                .unwrap(),
            16
        );
        let ssm = dev.read_u32(s2.ssm_states.get(&0).unwrap()).unwrap();
        assert_eq!(ssm, vec![0x1122_3344, 0x5566_7788]);

        // Writing a brand-new distinct block must be suppressed by persisted TBW counter.
        let other: Vec<u32> = (800..816).collect();
        let mut s3 = cache.new_sequence(&dev);
        cache.prepare_for_tokens(&dev, &mut s3, &other).unwrap();
        s3.seq_len = other.len();
        cache.commit_prefix_blocks(&mut s3, &other);
        let flushed_more = cache.flush_kv_cache(&dev).unwrap();
        assert_eq!(flushed_more, 0);
        assert!(cache.persist_stats().tbw_suppressed >= 1);
        cache.free_sequence(&mut s2);
        cache.free_sequence(&mut s3);
    }

    // Sanity check IEEE CRC32 standard test vector.
    assert_eq!(crc32(b"123456789"), 0xCBF4_3926);
}

#[test]
fn engine_level1_sleep_wake_and_cgroup_observer_roundtrip() {
    let gguf_guard = write_synthetic_qwen3_gguf("kv_uma_sleep", "engine", 1, 32);

    let dev = Device::init(BackendPreference::Auto).unwrap();
    let cfg = EngineConfig {
        max_context_len: 64,
        kv_dtype: KvDType::F16,
        max_batch: 4,
        ..EngineConfig::default()
    };
    let engine = Arc::new(Engine::load(dev, &gguf_guard.0, cfg).unwrap());
    let orig_batch = engine.max_batch();
    let mut observer = engine.start_cgroup_observer(Duration::from_millis(100));

    assert_eq!(engine.sleep_state(), SleepState::Awake);
    let (toks_before, _) = engine
        .generate_tokens(
            &[0, 1, 2, 3],
            &GenerateParams {
                max_tokens: 2,
                temperature: 0.0,
                ..GenerateParams::default()
            },
            None,
        )
        .unwrap();
    assert!(!toks_before.is_empty());

    let report = engine.sleep(SleepLevel::Level1Hibernate).unwrap();
    assert_eq!(report.level, Some(SleepLevel::Level1Hibernate));
    assert_eq!(engine.sleep_state(), SleepState::SleepingLevel1);
    assert_eq!(engine.max_batch(), 1);
    assert_eq!(engine.kv_available_blocks(), 0);

    engine.wake().unwrap();
    assert_eq!(engine.sleep_state(), SleepState::Awake);
    assert_eq!(engine.max_batch(), orig_batch);
    assert!(engine.kv_available_blocks() > 0);

    // Calling wake() while already Awake is idempotent.
    engine.wake().unwrap();
    let (toks_after, _) = engine
        .generate_tokens(
            &[0, 1, 2, 3],
            &GenerateParams {
                max_tokens: 2,
                temperature: 0.0,
                ..GenerateParams::default()
            },
            None,
        )
        .unwrap();
    assert_eq!(toks_before, toks_after);

    observer.stop();
    assert!(!observer.is_active());
}
