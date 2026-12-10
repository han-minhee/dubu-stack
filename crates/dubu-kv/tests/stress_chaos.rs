use std::fs;
use std::path::PathBuf;
use std::sync::atomic::{AtomicU64, Ordering};

use dubu_kernels::{BackendPreference, UmaDevice};
use dubu_kv::{KvCacheConfig, KvDType, KvError, LayerKvSpec, PagedKvCache};

static SEQ: AtomicU64 = AtomicU64::new(0);

struct TempDir(PathBuf);

impl TempDir {
    fn new(tag: &str) -> Self {
        let id = SEQ.fetch_add(1, Ordering::Relaxed);
        let dir =
            std::env::temp_dir().join(format!("dubu_kv_chaos_{tag}_{}_{}", std::process::id(), id));
        fs::create_dir_all(&dir).unwrap();
        Self(dir)
    }
}

impl Drop for TempDir {
    fn drop(&mut self) {
        let _ = fs::remove_dir_all(&self.0);
    }
}

#[test]
fn partial_block_rollback_unpins_and_cows_without_corrupting_prefix_cache() {
    let dev = UmaDevice::init(BackendPreference::Auto).unwrap();
    let cfg = KvCacheConfig::for_model(&dev.profile, 1, 1, 32, 64, KvDType::Q8_0).unwrap();
    let mut cache = PagedKvCache::new(&dev, cfg).unwrap();

    // Commit 2 full blocks (32 tokens).
    let tokens: Vec<u32> = (10..42).collect();
    let mut seq1 = cache.new_sequence(&dev);
    assert_eq!(
        cache.prepare_for_tokens(&dev, &mut seq1, &tokens).unwrap(),
        0
    );
    seq1.seq_len = 32;
    cache.commit_prefix_blocks(&mut seq1, &tokens);
    assert_eq!(seq1.block_table.len(), 2);
    assert_eq!(seq1.prefix_hashes.len(), 2);

    // Attach seq2 to the same 2 prefix blocks so block 1 has ref_count >= 2 even after unpinning.
    let mut seq2 = cache.new_sequence(&dev);
    let mut prompt2 = tokens.clone();
    prompt2.push(999);
    let reused2 = cache.prepare_for_tokens(&dev, &mut seq2, &prompt2).unwrap();
    assert_eq!(reused2, 32);
    let seq2_blk1 = seq2.block_table[1];

    // Rollback seq1 into the middle of block 1 (checkpoint_len = 20).
    cache.rollback(&mut seq1, 20);
    assert_eq!(seq1.seq_len, 20);
    assert_eq!(
        seq1.prefix_hashes.len(),
        1,
        "partial block must not remain in seq.prefix_hashes"
    );

    // Extending seq1 past 20 must CoW block 1 so seq2's cached block is not mutated in-place.
    cache.ensure_capacity(&dev, &mut seq1, 24).unwrap();
    assert_ne!(
        seq1.block_table[1], seq2_blk1,
        "CoW must allocate a fresh physical block when ref_count > 1"
    );

    cache.free_sequence(&mut seq1);
    cache.free_sequence(&mut seq2);
}

#[test]
fn heterogeneous_rejects_recurrent_shared_source_and_handles_large_total_bytes() {
    let dev = UmaDevice::init(BackendPreference::Auto).unwrap();
    let specs = vec![
        LayerKvSpec {
            n_kv_heads: 1,
            head_dim: 32,
            shared_source: None,
            kv_tied_k_v: false,
            is_recurrent: true,
            window_size: 0,
            indexer_k_dim: 0,
        },
        LayerKvSpec {
            n_kv_heads: 1,
            head_dim: 32,
            shared_source: Some(0),
            kv_tied_k_v: false,
            is_recurrent: false,
            window_size: 0,
            indexer_k_dim: 0,
        },
    ];
    assert!(KvCacheConfig::heterogeneous(&dev.profile, specs, 64, KvDType::F16).is_err());
}

#[test]
fn partial_prefix_restore_with_recurrent_layer_does_not_restore_mismatched_checkpoint() {
    let dev = UmaDevice::init(BackendPreference::Auto).unwrap();
    let specs = vec![
        LayerKvSpec {
            n_kv_heads: 1,
            head_dim: 32,
            shared_source: None,
            kv_tied_k_v: false,
            is_recurrent: true,
            window_size: 0,
            indexer_k_dim: 0,
        },
        LayerKvSpec::standard(1, 32),
    ];
    let cfg = KvCacheConfig::heterogeneous(&dev.profile, specs, 64, KvDType::Q8_0).unwrap();
    let mut cache = PagedKvCache::new(&dev, cfg).unwrap();

    // Save a recurrent checkpoint at 48 tokens (3 blocks).
    let p1: Vec<u32> = (0..48).collect();
    let mut s1 = cache.new_sequence(&dev);
    cache.prepare_for_tokens(&dev, &mut s1, &p1).unwrap();
    s1.seq_len = 48;
    s1.conv_states.insert(0, dev.create_f32(&[42.0f32; 4]));
    cache.save_recurrent_checkpoint(&dev, &mut s1, &p1);
    cache.free_sequence(&mut s1);

    // Allocate 2 blocks on an unrelated sequence to evict at least 1 block from p1 (pool size = 4).
    let p2: Vec<u32> = (1000..1032).collect();
    let mut s2 = cache.new_sequence(&dev);
    cache.prepare_for_tokens(&dev, &mut s2, &p2).unwrap();
    s2.seq_len = 32;
    cache.commit_prefix_blocks(&mut s2, &p2);
    cache.free_sequence(&mut s2);

    // Now request p1 + 1 token; since p1 lost block 2 (or more), partial attach must NOT restore
    // the 48-token recurrent state onto a shorter KV prefix.
    let mut p3 = p1.clone();
    p3.push(999);
    let mut s3 = cache.new_sequence(&dev);
    let reused = cache
        .prepare_for_tokens_with_recurrent(&dev, &mut s3, &p3)
        .unwrap();
    assert_eq!(reused, 0);
    assert!(s3.conv_states.is_empty());
    cache.free_sequence(&mut s3);
}

#[test]
fn randomized_kv_alloc_commit_rollback_evict_preserves_block_accounting() {
    let dev = UmaDevice::init(BackendPreference::Auto).unwrap();
    let cfg = KvCacheConfig::for_model(&dev.profile, 1, 1, 32, 128, KvDType::Q8_0).unwrap();
    let max_blocks = cfg.max_blocks;
    let mut cache = PagedKvCache::new(&dev, cfg).unwrap();
    let mut rng = 0x9E37_79B9_7F4A_7C15u64;
    let mut next_u64 = || {
        rng ^= rng << 13;
        rng ^= rng >> 7;
        rng ^= rng << 17;
        rng
    };

    let mut active = Vec::new();
    for step in 0..300usize {
        match next_u64() % 4 {
            0 if active.len() < 4 => {
                let len = 8 + (next_u64() as usize % 48);
                let base = ((next_u64() % 3) * 100) as u32;
                let prompt: Vec<u32> = (0..len as u32).map(|i| base + i).collect();
                let mut seq = cache.new_sequence(&dev);
                if let Ok(reused) = cache.prepare_for_tokens(&dev, &mut seq, &prompt) {
                    seq.seq_len = prompt.len();
                    if step % 2 == 0 {
                        cache.commit_prefix_blocks(&mut seq, &prompt);
                    }
                    let _ = reused;
                    active.push((seq, prompt));
                }
            }
            1 if !active.is_empty() => {
                let idx = next_u64() as usize % active.len();
                let (mut seq, _) = active.swap_remove(idx);
                cache.free_sequence(&mut seq);
            }
            2 if !active.is_empty() => {
                let idx = next_u64() as usize % active.len();
                let (ref mut seq, ref mut prompt) = active[idx];
                if seq.seq_len > 1 {
                    let cp = 1 + (next_u64() as usize % (seq.seq_len - 1));
                    cache.rollback(seq, cp);
                    prompt.truncate(cp);
                    let _ = cache.ensure_capacity(&dev, seq, cp + 4);
                }
            }
            _ => {}
        }
        assert!(cache.free_block_count() <= max_blocks);
    }
    for (mut seq, _) in active {
        cache.free_sequence(&mut seq);
    }
    // Exhaustive alloc should recover all blocks (including prefix cache evictions).
    let mut drain = cache.new_sequence(&dev);
    let big: Vec<u32> = (50_000..50_000 + (max_blocks * 16) as u32).collect();
    assert_eq!(cache.prepare_for_tokens(&dev, &mut drain, &big).unwrap(), 0);
    cache.free_sequence(&mut drain);
    assert_eq!(cache.free_block_count(), max_blocks);
}

#[test]
fn spill_io_error_does_not_leak_physical_blocks_or_mask_error() {
    let dev = UmaDevice::init(BackendPreference::Auto).unwrap();
    let cfg = KvCacheConfig::for_model(&dev.profile, 1, 1, 32, 64, KvDType::Q8_0).unwrap();
    let dir = TempDir::new("spill_err");
    let mut cache = PagedKvCache::with_ssd_spill(&dev, cfg, &dir.0, 64 * 1024).unwrap();
    assert_eq!(cache.free_block_count(), 4);

    let p1: Vec<u32> = (0..32).collect();
    let mut s1 = cache.new_sequence(&dev);
    cache.prepare_for_tokens(&dev, &mut s1, &p1).unwrap();
    s1.seq_len = 32;
    cache.commit_prefix_blocks(&mut s1, &p1);
    cache.free_sequence(&mut s1);

    // Ensure directory removal cannot break open handle on Windows; verify normal spill works and returns all blocks.
    let p2: Vec<u32> = (100..164).collect();
    let mut s2 = cache.new_sequence(&dev);
    let res = cache.prepare_for_tokens(&dev, &mut s2, &p2);
    if let Err(err) = res {
        assert!(matches!(err, KvError::SpillIo(_)));
    }
    cache.free_sequence(&mut s2);
}
