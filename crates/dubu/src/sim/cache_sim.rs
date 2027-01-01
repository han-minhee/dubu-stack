//! Deterministic cache-policy simulator comparing LRU, 2-bit Clock-LFU, S3-FIFO,
//! S3-FIFO+Ghost, and the offline Belady MIN oracle on identical Zipfian scan-burst MoE traces.
//!
//! Every report carries [`crate::topo::ProvenanceTag::Simulated`] and never feeds physical
//! planner or ledger state.

use std::collections::HashMap;

use serde::{Deserialize, Serialize};

use crate::residency::cache_policy::{S3FifoAccessOutcome, S3FifoMetaFlags, S3FifoPolicy};
use crate::sim::oracle::belady_min_oracle;
use crate::topo::ProvenanceTag;

pub const CACHE_SIM_N_EXPERTS: usize = 512;
pub const CACHE_SIM_CACHE_SLOTS: usize = 64;
pub const CACHE_SIM_ZIPF_ALPHA: f64 = 1.06;
pub const CACHE_SIM_TRACE_LEN: usize = 40_000;
pub const CACHE_SIM_EPOCH_LEN: usize = 4_000;
pub const CACHE_SIM_ZIPF_PHASE_LEN: usize = 3_100;
pub const CACHE_SIM_SCAN_BURST_LEN: usize = 900;
/// Logical expert-pack block size used to convert misses to migration bytes.
pub const CACHE_SIM_EXPERT_BLOCK_BYTES: u64 = 1 << 20;

pub const POLICY_LRU: &str = "LRU";
pub const POLICY_LFU: &str = "LFU";
pub const POLICY_S3_FIFO: &str = "S3-FIFO";
pub const POLICY_S3_FIFO_GHOST: &str = "S3-FIFO+Ghost";
pub const POLICY_BELADY_MIN: &str = "Belady MIN";

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct CachePolicyMetrics {
    pub policy: String,
    pub hits: u64,
    pub misses: u64,
    pub hit_rate: f64,
    pub migration_bytes: u64,
    /// `(LRU misses - policy misses) / (LRU misses - Belady MIN misses) * 100`.
    pub gap_closed_pct: f64,
    pub provenance: ProvenanceTag,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct CachePolicyAblationReport {
    pub seed: u64,
    pub provenance: ProvenanceTag,
    pub n_experts: usize,
    pub cache_slots: usize,
    pub zipf_alpha: f64,
    pub trace_len: usize,
    pub scan_bursts: usize,
    pub scan_burst_len: usize,
    pub policies: Vec<CachePolicyMetrics>,
}

impl CachePolicyAblationReport {
    pub fn policy(&self, name: &str) -> Option<&CachePolicyMetrics> {
        self.policies.iter().find(|p| p.policy == name)
    }
}

/// Deterministic SplitMix64 PRNG (no external crates).
struct SplitMix64 {
    state: u64,
}

impl SplitMix64 {
    fn new(seed: u64) -> Self {
        Self {
            state: seed.wrapping_add(0x9E37_79B9_7F4A_7C15),
        }
    }

    fn next_u64(&mut self) -> u64 {
        self.state = self.state.wrapping_add(0x9E37_79B9_7F4A_7C15);
        let mut z = self.state;
        z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
        z ^ (z >> 31)
    }

    fn next_f64(&mut self) -> f64 {
        // 53-bit mantissa in [0, 1).
        ((self.next_u64() >> 11) as f64) * (1.0 / (1u64 << 53) as f64)
    }
}

struct ZipfSampler {
    cdf: Vec<f64>,
}

impl ZipfSampler {
    fn new(n: usize, alpha: f64) -> Self {
        let mut cdf = Vec::with_capacity(n);
        let mut total = 0.0f64;
        for rank in 1..=n {
            total += 1.0 / (rank as f64).powf(alpha);
            cdf.push(total);
        }
        for v in &mut cdf {
            *v /= total;
        }
        Self { cdf }
    }

    fn sample(&self, u: f64) -> u64 {
        let idx = self.cdf.partition_point(|&c| c < u);
        idx.min(self.cdf.len().saturating_sub(1)) as u64
    }
}

/// Deterministic Zipfian MoE expert-routing trace interleaved with periodic sequential cold
/// scan bursts (simulating prefill sweeps / domain shifts). Total length is 40,000 accesses.
pub fn generate_zipf_scan_moe_trace(seed: u64) -> Vec<u64> {
    let zipf = ZipfSampler::new(CACHE_SIM_N_EXPERTS, CACHE_SIM_ZIPF_ALPHA);
    let mut rng = SplitMix64::new(seed);
    let mut trace = Vec::with_capacity(CACHE_SIM_TRACE_LEN);

    let mut epoch = 0usize;
    while trace.len() < CACHE_SIM_TRACE_LEN {
        let remaining = CACHE_SIM_TRACE_LEN - trace.len();
        let zipf_phase = CACHE_SIM_ZIPF_PHASE_LEN.min(remaining);
        for _ in 0..zipf_phase {
            trace.push(zipf.sample(rng.next_f64()));
        }
        let scan_len = CACHE_SIM_SCAN_BURST_LEN.min(CACHE_SIM_TRACE_LEN - trace.len());
        if scan_len > 0 {
            // Sequential sweep across all experts from a rotating start offset.
            let start = ((epoch.wrapping_mul(97)) % CACHE_SIM_N_EXPERTS) as u64;
            for i in 0..scan_len {
                trace.push((start + i as u64) % CACHE_SIM_N_EXPERTS as u64);
            }
        }
        epoch += 1;
    }
    trace
}

/// Compare all five cache policies on the same deterministic trace for `seed`.
pub fn run_cache_policy_ablation(seed: u64) -> CachePolicyAblationReport {
    let prov = ProvenanceTag::Simulated { seed, model_ver: 1 };
    let trace = generate_zipf_scan_moe_trace(seed);
    let capacity = CACHE_SIM_CACHE_SLOTS;

    let (lru_hits, lru_misses) = simulate_lru(&trace, capacity);
    let (lfu_hits, lfu_misses) = simulate_clock_lfu(&trace, capacity);
    let (s3_hits, s3_misses) = simulate_s3_fifo(&trace, capacity, false);
    let (ghost_hits, ghost_misses) = simulate_s3_fifo(&trace, capacity, true);

    let mut item_sizes: HashMap<u64, u64> = HashMap::new();
    for expert in 0..CACHE_SIM_N_EXPERTS as u64 {
        item_sizes.insert(expert, CACHE_SIM_EXPERT_BLOCK_BYTES);
    }
    let capacity_bytes = (capacity as u64) * CACHE_SIM_EXPERT_BLOCK_BYTES;
    let belady = belady_min_oracle(&trace, &item_sizes, capacity_bytes);

    let gap_denom = lru_misses.saturating_sub(belady.misses) as f64;
    let gap_closed = |misses: u64| -> f64 {
        if gap_denom <= 0.0 {
            0.0
        } else {
            (lru_misses as f64 - misses as f64) / gap_denom * 100.0
        }
    };
    let total = trace.len().max(1) as f64;
    let metrics = |name: &str, hits: u64, misses: u64, migration_bytes: u64| CachePolicyMetrics {
        policy: name.to_owned(),
        hits,
        misses,
        hit_rate: hits as f64 / total,
        migration_bytes,
        gap_closed_pct: gap_closed(misses),
        provenance: prov.clone(),
    };

    let lru = metrics(
        POLICY_LRU,
        lru_hits,
        lru_misses,
        lru_misses.saturating_mul(CACHE_SIM_EXPERT_BLOCK_BYTES),
    );
    let lfu = metrics(
        POLICY_LFU,
        lfu_hits,
        lfu_misses,
        lfu_misses.saturating_mul(CACHE_SIM_EXPERT_BLOCK_BYTES),
    );
    let s3 = metrics(
        POLICY_S3_FIFO,
        s3_hits,
        s3_misses,
        s3_misses.saturating_mul(CACHE_SIM_EXPERT_BLOCK_BYTES),
    );
    let s3_ghost = metrics(
        POLICY_S3_FIFO_GHOST,
        ghost_hits,
        ghost_misses,
        ghost_misses.saturating_mul(CACHE_SIM_EXPERT_BLOCK_BYTES),
    );
    let mut belady_metrics = metrics(
        POLICY_BELADY_MIN,
        belady.hits,
        belady.misses,
        belady.total_migration_bytes,
    );
    // Belady MIN closes exactly 100% of the LRU -> MIN miss gap by definition.
    belady_metrics.gap_closed_pct = if gap_denom > 0.0 { 100.0 } else { 0.0 };

    CachePolicyAblationReport {
        seed,
        provenance: prov,
        n_experts: CACHE_SIM_N_EXPERTS,
        cache_slots: capacity,
        zipf_alpha: CACHE_SIM_ZIPF_ALPHA,
        trace_len: trace.len(),
        scan_bursts: CACHE_SIM_TRACE_LEN.div_ceil(CACHE_SIM_EPOCH_LEN),
        scan_burst_len: CACHE_SIM_SCAN_BURST_LEN,
        policies: vec![lru, lfu, s3, s3_ghost, belady_metrics],
    }
}

/// Exact LRU: move-to-back on hit, evict oldest on miss.
fn simulate_lru(trace: &[u64], capacity: usize) -> (u64, u64) {
    let capacity = capacity.max(1);
    let mut order: Vec<u64> = Vec::with_capacity(capacity);
    let mut hits = 0u64;
    let mut misses = 0u64;
    for &key in trace {
        if let Some(pos) = order.iter().position(|&k| k == key) {
            order.remove(pos);
            order.push(key);
            hits += 1;
        } else {
            misses += 1;
            if order.len() >= capacity {
                order.remove(0);
            }
            order.push(key);
        }
    }
    (hits, misses)
}

/// 2-bit saturating Clock-LFU matching [`crate::residency::cache_policy::CacheEntryMeta`]:
/// hits increment `freq` up to 3 and refresh the access tick; victims are chosen by lowest
/// `(freq, last_access_tick)` (frequency first, then oldest recency). New entries start at
/// `freq = 1` matching `ResidencyEngine::allocate_resident`.
fn simulate_clock_lfu(trace: &[u64], capacity: usize) -> (u64, u64) {
    let capacity = capacity.max(1);
    let mut entries: HashMap<u64, (u8, u64)> = HashMap::with_capacity(capacity);
    let mut tick = 0u64;
    let mut hits = 0u64;
    let mut misses = 0u64;
    for &key in trace {
        tick = tick.wrapping_add(1);
        if let Some(entry) = entries.get_mut(&key) {
            entry.0 = entry.0.saturating_add(1).min(3);
            entry.1 = tick;
            hits += 1;
        } else {
            misses += 1;
            if entries.len() >= capacity {
                let victim = entries
                    .iter()
                    .min_by_key(|&(k, &(freq, last))| (freq, last, *k))
                    .map(|(&k, _)| k);
                if let Some(v) = victim {
                    entries.remove(&v);
                }
            }
            entries.insert(key, (1, tick));
        }
    }
    (hits, misses)
}

fn simulate_s3_fifo(trace: &[u64], capacity: usize, use_ghost: bool) -> (u64, u64) {
    let mut policy = S3FifoPolicy::with_config(capacity, 0.10, use_ghost, capacity);
    let mut hits = 0u64;
    let mut misses = 0u64;
    for &key in trace {
        match policy.access(key, S3FifoMetaFlags::NONE) {
            S3FifoAccessOutcome::Hit => hits += 1,
            S3FifoAccessOutcome::GhostHitToMain
            | S3FifoAccessOutcome::InsertedSmall
            | S3FifoAccessOutcome::RejectedAllProtected => misses += 1,
        }
    }
    (hits, misses)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn cache_policy_ablation_is_deterministic_and_simulated() {
        let r1 = run_cache_policy_ablation(20261223);
        let r2 = run_cache_policy_ablation(20261223);
        assert_eq!(r1, r2);
        assert!(r1.provenance.is_simulated());
        assert_eq!(r1.n_experts, 512);
        assert_eq!(r1.cache_slots, 64);
        assert_eq!(r1.trace_len, 40_000);
        assert_eq!(r1.policies.len(), 5);
        for p in &r1.policies {
            assert!(p.provenance.is_simulated());
            assert_eq!(p.hits + p.misses, 40_000);
            assert!((0.0..=1.0).contains(&p.hit_rate));
        }
        let t1 = generate_zipf_scan_moe_trace(20261223);
        let t2 = generate_zipf_scan_moe_trace(20261223);
        assert_eq!(t1, t2);
        assert_eq!(t1.len(), 40_000);
        assert!(t1.iter().all(|&k| (k as usize) < CACHE_SIM_N_EXPERTS));
        let t3 = generate_zipf_scan_moe_trace(42);
        assert_ne!(t1, t3);
    }

    #[test]
    fn s3_fifo_ghost_closes_at_least_forty_percent_of_lru_belady_gap() {
        for seed in [42u64, 1337, 20261223] {
            let report = run_cache_policy_ablation(seed);
            assert!(report.provenance.is_simulated());
            let lru = report.policy(POLICY_LRU).unwrap();
            let ghost = report.policy(POLICY_S3_FIFO_GHOST).unwrap();
            let belady = report.policy(POLICY_BELADY_MIN).unwrap();
            assert_eq!(lru.gap_closed_pct, 0.0);
            assert!(belady.gap_closed_pct >= 99.9);
            assert!(lru.misses > belady.misses);
            assert!(
                ghost.gap_closed_pct >= 40.0,
                "seed={seed} S3-FIFO+Ghost gap_closed={:.2}% (lru_misses={}, ghost_misses={}, belady_misses={})",
                ghost.gap_closed_pct,
                lru.misses,
                ghost.misses,
                belady.misses
            );
            eprintln!(
                "seed={seed} LRU={} LFU={} S3={} S3+Ghost={} Belady={} gap={:.2}%",
                lru.misses,
                report.policy(POLICY_LFU).unwrap().misses,
                report.policy(POLICY_S3_FIFO).unwrap().misses,
                ghost.misses,
                belady.misses,
                ghost.gap_closed_pct
            );
        }
    }
}
