use super::cold_tier::AsyncBlockStoreBackend;
use crate::core::dtype::{CoreError, Result};
use serde::{Deserialize, Serialize};
use std::path::PathBuf;
use std::sync::atomic::{AtomicU64, Ordering};

#[cfg(target_os = "linux")]
pub(super) const PAGE_BYTES: usize = 4096;
pub const KV_BLOCK_ALIGN_BYTES: usize = 4096;
pub(super) const CACHE_SHARDS: usize = 16;
pub(super) const CACHE_WAYS: usize = 4;
/// Strategy for offloading large lookup tables (Engram / PLE) to SSD.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default, Serialize, Deserialize)]
pub enum SsdOffloadMode {
    /// Stream large lookup tables from SSD when they exceed memory headroom; keep smaller tables in RAM.
    #[default]
    #[serde(rename = "auto")]
    Auto,
    /// Always stream lookup tables from SSD via direct I/O + bounded DRAM hot cache (minimizes RAM usage).
    #[serde(rename = "always")]
    Always,
    /// Disable SSD table streaming; keep lookup tables resident in RAM/GPU memory.
    #[serde(rename = "off")]
    Off,
}
impl SsdOffloadMode {
    pub fn parse(s: &str) -> Result<Self> {
        match s.to_ascii_lowercase().as_str() {
            "auto" => Ok(Self::Auto),
            "always" => Ok(Self::Always),
            "off" => Ok(Self::Off),
            other => Err(CoreError::CacheError(format!(
                "unsupported ssd.offload value '{other}' (expected auto, always, or off)"
            ))),
        }
    }

    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Auto => "auto",
            Self::Always => "always",
            Self::Off => "off",
        }
    }

    pub const fn description(self) -> &'static str {
        match self {
            Self::Auto => "Offload large tables to SSD only when they exceed fast memory headroom",
            Self::Always => {
                "Always stream large tables from SSD via bounded DRAM cache (lowest RAM)"
            }
            Self::Off => "Keep lookup tables resident in RAM/GPU (disable SSD streaming)",
        }
    }
}
/// Configuration for tiered SSD offloading, bounded DRAM hot caching, and optional KV prefix spilling.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(default)]
pub struct SsdOffloadConfig {
    #[serde(rename = "offload")]
    pub mode: SsdOffloadMode,
    /// Minimum table byte size to trigger SSD offloading in `SsdOffloadMode::Auto` (default: 512 MiB).
    pub auto_threshold_bytes: u64,
    /// Hard DRAM ceiling for the user-space hot-row cache per offloaded table (default: 256 MiB).
    pub dram_cache_bytes: u64,
    /// Worker threads for parallel positional SSD reads & async prefetching (clamped `1..=16`).
    pub io_threads: usize,
    /// Maximum byte gap between nearby missed rows to merge into a single coalesced NVMe read.
    pub coalesce_gap_bytes: usize,
    /// Maximum span of a single coalesced NVMe read.
    pub max_coalesced_read_bytes: usize,
    /// Attempt `O_DIRECT` on Linux (automatically falls back to `pread` + `POSIX_FADV_DONTNEED` on `EINVAL`).
    pub use_direct_io: bool,
    /// Optional directory for spilling cold paged KV prefix blocks to SSD.
    pub kv_spill_dir: Option<PathBuf>,
    /// Maximum SSD capacity for KV prefix block spilling (default: 4 GiB when `kv_spill_dir` is set).
    pub kv_spill_max_bytes: u64,
}
impl Default for SsdOffloadConfig {
    fn default() -> Self {
        Self {
            mode: SsdOffloadMode::Auto,
            auto_threshold_bytes: 512 * 1024 * 1024,
            dram_cache_bytes: 256 * 1024 * 1024,
            io_threads: 4,
            coalesce_gap_bytes: 16 * 1024,
            max_coalesced_read_bytes: 256 * 1024,
            use_direct_io: true,
            kv_spill_dir: None,
            kv_spill_max_bytes: 4 * 1024 * 1024 * 1024,
        }
    }
}
impl SsdOffloadConfig {
    pub fn should_offload_table(&self, table_bytes: u64) -> bool {
        match self.mode {
            SsdOffloadMode::Auto => table_bytes >= self.auto_threshold_bytes,
            SsdOffloadMode::Always => true,
            SsdOffloadMode::Off => false,
        }
    }

    /// Decide whether to SSD-offload a table given already-allocated UMA resident bytes
    /// and total allocatable UMA budget. In `Auto` mode, keeps the table host-mapped
    /// in RAM if `other_resident_bytes + table_bytes <= 85%` of `allocatable_uma_bytes`.
    pub fn should_offload_table_with_headroom(
        &self,
        table_bytes: u64,
        other_resident_bytes: u64,
        allocatable_uma_bytes: u64,
    ) -> bool {
        self.should_offload_table_with_ceiling(
            table_bytes,
            other_resident_bytes,
            allocatable_uma_bytes,
        )
    }

    /// Topology-aware SSD offload decision. On asymmetrical (Flex Mode) memory systems,
    /// `Auto` bounds host-mapped table residency by the fast dual/multi-channel interleaved
    /// memory ceiling instead of total OS RAM so large tables (e.g. 20 GiB Qwen4 PLE) do not
    /// evict hot GPU weights out of the fast interleaved zone.
    pub fn should_offload_table_for_topology(
        &self,
        table_bytes: u64,
        other_resident_bytes: u64,
        allocatable_uma_bytes: u64,
        topology: &crate::core::memory::MemoryTopology,
    ) -> bool {
        let effective_ram_budget =
            if topology.is_asymmetrical && topology.fast_interleaved_bytes > 0 {
                if allocatable_uma_bytes > 0 {
                    allocatable_uma_bytes.min(topology.fast_interleaved_bytes)
                } else {
                    topology.fast_interleaved_bytes
                }
            } else {
                allocatable_uma_bytes
            };
        self.should_offload_table_with_ceiling(
            table_bytes,
            other_resident_bytes,
            effective_ram_budget,
        )
    }

    fn should_offload_table_with_ceiling(
        &self,
        table_bytes: u64,
        other_resident_bytes: u64,
        ram_budget_bytes: u64,
    ) -> bool {
        match self.mode {
            SsdOffloadMode::Auto => {
                if ram_budget_bytes > 0 {
                    let ceiling = (ram_budget_bytes / 100).saturating_mul(85);
                    if other_resident_bytes.saturating_add(table_bytes) <= ceiling {
                        return false;
                    }
                }
                table_bytes >= self.auto_threshold_bytes
            }
            SsdOffloadMode::Always => true,
            SsdOffloadMode::Off => false,
        }
    }

    pub fn effective_io_threads(&self) -> usize {
        self.io_threads.clamp(1, 16)
    }
}
/// Snapshot of runtime SSD offloading and hot-cache telemetry.
#[derive(Debug, Clone, Default, Serialize, Deserialize)]
pub struct SsdOffloadStats {
    pub cache_hits: u64,
    pub cache_misses: u64,
    pub batch_dedup_hits: u64,
    pub ssd_reads: u64,
    pub ssd_coalesced_reads: u64,
    pub ssd_bytes_read: u64,
    pub prefetch_calls: u64,
    pub prefetch_wait_us: u64,
    pub direct_io_active: bool,
    pub dram_cache_bytes: u64,
    pub ssd_table_bytes: u64,
    #[serde(default)]
    pub ssd_stall_us: u64,
    #[serde(default)]
    pub ssd_backend: Option<AsyncBlockStoreBackend>,
}
impl SsdOffloadStats {
    pub fn hit_rate(&self) -> f64 {
        let total = self.cache_hits + self.cache_misses;
        if total == 0 {
            0.0
        } else {
            self.cache_hits as f64 / total as f64
        }
    }
}
/// Thread-safe atomic counters shared across table lookups and async prefetch workers.
#[derive(Debug, Default)]
pub struct SsdOffloadCounters {
    pub cache_hits: AtomicU64,
    pub cache_misses: AtomicU64,
    pub batch_dedup_hits: AtomicU64,
    pub ssd_reads: AtomicU64,
    pub ssd_coalesced_reads: AtomicU64,
    pub ssd_bytes_read: AtomicU64,
    pub prefetch_calls: AtomicU64,
    pub prefetch_wait_us: AtomicU64,
}
impl SsdOffloadCounters {
    pub fn snapshot(
        &self,
        direct_io_active: bool,
        dram_cache_bytes: u64,
        ssd_table_bytes: u64,
    ) -> SsdOffloadStats {
        self.snapshot_with_backend(direct_io_active, dram_cache_bytes, ssd_table_bytes, None)
    }

    pub fn snapshot_with_backend(
        &self,
        direct_io_active: bool,
        dram_cache_bytes: u64,
        ssd_table_bytes: u64,
        ssd_backend: Option<super::AsyncBlockStoreBackend>,
    ) -> SsdOffloadStats {
        SsdOffloadStats {
            cache_hits: self.cache_hits.load(Ordering::Relaxed),
            cache_misses: self.cache_misses.load(Ordering::Relaxed),
            batch_dedup_hits: self.batch_dedup_hits.load(Ordering::Relaxed),
            ssd_reads: self.ssd_reads.load(Ordering::Relaxed),
            ssd_coalesced_reads: self.ssd_coalesced_reads.load(Ordering::Relaxed),
            ssd_bytes_read: self.ssd_bytes_read.load(Ordering::Relaxed),
            prefetch_calls: self.prefetch_calls.load(Ordering::Relaxed),
            prefetch_wait_us: self.prefetch_wait_us.load(Ordering::Relaxed),
            direct_io_active,
            dram_cache_bytes,
            ssd_table_bytes,
            ssd_stall_us: self.prefetch_wait_us.load(Ordering::Relaxed),
            ssd_backend,
        }
    }
}
