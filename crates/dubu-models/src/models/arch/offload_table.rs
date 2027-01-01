use std::collections::HashMap;
use std::sync::Arc;
use std::sync::atomic::Ordering;
use std::time::Instant;

use dubu_core::core::{
    DType, DirectFileReader, MemoryTierPolicy, MemoryTopology, PrefetchHandle, RowHotCache,
    ShardFile, ShardPlaneView, SsdIoPool, SsdOffloadConfig, SsdOffloadCounters, SsdOffloadMode,
    SsdOffloadStats, plan_coalesced_reads,
};
use dubu_core::gguf::{GgufFile, MappedTensorView};
use half::f16;
use rayon::prelude::*;

use crate::models::arch::cpu_dequant_slice;
use crate::models::config::{ModelError, Result};

mod loaders;
mod lookup;
#[cfg(test)]
mod tests;
use lookup::lookup_mmap_inner;
use lookup::lookup_ssd_inner;
#[cfg(test)]
use lookup::scatter_scaled_rows;

#[derive(Clone, Copy)]
enum SsdTableFormat {
    Raw {
        dtype: DType,
        offset: u64,
        row_bytes: usize,
    },
    ShardQ8SoA {
        qs_offset: u64,
        scales_offset: u64,
        qs_row_bytes: usize,
        scales_row_bytes: usize,
    },
    ShardF8E8M0 {
        w_offset: u64,
        s_offset: u64,
        w_row_bytes: usize,
        s_row_bytes: usize,
    },
}

pub struct SsdTableInner {
    format: SsdTableFormat,
    rows: usize,
    cols: usize,
    slot_bytes: usize,
    table_bytes: u64,
    reader: Arc<DirectFileReader>,
    scales_view: Option<ShardPlaneView>,
    cache: RowHotCache,
    io_pool: Arc<SsdIoPool>,
    prefetch_pool: Arc<SsdIoPool>,
    counters: Arc<SsdOffloadCounters>,
    coalesce_gap: usize,
    max_coalesced_read: usize,
}

enum MmapSource {
    Gguf {
        view: MappedTensorView,
        dtype: DType,
        row_bytes: usize,
    },
    ShardData {
        view: ShardPlaneView,
        dtype: DType,
        rows: usize,
        cols: usize,
        row_bytes: usize,
    },
    ShardQ8SoA {
        qs: ShardPlaneView,
        scales: ShardPlaneView,
        rows: usize,
        cols: usize,
        qs_row_bytes: usize,
        scales_row_bytes: usize,
    },
    ShardF8E8M0 {
        weight: ShardPlaneView,
        scales: ShardPlaneView,
        rows: usize,
        cols: usize,
        w_row_bytes: usize,
        s_row_bytes: usize,
    },
}

struct MmapTableInner {
    source: MmapSource,
    prefetch_pool: Arc<SsdIoPool>,
    counters: Arc<SsdOffloadCounters>,
}

enum HostEmbeddingBacking {
    Mmap(Arc<MmapTableInner>),
    Ssd(Arc<SsdTableInner>),
}

/// Async lookahead handle for pre-fetching Engram / PLE rows ahead of layer execution.
pub enum RowPrefetchHandle {
    Async {
        handle: PrefetchHandle<Result<Vec<f32>>>,
        counters: Arc<SsdOffloadCounters>,
    },
    Immediate(Result<Vec<f32>>),
}

impl RowPrefetchHandle {
    pub fn wait(self) -> Result<Vec<f32>> {
        match self {
            Self::Async { handle, counters } => {
                let t0 = Instant::now();
                let res = handle.wait();
                counters
                    .prefetch_wait_us
                    .fetch_add(t0.elapsed().as_micros() as u64, Ordering::Relaxed);
                res
            }
            Self::Immediate(res) => res,
        }
    }
}

fn decide_table_offload(
    cfg: &SsdOffloadConfig,
    policy: MemoryTierPolicy,
    table_bytes: u64,
    other_resident_bytes: u64,
    allocatable_uma_bytes: u64,
    topology: Option<&MemoryTopology>,
) -> bool {
    if cfg.mode == SsdOffloadMode::Always {
        return true;
    }
    if policy == MemoryTierPolicy::VolatileOnly {
        return false;
    }
    match (policy, topology) {
        (MemoryTierPolicy::Waterfall, _) => cfg.should_offload_table_with_headroom(
            table_bytes,
            other_resident_bytes,
            allocatable_uma_bytes,
        ),
        (MemoryTierPolicy::FastZoneFirst, Some(topo)) => cfg.should_offload_table_for_topology(
            table_bytes,
            other_resident_bytes,
            allocatable_uma_bytes,
            topo,
        ),
        (MemoryTierPolicy::Auto, Some(topo)) => cfg.should_offload_table_for_topology(
            table_bytes,
            other_resident_bytes,
            allocatable_uma_bytes,
            topo,
        ),
        _ => cfg.should_offload_table_with_headroom(
            table_bytes,
            other_resident_bytes,
            allocatable_uma_bytes,
        ),
    }
}

/// Tiered host/SSD embedding table for huge Engram & PLE tables (`per_layer_token_embd.weight`).
///
/// Uses direct/positional SSD reads + sharded 4-way Clock-LFU DRAM hot caching + read coalescing
/// + async lookahead prefetching when offloaded, or `MADV_RANDOM` mmap when host-mapped.
pub struct HostEmbeddingTable {
    backing: HostEmbeddingBacking,
}

impl HostEmbeddingTable {
    pub fn rows(&self) -> usize {
        match &self.backing {
            HostEmbeddingBacking::Mmap(m) => match &m.source {
                MmapSource::Gguf { view, .. } => view.rows,
                MmapSource::ShardData { rows, .. }
                | MmapSource::ShardQ8SoA { rows, .. }
                | MmapSource::ShardF8E8M0 { rows, .. } => *rows,
            },
            HostEmbeddingBacking::Ssd(inner) => inner.rows,
        }
    }

    pub fn cols(&self) -> usize {
        match &self.backing {
            HostEmbeddingBacking::Mmap(m) => match &m.source {
                MmapSource::Gguf { view, .. } => view.cols,
                MmapSource::ShardData { cols, .. }
                | MmapSource::ShardQ8SoA { cols, .. }
                | MmapSource::ShardF8E8M0 { cols, .. } => *cols,
            },
            HostEmbeddingBacking::Ssd(inner) => inner.cols,
        }
    }

    /// Total on-disk payload bytes of the table.
    pub fn byte_len(&self) -> u64 {
        match &self.backing {
            HostEmbeddingBacking::Mmap(m) => match &m.source {
                MmapSource::Gguf { view, .. } => view.bytes().len() as u64,
                MmapSource::ShardData { view, .. } => view.bytes().len() as u64,
                MmapSource::ShardQ8SoA { qs, scales, .. } => {
                    (qs.bytes().len() + scales.bytes().len()) as u64
                }
                MmapSource::ShardF8E8M0 { weight, scales, .. } => {
                    (weight.bytes().len() + scales.bytes().len()) as u64
                }
            },
            HostEmbeddingBacking::Ssd(inner) => inner.table_bytes,
        }
    }

    /// Physical RAM footprint accounted for in `MemoryBudget`:
    /// bounded DRAM hot cache for SSD-offloaded tables, full table size for mmap tables.
    pub fn resident_ram_bytes(&self) -> u64 {
        match &self.backing {
            HostEmbeddingBacking::Ssd(inner) => inner.cache.allocated_bytes(),
            _ => self.byte_len(),
        }
    }

    /// On-disk bytes excluded from UMA RAM admission when SSD offloading is active.
    pub fn ssd_offload_bytes(&self) -> u64 {
        match &self.backing {
            HostEmbeddingBacking::Ssd(inner) => inner.table_bytes,
            _ => 0,
        }
    }

    pub fn is_ssd_offloaded(&self) -> bool {
        matches!(self.backing, HostEmbeddingBacking::Ssd(_))
    }

    pub fn stats(&self) -> Option<SsdOffloadStats> {
        match &self.backing {
            HostEmbeddingBacking::Ssd(inner) => Some(inner.counters.snapshot_with_backend(
                inner.reader.is_direct_io(),
                inner.cache.allocated_bytes(),
                inner.table_bytes,
                Some(inner.reader.backend()),
            )),
            _ => None,
        }
    }

    pub fn lookup_rows(&self, tokens: &[u32]) -> Result<Vec<f32>> {
        self.lookup_rows_scaled(tokens, 1.0)
    }

    pub fn lookup_rows_scaled(&self, tokens: &[u32], scale: f32) -> Result<Vec<f32>> {
        if tokens.is_empty() {
            return Ok(Vec::new());
        }
        match &self.backing {
            HostEmbeddingBacking::Ssd(inner) => lookup_ssd_inner(inner, tokens, scale),
            HostEmbeddingBacking::Mmap(inner) => lookup_mmap_inner(inner, tokens, scale),
        }
    }

    /// Launch an asynchronous lookup + dequant + scale job ahead of the layer that consumes it.
    pub fn prefetch_rows_async(&self, tokens: Vec<u32>, scale: f32) -> RowPrefetchHandle {
        match &self.backing {
            HostEmbeddingBacking::Ssd(inner) => {
                inner
                    .counters
                    .prefetch_calls
                    .fetch_add(1, Ordering::Relaxed);
                let inner_c = Arc::clone(inner);
                let counters = Arc::clone(&inner.counters);
                let handle = inner
                    .prefetch_pool
                    .spawn_job(move || lookup_ssd_inner(&inner_c, &tokens, scale));
                RowPrefetchHandle::Async { handle, counters }
            }
            HostEmbeddingBacking::Mmap(inner) => {
                if tokens.len() >= 4 {
                    inner
                        .counters
                        .prefetch_calls
                        .fetch_add(1, Ordering::Relaxed);
                    let inner_c = Arc::clone(inner);
                    let counters = Arc::clone(&inner.counters);
                    let handle = inner
                        .prefetch_pool
                        .spawn_job(move || lookup_mmap_inner(&inner_c, &tokens, scale));
                    RowPrefetchHandle::Async { handle, counters }
                } else {
                    RowPrefetchHandle::Immediate(lookup_mmap_inner(inner, &tokens, scale))
                }
            }
        }
    }
}
