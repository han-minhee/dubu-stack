use std::collections::HashMap;
use std::sync::Arc;
use std::sync::atomic::Ordering;
use std::time::Instant;

use crate::core::{
    DType, DirectFileReader, MemoryTierPolicy, MemoryTopology, PrefetchHandle, RowHotCache,
    ShardFile, ShardPlaneView, SsdIoPool, SsdOffloadConfig, SsdOffloadCounters, SsdOffloadMode,
    SsdOffloadStats, plan_coalesced_reads,
};
use crate::gguf::{GgufFile, MappedTensorView};
use half::f16;
use rayon::prelude::*;

use crate::models::arch::cpu_dequant_slice;
use crate::models::config::{ModelError, Result};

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

pub(crate) struct SsdTableInner {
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
    pub fn load_opt_any(gguf: &GgufFile, names: &[&str]) -> Result<Option<Self>> {
        Self::load_opt_any_with_opts(gguf, names, &SsdOffloadConfig::default())
    }

    pub fn load_opt_any_with_opts(
        gguf: &GgufFile,
        names: &[&str],
        cfg: &SsdOffloadConfig,
    ) -> Result<Option<Self>> {
        Self::load_opt_any_with_budget(gguf, names, cfg, 0, 0)
    }

    pub fn load_opt_any_with_budget(
        gguf: &GgufFile,
        names: &[&str],
        cfg: &SsdOffloadConfig,
        other_resident_bytes: u64,
        allocatable_uma_bytes: u64,
    ) -> Result<Option<Self>> {
        Self::load_opt_any_with_topology(
            gguf,
            names,
            cfg,
            other_resident_bytes,
            allocatable_uma_bytes,
            None,
        )
    }

    pub fn load_opt_any_with_topology(
        gguf: &GgufFile,
        names: &[&str],
        cfg: &SsdOffloadConfig,
        other_resident_bytes: u64,
        allocatable_uma_bytes: u64,
        topology: Option<&MemoryTopology>,
    ) -> Result<Option<Self>> {
        Self::load_opt_any_with_policy(
            gguf,
            names,
            cfg,
            MemoryTierPolicy::Auto,
            other_resident_bytes,
            allocatable_uma_bytes,
            topology,
        )
    }

    pub fn load_opt_any_with_policy(
        gguf: &GgufFile,
        names: &[&str],
        cfg: &SsdOffloadConfig,
        policy: MemoryTierPolicy,
        other_resident_bytes: u64,
        allocatable_uma_bytes: u64,
        topology: Option<&MemoryTopology>,
    ) -> Result<Option<Self>> {
        for &name in names {
            if gguf.tensors.contains_key(name) {
                let view = gguf.mapped_tensor_view(name)?;
                let dtype = view.ggml_type.to_dtype()?;
                let row_bytes = dtype.row_bytes(view.cols)?;
                let table_bytes = view.bytes().len() as u64;

                let should_offload = decide_table_offload(
                    cfg,
                    policy,
                    table_bytes,
                    other_resident_bytes,
                    allocatable_uma_bytes,
                    topology,
                );
                if should_offload {
                    let region = gguf.file_tensor_region(name)?;
                    // Sub-page rows suffer 4 KiB O_DIRECT amplification and miss OS page-cache hits.
                    let use_direct = cfg.use_direct_io && row_bytes >= 4096;
                    let reader = DirectFileReader::open(&region.path, use_direct).map_err(|e| {
                        ModelError::Core(crate::core::CoreError::CacheError(e.to_string()))
                    })?;
                    let cache = RowHotCache::new(cfg.dram_cache_bytes, row_bytes, region.rows);
                    let inner = Arc::new(SsdTableInner {
                        format: SsdTableFormat::Raw {
                            dtype,
                            offset: region.offset,
                            row_bytes,
                        },
                        rows: region.rows,
                        cols: region.cols,
                        slot_bytes: row_bytes,
                        table_bytes,
                        reader: Arc::new(reader),
                        scales_view: None,
                        cache,
                        io_pool: Arc::new(SsdIoPool::new(cfg.effective_io_threads())),
                        prefetch_pool: Arc::new(SsdIoPool::new(
                            cfg.effective_io_threads().clamp(2, 8),
                        )),
                        counters: Arc::new(SsdOffloadCounters::default()),
                        coalesce_gap: cfg.coalesce_gap_bytes,
                        max_coalesced_read: cfg.max_coalesced_read_bytes,
                    });
                    return Ok(Some(Self {
                        backing: HostEmbeddingBacking::Ssd(inner),
                    }));
                }

                view.advise_random();
                return Ok(Some(Self {
                    backing: HostEmbeddingBacking::Mmap(Arc::new(MmapTableInner {
                        source: MmapSource::Gguf {
                            view,
                            dtype,
                            row_bytes,
                        },
                        prefetch_pool: Arc::new(SsdIoPool::new(
                            cfg.effective_io_threads().clamp(2, 8),
                        )),
                        counters: Arc::new(SsdOffloadCounters::default()),
                    })),
                }));
            }
        }
        Ok(None)
    }

    pub fn load_shard_opt_any(shard: &ShardFile, names: &[&str]) -> Result<Option<Self>> {
        Self::load_shard_opt_any_with_opts(shard, names, &SsdOffloadConfig::default())
    }

    pub fn load_shard_opt_any_with_opts(
        shard: &ShardFile,
        names: &[&str],
        cfg: &SsdOffloadConfig,
    ) -> Result<Option<Self>> {
        Self::load_shard_opt_any_with_budget(shard, names, cfg, 0, 0)
    }

    pub fn load_shard_opt_any_with_budget(
        shard: &ShardFile,
        names: &[&str],
        cfg: &SsdOffloadConfig,
        other_resident_bytes: u64,
        allocatable_uma_bytes: u64,
    ) -> Result<Option<Self>> {
        Self::load_shard_opt_any_with_topology(
            shard,
            names,
            cfg,
            other_resident_bytes,
            allocatable_uma_bytes,
            None,
        )
    }

    pub fn load_shard_opt_any_with_topology(
        shard: &ShardFile,
        names: &[&str],
        cfg: &SsdOffloadConfig,
        other_resident_bytes: u64,
        allocatable_uma_bytes: u64,
        topology: Option<&MemoryTopology>,
    ) -> Result<Option<Self>> {
        Self::load_shard_opt_any_with_policy(
            shard,
            names,
            cfg,
            MemoryTierPolicy::Auto,
            other_resident_bytes,
            allocatable_uma_bytes,
            topology,
        )
    }

    pub fn load_shard_opt_any_with_policy(
        shard: &ShardFile,
        names: &[&str],
        cfg: &SsdOffloadConfig,
        policy: MemoryTierPolicy,
        other_resident_bytes: u64,
        allocatable_uma_bytes: u64,
        topology: Option<&MemoryTopology>,
    ) -> Result<Option<Self>> {
        let pick_offload = |table_bytes: u64| {
            decide_table_offload(
                cfg,
                policy,
                table_bytes,
                other_resident_bytes,
                allocatable_uma_bytes,
                topology,
            )
        };
        for &name in names {
            if shard.has_tensor(name) {
                let entry = shard.tensor(name)?;
                if entry.shape.len() != 2 {
                    return Err(ModelError::Unsupported(format!(
                        "expected 2D shape for HostEmbeddingTable {name}, got {:?}",
                        entry.shape
                    )));
                }
                let rows = entry.shape[0];
                let cols = entry.shape[1];
                if entry.dtype == DType::Q8_0 && entry.planes.iter().any(|p| p.plane_name == "qs") {
                    let qs_region = shard.plane_region(entry, "qs")?;
                    let sc_region = shard.plane_region(entry, "scales")?;
                    let (qs_u32, sc_u32) = crate::core::repack::q8_0_row_strides(cols, false);
                    let qs_row_bytes = qs_u32 * 4;
                    let scales_row_bytes = sc_u32 * 4;
                    let table_bytes = qs_region.byte_len + sc_region.byte_len;

                    if pick_offload(table_bytes) {
                        let slot_bytes = qs_row_bytes + scales_row_bytes;
                        let use_direct = cfg.use_direct_io && qs_row_bytes >= 4096;
                        let reader =
                            DirectFileReader::open(&qs_region.path, use_direct).map_err(|e| {
                                ModelError::Core(crate::core::CoreError::CacheError(e.to_string()))
                            })?;
                        let scales_view = shard.plane_view(entry, "scales").ok();
                        if let Some(sv) = &scales_view {
                            sv.advise_random();
                        }
                        let cache = RowHotCache::new(cfg.dram_cache_bytes, slot_bytes, rows);
                        let inner = Arc::new(SsdTableInner {
                            format: SsdTableFormat::ShardQ8SoA {
                                qs_offset: qs_region.offset,
                                scales_offset: sc_region.offset,
                                qs_row_bytes,
                                scales_row_bytes,
                            },
                            rows,
                            cols,
                            slot_bytes,
                            table_bytes,
                            reader: Arc::new(reader),
                            scales_view,
                            cache,
                            io_pool: Arc::new(SsdIoPool::new(cfg.effective_io_threads())),
                            prefetch_pool: Arc::new(SsdIoPool::new(
                                cfg.effective_io_threads().clamp(2, 8),
                            )),
                            counters: Arc::new(SsdOffloadCounters::default()),
                            coalesce_gap: cfg.coalesce_gap_bytes,
                            max_coalesced_read: cfg.max_coalesced_read_bytes,
                        });
                        return Ok(Some(Self {
                            backing: HostEmbeddingBacking::Ssd(inner),
                        }));
                    }

                    let qs = shard.plane_view(entry, "qs")?;
                    let scales = shard.plane_view(entry, "scales")?;
                    qs.advise_random();
                    scales.advise_random();
                    return Ok(Some(Self {
                        backing: HostEmbeddingBacking::Mmap(Arc::new(MmapTableInner {
                            source: MmapSource::ShardQ8SoA {
                                qs,
                                scales,
                                rows,
                                cols,
                                qs_row_bytes,
                                scales_row_bytes,
                            },
                            prefetch_pool: Arc::new(SsdIoPool::new(
                                cfg.effective_io_threads().clamp(2, 8),
                            )),
                            counters: Arc::new(SsdOffloadCounters::default()),
                        })),
                    }));
                }

                if entry.dtype == DType::F8_E4M3
                    && entry.planes.iter().any(|p| p.plane_name == "weight")
                    && entry.planes.iter().any(|p| p.plane_name == "scales")
                {
                    let w_region = shard.plane_region(entry, "weight")?;
                    let s_region = shard.plane_region(entry, "scales")?;
                    let w_row_bytes = cols;
                    let s_row_bytes = cols.div_ceil(32);
                    let table_bytes = w_region.byte_len + s_region.byte_len;

                    if pick_offload(table_bytes) {
                        let slot_bytes = w_row_bytes + s_row_bytes;
                        let use_direct = cfg.use_direct_io && w_row_bytes >= 4096;
                        let reader =
                            DirectFileReader::open(&w_region.path, use_direct).map_err(|e| {
                                ModelError::Core(crate::core::CoreError::CacheError(e.to_string()))
                            })?;
                        let scales_view = shard.plane_view(entry, "scales").ok();
                        if let Some(sv) = &scales_view {
                            sv.advise_random();
                        }
                        let cache = RowHotCache::new(cfg.dram_cache_bytes, slot_bytes, rows);
                        let inner = Arc::new(SsdTableInner {
                            format: SsdTableFormat::ShardF8E8M0 {
                                w_offset: w_region.offset,
                                s_offset: s_region.offset,
                                w_row_bytes,
                                s_row_bytes,
                            },
                            rows,
                            cols,
                            slot_bytes,
                            table_bytes,
                            reader: Arc::new(reader),
                            scales_view,
                            cache,
                            io_pool: Arc::new(SsdIoPool::new(cfg.effective_io_threads())),
                            prefetch_pool: Arc::new(SsdIoPool::new(
                                cfg.effective_io_threads().clamp(2, 8),
                            )),
                            counters: Arc::new(SsdOffloadCounters::default()),
                            coalesce_gap: cfg.coalesce_gap_bytes,
                            max_coalesced_read: cfg.max_coalesced_read_bytes,
                        });
                        return Ok(Some(Self {
                            backing: HostEmbeddingBacking::Ssd(inner),
                        }));
                    }

                    let weight = shard.plane_view(entry, "weight")?;
                    let scales = shard.plane_view(entry, "scales")?;
                    weight.advise_random();
                    scales.advise_random();
                    return Ok(Some(Self {
                        backing: HostEmbeddingBacking::Mmap(Arc::new(MmapTableInner {
                            source: MmapSource::ShardF8E8M0 {
                                weight,
                                scales,
                                rows,
                                cols,
                                w_row_bytes,
                                s_row_bytes,
                            },
                            prefetch_pool: Arc::new(SsdIoPool::new(
                                cfg.effective_io_threads().clamp(2, 8),
                            )),
                            counters: Arc::new(SsdOffloadCounters::default()),
                        })),
                    }));
                }

                let region = shard.plane_region(entry, "data")?;
                let row_bytes = entry.dtype.row_bytes(cols)?;
                let table_bytes = region.byte_len;
                if pick_offload(table_bytes) {
                    let use_direct = cfg.use_direct_io && row_bytes >= 4096;
                    let reader = DirectFileReader::open(&region.path, use_direct).map_err(|e| {
                        ModelError::Core(crate::core::CoreError::CacheError(e.to_string()))
                    })?;
                    let cache = RowHotCache::new(cfg.dram_cache_bytes, row_bytes, rows);
                    let inner = Arc::new(SsdTableInner {
                        format: SsdTableFormat::Raw {
                            dtype: entry.dtype,
                            offset: region.offset,
                            row_bytes,
                        },
                        rows,
                        cols,
                        slot_bytes: row_bytes,
                        table_bytes,
                        reader: Arc::new(reader),
                        scales_view: None,
                        cache,
                        io_pool: Arc::new(SsdIoPool::new(cfg.effective_io_threads())),
                        prefetch_pool: Arc::new(SsdIoPool::new(
                            cfg.effective_io_threads().clamp(2, 8),
                        )),
                        counters: Arc::new(SsdOffloadCounters::default()),
                        coalesce_gap: cfg.coalesce_gap_bytes,
                        max_coalesced_read: cfg.max_coalesced_read_bytes,
                    });
                    return Ok(Some(Self {
                        backing: HostEmbeddingBacking::Ssd(inner),
                    }));
                }

                let view = shard.plane_view(entry, "data")?;
                view.advise_random();
                return Ok(Some(Self {
                    backing: HostEmbeddingBacking::Mmap(Arc::new(MmapTableInner {
                        source: MmapSource::ShardData {
                            view,
                            dtype: entry.dtype,
                            rows,
                            cols,
                            row_bytes,
                        },
                        prefetch_pool: Arc::new(SsdIoPool::new(
                            cfg.effective_io_threads().clamp(2, 8),
                        )),
                        counters: Arc::new(SsdOffloadCounters::default()),
                    })),
                }));
            }
        }
        Ok(None)
    }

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

fn deduplicate_rows(tokens: &[u32], rows: usize) -> (Vec<u32>, Vec<usize>) {
    let max_row = rows.saturating_sub(1);
    if tokens.len() == 1 {
        let r = (tokens[0] as usize).min(max_row) as u32;
        return (vec![r], vec![0]);
    }
    let mut seen: HashMap<u32, usize> = HashMap::with_capacity(tokens.len());
    let mut unique = Vec::with_capacity(tokens.len());
    let mut map = Vec::with_capacity(tokens.len());
    for &tok in tokens {
        let r = (tok as usize).min(max_row) as u32;
        let slot = match seen.get(&r) {
            Some(&idx) => idx,
            None => {
                let idx = unique.len();
                unique.push(r);
                seen.insert(r, idx);
                idx
            }
        };
        map.push(slot);
    }
    (unique, map)
}

fn dequant_ssd_slot(format: SsdTableFormat, cols: usize, slot: &[u8]) -> Result<Vec<f32>> {
    match format {
        SsdTableFormat::Raw { dtype, .. } => cpu_dequant_slice(dtype, slot, 1, cols),
        SsdTableFormat::ShardQ8SoA { qs_row_bytes, .. } => {
            let q_row = &slot[..qs_row_bytes];
            let s_row = &slot[qs_row_bytes..];
            Ok(dequant_q8_soa_row(q_row, s_row, cols))
        }
        SsdTableFormat::ShardF8E8M0 { w_row_bytes, .. } => {
            let w_row = &slot[..w_row_bytes];
            let s_row = &slot[w_row_bytes..];
            Ok(dequant_f8_e8m0_row(w_row, s_row, cols))
        }
    }
}

fn dequant_f8_e8m0_row(w_row: &[u8], s_row: &[u8], cols: usize) -> Vec<f32> {
    let mut out = Vec::with_capacity(cols);
    for (block, weights) in w_row[..cols].chunks(32).enumerate() {
        let sb = s_row[block];
        let scale = if sb == 255 {
            0.0f32
        } else {
            crate::core::e8m0_to_f32_half(sb) * 2.0
        };
        out.extend(weights.iter().map(|&b| {
            let v = crate::core::dequantize_f8_e4m3_byte(b);
            if v.is_nan() { 0.0f32 } else { v * scale }
        }));
    }
    out
}

fn dequant_q8_soa_row(q_row: &[u8], s_row: &[u8], cols: usize) -> Vec<f32> {
    let n_blocks = cols / 32;
    let mut out = Vec::with_capacity(cols);
    for b in 0..n_blocks {
        let d = f16::from_le_bytes([s_row[b * 2], s_row[b * 2 + 1]]).to_f32();
        let qb = &q_row[b * 32..(b + 1) * 32];
        for &byte in qb {
            out.push((byte as i8) as f32 * d);
        }
    }
    out
}

fn scatter_scaled_rows(
    mut unique_f32: Vec<f32>,
    slot_map: &[usize],
    cols: usize,
    scale: f32,
) -> Vec<f32> {
    let apply_scale = (scale - 1.0).abs() > 1e-7;
    // Deduplication keeps first-seen order. Without repeats the rows
    // already occupy their final slots, including single-token decode.
    if unique_f32.len() == slot_map.len() * cols {
        if apply_scale {
            for value in &mut unique_f32 {
                *value *= scale;
            }
        }
        return unique_f32;
    }
    let mut out = Vec::with_capacity(slot_map.len() * cols);
    for &u_idx in slot_map {
        let src = &unique_f32[u_idx * cols..(u_idx + 1) * cols];
        if apply_scale {
            out.extend(src.iter().map(|&v| v * scale));
        } else {
            out.extend_from_slice(src);
        }
    }
    out
}

fn lookup_ssd_inner(inner: &SsdTableInner, tokens: &[u32], scale: f32) -> Result<Vec<f32>> {
    let (unique_rows, slot_map) = deduplicate_rows(tokens, inner.rows);
    let dedup_saved = tokens.len().saturating_sub(unique_rows.len());
    if dedup_saved > 0 {
        inner
            .counters
            .batch_dedup_hits
            .fetch_add(dedup_saved as u64, Ordering::Relaxed);
    }

    let n_unique = unique_rows.len();
    let slot_bytes = inner.slot_bytes;
    let mut raw_buf = vec![0u8; n_unique * slot_bytes];
    let mut misses: Vec<(usize, u32)> = Vec::new();

    for (u_idx, &row_idx) in unique_rows.iter().enumerate() {
        let dst = &mut raw_buf[u_idx * slot_bytes..(u_idx + 1) * slot_bytes];
        if inner.cache.get_into(row_idx, dst) {
            inner.counters.cache_hits.fetch_add(1, Ordering::Relaxed);
        } else {
            inner.counters.cache_misses.fetch_add(1, Ordering::Relaxed);
            misses.push((u_idx, row_idx));
        }
    }

    if !misses.is_empty() {
        let mmap_scales = inner.scales_view.as_ref().map(|sv| sv.bytes());
        let reqs: Vec<(usize, u64, usize)> = match (inner.format, mmap_scales) {
            (
                SsdTableFormat::Raw {
                    offset, row_bytes, ..
                },
                _,
            ) => misses
                .iter()
                .enumerate()
                .map(|(m_idx, &(_, row_idx))| {
                    (
                        m_idx,
                        offset + (row_idx as u64) * (row_bytes as u64),
                        row_bytes,
                    )
                })
                .collect(),
            (
                SsdTableFormat::ShardQ8SoA {
                    qs_offset,
                    qs_row_bytes,
                    scales_row_bytes,
                    ..
                },
                Some(sc_bytes),
            ) => misses
                .iter()
                .enumerate()
                .map(|(m_idx, &(u_idx, row_idx))| {
                    let ru = row_idx as usize;
                    let base = u_idx * slot_bytes;
                    raw_buf[base + qs_row_bytes..base + slot_bytes].copy_from_slice(
                        &sc_bytes[ru * scales_row_bytes..(ru + 1) * scales_row_bytes],
                    );
                    (
                        m_idx,
                        qs_offset + (row_idx as u64) * (qs_row_bytes as u64),
                        qs_row_bytes,
                    )
                })
                .collect(),
            (
                SsdTableFormat::ShardF8E8M0 {
                    w_offset,
                    w_row_bytes,
                    s_row_bytes,
                    ..
                },
                Some(sc_bytes),
            ) => misses
                .iter()
                .enumerate()
                .map(|(m_idx, &(u_idx, row_idx))| {
                    let ru = row_idx as usize;
                    let base = u_idx * slot_bytes;
                    raw_buf[base + w_row_bytes..base + slot_bytes]
                        .copy_from_slice(&sc_bytes[ru * s_row_bytes..(ru + 1) * s_row_bytes]);
                    (
                        m_idx,
                        w_offset + (row_idx as u64) * (w_row_bytes as u64),
                        w_row_bytes,
                    )
                })
                .collect(),
            (
                SsdTableFormat::ShardQ8SoA {
                    qs_offset,
                    scales_offset,
                    qs_row_bytes,
                    scales_row_bytes,
                },
                None,
            ) => {
                let mut v = Vec::with_capacity(misses.len() * 2);
                for (m_idx, &(_, row_idx)) in misses.iter().enumerate() {
                    v.push((
                        m_idx * 2,
                        qs_offset + (row_idx as u64) * (qs_row_bytes as u64),
                        qs_row_bytes,
                    ));
                    v.push((
                        m_idx * 2 + 1,
                        scales_offset + (row_idx as u64) * (scales_row_bytes as u64),
                        scales_row_bytes,
                    ));
                }
                v
            }
            (
                SsdTableFormat::ShardF8E8M0 {
                    w_offset,
                    s_offset,
                    w_row_bytes,
                    s_row_bytes,
                },
                None,
            ) => {
                let mut v = Vec::with_capacity(misses.len() * 2);
                for (m_idx, &(_, row_idx)) in misses.iter().enumerate() {
                    v.push((
                        m_idx * 2,
                        w_offset + (row_idx as u64) * (w_row_bytes as u64),
                        w_row_bytes,
                    ));
                    v.push((
                        m_idx * 2 + 1,
                        s_offset + (row_idx as u64) * (s_row_bytes as u64),
                        s_row_bytes,
                    ));
                }
                v
            }
        };

        let groups = plan_coalesced_reads(&reqs, inner.coalesce_gap, inner.max_coalesced_read);
        let total_span_bytes: u64 = groups.iter().map(|g| g.span_len as u64).sum();
        inner
            .counters
            .ssd_reads
            .fetch_add(groups.len() as u64, Ordering::Relaxed);
        inner
            .counters
            .ssd_coalesced_reads
            .fetch_add(reqs.len() as u64, Ordering::Relaxed);
        inner
            .counters
            .ssd_bytes_read
            .fetch_add(total_span_bytes, Ordering::Relaxed);

        let has_mmap_scales = mmap_scales.is_some();
        let copy_slice_to_raw = |raw_buf: &mut [u8],
                                 group: &crate::core::CoalescedGroup,
                                 span: &[u8]| {
            for sl in &group.slices {
                let src = &span[sl.rel_offset..sl.rel_offset + sl.byte_len];
                match inner.format {
                    SsdTableFormat::Raw { .. } => {
                        let (u_idx, _) = misses[sl.req_idx];
                        raw_buf[u_idx * slot_bytes..(u_idx + 1) * slot_bytes].copy_from_slice(src);
                    }
                    SsdTableFormat::ShardQ8SoA {
                        qs_row_bytes: r0_len,
                        ..
                    }
                    | SsdTableFormat::ShardF8E8M0 {
                        w_row_bytes: r0_len,
                        ..
                    } if has_mmap_scales => {
                        let (u_idx, _) = misses[sl.req_idx];
                        let base = u_idx * slot_bytes;
                        raw_buf[base..base + r0_len].copy_from_slice(src);
                    }
                    SsdTableFormat::ShardQ8SoA {
                        qs_row_bytes: r0_len,
                        ..
                    }
                    | SsdTableFormat::ShardF8E8M0 {
                        w_row_bytes: r0_len,
                        ..
                    } => {
                        let m_idx = sl.req_idx / 2;
                        let is_scale = (sl.req_idx & 1) == 1;
                        let (u_idx, _) = misses[m_idx];
                        let base = u_idx * slot_bytes;
                        if is_scale {
                            raw_buf[base + r0_len..base + slot_bytes].copy_from_slice(src);
                        } else {
                            raw_buf[base..base + r0_len].copy_from_slice(src);
                        }
                    }
                }
            }
        };

        if inner.reader.parallel_uring_count() >= 2 && groups.len() >= 4 {
            struct RingPackedSpans {
                data: Vec<u8>,
                meta: Vec<(usize, usize, usize)>,
            }
            let n_rings = inner.reader.parallel_uring_count().min(8);
            let chunk_size = groups.len().div_ceil(n_rings);
            let group_spans: Vec<(u64, usize)> =
                groups.iter().map(|g| (g.file_offset, g.span_len)).collect();
            let results: Vec<Result<RingPackedSpans>> = std::thread::scope(|s| {
                let mut handles = Vec::with_capacity(n_rings);
                for (w, chunk) in group_spans.chunks(chunk_size).enumerate() {
                    let reader = &inner.reader;
                    let base_idx = w * chunk_size;
                    let est_bytes: usize = chunk.iter().map(|&(_, l)| l).sum();
                    handles.push(s.spawn(move || {
                        let mut data = Vec::with_capacity(est_bytes);
                        let mut meta = Vec::with_capacity(chunk.len());
                        reader
                            .read_batch_into_ring(w, chunk, |local_i, span| {
                                let start = data.len();
                                data.extend_from_slice(span);
                                meta.push((base_idx + local_i, start, span.len()));
                            })
                            .map_err(|e| {
                                ModelError::Core(crate::core::CoreError::CacheError(e.to_string()))
                            })?;
                        Ok(RingPackedSpans { data, meta })
                    }));
                }
                handles
                    .into_iter()
                    .map(|h| {
                        h.join().unwrap_or_else(|_| {
                            Err(ModelError::Core(crate::core::CoreError::CacheError(
                                "io_uring worker panicked".into(),
                            )))
                        })
                    })
                    .collect()
            });
            for res in results {
                let packed = res?;
                for (g_idx, start, len) in packed.meta {
                    copy_slice_to_raw(
                        &mut raw_buf,
                        &groups[g_idx],
                        &packed.data[start..start + len],
                    );
                }
            }
        } else if inner.reader.has_batch_uring() {
            let group_spans: Vec<(u64, usize)> =
                groups.iter().map(|g| (g.file_offset, g.span_len)).collect();
            inner
                .reader
                .read_batch_into(&group_spans, |g_idx, span| {
                    copy_slice_to_raw(&mut raw_buf, &groups[g_idx], span);
                })
                .map_err(|e| ModelError::Core(crate::core::CoreError::CacheError(e.to_string())))?;
        } else {
            type ReadSpanJob =
                Box<dyn FnOnce() -> Result<(crate::core::CoalescedGroup, Vec<u8>)> + Send>;
            let jobs: Vec<ReadSpanJob> = groups
                .into_iter()
                .map(|g| {
                    let reader = Arc::clone(&inner.reader);
                    Box::new(move || {
                        let mut span = vec![0u8; g.span_len];
                        reader
                            .read_exact_at(g.file_offset, &mut span)
                            .map_err(|e| {
                                ModelError::Core(crate::core::CoreError::CacheError(e.to_string()))
                            })?;
                        Ok((g, span))
                    }) as _
                })
                .collect();
            for res in inner.io_pool.execute_parallel(jobs) {
                let (group, span) = res?;
                copy_slice_to_raw(&mut raw_buf, &group, &span);
            }
        }

        for &(u_idx, row_idx) in &misses {
            inner.cache.insert(
                row_idx,
                &raw_buf[u_idx * slot_bytes..(u_idx + 1) * slot_bytes],
            );
        }
    }

    let cols = inner.cols;
    let format = inner.format;
    let unique_f32: Vec<f32> = if n_unique >= 32 {
        let rows_deq: Vec<Vec<f32>> = (0..n_unique)
            .into_par_iter()
            .map(|u_idx| {
                let slot = &raw_buf[u_idx * slot_bytes..(u_idx + 1) * slot_bytes];
                dequant_ssd_slot(format, cols, slot)
            })
            .collect::<Result<Vec<_>>>()?;
        rows_deq.into_iter().flatten().collect()
    } else {
        let mut flat = Vec::with_capacity(n_unique * cols);
        for u_idx in 0..n_unique {
            let slot = &raw_buf[u_idx * slot_bytes..(u_idx + 1) * slot_bytes];
            flat.extend_from_slice(&dequant_ssd_slot(format, cols, slot)?);
        }
        flat
    };

    Ok(scatter_scaled_rows(unique_f32, &slot_map, cols, scale))
}

fn lookup_mmap_inner(inner: &MmapTableInner, tokens: &[u32], scale: f32) -> Result<Vec<f32>> {
    match &inner.source {
        MmapSource::Gguf {
            view,
            dtype,
            row_bytes,
        } => lookup_mmap_raw(
            view.bytes(),
            view.rows,
            view.cols,
            *dtype,
            *row_bytes,
            tokens,
            scale,
        ),
        MmapSource::ShardData {
            view,
            dtype,
            rows,
            cols,
            row_bytes,
        } => lookup_mmap_raw(
            view.bytes(),
            *rows,
            *cols,
            *dtype,
            *row_bytes,
            tokens,
            scale,
        ),
        MmapSource::ShardQ8SoA {
            qs,
            scales,
            rows,
            cols,
            qs_row_bytes,
            scales_row_bytes,
        } => lookup_mmap_two_plane(
            qs.bytes(),
            scales.bytes(),
            *rows,
            *cols,
            *qs_row_bytes,
            *scales_row_bytes,
            tokens,
            scale,
            dequant_q8_soa_row,
        ),
        MmapSource::ShardF8E8M0 {
            weight,
            scales,
            rows,
            cols,
            w_row_bytes,
            s_row_bytes,
        } => lookup_mmap_two_plane(
            weight.bytes(),
            scales.bytes(),
            *rows,
            *cols,
            *w_row_bytes,
            *s_row_bytes,
            tokens,
            scale,
            dequant_f8_e8m0_row,
        ),
    }
}

fn lookup_mmap_raw(
    raw: &[u8],
    rows: usize,
    cols: usize,
    dtype: DType,
    row_bytes: usize,
    tokens: &[u32],
    scale: f32,
) -> Result<Vec<f32>> {
    let (unique_rows, slot_map) = deduplicate_rows(tokens, rows);
    let unique_f32: Vec<f32> = if unique_rows.len() >= 8 {
        let rows_deq: Vec<Vec<f32>> = unique_rows
            .par_iter()
            .map(|&r| {
                let ru = r as usize;
                let slice = &raw[ru * row_bytes..(ru + 1) * row_bytes];
                cpu_dequant_slice(dtype, slice, 1, cols)
            })
            .collect::<Result<Vec<_>>>()?;
        rows_deq.into_iter().flatten().collect()
    } else {
        let mut flat = Vec::with_capacity(unique_rows.len() * cols);
        for &r in &unique_rows {
            let ru = r as usize;
            let slice = &raw[ru * row_bytes..(ru + 1) * row_bytes];
            flat.extend_from_slice(&cpu_dequant_slice(dtype, slice, 1, cols)?);
        }
        flat
    };
    Ok(scatter_scaled_rows(unique_f32, &slot_map, cols, scale))
}

#[allow(clippy::too_many_arguments)]
fn lookup_mmap_two_plane<F: Fn(&[u8], &[u8], usize) -> Vec<f32> + Sync>(
    p0_raw: &[u8],
    p1_raw: &[u8],
    rows: usize,
    cols: usize,
    p0_row_bytes: usize,
    p1_row_bytes: usize,
    tokens: &[u32],
    scale: f32,
    dequant_row: F,
) -> Result<Vec<f32>> {
    let (unique_rows, slot_map) = deduplicate_rows(tokens, rows);
    let unique_f32: Vec<f32> = if unique_rows.len() >= 8 {
        unique_rows
            .par_iter()
            .flat_map_iter(|&r| {
                let ru = r as usize;
                let r0 = &p0_raw[ru * p0_row_bytes..(ru + 1) * p0_row_bytes];
                let r1 = &p1_raw[ru * p1_row_bytes..(ru + 1) * p1_row_bytes];
                dequant_row(r0, r1, cols)
            })
            .collect()
    } else {
        let mut flat = Vec::with_capacity(unique_rows.len() * cols);
        for &r in &unique_rows {
            let ru = r as usize;
            let r0 = &p0_raw[ru * p0_row_bytes..(ru + 1) * p0_row_bytes];
            let r1 = &p1_raw[ru * p1_row_bytes..(ru + 1) * p1_row_bytes];
            flat.extend_from_slice(&dequant_row(r0, r1, cols));
        }
        flat
    };
    Ok(scatter_scaled_rows(unique_f32, &slot_map, cols, scale))
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::core::{ShardWriter, SsdOffloadMode, quantize_q8_0_row, repack_q8_0_multi_bytes};
    use crate::gguf::{GgmlType, GgufValue, GgufWriter};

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
}
