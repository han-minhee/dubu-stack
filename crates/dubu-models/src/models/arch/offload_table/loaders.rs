use super::*;

/// Resolve `DUBU_ENGRAM_DIRECT_IO=auto|1|0` (default `auto`, following `cfg.use_direct_io`).
/// Sub-4 KiB rows are read through 4 KiB-aligned coalesced slabs with `io_uring`
/// `READ_FIXED`, so direct I/O no longer amplifies IOPS or pollutes the OS page cache.
fn engram_direct_io_enabled(cfg: &SsdOffloadConfig) -> bool {
    match std::env::var("DUBU_ENGRAM_DIRECT_IO") {
        Ok(v) => match v.trim().to_ascii_lowercase().as_str() {
            "1" | "true" | "on" | "yes" => true,
            "0" | "false" | "off" | "no" => false,
            _ => cfg.use_direct_io,
        },
        Err(_) => cfg.use_direct_io,
    }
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
                    let use_direct = engram_direct_io_enabled(cfg);
                    let reader = DirectFileReader::open(&region.path, use_direct).map_err(|e| {
                        ModelError::Core(dubu_core::core::CoreError::CacheError(e.to_string()))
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
                    let (qs_u32, sc_u32) = dubu_core::core::repack::q8_0_row_strides(cols, false);
                    let qs_row_bytes = qs_u32 * 4;
                    let scales_row_bytes = sc_u32 * 4;
                    let table_bytes = qs_region.byte_len + sc_region.byte_len;

                    if pick_offload(table_bytes) {
                        let slot_bytes = qs_row_bytes + scales_row_bytes;
                        let use_direct = engram_direct_io_enabled(cfg);
                        let reader =
                            DirectFileReader::open(&qs_region.path, use_direct).map_err(|e| {
                                ModelError::Core(dubu_core::core::CoreError::CacheError(
                                    e.to_string(),
                                ))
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
                        let use_direct = engram_direct_io_enabled(cfg);
                        let reader =
                            DirectFileReader::open(&w_region.path, use_direct).map_err(|e| {
                                ModelError::Core(dubu_core::core::CoreError::CacheError(
                                    e.to_string(),
                                ))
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
                    let use_direct = engram_direct_io_enabled(cfg);
                    let reader = DirectFileReader::open(&region.path, use_direct).map_err(|e| {
                        ModelError::Core(dubu_core::core::CoreError::CacheError(e.to_string()))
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
}
