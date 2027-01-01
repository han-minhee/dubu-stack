use super::*;
impl PagedKvCache {
    pub fn new(dev: &Device, config: KvCacheConfig) -> Result<Self> {
        Self::create_inner(dev, config, None, None)
    }

    pub fn with_ssd_spill(
        dev: &Device,
        config: KvCacheConfig,
        spill_dir: impl AsRef<Path>,
        max_bytes: u64,
    ) -> Result<Self> {
        let opts = KvSsdSpillOptions {
            max_bytes,
            ..Default::default()
        };
        Self::with_ssd_spill_options(dev, config, spill_dir, opts)
    }

    pub fn with_ssd_spill_options(
        dev: &Device,
        config: KvCacheConfig,
        spill_dir: impl AsRef<Path>,
        opts: KvSsdSpillOptions,
    ) -> Result<Self> {
        Self::create_inner(dev, config, Some((spill_dir.as_ref(), &opts)), None)
    }

    /// Construct a paged KV cache backed by an ordered cascade of spill tiers (e.g. slow RAM,
    /// NVMe SSD, SATA SSD, and custom registered tiers such as HDD), preserving CoW speculative
    /// guards, fence-safe reclamation, and TBW endurance budgets across both backends.
    pub fn with_spill_tiers(
        dev: &Device,
        config: KvCacheConfig,
        tiers: &[SpillTierConfig],
        registry: Option<&TierChannelRegistry>,
    ) -> Result<Self> {
        let default_reg = TierChannelRegistry::new();
        let reg = registry.unwrap_or(&default_reg);
        let eligible: Vec<&SpillTierConfig> = tiers
            .iter()
            .filter(|t| {
                t.is_enabled() && (t.effective_access().is_implemented() || reg.has_override(t))
            })
            .collect();
        if eligible.is_empty() {
            return Self::new(dev, config);
        }
        if eligible.len() == 1 {
            let t = eligible[0];
            if !t.kind.is_volatile()
                && !reg.has_override(t)
                && let Some(dir) = t.path.as_deref()
            {
                let max_bytes = t.effective_capacity_bytes();
                if max_bytes > 0 {
                    let opts = KvSsdSpillOptions {
                        max_bytes,
                        io_threads: t.io_threads.unwrap_or(4).clamp(1, 16),
                        use_direct_io: t
                            .direct_io
                            .unwrap_or(t.effective_access() == SpillAccessPath::DirectBlockIo),
                        max_inflight_writes: 16,
                        daily_tbw_budget_bytes: t.effective_tbw_budget_bytes(),
                        decode_kv_prefetch_enabled: false,
                        persist: None,
                    };
                    return Self::create_inner(dev, config, Some((dir, &opts)), None);
                }
            }
        }
        Self::create_inner(dev, config, None, Some((&eligible, reg)))
    }

    pub fn flush_ssd_spills(&mut self) -> Result<()> {
        if let Some(store) = &mut self.ssd_spill {
            store.flush_writes()?;
        }
        Ok(())
    }

    /// Persist all currently RAM-resident committed prefix blocks (and any associated recurrent
    /// checkpoints) to the configured persistent NVMe store and save the atomic manifest.
    ///
    /// Returns the number of blocks newly written to persistent storage.
    pub fn flush_kv_cache(&mut self, dev: &Device) -> Result<usize> {
        let Some(ref mut store) = self.ssd_spill else {
            return Ok(0);
        };
        if !store.can_accept_writes() {
            return Ok(0);
        }
        let keys_to_flush: Vec<(PrefixKey, u32, PrefixBlockMeta)> = self
            .prefix_map
            .iter()
            .filter_map(|(&key, &phys)| {
                let st = self.block_states.get(phys as usize)?;
                if !st.can_spill_to_storage() {
                    return None;
                }
                let meta = self
                    .prefix_meta
                    .get(&key)
                    .copied()
                    .unwrap_or(PrefixBlockMeta {
                        hits: 1,
                        eviction_class: EvictionClass::Normal,
                        parent_hash: None,
                    });
                Some((key, phys, meta))
            })
            .collect();

        let layouts = store.layouts().to_vec();
        let record_bytes = store.record_bytes();
        let mut persisted = 0usize;

        for (key, phys, meta) in keys_to_flush {
            let payload = {
                let (staging_buf, host_buf) = store.staging_and_host_mut();
                read_gpu_kv_block_bytes(
                    dev,
                    &self.k_layers,
                    &self.v_layers,
                    &self.indexer_k_layers,
                    &layouts,
                    phys,
                    staging_buf,
                    host_buf,
                    record_bytes,
                )?
            };
            match store.write_block_with_meta(
                key,
                payload,
                meta.hits,
                meta.eviction_class,
                meta.parent_hash,
                true,
            ) {
                Ok(true) => {
                    persisted += 1;
                    self.offload_stats.ssd_spills += 1;
                    self.offload_stats.ssd_bytes_written += record_bytes as u64;
                    self.radix_index.mark_ssd_state(key, true);
                }
                Ok(false) => {
                    self.offload_stats.tbw_suppressed_spills = store.tbw_suppressed_spills();
                }
                Err(e) => return Err(e),
            }
            if let Some(snap) = self.recurrent_checkpoints.get(&key)
                && store.is_persistent()
                && let Ok(blob) = serialize_recurrent_snapshot(dev, snap)
            {
                let _ = store.write_recurrent_ckpt(key, &blob)?;
            }
        }
        store.flush_writes()?;
        if store.is_persistent() {
            store.save_manifest()?;
        }
        Ok(persisted)
    }

    /// Force an atomic manifest write on the persistent KV store (no-op if non-persistent).
    pub fn save_kv_manifest(&mut self) -> Result<()> {
        if let Some(store) = &mut self.ssd_spill {
            store.save_manifest()?;
        }
        Ok(())
    }

    /// Return persistent KV cache statistics (returns `enabled: false` if persistence is off).
    pub fn persist_stats(&self) -> KvPersistStats {
        self.ssd_spill
            .as_ref()
            .map_or_else(KvPersistStats::default, KvSpillBackend::persist_stats)
    }

    /// Configure the analytical crossover model used by `attach_candidate_prefix_blocks`
    /// to decide whether loading a sealed SSD prefix beats recomputing it.
    pub fn set_prefix_cost_model(
        &mut self,
        active_params: f64,
        eff_flops_per_sec: f64,
        link_eff_bw_bytes_per_sec: f64,
    ) {
        self.prefix_cost_model = Some(PrefixCostModel {
            active_params,
            eff_flops_per_sec,
            link_eff_bw_bytes_per_sec,
        });
    }

    /// Current sleep/residency state of this KV pool.
    pub fn sleep_state(&self) -> SleepState {
        self.sleep_state
    }

    /// Release GPU KV buffers for hibernation (`Level1Hibernate`) or full eviction (`Level2Discard`),
    /// flushing dirty committed prefix blocks to the persistent store when enabled.
    pub fn release_pool_for_sleep(
        &mut self,
        dev: &Device,
        level: SleepLevel,
    ) -> Result<SleepReport> {
        let persisted_blocks = if self
            .ssd_spill
            .as_ref()
            .is_some_and(KvSpillBackend::is_persistent)
        {
            self.flush_kv_cache(dev)?
        } else {
            let _ = self.flush_ssd_spills();
            0
        };

        let freed_kv_blocks = self.used_blocks();
        let advised_cold_bytes = self
            .ssd_spill
            .as_ref()
            .map_or(0, KvSpillBackend::advise_host_buf_cold);

        for buf in &mut self.k_layers {
            *buf = dev.empty_u32(1);
        }
        for buf in &mut self.v_layers {
            *buf = dev.empty_u32(1);
        }
        for buf in &mut self.indexer_k_layers {
            *buf = dev.empty_u32(1);
        }
        if let Some(store) = &mut self.ssd_spill {
            store.release_staging_for_sleep(dev);
        }

        self.free_blocks.clear();
        self.ref_counts.clear();
        self.block_states.clear();
        self.block_generations.clear();
        self.retired_blocks.clear();
        self.prefix_map.clear();
        self.prefix_phys_to_hash.clear();
        self.prefix_meta.clear();
        self.prefix_lru_bg = LruIndex::default();
        self.prefix_lru_normal = LruIndex::default();
        self.prefix_lru_interactive = LruIndex::default();
        self.recurrent_checkpoints.clear();
        self.recurrent_lru = LruIndex::default();
        self.radix_index.clear_ram_keep_ssd();

        self.sleep_state = match level {
            SleepLevel::Level1Hibernate => SleepState::SleepingLevel1,
            SleepLevel::Level2Discard => SleepState::SleepingLevel2,
        };

        Ok(SleepReport {
            level: Some(level),
            freed_kv_blocks,
            persisted_blocks,
            advised_cold_bytes,
        })
    }

    /// Re-allocate GPU KV buffers after sleep and restore SSD-resident prefix index entries.
    pub fn rehydrate_pool_after_wake(&mut self, dev: &Device) -> Result<()> {
        if self.sleep_state == SleepState::Awake && !self.free_blocks.is_empty() {
            return Ok(());
        }
        let (layer_row_strides, k_layers, v_layers, indexer_k_layers, indexer_row_strides) =
            allocate_layer_buffers(dev, &self.config);
        self.layer_row_strides = layer_row_strides;
        self.k_layers = k_layers;
        self.v_layers = v_layers;
        self.indexer_k_layers = indexer_k_layers;
        self.indexer_row_strides = indexer_row_strides;
        self.free_blocks = (0..self.config.max_blocks as u32).rev().collect();
        self.ref_counts = vec![0usize; self.config.max_blocks];
        self.block_states = vec![KvState::Draft; self.config.max_blocks];
        self.block_generations = vec![1u32; self.config.max_blocks];
        self.retired_blocks.clear();
        if let Some(store) = &mut self.ssd_spill {
            store.rehydrate_staging(dev);
            let persisted = store.known_persisted_keys();
            rebuild_radix_from_persisted(&mut self.radix_index, &persisted);
        }
        self.sleep_state = SleepState::Awake;
        Ok(())
    }

    fn create_inner(
        dev: &Device,
        config: KvCacheConfig,
        spill: Option<(&Path, &KvSsdSpillOptions)>,
        tiered: Option<(&[&SpillTierConfig], &TierChannelRegistry)>,
    ) -> Result<Self> {
        let row_stride_u32 = config.row_stride_u32();
        let (layer_row_strides, k_layers, v_layers, indexer_k_layers, indexer_row_strides) =
            allocate_layer_buffers(dev, &config);

        let free_blocks = (0..config.max_blocks as u32).rev().collect();
        let ref_counts = vec![0usize; config.max_blocks];
        let block_states = vec![KvState::Draft; config.max_blocks];
        let block_generations = vec![1u32; config.max_blocks];
        let ssd_spill = match (spill, tiered) {
            (Some((dir, opts)), _) if opts.max_bytes > 0 => {
                Some(KvSpillBackend::SingleSsd(Box::new(KvSsdSpillStore::new(
                    dev,
                    &config,
                    &layer_row_strides,
                    &indexer_row_strides,
                    dir,
                    opts,
                )?)))
            }
            (_, Some((tiers, reg))) => KvTieredSpillStore::new(
                dev,
                &config,
                &layer_row_strides,
                &indexer_row_strides,
                tiers,
                reg,
            )?
            .map(|s| KvSpillBackend::Tiered(Box::new(s))),
            _ => None,
        };
        let mut radix_index = RadixPrefixIndex::new(config.block_size);
        if let Some(store) = &ssd_spill {
            let persisted = store.known_persisted_keys();
            rebuild_radix_from_persisted(&mut radix_index, &persisted);
        }
        let has_recurrent = config.layer_specs.iter().any(|s| s.is_recurrent);
        let max_recurrent_checkpoints = if has_recurrent { 4 } else { 0 };
        Ok(Self {
            config,
            row_stride_u32,
            layer_row_strides,
            k_layers,
            v_layers,
            indexer_k_layers,
            indexer_row_strides,
            free_blocks,
            ref_counts,
            block_states,
            block_generations,
            current_epoch: 0,
            retired_blocks: VecDeque::new(),
            prefix_map: HashMap::new(),
            prefix_phys_to_hash: HashMap::new(),
            prefix_meta: HashMap::new(),
            prefix_lru_bg: LruIndex::default(),
            prefix_lru_normal: LruIndex::default(),
            prefix_lru_interactive: LruIndex::default(),
            radix_index,
            recurrent_checkpoints: HashMap::new(),
            recurrent_lru: LruIndex::default(),
            max_recurrent_checkpoints,
            ssd_spill,
            prefix_cost_model: None,
            sleep_state: SleepState::Awake,
            saved_scratch_batch: None,
            offload_stats: KvOffloadStats::default(),
            compaction_stats: KvCompactionStats::default(),
        })
    }
}
