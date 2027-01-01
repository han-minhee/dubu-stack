use super::*;
impl PagedKvCache {
    pub fn offload_stats(&self) -> KvOffloadStats {
        let mut st = self.offload_stats.clone();
        st.retired_pending_blocks = self.retired_blocks.len();
        if let Some(store) = &self.ssd_spill {
            store.populate_stats(&mut st);
        }
        st
    }

    pub fn block_state(&self, phys: u32) -> Option<KvState> {
        self.block_states.get(phys as usize).copied()
    }

    pub fn block_generation(&self, phys: u32) -> Option<u32> {
        self.block_generations.get(phys as usize).copied()
    }

    /// Read-only contiguous prefix match against the compressed LoRA-scoped radix index.
    /// Does not mutate LRU ordering or allocate KV blocks.
    pub fn match_prefix_len(&self, tokens: &[u32], lora_scope: u64) -> PrefixMatchInfo {
        let bs = self.config.block_size.max(1);
        let full_blocks = tokens.len() / bs;
        if full_blocks == 0 {
            return PrefixMatchInfo::default();
        }
        let mut hashes = Vec::with_capacity(full_blocks);
        let mut h = 0xcbf2_9ce4_8422_2325u64;
        for b in 0..full_blocks {
            h = hash_block(h, &tokens[b * bs..(b + 1) * bs]);
            hashes.push(h);
        }
        self.radix_index.match_hashes(lora_scope, &hashes)
    }

    /// Mark blocks `[start_block..]` of `seq` as speculative drafts on `branch_id` so they
    /// are never opportunistically flushed to storage before being sealed/committed.
    pub fn mark_speculative_blocks(
        &mut self,
        seq: &SequenceKv,
        start_block: usize,
        branch_id: u32,
    ) {
        for &phys in seq.block_table.iter().skip(start_block) {
            let idx = phys as usize;
            if idx < self.block_states.len()
                && let Ok(next) =
                    self.block_states[idx].branch_speculative(self.current_epoch, branch_id)
            {
                self.block_states[idx] = next;
            }
        }
    }

    /// Retire `phys` behind a monotonic hardware [`FenceToken`], bumping its generation immediately
    /// so any delayed CQE for the old generation is dropped cleanly.
    pub fn retire_block_fenced(&mut self, phys: u32, last_use_fence: FenceToken) {
        let idx = phys as usize;
        if idx >= self.block_states.len() {
            return;
        }
        self.block_generations[idx] = self.block_generations[idx].wrapping_add(1);
        self.block_states[idx] = self.block_states[idx].invalidate();
        self.retired_blocks.push_back((phys, last_use_fence));
    }

    /// Sweep retired blocks whose `last_use_fence` has completed and return them to `free_blocks`.
    pub fn reclaim_retired_blocks(&mut self, hal: &dyn HalProgress) -> usize {
        let mut reclaimed = 0usize;
        let mut remaining = VecDeque::with_capacity(self.retired_blocks.len());
        while let Some((phys, fence)) = self.retired_blocks.pop_front() {
            if hal.completed_fence(fence.queue_id) >= fence.value {
                let idx = phys as usize;
                if idx < self.ref_counts.len() {
                    self.ref_counts[idx] = 0;
                    self.free_blocks.push(phys);
                    reclaimed += 1;
                }
            } else {
                remaining.push_back((phys, fence));
            }
        }
        self.retired_blocks = remaining;
        reclaimed
    }

    /// Transition `phys` into `Restoring` with a fresh generation token before async SSD read.
    pub fn begin_block_restore(
        &mut self,
        phys: u32,
        src: InstanceRef,
    ) -> std::result::Result<u32, KvTransitionError> {
        let idx = phys as usize;
        let next_gen = self.block_generations[idx].wrapping_add(1);
        let next_state = self.block_states[idx].begin_restore(next_gen, src)?;
        self.block_generations[idx] = next_gen;
        self.block_states[idx] = next_state;
        Ok(next_gen)
    }

    /// Complete an async SSD restore iff `cqe_gen` matches the block's target generation.
    /// Returns `false` and increments `stale_cqe_drops` when a stale completion arrives.
    pub fn handle_async_restore_completion(&mut self, phys: u32, cqe_gen: u32) -> bool {
        let idx = phys as usize;
        if idx >= self.block_states.len() {
            self.offload_stats.stale_cqe_drops += 1;
            return false;
        }
        match self.block_states[idx].complete_restore(cqe_gen, self.current_epoch) {
            Ok((next_state, true)) => {
                self.block_states[idx] = next_state;
                true
            }
            _ => {
                self.offload_stats.stale_cqe_drops += 1;
                false
            }
        }
    }

    /// Evaluate the analytical load-vs-recompute crossover (and daily NVMe TBW saturation)
    /// before reading a sealed prefix block back from SSD.
    pub fn should_load_prefix_from_ssd(
        &mut self,
        kv_bytes_per_token: f64,
        active_params: f64,
        eff_flops_per_sec: f64,
        link_eff_bw_bytes_per_sec: f64,
    ) -> bool {
        let tbw_saturated = self
            .ssd_spill
            .as_ref()
            .is_some_and(|s| s.is_tbw_saturated(s.record_bytes() as u64));
        match decide_prefix_kv(
            kv_bytes_per_token,
            active_params,
            eff_flops_per_sec,
            link_eff_bw_bytes_per_sec,
            tbw_saturated,
        ) {
            PrefixKvDecision::Load => true,
            PrefixKvDecision::Recompute => {
                self.offload_stats.recompute_skips += 1;
                false
            }
        }
    }

    /// Forward a 1 Hz Linux cgroup v2 memory accounting sample to the spill store controller.
    pub fn observe_cgroup_sample(
        &mut self,
        sample: dubu_core::ledger::CgroupMemorySample,
    ) -> Option<dubu_core::ledger::DualPathRoutingAdvice> {
        self.ssd_spill
            .as_mut()
            .map(|store| store.observe_cgroup_sample(sample))
    }

    pub fn compaction_stats(&self) -> KvCompactionStats {
        self.compaction_stats.clone()
    }

    fn lru_for_class_mut(&mut self, class: EvictionClass) -> &mut LruIndex<PrefixKey> {
        match class {
            EvictionClass::Background => &mut self.prefix_lru_bg,
            EvictionClass::Normal => &mut self.prefix_lru_normal,
            EvictionClass::Interactive => &mut self.prefix_lru_interactive,
        }
    }

    pub(super) fn remove_from_all_lrus(&mut self, key: PrefixKey) {
        self.prefix_lru_bg.remove(key);
        self.prefix_lru_normal.remove(key);
        self.prefix_lru_interactive.remove(key);
    }

    pub(super) fn touch_prefix_key(&mut self, key: PrefixKey, class: EvictionClass) {
        let (effective_class, promoted) = {
            let meta = self.prefix_meta.entry(key).or_insert(PrefixBlockMeta {
                hits: 0,
                eviction_class: class,
                parent_hash: None,
            });
            if class > meta.eviction_class {
                meta.eviction_class = class;
                (class, true)
            } else {
                (meta.eviction_class, false)
            }
        };
        if promoted {
            self.remove_from_all_lrus(key);
        }
        self.lru_for_class_mut(effective_class).touch(key);
    }

    fn pop_evictable_key(&mut self) -> Option<(PrefixKey, EvictionClass)> {
        let ref_counts = &self.ref_counts;
        let prefix_map = &self.prefix_map;
        let pred = |k: &PrefixKey| {
            prefix_map
                .get(k)
                .is_some_and(|&phys| ref_counts[phys as usize] == 1)
        };
        if let Some(k) = self.prefix_lru_bg.pop_oldest_matching(|k| pred(&k)) {
            self.offload_stats.priority_evictions_background += 1;
            return Some((k, EvictionClass::Background));
        }
        if let Some(k) = self.prefix_lru_normal.pop_oldest_matching(|k| pred(&k)) {
            self.offload_stats.priority_evictions_normal += 1;
            return Some((k, EvictionClass::Normal));
        }
        if let Some(k) = self
            .prefix_lru_interactive
            .pop_oldest_matching(|k| pred(&k))
        {
            self.offload_stats.priority_evictions_interactive += 1;
            return Some((k, EvictionClass::Interactive));
        }
        None
    }

    fn evict_one_prefix_block(&mut self, dev: &Device) -> Result<Option<u32>> {
        let Some((key, _evicted_class)) = self.pop_evictable_key() else {
            return Ok(None);
        };
        let phys = self.prefix_map.remove(&key).expect("matched in prefix_map");
        self.prefix_phys_to_hash.remove(&phys);
        let meta = self.prefix_meta.remove(&key).unwrap_or(PrefixBlockMeta {
            hits: 1,
            eviction_class: EvictionClass::Normal,
            parent_hash: None,
        });
        let can_spill = self.block_states[phys as usize].can_spill_to_storage();
        self.offload_stats.prefix_evictions += 1;
        if self.ssd_spill.is_none() {
            self.recurrent_checkpoints.remove(&key);
            self.recurrent_lru.remove(key);
            self.radix_index.remove_key(key);
        } else {
            self.radix_index.mark_ram_state(key, false);
        }

        let mut spilled_ok = false;
        let d2h_fence = dev.hal_progress().advance_submitted(TRANSFER_D2H_QUEUE);
        if can_spill
            && let Some(store) = &mut self.ssd_spill
            && store.can_accept_writes()
        {
            let record_bytes = store.record_bytes();
            if store.is_tbw_saturated(record_bytes as u64) {
                store.record_tbw_suppressed();
                self.offload_stats.tbw_suppressed_spills = store.tbw_suppressed_spills();
                self.retire_block_fenced(phys, d2h_fence);
                dev.hal_progress().mark_completed(d2h_fence);
                let _ = self.reclaim_retired_blocks(dev.hal_progress().as_ref());
                return Ok(self.free_blocks.pop());
            }
            let payload_res = {
                let layouts = store.layouts().to_vec();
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
                )
            };
            let payload = match payload_res {
                Ok(p) => p,
                Err(e) => {
                    self.retire_block_fenced(phys, d2h_fence);
                    dev.hal_progress().mark_completed(d2h_fence);
                    let _ = self.reclaim_retired_blocks(dev.hal_progress().as_ref());
                    return Err(e);
                }
            };
            match store.write_block_with_meta(
                key,
                payload,
                meta.hits,
                meta.eviction_class,
                meta.parent_hash,
                false,
            ) {
                Ok(true) => {
                    spilled_ok = true;
                    self.offload_stats.ssd_spills += 1;
                    self.offload_stats.ssd_bytes_written += record_bytes as u64;
                    self.radix_index.mark_ssd_state(key, true);
                }
                Ok(false) => {
                    self.offload_stats.tbw_suppressed_spills = store.tbw_suppressed_spills();
                    if store.contains_key(key) {
                        self.radix_index.mark_ssd_state(key, true);
                    } else {
                        self.radix_index.remove_key(key);
                    }
                }
                Err(err) => {
                    self.retire_block_fenced(phys, d2h_fence);
                    dev.hal_progress().mark_completed(d2h_fence);
                    let _ = self.reclaim_retired_blocks(dev.hal_progress().as_ref());
                    return Err(err);
                }
            }
            if spilled_ok
                && store.is_persistent()
                && let Some(snap) = self.recurrent_checkpoints.get(&key)
                && let Ok(blob) = serialize_recurrent_snapshot(dev, snap)
            {
                let _ = store.write_recurrent_ckpt(key, &blob);
            }
        }
        // Retire through the fence-safe queue; the synchronous D2H copy above has already completed.
        self.retire_block_fenced(phys, d2h_fence);
        dev.hal_progress().mark_completed(d2h_fence);
        let _ = self.reclaim_retired_blocks(dev.hal_progress().as_ref());
        Ok(self.free_blocks.pop())
    }

    pub(in crate::kv) fn alloc_block(&mut self, dev: &Device) -> Result<u32> {
        let _ = self.reclaim_retired_blocks(dev.hal_progress().as_ref());
        if let Some(blk) = self.free_blocks.pop() {
            self.block_states[blk as usize] = KvState::Draft;
            return Ok(blk);
        }
        if let Some(blk) = self.evict_one_prefix_block(dev)? {
            self.block_states[blk as usize] = KvState::Draft;
            return Ok(blk);
        }
        Err(KvError::OutOfBlocks {
            requested: 1,
            free: 0,
        })
    }

    pub fn free_block_count(&self) -> usize {
        self.free_blocks.len()
    }

    pub fn max_blocks(&self) -> usize {
        self.config.max_blocks
    }

    pub fn evictable_prefix_block_count(&self) -> usize {
        self.prefix_map
            .values()
            .filter(|&&phys| self.ref_counts[phys as usize] == 1)
            .count()
    }

    pub fn available_block_count(&self) -> usize {
        self.free_blocks.len() + self.evictable_prefix_block_count()
    }
}
