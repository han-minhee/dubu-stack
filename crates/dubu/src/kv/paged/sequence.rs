use super::*;
impl PagedKvCache {
    pub fn new_sequence(&self, dev: &Device) -> SequenceKv {
        let gpu_table = dev.empty_u32(self.config.max_blocks.max(1));
        SequenceKv {
            block_table: Vec::new(),
            gpu_table,
            seq_len: 0,
            prefix_hashes: Vec::new(),
            token_history: Vec::new(),
            conv_states: HashMap::new(),
            ssm_states: HashMap::new(),
            indexer_k_raw: HashMap::new(),
            indexer_k_pool: HashMap::new(),
            indexer_k_pooled_blocks: HashMap::new(),
            comp_kv_cache: HashMap::new(),
            comp_ik_cache: HashMap::new(),
            comp_staging_kv: HashMap::new(),
            comp_staging_ik: HashMap::new(),
            comp_staging_gates: HashMap::new(),
            comp_blocks_done: HashMap::new(),
            shared_sparse_sel: HashMap::new(),
            sparse_sel_pool: HashMap::new(),
            qsa_scores: None,
            qsa_sel_pos: None,
            qsa_sel_cnt: None,
            gpu_graphs: HashMap::new(),
            stale_gpu_graphs: HashMap::new(),
            gpu_graph_warmed: std::collections::HashSet::new(),
            gpu_graph_meta: HashMap::new(),
            gpu_graph_disabled: false,
            gpu_graph_gen: 0,
        }
    }

    /// Match full prefix blocks against cached blocks (radix/hash prefix reuse) and
    /// allocate blocks needed up to `target_len`. Returns the number of prefix tokens reused.
    pub fn prepare_for_tokens(
        &mut self,
        dev: &Device,
        seq: &mut SequenceKv,
        all_tokens: &[u32],
    ) -> Result<usize> {
        self.prepare_for_tokens_scoped(dev, seq, all_tokens, 0, EvictionClass::Normal, false)
    }

    /// Variant permitting KV prefix matching on recurrent (DeltaNet / Qwen4) models when the caller
    /// separately snapshots and restores recurrent conv/SSM/indexer state for matched prefixes.
    pub fn prepare_for_tokens_with_recurrent(
        &mut self,
        dev: &Device,
        seq: &mut SequenceKv,
        all_tokens: &[u32],
    ) -> Result<usize> {
        self.prepare_for_tokens_scoped(dev, seq, all_tokens, 0, EvictionClass::Normal, true)
    }

    /// LoRA-scoped, priority-aware prefix reuse and block allocation.
    pub fn prepare_for_tokens_scoped(
        &mut self,
        dev: &Device,
        seq: &mut SequenceKv,
        all_tokens: &[u32],
        lora_scope: u64,
        class: EvictionClass,
        allow_recurrent: bool,
    ) -> Result<usize> {
        self.offload_stats.prefix_lookup_tokens = self
            .offload_stats
            .prefix_lookup_tokens
            .saturating_add(all_tokens.len() as u64);
        let bs = self.config.block_size;
        let mut reused_tokens = 0usize;

        let has_recurrent = self.config.layer_specs.iter().any(|s| s.is_recurrent);
        if seq.seq_len == 0
            && all_tokens.len() > bs
            && (allow_recurrent || !has_recurrent || self.max_recurrent_checkpoints > 0)
        {
            let full_blocks = (all_tokens.len() - 1) / bs;
            let mut candidate_hashes = Vec::with_capacity(full_blocks);
            let mut h = 0xcbf2_9ce4_8422_2325u64;
            for b in 0..full_blocks {
                let chunk = &all_tokens[b * bs..(b + 1) * bs];
                h = hash_block(h, chunk);
                let key = (lora_scope, h);
                let in_ram = self.prefix_map.contains_key(&key);
                let in_ssd = self.ssd_spill.as_ref().is_some_and(|s| s.contains_key(key));
                if in_ram || in_ssd {
                    candidate_hashes.push(h);
                } else {
                    break;
                }
            }
            reused_tokens = self.attach_candidate_prefix_blocks(
                dev,
                seq,
                candidate_hashes,
                lora_scope,
                class,
                allow_recurrent,
                has_recurrent,
            )?;
            seq.token_history = all_tokens[..reused_tokens].to_vec();
        }

        if let Err(err) = self.ensure_capacity(dev, seq, all_tokens.len()) {
            self.rollback(seq, 0);
            return Err(err);
        }
        self.offload_stats.prefix_reused_tokens = self
            .offload_stats
            .prefix_reused_tokens
            .saturating_add(reused_tokens as u64);
        Ok(reused_tokens)
    }

    /// Attach already-computed prefix block hashes (used by TP/distributed worker ranks receiving
    /// `WorkerCommand::MatchPrefix` from rank 0).
    pub fn prepare_for_prefix_hashes(
        &mut self,
        dev: &Device,
        seq: &mut SequenceKv,
        hashes: &[u64],
    ) -> Result<usize> {
        if seq.seq_len != 0 || hashes.is_empty() {
            return Ok(0);
        }
        let has_recurrent = self.config.layer_specs.iter().any(|s| s.is_recurrent);
        let reused_tokens = self.attach_candidate_prefix_blocks(
            dev,
            seq,
            hashes.to_vec(),
            0,
            EvictionClass::Normal,
            false,
            has_recurrent,
        )?;
        seq.token_history.resize(reused_tokens, 0);
        Ok(reused_tokens)
    }

    #[allow(clippy::too_many_arguments)]
    pub(super) fn attach_candidate_prefix_blocks(
        &mut self,
        dev: &Device,
        seq: &mut SequenceKv,
        mut candidate_hashes: Vec<u64>,
        lora_scope: u64,
        class: EvictionClass,
        allow_recurrent: bool,
        has_recurrent: bool,
    ) -> Result<usize> {
        let old_len = seq.block_table.len();
        let bs = self.config.block_size;
        let use_internal_ckpt = has_recurrent && !allow_recurrent;
        if use_internal_ckpt {
            while let Some(&last_h) = candidate_hashes.last() {
                let key = (lora_scope, last_h);
                let in_ram_ckpt = self.recurrent_checkpoints.contains_key(&key);
                let on_disk_ckpt = self
                    .ssd_spill
                    .as_ref()
                    .is_some_and(|s| s.is_persistent() && s.has_recurrent_ckpt(key));
                if in_ram_ckpt || on_disk_ckpt {
                    break;
                }
                candidate_hashes.pop();
            }
        }

        let target_ckpt_key = if use_internal_ckpt {
            candidate_hashes.last().copied().map(|h| (lora_scope, h))
        } else {
            None
        };

        let ram_candidate_phys: HashSet<u32> = candidate_hashes
            .iter()
            .filter_map(|&h| self.prefix_map.get(&(lora_scope, h)).copied())
            .collect();
        let evictable = self
            .prefix_map
            .values()
            .filter(|&&phys| {
                self.ref_counts[phys as usize] == 1 && !ram_candidate_phys.contains(&phys)
            })
            .count();
        let max_ssd_restore = self.free_blocks.len() + evictable;

        let mut ssd_keys_to_restore: Vec<PrefixKey> = Vec::new();
        let mut seen_ssd: HashSet<PrefixKey> = HashSet::new();
        for &h in &candidate_hashes {
            let key = (lora_scope, h);
            if self.prefix_map.contains_key(&key) || seen_ssd.contains(&key) {
                continue;
            }
            if self.ssd_spill.as_ref().is_some_and(|s| s.contains_key(key)) {
                if ssd_keys_to_restore.len() >= max_ssd_restore {
                    break;
                }
                seen_ssd.insert(key);
                ssd_keys_to_restore.push(key);
            }
        }

        if !ssd_keys_to_restore.is_empty()
            && let Some(cm) = self.prefix_cost_model
        {
            let kv_bytes_per_tok = self
                .ssd_spill
                .as_ref()
                .map_or(0.0, |s| s.record_bytes() as f64 / bs.max(1) as f64);
            if !self.should_load_prefix_from_ssd(
                kv_bytes_per_tok,
                cm.active_params,
                cm.eff_flops_per_sec,
                cm.link_eff_bw_bytes_per_sec,
            ) {
                ssd_keys_to_restore.clear();
            }
        }

        let (restored_payloads, ssd_layouts, ssd_record_bytes) = if !ssd_keys_to_restore.is_empty()
            && let Some(store) = &mut self.ssd_spill
        {
            store.restore_hashes(&ssd_keys_to_restore, &mut self.offload_stats)?
        } else {
            (HashMap::new(), Vec::new(), 0usize)
        };

        // Drop any requested keys from radix SSD view if restore failed (e.g., CRC mismatch).
        for &k in &ssd_keys_to_restore {
            if !restored_payloads.contains_key(&k) {
                self.radix_index.mark_ssd_state(k, false);
            }
        }

        let expected_reused = candidate_hashes.len() * bs;
        let mut reused_tokens = 0usize;
        let mut restored_uploads: Vec<(u32, Arc<Vec<u8>>)> = Vec::new();
        let mut prev_h: Option<u64> = None;
        for h in candidate_hashes {
            let key = (lora_scope, h);
            if let Some(&phys) = self.prefix_map.get(&key) {
                self.ref_counts[phys as usize] += 1;
                if let Some(meta) = self.prefix_meta.get_mut(&key) {
                    meta.hits = meta.hits.saturating_add(1);
                }
                self.touch_prefix_key(key, class);
                seq.block_table.push(phys);
                seq.prefix_hashes.push(h);
                reused_tokens += bs;
                prev_h = Some(h);
            } else if let Some(payload) = restored_payloads.get(&key).cloned() {
                let Ok(phys) = self.alloc_block(dev) else {
                    break;
                };
                restored_uploads.push((phys, payload));
                // Pinned once by `prefix_map` and once by `seq`.
                self.ref_counts[phys as usize] = 2;
                self.block_states[phys as usize] = KvState::Committed {
                    epoch: self.current_epoch,
                };
                self.prefix_map.insert(key, phys);
                self.prefix_phys_to_hash.insert(phys, key);
                self.prefix_meta.insert(
                    key,
                    PrefixBlockMeta {
                        hits: self.radix_index.hits(key).saturating_add(1).max(1),
                        eviction_class: class,
                        parent_hash: prev_h,
                    },
                );
                self.touch_prefix_key(key, class);
                seq.block_table.push(phys);
                seq.prefix_hashes.push(h);
                reused_tokens += bs;
                prev_h = Some(h);
            } else {
                break;
            }
        }

        if !seq.prefix_hashes.is_empty() {
            let keep_ssd = self
                .ssd_spill
                .as_ref()
                .is_some_and(KvSpillBackend::is_persistent);
            self.radix_index.insert_chain(
                lora_scope,
                &seq.prefix_hashes,
                true,
                keep_ssd,
                class,
                true,
            );
        }

        if !restored_uploads.is_empty() && ssd_record_bytes > 0 {
            let record_words = ssd_record_bytes / 4;
            let mut combined = Vec::with_capacity(restored_uploads.len() * ssd_record_bytes);
            for (_, payload) in &restored_uploads {
                combined.extend_from_slice(&payload[..ssd_record_bytes]);
            }
            let upload = dev.create_u32_from_bytes(&combined);
            for (blk_idx, &(phys, _)) in restored_uploads.iter().enumerate() {
                let mut src_off = blk_idx * record_words;
                for layout in &ssd_layouts {
                    let l = layout.layer_idx;
                    let k_off = (phys as usize) * layout.k_words;
                    sampling::copy_u32_range(
                        dev,
                        &upload,
                        &self.k_layers[l],
                        src_off,
                        k_off,
                        layout.k_words,
                    );
                    src_off += layout.k_words;
                    if layout.has_v {
                        let v_off = (phys as usize) * layout.v_words;
                        sampling::copy_u32_range(
                            dev,
                            &upload,
                            &self.v_layers[l],
                            src_off,
                            v_off,
                            layout.v_words,
                        );
                        src_off += layout.v_words;
                    }
                    if layout.ik_words > 0 {
                        let ik_off = (phys as usize) * layout.ik_words;
                        sampling::copy_u32_range(
                            dev,
                            &upload,
                            &self.indexer_k_layers[l],
                            src_off,
                            ik_off,
                            layout.ik_words,
                        );
                        src_off += layout.ik_words;
                    }
                }
            }
            let restored_cnt = restored_uploads.len() as u64;
            self.offload_stats.ssd_restores += restored_cnt;
            self.offload_stats.ssd_bytes_read += restored_cnt * (ssd_record_bytes as u64);
            self.offload_stats.ssd_batch_restores += 1;
        }

        if reused_tokens > 0
            && let Some(ckpt_key) = target_ckpt_key
            && seq.prefix_hashes.last().copied() == Some(ckpt_key.1)
            && reused_tokens == expected_reused
        {
            if !self.recurrent_checkpoints.contains_key(&ckpt_key)
                && let Some(store) = &mut self.ssd_spill
                && let Some(blob) = store.read_recurrent_ckpt(ckpt_key)
                && let Some(snap) = deserialize_recurrent_snapshot(dev, &blob)
            {
                self.recurrent_checkpoints.insert(ckpt_key, snap);
                self.recurrent_lru.touch(ckpt_key);
            }
            if let Some(ckpt) = self.recurrent_checkpoints.get(&ckpt_key) {
                seq.restore_recurrent_states(dev, ckpt);
                self.recurrent_lru.touch(ckpt_key);
            } else {
                self.rollback(seq, 0);
                reused_tokens = 0;
            }
        } else if has_recurrent
            && let Some(ckpt_key) = target_ckpt_key
            && seq.prefix_hashes.last().copied() != Some(ckpt_key.1)
        {
            self.rollback(seq, 0);
            reused_tokens = 0;
        }
        Self::sync_gpu_table_range(dev, seq, old_len);
        seq.seq_len = reused_tokens;
        Ok(reused_tokens)
    }

    pub(in crate::kv) fn sync_gpu_table_range(
        dev: &Device,
        seq: &mut SequenceKv,
        start_idx: usize,
    ) {
        let total = seq.block_table.len();
        if start_idx >= total {
            return;
        }
        let count = total - start_idx;
        if seq.gpu_table.len >= total {
            if count == 1 {
                sampling::write_u32_at(dev, &seq.gpu_table, start_idx, seq.block_table[start_idx]);
            } else {
                let patch = dev.create_u32(&seq.block_table[start_idx..total]);
                sampling::copy_u32_range(dev, &patch, &seq.gpu_table, 0, start_idx, count);
            }
        } else {
            let cap = total.max(256).next_power_of_two();
            let mut padded = Vec::with_capacity(cap);
            padded.extend_from_slice(&seq.block_table);
            padded.resize(cap, 0u32);
            seq.gpu_table = dev.create_u32(&padded);
            seq.clear_gpu_graphs();
        }
    }

    pub fn ensure_capacity(
        &mut self,
        dev: &Device,
        seq: &mut SequenceKv,
        needed_tokens: usize,
    ) -> Result<()> {
        // Copy-on-Write if the caller is appending into a partial tail block shared by another ref.
        let bs = self.config.block_size;
        if needed_tokens > seq.seq_len && !seq.seq_len.is_multiple_of(bs) {
            let tail_idx = seq.seq_len / bs;
            if tail_idx < seq.block_table.len() {
                let phys = seq.block_table[tail_idx];
                if self.ref_counts[phys as usize] > 1 {
                    let new_phys = self.alloc_block(dev)?;
                    let max_bw = self
                        .config
                        .layer_specs
                        .iter()
                        .enumerate()
                        .filter(|(_, s)| !s.is_recurrent && s.shared_source.is_none())
                        .map(|(l, _)| self.config.layer_block_words(l))
                        .max()
                        .unwrap_or(0);
                    let tmp = if max_bw > 0 {
                        Some(dev.empty_u32(max_bw))
                    } else {
                        None
                    };
                    for (l, spec) in self.config.layer_specs.iter().enumerate() {
                        if spec.is_recurrent || spec.shared_source.is_some() {
                            continue;
                        }
                        let bw = self.config.layer_block_words(l);
                        let src_off = (phys as usize) * bw;
                        let dst_off = (new_phys as usize) * bw;
                        if let Some(ref tmp_buf) = tmp
                            && bw > 0
                        {
                            sampling::copy_u32_range(
                                dev,
                                &self.k_layers[l],
                                tmp_buf,
                                src_off,
                                0,
                                bw,
                            );
                            sampling::copy_u32_range(
                                dev,
                                tmp_buf,
                                &self.k_layers[l],
                                0,
                                dst_off,
                                bw,
                            );
                            if !spec.kv_tied_k_v {
                                let v_bw = self.config.layer_v_block_words(l);
                                let v_src = (phys as usize) * v_bw;
                                let v_dst = (new_phys as usize) * v_bw;
                                sampling::copy_u32_range(
                                    dev,
                                    &self.v_layers[l],
                                    tmp_buf,
                                    v_src,
                                    0,
                                    v_bw,
                                );
                                sampling::copy_u32_range(
                                    dev,
                                    tmp_buf,
                                    &self.v_layers[l],
                                    0,
                                    v_dst,
                                    v_bw,
                                );
                            }
                        }
                        let ik_stride = self.config.indexer_row_stride_u32(l);
                        if ik_stride > 0 {
                            let ik_words = bs * ik_stride;
                            let ik_tmp = dev.empty_u32(ik_words);
                            sampling::copy_u32_range(
                                dev,
                                &self.indexer_k_layers[l],
                                &ik_tmp,
                                (phys as usize) * ik_words,
                                0,
                                ik_words,
                            );
                            sampling::copy_u32_range(
                                dev,
                                &ik_tmp,
                                &self.indexer_k_layers[l],
                                0,
                                (new_phys as usize) * ik_words,
                                ik_words,
                            );
                        }
                    }
                    self.ref_counts[phys as usize] -= 1;
                    self.ref_counts[new_phys as usize] = 1;
                    seq.block_table[tail_idx] = new_phys;
                    Self::sync_gpu_table_range(dev, seq, tail_idx);
                }
            }
        }

        let needed_blocks = needed_tokens.div_ceil(bs);
        let old_len = seq.block_table.len();
        if needed_blocks > old_len {
            let add = needed_blocks - old_len;
            let mut allocated = Vec::with_capacity(add);
            for _ in 0..add {
                match self.alloc_block(dev) {
                    Ok(blk) => {
                        self.ref_counts[blk as usize] = 1;
                        allocated.push(blk);
                    }
                    Err(err) => {
                        for blk in allocated {
                            self.ref_counts[blk as usize] = 0;
                            self.free_blocks.push(blk);
                        }
                        return match err {
                            KvError::SpillIo(_) => Err(err),
                            _ => Err(KvError::OutOfBlocks {
                                requested: add,
                                free: self.free_blocks.len(),
                            }),
                        };
                    }
                }
            }
            seq.block_table.extend_from_slice(&allocated);
            Self::sync_gpu_table_range(dev, seq, old_len);
        }
        Ok(())
    }

    /// Record completed full prefix blocks for cross-request prefix reuse (base model, `Normal`).
    pub fn commit_prefix_blocks(&mut self, seq: &mut SequenceKv, tokens: &[u32]) {
        self.commit_prefix_blocks_scoped(seq, tokens, 0, EvictionClass::Normal);
    }

    /// Record completed full prefix blocks scoped to `lora_scope` with eviction protection `class`.
    pub fn commit_prefix_blocks_scoped(
        &mut self,
        seq: &mut SequenceKv,
        tokens: &[u32],
        lora_scope: u64,
        class: EvictionClass,
    ) {
        let bs = self.config.block_size;
        let full_blocks = tokens.len() / bs;
        let mut h = *seq
            .prefix_hashes
            .last()
            .unwrap_or(&0xcbf2_9ce4_8422_2325u64);
        let mut prev_h = seq.prefix_hashes.last().copied();
        for b in seq.prefix_hashes.len()..full_blocks {
            if b >= seq.block_table.len() {
                break;
            }
            h = hash_block(h, &tokens[b * bs..(b + 1) * bs]);
            let key = (lora_scope, h);
            let phys = seq.block_table[b];
            if !self.prefix_map.contains_key(&key) && !self.prefix_phys_to_hash.contains_key(&phys)
            {
                self.current_epoch = self.current_epoch.wrapping_add(1);
                self.ref_counts[phys as usize] += 1;
                self.block_states[phys as usize] = KvState::Committed {
                    epoch: self.current_epoch,
                };
                self.prefix_map.insert(key, phys);
                self.prefix_phys_to_hash.insert(phys, key);
                self.prefix_meta.insert(
                    key,
                    PrefixBlockMeta {
                        hits: 1,
                        eviction_class: class,
                        parent_hash: prev_h,
                    },
                );
            } else if let Some(meta) = self.prefix_meta.get_mut(&key) {
                meta.hits = meta.hits.saturating_add(1);
                if meta.parent_hash.is_none() {
                    meta.parent_hash = prev_h;
                }
            }
            self.touch_prefix_key(key, class);
            seq.prefix_hashes.push(h);
            prev_h = Some(h);
        }
        if !seq.prefix_hashes.is_empty() {
            self.radix_index.insert_chain(
                lora_scope,
                &seq.prefix_hashes,
                true,
                false,
                class,
                false,
            );
        }
    }

    /// Pin full KV blocks up to `tokens` and snapshot GPU recurrent states (`ssm_states` + `conv_states`)
    /// at the final block boundary (`tokens.len() % block_size == 0`) for hybrid GDN/SSM prefix reuse.
    pub fn save_recurrent_checkpoint(
        &mut self,
        dev: &Device,
        seq: &mut SequenceKv,
        tokens: &[u32],
    ) {
        self.save_recurrent_checkpoint_scoped(dev, seq, tokens, 0, EvictionClass::Normal);
    }

    /// LoRA-scoped, priority-aware recurrent checkpoint save.
    pub fn save_recurrent_checkpoint_scoped(
        &mut self,
        dev: &Device,
        seq: &mut SequenceKv,
        tokens: &[u32],
        lora_scope: u64,
        class: EvictionClass,
    ) {
        if self.max_recurrent_checkpoints == 0
            || tokens.is_empty()
            || !tokens.len().is_multiple_of(self.config.block_size)
        {
            return;
        }
        self.commit_prefix_blocks_scoped(seq, tokens, lora_scope, class);
        let target_blocks = tokens.len() / self.config.block_size;
        let Some(&last_h) = seq.prefix_hashes.get(target_blocks - 1) else {
            return;
        };
        let key = (lora_scope, last_h);
        if self.recurrent_checkpoints.contains_key(&key) {
            self.recurrent_lru.touch(key);
            return;
        }
        let mut snap = if self.recurrent_lru.len() >= self.max_recurrent_checkpoints
            && let Some(evict_key) = self.recurrent_lru.pop_oldest_matching(|_| true)
        {
            self.recurrent_checkpoints
                .remove(&evict_key)
                .unwrap_or_default()
        } else {
            RecurrentStateSnapshot::default()
        };
        seq.snapshot_recurrent_states(dev, &mut snap);
        self.recurrent_checkpoints.insert(key, snap);
        self.recurrent_lru.touch(key);
    }

    /// Rollback sequence length to `checkpoint_len` (for speculative decoding draft rejection).
    pub fn rollback(&mut self, seq: &mut SequenceKv, checkpoint_len: usize) {
        let keep_blocks = checkpoint_len.div_ceil(self.config.block_size);
        let full_prefix_blocks = checkpoint_len / self.config.block_size;
        if checkpoint_len >= seq.seq_len && seq.block_table.len() <= keep_blocks {
            seq.prefix_hashes.truncate(full_prefix_blocks);
            return;
        }
        if checkpoint_len < seq.seq_len {
            seq.seq_len = checkpoint_len;
            seq.token_history.truncate(checkpoint_len);
            seq.indexer_k_pooled_blocks.clear();
        }
        self.truncate_blocks(seq, keep_blocks);
        seq.prefix_hashes.truncate(full_prefix_blocks);
        // Unpin partial tail block from prefix_map if solely owned by prefix_map + this sequence.
        if !checkpoint_len.is_multiple_of(self.config.block_size) && keep_blocks > 0 {
            let tail_phys = seq.block_table[keep_blocks - 1];
            if self.ref_counts[tail_phys as usize] == 2
                && let Some(key) = self.prefix_phys_to_hash.remove(&tail_phys)
            {
                self.prefix_map.remove(&key);
                self.prefix_meta.remove(&key);
                self.remove_from_all_lrus(key);
                self.radix_index.mark_ram_state(key, false);
                self.ref_counts[tail_phys as usize] = 1;
            }
        }
    }

    fn truncate_blocks(&mut self, seq: &mut SequenceKv, keep_blocks: usize) {
        while seq.block_table.len() > keep_blocks {
            if let Some(blk) = seq.block_table.pop() {
                let rc = &mut self.ref_counts[blk as usize];
                if *rc > 0 {
                    *rc -= 1;
                }
                if *rc == 0 {
                    self.block_generations[blk as usize] =
                        self.block_generations[blk as usize].wrapping_add(1);
                    self.block_states[blk as usize] = self.block_states[blk as usize].invalidate();
                    self.free_blocks.push(blk);
                }
            }
        }
        seq.prefix_hashes.truncate(keep_blocks);
    }

    /// Release all blocks owned by a finished sequence.
    pub fn free_sequence(&mut self, seq: &mut SequenceKv) {
        seq.seq_len = 0;
        seq.token_history.clear();
        seq.indexer_k_pooled_blocks.clear();
        self.truncate_blocks(seq, 0);
        seq.clear_recurrent_states();
    }

    /// Number of currently allocated KV blocks across active sequences and prefix cache.
    pub fn used_blocks(&self) -> usize {
        self.config
            .max_blocks
            .saturating_sub(self.free_blocks.len())
    }
}
