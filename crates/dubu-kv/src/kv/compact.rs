use std::collections::HashSet;

use dubu_kernels::kernels::{Device, GpuBuffer, sampling};
use half::f16;
use serde::{Deserialize, Serialize};

use crate::kv::{KvDType, KvError, PagedKvCache, Result, SequenceKv};

/// Policy controlling inference-time KV-cache eviction and attention-matching compaction.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub enum KvCompactionPolicy {
    /// Keep leading attention sinks and trailing sliding-window tokens, evicting middle tokens.
    SinkSliding {
        sink_tokens: usize,
        recent_tokens: usize,
    },
    /// Keep sinks + recent window + highest-importance middle tokens, merging evicted values
    /// into their nearest retained key match and re-applying relative RoPE positions.
    AttentionMatching {
        sink_tokens: usize,
        recent_tokens: usize,
        budget_tokens: usize,
    },
}

/// Relative RoPE shift parameters used when compacted middle tokens change sequence position.
#[derive(Debug, Clone, Copy)]
pub struct KvRopeShiftSpec {
    pub rot_dim: usize,
    pub rope_offset: usize,
    pub theta: f32,
    pub neox: bool,
}

/// Outcome of a single `PagedKvCache::compact_sequence` pass.
#[derive(Debug, Clone, Default, Serialize, Deserialize)]
pub struct KvCompactionReport {
    pub tokens_before: usize,
    pub tokens_after: usize,
    pub tokens_evicted: usize,
    pub tokens_merged: usize,
    pub blocks_freed: usize,
    pub zero_copy_block_shift: bool,
}

/// Cumulative KV-cache compaction telemetry across a `PagedKvCache` instance.
#[derive(Debug, Clone, Default, Serialize, Deserialize)]
pub struct KvCompactionStats {
    pub compactions: u64,
    pub total_tokens_evicted: u64,
    pub total_tokens_merged: u64,
    pub total_blocks_freed: u64,
}

struct StagedLayerTail {
    layer_idx: usize,
    k_blocks: Vec<u32>,
    v_blocks: Option<Vec<u32>>,
    ik_blocks: Option<Vec<u32>>,
}

impl PagedKvCache {
    /// Compact an active sequence's KV cache in place (copy-on-write for any shared prefix blocks).
    pub fn compact_sequence(
        &mut self,
        dev: &Device,
        seq: &mut SequenceKv,
        policy: KvCompactionPolicy,
        rope_shift: Option<KvRopeShiftSpec>,
        importance_scores: Option<&[f32]>,
    ) -> Result<KvCompactionReport> {
        let tokens_before = seq.seq_len;
        let (raw_sink, raw_recent, raw_target) = match policy {
            KvCompactionPolicy::SinkSliding {
                sink_tokens,
                recent_tokens,
            } => (
                sink_tokens,
                recent_tokens,
                sink_tokens.saturating_add(recent_tokens),
            ),
            KvCompactionPolicy::AttentionMatching {
                sink_tokens,
                recent_tokens,
                budget_tokens,
            } => (
                sink_tokens,
                recent_tokens,
                budget_tokens.max(sink_tokens.saturating_add(recent_tokens)),
            ),
        };

        if tokens_before == 0 || raw_target == 0 || tokens_before <= raw_target {
            return Ok(KvCompactionReport {
                tokens_before,
                tokens_after: tokens_before,
                ..Default::default()
            });
        }

        let target_len = raw_target.min(tokens_before);
        let sink_tokens = raw_sink.min(target_len);
        let recent_tokens = raw_recent.min(target_len.saturating_sub(sink_tokens));
        let bs = self.config.block_size.max(1);
        let drop_count = tokens_before - target_len;

        // Fast path: block-aligned SinkSliding without RoPE shift drops middle blocks zero-copy.
        if matches!(policy, KvCompactionPolicy::SinkSliding { .. })
            && rope_shift.is_none()
            && sink_tokens.is_multiple_of(bs)
            && drop_count.is_multiple_of(bs)
        {
            let sink_blocks = sink_tokens / bs;
            let drop_blocks = drop_count / bs;
            if sink_blocks + drop_blocks <= seq.block_table.len() {
                let free_before = self.free_blocks.len();
                let mut new_table = Vec::with_capacity(seq.block_table.len() - drop_blocks);
                new_table.extend_from_slice(&seq.block_table[..sink_blocks]);
                for &blk in &seq.block_table[sink_blocks..sink_blocks + drop_blocks] {
                    self.release_block_ref(blk);
                }
                new_table.extend_from_slice(&seq.block_table[sink_blocks + drop_blocks..]);
                seq.block_table = new_table;
                Self::sync_gpu_table_range(dev, seq, sink_blocks);
                seq.prefix_hashes.truncate(sink_blocks);
                if seq.token_history.len() == tokens_before {
                    seq.token_history
                        .drain(sink_tokens..sink_tokens + drop_count);
                }
                seq.indexer_k_pooled_blocks.clear();
                seq.seq_len = target_len;

                let blocks_freed = self.free_blocks.len().saturating_sub(free_before);
                let report = KvCompactionReport {
                    tokens_before,
                    tokens_after: target_len,
                    tokens_evicted: drop_count,
                    tokens_merged: 0,
                    blocks_freed,
                    zero_copy_block_shift: true,
                };
                self.record_compaction_stats(&report);
                return Ok(report);
            }
        }

        // General Copy-on-Write token-level compaction path.
        let recent_start = tokens_before - recent_tokens;
        let mid_start = sink_tokens;
        let mid_end = recent_start;
        let mid_budget = target_len.saturating_sub(sink_tokens + recent_tokens);
        let keep_indices = self.select_keep_indices(
            dev,
            seq,
            tokens_before,
            sink_tokens,
            recent_start,
            mid_budget,
            importance_scores,
        )?;
        let keep_set: HashSet<usize> = keep_indices.iter().copied().collect();
        let mid_evicted: Vec<usize> = (mid_start..mid_end)
            .filter(|pos| !keep_set.contains(pos))
            .collect();
        let keep_mid: Vec<usize> = keep_indices
            .iter()
            .copied()
            .filter(|&pos| pos >= mid_start && pos < mid_end)
            .collect();

        // Full leading sink blocks are untouched (identical tokens at identical positions).
        let preserved_prefix_blocks = (sink_tokens / bs).min(seq.block_table.len());
        let start_compact_tok = preserved_prefix_blocks * bs;
        let tail_tokens_needed = target_len.saturating_sub(start_compact_tok);
        let tail_blocks_needed = tail_tokens_needed.div_ceil(bs);

        let is_attn_matching = matches!(policy, KvCompactionPolicy::AttentionMatching { .. });
        let mut tokens_merged = 0usize;
        let mut counted_merge_layer = false;
        let mut staged_layers = Vec::new();

        for (l_idx, spec) in self.config.layer_specs.iter().enumerate() {
            if spec.is_recurrent || spec.shared_source.is_some() {
                continue;
            }
            if tail_blocks_needed == 0 {
                continue;
            }
            let stride = self.layer_row_strides[l_idx];
            let token_words = spec.n_kv_heads * stride;
            let block_words = bs * token_words;
            let v_stride = self.config.layer_v_row_stride_u32(l_idx);
            let v_token_words = spec.n_kv_heads * v_stride;
            let v_block_words = bs * v_token_words;

            let raw_k =
                read_seq_blocks_u32(dev, &self.k_layers[l_idx], &seq.block_table, block_words)?;
            let raw_v = if spec.kv_tied_k_v {
                None
            } else {
                Some(read_seq_blocks_u32(
                    dev,
                    &self.v_layers[l_idx],
                    &seq.block_table,
                    v_block_words,
                )?)
            };

            let (k_blocks, v_blocks) = match self.config.dtype {
                KvDType::F16 | KvDType::Q8 => {
                    let hd = spec.head_dim;
                    let n_kv = spec.n_kv_heads;
                    let dim = n_kv * hd;

                    let mut k_f32 = decode_seq_kv_f32(
                        &raw_k,
                        tokens_before,
                        bs,
                        n_kv,
                        hd,
                        stride,
                        self.config.dtype,
                    );
                    let mut v_f32 = raw_v.as_ref().map(|rv| {
                        decode_seq_kv_f32(
                            rv,
                            tokens_before,
                            bs,
                            n_kv,
                            hd,
                            stride,
                            self.config.dtype,
                        )
                    });

                    if is_attn_matching
                        && !mid_evicted.is_empty()
                        && !keep_mid.is_empty()
                        && let Some(ref mut v_vec) = v_f32
                    {
                        let merged =
                            merge_evicted_values(&k_f32, v_vec, dim, &mid_evicted, &keep_mid);
                        if !counted_merge_layer {
                            tokens_merged = merged;
                            counted_merge_layer = true;
                        }
                    }

                    if let Some(rs) = rope_shift
                        && !spec.kv_tied_k_v
                    {
                        let rot_dim = rs.rot_dim.min(hd);
                        if rot_dim >= 2 && rs.rope_offset + rot_dim <= hd {
                            let inv_freqs = build_inv_freqs(rot_dim, rs.theta);
                            for (new_pos, &old_pos) in
                                keep_indices.iter().enumerate().skip(start_compact_tok)
                            {
                                if old_pos != new_pos {
                                    let delta = -((old_pos as f32) - (new_pos as f32));
                                    let tok_slice = &mut k_f32[old_pos * dim..(old_pos + 1) * dim];
                                    apply_relative_rope_token(
                                        tok_slice,
                                        n_kv,
                                        hd,
                                        delta,
                                        rot_dim,
                                        rs.rope_offset,
                                        &inv_freqs,
                                        rs.neox,
                                    );
                                }
                            }
                        }
                    }

                    let k_tail = encode_tail_kv_u32(
                        &k_f32,
                        &keep_indices[start_compact_tok..],
                        tail_blocks_needed,
                        bs,
                        n_kv,
                        hd,
                        stride,
                        self.config.dtype,
                    );
                    let v_tail = v_f32.as_ref().map(|vv| {
                        encode_tail_kv_u32(
                            vv,
                            &keep_indices[start_compact_tok..],
                            tail_blocks_needed,
                            bs,
                            n_kv,
                            hd,
                            stride,
                            self.config.dtype,
                        )
                    });
                    (k_tail, v_tail)
                }
                KvDType::Q4 | KvDType::K4V3 | KvDType::K4V2 => {
                    let k_tail = copy_tail_raw_u32(
                        &raw_k,
                        &keep_indices[start_compact_tok..],
                        tail_blocks_needed,
                        bs,
                        token_words,
                    )?;
                    let v_tail = raw_v
                        .as_ref()
                        .map(|rv| {
                            copy_tail_raw_u32(
                                rv,
                                &keep_indices[start_compact_tok..],
                                tail_blocks_needed,
                                bs,
                                v_token_words,
                            )
                        })
                        .transpose()?;
                    (k_tail, v_tail)
                }
            };

            let ik_stride = self.indexer_row_strides[l_idx];
            let ik_blocks = if ik_stride > 0 {
                let ik_block_words = bs * ik_stride;
                let raw_ik = read_seq_blocks_u32(
                    dev,
                    &self.indexer_k_layers[l_idx],
                    &seq.block_table,
                    ik_block_words,
                )?;
                Some(copy_tail_raw_u32(
                    &raw_ik,
                    &keep_indices[start_compact_tok..],
                    tail_blocks_needed,
                    bs,
                    ik_stride,
                )?)
            } else {
                None
            };

            staged_layers.push(StagedLayerTail {
                layer_idx: l_idx,
                k_blocks,
                v_blocks,
                ik_blocks,
            });
        }

        // Release old tail blocks BEFORE allocating replacement tail blocks so compaction
        // succeeds even when `free_block_count() == 0` at the start of compaction. Verify
        // capacity first so a failed compaction never truncates the caller's sequence.
        let free_before = self.free_blocks.len();
        let old_tail_blocks = seq.block_table[preserved_prefix_blocks..].to_vec();
        let old_tail_hashes = seq
            .prefix_hashes
            .get(preserved_prefix_blocks..)
            .map(<[u64]>::to_vec)
            .unwrap_or_default();
        let reclaimable = old_tail_blocks
            .iter()
            .filter(|&&blk| self.ref_counts[blk as usize] == 1)
            .count();
        let available = self.free_blocks.len() + reclaimable;
        if available < tail_blocks_needed {
            return Err(KvError::OutOfBlocks {
                requested: tail_blocks_needed,
                free: available,
            });
        }
        seq.block_table.truncate(preserved_prefix_blocks);
        seq.prefix_hashes.truncate(preserved_prefix_blocks);
        for &blk in &old_tail_blocks {
            self.release_block_ref(blk);
        }

        let mut new_tail_blocks = Vec::with_capacity(tail_blocks_needed);
        for _ in 0..tail_blocks_needed {
            match self.alloc_block(dev) {
                Ok(blk) => {
                    self.ref_counts[blk as usize] = 1;
                    new_tail_blocks.push(blk);
                }
                Err(_) => {
                    for blk in new_tail_blocks {
                        self.release_block_ref(blk);
                    }
                    // Restore the released tail blocks and the truncated table so a failed
                    // allocation leaves the sequence unchanged.
                    for &blk in &old_tail_blocks {
                        let was_free = self.ref_counts[blk as usize] == 0;
                        self.ref_counts[blk as usize] += 1;
                        if was_free
                            && let Some(pos) = self.free_blocks.iter().position(|&b| b == blk)
                        {
                            self.free_blocks.remove(pos);
                        }
                    }
                    seq.block_table.extend_from_slice(&old_tail_blocks);
                    seq.prefix_hashes.extend_from_slice(&old_tail_hashes);
                    return Err(KvError::OutOfBlocks {
                        requested: tail_blocks_needed,
                        free: self.free_blocks.len(),
                    });
                }
            }
        }
        seq.block_table.extend_from_slice(&new_tail_blocks);

        // Upload staged compacted payloads into newly allocated tail blocks.
        for layer in staged_layers {
            let l = layer.layer_idx;
            let block_words =
                bs * self.config.layer_specs[l].n_kv_heads * self.layer_row_strides[l];
            upload_blocks_u32(
                dev,
                &layer.k_blocks,
                &self.k_layers[l],
                &new_tail_blocks,
                block_words,
            );
            if let Some(ref v_data) = layer.v_blocks {
                let v_block_words = self.config.layer_v_block_words(l);
                upload_blocks_u32(
                    dev,
                    v_data,
                    &self.v_layers[l],
                    &new_tail_blocks,
                    v_block_words,
                );
            }
            if let Some(ref ik_data) = layer.ik_blocks {
                let ik_block_words = bs * self.indexer_row_strides[l];
                upload_blocks_u32(
                    dev,
                    ik_data,
                    &self.indexer_k_layers[l],
                    &new_tail_blocks,
                    ik_block_words,
                );
            }
        }

        Self::sync_gpu_table_range(dev, seq, preserved_prefix_blocks);
        if seq.token_history.len() == tokens_before {
            seq.token_history = keep_indices
                .iter()
                .map(|&idx| seq.token_history[idx])
                .collect();
        } else {
            seq.token_history.truncate(target_len);
        }
        seq.indexer_k_pooled_blocks.clear();
        seq.seq_len = target_len;

        let blocks_freed = self.free_blocks.len().saturating_sub(free_before);
        let report = KvCompactionReport {
            tokens_before,
            tokens_after: target_len,
            tokens_evicted: drop_count,
            tokens_merged,
            blocks_freed,
            zero_copy_block_shift: false,
        };
        self.record_compaction_stats(&report);
        Ok(report)
    }

    fn release_block_ref(&mut self, blk: u32) {
        let rc = &mut self.ref_counts[blk as usize];
        if *rc > 0 {
            *rc -= 1;
        }
        if *rc == 0 {
            self.free_blocks.push(blk);
        }
    }

    fn record_compaction_stats(&mut self, report: &KvCompactionReport) {
        if report.tokens_evicted == 0 {
            return;
        }
        self.compaction_stats.compactions += 1;
        self.compaction_stats.total_tokens_evicted += report.tokens_evicted as u64;
        self.compaction_stats.total_tokens_merged += report.tokens_merged as u64;
        self.compaction_stats.total_blocks_freed += report.blocks_freed as u64;
    }

    #[allow(clippy::too_many_arguments)]
    fn select_keep_indices(
        &self,
        dev: &Device,
        seq: &SequenceKv,
        tokens_before: usize,
        sink_tokens: usize,
        recent_start: usize,
        mid_budget: usize,
        importance_scores: Option<&[f32]>,
    ) -> Result<Vec<usize>> {
        let mut keep: Vec<usize> = (0..sink_tokens).collect();
        let mid_start = sink_tokens;
        let mid_end = recent_start;

        if mid_budget > 0 && mid_start < mid_end {
            let mid_len = mid_end - mid_start;
            let take = mid_budget.min(mid_len);
            if take == mid_len {
                keep.extend(mid_start..mid_end);
            } else if let Some(scores) = importance_scores
                && scores.len() >= tokens_before
            {
                let mut scored: Vec<(usize, f32)> =
                    (mid_start..mid_end).map(|pos| (pos, scores[pos])).collect();
                scored.sort_by(|a, b| {
                    b.1.partial_cmp(&a.1)
                        .unwrap_or(std::cmp::Ordering::Equal)
                        .then_with(|| b.0.cmp(&a.0))
                });
                let mut mid_kept: Vec<usize> =
                    scored.into_iter().take(take).map(|(p, _)| p).collect();
                mid_kept.sort_unstable();
                keep.extend(mid_kept);
            } else {
                let scored = self.score_middle_tokens(
                    dev,
                    seq,
                    tokens_before,
                    mid_start,
                    mid_end,
                    recent_start,
                )?;
                let mut scored_vec = scored;
                scored_vec.sort_by(|a, b| {
                    b.1.partial_cmp(&a.1)
                        .unwrap_or(std::cmp::Ordering::Equal)
                        .then_with(|| b.0.cmp(&a.0))
                });
                let mut mid_kept: Vec<usize> =
                    scored_vec.into_iter().take(take).map(|(p, _)| p).collect();
                mid_kept.sort_unstable();
                keep.extend(mid_kept);
            }
        }

        keep.extend(recent_start..tokens_before);
        Ok(keep)
    }

    fn score_middle_tokens(
        &self,
        dev: &Device,
        seq: &SequenceKv,
        tokens_before: usize,
        mid_start: usize,
        mid_end: usize,
        recent_start: usize,
    ) -> Result<Vec<(usize, f32)>> {
        let bs = self.config.block_size.max(1);
        let probe_layer = self
            .config
            .layer_specs
            .iter()
            .enumerate()
            .find(|(_, spec)| {
                !spec.is_recurrent
                    && spec.shared_source.is_none()
                    && !spec.kv_tied_k_v
                    && matches!(self.config.dtype, KvDType::F16 | KvDType::Q8)
            });

        let Some((l_idx, spec)) = probe_layer else {
            // Uniform / recency-biased fallback for Q4 or tied/recurrent-only caches.
            let span = (mid_end - mid_start).max(1) as f32;
            return Ok((mid_start..mid_end)
                .map(|pos| (pos, ((pos - mid_start) as f32 + 1.0) / span))
                .collect());
        };

        let stride = self.layer_row_strides[l_idx];
        let block_words = bs * spec.n_kv_heads * stride;
        let raw_k = read_seq_blocks_u32(dev, &self.k_layers[l_idx], &seq.block_table, block_words)?;
        let raw_v = read_seq_blocks_u32(dev, &self.v_layers[l_idx], &seq.block_table, block_words)?;
        let k_f32 = decode_seq_kv_f32(
            &raw_k,
            tokens_before,
            bs,
            spec.n_kv_heads,
            spec.head_dim,
            stride,
            self.config.dtype,
        );
        let v_f32 = decode_seq_kv_f32(
            &raw_v,
            tokens_before,
            bs,
            spec.n_kv_heads,
            spec.head_dim,
            stride,
            self.config.dtype,
        );

        let dim = spec.n_kv_heads * spec.head_dim;
        let mut recent_k = vec![0.0f32; dim];
        let recent_cnt = (tokens_before - recent_start).max(1);
        for pos in recent_start..tokens_before {
            let row = &k_f32[pos * dim..(pos + 1) * dim];
            for (dst, &val) in recent_k.iter_mut().zip(row) {
                *dst += val;
            }
        }
        for v in &mut recent_k {
            *v /= recent_cnt as f32;
        }
        let recent_norm = l2_norm(&recent_k).max(1e-6);

        let mut max_v_norm = 1e-6f32;
        let mut raw_v_norms = Vec::with_capacity(mid_end - mid_start);
        for pos in mid_start..mid_end {
            let vn = l2_norm(&v_f32[pos * dim..(pos + 1) * dim]);
            if vn > max_v_norm {
                max_v_norm = vn;
            }
            raw_v_norms.push(vn);
        }

        let out = (mid_start..mid_end)
            .enumerate()
            .map(|(offset, pos)| {
                let k_row = &k_f32[pos * dim..(pos + 1) * dim];
                let k_norm = l2_norm(k_row).max(1e-6);
                let dot: f32 = k_row.iter().zip(&recent_k).map(|(a, b)| a * b).sum();
                let k_sim = ((dot / (k_norm * recent_norm)) + 1.0) * 0.5;
                let v_score = raw_v_norms[offset] / max_v_norm;
                (pos, 0.5 * k_sim + 0.5 * v_score)
            })
            .collect();
        Ok(out)
    }
}

fn l2_norm(xs: &[f32]) -> f32 {
    xs.iter().map(|x| x * x).sum::<f32>().sqrt()
}

fn fill_normed_sketch(row: &[f32], dst: &mut [f32], sdim: usize, step: usize) -> bool {
    let mut sq = 0.0f32;
    if step == 1 {
        for (d, &val) in dst.iter_mut().zip(&row[..sdim]) {
            *d = val;
            sq += val * val;
        }
    } else {
        for (i, d) in dst.iter_mut().enumerate() {
            let val = row[i * step];
            *d = val;
            sq += val * val;
        }
    }
    if sq <= 1e-12 {
        return false;
    }
    let inv = 1.0 / sq.sqrt();
    for d in dst.iter_mut() {
        *d *= inv;
    }
    true
}

fn dot_f32(a: &[f32], b: &[f32]) -> f32 {
    let mut s0 = 0.0f32;
    let mut s1 = 0.0f32;
    let mut s2 = 0.0f32;
    let mut s3 = 0.0f32;
    let chunks = a.len() / 4;
    for i in 0..chunks {
        let base = i * 4;
        s0 += a[base] * b[base];
        s1 += a[base + 1] * b[base + 1];
        s2 += a[base + 2] * b[base + 2];
        s3 += a[base + 3] * b[base + 3];
    }
    let mut sum = (s0 + s1) + (s2 + s3);
    for i in (chunks * 4)..a.len() {
        sum += a[i] * b[i];
    }
    sum
}

fn best_kept_match(
    e_normed: &[f32],
    kept_normed: &[f32],
    kept_valid: &[bool],
    sdim: usize,
) -> Option<(usize, f32)> {
    let mut best_idx = None;
    let mut best_sim = 0.25f32;
    for (ki, &valid) in kept_valid.iter().enumerate() {
        if !valid {
            continue;
        }
        let rk = &kept_normed[ki * sdim..(ki + 1) * sdim];
        let sim = dot_f32(e_normed, rk);
        if sim > best_sim {
            best_sim = sim;
            best_idx = Some(ki);
        }
    }
    best_idx.map(|ki| (ki, (best_sim * 0.5).clamp(0.0, 0.5)))
}

fn merge_evicted_values(
    k_f32: &[f32],
    v_f32: &mut [f32],
    dim: usize,
    mid_evicted: &[usize],
    keep_mid: &[usize],
) -> usize {
    if dim == 0 || mid_evicted.is_empty() || keep_mid.is_empty() {
        return 0;
    }
    let sdim = dim.min(256);
    let step = (dim / sdim).max(1);
    let mut kept_normed = vec![0.0f32; keep_mid.len() * sdim];
    let mut kept_valid = vec![false; keep_mid.len()];
    for (ki, &r) in keep_mid.iter().enumerate() {
        let rk = &k_f32[r * dim..(r + 1) * dim];
        kept_valid[ki] =
            fill_normed_sketch(rk, &mut kept_normed[ki * sdim..(ki + 1) * sdim], sdim, step);
    }

    let matches: Vec<Option<(usize, f32)>> = if mid_evicted.len() * keep_mid.len() >= 8_192 {
        let n_threads = std::thread::available_parallelism()
            .map_or(4, |n| n.get().clamp(1, 8))
            .min(mid_evicted.len().max(1));
        let chunk_len = mid_evicted.len().div_ceil(n_threads).max(1);
        let mut results = vec![None; mid_evicted.len()];
        std::thread::scope(|scope| {
            for (e_chunk, out_chunk) in mid_evicted
                .chunks(chunk_len)
                .zip(results.chunks_mut(chunk_len))
            {
                let kept_normed_ref = &kept_normed;
                let kept_valid_ref = &kept_valid;
                scope.spawn(move || {
                    let mut e_buf = vec![0.0f32; sdim];
                    for (&e, slot) in e_chunk.iter().zip(out_chunk.iter_mut()) {
                        let ek = &k_f32[e * dim..(e + 1) * dim];
                        if fill_normed_sketch(ek, &mut e_buf, sdim, step) {
                            *slot = best_kept_match(&e_buf, kept_normed_ref, kept_valid_ref, sdim);
                        }
                    }
                });
            }
        });
        results
    } else {
        let mut e_buf = vec![0.0f32; sdim];
        mid_evicted
            .iter()
            .map(|&e| {
                let ek = &k_f32[e * dim..(e + 1) * dim];
                if fill_normed_sketch(ek, &mut e_buf, sdim, step) {
                    best_kept_match(&e_buf, &kept_normed, &kept_valid, sdim)
                } else {
                    None
                }
            })
            .collect()
    };

    let mut accum: Vec<Vec<f32>> = vec![vec![0.0f32; dim]; keep_mid.len()];
    let mut weights: Vec<f32> = vec![0.0f32; keep_mid.len()];
    let mut merged_count = 0usize;
    for (&e, m) in mid_evicted.iter().zip(&matches) {
        if let Some((ki, w)) = *m {
            let ev = &v_f32[e * dim..(e + 1) * dim];
            for (dst, &val) in accum[ki].iter_mut().zip(ev) {
                *dst += w * val;
            }
            weights[ki] += w;
            merged_count += 1;
        }
    }

    for (ki, &r) in keep_mid.iter().enumerate() {
        let w_sum = weights[ki];
        if w_sum > 0.0 {
            let denom = 1.0 + w_sum;
            let dst = &mut v_f32[r * dim..(r + 1) * dim];
            for (v, &acc) in dst.iter_mut().zip(&accum[ki]) {
                *v = (*v + acc) / denom;
            }
        }
    }
    merged_count
}

fn build_inv_freqs(rot_dim: usize, theta: f32) -> Vec<f32> {
    let half_r = rot_dim / 2;
    (0..half_r)
        .map(|pair_idx| theta.powf(-2.0 * (pair_idx as f32) / (rot_dim as f32)))
        .collect()
}

#[allow(clippy::too_many_arguments)]
fn apply_relative_rope_token(
    tok_slice: &mut [f32],
    n_kv: usize,
    hd: usize,
    pos_delta: f32,
    rot_dim: usize,
    rope_offset: usize,
    inv_freqs: &[f32],
    neox: bool,
) {
    let half_r = inv_freqs.len();
    for (pair_idx, &inv_freq) in inv_freqs.iter().enumerate() {
        let (sin_a, cos_a) = (pos_delta * inv_freq).sin_cos();
        let (i0, i1) = if neox {
            (pair_idx, pair_idx + half_r)
        } else {
            (pair_idx * 2, pair_idx * 2 + 1)
        };
        for h in 0..n_kv {
            let head = &mut tok_slice[h * hd + rope_offset..h * hd + rope_offset + rot_dim];
            let x0 = head[i0];
            let x1 = head[i1];
            head[i0] = x0 * cos_a - x1 * sin_a;
            head[i1] = x1 * cos_a + x0 * sin_a;
        }
    }
}

fn read_seq_blocks_u32(
    dev: &Device,
    gpu_buf: &GpuBuffer,
    block_table: &[u32],
    block_words: usize,
) -> Result<Vec<u32>> {
    if block_table.is_empty() || block_words == 0 {
        return Ok(Vec::new());
    }
    let stage = dev.empty_u32(block_table.len() * block_words);
    for (bi, &phys) in block_table.iter().enumerate() {
        sampling::copy_u32_range(
            dev,
            gpu_buf,
            &stage,
            (phys as usize) * block_words,
            bi * block_words,
            block_words,
        );
    }
    dev.read_u32(&stage)
        .map_err(|e| KvError::SpillIo(e.to_string()))
}

fn upload_blocks_u32(
    dev: &Device,
    staged: &[u32],
    gpu_buf: &GpuBuffer,
    block_table: &[u32],
    block_words: usize,
) {
    if block_table.is_empty() || block_words == 0 || staged.is_empty() {
        return;
    }
    let upload = dev.create_u32(staged);
    for (bi, &phys) in block_table.iter().enumerate() {
        sampling::copy_u32_range(
            dev,
            &upload,
            gpu_buf,
            bi * block_words,
            (phys as usize) * block_words,
            block_words,
        );
    }
}

fn decode_seq_kv_f32(
    raw: &[u32],
    seq_len: usize,
    block_size: usize,
    n_kv_heads: usize,
    head_dim: usize,
    row_stride_u32: usize,
    dtype: KvDType,
) -> Vec<f32> {
    let dim = n_kv_heads * head_dim;
    let mut out = vec![0.0f32; seq_len * dim];
    for pos in 0..seq_len {
        let blk = pos / block_size;
        let slot = pos % block_size;
        for h in 0..n_kv_heads {
            let row_base = ((blk * block_size + slot) * n_kv_heads + h) * row_stride_u32;
            let dst = &mut out[pos * dim + h * head_dim..pos * dim + (h + 1) * head_dim];
            match dtype {
                KvDType::F16 => {
                    for d in 0..(head_dim / 2) {
                        let w = raw[row_base + d];
                        dst[d * 2] = f16::from_bits((w & 0xFFFF) as u16).to_f32();
                        dst[d * 2 + 1] = f16::from_bits((w >> 16) as u16).to_f32();
                    }
                }
                KvDType::Q8 => {
                    let n_sub = head_dim / 32;
                    for sub in 0..n_sub {
                        let sub_off = row_base + sub * 9;
                        let scale = f16::from_bits((raw[sub_off] & 0xFFFF) as u16).to_f32();
                        for w_idx in 0..8 {
                            let w = raw[sub_off + 1 + w_idx];
                            for bi in 0..4 {
                                let q = ((w >> (bi * 8)) & 0xFF) as u8 as i8;
                                dst[sub * 32 + w_idx * 4 + bi] = scale * (q as f32);
                            }
                        }
                    }
                }
                KvDType::Q4 | KvDType::K4V3 | KvDType::K4V2 => {}
            }
        }
    }
    out
}

#[allow(clippy::too_many_arguments)]
fn encode_tail_kv_u32(
    src_f32: &[f32],
    keep_tail_indices: &[usize],
    tail_blocks: usize,
    block_size: usize,
    n_kv_heads: usize,
    head_dim: usize,
    row_stride_u32: usize,
    dtype: KvDType,
) -> Vec<u32> {
    let block_words = block_size * n_kv_heads * row_stride_u32;
    let mut out = vec![0u32; tail_blocks * block_words];
    let dim = n_kv_heads * head_dim;

    for (local_pos, &old_pos) in keep_tail_indices.iter().enumerate() {
        let blk = local_pos / block_size;
        let slot = local_pos % block_size;
        for h in 0..n_kv_heads {
            let row_base = ((blk * block_size + slot) * n_kv_heads + h) * row_stride_u32;
            let src = &src_f32[old_pos * dim + h * head_dim..old_pos * dim + (h + 1) * head_dim];
            match dtype {
                KvDType::F16 => {
                    for d in 0..(head_dim / 2) {
                        let lo = f16::from_f32(src[d * 2]).to_bits() as u32;
                        let hi = f16::from_f32(src[d * 2 + 1]).to_bits() as u32;
                        out[row_base + d] = lo | (hi << 16);
                    }
                }
                KvDType::Q8 => {
                    let n_sub = head_dim / 32;
                    for sub in 0..n_sub {
                        let sub_base = sub * 32;
                        let mut max_abs = 0.0f32;
                        for &v in &src[sub_base..sub_base + 32] {
                            max_abs = max_abs.max(v.abs());
                        }
                        let d = if max_abs > 0.0 { max_abs / 127.0 } else { 0.0 };
                        let inv_d = if d > 0.0 { 1.0 / d } else { 0.0 };
                        let dst_sub = row_base + sub * 9;
                        out[dst_sub] = f16::from_f32(d).to_bits() as u32;
                        for w_idx in 0..8 {
                            let mut packed = 0u32;
                            for bi in 0..4 {
                                let q = (src[sub_base + w_idx * 4 + bi] * inv_d)
                                    .round()
                                    .clamp(-127.0, 127.0)
                                    as i8;
                                packed |= ((q as u8) as u32) << (bi * 8);
                            }
                            out[dst_sub + 1 + w_idx] = packed;
                        }
                    }
                }
                KvDType::Q4 | KvDType::K4V3 | KvDType::K4V2 => {}
            }
        }
    }
    out
}

fn copy_tail_raw_u32(
    raw: &[u32],
    keep_tail_indices: &[usize],
    tail_blocks: usize,
    block_size: usize,
    token_words: usize,
) -> Result<Vec<u32>> {
    let block_words = block_size
        .checked_mul(token_words)
        .ok_or_else(|| KvError::SpillIo("copy_tail_raw_u32 block size overflow".into()))?;
    let out_len = tail_blocks
        .checked_mul(block_words)
        .ok_or_else(|| KvError::SpillIo("copy_tail_raw_u32 output length overflow".into()))?;
    let mut out = vec![0u32; out_len];
    for (local_pos, &old_pos) in keep_tail_indices.iter().enumerate() {
        let src_off = old_pos
            .checked_mul(token_words)
            .ok_or_else(|| KvError::SpillIo("copy_tail_raw_u32 source offset overflow".into()))?;
        let src_end = src_off
            .checked_add(token_words)
            .ok_or_else(|| KvError::SpillIo("copy_tail_raw_u32 source end overflow".into()))?;
        let dst_off = local_pos.checked_mul(token_words).ok_or_else(|| {
            KvError::SpillIo("copy_tail_raw_u32 destination offset overflow".into())
        })?;
        let dst_end = dst_off
            .checked_add(token_words)
            .ok_or_else(|| KvError::SpillIo("copy_tail_raw_u32 destination end overflow".into()))?;
        if src_end > raw.len() || dst_end > out.len() {
            return Err(KvError::SpillIo(format!(
                "copy_tail_raw_u32 out of bounds: src {src_off}..{src_end} (len {}), dst {dst_off}..{dst_end} (len {})",
                raw.len(),
                out.len()
            )));
        }
        out[dst_off..dst_end].copy_from_slice(&raw[src_off..src_end]);
    }
    Ok(out)
}
