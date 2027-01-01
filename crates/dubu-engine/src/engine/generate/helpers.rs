use dubu_dist::dist::WorkerCommand;
use dubu_kv::kv::PagedKvCache;
use dubu_models::models::{ExecutionScratch, ModelArch};

use crate::engine::*;

/// Maximum duplicated shared-prefix checkpoints retained for Qwen4 pinned bases.
pub const QWEN4_MAX_PINNED: usize = 2;
/// Maximum unique-tail checkpoints retained for Qwen4 exact-prefix reuse.
pub const QWEN4_MAX_UNPINNED: usize = 1;
/// Shared-prefix pinned checkpoint floor for Qwen4 prompts shorter than this are pinned at
/// their block floor; longer prompts also get this shared base independent of the unique tail.
pub const QWEN4_SHARED_BASE_TOKENS: usize = 2048;

/// Block-aligned Qwen4 pinned checkpoint boundaries for a prompt, independent of its unique
/// tail. Returns at most two ascending, de-duplicated boundaries: an observed shared-prefix
/// hint when available and the bounded shared base floor.
pub fn qwen4_pinned_boundaries(
    prompt_len: usize,
    block_size: usize,
    matched_prefix_tokens: usize,
) -> Vec<usize> {
    let bs = block_size.max(1);
    let mut out = Vec::with_capacity(2);
    let hint = (matched_prefix_tokens / bs) * bs;
    if hint > 0 && hint < prompt_len {
        out.push(hint);
    }
    let base = (prompt_len.min(QWEN4_SHARED_BASE_TOKENS) / bs) * bs;
    if base > 0 && !out.contains(&base) && base <= prompt_len {
        out.push(base);
    }
    out.sort_unstable();
    out.truncate(2);
    out
}

fn insert_qwen4_prefix_snapshot(
    cache: &mut std::collections::VecDeque<Qwen4PrefixSnapshot>,
    mut snap: Qwen4PrefixSnapshot,
) {
    if let Some(existing) = cache.iter().position(|s| {
        s.prefix_tokens == snap.prefix_tokens && s.prefix_hashes == snap.prefix_hashes
    }) {
        let old = cache.remove(existing).expect("checked index");
        // Coalesce identical boundary keys; pinned status wins over an unpinned tail alias.
        snap.pinned |= old.pinned;
    }
    if snap.pinned {
        while cache.iter().filter(|s| s.pinned).count() >= QWEN4_MAX_PINNED {
            if let Some(evict_idx) = cache.iter().position(|s| s.pinned) {
                cache.remove(evict_idx);
            } else {
                break;
            }
        }
    } else {
        while cache.iter().filter(|s| !s.pinned).count() >= QWEN4_MAX_UNPINNED {
            if let Some(evict_idx) = cache.iter().position(|s| !s.pinned) {
                cache.remove(evict_idx);
            } else {
                break;
            }
        }
    }
    cache.push_back(snap);
}

fn prefix_cache_allowed_for_arch(arch: ModelArch, has_recurrent_layers: bool) -> bool {
    !has_recurrent_layers || arch == ModelArch::Qwen4
}

impl Engine {
    /// Evaluate exact next-token logit distributions for positions `eval_start..(tokens.len() - 1)`.
    ///
    /// Prefix tokens `0..eval_start` are prefilled in chunks without reading back logits; each
    /// scored step runs at `batch == 1` through the decode path so all architectures and quantized
    /// KV formats produce exact reference/candidate logits.
    pub fn eval_chunk_logits<F>(&self, tokens: &[u32], eval_start: usize, on_step: F) -> Result<()>
    where
        F: FnMut(usize, u32, &[f32]),
    {
        self.eval_chunk_logits_with_lora(tokens, eval_start, None, on_step)
    }

    pub fn eval_chunk_logits_with_lora<F>(
        &self,
        tokens: &[u32],
        eval_start: usize,
        lora_adapter: Option<&str>,
        mut on_step: F,
    ) -> Result<()>
    where
        F: FnMut(usize, u32, &[f32]),
    {
        if tokens.len() < 2 || eval_start >= tokens.len() - 1 {
            return Ok(());
        }

        let resolved_lora = self.resolve_lora(lora_adapter)?;
        let lora_ctx = resolved_lora.context();

        let mut kv = self
            .kv
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        let mut scratch = self
            .scratch
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        let mut seq = kv.new_sequence(&self.dev);

        let eval_res = (|| -> Result<()> {
            kv.ensure_capacity(&self.dev, &mut seq, tokens.len())?;

            let mut pos = 0usize;
            while pos < eval_start {
                let chunk_end = (pos + scratch.max_batch).min(eval_start);
                let chunk = &tokens[pos..chunk_end];
                self.broadcast_cmd(&WorkerCommand::Forward {
                    tokens: chunk.to_vec(),
                    start_pos: pos,
                    need_logits: false,
                    need_argmax: false,
                })?;
                self.model.forward_tokens_gpu_with_lora(
                    chunk,
                    &mut kv,
                    &mut seq,
                    pos,
                    &mut scratch,
                    false,
                    lora_ctx,
                )?;
                pos = chunk_end;
            }

            for step_pos in eval_start..(tokens.len() - 1) {
                let tok = tokens[step_pos];
                let target = tokens[step_pos + 1];
                self.broadcast_cmd(&WorkerCommand::Forward {
                    tokens: vec![tok],
                    start_pos: step_pos,
                    need_logits: true,
                    need_argmax: false,
                })?;
                self.model.forward_tokens_gpu_with_lora(
                    &[tok],
                    &mut kv,
                    &mut seq,
                    step_pos,
                    &mut scratch,
                    true,
                    lora_ctx,
                )?;
                let logits = self.model.read_logits(&scratch)?;
                on_step(step_pos, target, &logits);
            }
            Ok(())
        })();

        kv.free_sequence(&mut seq);
        let reset_res = self.broadcast_cmd(&WorkerCommand::ResetKv);
        eval_res?;
        reset_res
    }

    /// Whether a prompt of `prompt_len` tokens may query the cross-request prefix cache
    /// for `lora_adapter`, matching the batcher's `allow_prefix_cache` gate.
    pub fn prefix_cache_eligible(&self, prompt_len: usize, lora_adapter: Option<&str>) -> bool {
        if prompt_len == 0
            || !prefix_cache_allowed_for_arch(self.model.config.arch, self.has_recurrent_layers)
        {
            return false;
        }
        matches!(self.resolve_lora(lora_adapter), Ok(ResolvedLora::None))
    }

    pub fn try_reuse_prefix(
        &self,
        kv: &mut PagedKvCache,
        seq: &mut dubu_kv::kv::SequenceKv,
        prompt_ids: &[u32],
        allow_prefix_cache: bool,
    ) -> Result<usize> {
        if !allow_prefix_cache || prompt_ids.is_empty() {
            kv.ensure_capacity(&self.dev, seq, prompt_ids.len().max(1))?;
            return Ok(0);
        }
        if self.model.config.arch == ModelArch::Qwen4 {
            let bs = kv.config.block_size.max(1);
            let kv_reused = kv.prepare_for_tokens_with_recurrent(&self.dev, seq, prompt_ids)?;
            let matched = if kv_reused > 0 {
                let mut cache = self
                    .qwen4_prefix_cache
                    .lock()
                    .unwrap_or_else(std::sync::PoisonError::into_inner);
                let best_pos = cache
                    .iter()
                    .enumerate()
                    .filter(|(_, snap)| {
                        snap.prefix_tokens < prompt_ids.len()
                            && snap.prefix_tokens <= kv_reused
                            && snap.prefix_hashes.len() * bs == snap.prefix_tokens
                            && snap.prefix_hashes.len() <= seq.prefix_hashes.len()
                            && seq.prefix_hashes[..snap.prefix_hashes.len()]
                                == snap.prefix_hashes[..]
                    })
                    .max_by_key(|(_, snap)| snap.prefix_tokens)
                    .map(|(i, _)| i);
                best_pos.map(|idx| {
                    let snap = cache.remove(idx).expect("checked index");
                    let blocks = snap.prefix_tokens;
                    if blocks < kv_reused {
                        kv.rollback(seq, blocks);
                    }
                    for &(k, ref data) in &snap.conv_states {
                        seq.conv_states.insert(k, self.dev.create_f32(data));
                    }
                    for &(k, ref data) in &snap.ssm_states {
                        seq.ssm_states.insert(k, self.dev.create_f32(data));
                    }
                    for &(k, ref data) in &snap.indexer_k_raw {
                        seq.indexer_k_raw.insert(k, self.dev.create_f32(data));
                    }
                    for &(k, ref data) in &snap.indexer_k_pool {
                        seq.indexer_k_pool.insert(k, self.dev.create_f32(data));
                    }
                    for &(k, v) in &snap.indexer_k_pooled_blocks {
                        seq.indexer_k_pooled_blocks.insert(k, v);
                    }
                    cache.push_back(snap);
                    blocks
                })
            } else {
                None
            };
            return match matched {
                Some(tokens) => Ok(tokens),
                None => {
                    if kv_reused > 0 {
                        kv.rollback(seq, 0);
                    }
                    kv.ensure_capacity(&self.dev, seq, prompt_ids.len())?;
                    Ok(0)
                }
            };
        }
        Ok(kv.prepare_for_tokens(&self.dev, seq, prompt_ids)?)
    }

    pub fn save_qwen4_prefix_snapshot(
        &self,
        kv: &mut PagedKvCache,
        seq: &mut dubu_kv::kv::SequenceKv,
        tokens: &[u32],
        snap_tokens: usize,
        pinned: bool,
    ) -> Result<()> {
        if snap_tokens == 0 || snap_tokens > tokens.len() {
            return Ok(());
        }
        let bs = kv.config.block_size.max(1);
        kv.commit_prefix_blocks(seq, &tokens[..snap_tokens]);
        let hash_blocks = (snap_tokens / bs).min(seq.prefix_hashes.len());
        let prefix_hashes = seq.prefix_hashes[..hash_blocks].to_vec();
        let snap_bufs = |map: &std::collections::HashMap<
            usize,
            dubu_kernels::kernels::GpuBuffer,
        >|
         -> Result<Vec<(usize, Vec<f32>)>> {
            let mut out = Vec::with_capacity(map.len());
            for (&k, buf) in map {
                out.push((k, self.dev.read_f32(buf)?));
            }
            Ok(out)
        };
        let pooled_blocks: Vec<(usize, usize)> = seq
            .indexer_k_pooled_blocks
            .iter()
            .map(|(&k, &v)| (k, v))
            .collect();
        let snap = Qwen4PrefixSnapshot {
            prefix_hashes,
            prefix_tokens: snap_tokens,
            pinned,
            conv_states: snap_bufs(&seq.conv_states)?,
            ssm_states: snap_bufs(&seq.ssm_states)?,
            indexer_k_raw: snap_bufs(&seq.indexer_k_raw)?,
            indexer_k_pool: snap_bufs(&seq.indexer_k_pool)?,
            indexer_k_pooled_blocks: pooled_blocks,
        };
        let mut cache = self
            .qwen4_prefix_cache
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        insert_qwen4_prefix_snapshot(&mut cache, snap);
        Ok(())
    }

    pub fn sample_next_token(
        &self,
        scratch: &ExecutionScratch,
        params: &GenerateParams,
        rng: &mut LcgRng,
    ) -> Result<u32> {
        self.sample_next(scratch, params, rng)
    }

    pub(super) fn sample_next(
        &self,
        scratch: &ExecutionScratch,
        params: &GenerateParams,
        rng: &mut LcgRng,
    ) -> Result<u32> {
        if !params.temperature.is_finite() || params.temperature <= 0.0 {
            return Ok(self.model.argmax_next_token(scratch)?);
        }
        // In distributed TP/PP mode, workers received `need_logits: true` and unconditionally
        // enter `model.read_logits`; rank 0 must match that collective call instead of taking
        // single-rank Gumbel or top-candidate fast paths.
        if self.model.dist.is_none() {
            if params.top_k == 0
                && params.top_p >= 1.0
                && let Some(tok) = self.model.sample_gumbel_next_token(
                    scratch,
                    params.temperature,
                    rng.next_u32(),
                )?
            {
                return Ok(tok);
            }
            let window = 16.0 * params.temperature.max(1e-5);
            if let Some(mut pairs) = self.model.filter_top_candidates(scratch, window)?
                && (params.top_k == 0 || pairs.len() >= params.top_k)
            {
                return Ok(sample_top_k_p_pairs(
                    &mut pairs,
                    params.temperature,
                    params.top_k,
                    params.top_p,
                    rng,
                ));
            }
        }
        let logits = self.model.read_logits(scratch)?;
        Ok(sample_top_k_p(
            &logits,
            params.temperature,
            params.top_k,
            params.top_p,
            rng,
        ))
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn snap(pos: usize, pinned: bool, hash_seed: u64) -> Qwen4PrefixSnapshot {
        Qwen4PrefixSnapshot {
            prefix_hashes: (0..pos / 16).map(|i| hash_seed + i as u64).collect(),
            prefix_tokens: pos,
            pinned,
            conv_states: Vec::new(),
            ssm_states: Vec::new(),
            indexer_k_raw: Vec::new(),
            indexer_k_pool: Vec::new(),
            indexer_k_pooled_blocks: Vec::new(),
        }
    }

    #[test]
    fn qwen4_boundary_selection_prefers_shared_hint_and_base() {
        // No observed hint: bounded 2048 base floor.
        assert_eq!(qwen4_pinned_boundaries(4096, 16, 0), vec![2048]);
        assert_eq!(qwen4_pinned_boundaries(512, 16, 0), vec![512]);
        assert_eq!(qwen4_pinned_boundaries(500, 16, 0), vec![496]);
        // Observed hint below the base keeps both, deduping aligned duplicates and capping at two.
        assert_eq!(qwen4_pinned_boundaries(4096, 16, 1024), vec![1024, 2048]);
        assert_eq!(qwen4_pinned_boundaries(4096, 16, 3072), vec![2048, 3072]);
        assert_eq!(qwen4_pinned_boundaries(4096, 16, 2048), vec![2048]);
        assert_eq!(qwen4_pinned_boundaries(4112, 16, 4096), vec![2048, 4096]);
        assert_eq!(qwen4_pinned_boundaries(4096, 16, 4096), vec![2048]);
        assert_eq!(qwen4_pinned_boundaries(10, 16, 0), Vec::<usize>::new());
    }

    #[test]
    fn qwen4_snapshot_eviction_separates_pinned_and_unpinned_quotas() {
        let mut cache = std::collections::VecDeque::new();
        insert_qwen4_prefix_snapshot(&mut cache, snap(64, true, 1));
        insert_qwen4_prefix_snapshot(&mut cache, snap(128, true, 2));
        insert_qwen4_prefix_snapshot(&mut cache, snap(192, true, 3));
        assert_eq!(cache.len(), QWEN4_MAX_PINNED);
        assert!(!cache.iter().any(|s| s.prefix_tokens == 64));
        assert!(cache.iter().any(|s| s.prefix_tokens == 128));
        assert!(cache.iter().any(|s| s.prefix_tokens == 192));

        // Unpinned tails use their own quota and never evict pinned shared bases.
        insert_qwen4_prefix_snapshot(&mut cache, snap(256, false, 4));
        insert_qwen4_prefix_snapshot(&mut cache, snap(320, false, 5));
        assert_eq!(cache.len(), QWEN4_MAX_PINNED + QWEN4_MAX_UNPINNED);
        assert!(
            cache
                .iter()
                .filter(|s| s.pinned)
                .all(|s| s.prefix_tokens >= 128)
        );
        assert_eq!(cache.iter().filter(|s| s.pinned).count(), QWEN4_MAX_PINNED);
        assert_eq!(
            cache.iter().filter(|s| !s.pinned).count(),
            QWEN4_MAX_UNPINNED
        );
        assert!(!cache.iter().any(|s| s.prefix_tokens == 256));
        assert!(cache.iter().any(|s| s.prefix_tokens == 320));

        // Identical (prefix_tokens, prefix_hashes) boundaries coalesce and keep pinned status.
        insert_qwen4_prefix_snapshot(&mut cache, snap(384, false, 6));
        insert_qwen4_prefix_snapshot(&mut cache, snap(384, true, 6));
        let matching = cache
            .iter()
            .filter(|s| {
                s.prefix_tokens == 384 && s.prefix_hashes == snap(384, false, 6).prefix_hashes
            })
            .count();
        assert_eq!(matching, 1);
        assert!(
            cache
                .iter()
                .find(|s| s.prefix_tokens == 384)
                .is_some_and(|s| s.pinned)
        );
    }

    #[test]
    fn prefix_cache_eligibility_gates_non_qwen4_recurrent_arches() {
        assert!(prefix_cache_allowed_for_arch(ModelArch::Qwen3, false));
        assert!(prefix_cache_allowed_for_arch(ModelArch::Qwen4, true));
        assert!(prefix_cache_allowed_for_arch(ModelArch::Qwen4, false));
        assert!(!prefix_cache_allowed_for_arch(ModelArch::Ernie55, true));
        assert!(!prefix_cache_allowed_for_arch(ModelArch::NemoChonk, true));
        assert!(!prefix_cache_allowed_for_arch(ModelArch::Ling3, true));
    }
}
