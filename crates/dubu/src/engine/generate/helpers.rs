use crate::dist::WorkerCommand;
use crate::kv::PagedKvCache;
use crate::models::{ExecutionScratch, ModelArch};

use crate::engine::*;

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

    pub(crate) fn try_reuse_prefix(
        &self,
        kv: &mut PagedKvCache,
        seq: &mut crate::kv::SequenceKv,
        prompt_ids: &[u32],
        allow_prefix_cache: bool,
    ) -> Result<usize> {
        if !allow_prefix_cache || prompt_ids.is_empty() {
            kv.ensure_capacity(&self.dev, seq, prompt_ids.len().max(1))?;
            return Ok(0);
        }
        if self.model.config.arch == ModelArch::Qwen4 {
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

    pub(crate) fn save_qwen4_prefix_snapshot(
        &self,
        kv: &mut PagedKvCache,
        seq: &mut crate::kv::SequenceKv,
        tokens: &[u32],
        snap_tokens: usize,
        pinned: bool,
    ) -> Result<()> {
        kv.commit_prefix_blocks(seq, &tokens[..snap_tokens]);
        let snap_bufs = |map: &std::collections::HashMap<usize, crate::kernels::GpuBuffer>| -> Result<Vec<(usize, Vec<f32>)>> {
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
            prefix_hashes: seq.prefix_hashes.clone(),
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
        if let Some(existing) = cache
            .iter()
            .position(|s| s.prefix_hashes == snap.prefix_hashes)
        {
            cache.remove(existing);
        }
        while cache.len() >= 3 {
            if let Some(evict_idx) = cache.iter().position(|s| !s.pinned) {
                cache.remove(evict_idx);
            } else {
                cache.pop_front();
            }
        }
        cache.push_back(snap);
        Ok(())
    }

    pub(crate) fn sample_next_token(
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
