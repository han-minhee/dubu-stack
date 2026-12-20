pub use batcher::{BatcherConfig, BatcherStats, ContinuousBatcher};
use dubu_core::{
    DeviceProfile, NpuMode, NpuOffloadConfig, NpuRuntimeStats, SsdOffloadStats, UmaMemoryBudget,
};
use dubu_dist::{
    CommBackend, DistConfig, HeteroPolicy, NodeCapability, ParallelMode, WorkerCommand,
};
use dubu_gguf::GgufFile;
use dubu_kernels::UmaDevice;
use dubu_kv::{
    KvCompactionPolicy, KvCompactionStats, KvDType, KvOffloadStats, KvRopeShiftSpec,
    KvSsdSpillOptions, PagedKvCache, RecurrentStateSnapshot,
};
use dubu_models::{
    ExecutionScratch, Gemma4DecodeProfile, Hy4FlashDecodeProfile, LayerSpec, LoadOptions,
    MAX_SPEC_VERIFY_K, MiniMaxM3DecodeProfile, ModelArch, Qwen4DecodeProfile, ScopedForwardOptions,
    ScopedForwardOutput, ScopedForwardProfile, TransformerModel,
};
pub use dubu_models::{
    LoraAdapter, LoraDtype, LoraExecMode, LoraRegistry, LoraRuntimeContext, LoraTargetPreset,
};
use dubu_npu::NpuSession;
use dubu_tokenizer::{ChatMessage, Tokenizer};
use serde::{Deserialize, Serialize};
use std::collections::VecDeque;
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, Mutex, RwLock, RwLockReadGuard};
use std::time::Instant;
use tokio::sync::mpsc;

#[allow(unused_imports)]
use crate::*;

impl Engine {
    pub fn generate_text(
        &self,
        prompt: &str,
        params: &GenerateParams,
    ) -> Result<(String, Vec<u32>, GenerationStats)> {
        let prompt_ids = self.tokenizer.encode(prompt, self.tokenizer.add_bos_token);
        let (out_ids, stats) = self.generate_tokens(&prompt_ids, params, None)?;
        let text = self.tokenizer.decode(&out_ids, true);
        Ok((text, out_ids, stats))
    }

    pub fn generate_tokens(
        &self,
        prompt_ids: &[u32],
        params: &GenerateParams,
        stream_tx: Option<mpsc::UnboundedSender<TokenEvent>>,
    ) -> Result<(Vec<u32>, GenerationStats)> {
        self.generate_tokens_inner(prompt_ids, params, stream_tx, true, None)
    }

    /// Generate tokens with cooperative cancellation (used for SSE client disconnect detection).
    pub fn generate_tokens_cancellable(
        &self,
        prompt_ids: &[u32],
        params: &GenerateParams,
        stream_tx: Option<mpsc::UnboundedSender<TokenEvent>>,
        cancel: Option<Arc<AtomicBool>>,
    ) -> Result<(Vec<u32>, GenerationStats)> {
        self.generate_tokens_inner(prompt_ids, params, stream_tx, true, cancel)
    }

    /// Generate tokens without reading or pinning blocks in the cross-request prefix cache.
    pub fn generate_tokens_isolated(
        &self,
        prompt_ids: &[u32],
        params: &GenerateParams,
        stream_tx: Option<mpsc::UnboundedSender<TokenEvent>>,
    ) -> Result<(Vec<u32>, GenerationStats)> {
        self.generate_tokens_inner(prompt_ids, params, stream_tx, false, None)
    }

    fn generate_tokens_inner(
        &self,
        prompt_ids: &[u32],
        params: &GenerateParams,
        stream_tx: Option<mpsc::UnboundedSender<TokenEvent>>,
        use_prefix_cache: bool,
        cancel: Option<Arc<AtomicBool>>,
    ) -> Result<(Vec<u32>, GenerationStats)> {
        self.ensure_coordinator_rank()?;
        let resolved_lora = self.resolve_lora(params.lora_adapter.as_deref())?;
        let lora_ctx = resolved_lora.context();
        let use_prefix_cache = use_prefix_cache
            && lora_ctx.is_none()
            && !matches!(
                self.model.config.arch,
                ModelArch::Ernie55 | ModelArch::NemoChonk
            );

        let vocab_size = self.model.config.vocab_size;
        if vocab_size > 0
            && let Some(&bad_tok) = prompt_ids.iter().find(|&&t| (t as usize) >= vocab_size)
        {
            return Err(EngineError::Kernel(dubu_kernels::KernelError::InvalidArg(
                format!("prompt token id {bad_tok} out of vocab bounds (vocab_size={vocab_size})"),
            )));
        }

        let mut kv = self
            .kv
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        let max_len = kv.config.max_blocks * kv.config.block_size;
        let prompt_len = prompt_ids.len().max(1);
        let compact_enabled = params.kv_compaction.mode != KvCompactionMode::Off;
        if !compact_enabled && prompt_len > max_len {
            return Err(EngineError::Kernel(dubu_kernels::KernelError::InvalidArg(
                format!("prompt length {prompt_len} exceeds max context length {max_len}"),
            )));
        }
        let trigger_tokens = if compact_enabled {
            if params.kv_compaction.trigger_tokens > 0 {
                params.kv_compaction.trigger_tokens.clamp(4, max_len)
            } else {
                max_len.saturating_sub(1).max(4)
            }
        } else {
            max_len
        };
        let target_tokens = if compact_enabled {
            let raw = if params.kv_compaction.target_tokens > 0 {
                params.kv_compaction.target_tokens
            } else {
                (max_len * 3) / 4
            };
            raw.clamp(2, trigger_tokens.saturating_sub(1).max(2))
        } else {
            max_len
        };
        let sink_toks = params.kv_compaction.sink_tokens.min(target_tokens / 2);
        let recent_toks = params
            .kv_compaction
            .recent_tokens
            .min(target_tokens.saturating_sub(sink_toks).max(1))
            .max(1);
        let compact_policy = match params.kv_compaction.mode {
            KvCompactionMode::Off | KvCompactionMode::SinkSliding => {
                KvCompactionPolicy::SinkSliding {
                    sink_tokens: sink_toks,
                    recent_tokens: recent_toks,
                }
            }
            KvCompactionMode::AttentionMatching => KvCompactionPolicy::AttentionMatching {
                sink_tokens: sink_toks,
                recent_tokens: recent_toks,
                budget_tokens: target_tokens,
            },
        };
        let compact_policy_code: u8 =
            u8::from(params.kv_compaction.mode == KvCompactionMode::AttentionMatching);
        let rope_shift_spec = self.kv_rope_shift_spec();
        let mut scratch = self
            .scratch
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);

        let mut seq = kv.new_sequence(&self.dev);
        let result = (|| -> Result<(Vec<u32>, GenerationStats)> {
            let is_dist = self.model.dist.is_some();
            let is_qwen4 = self.model.config.arch == ModelArch::Qwen4;
            let has_recurrent = kv.config.layer_specs.iter().any(|s| s.is_recurrent);
            let supports_dist_prefix_cache = !has_recurrent
                && !(self.model.config.arch == ModelArch::MiniMaxM3
                    && !kv.config.dtype.uses_fwht());
            let reused = if !use_prefix_cache
                || prompt_ids.is_empty()
                || (compact_enabled && prompt_len > max_len)
                || (is_dist && !supports_dist_prefix_cache)
            {
                kv.ensure_capacity(&self.dev, &mut seq, prompt_len.min(max_len))?;
                0
            } else if is_dist {
                let r = kv.prepare_for_tokens(&self.dev, &mut seq, prompt_ids)?;
                if r > 0 {
                    self.broadcast_cmd(&WorkerCommand::MatchPrefix {
                        hashes: seq.prefix_hashes.clone(),
                    })?;
                }
                r
            } else {
                self.try_reuse_prefix(&mut kv, &mut seq, prompt_ids, true)?
            };

            if let Some(d) = &self.model.dist {
                d.comm.reset_stats();
            }
            self.npu.reset_counters();
            self.dev.reset_launch_count();
            let t_start = Instant::now();

            let mut all_tokens = if prompt_ids.is_empty() {
                vec![self.tokenizer.bos_token_id.unwrap_or(0)]
            } else {
                prompt_ids.to_vec()
            };

            let greedy = !params.temperature.is_finite() || params.temperature <= 0.0;
            let q4_commit_pos =
                if is_qwen4 && use_prefix_cache && !is_dist && !prompt_ids.is_empty() {
                    let bs = kv.config.block_size.max(1);
                    (prompt_ids.len() / bs) * bs
                } else {
                    0
                };
            let q4_base_pos =
                if is_qwen4 && use_prefix_cache && !is_dist && reused == 0 && q4_commit_pos >= 2560
                {
                    let bs = kv.config.block_size.max(1);
                    (2048 / bs) * bs
                } else {
                    0
                };
            let is_cancelled = || {
                cancel.as_ref().is_some_and(|c| c.load(Ordering::Relaxed))
                    || stream_tx
                        .as_ref()
                        .is_some_and(mpsc::UnboundedSender::is_closed)
            };
            // Chunked prefill for uncached prompt tail.
            let mut pos = reused;
            let mut kv_compactions = 0usize;
            let mut kv_tokens_evicted = 0usize;
            let mut was_cancelled = false;
            while pos < all_tokens.len() {
                if is_cancelled() {
                    was_cancelled = true;
                    break;
                }
                if compact_enabled && seq.seq_len >= trigger_tokens {
                    if is_dist {
                        self.broadcast_cmd(&WorkerCommand::CompactKv {
                            sink_tokens: sink_toks,
                            recent_tokens: recent_toks,
                            budget_tokens: target_tokens,
                            policy: compact_policy_code,
                        })?;
                    }
                    let rep = kv.compact_sequence(
                        &self.dev,
                        &mut seq,
                        compact_policy,
                        rope_shift_spec,
                        None,
                    )?;
                    if rep.tokens_evicted > 0 {
                        kv_compactions += 1;
                        kv_tokens_evicted += rep.tokens_evicted;
                    }
                }
                let max_step = if compact_enabled {
                    scratch
                        .max_batch
                        .min(max_len.saturating_sub(seq.seq_len).max(1))
                } else {
                    scratch.max_batch
                };
                let mut chunk_end = (pos + max_step).min(all_tokens.len());
                if q4_base_pos > pos && chunk_end > q4_base_pos {
                    chunk_end = q4_base_pos;
                }
                if q4_commit_pos > pos && chunk_end > q4_commit_pos {
                    chunk_end = q4_commit_pos;
                }
                if compact_enabled {
                    let need_len = seq.seq_len + (chunk_end - pos);
                    kv.ensure_capacity(&self.dev, &mut seq, need_len)?;
                }
                let kv_start_pos = seq.seq_len;
                let is_last_chunk = chunk_end == all_tokens.len();
                self.broadcast_cmd(&WorkerCommand::Forward {
                    tokens: all_tokens[pos..chunk_end].to_vec(),
                    start_pos: kv_start_pos,
                    need_logits: is_last_chunk && !greedy,
                    need_argmax: is_last_chunk && greedy,
                })?;
                self.model.forward_tokens_gpu_with_lora(
                    &all_tokens[pos..chunk_end],
                    &mut kv,
                    &mut seq,
                    kv_start_pos,
                    &mut scratch,
                    is_last_chunk,
                    lora_ctx,
                )?;
                pos = chunk_end;
                if is_qwen4
                    && use_prefix_cache
                    && !is_dist
                    && q4_base_pos > reused
                    && pos == q4_base_pos
                {
                    self.save_qwen4_prefix_snapshot(
                        &mut kv,
                        &mut seq,
                        &all_tokens,
                        q4_base_pos,
                        true,
                    )?;
                }
                if is_qwen4
                    && use_prefix_cache
                    && !is_dist
                    && q4_commit_pos > reused
                    && pos == q4_commit_pos
                {
                    self.save_qwen4_prefix_snapshot(
                        &mut kv,
                        &mut seq,
                        &all_tokens,
                        q4_commit_pos,
                        false,
                    )?;
                }
            }

            let mut rng = LcgRng::new(params.seed);
            let mut generated = Vec::new();
            let mut itl_ms = Vec::with_capacity(params.max_tokens.saturating_sub(1));
            let mut draft_proposed = 0usize;
            let mut draft_accepted = 0usize;
            let use_mtp = (!is_dist || self.model.config.arch == ModelArch::Hy4Flash)
                && greedy
                && params.speculative_mtp
                && self.model.has_mtp();
            let allow_dist_spec = !is_dist || !has_recurrent;
            let use_npu_draft_source = self
                .model
                .dist
                .as_ref()
                .is_none_or(|d| d.is_tp() && d.rank() == 0)
                && greedy
                && !use_mtp
                && self.npu_draft_source.is_some()
                && self.npu.config.mode.allows_draft()
                && !has_recurrent
                && self.model.supports_batch_verify();
            if use_npu_draft_source
                && let Some(src_mtx) = &self.npu_draft_source
                && let Ok(mut src) = src_mtx.lock()
            {
                src.reset();
            }
            let use_draft_engine = !is_dist
                && greedy
                && !use_mtp
                && self.draft_engine.is_some()
                && self.npu.config.mode.allows_draft()
                && !has_recurrent
                && self.model.supports_batch_verify();
            let use_ngram = allow_dist_spec && greedy && params.speculative_ngram && !use_mtp;
            let use_self_draft = allow_dist_spec
                && greedy
                && params.speculative_self_draft
                && !use_mtp
                && self.model.supports_self_draft();
            let eff_moe_spec_budget = params
                .moe_spec_expert_budget
                .or(self.moe_spec_expert_budget);
            if use_self_draft && self.model.config.n_experts > 1 && eff_moe_spec_budget.is_none() {
                tracing::warn!(
                    n_experts = self.model.config.n_experts,
                    "speculative_self_draft enabled on sparse MoE without moe_spec_expert_budget or speculative_mtp; expert activation inflation can regress decode throughput"
                );
            }
            let mut spec_snap = RecurrentStateSnapshot::default();
            let mut verify_ckpts: Vec<RecurrentStateSnapshot> = Vec::new();
            let mut mtp_pos = 0usize;
            let (ttft_ms, prefill_tok_s, decode_start) = if was_cancelled {
                let ttft_ms = t_start.elapsed().as_secs_f64() * 1000.0;
                (ttft_ms, 0.0, Instant::now())
            } else {
                let first_tok = self.sample_next(&scratch, params, &mut rng)?;
                let ttft_ms = t_start.elapsed().as_secs_f64() * 1000.0;
                let prefill_tokens = all_tokens.len().saturating_sub(reused).max(1);
                let prefill_tok_s = (prefill_tokens as f64) / (ttft_ms / 1000.0).max(1e-6);
                if use_mtp {
                    self.model.copy_qwen4_hc_stream_to_mtp(&scratch, 0);
                    if is_dist {
                        self.broadcast_cmd(&WorkerCommand::CopyMtpHidden { tok_idx: 0 })?;
                    }
                }
                let decode_start = Instant::now();

                if params.max_tokens > 0 {
                    let stop_now = self.tokenizer.is_stop_token(first_tok)
                        || params.stop_tokens.contains(&first_tok);
                    generated.push(first_tok);
                    all_tokens.push(first_tok);
                    if let Some(ref tx) = stream_tx
                        && tx
                            .send(TokenEvent {
                                token_id: first_tok,
                                text: self.tokenizer.decode(&[first_tok], true),
                                finished: stop_now || params.max_tokens == 1,
                            })
                            .is_err()
                    {
                        was_cancelled = true;
                    }
                    if !stop_now && !was_cancelled {
                        while generated.len() < params.max_tokens
                            && (compact_enabled || all_tokens.len() < max_len)
                        {
                            if is_cancelled() {
                                was_cancelled = true;
                                break;
                            }
                            let mut just_compacted = false;
                            if compact_enabled && seq.seq_len >= trigger_tokens {
                                if is_dist {
                                    self.broadcast_cmd(&WorkerCommand::CompactKv {
                                        sink_tokens: sink_toks,
                                        recent_tokens: recent_toks,
                                        budget_tokens: target_tokens,
                                        policy: compact_policy_code,
                                    })?;
                                }
                                let rep = kv.compact_sequence(
                                    &self.dev,
                                    &mut seq,
                                    compact_policy,
                                    rope_shift_spec,
                                    None,
                                )?;
                                if rep.tokens_evicted > 0 {
                                    kv_compactions += 1;
                                    kv_tokens_evicted += rep.tokens_evicted;
                                }
                                just_compacted = true;
                            }
                            if compact_enabled {
                                let need_len = seq.seq_len + 1;
                                kv.ensure_capacity(&self.dev, &mut seq, need_len)?;
                            }
                            let step_t0 = Instant::now();
                            let cur_pos = seq.seq_len;
                            let avail_kv = if compact_enabled {
                                usize::MAX
                            } else {
                                max_len.saturating_sub(seq.seq_len)
                            };
                            let remaining = (params.max_tokens - generated.len()).min(avail_kv);
                            if !just_compacted
                                && (!compact_enabled || seq.seq_len + 2 < trigger_tokens)
                                && (use_mtp
                                    || use_npu_draft_source
                                    || use_draft_engine
                                    || use_ngram
                                    || use_self_draft)
                                && remaining >= 2
                            {
                                let want_k = if params.speculative_draft_k > 0 {
                                    params.speculative_draft_k
                                } else if use_mtp {
                                    1
                                } else if use_npu_draft_source || use_draft_engine {
                                    self.npu.config.effective_draft_tokens()
                                } else if use_ngram && !use_self_draft {
                                    5
                                } else {
                                    3
                                };
                                let max_draft =
                                    want_k.min(remaining - 1).min(MAX_SPEC_VERIFY_K - 1);
                                let checkpoint = seq.seq_len;
                                let draft_t0 = Instant::now();
                                let mut record_npu_draft = false;
                                let draft: Vec<u32> = if use_mtp {
                                    let mut d = Vec::with_capacity(max_draft);
                                    let mut prev_tok = *all_tokens.last().unwrap();
                                    for j in 0..max_draft {
                                        if is_dist {
                                            self.broadcast_cmd(&WorkerCommand::ForwardMtp {
                                                prev_token: prev_tok,
                                                mtp_pos: mtp_pos + j,
                                            })?;
                                        }
                                        let dt = self.model.forward_mtp_token_gpu(
                                            prev_tok,
                                            &mut kv,
                                            &mut seq,
                                            mtp_pos + j,
                                            &mut scratch,
                                        )?;
                                        d.push(dt);
                                        prev_tok = dt;
                                    }
                                    d
                                } else if use_npu_draft_source
                                    && let Some(src_mtx) = &self.npu_draft_source
                                {
                                    record_npu_draft = true;
                                    let mut src = src_mtx
                                        .lock()
                                        .unwrap_or_else(std::sync::PoisonError::into_inner);
                                    src.propose(&all_tokens, max_draft).unwrap_or_default()
                                } else if let Some(draft_eng) =
                                    self.draft_engine.as_ref().filter(|_| use_draft_engine)
                                {
                                    let dparams = GenerateParams {
                                        max_tokens: max_draft,
                                        temperature: 0.0,
                                        top_k: 1,
                                        top_p: 1.0,
                                        seed: params.seed,
                                        stop_tokens: params.stop_tokens.clone(),
                                        ..GenerateParams::default()
                                    };
                                    record_npu_draft = true;
                                    draft_eng
                                        .generate_tokens_isolated(&all_tokens, &dparams, None)
                                        .ok()
                                        .map(|(toks, _)| toks)
                                        .unwrap_or_default()
                                } else if let Some(ng) = use_ngram
                                    .then(|| ngram_draft_smart(&all_tokens, max_draft))
                                    .flatten()
                                {
                                    record_npu_draft = self.npu.config.mode.allows_draft();
                                    ng
                                } else if use_self_draft {
                                    let draft_k = if params.speculative_draft_k > 0 {
                                        max_draft
                                    } else {
                                        max_draft.min(3)
                                    };
                                    if has_recurrent && !is_dist {
                                        seq.snapshot_recurrent_states(&self.dev, &mut spec_snap);
                                    }
                                    let mut d = Vec::with_capacity(draft_k);
                                    let mut prev_tok = *all_tokens.last().unwrap();
                                    for j in 0..draft_k {
                                        self.broadcast_cmd(&WorkerCommand::ForwardDraft {
                                            tokens: vec![prev_tok],
                                            start_pos: cur_pos + j,
                                            need_logits: false,
                                            need_argmax: true,
                                        })?;
                                        self.model.forward_draft_token_gpu(
                                            &[prev_tok],
                                            &mut kv,
                                            &mut seq,
                                            cur_pos + j,
                                            &mut scratch,
                                        )?;
                                        let dt = self.model.argmax_next_token(&scratch)?;
                                        d.push(dt);
                                        prev_tok = dt;
                                    }
                                    kv.rollback(&mut seq, checkpoint);
                                    if has_recurrent && !is_dist {
                                        seq.restore_recurrent_states(&self.dev, &spec_snap);
                                    }
                                    if is_dist {
                                        self.broadcast_cmd(&WorkerCommand::RollbackKv {
                                            target_len: checkpoint,
                                        })?;
                                    }
                                    d
                                } else {
                                    Vec::new()
                                };

                                if !draft.is_empty() {
                                    draft_proposed += draft.len();
                                    let use_qwen4_verify_ckpts = has_recurrent
                                        && self.model.config.arch == dubu_models::ModelArch::Qwen4
                                        && !is_dist;
                                    if use_qwen4_verify_ckpts {
                                        verify_ckpts.resize_with(
                                            draft.len(),
                                            RecurrentStateSnapshot::default,
                                        );
                                    } else if has_recurrent {
                                        seq.snapshot_recurrent_states(&self.dev, &mut spec_snap);
                                    }
                                    let mut verify_seq = Vec::with_capacity(1 + draft.len());
                                    verify_seq.push(*all_tokens.last().unwrap());
                                    verify_seq.extend_from_slice(&draft);
                                    self.broadcast_cmd(&WorkerCommand::ForwardVerify {
                                        tokens: verify_seq.clone(),
                                        start_pos: cur_pos,
                                        k_return: verify_seq.len(),
                                        need_logits: false,
                                    })?;
                                    scratch.moe_spec_expert_budget = eff_moe_spec_budget;
                                    let verify_res = if use_qwen4_verify_ckpts {
                                        self.model.forward_verify_last_k_with_ckpts(
                                            &verify_seq,
                                            &mut kv,
                                            &mut seq,
                                            cur_pos,
                                            &mut scratch,
                                            Some(&mut verify_ckpts[..draft.len()]),
                                        )
                                    } else {
                                        self.model.forward_verify_last_k(
                                            &verify_seq,
                                            &mut kv,
                                            &mut seq,
                                            cur_pos,
                                            &mut scratch,
                                        )
                                    };
                                    scratch.moe_spec_expert_budget = None;
                                    match verify_res {
                                        Ok(target_toks) => {
                                            let mut accepted = 0usize;
                                            while accepted < draft.len()
                                                && target_toks[accepted] == draft[accepted]
                                            {
                                                accepted += 1;
                                            }
                                            draft_accepted += accepted;
                                            if record_npu_draft {
                                                let draft_us =
                                                    draft_t0.elapsed().as_micros() as u64;
                                                self.npu.record_draft_step(
                                                    draft.len(),
                                                    accepted,
                                                    draft_us,
                                                );
                                            }
                                            let bonus_tok = target_toks[accepted];

                                            if accepted < draft.len() {
                                                if use_qwen4_verify_ckpts {
                                                    seq.restore_recurrent_states(
                                                        &self.dev,
                                                        &verify_ckpts[accepted],
                                                    );
                                                    kv.rollback(
                                                        &mut seq,
                                                        checkpoint + accepted + 1,
                                                    );
                                                } else if has_recurrent {
                                                    seq.restore_recurrent_states(
                                                        &self.dev, &spec_snap,
                                                    );
                                                    kv.rollback(&mut seq, checkpoint);
                                                    self.model.forward_tokens_gpu(
                                                        &verify_seq[..accepted + 1],
                                                        &mut kv,
                                                        &mut seq,
                                                        cur_pos,
                                                        &mut scratch,
                                                        false,
                                                    )?;
                                                } else {
                                                    let keep = checkpoint + accepted + 1;
                                                    kv.rollback(&mut seq, keep);
                                                    if is_dist {
                                                        self.broadcast_cmd(
                                                            &WorkerCommand::RollbackKv {
                                                                target_len: keep,
                                                            },
                                                        )?;
                                                    }
                                                }
                                            }

                                            if use_mtp {
                                                self.model.copy_qwen4_hc_stream_to_mtp(
                                                    &scratch, accepted,
                                                );
                                                if is_dist {
                                                    self.broadcast_cmd(
                                                        &WorkerCommand::CopyMtpHidden {
                                                            tok_idx: accepted,
                                                        },
                                                    )?;
                                                }
                                                mtp_pos += (accepted + 1).min(draft.len());
                                            }

                                            let step_ms = step_t0.elapsed().as_secs_f64() * 1000.0;
                                            let per_tok_ms = step_ms / (accepted + 1) as f64;
                                            let mut hit_stop = false;
                                            let mut emitted = Vec::with_capacity(accepted + 1);
                                            emitted.extend_from_slice(&draft[..accepted]);
                                            emitted.push(bonus_tok);
                                            for (ei, tok) in emitted.into_iter().enumerate() {
                                                let is_stop = self.tokenizer.is_stop_token(tok)
                                                    || params.stop_tokens.contains(&tok);
                                                generated.push(tok);
                                                all_tokens.push(tok);
                                                itl_ms.push(per_tok_ms);
                                                let finished =
                                                    is_stop || generated.len() >= params.max_tokens;
                                                if let Some(ref tx) = stream_tx {
                                                    let _ = tx.send(TokenEvent {
                                                        token_id: tok,
                                                        text: self.tokenizer.decode(&[tok], true),
                                                        finished,
                                                    });
                                                }
                                                if is_stop || generated.len() >= params.max_tokens {
                                                    if ei < accepted {
                                                        let keep = checkpoint + ei + 1;
                                                        kv.rollback(&mut seq, keep);
                                                        if is_dist {
                                                            self.broadcast_cmd(
                                                                &WorkerCommand::RollbackKv {
                                                                    target_len: keep,
                                                                },
                                                            )?;
                                                        }
                                                    }
                                                    hit_stop = is_stop;
                                                    break;
                                                }
                                            }
                                            if hit_stop || generated.len() >= params.max_tokens {
                                                break;
                                            }
                                            if use_npu_draft_source
                                                && let Some(src_mtx) = &self.npu_draft_source
                                                && let Ok(mut src) = src_mtx.try_lock()
                                            {
                                                src.prefetch(&all_tokens, want_k);
                                            }
                                            continue;
                                        }
                                        Err(err) => {
                                            if is_dist {
                                                return Err(err.into());
                                            }
                                            if has_recurrent {
                                                seq.restore_recurrent_states(&self.dev, &spec_snap);
                                            }
                                            kv.rollback(&mut seq, checkpoint);
                                        }
                                    }
                                }
                            }

                            let last_tok = *all_tokens.last().unwrap();
                            self.broadcast_cmd(&WorkerCommand::Forward {
                                tokens: vec![last_tok],
                                start_pos: cur_pos,
                                need_logits: !greedy,
                                need_argmax: greedy,
                            })?;
                            self.model.forward_tokens_gpu_with_lora(
                                &[last_tok],
                                &mut kv,
                                &mut seq,
                                cur_pos,
                                &mut scratch,
                                true,
                                lora_ctx,
                            )?;
                            let next_tok = self.sample_next(&scratch, params, &mut rng)?;
                            itl_ms.push(step_t0.elapsed().as_secs_f64() * 1000.0);
                            let is_stop = self.tokenizer.is_stop_token(next_tok)
                                || params.stop_tokens.contains(&next_tok);
                            generated.push(next_tok);
                            all_tokens.push(next_tok);
                            let finished = is_stop || generated.len() >= params.max_tokens;
                            if let Some(ref tx) = stream_tx {
                                let _ = tx.send(TokenEvent {
                                    token_id: next_tok,
                                    text: self.tokenizer.decode(&[next_tok], true),
                                    finished,
                                });
                            }
                            if is_stop {
                                break;
                            }
                        }
                    }
                }

                (ttft_ms, prefill_tok_s, decode_start)
            };

            let decode_secs = decode_start.elapsed().as_secs_f64();
            let decode_count = generated.len().saturating_sub(1);
            let tpot_ms = if decode_count > 0 && decode_secs > 0.0 {
                (decode_secs * 1000.0) / decode_count as f64
            } else {
                0.0
            };
            let decode_tok_s = if decode_count > 0 && decode_secs > 0.0 {
                decode_count as f64 / decode_secs
            } else {
                0.0
            };
            let bytes_per_tok = self.model.cluster_bytes_per_decode_token() as f64;
            let world_sz = self.model.dist.as_ref().map_or(1, |d| d.world_size()) as f64;
            let cluster_peak_bw = self
                .model
                .dist
                .as_ref()
                .filter(|d| !d.comm.peer_capabilities().is_empty())
                .map(|d| {
                    d.comm
                        .peer_capabilities()
                        .iter()
                        .map(|c| c.bandwidth_gbs)
                        .sum::<f64>()
                })
                .unwrap_or_else(|| self.dev.profile.effective_bandwidth_gbs() * world_sz);
            let effective_bandwidth_gbs = (decode_tok_s * bytes_per_tok) / 1.0e9;
            let peak_bandwidth_pct = (effective_bandwidth_gbs / cluster_peak_bw.max(1.0)) * 100.0;

            if use_prefix_cache
                && kv_compactions == 0
                && !was_cancelled
                && !is_qwen4
                && (!is_dist || supports_dist_prefix_cache)
            {
                kv.commit_prefix_blocks(&mut seq, &all_tokens);
                if is_dist {
                    self.broadcast_cmd(&WorkerCommand::CommitPrefix {
                        tokens: all_tokens.clone(),
                    })?;
                }
            }

            let comm_stats = self
                .model
                .dist
                .as_ref()
                .map(|d| d.comm.stats())
                .unwrap_or_default();

            Ok((
                generated.clone(),
                GenerationStats {
                    prompt_tokens: prompt_len,
                    prefix_reused_tokens: reused,
                    generated_tokens: generated.len(),
                    ttft_ms,
                    tpot_ms,
                    itl_ms,
                    prefill_tok_s,
                    decode_tok_s,
                    effective_bandwidth_gbs,
                    peak_bandwidth_pct,
                    kernel_launches: self.dev.launch_count(),
                    draft_accepted_tokens: draft_accepted,
                    draft_proposed_tokens: draft_proposed,
                    comm_ms: comm_stats.total_comm_us as f64 / 1000.0,
                    rdma_tx_bytes: comm_stats.tx_bytes,
                    rdma_rx_bytes: comm_stats.rx_bytes,
                    allreduce_calls: comm_stats.allreduce_calls,
                    kv_compactions,
                    kv_tokens_evicted,
                    npu: Some(self.npu.stats()),
                },
            ))
        })();

        kv.free_sequence(&mut seq);
        let reset_res = self.broadcast_cmd(&WorkerCommand::ResetKv);
        match result {
            Ok(out) => {
                reset_res?;
                Ok(out)
            }
            Err(err) => Err(err),
        }
    }

    /// Multi-slot batched greedy generation (`B <= MAX_SPEC_VERIFY_K`) sharing a single model weight read
    /// per decode step across all active requests (continuous batching for UMA throughput scaling).
    pub fn generate_batch_greedy(
        &self,
        prompts: &[Vec<u32>],
        max_tokens: usize,
    ) -> Result<(Vec<Vec<u32>>, BatchGenerationStats)> {
        if prompts.is_empty() {
            return Ok((
                Vec::new(),
                BatchGenerationStats {
                    slots: 0,
                    total_prompt_tokens: 0,
                    total_decode_tokens: 0,
                    prefill_tok_s: 0.0,
                    aggregate_decode_tok_s: 0.0,
                    per_slot_decode_tok_s: 0.0,
                    effective_bandwidth_gbs: 0.0,
                },
            ));
        }
        let vocab_size = self.model.config.vocab_size;
        if vocab_size > 0 {
            for prompt in prompts {
                if let Some(&bad_tok) = prompt.iter().find(|&&t| (t as usize) >= vocab_size) {
                    return Err(EngineError::Kernel(dubu_kernels::KernelError::InvalidArg(
                        format!(
                            "prompt token id {bad_tok} out of vocab bounds (vocab_size={vocab_size})"
                        ),
                    )));
                }
            }
        }
        let mut kv = self
            .kv
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        let max_len = kv.config.max_blocks * kv.config.block_size;
        for prompt in prompts {
            let prompt_len = prompt.len().max(1);
            if prompt_len > max_len {
                return Err(EngineError::Kernel(dubu_kernels::KernelError::InvalidArg(
                    format!("prompt length {prompt_len} exceeds max context length {max_len}"),
                )));
            }
        }
        let mut scratch = self
            .scratch
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);

        let max_slots = MAX_SPEC_VERIFY_K.min(scratch.max_batch).max(1);
        let bos = self.tokenizer.bos_token_id.unwrap_or(0);
        let mut results = vec![Vec::new(); prompts.len()];
        let mut total_prompt_tokens = 0usize;
        let mut total_decode_tokens = 0usize;
        let mut total_prefill_secs = 0.0f64;
        let mut total_decode_secs = 0.0f64;

        let dist = self.model.dist.as_ref();
        let is_dist = dist.is_some();

        for (base_idx, chunk_prompts) in prompts.chunks(max_slots).enumerate() {
            let slot_offset = base_idx * max_slots;
            let n = chunk_prompts.len();
            if is_dist {
                self.broadcast_cmd(&WorkerCommand::BatchInit { n_slots: n })?;
            }
            let mut seqs: Vec<_> = (0..n).map(|_| kv.new_sequence(&self.dev)).collect();
            let chunk_res = (|| -> Result<()> {
                let mut last_toks = vec![0u32; n];
                let mut stopped = vec![max_tokens == 0; n];

                let t_prefill = Instant::now();
                if let Some(d) = dist.filter(|d| d.is_pp())
                    && n >= 2
                {
                    let norm_prompts: Vec<Vec<u32>> = chunk_prompts
                        .iter()
                        .map(|p| {
                            total_prompt_tokens += p.len().max(1);
                            if p.is_empty() { vec![bos] } else { p.clone() }
                        })
                        .collect();
                    let need_argmax = max_tokens > 0;
                    self.broadcast_cmd(&WorkerCommand::BatchPrefillPpPipeline {
                        prompts: norm_prompts.clone(),
                        need_argmax,
                    })?;
                    let is_last_rank = d.rank() + 1 == d.world_size();
                    let prefill_chunk = cluster_min_batch(&*d.comm, scratch.max_batch)?;
                    let mut first_toks = vec![0u32; n];
                    for (s_idx, toks) in norm_prompts.iter().enumerate() {
                        kv.ensure_capacity(&self.dev, &mut seqs[s_idx], toks.len())?;
                        let mut pos = 0usize;
                        while pos < toks.len() {
                            let chunk_end = (pos + prefill_chunk).min(toks.len());
                            let is_last = chunk_end == toks.len();
                            self.model.forward_tokens_gpu(
                                &toks[pos..chunk_end],
                                &mut kv,
                                &mut seqs[s_idx],
                                pos,
                                &mut scratch,
                                is_last,
                            )?;
                            pos = chunk_end;
                        }
                        if is_last_rank && need_argmax {
                            first_toks[s_idx] =
                                self.model.argmax_batch_logits_local(&scratch, 1)?[0];
                        }
                    }
                    if need_argmax {
                        broadcast_u32_slice(&*d.comm, d.world_size() - 1, &mut first_toks)?;
                        for (s_idx, &first_tok) in first_toks.iter().enumerate() {
                            results[slot_offset + s_idx].push(first_tok);
                            last_toks[s_idx] = first_tok;
                            stopped[s_idx] = self.tokenizer.is_stop_token(first_tok)
                                || max_tokens == 1
                                || seqs[s_idx].seq_len >= max_len;
                        }
                    }
                } else {
                    for (s_idx, prompt) in chunk_prompts.iter().enumerate() {
                        let toks: Vec<u32> = if prompt.is_empty() {
                            vec![bos]
                        } else {
                            prompt.clone()
                        };
                        total_prompt_tokens += prompt.len().max(1);
                        kv.ensure_capacity(&self.dev, &mut seqs[s_idx], toks.len())?;
                        let mut pos = 0usize;
                        while pos < toks.len() {
                            let chunk_end = (pos + scratch.max_batch).min(toks.len());
                            let is_last = chunk_end == toks.len();
                            let need_argmax = is_last && max_tokens > 0;
                            if is_dist {
                                self.broadcast_cmd(&WorkerCommand::BatchPrefillSlot {
                                    slot: s_idx,
                                    tokens: toks[pos..chunk_end].to_vec(),
                                    start_pos: pos,
                                    is_last,
                                    need_argmax,
                                })?;
                            }
                            self.model.forward_tokens_gpu(
                                &toks[pos..chunk_end],
                                &mut kv,
                                &mut seqs[s_idx],
                                pos,
                                &mut scratch,
                                is_last,
                            )?;
                            pos = chunk_end;
                        }
                        if max_tokens > 0 {
                            let first_tok = self.model.argmax_next_token(&scratch)?;
                            results[slot_offset + s_idx].push(first_tok);
                            last_toks[s_idx] = first_tok;
                            stopped[s_idx] = self.tokenizer.is_stop_token(first_tok)
                                || max_tokens == 1
                                || seqs[s_idx].seq_len >= max_len;
                        }
                    }
                }
                total_prefill_secs += t_prefill.elapsed().as_secs_f64();

                let t_decode = Instant::now();
                while (0..n).any(|i| {
                    !stopped[i]
                        && results[slot_offset + i].len() < max_tokens
                        && seqs[i].seq_len < max_len
                }) {
                    let active_mask: Vec<bool> = (0..n)
                        .map(|i| {
                            !stopped[i]
                                && results[slot_offset + i].len() < max_tokens
                                && seqs[i].seq_len < max_len
                        })
                        .collect();
                    let active_indices: Vec<usize> = active_mask
                        .iter()
                        .enumerate()
                        .filter_map(|(i, &on)| on.then_some(i))
                        .collect();
                    let active_toks: Vec<u32> =
                        active_indices.iter().map(|&i| last_toks[i]).collect();

                    if let Some(d) = dist.filter(|d| d.is_pp() && d.world_size() == 2)
                        && active_indices.len() >= 2
                    {
                        let stream_steps = active_indices
                            .iter()
                            .map(|&i| {
                                (max_tokens - results[slot_offset + i].len())
                                    .min(max_len - seqs[i].seq_len)
                            })
                            .min()
                            .unwrap_or(0);
                        if stream_steps >= 2 {
                            let mid = active_indices.len() / 2;
                            let (m0_slots, m1_slots) = active_indices.split_at(mid);
                            let (m0_toks, m1_toks) = active_toks.split_at(mid);
                            self.broadcast_cmd(&WorkerCommand::BatchDecodePpStream {
                                micro0_slots: m0_slots.to_vec(),
                                micro0_tokens: m0_toks.to_vec(),
                                micro1_slots: m1_slots.to_vec(),
                                micro1_tokens: m1_toks.to_vec(),
                                max_steps: stream_steps,
                            })?;
                            {
                                let mut s0 = collect_slot_seqs_mut(&mut seqs, m0_slots)?;
                                self.model.forward_decode_batch_logits_gpu_with_lora(
                                    m0_toks,
                                    &mut kv,
                                    &mut s0,
                                    &mut scratch,
                                    None,
                                )?;
                            }
                            {
                                let mut s1 = collect_slot_seqs_mut(&mut seqs, m1_slots)?;
                                self.model.forward_decode_batch_logits_gpu_with_lora(
                                    m1_toks,
                                    &mut kv,
                                    &mut s1,
                                    &mut scratch,
                                    None,
                                )?;
                            }

                            let mut next0 = vec![0u32; m0_slots.len()];
                            let mut next1 = vec![0u32; m1_slots.len()];
                            let mut drained = false;
                            let mut record_micro = |seqs_ref: &[dubu_kv::SequenceKv],
                                                    slots: &[usize],
                                                    toks: &[u32]|
                             -> bool {
                                let mut any_eos = false;
                                for (&s_idx, &nt) in slots.iter().zip(toks.iter()) {
                                    results[slot_offset + s_idx].push(nt);
                                    last_toks[s_idx] = nt;
                                    let is_eos = self.tokenizer.is_stop_token(nt);
                                    if is_eos {
                                        any_eos = true;
                                    }
                                    if is_eos
                                        || results[slot_offset + s_idx].len() >= max_tokens
                                        || seqs_ref[s_idx].seq_len >= max_len
                                    {
                                        stopped[s_idx] = true;
                                    }
                                    total_decode_tokens += 1;
                                }
                                any_eos
                            };

                            for _step in 1..stream_steps {
                                recv_u32_slice(&*d.comm, 1, PP_TAG_STREAM_TOK0, &mut next0)?;
                                if record_micro(&seqs, m0_slots, &next0) {
                                    recv_u32_slice(&*d.comm, 1, PP_TAG_STREAM_TOK1, &mut next1)?;
                                    record_micro(&seqs, m1_slots, &next1);
                                    drained = true;
                                    break;
                                }
                                {
                                    let mut s0 = collect_slot_seqs_mut(&mut seqs, m0_slots)?;
                                    self.model.forward_decode_batch_logits_gpu_with_lora(
                                        &next0,
                                        &mut kv,
                                        &mut s0,
                                        &mut scratch,
                                        None,
                                    )?;
                                }
                                recv_u32_slice(&*d.comm, 1, PP_TAG_STREAM_TOK1, &mut next1)?;
                                if record_micro(&seqs, m1_slots, &next1) {
                                    recv_u32_slice(&*d.comm, 1, PP_TAG_STREAM_TOK0, &mut next0)?;
                                    record_micro(&seqs, m0_slots, &next0);
                                    drained = true;
                                    break;
                                }
                                {
                                    let mut s1 = collect_slot_seqs_mut(&mut seqs, m1_slots)?;
                                    self.model.forward_decode_batch_logits_gpu_with_lora(
                                        &next1,
                                        &mut kv,
                                        &mut s1,
                                        &mut scratch,
                                        None,
                                    )?;
                                }
                            }
                            if !drained {
                                recv_u32_slice(&*d.comm, 1, PP_TAG_STREAM_TOK0, &mut next0)?;
                                record_micro(&seqs, m0_slots, &next0);
                                recv_u32_slice(&*d.comm, 1, PP_TAG_STREAM_TOK1, &mut next1)?;
                                record_micro(&seqs, m1_slots, &next1);
                            }
                            continue;
                        }
                    }

                    let next_toks = if let Some(d) = dist.filter(|d| d.is_pp())
                        && active_indices.len() >= 2
                    {
                        let mid = active_indices.len() / 2;
                        let (m0_slots, m1_slots) = active_indices.split_at(mid);
                        let (m0_toks, m1_toks) = active_toks.split_at(mid);
                        self.broadcast_cmd(&WorkerCommand::BatchDecodePpMicro {
                            micro0_slots: m0_slots.to_vec(),
                            micro0_tokens: m0_toks.to_vec(),
                            micro1_slots: m1_slots.to_vec(),
                            micro1_tokens: m1_toks.to_vec(),
                        })?;
                        let is_last = d.rank() + 1 == d.world_size();
                        {
                            let mut s0 = collect_slot_seqs_mut(&mut seqs, m0_slots)?;
                            self.model.forward_decode_batch_logits_gpu_with_lora(
                                m0_toks,
                                &mut kv,
                                &mut s0,
                                &mut scratch,
                                None,
                            )?;
                        }
                        let next0 = if is_last {
                            self.model
                                .argmax_batch_logits_local(&scratch, m0_toks.len())?
                        } else {
                            Vec::new()
                        };
                        {
                            let mut s1 = collect_slot_seqs_mut(&mut seqs, m1_slots)?;
                            self.model.forward_decode_batch_logits_gpu_with_lora(
                                m1_toks,
                                &mut kv,
                                &mut s1,
                                &mut scratch,
                                None,
                            )?;
                        }
                        let next1 = if is_last {
                            self.model
                                .argmax_batch_logits_local(&scratch, m1_toks.len())?
                        } else {
                            Vec::new()
                        };
                        let mut combined = vec![0u32; active_toks.len()];
                        if is_last {
                            combined[..m0_toks.len()].copy_from_slice(&next0);
                            combined[m0_toks.len()..].copy_from_slice(&next1);
                        }
                        broadcast_u32_slice(&*d.comm, d.world_size() - 1, &mut combined)?;
                        combined
                    } else {
                        if is_dist {
                            self.broadcast_cmd(&WorkerCommand::BatchDecodeStep {
                                active_slots: active_indices.clone(),
                                tokens: active_toks.clone(),
                            })?;
                        }
                        let mut active_seqs = collect_slot_seqs_mut(&mut seqs, &active_indices)?;
                        self.model.forward_decode_batch_gpu(
                            &active_toks,
                            &mut kv,
                            &mut active_seqs,
                            &mut scratch,
                        )?
                    };
                    for (&s_idx, &nt) in active_indices.iter().zip(next_toks.iter()) {
                        results[slot_offset + s_idx].push(nt);
                        last_toks[s_idx] = nt;
                        if self.tokenizer.is_stop_token(nt)
                            || results[slot_offset + s_idx].len() >= max_tokens
                            || seqs[s_idx].seq_len >= max_len
                        {
                            stopped[s_idx] = true;
                        }
                        total_decode_tokens += 1;
                    }
                }
                total_decode_secs += t_decode.elapsed().as_secs_f64();
                Ok(())
            })();

            for s in &mut seqs {
                kv.free_sequence(s);
            }
            let batch_free_res = if is_dist {
                self.broadcast_cmd(&WorkerCommand::BatchFree)
            } else {
                Ok(())
            };
            chunk_res?;
            batch_free_res?;
        }

        let prefill_tok_s = if total_prefill_secs > 0.0 {
            total_prompt_tokens as f64 / total_prefill_secs
        } else {
            0.0
        };
        let aggregate_decode_tok_s = if total_decode_tokens > 0 && total_decode_secs > 0.0 {
            total_decode_tokens as f64 / total_decode_secs
        } else {
            0.0
        };
        let per_slot_decode_tok_s = aggregate_decode_tok_s / (prompts.len().max(1) as f64);
        let bytes_per_tok = self.model.cluster_bytes_per_decode_token() as f64;
        let effective_bandwidth_gbs = (aggregate_decode_tok_s * bytes_per_tok) / 1.0e9;

        Ok((
            results,
            BatchGenerationStats {
                slots: prompts.len(),
                total_prompt_tokens,
                total_decode_tokens,
                prefill_tok_s,
                aggregate_decode_tok_s,
                per_slot_decode_tok_s,
                effective_bandwidth_gbs,
            },
        ))
    }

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
        seq: &mut dubu_kv::SequenceKv,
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
        seq: &mut dubu_kv::SequenceKv,
        tokens: &[u32],
        snap_tokens: usize,
        pinned: bool,
    ) -> Result<()> {
        kv.commit_prefix_blocks(seq, &tokens[..snap_tokens]);
        let snap_bufs = |map: &std::collections::HashMap<usize, dubu_kernels::GpuBuffer>| -> Result<Vec<(usize, Vec<f32>)>> {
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

    fn sample_next(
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
