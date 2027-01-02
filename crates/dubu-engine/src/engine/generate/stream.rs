use dubu_dist::dist::WorkerCommand;
use dubu_kv::kv::{KvCompactionPolicy, RecurrentStateSnapshot};
use dubu_models::models::{MAX_SPEC_VERIFY_K, ModelArch};
use std::sync::Arc;
use std::sync::atomic::{AtomicBool, Ordering};
use std::time::Instant;
use tokio::sync::mpsc;

use crate::engine::*;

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
        let requested_prefix_cache = use_prefix_cache;
        let arch_disables_prefix_cache = matches!(
            self.model.config.arch,
            ModelArch::Ernie55 | ModelArch::NemoChonk | ModelArch::Ling3
        );
        if requested_prefix_cache && arch_disables_prefix_cache {
            tracing::debug!(
                arch = ?self.model.config.arch,
                "prefix cache disabled for architecture on direct engine path"
            );
        }
        let use_prefix_cache =
            requested_prefix_cache && lora_ctx.is_none() && !arch_disables_prefix_cache;

        let vocab_size = self.model.config.vocab_size;
        if vocab_size > 0
            && let Some(&bad_tok) = prompt_ids.iter().find(|&&t| (t as usize) >= vocab_size)
        {
            return Err(EngineError::Kernel(
                dubu_kernels::kernels::KernelError::InvalidArg(format!(
                    "prompt token id {bad_tok} out of vocab bounds (vocab_size={vocab_size})"
                )),
            ));
        }

        let mut kv = self
            .kv
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        let max_len = kv.config.max_blocks * kv.config.block_size;
        let prompt_len = prompt_ids.len().max(1);
        let compact_enabled = params.kv_compaction.mode != KvCompactionMode::Off;
        if !compact_enabled && prompt_len > max_len {
            return Err(EngineError::Kernel(
                dubu_kernels::kernels::KernelError::InvalidArg(format!(
                    "prompt length {prompt_len} exceeds max context length {max_len}"
                )),
            ));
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
            KvCompactionMode::AttentionMatching
            | KvCompactionMode::ShadowKv
            | KvCompactionMode::DeltaKv => KvCompactionPolicy::AttentionMatching {
                sink_tokens: sink_toks,
                recent_tokens: recent_toks,
                budget_tokens: target_tokens,
            },
        };
        let compact_policy_code: u8 = u8::from(matches!(
            params.kv_compaction.mode,
            KvCompactionMode::AttentionMatching
                | KvCompactionMode::ShadowKv
                | KvCompactionMode::DeltaKv
        ));
        let kv_compress_session = crate::engine::kv_compress::KvCompressSession::for_params(
            &params.kv_compaction,
            self.model.config.head_dim,
        );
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
            let q4_pinned_positions = if q4_commit_pos > 0 {
                let bs = kv.config.block_size.max(1);
                let mut boundaries = qwen4_pinned_boundaries(all_tokens.len(), bs, 0);
                boundaries.retain(|&p| p > reused && p <= q4_commit_pos);
                boundaries
            } else {
                Vec::new()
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
                if let Some(next_pinned) = q4_pinned_positions
                    .iter()
                    .copied()
                    .filter(|&p| p > pos)
                    .min()
                    && chunk_end > next_pinned
                {
                    chunk_end = next_pinned;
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
                let mut saved_pinned_at_pos = false;
                if is_qwen4
                    && use_prefix_cache
                    && !is_dist
                    && pos > reused
                    && q4_pinned_positions.contains(&pos)
                {
                    self.save_qwen4_prefix_snapshot(&mut kv, &mut seq, &all_tokens, pos, true)?;
                    saved_pinned_at_pos = true;
                }
                if is_qwen4
                    && use_prefix_cache
                    && !is_dist
                    && !saved_pinned_at_pos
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
                && params.speculative.is_mtp()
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
            let eff_moe_spec_budget = params
                .speculative
                .expert_budget()
                .or(self.moe_spec_expert_budget);
            // Sparse MoE verification cannot replay decode graphs at batch `1 + draft_k`
            // and inflates routed-expert weight traffic; gate draft-model-free ngram
            // speculation off unless the caller caps experts or opts out via env.
            let ngram_draft_k = if params.speculative.draft_k() > 0 {
                params.speculative.draft_k()
            } else if greedy {
                5
            } else {
                3
            };
            let adaptive_k_enabled =
                crate::spec::adaptive_k_requested(params.speculative.adaptive_k());
            let gate_env_enabled = crate::spec::sparse_moe_spec_gate_enabled();
            let adaptive_ngram = adaptive_k_enabled && params.speculative.is_ngram();
            let adaptive_ngram_max_k = if adaptive_ngram {
                crate::spec::adaptive_ngram_max_k(
                    self.model.config.arch,
                    self.model.quant_tier(),
                    MAX_SPEC_VERIFY_K - 1,
                    self.model.config.n_experts,
                    self.model.config.n_experts_used,
                    self.model.max_graphed_verify_batch(),
                    eff_moe_spec_budget,
                    gate_env_enabled,
                )
            } else {
                0
            };
            let sparse_moe_ngram_gate = if adaptive_ngram {
                adaptive_ngram_max_k == 0
            } else {
                crate::spec::sparse_moe_ngram_gated(
                    self.model.config.n_experts,
                    self.model.config.n_experts_used,
                    ngram_draft_k.min(MAX_SPEC_VERIFY_K - 1),
                    self.model.max_graphed_verify_batch(),
                    eff_moe_spec_budget,
                ) && gate_env_enabled
            };
            if sparse_moe_ngram_gate && params.speculative.is_ngram() {
                tracing::debug!(
                    n_experts = self.model.config.n_experts,
                    n_experts_used = self.model.config.n_experts_used,
                    draft_k = ngram_draft_k,
                    "sparse MoE ngram speculative gate active; falling back to plain decode \
                     (set engine.speculative.expert_budget or DUBU_SPEC_MOE_GATE=0 to opt in)"
                );
            }
            let use_ngram = allow_dist_spec
                && greedy
                && params.speculative.is_ngram()
                && !use_mtp
                && !sparse_moe_ngram_gate;
            let use_ngram_stochastic = allow_dist_spec
                && !greedy
                && !is_dist
                && !has_recurrent
                && params.speculative.is_ngram()
                && !use_mtp
                && !sparse_moe_ngram_gate
                && matches!(
                    self.model.config.arch,
                    ModelArch::Gemma4
                        | ModelArch::MuseGlimmer
                        | ModelArch::NemoChonk
                        | ModelArch::DeepSeekV41
                        | ModelArch::Llama
                        | ModelArch::Qwen3
                        | ModelArch::Qwen2
                        | ModelArch::Qwen3Moe
                        | ModelArch::Mixtral
                );
            let use_self_draft = allow_dist_spec
                && greedy
                && params.speculative.is_self_draft()
                && !use_mtp
                && self.model.supports_self_draft();
            if use_self_draft && self.model.config.n_experts > 1 && eff_moe_spec_budget.is_none() {
                tracing::warn!(
                    n_experts = self.model.config.n_experts,
                    "self_draft enabled on sparse MoE without expert_budget or mtp; expert activation inflation can regress decode throughput"
                );
            }
            let using_ngram_spec = use_ngram || use_ngram_stochastic;
            if using_ngram_spec {
                let requested = ngram_draft_k;
                let capped =
                    crate::spec::clamp_draft_k_for_model(self.model.config.arch, requested);
                if capped < requested {
                    tracing::debug!(
                        arch = ?self.model.config.arch,
                        requested_k = requested,
                        draft_k = capped,
                        verify_k = capped + 1,
                        "ngram draft horizon capped to bit-exact verify envelope"
                    );
                }
            }
            let mut adaptive_controller =
                if adaptive_ngram && !sparse_moe_ngram_gate && adaptive_ngram_max_k > 0 {
                    let initial_k = ngram_draft_k;
                    Some(crate::spec::AdaptiveKController::for_model(
                        self.model.config.arch,
                        self.model.quant_tier(),
                        initial_k,
                    ))
                } else {
                    None
                };
            let mut hybrid_sam = using_ngram_spec
                .then(|| crate::spec::HybridSpecDrafter::new(MAX_SPEC_VERIFY_K - 1));
            // Every speculative verify source below shares `forward_verify_last_k`
            // and its single-pass verify attention, so one shared context gate covers
            // direct ngram, MTP, self-draft, and NPU/draft-engine verification.
            let spec_path = if use_mtp {
                "mtp"
            } else if use_npu_draft_source {
                "npu_draft"
            } else if use_draft_engine {
                "draft_engine"
            } else if use_ngram_stochastic {
                "ngram_stochastic"
            } else if use_ngram {
                "ngram"
            } else if use_self_draft {
                "self_draft"
            } else {
                "none"
            };
            let mut plain_decode_us_ema = 0.0f64;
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
                            let checkpoint = cur_pos;
                            let spec_enabled = use_mtp
                                || use_npu_draft_source
                                || use_draft_engine
                                || using_ngram_spec
                                || use_self_draft;
                            let spec_step_requested = !just_compacted
                                && (!compact_enabled || seq.seq_len + 2 < trigger_tokens)
                                && spec_enabled
                                && remaining >= 2;
                            let context_draft_cap =
                                crate::spec::max_draft_within_single_pass_context(checkpoint);
                            if spec_step_requested && context_draft_cap == 0 {
                                tracing::debug!(
                                    arch = ?self.model.config.arch,
                                    spec = spec_path,
                                    checkpoint,
                                    split_kv_min_kv_span = dubu_kernels::kernels::attention::SPLIT_KV_MIN_KV_SPAN,
                                    "speculative verify disabled: context verify span reaches split-KV threshold"
                                );
                            }
                            if spec_step_requested && context_draft_cap > 0 {
                                let want_k = if params.speculative.draft_k() > 0 {
                                    params.speculative.draft_k()
                                } else if use_mtp {
                                    1
                                } else if use_npu_draft_source || use_draft_engine {
                                    self.npu.config.effective_draft_tokens()
                                } else if use_ngram && !use_self_draft {
                                    5
                                } else {
                                    3
                                };
                                let want_k = crate::spec::clamp_draft_k_for_model(
                                    self.model.config.arch,
                                    want_k,
                                );
                                let requested_max_draft = if using_ngram_spec
                                    && let Some(ctl) = adaptive_controller.as_ref()
                                {
                                    let cap = adaptive_ngram_max_k
                                        .min(remaining - 1)
                                        .min(MAX_SPEC_VERIFY_K - 1);
                                    ctl.draft_k(cap)
                                } else {
                                    want_k.min(remaining - 1).min(MAX_SPEC_VERIFY_K - 1)
                                };
                                let context_gate = crate::spec::context_safe_verify_draft(
                                    checkpoint,
                                    requested_max_draft,
                                );
                                let max_draft = context_gate.draft_k;
                                if context_gate.trimmed {
                                    tracing::debug!(
                                        arch = ?self.model.config.arch,
                                        spec = spec_path,
                                        checkpoint,
                                        requested_k = requested_max_draft,
                                        draft_k = max_draft,
                                        split_kv_min_kv_span = dubu_kernels::kernels::attention::SPLIT_KV_MIN_KV_SPAN,
                                        "speculative verify long-context gate: limiting draft horizon below split-KV threshold"
                                    );
                                }
                                let draft_t0 = Instant::now();
                                let mut record_npu_draft = false;
                                let mut draft: Vec<u32> = if use_mtp {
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
                                } else if let Some(ng) = using_ngram_spec
                                    .then(|| {
                                        let sam_prop = hybrid_sam
                                            .as_mut()
                                            .and_then(|s| s.propose(&all_tokens, max_draft));
                                        sam_prop.or_else(|| {
                                            if adaptive_controller.is_some() {
                                                ngram_draft_smart_capped(
                                                    &all_tokens,
                                                    max_draft,
                                                    MAX_SPEC_VERIFY_K - 1,
                                                )
                                            } else {
                                                ngram_draft_smart(&all_tokens, max_draft)
                                            }
                                        })
                                    })
                                    .flatten()
                                {
                                    record_npu_draft = self.npu.config.mode.allows_draft();
                                    ng
                                } else if use_self_draft {
                                    let draft_k = if params.speculative.draft_k() > 0 {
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

                                // Defense-in-depth: no verify pass may write a position whose
                                // batch-1 decode equivalent crosses the split-KV threshold.
                                let safe_draft_len =
                                    crate::spec::max_draft_within_single_pass_context(checkpoint);
                                if draft.len() > safe_draft_len {
                                    tracing::debug!(
                                        arch = ?self.model.config.arch,
                                        spec = spec_path,
                                        checkpoint,
                                        requested_k = draft.len(),
                                        draft_k = safe_draft_len,
                                        split_kv_min_kv_span = dubu_kernels::kernels::attention::SPLIT_KV_MIN_KV_SPAN,
                                        "speculative verify long-context gate: truncating draft below split-KV threshold"
                                    );
                                    draft.truncate(safe_draft_len);
                                }

                                if !draft.is_empty() {
                                    let spec_start_blk = checkpoint / kv.config.block_size.max(1);
                                    kv.mark_speculative_blocks(&seq, spec_start_blk, 1);
                                    draft_proposed += draft.len();
                                    let use_qwen4_verify_ckpts = has_recurrent
                                        && self.model.config.arch
                                            == dubu_models::models::ModelArch::Qwen4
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
                                    debug_assert!(
                                        crate::spec::verify_context_single_pass_safe(
                                            checkpoint,
                                            verify_seq.len()
                                        ),
                                        "speculative verify crossed split-KV threshold"
                                    );
                                    tracing::debug!(
                                        arch = ?self.model.config.arch,
                                        spec = spec_path,
                                        checkpoint,
                                        draft_k = draft.len(),
                                        verify_k = verify_seq.len(),
                                        "speculative verify step"
                                    );
                                    self.broadcast_cmd(&WorkerCommand::ForwardVerify {
                                        tokens: verify_seq.clone(),
                                        start_pos: cur_pos,
                                        k_return: verify_seq.len(),
                                        need_logits: false,
                                    })?;
                                    scratch.moe_spec_expert_budget = eff_moe_spec_budget;
                                    let verify_t0 =
                                        adaptive_controller.is_some().then(Instant::now);
                                    let verify_res: std::result::Result<(usize, u32), EngineError> =
                                        if use_ngram_stochastic {
                                            self.model
                                                .forward_verify_logits_last_k(
                                                    &verify_seq,
                                                    &mut kv,
                                                    &mut seq,
                                                    cur_pos,
                                                    &mut scratch,
                                                )
                                                .map(|rows| {
                                                    let target_dists: Vec<Vec<(u32, f32)>> = rows
                                                        .iter()
                                                        .map(|r| {
                                                            crate::engine::sampling::top_k_p_probs(
                                                                r,
                                                                params.temperature,
                                                                params.top_k,
                                                                params.top_p,
                                                            )
                                                        })
                                                        .collect();
                                                    let draft_probs = vec![1.0f32; draft.len()];
                                                    crate::engine::sampling::verify_speculative_stochastic(
                                                        &draft,
                                                        &draft_probs,
                                                        &target_dists,
                                                        &mut rng,
                                                    )
                                                })
                                                .map_err(Into::into)
                                        } else {
                                            let toks_res = if use_qwen4_verify_ckpts {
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
                                            toks_res
                                                .map(|target_toks| {
                                                    let mut accepted = 0usize;
                                                    while accepted < draft.len()
                                                        && target_toks[accepted] == draft[accepted]
                                                    {
                                                        accepted += 1;
                                                    }
                                                    (accepted, target_toks[accepted])
                                                })
                                                .map_err(Into::into)
                                        };
                                    scratch.moe_spec_expert_budget = None;
                                    let verify_cost_ratio = verify_t0.and_then(|t0| {
                                        (plain_decode_us_ema > 0.0).then(|| {
                                            (t0.elapsed().as_secs_f64() * 1.0e6
                                                / plain_decode_us_ema)
                                                as f32
                                        })
                                    });
                                    match verify_res {
                                        Ok((accepted, bonus_tok)) => {
                                            draft_accepted += accepted;
                                            if let Some(sam) = hybrid_sam.as_mut() {
                                                sam.record_outcome(draft.len(), accepted);
                                            }
                                            if let Some(ctl) = adaptive_controller.as_mut() {
                                                let prev_k = ctl.current_k();
                                                ctl.observe(
                                                    draft.len(),
                                                    accepted,
                                                    verify_cost_ratio,
                                                );
                                                if ctl.current_k() != prev_k {
                                                    tracing::debug!(
                                                        prev_k,
                                                        next_k = ctl.current_k(),
                                                        ema_accept = ctl.ema_accept(),
                                                        ema_verify_cost = ctl.ema_verify_cost(),
                                                        "adaptive ngram horizon updated"
                                                    );
                                                }
                                            }
                                            if record_npu_draft {
                                                let draft_us =
                                                    draft_t0.elapsed().as_micros() as u64;
                                                self.npu.record_draft_step(
                                                    draft.len(),
                                                    accepted,
                                                    draft_us,
                                                );
                                            }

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
                                                return Err(err);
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
                            if adaptive_controller.is_some() {
                                let plain_step_us = step_t0.elapsed().as_secs_f64() * 1.0e6;
                                plain_decode_us_ema = if plain_decode_us_ema == 0.0 {
                                    plain_step_us
                                } else {
                                    0.8 * plain_decode_us_ema + 0.2 * plain_step_us
                                };
                            }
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
                    kv_compression_ratio: kv_compress_session.as_ref().map(|s| {
                        s.compression_ratio()
                            .unwrap_or_else(|| s.estimated_ratio(prompt_len + generated.len()))
                    }),
                    npu: Some(self.npu.stats()),
                },
            ))
        })();

        kv.free_sequence(&mut seq);
        let _ = self.dev.reclaim_retired_staging();
        let reset_res = self.broadcast_cmd(&WorkerCommand::ResetKv);
        match result {
            Ok(out) => {
                reset_res?;
                Ok(out)
            }
            Err(err) => Err(err),
        }
    }
}
