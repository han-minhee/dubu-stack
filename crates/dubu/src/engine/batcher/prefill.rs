use crate::engine::samplers::{SampledToken, SamplerChain, TopLogprob, compute_raw_logprobs};
use crate::engine::{Engine, EngineError, LcgRng, sample_top_k_p};
use crate::grammar::{GrammarSession, VocabMaskIndex};
use crate::kv::KvError;
use crate::models::{ModelArch, ModelError};
use std::sync::atomic::Ordering;
use std::sync::{Arc, Mutex};
use std::time::Instant;

use super::scheduler::{PrefixHintIndex, hash_adapter_scope};
use super::*;

pub(super) enum PrefillStart {
    Started(Box<PrefillingSlot>),
    Deferred(Box<PendingRequest>),
    Finished,
}

#[allow(clippy::too_many_arguments)]
pub(super) fn start_prefill(
    engine: &Engine,
    req: PendingRequest,
    has_active: bool,
    max_batch: usize,
    vocab_mask_cache: &mut Option<Arc<VocabMaskIndex>>,
    prefix_hints: &mut PrefixHintIndex,
    metrics: &BatcherMetrics,
) -> PrefillStart {
    if engine.model.dist.is_some() {
        metrics.total_errors.fetch_add(1, Ordering::Relaxed);
        req.reply
            .send_err(EngineError::Model(ModelError::Unsupported(
                "continuous batcher does not support distributed inference".into(),
            )));
        return PrefillStart::Finished;
    }
    if pending_dropped_or_cancelled(&req) {
        metrics.total_cancelled.fetch_add(1, Ordering::Relaxed);
        let stats = build_stats(
            engine,
            req.prompt_ids.len(),
            0,
            req.already_generated.len(),
            0.0,
            0.0,
            0.0,
            Vec::new(),
            0,
            0,
            0,
            0,
        );
        req.reply.send_ok(SequenceOutput {
            tokens: req.already_generated,
            stats,
            token_logprobs: req.already_logprobs,
            prompt_logprobs: req.prompt_logprobs,
            choices: Vec::new(),
        });
        return PrefillStart::Finished;
    }
    let n_choices = req.params.n.max(1);
    if n_choices > max_batch {
        metrics.total_errors.fetch_add(1, Ordering::Relaxed);
        req.reply.send_err(EngineError::Kernel(
            crate::kernels::KernelError::InvalidArg(format!(
                "requested n={n_choices} exceeds batcher max_batch={max_batch}"
            )),
        ));
        return PrefillStart::Finished;
    }
    if req.params.max_tokens == 0 || req.already_generated.len() >= req.params.max_tokens {
        metrics.total_completed.fetch_add(1, Ordering::Relaxed);
        let stats = build_stats(
            engine,
            req.prompt_ids.len(),
            0,
            req.already_generated.len(),
            0.0,
            0.0,
            0.0,
            Vec::new(),
            0,
            0,
            0,
            0,
        );
        let choices = vec![req.already_generated.clone(); n_choices];
        req.reply.send_ok(SequenceOutput {
            tokens: req.already_generated,
            stats,
            token_logprobs: req.already_logprobs,
            prompt_logprobs: req.prompt_logprobs,
            choices,
        });
        return PrefillStart::Finished;
    }

    let vocab_size = engine.model.config.vocab_size;
    if vocab_size > 0
        && let Some(&bad_tok) = req.prompt_ids.iter().find(|&&t| (t as usize) >= vocab_size)
    {
        metrics.total_errors.fetch_add(1, Ordering::Relaxed);
        req.reply.send_err(EngineError::Kernel(
            crate::kernels::KernelError::InvalidArg(format!(
                "prompt token id {bad_tok} out of vocab bounds (vocab_size={vocab_size})"
            )),
        ));
        return PrefillStart::Finished;
    }

    let grammar = if let Some(ref spec) = req.params.grammar {
        let vocab = vocab_mask_cache
            .get_or_insert_with(|| build_vocab_mask_index(engine))
            .clone();
        match GrammarSession::new(spec, vocab, eos_token_ids(engine, &req.params)) {
            Ok(g) => Some(g),
            Err(e) => {
                metrics.total_errors.fetch_add(1, Ordering::Relaxed);
                req.reply
                    .send_err(EngineError::Model(ModelError::Unsupported(format!(
                        "invalid grammar constraint: {e}"
                    ))));
                return PrefillStart::Finished;
            }
        }
    } else {
        None
    };

    let adapter = match resolve_adapter_source(engine, req.params.lora_adapter.as_deref()) {
        Ok(a) => a,
        Err(e) => {
            metrics.total_errors.fetch_add(1, Ordering::Relaxed);
            req.reply.send_err(e);
            return PrefillStart::Finished;
        }
    };

    let raw_prompt_empty = req.prompt_ids.is_empty();
    let prompt: Vec<u32> = if raw_prompt_empty {
        vec![engine.tokenizer.bos_token_id.unwrap_or(0)]
    } else {
        req.prompt_ids
    };
    let prompt_tokens = prompt.len();
    let max_ctx = engine.max_context_len();
    if prompt_tokens > max_ctx {
        metrics.total_errors.fetch_add(1, Ordering::Relaxed);
        req.reply.send_err(EngineError::Kernel(
            crate::kernels::KernelError::InvalidArg(format!(
                "prompt length {prompt_tokens} exceeds max context length {max_ctx}"
            )),
        ));
        return PrefillStart::Finished;
    }

    let t_prefill = Instant::now();
    let mut kv = engine
        .kv
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner);
    let max_len = kv.config.max_blocks * kv.config.block_size;
    if prompt_tokens > max_len {
        metrics.total_errors.fetch_add(1, Ordering::Relaxed);
        req.reply.send_err(EngineError::Kernel(
            crate::kernels::KernelError::InvalidArg(format!(
                "prompt length {prompt_tokens} exceeds max context length {max_len}"
            )),
        ));
        return PrefillStart::Finished;
    }

    let bs = kv.config.block_size.max(1);
    if has_active && kv.available_block_count() == 0 {
        metrics.total_kv_deferrals.fetch_add(1, Ordering::Relaxed);
        drop(kv);
        return PrefillStart::Deferred(Box::new(PendingRequest {
            prompt_ids: if raw_prompt_empty { Vec::new() } else { prompt },
            already_generated: req.already_generated,
            already_logprobs: req.already_logprobs,
            prompt_logprobs: req.prompt_logprobs,
            params: req.params,
            stream_tx: req.stream_tx,
            cancel: req.cancel,
            reply: req.reply,
            enqueued_at: req.enqueued_at,
            is_resume: req.is_resume,
        }));
    }

    let allow_prefix_cache = adapter == AdapterSource::None;
    let adapter_scope = match &adapter {
        AdapterSource::None => 0,
        AdapterSource::Dynamic(n) | AdapterSource::Model(n) => hash_adapter_scope(Some(n)),
    };
    if !raw_prompt_empty {
        metrics
            .total_prefix_lookup_tokens
            .fetch_add(prompt_tokens as u64, Ordering::Relaxed);
    }

    let mut seq = kv.new_sequence(&engine.dev);
    let reused = match engine.try_reuse_prefix(
        &mut kv,
        &mut seq,
        if raw_prompt_empty { &[] } else { &prompt },
        allow_prefix_cache,
    ) {
        Ok(r) => r,
        Err(EngineError::Kv(KvError::OutOfBlocks { .. })) if has_active => {
            kv.free_sequence(&mut seq);
            metrics.total_kv_deferrals.fetch_add(1, Ordering::Relaxed);
            drop(kv);
            return PrefillStart::Deferred(Box::new(PendingRequest {
                prompt_ids: if raw_prompt_empty { Vec::new() } else { prompt },
                already_generated: req.already_generated,
                already_logprobs: req.already_logprobs,
                prompt_logprobs: req.prompt_logprobs,
                params: req.params,
                stream_tx: req.stream_tx,
                cancel: req.cancel,
                reply: req.reply,
                enqueued_at: req.enqueued_at,
                is_resume: req.is_resume,
            }));
        }
        Err(e) => {
            kv.free_sequence(&mut seq);
            metrics.total_errors.fetch_add(1, Ordering::Relaxed);
            req.reply.send_err(e);
            return PrefillStart::Finished;
        }
    };

    let pos = reused.min(prompt.len().saturating_sub(1));
    if seq.seq_len > pos {
        kv.rollback(&mut seq, pos);
    }
    if allow_prefix_cache && !raw_prompt_empty {
        prefix_hints.record_prefix(adapter_scope, &prompt, bs);
    }

    let is_qwen4 = engine.model.config.arch == ModelArch::Qwen4;
    let q4_commit_pos = if is_qwen4 && allow_prefix_cache && !raw_prompt_empty {
        (prompt.len() / bs) * bs
    } else {
        0
    };
    let q4_base_pos = if is_qwen4 && allow_prefix_cache && reused == 0 && q4_commit_pos >= 2560 {
        (2048 / bs) * bs
    } else {
        0
    };

    metrics.total_admitted.fetch_add(1, Ordering::Relaxed);
    if pos > 0 {
        metrics
            .total_prefix_reused_tokens
            .fetch_add(pos as u64, Ordering::Relaxed);
    }

    let rng = LcgRng::new(req.params.seed);
    let mut sampler = SamplerChain::new(
        req.params.sampler.clone(),
        req.params.temperature,
        req.params.top_k,
        req.params.top_p,
    );
    sampler.resolve_dry_breakers(&engine.tokenizer);

    PrefillStart::Started(Box::new(PrefillingSlot {
        seq,
        prompt,
        already_generated: req.already_generated,
        already_logprobs: req.already_logprobs,
        prompt_logprobs: req.prompt_logprobs,
        pos,
        prefix_reused_tokens: pos,
        allow_prefix_recheck: allow_prefix_cache && !raw_prompt_empty && pos == 0,
        q4_base_pos,
        q4_commit_pos,
        params: req.params,
        adapter,
        rng,
        sampler,
        grammar,
        stream_tx: req.stream_tx,
        cancel: req.cancel,
        reply: Some(req.reply),
        t_prefill,
        enqueued_at: req.enqueued_at,
        is_resume: req.is_resume,
    }))
}

pub(super) enum PrefillStep {
    Continue,
    Ready(Vec<ActiveSlot>),
    Done,
}

pub(super) fn step_prefill_chunk(
    engine: &Engine,
    pf: &mut PrefillingSlot,
    run_all: bool,
    budget_tokens: usize,
    prefix_hints: &mut PrefixHintIndex,
    metrics: &BatcherMetrics,
) -> PrefillStep {
    if prefill_dropped_or_cancelled(pf) {
        let mut kv = engine
            .kv
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        kv.free_sequence(&mut pf.seq);
        metrics.total_cancelled.fetch_add(1, Ordering::Relaxed);
        if let Some(reply) = pf.reply.take() {
            let stats = build_stats(
                engine,
                pf.prompt.len(),
                pf.prefix_reused_tokens,
                pf.already_generated.len(),
                0.0,
                0.0,
                0.0,
                Vec::new(),
                0,
                0,
                0,
                0,
            );
            reply.send_ok(SequenceOutput {
                tokens: std::mem::take(&mut pf.already_generated),
                stats,
                token_logprobs: std::mem::take(&mut pf.already_logprobs),
                prompt_logprobs: std::mem::take(&mut pf.prompt_logprobs),
                choices: Vec::new(),
            });
        }
        return PrefillStep::Done;
    }

    let dyn_guard = engine
        .dynamic_lora
        .read()
        .unwrap_or_else(std::sync::PoisonError::into_inner);
    if let AdapterSource::Dynamic(ref name) = pf.adapter
        && dyn_guard.get(name).is_none()
    {
        drop(dyn_guard);
        let mut kv = engine
            .kv
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        kv.free_sequence(&mut pf.seq);
        metrics.total_errors.fetch_add(1, Ordering::Relaxed);
        if let Some(reply) = pf.reply.take() {
            reply.send_err(EngineError::Model(ModelError::Unsupported(format!(
                "LoRA adapter '{name}' was unloaded during generation"
            ))));
        }
        return PrefillStep::Done;
    }

    let mut kv = engine
        .kv
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner);
    let mut scratch = engine
        .scratch
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner);

    let max_step = if run_all {
        scratch.max_batch.max(1)
    } else {
        budget_tokens.min(scratch.max_batch).max(1)
    };
    let max_len = kv.config.max_blocks * kv.config.block_size;
    let is_qwen4 = engine.model.config.arch == ModelArch::Qwen4;
    let has_recurrent = kv.config.layer_specs.iter().any(|s| s.is_recurrent);
    let allow_prefix_cache = pf.adapter == AdapterSource::None;

    // Lazy prefix re-check right before this slot's first prefill chunk so concurrent bursts
    // sharing a common prefix immediately hit KV blocks committed by earlier slots in the burst.
    if pf.allow_prefix_recheck && pf.pos == 0 && pf.seq.seq_len == 0 {
        pf.allow_prefix_recheck = false;
        if let Ok(reused) = engine.try_reuse_prefix(&mut kv, &mut pf.seq, &pf.prompt, true) {
            let new_pos = reused.min(pf.prompt.len().saturating_sub(1));
            if pf.seq.seq_len > new_pos {
                kv.rollback(&mut pf.seq, new_pos);
            }
            if new_pos > 0 {
                pf.pos = new_pos;
                pf.prefix_reused_tokens = new_pos;
                metrics
                    .total_prefix_reused_tokens
                    .fetch_add(new_pos as u64, Ordering::Relaxed);
                if is_qwen4 {
                    pf.q4_base_pos = 0;
                }
            }
        }
    }

    loop {
        if prefill_dropped_or_cancelled(pf) {
            kv.free_sequence(&mut pf.seq);
            metrics.total_cancelled.fetch_add(1, Ordering::Relaxed);
            if let Some(reply) = pf.reply.take() {
                let stats = build_stats(
                    engine,
                    pf.prompt.len(),
                    pf.prefix_reused_tokens,
                    pf.already_generated.len(),
                    0.0,
                    0.0,
                    0.0,
                    Vec::new(),
                    0,
                    0,
                    0,
                    0,
                );
                reply.send_ok(SequenceOutput {
                    tokens: std::mem::take(&mut pf.already_generated),
                    stats,
                    token_logprobs: std::mem::take(&mut pf.already_logprobs),
                    prompt_logprobs: std::mem::take(&mut pf.prompt_logprobs),
                    choices: Vec::new(),
                });
            }
            return PrefillStep::Done;
        }

        let mut chunk_end = (pf.pos + max_step).min(pf.prompt.len());
        if pf.q4_base_pos > pf.pos && chunk_end > pf.q4_base_pos {
            chunk_end = pf.q4_base_pos;
        }
        if pf.q4_commit_pos > pf.pos && chunk_end > pf.q4_commit_pos {
            chunk_end = pf.q4_commit_pos;
        }
        let kv_start_pos = pf.seq.seq_len;
        let is_last = chunk_end == pf.prompt.len();
        let ctx = single_lora_ctx(&pf.adapter, &dyn_guard, &engine.model.lora);

        if let Err(e) = engine.model.forward_tokens_gpu_with_lora(
            &pf.prompt[pf.pos..chunk_end],
            &mut kv,
            &mut pf.seq,
            kv_start_pos,
            &mut scratch,
            is_last,
            ctx,
        ) {
            kv.free_sequence(&mut pf.seq);
            metrics.total_errors.fetch_add(1, Ordering::Relaxed);
            if let Some(reply) = pf.reply.take() {
                reply.send_err(e.into());
            }
            return PrefillStep::Done;
        }
        pf.pos = chunk_end;

        // Progressively publish completed full prefix blocks after each chunk so waiting slots
        // sharing this prefix can reuse them immediately without waiting for full prompt end.
        if !is_last && !has_recurrent && allow_prefix_cache {
            kv.commit_prefix_blocks(&mut pf.seq, &pf.prompt[..pf.pos]);
            prefix_hints.record_prefix(0, &pf.prompt[..pf.pos], kv.config.block_size);
        }

        if is_qwen4
            && allow_prefix_cache
            && pf.q4_base_pos > pf.prefix_reused_tokens
            && pf.pos == pf.q4_base_pos
            && let Err(e) = engine.save_qwen4_prefix_snapshot(
                &mut kv,
                &mut pf.seq,
                &pf.prompt,
                pf.q4_base_pos,
                true,
            )
        {
            kv.free_sequence(&mut pf.seq);
            metrics.total_errors.fetch_add(1, Ordering::Relaxed);
            if let Some(reply) = pf.reply.take() {
                reply.send_err(e);
            }
            return PrefillStep::Done;
        }
        if is_qwen4
            && allow_prefix_cache
            && pf.q4_commit_pos > pf.prefix_reused_tokens
            && pf.pos == pf.q4_commit_pos
            && let Err(e) = engine.save_qwen4_prefix_snapshot(
                &mut kv,
                &mut pf.seq,
                &pf.prompt,
                pf.q4_commit_pos,
                false,
            )
        {
            kv.free_sequence(&mut pf.seq);
            metrics.total_errors.fetch_add(1, Ordering::Relaxed);
            if let Some(reply) = pf.reply.take() {
                reply.send_err(e);
            }
            return PrefillStep::Done;
        }

        if is_last {
            // Optional prompt logprobs computed directly on a clean temporary sequence when requested.
            let prompt_lps =
                if pf.params.prompt_logprobs > 0 && !pf.is_resume && pf.prompt.len() > 1 {
                    let top_k = pf.params.prompt_logprobs;
                    let mut scores: Vec<Option<TopLogprob>> = Vec::with_capacity(pf.prompt.len());
                    scores.push(None); // BOS/first token has no preceding context.
                    let mut score_seq = kv.new_sequence(&engine.dev);
                    let score_res = (|| -> Result<()> {
                        kv.ensure_capacity(&engine.dev, &mut score_seq, pf.prompt.len())?;
                        for step in 0..(pf.prompt.len() - 1) {
                            engine.model.forward_tokens_gpu_with_lora(
                                &[pf.prompt[step]],
                                &mut kv,
                                &mut score_seq,
                                step,
                                &mut scratch,
                                true,
                                ctx,
                            )?;
                            let logits = engine.model.read_logits(&scratch)?;
                            let target = pf.prompt[step + 1];
                            let (lp, _top) = compute_raw_logprobs(&logits, target, top_k.min(1));
                            scores.push(Some(TopLogprob {
                                token_id: target,
                                logprob: lp,
                            }));
                        }
                        Ok(())
                    })();
                    kv.free_sequence(&mut score_seq);
                    if score_res.is_ok() {
                        // Re-run final logits for sampling after scratch reuse.
                        let last_tok = *pf.prompt.last().unwrap();
                        let last_pos = pf.seq.seq_len.saturating_sub(1);
                        kv.rollback(&mut pf.seq, last_pos);
                        if let Err(e) = engine.model.forward_tokens_gpu_with_lora(
                            &[last_tok],
                            &mut kv,
                            &mut pf.seq,
                            last_pos,
                            &mut scratch,
                            true,
                            ctx,
                        ) {
                            kv.free_sequence(&mut pf.seq);
                            metrics.total_errors.fetch_add(1, Ordering::Relaxed);
                            if let Some(reply) = pf.reply.take() {
                                reply.send_err(e.into());
                            }
                            return PrefillStep::Done;
                        }
                    }
                    scores
                } else {
                    std::mem::take(&mut pf.prompt_logprobs)
                };

            let first_sampled = if uses_default_sampling(&pf.params) {
                match engine.sample_next_token(&scratch, &pf.params, &mut pf.rng) {
                    Ok(tok) => SampledToken {
                        token_id: tok,
                        logprob: 0.0,
                        top_logprobs: Vec::new(),
                    },
                    Err(e) => {
                        kv.free_sequence(&mut pf.seq);
                        metrics.total_errors.fetch_add(1, Ordering::Relaxed);
                        if let Some(reply) = pf.reply.take() {
                            reply.send_err(e);
                        }
                        return PrefillStep::Done;
                    }
                }
            } else {
                let raw_logits = match engine.model.read_logits(&scratch) {
                    Ok(l) => l,
                    Err(e) => {
                        kv.free_sequence(&mut pf.seq);
                        metrics.total_errors.fetch_add(1, Ordering::Relaxed);
                        if let Some(reply) = pf.reply.take() {
                            reply.send_err(e.into());
                        }
                        return PrefillStep::Done;
                    }
                };
                match pf.sampler.sample(
                    &raw_logits,
                    &pf.prompt,
                    &mut pf.rng,
                    pf.grammar.as_ref(),
                    pf.params.logprobs,
                    pf.params.top_logprobs,
                ) {
                    Ok(s) => s,
                    Err(e) => {
                        kv.free_sequence(&mut pf.seq);
                        metrics.total_errors.fetch_add(1, Ordering::Relaxed);
                        if let Some(reply) = pf.reply.take() {
                            reply.send_err(EngineError::Model(ModelError::Unsupported(format!(
                                "grammar sampling failed: {e}"
                            ))));
                        }
                        return PrefillStep::Done;
                    }
                }
            };

            if !has_recurrent && allow_prefix_cache {
                kv.commit_prefix_blocks(&mut pf.seq, &pf.prompt);
                prefix_hints.record_prefix(0, &pf.prompt, kv.config.block_size);
            }

            let first_tok = first_sampled.token_id;
            let ttft_ms = pf.t_prefill.elapsed().as_secs_f64() * 1000.0;
            if !pf.is_resume {
                metrics.ttft_histogram.observe_ms(ttft_ms);
            }
            let uncached_tokens = pf
                .prompt
                .len()
                .saturating_sub(pf.prefix_reused_tokens)
                .max(1);
            let prefill_tok_s = (uncached_tokens as f64) / (ttft_ms / 1000.0).max(1e-6);

            let n_choices = pf.params.n.max(1);
            if n_choices > 1 && !pf.is_resume {
                let mut group_slots = Vec::with_capacity(n_choices);
                let grp = Arc::new(Mutex::new(ChoiceGroup {
                    remaining: n_choices,
                    choices: vec![Vec::new(); n_choices],
                    choice_logprobs: vec![Vec::new(); n_choices],
                    prompt_logprobs: prompt_lps.clone(),
                    reply: pf.reply.take(),
                    primary_stats: None,
                }));

                // Choice 0 reuses the already-prefilled sequence.
                let base_prompt = pf.prompt.clone();
                let base_params = pf.params.clone();
                let base_adapter = pf.adapter.clone();
                let base_grammar = pf.grammar.clone();
                let base_seq = std::mem::replace(&mut pf.seq, kv.new_sequence(&engine.dev));
                let mut g0 = base_grammar.clone();
                if let Some(ref mut gr) = g0 {
                    let _ = gr.accept_token(first_tok);
                }
                let stop0 = engine.tokenizer.is_stop_token(first_tok)
                    || base_params.stop_tokens.contains(&first_tok);
                let finished0 = stop0 || base_params.max_tokens <= 1;
                let stream_closed0 = send_token(engine, &pf.stream_tx, first_tok, finished0);
                let now = Instant::now();
                let slot0 = ActiveSlot {
                    seq: base_seq,
                    prompt: base_prompt.clone(),
                    next_input_token: first_tok,
                    generated: vec![first_tok],
                    token_logprobs: if base_params.logprobs || base_params.top_logprobs > 0 {
                        vec![first_sampled.clone()]
                    } else {
                        Vec::new()
                    },
                    prompt_logprobs: Vec::new(),
                    params: base_params.clone(),
                    adapter: base_adapter.clone(),
                    rng: std::mem::replace(&mut pf.rng, LcgRng::new(0)),
                    sampler: pf.sampler.clone(),
                    grammar: g0,
                    stream_tx: if finished0 || stream_closed0 {
                        None
                    } else {
                        pf.stream_tx.take()
                    },
                    cancel: pf.cancel.clone(),
                    reply: None,
                    choice_idx: 0,
                    choice_group: Some(Arc::clone(&grp)),
                    prompt_tokens: base_prompt.len(),
                    prefix_reused_tokens: pf.prefix_reused_tokens,
                    ttft_ms,
                    prefill_tok_s,
                    decode_start: now,
                    last_tok_time: now,
                    enqueued_at: pf.enqueued_at,
                    itl_ms: Vec::new(),
                    kv_compactions: 0,
                    kv_tokens_evicted: 0,
                    draft_proposed: 0,
                    draft_accepted: 0,
                    adaptive_k: None,
                };
                let mut ready_slots = Vec::with_capacity(n_choices);
                let mut early_done = Vec::new();
                if finished0 || stream_closed0 {
                    early_done.push(slot0);
                } else {
                    ready_slots.push(slot0);
                }

                // Sibling choices 1..n share pinned prefix blocks zero-copy via `prepare_for_tokens`.
                for k in 1..n_choices {
                    let mut sib_seq = kv.new_sequence(&engine.dev);
                    let sib_reused = if !has_recurrent && allow_prefix_cache {
                        kv.prepare_for_tokens(&engine.dev, &mut sib_seq, &base_prompt)
                            .unwrap_or(0)
                    } else {
                        0
                    };
                    let start_pos = sib_reused.min(base_prompt.len().saturating_sub(1));
                    if sib_seq.seq_len > start_pos {
                        kv.rollback(&mut sib_seq, start_pos);
                    }
                    let mut sib_rng = LcgRng::new(base_params.seed.wrapping_add(k as u64));
                    let mut sib_sampler = SamplerChain::new(
                        base_params.sampler.clone(),
                        base_params.temperature,
                        base_params.top_k,
                        base_params.top_p,
                    );
                    sib_sampler.resolve_dry_breakers(&engine.tokenizer);
                    let mut sib_grammar = base_grammar.clone();
                    let sib_ctx = single_lora_ctx(&base_adapter, &dyn_guard, &engine.model.lora);
                    if kv
                        .ensure_capacity(&engine.dev, &mut sib_seq, base_prompt.len())
                        .is_err()
                        || engine
                            .model
                            .forward_tokens_gpu_with_lora(
                                &base_prompt[start_pos..],
                                &mut kv,
                                &mut sib_seq,
                                start_pos,
                                &mut scratch,
                                true,
                                sib_ctx,
                            )
                            .is_err()
                    {
                        kv.free_sequence(&mut sib_seq);
                        let mut g = grp
                            .lock()
                            .unwrap_or_else(std::sync::PoisonError::into_inner);
                        g.remaining = g.remaining.saturating_sub(1);
                        continue;
                    }
                    let raw_logits = engine.model.read_logits(&scratch).unwrap_or_default();
                    let sib_sampled = if uses_default_sampling(&base_params) {
                        let tok = if base_params.temperature <= 0.0 {
                            cpu_argmax(&raw_logits)
                        } else {
                            sample_top_k_p(
                                &raw_logits,
                                base_params.temperature,
                                base_params.top_k,
                                base_params.top_p,
                                &mut sib_rng,
                            )
                        };
                        SampledToken {
                            token_id: tok,
                            logprob: 0.0,
                            top_logprobs: Vec::new(),
                        }
                    } else {
                        sib_sampler
                            .sample(
                                &raw_logits,
                                &base_prompt,
                                &mut sib_rng,
                                sib_grammar.as_ref(),
                                base_params.logprobs,
                                base_params.top_logprobs,
                            )
                            .unwrap_or(SampledToken {
                                token_id: 0,
                                logprob: 0.0,
                                top_logprobs: Vec::new(),
                            })
                    };
                    let sib_tok = sib_sampled.token_id;
                    if let Some(ref mut gr) = sib_grammar {
                        let _ = gr.accept_token(sib_tok);
                    }
                    let sib_stop = engine.tokenizer.is_stop_token(sib_tok)
                        || base_params.stop_tokens.contains(&sib_tok)
                        || base_params.max_tokens <= 1;
                    let sib_slot = ActiveSlot {
                        seq: sib_seq,
                        prompt: base_prompt.clone(),
                        next_input_token: sib_tok,
                        generated: vec![sib_tok],
                        token_logprobs: if base_params.logprobs || base_params.top_logprobs > 0 {
                            vec![sib_sampled]
                        } else {
                            Vec::new()
                        },
                        prompt_logprobs: Vec::new(),
                        params: base_params.clone(),
                        adapter: base_adapter.clone(),
                        rng: sib_rng,
                        sampler: sib_sampler,
                        grammar: sib_grammar,
                        stream_tx: None,
                        cancel: pf.cancel.clone(),
                        reply: None,
                        choice_idx: k,
                        choice_group: Some(Arc::clone(&grp)),
                        prompt_tokens: base_prompt.len(),
                        prefix_reused_tokens: sib_reused,
                        ttft_ms,
                        prefill_tok_s,
                        decode_start: now,
                        last_tok_time: now,
                        enqueued_at: pf.enqueued_at,
                        itl_ms: Vec::new(),
                        kv_compactions: 0,
                        kv_tokens_evicted: 0,
                        draft_proposed: 0,
                        draft_accepted: 0,
                        adaptive_k: None,
                    };
                    if sib_stop {
                        early_done.push(sib_slot);
                    } else {
                        ready_slots.push(sib_slot);
                    }
                }

                for mut done_slot in early_done {
                    kv.free_sequence(&mut done_slot.seq);
                    finish_slot_output(done_slot, engine);
                }
                drop(scratch);
                drop(kv);
                drop(dyn_guard);
                if ready_slots.is_empty() {
                    metrics.total_completed.fetch_add(1, Ordering::Relaxed);
                    return PrefillStep::Done;
                }
                group_slots.extend(ready_slots);
                return PrefillStep::Ready(group_slots);
            }

            // Single choice (`n == 1`) path (also handles resumed streaming preemption cleanly).
            let mut generated = std::mem::take(&mut pf.already_generated);
            let mut token_logprobs = std::mem::take(&mut pf.already_logprobs);
            generated.push(first_tok);
            if pf.params.logprobs || pf.params.top_logprobs > 0 {
                token_logprobs.push(first_sampled);
            }

            if let Some(ref mut g) = pf.grammar {
                let _ = g.accept_token(first_tok);
            }

            let mut stop_now = engine.tokenizer.is_stop_token(first_tok)
                || pf.params.stop_tokens.contains(&first_tok);
            let mut finished = stop_now || generated.len() >= pf.params.max_tokens;
            let mut stream_closed = send_token(engine, &pf.stream_tx, first_tok, finished);
            let mut next_input_token = first_tok;

            // Immediate jump-forward right after first sampled token when deterministic.
            // Feeds `[prev_tok, ff[0..take-1]]` into KV and sets `next_input_token = ff[take-1]`
            // so the next decode step processes the last jump-forwarded token exactly once.
            if !finished
                && !stream_closed
                && let Some(ref mut g) = pf.grammar
            {
                let ff = g.fast_forward_tokens();
                if !ff.is_empty() {
                    let room = pf.params.max_tokens.saturating_sub(generated.len());
                    let kv_room = max_len.saturating_sub(pf.seq.seq_len);
                    let take = ff.len().min(room).min(kv_room);
                    if take > 0 {
                        let ff_slice = &ff[..take];
                        let ff_start = pf.seq.seq_len;
                        let mut feed = Vec::with_capacity(take);
                        feed.push(next_input_token);
                        feed.extend_from_slice(&ff_slice[..take - 1]);
                        let ff_ctx = single_lora_ctx(&pf.adapter, &dyn_guard, &engine.model.lora);
                        if kv
                            .ensure_capacity(&engine.dev, &mut pf.seq, ff_start + feed.len())
                            .is_ok()
                            && engine
                                .model
                                .forward_tokens_gpu_with_lora(
                                    &feed,
                                    &mut kv,
                                    &mut pf.seq,
                                    ff_start,
                                    &mut scratch,
                                    false,
                                    ff_ctx,
                                )
                                .is_ok()
                        {
                            metrics
                                .total_jump_forward_tokens
                                .fetch_add(take as u64, Ordering::Relaxed);
                            for &ftok in ff_slice {
                                let _ = g.accept_token(ftok);
                                generated.push(ftok);
                                if pf.params.logprobs || pf.params.top_logprobs > 0 {
                                    token_logprobs.push(SampledToken {
                                        token_id: ftok,
                                        logprob: 0.0,
                                        top_logprobs: Vec::new(),
                                    });
                                }
                                let is_s = engine.tokenizer.is_stop_token(ftok)
                                    || pf.params.stop_tokens.contains(&ftok);
                                let is_f = is_s || generated.len() >= pf.params.max_tokens;
                                if send_token(engine, &pf.stream_tx, ftok, is_f) {
                                    stream_closed = true;
                                }
                                next_input_token = ftok;
                                if is_f {
                                    stop_now = is_s;
                                    finished = true;
                                    break;
                                }
                            }
                        }
                    }
                }
            }

            let cancelled = stream_closed || is_cancelled(&pf.cancel);
            if finished || cancelled {
                kv.free_sequence(&mut pf.seq);
                if cancelled && !finished {
                    metrics.total_cancelled.fetch_add(1, Ordering::Relaxed);
                } else {
                    metrics.total_completed.fetch_add(1, Ordering::Relaxed);
                }
                if let Some(reply) = pf.reply.take() {
                    let stats = build_stats(
                        engine,
                        pf.prompt.len(),
                        pf.prefix_reused_tokens,
                        generated.len(),
                        ttft_ms,
                        prefill_tok_s,
                        0.0,
                        Vec::new(),
                        0,
                        0,
                        0,
                        0,
                    );
                    let choices = vec![generated.clone()];
                    reply.send_ok(SequenceOutput {
                        tokens: generated,
                        stats,
                        token_logprobs,
                        prompt_logprobs: prompt_lps,
                        choices,
                    });
                }
                let _ = stop_now;
                return PrefillStep::Done;
            }

            let now = Instant::now();
            let prompt_tokens = pf.prompt.len();
            return PrefillStep::Ready(vec![ActiveSlot {
                seq: std::mem::replace(&mut pf.seq, kv.new_sequence(&engine.dev)),
                prompt: std::mem::take(&mut pf.prompt),
                next_input_token,
                generated,
                token_logprobs,
                prompt_logprobs: prompt_lps,
                params: std::mem::take(&mut pf.params),
                adapter: std::mem::replace(&mut pf.adapter, AdapterSource::None),
                rng: std::mem::replace(&mut pf.rng, LcgRng::new(0)),
                sampler: std::mem::replace(
                    &mut pf.sampler,
                    SamplerChain::new(Default::default(), 0.0, 0, 1.0),
                ),
                grammar: pf.grammar.take(),
                stream_tx: pf.stream_tx.take(),
                cancel: pf.cancel.take(),
                reply: pf.reply.take(),
                choice_idx: 0,
                choice_group: None,
                prompt_tokens,
                prefix_reused_tokens: pf.prefix_reused_tokens,
                ttft_ms,
                prefill_tok_s,
                decode_start: now,
                last_tok_time: now,
                enqueued_at: pf.enqueued_at,
                itl_ms: Vec::new(),
                kv_compactions: 0,
                kv_tokens_evicted: 0,
                draft_proposed: 0,
                draft_accepted: 0,
                adaptive_k: None,
            }]);
        }

        if !run_all {
            return PrefillStep::Continue;
        }
    }
}
