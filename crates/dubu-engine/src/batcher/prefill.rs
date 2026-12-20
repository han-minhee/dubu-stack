use crate::{
    Engine, EngineError, GenerateParams, GenerationStats, LcgRng, Result, TokenEvent,
    sample_top_k_p,
};
use dubu_kv::{KvError, SequenceKv};
use dubu_models::{LoraRuntimeContext, MAX_SPEC_VERIFY_K, ModelArch, ModelError};
use serde::{Deserialize, Serialize};
use std::collections::VecDeque;
use std::sync::atomic::{AtomicBool, AtomicU64, AtomicUsize, Ordering};
use std::sync::{Arc, mpsc as std_mpsc};
use std::time::Instant;
use tokio::sync::{mpsc, oneshot};

#[allow(unused_imports)]
use super::decode::*;
#[allow(unused_imports)]
use super::*;

pub(super) enum PrefillStart {
    Started(Box<PrefillingSlot>),
    Deferred(PendingRequest),
    Finished,
}

pub(super) fn start_prefill(
    engine: &Engine,
    req: PendingRequest,
    has_active: bool,
    metrics: &BatcherMetrics,
) -> PrefillStart {
    if engine.model.dist.is_some() {
        metrics.total_errors.fetch_add(1, Ordering::Relaxed);
        let _ = req
            .reply_tx
            .send(Err(EngineError::Model(ModelError::Unsupported(
                "continuous batcher does not support distributed inference".into(),
            ))));
        return PrefillStart::Finished;
    }
    if pending_dropped_or_cancelled(&req) {
        metrics.total_cancelled.fetch_add(1, Ordering::Relaxed);
        let stats = build_stats(
            engine,
            req.prompt_ids.len(),
            0,
            0,
            0.0,
            0.0,
            0.0,
            Vec::new(),
        );
        let _ = req.reply_tx.send(Ok((Vec::new(), stats)));
        return PrefillStart::Finished;
    }
    if req.params.max_tokens == 0 {
        metrics.total_completed.fetch_add(1, Ordering::Relaxed);
        let stats = build_stats(
            engine,
            req.prompt_ids.len(),
            0,
            0,
            0.0,
            0.0,
            0.0,
            Vec::new(),
        );
        let _ = req.reply_tx.send(Ok((Vec::new(), stats)));
        return PrefillStart::Finished;
    }

    let vocab_size = engine.model.config.vocab_size;
    if vocab_size > 0
        && let Some(&bad_tok) = req.prompt_ids.iter().find(|&&t| (t as usize) >= vocab_size)
    {
        metrics.total_errors.fetch_add(1, Ordering::Relaxed);
        let _ = req.reply_tx.send(Err(EngineError::Kernel(
            dubu_kernels::KernelError::InvalidArg(format!(
                "prompt token id {bad_tok} out of vocab bounds (vocab_size={vocab_size})"
            )),
        )));
        return PrefillStart::Finished;
    }

    let adapter = match resolve_adapter_source(engine, req.params.lora_adapter.as_deref()) {
        Ok(a) => a,
        Err(e) => {
            metrics.total_errors.fetch_add(1, Ordering::Relaxed);
            let _ = req.reply_tx.send(Err(e));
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
        let _ = req.reply_tx.send(Err(EngineError::Kernel(
            dubu_kernels::KernelError::InvalidArg(format!(
                "prompt length {prompt_tokens} exceeds max context length {max_ctx}"
            )),
        )));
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
        let _ = req.reply_tx.send(Err(EngineError::Kernel(
            dubu_kernels::KernelError::InvalidArg(format!(
                "prompt length {prompt_tokens} exceeds max context length {max_len}"
            )),
        )));
        return PrefillStart::Finished;
    }

    let bs = kv.config.block_size.max(1);
    if has_active && kv.available_block_count() == 0 {
        metrics.total_kv_deferrals.fetch_add(1, Ordering::Relaxed);
        drop(kv);
        return PrefillStart::Deferred(PendingRequest {
            prompt_ids: if raw_prompt_empty { Vec::new() } else { prompt },
            params: req.params,
            stream_tx: req.stream_tx,
            cancel: req.cancel,
            reply_tx: req.reply_tx,
        });
    }

    let allow_prefix_cache = adapter == AdapterSource::None;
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
            return PrefillStart::Deferred(PendingRequest {
                prompt_ids: if raw_prompt_empty { Vec::new() } else { prompt },
                params: req.params,
                stream_tx: req.stream_tx,
                cancel: req.cancel,
                reply_tx: req.reply_tx,
            });
        }
        Err(e) => {
            kv.free_sequence(&mut seq);
            metrics.total_errors.fetch_add(1, Ordering::Relaxed);
            let _ = req.reply_tx.send(Err(e));
            return PrefillStart::Finished;
        }
    };

    let pos = reused.min(prompt.len().saturating_sub(1));
    if seq.seq_len > pos {
        kv.rollback(&mut seq, pos);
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
    PrefillStart::Started(Box::new(PrefillingSlot {
        seq,
        prompt,
        pos,
        prefix_reused_tokens: pos,
        q4_base_pos,
        q4_commit_pos,
        params: req.params,
        adapter,
        rng,
        stream_tx: req.stream_tx,
        cancel: req.cancel,
        reply_tx: Some(req.reply_tx),
        t_prefill,
    }))
}

pub(super) enum PrefillStep {
    Continue,
    Ready(Box<ActiveSlot>),
    Done,
}

pub(super) fn step_prefill_chunk(
    engine: &Engine,
    pf: &mut PrefillingSlot,
    run_all: bool,
    prefill_chunk_size: usize,
    metrics: &BatcherMetrics,
) -> PrefillStep {
    if prefill_dropped_or_cancelled(pf) {
        let mut kv = engine
            .kv
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        kv.free_sequence(&mut pf.seq);
        metrics.total_cancelled.fetch_add(1, Ordering::Relaxed);
        if let Some(reply) = pf.reply_tx.take() {
            let stats = build_stats(
                engine,
                pf.prompt.len(),
                pf.prefix_reused_tokens,
                0,
                0.0,
                0.0,
                0.0,
                Vec::new(),
            );
            let _ = reply.send(Ok((Vec::new(), stats)));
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
        if let Some(reply) = pf.reply_tx.take() {
            let _ = reply.send(Err(EngineError::Model(ModelError::Unsupported(format!(
                "LoRA adapter '{name}' was unloaded during generation"
            )))));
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
        prefill_chunk_size.min(scratch.max_batch).max(1)
    };
    let is_qwen4 = engine.model.config.arch == ModelArch::Qwen4;
    let has_recurrent = kv.config.layer_specs.iter().any(|s| s.is_recurrent);
    let allow_prefix_cache = pf.adapter == AdapterSource::None;

    loop {
        if prefill_dropped_or_cancelled(pf) {
            kv.free_sequence(&mut pf.seq);
            metrics.total_cancelled.fetch_add(1, Ordering::Relaxed);
            if let Some(reply) = pf.reply_tx.take() {
                let stats = build_stats(
                    engine,
                    pf.prompt.len(),
                    pf.prefix_reused_tokens,
                    0,
                    0.0,
                    0.0,
                    0.0,
                    Vec::new(),
                );
                let _ = reply.send(Ok((Vec::new(), stats)));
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
            if let Some(reply) = pf.reply_tx.take() {
                let _ = reply.send(Err(e.into()));
            }
            return PrefillStep::Done;
        }
        pf.pos = chunk_end;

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
            if let Some(reply) = pf.reply_tx.take() {
                let _ = reply.send(Err(e));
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
            if let Some(reply) = pf.reply_tx.take() {
                let _ = reply.send(Err(e));
            }
            return PrefillStep::Done;
        }

        if is_last {
            let first_tok = match engine.sample_next_token(&scratch, &pf.params, &mut pf.rng) {
                Ok(tok) => tok,
                Err(e) => {
                    kv.free_sequence(&mut pf.seq);
                    metrics.total_errors.fetch_add(1, Ordering::Relaxed);
                    if let Some(reply) = pf.reply_tx.take() {
                        let _ = reply.send(Err(e));
                    }
                    return PrefillStep::Done;
                }
            };

            if !has_recurrent && allow_prefix_cache {
                kv.commit_prefix_blocks(&mut pf.seq, &pf.prompt);
            }

            let ttft_ms = pf.t_prefill.elapsed().as_secs_f64() * 1000.0;
            let uncached_tokens = pf
                .prompt
                .len()
                .saturating_sub(pf.prefix_reused_tokens)
                .max(1);
            let prefill_tok_s = (uncached_tokens as f64) / (ttft_ms / 1000.0).max(1e-6);
            let stop_now = engine.tokenizer.is_stop_token(first_tok)
                || pf.params.stop_tokens.contains(&first_tok);
            let finished = stop_now || pf.params.max_tokens <= 1;
            let stream_closed = send_token(engine, &pf.stream_tx, first_tok, finished);
            let generated = vec![first_tok];
            let cancelled = stream_closed || is_cancelled(&pf.cancel);

            if finished || cancelled {
                kv.free_sequence(&mut pf.seq);
                if cancelled && !finished {
                    metrics.total_cancelled.fetch_add(1, Ordering::Relaxed);
                } else {
                    metrics.total_completed.fetch_add(1, Ordering::Relaxed);
                }
                if let Some(reply) = pf.reply_tx.take() {
                    let stats = build_stats(
                        engine,
                        pf.prompt.len(),
                        pf.prefix_reused_tokens,
                        generated.len(),
                        ttft_ms,
                        prefill_tok_s,
                        0.0,
                        Vec::new(),
                    );
                    let _ = reply.send(Ok((generated, stats)));
                }
                return PrefillStep::Done;
            }

            let now = Instant::now();
            let prompt_tokens = pf.prompt.len();
            return PrefillStep::Ready(Box::new(ActiveSlot {
                seq: std::mem::replace(&mut pf.seq, kv.new_sequence(&engine.dev)),
                prompt: std::mem::take(&mut pf.prompt),
                next_input_token: first_tok,
                generated,
                params: std::mem::take(&mut pf.params),
                adapter: std::mem::replace(&mut pf.adapter, AdapterSource::None),
                rng: std::mem::replace(&mut pf.rng, LcgRng::new(0)),
                stream_tx: pf.stream_tx.take(),
                cancel: pf.cancel.take(),
                reply_tx: pf.reply_tx.take().expect("checked reply_tx"),
                prompt_tokens,
                prefix_reused_tokens: pf.prefix_reused_tokens,
                ttft_ms,
                prefill_tok_s,
                decode_start: now,
                last_tok_time: now,
                itl_ms: Vec::new(),
            }));
        }

        if !run_all {
            return PrefillStep::Continue;
        }
    }
}
