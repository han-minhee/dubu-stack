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
use super::prefill::*;
#[allow(unused_imports)]
use super::*;

pub(super) fn worker_loop(
    engine: Arc<Engine>,
    rx: std_mpsc::Receiver<PendingRequest>,
    max_batch: usize,
    prefill_chunk_size: usize,
    metrics: Arc<BatcherMetrics>,
) {
    let mut pending: VecDeque<PendingRequest> = VecDeque::new();
    let mut prefilling: Option<PrefillingSlot> = None;
    let mut active: Vec<ActiveSlot> = Vec::new();
    let mut disconnected = false;

    loop {
        if active.is_empty() && prefilling.is_none() && pending.is_empty() {
            if disconnected {
                break;
            }
            match rx.recv() {
                Ok(first) => {
                    pending.push_back(first);
                    while let Ok(more) = rx.try_recv() {
                        pending.push_back(more);
                    }
                }
                Err(_) => break,
            }
        } else if !disconnected {
            loop {
                match rx.try_recv() {
                    Ok(more) => pending.push_back(more),
                    Err(std_mpsc::TryRecvError::Empty) => break,
                    Err(std_mpsc::TryRecvError::Disconnected) => {
                        disconnected = true;
                        break;
                    }
                }
            }
        }

        prune_pending_cancelled(&engine, &mut pending, &metrics);
        prune_cancelled(&engine, &mut active, &metrics);

        if prefilling.is_none()
            && active.len() < max_batch
            && let Some(req) = pending.pop_front()
        {
            metrics.queued_requests.fetch_sub(1, Ordering::Relaxed);
            let admit_panic = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
                start_prefill(&engine, req, !active.is_empty(), &metrics)
            }));
            match admit_panic {
                Ok(PrefillStart::Started(pf)) => {
                    prefilling = Some(*pf);
                }
                Ok(PrefillStart::Deferred(req)) => {
                    metrics.queued_requests.fetch_add(1, Ordering::Relaxed);
                    pending.push_front(req);
                }
                Ok(PrefillStart::Finished) => {}
                Err(_) => {
                    metrics.total_errors.fetch_add(1, Ordering::Relaxed);
                }
            }
        }

        if prefilling.is_some() {
            let run_all = active.is_empty();
            let pf_panic = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
                let mut pf = prefilling.take().expect("checked is_some");
                match step_prefill_chunk(&engine, &mut pf, run_all, prefill_chunk_size, &metrics) {
                    PrefillStep::Continue => {
                        prefilling = Some(pf);
                        None
                    }
                    PrefillStep::Ready(slot) => Some(*slot),
                    PrefillStep::Done => None,
                }
            }));
            match pf_panic {
                Ok(Some(slot)) => {
                    active.push(slot);
                    metrics
                        .peak_active_slots
                        .fetch_max(active.len(), Ordering::Relaxed);
                }
                Ok(None) => {}
                Err(_) => {
                    if let Some(mut pf) = prefilling.take() {
                        let mut kv = engine
                            .kv
                            .lock()
                            .unwrap_or_else(std::sync::PoisonError::into_inner);
                        kv.free_sequence(&mut pf.seq);
                        if let Some(reply) = pf.reply_tx.take() {
                            let _ = reply.send(Err(EngineError::Model(ModelError::Unsupported(
                                "continuous batcher prefill panicked".into(),
                            ))));
                        }
                    }
                    metrics.total_errors.fetch_add(1, Ordering::Relaxed);
                }
            }
        }

        if !active.is_empty() {
            let step_panic = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
                step_active_batch(&engine, &mut active, &mut pending, &metrics);
            }));
            if step_panic.is_err() {
                let mut kv = engine
                    .kv
                    .lock()
                    .unwrap_or_else(std::sync::PoisonError::into_inner);
                for mut slot in active.drain(..) {
                    kv.free_sequence(&mut slot.seq);
                    let _ = slot
                        .reply_tx
                        .send(Err(EngineError::Model(ModelError::Unsupported(
                            "continuous batcher step panicked".into(),
                        ))));
                    metrics.total_errors.fetch_add(1, Ordering::Relaxed);
                }
            }
        }

        metrics.active_slots.store(active.len(), Ordering::Relaxed);
        metrics
            .prefilling_slots
            .store(usize::from(prefilling.is_some()), Ordering::Relaxed);

        if disconnected && active.is_empty() && prefilling.is_none() && pending.is_empty() {
            break;
        }
    }

    if let Some(mut pf) = prefilling.take() {
        let mut kv = engine
            .kv
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        kv.free_sequence(&mut pf.seq);
        if let Some(reply) = pf.reply_tx.take() {
            let _ = reply.send(Err(EngineError::Model(ModelError::Unsupported(
                "continuous batcher shutting down".into(),
            ))));
        }
    }
    while let Some(req) = pending.pop_front() {
        metrics.queued_requests.fetch_sub(1, Ordering::Relaxed);
        let _ = req
            .reply_tx
            .send(Err(EngineError::Model(ModelError::Unsupported(
                "continuous batcher shutting down".into(),
            ))));
    }
    if !active.is_empty() {
        let mut kv = engine
            .kv
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        for mut slot in active {
            kv.free_sequence(&mut slot.seq);
            let _ = slot
                .reply_tx
                .send(Err(EngineError::Model(ModelError::Unsupported(
                    "continuous batcher shutting down".into(),
                ))));
        }
    }
    metrics.active_slots.store(0, Ordering::Relaxed);
    metrics.prefilling_slots.store(0, Ordering::Relaxed);
}

pub(super) fn slot_dropped_or_cancelled(slot: &ActiveSlot) -> bool {
    is_cancelled(&slot.cancel)
        || slot.reply_tx.is_closed()
        || slot
            .stream_tx
            .as_ref()
            .is_some_and(mpsc::UnboundedSender::is_closed)
}

pub(super) fn prune_pending_cancelled(
    engine: &Engine,
    pending: &mut VecDeque<PendingRequest>,
    metrics: &BatcherMetrics,
) {
    let len = pending.len();
    for _ in 0..len {
        let Some(req) = pending.pop_front() else {
            break;
        };
        if pending_dropped_or_cancelled(&req) {
            metrics.queued_requests.fetch_sub(1, Ordering::Relaxed);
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
        } else {
            pending.push_back(req);
        }
    }
}

pub(super) fn prune_cancelled(
    engine: &Engine,
    active: &mut Vec<ActiveSlot>,
    metrics: &BatcherMetrics,
) {
    if !active.iter().any(slot_dropped_or_cancelled) {
        return;
    }
    let mut kv = engine
        .kv
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner);
    let mut keep = Vec::with_capacity(active.len());
    for mut slot in active.drain(..) {
        if slot_dropped_or_cancelled(&slot) {
            kv.free_sequence(&mut slot.seq);
            metrics.total_cancelled.fetch_add(1, Ordering::Relaxed);
            let stats = build_stats(
                engine,
                slot.prompt_tokens,
                slot.prefix_reused_tokens,
                slot.generated.len(),
                slot.ttft_ms,
                slot.prefill_tok_s,
                slot.decode_start.elapsed().as_secs_f64(),
                slot.itl_ms,
            );
            let _ = slot.reply_tx.send(Ok((slot.generated, stats)));
        } else {
            keep.push(slot);
        }
    }
    *active = keep;
}

pub(super) enum BatchAdapterPlan {
    None,
    SingleDynamic(String),
    SingleModel(String),
    BgmvDynamic(Vec<Option<String>>),
    BgmvModel(Vec<Option<String>>),
    PerSlotFallback,
}

pub(super) fn plan_batch_adapters(active: &[ActiveSlot]) -> BatchAdapterPlan {
    let mut has_dyn = false;
    let mut has_model = false;
    let mut first_non_none: Option<&AdapterSource> = None;
    let mut all_identical = true;

    for slot in active {
        match &slot.adapter {
            AdapterSource::None => {
                if first_non_none.is_some() {
                    all_identical = false;
                }
            }
            src @ AdapterSource::Dynamic(_) => {
                has_dyn = true;
                match first_non_none {
                    None => first_non_none = Some(src),
                    Some(prev) if prev != src => all_identical = false,
                    _ => {}
                }
            }
            src @ AdapterSource::Model(_) => {
                has_model = true;
                match first_non_none {
                    None => first_non_none = Some(src),
                    Some(prev) if prev != src => all_identical = false,
                    _ => {}
                }
            }
        }
        if first_non_none.is_some() && matches!(slot.adapter, AdapterSource::None) {
            all_identical = false;
        }
    }

    let first_all_same = first_non_none.is_some()
        && all_identical
        && active.iter().all(|s| Some(&s.adapter) == first_non_none);

    if first_non_none.is_none() {
        return BatchAdapterPlan::None;
    }
    if first_all_same {
        return match first_non_none.unwrap() {
            AdapterSource::Dynamic(n) => BatchAdapterPlan::SingleDynamic(n.clone()),
            AdapterSource::Model(n) => BatchAdapterPlan::SingleModel(n.clone()),
            AdapterSource::None => BatchAdapterPlan::None,
        };
    }
    if has_dyn && has_model {
        return BatchAdapterPlan::PerSlotFallback;
    }
    if has_dyn {
        let names = active
            .iter()
            .map(|s| match &s.adapter {
                AdapterSource::Dynamic(n) => Some(n.clone()),
                _ => None,
            })
            .collect();
        return BatchAdapterPlan::BgmvDynamic(names);
    }
    let names = active
        .iter()
        .map(|s| match &s.adapter {
            AdapterSource::Model(n) => Some(n.clone()),
            _ => None,
        })
        .collect();
    BatchAdapterPlan::BgmvModel(names)
}

pub(super) fn step_active_batch(
    engine: &Engine,
    active: &mut Vec<ActiveSlot>,
    pending: &mut VecDeque<PendingRequest>,
    metrics: &BatcherMetrics,
) {
    let max_len = engine.max_context_len();
    let dyn_guard = engine
        .dynamic_lora
        .read()
        .unwrap_or_else(std::sync::PoisonError::into_inner);
    let mut kv = engine
        .kv
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner);

    // Pre-flight dynamic LoRA existence, context bounds, and KV capacity with preemption.
    let mut i = 0usize;
    while i < active.len() {
        if let AdapterSource::Dynamic(ref name) = active[i].adapter
            && dyn_guard.get(name).is_none()
        {
            let name = name.clone();
            let mut slot = active.remove(i);
            kv.free_sequence(&mut slot.seq);
            metrics.total_errors.fetch_add(1, Ordering::Relaxed);
            let _ = slot
                .reply_tx
                .send(Err(EngineError::Model(ModelError::Unsupported(format!(
                    "LoRA adapter '{name}' was unloaded during generation"
                )))));
            continue;
        }
        if active[i].seq.seq_len >= max_len {
            let mut slot = active.remove(i);
            kv.free_sequence(&mut slot.seq);
            metrics.total_completed.fetch_add(1, Ordering::Relaxed);
            let stats = build_stats(
                engine,
                slot.prompt_tokens,
                slot.prefix_reused_tokens,
                slot.generated.len(),
                slot.ttft_ms,
                slot.prefill_tok_s,
                slot.decode_start.elapsed().as_secs_f64(),
                slot.itl_ms,
            );
            let _ = slot.reply_tx.send(Ok((slot.generated, stats)));
            continue;
        }
        let needed = active[i].seq.seq_len + 1;
        match kv.ensure_capacity(&engine.dev, &mut active[i].seq, needed) {
            Ok(()) => {
                i += 1;
            }
            Err(KvError::OutOfBlocks { .. }) => {
                if let Some(victim_idx) = (i + 1..active.len())
                    .rev()
                    .find(|&j| active[j].stream_tx.is_none())
                {
                    let mut victim = active.remove(victim_idx);
                    kv.free_sequence(&mut victim.seq);
                    metrics.total_kv_preemptions.fetch_add(1, Ordering::Relaxed);
                    metrics.queued_requests.fetch_add(1, Ordering::Relaxed);
                    pending.push_front(PendingRequest {
                        prompt_ids: victim.prompt,
                        params: victim.params,
                        stream_tx: None,
                        cancel: victim.cancel,
                        reply_tx: victim.reply_tx,
                    });
                    continue;
                }
                let mut slot = active.remove(i);
                kv.free_sequence(&mut slot.seq);
                metrics.total_errors.fetch_add(1, Ordering::Relaxed);
                let _ = slot.reply_tx.send(Err(EngineError::Model(ModelError::Kv(
                    KvError::OutOfBlocks {
                        requested: 1,
                        free: kv.free_block_count(),
                    },
                ))));
            }
            Err(err) => {
                let mut slot = active.remove(i);
                kv.free_sequence(&mut slot.seq);
                metrics.total_errors.fetch_add(1, Ordering::Relaxed);
                let _ = slot
                    .reply_tx
                    .send(Err(EngineError::Model(ModelError::Kv(err))));
            }
        }
    }

    if active.is_empty() {
        return;
    }

    let batch = active.len();
    let tokens: Vec<u32> = active.iter().map(|s| s.next_input_token).collect();
    let plan = plan_batch_adapters(active);

    let mut scratch = engine
        .scratch
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner);

    enum StepOutcome {
        Batch(Result<Vec<u32>>),
        PerSlot(Vec<Result<u32>>),
    }

    let outcome = match &plan {
        BatchAdapterPlan::PerSlotFallback => {
            let mut per_slot = Vec::with_capacity(batch);
            for slot in active.iter_mut() {
                let start_pos = slot.seq.seq_len;
                let ctx = single_lora_ctx(&slot.adapter, &dyn_guard, &engine.model.lora);
                let tok_res = engine
                    .model
                    .forward_tokens_gpu_with_lora(
                        &[slot.next_input_token],
                        &mut kv,
                        &mut slot.seq,
                        start_pos,
                        &mut scratch,
                        true,
                        ctx,
                    )
                    .map_err(EngineError::Model)
                    .and_then(|()| engine.sample_next_token(&scratch, &slot.params, &mut slot.rng));
                per_slot.push(tok_res);
            }
            StepOutcome::PerSlot(per_slot)
        }
        _ => {
            let lora_ctx: Option<LoraRuntimeContext<'_>> = match &plan {
                BatchAdapterPlan::None => None,
                BatchAdapterPlan::SingleDynamic(n) => {
                    dyn_guard.get(n).map(LoraRuntimeContext::Single)
                }
                BatchAdapterPlan::SingleModel(n) => {
                    engine.model.lora.get(n).map(LoraRuntimeContext::Single)
                }
                BatchAdapterPlan::BgmvDynamic(names) => Some(LoraRuntimeContext::BatchBgmv {
                    registry: &dyn_guard,
                    slot_adapters: names,
                }),
                BatchAdapterPlan::BgmvModel(names) => Some(LoraRuntimeContext::BatchBgmv {
                    registry: &engine.model.lora,
                    slot_adapters: names,
                }),
                BatchAdapterPlan::PerSlotFallback => unreachable!(),
            };

            let mut seq_refs: Vec<&mut SequenceKv> =
                active.iter_mut().map(|s| &mut s.seq).collect();
            let step_res = engine
                .model
                .forward_decode_batch_logits_gpu_with_lora(
                    &tokens,
                    &mut kv,
                    &mut seq_refs,
                    &mut scratch,
                    lora_ctx,
                )
                .map_err(EngineError::Model)
                .and_then(|()| {
                    let all_greedy = active
                        .iter()
                        .all(|s| !s.params.temperature.is_finite() || s.params.temperature <= 0.0);
                    if all_greedy {
                        engine
                            .model
                            .argmax_batch_logits(&scratch, batch)
                            .map_err(EngineError::Model)
                    } else if batch == 1 {
                        let slot0 = &mut active[0];
                        engine
                            .sample_next_token(&scratch, &slot0.params, &mut slot0.rng)
                            .map(|tok| vec![tok])
                    } else {
                        let vocab = engine.model.config.vocab_size;
                        let all_logits = engine
                            .model
                            .read_batch_logits(&scratch, batch)
                            .map_err(EngineError::Model)?;
                        let mut out = Vec::with_capacity(batch);
                        for (i, slot) in active.iter_mut().enumerate() {
                            let row = &all_logits[i * vocab..(i + 1) * vocab];
                            if !slot.params.temperature.is_finite()
                                || slot.params.temperature <= 0.0
                            {
                                out.push(cpu_argmax(row));
                            } else {
                                out.push(sample_top_k_p(
                                    row,
                                    slot.params.temperature,
                                    slot.params.top_k,
                                    slot.params.top_p,
                                    &mut slot.rng,
                                ));
                            }
                        }
                        Ok(out)
                    }
                });
            StepOutcome::Batch(step_res)
        }
    };

    drop(scratch);
    drop(dyn_guard);

    let per_slot_results: Vec<Result<u32>> = match outcome {
        StepOutcome::PerSlot(v) => v,
        StepOutcome::Batch(Ok(toks)) => toks.into_iter().map(Ok).collect(),
        StepOutcome::Batch(Err(e)) => {
            let msg = e.to_string();
            for mut slot in active.drain(..) {
                kv.free_sequence(&mut slot.seq);
                metrics.total_errors.fetch_add(1, Ordering::Relaxed);
                let _ = slot
                    .reply_tx
                    .send(Err(EngineError::Model(ModelError::Unsupported(
                        msg.clone(),
                    ))));
            }
            return;
        }
    };

    metrics.total_decode_steps.fetch_add(1, Ordering::Relaxed);
    let has_recurrent = kv.config.layer_specs.iter().any(|s| s.is_recurrent);
    let mut keep = Vec::with_capacity(active.len());
    for (mut slot, tok_res) in active.drain(..).zip(per_slot_results) {
        let tok = match tok_res {
            Ok(t) => t,
            Err(err) => {
                kv.free_sequence(&mut slot.seq);
                metrics.total_errors.fetch_add(1, Ordering::Relaxed);
                let _ = slot.reply_tx.send(Err(err));
                continue;
            }
        };
        metrics.total_decode_tokens.fetch_add(1, Ordering::Relaxed);
        let itl = slot.last_tok_time.elapsed().as_secs_f64() * 1000.0;
        slot.last_tok_time = Instant::now();
        slot.itl_ms.push(itl);
        slot.generated.push(tok);
        slot.next_input_token = tok;

        let stop_now =
            engine.tokenizer.is_stop_token(tok) || slot.params.stop_tokens.contains(&tok);
        let cancelled = slot_dropped_or_cancelled(&slot);
        let finished = stop_now
            || slot.generated.len() >= slot.params.max_tokens
            || slot.seq.seq_len >= max_len
            || cancelled;
        let stream_closed = send_token(engine, &slot.stream_tx, tok, finished);

        if finished || stream_closed {
            let was_cancelled = cancelled || stream_closed;
            if !was_cancelled && !has_recurrent && slot.adapter == AdapterSource::None {
                let mut full_tokens = Vec::with_capacity(slot.prompt.len() + slot.generated.len());
                full_tokens.extend_from_slice(&slot.prompt);
                full_tokens.extend_from_slice(&slot.generated);
                kv.commit_prefix_blocks(&mut slot.seq, &full_tokens);
            }
            kv.free_sequence(&mut slot.seq);
            if was_cancelled
                && !(stop_now
                    || slot.generated.len() >= slot.params.max_tokens
                    || slot.seq.seq_len >= max_len)
            {
                metrics.total_cancelled.fetch_add(1, Ordering::Relaxed);
            } else {
                metrics.total_completed.fetch_add(1, Ordering::Relaxed);
            }
            let stats = build_stats(
                engine,
                slot.prompt_tokens,
                slot.prefix_reused_tokens,
                slot.generated.len(),
                slot.ttft_ms,
                slot.prefill_tok_s,
                slot.decode_start.elapsed().as_secs_f64(),
                slot.itl_ms,
            );
            let _ = slot.reply_tx.send(Ok((slot.generated, stats)));
        } else {
            keep.push(slot);
        }
    }
    *active = keep;
}
