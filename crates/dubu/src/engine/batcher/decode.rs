use crate::engine::samplers::SampledToken;
use crate::engine::sampling::sample_top_k_p_pairs;
use crate::engine::{Engine, EngineError, KvCompactionMode, Result, sample_top_k_p};
use crate::grammar::VocabMaskIndex;
use crate::kv::{KvCompactionPolicy, KvError, SequenceKv};
use crate::models::{LoraRuntimeContext, MAX_SPEC_VERIFY_K, ModelArch, ModelError};
use crate::spec::{
    GlobalSuffixTree, SpeculativeRejectionSampler, SuffixConfig, softmax_filtered_probs,
};
use rayon::prelude::*;
use std::sync::atomic::Ordering;
use std::sync::{Arc, mpsc as std_mpsc};
use std::time::Instant;
use tokio::sync::mpsc;

use super::prefill::*;
use super::scheduler::{
    PrefixHintIndex, effective_priority, select_next_pending_index, select_next_prefill_index,
};
use super::*;

pub(super) fn worker_loop(
    engine: Arc<Engine>,
    rx: std_mpsc::Receiver<PendingRequest>,
    max_batch: usize,
    prefill_chunk_size: usize,
    opts: BatcherScheduleOptions,
    metrics: Arc<BatcherMetrics>,
) {
    let mut pending: Vec<PendingRequest> = Vec::new();
    let mut prefilling: Vec<PrefillingSlot> = Vec::new();
    let mut active: Vec<ActiveSlot> = Vec::new();
    let mut vocab_mask_cache: Option<Arc<VocabMaskIndex>> = None;
    let mut prefix_hints = PrefixHintIndex::new(4_096);
    // `propose` clamps to the caller's per-step limit; keep the shared tree wide enough
    // for adaptive-k horizons while fixed mode still passes `opts.suffix_max_draft`.
    let mut suffix_tree = GlobalSuffixTree::new(SuffixConfig {
        max_draft: MAX_SPEC_VERIFY_K - 1,
        ..SuffixConfig::default()
    });
    let mut disconnected = false;
    let block_size = engine.kv_block_size.max(1);

    loop {
        if active.is_empty() && prefilling.is_empty() && pending.is_empty() {
            if disconnected {
                break;
            }
            match rx.recv() {
                Ok(first) => {
                    pending.push(first);
                    while let Ok(more) = rx.try_recv() {
                        pending.push(more);
                    }
                }
                Err(_) => break,
            }
        } else if !disconnected {
            loop {
                match rx.try_recv() {
                    Ok(more) => pending.push(more),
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

        // Admit as many waiting requests into the multi-slot prefill queue as fit `max_batch`.
        let now = Instant::now();
        let mut reserved_slots: usize = active.len()
            + prefilling
                .iter()
                .map(|pf| pf.params.n.max(1))
                .sum::<usize>();
        while reserved_slots < max_batch {
            let avail = max_batch.saturating_sub(reserved_slots);
            let Some(pick_idx) = select_next_pending_index(
                &pending,
                &prefix_hints,
                block_size,
                &opts,
                avail,
                max_batch,
                now,
            ) else {
                break;
            };
            let req = pending.remove(pick_idx);
            let req_n = req.params.n.max(1);
            metrics.queued_requests.fetch_sub(1, Ordering::Relaxed);
            let admit_panic = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
                start_prefill(
                    &engine,
                    req,
                    !active.is_empty() || !prefilling.is_empty(),
                    max_batch,
                    &mut vocab_mask_cache,
                    &mut prefix_hints,
                    &metrics,
                )
            }));
            match admit_panic {
                Ok(PrefillStart::Started(pf)) => {
                    reserved_slots += req_n;
                    prefilling.push(*pf);
                }
                Ok(PrefillStart::Deferred(req)) => {
                    metrics.queued_requests.fetch_add(1, Ordering::Relaxed);
                    pending.push(*req);
                    break;
                }
                Ok(PrefillStart::Finished) => {}
                Err(_) => {
                    metrics.total_errors.fetch_add(1, Ordering::Relaxed);
                }
            }
        }

        // Advance one or more prefilling slots within `max_prefill_tokens_per_step` budget.
        if !prefilling.is_empty() {
            let mut rem_budget = opts
                .max_prefill_tokens_per_step
                .max(prefill_chunk_size)
                .max(1);
            let mut stepped_once = false;
            let mut deferred_pf: Vec<PrefillingSlot> = Vec::new();
            while !prefilling.is_empty() && (rem_budget > 0 || !stepped_once) {
                let run_all = active.is_empty() && prefilling.len() == 1 && deferred_pf.is_empty();
                let step_now = Instant::now();
                let Some(pf_idx) = select_next_prefill_index(&prefilling, &opts, step_now) else {
                    break;
                };
                let mut pf = prefilling.remove(pf_idx);
                let chunk_budget = if run_all {
                    usize::MAX
                } else {
                    rem_budget.min(prefill_chunk_size).max(1)
                };
                let pos_before = pf.pos;
                let reused_before = pf.prefix_reused_tokens;
                let pf_panic = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
                    step_prefill_chunk(
                        &engine,
                        &mut pf,
                        run_all,
                        chunk_budget,
                        &mut prefix_hints,
                        &metrics,
                    )
                }));
                stepped_once = true;
                let newly_reused = pf.prefix_reused_tokens.saturating_sub(reused_before);
                let used = pf
                    .pos
                    .saturating_sub(pos_before)
                    .saturating_sub(newly_reused);
                rem_budget = rem_budget.saturating_sub(used);
                match pf_panic {
                    Ok(PrefillStep::Continue) => {
                        deferred_pf.push(pf);
                    }
                    Ok(PrefillStep::Ready(slots)) => {
                        active.extend(slots);
                        metrics
                            .peak_active_slots
                            .fetch_max(active.len(), Ordering::Relaxed);
                    }
                    Ok(PrefillStep::Done) => {}
                    Err(_) => {
                        let mut kv = engine
                            .kv
                            .lock()
                            .unwrap_or_else(std::sync::PoisonError::into_inner);
                        kv.free_sequence(&mut pf.seq);
                        if let Some(reply) = pf.reply.take() {
                            reply.send_err(EngineError::Model(ModelError::Unsupported(
                                "continuous batcher prefill panicked".into(),
                            )));
                        }
                        metrics.total_errors.fetch_add(1, Ordering::Relaxed);
                    }
                }
                if run_all {
                    break;
                }
            }
            prefilling.extend(deferred_pf);
        }

        if !active.is_empty() {
            let step_panic = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
                step_active_batch(
                    &engine,
                    &mut active,
                    &mut pending,
                    &mut prefix_hints,
                    &mut suffix_tree,
                    &opts,
                    &metrics,
                );
            }));
            if step_panic.is_err() {
                let mut kv = engine
                    .kv
                    .lock()
                    .unwrap_or_else(std::sync::PoisonError::into_inner);
                for mut slot in active.drain(..) {
                    kv.free_sequence(&mut slot.seq);
                    fail_slot(
                        slot,
                        EngineError::Model(ModelError::Unsupported(
                            "continuous batcher step panicked".into(),
                        )),
                    );
                    metrics.total_errors.fetch_add(1, Ordering::Relaxed);
                }
            }
        }

        metrics.active_slots.store(active.len(), Ordering::Relaxed);
        metrics
            .prefilling_slots
            .store(prefilling.len(), Ordering::Relaxed);

        if disconnected && active.is_empty() && prefilling.is_empty() && pending.is_empty() {
            break;
        }
    }

    for mut pf in prefilling.drain(..) {
        let mut kv = engine
            .kv
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        kv.free_sequence(&mut pf.seq);
        if let Some(reply) = pf.reply.take() {
            reply.send_err(EngineError::Model(ModelError::Unsupported(
                "continuous batcher shutting down".into(),
            )));
        }
    }
    for req in pending.drain(..) {
        metrics.queued_requests.fetch_sub(1, Ordering::Relaxed);
        req.reply
            .send_err(EngineError::Model(ModelError::Unsupported(
                "continuous batcher shutting down".into(),
            )));
    }
    if !active.is_empty() {
        let mut kv = engine
            .kv
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        for mut slot in active {
            kv.free_sequence(&mut slot.seq);
            fail_slot(
                slot,
                EngineError::Model(ModelError::Unsupported(
                    "continuous batcher shutting down".into(),
                )),
            );
        }
    }
    metrics.active_slots.store(0, Ordering::Relaxed);
    metrics.prefilling_slots.store(0, Ordering::Relaxed);
}

pub(super) fn slot_dropped_or_cancelled(slot: &ActiveSlot) -> bool {
    is_cancelled(&slot.cancel)
        || slot.reply.as_ref().is_some_and(BatcherReply::is_closed)
        || slot
            .stream_tx
            .as_ref()
            .is_some_and(mpsc::UnboundedSender::is_closed)
}

pub(super) fn prune_pending_cancelled(
    engine: &Engine,
    pending: &mut Vec<PendingRequest>,
    metrics: &BatcherMetrics,
) {
    let mut keep = Vec::with_capacity(pending.len());
    for req in pending.drain(..) {
        if pending_dropped_or_cancelled(&req) {
            metrics.queued_requests.fetch_sub(1, Ordering::Relaxed);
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
        } else {
            keep.push(req);
        }
    }
    *pending = keep;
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
            finish_slot_output(slot, engine);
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
    /// Mixed dynamic + model registry adapters: executes at most two grouped BGMV launches.
    SplitByRegistry {
        dyn_indices: Vec<usize>,
        dyn_names: Vec<Option<String>>,
        model_indices: Vec<usize>,
        model_names: Vec<Option<String>>,
    },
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
        let mut dyn_indices = Vec::new();
        let mut dyn_names = Vec::new();
        let mut model_indices = Vec::new();
        let mut model_names = Vec::new();
        for (idx, s) in active.iter().enumerate() {
            match &s.adapter {
                AdapterSource::Dynamic(n) => {
                    dyn_indices.push(idx);
                    dyn_names.push(Some(n.clone()));
                }
                AdapterSource::None => {
                    dyn_indices.push(idx);
                    dyn_names.push(None);
                }
                AdapterSource::Model(n) => {
                    model_indices.push(idx);
                    model_names.push(Some(n.clone()));
                }
            }
        }
        return BatchAdapterPlan::SplitByRegistry {
            dyn_indices,
            dyn_names,
            model_indices,
            model_names,
        };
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

fn try_compact_slot_for_pressure(
    engine: &Engine,
    kv: &mut crate::kv::PagedKvCache,
    active: &mut [ActiveSlot],
    target_idx: usize,
    metrics: &BatcherMetrics,
) -> bool {
    // Prefer compacting a slot with explicit compaction mode enabled, longest first.
    let cand = active
        .iter()
        .enumerate()
        .filter(|(_, s)| s.params.kv_compaction.mode != KvCompactionMode::Off && s.seq.seq_len > 32)
        .max_by_key(|(_, s)| s.seq.seq_len)
        .map(|(idx, _)| idx)
        .or_else(|| {
            let s = &active[target_idx];
            (s.params.kv_compaction.mode != KvCompactionMode::Off && s.seq.seq_len > 32)
                .then_some(target_idx)
        });
    let Some(idx) = cand else {
        return false;
    };
    let slot = &mut active[idx];
    let target = (slot.seq.seq_len * 3 / 4).max(16);
    let sink = slot.params.kv_compaction.sink_tokens.min(target / 2);
    let recent = slot
        .params
        .kv_compaction
        .recent_tokens
        .min(target.saturating_sub(sink).max(1))
        .max(1);
    let policy = match slot.params.kv_compaction.mode {
        KvCompactionMode::AttentionMatching => KvCompactionPolicy::AttentionMatching {
            sink_tokens: sink,
            recent_tokens: recent,
            budget_tokens: target,
        },
        _ => KvCompactionPolicy::SinkSliding {
            sink_tokens: sink,
            recent_tokens: recent,
        },
    };
    if let Ok(rep) = kv.compact_sequence(
        &engine.dev,
        &mut slot.seq,
        policy,
        engine.kv_rope_shift_spec(),
        None,
    ) && rep.blocks_freed > 0
    {
        slot.kv_compactions += 1;
        slot.kv_tokens_evicted += rep.tokens_evicted;
        metrics.total_kv_compactions.fetch_add(1, Ordering::Relaxed);
        return true;
    }
    false
}

fn find_preemption_victim(
    active: &[ActiveSlot],
    protected_idx: usize,
    opts: &BatcherScheduleOptions,
    now: Instant,
) -> Option<usize> {
    // Pass 1: lowest effective-priority non-streaming slot (excluding multi-choice mid-flight).
    let non_stream = active
        .iter()
        .enumerate()
        .filter(|&(j, s)| j != protected_idx && s.stream_tx.is_none() && s.choice_group.is_none())
        .min_by_key(|&(_, s)| {
            (
                effective_priority(s.params.priority, s.enqueued_at, now, opts.aging_boost_ms),
                std::cmp::Reverse(s.seq.seq_len),
            )
        })
        .map(|(j, _)| j);
    if non_stream.is_some() {
        return non_stream;
    }
    // Pass 2: lowest effective-priority streaming slot (seamlessly resumed with already_generated).
    active
        .iter()
        .enumerate()
        .filter(|&(j, s)| j != protected_idx && s.choice_group.is_none())
        .min_by_key(|&(_, s)| {
            (
                effective_priority(s.params.priority, s.enqueued_at, now, opts.aging_boost_ms),
                std::cmp::Reverse(s.seq.seq_len),
            )
        })
        .map(|(j, _)| j)
}

fn adaptive_suffix_max_k(engine: &Engine, slot: &ActiveSlot) -> usize {
    let expert_budget = slot
        .params
        .speculative
        .expert_budget()
        .or(engine.moe_spec_expert_budget);
    crate::spec::adaptive_ngram_max_k(
        engine.model.config.arch,
        engine.model.quant_tier(),
        MAX_SPEC_VERIFY_K - 1,
        engine.model.config.n_experts,
        engine.model.config.n_experts_used,
        engine.model.max_graphed_verify_batch(),
        expert_budget,
        crate::spec::sparse_moe_spec_gate_enabled(),
    )
}

fn can_run_suffix_spec(engine: &Engine, slot: &ActiveSlot, opts: &BatcherScheduleOptions) -> bool {
    let want = opts.enable_suffix_spec
        || slot.params.speculative.is_ngram()
        || slot.params.speculative.is_suffix();
    let adaptive = crate::spec::adaptive_k_requested(slot.params.speculative.adaptive_k());
    let sparse_moe_gate = if adaptive {
        adaptive_suffix_max_k(engine, slot) == 0
    } else {
        let expert_budget = slot
            .params
            .speculative
            .expert_budget()
            .or(engine.moe_spec_expert_budget);
        let suffix_draft_k = opts.suffix_max_draft.clamp(1, MAX_SPEC_VERIFY_K - 1);
        crate::spec::sparse_moe_ngram_gated(
            engine.model.config.n_experts,
            engine.model.config.n_experts_used,
            suffix_draft_k,
            engine.model.max_graphed_verify_batch(),
            expert_budget,
        ) && crate::spec::sparse_moe_spec_gate_enabled()
    };
    want && !sparse_moe_gate
        && slot.adapter == AdapterSource::None
        && slot.grammar.is_none()
        && slot.choice_group.is_none()
        && slot.params.sampler.is_default_chain()
        && !slot.params.logprobs
        && slot.params.top_logprobs == 0
        && engine.model.supports_batch_verify()
}

fn supports_verify_logits_readback(arch: ModelArch) -> bool {
    matches!(
        arch,
        ModelArch::Llama
            | ModelArch::Qwen2
            | ModelArch::Qwen3
            | ModelArch::Qwen3Moe
            | ModelArch::Mixtral
            | ModelArch::Gemma4
            | ModelArch::MiniMaxM3
            | ModelArch::Hy4Flash
            | ModelArch::Inkling2
            | ModelArch::DeepSeekV41
            | ModelArch::NemoChonk
            | ModelArch::MuseGlimmer
            | ModelArch::Ling3
            | ModelArch::Qwen4
    )
}

fn try_suffix_spec_step(
    engine: &Engine,
    slot: &mut ActiveSlot,
    kv: &mut crate::kv::PagedKvCache,
    scratch: &mut crate::models::ExecutionScratch,
    suffix_tree: &mut GlobalSuffixTree,
    opts: &BatcherScheduleOptions,
    max_len: usize,
    metrics: &BatcherMetrics,
) -> Option<Vec<u32>> {
    let has_recurrent = kv.config.layer_specs.iter().any(|s| s.is_recurrent);
    if has_recurrent || !can_run_suffix_spec(engine, slot, opts) {
        return None;
    }
    let greedy = !slot.params.temperature.is_finite() || slot.params.temperature <= 0.0;
    if !greedy && !supports_verify_logits_readback(engine.model.config.arch) {
        return None;
    }
    let remaining = slot.params.max_tokens.saturating_sub(slot.generated.len());
    let kv_rem = max_len.saturating_sub(slot.seq.seq_len);
    if remaining < 2 || kv_rem < 2 {
        return None;
    }
    let arch = engine.model.config.arch;
    let tier = engine.model.quant_tier();
    let checkpoint = slot.seq.seq_len;
    let adaptive = crate::spec::adaptive_k_requested(slot.params.speculative.adaptive_k());
    let requested_draft_limit = if adaptive {
        let max_k = adaptive_suffix_max_k(engine, slot)
            .min(remaining - 1)
            .min(kv_rem - 1);
        if max_k == 0 {
            return None;
        }
        let initial_k = if slot.params.speculative.draft_k() > 0 {
            slot.params.speculative.draft_k()
        } else {
            opts.suffix_max_draft
        };
        let capped_initial_k = crate::spec::clamp_draft_k_for_model(arch, initial_k);
        if capped_initial_k < initial_k {
            tracing::debug!(
                ?arch,
                ?tier,
                requested_k = initial_k,
                draft_k = capped_initial_k,
                verify_k = capped_initial_k + 1,
                verify_k_cap = crate::spec::model_exact_verify_k(arch),
                "adaptive suffix initial horizon clamped to bit-exact verify envelope"
            );
        }
        slot.adaptive_k
            .get_or_insert_with(|| {
                crate::spec::AdaptiveKController::for_model(arch, tier, initial_k)
            })
            .draft_k(max_k)
    } else {
        opts.suffix_max_draft
            .min(remaining - 1)
            .min(kv_rem - 1)
            .min(MAX_SPEC_VERIFY_K - 1)
    };
    let mut draft_limit = crate::spec::clamp_draft_k_for_model(arch, requested_draft_limit);
    if draft_limit < requested_draft_limit {
        tracing::debug!(
            ?arch,
            ?tier,
            requested_k = requested_draft_limit,
            draft_k = draft_limit,
            verify_k = draft_limit + 1,
            verify_k_cap = crate::spec::model_exact_verify_k(arch),
            "suffix draft horizon capped to bit-exact verify envelope"
        );
    }
    if draft_limit == 0 {
        return None;
    }
    // Batch-1 decode attention switches to split-KV at `SPLIT_KV_MIN_KV_SPAN` while
    // batched verify attention stays single-pass; keep every verified position below it.
    let context_gate = crate::spec::context_safe_verify_draft(checkpoint, draft_limit);
    if context_gate.trimmed {
        tracing::debug!(
            ?arch,
            checkpoint,
            requested_k = draft_limit,
            draft_k = context_gate.draft_k,
            split_kv_min_kv_span = crate::kernels::attention::SPLIT_KV_MIN_KV_SPAN,
            "suffix long-context gate: limiting draft horizon below split-KV threshold"
        );
        draft_limit = context_gate.draft_k;
    }
    if draft_limit == 0 {
        tracing::debug!(
            ?arch,
            checkpoint,
            split_kv_min_kv_span = crate::kernels::attention::SPLIT_KV_MIN_KV_SPAN,
            "suffix speculation disabled: context verify span reaches split-KV threshold"
        );
        return None;
    }

    let mut ctx_tokens = Vec::with_capacity(slot.prompt.len() + slot.generated.len());
    ctx_tokens.extend_from_slice(&slot.prompt);
    ctx_tokens.extend_from_slice(&slot.generated);
    let draft = suffix_tree.propose(&ctx_tokens, draft_limit);
    if draft.is_empty() {
        return None;
    }

    let mut verify_seq = Vec::with_capacity(1 + draft.len());
    verify_seq.push(slot.next_input_token);
    verify_seq.extend_from_slice(&draft);
    tracing::debug!(
        ?arch,
        ?tier,
        checkpoint,
        draft_k = draft.len(),
        verify_k = verify_seq.len(),
        "batcher suffix verify step"
    );
    if kv
        .ensure_capacity(&engine.dev, &mut slot.seq, checkpoint + verify_seq.len())
        .is_err()
    {
        return None;
    }

    slot.draft_proposed += draft.len();
    metrics
        .total_suffix_draft_proposed
        .fetch_add(draft.len() as u64, Ordering::Relaxed);

    let verify_res =
        engine
            .model
            .forward_verify_last_k(&verify_seq, kv, &mut slot.seq, checkpoint, scratch);
    let target_argmax = match verify_res {
        Ok(t) => t,
        Err(_) => {
            kv.rollback(&mut slot.seq, checkpoint);
            return None;
        }
    };

    let rejection = if greedy {
        SpeculativeRejectionSampler::verify_greedy(&draft, &target_argmax)
    } else {
        let vocab = engine.model.config.vocab_size;
        let all_logits = match engine.model.read_batch_logits(scratch, verify_seq.len()) {
            Ok(l) => l,
            Err(_) => {
                kv.rollback(&mut slot.seq, checkpoint);
                return None;
            }
        };
        let target_probs: Vec<Vec<f32>> = (0..verify_seq.len())
            .map(|row| {
                softmax_filtered_probs(
                    &all_logits[row * vocab..(row + 1) * vocab],
                    slot.params.temperature,
                    slot.params.top_k,
                    slot.params.top_p,
                )
            })
            .collect();
        SpeculativeRejectionSampler::verify_step(&draft, None, &target_probs, &mut slot.rng)
    };

    let accepted = rejection.accepted_count;
    slot.draft_accepted += accepted;
    if let Some(ctl) = slot.adaptive_k.as_mut() {
        let prev_k = ctl.current_k();
        ctl.observe(draft.len(), accepted, None);
        if ctl.current_k() != prev_k {
            tracing::debug!(
                prev_k,
                next_k = ctl.current_k(),
                ema_accept = ctl.ema_accept(),
                draft_k = draft.len(),
                verify_k = verify_seq.len(),
                ?arch,
                ?tier,
                "adaptive suffix horizon updated"
            );
        }
    }
    suffix_tree.record_acceptance(accepted);
    metrics
        .total_suffix_draft_accepted
        .fetch_add(accepted as u64, Ordering::Relaxed);

    if accepted < draft.len() {
        kv.rollback(&mut slot.seq, checkpoint + accepted + 1);
    }
    Some(rejection.emitted_tokens())
}

#[allow(clippy::too_many_arguments)]
pub(super) fn step_active_batch(
    engine: &Engine,
    active: &mut Vec<ActiveSlot>,
    pending: &mut Vec<PendingRequest>,
    prefix_hints: &mut PrefixHintIndex,
    suffix_tree: &mut GlobalSuffixTree,
    opts: &BatcherScheduleOptions,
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
    let now = Instant::now();

    // Pre-flight dynamic LoRA existence, context bounds, compaction-before-preemption, and KV capacity.
    let mut i = 0usize;
    while i < active.len() {
        if let AdapterSource::Dynamic(ref name) = active[i].adapter
            && dyn_guard.get(name).is_none()
        {
            let name = name.clone();
            let mut slot = active.remove(i);
            kv.free_sequence(&mut slot.seq);
            metrics.total_errors.fetch_add(1, Ordering::Relaxed);
            fail_slot(
                slot,
                EngineError::Model(ModelError::Unsupported(format!(
                    "LoRA adapter '{name}' was unloaded during generation"
                ))),
            );
            continue;
        }
        if active[i].seq.seq_len >= max_len {
            let mut slot = active.remove(i);
            kv.free_sequence(&mut slot.seq);
            metrics.total_completed.fetch_add(1, Ordering::Relaxed);
            finish_slot_output(slot, engine);
            continue;
        }
        // Optional proactive in-place compaction when a slot reaches trigger_tokens.
        if active[i].params.kv_compaction.mode != KvCompactionMode::Off {
            let trig = active[i].params.kv_compaction.trigger_tokens;
            if trig > 0 && active[i].seq.seq_len >= trig {
                let target = if active[i].params.kv_compaction.target_tokens > 0 {
                    active[i].params.kv_compaction.target_tokens
                } else {
                    (max_len * 3) / 4
                }
                .clamp(4, trig.saturating_sub(1).max(4));
                let sink = active[i].params.kv_compaction.sink_tokens.min(target / 2);
                let recent = active[i]
                    .params
                    .kv_compaction
                    .recent_tokens
                    .min(target.saturating_sub(sink).max(1))
                    .max(1);
                let policy = match active[i].params.kv_compaction.mode {
                    KvCompactionMode::AttentionMatching => KvCompactionPolicy::AttentionMatching {
                        sink_tokens: sink,
                        recent_tokens: recent,
                        budget_tokens: target,
                    },
                    _ => KvCompactionPolicy::SinkSliding {
                        sink_tokens: sink,
                        recent_tokens: recent,
                    },
                };
                if let Ok(rep) = kv.compact_sequence(
                    &engine.dev,
                    &mut active[i].seq,
                    policy,
                    engine.kv_rope_shift_spec(),
                    None,
                ) && rep.tokens_evicted > 0
                {
                    active[i].kv_compactions += 1;
                    active[i].kv_tokens_evicted += rep.tokens_evicted;
                    metrics.total_kv_compactions.fetch_add(1, Ordering::Relaxed);
                }
            }
        }

        let needed = active[i].seq.seq_len + 1;
        match kv.ensure_capacity(&engine.dev, &mut active[i].seq, needed) {
            Ok(()) => {
                i += 1;
            }
            Err(KvError::OutOfBlocks { .. }) => {
                if opts.enable_compaction_before_preempt
                    && try_compact_slot_for_pressure(engine, &mut kv, active, i, metrics)
                {
                    continue;
                }
                if let Some(victim_idx) = find_preemption_victim(active, i, opts, now) {
                    let mut victim = active.remove(victim_idx);
                    if victim_idx < i {
                        i -= 1;
                    }
                    kv.free_sequence(&mut victim.seq);
                    metrics.total_kv_preemptions.fetch_add(1, Ordering::Relaxed);
                    metrics.queued_requests.fetch_add(1, Ordering::Relaxed);
                    let mut resume_prompt =
                        Vec::with_capacity(victim.prompt.len() + victim.generated.len());
                    resume_prompt.extend_from_slice(&victim.prompt);
                    resume_prompt.extend_from_slice(&victim.generated);
                    let reply = victim.reply.take().expect("single-choice victim has reply");
                    pending.push(PendingRequest {
                        prompt_ids: resume_prompt,
                        already_generated: victim.generated,
                        already_logprobs: victim.token_logprobs,
                        prompt_logprobs: victim.prompt_logprobs,
                        params: victim.params,
                        stream_tx: victim.stream_tx,
                        cancel: victim.cancel,
                        reply,
                        enqueued_at: victim.enqueued_at,
                        is_resume: true,
                    });
                    continue;
                }
                let mut slot = active.remove(i);
                kv.free_sequence(&mut slot.seq);
                metrics.total_errors.fetch_add(1, Ordering::Relaxed);
                fail_slot(
                    slot,
                    EngineError::Model(ModelError::Kv(KvError::OutOfBlocks {
                        requested: 1,
                        free: kv.free_block_count(),
                    })),
                );
            }
            Err(err) => {
                let mut slot = active.remove(i);
                kv.free_sequence(&mut slot.seq);
                metrics.total_errors.fetch_add(1, Ordering::Relaxed);
                fail_slot(slot, EngineError::Model(ModelError::Kv(err)));
            }
        }
    }

    if active.is_empty() {
        return;
    }

    let mut scratch = engine
        .scratch
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner);

    // Single-slot GlobalSuffixTree speculative decode + rejection sampling fast path.
    if active.len() == 1
        && let Some(emitted) = try_suffix_spec_step(
            engine,
            &mut active[0],
            &mut kv,
            &mut scratch,
            suffix_tree,
            opts,
            max_len,
            metrics,
        )
    {
        drop(scratch);
        drop(dyn_guard);
        metrics.total_decode_steps.fetch_add(1, Ordering::Relaxed);
        let has_recurrent = kv.config.layer_specs.iter().any(|s| s.is_recurrent);
        let mut slot = active.remove(0);
        let step_ms = slot.last_tok_time.elapsed().as_secs_f64() * 1000.0;
        let per_tok_ms = step_ms / emitted.len().max(1) as f64;
        slot.last_tok_time = Instant::now();
        let mut finished = false;
        let mut cancelled = false;
        for tok in emitted {
            metrics.total_decode_tokens.fetch_add(1, Ordering::Relaxed);
            metrics.itl_histogram.observe_ms(per_tok_ms);
            slot.itl_ms.push(per_tok_ms);
            slot.generated.push(tok);
            slot.next_input_token = tok;
            let stop_now =
                engine.tokenizer.is_stop_token(tok) || slot.params.stop_tokens.contains(&tok);
            let done_now = stop_now
                || slot.generated.len() >= slot.params.max_tokens
                || slot.seq.seq_len >= max_len;
            cancelled = slot_dropped_or_cancelled(&slot);
            let closed = send_token(engine, &slot.stream_tx, tok, done_now || cancelled);
            if done_now || cancelled || closed {
                finished = true;
                cancelled |= closed && !done_now;
                break;
            }
        }
        if finished {
            let mut full = Vec::with_capacity(slot.prompt.len() + slot.generated.len());
            full.extend_from_slice(&slot.prompt);
            full.extend_from_slice(&slot.generated);
            if slot.seq.seq_len > full.len() {
                kv.rollback(&mut slot.seq, full.len());
            }
            suffix_tree.insert_sequence(&full);
            if !cancelled && !has_recurrent && slot.adapter == AdapterSource::None {
                kv.commit_prefix_blocks(&mut slot.seq, &full);
                prefix_hints.record_prefix(0, &full, kv.config.block_size);
            }
            kv.free_sequence(&mut slot.seq);
            if cancelled {
                metrics.total_cancelled.fetch_add(1, Ordering::Relaxed);
            } else {
                metrics.total_completed.fetch_add(1, Ordering::Relaxed);
            }
            finish_slot_output(slot, engine);
        } else {
            active.push(slot);
        }
        return;
    }

    let batch = active.len();
    let plan = plan_batch_adapters(active);
    let all_default_sampling = active.iter().all(|s| uses_default_sampling(&s.params));
    let vocab = engine.model.config.vocab_size;

    let sample_from_scratch = |slots: &mut [&mut ActiveSlot],
                               scratch_ref: &mut crate::models::ExecutionScratch,
                               batch_n: usize,
                               default_only: bool|
     -> Result<Vec<SampledToken>> {
        let all_greedy = default_only
            && slots
                .iter()
                .all(|s| !s.params.temperature.is_finite() || s.params.temperature <= 0.0);
        if all_greedy {
            let ids = engine
                .model
                .argmax_batch_logits(scratch_ref, batch_n)
                .map_err(EngineError::Model)?;
            return Ok(ids
                .into_iter()
                .map(|id| SampledToken {
                    token_id: id,
                    logprob: 0.0,
                    top_logprobs: Vec::new(),
                })
                .collect());
        }
        if batch_n == 1 && default_only {
            let tok = engine.sample_next_token(scratch_ref, &slots[0].params, &mut slots[0].rng)?;
            return Ok(vec![SampledToken {
                token_id: tok,
                logprob: 0.0,
                top_logprobs: Vec::new(),
            }]);
        }

        // Fast Path 1: all slots are default-sampling greedy or pure-temperature (top_k==0, top_p>=1.0)
        // -> single batched GPU Gumbel-max pass transferring only `batch_n * 4` bytes (256 B at B=64).
        let all_gpu_gumbel_eligible = default_only
            && engine.model.dist.is_none()
            && slots.iter().all(|s| {
                !s.params.temperature.is_finite()
                    || s.params.temperature <= 0.0
                    || (s.params.top_k == 0 && s.params.top_p >= 1.0)
            });
        if all_gpu_gumbel_eligible {
            let mut inv_temps = Vec::with_capacity(batch_n);
            let mut seeds = Vec::with_capacity(batch_n);
            for slot in slots.iter_mut() {
                if !slot.params.temperature.is_finite() || slot.params.temperature <= 0.0 {
                    inv_temps.push(0.0f32);
                    seeds.push(0u32);
                } else {
                    inv_temps.push(1.0f32 / slot.params.temperature.max(1e-5));
                    seeds.push(slot.rng.next_u32());
                }
            }
            if let Some(ids) = engine
                .model
                .sample_batch_gumbel_logits(scratch_ref, &inv_temps, &seeds)
                .map_err(EngineError::Model)?
            {
                return Ok(ids
                    .into_iter()
                    .map(|id| SampledToken {
                        token_id: id,
                        logprob: 0.0,
                        top_logprobs: Vec::new(),
                    })
                    .collect());
            }
        }

        // Fast Path 2: batched GPU top-candidate window pre-filter for default-sampling top_k/top_p
        // slots (mixed greedy + sampled batches transfer <= 264 KiB at B=64 instead of 64 MiB).
        let mut resolved: Vec<Option<SampledToken>> = vec![None; batch_n];
        let any_default_filter_eligible =
            engine.model.dist.is_none() && slots.iter().any(|s| uses_default_sampling(&s.params));
        if any_default_filter_eligible {
            let windows: Vec<f32> = slots
                .iter()
                .map(|s| {
                    if !uses_default_sampling(&s.params)
                        || !s.params.temperature.is_finite()
                        || s.params.temperature <= 0.0
                    {
                        -1.0f32
                    } else {
                        16.0 * s.params.temperature.max(1e-5)
                    }
                })
                .collect();
            if let Some(filtered) = engine
                .model
                .filter_batch_top_candidates(scratch_ref, &windows)
                .map_err(EngineError::Model)?
            {
                for (bi, slot) in slots.iter_mut().enumerate() {
                    if !uses_default_sampling(&slot.params) {
                        continue;
                    }
                    if !slot.params.temperature.is_finite() || slot.params.temperature <= 0.0 {
                        resolved[bi] = Some(SampledToken {
                            token_id: filtered.max_ids[bi],
                            logprob: 0.0,
                            top_logprobs: Vec::new(),
                        });
                        continue;
                    }
                    if let Some(mut pairs) = filtered.candidates[bi].clone()
                        && (slot.params.top_k == 0 || pairs.len() >= slot.params.top_k)
                    {
                        let id = sample_top_k_p_pairs(
                            &mut pairs,
                            slot.params.temperature,
                            slot.params.top_k,
                            slot.params.top_p,
                            &mut slot.rng,
                        );
                        resolved[bi] = Some(SampledToken {
                            token_id: id,
                            logprob: 0.0,
                            top_logprobs: Vec::new(),
                        });
                    }
                }
            }
        }

        if resolved.iter().all(Option::is_some) {
            return Ok(resolved.into_iter().flatten().collect());
        }

        // Fallback (grammar, logprobs, custom anti-repetition samplers, distributed, or rare
        // flat-distribution overflow): read batch logits once and sample unresolved slots in parallel.
        let all_logits = engine
            .model
            .read_batch_logits(scratch_ref, batch_n)
            .map_err(EngineError::Model)?;
        let fallback_results: Vec<Result<SampledToken>> = slots
            .par_iter_mut()
            .zip(resolved.into_par_iter())
            .enumerate()
            .map(|(bi, (slot, pre_sampled))| {
                if let Some(tok) = pre_sampled {
                    return Ok(tok);
                }
                let row = &all_logits[bi * vocab..(bi + 1) * vocab];
                if uses_default_sampling(&slot.params) {
                    let id =
                        if !slot.params.temperature.is_finite() || slot.params.temperature <= 0.0 {
                            cpu_argmax(row)
                        } else {
                            sample_top_k_p(
                                row,
                                slot.params.temperature,
                                slot.params.top_k,
                                slot.params.top_p,
                                &mut slot.rng,
                            )
                        };
                    Ok(SampledToken {
                        token_id: id,
                        logprob: 0.0,
                        top_logprobs: Vec::new(),
                    })
                } else {
                    let mut recent = Vec::with_capacity(slot.prompt.len() + slot.generated.len());
                    recent.extend_from_slice(&slot.prompt);
                    recent.extend_from_slice(&slot.generated);
                    slot.sampler
                        .sample(
                            row,
                            &recent,
                            &mut slot.rng,
                            slot.grammar.as_ref(),
                            slot.params.logprobs,
                            slot.params.top_logprobs,
                        )
                        .map_err(|e| {
                            EngineError::Model(ModelError::Unsupported(format!(
                                "grammar sampling failed: {e}"
                            )))
                        })
                }
            })
            .collect();
        fallback_results.into_iter().collect()
    };

    let outcome: Result<Vec<SampledToken>> = match &plan {
        BatchAdapterPlan::SplitByRegistry {
            dyn_indices,
            dyn_names,
            model_indices,
            model_names,
        } => (|| {
            let mut merged: Vec<Option<SampledToken>> = vec![None; batch];
            // Group 1: dynamic + base slots in a single BGMV launch.
            if !dyn_indices.is_empty() {
                let toks: Vec<u32> = dyn_indices
                    .iter()
                    .map(|&idx| active[idx].next_input_token)
                    .collect();
                let mut seq_refs = collect_slot_seqs_mut_by_indices(active, dyn_indices);
                let lora_ctx = Some(LoraRuntimeContext::BatchBgmv {
                    registry: &dyn_guard,
                    slot_adapters: dyn_names,
                });
                engine
                    .model
                    .forward_decode_batch_logits_gpu_with_lora(
                        &toks,
                        &mut kv,
                        &mut seq_refs,
                        &mut scratch,
                        lora_ctx,
                    )
                    .map_err(EngineError::Model)?;
                drop(seq_refs);
                let mut slot_refs = collect_active_refs_mut(active, dyn_indices);
                let group_default = slot_refs.iter().all(|s| uses_default_sampling(&s.params));
                let sampled = sample_from_scratch(
                    &mut slot_refs,
                    &mut scratch,
                    dyn_indices.len(),
                    group_default,
                )?;
                for (&orig_idx, tok) in dyn_indices.iter().zip(sampled) {
                    merged[orig_idx] = Some(tok);
                }
            }
            // Group 2: model-registry slots in a single BGMV launch.
            if !model_indices.is_empty() {
                let toks: Vec<u32> = model_indices
                    .iter()
                    .map(|&idx| active[idx].next_input_token)
                    .collect();
                let mut seq_refs = collect_slot_seqs_mut_by_indices(active, model_indices);
                let lora_ctx = Some(LoraRuntimeContext::BatchBgmv {
                    registry: &engine.model.lora,
                    slot_adapters: model_names,
                });
                engine
                    .model
                    .forward_decode_batch_logits_gpu_with_lora(
                        &toks,
                        &mut kv,
                        &mut seq_refs,
                        &mut scratch,
                        lora_ctx,
                    )
                    .map_err(EngineError::Model)?;
                drop(seq_refs);
                let mut slot_refs = collect_active_refs_mut(active, model_indices);
                let group_default = slot_refs.iter().all(|s| uses_default_sampling(&s.params));
                let sampled = sample_from_scratch(
                    &mut slot_refs,
                    &mut scratch,
                    model_indices.len(),
                    group_default,
                )?;
                for (&orig_idx, tok) in model_indices.iter().zip(sampled) {
                    merged[orig_idx] = Some(tok);
                }
            }
            Ok(merged.into_iter().map(Option::unwrap).collect())
        })(),
        _ => (|| {
            let tokens: Vec<u32> = active.iter().map(|s| s.next_input_token).collect();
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
                BatchAdapterPlan::SplitByRegistry { .. } => unreachable!(),
            };
            let mut seq_refs: Vec<&mut SequenceKv> =
                active.iter_mut().map(|s| &mut s.seq).collect();
            engine
                .model
                .forward_decode_batch_logits_gpu_with_lora(
                    &tokens,
                    &mut kv,
                    &mut seq_refs,
                    &mut scratch,
                    lora_ctx,
                )
                .map_err(EngineError::Model)?;
            drop(seq_refs);
            let mut all_refs: Vec<&mut ActiveSlot> = active.iter_mut().collect();
            sample_from_scratch(&mut all_refs, &mut scratch, batch, all_default_sampling)
        })(),
    };

    let per_slot_results: Vec<SampledToken> = match outcome {
        Ok(toks) => toks,
        Err(e) => {
            drop(scratch);
            drop(dyn_guard);
            let msg = e.to_string();
            for mut slot in active.drain(..) {
                kv.free_sequence(&mut slot.seq);
                metrics.total_errors.fetch_add(1, Ordering::Relaxed);
                fail_slot(
                    slot,
                    EngineError::Model(ModelError::Unsupported(msg.clone())),
                );
            }
            return;
        }
    };

    metrics.total_decode_steps.fetch_add(1, Ordering::Relaxed);
    let has_recurrent = kv.config.layer_specs.iter().any(|s| s.is_recurrent);
    let mut keep = Vec::with_capacity(active.len());

    for (mut slot, sampled) in active.drain(..).zip(per_slot_results) {
        let tok = sampled.token_id;
        metrics.total_decode_tokens.fetch_add(1, Ordering::Relaxed);
        let itl = slot.last_tok_time.elapsed().as_secs_f64() * 1000.0;
        slot.last_tok_time = Instant::now();
        metrics.itl_histogram.observe_ms(itl);
        slot.itl_ms.push(itl);
        slot.generated.push(tok);
        if slot.params.logprobs || slot.params.top_logprobs > 0 {
            slot.token_logprobs.push(sampled);
        }
        slot.next_input_token = tok;

        if let Some(ref mut g) = slot.grammar {
            let _ = g.accept_token(tok);
        }

        let mut stop_now =
            engine.tokenizer.is_stop_token(tok) || slot.params.stop_tokens.contains(&tok);
        let cancelled = slot_dropped_or_cancelled(&slot);
        let mut finished = stop_now
            || slot.generated.len() >= slot.params.max_tokens
            || slot.seq.seq_len >= max_len
            || cancelled;
        let mut stream_closed = send_token(engine, &slot.stream_tx, tok, finished);

        // Grammar jump-forward: inject deterministic token span via prefill in bulk,
        // keeping `next_input_token = ff[take-1]` so no token is processed twice in KV.
        if !finished
            && !stream_closed
            && let Some(ref mut g) = slot.grammar
        {
            let ff = g.fast_forward_tokens();
            if !ff.is_empty() {
                let room = slot.params.max_tokens.saturating_sub(slot.generated.len());
                let kv_room = max_len.saturating_sub(slot.seq.seq_len);
                let take = ff.len().min(room).min(kv_room);
                if take > 0 {
                    let ff_slice = &ff[..take];
                    let ff_start = slot.seq.seq_len;
                    let mut feed = Vec::with_capacity(take);
                    feed.push(slot.next_input_token);
                    feed.extend_from_slice(&ff_slice[..take - 1]);
                    let ff_ctx = single_lora_ctx(&slot.adapter, &dyn_guard, &engine.model.lora);
                    if kv
                        .ensure_capacity(&engine.dev, &mut slot.seq, ff_start + feed.len())
                        .is_ok()
                        && engine
                            .model
                            .forward_tokens_gpu_with_lora(
                                &feed,
                                &mut kv,
                                &mut slot.seq,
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
                            slot.generated.push(ftok);
                            if slot.params.logprobs || slot.params.top_logprobs > 0 {
                                slot.token_logprobs.push(SampledToken {
                                    token_id: ftok,
                                    logprob: 0.0,
                                    top_logprobs: Vec::new(),
                                });
                            }
                            let is_s = engine.tokenizer.is_stop_token(ftok)
                                || slot.params.stop_tokens.contains(&ftok);
                            let is_f = is_s
                                || slot.generated.len() >= slot.params.max_tokens
                                || slot.seq.seq_len >= max_len;
                            if send_token(engine, &slot.stream_tx, ftok, is_f) {
                                stream_closed = true;
                            }
                            slot.next_input_token = ftok;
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

        if finished || stream_closed {
            let was_cancelled = cancelled || stream_closed;
            let mut full_tokens = Vec::with_capacity(slot.prompt.len() + slot.generated.len());
            full_tokens.extend_from_slice(&slot.prompt);
            full_tokens.extend_from_slice(&slot.generated);
            if !was_cancelled {
                suffix_tree.insert_sequence(&full_tokens);
                if !has_recurrent && slot.adapter == AdapterSource::None {
                    kv.commit_prefix_blocks(&mut slot.seq, &full_tokens);
                    prefix_hints.record_prefix(0, &full_tokens, kv.config.block_size);
                }
            }
            kv.free_sequence(&mut slot.seq);
            let ended_naturally = stop_now
                || slot.generated.len() >= slot.params.max_tokens
                || slot.seq.seq_len >= max_len;
            if was_cancelled && !ended_naturally {
                metrics.total_cancelled.fetch_add(1, Ordering::Relaxed);
            } else {
                metrics.total_completed.fetch_add(1, Ordering::Relaxed);
            }
            finish_slot_output(slot, engine);
        } else {
            keep.push(slot);
        }
    }
    drop(scratch);
    drop(dyn_guard);
    *active = keep;
}

fn collect_slot_seqs_mut_by_indices<'a>(
    active: &'a mut [ActiveSlot],
    indices: &[usize],
) -> Vec<&'a mut SequenceKv> {
    // `indices` are strictly increasing (constructed in `0..active.len()` order).
    let mut out = Vec::with_capacity(indices.len());
    let mut rem = active;
    let mut offset = 0usize;
    for &idx in indices {
        let rel = idx - offset;
        let (_, tail) = rem.split_at_mut(rel);
        let (first, rest) = tail.split_first_mut().expect("valid sorted index");
        out.push(&mut first.seq);
        offset = idx + 1;
        rem = rest;
    }
    out
}

fn collect_active_refs_mut<'a>(
    active: &'a mut [ActiveSlot],
    indices: &[usize],
) -> Vec<&'a mut ActiveSlot> {
    let mut out = Vec::with_capacity(indices.len());
    let mut rem = active;
    let mut offset = 0usize;
    for &idx in indices {
        let rel = idx - offset;
        let (_, tail) = rem.split_at_mut(rel);
        let (first, rest) = tail.split_first_mut().expect("valid sorted index");
        out.push(first);
        offset = idx + 1;
        rem = rest;
    }
    out
}
