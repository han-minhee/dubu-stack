use std::collections::VecDeque;
use std::sync::atomic::{AtomicBool, AtomicU64, AtomicUsize, Ordering};
use std::sync::{Arc, mpsc as std_mpsc};
use std::time::Instant;

use dubu_kv::{KvError, SequenceKv};
use dubu_models::{LoraRuntimeContext, MAX_SPEC_VERIFY_K, ModelArch, ModelError};
use serde::{Deserialize, Serialize};
use tokio::sync::{mpsc, oneshot};

use crate::{
    Engine, EngineError, GenerateParams, GenerationStats, LcgRng, Result, TokenEvent,
    sample_top_k_p,
};

/// Configuration for [`ContinuousBatcher`].
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(default)]
pub struct BatcherConfig {
    pub max_batch: usize,
    pub max_queue_depth: usize,
    pub prefill_chunk_size: usize,
}

impl Default for BatcherConfig {
    fn default() -> Self {
        Self {
            max_batch: 8,
            max_queue_depth: 256,
            prefill_chunk_size: 512,
        }
    }
}

/// Live telemetry snapshot for [`ContinuousBatcher`].
#[derive(Debug, Clone, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct BatcherStats {
    pub max_batch: usize,
    pub active_slots: usize,
    pub prefilling_slots: usize,
    pub queued_requests: usize,
    pub peak_active_slots: usize,
    pub total_admitted: u64,
    pub total_completed: u64,
    pub total_cancelled: u64,
    pub total_errors: u64,
    pub total_kv_deferrals: u64,
    pub total_kv_preemptions: u64,
    pub total_decode_steps: u64,
    pub total_decode_tokens: u64,
    pub total_prefix_reused_tokens: u64,
}

struct BatcherMetrics {
    max_batch: usize,
    active_slots: AtomicUsize,
    prefilling_slots: AtomicUsize,
    queued_requests: AtomicUsize,
    peak_active_slots: AtomicUsize,
    total_admitted: AtomicU64,
    total_completed: AtomicU64,
    total_cancelled: AtomicU64,
    total_errors: AtomicU64,
    total_kv_deferrals: AtomicU64,
    total_kv_preemptions: AtomicU64,
    total_decode_steps: AtomicU64,
    total_decode_tokens: AtomicU64,
    total_prefix_reused_tokens: AtomicU64,
}

impl BatcherMetrics {
    fn new(max_batch: usize) -> Self {
        Self {
            max_batch,
            active_slots: AtomicUsize::new(0),
            prefilling_slots: AtomicUsize::new(0),
            queued_requests: AtomicUsize::new(0),
            peak_active_slots: AtomicUsize::new(0),
            total_admitted: AtomicU64::new(0),
            total_completed: AtomicU64::new(0),
            total_cancelled: AtomicU64::new(0),
            total_errors: AtomicU64::new(0),
            total_kv_deferrals: AtomicU64::new(0),
            total_kv_preemptions: AtomicU64::new(0),
            total_decode_steps: AtomicU64::new(0),
            total_decode_tokens: AtomicU64::new(0),
            total_prefix_reused_tokens: AtomicU64::new(0),
        }
    }

    fn snapshot(&self) -> BatcherStats {
        BatcherStats {
            max_batch: self.max_batch,
            active_slots: self.active_slots.load(Ordering::Relaxed),
            prefilling_slots: self.prefilling_slots.load(Ordering::Relaxed),
            queued_requests: self.queued_requests.load(Ordering::Relaxed),
            peak_active_slots: self.peak_active_slots.load(Ordering::Relaxed),
            total_admitted: self.total_admitted.load(Ordering::Relaxed),
            total_completed: self.total_completed.load(Ordering::Relaxed),
            total_cancelled: self.total_cancelled.load(Ordering::Relaxed),
            total_errors: self.total_errors.load(Ordering::Relaxed),
            total_kv_deferrals: self.total_kv_deferrals.load(Ordering::Relaxed),
            total_kv_preemptions: self.total_kv_preemptions.load(Ordering::Relaxed),
            total_decode_steps: self.total_decode_steps.load(Ordering::Relaxed),
            total_decode_tokens: self.total_decode_tokens.load(Ordering::Relaxed),
            total_prefix_reused_tokens: self.total_prefix_reused_tokens.load(Ordering::Relaxed),
        }
    }
}

/// Background continuous-batching scheduler (`1..=MAX_SPEC_VERIFY_K` concurrent decode slots).
///
/// Concurrent requests arriving from HTTP handlers or engine callers are queued into a bounded
/// channel and scheduled by a dedicated worker thread supporting prefix caching, KV-pressure
/// admission deferral, interleaved chunked prefill, mid-decode preemption, and per-slot
/// heterogeneous `MultiLoraBgmv` adapters.
pub struct ContinuousBatcher {
    engine: Arc<Engine>,
    max_batch: usize,
    tx: Option<std_mpsc::SyncSender<PendingRequest>>,
    metrics: Arc<BatcherMetrics>,
}

type ReplySender = oneshot::Sender<Result<(Vec<u32>, GenerationStats)>>;

struct PendingRequest {
    prompt_ids: Vec<u32>,
    params: GenerateParams,
    stream_tx: Option<mpsc::UnboundedSender<TokenEvent>>,
    cancel: Option<Arc<AtomicBool>>,
    reply_tx: ReplySender,
}

#[derive(Clone, PartialEq, Eq)]
enum AdapterSource {
    None,
    Dynamic(String),
    Model(String),
}

struct PrefillingSlot {
    seq: SequenceKv,
    prompt: Vec<u32>,
    pos: usize,
    prefix_reused_tokens: usize,
    q4_base_pos: usize,
    q4_commit_pos: usize,
    params: GenerateParams,
    adapter: AdapterSource,
    rng: LcgRng,
    stream_tx: Option<mpsc::UnboundedSender<TokenEvent>>,
    cancel: Option<Arc<AtomicBool>>,
    reply_tx: Option<ReplySender>,
    t_prefill: Instant,
}

struct ActiveSlot {
    seq: SequenceKv,
    prompt: Vec<u32>,
    next_input_token: u32,
    generated: Vec<u32>,
    params: GenerateParams,
    adapter: AdapterSource,
    rng: LcgRng,
    stream_tx: Option<mpsc::UnboundedSender<TokenEvent>>,
    cancel: Option<Arc<AtomicBool>>,
    reply_tx: ReplySender,
    prompt_tokens: usize,
    prefix_reused_tokens: usize,
    ttft_ms: f64,
    prefill_tok_s: f64,
    decode_start: Instant,
    last_tok_time: Instant,
    itl_ms: Vec<f64>,
}

impl Drop for ContinuousBatcher {
    fn drop(&mut self) {
        self.tx.take();
    }
}

impl ContinuousBatcher {
    /// Spawn a background continuous-batching worker for `engine` up to `max_batch` concurrent slots.
    pub fn new(engine: Arc<Engine>, max_batch: usize) -> Self {
        Self::with_config(
            engine,
            BatcherConfig {
                max_batch,
                ..BatcherConfig::default()
            },
        )
    }

    /// Spawn a background continuous-batching worker with explicit [`BatcherConfig`].
    pub fn with_config(engine: Arc<Engine>, cfg: BatcherConfig) -> Self {
        let clamped_batch = cfg
            .max_batch
            .clamp(1, engine.max_batch().clamp(1, MAX_SPEC_VERIFY_K));
        let queue_cap = cfg.max_queue_depth.max(clamped_batch * 4).max(64);
        let prefill_chunk_size = cfg.prefill_chunk_size.max(1);
        let (tx, rx) = std_mpsc::sync_channel::<PendingRequest>(queue_cap);
        let metrics = Arc::new(BatcherMetrics::new(clamped_batch));
        let worker_engine = Arc::clone(&engine);
        let worker_metrics = Arc::clone(&metrics);
        std::thread::Builder::new()
            .name("dubu-batcher".into())
            .spawn(move || {
                worker_loop(
                    worker_engine,
                    rx,
                    clamped_batch,
                    prefill_chunk_size,
                    worker_metrics,
                )
            })
            .expect("spawn dubu-batcher worker thread");
        Self {
            engine,
            max_batch: clamped_batch,
            tx: Some(tx),
            metrics,
        }
    }

    /// Maximum number of concurrent active decode slots handled per step.
    pub fn max_batch(&self) -> usize {
        self.max_batch
    }

    /// Return a lock-free snapshot of batcher queue, concurrency, KV pressure, and decode metrics.
    pub fn stats(&self) -> BatcherStats {
        self.metrics.snapshot()
    }

    /// Enqueue token generation onto the batcher and return a oneshot receiver for completion.
    pub fn submit_tokens(
        &self,
        prompt_ids: Vec<u32>,
        params: GenerateParams,
        stream_tx: Option<mpsc::UnboundedSender<TokenEvent>>,
        cancel: Option<Arc<AtomicBool>>,
    ) -> oneshot::Receiver<Result<(Vec<u32>, GenerationStats)>> {
        let (reply_tx, reply_rx) = oneshot::channel();
        let req = PendingRequest {
            prompt_ids,
            params,
            stream_tx,
            cancel,
            reply_tx,
        };
        if let Some(ref tx) = self.tx {
            self.metrics.queued_requests.fetch_add(1, Ordering::Relaxed);
            match tx.try_send(req) {
                Ok(()) => {}
                Err(std_mpsc::TrySendError::Full(failed)) => {
                    self.metrics.queued_requests.fetch_sub(1, Ordering::Relaxed);
                    self.metrics.total_errors.fetch_add(1, Ordering::Relaxed);
                    let _ = failed
                        .reply_tx
                        .send(Err(EngineError::Model(ModelError::Unsupported(
                            "continuous batcher queue full".into(),
                        ))));
                }
                Err(std_mpsc::TrySendError::Disconnected(failed)) => {
                    self.metrics.queued_requests.fetch_sub(1, Ordering::Relaxed);
                    let _ = failed
                        .reply_tx
                        .send(Err(EngineError::Model(ModelError::Unsupported(
                            "continuous batcher worker stopped".into(),
                        ))));
                }
            }
        } else {
            let _ = req
                .reply_tx
                .send(Err(EngineError::Model(ModelError::Unsupported(
                    "continuous batcher worker stopped".into(),
                ))));
        }
        reply_rx
    }

    /// Run async token generation via the continuous batcher.
    pub async fn generate_tokens(
        &self,
        prompt_ids: Vec<u32>,
        params: GenerateParams,
        stream_tx: Option<mpsc::UnboundedSender<TokenEvent>>,
        cancel: Option<Arc<AtomicBool>>,
    ) -> Result<(Vec<u32>, GenerationStats)> {
        self.submit_tokens(prompt_ids, params, stream_tx, cancel)
            .await
            .map_err(|_| {
                EngineError::Model(ModelError::Unsupported(
                    "continuous batcher reply channel dropped".into(),
                ))
            })?
    }

    /// Tokenize `prompt` and run async text generation via the continuous batcher.
    pub async fn generate_text(
        &self,
        prompt: &str,
        params: &GenerateParams,
    ) -> Result<(String, Vec<u32>, GenerationStats)> {
        let prompt_ids = self
            .engine
            .tokenizer
            .encode(prompt, self.engine.tokenizer.add_bos_token);
        let (ids, stats) = self
            .generate_tokens(prompt_ids, params.clone(), None, None)
            .await?;
        let text = self.engine.tokenizer.decode(&ids, true);
        Ok((text, ids, stats))
    }

    /// Blocking wrapper around [`Self::submit_tokens`] for synchronous callers and tests.
    pub fn generate_tokens_blocking(
        &self,
        prompt_ids: Vec<u32>,
        params: GenerateParams,
        stream_tx: Option<mpsc::UnboundedSender<TokenEvent>>,
        cancel: Option<Arc<AtomicBool>>,
    ) -> Result<(Vec<u32>, GenerationStats)> {
        self.submit_tokens(prompt_ids, params, stream_tx, cancel)
            .blocking_recv()
            .map_err(|_| {
                EngineError::Model(ModelError::Unsupported(
                    "continuous batcher reply channel dropped".into(),
                ))
            })?
    }
}

fn is_cancelled(cancel: &Option<Arc<AtomicBool>>) -> bool {
    cancel
        .as_ref()
        .is_some_and(|flag| flag.load(Ordering::Relaxed))
}

fn pending_dropped_or_cancelled(req: &PendingRequest) -> bool {
    is_cancelled(&req.cancel)
        || req.reply_tx.is_closed()
        || req
            .stream_tx
            .as_ref()
            .is_some_and(mpsc::UnboundedSender::is_closed)
}

fn prefill_dropped_or_cancelled(pf: &PrefillingSlot) -> bool {
    is_cancelled(&pf.cancel)
        || pf.reply_tx.as_ref().is_none_or(oneshot::Sender::is_closed)
        || pf
            .stream_tx
            .as_ref()
            .is_some_and(mpsc::UnboundedSender::is_closed)
}

fn resolve_adapter_source(engine: &Engine, requested: Option<&str>) -> Result<AdapterSource> {
    let dyn_guard = engine
        .dynamic_lora
        .read()
        .unwrap_or_else(std::sync::PoisonError::into_inner);
    if let Some(name) = requested {
        if name.is_empty() || name.eq_ignore_ascii_case("base") {
            return Ok(AdapterSource::None);
        }
        if let Some(ad) = dyn_guard.get(name) {
            if ad.exec_mode.is_merged() {
                return Ok(AdapterSource::None);
            }
            return Ok(AdapterSource::Dynamic(name.to_owned()));
        }
        if let Some(ad) = engine.model.lora.get(name) {
            if ad.exec_mode.is_merged() {
                return Ok(AdapterSource::None);
            }
            return Ok(AdapterSource::Model(name.to_owned()));
        }
        return Err(EngineError::Model(ModelError::Unsupported(format!(
            "unknown LoRA adapter '{name}'"
        ))));
    }
    if let Some(def_name) = dyn_guard.active_default.as_deref()
        && let Some(ad) = dyn_guard.get(def_name)
    {
        if ad.exec_mode.is_merged() {
            return Ok(AdapterSource::None);
        }
        return Ok(AdapterSource::Dynamic(def_name.to_owned()));
    }
    if let Some(def_name) = engine.model.lora.active_default.as_deref()
        && let Some(ad) = engine.model.lora.get(def_name)
        && !ad.exec_mode.is_merged()
    {
        return Ok(AdapterSource::Model(def_name.to_owned()));
    }
    Ok(AdapterSource::None)
}

#[allow(clippy::too_many_arguments)]
fn build_stats(
    engine: &Engine,
    prompt_tokens: usize,
    prefix_reused_tokens: usize,
    generated_len: usize,
    ttft_ms: f64,
    prefill_tok_s: f64,
    decode_secs: f64,
    itl_ms: Vec<f64>,
) -> GenerationStats {
    let decode_toks = generated_len.saturating_sub(1);
    let decode_tok_s = if decode_toks > 0 && decode_secs > 0.0 {
        decode_toks as f64 / decode_secs
    } else {
        0.0
    };
    let tpot_ms = if !itl_ms.is_empty() {
        itl_ms.iter().sum::<f64>() / itl_ms.len() as f64
    } else if decode_tok_s > 0.0 {
        1000.0 / decode_tok_s
    } else {
        0.0
    };
    let bytes_per_tok = engine.model.bytes_per_decode_token() as f64;
    let effective_bandwidth_gbs = (decode_tok_s * bytes_per_tok) / 1.0e9;
    let peak_bandwidth_pct =
        (effective_bandwidth_gbs / engine.dev.profile.estimated_bandwidth_gbs.max(1.0)) * 100.0;
    GenerationStats {
        prompt_tokens,
        prefix_reused_tokens,
        generated_tokens: generated_len,
        ttft_ms,
        tpot_ms,
        itl_ms,
        prefill_tok_s,
        decode_tok_s,
        effective_bandwidth_gbs,
        peak_bandwidth_pct,
        kernel_launches: engine.dev.launch_count(),
        draft_accepted_tokens: 0,
        draft_proposed_tokens: 0,
        comm_ms: 0.0,
        rdma_tx_bytes: 0,
        rdma_rx_bytes: 0,
        allreduce_calls: 0,
        kv_compactions: 0,
        kv_tokens_evicted: 0,
        npu: Some(engine.npu.stats()),
    }
}

fn send_token(
    engine: &Engine,
    stream_tx: &Option<mpsc::UnboundedSender<TokenEvent>>,
    token_id: u32,
    finished: bool,
) -> bool {
    let Some(tx) = stream_tx else {
        return false;
    };
    tx.send(TokenEvent {
        token_id,
        text: engine.tokenizer.decode(&[token_id], true),
        finished,
    })
    .is_err()
}

pub fn cpu_argmax(logits: &[f32]) -> u32 {
    let mut best_idx = 0u32;
    let mut best_val = f32::NEG_INFINITY;
    let mut has_best = false;
    for (i, &v) in logits.iter().enumerate() {
        if v.is_nan() {
            continue;
        }
        if !has_best || v > best_val {
            best_val = v;
            best_idx = i as u32;
            has_best = true;
        }
    }
    best_idx
}

fn single_lora_ctx<'a>(
    adapter: &AdapterSource,
    dyn_reg: &'a dubu_models::LoraRegistry,
    model_reg: &'a dubu_models::LoraRegistry,
) -> Option<LoraRuntimeContext<'a>> {
    match adapter {
        AdapterSource::None => None,
        AdapterSource::Dynamic(name) => dyn_reg.get(name).map(LoraRuntimeContext::Single),
        AdapterSource::Model(name) => model_reg.get(name).map(LoraRuntimeContext::Single),
    }
}

fn worker_loop(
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

fn slot_dropped_or_cancelled(slot: &ActiveSlot) -> bool {
    is_cancelled(&slot.cancel)
        || slot.reply_tx.is_closed()
        || slot
            .stream_tx
            .as_ref()
            .is_some_and(mpsc::UnboundedSender::is_closed)
}

fn prune_pending_cancelled(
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

fn prune_cancelled(engine: &Engine, active: &mut Vec<ActiveSlot>, metrics: &BatcherMetrics) {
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

enum PrefillStart {
    Started(Box<PrefillingSlot>),
    Deferred(PendingRequest),
    Finished,
}

fn start_prefill(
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

enum PrefillStep {
    Continue,
    Ready(Box<ActiveSlot>),
    Done,
}

fn step_prefill_chunk(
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

enum BatchAdapterPlan {
    None,
    SingleDynamic(String),
    SingleModel(String),
    BgmvDynamic(Vec<Option<String>>),
    BgmvModel(Vec<Option<String>>),
    PerSlotFallback,
}

fn plan_batch_adapters(active: &[ActiveSlot]) -> BatchAdapterPlan {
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

fn step_active_batch(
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

#[cfg(test)]
mod tests {
    use super::*;
    use dubu_gguf::{GgmlType, GgufValue, GgufWriter};
    use dubu_kernels::BackendPreference;
    use dubu_models::{LoraDtype, LoraExecMode, LoraTargetPreset, generate_synthetic_lora_gguf};
    use std::path::PathBuf;

    #[test]
    fn cpu_argmax_ignores_nan() {
        assert_eq!(cpu_argmax(&[10.0, f32::NAN, 5.0]), 0);
        assert_eq!(cpu_argmax(&[f32::NAN, 3.0, f32::NAN]), 1);
        assert_eq!(cpu_argmax(&[]), 0);
    }

    fn f32_bytes(v: &[f32]) -> Vec<u8> {
        let mut out = Vec::with_capacity(v.len() * 4);
        for &x in v {
            out.extend_from_slice(&x.to_le_bytes());
        }
        out
    }

    fn write_synthetic_qwen4_engine_gguf(tag: &str) -> PathBuf {
        let h = 16usize;
        let vocab = 24usize;
        let n_layers = 2usize;
        let nh = 2usize;
        let nkv = 1usize;
        let hd = 16usize;
        let rot_dim = 8usize;
        let hc = 2usize;
        let hc_rank = 4usize;
        let dk = 8usize;
        let dv = 8usize;
        let nkh = 2usize;
        let nvh = 2usize;
        let d_conv = 3usize;
        let conv_ch = dk * nkh * 2 + dv * nvh;
        let val_dim = dv * nvh;
        let idx_h = 2usize;
        let idx_d = 8usize;
        let n_experts = 4usize;
        let n_used = 2usize;
        let e_inter = 12usize;
        let s_inter = 8usize;

        let mut w = GgufWriter::new();
        w.add_str("general.architecture", "qwen4exp");
        w.add_u32("qwen4exp.block_count", n_layers as u32);
        w.add_u32("qwen4exp.embedding_length", h as u32);
        w.add_u32("qwen4exp.feed_forward_length", e_inter as u32);
        w.add_u32("qwen4exp.expert_feed_forward_length", e_inter as u32);
        w.add_u32("qwen4exp.expert_shared_feed_forward_length", s_inter as u32);
        w.add_u32("qwen4exp.expert_count", n_experts as u32);
        w.add_u32("qwen4exp.expert_used_count", n_used as u32);
        w.add_u32("qwen4exp.attention.head_count", nh as u32);
        w.add_u32("qwen4exp.attention.head_count_kv", nkv as u32);
        w.add_u32("qwen4exp.attention.key_length", hd as u32);
        w.add_u32("qwen4exp.rope.dimension_count", rot_dim as u32);
        w.add_f32("qwen4exp.rope.freq_base", 10_000.0);
        w.add_f32("qwen4exp.attention.layer_norm_rms_epsilon", 1e-6);
        w.add_u32("qwen4exp.dsv4.hc_mult", hc as u32);
        w.add_u32("qwen4exp.full_attention_interval", 2);
        w.add_u32("qwen4exp.ssm.conv_kernel", d_conv as u32);
        w.add_u32("qwen4exp.ssm.group_count", nkh as u32);
        w.add_u32("qwen4exp.ssm.time_step_rank", nvh as u32);
        w.add_u32("qwen4exp.ssm.state_size", dk as u32);
        w.add_u32("qwen4exp.attention.indexer.head_count", idx_h as u32);
        w.add_u32("qwen4exp.attention.indexer.key_length", idx_d as u32);
        w.add_u32("qwen4exp.attention.indexer.kpool", 2);
        w.add_u32("qwen4exp.attention.indexer.top_k", 4);

        let toks: Vec<GgufValue> = (0..vocab)
            .map(|i| {
                GgufValue::String(if i == 0 {
                    "<bos>".into()
                } else if i == 23 {
                    "<eos>".into()
                } else {
                    format!("t{i}")
                })
            })
            .collect();
        w.add_kv("tokenizer.ggml.tokens", GgufValue::Array(toks));
        w.add_str("tokenizer.ggml.model", "gpt2");
        w.add_u32("tokenizer.ggml.bos_token_id", 0);
        w.add_u32("tokenizer.ggml.eos_token_id", 23);

        let mut seed = 1usize;
        let mut tensors: Vec<(String, Vec<usize>, Vec<u8>)> = Vec::new();
        let add_mat = |ts: &mut Vec<(String, Vec<usize>, Vec<u8>)>,
                       seed: &mut usize,
                       name: &str,
                       cols: usize,
                       rows: usize| {
            *seed += 1;
            let s = *seed;
            let data: Vec<f32> = (0..rows * cols)
                .map(|i| (((i * 7 + s * 13) % 19) as f32 - 9.0) * 0.03)
                .collect();
            ts.push((name.to_owned(), vec![cols, rows], f32_bytes(&data)));
        };
        let add_3d = |ts: &mut Vec<(String, Vec<usize>, Vec<u8>)>,
                      seed: &mut usize,
                      name: &str,
                      cols: usize,
                      rows: usize,
                      slices: usize| {
            *seed += 1;
            let s = *seed;
            let data: Vec<f32> = (0..slices * rows * cols)
                .map(|i| (((i * 11 + s * 5) % 17) as f32 - 8.0) * 0.03)
                .collect();
            ts.push((name.to_owned(), vec![cols, rows, slices], f32_bytes(&data)));
        };
        let add_vec = |ts: &mut Vec<(String, Vec<usize>, Vec<u8>)>, name: &str, len: usize| {
            ts.push((name.to_owned(), vec![len], f32_bytes(&vec![1.0f32; len])));
        };

        add_mat(&mut tensors, &mut seed, "token_embd.weight", h, vocab);
        add_mat(&mut tensors, &mut seed, "output.weight", h, vocab);
        add_vec(&mut tensors, "hc_head_norm.weight", h);
        add_mat(
            &mut tensors,
            &mut seed,
            "hc_head_down.weight",
            hc * h,
            hc_rank,
        );
        add_mat(&mut tensors, &mut seed, "hc_head_up.weight", hc_rank, hc);

        for l in 0..n_layers {
            for pfx in [format!("blk.{l}.hc_attn"), format!("blk.{l}.hc_ffn")] {
                add_vec(&mut tensors, &format!("{pfx}_norm.weight"), h);
                add_mat(
                    &mut tensors,
                    &mut seed,
                    &format!("{pfx}_down.weight"),
                    hc * h,
                    hc_rank,
                );
                add_mat(
                    &mut tensors,
                    &mut seed,
                    &format!("{pfx}_up.weight"),
                    hc_rank,
                    hc,
                );
                add_mat(
                    &mut tensors,
                    &mut seed,
                    &format!("{pfx}_inject.weight"),
                    hc * h,
                    hc,
                );
            }
            add_mat(
                &mut tensors,
                &mut seed,
                &format!("blk.{l}.ffn_gate_inp.weight"),
                h,
                n_experts,
            );
            add_3d(
                &mut tensors,
                &mut seed,
                &format!("blk.{l}.ffn_gate_exps.weight"),
                h,
                e_inter,
                n_experts,
            );
            add_3d(
                &mut tensors,
                &mut seed,
                &format!("blk.{l}.ffn_up_exps.weight"),
                h,
                e_inter,
                n_experts,
            );
            add_3d(
                &mut tensors,
                &mut seed,
                &format!("blk.{l}.ffn_down_exps.weight"),
                e_inter,
                h,
                n_experts,
            );
            add_mat(
                &mut tensors,
                &mut seed,
                &format!("blk.{l}.ffn_gate_shexp.weight"),
                h,
                s_inter,
            );
            add_mat(
                &mut tensors,
                &mut seed,
                &format!("blk.{l}.ffn_up_shexp.weight"),
                h,
                s_inter,
            );
            add_mat(
                &mut tensors,
                &mut seed,
                &format!("blk.{l}.ffn_down_shexp.weight"),
                s_inter,
                h,
            );
            add_mat(
                &mut tensors,
                &mut seed,
                &format!("blk.{l}.ffn_gate_inp_shexp.weight"),
                h,
                1,
            );
        }

        // Layer 0: DeltaNet
        add_mat(&mut tensors, &mut seed, "blk.0.attn_qkv.weight", h, conv_ch);
        add_mat(
            &mut tensors,
            &mut seed,
            "blk.0.attn_gate.weight",
            h,
            val_dim,
        );
        add_mat(&mut tensors, &mut seed, "blk.0.ssm_beta.weight", h, nvh);
        add_mat(&mut tensors, &mut seed, "blk.0.ssm_alpha.weight", h, nvh);
        add_vec(&mut tensors, "blk.0.ssm_dt.bias", nvh);
        add_vec(&mut tensors, "blk.0.ssm_a", nvh);
        add_vec(&mut tensors, "blk.0.ssm_conv1d.weight", d_conv * conv_ch);
        add_vec(&mut tensors, "blk.0.ssm_norm.weight", dv);
        add_mat(&mut tensors, &mut seed, "blk.0.ssm_out.weight", val_dim, h);

        // Layer 1: QSA
        add_mat(
            &mut tensors,
            &mut seed,
            "blk.1.attn_q.weight",
            h,
            2 * nh * hd,
        );
        add_mat(&mut tensors, &mut seed, "blk.1.attn_k.weight", h, nkv * hd);
        add_mat(&mut tensors, &mut seed, "blk.1.attn_v.weight", h, nkv * hd);
        add_mat(
            &mut tensors,
            &mut seed,
            "blk.1.attn_output.weight",
            nh * hd,
            h,
        );
        add_vec(&mut tensors, "blk.1.attn_q_norm.weight", hd);
        add_vec(&mut tensors, "blk.1.attn_k_norm.weight", hd);
        add_mat(
            &mut tensors,
            &mut seed,
            "blk.1.attn_indexer_q.weight",
            h,
            idx_h * idx_d,
        );
        add_mat(
            &mut tensors,
            &mut seed,
            "blk.1.attn_indexer_k.weight",
            h,
            idx_d,
        );
        add_vec(&mut tensors, "blk.1.attn_indexer_q_norm.weight", idx_d);
        add_vec(&mut tensors, "blk.1.attn_indexer_k_norm.weight", idx_d);

        for (name, dims, bytes) in &tensors {
            w.add_tensor(name, dims.clone(), GgmlType::F32, bytes);
        }

        let path = std::env::temp_dir().join(format!(
            "dubu_batcher_qwen4_{tag}_{}.gguf",
            std::process::id()
        ));
        w.write_to(&path).unwrap();
        path
    }

    #[test]
    fn continuous_batcher_matches_sequential_mixed_lora_and_lengths() {
        let model_path = write_synthetic_qwen4_engine_gguf("mixed_lora");
        let dev = dubu_kernels::UmaDevice::init(BackendPreference::Auto).unwrap();
        let cfg = crate::EngineConfig {
            load_options: dubu_models::LoadOptions {
                repack_soa: true,
                use_cache: false,
                ..dubu_models::LoadOptions::default()
            },
            max_context_len: 64,
            kv_dtype: dubu_kv::KvDType::F16,
            max_batch: 8,
            ..crate::EngineConfig::default()
        };
        let engine = Arc::new(Engine::load(dev, &model_path, cfg).unwrap());
        assert!(engine.model.supports_decode_batch());

        let pid = std::process::id();
        let lora_a_path = std::env::temp_dir().join(format!("dubu_batcher_lora_a_{pid}.gguf"));
        let lora_b_path = std::env::temp_dir().join(format!("dubu_batcher_lora_b_{pid}.gguf"));
        generate_synthetic_lora_gguf(
            Some(&model_path),
            Some(&engine.model.config),
            &lora_a_path,
            4,
            8.0,
            LoraDtype::Bf16,
            LoraTargetPreset::AttnDnShared,
            0.25,
            101,
            None,
        )
        .unwrap();
        generate_synthetic_lora_gguf(
            Some(&model_path),
            Some(&engine.model.config),
            &lora_b_path,
            4,
            8.0,
            LoraDtype::Bf16,
            LoraTargetPreset::Attn,
            0.25,
            202,
            None,
        )
        .unwrap();

        engine
            .load_lora_runtime(
                &lora_a_path,
                Some("a".into()),
                1.0,
                LoraExecMode::FusedWave32,
                Some(LoraDtype::Bf16),
            )
            .unwrap();
        engine
            .load_lora_runtime(
                &lora_b_path,
                Some("b".into()),
                1.0,
                LoraExecMode::FusedWave32,
                Some(LoraDtype::Bf16),
            )
            .unwrap();

        let prompts: [Vec<u32>; 4] = [
            vec![1, 2, 3],
            vec![4, 5, 6, 7, 8],
            vec![9, 10],
            vec![11, 12, 13, 14, 15, 16, 17],
        ];
        let adapters: [Option<&str>; 4] = [None, Some("a"), Some("b"), Some("a")];

        let mut seq_expected = Vec::new();
        for i in 0..4 {
            let params = GenerateParams {
                max_tokens: 6,
                temperature: 0.0,
                stop_tokens: vec![],
                lora_adapter: adapters[i].map(str::to_owned),
                ..GenerateParams::default()
            };
            let (toks, _stats) = engine.generate_tokens(&prompts[i], &params, None).unwrap();
            assert_eq!(toks.len(), 6);
            seq_expected.push(toks);
        }

        let batcher = Arc::new(ContinuousBatcher::new(Arc::clone(&engine), 8));
        let mut handles = Vec::new();
        for i in 0..4 {
            let b = Arc::clone(&batcher);
            let p = prompts[i].clone();
            let ad = adapters[i].map(str::to_owned);
            handles.push(std::thread::spawn(move || {
                let (stx, mut srx) = mpsc::unbounded_channel();
                let params = GenerateParams {
                    max_tokens: 6,
                    temperature: 0.0,
                    stop_tokens: vec![],
                    lora_adapter: ad,
                    ..GenerateParams::default()
                };
                let (toks, stats) = b
                    .generate_tokens_blocking(p, params, Some(stx), None)
                    .unwrap();
                let mut streamed = Vec::new();
                while let Ok(ev) = srx.try_recv() {
                    streamed.push(ev.token_id);
                }
                (toks, streamed, stats)
            }));
        }

        for (i, h) in handles.into_iter().enumerate() {
            let (toks, streamed, stats) = h.join().unwrap();
            assert_eq!(toks, seq_expected[i], "slot {i} token mismatch");
            assert_eq!(streamed, seq_expected[i], "slot {i} stream mismatch");
            assert_eq!(stats.generated_tokens, 6);
        }

        let _ = std::fs::remove_file(model_path);
        let _ = std::fs::remove_file(lora_a_path);
        let _ = std::fs::remove_file(lora_b_path);
    }

    #[test]
    fn continuous_batcher_isolates_bad_requests_and_clamps_max_batch() {
        let model_path = write_synthetic_qwen4_engine_gguf("batcher_chaos");
        let dev = dubu_kernels::UmaDevice::init(BackendPreference::Auto).unwrap();
        let cfg = crate::EngineConfig {
            kv_dtype: dubu_kv::KvDType::F16,
            max_context_len: 64,
            max_batch: 4,
            ..crate::EngineConfig::default()
        };
        let engine = Arc::new(Engine::load(dev, &model_path, cfg).unwrap());
        let batcher = ContinuousBatcher::new(Arc::clone(&engine), 64);
        assert_eq!(batcher.max_batch(), 4);

        let rx_bad_tok = batcher.submit_tokens(
            vec![999],
            GenerateParams {
                max_tokens: 4,
                temperature: 0.0,
                ..GenerateParams::default()
            },
            None,
            None,
        );
        let rx_bad_len = batcher.submit_tokens(
            vec![1; 128],
            GenerateParams {
                max_tokens: 4,
                temperature: 0.0,
                ..GenerateParams::default()
            },
            None,
            None,
        );
        let rx_ok_1 = batcher.submit_tokens(
            vec![1, 2, 3],
            GenerateParams {
                max_tokens: 4,
                temperature: 0.0,
                ..GenerateParams::default()
            },
            None,
            None,
        );
        let rx_ok_2 = batcher.submit_tokens(
            vec![2, 3, 4],
            GenerateParams {
                max_tokens: 4,
                temperature: 0.7,
                top_k: 4,
                top_p: 0.9,
                ..GenerateParams::default()
            },
            None,
            None,
        );

        assert!(rx_bad_tok.blocking_recv().unwrap().is_err());
        assert!(rx_bad_len.blocking_recv().unwrap().is_err());
        assert!(!rx_ok_1.blocking_recv().unwrap().unwrap().0.is_empty());
        assert!(!rx_ok_2.blocking_recv().unwrap().unwrap().0.is_empty());
        drop(batcher);
        assert_eq!(engine.kv_used_blocks(), 0);

        let _ = std::fs::remove_file(model_path);
    }
}
