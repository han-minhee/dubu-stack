use crate::engine::samplers::{SampledToken, SamplerChain, TopLogprob};
use crate::engine::{
    Engine, EngineError, GenerateParams, GenerationStats, LcgRng, Result, TokenEvent,
};
use crate::grammar::{GrammarSession, VocabMaskIndex};
use dubu_kv::kv::SequenceKv;
use dubu_models::models::scratch::MAX_DECODE_BATCH;
use dubu_models::models::{LoraRuntimeContext, MAX_SPEC_VERIFY_K, ModelError};
use serde::{Deserialize, Serialize};
use std::sync::atomic::{AtomicBool, AtomicU64, AtomicUsize, Ordering};
use std::sync::{Arc, Mutex, mpsc as std_mpsc};
use std::time::Instant;
use tokio::sync::{mpsc, oneshot};

mod decode;
use decode::worker_loop;
mod prefill;
mod scheduler;
#[cfg(test)]
mod tests;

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
            max_batch: 32,
            max_queue_depth: 512,
            prefill_chunk_size: 512,
        }
    }
}

/// Extended scheduling and feature knobs for [`ContinuousBatcher::with_options`].
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(default)]
pub struct BatcherScheduleOptions {
    pub max_prefill_tokens_per_step: usize,
    pub lpm_queue_threshold: usize,
    /// Milliseconds waited per +1 priority boost so background requests cannot starve.
    /// `0` falls back to the default (`2_000` ms).
    pub aging_boost_ms: u64,
    pub enable_suffix_spec: bool,
    pub suffix_max_draft: usize,
    pub enable_compaction_before_preempt: bool,
}

impl Default for BatcherScheduleOptions {
    fn default() -> Self {
        Self {
            max_prefill_tokens_per_step: 512,
            lpm_queue_threshold: 64,
            aging_boost_ms: 2_000,
            enable_suffix_spec: false,
            suffix_max_draft: 5,
            enable_compaction_before_preempt: true,
        }
    }
}

/// Fixed upper bounds (in milliseconds) for [`LatencyHistogram`] buckets.
pub const LATENCY_BUCKET_BOUNDS_MS: [u64; 11] =
    [5, 10, 25, 50, 100, 250, 500, 1_000, 2_500, 5_000, 10_000];

/// Fixed-bucket latency histogram snapshot suitable for Prometheus exposition.
#[derive(Debug, Clone, Default, PartialEq, Serialize, Deserialize)]
pub struct LatencyHistogram {
    pub bucket_bounds_ms: [u64; 11],
    pub buckets: [u64; 12],
    pub count: u64,
    pub sum_ms: f64,
}

impl LatencyHistogram {
    /// Estimate the requested quantile (`0.0..=1.0`) using bucket upper bounds.
    pub fn quantile_ms(&self, q: f64) -> f64 {
        if self.count == 0 {
            return 0.0;
        }
        let target = ((self.count as f64) * q.clamp(0.0, 1.0)).ceil() as u64;
        let mut cum = 0u64;
        for (i, &c) in self.buckets.iter().enumerate() {
            cum += c;
            if cum >= target {
                return if i < LATENCY_BUCKET_BOUNDS_MS.len() {
                    LATENCY_BUCKET_BOUNDS_MS[i] as f64
                } else {
                    self.sum_ms / self.count as f64
                };
            }
        }
        self.sum_ms / self.count as f64
    }
}

struct AtomicLatencyHistogram {
    buckets: [AtomicU64; 12],
    count: AtomicU64,
    sum_us: AtomicU64,
}

impl AtomicLatencyHistogram {
    fn new() -> Self {
        Self {
            buckets: std::array::from_fn(|_| AtomicU64::new(0)),
            count: AtomicU64::new(0),
            sum_us: AtomicU64::new(0),
        }
    }

    fn observe_ms(&self, ms: f64) {
        if !ms.is_finite() || ms < 0.0 {
            return;
        }
        let mut idx = LATENCY_BUCKET_BOUNDS_MS.len();
        for (i, &bound) in LATENCY_BUCKET_BOUNDS_MS.iter().enumerate() {
            if ms <= bound as f64 {
                idx = i;
                break;
            }
        }
        self.buckets[idx].fetch_add(1, Ordering::Relaxed);
        self.count.fetch_add(1, Ordering::Relaxed);
        self.sum_us
            .fetch_add((ms * 1000.0).round() as u64, Ordering::Relaxed);
    }

    fn snapshot(&self) -> LatencyHistogram {
        LatencyHistogram {
            bucket_bounds_ms: LATENCY_BUCKET_BOUNDS_MS,
            buckets: std::array::from_fn(|i| self.buckets[i].load(Ordering::Relaxed)),
            count: self.count.load(Ordering::Relaxed),
            sum_ms: self.sum_us.load(Ordering::Relaxed) as f64 / 1000.0,
        }
    }
}

/// Detailed completion output returned by [`ContinuousBatcher::generate_tokens_detailed`].
///
/// Carries token logprobs, prompt logprobs, and `n > 1` parallel choices without breaking
/// the existing [`TokenEvent`] or [`GenerationStats`] struct layouts.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct SequenceOutput {
    pub tokens: Vec<u32>,
    pub stats: GenerationStats,
    #[serde(default)]
    pub token_logprobs: Vec<SampledToken>,
    #[serde(default)]
    pub prompt_logprobs: Vec<Option<TopLogprob>>,
    #[serde(default)]
    pub choices: Vec<Vec<u32>>,
}

/// Live telemetry snapshot for [`ContinuousBatcher`].
#[derive(Debug, Clone, Default, PartialEq, Serialize, Deserialize)]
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
    #[serde(default)]
    pub total_prefix_lookup_tokens: u64,
    #[serde(default)]
    pub total_jump_forward_tokens: u64,
    #[serde(default)]
    pub total_suffix_draft_proposed: u64,
    #[serde(default)]
    pub total_suffix_draft_accepted: u64,
    #[serde(default)]
    pub total_kv_compactions: u64,
    #[serde(default)]
    pub ttft_histogram: LatencyHistogram,
    #[serde(default)]
    pub itl_histogram: LatencyHistogram,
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
    total_prefix_lookup_tokens: AtomicU64,
    total_jump_forward_tokens: AtomicU64,
    total_suffix_draft_proposed: AtomicU64,
    total_suffix_draft_accepted: AtomicU64,
    total_kv_compactions: AtomicU64,
    ttft_histogram: AtomicLatencyHistogram,
    itl_histogram: AtomicLatencyHistogram,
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
            total_prefix_lookup_tokens: AtomicU64::new(0),
            total_jump_forward_tokens: AtomicU64::new(0),
            total_suffix_draft_proposed: AtomicU64::new(0),
            total_suffix_draft_accepted: AtomicU64::new(0),
            total_kv_compactions: AtomicU64::new(0),
            ttft_histogram: AtomicLatencyHistogram::new(),
            itl_histogram: AtomicLatencyHistogram::new(),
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
            total_prefix_lookup_tokens: self.total_prefix_lookup_tokens.load(Ordering::Relaxed),
            total_jump_forward_tokens: self.total_jump_forward_tokens.load(Ordering::Relaxed),
            total_suffix_draft_proposed: self.total_suffix_draft_proposed.load(Ordering::Relaxed),
            total_suffix_draft_accepted: self.total_suffix_draft_accepted.load(Ordering::Relaxed),
            total_kv_compactions: self.total_kv_compactions.load(Ordering::Relaxed),
            ttft_histogram: self.ttft_histogram.snapshot(),
            itl_histogram: self.itl_histogram.snapshot(),
        }
    }
}

/// Background continuous-batching scheduler (`1..=MAX_DECODE_BATCH` concurrent decode slots).
///
/// Supports Priority + Longest Prefix Match (LPM) + Aging admission, multi-slot chunked prefill,
/// constrained decoding with jump-forward token injection, composable anti-repetition samplers,
/// global suffix speculative decoding with rejection sampling, `n > 1` CoW shared-prefix forks,
/// compaction-before-preemption, streaming preemption resume, and per-slot Multi-LoRA BGMV.
pub struct ContinuousBatcher {
    engine: Arc<Engine>,
    max_batch: usize,
    tx: Option<std_mpsc::SyncSender<PendingRequest>>,
    metrics: Arc<BatcherMetrics>,
}

type ReplySender = oneshot::Sender<Result<(Vec<u32>, GenerationStats)>>;
type DetailedReplySender = oneshot::Sender<Result<SequenceOutput>>;

pub(super) enum BatcherReply {
    Basic(ReplySender),
    Detailed(DetailedReplySender),
}

impl BatcherReply {
    pub(super) fn is_closed(&self) -> bool {
        match self {
            Self::Basic(tx) => tx.is_closed(),
            Self::Detailed(tx) => tx.is_closed(),
        }
    }

    pub(super) fn is_detailed(&self) -> bool {
        matches!(self, Self::Detailed(_))
    }

    pub(super) fn send_ok(self, output: SequenceOutput) {
        match self {
            Self::Basic(tx) => {
                let _ = tx.send(Ok((output.tokens, output.stats)));
            }
            Self::Detailed(tx) => {
                let _ = tx.send(Ok(output));
            }
        }
    }

    pub(super) fn send_err(self, err: EngineError) {
        match self {
            Self::Basic(tx) => {
                let _ = tx.send(Err(err));
            }
            Self::Detailed(tx) => {
                let _ = tx.send(Err(err));
            }
        }
    }
}

pub(super) struct ChoiceGroup {
    pub(super) remaining: usize,
    pub(super) choices: Vec<Vec<u32>>,
    pub(super) choice_logprobs: Vec<Vec<SampledToken>>,
    pub(super) prompt_logprobs: Vec<Option<TopLogprob>>,
    pub(super) reply: Option<BatcherReply>,
    pub(super) primary_stats: Option<GenerationStats>,
    pub(super) failed: Option<EngineError>,
}

pub(super) struct PendingRequest {
    pub(super) prompt_ids: Vec<u32>,
    pub(super) already_generated: Vec<u32>,
    pub(super) already_logprobs: Vec<SampledToken>,
    pub(super) prompt_logprobs: Vec<Option<TopLogprob>>,
    pub(super) params: GenerateParams,
    pub(super) stream_tx: Option<mpsc::UnboundedSender<TokenEvent>>,
    pub(super) cancel: Option<Arc<AtomicBool>>,
    pub(super) reply: BatcherReply,
    pub(super) enqueued_at: Instant,
    pub(super) is_resume: bool,
}

#[derive(Clone, PartialEq, Eq)]
pub(super) enum AdapterSource {
    None,
    Dynamic(String),
    Model(String),
}

pub(super) struct PrefillingSlot {
    pub(super) seq: SequenceKv,
    pub(super) prompt: Vec<u32>,
    pub(super) already_generated: Vec<u32>,
    pub(super) already_logprobs: Vec<SampledToken>,
    pub(super) prompt_logprobs: Vec<Option<TopLogprob>>,
    pub(super) pos: usize,
    pub(super) prefix_reused_tokens: usize,
    pub(super) allow_prefix_recheck: bool,
    pub(super) q4_pinned_positions: Vec<usize>,
    pub(super) q4_commit_pos: usize,
    pub(super) params: GenerateParams,
    pub(super) adapter: AdapterSource,
    pub(super) rng: LcgRng,
    pub(super) sampler: SamplerChain,
    pub(super) grammar: Option<GrammarSession>,
    pub(super) stream_tx: Option<mpsc::UnboundedSender<TokenEvent>>,
    pub(super) cancel: Option<Arc<AtomicBool>>,
    pub(super) reply: Option<BatcherReply>,
    pub(super) t_prefill: Instant,
    pub(super) enqueued_at: Instant,
    pub(super) is_resume: bool,
}

pub(super) struct ActiveSlot {
    seq: SequenceKv,
    prompt: Vec<u32>,
    next_input_token: u32,
    generated: Vec<u32>,
    token_logprobs: Vec<SampledToken>,
    prompt_logprobs: Vec<Option<TopLogprob>>,
    params: GenerateParams,
    adapter: AdapterSource,
    rng: LcgRng,
    sampler: SamplerChain,
    grammar: Option<GrammarSession>,
    stream_tx: Option<mpsc::UnboundedSender<TokenEvent>>,
    cancel: Option<Arc<AtomicBool>>,
    reply: Option<BatcherReply>,
    choice_idx: usize,
    choice_group: Option<Arc<Mutex<ChoiceGroup>>>,
    prompt_tokens: usize,
    prefix_reused_tokens: usize,
    ttft_ms: f64,
    prefill_tok_s: f64,
    decode_start: Instant,
    last_tok_time: Instant,
    enqueued_at: Instant,
    itl_ms: Vec<f64>,
    kv_compactions: usize,
    kv_tokens_evicted: usize,
    draft_proposed: usize,
    draft_accepted: usize,
    adaptive_k: Option<crate::spec::AdaptiveKController>,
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
        let opts = BatcherScheduleOptions {
            max_prefill_tokens_per_step: cfg.prefill_chunk_size.max(1),
            ..BatcherScheduleOptions::default()
        };
        Self::with_options(engine, cfg, opts)
    }

    /// Spawn a background continuous-batching worker with explicit config and scheduling options.
    pub fn with_options(
        engine: Arc<Engine>,
        cfg: BatcherConfig,
        mut opts: BatcherScheduleOptions,
    ) -> Self {
        let clamped_batch = cfg
            .max_batch
            .clamp(1, engine.max_batch().clamp(1, MAX_DECODE_BATCH));
        let queue_cap = cfg.max_queue_depth.max(clamped_batch * 4).max(64);
        let prefill_chunk_size = cfg.prefill_chunk_size.max(1);
        opts.max_prefill_tokens_per_step = opts.max_prefill_tokens_per_step.max(1);
        opts.suffix_max_draft = opts.suffix_max_draft.clamp(1, MAX_SPEC_VERIFY_K - 1);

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
                    opts,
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

    fn enqueue(&self, req: PendingRequest) {
        if let Some(ref tx) = self.tx {
            self.metrics.queued_requests.fetch_add(1, Ordering::Relaxed);
            match tx.try_send(req) {
                Ok(()) => {}
                Err(std_mpsc::TrySendError::Full(failed)) => {
                    self.metrics.queued_requests.fetch_sub(1, Ordering::Relaxed);
                    self.metrics.total_errors.fetch_add(1, Ordering::Relaxed);
                    failed
                        .reply
                        .send_err(EngineError::Model(ModelError::Unsupported(
                            "continuous batcher queue full".into(),
                        )));
                }
                Err(std_mpsc::TrySendError::Disconnected(failed)) => {
                    self.metrics.queued_requests.fetch_sub(1, Ordering::Relaxed);
                    failed
                        .reply
                        .send_err(EngineError::Model(ModelError::Unsupported(
                            "continuous batcher worker stopped".into(),
                        )));
                }
            }
        } else {
            req.reply
                .send_err(EngineError::Model(ModelError::Unsupported(
                    "continuous batcher worker stopped".into(),
                )));
        }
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
        self.enqueue(PendingRequest {
            prompt_ids,
            already_generated: Vec::new(),
            already_logprobs: Vec::new(),
            prompt_logprobs: Vec::new(),
            params,
            stream_tx,
            cancel,
            reply: BatcherReply::Basic(reply_tx),
            enqueued_at: Instant::now(),
            is_resume: false,
        });
        reply_rx
    }

    /// Enqueue token generation returning [`SequenceOutput`] (logprobs, prompt logprobs, `n > 1`).
    pub fn submit_tokens_detailed(
        &self,
        prompt_ids: Vec<u32>,
        params: GenerateParams,
        stream_tx: Option<mpsc::UnboundedSender<TokenEvent>>,
        cancel: Option<Arc<AtomicBool>>,
    ) -> oneshot::Receiver<Result<SequenceOutput>> {
        let (reply_tx, reply_rx) = oneshot::channel();
        self.enqueue(PendingRequest {
            prompt_ids,
            already_generated: Vec::new(),
            already_logprobs: Vec::new(),
            prompt_logprobs: Vec::new(),
            params,
            stream_tx,
            cancel,
            reply: BatcherReply::Detailed(reply_tx),
            enqueued_at: Instant::now(),
            is_resume: false,
        });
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

    /// Run async token generation returning full [`SequenceOutput`].
    pub async fn generate_tokens_detailed(
        &self,
        prompt_ids: Vec<u32>,
        params: GenerateParams,
        stream_tx: Option<mpsc::UnboundedSender<TokenEvent>>,
        cancel: Option<Arc<AtomicBool>>,
    ) -> Result<SequenceOutput> {
        self.submit_tokens_detailed(prompt_ids, params, stream_tx, cancel)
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

    /// Blocking wrapper around [`Self::submit_tokens_detailed`].
    pub fn generate_tokens_detailed_blocking(
        &self,
        prompt_ids: Vec<u32>,
        params: GenerateParams,
        stream_tx: Option<mpsc::UnboundedSender<TokenEvent>>,
        cancel: Option<Arc<AtomicBool>>,
    ) -> Result<SequenceOutput> {
        self.submit_tokens_detailed(prompt_ids, params, stream_tx, cancel)
            .blocking_recv()
            .map_err(|_| {
                EngineError::Model(ModelError::Unsupported(
                    "continuous batcher reply channel dropped".into(),
                ))
            })?
    }
}

pub(super) fn build_vocab_mask_index(engine: &Engine) -> Arc<VocabMaskIndex> {
    Arc::new(VocabMaskIndex::from_tokenizer(&engine.tokenizer))
}

pub(super) fn eos_token_ids(engine: &Engine, params: &GenerateParams) -> Vec<u32> {
    let mut ids = params.stop_tokens.clone();
    ids.push(engine.tokenizer.eos_token_id);
    if let Some(eot) = engine.tokenizer.eot_token_id {
        ids.push(eot);
    }
    ids.sort_unstable();
    ids.dedup();
    ids
}

fn is_cancelled(cancel: &Option<Arc<AtomicBool>>) -> bool {
    cancel
        .as_ref()
        .is_some_and(|flag| flag.load(Ordering::Relaxed))
}

fn pending_dropped_or_cancelled(req: &PendingRequest) -> bool {
    is_cancelled(&req.cancel)
        || req.reply.is_closed()
        || req
            .stream_tx
            .as_ref()
            .is_some_and(mpsc::UnboundedSender::is_closed)
}

fn prefill_dropped_or_cancelled(pf: &PrefillingSlot) -> bool {
    is_cancelled(&pf.cancel)
        || pf.reply.as_ref().is_none_or(BatcherReply::is_closed)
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
    draft_accepted_tokens: usize,
    draft_proposed_tokens: usize,
    kv_compactions: usize,
    kv_tokens_evicted: usize,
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
        draft_accepted_tokens,
        draft_proposed_tokens,
        comm_ms: 0.0,
        rdma_tx_bytes: 0,
        rdma_rx_bytes: 0,
        allreduce_calls: 0,
        kv_compactions,
        kv_tokens_evicted,
        kv_compression_ratio: None,
        npu: Some(engine.npu.stats()),
    }
}

/// Stats for requests that finish before any prefill/decode work (cancelled, preflight-limited).
pub(super) fn zero_timing_stats(
    engine: &Engine,
    prompt_tokens: usize,
    prefix_reused_tokens: usize,
    generated_len: usize,
) -> GenerationStats {
    build_stats(
        engine,
        prompt_tokens,
        prefix_reused_tokens,
        generated_len,
        0.0,
        0.0,
        0.0,
        Vec::new(),
        0,
        0,
        0,
        0,
    )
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
    dyn_reg: &'a dubu_models::models::LoraRegistry,
    model_reg: &'a dubu_models::models::LoraRegistry,
) -> Option<LoraRuntimeContext<'a>> {
    match adapter {
        AdapterSource::None => None,
        AdapterSource::Dynamic(name) => dyn_reg.get(name).map(LoraRuntimeContext::Single),
        AdapterSource::Model(name) => model_reg.get(name).map(LoraRuntimeContext::Single),
    }
}

pub(super) fn uses_default_sampling(params: &GenerateParams) -> bool {
    params.sampler.is_default_chain()
        && params.grammar.is_none()
        && !params.logprobs
        && params.top_logprobs == 0
}

pub(super) fn finish_slot_output(slot: ActiveSlot, engine: &Engine) {
    let stats = build_stats(
        engine,
        slot.prompt_tokens,
        slot.prefix_reused_tokens,
        slot.generated.len(),
        slot.ttft_ms,
        slot.prefill_tok_s,
        slot.decode_start.elapsed().as_secs_f64(),
        slot.itl_ms,
        slot.draft_accepted,
        slot.draft_proposed,
        slot.kv_compactions,
        slot.kv_tokens_evicted,
    );
    if let Some(group_arc) = slot.choice_group {
        let mut grp = group_arc
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        grp.choices[slot.choice_idx] = slot.generated;
        grp.choice_logprobs[slot.choice_idx] = slot.token_logprobs;
        if slot.choice_idx == 0 {
            grp.primary_stats = Some(stats.clone());
        }
        grp.remaining = grp.remaining.saturating_sub(1);
        if grp.remaining == 0
            && let Some(reply) = grp.reply.take()
        {
            if let Some(err) = grp.failed.take() {
                reply.send_err(err);
            } else {
                let primary_tokens = grp.choices.first().cloned().unwrap_or_default();
                let primary_lps = grp.choice_logprobs.first().cloned().unwrap_or_default();
                let primary_stats = grp.primary_stats.take().unwrap_or(stats);
                reply.send_ok(SequenceOutput {
                    tokens: primary_tokens,
                    stats: primary_stats,
                    token_logprobs: primary_lps,
                    prompt_logprobs: std::mem::take(&mut grp.prompt_logprobs),
                    choices: std::mem::take(&mut grp.choices),
                });
            }
        }
    } else if let Some(reply) = slot.reply {
        let choices = if reply.is_detailed() {
            vec![slot.generated.clone()]
        } else {
            Vec::new()
        };
        reply.send_ok(SequenceOutput {
            tokens: slot.generated,
            stats,
            token_logprobs: slot.token_logprobs,
            prompt_logprobs: slot.prompt_logprobs,
            choices,
        });
    }
}

pub(super) fn fail_slot(slot: ActiveSlot, err: EngineError) {
    if let Some(group_arc) = slot.choice_group {
        let mut grp = group_arc
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        grp.remaining = grp.remaining.saturating_sub(1);
        if let Some(reply) = grp.reply.take() {
            reply.send_err(err);
        }
    } else if let Some(reply) = slot.reply {
        reply.send_err(err);
    }
}
