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

mod decode;
use decode::worker_loop;
mod prefill;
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
