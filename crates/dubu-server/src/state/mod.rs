use crate::serving::ChatMessage;
use crate::serving::Device;
use crate::serving::KvDType;
use crate::serving::LoadOptions;
use crate::serving::{
    BatcherConfig, BatcherScheduleOptions, ContinuousBatcher, Engine, EngineConfig, GenerateParams,
    GenerationStats, KvCompactionMode, KvCompactionParams, suffix_batcher_requested,
};
use anyhow::{Context, Result};
use axum::Json;
use axum::http::StatusCode;
use axum::http::header::RETRY_AFTER;
use axum::response::{IntoResponse, Response};
use serde::{Deserialize, Serialize};
use serde_json::{Value, json};
use std::collections::{BTreeMap, VecDeque};
use std::path::PathBuf;
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
use std::sync::{Arc, Mutex};
use std::time::Duration;
use tokio::sync::{Mutex as AsyncMutex, Notify, OwnedSemaphorePermit, Semaphore};

use crate::*;

mod models;

#[derive(Debug, Clone, Copy, Default, Serialize, Deserialize, PartialEq, Eq)]
#[serde(rename_all = "lowercase")]
pub enum ModelRole {
    #[default]
    Generation,
    Embedding,
    Live,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct CatalogModel {
    pub id: String,
    pub path: PathBuf,
    pub max_context_len: usize,
    pub kv_dtype: KvDType,
    pub repack_soa: bool,
    #[serde(default)]
    pub max_batch: Option<usize>,
    #[serde(default)]
    pub ssd_offload: SsdOffloadConfig,
    #[serde(default)]
    pub role: ModelRole,
    #[serde(default)]
    pub npu_offload: NpuOffloadConfig,
}

#[derive(Debug, Clone, Copy, Serialize, Deserialize, PartialEq, Eq)]
#[serde(rename_all = "lowercase")]
pub enum ModelLoadState {
    Unloaded,
    Loading,
    Loaded,
    Sleeping,
}

pub(super) type HttpError = (StatusCode, Json<Value>);

pub(super) type ResolvedSlot = (String, Arc<Engine>, Option<Arc<ContinuousBatcher>>);

pub(super) type ResolvedEngineAndLora = (
    String,
    Arc<Engine>,
    Option<Arc<ContinuousBatcher>>,
    Option<String>,
);

pub(super) struct ModelSlot {
    pub(super) spec: CatalogModel,
    pub(super) state: ModelLoadState,
    pub(super) failed: bool,
    pub(super) generation: u64,
    pub(super) last_used_seq: u64,
    pub(super) created_at: u64,
    pub(super) engine: Option<Arc<Engine>>,
    pub(super) batcher: Option<Arc<ContinuousBatcher>>,
}

pub(crate) struct StoredResponse {
    pub(crate) id: String,
    pub(crate) body: Value,
    pub(crate) messages: Vec<ChatMessage>,
    pub(crate) cancel: Option<Arc<AtomicBool>>,
}

pub(super) struct CancelOnDrop(Arc<AtomicBool>);

impl Drop for CancelOnDrop {
    fn drop(&mut self) {
        self.0.store(true, Ordering::Relaxed);
    }
}

pub(super) struct LoadGuard {
    pub(super) slots: Arc<Mutex<BTreeMap<String, ModelSlot>>>,
    pub(super) id: String,
    pub(super) start_gen: u64,
    pub(super) armed: bool,
}

impl Drop for LoadGuard {
    fn drop(&mut self) {
        if !self.armed {
            return;
        }
        let mut slots = self
            .slots
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        if let Some(slot) = slots.get_mut(&self.id)
            && slot.generation == self.start_gen
            && slot.state == ModelLoadState::Loading
        {
            slot.engine = None;
            slot.batcher = None;
            slot.state = ModelLoadState::Unloaded;
            slot.failed = true;
        }
    }
}

/// Derive continuous-batcher configuration while keeping prefill chunk size aligned
/// with the engine's prefill scratch budget (up to 512 tokens) and decoupled from
/// HTTP request concurrency (`server.max_concurrent_requests`).
pub(crate) fn batcher_config_for_server(
    engine_max_batch: usize,
    max_concurrent_requests: usize,
    suffix_batcher: bool,
    suffix_max_draft: usize,
) -> (BatcherConfig, BatcherScheduleOptions) {
    let prefill_chunk_size = engine_max_batch.clamp(1, 512);
    if engine_max_batch < 64 {
        tracing::warn!(
            engine_max_batch,
            prefill_chunk_size,
            "engine.max_batch below 64 clamps prefill_chunk_size and slows MoE/long-prompt prefill; set server.max_concurrent_requests to limit HTTP concurrency instead"
        );
    }
    let max_queue_depth = BatcherConfig::default()
        .max_queue_depth
        .max(max_concurrent_requests.saturating_mul(4));
    let cfg = BatcherConfig {
        max_batch: engine_max_batch.max(1),
        max_queue_depth,
        prefill_chunk_size,
    };
    let opts = BatcherScheduleOptions {
        max_prefill_tokens_per_step: prefill_chunk_size,
        enable_suffix_spec: suffix_batcher,
        suffix_max_draft: if suffix_batcher && suffix_max_draft > 0 {
            suffix_max_draft
        } else {
            BatcherScheduleOptions::default().suffix_max_draft
        },
        ..BatcherScheduleOptions::default()
    };
    (cfg, opts)
}

pub(super) fn batcher_for_engine(
    engine: &Arc<Engine>,
    max_concurrent_requests: usize,
    suffix_batcher: bool,
    suffix_max_draft: usize,
) -> Option<Arc<ContinuousBatcher>> {
    if engine.model.supports_decode_batch_for_kv(engine.kv_dtype()) {
        let (cfg, opts) = batcher_config_for_server(
            engine.max_batch(),
            max_concurrent_requests,
            suffix_batcher,
            suffix_max_draft,
        );
        Some(Arc::new(ContinuousBatcher::with_options(
            Arc::clone(engine),
            cfg,
            opts,
        )))
    } else {
        None
    }
}

/// Resolve the batcher suffix-speculation flag from config and `DUBU_SPEC_SUFFIX_BATCHER`.
pub(crate) fn suffix_batcher_for_stack(stack: &DubuConfig) -> bool {
    suffix_batcher_requested(stack.engine.speculative.suffix_batcher)
}

/// Whether a request should run on the continuous batcher.
///
/// Plain requests keep the existing batcher route. When batcher suffix speculation is
/// enabled (`engine.speculative.suffix_batcher` or `DUBU_SPEC_SUFFIX_BATCHER=1`), a
/// suffix-only speculative request (`engine.speculative.strategy=suffix`) is also routed
/// to the batcher so its `GlobalSuffixTree` path is reachable; ngram, MTP, self-draft,
/// and NPU requests keep the direct engine path.
pub(crate) fn batcher_eligible_for_params(params: &GenerateParams, suffix_batcher: bool) -> bool {
    (!params.speculative.is_active() || (suffix_batcher && params.speculative.is_suffix()))
        && params.kv_compaction.mode == KvCompactionMode::Off
}

pub(crate) enum GenerationCallError {
    Timeout,
    Other(anyhow::Error),
}

pub(crate) fn timeout_error_response() -> Response {
    crate::error::openai_error(
        StatusCode::GATEWAY_TIMEOUT,
        "timeout_error",
        "request_timeout",
        "request timed out",
    )
}

pub(super) async fn run_generation_with_timeout<F>(
    state: &ServerState,
    model_id: &str,
    fut: F,
) -> std::result::Result<(String, Vec<u32>, GenerationStats), GenerationCallError>
where
    F: std::future::Future<Output = Result<(String, Vec<u32>, GenerationStats)>>,
{
    match tokio::time::timeout(state.request_timeout(), fut).await {
        Ok(Ok(res)) => Ok(res),
        Ok(Err(e)) => Err(GenerationCallError::Other(e)),
        Err(_) => {
            state.record_timeout(model_id);
            Err(GenerationCallError::Timeout)
        }
    }
}

pub(crate) async fn run_text_generation_with_timeout(
    state: &ServerState,
    engine: Arc<Engine>,
    batcher: Option<Arc<ContinuousBatcher>>,
    model_id: &str,
    prompt: String,
    params: GenerateParams,
) -> std::result::Result<(String, Vec<u32>, GenerationStats), GenerationCallError> {
    let suffix_batcher = state.suffix_batcher_enabled();
    run_generation_with_timeout(
        state,
        model_id,
        run_text_generation(engine, batcher, suffix_batcher, prompt, params),
    )
    .await
}

pub(super) async fn run_token_generation_with_timeout(
    state: &ServerState,
    engine: Arc<Engine>,
    batcher: Option<Arc<ContinuousBatcher>>,
    model_id: &str,
    ids: Vec<u32>,
    params: GenerateParams,
) -> std::result::Result<(String, Vec<u32>, GenerationStats), GenerationCallError> {
    let suffix_batcher = state.suffix_batcher_enabled();
    run_generation_with_timeout(
        state,
        model_id,
        run_token_generation(engine, batcher, suffix_batcher, ids, params),
    )
    .await
}

pub(crate) async fn run_text_generation(
    engine: Arc<Engine>,
    batcher: Option<Arc<ContinuousBatcher>>,
    suffix_batcher: bool,
    prompt: String,
    params: GenerateParams,
) -> Result<(String, Vec<u32>, GenerationStats)> {
    let ids = engine
        .tokenizer
        .encode(&prompt, engine.tokenizer.add_bos_token);
    run_token_generation(engine, batcher, suffix_batcher, ids, params).await
}

pub(super) async fn run_token_generation(
    engine: Arc<Engine>,
    batcher: Option<Arc<ContinuousBatcher>>,
    suffix_batcher: bool,
    ids: Vec<u32>,
    params: GenerateParams,
) -> Result<(String, Vec<u32>, GenerationStats)> {
    let cancel = Arc::new(AtomicBool::new(false));
    let _cancel_guard = CancelOnDrop(Arc::clone(&cancel));
    if let Some(ref b) = batcher
        && batcher_eligible_for_params(&params, suffix_batcher)
    {
        let (out_ids, stats) = b.generate_tokens(ids, params, None, Some(cancel)).await?;
        let text = engine.tokenizer.decode(&out_ids, true);
        return Ok((text, out_ids, stats));
    }
    Ok(tokio::task::spawn_blocking(move || {
        let (out_ids, stats) =
            engine.generate_tokens_cancellable(&ids, &params, None, Some(cancel))?;
        let text = engine.tokenizer.decode(&out_ids, true);
        Ok::<_, crate::serving::EngineError>((text, out_ids, stats))
    })
    .await??)
}

#[derive(Debug, Clone, Default)]
pub struct ServerDefaults {
    pub speculative: crate::serving::SpeculativeConfig,
    pub kv_compaction: KvCompactionParams,
    pub live_model: Option<String>,
    pub tts_url: Option<String>,
    pub stt_url: Option<String>,
    pub audio_bearer: Option<String>,
    pub reasoning: bool,
}

pub(super) const MAX_RESPONSE_HISTORY: usize = 256;

#[derive(Default)]
pub(crate) struct ServerMetrics {
    pub(crate) requests_total: AtomicU64,
    pub(crate) requests_in_flight: AtomicU64,
    pub(crate) requests_waiting_admission: AtomicU64,
    pub(crate) requests_queued_total: AtomicU64,
    pub(crate) requests_rejected_busy: AtomicU64,
    pub(crate) requests_timed_out: AtomicU64,
    pub(crate) requests_failed: AtomicU64,
    pub(crate) requests_cancelled: AtomicU64,
}

#[derive(Debug, Clone, Default, Serialize)]
pub struct ServerMetricsSnapshot {
    pub requests_total: u64,
    pub requests_in_flight: u64,
    pub requests_waiting_admission: u64,
    pub requests_queued_total: u64,
    pub requests_rejected_busy: u64,
    pub requests_timed_out: u64,
    pub requests_failed: u64,
    pub requests_cancelled: u64,
}

pub(crate) struct InFlightGuard(Arc<ServerMetrics>);

impl Drop for InFlightGuard {
    fn drop(&mut self) {
        self.0.requests_in_flight.fetch_sub(1, Ordering::Relaxed);
    }
}

pub(crate) struct AdmissionWaitGuard(Arc<ServerMetrics>);

impl Drop for AdmissionWaitGuard {
    fn drop(&mut self) {
        self.0
            .requests_waiting_admission
            .fetch_sub(1, Ordering::Relaxed);
    }
}

pub struct ServerState {
    pub dev: Device,
    pub server_cfg: ServerStackConfig,
    pub dubu_cfg: DubuConfig,
    pub cached_npu: NpuCapability,
    pub default_max_batch: usize,
    pub reserve_ram_fraction: Option<f64>,
    pub(crate) api_key: Option<String>,
    pub(crate) admin_key: Option<String>,
    #[cfg(feature = "media")]
    pub(crate) media_service: Option<Arc<crate::media::MediaService>>,
    pub(crate) media_upstream: Option<crate::supervisor::MediaUpstream>,
    #[cfg(feature = "media")]
    pub(crate) http_client: reqwest::Client,
    pub(crate) admission_hook: Option<crate::supervisor::AdmissionHook>,
    pub(crate) coordination_file: Option<PathBuf>,
    pub(super) concurrency: Arc<Semaphore>,
    pub(super) lru_seq: Arc<AtomicU64>,
    pub(super) slots: Arc<Mutex<BTreeMap<String, ModelSlot>>>,
    pub(super) load_lock: Arc<AsyncMutex<()>>,
    pub(super) fixed_model: bool,
    pub(super) suffix_batcher: bool,
    pub(crate) defaults: ServerDefaults,
    pub(super) device_lost: AtomicBool,
    pub(crate) draining: AtomicBool,
    pub(crate) drain_notify: Arc<Notify>,
    pub(super) responses_store: Mutex<VecDeque<StoredResponse>>,
    pub(crate) metrics: Arc<ServerMetrics>,
    pub(crate) metrics_registry: Arc<crate::metrics::MetricsRegistry>,
    pub(crate) idle: Arc<crate::idle::IdleTracker>,
    pub(super) request_timeout_ms_override: AtomicU64,
    pub(super) queue_wait_timeout_ms_override: AtomicU64,
    pub(super) max_admission_waiters_override: AtomicU64,
}

pub(crate) fn is_fatal_device_error(msg: &str) -> bool {
    let lower = msg.to_ascii_lowercase();
    lower.contains("device was lost")
        || lower.contains("device is lost")
        || lower.contains("device_poison")
        || lower.contains("vkallocatememory")
        || lower.contains("error_device_lost")
        || lower.contains("hsa_status_error")
        || lower.contains("hiperror")
        || lower.contains("memory fault")
        || lower.contains("illegal address")
        || lower.contains("gpu hang")
        || lower.contains("usb4 send failed")
        || lower.contains("usb4 recv failed")
        || lower.contains("usb4-rdma collective")
        || lower.contains("usb4 recv timed out")
        || lower.contains("connectionclosed")
        || lower.contains("transportreset")
        || lower.contains("rdma_write_imm")
        || lower.contains("usb4-rdma error")
        || lower.contains("peer or link failed")
        || lower.contains("transporterr")
}

pub(crate) fn validate_sampling_params(
    temperature: f32,
    top_p: f32,
) -> std::result::Result<(), HttpError> {
    if !temperature.is_finite() || temperature < 0.0 {
        return Err((
            StatusCode::BAD_REQUEST,
            Json(
                json!({"error": {"message": "temperature must be a finite number >= 0", "type": "invalid_request_error", "code": "invalid_temperature"}}),
            ),
        ));
    }
    if !top_p.is_finite() || !(0.0..=1.0).contains(&top_p) {
        return Err((
            StatusCode::BAD_REQUEST,
            Json(
                json!({"error": {"message": "top_p must be a finite number in [0, 1]", "type": "invalid_request_error", "code": "invalid_top_p"}}),
            ),
        ));
    }
    Ok(())
}

pub(super) fn hardware_default_stack(dev: &Device) -> (DubuConfig, NpuCapability) {
    let npu = crate::serving::probe_npu();
    let ram = MemoryBudget::detect_system_ram();
    let cores = std::thread::available_parallelism()
        .map(|n| n.get())
        .unwrap_or(4);
    let stack = DubuConfig::for_hardware(&dev.profile, &npu, ram, cores);
    (stack, npu)
}

impl ServerState {
    pub fn with_request_timeout(self, timeout: Duration) -> Self {
        self.set_request_timeout(Some(timeout));
        self
    }

    pub fn set_request_timeout(&self, timeout: Option<Duration>) {
        let ms = timeout.map_or(0, |d| {
            u64::try_from(d.as_millis().max(1)).unwrap_or(u64::MAX)
        });
        self.request_timeout_ms_override
            .store(ms, Ordering::Relaxed);
    }

    pub(crate) fn suffix_batcher_enabled(&self) -> bool {
        self.suffix_batcher
    }

    pub fn begin_drain(&self) {
        self.draining.store(true, Ordering::SeqCst);
        self.drain_notify.notify_waiters();
    }

    pub fn is_draining(&self) -> bool {
        self.draining.load(Ordering::Acquire)
    }

    pub fn set_queue_wait_timeout(&self, timeout: Option<Duration>) {
        let encoded = match timeout {
            None => 0,
            Some(d) if d.is_zero() => u64::MAX,
            Some(d) => u64::try_from(d.as_millis()).unwrap_or(u64::MAX - 1).max(1),
        };
        self.queue_wait_timeout_ms_override
            .store(encoded, Ordering::Relaxed);
    }

    pub fn set_max_admission_waiters(&self, max_waiters: Option<usize>) {
        self.max_admission_waiters_override
            .store(max_waiters.unwrap_or(0) as u64, Ordering::Relaxed);
    }

    pub(crate) fn queue_wait_timeout(&self) -> Duration {
        let override_ms = self.queue_wait_timeout_ms_override.load(Ordering::Relaxed);
        if override_ms == u64::MAX {
            return Duration::ZERO;
        }
        if override_ms > 0 {
            return Duration::from_millis(override_ms);
        }
        if let Ok(raw) = std::env::var("DUBU_SERVER_QUEUE_WAIT_MS")
            && let Ok(ms) = raw.trim().parse::<u64>()
        {
            return Duration::from_millis(ms);
        }
        if self.server_cfg.max_concurrent_requests <= 1 {
            Duration::from_millis(200)
        } else {
            (self.request_timeout() / 4).min(Duration::from_secs(30))
        }
    }

    pub(crate) fn max_admission_waiters(&self) -> usize {
        let override_val = self.max_admission_waiters_override.load(Ordering::Relaxed);
        if override_val > 0 {
            return override_val as usize;
        }
        self.server_cfg
            .max_concurrent_requests
            .saturating_mul(2)
            .clamp(32, 512)
    }

    pub(crate) fn try_enter_admission_wait(&self) -> Option<AdmissionWaitGuard> {
        let cap = self.max_admission_waiters() as u64;
        let mut cur = self
            .metrics
            .requests_waiting_admission
            .load(Ordering::Relaxed);
        loop {
            if cur >= cap {
                return None;
            }
            match self
                .metrics
                .requests_waiting_admission
                .compare_exchange_weak(cur, cur + 1, Ordering::AcqRel, Ordering::Relaxed)
            {
                Ok(_) => return Some(AdmissionWaitGuard(Arc::clone(&self.metrics))),
                Err(next) => cur = next,
            }
        }
    }

    pub async fn wait_for_drain(&self, timeout: Duration) {
        let deadline = tokio::time::Instant::now() + timeout;
        while self.metrics.requests_in_flight.load(Ordering::Acquire) > 0 {
            if tokio::time::Instant::now() >= deadline {
                break;
            }
            tokio::time::sleep(Duration::from_millis(25)).await;
        }
    }

    pub(crate) fn request_timeout(&self) -> Duration {
        let override_ms = self.request_timeout_ms_override.load(Ordering::Relaxed);
        if override_ms > 0 {
            Duration::from_millis(override_ms)
        } else {
            Duration::from_secs(self.server_cfg.request_timeout_secs.max(1))
        }
    }

    pub(crate) fn enter_request(&self) -> InFlightGuard {
        self.metrics.requests_total.fetch_add(1, Ordering::Relaxed);
        self.metrics
            .requests_in_flight
            .fetch_add(1, Ordering::Relaxed);
        InFlightGuard(Arc::clone(&self.metrics))
    }

    pub fn metrics_snapshot(&self) -> ServerMetricsSnapshot {
        ServerMetricsSnapshot {
            requests_total: self.metrics.requests_total.load(Ordering::Relaxed),
            requests_in_flight: self.metrics.requests_in_flight.load(Ordering::Relaxed),
            requests_waiting_admission: self
                .metrics
                .requests_waiting_admission
                .load(Ordering::Relaxed),
            requests_queued_total: self.metrics.requests_queued_total.load(Ordering::Relaxed),
            requests_rejected_busy: self.metrics.requests_rejected_busy.load(Ordering::Relaxed),
            requests_timed_out: self.metrics.requests_timed_out.load(Ordering::Relaxed),
            requests_failed: self.metrics.requests_failed.load(Ordering::Relaxed),
            requests_cancelled: self.metrics.requests_cancelled.load(Ordering::Relaxed),
        }
    }

    pub(crate) fn record_timeout(&self, model_id: &str) {
        record_timeout_metrics(&self.metrics, &self.metrics_registry, model_id);
    }

    pub(crate) fn record_timeout_once(
        &self,
        model_id: &str,
        failure_recorded: &std::sync::atomic::AtomicBool,
    ) {
        record_timeout_metrics_once(
            &self.metrics,
            &self.metrics_registry,
            model_id,
            failure_recorded,
        );
    }

    pub(crate) fn record_worker_error_once(
        &self,
        model_id: &str,
        route: &str,
        err: &str,
        failure_recorded: &std::sync::atomic::AtomicBool,
    ) {
        if !failure_recorded.swap(true, Ordering::AcqRel) {
            self.metrics_registry.record_model_failure(model_id);
            self.note_error(route, err);
        }
    }

    pub(crate) fn note_error(&self, route: &str, err: &str) -> StatusCode {
        tracing::error!(route = %route, error = %err, "request failed");
        self.metrics.requests_failed.fetch_add(1, Ordering::Relaxed);
        let lower = err.to_ascii_lowercase();
        if lower.contains("exceeds max context length") || lower.contains("out of vocab bounds") {
            return StatusCode::BAD_REQUEST;
        }
        if lower.contains("out of physical blocks")
            || lower.contains("continuous batcher queue full")
        {
            return StatusCode::SERVICE_UNAVAILABLE;
        }
        if is_fatal_device_error(err) {
            if !self.device_lost.swap(true, Ordering::SeqCst) {
                tracing::error!(
                    "fatal GPU device loss detected; marking unhealthy and exiting for supervisor restart"
                );
                let slots = Arc::clone(&self.slots);
                tokio::spawn(async move {
                    let engines: Vec<Arc<Engine>> = {
                        let guard = slots
                            .lock()
                            .unwrap_or_else(std::sync::PoisonError::into_inner);
                        guard
                            .values()
                            .filter_map(|s| s.engine.as_ref().map(Arc::clone))
                            .collect()
                    };
                    for eng in engines {
                        let _ = eng.shutdown_workers();
                    }
                    tokio::time::sleep(std::time::Duration::from_millis(250)).await;
                    std::process::exit(86);
                });
            }
            StatusCode::SERVICE_UNAVAILABLE
        } else {
            StatusCode::INTERNAL_SERVER_ERROR
        }
    }

    pub fn with_defaults(mut self, defaults: ServerDefaults) -> Self {
        self.defaults = defaults;
        self
    }

    pub fn with_auth_keys(mut self, api_key: Option<String>, admin_key: Option<String>) -> Self {
        self.api_key = api_key.filter(|s| !s.trim().is_empty());
        self.admin_key = admin_key.filter(|s| !s.trim().is_empty());
        self
    }

    #[cfg(feature = "media")]
    pub fn with_media_service(mut self, service: Arc<crate::media::MediaService>) -> Self {
        self.media_service = Some(service);
        self
    }

    pub fn with_media_upstream(mut self, upstream: crate::supervisor::MediaUpstream) -> Self {
        self.media_upstream = Some(upstream);
        self
    }

    pub fn with_admission(
        mut self,
        hook: crate::supervisor::AdmissionHook,
        coordination_file: Option<PathBuf>,
    ) -> Self {
        self.admission_hook = Some(hook);
        self.coordination_file = coordination_file;
        self
    }

    fn build(
        dev: Device,
        slots: BTreeMap<String, ModelSlot>,
        stack: DubuConfig,
        npu: NpuCapability,
        fixed_model: bool,
        initial_lru_seq: u64,
    ) -> Self {
        let max_concurrent = stack.server.max_concurrent_requests.max(1);
        let api_key = stack
            .server
            .api_key_file
            .as_deref()
            .and_then(|p| crate::auth::read_secret_file(p).ok());
        let admin_key = stack
            .server
            .admin_key_file
            .as_deref()
            .and_then(|p| crate::auth::read_secret_file(p).ok());
        let coordination_file = stack.admission.coordination_file.clone();
        let suffix_batcher = suffix_batcher_for_stack(&stack);
        let dubu_cfg = stack.clone();
        #[cfg(feature = "media")]
        let http_client = reqwest::Client::builder()
            .no_proxy()
            .connect_timeout(Duration::from_secs(5))
            .build()
            .unwrap_or_else(|_| reqwest::Client::new());
        Self {
            dev,
            server_cfg: stack.server,
            dubu_cfg,
            cached_npu: npu,
            default_max_batch: stack.engine.max_batch.max(1),
            reserve_ram_fraction: stack.engine.reserve_ram_fraction,
            api_key,
            admin_key,
            #[cfg(feature = "media")]
            media_service: None,
            media_upstream: None,
            #[cfg(feature = "media")]
            http_client,
            admission_hook: None,
            coordination_file,
            concurrency: Arc::new(Semaphore::new(max_concurrent)),
            lru_seq: Arc::new(AtomicU64::new(initial_lru_seq)),
            slots: Arc::new(Mutex::new(slots)),
            load_lock: Arc::new(AsyncMutex::new(())),
            fixed_model,
            suffix_batcher,
            defaults: ServerDefaults::default(),
            device_lost: AtomicBool::new(false),
            draining: AtomicBool::new(false),
            drain_notify: Arc::new(Notify::new()),
            responses_store: Mutex::new(VecDeque::new()),
            metrics: Arc::new(ServerMetrics::default()),
            metrics_registry: Arc::new(crate::metrics::MetricsRegistry::default()),
            idle: Arc::new(crate::idle::IdleTracker::default()),
            request_timeout_ms_override: AtomicU64::new(0),
            queue_wait_timeout_ms_override: AtomicU64::new(0),
            max_admission_waiters_override: AtomicU64::new(0),
        }
    }

    pub fn new(dev: Device, catalog: Vec<CatalogModel>) -> Self {
        let (stack, npu) = hardware_default_stack(&dev);
        Self::with_stack_and_npu(dev, catalog, stack, npu)
    }

    pub fn with_config(dev: Device, catalog: Vec<CatalogModel>, stack: DubuConfig) -> Self {
        let npu = crate::serving::probe_npu();
        Self::with_stack_and_npu(dev, catalog, stack, npu)
    }

    fn with_stack_and_npu(
        dev: Device,
        catalog: Vec<CatalogModel>,
        stack: DubuConfig,
        npu: NpuCapability,
    ) -> Self {
        let slots = catalog
            .into_iter()
            .map(|spec| {
                (
                    spec.id.clone(),
                    ModelSlot {
                        spec,
                        state: ModelLoadState::Unloaded,
                        failed: false,
                        generation: 0,
                        last_used_seq: 0,
                        created_at: crate::compact::epoch_secs(),
                        engine: None,
                        batcher: None,
                    },
                )
            })
            .collect();
        Self::build(dev, slots, stack, npu, false, 1)
    }

    pub fn with_loaded_engine_config(
        dev: Device,
        id: impl Into<String>,
        path: PathBuf,
        engine: Arc<Engine>,
        stack: DubuConfig,
        npu: NpuCapability,
    ) -> Self {
        let spec = CatalogModel {
            id: id.into(),
            path,
            max_context_len: engine.model.config.max_context_len,
            kv_dtype: engine.kv_dtype(),
            repack_soa: true,
            max_batch: Some(engine.max_batch()),
            ssd_offload: stack.ssd.clone(),
            role: ModelRole::default(),
            npu_offload: engine.npu.config.clone(),
        };
        Self::from_engine_slot(dev, spec, engine, stack, npu, false)
    }

    /// Keep the distributed engine resident for the lifetime of its workers.
    pub fn with_fixed_engine_config(
        dev: Device,
        spec: CatalogModel,
        engine: Arc<Engine>,
        stack: DubuConfig,
        npu: NpuCapability,
    ) -> Self {
        Self::from_engine_slot(dev, spec, engine, stack, npu, true)
    }

    fn from_engine_slot(
        dev: Device,
        spec: CatalogModel,
        engine: Arc<Engine>,
        stack: DubuConfig,
        npu: NpuCapability,
        fixed_model: bool,
    ) -> Self {
        let batcher = batcher_for_engine(
            &engine,
            stack.server.max_concurrent_requests,
            suffix_batcher_for_stack(&stack),
            stack.engine.speculative.k,
        );
        let slots = BTreeMap::from([(
            spec.id.clone(),
            ModelSlot {
                spec,
                state: ModelLoadState::Loaded,
                failed: false,
                generation: 0,
                last_used_seq: 1,
                created_at: crate::compact::epoch_secs(),
                engine: Some(engine),
                batcher,
            },
        )]);
        Self::build(dev, slots, stack, npu, fixed_model, 2)
    }

    pub async fn load_model(&self, id: &str) -> Result<()> {
        self.load_model_with_mode(id, false).await?;
        Ok(())
    }

    pub async fn load_model_with_mode(&self, id: &str, async_load: bool) -> Result<ModelLoadState> {
        let max_loaded = self.server_cfg.max_loaded_models.max(1);
        let fixed_model = self.fixed_model;
        let start_gen = {
            let mut slots = self
                .slots
                .lock()
                .unwrap_or_else(std::sync::PoisonError::into_inner);
            let slot = slots.get_mut(id).context("unknown model")?;
            if slot.state == ModelLoadState::Loaded && slot.engine.is_some() {
                slot.last_used_seq = self.lru_seq.fetch_add(1, Ordering::Relaxed);
                return Ok(ModelLoadState::Loaded);
            }
            if slot.state == ModelLoadState::Loading && async_load {
                return Ok(ModelLoadState::Loading);
            }
            slot.state = ModelLoadState::Loading;
            slot.failed = false;
            slot.generation
        };

        let dev = self.dev.clone();
        let slots_arc = Arc::clone(&self.slots);
        let load_lock = Arc::clone(&self.load_lock);
        let lru_seq = Arc::clone(&self.lru_seq);
        let default_max_batch = self.default_max_batch;
        let reserve_ram_fraction = self.reserve_ram_fraction;
        let memory_tiers = self.dubu_cfg.memory.clone();
        let suffix_batcher = self.suffix_batcher;
        let suffix_max_draft = self.dubu_cfg.engine.speculative.k;
        let max_concurrent_requests = self.server_cfg.max_concurrent_requests;
        let model_id = id.to_owned();

        let task = tokio::spawn(async move {
            let _lock = load_lock.lock().await;
            let spec = {
                let mut slots = slots_arc
                    .lock()
                    .unwrap_or_else(std::sync::PoisonError::into_inner);
                {
                    let slot = slots.get_mut(&model_id).context("unknown model")?;
                    if slot.generation != start_gen {
                        anyhow::bail!("model '{model_id}' unloaded during load");
                    }
                    if slot.state == ModelLoadState::Loaded && slot.engine.is_some() {
                        slot.last_used_seq = lru_seq.fetch_add(1, Ordering::Relaxed);
                        return Ok(());
                    }
                }
                if !fixed_model {
                    loop {
                        let loaded_count = slots
                            .iter()
                            .filter(|(k, s)| k.as_str() != model_id && s.engine.is_some())
                            .count();
                        if loaded_count < max_loaded {
                            break;
                        }
                        let victim = slots
                            .iter()
                            .filter(|(k, s)| k.as_str() != model_id && s.engine.is_some())
                            .min_by_key(|(_, s)| s.last_used_seq)
                            .map(|(k, _)| k.clone());
                        if let Some(victim_id) = victim
                            && let Some(vslot) = slots.get_mut(&victim_id)
                        {
                            tracing::info!(
                                evicted_model = %victim_id,
                                loading_model = %model_id,
                                max_loaded_models = max_loaded,
                                "evicting LRU model slot to respect max_loaded_models"
                            );
                            vslot.engine = None;
                            vslot.batcher = None;
                            vslot.state = ModelLoadState::Unloaded;
                            vslot.failed = false;
                        } else {
                            break;
                        }
                    }
                }
                let slot = slots.get_mut(&model_id).context("unknown model")?;
                slot.state = ModelLoadState::Loading;
                slot.failed = false;
                slot.spec.clone()
            };

            let mut guard = LoadGuard {
                slots: Arc::clone(&slots_arc),
                id: model_id.clone(),
                start_gen,
                armed: true,
            };

            let max_batch = spec.max_batch.unwrap_or(default_max_batch).max(1);
            let join_res = tokio::task::spawn_blocking(move || {
                Engine::load(
                    dev,
                    &spec.path,
                    EngineConfig {
                        load_options: LoadOptions {
                            repack_soa: spec.repack_soa,
                            ssd_offload: spec.ssd_offload,
                            ..LoadOptions::default()
                        },
                        max_context_len: spec.max_context_len,
                        kv_dtype: spec.kv_dtype,
                        max_batch,
                        npu_offload: spec.npu_offload,
                        memory_tiers,
                        reserve_ram_fraction,
                        ..EngineConfig::default()
                    },
                )
            })
            .await;

            match join_res {
                Ok(Ok(engine)) => {
                    let engine = Arc::new(engine);
                    let batcher = batcher_for_engine(
                        &engine,
                        max_concurrent_requests,
                        suffix_batcher,
                        suffix_max_draft,
                    );
                    let mut dropped_res = None;
                    {
                        let mut slots = slots_arc
                            .lock()
                            .unwrap_or_else(std::sync::PoisonError::into_inner);
                        let slot = slots.get_mut(&model_id).context("unknown model")?;
                        guard.armed = false;
                        if slot.generation == start_gen {
                            slot.batcher = batcher;
                            slot.engine = Some(engine);
                            slot.state = ModelLoadState::Loaded;
                            slot.failed = false;
                            slot.last_used_seq = lru_seq.fetch_add(1, Ordering::Relaxed);
                        } else {
                            // Unload raced while loading; drop newly loaded engine outside lock.
                            dropped_res = Some((engine, batcher));
                        }
                    }
                    drop(dropped_res);
                    Ok(())
                }
                Ok(Err(err)) => {
                    {
                        let mut slots = slots_arc
                            .lock()
                            .unwrap_or_else(std::sync::PoisonError::into_inner);
                        if let Some(slot) = slots.get_mut(&model_id)
                            && slot.generation == start_gen
                        {
                            slot.engine = None;
                            slot.batcher = None;
                            slot.state = ModelLoadState::Unloaded;
                            slot.failed = true;
                        }
                        guard.armed = false;
                    }
                    Err(err.into())
                }
                Err(join_err) => {
                    drop(guard);
                    Err(anyhow::anyhow!("model load task failed: {join_err}"))
                }
            }
        });

        if async_load {
            return Ok(ModelLoadState::Loading);
        }
        task.await??;
        let slots = self
            .slots
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        if slots
            .get(id)
            .is_some_and(|s| s.state == ModelLoadState::Loaded && s.engine.is_some())
        {
            Ok(ModelLoadState::Loaded)
        } else {
            anyhow::bail!("model '{id}' was unloaded during load")
        }
    }
}

impl ServerState {
    pub(crate) fn draining_response() -> Response {
        (
            StatusCode::SERVICE_UNAVAILABLE,
            [(RETRY_AFTER, "5")],
            Json(json!({
                "error": {
                    "message": "server is draining; retry another replica",
                    "type": "server_busy",
                    "code": "server_draining",
                }
            })),
        )
            .into_response()
    }

    pub(crate) fn busy_response(&self, message: &str) -> Response {
        self.metrics
            .requests_rejected_busy
            .fetch_add(1, Ordering::Relaxed);
        (
            StatusCode::SERVICE_UNAVAILABLE,
            [(RETRY_AFTER, "1")],
            Json(json!({
                "error": {
                    "message": message,
                    "type": "server_busy",
                }
            })),
        )
            .into_response()
    }

    pub fn acquire_request_slot(&self) -> std::result::Result<OwnedSemaphorePermit, Response> {
        if self.is_draining() {
            return Err(Self::draining_response());
        }
        self.concurrency
            .clone()
            .try_acquire_owned()
            .map_err(|_| self.busy_response("server busy: max_concurrent_requests reached"))
    }

    /// Acquire an HTTP concurrency slot, waiting briefly in a bounded admission queue
    /// when all slots are transiently occupied by active requests or stream handoffs.
    pub async fn acquire_request_slot_async(
        &self,
    ) -> std::result::Result<OwnedSemaphorePermit, Response> {
        if self.is_draining() {
            return Err(Self::draining_response());
        }
        if let Ok(permit) = self.concurrency.clone().try_acquire_owned() {
            return Ok(permit);
        }
        let wait_budget = self.queue_wait_timeout();
        if wait_budget.is_zero() {
            return Err(self.busy_response("server busy: max_concurrent_requests reached"));
        }
        let Some(_wait_guard) = self.try_enter_admission_wait() else {
            return Err(self.busy_response("server busy: admission queue full"));
        };
        let drain_notified = self.drain_notify.notified();
        tokio::pin!(drain_notified);
        if self.is_draining() {
            return Err(Self::draining_response());
        }
        let acquire = self.concurrency.clone().acquire_owned();
        tokio::select! {
            biased;
            _ = &mut drain_notified => Err(Self::draining_response()),
            res = acquire => match res {
                Ok(permit) => {
                    if self.is_draining() {
                        drop(permit);
                        Err(Self::draining_response())
                    } else {
                        self.metrics
                            .requests_queued_total
                            .fetch_add(1, Ordering::Relaxed);
                        Ok(permit)
                    }
                }
                Err(_) => Err(self.busy_response("server busy: max_concurrent_requests reached")),
            },
            _ = tokio::time::sleep(wait_budget) => {
                Err(self.busy_response("server busy: max_concurrent_requests reached"))
            }
        }
    }

    pub(crate) fn resolve_slot(
        &self,
        model: Option<&str>,
    ) -> std::result::Result<ResolvedSlot, HttpError> {
        if self.device_lost.load(Ordering::Relaxed) {
            return Err((
                StatusCode::SERVICE_UNAVAILABLE,
                Json(json!({
                    "error": {
                        "message": "inference node unhealthy (GPU/transport fault); awaiting restart",
                        "type": "server_error"
                    }
                })),
            ));
        }
        let mut slots = self
            .slots
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        if let Some(id) = model.filter(|s| !s.is_empty()) {
            let Some(slot) = slots.get_mut(id) else {
                return Err((
                    StatusCode::NOT_FOUND,
                    Json(
                        json!({"error": {"message": format!("unknown model '{id}'"), "type": "invalid_request_error"}}),
                    ),
                ));
            };
            let Some(ref eng) = slot.engine else {
                return Err((
                    StatusCode::SERVICE_UNAVAILABLE,
                    Json(
                        json!({"error": {"message": format!("model '{id}' is not loaded"), "type": "server_error"}}),
                    ),
                ));
            };
            slot.last_used_seq = self.lru_seq.fetch_add(1, Ordering::Relaxed);
            return Ok((id.to_owned(), eng.clone(), slot.batcher.clone()));
        }
        // Fallback to first loaded model only when caller omitted model.
        for (id, slot) in slots.iter_mut() {
            if let Some(ref eng) = slot.engine {
                slot.last_used_seq = self.lru_seq.fetch_add(1, Ordering::Relaxed);
                return Ok((id.clone(), eng.clone(), slot.batcher.clone()));
            }
        }
        Err((
            StatusCode::SERVICE_UNAVAILABLE,
            Json(
                json!({"error": {"message": "no model is currently loaded", "type": "server_error"}}),
            ),
        ))
    }

    pub(crate) fn resolve_engine(
        &self,
        model: Option<&str>,
    ) -> std::result::Result<(String, Arc<Engine>), HttpError> {
        let (id, eng, _) = self.resolve_slot(model)?;
        Ok((id, eng))
    }

    pub(crate) fn loaded_model_ids(&self) -> Vec<String> {
        let slots = self
            .slots
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        slots
            .iter()
            .filter(|(_, s)| s.state == ModelLoadState::Loaded && s.engine.is_some())
            .map(|(k, _)| k.clone())
            .collect()
    }

    pub(crate) fn store_response(&self, rec: StoredResponse) {
        let mut store = self
            .responses_store
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        store_response_in(&mut store, rec);
    }

    pub(crate) fn update_stored_response(&self, id: &str, body: Value, messages: Vec<ChatMessage>) {
        let mut store = self
            .responses_store
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        update_stored_response_in(&mut store, id, body, messages);
    }

    pub(crate) fn get_stored_response(&self, id: &str) -> Option<Value> {
        let store = self
            .responses_store
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        store
            .iter()
            .rev()
            .find(|r| r.id == id)
            .map(|r| r.body.clone())
    }

    pub(crate) fn delete_stored_response(&self, id: &str) -> bool {
        let mut store = self
            .responses_store
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        delete_stored_response_in(&mut store, id, &self.metrics)
    }

    pub(crate) fn cancel_stored_response(&self, id: &str) -> Option<Value> {
        let mut store = self
            .responses_store
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        cancel_stored_response_in(&mut store, id, &self.metrics)
    }

    pub(crate) fn get_response_history(&self, id: &str) -> Option<Vec<ChatMessage>> {
        let store = self
            .responses_store
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        store
            .iter()
            .rev()
            .find(|r| r.id == id)
            .map(|r| r.messages.clone())
    }

    pub fn resolve_live_slot(
        &self,
        requested: Option<&str>,
    ) -> std::result::Result<ResolvedSlot, HttpError> {
        if self.device_lost.load(Ordering::Relaxed) {
            return Err((
                StatusCode::SERVICE_UNAVAILABLE,
                Json(json!({
                    "error": {
                        "message": "inference node unhealthy (GPU/transport fault); awaiting restart",
                        "type": "server_error"
                    }
                })),
            ));
        }
        let slots = self
            .slots
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        if let Some(id) = requested
            && let Some(slot) = slots.get(id)
            && let Some(ref eng) = slot.engine
        {
            return Ok((id.to_owned(), eng.clone(), slot.batcher.clone()));
        }
        if let Some(live_id) = self.defaults.live_model.as_deref()
            && let Some(slot) = slots.get(live_id)
            && let Some(ref eng) = slot.engine
        {
            return Ok((live_id.to_owned(), eng.clone(), slot.batcher.clone()));
        }
        for (id, slot) in slots.iter() {
            if slot.spec.role == ModelRole::Live
                && let Some(ref eng) = slot.engine
            {
                return Ok((id.clone(), eng.clone(), slot.batcher.clone()));
            }
        }
        for (id, slot) in slots.iter() {
            if let Some(ref eng) = slot.engine {
                return Ok((id.clone(), eng.clone(), slot.batcher.clone()));
            }
        }
        Err((
            StatusCode::SERVICE_UNAVAILABLE,
            Json(
                json!({"error": {"message": "no model is currently loaded", "type": "server_error"}}),
            ),
        ))
    }
}

fn record_timeout_metrics(
    metrics: &ServerMetrics,
    registry: &crate::metrics::MetricsRegistry,
    model_id: &str,
) {
    metrics.requests_timed_out.fetch_add(1, Ordering::Relaxed);
    registry.record_model_failure(model_id);
}

fn record_timeout_metrics_once(
    metrics: &ServerMetrics,
    registry: &crate::metrics::MetricsRegistry,
    model_id: &str,
    failure_recorded: &std::sync::atomic::AtomicBool,
) {
    if !failure_recorded.swap(true, Ordering::AcqRel) {
        record_timeout_metrics(metrics, registry, model_id);
    }
}

fn store_response_in(store: &mut VecDeque<StoredResponse>, rec: StoredResponse) {
    store.retain(|r| r.id != rec.id);
    while store.len() >= MAX_RESPONSE_HISTORY {
        // Prefer evicting the oldest terminal record; if every record still holds a cancel
        // handle (e.g. client disconnects before terminal update), evict and cancel the oldest
        // so history stays strictly bounded at MAX_RESPONSE_HISTORY.
        if let Some(evict_idx) = store.iter().position(|r| r.cancel.is_none()) {
            store.remove(evict_idx);
        } else if let Some(evicted) = store.pop_front()
            && let Some(cancel) = evicted.cancel
        {
            cancel.store(true, Ordering::Relaxed);
        }
    }
    store.push_back(rec);
}

fn update_stored_response_in(
    store: &mut VecDeque<StoredResponse>,
    id: &str,
    body: Value,
    messages: Vec<ChatMessage>,
) {
    if let Some(rec) = store.iter_mut().rev().find(|r| r.id == id) {
        let current_status = rec.body.get("status").and_then(Value::as_str);
        // Refuse overwriting terminal states (cancelled/failed/completed/incomplete); allow
        // in_progress or status-less records only.
        if current_status.is_some_and(|s| s != "in_progress") {
            return;
        }
        rec.body = body;
        rec.messages = messages;
        rec.cancel = None;
    }
}

fn delete_stored_response_in(
    store: &mut VecDeque<StoredResponse>,
    id: &str,
    metrics: &ServerMetrics,
) -> bool {
    let before = store.len();
    let mut cancelled = false;
    store.retain(|r| {
        if r.id == id {
            if let Some(cancel) = &r.cancel {
                cancel.store(true, Ordering::Relaxed);
                cancelled = true;
            }
            false
        } else {
            true
        }
    });
    if cancelled {
        metrics.requests_cancelled.fetch_add(1, Ordering::Relaxed);
    }
    store.len() < before
}

fn cancel_stored_response_in(
    store: &mut VecDeque<StoredResponse>,
    id: &str,
    metrics: &ServerMetrics,
) -> Option<Value> {
    let rec = store.iter_mut().rev().find(|r| r.id == id)?;
    if let Some(cancel) = rec.cancel.take() {
        cancel.store(true, Ordering::Relaxed);
        metrics.requests_cancelled.fetch_add(1, Ordering::Relaxed);
        if let Some(obj) = rec.body.as_object_mut() {
            obj.insert("status".to_owned(), json!("cancelled"));
        }
    }
    Some(rec.body.clone())
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::sync::atomic::AtomicBool;

    fn stored(id: &str, status: &str, cancel: Option<Arc<AtomicBool>>) -> StoredResponse {
        StoredResponse {
            id: id.to_owned(),
            body: json!({"id": id, "status": status}),
            messages: vec![ChatMessage {
                role: "user".to_owned(),
                content: id.to_owned(),
            }],
            cancel,
        }
    }

    fn stats(prompt_tokens: usize, prefix_reused_tokens: usize) -> GenerationStats {
        GenerationStats {
            prompt_tokens,
            prefix_reused_tokens,
            generated_tokens: 2,
            ttft_ms: 10.0,
            tpot_ms: 5.0,
            itl_ms: vec![5.0],
            prefill_tok_s: 100.0,
            decode_tok_s: 100.0,
            effective_bandwidth_gbs: 1.0,
            peak_bandwidth_pct: 1.0,
            kernel_launches: 1,
            draft_accepted_tokens: 0,
            draft_proposed_tokens: 0,
            comm_ms: 0.0,
            rdma_tx_bytes: 0,
            rdma_rx_bytes: 0,
            allreduce_calls: 0,
            kv_compactions: 0,
            kv_tokens_evicted: 0,
            kv_compression_ratio: None,
            npu: None,
        }
    }

    #[test]
    fn store_response_evicts_oldest_terminal_never_active() {
        let mut store = VecDeque::new();
        let active_flag = Arc::new(AtomicBool::new(false));
        store.push_back(stored(
            "active",
            "in_progress",
            Some(Arc::clone(&active_flag)),
        ));
        for i in 0..(MAX_RESPONSE_HISTORY - 1) {
            store.push_back(stored(&format!("t{i}"), "completed", None));
        }
        assert_eq!(store.len(), MAX_RESPONSE_HISTORY);
        store_response_in(&mut store, stored("new", "completed", None));
        assert_eq!(store.len(), MAX_RESPONSE_HISTORY);
        let active = store
            .iter()
            .find(|r| r.id == "active")
            .expect("active response must survive eviction");
        assert!(active.cancel.is_some());
        assert!(!active_flag.load(Ordering::Relaxed));
        assert!(!store.iter().any(|r| r.id == "t0"));
        assert!(store.iter().any(|r| r.id == "new"));
        assert!(store.iter().any(|r| r.id == "t1"));

        // When every entry is still active, stay hard-capped at MAX_RESPONSE_HISTORY.
        let mut all_active = VecDeque::new();
        let oldest_flag = Arc::new(AtomicBool::new(false));
        all_active.push_back(stored("a0", "in_progress", Some(Arc::clone(&oldest_flag))));
        for i in 1..MAX_RESPONSE_HISTORY {
            all_active.push_back(stored(
                &format!("a{i}"),
                "in_progress",
                Some(Arc::new(AtomicBool::new(false))),
            ));
        }
        store_response_in(
            &mut all_active,
            stored(
                "a_new",
                "in_progress",
                Some(Arc::new(AtomicBool::new(false))),
            ),
        );
        assert_eq!(all_active.len(), MAX_RESPONSE_HISTORY);
        assert!(!all_active.iter().any(|r| r.id == "a0"));
        assert!(oldest_flag.load(Ordering::Relaxed));
        assert!(all_active.iter().any(|r| r.id == "a_new"));
    }

    #[test]
    fn delete_stored_response_cancels_and_counts_once() {
        let mut store = VecDeque::new();
        let metrics = ServerMetrics::default();
        let flag = Arc::new(AtomicBool::new(false));
        store.push_back(stored("r1", "in_progress", Some(Arc::clone(&flag))));
        assert!(delete_stored_response_in(&mut store, "r1", &metrics));
        assert!(flag.load(Ordering::Relaxed));
        assert_eq!(metrics.requests_cancelled.load(Ordering::Relaxed), 1);
        assert!(!delete_stored_response_in(&mut store, "r1", &metrics));
        assert_eq!(metrics.requests_cancelled.load(Ordering::Relaxed), 1);
        assert!(cancel_stored_response_in(&mut store, "r1", &metrics).is_none());
        assert_eq!(metrics.requests_cancelled.load(Ordering::Relaxed), 1);
    }

    #[test]
    fn cancel_stored_response_wins_over_completion_update() {
        let mut store = VecDeque::new();
        let metrics = ServerMetrics::default();
        let flag = Arc::new(AtomicBool::new(false));
        store.push_back(stored("r2", "in_progress", Some(Arc::clone(&flag))));
        let cancelled =
            cancel_stored_response_in(&mut store, "r2", &metrics).expect("response exists");
        assert_eq!(
            cancelled.get("status").and_then(Value::as_str),
            Some("cancelled")
        );
        assert!(flag.load(Ordering::Relaxed));
        assert_eq!(metrics.requests_cancelled.load(Ordering::Relaxed), 1);
        assert!(cancel_stored_response_in(&mut store, "r2", &metrics).is_some());
        assert_eq!(metrics.requests_cancelled.load(Ordering::Relaxed), 1);
        update_stored_response_in(
            &mut store,
            "r2",
            json!({"id": "r2", "status": "completed"}),
            vec![ChatMessage {
                role: "assistant".to_owned(),
                content: "late".to_owned(),
            }],
        );
        let rec = store.iter().find(|r| r.id == "r2").unwrap();
        assert_eq!(
            rec.body.get("status").and_then(Value::as_str),
            Some("cancelled")
        );
        assert_eq!(rec.messages.len(), 1);
        assert!(rec.cancel.is_none());

        // Completed/failed records also refuse overwrite.
        store.push_back(stored("done", "completed", None));
        update_stored_response_in(
            &mut store,
            "done",
            json!({"id": "done", "status": "failed"}),
            Vec::new(),
        );
        assert_eq!(
            store
                .iter()
                .find(|r| r.id == "done")
                .unwrap()
                .body
                .get("status")
                .and_then(Value::as_str),
            Some("completed")
        );
    }

    #[test]
    fn prefix_queried_tokens_excludes_disabled_cache() {
        use crate::metrics::MetricsRegistry;
        let registry = MetricsRegistry::default();
        let st = stats(10, 4);
        registry.record_generation_with_elapsed("m", &st, None, 0);
        let entries = registry.snapshot_models();
        let m = entries.iter().find(|(id, _)| id == "m").unwrap().1.clone();
        assert_eq!(m.prefix_queried_tokens.load(Ordering::Relaxed), 0);
        assert_eq!(m.prefix_hit_tokens.load(Ordering::Relaxed), 4);

        registry.record_generation_with_elapsed("m", &st, None, 10);
        assert_eq!(m.prefix_queried_tokens.load(Ordering::Relaxed), 10);
        let queried = m.prefix_queried_tokens.load(Ordering::Relaxed);
        let hits = m.prefix_hit_tokens.load(Ordering::Relaxed);
        let ratio = hits as f64 / queried as f64;
        assert!((ratio - 0.8).abs() < 1e-9);
    }

    #[test]
    fn timeout_records_model_failure_once() {
        use crate::metrics::MetricsRegistry;
        let metrics = ServerMetrics::default();
        let registry = MetricsRegistry::default();
        record_timeout_metrics(&metrics, &registry, "m");
        assert_eq!(metrics.requests_timed_out.load(Ordering::Relaxed), 1);
        let entries = registry.snapshot_models();
        let m = entries.iter().find(|(id, _)| id == "m").unwrap().1.clone();
        assert_eq!(m.requests_total.load(Ordering::Relaxed), 1);
        assert_eq!(m.requests_failed.load(Ordering::Relaxed), 1);
    }

    #[test]
    fn timeout_and_worker_error_share_single_failure_claim() {
        use crate::metrics::MetricsRegistry;
        use std::sync::atomic::AtomicBool;

        // Timeout wins the race; worker error must not double-count.
        let metrics = ServerMetrics::default();
        let registry = MetricsRegistry::default();
        let claimed = AtomicBool::new(false);
        record_timeout_metrics_once(&metrics, &registry, "m", &claimed);
        if !claimed.swap(true, Ordering::AcqRel) {
            registry.record_model_failure("m");
            metrics.requests_failed.fetch_add(1, Ordering::Relaxed);
        }
        assert_eq!(metrics.requests_timed_out.load(Ordering::Relaxed), 1);
        assert_eq!(metrics.requests_failed.load(Ordering::Relaxed), 0);
        let m = registry
            .snapshot_models()
            .into_iter()
            .find(|(id, _)| id == "m")
            .unwrap()
            .1;
        assert_eq!(m.requests_total.load(Ordering::Relaxed), 1);
        assert_eq!(m.requests_failed.load(Ordering::Relaxed), 1);

        // Worker error wins the race; timeout must not double-count.
        let metrics2 = ServerMetrics::default();
        let registry2 = MetricsRegistry::default();
        let claimed2 = AtomicBool::new(false);
        if !claimed2.swap(true, Ordering::AcqRel) {
            registry2.record_model_failure("m");
            metrics2.requests_failed.fetch_add(1, Ordering::Relaxed);
        }
        record_timeout_metrics_once(&metrics2, &registry2, "m", &claimed2);
        assert_eq!(metrics2.requests_timed_out.load(Ordering::Relaxed), 0);
        assert_eq!(metrics2.requests_failed.load(Ordering::Relaxed), 1);
        let m2 = registry2
            .snapshot_models()
            .into_iter()
            .find(|(id, _)| id == "m")
            .unwrap()
            .1;
        assert_eq!(m2.requests_total.load(Ordering::Relaxed), 1);
        assert_eq!(m2.requests_failed.load(Ordering::Relaxed), 1);
    }

    #[test]
    fn infill_records_e2e_and_queue_histograms() {
        use crate::metrics::MetricsRegistry;
        let registry = MetricsRegistry::default();
        let st = stats(8, 2);
        registry.record_generation_with_elapsed("m", &st, Some(0.25), 8);
        let entries = registry.snapshot_models();
        let m = entries.iter().find(|(id, _)| id == "m").unwrap().1.clone();
        assert_eq!(m.e2e_latency.count(), 1);
        assert_eq!(m.queue_time.count(), 1);
        assert_eq!(m.prefix_queried_tokens.load(Ordering::Relaxed), 8);
    }
}
