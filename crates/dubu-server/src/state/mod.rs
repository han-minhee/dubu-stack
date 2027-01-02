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

mod generation;
mod models;
mod responses;
mod slots;

#[cfg(test)]
pub(crate) use generation::batcher_config_for_server;
pub(crate) use generation::{
    GenerationCallError, batcher_eligible_for_params, is_fatal_device_error,
    run_text_generation_with_timeout, run_token_generation_with_timeout, suffix_batcher_for_stack,
    timeout_error_response, validate_sampling_params,
};
use generation::{
    batcher_for_engine, hardware_default_stack, record_timeout_metrics, record_timeout_metrics_once,
};
pub(crate) use responses::StoredResponse;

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
}
