mod realtime;
mod responses;

use std::collections::{BTreeMap, VecDeque};
use std::convert::Infallible;
use std::path::PathBuf;
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
use std::sync::{Arc, Mutex};
use std::time::{Duration, SystemTime, UNIX_EPOCH};

use anyhow::{Context, Result};
use axum::extract::{DefaultBodyLimit, Query, State};
use axum::http::StatusCode;
use axum::http::header::RETRY_AFTER;
use axum::response::sse::{Event, KeepAlive, Sse};
use axum::response::{IntoResponse, Response};
use axum::routing::{get, post};
use axum::{Json, Router};
pub use dubu_core::{
    NpuCapability, NpuMode, NpuOffloadConfig, ServerStackConfig, SsdOffloadConfig, SsdOffloadMode,
    StackConfig, UmaMemoryBudget,
};
use dubu_engine::{
    ContinuousBatcher, Engine, EngineConfig, GenerateParams, GenerationStats, KvCompactionMode,
    KvCompactionParams, LoraDtype, LoraExecMode, TokenEvent,
};
use dubu_kernels::UmaDevice;
use dubu_kv::KvDType;
use dubu_models::LoadOptions;
use dubu_tokenizer::ChatMessage;
use serde::{Deserialize, Serialize};
use serde_json::{Value, json};
use tokio::sync::{Mutex as AsyncMutex, OwnedSemaphorePermit, Semaphore, mpsc};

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

type HttpError = (StatusCode, Json<Value>);
type ResolvedSlot = (String, Arc<Engine>, Option<Arc<ContinuousBatcher>>);
type ResolvedEngineAndLora = (
    String,
    Arc<Engine>,
    Option<Arc<ContinuousBatcher>>,
    Option<String>,
);

struct ModelSlot {
    spec: CatalogModel,
    state: ModelLoadState,
    failed: bool,
    generation: u64,
    last_used_seq: u64,
    engine: Option<Arc<Engine>>,
    batcher: Option<Arc<ContinuousBatcher>>,
}

struct CancelOnDrop(Arc<AtomicBool>);

impl Drop for CancelOnDrop {
    fn drop(&mut self) {
        self.0.store(true, Ordering::Relaxed);
    }
}

struct LoadGuard {
    slots: Arc<Mutex<BTreeMap<String, ModelSlot>>>,
    id: String,
    start_gen: u64,
    armed: bool,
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

fn batcher_for_engine(engine: &Arc<Engine>) -> Option<Arc<ContinuousBatcher>> {
    if engine.model.supports_decode_batch() {
        Some(Arc::new(ContinuousBatcher::new(
            Arc::clone(engine),
            engine.max_batch(),
        )))
    } else {
        None
    }
}

pub(crate) enum GenerationCallError {
    Timeout,
    Other(anyhow::Error),
}

pub(crate) fn timeout_error_response() -> Response {
    (
        StatusCode::GATEWAY_TIMEOUT,
        Json(json!({
            "error": {
                "message": "request timed out",
                "type": "timeout_error",
            }
        })),
    )
        .into_response()
}

async fn run_generation_with_timeout<F>(
    state: &ServerState,
    fut: F,
) -> std::result::Result<(String, Vec<u32>, GenerationStats), GenerationCallError>
where
    F: std::future::Future<Output = Result<(String, Vec<u32>, GenerationStats)>>,
{
    match tokio::time::timeout(state.request_timeout(), fut).await {
        Ok(Ok(res)) => Ok(res),
        Ok(Err(e)) => Err(GenerationCallError::Other(e)),
        Err(_) => {
            state
                .metrics
                .requests_timed_out
                .fetch_add(1, Ordering::Relaxed);
            Err(GenerationCallError::Timeout)
        }
    }
}

pub(crate) async fn run_text_generation_with_timeout(
    state: &ServerState,
    engine: Arc<Engine>,
    batcher: Option<Arc<ContinuousBatcher>>,
    prompt: String,
    params: GenerateParams,
) -> std::result::Result<(String, Vec<u32>, GenerationStats), GenerationCallError> {
    run_generation_with_timeout(state, run_text_generation(engine, batcher, prompt, params)).await
}

async fn run_token_generation_with_timeout(
    state: &ServerState,
    engine: Arc<Engine>,
    batcher: Option<Arc<ContinuousBatcher>>,
    ids: Vec<u32>,
    params: GenerateParams,
) -> std::result::Result<(String, Vec<u32>, GenerationStats), GenerationCallError> {
    run_generation_with_timeout(state, run_token_generation(engine, batcher, ids, params)).await
}

pub(crate) async fn run_text_generation(
    engine: Arc<Engine>,
    batcher: Option<Arc<ContinuousBatcher>>,
    prompt: String,
    params: GenerateParams,
) -> Result<(String, Vec<u32>, GenerationStats)> {
    let ids = engine
        .tokenizer
        .encode(&prompt, engine.tokenizer.add_bos_token);
    run_token_generation(engine, batcher, ids, params).await
}

async fn run_token_generation(
    engine: Arc<Engine>,
    batcher: Option<Arc<ContinuousBatcher>>,
    ids: Vec<u32>,
    params: GenerateParams,
) -> Result<(String, Vec<u32>, GenerationStats)> {
    let cancel = Arc::new(AtomicBool::new(false));
    let _cancel_guard = CancelOnDrop(Arc::clone(&cancel));
    if let Some(ref b) = batcher
        && !params.speculative_ngram
        && !params.speculative_mtp
        && !params.speculative_self_draft
        && params.kv_compaction.mode == KvCompactionMode::Off
    {
        let (out_ids, stats) = b.generate_tokens(ids, params, None, Some(cancel)).await?;
        let text = engine.tokenizer.decode(&out_ids, true);
        return Ok((text, out_ids, stats));
    }
    Ok(tokio::task::spawn_blocking(move || {
        let (out_ids, stats) =
            engine.generate_tokens_cancellable(&ids, &params, None, Some(cancel))?;
        let text = engine.tokenizer.decode(&out_ids, true);
        Ok::<_, dubu_engine::EngineError>((text, out_ids, stats))
    })
    .await??)
}

#[derive(Debug, Clone, Default)]
pub struct ServerDefaults {
    pub speculative_ngram: bool,
    pub speculative_mtp: bool,
    pub speculative_self_draft: bool,
    pub speculative_draft_k: usize,
    pub kv_compaction: KvCompactionParams,
    pub live_model: Option<String>,
    pub tts_url: Option<String>,
    pub stt_url: Option<String>,
    pub audio_bearer: Option<String>,
}

const MAX_RESPONSE_HISTORY: usize = 256;

#[derive(Default)]
pub(crate) struct ServerMetrics {
    pub(crate) requests_total: AtomicU64,
    pub(crate) requests_in_flight: AtomicU64,
    pub(crate) requests_rejected_busy: AtomicU64,
    pub(crate) requests_timed_out: AtomicU64,
    pub(crate) requests_failed: AtomicU64,
    pub(crate) requests_cancelled: AtomicU64,
}

#[derive(Debug, Clone, Default, Serialize)]
pub struct ServerMetricsSnapshot {
    pub requests_total: u64,
    pub requests_in_flight: u64,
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

pub struct ServerState {
    pub dev: UmaDevice,
    pub server_cfg: ServerStackConfig,
    pub cached_npu: NpuCapability,
    pub default_max_batch: usize,
    pub reserve_ram_fraction: Option<f64>,
    concurrency: Arc<Semaphore>,
    lru_seq: Arc<AtomicU64>,
    slots: Arc<Mutex<BTreeMap<String, ModelSlot>>>,
    load_lock: Arc<AsyncMutex<()>>,
    fixed_model: bool,
    pub(crate) defaults: ServerDefaults,
    device_lost: AtomicBool,
    responses_history: Mutex<VecDeque<(String, Vec<ChatMessage>)>>,
    pub(crate) metrics: Arc<ServerMetrics>,
    request_timeout_ms_override: AtomicU64,
}

fn is_fatal_device_error(msg: &str) -> bool {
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
                json!({"error": {"message": "temperature must be a finite number >= 0", "type": "invalid_request_error"}}),
            ),
        ));
    }
    if !top_p.is_finite() || !(0.0..=1.0).contains(&top_p) {
        return Err((
            StatusCode::BAD_REQUEST,
            Json(
                json!({"error": {"message": "top_p must be a finite number in [0, 1]", "type": "invalid_request_error"}}),
            ),
        ));
    }
    Ok(())
}

fn hardware_default_stack(dev: &UmaDevice) -> (StackConfig, NpuCapability) {
    let npu = dubu_npu::probe_npu();
    let ram = UmaMemoryBudget::detect_system_ram();
    let cores = std::thread::available_parallelism()
        .map(|n| n.get())
        .unwrap_or(4);
    let stack = StackConfig::for_hardware(&dev.profile, &npu, ram, cores);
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
            requests_rejected_busy: self.metrics.requests_rejected_busy.load(Ordering::Relaxed),
            requests_timed_out: self.metrics.requests_timed_out.load(Ordering::Relaxed),
            requests_failed: self.metrics.requests_failed.load(Ordering::Relaxed),
            requests_cancelled: self.metrics.requests_cancelled.load(Ordering::Relaxed),
        }
    }

    pub(crate) fn note_error(&self, route: &str, err: &str) -> StatusCode {
        eprintln!("[dubu-server] ERROR {route}: {err}");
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
                eprintln!(
                    "[dubu-server] FATAL GPU device loss detected; marking unhealthy and exiting for supervisor restart"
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

    pub fn new(dev: UmaDevice, catalog: Vec<CatalogModel>) -> Self {
        let (stack, npu) = hardware_default_stack(&dev);
        Self::with_stack_and_npu(dev, catalog, stack, npu)
    }

    pub fn with_config(dev: UmaDevice, catalog: Vec<CatalogModel>, stack: StackConfig) -> Self {
        let npu = dubu_npu::probe_npu();
        Self::with_stack_and_npu(dev, catalog, stack, npu)
    }

    fn with_stack_and_npu(
        dev: UmaDevice,
        catalog: Vec<CatalogModel>,
        stack: StackConfig,
        npu: NpuCapability,
    ) -> Self {
        let mut slots = BTreeMap::new();
        for spec in catalog {
            slots.insert(
                spec.id.clone(),
                ModelSlot {
                    spec,
                    state: ModelLoadState::Unloaded,
                    failed: false,
                    generation: 0,
                    last_used_seq: 0,
                    engine: None,
                    batcher: None,
                },
            );
        }
        let max_concurrent = stack.server.max_concurrent_requests.max(1);
        Self {
            dev,
            server_cfg: stack.server,
            cached_npu: npu,
            default_max_batch: stack.engine.default_max_batch.max(1),
            reserve_ram_fraction: stack.engine.reserve_ram_fraction,
            concurrency: Arc::new(Semaphore::new(max_concurrent)),
            lru_seq: Arc::new(AtomicU64::new(1)),
            slots: Arc::new(Mutex::new(slots)),
            load_lock: Arc::new(AsyncMutex::new(())),
            fixed_model: false,
            defaults: ServerDefaults::default(),
            device_lost: AtomicBool::new(false),
            responses_history: Mutex::new(VecDeque::new()),
            metrics: Arc::new(ServerMetrics::default()),
            request_timeout_ms_override: AtomicU64::new(0),
        }
    }

    pub fn with_loaded_engine(
        dev: UmaDevice,
        id: impl Into<String>,
        path: PathBuf,
        engine: Arc<Engine>,
    ) -> Self {
        let (stack, npu) = hardware_default_stack(&dev);
        Self::with_loaded_engine_config(dev, id, path, engine, stack, npu)
    }

    pub fn with_loaded_engine_config(
        dev: UmaDevice,
        id: impl Into<String>,
        path: PathBuf,
        engine: Arc<Engine>,
        stack: StackConfig,
        npu: NpuCapability,
    ) -> Self {
        let id = id.into();
        let mut slots = BTreeMap::new();
        let batcher = batcher_for_engine(&engine);
        slots.insert(
            id.clone(),
            ModelSlot {
                spec: CatalogModel {
                    id,
                    path,
                    max_context_len: engine.model.config.max_context_len,
                    kv_dtype: engine.kv_dtype(),
                    repack_soa: true,
                    max_batch: Some(engine.max_batch()),
                    ssd_offload: stack.ssd,
                    role: ModelRole::default(),
                    npu_offload: engine.npu.config.clone(),
                },
                state: ModelLoadState::Loaded,
                failed: false,
                generation: 0,
                last_used_seq: 1,
                engine: Some(engine),
                batcher,
            },
        );
        let max_concurrent = stack.server.max_concurrent_requests.max(1);
        Self {
            dev,
            server_cfg: stack.server,
            cached_npu: npu,
            default_max_batch: stack.engine.default_max_batch.max(1),
            reserve_ram_fraction: stack.engine.reserve_ram_fraction,
            concurrency: Arc::new(Semaphore::new(max_concurrent)),
            lru_seq: Arc::new(AtomicU64::new(2)),
            slots: Arc::new(Mutex::new(slots)),
            load_lock: Arc::new(AsyncMutex::new(())),
            fixed_model: false,
            defaults: ServerDefaults::default(),
            device_lost: AtomicBool::new(false),
            responses_history: Mutex::new(VecDeque::new()),
            metrics: Arc::new(ServerMetrics::default()),
            request_timeout_ms_override: AtomicU64::new(0),
        }
    }

    /// Keep the distributed engine resident for the lifetime of its workers.
    pub fn with_fixed_engine(dev: UmaDevice, spec: CatalogModel, engine: Arc<Engine>) -> Self {
        let (stack, npu) = hardware_default_stack(&dev);
        Self::with_fixed_engine_config(dev, spec, engine, stack, npu)
    }

    pub fn with_fixed_engine_config(
        dev: UmaDevice,
        spec: CatalogModel,
        engine: Arc<Engine>,
        stack: StackConfig,
        npu: NpuCapability,
    ) -> Self {
        let batcher = batcher_for_engine(&engine);
        let max_concurrent = stack.server.max_concurrent_requests.max(1);
        Self {
            dev,
            server_cfg: stack.server,
            cached_npu: npu,
            default_max_batch: stack.engine.default_max_batch.max(1),
            reserve_ram_fraction: stack.engine.reserve_ram_fraction,
            concurrency: Arc::new(Semaphore::new(max_concurrent)),
            lru_seq: Arc::new(AtomicU64::new(2)),
            slots: Arc::new(Mutex::new(BTreeMap::from([(
                spec.id.clone(),
                ModelSlot {
                    spec,
                    state: ModelLoadState::Loaded,
                    failed: false,
                    generation: 0,
                    last_used_seq: 1,
                    engine: Some(engine),
                    batcher,
                },
            )]))),
            load_lock: Arc::new(AsyncMutex::new(())),
            fixed_model: true,
            defaults: ServerDefaults::default(),
            device_lost: AtomicBool::new(false),
            responses_history: Mutex::new(VecDeque::new()),
            metrics: Arc::new(ServerMetrics::default()),
            request_timeout_ms_override: AtomicU64::new(0),
        }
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
                            use_cache: true,
                            ssd_offload: spec.ssd_offload,
                            ..LoadOptions::default()
                        },
                        max_context_len: spec.max_context_len,
                        kv_dtype: spec.kv_dtype,
                        max_batch,
                        npu_offload: spec.npu_offload,
                        reserve_ram_fraction,
                        ..EngineConfig::default()
                    },
                )
            })
            .await;

            match join_res {
                Ok(Ok(engine)) => {
                    let engine = Arc::new(engine);
                    let batcher = batcher_for_engine(&engine);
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

    pub fn unload_model(&self, id: &str) -> Result<()> {
        anyhow::ensure!(
            !self.fixed_model,
            "restart all ranks to unload the distributed model"
        );
        let dropped = {
            let mut slots = self
                .slots
                .lock()
                .unwrap_or_else(std::sync::PoisonError::into_inner);
            let slot = slots.get_mut(id).context("unknown model")?;
            slot.generation = slot.generation.wrapping_add(1);
            let old = (slot.engine.take(), slot.batcher.take());
            slot.state = ModelLoadState::Unloaded;
            slot.failed = false;
            old
        };
        drop(dropped);
        Ok(())
    }

    fn shutdown_workers(&self) {
        let engines: Vec<Arc<Engine>> = {
            let slots = self
                .slots
                .lock()
                .unwrap_or_else(std::sync::PoisonError::into_inner);
            slots
                .values()
                .filter_map(|s| s.engine.as_ref().map(Arc::clone))
                .collect()
        };
        for eng in engines {
            let _ = eng.shutdown_workers();
        }
    }

    pub fn acquire_request_slot(&self) -> std::result::Result<OwnedSemaphorePermit, Response> {
        self.concurrency.clone().try_acquire_owned().map_err(|_| {
            self.metrics
                .requests_rejected_busy
                .fetch_add(1, Ordering::Relaxed);
            (
                StatusCode::SERVICE_UNAVAILABLE,
                [(RETRY_AFTER, "1")],
                Json(json!({
                    "error": {
                        "message": "server busy: max_concurrent_requests reached",
                        "type": "server_busy",
                    }
                })),
            )
                .into_response()
        })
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

    fn resolve_engine(
        &self,
        model: Option<&str>,
    ) -> std::result::Result<(String, Arc<Engine>), HttpError> {
        let (id, eng, _) = self.resolve_slot(model)?;
        Ok((id, eng))
    }

    pub(crate) fn record_response_history(&self, id: String, messages: Vec<ChatMessage>) {
        let mut hist = self
            .responses_history
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        if hist.len() >= MAX_RESPONSE_HISTORY {
            hist.pop_front();
        }
        hist.push_back((id, messages));
    }

    pub(crate) fn get_response_history(&self, id: &str) -> Option<Vec<ChatMessage>> {
        let hist = self
            .responses_history
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        hist.iter()
            .rev()
            .find(|(k, _)| k == id)
            .map(|(_, v)| v.clone())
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

    fn resolve_engine_and_lora(
        &self,
        model: Option<&str>,
        explicit_lora: Option<&str>,
    ) -> std::result::Result<ResolvedEngineAndLora, HttpError> {
        let (base_model, colon_adapter) = match model {
            Some(m) => {
                let slots = self
                    .slots
                    .lock()
                    .unwrap_or_else(std::sync::PoisonError::into_inner);
                if slots.contains_key(m) {
                    (Some(m), None)
                } else if let Some((base, ad)) = m.split_once(':') {
                    (Some(base), Some(ad.to_owned()))
                } else {
                    (Some(m), None)
                }
            }
            None => (None, None),
        };
        let (model_id, engine, batcher) = self.resolve_slot(base_model)?;
        let lora_adapter = explicit_lora.map(str::to_owned).or(colon_adapter);
        Ok((model_id, engine, batcher, lora_adapter))
    }
}

pub fn build_router(state: Arc<ServerState>) -> Router {
    let max_body = state.server_cfg.max_body_bytes.max(1024);
    Router::new()
        .route("/health", get(health))
        .route("/metrics", get(metrics_handler))
        .route("/models", get(list_models))
        .route("/v1/models", get(list_models))
        .route("/models/load", post(load_model_handler))
        .route("/models/unload", post(unload_model_handler))
        .route("/v1/lora", get(list_loras_handler))
        .route("/v1/lora/load", post(load_lora_handler))
        .route("/v1/lora/unload", post(unload_lora_handler))
        .route("/v1/chat/completions", post(chat_completions))
        .route("/v1/responses", post(responses::responses_handler))
        .route("/v1/realtime", get(realtime::realtime_ws_handler))
        .route("/v1/completions", post(openai_completions))
        .route("/v1/compact", post(compact_context_handler))
        .route("/v1/responses/compact", post(compact_context_handler))
        .route("/v1/embeddings", post(embeddings))
        .route("/completion", post(llama_completion))
        .layer(DefaultBodyLimit::max(max_body))
        .with_state(state)
}

async fn shutdown_signal() {
    let ctrl_c = async {
        let _ = tokio::signal::ctrl_c().await;
    };
    #[cfg(unix)]
    let terminate = async {
        if let Ok(mut sig) =
            tokio::signal::unix::signal(tokio::signal::unix::SignalKind::terminate())
        {
            sig.recv().await;
        } else {
            std::future::pending::<()>().await;
        }
    };
    #[cfg(not(unix))]
    let terminate = std::future::pending::<()>();
    tokio::select! {
        _ = ctrl_c => {}
        _ = terminate => {}
    }
}

pub async fn serve(state: Arc<ServerState>, bind_addr: &str) -> Result<()> {
    let listener = tokio::net::TcpListener::bind(bind_addr).await?;
    eprintln!("[dubu-server] listening on http://{bind_addr}");
    tracing::info!("dubu-server listening on http://{bind_addr}");
    let shutdown_state = Arc::clone(&state);
    axum::serve(listener, build_router(state))
        .with_graceful_shutdown(shutdown_signal())
        .await?;
    shutdown_state.shutdown_workers();
    Ok(())
}

async fn health(State(state): State<Arc<ServerState>>) -> Response {
    if state.device_lost.load(Ordering::Relaxed) {
        return (
            StatusCode::SERVICE_UNAVAILABLE,
            Json(json!({"status": "error", "reason": "gpu_device_lost"})),
        )
            .into_response();
    }
    let npu = &state.cached_npu;
    (
        StatusCode::OK,
        Json(json!({
            "status": "ok",
            "npu": {
                "available": npu.available,
                "vendor": npu.vendor,
                "backend": npu.backend,
                "device": npu.device_name,
                "arch": npu.arch_id,
                "estimated_tops": npu.estimated_tops,
            },
            "stack": {
                "max_concurrent_requests": state.server_cfg.max_concurrent_requests,
                "available_request_slots": state.concurrency.available_permits(),
                "max_loaded_models": state.server_cfg.max_loaded_models,
                "default_max_batch": state.default_max_batch,
                "request_timeout_secs": state.server_cfg.request_timeout_secs,
            },
            "metrics": state.metrics_snapshot(),
        })),
    )
        .into_response()
}

async fn metrics_handler(State(state): State<Arc<ServerState>>) -> Json<Value> {
    let models: Vec<Value> = {
        let slots = state
            .slots
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        slots
            .values()
            .map(|s| {
                json!({
                    "id": s.spec.id,
                    "state": s.state,
                    "kv_used_blocks": s.engine.as_ref().map(|e| e.kv_used_blocks()),
                    "kv_available_blocks": s.engine.as_ref().map(|e| e.kv_available_blocks()),
                    "kv_max_blocks": s.engine.as_ref().map(|e| e.kv_max_blocks()),
                    "kv_compaction_stats": s.engine.as_ref().map(|e| e.kv_compaction_stats()),
                    "batcher": s.batcher.as_ref().map(|b| b.stats()),
                })
            })
            .collect()
    };
    Json(json!({
        "device_lost": state.device_lost.load(Ordering::Relaxed),
        "metrics": state.metrics_snapshot(),
        "concurrency": {
            "max_concurrent_requests": state.server_cfg.max_concurrent_requests,
            "available_request_slots": state.concurrency.available_permits(),
        },
        "models": models,
    }))
}

async fn list_models(State(state): State<Arc<ServerState>>) -> Json<Value> {
    let unhealthy = state.device_lost.load(Ordering::Relaxed);
    let slots = state
        .slots
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner);
    let data: Vec<Value> = slots
        .values()
        .map(|s| {
            let context = s
                .engine
                .as_ref()
                .map_or(s.spec.max_context_len, |engine| engine.max_context_len());
            json!({
                "id": s.spec.id,
                "object": "model",
                "role": s.spec.role,
                "max_model_len": context,
                "context_length": context,
                "supports_compaction": true,
                "kv_compaction_stats": s.engine.as_ref().and_then(|e| e.try_kv_compaction_stats()),
                "batcher": s.batcher.as_ref().map(|b| b.stats()),
                "status": {
                    "value": s.state,
                    "failed": s.failed || unhealthy,
                }
            })
        })
        .collect();
    Json(json!({
        "object": "list",
        "data": data,
    }))
}

#[derive(Deserialize)]
struct ModelControlReq {
    model: String,
    #[serde(default, rename = "async")]
    async_load: bool,
}

async fn load_model_handler(
    State(state): State<Arc<ServerState>>,
    Json(req): Json<ModelControlReq>,
) -> Response {
    match state.load_model_with_mode(&req.model, req.async_load).await {
        Ok(ModelLoadState::Loading) => (
            StatusCode::OK,
            Json(json!({"success": true, "status": "loading"})),
        )
            .into_response(),
        Ok(_) => (StatusCode::OK, Json(json!({"success": true}))).into_response(),
        Err(err) => (
            StatusCode::BAD_REQUEST,
            Json(json!({"success": false, "error": err.to_string()})),
        )
            .into_response(),
    }
}

async fn unload_model_handler(
    State(state): State<Arc<ServerState>>,
    Json(req): Json<ModelControlReq>,
) -> Response {
    match state.unload_model(&req.model) {
        Ok(()) => (StatusCode::OK, Json(json!({"success": true}))).into_response(),
        Err(err) => (
            StatusCode::BAD_REQUEST,
            Json(json!({"success": false, "error": err.to_string()})),
        )
            .into_response(),
    }
}

#[derive(Deserialize, Default)]
struct LoraListQuery {
    model: Option<String>,
}

async fn list_loras_handler(
    State(state): State<Arc<ServerState>>,
    Query(q): Query<LoraListQuery>,
) -> Response {
    let (model_id, engine) = match state.resolve_engine(q.model.as_deref()) {
        Ok(v) => v,
        Err(e) => return e.into_response(),
    };
    let data = engine.list_loras();
    Json(json!({
        "object": "list",
        "model": model_id,
        "data": data,
    }))
    .into_response()
}

#[derive(Deserialize)]
struct LoadLoraReq {
    model: Option<String>,
    path: String,
    #[serde(default)]
    name: Option<String>,
    #[serde(default = "default_lora_scale")]
    scale: f32,
    #[serde(default)]
    mode: Option<String>,
    #[serde(default)]
    dtype: Option<String>,
}

fn default_lora_scale() -> f32 {
    1.0
}

async fn load_lora_handler(
    State(state): State<Arc<ServerState>>,
    Json(req): Json<LoadLoraReq>,
) -> Response {
    let (model_id, engine) = match state.resolve_engine(req.model.as_deref()) {
        Ok(v) => v,
        Err(e) => return e.into_response(),
    };
    let mode: LoraExecMode = match req.mode.as_deref() {
        Some(s) => match s.parse() {
            Ok(m) => m,
            Err(e) => {
                return (
                    StatusCode::BAD_REQUEST,
                    Json(json!({"success": false, "error": e.to_string()})),
                )
                    .into_response();
            }
        },
        None => LoraExecMode::Auto,
    };
    let dtype: Option<LoraDtype> = match req.dtype.as_deref() {
        Some(s) => match s.parse() {
            Ok(d) => Some(d),
            Err(e) => {
                return (
                    StatusCode::BAD_REQUEST,
                    Json(json!({"success": false, "error": e.to_string()})),
                )
                    .into_response();
            }
        },
        None => None,
    };
    let path = PathBuf::from(&req.path);
    let name = req.name;
    let scale = req.scale;
    if !scale.is_finite() {
        return (
            StatusCode::BAD_REQUEST,
            Json(json!({"success": false, "error": "lora scale must be finite"})),
        )
            .into_response();
    }
    let res = tokio::task::spawn_blocking(move || {
        engine.load_lora_runtime(&path, name, scale, mode, dtype)
    })
    .await;
    match res {
        Ok(Ok(adapter_name)) => (
            StatusCode::OK,
            Json(json!({
                "success": true,
                "model": model_id,
                "name": adapter_name,
            })),
        )
            .into_response(),
        Ok(Err(e)) => (
            StatusCode::BAD_REQUEST,
            Json(json!({"success": false, "error": e.to_string()})),
        )
            .into_response(),
        Err(e) => (
            StatusCode::INTERNAL_SERVER_ERROR,
            Json(json!({"success": false, "error": e.to_string()})),
        )
            .into_response(),
    }
}

#[derive(Deserialize)]
struct UnloadLoraReq {
    model: Option<String>,
    name: String,
}

async fn unload_lora_handler(
    State(state): State<Arc<ServerState>>,
    Json(req): Json<UnloadLoraReq>,
) -> Response {
    let (_model_id, engine) = match state.resolve_engine(req.model.as_deref()) {
        Ok(v) => v,
        Err(e) => return e.into_response(),
    };
    match engine.unload_lora_runtime(&req.name) {
        Ok(removed) => (
            StatusCode::OK,
            Json(json!({"success": true, "removed": removed})),
        )
            .into_response(),
        Err(e) => (
            StatusCode::BAD_REQUEST,
            Json(json!({"success": false, "error": e.to_string()})),
        )
            .into_response(),
    }
}

#[derive(Deserialize)]
#[serde(untagged)]
pub(crate) enum StopParam {
    Single(String),
    Multi(Vec<String>),
}

impl StopParam {
    pub(crate) fn into_vec(self) -> Vec<String> {
        let raw = match self {
            Self::Single(s) => vec![s],
            Self::Multi(v) => v,
        };
        raw.into_iter().filter(|s| !s.is_empty()).collect()
    }
}

#[derive(Debug, Default, PartialEq)]
pub(crate) struct ParsedMinimaxOutput {
    pub(crate) reasoning_content: Option<String>,
    pub(crate) content: String,
    pub(crate) tool_calls: Vec<Value>,
}

pub(crate) fn apply_stop_strings(text: &str, stops: &[String]) -> (String, bool) {
    let mut earliest: Option<usize> = None;
    for s in stops {
        if !s.is_empty()
            && let Some(pos) = text.find(s.as_str())
        {
            earliest = Some(earliest.map_or(pos, |e| e.min(pos)));
        }
    }
    match earliest {
        Some(pos) => (text[..pos].to_owned(), true),
        None => (text.to_owned(), false),
    }
}

fn extract_tag_attr<'a>(attrs: &'a str, name: &str) -> Option<&'a str> {
    for quote in ['"', '\''] {
        let pat = format!("{name}={quote}");
        if let Some(start) = attrs.find(&pat) {
            let val_start = start + pat.len();
            if let Some(end) = attrs[val_start..].find(quote) {
                return Some(&attrs[val_start..val_start + end]);
            }
        }
    }
    None
}

fn parse_minimax_tool_block(block: &str, idx_offset: usize) -> Vec<Value> {
    let mut calls = Vec::new();
    let mut rest = block.trim();
    while let Some(inv_start) = rest.find("<invoke") {
        let after_tag = &rest[inv_start + "<invoke".len()..];
        let Some(tag_close) = after_tag.find('>') else {
            break;
        };
        let attrs = &after_tag[..tag_close];
        let body_start = inv_start + "<invoke".len() + tag_close + 1;
        let inv_end = rest[body_start..]
            .find("</invoke>")
            .map_or(rest.len(), |p| body_start + p);
        let body = &rest[body_start..inv_end];
        let name = extract_tag_attr(attrs, "name").unwrap_or("unknown");

        let mut args = serde_json::Map::new();
        let mut p_rest = body;
        while let Some(ps) = p_rest.find("<parameter") {
            let pa = &p_rest[ps + "<parameter".len()..];
            let Some(p_close) = pa.find('>') else {
                break;
            };
            let pattrs = &pa[..p_close];
            let pbody_start = ps + "<parameter".len() + p_close + 1;
            let pend = p_rest[pbody_start..]
                .find("</parameter>")
                .map_or(p_rest.len(), |p| pbody_start + p);
            if let Some(pname) = extract_tag_attr(pattrs, "name") {
                let raw_val = p_rest[pbody_start..pend].trim();
                let val = serde_json::from_str::<Value>(raw_val)
                    .unwrap_or_else(|_| Value::String(raw_val.to_owned()));
                args.insert(pname.to_owned(), val);
            }
            p_rest = &p_rest[(pend + "</parameter>".len()).min(p_rest.len())..];
        }
        let call_idx = idx_offset + calls.len();
        calls.push(json!({
            "id": format!("call_minimax_{call_idx}"),
            "type": "function",
            "function": {
                "name": name,
                "arguments": Value::Object(args).to_string(),
            }
        }));
        rest = &rest[(inv_end + "</invoke>".len()).min(rest.len())..];
    }
    if calls.is_empty()
        && let Ok(val) = serde_json::from_str::<Value>(block.trim())
        && let Some(name) = val.get("name").and_then(Value::as_str)
    {
        let args = val.get("arguments").cloned().unwrap_or_else(|| json!({}));
        let args_str = match args {
            Value::String(s) => s,
            other => other.to_string(),
        };
        calls.push(json!({
            "id": format!("call_minimax_{idx_offset}"),
            "type": "function",
            "function": {
                "name": name,
                "arguments": args_str,
            }
        }));
    }
    calls
}

fn strip_tag_blocks(input: &str, open: &str, close: &str, captured: &mut Vec<String>) -> String {
    let mut out = String::with_capacity(input.len());
    let mut rest = input;
    while let Some(s) = rest.find(open) {
        out.push_str(&rest[..s]);
        let after = &rest[s + open.len()..];
        if let Some(e) = after.find(close) {
            let inner = after[..e].trim();
            if !inner.is_empty() {
                captured.push(inner.to_owned());
            }
            rest = &after[e + close.len()..];
        } else {
            let inner = after.trim();
            if !inner.is_empty() {
                captured.push(inner.to_owned());
            }
            rest = "";
            break;
        }
    }
    out.push_str(rest);
    out
}

pub(crate) fn parse_minimax_output(text: &str) -> ParsedMinimaxOutput {
    let mut think_parts = Vec::new();
    let after_mm = strip_tag_blocks(text, "<mm:think>", "</mm:think>", &mut think_parts);
    let after_think = strip_tag_blocks(&after_mm, "<think>", "</think>", &mut think_parts);
    let after_ernie_think = strip_tag_blocks(
        &after_think,
        "<ernie:think>",
        "</ernie:think>",
        &mut think_parts,
    );
    let mut tool_blocks = Vec::new();
    let visible = strip_tag_blocks(
        &after_ernie_think,
        "<minimax:tool_call>",
        "</minimax:tool_call>",
        &mut tool_blocks,
    );
    let mut tool_calls = Vec::new();
    for blk in tool_blocks {
        let mut parsed = parse_minimax_tool_block(&blk, tool_calls.len());
        tool_calls.append(&mut parsed);
    }
    let reasoning_content = if think_parts.is_empty() {
        None
    } else {
        Some(think_parts.join("\n"))
    };
    ParsedMinimaxOutput {
        reasoning_content,
        content: visible.trim().to_owned(),
        tool_calls,
    }
}

pub(crate) fn validate_stops(stops: &[String]) -> std::result::Result<(), HttpError> {
    const MAX_STOP_STRINGS: usize = 16;
    const MAX_STOP_LEN: usize = 256;
    if stops.len() > MAX_STOP_STRINGS {
        return Err((
            StatusCode::BAD_REQUEST,
            Json(
                json!({"error": {"message": format!("too many stop sequences (max {MAX_STOP_STRINGS})"), "type": "invalid_request_error"}}),
            ),
        ));
    }
    if stops.iter().any(|s| s.len() > MAX_STOP_LEN) {
        return Err((
            StatusCode::BAD_REQUEST,
            Json(
                json!({"error": {"message": format!("stop sequence exceeds max length {MAX_STOP_LEN} bytes"), "type": "invalid_request_error"}}),
            ),
        ));
    }
    Ok(())
}

fn find_earliest_tag(s: &str, tags: &[&str]) -> Option<(usize, usize)> {
    tags.iter()
        .filter_map(|tag| s.find(tag).map(|pos| (pos, tag.len())))
        .min_by_key(|&(pos, len)| (pos, std::cmp::Reverse(len)))
}

pub(crate) struct SseStreamParser {
    in_think: bool,
    pending: String,
    stops: Vec<String>,
    holdback_bytes: usize,
}

impl SseStreamParser {
    pub(crate) fn new(stops: Vec<String>) -> Self {
        let max_stop = stops.iter().map(String::len).max().unwrap_or(0);
        let max_tag = "<mm:think>".len().max("</mm:think>".len());
        Self {
            in_think: false,
            pending: String::new(),
            stops,
            holdback_bytes: max_stop.max(max_tag).saturating_sub(1),
        }
    }

    fn safe_char_split(s: &str, max_prefix_bytes: usize) -> usize {
        let mut idx = max_prefix_bytes.min(s.len());
        while idx > 0 && !s.is_char_boundary(idx) {
            idx -= 1;
        }
        idx
    }

    /// Push newly decoded text, returning `(reasoning_delta, content_delta, hit_stop)`.
    pub(crate) fn push(&mut self, piece: &str, finished: bool) -> (String, String, bool) {
        self.pending.push_str(piece);
        let (trimmed, hit_stop) = apply_stop_strings(&self.pending, &self.stops);
        if hit_stop {
            self.pending = trimmed;
        }
        let flush_all = finished || hit_stop;
        let mut reasoning = String::new();
        let mut content = String::new();

        loop {
            if self.in_think {
                if let Some((idx, tag_len)) =
                    find_earliest_tag(&self.pending, &["</mm:think>", "</think>"])
                {
                    reasoning.push_str(&self.pending[..idx]);
                    self.pending.drain(..idx + tag_len);
                    self.in_think = false;
                    continue;
                }
            } else if let Some((idx, tag_len)) =
                find_earliest_tag(&self.pending, &["<mm:think>", "<think>"])
            {
                content.push_str(&self.pending[..idx]);
                self.pending.drain(..idx + tag_len);
                self.in_think = true;
                continue;
            }
            break;
        }

        let drain_len = if flush_all {
            self.pending.len()
        } else if self.pending.len() > self.holdback_bytes {
            Self::safe_char_split(&self.pending, self.pending.len() - self.holdback_bytes)
        } else {
            0
        };
        if drain_len > 0 {
            let chunk = &self.pending[..drain_len];
            if self.in_think {
                reasoning.push_str(chunk);
            } else {
                content.push_str(chunk);
            }
            self.pending.drain(..drain_len);
        }
        (reasoning, content, hit_stop)
    }
}

#[derive(Deserialize)]
struct ChatCompletionReq {
    model: Option<String>,
    messages: Vec<ChatMessage>,
    #[serde(default)]
    max_tokens: Option<usize>,
    #[serde(default)]
    temperature: Option<f32>,
    #[serde(default)]
    top_k: Option<usize>,
    #[serde(default)]
    top_p: Option<f32>,
    #[serde(default)]
    seed: Option<u64>,
    #[serde(default)]
    stream: bool,
    #[serde(default)]
    stop: Option<StopParam>,
    #[serde(default)]
    lora_adapter: Option<String>,
    #[serde(default)]
    kv_compaction: Option<KvCompactionParams>,
}

async fn chat_completions(
    State(state): State<Arc<ServerState>>,
    Json(req): Json<ChatCompletionReq>,
) -> Response {
    let permit = match state.acquire_request_slot() {
        Ok(p) => p,
        Err(resp) => return resp,
    };
    if req.messages.is_empty() {
        return (
            StatusCode::BAD_REQUEST,
            Json(json!({"error": {"message": "messages must not be empty", "type": "invalid_request_error"}})),
        )
            .into_response();
    }
    let temperature = req.temperature.unwrap_or(0.0);
    let top_p = req.top_p.unwrap_or(0.95);
    if let Err(err_resp) = validate_sampling_params(temperature, top_p) {
        return err_resp.into_response();
    }
    let stops = req.stop.map(StopParam::into_vec).unwrap_or_default();
    if let Err(err_resp) = validate_stops(&stops) {
        return err_resp.into_response();
    }
    let (model_id, engine, batcher, lora_adapter) =
        match state.resolve_engine_and_lora(req.model.as_deref(), req.lora_adapter.as_deref()) {
            Ok(v) => v,
            Err(e) => return e.into_response(),
        };
    let prompt = engine.format_chat(&req.messages);
    let params = GenerateParams {
        max_tokens: req
            .max_tokens
            .unwrap_or(state.server_cfg.default_max_tokens),
        temperature,
        top_k: req.top_k.unwrap_or(40),
        top_p,
        seed: req.seed.unwrap_or(42),
        speculative_ngram: state.defaults.speculative_ngram,
        speculative_mtp: state.defaults.speculative_mtp,
        speculative_self_draft: state.defaults.speculative_self_draft,
        speculative_draft_k: state.defaults.speculative_draft_k,
        lora_adapter,
        kv_compaction: req
            .kv_compaction
            .unwrap_or_else(|| state.defaults.kv_compaction.clone()),
        ..GenerateParams::default()
    };

    let ids = engine
        .tokenizer
        .encode(&prompt, engine.tokenizer.add_bos_token);
    let reservation = if params.kv_compaction.mode == KvCompactionMode::Off {
        let required = ids.len().max(1).saturating_add(params.max_tokens);
        if required > engine.max_context_len() {
            return (StatusCode::BAD_REQUEST, Json(json!({"error": {
                "type": "context_length_exceeded",
                "message": format!("Prompt and requested output require {required} tokens, limit {}", engine.max_context_len())
            }}))).into_response();
        }
        let Some(pages) = engine.try_reserve_chat(required) else {
            return (StatusCode::SERVICE_UNAVAILABLE, [(RETRY_AFTER, "1")],
                Json(json!({"error": {"type": "server_busy", "message": "Insufficient available KV pages"}}))).into_response();
        };
        Some(pages)
    } else {
        None
    };

    if req.stream {
        return stream_chat_sse(
            state,
            engine,
            batcher,
            model_id,
            ids,
            params,
            stops,
            (permit, reservation),
        )
        .into_response();
    }

    let max_tokens = params.max_tokens;
    let _permits = (permit, reservation);
    let _in_flight = state.enter_request();
    let res = run_token_generation_with_timeout(&state, engine, batcher, ids, params).await;
    match res {
        Ok((raw_text, _ids, stats)) => {
            eprintln!(
                "[dubu-server] POST /v1/chat/completions 200 model={model_id} prompt={} cached={} gen={} ttft={:.0}ms prefill={:.2}tok/s decode={:.2}tok/s",
                stats.prompt_tokens,
                stats.prefix_reused_tokens,
                stats.generated_tokens,
                stats.ttft_ms,
                stats.prefill_tok_s,
                stats.decode_tok_s,
            );
            let now = epoch_secs();
            let (trimmed, hit_stop) = apply_stop_strings(&raw_text, &stops);
            let parsed = parse_minimax_output(&trimmed);
            let finish_reason = if !parsed.tool_calls.is_empty() {
                "tool_calls"
            } else if !hit_stop && stats.generated_tokens >= max_tokens {
                "length"
            } else {
                "stop"
            };
            let mut msg = json!({
                "role": "assistant",
                "content": parsed.content,
            });
            if let Some(reasoning) = parsed.reasoning_content {
                msg["reasoning_content"] = json!(reasoning);
            }
            if !parsed.tool_calls.is_empty() {
                msg["tool_calls"] = json!(parsed.tool_calls);
            }
            Json(json!({
                "id": format!("chatcmpl-dubu-{now}"),
                "object": "chat.completion",
                "created": now,
                "model": model_id,
                "choices": [{
                    "index": 0,
                    "message": msg,
                    "finish_reason": finish_reason,
                }],
                "usage": {
                    "prompt_tokens": stats.prompt_tokens,
                    "completion_tokens": stats.generated_tokens,
                    "total_tokens": stats.prompt_tokens + stats.generated_tokens,
                    "prompt_tokens_details": {
                        "cached_tokens": stats.prefix_reused_tokens,
                    },
                },
                "dubu_stats": stats,
            }))
            .into_response()
        }
        Err(GenerationCallError::Timeout) => timeout_error_response(),
        Err(GenerationCallError::Other(e)) => {
            let msg = e.to_string();
            let status = state.note_error("POST /v1/chat/completions", &msg);
            (status, Json(json!({"error": msg}))).into_response()
        }
    }
}

#[allow(clippy::too_many_arguments)]
fn stream_chat_sse(
    state: Arc<ServerState>,
    engine: Arc<Engine>,
    batcher: Option<Arc<ContinuousBatcher>>,
    model_id: String,
    ids: Vec<u32>,
    params: GenerateParams,
    stops: Vec<String>,
    permit: (OwnedSemaphorePermit, Option<OwnedSemaphorePermit>),
) -> impl IntoResponse {
    let (tx, mut rx) = mpsc::unbounded_channel::<TokenEvent>();
    let (stats_tx, stats_rx) =
        tokio::sync::oneshot::channel::<std::result::Result<GenerationStats, String>>();
    let (ev_tx, ev_rx) = mpsc::channel::<std::result::Result<Event, Infallible>>(64);
    let cancel = Arc::new(std::sync::atomic::AtomicBool::new(false));
    let cancel_worker = Arc::clone(&cancel);
    let now = epoch_secs();
    let req_id = format!("chatcmpl-dubu-{now}");
    let max_tokens = params.max_tokens;
    let state_err = Arc::clone(&state);
    let in_flight = state.enter_request();
    let deadline = tokio::time::Instant::now() + state.request_timeout();

    if let Some(batcher) = batcher
        && !params.speculative_ngram
        && !params.speculative_mtp
        && !params.speculative_self_draft
        && params.kv_compaction.mode == KvCompactionMode::Off
    {
        let reply_rx = batcher.submit_tokens(ids, params, Some(tx), Some(cancel_worker));
        tokio::spawn(async move {
            let _permit = permit;
            let _in_flight = in_flight;
            match reply_rx.await {
                Ok(Ok((_, stats))) => {
                    let _ = stats_tx.send(Ok(stats));
                }
                Ok(Err(e)) => {
                    let msg = e.to_string();
                    state_err.note_error("POST /v1/chat/completions (stream)", &msg);
                    let _ = stats_tx.send(Err(msg));
                }
                Err(e) => {
                    let msg = e.to_string();
                    state_err.note_error("POST /v1/chat/completions (stream)", &msg);
                    let _ = stats_tx.send(Err(msg));
                }
            }
        });
    } else {
        tokio::task::spawn_blocking(move || {
            let _permit = permit;
            let _in_flight = in_flight;
            match engine.generate_tokens_cancellable(&ids, &params, Some(tx), Some(cancel_worker)) {
                Ok((_, stats)) => {
                    let _ = stats_tx.send(Ok(stats));
                }
                Err(e) => {
                    let msg = e.to_string();
                    state_err.note_error("POST /v1/chat/completions (stream)", &msg);
                    let _ = stats_tx.send(Err(msg));
                }
            }
        });
    }

    tokio::spawn(async move {
        let mut parser = SseStreamParser::new(stops);
        let mut stopped_by_seq = false;
        loop {
            tokio::select! {
                _ = ev_tx.closed() => {
                    cancel.store(true, std::sync::atomic::Ordering::Relaxed);
                    state.metrics.requests_cancelled.fetch_add(1, Ordering::Relaxed);
                    return;
                }
                _ = tokio::time::sleep_until(deadline) => {
                    cancel.store(true, std::sync::atomic::Ordering::Relaxed);
                    state.metrics.requests_timed_out.fetch_add(1, Ordering::Relaxed);
                    let timeout_chunk = json!({
                        "error": {
                            "message": "request timed out",
                            "type": "timeout_error",
                        }
                    });
                    if ev_tx.send(Ok(Event::default().data(timeout_chunk.to_string()))).await.is_ok() {
                        let _ = ev_tx.send(Ok(Event::default().data("[DONE]"))).await;
                    }
                    return;
                }
                maybe = rx.recv() => {
                    let Some(ev) = maybe else {
                        let (r_tail, c_tail, _) = parser.push("", true);
                        if !r_tail.is_empty() || !c_tail.is_empty() {
                            let mut delta = serde_json::Map::new();
                            if !r_tail.is_empty() {
                                delta.insert("reasoning_content".into(), json!(r_tail));
                            }
                            if !c_tail.is_empty() {
                                delta.insert("content".into(), json!(c_tail));
                            }
                            let tail_chunk = json!({
                                "id": req_id,
                                "object": "chat.completion.chunk",
                                "created": now,
                                "model": model_id,
                                "choices": [{
                                    "index": 0,
                                    "delta": Value::Object(delta),
                                    "finish_reason": Value::Null,
                                }]
                            });
                            let _ = ev_tx.send(Ok(Event::default().data(tail_chunk.to_string()))).await;
                        }
                        break;
                    };
                    let (r_delta, c_delta, hit_stop) = parser.push(&ev.text, ev.finished);
                    if !r_delta.is_empty() || !c_delta.is_empty() {
                        let mut delta = serde_json::Map::new();
                        if !r_delta.is_empty() {
                            delta.insert("reasoning_content".into(), json!(r_delta));
                        }
                        if !c_delta.is_empty() {
                            delta.insert("content".into(), json!(c_delta));
                        }
                        let chunk = json!({
                            "id": req_id,
                            "object": "chat.completion.chunk",
                            "created": now,
                            "model": model_id,
                            "choices": [{
                                "index": 0,
                                "delta": Value::Object(delta),
                                "finish_reason": Value::Null,
                            }]
                        });
                        let send_res = tokio::select! {
                            _ = ev_tx.closed() => {
                                cancel.store(true, std::sync::atomic::Ordering::Relaxed);
                                state.metrics.requests_cancelled.fetch_add(1, Ordering::Relaxed);
                                return;
                            }
                            res = ev_tx.send(Ok(Event::default().data(chunk.to_string()))) => res,
                        };
                        if send_res.is_err() {
                            cancel.store(true, std::sync::atomic::Ordering::Relaxed);
                            state.metrics.requests_cancelled.fetch_add(1, Ordering::Relaxed);
                            return;
                        }
                    }
                    if hit_stop {
                        stopped_by_seq = true;
                        cancel.store(true, std::sync::atomic::Ordering::Relaxed);
                        break;
                    }
                    if ev.finished {
                        break;
                    }
                }
            }
        }
        let final_stats = tokio::select! {
            _ = ev_tx.closed() => {
                cancel.store(true, std::sync::atomic::Ordering::Relaxed);
                state.metrics.requests_cancelled.fetch_add(1, Ordering::Relaxed);
                return;
            }
            _ = tokio::time::sleep_until(deadline) => {
                cancel.store(true, std::sync::atomic::Ordering::Relaxed);
                state.metrics.requests_timed_out.fetch_add(1, Ordering::Relaxed);
                let timeout_chunk = json!({
                    "error": {
                        "message": "request timed out",
                        "type": "timeout_error",
                    }
                });
                if ev_tx.send(Ok(Event::default().data(timeout_chunk.to_string()))).await.is_ok() {
                    let _ = ev_tx.send(Ok(Event::default().data("[DONE]"))).await;
                }
                return;
            }
            res = stats_rx => res,
        };
        let final_chunk = match final_stats {
            Ok(Ok(stats)) => {
                eprintln!(
                    "[dubu-server] POST /v1/chat/completions (stream) 200 model={model_id} prompt={} cached={} gen={} ttft={:.0}ms prefill={:.2}tok/s decode={:.2}tok/s",
                    stats.prompt_tokens,
                    stats.prefix_reused_tokens,
                    stats.generated_tokens,
                    stats.ttft_ms,
                    stats.prefill_tok_s,
                    stats.decode_tok_s,
                );
                let finish_reason = if !stopped_by_seq && stats.generated_tokens >= max_tokens {
                    "length"
                } else {
                    "stop"
                };
                json!({
                    "id": req_id,
                    "object": "chat.completion.chunk",
                    "created": now,
                    "model": model_id,
                    "choices": [{
                        "index": 0,
                        "delta": {},
                        "finish_reason": finish_reason,
                    }],
                    "usage": {
                        "prompt_tokens": stats.prompt_tokens,
                        "completion_tokens": stats.generated_tokens,
                        "total_tokens": stats.prompt_tokens + stats.generated_tokens,
                        "prompt_tokens_details": {
                            "cached_tokens": stats.prefix_reused_tokens,
                        },
                    }
                })
            }
            Ok(Err(err)) => json!({
                "error": {
                    "message": err,
                    "type": "server_error",
                }
            }),
            Err(_) => json!({
                "error": {
                    "message": "generation stream terminated unexpectedly",
                    "type": "server_error",
                }
            }),
        };
        if ev_tx
            .send(Ok(Event::default().data(final_chunk.to_string())))
            .await
            .is_ok()
        {
            let _ = ev_tx.send(Ok(Event::default().data("[DONE]"))).await;
        }
    });

    Sse::new(ReceiverStream(ev_rx)).keep_alive(KeepAlive::default())
}

#[derive(Deserialize)]
struct CompletionReq {
    model: Option<String>,
    prompt: String,
    #[serde(default)]
    max_tokens: Option<usize>,
    #[serde(default)]
    temperature: Option<f32>,
    #[serde(default)]
    seed: Option<u64>,
    #[serde(default)]
    stop: Option<StopParam>,
    #[serde(default)]
    lora_adapter: Option<String>,
    #[serde(default)]
    kv_compaction: Option<KvCompactionParams>,
}

async fn openai_completions(
    State(state): State<Arc<ServerState>>,
    Json(req): Json<CompletionReq>,
) -> Response {
    let permit = match state.acquire_request_slot() {
        Ok(p) => p,
        Err(resp) => return resp,
    };
    let temperature = req.temperature.unwrap_or(0.0);
    if let Err(err_resp) = validate_sampling_params(temperature, 1.0) {
        return err_resp.into_response();
    }
    let stops = req.stop.map(StopParam::into_vec).unwrap_or_default();
    if let Err(err_resp) = validate_stops(&stops) {
        return err_resp.into_response();
    }
    let (model_id, engine, batcher, lora_adapter) =
        match state.resolve_engine_and_lora(req.model.as_deref(), req.lora_adapter.as_deref()) {
            Ok(v) => v,
            Err(e) => return e.into_response(),
        };
    let params = GenerateParams {
        max_tokens: req
            .max_tokens
            .unwrap_or(state.server_cfg.default_max_tokens),
        temperature,
        seed: req.seed.unwrap_or(42),
        speculative_ngram: state.defaults.speculative_ngram,
        speculative_mtp: state.defaults.speculative_mtp,
        speculative_self_draft: state.defaults.speculative_self_draft,
        speculative_draft_k: state.defaults.speculative_draft_k,
        lora_adapter,
        kv_compaction: req
            .kv_compaction
            .unwrap_or_else(|| state.defaults.kv_compaction.clone()),
        ..GenerateParams::default()
    };
    let _permit = permit;
    let _in_flight = state.enter_request();
    let res = run_text_generation_with_timeout(&state, engine, batcher, req.prompt, params).await;
    match res {
        Ok((raw_text, _ids, stats)) => {
            eprintln!(
                "[dubu-server] POST /v1/completions 200 model={model_id} prompt={} gen={} ttft={:.0}ms prefill={:.2}tok/s decode={:.2}tok/s",
                stats.prompt_tokens,
                stats.generated_tokens,
                stats.ttft_ms,
                stats.prefill_tok_s,
                stats.decode_tok_s,
            );
            let now = epoch_secs();
            let (text, _hit_stop) = apply_stop_strings(&raw_text, &stops);
            Json(json!({
                "id": format!("cmpl-dubu-{now}"),
                "object": "text_completion",
                "created": now,
                "model": model_id,
                "choices": [{
                    "index": 0,
                    "text": text,
                    "finish_reason": "stop",
                }],
                "usage": {
                    "prompt_tokens": stats.prompt_tokens,
                    "completion_tokens": stats.generated_tokens,
                    "total_tokens": stats.prompt_tokens + stats.generated_tokens,
                    "prompt_tokens_details": {
                        "cached_tokens": stats.prefix_reused_tokens,
                    },
                },
            }))
            .into_response()
        }
        Err(GenerationCallError::Timeout) => timeout_error_response(),
        Err(GenerationCallError::Other(e)) => {
            let msg = e.to_string();
            let status = state.note_error("POST /v1/completions", &msg);
            (status, Json(json!({"error": msg}))).into_response()
        }
    }
}

#[derive(Deserialize)]
struct LlamaCompletionReq {
    model: Option<String>,
    prompt: String,
    #[serde(default)]
    n_predict: Option<usize>,
    #[serde(default)]
    temperature: Option<f32>,
    #[serde(default)]
    seed: Option<u64>,
    #[serde(default)]
    return_tokens: bool,
    #[serde(default)]
    lora_adapter: Option<String>,
    #[serde(default)]
    kv_compaction: Option<KvCompactionParams>,
}

/// llama.cpp `/completion` parity endpoint (supports `return_tokens: true` for greedy parity checks).
async fn llama_completion(
    State(state): State<Arc<ServerState>>,
    Json(req): Json<LlamaCompletionReq>,
) -> Response {
    let permit = match state.acquire_request_slot() {
        Ok(p) => p,
        Err(resp) => return resp,
    };
    let temperature = req.temperature.unwrap_or(0.0);
    if let Err(err_resp) = validate_sampling_params(temperature, 1.0) {
        return err_resp.into_response();
    }
    let (_model_id, engine, batcher, lora_adapter) =
        match state.resolve_engine_and_lora(req.model.as_deref(), req.lora_adapter.as_deref()) {
            Ok(v) => v,
            Err(e) => return e.into_response(),
        };
    let params = GenerateParams {
        max_tokens: req.n_predict.unwrap_or(state.server_cfg.default_max_tokens),
        temperature,
        seed: req.seed.unwrap_or(42),
        speculative_ngram: state.defaults.speculative_ngram,
        speculative_mtp: state.defaults.speculative_mtp,
        speculative_self_draft: state.defaults.speculative_self_draft,
        speculative_draft_k: state.defaults.speculative_draft_k,
        lora_adapter,
        kv_compaction: req
            .kv_compaction
            .unwrap_or_else(|| state.defaults.kv_compaction.clone()),
        ..GenerateParams::default()
    };
    let _permit = permit;
    let _in_flight = state.enter_request();
    let res = run_text_generation_with_timeout(&state, engine, batcher, req.prompt, params).await;
    match res {
        Ok((text, ids, stats)) => {
            eprintln!(
                "[dubu-server] POST /completion 200 prompt={} gen={} ttft={:.0}ms prefill={:.2}tok/s decode={:.2}tok/s",
                stats.prompt_tokens,
                stats.generated_tokens,
                stats.ttft_ms,
                stats.prefill_tok_s,
                stats.decode_tok_s,
            );
            let mut body = json!({
                "content": text,
                "stop": true,
                "tokens_predicted": stats.generated_tokens,
                "tokens_evaluated": stats.prompt_tokens,
                "timings": {
                    "predicted_per_second": stats.decode_tok_s,
                    "prompt_per_second": stats.prefill_tok_s,
                }
            });
            if req.return_tokens {
                body["tokens"] = json!(ids);
            }
            Json(body).into_response()
        }
        Err(GenerationCallError::Timeout) => timeout_error_response(),
        Err(GenerationCallError::Other(e)) => {
            let msg = e.to_string();
            let status = state.note_error("POST /completion", &msg);
            (status, Json(json!({"error": msg}))).into_response()
        }
    }
}

#[derive(Deserialize)]
struct EmbeddingReq {
    model: Option<String>,
    input: Value,
}

async fn embeddings(
    State(state): State<Arc<ServerState>>,
    Json(req): Json<EmbeddingReq>,
) -> Response {
    let permit = match state.acquire_request_slot() {
        Ok(p) => p,
        Err(resp) => return resp,
    };
    let (model_id, engine) = match state.resolve_engine(req.model.as_deref()) {
        Ok(v) => v,
        Err(e) => return e.into_response(),
    };
    let texts: Vec<String> = match req.input {
        Value::String(s) => vec![s],
        Value::Array(arr) => arr
            .into_iter()
            .filter_map(|v| v.as_str().map(ToOwned::to_owned))
            .collect(),
        _ => Vec::new(),
    };
    if texts.is_empty() {
        return (
            StatusCode::BAD_REQUEST,
            Json(json!({"error": "empty embedding input"})),
        )
            .into_response();
    }

    let in_flight = state.enter_request();
    let timeout = state.request_timeout();
    let fut = tokio::task::spawn_blocking(move || -> anyhow::Result<Vec<Vec<f32>>> {
        let _permit = permit;
        let _in_flight = in_flight;
        let mut out = Vec::with_capacity(texts.len());
        for t in &texts {
            out.push(engine.embed(t)?);
        }
        Ok(out)
    });

    match tokio::time::timeout(timeout, fut).await {
        Ok(Ok(Ok(vecs))) => {
            let data: Vec<Value> = vecs
                .into_iter()
                .enumerate()
                .map(|(idx, emb)| {
                    json!({
                        "object": "embedding",
                        "index": idx,
                        "embedding": emb,
                    })
                })
                .collect();
            Json(json!({
                "object": "list",
                "data": data,
                "model": model_id,
                "usage": {
                    "prompt_tokens": 0,
                    "total_tokens": 0,
                }
            }))
            .into_response()
        }
        Ok(Ok(Err(e))) => {
            let msg = e.to_string();
            let status = state.note_error("POST /v1/embeddings", &msg);
            (status, Json(json!({"error": msg}))).into_response()
        }
        Ok(Err(e)) => {
            state
                .metrics
                .requests_failed
                .fetch_add(1, Ordering::Relaxed);
            (
                StatusCode::INTERNAL_SERVER_ERROR,
                Json(json!({"error": e.to_string()})),
            )
                .into_response()
        }
        Err(_) => {
            state
                .metrics
                .requests_timed_out
                .fetch_add(1, Ordering::Relaxed);
            timeout_error_response()
        }
    }
}

#[derive(Debug, Clone, Serialize, Deserialize)]
struct CompactChatMessage {
    role: String,
    #[serde(default)]
    content: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    name: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    tool_call_id: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    tool_arguments: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    tool_calls: Option<Value>,
}

#[derive(Deserialize)]
struct CompactContextReq {
    #[serde(default)]
    model: Option<String>,
    messages: Vec<CompactChatMessage>,
    #[serde(default)]
    target_tokens: Option<usize>,
    #[serde(default)]
    preserve_recent: Option<usize>,
    #[serde(default)]
    strategy: Option<String>,
    #[serde(default)]
    instructions: Option<String>,
    #[serde(default)]
    max_summary_tokens: Option<usize>,
}

fn to_tokenizer_messages(msgs: &[CompactChatMessage]) -> Vec<ChatMessage> {
    msgs.iter()
        .map(|m| {
            let mut content = m.content.clone().unwrap_or_default();
            if let Some(ref tc) = m.tool_calls {
                if !content.is_empty() {
                    content.push('\n');
                }
                content.push_str(&tc.to_string());
            }
            ChatMessage {
                role: m.role.clone(),
                content,
            }
        })
        .collect()
}

fn safe_compact_split(
    messages: &[CompactChatMessage],
    leading_system: usize,
    preserve_recent: usize,
) -> usize {
    let mut split = messages
        .len()
        .saturating_sub(preserve_recent)
        .max(leading_system);
    while split > leading_system && messages[split].role == "tool" {
        split -= 1;
    }
    if split > leading_system
        && messages[split - 1].role == "assistant"
        && messages.get(split).is_some_and(|m| m.role == "tool")
    {
        split -= 1;
    }
    split
}

fn strip_compact_thinking(text: &str) -> String {
    let mut dummy = Vec::new();
    let no_mm = strip_tag_blocks(text, "<mm:think>", "</mm:think>", &mut dummy);
    let no_std = strip_tag_blocks(&no_mm, "<think>", "</think>", &mut dummy);
    let trimmed = no_std.trim();
    if trimmed.is_empty() && !text.trim().is_empty() {
        "[reasoning omitted]".to_owned()
    } else {
        trimmed.to_owned()
    }
}

fn deterministic_digest(middle: &[CompactChatMessage]) -> String {
    let mut out = String::from("Compacted conversation history:");
    for (idx, m) in middle.iter().enumerate().take(16) {
        let preview: String = m
            .content
            .as_deref()
            .unwrap_or_default()
            .split_whitespace()
            .collect::<Vec<_>>()
            .join(" ")
            .chars()
            .take(120)
            .collect();
        if !preview.is_empty() {
            out.push_str(&format!("\n- [{} {}] {}", idx, m.role, preview));
        }
    }
    if middle.len() > 16 {
        out.push_str(&format!(
            "\n- ... ({} additional messages)",
            middle.len() - 16
        ));
    }
    out
}

async fn compact_context_handler(
    State(state): State<Arc<ServerState>>,
    Json(req): Json<CompactContextReq>,
) -> Response {
    let _permit = match state.acquire_request_slot() {
        Ok(p) => p,
        Err(resp) => return resp,
    };
    let _in_flight = state.enter_request();
    if req.messages.is_empty() {
        return (
            StatusCode::BAD_REQUEST,
            Json(json!({"error": {"message": "messages must not be empty", "type": "invalid_request_error"}})),
        )
            .into_response();
    }

    let (model_id, engine, batcher, _) =
        match state.resolve_engine_and_lora(req.model.as_deref(), None) {
            Ok(v) => v,
            Err(e) => return e.into_response(),
        };

    let tokens_before = engine.count_chat_tokens(&to_tokenizer_messages(&req.messages));
    let leading_system = req
        .messages
        .iter()
        .take_while(|m| m.role == "system")
        .count();
    let preserve_recent = req.preserve_recent.unwrap_or(6);
    let tail_start = safe_compact_split(&req.messages, leading_system, preserve_recent);

    let system_msgs = &req.messages[..leading_system];
    let middle_msgs = &req.messages[leading_system..tail_start];
    let tail_msgs = &req.messages[tail_start..];

    // Stage 1: Deterministic cleanup over middle messages.
    let mut stage1_middle = Vec::with_capacity(middle_msgs.len());
    for m in middle_msgs {
        let raw_content = m.content.as_deref().unwrap_or_default();
        if raw_content.starts_with("<runtime_state>") {
            continue;
        }
        let mut updated = m.clone();
        if m.role == "assistant" {
            let cleaned = strip_compact_thinking(raw_content);
            updated.content = Some(cleaned);
        } else if m.role == "tool" && raw_content.len() > 400 {
            let preview: String = raw_content.chars().take(320).collect();
            updated.content = Some(format!(
                "[compacted tool output chars={}]\n{preview}...",
                raw_content.len()
            ));
        }
        stage1_middle.push(updated);
    }

    let mut stage1_full =
        Vec::with_capacity(system_msgs.len() + stage1_middle.len() + tail_msgs.len());
    stage1_full.extend_from_slice(system_msgs);
    stage1_full.extend_from_slice(&stage1_middle);
    stage1_full.extend_from_slice(tail_msgs);
    let tokens_after_stage1 = engine.count_chat_tokens(&to_tokenizer_messages(&stage1_full));

    let max_ctx = engine.max_context_len();
    let target_tokens = req
        .target_tokens
        .unwrap_or_else(|| (max_ctx * 3) / 4)
        .max(1);
    let strategy = req.strategy.as_deref().unwrap_or("auto");
    let wants_summary = !middle_msgs.is_empty()
        && (strategy == "summarize" || (strategy == "auto" && tokens_after_stage1 > target_tokens));

    let mut method = "deterministic";
    let mut checkpoint_summary: Option<String> = None;
    let final_messages = if wants_summary {
        let mut transcript = String::new();
        for m in &stage1_middle {
            let role = m.role.as_str();
            let text = m.content.as_deref().unwrap_or_default();
            let clipped: String = text.chars().take(600).collect();
            transcript.push_str(&format!("[{role}] {clipped}\n"));
        }
        let extra_inst = req
            .instructions
            .as_deref()
            .filter(|s| !s.trim().is_empty())
            .map(|s| format!("\nFocus instructions: {s}\n"))
            .unwrap_or_default();
        let sum_prompt = engine.format_chat(&[
            ChatMessage {
                role: "system".to_owned(),
                content: "Summarize the conversation history into a concise factual checkpoint preserving goals, edited files, decisions, and open errors.".to_owned(),
            },
            ChatMessage {
                role: "user".to_owned(),
                content: format!("{extra_inst}\nConversation:\n{transcript}"),
            },
        ]);
        let max_sum = req
            .max_summary_tokens
            .unwrap_or(1024)
            .min((max_ctx / 2).max(16));
        let sum_params = GenerateParams {
            max_tokens: max_sum,
            temperature: 0.0,
            kv_compaction: KvCompactionParams {
                mode: KvCompactionMode::AttentionMatching,
                sink_tokens: 16.min(max_ctx / 4).max(1),
                recent_tokens: 32.min(max_ctx / 2).max(1),
                target_tokens: ((max_ctx * 3) / 4).max(4),
                trigger_tokens: max_ctx.saturating_sub(1).max(4),
            },
            ..GenerateParams::default()
        };
        let summary_text = match run_text_generation_with_timeout(
            &state,
            engine.clone(),
            batcher,
            sum_prompt,
            sum_params,
        )
        .await
        {
            Ok((raw, _, _)) => {
                let parsed = parse_minimax_output(&raw);
                let cleaned = parsed.content.trim();
                if cleaned.is_empty() {
                    method = "deterministic_fallback";
                    deterministic_digest(&stage1_middle)
                } else {
                    method = "llm_checkpoint";
                    cleaned.to_owned()
                }
            }
            Err(GenerationCallError::Timeout) => return timeout_error_response(),
            Err(GenerationCallError::Other(_)) => {
                method = "deterministic_fallback";
                deterministic_digest(&stage1_middle)
            }
        };
        checkpoint_summary = Some(summary_text.clone());
        let mut out = Vec::with_capacity(system_msgs.len() + 1 + tail_msgs.len());
        out.extend_from_slice(system_msgs);
        out.push(CompactChatMessage {
            role: "user".to_owned(),
            content: Some(format!(
                "<compaction_checkpoint source=\"dubu-server\">\n{summary_text}\n</compaction_checkpoint>"
            )),
            name: None,
            tool_call_id: None,
            tool_arguments: None,
            tool_calls: None,
        });
        out.extend_from_slice(tail_msgs);
        out
    } else if strategy == "deterministic_fold" && !middle_msgs.is_empty() {
        method = "deterministic_fold";
        let digest = deterministic_digest(&stage1_middle);
        checkpoint_summary = Some(digest.clone());
        let mut out = Vec::with_capacity(system_msgs.len() + 1 + tail_msgs.len());
        out.extend_from_slice(system_msgs);
        out.push(CompactChatMessage {
            role: "user".to_owned(),
            content: Some(format!(
                "<compaction_checkpoint source=\"dubu-server\">\n{digest}\n</compaction_checkpoint>"
            )),
            name: None,
            tool_call_id: None,
            tool_arguments: None,
            tool_calls: None,
        });
        out.extend_from_slice(tail_msgs);
        out
    } else {
        stage1_full
    };

    let tokens_after = engine.count_chat_tokens(&to_tokenizer_messages(&final_messages));
    let dropped_messages = req.messages.len().saturating_sub(final_messages.len());
    Json(json!({
        "object": "context.compaction",
        "model": model_id,
        "method": method,
        "messages": final_messages,
        "checkpoint_summary": checkpoint_summary,
        "dropped_messages": dropped_messages,
        "preserved_recent_messages": tail_msgs.len(),
        "tokens_before": tokens_before,
        "tokens_after": tokens_after,
        "max_context_len": max_ctx,
    }))
    .into_response()
}

pub(crate) fn epoch_secs() -> u64 {
    SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map(|d| d.as_secs())
        .unwrap_or(0)
}

pub(crate) struct ReceiverStream<T>(pub(crate) mpsc::Receiver<T>);

impl<T> futures_core::Stream for ReceiverStream<T> {
    type Item = T;

    fn poll_next(
        mut self: std::pin::Pin<&mut Self>,
        cx: &mut std::task::Context<'_>,
    ) -> std::task::Poll<Option<Self::Item>> {
        self.0.poll_recv(cx)
    }
}

#[cfg(test)]
mod tests;
