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
use std::collections::{BTreeMap, VecDeque};
use std::convert::Infallible;
use std::path::PathBuf;
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
use std::sync::{Arc, Mutex};
use std::time::{Duration, SystemTime, UNIX_EPOCH};
use tokio::sync::{Mutex as AsyncMutex, OwnedSemaphorePermit, Semaphore, mpsc};

#[allow(unused_imports)]
use super::compact::*;
#[allow(unused_imports)]
use super::control::*;
#[allow(unused_imports)]
use super::handlers::*;
#[allow(unused_imports)]
use super::parsing::*;
#[allow(unused_imports)]
use crate::*;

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

pub(super) fn batcher_for_engine(engine: &Arc<Engine>) -> Option<Arc<ContinuousBatcher>> {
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

pub(super) async fn run_generation_with_timeout<F>(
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

pub(super) async fn run_token_generation_with_timeout(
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

pub(super) async fn run_token_generation(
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

pub(super) const MAX_RESPONSE_HISTORY: usize = 256;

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
    pub(super) concurrency: Arc<Semaphore>,
    pub(super) lru_seq: Arc<AtomicU64>,
    pub(super) slots: Arc<Mutex<BTreeMap<String, ModelSlot>>>,
    pub(super) load_lock: Arc<AsyncMutex<()>>,
    pub(super) fixed_model: bool,
    pub(crate) defaults: ServerDefaults,
    pub(super) device_lost: AtomicBool,
    pub(super) responses_history: Mutex<VecDeque<(String, Vec<ChatMessage>)>>,
    pub(crate) metrics: Arc<ServerMetrics>,
    pub(super) request_timeout_ms_override: AtomicU64,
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

pub(super) fn hardware_default_stack(dev: &UmaDevice) -> (StackConfig, NpuCapability) {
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

    fn build(
        dev: UmaDevice,
        slots: BTreeMap<String, ModelSlot>,
        stack: StackConfig,
        npu: NpuCapability,
        fixed_model: bool,
        initial_lru_seq: u64,
    ) -> Self {
        let max_concurrent = stack.server.max_concurrent_requests.max(1);
        Self {
            dev,
            server_cfg: stack.server,
            cached_npu: npu,
            default_max_batch: stack.engine.default_max_batch.max(1),
            reserve_ram_fraction: stack.engine.reserve_ram_fraction,
            concurrency: Arc::new(Semaphore::new(max_concurrent)),
            lru_seq: Arc::new(AtomicU64::new(initial_lru_seq)),
            slots: Arc::new(Mutex::new(slots)),
            load_lock: Arc::new(AsyncMutex::new(())),
            fixed_model,
            defaults: ServerDefaults::default(),
            device_lost: AtomicBool::new(false),
            responses_history: Mutex::new(VecDeque::new()),
            metrics: Arc::new(ServerMetrics::default()),
            request_timeout_ms_override: AtomicU64::new(0),
        }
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
                        engine: None,
                        batcher: None,
                    },
                )
            })
            .collect();
        Self::build(dev, slots, stack, npu, false, 1)
    }

    pub fn with_loaded_engine_config(
        dev: UmaDevice,
        id: impl Into<String>,
        path: PathBuf,
        engine: Arc<Engine>,
        stack: StackConfig,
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
        dev: UmaDevice,
        spec: CatalogModel,
        engine: Arc<Engine>,
        stack: StackConfig,
        npu: NpuCapability,
    ) -> Self {
        Self::from_engine_slot(dev, spec, engine, stack, npu, true)
    }

    fn from_engine_slot(
        dev: UmaDevice,
        spec: CatalogModel,
        engine: Arc<Engine>,
        stack: StackConfig,
        npu: NpuCapability,
        fixed_model: bool,
    ) -> Self {
        let batcher = batcher_for_engine(&engine);
        let slots = BTreeMap::from([(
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

    pub(crate) fn shutdown_workers(&self) {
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

    pub(crate) fn resolve_engine(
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

    pub(crate) fn resolve_engine_and_lora(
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
