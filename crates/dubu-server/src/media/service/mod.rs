use crate::media::audio::{OpenAiAudioClient, voices_catalog};
use crate::media::backend::{BackendMode, BackendRegistry, MediaBackend, Modality};
use crate::media::comfyui::ComfyClient;
use crate::media::errors::MediaError;
use crate::media::jobs::JobStore;
use crate::media::models::ModelLock;
use crate::media::native::compiled_models;
use crate::media::speed::{
    ComfyRuntimePreset, DEFAULT_SPEED_QUANTS_PATH, FastStepSchedule, GraphSpeedOptions,
    SpeedQuantOverlay, TeaCacheConfig, TextEncoderPinCache, WorkerPoolRouter,
    apply_speed_graph_optimizations,
};
use crate::media::workflows::{canonical_digest, krea2_workflow_sha256, load_workflow_spec};
use anyhow::Result;
use base64::Engine as _;
use serde_json::{Value, json};
use std::collections::{BTreeMap, BTreeSet};
use std::path::{Path, PathBuf};
use std::sync::Arc;
use std::sync::atomic::{AtomicBool, Ordering};
use std::time::Duration;
use tokio::sync::{Mutex as AsyncMutex, Notify};

mod job_graph;
mod job_validate;
mod jobs;
mod sync_ops;

pub type YieldHook = Arc<dyn Fn(&str, Duration) -> bool + Send + Sync>;

pub type AdmissionHook = Arc<dyn Fn(&str) -> Result<(), (String, Option<u64>)> + Send + Sync>;

#[derive(Debug, Clone)]
pub struct MediaConfig {
    pub backend_mode: BackendMode,
    pub comfy_url: String,
    pub extra_comfy_urls: Vec<String>,
    pub max_active_jobs: usize,
    pub tts_url: Option<String>,
    pub stt_url: Option<String>,
    pub state_dir: PathBuf,
    pub model_root: Option<PathBuf>,
    pub lock_path: PathBuf,
    pub speed_quants_path: Option<PathBuf>,
    pub workflows_dir: PathBuf,
    pub poll_interval: Duration,
    pub render_timeout: Duration,
    pub disabled_models: BTreeSet<String>,
    pub render_device: String,
    pub start_job_worker: bool,
    pub runtime_preset: ComfyRuntimePreset,
    pub enable_speed_quants: bool,
    pub pin_text_encoders: bool,
    pub default_teacache: bool,
}

impl MediaConfig {
    pub fn new(
        comfy_url: impl Into<String>,
        state_dir: impl Into<PathBuf>,
        lock_path: impl Into<PathBuf>,
        workflows_dir: impl Into<PathBuf>,
    ) -> Self {
        let runtime_preset = ComfyRuntimePreset::detect_local();
        let pin_text_encoders = runtime_preset.launch_spec().pin_text_encoders;
        Self {
            backend_mode: BackendMode::Auto,
            comfy_url: comfy_url.into(),
            extra_comfy_urls: Vec::new(),
            max_active_jobs: 64,
            tts_url: None,
            stt_url: None,
            state_dir: state_dir.into(),
            model_root: None,
            lock_path: lock_path.into(),
            speed_quants_path: None,
            workflows_dir: workflows_dir.into(),
            poll_interval: Duration::from_secs(1),
            render_timeout: Duration::from_secs(900),
            disabled_models: BTreeSet::new(),
            render_device: "/dev/dri/renderD128".to_owned(),
            start_job_worker: true,
            runtime_preset,
            enable_speed_quants: true,
            pin_text_encoders,
            default_teacache: false,
        }
    }

    /// Construct a native-only configuration that does not require a ComfyUI server.
    pub fn native_only(
        state_dir: impl Into<PathBuf>,
        lock_path: impl Into<PathBuf>,
        workflows_dir: impl Into<PathBuf>,
    ) -> Self {
        let mut cfg = Self::new("", state_dir, lock_path, workflows_dir);
        cfg.backend_mode = BackendMode::Native;
        cfg
    }
}

#[derive(Clone)]
pub struct MediaService {
    _defaults: Option<Arc<tempfile::TempDir>>,
    sync_slots: Arc<tokio::sync::Semaphore>,
    pub config: MediaConfig,
    pub lock_data: ModelLock,
    pub speed_quants: Option<Arc<SpeedQuantOverlay>>,
    krea_workflow_sha: String,
    krea_styles: BTreeMap<String, Value>,
    pub comfy: Option<ComfyClient>,
    workers: Vec<ComfyClient>,
    pub worker_pool: Arc<WorkerPoolRouter>,
    pub backends: Arc<BackendRegistry>,
    pub encoder_cache: Arc<TextEncoderPinCache>,
    pub audio_client: OpenAiAudioClient,
    pub job_store: Arc<JobStore>,
    render_lock: Arc<AsyncMutex<()>>,
    yield_hook: Option<YieldHook>,
    admission_hook: Option<AdmissionHook>,
    worker_wake: Arc<Notify>,
    stop_flag: Arc<AtomicBool>,
}

pub use crate::serving::is_hex64;

fn parse_bounded_u32(
    val: Option<&Value>,
    default: u32,
    min: u32,
    max: u32,
    code: &'static str,
    msg: &str,
) -> Result<u32, MediaError> {
    match val {
        None | Some(Value::Null) => Ok(default),
        Some(v) => {
            let n = v
                .as_u64()
                .and_then(|u| u32::try_from(u).ok())
                .filter(|n| (min..=max).contains(n))
                .ok_or_else(|| MediaError::bad_request(code, msg.to_owned()))?;
            Ok(n)
        }
    }
}

fn parse_bounded_f64(
    val: Option<&Value>,
    default: f64,
    min: f64,
    max: f64,
    code: &'static str,
    msg: &str,
) -> Result<f64, MediaError> {
    match val {
        None | Some(Value::Null) => Ok(default),
        Some(v) => {
            let x = v
                .as_f64()
                .filter(|x| x.is_finite() && (min..=max).contains(x))
                .ok_or_else(|| MediaError::bad_request(code, msg.to_owned()))?;
            Ok(x)
        }
    }
}

struct SyncRenderDropGuard {
    comfy: ComfyClient,
    prompt_id: String,
    armed: bool,
}

impl SyncRenderDropGuard {
    fn disarm(&mut self) {
        self.armed = false;
    }
}

impl Drop for SyncRenderDropGuard {
    fn drop(&mut self) {
        if self.armed && !self.prompt_id.is_empty() {
            let comfy = self.comfy.clone();
            let prompt_id = std::mem::take(&mut self.prompt_id);
            if let Ok(handle) = tokio::runtime::Handle::try_current() {
                handle.spawn(async move {
                    comfy.cancel_queued(&prompt_id).await;
                    comfy.interrupt(&prompt_id).await;
                });
            }
        }
    }
}

impl MediaService {
    pub fn new(
        mut config: MediaConfig,
        yield_hook: Option<YieldHook>,
        admission_hook: Option<AdmissionHook>,
    ) -> Result<Arc<Self>> {
        anyhow::ensure!(
            (1..=65536).contains(&config.max_active_jobs),
            "media.max_active_jobs must be in 1..=65536"
        );
        let mut endpoints = BTreeSet::new();
        let mut clients = Vec::new();
        let url_iter = std::iter::once(&config.comfy_url).chain(&config.extra_comfy_urls);
        for raw in url_iter {
            if raw.trim().is_empty() && config.backend_mode == BackendMode::Native {
                continue;
            }
            let url = reqwest::Url::parse(raw)?;
            anyhow::ensure!(
                matches!(url.scheme(), "http" | "https")
                    && url.host().is_some()
                    && url.query().is_none()
                    && url.fragment().is_none()
                    && url.username().is_empty()
                    && url.password().is_none(),
                "invalid ComfyUI URL"
            );
            let base = url.as_str().trim_end_matches('/');
            anyhow::ensure!(
                endpoints.insert(base.to_owned()),
                "duplicate ComfyUI worker"
            );
            clients.push(ComfyClient::new(
                base,
                config.poll_interval,
                config.render_timeout,
            )?);
        }
        anyhow::ensure!(
            !clients.is_empty() || config.backend_mode == BackendMode::Native,
            "at least one ComfyUI URL is required unless media.backend='native'"
        );
        // Only fall back for the unmodified pair of default paths. Never mix
        // custom workflows with an unrelated model lock.
        let defaults = if config.lock_path == std::path::Path::new("catalog/media/models.json")
            && config.workflows_dir == std::path::Path::new("catalog/media/workflows")
            && !config.lock_path.try_exists()?
            && !config.workflows_dir.try_exists()?
        {
            let dir = tempfile::tempdir()?;
            let assets: Value = serde_json::from_str(include_str!("../../../media-defaults.json"))?;
            config.lock_path = dir.path().join("models.json");
            config.workflows_dir = dir.path().join("workflows");
            std::fs::create_dir(&config.workflows_dir)?;
            std::fs::write(
                &config.lock_path,
                serde_json::to_vec(&assets["models.json"])?,
            )?;
            let obj = assets
                .as_object()
                .ok_or_else(|| anyhow::anyhow!("embedded media-defaults.json must be an object"))?;
            for (key, val) in obj {
                if key.starts_with("workflows/") {
                    let text = val.as_str().ok_or_else(|| {
                        anyhow::anyhow!("embedded workflow '{key}' must be a JSON string")
                    })?;
                    std::fs::write(dir.path().join(key), text)?;
                }
            }
            Some(Arc::new(dir))
        } else {
            None
        };
        std::fs::create_dir_all(&config.state_dir)?;
        let lock_data = crate::serving::load_lock(&config.lock_path)?;
        let speed_quants_candidate = config.speed_quants_path.clone().unwrap_or_else(|| {
            config
                .lock_path
                .parent()
                .map(|p| p.join("speed-quants.json"))
                .unwrap_or_else(|| PathBuf::from(DEFAULT_SPEED_QUANTS_PATH))
        });
        let speed_quants = SpeedQuantOverlay::load_optional(&speed_quants_candidate).map(Arc::new);
        let krea_workflow_sha = krea2_workflow_sha256(&config.workflows_dir)?;
        let krea_spec = load_workflow_spec(&config.workflows_dir, "krea2.json")?;
        let krea_styles = krea_spec
            .get("styles")
            .and_then(Value::as_object)
            .map(|m| m.iter().map(|(k, v)| (k.clone(), v.clone())).collect())
            .unwrap_or_default();
        let workers = clients.clone();
        let worker_pool = Arc::new(WorkerPoolRouter::new(workers.clone()));
        let backends = Arc::new(BackendRegistry::new());
        let encoder_cache = Arc::new(TextEncoderPinCache::new(256));
        let mut clients = clients.into_iter();
        let comfy = clients.next();
        let audio_client = OpenAiAudioClient::new(config.render_timeout)?;
        let mut store = JobStore::new(&config.state_dir)?;
        store.max_active_jobs = config.max_active_jobs;
        let job_store = Arc::new(store);
        let _ = job_store.recover_incomplete_jobs()?;

        let svc = Arc::new(Self {
            _defaults: defaults,
            sync_slots: Arc::new(tokio::sync::Semaphore::new(config.max_active_jobs)),
            config,
            lock_data,
            speed_quants,
            krea_workflow_sha,
            krea_styles,
            comfy,
            workers,
            worker_pool,
            backends,
            encoder_cache,
            audio_client,
            job_store,
            render_lock: Arc::new(AsyncMutex::new(())),
            yield_hook,
            admission_hook,
            worker_wake: Arc::new(Notify::new()),
            stop_flag: Arc::new(AtomicBool::new(false)),
        });

        if svc.config.start_job_worker {
            // Each job stays on one endpoint for uploads, execution and output.
            // Workers share the ledger, wakeups and shutdown flag.
            for client in clients {
                let mut worker = (*svc).clone();
                worker.comfy = Some(client);
                worker.render_lock = Arc::new(AsyncMutex::new(()));
                tokio::spawn(Arc::new(worker).job_worker_loop());
            }
            let worker_svc = Arc::clone(&svc);
            tokio::spawn(async move {
                worker_svc.job_worker_loop().await;
            });
        }

        Ok(svc)
    }

    /// Register or replace a pluggable [`MediaBackend`] on this service.
    pub fn register_backend(&self, backend: Arc<dyn MediaBackend>) {
        self.backends.register(backend);
    }

    pub(super) fn require_comfy(&self) -> Result<&ComfyClient, MediaError> {
        self.comfy.as_ref().ok_or_else(|| {
            MediaError::unavailable(
                "comfy_not_configured",
                "ComfyUI is not configured for this media service",
            )
        })
    }

    pub(super) fn resolve_backend(
        &self,
        modality: Modality,
        model: &str,
    ) -> Result<Option<Arc<dyn MediaBackend>>, MediaError> {
        match self.config.backend_mode {
            BackendMode::ComfyUi => Ok(None),
            BackendMode::Auto => Ok(self.backends.resolve(modality, model)),
            BackendMode::Native => {
                self.backends
                    .resolve(modality, model)
                    .map(Some)
                    .ok_or_else(|| {
                        MediaError::unavailable(
                            "native_backend_unavailable",
                            format!(
                                "No ready native media backend for {modality:?} model {model:?}"
                            ),
                        )
                    })
            }
        }
    }

    pub fn shutdown(&self) {
        self.stop_flag.store(true, Ordering::SeqCst);
        self.worker_wake.notify_waiters();
    }

    fn ensure_model_enabled(&self, model: &str) -> Result<(), MediaError> {
        if self.config.disabled_models.contains(model) {
            return Err(MediaError::forbidden(
                "model_disabled_by_policy",
                format!("Model {model:?} is disabled by deployment policy"),
            ));
        }
        Ok(())
    }

    fn artifact_present(&self, target: &str, expected_size: u64) -> bool {
        let Some(root) = &self.config.model_root else {
            return true;
        };
        let path = root.join(target);
        path.is_file() && path.metadata().is_ok_and(|m| m.len() == expected_size)
    }

    pub fn loras_status(&self) -> Value {
        let mut out = serde_json::Map::new();
        for (model_id, entry) in &self.lock_data.models {
            for (name, spec) in &entry.loras {
                let ok = self.artifact_present(&spec.target, spec.size);
                let file_name = Path::new(&spec.target)
                    .file_name()
                    .and_then(|s| s.to_str())
                    .unwrap_or_default();
                out.insert(
                    name.clone(),
                    json!({
                        "model": model_id,
                        "status": if ok { "verified" } else { "missing" },
                        "file": file_name,
                        "trigger": spec.trigger.clone().unwrap_or_default(),
                        "scale": spec.scale,
                        "style_id": spec.style_id.clone().unwrap_or_else(|| name.clone()),
                        "source": {
                            "repo": spec.repo,
                            "revision": spec.revision,
                        }
                    }),
                );
            }
        }
        Value::Object(out)
    }

    pub fn models_status(&self) -> Vec<Value> {
        self.lock_data
            .models
            .iter()
            .map(|(id, entry)| {
                let ready = entry
                    .files
                    .iter()
                    .all(|f| self.artifact_present(&f.target, f.size));
                let disabled = self.config.disabled_models.contains(id);
                let speed_quant = self
                    .speed_quants
                    .as_deref()
                    .and_then(|sq| sq.models.get(id))
                    .map(|sq| {
                        json!({
                            "unet_format": sq.unet.as_ref().map(|u| u.format.as_str()),
                            "text_encoder_format": sq.text_encoder.as_ref().map(|t| t.format.as_str()),
                            "fast_steps": sq.fast_steps,
                            "comfy_quant_schema_version": 1,
                        })
                    });
                json!({
                    "id": id,
                    "object": "model",
                    "name": entry.name,
                    "modality": entry.modality_str(),
                    "license": entry.license,
                    "ready": ready && !disabled,
                    "disabled": disabled,
                    "revision": entry.revision,
                    "comfy_quant_schema_version": 1,
                    "speed_quant": speed_quant,
                })
            })
            .collect()
    }

    /// List available ComfyUI workflow templates aligned with `comfy_quant` schema v1.
    pub fn workflows_status(&self) -> Value {
        let mut items = Vec::new();
        if let Ok(entries) = std::fs::read_dir(&self.config.workflows_dir) {
            let mut paths: Vec<PathBuf> = entries
                .filter_map(|e| e.ok().map(|d| d.path()))
                .filter(|p| p.extension().and_then(|e| e.to_str()) == Some("json"))
                .collect();
            paths.sort();
            for path in paths {
                let Some(file) = path.file_name().and_then(|f| f.to_str()) else {
                    continue;
                };
                let id = file.strip_suffix(".json").unwrap_or(file);
                let Ok(raw) = std::fs::read(&path) else {
                    continue;
                };
                let sha256 = crate::media::workflows::sha256_bytes(&raw);
                let node_count = serde_json::from_slice::<Value>(&raw)
                    .ok()
                    .and_then(|v| {
                        v.get("prompt")
                            .and_then(Value::as_object)
                            .or_else(|| v.as_object())
                            .map(|m| m.len())
                    })
                    .unwrap_or(0);
                items.push(json!({
                    "id": id,
                    "file": file,
                    "sha256": sha256,
                    "node_count": node_count,
                    "comfy_quant_schema_version": 1,
                    "supported_comfy_quant_formats": [
                        "int8_tensorwise",
                        "float8_e4m3fn",
                        "svdquant_w4a4"
                    ],
                }));
            }
        }
        json!({
            "object": "list",
            "comfy_quant_schema_version": 1,
            "data": items,
        })
    }

    /// Validate and forward a raw ComfyUI workflow prompt through the admission gate.
    pub async fn submit_comfyui_prompt(&self, body: Value) -> Result<Value, MediaError> {
        let Some(obj) = body.as_object() else {
            return Err(MediaError::bad_request(
                "invalid_comfyui_prompt",
                "request body must be a JSON object",
            ));
        };
        let Some(prompt_val) = obj.get("prompt") else {
            return Err(MediaError::bad_request(
                "invalid_comfyui_prompt",
                "missing required 'prompt' workflow object",
            ));
        };
        let Some(prompt_map) = prompt_val.as_object() else {
            return Err(MediaError::bad_request(
                "invalid_comfyui_prompt",
                "'prompt' must be a JSON object mapping node IDs to node definitions",
            ));
        };
        if prompt_map.is_empty() {
            return Err(MediaError::bad_request(
                "invalid_comfyui_prompt",
                "'prompt' workflow object must not be empty",
            ));
        }
        for (node_id, node_val) in prompt_map {
            let Some(node_obj) = node_val.as_object() else {
                return Err(MediaError::bad_request(
                    "invalid_comfyui_prompt",
                    format!("workflow node '{node_id}' must be a JSON object"),
                ));
            };
            if node_obj
                .get("class_type")
                .and_then(Value::as_str)
                .is_none_or(|ct| ct.trim().is_empty())
            {
                return Err(MediaError::bad_request(
                    "invalid_comfyui_prompt",
                    format!("workflow node '{node_id}' requires a non-empty string 'class_type'"),
                ));
            }
        }
        let client_id = match obj.get("client_id") {
            None | Some(Value::Null) => None,
            Some(Value::String(s)) if !s.trim().is_empty() && s.len() <= 128 => {
                Some(s.trim().to_owned())
            }
            Some(_) => {
                return Err(MediaError::bad_request(
                    "invalid_client_id",
                    "'client_id' must be a non-empty string up to 128 characters",
                ));
            }
        };
        let priority = match obj.get("priority") {
            None | Some(Value::Null) => "P2_comfyui".to_owned(),
            Some(Value::String(s)) if !s.trim().is_empty() && s.len() <= 64 => s.trim().to_owned(),
            Some(_) => {
                return Err(MediaError::bad_request(
                    "invalid_priority",
                    "'priority' must be a non-empty string up to 64 characters",
                ));
            }
        };

        if let Some(ref hook) = self.admission_hook
            && let Err((reason, _retry_after_s)) = hook(&priority)
        {
            return Err(MediaError::unavailable("admission_denied", reason));
        }
        let _permit = self.sync_slots.try_acquire().map_err(|_| {
            MediaError::new(
                axum::http::StatusCode::TOO_MANY_REQUESTS,
                "media_queue_full",
                "Too many concurrent media requests",
            )
        })?;
        let comfy = self.require_comfy()?;
        let prompt_id = uuid::Uuid::new_v4().to_string();
        let reply = comfy
            .submit_prompt(&prompt_id, prompt_val, client_id.as_deref())
            .await?;
        let effective_id = reply
            .get("prompt_id")
            .and_then(Value::as_str)
            .filter(|s| !s.is_empty())
            .unwrap_or(&prompt_id)
            .to_owned();
        Ok(json!({
            "prompt_id": effective_id,
            "status": "queued",
            "priority": priority,
            "client_id": client_id,
            "number": reply.get("number").cloned().unwrap_or(Value::Null),
            "node_errors": reply.get("node_errors").cloned().unwrap_or_else(|| json!({})),
        }))
    }

    pub fn voices_status(&self) -> Value {
        let mut catalog = voices_catalog();
        let tts_ready: BTreeMap<String, bool> = self
            .lock_data
            .models
            .iter()
            .filter(|(_, e)| e.modality_str() == "tts")
            .map(|(id, e)| {
                let ready = e
                    .files
                    .iter()
                    .all(|f| self.artifact_present(&f.target, f.size))
                    && !self.config.disabled_models.contains(id);
                (id.clone(), ready)
            })
            .collect();
        catalog["ready"] = json!(tts_ready);
        catalog
    }

    pub async fn health(&self) -> Value {
        let probes =
            futures_util::future::join_all(self.workers.iter().map(ComfyClient::queue_idle)).await;
        let reachable = probes.iter().filter(|p| p.is_ok()).count();
        let comfy_ok = !probes.is_empty() && reachable == probes.len();
        let idle = !probes.is_empty() && probes.iter().all(|p| matches!(p, Ok(true)));
        let any_backend_ready = self.backends.any_ready();
        let overall_ok = match self.config.backend_mode {
            BackendMode::Native => any_backend_ready,
            BackendMode::ComfyUi => comfy_ok,
            BackendMode::Auto => comfy_ok || any_backend_ready,
        };
        let models: BTreeMap<String, bool> = self
            .models_status()
            .into_iter()
            .filter_map(|m| {
                Some((
                    m.get("id")?.as_str()?.to_owned(),
                    m.get("ready")?.as_bool()?,
                ))
            })
            .collect();
        json!({
            "status": if overall_ok { "ok" } else { "degraded" },
            "backend_mode": self.config.backend_mode.as_str(),
            "backends": self.backends.list(),
            "native_compiled_models": compiled_models(),
            "comfy_reachable": comfy_ok,
            "comfy_idle": idle,
            "configured_comfy_workers":probes.len(),
            "reachable_comfy_workers":reachable,
            "max_active_jobs":self.config.max_active_jobs,
            "runtime_preset": self.config.runtime_preset.launch_spec(),
            "speed_quants_loaded": self.speed_quants.is_some(),
            "text_encoder_cache": self.encoder_cache.stats(),
            "worker_in_flight": self.worker_pool.in_flight_counts(),
            "models": models,
        })
    }

    pub(super) fn apply_request_speed_optimizations(
        &self,
        model_id: &str,
        body: &Value,
        graph: &mut Value,
    ) {
        let speed_mode = body
            .get("speed_mode")
            .and_then(Value::as_str)
            .map(|s| s.to_ascii_lowercase());
        let turbo_mode = matches!(speed_mode.as_deref(), Some("turbo" | "fast" | "speed"));
        let explicit_teacache = body.get("teacache").and_then(Value::as_bool);
        let teacache_thresh = body.get("teacache_threshold").and_then(Value::as_f64);
        let teacache = match explicit_teacache {
            Some(true) => {
                let mut cfg = TeaCacheConfig::default_for_model(model_id);
                cfg.enabled = true;
                if let Some(t) =
                    teacache_thresh.filter(|t| t.is_finite() && (0.01..=3.0).contains(t))
                {
                    cfg.reuse_threshold = t;
                }
                Some(cfg)
            }
            Some(false) => None,
            None if turbo_mode || self.config.default_teacache => {
                let cfg = TeaCacheConfig::default_for_model(model_id);
                cfg.enabled.then_some(cfg)
            }
            None => None,
        };
        let fast_steps = if turbo_mode && body.get("steps").is_none() {
            FastStepSchedule::for_model(model_id, None)
        } else {
            None
        };
        let force_speed_quants = body
            .get("speed_quant")
            .and_then(Value::as_bool)
            .unwrap_or(false);
        let enable_speed_quants = body
            .get("speed_quant")
            .and_then(Value::as_bool)
            .unwrap_or(self.config.enable_speed_quants);
        let opts = GraphSpeedOptions {
            enable_speed_quants,
            force_speed_quants,
            teacache,
            fast_steps,
            pin_text_encoder: self.config.pin_text_encoders,
        };
        let _ = apply_speed_graph_optimizations(
            graph,
            model_id,
            self.speed_quants.as_deref(),
            self.config.model_root.as_deref(),
            &opts,
        );
    }

    fn resolve_model_lora(
        &self,
        model: &str,
        body: &Value,
    ) -> Result<(Option<String>, f64), MediaError> {
        if let Some(loras_val) = body.get("loras")
            && !loras_val.is_null()
        {
            let arr = loras_val.as_array().ok_or_else(|| {
                MediaError::bad_request(
                    "invalid_loras",
                    "At most one LoRA per request is supported",
                )
            })?;
            if arr.len() > 1 {
                return Err(MediaError::bad_request(
                    "invalid_loras",
                    "At most one LoRA per request is supported",
                ));
            }
            if let Some(item) = arr.first() {
                let name = item
                    .get("name")
                    .and_then(Value::as_str)
                    .filter(|s| !s.is_empty())
                    .ok_or_else(|| MediaError::bad_request("invalid_loras", "invalid_loras"))?;
                let model_loras = self
                    .lock_data
                    .models
                    .get(model)
                    .map(|m| &m.loras)
                    .ok_or_else(|| {
                        MediaError::bad_request("unknown_lora", format!("Unknown LoRA {name:?}"))
                    })?;
                let spec = model_loras.get(name).ok_or_else(|| {
                    MediaError::bad_request("unknown_lora", format!("Unknown LoRA {name:?}"))
                })?;
                if !self.artifact_present(&spec.target, spec.size) {
                    return Err(MediaError::unavailable(
                        "lora_not_staged",
                        format!("LoRA {name:?} is not staged"),
                    ));
                }
                let strength = parse_bounded_f64(
                    item.get("strength"),
                    spec.scale,
                    -5.0,
                    5.0,
                    "invalid_lora_strength",
                    "lora strength must be a finite number between -5.0 and 5.0",
                )?;
                let file = Path::new(&spec.target)
                    .file_name()
                    .and_then(|s| s.to_str())
                    .unwrap_or_default()
                    .to_owned();
                return Ok((Some(file), strength));
            }
        }

        if model == "krea-2-turbo-bf16"
            && let Some(style) = body.get("style")
            && !style.is_null()
        {
            let digest = canonical_digest(style);
            let entry = self
                .krea_styles
                .get(&digest)
                .ok_or_else(|| MediaError::bad_request("image_style_not_admitted", ""))?;
            if let Some(lora) = entry.get("lora").and_then(Value::as_str) {
                let scale = entry.get("scale").and_then(Value::as_f64).unwrap_or(1.0);
                return Ok((Some(lora.to_owned()), scale));
            }
        }
        Ok((None, 1.0))
    }
}
