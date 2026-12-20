use crate::audio::{OpenAiAudioClient, voices_catalog};
use crate::comfyui::ComfyClient;
use crate::errors::MediaError;
use crate::jobs::MediaJobStore;
use crate::models::{ModelLock, load_lock};
use crate::workflows::{canonical_digest, krea2_workflow_sha256, load_workflow_spec};
use anyhow::Result;
use base64::Engine as _;
use serde_json::{Value, json};
use std::collections::{BTreeMap, BTreeSet};
use std::path::{Path, PathBuf};
use std::sync::Arc;
use std::sync::atomic::{AtomicBool, Ordering};
use std::time::Duration;
use tokio::sync::{Mutex as AsyncMutex, Notify};

mod jobs;
mod sync_ops;

pub type YieldHook = Arc<dyn Fn(&str, Duration) -> bool + Send + Sync>;

pub type AdmissionHook = Arc<dyn Fn(&str) -> Result<(), (String, Option<u64>)> + Send + Sync>;

#[derive(Debug, Clone)]
pub struct MediaConfig {
    pub comfy_url: String,
    pub tts_url: Option<String>,
    pub stt_url: Option<String>,
    pub state_dir: PathBuf,
    pub model_root: Option<PathBuf>,
    pub lock_path: PathBuf,
    pub workflows_dir: PathBuf,
    pub poll_interval: Duration,
    pub render_timeout: Duration,
    pub disabled_models: BTreeSet<String>,
    pub render_device: String,
    pub start_job_worker: bool,
}

impl MediaConfig {
    pub fn new(
        comfy_url: impl Into<String>,
        state_dir: impl Into<PathBuf>,
        lock_path: impl Into<PathBuf>,
        workflows_dir: impl Into<PathBuf>,
    ) -> Self {
        Self {
            comfy_url: comfy_url.into(),
            tts_url: None,
            stt_url: None,
            state_dir: state_dir.into(),
            model_root: None,
            lock_path: lock_path.into(),
            workflows_dir: workflows_dir.into(),
            poll_interval: Duration::from_secs(1),
            render_timeout: Duration::from_secs(900),
            disabled_models: BTreeSet::new(),
            render_device: "/dev/dri/renderD128".to_owned(),
            start_job_worker: true,
        }
    }
}

pub struct MediaService {
    pub config: MediaConfig,
    pub lock_data: ModelLock,
    krea_workflow_sha: String,
    krea_styles: BTreeMap<String, Value>,
    pub comfy: ComfyClient,
    pub audio_client: OpenAiAudioClient,
    pub job_store: Arc<MediaJobStore>,
    render_lock: Arc<AsyncMutex<()>>,
    yield_hook: Option<YieldHook>,
    admission_hook: Option<AdmissionHook>,
    worker_wake: Arc<Notify>,
    stop_flag: Arc<AtomicBool>,
}

/// Return whether `s` is a 64-character lowercase hexadecimal SHA-256 digest.
pub fn is_hex64(s: &str) -> bool {
    s.len() == 64
        && s.bytes()
            .all(|b| b.is_ascii_digit() || (b'a'..=b'f').contains(&b))
}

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
                    comfy.interrupt().await;
                });
            }
        }
    }
}

impl MediaService {
    pub fn new(
        config: MediaConfig,
        yield_hook: Option<YieldHook>,
        admission_hook: Option<AdmissionHook>,
    ) -> Result<Arc<Self>> {
        std::fs::create_dir_all(&config.state_dir)?;
        let lock_data = load_lock(&config.lock_path)?;
        let krea_workflow_sha = krea2_workflow_sha256(&config.workflows_dir)?;
        let krea_spec = load_workflow_spec(&config.workflows_dir, "krea2.json")?;
        let krea_styles = krea_spec
            .get("styles")
            .and_then(Value::as_object)
            .map(|m| m.iter().map(|(k, v)| (k.clone(), v.clone())).collect())
            .unwrap_or_default();
        let comfy = ComfyClient::new(
            config.comfy_url.clone(),
            config.poll_interval,
            config.render_timeout,
        )?;
        let audio_client = OpenAiAudioClient::new(config.render_timeout)?;
        let job_store = Arc::new(MediaJobStore::new(&config.state_dir)?);
        let _ = job_store.recover_incomplete_jobs()?;

        let svc = Arc::new(Self {
            config,
            lock_data,
            krea_workflow_sha,
            krea_styles,
            comfy,
            audio_client,
            job_store,
            render_lock: Arc::new(AsyncMutex::new(())),
            yield_hook,
            admission_hook,
            worker_wake: Arc::new(Notify::new()),
            stop_flag: Arc::new(AtomicBool::new(false)),
        });

        if svc.config.start_job_worker {
            let worker_svc = Arc::clone(&svc);
            tokio::spawn(async move {
                worker_svc.job_worker_loop().await;
            });
        }

        Ok(svc)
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
                json!({
                    "id": id,
                    "object": "model",
                    "name": entry.name,
                    "modality": entry.modality_str(),
                    "license": entry.license,
                    "ready": ready && !disabled,
                    "disabled": disabled,
                    "revision": entry.revision,
                })
            })
            .collect()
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
        let (comfy_ok, idle) = match self.comfy.queue_idle().await {
            Ok(idle) => (true, idle),
            Err(_) => (false, false),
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
            "status": if comfy_ok { "ok" } else { "degraded" },
            "comfy_reachable": comfy_ok,
            "comfy_idle": idle,
            "models": models,
        })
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
