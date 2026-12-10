use std::collections::{BTreeMap, BTreeSet};
use std::path::{Path, PathBuf};
use std::sync::Arc;
use std::sync::atomic::{AtomicBool, Ordering};
use std::time::{Duration, Instant};

use anyhow::Result;
use base64::Engine as _;
use base64::engine::general_purpose::STANDARD as BASE64;
use serde_json::{Value, json};
use tokio::sync::{Mutex as AsyncMutex, Notify};
use uuid::Uuid;

use crate::comfyui::ComfyClient;
use crate::errors::MediaError;
use crate::jobs::{
    JobStatus, MediaJob, MediaJobStore, PublicMediaJob, StoreError, TransitionPatch,
    atomic_write_bytes, validate_job_id,
};
use crate::models::{ModelLock, load_lock};
use crate::video::{VCN_CODEC_ORDER, transcode_to_mp4_atomic};
use crate::workflows::{
    allowed_h3_size, allowed_krea_size, allowed_wan22_size, build_krea2_workflow,
    build_minimax_h3_workflow, build_wan22_ti2v_workflow, canonical_digest, krea2_workflow_sha256,
    load_workflow_spec, sha256_bytes,
};

pub type YieldHook = Arc<dyn Fn(&str, Duration) -> bool + Send + Sync>;
pub type AdmissionHook = Arc<dyn Fn(&str) -> Result<(), (String, Option<u64>)> + Send + Sync>;

#[derive(Debug, Clone)]
pub struct MediaConfig {
    pub comfy_url: String,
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
    pub job_store: Arc<MediaJobStore>,
    render_lock: Arc<AsyncMutex<()>>,
    yield_hook: Option<YieldHook>,
    admission_hook: Option<AdmissionHook>,
    worker_wake: Arc<Notify>,
    stop_flag: Arc<AtomicBool>,
}

fn is_hex64(s: &str) -> bool {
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
        let job_store = Arc::new(MediaJobStore::new(&config.state_dir)?);
        let _ = job_store.recover_incomplete_jobs()?;

        let svc = Arc::new(Self {
            config,
            lock_data,
            krea_workflow_sha,
            krea_styles,
            comfy,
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
        if let Some(krea) = self.lock_data.models.get("krea-2-turbo-bf16") {
            for (name, spec) in &krea.loras {
                let ok = self.artifact_present(&spec.target, spec.size);
                let file_name = Path::new(&spec.target)
                    .file_name()
                    .and_then(|s| s.to_str())
                    .unwrap_or_default();
                out.insert(
                    name.clone(),
                    json!({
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
                    "ready": ready && !disabled,
                    "disabled": disabled,
                    "revision": entry.revision,
                })
            })
            .collect()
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

    fn resolve_krea_lora(&self, body: &Value) -> Result<(Option<String>, f64), MediaError> {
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
                let krea_loras = self
                    .lock_data
                    .models
                    .get("krea-2-turbo-bf16")
                    .map(|m| &m.loras)
                    .ok_or_else(|| {
                        MediaError::bad_request("unknown_lora", format!("Unknown LoRA {name:?}"))
                    })?;
                let spec = krea_loras.get(name).ok_or_else(|| {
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

        if let Some(style) = body.get("style")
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

    async fn prepare_image_request(
        &self,
        body: &Value,
    ) -> Result<(String, Value, u64, Value), MediaError> {
        let obj = body
            .as_object()
            .ok_or_else(|| MediaError::bad_request("invalid_json", "invalid_json"))?;
        if obj.get("n").and_then(Value::as_u64).unwrap_or(1) != 1 {
            return Err(MediaError::bad_request(
                "invalid_n",
                "Only n=1 is supported",
            ));
        }
        let fmt = obj
            .get("response_format")
            .and_then(Value::as_str)
            .unwrap_or("b64_json");
        if fmt != "b64_json" {
            return Err(MediaError::bad_request(
                "invalid_response_format",
                "Only response_format='b64_json' is supported",
            ));
        }
        let prompt = obj
            .get("prompt")
            .and_then(Value::as_str)
            .filter(|s| !s.trim().is_empty() && s.len() <= 8000)
            .ok_or_else(|| MediaError::bad_request("invalid_prompt", "invalid_prompt"))?;

        let request_id = match obj.get("request_id") {
            None | Some(Value::Null) => None,
            Some(Value::String(s)) if is_hex64(s) => Some(s.as_str()),
            _ => {
                return Err(MediaError::bad_request(
                    "invalid_request_id",
                    "request_id must be 64 lowercase hex chars",
                ));
            }
        };

        let model = obj
            .get("model")
            .and_then(Value::as_str)
            .filter(|s| !s.is_empty())
            .unwrap_or("krea-2-turbo-bf16");
        self.ensure_model_enabled(model)?;
        let payload_hash = canonical_digest(body);

        if model == "krea-2-turbo-bf16" {
            if let Some(wf_sha) = obj.get("workflow_sha256").and_then(Value::as_str)
                && !wf_sha.is_empty()
                && wf_sha != self.krea_workflow_sha
            {
                return Err(MediaError::bad_request(
                    "workflow_sha256_mismatch",
                    "workflow_sha256_mismatch",
                ));
            }
            let size_str = obj
                .get("size")
                .and_then(Value::as_str)
                .filter(|s| !s.is_empty())
                .unwrap_or("1536x1024");
            let dims = allowed_krea_size(size_str).ok_or_else(|| {
                MediaError::bad_request(
                    "invalid_size",
                    format!("Unsupported Krea size: {size_str}"),
                )
            })?;
            let seed = match obj.get("seed") {
                None | Some(Value::Null) => u64::from_str_radix(&payload_hash[..15], 16)
                    .map_err(|_| MediaError::bad_request("invalid_seed", "invalid_seed"))?,
                Some(v) => v
                    .as_u64()
                    .ok_or_else(|| MediaError::bad_request("invalid_seed", "invalid_seed"))?,
            };
            let steps = parse_bounded_u32(
                obj.get("steps"),
                8,
                1,
                200,
                "invalid_steps",
                "steps must be an integer between 1 and 200",
            )?;
            let cfg = parse_bounded_f64(
                obj.get("cfg"),
                1.0,
                0.0,
                30.0,
                "invalid_cfg",
                "cfg must be a finite number between 0.0 and 30.0",
            )?;
            let (lora_file, lora_strength) = self.resolve_krea_lora(body)?;
            let key = request_id.unwrap_or(payload_hash.as_str());
            let prompt_id = Uuid::new_v5(
                &Uuid::NAMESPACE_URL,
                format!("dubu-image:krea2:{key}").as_bytes(),
            )
            .to_string();
            let graph = build_krea2_workflow(
                &self.config.workflows_dir,
                prompt,
                dims.0,
                dims.1,
                seed,
                steps,
                cfg,
                lora_file.as_deref(),
                lora_strength,
                &format!("dubu/krea2/{prompt_id}"),
            )
            .map_err(|e| MediaError::bad_request("invalid_krea_request", e.to_string()))?;
            let meta = json!({
                "model": model,
                "size": size_str,
                "seed": seed,
                "prompt_id": prompt_id,
            });
            return Ok((prompt_id, graph, seed, meta));
        }

        if model == "minimax-h3-image" {
            let kind = obj
                .get("kind")
                .and_then(Value::as_str)
                .filter(|s| !s.is_empty())
                .unwrap_or("cover");
            if !matches!(kind, "cover" | "portrait") {
                return Err(MediaError::bad_request(
                    "invalid_kind",
                    "kind must be 'cover' or 'portrait'",
                ));
            }
            let default_size = if kind == "cover" {
                "1536x1152"
            } else {
                "1152x1536"
            };
            let size_str = obj
                .get("size")
                .and_then(Value::as_str)
                .filter(|s| !s.is_empty())
                .unwrap_or(default_size);
            let dims = allowed_h3_size(kind, size_str).ok_or_else(|| {
                MediaError::bad_request(
                    "invalid_size",
                    format!("Unsupported MiniMax H3 {kind} size: {size_str}"),
                )
            })?;
            let seed = match obj.get("seed") {
                None | Some(Value::Null) => 42u64,
                Some(v) => v
                    .as_u64()
                    .ok_or_else(|| MediaError::bad_request("invalid_seed", "invalid_seed"))?,
            };
            let key = request_id.unwrap_or(payload_hash.as_str());
            let prompt_id = Uuid::new_v5(
                &Uuid::NAMESPACE_URL,
                format!("dubu-image:h3:{key}").as_bytes(),
            )
            .to_string();
            let mut ref_uploaded = None;
            if kind == "portrait" {
                let ref_b64 = obj
                    .get("reference_b64")
                    .and_then(Value::as_str)
                    .filter(|s| !s.is_empty())
                    .ok_or_else(|| {
                        MediaError::bad_request(
                            "missing_reference",
                            "Portraits require reference_b64",
                        )
                    })?;
                let ref_bytes = BASE64
                    .decode(ref_b64)
                    .map_err(|_| MediaError::bad_request("invalid_reference_b64", ""))?;
                let ref_name = obj
                    .get("reference_filename")
                    .and_then(Value::as_str)
                    .unwrap_or("reference.png");
                ref_uploaded = Some(self.comfy.upload_image(ref_name, ref_bytes).await?);
            } else if obj.get("reference_b64").is_some_and(|v| !v.is_null()) {
                return Err(MediaError::bad_request(
                    "unexpected_reference",
                    "Covers do not accept reference_b64",
                ));
            }
            let graph = build_minimax_h3_workflow(
                &self.config.workflows_dir,
                prompt,
                kind,
                seed,
                Some(dims.0),
                Some(dims.1),
                ref_uploaded.as_deref(),
                Some(&format!("flowy/{kind}/{prompt_id}")),
            )
            .map_err(|e| MediaError::bad_request("invalid_h3_request", e.to_string()))?;
            let meta = json!({
                "model": model,
                "kind": kind,
                "size": size_str,
                "seed": seed,
                "prompt_id": prompt_id,
            });
            return Ok((prompt_id, graph, seed, meta));
        }

        Err(MediaError::bad_request(
            "unknown_model",
            format!("Unsupported image model: {model:?}"),
        ))
    }

    fn check_admission(&self, model: &str) -> Result<(), MediaError> {
        if let Some(hook) = &self.admission_hook
            && let Err((reason, _gtt)) = hook(model)
        {
            return Err(MediaError::unavailable(
                "admission_denied",
                format!("Unified-memory/thermal admission denied: {reason}"),
            ));
        }
        Ok(())
    }

    fn read_cached_sync_generation(
        &self,
        req_id: &str,
        payload_hash: &str,
    ) -> Result<Option<Value>, MediaError> {
        let record_path = self.config.state_dir.join(format!("{req_id}.json"));
        let image_path = self.config.state_dir.join(format!("{req_id}.png"));
        if !record_path.is_file() {
            return Ok(None);
        }
        let record: Value = serde_json::from_str(
            &std::fs::read_to_string(&record_path)
                .map_err(|e| MediaError::bad_gateway("state_read_error", e.to_string()))?,
        )
        .map_err(|e| MediaError::bad_gateway("state_read_error", e.to_string()))?;
        if record.get("payload_sha256").and_then(Value::as_str) != Some(payload_hash) {
            return Err(MediaError::conflict("image_request_id_conflict", ""));
        }
        if record.get("state").and_then(Value::as_str) == Some("completed") && image_path.is_file()
        {
            let raw = std::fs::read(&image_path)
                .map_err(|e| MediaError::bad_gateway("state_read_error", e.to_string()))?;
            let digest = sha256_bytes(&raw);
            if Some(digest.as_str()) != record.get("output_sha256").and_then(Value::as_str) {
                return Err(MediaError::conflict("image_output_changed", ""));
            }
            return Ok(Some(json!({
                "data": [{
                    "b64_json": BASE64.encode(&raw),
                    "seed": record["seed"],
                    "sha256": digest,
                    "prompt_id": record["prompt_id"],
                    "request_id": req_id,
                }]
            })));
        }
        Ok(None)
    }

    pub async fn generate(&self, body: Value) -> Result<Value, MediaError> {
        let request_id = body
            .get("request_id")
            .and_then(Value::as_str)
            .filter(|s| is_hex64(s))
            .map(str::to_owned);
        let payload_hash = canonical_digest(&body);

        if let Some(ref req_id) = request_id
            && let Some(cached) = self.read_cached_sync_generation(req_id, &payload_hash)?
        {
            return Ok(cached);
        }

        let _guard = self.render_lock.lock().await;
        if let Some(ref req_id) = request_id
            && let Some(cached) = self.read_cached_sync_generation(req_id, &payload_hash)?
        {
            return Ok(cached);
        }
        let model_for_admission = body
            .get("model")
            .and_then(Value::as_str)
            .filter(|s| !s.is_empty())
            .unwrap_or("krea-2-turbo-bf16");
        self.ensure_model_enabled(model_for_admission)?;
        self.check_admission(model_for_admission)?;
        if !self.comfy.queue_idle().await? {
            return Err(MediaError::unavailable("image_worker_busy", ""));
        }
        let (prompt_id, graph, seed, meta) = self.prepare_image_request(&body).await?;
        if let Some(ref req_id) = request_id {
            let mut rec = meta.as_object().cloned().unwrap_or_default();
            rec.insert("payload_sha256".into(), json!(payload_hash));
            rec.insert("prompt_id".into(), json!(prompt_id));
            rec.insert("seed".into(), json!(seed));
            rec.insert("state".into(), json!("submitted"));
            let bytes = serde_json::to_vec_pretty(&Value::Object(rec))
                .map_err(|e| MediaError::bad_gateway("state_write_error", e.to_string()))?;
            atomic_write_bytes(
                &self.config.state_dir.join(format!("{req_id}.json")),
                &bytes,
            )
            .map_err(|e| MediaError::bad_gateway("state_write_error", e.to_string()))?;
        }
        let mut drop_guard = SyncRenderDropGuard {
            comfy: self.comfy.clone(),
            prompt_id: prompt_id.clone(),
            armed: true,
        };
        let rendered = self
            .comfy
            .render_media(&prompt_id, &graph, || false)
            .await?;
        drop_guard.disarm();
        let out_sha = sha256_bytes(&rendered.bytes);
        if let Some(ref req_id) = request_id {
            atomic_write_bytes(
                &self.config.state_dir.join(format!("{req_id}.png")),
                &rendered.bytes,
            )
            .map_err(|e| MediaError::bad_gateway("state_write_error", e.to_string()))?;
            let mut rec = meta.as_object().cloned().unwrap_or_default();
            rec.insert("payload_sha256".into(), json!(payload_hash));
            rec.insert("prompt_id".into(), json!(prompt_id));
            rec.insert("seed".into(), json!(seed));
            rec.insert("output_sha256".into(), json!(out_sha));
            rec.insert("state".into(), json!("completed"));
            let bytes = serde_json::to_vec_pretty(&Value::Object(rec))
                .map_err(|e| MediaError::bad_gateway("state_write_error", e.to_string()))?;
            atomic_write_bytes(
                &self.config.state_dir.join(format!("{req_id}.json")),
                &bytes,
            )
            .map_err(|e| MediaError::bad_gateway("state_write_error", e.to_string()))?;
        }
        let mut item = json!({
            "b64_json": BASE64.encode(&rendered.bytes),
            "seed": seed,
            "sha256": out_sha,
            "prompt_id": prompt_id,
        });
        if let Some(req_id) = request_id {
            item["request_id"] = json!(req_id);
        }
        Ok(json!({ "data": [item] }))
    }

    fn validate_media_job_payload(
        &self,
        body: &Value,
    ) -> Result<(String, String, String, u32), MediaError> {
        let obj = body
            .as_object()
            .ok_or_else(|| MediaError::bad_request("invalid_json", "invalid_json"))?;
        let prompt = obj
            .get("prompt")
            .and_then(Value::as_str)
            .filter(|s| !s.trim().is_empty() && s.len() <= 8000)
            .ok_or_else(|| MediaError::bad_request("invalid_prompt", "invalid_prompt"))?;
        let model = obj
            .get("model")
            .and_then(Value::as_str)
            .filter(|s| !s.is_empty())
            .unwrap_or("krea-2-turbo-bf16");
        self.ensure_model_enabled(model)?;

        if model == "wan2.2-ti2v-5b" {
            let size_str = obj
                .get("size")
                .and_then(Value::as_str)
                .filter(|s| !s.is_empty())
                .unwrap_or("1280x704");
            let dims = allowed_wan22_size(size_str).ok_or_else(|| {
                MediaError::bad_request(
                    "invalid_size",
                    format!("Unsupported Wan 2.2 size: {size_str}"),
                )
            })?;
            let frames = parse_bounded_u32(
                obj.get("frames"),
                121,
                1,
                512,
                "invalid_frames",
                "frames must be an integer between 1 and 512",
            )?;
            let fps = parse_bounded_u32(
                obj.get("fps"),
                24,
                1,
                120,
                "invalid_fps",
                "fps must be an integer between 1 and 120",
            )?;
            let steps = parse_bounded_u32(
                obj.get("steps"),
                24,
                1,
                200,
                "invalid_steps",
                "steps must be an integer between 1 and 200",
            )?;
            let cfg = parse_bounded_f64(
                obj.get("cfg"),
                5.0,
                0.0,
                30.0,
                "invalid_cfg",
                "cfg must be a finite number between 0.0 and 30.0",
            )?;
            let seed = match obj.get("seed") {
                None | Some(Value::Null) => 42u64,
                Some(v) => v
                    .as_u64()
                    .ok_or_else(|| MediaError::bad_request("invalid_seed", "invalid_seed"))?,
            };
            let has_ref = if let Some(v) = obj.get("reference_b64")
                && !v.is_null()
            {
                let s = v
                    .as_str()
                    .filter(|s| !s.is_empty())
                    .ok_or_else(|| MediaError::bad_request("invalid_reference_b64", ""))?;
                BASE64
                    .decode(s)
                    .map_err(|_| MediaError::bad_request("invalid_reference_b64", ""))?;
                true
            } else {
                false
            };
            build_wan22_ti2v_workflow(
                &self.config.workflows_dir,
                prompt,
                dims.0,
                dims.1,
                frames,
                fps,
                steps,
                cfg,
                seed,
                has_ref.then_some("placeholder.png"),
                "dubu/wan22",
            )
            .map_err(|e| MediaError::bad_request("invalid_video_request", e.to_string()))?;
            let priority = obj
                .get("priority")
                .and_then(Value::as_str)
                .filter(|s| !s.is_empty())
                .unwrap_or("P3_video");
            return Ok(("video".into(), model.into(), priority.into(), steps));
        }

        if model == "krea-2-turbo-bf16" {
            let size_str = obj
                .get("size")
                .and_then(Value::as_str)
                .filter(|s| !s.is_empty())
                .unwrap_or("1536x1024");
            if allowed_krea_size(size_str).is_none() {
                return Err(MediaError::bad_request(
                    "invalid_size",
                    format!("Unsupported Krea size: {size_str}"),
                ));
            }
            let steps = parse_bounded_u32(
                obj.get("steps"),
                8,
                1,
                200,
                "invalid_steps",
                "steps must be an integer between 1 and 200",
            )?;
            let _ = parse_bounded_f64(
                obj.get("cfg"),
                1.0,
                0.0,
                30.0,
                "invalid_cfg",
                "cfg must be a finite number between 0.0 and 30.0",
            )?;
            self.resolve_krea_lora(body)?;
            let priority = obj
                .get("priority")
                .and_then(Value::as_str)
                .filter(|s| !s.is_empty())
                .unwrap_or("P2_image");
            return Ok(("image".into(), model.into(), priority.into(), steps));
        }

        if model == "minimax-h3-image" {
            let kind = obj
                .get("kind")
                .and_then(Value::as_str)
                .filter(|s| !s.is_empty())
                .unwrap_or("cover");
            if !matches!(kind, "cover" | "portrait") {
                return Err(MediaError::bad_request(
                    "invalid_kind",
                    "kind must be 'cover' or 'portrait'",
                ));
            }
            let default_size = if kind == "cover" {
                "1536x1152"
            } else {
                "1152x1536"
            };
            let size_str = obj
                .get("size")
                .and_then(Value::as_str)
                .filter(|s| !s.is_empty())
                .unwrap_or(default_size);
            if allowed_h3_size(kind, size_str).is_none() {
                return Err(MediaError::bad_request(
                    "invalid_size",
                    format!("Unsupported MiniMax H3 {kind} size: {size_str}"),
                ));
            }
            if let Some(v) = obj.get("seed")
                && !v.is_null()
                && v.as_u64().is_none()
            {
                return Err(MediaError::bad_request("invalid_seed", "invalid_seed"));
            }
            if kind == "portrait" {
                let s = obj
                    .get("reference_b64")
                    .and_then(Value::as_str)
                    .filter(|s| !s.is_empty())
                    .ok_or_else(|| {
                        MediaError::bad_request(
                            "missing_reference",
                            "Portraits require reference_b64",
                        )
                    })?;
                BASE64
                    .decode(s)
                    .map_err(|_| MediaError::bad_request("invalid_reference_b64", ""))?;
            } else if obj.get("reference_b64").is_some_and(|v| !v.is_null()) {
                return Err(MediaError::bad_request(
                    "unexpected_reference",
                    "Covers do not accept reference_b64",
                ));
            }
            let priority = obj
                .get("priority")
                .and_then(Value::as_str)
                .filter(|s| !s.is_empty())
                .unwrap_or("P2_image");
            return Ok(("image".into(), model.into(), priority.into(), 6));
        }

        Err(MediaError::bad_request(
            "unknown_model",
            format!("Unsupported media model: {model:?}"),
        ))
    }

    pub fn submit_media_job(&self, body: Value) -> Result<(PublicMediaJob, bool), MediaError> {
        let (media_type, model, priority, step_total) = self.validate_media_job_payload(&body)?;
        let idem = body
            .get("idempotency_key")
            .or_else(|| body.get("request_id"))
            .and_then(Value::as_str)
            .map(str::trim)
            .filter(|s| !s.is_empty())
            .map(str::to_owned)
            .unwrap_or_else(|| Uuid::new_v4().simple().to_string());
        let payload_hash = canonical_digest(&body);
        let (job, created) = self
            .job_store
            .submit_job(
                &idem,
                &payload_hash,
                &media_type,
                &model,
                &priority,
                body,
                step_total,
            )
            .map_err(|err| match err {
                StoreError::Conflict(msg) => MediaError::conflict("media_job_conflict", msg),
                StoreError::Invalid(msg) => MediaError::bad_request("invalid_media_job", msg),
                other => MediaError::bad_gateway("job_store_error", other.to_string()),
            })?;
        self.worker_wake.notify_one();
        Ok((PublicMediaJob::from(&job), created))
    }

    pub fn get_media_job(&self, job_id: &str) -> Result<PublicMediaJob, MediaError> {
        validate_job_id(job_id)
            .map_err(|_| MediaError::bad_request("invalid_job_id", "Invalid job_id"))?;
        let job = self
            .job_store
            .get_job(job_id)
            .map_err(|e| MediaError::bad_gateway("job_store_error", e.to_string()))?
            .ok_or_else(|| MediaError::not_found("job_not_found", ""))?;
        Ok(PublicMediaJob::from(&job))
    }

    pub fn list_media_jobs(&self) -> Result<Vec<PublicMediaJob>, MediaError> {
        let jobs = self
            .job_store
            .list_jobs(50)
            .map_err(|e| MediaError::bad_gateway("job_store_error", e.to_string()))?;
        Ok(jobs.iter().map(PublicMediaJob::from).collect())
    }

    pub fn cancel_media_job(&self, job_id: &str) -> Result<PublicMediaJob, MediaError> {
        validate_job_id(job_id)
            .map_err(|_| MediaError::bad_request("invalid_job_id", "Invalid job_id"))?;
        let job = self
            .job_store
            .request_cancel(job_id)
            .map_err(|e| MediaError::bad_gateway("job_store_error", e.to_string()))?
            .ok_or_else(|| MediaError::not_found("job_not_found", ""))?;
        self.worker_wake.notify_one();
        Ok(PublicMediaJob::from(&job))
    }

    pub fn get_media_artifact(
        &self,
        job_id: &str,
    ) -> Result<(Vec<u8>, String, String), MediaError> {
        validate_job_id(job_id)
            .map_err(|_| MediaError::bad_request("invalid_job_id", "Invalid job_id"))?;
        let job = self
            .job_store
            .get_job(job_id)
            .map_err(|e| MediaError::bad_gateway("job_store_error", e.to_string()))?
            .ok_or_else(|| MediaError::not_found("job_not_found", ""))?;
        if job.status != JobStatus::Succeeded {
            return Err(MediaError::conflict(
                "artifact_not_ready",
                format!("Job status is {:?}", job.status),
            ));
        }
        let path_str = job
            .artifact_path
            .as_deref()
            .ok_or_else(|| MediaError::not_found("artifact_missing", ""))?;
        let path = Path::new(path_str);
        if !path.is_file() {
            return Err(MediaError::not_found("artifact_missing", ""));
        }
        let raw = std::fs::read(path)
            .map_err(|e| MediaError::bad_gateway("artifact_read_error", e.to_string()))?;
        Ok((
            raw,
            job.artifact_mime
                .unwrap_or_else(|| "application/octet-stream".to_owned()),
            job.artifact_sha256.unwrap_or_default(),
        ))
    }

    async fn build_media_job_graph(
        &self,
        job_id: &str,
        payload: &Value,
    ) -> Result<(String, Value), MediaError> {
        let model = payload
            .get("model")
            .and_then(Value::as_str)
            .filter(|s| !s.is_empty())
            .unwrap_or("krea-2-turbo-bf16");
        if model == "wan2.2-ti2v-5b" {
            let size_str = payload
                .get("size")
                .and_then(Value::as_str)
                .filter(|s| !s.is_empty())
                .unwrap_or("1280x704");
            let dims = allowed_wan22_size(size_str)
                .ok_or_else(|| MediaError::bad_request("invalid_size", ""))?;
            let mut ref_uploaded = None;
            if let Some(ref_b64) = payload.get("reference_b64").and_then(Value::as_str)
                && !ref_b64.is_empty()
            {
                let ref_bytes = BASE64
                    .decode(ref_b64)
                    .map_err(|_| MediaError::bad_request("invalid_reference_b64", ""))?;
                let ref_name = payload
                    .get("reference_filename")
                    .and_then(Value::as_str)
                    .unwrap_or("reference.png");
                ref_uploaded = Some(self.comfy.upload_image(ref_name, ref_bytes).await?);
            }
            let prompt_id = Uuid::new_v5(
                &Uuid::NAMESPACE_URL,
                format!("dubu-video:wan22:{job_id}").as_bytes(),
            )
            .to_string();
            let prompt = payload
                .get("prompt")
                .and_then(Value::as_str)
                .unwrap_or_default();
            let graph = build_wan22_ti2v_workflow(
                &self.config.workflows_dir,
                prompt,
                dims.0,
                dims.1,
                payload
                    .get("frames")
                    .and_then(Value::as_u64)
                    .and_then(|v| u32::try_from(v).ok())
                    .unwrap_or(121),
                payload
                    .get("fps")
                    .and_then(Value::as_u64)
                    .and_then(|v| u32::try_from(v).ok())
                    .unwrap_or(24),
                payload
                    .get("steps")
                    .and_then(Value::as_u64)
                    .and_then(|v| u32::try_from(v).ok())
                    .unwrap_or(24),
                payload.get("cfg").and_then(Value::as_f64).unwrap_or(5.0),
                payload.get("seed").and_then(Value::as_u64).unwrap_or(42),
                ref_uploaded.as_deref(),
                &format!("dubu/wan22/{job_id}"),
            )
            .map_err(|e| MediaError::bad_request("invalid_video_request", e.to_string()))?;
            return Ok((prompt_id, graph));
        }

        let (prompt_id, graph, _, _) = self.prepare_image_request(payload).await?;
        Ok((prompt_id, graph))
    }

    async fn job_worker_loop(self: Arc<Self>) {
        while !self.stop_flag.load(Ordering::SeqCst) {
            match self.job_store.claim_next_queued() {
                Ok(Some(job)) => self.execute_media_job(job).await,
                Ok(None) => {
                    tokio::select! {
                        _ = self.worker_wake.notified() => {}
                        _ = tokio::time::sleep(Duration::from_millis(200)) => {}
                    }
                }
                Err(err) => {
                    tracing::error!("media job store poll error: {err:#}");
                    tokio::time::sleep(Duration::from_millis(200)).await;
                }
            }
        }
    }

    pub async fn execute_media_job(&self, job: MediaJob) {
        let job_id = job.job_id.clone();
        if let Some(ref y) = self.yield_hook {
            let start = Instant::now();
            while y(&job.priority, start.elapsed()) {
                if self.stop_flag.load(Ordering::SeqCst)
                    || self.job_store.is_cancel_requested(&job_id)
                {
                    break;
                }
                tokio::time::sleep(Duration::from_millis(100)).await;
            }
        }
        if self.job_store.is_cancel_requested(&job_id) {
            let _ = self.job_store.transition(
                &job_id,
                JobStatus::Cancelled,
                TransitionPatch::default(),
            );
            return;
        }
        if self.stop_flag.load(Ordering::SeqCst) {
            return;
        }
        if let Some(ref hook) = self.admission_hook
            && let Err((reason, gtt)) = hook(&job.model)
        {
            let _ = self.job_store.transition(
                &job_id,
                JobStatus::Failed,
                TransitionPatch {
                    error_code: Some(reason.to_ascii_uppercase()),
                    error_message: Some(format!("Admission denied before start: {reason}")),
                    peak_gtt_bytes: gtt,
                    ..TransitionPatch::default()
                },
            );
            return;
        }

        if self
            .job_store
            .transition(&job_id, JobStatus::Encoding, TransitionPatch::default())
            .is_err()
        {
            return;
        }

        let (prompt_id, graph) = match self.build_media_job_graph(&job_id, &job.payload).await {
            Ok(v) => v,
            Err(err) => {
                let _ = self.job_store.transition(
                    &job_id,
                    JobStatus::Failed,
                    TransitionPatch {
                        error_code: Some(err.code.to_owned()),
                        error_message: Some(err.message),
                        ..TransitionPatch::default()
                    },
                );
                return;
            }
        };

        if self.job_store.is_cancel_requested(&job_id) {
            let _ = self.job_store.transition(
                &job_id,
                JobStatus::Cancelled,
                TransitionPatch::default(),
            );
            return;
        }
        if self.stop_flag.load(Ordering::SeqCst) {
            return;
        }

        let _ = self.job_store.transition(
            &job_id,
            JobStatus::Denoising,
            TransitionPatch {
                step_current: Some(0),
                ..TransitionPatch::default()
            },
        );
        let rendered = {
            let _guard = self.render_lock.lock().await;
            self.comfy
                .render_media(&prompt_id, &graph, || {
                    self.stop_flag.load(Ordering::SeqCst)
                        || self.job_store.is_cancel_requested(&job_id)
                })
                .await
        };
        let rendered = match rendered {
            Ok(r) => r,
            Err(err) if err.code == "job_cancelled" => {
                let _ = self.job_store.transition(
                    &job_id,
                    JobStatus::Cancelled,
                    TransitionPatch::default(),
                );
                return;
            }
            Err(err) => {
                let _ = self.job_store.transition(
                    &job_id,
                    JobStatus::Failed,
                    TransitionPatch {
                        error_code: Some(err.code.to_owned()),
                        error_message: Some(err.message),
                        ..TransitionPatch::default()
                    },
                );
                return;
            }
        };

        if self.job_store.is_cancel_requested(&job_id) {
            let _ = self.job_store.transition(
                &job_id,
                JobStatus::Cancelled,
                TransitionPatch::default(),
            );
            return;
        }

        let _ = self.job_store.transition(
            &job_id,
            JobStatus::VaeDecode,
            TransitionPatch {
                step_current: Some(job.step_total),
                ..TransitionPatch::default()
            },
        );

        if job.media_type == "video" {
            let _ = self.job_store.transition(
                &job_id,
                JobStatus::Transcoding,
                TransitionPatch::default(),
            );
            let scratch = match self.job_store.scratch_dir(&job_id) {
                Ok(dir) => dir,
                Err(err) => {
                    let _ = self.job_store.transition(
                        &job_id,
                        JobStatus::Failed,
                        TransitionPatch {
                            error_code: Some("transcode_scratch_failed".into()),
                            error_message: Some(err.to_string()),
                            ..TransitionPatch::default()
                        },
                    );
                    return;
                }
            };
            let raw_ext = Path::new(&rendered.filename)
                .extension()
                .and_then(|s| s.to_str())
                .unwrap_or("webp");
            let raw_path = scratch.join(format!("raw.{raw_ext}"));
            if let Err(err) = std::fs::write(&raw_path, &rendered.bytes) {
                let _ = self.job_store.transition(
                    &job_id,
                    JobStatus::Failed,
                    TransitionPatch {
                        error_code: Some("transcode_write_failed".into()),
                        error_message: Some(err.to_string()),
                        ..TransitionPatch::default()
                    },
                );
                return;
            }
            let final_mp4 = self.job_store.artifacts_root.join(format!("{job_id}.mp4"));
            let fps = job
                .payload
                .get("fps")
                .and_then(Value::as_u64)
                .and_then(|v| u32::try_from(v).ok())
                .unwrap_or(24)
                .clamp(1, 120);
            let render_device = self.config.render_device.clone();
            let transcode_res = tokio::time::timeout(
                Duration::from_secs(600),
                tokio::task::spawn_blocking(move || {
                    transcode_to_mp4_atomic(
                        &raw_path,
                        &scratch,
                        &final_mp4,
                        &render_device,
                        VCN_CODEC_ORDER,
                        fps,
                        22,
                    )
                }),
            )
            .await;
            match transcode_res {
                Ok(Ok(Ok(report))) => {
                    if self.job_store.is_cancel_requested(&job_id) {
                        let _ = std::fs::remove_file(&report.path);
                        let _ = self.job_store.transition(
                            &job_id,
                            JobStatus::Cancelled,
                            TransitionPatch::default(),
                        );
                        return;
                    }
                    let _ = self.job_store.transition(
                        &job_id,
                        JobStatus::Succeeded,
                        TransitionPatch {
                            artifact_path: Some(report.path),
                            artifact_sha256: Some(report.sha256),
                            artifact_mime: Some("video/mp4".into()),
                            ..TransitionPatch::default()
                        },
                    );
                }
                Ok(Ok(Err(err))) => {
                    let _ = self.job_store.transition(
                        &job_id,
                        JobStatus::Failed,
                        TransitionPatch {
                            error_code: Some("transcode_failed".into()),
                            error_message: Some(err.to_string()),
                            ..TransitionPatch::default()
                        },
                    );
                }
                Ok(Err(join_err)) => {
                    let _ = self.job_store.transition(
                        &job_id,
                        JobStatus::Failed,
                        TransitionPatch {
                            error_code: Some("transcode_panicked".into()),
                            error_message: Some(join_err.to_string()),
                            ..TransitionPatch::default()
                        },
                    );
                }
                Err(_) => {
                    let _ = self.job_store.transition(
                        &job_id,
                        JobStatus::Failed,
                        TransitionPatch {
                            error_code: Some("transcode_timeout".into()),
                            error_message: Some("ffmpeg transcode timed out after 600s".into()),
                            ..TransitionPatch::default()
                        },
                    );
                }
            }
            return;
        }

        if self.job_store.is_cancel_requested(&job_id) {
            let _ = self.job_store.transition(
                &job_id,
                JobStatus::Cancelled,
                TransitionPatch::default(),
            );
            return;
        }

        let ext = Path::new(&rendered.filename)
            .extension()
            .and_then(|s| s.to_str())
            .unwrap_or("png");
        match self
            .job_store
            .commit_artifact(&job_id, &rendered.bytes, ext)
        {
            Ok((path, sha)) => {
                let _ = self.job_store.transition(
                    &job_id,
                    JobStatus::Succeeded,
                    TransitionPatch {
                        artifact_path: Some(path.display().to_string()),
                        artifact_sha256: Some(sha),
                        artifact_mime: Some(rendered.mime),
                        ..TransitionPatch::default()
                    },
                );
            }
            Err(err) => {
                let _ = self.job_store.transition(
                    &job_id,
                    JobStatus::Failed,
                    TransitionPatch {
                        error_code: Some("artifact_commit_failed".into()),
                        error_message: Some(err.to_string()),
                        ..TransitionPatch::default()
                    },
                );
            }
        }
    }
}
