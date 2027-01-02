//! Speed-first UMA runtime presets, speed-quant overlay resolution, TeaCache / EasyCache
//! step-skipping, text-encoder residency pinning, and multi-worker CFG / job-parallel routing.

use std::collections::{BTreeMap, HashMap, VecDeque};
use std::path::Path;
use std::sync::Mutex;
use std::sync::atomic::{AtomicUsize, Ordering};

use anyhow::{Context, Result};
use serde::{Deserialize, Serialize};
use serde_json::{Map, Value, json};

use crate::media::comfyui::ComfyClient;
use crate::media::workflows::sha256_bytes;

pub const DEFAULT_SPEED_QUANTS_PATH: &str = "catalog/media/speed-quants.json";

/// Hardware-aware ComfyUI launch preset for unified-memory and discrete GPUs.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "kebab-case")]
pub enum ComfyRuntimePreset {
    /// High-memory UMA with ROCm Comfy-Kitchen kernels (e.g. Strix Halo 96-128 GiB gfx1151):
    /// `--highvram --cache-classic --use-ck-attention`, minimal VRAM reservation, text encoders
    /// stay resident across requests.
    UmaHighSpeed,
    /// Mid-tier UMA or >= 24 GiB discrete GPU without Comfy-Kitchen attention:
    /// `--highvram --cache-classic --use-pytorch-cross-attention`.
    BalancedHighVram,
    /// Memory-constrained host (< 32 GiB): `--lowvram --cache-lru 4 --use-pytorch-cross-attention`.
    LowVramSafe,
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct ComfyLaunchSpec {
    pub preset: ComfyRuntimePreset,
    pub vram_flag: &'static str,
    pub cache_flag: &'static str,
    pub attention_flag: &'static str,
    pub reserve_vram_gb: u32,
    pub mem_limit_gb: u32,
    pub pin_text_encoders: bool,
}

impl ComfyRuntimePreset {
    /// Auto-select the fastest safe ComfyUI launch preset for host hardware.
    pub fn auto_select(total_ram_gib: u64, is_uma: bool, has_rocm_ck: bool) -> Self {
        if is_uma && total_ram_gib >= 64 && has_rocm_ck {
            Self::UmaHighSpeed
        } else if total_ram_gib >= 32 {
            Self::BalancedHighVram
        } else {
            Self::LowVramSafe
        }
    }

    /// Detect the local Linux host's UMA / ROCm profile and select the optimal preset.
    pub fn detect_local() -> Self {
        if let Ok(raw) = std::env::var("DUBU_MEDIA_SPEED_PRESET") {
            match raw.trim().to_ascii_lowercase().as_str() {
                "uma-highspeed" | "uma" | "highspeed" => return Self::UmaHighSpeed,
                "balanced" | "balanced-highvram" => return Self::BalancedHighVram,
                "lowvram" | "low-vram-safe" => return Self::LowVramSafe,
                _ => {}
            }
        }
        let total_ram_gib = detect_total_ram_gib().unwrap_or(16);
        let has_kfd = Path::new("/dev/kfd").exists();
        let is_uma = has_kfd && total_ram_gib >= 64;
        Self::auto_select(total_ram_gib, is_uma, has_kfd)
    }

    pub fn launch_spec(self) -> ComfyLaunchSpec {
        match self {
            Self::UmaHighSpeed => ComfyLaunchSpec {
                preset: self,
                vram_flag: "--highvram",
                cache_flag: "--cache-classic",
                attention_flag: "--use-ck-attention",
                reserve_vram_gb: 4,
                mem_limit_gb: 96,
                pin_text_encoders: true,
            },
            Self::BalancedHighVram => ComfyLaunchSpec {
                preset: self,
                vram_flag: "--highvram",
                cache_flag: "--cache-classic",
                attention_flag: "--use-pytorch-cross-attention",
                reserve_vram_gb: 8,
                mem_limit_gb: 48,
                pin_text_encoders: true,
            },
            Self::LowVramSafe => ComfyLaunchSpec {
                preset: self,
                vram_flag: "--lowvram",
                cache_flag: "--cache-none",
                attention_flag: "--use-pytorch-cross-attention",
                reserve_vram_gb: 16,
                mem_limit_gb: 24,
                pin_text_encoders: false,
            },
        }
    }

    pub fn cli_args(self) -> Vec<String> {
        let s = self.launch_spec();
        vec![
            s.vram_flag.to_owned(),
            s.cache_flag.to_owned(),
            s.attention_flag.to_owned(),
            "--reserve-vram".to_owned(),
            s.reserve_vram_gb.to_string(),
        ]
    }
}

fn detect_total_ram_gib() -> Option<u64> {
    let meminfo = std::fs::read_to_string("/proc/meminfo").ok()?;
    for line in meminfo.lines() {
        if let Some(rest) = line.strip_prefix("MemTotal:") {
            let kb: u64 = rest.split_whitespace().next()?.parse().ok()?;
            return Some(kb / (1024 * 1024));
        }
    }
    None
}

/// TeaCache / ComfyUI native `EasyCache` residual caching configuration.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct TeaCacheConfig {
    pub enabled: bool,
    pub reuse_threshold: f64,
    pub start_percent: f64,
    pub end_percent: f64,
}

impl TeaCacheConfig {
    /// Calibrated per-model TeaCache/EasyCache threshold balancing speedup and PSNR.
    pub fn default_for_model(model_id: &str) -> Self {
        match model_id {
            // Distilled 4-8 step models & CFG-free MAGI-2 already run minimal steps.
            "krea-2-turbo-bf16"
            | "qwen-image-2.1-turbo"
            | "minimax-h3-image"
            | "ltx-2.5-distilled"
            | "magi-2"
            | "magi-2-preview" => Self {
                enabled: false,
                reuse_threshold: 0.12,
                start_percent: 0.20,
                end_percent: 0.90,
            },
            // Multi-step video & image DiTs get 1.5x-2.1x speedup from EasyCache step reuse.
            "wan2.2-ti2v-5b" | "minimax-h3-video" => Self {
                enabled: true,
                reuse_threshold: 0.22,
                start_percent: 0.15,
                end_percent: 0.95,
            },
            "flux-3-image-klein" | "moss-image-sft" => Self {
                enabled: true,
                reuse_threshold: 0.18,
                start_percent: 0.15,
                end_percent: 0.95,
            },
            _ => Self {
                enabled: false,
                reuse_threshold: 0.18,
                start_percent: 0.15,
                end_percent: 0.95,
            },
        }
    }
}

/// Distilled fast-step schedule parameters (4-8 steps for interactive latency).
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct FastStepSchedule {
    pub steps: u32,
    /// Optional explicit sigma schedule for `ManualSigmas` workflows (e.g. LTX-2.5 distilled).
    pub manual_sigmas: Option<String>,
}

impl FastStepSchedule {
    pub fn for_model(model_id: &str, requested_steps: Option<u32>) -> Option<Self> {
        let steps = requested_steps.unwrap_or(match model_id {
            "krea-2-turbo-bf16" | "qwen-image-2.1-turbo" => 4,
            "flux-3-image-klein" => 6,
            "minimax-h3-image" => 4,
            "ltx-2.5-distilled" => 6,
            "wan2.2-ti2v-5b" | "minimax-h3-video" => 8,
            "moss-image-sft" => 8,
            _ => return None,
        });
        let clamped = steps.clamp(4, 8);
        let manual_sigmas = if model_id == "ltx-2.5-distilled" {
            Some(ltx25_distilled_sigmas(clamped).to_owned())
        } else {
            None
        };
        Some(Self {
            steps: clamped,
            manual_sigmas,
        })
    }
}

/// Distilled sigma schedules for LTX-2.5 (4, 6, or 8 steps).
pub fn ltx25_distilled_sigmas(steps: u32) -> &'static str {
    match steps {
        0..=4 => "1.0, 0.98125, 0.909375, 0.421875, 0.0",
        5..=6 => "1.0, 0.990625, 0.975, 0.909375, 0.725, 0.421875, 0.0",
        _ => "1.0, 0.99375, 0.9875, 0.98125, 0.975, 0.909375, 0.725, 0.421875, 0.0",
    }
}

/// Separate speed-quant lock/overlay manifest (`catalog/media/speed-quants.json`).
/// Never mutates `catalog/media/models.json`.
#[derive(Debug, Clone, Default, Serialize, Deserialize)]
pub struct SpeedQuantOverlay {
    pub schema: u32,
    #[serde(default)]
    pub models: BTreeMap<String, SpeedQuantModelEntry>,
}

#[derive(Debug, Clone, Default, Serialize, Deserialize)]
pub struct SpeedQuantModelEntry {
    pub license: String,
    #[serde(default)]
    pub unet: Option<SpeedQuantArtifact>,
    #[serde(default)]
    pub text_encoder: Option<SpeedQuantArtifact>,
    #[serde(default)]
    pub fast_steps: Option<u32>,
    #[serde(default)]
    pub teacache: Option<TeaCacheConfig>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct SpeedQuantArtifact {
    pub format: String,
    pub source: String,
    #[serde(default)]
    pub repo: Option<String>,
    #[serde(default)]
    pub revision: Option<String>,
    #[serde(default)]
    pub path: Option<String>,
    /// Relative path under ComfyUI models root (e.g. `diffusion_models/krea2_turbo_int8_convrot.safetensors`).
    pub target: String,
    pub size: u64,
    pub sha256: String,
    pub loader_class: String,
    #[serde(default)]
    pub psnr_db: Option<f64>,
}

impl SpeedQuantOverlay {
    pub fn load(path: &Path) -> Result<Self> {
        let raw = std::fs::read_to_string(path)
            .with_context(|| format!("failed to read speed-quants overlay {}", path.display()))?;
        serde_json::from_str(&raw)
            .with_context(|| format!("failed to parse speed-quants overlay {}", path.display()))
    }

    pub fn load_optional(path: &Path) -> Option<Self> {
        if !path.is_file() {
            return None;
        }
        Self::load(path).ok()
    }

    /// Return the UNET speed-quant artifact for `model_id` if staged on disk under `model_root`
    /// (or if `force` is true for explicit speed-quant dry-runs/tests).
    pub fn resolve_unet(
        &self,
        model_id: &str,
        model_root: Option<&Path>,
        force: bool,
    ) -> Option<&SpeedQuantArtifact> {
        let art = self.models.get(model_id)?.unet.as_ref()?;
        if force || artifact_staged(model_root, &art.target, art.size) {
            Some(art)
        } else {
            None
        }
    }

    /// Return the text encoder speed-quant artifact for `model_id` if staged on disk under `model_root`.
    pub fn resolve_text_encoder(
        &self,
        model_id: &str,
        model_root: Option<&Path>,
        force: bool,
    ) -> Option<&SpeedQuantArtifact> {
        let art = self.models.get(model_id)?.text_encoder.as_ref()?;
        if force || artifact_staged(model_root, &art.target, art.size) {
            Some(art)
        } else {
            None
        }
    }
}

fn artifact_staged(model_root: Option<&Path>, target: &str, expected_size: u64) -> bool {
    let Some(root) = model_root else {
        return false;
    };
    let path = root.join(target);
    path.is_file()
        && path
            .metadata()
            .is_ok_and(|m| expected_size == 0 || m.len() == expected_size)
}

fn basename(target: &str) -> &str {
    Path::new(target)
        .file_name()
        .and_then(|s| s.to_str())
        .unwrap_or(target)
}

/// Request-level or policy-level speed options applied to a built ComfyUI workflow graph.
#[derive(Debug, Clone, Default)]
pub struct GraphSpeedOptions {
    pub enable_speed_quants: bool,
    pub force_speed_quants: bool,
    pub teacache: Option<TeaCacheConfig>,
    pub fast_steps: Option<FastStepSchedule>,
    pub pin_text_encoder: bool,
}

/// Summary of optimizations actually applied to a workflow graph.
#[derive(Debug, Clone, Default, Serialize, Deserialize)]
pub struct AppliedSpeedSummary {
    pub unet_override: Option<String>,
    pub clip_override: Option<String>,
    pub teacache_applied: bool,
    pub fast_steps_applied: Option<u32>,
    pub text_encoder_pinned: bool,
}

/// Rewrite a ComfyUI prompt graph in-place with speed-quant weight loaders, native `EasyCache`
/// (TeaCache), distilled fast-step schedules, and text-encoder device pinning.
pub fn apply_speed_graph_optimizations(
    graph: &mut Value,
    model_id: &str,
    overlay: Option<&SpeedQuantOverlay>,
    model_root: Option<&Path>,
    opts: &GraphSpeedOptions,
) -> AppliedSpeedSummary {
    let mut summary = AppliedSpeedSummary::default();
    let Some(nodes) = graph.as_object_mut() else {
        return summary;
    };

    // 1. Speed-quant UNET & text encoder overlay swap (only when staged on disk or forced).
    if opts.enable_speed_quants
        && let Some(ov) = overlay
    {
        if let Some(unet_art) = ov.resolve_unet(model_id, model_root, opts.force_speed_quants) {
            let unet_key = find_node_key(nodes, &["unet", "1"]);
            if let Some(key) = unet_key
                && let Some(node) = nodes.get_mut(&key).and_then(Value::as_object_mut)
            {
                let fname = basename(&unet_art.target).to_owned();
                node.insert("class_type".into(), json!(unet_art.loader_class));
                if let Some(inputs) = node.get_mut("inputs").and_then(Value::as_object_mut) {
                    inputs.insert("unet_name".into(), json!(fname));
                    if unet_art.loader_class == "UNETLoader" {
                        inputs
                            .entry("weight_dtype".to_owned())
                            .or_insert_with(|| json!("default"));
                    }
                }
                summary.unet_override = Some(fname);
            }
        }
        if let Some(clip_art) =
            ov.resolve_text_encoder(model_id, model_root, opts.force_speed_quants)
        {
            let clip_key = find_node_key(nodes, &["clip", "2"]);
            if let Some(key) = clip_key
                && let Some(node) = nodes.get_mut(&key).and_then(Value::as_object_mut)
            {
                let fname = basename(&clip_art.target).to_owned();
                node.insert("class_type".into(), json!(clip_art.loader_class));
                if let Some(inputs) = node.get_mut("inputs").and_then(Value::as_object_mut) {
                    inputs.insert("clip_name".into(), json!(fname));
                    if clip_art.loader_class == "CLIPLoader" {
                        inputs
                            .entry("device".to_owned())
                            .or_insert_with(|| json!("default"));
                    }
                }
                summary.clip_override = Some(fname);
            }
        }
    }

    // 2. Keep text encoders pinned on the active UMA/VRAM device (`device: "default"`, never `"cpu"`).
    if opts.pin_text_encoder
        && let Some(clip_key) = find_node_key(nodes, &["clip", "2"])
        && let Some(node) = nodes.get_mut(&clip_key).and_then(Value::as_object_mut)
        && node.get("class_type").and_then(Value::as_str) == Some("CLIPLoader")
        && let Some(inputs) = node.get_mut("inputs").and_then(Value::as_object_mut)
    {
        inputs.insert("device".into(), json!("default"));
        summary.text_encoder_pinned = true;
    }

    // 3. Distilled fast-step schedule (4-8 steps).
    if let Some(sched) = &opts.fast_steps {
        if let Some(sigmas) = &sched.manual_sigmas
            && let Some(sig_node) = nodes.get_mut("sigmas").and_then(Value::as_object_mut)
            && let Some(inputs) = sig_node.get_mut("inputs").and_then(Value::as_object_mut)
        {
            inputs.insert("sigmas".into(), json!(sigmas));
            summary.fast_steps_applied = Some(sched.steps);
        } else if let Some(sampler_key) = find_node_key(nodes, &["sampler", "6"])
            && let Some(sampler) = nodes.get_mut(&sampler_key).and_then(Value::as_object_mut)
            && let Some(inputs) = sampler.get_mut("inputs").and_then(Value::as_object_mut)
            && inputs.contains_key("steps")
        {
            inputs.insert("steps".into(), json!(sched.steps));
            summary.fast_steps_applied = Some(sched.steps);
        }
    }

    // 4. ComfyUI native `EasyCache` (TeaCache) step-skipping node spliced before sampler/guider.
    if let Some(tc) = opts.teacache
        && tc.enabled
        && splice_easycache_node(nodes, tc)
    {
        summary.teacache_applied = true;
    }

    summary
}

fn find_node_key(nodes: &Map<String, Value>, candidates: &[&str]) -> Option<String> {
    candidates
        .iter()
        .find(|&&k| nodes.contains_key(k))
        .map(|&s| s.to_owned())
}

fn splice_easycache_node(nodes: &mut Map<String, Value>, tc: TeaCacheConfig) -> bool {
    if nodes.contains_key("teacache") {
        return false;
    }
    // Find the node that consumes the model output (`guider`, `sampler`, or `6`).
    let consumer_key = find_node_key(nodes, &["guider", "sampler", "6"]);
    let Some(consumer_key) = consumer_key else {
        return false;
    };
    let existing_model_ref = nodes
        .get(&consumer_key)
        .and_then(|n| n.get("inputs"))
        .and_then(|i| i.get("model"))
        .cloned();
    let Some(model_ref) = existing_model_ref else {
        return false;
    };

    nodes.insert(
        "teacache".to_owned(),
        json!({
            "class_type": "EasyCache",
            "inputs": {
                "model": model_ref,
                "reuse_threshold": tc.reuse_threshold,
                "start_percent": tc.start_percent,
                "end_percent": tc.end_percent,
                "verbose": false,
            }
        }),
    );
    if let Some(consumer) = nodes.get_mut(&consumer_key).and_then(Value::as_object_mut)
        && let Some(inputs) = consumer.get_mut("inputs").and_then(Value::as_object_mut)
    {
        inputs.insert("model".into(), json!(["teacache", 0]));
        return true;
    }
    false
}

/// Telemetry & residency tracker for pinned text encoders and prompt conditioning reuse.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct TextEncoderCacheStats {
    pub pinned_encoders: usize,
    pub cached_prompts: usize,
    pub hits: usize,
    pub misses: usize,
    pub capacity: usize,
}

#[derive(Debug)]
struct EncoderCacheInner {
    capacity: usize,
    order: VecDeque<String>,
    /// `prompt_digest -> (model_id, worker_idx)`
    entries: HashMap<String, (String, usize)>,
    /// `model_id -> last worker_idx` that has this model's text encoder hot in UMA/VRAM.
    pinned_worker: HashMap<String, usize>,
    hits: usize,
    misses: usize,
}

pub struct TextEncoderPinCache {
    inner: Mutex<EncoderCacheInner>,
}

impl TextEncoderPinCache {
    pub fn new(capacity: usize) -> Self {
        Self {
            inner: Mutex::new(EncoderCacheInner {
                capacity: capacity.max(16),
                order: VecDeque::new(),
                entries: HashMap::new(),
                pinned_worker: HashMap::new(),
                hits: 0,
                misses: 0,
            }),
        }
    }

    pub fn prompt_cache_key(model_id: &str, prompt: &str, negative: &str) -> String {
        sha256_bytes(format!("{model_id}\0{prompt}\0{negative}").as_bytes())
    }

    /// Record a prompt encoding on `worker_idx`. Returns `true` if the same `(model, prompt, neg)`
    /// was already warm on this worker (ComfyUI `--cache-classic` conditioning hit).
    pub fn record_prompt(
        &self,
        model_id: &str,
        prompt: &str,
        negative: &str,
        worker_idx: usize,
    ) -> bool {
        let key = Self::prompt_cache_key(model_id, prompt, negative);
        let mut g = self
            .inner
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        g.pinned_worker.insert(model_id.to_owned(), worker_idx);
        if let Some((_, prev_worker)) = g.entries.get(&key)
            && *prev_worker == worker_idx
        {
            g.hits += 1;
            return true;
        }
        g.misses += 1;
        if !g.entries.contains_key(&key) {
            if g.order.len() >= g.capacity
                && let Some(evict) = g.order.pop_front()
            {
                g.entries.remove(&evict);
            }
            g.order.push_back(key.clone());
        }
        g.entries.insert(key, (model_id.to_owned(), worker_idx));
        false
    }

    /// Return the worker index that currently holds `model_id`'s text encoder resident.
    pub fn preferred_worker(&self, model_id: &str) -> Option<usize> {
        self.inner
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
            .pinned_worker
            .get(model_id)
            .copied()
    }

    pub fn stats(&self) -> TextEncoderCacheStats {
        let g = self
            .inner
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        TextEncoderCacheStats {
            pinned_encoders: g.pinned_worker.len(),
            cached_prompts: g.entries.len(),
            hits: g.hits,
            misses: g.misses,
            capacity: g.capacity,
        }
    }
}

/// Multi-worker CFG / job-parallel router across configured ComfyUI endpoints.
pub struct WorkerPoolRouter {
    workers: Vec<ComfyClient>,
    in_flight: Vec<AtomicUsize>,
    rr_cursor: AtomicUsize,
}

/// Guard decrementing a worker's active request count when dropped.
pub struct WorkerLease<'a> {
    pub worker_idx: usize,
    pub client: ComfyClient,
    counter: &'a AtomicUsize,
}

impl Drop for WorkerLease<'_> {
    fn drop(&mut self) {
        self.counter.fetch_sub(1, Ordering::AcqRel);
    }
}

/// Paired conditional / unconditional worker assignment for CFG-parallel execution.
#[derive(Debug, Clone)]
pub struct CfgParallelPlan {
    pub cond_worker_idx: usize,
    pub uncond_worker_idx: usize,
    pub cond_graph: Value,
    pub uncond_graph: Value,
}

impl WorkerPoolRouter {
    pub fn new(workers: Vec<ComfyClient>) -> Self {
        let in_flight = (0..workers.len()).map(|_| AtomicUsize::new(0)).collect();
        Self {
            workers,
            in_flight,
            rr_cursor: AtomicUsize::new(0),
        }
    }

    pub fn len(&self) -> usize {
        self.workers.len()
    }

    pub fn is_empty(&self) -> bool {
        self.workers.is_empty()
    }

    /// Select the least-loaded worker, preferring `affinity_worker` on tie so pinned text
    /// encoders stay hot in UMA/VRAM.
    pub fn acquire_worker(&self, affinity_worker: Option<usize>) -> WorkerLease<'_> {
        let n = self.workers.len();
        debug_assert!(n > 0);
        let start = self.rr_cursor.fetch_add(1, Ordering::Relaxed) % n;

        let mut best_idx = start;
        let mut best_load = self.in_flight[start].load(Ordering::Acquire);
        for offset in 1..n {
            let idx = (start + offset) % n;
            let load = self.in_flight[idx].load(Ordering::Acquire);
            if load < best_load || (load == best_load && affinity_worker == Some(idx)) {
                best_idx = idx;
                best_load = load;
            }
        }
        if let Some(aff) = affinity_worker
            && aff < n
            && self.in_flight[aff].load(Ordering::Acquire) == best_load
        {
            best_idx = aff;
        }

        self.in_flight[best_idx].fetch_add(1, Ordering::AcqRel);
        WorkerLease {
            worker_idx: best_idx,
            client: self.workers[best_idx].clone(),
            counter: &self.in_flight[best_idx],
        }
    }

    /// Build a CFG-parallel worker split plan when `cfg > 1.0` and at least 2 workers exist.
    ///
    /// Returns `None` if only 1 worker is configured or `cfg <= 1.0` (single-branch distilled).
    pub fn plan_cfg_parallel(
        &self,
        graph: &Value,
        cfg: f64,
        affinity_worker: Option<usize>,
    ) -> Option<CfgParallelPlan> {
        if self.workers.len() < 2 || cfg <= 1.0 {
            return None;
        }
        let cond_idx = affinity_worker
            .filter(|&i| i < self.workers.len())
            .unwrap_or(0);
        let mut uncond_idx = (cond_idx + 1) % self.workers.len();
        let mut min_load = self.in_flight[uncond_idx].load(Ordering::Acquire);
        for (i, slot) in self.in_flight.iter().enumerate().take(self.workers.len()) {
            if i == cond_idx {
                continue;
            }
            let load = slot.load(Ordering::Acquire);
            if load < min_load {
                min_load = load;
                uncond_idx = i;
            }
        }

        let mut cond_graph = graph.clone();
        let mut uncond_graph = graph.clone();
        annotate_cfg_branch(&mut cond_graph, "cond", cfg);
        annotate_cfg_branch(&mut uncond_graph, "uncond", cfg);

        Some(CfgParallelPlan {
            cond_worker_idx: cond_idx,
            uncond_worker_idx: uncond_idx,
            cond_graph,
            uncond_graph,
        })
    }

    pub fn in_flight_counts(&self) -> Vec<usize> {
        self.in_flight
            .iter()
            .map(|c| c.load(Ordering::Relaxed))
            .collect()
    }
}

fn annotate_cfg_branch(graph: &mut Value, branch: &str, cfg: f64) {
    if let Some(nodes) = graph.as_object_mut()
        && let Some(sampler_key) = find_node_key(nodes, &["sampler", "guider", "6"])
        && let Some(node) = nodes.get_mut(&sampler_key).and_then(Value::as_object_mut)
        && let Some(inputs) = node.get_mut("inputs").and_then(Value::as_object_mut)
    {
        inputs.insert("_dubu_cfg_branch".into(), json!(branch));
        inputs.insert("_dubu_cfg_scale".into(), json!(cfg));
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::time::Duration;

    #[test]
    fn runtime_preset_auto_selects_uma_high_speed_on_strix_halo() {
        let strix = ComfyRuntimePreset::auto_select(128, true, true);
        assert_eq!(strix, ComfyRuntimePreset::UmaHighSpeed);
        let args = strix.cli_args();
        assert!(args.contains(&"--highvram".to_owned()));
        assert!(args.contains(&"--cache-classic".to_owned()));
        assert!(args.contains(&"--use-ck-attention".to_owned()));
        assert!(strix.launch_spec().pin_text_encoders);

        let mid = ComfyRuntimePreset::auto_select(48, false, false);
        assert_eq!(mid, ComfyRuntimePreset::BalancedHighVram);
        assert!(
            mid.cli_args()
                .contains(&"--use-pytorch-cross-attention".to_owned())
        );

        let small = ComfyRuntimePreset::auto_select(16, true, false);
        assert_eq!(small, ComfyRuntimePreset::LowVramSafe);
        assert!(small.cli_args().contains(&"--lowvram".to_owned()));
    }

    #[test]
    fn speed_overlay_teacache_and_fast_steps_rewrite_graphs_cleanly() {
        let overlay = SpeedQuantOverlay {
            schema: 1,
            models: BTreeMap::from([(
                "flux-3-image-klein".to_owned(),
                SpeedQuantModelEntry {
                    license: "flux-3-klein-non-commercial-license".to_owned(),
                    unet: Some(SpeedQuantArtifact {
                        format: "w8a8-int8-convrot".to_owned(),
                        source: "hf-pinned".to_owned(),
                        repo: Some("unsloth/flux-3-image-klein-FP8".to_owned()),
                        revision: Some("affde3246472311c236dbde7257652561ee59858".to_owned()),
                        path: Some("flux-3-image-klein-INT8-ConvRot.safetensors".to_owned()),
                        target: "diffusion_models/flux-3-image-klein-INT8-ConvRot.safetensors"
                            .to_owned(),
                        size: 16,
                        sha256: "0".repeat(64),
                        loader_class: "UNETLoader".to_owned(),
                        psnr_db: Some(46.5),
                    }),
                    text_encoder: Some(SpeedQuantArtifact {
                        format: "w8a8-int8-convrot".to_owned(),
                        source: "hf-pinned".to_owned(),
                        repo: Some("Comfy-Org/Krea-2".to_owned()),
                        revision: Some("588feaf955b08b9ac4723eeb751752ab045dba71".to_owned()),
                        path: Some("text_encoders/qwen3vl_4b_int8_convrot.safetensors".to_owned()),
                        target: "text_encoders/qwen3vl_4b_int8_convrot.safetensors".to_owned(),
                        size: 16,
                        sha256: "1".repeat(64),
                        loader_class: "CLIPLoader".to_owned(),
                        psnr_db: Some(47.2),
                    }),
                    fast_steps: Some(6),
                    teacache: Some(TeaCacheConfig::default_for_model("flux-3-image-klein")),
                },
            )]),
        };

        let tmp = tempfile::tempdir().unwrap();
        std::fs::create_dir_all(tmp.path().join("diffusion_models")).unwrap();
        std::fs::create_dir_all(tmp.path().join("text_encoders")).unwrap();
        std::fs::write(
            tmp.path()
                .join("diffusion_models/flux-3-image-klein-INT8-ConvRot.safetensors"),
            vec![0u8; 16],
        )
        .unwrap();
        std::fs::write(
            tmp.path()
                .join("text_encoders/qwen3vl_4b_int8_convrot.safetensors"),
            vec![0u8; 16],
        )
        .unwrap();

        let mut graph = json!({
            "unet": {
                "class_type": "UnetLoaderGGUF",
                "inputs": { "unet_name": "flux-3-image-klein-Q8_0.gguf" }
            },
            "clip": {
                "class_type": "CLIPLoader",
                "inputs": { "clip_name": "qwen3vl_4b_bf16.safetensors", "type": "flux3", "device": "cpu" }
            },
            "sampler": {
                "class_type": "KSampler",
                "inputs": { "model": ["unet", 0], "steps": 15, "cfg": 1.0 }
            }
        });

        let summary = apply_speed_graph_optimizations(
            &mut graph,
            "flux-3-image-klein",
            Some(&overlay),
            Some(tmp.path()),
            &GraphSpeedOptions {
                enable_speed_quants: true,
                force_speed_quants: false,
                teacache: Some(TeaCacheConfig::default_for_model("flux-3-image-klein")),
                fast_steps: FastStepSchedule::for_model("flux-3-image-klein", Some(6)),
                pin_text_encoder: true,
            },
        );

        assert_eq!(
            summary.unet_override.as_deref(),
            Some("flux-3-image-klein-INT8-ConvRot.safetensors")
        );
        assert_eq!(
            summary.clip_override.as_deref(),
            Some("qwen3vl_4b_int8_convrot.safetensors")
        );
        assert!(summary.teacache_applied);
        assert_eq!(summary.fast_steps_applied, Some(6));
        assert!(summary.text_encoder_pinned);

        assert_eq!(graph["unet"]["class_type"], "UNETLoader");
        assert_eq!(
            graph["unet"]["inputs"]["unet_name"],
            "flux-3-image-klein-INT8-ConvRot.safetensors"
        );
        assert_eq!(graph["clip"]["inputs"]["device"], "default");
        assert_eq!(graph["teacache"]["class_type"], "EasyCache");
        assert_eq!(graph["teacache"]["inputs"]["model"], json!(["unet", 0]));
        assert_eq!(graph["sampler"]["inputs"]["model"], json!(["teacache", 0]));
        assert_eq!(graph["sampler"]["inputs"]["steps"], 6);
    }

    #[test]
    fn text_encoder_pin_cache_tracks_hits_and_worker_affinity() {
        let cache = TextEncoderPinCache::new(32);
        assert!(!cache.record_prompt("krea-2-turbo-bf16", "ceramic bowl", "", 0));
        assert!(cache.record_prompt("krea-2-turbo-bf16", "ceramic bowl", "", 0));
        assert_eq!(cache.preferred_worker("krea-2-turbo-bf16"), Some(0));
        let st = cache.stats();
        assert_eq!(st.hits, 1);
        assert_eq!(st.misses, 1);
        assert_eq!(st.pinned_encoders, 1);
    }

    #[test]
    fn worker_pool_routes_least_loaded_and_splits_cfg_parallel() {
        let w0 = ComfyClient::new(
            "http://127.0.0.1:8188",
            Duration::from_secs(1),
            Duration::from_secs(30),
        )
        .unwrap();
        let w1 = ComfyClient::new(
            "http://127.0.0.1:8189",
            Duration::from_secs(1),
            Duration::from_secs(30),
        )
        .unwrap();
        let pool = WorkerPoolRouter::new(vec![w0, w1]);

        let lease0 = pool.acquire_worker(Some(0));
        assert_eq!(lease0.worker_idx, 0);
        // While worker 0 has 1 in-flight, next acquisition goes to idle worker 1!
        let lease1 = pool.acquire_worker(Some(0));
        assert_eq!(lease1.worker_idx, 1);
        assert_eq!(pool.in_flight_counts(), vec![1, 1]);
        drop(lease0);
        drop(lease1);
        assert_eq!(pool.in_flight_counts(), vec![0, 0]);

        let graph = json!({
            "sampler": { "class_type": "KSampler", "inputs": { "cfg": 5.0 } }
        });
        assert!(pool.plan_cfg_parallel(&graph, 1.0, Some(0)).is_none());
        let plan = pool.plan_cfg_parallel(&graph, 5.0, Some(0)).unwrap();
        assert_eq!(plan.cond_worker_idx, 0);
        assert_eq!(plan.uncond_worker_idx, 1);
        assert_eq!(
            plan.cond_graph["sampler"]["inputs"]["_dubu_cfg_branch"],
            "cond"
        );
        assert_eq!(
            plan.uncond_graph["sampler"]["inputs"]["_dubu_cfg_branch"],
            "uncond"
        );
    }

    #[test]
    fn repo_speed_quants_catalog_parses_and_has_valid_sha256_receipts() {
        let path = std::path::PathBuf::from(env!("CARGO_MANIFEST_DIR"))
            .join("../..")
            .join(DEFAULT_SPEED_QUANTS_PATH);
        let overlay = SpeedQuantOverlay::load(&path).expect("load catalog/media/speed-quants.json");
        assert_eq!(overlay.schema, 1);
        for model_id in [
            "krea-2-turbo-bf16",
            "flux-3-image-klein",
            "minimax-h3-image",
            "ltx-2.5-distilled",
            "wan2.2-ti2v-5b",
        ] {
            let entry = overlay
                .models
                .get(model_id)
                .unwrap_or_else(|| panic!("missing {model_id} in speed-quants.json"));
            assert!(!entry.license.is_empty());
            if let Some(u) = &entry.unet {
                assert_eq!(u.sha256.len(), 64, "bad unet sha256 for {model_id}");
                assert!(u.size > 0);
                assert_eq!(u.loader_class, "UNETLoader");
            }
            if let Some(te) = &entry.text_encoder {
                assert_eq!(
                    te.sha256.len(),
                    64,
                    "bad text_encoder sha256 for {model_id}"
                );
                assert!(te.size > 0);
                assert_eq!(te.loader_class, "CLIPLoader");
            }
        }
    }

    #[tokio::test]
    async fn multi_worker_sync_generation_applies_teacache_speed_quants_and_encoder_cache() {
        use axum::extract::{Path as AxumPath, Query, State};
        use axum::http::StatusCode;
        use axum::routing::{get, post};
        use axum::{Json, Router};
        use std::sync::Arc;
        use tokio::net::TcpListener;

        async fn spawn_worker() -> (String, Arc<Mutex<Vec<Value>>>) {
            let prompts = Arc::new(Mutex::new(Vec::new()));
            let app = Router::new()
                .route(
                    "/queue",
                    get(|| async { Json(json!({"queue_running": [], "queue_pending": []})) }),
                )
                .route(
                    "/prompt",
                    post(|State(st): State<Arc<Mutex<Vec<Value>>>>, Json(body): Json<Value>| async move {
                        let id = body["prompt_id"].as_str().unwrap_or("p").to_owned();
                        st.lock().unwrap().push(body["prompt"].clone());
                        Json(json!({"prompt_id": id}))
                    }),
                )
                .route(
                    "/history/{id}",
                    get(|AxumPath(id): AxumPath<String>| async move {
                        Json(json!({
                            id: {
                                "status": {"status_str": "success"},
                                "outputs": {"save": {"images": [{"filename": "out.png", "subfolder": "", "type": "output"}]}}
                            }
                        }))
                    }),
                )
                .route(
                    "/view",
                    get(|Query(_q): Query<HashMap<String, String>>| async move {
                        (StatusCode::OK, b"\x89PNG\r\n\x1a\nmockpng".to_vec())
                    }),
                )
                .with_state(Arc::clone(&prompts));
            let listener = TcpListener::bind("127.0.0.1:0").await.unwrap();
            let addr = listener.local_addr().unwrap();
            tokio::spawn(async move {
                axum::serve(listener, app).await.unwrap();
            });
            (format!("http://{addr}"), prompts)
        }

        let (url0, prompts0) = spawn_worker().await;
        let (url1, prompts1) = spawn_worker().await;
        let tmp = tempfile::tempdir().unwrap();
        let media_dir = std::path::PathBuf::from(env!("CARGO_MANIFEST_DIR"))
            .join("../..")
            .join("catalog/media");

        let mut cfg = crate::media::MediaConfig::new(
            url0,
            tmp.path().join("state"),
            media_dir.join("models.json"),
            media_dir.join("workflows"),
        );
        cfg.extra_comfy_urls.push(url1);
        cfg.poll_interval = Duration::from_millis(10);
        cfg.start_job_worker = false;
        let svc = crate::media::MediaService::new(cfg, None, None).unwrap();

        let req = json!({
            "model": "flux-3-image-klein",
            "prompt": "ceramic bowl on oak table",
            "size": "1024x1024",
            "speed_mode": "turbo",
            "speed_quant": true,
            "teacache": true
        });
        let resp1 = svc.generate(req.clone()).await.unwrap();
        assert!(resp1["data"][0]["b64_json"].is_string());

        // Second identical prompt should hit the same affinity worker & increment encoder cache hits
        let resp2 = svc.generate(req).await.unwrap();
        assert!(resp2["data"][0]["b64_json"].is_string());

        let health = svc.health().await;
        assert_eq!(health["configured_comfy_workers"], 2);
        assert_eq!(health["speed_quants_loaded"], true);
        assert_eq!(health["text_encoder_cache"]["hits"], 1);
        assert_eq!(health["text_encoder_cache"]["misses"], 1);

        let all_prompts: Vec<Value> = prompts0
            .lock()
            .unwrap()
            .iter()
            .chain(prompts1.lock().unwrap().iter())
            .cloned()
            .collect();
        assert_eq!(all_prompts.len(), 2);
        let g = &all_prompts[0];
        assert_eq!(g["unet"]["class_type"], "UNETLoader");
        assert_eq!(
            g["unet"]["inputs"]["unet_name"],
            "flux-3-image-klein-INT8-ConvRot.safetensors"
        );
        assert_eq!(
            g["clip"]["inputs"]["clip_name"],
            "qwen3vl_4b_int8_convrot.safetensors"
        );
        assert_eq!(g["teacache"]["class_type"], "EasyCache");
        assert_eq!(g["sampler"]["inputs"]["steps"], 6);
        assert_eq!(g["sampler"]["inputs"]["model"], json!(["teacache", 0]));
    }
}
