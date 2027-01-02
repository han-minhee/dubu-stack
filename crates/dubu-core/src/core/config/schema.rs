use std::collections::BTreeMap;
use std::path::PathBuf;

use serde::{Deserialize, Serialize};

use crate::core::dtype::{CoreError, Result};
use crate::core::memory::{MemoryTiersConfig, MemoryTopology};
use crate::core::npu::{NpuCapability, NpuMode, NpuOffloadConfig};
use crate::core::profile::{APPLE_SMALL_MODEL_PREFILL_BATCH, DeviceProfile, TargetFamily};
use crate::core::ssd::{SsdOffloadConfig, SsdOffloadMode};

const GIB: u64 = 1024 * 1024 * 1024;
const MIB: u64 = 1024 * 1024;

pub const DEFAULT_HUB_ENDPOINT: &str = "https://huggingface.co";
pub const DEFAULT_HUB_REPO: &str = "dubu-stack/catalog";
pub const DEFAULT_HUB_REVISION: &str = "main";
pub const DEFAULT_SERVER_HOST: &str = "127.0.0.1";
pub const DEFAULT_SERVER_PORT: u16 = 13828;

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "lowercase")]
pub enum ConfigSource {
    Hardware,
    File,
    Env,
    Cli,
}

impl ConfigSource {
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Hardware => "hardware",
            Self::File => "file",
            Self::Env => "env",
            Self::Cli => "cli",
        }
    }
}

#[derive(Debug, Clone, Default, Serialize, Deserialize)]
pub struct ConfigProvenance {
    pub sources: BTreeMap<String, ConfigSource>,
}

impl ConfigProvenance {
    pub fn record(&mut self, key: impl Into<String>, source: ConfigSource) {
        self.sources.insert(key.into(), source);
    }

    pub fn get(&self, key: &str) -> ConfigSource {
        self.sources
            .get(key)
            .copied()
            .unwrap_or(ConfigSource::Hardware)
    }
}

#[derive(Debug, Clone, Serialize)]
pub struct ConfigKeyDoc {
    pub key: &'static str,
    pub env: &'static str,
    pub kind: &'static str,
    pub description: &'static str,
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(default)]
pub struct HubStackConfig {
    pub endpoint: String,
    pub repo: String,
    pub revision: String,
}

impl Default for HubStackConfig {
    fn default() -> Self {
        Self {
            endpoint: DEFAULT_HUB_ENDPOINT.to_owned(),
            repo: DEFAULT_HUB_REPO.to_owned(),
            revision: DEFAULT_HUB_REVISION.to_owned(),
        }
    }
}

fn default_true() -> bool {
    true
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(default)]
pub struct RuntimeConfig {
    pub backend: String,
    pub default_model: Option<String>,
    pub live_model: Option<String>,
    #[serde(default = "default_true")]
    pub auto_deps: bool,
}

impl Default for RuntimeConfig {
    fn default() -> Self {
        Self {
            backend: "auto".to_owned(),
            default_model: None,
            live_model: None,
            auto_deps: true,
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Default, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum DraftStrategyKind {
    #[default]
    Off,
    Ngram,
    /// Draft-model-free suffix-only speculation served by the continuous batcher's
    /// cross-request `GlobalSuffixTree` when `engine.speculative.suffix_batcher` is on.
    Suffix,
    Mtp,
    SelfDraft,
    Npu,
}

impl DraftStrategyKind {
    pub fn parse(s: &str) -> Result<Self> {
        match s.trim().to_ascii_lowercase().replace('-', "_").as_str() {
            "off" | "none" | "" => Ok(Self::Off),
            "ngram" => Ok(Self::Ngram),
            "suffix" | "suffix_only" => Ok(Self::Suffix),
            "mtp" => Ok(Self::Mtp),
            "self_draft" | "selfdraft" => Ok(Self::SelfDraft),
            "npu" => Ok(Self::Npu),
            other => Err(CoreError::CacheError(format!(
                "unsupported speculative strategy '{other}' (expected off, ngram, suffix, mtp, self_draft, or npu)"
            ))),
        }
    }

    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Off => "off",
            Self::Ngram => "ngram",
            Self::Suffix => "suffix",
            Self::Mtp => "mtp",
            Self::SelfDraft => "self_draft",
            Self::Npu => "npu",
        }
    }
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(default)]
pub struct SpeculativeConfig {
    pub strategy: DraftStrategyKind,
    pub k: usize,
    pub expert_budget: Option<usize>,
    /// Opt-in acceptance-EMA adaptive ngram draft horizon (default: fixed `k`/horizon).
    /// Bounded by the quant tier, the shared `kv_span < 64` single-pass verify context
    /// gate, and on `Gemma4` `draft_k <= 7` (`verify_k <= 8`) to stay on the bit-exact
    /// small-batch verify path.
    pub adaptive_k: bool,
    /// Opt-in batcher suffix-speculation validation path (default off). Enables the
    /// `ContinuousBatcher` `GlobalSuffixTree` path and routes `strategy=suffix`
    /// requests to the batcher; ngram requests keep the direct engine path.
    pub suffix_batcher: bool,
}

impl Default for SpeculativeConfig {
    fn default() -> Self {
        Self {
            strategy: DraftStrategyKind::Off,
            k: 0,
            expert_budget: None,
            adaptive_k: false,
            suffix_batcher: false,
        }
    }
}

impl SpeculativeConfig {
    pub const fn is_active(&self) -> bool {
        !matches!(self.strategy, DraftStrategyKind::Off)
    }

    pub const fn is_ngram(&self) -> bool {
        matches!(self.strategy, DraftStrategyKind::Ngram)
    }

    /// Suffix-only speculative strategy (batcher `GlobalSuffixTree` path).
    pub const fn is_suffix(&self) -> bool {
        matches!(self.strategy, DraftStrategyKind::Suffix)
    }

    pub const fn is_mtp(&self) -> bool {
        matches!(self.strategy, DraftStrategyKind::Mtp)
    }

    pub const fn is_self_draft(&self) -> bool {
        matches!(self.strategy, DraftStrategyKind::SelfDraft)
    }

    pub const fn is_npu(&self) -> bool {
        matches!(self.strategy, DraftStrategyKind::Npu)
    }

    pub const fn draft_k(&self) -> usize {
        self.k
    }

    pub const fn expert_budget(&self) -> Option<usize> {
        self.expert_budget
    }

    pub const fn adaptive_k(&self) -> bool {
        self.adaptive_k
    }

    pub const fn suffix_batcher(&self) -> bool {
        self.suffix_batcher
    }
}

/// Inference engine scheduling and memory-residency defaults.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(default)]
pub struct EngineStackConfig {
    pub ctx: usize,
    pub max_batch: usize,
    /// `"auto"`, `"f16"`, `"q8"`, `"q4"`, `"k4v3"`, or `"k4v2"`.
    pub kv_dtype: String,
    pub repack_soa: bool,
    /// Execution recipe (`"auto"`, `"universal"`, built-in name, or custom `[recipes.<name>]`).
    pub recipe: String,
    /// Optional explicit fraction (`0.05..=0.50`) of physical UMA RAM reserved for OS/compositor.
    pub reserve_ram_fraction: Option<f64>,
    pub speculative: SpeculativeConfig,
}

impl Default for EngineStackConfig {
    fn default() -> Self {
        Self {
            ctx: 4096,
            max_batch: 128,
            kv_dtype: "auto".to_owned(),
            repack_soa: true,
            recipe: "auto".to_owned(),
            reserve_ram_fraction: None,
            speculative: SpeculativeConfig::default(),
        }
    }
}

/// HTTP serving listen address, concurrency, slot residency, auth, and TLS.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(default)]
pub struct ServerStackConfig {
    pub host: String,
    pub port: u16,
    pub max_concurrent_requests: usize,
    pub max_loaded_models: usize,
    pub request_timeout_secs: u64,
    pub default_max_tokens: usize,
    pub max_body_bytes: usize,
    pub api_key_file: Option<PathBuf>,
    pub admin_key_file: Option<PathBuf>,
    pub tls_cert: Option<PathBuf>,
    pub tls_key: Option<PathBuf>,
    pub reasoning: bool,
    /// Allowed browser CORS origins. Empty defaults to loopback dev origins (`localhost`, `127.0.0.1`, `[::1]`).
    pub cors_origins: Vec<String>,
}

impl Default for ServerStackConfig {
    fn default() -> Self {
        Self {
            host: DEFAULT_SERVER_HOST.to_owned(),
            port: DEFAULT_SERVER_PORT,
            max_concurrent_requests: 16,
            max_loaded_models: 2,
            request_timeout_secs: 300,
            default_max_tokens: 256,
            max_body_bytes: 16 * (MIB as usize),
            api_key_file: None,
            admin_key_file: None,
            tls_cert: None,
            tls_key: None,
            reasoning: false,
            cors_origins: Vec::new(),
        }
    }
}

/// Optional UMA memory headroom and GPU thermal admission gate.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(default)]
pub struct AdmissionConfig {
    pub enabled: bool,
    pub os_reserve_gib: u64,
    pub max_junction_c: f32,
    pub coordination_file: Option<PathBuf>,
}

impl Default for AdmissionConfig {
    fn default() -> Self {
        Self {
            enabled: false,
            os_reserve_gib: 16,
            max_junction_c: 95.0,
            coordination_file: None,
        }
    }
}

/// ComfyUI and optional TTS/STT media gateway configuration.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(default)]
pub struct MediaStackConfig {
    pub enabled: bool,
    #[serde(default = "default_media_backend")]
    pub backend: String,
    pub comfy_url: String,
    #[serde(default)]
    pub extra_comfy_urls: Vec<String>,
    #[serde(default = "default_job_limit")]
    pub max_active_jobs: usize,
    pub state_dir: PathBuf,
    pub model_root: Option<PathBuf>,
    pub lock_path: PathBuf,
    pub workflows_dir: PathBuf,
    pub tts_url: Option<String>,
    pub stt_url: Option<String>,
    pub disabled_models: Vec<String>,
    pub render_device: String,
    pub upstream_url: Option<String>,
    pub upstream_key_file: Option<PathBuf>,
}

fn default_job_limit() -> usize {
    64
}

fn default_media_backend() -> String {
    "auto".to_owned()
}

impl Default for MediaStackConfig {
    fn default() -> Self {
        Self {
            enabled: false,
            backend: default_media_backend(),
            extra_comfy_urls: Vec::new(),
            max_active_jobs: default_job_limit(),
            comfy_url: "http://127.0.0.1:8188".to_owned(),
            state_dir: PathBuf::from("./media-state"),
            model_root: None,
            lock_path: PathBuf::from("catalog/media/models.json"),
            workflows_dir: PathBuf::from("catalog/media/workflows"),
            tts_url: None,
            stt_url: None,
            disabled_models: Vec::new(),
            render_device: "/dev/dri/renderD128".to_owned(),
            upstream_url: None,
            upstream_key_file: None,
        }
    }
}

/// Distributed cluster transport and sharding settings.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(default)]
pub struct ClusterStackConfig {
    pub mode: String,
    pub world_size: usize,
    pub rank: usize,
    pub transport: String,
    pub bootstrap: String,
    pub wire_dtype: String,
    pub usb4_socket: Option<String>,
    pub usb4_addr: Option<String>,
    pub layer_split: Option<Vec<usize>>,
    pub hetero_policy: String,
    pub profile: Option<String>,
}

impl Default for ClusterStackConfig {
    fn default() -> Self {
        Self {
            mode: "none".to_owned(),
            world_size: 1,
            rank: 0,
            transport: "auto".to_owned(),
            bootstrap: "127.0.0.1:42100".to_owned(),
            wire_dtype: "bf16".to_owned(),
            usb4_socket: None,
            usb4_addr: None,
            layer_split: None,
            hetero_policy: "balanced".to_owned(),
            profile: None,
        }
    }
}

/// Per-model preset overrides (`[models.<id>]`), inheriting global defaults when omitted.
#[derive(Debug, Clone, Default, PartialEq, Eq, Serialize, Deserialize)]
#[serde(default, deny_unknown_fields)]
pub struct ModelPresetConfig {
    pub path: Option<PathBuf>,
    pub role: Option<String>,
    pub ctx: Option<usize>,
    pub max_batch: Option<usize>,
    pub kv_dtype: Option<String>,
    pub repack_soa: Option<bool>,
    pub recipe: Option<String>,
    pub ssd_offload: Option<SsdOffloadMode>,
    pub npu_mode: Option<NpuMode>,
    pub timeout_secs: Option<u64>,
    pub loras: Vec<String>,
}

/// Unified, hardware-tunable configuration spanning hub, runtime, engine, SSD, NPU, server,
/// admission, media, cluster, and per-model presets.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, Default)]
#[serde(default)]
pub struct DubuConfig {
    pub hub: HubStackConfig,
    pub runtime: RuntimeConfig,
    pub engine: EngineStackConfig,
    pub memory: MemoryTiersConfig,
    pub ssd: SsdOffloadConfig,
    pub npu: NpuOffloadConfig,
    pub server: ServerStackConfig,
    pub admission: AdmissionConfig,
    pub media: MediaStackConfig,
    pub cluster: ClusterStackConfig,
    pub recipes: BTreeMap<String, crate::core::profile::ExecutionRecipeOverride>,
    pub models: BTreeMap<String, ModelPresetConfig>,
}

impl DubuConfig {
    /// Compute hardware-aware defaults tailored to the detected GPU, NPU, physical UMA RAM tier,
    /// and host CPU core count.
    pub fn for_hardware(
        gpu: &DeviceProfile,
        npu: &NpuCapability,
        system_ram_bytes: u64,
        cpu_cores: usize,
    ) -> Self {
        let cores = cpu_cores.max(2);
        let high_tp = gpu.is_high_throughput_gpu() && gpu.supports_cmma;
        let safe_max_batch = gpu.safe_max_prefill_batch(system_ram_bytes, high_tp);

        let (
            ctx,
            tier_max_batch,
            max_concurrent_requests,
            max_loaded_models,
            ssd_dram_mb,
            ssd_io_threads,
        ) = if system_ram_bytes <= 24 * GIB {
            (4096, 64, 8, 1, 128u64, (cores / 2).clamp(2, 4))
        } else if system_ram_bytes < 64 * GIB {
            (
                8192,
                if high_tp { 512 } else { 128 },
                16,
                2,
                256u64,
                (cores / 2).clamp(2, 8),
            )
        } else if system_ram_bytes < 96 * GIB {
            (
                12288,
                if high_tp { 1024 } else { 192 },
                32,
                2,
                512u64,
                (cores / 2).clamp(4, 8),
            )
        } else if system_ram_bytes < 160 * GIB {
            (
                16384,
                if high_tp { 512 } else { 256 },
                64,
                4,
                1024u64,
                (cores / 2).clamp(4, 8),
            )
        } else {
            (
                32768,
                if high_tp { 2048 } else { 512 },
                64,
                6,
                2048u64,
                (cores / 2).clamp(4, 12),
            )
        };
        // Apple Silicon metal-native <= 32 GiB UMA hosts resolve max_batch per model at load
        // (`ComputePlan::prefill_batch_cap`: <= 6 GiB weights use 128, >= 16 GiB and the
        // conservative gap keep 32). Keep the hardware default at the small-model ceiling so
        // unmodified configurations pick up the larger batch for small models.
        let apple_small_model_tier = gpu.family == TargetFamily::AppleSilicon
            && gpu.backend_name.eq_ignore_ascii_case("metal-native")
            && system_ram_bytes <= 32 * GIB
            && !gpu.is_apple_m5_plus()
            && safe_max_batch <= 32;
        let max_batch = if apple_small_model_tier {
            APPLE_SMALL_MODEL_PREFILL_BATCH.max(safe_max_batch)
        } else {
            tier_max_batch.min(safe_max_batch).max(1)
        };

        let engine = EngineStackConfig {
            ctx,
            max_batch,
            kv_dtype: if gpu.prefer_q8_kv {
                "q8".to_owned()
            } else {
                "f16".to_owned()
            },
            repack_soa: true,
            recipe: "auto".to_owned(),
            reserve_ram_fraction: None,
            speculative: SpeculativeConfig::default(),
        };

        let ssd = SsdOffloadConfig {
            dram_cache_bytes: ssd_dram_mb * MIB,
            io_threads: ssd_io_threads,
            ..SsdOffloadConfig::default()
        };

        let npu_cfg = NpuOffloadConfig::for_hardware(gpu, npu, system_ram_bytes);

        let server = ServerStackConfig {
            max_concurrent_requests,
            max_loaded_models,
            ..ServerStackConfig::default()
        };

        Self {
            engine,
            ssd,
            npu: npu_cfg,
            server,
            ..Self::default()
        }
    }

    pub fn for_hardware_with_topology(
        gpu: &DeviceProfile,
        npu: &NpuCapability,
        topo: &MemoryTopology,
        cpu_cores: usize,
    ) -> Self {
        Self::for_hardware(gpu, npu, topo.total_reported_bytes, cpu_cores)
    }

    /// Resolve effective KV dtype string (`"auto"` resolves to `prefer_q8_kv`).
    pub fn resolved_kv_dtype_str(&self, prefer_q8_kv: bool) -> &str {
        if self.engine.kv_dtype.eq_ignore_ascii_case("auto") {
            if prefer_q8_kv { "q8" } else { "f16" }
        } else {
            self.engine.kv_dtype.as_str()
        }
    }

    /// Validate all bounds and invariants across every configuration section.
    pub fn validate(&self) -> Result<()> {
        if !(1..=65536).contains(&self.media.max_active_jobs) {
            return Err(CoreError::CacheError(
                "media.max_active_jobs must be in 1..=65536".into(),
            ));
        }
        match self.media.backend.to_ascii_lowercase().as_str() {
            "auto" | "native" | "comfyui" => {}
            other => {
                return Err(CoreError::CacheError(format!(
                    "media.backend '{other}' must be one of: auto, native, comfyui"
                )));
            }
        }
        if self.hub.repo.trim().is_empty() {
            return Err(CoreError::CacheError("hub.repo must not be empty".into()));
        }
        match self.runtime.backend.to_ascii_lowercase().as_str() {
            "auto" | "vulkan" | "vk" | "dx12" | "d3d12" | "metal" | "msl" | "metal-native"
            | "hip" | "rocm" | "cuda" | "ptx" | "wgpu" | "cpu" => {}
            other => {
                return Err(CoreError::CacheError(format!(
                    "runtime.backend '{other}' is not a valid backend preference"
                )));
            }
        }
        if self.engine.ctx < 64 {
            return Err(CoreError::CacheError(format!(
                "engine.ctx ({}) must be >= 64",
                self.engine.ctx
            )));
        }
        if self.engine.max_batch == 0 {
            return Err(CoreError::CacheError(
                "engine.max_batch must be >= 1".into(),
            ));
        }
        match self.engine.kv_dtype.to_ascii_lowercase().as_str() {
            "auto" | "f16" | "q8" | "q4" | "k4v3" | "k4v2" => {}
            other => {
                return Err(CoreError::CacheError(format!(
                    "engine.kv_dtype '{other}' must be auto, f16, q8, q4, k4v3, or k4v2"
                )));
            }
        }
        crate::core::profile::ExecutionRecipe::validate_config(&self.engine.recipe, &self.recipes)?;
        if let Some(frac) = self.engine.reserve_ram_fraction
            && (!frac.is_finite() || !(0.05..=0.50).contains(&frac))
        {
            return Err(CoreError::CacheError(format!(
                "engine.reserve_ram_fraction ({frac}) must be within 0.05..=0.50"
            )));
        }
        if !(1..=16).contains(&self.npu.draft_tokens) {
            return Err(CoreError::CacheError(format!(
                "npu.draft_tokens ({}) must be within 1..=16",
                self.npu.draft_tokens
            )));
        }
        if self.npu.prefill_min_batch < 16 {
            return Err(CoreError::CacheError(format!(
                "npu.prefill_min_batch ({}) must be >= 16",
                self.npu.prefill_min_batch
            )));
        }
        if !self.npu.min_speedup_ratio.is_finite()
            || !(1.0..=5.0).contains(&self.npu.min_speedup_ratio)
        {
            return Err(CoreError::CacheError(format!(
                "npu.min_speedup_ratio ({}) must be within 1.0..=5.0",
                self.npu.min_speedup_ratio
            )));
        }
        if !(1..=8).contains(&self.npu.max_concurrent_jobs) {
            return Err(CoreError::CacheError(format!(
                "npu.max_concurrent_jobs ({}) must be within 1..=8",
                self.npu.max_concurrent_jobs
            )));
        }
        if self.server.port == 0 {
            return Err(CoreError::CacheError("server.port must be >= 1".into()));
        }
        if self.server.max_concurrent_requests == 0 {
            return Err(CoreError::CacheError(
                "server.max_concurrent_requests must be >= 1".into(),
            ));
        }
        if self.server.max_loaded_models == 0 {
            return Err(CoreError::CacheError(
                "server.max_loaded_models must be >= 1".into(),
            ));
        }
        if self.server.request_timeout_secs == 0 {
            return Err(CoreError::CacheError(
                "server.request_timeout_secs must be >= 1".into(),
            ));
        }
        if !self.admission.max_junction_c.is_finite() || self.admission.max_junction_c <= 0.0 {
            return Err(CoreError::CacheError(
                "admission.max_junction_c must be positive".into(),
            ));
        }
        if self.cluster.world_size == 0 {
            return Err(CoreError::CacheError(
                "cluster.world_size must be >= 1".into(),
            ));
        }
        if self.cluster.rank >= self.cluster.world_size {
            return Err(CoreError::CacheError(format!(
                "cluster.rank ({}) must be < cluster.world_size ({})",
                self.cluster.rank, self.cluster.world_size
            )));
        }
        match self.cluster.mode.to_ascii_lowercase().as_str() {
            "none" | "single" | "local" | "tp" | "tensor" | "tensor-parallel"
            | "tensor_parallel" | "pp" | "pipeline" | "pipeline-parallel" | "pipeline_parallel"
            | "auto" => {}
            other => {
                return Err(CoreError::CacheError(format!(
                    "cluster.mode '{other}' must be none, tp, pp, or auto"
                )));
            }
        }
        match self.cluster.transport.to_ascii_lowercase().as_str() {
            "auto" | "hybrid" | "usb4" | "nd2" | "windows-nd2" | "usb4-nd2" | "networkdirect"
            | "usb4-ip" | "usb4net" | "thunderbolt" | "tb-ip" | "usb4-rdma" | "rdma" | "tcp"
            | "eth" | "ethernet" | "inproc" | "in-process" => {}
            other => {
                return Err(CoreError::CacheError(format!(
                    "cluster.transport '{other}' is not a valid transport"
                )));
            }
        }
        match self.cluster.wire_dtype.to_ascii_lowercase().as_str() {
            "f32" | "fp32" | "bf16" => {}
            other => {
                return Err(CoreError::CacheError(format!(
                    "cluster.wire_dtype '{other}' must be f32 or bf16"
                )));
            }
        }
        match self.cluster.hetero_policy.to_ascii_lowercase().as_str() {
            "balanced" | "auto" | "default" | "memory" | "mem" | "ram" | "bandwidth" | "bw"
            | "speed" => {}
            other => {
                return Err(CoreError::CacheError(format!(
                    "cluster.hetero_policy '{other}' must be balanced, memory, or bandwidth"
                )));
            }
        }
        if let Some(profile) = self.cluster.profile.as_deref() {
            const VALID_PROFILES: &[&str] = &[
                "20gb",
                "28gb",
                "42gb",
                "56gb",
                "84gb",
                "100gb",
                "180gb",
                "200gb-2node",
                "400gb-4node",
                "480gb",
            ];
            if !VALID_PROFILES.contains(&profile) {
                return Err(CoreError::CacheError(format!(
                    "cluster.profile '{profile}' must be one of {}",
                    VALID_PROFILES.join(", ")
                )));
            }
        }
        self.memory.validate()?;
        if self.server.tls_cert.is_some() != self.server.tls_key.is_some() {
            return Err(CoreError::CacheError(
                "server.tls_cert and server.tls_key must both be set or both omitted".into(),
            ));
        }
        Ok(())
    }

    /// Render a minimal, sparse starter `dubu.toml` emitting only core identity fields and
    /// sections that differ from defaults.
    pub fn to_commented_toml(&self) -> String {
        let mut out = String::new();
        out.push_str(
            "# Dubu configuration — sparse overrides layered over hardware auto-tuning.\n",
        );
        out.push_str(
            "# Override via env (DUBU_<SECTION>__<KEY>) or CLI (-s section.key=value).\n\n",
        );
        out.push_str("setup_version = 1\n");

        let hub_def = HubStackConfig::default();
        if self.hub != hub_def {
            out.push_str("\n[hub]\n");
            if self.hub.endpoint != hub_def.endpoint {
                out.push_str(&format!("endpoint = {:?}\n", self.hub.endpoint));
            }
            if self.hub.repo != hub_def.repo {
                out.push_str(&format!("repo = {:?}\n", self.hub.repo));
            }
            if self.hub.revision != hub_def.revision {
                out.push_str(&format!("revision = {:?}\n", self.hub.revision));
            }
        }

        out.push_str("\n[runtime]\n");
        out.push_str(&format!("backend = {:?}\n", self.runtime.backend));
        if let Some(m) = &self.runtime.default_model {
            out.push_str(&format!("default_model = {m:?}\n"));
        }
        if let Some(m) = &self.runtime.live_model {
            out.push_str(&format!("live_model = {m:?}\n"));
        }
        if !self.runtime.auto_deps {
            out.push_str("auto_deps = false\n");
        }

        let eng_def = EngineStackConfig::default();
        let eng_changed = self.engine.ctx != eng_def.ctx
            || self.engine.max_batch != eng_def.max_batch
            || self.engine.kv_dtype != eng_def.kv_dtype
            || self.engine.repack_soa != eng_def.repack_soa
            || self.engine.recipe != eng_def.recipe
            || self.engine.reserve_ram_fraction != eng_def.reserve_ram_fraction;
        if eng_changed {
            out.push_str("\n[engine]\n");
            if self.engine.ctx != eng_def.ctx {
                out.push_str(&format!("ctx = {}\n", self.engine.ctx));
            }
            if self.engine.max_batch != eng_def.max_batch {
                out.push_str(&format!("max_batch = {}\n", self.engine.max_batch));
            }
            if self.engine.kv_dtype != eng_def.kv_dtype {
                out.push_str(&format!("kv_dtype = {:?}\n", self.engine.kv_dtype));
            }
            if self.engine.repack_soa != eng_def.repack_soa {
                out.push_str(&format!("repack_soa = {}\n", self.engine.repack_soa));
            }
            if self.engine.recipe != eng_def.recipe {
                out.push_str(&format!("recipe = {:?}\n", self.engine.recipe));
            }
            if let Some(frac) = self.engine.reserve_ram_fraction {
                out.push_str(&format!("reserve_ram_fraction = {frac}\n"));
            }
        }
        if self.engine.speculative != SpeculativeConfig::default() {
            out.push_str("\n[engine.speculative]\n");
            out.push_str(&format!(
                "strategy = {:?}\n",
                self.engine.speculative.strategy.as_str()
            ));
            out.push_str(&format!("k = {}\n", self.engine.speculative.k));
            if let Some(b) = self.engine.speculative.expert_budget {
                out.push_str(&format!("expert_budget = {b}\n"));
            }
            if self.engine.speculative.adaptive_k {
                out.push_str("adaptive_k = true\n");
            }
            if self.engine.speculative.suffix_batcher {
                out.push_str("suffix_batcher = true\n");
            }
        }

        let mem_def = MemoryTiersConfig::default();
        if self.memory != mem_def {
            out.push_str("\n[memory]\n");
            if self.memory.auto_detect != mem_def.auto_detect {
                out.push_str(&format!("auto_detect = {}\n", self.memory.auto_detect));
            }
            if self.memory.policy != mem_def.policy {
                out.push_str(&format!("policy = {:?}\n", self.memory.policy.as_str()));
            }
            if let Some(ch) = &self.memory.channels {
                out.push_str(&format!("channels = {ch:?}\n"));
            }
            if let Some(cap) = self.memory.gpu_heap_cap_gb {
                out.push_str(&format!("gpu_heap_cap_gb = {cap}\n"));
            }
            if let Some(tf) = &self.memory.topology_file {
                out.push_str(&format!(
                    "topology_file = {:?}\n",
                    tf.to_string_lossy().replace('\\', "/")
                ));
            }
        }

        let ssd_def = SsdOffloadConfig::default();
        if self.ssd != ssd_def {
            out.push_str("\n[ssd]\n");
            if self.ssd.mode != ssd_def.mode {
                out.push_str(&format!("offload = {:?}\n", self.ssd.mode.as_str()));
            }
            if self.ssd.dram_cache_bytes != ssd_def.dram_cache_bytes {
                out.push_str(&format!("cache_mb = {}\n", self.ssd.dram_cache_bytes / MIB));
            }
            if self.ssd.io_threads != ssd_def.io_threads {
                out.push_str(&format!("io_threads = {}\n", self.ssd.io_threads));
            }
            if self.ssd.use_direct_io != ssd_def.use_direct_io {
                out.push_str(&format!("direct_io = {}\n", self.ssd.use_direct_io));
            }
            if let Some(dir) = &self.ssd.kv_spill_dir {
                out.push_str(&format!(
                    "kv_spill_dir = {:?}\n",
                    dir.to_string_lossy().replace('\\', "/")
                ));
            }
            if self.ssd.kv_spill_max_bytes != ssd_def.kv_spill_max_bytes {
                out.push_str(&format!(
                    "kv_spill_max_mb = {}\n",
                    self.ssd.kv_spill_max_bytes / MIB
                ));
            }
        }

        let npu_def = NpuOffloadConfig::default();
        if self.npu != npu_def {
            out.push_str("\n[npu]\n");
            if self.npu.mode != npu_def.mode {
                out.push_str(&format!("mode = {:?}\n", self.npu.mode.as_str()));
            }
            if let Some(v) = self.npu.preferred_vendor {
                out.push_str(&format!("preferred_vendor = {:?}\n", v.as_str()));
            }
            if let Some(dm) = &self.npu.draft_model {
                out.push_str(&format!(
                    "draft_model = {:?}\n",
                    dm.to_string_lossy().replace('\\', "/")
                ));
            }
            if let Some(du) = &self.npu.draft_url {
                out.push_str(&format!("draft_url = {du:?}\n"));
            }
            if self.npu.draft_tokens != npu_def.draft_tokens {
                out.push_str(&format!("draft_tokens = {}\n", self.npu.draft_tokens));
            }
            if self.npu.prefill_min_batch != npu_def.prefill_min_batch {
                out.push_str(&format!(
                    "prefill_min_batch = {}\n",
                    self.npu.prefill_min_batch
                ));
            }
            if self.npu.max_concurrent_jobs != npu_def.max_concurrent_jobs {
                out.push_str(&format!(
                    "max_concurrent_jobs = {}\n",
                    self.npu.max_concurrent_jobs
                ));
            }
            if self.npu.max_cache_bytes != npu_def.max_cache_bytes {
                out.push_str(&format!(
                    "max_cache_mb = {}\n",
                    self.npu.max_cache_bytes / MIB
                ));
            }
            if let Some(ram) = self.npu.max_npu_ram_bytes {
                out.push_str(&format!("max_ram_mb = {}\n", ram / MIB));
            }
        }

        let srv_def = ServerStackConfig::default();
        out.push_str("\n[server]\n");
        out.push_str(&format!("host = {:?}\n", self.server.host));
        out.push_str(&format!("port = {}\n", self.server.port));
        if self.server.max_concurrent_requests != srv_def.max_concurrent_requests {
            out.push_str(&format!(
                "max_concurrent_requests = {}\n",
                self.server.max_concurrent_requests
            ));
        }
        if self.server.max_loaded_models != srv_def.max_loaded_models {
            out.push_str(&format!(
                "max_loaded_models = {}\n",
                self.server.max_loaded_models
            ));
        }
        if self.server.request_timeout_secs != srv_def.request_timeout_secs {
            out.push_str(&format!(
                "request_timeout_secs = {}\n",
                self.server.request_timeout_secs
            ));
        }
        if self.server.reasoning != srv_def.reasoning {
            out.push_str(&format!("reasoning = {}\n", self.server.reasoning));
        }
        if !self.server.cors_origins.is_empty() {
            out.push_str(&format!("cors_origins = {:?}\n", self.server.cors_origins));
        }
        if let Some(p) = &self.server.api_key_file {
            out.push_str(&format!(
                "api_key_file = {:?}\n",
                p.to_string_lossy().replace('\\', "/")
            ));
        }
        if let Some(p) = &self.server.admin_key_file {
            out.push_str(&format!(
                "admin_key_file = {:?}\n",
                p.to_string_lossy().replace('\\', "/")
            ));
        }
        if let Some(c) = &self.server.tls_cert {
            out.push_str(&format!(
                "tls_cert = {:?}\n",
                c.to_string_lossy().replace('\\', "/")
            ));
        }
        if let Some(k) = &self.server.tls_key {
            out.push_str(&format!(
                "tls_key = {:?}\n",
                k.to_string_lossy().replace('\\', "/")
            ));
        }

        let adm_def = AdmissionConfig::default();
        if self.admission != adm_def {
            out.push_str("\n[admission]\n");
            out.push_str(&format!("enabled = {}\n", self.admission.enabled));
            if self.admission.os_reserve_gib != adm_def.os_reserve_gib {
                out.push_str(&format!(
                    "os_reserve_gib = {}\n",
                    self.admission.os_reserve_gib
                ));
            }
            if self.admission.max_junction_c != adm_def.max_junction_c {
                out.push_str(&format!(
                    "max_junction_c = {}\n",
                    self.admission.max_junction_c
                ));
            }
            if let Some(cf) = &self.admission.coordination_file {
                out.push_str(&format!(
                    "coordination_file = {:?}\n",
                    cf.to_string_lossy().replace('\\', "/")
                ));
            }
        }

        let media_def = MediaStackConfig::default();
        if self.media != media_def {
            out.push_str("\n[media]\n");
            out.push_str(&format!("enabled = {}\n", self.media.enabled));
            if self.media.backend != media_def.backend {
                out.push_str(&format!("backend = {:?}\n", self.media.backend));
            }
            if self.media.comfy_url != media_def.comfy_url {
                out.push_str(&format!("comfy_url = {:?}\n", self.media.comfy_url));
            }
            if !self.media.extra_comfy_urls.is_empty() {
                out.push_str(&format!(
                    "extra_comfy_urls = {:?}\n",
                    self.media.extra_comfy_urls
                ));
            }
            if self.media.state_dir != media_def.state_dir {
                out.push_str(&format!(
                    "state_dir = {:?}\n",
                    self.media.state_dir.to_string_lossy().replace('\\', "/")
                ));
            }
            if self.media.max_active_jobs != media_def.max_active_jobs {
                out.push_str(&format!(
                    "max_active_jobs = {}\n",
                    self.media.max_active_jobs
                ));
            }
        }

        let cluster_def = ClusterStackConfig::default();
        if self.cluster != cluster_def {
            out.push_str("\n[cluster]\n");
            if self.cluster.mode != cluster_def.mode {
                out.push_str(&format!("mode = {:?}\n", self.cluster.mode));
            }
            if self.cluster.world_size != cluster_def.world_size {
                out.push_str(&format!("world_size = {}\n", self.cluster.world_size));
            }
            if self.cluster.rank != cluster_def.rank {
                out.push_str(&format!("rank = {}\n", self.cluster.rank));
            }
            if self.cluster.transport != cluster_def.transport {
                out.push_str(&format!("transport = {:?}\n", self.cluster.transport));
            }
            if self.cluster.bootstrap != cluster_def.bootstrap {
                out.push_str(&format!("bootstrap = {:?}\n", self.cluster.bootstrap));
            }
            if self.cluster.wire_dtype != cluster_def.wire_dtype {
                out.push_str(&format!("wire_dtype = {:?}\n", self.cluster.wire_dtype));
            }
            if let Some(split) = &self.cluster.layer_split {
                out.push_str(&format!("layer_split = {split:?}\n"));
            }
            if let Some(prof) = &self.cluster.profile {
                out.push_str(&format!("profile = {prof:?}\n"));
            }
        }

        out.push_str(
            "\n# Omitted sections (engine, memory, ssd, npu, media, cluster, models) inherit hardware defaults.\n",
        );
        out.push_str(
            "# Run `dubu config show` to inspect resolved settings or `dubu config keys` for all options.\n",
        );
        out
    }
}
