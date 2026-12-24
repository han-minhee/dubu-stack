use std::collections::BTreeMap;
use std::path::PathBuf;

use serde::{Deserialize, Serialize};

use crate::core::dtype::{CoreError, Result};
use crate::core::memory::{MemoryTiersConfig, MemoryTopology};
use crate::core::npu::{NpuCapability, NpuOffloadConfig};
use crate::core::profile::DeviceProfile;
use crate::core::ssd::SsdOffloadConfig;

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

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(default)]
pub struct RuntimeConfig {
    pub backend: String,
    pub default_model: Option<String>,
    pub live_model: Option<String>,
}

impl Default for RuntimeConfig {
    fn default() -> Self {
        Self {
            backend: "auto".to_owned(),
            default_model: None,
            live_model: None,
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Default, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum DraftStrategyKind {
    #[default]
    Off,
    Ngram,
    Mtp,
    SelfDraft,
    Npu,
}

impl DraftStrategyKind {
    pub fn parse(s: &str) -> Result<Self> {
        match s.trim().to_ascii_lowercase().replace('-', "_").as_str() {
            "off" | "none" | "" => Ok(Self::Off),
            "ngram" => Ok(Self::Ngram),
            "mtp" => Ok(Self::Mtp),
            "self_draft" | "selfdraft" => Ok(Self::SelfDraft),
            "npu" => Ok(Self::Npu),
            other => Err(CoreError::CacheError(format!(
                "unsupported speculative strategy '{other}' (expected off, ngram, mtp, self_draft, or npu)"
            ))),
        }
    }

    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Off => "off",
            Self::Ngram => "ngram",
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
}

impl Default for SpeculativeConfig {
    fn default() -> Self {
        Self {
            strategy: DraftStrategyKind::Off,
            k: 0,
            expert_budget: None,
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
}

impl Default for ServerStackConfig {
    fn default() -> Self {
        Self {
            host: DEFAULT_SERVER_HOST.to_owned(),
            port: DEFAULT_SERVER_PORT,
            max_concurrent_requests: 4,
            max_loaded_models: 2,
            request_timeout_secs: 300,
            default_max_tokens: 256,
            max_body_bytes: 16 * (MIB as usize),
            api_key_file: None,
            admin_key_file: None,
            tls_cert: None,
            tls_key: None,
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

impl Default for MediaStackConfig {
    fn default() -> Self {
        Self {
            enabled: false,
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
#[serde(default)]
pub struct ModelPresetConfig {
    pub path: Option<PathBuf>,
    pub role: Option<String>,
    pub ctx: Option<usize>,
    pub max_batch: Option<usize>,
    pub kv_dtype: Option<String>,
    pub repack_soa: Option<bool>,
    pub ssd_mode: Option<String>,
    pub npu_mode: Option<String>,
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
            (4096, 64, 2, 1, 128u64, (cores / 2).clamp(2, 4))
        } else if system_ram_bytes < 64 * GIB {
            (
                8192,
                if high_tp { 512 } else { 128 },
                4,
                2,
                256u64,
                (cores / 2).clamp(2, 8),
            )
        } else if system_ram_bytes < 96 * GIB {
            (
                12288,
                if high_tp { 1024 } else { 192 },
                6,
                2,
                512u64,
                (cores / 2).clamp(4, 8),
            )
        } else if system_ram_bytes < 160 * GIB {
            (
                16384,
                if high_tp { 1536 } else { 256 },
                8,
                4,
                1024u64,
                (cores / 2).clamp(4, 8),
            )
        } else {
            (
                32768,
                if high_tp { 2048 } else { 512 },
                12,
                6,
                2048u64,
                (cores / 2).clamp(4, 12),
            )
        };
        let max_batch = tier_max_batch.min(safe_max_batch).max(1);

        let engine = EngineStackConfig {
            ctx,
            max_batch,
            kv_dtype: if gpu.prefer_q8_kv {
                "q8".to_owned()
            } else {
                "f16".to_owned()
            },
            repack_soa: true,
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
            "auto" | "hybrid" | "usb4" | "usb4-ip" | "usb4net" | "thunderbolt" | "tb-ip"
            | "usb4-rdma" | "rdma" | "tcp" | "eth" | "ethernet" | "inproc" | "in-process" => {}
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

    /// Render a clean, commented starter `dubu.toml` preserving sparse-override ergonomics.
    pub fn to_commented_toml(&self) -> String {
        let default_model = self
            .runtime
            .default_model
            .as_deref()
            .unwrap_or("qwen3-0.6b");
        let api_key_line = match &self.server.api_key_file {
            Some(p) => format!(
                "api_key_file = {:?}",
                p.to_string_lossy().replace('\\', "/")
            ),
            None => "# api_key_file = \"/run/secrets/api_key\"".to_owned(),
        };
        let admin_key_line = match &self.server.admin_key_file {
            Some(p) => format!(
                "admin_key_file = {:?}",
                p.to_string_lossy().replace('\\', "/")
            ),
            None => "# admin_key_file = \"/run/secrets/admin_key\"".to_owned(),
        };
        let tls_lines = match (&self.server.tls_cert, &self.server.tls_key) {
            (Some(c), Some(k)) => format!(
                "tls_cert = {:?}\ntls_key = {:?}",
                c.to_string_lossy().replace('\\', "/"),
                k.to_string_lossy().replace('\\', "/"),
            ),
            _ => "# tls_cert = \"/run/secrets/tls.crt\"\n# tls_key = \"/run/secrets/tls.key\""
                .to_owned(),
        };
        let profile_line = match &self.cluster.profile {
            Some(prof) => format!("profile = {prof:?}"),
            None => "# profile = \"28gb\"".to_owned(),
        };
        format!(
            r#"# Dubu configuration — sparse overrides layered on top of hardware auto-tuning.
# Omit any key to inherit detected UMA/NPU/memory defaults.
# Override via env (`DUBU_<SECTION>__<KEY>`) or CLI (`-s section.key=value`).

[hub]
repo = {repo:?}
revision = {revision:?}

[runtime]
backend = {backend:?}
default_model = {default_model:?}

[engine]
ctx = {ctx}
# max_batch = {max_batch}
kv_dtype = {kv_dtype:?}

[engine.speculative]
strategy = {spec_strategy:?}
k = {spec_k}

[memory]
auto_detect = {mem_auto_detect}
policy = {mem_policy:?}
# channels = "8G+48G@5600"
# gpu_heap_cap_gb = 24.0
# topology_file = "/etc/dubu/topology.toml"
# [[memory.tiers]]
# id = "nvme-ssd"
# kind = "nvme-ssd"
# path = "/var/cache/dubu/spill"
# capacity_gib = 32.0
# daily_tbw_budget_gb = 300.0
# [[memory.tiers]]
# id = "cold-hdd"
# kind = "hdd"
# path = "/mnt/hdd/dubu-cold"
# capacity_gib = 256.0

[ssd]
offload = {ssd_offload:?}

[npu]
mode = {npu_mode:?}

[server]
host = {host:?}
port = {port}
# max_concurrent_requests = {max_conc}
# max_loaded_models = {max_loaded}
{api_key_line}
{admin_key_line}
{tls_lines}

[admission]
enabled = {adm_enabled}
os_reserve_gib = {os_reserve}
max_junction_c = {max_junc}

[media]
enabled = {media_enabled}
state_dir = {media_state:?}
comfy_url = {comfy_url:?}
extra_comfy_urls = {extra_comfy_urls:?}
max_active_jobs = {max_active_jobs}

[cluster]
mode = {cluster_mode:?}
world_size = {world_size}
rank = {rank}
transport = {transport:?}
bootstrap = {bootstrap:?}
{profile_line}
"#,
            repo = self.hub.repo,
            revision = self.hub.revision,
            backend = self.runtime.backend,
            default_model = default_model,
            ctx = self.engine.ctx,
            max_batch = self.engine.max_batch,
            kv_dtype = self.engine.kv_dtype,
            spec_strategy = self.engine.speculative.strategy.as_str(),
            spec_k = self.engine.speculative.k,
            mem_auto_detect = self.memory.auto_detect,
            mem_policy = self.memory.policy.as_str(),
            ssd_offload = self.ssd.mode.as_str(),
            npu_mode = self.npu.mode.as_str(),
            host = self.server.host,
            port = self.server.port,
            max_conc = self.server.max_concurrent_requests,
            max_loaded = self.server.max_loaded_models,
            api_key_line = api_key_line,
            admin_key_line = admin_key_line,
            tls_lines = tls_lines,
            adm_enabled = self.admission.enabled,
            os_reserve = self.admission.os_reserve_gib,
            max_junc = self.admission.max_junction_c,
            media_enabled = self.media.enabled,
            media_state = self.media.state_dir.to_string_lossy(),
            comfy_url = self.media.comfy_url,
            extra_comfy_urls = self.media.extra_comfy_urls,
            max_active_jobs = self.media.max_active_jobs,
            cluster_mode = self.cluster.mode,
            world_size = self.cluster.world_size,
            rank = self.cluster.rank,
            transport = self.cluster.transport,
            bootstrap = self.cluster.bootstrap,
            profile_line = profile_line,
        )
    }
}
