use std::path::PathBuf;

use super::schema::{ConfigKeyDoc, ConfigProvenance, ConfigSource, DraftStrategyKind, DubuConfig};
use crate::core::dtype::{CoreError, Result};
use crate::core::memory::MemoryTierPolicy;
use crate::core::npu::{NpuMode, NpuPowerProfile, NpuVendor};
use crate::core::ssd::SsdOffloadMode;

const MIB: u64 = 1024 * 1024;

macro_rules! cfg_keys {
    ($(($key:literal, $env:literal, $kind:literal, $desc:literal)),* $(,)?) => {
        &[$(ConfigKeyDoc { key: $key, env: $env, kind: $kind, description: $desc }),*]
    };
}

pub const CONFIG_KEYS: &[ConfigKeyDoc] = cfg_keys![
    (
        "hub.endpoint",
        "DUBU_HUB__ENDPOINT",
        "url",
        "Hugging Face Hub endpoint URL"
    ),
    (
        "hub.repo",
        "DUBU_HUB__REPO",
        "string",
        "Catalog repository slug (owner/repo)"
    ),
    (
        "hub.revision",
        "DUBU_HUB__REVISION",
        "string",
        "Catalog branch, tag, or commit SHA"
    ),
    (
        "runtime.backend",
        "DUBU_RUNTIME__BACKEND",
        "enum",
        "Compute backend: auto, hip, metal-native, wgpu, vulkan, dx12, cuda, cpu"
    ),
    (
        "runtime.default_model",
        "DUBU_RUNTIME__DEFAULT_MODEL",
        "string",
        "Default model ID or path"
    ),
    (
        "runtime.live_model",
        "DUBU_RUNTIME__LIVE_MODEL",
        "string",
        "Preferred live-role model for /v1/realtime"
    ),
    (
        "runtime.auto_deps",
        "DUBU_RUNTIME__AUTO_DEPS",
        "bool",
        "Automatically raise host soft limits and install verified runtime dependencies"
    ),
    (
        "engine.ctx",
        "DUBU_ENGINE__CTX",
        "usize",
        "Default context window capacity (>= 64)"
    ),
    (
        "engine.max_batch",
        "DUBU_ENGINE__MAX_BATCH",
        "usize",
        "Default prefill scratch token capacity (>= 1; decoupled from server.max_concurrent_requests)"
    ),
    (
        "engine.kv_dtype",
        "DUBU_ENGINE__KV_DTYPE",
        "enum",
        "KV cache dtype: auto, f16, q8, q4, k4v3, k4v2"
    ),
    (
        "engine.repack_soa",
        "DUBU_ENGINE__REPACK_SOA",
        "bool",
        "Enable UMA SoA weight repacking"
    ),
    (
        "engine.recipe",
        "DUBU_ENGINE__RECIPE",
        "string",
        "Execution recipe: auto, universal, built-in name, or custom [recipes.<name>]"
    ),
    (
        "engine.reserve_ram_fraction",
        "DUBU_ENGINE__RESERVE_RAM_FRACTION",
        "f64",
        "OS RAM reserve fraction (0.05..=0.50)"
    ),
    (
        "engine.speculative.strategy",
        "DUBU_ENGINE__SPECULATIVE__STRATEGY",
        "enum",
        "Speculative decoding: off, ngram, suffix, mtp, self_draft, npu"
    ),
    (
        "engine.speculative.k",
        "DUBU_ENGINE__SPECULATIVE__K",
        "usize",
        "Draft tokens per speculative step"
    ),
    (
        "engine.speculative.expert_budget",
        "DUBU_ENGINE__SPECULATIVE__EXPERT_BUDGET",
        "usize",
        "MoE active expert union cap during verification"
    ),
    (
        "engine.speculative.adaptive_k",
        "DUBU_ENGINE__SPECULATIVE__ADAPTIVE_K",
        "bool",
        "Enable acceptance-EMA adaptive ngram draft horizon"
    ),
    (
        "engine.speculative.suffix_batcher",
        "DUBU_ENGINE__SPECULATIVE__SUFFIX_BATCHER",
        "bool",
        "Enable batcher suffix-speculation validation path"
    ),
    (
        "memory.auto_detect",
        "DUBU_MEMORY__AUTO_DETECT",
        "bool",
        "Auto-detect host GPU/RAM/SSD memory tiers"
    ),
    (
        "memory.policy",
        "DUBU_MEMORY__POLICY",
        "enum",
        "Tier placement policy: auto, waterfall, fast-zone-first, volatile-only"
    ),
    (
        "memory.channels",
        "DUBU_MEMORY__CHANNELS",
        "string",
        "Optional channel topology override (e.g. 8G+48G@5600)"
    ),
    (
        "memory.gpu_heap_cap_gb",
        "DUBU_MEMORY__GPU_HEAP_CAP_GB",
        "f64",
        "Optional GPU heap cap in GiB before host-RAM spilling"
    ),
    (
        "memory.topology_file",
        "DUBU_MEMORY__TOPOLOGY_FILE",
        "path",
        "Optional RFC Section D.9 topology TOML file overriding host discovery"
    ),
    (
        "ssd.offload",
        "DUBU_SSD__OFFLOAD",
        "enum",
        "Lookup-table SSD streaming: auto (offload over RAM headroom), always (always stream from SSD), off (keep in RAM/GPU)"
    ),
    (
        "ssd.cache_mb",
        "DUBU_SSD__CACHE_MB",
        "u64",
        "DRAM hot-row cache budget in MiB"
    ),
    (
        "ssd.io_threads",
        "DUBU_SSD__IO_THREADS",
        "usize",
        "Parallel SSD read/prefetch threads (1..=16)"
    ),
    (
        "ssd.direct_io",
        "DUBU_SSD__DIRECT_IO",
        "bool",
        "Use O_DIRECT on Linux when supported"
    ),
    (
        "ssd.kv_spill_dir",
        "DUBU_SSD__KV_SPILL_DIR",
        "path",
        "Directory for cold paged KV spill blocks"
    ),
    (
        "ssd.kv_spill_max_mb",
        "DUBU_SSD__KV_SPILL_MAX_MB",
        "u64",
        "Max KV spill capacity in MiB"
    ),
    (
        "npu.mode",
        "DUBU_NPU__MODE",
        "enum",
        "NPU offload mode: auto, off, draft, prefill, hybrid, eco"
    ),
    (
        "npu.preferred_vendor",
        "DUBU_NPU__PREFERRED_VENDOR",
        "enum",
        "Preferred NPU vendor: auto, qualcomm, amd, intel, apple"
    ),
    (
        "npu.draft_model",
        "DUBU_NPU__DRAFT_MODEL",
        "path",
        "Draft GGUF/shard model path for NPU"
    ),
    (
        "npu.draft_url",
        "DUBU_NPU__DRAFT_URL",
        "url",
        "External OpenAI-compatible NPU draft server URL"
    ),
    (
        "npu.draft_tokens",
        "DUBU_NPU__DRAFT_TOKENS",
        "usize",
        "NPU speculative draft tokens (1..=16)"
    ),
    (
        "npu.async_draft",
        "DUBU_NPU__ASYNC_DRAFT",
        "bool",
        "Enable background lookahead NPU drafting"
    ),
    (
        "npu.parallel_split",
        "DUBU_NPU__PARALLEL_SPLIT",
        "bool",
        "Enable concurrent GPU||NPU branch split"
    ),
    (
        "npu.prefill_min_batch",
        "DUBU_NPU__PREFILL_MIN_BATCH",
        "usize",
        "Minimum batch size for NPU prefill (>= 16)"
    ),
    (
        "npu.min_speedup_ratio",
        "DUBU_NPU__MIN_SPEEDUP_RATIO",
        "f64",
        "Minimum NPU/GPU speedup ratio (1.0..=5.0)"
    ),
    (
        "npu.max_consecutive_fallbacks",
        "DUBU_NPU__MAX_CONSECUTIVE_FALLBACKS",
        "u32",
        "Circuit-breaker fallback limit (0 = disabled)"
    ),
    (
        "npu.max_concurrent_jobs",
        "DUBU_NPU__MAX_CONCURRENT_JOBS",
        "usize",
        "Concurrent NPU compile/dispatch jobs (1..=8)"
    ),
    (
        "npu.power_profile",
        "DUBU_NPU__POWER_PROFILE",
        "enum",
        "NPU power-performance Pareto profile (max-perf, balanced, max-efficiency, eco)"
    ),
    (
        "npu.power_budget_watts",
        "DUBU_NPU__POWER_BUDGET_WATTS",
        "f64|none",
        "Optional package/accelerator power cap in Watts"
    ),
    (
        "npu.prewarm_budget_ms",
        "DUBU_NPU__PREWARM_BUDGET_MS",
        "u64",
        "Bounded load-time NPU FP16 weight prewarm budget in ms (0 = off)"
    ),
    (
        "npu.max_cache_mb",
        "DUBU_NPU__MAX_CACHE_MB",
        "u64",
        "Max persistent NPU artifact cache in MiB"
    ),
    (
        "npu.max_ram_mb",
        "DUBU_NPU__MAX_RAM_MB",
        "u64",
        "Max host RAM for NPU FP16 weights in MiB"
    ),
    (
        "npu.wddm_overflow_layers",
        "DUBU_NPU__WDDM_OVERFLOW_LAYERS",
        "usize",
        "Tail WDDM-overflow layers allowed on NPU"
    ),
    (
        "npu.cache_dir",
        "DUBU_NPU__CACHE_DIR",
        "path",
        "Directory for compiled NPU artifacts"
    ),
    (
        "npu.wait_compile",
        "DUBU_NPU__WAIT_COMPILE",
        "bool",
        "Block startup until NPU compile finishes"
    ),
    (
        "server.host",
        "DUBU_SERVER__HOST",
        "string",
        "HTTP bind host"
    ),
    ("server.port", "DUBU_SERVER__PORT", "u16", "HTTP bind port"),
    (
        "server.max_concurrent_requests",
        "DUBU_SERVER__MAX_CONCURRENT_REQUESTS",
        "usize",
        "Max concurrent HTTP inference requests (decoupled from engine.max_batch prefill chunks)"
    ),
    (
        "server.max_loaded_models",
        "DUBU_SERVER__MAX_LOADED_MODELS",
        "usize",
        "Max resident catalog models before LRU eviction"
    ),
    (
        "server.request_timeout_secs",
        "DUBU_SERVER__REQUEST_TIMEOUT_SECS",
        "u64",
        "Per-request HTTP timeout in seconds"
    ),
    (
        "server.default_max_tokens",
        "DUBU_SERVER__DEFAULT_MAX_TOKENS",
        "usize",
        "Default max output tokens"
    ),
    (
        "server.max_body_bytes",
        "DUBU_SERVER__MAX_BODY_BYTES",
        "usize",
        "Max HTTP request body bytes"
    ),
    (
        "server.api_key_file",
        "DUBU_SERVER__API_KEY_FILE",
        "path",
        "Path to Bearer API key file for /v1/*"
    ),
    (
        "server.admin_key_file",
        "DUBU_SERVER__ADMIN_KEY_FILE",
        "path",
        "Path to admin Bearer key file for /admin/v1/*"
    ),
    (
        "server.tls_cert",
        "DUBU_SERVER__TLS_CERT",
        "path",
        "Path to TLS certificate PEM"
    ),
    (
        "server.tls_key",
        "DUBU_SERVER__TLS_KEY",
        "path",
        "Path to TLS private key PEM"
    ),
    (
        "server.reasoning",
        "DUBU_SERVER__REASONING",
        "bool",
        "Enable chat reasoning output by default (opt-in)"
    ),
    (
        "server.cors_origins",
        "DUBU_SERVER__CORS_ORIGINS",
        "list",
        "Comma-separated allowed CORS origins (empty allows loopback dev origins)"
    ),
    (
        "admission.enabled",
        "DUBU_ADMISSION__ENABLED",
        "bool",
        "Enable UMA memory & thermal admission gate"
    ),
    (
        "admission.os_reserve_gib",
        "DUBU_ADMISSION__OS_RESERVE_GIB",
        "u64",
        "Reserved OS RAM headroom in GiB"
    ),
    (
        "admission.max_junction_c",
        "DUBU_ADMISSION__MAX_JUNCTION_C",
        "f32",
        "GPU thermal throttling ceiling (Celsius)"
    ),
    (
        "admission.coordination_file",
        "DUBU_ADMISSION__COORDINATION_FILE",
        "path",
        "Node-local coordination JSON path"
    ),
    (
        "media.enabled",
        "DUBU_MEDIA__ENABLED",
        "bool",
        "Enable embedded ComfyUI/audio media routes"
    ),
    (
        "media.backend",
        "DUBU_MEDIA__BACKEND",
        "string",
        "Media backend routing policy: auto, native, or comfyui"
    ),
    (
        "media.extra_comfy_urls",
        "DUBU_MEDIA__EXTRA_COMFY_URLS",
        "list",
        "Additional ComfyUI workers"
    ),
    (
        "media.max_active_jobs",
        "DUBU_MEDIA__MAX_ACTIVE_JOBS",
        "usize",
        "Maximum queued and running media jobs"
    ),
    (
        "media.comfy_url",
        "DUBU_MEDIA__COMFY_URL",
        "url",
        "ComfyUI HTTP base URL"
    ),
    (
        "media.state_dir",
        "DUBU_MEDIA__STATE_DIR",
        "path",
        "Media job ledger state directory"
    ),
    (
        "media.model_root",
        "DUBU_MEDIA__MODEL_ROOT",
        "path",
        "Staged ComfyUI model root directory"
    ),
    (
        "media.lock_path",
        "DUBU_MEDIA__LOCK_PATH",
        "path",
        "Media catalog manifest path"
    ),
    (
        "media.workflows_dir",
        "DUBU_MEDIA__WORKFLOWS_DIR",
        "path",
        "ComfyUI workflows directory"
    ),
    (
        "media.tts_url",
        "DUBU_MEDIA__TTS_URL",
        "url",
        "Optional external OpenAI-compatible TTS URL"
    ),
    (
        "media.stt_url",
        "DUBU_MEDIA__STT_URL",
        "url",
        "Optional external OpenAI-compatible STT URL"
    ),
    (
        "media.disabled_models",
        "DUBU_MEDIA__DISABLED_MODELS",
        "csv",
        "Comma-separated media model IDs to disable"
    ),
    (
        "media.render_device",
        "DUBU_MEDIA__RENDER_DEVICE",
        "path",
        "DRI render device path"
    ),
    (
        "media.upstream_url",
        "DUBU_MEDIA__UPSTREAM_URL",
        "url",
        "Optional remote media gateway origin to proxy"
    ),
    (
        "media.upstream_key_file",
        "DUBU_MEDIA__UPSTREAM_KEY_FILE",
        "path",
        "Bearer token file for remote media gateway"
    ),
    (
        "cluster.mode",
        "DUBU_CLUSTER__MODE",
        "enum",
        "Distributed mode: none, tp, pp, auto"
    ),
    (
        "cluster.world_size",
        "DUBU_CLUSTER__WORLD_SIZE",
        "usize",
        "Total distributed ranks"
    ),
    (
        "cluster.rank",
        "DUBU_CLUSTER__RANK",
        "usize",
        "This node's rank (0..world_size)"
    ),
    (
        "cluster.transport",
        "DUBU_CLUSTER__TRANSPORT",
        "enum",
        "Transport: auto, usb4, usb4-ip, usb4-rdma, tcp"
    ),
    (
        "cluster.bootstrap",
        "DUBU_CLUSTER__BOOTSTRAP",
        "addr",
        "Bootstrap coordinator <host>:<port>"
    ),
    (
        "cluster.wire_dtype",
        "DUBU_CLUSTER__WIRE_DTYPE",
        "enum",
        "Collective wire dtype: bf16 or f32"
    ),
    (
        "cluster.usb4_socket",
        "DUBU_CLUSTER__USB4_SOCKET",
        "path",
        "usb4-rdma Unix socket path"
    ),
    (
        "cluster.usb4_addr",
        "DUBU_CLUSTER__USB4_ADDR",
        "ip",
        "Explicit local USB4/Thunderbolt IPv4"
    ),
    (
        "cluster.layer_split",
        "DUBU_CLUSTER__LAYER_SPLIT",
        "csv",
        "Comma-separated pipeline layer counts or auto"
    ),
    (
        "cluster.hetero_policy",
        "DUBU_CLUSTER__HETERO_POLICY",
        "enum",
        "Heterogeneous policy: balanced, memory, bandwidth"
    ),
    (
        "cluster.profile",
        "DUBU_CLUSTER__PROFILE",
        "string",
        "Catalog size profile: 20gb, 28gb, 42gb, 56gb, 84gb, 100gb, 180gb, 200gb-2node, 400gb-4node, 480gb"
    ),
];

fn parse_bool(key: &str, v: &str) -> Result<bool> {
    match v.trim().to_ascii_lowercase().as_str() {
        "1" | "true" | "yes" | "on" => Ok(true),
        "0" | "false" | "no" | "off" => Ok(false),
        other => Err(CoreError::CacheError(format!(
            "invalid boolean for {key}: '{other}' (expected true/false/1/0)"
        ))),
    }
}

fn parse_num<T: std::str::FromStr>(key: &str, v: &str) -> Result<T>
where
    T::Err: std::fmt::Display,
{
    v.trim()
        .parse::<T>()
        .map_err(|e| CoreError::CacheError(format!("invalid value '{v}' for {key}: {e}")))
}

fn opt_string(v: &str) -> Option<String> {
    let t = v.trim();
    if t.is_empty() || t.eq_ignore_ascii_case("none") {
        None
    } else {
        Some(t.to_owned())
    }
}

fn opt_path(v: &str) -> Option<PathBuf> {
    opt_string(v).map(PathBuf::from)
}

impl DubuConfig {
    pub fn schema_keys() -> &'static [ConfigKeyDoc] {
        CONFIG_KEYS
    }

    pub fn apply_set(&mut self, expr: &str, prov: Option<&mut ConfigProvenance>) -> Result<()> {
        let (raw_key, raw_val) = expr.split_once('=').ok_or_else(|| {
            CoreError::CacheError(format!(
                "invalid --set expression '{expr}' (expected section.key=value)"
            ))
        })?;
        let key = raw_key.trim();
        let val = raw_val.trim();
        self.apply_set_inner(key, val)?;
        if let Some(p) = prov {
            p.record(key, ConfigSource::Cli);
        }
        Ok(())
    }

    pub fn apply_set_inner(&mut self, key: &str, val: &str) -> Result<()> {
        match key {
            "hub.endpoint" => self.hub.endpoint = val.to_owned(),
            "hub.repo" => self.hub.repo = val.to_owned(),
            "hub.revision" => self.hub.revision = val.to_owned(),
            "runtime.backend" => self.runtime.backend = val.to_owned(),
            "runtime.default_model" => self.runtime.default_model = opt_string(val),
            "runtime.live_model" => self.runtime.live_model = opt_string(val),
            "runtime.auto_deps" => self.runtime.auto_deps = parse_bool(key, val)?,
            "engine.ctx" => self.engine.ctx = parse_num(key, val)?,
            "engine.max_batch" => self.engine.max_batch = parse_num(key, val)?,
            "engine.kv_dtype" => self.engine.kv_dtype = val.to_ascii_lowercase(),
            "engine.repack_soa" => self.engine.repack_soa = parse_bool(key, val)?,
            "engine.recipe" => self.engine.recipe = val.trim().to_ascii_lowercase(),
            "engine.reserve_ram_fraction" => {
                self.engine.reserve_ram_fraction =
                    if val.eq_ignore_ascii_case("auto") || val.eq_ignore_ascii_case("none") {
                        None
                    } else {
                        Some(parse_num(key, val)?)
                    };
            }
            "engine.speculative.strategy" => {
                self.engine.speculative.strategy = DraftStrategyKind::parse(val)?;
            }
            "engine.speculative.k" => self.engine.speculative.k = parse_num(key, val)?,
            "engine.speculative.expert_budget" => {
                self.engine.speculative.expert_budget = if val.eq_ignore_ascii_case("none") {
                    None
                } else {
                    Some(parse_num(key, val)?)
                };
            }
            "engine.speculative.adaptive_k" => {
                self.engine.speculative.adaptive_k = parse_bool(key, val)?;
            }
            "engine.speculative.suffix_batcher" => {
                self.engine.speculative.suffix_batcher = parse_bool(key, val)?;
            }
            "memory.auto_detect" => self.memory.auto_detect = parse_bool(key, val)?,
            "memory.policy" => self.memory.policy = MemoryTierPolicy::parse(val)?,
            "memory.channels" => self.memory.channels = opt_string(val),
            "memory.gpu_heap_cap_gb" => {
                self.memory.gpu_heap_cap_gb =
                    if val.eq_ignore_ascii_case("auto") || val.eq_ignore_ascii_case("none") {
                        None
                    } else {
                        Some(parse_num(key, val)?)
                    };
            }
            "memory.topology_file" => self.memory.topology_file = opt_path(val),
            "ssd.offload" => self.ssd.mode = SsdOffloadMode::parse(val)?,
            "ssd.cache_mb" => {
                self.ssd.dram_cache_bytes = parse_num::<u64>(key, val)?.saturating_mul(MIB);
            }
            "ssd.io_threads" => self.ssd.io_threads = parse_num::<usize>(key, val)?.clamp(1, 16),
            "ssd.direct_io" => self.ssd.use_direct_io = parse_bool(key, val)?,
            "ssd.kv_spill_dir" => self.ssd.kv_spill_dir = opt_path(val),
            "ssd.kv_spill_max_mb" => {
                self.ssd.kv_spill_max_bytes = parse_num::<u64>(key, val)?.saturating_mul(MIB);
            }
            "npu.mode" => self.npu.mode = NpuMode::parse(val)?,
            "npu.preferred_vendor" => self.npu.preferred_vendor = NpuVendor::parse(val)?,
            "npu.draft_model" => self.npu.draft_model = opt_path(val),
            "npu.draft_url" => self.npu.draft_url = opt_string(val),
            "npu.draft_tokens" => self.npu.draft_tokens = parse_num(key, val)?,
            "npu.async_draft" => self.npu.async_draft = parse_bool(key, val)?,
            "npu.parallel_split" => self.npu.parallel_split = parse_bool(key, val)?,
            "npu.prefill_min_batch" => self.npu.prefill_min_batch = parse_num(key, val)?,
            "npu.min_speedup_ratio" => self.npu.min_speedup_ratio = parse_num(key, val)?,
            "npu.max_consecutive_fallbacks" => {
                self.npu.max_consecutive_fallbacks = parse_num(key, val)?;
            }
            "npu.max_concurrent_jobs" => self.npu.max_concurrent_jobs = parse_num(key, val)?,
            "npu.max_cache_mb" => {
                self.npu.max_cache_bytes = parse_num::<u64>(key, val)?.saturating_mul(MIB);
            }
            "npu.max_ram_mb" => {
                self.npu.max_npu_ram_bytes = Some(parse_num::<u64>(key, val)?.saturating_mul(MIB));
            }
            "npu.wddm_overflow_layers" => {
                self.npu.wddm_overflow_layers = if val.eq_ignore_ascii_case("none") {
                    None
                } else {
                    Some(parse_num(key, val)?)
                };
            }
            "npu.cache_dir" => self.npu.cache_dir = opt_path(val),
            "npu.wait_compile" => self.npu.wait_compile = parse_bool(key, val)?,
            "npu.power_profile" => self.npu.power_profile = NpuPowerProfile::parse(val)?,
            "npu.power_budget_watts" => {
                self.npu.power_budget_watts = if val.eq_ignore_ascii_case("none") {
                    None
                } else {
                    Some(parse_num(key, val)?)
                };
            }
            "npu.prewarm_budget_ms" => self.npu.prewarm_budget_ms = parse_num(key, val)?,
            "server.host" => self.server.host = val.to_owned(),
            "server.port" => self.server.port = parse_num(key, val)?,
            "server.max_concurrent_requests" => {
                self.server.max_concurrent_requests = parse_num(key, val)?;
            }
            "server.max_loaded_models" => self.server.max_loaded_models = parse_num(key, val)?,
            "server.request_timeout_secs" => {
                self.server.request_timeout_secs = parse_num(key, val)?;
            }
            "server.default_max_tokens" => self.server.default_max_tokens = parse_num(key, val)?,
            "server.max_body_bytes" => self.server.max_body_bytes = parse_num(key, val)?,
            "server.api_key_file" => self.server.api_key_file = opt_path(val),
            "server.admin_key_file" => self.server.admin_key_file = opt_path(val),
            "server.tls_cert" => self.server.tls_cert = opt_path(val),
            "server.tls_key" => self.server.tls_key = opt_path(val),
            "server.reasoning" => self.server.reasoning = parse_bool(key, val)?,
            "server.cors_origins" => {
                self.server.cors_origins = val
                    .split(',')
                    .map(str::trim)
                    .filter(|s| !s.is_empty())
                    .map(str::to_owned)
                    .collect();
            }
            "admission.enabled" => self.admission.enabled = parse_bool(key, val)?,
            "admission.os_reserve_gib" => self.admission.os_reserve_gib = parse_num(key, val)?,
            "admission.max_junction_c" => self.admission.max_junction_c = parse_num(key, val)?,
            "admission.coordination_file" => self.admission.coordination_file = opt_path(val),
            "media.enabled" => self.media.enabled = parse_bool(key, val)?,
            "media.backend" => self.media.backend = val.trim().to_ascii_lowercase(),
            "media.extra_comfy_urls" => {
                self.media.extra_comfy_urls = val
                    .split(',')
                    .map(str::trim)
                    .filter(|v| !v.is_empty())
                    .map(str::to_owned)
                    .collect()
            }
            "media.max_active_jobs" => self.media.max_active_jobs = parse_num(key, val)?,
            "media.comfy_url" => self.media.comfy_url = val.to_owned(),
            "media.state_dir" => self.media.state_dir = PathBuf::from(val),
            "media.model_root" => self.media.model_root = opt_path(val),
            "media.lock_path" => self.media.lock_path = PathBuf::from(val),
            "media.workflows_dir" => self.media.workflows_dir = PathBuf::from(val),
            "media.tts_url" => self.media.tts_url = opt_string(val),
            "media.stt_url" => self.media.stt_url = opt_string(val),
            "media.disabled_models" => {
                self.media.disabled_models = val
                    .split(',')
                    .map(str::trim)
                    .filter(|s| !s.is_empty())
                    .map(str::to_owned)
                    .collect();
            }
            "media.render_device" => self.media.render_device = val.to_owned(),
            "media.upstream_url" => self.media.upstream_url = opt_string(val),
            "media.upstream_key_file" => self.media.upstream_key_file = opt_path(val),
            "cluster.mode" => self.cluster.mode = val.to_ascii_lowercase(),
            "cluster.world_size" => self.cluster.world_size = parse_num(key, val)?,
            "cluster.rank" => self.cluster.rank = parse_num(key, val)?,
            "cluster.transport" => self.cluster.transport = val.to_ascii_lowercase(),
            "cluster.bootstrap" => self.cluster.bootstrap = val.to_owned(),
            "cluster.wire_dtype" => self.cluster.wire_dtype = val.to_ascii_lowercase(),
            "cluster.usb4_socket" => self.cluster.usb4_socket = opt_string(val),
            "cluster.usb4_addr" => self.cluster.usb4_addr = opt_string(val),
            "cluster.layer_split" => {
                self.cluster.layer_split = if val.is_empty() || val.eq_ignore_ascii_case("auto") {
                    None
                } else {
                    Some(
                        val.split(',')
                            .map(|p| parse_num::<usize>(key, p))
                            .collect::<Result<Vec<_>>>()?,
                    )
                };
            }
            "cluster.hetero_policy" => self.cluster.hetero_policy = val.to_ascii_lowercase(),
            "cluster.profile" => self.cluster.profile = opt_string(val),
            other => {
                return Err(CoreError::CacheError(format!(
                    "unknown config key '{other}' (run `dubu config keys` to list valid keys)"
                )));
            }
        }
        Ok(())
    }
}
