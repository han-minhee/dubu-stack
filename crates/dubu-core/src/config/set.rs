use std::path::PathBuf;

use super::schema::{ConfigKeyDoc, ConfigProvenance, ConfigSource, DraftStrategyKind, DubuConfig};
use crate::dtype::{CoreError, Result};
use crate::npu::{NpuMode, NpuVendor};
use crate::ssd::SsdOffloadMode;

const MIB: u64 = 1024 * 1024;

pub const CONFIG_KEYS: &[ConfigKeyDoc] = &[
    ConfigKeyDoc {
        key: "hub.endpoint",
        env: "DUBU_HUB__ENDPOINT",
        kind: "url",
        description: "Hugging Face Hub endpoint URL",
    },
    ConfigKeyDoc {
        key: "hub.repo",
        env: "DUBU_HUB__REPO",
        kind: "string",
        description: "Catalog repository slug (owner/repo)",
    },
    ConfigKeyDoc {
        key: "hub.revision",
        env: "DUBU_HUB__REVISION",
        kind: "string",
        description: "Catalog branch, tag, or commit SHA",
    },
    ConfigKeyDoc {
        key: "runtime.backend",
        env: "DUBU_RUNTIME__BACKEND",
        kind: "enum",
        description: "Compute backend: auto, hip, metal-native, wgpu, vulkan, dx12, cuda, cpu",
    },
    ConfigKeyDoc {
        key: "runtime.default_model",
        env: "DUBU_RUNTIME__DEFAULT_MODEL",
        kind: "string",
        description: "Default model ID or path",
    },
    ConfigKeyDoc {
        key: "runtime.live_model",
        env: "DUBU_RUNTIME__LIVE_MODEL",
        kind: "string",
        description: "Preferred live-role model for /v1/realtime",
    },
    ConfigKeyDoc {
        key: "engine.ctx",
        env: "DUBU_ENGINE__CTX",
        kind: "usize",
        description: "Default context window capacity (>= 64)",
    },
    ConfigKeyDoc {
        key: "engine.max_batch",
        env: "DUBU_ENGINE__MAX_BATCH",
        kind: "usize",
        description: "Default max prefill/decode batch size (>= 1)",
    },
    ConfigKeyDoc {
        key: "engine.kv_dtype",
        env: "DUBU_ENGINE__KV_DTYPE",
        kind: "enum",
        description: "KV cache dtype: auto, f16, q8, q4, k4v3, k4v2",
    },
    ConfigKeyDoc {
        key: "engine.repack_soa",
        env: "DUBU_ENGINE__REPACK_SOA",
        kind: "bool",
        description: "Enable UMA SoA weight repacking",
    },
    ConfigKeyDoc {
        key: "engine.use_cache",
        env: "DUBU_ENGINE__USE_CACHE",
        kind: "bool",
        description: "Use .dubu-cache sidecar files",
    },
    ConfigKeyDoc {
        key: "engine.reserve_ram_fraction",
        env: "DUBU_ENGINE__RESERVE_RAM_FRACTION",
        kind: "f64",
        description: "OS RAM reserve fraction (0.05..=0.50)",
    },
    ConfigKeyDoc {
        key: "engine.speculative.strategy",
        env: "DUBU_ENGINE__SPECULATIVE__STRATEGY",
        kind: "enum",
        description: "Speculative decoding: off, ngram, mtp, self_draft, npu",
    },
    ConfigKeyDoc {
        key: "engine.speculative.k",
        env: "DUBU_ENGINE__SPECULATIVE__K",
        kind: "usize",
        description: "Draft tokens per speculative step",
    },
    ConfigKeyDoc {
        key: "engine.speculative.expert_budget",
        env: "DUBU_ENGINE__SPECULATIVE__EXPERT_BUDGET",
        kind: "usize",
        description: "MoE active expert union cap during verification",
    },
    ConfigKeyDoc {
        key: "ssd.mode",
        env: "DUBU_SSD__MODE",
        kind: "enum",
        description: "SSD table offload mode: auto, ssd, mmap, resident",
    },
    ConfigKeyDoc {
        key: "ssd.cache_mb",
        env: "DUBU_SSD__CACHE_MB",
        kind: "u64",
        description: "DRAM hot-row cache budget in MiB",
    },
    ConfigKeyDoc {
        key: "ssd.io_threads",
        env: "DUBU_SSD__IO_THREADS",
        kind: "usize",
        description: "Parallel SSD read/prefetch threads (1..=16)",
    },
    ConfigKeyDoc {
        key: "ssd.direct_io",
        env: "DUBU_SSD__DIRECT_IO",
        kind: "bool",
        description: "Use O_DIRECT on Linux when supported",
    },
    ConfigKeyDoc {
        key: "ssd.kv_spill_dir",
        env: "DUBU_SSD__KV_SPILL_DIR",
        kind: "path",
        description: "Directory for cold paged KV spill blocks",
    },
    ConfigKeyDoc {
        key: "ssd.kv_spill_max_mb",
        env: "DUBU_SSD__KV_SPILL_MAX_MB",
        kind: "u64",
        description: "Max KV spill capacity in MiB",
    },
    ConfigKeyDoc {
        key: "npu.mode",
        env: "DUBU_NPU__MODE",
        kind: "enum",
        description: "NPU offload mode: auto, off, draft, prefill, hybrid, eco",
    },
    ConfigKeyDoc {
        key: "npu.preferred_vendor",
        env: "DUBU_NPU__PREFERRED_VENDOR",
        kind: "enum",
        description: "Preferred NPU vendor: auto, qualcomm, amd, intel, apple",
    },
    ConfigKeyDoc {
        key: "npu.draft_model",
        env: "DUBU_NPU__DRAFT_MODEL",
        kind: "path",
        description: "Draft GGUF/shard model path for NPU",
    },
    ConfigKeyDoc {
        key: "npu.draft_url",
        env: "DUBU_NPU__DRAFT_URL",
        kind: "url",
        description: "External OpenAI-compatible NPU draft server URL",
    },
    ConfigKeyDoc {
        key: "npu.draft_tokens",
        env: "DUBU_NPU__DRAFT_TOKENS",
        kind: "usize",
        description: "NPU speculative draft tokens (1..=16)",
    },
    ConfigKeyDoc {
        key: "npu.async_draft",
        env: "DUBU_NPU__ASYNC_DRAFT",
        kind: "bool",
        description: "Enable background lookahead NPU drafting",
    },
    ConfigKeyDoc {
        key: "npu.parallel_split",
        env: "DUBU_NPU__PARALLEL_SPLIT",
        kind: "bool",
        description: "Enable concurrent GPU||NPU branch split",
    },
    ConfigKeyDoc {
        key: "npu.prefill_min_batch",
        env: "DUBU_NPU__PREFILL_MIN_BATCH",
        kind: "usize",
        description: "Minimum batch size for NPU prefill (>= 16)",
    },
    ConfigKeyDoc {
        key: "npu.min_speedup_ratio",
        env: "DUBU_NPU__MIN_SPEEDUP_RATIO",
        kind: "f64",
        description: "Minimum NPU/GPU speedup ratio (1.0..=5.0)",
    },
    ConfigKeyDoc {
        key: "npu.max_consecutive_fallbacks",
        env: "DUBU_NPU__MAX_CONSECUTIVE_FALLBACKS",
        kind: "u32",
        description: "Circuit-breaker fallback limit (0 = disabled)",
    },
    ConfigKeyDoc {
        key: "npu.max_concurrent_jobs",
        env: "DUBU_NPU__MAX_CONCURRENT_JOBS",
        kind: "usize",
        description: "Concurrent NPU compile/dispatch jobs (1..=8)",
    },
    ConfigKeyDoc {
        key: "npu.max_cache_mb",
        env: "DUBU_NPU__MAX_CACHE_MB",
        kind: "u64",
        description: "Max persistent NPU artifact cache in MiB",
    },
    ConfigKeyDoc {
        key: "npu.max_ram_mb",
        env: "DUBU_NPU__MAX_RAM_MB",
        kind: "u64",
        description: "Max host RAM for NPU FP16 weights in MiB",
    },
    ConfigKeyDoc {
        key: "npu.wddm_overflow_layers",
        env: "DUBU_NPU__WDDM_OVERFLOW_LAYERS",
        kind: "usize",
        description: "Tail WDDM-overflow layers allowed on NPU",
    },
    ConfigKeyDoc {
        key: "npu.cache_dir",
        env: "DUBU_NPU__CACHE_DIR",
        kind: "path",
        description: "Directory for compiled NPU artifacts",
    },
    ConfigKeyDoc {
        key: "npu.wait_compile",
        env: "DUBU_NPU__WAIT_COMPILE",
        kind: "bool",
        description: "Block startup until NPU compile finishes",
    },
    ConfigKeyDoc {
        key: "server.host",
        env: "DUBU_SERVER__HOST",
        kind: "string",
        description: "HTTP bind host",
    },
    ConfigKeyDoc {
        key: "server.port",
        env: "DUBU_SERVER__PORT",
        kind: "u16",
        description: "HTTP bind port",
    },
    ConfigKeyDoc {
        key: "server.max_concurrent_requests",
        env: "DUBU_SERVER__MAX_CONCURRENT_REQUESTS",
        kind: "usize",
        description: "Max concurrent HTTP inference requests",
    },
    ConfigKeyDoc {
        key: "server.max_loaded_models",
        env: "DUBU_SERVER__MAX_LOADED_MODELS",
        kind: "usize",
        description: "Max resident catalog models before LRU eviction",
    },
    ConfigKeyDoc {
        key: "server.request_timeout_secs",
        env: "DUBU_SERVER__REQUEST_TIMEOUT_SECS",
        kind: "u64",
        description: "Per-request HTTP timeout in seconds",
    },
    ConfigKeyDoc {
        key: "server.default_max_tokens",
        env: "DUBU_SERVER__DEFAULT_MAX_TOKENS",
        kind: "usize",
        description: "Default max output tokens",
    },
    ConfigKeyDoc {
        key: "server.max_body_bytes",
        env: "DUBU_SERVER__MAX_BODY_BYTES",
        kind: "usize",
        description: "Max HTTP request body bytes",
    },
    ConfigKeyDoc {
        key: "server.api_key_file",
        env: "DUBU_SERVER__API_KEY_FILE",
        kind: "path",
        description: "Path to Bearer API key file for /v1/*",
    },
    ConfigKeyDoc {
        key: "server.admin_key_file",
        env: "DUBU_SERVER__ADMIN_KEY_FILE",
        kind: "path",
        description: "Path to admin Bearer key file for /admin/v1/*",
    },
    ConfigKeyDoc {
        key: "server.tls_cert",
        env: "DUBU_SERVER__TLS_CERT",
        kind: "path",
        description: "Path to TLS certificate PEM",
    },
    ConfigKeyDoc {
        key: "server.tls_key",
        env: "DUBU_SERVER__TLS_KEY",
        kind: "path",
        description: "Path to TLS private key PEM",
    },
    ConfigKeyDoc {
        key: "admission.enabled",
        env: "DUBU_ADMISSION__ENABLED",
        kind: "bool",
        description: "Enable UMA memory & thermal admission gate",
    },
    ConfigKeyDoc {
        key: "admission.os_reserve_gib",
        env: "DUBU_ADMISSION__OS_RESERVE_GIB",
        kind: "u64",
        description: "Reserved OS RAM headroom in GiB",
    },
    ConfigKeyDoc {
        key: "admission.max_junction_c",
        env: "DUBU_ADMISSION__MAX_JUNCTION_C",
        kind: "f32",
        description: "GPU thermal throttling ceiling (Celsius)",
    },
    ConfigKeyDoc {
        key: "admission.coordination_file",
        env: "DUBU_ADMISSION__COORDINATION_FILE",
        kind: "path",
        description: "Node-local coordination JSON path",
    },
    ConfigKeyDoc {
        key: "media.enabled",
        env: "DUBU_MEDIA__ENABLED",
        kind: "bool",
        description: "Enable embedded ComfyUI/audio media routes",
    },
    ConfigKeyDoc {
        key: "media.comfy_url",
        env: "DUBU_MEDIA__COMFY_URL",
        kind: "url",
        description: "ComfyUI HTTP base URL",
    },
    ConfigKeyDoc {
        key: "media.state_dir",
        env: "DUBU_MEDIA__STATE_DIR",
        kind: "path",
        description: "Media job ledger state directory",
    },
    ConfigKeyDoc {
        key: "media.model_root",
        env: "DUBU_MEDIA__MODEL_ROOT",
        kind: "path",
        description: "Staged ComfyUI model root directory",
    },
    ConfigKeyDoc {
        key: "media.lock_path",
        env: "DUBU_MEDIA__LOCK_PATH",
        kind: "path",
        description: "Media catalog manifest path",
    },
    ConfigKeyDoc {
        key: "media.workflows_dir",
        env: "DUBU_MEDIA__WORKFLOWS_DIR",
        kind: "path",
        description: "ComfyUI workflows directory",
    },
    ConfigKeyDoc {
        key: "media.tts_url",
        env: "DUBU_MEDIA__TTS_URL",
        kind: "url",
        description: "Optional external OpenAI-compatible TTS URL",
    },
    ConfigKeyDoc {
        key: "media.stt_url",
        env: "DUBU_MEDIA__STT_URL",
        kind: "url",
        description: "Optional external OpenAI-compatible STT URL",
    },
    ConfigKeyDoc {
        key: "media.disabled_models",
        env: "DUBU_MEDIA__DISABLED_MODELS",
        kind: "csv",
        description: "Comma-separated media model IDs to disable",
    },
    ConfigKeyDoc {
        key: "media.render_device",
        env: "DUBU_MEDIA__RENDER_DEVICE",
        kind: "path",
        description: "DRI render device path",
    },
    ConfigKeyDoc {
        key: "media.upstream_url",
        env: "DUBU_MEDIA__UPSTREAM_URL",
        kind: "url",
        description: "Optional remote media gateway origin to proxy",
    },
    ConfigKeyDoc {
        key: "media.upstream_key_file",
        env: "DUBU_MEDIA__UPSTREAM_KEY_FILE",
        kind: "path",
        description: "Bearer token file for remote media gateway",
    },
    ConfigKeyDoc {
        key: "cluster.mode",
        env: "DUBU_CLUSTER__MODE",
        kind: "enum",
        description: "Distributed mode: none, tp, pp, auto",
    },
    ConfigKeyDoc {
        key: "cluster.world_size",
        env: "DUBU_CLUSTER__WORLD_SIZE",
        kind: "usize",
        description: "Total distributed ranks",
    },
    ConfigKeyDoc {
        key: "cluster.rank",
        env: "DUBU_CLUSTER__RANK",
        kind: "usize",
        description: "This node's rank (0..world_size)",
    },
    ConfigKeyDoc {
        key: "cluster.transport",
        env: "DUBU_CLUSTER__TRANSPORT",
        kind: "enum",
        description: "Transport: auto, usb4, usb4-ip, usb4-rdma, tcp",
    },
    ConfigKeyDoc {
        key: "cluster.bootstrap",
        env: "DUBU_CLUSTER__BOOTSTRAP",
        kind: "addr",
        description: "Bootstrap coordinator <host>:<port>",
    },
    ConfigKeyDoc {
        key: "cluster.wire_dtype",
        env: "DUBU_CLUSTER__WIRE_DTYPE",
        kind: "enum",
        description: "Collective wire dtype: bf16 or f32",
    },
    ConfigKeyDoc {
        key: "cluster.usb4_socket",
        env: "DUBU_CLUSTER__USB4_SOCKET",
        kind: "path",
        description: "usb4-rdma Unix socket path",
    },
    ConfigKeyDoc {
        key: "cluster.usb4_addr",
        env: "DUBU_CLUSTER__USB4_ADDR",
        kind: "ip",
        description: "Explicit local USB4/Thunderbolt IPv4",
    },
    ConfigKeyDoc {
        key: "cluster.layer_split",
        env: "DUBU_CLUSTER__LAYER_SPLIT",
        kind: "csv",
        description: "Comma-separated pipeline layer counts or auto",
    },
    ConfigKeyDoc {
        key: "cluster.hetero_policy",
        env: "DUBU_CLUSTER__HETERO_POLICY",
        kind: "enum",
        description: "Heterogeneous policy: balanced, memory, bandwidth",
    },
    ConfigKeyDoc {
        key: "cluster.profile",
        env: "DUBU_CLUSTER__PROFILE",
        kind: "string",
        description: "Catalog memory-tier profile ID (e.g. 28gb, 128gb, 240gb)",
    },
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

    pub(crate) fn apply_set_inner(&mut self, key: &str, val: &str) -> Result<()> {
        match key {
            "hub.endpoint" => self.hub.endpoint = val.to_owned(),
            "hub.repo" => self.hub.repo = val.to_owned(),
            "hub.revision" => self.hub.revision = val.to_owned(),
            "runtime.backend" => self.runtime.backend = val.to_owned(),
            "runtime.default_model" => self.runtime.default_model = opt_string(val),
            "runtime.live_model" => self.runtime.live_model = opt_string(val),
            "engine.ctx" => self.engine.ctx = parse_num(key, val)?,
            "engine.max_batch" => self.engine.max_batch = parse_num(key, val)?,
            "engine.kv_dtype" => self.engine.kv_dtype = val.to_ascii_lowercase(),
            "engine.repack_soa" => self.engine.repack_soa = parse_bool(key, val)?,
            "engine.use_cache" => self.engine.use_cache = parse_bool(key, val)?,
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
            "ssd.mode" => self.ssd.mode = SsdOffloadMode::parse(val)?,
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
            "admission.enabled" => self.admission.enabled = parse_bool(key, val)?,
            "admission.os_reserve_gib" => self.admission.os_reserve_gib = parse_num(key, val)?,
            "admission.max_junction_c" => self.admission.max_junction_c = parse_num(key, val)?,
            "admission.coordination_file" => self.admission.coordination_file = opt_path(val),
            "media.enabled" => self.media.enabled = parse_bool(key, val)?,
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
