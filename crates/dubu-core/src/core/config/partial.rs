use std::collections::BTreeMap;
use std::fs;
use std::path::{Path, PathBuf};

use serde::{Deserialize, Serialize};

use super::schema::{
    ConfigProvenance, ConfigSource, DraftStrategyKind, DubuConfig, ModelPresetConfig,
};
use crate::core::dtype::{CoreError, Result};
use crate::core::memory::{MemoryTierPolicy, SpillTierConfig};
use crate::core::npu::{NpuMode, NpuPowerProfile, NpuVendor};
use crate::core::ssd::SsdOffloadMode;

#[derive(Debug, Clone, Default, Serialize, Deserialize)]
#[serde(default, deny_unknown_fields)]
pub struct PartialHubConfig {
    pub endpoint: Option<String>,
    pub repo: Option<String>,
    pub revision: Option<String>,
}

#[derive(Debug, Clone, Default, Serialize, Deserialize)]
#[serde(default, deny_unknown_fields)]
pub struct PartialRuntimeConfig {
    pub backend: Option<String>,
    pub default_model: Option<String>,
    pub live_model: Option<String>,
    pub auto_deps: Option<bool>,
}

#[derive(Debug, Clone, Default, Serialize, Deserialize)]
#[serde(default, deny_unknown_fields)]
pub struct PartialSpeculativeConfig {
    pub strategy: Option<DraftStrategyKind>,
    pub k: Option<usize>,
    pub expert_budget: Option<usize>,
    pub adaptive_k: Option<bool>,
    pub suffix_batcher: Option<bool>,
}

#[derive(Debug, Clone, Default, Serialize, Deserialize)]
#[serde(default, deny_unknown_fields)]
pub struct PartialEngineConfig {
    pub ctx: Option<usize>,
    pub max_batch: Option<usize>,
    pub kv_dtype: Option<String>,
    pub repack_soa: Option<bool>,
    pub recipe: Option<String>,
    pub reserve_ram_fraction: Option<f64>,
    pub speculative: Option<PartialSpeculativeConfig>,
}

#[derive(Debug, Clone, Default, Serialize, Deserialize)]
#[serde(default, deny_unknown_fields)]
pub struct PartialMemoryTiersConfig {
    pub auto_detect: Option<bool>,
    pub policy: Option<MemoryTierPolicy>,
    pub channels: Option<String>,
    pub gpu_heap_cap_gb: Option<f64>,
    pub topology_file: Option<PathBuf>,
    pub tiers: Option<Vec<SpillTierConfig>>,
}

#[derive(Debug, Clone, Default, Serialize, Deserialize)]
#[serde(default, deny_unknown_fields)]
pub struct PartialSsdConfig {
    pub offload: Option<SsdOffloadMode>,
    pub auto_threshold_bytes: Option<u64>,
    pub cache_mb: Option<u64>,
    pub io_threads: Option<usize>,
    pub coalesce_gap_bytes: Option<usize>,
    pub max_coalesced_read_bytes: Option<usize>,
    pub direct_io: Option<bool>,
    pub kv_spill_dir: Option<PathBuf>,
    pub kv_spill_max_mb: Option<u64>,
}

#[derive(Debug, Clone, Default, Serialize, Deserialize)]
#[serde(default, deny_unknown_fields)]
pub struct PartialNpuConfig {
    pub mode: Option<NpuMode>,
    pub preferred_vendor: Option<NpuVendor>,
    pub draft_model: Option<PathBuf>,
    pub draft_url: Option<String>,
    pub draft_tokens: Option<usize>,
    pub draft_max_batch: Option<usize>,
    pub async_draft: Option<bool>,
    pub ngram_n: Option<usize>,
    pub prefill_min_batch: Option<usize>,
    pub parallel_split: Option<bool>,
    pub wddm_overflow_layers: Option<usize>,
    pub min_speedup_ratio: Option<f64>,
    pub max_consecutive_fallbacks: Option<u32>,
    pub max_concurrent_jobs: Option<usize>,
    pub cache_dir: Option<PathBuf>,
    pub max_cache_mb: Option<u64>,
    pub wait_compile: Option<bool>,
    pub max_ram_mb: Option<u64>,
    pub power_profile: Option<NpuPowerProfile>,
    pub power_budget_watts: Option<f64>,
    pub prewarm_budget_ms: Option<u64>,
}

#[derive(Debug, Clone, Default, Serialize, Deserialize)]
#[serde(default, deny_unknown_fields)]
pub struct PartialServerConfig {
    pub host: Option<String>,
    pub port: Option<u16>,
    pub max_concurrent_requests: Option<usize>,
    pub max_loaded_models: Option<usize>,
    pub request_timeout_secs: Option<u64>,
    pub default_max_tokens: Option<usize>,
    pub max_body_bytes: Option<usize>,
    pub api_key_file: Option<PathBuf>,
    pub admin_key_file: Option<PathBuf>,
    pub tls_cert: Option<PathBuf>,
    pub tls_key: Option<PathBuf>,
    pub reasoning: Option<bool>,
    pub cors_origins: Option<Vec<String>>,
}

#[derive(Debug, Clone, Default, Serialize, Deserialize)]
#[serde(default, deny_unknown_fields)]
pub struct PartialAdmissionConfig {
    pub enabled: Option<bool>,
    pub os_reserve_gib: Option<u64>,
    pub max_junction_c: Option<f32>,
    pub coordination_file: Option<PathBuf>,
}

#[derive(Debug, Clone, Default, Serialize, Deserialize)]
#[serde(default, deny_unknown_fields)]
pub struct PartialMediaConfig {
    pub enabled: Option<bool>,
    pub backend: Option<String>,
    pub comfy_url: Option<String>,
    pub extra_comfy_urls: Option<Vec<String>>,
    pub max_active_jobs: Option<usize>,
    pub state_dir: Option<PathBuf>,
    pub model_root: Option<PathBuf>,
    pub lock_path: Option<PathBuf>,
    pub workflows_dir: Option<PathBuf>,
    pub tts_url: Option<String>,
    pub stt_url: Option<String>,
    pub disabled_models: Option<Vec<String>>,
    pub render_device: Option<String>,
    pub upstream_url: Option<String>,
    pub upstream_key_file: Option<PathBuf>,
}

#[derive(Debug, Clone, Default, Serialize, Deserialize)]
#[serde(default, deny_unknown_fields)]
pub struct PartialClusterConfig {
    pub mode: Option<String>,
    pub world_size: Option<usize>,
    pub rank: Option<usize>,
    pub transport: Option<String>,
    pub bootstrap: Option<String>,
    pub wire_dtype: Option<String>,
    pub usb4_socket: Option<String>,
    pub usb4_addr: Option<String>,
    pub layer_split: Option<Vec<usize>>,
    pub hetero_policy: Option<String>,
    pub profile: Option<String>,
}

/// Sparse configuration patch loaded from `dubu.toml`. Omitted keys leave hardware auto-tuned
/// values intact when merged into [`DubuConfig`].
#[derive(Debug, Clone, Default, Serialize, Deserialize)]
#[serde(default, deny_unknown_fields)]
pub struct PartialDubuConfig {
    pub setup_version: Option<u32>,
    pub hub: Option<PartialHubConfig>,
    pub runtime: Option<PartialRuntimeConfig>,
    pub engine: Option<PartialEngineConfig>,
    pub memory: Option<PartialMemoryTiersConfig>,
    pub ssd: Option<PartialSsdConfig>,
    pub npu: Option<PartialNpuConfig>,
    pub server: Option<PartialServerConfig>,
    pub admission: Option<PartialAdmissionConfig>,
    pub media: Option<PartialMediaConfig>,
    pub cluster: Option<PartialClusterConfig>,
    pub recipes: Option<BTreeMap<String, crate::core::profile::ExecutionRecipeOverride>>,
    pub models: Option<BTreeMap<String, ModelPresetConfig>>,
}

macro_rules! apply_opt {
    ($dst:expr, $src:expr, $prov:expr, $key:literal, $source:expr) => {
        if let Some(v) = $src {
            $dst = v;
            if let Some(p) = $prov.as_deref_mut() {
                p.record($key, $source);
            }
        }
    };
}

macro_rules! apply_some {
    ($dst:expr, $src:expr, $prov:expr, $key:literal, $source:expr) => {
        if let Some(v) = $src {
            $dst = Some(v);
            if let Some(p) = $prov.as_deref_mut() {
                p.record($key, $source);
            }
        }
    };
}

impl DubuConfig {
    pub fn load_toml_patch(path: &Path) -> Result<PartialDubuConfig> {
        let text = fs::read_to_string(path)
            .map_err(|e| CoreError::CacheError(format!("read config {}: {e}", path.display())))?;
        toml::from_str::<PartialDubuConfig>(&text).map_err(|e| {
            CoreError::CacheError(format!("parse TOML config {}: {e}", path.display()))
        })
    }

    pub fn load_from_file(path: &Path) -> Result<Self> {
        let mut cfg = Self::default();
        let patch = Self::load_toml_patch(path)?;
        cfg.merge_partial(patch, None);
        cfg.validate()?;
        Ok(cfg)
    }

    pub fn merge_partial(
        &mut self,
        patch: PartialDubuConfig,
        mut prov: Option<&mut ConfigProvenance>,
    ) {
        let src = ConfigSource::File;
        if let Some(h) = patch.hub {
            apply_opt!(self.hub.endpoint, h.endpoint, prov, "hub.endpoint", src);
            apply_opt!(self.hub.repo, h.repo, prov, "hub.repo", src);
            apply_opt!(self.hub.revision, h.revision, prov, "hub.revision", src);
        }
        if let Some(r) = patch.runtime {
            apply_opt!(
                self.runtime.backend,
                r.backend,
                prov,
                "runtime.backend",
                src
            );
            apply_some!(
                self.runtime.default_model,
                r.default_model,
                prov,
                "runtime.default_model",
                src
            );
            apply_some!(
                self.runtime.live_model,
                r.live_model,
                prov,
                "runtime.live_model",
                src
            );
            apply_opt!(
                self.runtime.auto_deps,
                r.auto_deps,
                prov,
                "runtime.auto_deps",
                src
            );
        }
        if let Some(e) = patch.engine {
            apply_opt!(self.engine.ctx, e.ctx, prov, "engine.ctx", src);
            apply_opt!(
                self.engine.max_batch,
                e.max_batch,
                prov,
                "engine.max_batch",
                src
            );
            apply_opt!(
                self.engine.kv_dtype,
                e.kv_dtype,
                prov,
                "engine.kv_dtype",
                src
            );
            apply_opt!(
                self.engine.repack_soa,
                e.repack_soa,
                prov,
                "engine.repack_soa",
                src
            );
            apply_opt!(self.engine.recipe, e.recipe, prov, "engine.recipe", src);
            apply_some!(
                self.engine.reserve_ram_fraction,
                e.reserve_ram_fraction,
                prov,
                "engine.reserve_ram_fraction",
                src
            );
            if let Some(sp) = e.speculative {
                apply_opt!(
                    self.engine.speculative.strategy,
                    sp.strategy,
                    prov,
                    "engine.speculative.strategy",
                    src
                );
                apply_opt!(
                    self.engine.speculative.k,
                    sp.k,
                    prov,
                    "engine.speculative.k",
                    src
                );
                apply_some!(
                    self.engine.speculative.expert_budget,
                    sp.expert_budget,
                    prov,
                    "engine.speculative.expert_budget",
                    src
                );
                apply_opt!(
                    self.engine.speculative.adaptive_k,
                    sp.adaptive_k,
                    prov,
                    "engine.speculative.adaptive_k",
                    src
                );
                apply_opt!(
                    self.engine.speculative.suffix_batcher,
                    sp.suffix_batcher,
                    prov,
                    "engine.speculative.suffix_batcher",
                    src
                );
            }
        }
        if let Some(mem) = patch.memory {
            apply_opt!(
                self.memory.auto_detect,
                mem.auto_detect,
                prov,
                "memory.auto_detect",
                src
            );
            apply_opt!(self.memory.policy, mem.policy, prov, "memory.policy", src);
            apply_some!(
                self.memory.channels,
                mem.channels,
                prov,
                "memory.channels",
                src
            );
            apply_some!(
                self.memory.gpu_heap_cap_gb,
                mem.gpu_heap_cap_gb,
                prov,
                "memory.gpu_heap_cap_gb",
                src
            );
            apply_some!(
                self.memory.topology_file,
                mem.topology_file,
                prov,
                "memory.topology_file",
                src
            );
            if let Some(tiers) = mem.tiers {
                self.memory.tiers = tiers;
                if let Some(p) = prov.as_deref_mut() {
                    p.record("memory.tiers", src);
                }
            }
        }
        if let Some(s) = patch.ssd {
            apply_opt!(self.ssd.mode, s.offload, prov, "ssd.offload", src);
            apply_opt!(
                self.ssd.auto_threshold_bytes,
                s.auto_threshold_bytes,
                prov,
                "ssd.auto_threshold_bytes",
                src
            );
            if let Some(mb) = s.cache_mb {
                self.ssd.dram_cache_bytes = mb.saturating_mul(1024 * 1024);
                if let Some(p) = prov.as_deref_mut() {
                    p.record("ssd.cache_mb", src);
                }
            }
            apply_opt!(
                self.ssd.io_threads,
                s.io_threads,
                prov,
                "ssd.io_threads",
                src
            );
            apply_opt!(
                self.ssd.coalesce_gap_bytes,
                s.coalesce_gap_bytes,
                prov,
                "ssd.coalesce_gap_bytes",
                src
            );
            apply_opt!(
                self.ssd.max_coalesced_read_bytes,
                s.max_coalesced_read_bytes,
                prov,
                "ssd.max_coalesced_read_bytes",
                src
            );
            apply_opt!(
                self.ssd.use_direct_io,
                s.direct_io,
                prov,
                "ssd.direct_io",
                src
            );
            apply_some!(
                self.ssd.kv_spill_dir,
                s.kv_spill_dir,
                prov,
                "ssd.kv_spill_dir",
                src
            );
            if let Some(mb) = s.kv_spill_max_mb {
                self.ssd.kv_spill_max_bytes = mb.saturating_mul(1024 * 1024);
                if let Some(p) = prov.as_deref_mut() {
                    p.record("ssd.kv_spill_max_mb", src);
                }
            }
        }
        if let Some(n) = patch.npu {
            apply_opt!(self.npu.mode, n.mode, prov, "npu.mode", src);
            apply_some!(
                self.npu.preferred_vendor,
                n.preferred_vendor,
                prov,
                "npu.preferred_vendor",
                src
            );
            apply_some!(
                self.npu.draft_model,
                n.draft_model,
                prov,
                "npu.draft_model",
                src
            );
            apply_some!(self.npu.draft_url, n.draft_url, prov, "npu.draft_url", src);
            apply_opt!(
                self.npu.draft_tokens,
                n.draft_tokens,
                prov,
                "npu.draft_tokens",
                src
            );
            apply_opt!(
                self.npu.draft_max_batch,
                n.draft_max_batch,
                prov,
                "npu.draft_max_batch",
                src
            );
            apply_opt!(
                self.npu.async_draft,
                n.async_draft,
                prov,
                "npu.async_draft",
                src
            );
            apply_opt!(self.npu.ngram_n, n.ngram_n, prov, "npu.ngram_n", src);
            apply_opt!(
                self.npu.prefill_min_batch,
                n.prefill_min_batch,
                prov,
                "npu.prefill_min_batch",
                src
            );
            apply_opt!(
                self.npu.parallel_split,
                n.parallel_split,
                prov,
                "npu.parallel_split",
                src
            );
            apply_some!(
                self.npu.wddm_overflow_layers,
                n.wddm_overflow_layers,
                prov,
                "npu.wddm_overflow_layers",
                src
            );
            apply_opt!(
                self.npu.min_speedup_ratio,
                n.min_speedup_ratio,
                prov,
                "npu.min_speedup_ratio",
                src
            );
            apply_opt!(
                self.npu.max_consecutive_fallbacks,
                n.max_consecutive_fallbacks,
                prov,
                "npu.max_consecutive_fallbacks",
                src
            );
            apply_opt!(
                self.npu.max_concurrent_jobs,
                n.max_concurrent_jobs,
                prov,
                "npu.max_concurrent_jobs",
                src
            );
            apply_some!(self.npu.cache_dir, n.cache_dir, prov, "npu.cache_dir", src);
            if let Some(mb) = n.max_cache_mb {
                self.npu.max_cache_bytes = mb.saturating_mul(1024 * 1024);
                if let Some(p) = prov.as_deref_mut() {
                    p.record("npu.max_cache_mb", src);
                }
            }
            apply_opt!(
                self.npu.wait_compile,
                n.wait_compile,
                prov,
                "npu.wait_compile",
                src
            );
            apply_opt!(
                self.npu.power_profile,
                n.power_profile,
                prov,
                "npu.power_profile",
                src
            );
            apply_some!(
                self.npu.power_budget_watts,
                n.power_budget_watts,
                prov,
                "npu.power_budget_watts",
                src
            );
            apply_opt!(
                self.npu.prewarm_budget_ms,
                n.prewarm_budget_ms,
                prov,
                "npu.prewarm_budget_ms",
                src
            );
            if let Some(mb) = n.max_ram_mb {
                self.npu.max_npu_ram_bytes = Some(mb.saturating_mul(1024 * 1024));
                if let Some(p) = prov.as_deref_mut() {
                    p.record("npu.max_ram_mb", src);
                }
            }
        }
        if let Some(sv) = patch.server {
            apply_opt!(self.server.host, sv.host, prov, "server.host", src);
            apply_opt!(self.server.port, sv.port, prov, "server.port", src);
            apply_opt!(
                self.server.max_concurrent_requests,
                sv.max_concurrent_requests,
                prov,
                "server.max_concurrent_requests",
                src
            );
            apply_opt!(
                self.server.max_loaded_models,
                sv.max_loaded_models,
                prov,
                "server.max_loaded_models",
                src
            );
            apply_opt!(
                self.server.request_timeout_secs,
                sv.request_timeout_secs,
                prov,
                "server.request_timeout_secs",
                src
            );
            apply_opt!(
                self.server.default_max_tokens,
                sv.default_max_tokens,
                prov,
                "server.default_max_tokens",
                src
            );
            apply_opt!(
                self.server.max_body_bytes,
                sv.max_body_bytes,
                prov,
                "server.max_body_bytes",
                src
            );
            apply_some!(
                self.server.api_key_file,
                sv.api_key_file,
                prov,
                "server.api_key_file",
                src
            );
            apply_some!(
                self.server.admin_key_file,
                sv.admin_key_file,
                prov,
                "server.admin_key_file",
                src
            );
            apply_some!(
                self.server.tls_cert,
                sv.tls_cert,
                prov,
                "server.tls_cert",
                src
            );
            apply_some!(self.server.tls_key, sv.tls_key, prov, "server.tls_key", src);
            apply_opt!(
                self.server.reasoning,
                sv.reasoning,
                prov,
                "server.reasoning",
                src
            );
            apply_opt!(
                self.server.cors_origins,
                sv.cors_origins,
                prov,
                "server.cors_origins",
                src
            );
        }
        if let Some(a) = patch.admission {
            apply_opt!(
                self.admission.enabled,
                a.enabled,
                prov,
                "admission.enabled",
                src
            );
            apply_opt!(
                self.admission.os_reserve_gib,
                a.os_reserve_gib,
                prov,
                "admission.os_reserve_gib",
                src
            );
            apply_opt!(
                self.admission.max_junction_c,
                a.max_junction_c,
                prov,
                "admission.max_junction_c",
                src
            );
            apply_some!(
                self.admission.coordination_file,
                a.coordination_file,
                prov,
                "admission.coordination_file",
                src
            );
        }
        if let Some(m) = patch.media {
            apply_opt!(self.media.enabled, m.enabled, prov, "media.enabled", src);
            apply_opt!(self.media.backend, m.backend, prov, "media.backend", src);
            apply_opt!(
                self.media.comfy_url,
                m.comfy_url,
                prov,
                "media.comfy_url",
                src
            );
            apply_opt!(
                self.media.state_dir,
                m.state_dir,
                prov,
                "media.state_dir",
                src
            );
            apply_some!(
                self.media.model_root,
                m.model_root,
                prov,
                "media.model_root",
                src
            );
            apply_opt!(
                self.media.lock_path,
                m.lock_path,
                prov,
                "media.lock_path",
                src
            );
            apply_opt!(
                self.media.workflows_dir,
                m.workflows_dir,
                prov,
                "media.workflows_dir",
                src
            );
            apply_some!(self.media.tts_url, m.tts_url, prov, "media.tts_url", src);
            apply_some!(self.media.stt_url, m.stt_url, prov, "media.stt_url", src);
            apply_opt!(
                self.media.extra_comfy_urls,
                m.extra_comfy_urls,
                prov,
                "media.extra_comfy_urls",
                src
            );
            apply_opt!(
                self.media.max_active_jobs,
                m.max_active_jobs,
                prov,
                "media.max_active_jobs",
                src
            );
            apply_opt!(
                self.media.disabled_models,
                m.disabled_models,
                prov,
                "media.disabled_models",
                src
            );
            apply_opt!(
                self.media.render_device,
                m.render_device,
                prov,
                "media.render_device",
                src
            );
            apply_some!(
                self.media.upstream_url,
                m.upstream_url,
                prov,
                "media.upstream_url",
                src
            );
            apply_some!(
                self.media.upstream_key_file,
                m.upstream_key_file,
                prov,
                "media.upstream_key_file",
                src
            );
        }
        if let Some(c) = patch.cluster {
            apply_opt!(self.cluster.mode, c.mode, prov, "cluster.mode", src);
            apply_opt!(
                self.cluster.world_size,
                c.world_size,
                prov,
                "cluster.world_size",
                src
            );
            apply_opt!(self.cluster.rank, c.rank, prov, "cluster.rank", src);
            apply_opt!(
                self.cluster.transport,
                c.transport,
                prov,
                "cluster.transport",
                src
            );
            apply_opt!(
                self.cluster.bootstrap,
                c.bootstrap,
                prov,
                "cluster.bootstrap",
                src
            );
            apply_opt!(
                self.cluster.wire_dtype,
                c.wire_dtype,
                prov,
                "cluster.wire_dtype",
                src
            );
            apply_some!(
                self.cluster.usb4_socket,
                c.usb4_socket,
                prov,
                "cluster.usb4_socket",
                src
            );
            apply_some!(
                self.cluster.usb4_addr,
                c.usb4_addr,
                prov,
                "cluster.usb4_addr",
                src
            );
            apply_some!(
                self.cluster.layer_split,
                c.layer_split,
                prov,
                "cluster.layer_split",
                src
            );
            apply_opt!(
                self.cluster.hetero_policy,
                c.hetero_policy,
                prov,
                "cluster.hetero_policy",
                src
            );
            apply_some!(
                self.cluster.profile,
                c.profile,
                prov,
                "cluster.profile",
                src
            );
        }
        if let Some(recipes) = patch.recipes {
            for (name, ov) in recipes {
                self.recipes.insert(name.to_ascii_lowercase(), ov);
            }
        }
        if let Some(models) = patch.models {
            for (id, preset) in models {
                self.models.insert(id, preset);
            }
        }
    }
}
