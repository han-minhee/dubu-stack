use std::fs;
use std::path::Path;

use serde::{Deserialize, Serialize};

use crate::dtype::{CoreError, Result};
use crate::memory::MemoryTopology;
use crate::npu::{NpuCapability, NpuMode, NpuOffloadConfig, NpuVendor};
use crate::profile::DeviceProfile;
use crate::ssd::{SsdOffloadConfig, SsdOffloadMode};

const GIB: u64 = 1024 * 1024 * 1024;
const MIB: u64 = 1024 * 1024;

/// Inference engine scheduling and memory-residency defaults.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(default)]
pub struct EngineStackConfig {
    pub default_context_len: usize,
    pub default_max_batch: usize,
    pub prefer_q8_kv: bool,
    pub repack_soa: bool,
    pub use_cache: bool,
    /// Optional explicit fraction (`0.05..=0.50`) of physical UMA RAM reserved for OS/compositor.
    pub reserve_ram_fraction: Option<f64>,
}

impl Default for EngineStackConfig {
    fn default() -> Self {
        Self {
            default_context_len: 4096,
            default_max_batch: 128,
            prefer_q8_kv: true,
            repack_soa: true,
            use_cache: true,
            reserve_ram_fraction: None,
        }
    }
}

/// HTTP serving concurrency, slot residency, and request bounds.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(default)]
pub struct ServerStackConfig {
    pub max_concurrent_requests: usize,
    pub max_loaded_models: usize,
    pub request_timeout_secs: u64,
    pub default_max_tokens: usize,
    pub max_body_bytes: usize,
}

impl Default for ServerStackConfig {
    fn default() -> Self {
        Self {
            max_concurrent_requests: 4,
            max_loaded_models: 2,
            request_timeout_secs: 300,
            default_max_tokens: 256,
            max_body_bytes: 16 * (MIB as usize),
        }
    }
}

/// Unified, hardware-tunable configuration spanning engine, SSD offload, NPU offload, and HTTP serving.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, Default)]
#[serde(default)]
pub struct StackConfig {
    pub engine: EngineStackConfig,
    pub ssd: SsdOffloadConfig,
    pub npu: NpuOffloadConfig,
    pub server: ServerStackConfig,
}

impl StackConfig {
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
            default_context_len,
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
            // 64 GiB tier (64 GiB Gorgon Halo, 64 GiB Pro/Max)
            (
                12288,
                if high_tp { 1024 } else { 192 },
                6,
                2,
                512u64,
                (cores / 2).clamp(4, 8),
            )
        } else if system_ram_bytes < 160 * GIB {
            // 128 GiB tier (Strix/Gorgon Halo 128 GiB, M4 Max 128 GiB, GB10)
            (
                16384,
                if high_tp { 1536 } else { 256 },
                8,
                4,
                1024u64,
                (cores / 2).clamp(4, 8),
            )
        } else {
            // >= 160 GiB tier (192 GiB Gorgon Halo, 192–512 GiB M3/M5 Ultra)
            (
                32768,
                if high_tp { 2048 } else { 512 },
                12,
                6,
                2048u64,
                (cores / 2).clamp(4, 12),
            )
        };
        let default_max_batch = tier_max_batch.min(safe_max_batch).max(1);

        let engine = EngineStackConfig {
            default_context_len,
            default_max_batch,
            prefer_q8_kv: gpu.prefer_q8_kv,
            repack_soa: true,
            use_cache: true,
            reserve_ram_fraction: None,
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
        }
    }

    /// Compute hardware-aware defaults tailored to GPU, NPU, multi-channel/asymmetrical memory
    /// topology, and CPU core count.
    pub fn for_hardware_with_topology(
        gpu: &DeviceProfile,
        npu: &NpuCapability,
        topo: &MemoryTopology,
        cpu_cores: usize,
    ) -> Self {
        Self::for_hardware(gpu, npu, topo.total_reported_bytes, cpu_cores)
    }

    pub fn load_from_file(path: &Path) -> Result<Self> {
        let text = fs::read_to_string(path).map_err(|e| {
            CoreError::CacheError(format!("read stack config {}: {e}", path.display()))
        })?;
        let cfg: Self = serde_json::from_str(&text).map_err(|e| {
            CoreError::CacheError(format!("parse stack config {}: {e}", path.display()))
        })?;
        cfg.validate()?;
        Ok(cfg)
    }

    /// Overlay `DUBU_*` environment variables on top of this config.
    pub fn apply_env(&mut self) -> Result<()> {
        self.apply_env_with(|key| std::env::var(key).ok())
    }

    /// Pure env overlay helper taking a lookup closure (keeps tests race-free).
    pub fn apply_env_with<F>(&mut self, mut get: F) -> Result<()>
    where
        F: FnMut(&str) -> Option<String>,
    {
        if let Some(v) = get("DUBU_NPU_MODE") {
            self.npu.mode = NpuMode::parse(v.trim())?;
        }
        if let Some(v) = get("DUBU_NPU_VENDOR") {
            self.npu.preferred_vendor = NpuVendor::parse(v.trim())?;
        }
        if let Some(v) = get("DUBU_NPU_DRAFT_TOKENS") {
            self.npu.draft_tokens = parse_usize_env("DUBU_NPU_DRAFT_TOKENS", &v)?;
        }
        if let Some(v) = get("DUBU_NPU_PREFILL_MIN_BATCH") {
            self.npu.prefill_min_batch = parse_usize_env("DUBU_NPU_PREFILL_MIN_BATCH", &v)?;
        }
        if let Some(v) = get("DUBU_NPU_MIN_SPEEDUP") {
            self.npu.min_speedup_ratio = parse_f64_env("DUBU_NPU_MIN_SPEEDUP", &v)?;
        }
        if let Some(v) = get("DUBU_NPU_MAX_FALLBACKS") {
            self.npu.max_consecutive_fallbacks = parse_u32_env("DUBU_NPU_MAX_FALLBACKS", &v)?;
        }
        if let Some(v) = get("DUBU_NPU_MAX_CACHE_MB") {
            let mb = parse_u64_env("DUBU_NPU_MAX_CACHE_MB", &v)?;
            self.npu.max_cache_bytes = mb.saturating_mul(MIB);
        }
        if let Some(v) = get("DUBU_NPU_MAX_JOBS") {
            self.npu.max_concurrent_jobs = parse_usize_env("DUBU_NPU_MAX_JOBS", &v)?;
        }
        if let Some(v) = get("DUBU_MAX_BATCH") {
            self.engine.default_max_batch = parse_usize_env("DUBU_MAX_BATCH", &v)?;
        }
        if let Some(v) = get("DUBU_DEFAULT_CTX") {
            self.engine.default_context_len = parse_usize_env("DUBU_DEFAULT_CTX", &v)?;
        }
        if let Some(v) = get("DUBU_RESERVE_RAM_FRACTION") {
            self.engine.reserve_ram_fraction =
                Some(parse_f64_env("DUBU_RESERVE_RAM_FRACTION", &v)?);
        }
        if let Some(v) = get("DUBU_SSD_MODE") {
            self.ssd.mode = SsdOffloadMode::parse(v.trim())?;
        }
        if let Some(v) = get("DUBU_SSD_CACHE_MB") {
            let mb = parse_u64_env("DUBU_SSD_CACHE_MB", &v)?;
            self.ssd.dram_cache_bytes = mb.saturating_mul(MIB);
        }
        if let Some(v) = get("DUBU_SSD_IO_THREADS") {
            self.ssd.io_threads = parse_usize_env("DUBU_SSD_IO_THREADS", &v)?;
        }
        if let Some(v) = get("DUBU_MAX_CONCURRENT_REQUESTS") {
            self.server.max_concurrent_requests =
                parse_usize_env("DUBU_MAX_CONCURRENT_REQUESTS", &v)?;
        }
        if let Some(v) = get("DUBU_MAX_LOADED_MODELS") {
            self.server.max_loaded_models = parse_usize_env("DUBU_MAX_LOADED_MODELS", &v)?;
        }
        if let Some(v) = get("DUBU_REQUEST_TIMEOUT_SECS") {
            self.server.request_timeout_secs = parse_u64_env("DUBU_REQUEST_TIMEOUT_SECS", &v)?;
        }
        self.validate()
    }

    /// Validate all bounds and invariants across engine, SSD, NPU, and server settings.
    pub fn validate(&self) -> Result<()> {
        if self.engine.default_context_len < 64 {
            return Err(CoreError::CacheError(format!(
                "engine.default_context_len ({}) must be >= 64",
                self.engine.default_context_len
            )));
        }
        if self.engine.default_max_batch == 0 {
            return Err(CoreError::CacheError(
                "engine.default_max_batch must be >= 1".into(),
            ));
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
        Ok(())
    }
}

fn parse_usize_env(name: &str, v: &str) -> Result<usize> {
    v.trim()
        .parse::<usize>()
        .map_err(|e| CoreError::CacheError(format!("invalid {name}='{v}': {e}")))
}

fn parse_u32_env(name: &str, v: &str) -> Result<u32> {
    v.trim()
        .parse::<u32>()
        .map_err(|e| CoreError::CacheError(format!("invalid {name}='{v}': {e}")))
}

fn parse_u64_env(name: &str, v: &str) -> Result<u64> {
    v.trim()
        .parse::<u64>()
        .map_err(|e| CoreError::CacheError(format!("invalid {name}='{v}': {e}")))
}

fn parse_f64_env(name: &str, v: &str) -> Result<f64> {
    v.trim()
        .parse::<f64>()
        .map_err(|e| CoreError::CacheError(format!("invalid {name}='{v}': {e}")))
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::npu::{NpuBackendKind, NpuZeroCopyKind};
    use std::collections::HashMap;

    fn mock_npu(vendor: NpuVendor, tops: f64, raw_gemm: bool) -> NpuCapability {
        NpuCapability {
            available: true,
            vendor,
            backend: NpuBackendKind::Reference,
            device_name: "mock".into(),
            arch_id: "mock".into(),
            estimated_tops: tops,
            supported_dtypes: Vec::new(),
            supports_raw_gemm: raw_gemm,
            supports_stateful_kv: true,
            zero_copy: NpuZeroCopyKind::None,
            runtime_path: None,
            unavailable_reason: None,
            fingerprint: "mock-fp".into(),
        }
    }

    #[test]
    fn stack_config_scales_across_uma_tiers_and_all_four_vendors() {
        let m4 = DeviceProfile::for_apple_silicon("Apple M4", "metal-native", 32, 32768, true);
        let ane = mock_npu(NpuVendor::AppleAne, 38.0, false);
        let compact = StackConfig::for_hardware(&m4, &ane, 24 * GIB, 10);
        assert_eq!(compact.engine.default_max_batch, 32);
        assert_eq!(compact.engine.default_context_len, 4096);
        assert_eq!(compact.server.max_concurrent_requests, 2);
        assert_eq!(compact.server.max_loaded_models, 1);
        assert_eq!(compact.npu.prefill_min_batch, 64);
        assert_eq!(compact.npu.max_cache_bytes, 2 * GIB);

        let x2e = DeviceProfile::for_adreno("Qualcomm Adreno X2-90", "wgpu", 64, 32768, true);
        let hex = mock_npu(NpuVendor::QualcommHexagon, 80.0, false);
        let mid = StackConfig::for_hardware(&x2e, &hex, 48 * GIB, 18);
        assert_eq!(mid.engine.default_max_batch, 64);
        assert_eq!(mid.engine.default_context_len, 8192);
        assert_eq!(mid.server.max_concurrent_requests, 4);
        assert_eq!(mid.server.max_loaded_models, 2);
        assert_eq!(mid.npu.prefill_min_batch, 32);
        assert_eq!(mid.npu.draft_tokens, 5);
        assert_eq!(mid.npu.max_cache_bytes, 4 * GIB);

        let halo =
            DeviceProfile::for_strix_halo("AMD Radeon 8060S (gfx1151)", "hip", 64, 65536, true);
        let xdna2 = mock_npu(NpuVendor::AmdXdna, 50.0, true);
        let large = StackConfig::for_hardware(&halo, &xdna2, 128 * GIB, 16);
        assert_eq!(large.engine.default_max_batch, 1536);
        assert_eq!(large.engine.default_context_len, 16384);
        assert_eq!(large.server.max_concurrent_requests, 8);
        assert_eq!(large.server.max_loaded_models, 4);
        assert_eq!(large.npu.prefill_min_batch, 128);
        assert_eq!(large.npu.max_concurrent_jobs, 2);
        assert_eq!(large.npu.max_cache_bytes, 8 * GIB);

        let intel = DeviceProfile::detect("Intel Arc Graphics", "vulkan", 32, 32768, true, true);
        let lnl = mock_npu(NpuVendor::IntelNpu, 48.0, false);
        let intel_cfg = StackConfig::for_hardware(&intel, &lnl, 32 * GIB, 8);
        assert_eq!(intel_cfg.npu.prefill_min_batch, 64);
        assert_eq!(intel_cfg.npu.draft_tokens, 4);
    }

    #[test]
    fn stack_config_json_roundtrip_env_overlay_and_validation() {
        let mut cfg = StackConfig::default();
        let env = HashMap::from([
            ("DUBU_NPU_MODE", "hybrid"),
            ("DUBU_NPU_VENDOR", "intel"),
            ("DUBU_NPU_DRAFT_TOKENS", "6"),
            ("DUBU_NPU_PREFILL_MIN_BATCH", "32"),
            ("DUBU_NPU_MIN_SPEEDUP", "1.25"),
            ("DUBU_NPU_MAX_FALLBACKS", "5"),
            ("DUBU_NPU_MAX_CACHE_MB", "4096"),
            ("DUBU_NPU_MAX_JOBS", "2"),
            ("DUBU_MAX_BATCH", "256"),
            ("DUBU_DEFAULT_CTX", "8192"),
            ("DUBU_MAX_CONCURRENT_REQUESTS", "6"),
            ("DUBU_MAX_LOADED_MODELS", "3"),
        ]);
        cfg.apply_env_with(|k| env.get(k).map(|s| (*s).to_owned()))
            .unwrap();
        assert_eq!(cfg.npu.mode, NpuMode::Hybrid);
        assert_eq!(cfg.npu.preferred_vendor, Some(NpuVendor::IntelNpu));
        assert_eq!(cfg.npu.draft_tokens, 6);
        assert_eq!(cfg.npu.prefill_min_batch, 32);
        assert!((cfg.npu.min_speedup_ratio - 1.25).abs() < 1e-9);
        assert_eq!(cfg.npu.max_consecutive_fallbacks, 5);
        assert_eq!(cfg.npu.max_cache_bytes, 4096 * MIB);
        assert_eq!(cfg.npu.max_concurrent_jobs, 2);
        assert_eq!(cfg.engine.default_max_batch, 256);
        assert_eq!(cfg.engine.default_context_len, 8192);
        assert_eq!(cfg.server.max_concurrent_requests, 6);
        assert_eq!(cfg.server.max_loaded_models, 3);

        let path = std::env::temp_dir().join("dubu_core_stack_cfg_test.json");
        fs::write(&path, serde_json::to_string_pretty(&cfg).unwrap()).unwrap();
        let loaded = StackConfig::load_from_file(&path).unwrap();
        assert_eq!(loaded, cfg);
        let _ = fs::remove_file(&path);

        cfg.server.max_concurrent_requests = 0;
        assert!(cfg.validate().is_err());
    }
}
