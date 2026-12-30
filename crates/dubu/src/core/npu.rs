use std::fs;
use std::path::{Path, PathBuf};

use serde::{Deserialize, Serialize};

use crate::core::dtype::{CoreError, DType, Result};
use crate::core::profile::{DeviceProfile, TargetFamily};

/// Strategy for offloading inference computation to an on-die NPU.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default, Serialize, Deserialize)]
#[serde(rename_all = "kebab-case")]
pub enum NpuMode {
    /// Automatically offload when calibrated cost model predicts >=10% speedup or draft model is configured;
    /// silently falls back to GPU on any driver/compile error.
    #[default]
    Auto,
    /// Disable NPU probing and execution completely.
    Off,
    /// Offload speculative draft token generation to the NPU while GPU verifies.
    Draft,
    /// Offload compute-bound prefill chunks / matmuls (`batch >= prefill_min_batch`) to the NPU.
    Prefill,
    /// Enable concurrent hybrid NPU + GPU execution (drafting + prefill offload).
    Hybrid,
    /// Prefer NPU execution to minimize wattage and thermal load on battery/compact hosts.
    Eco,
}

impl NpuMode {
    pub fn parse(s: &str) -> Result<Self> {
        match s.to_ascii_lowercase().as_str() {
            "auto" => Ok(Self::Auto),
            "off" | "none" | "disabled" => Ok(Self::Off),
            "draft" => Ok(Self::Draft),
            "prefill" => Ok(Self::Prefill),
            "hybrid" => Ok(Self::Hybrid),
            "eco" => Ok(Self::Eco),
            other => Err(CoreError::CacheError(format!(
                "unsupported npu-mode '{other}' (expected auto, off, draft, prefill, hybrid, or eco)"
            ))),
        }
    }

    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Auto => "auto",
            Self::Off => "off",
            Self::Draft => "draft",
            Self::Prefill => "prefill",
            Self::Hybrid => "hybrid",
            Self::Eco => "eco",
        }
    }

    pub const fn allows_prefill(self) -> bool {
        matches!(self, Self::Auto | Self::Prefill | Self::Hybrid | Self::Eco)
    }

    pub const fn allows_draft(self) -> bool {
        matches!(self, Self::Auto | Self::Draft | Self::Hybrid | Self::Eco)
    }
}

/// Power-performance Pareto operating point for NPU + GPU scheduling.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default, Serialize, Deserialize)]
#[serde(rename_all = "kebab-case")]
pub enum NpuPowerProfile {
    /// Minimize latency/makespan; respects optional `power_budget_watts`.
    MaxPerf,
    /// Minimize Energy-Delay Product (`T * E`) on the Pareto frontier (default).
    #[default]
    Balanced,
    /// Minimize energy per token (`J/tok`) within `1.35x` of fastest makespan.
    MaxEfficiency,
    /// Strict power-capped efficiency favoring NPU-only execution.
    Eco,
}

impl NpuPowerProfile {
    pub fn parse(s: &str) -> Result<Self> {
        match s.trim().to_ascii_lowercase().replace('_', "-").as_str() {
            "max-perf" | "maxperf" | "perf" | "performance" => Ok(Self::MaxPerf),
            "balanced" | "auto" | "edp" | "" => Ok(Self::Balanced),
            "max-efficiency" | "maxefficiency" | "efficiency" | "eff" => Ok(Self::MaxEfficiency),
            "eco" | "power-saver" | "battery" | "low-power" => Ok(Self::Eco),
            other => Err(CoreError::CacheError(format!(
                "unsupported npu power-profile '{other}' (expected max-perf, balanced, max-efficiency, or eco)"
            ))),
        }
    }

    pub const fn as_str(self) -> &'static str {
        match self {
            Self::MaxPerf => "max-perf",
            Self::Balanced => "balanced",
            Self::MaxEfficiency => "max-efficiency",
            Self::Eco => "eco",
        }
    }
}

/// Silicon vendor of the detected on-die NPU.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default, Serialize, Deserialize)]
#[serde(rename_all = "kebab-case")]
pub enum NpuVendor {
    #[default]
    None,
    #[serde(rename = "qualcomm", alias = "qualcomm-hexagon")]
    QualcommHexagon,
    #[serde(rename = "amd", alias = "amd-xdna")]
    AmdXdna,
    #[serde(rename = "intel", alias = "intel-npu")]
    IntelNpu,
    #[serde(rename = "apple", alias = "apple-ane")]
    AppleAne,
}

impl NpuVendor {
    /// Parse vendor override from CLI/config (`"auto"` -> `Ok(None)`).
    pub fn parse(s: &str) -> Result<Option<Self>> {
        match s.to_ascii_lowercase().as_str() {
            "auto" | "any" => Ok(None),
            "qualcomm" | "hexagon" | "qnn" => Ok(Some(Self::QualcommHexagon)),
            "amd" | "xdna" | "xdna2" => Ok(Some(Self::AmdXdna)),
            "intel" | "ivpu" | "openvino" => Ok(Some(Self::IntelNpu)),
            "apple" | "ane" | "coreml" => Ok(Some(Self::AppleAne)),
            other => Err(CoreError::CacheError(format!(
                "unsupported npu-vendor '{other}' (expected auto, qualcomm, amd, intel, or apple)"
            ))),
        }
    }

    pub const fn as_str(self) -> &'static str {
        match self {
            Self::None => "none",
            Self::QualcommHexagon => "qualcomm",
            Self::AmdXdna => "amd",
            Self::IntelNpu => "intel",
            Self::AppleAne => "apple",
        }
    }
}

/// Runtime backend used to drive the NPU.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default, Serialize, Deserialize)]
#[serde(rename_all = "kebab-case")]
pub enum NpuBackendKind {
    #[default]
    None,
    QualcommQnnHtp,
    WindowsMlQnn,
    AmdXdnaIoctl,
    AmdXrt,
    IntelLevelZero,
    IntelOpenVino,
    AppleCoreMl,
    Reference,
}

/// Zero-copy shared-memory interop mechanism between GPU/CPU and NPU on UMA.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default, Serialize, Deserialize)]
#[serde(rename_all = "kebab-case")]
pub enum NpuZeroCopyKind {
    #[default]
    None,
    FastRpcSharedMem,
    DmaBufSva,
    LevelZeroUsm,
    IoSurface,
}

const GIB: u64 = 1024 * 1024 * 1024;

fn default_true() -> bool {
    true
}

/// Configuration for automatic NPU offloading, speculative drafting, and background compilation caching.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(default)]
pub struct NpuOffloadConfig {
    pub mode: NpuMode,
    /// Optional explicit NPU vendor preference (`None` = select highest-capacity available NPU).
    pub preferred_vendor: Option<NpuVendor>,
    /// Optional small GGUF / shard draft model path for heterogeneous speculative decoding.
    pub draft_model: Option<PathBuf>,
    /// Optional HTTP OpenAI-compatible external NPU drafter endpoint (e.g. FastFlowLM on XDNA 2).
    pub draft_url: Option<String>,
    /// Number of speculative tokens proposed per step (clamped to `1..=16`).
    pub draft_tokens: usize,
    /// Maximum batch size used by an attached draft engine (`1..=64`).
    pub draft_max_batch: usize,
    /// Pipeline NPU speculative draft lookahead concurrently with GPU verification / RDMA bubbles.
    #[serde(default = "default_true")]
    pub async_draft: bool,
    /// N-gram window length for fallback prompt-lookup drafting (`1..=8`).
    pub ngram_n: usize,
    /// Minimum batch size (`M`) before prefill matmul offload is considered (`>= 16`).
    pub prefill_min_batch: usize,
    /// Allow concurrent GPU||NPU branch splitting during prefill (`Gate`||`Up`, `Routed MoE`||`Shared Expert`).
    #[serde(default = "default_true")]
    pub parallel_split: bool,
    /// Optional explicit count of layers kept in non-WDDM host RAM for NPU/hybrid overflow execution.
    pub wddm_overflow_layers: Option<usize>,
    /// Minimum predicted `t_gpu / t_npu` speedup ratio required in `Auto`/`Hybrid` mode (`1.0..=5.0`).
    pub min_speedup_ratio: f64,
    /// Trip NPU circuit breaker after this many consecutive runtime fallbacks (`0` = disabled).
    pub max_consecutive_fallbacks: u32,
    /// Maximum concurrent NPU offload dispatches (`1..=8`).
    pub max_concurrent_jobs: usize,
    /// Optional directory for compiled NPU artifacts and calibration files.
    pub cache_dir: Option<PathBuf>,
    /// Maximum on-disk byte budget for `.dubu-npu` compiled artifacts before LRU eviction.
    pub max_cache_bytes: u64,
    /// Block startup until NPU artifact compilation completes (false = GPU serves immediately).
    pub wait_compile: bool,
    /// Optional hard RAM ceiling for NPU weights and scratch buffers.
    pub max_npu_ram_bytes: Option<u64>,
    /// Power-performance Pareto operating point (`max-perf`, `balanced`, `max-efficiency`, `eco`).
    #[serde(default)]
    pub power_profile: NpuPowerProfile,
    /// Optional explicit package/accelerator power cap in Watts.
    #[serde(default)]
    pub power_budget_watts: Option<f64>,
    /// Bounded load-time weight prewarm budget in milliseconds (`0` disables auto prewarm).
    #[serde(default)]
    pub prewarm_budget_ms: u64,
}

impl Default for NpuOffloadConfig {
    fn default() -> Self {
        Self {
            mode: NpuMode::Auto,
            preferred_vendor: None,
            draft_model: None,
            draft_url: None,
            draft_tokens: 4,
            draft_max_batch: 16,
            async_draft: true,
            ngram_n: 3,
            prefill_min_batch: 64,
            parallel_split: true,
            wddm_overflow_layers: None,
            min_speedup_ratio: 1.10,
            max_consecutive_fallbacks: 3,
            max_concurrent_jobs: 1,
            cache_dir: None,
            max_cache_bytes: 2 * GIB,
            wait_compile: false,
            max_npu_ram_bytes: None,
            power_profile: NpuPowerProfile::Balanced,
            power_budget_watts: None,
            prewarm_budget_ms: 0,
        }
    }
}

impl NpuOffloadConfig {
    /// Derive hardware-tuned NPU defaults for the host GPU/NPU topology and physical RAM tier.
    pub fn for_hardware(gpu: &DeviceProfile, npu: &NpuCapability, system_ram_bytes: u64) -> Self {
        let max_cache_bytes = if system_ram_bytes >= 64 * GIB {
            8 * GIB
        } else if system_ram_bytes >= 32 * GIB {
            4 * GIB
        } else {
            2 * GIB
        };
        let default_npu_ram = if system_ram_bytes >= 64 * GIB {
            Some(4 * GIB)
        } else if system_ram_bytes >= 32 * GIB {
            Some(2 * GIB)
        } else {
            Some(GIB)
        };

        let (prefill_min_batch, draft_tokens, max_concurrent_jobs) = if !npu.available {
            if gpu.is_high_throughput_gpu() {
                (128, 4, 1)
            } else {
                (64, 4, 1)
            }
        } else {
            match npu.vendor {
                NpuVendor::QualcommHexagon => {
                    if npu.estimated_tops >= 70.0 {
                        // Hexagon V81 (Snapdragon X2 Elite 80 TOPS) beats Adreno prefill earlier.
                        (32, 5, 1)
                    } else {
                        (64, 4, 1)
                    }
                }
                NpuVendor::AmdXdna => {
                    if npu.estimated_tops >= 40.0 {
                        // XDNA 2 multi-column AIE-ML array alongside high-CU RDNA 3.5 iGPU.
                        (128, 4, 2)
                    } else {
                        (64, 4, 1)
                    }
                }
                NpuVendor::IntelNpu => {
                    if npu.estimated_tops >= 40.0 {
                        // Lunar Lake / Panther Lake (NPU 4000 / 5000).
                        (64, 4, 1)
                    } else {
                        // Meteor Lake / Arrow Lake (NPU 3720).
                        (128, 3, 1)
                    }
                }
                NpuVendor::AppleAne => (64, 4, 1),
                NpuVendor::None => (64, 4, 1),
            }
        };

        Self {
            mode: NpuMode::Auto,
            preferred_vendor: None,
            draft_model: None,
            draft_url: None,
            draft_tokens,
            draft_max_batch: 16,
            async_draft: true,
            ngram_n: 3,
            prefill_min_batch,
            parallel_split: true,
            wddm_overflow_layers: None,
            min_speedup_ratio: 1.10,
            max_consecutive_fallbacks: 3,
            max_concurrent_jobs,
            cache_dir: None,
            max_cache_bytes,
            wait_compile: false,
            max_npu_ram_bytes: default_npu_ram,
            power_profile: NpuPowerProfile::Balanced,
            power_budget_watts: None,
            prewarm_budget_ms: 0,
        }
    }

    pub fn effective_draft_tokens(&self) -> usize {
        self.draft_tokens.clamp(1, 16)
    }

    pub fn effective_draft_max_batch(&self) -> usize {
        self.draft_max_batch.clamp(1, 64)
    }

    pub fn effective_ngram_n(&self) -> usize {
        self.ngram_n.clamp(1, 8)
    }

    pub fn effective_prefill_min_batch(&self) -> usize {
        self.prefill_min_batch.max(16)
    }

    pub fn effective_min_speedup_ratio(&self) -> f64 {
        if self.min_speedup_ratio.is_finite() {
            self.min_speedup_ratio.clamp(1.0, 5.0)
        } else {
            1.10
        }
    }

    pub fn effective_max_concurrent_jobs(&self) -> usize {
        self.max_concurrent_jobs.clamp(1, 8)
    }
}

/// Probed hardware and runtime capabilities of the host NPU.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct NpuCapability {
    pub available: bool,
    pub vendor: NpuVendor,
    pub backend: NpuBackendKind,
    pub device_name: String,
    pub arch_id: String,
    pub estimated_tops: f64,
    pub supported_dtypes: Vec<DType>,
    pub supports_raw_gemm: bool,
    pub supports_stateful_kv: bool,
    pub zero_copy: NpuZeroCopyKind,
    pub runtime_path: Option<PathBuf>,
    pub unavailable_reason: Option<String>,
    pub fingerprint: String,
}

impl NpuCapability {
    pub fn unavailable(reason: impl Into<String>) -> Self {
        Self {
            available: false,
            vendor: NpuVendor::None,
            backend: NpuBackendKind::None,
            device_name: "none".to_owned(),
            arch_id: "none".to_owned(),
            estimated_tops: 0.0,
            supported_dtypes: Vec::new(),
            supports_raw_gemm: false,
            supports_stateful_kv: false,
            zero_copy: NpuZeroCopyKind::None,
            runtime_path: None,
            unavailable_reason: Some(reason.into()),
            fingerprint: "unavailable".to_owned(),
        }
    }
}

/// Calibrated GPU vs NPU crossover cost model for a specific UMA hardware fingerprint.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct NpuCalibration {
    pub hardware_fingerprint: String,
    pub gpu_prefill_gflops: f64,
    pub npu_prefill_gflops: f64,
    pub handoff_overhead_us: f64,
    pub recommended_prefill_min_batch: usize,
    /// Estimated/measured GPU active power during prefill (Watts; `0.0` = unknown).
    #[serde(default)]
    pub gpu_avg_watts: f64,
    /// Estimated/measured NPU active power during prefill (Watts; `0.0` = unknown).
    #[serde(default)]
    pub npu_avg_watts: f64,
    /// Estimated/measured combined power when GPU and NPU run concurrently (Watts).
    #[serde(default)]
    pub concurrent_avg_watts: f64,
    /// Shared SoC package TDP/PPT envelope for UMA platforms (Watts; `0.0` = unbounded).
    #[serde(default)]
    pub package_tdp_watts: f64,
    /// Empirical concurrent memory/power contention factor `(0, 1]` (`1.0` = no contention).
    #[serde(default = "default_eta")]
    pub concurrent_contention_eta: f64,
}

fn default_eta() -> f64 {
    1.0
}

impl Default for NpuCalibration {
    fn default() -> Self {
        Self {
            hardware_fingerprint: "default".to_owned(),
            gpu_prefill_gflops: 1500.0,
            npu_prefill_gflops: 0.0,
            handoff_overhead_us: 250.0,
            recommended_prefill_min_batch: 64,
            gpu_avg_watts: 45.0,
            npu_avg_watts: 10.0,
            concurrent_avg_watts: 50.0,
            package_tdp_watts: 0.0,
            concurrent_contention_eta: 1.0,
        }
    }
}

impl NpuCalibration {
    /// Build a realistic baseline calibration from probed GPU and NPU profiles when no disk
    /// microbenchmark calibration has been recorded yet.
    pub fn default_for_hardware(
        gpu: &DeviceProfile,
        npu: &NpuCapability,
        prefill_min_batch: usize,
    ) -> Self {
        let gpu_prefill_gflops = match gpu.family {
            TargetFamily::AmdRdnaUma => {
                if gpu.estimated_bandwidth_gbs >= 250.0 {
                    12_000.0
                } else {
                    4_000.0
                }
            }
            TargetFamily::AmdDiscrete => 25_000.0,
            TargetFamily::NvidiaGpu => {
                if gpu.estimated_bandwidth_gbs >= 800.0 {
                    40_000.0
                } else {
                    15_000.0
                }
            }
            TargetFamily::IntelGpu => {
                if gpu.estimated_bandwidth_gbs >= 300.0 {
                    8_000.0
                } else {
                    3_000.0
                }
            }
            TargetFamily::AppleSilicon => {
                if gpu.estimated_bandwidth_gbs >= 750.0 {
                    28_000.0
                } else if gpu.estimated_bandwidth_gbs >= 400.0 {
                    14_000.0
                } else if gpu.estimated_bandwidth_gbs >= 250.0 {
                    7_000.0
                } else {
                    3_500.0
                }
            }
            TargetFamily::QualcommAdreno => {
                if !gpu.supports_cmma {
                    // Measured Adreno X2-90 wgpu tiled FP32 prefill (~135-450 GFLOP/s without CMMA).
                    450.0
                } else if gpu.estimated_bandwidth_gbs >= 200.0 {
                    3_500.0
                } else {
                    2_000.0
                }
            }
            TargetFamily::ArmMali => 1_200.0,
            TargetFamily::GenericGpu => 2_000.0,
            TargetFamily::Cpu => 250.0,
        };
        let npu_prefill_gflops = if npu.available && npu.supports_raw_gemm {
            match npu.vendor {
                NpuVendor::QualcommHexagon if npu.estimated_tops >= 70.0 => 2_200.0,
                NpuVendor::QualcommHexagon => 1_200.0,
                _ => (npu.estimated_tops * 200.0).max(500.0),
            }
        } else {
            0.0
        };
        let handoff_overhead_us = match npu.zero_copy {
            NpuZeroCopyKind::DmaBufSva => 120.0,
            NpuZeroCopyKind::IoSurface => 150.0,
            NpuZeroCopyKind::FastRpcSharedMem => 180.0,
            NpuZeroCopyKind::LevelZeroUsm => 200.0,
            NpuZeroCopyKind::None => 350.0,
        };
        let (gpu_avg_watts, npu_avg_watts, package_tdp_watts): (f64, f64, f64) = match gpu.family {
            TargetFamily::AmdRdnaUma if gpu.estimated_bandwidth_gbs >= 250.0 => (65.0, 12.0, 95.0),
            TargetFamily::AmdRdnaUma => (35.0, 10.0, 45.0),
            TargetFamily::AppleSilicon if gpu.estimated_bandwidth_gbs >= 750.0 => {
                (90.0, 6.0, 110.0)
            }
            TargetFamily::AppleSilicon if gpu.estimated_bandwidth_gbs >= 400.0 => (45.0, 5.0, 55.0),
            TargetFamily::AppleSilicon => (22.0, 4.5, 28.0),
            TargetFamily::QualcommAdreno => (25.0, 8.0, 35.0),
            TargetFamily::IntelGpu if gpu.unified_memory => (28.0, 9.0, 40.0),
            TargetFamily::IntelGpu => (150.0, 9.0, 0.0),
            TargetFamily::NvidiaGpu if gpu.unified_memory => (45.0, 0.0, 65.0),
            TargetFamily::NvidiaGpu => (200.0, 0.0, 0.0),
            TargetFamily::AmdDiscrete => (220.0, 0.0, 0.0),
            TargetFamily::ArmMali => (12.0, 4.0, 18.0),
            _ => (45.0, 10.0, 0.0),
        };
        let concurrent_avg_watts = if package_tdp_watts > 0.0 {
            (gpu_avg_watts + npu_avg_watts).min(package_tdp_watts)
        } else {
            gpu_avg_watts + npu_avg_watts
        };
        Self {
            hardware_fingerprint: npu.fingerprint.clone(),
            gpu_prefill_gflops,
            npu_prefill_gflops,
            handoff_overhead_us,
            recommended_prefill_min_batch: prefill_min_batch.max(16),
            gpu_avg_watts,
            npu_avg_watts,
            concurrent_avg_watts,
            package_tdp_watts,
            concurrent_contention_eta: 0.90,
        }
    }

    /// Returns `true` when NPU prefill execution + handoff is predicted to be at least 10% faster than GPU.
    pub fn should_offload_prefill(&self, batch: usize, rows: usize, cols: usize) -> bool {
        self.should_offload_prefill_with_margin(batch, rows, cols, 1.10)
    }

    /// Returns `true` when `t_npu * min_speedup_ratio < t_gpu` and `batch >= recommended_prefill_min_batch`.
    pub fn should_offload_prefill_with_margin(
        &self,
        batch: usize,
        rows: usize,
        cols: usize,
        min_speedup_ratio: f64,
    ) -> bool {
        if batch < self.recommended_prefill_min_batch.max(1)
            || self.npu_prefill_gflops <= 0.0
            || self.gpu_prefill_gflops <= 0.0
        {
            return false;
        }
        let ratio = if min_speedup_ratio.is_finite() {
            min_speedup_ratio.clamp(1.0, 5.0)
        } else {
            1.10
        };
        let flops = 2.0 * (batch as f64) * (rows as f64) * (cols as f64);
        let t_gpu_us = flops / (self.gpu_prefill_gflops * 1.0e3);
        let t_npu_us = (flops / (self.npu_prefill_gflops * 1.0e3)) + self.handoff_overhead_us;
        t_npu_us * ratio < t_gpu_us
    }

    pub fn load_from_file(path: &Path) -> Result<Self> {
        let text = fs::read_to_string(path).map_err(|e| {
            CoreError::CacheError(format!("read npu calibration {}: {e}", path.display()))
        })?;
        serde_json::from_str(&text).map_err(|e| {
            CoreError::CacheError(format!("parse npu calibration {}: {e}", path.display()))
        })
    }

    pub fn save_to_file(&self, path: &Path) -> Result<()> {
        if let Some(parent) = path.parent() {
            fs::create_dir_all(parent).map_err(|e| {
                CoreError::CacheError(format!("create calibration dir {}: {e}", parent.display()))
            })?;
        }
        let json = serde_json::to_string_pretty(self)
            .map_err(|e| CoreError::CacheError(format!("serialize npu calibration: {e}")))?;
        let tmp = path.with_extension("json.tmp");
        fs::write(&tmp, json).map_err(|e| {
            CoreError::CacheError(format!("write calibration temp {}: {e}", tmp.display()))
        })?;
        fs::rename(&tmp, path).map_err(|e| {
            let _ = fs::remove_file(&tmp);
            CoreError::CacheError(format!("commit calibration {}: {e}", path.display()))
        })?;
        Ok(())
    }
}

/// Snapshot of runtime NPU offload and speculative decoding telemetry.
#[derive(Debug, Clone, Default, PartialEq, Serialize, Deserialize)]
pub struct NpuRuntimeStats {
    pub backend: String,
    pub mode: NpuMode,
    pub available: bool,
    pub prefill_chunks_offloaded: u64,
    pub prefill_ms: f64,
    pub gemm_ops_offloaded: u64,
    pub draft_steps: u64,
    pub draft_tokens_proposed: u64,
    pub draft_tokens_accepted: u64,
    pub draft_ms: f64,
    pub compile_cache_hits: u64,
    pub compile_cache_misses: u64,
    pub fallback_count: u64,
    pub fallback_reason: Option<String>,
    #[serde(default)]
    pub circuit_open: bool,
    #[serde(default)]
    pub active_jobs: usize,
    #[serde(default)]
    pub concurrent_branch_ops: u64,
    #[serde(default)]
    pub shared_expert_ops: u64,
    #[serde(default)]
    pub overflow_layer_ops: u64,
    #[serde(default)]
    pub npu_measured_gflops: f64,
    #[serde(default)]
    pub zero_copy_ops: u64,
    #[serde(default)]
    pub quant_ops: u64,
    #[serde(default)]
    pub fused_ffn_ops: u64,
    #[serde(default)]
    pub cpu_moe_ops: u64,
    #[serde(default)]
    pub pack_us: u64,
    #[serde(default)]
    pub handoff_us: u64,
    #[serde(default)]
    pub exec_us: u64,
    #[serde(default)]
    pub unpack_us: u64,
    #[serde(default)]
    pub avg_power_watts: f64,
    #[serde(default)]
    pub energy_mj_total: f64,
    #[serde(default)]
    pub power_profile: NpuPowerProfile,
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn npu_mode_parse_roundtrip() {
        for mode in [
            NpuMode::Auto,
            NpuMode::Off,
            NpuMode::Draft,
            NpuMode::Prefill,
            NpuMode::Hybrid,
            NpuMode::Eco,
        ] {
            let parsed = NpuMode::parse(mode.as_str()).unwrap();
            assert_eq!(parsed, mode);
        }
        assert_eq!(NpuMode::parse("disabled").unwrap(), NpuMode::Off);
        assert!(NpuMode::parse("bogus").is_err());
    }

    #[test]
    fn npu_calibration_cost_model_respects_handoff_and_margin() {
        let cal = NpuCalibration {
            hardware_fingerprint: "test-x2e".into(),
            gpu_prefill_gflops: 2000.0,
            npu_prefill_gflops: 8000.0,
            handoff_overhead_us: 300.0,
            recommended_prefill_min_batch: 64,
            ..NpuCalibration::default()
        };
        // Below minimum batch -> never offload.
        assert!(!cal.should_offload_prefill(32, 4096, 4096));
        // Tiny matrix where 300us handoff dominates GPU time -> do not offload.
        assert!(!cal.should_offload_prefill(64, 64, 64));
        // Large prefill GEMM where 4x higher NPU compute easily beats 300us handoff -> offload.
        assert!(cal.should_offload_prefill(128, 4096, 4096));

        // Calibration roundtrip on disk.
        let path = std::env::temp_dir().join("dubu_core_npu_cal_test.json");
        cal.save_to_file(&path).unwrap();
        let loaded = NpuCalibration::load_from_file(&path).unwrap();
        assert_eq!(loaded, cal);
        let _ = fs::remove_file(&path);
    }

    #[test]
    fn npu_config_clamps_and_serializes() {
        let cfg = NpuOffloadConfig {
            draft_tokens: 99,
            prefill_min_batch: 4,
            draft_url: Some("http://127.0.0.1:52625".into()),
            wddm_overflow_layers: Some(6),
            ..NpuOffloadConfig::default()
        };
        assert_eq!(cfg.effective_draft_tokens(), 16);
        assert_eq!(cfg.effective_prefill_min_batch(), 16);
        assert!(cfg.parallel_split);
        assert!(cfg.async_draft);
        let json = serde_json::to_string(&cfg).unwrap();
        let round: NpuOffloadConfig = serde_json::from_str(&json).unwrap();
        assert_eq!(round, cfg);

        // Legacy minimal JSON still deserializes with safe defaults.
        let legacy: NpuOffloadConfig = serde_json::from_str(r#"{"mode":"auto"}"#).unwrap();
        assert!(legacy.parallel_split);
        assert!(legacy.async_draft);
        assert_eq!(legacy.draft_url, None);
    }

    #[test]
    fn win01_hexagon_v81_calibration_offloads_prefill() {
        let gpu = DeviceProfile::detect(
            "Qualcomm(R) Adreno(TM) X2-90 GPU",
            "wgpu",
            64,
            32768,
            false,
            true,
        );
        let npu = NpuCapability {
            available: true,
            vendor: NpuVendor::QualcommHexagon,
            backend: NpuBackendKind::QualcommQnnHtp,
            device_name: "Qualcomm Hexagon NPU (V81)".into(),
            arch_id: "hexagon-v81".into(),
            estimated_tops: 80.0,
            supported_dtypes: vec![DType::F16, DType::Q8_0, DType::Q4_0],
            supports_raw_gemm: true,
            supports_stateful_kv: true,
            zero_copy: NpuZeroCopyKind::FastRpcSharedMem,
            runtime_path: None,
            unavailable_reason: None,
            fingerprint: "v81".into(),
        };
        let cal = NpuCalibration::default_for_hardware(&gpu, &npu, 32);
        assert_eq!(cal.gpu_prefill_gflops, 450.0);
        assert_eq!(cal.npu_prefill_gflops, 2_200.0);
        assert!(cal.should_offload_prefill(64, 4096, 4096));
        assert!(!cal.should_offload_prefill(16, 4096, 4096));
    }
}
