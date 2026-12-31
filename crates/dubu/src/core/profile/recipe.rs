use std::collections::{BTreeMap, HashSet};

use serde::{Deserialize, Serialize};

use crate::core::dtype::{CoreError, Result};
use crate::core::profile::{ArchGen, DeviceProfile, HardwareCapabilities, TargetFamily};

const GIB: u64 = 1024 * 1024 * 1024;

/// Row-Quad prefill WMMA dispatch policy across `.dubu` formats.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default, Serialize, Deserialize)]
#[serde(rename_all = "kebab-case")]
pub enum RqWmmaPolicy {
    /// Use the hardware-tuned default (currently `Hybrid` on Wave32 RDNA/CUDA, `Fp16Only` elsewhere).
    #[default]
    Auto,
    /// FP16 WMMA for `DQ5`/`DQ6` at `batch >= 192` and INT8 WMMA for `DQ2`/`DQ3X`/`DQ4`/`U8H`.
    Hybrid,
    /// Force CubeCL FP16 WMMA across all Row-Quad formats.
    Fp16Only,
    /// Force INT8 WMMA across all Row-Quad formats (including `DQ5`/`DQ6` at `batch >= 192`).
    Int8All,
}

impl RqWmmaPolicy {
    pub const fn as_u64(self) -> u64 {
        match self {
            Self::Auto => 0,
            Self::Hybrid => 1,
            Self::Fp16Only => 2,
            Self::Int8All => 3,
        }
    }

    pub const fn from_u64(bits: u64) -> Self {
        match bits & 0b11 {
            1 => Self::Hybrid,
            2 => Self::Fp16Only,
            3 => Self::Int8All,
            _ => Self::Auto,
        }
    }

    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Auto => "auto",
            Self::Hybrid => "hybrid",
            Self::Fp16Only => "fp16-only",
            Self::Int8All => "int8-all",
        }
    }
}

/// Dense `B=1` HIPRTC `sdot4` GEMV selection policy.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default, Serialize, Deserialize)]
#[serde(rename_all = "kebab-case")]
pub enum HiprtcGemvPolicy {
    /// Default-on for verified winners (`DQ3X`, fused `B=1` GeGLU, narrow rows); shape-guarded otherwise.
    #[default]
    Auto,
    /// Force HIPRTC `sdot4` GEMV across all supported formats (`UProg24`, `U2`/`U3`, `DQ3X`, etc.).
    ForceOn,
    /// Disable HIPRTC GEMV and outlier-add fast paths (fallback to CubeCL kernels).
    Off,
}

impl HiprtcGemvPolicy {
    pub const fn as_u64(self) -> u64 {
        match self {
            Self::Auto => 0,
            Self::ForceOn => 1,
            Self::Off => 2,
        }
    }

    pub const fn from_u64(bits: u64) -> Self {
        match bits & 0b11 {
            1 => Self::ForceOn,
            2 => Self::Off,
            _ => Self::Auto,
        }
    }

    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Auto => "auto",
            Self::ForceOn => "force-on",
            Self::Off => "off",
        }
    }
}

/// How the active [`ExecutionRecipe`] was selected.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default, Serialize, Deserialize)]
#[serde(rename_all = "kebab-case")]
pub enum ExecutionRecipeSource {
    #[default]
    Universal,
    AutoMatched,
    Explicit,
    Custom,
}

impl ExecutionRecipeSource {
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Universal => "universal",
            Self::AutoMatched => "auto-matched",
            Self::Explicit => "explicit",
            Self::Custom => "custom",
        }
    }
}

/// Sparse recipe overrides defined under `[recipes.<name>]` in `dubu.toml`.
#[derive(Debug, Clone, Default, PartialEq, Eq, Serialize, Deserialize)]
#[serde(default, deny_unknown_fields)]
pub struct ExecutionRecipeOverride {
    pub extends: Option<String>,
    pub summary: Option<String>,
    pub gpu_graph: Option<bool>,
    pub rq_wmma: Option<RqWmmaPolicy>,
    pub q8_0_i8_wmma: Option<bool>,
    pub q8_0_t1_gate_up: Option<bool>,
    pub hiprtc_gemv: Option<HiprtcGemvPolicy>,
    pub fused_gate_up_b1: Option<bool>,
    pub coalesced_dq3x_outlier: Option<bool>,
    pub kquant_dp4a: Option<bool>,
    pub q4k_prefill_dp4a: Option<bool>,
    pub moe_supertile_wmma: Option<bool>,
    pub ssd_dense_guard: Option<bool>,
    pub reusable_hiprtc_scratch: Option<bool>,
    pub kv_dtype_hint: Option<String>,
    pub max_batch_override: Option<usize>,
    pub sync_every_n_layers: Option<usize>,
}

/// All built-in execution recipe names in stable display order.
pub const BUILTIN_EXECUTION_RECIPES: &[&str] = &[
    "universal",
    // AMD
    "strix-halo-gemma4",
    "strix-halo-moe",
    "strix-halo-muse",
    "gorgon-halo-uma",
    "amd-rdna4-discrete",
    "amd-rdna3-discrete",
    "amd-cdna-datacenter",
    "amd-ryzen-igpu",
    // NVIDIA
    "nvidia-dgx-spark",
    "nvidia-rtx-blackwell",
    "nvidia-rtx-ada",
    "nvidia-datacenter",
    "nvidia-jetson-uma",
    // Apple
    "apple-silicon-uma",
    "apple-m-ultra",
    "apple-m5-metal4",
    // Intel
    "intel-arc-discrete",
    "intel-core-ultra",
    // Qualcomm / Mobile / CPU
    "snapdragon-adreno",
    "arm-mali",
    "cpu-fallback",
    // Workload overlays
    "max-throughput",
    "low-memory",
    "long-context",
    "exact-parity",
];

// Packed `AtomicU64` hot-path flags (zero locking / env syscalls per kernel launch).
pub const RECIPE_FLAG_GPU_GRAPH: u64 = 1 << 0;
pub const RECIPE_FLAG_Q8_0_I8_WMMA: u64 = 1 << 1;
pub const RECIPE_FLAG_Q8_0_T1_GATE_UP: u64 = 1 << 2;
pub const RECIPE_FLAG_FUSED_GATE_UP_B1: u64 = 1 << 3;
pub const RECIPE_FLAG_COALESCED_DQ3X_OUTLIER: u64 = 1 << 4;
pub const RECIPE_FLAG_KQUANT_DP4A: u64 = 1 << 5;
pub const RECIPE_FLAG_Q4K_PREFILL_DP4A: u64 = 1 << 6;
pub const RECIPE_FLAG_MOE_SUPERTILE_WMMA: u64 = 1 << 7;
pub const RECIPE_FLAG_SSD_DENSE_GUARD: u64 = 1 << 8;
pub const RECIPE_FLAG_REUSABLE_HIPRTC_SCRATCH: u64 = 1 << 9;
pub const RECIPE_RQ_WMMA_SHIFT: u32 = 10;
pub const RECIPE_HIPRTC_GEMV_SHIFT: u32 = 12;
pub const RECIPE_SYNC_STRIDE_SHIFT: u32 = 14;
pub const RECIPE_SYNC_STRIDE_MASK: u64 = 0xFF;

fn contains_any(haystack: &str, needles: &[&str]) -> bool {
    needles.iter().any(|n| haystack.contains(n))
}

fn is_valid_kv_hint(raw: &str) -> bool {
    matches!(
        raw.trim().to_ascii_lowercase().as_str(),
        "f16" | "q8" | "q4" | "k4v3" | "k4v2"
    )
}

/// Resolved execution recipe combining kernel paths, graph capture, memory reuse, and batch hints.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct ExecutionRecipe {
    pub name: String,
    pub source: ExecutionRecipeSource,
    pub summary: String,
    pub gpu_graph: bool,
    pub rq_wmma: RqWmmaPolicy,
    pub q8_0_i8_wmma: bool,
    pub q8_0_t1_gate_up: bool,
    pub hiprtc_gemv: HiprtcGemvPolicy,
    pub fused_gate_up_b1: bool,
    pub coalesced_dq3x_outlier: bool,
    pub kquant_dp4a: bool,
    pub q4k_prefill_dp4a: bool,
    pub moe_supertile_wmma: bool,
    pub ssd_dense_guard: bool,
    pub reusable_hiprtc_scratch: bool,
    pub kv_dtype_hint: Option<String>,
    pub max_batch_override: Option<usize>,
    pub sync_every_n_layers: Option<usize>,
}

impl ExecutionRecipe {
    /// True if `name` is a built-in recipe or accepted backwards-compatible alias.
    pub fn is_builtin_or_alias(name: &str) -> bool {
        let norm = name.trim().to_ascii_lowercase();
        BUILTIN_EXECUTION_RECIPES.contains(&norm.as_str())
            || matches!(norm.as_str(), "nvidia-cuda" | "intel-gpu")
    }

    /// Optimized portable baseline enabled by default across all backends.
    pub fn universal(gpu: &DeviceProfile) -> Self {
        let is_adreno = gpu.family == TargetFamily::QualcommAdreno;
        let is_cpu = gpu.family == TargetFamily::Cpu;
        let is_graph_backend = matches!(gpu.backend_name.as_str(), "rocm-hip" | "cuda");
        let is_wave32_wmma = matches!(
            gpu.family,
            TargetFamily::AmdRdnaUma | TargetFamily::AmdDiscrete | TargetFamily::NvidiaGpu
        ) && gpu.plane_dim <= 32
            && gpu.supports_cmma;
        Self {
            name: "universal".to_owned(),
            source: ExecutionRecipeSource::Universal,
            summary: "Optimized portable default with universally safe fusions, reusable scratch, dense SSD guard, and graphs where supported".to_owned(),
            gpu_graph: is_graph_backend,
            rq_wmma: if is_wave32_wmma || gpu.backend_name == "rocm-hip" || gpu.backend_name == "cuda" {
                RqWmmaPolicy::Hybrid
            } else {
                RqWmmaPolicy::Fp16Only
            },
            q8_0_i8_wmma: !is_cpu && gpu.backend_name == "rocm-hip",
            q8_0_t1_gate_up: false,
            hiprtc_gemv: if gpu.backend_name == "rocm-hip" {
                HiprtcGemvPolicy::Auto
            } else {
                HiprtcGemvPolicy::Off
            },
            fused_gate_up_b1: !is_cpu,
            coalesced_dq3x_outlier: !is_cpu,
            kquant_dp4a: !is_cpu && gpu.family != TargetFamily::AppleSilicon,
            q4k_prefill_dp4a: is_adreno,
            moe_supertile_wmma: !is_cpu,
            ssd_dense_guard: true,
            reusable_hiprtc_scratch: !is_cpu,
            kv_dtype_hint: None,
            max_batch_override: None,
            sync_every_n_layers: None,
        }
    }

    /// Look up a built-in setting-specific or workload recipe by canonical name (or legacy alias).
    pub fn builtin(name: &str, gpu: &DeviceProfile) -> Option<Self> {
        let norm = name.trim().to_ascii_lowercase();
        let canonical = match norm.as_str() {
            "nvidia-cuda" => Self::select_nvidia_recipe_name(gpu),
            "intel-gpu" => {
                if gpu.unified_memory {
                    "intel-core-ultra"
                } else {
                    "intel-arc-discrete"
                }
            }
            other => other,
        };
        let mut r = Self::universal(gpu);
        match canonical {
            "universal" => {}

            // --- AMD ---
            "strix-halo-gemma4" => {
                r.name = "strix-halo-gemma4".to_owned();
                r.summary = "AMD Strix Halo (gfx1151) dense Gemma 4: HIP graphs, hybrid WMMA, fused B=1 GeGLU, coalesced DQ3X rescue, reusable scratch".to_owned();
                r.gpu_graph = true;
                r.rq_wmma = RqWmmaPolicy::Hybrid;
                r.q8_0_i8_wmma = true;
                r.hiprtc_gemv = HiprtcGemvPolicy::Auto;
                r.fused_gate_up_b1 = true;
                r.coalesced_dq3x_outlier = true;
                r.reusable_hiprtc_scratch = true;
                r.ssd_dense_guard = true;
                r.max_batch_override = Some(512);
            }
            "strix-halo-moe" => {
                r.name = "strix-halo-moe".to_owned();
                r.summary = "AMD Strix Halo (gfx1151) MoE: supertile WMMA, hybrid Row-Quad WMMA, fused B=1 activations, reusable scratch".to_owned();
                r.gpu_graph = true;
                r.rq_wmma = RqWmmaPolicy::Hybrid;
                r.q8_0_i8_wmma = true;
                r.hiprtc_gemv = HiprtcGemvPolicy::Auto;
                r.moe_supertile_wmma = true;
                r.fused_gate_up_b1 = true;
                r.coalesced_dq3x_outlier = true;
                r.reusable_hiprtc_scratch = true;
                r.ssd_dense_guard = true;
                r.max_batch_override = Some(512);
            }
            "strix-halo-muse" => {
                r.name = "strix-halo-muse".to_owned();
                r.summary = "AMD Strix Halo (gfx1151) MuseGlimmer: FP16 WMMA prefill for DQ4/DQ5/DQ6 quality and speed".to_owned();
                r.gpu_graph = true;
                r.rq_wmma = RqWmmaPolicy::Fp16Only;
                r.q8_0_i8_wmma = true;
                r.hiprtc_gemv = HiprtcGemvPolicy::Auto;
                r.fused_gate_up_b1 = true;
                r.coalesced_dq3x_outlier = true;
                r.reusable_hiprtc_scratch = true;
                r.ssd_dense_guard = true;
                r.max_batch_override = Some(512);
            }
            "gorgon-halo-uma" => {
                r.name = "gorgon-halo-uma".to_owned();
                r.summary = "AMD Gorgon Halo (gfx1152/gfx1153, 64–192 GiB LPDDR5x UMA): HIP graphs, hybrid WMMA, supertile MoE, 1024-token prefill".to_owned();
                r.gpu_graph = true;
                r.rq_wmma = RqWmmaPolicy::Hybrid;
                r.q8_0_i8_wmma = true;
                r.hiprtc_gemv = HiprtcGemvPolicy::Auto;
                r.fused_gate_up_b1 = true;
                r.coalesced_dq3x_outlier = true;
                r.moe_supertile_wmma = true;
                r.reusable_hiprtc_scratch = true;
                r.ssd_dense_guard = true;
                r.max_batch_override = Some(1024);
            }
            "amd-rdna4-discrete" => {
                r.name = "amd-rdna4-discrete".to_owned();
                r.summary = "AMD Radeon RX 9070 / RDNA 4 (gfx1200/gfx1201): Wave32 WMMA v2 hybrid, HIP graphs, 64 MiB Infinity Cache, 512-token prefill".to_owned();
                r.gpu_graph = true;
                r.rq_wmma = RqWmmaPolicy::Hybrid;
                r.q8_0_i8_wmma = true;
                r.hiprtc_gemv = HiprtcGemvPolicy::Auto;
                r.fused_gate_up_b1 = true;
                r.coalesced_dq3x_outlier = true;
                r.moe_supertile_wmma = true;
                r.reusable_hiprtc_scratch = true;
                r.ssd_dense_guard = true;
                r.max_batch_override = Some(512);
            }
            "amd-rdna3-discrete" => {
                r.name = "amd-rdna3-discrete".to_owned();
                r.summary = "AMD Radeon RX 7900 / PRO W7900 RDNA 3 (gfx1100/gfx1101): Wave32 WMMA hybrid, HIP graphs, 96 MiB Infinity Cache, 512-token prefill".to_owned();
                r.gpu_graph = true;
                r.rq_wmma = RqWmmaPolicy::Hybrid;
                r.q8_0_i8_wmma = true;
                r.hiprtc_gemv = HiprtcGemvPolicy::Auto;
                r.fused_gate_up_b1 = true;
                r.coalesced_dq3x_outlier = true;
                r.moe_supertile_wmma = true;
                r.reusable_hiprtc_scratch = true;
                r.ssd_dense_guard = true;
                r.max_batch_override = Some(512);
            }
            "amd-cdna-datacenter" => {
                r.name = "amd-cdna-datacenter".to_owned();
                r.summary = "AMD Instinct MI300X / MI325X / MI350X (gfx942/gfx950 CDNA Wave64): safe FP16 MFMA path without gfx11 Wave32 HIPRTC kernels".to_owned();
                r.gpu_graph = true;
                r.rq_wmma = RqWmmaPolicy::Fp16Only;
                r.q8_0_i8_wmma = false;
                r.q8_0_t1_gate_up = false;
                r.hiprtc_gemv = HiprtcGemvPolicy::Off;
                r.fused_gate_up_b1 = false;
                r.coalesced_dq3x_outlier = false;
                r.moe_supertile_wmma = false;
                r.reusable_hiprtc_scratch = true;
                r.ssd_dense_guard = true;
                r.max_batch_override = Some(1024);
            }
            "amd-ryzen-igpu" => {
                r.name = "amd-ryzen-igpu".to_owned();
                r.summary = "AMD Ryzen AI iGPU (Radeon 890M gfx1150 / 780M gfx1103): compact-LLC UMA hybrid WMMA with 256-token prefill cap".to_owned();
                r.gpu_graph = true;
                r.rq_wmma = RqWmmaPolicy::Hybrid;
                r.q8_0_i8_wmma = true;
                r.hiprtc_gemv = HiprtcGemvPolicy::Auto;
                r.fused_gate_up_b1 = true;
                r.coalesced_dq3x_outlier = true;
                r.moe_supertile_wmma = true;
                r.reusable_hiprtc_scratch = true;
                r.ssd_dense_guard = true;
                r.max_batch_override = Some(256);
            }

            // --- NVIDIA ---
            "nvidia-dgx-spark" => {
                r.name = "nvidia-dgx-spark".to_owned();
                r.summary = "NVIDIA DGX Spark / RTX Spark (GB10 sm_121 128 GiB LPDDR5x UMA): CUDA graphs, hybrid WMMA, FP16/BF16 Q8_0 WMMA, DP4A decode, 512-token prefill".to_owned();
                r.gpu_graph = true;
                r.rq_wmma = RqWmmaPolicy::Hybrid;
                r.q8_0_i8_wmma = false;
                r.hiprtc_gemv = HiprtcGemvPolicy::Off;
                r.kquant_dp4a = true;
                r.q4k_prefill_dp4a = false;
                r.moe_supertile_wmma = true;
                r.ssd_dense_guard = true;
                r.max_batch_override = Some(512);
                r.sync_every_n_layers = None;
            }
            "nvidia-rtx-blackwell" => {
                r.name = "nvidia-rtx-blackwell".to_owned();
                r.summary = "NVIDIA RTX 50-series Blackwell (RTX 5090/5080/5070/PRO 6000 sm_120 GDDR7): CUDA graphs, hybrid WMMA, DP4A decode, 512-token prefill".to_owned();
                r.gpu_graph = true;
                r.rq_wmma = RqWmmaPolicy::Hybrid;
                r.q8_0_i8_wmma = false;
                r.hiprtc_gemv = HiprtcGemvPolicy::Off;
                r.kquant_dp4a = true;
                r.q4k_prefill_dp4a = false;
                r.moe_supertile_wmma = true;
                r.ssd_dense_guard = true;
                r.max_batch_override = Some(512);
                r.sync_every_n_layers = None;
            }
            "nvidia-rtx-ada" => {
                r.name = "nvidia-rtx-ada".to_owned();
                r.summary = "NVIDIA RTX 40-series / L4 / L40S / T4 (sm_89/sm_75): CUDA graphs, hybrid WMMA, 16B-aligned stride, 512-token prefill".to_owned();
                r.gpu_graph = true;
                r.rq_wmma = RqWmmaPolicy::Hybrid;
                r.q8_0_i8_wmma = false;
                r.hiprtc_gemv = HiprtcGemvPolicy::Off;
                r.kquant_dp4a = true;
                r.q4k_prefill_dp4a = false;
                r.moe_supertile_wmma = true;
                r.ssd_dense_guard = true;
                r.max_batch_override = Some(512);
                r.sync_every_n_layers = None;
            }
            "nvidia-datacenter" => {
                r.name = "nvidia-datacenter".to_owned();
                r.summary = "NVIDIA Data Center (A100/H100/H200/GH200/B100/B200/B300/GB200/GB300 HBM): CUDA graphs, hybrid WMMA, 1024-token prefill".to_owned();
                r.gpu_graph = true;
                r.rq_wmma = RqWmmaPolicy::Hybrid;
                r.q8_0_i8_wmma = false;
                r.hiprtc_gemv = HiprtcGemvPolicy::Off;
                r.kquant_dp4a = true;
                r.q4k_prefill_dp4a = false;
                r.moe_supertile_wmma = true;
                r.ssd_dense_guard = true;
                r.max_batch_override = Some(1024);
                r.sync_every_n_layers = None;
            }
            "nvidia-jetson-uma" => {
                r.name = "nvidia-jetson-uma".to_owned();
                r.summary = "NVIDIA Jetson AGX Thor / Orin UMA: CUDA graphs, hybrid WMMA, DP4A decode, 256-token prefill scratch cap".to_owned();
                r.gpu_graph = true;
                r.rq_wmma = RqWmmaPolicy::Hybrid;
                r.q8_0_i8_wmma = false;
                r.hiprtc_gemv = HiprtcGemvPolicy::Off;
                r.kquant_dp4a = true;
                r.q4k_prefill_dp4a = false;
                r.moe_supertile_wmma = true;
                r.ssd_dense_guard = true;
                r.max_batch_override = Some(256);
                r.sync_every_n_layers = None;
            }

            // --- Apple Silicon ---
            "apple-silicon-uma" => {
                r.name = "apple-silicon-uma".to_owned();
                r.summary = "Apple Silicon M1–M4 Base/Pro/Max Metal-native: 8x8 CMMA FP16 prefill, model-tier microbatch, 4-layer sync pacing".to_owned();
                r.gpu_graph = false;
                r.rq_wmma = RqWmmaPolicy::Fp16Only;
                r.q8_0_i8_wmma = false;
                r.hiprtc_gemv = HiprtcGemvPolicy::Off;
                r.kquant_dp4a = false;
                r.q4k_prefill_dp4a = false;
                r.ssd_dense_guard = true;
                r.max_batch_override = None;
                r.sync_every_n_layers = Some(4);
            }
            "apple-m-ultra" => {
                r.name = "apple-m-ultra".to_owned();
                r.summary = "Apple M3/M4 Ultra (192–512 GiB UMA, 64 MiB SLC): high-throughput CMMA prefill (B=512) with 8-layer sync pacing".to_owned();
                r.gpu_graph = false;
                r.rq_wmma = RqWmmaPolicy::Fp16Only;
                r.q8_0_i8_wmma = false;
                r.hiprtc_gemv = HiprtcGemvPolicy::Off;
                r.kquant_dp4a = false;
                r.q4k_prefill_dp4a = false;
                r.ssd_dense_guard = true;
                r.max_batch_override = Some(512);
                r.sync_every_n_layers = Some(8);
            }
            "apple-m5-metal4" => {
                r.name = "apple-m5-metal4".to_owned();
                r.summary = "Apple M5 / M6 Metal 4 (cooperative_tensor GPU Neural Accelerators): RAM-tier ComputePlan batching with 8-layer sync pacing".to_owned();
                r.gpu_graph = false;
                r.rq_wmma = RqWmmaPolicy::Fp16Only;
                r.q8_0_i8_wmma = false;
                r.hiprtc_gemv = HiprtcGemvPolicy::Off;
                r.kquant_dp4a = false;
                r.q4k_prefill_dp4a = false;
                r.ssd_dense_guard = true;
                r.max_batch_override = None;
                r.sync_every_n_layers = Some(8);
            }

            // --- Intel ---
            "intel-arc-discrete" => {
                r.name = "intel-arc-discrete".to_owned();
                r.summary = "Intel Arc Discrete (B580/B570 Battlemage Xe2 & A770): Xe16 XMX 8x16 DPAS (BK=64 256t + fused SwiGLU/FWHT), 64 KiB SLM, B=256".to_owned();
                r.gpu_graph = false;
                r.rq_wmma = RqWmmaPolicy::Fp16Only;
                r.q8_0_i8_wmma = false;
                r.hiprtc_gemv = HiprtcGemvPolicy::Off;
                r.kquant_dp4a = true;
                r.q4k_prefill_dp4a = false;
                r.moe_supertile_wmma = false;
                r.ssd_dense_guard = true;
                r.max_batch_override = Some(256);
                r.sync_every_n_layers = None;
            }
            "intel-core-ultra" => {
                r.name = "intel-core-ultra".to_owned();
                r.summary = "Intel Core Ultra iGPU + NPU (Lunar Lake 140V / Panther Lake Xe3 / Arrow Lake): Xe16 UMA XMX (BK=32 128t + fused SwiGLU/FWHT), B=128–256, 8-layer sync".to_owned();
                r.gpu_graph = false;
                r.rq_wmma = RqWmmaPolicy::Fp16Only;
                r.q8_0_i8_wmma = false;
                r.hiprtc_gemv = HiprtcGemvPolicy::Off;
                r.kquant_dp4a = true;
                r.q4k_prefill_dp4a = false;
                r.moe_supertile_wmma = false;
                r.ssd_dense_guard = true;
                r.max_batch_override = Some(128);
                r.sync_every_n_layers = Some(8);
            }

            // --- Qualcomm / Mobile / CPU ---
            "snapdragon-adreno" => {
                r.name = "snapdragon-adreno".to_owned();
                r.summary = "Qualcomm Snapdragon X / X2 / X3 Adreno: Wave64 OpSDot Q4_K DP4A prefill (prefer Vulkan wgpu), GQA-4 split-KV, B=64, 16-layer sync".to_owned();
                r.gpu_graph = false;
                r.rq_wmma = RqWmmaPolicy::Fp16Only;
                r.q8_0_i8_wmma = false;
                r.hiprtc_gemv = HiprtcGemvPolicy::Off;
                r.kquant_dp4a = true;
                r.q4k_prefill_dp4a = true;
                r.moe_supertile_wmma = false;
                r.ssd_dense_guard = true;
                r.max_batch_override = Some(64);
                r.sync_every_n_layers = Some(16);
            }
            "arm-mali" => {
                r.name = "arm-mali".to_owned();
                r.summary = "ARM Mali / Immortalis (G715/G720/G925): Warp16 rpp=1 GEMV + tiled GEMM, B=64, 8-layer sync pacing".to_owned();
                r.gpu_graph = false;
                r.rq_wmma = RqWmmaPolicy::Fp16Only;
                r.q8_0_i8_wmma = false;
                r.hiprtc_gemv = HiprtcGemvPolicy::Off;
                r.kquant_dp4a = true;
                r.q4k_prefill_dp4a = false;
                r.moe_supertile_wmma = false;
                r.ssd_dense_guard = true;
                r.max_batch_override = Some(64);
                r.sync_every_n_layers = Some(8);
            }
            "cpu-fallback" => {
                r.name = "cpu-fallback".to_owned();
                r.summary = "CPU runtime (x86_64 AVX-512/AVX2 & aarch64 NEON/SME): portable CubeCL CPU kernels, Q8 KV hint, B=32".to_owned();
                r.gpu_graph = false;
                r.rq_wmma = RqWmmaPolicy::Fp16Only;
                r.q8_0_i8_wmma = false;
                r.q8_0_t1_gate_up = false;
                r.hiprtc_gemv = HiprtcGemvPolicy::Off;
                r.fused_gate_up_b1 = false;
                r.coalesced_dq3x_outlier = false;
                r.kquant_dp4a = false;
                r.q4k_prefill_dp4a = false;
                r.moe_supertile_wmma = false;
                r.ssd_dense_guard = true;
                r.reusable_hiprtc_scratch = false;
                r.kv_dtype_hint = Some("q8".to_owned());
                r.max_batch_override = Some(32);
                r.sync_every_n_layers = None;
            }

            // --- Workload overlays ---
            "max-throughput" => {
                r.name = "max-throughput".to_owned();
                r.summary = "Aggressive throughput recipe enabling supported fusions and backend-safe fast paths".to_owned();
                let is_cdna = gpu.arch_gen.is_some_and(ArchGen::is_amd_cdna);
                let is_hip_rdna = gpu.backend_name == "rocm-hip"
                    && matches!(
                        gpu.family,
                        TargetFamily::AmdRdnaUma | TargetFamily::AmdDiscrete
                    )
                    && !is_cdna;
                r.gpu_graph = matches!(gpu.backend_name.as_str(), "cuda" | "rocm-hip");
                r.rq_wmma = if is_hip_rdna {
                    RqWmmaPolicy::Hybrid
                } else {
                    RqWmmaPolicy::Fp16Only
                };
                r.q8_0_i8_wmma = is_hip_rdna;
                r.hiprtc_gemv = if is_hip_rdna {
                    HiprtcGemvPolicy::ForceOn
                } else {
                    HiprtcGemvPolicy::Off
                };
                r.fused_gate_up_b1 = true;
                r.coalesced_dq3x_outlier = is_hip_rdna;
                r.kquant_dp4a = gpu.backend_name != "cpu";
                r.moe_supertile_wmma = is_hip_rdna;
                r.reusable_hiprtc_scratch = is_hip_rdna;
            }
            "low-memory" => {
                r.name = "low-memory".to_owned();
                r.summary = "Minimal UMA/VRAM footprint recipe preferring rotated Q4 KV cache, 128-token prefill scratch, and strict dense SSD guard".to_owned();
                r.kv_dtype_hint = Some("q4".to_owned());
                r.max_batch_override = Some(128);
                r.ssd_dense_guard = true;
                r.reusable_hiprtc_scratch = true;
            }
            "long-context" => {
                r.name = "long-context".to_owned();
                r.summary = "Extended-context recipe pairing rotated Q4 KV compression (Q8 fallback) with bounded 256-token prefill scratch".to_owned();
                r.kv_dtype_hint = Some("q4".to_owned());
                r.max_batch_override = Some(256);
                r.ssd_dense_guard = true;
                r.reusable_hiprtc_scratch = true;
            }
            "exact-parity" => {
                r.name = "exact-parity".to_owned();
                r.summary = "Reference CubeCL fallback recipe disabling graphs, INT8 WMMA, and HIPRTC fusions for parity verification".to_owned();
                r.gpu_graph = false;
                r.rq_wmma = RqWmmaPolicy::Fp16Only;
                r.q8_0_i8_wmma = false;
                r.q8_0_t1_gate_up = false;
                r.hiprtc_gemv = HiprtcGemvPolicy::Off;
                r.fused_gate_up_b1 = false;
                r.coalesced_dq3x_outlier = false;
                r.moe_supertile_wmma = false;
            }
            _ => return None,
        }
        Some(r)
    }

    /// Derive a capability-first [`ExecutionRecipe`] directly from [`HardwareCapabilities`]
    /// so unseen future GPUs auto-tune cleanly from roofline + LDS limits without SKU tables.
    pub fn from_capabilities(caps: &HardwareCapabilities, gpu: &DeviceProfile) -> Self {
        let mut r = Self::universal(gpu);
        r.name = "universal".to_owned();
        r.source = ExecutionRecipeSource::Universal;
        r.gpu_graph = caps.derive_gpu_graph();
        r.rq_wmma = caps.derive_rq_wmma_policy();
        r.q8_0_i8_wmma = gpu.backend_name == "rocm-hip"
            && !caps.arch_gen.is_some_and(ArchGen::is_amd_cdna)
            && caps.plane_dim <= 32;
        r.hiprtc_gemv = if gpu.backend_name == "rocm-hip"
            && !caps.arch_gen.is_some_and(ArchGen::is_amd_cdna)
            && caps.plane_dim <= 32
        {
            HiprtcGemvPolicy::Auto
        } else {
            HiprtcGemvPolicy::Off
        };
        r.kquant_dp4a = caps.plane_dim > 1 && gpu.family != TargetFamily::AppleSilicon;
        r.q4k_prefill_dp4a = gpu.family == TargetFamily::QualcommAdreno;
        r.ssd_dense_guard = true;
        if caps.allocatable_bytes > 0 {
            let approx_sys_ram = (caps.allocatable_bytes as f64 / 0.85) as u64;
            r.max_batch_override = Some(caps.derive_prefill_batch_cap(approx_sys_ram));
        }
        r.sync_every_n_layers = gpu.periodic_batch_sync_stride();
        r
    }

    fn select_nvidia_recipe_name(gpu: &DeviceProfile) -> &'static str {
        let lower = gpu.name.to_ascii_lowercase();
        if contains_any(&lower, &["gb10", "dgx spark", "rtx spark"]) {
            return "nvidia-dgx-spark";
        }
        if contains_any(&lower, &["jetson", "orin", "thor", "tegra"]) {
            return "nvidia-jetson-uma";
        }
        if contains_any(
            &lower,
            &[
                "a100", "h100", "h200", "b100", "b200", "b300", "gb200", "gb300", "gh200", "gr200",
                "v100", "a10", "a30", "a40",
            ],
        ) {
            return "nvidia-datacenter";
        }
        // Forward-compatible numeric SM generation matching (`sm_120`, `sm_121`, `sm_130+` Rubin).
        if let Some(ArchGen::NvidiaSm(sm)) = gpu.arch_gen {
            return if sm >= 130 {
                if gpu.unified_memory || gpu.estimated_bandwidth_gbs >= 2000.0 {
                    "nvidia-datacenter"
                } else {
                    "nvidia-rtx-blackwell"
                }
            } else if sm == 121 && gpu.unified_memory {
                "nvidia-dgx-spark"
            } else if sm >= 120 {
                if gpu.unified_memory {
                    "nvidia-dgx-spark"
                } else {
                    "nvidia-rtx-blackwell"
                }
            } else if sm == 110 || sm == 87 {
                "nvidia-jetson-uma"
            } else if sm >= 90 || sm == 80 {
                "nvidia-datacenter"
            } else {
                "nvidia-rtx-ada"
            };
        }
        if gpu.unified_memory {
            "nvidia-dgx-spark"
        } else if gpu.estimated_bandwidth_gbs >= 1800.0 {
            "nvidia-datacenter"
        } else {
            "nvidia-rtx-ada"
        }
    }

    /// Select the best built-in recipe name for `"auto"` using forward-compatible numeric ISA
    /// generations (`ArchGen`) first, with SKU names as optional refinements.
    fn select_auto_recipe_name(
        gpu: &DeviceProfile,
        system_ram_bytes: u64,
        arch_name: &str,
        is_moe: bool,
    ) -> Option<&'static str> {
        let lower = gpu.name.to_ascii_lowercase();
        let backend = gpu.backend_name.to_ascii_lowercase();
        match gpu.family {
            TargetFamily::AmdRdnaUma => {
                if matches!(gpu.arch_gen, Some(ArchGen::AmdGfx(g)) if g >= 1152)
                    || contains_any(&lower, &["gorgon", "gfx1152", "gfx1153"])
                {
                    Some("gorgon-halo-uma")
                } else if matches!(gpu.arch_gen, Some(ArchGen::AmdGfx(1151)))
                    || contains_any(
                        &lower,
                        &["gfx1151", "8060s", "8050s", "8040s", "strix halo"],
                    )
                {
                    if backend == "rocm-hip" {
                        if arch_name.eq_ignore_ascii_case("Gemma4") && !is_moe {
                            Some("strix-halo-gemma4")
                        } else if arch_name.eq_ignore_ascii_case("MuseGlimmer") {
                            Some("strix-halo-muse")
                        } else if is_moe {
                            Some("strix-halo-moe")
                        } else {
                            None
                        }
                    } else {
                        None
                    }
                } else {
                    Some("amd-ryzen-igpu")
                }
            }
            TargetFamily::AmdDiscrete => {
                if gpu.arch_gen.is_some_and(ArchGen::is_amd_cdna)
                    || contains_any(&lower, &["mi355", "mi350", "mi325", "mi300", "instinct"])
                {
                    Some("amd-cdna-datacenter")
                } else if gpu.arch_gen.is_some_and(ArchGen::is_amd_rdna4_plus)
                    || contains_any(&lower, &["rx 9", "9070", "9060", "r9700"])
                {
                    Some("amd-rdna4-discrete")
                } else {
                    Some("amd-rdna3-discrete")
                }
            }
            TargetFamily::NvidiaGpu => Some(Self::select_nvidia_recipe_name(gpu)),
            TargetFamily::AppleSilicon => {
                if gpu.is_apple_m5_plus() {
                    Some("apple-m5-metal4")
                } else if lower.contains("ultra") || system_ram_bytes >= 192 * GIB {
                    Some("apple-m-ultra")
                } else {
                    Some("apple-silicon-uma")
                }
            }
            TargetFamily::IntelGpu => {
                if gpu.unified_memory {
                    Some("intel-core-ultra")
                } else {
                    Some("intel-arc-discrete")
                }
            }
            TargetFamily::QualcommAdreno => Some("snapdragon-adreno"),
            TargetFamily::ArmMali => Some("arm-mali"),
            TargetFamily::Cpu => Some("cpu-fallback"),
            TargetFamily::GenericGpu => None,
        }
    }

    fn resolve_auto(
        gpu: &DeviceProfile,
        system_ram_bytes: u64,
        arch_name: &str,
        is_moe: bool,
    ) -> Self {
        match Self::select_auto_recipe_name(gpu, system_ram_bytes, arch_name, is_moe) {
            Some(name) => {
                let mut r = Self::builtin(name, gpu).unwrap_or_else(|| Self::universal(gpu));
                r.source = ExecutionRecipeSource::AutoMatched;
                // Adjust RAM-tier batch hint for UMA targets when host RAM is known.
                if system_ram_bytes > 0 {
                    match r.name.as_str() {
                        "gorgon-halo-uma" => {
                            r.max_batch_override = Some(if system_ram_bytes >= 192 * GIB {
                                1536
                            } else if system_ram_bytes <= 64 * GIB {
                                512
                            } else {
                                1024
                            });
                            if arch_name.eq_ignore_ascii_case("MuseGlimmer") {
                                r.rq_wmma = RqWmmaPolicy::Fp16Only;
                            }
                        }
                        "amd-ryzen-igpu" if system_ram_bytes <= 24 * GIB => {
                            r.max_batch_override = Some(128);
                        }
                        "intel-core-ultra" if system_ram_bytes >= 64 * GIB => {
                            r.max_batch_override = Some(256);
                        }
                        _ => {}
                    }
                }
                // Muse-Glimmer hits a Q8_1 drift basin on AMD RDNA3/RDNA4/Ryzen iGPU/Strix/Gorgon;
                // force FP16 WMMA regardless of RAM tier.
                if arch_name.eq_ignore_ascii_case("MuseGlimmer")
                    && matches!(
                        gpu.family,
                        TargetFamily::AmdRdnaUma | TargetFamily::AmdDiscrete
                    )
                {
                    r.rq_wmma = RqWmmaPolicy::Fp16Only;
                }
                r
            }
            None => Self::universal(gpu),
        }
    }

    /// Resolve a recipe from `"auto"` (or empty), a custom `[recipes.<name>]` table, or a built-in name.
    pub fn resolve(
        requested: &str,
        gpu: &DeviceProfile,
        arch_name: &str,
        is_moe: bool,
        custom: &BTreeMap<String, ExecutionRecipeOverride>,
    ) -> Result<Self> {
        Self::resolve_for_host(requested, gpu, 0, arch_name, is_moe, custom)
    }

    /// Resolve a recipe using full host context `(gpu, system_ram_bytes, arch_name, is_moe)`.
    pub fn resolve_for_host(
        requested: &str,
        gpu: &DeviceProfile,
        system_ram_bytes: u64,
        arch_name: &str,
        is_moe: bool,
        custom: &BTreeMap<String, ExecutionRecipeOverride>,
    ) -> Result<Self> {
        let mut visiting = HashSet::new();
        Self::resolve_inner(
            requested,
            gpu,
            system_ram_bytes,
            arch_name,
            is_moe,
            custom,
            &mut visiting,
        )
    }

    fn resolve_inner(
        requested: &str,
        gpu: &DeviceProfile,
        system_ram_bytes: u64,
        arch_name: &str,
        is_moe: bool,
        custom: &BTreeMap<String, ExecutionRecipeOverride>,
        visiting: &mut HashSet<String>,
    ) -> Result<Self> {
        let norm = requested.trim().to_ascii_lowercase();
        if norm.is_empty() || norm == "auto" {
            return Ok(Self::resolve_auto(gpu, system_ram_bytes, arch_name, is_moe));
        }

        if let Some(ov) = custom.get(&norm).or_else(|| {
            custom
                .iter()
                .find(|(k, _)| k.eq_ignore_ascii_case(&norm))
                .map(|(_, v)| v)
        }) {
            if !visiting.insert(norm.clone()) {
                return Err(CoreError::CacheError(format!(
                    "cyclic recipe inheritance detected involving '{norm}'"
                )));
            }
            let base_name = ov
                .extends
                .as_deref()
                .map(str::trim)
                .filter(|s| !s.is_empty())
                .unwrap_or("universal");
            let mut r = if base_name.eq_ignore_ascii_case("auto") {
                Self::resolve_auto(gpu, system_ram_bytes, arch_name, is_moe)
            } else if custom.keys().any(|k| k.eq_ignore_ascii_case(base_name)) {
                Self::resolve_inner(
                    base_name,
                    gpu,
                    system_ram_bytes,
                    arch_name,
                    is_moe,
                    custom,
                    visiting,
                )?
            } else {
                Self::builtin(base_name, gpu).ok_or_else(|| {
                    CoreError::CacheError(format!(
                        "custom recipe '{norm}' extends unknown recipe '{base_name}' (valid built-ins: auto, {})",
                        BUILTIN_EXECUTION_RECIPES.join(", ")
                    ))
                })?
            };
            visiting.remove(&norm);
            r.name = norm;
            r.source = ExecutionRecipeSource::Custom;
            r.apply_override(ov);
            return Ok(r);
        }

        if let Some(mut r) = Self::builtin(&norm, gpu) {
            r.source = ExecutionRecipeSource::Explicit;
            return Ok(r);
        }

        Err(CoreError::CacheError(format!(
            "unknown execution recipe '{requested}' (expected auto, {}, or a custom [recipes.<name>] entry)",
            BUILTIN_EXECUTION_RECIPES.join(", ")
        )))
    }

    /// Validate `engine.recipe` and all `[recipes.<name>]` inheritance/override entries.
    pub fn validate_config(
        requested: &str,
        custom: &BTreeMap<String, ExecutionRecipeOverride>,
    ) -> Result<()> {
        let probe = DeviceProfile::detect("cpu", "cpu", 1, 16384, false, false);
        for (name, ov) in custom {
            if name.trim().is_empty() {
                return Err(CoreError::CacheError(
                    "custom recipe name under [recipes.<name>] must not be empty".into(),
                ));
            }
            if let Some(ref hint) = ov.kv_dtype_hint
                && !is_valid_kv_hint(hint)
            {
                return Err(CoreError::CacheError(format!(
                    "recipes.{name}.kv_dtype_hint '{hint}' must be f16, q8, q4, k4v3, or k4v2"
                )));
            }
            if ov.max_batch_override == Some(0) {
                return Err(CoreError::CacheError(format!(
                    "recipes.{name}.max_batch_override must be >= 1"
                )));
            }
            if ov.sync_every_n_layers == Some(0) {
                return Err(CoreError::CacheError(format!(
                    "recipes.{name}.sync_every_n_layers must be >= 1"
                )));
            }
            Self::resolve(name, &probe, "", false, custom)?;
        }
        Self::resolve(requested, &probe, "", false, custom)?;
        Ok(())
    }

    /// Overlay sparse field overrides onto this resolved recipe.
    pub fn apply_override(&mut self, ov: &ExecutionRecipeOverride) {
        if let Some(ref s) = ov.summary {
            self.summary = s.clone();
        }
        if let Some(v) = ov.gpu_graph {
            self.gpu_graph = v;
        }
        if let Some(v) = ov.rq_wmma {
            self.rq_wmma = v;
        }
        if let Some(v) = ov.q8_0_i8_wmma {
            self.q8_0_i8_wmma = v;
        }
        if let Some(v) = ov.q8_0_t1_gate_up {
            self.q8_0_t1_gate_up = v;
        }
        if let Some(v) = ov.hiprtc_gemv {
            self.hiprtc_gemv = v;
        }
        if let Some(v) = ov.fused_gate_up_b1 {
            self.fused_gate_up_b1 = v;
        }
        if let Some(v) = ov.coalesced_dq3x_outlier {
            self.coalesced_dq3x_outlier = v;
        }
        if let Some(v) = ov.kquant_dp4a {
            self.kquant_dp4a = v;
        }
        if let Some(v) = ov.q4k_prefill_dp4a {
            self.q4k_prefill_dp4a = v;
        }
        if let Some(v) = ov.moe_supertile_wmma {
            self.moe_supertile_wmma = v;
        }
        if let Some(v) = ov.ssd_dense_guard {
            self.ssd_dense_guard = v;
        }
        if let Some(v) = ov.reusable_hiprtc_scratch {
            self.reusable_hiprtc_scratch = v;
        }
        if let Some(ref v) = ov.kv_dtype_hint {
            self.kv_dtype_hint = Some(v.to_ascii_lowercase());
        }
        if let Some(v) = ov.max_batch_override {
            self.max_batch_override = Some(v.max(1));
        }
        if let Some(v) = ov.sync_every_n_layers {
            self.sync_every_n_layers = Some(v.max(1));
        }
    }

    /// Pack all boolean/enum execution flags and optional sync stride into one lock-free `u64`.
    pub fn to_flags(&self) -> u64 {
        let mut bits = 0u64;
        if self.gpu_graph {
            bits |= RECIPE_FLAG_GPU_GRAPH;
        }
        if self.q8_0_i8_wmma {
            bits |= RECIPE_FLAG_Q8_0_I8_WMMA;
        }
        if self.q8_0_t1_gate_up {
            bits |= RECIPE_FLAG_Q8_0_T1_GATE_UP;
        }
        if self.fused_gate_up_b1 {
            bits |= RECIPE_FLAG_FUSED_GATE_UP_B1;
        }
        if self.coalesced_dq3x_outlier {
            bits |= RECIPE_FLAG_COALESCED_DQ3X_OUTLIER;
        }
        if self.kquant_dp4a {
            bits |= RECIPE_FLAG_KQUANT_DP4A;
        }
        if self.q4k_prefill_dp4a {
            bits |= RECIPE_FLAG_Q4K_PREFILL_DP4A;
        }
        if self.moe_supertile_wmma {
            bits |= RECIPE_FLAG_MOE_SUPERTILE_WMMA;
        }
        if self.ssd_dense_guard {
            bits |= RECIPE_FLAG_SSD_DENSE_GUARD;
        }
        if self.reusable_hiprtc_scratch {
            bits |= RECIPE_FLAG_REUSABLE_HIPRTC_SCRATCH;
        }
        bits |= self.rq_wmma.as_u64() << RECIPE_RQ_WMMA_SHIFT;
        bits |= self.hiprtc_gemv.as_u64() << RECIPE_HIPRTC_GEMV_SHIFT;
        if let Some(stride) = self.sync_every_n_layers {
            let clamped = (stride.clamp(1, 255)) as u64;
            bits |= (clamped & RECIPE_SYNC_STRIDE_MASK) << RECIPE_SYNC_STRIDE_SHIFT;
        }
        bits
    }

    /// Unpack optional periodic layer sync stride from a packed `to_flags()` word.
    pub const fn sync_stride_from_flags(flags: u64) -> Option<usize> {
        let raw = ((flags >> RECIPE_SYNC_STRIDE_SHIFT) & RECIPE_SYNC_STRIDE_MASK) as usize;
        if raw == 0 { None } else { Some(raw) }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn detected(
        name: &str,
        backend: &str,
        plane_dim: u32,
        shared_mem: usize,
        cmma: bool,
        uma: bool,
    ) -> DeviceProfile {
        DeviceProfile::detect(name, backend, plane_dim, shared_mem, cmma, uma)
    }

    #[test]
    fn all_builtin_recipes_instantiate_cleanly() {
        let cpu = detected("cpu", "cpu", 1, 16384, false, false);
        for &name in BUILTIN_EXECUTION_RECIPES {
            let r = ExecutionRecipe::builtin(name, &cpu)
                .unwrap_or_else(|| panic!("missing builtin recipe '{name}'"));
            assert_eq!(r.name, name);
            assert!(!r.summary.is_empty(), "empty summary for '{name}'");
        }
        // Legacy aliases resolve cleanly without breaking existing configs.
        let nv = detected("NVIDIA L4", "cuda", 32, 65536, true, false);
        assert_eq!(
            ExecutionRecipe::builtin("nvidia-cuda", &nv).unwrap().name,
            "nvidia-rtx-ada"
        );
        let intel = detected("Intel Arc B580", "wgpu", 16, 65536, true, false);
        assert_eq!(
            ExecutionRecipe::builtin("intel-gpu", &intel).unwrap().name,
            "intel-arc-discrete"
        );
    }

    #[test]
    fn auto_recipe_matches_all_amd_targets() {
        let empty = BTreeMap::new();

        // Strix Halo (HIP): Gemma4, MoE, MuseGlimmer, and generic dense fallback -> universal
        let halo = detected(
            "AMD Radeon 8060S (gfx1151)",
            "rocm-hip",
            32,
            65536,
            true,
            true,
        );
        let g4 = ExecutionRecipe::resolve("auto", &halo, "Gemma4", false, &empty).unwrap();
        assert_eq!(g4.name, "strix-halo-gemma4");
        assert_eq!(g4.source, ExecutionRecipeSource::AutoMatched);
        assert_eq!(g4.max_batch_override, Some(512));

        let moe = ExecutionRecipe::resolve("auto", &halo, "NemoChonk", true, &empty).unwrap();
        assert_eq!(moe.name, "strix-halo-moe");
        assert!(moe.moe_supertile_wmma);

        let muse = ExecutionRecipe::resolve("auto", &halo, "MuseGlimmer", false, &empty).unwrap();
        assert_eq!(muse.name, "strix-halo-muse");
        assert_eq!(muse.rq_wmma, RqWmmaPolicy::Fp16Only);

        let other = ExecutionRecipe::resolve("auto", &halo, "Qwen3", false, &empty).unwrap();
        assert_eq!(other.name, "universal");
        assert_eq!(other.source, ExecutionRecipeSource::Universal);

        // Gorgon Halo UMA across RAM tiers
        let gorgon = detected(
            "AMD Gorgon Halo (gfx1153)",
            "rocm-hip",
            32,
            65536,
            true,
            true,
        );
        let gr192 =
            ExecutionRecipe::resolve_for_host("auto", &gorgon, 192 * GIB, "Gemma4", false, &empty)
                .unwrap();
        assert_eq!(gr192.name, "gorgon-halo-uma");
        assert_eq!(gr192.max_batch_override, Some(1536));
        let gr64 =
            ExecutionRecipe::resolve_for_host("auto", &gorgon, 64 * GIB, "Gemma4", false, &empty)
                .unwrap();
        assert_eq!(gr64.max_batch_override, Some(512));

        // RDNA 4 discrete
        let rdna4 = detected(
            "AMD Radeon RX 9070 XT (gfx1201)",
            "rocm-hip",
            32,
            65536,
            true,
            false,
        );
        let r4 = ExecutionRecipe::resolve("auto", &rdna4, "Gemma4", false, &empty).unwrap();
        assert_eq!(r4.name, "amd-rdna4-discrete");
        assert_eq!(r4.rq_wmma, RqWmmaPolicy::Hybrid);

        // RDNA 3 discrete
        let rdna3 = detected(
            "AMD Radeon RX 7900 XTX (gfx1100)",
            "rocm-hip",
            32,
            65536,
            true,
            false,
        );
        let r3 = ExecutionRecipe::resolve("auto", &rdna3, "Gemma4", false, &empty).unwrap();
        assert_eq!(r3.name, "amd-rdna3-discrete");

        // CDNA datacenter (MI300X / MI325X / MI350X) must disable gfx11 Wave32 paths
        for name in [
            "AMD Instinct MI300X (gfx942)",
            "AMD Instinct MI325X",
            "AMD Instinct MI350X (gfx950)",
        ] {
            let cdna = detected(name, "rocm-hip", 64, 65536, true, false);
            let r = ExecutionRecipe::resolve("auto", &cdna, "Gemma4", false, &empty).unwrap();
            assert_eq!(r.name, "amd-cdna-datacenter", "for {name}");
            assert_eq!(r.rq_wmma, RqWmmaPolicy::Fp16Only);
            assert_eq!(r.hiprtc_gemv, HiprtcGemvPolicy::Off);
            assert!(!r.q8_0_i8_wmma);
            assert!(!r.fused_gate_up_b1);
        }

        // Ryzen AI iGPU (890M / 780M)
        let igpu = detected(
            "AMD Radeon 890M Graphics (gfx1150)",
            "rocm-hip",
            32,
            65536,
            true,
            true,
        );
        let ir =
            ExecutionRecipe::resolve_for_host("auto", &igpu, 24 * GIB, "Gemma4", false, &empty)
                .unwrap();
        assert_eq!(ir.name, "amd-ryzen-igpu");
        assert_eq!(ir.max_batch_override, Some(128));
        let ir48 =
            ExecutionRecipe::resolve_for_host("auto", &igpu, 48 * GIB, "Gemma4", false, &empty)
                .unwrap();
        assert_eq!(ir48.max_batch_override, Some(256));
    }

    #[test]
    fn auto_recipe_matches_all_nvidia_targets() {
        let empty = BTreeMap::new();
        let cases = [
            ("NVIDIA DGX Spark (GB10)", true, "nvidia-dgx-spark"),
            ("NVIDIA RTX Spark", true, "nvidia-dgx-spark"),
            ("NVIDIA GeForce RTX 5090", false, "nvidia-rtx-blackwell"),
            ("NVIDIA GeForce RTX 5080", false, "nvidia-rtx-blackwell"),
            ("NVIDIA RTX PRO 6000", false, "nvidia-rtx-blackwell"),
            ("NVIDIA GeForce RTX 4090", false, "nvidia-rtx-ada"),
            ("NVIDIA L4", false, "nvidia-rtx-ada"),
            ("NVIDIA L40S", false, "nvidia-rtx-ada"),
            ("Tesla T4", false, "nvidia-rtx-ada"),
            ("NVIDIA A100-SXM4-80GB", false, "nvidia-datacenter"),
            ("NVIDIA H100 80GB HBM3", false, "nvidia-datacenter"),
            ("NVIDIA H200", false, "nvidia-datacenter"),
            ("NVIDIA B200", false, "nvidia-datacenter"),
            ("NVIDIA B300", false, "nvidia-datacenter"),
            ("NVIDIA GB200", true, "nvidia-datacenter"),
            ("NVIDIA GB300", true, "nvidia-datacenter"),
            ("NVIDIA GH200 480GB", true, "nvidia-datacenter"),
            ("NVIDIA Jetson AGX Thor", true, "nvidia-jetson-uma"),
            ("NVIDIA Jetson Orin", true, "nvidia-jetson-uma"),
        ];
        for (name, uma, expected) in cases {
            let gpu = detected(name, "cuda", 32, 65536, true, uma);
            assert_eq!(gpu.family, TargetFamily::NvidiaGpu, "family for {name}");
            let r = ExecutionRecipe::resolve("auto", &gpu, "Gemma4", false, &empty).unwrap();
            assert_eq!(r.name, expected, "auto recipe for {name}");
            assert_eq!(r.source, ExecutionRecipeSource::AutoMatched);
            assert!(r.gpu_graph);
            assert!(!r.q8_0_i8_wmma, "CUDA skips cmma_i8 for {name}");
        }
    }

    #[test]
    fn auto_recipe_matches_apple_intel_adreno_mali_cpu_and_generic() {
        let empty = BTreeMap::new();

        // Apple Base/Pro/Max
        let m4 = detected("Apple M4 Max", "metal-native", 32, 32768, true, true);
        let ap = ExecutionRecipe::resolve_for_host("auto", &m4, 64 * GIB, "Gemma4", false, &empty)
            .unwrap();
        assert_eq!(ap.name, "apple-silicon-uma");
        assert_eq!(ap.sync_every_n_layers, Some(4));
        assert_eq!(ap.max_batch_override, None);

        // Apple M3/M4 Ultra (by name or >= 192 GiB RAM) -> apple-m-ultra
        for name in ["Apple M3 Ultra", "Apple M4 Ultra"] {
            let ultra = detected(name, "metal-native", 32, 32768, true, true);
            let r = ExecutionRecipe::resolve_for_host(
                "auto",
                &ultra,
                256 * GIB,
                "Gemma4",
                false,
                &empty,
            )
            .unwrap();
            assert_eq!(r.name, "apple-m-ultra", "for {name}");
            assert_eq!(r.sync_every_n_layers, Some(8));
            assert_eq!(r.max_batch_override, Some(512));
            assert!(!r.kquant_dp4a);
        }

        // Apple M5+ (including M5 Pro and M5 Ultra) -> apple-m5-metal4 (defers batch cap to ComputePlan M5 RAM tiers)
        for (name, ram) in [("Apple M5 Pro", 48 * GIB), ("Apple M5 Ultra", 256 * GIB)] {
            let m5 = detected(name, "metal-native", 32, 32768, true, true);
            let m5r = ExecutionRecipe::resolve_for_host("auto", &m5, ram, "Gemma4", false, &empty)
                .unwrap();
            assert_eq!(m5r.name, "apple-m5-metal4", "for {name}");
            assert_eq!(m5r.max_batch_override, None);
            assert_eq!(m5r.sync_every_n_layers, Some(8));
            assert!(!m5r.kquant_dp4a);
        }

        // Intel Arc Discrete vs Core Ultra iGPU
        for name in [
            "Intel Arc B580",
            "Intel Arc B570",
            "Intel Battlemage GPU",
            "Intel Arc A770",
        ] {
            let arc = detected(name, "wgpu-vulkan", 16, 65536, true, false);
            assert_eq!(arc.family, TargetFamily::IntelGpu, "family for {name}");
            assert!(!arc.unified_memory, "discrete for {name}");
            let r = ExecutionRecipe::resolve("auto", &arc, "Gemma4", false, &empty).unwrap();
            assert_eq!(r.name, "intel-arc-discrete", "recipe for {name}");
        }
        for name in [
            "Intel Arc 140V (Lunar Lake)",
            "Intel Panther Lake Xe3 Graphics",
            "Intel Core Ultra Arrow Lake",
        ] {
            let igpu = detected(name, "wgpu-vulkan", 16, 49152, true, true);
            assert_eq!(igpu.family, TargetFamily::IntelGpu, "family for {name}");
            assert!(igpu.unified_memory, "uma for {name}");
            let r = ExecutionRecipe::resolve("auto", &igpu, "Gemma4", false, &empty).unwrap();
            assert_eq!(r.name, "intel-core-ultra", "recipe for {name}");
        }

        // Qualcomm Snapdragon X1/X2/X3 Adreno
        for name in [
            "Qualcomm Adreno X1-85",
            "Qualcomm Adreno X2-90",
            "Snapdragon X3 GPU",
        ] {
            let adreno = detected(name, "wgpu", 64, 32768, false, true);
            assert_eq!(
                adreno.family,
                TargetFamily::QualcommAdreno,
                "family for {name}"
            );
            let r = ExecutionRecipe::resolve("auto", &adreno, "Gemma4", false, &empty).unwrap();
            assert_eq!(r.name, "snapdragon-adreno", "recipe for {name}");
            assert!(r.q4k_prefill_dp4a);
            assert_eq!(r.sync_every_n_layers, Some(16));
        }

        // ARM Mali
        let mali = detected("ARM Immortalis-G925", "wgpu-vulkan", 16, 32768, false, true);
        let mr = ExecutionRecipe::resolve("auto", &mali, "Gemma4", false, &empty).unwrap();
        assert_eq!(mr.name, "arm-mali");
        assert!(mr.kquant_dp4a);
        assert!(!mr.q4k_prefill_dp4a);

        // CPU fallback
        let cpu = detected("cpu", "cpu", 1, 16384, false, false);
        let cr = ExecutionRecipe::resolve("auto", &cpu, "Gemma4", false, &empty).unwrap();
        assert_eq!(cr.name, "cpu-fallback");
        assert_eq!(cr.source, ExecutionRecipeSource::AutoMatched);
        assert_eq!(cr.max_batch_override, Some(32));
        assert_eq!(cr.kv_dtype_hint.as_deref(), Some("q8"));

        // Unknown / generic GPU falls back to universal
        let generic = detected("VendorX Mystery GPU", "wgpu", 32, 32768, false, false);
        let gr = ExecutionRecipe::resolve("auto", &generic, "Gemma4", false, &empty).unwrap();
        assert_eq!(gr.name, "universal");
        assert_eq!(gr.source, ExecutionRecipeSource::Universal);
    }

    #[test]
    fn explicit_workload_custom_inheritance_cycles_and_flags_roundtrip() {
        let halo = detected(
            "AMD Radeon 8060S (gfx1151)",
            "rocm-hip",
            32,
            65536,
            true,
            true,
        );
        let mut custom = BTreeMap::new();
        custom.insert(
            "my-fast".to_owned(),
            ExecutionRecipeOverride {
                extends: Some("strix-halo-gemma4".to_owned()),
                hiprtc_gemv: Some(HiprtcGemvPolicy::ForceOn),
                rq_wmma: Some(RqWmmaPolicy::Int8All),
                max_batch_override: Some(256),
                sync_every_n_layers: Some(12),
                ..ExecutionRecipeOverride::default()
            },
        );
        custom.insert(
            "my-fast-long".to_owned(),
            ExecutionRecipeOverride {
                extends: Some("my-fast".to_owned()),
                kv_dtype_hint: Some("q4".to_owned()),
                ..ExecutionRecipeOverride::default()
            },
        );
        custom.insert(
            "auto-low-kv".to_owned(),
            ExecutionRecipeOverride {
                extends: Some("auto".to_owned()),
                kv_dtype_hint: Some("q4".to_owned()),
                ..ExecutionRecipeOverride::default()
            },
        );

        let r = ExecutionRecipe::resolve("my-fast-long", &halo, "Gemma4", false, &custom).unwrap();
        assert_eq!(r.source, ExecutionRecipeSource::Custom);
        assert_eq!(r.hiprtc_gemv, HiprtcGemvPolicy::ForceOn);
        assert_eq!(r.rq_wmma, RqWmmaPolicy::Int8All);
        assert_eq!(r.max_batch_override, Some(256));
        assert_eq!(r.sync_every_n_layers, Some(12));
        assert_eq!(r.kv_dtype_hint.as_deref(), Some("q4"));

        let auto_ext =
            ExecutionRecipe::resolve("auto-low-kv", &halo, "Gemma4", false, &custom).unwrap();
        assert_eq!(auto_ext.source, ExecutionRecipeSource::Custom);
        assert_eq!(auto_ext.max_batch_override, Some(512));
        assert_eq!(auto_ext.kv_dtype_hint.as_deref(), Some("q4"));

        let flags = r.to_flags();
        assert_eq!(
            RqWmmaPolicy::from_u64(flags >> RECIPE_RQ_WMMA_SHIFT),
            RqWmmaPolicy::Int8All
        );
        assert_eq!(
            HiprtcGemvPolicy::from_u64(flags >> RECIPE_HIPRTC_GEMV_SHIFT),
            HiprtcGemvPolicy::ForceOn
        );
        assert_eq!(ExecutionRecipe::sync_stride_from_flags(flags), Some(12));
        assert_ne!(flags & RECIPE_FLAG_GPU_GRAPH, 0);
        assert_ne!(flags & RECIPE_FLAG_REUSABLE_HIPRTC_SCRATCH, 0);

        // Workload overlays
        for (name, kv_hint, batch) in [
            ("low-memory", Some("q4"), Some(128)),
            ("long-context", Some("q4"), Some(256)),
        ] {
            let w = ExecutionRecipe::resolve(name, &halo, "Gemma4", false, &custom).unwrap();
            assert_eq!(w.source, ExecutionRecipeSource::Explicit);
            assert_eq!(w.kv_dtype_hint.as_deref(), kv_hint);
            assert_eq!(w.max_batch_override, batch);
        }

        let exact =
            ExecutionRecipe::resolve("exact-parity", &halo, "Gemma4", false, &custom).unwrap();
        assert_eq!(exact.source, ExecutionRecipeSource::Explicit);
        assert!(!exact.gpu_graph);
        assert_eq!(exact.hiprtc_gemv, HiprtcGemvPolicy::Off);
        assert_eq!(exact.rq_wmma, RqWmmaPolicy::Fp16Only);

        // Cycle detection
        let mut cyclic = BTreeMap::new();
        cyclic.insert(
            "a".to_owned(),
            ExecutionRecipeOverride {
                extends: Some("b".to_owned()),
                ..ExecutionRecipeOverride::default()
            },
        );
        cyclic.insert(
            "b".to_owned(),
            ExecutionRecipeOverride {
                extends: Some("a".to_owned()),
                ..ExecutionRecipeOverride::default()
            },
        );
        assert!(ExecutionRecipe::resolve("a", &halo, "Gemma4", false, &cyclic).is_err());
        assert!(ExecutionRecipe::validate_config("auto", &cyclic).is_err());

        // Unknown recipe errors
        assert!(
            ExecutionRecipe::resolve("does-not-exist", &halo, "Gemma4", false, &custom).is_err()
        );
        assert!(ExecutionRecipe::validate_config("auto", &custom).is_ok());
    }
}
