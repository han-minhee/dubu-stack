use crate::core::dtype::{CoreError, Result};
use crate::core::profile::recipe::RqWmmaPolicy;
use serde::{Deserialize, Serialize};

const GIB: u64 = 1024 * 1024 * 1024;

/// Canonical single-node model size ceilings (in GiB) shared identically across all platforms.
pub const CANONICAL_SINGLE_NODE_SIZE_TIERS_GIB: &[u64] = &[20, 28, 42, 56, 84, 100, 180, 480];

/// Resolve the largest canonical size-only catalog profile (`20gb`, `28gb`, ..., `200gb-2node`, `400gb-4node`)
/// that fits within `per_node_limit_gib` for a given `nodes` count, without platform prefixes.
pub fn select_size_profile_name(nodes: usize, per_node_limit_gib: u64) -> String {
    match nodes {
        1 => {
            let tier = CANONICAL_SINGLE_NODE_SIZE_TIERS_GIB
                .iter()
                .copied()
                .filter(|&t| t <= per_node_limit_gib)
                .max()
                .unwrap_or(CANONICAL_SINGLE_NODE_SIZE_TIERS_GIB[0]);
            format!("{tier}gb")
        }
        2 => "200gb-2node".to_owned(),
        4 => "400gb-4node".to_owned(),
        other => format!("{other}-node"),
    }
}

/// Parse a size-based budget or profile name (`20gb`, `28gb`, `100gb`, `200gb-2node`, `400gb-4node`, `480gb`)
/// into `(per_node_gib, optional_node_count)`. Hardware-prefixed names such as `mac-20gb` are rejected.
pub fn parse_size_spec_gib(spec: &str) -> Result<(f64, Option<usize>)> {
    let trimmed = spec.trim();
    let lower = trimmed.to_ascii_lowercase();
    if lower.is_empty() {
        return Err(CoreError::CacheError(
            "empty --size spec (expected e.g. 20gb, 28gb, 42gb, 56gb, 84gb, 100gb, 180gb, 200gb-2node, 400gb-4node, 480gb)".into(),
        ));
    }
    for prefix in [
        "mac", "apple", "m4", "m5", "win", "adreno", "strix", "gorgon", "halo", "linux", "nvidia",
    ] {
        if lower.starts_with(&format!("{prefix}-")) || lower.starts_with(&format!("{prefix}_")) {
            return Err(CoreError::CacheError(format!(
                "size spec '{spec}' must be strictly size-based without platform prefix (e.g. 20gb, 28gb, 100gb, 200gb-2node)"
            )));
        }
    }
    if lower == "200gb-2node" {
        return Ok((100.0, Some(2)));
    }
    if lower == "400gb-4node" {
        return Ok((100.0, Some(4)));
    }
    if let Some((size_part, node_part)) = lower.split_once('-') {
        if let Some(n_str) = node_part.strip_suffix("node")
            && let Ok(nodes) = n_str.parse::<usize>()
            && (1..=16).contains(&nodes)
            && let Some(gb_str) = size_part
                .strip_suffix("gb")
                .or_else(|| size_part.strip_suffix('g'))
            && let Ok(total_gb) = gb_str.parse::<f64>()
            && total_gb.is_finite()
            && total_gb > 0.0
        {
            return Ok((total_gb / (nodes as f64), Some(nodes)));
        }
        return Err(CoreError::CacheError(format!(
            "invalid size spec '{spec}' (expected <N>gb or <TOTAL>gb-<K>node, e.g. 20gb, 100gb, 200gb-2node)"
        )));
    }
    let num_str = lower
        .strip_suffix("gb")
        .or_else(|| lower.strip_suffix("gib"))
        .or_else(|| lower.strip_suffix('g'))
        .unwrap_or(&lower);
    let gib = num_str.parse::<f64>().map_err(|_| {
        CoreError::CacheError(format!(
            "invalid size spec '{spec}' (expected e.g. 20gb, 28gb, 42gb, 56gb, 84gb, 100gb, 180gb, 200gb-2node, 400gb-4node, 480gb)"
        ))
    })?;
    if !gib.is_finite() || gib <= 0.0 {
        return Err(CoreError::CacheError(format!(
            "size spec '{spec}' must be positive"
        )));
    }
    Ok((gib, None))
}

/// Forward-compatible numeric hardware ISA generation parsed from adapter/ISA strings.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "kebab-case")]
pub enum ArchGen {
    /// AMD GFX numeric ISA id (`gfx942` -> 942, `gfx1151` -> 1151, `gfx1201` -> 1201, `gfx1300` -> 1300).
    AmdGfx(u32),
    /// NVIDIA SM compute capability (`sm_75` -> 75, `sm_89` -> 89, `sm_120` -> 120, `sm_130` -> 130).
    NvidiaSm(u32),
    /// Apple Silicon M-series numeric generation (`M1` -> 1, `M5` -> 5, `M6` -> 6, `M7` -> 7).
    AppleM(u32),
    /// Intel Xe numeric generation (`Xe1` -> 1, `Xe2` -> 2, `Xe3` -> 3, `Xe4` -> 4, `Xe5` -> 5).
    IntelXe(u32),
    /// Qualcomm Snapdragon X / Adreno numeric generation (`X1` -> 1, `X2` -> 2, `X3` -> 3, `X4` -> 4).
    AdrenoX(u32),
    /// ARM Mali / Immortalis G-series numeric generation (`G715` -> 715, `G925` -> 925, `G1025` -> 1025).
    ArmMaliG(u32),
    /// Generic future numeric ISA generation.
    Generic(u32),
}

impl ArchGen {
    /// Raw numeric ISA generation number for forward-compatible `>=` comparisons.
    pub const fn number(self) -> u32 {
        match self {
            Self::AmdGfx(n)
            | Self::NvidiaSm(n)
            | Self::AppleM(n)
            | Self::IntelXe(n)
            | Self::AdrenoX(n)
            | Self::ArmMaliG(n)
            | Self::Generic(n) => n,
        }
    }

    pub const fn is_amd_cdna(self) -> bool {
        matches!(self, Self::AmdGfx(g) if g >= 900 && g < 1000)
    }

    pub const fn is_amd_rdna_wmma_capable(self) -> bool {
        matches!(self, Self::AmdGfx(g) if g >= 1100)
    }

    pub const fn is_amd_rdna4_plus(self) -> bool {
        matches!(self, Self::AmdGfx(g) if g >= 1200)
    }

    pub const fn is_nvidia_sm_at_least(self, min_sm: u32) -> bool {
        matches!(self, Self::NvidiaSm(sm) if sm >= min_sm)
    }

    pub const fn is_apple_m5_plus(self) -> bool {
        matches!(self, Self::AppleM(g) if g >= 5)
    }

    pub const fn is_intel_xe_at_least(self, min_gen: u32) -> bool {
        matches!(self, Self::IntelXe(g) if g >= min_gen)
    }

    pub const fn is_adreno_x_at_least(self, min_gen: u32) -> bool {
        matches!(self, Self::AdrenoX(g) if g >= min_gen)
    }
}

/// Matrix-multiply hardware unit exposed by a compute device.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Default, Serialize, Deserialize)]
#[serde(rename_all = "kebab-case")]
pub enum MmaKind {
    #[default]
    None,
    /// Wave32 / Warp32 `16x16x16` WMMA (AMD RDNA 3/3.5/4/5+, NVIDIA Tensor Cores).
    Wmma16x16,
    /// Wave64 `16x16x16` / `16x16x32` MFMA (AMD CDNA 3/4+).
    MfmaWave64,
    /// Apple `simdgroup_matrix` `8x8x8` CMMA (M1–M4).
    MetalCmma8x8,
    /// Apple Metal 4 `cooperative_tensor` GPU Neural Accelerators (M5/M6/M7+).
    Metal4CoopTensor,
    /// Intel Xe `8x16x16` / `8x16x32` XMX DPAS (Alchemist / Battlemage / Panther Lake / Xe4+).
    IntelXmx8x16,
    /// Qualcomm Adreno `VK_KHR_cooperative_matrix`.
    AdrenoCoopMatrix,
}

/// Capability-first hardware description driving analytical roofline & LDS dispatch planning.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct HardwareCapabilities {
    pub plane_dim: u32,
    pub max_shared_memory_size: usize,
    pub compute_units: u32,
    pub mma_kind: MmaKind,
    pub l2_cache_bytes: usize,
    pub is_uma: bool,
    pub allocatable_bytes: u64,
    pub calibrated_bandwidth_gbs: f64,
    pub calibrated_tflops_fp16: f64,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub arch_gen: Option<ArchGen>,
    #[serde(default)]
    pub supports_f16: bool,
    #[serde(default)]
    pub supports_dp4a: bool,
    #[serde(default)]
    pub supports_gpu_graph: bool,
    /// Native FP4 `NVFP4` (`E2M1`, group=16, `E4M3` block scale) MMA (`sm_100+`, `sm_120+`, Rubin).
    #[serde(default)]
    pub supports_nvfp4_mma: bool,
    /// Native `MXFP4` (`E2M1`, group=32, `E8M0` block scale) MMA/MFMA (`sm_100+`, `sm_120+`, CDNA4 `gfx950+`).
    #[serde(default)]
    pub supports_mxfp4_mma: bool,
    /// Native FP8 WMMA/MMA throughput path (`gfx1200+`, `sm_89+`; false on RDNA3/3.5 `gfx11xx`).
    #[serde(default)]
    pub supports_native_fp8_wmma: bool,
    /// Datacenter Blackwell `tcgen05` asynchronous MMA (`sm_100`/`103`/`107`; false on `sm_120` consumer).
    #[serde(default)]
    pub supports_tcgen05: bool,
    /// Tensor memory (TMEM) bytes per SM (`512 KiB` on `sm_100`-class; `0` elsewhere).
    #[serde(default)]
    pub tmem_bytes_per_sm: usize,
    /// Cooperative tensor FP4 support (Apple M5+ Metal 4 Neural Accelerators).
    #[serde(default)]
    pub supports_coop_tensor_fp4: bool,
}

impl HardwareCapabilities {
    /// Roofline arithmetic intensity ridge point in FLOPs/byte (`TFLOPS * 1000 / GB/s`).
    pub fn ridge_point_flops_per_byte(&self) -> f64 {
        (self.calibrated_tflops_fp16.max(0.1) * 1000.0) / self.calibrated_bandwidth_gbs.max(1.0)
    }

    /// Analytically derive optimal GEMM K-tile depth (`16`, `32`, or `64`) from MMA unit,
    /// shared-memory/LDS budget, and L2 cache capacity.
    pub fn derive_tile_bk(&self) -> u32 {
        match self.mma_kind {
            MmaKind::Wmma16x16 | MmaKind::MfmaWave64 => {
                if self.max_shared_memory_size >= 49152 {
                    64
                } else {
                    32
                }
            }
            MmaKind::IntelXmx8x16 => {
                if !self.is_uma
                    && self.max_shared_memory_size >= 65536
                    && self.l2_cache_bytes >= 12 * 1024 * 1024
                {
                    64
                } else {
                    32
                }
            }
            MmaKind::MetalCmma8x8 | MmaKind::Metal4CoopTensor => {
                if self.max_shared_memory_size >= 32768 {
                    64
                } else {
                    32
                }
            }
            MmaKind::AdrenoCoopMatrix | MmaKind::None => {
                if self.plane_dim <= 1 || self.max_shared_memory_size < 32768 {
                    16
                } else {
                    32
                }
            }
        }
    }

    /// Analytically derive decode GEMV rows-per-plane (`1` or `2`) from subgroup width,
    /// shared-memory ceiling, and compute-unit occupancy.
    pub fn derive_gemv_rpp(&self) -> u32 {
        if self.plane_dim <= 1 {
            return 1;
        }
        // Warp16 low-SLM mobile GPUs without MMA spill registers at rpp=2.
        if self.plane_dim <= 16
            && self.max_shared_memory_size <= 32768
            && self.mma_kind == MmaKind::None
        {
            return 1;
        }
        2
    }

    /// Analytically derive K-dimension split factor (`1` or `2`) for wide matrices exceeding LLC.
    pub fn derive_k_split(&self) -> u32 {
        if self.plane_dim <= 1 {
            return 1;
        }
        // Only split K when compute units are very scarce relative to matrix width;
        // modern GPUs (>= 8 CUs) saturate better at k_split = 1 without partial reduction sync.
        if self.compute_units > 0 && self.compute_units < 8 {
            2
        } else {
            1
        }
    }

    /// Analytically derive default KV cache dtype hint (`"q8"` or `"q4"`) from allocatable memory.
    pub fn derive_kv_dtype_hint(&self) -> &'static str {
        if !self.supports_f16 || self.plane_dim <= 1 {
            "q8"
        } else if self.is_uma && self.allocatable_bytes > 0 && self.allocatable_bytes < 18 * GIB {
            "q4"
        } else {
            "q8"
        }
    }

    /// Analytically derive Row-Quad prefill WMMA policy from MMA hardware and subgroup width.
    pub fn derive_rq_wmma_policy(&self) -> RqWmmaPolicy {
        if self.mma_kind == MmaKind::Wmma16x16 && self.plane_dim <= 32 && self.supports_dp4a {
            RqWmmaPolicy::Hybrid
        } else {
            RqWmmaPolicy::Fp16Only
        }
    }

    /// Whether hardware graph capture should be enabled by default.
    pub const fn derive_gpu_graph(&self) -> bool {
        self.supports_gpu_graph
    }

    /// Analytically derive a safe prefill microbatch ceiling from roofline arithmetic intensity,
    /// LDS / threadgroup ceiling, memory tier, and MMA unit — scaling automatically to unseen
    /// future GPUs (`gfx1300`, `sm_130`, `M6 Max`, `Xe4`, `256 GiB UMA`) without SKU hardcoding.
    pub fn derive_prefill_batch_cap(&self, system_ram_bytes: u64) -> usize {
        if self.plane_dim <= 1 {
            // High-core CPUs scale gently with core/unit count while keeping stack/L2 bounded.
            return if self.compute_units >= 64 && system_ram_bytes >= 128 * GIB {
                64
            } else {
                32
            };
        }

        // Roofline target batch: ~1.5x ridge point saturates tensor units on 4-bit weights (0.5 B/elem),
        // clamped by memory capacity and watchdog/LDS ceilings.
        let ridge = self.ridge_point_flops_per_byte();
        let roofline_batch = ((ridge * 1.5).ceil() as usize).clamp(64, 2048);

        match self.mma_kind {
            MmaKind::Metal4CoopTensor => {
                if system_ram_bytes <= 32 * GIB {
                    32
                } else if system_ram_bytes < 96 * GIB {
                    128
                } else if system_ram_bytes < 160 * GIB {
                    512
                } else {
                    2048
                }
            }
            MmaKind::MetalCmma8x8 => {
                if system_ram_bytes <= 32 * GIB {
                    32
                } else if system_ram_bytes < 96 * GIB {
                    64
                } else if system_ram_bytes < 160 * GIB {
                    128
                } else {
                    512
                }
            }
            MmaKind::Wmma16x16 | MmaKind::MfmaWave64 => {
                let ram_tier = if system_ram_bytes < 64 * GIB {
                    512
                } else if system_ram_bytes < 96 * GIB {
                    1024
                } else if system_ram_bytes < 160 * GIB {
                    1536
                } else {
                    2048
                };
                if self.max_shared_memory_size >= 49152 {
                    ram_tier.max(roofline_batch)
                } else {
                    ram_tier.min(512)
                }
            }
            MmaKind::IntelXmx8x16 => {
                if (!self.is_uma && self.max_shared_memory_size >= 65536)
                    || system_ram_bytes >= 32 * GIB
                {
                    512
                } else {
                    128
                }
            }
            MmaKind::AdrenoCoopMatrix => {
                if system_ram_bytes >= 64 * GIB {
                    128
                } else {
                    64
                }
            }
            MmaKind::None => {
                if self.plane_dim >= 64
                    || self.max_shared_memory_size < 32768
                    || self.calibrated_tflops_fp16 <= 10.0
                {
                    64
                } else if system_ram_bytes < 64 * GIB {
                    128
                } else {
                    256
                }
            }
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "kebab-case")]
pub enum DecodeKernelPath {
    Dp4aRowQuad,
    BitwiseRowQuad,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "kebab-case")]
pub enum PrefillGraphPath {
    Wmma16x16,
    Metal4CooperativeTensor,
    AppleCmma8x8,
    IntelXmx8x16,
    TiledF32,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(tag = "mode", rename_all = "kebab-case")]
pub enum SyncGraphPolicy {
    EndOfForwardOnly,
    PeriodicLayerSync { every_n_layers: usize },
}

/// Runtime-derived platform execution plan automatically selected for the running host
/// from its `HardwareCapabilities` roofline and shared-memory limits.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct ComputePlan {
    pub size_profile: String,
    pub decode_kernel_path: DecodeKernelPath,
    pub prefill_graph_path: PrefillGraphPath,
    pub sync_graph_policy: SyncGraphPolicy,
    pub max_safe_prefill_batch: usize,
    pub chunk_tensors_above_bytes: u64,
    pub device_local_heap_cap_bytes: Option<u64>,
    pub auto_kv_fallback: bool,
    pub prefer_ssd_offload_tables: bool,
    /// Capability-first hardware snapshot used to derive this plan.
    pub capabilities: HardwareCapabilities,
    /// Analytically derived prefill GEMM K-tile depth (`16`, `32`, or `64`).
    pub tile_bk: u32,
    /// Analytically derived decode GEMV rows-per-plane (`1` or `2`).
    pub gemv_rpp: u32,
    /// Analytically derived K-dimension split factor.
    pub k_split: u32,
    /// Analytically derived default KV dtype hint (`"q8"` or `"q4"`).
    pub kv_dtype_hint: String,
    /// Analytically derived Row-Quad prefill WMMA policy.
    pub rq_wmma: RqWmmaPolicy,
    /// Whether hardware GPU graph capture is recommended for this device.
    pub gpu_graph: bool,
}

/// Upper total-weight bound for the small-model prefill microbatch tier (Qwen3-4B class).
pub const APPLE_SMALL_MODEL_PREFILL_MAX_BYTES: u64 = 6 * 1024 * 1024 * 1024;
/// Lower total-weight bound for the large-model tier (20 GB class, e.g. Gemma4 / MuseGlimmer)
/// that always keeps the conservative Apple Silicon prefill microbatch.
pub const APPLE_LARGE_MODEL_PREFILL_MIN_BYTES: u64 = 16 * 1024 * 1024 * 1024;
/// Prefill microbatch allowed for small models on Apple Silicon metal-native hosts whose
/// platform-safe bound is the conservative 24 GiB tier (`AppleCmma8x8`, 32 tokens).
pub const APPLE_SMALL_MODEL_PREFILL_BATCH: usize = 128;

impl ComputePlan {
    /// Model-size-aware prefill microbatch cap from total model weight bytes (GPU-resident +
    /// host-resident + SSD-offloaded).
    ///
    /// Apple Silicon metal-native hosts with the conservative 32-token platform bound
    /// (`AppleCmma8x8`) lift small models (`<= 6 GiB` total weights) to 128 so prefill no longer
    /// chunks at 32 tokens (verified on Qwen3-4B pp128: exact greedy parity, zero IOGPU timeouts).
    /// Models `>= 16 GiB` (20 GB tier) and the conservative `6..16 GiB` gap retain the platform
    /// bound to avoid UMA memory-pressure collapse on 24 GiB hosts; all other platforms are
    /// unchanged.
    pub fn prefill_batch_cap(&self, total_weight_bytes: u64) -> usize {
        let platform = self.max_safe_prefill_batch.max(1);
        let conservative_apple =
            self.prefill_graph_path == PrefillGraphPath::AppleCmma8x8 && platform <= 32;
        let small_model = total_weight_bytes <= APPLE_SMALL_MODEL_PREFILL_MAX_BYTES;
        let large_model = total_weight_bytes >= APPLE_LARGE_MODEL_PREFILL_MIN_BYTES;
        if conservative_apple && small_model && !large_model {
            platform.max(APPLE_SMALL_MODEL_PREFILL_BATCH)
        } else {
            platform
        }
    }

    /// Resolve the effective prefill microbatch from the requested config value and the
    /// model-size-aware cap. `DUBU_UNSAFE_MAX_BATCH` bypasses the cap, while explicit lower
    /// requests always win over the larger default.
    pub fn resolve_prefill_batch(
        &self,
        requested: usize,
        total_weight_bytes: u64,
        unsafe_override: bool,
    ) -> usize {
        let requested = requested.max(1);
        if unsafe_override {
            return requested;
        }
        requested
            .min(self.prefill_batch_cap(total_weight_bytes))
            .max(1)
    }
}
