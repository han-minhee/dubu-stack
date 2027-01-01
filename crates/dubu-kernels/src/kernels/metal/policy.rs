//! Apple Silicon (`metal-native`) hardware-tier classification, `<= 32 KiB` threadgroup
//! tile selection, and working-set-guarded concurrent dispatch policies.

use crate::kernels::backend::Device;
use dubu_core::core::profile::{DeviceProfile, TargetFamily};

/// Apple Silicon architectural threadgroup (shared) memory ceiling in bytes (`32 KiB`).
pub const METAL_MAX_THREADGROUP_BYTES: usize = 32 * 1024;

/// Maximum fraction of allocatable UMA (in percent) at which adaptive concurrent Metal
/// command-encoder dispatch is permitted. Keeps 20 GiB models on 24 GiB Macs (`~84%` UMA)
/// strictly serialized so `kIOGPUCommandBufferCallbackErrorTimeout` never triggers.
pub const METAL_CONCURRENT_MAX_UMA_PCT: u64 = 65;

/// Apple Silicon hardware tier for Metal-native kernel and dispatch tuning.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum MetalHardwareTier {
    /// M1–M4 Base / Pro / Max (`16–128 GiB` UMA, `100–546 GB/s`, `16–32 MiB` SLC).
    BaseProMax,
    /// M3 / M4 Ultra (`192–512 GiB` UMA, `800–1092 GB/s`, `64 MiB` SLC, `60–80` GPU cores).
    Ultra,
    /// M5 / M6+ with hardware per-core GPU Neural Accelerators (`supports_metal4_tensor_ops`).
    /// Note: M4 running macOS 27 reports `Metal Support: Metal 4` in software without M5
    /// Neural Accelerators and intentionally stays in `BaseProMax` / `Ultra`.
    Metal4Neural { is_ultra: bool },
}

impl MetalHardwareTier {
    /// Classify an Apple Silicon [`DeviceProfile`] using numeric/capability properties first
    /// (bandwidth, SLC size, `is_apple_m5_plus`) so future M6/M7+ silicon classifies cleanly.
    #[inline]
    pub fn from_profile(profile: &DeviceProfile, supports_metal4_tensor_ops: bool) -> Self {
        let name_has_ultra = profile.name.len() >= 5
            && profile
                .name
                .as_bytes()
                .windows(5)
                .any(|w| w.eq_ignore_ascii_case(b"ultra"));
        let is_ultra = name_has_ultra
            || profile.estimated_bandwidth_gbs >= 750.0
            || profile.last_level_cache_bytes >= 64 * 1024 * 1024;
        if supports_metal4_tensor_ops || profile.is_apple_m5_plus() {
            Self::Metal4Neural { is_ultra }
        } else if is_ultra {
            Self::Ultra
        } else {
            Self::BaseProMax
        }
    }

    #[inline]
    pub fn from_device(dev: &Device) -> Self {
        Self::from_profile(&dev.profile, dev.supports_metal4_tensor_ops)
    }

    #[inline]
    pub const fn is_ultra(self) -> bool {
        matches!(self, Self::Ultra | Self::Metal4Neural { is_ultra: true })
    }

    #[inline]
    pub const fn is_metal4_neural(self) -> bool {
        matches!(self, Self::Metal4Neural { .. })
    }

    /// Recommended periodic prefill batch sync stride (`every_n_layers`) to protect against
    /// IOGPU watchdog timeouts without sacrificing pipelined command-buffer throughput.
    #[inline]
    pub const fn safe_periodic_sync_stride(self) -> usize {
        match self {
            Self::BaseProMax => 4,
            Self::Ultra | Self::Metal4Neural { .. } => 8,
        }
    }

    /// Minimum `64x64` output tile count required before promoting `64x32` (`4sg`, `14.5 KiB`,
    /// 2 TGs/core) to `64x64` (`4sg_bk32`, `10.0 KiB`, 3 TGs/core) so all GPU cores stay saturated.
    /// Live Apple M4 A/B places the exact crossover at `120` tiles (`4096x4096 M=64` `64` tiles
    /// and `5376x8192 M=64` `84` tiles stay on `64x32`, while `21504x5376 M=64` `336` tiles and
    /// all `M >= 128` Gemma-4/4K layers `>= 128` tiles promote to `64x64_4sg_bk32 10K` at `2.83–2.98 TF`).
    #[inline]
    pub const fn min_64x64_grid_tiles(self) -> usize {
        match self {
            Self::BaseProMax => 120,
            Self::Ultra => 160,
            Self::Metal4Neural { is_ultra: true } => 192,
            Self::Metal4Neural { is_ultra: false } => 120,
        }
    }
}

/// Selected Metal-native prefill GEMM tiling kernel.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum MetalPrefillTile {
    /// Metal 4 `cooperative_tensor` (`16x16x16`) when exposed by CubeCL within `<= 32 KiB`.
    Metal4CooperativeTensor16x16,
    /// `64x8x32` `cmma8` (`5 <= batch <= 8`).
    Cmma8_64x8,
    /// `64x16x32` `cmma8` (`9 <= batch <= 16`).
    Cmma8_64x16,
    /// `64x32x64` 4-simdgroup `cmma8` (`128t`, `14.5 KiB` shmem -> 2 TGs/core).
    Cmma8_64x32_4sgBk64,
    /// `64x64x64` 8-simdgroup `cmma8` (`256t`, `20.0 KiB` shmem -> halves weight DRAM reads).
    Cmma8_64x64_8sgBk64,
    /// Legacy `64x32x32` 8-simdgroup `cmma8` (`256t`, `9.5 KiB` shmem).
    Cmma8_64x32_8sgBk32,
    /// Legacy `64x64x32` 8-simdgroup `cmma8` (`256t`, `12.0 KiB` shmem).
    Cmma8_64x64_8sgBk32,
}

impl MetalPrefillTile {
    /// Exact threadgroup (shared) memory footprint in bytes for `U_PROG24` prefill.
    #[inline]
    pub const fn threadgroup_bytes(self) -> usize {
        match self {
            Self::Metal4CooperativeTensor16x16 => 21_504,
            Self::Cmma8_64x8 => (320 + 2560) * 2 + 512 * 4,
            Self::Cmma8_64x16 => (640 + 2560) * 2 + 512 * 4,
            Self::Cmma8_64x32_4sgBk64 => (2304 + 4608) * 2 + 256 * 4,
            Self::Cmma8_64x64_8sgBk64 => (4608 + 4608) * 2 + 512 * 4,
            Self::Cmma8_64x32_8sgBk32 => (1280 + 2560) * 2 + 512 * 4,
            Self::Cmma8_64x64_8sgBk32 => (2560 + 2560) * 2 + 512 * 4,
        }
    }
}

/// Optional explicit Metal CMMA tile override parsed from `DUBU_METAL_CMMA_TILE`.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum MetalTileOverride {
    Auto,
    Force64x64Bk64,
    Force64x32Bk64,
    Legacy,
}

impl MetalTileOverride {
    pub fn from_env() -> Self {
        static OVERRIDE: std::sync::OnceLock<MetalTileOverride> = std::sync::OnceLock::new();
        *OVERRIDE.get_or_init(|| {
            match std::env::var("DUBU_METAL_CMMA_TILE")
                .ok()
                .as_deref()
                .map(str::trim)
            {
                Some("64x64_bk64") | Some("64x64") => Self::Force64x64Bk64,
                Some("64x32_bk64") | Some("4sg_bk64") => Self::Force64x32Bk64,
                Some("legacy") => Self::Legacy,
                _ => Self::Auto,
            }
        })
    }
}

/// Select the optimal Metal `cmma8` / Metal 4 prefill tile within `max_shared_mem_bytes <= 32 KiB`.
#[allow(clippy::too_many_arguments)]
pub fn select_metal_prefill_tile(
    batch: usize,
    rows: usize,
    cols: usize,
    vec2_aligned: bool,
    max_shared_mem_bytes: usize,
    supports_cmma_f16_f32: bool,
    tier: MetalHardwareTier,
    override_mode: MetalTileOverride,
) -> MetalPrefillTile {
    if batch >= 9
        && supports_cmma_f16_f32
        && tier.is_metal4_neural()
        && cols.is_multiple_of(64)
        && max_shared_mem_bytes
            >= MetalPrefillTile::Metal4CooperativeTensor16x16.threadgroup_bytes()
    {
        return MetalPrefillTile::Metal4CooperativeTensor16x16;
    }
    if batch <= 8 {
        return MetalPrefillTile::Cmma8_64x8;
    }
    if batch <= 16 {
        return MetalPrefillTile::Cmma8_64x16;
    }
    let can_bk64 = cols.is_multiple_of(64) && vec2_aligned;
    if override_mode == MetalTileOverride::Legacy || !can_bk64 {
        return if batch <= 32 {
            MetalPrefillTile::Cmma8_64x32_8sgBk32
        } else {
            MetalPrefillTile::Cmma8_64x64_8sgBk32
        };
    }

    let fits_64x64_bk64 =
        max_shared_mem_bytes >= MetalPrefillTile::Cmma8_64x64_8sgBk64.threadgroup_bytes();
    match override_mode {
        MetalTileOverride::Force64x64Bk64 if batch >= 33 && fits_64x64_bk64 => {
            MetalPrefillTile::Cmma8_64x64_8sgBk64
        }
        MetalTileOverride::Force64x32Bk64 => MetalPrefillTile::Cmma8_64x32_4sgBk64,
        _ => {
            // Promote to the `64x64` Metal `cmma8` dispatcher (defaulting to `4sg_bk32` 10.0 KiB,
            // 3 concurrent TGs/core = 384 threads/core, `2.83–2.95 TFLOPS` on Apple M4 across all
            // `cols` including Gemma-4 5376/8192/21504 and `M = 64..=512`) whenever `batch >= 64`
            // and the `64x64` output grid saturates all GPU cores (`>= tier.min_64x64_grid_tiles()`).
            let grid_64x64 = rows.div_ceil(64) * batch.div_ceil(64);
            let promote = batch >= 64 && grid_64x64 >= tier.min_64x64_grid_tiles();
            if fits_64x64_bk64 && promote {
                MetalPrefillTile::Cmma8_64x64_8sgBk64
            } else {
                MetalPrefillTile::Cmma8_64x32_4sgBk64
            }
        }
    }
}

/// Occupancy-aware workgroup size (`128` vs `256` threads) for Apple Silicon `metal-native` GEMV.
///
/// Scales cleanly from 10-core M4 Base through 60–80-core M3/M4/M5 Ultra (`64 MiB` SLC):
/// narrow rows (`<= 2048`), high-BW Max/Ultra (`>= 400 GB/s`, `rows <= 4096`), and Ultra
/// `64 MiB` SLC chips up to `rows <= 8192` use `128t` (4 simdgroups/TG) so every core stays
/// occupied without starving threadgroup scheduling.
#[inline]
pub fn metal_gemv_cdim_for_tier(
    rows: usize,
    estimated_bandwidth_gbs: f64,
    last_level_cache_bytes: usize,
    env_override: Option<u32>,
) -> u32 {
    if let Some(c) = env_override {
        return c;
    }
    let is_ultra = estimated_bandwidth_gbs >= 750.0 || last_level_cache_bytes >= 64 * 1024 * 1024;
    if rows <= 2048
        || (estimated_bandwidth_gbs >= 400.0 && rows <= 4096)
        || (is_ultra && rows <= 8192)
    {
        128
    } else {
        256
    }
}

/// Result of evaluating working-set-guarded Metal concurrent encoder dispatch.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct MetalConcurrentDecision {
    pub allow_concurrent_dispatch: bool,
    pub periodic_sync_stride: usize,
    pub working_set_pct: u64,
}

/// Working-set-guarded policy for adaptive concurrent Metal dispatch.
///
/// Protects constrained 24 GiB UMA hosts (where 20 GiB models consume `> 65%` of allocatable
/// memory and concurrent command encoders risk `IOGPU` watchdog timeouts) while allowing
/// concurrent dispatch on small-model working sets and high-memory (`192–512 GiB`) Ultra hosts.
pub struct MetalConcurrentPolicy;

impl MetalConcurrentPolicy {
    pub fn evaluate(
        profile: &DeviceProfile,
        supports_metal4_tensor_ops: bool,
        working_set_bytes: u64,
        allocatable_uma_bytes: u64,
        grid_cubes: usize,
    ) -> MetalConcurrentDecision {
        let tier = MetalHardwareTier::from_profile(profile, supports_metal4_tensor_ops);
        let periodic_sync_stride = tier.safe_periodic_sync_stride();
        if profile.family != TargetFamily::AppleSilicon
            || !profile.backend_name.eq_ignore_ascii_case("metal-native")
            || allocatable_uma_bytes == 0
        {
            return MetalConcurrentDecision {
                allow_concurrent_dispatch: false,
                periodic_sync_stride,
                working_set_pct: 100,
            };
        }
        let working_set_pct = working_set_bytes.saturating_mul(100) / allocatable_uma_bytes.max(1);
        let max_concurrent_cubes = if tier.is_ultra() { 192 } else { 64 };
        let allow_concurrent_dispatch = working_set_pct <= METAL_CONCURRENT_MAX_UMA_PCT
            && grid_cubes > 0
            && grid_cubes <= max_concurrent_cubes;
        MetalConcurrentDecision {
            allow_concurrent_dispatch,
            periodic_sync_stride,
            working_set_pct,
        }
    }
}
