use std::sync::atomic::{AtomicU8, AtomicUsize, Ordering};

use dubu_core::core::NpuPowerProfile;

/// Outcome of a zero-copy GPU-buffer NPU execution attempt.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ZeroCopyGemmStatus {
    /// Executed directly on GPU buffers without host activation round-trips.
    Executed,
    /// Declined due to numerical safety guards (e.g. `bfp16ebs8` outlier rejection); caller
    /// must NOT waste a GPU->CPU readback retrying the same tensor on host NPU path.
    NumericalDecline,
    /// Zero-copy path unavailable for this shape/buffer/backend; host fallback is allowed.
    Unavailable,
}

static ACTIVE_POWER_PROFILE: AtomicU8 = AtomicU8::new(1); // Balanced
static MAX_NPU_RAM_BYTES_HINT: AtomicUsize = AtomicUsize::new(512 * 1024 * 1024);

pub fn set_active_npu_power_profile(profile: NpuPowerProfile) {
    let v = match profile {
        NpuPowerProfile::MaxPerf => 0,
        NpuPowerProfile::Balanced => 1,
        NpuPowerProfile::MaxEfficiency => 2,
        NpuPowerProfile::Eco => 3,
    };
    ACTIVE_POWER_PROFILE.store(v, Ordering::Release);
}

pub fn active_npu_power_profile() -> NpuPowerProfile {
    match ACTIVE_POWER_PROFILE.load(Ordering::Acquire) {
        0 => NpuPowerProfile::MaxPerf,
        2 => NpuPowerProfile::MaxEfficiency,
        3 => NpuPowerProfile::Eco,
        _ => NpuPowerProfile::Balanced,
    }
}

/// Compact stable identifier for the active power profile (used in compiled graph cache keys).
#[cfg(test)]
pub fn active_power_profile_tag() -> &'static str {
    match active_npu_power_profile() {
        NpuPowerProfile::MaxPerf => "maxperf",
        NpuPowerProfile::Balanced => "balanced",
        NpuPowerProfile::MaxEfficiency => "maxeff",
        NpuPowerProfile::Eco => "eco",
    }
}

/// Record the configured NPU host RAM budget hint so backends size weight BO caches coherently.
pub fn set_max_npu_ram_bytes_hint(bytes: u64) {
    let clamped = (bytes as usize).clamp(128 * 1024 * 1024, 2 * 1024 * 1024 * 1024);
    MAX_NPU_RAM_BYTES_HINT.store(clamped, Ordering::Release);
}

/// Current NPU host RAM budget hint in bytes (defaults to 512 MiB, capped at 2 GiB).
#[cfg_attr(not(any(feature = "hip", target_os = "windows")), allow(dead_code))]
pub fn max_npu_ram_bytes_hint() -> usize {
    MAX_NPU_RAM_BYTES_HINT.load(Ordering::Acquire)
}

/// Shared `DUBU_NPU_PROFILE=1` toggle used uniformly across all 4 NPU backends and `NpuSession`.
pub fn npu_profile_enabled() -> bool {
    static ENABLED: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ENABLED.get_or_init(|| {
        std::env::var("DUBU_NPU_PROFILE").is_ok_and(|v| v == "1" || v.eq_ignore_ascii_case("true"))
    })
}

/// Shape/alignment guard for Qualcomm QNN HTP VTCM-tiled execution: matrices exceeding `4096^2`
/// or unaligned large matrices (`rows * cols > 2048^2` not divisible by 1024) require `batch >= 256`
/// so FastRPC tile-allocation overhead never causes E2E prefill regressions (e.g. Qwen3-4B `pp128`).
#[inline]
pub fn qnn_htp_shape_allowed(batch: usize, rows: usize, cols: usize) -> bool {
    let elems = (rows as u64).saturating_mul(cols as u64);
    if elems > 4096 * 4096 && batch < 256 {
        return false;
    }
    if elems > 2048 * 2048
        && (!rows.is_multiple_of(1024) || !cols.is_multiple_of(1024))
        && batch < 256
    {
        return false;
    }
    true
}

/// Global opt-out check for native quantized NPU graphs (`DUBU_NPU_QUANT_GRAPHS=0`).
pub fn quant_graphs_enabled() -> bool {
    std::env::var_os("DUBU_NPU_QUANT_GRAPHS").is_none_or(|v| v != "0")
}

/// Returns `true` when an execution error came from a numerical outlier/range guard rather than
/// a backend/driver fault, so callers classify it cleanly as a numerical decline.
pub fn is_numerical_guard_error(err: &str) -> bool {
    err.contains("bfp16ebs8 guard") || err.contains("outlier guard")
}

/// Split `dim` into balanced `(offset, len)` tiles each `<= max_tile`.
///
/// Balanced splitting ensures oversized LLM dimensions (such as `5376 -> 2 x 2688` or
/// `21504 -> 2 x 10752`) reuse a single compiled backend graph instead of compiling distinct tail
/// shapes.
pub fn balanced_tile_ranges(dim: usize, max_tile: usize) -> Vec<(usize, usize)> {
    let max_t = max_tile.max(1);
    if dim == 0 {
        return Vec::new();
    }
    if dim <= max_t {
        return vec![(0, dim)];
    }
    let n_tiles = dim.div_ceil(max_t);
    let base = dim / n_tiles;
    let rem = dim % n_tiles;
    let mut out = Vec::with_capacity(n_tiles);
    let mut off = 0usize;
    for i in 0..n_tiles {
        let len = base + usize::from(i < rem);
        out.push((off, len));
        off += len;
    }
    out
}
