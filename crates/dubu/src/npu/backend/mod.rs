pub mod amd_xdna;
pub mod apple_ane;
pub mod intel_npu;
pub mod qnn_htp;
pub mod reference;

use std::collections::{HashMap, VecDeque};
use std::path::PathBuf;
use std::sync::atomic::{AtomicBool, AtomicU8, AtomicU32, AtomicU64, AtomicUsize, Ordering};
use std::sync::{Arc, Mutex, RwLock};
use std::time::Instant;

use crate::core::{
    DType, DeviceProfile, EnergyMeter, NpuBackendKind, NpuCalibration, NpuCapability, NpuMode,
    NpuOffloadConfig, NpuPowerProfile, NpuRuntimeStats, sample_power_telemetry,
};
use crate::hal::{CompiledSubgraph, HalError, SubgraphRegistry};
use crate::ledger::{AllocationKind, BudgetLedger, PhysicalAllocId, ReservationOp, ReservationTxn};
use crate::objects::ObjectId;
use crate::plan::{
    HeteroEngineSpec, NpuThrottleDecision, PlacementPlanner, PowerParetoObjective,
    solve_hetero_m_split_pareto,
};
use crate::topo::{AllocDomainId, ComputeKind, ComputeNodeId, ContentionGroupId};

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
#[cfg_attr(not(target_os = "windows"), allow(dead_code))]
pub(crate) fn active_power_profile_tag() -> &'static str {
    match active_npu_power_profile() {
        NpuPowerProfile::MaxPerf => "maxperf",
        NpuPowerProfile::Balanced => "balanced",
        NpuPowerProfile::MaxEfficiency => "maxeff",
        NpuPowerProfile::Eco => "eco",
    }
}

/// Record the configured NPU host RAM budget hint so backends size weight BO caches coherently.
pub(crate) fn set_max_npu_ram_bytes_hint(bytes: u64) {
    let clamped = (bytes as usize).clamp(128 * 1024 * 1024, 2 * 1024 * 1024 * 1024);
    MAX_NPU_RAM_BYTES_HINT.store(clamped, Ordering::Release);
}

/// Current NPU host RAM budget hint in bytes (defaults to 512 MiB, capped at 2 GiB).
#[cfg_attr(not(any(feature = "hip", target_os = "windows")), allow(dead_code))]
pub(crate) fn max_npu_ram_bytes_hint() -> usize {
    MAX_NPU_RAM_BYTES_HINT.load(Ordering::Acquire)
}

/// Shared `DUBU_NPU_PROFILE=1` toggle used uniformly across all 4 NPU backends and `NpuSession`.
pub(crate) fn npu_profile_enabled() -> bool {
    static ENABLED: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ENABLED.get_or_init(|| {
        std::env::var("DUBU_NPU_PROFILE").is_ok_and(|v| v == "1" || v.eq_ignore_ascii_case("true"))
    })
}

/// Shape/alignment guard for Qualcomm QNN HTP VTCM-tiled execution: matrices exceeding `4096^2`
/// or unaligned large matrices (`rows * cols > 2048^2` not divisible by 1024) require `batch >= 256`
/// so FastRPC tile-allocation overhead never causes E2E prefill regressions (e.g. Qwen3-4B `pp128`).
#[inline]
pub(crate) fn qnn_htp_shape_allowed(batch: usize, rows: usize, cols: usize) -> bool {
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
pub(crate) fn quant_graphs_enabled() -> bool {
    std::env::var_os("DUBU_NPU_QUANT_GRAPHS").is_none_or(|v| v != "0")
}

/// Returns `true` when an execution error came from a numerical outlier/range guard rather than
/// a backend/driver fault, so callers classify it cleanly as a numerical decline.
pub(crate) fn is_numerical_guard_error(err: &str) -> bool {
    err.contains("bfp16ebs8 guard") || err.contains("outlier guard")
}

/// Split `dim` into balanced `(offset, len)` tiles each `<= max_tile`.
///
/// Balanced splitting ensures oversized LLM dimensions (such as `5376 -> 2 x 2688` or
/// `21504 -> 2 x 10752`) reuse a single compiled backend graph instead of compiling distinct tail
/// shapes.
pub(crate) fn balanced_tile_ranges(dim: usize, max_tile: usize) -> Vec<(usize, usize)> {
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

use crate::npu::cache::ArtifactCache;
use crate::npu::error::Result;
use crate::npu::probe::probe_npu;
use crate::npu::registry::ProviderRegistry;

/// Coarse-grained NPU matrix multiplication executor (`out[batch, rows] = x[batch, cols] * W[rows, cols]^T`).
///
/// Designed for compute-bound prefill GEMM offloading (`batch >= prefill_min_batch`), where
/// dispatch overhead is amortized across many tokens.
pub trait GemmExecutor: Send + Sync {
    fn name(&self) -> &'static str;

    fn supports_dtype(&self, dtype: DType) -> bool;

    fn supports_f16_gemm(&self) -> bool {
        false
    }

    /// Optional zero-copy GPU-buffer fast path (`out = x * W_kn^T` directly from GPU memory without
    /// host `read_f32`/`create_f32` round-trips). Returns `Some(true)` on execution, `Some(false)`
    /// on safe decline/fallback to host path, or `None` when not supported by this backend.
    #[allow(clippy::too_many_arguments)]
    fn try_gemm_gpu_buffers(
        &self,
        _dev: &crate::kernels::Device,
        _x: &crate::kernels::GpuBuffer,
        _out: &crate::kernels::GpuBuffer,
        _w_kn_f16: &[u16],
        _batch: usize,
        _cols: usize,
        _rows: usize,
    ) -> Option<bool> {
        None
    }

    /// Extended zero-copy GPU-buffer path distinguishing numerical guard declines from backend
    /// unavailability so callers can avoid wasted GPU->CPU readbacks.
    #[allow(clippy::too_many_arguments)]
    fn try_gemm_gpu_buffers_ex(
        &self,
        dev: &crate::kernels::Device,
        x: &crate::kernels::GpuBuffer,
        out: &crate::kernels::GpuBuffer,
        w_kn_f16: &[u16],
        batch: usize,
        cols: usize,
        rows: usize,
    ) -> ZeroCopyGemmStatus {
        match self.try_gemm_gpu_buffers(dev, x, out, w_kn_f16, batch, cols, rows) {
            Some(true) => ZeroCopyGemmStatus::Executed,
            Some(false) | None => ZeroCopyGemmStatus::Unavailable,
        }
    }

    /// Optional cumulative zero-copy profiling counters `(ops, pack_us, exec_us, unpack_us)`.
    fn zero_copy_profile(&self) -> (u64, u64, u64, u64) {
        (0, 0, 0, 0)
    }

    /// Returns `true` when this executor supports native quantized weight graphs (`W4A16` / `INT4` / `W8A8`).
    fn supports_quantized_gemm(&self, _dtype: DType) -> bool {
        false
    }

    /// Execute `Y[batch, rows] = X[batch, cols] * dequant(W_q4)^T` using block-quantized 4-bit weights.
    #[allow(clippy::too_many_arguments)]
    fn gemm_f32_with_q4_weights(
        &self,
        _x_f32: &[f32],
        _w_q4_packed: &[u8],
        _w_scales_f16: &[u16],
        _batch: usize,
        _cols: usize,
        _rows: usize,
        _block_size: usize,
    ) -> Result<Vec<f32>> {
        Err(crate::npu::error::NpuError::UnsupportedDType(
            "native Q4 quantized GEMM not supported by this NPU executor".into(),
        ))
    }

    /// Execute `Y[batch, rows] = X[batch, cols] * dequant(W_q8)^T` using block-quantized INT8 weights.
    #[allow(clippy::too_many_arguments)]
    fn gemm_f32_with_q8_weights(
        &self,
        _x_f32: &[f32],
        _w_q8: &[i8],
        _w_scales_f16: &[u16],
        _batch: usize,
        _cols: usize,
        _rows: usize,
        _block_size: usize,
    ) -> Result<Vec<f32>> {
        Err(crate::npu::error::NpuError::UnsupportedDType(
            "native Q8 quantized GEMM not supported by this NPU executor".into(),
        ))
    }

    /// Execute `Y[batch, rows] = X[batch, cols] * W[cols, rows]` in IEEE-754 `f16` bits (`u16`).
    fn gemm_f16(
        &self,
        _x_f16: &[u16],
        _w_kn_f16: &[u16],
        _batch: usize,
        _cols: usize,
        _rows: usize,
    ) -> Result<Vec<u16>> {
        Err(crate::npu::error::NpuError::UnsupportedDType(
            "f16 GEMM not supported by this NPU executor".into(),
        ))
    }

    /// Execute `Y[batch, rows] = X[batch, cols] * W[cols, rows]` taking `f32` activations and
    /// `[cols, rows]` `f16` weights.
    fn gemm_f32_with_f16_weights(
        &self,
        _x_f32: &[f32],
        _w_kn_f16: &[u16],
        _batch: usize,
        _cols: usize,
        _rows: usize,
    ) -> Result<Vec<f32>> {
        Err(crate::npu::error::NpuError::UnsupportedDType(
            "f32x f16 GEMM not supported by this NPU executor".into(),
        ))
    }

    /// Execute two projections sharing input `X[batch, cols]`: `W0[cols, rows]` and `W1[cols, rows]`.
    fn gemm_dual_f32_with_f16_weights(
        &self,
        x_f32: &[f32],
        w0_kn_f16: &[u16],
        w1_kn_f16: &[u16],
        batch: usize,
        cols: usize,
        rows: usize,
    ) -> Result<(Vec<f32>, Vec<f32>)> {
        let y0 = self.gemm_f32_with_f16_weights(x_f32, w0_kn_f16, batch, cols, rows)?;
        let y1 = self.gemm_f32_with_f16_weights(x_f32, w1_kn_f16, batch, cols, rows)?;
        Ok((y0, y1))
    }

    #[allow(clippy::too_many_arguments)]
    fn gemm_q8_0_soa(
        &self,
        qs_u32: &[u32],
        scales_u32: &[u32],
        x_f32: &[f32],
        batch: usize,
        rows: usize,
        cols: usize,
        qs_row_stride_u32: usize,
        scales_per_row_u32: usize,
    ) -> Result<Vec<f32>>;

    #[allow(clippy::too_many_arguments)]
    fn gemm_q4_0_soa(
        &self,
        qs_u32: &[u32],
        scales_u32: &[u32],
        x_f32: &[f32],
        batch: usize,
        rows: usize,
        cols: usize,
        scales_per_row_u32: usize,
    ) -> Result<Vec<f32>>;
}

/// Source of speculative draft tokens (either an NPU-hosted draft model or lightweight host drafter).
pub trait DraftTokenSource: Send {
    fn name(&self) -> &'static str;

    fn propose(&mut self, history: &[u32], max_k: usize) -> Result<Vec<u32>>;

    fn on_accepted(&mut self, _accepted: &[u32]) {}

    fn prefetch(&mut self, _predicted_history: &[u32], _max_k: usize) {}

    fn reset(&mut self);

    fn weights_bytes(&self) -> u64;
}

/// Bounded host-RAM LRU cache of transposed `[K, N]` FP16 weight buffers for NPU prefill
/// and WDDM-overflow execution. Freed automatically when the owning `NpuSession` drops.
pub struct HostFp16WeightCache {
    max_bytes: u64,
    used_bytes: u64,
    entries: HashMap<u64, Arc<Vec<u16>>>,
    order: VecDeque<u64>,
}

impl HostFp16WeightCache {
    pub fn new(max_bytes: u64) -> Self {
        Self {
            max_bytes,
            used_bytes: 0,
            entries: HashMap::new(),
            order: VecDeque::new(),
        }
    }

    pub fn used_bytes(&self) -> u64 {
        self.used_bytes
    }

    pub fn has_room_for(&self, bytes: u64) -> bool {
        self.max_bytes > 0 && self.used_bytes.saturating_add(bytes) <= self.max_bytes
    }

    pub fn get(&mut self, key: u64) -> Option<Arc<Vec<u16>>> {
        let val = self.entries.get(&key).map(Arc::clone)?;
        if let Some(pos) = self.order.iter().position(|&k| k == key) {
            self.order.remove(pos);
            self.order.push_back(key);
        }
        Some(val)
    }

    /// Pin `weights` for `key` without evicting previously pinned weights if the budget is full.
    pub fn insert_no_evict(&mut self, key: u64, weights: Arc<Vec<u16>>) -> bool {
        if self.entries.contains_key(&key) {
            return true;
        }
        let bytes = (weights.len() * 2) as u64;
        if !self.has_room_for(bytes) {
            return false;
        }
        self.used_bytes = self.used_bytes.saturating_add(bytes);
        self.entries.insert(key, weights);
        self.order.push_back(key);
        true
    }

    pub fn insert(&mut self, key: u64, weights: Arc<Vec<u16>>) {
        let bytes = (weights.len() * 2) as u64;
        if self.max_bytes == 0 || bytes > self.max_bytes {
            return;
        }
        if let Some(prev) = self.entries.remove(&key) {
            self.used_bytes = self.used_bytes.saturating_sub((prev.len() * 2) as u64);
            if let Some(pos) = self.order.iter().position(|&k| k == key) {
                self.order.remove(pos);
            }
        }
        while self.used_bytes + bytes > self.max_bytes {
            let Some(oldest) = self.order.pop_front() else {
                break;
            };
            if let Some(removed) = self.entries.remove(&oldest) {
                self.used_bytes = self.used_bytes.saturating_sub((removed.len() * 2) as u64);
            }
        }
        self.used_bytes += bytes;
        self.entries.insert(key, weights);
        self.order.push_back(key);
    }
}

/// High-level NPU offload session coordinating capability probing, calibrated routing,
/// artifact caching, telemetry, and transparent GPU fallback.
pub struct NpuSession {
    pub capability: NpuCapability,
    pub config: NpuOffloadConfig,
    calibration_live: RwLock<NpuCalibration>,
    pub cache: ArtifactCache,
    gemm_executor: Option<Arc<dyn GemmExecutor>>,
    weight_cache: Mutex<HostFp16WeightCache>,
    subgraph_registry: RwLock<SubgraphRegistry>,
    decode_contention_throttled: AtomicBool,
    last_throttle_decision: Mutex<Option<NpuThrottleDecision>>,
    budget_ledger: Mutex<Option<(Arc<Mutex<BudgetLedger>>, AllocDomainId)>>,
    next_artifact_phys_id: AtomicU64,
    prefill_chunks_offloaded: AtomicU64,
    prefill_us: AtomicU64,
    gemm_ops_offloaded: AtomicU64,
    draft_steps: AtomicU64,
    draft_tokens_proposed: AtomicU64,
    draft_tokens_accepted: AtomicU64,
    draft_us: AtomicU64,
    compile_cache_hits: AtomicU64,
    compile_cache_misses: AtomicU64,
    fallback_count: AtomicU64,
    consecutive_fallbacks: AtomicU32,
    circuit_open: AtomicBool,
    active_jobs: AtomicUsize,
    fallback_reason: Mutex<Option<String>>,
    rejected_weight_keys: Mutex<std::collections::HashSet<u64>>,
    concurrent_branch_ops: AtomicU64,
    shared_expert_ops: AtomicU64,
    overflow_layer_ops: AtomicU64,
    measured_gflops_bits: AtomicU64,
    zero_copy_ops: AtomicU64,
    quant_ops: AtomicU64,
    fused_ffn_ops: AtomicU64,
    cpu_moe_ops: AtomicU64,
    pack_us: AtomicU64,
    handoff_us: AtomicU64,
    exec_us: AtomicU64,
    unpack_us: AtomicU64,
    lane_telemetry: crate::npu::lane::NpuLaneTelemetry,
}

struct ActiveJobGuard<'a> {
    counter: &'a AtomicUsize,
}

impl Drop for ActiveJobGuard<'_> {
    fn drop(&mut self) {
        self.counter.fetch_sub(1, Ordering::AcqRel);
    }
}

impl NpuSession {
    /// Initialize an NPU session from runtime config using a generic GPU baseline.
    pub fn init(config: NpuOffloadConfig) -> Self {
        let generic_gpu = DeviceProfile::detect("generic", "auto", 32, 32768, false, true);
        Self::init_for_device(&generic_gpu, config)
    }

    /// Initialize an NPU session calibrated against the active host `DeviceProfile`.
    /// Never fails; degrades smoothly to GPU-only when `mode == NpuMode::Off` or unavailable.
    pub fn init_for_device(gpu: &DeviceProfile, config: NpuOffloadConfig) -> Self {
        let effective_profile = if config.mode == NpuMode::Eco {
            NpuPowerProfile::Eco
        } else {
            config.power_profile
        };
        set_active_npu_power_profile(effective_profile);
        let (capability, exec) = if config.mode == NpuMode::Off {
            (
                NpuCapability::unavailable("disabled by --npu-mode off"),
                None,
            )
        } else {
            let _ = crate::npu::deps::ensure_stack_runtime_deps_auto(config.preferred_vendor);
            let registry = ProviderRegistry::with_builtin_providers();
            registry.select(config.preferred_vendor)
        };
        let cache_dir = config
            .cache_dir
            .clone()
            .unwrap_or_else(ArtifactCache::default_cache_dir);
        let cache = ArtifactCache::new(&cache_dir).with_max_bytes(config.max_cache_bytes);
        let calibration = Self::load_or_default_calibration(&cache_dir, gpu, &capability, &config);
        Self::from_parts(capability, config, calibration, cache, exec)
    }

    /// Construct a session backed by the parallel reference NPU executor (for parity tests and eval).
    pub fn with_reference_executor(config: NpuOffloadConfig) -> Self {
        let mut cap = probe_npu();
        if !cap.available {
            cap = NpuCapability {
                available: true,
                vendor: crate::core::NpuVendor::None,
                backend: NpuBackendKind::Reference,
                device_name: "DUBU Reference NPU Executor".to_owned(),
                arch_id: "reference".to_owned(),
                estimated_tops: 10.0,
                supported_dtypes: vec![DType::Q8_0, DType::Q4_0],
                supports_raw_gemm: true,
                supports_stateful_kv: false,
                zero_copy: crate::core::NpuZeroCopyKind::None,
                runtime_path: None,
                unavailable_reason: None,
                fingerprint: "reference-npu".to_owned(),
            };
        }
        let cache_dir = config
            .cache_dir
            .clone()
            .unwrap_or_else(ArtifactCache::default_cache_dir);
        let cache = ArtifactCache::new(&cache_dir).with_max_bytes(config.max_cache_bytes);
        let calibration = NpuCalibration {
            hardware_fingerprint: cap.fingerprint.clone(),
            gpu_prefill_gflops: 1000.0,
            npu_prefill_gflops: 4000.0,
            handoff_overhead_us: 10.0,
            recommended_prefill_min_batch: config.effective_prefill_min_batch(),
            ..NpuCalibration::default()
        };
        Self::from_parts(
            cap,
            config,
            calibration,
            cache,
            Some(Arc::new(reference::ReferenceNpuGemm)),
        )
    }

    pub fn from_parts(
        capability: NpuCapability,
        config: NpuOffloadConfig,
        calibration: NpuCalibration,
        cache: ArtifactCache,
        gemm_executor: Option<Arc<dyn GemmExecutor>>,
    ) -> Self {
        let max_ram = config.max_npu_ram_bytes.unwrap_or(512 * 1024 * 1024);
        set_max_npu_ram_bytes_hint(max_ram);
        Self {
            capability,
            config,
            calibration_live: RwLock::new(calibration),
            cache,
            gemm_executor,
            weight_cache: Mutex::new(HostFp16WeightCache::new(max_ram)),
            subgraph_registry: RwLock::new(SubgraphRegistry::new()),
            decode_contention_throttled: AtomicBool::new(false),
            last_throttle_decision: Mutex::new(None),
            budget_ledger: Mutex::new(None),
            next_artifact_phys_id: AtomicU64::new(1),
            prefill_chunks_offloaded: AtomicU64::new(0),
            prefill_us: AtomicU64::new(0),
            gemm_ops_offloaded: AtomicU64::new(0),
            draft_steps: AtomicU64::new(0),
            draft_tokens_proposed: AtomicU64::new(0),
            draft_tokens_accepted: AtomicU64::new(0),
            draft_us: AtomicU64::new(0),
            compile_cache_hits: AtomicU64::new(0),
            compile_cache_misses: AtomicU64::new(0),
            fallback_count: AtomicU64::new(0),
            consecutive_fallbacks: AtomicU32::new(0),
            circuit_open: AtomicBool::new(false),
            active_jobs: AtomicUsize::new(0),
            fallback_reason: Mutex::new(None),
            rejected_weight_keys: Mutex::new(std::collections::HashSet::new()),
            concurrent_branch_ops: AtomicU64::new(0),
            shared_expert_ops: AtomicU64::new(0),
            overflow_layer_ops: AtomicU64::new(0),
            measured_gflops_bits: AtomicU64::new(0.0f64.to_bits()),
            zero_copy_ops: AtomicU64::new(0),
            quant_ops: AtomicU64::new(0),
            fused_ffn_ops: AtomicU64::new(0),
            cpu_moe_ops: AtomicU64::new(0),
            pack_us: AtomicU64::new(0),
            handoff_us: AtomicU64::new(0),
            exec_us: AtomicU64::new(0),
            unpack_us: AtomicU64::new(0),
            lane_telemetry: crate::npu::lane::NpuLaneTelemetry::default(),
        }
    }

    /// Thread-safe snapshot of the active [`NpuCalibration`] (reflects live warmup updates).
    pub fn calibration_snapshot(&self) -> NpuCalibration {
        self.calibration_live
            .read()
            .map(|g| g.clone())
            .unwrap_or_default()
    }

    /// Replace the active [`NpuCalibration`] in-session.
    pub fn set_calibration(&self, cal: NpuCalibration) {
        if let Ok(mut g) = self.calibration_live.write() {
            *g = cal;
        }
    }

    /// Mutate the active [`NpuCalibration`] in-session.
    pub fn mutate_calibration(&self, f: impl FnOnce(&mut NpuCalibration)) {
        if let Ok(mut g) = self.calibration_live.write() {
            f(&mut g);
        }
    }

    /// Effective Pareto power profile factoring in `NpuMode::Eco` and live battery/thermal state.
    pub fn effective_power_profile(&self) -> NpuPowerProfile {
        if self.config.mode == NpuMode::Eco {
            return NpuPowerProfile::Eco;
        }
        let snap = sample_power_telemetry();
        if snap.should_favor_efficiency() && self.config.power_profile == NpuPowerProfile::Balanced
        {
            NpuPowerProfile::Eco
        } else {
            self.config.power_profile
        }
    }

    /// Returns `true` when silent warmup calibration should be skipped.
    pub fn should_skip_warmup_calibration(&self) -> bool {
        if self.config.mode == NpuMode::Off
            || !self.capability.available
            || !self.supports_f16_gemm()
            || std::env::var_os("DUBU_NPU_SKIP_WARMUP").is_some_and(|v| !v.is_empty() && v != "0")
        {
            return true;
        }
        let cal_path = self.cache.dir().join("npu-calibration.json");
        NpuCalibration::load_from_file(&cal_path)
            .is_ok_and(|existing| existing.hardware_fingerprint == self.capability.fingerprint)
    }

    /// Perform a silent, wall-clock-capped (<= 1s) first-run calibration warmup when
    /// `npu-calibration.json` is missing or fingerprint-mismatched and the NPU supports FP16 GEMM.
    /// Never prints to stdout and never fails model loading.
    pub fn maybe_warmup_calibration(&self, dev: &crate::kernels::Device) {
        if self.should_skip_warmup_calibration() {
            return;
        }
        let cal_path = self.cache.dir().join("npu-calibration.json");
        let Some(exec) = self.gemm_executor.as_ref() else {
            return;
        };
        let t_total = Instant::now();
        let (m, n, k) = (128usize, 1024usize, 1024usize);
        let x_h: Vec<f32> = (0..m * k)
            .map(|i| (((i * 17 + 3) % 29) as f32 - 14.0) * 0.025)
            .collect();
        let mut w_kn = vec![0u16; k * n];
        let mut w_nk_u32 = vec![0u32; n * (k / 2)];
        for r in 0..n {
            for c in 0..k {
                let v = (((r * 13 + c * 7 + 5) % 31) as f32 - 15.0) * 0.02;
                let bits = half::f16::from_f32(v).to_bits();
                w_kn[c * n + r] = bits;
                let wi = r * (k / 2) + (c / 2);
                if c % 2 == 0 {
                    w_nk_u32[wi] |= bits as u32;
                } else {
                    w_nk_u32[wi] |= (bits as u32) << 16;
                }
            }
        }
        let flops = 2.0 * (m as f64) * (n as f64) * (k as f64);

        // Quick NPU warmup (1 run; bail early if compilation exceeds 800 ms budget).
        let npu_warm = exec.gemm_f32_with_f16_weights(&x_h, &w_kn, m, k, n);
        if t_total.elapsed().as_millis() > 800 {
            return;
        }
        let Ok(npu_ref) = npu_warm else {
            return;
        };
        let t_n0 = Instant::now();
        let npu_meter = EnergyMeter::start();
        let mut npu_iters = 0u32;
        for _ in 0..2 {
            if t_total.elapsed().as_millis() > 900 {
                break;
            }
            if exec.gemm_f32_with_f16_weights(&x_h, &w_kn, m, k, n).is_ok() {
                npu_iters += 1;
            }
        }
        let npu_energy = npu_meter.finish();
        if npu_iters == 0 {
            return;
        }
        let npu_s = t_n0.elapsed().as_secs_f64() / npu_iters as f64;
        let npu_gflops = (flops / npu_s.max(1e-9)) / 1e9;

        // GPU timing + parity check.
        let x_gpu = dev.create_f32(&x_h);
        let out_gpu = dev.empty_f32(m * n);
        let partial = dev.empty_f32(64 * 1024);
        let w_gpu = crate::models::WeightMatrix::F16Packed {
            buf: dev.create_u32(&w_nk_u32),
            rows: n,
            cols: k,
        };
        w_gpu.linear(dev, &x_gpu, &out_gpu, &partial, m);
        if dev.sync().is_err() {
            return;
        }
        if let Ok(gpu_ref) = dev.read_f32(&out_gpu) {
            let max_err = gpu_ref
                .iter()
                .zip(npu_ref.iter())
                .map(|(a, b)| (a - b).abs())
                .fold(0.0f32, f32::max);
            if !max_err.is_finite() || max_err >= 1e-2 {
                tracing::debug!(
                    max_err,
                    "skipping warmup npu-calibration.json write after parity check"
                );
                return;
            }
        }
        let t_g0 = Instant::now();
        let gpu_meter = EnergyMeter::start();
        w_gpu.linear(dev, &x_gpu, &out_gpu, &partial, m);
        if dev.sync().is_err() {
            return;
        }
        let gpu_energy = gpu_meter.finish();
        let gpu_s = t_g0.elapsed().as_secs_f64();
        let gpu_gflops = (flops / gpu_s.max(1e-9)) / 1e9;
        self.set_measured_gflops(npu_gflops);

        let prev = self.calibration_snapshot();
        let cal = NpuCalibration {
            hardware_fingerprint: self.capability.fingerprint.clone(),
            gpu_prefill_gflops: gpu_gflops,
            npu_prefill_gflops: npu_gflops,
            handoff_overhead_us: prev.handoff_overhead_us,
            recommended_prefill_min_batch: if npu_gflops >= gpu_gflops * 0.45 {
                64
            } else {
                128
            },
            gpu_avg_watts: gpu_energy.avg_watts.unwrap_or(prev.gpu_avg_watts),
            npu_avg_watts: npu_energy.avg_watts.unwrap_or(prev.npu_avg_watts),
            concurrent_avg_watts: prev.concurrent_avg_watts,
            package_tdp_watts: prev.package_tdp_watts,
            concurrent_contention_eta: prev.concurrent_contention_eta,
        };
        self.set_calibration(cal.clone());
        let _ = cal.save_to_file(&cal_path);
    }

    fn load_or_default_calibration(
        cache_dir: &std::path::Path,
        gpu: &DeviceProfile,
        cap: &NpuCapability,
        cfg: &NpuOffloadConfig,
    ) -> NpuCalibration {
        let cal_path: PathBuf = cache_dir.join("npu-calibration.json");
        if let Ok(mut loaded) = NpuCalibration::load_from_file(&cal_path)
            && loaded.hardware_fingerprint == cap.fingerprint
        {
            let user_min = cfg.effective_prefill_min_batch();
            if user_min < NpuOffloadConfig::default().prefill_min_batch
                && loaded.recommended_prefill_min_batch > user_min
            {
                loaded.recommended_prefill_min_batch = user_min;
            }
            return loaded;
        }
        NpuCalibration::default_for_hardware(gpu, cap, cfg.effective_prefill_min_batch())
    }

    pub fn has_gemm_executor(&self) -> bool {
        self.gemm_executor.is_some()
    }

    pub fn supports_f16_gemm(&self) -> bool {
        self.gemm_executor
            .as_ref()
            .is_some_and(|e| e.supports_f16_gemm())
    }

    pub fn gemm_executor(&self) -> Option<&Arc<dyn GemmExecutor>> {
        self.gemm_executor.as_ref()
    }

    pub fn is_circuit_open(&self) -> bool {
        self.circuit_open.load(Ordering::Acquire)
    }

    pub fn reset_circuit(&self) {
        self.consecutive_fallbacks.store(0, Ordering::Release);
        self.circuit_open.store(false, Ordering::Release);
    }

    fn try_acquire_job(&self) -> Option<ActiveJobGuard<'_>> {
        let limit = self.config.effective_max_concurrent_jobs();
        let mut cur = self.active_jobs.load(Ordering::Acquire);
        loop {
            if cur >= limit {
                return None;
            }
            match self.active_jobs.compare_exchange_weak(
                cur,
                cur + 1,
                Ordering::AcqRel,
                Ordering::Acquire,
            ) {
                Ok(_) => {
                    return Some(ActiveJobGuard {
                        counter: &self.active_jobs,
                    });
                }
                Err(next) => cur = next,
            }
        }
    }

    /// Returns `true` when prefill GEMM offload is enabled by mode, circuit breaker is closed,
    /// concurrency headroom exists, and calibrated cost model predicts sufficient speedup.
    pub fn should_offload_prefill_gemm(
        &self,
        dtype: DType,
        batch: usize,
        rows: usize,
        cols: usize,
    ) -> bool {
        if batch <= 1 || self.is_decode_contention_throttled() {
            return false;
        }
        if !self.capability.available
            || !self.config.mode.allows_prefill()
            || self.is_circuit_open()
        {
            return false;
        }
        if self.active_jobs.load(Ordering::Acquire) >= self.config.effective_max_concurrent_jobs() {
            return false;
        }
        let Some(exec) = &self.gemm_executor else {
            return false;
        };
        if !exec.supports_dtype(dtype) {
            return false;
        }
        if batch < self.config.effective_prefill_min_batch() {
            return false;
        }
        match self.config.mode {
            NpuMode::Eco | NpuMode::Prefill => true,
            NpuMode::Auto | NpuMode::Hybrid => {
                if matches!(self.capability.backend, NpuBackendKind::QualcommQnnHtp)
                    && !qnn_htp_shape_allowed(batch, rows, cols)
                {
                    return false;
                }
                self.calibration_snapshot()
                    .should_offload_prefill_with_margin(
                        batch,
                        rows,
                        cols,
                        self.config.effective_min_speedup_ratio(),
                    )
            }
            NpuMode::Off | NpuMode::Draft => false,
        }
    }

    /// Returns `true` when concurrent GPU||NPU split execution should offload a parallel branch
    /// (`Gate||Up`, `K||V`, or `Shared Expert || Routed MoE`) onto the NPU even when sequential
    /// NPU-only speed is below `min_speedup_ratio` (`>= 45%` of GPU speed suffices for overlap gains).
    pub fn should_parallel_split_gemm(
        &self,
        dtype: DType,
        batch: usize,
        rows: usize,
        cols: usize,
    ) -> bool {
        if batch <= 1 || self.is_decode_contention_throttled() {
            return false;
        }
        if !self.capability.available
            || !self.config.mode.allows_prefill()
            || !self.config.parallel_split
            || self.is_circuit_open()
        {
            return false;
        }
        if matches!(self.capability.backend, NpuBackendKind::QualcommQnnHtp)
            && !qnn_htp_shape_allowed(batch, rows, cols)
        {
            return false;
        }
        if self.active_jobs.load(Ordering::Acquire) >= self.config.effective_max_concurrent_jobs() {
            return false;
        }
        let Some(exec) = &self.gemm_executor else {
            return false;
        };
        if !exec.supports_dtype(dtype) {
            return false;
        }
        if batch < self.config.effective_prefill_min_batch() {
            return false;
        }
        match self.config.mode {
            NpuMode::Eco => false, // Eco avoids concurrent GPU+NPU package power spikes.
            NpuMode::Prefill => true,
            NpuMode::Auto | NpuMode::Hybrid => {
                let cal = self.calibration_snapshot();
                let mac_work = (batch as u64)
                    .saturating_mul(rows as u64)
                    .saturating_mul(cols as u64);
                batch >= cal.recommended_prefill_min_batch.max(1)
                    && mac_work >= 128 * 2048 * 2048
                    && cal.npu_prefill_gflops > 0.0
                    && cal.npu_prefill_gflops >= 0.45 * cal.gpu_prefill_gflops
            }
            NpuMode::Off | NpuMode::Draft => false,
        }
    }

    /// Returns `true` when hot-path weight lookup must stay strictly non-blocking (never stall
    /// TTFT on lazy CPU FP16 dequantization). Enabled by default for `NpuMode::Auto` unless
    /// overridden via `DUBU_NPU_SYNC_DEQUANT=1`.
    pub fn should_use_nonblocking_weight_cache(&self) -> bool {
        if std::env::var_os("DUBU_NPU_SYNC_DEQUANT").is_some_and(|v| v == "1") {
            return false;
        }
        self.config.mode == NpuMode::Auto
    }

    /// Solve an optimal token-dimension (`M`-split) `(m_gpu, m_npu)` partition for overlapping a
    /// prefill GEMM across GPU and NPU using the power-performance Pareto solver with shared
    /// `PackageTdp` DVFS coupling and live battery/thermal awareness.
    pub fn plan_hetero_m_split(
        &self,
        batch: usize,
        rows: usize,
        cols: usize,
        zero_copy: bool,
    ) -> Option<(usize, usize)> {
        const MIN_SPEEDUP_RATIO: f64 = 1.04;
        if batch < 2
            || rows == 0
            || cols == 0
            || self.is_decode_contention_throttled()
            || !self.capability.available
            || !self.config.mode.allows_prefill()
            || !self.config.parallel_split
            || self.is_circuit_open()
        {
            return None;
        }
        let cal = self.calibration_snapshot();
        if !cal.gpu_prefill_gflops.is_finite()
            || !cal.npu_prefill_gflops.is_finite()
            || cal.gpu_prefill_gflops <= 0.0
            || cal.npu_prefill_gflops <= 0.0
        {
            return None;
        }
        let gpu_tflops = cal.gpu_prefill_gflops.max(1.0) / 1000.0;
        let npu_tflops = cal.npu_prefill_gflops.max(1.0) / 1000.0;
        let (handoff_us, handoff_us_per_mb, align_m, max_chunk_m) = match self.capability.backend {
            NpuBackendKind::AmdXrt => {
                let align = if batch >= 64 { 64usize } else { 16usize };
                let (h_us, h_mb) = if zero_copy {
                    (20.0, 0.0)
                } else {
                    (cal.handoff_overhead_us.max(0.0), 40.0)
                };
                (h_us, h_mb, align, 0usize)
            }
            NpuBackendKind::AppleCoreMl => {
                let align = if batch >= 32 { 16usize } else { 1usize };
                let (h_us, h_mb) = if zero_copy {
                    (18.0, 0.0)
                } else {
                    (cal.handoff_overhead_us.max(0.0), 35.0)
                };
                (h_us, h_mb, align, 256usize)
            }
            NpuBackendKind::IntelOpenVino => {
                // Guard against oversized direct dispatches and keep chunks aligned to static tiles.
                let align = if batch >= 32 { 32usize } else { 1usize };
                let (h_us, h_mb) = if zero_copy {
                    (30.0, 0.0)
                } else {
                    (cal.handoff_overhead_us.max(0.0), 45.0)
                };
                (h_us, h_mb, align, 256usize)
            }
            NpuBackendKind::QualcommQnnHtp | NpuBackendKind::WindowsMlQnn => {
                let align = if batch >= 32 { 32usize } else { 1usize };
                let (h_us, h_mb) = if zero_copy {
                    (25.0, 0.0)
                } else {
                    (cal.handoff_overhead_us.max(0.0), 40.0)
                };
                (h_us, h_mb, align, 256usize)
            }
            _ => {
                let align = if batch >= 32 { 16usize } else { 1usize };
                let (h_us, h_mb) = if zero_copy {
                    (25.0, 0.0)
                } else {
                    (cal.handoff_overhead_us.max(0.0), 40.0)
                };
                (h_us, h_mb, align, 0usize)
            }
        };
        let tdp_grp = (cal.package_tdp_watts > 0.0).then_some(ContentionGroupId(0));

        let engines = [
            HeteroEngineSpec {
                node_id: ComputeNodeId(0),
                name: "gpu".to_owned(),
                kind: ComputeKind::IntegratedGpu,
                eff_tflops: gpu_tflops,
                eff_bw_bytes_per_sec: 1.0e15, // prefill compute-bound override matching legacy test model
                dispatch_overhead_us: 0.0,
                handoff_us_per_mb: 0.0,
                min_chunk_m: 1,
                align_m: 1,
                max_chunk_m: 0,
                contention_group: tdp_grp,
                active_power_watts: cal.gpu_avg_watts.max(0.0),
                idle_power_watts: 0.0,
                package_tdp_group: tdp_grp,
            },
            HeteroEngineSpec {
                node_id: ComputeNodeId(1),
                name: "npu".to_owned(),
                kind: ComputeKind::Npu,
                eff_tflops: npu_tflops,
                eff_bw_bytes_per_sec: 1.0e15,
                dispatch_overhead_us: handoff_us,
                handoff_us_per_mb,
                min_chunk_m: align_m,
                align_m,
                max_chunk_m,
                contention_group: tdp_grp,
                active_power_watts: cal.npu_avg_watts.max(0.0),
                idle_power_watts: 0.0,
                package_tdp_group: tdp_grp,
            },
        ];
        let eta = cal.concurrent_contention_eta.clamp(0.35, 1.0);
        let eff_profile = self.effective_power_profile();
        let objective = PowerParetoObjective {
            profile: eff_profile,
            power_budget_watts: self.config.power_budget_watts,
            package_tdp_watts: (cal.package_tdp_watts > 0.0).then_some(cal.package_tdp_watts),
            alpha_energy: if eff_profile == NpuPowerProfile::Balanced {
                1.0
            } else {
                0.0
            },
        };
        let plan = solve_hetero_m_split_pareto(
            &engines,
            batch,
            rows,
            cols,
            &[1.0, eta],
            MIN_SPEEDUP_RATIO,
            objective,
        );
        if plan.should_split && plan.counts[0] > 0 && plan.counts[1] > 0 {
            Some((plan.counts[0], plan.counts[1]))
        } else {
            None
        }
    }

    /// Compute token-dimension (`M`-split) `(m_gpu, m_npu)` partition for overlapping a single
    /// prefill GEMM across GPU and NPU weighted by calibrated throughput and handoff overhead.
    /// Returns `None` when splitting is disabled or predicted not to beat GPU-only execution.
    pub fn compute_m_split(
        &self,
        dtype: DType,
        batch: usize,
        rows: usize,
        cols: usize,
    ) -> Option<(usize, usize)> {
        if batch < 2
            || !self.config.parallel_split
            || !self.should_parallel_split_gemm(dtype, batch, rows, cols)
        {
            return None;
        }
        let cal = self.calibration_snapshot();
        let g_gf = cal.gpu_prefill_gflops.max(1.0);
        let n_gf = cal.npu_prefill_gflops;
        if !n_gf.is_finite() || n_gf <= 0.0 {
            return None;
        }
        let align = match self.capability.backend {
            NpuBackendKind::AmdXrt => 64usize,
            NpuBackendKind::QualcommQnnHtp | NpuBackendKind::IntelOpenVino => 32usize,
            _ => 16usize,
        };
        if batch < 2 * align {
            return None;
        }
        let max_npu = ((batch - 1) / align) * align;
        if max_npu < align {
            return None;
        }
        let npu_share = n_gf / (g_gf + n_gf);
        let raw_npu = ((batch as f64) * npu_share).round() as usize;
        let m_npu = ((raw_npu / align) * align).clamp(align, max_npu);
        if m_npu == 0 || m_npu >= batch {
            return None;
        }
        let m_gpu = batch - m_npu;
        let flop_per_tok = 2.0 * (rows as f64) * (cols as f64);
        let t_gpu_only_us = (flop_per_tok * (batch as f64)) / (g_gf * 1.0e3);
        let t_gpu_slice_us = (flop_per_tok * (m_gpu as f64)) / (g_gf * 1.0e3);
        let t_npu_slice_us =
            cal.handoff_overhead_us + (flop_per_tok * (m_npu as f64)) / (n_gf * 1.0e3);
        let t_split_us = t_gpu_slice_us.max(t_npu_slice_us);
        if self.config.mode == NpuMode::Prefill
            || t_split_us * self.config.effective_min_speedup_ratio() < t_gpu_only_us
        {
            Some((m_gpu, m_npu))
        } else {
            None
        }
    }

    #[allow(clippy::too_many_arguments)]
    pub fn try_gemm_q8_0_soa(
        &self,
        qs_u32: &[u32],
        scales_u32: &[u32],
        x_f32: &[f32],
        batch: usize,
        rows: usize,
        cols: usize,
        qs_row_stride_u32: usize,
        scales_per_row_u32: usize,
    ) -> Option<Vec<f32>> {
        if !self.should_offload_prefill_gemm(DType::Q8_0, batch, rows, cols) {
            return None;
        }
        let _guard = self.try_acquire_job()?;
        let exec = self.gemm_executor.as_ref()?;
        let t0 = Instant::now();
        match exec.gemm_q8_0_soa(
            qs_u32,
            scales_u32,
            x_f32,
            batch,
            rows,
            cols,
            qs_row_stride_u32,
            scales_per_row_u32,
        ) {
            Ok(out) => {
                let us = t0.elapsed().as_micros() as u64;
                self.consecutive_fallbacks.store(0, Ordering::Release);
                self.prefill_us.fetch_add(us, Ordering::Relaxed);
                self.exec_us.fetch_add(us, Ordering::Relaxed);
                self.gemm_ops_offloaded.fetch_add(1, Ordering::Relaxed);
                Some(out)
            }
            Err(e) => {
                self.record_fallback(format!("q8_0 gemm fallback: {e}"));
                None
            }
        }
    }

    #[allow(clippy::too_many_arguments)]
    pub fn try_gemm_q4_0_soa(
        &self,
        qs_u32: &[u32],
        scales_u32: &[u32],
        x_f32: &[f32],
        batch: usize,
        rows: usize,
        cols: usize,
        scales_per_row_u32: usize,
    ) -> Option<Vec<f32>> {
        if !self.should_offload_prefill_gemm(DType::Q4_0, batch, rows, cols) {
            return None;
        }
        let _guard = self.try_acquire_job()?;
        let exec = self.gemm_executor.as_ref()?;
        let t0 = Instant::now();
        match exec.gemm_q4_0_soa(
            qs_u32,
            scales_u32,
            x_f32,
            batch,
            rows,
            cols,
            scales_per_row_u32,
        ) {
            Ok(out) => {
                let us = t0.elapsed().as_micros() as u64;
                self.consecutive_fallbacks.store(0, Ordering::Release);
                self.prefill_us.fetch_add(us, Ordering::Relaxed);
                self.exec_us.fetch_add(us, Ordering::Relaxed);
                self.gemm_ops_offloaded.fetch_add(1, Ordering::Relaxed);
                Some(out)
            }
            Err(e) => {
                self.record_fallback(format!("q4_0 gemm fallback: {e}"));
                None
            }
        }
    }

    fn run_f16_gemm_internal(
        &self,
        split: bool,
        x_f32: &[f32],
        w_kn_f16: &[u16],
        batch: usize,
        rows: usize,
        cols: usize,
    ) -> Option<Vec<f32>> {
        if !self.supports_f16_gemm() {
            return None;
        }
        let allowed = if split {
            self.should_parallel_split_gemm(DType::F16, batch, rows, cols)
        } else {
            self.should_offload_prefill_gemm(DType::F16, batch, rows, cols)
        };
        if !allowed {
            return None;
        }
        let _guard = self.try_acquire_job()?;
        let exec = self.gemm_executor.as_ref()?;
        let t0 = Instant::now();
        match exec.gemm_f32_with_f16_weights(x_f32, w_kn_f16, batch, cols, rows) {
            Ok(out) => {
                let us = t0.elapsed().as_micros() as u64;
                self.consecutive_fallbacks.store(0, Ordering::Release);
                self.prefill_us.fetch_add(us, Ordering::Relaxed);
                self.exec_us.fetch_add(us, Ordering::Relaxed);
                self.gemm_ops_offloaded.fetch_add(1, Ordering::Relaxed);
                if us > 0 {
                    let gf = (2.0 * (batch as f64) * (rows as f64) * (cols as f64))
                        / ((us as f64) * 1.0e3);
                    self.measured_gflops_bits
                        .store(gf.to_bits(), Ordering::Relaxed);
                    if npu_profile_enabled() {
                        eprintln!(
                            "[dubu-npu-profile] backend={} op=gemm_f16 split={split} [{batch}x{cols}x{rows}] total={us}us tflops={:.2}",
                            exec.name(),
                            gf / 1000.0
                        );
                    }
                }
                Some(out)
            }
            Err(e) => {
                if is_numerical_guard_error(&e.to_string()) {
                    self.record_numerical_decline(format!("f16 gemm guard decline: {e}"));
                } else {
                    self.record_fallback(format!("f16 gemm fallback: {e}"));
                }
                None
            }
        }
    }

    /// Attempt zero-copy GPU-buffer GEMM execution distinguishing numerical guard declines
    /// from backend unavailability (prevents wasted GPU->CPU readback after outlier guard trips).
    #[allow(clippy::too_many_arguments)]
    pub fn try_gemm_gpu_buffers_ex(
        &self,
        dev: &crate::kernels::Device,
        x: &crate::kernels::GpuBuffer,
        out: &crate::kernels::GpuBuffer,
        w_kn_f16: &[u16],
        batch: usize,
        rows: usize,
        cols: usize,
    ) -> ZeroCopyGemmStatus {
        if !self.should_offload_prefill_gemm(DType::F16, batch, rows, cols) {
            return ZeroCopyGemmStatus::Unavailable;
        }
        let Some(_guard) = self.try_acquire_job() else {
            return ZeroCopyGemmStatus::Unavailable;
        };
        let Some(exec) = self.gemm_executor.as_ref() else {
            return ZeroCopyGemmStatus::Unavailable;
        };
        let t0 = Instant::now();
        let before = exec.zero_copy_profile();
        let status = exec.try_gemm_gpu_buffers_ex(dev, x, out, w_kn_f16, batch, cols, rows);
        if status == ZeroCopyGemmStatus::Executed {
            let us = t0.elapsed().as_micros() as u64;
            let after = exec.zero_copy_profile();
            let d_pack = after.1.saturating_sub(before.1);
            let d_exec = after.2.saturating_sub(before.2);
            let d_unpack = after.3.saturating_sub(before.3);
            if after.0 > before.0 {
                self.record_zero_copy_op(d_pack, d_exec, d_unpack);
            } else {
                self.record_zero_copy_op(0, us, 0);
            }
            self.consecutive_fallbacks.store(0, Ordering::Release);
            self.prefill_us.fetch_add(us, Ordering::Relaxed);
            self.gemm_ops_offloaded.fetch_add(1, Ordering::Relaxed);
            if us > 0 {
                let gf =
                    (2.0 * (batch as f64) * (rows as f64) * (cols as f64)) / ((us as f64) * 1.0e3);
                self.measured_gflops_bits
                    .store(gf.to_bits(), Ordering::Relaxed);
            }
        } else if status == ZeroCopyGemmStatus::NumericalDecline {
            self.record_numerical_decline("zero-copy bfp16ebs8 GPU outlier guard triggered");
        }
        status
    }

    /// Attempt zero-copy GPU-buffer GEMM execution (no host activation round-trip) when the
    /// active backend implements it (e.g., AMD XDNA 2 HIP `dma-buf` / `hipHostRegister`).
    #[allow(clippy::too_many_arguments)]
    pub fn try_gemm_gpu_buffers(
        &self,
        dev: &crate::kernels::Device,
        x: &crate::kernels::GpuBuffer,
        out: &crate::kernels::GpuBuffer,
        w_kn_f16: &[u16],
        batch: usize,
        rows: usize,
        cols: usize,
    ) -> Option<bool> {
        match self.try_gemm_gpu_buffers_ex(dev, x, out, w_kn_f16, batch, rows, cols) {
            ZeroCopyGemmStatus::Executed => Some(true),
            ZeroCopyGemmStatus::NumericalDecline => Some(false),
            ZeroCopyGemmStatus::Unavailable => None,
        }
    }

    /// Execute an `f32 x f16` GEMM (`out[batch, rows] = x[batch, cols] * W_kn[cols, rows]`)
    /// on the active NPU executor when prefill offload policy permits.
    pub fn try_gemm_f32_with_f16_weights(
        &self,
        dtype: DType,
        x_f32: &[f32],
        w_kn_f16: &[u16],
        batch: usize,
        rows: usize,
        cols: usize,
    ) -> Option<Vec<f32>> {
        let _ = dtype;
        self.run_f16_gemm_internal(false, x_f32, w_kn_f16, batch, rows, cols)
    }

    /// Execute an `f32 x f16` GEMM on the NPU for a concurrent GPU||NPU split branch.
    pub fn try_gemm_f32_with_f16_weights_split(
        &self,
        dtype: DType,
        x_f32: &[f32],
        w_kn_f16: &[u16],
        batch: usize,
        rows: usize,
        cols: usize,
    ) -> Option<Vec<f32>> {
        let _ = dtype;
        self.run_f16_gemm_internal(true, x_f32, w_kn_f16, batch, rows, cols)
    }

    #[allow(clippy::too_many_arguments)]
    fn run_dual_f16_gemm_internal(
        &self,
        split: bool,
        x_f32: &[f32],
        w0_kn_f16: &[u16],
        w1_kn_f16: &[u16],
        batch: usize,
        rows: usize,
        cols: usize,
    ) -> Option<(Vec<f32>, Vec<f32>)> {
        if !self.supports_f16_gemm() {
            return None;
        }
        let allowed = if split {
            self.should_parallel_split_gemm(DType::F16, batch, rows * 2, cols)
        } else {
            self.should_offload_prefill_gemm(DType::F16, batch, rows * 2, cols)
        };
        if !allowed {
            return None;
        }
        let _guard = self.try_acquire_job()?;
        let exec = self.gemm_executor.as_ref()?;
        let t0 = Instant::now();
        match exec.gemm_dual_f32_with_f16_weights(x_f32, w0_kn_f16, w1_kn_f16, batch, cols, rows) {
            Ok((y0, y1)) => {
                let us = t0.elapsed().as_micros() as u64;
                self.consecutive_fallbacks.store(0, Ordering::Release);
                self.prefill_us.fetch_add(us, Ordering::Relaxed);
                self.exec_us.fetch_add(us, Ordering::Relaxed);
                self.gemm_ops_offloaded.fetch_add(2, Ordering::Relaxed);
                if npu_profile_enabled() && us > 0 {
                    let gf = (4.0 * (batch as f64) * (rows as f64) * (cols as f64))
                        / ((us as f64) * 1.0e3);
                    eprintln!(
                        "[dubu-npu-profile] backend={} op=dual_gemm_f16 split={split} [{batch}x{cols}x{rows}] total={us}us tflops={:.2}",
                        exec.name(),
                        gf / 1000.0
                    );
                }
                Some((y0, y1))
            }
            Err(e) => {
                if is_numerical_guard_error(&e.to_string()) {
                    self.record_numerical_decline(format!("dual f16 gemm guard decline: {e}"));
                } else {
                    self.record_fallback(format!("dual f16 gemm fallback: {e}"));
                }
                None
            }
        }
    }

    /// Execute two projections sharing input `x_f32[batch, cols]` on the NPU (e.g. `Gate` + `Up`).
    pub fn try_gemm_dual_f32_with_f16_weights(
        &self,
        x_f32: &[f32],
        w0_kn_f16: &[u16],
        w1_kn_f16: &[u16],
        batch: usize,
        rows: usize,
        cols: usize,
    ) -> Option<(Vec<f32>, Vec<f32>)> {
        self.run_dual_f16_gemm_internal(false, x_f32, w0_kn_f16, w1_kn_f16, batch, rows, cols)
    }

    /// Execute two shared-input projections on the NPU for a concurrent MoE/shared-expert split.
    pub fn try_gemm_dual_f32_with_f16_weights_split(
        &self,
        x_f32: &[f32],
        w0_kn_f16: &[u16],
        w1_kn_f16: &[u16],
        batch: usize,
        rows: usize,
        cols: usize,
    ) -> Option<(Vec<f32>, Vec<f32>)> {
        self.run_dual_f16_gemm_internal(true, x_f32, w0_kn_f16, w1_kn_f16, batch, rows, cols)
    }

    /// Returns `true` when the active executor supports native quantized weight graphs (`Q4_0` / `Q8_0`).
    pub fn supports_quantized_gemm(&self, dtype: DType) -> bool {
        self.gemm_executor
            .as_ref()
            .is_some_and(|e| e.supports_quantized_gemm(dtype))
    }

    /// Execute `out[batch, rows] = x[batch, cols] * dequant(W_q4)^T` on the active NPU executor
    /// when prefill offload policy and executor support permit.
    #[allow(clippy::too_many_arguments)]
    pub fn try_gemm_f32_with_q4_weights(
        &self,
        x_f32: &[f32],
        w_q4_packed: &[u8],
        w_scales_f16: &[u16],
        batch: usize,
        rows: usize,
        cols: usize,
        block_size: usize,
    ) -> Option<Vec<f32>> {
        if !self.supports_quantized_gemm(DType::Q4_0)
            || !self.should_offload_prefill_gemm(DType::Q4_0, batch, rows, cols)
        {
            return None;
        }
        let _guard = self.try_acquire_job()?;
        let exec = self.gemm_executor.as_ref()?;
        let t0 = Instant::now();
        match exec.gemm_f32_with_q4_weights(
            x_f32,
            w_q4_packed,
            w_scales_f16,
            batch,
            cols,
            rows,
            block_size,
        ) {
            Ok(out) => {
                let us = t0.elapsed().as_micros() as u64;
                self.consecutive_fallbacks.store(0, Ordering::Release);
                self.prefill_us.fetch_add(us, Ordering::Relaxed);
                self.exec_us.fetch_add(us, Ordering::Relaxed);
                self.gemm_ops_offloaded.fetch_add(1, Ordering::Relaxed);
                self.quant_ops.fetch_add(1, Ordering::Relaxed);
                if us > 0 {
                    let gf = (2.0 * (batch as f64) * (rows as f64) * (cols as f64))
                        / ((us as f64) * 1.0e3);
                    self.measured_gflops_bits
                        .store(gf.to_bits(), Ordering::Relaxed);
                    if npu_profile_enabled() {
                        eprintln!(
                            "[dubu-npu-profile] backend={} op=quant_q4_gemm [{batch}x{cols}x{rows}] bs={block_size} total={us}us tflops={:.2}",
                            exec.name(),
                            gf / 1000.0
                        );
                    }
                }
                Some(out)
            }
            Err(e) => {
                self.record_fallback(format!("quant Q4 gemm fallback: {e}"));
                None
            }
        }
    }

    /// Execute `out[batch, rows] = x[batch, cols] * dequant(W_q8)^T` on the active NPU executor
    /// when prefill offload policy and executor support permit.
    #[allow(clippy::too_many_arguments)]
    pub fn try_gemm_f32_with_q8_weights(
        &self,
        x_f32: &[f32],
        w_q8: &[i8],
        w_scales_f16: &[u16],
        batch: usize,
        rows: usize,
        cols: usize,
        block_size: usize,
    ) -> Option<Vec<f32>> {
        if !self.supports_quantized_gemm(DType::Q8_0)
            || !self.should_offload_prefill_gemm(DType::Q8_0, batch, rows, cols)
        {
            return None;
        }
        let _guard = self.try_acquire_job()?;
        let exec = self.gemm_executor.as_ref()?;
        let t0 = Instant::now();
        match exec.gemm_f32_with_q8_weights(
            x_f32,
            w_q8,
            w_scales_f16,
            batch,
            cols,
            rows,
            block_size,
        ) {
            Ok(out) => {
                let us = t0.elapsed().as_micros() as u64;
                self.consecutive_fallbacks.store(0, Ordering::Release);
                self.prefill_us.fetch_add(us, Ordering::Relaxed);
                self.exec_us.fetch_add(us, Ordering::Relaxed);
                self.gemm_ops_offloaded.fetch_add(1, Ordering::Relaxed);
                self.quant_ops.fetch_add(1, Ordering::Relaxed);
                if us > 0 {
                    let gf = (2.0 * (batch as f64) * (rows as f64) * (cols as f64))
                        / ((us as f64) * 1.0e3);
                    self.measured_gflops_bits
                        .store(gf.to_bits(), Ordering::Relaxed);
                    if npu_profile_enabled() {
                        eprintln!(
                            "[dubu-npu-profile] backend={} op=quant_q8_gemm [{batch}x{cols}x{rows}] bs={block_size} total={us}us tflops={:.2}",
                            exec.name(),
                            gf / 1000.0
                        );
                    }
                }
                Some(out)
            }
            Err(e) => {
                self.record_fallback(format!("quant Q8 gemm fallback: {e}"));
                None
            }
        }
    }

    pub fn record_concurrent_branch_op(&self) {
        self.concurrent_branch_ops.fetch_add(1, Ordering::Relaxed);
    }

    pub fn record_zero_copy_op(&self, pack_us: u64, exec_us: u64, unpack_us: u64) {
        self.zero_copy_ops.fetch_add(1, Ordering::Relaxed);
        if pack_us > 0 {
            self.pack_us.fetch_add(pack_us, Ordering::Relaxed);
        }
        if exec_us > 0 {
            self.exec_us.fetch_add(exec_us, Ordering::Relaxed);
        }
        if unpack_us > 0 {
            self.unpack_us.fetch_add(unpack_us, Ordering::Relaxed);
        }
    }

    pub fn record_quant_op(&self) {
        self.quant_ops.fetch_add(1, Ordering::Relaxed);
    }

    pub fn record_fused_ffn_op(&self) {
        self.fused_ffn_ops.fetch_add(1, Ordering::Relaxed);
    }

    pub fn record_cpu_moe_op(&self) {
        self.cpu_moe_ops.fetch_add(1, Ordering::Relaxed);
    }

    pub fn record_handoff_us(&self, us: u64) {
        if us > 0 {
            self.handoff_us.fetch_add(us, Ordering::Relaxed);
        }
    }

    pub fn record_shared_expert_op(&self) {
        self.shared_expert_ops.fetch_add(1, Ordering::Relaxed);
    }

    pub fn record_overflow_layer_op(&self) {
        self.overflow_layer_ops.fetch_add(1, Ordering::Relaxed);
    }

    pub fn record_lane_op(&self, lane: crate::npu::lane::NpuLaneKind) {
        self.lane_telemetry.record(lane);
    }

    pub fn lane_snapshot(&self) -> crate::npu::lane::NpuLaneSnapshot {
        self.lane_telemetry.snapshot()
    }

    pub fn set_measured_gflops(&self, gflops: f64) {
        if gflops.is_finite() && gflops > 0.0 {
            self.measured_gflops_bits
                .store(gflops.to_bits(), Ordering::Relaxed);
        }
    }

    /// Look up cached transposed `[K, N]` FP16 weights for `key`, or compute via `build` and
    /// insert into the bounded LRU cache (`max_npu_ram_bytes`).
    pub fn get_or_build_f16_weights<F>(
        &self,
        key: u64,
        build: F,
    ) -> std::result::Result<Arc<Vec<u16>>, String>
    where
        F: FnOnce() -> std::result::Result<Vec<u16>, String>,
    {
        if let Ok(mut guard) = self.weight_cache.lock()
            && let Some(hit) = guard.get(key)
        {
            return Ok(hit);
        }
        let built = Arc::new(build()?);
        if let Ok(mut guard) = self.weight_cache.lock() {
            guard.insert(key, Arc::clone(&built));
        }
        Ok(built)
    }

    /// Look up cached transposed `[K, N]` FP16 weights for `key`, or compute via `build` and
    /// pin without evicting existing entries once `max_npu_ram_bytes` is full. Returns `Ok(None)`
    /// without invoking `build` when remaining budget cannot fit `expected_bytes`.
    pub fn get_or_pin_f16_weights<F>(
        &self,
        key: u64,
        expected_bytes: u64,
        build: F,
    ) -> std::result::Result<Option<Arc<Vec<u16>>>, String>
    where
        F: FnOnce() -> std::result::Result<Vec<u16>, String>,
    {
        if let Ok(mut guard) = self.weight_cache.lock() {
            if let Some(hit) = guard.get(key) {
                return Ok(Some(hit));
            }
            if !guard.has_room_for(expected_bytes) {
                return Ok(None);
            }
        }
        let built = Arc::new(build()?);
        if let Ok(mut guard) = self.weight_cache.lock() {
            if let Some(hit) = guard.get(key) {
                return Ok(Some(hit));
            }
            if guard.insert_no_evict(key, Arc::clone(&built)) {
                return Ok(Some(built));
            }
            return Ok(None);
        }
        Ok(Some(built))
    }

    pub fn weight_cache_used_bytes(&self) -> u64 {
        self.weight_cache
            .lock()
            .map_or(0, |guard| guard.used_bytes())
    }

    /// Register a pre-compiled NPU subgraph for hot-path lookup without runtime compilation.
    pub fn register_compiled_subgraph(&self, subgraph: Arc<dyn CompiledSubgraph>) {
        if let Ok(mut reg) = self.subgraph_registry.write() {
            reg.insert(subgraph);
        }
    }

    /// Look up a cached pre-compiled subgraph for `(cache_key, m, n, k)`.
    ///
    /// Returns [`HalError::CompileCacheMiss`] or [`HalError::SubgraphBucketMiss`] immediately
    /// instead of blocking inference on synchronous compilation.
    pub fn lookup_compiled_subgraph(
        &self,
        cache_key: &[u8; 32],
        m: u32,
        n: u32,
        k: u32,
    ) -> std::result::Result<Arc<dyn CompiledSubgraph>, HalError> {
        let reg = self
            .subgraph_registry
            .read()
            .map_err(|_| HalError::DeviceFault("subgraph registry lock poisoned".into()))?;
        let res = reg.lookup_hot(cache_key, m, n, k);
        self.record_cache_lookup(res.is_ok());
        res
    }

    /// Attach a [`BudgetLedger`] domain used to admit pinned NPU artifact buffers.
    pub fn attach_budget_ledger(&self, ledger: Arc<Mutex<BudgetLedger>>, domain: AllocDomainId) {
        if let Ok(mut slot) = self.budget_ledger.lock() {
            *slot = Some((ledger, domain));
        }
    }

    /// Pure non-blocking cache lookup for already-pinned transposed FP16 weights keyed by
    /// [`ObjectId`]. Returns `None` immediately on miss or lock contention without blocking.
    pub fn get_cached_f16_object_if_ready(&self, obj_id: ObjectId) -> Option<Arc<Vec<u16>>> {
        self.weight_cache.try_lock().ok()?.get(obj_id.0)
    }

    /// Look up or build and pin transposed FP16 weights keyed by logical [`ObjectId`].
    ///
    /// When a [`BudgetLedger`] is attached, atomically reserves `expected_bytes` as
    /// [`AllocationKind::NpuArtifact`] before invoking `build`.
    pub fn get_or_pin_f16_object<F>(
        &self,
        obj_id: ObjectId,
        expected_bytes: u64,
        build: F,
    ) -> std::result::Result<Option<Arc<Vec<u16>>>, String>
    where
        F: FnOnce() -> std::result::Result<Vec<u16>, String>,
    {
        if let Ok(mut guard) = self.weight_cache.lock()
            && let Some(hit) = guard.get(obj_id.0)
        {
            return Ok(Some(hit));
        }
        let attached = self.budget_ledger.lock().ok().and_then(|g| g.clone());
        let reserved = if let Some((ref ledger_arc, domain)) = attached {
            let Ok(mut ledger) = ledger_arc.lock() else {
                return Ok(None);
            };
            let phys_id = PhysicalAllocId(
                self.next_artifact_phys_id
                    .fetch_add(1, Ordering::Relaxed)
                    .max(1)
                    | (1u64 << 62),
            );
            let txn = ReservationTxn::new().push(ReservationOp::AllocatePhysical {
                phys_id,
                domain,
                bytes: expected_bytes,
                kind: AllocationKind::NpuArtifact,
            });
            match ledger.try_reserve(&txn) {
                Ok(receipt) => Some((Arc::clone(ledger_arc), receipt)),
                Err(_) => return Ok(None),
            }
        } else {
            None
        };

        let result = self.get_or_pin_f16_weights(obj_id.0, expected_bytes, build);
        match result {
            Ok(Some(weights)) => Ok(Some(weights)),
            Ok(None) => {
                if let Some((ledger_arc, receipt)) = reserved
                    && let Ok(mut ledger) = ledger_arc.lock()
                {
                    ledger.release(receipt);
                }
                Ok(None)
            }
            Err(err) => {
                if let Some((ledger_arc, receipt)) = reserved
                    && let Ok(mut ledger) = ledger_arc.lock()
                {
                    ledger.release(receipt);
                }
                Err(err)
            }
        }
    }

    /// Evaluate shared-controller contention against the decode ITL p99 target and toggle
    /// prefill offload throttling accordingly.
    pub fn update_contention_throttle(
        &self,
        shared_controller_bw_bytes_per_sec: f64,
        decode_itl_base_ms: f64,
        decode_itl_p99_target_ms: f64,
        requested_npu_bw_bytes_per_sec: f64,
    ) -> NpuThrottleDecision {
        let decision = PlacementPlanner::new(false).plan_npu_prefill_throttle(
            shared_controller_bw_bytes_per_sec,
            decode_itl_base_ms,
            decode_itl_p99_target_ms,
            requested_npu_bw_bytes_per_sec,
        );
        self.decode_contention_throttled
            .store(decision.throttled, Ordering::Release);
        if let Ok(mut slot) = self.last_throttle_decision.lock() {
            *slot = Some(decision);
        }
        decision
    }

    pub fn is_decode_contention_throttled(&self) -> bool {
        self.decode_contention_throttled.load(Ordering::Acquire)
    }

    pub fn last_throttle_decision(&self) -> Option<NpuThrottleDecision> {
        self.last_throttle_decision.lock().ok().and_then(|g| *g)
    }

    pub fn record_prefill_chunk(&self, elapsed_us: u64) {
        self.prefill_chunks_offloaded
            .fetch_add(1, Ordering::Relaxed);
        self.prefill_us.fetch_add(elapsed_us, Ordering::Relaxed);
    }

    pub fn record_draft_step(&self, proposed: usize, accepted: usize, elapsed_us: u64) {
        self.draft_steps.fetch_add(1, Ordering::Relaxed);
        self.draft_tokens_proposed
            .fetch_add(proposed as u64, Ordering::Relaxed);
        self.draft_tokens_accepted
            .fetch_add(accepted as u64, Ordering::Relaxed);
        self.draft_us.fetch_add(elapsed_us, Ordering::Relaxed);
    }

    pub fn record_cache_lookup(&self, hit: bool) {
        if hit {
            self.compile_cache_hits.fetch_add(1, Ordering::Relaxed);
        } else {
            self.compile_cache_misses.fetch_add(1, Ordering::Relaxed);
        }
    }

    /// Record a per-matrix numerical guard decline (e.g. `bfp16ebs8` outlier clipping).
    ///
    /// Opens the circuit breaker once `consecutive_fallbacks` reaches `max_consecutive_fallbacks`
    /// so outlier-heavy models fail fast back to the GPU instead of paying CPU FP16 dequantization
    /// across every layer.
    pub fn record_numerical_decline(&self, reason: impl Into<String>) {
        self.fallback_count.fetch_add(1, Ordering::Relaxed);
        let consec = self.consecutive_fallbacks.fetch_add(1, Ordering::AcqRel) + 1;
        let max_f = self.config.max_consecutive_fallbacks;
        let r = reason.into();
        tracing::debug!(reason = %r, consecutive = consec, "NPU numerical guard declined matrix; falling back to GPU");
        if max_f > 0 && consec >= max_f && !self.circuit_open.swap(true, Ordering::AcqRel) {
            tracing::warn!(
                consecutive = consec,
                limit = max_f,
                "NPU numerical guard rejected consecutive layers; pinning outlier-heavy model to GPU"
            );
        }
        if let Ok(mut slot) = self.fallback_reason.lock() {
            *slot = Some(r);
        }
    }

    pub fn is_weight_rejected(&self, key: u64) -> bool {
        self.rejected_weight_keys
            .lock()
            .is_ok_and(|g| g.contains(&key))
    }

    pub fn mark_weight_rejected(&self, key: u64) {
        if let Ok(mut g) = self.rejected_weight_keys.lock() {
            g.insert(key);
        }
    }

    pub fn record_fallback(&self, reason: impl Into<String>) {
        self.fallback_count.fetch_add(1, Ordering::Relaxed);
        let consec = self.consecutive_fallbacks.fetch_add(1, Ordering::AcqRel) + 1;
        let max_f = self.config.max_consecutive_fallbacks;
        let r = reason.into();
        tracing::warn!(reason = %r, consecutive = consec, "NPU offload falling back to GPU");
        if max_f > 0 && consec >= max_f && !self.circuit_open.swap(true, Ordering::AcqRel) {
            tracing::warn!(
                consecutive = consec,
                limit = max_f,
                "NPU offload circuit breaker opened; pinning subsequent work to GPU"
            );
        }
        if let Ok(mut slot) = self.fallback_reason.lock() {
            *slot = Some(r);
        }
    }

    pub fn reset_counters(&self) {
        self.prefill_chunks_offloaded.store(0, Ordering::Relaxed);
        self.prefill_us.store(0, Ordering::Relaxed);
        self.gemm_ops_offloaded.store(0, Ordering::Relaxed);
        self.draft_steps.store(0, Ordering::Relaxed);
        self.draft_tokens_proposed.store(0, Ordering::Relaxed);
        self.draft_tokens_accepted.store(0, Ordering::Relaxed);
        self.draft_us.store(0, Ordering::Relaxed);
        self.fallback_count.store(0, Ordering::Relaxed);
        self.concurrent_branch_ops.store(0, Ordering::Relaxed);
        self.shared_expert_ops.store(0, Ordering::Relaxed);
        self.overflow_layer_ops.store(0, Ordering::Relaxed);
        self.zero_copy_ops.store(0, Ordering::Relaxed);
        self.quant_ops.store(0, Ordering::Relaxed);
        self.fused_ffn_ops.store(0, Ordering::Relaxed);
        self.cpu_moe_ops.store(0, Ordering::Relaxed);
        self.pack_us.store(0, Ordering::Relaxed);
        self.handoff_us.store(0, Ordering::Relaxed);
        self.exec_us.store(0, Ordering::Relaxed);
        self.unpack_us.store(0, Ordering::Relaxed);
        self.reset_circuit();
        if let Ok(mut slot) = self.fallback_reason.lock() {
            *slot = None;
        }
        if let Ok(mut rej) = self.rejected_weight_keys.lock() {
            rej.clear();
        }
    }

    pub fn stats(&self) -> NpuRuntimeStats {
        let backend = match self.capability.backend {
            NpuBackendKind::None => "none",
            NpuBackendKind::QualcommQnnHtp => "qualcomm-qnn-htp",
            NpuBackendKind::WindowsMlQnn => "windows-ml-qnn",
            NpuBackendKind::AmdXdnaIoctl => "amd-xdna-ioctl",
            NpuBackendKind::AmdXrt => "amd-xrt",
            NpuBackendKind::IntelLevelZero => "intel-level-zero",
            NpuBackendKind::IntelOpenVino => "intel-openvino",
            NpuBackendKind::AppleCoreMl => "apple-coreml",
            NpuBackendKind::Reference => "reference",
        }
        .to_owned();
        NpuRuntimeStats {
            backend,
            mode: self.config.mode,
            available: self.capability.available,
            prefill_chunks_offloaded: self.prefill_chunks_offloaded.load(Ordering::Relaxed),
            prefill_ms: self.prefill_us.load(Ordering::Relaxed) as f64 / 1000.0,
            gemm_ops_offloaded: self.gemm_ops_offloaded.load(Ordering::Relaxed),
            draft_steps: self.draft_steps.load(Ordering::Relaxed),
            draft_tokens_proposed: self.draft_tokens_proposed.load(Ordering::Relaxed),
            draft_tokens_accepted: self.draft_tokens_accepted.load(Ordering::Relaxed),
            draft_ms: self.draft_us.load(Ordering::Relaxed) as f64 / 1000.0,
            compile_cache_hits: self.compile_cache_hits.load(Ordering::Relaxed),
            compile_cache_misses: self.compile_cache_misses.load(Ordering::Relaxed),
            fallback_count: self.fallback_count.load(Ordering::Relaxed),
            fallback_reason: self.fallback_reason.lock().ok().and_then(|g| g.clone()),
            circuit_open: self.is_circuit_open(),
            active_jobs: self.active_jobs.load(Ordering::Acquire),
            concurrent_branch_ops: self.concurrent_branch_ops.load(Ordering::Relaxed),
            shared_expert_ops: self.shared_expert_ops.load(Ordering::Relaxed),
            overflow_layer_ops: self.overflow_layer_ops.load(Ordering::Relaxed),
            npu_measured_gflops: f64::from_bits(self.measured_gflops_bits.load(Ordering::Relaxed)),
            zero_copy_ops: self.zero_copy_ops.load(Ordering::Relaxed),
            quant_ops: self.quant_ops.load(Ordering::Relaxed),
            fused_ffn_ops: self.fused_ffn_ops.load(Ordering::Relaxed),
            cpu_moe_ops: self.cpu_moe_ops.load(Ordering::Relaxed),
            pack_us: self.pack_us.load(Ordering::Relaxed),
            handoff_us: self.handoff_us.load(Ordering::Relaxed),
            exec_us: self.exec_us.load(Ordering::Relaxed),
            unpack_us: self.unpack_us.load(Ordering::Relaxed),
            avg_power_watts: self.calibration_snapshot().npu_avg_watts,
            energy_mj_total: (self.exec_us.load(Ordering::Relaxed) as f64 * 1e-3)
                * self.calibration_snapshot().npu_avg_watts,
            power_profile: self.config.power_profile,
        }
    }
}

/// Cache-tiled (32x32) Rayon-parallel Q4-packed (`[rows, n_blocks * block_bytes]`) -> FP16 `[cols, rows]`
/// dequantization + transpose. Reads contiguous weight blocks, decodes each scale once per block,
/// transposes in an L1 stack tile, and writes contiguous output rows.
#[allow(dead_code)]
pub(crate) fn dequant_q4_packed_to_f16_kn_tiled(
    w_q4_packed: &[u8],
    w_scales_f16: &[u16],
    cols: usize,
    rows: usize,
    block_size: usize,
) -> Vec<u16> {
    use crate::core::{f16_bits_to_f32, f32_to_f16_bits};
    use rayon::prelude::*;

    const TILE: usize = 32;
    let bs = block_size.max(16);
    let n_blocks = cols.div_ceil(bs);
    let block_bytes = (bs * 4).div_ceil(8);
    let mut w_kn = vec![0u16; cols * rows];
    let n_rt = rows.div_ceil(TILE);
    let n_ct = cols.div_ceil(TILE);
    let w_kn_addr = w_kn.as_mut_ptr() as usize;

    (0..n_rt).into_par_iter().for_each(|rt| {
        let r0 = rt * TILE;
        let r_len = (rows - r0).min(TILE);
        let mut tile = [0u16; TILE * TILE];
        for ct in 0..n_ct {
            let c0 = ct * TILE;
            let c_len = (cols - c0).min(TILE);
            for rr in 0..r_len {
                let r = r0 + rr;
                let s_row = r * n_blocks;
                let mut prev_blk = usize::MAX;
                let mut d = 0.0f32;
                let mut blk_off = 0usize;
                for cc in 0..c_len {
                    let c = c0 + cc;
                    let blk = c / bs;
                    if blk != prev_blk {
                        prev_blk = blk;
                        d = f16_bits_to_f32(w_scales_f16[s_row + blk]);
                        blk_off = (s_row + blk) * block_bytes;
                    }
                    let within = c - blk * bs;
                    let byte = w_q4_packed[blk_off + within / 2];
                    let nib = if (within & 1) == 1 {
                        byte >> 4
                    } else {
                        byte & 0x0F
                    };
                    tile[cc * TILE + rr] = f32_to_f16_bits(d * ((nib as i32 - 8) as f32));
                }
            }
            // SAFETY: distinct `rt` own disjoint column ranges `[r0..r0+r_len]` inside every row `c`.
            let base = w_kn_addr as *mut u16;
            for cc in 0..c_len {
                let dst_off = (c0 + cc) * rows + r0;
                unsafe {
                    std::ptr::copy_nonoverlapping(
                        tile[cc * TILE..].as_ptr(),
                        base.add(dst_off),
                        r_len,
                    );
                }
            }
        }
    });
    w_kn
}

/// Cache-tiled (32x32) Rayon-parallel Q8 (`[rows, cols]`) -> FP16 `[cols, rows]`
/// dequantization + transpose.
#[allow(dead_code)]
pub(crate) fn dequant_q8_to_f16_kn_tiled(
    w_q8: &[i8],
    w_scales_f16: &[u16],
    cols: usize,
    rows: usize,
    block_size: usize,
) -> Vec<u16> {
    use crate::core::{f16_bits_to_f32, f32_to_f16_bits};
    use rayon::prelude::*;

    const TILE: usize = 32;
    let bs = block_size.max(16);
    let n_blocks = cols.div_ceil(bs);
    let mut w_kn = vec![0u16; cols * rows];
    let n_rt = rows.div_ceil(TILE);
    let n_ct = cols.div_ceil(TILE);
    let w_kn_addr = w_kn.as_mut_ptr() as usize;

    (0..n_rt).into_par_iter().for_each(|rt| {
        let r0 = rt * TILE;
        let r_len = (rows - r0).min(TILE);
        let mut tile = [0u16; TILE * TILE];
        for ct in 0..n_ct {
            let c0 = ct * TILE;
            let c_len = (cols - c0).min(TILE);
            for rr in 0..r_len {
                let r = r0 + rr;
                let s_row = r * n_blocks;
                let w_row = r * cols;
                let mut prev_blk = usize::MAX;
                let mut d = 0.0f32;
                for cc in 0..c_len {
                    let c = c0 + cc;
                    let blk = c / bs;
                    if blk != prev_blk {
                        prev_blk = blk;
                        d = f16_bits_to_f32(w_scales_f16[s_row + blk]);
                    }
                    tile[cc * TILE + rr] = f32_to_f16_bits(d * (w_q8[w_row + c] as f32));
                }
            }
            // SAFETY: distinct `rt` own disjoint column ranges `[r0..r0+r_len]` inside every row `c`.
            let base = w_kn_addr as *mut u16;
            for cc in 0..c_len {
                let dst_off = (c0 + cc) * rows + r0;
                unsafe {
                    std::ptr::copy_nonoverlapping(
                        tile[cc * TILE..].as_ptr(),
                        base.add(dst_off),
                        r_len,
                    );
                }
            }
        }
    });
    w_kn
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn tiled_dequant_q4_and_q8_match_naive_reference_bit_exact() {
        use crate::core::{f16_bits_to_f32, f32_to_f16_bits};
        let (rows, cols, bs) = (37usize, 70usize, 32usize);
        let n_blocks = cols.div_ceil(bs);
        let block_bytes = (bs * 4).div_ceil(8);
        let scales: Vec<u16> = (0..rows * n_blocks)
            .map(|i| f32_to_f16_bits(((i % 13) as f32 + 1.0) * 0.03125))
            .collect();
        let q8: Vec<i8> = (0..rows * cols).map(|i| ((i * 37) % 251) as i8).collect();
        let got_q8 = dequant_q8_to_f16_kn_tiled(&q8, &scales, cols, rows, bs);
        for c in 0..cols {
            let blk = c / bs;
            for r in 0..rows {
                let d = f16_bits_to_f32(scales[r * n_blocks + blk]);
                let want = f32_to_f16_bits(d * (q8[r * cols + c] as f32));
                assert_eq!(got_q8[c * rows + r], want, "q8 mismatch at ({c},{r})");
            }
        }
        let q4: Vec<u8> = (0..rows * n_blocks * block_bytes)
            .map(|i| ((i * 53 + 17) & 0xff) as u8)
            .collect();
        let got_q4 = dequant_q4_packed_to_f16_kn_tiled(&q4, &scales, cols, rows, bs);
        for c in 0..cols {
            let blk = c / bs;
            let within = c % bs;
            let byte_idx = within / 2;
            let hi = (within & 1) == 1;
            for r in 0..rows {
                let d = f16_bits_to_f32(scales[r * n_blocks + blk]);
                let byte = q4[(r * n_blocks + blk) * block_bytes + byte_idx];
                let nib = if hi { byte >> 4 } else { byte & 0x0F };
                let want = f32_to_f16_bits(d * ((nib as i32 - 8) as f32));
                assert_eq!(got_q4[c * rows + r], want, "q4 mismatch at ({c},{r})");
            }
        }
    }

    #[test]
    fn should_skip_warmup_calibration_when_cached_or_off() {
        let tmp = tempfile::tempdir().expect("tempdir");
        let cfg = NpuOffloadConfig {
            mode: NpuMode::Prefill,
            cache_dir: Some(tmp.path().to_path_buf()),
            ..Default::default()
        };
        let session = NpuSession::with_reference_executor(cfg);
        let cal_path = tmp.path().join("npu-calibration.json");
        let pre = NpuCalibration {
            hardware_fingerprint: session.capability.fingerprint.clone(),
            gpu_prefill_gflops: 1234.0,
            npu_prefill_gflops: 5678.0,
            handoff_overhead_us: 12.0,
            recommended_prefill_min_batch: 64,
            ..NpuCalibration::default()
        };
        pre.save_to_file(&cal_path).expect("save pre-cached cal");
        assert!(session.should_skip_warmup_calibration());

        let off_session = NpuSession::with_reference_executor(NpuOffloadConfig {
            mode: NpuMode::Off,
            cache_dir: Some(tmp.path().to_path_buf()),
            ..Default::default()
        });
        assert!(off_session.should_skip_warmup_calibration());
    }

    #[test]
    fn shared_backend_helpers_cover_profile_tiles_and_guard() {
        assert_eq!(balanced_tile_ranges(0, 4096), vec![]);
        assert_eq!(balanced_tile_ranges(4096, 4096), vec![(0, 4096)]);
        assert_eq!(
            balanced_tile_ranges(5376, 4096),
            vec![(0, 2688), (2688, 2688)]
        );
        assert_eq!(
            balanced_tile_ranges(21504, 16384),
            vec![(0, 10752), (10752, 10752)]
        );
        assert!(is_numerical_guard_error("XDNA2 bfp16ebs8 guard: clipped"));
        assert!(is_numerical_guard_error("outlier guard triggered"));
        assert!(!is_numerical_guard_error("device lost"));
        assert!(!qnn_htp_shape_allowed(128, 9728, 2560));
        assert!(!qnn_htp_shape_allowed(128, 2560, 9728));
        assert!(qnn_htp_shape_allowed(256, 4096, 4096));
        assert!(qnn_htp_shape_allowed(256, 5376, 5376));
        assert!(qnn_htp_shape_allowed(128, 2048, 2048));
        let prev = active_npu_power_profile();
        set_active_npu_power_profile(NpuPowerProfile::MaxPerf);
        assert_eq!(active_power_profile_tag(), "maxperf");
        set_active_npu_power_profile(NpuPowerProfile::Eco);
        assert_eq!(active_power_profile_tag(), "eco");
        set_active_npu_power_profile(prev);
        let prev_ram = max_npu_ram_bytes_hint() as u64;
        set_max_npu_ram_bytes_hint(1024);
        assert_eq!(max_npu_ram_bytes_hint(), 128 * 1024 * 1024);
        set_max_npu_ram_bytes_hint(prev_ram);
    }

    #[test]
    fn compute_m_split_weights_slices_and_respects_alignment() {
        let mut session = NpuSession::with_reference_executor(NpuOffloadConfig {
            mode: NpuMode::Prefill,
            parallel_split: true,
            prefill_min_batch: 16,
            ..Default::default()
        });
        session.mutate_calibration(|c| {
            c.gpu_prefill_gflops = 4000.0;
            c.npu_prefill_gflops = 4000.0;
            c.handoff_overhead_us = 0.0;
        });
        let split = session.compute_m_split(DType::Q8_0, 256, 4096, 4096);
        assert_eq!(split, Some((128, 128)));

        session.mutate_calibration(|c| {
            c.gpu_prefill_gflops = 9000.0;
            c.npu_prefill_gflops = 3000.0;
        });
        let (mg, mn) = session
            .compute_m_split(DType::Q8_0, 256, 4096, 4096)
            .expect("25/75 split");
        assert_eq!(mg + mn, 256);
        assert!(mg > mn);

        // Disabled when parallel_split is false or batch is 1.
        assert_eq!(session.compute_m_split(DType::Q8_0, 1, 4096, 4096), None);
        session.config.parallel_split = false;
        assert_eq!(session.compute_m_split(DType::Q8_0, 256, 4096, 4096), None);
    }
}
