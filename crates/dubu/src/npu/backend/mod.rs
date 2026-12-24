pub mod amd_xdna;
pub mod apple_ane;
pub mod intel_npu;
pub mod qnn_htp;
pub mod reference;

use std::collections::{HashMap, VecDeque};
use std::path::PathBuf;
use std::sync::atomic::{AtomicBool, AtomicU32, AtomicU64, AtomicUsize, Ordering};
use std::sync::{Arc, Mutex, RwLock};
use std::time::Instant;

use crate::core::{
    DType, DeviceProfile, NpuBackendKind, NpuCalibration, NpuCapability, NpuMode, NpuOffloadConfig,
    NpuRuntimeStats,
};
use crate::hal::{CompiledSubgraph, HalError, SubgraphRegistry};
use crate::ledger::{AllocationKind, BudgetLedger, PhysicalAllocId, ReservationOp, ReservationTxn};
use crate::objects::ObjectId;
use crate::plan::{NpuThrottleDecision, PlacementPlanner};
use crate::topo::AllocDomainId;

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
    pub calibration: NpuCalibration,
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
    concurrent_branch_ops: AtomicU64,
    shared_expert_ops: AtomicU64,
    overflow_layer_ops: AtomicU64,
    measured_gflops_bits: AtomicU64,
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
        let (capability, exec) = if config.mode == NpuMode::Off {
            (
                NpuCapability::unavailable("disabled by --npu-mode off"),
                None,
            )
        } else {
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
        let max_ram = config.max_npu_ram_bytes.unwrap_or(2 * 1024 * 1024 * 1024);
        Self {
            capability,
            config,
            calibration,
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
            concurrent_branch_ops: AtomicU64::new(0),
            shared_expert_ops: AtomicU64::new(0),
            overflow_layer_ops: AtomicU64::new(0),
            measured_gflops_bits: AtomicU64::new(0.0f64.to_bits()),
        }
    }

    fn load_or_default_calibration(
        cache_dir: &std::path::Path,
        gpu: &DeviceProfile,
        cap: &NpuCapability,
        cfg: &NpuOffloadConfig,
    ) -> NpuCalibration {
        let cal_path: PathBuf = cache_dir.join("npu-calibration.json");
        if let Ok(loaded) = NpuCalibration::load_from_file(&cal_path)
            && loaded.hardware_fingerprint == cap.fingerprint
        {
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
                    && (rows as u64).saturating_mul(cols as u64) > 4096 * 4096
                    && batch < 128
                {
                    return false;
                }
                self.calibration.should_offload_prefill_with_margin(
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
            && (rows as u64).saturating_mul(cols as u64) > 4096 * 4096
            && batch < 128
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
                let mac_work = (batch as u64)
                    .saturating_mul(rows as u64)
                    .saturating_mul(cols as u64);
                batch >= self.calibration.recommended_prefill_min_batch.max(1)
                    && mac_work >= 128 * 2048 * 2048
                    && self.calibration.npu_prefill_gflops > 0.0
                    && self.calibration.npu_prefill_gflops
                        >= 0.45 * self.calibration.gpu_prefill_gflops
            }
            NpuMode::Off | NpuMode::Draft => false,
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
                self.gemm_ops_offloaded.fetch_add(1, Ordering::Relaxed);
                if us > 0 {
                    let gf = (2.0 * (batch as f64) * (rows as f64) * (cols as f64))
                        / ((us as f64) * 1.0e3);
                    self.measured_gflops_bits
                        .store(gf.to_bits(), Ordering::Relaxed);
                }
                Some(out)
            }
            Err(e) => {
                self.record_fallback(format!("f16 gemm fallback: {e}"));
                None
            }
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
                self.gemm_ops_offloaded.fetch_add(2, Ordering::Relaxed);
                Some((y0, y1))
            }
            Err(e) => {
                self.record_fallback(format!("dual f16 gemm fallback: {e}"));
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

    pub fn record_concurrent_branch_op(&self) {
        self.concurrent_branch_ops.fetch_add(1, Ordering::Relaxed);
    }

    pub fn record_shared_expert_op(&self) {
        self.shared_expert_ops.fetch_add(1, Ordering::Relaxed);
    }

    pub fn record_overflow_layer_op(&self) {
        self.overflow_layer_ops.fetch_add(1, Ordering::Relaxed);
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
        self.reset_circuit();
        if let Ok(mut slot) = self.fallback_reason.lock() {
            *slot = None;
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
        }
    }
}
