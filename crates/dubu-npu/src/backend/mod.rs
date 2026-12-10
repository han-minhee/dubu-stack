pub mod amd_xdna;
pub mod apple_ane;
pub mod intel_npu;
pub mod qnn_htp;
pub mod reference;

use std::path::PathBuf;
use std::sync::atomic::{AtomicBool, AtomicU32, AtomicU64, AtomicUsize, Ordering};
use std::sync::{Arc, Mutex};
use std::time::Instant;

use dubu_core::{
    DType, DeviceProfile, NpuBackendKind, NpuCalibration, NpuCapability, NpuMode, NpuOffloadConfig,
    NpuRuntimeStats,
};

use crate::cache::NpuArtifactCache;
use crate::error::Result;
use crate::probe::probe_npu;
use crate::registry::NpuProviderRegistry;

/// Coarse-grained NPU matrix multiplication executor (`out[batch, rows] = x[batch, cols] * W[rows, cols]^T`).
///
/// Designed for compute-bound prefill GEMM offloading (`batch >= prefill_min_batch`), where
/// dispatch overhead is amortized across many tokens.
pub trait NpuGemmExecutor: Send + Sync {
    fn name(&self) -> &'static str;

    fn supports_dtype(&self, dtype: DType) -> bool;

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

    fn reset(&mut self);

    fn weights_bytes(&self) -> u64;
}

/// High-level NPU offload session coordinating capability probing, calibrated routing,
/// artifact caching, telemetry, and transparent GPU fallback.
pub struct NpuSession {
    pub capability: NpuCapability,
    pub config: NpuOffloadConfig,
    pub calibration: NpuCalibration,
    pub cache: NpuArtifactCache,
    gemm_executor: Option<Arc<dyn NpuGemmExecutor>>,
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
            let registry = NpuProviderRegistry::with_builtin_providers();
            registry.select(config.preferred_vendor)
        };
        let cache_dir = config
            .cache_dir
            .clone()
            .unwrap_or_else(NpuArtifactCache::default_cache_dir);
        let cache = NpuArtifactCache::new(&cache_dir).with_max_bytes(config.max_cache_bytes);
        let calibration = Self::load_or_default_calibration(&cache_dir, gpu, &capability, &config);
        Self::from_parts(capability, config, calibration, cache, exec)
    }

    /// Construct a session backed by the parallel reference NPU executor (for parity tests and eval).
    pub fn with_reference_executor(config: NpuOffloadConfig) -> Self {
        let mut cap = probe_npu();
        if !cap.available {
            cap = NpuCapability {
                available: true,
                vendor: dubu_core::NpuVendor::None,
                backend: NpuBackendKind::Reference,
                device_name: "DUBU Reference NPU Executor".to_owned(),
                arch_id: "reference".to_owned(),
                estimated_tops: 10.0,
                supported_dtypes: vec![DType::Q8_0, DType::Q4_0],
                supports_raw_gemm: true,
                supports_stateful_kv: false,
                zero_copy: dubu_core::NpuZeroCopyKind::None,
                runtime_path: None,
                unavailable_reason: None,
                fingerprint: "reference-npu".to_owned(),
            };
        }
        let cache_dir = config
            .cache_dir
            .clone()
            .unwrap_or_else(NpuArtifactCache::default_cache_dir);
        let cache = NpuArtifactCache::new(&cache_dir).with_max_bytes(config.max_cache_bytes);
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
        cache: NpuArtifactCache,
        gemm_executor: Option<Arc<dyn NpuGemmExecutor>>,
    ) -> Self {
        Self {
            capability,
            config,
            calibration,
            cache,
            gemm_executor,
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
            NpuMode::Auto | NpuMode::Hybrid => self.calibration.should_offload_prefill_with_margin(
                batch,
                rows,
                cols,
                self.config.effective_min_speedup_ratio(),
            ),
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
        }
    }
}
