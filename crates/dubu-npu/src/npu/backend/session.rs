use std::path::PathBuf;
use std::sync::atomic::{AtomicBool, AtomicU32, AtomicU64, AtomicUsize, Ordering};
use std::sync::{Arc, Mutex, RwLock};
use std::time::Instant;

use dubu_core::core::{
    DType, DeviceProfile, EnergyMeter, NpuBackendKind, NpuCalibration, NpuCapability, NpuMode,
    NpuOffloadConfig, NpuPowerProfile, NpuRuntimeStats, NpuZeroCopyKind, sample_power_telemetry,
};
use dubu_core::hal::{CompiledSubgraph, HalError, SubgraphRegistry};
use dubu_core::ledger::{
    AllocationKind, BudgetLedger, PhysicalAllocId, ReservationOp, ReservationTxn,
};
use dubu_core::objects::ObjectId;
use dubu_core::plan::{
    HeteroEngineSpec, NpuThrottleDecision, PlacementPlanner, PowerParetoObjective,
    solve_hetero_m_split_pareto,
};
use dubu_core::topo::{AllocDomainId, ComputeKind, ComputeNodeId, ContentionGroupId};

use super::helpers::{
    qnn_htp_shape_allowed, set_active_npu_power_profile, set_max_npu_ram_bytes_hint,
};
use super::reference;
use super::traits::{GemmExecutor, HostFp16WeightCache};
use crate::npu::cache::ArtifactCache;
use crate::npu::probe::probe_npu;
use crate::npu::registry::ProviderRegistry;

/// High-level NPU offload session coordinating capability probing, calibrated routing,
/// artifact caching, telemetry, and transparent GPU fallback.
pub struct NpuSession {
    pub capability: NpuCapability,
    pub config: NpuOffloadConfig,
    pub(super) calibration_live: RwLock<NpuCalibration>,
    pub cache: ArtifactCache,
    pub(super) gemm_executor: Option<Arc<dyn GemmExecutor>>,
    pub(super) weight_cache: Mutex<HostFp16WeightCache>,
    pub(super) subgraph_registry: RwLock<SubgraphRegistry>,
    pub(super) decode_contention_throttled: AtomicBool,
    pub(super) last_throttle_decision: Mutex<Option<NpuThrottleDecision>>,
    pub(super) budget_ledger: Mutex<Option<(Arc<Mutex<BudgetLedger>>, AllocDomainId)>>,
    pub(super) next_artifact_phys_id: AtomicU64,
    pub(super) prefill_chunks_offloaded: AtomicU64,
    pub(super) prefill_us: AtomicU64,
    pub(super) gemm_ops_offloaded: AtomicU64,
    pub(super) draft_steps: AtomicU64,
    pub(super) draft_tokens_proposed: AtomicU64,
    pub(super) draft_tokens_accepted: AtomicU64,
    pub(super) draft_us: AtomicU64,
    pub(super) compile_cache_hits: AtomicU64,
    pub(super) compile_cache_misses: AtomicU64,
    pub(super) fallback_count: AtomicU64,
    pub(super) consecutive_fallbacks: AtomicU32,
    pub(super) circuit_open: AtomicBool,
    pub(super) active_jobs: AtomicUsize,
    pub(super) fallback_reason: Mutex<Option<String>>,
    pub(super) rejected_weight_keys: Mutex<std::collections::HashSet<u64>>,
    pub(super) concurrent_branch_ops: AtomicU64,
    pub(super) shared_expert_ops: AtomicU64,
    pub(super) overflow_layer_ops: AtomicU64,
    pub(super) measured_gflops_bits: AtomicU64,
    pub(super) zero_copy_ops: AtomicU64,
    pub(super) quant_ops: AtomicU64,
    pub(super) fused_ffn_ops: AtomicU64,
    pub(super) cpu_moe_ops: AtomicU64,
    pub(super) pack_us: AtomicU64,
    pub(super) handoff_us: AtomicU64,
    pub(super) exec_us: AtomicU64,
    pub(super) unpack_us: AtomicU64,
    pub(super) lane_telemetry: crate::npu::lane::NpuLaneTelemetry,
}

pub(super) struct ActiveJobGuard<'a> {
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
                vendor: dubu_core::core::NpuVendor::None,
                backend: NpuBackendKind::Reference,
                device_name: "DUBU Reference NPU Executor".to_owned(),
                arch_id: "reference".to_owned(),
                estimated_tops: 10.0,
                supported_dtypes: vec![DType::Q8_0, DType::Q4_0],
                supports_raw_gemm: true,
                supports_stateful_kv: false,
                zero_copy: dubu_core::core::NpuZeroCopyKind::None,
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
    pub fn maybe_warmup_calibration(&self, dev: &dubu_kernels::kernels::Device) {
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

        // GPU timing + parity check (direct F16 packed GEMM, no models dep).
        let x_gpu = dev.create_f32(&x_h);
        let out_gpu = dev.empty_f32(m * n);
        let w_buf = dev.create_u32(&w_nk_u32);
        dubu_kernels::kernels::gemm::gemm_f16_packed(dev, &w_buf, &x_gpu, &out_gpu, m, n, k);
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
        dubu_kernels::kernels::gemm::gemm_f16_packed(dev, &w_buf, &x_gpu, &out_gpu, m, n, k);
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

    pub(super) fn try_acquire_job(&self) -> Option<ActiveJobGuard<'_>> {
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

    /// Returns `true` when the active backend both advertises zero-copy interop and implements
    /// direct GPU-buffer execution (`try_gemm_gpu_buffers_ex`) without host activation round-trips.
    pub fn supports_gpu_buffer_gemm(&self) -> bool {
        self.capability.zero_copy != NpuZeroCopyKind::None
            && self
                .gemm_executor
                .as_ref()
                .is_some_and(|e| e.supports_gpu_buffer_gemm())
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
        let desc = crate::npu::accel::AcceleratorDescriptor::from_capability(&self.capability);
        let (align_m, max_chunk_m, handoff_us, handoff_us_per_mb) =
            desc.split_params(batch, zero_copy, cal.handoff_overhead_us);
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
