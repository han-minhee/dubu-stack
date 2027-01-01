use super::*;

/// Heuristic IOGPU pacing mode for Apple Silicon batched prefill.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum IogpuPacingMode {
    /// Apple Silicon Metal uses depth-2 sliding-window pacing; other backends use stride-4.
    Auto,
    /// Pipeline up to two in-flight command buffers and bound each window by time budget.
    Depth2,
    /// Legacy fixed serial blocking sync every `fallback_stride` layers.
    Stride4,
}

impl IogpuPacingMode {
    pub fn parse(s: &str) -> Self {
        match s.trim().to_ascii_lowercase().replace('-', "").as_str() {
            "depth2" => Self::Depth2,
            "stride4" | "legacy" => Self::Stride4,
            _ => Self::Auto,
        }
    }

    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Auto => "auto",
            Self::Depth2 => "depth2",
            Self::Stride4 => "stride4",
        }
    }
}

/// Apple Silicon IOGPU pacing configuration (time-budgeted sliding window + depth-2 pipeline).
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct IogpuPacingConfig {
    pub mode: IogpuPacingMode,
    /// Sliding-window time budget in milliseconds, clamped to `150..=250 ms`.
    pub target_window_ms: u32,
    /// Maximum command buffers in flight for depth-2 pacing (clamped to `1..=2`).
    pub max_in_flight: u8,
    /// Fallback fixed serial sync stride (`4` by default).
    pub fallback_stride: usize,
}

impl Default for IogpuPacingConfig {
    fn default() -> Self {
        Self {
            mode: IogpuPacingMode::Auto,
            target_window_ms: Self::DEFAULT_WINDOW_MS,
            max_in_flight: Self::DEFAULT_MAX_IN_FLIGHT,
            fallback_stride: Self::DEFAULT_FALLBACK_STRIDE,
        }
    }
}

impl IogpuPacingConfig {
    pub const MIN_WINDOW_MS: u32 = 150;
    pub const MAX_WINDOW_MS: u32 = 250;
    pub const DEFAULT_WINDOW_MS: u32 = 200;
    pub const DEFAULT_MAX_IN_FLIGHT: u8 = 2;
    pub const DEFAULT_FALLBACK_STRIDE: usize = 4;

    pub fn clamped(mut self) -> Self {
        self.target_window_ms = self
            .target_window_ms
            .clamp(Self::MIN_WINDOW_MS, Self::MAX_WINDOW_MS);
        self.max_in_flight = self.max_in_flight.clamp(1, Self::DEFAULT_MAX_IN_FLIGHT);
        self.fallback_stride = self.fallback_stride.max(1);
        self
    }

    /// Parse `DUBU_IOGPU_PACING_MODE=auto|depth2|stride4` and `DUBU_IOGPU_WINDOW_MS`.
    pub fn from_lookup<F>(lookup: F) -> Self
    where
        F: Fn(&str) -> Option<String>,
    {
        let mode = lookup("DUBU_IOGPU_PACING_MODE")
            .map(|raw| IogpuPacingMode::parse(&raw))
            .unwrap_or(IogpuPacingMode::Auto);
        let window_ms = lookup("DUBU_IOGPU_WINDOW_MS")
            .and_then(|raw| raw.trim().parse::<u32>().ok())
            .unwrap_or(Self::DEFAULT_WINDOW_MS);
        Self {
            mode,
            target_window_ms: window_ms,
            ..Self::default()
        }
        .clamped()
    }

    pub fn from_env() -> Self {
        Self::from_lookup(|name| std::env::var(name).ok())
    }

    #[inline]
    pub fn target_window(&self) -> std::time::Duration {
        std::time::Duration::from_millis(u64::from(self.target_window_ms))
    }

    /// Resolve `Auto` using the active backend class; explicit overrides win.
    pub fn resolve_mode(&self, is_apple_metal: bool) -> IogpuPacingMode {
        match self.mode {
            IogpuPacingMode::Auto => {
                if is_apple_metal {
                    IogpuPacingMode::Depth2
                } else {
                    IogpuPacingMode::Stride4
                }
            }
            explicit => explicit,
        }
    }
}

/// Synchronization action advised for the layer about to be submitted.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum IogpuSyncAction {
    /// Submit without waiting; a command-buffer slot and the time window both remain.
    Continue,
    /// Depth reached 2: wait only on the oldest in-flight command buffer, then submit.
    WaitOldestSlot,
    /// Projected window time exceeds the target budget: flush/drain all in-flight work and
    /// start a fresh sliding window with this layer.
    FlushAndDrain,
}

impl IogpuSyncAction {
    #[inline]
    pub const fn requires_wait(self) -> bool {
        !matches!(self, Self::Continue)
    }
}

/// Lightweight telemetry snapshot for one forward pass of IOGPU pacing.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct IogpuPacerStats {
    pub layers_submitted: u64,
    pub continue_count: u64,
    pub wait_oldest_count: u64,
    pub flush_drain_count: u64,
    pub mode: IogpuPacingMode,
    pub target_window_ms: u32,
}

/// True when `DUBU_IOGPU_PROFILE` requests a pacing summary line.
pub fn iogpu_profile_enabled_from_lookup<F>(lookup: F) -> bool
where
    F: Fn(&str) -> Option<String>,
{
    lookup("DUBU_IOGPU_PROFILE")
        .is_some_and(|raw| raw.trim() == "1" || raw.trim().eq_ignore_ascii_case("true"))
}

fn iogpu_profile_enabled() -> bool {
    iogpu_profile_enabled_from_lookup(|name| std::env::var(name).ok())
}

/// Resolve whether the model forward loop should use the pacer or legacy stride fallback.
pub fn iogpu_pacing_active_for(config: &IogpuPacingConfig, is_apple_metal: bool) -> bool {
    (is_apple_metal && config.resolve_mode(true) == IogpuPacingMode::Depth2)
        || config.mode != IogpuPacingMode::Auto
}

/// Heuristic time-budgeted sliding-window IOGPU pacer.
///
/// Tracks in-flight command-buffer depth and accumulated window time without sleeping; the
/// caller maps the returned [`IogpuSyncAction`] onto its stream/event synchronization.
#[derive(Debug, Clone, PartialEq)]
pub struct IogpuPacer {
    config: IogpuPacingConfig,
    resolved_mode: IogpuPacingMode,
    in_flight: u8,
    layers_since_sync: usize,
    window_elapsed_us: u64,
    slot_durations_us: [u64; 8],
    slot_head: usize,
    stats: IogpuPacerStats,
}

impl IogpuPacer {
    pub fn new(config: IogpuPacingConfig, is_apple_metal: bool) -> Self {
        let config = config.clamped();
        let resolved_mode = config.resolve_mode(is_apple_metal);
        Self {
            config,
            resolved_mode,
            in_flight: 0,
            layers_since_sync: 0,
            window_elapsed_us: 0,
            slot_durations_us: [0; 8],
            slot_head: 0,
            stats: IogpuPacerStats {
                layers_submitted: 0,
                continue_count: 0,
                wait_oldest_count: 0,
                flush_drain_count: 0,
                mode: resolved_mode,
                target_window_ms: config.target_window_ms,
            },
        }
    }

    pub fn from_env(is_apple_metal: bool) -> Self {
        Self::new(IogpuPacingConfig::from_env(), is_apple_metal)
    }

    #[inline]
    pub fn config(&self) -> IogpuPacingConfig {
        self.config
    }

    #[inline]
    pub fn mode(&self) -> IogpuPacingMode {
        self.resolved_mode
    }

    #[inline]
    pub fn max_in_flight(&self) -> u8 {
        self.config.max_in_flight
    }

    #[inline]
    pub fn in_flight(&self) -> u8 {
        self.in_flight
    }

    #[inline]
    pub fn window_elapsed(&self) -> std::time::Duration {
        std::time::Duration::from_micros(self.window_elapsed_us)
    }

    #[inline]
    pub fn layers_since_sync(&self) -> usize {
        self.layers_since_sync
    }

    #[inline]
    pub fn stats(&self) -> IogpuPacerStats {
        self.stats
    }

    /// Submit one layer duration, record telemetry counters, and return the pacing action.
    #[inline]
    pub fn record_and_advance(&mut self, elapsed: std::time::Duration) -> IogpuSyncAction {
        self.submit_layer(elapsed)
    }

    /// Format the `[dubu-iogpu-pacer]` summary line.
    pub fn profile_line(&self) -> String {
        format!(
            "[dubu-iogpu-pacer] mode={} layers={} waits={} drains={} continue={}",
            self.stats.mode.as_str(),
            self.stats.layers_submitted,
            self.stats.wait_oldest_count,
            self.stats.flush_drain_count,
            self.stats.continue_count
        )
    }

    /// Emit the pacing summary line when `DUBU_IOGPU_PROFILE=1`.
    pub fn emit_profile_if_enabled(&self) {
        if iogpu_profile_enabled() {
            eprintln!("{}", self.profile_line());
        }
    }

    pub fn reset(&mut self) {
        self.in_flight = 0;
        self.layers_since_sync = 0;
        self.window_elapsed_us = 0;
        self.slot_durations_us = [0; 8];
        self.slot_head = 0;
    }

    /// Decide the sync action for submitting one layer expected to take `layer_duration`.
    ///
    /// Updates pacer state and telemetry counters as if the layer was submitted after taking
    /// the returned action.
    pub fn submit_layer(&mut self, layer_duration: std::time::Duration) -> IogpuSyncAction {
        let layer_us = layer_duration.as_micros().min(u64::MAX as u128) as u64;
        let budget_us = u64::from(self.config.target_window_ms) * 1_000;
        let action = match self.resolved_mode {
            IogpuPacingMode::Stride4 => {
                self.layers_since_sync += 1;
                self.in_flight = self.in_flight.saturating_add(1);
                self.window_elapsed_us = self.window_elapsed_us.saturating_add(layer_us);
                if self.layers_since_sync >= self.config.fallback_stride {
                    self.reset();
                    IogpuSyncAction::FlushAndDrain
                } else {
                    IogpuSyncAction::Continue
                }
            }
            IogpuPacingMode::Depth2 | IogpuPacingMode::Auto => {
                let depth = self.config.max_in_flight.clamp(1, 8) as usize;
                let projected = self.window_elapsed_us.saturating_add(layer_us);
                if projected > budget_us {
                    // Drain the expired window and start a new one with this layer.
                    self.slot_durations_us = [0; 8];
                    self.slot_durations_us[0] = layer_us;
                    self.slot_head = 0;
                    self.in_flight = 1;
                    self.window_elapsed_us = layer_us;
                    self.layers_since_sync = 1;
                    IogpuSyncAction::FlushAndDrain
                } else if (self.in_flight as usize) >= depth {
                    // Retire the oldest in-flight slot and subtract its duration before enqueueing.
                    let retired = self.slot_durations_us[self.slot_head];
                    self.slot_durations_us[self.slot_head] = layer_us;
                    self.slot_head = (self.slot_head + 1) % depth;
                    self.in_flight = depth as u8;
                    self.window_elapsed_us = self
                        .window_elapsed_us
                        .saturating_sub(retired)
                        .saturating_add(layer_us);
                    self.layers_since_sync += 1;
                    IogpuSyncAction::WaitOldestSlot
                } else {
                    let tail = (self.slot_head + self.in_flight as usize) % depth;
                    self.slot_durations_us[tail] = layer_us;
                    self.in_flight += 1;
                    self.window_elapsed_us = projected;
                    self.layers_since_sync += 1;
                    IogpuSyncAction::Continue
                }
            }
        };
        self.stats.layers_submitted = self.stats.layers_submitted.saturating_add(1);
        match action {
            IogpuSyncAction::Continue => {
                self.stats.continue_count = self.stats.continue_count.saturating_add(1);
            }
            IogpuSyncAction::WaitOldestSlot => {
                self.stats.wait_oldest_count = self.stats.wait_oldest_count.saturating_add(1);
            }
            IogpuSyncAction::FlushAndDrain => {
                self.stats.flush_drain_count = self.stats.flush_drain_count.saturating_add(1);
            }
        }
        action
    }
}

impl Device {
    #[inline]
    fn is_apple_metal_iogpu(&self) -> bool {
        self.profile.family == crate::core::TargetFamily::AppleSilicon
            && matches!(
                self.profile.backend_name.as_str(),
                "metal-native" | "wgpu-metal"
            )
    }

    /// Active IOGPU pacing configuration (env overrides + clamped 150..=250 ms window).
    pub fn iogpu_pacing_config(&self) -> IogpuPacingConfig {
        IogpuPacingConfig::from_env()
    }

    /// True on Apple Silicon Metal backends unless `DUBU_IOGPU_PACING_MODE=stride4`.
    pub fn prefers_depth2_iogpu_pacing(&self) -> bool {
        let config = self.iogpu_pacing_config();
        self.is_apple_metal_iogpu() && config.resolve_mode(true) == IogpuPacingMode::Depth2
    }

    /// True when the forward loop should drive the pacer instead of the bare stride fallback:
    /// Apple Metal auto/depth2, or an explicit `DUBU_IOGPU_PACING_MODE=depth2|stride4` override.
    pub fn uses_iogpu_pacer(&self) -> bool {
        iogpu_pacing_active_for(&self.iogpu_pacing_config(), self.is_apple_metal_iogpu())
    }

    /// Construct a pacer resolved for this device's backend class.
    pub fn iogpu_pacer(&self) -> IogpuPacer {
        IogpuPacer::new(self.iogpu_pacing_config(), self.is_apple_metal_iogpu())
    }
}
impl Device {
    /// Automatically derive compute/graph/residency policies for the active CubeCL hardware
    /// and system UMA capacity from hardware-agnostic size-based artifacts.
    pub fn compute_plan(&self, system_ram_bytes: u64) -> crate::core::ComputePlan {
        self.profile.compute_plan(
            system_ram_bytes,
            self.supports_native_dp4a,
            self.supports_cmma_f16_f32,
            self.supports_cmma8_f16_f32,
            self.supports_cmma_xmx_f16_f32,
            self.supports_metal4_tensor_ops,
            self.max_alloc_bytes,
        )
    }

    /// True only when hardware guarantees a fixed subgroup/wavefront width equal to `dim`
    /// (excluding variable-subgroup GPUs such as Intel Arc `16..32` where shaders may compile SIMD16).
    #[inline]
    pub fn has_fixed_plane_dim(&self, dim: u32) -> bool {
        self.plane_size_min == dim && self.profile.plane_dim == dim
    }

    /// True when Q4_K SoA `dp4a` prefill kernels are safe on this device (Adreno, 64-wide
    /// wave, wgpu Vulkan-WGSL, non-wasm). Deliberately separate from `supports_native_dp4a`.
    #[inline]
    pub fn supports_q4k_soa_dp4a(&self) -> bool {
        q4k_soa_dp4a_supported(
            self.profile.family,
            self.profile.plane_dim,
            self.profile.backend_name.as_str(),
            cfg!(target_family = "wasm"),
        )
    }

    /// Install the active [`crate::core::ExecutionRecipe`] and update the lock-free flag word.
    pub fn set_execution_recipe(&self, recipe: crate::core::ExecutionRecipe) {
        let flags = recipe.to_flags();
        self.recipe_flags.store(flags, Ordering::Relaxed);
        let mut guard = self
            .active_recipe
            .write()
            .unwrap_or_else(|e| e.into_inner());
        *guard = recipe;
    }

    /// Snapshot of the currently installed [`crate::core::ExecutionRecipe`].
    pub fn execution_recipe(&self) -> crate::core::ExecutionRecipe {
        self.active_recipe
            .read()
            .unwrap_or_else(|e| e.into_inner())
            .clone()
    }

    #[inline]
    pub(crate) fn recipe_flags(&self) -> u64 {
        self.recipe_flags.load(Ordering::Relaxed)
    }

    #[inline]
    pub(crate) fn recipe_gpu_graph(&self) -> bool {
        (self.recipe_flags() & crate::core::RECIPE_FLAG_GPU_GRAPH) != 0
    }

    #[inline]
    #[allow(dead_code)]
    pub(crate) fn recipe_rq_wmma_policy(&self) -> crate::core::RqWmmaPolicy {
        crate::core::RqWmmaPolicy::from_u64(
            self.recipe_flags() >> crate::core::RECIPE_RQ_WMMA_SHIFT,
        )
    }

    #[inline]
    #[allow(dead_code)]
    pub(crate) fn recipe_q8_0_i8_wmma(&self) -> bool {
        (self.recipe_flags() & crate::core::RECIPE_FLAG_Q8_0_I8_WMMA) != 0
    }

    #[inline]
    #[allow(dead_code)]
    pub(crate) fn recipe_q8_0_t1_gate_up(&self) -> bool {
        (self.recipe_flags() & crate::core::RECIPE_FLAG_Q8_0_T1_GATE_UP) != 0
    }

    #[inline]
    #[allow(dead_code)]
    pub(crate) fn recipe_hiprtc_gemv_policy(&self) -> crate::core::HiprtcGemvPolicy {
        crate::core::HiprtcGemvPolicy::from_u64(
            self.recipe_flags() >> crate::core::RECIPE_HIPRTC_GEMV_SHIFT,
        )
    }

    #[inline]
    #[cfg_attr(not(all(feature = "hip", target_os = "linux")), allow(dead_code))]
    pub(crate) fn recipe_fused_gate_up_b1(&self) -> bool {
        (self.recipe_flags() & crate::core::RECIPE_FLAG_FUSED_GATE_UP_B1) != 0
    }

    #[inline]
    #[cfg_attr(not(all(feature = "hip", target_os = "linux")), allow(dead_code))]
    pub(crate) fn recipe_coalesced_dq3x_outlier(&self) -> bool {
        (self.recipe_flags() & crate::core::RECIPE_FLAG_COALESCED_DQ3X_OUTLIER) != 0
    }

    #[inline]
    #[allow(dead_code)]
    pub(crate) fn recipe_kquant_dp4a(&self) -> bool {
        (self.recipe_flags() & crate::core::RECIPE_FLAG_KQUANT_DP4A) != 0
    }

    #[inline]
    #[allow(dead_code)]
    pub(crate) fn recipe_q4k_prefill_dp4a(&self) -> bool {
        (self.recipe_flags() & crate::core::RECIPE_FLAG_Q4K_PREFILL_DP4A) != 0
    }

    #[inline]
    #[allow(dead_code)]
    pub(crate) fn recipe_moe_supertile_wmma(&self) -> bool {
        (self.recipe_flags() & crate::core::RECIPE_FLAG_MOE_SUPERTILE_WMMA) != 0
    }

    #[inline]
    #[cfg_attr(not(all(feature = "hip", target_os = "linux")), allow(dead_code))]
    pub(crate) fn recipe_reusable_hiprtc_scratch(&self) -> bool {
        (self.recipe_flags() & crate::core::RECIPE_FLAG_REUSABLE_HIPRTC_SCRATCH) != 0
    }

    /// Lock-free effective periodic layer sync stride for batched prefill, preferring the active
    /// [`crate::core::ExecutionRecipe`] when set and falling back to [`DeviceProfile::periodic_batch_sync_stride`].
    #[inline]
    #[allow(dead_code)]
    pub fn effective_periodic_batch_sync_stride(&self) -> Option<usize> {
        crate::core::ExecutionRecipe::sync_stride_from_flags(self.recipe_flags())
            .or_else(|| self.profile.periodic_batch_sync_stride())
    }

    /// True when the active backend supports hardware graph capture (HIP/CUDA), the active
    /// execution recipe allows graphs, and `DUBU_DEV_NO_GPU_GRAPH` is not set.
    #[inline]
    pub fn supports_graph_capture(&self) -> bool {
        matches!(self.profile.backend_name.as_str(), "rocm-hip" | "cuda")
            && self.recipe_gpu_graph()
            && !crate::kernels::tunables::gpu_graph_disabled()
            && self
                .weight_budget
                .host_spilled_bytes
                .load(Ordering::Relaxed)
                == 0
    }

    /// Shared-memory row stride (in 2-byte `f16`/`bf16` elements) for `16x16x16` WMMA tiles.
    /// CUDA `wmma::load_matrix_sync` requires 16-byte-aligned rows (`tile_k + 8`);
    /// HIP, Vulkan, and Metal keep `tile_k + 4` to minimize LDS footprint while avoiding bank conflicts.
    #[inline]
    pub(crate) fn wmma_f16_stride(&self, tile_k: usize) -> usize {
        tile_k
            + if self.profile.backend_name == "cuda" {
                8
            } else {
                4
            }
    }

    /// Serialize hardware graph capture process-wide across threads sharing the same GPU stream.
    #[inline]
    pub(crate) fn lock_graph_capture(&self) -> std::sync::MutexGuard<'_, ()> {
        static GLOBAL_GRAPH_CAPTURE_LOCK: Mutex<()> = Mutex::new(());
        GLOBAL_GRAPH_CAPTURE_LOCK
            .lock()
            .unwrap_or_else(|poisoned| poisoned.into_inner())
    }

    /// Prepare the current stream for graph capture (starts the first planning run).
    pub fn graph_prepare(&self) -> std::result::Result<(), String> {
        self.client.graph_prepare().map_err(|e| format!("{e:?}"))
    }

    /// End the current graph planning run and return whether kept buffers settled.
    pub fn graph_end_run(&self) -> std::result::Result<bool, String> {
        self.client.graph_end_run().map_err(|e| format!("{e:?}"))
    }

    /// Start the next graph planning run after an unsettled [`graph_end_run`](Self::graph_end_run).
    pub fn graph_start_run(&self) -> std::result::Result<(), String> {
        self.client.graph_start_run().map_err(|e| format!("{e:?}"))
    }

    /// Begin recording launches on the current stream into a graph.
    pub fn start_capture(&self) -> std::result::Result<(), String> {
        self.client.start_capture().map_err(|e| format!("{e:?}"))
    }

    /// Stop recording and return the instantiated replayable graph.
    pub fn stop_capture(&self) -> std::result::Result<GpuGraph, String> {
        self.client.stop_capture().map_err(|e| format!("{e:?}"))
    }

    /// Stop recording and update `existing` in place when supported (HIP `hipGraphExecUpdate`),
    /// falling back to replacing `existing` with a newly captured graph on other backends.
    pub fn stop_capture_into(&self, existing: &mut GpuGraph) -> std::result::Result<(), String> {
        #[cfg(all(feature = "hip", target_os = "linux"))]
        {
            self.client
                .stop_capture_into(existing)
                .map_err(|e| format!("{e:?}"))
        }
        #[cfg(not(all(feature = "hip", target_os = "linux")))]
        {
            *existing = self.client.stop_capture().map_err(|e| format!("{e:?}"))?;
            Ok(())
        }
    }

    /// Whether the current stream is in a graph prepare/capture window.
    #[inline]
    pub fn is_capturing(&self) -> bool {
        self.client.is_capturing()
    }

    /// Overwrite an existing GPU buffer in place (same device pointer) on the current stream.
    /// Used to refresh inputs between [`GpuGraph::replay`] calls.
    pub fn write_f32_inplace(&self, buf: &GpuBuffer, data: &[f32]) {
        assert!(
            data.len() <= buf.len,
            "write_f32_inplace len {} exceeds buffer len {}",
            data.len(),
            buf.len
        );
        self.client.write(
            &buf.handle,
            cubecl::bytes::Bytes::from_bytes_vec(f32::as_bytes(data).to_vec()),
        );
    }

    /// Overwrite an existing GPU `u32` buffer in place (same device pointer) on the current stream.
    pub fn write_u32_inplace(&self, buf: &GpuBuffer, data: &[u32]) {
        assert!(
            data.len() <= buf.len,
            "write_u32_inplace len {} exceeds buffer len {}",
            data.len(),
            buf.len
        );
        self.client.write(
            &buf.handle,
            cubecl::bytes::Bytes::from_bytes_vec(u32::as_bytes(data).to_vec()),
        );
    }

    #[inline]
    pub fn record_launch(&self) {
        self.launch_count
            .fetch_add(1, std::sync::atomic::Ordering::Relaxed);
    }

    pub fn launch_count(&self) -> u64 {
        self.launch_count.load(std::sync::atomic::Ordering::Relaxed)
    }

    pub fn reset_launch_count(&self) {
        self.launch_count
            .store(0, std::sync::atomic::Ordering::Relaxed);
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::time::Duration;

    #[test]
    fn iogpu_window_clamps_to_150_250_ms_and_env_parses() {
        let defaults = IogpuPacingConfig::default();
        assert_eq!(defaults.target_window_ms, 200);
        assert_eq!(defaults.max_in_flight, 2);
        assert_eq!(defaults.fallback_stride, 4);

        let low = IogpuPacingConfig {
            target_window_ms: 50,
            ..defaults
        }
        .clamped();
        assert_eq!(low.target_window_ms, 150);
        let high = IogpuPacingConfig {
            target_window_ms: 999,
            ..defaults
        }
        .clamped();
        assert_eq!(high.target_window_ms, 250);
        assert_eq!(low.target_window(), Duration::from_millis(150));

        let env_cfg = IogpuPacingConfig::from_lookup(|key| match key {
            "DUBU_IOGPU_PACING_MODE" => Some("stride4".to_owned()),
            "DUBU_IOGPU_WINDOW_MS" => Some("400".to_owned()),
            _ => None,
        });
        assert_eq!(env_cfg.mode, IogpuPacingMode::Stride4);
        assert_eq!(env_cfg.target_window_ms, 250);

        let env_auto = IogpuPacingConfig::from_lookup(|key| match key {
            "DUBU_IOGPU_PACING_MODE" => Some("depth2".to_owned()),
            "DUBU_IOGPU_WINDOW_MS" => Some("120".to_owned()),
            _ => None,
        });
        assert_eq!(env_auto.mode, IogpuPacingMode::Depth2);
        assert_eq!(env_auto.target_window_ms, 150);
    }

    #[test]
    fn depth2_pipelines_two_slots_without_stride4_serial_sync() {
        let cfg = IogpuPacingConfig::default();
        let mut pacer = IogpuPacer::new(cfg, true);
        assert_eq!(pacer.mode(), IogpuPacingMode::Depth2);
        assert_eq!(pacer.max_in_flight(), 2);

        // Fast layers (10 ms) fill both slots without blocking on every 4th layer.
        assert_eq!(
            pacer.submit_layer(Duration::from_millis(10)),
            IogpuSyncAction::Continue
        );
        assert_eq!(pacer.in_flight(), 1);
        assert_eq!(
            pacer.submit_layer(Duration::from_millis(10)),
            IogpuSyncAction::Continue
        );
        assert_eq!(pacer.in_flight(), 2);
        for _ in 0..6 {
            assert_eq!(
                pacer.submit_layer(Duration::from_millis(10)),
                IogpuSyncAction::WaitOldestSlot
            );
            assert_eq!(pacer.in_flight(), 2);
        }
        assert!(pacer.window_elapsed() <= Duration::from_millis(200));
    }

    #[test]
    fn sliding_window_budget_expiry_flushes_and_starts_fresh_window() {
        let cfg = IogpuPacingConfig {
            target_window_ms: 200,
            ..IogpuPacingConfig::default()
        };
        let mut pacer = IogpuPacer::new(cfg, true);
        // 60 ms layers retire oldest slot at depth=2 (keeping 120 ms in flight); a 100 ms layer
        // then projects 220 ms > 200 ms budget, forcing FlushAndDrain.
        assert_eq!(
            pacer.submit_layer(Duration::from_millis(60)),
            IogpuSyncAction::Continue
        );
        assert_eq!(
            pacer.submit_layer(Duration::from_millis(60)),
            IogpuSyncAction::Continue
        );
        assert_eq!(
            pacer.submit_layer(Duration::from_millis(60)),
            IogpuSyncAction::WaitOldestSlot
        );
        assert_eq!(pacer.window_elapsed(), Duration::from_millis(120));
        assert_eq!(
            pacer.submit_layer(Duration::from_millis(100)),
            IogpuSyncAction::FlushAndDrain
        );
        assert_eq!(pacer.in_flight(), 1);
        assert_eq!(pacer.window_elapsed(), Duration::from_millis(100));
        assert_eq!(
            pacer.submit_layer(Duration::from_millis(60)),
            IogpuSyncAction::Continue
        );
        assert_eq!(pacer.in_flight(), 2);
        assert_eq!(pacer.window_elapsed(), Duration::from_millis(160));
    }

    #[test]
    fn stride4_fallback_syncs_serially_every_four_layers() {
        let cfg = IogpuPacingConfig {
            mode: IogpuPacingMode::Stride4,
            ..IogpuPacingConfig::default()
        };
        let mut pacer = IogpuPacer::new(cfg, true);
        assert_eq!(pacer.mode(), IogpuPacingMode::Stride4);
        for layer in 1..=8 {
            let action = pacer.submit_layer(Duration::from_millis(5));
            if layer % 4 == 0 {
                assert_eq!(action, IogpuSyncAction::FlushAndDrain);
                assert_eq!(pacer.in_flight(), 0);
                assert_eq!(pacer.window_elapsed(), Duration::ZERO);
            } else {
                assert_eq!(action, IogpuSyncAction::Continue);
                assert_eq!(pacer.in_flight(), (layer % 4) as u8);
                assert_eq!(
                    pacer.window_elapsed(),
                    Duration::from_millis((layer % 4) as u64 * 5)
                );
            }
        }
    }

    #[test]
    fn non_apple_auto_resolves_stride4_while_explicit_overrides_win() {
        let mut cfg = IogpuPacingConfig::default();
        assert_eq!(cfg.resolve_mode(true), IogpuPacingMode::Depth2);
        assert_eq!(cfg.resolve_mode(false), IogpuPacingMode::Stride4);
        cfg.mode = IogpuPacingMode::Stride4;
        assert_eq!(cfg.resolve_mode(true), IogpuPacingMode::Stride4);
        cfg.mode = IogpuPacingMode::Depth2;
        assert_eq!(cfg.resolve_mode(true), IogpuPacingMode::Depth2);
        assert_eq!(IogpuPacingMode::parse("auto"), IogpuPacingMode::Auto);
        assert_eq!(IogpuPacingMode::parse("depth-2"), IogpuPacingMode::Depth2);
        assert_eq!(IogpuPacingMode::parse("stride4"), IogpuPacingMode::Stride4);
    }

    #[test]
    fn iogpu_pacer_stats_account_for_every_action() {
        let cfg = IogpuPacingConfig::default();
        let mut pacer = IogpuPacer::new(cfg, true);
        assert_eq!(
            pacer.record_and_advance(Duration::from_millis(10)),
            IogpuSyncAction::Continue
        );
        assert_eq!(
            pacer.record_and_advance(Duration::from_millis(10)),
            IogpuSyncAction::Continue
        );
        assert_eq!(
            pacer.record_and_advance(Duration::from_millis(10)),
            IogpuSyncAction::WaitOldestSlot
        );
        assert_eq!(
            pacer.record_and_advance(Duration::from_millis(250)),
            IogpuSyncAction::FlushAndDrain
        );
        let stats = pacer.stats();
        assert_eq!(stats.mode, IogpuPacingMode::Depth2);
        assert_eq!(stats.target_window_ms, 200);
        assert_eq!(stats.layers_submitted, 4);
        assert_eq!(stats.continue_count, 2);
        assert_eq!(stats.wait_oldest_count, 1);
        assert_eq!(stats.flush_drain_count, 1);
        assert_eq!(
            stats.layers_submitted,
            stats.continue_count + stats.wait_oldest_count + stats.flush_drain_count
        );
        assert_eq!(
            pacer.profile_line(),
            "[dubu-iogpu-pacer] mode=depth2 layers=4 waits=1 drains=1 continue=2"
        );
        assert!(iogpu_profile_enabled_from_lookup(|key| {
            (key == "DUBU_IOGPU_PROFILE").then(|| "1".to_owned())
        }));
        assert!(!iogpu_profile_enabled_from_lookup(|_| None));
    }

    #[test]
    fn env_depth2_stride4_override_controls_active_pacer() {
        let auto = IogpuPacingConfig::from_lookup(|_| None);
        assert!(iogpu_pacing_active_for(&auto, true));
        assert!(!iogpu_pacing_active_for(&auto, false));

        let stride4 = IogpuPacingConfig::from_lookup(|key| match key {
            "DUBU_IOGPU_PACING_MODE" => Some("stride4".to_owned()),
            _ => None,
        });
        assert!(iogpu_pacing_active_for(&stride4, true));
        assert!(iogpu_pacing_active_for(&stride4, false));
        assert_eq!(
            IogpuPacer::new(stride4, true).mode(),
            IogpuPacingMode::Stride4
        );

        let depth2 = IogpuPacingConfig::from_lookup(|key| match key {
            "DUBU_IOGPU_PACING_MODE" => Some("depth2".to_owned()),
            _ => None,
        });
        assert!(iogpu_pacing_active_for(&depth2, false));
        assert_eq!(
            IogpuPacer::new(depth2, false).mode(),
            IogpuPacingMode::Depth2
        );
    }

    #[test]
    fn depth2_cuts_full_drain_syncs_on_fast_layers_and_expires_window() {
        let depth2_cfg = IogpuPacingConfig::default();
        let stride4_cfg = IogpuPacingConfig {
            mode: IogpuPacingMode::Stride4,
            ..IogpuPacingConfig::default()
        };
        let mut depth2 = IogpuPacer::new(depth2_cfg, true);
        let mut stride4 = IogpuPacer::new(stride4_cfg, true);
        for _ in 0..8 {
            let _ = depth2.record_and_advance(Duration::from_millis(20));
            let _ = stride4.record_and_advance(Duration::from_millis(20));
        }
        let d2 = depth2.stats();
        let s4 = stride4.stats();
        assert_eq!(d2.layers_submitted, 8);
        assert_eq!(s4.layers_submitted, 8);
        assert!(d2.flush_drain_count < s4.flush_drain_count);
        assert_eq!(d2.flush_drain_count, 0);
        assert_eq!(s4.flush_drain_count, 2);
        // Sliding window still keeps depth bounded via the oldest-slot wait.
        assert_eq!(d2.continue_count, 2);
        assert_eq!(d2.wait_oldest_count, 6);

        let mut expiry = IogpuPacer::new(IogpuPacingConfig::default(), true);
        assert_eq!(
            expiry.record_and_advance(Duration::from_millis(80)),
            IogpuSyncAction::Continue
        );
        assert_eq!(
            expiry.record_and_advance(Duration::from_millis(80)),
            IogpuSyncAction::Continue
        );
        // 160 ms in flight + 80 ms projected = 240 ms > 200 ms budget -> flush window.
        assert_eq!(
            expiry.record_and_advance(Duration::from_millis(80)),
            IogpuSyncAction::FlushAndDrain
        );
        assert_eq!(expiry.stats().flush_drain_count, 1);
        assert_eq!(expiry.in_flight(), 1);
    }
}
