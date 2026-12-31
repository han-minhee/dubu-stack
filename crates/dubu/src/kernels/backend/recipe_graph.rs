use super::*;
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
