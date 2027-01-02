//! NPU probing, calibration, and hybrid prefill/draft offload backends.

pub mod accel;
pub mod backend;
pub mod cache;
pub mod deps;
pub mod draft;
pub mod error;
pub mod lane;
pub mod onnx_proto;
pub mod plugin;
pub mod power_governor;
pub mod probe;
pub mod registry;
pub mod subgraph;
#[cfg(target_os = "windows")]
mod win_dll;

pub use accel::{AccelNativeDType, AcceleratorBackend, AcceleratorDescriptor};
pub use backend::{
    DraftTokenSource, GemmExecutor, NpuSession, ZeroCopyGemmStatus, active_npu_power_profile,
    set_active_npu_power_profile,
};
pub use cache::{ArtifactCache, ArtifactKey, BackgroundCompiler, CompiledArtifact};
pub use deps::{
    AUTO_DEP_FAILURE_COOLDOWN_SECS, AutoDepAttempt, AutoDepsOutcome, AutoDepsState, DepCheck,
    DepStatus, DependencyKind, DependencyReport, MemlockAdjustResult, NpuFixAction, NpuFixOptions,
    NpuFixReport, NpuRuntimeArtifact, StackDepAction, StackDepCleanReport, StackDepPlanReport,
    StackDepVerifyEntry, StackDepVerifyReport, StackDependencyReport, StackDepsManifest,
    StackDepsOptions, StackFixReport, StackRuntimeArtifact, XDNA_MIN_MEMLOCK_BYTES,
    activate_managed_runtime_env, apply_npu_fixes, apply_stack_dep_fixes, auto_deps_allowed,
    check_npu_dependencies, check_stack_dependencies, clean_stack_deps, clear_failure_cooldown,
    detect_missing_npu_vendors, detect_missing_npu_vendors_from, ensure_memlock_limit,
    ensure_stack_runtime_deps_auto, evaluate_ttm_gtt_mismatch, install_stack_deps,
    is_in_failure_cooldown, load_auto_deps_state, load_stack_artifacts, managed_npu_runtime_root,
    managed_subdir_dir, managed_vendor_runtime_dir, normalize_zip_entry_path,
    npu_runtime_search_dirs, pinned_npu_artifacts, pinned_stack_artifacts, plan_npu_fixes,
    plan_stack_deps, save_auto_deps_state, set_auto_deps_enabled, sha256_file_hex,
    validate_archive_member_path, validate_manifest_artifact, verify_sha256_file,
    verify_stack_deps,
};
pub use draft::{
    AsyncSpeculativeDrafter, HttpNpuDraftSource, ResidentInt4NpuDrafter, SramLookaheadHelper,
    TokenCodec,
};
pub use error::{NpuError, Result};
pub use lane::{
    NpuLaneKind, NpuLaneSnapshot, NpuLaneTelemetry, can_dispatch_lane, try_gemm_on_lane,
};
pub use plugin::{
    DUBU_ACCEL_ABI_VERSION, DUBU_ACCEL_EXT_ABI_VERSION, DUBU_ACCEL_PLUGINS_ENV,
    DUBU_ACCEL_V1_EXT_SYMBOL, DUBU_ACCEL_V1_SYMBOL, DubuAccelExtInfo, DubuAccelV1GetExtInfoFn,
    DubuAccelV1GetOpsFn, DubuAccelV1Info, DubuAccelV1Ops, DynamicPluginExecutor,
    DynamicPluginProvider, default_plugin_dir, discover_plugin_paths, load_discovered_plugins,
    validate_ext_info, validate_v1_info, validate_v1_ops,
};
pub use power_governor::{
    AdaptiveBackoff, BackoffTier, LinuxSysfsAmdReader, PPT_SAMPLE_INTERVAL_DEFAULT_MS,
    PPT_SAMPLE_INTERVAL_MAX_MS, PPT_SAMPLE_INTERVAL_MIN_MS, PptGovernor, PptGovernorConfig,
    PptGovernorState, PptTelemetrySample, PptThrottleDecision, TIER0_MAX_WAIT, TIER1_MAX_WAIT,
    TelemetryReader, WaitPkgCaps, adaptive_wait_step, parse_amd_dpm_clock_mhz,
    parse_amd_smi_metrics, wait_until,
};
pub use probe::{
    classify_amd_xdna_hint, classify_amd_xdna_pci_id, classify_intel_npu_hint,
    classify_intel_npu_pci_id, classify_qualcomm_htp_arch, estimate_apple_ane_tops, probe_all_npus,
    probe_npu,
};

/// Register the live NPU probe with `topo::discover_host_graph()`.
pub fn register_topo_probe() {
    dubu_core::topo::register_npu_probe(probe_npu);
}
pub use registry::{Provider, ProviderRegistry};
pub use subgraph::{NpuFusedFfnSubgraph, NpuGemmSubgraph, NpuQueue, default_prefill_shape_buckets};
