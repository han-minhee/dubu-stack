//! NPU probing, calibration, and hybrid prefill/draft offload backends.

pub mod backend;
pub mod cache;
pub mod deps;
pub mod draft;
pub mod error;
pub mod lane;
pub mod onnx_proto;
pub mod probe;
pub mod registry;
pub mod subgraph;
#[cfg(target_os = "windows")]
mod win_dll;

pub use backend::{DraftTokenSource, GemmExecutor, NpuSession};
pub use cache::{ArtifactCache, ArtifactKey, BackgroundCompiler, CompiledArtifact};
pub use deps::{
    DepCheck, DepStatus, DependencyReport, NpuFixAction, NpuFixOptions, NpuFixReport,
    NpuRuntimeArtifact, XDNA_MIN_MEMLOCK_BYTES, apply_npu_fixes, check_npu_dependencies,
    managed_npu_runtime_root, managed_vendor_runtime_dir, npu_runtime_search_dirs,
    pinned_npu_artifacts, plan_npu_fixes, sha256_file_hex, validate_archive_member_path,
    verify_sha256_file,
};
pub use draft::{
    AsyncSpeculativeDrafter, HttpNpuDraftSource, ResidentInt4NpuDrafter, SramLookaheadHelper,
    TokenCodec,
};
pub use error::{NpuError, Result};
pub use lane::{
    NpuLaneKind, NpuLaneSnapshot, NpuLaneTelemetry, can_dispatch_lane, try_gemm_on_lane,
};
pub use probe::{
    classify_amd_xdna_hint, classify_amd_xdna_pci_id, classify_intel_npu_hint,
    classify_intel_npu_pci_id, classify_qualcomm_htp_arch, estimate_apple_ane_tops, probe_all_npus,
    probe_npu,
};
pub use registry::{Provider, ProviderRegistry};
pub use subgraph::{NpuFusedFfnSubgraph, NpuGemmSubgraph, NpuQueue, default_prefill_shape_buckets};
