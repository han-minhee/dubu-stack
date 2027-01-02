//! Workspace re-exports used by `dubu-server`.

pub use dubu_catalog::catalog::profile::{Cache, Model};
#[cfg(target_os = "linux")]
pub use dubu_core::core::host::linux::{device_group, render_path};
#[cfg(feature = "media")]
pub use dubu_core::core::media_lock::{
    DEFAULT_LOCK_PATH, LockedArtifact, LockedFile, LoraSpec, ModelLock, ModelLockEntry, is_hex64,
    load_lock,
};
pub use dubu_core::core::{
    AdmissionDecision, ComputePlan, DubuConfig, KvDType, MemoryBudget, NpuCapability, NpuMode,
    NpuOffloadConfig, ServerStackConfig, SsdOffloadConfig, SsdOffloadMode,
};
pub use dubu_engine::engine::{
    BatcherConfig, BatcherScheduleOptions, ContinuousBatcher, Engine, EngineConfig, EngineError,
    GenerateParams, GenerationStats, KvCompactionMode, KvCompactionParams, LoraDtype, LoraExecMode,
    SpeculativeConfig, TokenEvent,
};
pub use dubu_kernels::kernels::Device;
pub use dubu_models::models::LoadOptions;
pub use dubu_npu::npu::probe_npu;
pub use dubu_tokenizer::tokenizer::ChatMessage;

/// Whether the batcher suffix-speculation validation path is requested by
/// `engine.speculative.suffix_batcher` or `DUBU_SPEC_SUFFIX_BATCHER=1` (default off).
pub fn suffix_batcher_requested(config_flag: bool) -> bool {
    dubu_engine::spec::suffix_batcher_requested(config_flag)
}

/// Share the underlying [`Engine`] and model path from a loaded [`dubu::Model`].
pub fn share(model: &dubu::Model) -> (std::sync::Arc<Engine>, std::path::PathBuf) {
    (model.engine_arc(), model.model_path().to_path_buf())
}
