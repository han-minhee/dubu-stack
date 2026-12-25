//! Shared types required by the HTTP adapter. Keep exports explicit.
pub use crate::catalog::profile::{Cache, Model};
#[cfg(target_os = "linux")]
pub use crate::core::host::linux::{device_group, render_path};
pub use crate::core::media_lock::{
    DEFAULT_LOCK_PATH, LockedArtifact, LockedFile, LoraSpec, ModelLock, ModelLockEntry, is_hex64,
    load_lock,
};
pub use crate::core::{
    AdmissionDecision, ComputePlan, DubuConfig, MemoryBudget, NpuCapability, NpuMode,
    NpuOffloadConfig, ServerStackConfig, SsdOffloadConfig, SsdOffloadMode,
};
pub use crate::engine::{
    BatcherConfig, BatcherScheduleOptions, BatcherStats, ContinuousBatcher, EmbeddingOptions,
    Engine, EngineConfig, EngineError, GenerateParams, GenerationStats, GrammarSpec,
    KvCompactionMode, KvCompactionParams, LatencyHistogram, LoraDtype, LoraExecMode, PoolingMode,
    RequestPriority, RerankResult, SampledToken, SamplerParams, SequenceOutput, SpeculativeConfig,
    StructuralTagRule, TokenEvent, TopLogprob,
};
pub use crate::kernels::Device;
pub use crate::kv::KvDType;
pub use crate::models::LoadOptions;
pub use crate::npu::probe_npu;
pub use crate::tokenizer::ChatMessage;

pub fn share(model: &crate::Model) -> (std::sync::Arc<Engine>, std::path::PathBuf) {
    (model.0.clone(), model.1.clone())
}
