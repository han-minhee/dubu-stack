use thiserror::Error;

#[derive(Debug, Error)]
pub enum NpuError {
    #[error("NPU unavailable: {0}")]
    Unavailable(String),
    #[error("failed to load NPU runtime: {0}")]
    RuntimeLoad(String),
    #[error("NPU graph/kernel compilation failed: {0}")]
    CompileFailed(String),
    #[error("NPU execution failed: {0}")]
    ExecutionFailed(String),
    #[error("unsupported NPU dtype: {0}")]
    UnsupportedDType(String),
    #[error("NPU shape mismatch: {0}")]
    ShapeMismatch(String),
    #[error("NPU artifact cache error: {0}")]
    CacheError(String),
    #[error("NPU memory budget exceeded: {0}")]
    BudgetExceeded(String),
}

pub type Result<T> = std::result::Result<T, NpuError>;
