//! cobble-core: backend-agnostic types and plumbing for the cobble inference engine.
//!
//! This crate must stay free of ML-framework dependencies (candle, openvino, ...).
//! Backends implement [`backend::Backend`] and exchange activations exclusively as
//! [`tensor::TensorData`], which is designed to become the network wire format for
//! pipeline parallelism in later phases.

pub mod backend;
pub mod config;
pub mod gguf;
pub mod plan;
pub mod sampler;
pub mod scheduler;
pub mod tensor;

pub use backend::{Backend, BackendError, Positions};
pub use config::ModelConfig;
pub use plan::{LayerSpan, PipelinePlan, StageAssignment};
pub use scheduler::PipelineSession;
pub use tensor::{DType, TensorData, TensorError};
