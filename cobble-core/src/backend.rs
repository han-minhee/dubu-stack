//! The execution-backend abstraction.
//!
//! A `Backend` owns a contiguous span of transformer layers (plus optionally the
//! embedding table and/or the LM head) and all state needed to run them,
//! including its KV cache. Only `TensorData` activations and `Positions` cross
//! this boundary — in Phase 2 a `Backend` may live on a different machine.

use std::path::Path;

use crate::config::ModelConfig;
use crate::plan::StageAssignment;
use crate::tensor::{TensorData, TensorError};

#[derive(Debug, thiserror::Error)]
pub enum BackendError {
    #[error("backend does not support `{0}`")]
    Unsupported(&'static str),
    #[error("backend not loaded")]
    NotLoaded,
    #[error(transparent)]
    Tensor(#[from] TensorError),
    #[error("{0}")]
    Load(String),
    #[error("{0}")]
    Execution(String),
}

/// Positions covered by one `forward` call: a contiguous run `[start, start+len)`
/// of sequence positions, batch size 1. Prefill passes the whole prompt
/// (`start = 0`); each decode step passes one position.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Positions {
    pub start: usize,
    pub len: usize,
}

pub trait Backend: Send {
    fn name(&self) -> &str;

    /// Load and prepare this stage from the shared GGUF file, reading only the
    /// tensors it needs: its layer span, plus embedding/head tensors when the
    /// assignment says this stage owns them.
    fn load(
        &mut self,
        gguf_path: &Path,
        cfg: &ModelConfig,
        assignment: &StageAssignment,
    ) -> Result<(), BackendError>;

    /// Run this stage's layers over `hidden` `[1, positions.len, hidden_size]`
    /// (F32) and return the transformed hidden states with the same shape.
    /// The backend appends the K/V for these positions to its internal cache.
    fn forward(
        &mut self,
        hidden: TensorData,
        positions: Positions,
    ) -> Result<TensorData, BackendError>;

    /// Drop the KV cache to start a new sequence.
    fn reset(&mut self) -> Result<(), BackendError>;

    /// Token embedding lookup -> `[1, tokens.len(), hidden_size]` (F32).
    /// Only implemented by stages with `owns_embedding`.
    fn embed(&mut self, _tokens: &[u32]) -> Result<TensorData, BackendError> {
        Err(BackendError::Unsupported("embed"))
    }

    /// Final RMSNorm + LM head over `hidden_last` `[1, 1, hidden_size]`
    /// -> logits `[1, vocab_size]` (F32). Only implemented by stages with `owns_head`.
    fn lm_head(&mut self, _hidden_last: TensorData) -> Result<TensorData, BackendError> {
        Err(BackendError::Unsupported("lm_head"))
    }
}
