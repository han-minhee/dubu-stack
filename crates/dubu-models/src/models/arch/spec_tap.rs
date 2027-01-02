//! Multi-layer hidden-state feature tap abstraction for MTP and EAGLE-3 style speculative heads.
//!
//! Generalizes single-stream copies (such as `copy_qwen4_hc_stream_to_mtp`) into a reusable
//! interface so architectures can capture arbitrary target layers (`low`, `mid`, `high`) into
//! a drafter's pre-allocated scratch buffers without per-family glue.

use crate::models::config::Result;
use crate::models::scratch::ExecutionScratch;
use dubu_kernels::kernels::{Device, GpuBuffer};

/// Describes which decoder layers a speculative head taps (e.g. final layer for MTP,
/// or three spaced layers `[early, mid, late]` for EAGLE-3 feature fusion).
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct SpecTapSpec {
    pub layer_indices: Vec<usize>,
    pub hidden_dim: usize,
    pub stream_mult: usize,
}

impl SpecTapSpec {
    /// Single-layer tap used by embedded MTP heads (tap the final decoder layer).
    pub fn single_last(n_layers: usize, hidden_dim: usize, stream_mult: usize) -> Self {
        Self {
            layer_indices: n_layers.checked_sub(1).into_iter().collect(),
            hidden_dim,
            stream_mult: stream_mult.max(1),
        }
    }

    /// Standard EAGLE-3 three-layer feature tap (`[n/4, n/2, n-1]`, deduplicated for tiny models).
    pub fn eagle3_default(n_layers: usize, hidden_dim: usize) -> Self {
        if n_layers == 0 {
            return Self {
                layer_indices: Vec::new(),
                hidden_dim,
                stream_mult: 1,
            };
        }
        let mut indices = vec![n_layers / 4, n_layers / 2, n_layers - 1];
        indices.sort_unstable();
        indices.dedup();
        Self {
            layer_indices: indices,
            hidden_dim,
            stream_mult: 1,
        }
    }

    pub fn should_tap(&self, layer_idx: usize) -> bool {
        self.layer_indices.binary_search(&layer_idx).is_ok()
    }
}

/// Sink receiving tapped layer activations on GPU during a target forward pass.
pub trait SpecFeatureTap {
    fn spec(&self) -> &SpecTapSpec;

    fn capture_layer_feature(
        &mut self,
        dev: &Device,
        layer_idx: usize,
        src: &GpuBuffer,
        batch: usize,
        scratch: &mut ExecutionScratch,
    ) -> Result<()>;
}
