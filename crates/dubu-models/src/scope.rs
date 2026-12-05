use serde::{Deserialize, Serialize};

/// Structural & footprint metadata for a single loaded model layer.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct LayerSpec {
    pub layer_idx: usize,
    pub layer_kind: String,
    pub weight_bytes: u64,
    pub active_decode_bytes: u64,
}

/// Synchronized per-operator execution breakdown for one layer.
#[derive(Debug, Clone, Default, Serialize, Deserialize)]
pub struct LayerOpBreakdown {
    pub layer_idx: usize,
    pub layer_kind: String,
    pub total_ms: f64,
    pub attn_norm_qkv_ms: f64,
    pub rope_kv_ms: f64,
    pub indexer_ms: f64,
    pub attn_ms: f64,
    pub o_proj_ms: f64,
    pub ffn_norm_ms: f64,
    pub ffn_or_moe_ms: f64,
    pub comm_ms: f64,
    pub other_ms: f64,
    pub kernel_launches: u64,
    pub active_bytes: u64,
}

/// Aggregate operator profile across a scoped forward pass (single layer, partial slice, or full model).
#[derive(Debug, Clone, Default, Serialize, Deserialize)]
pub struct ScopedForwardProfile {
    pub embed_ms: f64,
    pub layers: Vec<LayerOpBreakdown>,
    pub lm_head_ms: f64,
    pub total_ms: f64,
    pub total_kernel_launches: u64,
    pub active_bytes: u64,
}

/// Controls which stages and layers execute during `TransformerModel::forward_scoped`.
#[derive(Debug, Clone)]
pub struct ScopedForwardOptions {
    /// `None` runs all loaded layers; `Some(indices)` executes only matching layer indices.
    pub layer_indices: Option<Vec<usize>>,
    /// When `false`, skips embedding gather and reuses existing activations in `scratch.residual`.
    pub run_embed: bool,
    /// When `false`, skips final RMSNorm and LM head projection.
    pub run_lm_head: bool,
    /// When `true`, synchronizes GPU around operators and records `ScopedForwardProfile.layers`.
    pub sync_profile: bool,
    /// When `true`, reads back the last token's `[hidden_size]` residual vector after each layer.
    pub capture_layer_hidden: bool,
}

impl Default for ScopedForwardOptions {
    fn default() -> Self {
        Self {
            layer_indices: None,
            run_embed: true,
            run_lm_head: true,
            sync_profile: false,
            capture_layer_hidden: false,
        }
    }
}

/// Output produced by `TransformerModel::forward_scoped`.
#[derive(Debug, Clone, Default)]
pub struct ScopedForwardOutput {
    pub profile: ScopedForwardProfile,
    pub layer_hidden: Vec<(usize, Vec<f32>)>,
}

/// Mutable execution tracker passed into architecture-specific forward kernels.
pub struct ScopedRunControl<'a> {
    pub opts: &'a ScopedForwardOptions,
    pub profile: ScopedForwardProfile,
    pub layer_hidden: Vec<(usize, Vec<f32>)>,
}

impl<'a> ScopedRunControl<'a> {
    pub fn new(opts: &'a ScopedForwardOptions) -> Self {
        Self {
            opts,
            profile: ScopedForwardProfile::default(),
            layer_hidden: Vec::new(),
        }
    }

    pub fn should_run_layer(&self, idx: usize) -> bool {
        match &self.opts.layer_indices {
            None => true,
            Some(list) => list.contains(&idx),
        }
    }
}
