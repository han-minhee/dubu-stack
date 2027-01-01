use dubu_kernels::kernels::{Device, GpuBuffer};
use serde::{Deserialize, Serialize};

use crate::models::config::Result;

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
    /// When `true`, reads back the last token's `[hidden_size]` post-embedding residual vector.
    pub capture_embed_hidden: bool,
    /// When `true`, reads back the last token's `(input, output)` vectors for modifiable linear targets.
    pub capture_module_io: bool,
}

impl Default for ScopedForwardOptions {
    fn default() -> Self {
        Self {
            layer_indices: None,
            run_embed: true,
            run_lm_head: true,
            sync_profile: false,
            capture_layer_hidden: false,
            capture_embed_hidden: false,
            capture_module_io: false,
        }
    }
}

/// Output produced by `TransformerModel::forward_scoped`.
#[derive(Debug, Clone, Default)]
pub struct ScopedForwardOutput {
    pub profile: ScopedForwardProfile,
    pub embed_hidden: Option<Vec<f32>>,
    pub layer_hidden: Vec<(usize, Vec<f32>)>,
    pub module_io: Vec<(String, Vec<f32>, Vec<f32>)>,
}

/// Mutable execution tracker passed into architecture-specific forward kernels.
pub struct ScopedRunControl<'a> {
    pub opts: &'a ScopedForwardOptions,
    pub profile: ScopedForwardProfile,
    pub embed_hidden: Option<Vec<f32>>,
    pub layer_hidden: Vec<(usize, Vec<f32>)>,
    pub module_io: Vec<(String, Vec<f32>, Vec<f32>)>,
}

impl<'a> ScopedRunControl<'a> {
    pub fn new(opts: &'a ScopedForwardOptions) -> Self {
        Self {
            opts,
            profile: ScopedForwardProfile::default(),
            embed_hidden: None,
            layer_hidden: Vec::new(),
            module_io: Vec::new(),
        }
    }

    pub fn should_run_layer(&self, idx: usize) -> bool {
        match &self.opts.layer_indices {
            None => true,
            Some(list) => list.contains(&idx),
        }
    }

    /// Record the last token row `[(batch - 1) * dim .. batch * dim]` from a GPU f32 buffer.
    pub fn read_last_row(
        dev: &Device,
        buf: &GpuBuffer,
        batch: usize,
        dim: usize,
    ) -> Result<Vec<f32>> {
        let host = dev.read_f32(buf)?;
        let start = batch.saturating_sub(1) * dim;
        let end = (start + dim).min(host.len());
        Ok(host[start..end].to_vec())
    }

    /// Record the last token's post-embedding hidden vector when `capture_embed_hidden` is set.
    pub fn record_embed_hidden(
        &mut self,
        dev: &Device,
        buf: &GpuBuffer,
        batch: usize,
        hidden_dim: usize,
    ) -> Result<()> {
        if self.opts.capture_embed_hidden {
            self.embed_hidden = Some(Self::read_last_row(dev, buf, batch, hidden_dim)?);
        }
        Ok(())
    }

    /// Record the last token's `(input, output)` vectors for a modifiable linear projection.
    #[allow(clippy::too_many_arguments)]
    pub fn record_last_row_io(
        &mut self,
        dev: &Device,
        target: String,
        x_buf: &GpuBuffer,
        in_dim: usize,
        y_buf: &GpuBuffer,
        out_dim: usize,
        batch: usize,
    ) -> Result<()> {
        if !self.opts.capture_module_io {
            return Ok(());
        }
        let x_last = Self::read_last_row(dev, x_buf, batch, in_dim)?;
        let y_last = Self::read_last_row(dev, y_buf, batch, out_dim)?;
        self.module_io.push((target, x_last, y_last));
        Ok(())
    }
}
