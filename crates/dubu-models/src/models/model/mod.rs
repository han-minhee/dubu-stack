#![allow(clippy::assign_op_pattern, clippy::unnecessary_cast)]

use std::sync::Arc;

use crate::models::config::ModelConfig;
use crate::models::dist::DistContext;
use crate::models::lora::LoraRegistry;
use crate::models::weights::TransformerWeights;
use cubecl::prelude::*;
use dubu_dist::dist::{CommBackend, ParallelMode};
use dubu_kernels::kernels::Device;

mod forward;
mod heretic;
mod ops;

pub use heretic::HereticTargetSpec;

use ops::add_bias_rows;
use ops::add_residual;
use ops::mean_pool_rows_kernel;
use ops::slice_last_row_kernel;
use ops::tp_allreduce_residual_and_optional_norm;
use ops::try_fused_dense_gate_up_swiglu;
use ops::try_fused_qk_proj;

/// Complete Transformer model running end-to-end on CubeCL UMA kernels.
pub struct TransformerModel {
    pub dev: Device,
    pub config: ModelConfig,
    pub weights: TransformerWeights,
    pub dist: Option<DistContext>,
    pub npu: Option<Arc<dubu_npu::npu::NpuSession>>,
    pub original_n_layers: usize,
    pub lora: LoraRegistry,
    pub quant_tier: dubu_core::core::QuantTier,
}

impl TransformerModel {
    /// Weight quantization tier used to bound adaptive speculative drafting.
    pub fn quant_tier(&self) -> dubu_core::core::QuantTier {
        self.quant_tier
    }
}

/// Per-step batched multi-slot KV metadata (`B <= MAX_SPEC_VERIFY_K`).
pub struct BatchedDecodeInfo<'a> {
    pub block_tables: &'a dubu_kernels::kernels::GpuBuffer,
    pub positions: &'a dubu_kernels::kernels::GpuBuffer,
    pub seq_lens: &'a dubu_kernels::kernels::GpuBuffer,
    pub max_blocks: usize,
}

/// Optional `(comm, parallel_mode, layer_split)` configuration for distributed loading.
pub type DistLoadSpec = (Arc<dyn CommBackend>, ParallelMode, Option<Vec<usize>>);
