#![allow(clippy::assign_op_pattern, clippy::unnecessary_cast)]

use std::sync::Arc;

use crate::dist::{CommBackend, ParallelMode};
use crate::kernels::Device;
use crate::models::config::ModelConfig;
use crate::models::dist::DistContext;
use crate::models::lora::LoraRegistry;
use crate::models::weights::TransformerWeights;
use cubecl::prelude::*;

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
use ops::try_fused_dense_gate_up_swiglu_q8_1;
use ops::try_fused_qk_proj;
use ops::try_fused_qkv_proj_q8_1;

/// Complete Transformer model running end-to-end on CubeCL UMA kernels.
pub struct TransformerModel {
    pub dev: Device,
    pub config: ModelConfig,
    pub weights: TransformerWeights,
    pub dist: Option<DistContext>,
    pub npu: Option<Arc<crate::npu::NpuSession>>,
    pub original_n_layers: usize,
    pub lora: LoraRegistry,
    pub(crate) quant_tier: crate::spec::QuantTier,
}

impl TransformerModel {
    /// Weight quantization tier used to bound adaptive speculative drafting.
    pub(crate) fn quant_tier(&self) -> crate::spec::QuantTier {
        self.quant_tier
    }
}

/// Optional `(comm, parallel_mode, layer_split)` configuration for distributed loading.
pub type DistLoadSpec = (Arc<dyn CommBackend>, ParallelMode, Option<Vec<usize>>);
