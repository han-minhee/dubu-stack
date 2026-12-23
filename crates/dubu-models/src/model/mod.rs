#![allow(clippy::assign_op_pattern, clippy::unnecessary_cast)]

use std::sync::Arc;

use crate::config::ModelConfig;
use crate::dist::DistContext;
use crate::engram_graft::EngramGraftRuntime;
use crate::lora::LoraRegistry;
use crate::weights::TransformerWeights;
use cubecl::prelude::*;
use dubu_dist::{CommBackend, ParallelMode};
use dubu_kernels::Device;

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
    pub npu: Option<Arc<dubu_npu::NpuSession>>,
    pub original_n_layers: usize,
    pub lora: LoraRegistry,
    pub engram_graft: Option<Arc<EngramGraftRuntime>>,
}

/// Optional `(comm, parallel_mode, layer_split)` configuration for distributed loading.
pub type DistLoadSpec = (Arc<dyn CommBackend>, ParallelMode, Option<Vec<usize>>);
