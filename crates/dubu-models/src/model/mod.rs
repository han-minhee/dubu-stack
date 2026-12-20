#![allow(clippy::assign_op_pattern, clippy::unnecessary_cast)]

use std::sync::Arc;

use crate::config::ModelConfig;
use crate::dist::DistContext;
use crate::lora::LoraRegistry;
use crate::weights::TransformerWeights;
use cubecl::prelude::*;
use dubu_dist::{CommBackend, ParallelMode};
use dubu_kernels::UmaDevice;

mod forward;
mod ops;

#[allow(unused_imports)]
use ops::add_bias_rows;
#[allow(unused_imports)]
use ops::add_bias_rows_kernel;
#[allow(unused_imports)]
use ops::add_residual;
#[allow(unused_imports)]
use ops::add_residual_kernel;
#[allow(unused_imports)]
use ops::mean_pool_rows_kernel;
#[allow(unused_imports)]
use ops::slice_last_row_kernel;
#[allow(unused_imports)]
use ops::tp_allreduce_residual_and_optional_norm;
#[allow(unused_imports)]
use ops::try_fused_dense_gate_up_swiglu;
#[allow(unused_imports)]
use ops::try_fused_qk_proj;

/// Complete Transformer model running end-to-end on CubeCL UMA kernels.
pub struct TransformerModel {
    pub dev: UmaDevice,
    pub config: ModelConfig,
    pub weights: TransformerWeights,
    pub dist: Option<DistContext>,
    pub npu: Option<Arc<dubu_npu::NpuSession>>,
    pub original_n_layers: usize,
    pub lora: LoraRegistry,
}

/// Optional `(comm, parallel_mode, layer_split)` configuration for distributed loading.
pub type DistLoadSpec = (Arc<dyn CommBackend>, ParallelMode, Option<Vec<usize>>);
