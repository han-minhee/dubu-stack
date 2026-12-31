use super::*;

use crate::core::ShardFile;
use crate::gguf::GgufFile;
use crate::kernels::{Device, GpuBuffer};
use crate::models::arch::{
    HostEmbeddingTable, PackedMoeProj, load_matrix, load_matrix_any, load_opt_matrix,
    load_opt_matrix_any, load_opt_vec_any, load_packed_moe_proj, load_vec_any,
};
use crate::models::config::{ModelConfig, ModelError, Result};
use crate::models::dist::DistContext;
use crate::models::scratch::WeightMatrix;
use crate::models::weights::{
    LoadOptions, load_shard_matrix, load_shard_opt_matrix, load_shard_opt_vec,
    load_shard_packed_moe, load_shard_vec, read_f32_vector,
};
use std::collections::HashMap;

mod gguf;
mod shard;
pub(super) use gguf::expand_hc_norm;
pub use gguf::load_qwen4_weights;
pub use gguf::load_qwen4_weights_dist;
pub(super) use gguf::try_concat_f32_rows;
pub(super) use gguf::try_concat_q8_0_soa_rows;
pub use shard::load_qwen4_weights_shard;
