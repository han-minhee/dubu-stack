#![allow(
    clippy::too_many_arguments,
    clippy::assign_op_pattern,
    clippy::unnecessary_cast
)]

#[cfg(feature = "model-deepseek41")]
pub mod deepseek41;
#[cfg(feature = "model-ernie55")]
pub mod ernie55;
#[cfg(feature = "model-gemma4")]
pub mod gemma4;
pub mod graph;
#[cfg(feature = "model-hy4-flash")]
pub mod hy4_flash;
#[cfg(feature = "model-inkling2")]
pub mod inkling2;
#[cfg(feature = "model-ling3")]
pub mod ling3;
#[cfg(feature = "model-minimax-m3")]
pub mod minimax_m3;
#[cfg(feature = "model-muse-glimmer")]
pub mod muse_glimmer;
#[cfg(feature = "model-nemochonk")]
pub mod nemochonk;
pub mod offload_table;
#[cfg(feature = "model-qwen4")]
pub mod qwen4;
pub mod spec_tap;
#[cfg(test)]
mod tests;

mod cpu_ref;
mod dist_ops;
mod ffn;
mod loaders;
mod ops;
mod packed_moe;

pub use dubu_kernels::kernels::indexer::select_top_k_indices as indexer_top_k;
pub use offload_table::{HostEmbeddingTable, RowPrefetchHandle};

pub use cpu_ref::CpuExpert;
pub use cpu_ref::CpuFrontierFfn;
pub use cpu_ref::cpu_apply_ffn_act;
pub use cpu_ref::cpu_dequant_slice;
pub use cpu_ref::cpu_forward_ffn;
pub use cpu_ref::cpu_gelu_tanh;
pub use cpu_ref::cpu_l2_clip;
pub use cpu_ref::cpu_l2_norm;
pub use cpu_ref::cpu_load_3d_slices;
pub use cpu_ref::cpu_load_frontier_ffn;
pub use cpu_ref::cpu_load_matrix;
pub use cpu_ref::cpu_load_opt_matrix;
pub use cpu_ref::cpu_load_opt_matrix_any;
pub use cpu_ref::cpu_load_opt_vec_any;
pub use cpu_ref::cpu_load_vec_any;
pub use cpu_ref::cpu_matmul;
pub use cpu_ref::cpu_rms_norm;
pub use cpu_ref::cpu_rms_norm_no_weight;
pub use cpu_ref::cpu_rope_ex;
pub use cpu_ref::cpu_sigmoid;
pub use dist_ops::dist_exchange_gpu_bf16_peer;
pub use dist_ops::dist_pp_recv_residual;
pub use dist_ops::dist_pp_send_residual;
pub use dist_ops::dist_tp_allreduce_gpu_inplace;
pub use ffn::FrontierFfnWeights;
pub use ffn::PackedMoeProf;
pub use ffn::apply_ffn_activation_gpu;
pub use ffn::gpu_forward_ffn;
pub use ffn::gpu_forward_ffn_ex;
pub use ffn::gpu_forward_ffn_with_npu;
pub use ffn::load_frontier_ffn_weights;
pub use loaders::load_3d_matrix_slices;
pub use loaders::load_gguf_matrix_sharded;
pub use loaders::load_gguf_matrix_sharded_bf16;
pub use loaders::load_matrix;
pub use loaders::load_matrix_any;
pub use loaders::load_opt_host_vec;
pub use loaders::load_opt_matrix;
pub use loaders::load_opt_matrix_any;
pub use loaders::load_opt_vec;
pub use loaders::load_opt_vec_any;
pub use loaders::load_packed_moe_proj;
pub use loaders::load_vec;
pub use loaders::load_vec_any;
pub use ops::add_bias;
pub use ops::add_inplace;
pub use ops::add_into;
pub use ops::compute_ngram_hash_indices;
pub use ops::copy_slice;
pub use ops::extract_strided_cols;
pub use ops::interleave_pair;
pub use ops::mean_cols;
pub use ops::mul_broadcast_row;
pub use ops::mul_elem;
pub use ops::scale_rows_by_vec;
pub use ops::scatter_strided_cols;
pub use ops::signed_sqrt_dot_gate;
pub use ops::split_deltanet_qkv;
pub use ops::split_interleaved_q_gate;
pub use packed_moe::HostMoeLayout;
pub use packed_moe::HostSpilledMoeProj;
pub use packed_moe::PackedMoeProj;
pub use packed_moe::PackedMoeSupertileRoute;
pub use packed_moe::StagedGpuBuf;
pub use packed_moe::StagedMoeProj;
pub use packed_moe::SupertileMoeProjFormat;
pub use packed_moe::select_packed_moe_supertile_route;

pub use dist_ops::tp_allreduce_f32_inplace;
pub use ffn::gpu_forward_packed_moe_exec;
pub use ffn::packed_moe_supports_b1_blocksum;
pub use ffn::try_moe_forward_b1_blocksum;
pub use ops::linear_blocksum;
pub use ops::linear_normed_group;
pub use ops::linear_normed_group_prequant_fwht;
pub use packed_moe::make_moe_proj_budgeted;
pub use packed_moe::materialize_active_moe_trio;

#[cfg(test)]
pub use cpu_ref::cpu_layer_norm;
pub use loaders::upload_q8_0_soa_moe;
