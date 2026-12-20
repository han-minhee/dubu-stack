use crate::arch::{FrontierFfnWeights, HostEmbeddingTable};
use crate::scratch::WeightMatrix;
use dubu_kernels::GpuBuffer;

mod cpu;
mod forward;
mod helpers;
mod loader;
mod profile;

pub use cpu::CpuGemma4Layer;
pub use cpu::CpuGemma4Model;
pub use forward::BatchedDecodeInfo;
pub use forward::gpu_forward_gemma4;
pub use forward::gpu_forward_gemma4_decode_batch;
pub use forward::gpu_forward_gemma4_decode_batch_logits;
pub use forward::gpu_forward_gemma4_into_scratch;
pub use forward::gpu_forward_gemma4_into_scratch_dist;
pub use forward::gpu_forward_gemma4_into_scratch_dist_npu;
pub use forward::gpu_forward_gemma4_scoped;
pub use forward::gpu_forward_gemma4_scoped_dist;
pub use forward::gpu_forward_gemma4_scoped_dist_npu;
pub use forward::gpu_forward_gemma4_verify_last_k;
pub use forward::gpu_forward_gemma4_verify_last_k_into_scratch;
pub use forward::gpu_forward_gemma4_verify_last_k_into_scratch_dist;
pub use forward::gpu_forward_gemma4_verify_last_k_into_scratch_dist_npu;
pub use loader::load_gemma4_weights;
pub use loader::load_gemma4_weights_dist;
pub use loader::load_gemma4_weights_shard;
pub use profile::Gemma4DecodeProfile;
pub use profile::gpu_profile_gemma4_batch;
pub use profile::gpu_profile_gemma4_batch_dist;
pub use profile::gpu_profile_gemma4_decode;

pub(crate) use helpers::gemma4_layer_active_bytes;

#[allow(unused_imports)]
use forward::gpu_forward_gemma4_core;
#[allow(unused_imports)]
use helpers::apply_attn_post_norm_and_chain_ffn;
#[allow(unused_imports)]
use helpers::apply_post_norm_and_chain_next;
#[allow(unused_imports)]
use helpers::can_gemv_dp4a_b1;
#[allow(unused_imports)]
use helpers::is_geglu_dp4a_eligible;
#[allow(unused_imports)]
use helpers::linear_qkv_sep_blocksum;
#[allow(unused_imports)]
use helpers::rms_norm_or_fwht_q8_1_blocksum;
#[allow(unused_imports)]
use helpers::tp_all_reduce_and_attn_post_norm_chain_ffn;
#[allow(unused_imports)]
use helpers::tp_all_reduce_and_post_norm_chain_next;
#[allow(unused_imports)]
use helpers::tp_all_reduce_gpu_x_inplace;
#[allow(unused_imports)]
use helpers::use_fused_geglu_q8_1;
#[allow(unused_imports)]
use loader::read_shard_f32_scalar;
#[allow(unused_imports)]
use loader::read_shard_opt_matrix_any;
#[allow(unused_imports)]
use loader::read_shard_opt_vec_any;
#[allow(unused_imports)]
use loader::read_shard_vec_any;

pub struct Gemma4LayerWeights {
    pub is_swa: bool,
    pub has_kv_write: bool,
    pub tie_k_v: bool,
    pub n_kv_heads: usize,
    pub head_dim: usize,
    pub attn_norm: GpuBuffer,
    pub wqkv: Option<WeightMatrix>,
    pub wq: Option<WeightMatrix>,
    pub wk: Option<WeightMatrix>,
    pub wv: Option<WeightMatrix>,
    pub wo: WeightMatrix,
    pub attn_q_norm: GpuBuffer,
    pub attn_k_norm: Option<GpuBuffer>,
    pub attn_post_norm: GpuBuffer,
    pub ffn_norm: GpuBuffer,
    pub ffn_dense_mlp: Option<(WeightMatrix, WeightMatrix, WeightMatrix)>, // (gate, up, down)
    pub ffn_moe: Option<FrontierFfnWeights>,
    pub ffn_pre_norm_2: Option<GpuBuffer>,
    pub ffn_post_norm_1: Option<GpuBuffer>,
    pub ffn_post_norm_2: Option<GpuBuffer>,
    pub ffn_gate_inp_s: Option<GpuBuffer>,
    pub ffn_post_norm: GpuBuffer,
    pub ple_inp_gate: Option<WeightMatrix>,
    pub ple_proj: Option<WeightMatrix>,
    pub ple_post_norm: Option<GpuBuffer>,
    pub out_scale: Option<f32>,
}

pub struct Gemma4Weights {
    pub layers: Vec<Gemma4LayerWeights>,
    pub layer_offset: usize,
    pub rope_freqs: Option<GpuBuffer>,
    pub per_layer_tok_embd: Option<HostEmbeddingTable>,
    pub per_layer_model_proj: Option<WeightMatrix>,
    pub per_layer_proj_norm: Option<GpuBuffer>,
}

impl Gemma4Weights {
    pub fn gpu_bytes(&self, n_experts_used: usize) -> u64 {
        let mut total = 0u64;
        if let Some(rf) = &self.rope_freqs {
            total += rf.byte_len() as u64;
        }
        if let Some(m) = &self.per_layer_model_proj {
            total += m.gpu_bytes();
        }
        for l in &self.layers {
            total += l.wo.gpu_bytes();
            if let Some(wqkv) = &l.wqkv {
                total += wqkv.gpu_bytes();
            }
            if let Some(wq) = &l.wq {
                total += wq.gpu_bytes();
            }
            if let Some(wk) = &l.wk {
                total += wk.gpu_bytes();
            }
            if let Some(wv) = &l.wv {
                total += wv.gpu_bytes();
            }
            if let Some((g, u, d)) = &l.ffn_dense_mlp {
                total += g.gpu_bytes() + u.gpu_bytes() + d.gpu_bytes();
            }
            if let Some(moe) = &l.ffn_moe {
                total += moe.gpu_bytes(n_experts_used);
            }
            if let Some(m) = &l.ple_inp_gate {
                total += m.gpu_bytes();
            }
            if let Some(m) = &l.ple_proj {
                total += m.gpu_bytes();
            }
        }
        total
    }
}
