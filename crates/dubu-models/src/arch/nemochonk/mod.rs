use super::{
    PackedMoeProj, add_inplace, copy_slice, cpu_dequant_slice, cpu_load_matrix, cpu_matmul,
    cpu_rms_norm, cpu_sigmoid, linear_blocksum, linear_normed_group, load_matrix,
    load_packed_moe_proj, load_vec, scatter_strided_cols, tp_allreduce_f32_inplace,
    upload_q8_0_soa_moe,
};
use crate::scratch::WeightMatrix;
use dubu_kernels::GpuBuffer;

mod attn;
mod cpu;
mod ffn;
mod forward;
mod loader;

pub use cpu::CpuNemoChonkAttn;
pub use cpu::CpuNemoChonkFfn;
pub use cpu::CpuNemoChonkLayer;
pub use cpu::CpuNemoChonkState;
pub use cpu::CpuNemoChonkWeights;
pub use cpu::cpu_forward_nemochonk;
pub use cpu::cpu_load_nemochonk_weights;
pub use forward::gpu_forward_nemochonk_into_scratch_dist;
pub use forward::gpu_forward_nemochonk_scoped;
pub use loader::load_nemochonk_weights_dist;
pub use loader::load_nemochonk_weights_shard;

#[allow(unused_imports)]
use attn::gpu_forward_nemochonk_attn;
#[allow(unused_imports)]
use cpu::cpu_load_3d_all;
#[allow(unused_imports)]
use cpu::cpu_relu_sqr_clamped;
#[allow(unused_imports)]
use cpu::cpu_rms_norm_batch;
#[allow(unused_imports)]
use cpu::cpu_wide_res_read;
#[allow(unused_imports)]
use cpu::cpu_wide_res_write;
#[allow(unused_imports)]
use ffn::gpu_forward_nemochonk_ffn;
#[allow(unused_imports)]
use ffn::gpu_forward_nemochonk_routed_moe;
#[allow(unused_imports)]
use forward::gpu_forward_nemochonk_core;
#[allow(unused_imports)]
use loader::load_gguf_gdp_conv1d;
#[allow(unused_imports)]
use loader::load_gguf_gdp_head_repeated_sharded;
#[allow(unused_imports)]
use loader::load_gguf_matrix_sharded;
#[allow(unused_imports)]
use loader::load_gguf_moe_sharded_mxfp4_aware;
#[allow(unused_imports)]
use loader::load_gguf_vec_any;
#[allow(unused_imports)]
use loader::load_gguf_vec_slice;

#[allow(clippy::large_enum_variant)]
pub enum NemoChonkAttnWeights {
    Gdp {
        wq: WeightMatrix,        // [local_h * d_k, H] (col-parallel)
        wk: WeightMatrix,        // [r * local_h * d_k, H] (head-strided col-parallel)
        wv: WeightMatrix,        // [r * local_h * d_v, H] (head-strided col-parallel)
        wg: WeightMatrix,        // [local_h * d_v, H] (col-parallel)
        wo: WeightMatrix,        // [H, local_h * d_v] (row-parallel)
        ssm_conv1d: GpuBuffer,   // [local_channels * conv_k] (F32)
        ssm_alpha: WeightMatrix, // [local_h, H] (col-parallel)
        ssm_beta: WeightMatrix,  // [r * local_h, H] (head-strided col-parallel)
        ssm_a: GpuBuffer,        // [local_h] (F32)
        ssm_dt_b: GpuBuffer,     // [local_h] (F32)
        ssm_norm: GpuBuffer,     // [local_h * d_v] (F32)
        n_heads_local: usize,
        d_k: usize,
        d_v: usize,
        r_steps: usize,
        conv_k: usize,
    },
    Mqa {
        wq: WeightMatrix,               // [local_heads * head_dim, H] (col-parallel)
        wk: WeightMatrix,               // [head_dim, H] (replicated)
        wv: WeightMatrix,               // [head_dim, H] (replicated)
        wo: WeightMatrix,               // [H, local_heads * head_dim] (row-parallel)
        indexer_q_norm: GpuBuffer,      // [H]
        indexer_q_norm_b: GpuBuffer,    // [H]
        indexer_k_norm: GpuBuffer,      // [idx_dim]
        indexer_k_norm_b: GpuBuffer,    // [idx_dim]
        indexer_attn_q_b: WeightMatrix, // [idx_heads * idx_dim, H] (replicated)
        indexer_attn_k: WeightMatrix,   // [idx_dim, H] (replicated)
        indexer_proj: WeightMatrix,     // [idx_heads, H] (replicated)
        local_heads: usize,
    },
}

#[allow(clippy::large_enum_variant)]
pub enum NemoChonkFfnWeights {
    Dense {
        up: WeightMatrix,   // [local_inter, H] (col-parallel)
        down: WeightMatrix, // [H, local_inter] (row-parallel)
    },
    LatentMoe {
        hc_moe_read: Option<GpuBuffer>,  // [hc_mult] (None for MTP)
        pre_exp_norm: Option<GpuBuffer>, // [H]
        gate_inp: WeightMatrix,          // [n_experts, H] (replicated)
        exp_probs_b: GpuBuffer,          // [n_experts] (F32)
        latent_down: WeightMatrix,       // [moe_latent_size, H] (replicated)
        latent_up: WeightMatrix,         // [H, moe_latent_size] (replicated)
        routed_norm: GpuBuffer,          // [moe_latent_size] (F32)
        up_exps: PackedMoeProj,          // [n_experts, local_moe_inter, moe_latent_size]
        down_exps: PackedMoeProj,        // [n_experts, moe_latent_size, local_moe_inter]
        shexp_up: WeightMatrix,          // [local_moe_inter, H] (col-parallel)
        shexp_down: WeightMatrix,        // [H, local_moe_inter] (row-parallel)
    },
}

pub struct NemoChonkLayerWeights {
    pub global_layer_idx: usize,
    pub attn_norm: GpuBuffer,
    pub hc_attn_read: GpuBuffer,
    pub hc_attn_write: GpuBuffer,
    pub hc_attn_mix: GpuBuffer,
    pub attn: NemoChonkAttnWeights,
    pub ffn_norm: Option<GpuBuffer>,
    pub hc_ffn_read: Option<GpuBuffer>,
    pub hc_ffn_write: Option<GpuBuffer>,
    pub hc_ffn_mix: Option<GpuBuffer>,
    pub ffn: Option<NemoChonkFfnWeights>,
}

pub struct NemoChonkMtpWeights {
    pub eh_proj: WeightMatrix,       // [H, 2*H]
    pub enorm: GpuBuffer,            // [H]
    pub hnorm: GpuBuffer,            // [H]
    pub shared_head_norm: GpuBuffer, // [H]
    pub attn_norm: GpuBuffer,        // [H]
    pub attn: NemoChonkAttnWeights,  // Mqa
    pub ffn_norm: Option<GpuBuffer>, // [H]
    pub ffn: Option<NemoChonkFfnWeights>,
}

pub struct NemoChonkWeights {
    pub hc_head_read: GpuBuffer, // [hc_mult]
    pub layers: Vec<NemoChonkLayerWeights>,
    pub mtp: Option<NemoChonkMtpWeights>,
}

impl NemoChonkAttnWeights {
    pub fn gpu_bytes(&self) -> u64 {
        match self {
            Self::Gdp {
                wq,
                wk,
                wv,
                wg,
                wo,
                ssm_conv1d,
                ssm_alpha,
                ssm_beta,
                ssm_a,
                ssm_dt_b,
                ssm_norm,
                ..
            } => {
                wq.gpu_bytes()
                    + wk.gpu_bytes()
                    + wv.gpu_bytes()
                    + wg.gpu_bytes()
                    + wo.gpu_bytes()
                    + ssm_alpha.gpu_bytes()
                    + ssm_beta.gpu_bytes()
                    + (ssm_conv1d.byte_len()
                        + ssm_a.byte_len()
                        + ssm_dt_b.byte_len()
                        + ssm_norm.byte_len()) as u64
            }
            Self::Mqa {
                wq,
                wk,
                wv,
                wo,
                indexer_q_norm,
                indexer_q_norm_b,
                indexer_k_norm,
                indexer_k_norm_b,
                indexer_attn_q_b,
                indexer_attn_k,
                indexer_proj,
                ..
            } => {
                wq.gpu_bytes()
                    + wk.gpu_bytes()
                    + wv.gpu_bytes()
                    + wo.gpu_bytes()
                    + indexer_attn_q_b.gpu_bytes()
                    + indexer_attn_k.gpu_bytes()
                    + indexer_proj.gpu_bytes()
                    + (indexer_q_norm.byte_len()
                        + indexer_q_norm_b.byte_len()
                        + indexer_k_norm.byte_len()
                        + indexer_k_norm_b.byte_len()) as u64
            }
        }
    }
}

impl NemoChonkFfnWeights {
    pub fn gpu_bytes(&self) -> u64 {
        match self {
            Self::Dense { up, down } => up.gpu_bytes() + down.gpu_bytes(),
            Self::LatentMoe {
                hc_moe_read,
                pre_exp_norm,
                gate_inp,
                exp_probs_b,
                latent_down,
                latent_up,
                routed_norm,
                up_exps,
                down_exps,
                shexp_up,
                shexp_down,
            } => {
                gate_inp.gpu_bytes()
                    + latent_down.gpu_bytes()
                    + latent_up.gpu_bytes()
                    + up_exps.byte_size()
                    + down_exps.byte_size()
                    + shexp_up.gpu_bytes()
                    + shexp_down.gpu_bytes()
                    + hc_moe_read.as_ref().map_or(0, GpuBuffer::byte_len) as u64
                    + pre_exp_norm.as_ref().map_or(0, GpuBuffer::byte_len) as u64
                    + (exp_probs_b.byte_len() + routed_norm.byte_len()) as u64
            }
        }
    }

    pub fn active_decode_bytes(&self, k_used: usize) -> u64 {
        match self {
            Self::Dense { up, down } => up.gpu_bytes() + down.gpu_bytes(),
            Self::LatentMoe {
                hc_moe_read,
                pre_exp_norm,
                gate_inp,
                exp_probs_b,
                latent_down,
                latent_up,
                routed_norm,
                up_exps,
                down_exps,
                shexp_up,
                shexp_down,
            } => {
                gate_inp.gpu_bytes()
                    + latent_down.gpu_bytes()
                    + latent_up.gpu_bytes()
                    + up_exps.active_gpu_bytes(k_used)
                    + down_exps.active_gpu_bytes(k_used)
                    + shexp_up.gpu_bytes()
                    + shexp_down.gpu_bytes()
                    + hc_moe_read.as_ref().map_or(0, GpuBuffer::byte_len) as u64
                    + pre_exp_norm.as_ref().map_or(0, GpuBuffer::byte_len) as u64
                    + (exp_probs_b.byte_len() + routed_norm.byte_len()) as u64
            }
        }
    }
}

impl NemoChonkLayerWeights {
    pub fn gpu_bytes(&self) -> u64 {
        (self.attn_norm.byte_len()
            + self.hc_attn_read.byte_len()
            + self.hc_attn_write.byte_len()
            + self.hc_attn_mix.byte_len()
            + self.ffn_norm.as_ref().map_or(0, GpuBuffer::byte_len)
            + self.hc_ffn_read.as_ref().map_or(0, GpuBuffer::byte_len)
            + self.hc_ffn_write.as_ref().map_or(0, GpuBuffer::byte_len)
            + self.hc_ffn_mix.as_ref().map_or(0, GpuBuffer::byte_len)) as u64
            + self.attn.gpu_bytes()
            + self.ffn.as_ref().map_or(0, NemoChonkFfnWeights::gpu_bytes)
    }

    pub fn active_decode_bytes(&self, k_used: usize) -> u64 {
        (self.attn_norm.byte_len()
            + self.hc_attn_read.byte_len()
            + self.hc_attn_write.byte_len()
            + self.hc_attn_mix.byte_len()
            + self.ffn_norm.as_ref().map_or(0, GpuBuffer::byte_len)
            + self.hc_ffn_read.as_ref().map_or(0, GpuBuffer::byte_len)
            + self.hc_ffn_write.as_ref().map_or(0, GpuBuffer::byte_len)
            + self.hc_ffn_mix.as_ref().map_or(0, GpuBuffer::byte_len)) as u64
            + self.attn.gpu_bytes()
            + self
                .ffn
                .as_ref()
                .map_or(0, |f| f.active_decode_bytes(k_used))
    }
}

impl NemoChonkMtpWeights {
    pub fn gpu_bytes(&self) -> u64 {
        self.eh_proj.gpu_bytes()
            + (self.enorm.byte_len()
                + self.hnorm.byte_len()
                + self.shared_head_norm.byte_len()
                + self.attn_norm.byte_len()
                + self.ffn_norm.as_ref().map_or(0, GpuBuffer::byte_len)) as u64
            + self.attn.gpu_bytes()
            + self.ffn.as_ref().map_or(0, NemoChonkFfnWeights::gpu_bytes)
    }
}

impl NemoChonkWeights {
    pub fn gpu_bytes(&self) -> u64 {
        self.hc_head_read.byte_len() as u64
            + self
                .layers
                .iter()
                .map(NemoChonkLayerWeights::gpu_bytes)
                .sum::<u64>()
            + self.mtp.as_ref().map_or(0, NemoChonkMtpWeights::gpu_bytes)
    }

    pub fn active_decode_bytes(&self, n_experts_used: usize) -> u64 {
        self.hc_head_read.byte_len() as u64
            + self
                .layers
                .iter()
                .map(|l| l.active_decode_bytes(n_experts_used))
                .sum::<u64>()
    }
}
