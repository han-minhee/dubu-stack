use super::offload_table::HostEmbeddingTable;
use super::{
    PackedMoeProj, add_inplace, add_into, copy_slice, cpu_dequant_slice, extract_strided_cols,
    load_matrix, load_matrix_any, load_opt_vec, load_packed_moe_proj, load_vec, load_vec_any,
    scatter_strided_cols,
};
#[cfg(test)]
use super::{
    cpu_apply_ffn_act, cpu_load_3d_slices, cpu_load_matrix, cpu_load_opt_matrix, cpu_matmul,
    cpu_rms_norm, cpu_rms_norm_no_weight, cpu_rope_ex, cpu_sigmoid,
};
use crate::models::scratch::WeightMatrix;
use dubu_kernels::kernels::backend::GpuBuffer;

/// Per-row dynamic FP8 E4M3 round-trip applied to Engram embeddings before per-head RMSNorm,
/// matching `HYV4FlashEngramLayer` `_fp8_round_trip` in the reference implementation.
pub(super) fn hy4_engram_fp8_round_trip(rows: &mut [f32], row_dim: usize) {
    if row_dim == 0 || rows.is_empty() {
        return;
    }
    const FP8_E4M3_MAX: f32 = 448.0;
    for row in rows.chunks_mut(row_dim) {
        let amax = row.iter().fold(
            0.0f32,
            |m, &v| {
                if v.is_finite() { m.max(v.abs()) } else { m }
            },
        );
        let scale = amax.max(1.0e-12) / FP8_E4M3_MAX;
        if !scale.is_finite() || scale <= 0.0 {
            continue;
        }
        let inv = 1.0 / scale;
        for v in row.iter_mut() {
            let normalized = (*v * inv).clamp(-FP8_E4M3_MAX, FP8_E4M3_MAX);
            let encoded = dubu_kv::kv::gdn_checkpoint::fp8_e4m3_encode(normalized);
            *v = dubu_kv::kv::gdn_checkpoint::fp8_e4m3_decode(encoded) * scale;
        }
    }
}

#[cfg(test)]
mod cpu;
mod ffn;
mod forward;
mod loader;
mod mla;

#[cfg(test)]
pub use cpu::CpuHy4Engram;
#[cfg(test)]
pub use cpu::CpuHy4Ffn;
#[cfg(test)]
pub use cpu::CpuHy4FlashModel;
#[cfg(test)]
pub use cpu::CpuHy4Indexer;
#[cfg(test)]
pub use cpu::CpuHy4Layer;
#[cfg(test)]
pub use cpu::CpuHy4Mla;
#[cfg(test)]
pub use cpu::CpuHy4Mtp;
#[cfg(test)]
pub use cpu::Hy4TracedForward;
pub use forward::copy_hy4_hc_stream_to_mtp;
pub use forward::gpu_forward_hy4_flash_into_scratch;
pub use forward::gpu_forward_hy4_flash_into_scratch_npu;
pub use forward::gpu_forward_hy4_flash_into_scratch_with_prof;
pub use forward::gpu_forward_hy4_flash_mtp_token_gpu;
pub use forward::gpu_forward_hy4_flash_scoped;
pub use forward::gpu_forward_hy4_flash_scoped_npu;
pub use forward::gpu_forward_hy4_flash_verify_last_k;
pub use forward::gpu_forward_hy4_flash_verify_last_k_npu;
pub use forward::hy4_engram_hash;
pub use loader::load_hy4_flash_weights;
pub use loader::load_hy4_flash_weights_shard;
pub use loader::load_hy4_flash_weights_with_dist;

use ffn::gpu_forward_hy4_ffn;
use forward::hy4_all_reduce_block_out_and_rms_norm;
use forward::hy4_batched_head_proj;
use mla::gpu_forward_hy4_mla;
use mla::linear_can_q8_1;

#[derive(Debug, Clone, Default)]
pub struct Hy4FlashDecodeProfile {
    pub engram_ms: f64,
    pub hc_ms: f64,
    pub mla_proj_ms: f64,
    pub rope_kv_ms: f64,
    pub indexer_ms: f64,
    pub attn_ms: f64,
    pub attn_out_ms: f64,
    pub ffn_ms: f64,
    pub moe_router_ms: f64,
    pub moe_latent_ms: f64,
    pub moe_experts_ms: f64,
    pub moe_shared_ms: f64,
    pub comm_ms: f64,
    pub lm_head_ms: f64,
    pub total_ms: f64,
    pub launches: u64,
}

pub struct Hy4FlashEngramWeights {
    pub kv: WeightMatrix,
    pub kv_b: GpuBuffer,
    pub gate: GpuBuffer,
    pub lookup_norm: GpuBuffer,
    pub pre_gamma: GpuBuffer,
    pub hc_scale: GpuBuffer,
}

impl Hy4FlashEngramWeights {
    pub fn gpu_bytes(&self) -> u64 {
        self.kv.gpu_bytes()
            + self.kv_b.byte_len() as u64
            + self.gate.byte_len() as u64
            + self.lookup_norm.byte_len() as u64
            + self.pre_gamma.byte_len() as u64
            + self.hc_scale.byte_len() as u64
    }
}

pub struct Hy4FlashIndexerWeights {
    pub attn_k: WeightMatrix,
    pub k_norm: GpuBuffer,
    pub comp_val: WeightMatrix,
    pub comp_gate: WeightMatrix,
    pub comp_ape: GpuBuffer,
    pub comp_norm: GpuBuffer,
    pub attn_q_b: WeightMatrix,
    pub proj: WeightMatrix,
}

impl Hy4FlashIndexerWeights {
    pub fn gpu_bytes(&self) -> u64 {
        self.attn_k.gpu_bytes()
            + self.k_norm.byte_len() as u64
            + self.comp_val.gpu_bytes()
            + self.comp_gate.gpu_bytes()
            + self.comp_ape.byte_len() as u64
            + self.comp_norm.byte_len() as u64
            + self.attn_q_b.gpu_bytes()
            + self.proj.gpu_bytes()
    }
}

pub struct Hy4FlashMlaWeights {
    pub attn_norm: GpuBuffer,
    pub attn_sinks: GpuBuffer,
    pub wq_a: WeightMatrix,
    pub q_a_norm: GpuBuffer,
    pub wq_b: WeightMatrix,
    pub wkv_a_mqa: WeightMatrix,
    pub kv_a_norm: GpuBuffer,
    pub wk_b: WeightMatrix,
    pub wv_b: WeightMatrix,
    pub wo: WeightMatrix,
    pub wqkv_gate: WeightMatrix,
    pub post_norm: GpuBuffer,
    pub indexer: Option<Hy4FlashIndexerWeights>,
    pub local_nh: usize,
    pub is_swa: bool,
}

impl Hy4FlashMlaWeights {
    pub fn gpu_bytes(&self) -> u64 {
        self.attn_norm.byte_len() as u64
            + self.attn_sinks.byte_len() as u64
            + self.wq_a.gpu_bytes()
            + self.q_a_norm.byte_len() as u64
            + self.wq_b.gpu_bytes()
            + self.wkv_a_mqa.gpu_bytes()
            + self.kv_a_norm.byte_len() as u64
            + self.wk_b.gpu_bytes()
            + self.wv_b.gpu_bytes()
            + self.wo.gpu_bytes()
            + self.wqkv_gate.gpu_bytes()
            + self.post_norm.byte_len() as u64
            + self
                .indexer
                .as_ref()
                .map_or(0, Hy4FlashIndexerWeights::gpu_bytes)
    }
}

#[allow(clippy::large_enum_variant)]
pub enum Hy4FlashFfnWeights {
    Dense {
        gate: WeightMatrix,
        up: WeightMatrix,
        down: WeightMatrix,
    },
    LatentMoe {
        gate_inp: WeightMatrix,
        exp_probs_b: Option<GpuBuffer>,
        routed_down: Option<WeightMatrix>,
        routed_up: Option<WeightMatrix>,
        gate_exps: PackedMoeProj,
        up_exps: PackedMoeProj,
        down_exps: PackedMoeProj,
        shexp_gate: WeightMatrix,
        shexp_up: WeightMatrix,
        shexp_down: WeightMatrix,
    },
}

impl Hy4FlashFfnWeights {
    pub fn gpu_bytes(&self) -> u64 {
        match self {
            Self::Dense { gate, up, down } => gate.gpu_bytes() + up.gpu_bytes() + down.gpu_bytes(),
            Self::LatentMoe {
                gate_inp,
                exp_probs_b,
                routed_down,
                routed_up,
                gate_exps,
                up_exps,
                down_exps,
                shexp_gate,
                shexp_up,
                shexp_down,
            } => {
                gate_inp.gpu_bytes()
                    + exp_probs_b.as_ref().map_or(0, |b| b.byte_len() as u64)
                    + routed_down.as_ref().map_or(0, WeightMatrix::gpu_bytes)
                    + routed_up.as_ref().map_or(0, WeightMatrix::gpu_bytes)
                    + gate_exps.byte_size()
                    + up_exps.byte_size()
                    + down_exps.byte_size()
                    + shexp_gate.gpu_bytes()
                    + shexp_up.gpu_bytes()
                    + shexp_down.gpu_bytes()
            }
        }
    }

    pub fn active_gpu_bytes(&self, n_experts_used: usize) -> u64 {
        match self {
            Self::Dense { gate, up, down } => gate.gpu_bytes() + up.gpu_bytes() + down.gpu_bytes(),
            Self::LatentMoe {
                gate_inp,
                exp_probs_b,
                routed_down,
                routed_up,
                gate_exps,
                up_exps,
                down_exps,
                shexp_gate,
                shexp_up,
                shexp_down,
            } => {
                let scale_exps = |p: &PackedMoeProj| -> u64 {
                    let n_exp = p.n_experts().max(1) as u64;
                    let used = (n_experts_used as u64).min(n_exp);
                    (p.byte_size() * used) / n_exp
                };
                gate_inp.gpu_bytes()
                    + exp_probs_b.as_ref().map_or(0, |b| b.byte_len() as u64)
                    + routed_down.as_ref().map_or(0, WeightMatrix::gpu_bytes)
                    + routed_up.as_ref().map_or(0, WeightMatrix::gpu_bytes)
                    + scale_exps(gate_exps)
                    + scale_exps(up_exps)
                    + scale_exps(down_exps)
                    + shexp_gate.gpu_bytes()
                    + shexp_up.gpu_bytes()
                    + shexp_down.gpu_bytes()
            }
        }
    }
}

pub struct Hy4FlashLayerWeights {
    pub hc_attn_fn: WeightMatrix,
    pub hc_attn_base: GpuBuffer,
    pub hc_attn_scale: GpuBuffer,
    pub hc_ffn_fn: WeightMatrix,
    pub hc_ffn_base: GpuBuffer,
    pub hc_ffn_scale: GpuBuffer,
    pub engram: Option<Hy4FlashEngramWeights>,
    pub mla: Hy4FlashMlaWeights,
    pub ffn_norm: GpuBuffer,
    pub ffn: Hy4FlashFfnWeights,
    pub ffn_post_norm: GpuBuffer,
    pub swiglu_clamp: f32,
}

impl Hy4FlashLayerWeights {
    pub fn gpu_bytes(&self) -> u64 {
        self.hc_attn_fn.gpu_bytes()
            + self.hc_attn_base.byte_len() as u64
            + self.hc_attn_scale.byte_len() as u64
            + self.hc_ffn_fn.gpu_bytes()
            + self.hc_ffn_base.byte_len() as u64
            + self.hc_ffn_scale.byte_len() as u64
            + self
                .engram
                .as_ref()
                .map_or(0, Hy4FlashEngramWeights::gpu_bytes)
            + self.mla.gpu_bytes()
            + self.ffn_norm.byte_len() as u64
            + self.ffn.gpu_bytes()
            + self.ffn_post_norm.byte_len() as u64
    }

    pub fn active_gpu_bytes(&self, n_experts_used: usize) -> u64 {
        self.hc_attn_fn.gpu_bytes()
            + self.hc_attn_base.byte_len() as u64
            + self.hc_attn_scale.byte_len() as u64
            + self.hc_ffn_fn.gpu_bytes()
            + self.hc_ffn_base.byte_len() as u64
            + self.hc_ffn_scale.byte_len() as u64
            + self
                .engram
                .as_ref()
                .map_or(0, Hy4FlashEngramWeights::gpu_bytes)
            + self.mla.gpu_bytes()
            + self.ffn_norm.byte_len() as u64
            + self.ffn.active_gpu_bytes(n_experts_used)
            + self.ffn_post_norm.byte_len() as u64
    }
}

pub struct Hy4FlashMtpWeights {
    pub enorm: GpuBuffer,
    pub hnorm: GpuBuffer,
    pub eh_proj: WeightMatrix,
    pub shared_head_norm: GpuBuffer,
    pub mla: Hy4FlashMlaWeights,
    pub ffn_norm: GpuBuffer,
    pub ffn: Hy4FlashFfnWeights,
    pub ffn_post_norm: GpuBuffer,
    pub swiglu_clamp: f32,
}

impl Hy4FlashMtpWeights {
    pub fn gpu_bytes(&self) -> u64 {
        self.enorm.byte_len() as u64
            + self.hnorm.byte_len() as u64
            + self.eh_proj.gpu_bytes()
            + self.shared_head_norm.byte_len() as u64
            + self.mla.gpu_bytes()
            + self.ffn_norm.byte_len() as u64
            + self.ffn.gpu_bytes()
            + self.ffn_post_norm.byte_len() as u64
    }

    pub fn active_gpu_bytes(&self, n_experts_used: usize) -> u64 {
        self.enorm.byte_len() as u64
            + self.hnorm.byte_len() as u64
            + self.eh_proj.gpu_bytes()
            + self.shared_head_norm.byte_len() as u64
            + self.mla.gpu_bytes()
            + self.ffn_norm.byte_len() as u64
            + self.ffn.active_gpu_bytes(n_experts_used)
            + self.ffn_post_norm.byte_len() as u64
    }
}

pub struct Hy4FlashWeights {
    pub per_layer_tok_embd: Option<HostEmbeddingTable>,
    pub hc_head_fn: WeightMatrix,
    pub hc_head_base: GpuBuffer,
    pub hc_head_scale: GpuBuffer,
    pub layers: Vec<Hy4FlashLayerWeights>,
    pub mtp: Option<Hy4FlashMtpWeights>,
}

impl Hy4FlashWeights {
    pub fn gpu_bytes(&self) -> u64 {
        self.hc_head_fn.gpu_bytes()
            + self.hc_head_base.byte_len() as u64
            + self.hc_head_scale.byte_len() as u64
            + self
                .layers
                .iter()
                .map(Hy4FlashLayerWeights::gpu_bytes)
                .sum::<u64>()
            + self.mtp.as_ref().map_or(0, Hy4FlashMtpWeights::gpu_bytes)
    }

    pub fn active_gpu_bytes(&self, n_experts_used: usize) -> u64 {
        self.hc_head_fn.gpu_bytes()
            + self.hc_head_base.byte_len() as u64
            + self.hc_head_scale.byte_len() as u64
            + self
                .layers
                .iter()
                .map(|l| l.active_gpu_bytes(n_experts_used))
                .sum::<u64>()
    }

    pub fn host_resident_bytes(&self) -> u64 {
        self.per_layer_tok_embd
            .as_ref()
            .map_or(0, HostEmbeddingTable::resident_ram_bytes)
    }

    pub fn ssd_offload_bytes(&self) -> u64 {
        self.per_layer_tok_embd
            .as_ref()
            .map_or(0, HostEmbeddingTable::ssd_offload_bytes)
    }
}
