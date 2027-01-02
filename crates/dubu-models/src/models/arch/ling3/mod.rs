use super::PackedMoeProj;
use crate::models::scratch::WeightMatrix;
use dubu_kernels::kernels::GpuBuffer;

#[cfg(test)]
mod cpu;
mod csa;
mod ffn;
mod forward;
mod kda;
mod loader;

#[cfg(test)]
pub use cpu::CpuLing3Model;
pub use forward::gpu_forward_ling3_into_scratch_dist;
pub use forward::gpu_forward_ling3_into_scratch_dist_npu;
pub use forward::gpu_forward_ling3_scoped;
pub use forward::gpu_forward_ling3_scoped_npu;
pub use forward::gpu_forward_ling3_scoped_with_lora_npu;
pub use forward::gpu_forward_ling3_verify_last_k_into_scratch_dist;
pub use loader::load_ling3_weights_shard;
pub use loader::load_ling3_weights_with_dist;

pub struct Ling3KdaWeights {
    pub wq: WeightMatrix,
    pub wk: WeightMatrix,
    pub wv: WeightMatrix,
    pub wf: WeightMatrix,
    pub wg: WeightMatrix,
    pub wb: WeightMatrix,
    pub wo: WeightMatrix,
    pub q_conv1d: GpuBuffer, // [local_nh * d, conv_k]
    pub k_conv1d: GpuBuffer, // [local_nh * d, conv_k]
    pub v_conv1d: GpuBuffer, // [local_nh * d, conv_k]
    pub a_log: GpuBuffer,    // [local_nh]
    pub dt_bias: GpuBuffer,  // [local_nh * d]
    pub o_norm: GpuBuffer,   // [d]
    pub local_nh: usize,
    pub head_dim: usize,
    pub conv_k: usize,
}

impl Ling3KdaWeights {
    pub fn gpu_bytes(&self) -> u64 {
        self.wq.gpu_bytes()
            + self.wk.gpu_bytes()
            + self.wv.gpu_bytes()
            + self.wf.gpu_bytes()
            + self.wg.gpu_bytes()
            + self.wb.gpu_bytes()
            + self.wo.gpu_bytes()
            + (self.q_conv1d.byte_len()
                + self.k_conv1d.byte_len()
                + self.v_conv1d.byte_len()
                + self.a_log.byte_len()
                + self.dt_bias.byte_len()
                + self.o_norm.byte_len()) as u64
    }
}

pub struct Ling3CsaIndexerWeights {
    pub attn_q_b: WeightMatrix,     // [idx_nh * idx_dim, q_lora_rank]
    pub attn_k: WeightMatrix,       // [idx_dim, H]
    pub attn_k_gate: WeightMatrix,  // [idx_dim, H]
    pub attn_k_gate_ape: GpuBuffer, // [ratio * idx_dim]
    pub proj: WeightMatrix,         // [idx_nh, H]
    pub k_norm_w: GpuBuffer,        // [idx_dim]
    pub k_norm_b: GpuBuffer,        // [idx_dim]
}

impl Ling3CsaIndexerWeights {
    pub fn gpu_bytes(&self) -> u64 {
        self.attn_q_b.gpu_bytes()
            + self.attn_k.gpu_bytes()
            + self.attn_k_gate.gpu_bytes()
            + self.proj.gpu_bytes()
            + (self.attn_k_gate_ape.byte_len()
                + self.k_norm_w.byte_len()
                + self.k_norm_b.byte_len()) as u64
    }
}

pub struct Ling3CsaWeights {
    pub wq_a: WeightMatrix,
    pub q_a_norm: GpuBuffer,
    pub wq_b: WeightMatrix,
    pub wkv_a_mqa: WeightMatrix,
    pub kv_a_norm: GpuBuffer,
    pub wk_b: WeightMatrix,   // [local_nh * kv_lora, qk_nope]
    pub wv_b: WeightMatrix,   // [local_nh * v_dim, kv_lora]
    pub w_gate: WeightMatrix, // [local_nh, H] (head-wise sigmoid gate)
    pub wo: WeightMatrix,     // [H, local_nh * v_dim]
    pub indexer: Ling3CsaIndexerWeights,
    pub local_nh: usize,
}

impl Ling3CsaWeights {
    pub fn gpu_bytes(&self) -> u64 {
        self.wq_a.gpu_bytes()
            + self.q_a_norm.byte_len() as u64
            + self.wq_b.gpu_bytes()
            + self.wkv_a_mqa.gpu_bytes()
            + self.kv_a_norm.byte_len() as u64
            + self.wk_b.gpu_bytes()
            + self.wv_b.gpu_bytes()
            + self.w_gate.gpu_bytes()
            + self.wo.gpu_bytes()
            + self.indexer.gpu_bytes()
    }
}

#[allow(clippy::large_enum_variant)]
pub enum Ling3AttnWeights {
    Kda(Ling3KdaWeights),
    Csa(Ling3CsaWeights),
}

impl Ling3AttnWeights {
    pub fn gpu_bytes(&self) -> u64 {
        match self {
            Self::Kda(w) => w.gpu_bytes(),
            Self::Csa(w) => w.gpu_bytes(),
        }
    }
}

#[allow(clippy::large_enum_variant)]
pub enum Ling3FfnWeights {
    Dense {
        gate: WeightMatrix,
        up: WeightMatrix,
        down: WeightMatrix,
    },
    Moe {
        gate_inp: WeightMatrix,
        exp_bias: Option<GpuBuffer>,
        gate_exps: PackedMoeProj,
        up_exps: PackedMoeProj,
        down_exps: PackedMoeProj,
        shexp_gate: Option<WeightMatrix>,
        shexp_up: Option<WeightMatrix>,
        shexp_down: Option<WeightMatrix>,
    },
}

impl Ling3FfnWeights {
    pub fn gpu_bytes(&self) -> u64 {
        match self {
            Self::Dense { gate, up, down } => gate.gpu_bytes() + up.gpu_bytes() + down.gpu_bytes(),
            Self::Moe {
                gate_inp,
                exp_bias,
                gate_exps,
                up_exps,
                down_exps,
                shexp_gate,
                shexp_up,
                shexp_down,
            } => {
                gate_inp.gpu_bytes()
                    + exp_bias.as_ref().map_or(0, |b| b.byte_len() as u64)
                    + gate_exps.byte_size()
                    + up_exps.byte_size()
                    + down_exps.byte_size()
                    + shexp_gate.as_ref().map_or(0, WeightMatrix::gpu_bytes)
                    + shexp_up.as_ref().map_or(0, WeightMatrix::gpu_bytes)
                    + shexp_down.as_ref().map_or(0, WeightMatrix::gpu_bytes)
            }
        }
    }
}

pub struct Ling3LayerWeights {
    pub attn_norm: GpuBuffer,
    pub attn: Ling3AttnWeights,
    pub ffn_norm: GpuBuffer,
    pub ffn: Ling3FfnWeights,
    pub expert_swiglu_limit: f32,
    pub shared_swiglu_limit: f32,
}

impl Ling3LayerWeights {
    pub fn gpu_bytes(&self) -> u64 {
        self.attn_norm.byte_len() as u64
            + self.attn.gpu_bytes()
            + self.ffn_norm.byte_len() as u64
            + self.ffn.gpu_bytes()
    }
}

pub struct Ling3Weights {
    pub layers: Vec<Ling3LayerWeights>,
}

impl Ling3Weights {
    pub fn gpu_bytes(&self) -> u64 {
        self.layers.iter().map(Ling3LayerWeights::gpu_bytes).sum()
    }
}

/// Enable Q8_1 block-sum dp4a / grouped FWHT projections when `hidden_size >= 128`
/// (all production Ling-3 models; avoids TP=1 vs TP=2 straddling the `rows >= 64` Q8_0
/// activation-quantization threshold on tiny synthetic `h == 64` test fixtures).
#[inline]
pub(super) fn ling3_use_q8_blocksum(hidden_size: usize) -> bool {
    hidden_size >= 128
}

#[inline]
pub(super) fn ling3_linear_group(
    dev: &dubu_kernels::kernels::Device,
    scratch: &mut crate::models::scratch::ExecutionScratch,
    inp: &GpuBuffer,
    batch: usize,
    cols: usize,
    use_q8_blocksum: bool,
    proj: &[(&WeightMatrix, &GpuBuffer)],
) {
    if use_q8_blocksum {
        super::linear_normed_group(dev, scratch, inp, batch, cols, proj);
    } else {
        for &(mat, out) in proj {
            mat.linear(dev, inp, out, &scratch.partial_scratch, batch);
        }
    }
}

#[inline]
pub(super) fn ling3_linear(
    dev: &dubu_kernels::kernels::Device,
    scratch: &mut crate::models::scratch::ExecutionScratch,
    mat: &WeightMatrix,
    inp: &GpuBuffer,
    out: &GpuBuffer,
    batch: usize,
    use_q8_blocksum: bool,
) {
    if use_q8_blocksum {
        super::linear_blocksum(dev, scratch, mat, inp, out, batch);
    } else {
        mat.linear(dev, inp, out, &scratch.partial_scratch, batch);
    }
}
