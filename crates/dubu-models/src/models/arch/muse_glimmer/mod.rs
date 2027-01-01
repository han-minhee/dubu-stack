use crate::models::scratch::WeightMatrix;
use dubu_kernels::kernels::GpuBuffer;

#[cfg(test)]
mod cpu;
mod forward;
mod loader;

#[cfg(test)]
pub use cpu::cpu_forward_muse_glimmer;
pub use forward::gpu_forward_muse_glimmer_into_scratch_dist;
pub use forward::gpu_forward_muse_glimmer_into_scratch_with_lora_dist;
pub use forward::gpu_forward_muse_glimmer_into_scratch_with_lora_dist_npu;
pub use forward::gpu_forward_muse_glimmer_scoped;
pub use forward::gpu_forward_muse_glimmer_scoped_with_lora;
pub use forward::gpu_forward_muse_glimmer_scoped_with_lora_npu;
pub use forward::gpu_forward_muse_glimmer_verify_last_k_into_scratch_dist;
pub use loader::load_muse_glimmer_weights_dist;
pub use loader::load_muse_glimmer_weights_shard;

pub struct MuseGlimmerLayerWeights {
    pub is_swa: bool,
    pub n_kv_heads: usize,
    pub head_dim: usize,
    pub attn_norm: GpuBuffer,
    pub wq: WeightMatrix,
    pub wk: WeightMatrix,
    pub wv: WeightMatrix,
    pub wgate: WeightMatrix,
    pub wo: WeightMatrix,
    pub attn_q_norm: GpuBuffer,
    pub attn_k_norm: GpuBuffer,
    pub attn_post_norm: GpuBuffer,
    pub ffn_norm: GpuBuffer,
    pub ffn_gate: WeightMatrix,
    pub ffn_up: WeightMatrix,
    pub ffn_down: WeightMatrix,
    pub ffn_post_norm: GpuBuffer,
}

impl MuseGlimmerLayerWeights {
    pub fn gpu_bytes(&self) -> u64 {
        self.wq.gpu_bytes()
            + self.wk.gpu_bytes()
            + self.wv.gpu_bytes()
            + self.wgate.gpu_bytes()
            + self.wo.gpu_bytes()
            + self.ffn_gate.gpu_bytes()
            + self.ffn_up.gpu_bytes()
            + self.ffn_down.gpu_bytes()
    }
}

pub struct MuseGlimmerWeights {
    pub layers: Vec<MuseGlimmerLayerWeights>,
    pub layer_offset: usize,
}

impl MuseGlimmerWeights {
    pub fn gpu_bytes(&self) -> u64 {
        self.layers
            .iter()
            .map(MuseGlimmerLayerWeights::gpu_bytes)
            .sum()
    }

    pub fn active_decode_bytes(&self) -> u64 {
        self.gpu_bytes()
    }
}
