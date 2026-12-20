use crate::arch::{FrontierFfnWeights, PackedMoeProj};
use crate::scratch::WeightMatrix;
use dubu_kernels::GpuBuffer;

mod cpu;
mod forward;
mod loader;
mod visit;

pub use cpu::CpuInkling2Layer;
pub use cpu::CpuInkling2LoopCtrl;
pub use cpu::CpuInkling2Model;
pub use forward::gpu_forward_inkling2;
pub use loader::load_inkling2_weights;
pub use loader::load_inkling2_weights_dist;
pub use loader::load_inkling2_weights_shard;

pub(crate) use forward::gpu_forward_inkling2_into_scratch_dist_npu;
pub(crate) use forward::gpu_forward_inkling2_scoped_npu;
pub(crate) use forward::gpu_forward_inkling2_verify_last_k_into_scratch;
pub(crate) use forward::gpu_forward_inkling2_verify_last_k_into_scratch_npu;

#[allow(unused_imports)]
use forward::gpu_forward_inkling2_core;
#[allow(unused_imports)]
use loader::load_inkling2_sharded_moe;
#[allow(unused_imports)]
use loader::quantize_f32_rows_to_q8_0;
#[allow(unused_imports)]
use loader::token_norm_name;
#[allow(unused_imports)]
use visit::DepthBank;
#[allow(unused_imports)]
use visit::gpu_forward_inkling2_packed_moe;
#[allow(unused_imports)]
use visit::gpu_inkling2_visit;
#[allow(unused_imports)]
use visit::gpu_loop_control_into;

#[allow(clippy::large_enum_variant)]
pub enum Inkling2FfnWeights {
    Frontier(FrontierFfnWeights),
    PackedMoe {
        router: WeightMatrix,
        bias: Option<GpuBuffer>,
        gate: PackedMoeProj,
        up: PackedMoeProj,
        down: PackedMoeProj,
        d_ff: usize,
    },
}

impl Inkling2FfnWeights {
    pub fn gpu_bytes(&self, n_experts_used: usize) -> u64 {
        match self {
            Self::Frontier(f) => f.gpu_bytes(n_experts_used),
            Self::PackedMoe {
                router,
                bias,
                gate,
                up,
                down,
                ..
            } => {
                router.gpu_bytes()
                    + bias.as_ref().map_or(0, GpuBuffer::byte_len) as u64
                    + gate.active_gpu_bytes(n_experts_used)
                    + up.active_gpu_bytes(n_experts_used)
                    + down.active_gpu_bytes(n_experts_used)
            }
        }
    }
}

pub struct Inkling2LoopCtrl {
    pub msg_query: GpuBuffer, // [4, hidden_size]
    pub ctrl_down: [WeightMatrix; 4],
    pub ctrl_gain: [WeightMatrix; 4],
    pub ctrl_forget: [WeightMatrix; 4],
}

impl Inkling2LoopCtrl {
    pub fn gpu_bytes(&self) -> u64 {
        let mut total = self.msg_query.byte_len() as u64;
        for k in 0..4 {
            total += self.ctrl_down[k].gpu_bytes()
                + self.ctrl_gain[k].gpu_bytes()
                + self.ctrl_forget[k].gpu_bytes();
        }
        total
    }
}

pub struct Inkling2LayerWeights {
    pub global_layer_idx: usize,
    pub is_swa: bool,
    pub wq: WeightMatrix,
    pub wk: WeightMatrix,
    pub wv: WeightMatrix,
    pub wo: WeightMatrix,
    pub wqkv_gate: WeightMatrix,
    pub attn_q_clip: Option<GpuBuffer>,
    pub attn_sink_proj: WeightMatrix,
    pub attn_rel: WeightMatrix,
    pub attn_rel_bias: GpuBuffer,
    pub attn_rel_clip: Option<GpuBuffer>,
    pub attn_k_conv: GpuBuffer,
    pub attn_v_conv: GpuBuffer,
    pub attn_post_conv: GpuBuffer,
    pub ffn_post_conv: GpuBuffer,
    pub attn_norm: Option<GpuBuffer>,
    pub attn_q_inp_norm: Option<GpuBuffer>,
    pub attn_k_inp_norm: Option<GpuBuffer>,
    pub attn_v_inp_norm: Option<GpuBuffer>,
    pub attn_k_conv_proj: Option<WeightMatrix>,
    pub attn_v_conv_proj: Option<WeightMatrix>,
    pub attn_res_query: Option<GpuBuffer>, // [1 or 3, hidden]
    pub ffn_res_query: GpuBuffer,          // [hidden]
    pub ffn_norm: GpuBuffer,
    pub ffn: Inkling2FfnWeights,
}

impl Inkling2LayerWeights {
    pub fn gpu_bytes(&self, n_experts_used: usize) -> u64 {
        let mut total = self.wq.gpu_bytes()
            + self.wk.gpu_bytes()
            + self.wv.gpu_bytes()
            + self.wo.gpu_bytes()
            + self.wqkv_gate.gpu_bytes()
            + self.attn_sink_proj.gpu_bytes()
            + self.attn_rel.gpu_bytes()
            + self.ffn.gpu_bytes(n_experts_used);
        if let Some(m) = &self.attn_k_conv_proj {
            total += m.gpu_bytes();
        }
        if let Some(m) = &self.attn_v_conv_proj {
            total += m.gpu_bytes();
        }
        total
    }
}

pub struct Inkling2Weights {
    pub tok_norm: Option<GpuBuffer>,
    pub layers: Vec<Inkling2LayerWeights>,
    pub loop_ctrls: Vec<Inkling2LoopCtrl>,
    pub output_res_query: Option<GpuBuffer>,
}

impl Inkling2Weights {
    pub fn gpu_bytes(
        &self,
        n_experts_used: usize,
        n_passes: usize,
        core_start: usize,
        core_end: usize,
    ) -> u64 {
        let is_loop = n_passes > 1 && core_end > core_start && core_end <= self.layers.len();
        let mut total = self.tok_norm.as_ref().map_or(0, GpuBuffer::byte_len) as u64;
        for (l_idx, l) in self.layers.iter().enumerate() {
            let passes = if is_loop && l_idx >= core_start && l_idx < core_end {
                n_passes as u64
            } else {
                1
            };
            total += l.gpu_bytes(n_experts_used) * passes;
        }
        if is_loop {
            let ctrl_passes = (n_passes - 1) as u64;
            for c in &self.loop_ctrls {
                total += c.gpu_bytes() * ctrl_passes;
            }
        }
        total
    }
}
