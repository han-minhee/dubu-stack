use crate::arch::{FrontierFfnWeights, PackedMoeProj};
use crate::scratch::WeightMatrix;
use dubu_kernels::GpuBuffer;

mod cpu;
mod forward;
mod loader;

pub use cpu::CpuMiniMaxM3Layer;
pub use cpu::CpuMiniMaxM3Model;
pub use forward::gpu_forward_minimax_m3;
pub use forward::gpu_forward_minimax_m3_draft_into_scratch;
pub use forward::gpu_forward_minimax_m3_into_scratch;
pub use forward::gpu_forward_minimax_m3_into_scratch_npu;
pub use forward::gpu_forward_minimax_m3_scoped;
pub use forward::gpu_forward_minimax_m3_scoped_npu;
pub use forward::gpu_forward_minimax_m3_verify_last_k_into_scratch;
pub use forward::gpu_forward_minimax_m3_verify_last_k_into_scratch_npu;
pub use loader::load_minimax_m3_weights;
pub use loader::load_minimax_m3_weights_shard;

#[allow(unused_imports)]
pub(crate) use forward::all_reduce_mm_comm_inplace;
#[allow(unused_imports)]
use forward::exchange_mm_comm_peer_bf16;
#[allow(unused_imports)]
use forward::gpu_forward_minimax_m3_core;
#[allow(unused_imports)]
use forward::try_fused_q8_0_gate_up_swiglu_oai_b1;
#[allow(unused_imports)]
use loader::first_gguf_key;
#[allow(unused_imports)]
use loader::first_shard_key;
#[allow(unused_imports)]
use loader::gguf_indexer_names;
#[allow(unused_imports)]
pub(crate) use loader::load_gguf_matrix_sharded;

/// Operator-level GPU + RDMA execution profile for MiniMax M3.1-Flash (`--profile`).
#[derive(Debug, Clone, Default)]
pub struct MiniMaxM3DecodeProfile {
    pub embed_ms: f64,
    pub attn_norm_qkv_ms: f64,
    pub rope_kv_write_ms: f64,
    pub indexer_ms: f64,
    pub attn_ms: f64,
    pub o_proj_ms: f64,
    pub comm_attn_ms: f64,
    pub ffn_norm_ms: f64,
    pub shared_ffn_ms: f64,
    pub moe_router_ms: f64,
    pub moe_experts_ms: f64,
    pub comm_ffn_ms: f64,
    pub lm_head_ms: f64,
    pub total_ms: f64,
    pub comm_bytes: u64,
    pub kernel_launches: u64,
}

#[allow(clippy::large_enum_variant)]
pub enum MiniMaxM3FfnWeights {
    Dense {
        gate: WeightMatrix,
        up: WeightMatrix,
        down: WeightMatrix,
    },
    PackedMoe {
        router: WeightMatrix,
        exp_probs_b: Option<GpuBuffer>,
        gate_exps: PackedMoeProj,
        up_exps: PackedMoeProj,
        down_exps: PackedMoeProj,
        shared_gate: Option<WeightMatrix>,
        shared_up: Option<WeightMatrix>,
        shared_down: Option<WeightMatrix>,
    },
    Legacy(FrontierFfnWeights),
}

impl MiniMaxM3FfnWeights {
    pub fn gpu_bytes(&self, n_experts_used: usize) -> u64 {
        match self {
            Self::Dense { gate, up, down } => gate.gpu_bytes() + up.gpu_bytes() + down.gpu_bytes(),
            Self::PackedMoe {
                router,
                gate_exps,
                up_exps,
                down_exps,
                shared_gate,
                shared_up,
                shared_down,
                ..
            } => {
                let mut total = router.gpu_bytes()
                    + gate_exps.active_gpu_bytes(n_experts_used)
                    + up_exps.active_gpu_bytes(n_experts_used)
                    + down_exps.active_gpu_bytes(n_experts_used);
                for m in [shared_gate, shared_up, shared_down].into_iter().flatten() {
                    total += m.gpu_bytes();
                }
                total
            }
            Self::Legacy(f) => f.gpu_bytes(n_experts_used),
        }
    }

    fn expects_fwht_input(&self) -> bool {
        match self {
            Self::Dense { gate, up, .. } => gate.expects_fwht_input() || up.expects_fwht_input(),
            Self::PackedMoe {
                gate_exps,
                up_exps,
                shared_gate,
                shared_up,
                ..
            } => {
                gate_exps.expects_fwht_input()
                    || up_exps.expects_fwht_input()
                    || shared_gate.as_ref().is_some_and(|m| m.expects_fwht_input())
                    || shared_up.as_ref().is_some_and(|m| m.expects_fwht_input())
            }
            Self::Legacy(_) => false,
        }
    }
}

pub struct MiniMaxM3LayerWeights {
    pub global_layer_idx: usize,
    pub attn_norm: GpuBuffer,
    pub wq: WeightMatrix,
    pub wk: WeightMatrix,
    pub wv: WeightMatrix,
    pub wo: WeightMatrix,
    pub q_norm: GpuBuffer,
    pub k_norm: GpuBuffer,
    pub index_q_proj: Option<WeightMatrix>,
    pub index_k_proj: Option<WeightMatrix>,
    pub index_q_norm: Option<GpuBuffer>,
    pub index_k_norm: Option<GpuBuffer>,
    pub is_msa: bool,
    pub ffn_norm: GpuBuffer,
    pub ffn: MiniMaxM3FfnWeights,
}

pub struct MiniMaxM3Weights {
    pub layers: Vec<MiniMaxM3LayerWeights>,
}

impl MiniMaxM3Weights {
    /// True when weights contain `UProg24` projections or routed MoE layers that support zero-VRAM self-drafting.
    pub fn supports_self_draft(&self) -> bool {
        self.layers.iter().any(|l| {
            matches!(l.ffn, MiniMaxM3FfnWeights::PackedMoe { .. })
                || matches!(l.wq, WeightMatrix::UProg24 { .. })
                || matches!(l.wo, WeightMatrix::UProg24 { .. })
        })
    }

    pub fn gpu_bytes(&self, n_experts_used: usize) -> u64 {
        let mut total = 0u64;
        for l in &self.layers {
            total += l.wq.gpu_bytes()
                + l.wk.gpu_bytes()
                + l.wv.gpu_bytes()
                + l.wo.gpu_bytes()
                + l.ffn.gpu_bytes(n_experts_used);
            if let Some(m) = &l.index_q_proj {
                total += m.gpu_bytes();
            }
            if let Some(m) = &l.index_k_proj {
                total += m.gpu_bytes();
            }
        }
        total
    }
}
