use super::{
    PackedMoeProj, add_inplace, copy_slice, cpu_dequant_slice, cpu_load_3d_slices, cpu_load_matrix,
    cpu_matmul, cpu_rms_norm, cpu_rms_norm_no_weight, cpu_rope_ex, cpu_sigmoid,
    extract_strided_cols, load_3d_matrix_slices, load_matrix, load_packed_moe_proj, load_vec,
    scatter_strided_cols, upload_q8_0_soa_moe,
};
use crate::scratch::WeightMatrix;
use cubecl::prelude::*;
use dubu_kernels::{GpuBuffer, UmaDevice};
use std::f32::consts::PI;

mod cpu;
mod ffn;
mod forward;
mod loader;

pub use cpu::Ernie55CpuAttn;
pub use cpu::Ernie55CpuFfn;
pub use cpu::Ernie55CpuKvCache;
pub use cpu::Ernie55CpuLayer;
pub use cpu::Ernie55CpuMhc;
pub use cpu::Ernie55CpuWeights;
pub use cpu::HcaRawCache;
pub use cpu::cpu_forward_ernie55;
pub use cpu::cpu_load_ernie55_weights;
pub use forward::gpu_forward_ernie55;
pub use loader::load_ernie55_weights_dist;
pub use loader::load_ernie55_weights_shard;

pub(crate) use forward::gpu_forward_ernie55_into_scratch_dist_npu;
pub(crate) use forward::gpu_forward_ernie55_scoped_npu;

#[allow(unused_imports)]
use cpu::cpu_load_3d_exps;
#[allow(unused_imports)]
use cpu::cpu_load_3d_shape;
#[allow(unused_imports)]
use cpu::cpu_load_mat_shape;
#[allow(unused_imports)]
use cpu::cpu_mhc_split_ernie;
#[allow(unused_imports)]
use cpu::cpu_mm;
#[allow(unused_imports)]
use cpu::cpu_rms_norm_no_weight_add_eps;
#[allow(unused_imports)]
use cpu::cpu_situ_act;
#[allow(unused_imports)]
use ffn::ernie55_allreduce_f32_inplace;
#[allow(unused_imports)]
use ffn::ernie55_apply_vha_dist;
#[allow(unused_imports)]
use ffn::ernie55_packed_moe_situ;
#[allow(unused_imports)]
use ffn::f32_as_bytes;
#[allow(unused_imports)]
use forward::gpu_forward_ernie55_core;
#[allow(unused_imports)]
use loader::load_ernie55_mhc;
#[allow(unused_imports)]
use loader::load_ernie55_mhc_shard;
#[allow(unused_imports)]
use loader::load_gguf_matrix_sharded;
#[allow(unused_imports)]
use loader::load_gguf_sharded_moe;

const MAX_ERNIE_EXPERTS: usize = 1024;

const MAX_ERNIE_TOP_K: usize = 32;

pub struct Ernie55MhcWeights {
    pub fn_w: WeightMatrix, // [(2 + hc) * hc, hc * H] (F32/Q8_0, replicated)
    pub base: GpuBuffer,    // [(2 + hc) * hc]
    pub scale: GpuBuffer,   // [3]
}

#[allow(clippy::large_enum_variant)]
pub enum Ernie55AttnWeights {
    Hca {
        wkv: WeightMatrix,        // [hca_head_dim, H] (replicated)
        attn_kv_norm: GpuBuffer,  // [hca_head_dim]
        wo_a: Vec<WeightMatrix>,  // local_o_groups * [o_lora_rank, heads_per_group * hca_head_dim]
        wo_b: WeightMatrix,       // [H, local_o_groups * o_lora_rank] (row-parallel)
        comp_wkv: WeightMatrix,   // [hca_head_dim, H] (replicated)
        comp_wgate: WeightMatrix, // [hca_head_dim, H] (replicated)
        comp_ape: GpuBuffer,      // [ratio * hca_head_dim]
        comp_norm: GpuBuffer,     // [hca_head_dim]
        ratio: usize,
    },
    Mla {
        wkv_a_mqa: WeightMatrix,        // [kv_lora_rank + rot_dim, H] (replicated)
        attn_kv_a_norm: GpuBuffer,      // [kv_lora_rank]
        wk_b: Vec<WeightMatrix>,        // local_heads * [kv_lora_rank, qk_nope]
        wv_b: Vec<WeightMatrix>,        // local_heads * [v_mla, kv_lora_rank]
        wo: WeightMatrix,               // [H, local_heads * v_mla] (row-parallel)
        indexer_attn_k: WeightMatrix,   // [idx_dim, H] (replicated)
        indexer_k_norm: GpuBuffer,      // [idx_dim]
        indexer_k_norm_b: GpuBuffer,    // [idx_dim]
        indexer_attn_q_b: WeightMatrix, // [idx_n_heads * idx_dim, q_lora_rank] (replicated)
        indexer_proj: WeightMatrix,     // [idx_n_heads, H] (replicated)
    },
}

#[allow(clippy::large_enum_variant)]
pub enum Ernie55FfnWeights {
    Dense {
        gate: WeightMatrix, // [local_inter, H] (col-parallel)
        up: WeightMatrix,   // [local_inter, H] (col-parallel)
        down: WeightMatrix, // [H, local_inter] (row-parallel)
    },
    LatentMoe {
        gate_inp: WeightMatrix,    // [2 * n_experts, H] (replicated)
        exp_probs_b: GpuBuffer,    // [n_experts] (F32)
        exp_scale: GpuBuffer,      // [n_experts] (F32)
        routed_down: WeightMatrix, // [latent_size, H] (replicated)
        routed_norm: GpuBuffer,    // [latent_size]
        routed_up: WeightMatrix,   // [H, latent_size] (replicated)
        gate_exps: PackedMoeProj,  // [n_experts, local_moe_inter, latent_size]
        up_exps: PackedMoeProj,    // [n_experts, local_moe_inter, latent_size]
        down_exps: PackedMoeProj,  // [n_experts, latent_size, local_moe_inter]
        shexp_gate: WeightMatrix,  // [sh_inter, H] (replicated)
        shexp_up: WeightMatrix,    // [sh_inter, H] (replicated)
        shexp_down: WeightMatrix,  // [H, sh_inter] (replicated)
    },
}

pub struct Ernie55LayerWeights {
    pub global_layer_idx: usize,
    pub attn_norm: GpuBuffer,
    pub attn_sinks: GpuBuffer,    // [local_heads]
    pub attn_vha: GpuBuffer,      // [n_heads, local_heads] (F32 column slice)
    pub wq_a: WeightMatrix,       // [q_lora_rank, H] (replicated)
    pub attn_q_a_norm: GpuBuffer, // [q_lora_rank]
    pub wq_b: WeightMatrix,       // [local_heads * qk_head, q_lora_rank] (col-parallel)
    pub wqkv_gate: WeightMatrix,  // [local_gate_rows, q_lora_rank] (col-parallel)
    pub attn: Ernie55AttnWeights,
    pub attn_mhc: Ernie55MhcWeights,
    pub ffn_norm: GpuBuffer,
    pub ffn_mhc: Ernie55MhcWeights,
    pub ffn: Ernie55FfnWeights,
}

pub struct Ernie55Weights {
    pub hc_head_fn: WeightMatrix, // [hc, hc * H]
    pub hc_head_base: GpuBuffer,  // [hc]
    pub hc_head_scale: GpuBuffer, // [1]
    pub yarn_freqs: Option<GpuBuffer>,
    pub layers: Vec<Ernie55LayerWeights>,
}

impl Ernie55LayerWeights {
    pub fn gpu_bytes(&self, n_experts_used: usize) -> u64 {
        let mut total = self.wq_a.gpu_bytes()
            + self.wq_b.gpu_bytes()
            + self.wqkv_gate.gpu_bytes()
            + self.attn_mhc.fn_w.gpu_bytes()
            + self.ffn_mhc.fn_w.gpu_bytes()
            + self.attn_vha.byte_len() as u64;
        match &self.attn {
            Ernie55AttnWeights::Hca {
                wkv,
                wo_a,
                wo_b,
                comp_wkv,
                comp_wgate,
                ..
            } => {
                total += wkv.gpu_bytes()
                    + wo_b.gpu_bytes()
                    + comp_wkv.gpu_bytes()
                    + comp_wgate.gpu_bytes()
                    + wo_a.iter().map(WeightMatrix::gpu_bytes).sum::<u64>();
            }
            Ernie55AttnWeights::Mla {
                wkv_a_mqa,
                wk_b,
                wv_b,
                wo,
                indexer_attn_k,
                indexer_attn_q_b,
                indexer_proj,
                ..
            } => {
                total += wkv_a_mqa.gpu_bytes()
                    + wo.gpu_bytes()
                    + indexer_attn_k.gpu_bytes()
                    + indexer_attn_q_b.gpu_bytes()
                    + indexer_proj.gpu_bytes()
                    + wk_b.iter().map(WeightMatrix::gpu_bytes).sum::<u64>()
                    + wv_b.iter().map(WeightMatrix::gpu_bytes).sum::<u64>();
            }
        }
        match &self.ffn {
            Ernie55FfnWeights::Dense { gate, up, down } => {
                total += gate.gpu_bytes() + up.gpu_bytes() + down.gpu_bytes();
            }
            Ernie55FfnWeights::LatentMoe {
                gate_inp,
                routed_down,
                routed_up,
                gate_exps,
                up_exps,
                down_exps,
                shexp_gate,
                shexp_up,
                shexp_down,
                ..
            } => {
                total += gate_inp.gpu_bytes()
                    + routed_down.gpu_bytes()
                    + routed_up.gpu_bytes()
                    + shexp_gate.gpu_bytes()
                    + shexp_up.gpu_bytes()
                    + shexp_down.gpu_bytes()
                    + packed_moe_active_bytes(gate_exps, n_experts_used)
                    + packed_moe_active_bytes(up_exps, n_experts_used)
                    + packed_moe_active_bytes(down_exps, n_experts_used);
            }
        }
        total
    }
}

impl Ernie55Weights {
    pub fn gpu_bytes(&self, n_experts_used: usize) -> u64 {
        self.hc_head_fn.gpu_bytes()
            + self
                .layers
                .iter()
                .map(|l| l.gpu_bytes(n_experts_used))
                .sum::<u64>()
    }
}

fn packed_moe_active_bytes(p: &PackedMoeProj, n_experts_used: usize) -> u64 {
    let n_exp = p.n_experts().max(1);
    (p.byte_size() / n_exp as u64) * n_experts_used.min(n_exp) as u64
}

/// Build YaRN `custom_freqs` matching `ggml_rope_ext` with `dsv4_rope_attn_factor` (`mscale == 1.0`).
/// Returns `None` when `factor <= 1.0` (standard geometric RoPE).
pub fn ernie55_yarn_freqs(
    rot_dim: usize,
    theta: f32,
    factor: f32,
    orig_ctx: usize,
    beta_fast: f32,
    beta_slow: f32,
) -> Option<Vec<f32>> {
    if factor <= 1.0 || rot_dim < 2 || orig_ctx == 0 {
        return None;
    }
    let half = rot_dim / 2;
    let freq_scale = 1.0f32 / factor;
    let ln_theta = theta.ln();
    let corr_dim = |beta: f32| -> f32 {
        (rot_dim as f32) * ((orig_ctx as f32) / (beta * 2.0 * PI)).ln() / (2.0 * ln_theta)
    };
    let low = corr_dim(beta_fast).floor().max(0.0);
    let high = corr_dim(beta_slow).ceil().min((half as f32) - 1.0);
    let span = (high - low).max(0.001);
    let mut freqs = Vec::with_capacity(half);
    for i in 0..half {
        let ramp = (((i as f32) - low) / span).clamp(0.0, 1.0);
        let eff_scale = freq_scale * ramp + (1.0 - ramp);
        freqs.push(1.0 / eff_scale);
    }
    Some(freqs)
}

#[cube(launch_unchecked)]
#[allow(clippy::too_many_arguments)]
fn ernie55_dual_router_topk_kernel(
    raw_logits: &[f32],
    exp_probs_b: &[f32],
    exp_scale: &[f32],
    top_idx_out: &mut [u32],
    top_w_out: &mut [f32],
    n_experts: u32,
    k_used: u32,
) {
    let t = CUBE_POS_X as usize;
    let tid = UNIT_POS_X as usize;
    let cdim = CUBE_DIM_X as usize;
    let ne = n_experts as usize;
    let k = k_used as usize;
    let row_base = t * 2usize * ne;

    let mut sh_probs = Shared::<[f32]>::new_slice(MAX_ERNIE_EXPERTS);
    let mut e = tid;
    while e < ne {
        let r0 = raw_logits[row_base + e];
        let r1 = raw_logits[row_base + ne + e];
        let p0 = 1.0f32 / (1.0f32 + f32::exp(-r0));
        let p1 = 1.0f32 / (1.0f32 + f32::exp(-r1));
        sh_probs[e] = p0 + p1;
        e += cdim;
    }
    sync_cube();

    if tid == 0usize {
        let mut sel_idx = Array::<u32>::new(MAX_ERNIE_TOP_K);
        let mut sel_p = Array::<f32>::new(MAX_ERNIE_TOP_K);
        let mut w_sum = 0.0f32;
        for s in 0..k {
            let mut best_e = 0usize;
            let mut best_score = f32::new(-1.0e30_f32);
            for cand in 0..ne {
                let mut used = false;
                for prev in 0..s {
                    if (sel_idx[prev] as usize) == cand {
                        used = true;
                    }
                }
                if !used {
                    let score = sh_probs[cand] + exp_probs_b[cand];
                    if score > best_score {
                        best_score = score;
                        best_e = cand;
                    }
                }
            }
            let p = sh_probs[best_e];
            sel_idx[s] = best_e as u32;
            sel_p[s] = p;
            w_sum += p;
        }
        let denom = f32::max(w_sum, 1.0e-20_f32);
        let out_base = t * k;
        for s in 0..k {
            let idx_u = sel_idx[s];
            top_idx_out[out_base + s] = idx_u;
            top_w_out[out_base + s] = (sel_p[s] / denom) * exp_scale[idx_u as usize];
        }
    }
}

fn ernie55_dual_router_topk(
    dev: &UmaDevice,
    raw_logits: &GpuBuffer,
    exp_probs_b: &GpuBuffer,
    exp_scale: &GpuBuffer,
    top_idx_out: &GpuBuffer,
    top_w_out: &GpuBuffer,
    batch: usize,
    n_experts: usize,
    k_used: usize,
) {
    assert!(
        n_experts <= MAX_ERNIE_EXPERTS && k_used <= MAX_ERNIE_TOP_K,
        "ernie55_dual_router_topk limit exceeded (E={n_experts}, k={k_used})"
    );
    let cube_dim = (n_experts as u32).min(256).max(dev.profile.plane_dim);
    unsafe {
        ernie55_dual_router_topk_kernel::launch_unchecked(
            &dev.client,
            CubeCount::Static(batch as u32, 1, 1),
            CubeDim::new_1d(cube_dim),
            raw_logits.as_arg(),
            exp_probs_b.as_arg(),
            exp_scale.as_arg(),
            top_idx_out.as_arg(),
            top_w_out.as_arg(),
            n_experts as u32,
            k_used as u32,
        );
    }
    dev.record_launch();
}

#[cube(launch_unchecked)]
fn ernie55_hc_head_collapse_kernel(
    streams: &[f32],
    raw_mix: &[f32],
    hc_scale: &[f32],
    hc_base: &[f32],
    out: &mut [f32],
    hc: u32,
    hidden: u32,
    eps: f32,
) {
    let b = CUBE_POS_X as usize;
    let tid = UNIT_POS_X as usize;
    let cdim = CUBE_DIM_X as usize;
    let h = hidden as usize;
    let hc_u = hc as usize;

    let mut sh_w = Shared::<[f32]>::new_slice(16usize);
    if tid < hc_u {
        let z = raw_mix[b * hc_u + tid] * hc_scale[0] + hc_base[tid];
        sh_w[tid] = 1.0f32 / (1.0f32 + f32::exp(-z)) + eps;
    }
    sync_cube();

    let mut d = tid;
    while d < h {
        let mut acc = 0.0f32;
        for s in 0..hc_u {
            acc += sh_w[s] * streams[(b * hc_u + s) * h + d];
        }
        out[b * h + d] = acc;
        d += cdim;
    }
}

fn ernie55_hc_head_collapse(
    dev: &UmaDevice,
    streams: &GpuBuffer,
    raw_mix: &GpuBuffer,
    hc_scale: &GpuBuffer,
    hc_base: &GpuBuffer,
    out: &GpuBuffer,
    batch: usize,
    hc: usize,
    hidden: usize,
    eps: f32,
) {
    assert!(hc <= 16);
    let cube_dim = 256u32.max(dev.profile.plane_dim);
    unsafe {
        ernie55_hc_head_collapse_kernel::launch_unchecked(
            &dev.client,
            CubeCount::Static(batch as u32, 1, 1),
            CubeDim::new_1d(cube_dim),
            streams.as_arg(),
            raw_mix.as_arg(),
            hc_scale.as_arg(),
            hc_base.as_arg(),
            out.as_arg(),
            hc as u32,
            hidden as u32,
            eps,
        );
    }
    dev.record_launch();
}
