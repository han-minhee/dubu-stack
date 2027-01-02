use crate::kernels::activation::tanh_safe;
use crate::kernels::backend::{Device, GpuBuffer};
use cubecl::prelude::*;

mod blocksum;
mod ggml_raw;
mod ggml_raw_dp4a;
mod ggml_raw_wmma;
pub mod persistent_decode;
mod q8_0_direct;
mod q8_0_grouped;
mod q8_0_wmma;
mod router;
mod rowquad;
mod rq_wmma;
pub mod supertile;
mod supertile_hip;
mod uprog24_dp4a;
mod uprog24_vec;
mod uprog24_wmma;

pub use blocksum::moe_forward_u2_i8_q8_1_blocksum;
pub use blocksum::moe_forward_u3_sliced_q8_1_blocksum;
pub use blocksum::moe_forward_uprog24_q8_1_blocksum;
pub use blocksum::moe_forward_uprog24_q8_1_blocksum_indexed;
pub use blocksum::moe_stage1_u2_i8_dp4a_q8_1_blocksum;
pub use blocksum::moe_stage1_u3_sliced_dp4a_q8_1_blocksum;
pub use blocksum::moe_stage1_uprog24_q8_1_blocksum_f32_rot;
pub use blocksum::moe_stage2_u2_i8_q8_1_blocksum;
pub use blocksum::moe_stage2_u3_sliced_q8_1_blocksum;
pub use blocksum::moe_stage2_uprog24_q8_1_blocksum;
pub use ggml_raw::inkling_gate_up;
pub use ggml_raw::moe_forward_ggml_raw_grouped_clamped;
pub use ggml_raw::moe_forward_ggml_raw_ungated_relu_sqr_grouped;
pub use ggml_raw::moe_stage1_ggml_raw;
pub use ggml_raw::moe_stage1_ggml_raw_clamped;
pub use ggml_raw::moe_stage1_ggml_raw_ungated_relu_sqr;
pub use ggml_raw::moe_stage2_ggml_raw;
pub use ggml_raw::moe_stage2_ggml_raw_with_scratch;
pub use ggml_raw_dp4a::moe_ggml_raw_dp4a_eligible;
pub use ggml_raw_dp4a::moe_stage1_ggml_raw_dp4a;
pub use ggml_raw_dp4a::moe_stage2_ggml_raw_dp4a;
pub use ggml_raw_dp4a::quantize_f32_to_q8_1_sums;
pub use ggml_raw_wmma::moe_forward_ggml_raw_grouped_wmma;
pub use ggml_raw_wmma::moe_ggml_raw_wmma_tile16_eligible;
pub use q8_0_direct::moe_forward_f32_packed;
pub use q8_0_direct::moe_forward_f32_packed_act;
pub use q8_0_direct::moe_forward_q8_0_direct;
pub use q8_0_direct::moe_forward_q8_0_direct_act;
pub use q8_0_direct::moe_stage1_q8_0_soa_f32;
pub use q8_0_direct::moe_stage1_q8_0_soa_f32_act;
pub use q8_0_direct::moe_stage1_q8_0_soa_f32_clamped;
pub use q8_0_direct::moe_stage1_q8_0_soa_f32_situ;
pub use q8_0_direct::moe_stage1_split_q8_0_soa_f32;
pub use q8_0_direct::moe_stage2_q8_0_soa_f32;
pub use q8_0_grouped::moe_forward_q8_0_grouped;
pub use q8_0_grouped::moe_forward_q8_0_grouped_act;
pub use q8_0_grouped::moe_forward_q8_0_grouped_force_wmma;
pub use q8_0_grouped::moe_forward_q8_0_grouped_no_wmma;
pub use q8_0_wmma::moe_forward_q8_0_soa_grouped_wmma;
pub use q8_0_wmma::moe_stage1_q8_0_soa_grouped_wmma;
pub use q8_0_wmma::moe_stage2_q8_0_soa_grouped_wmma;
pub use router::moe_router_gemv_topk_sigmoid_bias_b1;
pub use router::moe_router_gemv_topk_sigmoid_bias_space_b1;
pub use router::moe_router_gemv_topk_softmax_b1;
pub use router::moe_router_gemv_topk_sqrtsoftplus_bias_b1;
pub use router::moe_topk_sigmoid_bias;
pub use router::moe_topk_sigmoid_bias_group_limited;
pub use router::moe_topk_sigmoid_bias_space;
pub use router::moe_topk_softmax;
pub use router::moe_topk_softmax_with_skip;
pub use router::moe_topk_softmax_with_skip_and_shared_gate;
pub use router::moe_topk_sqrtsoftplus_bias;
pub use rowquad::moe_forward_ggml_raw_grouped;
pub use rowquad::moe_forward_u2_i8;
pub use rowquad::moe_forward_u3_sliced;
pub use rowquad::moe_stage1_u2_i8;
pub use rowquad::moe_stage1_u2_i8_act;
pub use rowquad::moe_stage1_u2_i8_act_q8_1_blocksum;
pub use rowquad::moe_stage1_u3_sliced;
pub use rowquad::moe_stage1_u3_sliced_act;
pub use rowquad::moe_stage1_u3_sliced_act_q8_1_blocksum;
pub use rowquad::moe_stage2_auto_splitk_chunks;
pub use rowquad::moe_stage2_u2_i8;
pub use rowquad::moe_stage2_u2_i8_splitk;
pub use rowquad::moe_stage2_u3_sliced;
pub use rowquad::moe_stage2_u3_sliced_splitk;
pub use rq_wmma::moe_forward_u2_i8_grouped_wmma;
pub use rq_wmma::moe_forward_u3_sliced_grouped_wmma;
pub use rq_wmma::moe_rq_wmma_tile16_eligible;
pub use rq_wmma::moe_stage1_u2_i8_grouped_wmma;
pub use rq_wmma::moe_stage1_u3_sliced_grouped_wmma;
pub use rq_wmma::moe_stage2_u2_i8_grouped_wmma;
pub use rq_wmma::moe_stage2_u3_sliced_grouped_wmma;
pub use supertile_hip::moe_streamk_enabled;
pub use supertile_hip::moe_subprofile_enabled;
pub use supertile_hip::moe_subprofile_next_seq;
pub use supertile_hip::nemochonk_dq3_dq4_moe_forward_supertile;
pub use supertile_hip::qwen4_dq3_moe_forward_supertile;
pub use supertile_hip::qwen4_dq4_moe_forward_supertile;
pub use supertile_hip::qwen4_supertile_level;
pub use supertile_hip::qwen4_supertile_min_batch;
pub use uprog24_dp4a::moe_forward_uprog24;
pub use uprog24_dp4a::moe_forward_uprog24_draft;
pub use uprog24_dp4a::moe_forward_uprog24_draft_q8_1;
pub use uprog24_dp4a::moe_forward_uprog24_ex;
pub use uprog24_dp4a::moe_forward_uprog24_q8_1;
pub use uprog24_dp4a::moe_forward_uprog24_q8_1_batch;
pub use uprog24_dp4a::moe_stage1_uprog24;
pub use uprog24_dp4a::moe_stage1_uprog24_act;
pub use uprog24_dp4a::moe_stage1_uprog24_ex;
pub use uprog24_dp4a::moe_stage1_uprog24_with_tiles;
pub use uprog24_dp4a::moe_stage2_uprog24;
pub use uprog24_dp4a::moe_stage2_uprog24_ex;
pub use uprog24_dp4a::moe_stage2_uprog24_with_tiles;
pub use uprog24_wmma::moe_build_tiles16_gpu;
pub use uprog24_wmma::moe_wmma_min_batch;
pub use uprog24_wmma::moe_wmma_tile16_eligible;

pub use persistent_decode::{
    CuSplitAllocation, CuSplitConfig, MagosCycleError, PersistentDecodeError,
    PersistentDecodePlanner, PersistentTaskGraph, check_magos_acyclic, plan_decode_cu_split,
};

pub fn should_use_wmma_grouped_moe(
    dev: &Device,
    batch: usize,
    n_experts: usize,
    k_used: usize,
) -> bool {
    if let Some(forced) = crate::kernels::tunables::moe_wmma_override() {
        return forced;
    }
    dev.supports_cmma_f16_f32
        && dev.profile.plane_dim == 32
        && dev.profile.max_shared_mem_bytes >= 48 * 1024
        && batch >= 32
        && batch.saturating_mul(k_used) >= n_experts.saturating_mul(24).max(64)
}

#[cube]
fn swiglu_oai_val(g: f32, u: f32, alpha: f32, limit: f32) -> f32 {
    let gc = f32::min(g, limit);
    let uc = f32::max(f32::min(u, limit), -limit);
    let glu = gc / (1.0f32 + f32::exp(-gc * alpha));
    (uc + 1.0f32) * glu
}

/// MoE Stage-1 activation helper: `0`=SwiGLU, `1`=SwiGLU-OAI(`alpha`,`limit`), `2`=SiTU(`beta`,`linear_beta`), `3`=SwiGLU-Clamped(`limit`, pre-SiLU), `4`=ungated ReluSqrTanhClamp(`limit`), `5`=SwiGLU-PostClamped(`limit`, `min(silu(g), limit) * clamp(u, -limit, limit)`).
#[cube]
fn moe_act_val(g: f32, u: f32, p0: f32, p1: f32, #[comptime] act_kind: u32) -> f32 {
    if act_kind == 0u32 {
        (g / (1.0f32 + f32::exp(-g))) * u
    } else if act_kind == 1u32 {
        swiglu_oai_val(g, u, p0, p1)
    } else if act_kind == 2u32 {
        let sig = 1.0f32 / (1.0f32 + f32::exp(-g));
        let safe_p0 = f32::max(p0, 1.0e-6f32);
        let act = select(p0 > 0.0f32, p0 * tanh_safe(g / safe_p0), g) * sig;
        let lin = select(p1 > 0.0f32, p1 * tanh_safe(u / p1), u);
        act * lin
    } else if act_kind == 3u32 {
        let gc = f32::min(g, p1);
        let uc = f32::max(f32::min(u, p1), -p1);
        (gc / (1.0f32 + f32::exp(-gc))) * uc
    } else if act_kind == 5u32 {
        let sg = g / (1.0f32 + f32::exp(-g));
        let gc = select(p1 > 0.0f32, f32::min(sg, p1), sg);
        let uc = select(p1 > 0.0f32, f32::max(f32::min(u, p1), -p1), u);
        gc * uc
    } else {
        crate::kernels::activation::relu_sqr_tanh_clamp_scalar(u, p1)
    }
}

#[cube]
fn swiglu_act_val(g: f32, u: f32, alpha: f32, limit: f32, #[comptime] use_oai: bool) -> f32 {
    moe_act_val(g, u, alpha, limit, if use_oai { 1u32 } else { 0u32 })
}

#[cube(launch_unchecked)]
fn add_sigmoid_gated_inplace_kernel(
    out: &mut [f32],
    shared_out: &[f32],
    shared_gate_logit: &[f32],
    h: u32,
    total: u32,
) {
    let idx = ABSOLUTE_POS;
    if idx >= (total as usize) {
        terminate!();
    }
    let t = idx / (h as usize);
    let sg = 1.0f32 / (1.0f32 + f32::exp(-shared_gate_logit[t]));
    out[idx] += sg * shared_out[idx];
}

/// Add `sigmoid(shared_gate_logit[t]) * shared_out[t * h + c]` in-place to `out`.
pub fn add_sigmoid_gated_inplace(
    dev: &Device,
    out: &GpuBuffer,
    shared_out: &GpuBuffer,
    shared_gate_logit: &GpuBuffer,
    batch: usize,
    h: usize,
) {
    let total = batch * h;
    if total == 0 {
        return;
    }
    unsafe {
        add_sigmoid_gated_inplace_kernel::launch_unchecked(
            &dev.client,
            CubeCount::Static(total.div_ceil(256) as u32, 1, 1),
            CubeDim::new_1d(256),
            out.as_arg(),
            shared_out.as_arg(),
            shared_gate_logit.as_arg(),
            h as u32,
            total as u32,
        );
    }
    dev.record_launch();
}

// MoE-Spec Expert Budget Pruning & Canonical `.dubu` MoE Kernels

/// Configuration for MoE-Spec expert-budgeted speculative verification (arXiv:2602.16052).
///
/// Caps the unique union of routed experts activated across a verification batch (`B = 3..4`)
/// so NVMe/DRAM expert bandwidth stays bounded by `expert_budget` rather than exploding ~3x-4x.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct MoESpecBudgetConfig {
    /// Maximum unique experts kept across the entire batch per layer (e.g. `4` for K=2, `12..=16` for K=8).
    pub expert_budget: usize,
    /// When `true`, scale surviving weights per token so token router mass stays balanced.
    pub renormalize_weights: bool,
}

/// Rank unique experts across `[batch, k_used]` by cumulative router probability mass,
/// keep the top `cfg.expert_budget.max(1)` unique experts, zero out and remap pruned slots
/// to a surviving expert index so no kernel loads an evicted expert, and optionally
/// renormalize surviving weights per token.
///
/// Returns `(pruned_top_idx, pruned_top_w, unique_kept_experts)`.
pub fn prune_moe_batch_to_expert_budget(
    top_idx: &[u32],
    top_w: &[f32],
    batch: usize,
    k_used: usize,
    cfg: MoESpecBudgetConfig,
) -> (Vec<u32>, Vec<f32>, usize) {
    let total_slots = batch.saturating_mul(k_used);
    assert!(
        top_idx.len() >= total_slots && top_w.len() >= total_slots,
        "prune_moe_batch_to_expert_budget inputs smaller than batch * k_used"
    );
    if total_slots == 0 {
        return (Vec::new(), Vec::new(), 0);
    }

    let budget = cfg.expert_budget.max(1);
    let mut mass_by_exp: std::collections::HashMap<u32, f32> = std::collections::HashMap::new();
    for i in 0..total_slots {
        let e = top_idx[i];
        let w = top_w[i].max(0.0);
        *mass_by_exp.entry(e).or_insert(0.0) += w;
    }

    let mut ranked: Vec<(u32, f32)> = mass_by_exp.into_iter().collect();
    ranked.sort_by(|a, b| {
        b.1.partial_cmp(&a.1)
            .unwrap_or(std::cmp::Ordering::Equal)
            .then_with(|| a.0.cmp(&b.0))
    });
    let kept_slice = &ranked[..ranked.len().min(budget)];
    let kept_set: std::collections::HashSet<u32> = kept_slice.iter().map(|&(e, _)| e).collect();
    let best_global_exp = kept_slice[0].0;

    let mut out_idx = Vec::with_capacity(total_slots);
    let mut out_w = Vec::with_capacity(total_slots);
    let mut active_unique: std::collections::HashSet<u32> = std::collections::HashSet::new();

    for t in 0..batch {
        let base = t * k_used;
        let orig_sum: f32 = (0..k_used).map(|s| top_w[base + s].max(0.0)).sum();
        let mut best_local: Option<(u32, f32)> = None;
        let mut surv_sum = 0.0f32;
        for s in 0..k_used {
            let e = top_idx[base + s];
            let w = top_w[base + s].max(0.0);
            if kept_set.contains(&e) {
                surv_sum += w;
                if best_local.is_none_or(|(_, bw)| w > bw) {
                    best_local = Some((e, w));
                }
            }
        }
        let fallback_exp = best_local.map(|(e, _)| e).unwrap_or(best_global_exp);
        let renorm_scale = if cfg.renormalize_weights && surv_sum > 0.0 && orig_sum > 0.0 {
            orig_sum / surv_sum
        } else {
            1.0
        };
        for s in 0..k_used {
            let e = top_idx[base + s];
            let w = top_w[base + s].max(0.0);
            if kept_set.contains(&e) {
                out_idx.push(e);
                out_w.push(w * renorm_scale);
                active_unique.insert(e);
            } else {
                out_idx.push(fallback_exp);
                out_w.push(0.0);
                active_unique.insert(fallback_exp);
            }
        }
    }

    (out_idx, out_w, active_unique.len())
}

const MAX_EXPERTS_GPU: usize = 512;
const MAX_TOPK_GPU: usize = 32;
const MAX_PLANES: usize = 16;
const GGML_FMT_Q4_K: u32 = 0;
const GGML_FMT_Q5_K: u32 = 1;
const GGML_FMT_Q6_K: u32 = 2;
const GGML_FMT_Q5_0: u32 = 3;
const GGML_FMT_IQ3_XXS: u32 = 4;
const GGML_FMT_IQ4_NL: u32 = 5;
const GGML_FMT_Q5_1: u32 = 6;
const GGML_FMT_Q8_0: u32 = 7;
const GGML_FMT_MXFP4: u32 = 8;
